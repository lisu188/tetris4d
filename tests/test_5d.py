"""Standard-library 5D regression tests, with an independent vertical drop oracle."""
from __future__ import annotations

import base64
import contextlib
from dataclasses import replace
import hashlib
import io
import itertools
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sparse_tetris_4d_optimized as legacy
import sparse_tetris_5d_optimized as cli
import tetris_5d as game


class ReferenceWell:
    """One mask per vertical column. No engine layer masks or clearance calculations."""

    def __init__(self):
        self.columns = [0] * 65536
        self.filled = [0] * 16
        self.cleared = 0

    def landing(self, cells, x, y, w, v):
        points = []
        for dx, dy, dz, dw, dv in cells:
            if not all(0 <= n < 16 for n in (x + dx, y + dy, w + dw, v + dv)):
                return None
            index = (((v + dv) * 16 + w + dw) * 16 + y + dy) * 16 + x + dx
            points.append((index, dz))
        # Enter from above: a low arm can hit the ceiling before the top of
        # a piece even enters the well.
        last_origin = 15 - max(dz for _, dz in points)
        for z in range(15, -1, -1):
            if any(self.columns[i] & (1 << (z + dz)) for i, dz in points):
                if z + 1 > last_origin:
                    return None
                return z + 1, points
        return 0, points

    def add(self, cells, x, y, w, v):
        z, points = self.landing(cells, x, y, w, v)
        for i, dz in points:
            self.columns[i] |= 1 << (z + dz)
            self.filled[z + dz] += 1
        for level in reversed(range(16)):
            if self.filled[level] == 65536:
                low = (1 << level) - 1
                self.columns = [(m & low) | (m >> (level + 1) << level) for m in self.columns]
                self.filled.pop(level)
                self.filled.append(0)
                self.cleared += 1
        return z

    def has_move(self, piece):
        # Exhaust the actual column coordinates if the game claims a top-out.
        for shape in game.rotations(piece):
            origins = (range(16 - max(cell[i] for cell in shape.cells)) for i in (0, 1, 3, 4))
            for point in itertools.product(*origins):
                if self.landing(shape.cells, *point) is not None:
                    return True
        return False

    def digest(self):
        data = bytearray(16 * 8192)
        for i, column in enumerate(self.columns):
            for z in range(column.bit_length()):
                if column & (1 << z):
                    data[z * 8192 + i // 8] |= 1 << (i % 8)
        return hashlib.sha256(data).hexdigest()


def verify_game(state):
    """Regenerate the bag and lower every piece one Z step at a time."""
    well = ReferenceWell()
    rng = random.Random(state.seed)
    bag = []
    for i, (index, rotation, x, y, z, w, v) in enumerate(game.DROP.iter_unpack(state.history)):
        if not bag:
            bag = list(game.PIECE_SETS[state.piece_set])
            rng.shuffle(bag)
        name = bag.pop()
        if game.PIECE_NAMES[index] != name:
            raise AssertionError(f'Unexpected piece at turn {i}')
        cells = game.rotations(name)[rotation].cells
        if well.add(cells, x, y, w, v) != z:
            raise AssertionError(f'Illegal landing at turn {i}')
    if (well.cleared, well.digest()) != (state.layers, state.board.digest()):
        raise AssertionError('Layer count or final board disagrees with independent replay.')
    if not bag:
        bag = list(game.PIECE_SETS[state.piece_set])
        rng.shuffle(bag)
    if state.current != bag.pop() or well.has_move(state.current) == state.game_over:
        raise AssertionError('Next piece or top-out disagrees with independent replay.')


class GeometryTests(unittest.TestCase):
    def test_column_bijection(self):
        self.assertEqual(game.AREA, 65536)
        for i, (v, w, y, x) in enumerate(itertools.product(range(16), repeat=4)):
            self.assertEqual(game.column_index(x, y, w, v), i)
            self.assertEqual(game.column_coordinates(i), (x, y, w, v))

    def test_catalog_and_planes(self):
        self.assertEqual(game.PLANE_NAMES, ('XY', 'XZ', 'XW', 'YZ', 'YW', 'ZW', 'XV', 'YV', 'ZV', 'WV'))
        self.assertEqual(set(game.PLANES), set(itertools.combinations(range(5), 2)))
        self.assertEqual(len(game.PIECE_SETS['mixed']), 25)
        self.assertEqual(len(game.PIECE_CELLS['PENTERACT']), 32)
        seen = set()
        for name, cells in game.PIECE_CELLS.items():
            self.assertEqual(len(set(cells)), len(cells))
            # Unit edges in all five directions certify full affine rank.
            edges = set()
            connected = {cells[0]}
            while True:
                previous = len(connected)
                for point in tuple(connected):
                    for other in cells:
                        distance = tuple(abs(a - b) for a, b in zip(point, other))
                        if sum(distance) == 1:
                            edges.add(distance.index(1))
                            connected.add(other)
                if len(connected) == previous:
                    break
            self.assertEqual(len(connected), len(cells), name)
            if name in game.FIVE_D:
                self.assertEqual(edges, set(range(5)), name)
            shapes = game.rotations(name)
            self.assertEqual(shapes[0].cells, cells)
            for r, shape in enumerate(shapes):
                self.assertNotIn(shape.cells, seen)
                seen.add(shape.cells)
                self.assertEqual(len(shape.cells), len(cells))
                for plane in range(10):
                    following = game.turn(name, r, plane)
                    self.assertEqual(game.turn(name, following, plane, -1), r)
        self.assertEqual(len(seen), 12211)

    def test_v_rotations_are_quarter_turns(self):
        for plane, (a, b) in enumerate(game.PLANES):
            cells = game.PIECE_CELLS['SPIRAL']
            current = cells
            for _ in range(4):
                expected = []
                for point in current:
                    row = list(point)
                    row[a], row[b] = -point[b], point[a]
                    expected.append(tuple(row))
                current = game.rotate_cells(current, plane)
                self.assertEqual(current, game.normalize(tuple(expected)))
            self.assertEqual(current, cells)

    def test_bag_compatibility_and_reproducibility(self):
        for name, names in game.PIECE_SETS.items():
            stream = game.piece_stream(731, name)
            actual = [next(stream) for _ in range(2 * len(names))]
            self.assertCountEqual(actual[:len(names)], names)
            self.assertCountEqual(actual[len(names):], names)
            if name in legacy.PIECE_SETS:
                old = legacy.PieceStream(731, name)
                self.assertEqual(actual, [old.pop() for _ in actual])
            else:
                self.assertEqual(actual, list(itertools.islice(game.piece_stream(731, name), len(actual))))


class PhysicsTests(unittest.TestCase):
    def test_lower_arm_cannot_pass_through_ceiling(self):
        # Turn NOVA's W arm into V and leave its two-high trunk in place.
        rotation = game.turn('NOVA', 0, game.PLANE_NAMES.index('WV'))
        shape = game.rotations('NOVA')[rotation]
        ref = ReferenceWell()
        ref.columns[4096] = 1 << 15
        board = game.Board((0,) * 15 + (1 << 4096,))
        self.assertIsNone(ref.landing(shape.cells, 0, 0, 0, 0))
        self.assertIsNone(game.make_move(board, 'NOVA', rotation, 0, 0, 0, 0))

    def test_obstacle_in_one_v_section_lifts_whole_piece(self):
        levels = [0] * 16
        levels[7] = 1 << game.column_index(2, 3, 5, 6)
        board = game.Board(tuple(levels))
        for v, expected in ((4, 0), (5, 8), (6, 8), (7, 0)):
            move = game.make_move(board, 'PENTERACT', 0, 2, 3, 5, v)
            self.assertEqual(move.z, expected)
            self.assertEqual({cell[2] for cell in move.cells}, {expected, expected + 1})
        for axis in range(4):
            for invalid in (-1, 15, 16, 1.5):
                origin = [14] * 4
                origin[axis] = invalid
                self.assertIsNone(game.make_move(board, 'PENTERACT', 0, *origin))
        self.assertIsNotNone(game.make_move(board, 'PENTERACT', 0, 14, 14, 14, 14))

    def test_all_v_sections_required_and_nonadjacent_layers_compact(self):
        missing = 1 << game.column_index(15, 15, 15, 15)
        state = game.Game()
        state.board = game.Board((game.FULL ^ missing, 1, game.FULL ^ missing, 0, 4) + (0,) * 11)
        state.use_practice_piece('I')
        vertical = next(i for i, shape in enumerate(game.rotations('I')) if shape.extents[2] == 4)
        state.commit(game.make_move(state.board, 'I', vertical, 15, 15, 15, 15))
        self.assertEqual(state.last_clear, (0, 2))
        self.assertEqual(state.board.levels, (missing | 1, missing, 4) + (0,) * 13)
        self.assertEqual((state.layers, state.score), (2, 300))
        board = game.Board(((1 << 4096) - 1,) + (0,) * 15)
        after, cleared = board.lock(((1, 2, 0, 3, 12),))
        self.assertEqual(cleared, ())
        self.assertEqual(after.occupied, 4097)

    def test_last_legal_origin_and_physical_top_out(self):
        # Only a vertical I can still pass through the top, at the last V/W/Y/X.
        open_bit = 1 << 65535
        board = game.Board((0,) * 15 + (game.FULL ^ open_bit,))
        self.assertIsNone(game.make_move(board, 'I', 0, 0, 0, 0, 0))
        move = game.first_legal_move(board, 'I')
        self.assertEqual((move.x, move.y, move.z, move.w, move.v), (15, 15, 0, 15, 15))
        self.assertEqual(game.choose_move(board, 'I'), move)
        self.assertIsNone(game.first_legal_move(board, 'PENTERACT'))
        state = game.Game()
        state.board = board
        state.use_practice_piece('I')
        state.next_piece = 'O'
        state.commit(move)
        self.assertTrue(state.game_over)

    def test_planner_finds_only_legal_turn_outside_sample(self):
        # A flat SWITCHBACK-shaped opening. The layer below closes off every
        # orientation with vertical extent, including the sampled rotations.
        shape = game.rotations('SWITCHBACK')[19]
        top = game.FULL ^ sum(1 << off for off, _ in shape.columns)
        board = game.Board((0,) * 14 + (game.FULL ^ 1, top))
        move = game.choose_move(board, 'SWITCHBACK')
        self.assertEqual((move.rotation, move.z), (19, 15))

    def test_reject_stale_floating_and_invalid_drops(self):
        state = game.Game()
        move = game.make_move(state.board, state.current, 0, 0, 0, 0, 0)
        for change in (dict(z=1), dict(rotation=9999), dict(piece='I'), dict(v=-1), dict(before=game.Board())):
            with self.assertRaises(ValueError):
                state.commit(replace(move, **change))
        state.commit(move)
        with self.assertRaises(ValueError):
            state.commit(move)
        with self.assertRaises(ValueError):
            state.board.lock(move.cells)
        with self.assertRaises(ValueError):
            game.Board((0,) * 15 + (1 << game.AREA,))
        self.assertEqual(state.pieces, 1)

    def test_random_obstacles_match_independent_stepwise_drop(self):
        rng = random.Random(505)
        ref = ReferenceWell()
        masks = [0] * 16
        for _ in range(16000):
            i, z = rng.randrange(65536), rng.randrange(16)
            ref.columns[i] |= 1 << z
            masks[z] |= 1 << i
        board = game.Board(tuple(masks))
        for piece in game.PIECE_NAMES:
            for _ in range(48):
                r = rng.randrange(len(game.rotations(piece)))
                shape = game.rotations(piece)[r]
                origin = tuple(rng.randrange(16) for _ in range(4))
                expected = ref.landing(shape.cells, *origin)
                actual = game.make_move(board, piece, r, *origin)
                self.assertEqual(None if actual is None else actual.z, None if expected is None else expected[0])
                mask = game.fitting_origins(board, shape, 16 - shape.extents[2], flush=False)
                self.assertEqual(bool(mask & (1 << game.column_index(*origin))), actual is not None)


class PlayTests(unittest.TestCase):
    def test_exclusively_five_dimensional_bag_clears_and_replays(self):
        state = cli.run_game(7, '5d', 30000, stop_after_clear=True)
        self.assertGreater(state.layers, 0)
        self.assertEqual(set(state.piece_counts), set(game.FIVE_D))
        for _ in range(5000):
            if state.layers >= 2:
                break
            state.commit(state.suggest())
        self.assertGreaterEqual(state.layers, 2)
        verify_game(state)

    def test_real_clear_and_continuation(self):
        state = cli.run_game(7, 'mixed', 40000, stop_after_clear=True)
        self.assertEqual(state.layers, 1)
        self.assertLess(state.pieces, 40000)
        self.assertFalse(state.game_over)
        state.commit(game.choose_move(state.board, state.current, state.pieces))
        self.assertEqual(state.board.occupied, state.cells_placed - game.AREA * state.layers)
        verify_game(state)

    def test_replay_preserves_high_rotation_v_and_practice(self):
        state = game.Game(8, 'classic')
        state.use_practice_piece('SPIRAL')
        state.commit(game.make_move(state.board, 'SPIRAL', 1512, 4, 1, 7, 13))
        state.use_practice_piece('STAR')
        record = json.loads(json.dumps(state.record()))
        restored = game.Game.replay(record)
        self.assertEqual(restored.record(), record)
        self.assertEqual(next(restored.stream), next(state.stream))
        bad = bytearray(state.history)
        bad[-1] = 10
        with self.assertRaises(ValueError):
            game.Game.replay(dict(record, drops=base64.b64encode(bad).decode('ascii')))
        for changes in (dict(drops='!'), dict(version='4d'), dict(next_piece='invalid')):
            with self.assertRaises(ValueError):
                game.Game.replay(dict(record, **changes))

    def test_v1_save_order_and_geometry(self):
        # One mixed bag at fixed origins, using the last orientation of each
        # piece. Changing the planner must never invalidate saved positions.
        state = game.Game(7, 'mixed')
        for i in range(25):
            piece = state.current
            rotation = len(game.rotations(piece)) - 1
            state.commit(game.make_move(state.board, piece, rotation, 3 * (i % 5), 3 * (i // 5),
                                        (i + 1) % 12, 12 - i % 12))
        record = state.record()
        self.assertEqual(record['version'], 'tetris5d-v1')
        self.assertEqual(record['summary']['drops_sha256'],
                         '7a83660648195d567e33360aeb8ee9fd4600f24e71d5e399faf8f61dc7f579bd')
        self.assertEqual(game.Game.replay(record).board.digest(),
                         '3867b0576d0763d486dc660a94c4b6846dff833481837ed436798406a34a590c')

    def test_both_entry_points_and_saved_game(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()) as output:
            path = Path(temporary) / 'game.json'
            options = ['--benchmark', '--pieces', '25', '--record', str(path), '--piece-set', 'mixed']
            self.assertEqual(legacy.main(['--dimensions', '5', *options]), 0)
            stats = json.loads(output.getvalue())['runs'][0]
            self.assertEqual(stats['dimensions'], 5)
            self.assertEqual(set(stats['piece_counts'].values()), {1})
            output.seek(0)
            output.truncate()
            self.assertEqual(cli.main(['--replay', str(path)]), 0)
            replayed = json.loads(output.getvalue())
            self.assertTrue(replayed['verified'])
            self.assertEqual(replayed['board_sha256'], stats['board_sha256'])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(options), 1)
                with self.assertRaises(SystemExit):
                    legacy.main(['--dimensions', '5', '--neural-checkpoint', 'old.pt'])


if __name__ == '__main__':
    unittest.main()
