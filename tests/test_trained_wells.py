import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sparse_tetris_4d_optimized as game


class TrainedWellsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(game.configure_backend, game.BACKEND)

    def test_bundled_models_are_finite_linear_scorers(self):
        self.assertEqual(game.TRAINED_WELLS_MODEL.name, 'trained-wells-v2.json')
        for name, schema, count in (('trained-wells.json', 'trained-wells-linear-v1', 7),
                                    ('trained-wells-v2.json', 'trained-wells-linear-v2', 9),
                                    ('trained-wells-discovery.json', 'trained-wells-linear-v2', 9)):
            model = json.loads((ROOT / 'models' / name).read_text())
            self.assertEqual((model['schema'], len(model['weights'])), (schema, count))
            self.assertTrue(all(math.isfinite(v) for v in model['weights']))
            self.assertIn('cross-entropy', model['training']['method'])

    def test_bag_switch_selects_the_corresponding_checkpoint(self):
        original = game.load_wells_weights(game.TRAINED_WELLS_MODEL)
        discovery = game.load_wells_weights(game.DISCOVERY_WELLS_MODEL)
        self.assertNotEqual(original, discovery)
        for bag in ('expanded', 'discovery', 'classic', '4d', 'discovery'):
            self.assertEqual(game.trained_wells_weights(bag), discovery if bag == 'discovery' else original)

    def test_native_rejects_missing_or_non_finite_weights(self):
        game.configure_backend('native')
        board = game.evaluate_board(game.EMPTY_BOARD).native_board
        shapes = game.native_shapes('T')
        out = game._NUMPY.empty(8, dtype=game._NUMPY.int32)
        bad = game._NUMPY.array([1, 1, 1, float('nan'), 1, 1, 1], dtype=game._NUMPY.float64)
        call = game._NATIVE.t4_cross_wells_weighted
        self.assertEqual(call(board.ctypes.data, shapes.ctypes.data, len(shapes),
                              game.PIECE_NAMES.index('T'), 0, 64, bad.ctypes.data, out.ctypes.data), -1)
        self.assertEqual(call(board.ctypes.data, shapes.ctypes.data, len(shapes),
                              game.PIECE_NAMES.index('T'), 0, 64, None, out.ctypes.data), -1)

    def test_bundled_models_first_decisions_match_reference_drops_and_digests(self):
        # Pins both bundled models; update a digest only when that model is retrained.
        for name, digest in (('trained-wells.json', 'a9061216a4eef17de035c0bbd1ee739e5c5caa8d983eeba9f5c1868dcefea0bd'),
                             ('trained-wells-v2.json', 'bedb0fcd86803dbecfb3fc679a28cfcfeee39316706ba18b91b149afa944c27f')):
            with self.subTest(model=name):
                weights = json.loads((ROOT / 'models' / name).read_text())['weights']
                self.assertEqual(self.first_decisions_digest(weights), digest)

    def first_decisions_digest(self, weights):
        game.configure_backend('native')
        state = game.Game(4242, 'expanded')
        record = bytearray()
        for _ in range(60):
            decision = game.choose_trained_wells_move(state.board, state.current, state.pieces, weights=weights)
            self.assertIsNotNone(decision)
            self.assertEqual(decision.policy, 'trained-wells')
            c = decision.move.candidate
            board, layers, z = game.reference_drop(state.board, c.piece, c.rotation, c.x, c.y, c.w)
            self.assertEqual((board, layers, z), (decision.move.board, decision.move.layers, c.z))
            record += bytes((game.PIECE_NAMES.index(c.piece), c.rotation, c.x, c.y, c.w, c.z, layers))
            state.commit(decision.move)
        self.assertFalse(state.game_over)
        return hashlib.sha256(bytes(record)).hexdigest()

    def test_benchmark_cli_accepts_trained_policy(self):
        import os
        import subprocess
        output = subprocess.run(
            [sys.executable, '-B', str(ROOT / 'sparse_tetris_4d_optimized.py'), '--benchmark',
             '--policy', 'trained-wells', '--backend', 'native', '--no-benchmark-log',
             '--seed', '7', '--games', '1', '--pieces', '20'],
            capture_output=True, text=True, check=True, env={**os.environ, 'TETRIS4D_GAME_LIBRARY': 'off'})
        run, = json.loads(output.stdout)['runs']
        self.assertEqual((run['policy'], run['pieces'], run['stop_reason']), ('trained-wells', 20, 'piece_limit'))

    def test_discovery_benchmark_plays_the_retrained_checkpoint(self):
        import os
        import subprocess
        import tempfile
        from tetris_game_library import load
        from tools.verify_trained_wells import play_native

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(
                [sys.executable, '-B', str(ROOT / 'sparse_tetris_4d_optimized.py'), '--benchmark',
                 '--policy', 'trained-wells', '--backend', 'native', '--piece-set', 'discovery',
                 '--seed', '82174001', '--games', '1', '--pieces', '100', '--no-benchmark-log'],
                capture_output=True, check=True, env={**os.environ, 'TETRIS4D_GAME_LIBRARY': tmp})
            saved, = (root / 'games').glob('*/*.npz')
            actual = load(saved)
            expected = play_native(82174001, 100, game.DISCOVERY_WELLS_MODEL,
                                   root / 'moves.bin.gz', root / 'progress.jsonl', 25, 'discovery')
            self.assertEqual(actual.meta['placements'], 100)
            self.assertEqual(actual.meta['final_board_sha256'], expected['board_sha256'])


class NativeLoopTests(unittest.TestCase):
    def test_batch_catalog_bounds_and_historical_abi(self):
        import ctypes
        sys.path.insert(0, str(ROOT / 'tools'))
        import verify_trained_wells as verify
        game.configure_backend('native')
        np = game._NUMPY
        shapes = game.native_shapes('I')
        board = np.zeros(game.AREA, dtype=np.uint16)
        offsets = np.zeros(20, dtype=np.int32)
        counts = np.ones(20, dtype=np.int32)
        counts[15:] = 0  # Invalid discovery entries must be invisible to the 15-piece ABI.
        pieces = np.array([0, 15], dtype=np.uint8)
        weights = np.array([1.0] * 9)
        moves = np.zeros(14, dtype=np.uint8)
        def arguments(n):
            return (board.ctypes.data, shapes.ctypes.data, offsets.ctypes.data, counts.ctypes.data,
                    pieces.ctypes.data, n, 0, 64, weights.ctypes.data, moves.ctypes.data)
        sized = verify.native_wells_loop(game, 20)
        self.assertEqual(sized(*arguments(1)), -2)
        legacy = game._NATIVE.t4_play_trained_wells
        legacy.argtypes = sized.func.argtypes[1:]
        legacy.restype = ctypes.c_int
        self.assertEqual(legacy(*arguments(2)), -8)
        self.assertFalse(board.any())
        self.assertEqual(legacy(*arguments(1)), 1)

    def test_native_loop_reproduces_python_loop_records(self):
        import gzip
        import tempfile
        sys.path.insert(0, str(ROOT / 'tools'))
        import verify_trained_wells as verify
        game.configure_backend('native')
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for piece_set in ('expanded', 'discovery'):
                with self.subTest(piece_set=piece_set):
                    model = game.DISCOVERY_WELLS_MODEL if piece_set == 'discovery' else game.TRAINED_WELLS_MODEL
                    records = {}
                    for name, runner in (('python', verify.play), ('native', verify.play_native)):
                        out = folder / piece_set / name
                        out.mkdir(parents=True)
                        record = out / 'moves.bin.gz'
                        result = runner(4242, 300, model, record, out / 'progress.jsonl', 111, piece_set)
                        with gzip.open(record) as handle:
                            records[name] = (handle.read(), result['board_sha256'], result['placements'])
                    self.assertEqual(records['python'], records['native'])
                    moves, board_digest, placements = records['native']
                    self.assertEqual(placements, 300)
                    self.assertEqual({game.PIECE_NAMES[i] for i in moves[::7]}, set(game.PIECE_SETS[piece_set]))
                    replay = verify.replay(4242, record, piece_set)
                    self.assertEqual(replay['board_sha256'], board_digest)
                    self.assertEqual(replay['moves_sha256'], hashlib.sha256(moves).hexdigest())


class LayerCompletionTests(unittest.TestCase):
    """Version-2 weights add two layer-completion features to the same scorer."""

    def setUp(self):
        self.addCleanup(game.configure_backend, game.BACKEND)
        game.configure_backend('native')
        self.v1 = json.loads((ROOT / 'models' / 'trained-wells.json').read_text())['weights']
        self.v2_model = json.loads((ROOT / 'models' / 'trained-wells-v2.json').read_text())

    def test_v2_model_is_finite_nine_weight_scorer(self):
        self.assertEqual(self.v2_model['schema'], 'trained-wells-linear-v2')
        self.assertEqual(len(self.v2_model['weights']), 9)
        self.assertTrue(all(math.isfinite(v) for v in self.v2_model['weights']))
        self.assertEqual(game.full_wells_weights(self.v1)[7:], (0.0, 0.0))

    def test_v2_finishes_the_last_open_cell_of_a_level(self):
        # Level 0 is full except one corner cell; only a vertical I can fill it without a hole.
        columns = [1] * game.AREA
        columns[0] = 0
        board = tuple(columns)
        v1 = game.choose_trained_wells_move(board, 'I', 100, weights=self.v1)
        padded = game.choose_trained_wells_move(board, 'I', 100, weights=list(self.v1) + [0.0, 0.0])
        v2 = game.choose_trained_wells_move(board, 'I', 100, weights=self.v2_model['weights'])
        self.assertEqual((v1.move.candidate, v1.move.layers), (padded.move.candidate, padded.move.layers))
        self.assertEqual(v1.move.layers, 0)
        c = v2.move.candidate
        self.assertEqual((c.x, c.y, c.w, c.z, v2.move.layers), (0, 0, 0, 0, 1))


if __name__ == '__main__':
    unittest.main()
