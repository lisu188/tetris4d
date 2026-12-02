from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import gc
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import sparse_tetris_4d_optimized as game
import tetris_game_library as library


def play(seed, placements, annotate=True, piece_set='expanded'):
    state = game.Game(seed, piece_set)
    library.tag(state, phase='unit', source='test')
    rows = []
    for _ in range(placements):
        decision = game.choose_sustained_move(state.board, state.current, 1, 64, state.pieces)
        move = decision.move
        if annotate:
            library.annotate(state, 'teacher', 7, 1)
        rows.append({'piece_number': state.pieces + 1, 'piece': move.piece, 'rotation': move.candidate.rotation,
                     'x': move.candidate.x, 'y': move.candidate.y, 'z': move.candidate.z, 'w': move.candidate.w,
                     'target_before': 1, 'update': 7, 'behavior': 'teacher'})
        state.commit(move)
    return state, rows


class GameLibraryTests(unittest.TestCase):
    def setUp(self):
        game.configure_backend('numpy')
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        library.configure(self.root)

    def tearDown(self):
        library.configure(enabled=False)
        self.directory.cleanup()

    def index(self):
        return [json.loads(line) for line in (self.root / 'index.jsonl').read_text().splitlines()]

    def test_trainer_entry_point_records_even_when_torch_imported_unittest(self):
        with mock.patch.dict(os.environ, {'TETRIS4D_GAME_LIBRARY': ''}), \
                mock.patch.object(library.sys, 'argv', ['train_survival_v4.py']):
            self.assertIn('unittest', library.sys.modules)
            self.assertIsNotNone(library.default_root())
        for entry in ('tests/test_x.py', 'python -m unittest', '/usr/lib/python3.12/unittest/__main__.py'):
            with mock.patch.dict(os.environ, {'TETRIS4D_GAME_LIBRARY': ''}), \
                    mock.patch.object(library.sys, 'argv', [entry]):
                self.assertIsNone(library.default_root(), entry)

    def test_default_is_disabled_under_unittest(self):
        with mock.patch.dict(os.environ, {'TETRIS4D_GAME_LIBRARY': ''}):
            self.assertIsNone(library.default_root())
        with mock.patch.dict(os.environ, {'TETRIS4D_GAME_LIBRARY': 'off'}):
            self.assertIsNone(library.default_root())

    def test_finish_stores_replayable_annotated_game_once(self):
        state, _ = play(4101, 24)
        game_id = library.finish(state, 'piece_limit')
        self.assertIsNotNone(game_id)
        self.assertIsNone(library.finish(state, 'piece_limit'))  # idempotent
        record = library.load(self.root / self.index()[0]['file'])
        self.assertEqual(record.meta['stop_reason'], 'piece_limit')
        self.assertEqual(record.meta['phase'], 'unit')
        self.assertEqual(len(record.moves), 24)
        self.assertTrue(np.all(record.update == 7))
        self.assertEqual(record.meta['behaviors'], ['teacher'])
        self.assertTrue(np.all(record.moves[:, 6] == 1))
        self.assertIsNone(record.remaining_placements())
        boards = [s.board for s, _, _ in library.replay(record)]
        self.assertEqual(len(boards), 24)
        # A deterministic repeat is indexed as a duplicate and not stored again.
        again, _ = play(4101, 24)
        self.assertEqual(library.finish(again, 'piece_limit'), game_id)
        entries = self.index()
        self.assertEqual([e['duplicate'] for e in entries], [False, True])
        self.assertEqual(len(list((self.root / 'games').rglob('*.npz'))), 1)
        # Replays are not re-recorded.
        self.assertEqual(len(self.index()), 2)

    def test_replay_catalogues_for_original_and_discovery_bags(self):
        for piece_set in ('classic', '4d', 'expanded'):
            self.assertEqual(library.engine_fingerprint(game, piece_set),
                             '27027b83eeada6b5911f89c434b11550ea2ffe50272446cbe4d7c35bd231f1d9')
        state, _ = play(4105, 20, piece_set='discovery')
        library.finish(state, 'piece_limit')
        record = library.load(self.root / self.index()[0]['file'])
        self.assertNotEqual(record.meta['pieces_sha256'], library.engine_fingerprint(game))
        self.assertEqual(set(record.moves[:, 0]), set(range(20)))
        self.assertEqual(len(list(library.replay(record))), 20)

    def test_practice_overrides_replay_across_seeded_draws_and_bag_changes(self):
        for piece_set in ('expanded', 'discovery'):
            state = game.Game(25, piece_set)
            original = state.current
            chosen = next(name for name in game.DISCOVERY_PIECE_CELLS if name != original)
            state.use_practice_piece('I')
            state.use_practice_piece(chosen)
            state.commit(game.make_move(state.board, chosen, 0, 0, 0, 0))
            following = state.current
            state.use_practice_piece('T')
            state.use_practice_piece(following)
            state.commit(game.make_move(state.board, following, 0, 3, 0, 0))
            state.use_practice_piece('O')  # unplaced selection at reset
            state.piece_set, state.seed = 'classic', 26
            state.reset()
            record = library.load(self.root / self.index()[-1]['file'])
            self.assertEqual((record.meta['piece_set'], record.meta['seed']), (piece_set, 25))
            self.assertEqual(record.meta['practice_draws'], {'0': original})
            self.assertEqual([move.piece for _, move, _ in library.replay(record)], [chosen, following])
            del record.meta['practice_draws']
            with self.assertRaises(ValueError):
                list(library.replay(record))

    def test_new_log_on_copied_state_uses_game_identity(self):
        state = game.Game(88, '4d')
        state._library_log = None
        library.tag(state, phase='training')
        state.commit(game.make_move(state.board, state.current, 0, 0, 0, 0))
        library.finish(state, 'piece_limit')
        record = library.load(self.root / self.index()[0]['file'])
        self.assertEqual((record.meta['seed'], record.meta['piece_set']), (88, '4d'))
        self.assertEqual(len(list(library.replay(record))), 1)

    def test_discarded_and_reset_games_are_recorded(self):
        state, _ = play(4102, 5, annotate=False)
        del state
        gc.collect()
        entries = self.index()
        self.assertEqual(entries[-1]['stop_reason'], 'released')
        self.assertEqual(entries[-1]['placements'], 5)
        state, _ = play(4103, 3, annotate=False)
        state.reset()
        self.assertEqual(self.index()[-1]['stop_reason'], 'reset')
        self.assertEqual(self.index()[-1]['phase'], 'unit')

    def test_legacy_import_matches_live_recording(self):
        state, rows = play(4104, 12)
        live = library.finish(state, 'piece_limit')
        legacy = {'schema': 'tetris4d-training-game-v1', 'seed': 4104, 'piece_set': 'expanded', 'number': 3,
                  'phase': 'training', 'stop_reason': 'piece_limit', 'complete': True, 'moves': rows,
                  'run_context': {'algorithm': 'unit-test'}}
        path = self.root / 'legacy.json.gz'
        path.write_bytes(gzip.compress(json.dumps(legacy).encode()))
        self.assertEqual(library.import_legacy(path), live)
        self.assertTrue(self.index()[-1]['duplicate'])


if __name__ == '__main__':
    unittest.main()
