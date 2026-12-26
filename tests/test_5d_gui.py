"""Run under Xvfb or a desktop display. Drive the same bindings used for play."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sparse_tetris_4d_optimized as legacy
import tetris_5d as game
from tetris_5d_ui import TetrisApp


class PlayWindowTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.errors = []
        self.root.report_callback_exception = lambda kind, error, tb: self.errors.append(error)
        self.app = TetrisApp(self.root)
        self.root.update()
        self.root.focus_force()
        self.root.update()

    def tearDown(self):
        self.app.close()
        self.assertFalse(self.errors)

    def press(self, *keys):
        for key in keys:
            self.root.event_generate(f'<KeyPress-{key}>')
            self.root.update()

    def test_move_all_axes_and_turn_every_plane(self):
        app = self.app
        self.assertEqual(app.game.current, 'HALO')
        self.assertEqual(app.origin, (7, 7, 7, 7))
        self.press('Right', 'Up', 'e', 'x')
        self.assertEqual(app.origin, (8, 8, 8, 8))
        self.press('a', 's', 'q', 'z')
        self.assertEqual(app.origin, (7, 7, 7, 7))
        app.practice('SPIRAL')
        for plane, key in enumerate('1234567890'):
            self.press(key)
            self.assertEqual(app.rotation, game.turn('SPIRAL', 0, plane))
            self.root.event_generate(f'<Shift-KeyPress-{key}>')
            self.root.update()
            self.assertEqual(app.rotation, 0)
        self.press('7', 'x')
        planned = app.planned
        self.press('space')
        self.assertEqual(app.game.pieces, 1)
        self.assertEqual(app.game.board.occupied, 6)
        for x, y, z, w, v in planned.cells:
            self.assertEqual(app.game.colors[z][game.column_index(x, y, w, v)], game.PIECE_IDS['SPIRAL'] + 1)
        self.assertEqual(sum(app.game.counts), 6)
        self.press('r')
        self.assertEqual(app.game.pieces, 0)
        self.assertEqual(sum(app.game.counts), 0)

    def test_first_paint_maps_clicks_follow_and_previews(self):
        app = self.app
        for width, height in ((1000, 680), (1440, 900)):
            self.root.geometry(f'{width}x{height}')
            self.root.update()
            self.assertEqual(len(app.atlas.canvas.find_withtag('active')), len(app.parts))
            self.assertEqual(len(app.atlas.canvas.find_withtag('tile')) + len(app.parts), 256)
            for view in (app.atlas, app.xy):
                x0, y0 = view.center(0, 15)
                x1, y1 = view.center(15, 0)
                self.assertGreater(min(x0, y0), 0)
                self.assertLess(x1, view.canvas.winfo_width())
                self.assertLess(y1, view.canvas.winfo_height())
            self.assertTrue(app.preview.find_withtag('preview'))
            self.assertTrue(app.next_preview.find_withtag('preview'))
            self.assertTrue(app.well.canvas.find_withtag('active_piece'))
            self.assertTrue(app.well.canvas.find_withtag('landing'))
        x, y = app.atlas.center(15, 13)
        app.atlas.canvas.event_generate('<Button-1>', x=round(x), y=round(y))
        self.root.update()
        self.assertEqual(app.selected, (15, 13))
        self.assertFalse(app.follow)
        self.assertFalse(app.well.canvas.find_withtag('active_piece'))
        self.press('bracketleft', 'comma')
        self.assertEqual(app.selected, (14, 12))
        x, y = app.atlas.center(8, 11)
        app.atlas.canvas.event_generate('<Shift-Button-1>', x=round(x), y=round(y))
        self.root.update()
        self.assertEqual(app.origin[2:], (8, 11))
        self.assertTrue(app.follow)
        self.press('bracketleft', 'period')
        self.press('Home')
        self.assertTrue(app.follow)
        self.assertIn(app.selected, app.parts)
        x, y = app.xy.center(3, 5)
        app.xy.canvas.event_generate('<Button-1>', x=round(x), y=round(y))
        self.root.update()
        self.assertEqual(app.origin[:2], (3, 5))
        for name in game.FIVE_D:
            app.practice(name)
            self.root.update()
            self.assertEqual(sum(map(len, app.parts.values())), len(game.PIECE_CELLS[name]))
            for i, pair in enumerate(app.parts):
                x = int((i + .5) * app.preview.winfo_width() / len(app.parts))
                app.preview.event_generate('<Button-1>', x=x, y=20)
                self.root.update()
                self.assertEqual(app.selected, pair)
                self.assertTrue(app.well.canvas.find_withtag('active_piece'))

    def test_animated_drop_reuses_stack_and_cutaway_preserves_piece(self):
        app = self.app
        app.practice('PENTERACT')
        self.press('space')
        app.practice('PENTERACT')
        self.root.update()
        view = app.well
        static = view.canvas.find_withtag('static_mesh')
        self.assertTrue(static)
        before = view.scene_rebuilds
        for progress in (.1, .2, .4, .6):
            app.progress = progress
            app.draw_section()
            self.assertEqual(view.canvas.find_withtag('static_mesh'), static)
        self.assertEqual(view.scene_rebuilds, before)
        app.cutoff.set(0)
        app.request_draw()
        self.root.update()
        self.assertEqual(len(app.stack), 4)
        self.assertEqual(len(app.landing), 8)
        self.assertTrue(view.canvas.find_withtag('active_piece'))

    def test_hint_play_pause_step_and_restart(self):
        app = self.app
        self.press('h')
        self.assertEqual(app.planned, game.choose_move(game.EMPTY_BOARD, app.game.current))
        self.assertEqual(app.game.pieces, 0)
        self.press('Tab', 'Return')
        self.assertTrue(app.auto)
        self.assertEqual(app.game.pieces, 1)
        app.change_speed('Unlimited')
        self.press('space')
        deadline = time.monotonic() + 10
        while app.game.pieces < 26 and time.monotonic() < deadline:
            self.root.update()
        self.press('Escape')
        self.assertGreaterEqual(app.game.pieces, 26)
        self.assertFalse(app.running)
        self.assertIsNone(app.tick_id)
        self.assertEqual(sum(app.game.counts), app.game.board.occupied)
        self.press('Tab', 'r')
        self.assertFalse(app.auto)
        self.assertFalse(app.running)
        self.assertEqual(app.game.pieces, 0)

    def test_full_layer_compacts_colors_and_pauses(self):
        app = self.app
        app.stop_after_clear = True
        app.practice('I')
        # A horizontal I closes the last four cells in the final W,V section.
        state = app.game
        mask = (1 << (game.AREA - 4)) - 1
        state.board = game.Board((mask, 1) + (0,) * 14)
        state.colors[0][:-4] = bytes([2]) * (game.AREA - 4)
        state.colors[1][0] = 3
        state.counts = [game.SECTION] * 256
        state.counts[0] += 1
        state.counts[-1] -= 4
        app.origin = (12, 15, 15, 15)
        app.plan()
        app.running = True
        app.place()
        self.root.update()
        self.assertFalse(app.running)
        self.assertEqual(state.layers, 1)
        self.assertEqual(state.colors[0][0], 3)
        self.assertEqual(sum(state.counts), 1)
        self.assertEqual(state.board.occupied, 1)
        self.assertTrue(all(not any(row) for row in state.colors[1:]))

    def test_file_round_trip_and_failed_load_preserve_game(self):
        app = self.app
        self.press('space', 'x', '9', 'Return')
        actual = app.game
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'play.json'
            with patch('tkinter.filedialog.asksaveasfilename', return_value=path):
                app.file_action('Save game…')
            self.press('r')
            with patch('tkinter.filedialog.askopenfilename', return_value=path):
                app.file_action('Load game…')
                self.root.update()
                self.assertEqual(app.game.record(), actual.record())
                self.assertEqual(app.game.colors, actual.colors)
                self.assertEqual(app.game.counts, actual.counts)
                path.write_text('{}', encoding='utf-8')
                with patch('tkinter.messagebox.showerror') as error:
                    app.file_action('Load game…')
                error.assert_called_once()
                self.assertEqual(app.game.record(), actual.record())


class LegacyIntegrationTests(unittest.TestCase):
    def test_switch_from_four_d_preserves_existing_game(self):
        root = tk.Tk()
        old = legacy.TetrisApp(root, seed=9, candidates=64, policy='network')
        try:
            root.update()
            before = old.game.summary()
            old.show_five_d()
            root.update()
            app = old.five_d
            self.assertEqual(app.game.seed, 9)
            app.action.invoke()
            old.show_five_d()
            root.update()
            self.assertIs(old.five_d, app)
            self.assertEqual(app.game.pieces, 1)
            app.close()
            old.show_five_d()
            root.update()
            self.assertIsNot(old.five_d, app)
            old.five_d.close()
            self.assertEqual(old.game.summary(), before)
            self.assertFalse(old.errors)
        finally:
            old.close()


if __name__ == '__main__':
    unittest.main()
