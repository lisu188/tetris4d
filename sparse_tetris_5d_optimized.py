"""Play or benchmark Tetris 5D. Only graphical play imports Tk."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import tetris_5d as game


def run_game(seed, piece_set, pieces, stop_after_clear=False):
    state = game.Game(seed, piece_set)
    while state.pieces < pieces and not state.game_over:
        move = state.suggest()
        if move is None:
            raise RuntimeError('The planner missed a legal placement.')
        state.commit(move)
        if state.last_clear and stop_after_clear:
            break
    return state


def catalog():
    return dict(coordinate_order=game.AXIS_NAMES, well=[game.SIDE] * 5, planes=game.PLANE_NAMES,
                layer_size=game.AREA, piece_sets=game.PIECE_SETS,
                pieces={piece: dict(cells=cells, cell_count=len(cells), orientations=len(game.rotations(piece)))
                        for piece, cells in game.PIECE_CELLS.items()})


def launch(args):
    try:
        import tkinter as tk
        from tetris_5d_ui import TetrisApp
    except ImportError as error:
        raise RuntimeError(f'Tkinter is required to play. Use --benchmark for headless play. {error}') from error
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError(f'A desktop display is required. Use --test or --benchmark. {error}') from error
    errors = []

    def callback_error(kind, error, traceback):
        errors.append(str(error))
        tk.Tk.report_callback_exception(root, kind, error, traceback)
        root.quit()

    root.report_callback_exception = callback_error
    app = TetrisApp(root, args.seed, args.piece_set, args.stop_after_clear)
    if args.gui_smoke:
        def finish():
            atlas = app.atlas.canvas
            sections = len(atlas.find_withtag('tile')) + len(atlas.find_withtag('active'))
            result = dict(passed=not errors and app.game.pieces == 1 and app.planned is not None and sections == 256,
                          dimensions=5, pieces=app.game.pieces, selected=app.selected,
                          sections=sections, callback_errors=errors)
            print(json.dumps(result))
            if not result['passed']:
                errors.append('5D smoke test failed.')
            app.close()
        root.after(100, app.action.invoke)
        root.after(400, finish)
    root.mainloop()
    return int(bool(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description='Tetris 5D on a 16 × 16 × 16 × 16 × 16 well. '
                                     'Play by hand or press Tab for autoplay.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--benchmark', action='store_true', help='Play seeded games headlessly.')
    mode.add_argument('--catalog', action='store_true', help='List pieces, rotations, planes and bags.')
    mode.add_argument('--replay', type=Path, help='Verify every placement in a saved 5D game.')
    mode.add_argument('--test', action='store_true', help='Run the headless 5D regression suite.')
    mode.add_argument('--gui-smoke', action='store_true', help='Drop a piece in Tk and exit.')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--piece-set', choices=tuple(game.PIECE_SETS), default=game.DEFAULT_BAG,
                        help='mixed includes all 25 pieces, 5d draws only the five new ones.')
    parser.add_argument('--backend', choices=('auto', 'python'), default='auto',
                        help='The packed 5D engine uses standard-library Python.')
    parser.add_argument('--pieces', type=int, default=100, help='Placement cap per benchmark game.')
    parser.add_argument('--games', type=int, default=1, help='Number of consecutive benchmark seeds.')
    parser.add_argument('--stop-after-clear', action='store_true', help='Pause autoplay or stop a game on a clear.')
    parser.add_argument('--record', type=Path, help='Save a single benchmark game to a new 5D replay file.')
    parser.add_argument('--output', type=Path, help='Write a JSON report in addition to stdout.')
    args = parser.parse_args(argv)
    if args.games < 1 or args.pieces < 1:
        parser.error('games and pieces must be positive.')
    if args.record and (not args.benchmark or args.games != 1):
        parser.error('--record requires --benchmark --games 1.')
    if args.output and not (args.benchmark or args.catalog or args.replay):
        parser.error('--output requires --benchmark, --catalog or --replay.')
    if args.output and (args.record or args.replay) and args.output.resolve() == (args.record or args.replay).resolve():
        parser.error('Use different files for the report and replay.')
    try:
        if args.test:
            import unittest
            tests = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent / 'tests'), 'test_5d.py')
            result = unittest.TextTestRunner().run(tests)
            if not result.wasSuccessful() or not result.testsRun:
                return 1
            report = dict(passed=True, tests=result.testsRun)
        elif args.catalog:
            report = catalog()
        elif args.replay:
            state = game.Game.replay(json.loads(args.replay.read_text(encoding='utf-8')))
            report = dict(verified=True, **state.summary())
        elif args.benchmark:
            runs = []
            for seed in range(args.seed, args.seed + args.games):
                started = time.perf_counter()
                state = run_game(seed, args.piece_set, args.pieces, args.stop_after_clear)
                reason = ('top_out' if state.game_over else 'first_clear' if args.stop_after_clear and state.layers
                          else 'piece_limit')
                runs.append(dict(**state.summary(), stop_reason=reason, seconds=time.perf_counter() - started))
                if args.record:
                    with args.record.open('x', encoding='utf-8') as stream:
                        json.dump(state.record(), stream)
            report = dict(policy='packing', layer_size=game.AREA, runs=runs)
        else:
            return launch(args)
        text = json.dumps(report, indent=2)
        if args.output:
            args.output.write_text(text + '\n', encoding='utf-8')
        print(text)
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
