"""Tk views and controls for the five-dimensional well."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import sparse_tetris_4d_optimized as four
import tetris_5d as game

BG, PANEL, WELL = '#0A111C', '#121F30', '#0D1928'
BUTTON, EDGE, TEXT, MUTED = '#20344A', '#2C435B', '#F3F7FC', '#A4BAD0'
MINT, GOLD, CORAL = '#57E6C7', '#FFC777', '#FF8882'
FONT = 'DejaVu Sans'
MONO = 'DejaVu Sans Mono'
SPEEDS = {'1 / s': 1, '3 / s': 3, '8 / s': 8, 'Unlimited': 0}
KEYS = '1234567890'
SHIFTS = ('exclam', 'at', 'numbersign', 'dollar', 'percent', 'asciicircum',
          'ampersand', 'asterisk', 'parenleft', 'parenright')
MOVEMENT = (('X', 'a', 'd'), ('Y', 's', 'w'), ('W', 'q', 'e'), ('V', 'z', 'x'))


def sections(cells):
    result = defaultdict(list)
    for x, y, z, w, v in cells:
        result[w, v].append((x, y, z))
    return dict(sorted(result.items(), key=lambda item: item[0][::-1]))


def label(parent, text='', *, size=13, color=TEXT, mono=False, bold=False, **kw):
    return tk.Label(parent, text=text, bg=parent['bg'], fg=color, anchor='w', bd=0, padx=0, pady=0,
                    font=(MONO if mono else FONT, -size, 'bold' if bold else 'normal'), **kw)


def button(parent, text, command, *, primary=False, **kw):
    return tk.Button(parent, text=text, command=command, bg=MINT if primary else BUTTON,
                     fg=BG if primary else TEXT, activebackground='#A0FBE7' if primary else EDGE,
                     activeforeground=BG if primary else TEXT, disabledforeground='#6D879F',
                     font=(FONT, -13, 'bold'), bd=0, highlightthickness=0, relief='flat',
                     cursor='hand2', padx=9, pady=7, **kw)


def menu(parent, choices, value, command):
    widget = tk.Menubutton(parent, text=value + '  ▾', bg=BUTTON, fg=TEXT, activebackground=EDGE,
                           activeforeground=TEXT, bd=0, padx=9, pady=7, cursor='hand2', font=(FONT, -13, 'bold'))
    options = tk.Menu(widget, tearoff=False, bg=PANEL, fg=TEXT, activebackground=BUTTON,
                      activeforeground=MINT, bd=0, font=(FONT, -13))
    for name in choices:
        options.add_command(label=name, command=lambda key=name: command(key))
    widget.configure(menu=options)
    return widget


def canvas(parent, **kw):
    return tk.Canvas(parent, width=1, height=1, bg=WELL, highlightthickness=0, **kw)


class SectionView(four.WellView):
    """Reuse the orbit camera and depth-sorted voxel mesh for one fixed W,V pair."""

    def draw(self, stack, landing, piece, drop, blocked=False):
        self.last_args = stack, landing, piece, drop, blocked
        c = self.canvas
        width, height = c.winfo_width(), c.winfo_height()
        if min(width, height) < 60:
            return
        color = game.PIECE_COLORS[piece]
        moving = [(x, y, z + drop, color, -1) for x, y, z in landing]
        if stack is not self.piece_cache:
            self.piece_cache = stack
            self._occupied = {(x, y, z): owner for x, y, z, _, owner in stack}
        # At grid contact a moving voxel may hide a locked face.
        contacts = ()
        if moving and round(drop, 9) % 1 == 0:
            contacts = tuple((x, y, round(z)) for x, y, z, _, _ in moving
                             if any((x + dx, y + dy, round(z) + dz) in self._occupied
                                    for (dx, dy, dz), _ in four.FACE_GEOMETRY))
        key = (width, height, self.yaw, self.elevation, self.zoom, stack, contacts)
        rebuild = key != self.last_key
        if rebuild:
            self.last_key = key
            self.scene_rebuilds += 1
            c.delete('all')
            self._camera(width, height)
            self._draw_grid()
        occupied = self._occupied.copy()
        occupied.update(((x, y, round(z, 9)), -1) for x, y, z, _, _ in moving)
        c.delete('guide')
        self._draw_voxels(stack, moving, occupied, rebuild)
        if drop:
            for x, y, z in landing:
                if (x, y, z - 1) not in landing:
                    self._line((x + .5, y + .5, z), (x + .5, y + .5, z + drop),
                               fill=four.blend(color, WELL, .5), dash=(2, 5), tags='guide')
            # Only outline the visible silhouette and creases of the ghost.
            ghost = [(x, y, z, color, -1) for x, y, z in landing]
            ghost_faces = self._faces(ghost, dict.fromkeys(landing, -1))
            edges = {edge for _, _, _, borders, _ in ghost_faces for edge in borders}
            for a, b in edges:
                self._line(a, b, fill=BG, width=3, tags='guide')
            for a, b in edges:
                self._line(a, b, fill=color, dash=(3, 2), width=1.5, tags=('landing', 'guide'))
        if not moving:
            c.create_text(width / 2, 20, text='Blocked at the ceiling' if blocked else 'No active cells in this section',
                          fill=CORAL if blocked else MUTED,
                          font=(FONT, -12), tags='guide')

    def _draw_grid(self):
        c = self.canvas
        side = game.SIDE
        bx, by = (0 if d > 0 else side for d in self.toward[:2])
        corners = ((0, 0), (side, 0), (side, side), (0, side))
        c.create_polygon(*(self.project(x, y, 0) for x, y in corners), fill='#142A40', outline=EDGE)
        for i in range(side + 1):
            color = '#365773' if i % 4 == 0 else '#233F58'
            self._line((i, 0, 0), (i, side, 0), fill=color)
            self._line((0, i, 0), (side, i, 0), fill=color)
        for z in range(4, side + 1, 4):
            self._line((bx, 0, z), (bx, side, z), fill=EDGE, dash=(3, 5))
            self._line((0, by, z), (side, by, z), fill=EDGE, dash=(3, 5))
        for x, y in corners:
            self._line((x, y, 0), (x, y, side), fill='#3A5871', dash=(3, 5))
        for axis, end, color in [('X', (side, 0, 0), GOLD), ('Y', (0, side, 0), MINT), ('Z', (0, 0, side), '#88B6FF')]:
            self._line((0, 0, 0), end, fill=color, arrow='last', width=2)
            px, py = self.project(*end)
            c.create_text(px, py + (13 if axis != 'Z' else -12), text='+' + axis,
                          fill=color, font=(MONO, -12, 'bold'))


def draw_layers(c, board, target, width, height):
    """Use spare preview space on tall displays to show progress across Z."""
    c.create_line(0, height - 94, width, height - 94, fill=PANEL, width=6)
    c.create_text(10, height - 74, text='Layer fill', fill=TEXT, anchor='w', font=(FONT, -13, 'bold'))
    c.create_text(width - 10, height - 74, text=f'{board.occupied:,} locked', anchor='e',
                  fill=MUTED, font=(MONO, -12))
    step = (width - 16) / game.HEIGHT
    for z, level in enumerate(board.levels):
        x = 8 + z * step
        shade = GOLD if z == target else MINT
        c.create_rectangle(x, height - 56, x + step - 3, height - 23, fill=BUTTON, outline='')
        ratio = level.bit_count() / game.AREA
        if ratio:
            c.create_rectangle(x, height - 23 - max(1, 33 * ratio), x + step - 3, height - 23,
                               fill=shade, outline='')
        c.create_text(x + step / 2 - 1, height - 12, text=z, fill=shade if z == target else MUTED, font=(MONO, -10))


def draw_preview(c, piece, parts, selected=None, board=None, target=None):
    """Show every nonempty section in one projection with a shared local XYZ origin."""
    c.delete('all')
    width, height = c.winfo_width(), c.winfo_height()
    if min(width, height) < 20:
        return
    if board and height >= 210:
        draw_layers(c, board, target, width, height)
        height -= 98
    step = width / len(parts)
    color = game.PIECE_COLORS[piece]

    def project(x, y, z):
        return (y - x) * .87, (x + y) * .47 - z

    points = [project(x + dx, y + dy, z + dz) for cells in parts.values() for x, y, z in cells
              for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
    xx, yy = zip(*points)
    scale = max(1, min(42, (step - 14) / (max(xx) - min(xx)), (height - 35) / (max(yy) - min(yy))))
    mid_x, mid_y = (max(xx) + min(xx)) / 2, (max(yy) + min(yy)) / 2
    for i, ((w, v), cells) in enumerate(parts.items()):
        focus = (w, v) == selected
        if focus:
            c.create_rectangle(i * step + 1, 1, (i + 1) * step - 1, height - 1, fill='#192F46', outline=color)
        cx, cy = (i + .5) * step, (height - 20) / 2
        for x, y, z in sorted(cells, key=sum):
            for (nx, ny, nz), vertices in four.FACE_GEOMETRY:
                if nx + ny + nz < 0 or (x + nx, y + ny, z + nz) in cells:
                    continue
                polygon = []
                for dx, dy, dz in vertices:
                    px, py = project(x + dx, y + dy, z + dz)
                    polygon.extend((cx + scale * (px - mid_x), cy + scale * (py - mid_y)))
                shade = four.blend(color, '#FFFFFF', .18) if nz else four.blend(color, BG, .18 if nx else .4)
                c.create_polygon(*polygon, fill=shade, outline=WELL, tags='preview')
        text = f'W{w} V{v}' if step > 69 else f'{w},{v}'
        c.create_text(cx, height - 13, text=text, fill=color if focus else MUTED, font=(MONO, -11, 'bold'))


class Map:
    """A clickable 16 by 16 map. Screen Y runs opposite to the game axes."""

    def __init__(self, parent, axes, select, shift_select=None):
        self.axes, self.select, self.shift_select = axes, select, shift_select
        self.hint = f'{axes[0]} across  ·  {axes[1]} up  ·  click to ' + ('inspect' if axes == 'WV' else 'move')
        self.detail = label(parent, self.hint, size=12, color=MUTED)
        self.detail.pack(fill='x', pady=(4, 8))
        self.canvas = canvas(parent, cursor='crosshair')
        self.canvas.bind('<Button-1>', self.click)
        self.canvas.bind('<Motion>', self.hover)
        self.canvas.bind('<Leave>', lambda _: self.hover(None))
        self.canvas.pack(fill='both', expand=True)
        self.step = 0
        self.pointer = None

    def hit(self, event):
        if self.step and event:
            a = int((event.x - self.left) // self.step)
            b = 15 - int((event.y - self.top) // self.step)
            if 0 <= a < 16 and 0 <= b < 16:
                return a, b

    def click(self, event):
        pair = self.hit(event)
        if pair:
            action = self.shift_select if event.state & 1 and self.shift_select else self.select
            action(*pair)

    def hover(self, event):
        self.pointer = event
        pair = self.hit(event)
        text = self.hint
        if pair:
            a, b = pair
            n = self.values[b * 16 + a]
            value = f'{n:,} locked' if self.axes == 'WV' else f'height {n}'
            text = f'{self.axes[0]} {a:02d}   {self.axes[1]} {b:02d}   ·   {value}'
        self.detail.configure(text=text)

    def center(self, a, b):
        return self.left + (a + .5) * self.step, self.top + (15.5 - b) * self.step

    def draw(self, values, active, selected=None):
        self.values = values
        c = self.canvas
        width, height = c.winfo_width(), c.winfo_height()
        c.delete('all')
        self.step = max(1, min(width - 48, height - 35) / 16)
        self.left = (width - 16 * self.step) / 2 + 6
        self.top = (height - 16 * self.step) / 2 - 7
        self.hover(self.pointer)
        r = (self.step - 2) / 2
        for b in range(16):
            for a in range(16):
                x, y = self.center(a, b)
                n = values[b * 16 + a]
                depth = n / game.SECTION if self.axes == 'WV' else n
                color = four.blend('#1B3C62', '#AED9FF', math.log2(1 + depth) / 4) if n else '#172A40'
                if (a, b) in active:
                    color = MINT
                c.create_rectangle(x - r, y - r, x + r, y + r, fill=color, outline='',
                                   tags='active' if (a, b) in active else 'tile')
        if selected is not None:
            x, y = self.center(*selected)
            c.create_rectangle(x - r - 1, y - r - 1, x + r + 1, y + r + 1,
                               outline=GOLD, width=2, tags='selected')
        for n in (0, 5, 10, 15):
            x, y = self.center(n, n)
            c.create_text(x, self.top + 16 * self.step + 10, text=n, fill=MUTED, font=(MONO, -11))
            c.create_text(self.left - 12, y, text=n, fill=MUTED, font=(MONO, -11))
        for x, y, axis in ((self.left + 16 * self.step + 10, self.top + 16 * self.step + 10, self.axes[0]),
                           (self.left - 12, self.top + 2.5 * self.step, self.axes[1])):
            c.create_text(x, y, text=axis, fill=MINT, font=(MONO, -12, 'bold'))


class DisplayGame(game.Game):
    """Keep voxel colors only during graphical play, including replayed moves."""

    def __init__(self, seed, piece_set):
        super().__init__(seed, piece_set)
        self.colors = [bytearray(game.AREA) for _ in range(game.HEIGHT)]
        self.counts = [0] * game.SECTION

    def commit(self, move):
        super().commit(move)
        for x, y, z, w, v in move.cells:
            self.colors[z][game.column_index(x, y, w, v)] = game.PIECE_IDS[move.piece] + 1
            self.counts[16 * v + w] += 1
        for z in reversed(self.last_clear):
            self.colors.pop(z)
            self.colors.append(bytearray(game.AREA))
            self.counts = [n - game.SECTION for n in self.counts]


class TetrisApp:
    def __init__(self, root, seed=7, piece_set=game.DEFAULT_BAG, stop_after_clear=False):
        self.root, self.stop_after_clear = root, stop_after_clear
        self.auto = self.running = False
        self.follow = True
        self.selected = (0, 0)
        self.speed = '3 / s'
        self.cutoff = tk.IntVar(root, 15)
        self.tick_id = self.draw_id = None
        root.title('Tetris 5D')
        root.configure(bg=BG)
        root.geometry(f'{min(1440, root.winfo_screenwidth() - 40)}x{min(900, root.winfo_screenheight() - 65)}')
        root.minsize(1000, 680)
        root.protocol('WM_DELETE_WINDOW', self.close)
        body = tk.Frame(root, bg=BG, padx=16, pady=12)
        body.pack(fill='both', expand=True)
        self.header(body)
        self.footer = label(body, color=MUTED, size=12)
        self.footer.pack(fill='x', side='bottom', pady=(10, 0))
        panels = tk.Frame(body, bg=BG)
        panels.pack(fill='both', expand=True, pady=(12, 0))
        panels.rowconfigure(0, weight=1)
        for i, (minimum, weight) in enumerate(((385, 7), (245, 4), (310, 2))):
            panels.columnconfigure(i, minsize=minimum, weight=weight)
        left = tk.Frame(panels, bg=PANEL, padx=12, pady=12)
        left.grid(row=0, column=0, sticky='nsew')
        middle = tk.Frame(panels, bg=PANEL, padx=12, pady=12)
        middle.grid(row=0, column=1, sticky='nsew', padx=12)
        right = tk.Frame(panels, bg=PANEL, padx=14, pady=12)
        right.grid(row=0, column=2, sticky='nsew')
        self.views(left, middle)
        self.controls(right)
        root.bind('<KeyPress>', self.key_down)
        for view in (self.preview, self.next_preview, self.atlas.canvas, self.xy.canvas):
            view.bind('<Configure>', lambda event: self.request_draw())
        self.reset(seed, piece_set)

    def header(self, parent):
        bar = tk.Frame(parent, bg=BG)
        bar.pack(fill='x')
        label(bar, 'TETRIS', size=29, bold=True).pack(side='left')
        label(bar, ' 5D', size=29, color=MINT, bold=True).pack(side='left')
        self.seed_label = label(bar, size=12, mono=True, color=MUTED)
        self.seed_label.pack(side='left', padx=18)
        button(bar, 'New seed', lambda: self.reset(self.game.seed + 1)).pack(side='right')
        button(bar, 'Restart', self.reset).pack(side='right', padx=8)
        menu(bar, ['Save game…', 'Load game…'], 'File', self.file_action).pack(side='right')
        self.stats = label(bar, size=14, mono=True, bold=True)
        self.stats.pack(side='right', padx=16)

    def views(self, left, middle):
        bar = tk.Frame(left, bg=PANEL)
        bar.pack(fill='x', pady=(0, 10))
        self.location = label(bar, size=16, mono=True, bold=True)
        self.location.pack(side='left')
        self.follow_button = button(bar, 'Follow', self.toggle_follow)
        self.follow_button.pack(side='right')
        button(bar, 'Center', self.center).pack(side='right', padx=6)
        self.well = SectionView(canvas(left))
        self.well.canvas.pack(fill='both', expand=True)
        cut = tk.Frame(left, bg=PANEL)
        cut.pack(fill='x', pady=8)
        label(cut, 'Z cutaway', size=12, color=MUTED).pack(side='left')
        self.limit_label = label(cut, mono=True)
        self.limit_label.pack(side='right')
        tk.Scale(cut, from_=0, to=15, orient='horizontal', showvalue=False, variable=self.cutoff,
                 command=lambda _: self.request_draw(), bg=BUTTON, highlightthickness=0, bd=0, width=11,
                 troughcolor=WELL, activebackground=MINT, sliderlength=18).pack(side='left', fill='x', expand=True, padx=10)
        self.current_label = label(left, bold=True, size=15)
        self.current_label.pack(fill='x', pady=(6, 8))
        self.preview = canvas(left, cursor='hand2')
        self.preview.configure(height=116)
        self.preview.pack(fill='x')
        self.preview.bind('<Button-1>', self.preview_click)
        self.pose_label = label(left, size=13, mono=True)
        self.pose_label.pack(fill='x', pady=(8, 0))

        label(middle, 'Section map', size=16, bold=True).pack(fill='x')
        self.atlas = Map(middle, 'WV', self.select, self.move_wv)
        legend = tk.Frame(middle, bg=PANEL)
        legend.pack(fill='x', pady=(7, 15))
        for text, color in [('■ Active', MINT), ('□ View', GOLD), ('■ Stack', '#90B8EC')]:
            label(legend, text, color=color, size=12).pack(side='left', expand=True)
        self.xy_title = label(middle, size=15, bold=True)
        self.xy_title.pack(fill='x')
        self.xy = Map(middle, 'XY', self.move_xy)
        self.layer_label = label(middle, color=MUTED, size=12, mono=True)
        self.layer_label.pack(fill='x', pady=(8, 0))

    def controls(self, parent):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill='x')
        label(row, 'Play', size=16, bold=True).pack(side='left')
        self.mode = button(row, 'Human', self.switch_mode)
        self.mode.pack(side='right')
        self.speed_button = menu(row, SPEEDS, self.speed, self.change_speed)
        self.speed_button.pack(side='right', padx=6)
        actions = tk.Frame(parent, bg=PANEL)
        actions.pack(fill='x', pady=(10, 0))
        self.action = button(actions, 'Drop  ·  Space', self.toggle, primary=True)
        self.action.pack(side='left', fill='x', expand=True)
        self.step_button = button(actions, 'Hint', self.step_or_hint)
        self.step_button.pack(side='left', padx=(6, 0))
        self.message = label(parent, size=12, color=MUTED)
        self.message.pack(fill='x', pady=(8, 0))
        self.next_label = label(parent, bold=True, size=15)
        self.next_label.pack(fill='x', pady=(16, 8))
        self.next_preview = canvas(parent)
        self.next_preview.configure(height=100)
        self.next_preview.pack(fill='both', expand=True)
        label(parent, 'Move', size=15, bold=True).pack(fill='x', pady=(14, 8))
        moves = tk.Frame(parent, bg=PANEL)
        moves.pack(fill='x')
        self.manual_buttons = []
        for i, (axis, low, high) in enumerate(MOVEMENT):
            moves.columnconfigure(i, weight=1, uniform='axis')
            for j, (key, sign) in enumerate(((high, '+'), (low, '−'))):
                control = button(moves, f'{key.upper()}  {sign}{axis}', lambda k=key: self.move(k))
                control.grid(row=j, column=i, sticky='ew', padx=2, pady=2)
                self.manual_buttons.append(control)
        label(parent, 'Rotate', size=15, bold=True).pack(fill='x', pady=(12, 0))
        label(parent, 'Shift or right-click reverses a turn', size=12, color=MUTED).pack(fill='x', pady=(3, 6))
        turns = tk.Frame(parent, bg=PANEL)
        turns.pack(fill='x')
        for i, name in enumerate(game.PLANE_NAMES):
            turns.columnconfigure(i % 5, weight=1, uniform='plane')
            control = button(turns, f'{KEYS[i]} {name}', lambda p=i: self.rotate(p))
            control.configure(padx=1, font=(MONO, -12, 'bold'))
            control.grid(row=i // 5, column=i % 5, sticky='ew', padx=2, pady=2)
            control.bind('<Button-3>', lambda event, p=i: self.rotate(p, -1))
            self.manual_buttons.append(control)
        bar = tk.Frame(parent, bg=PANEL)
        bar.pack(fill='x', pady=(14, 0))
        self.bag = menu(bar, game.PIECE_SETS, '', lambda key: self.reset(piece_set=key))
        self.bag.pack(side='left', fill='x', expand=True)
        menu(bar, game.PIECE_CELLS, 'Practice', self.practice).pack(side='right', padx=(6, 0))

    def reset(self, seed=None, piece_set=None):
        self.set_game(DisplayGame(self.game.seed if seed is None else seed,
                                  self.game.piece_set if piece_set is None else piece_set))

    def file_action(self, action):
        self.pause()
        self.request_draw()
        options = dict(parent=self.root, filetypes=[('5D games', '*.json')])
        try:
            if action == 'Save game…':
                name = filedialog.asksaveasfilename(**options, defaultextension='.json')
                if name:
                    Path(name).write_text(json.dumps(self.game.record()) + '\n', encoding='utf-8')
            else:
                name = filedialog.askopenfilename(**options)
                if name:
                    self.set_game(DisplayGame.replay(json.loads(Path(name).read_text(encoding='utf-8'))))
        except (ValueError, OSError) as error:
            messagebox.showerror('Tetris 5D', str(error), parent=self.root)

    def set_game(self, state):
        self.pause()
        self.game = state
        self.bag.configure(text=f'Bag  {self.game.piece_set}  ▾')
        self.seed_label.configure(text=f'16⁵   SEED {self.game.seed}')
        self.follow = True
        self.cutoff.set(15)
        self.origin = (7, 7, 7, 7)
        self.rotation = 0
        self.plan()

    def practice(self, piece):
        self.pause()
        self.auto = False
        self.follow = True
        self.game.use_practice_piece(piece)
        self.rotation = 0
        self.plan()

    def plan(self, hint=False):
        state = self.game
        self.progress = 0.0
        if (self.auto or hint) and not state.game_over:
            self.planned = state.suggest()
            if self.planned:
                p = self.planned
                self.rotation, self.origin = p.rotation, (p.x, p.y, p.w, p.v)
        else:
            shape = game.rotations(state.current)[self.rotation]
            sx, sy, _, sw, sv = shape.extents
            self.origin = tuple(max(0, min(val, 16 - size)) for val, size in zip(self.origin, (sx, sy, sw, sv)))
            self.planned = game.make_move(state.board, state.current, self.rotation, *self.origin)
        x, y, w, v = self.origin
        self.shape = game.rotations(state.current)[self.rotation]
        self.parts = sections((a + x, b + y, z, d + w, e + v) for a, b, z, d, e in self.shape.cells)
        if self.follow:
            self.selected = max(self.parts, key=lambda pair: len(self.parts[pair]))
        if state.game_over:
            self.pause()
        self.request_draw()

    def move(self, key):
        if self.auto or self.game.game_over:
            return
        origin = list(self.origin)
        for i, (_, low, high) in enumerate(MOVEMENT):
            origin[i] += (key == high) - (key == low)
        self.origin = tuple(origin)
        self.plan()

    def move_xy(self, x, y):
        if not self.auto and not self.game.game_over:
            self.origin = (x, y, *self.origin[2:])
            self.plan()

    def move_wv(self, w, v):
        if not self.auto and not self.game.game_over:
            self.origin = (*self.origin[:2], w, v)
            self.follow = True
            self.plan()

    def rotate(self, plane, direction=1):
        if not self.auto and not self.game.game_over:
            self.rotation = game.turn(self.game.current, self.rotation, plane, direction)
            self.plan()

    def preview_click(self, event):
        i = event.x * len(self.parts) // self.preview.winfo_width()
        if 0 <= i < len(self.parts):
            self.select(*tuple(self.parts)[i])

    def select(self, w, v):
        self.follow = False
        self.selected = max(0, min(15, w)), max(0, min(15, v))
        self.request_draw()

    def toggle_follow(self):
        self.follow = not self.follow
        if self.follow:
            self.selected = max(self.parts, key=lambda pair: len(self.parts[pair]))
        self.request_draw()

    def center(self):
        self.well.reset_camera()
        if not self.follow:
            self.toggle_follow()

    def switch_mode(self):
        self.pause()
        self.auto = not self.auto
        self.plan()

    def change_speed(self, speed):
        self.speed = speed
        self.request_draw()

    def pause(self):
        self.running = False
        if self.tick_id is not None:
            self.root.after_cancel(self.tick_id)
            self.tick_id = None

    def toggle(self):
        if not self.auto:
            self.step()
        elif self.running:
            self.pause()
        elif self.planned:
            self.running = True
            self.previous = time.perf_counter()
            self.tick_id = self.root.after(16, self.tick)
        self.request_draw()

    def step(self):
        self.pause()
        self.place()

    def step_or_hint(self):
        if self.auto:
            self.step()
        else:
            self.follow = True
            self.plan(hint=True)

    def place(self):
        if not self.planned:
            return
        self.game.commit(self.planned)
        if self.game.last_clear and self.stop_after_clear:
            self.pause()
        self.rotation = 0
        self.plan()

    def tick(self):
        self.tick_id = None
        now = time.perf_counter()
        if self.running:
            rate = SPEEDS[self.speed]
            if rate:
                self.progress += (now - self.previous) * rate
                if self.progress >= 1:
                    self.place()
                elif self.draw_id is None:
                    self.draw_section()
            else:
                while self.running and time.perf_counter() - now < .012:
                    self.place()
            self.previous = now
        if self.running:
            self.tick_id = self.root.after(25, self.tick)

    def key_down(self, event):
        key = event.keysym.lower()
        key = {'left': 'a', 'right': 'd', 'up': 'w', 'down': 's'}.get(key, key)
        w, v = self.selected
        if key == 'space':
            self.toggle()
        elif key in ('return', 'kp_enter'):
            self.step()
        elif key == 'escape':
            self.pause()
            self.request_draw()
        elif key == 'r':
            self.reset()
        elif key == 'h' and not self.auto:
            self.step_or_hint()
        elif key == 'home':
            self.center()
        elif key == 'tab':
            self.switch_mode()
        elif key in ('bracketleft', 'bracketright'):
            self.select(w + (1 if key == 'bracketright' else -1), v)
        elif key in ('comma', 'period'):
            self.select(w, v + (1 if key == 'period' else -1))
        elif key in SHIFTS:
            self.rotate(SHIFTS.index(key), -1)
        elif len(key) == 1 and key in KEYS:
            self.rotate(KEYS.index(key), -1 if event.state & 1 else 1)
        elif len(key) == 1 and key in 'wasdqezx':
            self.move(key)
        else:
            return None
        return 'break'

    def close(self):
        self.pause()
        if self.draw_id is not None:
            self.root.after_cancel(self.draw_id)
        self.root.destroy()

    def request_draw(self):
        if self.draw_id is None:
            self.draw_id = self.root.after_idle(self.draw)

    def draw(self):
        self.draw_id = None
        state, p = self.game, self.planned
        w, v = self.selected
        cutoff = self.cutoff.get()
        drops = 'drop' if state.pieces == 1 else 'drops'
        clears = 'clear' if state.layers == 1 else 'clears'
        self.stats.configure(text=f'{state.pieces:,} {drops}    {state.layers:,} {clears}    {state.score:,} pts')
        self.location.configure(text=f'W {w:02d}   V {v:02d}')
        self.limit_label.configure(text=f'{cutoff:02d}')
        self.follow_button.configure(text='Following' if self.follow else 'Follow', fg=MINT if self.follow else TEXT)
        self.mode.configure(text='Autoplay' if self.auto else 'Human', fg=MINT)
        self.speed_button.configure(text=self.speed + '  ▾', state='normal' if self.auto else 'disabled')
        action = 'Pause' if self.running else 'Start' if self.auto else 'Drop'
        self.action.configure(text=action + '  ·  Space', state='normal' if p else 'disabled')
        self.step_button.configure(text='Step' if self.auto else 'Hint', state='disabled' if state.game_over else 'normal')
        for control in self.manual_buttons:
            control.configure(state='disabled' if self.auto or state.game_over else 'normal')
        status = 'Tab switches to manual play' if self.auto else 'Tab switches to autoplay'
        if state.game_over:
            status = 'Game over. Press R to restart.'
        elif not p:
            status = 'Blocked. Move or turn the piece.'
        elif state.last_clear:
            status = 'Cleared layer ' + ', '.join(f'Z {z:02d}' for z in state.last_clear)
        self.message.configure(text=status, fg=MUTED if p else CORAL)
        self.footer.configure(text='Drag to orbit   ·   Wheel zoom   ·   Home center   ·   [ ] view W   ·   , . view V   ·   Shift-click map to move   ·   H hint   ·   Enter step   ·   R restart')
        suffix = 'section' if len(self.parts) == 1 else 'sections'
        self.current_label.configure(text=f'{state.current}    /    {len(self.shape.cells)} cells in {len(self.parts)} {suffix}',
                                     fg=game.PIECE_COLORS[state.current])
        self.next_label.configure(text=f'Next    /    {state.next_piece}', fg=game.PIECE_COLORS[state.next_piece])
        x, y, pw, pv = self.origin
        self.pose_label.configure(text=f'X {x:02d}   Y {y:02d}   W {pw:02d}   V {pv:02d}     ' +
                                  (f'Landing Z {p.z:02d}' if p else 'Blocked'))
        self.xy_title.configure(text=f'Top view   /   W {w:02d}   V {v:02d}')
        board = state.board
        target = game.target_level(board, tiled=state.piece_set == '5d')
        if target >= game.HEIGHT - 1:
            target = game.target_level(board)
        self.layer_label.configure(text=f'Z {target:02d}   {board.levels[target].bit_count():,} / {game.AREA:,} cells')
        stack, heights = [], [0] * game.SECTION
        base = game.column_index(0, 0, w, v)
        palette = [game.PIECE_COLORS[name] for name in game.PIECE_CELLS]
        for z, row in enumerate(state.colors[:cutoff + 1]):
            for i, token in enumerate(row[base:base + game.SECTION]):
                if token:
                    stack.append((i % 16, i // 16, z, palette[token - 1], token))
                    heights[i] = z + 1
        local = self.parts.get(self.selected, ())
        self.stack = stack
        self.landing = [(a, b, z + p.z) for a, b, z in local] if p else []
        self.draw_section()
        self.atlas.draw(state.counts, self.parts, self.selected)
        self.xy.draw(heights, {(a, b) for a, b, _ in local})
        draw_preview(self.preview, state.current, self.parts, self.selected)
        draw_preview(self.next_preview, state.next_piece, sections(game.PIECE_CELLS[state.next_piece]),
                     board=board, target=target)

    def draw_section(self):
        distance = game.HEIGHT - self.shape.extents[2] - self.planned.z if self.planned else 0
        self.well.draw(self.stack, self.landing, self.game.current, distance * (1 - self.progress),
                       blocked=self.planned is None)
