"""Five-dimensional rigid drops. Each integer holds one whole XYWV layer at fixed Z."""
from __future__ import annotations

import base64
import hashlib
import itertools
import math
import random
import struct
from collections import deque
from dataclasses import dataclass
from functools import cached_property, lru_cache

import sparse_tetris_4d_optimized as four

SIDE = HEIGHT = 16
SECTION = SIDE ** 2
AREA = SIDE ** 4
STRIDES = (1, SIDE, SECTION, SECTION * SIDE)
FULL = (1 << AREA) - 1
ROTATION_BUDGET = 24
AXIS_NAMES = 'XYZWV'
# Keep the six familiar number keys in place. Keys 7, 8, 9 and 0 turn through V.
PLANES = four.PLANES + tuple((i, 4) for i in range(4))
PLANE_NAMES = tuple(AXIS_NAMES[a] + AXIS_NAMES[b] for a, b in PLANES)
Cell = tuple[int, int, int, int, int]
Cells = tuple[Cell, ...]


def column_index(x: int, y: int, w: int, v: int) -> int:
    return x + SIDE * (y + SIDE * (w + SIDE * v))


def column_coordinates(index: int) -> tuple[int, int, int, int]:
    return tuple(index // stride % SIDE for stride in STRIDES)


def normalize(cells: Cells) -> Cells:
    minima = tuple(map(min, zip(*cells)))
    return tuple(sorted(tuple(a - b for a, b in zip(cell, minima)) for cell in cells))


def rotate_cells(cells: Cells, plane: int, direction: int = 1) -> Cells:
    """Quarter turn about the origin followed by a translation into the positive orthant."""
    if not 0 <= plane < len(PLANES) or direction not in (-1, 1):
        raise ValueError('Invalid rotation plane or direction.')
    a, b = PLANES[plane]
    # Input shapes are normalized. One of the two axes is reflected by a quarter turn.
    if direction == -1:
        a, b = b, a
    edge = max(cell[b] for cell in cells)
    result = []
    for cell in cells:
        point = list(cell)
        point[a], point[b] = edge - cell[b], cell[a]
        result.append(tuple(point))
    return tuple(sorted(result))


ORIGIN = (0, 0, 0, 0, 0)
ARMS = tuple(tuple(int(i == j) for i in range(5)) for j in range(5))
STAIRS = tuple(tuple(int(i < n) for i in range(5)) for n in range(6))
FIVE_D = {
    'BURST': (ORIGIN,) + ARMS,
    'SPIRAL': STAIRS,
    'STAR': (ORIGIN,) + ARMS + tuple(tuple(-x for x in arm) for arm in ARMS),
    'HALO': STAIRS + tuple(tuple(1 - x for x in cell) for cell in STAIRS[1:-1]),
    'PENTERACT': tuple(itertools.product(range(2), repeat=5)),
}
PIECE_CELLS = {name: tuple(cell + (0,) for cell in cells) for name, cells in four.PIECE_CELLS.items()}
PIECE_CELLS.update((name, normalize(cells)) for name, cells in FIVE_D.items())
PIECE_COLORS = four.PIECE_COLORS | {
    'BURST': '#55E3C5', 'SPIRAL': '#FF9C64', 'HALO': '#B498FF', 'STAR': '#FF7594', 'PENTERACT': '#67C8FF',
}
PIECE_SETS = four.PIECE_SETS | {
    '5d': tuple(FIVE_D),
    'mixed': four.PIECE_SETS['classic'] + tuple(FIVE_D) + tuple(four.NEW_PIECE_CELLS),
}
DEFAULT_BAG = 'mixed'
# The 4D library has no V column and stores rotations in one byte. Some
# pieces here have 1,920 orientations. Keep an independent, versioned stream.
PIECE_NAMES = tuple(PIECE_CELLS)
PIECE_IDS = {name: i for i, name in enumerate(PIECE_NAMES)}
RECORD_VERSION = 'tetris5d-v1'
DROP = struct.Struct('<BH5B')  # piece, rotation, X, Y, Z, W, V


@dataclass(frozen=True, slots=True)
class Shape:
    cells: Cells
    extents: Cell
    # A straight drop only needs the bottom cell of each vertical column.
    columns: tuple[tuple[int, int], ...]
    floor_cells: int

    @classmethod
    def from_cells(cls, cells: Cells) -> Shape:
        bottoms = {}
        for x, y, z, w, v in cells:
            i = column_index(x, y, w, v)
            bottoms[i] = min(z, bottoms.get(i, HEIGHT))
        extents = tuple(max(axis) + 1 for axis in zip(*cells))
        return cls(cells, extents, tuple(sorted(bottoms.items())), sum(z == 0 for z in bottoms.values()))


@lru_cache(maxsize=None)
def rotations(piece: str) -> tuple[Shape, ...]:
    """Visit only proper rotations, in a stable order suitable for replays."""
    first = PIECE_CELLS[piece]
    pending, seen, result = deque([first]), {first}, []
    while pending:
        cells = pending.popleft()
        result.append(Shape.from_cells(cells))
        for plane in range(len(PLANES)):
            following = rotate_cells(cells, plane)
            if following not in seen:
                seen.add(following)
                pending.append(following)
    return tuple(result)


@lru_cache(maxsize=None)
def rotation_index(piece: str) -> dict[Cells, int]:
    return {shape.cells: i for i, shape in enumerate(rotations(piece))}


def turn(piece: str, rotation: int, plane: int, direction: int = 1) -> int:
    cells = rotations(piece)[rotation].cells
    return rotation_index(piece)[rotate_cells(cells, plane, direction)]


@lru_cache(maxsize=None)
def valid_origins(extents: Cell) -> int:
    """Tile the in-bounds X run across Y, W and V. No row wrap during bit shifts."""
    sx, sy, _, sw, sv = extents
    mask = (1 << (SIDE + 1 - sx)) - 1
    for stride, size in ((SIDE, sy), (SECTION, sw), (SECTION * SIDE, sv)):
        mask = sum(mask << (stride * j) for j in range(SIDE + 1 - size))
    return mask


@dataclass(frozen=True)
class Board:
    levels: tuple[int, ...] = (0,) * HEIGHT

    def __post_init__(self):
        if (not isinstance(self.levels, tuple) or len(self.levels) != HEIGHT
                or any(type(m) is not int or not 0 <= m <= FULL for m in self.levels)):
            raise ValueError('Expected sixteen 65,536-bit layer masks.')

    @cached_property
    def above(self) -> tuple[int, ...]:
        """Bit i is set at z iff column i has an occupied cell at z or higher."""
        masks = [0] * (HEIGHT + 1)
        for z in reversed(range(HEIGHT)):
            masks[z] = masks[z + 1] | self.levels[z]
        return tuple(masks)

    @cached_property
    def surfaces(self) -> tuple[int, ...]:
        """Bit i is set at z exactly when column i has height z."""
        return tuple(a ^ b for a, b in zip((FULL,) + self.above, self.above))

    @property
    def height(self) -> int:
        return next((z + 1 for z in reversed(range(HEIGHT)) if self.levels[z]), 0)

    @property
    def occupied(self) -> int:
        return sum(map(int.bit_count, self.levels))

    @property
    def holes(self) -> int:
        return sum(map(int.bit_count, self.above)) - self.occupied

    def digest(self) -> str:
        return hashlib.sha256(b''.join(m.to_bytes(AREA // 8, 'little') for m in self.levels)).hexdigest()

    def lock(self, cells: Cells) -> tuple[Board, tuple[int, ...]]:
        levels = list(self.levels)
        for x, y, z, w, v in cells:
            if not all(type(n) is int and 0 <= n < SIDE for n in (x, y, z, w, v)):
                raise ValueError('Every cell must fit inside the well.')
            bit = 1 << column_index(x, y, w, v)
            if levels[z] & bit:
                raise ValueError('A rigid piece cannot overlap occupied cells.')
            levels[z] |= bit
        cleared = tuple(z for z, level in enumerate(levels) if level == FULL)
        return Board(tuple(level for level in levels if level != FULL) + (0,) * len(cleared)), cleared


EMPTY_BOARD = Board()


@dataclass(frozen=True, slots=True)
class Move:
    before: Board
    piece: str
    rotation: int
    x: int
    y: int
    z: int
    w: int
    v: int

    @property
    def cells(self) -> Cells:
        shape = rotations(self.piece)[self.rotation]
        return tuple((self.x + x, self.y + y, self.z + z, self.w + w, self.v + v)
                     for x, y, z, w, v in shape.cells)


def make_move(board: Board, piece: str, rotation: int, x: int, y: int, w: int, v: int) -> Move | None:
    if (piece not in PIECE_CELLS or any(type(n) is not int for n in (rotation, x, y, w, v))
            or not 0 <= rotation < len(rotations(piece))):
        return None
    shape = rotations(piece)[rotation]
    sx, sy, sz, sw, sv = shape.extents
    if not (0 <= x <= SIDE - sx and 0 <= y <= SIDE - sy and 0 <= w <= SIDE - sw and 0 <= v <= SIDE - sv):
        return None
    origin = column_index(x, y, w, v)
    z = 0
    for offset, bottom in shape.columns:
        bit = 1 << (origin + offset)
        while board.above[z + bottom] & bit:
            z += 1
            if z + sz > HEIGHT:
                return None
    return Move(board, piece, rotation, x, y, z, w, v)


def fitting_origins(board: Board, shape: Shape, z: int, *, flush: bool) -> int:
    """Parallel clearance test for every translation of a shape.

    The bottom of each column must clear the highest obstacle in its entire path.
    In flush mode it must touch that obstacle (or the floor), leaving no new gap.
    """
    if not 0 <= z <= HEIGHT - shape.extents[2]:
        return 0
    mask = valid_origins(shape.extents)
    for offset, bottom in shape.columns:
        if flush:
            mask &= board.surfaces[z + bottom] >> offset
        else:
            mask &= ~(board.above[z + bottom] >> offset)
        if not mask:
            break
    return mask


def _at_first_origin(board, piece, rotation, mask):
    return make_move(board, piece, rotation, *column_coordinates((mask & -mask).bit_length() - 1))


def first_legal_move(board: Board, piece: str) -> Move | None:
    for r, shape in enumerate(rotations(piece)):
        mask = fitting_origins(board, shape, HEIGHT - shape.extents[2], flush=False)
        if mask:
            return _at_first_origin(board, piece, r, mask)
    return None


@lru_cache(maxsize=None)
def _priority(piece: str) -> tuple[int, ...]:
    shapes = rotations(piece)
    return tuple(sorted(range(len(shapes)), key=lambda r: (-shapes[r].floor_cells, shapes[r].extents[2])))


# One possible PENTERACT origin per disjoint 2 × 2 × 2 × 2 footprint.
TILES = math.prod(sum(1 << (stride * j) for j in range(0, SIDE, 2)) for stride in STRIDES)


def target_level(board: Board, tiled=False) -> int:
    """Find an accessible layer. The five-piece bag needs room for a STAR below it."""
    for z in range(3 if tiled else 0, HEIGHT):
        if board.above[z] != board.levels[z]:
            continue
        if tiled:
            # Every occupied tile on the target must already be complete.
            covered = board.levels[z] & TILES
            for stride in STRIDES:
                covered |= covered << stride
            if covered != board.levels[z]:
                continue
        return z
    return HEIGHT


def _tile_move(board: Board, piece: str, turn_number: int, layers: int) -> Move | None:
    """Use PENTERACTs to close pairs of layers in the exclusively 5D bag.

    Every other shape spans all five axes. None can reliably plug a lone hole
    late in a layer. Keep each unfinished tile open until a PENTERACT covers it.
    """
    target = target_level(board, tiled=True)
    if target >= HEIGHT - 1:
        return None
    shapes = rotations(piece)
    r = turn_number % len(shapes)
    shape = shapes[r]
    if piece == 'PENTERACT':
        mask = TILES & fitting_origins(board, shape, target, flush=False)
        return _at_first_origin(board, piece, r, mask) if mask else None
    # First build low supports, entirely below the protected layer.
    for flush in (True, False):
        for z in range(target - shape.extents[2] + 1):
            mask = fitting_origins(board, shape, z, flush=flush)
            if mask:
                return _at_first_origin(board, piece, r, mask)
    # Otherwise stack only over finished tiles. A single clear shifts the
    # second layer down, so we then need to protect just that layer.
    protect = target + 1 if layers % 2 == 0 else target
    safe = valid_origins(shape.extents)
    for offset, _ in shape.columns:
        safe &= board.levels[protect] >> offset
        if not safe:
            return None
    for z in range(protect + 1, HEIGHT - shape.extents[2] + 1):
        mask = safe & fitting_origins(board, shape, z, flush=False)
        if mask:
            return _at_first_origin(board, piece, r, mask)
    return None


def choose_move(board: Board, piece: str, turn_number: int = 0) -> Move | None:
    """Pack low levels first. Prefer placements with support under every column."""
    ranked = _priority(piece)
    if len(ranked) <= ROTATION_BUDGET:
        order = ranked
    else:
        # Spread a bounded search across distinct rotations and vary it between drops.
        start = turn_number % (len(ranked) // ROTATION_BUDGET)
        order = tuple(ranked[i * len(ranked) // ROTATION_BUDGET + start] for i in range(ROTATION_BUDGET))
    shapes = rotations(piece)
    # Pack boxes from the opposite corner to preserve flat space for them.
    # Irregular pieces can build up the supports around future STAR landings.
    box = math.prod(shapes[0].extents) == len(shapes[0].cells)

    def place(r, mask):
        index = (mask if box else mask & -mask).bit_length() - 1
        return make_move(board, piece, r, *column_coordinates(index))

    levels = range(min(board.height + 1, HEIGHT))
    for z in levels:
        if not board.surfaces[z]:
            continue
        for r in order:
            mask = fitting_origins(board, shapes[r], z, flush=True)
            if mask:
                return place(r, mask)
    # A STAR on a flat floor necessarily leaves gaps. Keep the lowest unburied
    # layer reachable even if the piece must span a gap somewhere else.
    target = target_level(board)
    for protect in (True, False):
        for z in levels:
            for r in order:
                shape = shapes[r]
                mask = fitting_origins(board, shape, z, flush=False)
                if mask and protect:
                    for offset, bottom in shape.columns:
                        if z + bottom > target:
                            mask &= board.above[target] >> offset
                if mask:
                    return place(r, mask)
    return first_legal_move(board, piece)


def piece_stream(seed: int, piece_set: str):
    rng = random.Random(seed)
    while True:
        bag = list(PIECE_SETS[piece_set])
        rng.shuffle(bag)
        while bag:
            yield bag.pop()


class Game:
    def __init__(self, seed: int = 7, piece_set: str = DEFAULT_BAG):
        if piece_set not in PIECE_SETS:
            raise ValueError(f'Unknown piece set: {piece_set}')
        self.seed, self.piece_set = seed, piece_set
        self.stream = piece_stream(seed, piece_set)
        self.current, self.next_piece = next(self.stream), next(self.stream)
        self.board = EMPTY_BOARD
        self.layers = self.pieces = self.cells_placed = self.score = 0
        self.piece_counts = dict.fromkeys(PIECE_SETS[piece_set], 0)
        self.last_clear: tuple[int, ...] = ()
        self.first_clear_piece: int | None = None
        self.game_over = False
        self.history = bytearray()

    def use_practice_piece(self, piece: str) -> None:
        if piece not in PIECE_CELLS:
            raise ValueError('Unknown practice piece.')
        self.current = piece
        self.game_over = first_legal_move(self.board, piece) is None

    def suggest(self) -> Move | None:
        if self.game_over:
            return None
        if self.piece_set == '5d' and self.current in FIVE_D:
            move = _tile_move(self.board, self.current, self.pieces, self.layers)
            if move is not None:
                return move
        return choose_move(self.board, self.current, self.pieces)

    def commit(self, move: Move) -> None:
        if (self.game_over or not isinstance(move, Move) or move.before is not self.board
                or move.piece != self.current or type(move.z) is not int
                or move != make_move(self.board, move.piece, move.rotation, move.x, move.y, move.w, move.v)):
            raise ValueError('Stale or illegal rigid drop.')
        self.board, self.last_clear = self.board.lock(move.cells)
        self.history.extend(DROP.pack(PIECE_IDS[move.piece], move.rotation, move.x, move.y, move.z, move.w, move.v))
        self.pieces += 1
        if self.last_clear and self.first_clear_piece is None:
            self.first_clear_piece = self.pieces
        self.piece_counts[move.piece] = self.piece_counts.get(move.piece, 0) + 1
        self.cells_placed += len(PIECE_CELLS[move.piece])
        self.layers += len(self.last_clear)
        self.score += four.clear_points(len(self.last_clear))
        self.current, self.next_piece = self.next_piece, next(self.stream)
        self.game_over = first_legal_move(self.board, self.current) is None

    def summary(self) -> dict:
        return dict(dimensions=5, well=[SIDE] * 5, seed=self.seed, piece_set=self.piece_set,
                    pieces=self.pieces, piece_counts=self.piece_counts.copy(), cells_placed=self.cells_placed,
                    hyperlayers=self.layers, first_clear_piece=self.first_clear_piece, score=self.score,
                    occupied_cells=self.board.occupied, drops_sha256=hashlib.sha256(self.history).hexdigest(),
                    holes=self.board.holes, max_height=self.board.height, game_over=self.game_over,
                    board_sha256=self.board.digest())

    def record(self) -> dict:
        return dict(version=RECORD_VERSION, current=self.current, next_piece=self.next_piece,
                    drops=base64.b64encode(self.history).decode('ascii'), summary=self.summary())

    @classmethod
    def replay(cls, record: dict) -> Game:
        """Re-drop everything, including practice selections. Never trust a saved board."""
        try:
            if record['version'] != RECORD_VERSION:
                raise ValueError('Unsupported game format. Expected a 5D replay.')
            summary = record['summary']
            if type(summary['seed']) is not int:
                raise ValueError('Invalid seed.')
            state = cls(summary['seed'], summary['piece_set'])
            data = base64.b64decode(record['drops'], validate=True)
            for index, rotation, x, y, z, w, v in DROP.iter_unpack(data):
                piece = PIECE_NAMES[index]
                if piece != state.current:
                    state.use_practice_piece(piece)
                state.commit(Move(state.board, piece, rotation, x, y, z, w, v))
            if state.current != record['current']:
                state.use_practice_piece(record['current'])
            if state.next_piece != record['next_piece'] or state.summary() != summary:
                raise ValueError('Replay does not match the recorded game.')
            return state
        except (IndexError, KeyError, TypeError, struct.error) as error:
            raise ValueError('Invalid 5D replay.') from error
