"""Hex on an n x n rhombus, with union-find win detection.

Black (1) connects the top row to the bottom row. White (2) connects the left
column to the right column. Neighbor offsets are the standard hex skew: each
cell (r, c) borders (r-1, c), (r-1, c+1), (r, c-1), (r, c+1), (r+1, c-1), and
(r+1, c). A finished board has exactly one winner.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def wrap(fn):
            return fn
        if args and callable(args[0]):
            return args[0]
        return wrap

N = 11
BLACK = 1
WHITE = 2
EMPTY = 0

# Virtual union-find nodes, appended after the n*n cells.
_NORTH, _SOUTH, _WEST, _EAST = 0, 1, 2, 3


def _deltas():
    return np.array(
        [[-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0]], dtype=np.int64
    )


DELTAS = _deltas()


@njit(cache=True)
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def _union(parent, a, b):
    ra = _find(parent, a)
    rb = _find(parent, b)
    if ra != rb:
        parent[rb] = ra


@njit(cache=True)
def _new_parent(n):
    size = n * n + 4
    parent = np.empty(size, dtype=np.int64)
    for i in range(size):
        parent[i] = i
    return parent


@njit(cache=True)
def _rebuild(board):
    n = board.shape[0]
    parent = _new_parent(n)
    for r in range(n):
        for c in range(n):
            stone = board[r, c]
            if stone != 0:
                _link(parent, board, r, c, stone)
    return parent


@njit(cache=True)
def _link(parent, board, r, c, stone):
    n = board.shape[0]
    idx = r * n + c
    if stone == 1:
        if r == 0:
            _union(parent, idx, n * n + 0)
        if r == n - 1:
            _union(parent, idx, n * n + 1)
    else:
        if c == 0:
            _union(parent, idx, n * n + 2)
        if c == n - 1:
            _union(parent, idx, n * n + 3)
    for k in range(6):
        rr = r + DELTAS[k, 0]
        cc = c + DELTAS[k, 1]
        if 0 <= rr < n and 0 <= cc < n and board[rr, cc] == stone:
            _union(parent, idx, rr * n + cc)


@njit(cache=True)
def _winner_from_parent(parent, n):
    base = n * n
    if _find(parent, base + 0) == _find(parent, base + 1):
        return 1
    if _find(parent, base + 2) == _find(parent, base + 3):
        return 2
    return 0


@njit(cache=True)
def winner_of(board):
    """Return 1, 2, or 0 if the game is not over."""
    return _winner_from_parent(_rebuild(board), board.shape[0])


@njit(cache=True)
def apply_move(board, parent, r, c, stone):
    """Place `stone` and return the winner after the move (0 if none)."""
    board[r, c] = stone
    _link(parent, board, r, c, stone)
    return _winner_from_parent(parent, board.shape[0])


@njit(cache=True)
def random_playout_winner(board, to_move, seed):
    """Finish a position with uniform random legal moves. Returns the winner."""
    n = board.shape[0]
    work = board.copy()
    parent = _rebuild(work)
    if _winner_from_parent(parent, n) != 0:
        return _winner_from_parent(parent, n)
    empties = np.empty(n * n, dtype=np.int64)
    count = 0
    for r in range(n):
        for c in range(n):
            if work[r, c] == 0:
                empties[count] = r * n + c
                count += 1
    np.random.seed(seed)
    for i in range(count - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        tmp = empties[i]
        empties[i] = empties[j]
        empties[j] = tmp
    player = to_move
    for i in range(count):
        cell = empties[i]
        r = cell // n
        c = cell - r * n
        work[r, c] = player
        _link(parent, work, r, c, player)
        w = _winner_from_parent(parent, n)
        if w != 0:
            return w
        player = 3 - player
    return _winner_from_parent(parent, n)


@njit(cache=True)
def edge_connected_masks(board):
    """Four boolean masks: black-north, black-south, white-west, white-east."""
    n = board.shape[0]
    parent = _rebuild(board)
    base = n * n
    north = _find(parent, base + 0)
    south = _find(parent, base + 1)
    west = _find(parent, base + 2)
    east = _find(parent, base + 3)
    bn = np.zeros((n, n), dtype=np.float64)
    bs = np.zeros((n, n), dtype=np.float64)
    ww = np.zeros((n, n), dtype=np.float64)
    we = np.zeros((n, n), dtype=np.float64)
    for r in range(n):
        for c in range(n):
            stone = board[r, c]
            if stone == 0:
                continue
            root = _find(parent, r * n + c)
            if stone == 1 and root == north:
                bn[r, c] = 1.0
            if stone == 1 and root == south:
                bs[r, c] = 1.0
            if stone == 2 and root == west:
                ww[r, c] = 1.0
            if stone == 2 and root == east:
                we[r, c] = 1.0
    return bn, bs, ww, we


@njit(cache=True)
def connection_distance(board, player):
    """Empty cells the player still needs in order to connect. 0 means connected."""
    n = board.shape[0]
    inf = n * n + 1
    dist = np.empty(n * n, dtype=np.int64)
    for i in range(n * n):
        dist[i] = inf
    # Bucket queue: edge costs are only 0 or 1, and the answer is at most n.
    maxd = n
    counts = np.zeros(maxd + 1, dtype=np.int64)
    nodes = np.empty((maxd + 1, n * n), dtype=np.int64)
    opp = 3 - player

    if player == 1:
        for c in range(n):
            stone = board[0, c]
            if stone == opp:
                continue
            d0 = 0 if stone == player else 1
            dist[c] = d0
            nodes[d0, counts[d0]] = c
            counts[d0] += 1
    else:
        for r in range(n):
            stone = board[r, 0]
            if stone == opp:
                continue
            cell = r * n
            d0 = 0 if stone == player else 1
            dist[cell] = d0
            nodes[d0, counts[d0]] = cell
            counts[d0] += 1

    for d in range(maxd + 1):
        i = 0
        while i < counts[d]:
            cur = nodes[d, i]
            i += 1
            if dist[cur] != d:
                continue
            r = cur // n
            c = cur - r * n
            for k in range(6):
                rr = r + DELTAS[k, 0]
                cc = c + DELTAS[k, 1]
                if rr < 0 or cc < 0 or rr >= n or cc >= n:
                    continue
                stone = board[rr, cc]
                if stone == opp:
                    continue
                step = 0 if stone == player else 1
                nd = d + step
                nxt = rr * n + cc
                if nd <= maxd and nd < dist[nxt]:
                    dist[nxt] = nd
                    nodes[nd, counts[nd]] = nxt
                    counts[nd] += 1
    best = inf
    if player == 1:
        for c in range(n):
            val = dist[(n - 1) * n + c]
            if val < best:
                best = val
    else:
        for r in range(n):
            val = dist[r * n + (n - 1)]
            if val < best:
                best = val
    return best


@njit(cache=True)
def heuristic_scores(board, player):
    """One-ply lookahead: opponent distance minus own distance after each move.

    Higher is better for `player`. Illegal cells are -1e9.
    """
    n = board.shape[0]
    scores = np.empty(n * n, dtype=np.float64)
    for r in range(n):
        for c in range(n):
            idx = r * n + c
            if board[r, c] != 0:
                scores[idx] = -1e9
                continue
            board[r, c] = player
            own = connection_distance(board, player)
            opp = connection_distance(board, 3 - player)
            board[r, c] = 0
            if own == 0:
                scores[idx] = 1e6
            elif opp == 0:
                scores[idx] = -1e6
            else:
                scores[idx] = float(opp - own)
    return scores


class Board:
    """Mutable Hex position. Copies are cheap (11x11 plus a parent array)."""

    def __init__(self, n: int = N, board: np.ndarray | None = None):
        self.n = n
        if board is None:
            self.board = np.zeros((n, n), dtype=np.int8)
        else:
            self.board = np.ascontiguousarray(board, dtype=np.int8)
        self.parent = _rebuild(self.board)
        self.to_move = BLACK
        self.winner = int(_winner_from_parent(self.parent, n))
        self.moves = 0

    def clone(self) -> "Board":
        other = Board.__new__(Board)
        other.n = self.n
        other.board = self.board.copy()
        other.parent = self.parent.copy()
        other.to_move = self.to_move
        other.winner = self.winner
        other.moves = self.moves
        return other

    def legal(self):
        rs, cs = np.where(self.board == 0)
        return list(zip(rs.tolist(), cs.tolist()))

    def play(self, r: int, c: int) -> int:
        if self.board[r, c] != 0:
            raise ValueError(f"cell {(r, c)} is occupied")
        if self.winner != 0:
            raise ValueError("game is already over")
        self.winner = int(apply_move(self.board, self.parent, int(r), int(c), int(self.to_move)))
        self.to_move = 3 - self.to_move
        self.moves += 1
        return self.winner


def play_move(board: np.ndarray, r: int, c: int, stone: int) -> np.ndarray:
    out = board.copy()
    out[r, c] = stone
    return out


def empty_cells(board: np.ndarray):
    rs, cs = np.where(board == 0)
    return list(zip(rs.tolist(), cs.tolist()))
