"""Search agents for Hex: random, alpha-beta, UCT, and policy-value MCTS."""

from __future__ import annotations

import math

import numpy as np

from .engine import Board, connection_distance, heuristic_scores, random_playout_winner, winner_of


class RandomAgent:
    name = "random"

    def select(self, state: Board, rng: np.random.Generator):
        legal = state.legal()
        return legal[int(rng.integers(len(legal)))]


class AlphaBetaAgent:
    """Depth-limited negamax. Moves are limited to the best `beam` heuristic candidates."""

    def __init__(self, depth: int = 2, beam: int = 6):
        self.depth = depth
        self.beam = beam
        self.name = f"alphabeta-d{depth}-b{beam}"
        self.last_policy = None

    def select(self, state: Board, rng: np.random.Generator):
        board = state.board
        player = int(state.to_move)
        n = state.n
        scores = heuristic_scores(board, player)
        moves = top_moves(scores, n, self.beam, rng)
        scored = []
        best_val = -1e18
        best_moves = []
        for r, c in moves:
            board[r, c] = player
            if self.depth == 1:
                val = terminal_or_heuristic(board, player)
            else:
                val = -negamax(board, 3 - player, self.depth - 1, -1e18, 1e18, self.beam, rng)
            board[r, c] = 0
            scored.append(((r, c), val))
            if val > best_val + 1e-6:
                best_val = val
                best_moves = [(r, c)]
            elif abs(val - best_val) <= 1e-6:
                best_moves.append((r, c))
        self.last_policy = _score_policy(scored, n, temperature=2.0)
        return best_moves[int(rng.integers(len(best_moves)))]


class UCTAgent:
    """MCTS with UCB1 and uniform random playouts.

    At a 121-move opening, a few dozen simulations cannot revisit every move, so
    each node expands only the `width` best shortest-path candidates. Rollouts
    still use uniform random play, and the heuristic is not the value estimate.
    """

    def __init__(self, sims: int = 40, c: float = 1.4, width: int = 12, collect_visits: bool = False):
        self.sims = sims
        self.c = c
        self.width = width
        self.collect_visits = collect_visits
        self.last_visits = None
        self.last_policy = None
        self.name = f"uct-s{sims}-c{c}-w{width}"

    def select(self, state: Board, rng: np.random.Generator):
        root = _Node()
        expand_heuristic(root, state, self.width, rng)
        player = int(state.to_move)
        base = int(rng.integers(1, 2**30))
        for s in range(self.sims):
            uct_search(root, state, player, self.c, self.width, rng, base + s * 997)
        move = most_visited(root, rng)
        self.last_visits = visit_distribution(root, state.n)
        self.last_policy = self.last_visits
        return move


class PVMCTSAgent:
    """PUCT search. Leaf positions are scored by the network instead of a rollout."""

    def __init__(self, net, feature_mode: str = "edges", sims: int = 24, c_puct: float = 1.5, device: str = "cpu"):
        self.net = net
        self.feature_mode = feature_mode
        self.sims = sims
        self.c_puct = c_puct
        self.device = device
        self.name = f"pv-s{sims}-c{c_puct}-{feature_mode}"

    def select(self, state: Board, rng: np.random.Generator):
        from .model import policy_value

        root = _Node()
        priors, _value = policy_value(self.net, state.board, state.to_move, self.feature_mode, self.device)
        expand_priors(root, state, priors)
        player = int(state.to_move)
        for _ in range(self.sims):
            pv_search(root, state, player, self.c_puct, self.net, self.feature_mode, self.device)
        return most_visited(root, rng)


class GreedyNetAgent:
    """Plays the network's highest-probability legal move. No search."""

    def __init__(self, net, feature_mode: str = "edges", device: str = "cpu"):
        self.net = net
        self.feature_mode = feature_mode
        self.device = device
        self.name = f"greedy-{feature_mode}"

    def select(self, state: Board, rng: np.random.Generator):
        from .model import policy_value

        priors, _value = policy_value(self.net, state.board, state.to_move, self.feature_mode, self.device)
        best, best_p = None, -1.0
        for r, c in state.legal():
            p = float(priors[r * state.n + c])
            if p > best_p:
                best, best_p = (r, c), p
        return best


class _Node:
    __slots__ = ("visits", "value", "prior", "children")

    def __init__(self, prior: float = 0.0):
        self.visits = 0
        self.value = 0.0
        self.prior = prior
        self.children = {}


def _score_policy(scored, n, temperature):
    pi = np.zeros(n * n, dtype=np.float64)
    vals = np.array([v for _, v in scored], dtype=np.float64)
    vals = vals - vals.max()
    weights = np.exp(np.clip(vals / temperature, -50, 50))
    weights /= weights.sum()
    for (move, _), weight in zip(scored, weights):
        pi[move[0] * n + move[1]] = weight
    return pi


def top_moves(scores: np.ndarray, n: int, beam: int, rng: np.random.Generator):
    order = np.argsort(-scores)
    moves = []
    for idx in order[:beam]:
        if scores[idx] < -1e8:
            break
        moves.append((int(idx) // n, int(idx) % n))
    if not moves:
        legal = np.flatnonzero(scores > -1e8)
        idx = int(legal[int(rng.integers(len(legal)))])
        moves.append((idx // n, idx % n))
    return moves


def terminal_or_heuristic(board: np.ndarray, player: int) -> float:
    w = int(winner_of(board))
    if w == player:
        return 1e5
    if w != 0:
        return -1e5
    own = int(connection_distance(board, player))
    opp = int(connection_distance(board, 3 - player))
    if own == 0:
        return 1e5
    if opp == 0:
        return -1e5
    return float(opp - own)


def negamax(board, player, depth, alpha, beta, beam, rng) -> float:
    w = int(winner_of(board))
    if w == player:
        return 1e5
    if w != 0:
        return -1e5
    if depth == 0:
        return terminal_or_heuristic(board, player)
    scores = heuristic_scores(board, player)
    moves = top_moves(scores, board.shape[0], beam, rng)
    best = -1e18
    for r, c in moves:
        board[r, c] = player
        val = -negamax(board, 3 - player, depth - 1, -beta, -alpha, beam, rng)
        board[r, c] = 0
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def expand_heuristic(node: _Node, state: Board, width: int, rng: np.random.Generator):
    scores = heuristic_scores(state.board, int(state.to_move))
    moves = top_moves(scores, state.n, min(width, len(state.legal())), rng)
    prior = 1.0 / len(moves)
    for move in moves:
        node.children[move] = _Node(prior)


def expand_priors(node: _Node, state: Board, priors: np.ndarray):
    legal = state.legal()
    raw = np.array([priors[r * state.n + c] for r, c in legal], dtype=np.float64)
    raw = np.clip(raw, 1e-8, None)
    raw /= raw.sum()
    for (r, c), p in zip(legal, raw):
        node.children[(r, c)] = _Node(float(p))


def uct_search(node, state, player, c, width, rng, seed):
    if state.winner:
        # Count the visit so a game-ending move can win the final visit-count vote.
        result = 1.0 if state.winner == player else -1.0
        node.visits += 1
        node.value += result
        return result
    # First visit evaluates the node with a rollout. The next visit expands it,
    # so later simulations actually grow a tree instead of repeating one ply.
    if not node.children:
        if node.visits == 0:
            w = int(random_playout_winner(state.board, player, seed))
            result = 1.0 if w == player else -1.0
            node.visits = 1
            node.value = result
            return result
        expand_heuristic(node, state, width, rng)
    move, child = select_uct(node, c, rng)
    nxt = state.clone()
    nxt.play(*move)
    result = -uct_search(child, nxt, 3 - player, c, width, rng, seed + 104729)
    node.visits += 1
    node.value += result
    return result


def pv_search(node, state, player, c_puct, net, feature_mode, device):
    from .model import policy_value

    if state.winner:
        result = 1.0 if state.winner == player else -1.0
        node.visits += 1
        node.value += result
        return result
    if not node.children:
        priors, value = policy_value(net, state.board, player, feature_mode, device)
        expand_priors(node, state, priors)
        node.visits += 1
        node.value += float(value)
        return float(value)
    move, child = select_puct(node, c_puct)
    nxt = state.clone()
    nxt.play(*move)
    result = -pv_search(child, nxt, 3 - player, c_puct, net, feature_mode, device)
    node.visits += 1
    node.value += result
    return result


def select_uct(node, c, rng):
    logn = math.log(max(node.visits, 1))
    best_score = -1e18
    best = []
    for move, child in node.children.items():
        if child.visits == 0:
            score = 1e9
        else:
            q = -child.value / child.visits
            score = q + c * math.sqrt(logn / child.visits)
        if score > best_score + 1e-12:
            best_score = score
            best = [move]
        elif abs(score - best_score) <= 1e-12:
            best.append(move)
    choice = best[int(rng.integers(len(best)))]
    return choice, node.children[choice]


def select_puct(node, c_puct):
    sqrtn = math.sqrt(max(node.visits, 1))
    best_score = -1e18
    best_move = None
    for move, child in node.children.items():
        q = 0.0 if child.visits == 0 else -child.value / child.visits
        score = q + c_puct * child.prior * sqrtn / (1.0 + child.visits)
        if score > best_score:
            best_score = score
            best_move = move
    return best_move, node.children[best_move]


def most_visited(node, rng):
    best_v = -1
    best = []
    for move, child in node.children.items():
        if child.visits > best_v:
            best_v = child.visits
            best = [move]
        elif child.visits == best_v:
            best.append(move)
    return best[int(rng.integers(len(best)))]


def visit_distribution(node, n):
    pi = np.zeros(n * n, dtype=np.float64)
    total = 0.0
    for (r, c), child in node.children.items():
        pi[r * n + c] = child.visits
        total += child.visits
    if total > 0:
        pi /= total
    return pi
