"""Self-play datasets. Positions are labeled by an expert's search distribution."""

from __future__ import annotations

import numpy as np

from .engine import N, Board


def generate_games(expert, n_games: int, seed: int, explore: float = 0.1, n: int = N, openings=None):
    """Play `n_games` games. Each non-forced position is labeled with the expert policy.

    With probability `explore` the move actually played is uniform random, so the
    games are not all the same line. The stored policy is always the expert's.
    """
    rng = np.random.default_rng(seed)
    if openings is None:
        openings = [(r, c) for r in range(2, n - 2) for c in range(2, n - 2)]
    boards, players, pis, zs, game_ids = [], [], [], [], []
    lengths = []
    for g in range(n_games):
        state = Board(n)
        opening = openings[int(rng.integers(len(openings)))]
        state.play(*opening)
        pending = []
        guard = 0
        while state.winner == 0 and guard < n * n:
            player = int(state.to_move)
            move = expert.select(state, rng)
            policy = expert.last_policy
            if policy is None:
                policy = np.zeros(n * n, dtype=np.float64)
                policy[move[0] * n + move[1]] = 1.0
            pending.append((state.board.copy(), player, policy))
            if rng.random() < explore:
                legal = state.legal()
                move = legal[int(rng.integers(len(legal)))]
            state.play(int(move[0]), int(move[1]))
            guard += 1
        winner = int(state.winner)
        for board, player, policy in pending:
            boards.append(board)
            players.append(player)
            pis.append(policy.astype(np.float32))
            zs.append(1.0 if winner == player else -1.0)
            game_ids.append(g)
        lengths.append(int(state.moves))
    return {
        "boards": np.stack(boards).astype(np.int8),
        "players": np.array(players, dtype=np.int8),
        "pi": np.stack(pis).astype(np.float32),
        "z": np.array(zs, dtype=np.float32),
        "game_id": np.array(game_ids, dtype=np.int32),
        "lengths": lengths,
    }
