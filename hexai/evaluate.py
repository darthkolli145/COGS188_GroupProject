"""Match runner, Wilson intervals, binomial tests, and Elo ratings."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest

from .engine import N, Board

# Spread-out first moves. Each match plays every opening twice, once with each agent as black.
OPENINGS = [
    (5, 5), (4, 5), (5, 4), (6, 5), (5, 6),
    (4, 4), (6, 6), (3, 5), (7, 5), (5, 3),
]


def wilson_interval(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = wins / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def play_game(black, white, rng, n: int = N, opening=None):
    state = Board(n)
    think = {1: 0.0, 2: 0.0}
    moves_played = {1: 0, 2: 0}
    if opening is not None:
        state.play(int(opening[0]), int(opening[1]))
        moves_played[1] += 1
    guard = 0
    while state.winner == 0 and guard < n * n:
        agent = black if state.to_move == 1 else white
        player = state.to_move
        t0 = time.perf_counter()
        move = agent.select(state, rng)
        think[player] += time.perf_counter() - t0
        state.play(int(move[0]), int(move[1]))
        moves_played[player] += 1
        guard += 1
    return {
        "winner": int(state.winner),
        "moves": int(state.moves),
        "think": think,
        "moves_played": moves_played,
    }


def play_match(agent_a, agent_b, n_games: int, rng, openings=None):
    """Play `n_games` games, alternating who is black. Returns wins for A."""
    openings = openings or OPENINGS
    wins_a = 0
    think_a = 0.0
    think_b = 0.0
    moves_a = 0
    moves_b = 0
    records = []
    for i in range(n_games):
        # Consecutive games share an opening and swap colours, so every opening is paired.
        opening = openings[(i // 2) % len(openings)]
        a_is_black = (i % 2 == 0)
        black, white = (agent_a, agent_b) if a_is_black else (agent_b, agent_a)
        game = play_game(black, white, rng, opening=opening)
        a_won = (game["winner"] == 1 and a_is_black) or (game["winner"] == 2 and not a_is_black)
        if a_won:
            wins_a += 1
        if a_is_black:
            think_a += game["think"][1]
            think_b += game["think"][2]
            moves_a += game["moves_played"][1]
            moves_b += game["moves_played"][2]
        else:
            think_a += game["think"][2]
            think_b += game["think"][1]
            moves_a += game["moves_played"][2]
            moves_b += game["moves_played"][1]
        records.append({"a_black": a_is_black, "winner": game["winner"], "a_won": a_won, "opening": opening})
    low, high = wilson_interval(wins_a, n_games)
    test = binomtest(wins_a, n_games, 0.5, alternative="two-sided")
    return {
        "a": agent_a.name,
        "b": agent_b.name,
        "games": n_games,
        "wins_a": wins_a,
        "win_rate_a": wins_a / n_games,
        "wilson_low": low,
        "wilson_high": high,
        "binom_p": float(test.pvalue),
        "seconds_per_move_a": think_a / max(moves_a, 1),
        "seconds_per_move_b": think_b / max(moves_b, 1),
        "games_log": records,
    }


def fit_elo(pairs, anchor: str | None = None, prior_sd: float = 400.0):
    """Elo ratings with a Gaussian prior.

    A sweep (one agent wins every game) makes unregularized maximum likelihood
    unbounded, so each rating has an independent N(0, prior_sd^2) prior and the
    anchor rating is fixed at 0.
    """
    names = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    index = {name: i for i, name in enumerate(names)}
    if anchor is None or anchor not in index:
        anchor = names[0]

    def nll(free):
        ratings = np.zeros(len(names))
        cursor = 0
        for i, name in enumerate(names):
            if name == anchor:
                continue
            ratings[i] = free[cursor]
            cursor += 1
        loss = 0.0
        for winner, loser in pairs:
            ra = ratings[index[winner]]
            rb = ratings[index[loser]]
            p = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
            loss -= math.log(max(p, 1e-12))
        loss += 0.5 * float(np.sum((ratings / prior_sd) ** 2))
        return loss

    result = minimize(nll, np.zeros(len(names) - 1), method="L-BFGS-B")
    ratings = {}
    cursor = 0
    for name in names:
        if name == anchor:
            ratings[name] = 0.0
        else:
            ratings[name] = float(result.x[cursor])
            cursor += 1
    return {
        "ratings": ratings,
        "anchor": anchor,
        "success": bool(result.success),
        "prior": "independent N(0, 400^2) on every rating, with the anchor fixed at 0",
        "note": "Unregularized maximum likelihood is unbounded when an agent wins every game, so ratings use this prior.",
    }
