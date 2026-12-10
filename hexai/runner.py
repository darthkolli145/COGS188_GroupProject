"""Parallel match runner, opening sets and bootstrap Elo.

Agents are described by small tuples so they can be rebuilt inside worker
processes:
    ("random",)
    ("alphabeta", depth, beam)
    ("uct", sims, c, width)
    ("pv", checkpoint_path, sims, c_puct)
    ("greedy", checkpoint_path)
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np

from .evaluate import fit_elo, play_match

_NETS = {}
_JOBS = []


def make_openings(k: int, seed: int, n: int = 11):
    """k distinct first moves for Black, drawn from the whole board."""
    rng = np.random.default_rng(seed)
    cells = rng.choice(n * n, size=k, replace=False)
    return [(int(c) // n, int(c) % n) for c in cells]


def build_agent(spec):
    from .agents import AlphaBetaAgent, GreedyNetAgent, PVMCTSAgent, RandomAgent, UCTAgent
    from .model import load_checkpoint

    kind = spec[0]
    if kind == "random":
        return RandomAgent()
    if kind == "alphabeta":
        return AlphaBetaAgent(depth=spec[1], beam=spec[2])
    if kind == "uct":
        return UCTAgent(sims=spec[1], c=spec[2], width=spec[3])
    if spec[1] not in _NETS:
        _NETS[spec[1]] = load_checkpoint(spec[1])
    net, mode, _ = _NETS[spec[1]]
    if kind == "pv":
        agent = PVMCTSAgent(net, mode, sims=spec[2], c_puct=spec[3])
    elif kind == "greedy":
        agent = GreedyNetAgent(net, mode)
    else:
        raise ValueError(spec)
    return agent


def label(spec):
    kind = spec[0]
    if kind == "random":
        return "Random"
    if kind == "alphabeta":
        return f"Alpha beta d{spec[1]}"
    if kind == "uct":
        return f"UCT {spec[1]} c={spec[2]:g}"
    name = os.path.splitext(os.path.basename(spec[1]))[0]
    if kind == "pv":
        return f"PV MCTS {spec[2]} c={spec[3]:g} [{name}]"
    return f"Greedy [{name}]"


def _init():
    import torch
    torch.set_num_threads(1)


def _run(i):
    job = _JOBS[i]
    a, b = build_agent(job["a"]), build_agent(job["b"])
    t = time.perf_counter()
    m = play_match(a, b, 2 * len(job["openings"]), np.random.default_rng(job["seed"]), openings=job["openings"])
    m.update({"a": label(job["a"]), "b": label(job["b"]), "a_spec": list(job["a"]), "b_spec": list(job["b"]),
              "seed": job["seed"], "seconds": time.perf_counter() - t,
              "openings": [list(o) for o in job["openings"]]})
    m.update(job.get("tags", {}))
    for g in m["games_log"]:
        g["opening"] = list(g["opening"])
        g["a_black"] = bool(g["a_black"])
        g["a_won"] = bool(g["a_won"])
    return m


def run_jobs(jobs, workers: int = 2, log=print):
    """Each job: {"a": spec, "b": spec, "openings": [...], "seed": int, "tags": {...}}.
    Every opening is played twice, once with each agent as Black."""
    global _JOBS
    _JOBS = list(jobs)
    order = sorted(range(len(_JOBS)), key=lambda i: -_cost(_JOBS[i]))
    out = [None] * len(_JOBS)
    if workers == 1:
        _init()
        results = map(_run, order)
    else:
        pool = mp.get_context("fork").Pool(workers, initializer=_init)
        results = pool.imap(_run, order)
    for i, m in zip(order, results):
        out[i] = m
        log(f"  {m['a']} vs {m['b']}: {m['wins_a']}/{m['games']} "
            f"[{m['wilson_low']:.2f}, {m['wilson_high']:.2f}] ms/move "
            f"{m['seconds_per_move_a'] * 1e3:.1f}/{m['seconds_per_move_b'] * 1e3:.1f}")
    if workers != 1:
        pool.close()
        pool.join()
    return out


def _cost(job):
    def c(spec):
        if spec[0] == "uct":
            return spec[1] * 0.13
        if spec[0] == "pv":
            return spec[2] * 0.8
        if spec[0] == "alphabeta":
            return {1: 0.3, 2: 4, 3: 22, 4: 55}.get(spec[1], 60)
        return 0.5
    return (c(job["a"]) + c(job["b"])) * len(job["openings"])


def elo_pairs(matches):
    pairs = []
    for m in matches:
        for g in m["games_log"]:
            pairs.append((m["a"], m["b"]) if g["a_won"] else (m["b"], m["a"]))
    return pairs


def bootstrap_elo(matches, anchor: str, n_boot: int = 300, seed: int = 0):
    """Resample games within each match, refit, and return 2.5% and 97.5% quantiles."""
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        pairs = []
        for m in matches:
            log = m["games_log"]
            for j in rng.integers(0, len(log), len(log)):
                g = log[j]
                pairs.append((m["a"], m["b"]) if g["a_won"] else (m["b"], m["a"]))
        samples.append(fit_elo(pairs, anchor=anchor)["ratings"])
    names = samples[0].keys()
    return {n: (float(np.quantile([s[n] for s in samples], 0.025)),
                float(np.quantile([s[n] for s in samples], 0.975))) for n in names}
