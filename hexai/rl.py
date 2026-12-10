"""Stage 2 of the study: self play reinforcement learning by Expert Iteration.

The imitation network from stage 1 is generation 0. Each generation then
  1. plays self play games with PV-MCTS and the current best network, adding
     Dirichlet noise to the root priors and sampling the first moves in
     proportion to visit counts, and stores every position with its visit
     distribution and the final result,
  2. continues training a copy of the best network on a sliding window of the
     most recent positions, keeping the epoch with the lowest validation loss on
     held out self play games,
  3. plays the candidate against the current best network. The candidate
     replaces it only if it wins more than 55 percent of the games, the gating
     rule from the proposal,
  4. plays the candidate against the chosen alpha beta agent, both with search
     and as a greedy policy, which gives the learning curve.

Writes results/stage2.json, results/rl/gen*_selfplay.npz and checkpoints/rl_gen*.pt,
and copies the best network to checkpoints/final.pt.

Usage:
    python -m hexai.rl
    HEX_QUICK=1 python -m hexai.rl
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .agents import _Node, expand_priors, pv_search
from .engine import N, Board
from .model import encode_board, load_checkpoint, policy_value, save_checkpoint, train_net
from .runner import make_openings, run_jobs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CK = ROOT / "checkpoints"
QUICK = os.environ.get("HEX_QUICK") == "1"

CFG = dict(
    generations=3, games_per_gen=120, sims=32, c_puct=1.5, temp_moves=10,
    dirichlet_alpha=0.15, noise_frac=0.25, window=40_000, epochs=3, steps_per_epoch=120,
    gate_openings=15, gate_threshold=0.55, eval_openings=15,
)
if QUICK:
    CFG.update(generations=2, games_per_gen=4, sims=8, window=2_000, epochs=1, steps_per_epoch=3,
               gate_openings=2, eval_openings=2)


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def selfplay_games(ck_path, n_games, seed, cfg):
    """PV-MCTS self play. Returns positions in the same format as selfplay.generate_games."""
    torch.set_num_threads(1)
    net, mode, _ = load_checkpoint(ck_path)
    rng = np.random.default_rng(seed)
    openings = [(r, c) for r in range(2, N - 2) for c in range(2, N - 2)]
    boards, players, pis, zs, gids, lengths = [], [], [], [], [], []
    for g in range(n_games):
        state = Board(N)
        state.play(*openings[int(rng.integers(len(openings)))])
        pending = []
        while state.winner == 0:
            player = int(state.to_move)
            root = _Node()
            priors, _ = policy_value(net, state.board, player, mode)
            expand_priors(root, state, priors)
            children = list(root.children.values())
            if cfg["noise_frac"] > 0 and len(children) > 1:
                eta = rng.dirichlet([cfg["dirichlet_alpha"]] * len(children))
                for child, e in zip(children, eta):
                    child.prior = (1 - cfg["noise_frac"]) * child.prior + cfg["noise_frac"] * e
            for _ in range(cfg["sims"]):
                pv_search(root, state, player, cfg["c_puct"], net, mode, "cpu")
            moves = list(root.children)
            visits = np.array([root.children[m].visits for m in moves], dtype=np.float64)
            pi = np.zeros(N * N, dtype=np.float32)
            for (r, c), v in zip(moves, visits):
                pi[r * N + c] = v
            pi /= pi.sum()
            pending.append((state.board.copy(), player, pi))
            if state.moves < cfg["temp_moves"]:
                idx = int(rng.choice(len(moves), p=visits / visits.sum()))
            else:
                top = np.flatnonzero(visits == visits.max())
                idx = int(top[int(rng.integers(len(top)))])
            state.play(*moves[idx])
        for board, player, pi in pending:
            boards.append(board)
            players.append(player)
            pis.append(pi)
            zs.append(1.0 if state.winner == player else -1.0)
            gids.append(g)
        lengths.append(int(state.moves))
    return {"boards": np.stack(boards).astype(np.int8), "players": np.array(players, dtype=np.int8),
            "pi": np.stack(pis), "z": np.array(zs, dtype=np.float32), "game_id": np.array(gids, dtype=np.int32),
            "lengths": lengths}


def _sp_worker(args):
    return selfplay_games(*args)


def parallel_selfplay(ck_path, n_games, seed, cfg, workers=2):
    sizes = [n_games // workers + (1 if i < n_games % workers else 0) for i in range(workers)]
    jobs = [(str(ck_path), k, seed + 1000 * i, cfg) for i, k in enumerate(sizes) if k > 0]
    with mp.get_context("fork").Pool(len(jobs)) as pool:
        parts = pool.map(_sp_worker, jobs)
    out, offset, lengths = {k: [] for k in ("boards", "players", "pi", "z", "game_id")}, 0, []
    for part, k in zip(parts, sizes):
        for key in out:
            out[key].append(part[key] + (offset if key == "game_id" else 0))
        lengths += part["lengths"]
        offset += k
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["lengths"] = lengths
    return out


def _encode(data, mode):
    return np.stack([encode_board(b, int(p), mode) for b, p in zip(data["boards"], data["players"])]).astype(np.float32)


def _window(datasets, size):
    """Concatenate datasets oldest first with increasing game ids, keep the newest `size` positions."""
    parts, offset = [], 0
    for d in datasets:
        part = {k: d[k] for k in ("boards", "players", "pi", "z", "game_id")}
        part["game_id"] = part["game_id"] + offset
        offset = int(part["game_id"].max()) + 1
        parts.append(part)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(data["z"]) > size:
        # cut at a game boundary so no game is split
        start = len(data["z"]) - size
        first_game = data["game_id"][start]
        keep = data["game_id"] > first_game
        data = {k: v[keep] for k, v in data.items()}
    return data


def _wins(m):
    return {k: m[k] for k in ("a", "b", "games", "wins_a", "win_rate_a", "wilson_low", "wilson_high", "binom_p",
                              "seconds_per_move_a", "seconds_per_move_b")}


def run():
    (OUT / "rl").mkdir(parents=True, exist_ok=True)
    stage1 = json.loads((OUT / "stage1.json").read_text())
    depth = stage1["depth"]["chosen"]
    lr = stage1["learning_rate"]["chosen"]
    ab_spec = ("alphabeta", depth, 6)
    cfg = dict(CFG)
    t0 = time.perf_counter()

    best = CK / "rl_gen0.pt"
    shutil.copy(CK / "imitation.pt", best)
    net, mode, _ = load_checkpoint(best)
    raw = np.load(OUT / "alphabeta_selfplay.npz")
    imitation = {k: raw[k] for k in raw.files}
    history, datasets = [], [imitation]

    def evaluate(g, path):
        jobs = [{"a": ("pv", str(path), cfg["sims"], cfg["c_puct"]), "b": ab_spec,
                 "openings": make_openings(cfg["eval_openings"], 500), "seed": 600 + g},
                {"a": ("greedy", str(path)), "b": ab_spec,
                 "openings": make_openings(cfg["eval_openings"], 500), "seed": 700 + g}]
        pv, greedy = run_jobs(jobs, log=_log)
        return _wins(pv), _wins(greedy)

    pv0, gr0 = evaluate(0, best)
    history.append({"generation": 0, "accepted": True, "best_generation": 0, "vs_alphabeta_pv": pv0,
                    "vs_alphabeta_greedy": gr0})
    best_gen = 0

    for g in range(1, cfg["generations"] + 1):
        t = time.perf_counter()
        sp = parallel_selfplay(best, cfg["games_per_gen"], seed=1000 * g, cfg=cfg)
        np.savez_compressed(OUT / "rl" / f"gen{g}_selfplay.npz", **{k: np.asarray(v) for k, v in sp.items()})
        sp_seconds = time.perf_counter() - t
        first = np.flatnonzero(np.r_[True, sp["game_id"][1:] != sp["game_id"][:-1]])
        black_wins = float(np.mean([(sp["z"][i] > 0) == (sp["players"][i] == 1) for i in first]))
        _log(f"gen {g}: {len(sp['lengths'])} self play games, {len(sp['z'])} positions, "
             f"mean length {np.mean(sp['lengths']):.1f}, black wins {black_wins:.2f}, {sp_seconds:.0f}s")
        datasets.append(sp)

        data = _window(datasets, cfg["window"])
        feats = _encode(data, mode)
        cand, _, _ = load_checkpoint(best)
        t = time.perf_counter()
        torch.set_num_threads(2)
        hist = train_net(cand, feats, data["pi"], data["z"], data["game_id"], lr=lr, epochs=cfg["epochs"],
                         batch_size=128, seed=g, keep_best=True, max_steps_per_epoch=cfg["steps_per_epoch"])
        train_seconds = time.perf_counter() - t
        cand_path = CK / f"rl_gen{g}.pt"
        ck = torch.load(best, map_location="cpu", weights_only=False)
        save_checkpoint(cand, cand_path, ck["arch"], ck["mode"], generation=g, parent=best.name)
        bestrow = min(hist, key=lambda r: r["val_loss"])
        _log(f"  trained in {train_seconds:.0f}s, best epoch {bestrow['epoch']}, val {bestrow['val_loss']:.3f} "
             f"value mse {bestrow['val_value_mse']:.3f} policy acc {bestrow['val_policy_acc']:.3f}")

        gate = run_jobs([{"a": ("pv", str(cand_path), cfg["sims"], cfg["c_puct"]),
                          "b": ("pv", str(best), cfg["sims"], cfg["c_puct"]),
                          "openings": make_openings(cfg["gate_openings"], 800 + g), "seed": 900 + g}], log=_log)[0]
        accepted = gate["win_rate_a"] > cfg["gate_threshold"]
        pv_eval, greedy_eval = evaluate(g, cand_path)
        if accepted:
            best, best_gen = cand_path, g
        _log(f"  gate {gate['wins_a']}/{gate['games']}: {'accepted' if accepted else 'rejected'}; best is gen {best_gen}")
        history.append({"generation": g, "accepted": accepted, "best_generation": best_gen,
                        "selfplay_games": len(sp["lengths"]), "selfplay_positions": int(len(sp["z"])),
                        "mean_game_length": float(np.mean(sp["lengths"])), "black_win_rate": black_wins,
                        "mean_target_max_prob": float(sp["pi"].max(1).mean()),
                        "window_positions": int(len(data["z"])), "selfplay_seconds": sp_seconds,
                        "train_seconds": train_seconds, "train_history": hist, "best_epoch": bestrow,
                        "gate": _wins(gate), "vs_alphabeta_pv": pv_eval, "vs_alphabeta_greedy": greedy_eval})
        (OUT / "stage2.json").write_text(json.dumps({"config": cfg, "lr": lr, "alphabeta_depth": depth,
                                                     "history": history, "final_generation": best_gen}, indent=1))

    shutil.copy(best, CK / "final.pt")
    out = {"config": cfg, "lr": lr, "alphabeta_depth": depth, "history": history, "final_generation": best_gen,
           "seconds": round(time.perf_counter() - t0, 1)}
    (OUT / "stage2.json").write_text(json.dumps(out, indent=1))
    _log(f"stage 2 done in {out['seconds']}s, final network is generation {best_gen}")
    return out


if __name__ == "__main__":
    run()
