"""Stage 1 of the study: the imitation network and the classical baselines.

Writes results/stage1.json, results/alphabeta_selfplay.npz, results/uct_selfplay.npz
and checkpoints/imitation.pt.

Steps
  1. Alpha beta self play data at the proposal's target of 3,000 games.
  2. Input feature selection, 3 planes against 6 planes, decided by a paired match.
  3. Network architecture sweep with 3 seeds, picked by the parsimony rule.
  4. Learning rate sweep with 3 seeds on the chosen architecture.
  5. Teacher comparison: alpha beta labels against UCT labels at equal data size.
  6. Alpha beta depth sweep, depths 2, 3 and 4.

Usage:
    python -m hexai.experiment
    HEX_QUICK=1 python -m hexai.experiment   # tiny run, for checking the pipeline
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch

from .agents import AlphaBetaAgent, UCTAgent
from .model import ARCHS, build_net, encode_board, n_params, save_checkpoint, train_net
from .runner import make_openings, run_jobs
from .selfplay import generate_games

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CK = ROOT / "checkpoints"
QUICK = os.environ.get("HEX_QUICK") == "1"
SEEDS = (0, 1, 2)


def _n(full, quick):
    return quick if QUICK else full


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _encode(data, mode):
    feats = [encode_board(board, int(player), mode) for board, player in zip(data["boards"], data["players"])]
    return np.stack(feats).astype(np.float32)


def _save_dataset(data, path):
    np.savez_compressed(path, boards=data["boards"], players=data["players"], pi=data["pi"], z=data["z"],
                        game_id=data["game_id"], lengths=np.array(data["lengths"], dtype=np.int32))


def _gen_worker(args):
    expert_spec, n_games, seed, explore = args
    kind = expert_spec[0]
    expert = AlphaBetaAgent(*expert_spec[1:]) if kind == "alphabeta" else UCTAgent(*expert_spec[1:])
    return generate_games(expert, n_games, seed=seed, explore=explore)


def generate_parallel(expert_spec, n_games, seed, explore, workers=2):
    """Split game generation over processes and renumber the game ids."""
    sizes = [n_games // workers + (1 if i < n_games % workers else 0) for i in range(workers)]
    jobs = [(expert_spec, k, seed + 1000 * i, explore) for i, k in enumerate(sizes) if k > 0]
    with mp.get_context("fork").Pool(len(jobs)) as pool:
        parts = pool.map(_gen_worker, jobs)
    out, offset = {k: [] for k in ("boards", "players", "pi", "z", "game_id")}, 0
    lengths = []
    for part, k in zip(parts, sizes):
        for key in out:
            out[key].append(part[key] + (offset if key == "game_id" else 0))
        lengths += part["lengths"]
        offset += k
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["lengths"] = lengths
    return out


# ---------------------------------------------------------------------------
# training jobs, run two at a time
# ---------------------------------------------------------------------------

_TRAIN = {}


def _train_job(args):
    key, arch, mode, lr, seed, epochs, steps = args
    torch.set_num_threads(1)
    data, feats = _TRAIN[key]
    torch.manual_seed(seed)
    net = build_net(arch, mode)
    t = time.perf_counter()
    hist = train_net(net, feats, data["pi"], data["z"], data["game_id"], lr=lr, epochs=epochs,
                     batch_size=128, seed=seed, keep_best=True, max_steps_per_epoch=steps)
    best = min(hist, key=lambda r: r["val_loss"])
    return {"arch": arch, "mode": mode, "lr": lr, "seed": seed, "params": n_params(net),
            "train_seconds": time.perf_counter() - t, "best": best, "history": hist,
            "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}


def train_many(jobs, workers=2):
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_train_job, jobs, chunksize=1)


def parsimony(rows, key="arch"):
    """Group runs by `key`, then keep the simplest group whose mean validation loss
    is within one standard error of the best group's mean."""
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    table = []
    for k, rs in groups.items():
        losses = np.array([r["best"]["val_loss"] for r in rs])
        table.append({key: k, "params": rs[0]["params"], "mean_val_loss": float(losses.mean()),
                      "se": float(losses.std(ddof=1) / np.sqrt(len(losses))) if len(losses) > 1 else 0.0,
                      "mean_val_value_mse": float(np.mean([r["best"]["val_value_mse"] for r in rs])),
                      "mean_val_policy_acc": float(np.mean([r["best"]["val_policy_acc"] for r in rs])),
                      "mean_train_seconds": float(np.mean([r["train_seconds"] for r in rs])),
                      "runs": len(rs)})
    best = min(table, key=lambda t: t["mean_val_loss"])
    threshold = best["mean_val_loss"] + best["se"]
    ok = [t for t in table if t["mean_val_loss"] <= threshold]
    chosen = min(ok, key=lambda t: (t["params"], t["mean_val_loss"]))
    return table, chosen[key], threshold


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "state_dict"} for r in rows]


def run():
    OUT.mkdir(exist_ok=True)
    CK.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    summary = {"quick": QUICK, "board_size": 11}
    epochs, steps = _n(4, 1), _n(120, 3)

    _log("1. alpha beta self play data")
    ab_games = _n(3000, 12)
    path = OUT / "alphabeta_selfplay.npz"
    cached = np.load(path) if path.exists() else None
    if cached is not None and len(cached["lengths"]) == ab_games:
        ab = {k: cached[k] for k in cached.files}
        ab["lengths"] = ab["lengths"].tolist()
    else:
        ab = generate_parallel(("alphabeta", 2, 6), ab_games, seed=0, explore=0.12)
        _save_dataset(ab, path)
    first = np.flatnonzero(np.r_[True, ab["game_id"][1:] != ab["game_id"][:-1]])
    summary["data"] = {
        "expert": "alpha beta depth 2, beam 6, 12 percent random exploration",
        "games": ab_games, "positions": int(len(ab["z"])),
        "mean_game_length": float(np.mean(ab["lengths"])),
        "mean_positions_per_game": float(len(ab["z"]) / ab_games),
        "black_win_rate": float(np.mean([(ab["z"][i] > 0) == (ab["players"][i] == 1) for i in first])),
        "z_mean": float(ab["z"].mean()),
    }
    _log(f"  {summary['data']}")

    _log("2. feature selection")
    feats = {m: _encode(ab, m) for m in ("basic", "edges")}
    _TRAIN["basic"], _TRAIN["edges"] = (ab, feats["basic"]), (ab, feats["edges"])
    rows = train_many([(m, "plain-3x32", m, 1e-3, 0, epochs, steps) for m in ("basic", "edges")])
    paths = {}
    for r in rows:
        net = build_net(r["arch"], r["mode"])
        net.load_state_dict(r["state_dict"])
        paths[r["mode"]] = CK / f"feature_{r['mode']}.pt"
        save_checkpoint(net, paths[r["mode"]], r["arch"], r["mode"])
    match = run_jobs([{"a": ("greedy", str(paths["edges"])), "b": ("greedy", str(paths["basic"])),
                       "openings": make_openings(_n(25, 3), 1), "seed": 10}], log=_log)[0]
    edges_better = match["wilson_low"] > 0.5
    chosen_mode = "edges" if edges_better else "basic"
    summary["feature_selection"] = {
        "runs": _strip(rows), "match_edges_as_a": {k: v for k, v in match.items() if k != "games_log"},
        "match_games": match["games_log"], "chosen": chosen_mode,
        "rule": "6 planes are used only if they win the paired match with a Wilson interval above one half",
    }
    for p in paths.values():
        p.unlink()
    _log(f"  chose {chosen_mode}")

    _log("3. architecture sweep, 3 seeds")
    feats_c = feats[chosen_mode]
    _TRAIN["chosen"] = (ab, feats_c)
    del feats
    arch_jobs = [("chosen", a, chosen_mode, 1e-3, s, epochs, steps) for a in ARCHS for s in SEEDS[: _n(3, 2)]]
    arch_rows = train_many(arch_jobs)
    arch_table, chosen_arch, arch_threshold = parsimony(arch_rows, "arch")
    for t in arch_table:
        _log(f"  {t}")
    _log(f"  chose {chosen_arch}")

    _log("4. learning rate sweep, 3 seeds")
    lr_jobs = [("chosen", chosen_arch, chosen_mode, 1e-4, s, epochs, steps) for s in SEEDS[: _n(3, 2)]]
    lr_rows = train_many(lr_jobs) + [r for r in arch_rows if r["arch"] == chosen_arch]
    lr_table = []
    for lr in (1e-3, 1e-4):
        losses = np.array([r["best"]["val_loss"] for r in lr_rows if r["lr"] == lr])
        lr_table.append({"lr": lr, "mean_val_loss": float(losses.mean()),
                         "se": float(losses.std(ddof=1) / np.sqrt(len(losses))),
                         "mean_val_policy_acc": float(np.mean([r["best"]["val_policy_acc"] for r in lr_rows if r["lr"] == lr])),
                         "mean_val_value_mse": float(np.mean([r["best"]["val_value_mse"] for r in lr_rows if r["lr"] == lr]))})
    chosen_lr = min(lr_table, key=lambda t: t["mean_val_loss"])["lr"]
    final = min([r for r in lr_rows if r["lr"] == chosen_lr], key=lambda r: r["best"]["val_loss"])
    net = build_net(chosen_arch, chosen_mode)
    net.load_state_dict(final["state_dict"])
    save_checkpoint(net, CK / "imitation.pt", chosen_arch, chosen_mode, lr=chosen_lr, seed=final["seed"],
                    source="alpha beta imitation")
    summary["architecture"] = {"table": arch_table, "chosen": chosen_arch, "threshold": arch_threshold,
                               "runs": _strip(arch_rows), "epochs": epochs, "steps_per_epoch": steps,
                               "rule": "simplest architecture whose mean validation loss is within one standard error of the best"}
    summary["learning_rate"] = {"table": lr_table, "chosen": chosen_lr, "runs": _strip(lr_rows)}
    summary["imitation_network"] = {"arch": chosen_arch, "mode": chosen_mode, "lr": chosen_lr, "seed": final["seed"],
                                    "params": final["params"], "best": final["best"], "history": final["history"]}
    _log(f"  chose lr {chosen_lr}, seed {final['seed']}, best epoch {final['best']['epoch']}")

    _log("5. teacher comparison")
    uct = generate_parallel(("uct", _n(200, 8), 1.4, 12), _n(100, 4), seed=1, explore=0.05)
    _save_dataset(uct, OUT / "uct_selfplay.npz")
    n_pos = len(uct["z"])
    keep_games = np.unique(ab["game_id"][:n_pos])
    ab_sub = {k: (v[np.isin(ab["game_id"], keep_games)] if k != "lengths" else v) for k, v in ab.items()}
    _TRAIN["uct"] = (uct, _encode(uct, chosen_mode))
    _TRAIN["ab_sub"] = (ab_sub, _encode(ab_sub, chosen_mode))
    t_rows = train_many([("uct", chosen_arch, chosen_mode, chosen_lr, 0, epochs, steps),
                         ("ab_sub", chosen_arch, chosen_mode, chosen_lr, 0, epochs, steps)])
    for r, name in zip(t_rows, ("teacher_uct", "teacher_ab")):
        net = build_net(chosen_arch, chosen_mode)
        net.load_state_dict(r["state_dict"])
        save_checkpoint(net, CK / f"{name}.pt", chosen_arch, chosen_mode)
    t_match = run_jobs([{"a": ("greedy", str(CK / "teacher_ab.pt")), "b": ("greedy", str(CK / "teacher_uct.pt")),
                         "openings": make_openings(_n(25, 3), 2), "seed": 11}], log=_log)[0]
    summary["teacher"] = {"uct_games": int(len(uct["lengths"])), "uct_positions": int(n_pos),
                          "ab_games": int(len(keep_games)), "ab_positions": int(len(ab_sub["z"])),
                          "runs": _strip(t_rows),
                          "match_ab_as_a": {k: v for k, v in t_match.items() if k != "games_log"}}

    _log("6. alpha beta depth sweep")
    depth_jobs = []
    for i, d1 in enumerate((2, 3, 4)):
        for d2 in (2, 3, 4)[i + 1:]:
            depth_jobs.append({"a": ("alphabeta", d2, 6), "b": ("alphabeta", d1, 6),
                               "openings": make_openings(_n(12, 2), 20 + d1 + d2), "seed": 20 + d1 * d2})
    depth = run_jobs(depth_jobs, log=_log)
    beaten = {m["b"] for m in depth if m["wilson_low"] > 0.5}
    chosen_depth = next(d for d in (2, 3, 4) if f"Alpha beta d{d}" not in beaten or d == 4)
    summary["depth"] = {"matches": depth, "chosen": chosen_depth,
                        "rule": "shallowest depth that no deeper search beats with a Wilson interval above one half"}
    _log(f"  chose depth {chosen_depth}")

    summary["seconds"] = round(time.perf_counter() - t0, 1)
    (OUT / "stage1.json").write_text(json.dumps(summary, indent=1))
    _log(f"stage 1 done in {summary['seconds']}s")
    return summary


if __name__ == "__main__":
    run()
