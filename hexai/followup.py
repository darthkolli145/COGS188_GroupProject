"""How much imitation data the network needs.

Retrains the chosen architecture on the first 188, 750 and 3,000
games of the stage 1 alpha beta pool, with the same training budget, and plays each
greedy network against the random player and against the chosen alpha beta agent.
Each match uses 15 openings, each played once with each colour.

Writes results/followup.json. Usage: python -m hexai.followup
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch

from .model import build_net, encode_board, save_checkpoint, train_net
from .runner import make_openings, run_jobs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CK = ROOT / "checkpoints"
QUICK = os.environ.get("HEX_QUICK") == "1"
SIZES = (188, 750, 3000) if not QUICK else (4, 8)

_DATA = {}


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _train(args):
    n_games, arch, mode, lr, epochs, steps = args
    torch.set_num_threads(1)
    data = _DATA["pool"]
    keep = data["game_id"] < n_games
    sub = {k: v[keep] for k, v in data.items() if k != "lengths"}
    feats = np.stack([encode_board(b, int(p), mode) for b, p in zip(sub["boards"], sub["players"])]).astype(np.float32)
    torch.manual_seed(0)
    net = build_net(arch, mode)
    hist = train_net(net, feats, sub["pi"], sub["z"], sub["game_id"], lr=lr, epochs=epochs, batch_size=128,
                     seed=0, keep_best=True, max_steps_per_epoch=steps)
    path = CK / f"size_{n_games}.pt"
    save_checkpoint(net, path, arch, mode, games=n_games)
    return {"games": n_games, "positions": int(keep.sum()), "best": min(hist, key=lambda r: r["val_loss"]),
            "path": str(path)}


def run():
    t0 = time.perf_counter()
    s1 = json.loads((OUT / "stage1.json").read_text())
    arch, mode, lr = s1["architecture"]["chosen"], s1["feature_selection"]["chosen"], s1["learning_rate"]["chosen"]
    epochs, steps = s1["architecture"]["epochs"], s1["architecture"]["steps_per_epoch"]
    raw = np.load(OUT / "alphabeta_selfplay.npz")
    _DATA["pool"] = {k: raw[k] for k in raw.files}
    _log(f"training {len(SIZES)} networks")
    with mp.get_context("fork").Pool(2) as pool:
        rows = pool.map(_train, [(n, arch, mode, lr, epochs, steps) for n in SIZES], chunksize=1)
    openings = make_openings(15 if not QUICK else 2, 9000)
    ab = ("alphabeta", s1["depth"]["chosen"], 6)
    jobs = []
    for r in rows:
        jobs.append({"a": ("greedy", r["path"]), "b": ("random",), "openings": openings, "seed": 91_000 + r["games"],
                     "tags": {"vs": "random", "train_games": r["games"]}})
        jobs.append({"a": ("greedy", r["path"]), "b": ab, "openings": openings, "seed": 92_000 + r["games"],
                     "tags": {"vs": "alphabeta", "train_games": r["games"]}})
    matches = run_jobs(jobs, log=_log)
    for r in rows:
        for m in matches:
            if m["train_games"] == r["games"]:
                r[f"vs_{m['vs']}"] = {k: v for k, v in m.items() if k != "games_log"}
        os.remove(r.pop("path"))
    out = {"arch": arch, "mode": mode, "lr": lr, "epochs": epochs, "steps_per_epoch": steps, "rows": rows,
           "seconds": round(time.perf_counter() - t0, 1)}
    (OUT / "followup.json").write_text(json.dumps(out, indent=1))
    _log(f"followup done in {out['seconds']}s")
    return out


if __name__ == "__main__":
    run()
