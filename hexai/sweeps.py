"""Stage 3 of the study: search settings, with three replicates each.

Every setting plays the chosen alpha beta agent on three independent sets of ten
openings, and every opening is played once with each colour, so each setting gets
30 games. The proposal's grids are used:

  UCT exploration constant c          0.5, 1.0, 1.4, 2.0          at 200 simulations
  PUCT exploration constant c_puct     0.5, 1.0, 1.5, 2.0, 4.0     at 32 simulations
  simulations per move                 50, 100, 200, 400           for both searches

Simulation efficiency follows the proposal's definition: for PV-MCTS with N
simulations, find the smallest UCT budget N* that wins at least half of a
head to head match, and report N*/N.

Writes results/stage3.json. Usage: python -m hexai.sweeps
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from .evaluate import wilson_interval
from .runner import make_openings, run_jobs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FINAL = str(ROOT / "checkpoints" / "final.pt")
QUICK = os.environ.get("HEX_QUICK") == "1"
REPLICATES = (0, 1, 2) if not QUICK else (0,)
K = 5 if not QUICK else 1
WIDTH = 12


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _pooled(matches, key):
    """Pool replicate matches that share `key` and attach a Wilson interval."""
    rows = {}
    for m in matches:
        r = rows.setdefault(m[key], {key: m[key], "wins": 0, "games": 0, "sec_per_move": [], "replicates": []})
        r["wins"] += m["wins_a"]
        r["games"] += m["games"]
        r["sec_per_move"].append(m["seconds_per_move_a"])
        r["replicates"].append(m["win_rate_a"])
    out = []
    for r in rows.values():
        lo, hi = wilson_interval(r["wins"], r["games"])
        out.append({**r, "win_rate": r["wins"] / r["games"], "ci_low": lo, "ci_high": hi,
                    "sec_per_move": float(np.mean(r["sec_per_move"]))})
    return sorted(out, key=lambda r: r[key])


def _choose_constant(rows, default):
    """Best pooled win rate, unless its interval overlaps the default's, then the default."""
    best = max(rows, key=lambda r: r["win_rate"])
    base = next(r for r in rows if r["c"] == default)
    if best["c"] != default and best["ci_low"] > base["ci_high"]:
        return best["c"]
    if best["c"] != default and not (best["ci_low"] <= base["ci_high"] and base["ci_low"] <= best["ci_high"]):
        return best["c"]
    return default


def _choose_sims(rows):
    """Parsimony: fewest simulations whose interval overlaps the best setting's interval."""
    best = max(rows, key=lambda r: r["win_rate"])
    ok = [r for r in rows if r["ci_high"] >= best["ci_low"]]
    return min(ok, key=lambda r: r["sims"])["sims"]


def _strip(ms):
    return [{k: v for k, v in m.items() if k not in ("games_log",)} for m in ms]


def run():
    t0 = time.perf_counter()
    stage1 = json.loads((OUT / "stage1.json").read_text())
    depth = stage1["depth"]["chosen"]
    ref = ("alphabeta", depth, 6)
    sets = {r: make_openings(K, 3000 + r) for r in REPLICATES}

    def jobs_for(specs, tag):
        jobs = []
        for value, spec in specs:
            for r in REPLICATES:
                jobs.append({"a": spec, "b": ref, "openings": sets[r], "seed": 40_000 + 97 * r + len(jobs),
                             "tags": {tag: value, "replicate": r}})
        return jobs

    _log("exploration constants")
    uct_c = run_jobs(jobs_for([(c, ("uct", 200 if not QUICK else 20, c, WIDTH)) for c in (0.5, 1.0, 1.4, 2.0)], "c"),
                     log=_log)
    pv_c = run_jobs(jobs_for([(c, ("pv", FINAL, 32 if not QUICK else 8, c)) for c in (0.5, 1.0, 1.5, 2.0, 4.0)], "c"),
                    log=_log)
    uct_c_rows, pv_c_rows = _pooled(uct_c, "c"), _pooled(pv_c, "c")
    c_uct, c_pv = _choose_constant(uct_c_rows, 1.4), _choose_constant(pv_c_rows, 1.5)
    _log(f"  chose UCT c={c_uct}, PUCT c={c_pv}")

    _log("simulations per move")
    grid = (50, 100, 200, 400) if not QUICK else (8, 16)
    uct_s = run_jobs(jobs_for([(n, ("uct", n, c_uct, WIDTH)) for n in grid], "sims"), log=_log)
    pv_s = run_jobs(jobs_for([(n, ("pv", FINAL, n, c_pv)) for n in grid], "sims"), log=_log)
    uct_s_rows, pv_s_rows = _pooled(uct_s, "sims"), _pooled(pv_s, "sims")
    n_uct, n_pv = _choose_sims(uct_s_rows), _choose_sims(pv_s_rows)
    _log(f"  chose UCT {n_uct} simulations, PV-MCTS {n_pv} simulations")

    _log("simulation efficiency")
    eff_jobs = []
    for n in ((50,) if not QUICK else (8,)):
        for mult in (1, 4, 16):
            eff_jobs.append({"a": ("uct", n * mult, c_uct, WIDTH), "b": ("pv", FINAL, n, c_pv),
                             "openings": make_openings(8 if not QUICK else 1, 5000 + n), "seed": 50_000 + n * mult,
                             "tags": {"pv_sims": n, "uct_sims": n * mult, "ratio": mult}})
    eff = run_jobs(eff_jobs, log=_log)
    efficiency = []
    for n in sorted({m["pv_sims"] for m in eff}):
        rows = sorted([m for m in eff if m["pv_sims"] == n], key=lambda m: m["ratio"])
        hit = next((m["ratio"] for m in rows if m["win_rate_a"] >= 0.5), None)
        efficiency.append({"pv_sims": n, "ratio": hit, "ratio_text": f"{hit}" if hit else "more than 16",
                           "matches": _strip(rows)})

    out = {"alphabeta_depth": depth, "openings_per_replicate": K, "replicates": len(REPLICATES),
           "uct_c": {"rows": uct_c_rows, "chosen": c_uct, "matches": _strip(uct_c)},
           "puct_c": {"rows": pv_c_rows, "chosen": c_pv, "matches": _strip(pv_c)},
           "uct_sims": {"rows": uct_s_rows, "chosen": n_uct, "matches": _strip(uct_s)},
           "pv_sims": {"rows": pv_s_rows, "chosen": n_pv, "matches": _strip(pv_s)},
           "efficiency": efficiency,
           "rules": {"constant": "highest pooled win rate, but the default is kept when the two intervals overlap",
                     "sims": "fewest simulations whose interval overlaps the interval of the best budget"},
           "seconds": round(time.perf_counter() - t0, 1)}
    (OUT / "stage3.json").write_text(json.dumps(out, indent=1))
    _log(f"stage 3 done in {out['seconds']}s")
    return out


if __name__ == "__main__":
    run()
