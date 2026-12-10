"""Stage 4 of the study: the final round robin and an equal time match.

Agents use the settings chosen in stages 1 to 3. The imitation network is
included as its own greedy agent so the effect of self play is visible.
Every pairing plays 10 openings twice with the colours swapped.

Writes results/stage4.json. Usage: python -m hexai.tournament
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .evaluate import fit_elo
from .runner import bootstrap_elo, elo_pairs, make_openings, run_jobs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CK = ROOT / "checkpoints"
QUICK = os.environ.get("HEX_QUICK") == "1"


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run():
    t0 = time.perf_counter()
    s1 = json.loads((OUT / "stage1.json").read_text())
    s3 = json.loads((OUT / "stage3.json").read_text())
    depth = s1["depth"]["chosen"]
    c_uct, n_uct = s3["uct_c"]["chosen"], s3["uct_sims"]["chosen"]
    c_pv, n_pv = s3["puct_c"]["chosen"], s3["pv_sims"]["chosen"]
    agents = [("random",), ("alphabeta", depth, 6), ("uct", n_uct, c_uct, 12),
              ("pv", str(CK / "final.pt"), n_pv, c_pv), ("greedy", str(CK / "final.pt")),
              ("greedy", str(CK / "imitation.pt"))]
    openings = make_openings(10 if not QUICK else 2, 7000)
    jobs = []
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            jobs.append({"a": agents[j], "b": agents[i], "openings": openings, "seed": 70_000 + 31 * len(jobs)})
    _log("round robin")
    matches = run_jobs(jobs, log=_log)
    elo = fit_elo(elo_pairs(matches), anchor="Random")
    ci = bootstrap_elo(matches, anchor="Random", n_boot=300 if not QUICK else 5)

    # Equal time: the UCT budget whose measured time per move in stage 3 is closest
    # to the chosen PV-MCTS budget's time. Both were measured against the same opponent.
    pv_time = next(r for r in s3["pv_sims"]["rows"] if r["sims"] == n_pv)["sec_per_move"]
    uct_rows = s3["uct_sims"]["rows"]
    per_sim = sum(r["sec_per_move"] / r["sims"] for r in uct_rows) / len(uct_rows)
    n_equal = int(round(pv_time / per_sim / 50.0)) * 50 or 50
    _log(f"equal time: PV-MCTS {n_pv} simulations ({pv_time * 1e3:.1f} ms) against UCT {n_equal} simulations")
    eq = run_jobs([{"a": ("pv", str(CK / "final.pt"), n_pv, c_pv), "b": ("uct", n_equal, c_uct, 12),
                    "openings": openings, "seed": 80_000}], log=_log)[0]

    out = {"agents": [list(a) for a in agents], "openings": [list(o) for o in openings], "matches": matches,
           "elo": elo, "elo_ci": ci, "equal_time": {**eq, "pv_sims": n_pv, "uct_sims": n_equal,
                                                     "pv_calibration_ms": pv_time * 1e3,
                                                     "uct_ms_per_sim_calibration": per_sim * 1e3},
           "seconds": round(time.perf_counter() - t0, 1)}
    (OUT / "stage4.json").write_text(json.dumps(out, indent=1))
    _log(f"stage 4 done in {out['seconds']}s")
    return out


if __name__ == "__main__":
    run()
