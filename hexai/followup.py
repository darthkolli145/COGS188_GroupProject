"""Scaling and equal-budget checks requested for the final report.

Writes results/followup.json. Does not replace results/summary.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .agents import AlphaBetaAgent, GreedyNetAgent, PVMCTSAgent, RandomAgent, UCTAgent
from .evaluate import play_match
from .model import PolicyValueNet, channels_for, encode_board, train_net
from .selfplay import generate_games

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _public(match):
    out = dict(match)
    out.pop("games_log", None)
    return out


def _encode(data, mode="basic"):
    feats = [encode_board(board, int(player), mode) for board, player in zip(data["boards"], data["players"])]
    return np.stack(feats).astype(np.float32)


def _subset(data, n_games):
    keep = data["game_id"] < n_games
    return {key: (value[keep] if key != "lengths" else value[:n_games]) for key, value in data.items()}


def _train_greedy(data, epochs, seed):
    features = _encode(data, "basic")
    torch.manual_seed(seed)
    net = PolicyValueNet(channels_for("basic"), width=32)
    history = train_net(
        net, features, data["pi"], data["z"], data["game_id"],
        lr=1e-3, epochs=epochs, batch_size=128, seed=seed,
    )
    net.eval()
    return net, history


def run():
    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    sizes = [45, 90, 180, 360, 720]
    epochs = 12
    path = OUT / "scale_selfplay.npz"
    if path.exists():
        _log("loading scaled self-play")
        raw = np.load(path)
        data = {key: raw[key] for key in raw.files}
    else:
        _log("generating 720 alpha-beta games for the scaling curve")
        data = generate_games(AlphaBetaAgent(depth=2, beam=6), 720, seed=11, explore=0.12)
        np.savez_compressed(path, **{k: np.array(v) for k, v in data.items()})
    _log(f"pool {data['game_id'].max() + 1} games, {len(data['z'])} positions")

    scale_rows = []
    for n_games in sizes:
        _log(f"training on first {n_games} games")
        subset = _subset(data, n_games)
        net, history = _train_greedy(subset, epochs=epochs, seed=0)
        versus_random = _public(play_match(GreedyNetAgent(net, "basic"), RandomAgent(), 24, np.random.default_rng(200 + n_games)))
        versus_ab = _public(play_match(GreedyNetAgent(net, "basic"), AlphaBetaAgent(3, 6), 24, np.random.default_rng(300 + n_games)))
        row = {
            "games": n_games,
            "positions": int(len(subset["z"])),
            "final_val_loss": history[-1]["val_loss"],
            "final_val_value_mse": history[-1]["val_value_mse"],
            "final_val_policy_acc": history[-1]["val_policy_acc"],
            "vs_random": versus_random,
            "vs_alphabeta": versus_ab,
        }
        scale_rows.append(row)
        _log(
            f"  positions {row['positions']}  vs random {versus_random['wins_a']}/24"
            f"  vs alpha-beta {versus_ab['wins_a']}/24"
        )

    _log("loading the reported network for budget matches")
    net = PolicyValueNet(channels_for("basic"), width=32)
    net.load_state_dict(torch.load(OUT / "policy_value.pt", map_location="cpu"))
    net.eval()

    def time_at(kind, sims, games=8):
        if kind == "pv":
            agent = PVMCTSAgent(net, "basic", sims=sims, c_puct=1.5)
        else:
            agent = UCTAgent(sims=sims, c=1.4, width=12)
        match = play_match(agent, RandomAgent(), games, np.random.default_rng(400 + sims + (0 if kind == "pv" else 50)))
        row = {"kind": kind, "sims": sims, "seconds_per_move": match["seconds_per_move_a"], "wins": match["wins_a"], "games": games}
        _log(f"  {kind} sims {sims}: {row['seconds_per_move']*1000:.2f} ms/move")
        return row

    _log("calibrating seconds per move")
    calibration = [time_at("pv", s) for s in (16, 32, 64)] + [time_at("uct", s) for s in (32, 64, 128, 256)]

    def closest_time_pair(target_ms):
        pvs = [r for r in calibration if r["kind"] == "pv"]
        ucts = [r for r in calibration if r["kind"] == "uct"]
        best = None
        for p in pvs:
            for u in ucts:
                gap = abs(p["seconds_per_move"] - u["seconds_per_move"])
                if best is None or gap < best[0]:
                    best = (gap, p, u)
        return best

    # Primary equal-time pair: smallest absolute gap. Also an equal-simulation pair at 32 and 64.
    _, pv_t, uct_t = closest_time_pair(None)
    equal_time = _public(play_match(
        PVMCTSAgent(net, "basic", sims=pv_t["sims"], c_puct=1.5),
        UCTAgent(sims=uct_t["sims"], c=1.4, width=12),
        24,
        np.random.default_rng(510),
    ))
    equal_time["pv_sims"] = pv_t["sims"]
    equal_time["uct_sims"] = uct_t["sims"]
    equal_time["pv_ms"] = pv_t["seconds_per_move"] * 1000
    equal_time["uct_ms"] = uct_t["seconds_per_move"] * 1000
    _log(f"equal time PV {pv_t['sims']} vs UCT {uct_t['sims']}: {equal_time['wins_a']}/24")

    equal_sims = []
    for sims in (32, 64):
        match = _public(play_match(
            PVMCTSAgent(net, "basic", sims=sims, c_puct=1.5),
            UCTAgent(sims=sims, c=1.4, width=12),
            24,
            np.random.default_rng(520 + sims),
        ))
        match["sims"] = sims
        equal_sims.append(match)
        _log(f"equal sims {sims}: PV wins {match['wins_a']}/24  ms {match['seconds_per_move_a']*1000:.2f}/{match['seconds_per_move_b']*1000:.2f}")

    payload = {
        "why_3000": (
            "The proposal's 3,000 games was a size target, not a tuned sample size. "
            "A 3-plane board has 363 inputs. The course preferred at least 100 observations per variable, "
            "which is about 36,000 positions. At roughly 34 moves per game that is about 1,100 games, "
            "and 3,000 games was chosen to sit above that with room for a held-out split."
        ),
        "scale": scale_rows,
        "scale_epochs": epochs,
        "scale_pool_games": int(data["game_id"].max() + 1),
        "calibration": calibration,
        "equal_time": equal_time,
        "equal_sims": equal_sims,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT / "followup.json").write_text(json.dumps(payload, indent=2))
    _log(f"wrote followup.json in {payload['seconds']}s")
    return payload


if __name__ == "__main__":
    run()
