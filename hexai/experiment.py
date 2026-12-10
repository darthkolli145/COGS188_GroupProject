"""Run the Hex study and write results/summary.json plus figures.

Usage:
    python -m hexai.experiment
    HEX_QUICK=1 python -m hexai.experiment   # tiny run, for checking the pipeline
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .agents import AlphaBetaAgent, GreedyNetAgent, PVMCTSAgent, RandomAgent, UCTAgent
from .evaluate import fit_elo, play_match
from .model import PolicyValueNet, channels_for, encode_board, train_net
from .selfplay import generate_games

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = OUT / "figures"
QUICK = os.environ.get("HEX_QUICK") == "1"


def _n(full, quick):
    return quick if QUICK else full


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _match(a, b, games, seed):
    _log(f"match {a.name} vs {b.name} x{games}")
    result = play_match(a, b, games, np.random.default_rng(seed))
    result["seed"] = seed
    _log(
        f"  {result['wins_a']}/{games} = {result['win_rate_a']:.2f} "
        f"CI[{result['wilson_low']:.2f}, {result['wilson_high']:.2f}] p={result['binom_p']:.3f} "
        f"sec/move {result['seconds_per_move_a']:.4f}/{result['seconds_per_move_b']:.4f}"
    )
    return result


def _encode(data, mode):
    feats = [encode_board(board, int(player), mode) for board, player in zip(data["boards"], data["players"])]
    return np.stack(feats).astype(np.float32)


def _train(data, features, mode, lr, epochs, seed, on_epoch=None):
    torch.manual_seed(seed)
    net = PolicyValueNet(channels_for(mode), width=32)
    history = train_net(
        net, features, data["pi"], data["z"], data["game_id"],
        lr=lr, epochs=epochs, batch_size=128, seed=seed, on_epoch=on_epoch,
    )
    net.eval()
    return net, history


def _overlap(match):
    return match["wilson_low"] <= 0.5 <= match["wilson_high"]


def _public_match(match):
    """Drop bulky per-move logs from the summary; keep the aggregate."""
    out = dict(match)
    out.pop("games_log", None)
    return out


def _save_dataset(data, path):
    np.savez_compressed(
        path,
        boards=data["boards"],
        players=data["players"],
        pi=data["pi"],
        z=data["z"],
        game_id=data["game_id"],
        lengths=np.array(data["lengths"], dtype=np.int32),
    )


def run():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    summary = {"quick": QUICK, "board_size": 11}

    _log("generating alpha-beta self-play")
    ab_games = _n(180, 6)
    ab = generate_games(AlphaBetaAgent(depth=2, beam=6), ab_games, seed=0, explore=0.12)
    _save_dataset(ab, OUT / "alphabeta_selfplay.npz")
    summary["data"] = {
        "source": "self-play, no external dataset",
        "expert": "alphabeta depth 2, beam 6, 12% random exploration",
        "games": ab_games,
        "positions": int(len(ab["z"])),
        "mean_game_length": float(np.mean(ab["lengths"])),
        "variables_per_position": {
            "board_cells": 121,
            "player_to_move": 1,
            "expert_policy": 121,
            "outcome_z": 1,
            "game_id": 1,
        },
        "feature_sets": {
            "basic": "3 planes: own stones, opponent stones, empty cells",
            "edges": "6 planes: own, opponent, and four edge-connection masks",
        },
        "z_mean": float(ab["z"].mean()),
    }
    _log(f"  {summary['data']['positions']} positions, mean length {summary['data']['mean_game_length']:.1f}")

    epochs = _n(18, 2)
    _log("encoding features")
    feat_edges = _encode(ab, "edges")
    feat_basic = _encode(ab, "basic")

    _log("learning-rate selection on the edge features")
    lr_rows = []
    lr_nets = {}
    for lr in (1e-3, 1e-4):
        net, hist = _train(ab, feat_edges, "edges", lr, epochs, seed=0)
        row = {"lr": lr, "final": hist[-1], "history": hist}
        lr_rows.append(row)
        lr_nets[lr] = net
        _log(f"  lr {lr}: val {hist[-1]['val_loss']:.3f} policy acc {hist[-1]['val_policy_acc']:.3f}")
    best_lr_row = min(lr_rows, key=lambda r: r["final"]["val_loss"])
    other = [r for r in lr_rows if r is not best_lr_row][0]
    if other["final"]["val_loss"] <= best_lr_row["final"]["val_loss"] * 1.02 and other["lr"] == 1e-3:
        chosen_lr = 1e-3
        lr_reason = "validation losses are within 2%, so the larger default learning rate is kept"
    elif best_lr_row["lr"] != 1e-3 and best_lr_row["final"]["val_loss"] < other["final"]["val_loss"] * 0.98:
        chosen_lr = best_lr_row["lr"]
        lr_reason = "this learning rate cut validation loss by more than 2%"
    else:
        chosen_lr = best_lr_row["lr"]
        lr_reason = "lowest validation loss"
    summary["lr_selection"] = {"trials": [{k: v for k, v in r.items() if k != "history"} | {"history": r["history"]} for r in lr_rows], "chosen": chosen_lr, "reason": lr_reason}

    _log("feature selection")
    if chosen_lr == 1e-3:
        edges_net = lr_nets[1e-3]
        edges_hist = lr_rows[0]["history"] if lr_rows[0]["lr"] == 1e-3 else lr_rows[1]["history"]
    else:
        edges_net = lr_nets[chosen_lr]
        edges_hist = next(r["history"] for r in lr_rows if r["lr"] == chosen_lr)
    basic_net, basic_hist = _train(ab, feat_basic, "basic", chosen_lr, epochs, seed=0)
    feature_match = _match(
        GreedyNetAgent(edges_net, "edges"),
        GreedyNetAgent(basic_net, "basic"),
        _n(30, 6),
        seed=10,
    )
    edges_better_loss = (
        edges_hist[-1]["val_value_mse"] < basic_hist[-1]["val_value_mse"] * 0.95
        or edges_hist[-1]["val_policy_nll"] < basic_hist[-1]["val_policy_nll"] * 0.98
    )
    edges_wins = feature_match["win_rate_a"] > 0.5 and not _overlap(feature_match)
    if edges_wins or edges_better_loss:
        chosen_mode = "edges"
        feature_reason = "edge-connection planes lowered validation loss or won the head-to-head"
    else:
        chosen_mode = "basic"
        if feature_match["win_rate_a"] < 0.5 and not _overlap(feature_match):
            feature_reason = (
                "the 6-plane network lost the head-to-head and its Wilson interval excludes 50%, "
                "so the 3-plane encoding is kept"
            )
        else:
            feature_reason = "the extra edge planes did not clearly help, so the 3-plane encoding is kept"
    summary["feature_selection"] = {
        "edges_val": edges_hist[-1],
        "basic_val": basic_hist[-1],
        "greedy_match_edges_as_a": _public_match(feature_match),
        "chosen": chosen_mode,
        "reason": feature_reason,
    }
    _log(f"  chose {chosen_mode}: {feature_reason}")

    chosen_features = feat_edges if chosen_mode == "edges" else feat_basic
    _log("training three seeds and a playing-strength learning curve on the chosen setup")
    seed_rows = []
    nets = {}
    curve_matches = []

    def _curve_hook(net, row, bucket):
        if row["epoch"] % _n(4, 1) != 0 and row["epoch"] != epochs:
            return
        net.eval()
        played = _match(GreedyNetAgent(net, chosen_mode), RandomAgent(), _n(20, 4), seed=100 + row["epoch"])
        bucket.append({"epoch": row["epoch"], **_public_match(played)})

    for seed in (0, 1, 2)[: _n(3, 1)]:
        bucket = []
        hook = (lambda net, row, bucket=bucket: _curve_hook(net, row, bucket)) if seed == 0 else None
        # seed 0 was already trained; retrain so the curve and the seed share one run
        net, hist = _train(ab, chosen_features, chosen_mode, chosen_lr, epochs, seed, on_epoch=hook)
        seed_rows.append({"seed": seed, "final": hist[-1], "history": hist})
        nets[seed] = net
        if seed == 0:
            curve_matches = bucket
        _log(f"  seed {seed} val {hist[-1]['val_loss']:.3f}")
    best_seed = min(seed_rows, key=lambda r: r["final"]["val_loss"])["seed"]
    net = nets[best_seed]
    torch.save(net.state_dict(), OUT / "policy_value.pt")
    summary["seeds"] = {
        "rows": seed_rows,
        "chosen_seed": best_seed,
        "reason": "lowest validation loss",
        "greedy_vs_random_curve": curve_matches,
    }

    _log("teacher ablation: alpha-beta labels versus random-rollout UCT labels")
    uct_games = _n(50, 4)
    uct_data = generate_games(UCTAgent(sims=_n(60, 8), c=1.4, width=12), uct_games, seed=1, explore=0.05)
    _save_dataset(uct_data, OUT / "uct_selfplay.npz")
    uct_feat = _encode(uct_data, chosen_mode)
    uct_net, uct_hist = _train(uct_data, uct_feat, chosen_mode, chosen_lr, epochs, seed=0)
    teacher_match = _match(
        GreedyNetAgent(net, chosen_mode),
        GreedyNetAgent(uct_net, chosen_mode),
        _n(24, 4),
        seed=11,
    )
    summary["teacher_ablation"] = {
        "uct_games": uct_games,
        "uct_positions": int(len(uct_data["z"])),
        "uct_val": uct_hist[-1],
        "alphabeta_net_vs_uct_net": _public_match(teacher_match),
    }

    _log("alpha-beta depth selection")
    depths = [AlphaBetaAgent(depth=d, beam=6) for d in (1, 2, 3)]
    depth_matches = []
    for i in range(len(depths)):
        for j in range(i + 1, len(depths)):
            depth_matches.append(_public_match(_match(depths[i], depths[j], _n(24, 4), seed=20 + i * 3 + j)))
    # Shallowest depth that a deeper search does not reliably beat.
    beaten_by_deeper = set()
    for row in depth_matches:
        if row["win_rate_a"] < 0.5 and not (row["wilson_low"] <= 0.5 <= row["wilson_high"]):
            beaten_by_deeper.add(row["a"])
    chosen_ab = depths[0]
    for agent in depths:
        if agent.name not in beaten_by_deeper:
            chosen_ab = agent
            break
    summary["depth_selection"] = {
        "matches": depth_matches,
        "chosen": chosen_ab.name,
        "reason": "shallowest beam-6 search that is not significantly beaten by a deeper search",
    }
    _log(f"  chose {chosen_ab.name}")

    _log("UCT exploration-constant selection (against the chosen alpha-beta agent)")
    uct_matches = []
    for c, seed in ((0.8, 30), (1.4, 31), (2.2, 32)):
        agent = UCTAgent(sims=_n(120, 10), c=c, width=12)
        uct_matches.append(_public_match(_match(agent, chosen_ab, _n(20, 4), seed=seed)))
    # Higher win rate against alpha-beta is better. Overlapping intervals fall back to c=1.4.
    best_uct = max(uct_matches, key=lambda r: r["win_rate_a"])
    chosen_c = 1.4
    if "c1.4" not in best_uct["a"]:
        default = next(r for r in uct_matches if "c1.4" in r["a"])
        separated = best_uct["wilson_high"] < default["wilson_low"] or default["wilson_high"] < best_uct["wilson_low"]
        if separated:
            chosen_c = float(best_uct["a"].split("-c")[1].split("-")[0])
    summary["uct_c_selection"] = {
        "matches_vs_alphabeta": uct_matches,
        "chosen_c": chosen_c,
        "reason": "best win rate against alpha-beta; c=1.4 is kept when its interval overlaps the leader",
    }
    uct = UCTAgent(sims=_n(160, 12), c=chosen_c, width=12)

    _log("PUCT constant selection")
    puct_matches = []
    for c_puct, seed in ((1.0, 40), (1.5, 41), (2.5, 42)):
        agent = PVMCTSAgent(net, chosen_mode, sims=_n(24, 4), c_puct=c_puct)
        puct_matches.append(_public_match(_match(agent, uct, _n(20, 4), seed=seed)))
    best_puct = max(puct_matches, key=lambda r: r["win_rate_a"])
    chosen_puct = 1.5
    if "c1.5" not in best_puct["a"]:
        default = next(r for r in puct_matches if "c1.5" in r["a"])
        separated = best_puct["wilson_high"] < default["wilson_low"] or default["wilson_high"] < best_puct["wilson_low"]
        if separated:
            chosen_puct = float(best_puct["a"].split("-c")[1].split("-")[0])
    summary["puct_selection"] = {
        "matches_vs_uct": puct_matches,
        "chosen_c_puct": chosen_puct,
        "reason": "best win rate against UCT; c_puct=1.5 is kept when its interval overlaps the leader",
    }
    pv = PVMCTSAgent(net, chosen_mode, sims=_n(32, 4), c_puct=chosen_puct)
    greedy = GreedyNetAgent(net, chosen_mode)

    _log("headline tournament")
    agents = [RandomAgent(), chosen_ab, uct, pv, greedy]
    tournament = []
    elo_pairs = []
    game_n = _n(36, 4)
    seed = 50
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            seed += 1
            match = _match(agents[i], agents[j], game_n, seed=seed)
            tournament.append(_public_match(match))
            for rec in match["games_log"]:
                if rec["a_won"]:
                    elo_pairs.append((match["a"], match["b"]))
                else:
                    elo_pairs.append((match["b"], match["a"]))
    summary["tournament"] = {"games_per_pair": game_n, "matches": tournament, "elo": fit_elo(elo_pairs, anchor="random")}

    _log("simulation scaling")
    scaling = []
    for sims in ((8, 16, 32, 64) if not QUICK else (4,)):
        agent = PVMCTSAgent(net, chosen_mode, sims=sims, c_puct=chosen_puct)
        scaling.append(_public_match(_match(agent, uct, _n(24, 4), seed=70 + sims)))
    uct_scaling = []
    for sims in ((40, 80, 160, 320) if not QUICK else (8,)):
        agent = UCTAgent(sims=sims, c=chosen_c, width=12)
        uct_scaling.append(_public_match(_match(agent, chosen_ab, _n(16, 4), seed=80 + sims)))
    summary["scaling"] = {"pv_vs_uct": scaling, "uct_vs_alphabeta": uct_scaling}

    summary["agents"] = {
        "alphabeta": chosen_ab.name,
        "uct": uct.name,
        "pv": pv.name,
        "greedy": greedy.name,
        "network": {"channels": channels_for(chosen_mode), "width": 32, "lr": chosen_lr, "epochs": epochs, "seed": best_seed},
    }
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    _log(f"done in {summary['seconds']}s")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    _plot(summary)
    return summary


def _plot(summary):
    hist = next(r["history"] for r in summary["seeds"]["rows"] if r["seed"] == summary["seeds"]["chosen_seed"])
    epochs = [r["epoch"] for r in hist]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(epochs, [r["train_loss"] for r in hist], label="train loss")
    ax.plot(epochs, [r["val_loss"] for r in hist], label="validation loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("policy NLL + value MSE")
    ax.set_title("Policy-value training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "learning_curve.png", dpi=140)
    plt.close(fig)

    curve = summary["seeds"]["greedy_vs_random_curve"]
    if curve:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        xs = [r["epoch"] for r in curve]
        ys = [r["win_rate_a"] for r in curve]
        lo = [r["win_rate_a"] - r["wilson_low"] for r in curve]
        hi = [r["wilson_high"] - r["win_rate_a"] for r in curve]
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3)
        ax.axhline(0.5, color="gray", lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_xlabel("epoch")
        ax.set_ylabel("win rate vs random")
        ax.set_title("Greedy network vs random")
        fig.tight_layout()
        fig.savefig(FIG / "greedy_curve.png", dpi=140)
        plt.close(fig)

    names = []
    for match in summary["tournament"]["matches"]:
        for name in (match["a"], match["b"]):
            if name not in names:
                names.append(name)
    idx = {name: i for i, name in enumerate(names)}
    mat = np.full((len(names), len(names)), np.nan)
    for match in summary["tournament"]["matches"]:
        mat[idx[match["a"]], idx[match["b"]]] = match["win_rate_a"]
        mat[idx[match["b"]], idx[match["a"]]] = 1 - match["win_rate_a"]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), labels=names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), labels=names)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Win rate of the row agent")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / "tournament.png", dpi=140)
    plt.close(fig)

    elo = summary["tournament"]["elo"]["ratings"]
    order = sorted(elo, key=elo.get)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh(order, [elo[name] for name in order], color="#3d6b4f")
    ax.set_xlabel(f"Elo (anchor: {summary['tournament']['elo']['anchor']} = 0)")
    ax.set_title("Tournament Elo")
    fig.tight_layout()
    fig.savefig(FIG / "elo.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    xs, ys, yerr_lo, yerr_hi = [], [], [], []
    for row in summary["scaling"]["pv_vs_uct"]:
        sims = int(row["a"].split("-s")[1].split("-")[0])
        xs.append(sims)
        ys.append(row["win_rate_a"])
        yerr_lo.append(row["win_rate_a"] - row["wilson_low"])
        yerr_hi.append(row["wilson_high"] - row["win_rate_a"])
    ax.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], marker="o", capsize=3)
    ax.axhline(0.5, color="gray", lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("PV-MCTS simulations per move")
    ax.set_ylabel("win rate vs UCT")
    ax.set_title("Does the network help at low search budgets?")
    fig.tight_layout()
    fig.savefig(FIG / "pv_scaling.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    run()
