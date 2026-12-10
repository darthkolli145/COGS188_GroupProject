"""Code cells for the final notebook."""

SETUP = r'''import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hexai.evaluate import wilson_interval

R = Path("results")
s1 = json.loads((R / "stage1.json").read_text())
s2 = json.loads((R / "stage2.json").read_text())
s3 = json.loads((R / "stage3.json").read_text())
s4 = json.loads((R / "stage4.json").read_text())
fu = json.loads((R / "followup.json").read_text())
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def show(m, a=None, b=None):
    """One line per match: wins, rate, Wilson interval, binomial p and ms per move."""
    print(f"{(a or m['a']):34} {(b or m['b']):30} {m['wins_a']:3}/{m['games']:<3} {m['win_rate_a']:.2f}  "
          f"[{m['wilson_low']:.2f}, {m['wilson_high']:.2f}]  p={m['binom_p']:.3f}  "
          f"ms/move {m['seconds_per_move_a'] * 1e3:6.1f} / {m['seconds_per_move_b'] * 1e3:6.1f}")


def errbar(ax, xs, rows, **kw):
    ys = [r["win_rate"] for r in rows]
    lo = [r["win_rate"] - r["ci_low"] for r in rows]
    hi = [r["ci_high"] - r["win_rate"] for r in rows]
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", capsize=3, **kw)'''

DATA = r'''ab = np.load(R / "alphabeta_selfplay.npz")
d = s1["data"]
print(f"alpha beta games {d['games']}, positions {d['positions']}, mean positions per game {d['mean_positions_per_game']:.1f}")
print(f"board array {ab['boards'].shape}, policy array {ab['pi'].shape}, outcome array {ab['z'].shape}")
print(f"Black won {d['black_win_rate']:.1%} of the imitation games, mean outcome z {d['z_mean']:+.3f}")
print(f"expert policies sum to one: {np.allclose(ab['pi'].sum(1), 1, atol=1e-4)}, "
      f"nonzero entries per policy {np.mean((ab['pi'] > 0).sum(1)):.1f}")
print()
print(f"{'self play generation':22} {'games':>6} {'positions':>10} {'mean length':>12} {'Black wins':>11} {'mean top visit share':>21}")
for h in s2["history"][1:]:
    print(f"{h['generation']:<22} {h['selfplay_games']:>6} {h['selfplay_positions']:>10} {h['mean_game_length']:>12.1f} "
          f"{h['black_win_rate']:>11.2f} {h['mean_target_max_prob']:>21.2f}")
print(f"UCT teacher data: {s1['teacher']['uct_games']} games, {s1['teacher']['uct_positions']} positions")'''

NETWORK = r'''t = s1["architecture"]["table"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axes[0]
for row in t:
    ax.errorbar(row["params"], row["mean_val_loss"], yerr=row["se"], fmt="o", capsize=4)
    ax.annotate(row["arch"], (row["params"], row["mean_val_loss"]), textcoords="offset points", xytext=(6, 4))
ax.axhline(s1["architecture"]["threshold"], color="gray", ls="--", lw=0.8)
ax.set(xscale="log", xlabel="parameters", ylabel="best validation loss, mean of 3 seeds",
       title="Architecture sweep, learning rate 0.001")
ax = axes[1]
lr = s1["learning_rate"]["table"]
ax.errorbar([r["lr"] for r in lr], [r["mean_val_loss"] for r in lr], yerr=[r["se"] for r in lr], fmt="o-", capsize=4)
ax.set(xscale="log", xlabel="learning rate", ylabel="best validation loss, mean of 3 seeds",
       title=f"Learning rate for {s1['architecture']['chosen']}")
plt.tight_layout()
plt.show()
print(f"{'architecture':12} {'params':>8} {'val loss':>9} {'se':>6} {'value mse':>10} {'top move acc':>13} {'train s':>8}")
for r in t:
    print(f"{r['arch']:12} {r['params']:>8} {r['mean_val_loss']:>9.3f} {r['se']:>6.3f} {r['mean_val_value_mse']:>10.3f} "
          f"{r['mean_val_policy_acc']:>13.3f} {r['mean_train_seconds']:>8.0f}")
print(f"one standard error threshold {s1['architecture']['threshold']:.3f}, chosen {s1['architecture']['chosen']}")
for r in lr:
    print(f"lr {r['lr']:g}: val loss {r['mean_val_loss']:.3f} se {r['se']:.3f}, top move acc {r['mean_val_policy_acc']:.3f}")
im = s1["imitation_network"]
print(f"imitation network: {im['arch']}, lr {im['lr']:g}, seed {im['seed']}, best epoch {im['best']['epoch']} of "
      f"{s1['architecture']['epochs']}, value mse {im['best']['val_value_mse']:.3f}, top move acc {im['best']['val_policy_acc']:.3f}")
print()
fs = s1["feature_selection"]
show(fs["match_edges_as_a"], "Greedy, 6 planes", "Greedy, 3 planes")
show(s1["teacher"]["match_ab_as_a"], "Greedy, alpha beta labels", "Greedy, UCT labels")
for m in s1["depth"]["matches"]:
    show(m)'''

RL = r'''hist = s2["history"]
gens = [h["generation"] for h in hist]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for key, name in (("vs_alphabeta_pv", f"PV MCTS, {s2['config']['sims']} simulations"), ("vs_alphabeta_greedy", "greedy network")):
    rows = [{"win_rate": h[key]["win_rate_a"], "ci_low": h[key]["wilson_low"], "ci_high": h[key]["wilson_high"]} for h in hist]
    errbar(ax, gens, rows, label=name)
ax.axhline(0.5, color="gray", lw=0.8)
ax.set(xlabel="generation, 0 is the imitation network", ylabel=f"win rate against alpha beta depth {s2['alphabeta_depth']}",
       ylim=(0, 1), title="Self play generations")
ax.set_xticks(gens)
ax.legend()
plt.tight_layout()
plt.show()
for h in hist:
    line = f"gen {h['generation']}: "
    if h["generation"] > 0:
        g = h["gate"]
        line += (f"gate {g['wins_a']}/{g['games']} [{g['wilson_low']:.2f}, {g['wilson_high']:.2f}] "
                 f"{'accepted' if h['accepted'] else 'rejected'}, val value mse {h['best_epoch']['val_value_mse']:.3f}, ")
    p, q = h["vs_alphabeta_pv"], h["vs_alphabeta_greedy"]
    print(line + f"PV MCTS vs alpha beta {p['wins_a']}/{p['games']}, greedy vs alpha beta {q['wins_a']}/{q['games']}")
print(f"final network: generation {s2['final_generation']}; self play time "
      f"{sum(h.get('selfplay_seconds', 0) for h in hist) / 60:.0f} min, training time "
      f"{sum(h.get('train_seconds', 0) for h in hist) / 60:.0f} min")'''

SWEEPS = r'''fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, key, title in ((axes[0], "uct_c", "UCT, 200 simulations"), (axes[1], "puct_c", "PV MCTS, 32 simulations")):
    rows = s3[key]["rows"]
    errbar(ax, [r["c"] for r in rows], rows)
    for r in rows:
        ax.scatter([r["c"]] * len(r["replicates"]), r["replicates"], color="k", s=10, alpha=0.5, zorder=3)
    ax.set(xscale="log", xlabel="exploration constant", ylim=(-0.05, 1.05), title=title)
    ax.set_xticks([r["c"] for r in rows])
    ax.set_xticklabels([f"{r['c']:g}" for r in rows])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
axes[0].set_ylabel(f"win rate against alpha beta depth {s3['alphabeta_depth']}")
ax = axes[2]
for key, name in (("uct_sims", "UCT"), ("pv_sims", "PV MCTS")):
    rows = s3[key]["rows"]
    errbar(ax, [r["sec_per_move"] * 1e3 for r in rows], rows, label=name)
    for r in rows:
        ax.annotate(str(r["sims"]), (r["sec_per_move"] * 1e3, r["win_rate"]), textcoords="offset points",
                    xytext=(4, 5), fontsize=8)
ax.set(xscale="log", xlabel="milliseconds per move, labels are simulations", ylim=(-0.05, 1.05),
       title="Simulations per move")
ax.legend()
for a in axes:
    a.axhline(0.5, color="gray", lw=0.8)
plt.tight_layout()
plt.show()
for key in ("uct_c", "puct_c", "uct_sims", "pv_sims"):
    field = "c" if key.endswith("_c") else "sims"
    print(key, "chosen", s3[key]["chosen"])
    for r in s3[key]["rows"]:
        print(f"   {field} {r[field]:<6g} {r['wins']:3}/{r['games']}  {r['win_rate']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]  "
              f"replicates {', '.join(f'{x:.2f}' for x in r['replicates'])}  ms/move {r['sec_per_move'] * 1e3:.1f}")
print()
print("simulation efficiency, UCT at a multiple of the PV MCTS budget, head to head")
for e in s3["efficiency"]:
    for m in e["matches"]:
        show(m)
    print(f"   PV MCTS {e['pv_sims']}: N*/N is {e['ratio_text']}")'''

TOURNAMENT = r'''matches = s4["matches"]
names = []
for m in matches:
    for n in (m["b"], m["a"]):
        if n not in names:
            names.append(n)
short = {n: n.replace(" [final]", ", final").replace(" [imitation]", ", imitation") for n in names}
idx = {n: i for i, n in enumerate(names)}
mat = np.full((len(names), len(names)), np.nan)
for m in matches:
    mat[idx[m["a"]], idx[m["b"]]] = m["win_rate_a"]
    mat[idx[m["b"]], idx[m["a"]]] = 1 - m["win_rate_a"]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
im = ax.imshow(mat, cmap="RdBu_r", vmin=0, vmax=1)
for i in range(len(names)):
    for j in range(len(names)):
        if i != j:
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(mat[i, j] - 0.5) > 0.3 else "black")
ax.set_xticks(range(len(names)), [short[n] for n in names], rotation=30, ha="right")
ax.set_yticks(range(len(names)), [short[n] for n in names])
ax.grid(False)
ax.set_title(f"Win rate of the row agent, {matches[0]['games']} games per pairing")
plt.colorbar(im, ax=ax, fraction=0.046)
ax = axes[1]
elo, ci = s4["elo"]["ratings"], s4["elo_ci"]
order = sorted(elo, key=elo.get)
ax.barh([short[n] for n in order], [elo[n] for n in order],
        xerr=[[max(elo[n] - ci[n][0], 0) for n in order], [max(ci[n][1] - elo[n], 0) for n in order]], capsize=4, color="#2471a3")
ax.set(xlabel="Elo, Random fixed at 0, bootstrap 95% intervals", title="Tournament ratings")
plt.tight_layout()
plt.show()
for m in matches:
    show(m, short[m["a"]], short[m["b"]])
print()
for n in sorted(elo, key=elo.get, reverse=True):
    print(f"{elo[n]:7.0f}  [{ci[n][0]:5.0f}, {ci[n][1]:5.0f}]  {short[n]}")
times = {}
for m in matches:
    times.setdefault(m["a"], []).append(m["seconds_per_move_a"])
    times.setdefault(m["b"], []).append(m["seconds_per_move_b"])
print()
for n in names:
    print(f"{short[n]:34} mean {np.mean(times[n]) * 1e3:7.2f} ms per move")
eq = s4["equal_time"]
print()
print(f"equal time match: PV MCTS {eq['pv_sims']} simulations against UCT {eq['uct_sims']} simulations")
show(eq)'''

FOLLOWUP = r'''rows = fu["rows"]
fig, ax = plt.subplots(figsize=(7, 3.6))
for key, name in (("vs_random", "against random"), ("vs_alphabeta", f"against alpha beta depth {s1['depth']['chosen']}")):
    rr = [{"win_rate": r[key]["win_rate_a"], "ci_low": r[key]["wilson_low"], "ci_high": r[key]["wilson_high"]} for r in rows]
    errbar(ax, [r["positions"] for r in rows], rr, label=name)
ax.axhline(0.5, color="gray", lw=0.8)
ax.set(xscale="log", xlabel="training positions", ylabel="greedy network win rate", ylim=(-0.05, 1.05),
       title="Amount of imitation data")
ax.legend()
plt.tight_layout()
plt.show()
for r in rows:
    print(f"{r['games']:5} games {r['positions']:6} positions  val loss {r['best']['val_loss']:.3f}  "
          f"vs random {r['vs_random']['wins_a']}/{r['vs_random']['games']}  "
          f"vs alpha beta {r['vs_alphabeta']['wins_a']}/{r['vs_alphabeta']['games']} p={r['vs_alphabeta']['binom_p']:.3f}")'''
