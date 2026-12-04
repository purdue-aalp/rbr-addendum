#!/usr/bin/env python3
"""Figure 2 (release policy): timeline per warp from data/release.csv (no GPU needed). One row per warp: arrival tick (start),
thin light bar = waiting for slots (start -> st0, stalled on the first TTUST), solid bar = in the RT unit (st0 -> end).
Top: control (warps 0-7 all long). Bottom: warps 0-7 with 4 short rays each. Warp 8 = 32 short rays, arrives last.
usage: python3 plot.py   -> fig2_release.{png,pdf} next to this file (needs matplotlib)"""
import csv, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
for r in csv.DictReader(open(os.path.join(HERE, "data", "release.csv"))): R.setdefault(r["variant"], []).append({k: (int(v) if k != "variant" else v) for k, v in r.items()})
BLUE, ORANGE, LIGHT, INK, MUTED, GRID = "#257de0", "#f47230", "#cfcfcf", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.4), sharex=True)
titles = {"control": "(a) Warps 0-7: 32 long rays each", "short4": "(b) Warps 0-7: 28 long + 4 short rays each"}
for ax, var in zip(axes, ("control", "short4")):
    for w in sorted(R[var], key=lambda x: x["warp"]):
        y = 8 - w["warp"]; col = ORANGE if w["warp"] == 8 else BLUE; s, a, e = w["start"] / 1000, w["st0"] / 1000, w["end"] / 1000
        ax.barh(y, a - s, left=s, height=0.22, color=LIGHT, zorder=2)
        ax.barh(y, e - a, left=a, height=0.62, color=col, zorder=3)
        ax.plot([s, s], [y - 0.32, y + 0.32], color=INK, lw=1, zorder=4)
    w8 = [w for w in R[var] if w["warp"] == 8][0]
    ax.annotate(f"warp 8 admitted at {w8['st0'] / 1000:.1f}k, done at {w8['end'] / 1000:.1f}k", (w8["end"] / 1000, 0), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(9), [f"warp {8 - i}" for i in range(9)], fontsize=8.5); ax.set_ylim(-0.6, 8.6)
    ax.set_title(titles[var], fontsize=10, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
axes[1].set_xlabel("Time (k cycles from the first warp's start)")
h = [plt.Rectangle((0, 0), 1, 1, color=LIGHT), plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
fig.legend(h, ["arrival -> admission (first TTUST done)","warps 0-7 in RT unit", "warp 8 (32 short rays, arrives last) in RT unit"], loc="upper center", ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"): fig.savefig(os.path.join(HERE, f"fig2_release.{ext}"), dpi=150)
print("wrote", os.path.join(HERE, "fig2_release.png"), "and .pdf")
