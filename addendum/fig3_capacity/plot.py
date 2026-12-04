#!/usr/bin/env python3
"""Figure 3 (capacity scope): plot from data/capacity.csv (no GPU needed). Four configurations, two SMs each; one column per
SM, one dot per warp at its admission time (stamp after the first TTUST, cycles from that SM's own first start). Blue:
admitted at once (<= 2,000 cycles); gray: waited for slots. Under each column: admitted at once / warps on that SM.
usage: python3 plot.py   -> fig3_capacity.{png,pdf} next to this file (needs matplotlib)"""
import csv, os
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); NOW = 2000
adm = defaultdict(list); order = []
for r in csv.DictReader(open(os.path.join(HERE, "data", "capacity.csv"))):
    adm[(r["config"], int(r["sm"]))].append(int(r["st0"]))
    if r["config"] not in order: order.append(r["config"])
TITLE = {"diff_8+8": "different TPCs\n8 + 8 warps", "same_4+4": "same TPC\n4 + 4 warps", "same_4+8": "same TPC\n4 + 8 warps", "same_8+8": "same TPC\n8 + 8 warps"}
BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(8.5, 4.2)); W = 0.7; x = 0; ticks, labels = [], []
top = max(max(v) for v in adm.values()) / 1000
for cfg in order:
    sms = sorted({sm for (c, sm) in adm if c == cfg}); x0 = x
    for sm in sms:
        a = sorted(adm[(cfg, sm)]); n = len(a); now = [v for v in a if v <= NOW]; later = [v for v in a if v > NOW]
        ax.scatter([x - W / 2 + W * (k + 0.5) / 8 for k in range(len(now))], [v / 1000 for v in now], s=22, color=BLUE, zorder=3, linewidths=0)
        ax.scatter([x - W / 2 + W * (k + 0.5) / 8 for k in range(len(later))], [v / 1000 for v in later], s=22, color=GRAY, zorder=3, linewidths=0)
        ax.text(x, -5.5, f"{len(now)}/{n}", ha="center", fontsize=9, color=BLUE, fontweight="bold")
        ticks.append(x); labels.append(f"SM{sm}"); x += 1
    ax.text((x0 + x - 1) / 2, top + 4, TITLE.get(cfg, cfg), ha="center", va="bottom", fontsize=9, color=INK)
    x += 0.6
ax.text(-0.6, -5.5, "at once", ha="right", fontsize=8, color=BLUE)
ax.set_xticks(ticks, labels, fontsize=9); ax.set_xlim(-0.7, x - 0.9); ax.set_ylim(-8, top + 12); ax.set_yticks(range(0, int(top) + 1, 10))
ax.set_ylabel("Admission time (k cycles, per SM)")
ax.axhline(0, color=MUTED, lw=0.8, zorder=1); ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(os.path.join(HERE, f"fig3_capacity.{ext}"), dpi=150)
print("wrote", os.path.join(HERE, "fig3_capacity.png"), "and .pdf")
