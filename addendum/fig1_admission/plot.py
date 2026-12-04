#!/usr/bin/env python3
"""Figure 1 (admission policy): plot from data/admission.csv (no GPU needed). One dot per warp: its admission time (stamp
after the first TTUST). Blue = admitted at once (st0 <= 2,000 cycles; measured <= ~1k, the first waiting warp >= ~26k, so any
cutoff in between gives the same split); gray = waited for slots (later admission waves). Under each column: warps admitted at
once, and their rays. Within a column the horizontal spread is admission order only (so a wave's width shows its size).
usage: python3 plot.py [variant=identical|tilt]   -> fig1_admission[_tilt].{png,pdf} next to this file (needs matplotlib)"""
import csv, os, sys
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); var = sys.argv[1] if len(sys.argv) > 1 else "identical"
NOW = 2000
adm = defaultdict(list)
for r in csv.DictReader(open(os.path.join(HERE, "data", "admission.csv"))):
    if r["variant"] == var: adm[int(r["lanes"])].append(int(r["st0"]))
LANES = sorted(adm)

BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(10.5, 4.2)); W = 0.8
for j, n in enumerate(LANES):
    a = sorted(adm[n]); now = [x for x in a if x <= NOW]; later = [x for x in a if x > NOW]
    ax.scatter([j - W / 2 + W * (k + 0.5) / 32 for k in range(len(now))], [x / 1000 for x in now], s=9, color=BLUE, zorder=3, linewidths=0)
    ax.scatter([j - W / 2 + W * (k + 0.5) / 32 for k in range(len(later))], [x / 1000 for x in later], s=9, color=GRAY, zorder=3, linewidths=0)
    ax.text(j, -5.5, f"{len(now)}", ha="center", fontsize=8.5, color=BLUE, fontweight="bold")
    ax.text(j, -9.5, f"{len(now) * n}", ha="center", fontsize=7.5, color=MUTED)
ax.text(-0.75, -5.5, "warps", ha="right", fontsize=8, color=BLUE); ax.text(-0.75, -9.5, "rays", ha="right", fontsize=8, color=MUTED)
ax.set_xticks(range(len(LANES)), LANES); ax.set_xlim(-0.7, len(LANES) - 0.3)
top = max(max(v) for v in adm.values()) / 1000 + 4; ax.set_ylim(-11, top); ax.set_yticks(range(0, int(top) + 1, 10))
ax.set_xlabel("Active lanes per warp (32 warps on one SM)"); ax.set_ylabel("Admission time (k cycles)")
ax.set_title("When each warp is admitted to the RT unit (one dot per warp). Blue: admitted at once; gray: waited for slots"
             + (" [every ray distinct]" if var == "tilt" else ""), fontsize=10, color=INK, loc="left")
ax.axhline(0, color=MUTED, lw=0.8, zorder=1); ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
name = "fig1_admission" + ("" if var == "identical" else "_" + var)
for ext in ("png", "pdf"): fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=150)
print("wrote", os.path.join(HERE, name + ".png"), "and .pdf")
