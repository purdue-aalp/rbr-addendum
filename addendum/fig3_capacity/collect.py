#!/usr/bin/env python3
"""Figure 3 (capacity scope: the 256-slot pool is shared by the two SMs of a TPC). Needs the GPU, raw/toolchain built, and a
python with numpy. Raw TTU probe with in-macro stamps (raw_slots.py STAMPS=1). GRID=170 blocks of 1,024 threads = one block
per SM (48 registers x 1,024 threads: one block fits per SM); blocks on SMs not in SMS exit, and on each kept SM only the first
n warps trace (SMW=sm:n), the rest exit before the barrier. Every traced warp: 32 lanes, long walks (DEEP=64).
Stamps are SM clock cycles from that SM's own earliest start (clocks are not compared across SMs).
  diff_8+8   SMs 0 and 2 (different TPCs), 8 warps each      same_4+4   SMs 0 and 1 (same TPC), 4 + 4
  same_4+8   SMs 0 and 1, 4 + 8                               same_8+8   SMs 0 and 1, 8 + 8
usage: python3 collect.py   -> data/probe_<config>.txt (probe stdout, 3 reps) and data/capacity.csv
  (one row per warp: config,sm,warps_on_sm,warp,start,open,st0,st7,go,ld1,end,hits_on_sm)"""
import csv, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TOOL = os.path.join(REPO, "raw", "toolchain"); DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
CONFIGS = [("diff_8+8", {0: 8, 2: 8}), ("same_4+4", {0: 4, 1: 4}), ("same_4+8", {0: 4, 1: 8}), ("same_8+8", {0: 8, 1: 8})]
rows = []
for name, smw in CONFIGS:
    env = dict(os.environ, SMS=",".join(map(str, smw)), SMW=",".join(f"{s}:{n}" for s, n in smw.items()),
               BLOCK="1024", GRID="170", LANES="32", DEEP="64", REP="3", STAMPS="1")
    txt = subprocess.run([sys.executable, "raw_slots.py"], cwd=TOOL, env=env, capture_output=True, text=True, check=True).stdout
    open(os.path.join(DATA, f"probe_{name}.txt"), "w").write(txt)
    lines = txt.splitlines(); last = max(int(m.group(1)) for l in lines for m in [re.match(r"rep (\d+) sm ", l)] if m)
    out = []
    for k, l in enumerate(lines):
        m = re.match(rf"rep {last} sm (\d+): (\d+) warps \((\d+) hit\)", l)
        if not m: continue
        sm, n, hits = int(m.group(1)), int(m.group(2)), int(m.group(3))
        assert n == smw[sm] and hits == n, f"{name}: SM {sm} traced {n} warps ({hits} hit), expected {smw[sm]}"
        st = next(x for x in lines[k + 1:k + 4] if "stamps (warp:" in x)
        for w in re.findall(r"w(\d+):(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)", st): rows.append([name, sm, n] + [int(x) for x in w] + [hits])
        a = sorted(r[6] for r in rows if r[0] == name and r[1] == sm)   # r[6] = st0 (name, sm, n, warp, start, open, st0, ...)
        out.append(f"SM {sm}: {sum(x <= 2000 for x in a)}/{n} at once, admissions {a}")
    assert sorted(smw) == sorted({r[1] for r in rows if r[0] == name}), f"{name}: traced SMs differ"
    print(f"{name}: " + " | ".join(out))
with open(os.path.join(DATA, "capacity.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["config", "sm", "warps_on_sm", "warp", "start", "open", "st0", "st7", "go", "ld1", "end", "hits_on_sm"]); wr.writerows(rows)
print("wrote", os.path.join(DATA, "capacity.csv"))
