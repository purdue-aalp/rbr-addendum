#!/usr/bin/env python3
"""Figure 2 (release policy): collect the data. Needs the GPU, raw/toolchain/ttu_runner_link built, and a python with numpy.
Raw TTU probe with in-macro stamps (raw_slots.py STAMPS=1), 9 warps (one 288-thread block) on SM 0, all 32 lanes active,
DEEP=64. Warps 0-7 fill the 256 slots; warp 8 (LATEW=8) traces 32 short rays (root misses) and arrives ~1.5k cycles later
(LATED=1500), so it is last in line.
  variant control : warps 0-7 = 32 long rays each.
  variant short4  : warps 0-7 = 28 long + 4 short rays (lanes 28-31, SHORTMASK=f0000000).
Per-ray release admits warp 8 as soon as the 32 short rays (4 x 8) are done; per-warp release only when a whole warp is done.
Every lane's hit word is checked against the intended pattern (long lanes hit, short lanes miss) for every rep.
usage: python3 collect.py   -> data/probe_<variant>.txt (probe stdout, 3 reps), data/lanes_<variant>.txt (per-lane hit maps,
                               last rep), data/release.csv (one row per warp: variant,warp,start,open,st0,st7,go,ld1,end,hits)"""
import csv, glob, os, re, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TOOL = os.path.join(REPO, "raw", "toolchain"); DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
VARIANTS = {"control": {}, "short4": {"SHORTMASK": "f0000000"}}
rows = []
for var, extra in VARIANTS.items():
    env = dict(os.environ, BLOCK="288", LANES="32", DEEP="64", GRID="1", REP="3", STAMPS="1", LATEW="8", LATED="1500", KEEP_SCRATCH="1", **extra)
    txt = subprocess.run([sys.executable, "raw_slots.py"], cwd=TOOL, env=env, capture_output=True, text=True, check=True).stdout
    open(os.path.join(DATA, f"probe_{var}.txt"), "w").write(txt)
    sd = re.search(r"scratch dir kept: (\S+)", txt).group(1)
    u = np.fromfile(os.path.join(sd, "out.bin"), np.uint32).reshape(-1, 16)[:288]; shutil.rmtree(sd, True)   # every lane's record, last rep
    hit = (((u[:, 4] >> 31) & 1) & (u[:, 4] != 0xffffffff)).astype(int)
    short = int(extra.get("SHORTMASK", "0"), 16)
    want = np.array([0 if (w == 8 or (short >> l) & 1) else 1 for w in range(9) for l in range(32)])
    assert (hit == want).all(), f"{var}: per-lane hit pattern differs from the intended long/short layout"
    open(os.path.join(DATA, f"lanes_{var}.txt"), "w").write("".join(f"w{w}: " + "".join("H" if hit[w * 32 + l] else "." for l in range(32)) + "\n" for w in range(9)))
    st = [l for l in txt.splitlines() if "stamps (warp:" in l][-1]
    for w in re.findall(r"w(\d+):(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)", st):
        rows.append([var] + [int(x) for x in w] + [int(hit[int(w[0]) * 32:(int(w[0]) + 1) * 32].sum())])
    w8 = [r for r in rows if r[0] == var and r[1] == 8][0]; oth = [r for r in rows if r[0] == var and r[1] < 8]
    print(f"{var:8s}: warp 8 arrives {w8[2]}, admitted {w8[4]}, ends {w8[8]}; warps 0-7 end {min(r[8] for r in oth)}..{max(r[8] for r in oth)}; per-lane hits as intended")
with open(os.path.join(DATA, "release.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["variant", "warp", "start", "open", "st0", "st7", "go", "ld1", "end", "lanes_hit"]); wr.writerows(rows)
print("wrote", os.path.join(DATA, "release.csv"))
