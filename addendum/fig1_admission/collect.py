#!/usr/bin/env python3
"""Figure 1 (admission policy): collect the data. Needs the GPU, raw/toolchain/ttu_runner_link built, and a python with numpy.
Runs the raw TTU probe (raw/toolchain/raw_slots.py, STAMPS=1) for every active-lane count, twice: identical rays and every
ray distinct (TILT=1). 32 warps (one 1,024-thread block) on one SM, DEEP=64 (every active lane a long walk), REP=3, last
(warm) rep kept. Per warp the probe records SM-clock stamps (cycles from the earliest start on the SM):
  start  before the macro (all warps pass a barrier first)      open  after TTUOPEN
  st0    after the FIRST TTUST: the admission time (a warp with no free slots stalls on this instruction)
  st7    after the last TTUST   go  after TTUGO   ld1  after the first TTULD lands (walk done)   end  after the whole macro
usage: python3 collect.py            (from anywhere; writes next to this file)
  data/probe_<variant>_LANES<n>.txt   the probe's full stdout (all reps)
  data/admission.csv                  one row per warp: variant,lanes,warp,start,open,st0,st7,go,ld1,end,hits_in_run"""
import csv, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TOOL = os.path.join(REPO, "raw", "toolchain"); DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
LANES = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]
VARIANTS = {"identical": {}, "tilt": {"TILT": "1"}}
rows = []
for var, extra in VARIANTS.items():
    for n in LANES:
        env = dict(os.environ, BLOCK="1024", LANES=str(n), DEEP="64", GRID="1", REP="3", STAMPS="1", **extra)
        txt = subprocess.run([sys.executable, "raw_slots.py"], cwd=TOOL, env=env, capture_output=True, text=True, check=True).stdout
        open(os.path.join(DATA, f"probe_{var}_LANES{n}.txt"), "w").write(txt)
        lines = txt.splitlines(); last = max(k for k, l in enumerate(lines) if l.startswith("rep ") and " sm " in l)
        hits = int(re.search(r"\((\d+) hit\)", lines[last]).group(1))
        st = next(l for l in lines[last:] if "stamps (warp:" in l)
        ws = re.findall(r"w(\d+):(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)", st)
        assert len(ws) == 32, f"{var} LANES={n}: {len(ws)} warps recorded"
        for w in ws: rows.append([var, n] + [int(x) for x in w] + [hits])
        a = [int(w[3]) for w in ws]; now = sum(x <= 2000 for x in a)
        print(f"{var:9s} LANES={n:2d}: admitted at once {now:2d} warps = {now * n:3d} rays; hits {hits}/32")
with open(os.path.join(DATA, "admission.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["variant", "lanes", "warp", "start", "open", "st0", "st7", "go", "ld1", "end", "hits_in_run"]); wr.writerows(rows)
print("wrote", os.path.join(DATA, "admission.csv"))
