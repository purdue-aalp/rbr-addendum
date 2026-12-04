#!/usr/bin/env python3
"""Reads out/*.txt from run_raw.sh. Batches = groups of warp ends separated by gaps < 0.3 x L (L from A1). For the MIX runs,
replays strict FIFO admission in the issue (TTUOPEN-stamp) order and compares it with the warps that actually ended in the
first batch.   usage: analyze_raw.py [outdir]"""
import sys, re, glob, os
d = sys.argv[1] if len(sys.argv) > 1 else "out"
def reps(path):
    out, cur = [], None
    for line in open(path):
        m = re.match(r"rep (\d+) sm (\d+): (\d+) warps.*first end (\d+) last end (\d+)", line)
        if m: cur = {"rep": int(m.group(1)), "n": int(m.group(3)), "ends": [], "order": None}; out.append(cur); continue
        if cur is None: continue
        if "ends sorted" in line: cur["ends"] = [int(x) for x in line.split(":")[1].split()]
        m = re.search(r"\(start,open,end\) sorted by end: (.*)", line)
        if m: cur["ends"] = [int(t[2]) for t in re.findall(r"\((\d+),(\d+),(\d+)\)", m.group(1))]
        if "warp order" in line: cur["order"] = re.findall(r"w(\d+):(\d+) (\d+)/(\d+)/(\d+)(\*?)", line)
    return [r for r in out if r["rep"] >= 1 and r["ends"]]
def batches(e, gap):
    e = sorted(e); b = [[e[0]]]
    for x in e[1:]: (b.append([x]) if x - b[-1][-1] > gap else b[-1].append(x))
    return b
files = sorted(glob.glob(os.path.join(d, "*.txt")))
L = None
a1 = [f for f in files if os.path.basename(f).startswith("A1_")]
if a1 and reps(a1[0]): L = min(min(r["ends"]) for r in reps(a1[0]))
print(f"lone 32-lane deep walk L = {L} cycles" if L else "no A1 reference; using gap 5000"); gap = 0.3 * L if L else 5000
res = {}
for f in files:
    name = os.path.basename(f)[:-4]; rr = reps(f)
    if not rr: print(f"{name:26s} no warm reps"); continue
    r = rr[-1]; b = batches(r["ends"], gap); res[name] = (b, r)
    print(f"{name:26s} {r['n']} warps: " + "  ".join(f"[{len(x)} end {min(x)}-{max(x)}]" for x in b))
print()
v = []
def nb(k): return len(res[k][0]) if k in res else None
if nb("B_all_long"): v.append(f"B: 32 x 32 long rays: {nb('B_all_long')} batches of {[len(x) for x in res['B_all_long'][0]]} warps: a ~256-ray slot limit (8 x 32 per batch).")
for k, w in (("C_one_long_31_rootmiss", "31 root misses"), ("C2_distinct_rays", "31 root misses, every ray distinct")):
    if nb(k) == 1: v.append(f"{k.split('_')[0]}: one long ray + {w} per warp, 32 warps, ONE batch (ends within {max(res[k][1]['ends']) - min(res[k][1]['ends'])} cycles): the 31 slots are freed while the long ray walks -> per-ray release (per-warp release would give B's batches).")
    elif nb(k): v.append(f"{k.split('_')[0]}: {nb(k)} batches: slots held until the warp finishes.")
for k, l in (("F1_lanes20", 20), ("F2_lanes16", 16), ("F3_lanes12", 12), ("F4_lanes8", 8)):
    if k in res:
        first = len(res[k][0][0]); pred = min(32, 256 // l)
        v.append(f"F {l} lanes x 32 warps: first batch {first} warps = {first * l} rays (whole-warp admission into 256 per-ray slots: {pred} = {pred * l}; a fixed per-warp count would give the same warp count at every lane count).")
for k in ("G1_mix1_order", "G2_mix4_order"):
    if k not in res or not res[k][1]["order"]: continue
    o = res[k][1]["order"]; kk = int(k[6])
    fmax = max(res[k][0][0]); first = [(int(w), int(l)) for w, l, s, op, e, st in o if int(e) <= fmax]; rays = sum(l for w, l in first)   # the first batch by end stamp (the * in the probe output marks the first 16 ends, not a batch)
    byopen = sorted(((int(s) + int(op), int(w), int(l)) for w, l, s, op, e, st in o)); tot = 0; adm = []; blk = None
    for op, w, l in byopen:
        if blk is None and tot + l <= 256: tot += l; adm.append(w)
        elif blk is None: blk = (w, l)
    v.append(f"G mix 32/{kk}: first batch {len(first)} warps = {rays} rays ({sum(1 for w, l in first if l == 32)} x 32 + {sum(1 for w, l in first if l != 32)} x {kk}); strict FIFO in issue order admits {len(adm)} warps = {tot} rays, first blocked w{blk[0]} ({blk[1]} lanes)" + (": exact, nothing passes the blocked warp." if sorted(adm) == sorted(w for w, l in first) else f"; admitted {sorted(adm)} vs measured {sorted(w for w, l in first)} (a shared TTUOPEN stamp can swap two warps)."))
print("\n".join(v))
