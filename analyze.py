#!/usr/bin/env python3
"""Reads out/*.txt from run.sh and prints, per experiment, the warps' end stamps grouped into batches, plus the verdicts.
A batch is a group of warp ends separated by gaps < 0.3 x L (L = the lone warp's latency from A1). usage: analyze.py [outdir]"""
import sys, re, glob, os
d = sys.argv[1] if len(sys.argv) > 1 else "out"
def parse(path):
    reps = []
    for line in open(path):
        m = re.match(r"rep (\d+) sm (\d+): (\d+) warps.*sorted by end:(.*)", line)
        if not m: continue
        tup = re.findall(r"\((\d+),(\d+),(\d+)(?:,(\d+))?", m.group(4))
        reps.append((int(m.group(1)), int(m.group(2)), [int(t[1]) for t in tup], [int(t[2]) for t in tup], [int(t[3]) if t[3] else None for t in tup]))
    return reps
def batches(ends, gap):
    e = sorted(ends); out = [[e[0]]]
    for x in e[1:]:
        if x - out[-1][-1] > gap: out.append([x])
        else: out[-1].append(x)
    return out
files = sorted(glob.glob(os.path.join(d, "*.txt")))
if not files: sys.exit(f"no outputs in {d}")
L = None
a1 = [f for f in files if os.path.basename(f).startswith("A1_")]
if a1:
    r = [x for x in parse(a1[0]) if x[0] >= 1]
    if r: L = min(min(x[3]) for x in r)
print(f"lone 32-lane deep walk L = {L} cycles" if L else "no A1 reference; using gap 3000")
gap = 0.3 * L if L else 3000
res = {}
for f in files:
    name = os.path.basename(f)[:-4]; reps = [x for x in parse(f) if x[0] >= 1]   # rep 0 is cold
    if not reps: print(f"{name:28s} no warm reps recorded"); continue
    rep, sm, ends, lat, hits = reps[-1]
    b = batches(ends, gap); res[name] = b
    desc = "  ".join(f"[{len(x)} warps end {min(x)}-{max(x)}]" for x in b)
    hs = "" if hits[0] is None else f"  lanes hit {sorted(set(hits))}"
    print(f"{name:28s} sm {sm}, {len(ends)} warps: {desc}{hs}")
print()
def nb(k): return len(res[k]) if k in res else None
v = []
if nb("B_all_long") and nb("B_all_long") >= 2: v.append("B: 16 x 32 long rays do not fit at once (two batches one walk apart): a ~256-ray slot limit, 8 warps of 32 per batch.")
elif "B_all_long" in res: v.append("B: no batching seen; the slot limit is not reached (more warps per SM than expected, or a larger pool).")
for k, what in (("C_one_long_31_rootmiss", "31 root misses"), ("D_one_long_31_shorthit", "31 short hits")):
    if nb(k) == 1: v.append(f"{k[0]}: one long ray + {what} per warp, 16 warps, ONE batch: the short rays' slots are freed while the long ray walks -> release is per ray (per-warp release would give B's batches).")
    elif nb(k): v.append(f"{k[0]}: {nb(k)} batches with one long ray per warp: slots are held until the warp finishes (per-warp release).")
if nb("E1_4long_spread") and nb("E2_4long_packed"):
    if nb("E1_4long_spread") == 1 and nb("E2_4long_packed") == 1: v.append("E: 4 long rays per warp spread over the four quarter-warps batch no differently from 4 packed in one quarter: release is per ray, not per group of 8 or 16 lanes.")
    else: v.append(f"E: spread {nb('E1_4long_spread')} batches vs packed {nb('E2_4long_packed')}: group-wise release.")
for k, l, n in (("F1_lanes20", 20, 16), ("F2_lanes16", 16, 16), ("F3_lanes12", 12, 16), ("F4_lanes32", 32, 16)):
    f = [x for x in files if os.path.basename(x) == k + ".txt"]
    if not f: continue
    pred = min(n, 256 // l); splits = []
    for rep, sm, ends, lat, hits in [x for x in parse(f[0]) if x[0] >= 1]:   # the F split is small (waiting warps enter as soon as rays free, before the end stamps), so report the largest gap per rep
        e = sorted(ends); g = [e[i + 1] - e[i] for i in range(len(e) - 1)]; med = sorted(g)[len(g) // 2]; i = g.index(max(g))
        splits.append(f"rep {rep}: {'split after warp %d (gap %d, median gap %d)' % (i + 1, g[i], med) if g[i] > 600 and g[i] > 5 * med else 'no split (largest gap %d)' % g[i]}")
    v.append(f"F {l} lanes x {n} warps = {l * n} rays: whole-warp admission into 256 per-ray slots predicts {'all %d at once' % n if pred == n else '%d warps (%d rays) then %d' % (pred, pred * l, n - pred)}; measured: " + "; ".join(splits) + (" (a per-warp model with a fixed warp count would split at the same warp for every lane count)" if l == 20 else ""))
print("\n".join(v))
