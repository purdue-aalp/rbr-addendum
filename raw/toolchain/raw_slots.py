"""RT-unit slot probe at the raw macro (Ray-by-Ray Fig. 2 without the driver): one-triangle scene from our builder, every
thread the same hitting ray, BLOCK threads per block synchronised by BAR.SYNC, LANES active lanes per warp, clock brackets
around the 14-instruction macro. usage: raw_slots.py   env: GRID=1 BLOCK=512 LANES=32 REP=3 GT=0 (1: also globaltimer stamps at +56/+60, splicer SP_GT) SPIN=<cycles> (with GT=1: spin after the end stamp, globaltimer at +40) DEEP=N (N near-miss triangles before the hit) FASTX=<x> (lanes 1-31 start at x: an early exit; FASTALL=1: lane 0 too) TILT=1 (every ray its own direction x, splicer SP_TILT: no two rays share their bits) VARY=0|1 (splicer SP_VARY; default 1, i.e. origin x = -0.3, which MISSES this scene's root box; 0 with DEEP: x = 0, hits) EARLY=n (with GT=1: clock + globaltimer when the n-th result load lands, +44/+48, splicer SP_EARLY) MIX=k (odd warps k lanes, even warps 32; LANES ignored)
Prints per SM: warps, hits, (start, end, latency) sorted by end in SM cycles from the earliest start."""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = HERE   # packaged copy: the toolchain (run_env, splice_vk, build_min_bvh, runner) sits in this directory
sys.path.insert(0, REPO); os.chdir(REPO)
import run_env as RE; RE.scrub_knobs()
import build_min_bvh as B
GRID = int(os.environ.get("GRID", "1")); BLOCK = int(os.environ.get("BLOCK", "512")); LANES = int(os.environ.get("LANES", "32")); REP = int(os.environ.get("REP", "3"))
os.environ["BVH_NO_VALIDATE"] = "1"   # one-triangle scene: the validator flags its own leaf slot; the hit word in the record is the check
# DEEP=N: N near-miss triangles in front of the hit one (z in [-0.9, -0.2], each box contains the ray x=y=0 but the triangle misses
# it), so every walk visits all N leaves before the hit: walks with node work instead of one leaf.
DEEP = int(os.environ.get("DEEP", "0"))
tris = [((-1.0, -1.0, -0.1), (1.0, -1.0, 0.0), (0.0, 1.0, 0.1))] + [((-1.0, 1.0, z), (1.0, 1.0, z), ((1.0, -0.5, z + 0.0005) if os.environ.get("DEEP_HIT") != "1" else (1.0, -3.0, z + 0.0005))) for z in np.linspace(-0.9, -0.2, DEEP)]
sd = RE.scratch("slots"); info = B.write_scene(sd + "/slots_", tris, list(range(len(tris))))
CUBIN = sd + "/slot_probe.cubin"
RE.splice(CUBIN, MODE="slot_probe", R10="0x0", R11="0x0", BLOCK=str(BLOCK), LANES=str(LANES), REGCOUNT="48", **({"SP_GT": "1"} if os.environ.get("GT") == "1" else {}), **({"SP_SPIN": os.environ["SPIN"]} if os.environ.get("SPIN") else {}), **({"SP_EARLY": os.environ["EARLY"]} if os.environ.get("EARLY") else {}), **({"SP_MIX": os.environ["MIX"]} if os.environ.get("MIX") else {}), SP_VARY=os.environ.get("VARY", "0" if DEEP else "1"), **({"SP_FASTX": os.environ["FASTX"]} if os.environ.get("FASTX") else {}), **({"SP_FASTALL": "1"} if os.environ.get("FASTALL") == "1" else {}), **({"SP_TILT": "1"} if os.environ.get("TILT") == "1" else {}), **({"SP_STAMPS": "1"} if os.environ.get("STAMPS") == "1" else {}), **{k: os.environ[e] for e, k in (("SHORTMASK", "SP_SHORTMASK"), ("LATEW", "SP_LATE_W"), ("LATED", "SP_LATE_D"), ("SHORTX", "SP_SHORTX"), ("SMS", "SP_SMS"), ("SMW", "SP_SMW")) if os.environ.get(e)})
OUT = sd + "/out.bin"
env = RE.base_env(FAITHFUL_BVH="1", GRID=str(GRID), BLOCK=str(BLOCK), REP="1", RENDER_N=str(GRID * BLOCK), OUT_STRIDE="64", RENDER_OUT=OUT,
                  VK_TLAS_BASE="0x4e90000", VK_BLAS_BASE="0x4de0000", ALLOC_SIZE=info["ALLOC_SIZE"], TLAS_FILE=info["tlas"], BLAS_FILE=info["blas"])
for rep in range(REP):
    r = RE.run_runner(CUBIN, env, timeout=120)
    if r.returncode: RE.fail("raw_slots", r)
    u = np.fromfile(OUT, np.uint32).reshape(-1, 16)[:GRID * BLOCK]   # 64-B records (splicer slot_probe: out + gtid*64)
    rec = u[::32]                                                   # lane 0 of every warp: {start, after-open, end, smid, hit}
    live = rec[rec[:, 2] != 0]
    for sm in sorted(set(live[:, 3].tolist())):
        v = live[live[:, 3] == sm].astype(np.int64)
        s0 = v[:, 0].min(); lat = (v[:, 2] - v[:, 0]) & 0xffffffff; opn = (v[:, 1] - v[:, 0]) & 0xffffffff; st = (v[:, 0] - s0) & 0xffffffff; en = st + lat
        o = np.argsort(en); hits = int((((v[:, 4] >> 31) & 1) & (v[:, 4] != 0xffffffff)).sum()); gaps = np.diff(en[o])
        print(f"rep {rep} sm {sm}: {len(v)} warps ({hits} hit) lanes={LANES} block={BLOCK} | start spread {st.max()} | open-start max {opn.max()} | first end {en[o][0]} last end {en[o][-1]} | gap between successive ends: median {np.median(gaps) if len(gaps) else 0:.0f} max {gaps.max() if len(gaps) else 0}")
        if os.environ.get("GT") == "1":
            g = (v[:, 15] - v[:, 14]) & 0xffffffff
            if os.environ.get("SPIN"): print(f"    spin: globaltimer end-of-spin - end {((v[:, 10] - v[:, 15]) & 0xffffffff).min()}..{((v[:, 10] - v[:, 15]) & 0xffffffff).max()} ns")
            if os.environ.get("EARLY"): print(f"    load {os.environ['EARLY']} lands -> end stamp: {((v[:, 2] - v[:, 11]) & 0xffffffff).min()}..{((v[:, 2] - v[:, 11]) & 0xffffffff).max()} cycles, {((v[:, 15] - v[:, 12]) & 0xffffffff).min()}..{((v[:, 15] - v[:, 12]) & 0xffffffff).max()} ns")
            print(f"    globaltimer: end-start per warp {g.min()}..{g.max()} ns vs clock {lat.min()}..{lat.max()} cycles; distinct start values {len(set(v[:, 14].tolist()))}, end values {len(set(v[:, 15].tolist()))}")
        if os.environ.get("STAMPS") == "1":   # admission stamps inside the macro (splicer SP_STAMPS): per warp, cycles from the earliest start
            r = lambda c: (v[:, c] - s0) & 0xffffffff
            print("    stamps (warp: start open st0 st7 go ld1 end), warp-index order: " + " ".join(f"w{i}:{st[i]}/{r(1)[i]}/{r(7)[i]}/{r(8)[i]}/{r(9)[i]}/{r(13)[i]}/{en[i]}" for i in range(len(v))))
        if os.environ.get("WARPORDER") == "1" and GRID == 1:   # per warp in warp-index order: (warp, lanes, start, open, end) in cycles from the earliest start; the w14/w15 check for MIX
            mixk = int(os.environ.get("MIX", "0")); first = np.sort(en)[min(len(en) - 1, 15)]
            print("    warp order (w:lanes start/open/end" + (", * = ends in the first 16" if len(en) > 16 else "") + "): " + " ".join(f"w{i}:{(mixk if (mixk and i % 2) else 32)} {st[i]}/{opn[i]}/{en[i]}{'*' if en[i] <= first else ''}" for i in range(len(v))))
            oo = np.argsort(opn + st); print("    open order (warp indices sorted by open stamp): " + " ".join(f"w{i}" for i in oo))
        if len(v) <= 16: print("    (start,open,end) sorted by end: " + " ".join(f"({st[i]},{opn[i]},{en[i]})" for i in o))
        elif len(set(live[:, 3].tolist())) <= 8: print("    ends sorted (cycles from first start): " + " ".join(str(int(x)) for x in en[o]))
        if len(set(live[:, 3].tolist())) > 8: break
    if os.environ.get("TILT") == "1":   # lane-0 records: {hit, t} at +20/+24; the tilt moves the hit point on the slanted triangle, so t must differ per warp
        t = live[:, 6].view(np.float32); print(f"    TILT: {len(set(live[:, 6].tolist()))} distinct t among {len(live)} lane-0 rays, t {t.min():.6f}..{t.max():.6f}")
    sms = sorted(set(live[:, 3].tolist()))
    if len(sms) > 8:   # many SMs: per-SM end-stamp spans. One walk time (~17k cycles at DEEP=64) means one batch; per-warp release would give batches ~15k apart
        span, nw, fe = [], [], []
        for sm in sms:
            v = live[live[:, 3] == sm].astype(np.int64); s0 = v[:, 0].min(); en = ((v[:, 0] - s0) & 0xffffffff) + ((v[:, 2] - v[:, 0]) & 0xffffffff)
            span.append(int(en.max() - en.min())); nw.append(len(v)); fe.append(int(en.min()))
        span = np.array(span); print(f"rep {rep}: {len(sms)} SMs, warps per SM {min(nw)}..{max(nw)}, first end {min(fe)}..{max(fe)}; per-SM span last end - first end: min {span.min()} median {np.median(span):.0f} max {span.max()}; SMs with span < 12000: {(span < 12000).sum()}, > 20000: {(span > 20000).sum()}")
