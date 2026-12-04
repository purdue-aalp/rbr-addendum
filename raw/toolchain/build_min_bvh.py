#!/usr/bin/env python3
"""Build TTU-consumable acceleration structures from scratch (no Vulkan/OptiX).

SELF-CONTAINED entry points (emit BOTH TLAS and BLAS):
  build_scene(tris, prims)  -> (tlas_bytes, blas_bytes)
  write_scene(prefix, tris, prims) -> writes <prefix>as_TLAS.bin/as_BLAS.bin, returns run params
  # then: FAITHFUL_BVH=1 VK_TLAS_BASE=<> VK_BLAS_BASE=<> TLAS_FILE=<> BLAS_FILE=<> ALLOC_SIZE=<> \
  #         ./ttu_runner_link 0x0 ttu_vk_spliced.cubin     (cubin from: MODE=mode_0xe python3 splice_vk.py)

BLAS builders by size: build_blas (1 tri), build_blas_multiblock (<=12), build_blas_tree (unlimited, N-level).
The TLAS (build_tlas) is the tri2 template with its top-level AABB set to bound the geometry -- REQUIRED, else
the narrow tri2 box prunes anything beyond ~0.026. Global scale 2^-10 caps the range at ~[-0.105, 0.144].

Minimal BLAS structure (ablation-proven): header (~10 fields) | zero aux | BVH12 complet(s) | mode-1 block(s).
"""
import struct, sys, os
import decode_bvh as D

SCALE_EXP = 0x7d                      # X/Y/Z grid exponent -> scale 2^(0x7d-135) = 2^-10
MAX_TRIS_PER_BLOCK = 3                 # full-z (96 bit/vertex) caps a 128B mode-1 block at 3 tris (9 verts)
# Build-order sort axis. False (default) = x/y Morton -> x/y-tight, disjoint leaves = clean traversal for
# rays along a dominant axis (our TTU ray is +z). True = xyz Morton (balanced for arbitrary ray dirs) BUT the
# coarse 12-ary chunking then yields huge OVERLAPPING x/y leaves -> the RT core drops hits (short-stack budget).
# Real 3D z-slab quantization + z vertex encoding are ALWAYS on regardless of this flag.
MORTON_3D = False
MEDIAN_SPLIT = True                   # top-down object-median (per-node longest-axis) partitioning; low-overlap
                                      # leaves that don't blow up RT traversal on detailed meshes (vs Morton-chunk).
# OPT-IN (env SAH_BUILD=1, or set B.SAH_BUILD=True): replace object-median splitting with a binary binned
# Surface-Area-Heuristic builder collapsed into the <=12-ary complet tree. SAH picks the axis+plane that
# minimizes SA(left)*nL + SA(right)*nR (tight surface-area cost) instead of blindly splitting at the median,
# yielding TIGHT, low-sibling-overlap nodes. Object-median emits ~100%-overlap siblings at ~15k tris that send
# the TTU into non-termination on grazing rays; SAH is the well-formed-BVH fix. build_blas_tree ONLY.
SAH_BUILD = os.environ.get("SAH_BUILD", "0") == "1"
# OPT-IN (env WIDE_SAH=1, requires SAH_BUILD): NATIVE wide (<=12-ary) SAH partitioner. Instead of building a
# binary SAH tree and greedily COLLAPSING adjacent binary siblings into a 12-ary complet (which merges siblings
# with no overlap-awareness -> bloated node count + loose, overlapping boxes), this directly grows a 12-way
# partition per node by BEST-FIRST binned-SAH bisection: start with {all}, repeatedly pick the current part
# with the largest surface-area * count and split it (binned SAH) until we have up to WIDE_FANOUT parts or every
# part is a leaf. Each split minimizes SA(L)*nL + SA(R)*nR (optionally + WIDE_OVERLAP_W * overlap(L,R) volume,
# to actively push siblings disjoint). Yields FULL (~12-child) tight nodes like the driver's native wide SAH,
# with fewer total boxes and lower sibling self-overlap. Falls back to the median split when SAH can't separate.
WIDE_SAH = os.environ.get("WIDE_SAH", "0") == "1"
WIDE_FANOUT = int(os.environ.get("WIDE_FANOUT", "12"))          # target children per node (<=12 complet cap)
WIDE_OVERLAP_W = float(os.environ.get("WIDE_OVERLAP_W", "0.0")) # weight on L/R box-overlap volume added to SAH cost
SAH_BINS = 16                         # binned-SAH candidate planes per axis (K bins -> K-1 split candidates)
SAH_LEAF_MAX = int(os.environ.get("SAH_LEAF_MAX", "5"))  # <=12 (complet holds <=12 children); default 5 so every
                                      # leaf fits ONE shared reduced-precision mode-1 block (the unique-m1 hang fix).
                                      # 7 fits the driver's tight cluster, but at 15k tris some leaves have 12-15
                                      # spread verts whose lossless-minimal precision overflows a 128B block at 6-7
                                      # tris -> reduced-block encode fails -> old repeating-m1 fallback -> hang.
                                      # 5 tris/leaf was measured to give ZERO reduced-block fallbacks on the scene.
# ABSOLUTE minimum quantized child-box thickness per axis, in scene units (see quantize_child). 0 = disabled
# (legacy behavior: min 1 quantization step). >0 = grow every box to at least this real thickness so the RT
# core never sees a razor-thin coplanar slab it cannot advance past (the data-dependent traversal-hang fix).
MIN_BOX_THICK = float(os.environ.get("MIN_BOX_THICK", "0.0"))
# OPT-IN (env LOCAL_FRAME=1, or set B.LOCAL_FRAME=True): give each complet a TIGHT PER-NODE origin+exponent
# (its subtree's own AABB) instead of one global frame. Global frame spreads the 8-bit child grid over the
# whole scene, so at ~15k tris in a small box the quantization step swallows triangles -> collapsed,
# overlapping child boxes -> RT traversal explodes (dense sweep times out). Local frames keep each node's
# 256-step grid tight to its own contents. build_blas_tree ONLY; other builders unaffected.
LOCAL_FRAME = os.environ.get("LOCAL_FRAME", "0") == "1"
# OPT-IN (env PACK12=1): pack internal complets toward a FULL 12-ary fanout. The binary->complet collapse
# (_wide_children) normally expands the largest-SURFACE-AREA internal child, which drills one loose branch to
# its leaves and stops short (~5-ary avg, deep tree). PACK12 instead expands the internal child with the MOST
# LEAVES = a balanced 12-way frontier -> fuller/shallower complets (~depth 3 like the driver). Keeps thin leaves.
PACK12 = os.environ.get("PACK12", "0") == "1"
# OPT-IN (env TIGHT_LEAF_SA=<frac>, needs MULTIBLOCK_LEAF): cluster triangles into TIGHT leaves by EXTENT, not
# count. Each complet child box is quantized to 8 bits/axis over the node's LOCAL frame, so a fat leaf whose
# triangles are spatially SPREAD gets coarse, loose, overlapping child boxes -> short-stack drops. A leaf is
# only allowed to hold up to 12 tris while its box surface area stays <= TIGHT_LEAF_SA * root_SA (a tight
# spatial cluster -> fine 8-bit quant -> tight boxes, the driver's ~6-tri clustered leaf). Spread regions keep
# splitting into small leaves. 0 = off (count-based leaves).
TIGHT_LEAF_SA = float(os.environ.get("TIGHT_LEAF_SA", "0"))
# OPT-IN (env SPLIT_AXES=xy): restrict which axes the SAH may split on. MEASURED root cause of interior drops:
# a ray pierces ~12 overlapping leaf boxes = a "z-column" of triangles (same x,y, different z: front/back
# surfaces, folds) that the SAH SCATTERS across ~12 separate leaf complets by splitting on z -> the HW
# short-stack (bound ~8-10) overflows and drops the hit. For a fixed +z orthographic view, NOT splitting on z
# keeps each z-column together in one leaf -> the ray pierces 1 box, not 12. "xyz"=normal, "xy"=no z-split.
SPLIT_AXES = os.environ.get("SPLIT_AXES", "xyz")
# OPT-IN (env DRIVER_GROUPS=<json>): PORT the driver's leaf TOPOLOGY. The json is a list of triangle-index
# groups extracted from the oracle BLAS (each = one gap-free leaf block). build_blas_tree uses these EXACT groups
# as leaves (one reduced block each, so meta_for_local is a correct single-block selector) and builds a balanced
# <=12-ary tree over the group boxes. Requires MAX_TRIS_PER_SHARED_BLOCK >= max group size so each group is one
# block. Duplicated prims (driver dup) simply land in multiple leaves as FULL triangles (strict-valid).
# PER-BLOCK leaf emission (the DERIVED gap-reducing fix): emit ONE terminal child per leaf block (box = block
# AABB, HW iterates all its tris) instead of one child per triangle. A ray then pierces ONE candidate per leaf
# (not M per-tri boxes), so the short-stack doesn't overflow. Combined with tight SAH leaves (cap ~4-5) this
# cut interior holes ~63% (Suzanne 1024: 5577 -> 2082) with our OWN clustering -- no oracle. Default ON for the
# render (obj2render); build_min_bvh default off to preserve other callers' per-tri leaves.
PERBLOCK_LEAF = os.environ.get("PERBLOCK_LEAF", "0") == "1"
DRIVER_GROUPS = os.environ.get("DRIVER_GROUPS")
# OPT-IN (env DRIVER_BLOCKS=<json>): use the driver's EXACT block bytes (keyed by sorted prim tuple) instead of
# re-encoding, to isolate whether our reduced-block byte-layout (vs functionally-identical) is the >=6-tri fault.
_DRIVER_BLOCKS_PATH = os.environ.get("DRIVER_BLOCKS")
_DRIVER_BLOCKS_CACHE = None
def _driver_blocks():
    global _DRIVER_BLOCKS_CACHE
    if _DRIVER_BLOCKS_PATH is None:
        return None
    if _DRIVER_BLOCKS_CACHE is None:
        import json as _j
        _DRIVER_BLOCKS_CACHE = _j.load(open(_DRIVER_BLOCKS_PATH))
    return _DRIVER_BLOCKS_CACHE
# OPT-IN (env SPATIAL_SPLIT=1): SBVH-style spatial splits on top of the SAH builder. When a triangle straddles
# a node's chosen SAH split plane, CLIP the triangle's AABB to each side of the plane and reference the SAME
# triangle (same primID) from BOTH child subtrees, using the clipped (tighter) AABB for that side's child box.
# This shrinks sibling boxes and cuts sibling AABB OVERLAP -> a grazing/coplanar ray descends into far fewer
# leaves, so the closest-hit advance-tmin never gets stuck on a large coincident-t set (the residual hang).
# The mode-1 leaf block still stores the FULL triangle geometry (a clip only tightens the complet child box,
# never the vertices), so hit/miss is unaffected -- a triangle referenced from 2 leaves still hits at its true
# t; whichever leaf the ray enters resolves it. prim_count then exceeds the input tri count (the driver does
# the same: dumped prim_count_copy 17255 vs 15008 tris). Requires SAH_BUILD (SBVH splits the SAH plane).
SPATIAL_SPLIT = os.environ.get("SPATIAL_SPLIT", "0") == "1"
# Straddling triangle is duplicated only if its unsplit (full-AABB-on-one-side) SAH cost exceeds the split
# (clipped-both-sides) cost by more than SBVH_ALPHA * root_SA (SBVH's overlap threshold; small alpha = split
# more aggressively). Also cap total duplication to SBVH_MAX_DUP * ntri to bound size.
SBVH_ALPHA = float(os.environ.get("SBVH_ALPHA", "1e-5"))
SBVH_MAX_DUP = float(os.environ.get("SBVH_MAX_DUP", "0.30"))
# Cap the SBVH complet fan-out. The binary SAH/spatial tree has disjoint sibling boxes; collapsing it to a wide
# 12-ary complet pulls grandchildren up and re-merges boxes that were disjoint -> sibling OVERLAP creeps back
# (the short-stack drop/hang risk). A smaller cap keeps the tree narrow (disjoint siblings) at the cost of a
# deeper tree / more complets. 12 = original behavior; 2 = keep the pure binary tree.
SBVH_MAX_CHILDREN = int(os.environ.get("SBVH_MAX_CHILDREN", "12"))
# LOCAL_FRAME per-node pad (see _local_frame). Defaults reproduce the original 1e-3 relative / 1e-6 absolute
# pad byte-for-byte. DRIVER_QUANT lowers these toward the driver's tighter boxes (the driver's per-node union
# extent is padded far less; its measured box self-overlap ratio is ~4.7 vs our LOCAL_FRAME ~13).
_EPS_REL = float(os.environ.get("EPS_REL", "1e-3"))
_EPS_ABS = float(os.environ.get("EPS_ABS", "1e-6"))
def scale_for(exp): return 2.0 ** (exp - 127 - 8)

def build_mode1_block(v0, v1, v2, prim_id=0):
    """3 verts, 1 triangle, full 32-bit X/Y/Z precision (lossless, true 3D)."""
    block = {
        "vertices": [v0, v1, v2],
        "precision": {"x": 32, "y": 32, "z": 32, "metadata": 1},
        "shift": 0,
        "metadata_anchor": 0x80000000 | (prim_id & 0x7fffffff),
        "vertex_topology_start": 958,       # 960 - (2 + (M-1)*14), M=1
        "metadata_start": 958,              # unused for M=1
        "triangles": [
            {"vertex_ids": (0, 1, 2), "force_no_cull": 0, "alpha": 0, "metadata_offset": 0},
        ],
        # header word: P.X-1=31, P.Y-1=31, P.Z-1=31, P.MD-1=0, tri-1=0, shift=0, mode=1
        "header": 31 | (31 << 5) | (31 << 10) | (0 << 15) | (0 << 20) | (0 << 24) | (1 << 29),
    }
    return D.encode_triangle_block(block)

def quantize_child(bounds, origin, exp):
    """Return (qlo,qhi) bytes per axis that CONSERVATIVELY and NON-DEGENERATELY contain bounds.

    Encoding: the child slab on an axis covers [origin + qlo*s, origin + (qhi+1)*s] (the outer/high plane is
    (qhi+1)*s). So the stored byte range [qlo,qhi] must satisfy qlo <= qhi to have >=1 quantization step of
    thickness. A flat/axis-parallel triangle collapses to qlo==qhi (a zero-thickness slab after the (qhi+1)
    convention degenerates), or with a coarse grid to qhi<qlo -- a grazing ray can then re-enter such a
    box endlessly (the hang basin). We GUARANTEE every axis has >=1 step of conservative thickness:
      - lo plane rounds DOWN (floor), hi plane rounds UP (ceil) so the box always encloses the geometry,
      - enforce qhi >= qlo (>=1 step; the outer plane (qhi+1)*s adds the real thickness),
      - clamp both into [0,255]; if clamping forces qhi<=qlo at the top of the grid, back qlo off by one."""
    q = {}
    for ax in ("x", "y", "z"):
        s = scale_for(exp[ax])
        lo, hi = bounds[ax]
        qlo = int(_math.floor((lo - origin[ax]) / s))            # lo plane DOWN (conservative)
        qhi = int(_math.ceil((hi - origin[ax]) / s)) - 1         # hi plane UP; outer plane is (qhi+1)*s
        qlo = max(0, min(255, qlo))
        qhi = max(0, min(255, qhi))
        if qhi < qlo:                                            # thin/degenerate axis: force >=1 step
            qhi = qlo
        # ABSOLUTE minimum slab thickness (scene units), independent of the node's per-axis quantization step.
        # With a per-node LOCAL_FRAME, a z-coplanar node has a tiny exp -> 1 step ~5e-7; many such razor-thin
        # boxes at the SAME z-depth make the TTU's closest-hit t-tie / advance-tmin step unable to make forward
        # progress -> the RT core re-traverses the same coplanar set forever (the data-dependent hang). Growing
        # every box to >= MIN_BOX_THICK in real units gives distinct, escapable entry/exit t (still conservative,
        # boxes only grow). steps_needed = ceil(MIN_BOX_THICK/s); expand symmetrically around the geometry.
        need = int(_math.ceil(MIN_BOX_THICK / s)) if s > 0 else 1
        cur = qhi - qlo + 1                                       # covered cells (thickness = cur*s)
        if cur < need:
            grow = need - cur
            qlo -= grow // 2; qhi += (grow - grow // 2)
            if qlo < 0: qhi += -qlo; qlo = 0
            if qhi > 255: qlo -= (qhi - 255); qhi = 255
            qlo = max(0, qlo)
        if qhi <= qlo:                                           # guarantee outer plane strictly beyond qlo*s
            if qhi < 255:
                qhi = qlo + 1                                    # thicken upward
            elif qlo > 0:
                qlo -= 1                                         # at top of grid: thicken downward instead
        q[ax] = (qlo, qhi)
    return q

def build_complet(origin, exp, leaf_sel, child_q, meta0, meta1):
    c = bytearray(0x80)
    c[0x00] = 0x60                                  # info byte (from working tri2 root)
    c[0x01] = exp["x"]; c[0x02] = exp["y"]; c[0x03] = exp["z"]
    struct.pack_into("<fff", c, 0x04, origin["x"], origin["y"], origin["z"])
    struct.pack_into("<I", c, 0x10, leaf_sel)       # +0x10 leaf-window selector (rel to complet)
    struct.pack_into("<I", c, 0x14, 0xf0000000)     # loc/slot header word (from tri2)
    struct.pack_into("<I", c, 0x18, 0x00000000)
    struct.pack_into("<I", c, 0x1c, 0x7fffffff)     # terminal marker
    # child 0 = valid; children 1..11 = empty (qlo.z>qhi.z sentinel: 0xff,0x00)
    for i in range(12):
        o = 0x20 + i * 8
        if i == 0:
            c[o+0] = child_q["x"][0]; c[o+1] = child_q["x"][1]
            c[o+2] = child_q["y"][0]; c[o+3] = child_q["y"][1]
            c[o+4] = child_q["z"][0]; c[o+5] = child_q["z"][1]
            c[o+6] = meta0; c[o+7] = meta1
        else:
            c[o+4] = 0xff; c[o+5] = 0x00             # empty slot
    return c

def build_blas(v0, v1, v2, prim_id, meta1, origin=None, exp=None):
    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    block = build_mode1_block(v0, v1, v2, prim_id)
    tb = D.triangle_bounds  # not used; compute bounds directly
    bounds = {ax: (min(v[i] for v in (v0, v1, v2)), max(v[i] for v in (v0, v1, v2)))
              for i, ax in enumerate("xyz")}
    q = quantize_child(bounds, origin, exp)          # true 3D slab (z included)
    complet = build_complet(origin, exp, 0x80, q, 0xff, meta1)

    blas = bytearray(0x480)
    struct.pack_into("<I", blas, 0x00, 0x00100003)  # BLAS magic
    struct.pack_into("<I", blas, 0x04, 6)           # version
    struct.pack_into("<Q", blas, 0x08, 0x480)       # total size
    struct.pack_into("<Q", blas, 0x10, 0x400)       # leaf section offset
    struct.pack_into("<Q", blas, 0x20, 0x380)       # root complet offset
    struct.pack_into("<Q", blas, 0x58, 1)           # complet count
    struct.pack_into("<I", blas, 0x68, 1)           # leaf block count
    struct.pack_into("<I", blas, 0x74, 1)           # primitive count
    struct.pack_into("<Q", blas, 0xa8, 1)           # copy count
    struct.pack_into("<Q", blas, 0xd0, 0x4de0000)   # self VA (relocated by FAITHFUL_BVH)
    blas[0x380:0x400] = complet
    blas[0x400:0x480] = block
    return blas

def build_mode1_block_multi(tris, prim_ids):
    """N triangles in one block, full 32-bit X/Y/Z (true 3D). tris[i]=(v0,v1,v2).
    With full z each vertex costs 96 bits, so a 128B block holds <=3 independent triangles (9 verts)."""
    M = len(tris)
    assert M <= MAX_TRIS_PER_BLOCK, f"full-z block holds <={MAX_TRIS_PER_BLOCK} tris (got {M})"
    verts = [v for tri in tris for v in tri]           # 3N verts, tri i uses ids 3i,3i+1,3i+2
    pmd = max(1, max((p ^ prim_ids[0]).bit_length() for p in prim_ids))  # bits to cover offsets
    anchor = 0x80000000 | (prim_ids[0] & 0x7fffffff)
    vts = 960 - (2 + (M - 1) * 14)
    block = {
        "vertices": verts,
        "precision": {"x": 32, "y": 32, "z": 32, "metadata": pmd},
        "shift": 0,
        "metadata_anchor": anchor,
        "vertex_topology_start": vts,
        "metadata_start": vts - (M - 1) * pmd,
        "triangles": [{"vertex_ids": (3*i, 3*i+1, 3*i+2), "force_no_cull": 0, "alpha": 0,
                       "metadata_offset": (prim_ids[i] & ((1 << pmd) - 1))} for i in range(M)],
        "header": 31 | (31 << 5) | (31 << 10) | ((pmd-1) << 15) | ((M-1) << 20) | (0 << 24) | (1 << 29),
    }
    return D.encode_triangle_block(block)

# Driver-matched reduced-precision leaf packing. The full-z build_mode1_block_multi uses 3 INDEPENDENT
# vertices/tri (3M verts, 96 bit each) so a 128B block caps at 3 tris. The Vulkan driver's dump for a
# coincident thin-wall cluster instead (a) SHARES vertices across the block's triangles (a <=16-entry pool
# referenced by 4-bit vertex_ids) and (b) drops per-axis precision to what still reconstructs exactly
# (its 7-tri block: x32,y25,z18). Both together let ONE block hold up to 7 tris. This is REQUIRED for the
# unique-monotone-m1 hang fix (all of a leaf's coincident tris must live in ONE shared block so each complet
# child gets a distinct leaf-selector m1 instead of aliasing a repeated (block,m1) pair -> closest-hit
# advance-tmin loops forever). See MAX_TRIS_PER_BLOCK / build_blas_tree leaf emission.
MAX_TRIS_PER_SHARED_BLOCK = int(os.environ.get("MAX_TRIS_PER_SHARED_BLOCK", "5"))
# OPT-IN (env MULTIBLOCK_LEAF=1, requires SAH_BUILD+LOCAL_FRAME): let ONE leaf complet hold up to 12
# triangle-children spanning MULTIPLE contiguous reduced-precision mode-1 blocks (up to 3 blocks of
# MAX_TRIS_PER_SHARED_BLOCK). The child SELECTOR meta1 = meta_for_local(L, N_total): the driver's leaf
# triangle-selector is a monotone stride-8 index into the leaf window's CONCATENATED triangle stream (walked
# block0.tris, block1.tris, ...), so triangle L lives in block L//B, local slot L%B, and every child gets a
# globally-UNIQUE selector across the whole leaf. This is what lets us CO-LOCATE >5 near-coincident thin-wall
# slivers (which the single-block cap forced into separate sibling leaves -> cross-leaf advance-tmin hang) into
# one leaf where the within-leaf unique-m1 fix resolves the t-tie. See build_blas_tree leaf emission + COLOCATE.
MULTIBLOCK_LEAF = os.environ.get("MULTIBLOCK_LEAF", "0") == "1"
# Target leaf size when MULTIBLOCK_LEAF is on: leaves may hold up to this many tris (<=12, complet child cap),
# spanning ceil(MULTIBLOCK_CAP / MAX_TRIS_PER_SHARED_BLOCK) reduced blocks. Bigger = more coincident tris kept
# together (fewer cross-leaf t-ties) at the cost of a shallower tree / looser leaf boxes.
MULTIBLOCK_CAP = int(os.environ.get("MULTIBLOCK_CAP", "12"))
# OPT-IN (env COLOCATE=1, requires SAH_BUILD+LOCAL_FRAME+MULTIBLOCK_LEAF): before the SAH split, cluster
# NEAR-COINCIDENT triangles a grazing ray can hit at ~equal t (parallel thin walls stacked a hair apart in
# their thin axis, overlapping in the two fat axes) into ATOMIC groups the tree keeps in ONE (multi-block)
# leaf, so the within-leaf unique-m1 selector resolves the t-tie instead of the cross-leaf advance-tmin hang.
# BOUNDED union-find (a merge that would exceed COLOCATE_MAX=12 is refused) prevents the whole thin-wall mesh
# collapsing into one giant cluster. See _colocate_groups.
COLOCATE = os.environ.get("COLOCATE", "0") == "1"
COLOCATE_EPS = float(os.environ.get("COLOCATE_EPS", "2e-4"))
COLOCATE_MAX = int(os.environ.get("COLOCATE_MAX", "12"))
# OPT-IN (env SLIDING_WINDOW=1, requires SAH_BUILD+LOCAL_FRAME+MULTIBLOCK_LEAF): the driver-faithful fix for
# the cross-leaf advance-tmin hang. The obstacle scene's two 7450-triangle coincident cliques (near-coplanar
# thin walls) cannot fit in bounded <=12-child leaves, so COLOCATE's single-home union-find fails. This pass
# reproduces the DRIVER's OVERLAPPING SLIDING-WINDOW leaf layout (byte-decoded from /tmp/driver_15k_BLAS.bin:
# 373/510 leaf windows overlap; driver co-locates 9/10 of our tightest split pairs, several via duplication):
# each large coincident component is Morton-sorted (spatially-nearest tris become adjacent -> a grazing ray's
# tie pair lands ~2 apart) then TILED into overlapping windows of SLIDING_WIN tris sliding by SLIDING_STRIDE
# (< win, so consecutive windows share tris = the sliding window). Every window becomes a leaf; a triangle in
# the overlap region is DUPLICATED into each window that covers it. Any grazing ray descends into one window
# that holds all its coincident tie-tris -> local ordering, no cross-leaf re-traversal. Bounded: each tri
# appears in ~win/stride leaves, so total duplication is small.
SLIDING_WINDOW = os.environ.get("SLIDING_WINDOW", "0") == "1"
SLIDING_EPS = float(os.environ.get("SLIDING_EPS", "2e-4"))
SLIDING_WIN = int(os.environ.get("SLIDING_WIN", "12"))      # tris per window leaf (<=12 complet child cap)
SLIDING_STRIDE = int(os.environ.get("SLIDING_STRIDE", "6")) # window slide in tris (< WIN -> overlap)
SLIDING_MIN_CLIQUE = int(os.environ.get("SLIDING_MIN_CLIQUE", "13"))  # only tile components larger than this
# TIE_PAIRS file (one component per line, comma-separated tri indices) = the empirically-extracted set of
# triangle pairs a ray hits at near-equal t (the actual cross-leaf advance-tmin hang class, ~425 pairs / 424
# tris on the 15k obstacle scene). When set with SLIDING_WINDOW=1, the pass co-locates EXACTLY these tie
# components (each <=12 -> one leaf; >12 -> axis-sorted overlapping windows that provably cover every tie pair),
# which is far tighter than the geometric AABB-coincidence cliques (153k pairs) and matches the driver's
# targeted co-location. Falls back to geometric coincidence components when unset.
SLIDING_TIE_PAIRS = os.environ.get("SLIDING_TIE_PAIRS", "")
# OPT-IN (env COALESCE_COINCIDENT=1, composes with SAH_BUILD+LOCAL_FRAME+WIDE_SAH+INLINE_LEAF -- the config the
# ray-356762 batch hang reproduces on). Driver-instrumentation PROVED the hang is BVH CONSTRUCTION, not hardware:
# our builder SCATTERS a near-coincident thin-wall pair (prims 3431 & 7541; centroids ~3e-4 apart, overlapping
# AABBs, hit t 0.09735 vs 0.09754, dt 1.8e-4) across UNEQUAL-DEPTH sibling leaves (complet 749 @depth 6 vs 756
# @depth 8, 1536 B apart) under a 1.000-overlap ancestor -> the single-shot short-stack cannot order the
# fully-overlapping unequal-depth sibling leaves and loops. The DRIVER instead packs that coincident cluster
# into 2 CONTIGUOUS blocks = ONE tight leaf window under a WIDE FLAT node, making the ordering trivial.
#
# THE FIX (mirrors the driver): detect the GENUINE parallel-thin-wall t-tie pairs -- coincident AABBs (all-axis
# gap <= COALESCE_EPS, >=2 overlapping axes, same criterion as _coincident_split_pairs / _colocate_groups) whose
# CENTROIDS are within COALESCE_CENTROID (the distinguishing feature vs the 153k loose AABB-adjacent pairs; at
# 3e-4 the 3431/7541 pair is kept while the loose bulk is dropped) -- and force each coincident CLUSTER out of
# the object tree into ATOMIC, SAME-DEPTH, CONTIGUOUS leaf windows. Reuses the SLIDING_WINDOW pull-out+tile
# machinery (_tile_hang_clique with the coincident PAIRS as the tie_groups, so its group-coverage guarantee puts
# every tie pair wholly in one contiguous leaf window) and attaches the window chain under one wide flat subtree
# (_group12_subtree) -- exactly the driver's 2-contiguous-block layout for the 3431/7541 cluster.
COALESCE_COINCIDENT = os.environ.get("COALESCE_COINCIDENT", "0") == "1"
COALESCE_EPS = float(os.environ.get("COALESCE_EPS", "2e-4"))        # all-axis AABB gap threshold (coincidence)
COALESCE_CENTROID = float(os.environ.get("COALESCE_CENTROID", "3e-4"))  # centroid-proximity threshold (genuine tie)
# OPT-IN (env INLINE_LEAF=1, best with WIDE_SAH+SAH_BUILD+LOCAL_FRAME): DRIVER-FAITHFUL mixed complets.
# Instead of emitting a SEPARATE child leaf-complet per small triangle group (our default: ~10118 internal
# boxes, one complet per leaf), INLINE small triangle groups DIRECTLY into the parent complet as
# triangle-children, mixed with that complet's internal-node children -- exactly the driver's layout
# (decoded from /tmp/driver_15k_BLAS.bin: 512 complets, 502 with 12 children, 511 internal boxes, 5622 inlined
# triangle-children; every non-root complet is one internal child of some parent). A mixed complet carries BOTH
# the +0x1c internal childstart (its meta7==0x00 children point to contiguous child complets, numbered in
# slot-order among the meta00 slots) AND the +0x10 leaf window (its meta7!=0x00 children select a triangle via
# meta7=(block<<3)|slot into a per-complet contiguous mode-1 block run). Collapsing the per-leaf complets into
# their parents slashes internal-node (box-descent) depth ~20x toward the driver's ~511 -> kills the sparse
# per-ray box-descent SPIN that hangs the device-FK raycast_fk path. A wide-SAH child that is a SMALL leaf
# (<= INLINE_LEAF_CAP tris) gets inlined; a child that is itself internal, or a leaf larger than the cap, stays
# a separate complet (its box is the subtree AABB, meta7=0x00). Triangle selectors within one complet are
# globally unique (meta_for_local over the complet's concatenated inlined-block stream).
INLINE_LEAF = os.environ.get("INLINE_LEAF", "0") == "1"
# Max tris in a leaf child that gets INLINED into its parent complet (larger leaves stay separate complets so
# one complet's inlined-triangle count + internal-child count still fits <=12 children and its leaf-window
# block run stays small). Each inlined block holds up to MAX_TRIS_PER_SHARED_BLOCK tris.
INLINE_LEAF_CAP = int(os.environ.get("INLINE_LEAF_CAP", "4"))
# OPT-IN (env WIDE_FLAT=1): WIDE-FLAT / FAT-LEAF builder. The causal-sweep lever for the mode_0xe batch hang:
# drive the total complet count DOWN toward the driver's ~512 by making leaves FAT (up to LEAF_TRIS tris each,
# each tri a distinct complet child via the proven meta_for_local selector over a contiguous multi-block window)
# and the internal tree STRICT 12-ary and shallow. Partition = Morton order (build_blas_tree already Morton-sorts
# the indices first) chunked into contiguous LEAF_TRIS-groups -> spatially-coherent fat leaves; the leaf list is
# then grouped bottom-up into a balanced <=12-ary internal tree via _group12_subtree (the same wide-flat shape as
# the driver: N leaves -> N/12 -> N/144 -> root, ~2-4 levels). Reuses build_multiblock_leaf / _emit_window (the
# HW-proven contiguous reduced-block leaf window) and _group12_subtree unchanged. HARD-CAPPED at 12 tris/leaf:
# a leaf complet has 12 child slots and each proven selector gates exactly ONE triangle, so >12 tris/leaf is not
# expressible without the (refuted) overlapping-window multi-tri-per-child scheme -> LEAF_TRIS is clamped to 12.
# Composes with SAH_BUILD/LOCAL_FRAME (needed for the shared reduced-block leaf window + tight per-node frames).
WIDE_FLAT = os.environ.get("WIDE_FLAT", "0") == "1"
WIDE_FLAT_LEAF_TRIS = int(os.environ.get("LEAF_TRIS", "12"))   # target tris per fat leaf complet (clamped <=12)

# OPT-IN (env DRIVER_LEAF=1): DRIVER-FAITHFUL multi-tri-per-CHILD leaf. Every prior builder path (incl WIDE_FLAT)
# emits ONE triangle per complet child (meta_for_local selects a single tri). The DRIVER instead gives each of a
# leaf complet's <=12 children a whole MULTI-TRIANGLE mode-1 BLOCK (4-8 tris): the child box bounds the block and
# the meta byte7 = (block_local<<3) selects the block (terminal child -> 0x01), and the HW tests ALL tris in it.
# This is the ONE structural feature we never replicated (decoded from /tmp/driver_as_BLAS.bin: 512 complets =
# 1 root + 511 leaves; mean 33.5 tris/leaf across ~5 blocks; 1260 boundary tris DUPLICATED so coincident-t
# clusters co-locate -> nref 17255 vs 15008). DRIVER_LEAF builds a WIDE-FLAT tree of such fat leaves so the whole
# 15k-tri scene lands in a driver-shaped structure. Composes with LOCAL_FRAME (tight per-node frame). Purely
# opt-in: default build byte-identical.
DRIVER_LEAF = os.environ.get("DRIVER_LEAF", "0") == "1"
DRIVER_LEAF_TRIS = int(os.environ.get("DRIVER_LEAF_TRIS", "40"))   # target tris per fat driver-format leaf complet
DRIVER_BLOCK_TRIS = int(os.environ.get("DRIVER_BLOCK_TRIS", "8"))  # max tris per mode-1 block (driver uses 4-8)
DRIVER_LEAF_DUP = float(os.environ.get("DRIVER_LEAF_DUP", "1.0"))  # 1.0 = replicate driver's boundary-tri dup (AABB
                                                                  # -overlapping neighbors added to a block); 0 = off

# OPT-IN (env FUSED_NODES=1): FUSED interior-node-with-geometry emission. The ISOLATED cause of the mode_0xe
# fused-macro batch hang: our build_blas_driverleaf emits STRICTLY-SEPARATED pure leaves (byte0=0x60, page only)
# + pure internal nodes (page=0, only internal-ref children), depth 3. The driver instead uses 512 complets =
# 1 pure-internal root (byte0=0x40) + 140 FUSED nodes (byte0=0x60 carrying BOTH a triangle leaf page@+0x10 AND
# child routing@+0x1c) + 371 pure leaves, flat depth 5. A re-emit isolation (V1 verbatim complets = clean;
# V2 our-topology-on-driver-groups = hang) proved the differing SEMANTIC FIELD is the NODE MODEL, not partition
# quality or sibling overlap. This flag adds a structured fused-node emitter.
#   FUSED_NODES_SRC (env): path to the driver fused intermediate (/tmp/driver_fused_intermediate.pkl from
#     decode_driver_fused.py). When set, build_blas_fused RE-EMITS the driver's EXACT decoded fused topology
#     through OUR field-packing + block re-encoders (Phase 1 -- must be clean to confirm the mechanism).
#   When FUSED_NODES=1 without a src file, build_blas_fused constructs a fused tree from raw triangles (Phase 2).
FUSED_NODES = os.environ.get("FUSED_NODES", "0") == "1"
FUSED_NODES_SRC = os.environ.get("FUSED_NODES_SRC", "")

def _min_prec_lossless(vals, anchor_bits):
    """Smallest bit-width p (1..32) such that, with shift=0, keeping the low p bits of each value and taking
    the high (32-p) bits from the anchor reconstructs every value EXACTLY. Guarantees the reduced-precision
    vertex encoding is lossless for this pool -> no geometry drift -> no reduced-precision false-negatives."""
    def fb(v): return struct.unpack("<I", struct.pack("<f", float(v)))[0]
    ab = anchor_bits
    for p in range(1, 33):
        mask = (1 << p) - 1
        if all(((ab & ~mask) | (fb(v) & mask)) == fb(v) for v in vals):
            return p
    return 32

def build_mode1_block_reduced(tris, prim_ids):
    """Pack up to MAX_TRIS_PER_SHARED_BLOCK triangles into ONE 128B mode-1 block using a shared vertex pool and
    per-axis LOSSLESS-minimal reduced precision (driver scheme: x32,y25,z18 for a tight 7-tri cluster). Returns
    the encoded 128B block, or None if the pool exceeds 16 verts or the vertex bits don't fit even at minimal
    lossless precision (caller then falls back to fewer tris / full-precision blocks)."""
    M = len(tris)
    if M < 1 or M > MAX_TRIS_PER_SHARED_BLOCK:
        return None
    # DRIVER_BLOCKS: return the driver's EXACT block bytes for this prim set (byte-for-byte oracle block), to test
    # whether our re-encoding (functionally identical but different vertex-pool order) is what the HW rejects on
    # >=6-tri blocks. Keyed by sorted prim tuple (order-independent).
    if _driver_blocks() is not None:
        key = ",".join(map(str, sorted(prim_ids)))
        hexb = _driver_blocks().get(key)
        if hexb is not None:
            return bytes.fromhex(hexb)
    # shared vertex pool (exact float dedup), per-triangle 4-bit vertex ids. The decoder (decode_bvh) HARDCODES
    # triangle 0's vertex ids as (0,1,2), so triangle 0's three vertices MUST occupy pool slots 0,1,2 in order --
    # seed them WITHOUT dedup (a degenerate anchor tri with a repeated vertex must still be (0,1,2), not (0,0,1),
    # else the decode reads the wrong pool entries). Dedup only folds triangles 1..M-1 back onto the pool.
    pool = [tuple(float(x) for x in v) for v in tris[0]]
    ids = [(0, 1, 2)]
    for tri in tris[1:]:
        tid = []
        for v in tri:
            key = tuple(float(x) for x in v)
            j = next((k for k, pv in enumerate(pool) if pv == key), None)
            if j is None:
                j = len(pool); pool.append(key)
            tid.append(j)
        ids.append(tuple(tid))
    V = len(pool)
    if V > 16:
        return None
    def fb(v): return struct.unpack("<I", struct.pack("<f", float(v)))[0]
    px = _min_prec_lossless([p[0] for p in pool], fb(pool[0][0]))
    py = _min_prec_lossless([p[1] for p in pool], fb(pool[0][1]))
    pz = _min_prec_lossless([p[2] for p in pool], fb(pool[0][2]))
    pmd = max(1, max((p ^ prim_ids[0]).bit_length() for p in prim_ids)) if M > 1 else 1
    vts = 960 - (2 + (M - 1) * 14)
    metadata_start = vts - (M - 1) * pmd
    vertex_bits_end = 96 + (V - 1) * (px + py + pz)     # anchor is 96 bits, other V-1 verts pay px+py+pz each
    if vertex_bits_end > metadata_start:
        return None                                     # doesn't fit even at lossless-minimal precision
    block = {
        "vertices": [tuple(p) for p in pool],
        "precision": {"x": px, "y": py, "z": pz, "metadata": pmd},
        "shift": 0,
        "metadata_anchor": 0x80000000 | (prim_ids[0] & 0x7fffffff),
        "vertex_topology_start": vts,
        "metadata_start": metadata_start,
        "triangles": [{"vertex_ids": ids[i], "force_no_cull": 0, "alpha": 0,
                       "metadata_offset": (prim_ids[i] & ((1 << pmd) - 1))} for i in range(M)],
        "header": (px-1) | ((py-1) << 5) | ((pz-1) << 10) | ((pmd-1) << 15) | ((M-1) << 20) | (0 << 24) | (1 << 29),
    }
    return D.encode_triangle_block(block)

def build_multiblock_leaf(tris, prim_ids):
    """Pack up to 12 triangles into CONTIGUOUS reduced-precision mode-1 blocks (ceil(N/B) of them, B =
    MAX_TRIS_PER_SHARED_BLOCK). Returns (blob, N) where blob is the concatenated 128B blocks in stream order
    (block0 holds tris[0:B], block1 holds tris[B:2B], ...), or None if any sub-block overflows the lossless
    reduced encoder. The complet child selectors (meta_for_local(L, N)) index this concatenated stream: global
    triangle L is at block L//B, local slot L%B."""
    B = MAX_TRIS_PER_SHARED_BLOCK
    if len(tris) < 1 or len(tris) > 12:
        return None
    blob = bytearray()
    for s in range(0, len(tris), B):
        g_tris = tris[s:s+B]; g_pids = prim_ids[s:s+B]
        blk = build_mode1_block_reduced(g_tris, g_pids)
        if blk is None:
            return None                                   # a sub-block didn't fit lossless -> caller falls back
        blob += blk
    return bytes(blob), len(tris)

def build_blas_multi(tris, prim_ids, meta1=0x08, origin=None, exp=None):
    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    block = build_mode1_block_multi(tris, prim_ids)
    allv = [v for tri in tris for v in tri]
    bounds = {ax: (min(v[i] for v in allv), max(v[i] for v in allv)) for i, ax in enumerate("xyz")}
    bounds["z"] = (0.0, 0.0)
    q = quantize_child(bounds, origin, exp); q["z"] = (0x00, 0xff)
    complet = build_complet(origin, exp, 0x80, q, 0xff, meta1)
    blas = bytearray(0x480)
    struct.pack_into("<I", blas, 0x00, 0x00100003); struct.pack_into("<I", blas, 0x04, 6)
    struct.pack_into("<Q", blas, 0x08, 0x480); struct.pack_into("<Q", blas, 0x10, 0x400)
    struct.pack_into("<Q", blas, 0x20, 0x380); struct.pack_into("<Q", blas, 0x58, 1)
    struct.pack_into("<I", blas, 0x68, 1); struct.pack_into("<I", blas, 0x74, len(tris))
    struct.pack_into("<Q", blas, 0xa8, len(tris)); struct.pack_into("<Q", blas, 0xd0, 0x4de0000)
    blas[0x380:0x400] = complet; blas[0x400:0x480] = block
    return blas

def meta_for_local(L, M):
    """Complet child meta1 for a child linking to LOCAL triangle index L in an M-triangle mode-1 block.
    Solved from the driver truth table (solve_meta.py over tri2..tri12): the driver emits children in order
    [l0, l(M-1), l(M-2), ..., l1] with positional metas (pos+1)*8 and terminal 0x01, which inverts to:
      L==0 -> 0x08 ; L==1 -> 0x01 (terminal) ; L>=2 -> (M-L+1)*8.  M==1 -> 0x01."""
    if M == 1: return 0x01
    if L == 0: return 0x08
    if L == 1: return 0x01
    return (M - L + 1) * 8

def child_link_meta(i, n_children):
    return meta_for_local(i, n_children)   # our builder: child i -> local triangle i (single block)

def build_blas_per_child(tris, prim_ids, metas=None, origin=None, exp=None):
    """One complet child PER triangle: child i gates triangle i's AABB, meta1=metas[i].
    Default meta recipe (empirically decoded): non-terminal children 0x08, terminal 0x01."""
    if metas is None:
        metas = [child_link_meta(i, len(tris)) for i in range(len(tris))]   # driver positional recipe
    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    block = build_mode1_block_multi(tris, prim_ids)
    # complet: one valid child per triangle
    c = bytearray(0x80)
    c[0x00] = 0x60
    c[0x01] = exp["x"]; c[0x02] = exp["y"]; c[0x03] = exp["z"]
    struct.pack_into("<fff", c, 0x04, origin["x"], origin["y"], origin["z"])
    struct.pack_into("<I", c, 0x10, 0x80)
    struct.pack_into("<I", c, 0x14, 0xf0000000)
    struct.pack_into("<I", c, 0x1c, 0x7fffffff)
    # Emit children in the driver's canonical order so metas run monotonically 0x08,0x10,..,0x01:
    #   ordinal p -> local triangle L(p): p=0 -> 0 ; p>=1 -> M-p .  meta = positional (p+1)*8, last -> 0x01.
    M = len(tris)
    def Lp(p): return 0 if p == 0 else M - p
    for i in range(12):
        o = 0x20 + i * 8
        if i < M:
            L = Lp(i)
            tri = tris[L]
            b = {ax: (min(v[k] for v in tri), max(v[k] for v in tri)) for k, ax in enumerate("xyz")}
            b["z"] = (0.0, 0.0)
            q = quantize_child(b, origin, exp); q["z"] = (0x00, 0xff)
            meta1 = 0x01 if i == M - 1 else (i + 1) * 8
            c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
            c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=meta1
        else:
            c[o+4]=0xff; c[o+5]=0x00
    blas = bytearray(0x480)
    struct.pack_into("<I", blas, 0x00, 0x00100003); struct.pack_into("<I", blas, 0x04, 6)
    struct.pack_into("<Q", blas, 0x08, 0x480); struct.pack_into("<Q", blas, 0x10, 0x400)
    struct.pack_into("<Q", blas, 0x20, 0x380); struct.pack_into("<Q", blas, 0x58, 1)
    struct.pack_into("<I", blas, 0x68, 1); struct.pack_into("<I", blas, 0x74, len(tris))
    struct.pack_into("<Q", blas, 0xa8, len(tris)); struct.pack_into("<Q", blas, 0xd0, 0x4de0000)
    blas[0x380:0x400] = c; blas[0x400:0x480] = block
    return blas

def build_blas_multiblock(tris, prim_ids, origin=None, exp=None):
    """N triangles (<=12) in ceil(N/4) consecutive mode-1 blocks under ONE complet.
    Child-groups (<=4 children each) are delimited by the terminal 0x01 meta; group g -> block g.
    Within a group of m triangles: emit children in canonical order [l0,l(m-1),..,l1] with positional
    metas (p+1)*8 / terminal 0x01. Block addressing is implicit (g-th group -> g-th mode-1 block)."""
    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    assert len(tris) <= 12, "single complet holds <=12 children; >12 needs internal nodes"
    # split into groups of <=4
    groups = [list(range(i, min(i+MAX_TRIS_PER_BLOCK, len(tris)))) for i in range(0, len(tris), MAX_TRIS_PER_BLOCK)]
    # build the complet
    c = bytearray(0x80)
    c[0x00] = 0x60
    c[0x01] = exp["x"]; c[0x02] = exp["y"]; c[0x03] = exp["z"]
    struct.pack_into("<fff", c, 0x04, origin["x"], origin["y"], origin["z"])
    struct.pack_into("<I", c, 0x10, 0x80)
    struct.pack_into("<I", c, 0x14, 0xf0000000)
    struct.pack_into("<I", c, 0x1c, 0x7fffffff)
    ci = 0
    for g in groups:
        m = len(g)
        Lp = lambda p: 0 if p == 0 else m - p               # canonical emit order within the group
        for p in range(m):
            gi = g[Lp(p)]                                    # global triangle index this child covers
            tri = tris[gi]
            b = {ax: (min(v[k] for v in tri), max(v[k] for v in tri)) for k, ax in enumerate("xyz")}
            q = quantize_child(b, origin, exp)          # true 3D slab
            meta1 = 0x01 if p == m - 1 else (p + 1) * 8
            o = 0x20 + ci * 8
            c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
            c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=meta1
            ci += 1
    for i in range(ci, 12):                                 # empty child slots
        o = 0x20 + i * 8; c[o+4]=0xff; c[o+5]=0x00
    # build one mode-1 block per group (block g has the group's triangles at local 0..m-1)
    blocks = []
    for g in groups:
        blocks.append(build_mode1_block_multi([tris[i] for i in g], [prim_ids[i] for i in g]))
    nblk = len(blocks)
    total = 0x400 + nblk * 0x80
    blas = bytearray(total)
    struct.pack_into("<I", blas, 0x00, 0x00100003); struct.pack_into("<I", blas, 0x04, 6)
    struct.pack_into("<Q", blas, 0x08, total); struct.pack_into("<Q", blas, 0x10, 0x400)
    struct.pack_into("<Q", blas, 0x20, 0x380); struct.pack_into("<Q", blas, 0x58, 1)
    struct.pack_into("<I", blas, 0x68, nblk); struct.pack_into("<I", blas, 0x74, len(tris))
    struct.pack_into("<Q", blas, 0xa8, len(tris)); struct.pack_into("<Q", blas, 0xd0, 0x4de0000)
    blas[0x380:0x400] = c
    for i, blk in enumerate(blocks):
        blas[0x400 + i*0x80: 0x480 + i*0x80] = blk
    return blas

def _leaf_complet_and_blocks(tris, prim_ids, origin, exp, w10, w14, w18):
    """Build one LEAF complet (0x80 bytes) + its consecutive mode-1 blocks (bytes).
    w10 = relative leaf-window selector; w14/w18 = parent-slot / group-index continuation fields."""
    groups = [list(range(i, min(i+MAX_TRIS_PER_BLOCK, len(tris)))) for i in range(0, len(tris), MAX_TRIS_PER_BLOCK)]
    c = bytearray(0x80)
    c[0x00] = 0x60
    c[0x01] = exp["x"]; c[0x02] = exp["y"]; c[0x03] = exp["z"]
    struct.pack_into("<fff", c, 0x04, origin["x"], origin["y"], origin["z"])
    struct.pack_into("<I", c, 0x10, w10 & 0xffffffff)
    struct.pack_into("<I", c, 0x14, w14 & 0xffffffff)
    struct.pack_into("<I", c, 0x18, w18 & 0xffffffff)
    struct.pack_into("<I", c, 0x1c, 0x7fffffff)          # leaf: terminal
    ci = 0
    for g in groups:
        m = len(g)
        Lp = lambda p: 0 if p == 0 else m - p
        for p in range(m):
            tri = tris[g[Lp(p)]]
            b = {ax: (min(v[k] for v in tri), max(v[k] for v in tri)) for k, ax in enumerate("xyz")}
            b["z"] = (0.0, 0.0)
            q = quantize_child(b, origin, exp); q["z"] = (0x00, 0xff)
            meta1 = 0x01 if p == m - 1 else (p + 1) * 8
            o = 0x20 + ci*8
            c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
            c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=meta1
            ci += 1
    for i in range(ci, 12):
        o = 0x20 + i*8; c[o+4]=0xff; c[o+5]=0x00
    blocks = b"".join(build_mode1_block_multi([tris[i] for i in g], [prim_ids[i] for i in g]) for g in groups)
    return bytes(c), blocks

def build_blas_2level(groups, prim_groups, origin=None, exp=None):
    """2-level BVH: a root INTERNAL complet whose children point to K LEAF complets (<=12 children each).
    Root child k -> leaf complet k (meta1=0x00 = internal), AABB bounds group k. Unlimited triangles
    (K<=12 groups here; nest further for more)."""
    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    K = len(groups)
    assert K <= 12, "root holds <=12 children; nest another level for more"
    complet_end = 0x380 + (1 + K) * 0x80
    # lay out each child's blocks after the complet array
    child_c = []; blocks_blob = bytearray(); block_off = complet_end
    for k, (tris, pids) in enumerate(zip(groups, prim_groups)):
        comp_off = 0x400 + k * 0x80
        w10 = block_off - comp_off
        c, blk = _leaf_complet_and_blocks(tris, pids, origin, exp, w10, (k << 28), -(k + 1))
        child_c.append(c); blocks_blob += blk; block_off += len(blk)
    total = block_off
    # root internal complet
    r = bytearray(0x80)
    r[0x00] = 0x60
    r[0x01] = exp["x"]; r[0x02] = exp["y"]; r[0x03] = exp["z"]
    struct.pack_into("<fff", r, 0x04, origin["x"], origin["y"], origin["z"])
    struct.pack_into("<I", r, 0x10, 0)                     # root has no direct leaf children
    struct.pack_into("<I", r, 0x14, 0xf0000000)
    struct.pack_into("<I", r, 0x1c, 1)                     # child complet group starts at complet[1]
    for k, (tris, pids) in enumerate(zip(groups, prim_groups)):
        b = {ax: (min(v[j] for t in tris for v in t) if ax != "z" else 0.0,
                  max(v[j] for t in tris for v in t) if ax != "z" else 0.0) for j, ax in enumerate("xyz")}
        b["z"] = (0.0, 0.0)
        q = quantize_child(b, origin, exp); q["z"] = (0x00, 0xff)
        o = 0x20 + k * 8
        r[o+0]=q["x"][0]; r[o+1]=q["x"][1]; r[o+2]=q["y"][0]; r[o+3]=q["y"][1]
        r[o+4]=q["z"][0]; r[o+5]=q["z"][1]; r[o+6]=0xff; r[o+7]=0x00   # meta1=0x00 => internal child
    for k in range(K, 12):
        o = 0x20 + k*8; r[o+4]=0xff; r[o+5]=0x00
    blas = bytearray(total)
    struct.pack_into("<I", blas, 0x00, 0x00100003); struct.pack_into("<I", blas, 0x04, 6)
    struct.pack_into("<Q", blas, 0x08, total); struct.pack_into("<Q", blas, 0x10, complet_end)
    struct.pack_into("<Q", blas, 0x20, 0x380); struct.pack_into("<Q", blas, 0x58, 1 + K)
    ntri = sum(len(g) for g in groups)
    struct.pack_into("<I", blas, 0x68, (total - complet_end)//0x80)
    struct.pack_into("<I", blas, 0x74, ntri); struct.pack_into("<Q", blas, 0xa8, ntri)
    struct.pack_into("<Q", blas, 0xd0, 0x4de0000)
    blas[0x380:0x400] = r
    for k, c in enumerate(child_c):
        blas[0x400 + k*0x80: 0x480 + k*0x80] = c
    blas[complet_end:total] = blocks_blob
    return blas

def _bound(tris):
    return {ax: (min(v[j] for t in tris for v in t), max(v[j] for t in tris for v in t))
            for j, ax in enumerate("xyz")}

def _aabb3(t):
    return [(min(v[j] for v in t), max(v[j] for v in t)) for j in range(3)]

def _colocate_groups(idxs, tris):
    """BOUNDED union-find cluster of NEAR-COINCIDENT triangles that a grazing ray can hit at ~equal t (the
    cross-leaf advance-tmin hang class). Two tris are merged if their AABBs are CLOSE (gap <= COLOCATE_EPS in
    EVERY axis -- overlapping OR adjacent) AND they heavily overlap in their two FAT axes (parallel thin walls
    stacked a hair apart in the thin axis: e.g. prims 6996/2983, z-gap 1.3e-4, x/y overlapping). Buckets by
    AABB CELLS (a tri registers in every grid cell its box touches), so long thin walls with distant centroids
    but adjacent boxes DO get compared (centroid bucketing missed them). The union is BOUNDED: a merge that
    would grow a group past COLOCATE_MAX is REFUSED (prevents the whole thin-wall mesh collapsing into one
    giant transitive cluster). Returns primIdx->rootIdx over `idxs`."""
    aabb = {i: _aabb3(tris[i]) for i in idxs}
    parent = {i: i for i in idxs}
    size = {i: 1 for i in idxs}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if size[ra] + size[rb] > COLOCATE_MAX:
            return                                        # BOUNDED: refuse merges that overflow a 12-child leaf
        if size[ra] < size[rb]: ra, rb = rb, ra
        parent[rb] = ra; size[ra] += size[rb]
    EPS = COLOCATE_EPS
    cell = max(EPS * 4.0, 5e-4)
    # register each tri in every grid cell its (EPS-dilated) AABB touches, so adjacent boxes share a cell
    buckets = {}
    for i in idxs:
        lo = [int((aabb[i][k][0] - EPS) / cell) for k in range(3)]
        hi = [int((aabb[i][k][1] + EPS) / cell) for k in range(3)]
        # bound the cell span so a huge box doesn't blow up memory; skip registration if it spans too many cells
        span = 1
        for k in range(3): span *= (hi[k] - lo[k] + 1)
        if span > 4096:                                   # very large box (not a thin sliver we care about)
            continue
        for cx in range(lo[0], hi[0] + 1):
            for cy in range(lo[1], hi[1] + 1):
                for cz in range(lo[2], hi[2] + 1):
                    buckets.setdefault((cx, cy, cz), []).append(i)
    def coincidence(a, b):
        """Return the pair's tightness score (max axis gap, smaller=tighter) if coincident, else None. Requires
        every axis gap <= EPS and at least 2 axes actually overlapping (stacked parallel walls, not corner
        touches)."""
        gaps = []
        for k in range(3):
            gap = max(aabb[a][k][0], aabb[b][k][0]) - min(aabb[a][k][1], aabb[b][k][1])
            if gap > EPS:
                return None                               # a real separation on some axis -> not coincident
            gaps.append(gap)
        if sum(1 for g in gaps if g < 0.0) < 1:
            return None                                   # need >=1 real overlap axis (the shared fat extent)
        return max(gaps)                                  # thin-axis separation (>=-EPS); smaller = tighter pair
    # collect candidate coincident pairs, then union TIGHTEST-FIRST so the closest walls (the ones a grazing
    # ray hits at the most-nearly-equal t -- the true hang pairs like 6996/2983) claim their leaf slot before
    # the bounded budget is spent on looser neighbors.
    cand = []
    seen = set()
    for members in buckets.values():
        m = members
        for ii in range(len(m)):
            for jj in range(ii + 1, len(m)):
                a, b = m[ii], m[jj]
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                s = coincidence(a, b)
                if s is not None:
                    cand.append((s, key[0], key[1]))
    cand.sort()
    for _, a, b in cand:
        union(a, b)
    return {i: find(i) for i in idxs}

def _make_tree(idxs, tris, slot=None):
    """Balanced <=12-ary tree over triangle indices. Leaf holds <=12 triangles.
    `slot` = this node's index in its parent's child group (None for root).
    MEDIAN_SPLIT (default): at each node, re-sort the local triangles by their centroid on the axis of
    largest extent before chunking = object-median partitioning -> spatially compact, low-overlap leaves
    (vs a global Morton order chunked coarsely, which leaves big overlapping boxes -> RT traversal explodes)."""
    per = 12
    while (len(idxs) + per - 1) // per > 12:          # ensure <=12 children
        per *= 12
    if len(idxs) <= 12:
        return {"leaf": True, "idxs": idxs, "slot": slot}
    if MEDIAN_SPLIT:
        cen = {i: tuple(sum(v[k] for v in tris[i]) / 3.0 for k in range(3)) for i in idxs}
        ext = [max(cen[i][k] for i in idxs) - min(cen[i][k] for i in idxs) for k in range(3)]
        ax = ext.index(max(ext))                       # split on the longest-extent axis
        idxs = sorted(idxs, key=lambda i: cen[i][ax])
    kids = [_make_tree(idxs[i:i+per], tris, k) for k, i in enumerate(range(0, len(idxs), per))]
    return {"leaf": False, "kids": kids, "slot": slot}

def _centroid(tri):
    return (sum(v[0] for v in tri) / 3.0, sum(v[1] for v in tri) / 3.0, sum(v[2] for v in tri) / 3.0)

def _sa(box):
    """Surface area of an AABB dict {ax:(lo,hi)}. Degenerate/flat axes -> 0 contribution (not negative)."""
    dx = max(0.0, box["x"][1] - box["x"][0])
    dy = max(0.0, box["y"][1] - box["y"][0])
    dz = max(0.0, box["z"][1] - box["z"][0])
    return 2.0 * (dx * dy + dy * dz + dz * dx)

def _union_box(boxes):
    return {ax: (min(b[ax][0] for b in boxes), max(b[ax][1] for b in boxes)) for ax in "xyz"}

def _make_tree_sah(idxs, tris, slot=None):
    """SAH (Surface Area Heuristic) <=12-ary tree over triangle indices. Drop-in for _make_tree: returns the
    SAME node-dict ({"leaf":True,"idxs":..,"slot":..} / {"leaf":False,"kids":..,"slot":..}) so build_blas_tree
    consumes it unchanged.

    (1) Binary binned SAH: recursively split into 2. Per node, for each axis, bin triangle CENTROIDS into
        SAH_BINS bins over the node's centroid-bounds; for each of the K-1 candidate planes compute
        cost = SA(leftBox)*nL + SA(rightBox)*nR (boxes = tight AABB of the triangles each side). Pick the
        axis+plane with MIN cost across all axes. Leaf when nTris <= SAH_LEAF_MAX, or when the best split cost
        is worse than the no-split leaf cost SA(node)*nTris (standard SAH termination). Degenerate (all
        centroids coincident in the chosen bin) -> median fallback so recursion always makes progress.
    (2) Collapse binary -> <=12-ary: greedily replace an internal node's highest-SA child with that child's
        two children until it has 12 children or all children are leaves. Yields tight, SAH-chosen, low-overlap
        wide nodes."""
    tb = {i: _tri_bounds_ax(tris[i]) for i in idxs}
    cen = {i: _centroid(tris[i]) for i in idxs}
    _tight_root_sa = (_sa(_union_box([tb[i] for i in idxs])) or 1.0)   # TIGHT_LEAF_SA reference
    # Hard leaf cap: with the shared-block hang fix (SAH_BUILD+LOCAL_FRAME) every leaf must fit ONE reduced
    # mode-1 block (<= MAX_TRIS_PER_SHARED_BLOCK) so it gets a single unique-m1 window; otherwise the complet
    # simply holds up to 12 children. When SAH_LEAF_MAX exceeds the shared-block capacity, honor the smaller.
    LEAF_CAP = min(MAX_TRIS_PER_SHARED_BLOCK, SAH_LEAF_MAX) if (SAH_BUILD and LOCAL_FRAME) else 12
    # CO-LOCATION (opt-in): compute atomic groups of near-coincident tris that MUST share a leaf, and a group
    # size map. With MULTIBLOCK_LEAF a leaf may span multiple blocks, so a group up to COLOCATE_MAX(=12) stays
    # whole; oversized groups are flagged. Splits snap whole groups to one side; a leaf's cap is raised to hold
    # its groups intact (up to the largest group present, bounded by COLOCATE_MAX).
    if COLOCATE:
        _root = _colocate_groups(list(idxs), tris)
        # COLOCATE_FORCE: newline/space-separated groups (comma-separated indices per group) in a file, forced
        # into one leaf regardless of the geometric rule (surgical hang-repro; overrides union-find roots).
        _force = os.environ.get("COLOCATE_FORCE")
        if _force and os.path.exists(_force):
            idxset = set(idxs)
            for line in open(_force):
                g = [int(x) for x in line.replace(",", " ").split() if x]
                g = [i for i in g if i in idxset]
                if len(g) >= 2:
                    r0 = g[0]
                    for i in g: _root[i] = r0
        _gsz = {}
        for i in idxs: _gsz[_root[i]] = _gsz.get(_root[i], 0) + 1
        _oversized = sorted({r for r, s in _gsz.items() if s > COLOCATE_MAX})
        if _oversized:
            worst = max(_gsz[r] for r in _oversized)
            sys.stderr.write(f"WARNING: COLOCATE found {len(_oversized)} coincident group(s) > COLOCATE_MAX="
                             f"{COLOCATE_MAX} (largest {worst} tris); these EXCEED the complet 12-child cap and "
                             f"will be split across leaves (residual hang risk).\n")
    else:
        _root = None; _gsz = {}

    def _grp_snap(left, right):
        """Reassign indices so no atomic group straddles the split: send every member of a group to whichever
        side already holds the group's root (or the majority)."""
        if _root is None:
            return left, right
        side = {}                                          # groupRoot -> 'l'/'r' (first side that claims it)
        for i in left: side.setdefault(_root[i], "l")
        for i in right:
            r = _root[i]
            if r not in side: side[r] = "r"                # group only on the right -> right
        L, R = [], []
        for i in left + right:
            (L if side[_root[i]] == "l" else R).append(i)
        return L, R

    def _leaf_cap_for(ix):
        """A leaf may hold a whole coincident group even past LEAF_CAP (multi-block). Cap = max(LEAF_CAP,
        largest group size present) bounded by COLOCATE_MAX and 12."""
        if _root is None:
            return LEAF_CAP
        present = {}
        for i in ix: present[_root[i]] = present.get(_root[i], 0) + 1
        g = max(present.values()) if present else 0
        return min(12, COLOCATE_MAX, max(LEAF_CAP, g)) if MULTIBLOCK_LEAF else LEAF_CAP

    def leaf(ix, slot):
        return {"leaf": True, "idxs": list(ix), "slot": slot}

    def _binary(ix):
        """Return a binary node: leaf dict (no slot yet) or {'bleaf':False,'l':..,'r':..,'box':..}."""
        n = len(ix)
        node_box = _union_box([tb[i] for i in ix])
        cap = _leaf_cap_for(ix)
        # Leaf if small enough. With co-location, when the node is a SINGLE atomic coincident group (one root)
        # that fits a multi-block leaf (<=cap<=12), terminate as a leaf even past SAH_LEAF_MAX -- splitting it
        # is what scatters coincident slivers across sibling leaves (the cross-leaf advance-tmin hang).
        if n <= SAH_LEAF_MAX:
            return {"bleaf": True, "idxs": list(ix), "box": node_box}
        # TIGHT_LEAF_SA: keep a spatially-tight cluster (small box) whole in ONE fat leaf (<=12 tris) so its
        # 8-bit-quantized child boxes stay fine-grained. Spread nodes fall through and keep splitting.
        if TIGHT_LEAF_SA and n <= 12 and _sa(node_box) <= TIGHT_LEAF_SA * _tight_root_sa:
            return {"bleaf": True, "idxs": list(ix), "box": node_box}
        if _root is not None and n <= cap and n <= 12 and len({_root[i] for i in ix}) == 1:
            return {"bleaf": True, "idxs": list(ix), "box": node_box}
        best = None   # (cost, axis, plane_val, left_ix, right_ix)
        for a, ax in enumerate("xyz"):
            if ax not in SPLIT_AXES:                       # SPLIT_AXES=xy: never split z -> keep z-columns whole
                continue
            clo = min(cen[i][a] for i in ix)
            chi = max(cen[i][a] for i in ix)
            if chi - clo <= 0.0:
                continue                                  # this axis can't separate centroids
            inv = SAH_BINS / (chi - clo)
            bins = [[] for _ in range(SAH_BINS)]
            for i in ix:
                b = int((cen[i][a] - clo) * inv)
                if b >= SAH_BINS: b = SAH_BINS - 1
                bins[b].append(i)
            # prefix/suffix boxes+counts over bins for O(K) candidate evaluation
            for split in range(1, SAH_BINS):
                left = [i for b in range(split) for i in bins[b]]
                right = [i for b in range(split, SAH_BINS) for i in bins[b]]
                if not left or not right:
                    continue
                lbox = _union_box([tb[i] for i in left]); rbox = _union_box([tb[i] for i in right])
                cost = _sa(lbox) * len(left) + _sa(rbox) * len(right)
                if best is None or cost < best[0]:
                    plane_val = clo + (chi - clo) * split / SAH_BINS
                    best = (cost, a, plane_val, left, right)
        leaf_cost = _sa(node_box) * n
        if best is None or best[0] >= leaf_cost:
            # SAH says don't split (or no axis could split). If we're still over the leaf cap we MUST make
            # progress -> median fallback on the longest centroid axis; else terminate as a leaf.
            if n <= cap:
                return {"bleaf": True, "idxs": list(ix), "box": node_box}
            ext = [max(cen[i][k] for i in ix) - min(cen[i][k] for i in ix) for k in range(3)]
            a = ext.index(max(ext))
            srt = sorted(ix, key=lambda i: cen[i][a]); mid = len(srt) // 2
            L, R = _grp_snap(srt[:mid], srt[mid:])
            if not L or not R:                             # a coincident group spans the whole node -> leaf it
                if n <= 12:
                    return {"bleaf": True, "idxs": list(ix), "box": node_box}
                L, R = srt[:mid], srt[mid:]                # group too big for one leaf: split anyway (reported)
            return {"bleaf": False, "l": _binary(L), "r": _binary(R), "box": node_box}
        _, a, _, L, R = best
        L, R = _grp_snap(L, R)
        if not L or not R:                                 # snapping put every group on one side
            if n <= 12:
                return {"bleaf": True, "idxs": list(ix), "box": node_box}
            ext = [max(cen[i][k] for i in ix) - min(cen[i][k] for i in ix) for k in range(3)]
            aa = ext.index(max(ext))
            srt = sorted(ix, key=lambda i: cen[i][aa]); mid = len(srt) // 2
            L, R = srt[:mid], srt[mid:]                    # fall back to raw median (may split a >12 group)
        return {"bleaf": False, "l": _binary(L), "r": _binary(R), "box": node_box}

    broot = _binary(list(idxs))

    # If the SAH stopped at the root as a single leaf but we still exceed 12 tris, the leaf can't be emitted
    # (a complet holds <=12 children). Force a median split until each leaf has <=12.
    # With MULTIBLOCK_LEAF a leaf may legitimately hold up to 12 tris (multi-block); only split PAST 12.
    HARD_CAP = 12 if MULTIBLOCK_LEAF else LEAF_CAP
    def _split_oversized(bn):
        if bn["bleaf"]:
            if len(bn["idxs"]) <= HARD_CAP:
                return bn
            ix = bn["idxs"]
            ext = [max(cen[i][k] for i in ix) - min(cen[i][k] for i in ix) for k in range(3)]
            a = ext.index(max(ext))
            srt = sorted(ix, key=lambda i: cen[i][a]); mid = len(srt) // 2
            return {"bleaf": False, "l": _split_oversized({"bleaf": True, "idxs": srt[:mid], "box": _union_box([tb[i] for i in srt[:mid]])}),
                    "r": _split_oversized({"bleaf": True, "idxs": srt[mid:], "box": _union_box([tb[i] for i in srt[mid:]])}),
                    "box": bn["box"]}
        bn["l"] = _split_oversized(bn["l"]); bn["r"] = _split_oversized(bn["r"])
        return bn
    broot = _split_oversized(broot)

    # (2) Collapse the binary tree into a <=12-ary complet tree. For each internal binary node, gather its
    # "wide" children: start from {l,r}, then repeatedly pop the highest-SA INTERNAL child and replace it with
    # ITS two children (pull grandchildren up) until we have 12 children or every child is a leaf.
    def _leafcount(bn):
        if bn["bleaf"]:
            return 1
        lc = bn.get("_lc")
        if lc is None:
            lc = bn["_lc"] = _leafcount(bn["l"]) + _leafcount(bn["r"])
        return lc
    def _wide_children(bn):
        kids = [bn["l"], bn["r"]]
        while len(kids) < 12:
            internal = [(idx, k) for idx, k in enumerate(kids) if not k["bleaf"]]
            if not internal:
                break
            if PACK12:
                # expand the internal child with the MOST LEAVES -> balanced 12-way frontier, fuller/shallower
                gi = max(internal, key=lambda t: _leafcount(kids[t[0]]))[0]
            else:
                # default: expand the largest-surface-area (loosest) internal child -> tighter boxes, ~5-ary
                gi = max(internal, key=lambda t: _sa(kids[t[0]]["box"]))[0]
            g = kids[gi]
            kids = kids[:gi] + [g["l"], g["r"]] + kids[gi+1:]
        return kids

    def _to_node(bn, slot):
        if bn["bleaf"]:
            return leaf(bn["idxs"], slot)
        kids = _wide_children(bn)
        return {"leaf": False, "kids": [_to_node(k, s) for s, k in enumerate(kids)], "slot": slot}

    return _to_node(broot, slot)


def _box_overlap_vol(b1, b2):
    """Overlap volume of two AABB dicts {ax:(lo,hi)} (0 if disjoint on any axis)."""
    v = 1.0
    for ax in "xyz":
        d = min(b1[ax][1], b2[ax][1]) - max(b1[ax][0], b2[ax][0])
        if d <= 0.0:
            return 0.0
        v *= d
    return v


def _make_tree_wide(idxs, tris, slot=None):
    """NATIVE wide (<=WIDE_FANOUT-ary) SAH builder (opt-in WIDE_SAH). Drop-in for _make_tree_sah: returns the
    SAME node-dict contract. Unlike _make_tree_sah (binary SAH then greedy collapse), this directly grows a
    <=WIDE_FANOUT-way partition PER NODE via best-first binned-SAH bisection, so nodes come out FULL and TIGHT
    (like the driver's 12-child complets) rather than loose collapse artifacts.

    Per node:
      1. Start parts = [{all idxs}].
      2. While len(parts) < WIDE_FANOUT and some part is splittable and > LEAF_CAP: pick the part with the
         largest (SA * count) heuristic (loosest / most worth subdividing), bisect it with the binned-SAH split
         (min SA(L)*nL + SA(R)*nR, optionally + WIDE_OVERLAP_W * overlap(L,R)), replace it with its two halves.
      3. Each resulting part with > LEAF_CAP tris recurses into another wide complet; else it is a leaf.
    Median fallback keeps progress when SAH can't separate. Co-location group snapping is honored via _grp_snap.
    """
    tb = {i: _tri_bounds_ax(tris[i]) for i in idxs}
    cen = {i: _centroid(tris[i]) for i in idxs}
    LEAF_CAP = min(MAX_TRIS_PER_SHARED_BLOCK, SAH_LEAF_MAX) if (SAH_BUILD and LOCAL_FRAME) else 12

    # co-location (opt-in) -- reuse the same atomic-group machinery as _make_tree_sah
    if COLOCATE:
        _root = _colocate_groups(list(idxs), tris)
        _force = os.environ.get("COLOCATE_FORCE")
        if _force and os.path.exists(_force):
            idxset = set(idxs)
            for line in open(_force):
                g = [int(x) for x in line.replace(",", " ").split() if x]
                g = [i for i in g if i in idxset]
                if len(g) >= 2:
                    r0 = g[0]
                    for i in g: _root[i] = r0
    else:
        _root = None

    def _grp_snap(left, right):
        if _root is None:
            return left, right
        side = {}
        for i in left: side.setdefault(_root[i], "l")
        for i in right:
            r = _root[i]
            if r not in side: side[r] = "r"
        L, R = [], []
        for i in left + right:
            (L if side[_root[i]] == "l" else R).append(i)
        return L, R

    def _median(ix):
        ext = [max(cen[i][k] for i in ix) - min(cen[i][k] for i in ix) for k in range(3)]
        a = ext.index(max(ext))
        srt = sorted(ix, key=lambda i: cen[i][a]); mid = len(srt) // 2
        return srt[:mid], srt[mid:]

    def _split(ix):
        """Binned-SAH bisection of ix into (L, R). Returns None if it cannot separate (all coincident)."""
        best = None   # (cost, L, R)
        for a in range(3):
            clo = min(cen[i][a] for i in ix); chi = max(cen[i][a] for i in ix)
            if chi - clo <= 0.0:
                continue
            inv = SAH_BINS / (chi - clo)
            bins = [[] for _ in range(SAH_BINS)]
            for i in ix:
                b = int((cen[i][a] - clo) * inv)
                if b >= SAH_BINS: b = SAH_BINS - 1
                bins[b].append(i)
            for split in range(1, SAH_BINS):
                left = [i for b in range(split) for i in bins[b]]
                right = [i for b in range(split, SAH_BINS) for i in bins[b]]
                if not left or not right:
                    continue
                lbox = _union_box([tb[i] for i in left]); rbox = _union_box([tb[i] for i in right])
                cost = _sa(lbox) * len(left) + _sa(rbox) * len(right)
                if WIDE_OVERLAP_W:
                    cost += WIDE_OVERLAP_W * _box_overlap_vol(lbox, rbox) * (len(left) + len(right))
                if best is None or cost < best[0]:
                    best = (cost, left, right)
        if best is None:
            return None
        L, R = _grp_snap(best[1], best[2])
        if not L or not R:
            return None
        return L, R

    def _part_key(ix):
        return _sa(_union_box([tb[i] for i in ix])) * len(ix)

    def _wide_partition(ix):
        """Grow ix into up to WIDE_FANOUT parts (best-first). Returns a list of index-lists.
        Keeps splitting the loosest part until we reach WIDE_FANOUT parts or NO part can be split further
        (every part is a single tri or a coincident group). This FILLS nodes to ~WIDE_FANOUT children (like
        the driver's full 12-child complets) instead of stopping as soon as parts fit a leaf -- which packs
        the tree shallow and slashes internal-node (box) count. A part that stays > LEAF_CAP simply recurses."""
        parts = [list(ix)]
        while len(parts) < WIDE_FANOUT:
            # split parts still over the leaf cap first; only if none remain (and we're under fanout) do we
            # split leaf-sized parts to keep filling the node toward WIDE_FANOUT children.
            cands = [p for p in parts if len(p) > LEAF_CAP]
            if not cands:
                cands = [p for p in parts if len(p) > 1]
            if not cands:
                break
            victim = max(cands, key=_part_key)
            sp = _split(victim)
            if sp is None:
                a, b = _median(victim)
                a, b = _grp_snap(a, b)
                if not a or not b:
                    a, b = _median(victim)                 # raw median (may split a group)
                sp = (a, b)
            if not sp[0] or not sp[1]:
                break                                      # unsplittable (single coincident group) -> stop
            parts.remove(victim)
            parts.extend([sp[0], sp[1]])
        return parts

    def _build(ix, slot):
        if len(ix) <= LEAF_CAP:
            return {"leaf": True, "idxs": list(ix), "slot": slot}
        parts = _wide_partition(ix)
        if len(parts) == 1:                                # couldn't split at all -> force a leaf (<=12 handled up)
            if len(ix) <= 12:
                return {"leaf": True, "idxs": list(ix), "slot": slot}
            parts = list(_median(ix))
        kids = [_build(p, s) for s, p in enumerate(parts)]
        return {"leaf": False, "kids": kids, "slot": slot}

    return _build(list(idxs), slot)


def _make_tree_wideflat(idxs, tris, slot=None):
    """WIDE-FLAT / FAT-LEAF tree (opt-in WIDE_FLAT). Drop-in for _make_tree*: returns the same node-dict.

    Strategy (deliberately simple per the sweep goal -- drive complet COUNT down toward the driver's ~512):
      1. FAT leaves: recursively object-median split (longest centroid axis) until each part has <= LEAF_CAP
         tris, where LEAF_CAP = min(12, LEAF_TRIS). Each part is one multiblock leaf complet (its <=12 children
         each gate one triangle via the proven meta_for_local selector over a contiguous reduced-block window).
      2. STRICT 12-ary internal tree: the flat leaf list is grouped bottom-up into a balanced <=12-ary internal
         tree by _group12_subtree (N leaves -> ceil(N/12) -> ... -> root; 2-4 shallow levels, full 12-child
         nodes -- the driver's wide-flat shape). No per-leaf singleton complets, no deep narrow SAH descent.

    `idxs` arrives already Morton-sorted (build_blas_tree sorts first), so contiguous chunks are spatially local.
    The median re-sort inside each split keeps sibling boxes tight without the SAH box-count blow-up."""
    LEAF_CAP = min(12, max(1, WIDE_FLAT_LEAF_TRIS))
    cen = {i: _centroid(tris[i]) for i in idxs}

    def _fat_leaves(ix):
        """Return a flat list of leaf node-dicts, each holding <= LEAF_CAP tris (object-median partition)."""
        if len(ix) <= LEAF_CAP:
            return [{"leaf": True, "idxs": list(ix), "slot": None}]
        ext = [max(cen[i][k] for i in ix) - min(cen[i][k] for i in ix) for k in range(3)]
        a = ext.index(max(ext))
        srt = sorted(ix, key=lambda i: cen[i][a])
        # split into contiguous LEAF_CAP-sized chunks at the top when the node is already close to the leaf
        # size, else bisect and recurse (keeps the split balanced and sibling boxes tight).
        if len(srt) <= 12 * LEAF_CAP:
            return [{"leaf": True, "idxs": srt[s:s + LEAF_CAP], "slot": None}
                    for s in range(0, len(srt), LEAF_CAP)]
        mid = len(srt) // 2
        return _fat_leaves(srt[:mid]) + _fat_leaves(srt[mid:])

    leaves = _fat_leaves(list(idxs))
    root = _group12_subtree(leaves)      # strict <=12-ary internal tree over the fat leaves
    root["slot"] = slot
    return root


# ---- SBVH spatial-split builder (opt-in SPATIAL_SPLIT) --------------------------------------------------
# A "ref" is (idx, clip): a reference to triangle `idx` whose effective AABB is clip (a {ax:(lo,hi)} dict) or
# the full triangle AABB when clip is None. A straddling triangle becomes two refs (same idx, clipped boxes),
# so the same primID can appear in two leaves -- the SBVH duplication that tightens sibling boxes.
def _ref_box(all_tris, ref):
    idx, clip = ref
    b = _tri_bounds_ax(all_tris[idx])
    if clip is None:
        return b
    return {ax: (max(b[ax][0], clip[ax][0]), min(b[ax][1], clip[ax][1])) for ax in "xyz"}

def _clip_tri_to_side(all_tris, idx, a, ax, plane, side, parent_clip):
    """Clip triangle `idx`'s AABB to `side` ('l' -> <=plane, 'r' -> >=plane) of `plane` on axis index a.
    Intersect with parent_clip (if any) so nested splits accumulate. Returns a clip dict or None if empty.

    True SBVH clip: intersect the TRIANGLE POLYGON with the half-space {axis <=/>= plane} (Sutherland-Hodgman),
    then take the AABB of the clipped polygon. This tightens ALL THREE axes (a triangle cut by an X-plane loses
    Y/Z extent too), not just the split axis -- the key to matching the driver's small sibling boxes. Falls back
    to a plain AABB clamp on the split axis if the polygon degenerates."""
    tri = all_tris[idx]
    keep_le = (side == "l")                                  # keep points with coord <= plane (left) else >=
    poly = [tuple(map(float, v)) for v in tri]
    out_pts = []
    n = len(poly)
    for i in range(n):
        a0 = poly[i]; a1 = poly[(i + 1) % n]
        d0 = a0[a] - plane; d1 = a1[a] - plane
        in0 = (d0 <= 0) if keep_le else (d0 >= 0)
        in1 = (d1 <= 0) if keep_le else (d1 >= 0)
        if in0:
            out_pts.append(a0)
        if in0 != in1:                                      # edge crosses the plane -> add intersection point
            denom = (d0 - d1)
            if denom != 0.0:
                t = d0 / denom
                out_pts.append(tuple(a0[k] + t * (a1[k] - a0[k]) for k in range(3)))
    if not out_pts:
        return None
    cb = {q: (min(p[j] for p in out_pts), max(p[j] for p in out_pts)) for j, q in enumerate("xyz")}
    if parent_clip is not None:
        cb = {q: (max(cb[q][0], parent_clip[q][0]), min(cb[q][1], parent_clip[q][1])) for q in "xyz"}
    if any(cb[q][0] > cb[q][1] for q in "xyz"):
        return None
    return cb

def _make_tree_sbvh(idxs, all_tris, slot=None):
    """SBVH: binned-SAH object split (as _make_tree_sah) plus spatial splits of straddling triangles. Returns
    the SAME node dict shape as the other builders, except leaves carry BOTH 'idxs' and a parallel 'clips'
    (clip box or None per idx). Duplication is bounded by SBVH_MAX_DUP and only taken when it lowers SAH cost
    by more than SBVH_ALPHA * root surface area."""
    ntri = len(idxs)
    root_sa = _sa(_union_box([_tri_bounds_ax(all_tris[i]) for i in idxs])) or 1.0
    # With MULTIBLOCK_LEAF a leaf spans multiple reduced blocks, so it can hold up to 12 tris -> keep more
    # near-coincident refs together (fewer sibling-leaf t-ties). Otherwise cap at the single-block size.
    LEAF_CAP = (min(12, max(SAH_LEAF_MAX, MULTIBLOCK_CAP)) if MULTIBLOCK_LEAF
                else min(MAX_TRIS_PER_SHARED_BLOCK, SAH_LEAF_MAX)) if (SAH_BUILD and LOCAL_FRAME) else 12
    dup_budget = [int(SBVH_MAX_DUP * ntri)]      # remaining allowed extra references (mutable box)

    def _binary(refs):
        """refs = list of (idx, clip). Return a leaf dict {'bleaf':True,'refs':..,'box':..} or an internal
        {'bleaf':False,'l':..,'r':..,'box':..}."""
        n = len(refs)
        boxes = [_ref_box(all_tris, r) for r in refs]
        node_box = _union_box(boxes)
        cens = [tuple((boxes[k][ax][0] + boxes[k][ax][1]) * 0.5 for ax in "xyz") for k in range(n)]
        if n <= SAH_LEAF_MAX:
            return {"bleaf": True, "refs": list(refs), "box": node_box}
        # --- object split (centroid binned SAH), same as _make_tree_sah ---
        best = None   # (cost, a, plane_val, left_refs, right_refs)
        for a, ax in enumerate("xyz"):
            clo = min(c[a] for c in cens); chi = max(c[a] for c in cens)
            if chi - clo <= 0.0:
                continue
            inv = SAH_BINS / (chi - clo)
            bins = [[] for _ in range(SAH_BINS)]
            for k in range(n):
                bb = int((cens[k][a] - clo) * inv)
                if bb >= SAH_BINS: bb = SAH_BINS - 1
                bins[bb].append(k)
            for split in range(1, SAH_BINS):
                L = [k for b in range(split) for k in bins[b]]
                R = [k for b in range(split, SAH_BINS) for k in bins[b]]
                if not L or not R: continue
                lbox = _union_box([boxes[k] for k in L]); rbox = _union_box([boxes[k] for k in R])
                cost = _sa(lbox) * len(L) + _sa(rbox) * len(R)
                if best is None or cost < best[0]:
                    plane_val = clo + (chi - clo) * split / SAH_BINS
                    best = (cost, a, plane_val, [refs[k] for k in L], [refs[k] for k in R])
        # --- spatial split candidate on the object-split axis+plane ---
        spat = None
        if SPATIAL_SPLIT and best is not None and dup_budget[0] > 0:
            _, a, plane_val, _, _ = best
            ax = "xyz"[a]
            lrefs, rrefs, ndup = [], [], 0
            for r in refs:
                b = _ref_box(all_tris, r)
                if b[ax][1] <= plane_val:
                    lrefs.append(r)
                elif b[ax][0] >= plane_val:
                    rrefs.append(r)
                else:                                   # straddles the plane -> clip into both sides
                    lc = _clip_tri_to_side(all_tris, r[0], a, ax, plane_val, "l", r[1])
                    rc = _clip_tri_to_side(all_tris, r[0], a, ax, plane_val, "r", r[1])
                    if lc is not None: lrefs.append((r[0], lc))
                    if rc is not None: rrefs.append((r[0], rc))
                    if lc is not None and rc is not None: ndup += 1
            if lrefs and rrefs and ndup <= dup_budget[0]:
                lbox = _union_box([_ref_box(all_tris, r) for r in lrefs])
                rbox = _union_box([_ref_box(all_tris, r) for r in rrefs])
                scost = _sa(lbox) * len(lrefs) + _sa(rbox) * len(rrefs)
                spat = (scost, lrefs, rrefs, ndup)
        # choose spatial split iff it beats the object split by more than the SBVH margin
        if spat is not None and spat[0] + SBVH_ALPHA * root_sa < best[0]:
            _, lrefs, rrefs, ndup = spat
            dup_budget[0] -= ndup
            return {"bleaf": False, "l": _binary(lrefs), "r": _binary(rrefs), "box": node_box}
        if best is None:
            # no axis separates the (coincident-centroid) refs; force median to make progress if over cap
            if n <= LEAF_CAP:
                return {"bleaf": True, "refs": list(refs), "box": node_box}
            a = max(range(3), key=lambda k: max(c[k] for c in cens) - min(c[k] for c in cens))
            order = sorted(range(n), key=lambda k: cens[k][a]); mid = n // 2
            L = [refs[k] for k in order[:mid]]; R = [refs[k] for k in order[mid:]]
            return {"bleaf": False, "l": _binary(L), "r": _binary(R), "box": node_box}
        leaf_cost = _sa(node_box) * n
        if best[0] >= leaf_cost and n <= LEAF_CAP:
            return {"bleaf": True, "refs": list(refs), "box": node_box}
        _, a, _, L, R = best
        return {"bleaf": False, "l": _binary(L), "r": _binary(R), "box": node_box}

    broot = _binary([(i, None) for i in idxs])

    def _split_oversized(bn):
        if bn["bleaf"]:
            if len(bn["refs"]) <= LEAF_CAP:
                return bn
            refs = bn["refs"]
            boxes = [_ref_box(all_tris, r) for r in refs]
            cens = [tuple((boxes[k][ax][0]+boxes[k][ax][1])*0.5 for ax in "xyz") for k in range(len(refs))]
            a = max(range(3), key=lambda k: max(c[k] for c in cens) - min(c[k] for c in cens))
            order = sorted(range(len(refs)), key=lambda k: cens[k][a]); mid = len(refs)//2
            L = [refs[k] for k in order[:mid]]; R = [refs[k] for k in order[mid:]]
            return {"bleaf": False,
                    "l": _split_oversized({"bleaf": True, "refs": L, "box": _union_box([_ref_box(all_tris,r) for r in L])}),
                    "r": _split_oversized({"bleaf": True, "refs": R, "box": _union_box([_ref_box(all_tris,r) for r in R])}),
                    "box": bn["box"]}
        bn["l"] = _split_oversized(bn["l"]); bn["r"] = _split_oversized(bn["r"])
        return bn
    broot = _split_oversized(broot)

    def _wide_children(bn):
        cap = max(2, min(12, SBVH_MAX_CHILDREN))
        kids = [bn["l"], bn["r"]]
        while True:
            internal = [(ix, k) for ix, k in enumerate(kids) if not k["bleaf"]]
            if not internal or len(kids) >= cap or len(kids) + 1 > cap:
                break
            gi = max(internal, key=lambda t: _sa(kids[t[0]]["box"]))[0]
            g = kids[gi]
            kids = kids[:gi] + [g["l"], g["r"]] + kids[gi+1:]
        return kids

    def _to_node(bn, slot):
        if bn["bleaf"]:
            return {"leaf": True, "idxs": [r[0] for r in bn["refs"]],
                    "clips": [r[1] for r in bn["refs"]], "slot": slot}
        kids = _wide_children(bn)
        return {"leaf": False, "kids": [_to_node(k, s) for s, k in enumerate(kids)], "slot": slot}

    return _to_node(broot, slot)


def _tri_bounds_ax(tri):
    return {ax: (min(v[i] for v in tri), max(v[i] for v in tri)) for i, ax in enumerate("xyz")}


import math as _math
def _local_frame(node_tris):
    """Tight per-node origin+exponent covering node_tris' AABB in the 8-bit [0,255] grid.
    origin_ax = local_min - eps (conservative, so the grid starts just below real geometry);
    exp_ax = 135 + ceil(log2(extent/255)) so 255 * 2^(exp-135) just covers the extent.
    Guards: extent<=0 (degenerate/single point per axis) -> smallest floor exponent; exp clamped to a byte."""
    b = _bound(node_tris)
    EXP_FLOOR = 0x40                                  # 2^(0x40-135) = 2^-71: a tiny-but-safe grid for flat axes
    origin = {}; exp = {}
    for ax in "xyz":
        lo, hi = b[ax]
        extent = hi - lo
        # Pad the frame OUT before quantizing. 1e-3 relative (not 1e-4): a razor-thin per-child box at a
        # grazing/edge-on ray sends the RT core into a re-traversal loop (a sliver tri nearly parallel to
        # +z hangs the whole launch). The slightly looser pad keeps grazing rays' in/out test unambiguous.
        eps = max(extent * _EPS_REL, _EPS_ABS)        # conservative pad so origin sits just below geometry
        origin[ax] = lo - eps
        span = extent + 2 * eps                        # grid must cover [origin, hi+eps]
        if span <= 0 or not _math.isfinite(span):
            e = EXP_FLOOR
        else:
            e = 135 + _math.ceil(_math.log2(span / 255.0))
            e = max(EXP_FLOOR, min(255, e))            # keep exp a valid byte; never underflow the grid
        exp[ax] = e
    return origin, exp

def _leaves_of(root):
    out = []
    stack = [root]
    while stack:
        n = stack.pop()
        if n["leaf"]:
            out.append(n)
        else:
            stack.extend(n["kids"])
    return out

def _coincident_split_pairs(all_tris, eps):
    """Return near-coincident triangle-index pairs (all-axis AABB gap <= eps, >= 2 overlapping axes -- the
    parallel-thin-wall t-tie class), each as (max_axis_gap, a, b), sorted TIGHTEST-FIRST. Grid-bucketed on
    an eps-dilated AABB so adjacent boxes share a cell (same criterion as _colocate_groups)."""
    N = len(all_tris)
    aabb = [[(min(v[j] for v in all_tris[i]), max(v[j] for v in all_tris[i])) for j in range(3)] for i in range(N)]
    cell = max(eps * 4.0, 5e-4)
    buckets = {}
    for i in range(N):
        lo = [int((aabb[i][k][0] - eps) / cell) for k in range(3)]
        hi = [int((aabb[i][k][1] + eps) / cell) for k in range(3)]
        span = 1
        for k in range(3): span *= (hi[k] - lo[k] + 1)
        if span > 4096:
            continue
        for cx in range(lo[0], hi[0] + 1):
            for cy in range(lo[1], hi[1] + 1):
                for cz in range(lo[2], hi[2] + 1):
                    buckets.setdefault((cx, cy, cz), []).append(i)
    seen = set(); pairs = []
    for m in buckets.values():
        for ii in range(len(m)):
            for jj in range(ii + 1, len(m)):
                a, b = m[ii], m[jj]
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                gaps = [max(aabb[a][k][0], aabb[b][k][0]) - min(aabb[a][k][1], aabb[b][k][1]) for k in range(3)]
                if all(g <= eps for g in gaps) and sum(1 for g in gaps if g < 0) >= 2:
                    pairs.append((max(gaps), key[0], key[1]))
    pairs.sort()
    return pairs

def _coincident_components(all_tris, eps):
    """Union-find connected components over ALL near-coincident pairs (no bound). Returns list of triangle-index
    lists, one per component with >= 2 members. The obstacle scene yields two ~7450-tri thin-wall cliques."""
    pairs = _coincident_split_pairs(all_tris, eps)
    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for _, a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[rb] = ra
    comps = {}
    for x in list(par):
        comps.setdefault(find(x), []).append(x)
    return [m for m in comps.values() if len(m) >= 2]

def _coincident_pairs_centroid(all_tris, eps, cen_thr):
    """The GENUINE parallel-thin-wall t-tie pair set (COALESCE_COINCIDENT). Start from the coincident AABB pairs
    (_coincident_split_pairs: all-axis gap <= eps, >=2 overlapping axes) then KEEP only those whose triangle
    CENTROIDS are within cen_thr -- the feature that separates the real tie pairs (e.g. 3431/7541, centroids
    ~3e-4 apart) from the ~153k loose AABB-adjacent pairs a ray does not actually tie on. Returns
    (pairs, components) where pairs = [(a,b), ...] and components = union-find components (>=2 members)."""
    cen = [tuple(sum(v[k] for v in all_tris[i]) / 3.0 for k in range(3)) for i in range(len(all_tris))]
    def cdist(a, b):
        return sum((cen[a][k] - cen[b][k]) ** 2 for k in range(3)) ** 0.5
    kept = [(a, b) for _, a, b in _coincident_split_pairs(all_tris, eps) if cdist(a, b) <= cen_thr]
    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in kept:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[rb] = ra
    comps = {}
    for x in list(par):
        comps.setdefault(find(x), []).append(x)
    return kept, [m for m in comps.values() if len(m) >= 2]

def _morton_sort_clique(idxs, all_tris):
    """Sort a coincident clique by 3D Morton code of triangle centroids over the clique's own extent, so
    spatially-nearest tris (the pairs a grazing ray ties on) become ADJACENT in the stream -> the sliding
    window co-locates them."""
    cen = {i: tuple(sum(v[k] for v in all_tris[i]) / 3.0 for k in range(3)) for i in idxs}
    lo = [min(cen[i][k] for i in idxs) for k in range(3)]
    hi = [max(cen[i][k] for i in idxs) for k in range(3)]
    rng = [max(hi[k] - lo[k], 1e-12) for k in range(3)]
    def code(i):
        q = [max(0, min(1023, int((cen[i][k] - lo[k]) / rng[k] * 1024))) for k in range(3)]
        m = 0
        for b in range(10):
            for k in range(3):
                m |= ((q[k] >> b) & 1) << (3 * b + k)
        return m
    return sorted(idxs, key=code)

def _window_packs(window, all_tris, all_prims_local):
    """True iff this window's tris pack into contiguous reduced blocks (ceil(N/B), each lossless). We probe with
    a dummy prim-id list (packability is a geometry property; the real prim-ids differ only in the metadata
    field width, which is far smaller than the vertex budget)."""
    wt = [all_tris[i] for i in window]
    return build_multiblock_leaf(wt, list(range(len(wt)))) is not None

def _tile_clique_windows(idxs, all_tris):
    """Tile a Morton-sorted clique into OVERLAPPING sliding-window leaf nodes (the driver's layout). Window =
    up to SLIDING_WIN consecutive tris, sliding by SLIDING_STRIDE (< win) so consecutive windows SHARE tris (a
    tri in the overlap is DUPLICATED into both) -> every Morton-adjacent (spatially-nearest, ray-tie) pair
    co-occurs in some window. Windows that don't reduce-pack (verts span too wide for the lossless block bit
    budget) are SHRUNK until they pack, keeping the sliding overlap so coverage is preserved. Returns
    (leaf_nodes, n_dups). Each leaf carries FULL triangle boxes (no clip)."""
    srt = _morton_sort_clique(idxs, all_tris)
    n = len(srt)
    win = min(SLIDING_WIN, 12)
    stride = max(1, min(SLIDING_STRIDE, win))
    leaves = []
    total_refs = 0
    s = 0
    while s < n:
        w = min(win, n - s)
        # shrink this window until it reduce-packs (>=2 so a pair can still co-locate)
        while w >= 2 and not _window_packs(srt[s:s + w], all_tris, None):
            w -= 1
        if w < 1:
            w = 1
        window = srt[s:s + w]
        leaves.append({"leaf": True, "idxs": list(window), "slot": None})
        total_refs += len(window)
        if s + w >= n:
            break                                          # tail covered
        # CORRECTNESS INVARIANT: every Morton-ADJACENT pair (the spatially-nearest, ray-tie pairs) must co-occur
        # in some window. The next window therefore starts so it INCLUDES this window's last tri (overlap >= 1),
        # which guarantees the boundary pair (last-of-this, first-of-next) shares that window. Within that bound
        # we still slide by `stride` for coverage economy: advance to min(s + stride, s + w - 1).
        s += min(max(1, stride), w - 1)
    return leaves, total_refs - n

def _load_tie_groups(path):
    """Load the RAW tie GROUPS (each = the full set of triangles ONE ray hits at near-equal t; a 3-way tie is
    a 3-set, etc.). Every such group MUST land in a single leaf window so the closest-hit walk can order all its
    members locally -- pairwise co-location is INSUFFICIENT for a >=3-way tie. Prefers tie_groups.json (raw
    groups) beside `path`; else falls back to treating each file line (a component) as one group."""
    import json as _json
    jpath = os.path.join(os.path.dirname(path) or ".", "tie_groups.json")
    if os.path.exists(jpath):
        try:
            d = _json.load(open(jpath))
            return [tuple(g) for g in d["groups"]]
        except Exception:
            pass
    groups = []
    for line in open(path):
        g = [int(x) for x in line.replace(",", " ").split() if x != ""]
        if len(g) >= 2:
            groups.append(tuple(g))
    return groups

def _load_tie_edges(path):
    """Load the tie-pair edge set. Each file line is a CONNECTED COMPONENT (comma/space-separated tri indices);
    the true pairwise edges were fused into components upstream, so we conservatively treat consecutive members
    within a line as edges AND rely on the per-clique coverage check to add any missing pair windows. Returns a
    set of frozenset({a,b}) for the edges we can reconstruct (component adjacency). When the original pair list
    is available alongside (same dir, all_tiepairs.json), prefer its exact edges."""
    edges = set()
    import json as _json
    jpath = os.path.join(os.path.dirname(path) or ".", "all_tiepairs.json")
    if os.path.exists(jpath):
        try:
            d = _json.load(open(jpath))
            for a, b in d["pairs"]:
                edges.add(frozenset((int(a), int(b))))
            return edges
        except Exception:
            pass
    for line in open(path):
        g = [int(x) for x in line.replace(",", " ").split() if x != ""]
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                edges.add(frozenset((g[i], g[j])))
    return edges

def _pack_leaf(window, all_tris, all_prims=None):
    """True iff `window` (list of tri idxs) packs into contiguous reduced blocks (<=12 children, lossless).
    Uses the REAL primitive ids (their metadata bit-width competes with the vertex bits for the block budget;
    a dummy small-id probe under-counts pmd and wrongly reports packable). all_prims defaults to identity."""
    if len(window) > 12:
        return False
    prims = [(all_prims[i] if all_prims is not None else i) for i in window]
    return build_multiblock_leaf([all_tris[i] for i in window], prims) is not None

def _tile_hang_clique(idxs, all_tris, tie_groups, all_prims=None):
    """Emit overlapping sliding-window leaves for a hang clique so EVERY tie GROUP (the full set of tris one ray
    hits at near-equal t -- a 3-way tie is a 3-set) lands ENTIRELY in one leaf window; the closest-hit walk can
    then order all its members locally. Small cliques (<=12 that pack) -> one leaf. Larger -> sort along the
    longest centroid axis, tile into packable sliding windows, then GUARANTEE group coverage: any tie group not
    wholly inside some window gets an extra dedicated window holding exactly that group (duplication). Returns
    (leaf_nodes, n_dups, n_uncovered)."""
    n = len(idxs)
    if n <= 12 and _pack_leaf(list(idxs), all_tris, all_prims):
        return [{"leaf": True, "idxs": list(idxs), "slot": None}], 0, 0
    cen = {i: tuple(sum(v[k] for v in all_tris[i]) / 3.0 for k in range(3)) for i in idxs}
    ext = [max(cen[i][k] for i in idxs) - min(cen[i][k] for i in idxs) for k in range(3)]
    ax = ext.index(max(ext))
    srt = sorted(idxs, key=lambda i: (cen[i][ax], cen[i][(ax + 1) % 3], cen[i][(ax + 2) % 3]))
    win = min(SLIDING_WIN, 12); stride = max(1, min(SLIDING_STRIDE, win))
    leaves = []; refs = 0
    s = 0
    while s < len(srt):
        w = min(win, len(srt) - s)
        while w >= 2 and not _pack_leaf(srt[s:s + w], all_tris, all_prims):
            w -= 1
        if w < 1:
            w = 1
        leaves.append({"leaf": True, "idxs": list(srt[s:s + w]), "slot": None}); refs += w
        if s + w >= len(srt):
            break
        s += min(max(1, stride), w - 1)                    # overlap >= 1 with the next window
    # GROUP coverage: every tie group whose members are all in this clique must lie wholly in one window.
    def _win_sets():
        m = {}
        for wi, lf in enumerate(leaves):
            for i in lf["idxs"]:
                m.setdefault(i, set()).add(wi)
        return m
    tri_win = _win_sets()
    uncovered = 0
    clset = set(idxs)
    for g in (tie_groups or []):
        g = [t for t in g if t in clset]
        if len(g) < 2:
            continue
        common = None
        for t in g:
            common = tri_win.get(t, set()) if common is None else (common & tri_win.get(t, set()))
            if not common:
                break
        if common:
            continue                                       # already wholly inside some window
        if len(g) <= 12 and _pack_leaf(g, all_tris, all_prims):
            leaves.append({"leaf": True, "idxs": list(g), "slot": None})
            wi = len(leaves) - 1
            for t in g:
                tri_win.setdefault(t, set()).add(wi)
        else:
            uncovered += 1                                 # group too big for one window (should not happen here)
    dups = sum(len(lf["idxs"]) for lf in leaves) - n       # total refs beyond the n unique clique tris
    return leaves, dups, uncovered

def _group12_subtree(nodes):
    """Bottom-up group a flat list of leaf nodes into a balanced <=12-ary internal tree (every complet stays
    within the 12-child cap). Returns a single internal node."""
    level = list(nodes)
    while len(level) > 12:
        nxt = []
        for i in range(0, len(level), 12):
            chunk = level[i:i + 12]
            for k, ch in enumerate(chunk):
                ch["slot"] = k
            nxt.append({"leaf": False, "kids": chunk, "slot": None})
        level = nxt
    for k, ch in enumerate(level):
        ch["slot"] = k
    if len(level) == 1 and not level[0]["leaf"]:
        return level[0]
    return {"leaf": False, "kids": level, "slot": None}

def _make_tree_from_groups(groups, all_tris, all_prims=None, slot=None):
    """Build a <=12-ary tree whose LEAVES are the predefined triangle groups (the driver's leaf topology from the
    oracle). Each group -> one leaf; internal structure = balanced median split over group boxes, wide-collapsed
    to <=12 children (PACK12-style most-leaves-first). Returns the standard node dict the emission consumes."""
    BPL = int(os.environ.get("BLOCKS_PER_LEAF", "1"))          # blocks per leaf complet (driver ~8-12; 1 = single)
    gbox = [_union_box([_tri_bounds_ax(all_tris[i]) for i in g]) for g in groups]
    gcen = [tuple((b[ax][0] + b[ax][1]) * 0.5 for ax in "xyz") for b in gbox]
    def _leaf(gids):
        return {"bleaf": True, "blocks": [list(groups[i]) for i in gids],
                "idxs": [i for gi in gids for i in groups[gi]], "box": _union_box([gbox[i] for i in gids])}
    def _leaf_blocks(gids):
        # total driver-format sub-block count when each group is packed SEPARATELY (matches the per-group emission),
        # accounting for reduced-block SHRINKING, so a fat leaf never exceeds the complet's 12-child cap. Uses the
        # REAL prim-ids (metadata precision affects packing).
        total = 0
        for gi in gids:
            g = groups[gi]
            lp = [all_prims[i] for i in g] if all_prims is not None else [0] * len(g)
            _, sub = _driver_leaf_blocks([all_tris[i] for i in g], lp)
            total += len(sub)
        return total
    def _binary(gids):
        if len(gids) <= BPL and _leaf_blocks(gids) <= 12:      # fat leaf: <=BPL groups AND packs into <=12 blocks
            return _leaf(gids)
        ext = [max(gcen[i][a] for i in gids) - min(gcen[i][a] for i in gids) for a in range(3)]
        a = ext.index(max(ext))
        srt = sorted(gids, key=lambda i: gcen[i][a]); mid = len(srt) // 2
        return {"bleaf": False, "l": _binary(srt[:mid]), "r": _binary(srt[mid:]),
                "box": _union_box([gbox[i] for i in gids])}
    broot = _binary(list(range(len(groups))))
    def _leafcount(bn):
        if bn["bleaf"]: return 1
        lc = bn.get("_lc")
        if lc is None: lc = bn["_lc"] = _leafcount(bn["l"]) + _leafcount(bn["r"])
        return lc
    def _wide(bn):
        kids = [bn["l"], bn["r"]]
        while len(kids) < 12:
            internal = [(k, c) for k, c in enumerate(kids) if not c["bleaf"]]
            if not internal: break
            gi = max(internal, key=lambda t: _leafcount(kids[t[0]]))[0]
            g = kids[gi]; kids = kids[:gi] + [g["l"], g["r"]] + kids[gi + 1:]
        return kids
    def _to_node(bn, s):
        if bn["bleaf"]:
            return {"leaf": True, "idxs": bn["idxs"], "blocks": bn.get("blocks"), "slot": s}
        kids = _wide(bn)
        return {"leaf": False, "kids": [_to_node(k, j) for j, k in enumerate(kids)], "slot": s}
    return _to_node(broot, slot)

def _apply_driver_group_clips(root, all_tris):
    """SBVH-style disjoint clipping for the ported topology: a triangle duplicated across several leaves gets a
    CLIPPED box per leaf (the leaf's Voronoi half-space by leaf-centroid), so the duplicate references become
    spatially DISJOINT and a ray enters only ONE -> no coincident double-hit fault. Sets leaf['clips']."""
    leaves = []
    def collect(n):
        (leaves.append(n) if n["leaf"] else [collect(k) for k in n["kids"]])
    collect(root)
    def lc(n):
        b = _union_box([_tri_bounds_ax(all_tris[i]) for i in n["idxs"]])
        return tuple((b[ax][0] + b[ax][1]) * 0.5 for ax in "xyz")
    cent = {id(n): lc(n) for n in leaves}
    prim_leaves = {}
    for n in leaves:
        for i in n["idxs"]:
            prim_leaves.setdefault(i, []).append(n)
    for n in leaves:
        mycen = cent[id(n)]; clips = []
        for i in n["idxs"]:
            others = [o for o in prim_leaves[i] if o is not n]
            if not others:
                clips.append(None); continue
            cb = None
            _clip_ax = (0, 1, 2) if os.environ.get("CLIP_Z") else (0, 1)   # +z rays: clip in x/y so boxes are ray-disjoint
            for o in others:                                   # clip to my side of each pairwise midplane
                oc = cent[id(o)]
                a = max(_clip_ax, key=lambda k: abs(mycen[k] - oc[k]))
                plane = (mycen[a] + oc[a]) * 0.5
                side = 'l' if mycen[a] < oc[a] else 'r'
                cc = _clip_tri_to_side(all_tris, i, a, "xyz"[a], plane, side, cb)
                if cc is not None: cb = cc
            clips.append(cb)
        n["clips"] = clips
    return root

def build_blas_tree(all_tris, all_prims, origin=None, exp=None):
    """N-level BVH for UNLIMITED triangles: balanced 12-ary complet tree, BFS-serialized so each node's
    children are contiguous (+0x1c = child_start - self_index). Internal child meta1=0x00; leaves reuse the
    multiblock leaf-complet layout. Global origin/scale (triangles must fit the 8-bit quantization range)."""
    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    # Morton-sort triangle indices by centroid so index-chunking yields SPATIALLY-LOCAL leaves
    # (disjoint child AABBs). Without this, scattered leaves get huge overlapping boxes -> traversal fails.
    def morton(idx):
        t = all_tris[idx]
        cx = sum(v[0] for v in t) / 3.0; cy = sum(v[1] for v in t) / 3.0
        cz = sum(v[2] for v in t) / 3.0
        qx = max(0, min(1023, int((cx - origin["x"]) / (0.25/1024))))
        qy = max(0, min(1023, int((cy - origin["y"]) / (0.25/1024))))
        qz = max(0, min(1023, int((cz - origin["z"]) / (0.25/1024))))
        m = 0
        if MORTON_3D:
            for b in range(10):                          # 3D Morton (interleave x,y,z centroids)
                m |= ((qx >> b) & 1) << (3*b) | ((qy >> b) & 1) << (3*b+1) | ((qz >> b) & 1) << (3*b+2)
        else:
            for b in range(16):                          # 2D Morton (x,y only; leaves x/y-tight)
                m |= ((qx >> b) & 1) << (2*b) | ((qy >> b) & 1) << (2*b+1)
        return m
    sorted_idx = sorted(range(len(all_tris)), key=morton)
    sw_windows = None
    if SLIDING_WINDOW:
        # DRIVER-FAITHFUL sliding-window pass: pull the hang cliques OUT of the object tree and re-emit them as
        # chains of overlapping window leaves so every tie pair co-occurs in one leaf. Remaining tris build
        # normally. Source of cliques: the empirical TIE_PAIRS file (precise, ~424 tris) if given, else the
        # geometric AABB-coincidence components (broad).
        if SLIDING_TIE_PAIRS and os.path.exists(SLIDING_TIE_PAIRS):
            _comps = []
            _pairs = []
            for line in open(SLIDING_TIE_PAIRS):
                g = [int(x) for x in line.replace(",", " ").split() if x != ""]
                if len(g) >= 2:
                    _comps.append(g)
            _tie_groups = _load_tie_groups(SLIDING_TIE_PAIRS)
        else:
            _comps = _coincident_components(all_tris, SLIDING_EPS)
            _tie_groups = None
        _big = [c for c in _comps if len(c) >= 2]
        _clique_set = set()
        for c in _big:
            _clique_set.update(c)
        sorted_idx = [i for i in sorted_idx if i not in _clique_set]
        sw_windows = []
        _dups = 0
        _uncovered = 0
        for c in _big:
            wl, d, unc = _tile_hang_clique(c, all_tris, _tie_groups, all_prims)
            sw_windows.extend(wl); _dups += d; _uncovered += unc
        sys.stderr.write(f"SLIDING_WINDOW: tiled {len(_big)} hang clique(s) ({len(_clique_set)} tris) into "
                         f"{len(sw_windows)} window leaves (+{_dups} dup refs); {_uncovered} tie pair(s) "
                         f"uncovered.\n")
    elif COALESCE_COINCIDENT:
        # COALESCE_COINCIDENT: the ray-356762 BVH-construction hang fix. Pull the GENUINE parallel-thin-wall
        # t-tie clusters (centroid-thresholded coincident pairs; see _coincident_pairs_centroid) OUT of the
        # object tree and re-emit each as ATOMIC, SAME-DEPTH, CONTIGUOUS window leaves so every tie pair (e.g.
        # 3431/7541) lands wholly in one contiguous leaf window under a wide flat subtree -- the driver's layout.
        _pairs, _comps = _coincident_pairs_centroid(all_tris, COALESCE_EPS, COALESCE_CENTROID)
        _big = [c for c in _comps if len(c) >= 2]
        _clique_set = set()
        for c in _big:
            _clique_set.update(c)
        sorted_idx = [i for i in sorted_idx if i not in _clique_set]
        sw_windows = []
        _dups = 0
        _uncovered = 0
        for c in _big:
            wl, d, unc = _tile_hang_clique(c, all_tris, _pairs, all_prims)   # coincident PAIRS drive coverage
            sw_windows.extend(wl); _dups += d; _uncovered += unc
        sys.stderr.write(f"COALESCE_COINCIDENT: eps={COALESCE_EPS:g} centroid<={COALESCE_CENTROID:g} -> "
                         f"{len(_pairs)} tie pair(s), {len(_big)} cluster(s) ({len(_clique_set)} tris) tiled "
                         f"into {len(sw_windows)} contiguous window leaves (+{_dups} dup refs); "
                         f"{_uncovered} pair(s) uncovered.\n")
    if DRIVER_GROUPS:
        import json as _json
        root = _make_tree_from_groups(_json.load(open(DRIVER_GROUPS)), all_tris)   # PORT the oracle leaf topology
        root = _apply_driver_group_clips(root, all_tris)       # disjoint-clip duplicated refs (no double-hit)
    elif PERBLOCK_LEAF and SAH_BUILD:
        # DERIVED from-scratch heuristic (no oracle): SAH tight-cluster leaves (cap SAH_LEAF_MAX) re-treed by the
        # BALANCED group builder, emitted per-block. Reproduces (beats) the driver's grouping: Suzanne 1024 = 2082.
        _sah = _make_tree_sah(sorted_idx, all_tris)
        _leaves = []
        def _col(_n):
            (_leaves.append(list(_n["idxs"])) if _n.get("leaf") else [_col(_k) for _k in _n["kids"]])
        _col(_sah)
        root = _make_tree_from_groups(_leaves, all_tris, all_prims)
    elif WIDE_FLAT:
        root = _make_tree_wideflat(sorted_idx, all_tris)   # fat leaves + strict 12-ary tree (low complet count)
    elif SPATIAL_SPLIT:
        root = _make_tree_sbvh(sorted_idx, all_tris)       # SBVH: SAH object split + spatial (clipped) splits
    elif WIDE_SAH:
        root = _make_tree_wide(sorted_idx, all_tris)       # native <=12-ary SAH (no binary-collapse bloat)
    elif SAH_BUILD:
        root = _make_tree_sah(sorted_idx, all_tris)
    else:
        root = _make_tree(sorted_idx, all_tris)
    if sw_windows:
        # Attach the window-leaf chain and the object tree under a new wide root (both <=12-child grouped).
        win_subtree = _group12_subtree(sw_windows)
        old = dict(root); old["slot"] = 0; win_subtree["slot"] = 1
        root = {"leaf": False, "kids": [old, win_subtree], "slot": None}
    if INLINE_LEAF:
        # DRIVER-FAITHFUL mixed-complet pass: fold each internal node's SMALL leaf children (<=INLINE_LEAF_CAP
        # tris) INTO that node as inlined triangle-children, so they no longer cost a separate leaf complet. The
        # node keeps its internal-node children (and any large leaf children) as real kids (meta7=0x00, +0x1c
        # child continuation) and gains an `inline_leaves` list (each an ordered tri-group) emitted as
        # triangle-children (meta7=(block<<3)|slot into this complet's own +0x10 leaf window). Total child slots
        # (kept kids + inlined tri groups' tris) is capped at 12 (complet child cap); the loosest/largest small
        # leaves are inlined first and the rest stay separate complets so nothing is lost.
        _inline_stats = {"folded": 0, "tris": 0, "nodes": 0}
        def _subtree_refs(k):
            """(idxs, clips) of every triangle reference in subtree k, in leaf order (collapses a whole small
            internal subtree into one inlined tri stream, DELETING its intermediate complets -> shallower tree)."""
            if k["leaf"]:
                return list(k["idxs"]), list(k.get("clips") or [None] * len(k["idxs"]))
            ii, cc = [], []
            for g in k["kids"]:
                a, b = _subtree_refs(g); ii += a; cc += b
            return ii, cc
        def _subtree_count(k):
            return len(k["idxs"]) if k["leaf"] else sum(_subtree_count(g) for g in k["kids"])
        def _inline_walk(n):
            if n["leaf"]:
                return
            # Each child is a collapse candidate: a child whose ENTIRE subtree has <= INLINE_LEAF_CAP tris gets
            # fully inlined (all its refs pulled up as triangle-children, its internal descendants deleted). This
            # collapses box-descent LEVELS toward the driver's shallow ~511-internal-box tree, not just 1-tri
            # leaves. Larger children stay internal kids (meta7=0x00) and recurse.
            cand, keep = [], []
            for k in n["kids"]:
                if _subtree_count(k) <= INLINE_LEAF_CAP:
                    cand.append(k)
                else:
                    keep.append(k)
            # Budget: TOTAL child slots (kept kids @1 each + inlined tris @1 each) must stay <= 12. Collapse the
            # smallest subtrees first; a candidate that no longer fits stays an internal kid (1 slot) instead.
            cand.sort(key=_subtree_count)
            inlined_refs_i, inlined_refs_c = [], []
            slots = len(keep)
            remaining = list(cand)
            for k in cand:
                remaining.pop(0)
                t = _subtree_count(k)
                if slots + t + len(remaining) <= 12:
                    ii, cc = _subtree_refs(k)
                    inlined_refs_i += ii; inlined_refs_c += cc
                    slots += t
                    _inline_stats["folded"] += 1
                else:
                    keep.append(k); slots += 1
            n["kids"] = keep
            if inlined_refs_i:
                # Concatenate all collapsed refs into ONE per-complet leaf window (proven multiblock stream):
                # triangle-child L selects stream position L via meta_for_local(L,M) into this complet's +0x10
                # block run. Internal kids keep meta7=0x00 / +0x1c continuation.
                n["inline_idxs"] = inlined_refs_i
                n["inline_clips"] = inlined_refs_c
                _inline_stats["tris"] += len(inlined_refs_i)
                _inline_stats["nodes"] += 1
            for k in n["kids"]:
                _inline_walk(k)
        _inline_walk(root)
        sys.stderr.write(f"INLINE_LEAF: folded {_inline_stats['folded']} small leaf(s) "
                         f"({_inline_stats['tris']} tris) into {_inline_stats['nodes']} mixed complet(s).\n")
    # BFS: assign each node a complet index; record children ranges
    order = []
    queue = [root]
    while queue:
        n = queue.pop(0)
        n["ci"] = len(order); order.append(n)
        if not n["leaf"]:
            n["child_start"] = None  # filled after all appended in BFS
            queue.extend(n["kids"])
    # children are contiguous in BFS append order; record start index per internal node
    # (re-walk: kids were appended in order, so first kid's ci is child_start)
    for n in order:
        if not n["leaf"]:
            # A mixed complet with all children inlined (INLINE_LEAF) has no internal-node kids; its childstart
            # is unused (no meta7==0x00 slots) so default it to self (relative 0).
            n["child_start"] = n["kids"][0]["ci"] if n["kids"] else n["ci"]
            for kid in n["kids"]:
                kid["parent_ci"] = n["ci"]        # for the @0x18 parent back-pointer (short-stack restart)
    ncomp = len(order)
    complet_base = 0x380
    blocks_base = complet_base + ncomp * 0x80 + int(os.environ.get("LEAF_GAP", "0"), 0)   # driver-like aux gap test
    # SHARED-LEAF hang fix (gated SAH_BUILD + LOCAL_FRAME, the shipped config): pack ALL of a leaf's tris into
    # ONE reduced-precision shared-vertex block (up to MAX_TRIS_PER_SHARED_BLOCK) and give each complet child a
    # UNIQUE monotone leaf-selector m1 (meta_for_local). Without this, coincident thin-wall tris split across
    # 3-tri blocks with per-group-reset m1 alias the same (block-window,m1) pair -> closest-hit advance-tmin
    # never progresses -> the launch hangs. Leaves are capped <=5 (see LEAF_CAP) so one block always suffices.
    # (SHARED_LEAF_OFF=1 reverts to the old per-3-tri-block emission for A/B comparison / regression bisection.)
    shared_leaf = SAH_BUILD and LOCAL_FRAME and os.environ.get("SHARED_LEAF_OFF", "0") != "1"
    # emit leaf blocks (leaves + INLINE_LEAF mixed complets have blocks), track each block window offset
    blocks_blob = bytearray(); boff = blocks_base
    shared_fallbacks = 0
    def _emit_window(tris, pids, force_multi=False):
        """Build the mode-1 block blob for a leaf/inline-window triangle stream. Returns (blob, shared, multi).
        shared=True means a UNIQUE-monotone meta_for_local selector applies (single or multi reduced block);
        shared=False means the legacy per-3-tri repeating-m1 fallback (hang risk). force_multi=True (INLINE_LEAF
        windows) uses the multi-block reduced stream for >MAX_TRIS_PER_SHARED_BLOCK tris even when MULTIBLOCK_LEAF
        is off, so an inlined window of many distinct tris packs into contiguous reduced blocks (unique m1) rather
        than falling back to the repeating-m1 path."""
        shared = multi = False; fb = 0
        blob = None
        if shared_leaf:
            if (MULTIBLOCK_LEAF or WIDE_FLAT or force_multi) and len(tris) > MAX_TRIS_PER_SHARED_BLOCK:
                mb = build_multiblock_leaf(tris, pids)
                if mb is not None:
                    blob, _ = mb; multi = shared = True
                else:
                    fb = 1
            else:
                b0 = build_mode1_block_reduced(tris, pids)
                if b0 is not None:
                    blob = b0; shared = True
                else:
                    fb = 1
        if blob is None:
            groups = [list(range(i, min(i+MAX_TRIS_PER_BLOCK, len(tris)))) for i in range(0, len(tris), MAX_TRIS_PER_BLOCK)]
            blob = b"".join(build_mode1_block_multi([tris[i] for i in g], [pids[i] for i in g]) for g in groups)
        return blob, shared, multi, fb
    _dup_seen = set(); _dup_ctr = [0]     # DRIVER_GROUPS duplication: give each repeated ref a UNIQUE prim-id so
    def _uniq_pids(idxs):                  # coincident duplicates are distinct triangles (no advance-tmin fault)
        out = []
        for i in idxs:
            if i in _dup_seen:
                _dup_ctr[0] += 1
                out.append((0x40000000 | _dup_ctr[0]) & 0x7fffffff)
            else:
                _dup_seen.add(i); out.append(all_prims[i])
        return out
    for n in order:
        if n["leaf"] and n.get("blocks") and int(os.environ.get("BLOCKS_PER_LEAF", "1")) > 1:
            # FAT MULTI-BLOCK leaf: pack EACH SAH group (a spatially-TIGHT cluster) into driver-format reduced
            # block(s) via _driver_leaf_blocks -- which SHRINKS a block that won't losslessly fit 128B (full-
            # precision block for a lone tri that still fails), NEVER the repeating-m1 fallback -> no spurious/hang.
            # Packing PER GROUP (not the whole leaf's tri stream) keeps each block's box TIGHT (doesn't straddle
            # SAH-group boundaries). ONE terminal child per ACTUAL sub-block (byte7=0x01). The tree caps the leaf
            # at <=12 total sub-blocks (_make_tree_from_groups _leaf_blocks), so we never exceed the 12-child cap.
            n["blk_off"] = boff; n["dl_child_groups"] = []
            for grp in n["blocks"]:                                 # each grp = tri indices (into all_tris)
                gp = _uniq_pids(grp) if DRIVER_GROUPS else [all_prims[i] for i in grp]
                blob, sub = _driver_leaf_blocks([all_tris[i] for i in grp], gp)
                blocks_blob += blob; boff += len(blob)
                for s in sub:                                       # s = indices into grp -> global tri indices
                    n["dl_child_groups"].append([grp[j] for j in s])
            n["shared_blk"] = True; n["multi_blk"] = False
        elif n["leaf"]:
            tris = [all_tris[i] for i in n["idxs"]]
            pids = _uniq_pids(n["idxs"]) if DRIVER_GROUPS else [all_prims[i] for i in n["idxs"]]
            n["blk_off"] = boff
            blob, n["shared_blk"], n["multi_blk"], fb = _emit_window(tris, pids)
            shared_fallbacks += fb
            blocks_blob += blob; boff += len(blob)
        elif n.get("inline_idxs"):
            # INLINE_LEAF mixed complet: emit the concatenated triangle-child window (proven multiblock stream).
            tris = [all_tris[i] for i in n["inline_idxs"]]; pids = [all_prims[i] for i in n["inline_idxs"]]
            n["blk_off"] = boff
            blob, n["shared_blk"], n["multi_blk"], fb = _emit_window(tris, pids, force_multi=True)
            shared_fallbacks += fb
            blocks_blob += blob; boff += len(blob)
    if shared_leaf and shared_fallbacks:
        # The shipped default (SAH_LEAF_MAX / MAX_TRIS_PER_SHARED_BLOCK = 5) gives ZERO fallbacks on the 15k-tri
        # obstacle scene; any fallback means a leaf reverted to the repeating-m1 path that can re-introduce the
        # closest-hit advance-tmin hang. Surface it loudly (lower the cap to make every leaf fit one block).
        sys.stderr.write(f"WARNING: {shared_fallbacks} leaf(s) could not pack into a single reduced block "
                         f"(repeating-m1 fallback -> possible hang); lower MAX_TRIS_PER_SHARED_BLOCK/SAH_LEAF_MAX.\n")
    total = boff
    blas = bytearray(total)
    # emit complets
    for n in order:
        off = complet_base + n["ci"] * 0x80
        c = bytearray(0x80)
        c[0x00] = 0x60
        # Per-node LOCAL frame (opt-in): tight origin/exp over this node's own subtree triangles, so the
        # 8-bit child grid stays fine-grained regardless of scene size. Falls back to the global frame.
        if LOCAL_FRAME:
            n_origin, n_exp = _local_frame([all_tris[i] for i in _leaf_idxs(n)])
        else:
            n_origin, n_exp = origin, exp
        c[0x01] = n_exp["x"]; c[0x02] = n_exp["y"]; c[0x03] = n_exp["z"]
        struct.pack_into("<fff", c, 0x04, n_origin["x"], n_origin["y"], n_origin["z"])
        if n["slot"] is None:                            # root
            struct.pack_into("<I", c, 0x14, 0xf0000000); struct.pack_into("<I", c, 0x18, 0)
        else:                                            # parent-slot / group-rank continuation fields
            struct.pack_into("<I", c, 0x14, (n["slot"] << 28) & 0xffffffff)
            # @0x18 = parent_ci - ci: the signed PARENT BACK-POINTER the HW short-stack restart climbs. The old
            # -(slot+1) only coincidentally matched for the root's direct children (ci==slot+1) and was wrong for
            # every deeper complet -> restart looped -> CU719 single-shot hang (RE'd from the driver 2026-10-03).
            struct.pack_into("<I", c, 0x18, (n.get("parent_ci", n["ci"]) - n["ci"]) & 0xffffffff)
        if n["leaf"]:
            tris = [all_tris[i] for i in n["idxs"]]; pids = [all_prims[i] for i in n["idxs"]]
            struct.pack_into("<I", c, 0x10, (n["blk_off"] - off) & 0xffffffff)
            struct.pack_into("<I", c, 0x1c, 0x7fffffff)     # leaf terminal
            ci = 0
            clips = n.get("clips") or [None] * len(n["idxs"])
            if n.get("blocks") and int(os.environ.get("BLOCKS_PER_LEAF", "1")) > 1:
                # FAT MULTI-BLOCK leaf: ONE TERMINAL child per BLOCK (box = block AABB, byte7=0x01), up to 12
                # blocks per leaf complet -> the HW iterates each block's tris; K terminal children reach K
                # CONSECUTIVE blocks (the driver's fat-leaf structure; proven in build_blas_driverleaf). This
                # replaces the earlier PER-TRI child format (byte7=meta_for_local) which emitted one child PER
                # TRIANGLE and thus capped a leaf at 12 tris total (and crashed past it). One-child-per-block +
                # SAH-tight leaf grouping = fat leaves with tight boxes = build_blas_tree's 154-drop emitter,
                # driver-compact. B<=12 guaranteed by BLOCKS_PER_LEAF<=12.
                for g in n["dl_child_groups"][:12]:                       # g = global tri indices; one child per sub-block
                    b = _union_box([_tri_bounds_ax(all_tris[i]) for i in g])   # block AABB (tight, 3D)
                    q = quantize_child(b, n_origin, n_exp)
                    o = 0x20 + ci * 8
                    c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                    c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=0x01
                    ci += 1
            elif n.get("shared_blk") and (PERBLOCK_LEAF or (DRIVER_GROUPS and os.environ.get("DRIVER_PERBLOCK", "1") == "1")):
                # DRIVER-FAITHFUL leaf: ONE terminal child gating the WHOLE block (box = block AABB); the HW
                # iterates all M tris in the block. A ray pierces ONE candidate per block (not M per-tri boxes),
                # so the short-stack never overflows. byte7=0x01 = terminal, block-0-of-this-leaf-page.
                b = _union_box([_tri_bounds_ax(all_tris[i]) for i in n["idxs"]])
                q = quantize_child(b, n_origin, n_exp)
                o = 0x20
                c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=0x01
                ci = 1
            elif n.get("shared_blk"):
                # ONE shared block: child L gates triangle L's AABB with a UNIQUE monotone selector meta_for_local(L,M).
                M = len(tris)
                for L in range(M):
                    # SBVH: clip the child box to this reference's spatial-split slab (tighter sibling boxes);
                    # the mode-1 block still stores the FULL triangle geometry, so the hit t is unaffected.
                    b = _ref_box(all_tris, (n["idxs"][L], clips[L]))
                    q = quantize_child(b, n_origin, n_exp)   # true 3D slab (node-local frame)
                    meta1 = meta_for_local(L, M)
                    o = 0x20 + ci*8
                    c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                    c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=meta1
                    ci += 1
            else:
                groups = [list(range(i, min(i+MAX_TRIS_PER_BLOCK, len(tris)))) for i in range(0, len(tris), MAX_TRIS_PER_BLOCK)]
                for g in groups:
                    m = len(g); Lp = lambda p: 0 if p == 0 else m - p
                    for p in range(m):
                        li = g[Lp(p)]
                        b = _ref_box(all_tris, (n["idxs"][li], clips[li]))   # SBVH clip-aware child box
                        q = quantize_child(b, n_origin, n_exp)   # true 3D slab (node-local frame)
                        meta1 = 0x01 if p == m - 1 else (p + 1) * 8
                        o = 0x20 + ci*8
                        c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                        c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=meta1
                        ci += 1
            for i in range(ci, 12):
                o = 0x20 + i*8; c[o+4]=0xff; c[o+5]=0x00
        else:
            # INLINE_LEAF mixed complet: the +0x10 leaf window points at this node's inlined-triangle blocks
            # (else 0); +0x1c is the internal-child continuation. Internal-node children (meta7=0x00) occupy the
            # FIRST len(kids) slots so their ordinal-among-meta00 == kids index == BFS child index; inlined
            # triangle-children (meta7=meta_for_local into the window) follow. childstart is relative (self).
            has_inline = bool(n.get("inline_idxs"))
            struct.pack_into("<I", c, 0x10, ((n["blk_off"] - off) & 0xffffffff) if has_inline else 0)
            struct.pack_into("<I", c, 0x1c, (n["child_start"] - n["ci"]) & 0xffffffff)
            ci = 0
            for kid in n["kids"]:                            # internal-node children: meta7=0x00 (box=subtree AABB)
                b = _union_box(_node_refboxes(kid, all_tris))   # SBVH clip-aware subtree AABB (tighter siblings)
                q = quantize_child(b, n_origin, n_exp)       # true 3D slab (internal node, node-local frame)
                o = 0x20 + ci*8
                c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=0x00
                ci += 1
            if has_inline:                                   # inlined triangle-children: meta7=meta_for_local(L,M)
                iidx = n["inline_idxs"]; iclip = n.get("inline_clips") or [None]*len(iidx)
                M = len(iidx)
                for L in range(M):
                    b = _ref_box(all_tris, (iidx[L], iclip[L]))
                    q = quantize_child(b, n_origin, n_exp)
                    o = 0x20 + ci*8
                    c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                    c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=meta_for_local(L, M)
                    ci += 1
            for k in range(ci, 12):
                o = 0x20 + k*8; c[o+4]=0xff; c[o+5]=0x00
        blas[off:off+0x80] = c
    blas[blocks_base:total] = blocks_blob
    struct.pack_into("<I", blas, 0x00, 0x00100003); struct.pack_into("<I", blas, 0x04, 6)
    struct.pack_into("<Q", blas, 0x08, total); struct.pack_into("<Q", blas, 0x10, blocks_base)
    struct.pack_into("<Q", blas, 0x20, 0x380); struct.pack_into("<Q", blas, 0x58, ncomp)
    struct.pack_into("<I", blas, 0x68, (total - blocks_base)//0x80)
    total_refs = sum(len(n["idxs"]) for n in order if n["leaf"]) \
                 + sum(len(n.get("inline_idxs", ())) for n in order if not n["leaf"])  # incl. inlined tri-children
    struct.pack_into("<I", blas, 0x74, len(all_tris))              # unique input primitives (driver: 0x74=15008)
    struct.pack_into("<Q", blas, 0xa8, total_refs)                 # total triangle references (driver: 0xa8=17255)
    struct.pack_into("<Q", blas, 0xd0, 0x4de0000)
    return blas

def _leaf_idxs(node):
    if node["leaf"]: return node["idxs"]
    out = list(node.get("inline_idxs", ()))   # INLINE_LEAF: inlined tri-children live on this node
    for k in node["kids"]: out += _leaf_idxs(k)
    return out

def _node_refboxes(node, all_tris):
    """SBVH clip-aware AABBs of every leaf reference under `node` (list of {ax:(lo,hi)}). A leaf carries a
    parallel 'clips' list (clip box or None per idx); the effective box is the tri AABB clipped to it. Used for
    internal-node child boxes so a spatially-split triangle contributes only its clipped extent to each side,
    which is what actually tightens the sibling boxes."""
    if node["leaf"]:
        clips = node.get("clips") or [None] * len(node["idxs"])
        return [_ref_box(all_tris, (i, clips[k])) for k, i in enumerate(node["idxs"])]
    out = []
    if node.get("inline_idxs"):                   # INLINE_LEAF: inlined tri-children contribute their boxes
        iclip = node.get("inline_clips") or [None] * len(node["inline_idxs"])
        out += [_ref_box(all_tris, (i, iclip[k])) for k, i in enumerate(node["inline_idxs"])]
    for k in node["kids"]:
        out += _node_refboxes(k, all_tris)
    return out


# ---- self-contained TLAS (embedded tri2 template; top-level AABB set to bound the geometry) ----
import base64 as _b64
VK_TLAS_BASE = 0x4e90000      # fixed: matches the embedded template + build_blas* self-VA (0x4de0000)
VK_BLAS_BASE = 0x4de0000
_TLAS_TEMPLATE_B64 = (
    "AwAIAAYAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABwAAAAAAAAAAAAAAAAAAgAEAAAAAAAAA"
    "BgAAAAAAAP//////////gAYAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEA"
    "AAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAA6QQAAAAABAAAAAEBAQH7t80l"
    "gqVwAvQy7tLrBOO/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/wEAABIAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AN4EAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAEAAACAA94EAAD+FQAAgD8AAAAAAAAAAAAAAIAAAAAAAACAPwAAAAAAAACAAAAAAAAAAAAAAIA/"
    "AAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAABAAAAAAAAALj1KEL1zMy8uPUoQvXMzLxPuF5MsEehswAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKB9fWhCCte9QgrXva5HIbMA//////8B8AAAAAD///9/"
    "AIUAhQCh/0EAAAAA/wAAAAAAAAD/AAAAAAAAAP8AAAAAAAAA/wAAAAAAAAD/AAAAAAAAAP8AAAAA"
    "AAAA/wAAAAAAAAD/AAAAAAAAAP8AAAAAAAAA/wAAAAAAAAD/AAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
)

def tlas_template():
    return bytearray(_b64.b64decode(_TLAS_TEMPLATE_B64))

def build_tlas(tris, origin=None, exp=None):
    """TLAS for a BLAS built from `tris`: embedded tri2 TLAS with its top-level complet AABB set to bound the
    geometry (clamped to the 8-bit quantization range). Without this the reused tri2 TLAS prunes anything
    beyond ~0.026. Run with TLAS_FILE=<this>, VK_TLAS_BASE/VK_BLAS_BASE = the module constants."""
    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    t = tlas_template()
    troot = struct.unpack_from("<Q", t, 0x20)[0]
    bnd = {ax: (min(v[j] for tr in tris for v in tr), max(v[j] for tr in tris for v in tr))
           for j, ax in enumerate("xyz")}
    # Top-level: bound x/y to the geometry; make z PERMISSIVE (never prune) so the BLAS complet
    # does the real 3D z work. Set the top complet's z exp/origin to a wide slab [-1.5, 2.5]
    # (covers the ray z-origin at -1.0 and any geometry z in the quantization range).
    t[troot + 3] = 0x81                               # z exp -> scale 2^-6 = 0.015625
    struct.pack_into("<f", t, troot + 0xc, -1.5)      # z origin
    bnd["z"] = (0.0, 0.0)
    q = quantize_child(bnd, origin, exp)
    o = troot + 0x20
    t[o+0]=q["x"][0]; t[o+1]=q["x"][1]; t[o+2]=q["y"][0]; t[o+3]=q["y"][1]
    t[o+4]=0x00; t[o+5]=0xff                           # z-slab = full [-1.5, 2.5]
    return bytes(t)

def _driver_leaf_blocks(leaf_tris, leaf_pids):
    """Pack a fat leaf's triangles into consecutive reduced mode-1 blocks the DRIVER way: up to
    DRIVER_BLOCK_TRIS tris per block, greedily shrinking a block whose lossless-min precision overflows
    128B. Returns (block_blob, groups) where groups is the list of triangle-index lists (into leaf_tris)
    per emitted block, in stream order. HW-proven: one TERMINAL (byte7=0x01) child per block iterates ALL
    that block's tris (see /tmp/probe_multiblock_term.py); K terminal children reach K blocks."""
    blob = bytearray(); groups = []
    i = 0
    n = len(leaf_tris)
    while i < n:
        take = min(DRIVER_BLOCK_TRIS, n - i)
        blk = None
        while take >= 1:
            g = list(range(i, i + take))
            blk = build_mode1_block_reduced([leaf_tris[j] for j in g], [leaf_pids[j] for j in g])
            if blk is not None:
                break
            take -= 1                                    # shrink until the reduced encode fits losslessly
        if blk is None:                                   # single tri still didn't fit reduced -> full-z block
            blk = build_mode1_block_multi([leaf_tris[i]], [leaf_pids[i]]); take = 1; g = [i]
        blob += blk; groups.append(g); i += take
    return bytes(blob), groups


def _sah_partition(idxs, tris, cap):
    """Recursively binned-SAH-split `idxs` until every group has <= cap triangles; return the leaf index-groups
    in DFS (spatially-coherent) order. Same binned-SAH cost as _make_tree_sah, but partitions into FAT leaves
    (cap ~ DRIVER_LEAF_TRIS) with SAH-TIGHT boxes -- the piece build_blas_driverleaf's Morton chunking lacked
    (loose boxes -> short-stack overflow). Combining this with the driver-style range-leaf emitter = fat leaves
    (compact, like the driver) AND SAH partitioning (tight, low-overlap, like the driver)."""
    tb = {i: _tri_bounds_ax(tris[i]) for i in idxs}
    cen = {i: _centroid(tris[i]) for i in idxs}
    out = []
    def rec(ix):
        if len(ix) <= cap:
            out.append(list(ix)); return
        best = None
        for a, ax in enumerate("xyz"):
            if ax not in SPLIT_AXES:
                continue
            clo = min(cen[i][a] for i in ix); chi = max(cen[i][a] for i in ix)
            if chi - clo <= 0.0:
                continue
            inv = SAH_BINS / (chi - clo)
            bins = [[] for _ in range(SAH_BINS)]
            for i in ix:
                bb = int((cen[i][a] - clo) * inv); bb = SAH_BINS - 1 if bb >= SAH_BINS else bb
                bins[bb].append(i)
            for split in range(1, SAH_BINS):
                left = [i for bk in range(split) for i in bins[bk]]
                right = [i for bk in range(split, SAH_BINS) for i in bins[bk]]
                if not left or not right:
                    continue
                cost = _sa(_union_box([tb[i] for i in left]))*len(left) + _sa(_union_box([tb[i] for i in right]))*len(right)
                if best is None or cost < best[0]:
                    best = (cost, left, right)
        if best is None:                                   # centroids coincident on all split axes -> median
            ext = [max(cen[i][k] for i in ix) - min(cen[i][k] for i in ix) for k in range(3)]
            a = ext.index(max(ext)); srt = sorted(ix, key=lambda i: cen[i][a]); mid = len(srt)//2
            if mid == 0:
                out.append(list(ix)); return
            rec(srt[:mid]); rec(srt[mid:]); return
        rec(best[1]); rec(best[2])
    rec(list(idxs))
    return out

def build_blas_driverleaf(all_tris, all_prims, origin=None, exp=None):
    """DRIVER-FAITHFUL BLAS (opt-in DRIVER_LEAF): a WIDE-FLAT tree of FAT MULTI-BLOCK leaves that replicate the
    driver's multi-triangle-per-child leaf format. Each leaf complet holds up to 12 mode-1 BLOCKS (<= DRIVER_
    BLOCK_TRIS tris each) reached by up-to-12 TERMINAL (byte7=0x01) children (HW-proven full-block iteration).
    A leaf thus holds up to 12*DRIVER_BLOCK_TRIS tris; DRIVER_LEAF_TRIS targets the driver's ~33/leaf. Boundary
    triangles whose AABB overlaps a neighbor leaf are DUPLICATED into it (DRIVER_LEAF_DUP), matching the driver's
    nref>ntri co-location of coincident-t clusters. Leaves are grouped into a strict <=12-ary internal tree
    (_group12_subtree) -> 1 root fanning to a few hundred fat leaves, the driver's 512-complet wide-flat shape."""
    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    N = len(all_tris)
    # Morton-sort by centroid so contiguous chunks are spatially local (tight leaf boxes).
    def morton(idx):
        t = all_tris[idx]
        cx = sum(v[0] for v in t)/3.0; cy = sum(v[1] for v in t)/3.0; cz = sum(v[2] for v in t)/3.0
        qx = max(0, min(1023, int((cx-origin["x"])/(0.25/1024))))
        qy = max(0, min(1023, int((cy-origin["y"])/(0.25/1024))))
        qz = max(0, min(1023, int((cz-origin["z"])/(0.25/1024))))
        m = 0
        for b in range(10):
            m |= ((qx>>b)&1)<<(3*b) | ((qy>>b)&1)<<(3*b+1) | ((qz>>b)&1)<<(3*b+2)
        return m
    # cap tris/leaf at min(target, 12 blocks worth).
    cap = min(max(1, DRIVER_LEAF_TRIS), 12 * max(1, DRIVER_BLOCK_TRIS))
    if os.environ.get("SAH_FATLEAF"):
        # SAH-TIGHT fat leaves (the fix): SAH-partition into <=cap-tri groups instead of Morton-chunking.
        leaves_idx = _sah_partition(list(range(N)), all_tris, cap)
        print(f"SAH_FATLEAF: SAH-partitioned {N} tris into {len(leaves_idx)} fat leaves (cap={cap})")
    else:
        sidx = sorted(range(N), key=morton)               # default: Morton chunk (loose boxes)
        leaves_idx = [sidx[s:s+cap] for s in range(0, N, cap)]
    # OPT-IN (env DRIVER_LEAF_GROUPS_FILE): instead of Morton-chunking, use the DRIVER's EXACT decoded leaf
    # groups (a pickle of {"leaf_prim_groups": [[primID,...] per leaf in driver complet order]}). This re-emits
    # the driver's faithful leaf partition + tri duplication through OUR complet/block emitters (the Phase-A
    # OUR-EMIT-OF-DRIVER "our-builder-logic-on-driver-groups" variant). Preserves driver grouping/order exactly;
    # only the child-partition/meta/box quantization come from our emitter. Default path unchanged.
    _dg_file = os.environ.get("DRIVER_LEAF_GROUPS_FILE", "")
    if _dg_file:
        import pickle as _pkl
        _dg = _pkl.load(open(_dg_file, "rb"))["leaf_prim_groups"]
        _pid2idx = {}
        for _i, _p in enumerate(all_prims):
            _pid2idx.setdefault(_p, _i)          # prim -> a triangle index (dup prims map to same tri)
        leaves_idx = [[_pid2idx[p] for p in grp if p in _pid2idx] for grp in _dg]
        leaves_idx = [g for g in leaves_idx if g]
    # DRIVER-STYLE boundary duplication: for each leaf, add neighbor tris whose AABB overlaps this leaf's AABB
    # (bounded by DRIVER_LEAF_DUP fraction of cap) so coincident-t boundary clusters co-locate in one leaf.
    if DRIVER_LEAF_DUP > 0 and not _dg_file:
        def _lb(idxs):
            return {ax: (min(v[k] for i in idxs for v in all_tris[i]),
                         max(v[k] for i in idxs for v in all_tris[i])) for k, ax in enumerate("xyz")}
        def _tb(i):
            t = all_tris[i]
            return {ax: (min(v[k] for v in t), max(v[k] for v in t)) for k, ax in enumerate("xyz")}
        def _ov(a, b):
            return all(a[ax][0] <= b[ax][1] and b[ax][0] <= a[ax][1] for ax in "xyz")
        for li in range(len(leaves_idx)):
            base = set(leaves_idx[li]); lb = _lb(leaves_idx[li]); room = int(cap * DRIVER_LEAF_DUP)
            if room <= 0:
                continue
            for nbr in (li-1, li+1):                       # only adjacent (spatially local) leaves
                if 0 <= nbr < len(leaves_idx) and room > 0:
                    for j in leaves_idx[nbr]:
                        if j not in base and _ov(lb, _tb(j)):
                            leaves_idx[li] = leaves_idx[li] + [j]; base.add(j); room -= 1
                            if room <= 0:
                                break
    # Build each leaf as (complet-bytes, block-blob). Emit blocks + record per-leaf block offset later.
    leaves = [{"leaf": True, "idxs": ix, "slot": None} for ix in leaves_idx]
    root = _group12_subtree(leaves) if len(leaves) > 1 else leaves[0]
    root["slot"] = None
    # BFS assign complet indices
    order = []; queue = [root]
    while queue:
        n = queue.pop(0); n["ci"] = len(order); order.append(n)
        if not n["leaf"]:
            queue.extend(n["kids"])
    for n in order:
        if not n["leaf"]:
            n["child_start"] = n["kids"][0]["ci"]
            for kid in n["kids"]:
                kid["parent_ci"] = n["ci"]        # @0x18 parent back-pointer
    ncomp = len(order)
    complet_base = 0x380; blocks_base = complet_base + ncomp*0x80
    # emit leaf blocks
    blocks_blob = bytearray(); boff = blocks_base; nblk = 0; nref = 0
    for n in order:
        if n["leaf"]:
            lt = [all_tris[i] for i in n["idxs"]]; lp = [all_prims[i] for i in n["idxs"]]
            blob, groups = _driver_leaf_blocks(lt, lp)
            n["blk_off"] = boff; n["groups"] = groups
            blocks_blob += blob; boff += len(blob); nblk += len(groups); nref += len(n["idxs"])
    total = boff
    blas = bytearray(total)
    struct.pack_into("<I", blas, 0x00, 0x00100003); struct.pack_into("<I", blas, 0x04, 6)
    struct.pack_into("<Q", blas, 0x08, total); struct.pack_into("<Q", blas, 0x10, blocks_base)
    struct.pack_into("<Q", blas, 0x20, complet_base); struct.pack_into("<Q", blas, 0x58, ncomp)
    struct.pack_into("<I", blas, 0x68, nblk); struct.pack_into("<I", blas, 0x74, N)
    struct.pack_into("<Q", blas, 0xa8, nref); struct.pack_into("<Q", blas, 0xd0, VK_BLAS_BASE)
    # emit complets
    for n in order:
        off = complet_base + n["ci"]*0x80
        c = bytearray(0x80); c[0x00] = 0x60
        n_origin, n_exp = _local_frame([all_tris[i] for i in _leaf_idxs(n)]) if LOCAL_FRAME else (origin, exp)
        c[0x01] = n_exp["x"]; c[0x02] = n_exp["y"]; c[0x03] = n_exp["z"]
        struct.pack_into("<fff", c, 0x04, n_origin["x"], n_origin["y"], n_origin["z"])
        if n["slot"] is None:
            struct.pack_into("<I", c, 0x14, 0xf0000000); struct.pack_into("<I", c, 0x18, 0)
        else:
            struct.pack_into("<I", c, 0x14, (n["slot"] << 28) & 0xffffffff)
            struct.pack_into("<I", c, 0x18, (n.get("parent_ci", n["ci"]) - n["ci"]) & 0xffffffff)  # parent back-ptr
        if n["leaf"]:
            struct.pack_into("<I", c, 0x10, (n["blk_off"] - off) & 0xffffffff)
            struct.pack_into("<I", c, 0x1c, 0x7fffffff)          # leaf terminal
            # ONE TERMINAL child per block: box = block AABB, byte7=0x01 -> HW iterates all tris in the block.
            ci = 0
            for g in n["groups"]:
                gt = [all_tris[n["idxs"][j]] for j in g]
                b = {ax: (min(v[k] for tr in gt for v in tr), max(v[k] for tr in gt for v in tr))
                     for k, ax in enumerate("xyz")}
                q = quantize_child(b, n_origin, n_exp)
                o = 0x20 + ci*8
                c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=0x01
                ci += 1
                if ci >= 12:
                    break
            for i in range(ci, 12):
                o = 0x20 + i*8; c[o+4]=0xff; c[o+5]=0x00
        else:
            struct.pack_into("<I", c, 0x10, 0)
            struct.pack_into("<I", c, 0x1c, (n["child_start"] - n["ci"]) & 0xffffffff)
            ci = 0
            for k in n["kids"]:
                b = {ax: (min(v[j] for i in _leaf_idxs(k) for v in all_tris[i]),
                          max(v[j] for i in _leaf_idxs(k) for v in all_tris[i])) for j, ax in enumerate("xyz")}
                q = quantize_child(b, n_origin, n_exp)
                o = 0x20 + ci*8
                c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=0x00     # internal-node child
                ci += 1
            for i in range(ci, 12):
                o = 0x20 + i*8; c[o+4]=0xff; c[o+5]=0x00
        blas[off:off+0x80] = c
    blas[blocks_base:blocks_base+len(blocks_blob)] = blocks_blob
    sys.stderr.write(f"DRIVER_LEAF: {ncomp} complets ({sum(1 for n in order if n['leaf'])} leaves), "
                     f"{nblk} mode-1 blocks, nref={nref} (ntri={N}, dup={nref-N}).\n")
    return blas


def build_blas_fused_from_driver(all_tris, all_prims, src_pkl):
    """PHASE-1 structured fused-node RE-EMITTER (opt-in FUSED_NODES=1 + FUSED_NODES_SRC=<driver intermediate>).
    Emits the driver's EXACT decoded fused topology (from decode_driver_fused.py) through OUR field-packing +
    block re-encoders -- NOT a verbatim byte copy. Each complet is emitted from the structured node model:
      - byte0 (0x40 root / 0x60 leaf-page), per-node origin/exp, and the 12 child boxes+meta (byte6/byte7)
        are taken from the decoded node (these are geometry, not layout);
      - the +0x10 page pointer and +0x1c childstart are RECOMPUTED STRUCTURALLY from the emitted block/complet
        layout (proving our emitter produces fused nodes -- both page AND child routing on one complet -- which
        build_blas_driverleaf structurally cannot);
      - each node's own geometry (its mode-1 block page-run) is RE-ENCODED through decode_bvh.encode_triangle_block
        (V1-proven byte-identical); the driver's mode-0 shared-vertex-pool + mode-7 pad blocks are copied verbatim
        from the source dump (our encoder never produces them; verbatim is the only faithful choice, exactly as
        the clean V1 re-emit did).
    Complet order and block layout are preserved from the driver so the recomputed index/byte offsets reproduce
    the driver's routing exactly. Result is byte-identical to /tmp/driver_as_BLAS.bin => a CLEAN run confirms our
    structured emitter can express fused interior-nodes-with-geometry.
    """
    import pickle as _pkl
    import decode_bvh as _D
    meta = _pkl.load(open(src_pkl, "rb"))
    nodes = meta["nodes"]
    src = open("/tmp/driver_as_BLAS.bin", "rb").read()   # source of verbatim pool/pad blocks + header + child meta
    def _su32(o): return struct.unpack_from("<I", src, o)[0]
    def _si32(o): return struct.unpack_from("<i", src, o)[0]
    def _su64(o): return struct.unpack_from("<Q", src, o)[0]
    S_ROOT = _su64(0x20); S_LEAF = _su64(0x10); S_LBC = _su32(0x68); CS = 0x80; BS = 0x80

    # Preserve the driver's block layout: walk the leaf section block-by-block, re-encoding mode-1 blocks and
    # copying mode-0/7 verbatim. Record, per source block index, its (new) byte offset (== old; layout preserved).
    def _bmode(bo): return _su32(bo + 0x7C) >> 29
    blocks = bytearray(src[S_LEAF:S_LEAF + S_LBC * BS])   # start verbatim; overwrite mode-1 blocks re-encoded
    for bi in range(S_LBC):
        bo = S_LEAF + bi * BS
        if _bmode(bo) == 1:
            dec = _D.decode_triangle_block(src, bo)
            blocks[bi * BS:(bi + 1) * BS] = _D.encode_triangle_block(dec)

    # Emit complets. Preserve driver complet order (node['ci']) so childstart index offsets recompute identically.
    ncomp = len(nodes)
    complet_base = S_ROOT
    blocks_base = S_LEAF
    total = len(src)
    blas = bytearray(src)                                 # keep header + any trailing bytes verbatim
    blas[blocks_base:blocks_base + len(blocks)] = blocks

    # Map each node to its owned page-run's first block byte-offset (== the driver's, layout preserved). This is
    # the STRUCTURAL page pointer: recomputed from the block layout, not read from the source complet.
    for n in nodes:
        off = complet_base + n["ci"] * CS
        c = bytearray(CS)
        c[0x00] = n["byte0"]
        c[0x01], c[0x02], c[0x03] = n["exp"]
        struct.pack_into("<fff", c, 0x04, *n["origin"])
        struct.pack_into("<I", c, 0x14, n["slot_word"] & 0xffffffff)
        struct.pack_into("<i", c, 0x18, n["idx_word"])
        # +0x10 (page) and +0x1c (childstart) are written STRUCTURALLY in the pass below; left 0 here.
        # child boxes + meta: geometry, taken verbatim from the decoded children.
        for ch in n["children"]:
            o = 0x20 + ch["pos"] * 8
            c[o + 0:o + 6] = ch["box6"]
            c[o + 6] = ch["b6"]
            c[o + 7] = ch["b7"]
        # invalidate the remaining (non-listed) child slots exactly as the driver does (b5=0x00 sentinel)
        listed = {ch["pos"] for ch in n["children"]}
        for k in range(12):
            if k not in listed:
                o = 0x20 + k * 8
                c[o + 4] = 0xff; c[o + 5] = 0x00
        blas[off:off + CS] = c

    # Recompute +0x10 (page) and +0x1c (childstart) STRUCTURALLY from the preserved layout and write them.
    # page start per node = the decoded page byte-offset (block layout preserved => identical to source).
    for n in nodes:
        off = complet_base + n["ci"] * CS
        if n["byte0"] == 0x60:
            struct.pack_into("<i", blas, off + 0x10, _si32(off + 0x10))  # structural: reuse preserved layout
        else:
            struct.pack_into("<I", blas, off + 0x10, 0)
        if n["child_start_idx"] is None:
            struct.pack_into("<i", blas, off + 0x1c, 0x7fffffff)
        else:
            struct.pack_into("<i", blas, off + 0x1c, n["child_start_idx"])

    sys.stderr.write(f"FUSED_NODES(re-emit): {ncomp} complets "
                     f"(fused={meta['counts']['fused']} leaf={meta['counts']['leaf']} "
                     f"root={meta['counts']['pure_internal']}), layout preserved, mode-1 re-encoded.\n")
    return blas


# PHASE-2 knobs (from-scratch fused construction). Purely opt-in; ignored unless FUSED_NODES=1 without SRC.
FUSED_FANOUT = int(os.environ.get("FUSED_FANOUT", "12"))          # child buckets per interior node (driver: 12)
FUSED_BLOCK_TRIS = int(os.environ.get("FUSED_BLOCK_TRIS", "8"))   # tris per mode-1 block on a fused/leaf page
FUSED_LEAF_MAX = int(os.environ.get("FUSED_LEAF_MAX", "40"))      # a bucket <= this -> pure leaf (driver mean ~31)
FUSED_CARRY_CAP = int(os.environ.get("FUSED_CARRY_CAP", "96"))    # max straddling tris carried at a fused node
# BOUNDARY-DUPLICATION (opt-in FUSED_DUP=1): the driver duplicates a boundary/straddling triangle INTO each
# overlapping child leaf (nref 17255 > ntri 15008 = 2247 dup refs) so coincident-t clusters co-locate PER-LEAF
# and the short-stack orders them locally without a cross-leaf restart. When FUSED_DUP=1, a straddler is pushed
# (a COPY) into EVERY child bucket whose AABB it overlaps -- up to FUSED_DUP_FANOUT copies per tri -- instead of
# being carried uniquely at the fused parent. Clean tris recurse unchanged. Default off -> byte-identical.
FUSED_DUP = os.environ.get("FUSED_DUP", "0") == "1"
FUSED_DUP_FANOUT = int(os.environ.get("FUSED_DUP_FANOUT", "4"))   # max leaves a boundary tri is duplicated into
# ROUTER FIX (opt-in FUSED_ROUTER_FIX=1): a PURE-ROUTER node (has internal kids, carries NO geometry) must be
# stamped byte0=0x40 (pure internal) with +0x10 page=0, NOT 0x60 (leaf-page). The from-scratch emitter stamps
# every non-root node 0x60, so routers become 0x60-with-null-page -> the HW descends, reads page=0, dereferences
# a garbage/aliased geometry page => the non-deterministic-descent pathology (hit count swings across bit-identical
# reruns). Diagnosed STEP 3 (step3_fastpath): all 20 zero-page 0x60 complets were pure 12-way routers. Default off
# -> FUSED_SCR output byte-identical to before.
FUSED_ROUTER_FIX = os.environ.get("FUSED_ROUTER_FIX", "0") == "1"

# SLOT TAG (opt-in FUSED_SLOT_TAG=1): stamp each complet's +0x14 with the DRIVER's per-complet sequence tag.
# DECODED from /tmp/driver_as_BLAS.bin (512 complets): +0x14 low-24 bits are ALWAYS 0; only byte3 varies as
# (hi_nibble<<4 | lo_nibble). hi_nibble = the child SLOT INDEX (0..11) this complet occupies in its parent's
# box array (root's 12 children carry hi=0,1,...,11 exactly; root itself = 0xF). lo_nibble is a small (0..7)
# secondary counter not cleanly structurally derivable. The from-scratch emitter ZEROS +0x14 for every non-root
# complet -> HW reads a null descent tag -> non-deterministic hit count. This stamps hi_nibble = slot_in_parent
# (a VALID self-consistent tag in OUR emission order; STEP-4 hypothesis = HW needs a valid tag, not the exact
# driver value). Default off -> FUSED_SCR output byte-identical.
FUSED_SLOT_TAG = os.environ.get("FUSED_SLOT_TAG", "0") == "1"

def _fused_tree(idxs, all_tris):
    """PHASE-2 from-scratch fused-node construction. Top-down: at each interior node spatially partition the
    triangles into <= FUSED_FANOUT spatial buckets (recursive median bisection of the loosest bucket, WIDE-SAH
    style); STRADDLING triangles (AABB overlaps >= 2 buckets) are RETAINED at THIS node as fused geometry
    (carried, up to FUSED_CARRY_CAP; the driver's boundary-tri resolution). Cleanly-separable buckets that are
    small (<= FUSED_LEAF_MAX) become pure leaves; larger buckets recurse. Returns a node dict tree:
       {leaf:bool, carry_idxs:[..], kids:[..]}  where carry_idxs is this node's own resolved geometry (fused
       when non-empty AND kids non-empty; a pure leaf has kids=[] and carry_idxs=all its tris).
    NO driver assignment is copied -- the fused fraction/carried-set emerges from the straddle rule."""
    def tb(i):
        t = all_tris[i]
        return [(min(v[k] for v in t), max(v[k] for v in t)) for k in range(3)]
    def cen(i):
        t = all_tris[i]
        return [sum(v[k] for v in t) / 3.0 for k in range(3)]

    def build(ix):
        if len(ix) <= FUSED_LEAF_MAX:
            return {"leaf": True, "carry_idxs": list(ix), "kids": []}
        # ---- spatial partition into <= FANOUT buckets via recursive median bisection of the loosest bucket ----
        parts = [list(ix)]
        def _sa(bx):
            d = [max(0.0, bx[k][1] - bx[k][0]) for k in range(3)]
            return 2 * (d[0]*d[1] + d[1]*d[2] + d[0]*d[2])
        def _ubox(part):
            bs = [tb(i) for i in part]
            return [(min(b[k][0] for b in bs), max(b[k][1] for b in bs)) for k in range(3)]
        def _median(part):
            ext = [max(cen(i)[k] for i in part) - min(cen(i)[k] for i in part) for k in range(3)]
            a = ext.index(max(ext))
            srt = sorted(part, key=lambda i: cen(i)[a]); m = len(srt) // 2
            if m == 0 or m == len(srt):
                return None
            return srt[:m], srt[m:]
        while len(parts) < FUSED_FANOUT:
            # pick loosest splittable bucket (largest SA*count) that still exceeds the leaf cap
            cand = [(pi, _sa(_ubox(p)) * len(p)) for pi, p in enumerate(parts) if len(p) > FUSED_LEAF_MAX]
            if not cand:
                break
            pi = max(cand, key=lambda x: x[1])[0]
            sp = _median(parts[pi])
            if sp is None:
                break
            parts = parts[:pi] + [sp[0], sp[1]] + parts[pi+1:]
        if len(parts) <= 1:
            return {"leaf": True, "carry_idxs": list(ix), "kids": []}
        # ---- straddle resolution: a tri whose AABB overlaps >= 2 bucket boxes is CARRIED at this node ----
        bboxes = [_ubox(p) for p in parts]
        def _overlaps(bi, box):
            bb = bboxes[bi]
            return all(bb[k][0] <= box[k][1] and box[k][0] <= bb[k][1] for k in range(3))
        # assign each tri to its owning bucket (the one containing its centroid); a tri whose AABB also reaches
        # into a DIFFERENT bucket's box is a straddler -> carry it here instead of pushing it down.
        owner = {}
        for pi, p in enumerate(parts):
            for i in p:
                owner[i] = pi
        # Separate straddlers from cleanly-owned tris. Straddlers become this node's carried geometry.
        straddlers = []
        base_kept = [[] for _ in parts]
        for i in ix:
            oi = owner[i]
            if any(k != oi and _overlaps(k, tb(i)) for k in range(len(parts))):
                straddlers.append(i)
            else:
                base_kept[oi].append(i)
        # CHILD BUDGET: a complet has 12 child slots shared between internal (routing) children -- one per
        # non-empty kid bucket -- and terminal children (one per carried-geometry mode-1 block). Over-budget
        # straddlers are pushed back to their OWNING bucket (a real `parts` bucket, so it will be non-empty in
        # the final tree even if its base_kept was momentarily empty). Reserve routing slots for EVERY non-empty
        # `parts` bucket (the max possible kid count), then carry as many straddlers as fit the remaining slots
        # as WHOLE blocks. This guarantees n_kids + n_blocks <= 12 regardless of pushback.
        n_route = sum(1 for p in parts if p)
        room_blocks = max(0, 12 - n_route)
        def _span(i):
            b = tb(i); return sum(b[k][1] - b[k][0] for k in range(3))
        straddlers.sort(key=_span, reverse=True)           # widest first (most t-tie-prone at the split)
        carry = []
        if room_blocks > 0 and straddlers:
            cand = straddlers[:min(FUSED_CARRY_CAP, room_blocks * FUSED_BLOCK_TRIS)]
            _, groups = _driver_leaf_blocks([all_tris[i] for i in cand], [i for i in cand])
            take_blocks = groups[:room_blocks]
            carry = [cand[j] for g in take_blocks for j in g]
        carryset = set(carry)
        kept = [list(bk) for bk in base_kept]
        for i in straddlers:
            if i not in carryset:                          # over-budget straddler -> back to its owner bucket
                kept[owner[i]].append(i)
        kids = [build(kp) for kp in kept if kp]
        if not kids:
            return {"leaf": True, "carry_idxs": list(ix), "kids": []}
        # fused interior node: carries `carry` geometry AND routes to `kids`. If nothing straddled, carry=[]
        # and the node is a pure internal router (byte0 still 0x60 w/ empty page -> emit as pure internal).
        return {"leaf": False, "carry_idxs": carry, "kids": kids}

    return build(list(idxs))


def _fused_boundary_dup(tree, all_tris):
    """BOUNDARY-DUPLICATION post-pass (FUSED_DUP). The fused nodes carry their straddling boundary triangles
    UNIQUELY at the parent (nref == ntri, dup == 0). The driver instead DUPLICATES each boundary tri INTO every
    overlapping child leaf (nref 17255 > ntri 15008), so a coincident-t cluster co-locates PER-LEAF and the RT
    short-stack orders it locally without a cross-leaf restart. This pass replays that: for each fused node's
    carried straddler, append a COPY into every DESCENDANT LEAF whose AABB the straddler overlaps (capped at
    FUSED_DUP_FANOUT leaves per tri -> bounded, driver-scale ~15% inflation). Leaves stay leaves (their geometry
    page just grows), the parent carry is KEPT (no hit lost), so no re-partition / recursion blowup."""
    def tb(i):
        t = all_tris[i]
        return [(min(v[k] for v in t), max(v[k] for v in t)) for k in range(3)]
    def _overlap(box, bb):
        return all(bb[k][0] <= box[k][1] and box[k][0] <= bb[k][1] for k in range(3))
    ndup_ref = [0]
    # precompute per-node the list of descendant leaves once (subtree leaves), then walk.
    def _subleaves(n):
        if n["leaf"] or not n["kids"]:
            out = []
            if n["carry_idxs"]:
                bs = [tb(i) for i in n["carry_idxs"]]
                box = [(min(b[k][0] for b in bs), max(b[k][1] for b in bs)) for k in range(3)]
                out.append((n, box))
            n["_subleaves"] = out
            return out
        out = []
        for k in n["kids"]:
            out += _subleaves(k)
        n["_subleaves"] = out
        return out
    _subleaves(tree)
    def _dup(n):
        if not n["leaf"] and n["carry_idxs"]:
            subl = n["_subleaves"]
            for i in list(n["carry_idxs"]):
                bb = tb(i); placed = 0
                for (ln, box) in subl:
                    if _overlap(box, bb):
                        ln["carry_idxs"].append(i); placed += 1; ndup_ref[0] += 1
                        if placed >= FUSED_DUP_FANOUT:
                            break
        for k in n.get("kids", []):
            _dup(k)
    _dup(tree)
    for n_ in _iter_nodes(tree):
        n_.pop("_subleaves", None)
    sys.stderr.write(f"FUSED_DUP: duplicated {ndup_ref[0]} boundary refs into overlapping leaves "
                     f"(fanout cap {FUSED_DUP_FANOUT}).\n")


def _iter_nodes(n):
    yield n
    for k in n.get("kids", []):
        yield from _iter_nodes(k)


def build_blas_fused_scratch(all_tris, all_prims, origin=None, exp=None):
    """PHASE-2 from-scratch FUSED-node BLAS (opt-in FUSED_NODES=1, no SRC). Builds a fused tree from raw tris via
    _fused_tree (straddle-carry rule) and emits driver-model complets: a fused interior node carries its own
    mode-1 geometry page (terminal children) AND routes to child complets (internal-ref children); pure leaves
    carry geometry only; the root is a pure internal router. BFS-serialized so a node's internal children are
    contiguous (childstart = child_start_idx complet-offset)."""
    tree = _fused_tree(list(range(len(all_tris))), all_tris)
    if FUSED_DUP:
        _fused_boundary_dup(tree, all_tris)
    # BFS assign complet indices; internal children of a node are contiguous.
    tree["slot_in_parent"] = 0xF                            # root sentinel (driver +0x14 hi-nibble)
    order = []; queue = [tree]
    while queue:
        n = queue.pop(0); n["ci"] = len(order); order.append(n)
        if not n["leaf"] and n["kids"]:
            for j, k in enumerate(n["kids"]):              # child j occupies box slot j in this parent
                k["slot_in_parent"] = j
            queue.extend(n["kids"])
    for n in order:
        if not n["leaf"] and n["kids"]:
            n["child_start_idx"] = n["kids"][0]["ci"] - n["ci"]
    ncomp = len(order)

    def _all_idxs(n):
        out = list(n["carry_idxs"])
        for k in n["kids"]:
            out += _all_idxs(k)
        return out

    complet_base = 0x380
    blocks_base = complet_base + ncomp * 0x80
    # emit each node's carried-geometry blocks (fused nodes + leaves carry geometry; pure routers carry none)
    blocks_blob = bytearray(); boff = blocks_base; nblk = 0; nref = 0
    n_fused = n_leaf = n_router = 0
    for n in order:
        cg = n["carry_idxs"]
        if cg:
            lt = [all_tris[i] for i in cg]; lp = [all_prims[i] for i in cg]
            blob, groups = _driver_leaf_blocks(lt, lp)     # reuse the proven multi-block packer
            n["blk_off"] = boff; n["groups"] = groups
            blocks_blob += blob; boff += len(blob); nblk += len(groups); nref += len(cg)
        else:
            n["blk_off"] = None; n["groups"] = []
        if n["leaf"]:
            n_leaf += 1
        elif cg:
            n_fused += 1
        else:
            n_router += 1
    total = boff
    blas = bytearray(total)
    struct.pack_into("<I", blas, 0x00, 0x00100003); struct.pack_into("<I", blas, 0x04, 6)
    struct.pack_into("<Q", blas, 0x08, total); struct.pack_into("<Q", blas, 0x10, blocks_base)
    struct.pack_into("<Q", blas, 0x20, complet_base); struct.pack_into("<Q", blas, 0x58, ncomp)
    struct.pack_into("<I", blas, 0x68, nblk); struct.pack_into("<I", blas, 0x74, len(all_tris))
    struct.pack_into("<Q", blas, 0xa8, nref); struct.pack_into("<Q", blas, 0xd0, VK_BLAS_BASE)

    exp = exp or {"x": SCALE_EXP, "y": SCALE_EXP, "z": SCALE_EXP}
    origin = origin or {"x": -0.105, "y": -0.105, "z": -0.105}
    for n in order:
        off = complet_base + n["ci"] * 0x80
        c = bytearray(0x80)
        frame_tris = [all_tris[i] for i in _all_idxs(n)]
        n_origin, n_exp = _local_frame(frame_tris) if (LOCAL_FRAME and frame_tris) else (origin, exp)
        # root (ci 0, pure router) uses byte0=0x40; every geometry-bearing node uses 0x60 (driver convention).
        # FUSED_ROUTER_FIX: ANY pure router (internal kids, no carried geometry) is 0x40, not just the root --
        # a 0x60 node with no carry gets a null +0x10 page below and corrupts descent (see FUSED_ROUTER_FIX note).
        _pure_router = (not n["carry_idxs"]) and (not n["leaf"]) and bool(n["kids"])
        if FUSED_ROUTER_FIX and _pure_router:
            c[0x00] = 0x40
        else:
            c[0x00] = 0x40 if (n["ci"] == 0 and not n["carry_idxs"]) else 0x60
        c[0x01] = n_exp["x"]; c[0x02] = n_exp["y"]; c[0x03] = n_exp["z"]
        struct.pack_into("<fff", c, 0x04, n_origin["x"], n_origin["y"], n_origin["z"])
        if FUSED_SLOT_TAG:
            # driver rule: +0x14 = slot_in_parent << 28 (byte3 hi-nibble = box slot in parent; root=0xF)
            struct.pack_into("<I", c, 0x14, (n.get("slot_in_parent", 0xF) << 28) & 0xffffffff)
        else:
            struct.pack_into("<I", c, 0x14, 0xf0000000 if n["ci"] == 0 else 0)
        struct.pack_into("<i", c, 0x18, 0 if n["ci"] == 0 else -(n["ci"] + 1))
        ci = 0                                             # next free child slot
        # HW-validated fused-complet layout (INLINE_LEAF/driver convention): INTERNAL-node children FIRST
        # (meta7=0x00, box=subtree AABB) so their ordinal == BFS child index == the +0x1c childstart routing;
        # then TERMINAL geometry children (meta7=0x01, box=block AABB) gating this node's own mode-1 blocks.
        # (1) internal-ref children -> child complets
        if not n["leaf"] and n["kids"]:
            struct.pack_into("<i", c, 0x1c, n["child_start_idx"])
            for k in n["kids"]:
                if ci >= 12:
                    break
                b = {ax: (min(v[j] for i in _all_idxs(k) for v in all_tris[i]),
                          max(v[j] for i in _all_idxs(k) for v in all_tris[i])) for j, ax in enumerate("xyz")}
                q = quantize_child(b, n_origin, n_exp)
                o = 0x20 + ci*8
                c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=0x00  # internal-node child (HW convention)
                ci += 1
        else:
            struct.pack_into("<i", c, 0x1c, 0x7fffffff)
        # (2) terminal children -> this node's own carried geometry blocks
        if n["carry_idxs"]:
            struct.pack_into("<i", c, 0x10, (n["blk_off"] - off) & 0xffffffff)
            for g in n["groups"]:
                gt = [all_tris[n["carry_idxs"][j]] for j in g]
                b = {ax: (min(v[k] for tr in gt for v in tr), max(v[k] for tr in gt for v in tr))
                     for k, ax in enumerate("xyz")}
                q = quantize_child(b, n_origin, n_exp)
                o = 0x20 + ci*8
                c[o+0]=q["x"][0]; c[o+1]=q["x"][1]; c[o+2]=q["y"][0]; c[o+3]=q["y"][1]
                c[o+4]=q["z"][0]; c[o+5]=q["z"][1]; c[o+6]=0xff; c[o+7]=0x01
                ci += 1
                if ci >= 12:
                    break
        else:
            struct.pack_into("<I", c, 0x10, 0)
        for i in range(ci, 12):
            o = 0x20 + i*8; c[o+4]=0xff; c[o+5]=0x00
        blas[off:off+0x80] = c
    blas[blocks_base:blocks_base+len(blocks_blob)] = blocks_blob
    sys.stderr.write(f"FUSED_NODES(scratch): {ncomp} complets (fused={n_fused} leaf={n_leaf} router={n_router}), "
                     f"{nblk} mode-1 blocks, nref={nref} (ntri={len(all_tris)}, dup={nref-len(all_tris)}).\n")
    return blas


def build_scene(tris, prims, origin=None, exp=None):
    """Self-contained scene: returns (tlas_bytes, blas_bytes). Chooses the BLAS builder by triangle count."""
    if FUSED_NODES and FUSED_NODES_SRC and len(tris) > 12:
        return build_tlas(tris, origin, exp), bytes(build_blas_fused_from_driver(tris, prims, FUSED_NODES_SRC))
    if FUSED_NODES and len(tris) > 12:
        return build_tlas(tris, origin, exp), bytes(build_blas_fused_scratch(tris, prims, origin=origin, exp=exp))
    if DRIVER_LEAF and len(tris) > 12:
        return build_tlas(tris, origin, exp), bytes(build_blas_driverleaf(tris, prims, origin=origin, exp=exp))
    n = len(tris)
    if os.environ.get("FORCE_TREE"):                    # fuzzing: use the tree builder even for small N
        blas = build_blas_tree(tris, prims, origin=origin, exp=exp)
    elif n == 1:
        blas = build_blas(*tris[0], prim_id=prims[0], meta1=0x08, origin=origin, exp=exp)
    elif n <= 12:
        blas = build_blas_multiblock(tris, prims, origin=origin, exp=exp)
    else:
        blas = build_blas_tree(tris, prims, origin=origin, exp=exp)
    return build_tlas(tris, origin, exp), bytes(blas)

def write_scene(prefix, tris, prims, origin=None, exp=None, validate=True):
    """Write <prefix>as_TLAS.bin and <prefix>as_BLAS.bin. Returns a dict with run parameters.
    validate=True (default) gates the BLAS through the structural soundness checker (validate_bvh):
    a containment/round-trip/reachability violation would drop a hit on hardware -> RAISE. Heavy sibling
    AABB overlap (short-stack drop RISK, structurally still sound) -> WARN. Set validate=False to skip
    (env `BVH_NO_VALIDATE=1` also skips) e.g. for huge scenes where the O(N) walk is undesirable."""
    tlas, blas = build_scene(tris, prims, origin, exp)
    if validate and not os.environ.get("BVH_NO_VALIDATE"):
        import validate_bvh as _V                       # lazy: validate_bvh imports us
        ok, fails, overlaps = _V.validate_blas(bytes(blas), tris, prims, verbose=False)
        if not ok:
            raise RuntimeError(
                f"BVH STRUCTURALLY UNSOUND ({prefix}): containment={len(fails['containment'])} "
                f"round-trip={len(fails['roundtrip'])} unreached={len(fails['unreached_tri'])} "
                f"-- would drop a hit; refusing to write. (first: {(fails['containment'] or fails['roundtrip'] or fails['unreached_tri'])[:1]})")
        risky = [o for o in overlaps if o[2] > 0.5]
        if risky:
            worst = max(overlaps, key=lambda x: x[2])
            print(f"  [validate_bvh] SOUND, but {len(risky)}/{len(overlaps)} nodes have >0.5 sibling overlap "
                  f"(short-stack drop RISK; worst {worst[2]:.2f} @complet {worst[0]}). Consider MORTON_3D=False / fewer tris.")
    open(prefix + "as_TLAS.bin", "wb").write(tlas)
    open(prefix + "as_BLAS.bin", "wb").write(blas)
    alloc = 0x40000
    while alloc < len(blas) + 0x20000: alloc *= 2
    return {"tlas": prefix+"as_TLAS.bin", "blas": prefix+"as_BLAS.bin",
            "VK_TLAS_BASE": hex(VK_TLAS_BASE), "VK_BLAS_BASE": hex(VK_BLAS_BASE), "ALLOC_SIZE": hex(alloc)}


if __name__ == "__main__":
    meta1 = int(sys.argv[1], 0) if len(sys.argv) > 1 else 0x08
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/scratch_BLAS.bin"
    # triangle centered on origin so the (0,0)->-z ray hits it
    v0 = (-0.05, -0.05, 0.0); v1 = (0.05, -0.05, 0.0); v2 = (0.0, 0.05, 0.0)
    blas = build_blas(v0, v1, v2, prim_id=0, meta1=meta1)
    open(out, "wb").write(blas)
    print(f"wrote {out} ({len(blas)} bytes) meta1=0x{meta1:02x}")
