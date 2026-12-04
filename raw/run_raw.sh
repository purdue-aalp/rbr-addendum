#!/bin/bash
# The raw-instruction version: the 14-instruction TTU macro spliced into a cubin (toolchain/splice_vk.py MODE=slot_probe), one
# 1024-thread block = 32 warps on one SM at 48 registers, our own one-triangle + 64 near-miss scene (toolchain/build_min_bvh.py).
# Writes out/<name>.txt, then analyze_raw.py prints batches and verdicts.   usage: ./run_raw.sh [outdir]   env: REP (3)
set -u
cd "$(dirname "$0")"; OUT=${1:-out}; mkdir -p "$OUT"; REP=${REP:-3}
[ -x toolchain/ttu_runner_link ] || make -C toolchain || exit 1
other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$other" = 0 ] || echo "WARNING: $other other compute process(es) on the GPU (an idle desktop app is harmless; a running kernel contaminates the timings)"
run() { name=$1; shift; echo "== $name: $* DEEP=64 GRID=1 REP=$REP python3 toolchain/raw_slots.py"; { echo "# $* DEEP=64 GRID=1 REP=$REP python3 toolchain/raw_slots.py ($(date +%FT%T))"; env "$@" DEEP=64 GRID=1 REP=$REP python3 toolchain/raw_slots.py; } > "$OUT/$name.txt" 2>&1 || { echo "   failed:"; tail -3 "$OUT/$name.txt"; }; }
run A1_lone_long            BLOCK=32 LANES=32                  # one warp alone: the walk time L
run B_all_long              BLOCK=1024 LANES=32                # 32 warps x 32 long rays = 1,024 into ~256 slots: four batches of 8
run C_one_long_31_rootmiss  BLOCK=1024 LANES=32 FASTX=5        # lanes 1-31 start at x = 5, outside the scene: root miss; lane 0 walks
run C2_distinct_rays        BLOCK=1024 LANES=32 FASTX=5 TILT=1 # the same with every ray's direction distinct (no two rays share their bits)
run F1_lanes20              BLOCK=1024 LANES=20                # 32 x 20 = 640 rays: 12 warps (240) per batch
run F2_lanes16              BLOCK=1024 LANES=16                # 32 x 16 = 512: 16 warps (256) then 16
run F3_lanes12              BLOCK=1024 LANES=12                # 32 x 12 = 384: 21 warps (252) then 11
run F4_lanes8               BLOCK=1024 LANES=8                 # 32 x 8 = 256: all at once
run G1_mix1_order           BLOCK=1024 MIX=1 WARPORDER=1       # even warps 32 lanes, odd warps 1: admission order (FIFO, head-of-line blocking)
run G2_mix4_order           BLOCK=1024 MIX=4 WARPORDER=1
python3 analyze_raw.py "$OUT"
