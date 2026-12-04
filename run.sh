#!/bin/bash
# Runs the per-ray-release experiment set on one SM and writes out/<name>.txt, then analyze.py prints the table and verdicts.
# usage: ./run.sh [outdir]      env: SM=<smid> (default 0), BLOCKS=<n> (default 2720: enough 128-thread blocks that SM 0 fills), REP=<n> (3)
set -u
cd "$(dirname "$0")"
OUT=${1:-out}; mkdir -p "$OUT"; SM=${SM:-0}; BLOCKS=${BLOCKS:-2720}; REP=${REP:-3}
[ -x ./optix_slots ] && [ -f slots_device.optixir ] || { echo "build first: make OPTIX=<sdk dir>"; exit 1; }
other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$other" = 0 ] || { echo "WARNING: $other other compute process(es) on the GPU; timings will be contaminated (every warp ends in lock-step). Wait for an idle GPU."; }
run() { name=$1; shift; echo "== $name: $* DEEP=64 SM=$SM ./optix_slots $BLOCKS $REP"; { echo "# $* DEEP=64 SM=$SM ./optix_slots $BLOCKS $REP ($(date +%FT%T))"; env "$@" DEEP=64 SM=$SM ./optix_slots $BLOCKS $REP; } > "$OUT/$name.txt" 2>&1 || { echo "   failed:"; tail -3 "$OUT/$name.txt"; }; }
# A. references: one warp alone (the walk time L), the short hit alone
run A1_lone_long      LANES=32 WARPS=1
run A2_lone_shorthit  LANES=32 WARPS=1 MIXHIT=1
# B. the slot limit: 16 warps x 32 long rays = 512 rays into ~256 slots -> two batches one walk apart
run B_all_long        LANES=32 WARPS=32
# C/D. one long ray per warp, 31 short rays (root misses, then short hits): per-ray release -> one batch; per-warp release -> B's two batches
run C_one_long_31_rootmiss  LANES=32 WARPS=32 MIX=1
run D_one_long_31_shorthit  LANES=32 WARPS=32 MIX=1 MIXHIT=1
# E. per ray, not per group of 8/16 lanes: 4 long rays spread one per quarter-warp vs packed into one quarter; 8 spread vs packed
run E1_4long_spread   LANES=32 WARPS=32 MIXMASK=01010101 MIXHIT=1
run E2_4long_packed   LANES=32 WARPS=32 MIXMASK=0000000f MIXHIT=1
run E3_8long_spread   LANES=32 WARPS=32 MIXMASK=11111111 MIXHIT=1
run E4_8long_packed   LANES=32 WARPS=32 MIXMASK=000000ff MIXHIT=1
# F. slots are counted per active lane, admitted per whole warp: 16 warps x 20 lanes = 320 rays -> 12 warps (240) then 4; x 16 lanes = 256 -> all at once
run F1_lanes20        LANES=20 WARPS=16
run F2_lanes16        LANES=16 WARPS=16
run F3_lanes12        LANES=12 WARPS=16
run F4_lanes32        LANES=32 WARPS=16
python3 analyze.py "$OUT"
