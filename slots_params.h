#pragma once
#include <optix.h>
#include <cuda_runtime.h>
struct Params {
    OptixTraversableHandle gas; unsigned long long* out; unsigned target_sm; int lanes; int mode; unsigned long long spin;
    unsigned* ticket; unsigned warps;          // WARPS=<n>: only the first n warps to arrive on the target SM trace (atomic ticket); records are indexed by ticket
    int cam; float3 eye, U, V, W;              // CAM=1: optixTriangle's camera rays from the 2-D launch index instead of one identical ray per lane
    unsigned row0, col0, pre;                  // CAM=1 ROW0/COL0=<n>: the launch covers image rows/columns n.. (shift the first warps into the triangle); PRE=<k>: k untimed warm-up traces per warp before the timed one (warm instruction cache)
    unsigned* lane_out;                        // per lane: launch x | y << 12 | hit << 24 | in_box << 25 (CAM) at [ticket * 32 + lane]
    unsigned thrash_sm; unsigned* thrash_buf; unsigned thrash_words; unsigned long long thrash_cycles;   // THRASH=<smid>: that SM's warps (on the target SM: the warps beyond WARPS) stride through thrash_buf with L1-allocating loads for thrash_cycles
    unsigned long long delay;                  // DELAY=<cycles>: tracing warps wait this long after arrival before the timed trace (so a thrasher is already running)
    unsigned pair;                             // PAIR=1: the target SM's TPC partner (smid ^ 1) traces too, sharing the ticket counter (32 warps on one TPC: 16 per SM is the residency of this 108-register kernel)
    unsigned mixhit;                           // MIXHIT=1: the MIX lanes trace a short HIT instead: origin (-0.5, -0.8, -1), inside the big triangle, below the DEEP near-miss boxes (y >= -0.5). With MIX unset: every lane
    unsigned mixmask;                          // MIXMASK=<hex>: instead of MIX=k, the long (probe) lanes are the set bits; the others short (root miss, or hit with MIXHIT=1). Spreading long lanes over the four quarter-warps tests group-of-8 release
    unsigned mix;                              // MIX=<k>: lanes < k trace the (deep) probe ray, the other active lanes a ray whose origin is shifted to x = 10 (misses at the root). 0: every lane the probe ray
};
