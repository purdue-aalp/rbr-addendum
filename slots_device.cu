// RT-unit slot probe through OptiX, the shape of Ray-by-Ray's Fig. 2 (MICRO 2026): identical rays against a one-triangle
// GAS, clock brackets around one optixTraverse (or optixTrace) per warp, only warps on one SM participate, LANES active
// lanes per warp. Per-warp record (8 x u64): {start, end, smid, launch index << 32 | hit, globaltimer at start, at end, after the
// spin, lanes}. params.spin > 0: every lane spins on the clock until end + spin after the end stamp (the PM-series anchor, as SP_SPIN).
// params.warps: the first n warps to take a ticket on the target SM trace, the rest exit (one-warp lane sweeps). params.cam: the
// SDK optixTriangle camera ray of each lane's 2-D launch index (the paper's program), tmax 1e16, no ray flags, as in the sample.
#include <optix.h>
#include "slots_params.h"
extern "C" { __constant__ Params params; }
static __forceinline__ __device__ unsigned smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
static __forceinline__ __device__ unsigned laneid() { unsigned l; asm volatile("mov.u32 %0, %%laneid;" : "=r"(l)); return l; }
static __forceinline__ __device__ unsigned long long gtime() { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g) :: "memory"); return g; }
static __forceinline__ __device__ unsigned long long clk() { unsigned long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
static __forceinline__ __device__ float3 nrm(float3 v) { float r = rsqrtf(v.x * v.x + v.y * v.y + v.z * v.z); return make_float3(v.x * r, v.y * r, v.z * r); }
extern "C" __global__ void __raygen__slots() {
    const uint3 idx = optixGetLaunchIndex(), dim = optixGetLaunchDimensions();
    const unsigned lane = laneid();
    const unsigned sm = smid();
    const bool thrasher_sm = params.thrash_buf && sm == params.thrash_sm;
    if (params.target_sm != 0xffffffffu && sm != params.target_sm && !thrasher_sm && !(params.pair && sm == (params.target_sm ^ 1u))) return;
    unsigned warp = 0; bool thrash = thrasher_sm && sm != params.target_sm;
    if (!thrash && params.ticket) { unsigned t = 0; if (lane == 0) t = atomicAdd(params.ticket, 1u); warp = __shfl_sync(__activemask(), t, 0); if (warp >= params.warps) { if (thrasher_sm) thrash = true; else return; } }
    else if (!thrash) warp = (idx.y * dim.x + idx.x) >> 5;
    if (thrash) {   // L1 thrasher: every thread walks the buffer at a 128-B stride, the warp's 32 lines move by 64 KB per step, with L1-allocating loads, until thrash_cycles have passed
        const unsigned long long s = clk(); unsigned acc = 0; unsigned i = (idx.y * dim.x + idx.x) * 32u;
        unsigned n = 0;
        while (clk() - s < params.thrash_cycles) { acc += __ldca(params.thrash_buf + (i % params.thrash_words)); i += 16384u; n++; }
        if (acc == 0xdeadbeefu) params.thrash_buf[0] = acc;   // keep the loads
        if (lane == 0) atomicAdd(params.ticket + 1, n);        // thrash iterations (per warp, lane 0's count): the host prints it
        return;
    }
    if (params.delay) { const unsigned long long s = clk(); while (clk() - s < params.delay) {} }
    float3 o = make_float3(0.f, 0.f, -1.f), d = make_float3(0.f, 0.f, 1.f); float tmax = 100.f; unsigned flags = OPTIX_RAY_FLAG_DISABLE_ANYHIT; unsigned in_box = 0;
    if (params.cam) {   // optixTriangle::computeRay
        const float dx = 2.f * (float)(idx.x + params.col0) / (float)dim.x - 1.f, dy = 2.f * (float)(idx.y + params.row0) / (float)dim.y - 1.f;
        o = params.eye; d = nrm(make_float3(dx * params.U.x + dy * params.V.x + params.W.x, dx * params.U.y + dy * params.V.y + params.W.y, dx * params.U.z + dy * params.V.z + params.W.z));
        tmax = 1e16f; flags = OPTIX_RAY_FLAG_NONE;
        const float t = -o.z / d.z, px = o.x + t * d.x, py = o.y + t * d.y;   // where the ray crosses the triangle's plane z = 0
        in_box = (d.z < 0.f && fabsf(px) <= 0.5f && fabsf(py) <= 0.5f) ? 1u : 0u;
    }
    if ((params.mix || params.mixhit || params.mixmask) && !(params.mixmask ? (params.mixmask >> lane) & 1u : lane < params.mix)) { if (params.mixhit) { o.x = -0.5f; o.y = -0.8f; } else o.x += 10.f; }   // MIX=k: lanes k.. miss at the root (the AS spans x in [-1, 1]); MIXHIT=1: they hit the big triangle under the DEEP boxes instead
    unsigned p0 = 0u;
    for (unsigned k = 0; k < params.pre; k++) if (lane < (unsigned)params.lanes) { if (params.mode == 0) optixTraverse(params.gas, o, d, 0.f, tmax, 0.f, OptixVisibilityMask(0xff), flags, 0, 1, 0, p0); else optixTrace(params.gas, o, d, 0.f, tmax, 0.f, OptixVisibilityMask(0xff), flags, 0, 1, 0, p0); }
    const unsigned long long t0 = clk(), g0 = gtime();
    if (lane < (unsigned)params.lanes) {
        if (params.mode == 0) optixTraverse(params.gas, o, d, 0.f, tmax, 0.f, OptixVisibilityMask(0xff), flags, 0, 1, 0, p0);
        else                  optixTrace(params.gas, o, d, 0.f, tmax, 0.f, OptixVisibilityMask(0xff), flags, 0, 1, 0, p0);
        if (params.mode == 0) p0 = optixHitObjectIsHit() ? 1u : 0u;
    }
    const unsigned long long t1 = clk(), g1 = gtime();
    if (params.spin) while (clk() < t1 + params.spin) {}
    const unsigned long long g2 = gtime();
    if (params.lane_out) params.lane_out[32ull * warp + lane] = (idx.x & 0xfffu) | ((idx.y & 0xfffu) << 12) | (p0 << 24) | (in_box << 25);
    if (lane == 0) { unsigned long long* w = params.out + 8ull * warp; w[0] = t0; w[1] = t1; w[2] = sm; w[3] = ((unsigned long long)(idx.y * dim.x + idx.x) << 32) | p0; w[4] = g0; w[5] = g1; w[6] = g2; w[7] = (unsigned)params.lanes; }
}
extern "C" __global__ void __closesthit__ch() { optixSetPayload_0(1u); }
extern "C" __global__ void __miss__ms() {}
