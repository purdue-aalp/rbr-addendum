// Host for the OptiX slot probe. usage: optix_slots [nblocks=680] [rep=5]
// env: LANES=<1..32> (active lanes per warp, default 32), SM=<id|all> (default 0), MODE=traverse|trace, OPTIX_MAXREG=<n>,
//      DEEP=<n> (n near-miss triangles before the hit, as raw_slots.py DEEP), SPIN=<cycles> (spin after the end stamp), OUT=<file> (raw records of the last rep), SLEEP_MS=<ms> (idle before the launches), SYNC_DIR=<dir> (ready/go handshake with pm_watch PMW_SYNC_DIR)
//      WARPS=<n> (only the first n warps to arrive on the target SM trace: WARPS=1 LANES=k is the one-warp lane sweep of the paper's Fig. 4)
//      CAM=1 (the paper's program: the SDK optixTriangle scene, camera and 2-D DIM=<w>x<h> launch, default 1024x768, so each lane traces its pixel's ray; prints per warp how many lanes hit and how many rays cross the triangle's box)
//      ROW0/COL0=<n> (with CAM=1: shift the image so the target SM's tiles land inside the triangle), PRE=<k> (k untimed warm-up traces per warp before the timed one)
//      THRASH=<smid> (that SM's warps, or on the target SM the warps beyond WARPS, stride through a THRASH_MB=<n> (8) MB buffer with L1-allocating loads for THRASH_CYCLES=<c> (300k) cycles), DELAY=<cycles> (tracing warps wait before the timed trace)
//      MIX=<k> (lanes 0..k-1 of every warp trace the probe ray, the other active lanes a root-miss ray: one long ray per warp with MIX=1 DEEP=64; prints the lanes that hit per warp)
//      MIXMASK=<hex> (the long lanes as a bit set instead of MIX=k: 01010101 puts one long ray in each quarter-warp, 0000000f four in one)
//      MIXHIT=1 (the MIX lanes trace a short hit instead of a root miss: origin (-0.5,-0.8,-1), under the DEEP boxes; with MIX unset every lane does)
//      PAIR=1 (the target SM's TPC partner traces too, one ticket counter for both: WARPS=32 PAIR=1 is 16 + 16 warps on one TPC, the residency limit of this 108-register kernel)
//      DEBUG=1 (module from slots_device_g.optixir, nvcc -G, at OPTIX_COMPILE_OPTIMIZATION_LEVEL_0 / DEBUG_LEVEL_FULL: the SDK sample's Debug-build setting)
// Prints, for the target SM, every participating warp's start/end (cycles from the earliest start) sorted by end, and the
// per-warp latencies. A slot limit shows as a group of warps whose start is immediate but whose end is one traversal late.
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include "slots_params.h"
#define CUDA_CHECK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OPTIX_CHECK(c) do { OptixResult r_ = (c); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "OptiX %s:%d %s\n%s\n", __FILE__, __LINE__, optixGetErrorName(r_), g_log); exit(3); } } while (0)
static char g_log[8192]; static size_t g_log_size = sizeof(g_log);
struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
int main(int argc, char** argv) {
    const int nblk = argc > 1 ? atoi(argv[1]) : 680, rep = argc > 2 ? atoi(argv[2]) : 5;
    const int lanes = getenv("LANES") ? atoi(getenv("LANES")) : 32;
    const unsigned target = getenv("SM") ? (std::string(getenv("SM")) == "all" ? 0xffffffffu : (unsigned)atoi(getenv("SM"))) : 0u;
    const int mode = getenv("MODE") && std::string(getenv("MODE")) == "trace" ? 1 : 0;
    CUDA_CHECK(cudaFree(0)); CUcontext cuctx; cuCtxGetCurrent(&cuctx);
    OPTIX_CHECK(optixInit()); OptixDeviceContext ctx; OPTIX_CHECK(optixDeviceContextCreate(cuctx, nullptr, &ctx));
    cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
    const int cam = getenv("CAM") ? atoi(getenv("CAM")) : 0, dbg = getenv("DEBUG") ? atoi(getenv("DEBUG")) : 0;
    unsigned DW = 1024, DH = 768; if (const char* dm = getenv("DIM")) sscanf(dm, "%ux%u", &DW, &DH);
    const unsigned warps_max = getenv("WARPS") ? (unsigned)atoi(getenv("WARPS")) : 0xffffffffu;
    std::vector<float> tri = cam ? std::vector<float>{ -0.5f, -0.5f, 0.f, 0.5f, -0.5f, 0.f, 0.f, 0.5f, 0.f }   // the SDK sample's triangle
                                 : std::vector<float>{ -1.f, -1.f, 0.f, 1.f, -1.f, 0.f, 0.f, 1.f, 0.f };
    const int deep = getenv("DEEP") ? atoi(getenv("DEEP")) : 0;   // near-miss triangles: box contains the ray x = y = 0, triangle misses it
    for (int k = 0; k < deep; k++) { float z = deep > 1 ? -0.9f + 0.7f * k / (deep - 1) : -0.9f; float t[9] = { -1.f, 1.f, z, 1.f, 1.f, z, 1.f, -0.5f, z + 0.0005f }; tri.insert(tri.end(), t, t + 9); }
    float* d_tri; CUDA_CHECK(cudaMalloc(&d_tri, tri.size() * 4)); CUDA_CHECK(cudaMemcpy(d_tri, tri.data(), tri.size() * 4, cudaMemcpyHostToDevice));
    OptixBuildInput bi = {}; bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; CUdeviceptr vb = (CUdeviceptr)d_tri;
    bi.triangleArray.vertexBuffers = &vb; bi.triangleArray.numVertices = (unsigned)(tri.size() / 3); bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi.triangleArray.vertexStrideInBytes = 12;
    unsigned flg = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; bi.triangleArray.flags = &flg; bi.triangleArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao = {}; ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sz; OPTIX_CHECK(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &sz));
    CUdeviceptr tmp, outb; CUDA_CHECK(cudaMalloc((void**)&tmp, sz.tempSizeInBytes)); CUDA_CHECK(cudaMalloc((void**)&outb, sz.outputSizeInBytes));
    OptixTraversableHandle gas; OPTIX_CHECK(optixAccelBuild(ctx, st, &ao, &bi, 1, tmp, sz.tempSizeInBytes, outb, sz.outputSizeInBytes, &gas, nullptr, 0)); CUDA_CHECK(cudaStreamSynchronize(st));
    OptixPipelineCompileOptions pco = {}; pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS; pco.numPayloadValues = 1; pco.numAttributeValues = 2;
    pco.pipelineLaunchParamsVariableName = "params"; pco.usesPrimitiveTypeFlags = (unsigned)OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    OptixModuleCompileOptions mco = {}; mco.optLevel = dbg ? OPTIX_COMPILE_OPTIMIZATION_LEVEL_0 : OPTIX_COMPILE_OPTIMIZATION_LEVEL_3; mco.debugLevel = dbg ? OPTIX_COMPILE_DEBUG_LEVEL_FULL : OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    if (const char* mr = getenv("OPTIX_MAXREG")) mco.maxRegisterCount = atoi(mr);
    std::ifstream f(dbg ? "slots_device_g.optixir" : "slots_device.optixir", std::ios::binary | std::ios::ate); if (!f) { fprintf(stderr, "no optixir (run make)\n"); return 4; } size_t n = (size_t)f.tellg(); f.seekg(0); std::vector<char> ir(n); f.read(ir.data(), n);
    OptixModule mod; OPTIX_CHECK(optixModuleCreate(ctx, &mco, &pco, ir.data(), ir.size(), g_log, &g_log_size, &mod));
    OptixProgramGroupOptions pgo = {}; OptixProgramGroupDesc dd[3] = {};
    dd[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; dd[0].raygen.module = mod; dd[0].raygen.entryFunctionName = "__raygen__slots";
    dd[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; dd[1].miss.module = mod; dd[1].miss.entryFunctionName = "__miss__ms";
    dd[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; dd[2].hitgroup.moduleCH = mod; dd[2].hitgroup.entryFunctionNameCH = "__closesthit__ch";
    OptixProgramGroup pg[3]; OPTIX_CHECK(optixProgramGroupCreate(ctx, dd, 3, &pgo, g_log, &g_log_size, pg));
    OptixPipelineLinkOptions plo = {}; plo.maxTraceDepth = 1; OptixPipeline pipe; OPTIX_CHECK(optixPipelineCreate(ctx, &pco, &plo, pg, 3, g_log, &g_log_size, &pipe));
    { OptixStackSizes ss = {}; for (auto g : pg) OPTIX_CHECK(optixUtilAccumulateStackSizes(g, &ss, pipe)); unsigned a, b, c; OPTIX_CHECK(optixUtilComputeStackSizes(&ss, 1, 0, 0, &a, &b, &c)); OPTIX_CHECK(optixPipelineSetStackSize(pipe, a, b, c, 1)); }
    Record rec[3]; for (int i = 0; i < 3; i++) OPTIX_CHECK(optixSbtRecordPackHeader(pg[i], &rec[i]));
    CUdeviceptr d_rec; CUDA_CHECK(cudaMalloc((void**)&d_rec, sizeof rec)); CUDA_CHECK(cudaMemcpy((void*)d_rec, rec, sizeof rec, cudaMemcpyHostToDevice));
    OptixShaderBindingTable sbt = {}; sbt.raygenRecord = d_rec; sbt.missRecordBase = d_rec + sizeof(Record); sbt.missRecordStrideInBytes = sizeof(Record); sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = d_rec + 2 * sizeof(Record); sbt.hitgroupRecordStrideInBytes = sizeof(Record); sbt.hitgroupRecordCount = 1;
    const unsigned nthreads = cam ? DW * DH : (unsigned)nblk * 128u, nwarps = (nthreads + 31u) / 32u + 1u;
    Params p = {}; p.gas = gas; p.target_sm = target; p.lanes = lanes; p.mode = mode; p.spin = getenv("SPIN") ? strtoull(getenv("SPIN"), 0, 10) : 0; CUDA_CHECK(cudaMalloc(&p.out, (size_t)nwarps * 64));
    p.warps = warps_max; CUDA_CHECK(cudaMalloc(&p.ticket, 8)); CUDA_CHECK(cudaMalloc(&p.lane_out, (size_t)nwarps * 128));
    p.cam = cam; p.row0 = getenv("ROW0") ? (unsigned)atoi(getenv("ROW0")) : 0u; p.col0 = getenv("COL0") ? (unsigned)atoi(getenv("COL0")) : 0u; p.pre = getenv("PRE") ? (unsigned)atoi(getenv("PRE")) : 0u;   // sutil::Camera eye (0,0,2) lookat (0,0,0) up (0,1,3) fovY 45 aspect W/H: UVWFrame
    if (cam) {
        const float ex = 0.f, ey = 0.f, ez = 2.f, ux = 0.f, uy = 1.f, uz = 3.f; float Wx = -ex, Wy = -ey, Wz = -ez; const float wlen = sqrtf(Wx * Wx + Wy * Wy + Wz * Wz);
        float Ux = Wy * uz - Wz * uy, Uy = Wz * ux - Wx * uz, Uz = Wx * uy - Wy * ux; float l = sqrtf(Ux * Ux + Uy * Uy + Uz * Uz); Ux /= l; Uy /= l; Uz /= l;
        float Vx = Uy * Wz - Uz * Wy, Vy = Uz * Wx - Ux * Wz, Vz = Ux * Wy - Uy * Wx; l = sqrtf(Vx * Vx + Vy * Vy + Vz * Vz); Vx /= l; Vy /= l; Vz /= l;
        const float vlen = wlen * tanf(0.5f * 45.f * 3.14159265f / 180.f), ulen = vlen * (float)DW / (float)DH;
        p.eye = make_float3(ex, ey, ez); p.U = make_float3(Ux * ulen, Uy * ulen, Uz * ulen); p.V = make_float3(Vx * vlen, Vy * vlen, Vz * vlen); p.W = make_float3(Wx, Wy, Wz);
    }
    std::vector<unsigned> hl((size_t)nwarps * 32);
    p.thrash_sm = getenv("THRASH") ? (unsigned)atoi(getenv("THRASH")) : 0xffffffffu;   // THRASH=<smid> THRASH_MB=<n> THRASH_CYCLES=<c> DELAY=<cycles>
    if (getenv("THRASH")) { const unsigned mb = getenv("THRASH_MB") ? atoi(getenv("THRASH_MB")) : 8; p.thrash_words = mb << 18; CUDA_CHECK(cudaMalloc(&p.thrash_buf, (size_t)p.thrash_words * 4)); CUDA_CHECK(cudaMemset(p.thrash_buf, 1, (size_t)p.thrash_words * 4)); }
    p.thrash_cycles = getenv("THRASH_CYCLES") ? strtoull(getenv("THRASH_CYCLES"), 0, 10) : 300000ull; p.delay = getenv("DELAY") ? strtoull(getenv("DELAY"), 0, 10) : 0ull; p.mix = getenv("MIX") ? (unsigned)atoi(getenv("MIX")) : 0u; p.pair = getenv("PAIR") ? (unsigned)atoi(getenv("PAIR")) : 0u; p.mixhit = getenv("MIXHIT") ? (unsigned)atoi(getenv("MIXHIT")) : 0u; p.mixmask = getenv("MIXMASK") ? (unsigned)strtoul(getenv("MIXMASK"), 0, 16) : 0u;
    CUdeviceptr d_p; CUDA_CHECK(cudaMalloc((void**)&d_p, sizeof p)); CUDA_CHECK(cudaMemcpy((void*)d_p, &p, sizeof p, cudaMemcpyHostToDevice));
    std::vector<unsigned long long> h((size_t)nwarps * 8);
    if (const char* sd = getenv("SYNC_DIR")) {   // handshake with pm_watch PMW_SYNC_DIR: <dir>/ready after setup, wait for <dir>/go
        CUDA_CHECK(cudaDeviceSynchronize()); std::string r = std::string(sd) + "/ready", g = std::string(sd) + "/go"; FILE* fr = fopen(r.c_str(), "w"); if (fr) fclose(fr);
        while (access(g.c_str(), F_OK)) usleep(200); usleep(2000); }
    if (getenv("SLEEP_MS")) { CUDA_CHECK(cudaDeviceSynchronize()); fprintf(stderr, "setup done\n"); usleep(1000 * atoi(getenv("SLEEP_MS"))); }   // a quiet gap before the launches, for a device-wide sampler's window (pm_watch PMW_DELAY_MS)
    for (int r = 0; r < rep; r++) {
        CUDA_CHECK(cudaMemset(p.out, 0, (size_t)nwarps * 64)); CUDA_CHECK(cudaMemset(p.ticket, 0, 8)); CUDA_CHECK(cudaMemset(p.lane_out, 0, (size_t)nwarps * 128));
        if (cam) OPTIX_CHECK(optixLaunch(pipe, st, d_p, sizeof p, &sbt, DW, DH, 1)); else OPTIX_CHECK(optixLaunch(pipe, st, d_p, sizeof p, &sbt, nthreads, 1, 1));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(h.data(), p.out, (size_t)nwarps * 64, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(hl.data(), p.lane_out, (size_t)nwarps * 128, cudaMemcpyDeviceToHost));
        if (r == rep - 1 && getenv("OUT")) { FILE* fo = fopen(getenv("OUT"), "wb"); fwrite(h.data(), 8, h.size(), fo); fclose(fo); }
        if (getenv("THRASH")) { unsigned tk[2]; CUDA_CHECK(cudaMemcpy(tk, p.ticket, 8, cudaMemcpyDeviceToHost)); printf("rep %d: thrash iterations (sum of lane-0 counts over thrashing warps) %u = %.1f MB of 128-B lines streamed\n", r, tk[1], tk[1] * 32.0 * 128.0 / 1048576.0); }
        struct W { unsigned long long s, e; unsigned sm, idx, hit, nhit, nbox; }; std::vector<W> w;
        for (unsigned k = 0; k < nwarps; k++) if (h[8 * k + 1]) {
            unsigned nh = 0, nb = 0; for (unsigned l = 0; l < 32; l++) { nh += (hl[32 * k + l] >> 24) & 1u; nb += (hl[32 * k + l] >> 25) & 1u; }
            w.push_back({ h[8 * k], h[8 * k + 1], (unsigned)h[8 * k + 2], (unsigned)(h[8 * k + 3] >> 32), (unsigned)(h[8 * k + 3] & 0xffffffffu), nh, nb }); }
        if (w.empty()) { printf("rep %d: no warps recorded\n", r); continue; }
        // per SM
        std::vector<unsigned> sms; for (auto& x : w) sms.push_back(x.sm); std::sort(sms.begin(), sms.end()); sms.erase(std::unique(sms.begin(), sms.end()), sms.end());
        for (unsigned sm : sms) {
            std::vector<W> v; for (auto& x : w) if (x.sm == sm) v.push_back(x);
            unsigned long long s0 = ~0ull; for (auto& x : v) s0 = std::min(s0, x.s);
            std::sort(v.begin(), v.end(), [](const W& a, const W& b) { return a.e < b.e; });
            unsigned hits = 0; for (auto& x : v) hits += x.hit;
            printf("rep %d sm %u: %zu warps (%u hit) lanes=%d%s mode=%s%s%s | (start,end,latency%s) sorted by end:", r, sm, v.size(), hits, lanes, p.mixmask ? (" mixmask=" + std::to_string(p.mixmask) + (p.mixhit ? "hit" : "")).c_str() : p.mix ? (" mix=" + std::to_string(p.mix) + (p.mixhit ? "hit" : "")).c_str() : p.mixhit ? " allshorthit" : "", mode ? "trace" : "traverse", cam ? " cam" : "", dbg ? " debug" : "", cam ? ",lanes hit,rays in box" : (p.mix || p.mixhit || p.mixmask) ? ",lanes hit" : "");
            for (auto& x : v) { if (cam) printf(" (%llu,%llu,%llu,%u,%u,px%u:%u)", x.s - s0, x.e - s0, x.e - x.s, x.nhit, x.nbox, x.idx % DW + p.col0, x.idx / DW + p.row0); else if (p.mix || p.mixhit || p.mixmask) printf(" (%llu,%llu,%llu,%u)", x.s - s0, x.e - s0, x.e - x.s, x.nhit); else printf(" (%llu,%llu,%llu)", x.s - s0, x.e - s0, x.e - x.s); }
            printf("\n");
            if (sms.size() > 8) break;
        }
    }
    if (const char* sd = getenv("SYNC_DIR")) { std::string dn = std::string(sd) + "/done"; FILE* fd = fopen(dn.c_str(), "w"); if (fd) fclose(fd); }
    return 0;
}
