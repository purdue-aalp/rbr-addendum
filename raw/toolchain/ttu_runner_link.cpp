// cuLink the spliced traversal kernel (applies the 9 relocs), load the BVH, set coreParams, run.
#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <array>
#include <utility>
#define CK(x) do{ CUresult r=(x); if(r){const char*s;cuGetErrorString(r,&s);printf("CU %d %s @%d (%s)\n",r,s,__LINE__,#x);return 1;}}while(0)
static bool rd(const char*fn,std::vector<unsigned char>&buf){
    FILE*f=fopen(fn,"rb");if(!f){printf("no %s\n",fn);return false;}
    if(fseek(f,0,SEEK_END)){fclose(f);printf("cannot seek %s\n",fn);return false;}
    long size=ftell(f);
    if(size<0||fseek(f,0,SEEK_SET)){fclose(f);printf("cannot size %s\n",fn);return false;}
    buf.resize((size_t)size);
    size_t n=fread(buf.data(),1,buf.size(),f);fclose(f);
    if(n!=buf.size()){printf("short read %s: %zu/%zu\n",fn,n,buf.size());return false;}
    return true;
}
// allocate device memory at a requested LOW virtual address (VMM API) so the TTU node-pointer's
// tag bits don't collide with high VA bits (the Vulkan AS lived at ~0x44f0000).
static CUdeviceptr alloc_at(size_t sz, unsigned long long want){
    CUmemAllocationProp prop; memset(&prop,0,sizeof prop);
    prop.type=CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE; prop.location.id=0;
    size_t gran=0; if(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM)) return 0;
    size_t rs=((sz+gran-1)/gran)*gran;
    CUmemGenericAllocationHandle h; if(cuMemCreate(&h,rs,&prop,0)) return 0;
    CUdeviceptr ptr=0; if(cuMemAddressReserve(&ptr,rs,gran,(CUdeviceptr)want,0)) return 0;
    if(cuMemMap(ptr,rs,0,h,0)) return 0;
    CUmemAccessDesc ad; memset(&ad,0,sizeof ad); ad.location=prop.location; ad.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if(cuMemSetAccess(ptr,rs,&ad,1)) return 0;
    return ptr;
}
int main(int argc,char**argv){
    unsigned tag = argc>1?(unsigned)strtoul(argv[1],0,0):0xc;  // OptiX root-node tag (was 0x3)
    const char* tlas_file=getenv("TLAS_FILE")?getenv("TLAS_FILE"):"as_TLAS.bin";
    const char* blas_file=getenv("BLAS_FILE")?getenv("BLAS_FILE"):"as_BLAS.bin";
    std::vector<unsigned char> tbuf,bbuf;
    if(!rd(tlas_file,tbuf)||!rd(blas_file,bbuf)) return 1;
    long tn=(long)tbuf.size(),bn=(long)bbuf.size();
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev,0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx,dev)); CK(cuCtxSetCurrent(ctx));   // primary context: builds against CUDA 12.x and 13.x (cuCtxCreate changed signature in 13)
    if(const char* ss=getenv("STACK_SIZE")){
        size_t stack_sz=strtoull(ss,0,0);
        CK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE,stack_sz));
        size_t got=0; CK(cuCtxGetLimit(&got,CU_LIMIT_STACK_SIZE));
        printf("STACK_SIZE: requested=0x%zx got=0x%zx\n",stack_sz,got);
    }
    CUdeviceptr tlas,blas,out,dump,sbt;
    size_t alloc_sz = getenv("ALLOC_SIZE") ? strtoull(getenv("ALLOC_SIZE"),0,0) : 0x40000;
    if((size_t)tn>alloc_sz||(size_t)bn>alloc_sz){
        printf("ALLOC_SIZE=0x%zx too small for TLAS=0x%lx BLAS=0x%lx\n",alloc_sz,tn,bn);
        return 1;
    }
    // allocate LARGE + ZERO: the traversal reads AS offsets past the file (e.g. R40=base+0x2000) and the file's
    // tail — uninitialized memory caused garbage TTU config / illegal-address faults. Zero-fill makes it valid+det.
    CUdeviceptr aabb_region=0;
    if(getenv("ORIG_VA")){
        // Map the BVH in ONE contiguous <4GB region and relocate EVERY pointer (64-bit AND the 32-bit-read leaf
        // base) from the original Vulkan VAs to region-relative — so both the TTU node reads and the leaf-handler's
        // 32-bit pointer (R28=blas+off) resolve. Region base must be <4GB so relocated ptrs stay 32-bit.
        unsigned long long ab=getenv("VK_AABB_BASE")?strtoull(getenv("VK_AABB_BASE"),0,0):0x040e0000ULL;
        unsigned long long vb=getenv("VK_BLAS_BASE")?strtoull(getenv("VK_BLAS_BASE"),0,0):0x040f0000ULL;
        unsigned long long vt=getenv("VK_TLAS_BASE")?strtoull(getenv("VK_TLAS_BASE"),0,0):0x044e0000ULL;
        size_t span=(size_t)(vt-ab)+alloc_sz;
        // probe a set of allocatable <4GB bases (CUDA reserves the very low VA range)
        unsigned long long probes[]={0x10000000ULL,0x20000000ULL,0x40000000ULL,0x60000000ULL,0x80000000ULL,
                                     0xa0000000ULL,0xc0000000ULL,0xe0000000ULL};
        if(getenv("REGION_BASE")){ unsigned long long rb=strtoull(getenv("REGION_BASE"),0,0); aabb_region=alloc_at(span,rb); }
        for(unsigned i=0;i<sizeof(probes)/sizeof(probes[0]) && !aabb_region;i++) aabb_region=alloc_at(span,probes[i]);
        if(!aabb_region){ printf("ORIG_VA: no allocatable <4GB base found (span 0x%zx)\n",span); return 1; }
        blas=aabb_region+(vb-ab); tlas=aabb_region+(vt-ab);
        // relocate stored pointers original->region (low48 in [ab, vt+alloc_sz) -> region + (low48-ab))
        auto reloc=[&](unsigned long long v)->unsigned long long{
            unsigned long long lo48=v&0xffffffffffffULL, hi=v&~0xffffffffffffULL;
            if(lo48>=ab && lo48<vt+alloc_sz) return hi|((unsigned long long)aabb_region+(lo48-ab));
            return v; };
        int nr=0;
        for(long o=0;o+8<=tn;o+=4){ unsigned long long v;memcpy(&v,tbuf.data()+o,8);unsigned long long nv=reloc(v);if(nv!=v){memcpy(tbuf.data()+o,&nv,8);nr++;} }
        for(long o=0;o+8<=bn;o+=4){ unsigned long long v;memcpy(&v,bbuf.data()+o,8);unsigned long long nv=reloc(v);if(nv!=v){memcpy(bbuf.data()+o,&nv,8);nr++;} }
        printf("ORIG_VA: region=0x%llx blas=0x%llx tlas=0x%llx span=0x%zx relocated %d ptrs\n",
               (unsigned long long)aabb_region,(unsigned long long)blas,(unsigned long long)tlas,span,nr);
    } else if(getenv("COMBINED_AS")){
        CK(cuMemAlloc(&tlas,alloc_sz));
        blas = tlas + (getenv("BLAS_OFF") ? strtoull(getenv("BLAS_OFF"),0,0) : 0x800);
        printf("COMBINED_AS: tlas=0x%llx blas=0x%llx\n",(unsigned long long)tlas,(unsigned long long)blas);
    } else if(const char* lv=getenv("LOW_VA")){
        unsigned long long base=strtoull(lv,0,0);
        tlas=alloc_at(alloc_sz,base); blas=alloc_at(alloc_sz,base+0x1000000);
        if(!tlas||!blas){ printf("LOW_VA alloc failed tlas=0x%llx blas=0x%llx\n",(unsigned long long)tlas,(unsigned long long)blas); return 1; }
        printf("LOW_VA: tlas=0x%llx blas=0x%llx\n",(unsigned long long)tlas,(unsigned long long)blas);
    } else {
        // One contiguous 2*alloc_sz region so blas == tlas+alloc_sz (== tlas+ALLOC). Callers that address the
        // BLAS root as ALLOC+0x380 (suzanne_wf/bit9/wavefront_trav) rely on this adjacency; two independent
        // cuMemAllocs are NOT guaranteed adjacent (84MB gap observed at 16MB allocs) -> ALLOC+0x380 lands in
        // garbage -> every ray returns the root node-ref. One region makes the contract hold at any scale.
        CK(cuMemAlloc(&tlas,2*alloc_sz)); blas = tlas + alloc_sz;
    }
    // HITS_OUT mode (raycast_buf): out holds one u32 per ray (4 bytes); with EMIT_T it holds {hit,t} (8 bytes);
    // else 8 bytes/pixel (render).
    size_t out_stride = (getenv("HITS_OUT") && !getenv("EMIT_T")) ? 4 : 8;
    if(getenv("OUT_STRIDE")) out_stride = (size_t)atol(getenv("OUT_STRIDE"));   // diagnostic: >8B/ray stores
    size_t outsz = getenv("RENDER_N") ? (size_t)atol(getenv("RENDER_N"))*out_stride : 512;
    if(outsz<512) outsz=512;
    CK(cuMemAlloc(&out,outsz)); CK(cuMemsetD8(out,0,outsz));   // the tallies accumulate across launches; start from zero, not from recycled memory
    CK(cuMemAlloc(&dump,512)); CK(cuMemAlloc(&sbt,0x4000));
    if(aabb_region){ size_t span=(size_t)(tlas-aabb_region)+alloc_sz; CK(cuMemsetD8(aabb_region,0,span)); }
    CK(cuMemsetD8(tlas,0,alloc_sz));
    if(!getenv("COMBINED_AS")) CK(cuMemsetD8(blas,0,alloc_sz));
    // FAITHFUL_BVH: relocate EVERY low-VA pointer in the dumps (Vulkan TLAS=0x44f0000, BLAS=0x4440000)
    // to the high-VA CUDA alloc, preserving offset + tag/encoding bits. Reproduces the live BVH exactly.
    if(getenv("FAITHFUL_BVH")){
        // Vulkan AS base VAs (printed by EOSS_DUMP_AS). Range-based match (BVH spans multiple pages).
        unsigned long long vt = getenv("VK_TLAS_BASE")?strtoull(getenv("VK_TLAS_BASE"),0,0):0x044f0000ULL;
        unsigned long long vb = getenv("VK_BLAS_BASE")?strtoull(getenv("VK_BLAS_BASE"),0,0):0x04440000ULL;
        auto reloc=[&](unsigned long long v)->unsigned long long{
            unsigned long long lo48=v&0xffffffffffffULL, hi=v&~0xffffffffffffULL;
            if(lo48>=vt && lo48<vt+(unsigned long long)tn) return hi|((unsigned long long)tlas+(lo48-vt));
            if(lo48>=vb && lo48<vb+(unsigned long long)bn) return hi|((unsigned long long)blas+(lo48-vb));
            return v;
        };
        int nt=0,nb=0;
        // FAITHFUL_ALIGN8: relocate only at 8-byte-aligned offsets (avoids misaligned false-positive relocations
        // in a denser/compacted GAS). Default step=4 (Vulkan needs it: 32-bit leaf base at 4-byte offset).
        long step = getenv("FAITHFUL_ALIGN8") ? 8 : 4;
        if(getenv("PRECISE_TLAS")){
            // Relocate ONLY the real TLAS pointer fields: self_va @0xd0, per-record nref @(REC+i*0x40+8), and the
            // GAS-ptr array @0x200+i*8 where present. Complets are relative-addressed and the per-instance transforms
            // are float data, so scanning them is what causes nondeterministic false-positive relocations -- skip it.
            // TLAS_MULTI="<count>,<stride>": the file is a concatenation of sub-TLASes (one per config), each with
            // its own header at k*stride; walk them all.
            unsigned tcount=1; unsigned long long tstride=0;
            if(const char* tm=getenv("TLAS_MULTI")) sscanf(tm,"%u,%llu",&tcount,&tstride);
            auto relp=[&](long off){ if(off<0||off+8>tn) return; unsigned long long v; memcpy(&v,tbuf.data()+off,8); unsigned long long nv=reloc(v); if(nv!=v){memcpy(tbuf.data()+off,&nv,8); nt++;} };
            for(unsigned k=0;k<tcount;k++){
                long base=(long)(k*tstride); if(base+0x100>tn) break;
                unsigned int N=0; memcpy(&N, tbuf.data()+base+0x74, 4);
                unsigned long long auxend=0; memcpy(&auxend, tbuf.data()+base+0x48, 8);
                long recbase = (long)auxend - (long)N*0x40;
                relp(base+0xd0);
                for(unsigned i=0;i<N;i++){ relp(base+recbase + (long)i*0x40 + 8); if(0x200 + (long)i*8 + 8 <= recbase) relp(base+0x200 + (long)i*8); }
            }
        } else {
            for(long o=0;o+8<=tn;o+=step){ unsigned long long v; memcpy(&v,tbuf.data()+o,8); unsigned long long nv=reloc(v); if(nv!=v){memcpy(tbuf.data()+o,&nv,8); nt++;} }
        }
        if(getenv("PRECISE_BLAS")){
            // Relocate ONLY the BLAS self pointer @0xd0. Our emitted BLASes (sbvh_emit/build_min_bvh) address complets and
            // leaf windows relatively, so the value scan below only finds false positives in packed vertex/metadata bits --
            // and patches them differently on every run (the new value depends on where the buffer lands).
            // A BLAS file may be a concatenation of sub-BLASes (IAS: one per link): relocate +0xd0 of every 128-B aligned
            // header that carries the BLAS magic 0x00100003 (0x00110003 for driver-built trees) and format version 6.
            for(long h=0;h+0xd8<=bn;h+=0x80){ unsigned int mg,vr; memcpy(&mg,bbuf.data()+h,4); memcpy(&vr,bbuf.data()+h+4,4);
                if((mg!=0x00100003u && mg!=0x00110003u && mg!=0x40100003u)||vr!=6u) continue;   // ours (0x10), driver-built triangles (0x11: OptiX GAS, Vulkan BLAS), OptiX built-in spheres (0x40100003)
                unsigned long long v; memcpy(&v,bbuf.data()+h+0xd0,8); unsigned long long nv=reloc(v); if(nv!=v){memcpy(bbuf.data()+h+0xd0,&nv,8); nb++;} }
        } else
        for(long o=0;o+8<=bn;o+=step){ unsigned long long v; memcpy(&v,bbuf.data()+o,8); unsigned long long nv=reloc(v); if(nv!=v){memcpy(bbuf.data()+o,&nv,8); nb++;} }
        printf("FAITHFUL_BVH: relocated %d TLAS + %d BLAS pointers (tlas=0x%llx blas=0x%llx, step=%ld)\n",nt,nb,(unsigned long long)tlas,(unsigned long long)blas,step);
    }
    CK(cuMemcpyHtoD(tlas,tbuf.data(),tn)); CK(cuMemcpyHtoD(blas,bbuf.data(),bn));
    if(const char* mo=getenv("MIRROR_TLAS_OFF")){
        unsigned long long off=strtoull(mo,0,0);
        if(off + (unsigned long long)tn <= alloc_sz) CK(cuMemcpyHtoD(tlas+off,tbuf.data(),tn));
        else { printf("MIRROR_TLAS_OFF out of alloc\n"); return 1; }
    }
    if(const char* mo=getenv("MIRROR_BLAS_OFF")){
        unsigned long long off=strtoull(mo,0,0);
        if(off + (unsigned long long)bn <= alloc_sz) CK(cuMemcpyHtoD(tlas+off,bbuf.data(),bn));
        else { printf("MIRROR_BLAS_OFF out of alloc\n"); return 1; }
    }
    unsigned long long t=tlas,b=blas;
    if(!getenv("FAITHFUL_BVH")){   // legacy hardcoded patches (experiment-derived offsets)
    unsigned long long t_node=tlas+0x200, b_handle=blas|0xa0c;
    CK(cuMemcpyHtoD(tlas+0xd0,&t_node,8));
    CK(cuMemcpyHtoD(tlas+0x200,&b_handle,8));
    CK(cuMemcpyHtoD(tlas+0x230,&b,8));
    unsigned long long b_c80_encoded = 0x05fe000000000000ull | ((b + 0xc80) & 0x0000ffffffffffffull);
    CK(cuMemcpyHtoD(tlas+0x608,&b_c80_encoded,8));
    CK(cuMemcpyHtoD(blas+0xd0,&b,8));
    }
    // SBT filled with a readable dummy VA (descent truncates before closest-hit)
    { unsigned long long v[2048]; for(int i=0;i<2048;i++)v[i]=sbt; CK(cuMemcpyHtoD(sbt,v,sizeof v)); }
    // cuLink the spliced cubin (resolves the 9 relocs -> coreParams/sharedStack/dummyRootNode)
    const char* cf=argc>2?argv[2]:"ttu_trav_spliced.cubin";
    CUmodule mod; CK(cuModuleLoad(&mod,cf)); CUfunction fn; CK(cuModuleGetFunction(&fn,mod,"traverse"));
    // coreParams[0]=SBT, coreParams[0x130]=dump
    CUdeviceptr cp; size_t cpsz; CK(cuModuleGetGlobal(&cp,&cpsz,mod,"coreParams"));
    unsigned long long sbtp = sbt;
    if(const char* c0=getenv("CP0")){
        if(!strcmp(c0,"tlas")) sbtp=tlas; else if(!strcmp(c0,"blas")) sbtp=blas;
        else if(!strcmp(c0,"sbt")) sbtp=sbt; else sbtp=strtoull(c0,0,0);
    }
    unsigned long long dmp=dump; CK(cuMemcpyHtoD(cp,&sbtp,8)); CK(cuMemcpyHtoD(cp+0x130,&dmp,8));
    { unsigned long long a=0,bb=0x8; CK(cuMemcpyHtoD(cp+0x34,&a,8)); CK(cuMemcpyHtoD(cp+0xe8,&bb,8)); printf("set coreParams[0x34]=0x%llx [0xec]=0x%llx\n",a,bb); }
    if(const char* cp90=getenv("CP90")){
        unsigned long long v = 0;
        if(!strcmp(cp90,"sbt")) v=sbt;
        else if(!strcmp(cp90,"tlas")) v=tlas;
        else if(!strcmp(cp90,"blas")) v=blas;
        else if(!strcmp(cp90,"dump")) v=dump;
        else if(!strcmp(cp90,"out")) v=out;
        else v=strtoull(cp90,0,0);
        CK(cuMemcpyHtoD(cp+0x90,&v,8));
        printf("set coreParams[0x90]=0x%llx\n",v);
    }
    if(getenv("VK_CP_FULL")){
        // traversal_mttu reads coreParams at {0x0,0x30,0x34,0x48,0x58,0x60,0x64,0x6c,0x70,0x90,0xa8,0xb0,0xb4,
        // 0xbc,0xe8,0xec,0xf8,0x100} (from .rela.text.traversal_mttu). Zero the whole struct, set the known
        // descriptors (0x48=TLAS,0x58=BLAS), point every OTHER reloc offset at a valid readable VA (BLAS) so no
        // deref faults, config {0x34,0x64}=0. VK_CP_CFG="off1,off2,.." forces those offsets to 0 (scalars).
        std::vector<char> zc(cpsz,0); CK(cuMemcpyHtoD(cp,zc.data(),cpsz));
        unsigned long long dmp2=dump; CK(cuMemcpyHtoD(cp,&sbtp,8)); CK(cuMemcpyHtoD(cp+0x130,&dmp2,8));
        CK(cuMemcpyHtoD(cp+0x138,&sbtp,8)); // placeholder; rays set below by RAYS_FILE
        unsigned long long T=tlas,B=blas;
        int offs[]={0x0,0x30,0x34,0x60,0x64,0x6c,0x70,0x90,0xa8,0xb0,0xb4,0xbc,0xe8,0xec,0xf8,0x100};
        unsigned long long fillv = getenv("VK_CP_FILL")?strtoull(getenv("VK_CP_FILL"),0,0):blas;
        for(int o: offs){ unsigned long long v=fillv; CK(cuMemcpyHtoD(cp+o,&v,8)); }
        CK(cuMemcpyHtoD(cp+0x48,&T,8)); CK(cuMemcpyHtoD(cp+0x58,&B,8));
        if(const char* cfg=getenv("VK_CP_CFG")){ char buf[256]; strncpy(buf,cfg,255); buf[255]=0;
            for(char*p=strtok(buf,",");p;p=strtok(0,",")){ unsigned long long z=0,o=strtoull(p,0,0); CK(cuMemcpyHtoD(cp+o,&z,8)); } }
        printf("VK_CP_FULL: zeroed cpsz=%zu, 0x48(TLAS)=0x%llx 0x58(BLAS)=0x%llx fill=0x%llx\n",cpsz,T,B,fillv);
    }
    if(getenv("VK_COREPARAMS")){
        // Vulkan traversal_ttu_cluster reads coreParams(c[0x3])+{0x34,0x48,0x58,0x64} as BVH descriptors.
        // Decoded struct: +0x48=TLAS addr, +0x58=BLAS addr, +0x68=vbuf, +0x78=ibuf, +0x88=inst, +0x98=scratch.
        // We point them at our relocated BVH (tlas/blas allocs); unknown ones (vbuf/ibuf/inst/scratch) -> blas
        // (triangles are embedded in the driver BLAS, so those LDGs shouldn't be the hit path). +0x34/0x64=config.
        unsigned long long z=0, T=tlas, B=blas;
        unsigned long long vb=getenv("VK_CP_VBUF")?strtoull(getenv("VK_CP_VBUF"),0,0):blas;
        CK(cuMemcpyHtoD(cp+0x34,&z,8));
        CK(cuMemcpyHtoD(cp+0x48,&T,8));
        CK(cuMemcpyHtoD(cp+0x58,&B,8));
        CK(cuMemcpyHtoD(cp+0x64,&z,8));
        CK(cuMemcpyHtoD(cp+0x68,&vb,8)); CK(cuMemcpyHtoD(cp+0x78,&vb,8));
        CK(cuMemcpyHtoD(cp+0x88,&B,8));  CK(cuMemcpyHtoD(cp+0x98,&B,8));
        printf("VK_COREPARAMS: cp+0x48(TLAS)=0x%llx cp+0x58(BLAS)=0x%llx cp+0x68(vbuf)=0x%llx\n",T,B,vb);
    }
    { unsigned long long rb=0; cuMemcpyDtoH(&rb,cp,8); printf("coreParams sz=%zu wrote[0]=0x%llx readback[0]=0x%llx %s\n",cpsz,sbtp,rb,rb==sbtp?"PERSIST OK":"WRITE LOST"); }
    { std::vector<char> zbuf(outsz,0); CK(cuMemcpyHtoD(out,zbuf.data(),outsz)); }
    unsigned long long as = getenv("AS_OVERRIDE") ? strtoull(getenv("AS_OVERRIDE"),0,0) : (t | tag);
    if(getenv("VK_AS_BLAS")){ as = blas | tag; printf("VK_AS_BLAS: as=BLAS=0x%llx (BLAS-step traversal root descriptor)\n",as); }
    void* args[]={&as,&out};
    // RAYS_FILE: upload a per-thread ray buffer and expose its base via coreParams c[0x3][0x100]
    // (raycast_buf loads it from there via LDC.64 c[0x3][0x100]). This avoids adding a 3rd kernel param,
    // which would overflow the 0x390-byte constant0 param bank and trip CU 701.
    CUdeviceptr rays=0;
    if(const char* fkp=getenv("FK_PRODUCER")){
        // KERNEL 1 (on-device FK + raygen, nvcc cubin): fill the device ray buffer from joint configs q + the
        // link-local edge templates -- NO host raygen, NO oracle transforms. It shares the SAME device buffer that
        // KERNEL 2 (the spliced TTU) reads via coreParams[0x138] -> a true single-process 2-kernel chain with no
        // file/host round-trip between kernels. Record = 32B [ox,oy,oz,dx,dy,dz,L,cfg] (BUF_TALLY stride).
        int N = atoi(getenv("FK_N"));
        size_t recsz = getenv("FK_RECSZ") ? strtoull(getenv("FK_RECSZ"),0,0) : 32;  // 32B world-ray (fk_raygen) or 76B M-record (fk_record)
        const char* fkfunc = getenv("FK_FUNC") ? getenv("FK_FUNC") : "fk_raygen";
        CK(cuMemAlloc(&rays,(size_t)N*recsz));
        std::vector<unsigned char> qb,tb;
        if(!rd(getenv("Q_FILE"),qb)||!rd(getenv("TMPL_FILE"),tb)) return 1;
        CUdeviceptr dq,dt; CK(cuMemAlloc(&dq,qb.size())); CK(cuMemcpyHtoD(dq,qb.data(),qb.size()));
        CK(cuMemAlloc(&dt,tb.size())); CK(cuMemcpyHtoD(dt,tb.data(),tb.size()));
        CUmodule fkmod; CK(cuModuleLoad(&fkmod,fkp)); CUfunction fkfn; CK(cuModuleGetFunction(&fkfn,fkmod,fkfunc));
        float sc=atof(getenv("NORM_SC")),cx=atof(getenv("NORM_CX")),cy=atof(getenv("NORM_CY")),cz=atof(getenv("NORM_CZ")),
              ex=atof(getenv("NORM_EX")),ey=atof(getenv("NORM_EY")),ez=atof(getenv("NORM_EZ"));
        void* fkargs[]={&dq,&dt,&rays,&N,&sc,&cx,&cy,&cz,&ex,&ey,&ez};
        int fkblk=256, fkgrid=(N+fkblk-1)/fkblk;
        unsigned fkrep=getenv("REP")?atoi(getenv("REP")):1;
        CUevent f0,f1; cuEventCreate(&f0,0); cuEventCreate(&f1,0);
        CK(cuLaunchKernel(fkfn,fkgrid,1,1,fkblk,1,1,0,0,fkargs,0)); CK(cuCtxSynchronize()); // warm-up
        cuEventRecord(f0,0);
        for(unsigned r=0;r<fkrep;r++){ CK(cuLaunchKernel(fkfn,fkgrid,1,1,fkblk,1,1,0,0,fkargs,0)); }
        cuEventRecord(f1,0); cuEventSynchronize(f1);
        float fms=0; cuEventElapsedTime(&fms,f0,f1); printf("FK_KERNEL_MS=%.5f (rep=%u) N=%d\n",fms,fkrep,N);
        unsigned long long rays_va=rays; CK(cuMemcpyHtoD(cp+0x138,&rays_va,8));
        printf("FK_PRODUCER: %s %s(recsz=%zu) -> rays=0x%llx (coreParams[0x138])\n",fkp,fkfunc,recsz,(unsigned long long)rays_va);
    } else if(const char* rf=getenv("RAYS_FILE")){
        std::vector<unsigned char> rbuf;
        if(!rd(rf,rbuf)) return 1;
        CK(cuMemAlloc(&rays,rbuf.size()));
        CK(cuMemcpyHtoD(rays,rbuf.data(),rbuf.size()));
        unsigned long long rays_va=rays;
        CK(cuMemcpyHtoD(cp+0x138,&rays_va,8));       // coreParams[0x138] = rays base (c[0x3][0x100])
        unsigned long long rb=0; cuMemcpyDtoH(&rb,cp+0x138,8);
        printf("RAYS_FILE: %s uploaded %zu bytes -> rays_va=0x%llx coreParams[0x138] readback=0x%llx %s\n",
               rf,rbuf.size(),rays_va,rb,rb==rays_va?"OK":"WRITE LOST");
    }
    // FK_TABLE: device-FK M-table for the SINGLE FUSED kernel (raycast_fk M_TABLE). Compute M' for every
    // (cfg,link) from q ONCE (NT=NCONFIG*8 threads, ~48KB) and expose the table base at coreParams[0x108]; the
    // fused kernel reads a 32B template and looks up M'[cfg*8+link] from L2 -> no per-ray M materialized in DRAM.
    // PERQUERY timer state: hoisted fk_table launch handle/args so the main loop can time one full
    // {FK table -> fused traverse -> SYNC} query, matching the artifact's check() (which syncs per call).
    CUfunction g_fk_fn=0; int g_fk_grid=0, g_fk_blk=256; void** g_fk_args=0;
    bool g_fkcull=false; CUdeviceptr g_cnt=0; unsigned g_gy=0;   // FK_CULL: survivor-count pointers and the grid.y they yield
    bool g_persist=false;                                          // PERSIST: 1-D fixed grid, no survivor-count readback
    int* g_fk_par=nullptr;                                         // parity of the counter the NEXT fk launch will use
    // every fk_cull_table launch goes through here: toggle the parity first (the kernel zeroes the other counter)
    auto fk_launch=[&](CUfunction f,int grid,int blk,void** a)->CUresult{ if(g_fk_par) *g_fk_par^=1; return cuLaunchKernel(f,grid,1,1,blk,1,1,0,0,a,0); };
    auto fk_count=[&](unsigned* out)->CUresult{ return cuMemcpyDtoH(out,g_cnt+4*(unsigned)((*g_fk_par)&1),4); };
    if(const char* ftab=getenv("FK_TABLE")){
        if(!getenv("FK_TABLE_N")){ printf("FK_TABLE needs FK_TABLE_N\n"); return 1; }
        int NT = atoi(getenv("FK_TABLE_N"));
        // FK_CULL=1: use fk_cull_table (FK + on-device broad-phase; 64B records with cfg/mask/edge-list pointer)
        // instead of fk_table (48B M' only). Needs RAYS_FILE (the static per-link edge lists, E edges per link,
        // 24B each), EDGE_PAD=E and CULL_FILE (the f32 cull-parameter block, see rtcd_fk_raygen.cu).
        const bool fkcull = getenv("FK_CULL")!=nullptr;
        size_t trec = fkcull ? 64 : 48;
        if(fkcull && getenv("SCRATCH_BYTES")){ printf("FK_CULL uses coreParams[0x100]; unset SCRATCH_BYTES\n"); return 1; }
        const int nch = fkcull ? (atoi(getenv("EDGE_PAD"))/256) : 0;      // chunks per pair (work-list items per survivor)
        const int wlsub = getenv("WL_SUB") ? atoi(getenv("WL_SUB")) : 1;  // TRAV_ONLY: 32-edge items per 256-edge chunk in the work list
        size_t tsz = (size_t)NT*trec + (fkcull ? (size_t)NT*4 + 64 + (size_t)NT*nch*wlsub*16 : 0);  // records [+ list + {cnt,pad} + work list (16B items)]
        CUdeviceptr mtab; CK(cuMemAlloc(&mtab,tsz)); CK(cuMemsetD8(mtab,0,tsz));
        std::vector<unsigned char> qb; if(!rd(getenv("Q_FILE"),qb)) return 1;
        CUdeviceptr dq; CK(cuMemAlloc(&dq,qb.size())); CK(cuMemcpyHtoD(dq,qb.size()?qb.data():nullptr,qb.size()));
        CUmodule tm; CK(cuModuleLoad(&tm,ftab)); CUfunction tf; CK(cuModuleGetFunction(&tf,tm,fkcull?"fk_cull_table":"fk_table"));
        float sc=atof(getenv("NORM_SC")),cx=atof(getenv("NORM_CX")),cy=atof(getenv("NORM_CY")),cz=atof(getenv("NORM_CZ")),
              ex=atof(getenv("NORM_EX")),ey=atof(getenv("NORM_EY")),ez=atof(getenv("NORM_EZ"));
        CUdeviceptr cullp=0; int epad=0;
        if(fkcull){
            if(!rays||!getenv("EDGE_PAD")||!getenv("CULL_FILE")){ printf("FK_CULL needs RAYS_FILE, EDGE_PAD and CULL_FILE\n"); return 1; }
            epad=atoi(getenv("EDGE_PAD"));
            std::vector<unsigned char> cb; if(!rd(getenv("CULL_FILE"),cb)) return 1;
            CK(cuMemAlloc(&cullp,cb.size())); CK(cuMemcpyHtoD(cullp,cb.data(),cb.size()));
        }
        // argument block lives on the heap so the PERQUERY loop below can relaunch with it
        CUdeviceptr* hdq=new CUdeviceptr(dq); CUdeviceptr* hmt=new CUdeviceptr(mtab); int* hNT=new int(NT);
        float* hn=new float[7]{sc,cx,cy,cz,ex,ey,ez};
        CUdeviceptr* hrays=new CUdeviceptr(rays); int* hE=new int(epad); CUdeviceptr* hcp=new CUdeviceptr(cullp);
        int* hpar=new int(0);                                                // FK_CULL counter parity, toggled before every launch
        CUdeviceptr* hwl=new CUdeviceptr(fkcull ? mtab+(unsigned long long)NT*trec+(unsigned long long)NT*4 : 0); int* hnch=new int(nch);
        void** ta=new void*[16]{hdq,hmt,hNT,&hn[0],&hn[1],&hn[2],&hn[3],&hn[4],&hn[5],&hn[6],hrays,hE,hcp,hpar,hwl,hnch};
        g_fk_par=hpar;
        int tb2=256, tg=(NT+tb2-1)/tb2;
        if(fkcull){ tb2=getenv("FK_BLOCK")?atoi(getenv("FK_BLOCK")):128; int lpp=getenv("FK_LPP")?atoi(getenv("FK_LPP")):16; tg=(NT*lpp+tb2-1)/tb2; }   // fk_cull_table: FK_LPP (16) lanes per pair, FK_BLOCK/FK_LPP pairs per block (FK_BLOCK: any multiple of 32 <= 256; FK_LPP=32 with the _l32 cubin)
        CUevent t0e,t1e; cuEventCreate(&t0e,0); cuEventCreate(&t1e,0);
        unsigned trep=getenv("REP")?atoi(getenv("REP")):1;
        CK(fk_launch(tf,tg,tb2,ta)); CK(cuCtxSynchronize()); // warm-up
        auto tw0=std::chrono::high_resolution_clock::now();
        cuEventRecord(t0e,0);
        for(unsigned r=0;r<trep;r++){ CK(fk_launch(tf,tg,tb2,ta)); }
        cuEventRecord(t1e,0); cuEventSynchronize(t1e);
        auto tw1=std::chrono::high_resolution_clock::now();
        float tms=0; cuEventElapsedTime(&tms,t0e,t1e); printf("FK_TABLE_MS=%.5f (rep=%u) NT=%d\n",tms,trep,NT);
        printf("FK_TABLE_WALL_US=%.3f (rep=%u)\n",std::chrono::duration<double,std::micro>(tw1-tw0).count()/trep,trep);
        unsigned long long mt=mtab; CK(cuMemcpyHtoD(cp+0x108,&mt,8));
        printf("FK_TABLE: %s %s -> mtab=0x%llx (coreParams[0x108]) rec=%zuB NT=%d\n",ftab,fkcull?"fk_cull_table":"fk_table",(unsigned long long)mt,trec,NT);
        if(fkcull){
            g_fkcull=true; g_cnt=*hwl;                                       // {cnt0,cnt1} head the work-list block
            CK(cuMemcpyHtoD(cp+0x100,hwl,8));                                  // work list (counts at +0, items at +64) -> c[0x3][0xc8]
            g_persist=getenv("PERSIST")!=nullptr;                              // PERSIST: fixed grid, kernel sizes its own loop
            CK(fk_count(&g_gy));
            printf("FK_CULL: %u surviving (cfg,link) pairs of %d -> traverse grid.y=%u (list at coreParams[0x100])\n",g_gy,NT,g_gy);
        }
        if(const char* td=getenv("FK_TABLE_DUMP")){   // dump the device-written table (+ survivor list and count) to verify the cull
            std::vector<unsigned char> hb(tsz); CK(cuMemcpyDtoH(hb.data(),mtab,hb.size()));
            FILE* f=fopen(td,"wb"); if(!f){ printf("cannot write %s\n",td); return 1; } fwrite(hb.data(),1,hb.size(),f); fclose(f);
            printf("FK_TABLE_DUMP wrote %zu bytes\n",hb.size());
        }
        if(getenv("PERQUERY")){ g_fk_fn=tf; g_fk_grid=tg; g_fk_blk=tb2; g_fk_args=ta; }
    }
    // IAS_ATTR: on-device hit attribution kernel (ias_attribute.cubin) launched right after every traverse launch.
    // The traverse (allhits STORE_HITS) writes {hitword,t_abs} per (ray, pass) slot into `out`; this kernel resolves
    // each slot to an instance+config and atomically tallies ATTR_OUT (u32[ATTR_NCFG]). Env: IAS_ATTR=<cubin>,
    // INST_FILE (f32[24]/instance), TRIS_FILE (f32[9]/tri, link-major), ATTR_NI, ATTR_NTRI, ATTR_MAXH, ATTR_FIRST
    // (warm-up rays to skip), ATTR_NCFG, ATTR_OUT=<dump file>, ATTR_TOL="box,plane,bary".
    CUfunction g_at_fn=0; void** g_at_args=0; unsigned g_at_grid=0; CUdeviceptr g_at_out=0; size_t g_at_outsz=0;
    if(const char* atc=getenv("IAS_ATTR")){
        if(!getenv("RENDER_N")||!getenv("ATTR_NI")||!getenv("ATTR_NTRI")||!getenv("ATTR_MAXH")||!getenv("INST_FILE")||!getenv("TRIS_FILE")){ printf("IAS_ATTR needs RENDER_N, ATTR_NI, ATTR_NTRI, ATTR_MAXH, INST_FILE, TRIS_FILE\n"); return 1; }
        std::vector<unsigned char> ib,tb; if(!rd(getenv("INST_FILE"),ib)||!rd(getenv("TRIS_FILE"),tb)) return 1;
        CUdeviceptr di,dt; CK(cuMemAlloc(&di,ib.size())); CK(cuMemcpyHtoD(di,ib.data(),ib.size()));
        CK(cuMemAlloc(&dt,tb.size())); CK(cuMemcpyHtoD(dt,tb.data(),tb.size()));
        int ncfg=getenv("ATTR_NCFG")?atoi(getenv("ATTR_NCFG")):128; g_at_outsz=(size_t)ncfg*4;
        CK(cuMemAlloc(&g_at_out,g_at_outsz)); CK(cuMemsetD8(g_at_out,0,g_at_outsz));
        CUmodule am; CK(cuModuleLoad(&am,atc)); CK(cuModuleGetFunction(&g_at_fn,am,"ias_attribute"));
        int* hn=new int(atoi(getenv("RENDER_N"))); int* hfirst=new int(getenv("ATTR_FIRST")?atoi(getenv("ATTR_FIRST")):0);
        int* hmaxh=new int(atoi(getenv("ATTR_MAXH"))); int* hni=new int(atoi(getenv("ATTR_NI"))); int* hntri=new int(atoi(getenv("ATTR_NTRI")));
        float* tol=new float[3]{3e-3f,3e-3f,2e-3f};
        if(const char* ts=getenv("ATTR_TOL")) sscanf(ts,"%f,%f,%f",&tol[0],&tol[1],&tol[2]);
        CUdeviceptr* hhits=new CUdeviceptr(out); CUdeviceptr* hrays=new CUdeviceptr(rays); CUdeviceptr* hdi=new CUdeviceptr(di);
        CUdeviceptr* hdt=new CUdeviceptr(dt); CUdeviceptr* hout=new CUdeviceptr(g_at_out);
        g_at_args=new void*[13]{hhits,hn,hfirst,hmaxh,hrays,hdi,hni,hdt,hntri,hout,&tol[0],&tol[1],&tol[2]};
        g_at_grid=(unsigned)(((long)(*hn)*(*hmaxh)+255)/256);
        printf("IAS_ATTR: %s, %d instances, %d tris/link, %d slots/ray, grid %u\n",atc,*hni,*hntri,*hmaxh,g_at_grid);
    }
    unsigned g_at_shm = g_at_fn ? (unsigned)(atoi(getenv("ATTR_NI"))*24*4) : 0;   // instance table staged in shared memory
    auto at_launch=[&]()->CUresult{ return g_at_fn ? cuLaunchKernel(g_at_fn,g_at_grid,1,1,256,1,1,g_at_shm,0,g_at_args,0) : CUDA_SUCCESS; };
    // TABLE_FILE / WL_FILE: a host-built record table (-> coreParams[0x108]) and work list (-> coreParams[0x100],
    // {cnt0,cnt1,pad..64}{items}) for the PERSIST kernel when there is no FK+cull kernel (IAS per-config TLAS cast).
    CUdeviceptr g_dtab=0,g_dwl=0;
    if(const char* tf=getenv("TABLE_FILE")){
        if(getenv("FK_TABLE")){ printf("TABLE_FILE and FK_TABLE are exclusive\n"); return 1; }
        std::vector<unsigned char> tb2,wb; if(!rd(tf,tb2)) return 1; if(!getenv("WL_FILE")||!rd(getenv("WL_FILE"),wb)) { printf("TABLE_FILE needs WL_FILE\n"); return 1; }
        CUdeviceptr dtab,dwl; CK(cuMemAlloc(&dtab,tb2.size())); CK(cuMemcpyHtoD(dtab,tb2.data(),tb2.size())); g_dtab=dtab;
        CK(cuMemAlloc(&dwl,wb.size())); CK(cuMemcpyHtoD(dwl,wb.data(),wb.size())); g_dwl=dwl;
        unsigned long long a=dtab,b2=dwl; CK(cuMemcpyHtoD(cp+0x108,&a,8)); CK(cuMemcpyHtoD(cp+0x100,&b2,8));
        unsigned c0=0,c1=0; memcpy(&c0,wb.data(),4); memcpy(&c1,wb.data()+4,4);
        g_persist=getenv("PERSIST")!=nullptr; g_gy=c0+c1;
        printf("TABLE_FILE: %zu B records, WL_FILE: %zu B, %u records live\n",tb2.size(),wb.size(),g_gy);
    }
    // IAS_BUILD=<cubin>: on-device per-config TLAS build (ias_tlas_build.cu), launched BEFORE every traverse launch
    // (warm-up and each PERQUERY iteration) and timed alone as BUILD_MS. It overwrites the uploaded TLAS, the
    // TABLE_FILE records and the WL_FILE work list in place with device-built contents, so those uploads serve as
    // the byte-exact reference: TLAS_DUMP_PRE/TLAS_DUMP (and TABLE_DUMP/WL_DUMP) let the host diff them.
    // Env: BUILD_INPUT (the f32/i32/f64 input blob), BUILD_NCFG, BUILD_STRIDE, BUILD_NCH, BUILD_INST_OFF/CFG_OFF/LINK_OFF
    // (byte offsets of the three arrays inside the blob).
    CUfunction g_bd_fn=0; void** g_bd_args=0; unsigned g_bd_grid=0, g_bd_block=64;
    if(const char* bdc=getenv("IAS_BUILD")){
        if(!g_dtab||!g_dwl){ printf("IAS_BUILD needs TABLE_FILE and WL_FILE\n"); return 1; }
        std::vector<unsigned char> ib; if(!getenv("BUILD_INPUT")||!rd(getenv("BUILD_INPUT"),ib)) return 1;
        CUdeviceptr din; CK(cuMemAlloc(&din,ib.size())); CK(cuMemcpyHtoD(din,ib.data(),ib.size()));
        if(getenv("TLAS_DUMP_PRE")){ std::vector<unsigned char> hb(tn); CK(cuMemcpyDtoH(hb.data(),tlas,tn)); FILE* f=fopen(getenv("TLAS_DUMP_PRE"),"wb"); fwrite(hb.data(),1,tn,f); fclose(f); }
        CUmodule bm; CK(cuModuleLoad(&bm,bdc)); CK(cuModuleGetFunction(&g_bd_fn,bm,"ias_build_tlas"));
        unsigned long long* htl=new unsigned long long(tlas); unsigned long long* hbl=new unsigned long long(blas);
        unsigned long long* hst=new unsigned long long(strtoull(getenv("BUILD_STRIDE"),0,0)); int* hnc=new int(atoi(getenv("BUILD_NCFG")));
        CUdeviceptr* hin=new CUdeviceptr(din+strtoull(getenv("BUILD_INST_OFF"),0,0)); CUdeviceptr* hcf=new CUdeviceptr(din+strtoull(getenv("BUILD_CFG_OFF"),0,0));
        CUdeviceptr* hlk=new CUdeviceptr(din+strtoull(getenv("BUILD_LINK_OFF"),0,0)); CUdeviceptr* htb=new CUdeviceptr(g_dtab); CUdeviceptr* hwl2=new CUdeviceptr(g_dwl);
        int* hnch=new int(atoi(getenv("BUILD_NCH")));
        // BUILD_SUBBOX_OFF + BUILD_BM_OFF: per-warp-item "can traverse" bitmask for the traverse kernel's WL_ORDER (see ias_tlas_build.cu); BUILD_BLOCK threads per block
        CUdeviceptr* hsb=new CUdeviceptr(getenv("BUILD_SUBBOX_OFF")?din+strtoull(getenv("BUILD_SUBBOX_OFF"),0,0):0);
        CUdeviceptr* hbm=new CUdeviceptr(getenv("BUILD_BM_OFF")?g_dwl+strtoull(getenv("BUILD_BM_OFF"),0,0):0);
        g_bd_block=getenv("BUILD_BLOCK")?(unsigned)atoi(getenv("BUILD_BLOCK")):64u;
        CUdeviceptr* htlst=new CUdeviceptr(getenv("BUILD_TL_OFF")?g_dwl+strtoull(getenv("BUILD_TL_OFF"),0,0):0);   // BUILD_TL_OFF: traversing-item lists + global list (HOME_SLOT traverse)
        g_bd_args=new void*[13]{htl,hbl,hst,hnc,hin,hcf,hlk,htb,hwl2,hnch,hsb,hbm,htlst}; g_bd_grid=(unsigned)(*hnc);   // one block per config
        CK(cuLaunchKernel(g_bd_fn,g_bd_grid,1,1,g_bd_block,1,1,0,0,g_bd_args,0)); CK(cuCtxSynchronize());   // first build
        { unsigned brep=getenv("REP")?atoi(getenv("REP")):1; CUevent b0,b1; cuEventCreate(&b0,0); cuEventCreate(&b1,0); cuEventRecord(b0,0);
          for(unsigned r=0;r<brep;r++) CK(cuLaunchKernel(g_bd_fn,g_bd_grid,1,1,g_bd_block,1,1,0,0,g_bd_args,0));
          cuEventRecord(b1,0); cuEventSynchronize(b1); float bms=0; cuEventElapsedTime(&bms,b0,b1); printf("BUILD_MS=%.5f (rep=%u)\n",bms,brep); }
        auto dump=[&](const char* env,CUdeviceptr p,size_t n){ if(const char* fn=getenv(env)){ std::vector<unsigned char> hb(n); cuMemcpyDtoH(hb.data(),p,n); FILE* f=fopen(fn,"wb"); fwrite(hb.data(),1,n,f); fclose(f);} };
        dump("TLAS_DUMP",tlas,tn);
        { size_t tsz2=0,wsz2=0; std::vector<unsigned char> x; if(rd(getenv("TABLE_FILE"),x)) tsz2=x.size(); if(rd(getenv("WL_FILE"),x)) wsz2=x.size(); dump("TABLE_DUMP",g_dtab,tsz2); dump("WL_DUMP",g_dwl,wsz2); }
        printf("IAS_BUILD: %s, %d configs, stride 0x%llx, grid %u\n",bdc,*hnc,*hst,g_bd_grid);
    }
    // ENV_BUILD=<cubin>: per-env TLAS build for moving-mesh range sensing (env_tlas_build.cu, env_build_tlas), launched
    // before every traverse launch like IAS_BUILD. Env: BUILD_INPUT (blob), BUILD_NENV, BUILD_K, BUILD_STRIDE,
    // BUILD_OBJ_OFF / BUILD_MESH_OFF / BUILD_KIND_OFF (byte offsets in the blob). One 64-lane block per env.
    if(const char* ebc=getenv("ENV_BUILD")){
        std::vector<unsigned char> ib; if(!getenv("BUILD_INPUT")||!rd(getenv("BUILD_INPUT"),ib)) return 1;
        CUdeviceptr din; CK(cuMemAlloc(&din,ib.size())); CK(cuMemcpyHtoD(din,ib.data(),ib.size()));
        CUmodule bm; CK(cuModuleLoad(&bm,ebc)); CK(cuModuleGetFunction(&g_bd_fn,bm,"env_build_tlas"));
        unsigned long long* htl=new unsigned long long(tlas); unsigned long long* hbl=new unsigned long long(blas);
        unsigned long long* hst=new unsigned long long(strtoull(getenv("BUILD_STRIDE"),0,0));
        int* hne=new int(atoi(getenv("BUILD_NENV"))); int* hk=new int(atoi(getenv("BUILD_K")));
        CUdeviceptr* hob=new CUdeviceptr(din+strtoull(getenv("BUILD_OBJ_OFF"),0,0)); CUdeviceptr* hme=new CUdeviceptr(din+strtoull(getenv("BUILD_MESH_OFF"),0,0));
        CUdeviceptr* hki=new CUdeviceptr(din+strtoull(getenv("BUILD_KIND_OFF"),0,0));
        if((unsigned long long)(*hne)*(*hst) > (unsigned long long)tn){ printf("ENV_BUILD: %d envs x stride 0x%llx exceed the TLAS region (0x%lx)\n",*hne,*hst,tn); return 1; }
        CUdeviceptr* hep=new CUdeviceptr(getenv("BUILD_EPOCH_OFF") ? tlas+strtoull(getenv("BUILD_EPOCH_OFF"),0,0) : 0);   // epoch word (STREAM_STEP), else null -> flags = 1
        g_bd_args=new void*[9]{htl,hbl,hst,hne,hk,hob,hme,hki,hep}; g_bd_grid=getenv("BUILD_GRID")?(unsigned)atoi(getenv("BUILD_GRID")):(unsigned)(*hne); g_bd_block=64;
        CK(cuLaunchKernel(g_bd_fn,g_bd_grid,1,1,g_bd_block,1,1,0,0,g_bd_args,0)); CK(cuCtxSynchronize());
        { unsigned brep=getenv("REP")?atoi(getenv("REP")):1; CUevent b0,b1; cuEventCreate(&b0,0); cuEventCreate(&b1,0); cuEventRecord(b0,0);
          for(unsigned r=0;r<brep;r++) CK(cuLaunchKernel(g_bd_fn,g_bd_grid,1,1,g_bd_block,1,1,0,0,g_bd_args,0));
          cuEventRecord(b1,0); cuEventSynchronize(b1); float bms=0; cuEventElapsedTime(&bms,b0,b1); printf("BUILD_MS=%.5f (rep=%u)\n",bms,brep); }
        if(const char* fn=getenv("TLAS_DUMP")){ std::vector<unsigned char> hb(tn); cuMemcpyDtoH(hb.data(),tlas,tn); FILE* f=fopen(fn,"wb"); fwrite(hb.data(),1,tn,f); fclose(f); }
        printf("ENV_BUILD: %s, %d envs, K=%d, stride 0x%llx\n",ebc,*hne,*hk,*hst);
    }
    // GS_BUILD=<cubin>: on-device instance-TLAS build for 3dgrt instances mode (bench/gs3dgrt/boxleaf/gs_tlas_build.cu), a
    // 16-launch pipeline run before every traverse launch like IAS_BUILD. It overwrites the uploaded (host-built,
    // padded) TLAS with device-built contents holding REAL device pointers (13 launches). Env: BUILD_INPUT (N x 12 f32 object->world),
    // BUILD_N, BUILD_BLAS_ROOT (BLAS root offset), BUILD_OBJBOX ("x0,y0,z0,x1,y1,z1", default the unit box),
    // TLAS_DUMP (device-built TLAS after the build).
    struct GsArgs { unsigned long long tlas, tlas_va, blas_ptr, xf, scratch; int n; float obox[6]; int pass; };
    std::vector<std::pair<CUfunction,std::array<unsigned,2>>> gs_fns; std::vector<GsArgs*> gs_args; std::vector<void**> gs_argv;
    if(const char* gsc=getenv("GS_BUILD")){
        std::vector<unsigned char> ib; if(!getenv("BUILD_INPUT")||!rd(getenv("BUILD_INPUT"),ib)) return 1;
        int n=atoi(getenv("BUILD_N")); if(n<2||ib.size()<(size_t)n*48){ printf("GS_BUILD: BUILD_N=%d vs %zu input bytes\n",n,ib.size()); return 1; }
        size_t root=(((size_t)0x180+64ull*n+0x7f)&~(size_t)0x7f)+0x80, need=root+0x80ull*n;
        if(need>tn){ printf("GS_BUILD: TLAS region 0x%zx < 0x%zx (pad the host TLAS)\n",tn,need); return 1; }
        CUdeviceptr din; CK(cuMemAlloc(&din,ib.size())); CK(cuMemcpyHtoD(din,ib.data(),ib.size()));
        unsigned nb=(n+1023)/1024; size_t sw=160+6ull*n+12ull*n+4ull*n+256ull*nb+5ull*n+6ull*n+4ull*n+12ull*n+1ull*n+4+8ull*n;   // must match lay() in gs_tlas_build.cu
        CUdeviceptr scr; CK(cuMemAlloc(&scr,sw*4)); CK(cuMemsetD8(scr,0,sw*4));
        CUmodule gm; CK(cuModuleLoad(&gm,gsc));
        GsArgs base{}; base.tlas=tlas; base.tlas_va=tlas; base.blas_ptr=blas+strtoull(getenv("BUILD_BLAS_ROOT")?getenv("BUILD_BLAS_ROOT"):"0x400",0,0);
        base.xf=din; base.scratch=scr; base.n=n; float ob[6]={-1,-1,-1,1,1,1};
        if(getenv("BUILD_OBJBOX")) sscanf(getenv("BUILD_OBJBOX"),"%f,%f,%f,%f,%f,%f",&ob[0],&ob[1],&ob[2],&ob[3],&ob[4],&ob[5]);
        for(int k=0;k<6;k++) base.obox[k]=ob[k];
        int nsm=0; CK(cuDeviceGetAttribute(&nsm,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,dev));
        unsigned g256=(n+255)/256;
        auto add=[&](const char* nm,unsigned g,unsigned b,int pass){ CUfunction f; CK(cuModuleGetFunction(&f,gm,nm)); gs_fns.push_back({f,{g,b}});
            GsArgs* a=new GsArgs(base); a->pass=pass; gs_args.push_back(a); gs_argv.push_back(new void*[1]{a}); return 0; };
        add("gs_reset",1,32,0); add("gs_prep",g256,256,0); add("gs_morton",g256,256,0);
        for(int p=0;p<3;p++){ add("gs_hist",nb,1024,p); add("gs_scatter",nb,1024,p); }       // NPASS in gs_tlas_build.cu
        add("gs_tree",g256,256,0); add("gs_bounds",g256,256,0); add("gs_wide",(unsigned)nsm*(getenv("GS_WIDE_BPS")?atoi(getenv("GS_WIDE_BPS")):8),128,0); add("gs_final",1,32,0);
        printf("GS_BUILD: %s, %d instances, %zu launches, scratch %zu B, root 0x%zx\n",gsc,n,gs_fns.size(),sw*4,root);
    }
    // TRI_BUILD=<cubin>: on-device triangle-BLAS build (bench/gs3dgrt/boxleaf/gs_tri_build.cu) run before every traverse launch
    // like GS_BUILD; it overwrites the BLAS buffer (root at +0x380, leaf blocks after the complets). Env: BUILD_INPUT (N x 9 f32
    // triangles), BUILD_N, TRI_CLEAF (leaf cost scale, 1.0), TRI_MAXLEAF (largest leaf child, 8), BLAS_DUMP_DEV (the device-built
    // BLAS after the first build, its header-declared size). Word 0x37c of the built BLAS is the builder's error code (0 = clean).
    struct TriArgs { unsigned long long blas, blas_va, tris, scratch; int n, pass; float c_leaf; int maxleaf, minleaf; float c_node; unsigned long long cap; };
    if(const char* tc=getenv("TRI_BUILD")){
        std::vector<unsigned char> ib; if(!getenv("BUILD_INPUT")||!rd(getenv("BUILD_INPUT"),ib)) return 1;
        int n=atoi(getenv("BUILD_N")); size_t need=getenv("TRI_ITEMS")?(size_t)n/20*144+240:(size_t)n*36;   // TRI_ITEMS: indexed input (Gaussian vertices + 60 topology indices)
        if(n<2||ib.size()<need){ printf("TRI_BUILD: BUILD_N=%d vs %zu input bytes\n",n,ib.size()); return 1; }
        CUdeviceptr din; CK(cuMemAlloc(&din,ib.size())); CK(cuMemcpyHtoD(din,ib.data(),ib.size()));
        // TRI_ITEMS=<S> (gs_gauss_build.cu): the build's items are runs of S triangles (a Gaussian half or a whole Gaussian), the
        // sort and tree launches are sized by items, and maxleaf carries S. The scratch stays sized per triangle (an upper bound).
        unsigned items=getenv("TRI_ITEMS")?(unsigned)(n/atoi(getenv("TRI_ITEMS"))):(unsigned)n;
        unsigned nb=(n+1023)/1024; size_t ncm=(size_t)n/2+64; size_t nbm=(size_t)n/2+ncm+64; size_t sw=160+256+47ull*n+256ull*nb+20ull*ncm+23ull*nbm+8;   // must match lay() in gs_tri_build.cu
        CUdeviceptr scr; CK(cuMemAlloc(&scr,sw*4)); CK(cuMemsetD8(scr,0,sw*4));
        CUmodule tm; CK(cuModuleLoad(&tm,tc));
        TriArgs base{}; base.blas=blas; base.blas_va=blas; base.tris=din; base.scratch=scr; base.n=n;
        base.c_leaf=getenv("TRI_CLEAF")?(float)atof(getenv("TRI_CLEAF")):1.0f; base.maxleaf=getenv("TRI_MAXLEAF")?atoi(getenv("TRI_MAXLEAF")):8; base.minleaf=getenv("TRI_MINLEAF")?atoi(getenv("TRI_MINLEAF")):4; base.c_node=getenv("TRI_CNODE")?(float)atof(getenv("TRI_CNODE")):1.0f; base.cap=alloc_sz;
        int nsm=0; CK(cuDeviceGetAttribute(&nsm,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,dev));
        if(getenv("TRI_ITEMS")){ base.maxleaf=atoi(getenv("TRI_ITEMS")); nb=(items+1023)/1024; }
        unsigned g256=(items+255)/256;
        auto add=[&](const char* nm,unsigned g,unsigned b,int pass){ CUfunction f; CK(cuModuleGetFunction(&f,tm,nm)); gs_fns.push_back({f,{g,b}});
            TriArgs* a=new TriArgs(base); a->pass=pass; gs_argv.push_back(new void*[1]{a}); return 0; };
        // a build that is not refit later (no TRI_REFIT) skips the refit's block records: tri_prep pass 0x100 (no counts to
        // clear) and tri_pack; with TRI_REFIT the recording packer tri_pack_rec (gs_tri_build.cu)
        const bool trec=getenv("TRI_REFIT")&&atoi(getenv("TRI_REFIT")); const int norec=trec?0:0x100;
        add("tri_reset",1,32,0); add("tri_prep",g256,256,norec); add("tri_morton",g256,256,0);
        for(int p=0;p<3;p++){ add("tri_hist",nb,1024,p); add("tri_scan",256,1024,p); add("tri_scatter",nb,1024,p); }
        add("tri_tree",g256,256,0); add("tri_bounds",g256,256,0); add("tri_wide",(unsigned)nsm*(getenv("GS_WIDE_BPS")?atoi(getenv("GS_WIDE_BPS")):8),128,0);
        { CUfunction fr; const char* pk=trec&&cuModuleGetFunction(&fr,tm,"tri_pack_rec")==CUDA_SUCCESS?"tri_pack_rec":"tri_pack";
          add(pk,(unsigned)(((getenv("TRI_ITEMS")?(size_t)items/2+64:ncm)*32+255)/256),256,0); }   // one warp per possible complet
        { CUfunction fb; if(cuModuleGetFunction(&fb,tm,"tri_blocks")==CUDA_SUCCESS) add("tri_blocks",(unsigned)((n/5+127)/128),128,0); }   // gs_gauss_build: one thread per block
        add("tri_final",1,32,0);
        printf("TRI_BUILD: %s, %d triangles, %zu launches, scratch %zu B, cap 0x%zx\n",tc,n,gs_fns.size(),sw*4,alloc_sz);
    }
    auto gs_launch=[&]()->CUresult{ for(size_t i=0;i<gs_fns.size();i++){ auto& f=gs_fns[i]; CUresult r=cuLaunchKernel(f.first,f.second[0],1,1,f.second[1],1,1,0,0,gs_argv[i],0); if(r) return r; } return CUDA_SUCCESS; };
    if(!gs_fns.empty()){
        CK(gs_launch()); CK(cuCtxSynchronize());
        if(const char* fn=getenv("TLAS_DUMP_FULL")){ std::vector<unsigned char> hb(tn); CK(cuMemcpyDtoH(hb.data(),tlas,tn)); FILE* f=fopen(fn,"wb"); fwrite(hb.data(),1,tn,f); fclose(f); }
        if(getenv("TRI_BUILD")){ unsigned hdr[0x380/4]; CK(cuMemcpyDtoH(hdr,blas,sizeof hdr)); unsigned long long tot; memcpy(&tot,hdr+2,8);
            printf("TRI_BUILD: complets %u, blocks %u, bytes %llu, error %u\n",hdr[0x58/4],hdr[0x68/4],tot,hdr[0x37c/4]);
            if(hdr[0x37c/4]){ printf("TRI_BUILD: builder error %u\n",hdr[0x37c/4]); return 1; }
            if(const char* fn=getenv("BLAS_DUMP_DEV")){ std::vector<unsigned char> hb(tot); CK(cuMemcpyDtoH(hb.data(),blas,tot)); FILE* f=fopen(fn,"wb"); fwrite(hb.data(),1,tot,f); fclose(f); }
            // TRI_REFIT=1: every later build is a refit of this topology from TRI_REFIT_INPUT (moved vertices, same N x 9 layout; else the
            // build input): tri_prep (pass 1), tri_reblock (one warp per block), tri_refit (one warp per complet). ERR 5 = a block no
            // longer fits (a rebuild would be needed). TRI_DUMP_REFIT1 dumps the BLAS after the first refit.
            if(getenv("TRI_REFIT")&&atoi(getenv("TRI_REFIT"))){
                unsigned nc=hdr[0x58/4], nbk=hdr[0x68/4];
                TriArgs rb=*(TriArgs*)gs_argv[0][0];
                if(const char* ri=getenv("TRI_REFIT_INPUT")){ std::vector<unsigned char> rbuf; if(!rd(ri,rbuf)||rbuf.size()<(size_t)rb.n*36){ printf("TRI_REFIT_INPUT unreadable or short\n"); return 1; }
                    CUdeviceptr d2; CK(cuMemAlloc(&d2,rbuf.size())); CK(cuMemcpyHtoD(d2,rbuf.data(),rbuf.size())); rb.tris=d2; }
                CUmodule tm2; CK(cuModuleLoad(&tm2,getenv("TRI_BUILD")));
                gs_fns.clear(); gs_argv.clear();
                auto addr=[&](const char* nm,unsigned g,unsigned b,int pass){ CUfunction f; if(cuModuleGetFunction(&f,tm2,nm)) return 1; gs_fns.push_back({f,{g,b}});
                    TriArgs* a=new TriArgs(rb); a->pass=pass; gs_argv.push_back(new void*[1]{a}); return 0; };
                if(addr("tri_reblock",(nbk*32+255)/256,256,0)||addr("tri_repack",(nc*32+255)/256,256,0)||addr("tri_refit",(nc*32+255)/256,256,0)){ printf("TRI_REFIT: kernels missing\n"); return 1; }
                CK(gs_launch()); CK(cuCtxSynchronize());
                unsigned err=0,nrp=0; CK(cuMemcpyDtoH(&err,((TriArgs*)gs_argv[0][0])->scratch+152*4,4)); CK(cuMemcpyDtoH(&nrp,((TriArgs*)gs_argv[0][0])->scratch+156*4,4));
                printf("TRI_REFIT: %u complets, %u blocks, %zu launches%s, re-packed complets %u, error %u\n",nc,nbk,gs_fns.size(),getenv("TRI_REFIT_INPUT")?" (moved vertices)":"",nrp,err);
                if(const char* fn=getenv("TRI_DUMP_REFIT1")){ std::vector<unsigned char> hb(tot); CK(cuMemcpyDtoH(hb.data(),blas,tot)); FILE* f=fopen(fn,"wb"); fwrite(hb.data(),1,tot,f); fclose(f); }
            } }
        // GS_REFIT=1: every later build is a refit of this topology (gs_prep pass 1, gs_refit_rec, gs_refit), from
        // GS_REFIT_INPUT (moved object->world transforms, same N) if given, else from BUILD_INPUT.
        if(getenv("GS_REFIT") && atoi(getenv("GS_REFIT"))){
            unsigned ncomp=0; CK(cuMemcpyDtoH(&ncomp,tlas+0x58,4));
            GsArgs rb=*gs_args[0];
            if(const char* ri=getenv("GS_REFIT_INPUT")){ std::vector<unsigned char> rbuf; if(!rd(ri,rbuf)||rbuf.size()<(size_t)rb.n*48){ printf("GS_REFIT_INPUT unreadable or short\n"); return 1; }
                CUdeviceptr d2; CK(cuMemAlloc(&d2,rbuf.size())); CK(cuMemcpyHtoD(d2,rbuf.data(),rbuf.size())); rb.xf=d2; }
            CUmodule gm2; CK(cuModuleLoad(&gm2,getenv("GS_BUILD")));
            gs_fns.clear(); gs_argv.clear();
            auto addr=[&](const char* nm,unsigned g,unsigned b,int pass){ CUfunction f; if(cuModuleGetFunction(&f,gm2,nm)) return 1; gs_fns.push_back({f,{g,b}});
                GsArgs* a=new GsArgs(rb); a->pass=pass; gs_args.push_back(a); gs_argv.push_back(new void*[1]{a}); return 0; };
            unsigned g256=(rb.n+255)/256;
            const bool fused=!getenv("GS_REFIT_FUSED")||atoi(getenv("GS_REFIT_FUSED"));   // GS_REFIT_FUSED=0: gs_prep pass 1 + gs_refit (two launches)
            if(fused?addr("gs_refit_fused",(ncomp+3)/4,128,0):(addr("gs_prep",g256,256,1)||addr("gs_refit",(ncomp+3)/4,128,0))){ printf("GS_REFIT: kernels missing\n"); return 1; }
            CK(gs_launch()); CK(cuCtxSynchronize());
            if(const char* fn=getenv("TLAS_DUMP_REFIT1")){ std::vector<unsigned char> hb(tn); CK(cuMemcpyDtoH(hb.data(),tlas,tn)); FILE* f=fopen(fn,"wb"); fwrite(hb.data(),1,tn,f); fclose(f); }   // after the first refit
            printf("GS_REFIT: %u complets, %zu launches%s\n",ncomp,gs_fns.size(),getenv("GS_REFIT_INPUT")?" (moved transforms)":"");
        }
        { unsigned brep=getenv("REP")?atoi(getenv("REP")):1; CUevent b0,b1; cuEventCreate(&b0,0); cuEventCreate(&b1,0); cuEventRecord(b0,0);
          for(unsigned r=0;r<brep;r++) CK(gs_launch());
          cuEventRecord(b1,0); cuEventSynchronize(b1); float bms=0; cuEventElapsedTime(&bms,b0,b1); printf("BUILD_MS=%.5f (rep=%u)\n",bms,brep); }
        if(getenv("GS_PROFILE")){                                  // per-launch GPU time, averaged over REP builds
            size_t L=gs_fns.size(); std::vector<CUevent> ev(L+1); for(auto& e:ev) cuEventCreate(&e,0); std::vector<double> acc(L,0);
            unsigned brep=getenv("REP")?atoi(getenv("REP")):1;
            for(unsigned r=0;r<brep;r++){ cuEventRecord(ev[0],0);
                for(size_t i=0;i<L;i++){ auto& f=gs_fns[i]; CK(cuLaunchKernel(f.first,f.second[0],1,1,f.second[1],1,1,0,0,gs_argv[i],0)); cuEventRecord(ev[i+1],0); }
                cuEventSynchronize(ev[L]); for(size_t i=0;i<L;i++){ float m=0; cuEventElapsedTime(&m,ev[i],ev[i+1]); acc[i]+=m; } }
            const char* nm[]={"reset","prep","morton","hist0","scatter0","hist1","scatter1","hist2","scatter2","tree","bounds","wide","final"};
            const char* nt[]={"reset","prep","morton","hist0","scan0","scatter0","hist1","scan1","scatter1","hist2","scan2","scatter2","tree","bounds","wide","pack","final"}; const char* ntb[]={"pack","blocks","final"};
            const char* nr[]={"prep+rec","refit"}; bool refit=getenv("GS_REFIT")&&atoi(getenv("GS_REFIT")); bool tri=getenv("TRI_BUILD")!=0;
            const char* ntr[]={"reblock","repack","refit"}; bool trefit=tri&&getenv("TRI_REFIT")&&atoi(getenv("TRI_REFIT"));
            for(size_t i=0;i<L;i++) printf("GS_STAGE %-9s %8.1f us\n",refit?(L==1?"refit":nr[i]):trefit?(i<3?ntr[i]:"?"):tri?(i<15?nt[i]:L==18?ntb[i-15]:i<17?nt[i]:"?"):(i<13?nm[i]:"?"),acc[i]/brep*1e3);
        }
        if(const char* fn=getenv("TLAS_DUMP")){ std::vector<unsigned char> hb(tn); CK(cuMemcpyDtoH(hb.data(),tlas,tn)); FILE* f=fopen(fn,"wb"); fwrite(hb.data(),1,tn,f); fclose(f); }
    }
    auto bd_launch=[&]()->CUresult{ if(!gs_fns.empty()) return gs_launch(); return g_bd_fn ? cuLaunchKernel(g_bd_fn,g_bd_grid,1,1,g_bd_block,1,1,0,0,g_bd_args,0) : CUDA_SUCCESS; };
    // SCRATCH_BYTES: opt-in per-launch device scratch buffer (default: none). VA exposed at coreParams[0x100]
    // (= c[0x3][0xc8], a free slot; coreParams is only 0x140 bytes so 0x138 is the LAST 8-byte slot) for the
    // FK_RELOAD path (device FK stores world-rays here, then reloads them). Default (unset) untouched.
    CUdeviceptr scratch=0;
    if(const char* sb=getenv("SCRATCH_BYTES")){
        size_t sbn=strtoull(sb,0,0); if(sbn<512) sbn=512;
        CK(cuMemAlloc(&scratch,sbn));
        std::vector<char> zb(sbn,0); CK(cuMemcpyHtoD(scratch,zb.data(),sbn));
        unsigned long long sv=scratch; CK(cuMemcpyHtoD(cp+0x100,&sv,8));
        unsigned long long rbk=0; cuMemcpyDtoH(&rbk,cp+0x100,8);
        printf("SCRATCH_BYTES: %zu -> scratch_va=0x%llx coreParams[0x100] readback=0x%llx %s\n",
               sbn,sv,rbk,rbk==sv?"OK":"WRITE LOST");
    }
    printf("TLAS=0x%llx BLAS=0x%llx tag=0x%x alloc=0x%zx\n",t,b,tag,alloc_sz);
    printf("launch traverse(as=0x%llx, out) ...\n",as);
    unsigned shmem = getenv("SHMEM") ? (unsigned)strtoul(getenv("SHMEM"),0,0) : 0;  // dynamic shared bytes (3lh rayQuery stack)
    if(shmem){ CK(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,shmem)); printf("SHMEM=0x%x\n",shmem); }
    if(getenv("CARVEOUT")){ int co=atoi(getenv("CARVEOUT")); CK(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,co)); printf("CARVEOUT=%d\n",co); }  // % of L1/shared SRAM as shared
    { unsigned gb=getenv("GRID")?atoi(getenv("GRID")):1, bl=getenv("BLOCK")?atoi(getenv("BLOCK")):1, rep=getenv("REP")?atoi(getenv("REP")):1;
    // PDL=1: programmatic dependent launch of the traverse kernel. The producer kernels (fk_cull_table / ias_build_tlas) call
    // cudaTriggerProgrammaticLaunchCompletion() at their start and the spliced traverse kernel begins with ACQBULK
    // (griddepcontrol.wait), so its launch latency and prologue overlap the producer instead of following it.
    const bool g_pdl = getenv("PDL") && atoi(getenv("PDL"))==1;
    auto tr_launch=[&](unsigned gx,unsigned gyy)->CUresult{
        if(!g_pdl) return cuLaunchKernel(fn,gx,gyy,1,bl,1,1,shmem,0,args,0);
        CUlaunchAttribute at; at.id=CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION; at.value.programmaticStreamSerializationAllowed=1;
        CUlaunchConfig cfg{}; cfg.gridDimX=gx; cfg.gridDimY=gyy; cfg.gridDimZ=1; cfg.blockDimX=bl; cfg.blockDimY=1; cfg.blockDimZ=1;
        cfg.sharedMemBytes=shmem; cfg.hStream=0; cfg.attrs=&at; cfg.numAttrs=1;
        return cuLaunchKernelEx(&cfg,fn,args,0); };
    if(g_pdl) printf("PDL: traverse launched with programmatic stream serialization\n");
      unsigned gy=getenv("GRID_Y")?atoi(getenv("GRID_Y")):1;   // blockIdx.y = pair (or, with FK_CULL, surviving-pair slot)
      if(g_fkcull && !g_persist) gy=g_gy;                        // FK_CULL: exactly the surviving pairs, nothing else is launched
      if(g_persist) printf("PERSIST: fixed grid %u x %u, kernel loops over %u work items\n",gb,bl,g_gy*(unsigned)(getenv("EDGE_PAD")?atoi(getenv("EDGE_PAD"))/256:atoi(getenv("NCH")?getenv("NCH"):"0")));
      if(gy>1) printf("GRID_Y=%u (2-D grid: %u x %u blocks of %u)\n",gy,gb,gy,bl);
      if(gy==0){ printf("FK_CULL: nothing survived the cull; no traverse launch\n"); gy=1; }
      CUevent ev0,ev1; cuEventCreate(&ev0,0); cuEventCreate(&ev1,0);
      // SUBRANGE=<slice>: serialize the RENDER_N rays into ceil(total/slice) sub-launches WITHIN ONE CONTEXT.
      // Each sub-launch processes `slice` rays with gid in [0,slice): we offset the rays base (coreParams[0x138]
      // += base*RECSZ) and the out pointer (out + base*out_stride) so record/output indexing stays correct.
      // This caps CONCURRENT in-flight rays to `slice` (occupancy lever) without any SASS change. REP applies
      // to the whole sweep of sub-launches. RECSZ default 76 (raycast_fk record); override via env RECSZ.
      const char* srenv = getenv("SUBRANGE");
      if(srenv && rays){
          unsigned long long slice = strtoull(srenv,0,0);
          unsigned long long total = getenv("RENDER_N") ? strtoull(getenv("RENDER_N"),0,0) : (unsigned long long)bl*gb;
          unsigned long long recsz = getenv("RECSZ") ? strtoull(getenv("RECSZ"),0,0) : 76ULL;
          unsigned nsub = (unsigned)((total + slice - 1)/slice);
          printf("SUBRANGE: slice=%llu total=%llu nsub=%u recsz=%llu out_stride=%zu\n",slice,total,nsub,recsz,out_stride);
          auto launch_all = [&]() -> int {
              for(unsigned s=0;s<nsub;s++){
                  unsigned long long base = (unsigned long long)s*slice;
                  unsigned long long cnt  = (base+slice<=total)?slice:(total-base);
                  unsigned sgb = (unsigned)((cnt + bl - 1)/bl);
                  unsigned long long rbase = rays + base*recsz;
                  CUresult e1=cuMemcpyHtoD(cp+0x138,&rbase,8); if(e1){const char*es;cuGetErrorString(e1,&es);printf("SUB memcpy err %d %s\n",e1,es);return 1;}
                  CUdeviceptr obase = out + base*out_stride;      void* sargs[]={&as,&obase};
                  CUresult e2=cuLaunchKernel(fn,sgb,1,1,bl,1,1,shmem,0,sargs,0); if(e2){const char*es;cuGetErrorString(e2,&es);printf("SUB launch err %d %s (s=%u sgb=%u)\n",e2,es,s,sgb);return 1;}
              }
              return 0;
          };
          if(launch_all()) return 1; CK(cuCtxSynchronize());  // warm-up (whole sweep)
          cuEventRecord(ev0,0);
          for(unsigned r=0;r<rep;r++) if(launch_all()) return 1;
          cuEventRecord(ev1,0); cuEventSynchronize(ev1);
          float ms=0; cuEventElapsedTime(&ms,ev0,ev1); printf("KERNEL_MS=%.5f (rep=%u)\n",ms,rep);
          // restore rays base for any downstream readback
          unsigned long long rv=rays; CK(cuMemcpyHtoD(cp+0x138,&rv,8));
          CK(cuCtxSynchronize());
      } else {
      CK(bd_launch()); CK(cuLaunchKernel(fn,gb,gy,1,bl,1,1,shmem,0,args,0)); CK(at_launch()); CK(cuCtxSynchronize()); // warm-up
      if(g_at_fn){ CUevent a0,a1; cuEventCreate(&a0,0); cuEventCreate(&a1,0); cuEventRecord(a0,0);
          for(unsigned r=0;r<rep;r++) CK(at_launch());
          cuEventRecord(a1,0); cuEventSynchronize(a1); float ams=0; cuEventElapsedTime(&ams,a0,a1); printf("ATTR_MS=%.5f (rep=%u)\n",ams,rep); }
      // PERQUERY: full per-query wall = {FK table + fused traverse [+ attribution] + SYNC} per iteration (NO cross-query
      // pipelining), matching the artifact's check() which syncs per call. This is the audit-correct end-to-end timing.
      if(getenv("PERQUERY") && (g_fk_fn || g_at_fn || g_persist || g_bd_fn)){
          if(g_fk_fn) CK(fk_launch(g_fk_fn,g_fk_grid,g_fk_blk,g_fk_args));
          CK(bd_launch()); CK(tr_launch(gb,gy)); CK(at_launch()); CK(cuCtxSynchronize()); // warm the pair
          // GRAPH=1 (2026-10-26, persistent path only): the two launches of a query {fk_cull_table, traverse (PDL edge)} are captured
          // once into a CUDA graph and each query is one cuGraphLaunch + sync. The FK kernel's parity argument alternates per
          // launch (it zeroes the other counter), so two graphs are captured, one per parity, and launched alternately.
          CUgraphExec gq[2]={0,0}; CUstream gs=0; unsigned gpar=0;
          // SPIN=1 (with GRAPH=1): a third graph node (flag_bump, from the FK module) increments a host-mapped counter once the
          // traverse is complete; the host spins on it instead of cuCtxSynchronize (measures the sync's own wake-up latency).
          volatile unsigned* spin_h=nullptr; CUdeviceptr spin_d=0; CUfunction flag_fn=0; unsigned spin_n=0;
          const bool g_spin=getenv("SPIN") && atoi(getenv("SPIN"))==1;
          const bool g_graph_bd = g_bd_fn && !g_fk_fn;   // IAS: {ias_tlas_build, traverse}; no parity, one graph
          if(getenv("GRAPH") && atoi(getenv("GRAPH"))==1 && g_persist && (g_fk_fn || g_graph_bd) && !g_at_fn && gs_fns.empty()){
              CK(cuStreamCreate(&gs,CU_STREAM_NON_BLOCKING));
              if(g_spin){ void* hp; CK(cuMemHostAlloc(&hp,64,CU_MEMHOSTALLOC_DEVICEMAP)); spin_h=(volatile unsigned*)hp; *spin_h=0; CK(cuMemHostGetDevicePointer(&spin_d,hp,0));
                          CUmodule fkm; CK(cuModuleLoad(&fkm,getenv("FK_TABLE"))); CK(cuModuleGetFunction(&flag_fn,fkm,"flag_bump")); }
              const unsigned warm_par = g_fk_par ? ((*g_fk_par)&1u) : 0u;   // the parity the warm launch above USED (fk_launch toggles before launching); the capture below overwrites the variable
              for(int par=0;par<(g_graph_bd?1:2);par++){
                  CUgraph g; CK(cuStreamBeginCapture(gs,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
                  if(g_graph_bd) CK(cuLaunchKernel(g_bd_fn,g_bd_grid,1,1,g_bd_block,1,1,0,gs,g_bd_args,0));
                  else { *g_fk_par=par; CK(cuLaunchKernel(g_fk_fn,g_fk_grid,1,1,g_fk_blk,1,1,0,gs,g_fk_args,0)); }
                  if(g_pdl){ CUlaunchAttribute at; at.id=CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION; at.value.programmaticStreamSerializationAllowed=1;
                             CUlaunchConfig cfg{}; cfg.gridDimX=gb; cfg.gridDimY=gy; cfg.gridDimZ=1; cfg.blockDimX=bl; cfg.blockDimY=1; cfg.blockDimZ=1;
                             cfg.sharedMemBytes=shmem; cfg.hStream=gs; cfg.attrs=&at; cfg.numAttrs=1; CK(cuLaunchKernelEx(&cfg,fn,args,0)); }
                  else CK(cuLaunchKernel(fn,gb,gy,1,bl,1,1,shmem,gs,args,0));
                  if(g_spin){ void* fa[1]={&spin_d}; CK(cuLaunchKernel(flag_fn,1,1,1,32,1,1,0,gs,fa,0)); }
                  CK(cuStreamEndCapture(gs,&g)); CK(cuGraphInstantiate(&gq[par],g,0)); CK(cuGraphDestroy(g));
              }
              // continue the parity alternation from the warm-up above: the next launch must use the OTHER parity (the warm FK zeroed
              // that counter). Until 2026-10-26 this read *g_fk_par after the capture loop had overwritten it, so the first graph
              // reused the warm parity half the time: its FK appended a second copy of the pairs and items (benign on ShelfSimple,
              // 506 record slots of 1,024, but it changed the hit-count fingerprint; on DenseShelf 2 x 696 slots overran the
              // record table into the work list and faulted).
              if(g_graph_bd){ gq[1]=gq[0]; gpar=0; } else { gpar=warm_par^1u; *g_fk_par=gpar^1u; }   // keep the host variable consistent for any later fk_launch
              if(g_spin) spin_n=*spin_h;   // (no warm launch: the pair above already warmed the kernels, and an extra launch would change the hit-count fingerprint)
              printf("GRAPH: per-query = one cuGraphLaunch {%s, traverse%s%s} + %s\n",g_graph_bd?"ias_tlas_build":"fk_cull_table",g_pdl?" (PDL edge)":"",g_spin?", flag_bump":"",g_spin?"host spin on the flag":"sync");
          }
          auto p0=std::chrono::high_resolution_clock::now();
          // With FK_CULL the per-query path is {FK+cull kernel -> read back the survivor count (host sync) ->
          // traverse launch sized by it -> sync}: the same shape as the artifact's updateWithMask()+optixLaunch().
          double rb_us=0;
          if(gq[0] && g_spin){ for(unsigned r=0;r<rep;r++){ CK(cuGraphLaunch(gq[gpar],gs)); gpar^=1; spin_n++; while(*spin_h<spin_n){} } if(g_fk_par) *g_fk_par=gpar^1; CK(cuCtxSynchronize()); }
          else if(gq[0]){ for(unsigned r=0;r<rep;r++){ CK(cuGraphLaunch(gq[gpar],gs)); gpar^=1; CK(cuCtxSynchronize());
                              if(getenv("WL_DEBUG") && g_cnt){ unsigned h[8]; CK(cuMemcpyDtoH(h,g_cnt,32)); printf("WL_DEBUG q%u graph%u: cnt0=%u cnt1=%u w2=%u w3=%u items0=%u items1=%u\n",r,gpar^1,h[0],h[1],h[2],h[3],h[4],h[5]); } }
                          if(g_fk_par) *g_fk_par=gpar^1; }
          else
          for(unsigned r=0;r<rep;r++){
              if(g_fk_fn) CK(fk_launch(g_fk_fn,g_fk_grid,g_fk_blk,g_fk_args));
              CK(bd_launch());
              unsigned gyq=gy;
              if(g_fkcull && !g_persist){ auto a0=std::chrono::high_resolution_clock::now(); CK(fk_count(&gyq));
                            rb_us+=std::chrono::duration<double,std::micro>(std::chrono::high_resolution_clock::now()-a0).count(); }
              if(gyq) CK(tr_launch(gb,gyq));
              CK(at_launch());
              CK(cuCtxSynchronize());
              if(getenv("WL_DEBUG") && g_cnt){ unsigned h[8]; CK(cuMemcpyDtoH(h,g_cnt,32)); printf("WL_DEBUG q%u: cnt0=%u cnt1=%u w2=%u w3=%u items0=%u items1=%u\n",r,h[0],h[1],h[2],h[3],h[4],h[5]); }
          }
          auto p1=std::chrono::high_resolution_clock::now();
          printf("PERQUERY_US=%.3f (rep=%u)\n",std::chrono::duration<double,std::micro>(p1-p0).count()/rep,rep);
          if(g_fkcull && !g_persist) printf("PERQUERY_READBACK_US=%.3f (FK+cull kernel wait + 4B count D2H, per query)\n",rb_us/rep);
      }
      auto w0=std::chrono::high_resolution_clock::now();
      cuEventRecord(ev0,0);
      for(unsigned r=0;r<rep;r++){ CK(cuLaunchKernel(fn,gb,gy,1,bl,1,1,shmem,0,args,0)); }
      cuEventRecord(ev1,0); cuEventSynchronize(ev1);
      auto w1=std::chrono::high_resolution_clock::now();
      float ms=0; cuEventElapsedTime(&ms,ev0,ev1); printf("KERNEL_MS=%.5f (rep=%u)\n",ms,rep);
      // STEP_TIMING=1 (with a build kernel): GPU time of back-to-back {build, traverse} steps, no host sync between steps
      if(getenv("STEP_TIMING") && getenv("STREAM_STEP") && g_bd_fn){
          // STREAM_STEP=1: the build (stream A) and the traverse (stream B) of one step run CONCURRENTLY; the traverse spins on a
          // per-env ready flag the builder sets (BUILD_FLAG_OFF: slot offset, pitch BUILD_STRIDE, BUILD_NENV words) that stream A
          // clears before each build. Step r+1's build waits for step r's traverse (it overwrites the structures it reads).
          CUstream sA,sB; int plo,phi; cuCtxGetStreamPriorityRange(&plo,&phi);
          CK(cuStreamCreateWithPriority(&sA,CU_STREAM_NON_BLOCKING,phi)); CK(cuStreamCreateWithPriority(&sB,CU_STREAM_NON_BLOCKING,plo));   // builder first in line
          unsigned long long foff=strtoull(getenv("BUILD_FLAG_OFF"),0,0), fst=strtoull(getenv("BUILD_STRIDE"),0,0); unsigned fne=(unsigned)atoi(getenv("BUILD_NENV"));
          CUevent s0,s1,em,ed; cuEventCreate(&s0,0); cuEventCreate(&s1,0); cuEventCreate(&em,CU_EVENT_DISABLE_TIMING); cuEventCreate(&ed,CU_EVENT_DISABLE_TIMING);
          CK(cuCtxSynchronize()); cuEventRecord(s0,sA);
          for(unsigned r=0;r<rep;r++){
              if(getenv("BUILD_EPOCH_OFF")) CK(cuMemsetD32Async(tlas+strtoull(getenv("BUILD_EPOCH_OFF"),0,0),r+1,1,sA));   // epoch r+1: the builder writes it as each env's flag, the caster waits for it
              else if(!getenv("STREAM_NOMEMSET")) CK(cuMemsetD2D32Async(tlas+foff,fst,0u,1,fne,sA));   // legacy: clear the flags (15 us for 4096 strided words)
              CK(cuEventRecord(em,sA));
              CK(cuLaunchKernel(g_bd_fn,g_bd_grid,1,1,g_bd_block,1,1,0,sA,g_bd_args,0));
              CK(cuStreamWaitEvent(sB,em,0)); CK(cuLaunchKernel(fn,gb,gy,1,bl,1,1,shmem,sB,args,0)); CK(cuEventRecord(ed,sB));
              CK(cuStreamWaitEvent(sA,ed,0)); }
          cuEventRecord(s1,sB); cuEventSynchronize(s1); float sms=0; cuEventElapsedTime(&sms,s0,s1); printf("STEP_MS=%.5f (rep=%u, streamed)\n",sms,rep); CK(cuCtxSynchronize()); }
      else if(getenv("STEP_TIMING") && (g_bd_fn || !gs_fns.empty())){ CUevent s0,s1; cuEventCreate(&s0,0); cuEventCreate(&s1,0); cuEventRecord(s0,0);
          for(unsigned r=0;r<rep;r++){ CK(bd_launch()); CK(cuLaunchKernel(fn,gb,gy,1,bl,1,1,shmem,0,args,0)); }
          cuEventRecord(s1,0); cuEventSynchronize(s1); float sms=0; cuEventElapsedTime(&sms,s0,s1); printf("STEP_MS=%.5f (rep=%u)\n",sms,rep); }
      // WALL_US: host wall around the REP loop incl. per-launch host overhead + final sync (matches the artifact's
      // real_time accounting -- NOT just GPU cuEvent). readback of the 128 verdicts is a separate ~2us (512B DtoH).
      printf("WALL_US=%.3f (rep=%u)\n",std::chrono::duration<double,std::micro>(w1-w0).count()/rep,rep);
      CK(cuCtxSynchronize()); } }
    CUresult sr=cuCtxSynchronize(); const char* ss; cuGetErrorString(sr,&ss);
    printf("sync=%d (%s)\n",sr,sr?ss:"clean");
    if(scratch && getenv("SCRATCH_DUMP")){        // dump the device scratch buffer (device-FK world-rays) to a file
        size_t sbn=strtoull(getenv("SCRATCH_BYTES"),0,0); if(sbn<512) sbn=512;
        std::vector<char> hb(sbn); CK(cuMemcpyDtoH(hb.data(),scratch,sbn));
        FILE* f=fopen(getenv("SCRATCH_DUMP"),"wb"); fwrite(hb.data(),1,sbn,f); fclose(f);
        printf("SCRATCH_DUMP wrote %zu bytes\n",sbn);
    }
    if(g_at_out && getenv("ATTR_OUT")){       // dump the attribution tally (u32 per config)
        std::vector<char> hb(g_at_outsz); CK(cuMemcpyDtoH(hb.data(),g_at_out,g_at_outsz));
        FILE* f=fopen(getenv("ATTR_OUT"),"wb"); if(!f){ printf("cannot write %s\n",getenv("ATTR_OUT")); return 1; } fwrite(hb.data(),1,hb.size(),f); fclose(f);
        printf("ATTR_OUT wrote %zu bytes\n",hb.size());
    }
    if(getenv("RENDER_OUT")){                 // dump the whole per-pixel out buffer to a file (one launch = whole image)
        std::vector<char> hb(outsz); CK(cuMemcpyDtoH(hb.data(),out,outsz));
        FILE* f=fopen(getenv("RENDER_OUT"),"wb"); fwrite(hb.data(),1,outsz,f); fclose(f);
        printf("RENDER_OUT wrote %zu bytes (%zu pixels)\n",outsz,outsz/8);
        return 0;
    }
    if(getenv("HITS_OUT")){                   // dump the whole per-ray hit buffer (RENDER_N*4 bytes) to a file
        std::vector<char> hb(outsz); CK(cuMemcpyDtoH(hb.data(),out,outsz));
        FILE* f=fopen(getenv("HITS_OUT"),"wb"); fwrite(hb.data(),1,outsz,f); fclose(f);
        printf("HITS_OUT wrote %zu bytes (%zu rays)\n",outsz,outsz/out_stride);
        return 0;
    }
    unsigned long long o[64]; CK(cuMemcpyDtoH(o,out,512));
    unsigned* u=(unsigned*)o;
    if(getenv("RAW_OUT")){
        for(int i=0;i<128;i++){
            printf("u[%03d]=%08x%s",i,u[i],(i%4)==3?"\n":" ");
        }
        return 0;
    }
    printf("sentinel(u[124])=0x%x %s\n",u[124],u[124]==0xC0DE1987?"DUMP RAN":"NO DUMP (descent didn't reach closest-hit)");
    printf("dumped R0..R96 at closest-hit:\n");
    for(int i=0;i<97;i++){ printf("R%-2d=%08x ",i,u[i]); if(i%8==7)printf("\n"); }
    printf("\n");
    return 0;
}
