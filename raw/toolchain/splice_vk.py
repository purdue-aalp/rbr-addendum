#!/usr/bin/env python3
# Raw-CUDA TTU kernel MODELED ON THE VULKAN SHADER (not OptiX traversal_mttu).
# Vulkan's minimal TTU op (cubin_00_TTU.bin TLAS pipeline) is SELF-CONTAINED: no coreParams/SBT, just
#   TTUOPEN + MFUSE(0x06) + TTUST[0x0]<-R10:R11 + TTUST[0x280]<-R2:R3(node ptr) + TTUGO + TTULD[0x340/0x350/0x360].
# We feed R2:R3 = BVH base (node ptr) + R10:R11 = ray, run the VERBATIM Vulkan TTU bytes, read the outputs.
import struct, os, sys
def ldcR1(): return 0x0000df00ff017b82,0x000e1e0000000800            # LDC R1,c[0x0][0x37c] (stall15, yield bit clear: usched 31 is undefined)
def fralloc(): return 0xfffffbd001017810,0x001fe20007ffe0ff          # IADD3 R1,R1,-0x430
def ldc64(rd,off): return ((off>>2)<<40)|(0xFF<<24)|(rd<<16)|0x7b82, 0x000e220000000a00
def ldc64_b3(rd,off): return ((off>>2)<<40)|0x00c0000000000000|(0xFF<<24)|(rd<<16)|0x7b82, 0x000e300000000a00  # LDC.64 c[0x3][off] (coreParams bank; byte-exact vs ttu_trav LDC.64 c[0x3][RZ]=0x00c00000ff0a7b82)
def ldc64_wait(rd,off): return ((off>>2)<<40)|(0xFF<<24)|(rd<<16)|0x7b82, 0x000e1e0000000a00   # stall 15, yield bit clear (usched 31 is undefined)
def mov(rd,imm): return ((imm&0xffffffff)<<32)|(rd<<16)|0x7802, 0x000fe20000000f00
def movr(rd,ra): return (ra<<32)|(rd<<16)|0x7202, 0x000fe20000000f00
def iadd3_imm(rd,ra,imm): return ((imm&0xffffffff)<<32)|(ra<<24)|(rd<<16)|0x7810, 0x001fe20007ffe0ff
def iadd64_imm(rd,ra,imm): return ((imm&0xffffffff)<<32)|(ra<<24)|(rd<<16)|0x7835, 0x001fe200078e0200   # IADD.64 Rd:Rd+1 = Ra:Ra+1 + imm (EoSS iadd_64_imm, sz bit 73; nvcc sm_120 IADD.64 R2, R2, 0x80); fixed latency 6
def iadd3_rr(rd,ra,rb): return (rb<<32)|(ra<<24)|(rd<<16)|0x7210, 0x000fe40007ffe0ff   # IADD3 Rd,Ra,Rb,RZ (reg+reg)
def ffma(rd,ra,rb,rc):  # FFMA Rd,Ra,Rb,Rc (verified vs nvdisasm: FFMA R5,R5,R0,R2)
    return (rb<<32)|(ra<<24)|(rd<<16)|0x7223, 0x009fc60000000000 | (rc&0xff)
def mufu_ex2(rd,ra):    # MUFU.EX2 Rd,Ra (2^Ra); fixed-latency on Blackwell (extracted from nvcc __expf)
    return ((ra&0xff)<<32)|((rd&0xff)<<16)|0x7308, 0x000e240000000800
def mufu_rcp(rd,ra):    # MUFU.RCP Rd,Ra (1/Ra, approx ~23-bit, no predicate); func bits 0x1000
    return ((ra&0xff)<<32)|((rd&0xff)<<16)|0x7308, 0x000e240000001000
def mufu_rsq(rd,ra):    # MUFU.RSQ Rd,Ra (1/sqrt(Ra)); func bits 0x1400 (extracted sm_120 rsqrtf)
    return ((ra&0xff)<<32)|((rd&0xff)<<16)|0x7308, 0x000e240000001400
def fmul(rd,ra,rb):     # FMUL Rd,Ra,Rb (extracted: FMUL R7,R4,R4). stall=4 built in (0x004fc8...).
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7220, 0x004fc80000400000
def fmov(rd,imm):       # load a float immediate (MOV Rd, imm) -- alias of mov
    return ((imm&0xffffffff)<<32)|((rd&0xff)<<16)|0x7802, 0x000fe20000000f00
def fadd(rd,ra,rb):     # FADD Rd,Ra,Rb (extracted: FADD R5,R0,R5)
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7221, 0x000fe20000000000
def fadd_imm(rd,ra,fb): # FADD Rd,Ra,imm(float bits) (verified vs nvdisasm: FADD R5,R5,2.5 = 0x4020000005057421)
    return ((fb&0xffffffff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7421, 0x002fca0000000000
def s2r_tid(rd):        # S2R Rd, SR_TID.X (verified: S2R R5,SR_TID.X)
    return (rd<<16)|0x7919, 0x000e220000002100
def s2r_ctaid(rd):      # S2R Rd, SR_CTAID.X (SR index 0x25; extracted sm_120)
    return ((rd&0xff)<<16)|0x7919, 0x000ee20000002500
def s2r_ctaid_y(rd):    # S2R Rd, SR_CTAID.Y (SR index 0x26, same encoding as .X with the SR field bumped; wsb 4)
    return ((rd&0xff)<<16)|0x7919, (0x000ee20000002600 & ~(0x7<<46)) | (0x4<<46)
def i2f(rd,rs):         # I2F.F32.S32 Rd, Rs (int->float; extracted sm_120)
    return ((rs&0xff)<<32)|((rd&0xff)<<16)|0x7245, 0x001fc40000201000
def imad_wide(rd,ra,imm,rc):  # IMAD.WIDE Rd:Rd+1 = Ra*imm + Rc:Rc+1 (IMMEDIATE form; extracted sm_120)
    return ((imm&0xffffffff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7825, 0x002fca00078e0000|(rc&0xff)
def lop3_p0_and(ra,imm):# LOP3.LUT P0,RZ,Ra,imm,RZ,0xc0(AND),!PT -> P0 = (Ra & imm)!=0 (verified: R5,0x20)
    return ((imm&0xffffffff)<<32)|(ra<<24)|(0xff<<16)|0x7812, 0x001fda000780c0ff
def bra(off_bytes, pred_=0x7):  # BRA to (next PC + off_bytes). Field = off>>2, split low8@[16:23] / rest@[34:63]+hi[0:17]. Verified vs nvcc sm_120.
    f=(off_bytes>>2)&((1<<56)-1)
    return 0x947|(pred_<<12)|((f&0xff)<<16)|(((f>>8)&0x3fffffff)<<34), 0x000fea0003800000|((f>>38)&0x3ffff)
def pred(insn, code):   # set predicate-guard field bits[12:15]: 0x7=PT, 0x0=@P0, 0x8=@!P0
    lo,hi=insn; return (lo & ~(0xf<<12))|((code&0xf)<<12), hi
def build_compute(n):
    # the per-iteration "process the candidate" compute. CONSUME=1 => first op reads R18 (the TTU result),
    # creating the real consumed-result dependency the pipeline must hide; rest is a latency chain on R49.
    # FORCE=1 => the REAL heavy-FORCE FMA chain (acc=acc*b+c x n) = the RT-BarnesHut per-hit force, on the SM
    # FMA pipe, to overlap the async TTU traversal (RT unit). Setup R50/R51/R52 then n dependent FFMAs.
    import os as _o
    if _o.environ.get('FORCE'):
        if _o.environ.get('CONSUME'):           # seed the chain from the TTU result R18 (consumed dependency)
            seed=[movr(50,18), mov(51,0x3f800001), mov(52,0x3dcccccd)]
        else:
            seed=[mov(50,0x3f400000), mov(51,0x3f800001), mov(52,0x3dcccccd)]
        return seed + [ffma(50,50,51,52) for _ in range(n)]
    if _o.environ.get('CONSUME'):
        return [iadd3_rr(49,49,18)] + [iadd3_imm(49,49,1) for _ in range(max(0,n-1))]
    return [iadd3_imm(48,48,1) for _ in range(n)]
def lop3_and_imm(rd,ra,imm): return ((imm&0xffffffff)<<32)|(ra<<24)|(rd<<16)|0x7812, 0x000fe200078ec0ff   # LOP3.LUT Rd, Ra, imm, RZ, 0xc0 -> Ra & imm
def s2r_smid(rd): return ((rd&0xff)<<16)|0x7919, 0x000e220000004300   # S2R Rd, SR_VIRTUALSMID (%smid; nvcc sm_120: SR index 0x43, wsb 0)
def lop3_or(rd,ra,imm): return ((imm&0xffffffff)<<32)|(ra<<24)|(rd<<16)|0x7812, 0x000fe200078efcff
def isetp_true(): return 0x000000010000720c,0x001fda0003f05270  # P0 = (R0 != 1), if R0 is zero
def ttust(slot, rb, rc, pred=0x7):
    return ((slot&0xffff)<<40)|((rb&0xff)<<32)|((pred&0xf)<<12)|0x3d1, 0x000fe20000000000|(rc&0xff)
def stg128(ra,rb,off,waitall=False):  # STG.E.128 [Ra:Ra+1 + off] <- Rb..Rb+3 (Rb 4-aligned); size nibble 0xd (nvcc sm_120: 32-bit 0x9, 64-bit 0xb, 128-bit 0xd)
    hi=0x021fe80004100d00
    if waitall: hi=(hi & ~(0x3f<<52))|(0x3f<<52)
    return ((off&0xFFFFFF)<<40)|(rb<<32)|(ra<<24)|0x7386, hi
def stg(ra,rb,off,waitall=False):
    hi=0x021fe80004100b00
    if waitall: hi=(hi & ~(0x3f<<52))|(0x3f<<52)
    return ((off&0xFFFFFF)<<40)|(rb<<32)|(ra<<24)|0x7386, hi
def stg32(ra,rb,off,waitall=False):  # STG.E 32-bit: [Ra:Ra+1 + off] <- Rb (single reg). stg() is 64-bit (size 0x0b); 0x09=32-bit.
    hi=0x021fe80004100900
    if waitall: hi=(hi & ~(0x3f<<52))|(0x3f<<52)
    return ((off&0xFFFFFF)<<40)|(rb<<32)|(ra<<24)|0x7386, hi
def sts32(ra,rb,off=0,waitall=False):  # STS [Ra+off] <- Rb : 32-bit SHARED-MEMORY store (LSU/shared path, NOT MIO/L2).
    # Ra = 32-bit shared-address register (byte offset into the block's shared window), Rb = data, off = imm[23:0].
    # Round-tripped vs nvdisasm SM120 from nvcc: STS [R0], R9 = lo 0x0000000900007388 / hi 0x004fe20000000800;
    # STS [R0+0x14], R9 = lo 0x0000140900007388 (offset field bits[40:63], operand layout == stg32, opcode 0x7388).
    # waitall sets the wait-scoreboard field so the store stalls until all write-sb (incl. the STS producers) drain.
    hi=0x004fe20000000800
    if waitall: hi=(hi & ~(0x3f<<52))|(0x3f<<52)
    return ((off&0xFFFFFF)<<40)|((rb&0xff)<<32)|((ra&0xff)<<24)|0x7388, hi
def ldg32(rd,ra,off=0,wsb=0,stall=1):  # LDG.E.SYS 32-bit: Rd <- [Ra:Ra+1 + off] (non-descriptor, opcode 0x7381)
    # operand-low 0x001e8900: 0x89 = E.SYS + 32-bit size (0x8b=64-bit, 0x8d=128-bit; nvcc-desc 32-bit=0x19).
    # Matches sm_120 knn_trav3lh.bin 32-bit leaf load (@0x13f0 hi=0x0004e200001e8900).
    # Allocates write-scoreboard wsb (0..5); consumer must waitsb(1<<wsb) before using Rd.
    lo=((off&0xffffff)<<40)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7381
    hi=0x001e8900 | ((stall&0xf)<<(106-64)) | (1<<(105-64)) | ((wsb&0x7)<<(110-64)) | (7<<(113-64))
    return lo,hi
def waitsb(mask):  # NOP that waits on scoreboard bitmask (wait field bits[121:116])
    return 0x0000000000007918, (0x000fc00000000000 & ~(0x3f<<(116-64))) | ((mask&0x3f)<<(116-64))
def ldcu64_ur6():  # LDCU.64 UR6, c[0x0][0x358] -- load the driver-populated generic-global descriptor
    # (the base ttu_trav.cubin uses this exact instr for its desc[UR6] LDG/STG; the descriptor is valid
    # in the cuLink'd runner module). Verified vs cuobjdump: byte-exact.
    return 0x00006b00ff0677ac, 0x000eee0008000a00
def redg_add(raddr, rdata, guard=0x7, rdsb=None):  # REDG.E.ADD.STRONG.GPU desc[UR6][Raddr:Raddr+1], Rdata
    # sm_120 global atomic-add (reduction, no return value). desc[UR6] = the descriptor loaded by
    # ldcu64_ur6(). Round-trip verified vs cuobjdump: "REDG.E.ADD.STRONG.GPU desc[UR6][Rn.64], Rm".
    # guard = predicate field bits[12:15]: 0x7=PT (unconditional), 0x0=@P0, 0x8=@!P0.
    # 0x798e already carries PT (0x7) in bits[12:15]; clear it before applying the requested guard.
    lo = ((rdata&0xff)<<32) | ((raddr&0xff)<<24) | ((0x798e & ~(0xf<<12)) | ((guard&0xf)<<12))
    hi = 0x000fe2000c12e106
    if rdsb is not None: hi = (hi & ~(0x7<<49)) | ((rdsb&0x7)<<49)   # read-scoreboard: the LSU reads Rdata/Raddr LATER than issue;
    return lo, hi                                                     # wait on it (waitsb(1<<rdsb)) before overwriting those registers
def isetp_ne(ra, imm):  # ISETP.NE.AND P0, PT, Ra, imm, PT -> P0 = (Ra != imm). Round-trip verified.
    return ((imm&0xffffffff)<<32) | ((ra&0xff)<<24) | 0x780c, 0x004fda0003f05270
def isetp_lt_u32_reg(ra, rb):  # ISETP.LT.U32.AND P0 -> P0 = (Ra < Rb) UNSIGNED (reg-reg).
    # For two NON-NEGATIVE IEEE-754 floats, unsigned bit-compare == float compare -> P0 = (t[Ra] < best_t[Rb]).
    # Decoded vs nvdisasm SM120 (compiled min/lt kernel): opcode 0x720c, hi 0x001fce0003f06070. EMPIRICALLY the
    # HW computes P0 = (reg@bits32 < reg@bits24), so we place Ra@bits32 and Rb@bits24 to get P0 = (Ra < Rb).
    return (ra<<32)|(rb<<24)|0x720c, 0x001fce0003f06070
def isetp_lt_u32(ra, rb, pd=0):  # ISETP.LT.U32.AND Pd, PT, Ra, Rb, PT -> Pd = (Ra < Rb), STRICT, no scoreboard wait.
    # Round-tripped through nvdisasm SM120: "ISETP.LT.U32.AND P0, PT, R36, R37, PT" for isetp_lt_u32(36,37).
    # NOTE: isetp_lt_u32_reg() below is really ISETP.GE.U32 with swapped operands, i.e. P0 = (Ra <= Rb); the
    # persistent loops used it as their bound test and therefore ran one PHANTOM item (index == nitems, a zeroed
    # work-list entry -> pair/config 0, chunk 0 traced once more per launch). Harmless duplicates there; a fault
    # once the entry carried the edge pointer. The loops use this strict form now.
    return (rb<<32)|(ra<<24)|0x720c, 0x000fce0003f01070|((pd&7)<<17)
def isetp_lt_u32_reg_nowait(ra, rb):  # same as isetp_lt_u32_reg but WITHOUT the inherited wait-on-scoreboard-0: the
    # extracted encoding (hi 0x001fce...) stalls until every outstanding sb0 load has returned, which serialises a
    # prefetch issued behind it. Use this one when the predicate must not wait for in-flight loads.
    return (ra<<32)|(rb<<24)|0x720c, 0x000fce0003f06070
def isetp_gt_u32_p1(ra, imm):  # ISETP.GT.U32.AND P1, PT, Ra, imm, PT -> P1 = (Ra > imm) UNSIGNED.
    # For two NON-NEGATIVE IEEE-754 floats, unsigned-int compare of the bit patterns equals the float
    # compare, so this tests hit_t(Ra) > tmax(imm). hi decoded vs nvdisasm SM120: GT + U32 + dest P1.
    return ((imm&0xffffffff)<<32) | ((ra&0xff)<<24) | 0x780c, 0x004fda0003f24070
def lop3_and(rd,ra,imm):  # LOP3.LUT Rd, Ra, imm, RZ, 0xc0(AND), !PT -> Rd = Ra & imm. Decoded vs nvdisasm.
    return ((imm&0xffffffff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7812, 0x000fe200078ec0ff
# ---- float min/max + subtract + sign test for the SM-side segment-vs-box PREFILTER (all round-tripped through
# nvdisasm SM120 against nvcc output; control word 0x000fca = stall 5, no yield, no scoreboards: every op's result
# is safe for the very next instruction, so the sequences below need no NOP padding) ----
def fmnmx(rd,ra,rb,mx):     # FMNMX Rd, Ra, Rb, PT (min) / !PT (max)
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7209, 0x000fca0000000000|(0x07800000 if mx else 0x03800000)
def fmnmx_imm(rd,ra,fb,mx): # FMNMX Rd, Ra, imm(float bits), PT (min) / !PT (max)
    return ((fb&0xffffffff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7809, 0x000fca0000000000|(0x07800000 if mx else 0x03800000)
def fsub(rd,ra,rb):         # FADD Rd, Ra, -Rb
    return ((0x80000000|(rb&0xff))<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7221, 0x000fca0000000000
def fadd5(rd,ra,rb):        # FADD Rd, Ra, Rb (stall 5 variant for dependent chains)
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7221, 0x000fca0000000000
def ffma5(rd,ra,rb,rc):     # FFMA Rd, Ra, Rb, Rc (stall 5, no scoreboard wait)
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7223, 0x000fca0000000000|(rc&0xff)
def lop3_p_and(ra,imm,p,stall=13):   # LOP3.LUT Pp, RZ, Ra, imm, RZ, 0xc0(AND), !PT -> Pp = (Ra & imm)!=0  (p = 0..6)
    # stall 13 (nvcc's choice) covers an IMMEDIATELY dependent predicated instruction; pass stall=1 when the
    # predicate's first consumer is far away. No scoreboard wait (the extracted form waited on sb0).
    return ((imm&0xffffffff)<<32)|((ra&0xff)<<24)|(0xff<<16)|0x7812, (0x000fc0000780c0ff|((p&7)<<17))|((stall&0xf)<<41)
def _st(stall): return 0x000fc00000000000|((stall&0xf)<<41)                      # control word: given stall, no yield, no scoreboards
def nn_cmpl_rewrite(st, valid, cptr):
    """One stop per leaf complet (bench/nn, KI_CMPL): drop the leaf cursor and ALL leading pending leaves of the 0x3c0/0x3d0 state
    (st = lo,hi x head,e1,e2,e3), shift the rest up and give the new head the flag byte 0x80 | 2n (n = entries left); then, if the
    head is the pointer back to the current complet (lo == R[cptr]), set its slot field (hi bits 10-13 = last slot handled) to 11 so
    the unit leaves the complet. Nothing changes where the shift would leave no entry or the stop is not live (R[valid] = 0).
    Temps R106, R107, R112, R116, R117, R123; predicates P3-P6 (call before the issue)."""
    h0,h1,a0,a1,b0,b1,c0,c1=st
    def stl(insn,n): return insn[0],(insn[1]&~(0xf<<41))|((n&0xf)<<41)
    def sel3(rd,m,a,b,stall=2): return ((b&0xff)<<32)|((a&0xff)<<24)|((rd&0xff)<<16)|0x7212, (0x000fc00000000000|((stall&0xf)<<41))|0x78e0000|(0xe4<<8)|(m&0xff)
    L=[stl(shf_r_u32(106,h1,28),5),stl(isetp_ne_s(106,9,pd=6,stall=1),1),stl(isetp_ne_s(a0,0,pd=3,stall=1),1),stl(isetp_ne_s(b0,0,pd=4,stall=1),1),
       stl(isetp_ne_s(c0,0,pd=5,stall=13),13),
       isetp_ne_s(a1,0,pd=3,pin=0xb,stall=1),isetp_ne_s(b1,0,pd=4,pin=0xc,stall=1),isetp_ne_s(c1,0,pd=5,pin=0xd,stall=13),   # local leaf_i
       # s = cur + cur&l1 + cur&l1&l2 + cur&l1&l2&l3 (entries to drop), built with predicated adds
       stl(mov(107,0),5),stl(pred(mov(107,1),0xe),1),stl(pred(mov(112,0),0x7),1),stl(mov(112,0),5),stl(pred(mov(112,1),0x3),5),     # R112 = l1
       stl(pred(mov(112,0),0x6),5),                                                                                                  # l1 &= cur
       stl(mov(116,0),1),stl(pred(mov(116,1),0x4),5),stl(sel3(116,112,116,255),5),                                                   # R116 = l1 & l2 (0/1)
       stl(mov(117,0),1),stl(pred(mov(117,1),0x5),5),stl(sel3(117,116,117,255),5),                                                   # R117 = l1 & l2 & l3
       stl(iadd3_rr(107,107,112),5),stl(iadd3_rr(107,107,116),5),stl(iadd3_rr(107,107,117),5),stl(sel3(107,valid,107,255),5)]     # s (0 where not live)
    # g_k = (s == k) & (entry_k nonzero), k = 1..3 -> P3, P4, P5
    for k,(lo_,hi_) in zip((1,2,3),((a0,a1),(b0,b1),(c0,c1))):
        p=2+k
        L+=[stl(isetp_ne_s(107,k,pd=6,stall=13),13),stl(isetp_ne_s(hi_,0,pd=p,pin=0xe,stall=13),13)]   # P(p) = hi_k != 0 & s == k
    L+=[pred(x,0x3) for x in [stl(movr(h0,a0),1),stl(movr(h1,a1),1),stl(movr(a0,b0),1),stl(movr(a1,b1),1),stl(movr(b0,c0),1),stl(movr(b1,c1),1),stl(mov(c0,0),1),stl(mov(c1,0),5)]]
    L+=[pred(x,0x4) for x in [stl(movr(h0,b0),1),stl(movr(h1,b1),1),stl(movr(a0,c0),1),stl(movr(a1,c1),1),stl(mov(b0,0),1),stl(mov(b1,0),1),stl(mov(c0,0),1),stl(mov(c1,0),5)]]
    L+=[pred(x,0x5) for x in [stl(movr(h0,c0),1),stl(movr(h1,c1),1),stl(mov(a0,0),1),stl(mov(a1,0),1),stl(mov(b0,0),1),stl(mov(b1,0),1),stl(mov(c0,0),1),stl(mov(c1,0),5)]]
    # shifted (P3|P4|P5): head flag byte = 0x80 | 2n, n = nonzero hi among the four entries
    L+=[stl(mov(116,1),1),stl(isetp_ne_s(a1,0,pd=6,stall=13),13),stl(pred(iadd3_imm(116,116,1),0x6),1),stl(isetp_ne_s(b1,0,pd=6,stall=13),13),
        stl(pred(iadd3_imm(116,116,1),0x6),1),stl(isetp_ne_s(c1,0,pd=6,stall=13),13),stl(pred(iadd3_imm(116,116,1),0x6),5),
        stl(imad_imm(116,116,0x02000000,255),5),stl(lop3_or(116,116,0x80000000),5),stl(lop3_and(117,h1,0x00ffffff),5),stl(lop3_or_rr(116,116,117),5)]
    L+=[stl(pred(movr(h1,116),0x3),1),stl(pred(movr(h1,116),0x4),1),stl(pred(movr(h1,116),0x5),5)]
    # exhaust the current complet: head is a pointer (not a cursor) with lo == cptr -> slot field 11
    L+=[stl(xor_rr_g(117,h0,cptr),5),stl(shf_r_u32(106,h1,28),5),                     # Pexh = (lo == cptr) & !cursor & hi != 0 & valid
        stl(isetp_ne_s(117,0,pd=3,stall=13),13),stl(isetp_ne_s(106,9,pd=6,pin=0xb,stall=13),13),   # P6 = !cursor & (lo == cptr)
        stl(isetp_ne_s(h1,0,pd=6,pin=0x6,stall=13),13),stl(isetp_ne_s(valid,0,pd=6,pin=0x6,stall=13),13),
        stl(lop3_and(117,h1,0xffffc3ff),5),stl(lop3_or(117,117,0xb<<10),5),stl(pred(movr(h1,117),0x6),5)]
    return L
def xor_rr_g(rd,a,b,stall=2): return ((b&0xff)<<32)|((a&0xff)<<24)|((rd&0xff)<<16)|0x7212, (0x000fc00000000000|((stall&0xf)<<41))|0x78e0000|(0x3c<<8)|0xff   # LOP3 Rd = a ^ b
def nn_batch_rewrite(st, valid, only='safe'):
    """Leaf-batch state rewrite (bench/nn/skip_probe.py). st = 8 registers (lo, hi) x {head, e1, e2, e3} of the 0x3c0/0x3d0 state as it will be
    fed back; valid = a mask register (all-ones where the stop is a live candidate). When the head is a leaf cursor (hi >> 28 == 9) followed by
    one or two pending leaves {lo 0, hi 0x005008NN: entry = head lo + NN} and then a pointer, the state becomes the pointer(s) with the head's flag
    byte 0x80 | 2n. Returns (instructions, (B1, B2, A1, A2)): masks of the pending leaves the SM must test (R122, R123) and their entry indices
    (R120, R121), masked to 0. Temps R106-107, R118-125; predicates P3-P6 (call before the issue). only: 'safe' (pending pair + pointer, one
    pending + one pointer), 'all' (also one pending + two pointers), 'c2', 'c1n1', 'c1n2' (diagnostics)."""
    h0,h1,a0,a1,b0,b1,c0,c1=st
    def stl(insn,n): return insn[0],(insn[1]&~(0xf<<41))|((n&0xf)<<41)
    def sel3(rd,m,a,b,stall=2): return ((b&0xff)<<32)|((a&0xff)<<24)|((rd&0xff)<<16)|0x7212, (0x000fc00000000000|((stall&0xf)<<41))|0x78e0000|(0xe4<<8)|(m&0xff)   # own control word: some modes rebind _st
    L=[stl(lop3_and(120,a1,0xff),5),stl(iadd3_rr(120,120,h0),1),stl(lop3_and(121,b1,0xff),5),stl(iadd3_rr(121,121,h0),1),
       stl(shf_r_u32(124,h1,28),5),stl(isetp_ne_s(124,9,pd=6,stall=1),1),stl(isetp_ne_s(a0,0,pd=3,stall=1),1),
       stl(isetp_ne_s(b0,0,pd=4,stall=1),1),stl(isetp_ne_s(c0,0,pd=5,stall=13),13),
       isetp_ne_s(a1,0,pd=3,pin=0xb,stall=1),isetp_ne_s(b1,0,pd=4,pin=0xc,stall=1),isetp_ne_s(c1,0,pd=5,pin=0xd,stall=13),
       stl(mov(122,0),1),stl(mov(123,0),1),stl(mov(125,0),5),stl(pred(mov(122,0xffffffff),0x3),1),stl(pred(mov(123,0xffffffff),0x4),1),
       stl(pred(mov(125,0xffffffff),0x5),1),stl(pred(mov(122,0),0x6),5),
       stl(sel3(123,122,123,255),5),stl(sel3(125,123,125,255),5),
       stl(isetp_ne_s(b1,0,pd=3,stall=1),1),stl(isetp_ne_s(c1,0,pd=4,stall=13),13),
       stl(mov(124,0),1),stl(mov(106,0),5),stl(pred(mov(124,0xffffffff),0x3),1),stl(pred(mov(106,0xffffffff),0x4),5),
       stl(sel3(107,124,122,255),5),stl(sel3(118,123,255,107),5),stl(sel3(118,valid,118,255),5),
       stl(sel3(107,106,123,255),5),stl(sel3(119,125,255,107),5),stl(sel3(119,valid,119,255),5),
       stl(mov(124,0x84000000),1),stl(mov(125,0x82000000),5),stl(sel3(107,106,124,125),5)]
    L+={'c2':[stl(mov(118,0),5)], 'c1n1':[stl(mov(119,0),1),stl(sel3(118,106,255,118),5)], 'c1n2':[stl(mov(119,0),1),stl(sel3(118,106,118,255),5)],
        'safe':[stl(sel3(118,106,255,118),5)], 'all':[]}[only]
    L+=[stl(isetp_ne_s(118,0,pd=3,stall=1),1),stl(isetp_ne_s(119,0,pd=4,stall=13),13)]
    L+=[pred(x,0x3) for x in [stl(movr(h0,b0),1),stl(lop3_or_rr(h1,b1,107),1),stl(movr(a0,c0),1),stl(movr(a1,c1),1),stl(mov(b0,0),1),stl(mov(b1,0),1),stl(mov(c0,0),1),stl(mov(c1,0),5)]]
    L+=[pred(x,0x4) for x in [stl(movr(h0,c0),1),stl(lop3_or(h1,c1,0x82000000),1),stl(mov(a0,0),1),stl(mov(a1,0),1),stl(mov(b0,0),1),stl(mov(b1,0),1),stl(mov(c0,0),1),stl(mov(c1,0),5)]]
    L+=[stl(lop3_or_rr(122,118,119),1),stl(movr(123,119),5),stl(sel3(120,122,120,255),5),stl(sel3(121,123,121,255),5)]
    return L
def fmul_s(rd,ra,rb,stall=1):        return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7220, _st(stall)|0x00400000   # FMUL, no scoreboard wait
def fmnmx_s(rd,ra,rb,mx,stall=2):     return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7209, _st(stall)|(0x07800000 if mx else 0x03800000)
def fmnmx_imm_s(rd,ra,fb,mx,stall=2): return ((fb&0xffffffff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7809, _st(stall)|(0x07800000 if mx else 0x03800000)
def fsub_s(rd,ra,rb,stall=2):         return ((0x80000000|(rb&0xff))<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7221, _st(stall)
def fadd_s(rd,ra,rb,stall=2):         return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7221, _st(stall)
def ffma_s(rd,ra,rb,rc,stall=1):      return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7223, _st(stall)|(rc&0xff)   # FFMA, no scoreboard wait
def atomg_add(rd,raddr,rdata,wsb=2):  # ATOMG.E.ADD.STRONG.GPU PT, Rd, desc[UR6][Raddr:Raddr+1], Rdata  (returns the old value on
    # write-scoreboard wsb). Round-tripped vs nvdisasm SM120 (nvcc atomicAdd): lo 0x80000007020309a8 / hi 0x004ea200081ef104 (UR4);
    # bit 63 of lo is part of the encoding. Rdata is read ASYNCHRONOUSLY: keep it in a register that never changes (ONE).
    return (1<<63)|((rdata&0xff)<<32)|((raddr&0xff)<<24)|((rd&0xff)<<16)|0x79a8, (0x000ea200081ef106 & ~(0x7<<46))|((wsb&7)<<46)
def shfl_idx0(rd,ra,wsb=0):   # SHFL.IDX PT, Rd, Ra, RZ, 0x1f -> every lane gets lane 0's Ra (write-scoreboard wsb). Verified vs nvdisasm.
    return (0x1f<<40)|(0xff<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7589, (0x000e2200000e0000 & ~(0x7<<46))|((wsb&7)<<46)
# ---- shared memory on sm_120 is addressed as [R + UR4] with UR4 = (SR_CgaCtaId << 24) + 0x400, exactly as nvcc emits it
#      (S2UR / UMOV / ULEA below, all extracted). A plain offset (UR63) reads somewhere else: garbage items, misaligned faults. ----
S2UR_UR5_CGA=(0x00000000000579c3,0x000e620000008800)     # S2UR UR5, SR_CgaCtaId   (write-scoreboard 1)
UMOV_UR4_400=(0x0000040000047882,0x000fe20000000000)     # UMOV UR4, 0x400
ULEA_UR4=(0x0000000405047291,0x002fe2000f8ec0ff)         # ULEA UR4, UR5, UR4, 0x18  (waits scoreboard 1)
def sts32_ur4(ra,rb):            # STS [Ra+UR4], Rb  (extracted: STS [R0+UR4], RZ = 0x000000ff00007988 / 0x0009e20008000804; read-barrier cleared)
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|0x7988, 0x000fe20008000804
def atoms_add(rd,ra,rb,wsb=2):  # ATOMS.ADD Rd, [Ra+UR4], Rb: SHARED-memory atomic add with return (write-scoreboard wsb). Extracted sm_120:
    # ATOMS.ADD R6,[R6+UR4],R7 = 0x000000070606798c / 0x008e620008000004 (wait mask cleared).
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x798c, (0x000e220008000004 & ~(0x7<<46))|((wsb&7)<<46)
def imad_rrr(rd,ra,rb,rc):  # IMAD Rd, Ra, Rb, Rc (all registers, stall 5). Extracted sm_120: IMAD R9,R8,R9,R10 = 0x0000000908097224 / 0x000fca00078e020a
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7224, 0x000fca00078e0200|(rc&0xff)
ACQBULK=(0x000000000000782e,0x000fcc0000000000)   # griddepcontrol.wait (programmatic dependent launch): block here until the preceding
                                                   # kernel in the stream has completed and flushed; a no-op without the launch attribute. Extracted sm_120.
PREEXIT=(0x000000000000782d,0x000fe20000000000)    # griddepcontrol.launch_dependents (lets the next kernel's blocks launch early). Extracted sm_120.
def shf_r_u32(rd,rc,imm):  # SHF.R.U32.HI Rd, RZ, imm, Rc -> Rd = Rc >> imm (logical). Extracted sm_120: 0x00000005ff007819 / 0x000fe20000011609
    return ((imm&0xff)<<32)|(0xff<<24)|((rd&0xff)<<16)|0x7819, 0x000fe20000011600|(rc&0xff)
BAR_SYNC0=(0x0000000000007b1d,0x000fec0000010000)
# ---- encoders for the traverse-side work ordering (WL_ORDER; all round-tripped through nvdisasm SM120) ----
def s2r_ltmask(rd): return ((rd&0xff)<<16)|0x7919, 0x000e220000003900                         # S2R Rd, SR_LTMASK (lanes below this one; wsb 1)
def shf_l_w_u32(rd,ra,rb): return (rb<<32)|(ra<<24)|(rd<<16)|0x7219, 0x000fc80000000eff        # SHF.L.W.U32 Rd, Ra, Rb, RZ -> Ra << (Rb & 31)
def lop3_p_and_rr(ra,rb,pd): return (rb<<32)|(ra<<24)|(0xff<<16)|0x7212, 0x000fca000780c0ff|((pd&7)<<17)   # LOP3.LUT Pd, RZ, Ra, Rb, RZ, 0xc0 -> Pd = (Ra & Rb) != 0
def vote_any_r(rd,p): return ((rd&0xff)<<16)|0x7806, 0x000fe200000e0100|((p&7)<<23)             # VOTE.ANY Rd, PT, Pp -> ballot mask of Pp
def popc(rd,ra,wsb=1): return (ra<<32)|(rd<<16)|0x7309, (0x000fe20000000000 & ~(7<<46))|((wsb&7)<<46)   # POPC Rd, Ra (variable latency: write scoreboard, field bits 46-48)
def lop3_or_rr(rd,ra,rb): return (rb<<32)|(ra<<24)|(rd<<16)|0x7212, 0x000fe200078efcff         # LOP3.LUT Rd, Ra, Rb, RZ, 0xfc -> Ra | Rb
def lop3_and_rr(rd,ra,rb): return (rb<<32)|(ra<<24)|(rd<<16)|0x7212, 0x000fe200078ec0ff         # LOP3.LUT Rd, Ra, Rb, RZ, 0xc0 -> Ra & Rb
def lop3_not(rd,rb): return (rb<<32)|(0xff<<24)|(rd<<16)|0x7212, 0x000fe200078e33ff              # LOP3.LUT Rd, RZ, Rb, RZ, 0x33 -> ~Rb
def imad_imm(rd,ra,imm,rc): return ((imm&0xffffffff)<<32)|(ra<<24)|(rd<<16)|0x7824, 0x000fca00078e0200|(rc&0xff)   # IMAD Rd, Ra, imm, Rc (32-bit; stall 5)
def lds32_ur4(rd,ra,imm,wsb=1): return ((imm&0xffffff)<<40)|(4<<32)|(ra<<24)|(rd<<16)|0x7984, (0x000fe20008000800 & ~(7<<46))|((wsb&7)<<46)   # LDS Rd, [Ra+UR4+imm] (write scoreboard wsb)
def sts32_ur4_off(ra,rb,imm,rdsb=2): return ((imm&0xffffff)<<40)|((rb&0xff)<<32)|(ra<<24)|0x7988, (0x000fe20008000804 & ~(7<<49))|((rdsb&7)<<49)   # STS [Ra+UR4+imm], Rb (operands read after issue: read scoreboard rdsb)
def isetp_lt_u32_pin(ra,rb,pd,pin): return (rb<<32)|(ra<<24)|0x720c, (0x000fce0003f01070 & ~(0xf<<23))|((pin&0xf)<<23)|((pd&7)<<17)   # ISETP.LT.U32.AND Pd, PT, Ra, Rb, Pin (8|p = !Pp)
# ---- TMA 1-D bulk copy + mbarrier (BULK=1 prefetch; all taken verbatim from nvcc sm_120 output and the EoSS SM120 tables) ----
def ublkcp(urdst,ursrc,ursz): return ((urdst&0xff)<<32)|((ursrc&0xff)<<24)|0x73ba, 0x0013d80008000200|(ursz&0xff)   # UBLKCP.S.G [URdst:+1 = {smem dst, mbarrier}], [URsrc.64 global], URsz = size in 16-BYTE units (uniform datapath; read scoreboard 1, stall 12)
def syncs_arrive_tx(urm,rtx): return ((rtx&0xff)<<32)|(0xff<<24)|(0xff<<16)|0x79a7, 0x0001e60008000000|(urm&0xff)   # SYNCS.ARRIVE.TRANS64 RZ, [RZ+URm], Rtx: mbarrier arrive (count 1) + expect Rtx transaction bytes (rdsb 0)
def syncs_trywait(pu,urm,rpar): return ((rpar&0xff)<<32)|(0xff<<24)|0x75a7, (0x000e2600080011ff & ~(0xff|(7<<17)))|(urm&0xff)|((pu&7)<<17)   # SYNCS.PHASECHK.TRANS64.TRYWAIT Pu, [RZ+URm], Rparity (wsb 0)
def syncs_exch64(ura,urb): return ((urb&0xff)<<32)|((ura&0xff)<<24)|(0xff<<16)|0x75b2, 0x0000640008000100   # SYNCS.EXCH.64 URZ, [URa], URb:URb+1 (mbarrier init = store of the state word; wsb 1, rdsb 0)
def r2ur(ur,ra): return ((ra&0xff)<<24)|((ur&0xff)<<16)|0x72ca, 0x000fe200000e0000                           # R2UR URd, Ra (warp-uniform value)
def mov_r_ur(rd,ur): return ((ur&0xff)<<32)|((rd&0xff)<<16)|0x7c02, 0x000fe20008000f00                       # MOV Rd, URa
def umov(ur,imm): return ((imm&0xffffffff)<<32)|((ur&0xff)<<16)|0x7882, 0x000fe20000000000                   # UMOV URd, imm
def lop3_xor_imm(rd,ra,imm): return ((imm&0xffffffff)<<32)|(ra<<24)|(rd<<16)|0x7812, 0x000fe200078e3cff      # LOP3.LUT Rd, Ra, imm, RZ, 0x3c -> Ra ^ imm
def fence_view_async(wsb=1): return 0x00000000000073c6, (0x000fe20000000000 & ~(7<<46))|((wsb&7)<<46)   # FENCE.VIEW.ASYNC.S = fence.proxy.async.shared::cta: VARIABLE latency (nvcc gives it a write scoreboard and waits on it)
MEMBAR_ALL_CTA=(0x0000000000007992,0x000fec0000008000)       # MEMBAR.ALL.CTA (nvcc emits it between mbarrier init and the second fence)
def ldgsts128(rs,rg,soff=0,goff=0,rdsb=1): return ((soff&0xfffff)<<44)|((goff&0xfff)<<32)|((rg&0xff)<<24)|((rs&0xff)<<16)|0x7fae, (0x0083e2000b981806 & ~(0x3f<<52) & ~(7<<49)) | ((rdsb&7)<<49)   # LDGSTS.E.BYPASS.128 [Rs+soff], desc[UR6][Rg.64+goff]: 16-B cp.async per lane into shared (Rs = FULL shared-window address); registers read later (rdsb)
LDGDEPBAR=(0x00000000000079af,0x000e220000000000)   # commit the LDGSTS group; completion counted on scoreboard 0
DEPBAR_SB0=(0x000080000000791a,0x000fc80000000000)  # DEPBAR.LE SB0, 0: all committed groups landed
def shfl_up(rd,ra,delta,pu=7,wsb=4): return (1<<58)|((delta&0x1f)<<53)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7f89, ((0x000e2200000e0000 & ~(0x7<<46) & ~(7<<17))|((wsb&7)<<46)|((pu&7)<<17))   # SHFL.UP Pu, Rd, Ra, delta, 0 (Pu = lane >= delta)
def shfl_idx(rd,ra,rb,wsb=4): return (0x1f<<40)|((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7589, (0x000e2200000e0000 & ~(0x7<<46))|((wsb&7)<<46)   # SHFL.IDX PT, Rd, Ra, Rb(lane), 0x1f
DEPBAR_SB0_1=(0x000080400000791a,0x000fc80000000000)   # DEPBAR.LE SB0, 1: all but the newest committed group landed
def bssy(b,off): return 0x7945|((b&0xf)<<16)|(((off>>2)&0x3fffffff)<<34), 0x000fe20003800200   # BSSY.RECONVERGENT Bb, next_pc+off (convergence barrier for a divergent region)
def bsync(b): return 0x7941|((b&0xf)<<16), 0x000fea0003800200                                       # BSYNC.RECONVERGENT Bb
def cs2r_clklo(rd): return ((rd&0xff)<<16)|0x7805, 0x000fe20000005000   # CS2R.32 Rd, SR_CLOCKLO (SM cycle counter; EoSS cs2r_: SR index 80 at bits 79_72)
def cs2r_gtlo(rd): return ((rd&0xff)<<16)|0x7805, 0x000fe20000005200   # CS2R.32 Rd, SR_GLOBALTIMERLO (extracted sm_120; ns timer shared by all SMs)   # BAR.SYNC.DEFER_BLOCKING 0x0 (__syncthreads), extracted sm_120
def isetp_ne_s(ra, imm, pd=0, stall=5, pin=7):  # ISETP.NE.AND Pd, PT, Ra, imm, Pin  (Pin: 7=PT, p=Pp, 8|p=!Pp); stall selectable, no waits.
    # Verified vs nvdisasm: isetp_ne_s(18,-1,0,5,pin=9) = "ISETP.NE.AND P0, PT, R18, -0x1, !P1".
    return ((imm&0xffffffff)<<32)|((ra&0xff)<<24)|0x780c, ((0x000fc00003f05270 & ~(0xf<<23))|((pin&0xf)<<23)|((pd&7)<<17))|((stall&0xf)<<41)
def isetp_ne_p(ra, imm, pd):  # ISETP.NE.AND Pd, PT, Ra, imm, PT (predicate destination selectable; stall 13)
    return ((imm&0xffffffff)<<32)|((ra&0xff)<<24)|0x780c, 0x000fda0003f05270|((pd&7)<<17)
def _f32bits(x): return struct.unpack('<I',struct.pack('<f',float(x)))[0]
def prefilter_boxes_imm(o,d,boxes,E,SLO,SHI,A,B,M):
    """P1 = the segment o..o+d PROVABLY misses every box (conservative segment-AABB vs box-AABB test; boxes baked as
    immediates, already grown by the caller's epsilon). o,d: 3 regs each; E,SLO,SHI,A,B,M: 3 scratch regs each (M also
    holds the final score). score = max_b min_axis( min(shi,hi_b) - max(slo,lo_b) ); miss <=> score < 0 <=> sign bit.
    The three axes are independent, so every dependent step sits >=3 instructions (>=6 cycles at stall 2) after its
    producers; the two cross-axis reductions use stall 4. Measured: the 'wait' stall share of the loop was 46% with the
    earlier stall-5-everywhere version."""
    assert len(boxes)<=3
    s=[fadd_s(E[a],o[a],d[a]) for a in range(3)]                                           # far endpoint
    s+=[fmnmx_s(SLO[a],o[a],E[a],0) for a in range(3)]+[fmnmx_s(SHI[a],o[a],E[a],1) for a in range(3)]
    for bi,(lo,hi) in enumerate(boxes):
        s+=[fmnmx_imm_s(A[a],SHI[a],_f32bits(hi[a]),0) for a in range(3)]                 # min(shi, hi_b)
        s+=[fmnmx_imm_s(B[a],SLO[a],_f32bits(lo[a]),1) for a in range(3)]                 # max(slo, lo_b)
        s+=[fsub_s(A[0],A[0],B[0]), fsub_s(A[1],A[1],B[1]), fsub_s(A[2],A[2],B[2],stall=5)]   # per-axis overlap
        s+=[fmnmx_s(M[bi],A[0],A[1],0,stall=5), fmnmx_s(M[bi],M[bi],A[2],0,stall=2)]       # min over axes (A1 +7, M +5, A2 +10 cycles)
    if len(boxes)>1: s+=[fmnmx_s(M[0],M[0],M[1],1,stall=5)]
    if len(boxes)>2: s+=[fmnmx_s(M[0],M[0],M[2],1,stall=5)]
    else: s[-1]=(s[-1][0], _st(5)|(s[-1][1]&0xffffffff))                                   # single/double box: M[0] settles before the LOP3
    if os.environ.get('PF_FORCE_MISS')=='1': s+=[mov(M[0],0xbf800000),NOP,NOP,NOP,NOP,NOP]  # diagnostic: every lane "misses"
    return s+[lop3_p_and(M[0],0x80000000,1,stall=1)]                                       # P1 consumed much later (block guard)
def hmnmx2_s(rd,ra,rb,mx,stall=2,swzb=0):   # HMNMX2 Rd, Ra, Rb[.H0_H0|.H1_H1], PT (min) / !PT (max); swzb: 0 H1_H0, 2 H0_H0, 3 H1_H1 (EoSS hsel 61_60); nvcc sm_120 0x...7240
    return ((swzb&3)<<60)|((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7240, _st(stall)|(0x07800000 if mx else 0x03800000)
def hadd2_s(rd,ra,rb,stall=2):               # HADD2 Rd, Ra, Rb (fp16x2, no FTZ; nvcc sm_120 0x...7230)
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7230, _st(stall)
def f2fp_pack_s(rd,ra,rb,rnd=0,stall=2):     # F2FP.F16.F32.PACK_AB Rd = {hi: f16(Ra), lo: f16(Rb)}; rnd 0 RN, 2 RP, 3 RZ (EoSS rndMode 81_79; nvcc sm_120 0x...723e, Rc = RZ)
    return ((rb&0xff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x723e, _st(stall)|0xff|((rnd&7)<<15)   # rndMode at bits 81_79 = hi bits 17_15 (a first build put RP at bit 81: ignored, rounded to nearest)
def lds64_ur4(rd,ra,imm,wsb=1): return ((imm&0xffffff)<<40)|(4<<32)|(ra<<24)|(rd<<16)|0x7984, (0x000fe20008000a00 & ~(7<<46))|((wsb&7)<<46)   # LDS.64 Rd:Rd+1, [Ra+UR4+imm] (nvcc sm_120: size field 0xa00)
def sts128_ur4_off(ra,rb,imm,rdsb=2): return ((imm&0xffffff)<<40)|((rb&0xff)<<32)|(ra<<24)|0x7988, (0x000fe20008000c04 & ~(7<<49))|((rdsb&7)<<49)   # STS.128 [Ra+UR4+imm], Rb..Rb+3 (size field 0xc00)
def ldg128_s(rd,ra,off=0,wsb=0,stall=1):
    lo,hi=ldg32(rd,ra,off,wsb,stall); return lo,(hi&~0xff00)|0x8d00                        # LDG.E.128 Rd..Rd+3 <- [Ra:Ra+1 + off]
def shf_s32_hi(rd,rc,stall=2): return (0x1f<<32)|(0xff<<24)|((rd&0xff)<<16)|0x7819, _st(stall)|0x11400|(rc&0xff)   # SHF.R.S32.HI Rd, RZ, 31, Rc (sign mask; nvcc sm_120)
def prefilter_root_imm(o,d,kids,noff,E,SLO,SHI,A,B,CNT,OFF,MX,SGN,Z,dbg=None,d2=None):
    """PF_ROOT (RAY, 2026-10-25): the root complet's child boxes baked as immediates instead of the obstacle boxes. For the
    segment o..o+d: P1 = it overlaps NO child box (the unit would test the same boxes and miss: the lane skips the macro);
    OFF = noff + the byte offset of the one INTERNAL child it overlaps when it overlaps exactly one child and no leaf child
    (the walk starts there: no triangle outside that subtree can be hit), else noff (the root). kids = [(lo, hi, leaf, off)],
    boxes already grown by the caller's epsilon. Per box: score = min_axis(min(shi,hi)-max(slo,lo)) (as prefilter_boxes_imm),
    miss <=> sign bit; SGN = score >> 31 (1 = miss) is summed per kind and weighted into OFF. Scratch: E (dead after the
    endpoint), A, B per box; CNT = (internal misses, leaf misses); MX = running max score (P1); Z = temp. Cross-pipe
    reads (FMNMX -> SHF, SHF -> IADD3/IMAD, IADD3 -> IMAD.WIDE in the caller) keep 5 cycles (rule 1)."""
    def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)
    nint=sum(1 for k in kids if not k[2]); nleaf=len(kids)-nint
    s=[fadd_s(E[a],o[a],d[a]) for a in range(3)]                                           # far endpoint
    s+=[fmnmx_s(SLO[a],o[a],E[a],0) for a in range(3)]+[fmnmx_s(SHI[a],o[a],E[a],1) for a in range(3)]
    s+=[_stl(mov(CNT[0],0),1), _stl(mov(CNT[1],0),1), _stl(mov(OFF,0),1), _stl(mov(MX,0xff800000),int(os.environ.get('PF_ROOT_LAT_MOV','6')))]   # -inf
    # Every read of an FMNMX, FADD or SHF result waits >= 6 cycles. A first version read FMNMX results after 4-5 (the checker's
    # 4/5 model, 0 findings) and lost 0.1-1.4% of the hits, differently in every run: whole warps had one box's score stale.
    L6=int(os.environ.get('PF_ROOT_LAT','6'))
    LF,LM,LS=(int(os.environ.get(k,L6)) for k in ('PF_ROOT_LAT_FADD','PF_ROOT_LAT_MNMX','PF_ROOT_LAT_SHF'))   # FMNMX -> FADD / FMNMX / SHF spacing (tests)
    for (lo,hi,leaf,off) in kids:
        s+=[fmnmx_imm_s(A[a],SHI[a],_f32bits(hi[a]),0,stall=1) for a in range(3)]        # min(shi, hi_b)
        s+=[fmnmx_imm_s(B[a],SLO[a],_f32bits(lo[a]),1,stall=(LF-4,2,2)[a]) for a in range(3)]   # max(slo, lo_b); B0 is LF cycles old at its FSUB
        s+=[fsub_s(A[0],A[0],B[0],stall=LF-4), fsub_s(A[1],A[1],B[1],stall=2), fsub_s(A[2],A[2],B[2],stall=int(os.environ.get('PF_ROOT_LAT_FADD_MNMX',L6))-2)]   # B1 LF, B2 LF cycles old; A1 is read by the first FMNMX (FADD -> FMNMX) PF_ROOT_LAT_FADD_MNMX cycles later
        s+=[fmnmx_s(A[0],A[0],A[1],0,stall=LM), fmnmx_s(A[0],A[0],A[2],0,stall=LS)]         # score; the second FMNMX reads the first LM cycles later
        s+=[_stl(shf_r_u32(SGN,A[0],31),int(os.environ.get('PF_ROOT_LAT_SHF2',L6))), fmnmx_s(MX,MX,A[0],1,stall=1)]   # SGN = miss (1), read LS cycles after the score ; MX = max score
        s+=[_stl(iadd3_rr(CNT[1] if leaf else CNT[0],CNT[1] if leaf else CNT[0],SGN),1)]
        if not leaf: s+=[_stl(imad_imm(OFF,SGN,(-off)&0xffffffff,OFF),1)]                  # OFF += off * hit (= off - off*miss, constant folded below)
    LT=int(os.environ.get('PF_ROOT_LAT_TAIL',L6))                                           # integer tail spacing (test)
    s[-1]=_stl(s[-1],LT)
    sum_off=sum(k[3] for k in kids if not k[2])
    # start allowed <=> internal misses == nint-1 and leaf misses == nleaf  <=>  Z = (CNT0 ^ (nint-1)) | (CNT1 ^ nleaf) == 0
    s+=[_stl(lop3_xor_imm(CNT[0],CNT[0],nint-1),2), _stl(lop3_xor_imm(CNT[1],CNT[1],nleaf),LT), _stl(lop3_or_rr(Z,CNT[0],CNT[1]),LT)]
    s+=[_stl(iadd3_imm(Z,Z,-1),LT), shf_s32_hi(Z,Z,stall=LT)]                               # Z = -1 (all ones) iff allowed, else 0
    s+=[_stl(iadd3_imm(OFF,OFF,sum_off),LT), _stl(lop3_and_rr(OFF,OFF,Z),LT)]                 # OFF = allowed ? child offset : 0 (slot-relative)
    if d2 and len(d2)>4 and d2[4]: s+=[_stl(imad_imm(d2[0],OFF,0 if os.environ.get('PF_D2_FIXSLOT')=='1' else d2[3],255),LT)]   # PF_D2_SHARED: TADR = mult * (0x80 * slot), a shared-memory offset (the table starts at shared 0)
    elif d2: s+=[_stl(imad_wide(d2[0],OFF,0 if os.environ.get('PF_D2_FIXSLOT')=='1' else d2[3],d2[1]),LT), _stl(iadd64_imm(d2[0],d2[0],d2[2]),4)]   # PF_D2 (global table): &table[slot] = AS + d2off + mult * (0x80 * slot) (mult 2: 256-B fp16 entries, 3: 384-B fp32); IADD.64 (latency 6) -> the first table LDG two instructions later
    s+=[_stl(iadd3_imm(OFF,OFF,noff),1)]                                                    # OFF = noff + that
    if os.environ.get('PF_ROOT_NOSTART')=='1': s+=[_stl(mov(OFF,noff),5)]                   # bisection: every walk from the root
    if os.environ.get('PF_ROOT_NOSKIP')=='1': s+=[_stl(mov(MX,0x3f800000),5)]               # bisection: no lane skips
    for _k,_r in (('PF_HALF_LANES',61),('PF_HALF_ITEMS',56)):                                # diagnostics (results meaningless): odd lanes / odd items forced to miss -> unit cost per lane vs per warp issue
        if os.environ.get(_k)=='1': s+=[_stl(lop3_and(Z,_r,1),6), _stl(imad_imm(Z,Z,0x80000000,255),6), _stl(lop3_or_rr(MX,MX,Z),6)]
    if os.environ.get('PF_FORCE_MISS')=='1': s+=[mov(MX,0xbf800000),NOP,NOP,NOP,NOP,NOP]   # diagnostic: every lane "misses"
    return s+[lop3_p_and(MX,0x80000000,1,stall=1)]                                       # P1 consumed much later (block guard)
def ldg64(rd,ra,off=0,wsb=0,stall=1):
    lo,hi=ldg32(rd,ra,off,wsb,stall); return lo,(hi&~0xff00)|0x8b00                        # LDG.E.64 Rd:Rd+1 <- [Ra:Ra+1 + off] (size 0x8b)
def prefilter_d2(TADR,BUF,SLO,SHI,M2,MX,nbox=12):
    """PF_D2 (RAY, 2026-10-25): the segment box against the 12 child boxes of the lane's START complet, streamed from a table
    (prefilter_root_imm computed TADR = &table[slot]; 24 B per box = lo.x lo.y hi.x hi.y lo.z hi.z, grown by the host's
    epsilon; an empty child slot holds lo = +FLT_MAX, hi = -FLT_MAX; the root's entry holds the root's own children, so a lane
    that starts at the root recomputes the root test and is never newly skipped). The unit's walk from the start complet
    tests these same boxes first, so a segment box overlapping none of them cannot hit: MX = min(MX, max over the boxes),
    P1 = sign(MX). Two 6-register buffers BUF[0], BUF[1] = (l0,l1, h0,h1, l2,h2) as three aligned pairs; box k+1 is in flight
    while box k computes, box k+2's pairs are loaded as box k frees them. In place: l <- max(SLO,l), h <- min(SHI,h),
    l <- h - l, score = min(l0,l1,l2), M2 = max(M2, score). Every read of an FMNMX / FADD result waits 6 cycles (the PF_ROOT
    lesson: 4-5 lose hits). The LDG.64s of buffer j use scoreboard 1+j."""
    def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)
    _noload=os.environ.get('PF_D2_NOLOAD')=='1'                                              # diagnostic: an all-space box from MOVs instead of the table (exact; ALU cost only)
    def ld(k,pair):   # pair 0 = (l0,l1) @+0, 1 = (h0,h1) @+8, 2 = (l2,h2) @+16 of box k, into buffer k&1
        b=BUF[k&1]
        if _noload: return [_stl(mov(b[2*pair],0x7f7fffff if pair==1 else 0xff7fffff),1), _stl(mov(b[2*pair+1],0xff7fffff if pair==0 else 0x7f7fffff),1)]   # lo = -FLT_MAX, hi = +FLT_MAX
        _l=ldg64(b[2*pair],TADR,24*k+8*pair,wsb=1+(k&1))
        if os.environ.get('PF_D2_LDCOP'): _c=int(os.environ['PF_D2_LDCOP']); _l=(_l[0],(_l[1]&~(7<<20))|((_c&7)<<20))   # cache-op field (bits 86_84: EF 0, EN 1 (default), EL 2, LU 3, EU 4, NA 5)
        if os.environ.get('PF_D2_LDMEM'): _c=int(os.environ['PF_D2_LDMEM']); _l=(_l[0],(_l[1]&~(0xf<<13))|((_c&0xf)<<13))   # mem field (bits 80_77, EoSS TABLES_mem_1): 4 = CONSTANT (ldg32's default), 0 = WEAK, 7 = STRONG.GPU
        return [_stl(_l,1)]
    s=[_stl(mov(M2,0xff800000),1)]+[i for j in range(3) for i in ld(0,j)]+[i for j in range(3) for i in ld(1,j)]
    for k in range(nbox):
        l0,l1,h0,h1,l2,h2=BUF[k&1]; nxt=k+2<nbox
        s+=[waitsb(1<<(1+(k&1))) if not _noload else _stl(NOP,1)]                            # c0: box k landed
        s+=[fmnmx_s(l0,SLO[0],l0,1,stall=1), fmnmx_s(l1,SLO[1],l1,1,stall=1), fmnmx_s(l2,SLO[2],l2,1,stall=1)]   # c0-2: max(slo, lo)
        s+=[fmnmx_s(h0,SHI[0],h0,0,stall=1), fmnmx_s(h1,SHI[1],h1,0,stall=1), fmnmx_s(h2,SHI[2],h2,0,stall=4)]   # c3-5: min(shi, hi)
        s+=[fsub_s(l0,h0,l0,stall=1), fsub_s(l1,h1,l1,stall=1), fsub_s(l2,h2,l2,stall=1)]  # c9-11: per-axis overlap (h0 6 cycles old, h1 6, h2 6)
        s+=ld(k+2,1) if nxt else [_stl(NOP,1)]                                               # c12: (h0,h1) are free
        s+=[_stl(NOP,3)]                                                                     # c13 -> c16
        s+=[fmnmx_s(l0,l0,l1,0,stall=6)]                                                     # c16: min (l1 6 old) -> c22
        s+=[fmnmx_s(l0,l0,l2,0,stall=1)]                                                     # c22: min (l0 6 old, l2 11)
        s+=ld(k+2,2) if nxt else [_stl(NOP,1)]                                               # c23: (l2,h2) are free
        s+=[_stl(NOP,4)]                                                                     # c24 -> c28
        s+=[fmnmx_s(M2,M2,l0,1,stall=1)]                                                     # c28: max over boxes (l0 6 old; M2 from the previous box 30 old)
        s+=ld(k+2,0) if nxt else [_stl(NOP,1)]                                               # c29: (l0,l1) are free
    s+=[_stl(NOP,5), fmnmx_s(MX,MX,M2,0,stall=6) if os.environ.get('PF_D2_NOAPPLY')!='1' else _stl(NOP,6)]   # MX = min(root max, depth-2 max): negative <=> provable miss (PF_D2_NOAPPLY=1: computed, not applied)
    return s+[lop3_p_and(MX,0x80000000,1,stall=1)]
def prefilter_d2_h2(TADR,BUF,SLO,SHI,M2,MX,T,npair=6,shared=False):
    """PF_D2 in fp16x2 (the default; prefilter_d2 is the fp32 twin, PF_D2_FMT=f32): the same test, two boxes per instruction and
    half the dependent chain. Table entry (256-B stride) = 6 box pairs x 24 B: W0 = -lo.x, W1 = -lo.y, W2 = -lo.z, W3 = hi.x,
    W4 = hi.y, W5 = hi.z, each a half2 (low half box 2p, high half box 2p+1), every value rounded toward +inf (so -lo and hi are
    both outward); an empty child is -inf everywhere. The lane's segment box becomes S0 = (-slo.x | -slo.y), S1 = (-slo.z |
    shi.z), S2 = (shi.x | shi.y), also rounded toward +inf (F2FP.RP), so every rounding grows the boxes: exact (a culled lane
    misses the true boxes). Per pair: W <- min(W, S) on all six (min(-slo,-lo) = -max(slo,lo)), overlap = W3..5 + W0..2
    (HADD2, both boxes), score = min of the three (into T), M2 = max(M2, score). Then M2.lo = max(M2.lo, M2.hi) and the
    sign bits of MX (fp32 root result) and M2.lo are ORed into T's bit 15 for P1. Reads of HMNMX2/HADD2/F2FP results wait
    6 cycles; the loads for pair k+2 go out as pair k frees its registers (scoreboard 1 + buffer)."""
    def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)
    _noload=os.environ.get('PF_D2_NOLOAD')=='1'
    def ld(k,pair):   # pair 0 = (W0,W1) @+0, 1 = (W2,W3) @+8, 2 = (W4,W5) @+16 of box pair k, into buffer k&1
        b=BUF[k&1]
        if _noload: return [_stl(mov(b[2*pair],0x7c007c00),1), _stl(mov(b[2*pair+1],0x7c007c00),1)]   # -lo = +inf and hi = +inf: the all-space box (exact; ALU cost only)
        if shared: return [_stl(lds64_ur4(b[2*pair],TADR,24*k+8*pair,wsb=1+(k&1)),1)]       # the block's shared copy of the table ([TADR + UR4 + imm])
        _l=ldg64(b[2*pair],TADR,24*k+8*pair,wsb=1+(k&1))
        if os.environ.get('PF_D2_LDCOP'): _c=int(os.environ['PF_D2_LDCOP']); _l=(_l[0],(_l[1]&~(7<<20))|((_c&7)<<20))
        if os.environ.get('PF_D2_LDMEM','0'): _c=int(os.environ.get('PF_D2_LDMEM','0')); _l=(_l[0],(_l[1]&~(0xf<<13))|((_c&0xf)<<13))   # default WEAK (0): the CONSTANT path's lines were evicted under the unit's traffic (NOAPPLY 14.3 -> 12.3 us)
        return [_stl(_l,1)]
    s=[_stl(mov(M2,0xfc00fc00),1)]+[i for j in range(3) for i in ld(0,j)]+[i for j in range(3) for i in ld(1,j)]   # -inf; pairs 0 and 1 in flight
    # the segment box in fp16x2, rounded outward (negate the low side first; SLO/SHI are 6 cycles old by now)
    s+=[fsub_s(SLO[0],255,SLO[0],stall=1), fsub_s(SLO[1],255,SLO[1],stall=1), fsub_s(SLO[2],255,SLO[2],stall=4)]
    s+=[f2fp_pack_s(SLO[0],SLO[1],SLO[0],rnd=2,stall=1), f2fp_pack_s(SHI[0],SHI[1],SHI[0],rnd=2,stall=1), f2fp_pack_s(SLO[2],SHI[2],SLO[2],rnd=2,stall=6)]
    S0,S1,S2=SLO[0],SLO[2],SHI[0]
    for k in range(npair):
        W0,W1,W2,W3,W4,W5=BUF[k&1]; nxt=k+2<npair
        s+=[waitsb(1<<(1+(k&1))) if not _noload else _stl(NOP,1)]                            # c0: pair k landed
        s+=[hmnmx2_s(W0,W0,S0,0,stall=1,swzb=2), hmnmx2_s(W1,W1,S0,0,stall=1,swzb=3), hmnmx2_s(W2,W2,S1,0,stall=1,swzb=2)]   # c0-2: min(-lo, -slo)
        s+=[hmnmx2_s(W3,W3,S2,0,stall=1,swzb=2), hmnmx2_s(W4,W4,S2,0,stall=1,swzb=3), hmnmx2_s(W5,W5,S1,0,stall=4,swzb=3)]   # c3-5: min(hi, shi) -> c9
        s+=[hadd2_s(W0,W3,W0,stall=1), hadd2_s(W1,W4,W1,stall=1), hadd2_s(W2,W5,W2,stall=1)]  # c9-11: per-axis overlap, both boxes
        s+=ld(k+2,2) if nxt else [_stl(NOP,1)]                                               # c12: (W4,W5) free
        s+=[_stl(NOP,3)]                                                                     # -> c16
        s+=[hmnmx2_s(T,W0,W1,0,stall=1)]                                                     # c16: min (W1 6 old)
        s+=ld(k+2,0) if nxt else [_stl(NOP,1)]                                               # c17: (W0,W1) free
        s+=[_stl(NOP,4)]                                                                     # -> c22
        s+=[hmnmx2_s(T,T,W2,0,stall=1)]                                                      # c22: score of both boxes (T 6 old, W2 11)
        s+=ld(k+2,1) if nxt else [_stl(NOP,1)]                                               # c23: (W2,W3) free
        s+=[_stl(NOP,4)]                                                                     # -> c28
        s+=[hmnmx2_s(M2,M2,T,1,stall=1)]                                                     # c28: max over pairs (T 6 old; M2 30 old)
    s+=[_stl(NOP,5), hmnmx2_s(M2,M2,M2,1,stall=6,swzb=3)]                                    # M2.lo = max(M2.lo, M2.hi)
    s+=[_stl(shf_r_u32(T,MX,16),6)]                                                          # T.bit15 = sign(MX) (SHF -> LOP3 6)
    s+=[_stl(lop3_or_rr(T,T,M2),6) if os.environ.get('PF_D2_NOAPPLY')!='1' else _stl(NOP,6)]   # | sign(M2.lo)  (PF_D2_NOAPPLY=1: computed, not applied)
    return s+[lop3_p_and(T,0x8000,1,stall=1)]
def prefilter_box_reg(o,d,L,BLO,BHI,E,SLO,SHI,A):
    """P1 = the segment o..o+d*L provably misses the box [BLO,BHI] (6 regs, already grown by epsilon). E is reused
    as the max(slo,lo) temporaries once the endpoint is consumed; A holds the per-axis overlaps and the score."""
    s=[ffma_s(E[a],d[a],L,o[a],stall=2) for a in range(3)]
    s+=[fmnmx_s(SLO[a],o[a],E[a],0) for a in range(3)]+[fmnmx_s(SHI[a],o[a],E[a],1) for a in range(3)]
    s+=[fmnmx_s(A[a],SHI[a],BHI[a],0) for a in range(3)]+[fmnmx_s(E[a],SLO[a],BLO[a],1) for a in range(3)]
    s+=[fsub_s(A[0],A[0],E[0]), fsub_s(A[1],A[1],E[1]), fsub_s(A[2],A[2],E[2],stall=5)]
    s+=[fmnmx_s(A[0],A[0],A[1],0,stall=5), fmnmx_s(A[0],A[0],A[2],0,stall=5)]            # A1 +7, A0 +5, A2 +10; A0 settles before the LOP3
    if os.environ.get('PF_FORCE_MISS')=='1': s+=[mov(A[0],0xbf800000),NOP,NOP,NOP,NOP,NOP]
    return s+[lop3_p_and(A[0],0x80000000,1,stall=1)]
EXIT=(0x000000000000794d,0x000fea0003800000); NOP=(0x0000000000007918,0x000fc00000000000)

def _fbits_env(name, dflt_bits):
    """Read env NAME as a float (or 0x hex bits) -> u32 bit pattern. dflt_bits is a raw u32 default."""
    v=os.environ.get(name)
    if v is None: return dflt_bits
    if str(v).lower().startswith('0x'): return int(v,0)&0xffffffff
    return struct.unpack('<I',struct.pack('<f',float(v)))[0]

def with_waitall(insn):
    """Set the wait-scoreboard field (bits[121:116]=0x3f) on an instruction so it stalls until ALL
    write-scoreboards (incl. the TTULD result sb5) drain before it reads its operands. Same field the
    waitall=True store uses -- placing it on the CONSUMER guarantees the operand read sees settled data."""
    lo,hi=insn; return lo, (hi & ~(0x3f<<52))|(0x3f<<52)

def hit_prim_store(prim_reg, t_reg, dst_reg):
    """POLISHED HIT-WORD emitter (opt-in HIT_PRIM=1). Produces in dst_reg the driver-faithful hit word:
    on a hit with t<=tmax -> 0x80000000 | (prim & 0x7fffffff); on miss or t>tmax -> 0xffffffff.
    prim_reg = slot-0x300 result (already 0x80000000|prim on a genuine hit, 0xffffffff on miss); t_reg =
    the hit distance (slot-0x300 second word). Uses P0=hit, P1=t>tmax, both scratch. The first reader of
    prim_reg carries the full-scoreboard wait (drains the TTULD sb5) so it sees settled data. tmax bits
    from env HIT_TMAX (float or 0xhex), default 0x7f7fffff = FLT_MAX (i.e. no clip unless a tmax is given)."""
    tmax_bits=_fbits_env('HIT_TMAX', 0x7f7fffff)
    seq =[with_waitall(lop3_and(dst_reg, prim_reg, 0x7fffffff))]  # dst = prim & 0x7fffffff  (waits TTULD sb)
    seq+=[NOP,NOP]                                                # cover the RAW latency on dst (LOP3 wr has no sb)
    seq+=[lop3_or(dst_reg, dst_reg, 0x80000000)]                  # dst = 0x80000000 | prim  (clean hit word)
    seq+=[NOP,NOP]                                                # cover the RAW latency on dst before predicated ovwr
    seq+=[isetp_ne(prim_reg, 0xffffffff)]                         # P0 = hit (slot-0x300 != miss-sentinel)
    seq+=[isetp_gt_u32_p1(t_reg, tmax_bits)]                      # P1 = (t > tmax)  [unsigned float-bit compare]
    seq+=[pred(mov(dst_reg,0xffffffff),0x8)]                      # @!P0  dst = 0xffffffff  (miss)
    seq+=[pred(mov(dst_reg,0xffffffff),0x1)]                      # @P1   dst = 0xffffffff  (t beyond tmax)
    return seq

# Verbatim Vulkan TLAS TTU pipeline (cubin_00_TTU.bin instr 425-432). By default TTUST[0x0] is forced
# UNPREDICATED (0x83d1->0x73d1), but SLOT0_MODE=orig/nop allows testing the original predicate behavior.
PIPE=[
 (0x00000000000073d0,0x000fec0000000000),   # TTUOPEN
 (0x00000600000079d4,0x000fc80000000000),   # MFUSE 0x06 (TLAS mode)
 (0x0000000a000073d1,0x000fe200000000ff),   # TTUST [0x0]   Rb=R10:R11  (was 0x83d1 -> 0x73d1 = PT)
 (0x000280ff000073d1,0x000fe20000000002),   # TTUST [0x280] Rc=R2:R3 (node ptr)
 (0x00000000000073d3,0x000fe20000000000),   # TTUGO
 (0x00034000000273d2,0x001e2200000e000a),   # TTULD [0x340] -> R2:R3   (wt_bar bumped so result lands)
 (0x00035000000c73d2,0x001e6200000e000e),   # TTULD [0x350] -> R12:R13
 (0x00036000001073d2,0x001ea400000e04ff),   # TTULD [0x360] -> R16:R17
]
_slot0_mode=os.environ.get('SLOT0_MODE','force')
if _slot0_mode == 'orig':
    PIPE[2]=(0x0000000a000083d1,0x000fe200000000ff)
elif _slot0_mode == 'nop':
    PIPE[2]=NOP
elif _slot0_mode != 'force':
    raise SystemExit(f"bad SLOT0_MODE={_slot0_mode!r}; use force/orig/nop")

_ox=int(os.environ.get('OX','0'),0); _oy=int(os.environ.get('OY','0'),0)
_r10=int(os.environ.get('R10',str(_ox)),0); _r11=int(os.environ.get('R11',str(_oy)),0)
_node_lo=os.environ.get('NODE_LO')
_node_hi=os.environ.get('NODE_HI')
_mode=os.environ.get('MODE','minimal')

helper_entry=[ldc64_wait(8,0x380), NOP, NOP, NOP, NOP,
              mov(10,_r10), mov(11,int(os.environ.get('SEL','0'),0))]

if _mode in ('minimal', 'formula_dump'):
    use_formula = os.environ.get('NODE_FORMULA') == 'helper_guess'
    entry=[ldcR1(),fralloc(),(ldc64_wait if use_formula else ldc64)(2,0x380),ldc64(40,0x388),mov(10,_r10),mov(11,_r11)]
    if use_formula:
        entry.extend([NOP]*8)
        entry.append(iadd3_imm(2,2,0x400000))
        entry.append(lop3_or(3,3,0x00600000))
    if _node_lo is not None: entry.append(mov(2,int(_node_lo,0)))
    if _node_hi is not None: entry.append(mov(3,int(_node_hi,0)))
    for rd in (0,4,5,6,7,8,9,31): entry.append(mov(rd,0))   # clear scratch/predicate-source regs
    block=[] if _mode == 'formula_dump' else PIPE
elif _mode in ('helper', 'helper_dump'):
    # Experimental: run the Vulkan helper prologue that computes R2:R3 instead of forcing
    # R2:R3 directly. Seed the helper's apparent live-ins:
    #   R8:R9  = kernel param `as` (pass tag through ttu_runner_link's CLI, usually 0xd)
    #   R11    = selector/index (default 0)
    # The original helper starts with BSSY. We omit it because this inline splice does not RET
    # through the original reconvergence tail; valid-path branches should not leave the copied range.
    vref=bytearray(open("../vulkan_reference/cubin_00_TTU.bin","rb").read())
    tri_text_off=0x1780
    helper=[]
    last = 57 if _mode == 'helper' else 49
    for i in range(1,last):  # helper_dump stops immediately before TTUOPEN
        helper.append(struct.unpack_from("<QQ",vref,tri_text_off+i*16))
    entry=helper_entry
    block=helper
    if _mode == 'helper_dump':
        # Preserve odd regs in even temporaries so the store tail does not use
        # odd STG sources, which fault on this encoding.
        for rd,ra in [(20,3),(22,9),(24,11),(26,13),(28,15),(30,17)]:
            block.append(movr(rd,ra))
elif _mode == 'trav_min':
    # Experimental initial traversal session from .text.traversal_ttu_3lh instr 92..108.
    # This is the actual traversal TTU block, unlike triangle_fetch_ttu_3lh.
    f_0=0x00000000; f_m1=0xbf800000; f_p1=0x3f800000; f_100=0x42c80000
    ox=f_0; oy=f_0
    if os.environ.get('MISSRAY'):
        ox=0x41200000; oy=0x41200000
    entry=[ldcR1(),fralloc(),ldc64_wait(42,0x380),ldc64(100,0x388)]
    entry += [NOP]*8
    entry += [
        mov(0,0),
        mov(10,ox), mov(11,oy),          # origin x/y
        mov(28,f_m1), mov(29,f_100),     # origin z / tmax
        mov(60,f_0), mov(61,f_0),        # dir x/y
        mov(16,f_p1), mov(17,f_0),       # dir z / tmin
        mov(24,int(os.environ.get('CFG24','0'),0)),
        mov(25,int(os.environ.get('CFG25','0'),0)),
        mov(14,int(os.environ.get('CFG14','0'),0)),
        mov(15,int(os.environ.get('CFG15','0'),0)),
        mov(64,int(os.environ.get('CFG64','0'),0)),
        mov(65,int(os.environ.get('CFG65','0'),0)),
        mov(44,int(os.environ.get('HLO','0'),0)),
        mov(45,int(os.environ.get('HHI','0'),0)),
        mov(26,0), mov(27,0), mov(38,0), mov(39,0),
        mov(46,0), mov(47,0), mov(50,0), mov(51,0),
        mov(56,0), mov(57,0), mov(58,0), mov(59,0),
        isetp_true(),
    ]
    if os.environ.get('HANDLE_BOTH'):
        entry += [movr(44,42), movr(45,43)]
    vref=bytearray(open("../vulkan_reference/cubin_00_TTU.bin","rb").read())
    trav_text_off=0x1c00
    block=[struct.unpack_from("<QQ",vref,trav_text_off+i*16) for i in range(92,109)]
    block[6]=(0x0001002c000073d1,0x000fe2000000002a)
    block[7]=(0x00018038000073d1,0x000fe2000000001a)
    block[8]=(0x0001903e000073d1,0x000fe2000000003a)
    block[9]=(0x0002002c000073d1,0x000fe2000000002a)  # TTUST[0x200] rb=R44 rc=R42
elif _mode == 'trav_full':
    # Splice the WHOLE traversal_ttu_3lh prologue+TTU block (instr 0..NLAST). The prologue has NO memory loads
    # (only S2R); it computes the entire TTU config from register LIVE-INS. Feed the ray + AS handle as live-ins
    # and let the REAL prologue produce the REAL config (instead of hand-filling TTUST sources like trav_min).
    # Live-in guess: R8:R9 = AS handle (run runner with tag 0xd), R10..R17 = ray. Override any reg via env R8/R10/..
    # DECODED CONVENTION (nvdisasm of the whole prologue, instr 0-91):
    #   The ray reaches the TTU via slots 0x180/0x190 = live-ins R46..R53 (TTUST, i99/i100):
    #     slot 0x180 <- (R48:R49, R46:R47) ; slot 0x190 <- (R52:R53, R50:R51)
    #   => R46=ox R47=oy R48=oz R49=tmin  R50=dx R51=dy R52=dz R53=tmax  (origin+tmin, dir+tmax)
    #   The node/BVH pointer is R42 = R18 + [R18+0x20]  (i52,i65) -> slots 0x100/0x200. R18 = AS base.
    #   R31 = packed CONTROL word (rayFlags/cullMask/mode) -> derives config slots 0x0/0x40/0x50/0x80.
    #   The geometric inputs (ray R46-R53 + node R18) are R31-INDEPENDENT, so slot 0x300 should be
    #   geometric even with R31 imperfect. R10/R12/R14/R15/R16 = SW rayQuery-stack copy (STS [R21+..]).
    f_0=0; f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=0x3a83126f; f_tmax=0x42c80000
    # ray (scene): origin=(0,0,-1) dir=(0,0,1) tmin=0.001 tmax=100 ; MISS origin=(10,10,-1)
    ox=f_0; oy=f_0; oz=f_m1; dx=f_0; dy=f_0; dz=f_p1
    if os.environ.get('MISSRAY'): ox=0x41200000; oy=0x41200000   # (10,10,-1)
    ray={46:ox,47:oy,48:oz,49:f_tmin, 50:dx,51:dy,52:dz,53:f_tmax}
    # R18:R19 = AS base pointer (prologue dereferences [R18+0x20]). Run runner with tag 0x0.
    entry=[ldcR1(),fralloc(),ldc64_wait(8,0x380),ldc64_wait(18,0x380),ldc64(100,0x388)]
    entry += [NOP]*8
    # ZERO_SCRATCH: the full 3lh kernel reads uninitialized live-in/scratch regs (addressing, R20/R32/R39,
    # warp-state) -> flaky CU 700. Zero the whole GPR scratch space, preserving the regs we set below
    # (R1 stack, R8:R9/R18:R19 AS, R46-R53 ray, R100:R101 out).
    if os.environ.get('ZERO_SCRATCH'):
        keep={1,8,9,18,19,100,101}|set(range(46,54))
        for r in range(0,128):
            if r not in keep: entry.append(mov(r,0))
    entry += [mov(0,int(os.environ.get('R0','0'),0))]
    # SW-stack copy of the ray (best-effort): origin in R10:R12, dir in R14:R16
    rmap={10:ox,11:oy,12:oz,13:f_0,14:dx,15:dy,16:dz,17:f_tmin}
    for r,v in rmap.items(): entry.append(mov(r,int(os.environ.get(f'R{r}',str(v)),0)))
    # PRIMARY TTU ray feed: R46..R53
    for r,v in ray.items(): entry.append(mov(r,int(os.environ.get(f'R{r}',str(v)),0)))
    # DEBUG: copy R46->R30, R47->R38 right after the ray feed (survivor regs) to localize the origin clobber
    if os.environ.get('DBGCOPY'): entry.append(movr(30,46)); entry.append(movr(38,47))
    # control word + flags (env-overridable; default 0 — geometric test should not need it)
    for r in (21,31,32,43): entry.append(mov(r,int(os.environ.get(f'R{r}','0'),0)))
    if os.environ.get('R8TAG'): entry.append(lop3_or(8,8,int(os.environ['R8TAG'],0)))  # tag R8 (e.g. 0xd)
    # TRAV_SRC/TRAV_OFF let us splice a DIFFERENT traversal kernel (e.g. the knn AABB traversal_ttu_3lh
    # carved to knn_trav3lh.bin, offset 0). Default = the triangle reference at 0x1c00.
    _src=os.environ.get('TRAV_SRC','../vulkan_reference/cubin_00_TTU.bin')
    vref=bytearray(open(_src,"rb").read())
    trav_text_off=int(os.environ.get('TRAV_OFF','0x1c00'),0)
    _navail=(len(vref)-trav_text_off)//16
    nlast=int(os.environ.get('NLAST','109'),0)   # 0..108 inclusive = prologue + TTU block
    if nlast>_navail: nlast=_navail
    block=[struct.unpack_from("<QQ",vref,trav_text_off+i*16) for i in range(0,nlast)]
    if os.environ.get('CTRL_OVERRIDE') and nlast>92:
        # The 3lh prologue computes the TTU control word from R31, but mis-sets the cull-mask byte (top byte
        # 0xff -> 0x00) + a ray-flag bit. Override the control source regs with mode_0xe's known-good values
        # right before the TTU block (instr 92). 3lh slots: 0x0 Rb=R24:R25 Rc=R14:R15 ; 0x80 Rb=R24 Rc=R64:R65.
        ov=[mov(14,0xff030207),mov(15,0x50455428),mov(24,0x00ff0000),mov(25,0),mov(64,0xff030407),mov(65,0x50400428)]
        block = block[:92] + ov + block[92:]
        # VERIFIED pre-TTUGO slot capture: insert STG of the TTUST source regs right BEFORE the TTU block
        # (instr 92 = TTUOPEN). Branch-safe: no branch in 0-91 targets >=92. Captures exactly what the TTU
        # gets. Even-reg 64-bit pairs only. Layout (u index = byte/4):
        #  0x40 R56:R57 (slot0x180 Rb = oz,tmin) | 0x48 R26:R27 (slot0x180 Rc = ox,oy)
        #  0x50 R62:R63 (slot0x190 Rb = dz,tmax) | 0x58 R58:R59 (slot0x190 Rc = dx,dy)
        #  0x60 R24:R25 (slot0x0 Rb) | 0x68 R14:R15 (slot0x0 Rc) | 0x70 R44:R45 (slot0x100 Rb)
        #  0x78 R42:R43 (node) | 0x80 R60:R61 (slot0x40 Rb) | 0x88 R10:R11 (slot0x40 Rc)
        #  0x90 R16:R17 (slot0x50 Rb) | 0x98 R28:R29 (slot0x50 Rc) | 0xa0 R64:R65 (slot0x80 Rb)
        precap=[ldc64_wait(100,0x388)]   # reload out ptr R100:R101
        cap=[(56,0x40),(26,0x48),(62,0x50),(58,0x58),(24,0x60),(14,0x68),(44,0x70),
             (42,0x78),(60,0x80),(10,0x88),(16,0x90),(28,0x98),(64,0xa0)]
        for j,(r,o) in enumerate(cap): precap.append(stg(100,r,o,waitall=(j==0)))
        block = block[:92] + precap + block[92:]
elif _mode in ('mode_0xe','slot_probe'):
    # The EXECUTED traversal (UPDATE 12). Splice the mode-0xe TTU block + feed the CAPTURED slot inputs:
    #  slot0x0=ctrl(R14=0xff030207,R16=0x00ff0000,R15=0x50455428,R17=0); slot0x40=origin(R18:R19=oz,tmin;
    #  R10:R11=ox,oy); slot0x50=dir(R20:R21=dz,tmax; R12:R13=dx,dy); slot0x80=ctrl2(R22=0xff030407,R23=0x50400428);
    #  slot0x100=node(R24:R25=AS+0x700|tag); slots0x180/0x190=0. Run runner with tag 0x0 (AS base, untagged).
    f_0=0; f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=0x3a83126f; f_tmax=0x42c80000
    ox=f_0; oy=f_0
    if os.environ.get('MISSRAY'): ox=0x41200000; oy=0x41200000
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0); _noff=int(os.environ.get('NODEOFF','0x700'),0)
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388)]+[NOP]*4
    _nodemode=os.environ.get('NODE_MODE','current')
    if _nodemode=='base_rb':
        # TEST base+offset: small OFFSET in R24:R25 (tag), full high-VA AS BASE in R26:R27 (Rb second source)
        entry+=[mov(24,_noff), mov(25,_ntag), movr(26,40), movr(27,41)]
    elif _nodemode=='base_only':
        # TEST: full node ptr in the Rb second source R26:R27; R24:R25 = tag only
        entry+=[mov(24,0), mov(25,_ntag), (iadd64_imm(26,40,_noff)[0], (iadd64_imm(26,40,_noff)[1] & ~(0xf<<41)) | (6<<41)), NOP]
    else:  # current (malformed for high VA): full ptr in R24:R25, R26:R27=0
        entry+=[(iadd64_imm(24,40,_noff)[0], (iadd64_imm(24,40,_noff)[1] & ~(0xf<<41)) | (6<<41))]
        entry+=[lop3_or(25,25,_ntag) if _ntag else NOP, mov(26,0), mov(27,0)]            # node slot0x100 (64-bit add, rule 11)
    entry+=[mov(14,0xff030207),mov(15,0x50455428),mov(16,0x00ff0000),mov(17,0),mov(22,0xff030407),mov(23,0x50400428)]
    # ray slots (env-overridable so an AABB zero-length query ray can be fed): origin=(ox,oy,oz), tmin/tmax, dir=(dx,dy,dz)
    _oz =int(os.environ.get('OZ',  str(f_m1)),0); _tmin=int(os.environ.get('TMIN',str(f_tmin)),0)
    _tmax=int(os.environ.get('TMAX',str(f_tmax)),0); _dz=int(os.environ.get('DZ',str(f_p1)),0)
    _dx =int(os.environ.get('DX','0'),0); _dy=int(os.environ.get('DY','0'),0)
    _cw=lambda n,d:int(os.environ.get(n,str(d)),0)   # control-word regs (env-overridable for the bitfield decode)
    entry[-6:]=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),
                mov(17,_cw('C17',0)),mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428))]
    entry+=[mov(18,_oz),mov(19,_tmin),mov(10,int(os.environ.get('R10',str(ox)),0)),mov(11,int(os.environ.get('R11',str(oy)),0))]  # origin slot0x40
    entry+=[mov(20,_dz),mov(21,_tmax),mov(12,_dx),mov(13,_dy)]                                # dir slot0x50
    entry+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                                            # transform slots 0x180/0x190
    raw=open("mode_0xe_block.bin","rb").read()
    block=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)   # force TTUST predicate -> PT
        block.append((lo,hi))
    # EXTRA_LD: read additional VALID slot(s) (OptiX reads 0x310 = likely barycentrics). Insert the new
    # TTULD(s) right AFTER the TTUGO (among the existing reads), not after the last TTULD which may close
    # the read phase. Slots from env EXTRA_SLOTS (comma hex), default 0x310 -> R44.
    # NGO = number of TTUGOs (multi-step descent macro); EXTRA_LD = read extra slots.
    # MFUSE Sb (bits40:44) = fused-instruction COUNT = #instrs after MFUSE through the last TTULD (the
    # atomic, interrupt-disabled macro). We AUTO-COMPUTE it from the actual block so it's always correct.
    _ngo=int(os.environ.get('NGO','1'))
    _shadow=int(os.environ.get('SHADOW','0'))      # N independent IADD3 ops inserted in the SHADOW of TTUGO
    _shadow_after=os.environ.get('SHADOW_AFTER')   # if set, compute goes AFTER the TTULD (serial) instead of inside
    if os.environ.get('SERIAL'):
        # SERIAL baseline: K x [ MFUSE+TTUSTs+TTUGO+TTULDs  (one blocking macro), then compute ].
        mfi=next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x9d4)
        lds=[k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d2]; lti=max(lds)
        mlo,mhi=block[mfi]; cnt=lti-mfi
        m=((mlo & ~(0x1f<<40))|((cnt&0x1f)<<40), mhi)
        compute=build_compute(_shadow)
        _unroll=int(os.environ.get('UNROLL','1'))
        one=[m]+block[mfi+1:lti+1]+compute        # macro(GO+LD) then compute AFTER
        block=block[:mfi] + one*_unroll
        print("SERIAL: macro cnt=%d (GO+LD together) | %d compute AFTER | UNROLL=%d"%(cnt,_shadow,_unroll))
    elif os.environ.get('SPLIT'):
        # SPLIT-MACRO async test: macro1 = MFUSE+TTUSTs+TTUGO (start traversal, NO load);
        # then SHADOW compute OUTSIDE any macro; then macro2 = MFUSE+TTULDs (collect the deferred result).
        mfi=next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x9d4)
        gi =next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d3)   # TTUGO
        lds=[k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d2]       # TTULDs
        mlo,mhi=block[mfi]
        cnt1=gi-mfi                  # macro1: TTUSTs + TTUGO
        cnt2=len(lds)                # macro2: the TTULDs
        m1=((mlo & ~(0x1f<<40))|((cnt1&0x1f)<<40), mhi)
        m2=((mlo & ~(0x1f<<40))|((cnt2&0x1f)<<40), mhi)
        compute=build_compute(_shadow)
        head     = block[:mfi]                  # TTUOPEN
        setup_go = block[mfi+1:gi+1]            # TTUSTs + TTUGO
        tlds     = [block[k] for k in lds]      # TTULDs
        _unroll=int(os.environ.get('UNROLL','1'))
        one = [m1] + setup_go + compute + [m2] + tlds   # one split iteration
        block = head + one*_unroll
        print("SPLIT: macro1 cnt=%d (->TTUGO) | %d compute OUTSIDE | macro2 cnt=%d (TTULDs) | UNROLL=%d"%(cnt1,_shadow,cnt2,_unroll))
    elif _ngo>1 or _shadow>0 or os.environ.get('EXTRA_LD'):
        def ttuld(slot,rd): return (((slot&0xffff)<<40)|((rd&0xff)<<16)|0x73d2, 0x000e6200000e0014)
        iadd3c=lambda: iadd3_imm(48,48,1)   # IADD3 R48,R48,1 — dependent chain (the "compute")
        gi=next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d3)        # first TTUGO
        block = block[:gi+1] + [block[gi]]*(_ngo-1) + block[gi+1:]               # insert NGO-1 more TTUGOs
        if _shadow>0 and not _shadow_after:
            gi2=max(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d3)    # after the last TTUGO, before TTULDs
            block = block[:gi2+1] + [iadd3c() for _ in range(_shadow)] + block[gi2+1:]   # compute in the TTU's shadow
        if os.environ.get('EXTRA_LD'):
            slots=[int(x,0) for x in os.environ.get('EXTRA_SLOTS','0x310').split(',')]
            gi2=max(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d3)    # after the last TTUGO
            block = block[:gi2+1] + [ttuld(s,44+2*i) for i,s in enumerate(slots)] + block[gi2+1:]
        mfi=next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x9d4)
        lti=max(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d2)        # last TTULD
        cnt=lti-mfi
        mlo,mhi=block[mfi]; block[mfi]=((mlo & ~(0x1f<<40))|((cnt&0x1f)<<40), mhi)
        if _shadow>0 and _shadow_after:
            block = block + [iadd3c() for _ in range(_shadow)]                   # compute AFTER the wait (serial)
        print("MACRO: NGO=%d SHADOW=%d after=%s -> MFUSE count=%d"%(_ngo,_shadow,bool(_shadow_after),cnt))
    elif os.environ.get('TTU_LAT'):
        # PER-INSTRUCTION LATENCY: split the count-14 macro into per-instruction MFUSE(1) groups within
        # ONE open->read session. TTU_LAT=struct => no brackets (verify HIT survives the split);
        # TTU_LAT=1 => CS2R(SR_CLOCKLO) brackets, store start/end clock pairs to out[64+] (u[off/4],[+1]).
        def _cs2r(rd): return (((rd&0xff)<<16)|0x7805, 0x000fc80000005000)   # CS2R Rd, SR_CLOCKLO
        _comp = os.environ.get('TTU_LAT')=='comp'
        def _cs2re(rd):   # END clock read; in completion mode it waits on ALL scoreboards (wait[121:116]=0x3f)
            lo,hi=_cs2r(rd)
            return (lo, hi|(0x3f<<52)) if _comp else (lo,hi)
        def _mf1():    return (0x00000100000079d4, 0x000fc80000000000)       # MFUSE count=1
        _open=block[0]
        _sts =[b for b in block if (b[0]&0xfff)==0x3d1]        # TTUSTs
        _go  =[b for b in block if (b[0]&0xfff)==0x3d3][0]     # TTUGO
        _lds =[b for b in block if (b[0]&0xfff)==0x3d2]        # TTULDs
        if os.environ.get('LAT_REVLD'): _lds=_lds[::-1]        # DIAGNOSTIC: read result 0x300 FIRST (order test)
        _br = os.environ.get('TTU_LAT')!='struct'
        nb=[ldc64_wait(100,0x388)]; _off=[0x100]; _man=[]
        def _m(name, fused):
            if _br:
                nb.append(_cs2r(60)); nb.append(_mf1()); nb.append(fused); nb.append(_cs2re(61))
                nb.append(stg(100,60,_off[0],waitall=True)); _man.append((name,_off[0])); _off[0]+=8
            else:
                nb.append(_mf1()); nb.append(fused)
        # TTUOPEN opens the session (not fused)
        if _br:
            nb.append(_cs2r(60)); nb.append(_open); nb.append(_cs2r(61))
            nb.append(stg(100,60,_off[0],waitall=True)); _man.append(('TTUOPEN',_off[0])); _off[0]+=8
            nb.append(_cs2r(60)); nb.append(_cs2r(61))   # empty-bracket baseline (CS2R-pair overhead)
            nb.append(stg(100,60,_off[0],waitall=True)); _man.append(('BASELINE',_off[0])); _off[0]+=8
            if os.environ.get('TTU_CCTL'):   # TTUCCTL standalone (opcode 0x73d5), ivall=bit80; no MFUSE
                _iv=int(os.environ.get('IVALL','1'))
                cctl=(0x00000000000073d5, 0x000fec0000000000 | ((_iv&1)<<16))
                nb.append(_cs2r(60)); nb.append(cctl); nb.append(_cs2re(61))
                nb.append(stg(100,60,_off[0],waitall=True)); _man.append(('TTUCCTL_iv%d'%_iv,_off[0])); _off[0]+=8
        else:
            nb.append(_open)
        for i,st in enumerate(_sts): _m('TTUST_%d_0x%x'%(i,(st[0]>>40)&0xffff), st)
        _m('TTUGO', _go)
        for j,ld in enumerate(_lds): _m('TTULD_%d_0x%x'%(j,(ld[0]>>40)&0xffff), ld)
        block=nb
        print("TTU_LAT: br=%d  split %d TTUST + TTUGO + %d TTULD into MFUSE(1) groups"%(int(_br),len(_sts),len(_lds)))
        for nm_,o_ in _man: print("   %-16s out 0x%03x  delta=u[%d]-u[%d]"%(nm_,o_,o_//4+1,o_//4))
    if _mode == 'slot_probe':
        # RT-UNIT SLOT PROBE (Ray-by-Ray Fig. 2 at the raw macro): every thread the same ray (mode_0xe entry), BAR.SYNC
        # across the block, then @P1 (lane >= LANES) branches to EXIT, the others bracket the 14-instruction macro with
        # CS2R SR_CLOCKLO (a third stamp right after TTUOPEN) and store {start, after-open, end, smid, hit word} at out + gtid*32.
        # Launch GRID x BLOCK, REGCOUNT 48 (out pointer moved from R100:101 to R36:37), RENDER_N=GRID*BLOCK OUT_STRIDE=32 RENDER_OUT=<file>.
        os.environ.setdefault("REGCOUNT","48")
        _bl=int(os.environ.get('BLOCK','512')); _ln=int(os.environ.get('LANES','32'))
        entry=[ldc64(36,0x388) if e==ldc64(100,0x388) else e for e in entry]
        _cs2r_end=(cs2r_clklo(9)[0], cs2r_clklo(9)[1]|(0x3f<<52))                     # end clock waits on every scoreboard
        # SP_MIX=k: odd warps run k lanes, even warps all 32 (P1 = (tid & 63) > 31+k; LANES ignored).
        _mix=int(os.environ.get('SP_MIX','0'))
        pre=[s2r_tid(2), s2r_ctaid(3), s2r_smid(4), waitsb(0x9), NOP, lop3_and_imm(5,2,63 if _mix else 31), imad_imm(2,3,_bl,2)]+[NOP]*6
        pre+=[isetp_gt_u32_p1(5,31+_mix if _mix else _ln-1)]+[NOP]*13+[BAR_SYNC0]+[NOP]*2
        # SP_ITER=K (default 1): K walks per thread in the bracket, SP_VARY=1 (default) moves the origin x per walk (-0.3 + 0.2 i) so a
        # stale or resumed walk shows in its hit distance; {hit, t} of walk i stored at out + gtid*64 + 20 + 8 i (OUT_STRIDE 64).
        # SP_SESSION=0: K full macros (OPEN .. LD.CLOSE); 1: ONE session, OPEN once, K x [MFUSE(14) + 8 ST + GO + 5 LD no-close],
        # then MFUSE(1)+TTUCLOSE; 2: as 1 with the loads trimmed to 0x300; 3: as 2 with the 0x100/0x180/0x190 stores dropped too
        # (= the 2026-10-18 MACRO_SESSION negative probe). Every input register is rebuilt before every walk (rule 7).
        _K=int(os.environ.get('SP_ITER','1')); _ss=int(os.environ.get('SP_SESSION','0')); _vary=os.environ.get('SP_VARY','1')=='1'
        _TTUCLOSE_W=((0x300<<40)|(0xff<<16)|0x73d2, 0x000f6400000e04ff); _MF1_W=(0x00000100000079d4, 0x000fc80000000000)
        _f32=lambda x: struct.unpack('<I',struct.pack('<f',x))[0]
        entry+=[movr(42,24), movr(43,25), NOP, NOP]                                     # node pair saved for the rebuilds
        def _inputs(i):
            ox=_f32(float(os.environ.get('SP_X0','-0.3'))+float(os.environ.get('SP_DX','0.2'))*i) if _vary else int(os.environ.get('R10',str(f_0)),0)
            return [mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),
                    mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428)),mov(18,_oz),mov(19,_tmin),mov(10,ox),mov(11,int(os.environ.get('R11',str(f_0)),0)),
                    mov(20,_dz),mov(21,_tmax),mov(12,_dx),mov(13,_dy),movr(24,42),movr(25,43),mov(26,0),mov(27,0)]+[NOP]*5+([isetp_ne_p(17,int(os.environ.get('SP_PUINIT','1')),_qa), isetp_ne_p(17,int(os.environ.get('SP_PUINIT','1')),_qb)] if _pu else [])   # SP_PUINIT=0: preset P3/P4 false (R17 = 0 != 0); 1: true
        def _trimg(g, ldonly, stonly):
            drop=({0x380,0x3c0,0x3d0,0x320} if ldonly else set())|({0x100,0x180,0x190} if stonly else set())
            g=[(lo,hi) for lo,hi in g if not ((lo&0xfff) in (0x3d1,0x3d2) and ((lo>>40)&0xffff) in drop)]
            mfi=next(k for k,(lo,hi) in enumerate(g) if (lo&0xfff)==0x9d4); lti=max(k for k,(lo,hi) in enumerate(g) if (lo&0xfff)==0x3d2)
            cnt=lti-mfi; lo,hi=g[mfi]; g[mfi]=((lo & ~(0x1f<<40))|((cnt&0x1f)<<40), hi); return g
        _pum=int(os.environ.get('SP_PU','0')); _pu=_pum>0                                  # SP_PU=1: Pu = P3 on the 0x300 load, P4 on 0x380; 2: Pu left PT (control: do the presets survive the macro?);
        _pa,_pb={1:(3,4),2:(7,7),3:(2,4)}.get(_pum,(7,7)); _qa=2 if _pum==3 else 3; _qb=4    # 3: Pu = P2 on 0x300 (P0-P2 survive the macro, rule 8). Ballots of (qa, qb) at 44+8i / 48+8i
        if _pu: block=[(lo,(hi & ~(7<<17))|((_pa if ((lo>>40)&0xffff)==0x300 else _pb if ((lo>>40)&0xffff)==0x380 else 7)<<17)) if (lo&0xfff)==0x3d2 else (lo,hi) for lo,hi in block]
        _sps=lambda insn,n: (insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41))                  # stall field (<= 11, yield untouched)
        _rec=lambda i: [waitsb(0x3f), NOP, NOP, stg32(6,18,20+8*i), stg32(6,19,24+8*i), NOP, NOP, NOP]+([_sps(NOP,7), _sps(NOP,7), vote_any_r(44,_qa), vote_any_r(45,_qb), _sps(NOP,6), stg32(6,44,44+8*i), stg32(6,45,48+8*i), NOP, NOP] if _pu else [])
        pre=pre[:-3]+[imad_wide(6,2,64,36)]+pre[-3:]                                      # out + gtid*64 (before the BAR)
        # SP_SMS=<a,b,...>: blocks whose SR_VIRTUALSMID (R4) is not in the list EXIT before the barrier (whole block: every thread
        # sees the same smid), so a GRID of one 1,024-thread block per SM leaves exactly the listed SMs tracing.
        # P5 = (smid != a) & (smid != b) & ...; @P5 EXIT. P5 is not used elsewhere in slot_probe.
        if os.environ.get('SP_SMS'):
            _sms=[int(x) for x in os.environ['SP_SMS'].split(',')]
            _flt=[isetp_ne_s(4,_sms[0],pd=5,pin=7)]+[isetp_ne_s(4,s_,pd=5,pin=5) for s_ in _sms[1:]]+[NOP]*6+[pred(EXIT,0x5)]
            # SP_SMW=<sm:n,...>: on SM sm only warps 0..n-1 of the block trace; the others EXIT before the barrier
            # (block-local tid = R2 & (BLOCK-1), BLOCK a power of two). P5 = (n*32-1 < tid) & (smid == sm); @P5 EXIT.
            for _e in [x for x in os.environ.get('SP_SMW','').split(',') if x]:
                _s,_n=[int(v) for v in _e.split(':')]; assert _bl&(_bl-1)==0, "SP_SMW needs BLOCK a power of two"
                _flt+=[isetp_ne_s(4,_s,pd=6,pin=7), lop3_and_imm(45,2,_bl-1), mov(44,_n*32-1)]+[NOP]*6+[isetp_lt_u32_pin(44,45,5,8|6)]+[NOP]*6+[pred(EXIT,0x5)]
            pre=pre[:-3]+_flt+pre[-3:]
            print("SP_SMS: only SMs %s trace%s"%(_sms, ("; warps per SM "+os.environ['SP_SMW']) if os.environ.get('SP_SMW') else ""))
        # SP_GT=1: also stamp SR_GLOBALTIMERLO (EoSS SR 82, the ns timer the PM sampler's timestamps use) right after the start and end
        # clocks, R0/R39 (free; R46/R47 are the reserved top two of the 48), stored at +56/+60, so a PM-sampling time series can be put on the probe's own time axis.
        _gt=os.environ.get('SP_GT')=='1'
        post=[waitsb(0x3f), NOP, NOP, _cs2r_end]+([cs2r_gtlo(39)] if _gt else [])+[NOP]*7
        post+=[stg32(6,8,0,waitall=True), stg32(6,38,4), stg32(6,9,8), stg32(6,4,12), stg32(6,18,16)]   # {start, after-open, end, smid, last hit}
        if _gt: post+=[stg32(6,0,56), stg32(6,39,60)]                                  # {globaltimer at start, at end}
        # SP_SPIN=<cycles> (with SP_GT=1): after the stores, spin on SR_CLOCKLO until end clock + SPIN, then stamp the globaltimer again
        # (R45, +40): a known stretch of issued instructions (sm__inst_executed plateau) that anchors a PM time series to the stamps.
        _spin=int(os.environ.get('SP_SPIN','0'))
        if _spin:
            assert _gt and not _pu, "SP_SPIN needs SP_GT=1 and uses R44/R45 (SP_PU's ballot registers)"
            post+=[iadd3_imm(44,9,_spin), _sps(NOP,4)]
            post+=[cs2r_clklo(45), _sps(NOP,8), isetp_lt_u32(45,44,2), _sps(NOP,7), _sps(NOP,7), bra(-6*16, pred_=2)]   # P2 = clock < deadline; back to the CS2R (offset from the next PC)
            post+=[cs2r_gtlo(45), _sps(NOP,4), stg32(6,45,40)]
        # SP_EARLY=n (with SP_GT=1, SP_SESSION=0, SP_ITER=1): split the macro after its n-th TTULD (MFUSE .. GO + LD 1 | MFUSE(n-1) + the
        # other loads, as TTU_LAT does) and stamp clock + globaltimer (R44/R45, stored at +44/+48 right there: the stores read late, and SP_SPIN reuses R44/R45) as soon as that load lands: the
        # earliest point the SM can see the walk is done (n=1), before the remaining loads and the close. SP_EARLY_300=1 (default) moves the
        # 0x300 load (the hit word, last in the macro and carrying the close) to the front; the close bit moves to the new last load.
        _early=int(os.environ.get('SP_EARLY','0'))
        def _split_early(g):
            mfi=next(k for k,(lo,hi) in enumerate(g) if (lo&0xfff)==0x9d4); lds=[k for k,(lo,hi) in enumerate(g) if (lo&0xfff)==0x3d2]
            if os.environ.get('SP_EARLY_300','1')=='1':   # read the result slot 0x300 first (it is last, with the close, in the macro); the close moves to the new last load
                cl=[g[k][1]>>10&1 for k in lds]; o=sorted(lds, key=lambda k: ((g[k][0]>>40)&0xffff)!=0x300); L=[g[k] for k in o]
                L=[(lo, (hi & ~(1<<10))|((cl[-1] if j==len(L)-1 else 0)<<10)) for j,(lo,hi) in enumerate(L)]; g=g[:lds[0]]+L
            f=lds[_early-1]
            print("SP_EARLY: stamp after load %d of %d (slots %s)"%(_early,len(lds),",".join("0x%x"%((g[k][0]>>40)&0xffff) for k in lds)))
            assert lds==list(range(lds[0],len(g))) and f<lds[-1], "loads are not the macro's tail, or the split is after the last load"
            mf=lambda n:((_MF1_W[0] & ~(0x1f<<40))|((n&0x1f)<<40), _MF1_W[1]); lo,hi=g[mfi]
            return g[:mfi]+[((lo & ~(0x1f<<40))|(((f-mfi)&0x1f)<<40), hi)]+g[mfi+1:f+1]+[waitsb(0x3f), NOP, NOP, (cs2r_clklo(44)[0], cs2r_clklo(44)[1]|(0x3f<<52)), cs2r_gtlo(45)]+[NOP]*7+[stg32(6,44,44,waitall=True), stg32(6,45,48), NOP, NOP, mf(len(g)-1-f)]+g[f+1:]
        if _early:
            assert _gt and not _pu and _ss==0 and _K==1, "SP_EARLY needs SP_GT=1, SP_SESSION=0, SP_ITER=1 and uses R44/R45"
        # SP_FASTX=<float>: lanes 1-31 get origin x = FASTX (outside the scene: an early exit) and lane 0 keeps its walk; SP_FASTALL=1:
        # lane 0 too (the control). @P3 MOV R10 after the inputs, P3 = lane (R5) != 0; P3 is free unless SP_PU.
        _fast=[]
        if os.environ.get('SP_FASTX'):
            assert not _pu and not _mix, "SP_FASTX uses P3 (SP_PU) and R5 = lane (not with SP_MIX)"
            _fx=mov(10,_f32(float(os.environ['SP_FASTX'])))
            _fast=[_fx] if os.environ.get('SP_FASTALL')=='1' else [isetp_ne_p(5,0,3), pred(_fx,0x3)]
            _fast+=[NOP, NOP]
        # SP_TILT=1: every thread of a TPC gets its own direction x: R12 = ((smid & 1) << 10 | tid) * 0x400 + 0x3c800000 as float bits
        # (0.0156 .. 0.0195, 2,048 distinct values per TPC): no two rays in the same unit share their bits, the walks still visit the
        # same nodes (the hit lands at x <= 0.02, inside the box). R44/R45 are scratch here (SP_SPIN/SP_PU/SP_EARLY use them later).
        if os.environ.get('SP_TILT')=='1': _fast+=[lop3_and_imm(44,2,0x3ff), lop3_and_imm(45,4,1), mov(12,0x3c800000), NOP, imad_imm(44,45,0x400,44), NOP, imad_imm(12,44,0x400,12), NOP, NOP]
        # SP_STAMPS=1: admission stamps inside the macro. The one MFUSE(14) group is split into MFUSE groups
        # [TTUST 0x0] [TTUST x7] [TTUGO] [TTULD 1] [TTULD x4] (the TTU_LAT / SP_EARLY technique), each followed by a CS2R
        # SR_CLOCKLO that waits on every scoreboard: R44 after the first TTUST (+28), R45 after the last TTUST (+32),
        # R0 after TTUGO (+36), R39 after the first TTULD lands, i.e. the walk is done (+52). The instruction a warp
        # that has no free slots stalls on shows as a jump in its stamp: that stamp is the warp's admission time.
        _stamps=os.environ.get('SP_STAMPS')=='1'
        if _stamps:
            assert not _gt and not _early and not _pu and _K==1 and _ss==0, "SP_STAMPS uses R0/R39/R44/R45: not with SP_GT, SP_EARLY, SP_PU, SP_ITER>1, SP_SESSION"
        def _stamped(g):
            sts=[k for k,(lo,hi) in enumerate(g) if (lo&0xfff)==0x3d1]; go=next(k for k,(lo,hi) in enumerate(g) if (lo&0xfff)==0x3d3)
            lds=[k for k,(lo,hi) in enumerate(g) if (lo&0xfff)==0x3d2]
            assert (g[0][0]&0xfff)==0x9d4 and sts==list(range(1,9)) and go==9 and lds==list(range(10,15)), "unexpected macro layout"
            mf=lambda n:((_MF1_W[0] & ~(0x1f<<40))|((n&0x1f)<<40), _MF1_W[1])
            st=lambda r:[(cs2r_clklo(r)[0], cs2r_clklo(r)[1]|(0x3f<<52)), NOP, NOP]
            return [mf(1),g[1]]+st(44)+[mf(7)]+g[2:9]+st(45)+[mf(1),g[9]]+st(0)+[mf(1),g[10]]+st(39)+[mf(4)]+g[11:15]
        if _stamps: post+=[stg32(6,44,28), stg32(6,45,32), stg32(6,0,36), stg32(6,39,52)]
        # SP_SHORTMASK=<hex>: in every warp, the lanes whose bit is set trace a SHORT ray (origin x = SP_SHORTX, default 5.0:
        # outside the scene, a root miss); the other active lanes keep the long walk. SP_LATE_W=<w>: warps w.. (warp = tid >> 5,
        # GRID=1) trace only short rays and spin SP_LATE_D (default 1500) cycles after the barrier, before their start stamp,
        # so they arrive after warps 0..w-1 are admitted. P3 = lane bit in the mask, P4 = late warp; R0/R39/R44/R45 scratch
        # (before the macro; SP_STAMPS reuses them after it). The per-ray-release test: warps 0-7 = 28 long + 4 short fill the
        # 256 slots, a late warp 8 can get in only when the 32 short rays have freed their slots.
        _smask=int(os.environ.get('SP_SHORTMASK','0'),16); _latew=int(os.environ.get('SP_LATE_W','0')); _lated=int(os.environ.get('SP_LATE_D','1500'))
        _late=[]
        if _smask or _latew:
            assert not _mix and not _pu and not _gt and not _spin and not os.environ.get('SP_FASTX'), "SP_SHORTMASK/SP_LATE_W use P2-P4, R0/R39/R44/R45: not with SP_MIX, SP_PU, SP_GT, SP_SPIN, SP_FASTX"
            _sx=mov(10,_f32(float(os.environ.get('SP_SHORTX','5.0'))))
            _late+=[mov(44,1)]+[NOP]*4+[shf_l_w_u32(45,44,5)]+[NOP]*4+[lop3_and_imm(45,45,_smask)]+[NOP]*4+[isetp_ne_p(45,0,3)]+[NOP]*4   # P3 = (1 << lane) & mask != 0
            _late+=[mov(44,(_latew*32-1) if _latew else 0xffffffff)]+[NOP]*4+[isetp_lt_u32(44,2,4)]+[NOP]*4                                  # P4 = w*32-1 < tid (never without SP_LATE_W)
            if _latew and _lated:
                _late+=[cs2r_clklo(44)]+[NOP]*4+[movr(39,44)]+[NOP]*2+[pred(iadd3_imm(39,44,_lated),0x4)]+[NOP]*4                         # deadline = now (+ SP_LATE_D for late warps)
                _late+=[cs2r_clklo(0), _sps(NOP,8), isetp_lt_u32(0,39,2), _sps(NOP,7), _sps(NOP,7), bra(-6*16, pred_=2)]                  # spin while clock < deadline
            _fast=[pred(_sx,0x3), pred(_sx,0x4), NOP, NOP]+_fast
            print("SHORTMASK=0x%08x LATE_W=%d LATE_D=%d SHORTX=%s"%(_smask,_latew,_lated,os.environ.get('SP_SHORTX','5.0')))
        body=_late+[cs2r_clklo(8)]+([cs2r_gtlo(0)] if _gt else [])+[NOP, NOP]
        if _ss==0:
            for i in range(_K): body+=_inputs(i)+_fast+[block[0]]+([cs2r_clklo(38), NOP, NOP] if i==0 else [])+(_split_early(block[1:]) if _early else _stamped(block[1:]) if _stamps else block[1:])+_rec(i)
        else:
            _nc=[(lo, hi & ~(1<<10)) if (lo&0xfff)==0x3d2 else (lo,hi) for lo,hi in block[1:]]   # MFUSE .. LD, close bit clear
            g=_nc if _ss==1 else _trimg(_nc, True, _ss==3)
            body+=[block[0], cs2r_clklo(38), NOP, NOP]
            for i in range(_K): body+=_inputs(i)+g+_rec(i)
            body+=[_MF1_W, _TTUCLOSE_W, waitsb(0x3f), NOP, NOP]
        body+=post
        block=pre+[bra(16*len(body), pred_=1)]+body                                       # @P1 -> the tail's EXIT
        print("SLOT_PROBE: BLOCK=%d LANES=%d ITER=%d SESSION=%d body=%d instrs"%(_bl,_ln,_K,_ss,len(body)))
elif _mode == 'render':
    # ONE-LAUNCH image renderer: each thread = one pixel. Launch GRID=RH blocks x BLOCK=RW threads so
    # px=threadIdx.x, py=blockIdx.x; ray = orthographic +z at (X0+px*DX, Y0+py*DY); store slot0x300={prim,t}
    # to out[gid], gid=py*RW+px. Persistent regs R80..R91 (survive the traversal which only touches <=R34).
    f_0=0; f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=0x3a83126f; f_tmax=0x42c80000
    def _fbits(name, dflt):
        v=os.environ.get(name, dflt)
        return int(v,0) if str(v).startswith('0x') else struct.unpack('<I',struct.pack('<f',float(v)))[0]
    RW=int(os.environ.get('RW','64'))
    X0=_fbits('RX0','-0.09'); Y0=_fbits('RY0','-0.09'); DX=_fbits('RDX','0.003'); DY=_fbits('RDY','0.003')
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0); _noff=int(os.environ.get('NODEOFF','0x700'),0)
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388)]+[NOP]*4
    entry+=[s2r_tid(80), s2r_ctaid(81)]                                                           # px,py (persist across traversal)
    entry+=[mov(86,X0),mov(87,DX),mov(88,Y0),mov(89,DY)]                                          # ray-config consts (fill s2r latency)
    entry+=[i2f(84,80), i2f(85,81)]                                                               # (float)px,(float)py
    entry+=[(iadd64_imm(24,40,_noff)[0], (iadd64_imm(24,40,_noff)[1] & ~(0xf<<41)) | (6<<41)), (lop3_or(25,25,_ntag) if _ntag else NOP), mov(26,0),mov(27,0)]  # node
    _rcw=lambda n,d:int(os.environ.get(n,str(d)),0)   # env-overridable control words (mode-flag RE)
    entry+=[mov(14,_rcw('C14',0xff030207)),mov(15,_rcw('C15',0x50455428)),mov(16,_rcw('C16',0x00ff0000)),mov(17,_rcw('C17',0)),mov(22,_rcw('C22',0xff030407)),mov(23,_rcw('C23',0x50400428))]  # ctrl
    _oz=int(os.environ.get('OZ',str(f_m1)),0)                                                     # ray origin z (env-overridable: sweep entry-t w/ FIXED BVH)
    entry+=[mov(18,_oz),mov(19,f_tmin),mov(20,f_p1),mov(21,f_tmax),mov(12,0),mov(13,0)]            # origin z/tmin, dir z/tmax, dir x/y
    entry+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                                              # transform
    entry+=[ffma(10,84,87,86), ffma(11,85,89,88)]                                                 # R10=rx=px*DX+X0, R11=ry=py*DY+Y0 (i2f latency hidden by the setup above)
    # EOSS: in-vivo origin SHIFT. R10=origin.x is a CLEAN float here; add a constant to it right
    # before TTUST[0x0] stores it -> the whole camera translates. FADD write-barrier hi (0x002fca)
    # + several setup instrs before the store cover the latency. (Env EOSS_OX_SHIFT / EOSS_OY_SHIFT = float.)
    if os.environ.get('EOSS_OX_SHIFT'):
        entry.append(fadd_imm(10,10,struct.unpack('<I',struct.pack('<f',float(os.environ['EOSS_OX_SHIFT'])))[0]))
    if os.environ.get('EOSS_OY_SHIFT'):
        entry.append(fadd_imm(11,11,struct.unpack('<I',struct.pack('<f',float(os.environ['EOSS_OY_SHIFT'])))[0]))
    raw=open("mode_0xe_block.bin","rb").read()
    block=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)
        block.append((lo,hi))
    # MFUSE_FRONTIER=1 (STEP-1, opt-in): reproduce the driver's FULLER fused block ordering. The driver's
    # traversal_mttu reads the SIX TTULD result slots in the order {0x300,0x310,0x320,0x380,0x3c0,0x3d0}
    # with 0x300 read FIRST (immediately after TTUGO) and a 17-count MFUSE. Our default mode_0xe_block reads
    # only 5 slots (no 0x310) with 0x300 LAST. This variant REORDERS the fused TTULDs to the driver order,
    # ADDS the 0x310 read (->R60, a survivor reg), and rewrites the MFUSE count to cover them -- so the four
    # frontier slots are read in-macro in the driver's exact sequence, not just among our tail-ordered reads.
    # Destination regs for {0x300,0x320,0x380,0x3c0,0x3d0} are UNCHANGED (R18,R24,R22,R10,R14) so the existing
    # RENDER_DUMP4 tail dumps the same slots; 0x310->R60 is dumped as the extra word.
    if os.environ.get('MFUSE_FRONTIER'):
        def _ttuld(slot,rd,hi): return (((slot&0xffff)<<40)|((rd&0xff)<<16)|0x73d2, hi)
        # keep each slot's original hi-word (scoreboard/stall) from our block; supply 0x310 a hi word
        # matching our other TTULDs (write-scoreboard + fixed-latency wait like slot 0x320).
        _hi={}
        for lo,hi in block:
            if (lo&0xfff)==0x3d2: _hi[(lo>>40)&0xffff]=hi
        _hi.setdefault(0x310, 0x000f2200000e00ff)   # same shape as 0x320's TTULD hi word
        # driver order: 0x300 first, then 0x310,0x320,0x380,0x3c0,0x3d0
        order=[(0x300,18),(0x310,60),(0x320,24),(0x380,22),(0x3c0,10),(0x3d0,14)]
        head=[b for b in block if (b[0]&0xfff)!=0x3d2]   # TTUOPEN,MFUSE,TTUSTs,TTUGO (drop old TTULDs)
        gi=max(k for k,(lo,hi) in enumerate(head) if (lo&0xfff)==0x3d3)   # TTUGO index in head
        lds=[_ttuld(s,r,_hi[s]) for s,r in order]
        block=head[:gi+1]+lds+head[gi+1:]
        # rewrite MFUSE count = #fused instrs from just-after-MFUSE through the last TTULD (driver convention)
        mfi=next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x9d4)
        lti=max(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d2)
        cnt=lti-mfi
        mlo,mhi=block[mfi]; block[mfi]=((mlo & ~(0x1f<<40))|((cnt&0x1f)<<40), mhi)
        sys.stderr.write("MFUSE_FRONTIER: driver-order TTULDs {0x300,0x310,0x320,0x380,0x3c0,0x3d0}  MFUSE count=%d\n"%cnt)
elif _mode == 'raycast_buf':
    # ARBITRARY-RAY buffer caster: each thread reads its ray record (7 floats) from a rays buffer (3rd param
    # @c[0x0][0x390]) and casts it through the mode_0xe TTU block, storing the HIT WORD R18 to out[gid] (u32).
    # gid = ctaid*RW + tid (RW=threads/block; MATCHES render's gid=py*RW+px with py=ctaid,px=tid).
    # Persist gid in R80 and the ray-record address in R82:R83 (survive the traversal which only touches <=R34).
    RW=int(os.environ.get('RW','256'))
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0); _noff=int(os.environ.get('NODEOFF','0x700'),0)
    # rays buffer base comes via coreParams c[0x3][0x100] (runner writes it there) -> avoids adding a 3rd kernel
    # param (which would overflow the 0x390-byte constant0 param bank -> CU 701). AS/out are the normal 2 params.
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]           # R40:41 AS, R100:101 out, R96:97 rays_base
    # BUF_TALLY needs the desc[UR6] descriptor for the REDG atomic tally; load it in place of one NOP so the
    # default (flag unset) layout stays byte-identical (still 3 padding slots).
    entry += ([ldcu64_ur6(), NOP, NOP] if os.environ.get('BUF_TALLY') else [NOP]*3)
    entry+=[s2r_tid(80), s2r_ctaid(81), mov(76,0), mov(77,0)]                                  # tid(wsb0), ctaid(wsb3), zero pair for imad_wide Rc
    # Setup order MATCHES render (node/ctrl/transform FIRST, ray inputs LAST right before TTUOPEN) so the TTU
    # pipeline sees the same issue schedule render uses (render survives a block whose rays all miss; an earlier
    # ray-first ordering did not -> whole launch failed when block 0 all-missed).
    entry+=[(iadd64_imm(24,40,_noff)[0], (iadd64_imm(24,40,_noff)[1] & ~(0xf<<41)) | (6<<41)), (lop3_or(25,25,_ntag) if _ntag else NOP), mov(26,0),mov(27,0)]  # node
    _cw=lambda n,d:int(os.environ.get(n,str(d)),0)   # control-word regs (env-overridable for the mode/flag sweep)
    entry+=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428))]  # ctrl
    entry+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                                           # transform
    entry+=[mov(19,int(os.environ.get('TMIN','0x3a83126f'),0))]                                # R19 = tmin (default 0.001f, matches render f_tmin)
    entry+=[waitsb(0x9)]                                                                       # wait S2R scoreboards 0 (tid) and 3 (ctaid) before use
    entry+=[imad_wide(78,81,RW,76)]                                                            # R78:R79 = ctaid*RW + 0  (R78 low = ctaid*RW)
    entry+=[iadd3_rr(80,78,80)]                                                                # R80 = gid = ctaid*RW + tid
    entry+=[NOP, NOP]                                                                          # cover IADD3 R80 write latency before IMAD.WIDE reads it (else stale gid=tid -> non-first block reads rec[tid])
    # BUF_TALLY=1: FUSE the per-config atomic verdict tally into THIS single launch. Record grows 28->32 bytes
    # (an 8th u32 = configIdx appended, host-side). On HIT the tail does REDG out[configIdx]+=1 (like the
    # OptiX RAYO atomicAdd(hitBuffer[config])) so the 737k->128 verdict is produced ON DEVICE in one launch --
    # no host-side numpy tally. The TTU traversal itself is byte-for-byte the deterministic raycast_buf path
    # (NOT the hanging FK-inlined raycast_fk path). configIdx survives the TTU block in R70 (block writes only
    # R10/R14/R18/R22/R24/R28-R34). Default (flag unset) => stride 28, byte-identical to before.
    _buf_tally = os.environ.get('BUF_TALLY')
    # NODEBUF=1 (software-stack loop): record grows to 32B; the 8th u32 = a PER-PIXEL node offset (relative to the
    # AS base). node = AS + node_off (overrides the uniform NODEOFF below). With C15 bit12 (bottom-level start,
    # C15=0x50454428) this lets a host-wavefront driver point each pixel's TTUGO at an arbitrary BLAS complet =
    # the software continuation loop (unbounded host stack, no HW short-stack drops). Read into R71 (survives the
    # TTU block, which writes only R10/R14/R18/R22/R24/R28-R34).
    _nodebuf = os.environ.get('NODEBUF')
    _rec_stride = 32 if (_buf_tally or _nodebuf) else 28
    entry+=[imad_wide(82,80,_rec_stride,96)]                                                   # R82:R83 = R96:R97 + gid*stride (ray record addr)
    # LDG 7 floats LAST: [+0]->R10 ox,[+4]->R11 oy,[+8]->R18 oz,[+12]->R12 dx,[+16]->R13 dy,[+20]->R20 dz,[+24]->R21 tmax
    # All 7 share write-scoreboard 0 (the TTU block writes scoreboards 1-5; 0 is free). waitsb(0x1) drains them.
    entry+=[ldg32(10,82,0,wsb=0,stall=1), ldg32(11,82,4,wsb=0,stall=1),
            ldg32(18,82,8,wsb=0,stall=1), ldg32(12,82,12,wsb=0,stall=1),
            ldg32(13,82,16,wsb=0,stall=1), ldg32(20,82,20,wsb=0,stall=1),
            ldg32(21,82,24,wsb=0,stall=1)]
    if _buf_tally:
        entry+=[ldg32(70,82,28,wsb=0,stall=1)]                                                 # R70 = configIdx (8th u32), survives the TTU block
    if _nodebuf:
        entry+=[ldg32(71,82,28,wsb=0,stall=1)]                                                 # R71 = per-pixel node offset (8th u32)
    entry+=[waitsb(0x1)]                                                                       # wait write-scoreboard 0 -> all 7 loads retired
    entry+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                                           # transform
    if _nodebuf:
        entry+=[imad_wide(24,71,1,40), (lop3_or(25,25,_ntag) if _ntag else NOP), mov(26,0),mov(27,0)]  # node = AS + per-pixel node_off (overrides uniform NODEOFF)
    # PAYLOAD=K: inline SM-compute payload = K data-dependent FFMAs on a persistent accumulator R84 (seeded from
    # ray ox R10 so it is NOT dead-code-eliminated), with constants in R85/R86. R84..R86 survive the TTU block
    # (which writes only R10/R14/R18/R22/R24) and the tail addr regs (R90/R91). acc = fma(acc,k1,k2) x K.
    # The async TTU (proven: legal to compute between TTUGO/TTULD) + heavy oversubscription (737k threads) lets
    # the CUDA scheduler overlap this compute across warps with the RT-unit traversal. acc is folded into the
    # OUTPUT (tail) so ptxas/runner cannot DCE it, while R18 (the HIT word) is left untouched -> verdicts exact.
    _payload=int(os.environ.get('PAYLOAD','0'))
    if _payload>0:
        entry+=[movr(84,10), mov(85,0x3f800001), mov(86,0x3dcccccd)]                           # R84=acc<-ox (data-dep), k1=1.0000001, k2=0.1
        entry+=[ffma(84,84,85,86) for _ in range(_payload)]                                    # K x acc = acc*k1 + k2 (SM FMA pipe)
    # NOTTU=1: skip the TTU traversal block entirely -> time the compute payload ALONE (compute-only baseline).
    # R18 keeps its loaded value (ray oz bits); verdicts are meaningless here and not checked by the sweep.
    _nottu=os.environ.get('NOTTU')
    if _nottu:
        block=[]
    else:
        raw=open("mode_0xe_block.bin","rb").read()
        block=[]
        for i in range(0,len(raw),16):
            lo,hi=struct.unpack_from("<QQ",raw,i)
            if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)
            block.append((lo,hi))
        # PROBE_SLOTS (TASK1): read extra TTU result slots into survivor regs R60,R62,R64,R66,R68,R58
        # (block writes only R10/R14/R18/R22/R24/R28-R34, so these survive). Inserted right after the
        # last TTUGO (0x3d3), before the existing TTULDs. Dumped via DUMP_PROBE in the tail.
        _probe=os.environ.get('PROBE_SLOTS')
        if _probe:
            def ttuld_p(slot,rd): return (((slot&0xffff)<<40)|((rd&0xff)<<16)|0x73d2, 0x000e6200000e0014)
            pslots=[int(x,0) for x in _probe.split(',')]
            pregs=[60,62,64,66,68,58]
            gi=max(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d3)
            block=block[:gi+1]+[ttuld_p(s,pregs[i]) for i,s in enumerate(pslots)]+block[gi+1:]
            # bump MFUSE fused-instruction count (instr with op 0x9d4, bits40:44) to cover the inserted TTULDs
            mfi=next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x9d4)
            lti=max(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d2)
            cnt=lti-mfi
            mlo,mhi=block[mfi]; block[mfi]=((mlo & ~(0x1f<<40))|((cnt&0x1f)<<40), mhi)
    # WS_FKCOEXIST (DE-RISK for the persistent warp-spec megakernel): route warps by warp-id so TTU-warps run
    # the byte-identical raycast_buf traversal while FK-warps run FK code the TTU-warps NEVER execute. The
    # question this answers: does FK code merely CO-RESIDENT in the kernel (present in the FK-warps' path,
    # predicated OFF for the TTU-warps) perturb the layout-sensitive mode_0xe block (hang/FP/FN), or is the
    # perturbation EXECUTION-driven (green light for the megakernel)?
    #   P0 = (tid & 0x20) != 0.  TTU-warps = P0 false -> traverse @!P0 (0x8).  FK-warps = P0 true -> FK @P0 (0x0).
    # All lanes of a warp share bit5(tid) -> warp-uniform predicate -> NO intra-warp divergence (no BRA/BSSY).
    # The shared entry (ray-record load, gid, ctrl setup) is UNPREDICATED: harmless for FK-warps (they ignore
    # the loaded ray regs and load their own FK inputs). The TTU block and the STORE tail are @!P0 (TTU-warps
    # only) so FK-warps never traverse and never clobber out[gid]. R71 = warp-test scratch (unused in raycast_buf,
    # outside the mode_0xe block write set R10/R14/R18/R22/R24/R28-R34 and the tail regs).
    if os.environ.get('WS_FKCOEXIST'):
        # WS_FK_NEVER: force P0 to test (tid & 0x0)!=0 == always-false, so the @P0 FK code is PRESENT in the
        # binary but NO warp ever executes it. Distinguishes PRESENCE/encoding of the FK instructions from
        # FK-warp EXECUTION contention as the perturbation source.
        _ws_mask = 0x0 if os.environ.get('WS_FK_NEVER') else 0x20
        entry = entry + [s2r_tid(71), lop3_p0_and(71,_ws_mask)]             # P0 = FK-warp (tid&0x20), or always-false
        entry += [waitsb(0x1)]                                             # drain S2R scoreboard 0 before the predicate settles
        # Predicate the TTU block @!P0 (TTU-warps only). WS_BLOCK_NOPRED: leave the block UNPREDICATED (all warps
        # traverse) to isolate whether it is the added-code layout OR the TTU-primitive PREDICATION that perturbs
        # the mode_0xe block. The TTU-primitive opcodes (TTUGO 0x3d3 / TTUST 0x3d1 / TTULD 0x3d2 / MFUSE 0x9d4)
        # may not tolerate a guard predicate. WS_BLOCK_PRED_SAFE: predicate ONLY the non-TTU-primitive block
        # instructions, leaving the fused TTU ops at PT.
        _prims={0x3d1,0x3d2,0x3d3,0x9d4}
        if os.environ.get('WS_BLOCK_NOPRED'):
            pass                                                          # block stays PT for all warps
        elif os.environ.get('WS_BLOCK_PRED_SAFE'):
            block = [(b if (b[0]&0xfff) in _prims else pred(b,0x8)) for b in block]
        else:
            block = [pred(b,0x8) for b in block]                          # default: TTU traversal @!P0 (all block instrs)
        # FK-warp code @P0. Read the same 32B ray record (R82:R83 already points at it), reinterpret the first
        # 3 floats as llo and the next 3 as lld, apply a 3x3 identity-ish rotation via FFMA (M held in immediate
        # consts so the FK arithmetic + rsqrt normalize + a store are ALL present in the binary), normalize, and
        # STORE the world ray to a per-thread scratch slot in out (offset past the 128-verdict region so it can
        # never collide with a TTU-warp verdict). This is a faithful stand-in for the megakernel's FK-warp path:
        # 18 FFMA (M*llo, M*lld) + rsqrt-normalize + 6 stores = the real FK cost, co-resident but @P0.
        _ws_depth=int(os.environ.get('WS_FK_DEPTH','1'))                   # repeat the FK body to bulk up co-resident FK code
        import struct as _stfk
        def _fb(x): return _stfk.unpack("<I",_stfk.pack("<f",x))[0]
        fk=[]
        # M as immediate consts in R48..R59 (row-major 3x4; a mild rotation+translation, non-identity so ptxas
        # cannot fold it away). Loaded once (they persist; FFMAs below read them).
        _M=[0.9848,-0.1736,0.0,0.1, 0.1736,0.9848,0.0,-0.2, 0.0,0.0,1.0,0.05]
        fk+=[mov(48+i,_fb(_M[i])) for i in range(12)]
        # llo -> R64/65/66, lld -> R67/68/69 (reload the record; FK-warps read their own inputs).
        fk+=[ldg32(64,82, 0,wsb=0), ldg32(65,82, 4,wsb=0), ldg32(66,82, 8,wsb=0),
             ldg32(67,82,12,wsb=0), ldg32(68,82,16,wsb=0), ldg32(69,82,20,wsb=0)]
        fk+=[waitsb(0x1)]
        for _ in range(_ws_depth):
            # world_o = M*llo (rot+trans) -> R10w/R11w/R18w in scratch regs R60/R61/R62; world_d = M_rot*lld -> R63/R72/R73.
            fk+=[ffma(60,48,64,51), ffma(61,52,64,55), ffma(62,56,64,59)]  # stage: += M[0/4/8]*llox + trans
            fk+=[ffma(60,49,65,60), ffma(61,53,65,61), ffma(62,57,65,62)]  # += M[1/5/9]*lloy
            fk+=[ffma(60,50,66,60), ffma(61,54,66,61), ffma(62,58,66,62)]  # += M[2/6/10]*lloz
            fk+=[ffma(63,48,67,255), ffma(72,52,67,255), ffma(73,56,67,255)]# dir stage0
            fk+=[ffma(63,49,68,63), ffma(72,53,68,72), ffma(73,57,68,73)]  # dir stage1
            fk+=[ffma(63,50,69,63), ffma(72,54,69,72), ffma(73,58,69,73)]  # dir stage2
            # normalize dir (rsqrt) -- the exact op family that made the INLINE FK path non-terminate; here it is
            # present but ONLY the FK-warps execute it. WS_FK_NORSQ: skip the rsqrt/fmul (FFMA-only body) to test
            # whether the SFU (MUFU.RSQ) contention is the interference source.
            if not os.environ.get('WS_FK_NORSQ'):
                fk+=[ffma(74,63,63,255)]; fk+=[NOP,NOP]
                fk+=[ffma(74,72,72,74)];  fk+=[NOP,NOP]
                fk+=[ffma(74,73,73,74)];  fk+=[NOP,NOP]
                fk+=[mufu_rsq(74,74)]; fk+=[waitsb(0x1)]
                fk+=[fmul(63,63,74), fmul(72,72,74), fmul(73,73,74)]
        # store world ray to per-thread scratch: out_base + WS_FK_OUTOFF + gid*32 (a dedicated region past the
        # verdict area so FK stores can NEVER alias a TTU-warp's verdict). gid=R80. Store is real (not DCE'd) so
        # the full FK path incl. STG is exercised -- a faithful stand-in for the megakernel FK-warp side-effect.
        # WS_FK_NOSTG: skip the FK STG stores (compute-only FK body) to test whether the STG/MIO memory traffic
        # of the FK-warps is the interference source vs the FFMA/SFU compute.
        if not os.environ.get('WS_FK_NOSTG'):
            if os.environ.get('WS_FK_STS'):
                # THE STS INTERFERENCE TEST: store the FK world-ray record to SHARED memory (LSU/shared path)
                # instead of GLOBAL (STG -> MIO/L2). This is the real megakernel handoff traffic (FK-warps STS the
                # ray record -> barrier -> TTU-warps LDS it). Question: does shared-memory store traffic perturb the
                # co-scheduled mode_0xe TTU block the way GLOBAL STG did (FN0/FP1 non-det), or is it CLEAN?
                # Per-lane shared byte offset = (gid & 63)*32  (tid within a 64-lane block; carveout = 64*32 = 2048B,
                # allocated per-block via the runner's SMEM_BYTES launch config). Reuse imad_wide to form the offset:
                # low word of (tid*32 + 0) is the byte offset (< 2048, fits the 32-bit STS address reg R94).
                fk+=[lop3_and(93,80,0x3f)]; fk+=[NOP,NOP]                 # R93 = tid = gid & 63
                fk+=[imad_wide(94,93,32,76)]; fk+=[NOP,NOP]              # R94 = tid*32  (R76:R77=0 pair reused as +0)
                fk+=[sts32(94,60,0,waitall=True), sts32(94,61,4), sts32(94,62,8),
                     sts32(94,63,12), sts32(94,72,16), sts32(94,73,20)]
                fk+=[waitsb(0x3f)]
            else:
                _ws_off=int(os.environ.get('WS_FK_OUTOFF','0x8000000'),0)   # default 128MB past out base
                fk+=[imad_wide(90,80,32,100)]; fk+=[NOP,NOP]
                fk+=[stg32(90,60,_ws_off,waitall=True), stg32(90,61,_ws_off+4), stg32(90,62,_ws_off+8),
                     stg32(90,63,_ws_off+12), stg32(90,72,_ws_off+16), stg32(90,73,_ws_off+20)]
                fk+=[waitsb(0x3f)]
        # WS_FK_NOP: replace the FK body with the SAME NUMBER of NOPs (control for "is it the FK INSTRUCTIONS or
        # just equal-length co-resident code?"). If NOPs-of-equal-count also perturb -> pure code-length/layout;
        # if only real FK perturbs -> the specific instructions (even predicated off) matter.
        if os.environ.get('WS_FK_NOP'):
            fk = [NOP]*len(fk)
        # WS_FK_NNOP=K: co-resident code = exactly K NOPs @P0 (graduated threshold sweep for "how few added
        # instructions perturb the mode_0xe block?").
        if os.environ.get('WS_FK_NNOP'):
            fk = [NOP]*int(os.environ['WS_FK_NNOP'])
        # WS_FK_NONE: warp-route + predicate the TTU block @!P0 + gate the store @!P0, but add ZERO co-resident
        # code. Isolates the PREDICATION/routing itself from the added-code layout shift. If this is CLEAN and
        # only adding code breaks it -> the perturbation is the extra instructions (layout), not the routing.
        if os.environ.get('WS_FK_NONE'):
            fk = []
        _ws_ninstr = len(fk)
        # WS_FK_BEFORE: place the co-resident FK code BEFORE the TTU block instead of after (does upstream vs
        # downstream co-residence differ? tests whether it's the block's PREDECESSOR layout specifically).
        _fk_pred = [pred(x,0x0) for x in fk]                  # all @P0 (FK-warps only)
        if os.environ.get('WS_FK_BEFORE'):
            block = _fk_pred + block
        else:
            block = block + _fk_pred                          # append AFTER the TTU block (default)
        # the STORE tail must be gated @!P0 so FK-warps do not overwrite a TTU-warp's verdict (set via _ws_gate).
        # WS_NOGATE: leave the store UNGATED (all warps store) -> isolates whether the store-gate predicate or
        # the entry routing setup is responsible for a 0-hit result.
        _ws_fkcoexist_gate = not os.environ.get('WS_NOGATE')
    else:
        _ws_fkcoexist_gate = False
elif _mode == 'raycast_fk':
    # FUSED FORWARD-KINEMATICS + TRAVERSAL + TALLY: each thread reads a 76-byte FK record
    #   [llo(3f), lld(3f), M(12f 3x4 row-major), configIdx(u32)]  from the rays buffer (c[0x3][0x100]),
    # does the FK inline (world_o = M*llo (rot+trans); world_d = M_rot*lld (rot only)), casts the ray through
    # the mode_0xe TTU block, and on HIT atomically increments out[configIdx] (REDG.E.ADD desc[UR6]).
    # This is the on-device analog of the OptiX RAYO pipeline's per-config atomicAdd(hitBuffer[config]).
    # Register plan (TTU block writes only R10/R14/R18/R22/R24/R28-R34, so R48+ survive it):
    #   gid->R80, configIdx->R81 (persist across TTU); rec addr->R82:R83;
    #   llo->R64/65/66, lld->R67/68/69, M0..M11->R48..R59; FK results go into the TTU ray regs
    #   R10(ox),R11(oy),R18(oz) origin, R12(dx),R13(dy),R20(dz) dir.
    #   (gid arithmetic is byte-identical to raycast_buf: gid stays in R80, no movr indirection.)
    RW=int(os.environ.get('RW','48'))
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0); _noff=int(os.environ.get('NODEOFF','0x700'),0)
    _fk_reload=os.environ.get('FK_RELOAD')   # approach (b): FK -> STG world-ray to scratch -> raycast_buf-identical LDG prologue -> block
    # FK_CULL: ON-DEVICE BROAD-PHASE. 2-D grid, blockIdx.y = (cfg,link) pair, blockIdx.x*RW+tid = edge index.
    # The fk_cull_table kernel (runner FK_CULL=1) wrote a 64B record per pair at coreParams[0x108]:
    #   [M'(12 f32) @0 | cfg u32 @48 | mask u32 @52 | edges_ptr u64 @56]
    # The runner launches gridDim.y = survivor count; record i is the i-th surviving pair (compacted on device),
    # so the block indexes it directly with ctaid.y. The record's mask is re-checked anyway (uniform block exit).
    # The thread then loads its 24B edge (llo,lld) from the link's static edge list and continues like M_TABLE.
    _fkcull=os.environ.get('FK_CULL')
    # LOWREG=1: compact register map so the kernel fits in 48 registers (template declares 255 = 1 block/SM;
    # 48 -> 5 blocks/SM). The TTU block (mode_0xe_block.bin) names only R10-R35 (decoded: TTUST Rb/Rc and TTULD Rd
    # pairs), so: R2-R9 and R36-R47 hold our persistent state, and the block's control/node/transform registers
    # (R14-R17, R22-R35) serve as PROLOGUE SCRATCH for M' and the edge, being written with their TTU values only
    # after the FK math. Supports the plain M_TABLE and FK_CULL variants (no FK_RELOAD/NOTTU/FK_CONT/DUAL_OPEN).
    _lowreg=os.environ.get('LOWREG')=='1'
    if _lowreg:
        assert not _fk_reload and not os.environ.get('NO_NORM') and not os.environ.get('FK_CONT') \
               and not os.environ.get('DUAL_OPEN') and not os.environ.get('MK11'), "LOWREG: plain M_TABLE / FK_CULL raycast_fk only"
        _mtable=True
        OUT,TAB,REC,EPTR,AS=2,4,6,8,40; CTX,CTY,GID,MSK=36,37,38,39; PRD=EADR=42; CFG=44
        # normalization temporaries reuse the dead TAB pair. NOTE (measured on the RTX 5090): with a declared count
        # of N registers only R0..R(N-3) are usable; touching R46 or R47 at N=48 raises CU 715 illegal instruction.
        TMP=int(os.environ.get('LOWREG_TMP','4')); SAV=int(os.environ.get('LOWREG_SAV','5'))
        M=list(range(22,34)); LLO=(14,15,16); LLD=(17,34,35)
        _cw=lambda n,d:int(os.environ.get(n,str(d)),0)
        entry=[ldcR1(),fralloc(),ldc64_wait(AS,0x380),ldc64(OUT,0x388)]                       # R40:41 AS, R2:3 out
        if not _fkcull: entry+=[ldc64_b3(EPTR,0x138)]                                           # R8:9 rays_base (templates)
        entry+=[ldcu64_ur6()]+[NOP]*2
        entry+=[s2r_tid(GID), s2r_ctaid(CTX)]+([s2r_ctaid_y(CTY)] if _fkcull else [])
        entry+=[waitsb(0x19 if _fkcull else 0x9)]
        _reissue=int(os.environ.get('REISSUE','1'))                                            # chunks per block (straight-line re-issue test)
        entry+=[imad_wide(PRD,CTX,RW*_reissue,255), iadd3_rr(GID,PRD,GID), NOP, NOP]            # gid = ctaid.x*RW*K + tid (edge of chunk 0)
        if _fkcull:
            entry+=[ldc64_b3(TAB,0x108), waitsb(0x1)]
            entry+=[imad_wide(REC,CTY,64,TAB), NOP, NOP]                                        # &rec[ctaid.y]
            entry+=[ldg32(MSK,REC,52,wsb=0), ldg32(CFG,REC,48,wsb=0), ldg32(EPTR,REC,56,wsb=0), ldg32(EPTR+1,REC,60,wsb=0)]
            entry+=[ldg32(M[i],REC,4*i,wsb=0) for i in range(12)]
            entry+=[waitsb(0x1), isetp_ne(MSK,0), NOP, NOP, NOP, NOP, pred(EXIT,0x8)]
            _rev=os.environ.get('REISSUE_REV')=='1'                                            # diagnostic: process chunks in reverse order
            def _edge_loads(k):                                                                 # edge (gid + k*RW) of this pair
                if _rev: k=_reissue-1-k
                if os.environ.get('REISSUE_SAME')=='1': k=0                                     # diagnostic: every chunk traces chunk 0's edges
                seq=[iadd3_imm(TMP,GID,k*RW), NOP, NOP] if k else []
                seq+=[imad_wide(EADR,TMP if k else GID,24,EPTR), NOP, NOP]                      # &edge[...]
                seq+=[ldg32(LLO[0],EADR,0,wsb=0),ldg32(LLO[1],EADR,4,wsb=0),ldg32(LLO[2],EADR,8,wsb=0),
                      ldg32(LLD[0],EADR,12,wsb=0),ldg32(LLD[1],EADR,16,wsb=0),ldg32(LLD[2],EADR,20,wsb=0)]
                return seq+[waitsb(0x1)]
            entry+=_edge_loads(0)
        else:
            entry+=[imad_wide(EADR,GID,32,EPTR), NOP, NOP]                                      # &template[gid] (32B)
            entry+=[ldg32(LLO[0],EADR,0,wsb=0),ldg32(LLO[1],EADR,4,wsb=0),ldg32(LLO[2],EADR,8,wsb=0),
                    ldg32(LLD[0],EADR,12,wsb=0),ldg32(LLD[1],EADR,16,wsb=0),ldg32(LLD[2],EADR,20,wsb=0)]
            LNK=MSK                                                                             # link id (MSK is unused in this variant; TMP would alias TAB)
            entry+=[ldg32(LNK,EADR,24,wsb=0), ldg32(CFG,EADR,28,wsb=0), ldc64_b3(TAB,0x108)]    # link->LNK, cfg->CFG, table
            entry+=[waitsb(0x1)]
            entry+=[imad_wide(REC,CFG,384,TAB), NOP, NOP]
            entry+=[imad_wide(REC,LNK,48,REC), NOP, NOP]                                        # &M'[cfg,link]
            entry+=[ldg32(M[i],REC,4*i,wsb=0) for i in range(12)]
            entry+=[waitsb(0x1)]
        # PREFILTER=1: SM-side conservative segment-vs-box test per ray BEFORE the TTU macro. A ray whose segment
        # AABB misses every target box (RAY: the obstacle boxes, baked as immediates from PF_BOXES, already grown by
        # the caller's epsilon, in the BVH's normalized frame; IAS: the config's robot box from the record) cannot
        # hit anything, so its lane skips the whole TTU block (@!P1 on every block instruction, the mechanism the
        # all-hits EARLYOUT path proved) and is forced to a miss before the tally. Exactness is untouched: only
        # provable misses are skipped. Scratch: R14-R17 and R22-R35 are dead between the FK and the TTU setup.
        _pf=os.environ.get('PREFILTER')=='1'
        _pf_boxes=[]
        if _pf and os.environ.get('PF_BOXES'):
            _v=[float(x) for x in os.environ['PF_BOXES'].split(',')]; assert len(_v)%6==0, "PF_BOXES = lo xyz, hi xyz per box"
            _pf_boxes=[(_v[i:i+3],_v[i+3:i+6]) for i in range(0,len(_v),6)]
        _pf_root=[]; _pf_dbg=None                                                             # PF_ROOT="lo xyz,hi xyz,leaf,byteoff;..." (the root complet's children; prefilter_root_imm)
        if _pf and os.environ.get('PF_ROOT'):
            for _e in os.environ['PF_ROOT'].split(';'):
                _v=_e.split(','); assert len(_v)==8, "PF_ROOT entry = lo xyz, hi xyz, leaf, byte offset"
                _pf_root.append(([float(x) for x in _v[0:3]],[float(x) for x in _v[3:6]],int(_v[6])!=0,int(_v[7],0)))
            assert len(_pf_root)<=12 and sum(1 for k in _pf_root if not k[2])>=1
            _PF_OFF=60                                                                        # per-lane node offset (from AS), read by the node IMAD.WIDE. The whole root prefilter lives OUTSIDE R10-R27: the macro's result loads
            # register map (see _fk_and_setup): the segment box in singles (R45:46 = TMP/SAV and R47 = EBASE are dead between the FK and
            # the normalization; R36/R38 are prologue-only), so that R52-R55 stay free for the entry prefetch and the depth-2 buffers
            _rg=dict(E=(16,17,35),SLO=(45,46,47),SHI=(57,58,36),A=(28,30,32),B=(31,33,34),CNT=(42,43),OFF=_PF_OFF,MX=59,SGN=55,Z=38)
            _pf_d2=int(os.environ['PF_D2'],0) if os.environ.get('PF_D2') else 0              # PF_D2=<byte offset from AS of the per-slot child-box table> (prefilter_d2_h2; built by ray_collision.py)
            _d2sh=os.environ.get('PF_D2_SHARED','1')=='1'                                    # the table is copied to shared memory once per block (LDS.64 instead of LDG.64: the table's lines did not stay in L1 under the unit's traffic)
            if _pf_d2:
                _d2=dict(TADR=42,BUF=((28,29,30,31,32,33),(34,35,52,53,54,55)),M2=38,T=46)    # two 6-register buffers of aligned pairs; CNT (42:43) and SGN (55) are dead after the root tail; T (fp16 path) = SLO.y's register once packed
                _d2f32=os.environ.get('PF_D2_FMT','f16')=='f32'
                assert not (_d2sh and _d2f32), "PF_D2_SHARED needs the fp16 table"
                                                                                              # (0x300 -> R18:19/R26:27, 0x380 -> R22:23, 0x320 -> R10:11, 0x3c0 -> R24:25, 0x3d0 -> R14:15) can land after the tally's drain; a
                                                                                              # value kept there for the ~400 cycles of this chain was corrupted in a few lanes per run (hit counts varied run to run; 2026-10-25).
        def _setup_words():   # the TTU control/node/transform words (all clobbered by the macro's result loads, so rewritten per item)
            return [mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),
                    mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428)),
                    *([iadd3_imm(24,AS,_noff), (lop3_or(25,AS+1,_ntag) if _ntag else movr(25,AS+1))] if os.environ.get('NODE_ADD32')=='1' else   # NODE_ADD32=1 reproduces the bug (checker / paper)
                      [(imad_wide(24,_PF_OFF,1,AS)[0], (imad_wide(24,_PF_OFF,1,AS)[1] & ~(0xf<<41)) | (6<<41)), (lop3_or(25,25,_ntag) if _ntag else NOP)] if _pf_root else   # PF_ROOT: node = AS + per-lane offset (64-bit, as the IAS path)
                      [(iadd64_imm(24,AS,_noff)[0], (iadd64_imm(24,AS,_noff)[1] & ~(0xf<<41)) | (6<<41)), (lop3_or(25,25,_ntag) if _ntag else NOP)]), mov(26,0), mov(27,0),   # node = AS + NODEOFF in 64 bits (IADD.64, latency 6): a 32-bit add dropped the carry once per ~4 GB / NODEOFF runs (rule 11)
                    mov(19,int(os.environ.get('TMIN','0x0'),0)), mov(28,0),mov(30,0),mov(32,0),mov(34,0)]
        def _fk_and_setup(interleave=False):
            # FK: ox=R10 oy=R11 oz=R18 ; dx=R12 dy=R13 dz=R20 (same interleaved Horner chains as the legacy path)
            F=ffma_s                                                                           # stall 1: 6 independent chains interleaved
            s=[F(10,M[2],LLO[2],M[3]), F(11,M[6],LLO[2],M[7]), F(18,M[10],LLO[2],M[11]),
               F(12,M[2],LLD[2],255),  F(13,M[6],LLD[2],255),  F(20,M[10],LLD[2],255)]
            s+=[F(10,M[1],LLO[1],10),   F(11,M[5],LLO[1],11),   F(18,M[9],LLO[1],18),
                F(12,M[1],LLD[1],12),   F(13,M[5],LLD[1],13),   F(20,M[9],LLD[1],20)]
            s+=[F(10,M[0],LLO[0],10),   F(11,M[4],LLO[0],11),   F(18,M[8],LLO[0],18),
                F(12,M[0],LLD[0],12),   F(13,M[4],LLD[0],13),   F(20,M[8],LLD[0],20)]
            s+=[(NOP[0],(NOP[1]&~(0xf<<41))|(int(os.environ.get('PF_FK_NOP','0'))<<41))]*3 if os.environ.get('PF_FK_NOP') else [NOP, NOP, NOP]   # PF_FK_NOP=k: explicit stall k on the three NOPs between the FK and the prefilter (test)
            if os.environ.get('TALLY_WARP','1')=='1': s+=[waitsb(0x8)]                                                 # the previous item's REDG (R58:59 + SAV) has read its registers (long since)
            if _pf and _pf_root:
                # root's child boxes: P1 = overlaps none; R17 = AS-relative node offset of the one internal child it overlaps (else the root)
                # E, A, B, SGN, Z: prefilter scratch (R16/17/28/30-36/38 are dead between the FK and the setup words; R36/R38 are prologue-only);
                # SLO/SHI/MX/OFF/CNT: R52-R60 (never used by this kernel) and R42:43 (the edge-load address, consumed). Nothing in R10-R27.
                s+=prefilter_root_imm((10,11,18),(12,13,20),_pf_root,_noff,**_rg,
                                      dbg=_pf_dbg, d2=(_d2['TADR'],AS,_pf_d2,3 if _d2f32 else 2,_d2sh) if _pf_d2 else None)   # RAY_DUMP: the record address (set by the TRAV_ONLY RAY loop)
                if _pf_d2 and _d2f32: s+=prefilter_d2(_d2['TADR'],_d2['BUF'],_rg['SLO'],_rg['SHI'],_d2['M2'],_rg['MX'])     # the start complet's 12 child boxes from the table (fp32 twin)
                elif _pf_d2: s+=prefilter_d2_h2(_d2['TADR'],_d2['BUF'],_rg['SLO'],_rg['SHI'],_d2['M2'],_rg['MX'],_d2['T'],shared=_d2sh)   # ... in fp16x2 (default), from shared memory
            elif _pf and _pf_boxes:
                # segment = o .. o+d with d still the RAW (unnormalized) edge vector in the BVH frame
                s+=prefilter_boxes_imm((10,11,18),(12,13,20),_pf_boxes,E=(22,23,24),SLO=(25,26,27),SHI=(28,29,30),A=(31,32,33),B=(34,35,14),M=(15,16,17))
            if interleave:
                # same arithmetic; the 15 setup words (independent of it, and the prefilter scratch they overwrite is dead
                # by now) fill the 5-cycle gaps of the |dir| chain instead of NOPs. FMULs at stall 1; the macro's first
                # TTUST that reads them is >= 5 instructions away (TTUOPEN/MFUSE + the 4 NOPs below).
                W=_setup_words()
                s+=[ffma_s(TMP,12,12,255,stall=1)]+W[0:4]+[ffma_s(TMP,13,13,TMP,stall=1)]+W[4:8]+[ffma_s(TMP,20,20,TMP,stall=1)]+W[8:12]
                s+=[movr(SAV,TMP), mufu_rsq(TMP,TMP)]+W[12:15]+[waitsb(0x1)]
                s+=[fmul_s(12,12,TMP), fmul_s(13,13,TMP), fmul_s(20,20,TMP), fmul_s(21,SAV,TMP)]
                return s+[NOP]*4
            # normalize dir, tmax = |dir| (see the legacy path for why; RSQ's scoreboard 0 drained before the block)
            s+=[ffma(TMP,12,12,255), NOP, NOP, ffma(TMP,13,13,TMP), NOP, NOP, ffma(TMP,20,20,TMP), NOP, NOP]
            s+=[movr(SAV,TMP), mufu_rsq(TMP,TMP), waitsb(0x1)]
            s+=[fmul(12,12,TMP), fmul(13,13,TMP), fmul(20,20,TMP), fmul(21,SAV,TMP), NOP, NOP]
            # scratch is dead now: write the TTU control words, node pointer, transform zeros, tmin
            s+=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),
                mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428))]
            s+=[(imad_wide(24,_PF_OFF,1,AS)[0], (imad_wide(24,_PF_OFF,1,AS)[1] & ~(0xf<<41)) | (6<<41)) if _pf_root else (iadd64_imm(24,AS,_noff)[0], (iadd64_imm(24,AS,_noff)[1] & ~(0xf<<41)) | (6<<41)), (lop3_or(25,25,_ntag) if _ntag else NOP), mov(26,0), mov(27,0)]   # 64-bit node add (rule 11); PF_ROOT: per-lane offset
            s+=[mov(19,int(os.environ.get('TMIN','0x0'),0))]
            s+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                                       # transform words (R34 doubled as edge scratch)
            return s+[NOP]*4                                                                   # MOV/IADD3 RAW margin before the TTUSTs read them
        _split=os.environ.get('REISSUE_SPLIT')=='1'                                           # diagnostic: chunk k tallies into out[cfg + k*128]
        def _tally_fast(filler, drain=0x3f):
            # hit = (R18 != miss) AND NOT prefiltered(P1); the atomic's address (out + cfg*4) was computed into REC right after
            # the loads landed, and MSK (=1) was set early, so the tail is: drain -> compare -> REDG. A predicate written by
            # ISETP needs ~13 cycles before a GUARDED MEMORY instruction sees it (5 suffice for ALU consumers): with only 5
            # the REDG used the stale P0 and fired on 31 of 32 lanes. `filler` = independent loop-end moves (not MSK/REC).
            pad=[NOP]*max(0,12-len(filler))
            if os.environ.get('TALLY_OFF')=='1': return [waitsb(drain), isetp_ne_s(18,0xffffffff,0,1,pin=(9 if _pf else 7))]+filler+pad+[NOP]   # diagnostic: no tally at all (results meaningless)
            _twa=36 if os.environ.get('PERSIST_IAS') else 58                                   # REDG address pair: IAS TRAV_ONLY loop R36:37 (ITEM/NIT, prologue-only there); RAY loop R58:59
            if os.environ.get('TALLY_WARP','1' if os.environ.get('TRAV_ONLY')=='1' else '0')=='1':   # default on for the TRAV_ONLY loops (LANE = R61 in both)
                # TALLY_WARP (2026-10-25, default): ONE atomic per warp. All 32 lanes of an item belong to one config, so the warp's hit
                # count (VOTE.ANY ballot of P0 -> POPC) is added by lane 0 alone. The per-lane REDG was the RAY traverse's bottleneck:
                # 65k same-address reductions per launch onto <= 128 words serialized in L2 (traverse 10.3 us; 6.2 with no atomics),
                # which is why halving lanes or items halved the time while removing 82% of the admitted rays (PF_D2) changed nothing.
                # TALLY_WARP=0 restores the per-lane REDG. Spacing: ISETP -> VOTE 13 (predicate read by a non-ALU consumer), VOTE -> POPC
                # 6, POPC = scoreboard 1, ISETP (lane) -> guarded REDG 13.
                # The REDG's address pair is R58:59 (written here, in the ISETP -> VOTE gap) instead of REC, so the loop does not have to
                # wait for the REDG to read its registers before the next item's loads rewrite REC: the read-scoreboard wait moves
                # to the next item's prefilter (R58 is a prefilter register in the PF_ROOT map), where it has long been satisfied.
                return [waitsb(drain), isetp_ne_s(18,0xffffffff,0,1,pin=(9 if _pf else 7))]+filler+[imad_wide(_twa,CFG,4,OUT)]+pad[1:]+[vote_any_r(TMP,0), isetp_ne_s(LANE,0,0,1), _stl(NOP,4), popc(SAV,TMP,wsb=1), waitsb(0x2), _stl(NOP,7), redg_add(_twa,SAV,guard=0x8,rdsb=3)]
            return [waitsb(drain), isetp_ne_s(18,0xffffffff,0,1,pin=(9 if _pf else 7))]+filler+pad+[redg_add(REC,MSK,guard=0x0,rdsb=3)]
        def _tally(k=0):
            # Drain every scoreboard before reading the TTU result R18 (the TTULDs write sb1-5; isetp_ne only
            # waits on sb2). The single-chunk tail got away without it; a replayed macro must not.
            pre=[waitsb(0x3f), NOP, NOP] if os.environ.get('TALLY_DRAIN','1')=='1' else []
            if _pf: pre+=[pred(mov(18,0xffffffff),0x1), NOP, NOP]                                # @P1 prefiltered -> miss
            if _split and k:
                return pre+[iadd3_imm(TMP,CFG,k*128), NOP, NOP, mov(MSK,1), isetp_ne(18,0xffffffff), imad_wide(EADR,TMP,4,OUT), NOP, NOP, NOP, redg_add(EADR,MSK,guard=0x0)]
            return pre+[mov(MSK,1), isetp_ne(18,0xffffffff), imad_wide(EADR,CFG,4,OUT), NOP, NOP, NOP, redg_add(EADR,MSK,guard=0x0,rdsb=3)]
        def _block():
            if os.environ.get('PF_NOBLOCK')=='1': return []                                      # diagnostic: no TTU block at all (SM-loop floor)
            _raw=open("mode_0xe_block.bin","rb").read(); _b=[]
            for _i in range(0,len(_raw),16):
                _lo,_hi=struct.unpack_from("<QQ",_raw,_i)
                if (_lo&0xfff)==0x3d1: _lo=(_lo & ~(0xf<<12))|(0x7<<12)
                if _pf: _lo=(_lo & ~(0xf<<12))|(0x9<<12)                                        # @!P1: prefiltered lanes skip the macro
                _b.append((_lo,_hi))
            _trim=os.environ.get('MACRO_TRIM')
            _sess=os.environ.get('MACRO_SESSION')=='1'
            if _sess:
                # MACRO_SESSION=1 (NEGATIVE PROBE, 2026-10-18, keep for the record): ONE session per thread. The prologue opens
                # it and stores the two control words once (_session_prologue); each item is a fused group of the slots that
                # change (0x40, 0x50, 0x200; MS_ALLST=1: all five) + TTUGO + a NON-closing TTULD 0x300 (bit 74 clear); the exit
                # path closes with MFUSE(1)+TTUCLOSE (TTUCLOSE outside a fused group = illegal instruction; MS_NOCLOSE=1 skips).
                # RESULT: only the FIRST walk of a session is correct; every later TTUGO in the same session returns wrong
                # results even with all five slots re-stored -> a session is one walk; the non-closing TTULD form lets the
                # result reads span fused groups, not walks; a re-issue needs TTUOPEN. Implies MACRO_TRIM=stores.
                _trim='stores'
            if _trim and _trim not in ('0','none',''):
                # MACRO_TRIM=loads: opaque walks never return state, so keep only the 0x300 load (hit word + barycentrics; it is
                # the block's last instruction already) and drop 0x380/0x3c0/0x3d0/0x320; =stores: also drop the three instance-path
                # stores (0x100/0x180/0x190, zero for a direct BLAS start). The fuse count is recomputed (instructions after
                # TTUMACROFUSE through the last TTULD): 14 -> 10 -> 7.
                drop={0x380,0x3c0,0x3d0,0x320} | ({0x100,0x180,0x190} if _trim=='stores' else set())
                _b=[(lo,hi) for lo,hi in _b if not ((lo&0xfff) in (0x3d1,0x3d2) and ((lo>>40)&0xffff) in drop)]
                if _sess:
                    _b=[(lo,hi) for lo,hi in _b if (lo&0xfff)!=0x3d0 and (os.environ.get('MS_ALLST')=='1' or not ((lo&0xfff)==0x3d1 and ((lo>>40)&0xffff) in (0x000,0x080)))]   # MS_ALLST=1: keep the control stores per item
                    if os.environ.get('MS_LDCLOSE')!='1': _b=[(lo, hi & ~(1<<10)) if (lo&0xfff)==0x3d2 else (lo,hi) for lo,hi in _b]   # no_close (MS_LDCLOSE=1: bisection)
                mfi=next(k for k,(lo,hi) in enumerate(_b) if (lo&0xfff)==0x9d4); lti=max(k for k,(lo,hi) in enumerate(_b) if (lo&0xfff)==0x3d2)
                cnt=lti-mfi; lo,hi=_b[mfi]; _b[mfi]=((lo & ~(0x1f<<40))|((cnt&0x1f)<<40), hi)
                print(f"MACRO_TRIM={_trim}{' SESSION' if _sess else ''}: {len(_b)} instructions, fuse count {cnt}")
            return _b
        def _session_prologue():   # TTUOPEN + fused {TTUST 0x000, TTUST 0x080} (control words from R14:17 / R22:23, set just before)
            _raw=open("mode_0xe_block.bin","rb").read(); _w=[struct.unpack_from("<QQ",_raw,_i) for _i in range(0,len(_raw),16)]
            _open=_w[0]; _mf=_w[1]; _st=[(lo|(0x7<<12),hi) for lo,hi in _w if (lo&0xfff)==0x3d1 and ((lo>>40)&0xffff) in (0x000,0x080)]
            _mf=((_mf[0] & ~(0x1f<<40))|(2<<40), _mf[1])
            return [_open,_mf]+_st
        TTUCLOSE=((0x300<<40)|(0xff<<16)|0x73d2, 0x000f6400000e04ff)   # EoSS ttuclose_: TTULD opcode, bit 74 (close) set, Rd=Rd2=RZ, slot 0x300, write sb 3
        entry+=_fk_and_setup()
        if _reissue>1:
            assert _fkcull, "REISSUE needs FK_CULL"
            for _k in range(1,_reissue):
                # chunk k: previous chunk's block + tally, drain the TTULD scoreboards (their dests get rewritten),
                # reload ALL of M' (the setup wrote node/transform words over R24-R34 and TTULD 0x380 over R22:23),
                # fetch the next edge, redo FK + setup.
                entry+=_block()+_tally(_k-1)+[waitsb(0x3f), NOP, NOP]
                entry+=[ldg32(M[i],REC,4*i,wsb=0) for i in range(12)]
                entry+=_edge_loads(_k)+_fk_and_setup()
        T_INC,T_CFG,T_OUT,T_ADR,T_GID=MSK,CFG,OUT,EADR,GID
        if not os.environ.get("REGCOUNT"): os.environ["REGCOUNT"]="48"
        # ---- PERSIST=1: one fixed 1-D grid; every block loops over the device work list in grid stride ----
        # item i -> {slot, edge_base} at wl+64+i*8; nitems = (cnt0+cnt1)*NCH read from wl+0/+4 (the cull kernel zeroes
        # the counter it is not using). Loop is block-uniform (item depends on ctaid only): no reconvergence needed.
        # Persistent state: OUT 2:3, TAB 4:5, WL 6:7, AS 40:41, ITEM 36, NIT 37, TID 38; per item: REC 48:49,
        # WADDR 50:51, EPTR 8:9, EADR 42:43, CFG 44, TMP 45, SAV 46, EBASE 47, MSK 39. Declares 56 registers.
        _persist=os.environ.get('PERSIST')=='1'
        # PERSIST_IAS=1: the IAS per-config-TLAS cast on the same scaffold. Record (64B, host-built) = {node_off u32 @0,
        # cfg u32 @4}; the rays are WORLD-space obstacle edges {o(3), d(3), L} (28B) at coreParams[0x138] + edge*28,
        # loaded straight into the TTU ray registers (no FK, no normalisation); the node pointer is AS + node_off,
        # i.e. the config's own small TLAS inside the concatenated TLAS file. Any hit tallies out[cfg].
        _pias=os.environ.get('PERSIST_IAS')=='1'
        _pbuf=os.environ.get('PERSIST_BUF')=='1'
        _ppose=os.environ.get('PERSIST_POSE')=='1'
        if _ppose:
            # ---- PERSIST_POSE=1: Isaac Lab RayCaster sensor step fused into the persistent caster ----
            # Input buffer at coreParams[0x138] (RAYS_FILE): E poses of 8 floats {px,py,pz,qx,qy,qz,qw,pad}, then at PP_PATOFF the
            # sensor-frame pattern padded to C*32 entries of 6 floats {sx,sy,sz,dx,dy,dz}. Item e (one warp, 32 rays) = (env e/C,
            # chunk e%C); lane ray r = chunk*32 + lane. PP_ALIGN 1 = yaw (start rotated by the yaw-only rotation, direction
            # fixed), 2 = base (both rotated by the full quaternion, Warp's quat_rotate formula). Output: hit position
            # o + t*d (+inf on miss) as 3 floats at out + (env*R + r)*12, stored only for r < R.
            PGRID=int(os.environ.get('PGRID','680')); NW=PGRID*8; NIT=int(os.environ['PB_NITEMS'])
            C=int(os.environ['PP_C']); RR=int(os.environ['PP_R']); PATOFF=int(os.environ['PP_PATOFF']); ALIGN=int(os.environ.get('PP_ALIGN','1'))
            TMAXB=int(os.environ.get('PP_TMAX',str(0x42c80000)),0)
            _xs=range(0,NIT+NW+64)                                                                   # env = umulhi(e, M) >> sh: smallest exact shift
            _sh,_M=next(((k,-(-(1<<(32+k))//C)) for k in range(0,32) if -(-(1<<(32+k))//C)<(1<<32) and all(((x*-(-(1<<(32+k))//C))>>(32+k))==x//C for x in _xs)),(None,None))
            assert _M is not None, "PERSIST_POSE: no exact division constants"
            E,LANE,TID,G,ADDR,OAD,NITR=36,37,38,39,42,44,4
            PX,PY,PZ,QX,QY,QZ,QW=22,23,24,25,26,27,28; SX,SY,SZ,DX,DY,DZ=29,30,31,32,33,34
            T0,T1,T2,T3,T4,T5,T6=14,15,16,17,19,21,35
            INF=0x7f800000
            def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)
            def _rdsb(insn,sb): return insn[0], (insn[1] & ~(7<<49)) | ((sb&7)<<49)
            def imad_hi(rd,ra,imm): return ((imm&0xffffffff)<<32)|((ra&0xff)<<24)|((rd&0xff)<<16)|0x7827, 0x000fca00078e00ff   # IMAD.HI.U32 Rd, Ra, imm, RZ (nvcc sm_120; stall 5)
            fm=lambda d,a,b: fmul_s(d,a,b,stall=5); fa=lambda d,a,b: fadd_s(d,a,b,stall=5); ff=lambda d,a,b,c: ffma_s(d,a,b,c,stall=5)
            def rot(vx,vy,vz,ox,oy,oz):   # out = v*A + cross(q,v)*B + q*C ; A=T0, B=T1, -q = (R0,R5,R6); scratch T2,T3
                r=[fm(T2,QX,vx), ff(T2,QY,vy,T2), ff(T2,QZ,vz,T2), fa(T2,T2,T2)]                   # C = 2 dot(q,v)
                r+=[fm(T3,6,vy), ff(T3,QY,vz,T3), fm(ox,vx,T0), ff(ox,T3,T1,ox), ff(ox,QX,T2,ox)]   # cross.x = qy vz - qz vy
                r+=[fm(T3,0,vz), ff(T3,QZ,vx,T3), fm(oy,vy,T0), ff(oy,T3,T1,oy), ff(oy,QY,T2,oy)]   # cross.y = qz vx - qx vz
                r+=[fm(T3,5,vx), ff(T3,QX,vy,T3), fm(oz,vz,T0), ff(oz,T3,T1,oz), ff(oz,QZ,T2,oz)]   # cross.z = qx vy - qy vx
                return r
            entry=[ldcR1(),fralloc(),ldc64_wait(AS,0x380),ldc64(OUT,0x388),ldc64_b3(EPTR,0x138)]+[NOP]*2
            entry+=[s2r_tid(TID), s2r_ctaid(E), mov(NITR,NIT), waitsb(0x9)]
            entry+=[lop3_and(LANE,TID,0x1f), shf_r_u32(G,TID,5), _stl(NOP,4)]
            entry+=[imad_imm(E,E,8,G), _stl(NOP,5), isetp_lt_u32(E,NITR,pd=2), _stl(NOP,12)]
            if os.environ.get('PP_WAIT_FLAG') and os.environ.get('PP_EPOCH_OFF'):   # the step's epoch word (AS + offset) -> R46, read once (LDG.STRONG.GPU)
                _eo=int(os.environ['PP_EPOCH_OFF'],0)
                entry+=[(iadd64_imm(46,AS,_eo)[0],(iadd64_imm(46,AS,_eo)[1] & ~(0xf<<41))|(6<<41))]
                _el=ldg32(46,46,0,wsb=0,stall=2); entry+=[(_el[0],(_el[1]&~0xff00)|0xe900), waitsb(0x1), _stl(NOP,2)]
            _msess=os.environ.get('MACRO_SESSION')=='1'
            if _msess:
                _cw0=_setup_words()[:6]; entry+=[_stl(w,1) for w in _cw0]+[_stl(NOP,6)]+(_session_prologue() if os.environ.get('MS_NOPRO')!='1' else [_session_prologue()[0]])+[_stl(NOP,2)]   # MS_NOPRO=1: open only (bisection)
            ibra_exit=len(entry); entry+=[None]
            top=len(entry)
            entry+=[waitsb(0x4)]                                                                     # previous item's stores have read OAD / R28-R30
            entry+=[imad_hi(G,E,_M), _stl(NOP,5), shf_r_u32(G,G,_sh), _stl(NOP,5)]                  # env
            entry+=[imad_imm(TID,G,(-C)&0xffffffff,E), _stl(NOP,5), imad_imm(TID,TID,32,LANE), _stl(NOP,5)]   # r = (e - env*C)*32 + lane
            entry+=[imad_wide(ADDR,G,32,EPTR), imad_wide(OAD,TID,24,EPTR), _stl(NOP,6)]
            _pent=os.environ.get('PP_ENTRY')=='1'
            entry+=[ldg32(PX+k,ADDR,4*k,wsb=0) for k in range(7)]+([ldg32(7,ADDR,28,wsb=0)] if _pent else [])+[ldg32(SX+k,OAD,PATOFF+4*k,wsb=0) for k in range(6)]
            entry+=[waitsb(0x1)]
            if ALIGN==1:
                entry+=[mov(T5,0x3f800000), mov(T6,0xc0000000), mov(T2,0xbf800000)]                 # 1, -2, -1
                entry+=[fm(T0,QW,QZ), ff(T0,QX,QY,T0), fa(T0,T0,T0)]                                  # c0 = 2(qw qz + qx qy)
                entry+=[fm(T1,QY,QY), ff(T1,QZ,QZ,T1), ff(T1,T1,T6,T5)]                               # c1 = 1 - 2(qy^2 + qz^2)
                entry+=[fm(T3,T0,T0), ff(T3,T1,T1,T3), mufu_rsq(T4,T3), waitsb(0x1)]                  # 1/|(c0,c1)|
                entry+=[fm(T1,T1,T4), fm(T0,T0,T4), fm(T4,T0,T2)]                                     # cos yaw, sin yaw, -sin yaw
                entry+=[ff(10,T1,SX,PX), ff(10,T4,SY,10), ff(11,T0,SX,PY), ff(11,T1,SY,11), fa(18,SZ,PZ)]
                entry+=[movr(12,DX), movr(13,DY), movr(20,DZ)]
            else:
                entry+=[mov(T5,0x40000000), mov(T6,0xbf800000)]                                       # 2, -1
                entry+=[fm(T0,QW,QW), ff(T0,T0,T5,T6), fa(T1,QW,QW), fm(0,QX,T6), fm(5,QY,T6), fm(6,QZ,T6)]   # A = 2w^2-1, B = 2w, -q
                entry+=rot(SX,SY,SZ,10,11,18)+[fa(10,10,PX), fa(11,11,PY), fa(18,18,PZ)]
                entry+=rot(DX,DY,DZ,12,13,20)
            _ppf=os.environ.get('PP_PF')=='1'
            if _ppf:
                # Exact reject: the segment o .. o + tmax*d never enters the terrain's z-slab [PP_ZLO, PP_ZHI] (bounds grown by the
                # caller) => the ray misses. P1 = sign of min(zhi, ZHI) - max(zlo, ZLO); P1 lanes skip the macro (@!P1) and write inf.
                ZLO=int(os.environ['PP_ZLO'],0); ZHI=int(os.environ['PP_ZHI'],0)
                entry+=[_stl(NOP,5), mov(T5,TMAXB), mov(T3,0xbf800000), _stl(NOP,4), ff(T0,T5,20,18)]               # z1 = oz + tmax*dz
                entry+=[fmnmx_s(T1,18,T0,0,stall=5), fmnmx_s(T2,18,T0,1,stall=5)]                                    # zlo, zhi
                entry+=[fmnmx_imm_s(T2,T2,ZHI,0,stall=5), fmnmx_imm_s(T1,T1,ZLO,1,stall=5), ff(T0,T1,T3,T2)]          # min(zhi,ZHI) - max(zlo,ZLO)
                entry+=[lop3_p_and(T0,0x80000000,1,stall=5)]
            # PP_ENTRY=1: start the walk at the env's own complet instead of the BLAS root (C15 bit 12 already set for a
            # bottom-level start). Pose word 7 holds the complet's byte offset from AS; it was loaded into R7 with the pose
            # (R7 is dead until movr(7,12) below), node = AS + R7 in 64 bits, and the tag is ORed in >= 5 cycles after the
            # IMAD.WIDE (its high half). The first version loaded the word here into T6 and rewrote the address register R42
            # before any wait on the load: rule 3 (late operand read), an illegal address.
            _pcell=os.environ.get('PP_CELLTAB')=='1'
            if _pcell:
                # PP_CELLTAB=1 (scanner, yaw alignment): a per-LANE start complet from a grid index on the SM. cell = floor((o.xy +
                # side/2) / 0.1) clamped to the terrain, idx = r*M + c; the table at RAYS_FILE + PP_TABOFF holds, per cell, the
                # byte offset (from AS) of the deepest complet covering the cell and its eight neighbours (layout/celltab.py).
                # Float->int by the 1.5*2^23 trick (round to nearest; an edge ray may land in either neighbour, both covered).
                # MOV->FFMA and FADD->IADD3 cross pipes: five cycles (rule 1). The table load is a dependent round trip per item.
                assert ALIGN==1 and not _ppf, "PP_CELLTAB needs yaw alignment and no PP_PF"
                _cx=int(os.environ['PP_CELLC'],0); _mm1=int(os.environ['PP_CELLMAX'],0); _M_=int(os.environ['PP_CELLM']); _tab=int(os.environ['PP_TABOFF'])
                entry+=[_stl(mov(T3,0x41200000),5), _stl(mov(T4,_cx),5), _stl(mov(T2,0x4b400000),5)]           # 10, side*5-0.5, 1.5*2^23
                entry+=[ff(T0,10,T3,T4), ff(T1,11,T3,T4)]                                                        # (x+side/2)*10-0.5
                entry+=[fmnmx_imm_s(T0,T0,0,1,stall=5), fmnmx_imm_s(T1,T1,0,1,stall=5)]                          # max(., 0)
                entry+=[fmnmx_imm_s(T0,T0,_mm1,0,stall=5), fmnmx_imm_s(T1,T1,_mm1,0,stall=5)]                    # min(., M-1)
                entry+=[fa(T0,T0,T2), fa(T1,T1,T2)]                                                              # + 1.5*2^23
                entry+=[_stl(iadd3_imm(T0,T0,(-0x4b400000)&0xffffffff),5), _stl(iadd3_imm(T1,T1,(-0x4b400000)&0xffffffff),5)]   # r, c
                entry+=[_stl(imad_imm(T0,T0,_M_,T1),5), _stl(imad_wide(T2,T0,4,EPTR),6)]                         # idx; &table[idx]
                entry+=[ldg32(7,T2,_tab,wsb=0), _stl(NOP,5), waitsb(0x1)]                                        # entry complet offset
            if _pent or _pcell: entry+=[imad_wide(24,7,1,AS)]
            entry+=[_stl(NOP,5), movr(0,10), movr(5,11), movr(6,18), movr(7,12), movr(42,13), movr(43,20), mov(21,TMAXB)]
            _W0=_setup_words()            # [0:6] control words, [6:8] node lo/hi, [8:10] R26/27 zero, [10] tmin, [11:15] transform-slot zeros
            _node=[] if (_pent or _pcell) else _W0[6:8]; _or=[lop3_or(25,25,_ntag)] if (_pent or _pcell) and _ntag else []
            if _msess: _W=(_W0[:6] if os.environ.get('MS_ALLST')=='1' else [])+_node+_W0[8:11]+_or   # session: control words stored once in the prologue (or per item with MS_ALLST), transform slots never
            elif _pent or _pcell: _W=_W0[:6]+_W0[8:]+_or
            else: _W=_W0
            entry+=_W+[iadd3_imm(E,E,NW), _stl(NOP,4)]
            if os.environ.get('PP_TLAS_STRIDE') and os.environ.get('PP_WAIT_FLAG'):
                # PP_WAIT_FLAG=<slot offset>: spin until the builder running concurrently has set this env's ready flag (LDG.SYS, so
                # the load is not served from a stale L1 line). The structure is first read after the flag: no TTUCCTL needed.
                _ts=int(os.environ['PP_TLAS_STRIDE'],0); _fo=int(os.environ['PP_WAIT_FLAG'],0)
                # R30:31 (address) and R32 (flag) are dead here: the transform slots are not stored by the trimmed macro and the
                # output section rewrites R28-R32 after the walk. (A first version used R16:17, the control word's second pair.)
                entry+=[imad_wide(30,G,_ts,AS), _stl(NOP,6), (iadd64_imm(30,30,_fo)[0],(iadd64_imm(30,30,_fo)[1] & ~(0xf<<41))|(6<<41))]
                _pl=ldg32(32,30,0,wsb=0,stall=2); _pl=(_pl[0],(_pl[1]&~0xff00)|0xe900)                               # LDG.E.STRONG.GPU: L2, never a stale L1 line
                _lbl=len(entry); entry+=[_pl, waitsb(0x1)]
                if os.environ.get('PP_EPOCH_OFF'): entry+=[((46<<32)|(32<<24)|(32<<16)|0x7212, 0x000fe200078e3cff), _stl(NOP,5)]   # LOP3 R32 = R32 ^ R46 (0 when ready)
                entry+=[isetp_ne_s(32,0,pd=2,stall=13)]
                _bo=int(os.environ.get('PP_WAIT_BACKOFF','0'))                                                    # PP_WAIT_BACKOFF=k: k NOPs of 15 cycles between polls
                _bk2=[_stl(NOP,15)]*_bo
                _gd=0x2 if os.environ.get('PP_EPOCH_OFF') else 0x8|2                                            # epoch: loop while flag^epoch != 0 (@P2); legacy: while flag == 0 (@!P2)
                entry+=_bk2+[pred(bra((_lbl-(len(entry)+len(_bk2)+1))*16),_gd), _stl(NOP,2)]                    # not ready yet, poll again
            if os.environ.get('PP_TLAS_STRIDE'):
                # moving meshes: start at env's own device-built TLAS (AS + env*stride + root), not at the shared BLAS
                _ts=int(os.environ['PP_TLAS_STRIDE'],0); _tr=int(os.environ.get('PP_TLAS_ROOT','0x780'),0)
                entry+=[imad_wide(24,G,_ts,AS), _stl(NOP,5), _stl(iadd64_imm(24,24,_tr),6), (lop3_or(25,25,_ntag) if _ntag else NOP), _stl(NOP,5)]   # 64-bit add: the root offset may carry into R25
            _bk=_block()
            if _ppf: _bk=[((lo & ~(0xf<<12))|(0x9<<12), hi) for lo,hi in _bk]                                    # @!P1 on the whole macro
            if os.environ.get('PP_CCTL')=='1': entry+=[(0x00000000000073d5,0x000fec0000010000),_stl(NOP,6)]      # PP_CCTL=1: TTUCCTL /IVALL before every item's macro (cost probe)
            entry+=_bk
            entry+=[waitsb(0x3f), isetp_lt_u32(E,NITR,pd=2), isetp_ne_p(18,0xffffffff,3)]
            entry+=[ffma_s(28,19,7,0,stall=1), ffma_s(29,19,42,5,stall=1), ffma_s(30,19,43,6,stall=5)]
            entry+=[pred(mov(28,INF),0xb), pred(mov(29,INF),0xb), pred(mov(30,INF),0xb)]                          # @!P3: TTU miss
            if _ppf: entry+=[pred(mov(28,INF),0x1), pred(mov(29,INF),0x1), pred(mov(30,INF),0x1)]                 # @P1: rejected on the SM
            entry+=[imad_imm(31,G,RR,TID), mov(32,RR), _stl(NOP,5), imad_wide(OAD,31,12,OUT), isetp_lt_u32(TID,32,pd=0), _stl(NOP,13)]
            entry+=[pred(stg32(OAD,28,0),0x0), pred(stg32(OAD,29,4),0x0), pred(_rdsb(stg32(OAD,30,8),2),0x0), _stl(NOP,12)]
            ibra_top=len(entry); entry+=[None]
            iexit=len(entry)
            if _msess and os.environ.get('MS_NOCLOSE')!='1':
                _mf1=(0x00000100000079d4, 0x000fc80000000000)                                          # MFUSE count 1
                entry+=[waitsb(0x3f)]+([_mf1] if os.environ.get('MS_CLOSEFUSE')=='1' else [])+[TTUCLOSE, waitsb(0x3f)]   # MS_NOCLOSE=1 / MS_CLOSEFUSE=1: bisection
            entry+=[EXIT]
            entry[ibra_exit]=pred(bra((iexit-(ibra_exit+1))*16),0x8|2)
            entry[ibra_top]=pred(bra((top-(ibra_top+1))*16),0x2)
            T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","56" if os.environ.get('PP_EPOCH_OFF') else "48")   # R46 = epoch
            print(f"PERSIST_POSE: grid {PGRID}, {NIT} items (C={C}, R={RR}), align {ALIGN}, env = umulhi(e,{_M:#x})>>{_sh}, loop body {ibra_top-top} instructions")
        elif _pbuf:
            # ---- PERSIST_BUF=1: persistent caster over a PLAIN RAY BUFFER (no FK, no cull, no tally) ----
            # Rays: 28-byte records {o(3), d(3), tmax} at coreParams[0x138] (RAYS_FILE), N padded to whole 32-ray items.
            # Warp j = ctaid*8 + warp takes items e = j, j + 8*PGRID, ...; per item: one LDG round trip for its lane's ray,
            # the TTU setup words written while the loads fly, the macro, drain, and STG {hit word R18, t R19} to out[g*8].
            PGRID=int(os.environ.get('PGRID','680')); NW=PGRID*8; NIT=int(os.environ['PB_NITEMS'])
            E,LANE,TID,G,ADDR,OAD,NITR=36,37,38,39,42,44,4
            def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)
            def _rdsb(insn,sb): return insn[0], (insn[1] & ~(7<<49)) | ((sb&7)<<49)
            entry=[ldcR1(),fralloc(),ldc64_wait(AS,0x380),ldc64(OUT,0x388),ldc64_b3(EPTR,0x138)]+[NOP]*2
            entry+=[s2r_tid(TID), s2r_ctaid(E), mov(NITR,NIT), waitsb(0x9)]
            if os.environ.get('PDL')=='1': entry+=[ACQBULK]
            entry+=[lop3_and(LANE,TID,0x1f), shf_r_u32(G,TID,5), _stl(NOP,4)]
            entry+=[imad_imm(E,E,8,G), _stl(NOP,5), isetp_lt_u32(E,NITR,pd=2), _stl(NOP,12)]          # e = ctaid*8 + warp ; P2 = has an item
            ibra_exit=len(entry); entry+=[None]
            top=len(entry); _marks={}
            entry+=[waitsb(0x4)]                                                                     # previous item's stores have read OAD/R18/R19
            entry+=[imad_imm(G,E,32,LANE), _stl(NOP,5)]                                              # g = e*32 + lane
            entry+=[imad_wide(ADDR,G,28,EPTR), imad_wide(OAD,G,8,OUT), _stl(NOP,6)]
            entry+=[ldg32(10,ADDR,0,wsb=0),ldg32(11,ADDR,4,wsb=0),ldg32(18,ADDR,8,wsb=0),ldg32(12,ADDR,12,wsb=0),
                    ldg32(13,ADDR,16,wsb=0),ldg32(20,ADDR,20,wsb=0),ldg32(21,ADDR,24,wsb=0)]
            _marks['loads']=len(entry)
            entry+=_setup_words()+[iadd3_imm(E,E,NW), waitsb(0x1), _stl(NOP,4)]
            _blk=_block()
            if os.environ.get('PB_DUAL') in ('0','1'):                                              # TTUOPEN /DUAL (EoSS: field e, bit 72; the captured block has it SET)
                _d=int(os.environ['PB_DUAL']); _blk=[((x[0], (x[1] & ~(1<<8)) | (_d<<8)) if (x[0]&0xfff)==0x3d0 else x) for x in _blk]
            # OptiX traversal_mttu's macro (TTUMACROFUSE 0x11): object-space ray stores 0xc0/0xd0 first, loads in the order
            # 0x300,0x310,0x320,0x380,0x3c0,0x3d0.CLOSE. PB_OBJ=1 adds the two stores (object ray = world ray at a GAS root),
            # PB_ORDER=1 the load order (0x310 -> RZ,RZ); the fused count is recomputed below.
            _slot=lambda x:(x[0]>>40)&0xffff; _isop=lambda x,o:(x[0]&0xfff)==o
            if os.environ.get('PB_OBJ')=='1':
                _mi=next(k for k,x in enumerate(_blk) if _isop(x,0x9d4))
                _o=[((x[0] & ~(0xffff<<40))|((_slot(x)+0x80)<<40), x[1]) for x in _blk if _isop(x,0x3d1) and _slot(x) in (0x40,0x50)]
                _blk=_blk[:_mi+1]+_o+_blk[_mi+1:]
            if os.environ.get('PB_ORDER')=='1':
                _ld={_slot(x):x for x in _blk if _isop(x,0x3d2)}
                _ld[0x310]=((0x310<<40)|(0xff<<16)|0x73d2, (_ld[0x320][1] & ~0xff)|0xff)
                _cl=lambda x,c:(x[0], (x[1] & ~(1<<10))|(c<<10))
                _new=[_cl(_ld[k],int(k==0x3d0)) for k in (0x300,0x310,0x320,0x380,0x3c0,0x3d0)]
                _gi=next(k for k,x in enumerate(_blk) if _isop(x,0x3d3))
                _blk=_blk[:_gi+1]+_new+[x for x in _blk[_gi+1:] if not _isop(x,0x3d2)]
            if os.environ.get('PB_OBJ')=='1' or os.environ.get('PB_ORDER')=='1':
                _mi=next(k for k,x in enumerate(_blk) if _isop(x,0x9d4)); _lt=max(k for k,x in enumerate(_blk) if _isop(x,0x3d2))
                _blk[_mi]=((_blk[_mi][0] & ~(0x1f<<40))|(((_lt-_mi)&0x1f)<<40), _blk[_mi][1])
                print("PB macro: MFUSE count %d, slots %s"%(_lt-_mi, [hex(_slot(x)) for x in _blk if (x[0]&0xfff) in (0x3d1,0x3d2)]))
            if os.environ.get('PB_MINLD')=='1':                                                     # keep only the 0x300 result load (hit word + t)
                _blk=[x for x in _blk if not ((x[0]&0xfff)==0x3d2 and ((x[0]>>40)&0xffff)!=0x300)]
                _mi=next(k for k,x in enumerate(_blk) if (x[0]&0xfff)==0x9d4); _cnt=len(_blk)-1-_mi
                _blk[_mi]=((_blk[_mi][0] & ~(0x1f<<40))|((_cnt&0x1f)<<40), _blk[_mi][1])
            entry+=_blk; _marks['block']=len(entry)
            if os.environ.get('PB_SLOTS')=='1':                                                    # diagnostic: {R18,R19, 0x3c0 R10:R11, 0x3d0 R14:R15}, 32 B/ray
                entry[-len(_block())-2]=entry[-len(_block())-2]
                ia=[k for k,x in enumerate(entry) if x==imad_wide(OAD,G,8,OUT)][-1]; entry[ia]=imad_wide(OAD,G,32,OUT)
                entry+=[waitsb(0x3f), isetp_lt_u32(E,NITR,pd=2), stg32(OAD,18,0), stg32(OAD,19,4), stg32(OAD,10,8), stg32(OAD,11,12),
                        stg32(OAD,14,16), _rdsb(stg32(OAD,15,20),2), _stl(NOP,12)]
            else:
                entry+=[waitsb(0x3f), isetp_lt_u32(E,NITR,pd=2), stg32(OAD,18,0), _rdsb(stg32(OAD,19,4),2), _stl(NOP,12)]
            ibra_top=len(entry); entry+=[None]
            iexit=len(entry); entry+=[EXIT]
            entry[ibra_exit]=pred(bra((iexit-(ibra_exit+1))*16),0x8|2)
            entry[ibra_top]=pred(bra((top-(ibra_top+1))*16),0x2)
            T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","48")
            print(f"PERSIST_BUF: grid {PGRID} blocks, {NW} warps, {NIT} items, loop top @{top}, body {ibra_top-top} instructions, exit @{iexit}; marks {_marks}")
        elif _persist:
            assert _fkcull and _reissue==1, "PERSIST needs FK_CULL (and no REISSUE)"
            PGRID=int(os.environ.get('PGRID','680')); NCH=int(os.environ.get('NCH','18'))
            WL=6; ITEM,NIT,TID=36,37,38; REC=48; WADDR=50; EBASE=47
            TMP,SAV=45,46                                                                      # TAB (R4:5) must survive the loop; temporaries move up
            entry=[ldcR1(),fralloc(),ldc64_wait(AS,0x380),ldc64(OUT,0x388),ldc64_b3(TAB,0x108),ldc64_b3(WL,0x100),ldcu64_ur6()]+[NOP]*2
            if _pias: entry+=[ldc64_b3(EPTR,0x138)]                                                # world-space edge rays (kernel-lifetime)
            entry+=[s2r_tid(TID), s2r_ctaid(ITEM), waitsb(0x9)]
            if os.environ.get('PDL')=='1': entry+=[ACQBULK]                                        # (see the dynamic prologue below)
            entry+=[ldg32(NIT,WL,0,wsb=0), ldg32(TMP,WL,4,wsb=0), waitsb(0x1)]                    # cnt0, cnt1
            entry+=[iadd3_rr(NIT,NIT,TMP), NOP, NOP, imad_wide(REC,NIT,NCH,255), NOP, NOP, movr(NIT,REC), NOP, NOP, NOP, NOP]  # nitems = count*NCH
            if os.environ.get('PERSIST_EMPTY')=='1': entry+=[mov(NIT,0), NOP, NOP, NOP]                # diagnostic: no items at all (fixed launch cost)
            WLS=8 if _pias else 16                                                                # work-list item bytes (RAY items carry the edge pointer)
            _order=os.environ.get('WL_ORDER')=='1'                                                # block-local traversing-first item order (see the prologue below)
            _home=os.environ.get('HOME_SLOT')=='1'                                               # IAS: block b owns edge slot b (items g*704+b), rays + records staged in shared memory once per block
            # ---- SOFTWARE-PIPELINED loop (default; PERSIST_LEGACY=1 restores the serial one) ----
            # The serial loop paid THREE dependent memory round trips per item (work-list entry -> record -> edge/ray)
            # before any SM or RT-core work. Now: the record and the edge loads depend only on the work-list entry
            # (RAY items carry the link's edge pointer, so the edge address no longer waits for the record), and the
            # NEXT item's entry is fetched during the current item (predicated: item+PGRID may be past the end), so
            # each iteration starts with its entry in registers and makes ONE round trip. R52:R55 hold the prefetch.
            _pipe=os.environ.get('PERSIST_LEGACY')!='1'
            _travonly=os.environ.get('TRAV_ONLY')=='1'
            if _travonly and not _pias:
                # ---- TRAV_ONLY=1 (RAY): run ONLY the 32-edge items whose posed box can reach an obstacle. The cull kernel tests
                # every item of every surviving pair (static link-local item box under the pair's FK transform, against the
                # obstacle boxes plus a margin) and writes just those items, compacted, to the work list, with their count at
                # wl[4] + wl[5] (one of the two is the live counter). An item it rules out has no ray that can hit, so it adds
                # nothing to any tally. Warp j = ctaid*8 + warp takes items e = j, j + 8*PGRID, ...; per item: entry (slot,
                # edge base, edge pointer), then the record and the edges together, FK + prefilter, TTU, tally.
                assert _pf, "TRAV_ONLY needs PREFILTER"
                NW=PGRID*8; E,LANE=56,61
                def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)
                if _pf_root and _pf_d2 and _d2sh:
                    # PF_D2_SHARED: the 2,304-B depth-2 table (9 slots x 256 B) is copied from the BLAS allocation into the block's static
                    # shared memory (the template's 9,216 B, otherwise unused by this loop) once per block: threads 0-143 move 16 B each;
                    # UR4 = the shared window base (as nvcc addresses shared memory on sm_120). Every warp passes the barrier before any exit.
                    _n16=(9*256)//16
                    entry+=[S2UR_UR5_CGA, UMOV_UR4_400, mov(TMP,_n16), _stl(NOP,4), ULEA_UR4, isetp_lt_u32(TID,TMP,pd=3)]             # P3 = tid < 144
                    entry+=[_stl(imad_wide(42,TID,16,AS),6), _stl(iadd64_imm(42,42,_pf_d2),6), _stl(imad_imm(45,TID,16,255),6)]          # &table[tid*16] ; shared offset (>= 13 cycles after the ISETP)
                    entry+=[pred(ldg128_s(28,42,0),0x3), waitsb(0x1), pred(sts128_ur4_off(45,28,0,rdsb=2),0x3), waitsb(0x4), BAR_SYNC0, _stl(NOP,4)]
                entry+=[ldg32(NIT,WL,16,wsb=0), ldg32(TMP,WL,20,wsb=0), waitsb(0x1)]                                   # item counters
                if os.environ.get('PERSIST_EMPTY')=='1': entry+=[mov(TMP,0), mov(NIT,0), _stl(NOP,4)]
                entry+=[iadd3_rr(NIT,NIT,TMP), lop3_and(LANE,TID,0x1f), shf_r_u32(E,TID,5), _stl(NOP,5)]
                # e = warp*PGRID + ctaid: consecutive items (same pair, similar cost) go to different blocks, so different SMs'
                # RT cores; ctaid*8 + warp put eight of them on one SM. TRAV_SPREAD=0 restores that order.
                if os.environ.get('TRAV_SPREAD','1')=='1': entry+=[imad_imm(E,E,PGRID,ITEM), _stl(NOP,5), isetp_lt_u32(E,NIT,pd=2), _stl(NOP,13)]
                else: entry+=[imad_imm(E,ITEM,8,E), _stl(NOP,5), isetp_lt_u32(E,NIT,pd=2), _stl(NOP,13)]
                ibra_exit=len(entry); entry+=[None]                                                                     # @!P2 BRA exit
                # ENTRY_PREFETCH (2026-10-25, default): the work-list entry {slot, edge base, edge pointer} of the NEXT item is loaded into
                # R52-R55 before this item's macro (and the first item's in the prologue), so the loop top starts with it in registers:
                # one memory round trip per item instead of two (per-item phases: entry 170 ns + record/edges 460 of a 2,400 ns item).
                # Unguarded: the work list is sized for every possible item, so entry e + NW is always inside the buffer (its words unused).
                _epf=os.environ.get('ENTRY_PREFETCH','0')=='1'                                                        # default off: measured a wash (entry -70 ns, the pre-macro drain +170; the loop is bound by the unit's queue)
                def _prefetch(): return [_stl(imad_wide(EADR,E,16,WL),6), ldg32(52,EADR,64,wsb=0), ldg32(53,EADR,68,wsb=0), ldg32(54,EADR,72,wsb=0), ldg32(55,EADR,76,wsb=0)]
                if _epf: entry+=_prefetch()
                top=len(entry); _marks={}
                _itl=os.environ.get('ITEM_TIMES')=='1' and os.environ.get('RAY_DUMP')!='1'                              # light per-item record: phase stamps A (loop top) B (entry landed) C (record+edges landed) F (after the tally) in R36 R38 R42 R43
                if _itl: entry+=[cs2r_gtlo(36)]
                if _epf: entry+=[waitsb(0x1), movr(MSK,52), movr(EBASE,53), movr(EPTR,54), movr(EPTR+1,55)]              # the prefetched entry (MSK = slot, EBASE, EPTR kept for the dumps)
                else:
                    entry+=[imad_wide(WADDR,E,16,WL), _stl(NOP,6)]
                    entry+=[ldg32(MSK,WADDR,64,wsb=0), ldg32(EBASE,WADDR,68,wsb=0), ldg32(EPTR,WADDR,72,wsb=0), ldg32(EPTR+1,WADDR,76,wsb=0), waitsb(0x1)]
                if _itl: entry+=[cs2r_gtlo(38)]
                entry+=[imad_wide(REC,52 if _epf else MSK,64,TAB), iadd3_rr(TMP,53 if _epf else EBASE,LANE), _stl(NOP,6)]   # &rec[slot] ; edge index
                entry+=[imad_wide(EADR,TMP,24,54 if _epf else EPTR), ldg32(CFG,REC,48,wsb=0)]+[ldg32(M[i],REC,4*i,wsb=0) for i in range(12)]
                entry+=[ldg32(LLO[0],EADR,0,wsb=0),ldg32(LLO[1],EADR,4,wsb=0),ldg32(LLO[2],EADR,8,wsb=0),
                        ldg32(LLD[0],EADR,12,wsb=0),ldg32(LLD[1],EADR,16,wsb=0),ldg32(LLD[2],EADR,20,wsb=0)]
                _rdump=os.environ.get('RAY_DUMP')=='1'   # conformance dump: per (item, lane) 96 B at out + 4096: {o xyz, tmin, d xyz, tmax | hit, t, bu, bv, ebase, C0FFEE, P1 ballot, slot | cfg, eptr lo, 0 x6}
                if _rdump: entry+=[imad_imm(TMP,E,32,LANE), _stl(NOP,5), imad_wide(WADDR,TMP,96,OUT), _stl(NOP,6), (iadd64_imm(WADDR,WADDR,4096)[0], (iadd64_imm(WADDR,WADDR,4096)[1] & ~(0xf<<41)) | (6<<41)), _stl(NOP,6), stg32(WADDR,MSK,60), stg32(WADDR,EBASE,48), stg32(WADDR,EPTR,68)]   # identity: cfg (stored after the walk), edge pointer (-> link), edge base; slot and work-list order are not stable run to run
                elif os.environ.get('ITEM_TIMES')=='1': entry+=[imad_wide(WADDR,E,64,OUT), _stl(NOP,6), (iadd64_imm(WADDR,WADDR,4096)[0], (iadd64_imm(WADDR,WADDR,4096)[1] & ~(0xf<<41)) | (6<<41)), _stl(NOP,6), stg32(WADDR,CFG,24), stg32(WADDR,EBASE,28), stg32(WADDR,EPTR,32)]   # ITEM_TIMES record (all lanes store the same words)
                entry+=[iadd3_imm(E,E,NW), _stl(NOP,5), isetp_lt_u32(E,NIT,pd=2), waitsb(0x1)]                         # next item ; P2 = it exists
                if _itl: entry+=[cs2r_gtlo(57)]
                if _epf: entry+=_prefetch()                                                                             # the next item's entry lands during the FK + prefilter (E was advanced above; EADR's edge loads have landed)
                _marks['loads']=len(entry)
                _tw=os.environ.get('TALLY_WARP','1')=='1'
                entry+=([mov(MSK,1)] if _tw else [imad_wide(REC,CFG,4,OUT), mov(MSK,1)])                                 # tally address (per-lane tally) ; the tally's 1
                if _rdump and _pf_root: _pf_dbg=WADDR                                                                   # diagnostic words 19-23 of the dump record
                entry+=_fk_and_setup(interleave=True); _marks['fk']=len(entry)
                if os.environ.get('PAD_NOPS'): _k=int(os.environ['PAD_NOPS']); entry+=[bra(_k*16)]+[NOP]*_k   # diagnostic: code size without executed instructions
                _it=os.environ.get('ITEM_TIMES')=='1'                                                                     # diagnostic: per-item macro timing. With RAY_DUMP: words 18-23 of the record = {clock before, globaltimer before, clock after, gt after, smid, 0};
                                                                                                                          # alone: a 64-B record per item at out + 4096 + item*64 = {clk0, gt0, clk1, gt1, smid, P1 ballot, cfg, ebase, eptr lo} (light: the kernel time stays representative)
                if _rdump:   # the ray exactly as the unit receives it, then the prefilter ballot (P1 = provable miss, macro skipped); everything drained before TTUOPEN (rule 6)
                    entry+=[stg32(WADDR,10,0), stg32(WADDR,11,4), stg32(WADDR,18,8), stg32(WADDR,19,12), stg32(WADDR,12,16), stg32(WADDR,13,20), stg32(WADDR,20,24), stg32(WADDR,21,28),
                            vote_any_r(TMP,1), _stl(NOP,6), stg32(WADDR,TMP,56)]+([s2r_smid(TMP), waitsb(0x1), stg32(WADDR,TMP,88), _stl(cs2r_clklo(SAV),1), _stl(cs2r_gtlo(38),6), stg32(WADDR,SAV,72), stg32(WADDR,38,76)] if _it else[stg32(WADDR,_PF_OFF,72), stg32(WADDR,_d2['M2'],76), stg32(WADDR,_d2['TADR']+1 if _d2f32 else _rg['SLO'][2],80), stg32(WADDR,_d2['TADR'],84), stg32(WADDR,_rg['MX'],88), stg32(WADDR,_rg['SHI'][0],92)] if _pf_root and _pf_d2 else [stg32(WADDR,_PF_OFF,72), stg32(WADDR,_rg['SLO'][0],76), stg32(WADDR,_rg['SLO'][1],80), stg32(WADDR,_rg['SLO'][2],84), stg32(WADDR,_rg['MX'],88), stg32(WADDR,_rg['SHI'][0],92)] if _pf_root else [])+[waitsb(0x3f), _stl(NOP,4)]   # words 18-23: PF_ROOT's node offset, segment box lo xyz, max score, segment box hi x; all from registers stable until the next item
                if _it and not _rdump: entry+=[s2r_smid(TMP), waitsb(0x1), stg32(WADDR,TMP,16), _stl(cs2r_clklo(SAV),1), _stl(cs2r_gtlo(47),6), stg32(WADDR,SAV,0), stg32(WADDR,47,4), waitsb(0x3f), _stl(NOP,4)]   # drained before TTUOPEN (rule 6); R47 (EBASE) is free here
                if _epf: entry+=[waitsb(0x1)]                                                                           # the prefetch has landed (rule 6: nothing pending at TTUOPEN); ~0 cycles after the FK chain
                entry+=_block(); _marks['block']=len(entry)
                if _rdump: entry+=[waitsb(0x3f)]+([_stl(cs2r_clklo(SAV),1), _stl(cs2r_gtlo(38),6), stg32(WADDR,SAV,80), stg32(WADDR,38,84)] if _it else [])+[mov(TMP,0xC0FFEE), stg32(WADDR,18,32), stg32(WADDR,19,36), stg32(WADDR,26,40), stg32(WADDR,27,44), stg32(WADDR,TMP,52), stg32(WADDR,CFG,64), _stl(NOP,4)]
                elif _it: entry+=[waitsb(0x3f), _stl(cs2r_clklo(16),1), _stl(cs2r_gtlo(47),1), vote_any_r(17,1), _stl(NOP,6), stg32(WADDR,16,8), stg32(WADDR,47,12), stg32(WADDR,17,20), _stl(NOP,4)]   # R16/R17/R47 are not rewritten until the next item (STG reads its register late under MIO pressure)
                entry+=_tally_fast([]); _marks['tally']=len(entry)
                if not _tw: entry+=[waitsb(0x8)]                                                                        # per-lane tally: the REDG has read REC/MSK (TALLY_WARP: R58:59, waited in the next item's prefilter)
                if _itl: entry+=[_stl(cs2r_gtlo(60),6), stg32(WADDR,36,36), stg32(WADDR,38,40), stg32(WADDR,57,44), stg32(WADDR,60,48), _stl(NOP,15), _stl(NOP,15), _stl(NOP,15)]   # stamps A B C F in R36 R38 R57 R60 (default kernel only: PF_ROOT uses R57/R60); WADDR is rewritten at the loop top, so leave the STGs 45 cycles to read it (deferred reads under MIO pressure)
                ibra_top=len(entry); entry+=[None]
                iexit=len(entry); entry+=[EXIT]
                entry[ibra_exit]=pred(bra((iexit-(ibra_exit+1))*16),0x8|2)
                entry[ibra_top]=pred(bra((top-(ibra_top+1))*16),0x2)                                                    # @P2 loop
                T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","64")
                print(f"PERSIST(TRAV_ONLY, RAY): grid {PGRID} blocks, {NW} warps, loop top @{top}, body {ibra_top-top} instructions, exit @{iexit}; marks {_marks}")
            elif _travonly:
                # ---- TRAV_ONLY=1 (IAS): run ONLY the items that can reach the RT core. The build kernel's per-item bit is an exact
                # conservative test (the 32-edge sub-chunk box misses the config's grown box => no ray of the item can hit), so a
                # miss item contributes nothing to any tally and need not be visited at all: 40,775 of the 42,240 items were pure
                # loop overhead (~1,000 issue-bound cycles each). Warp j = ctaid*8 + warp takes global traversing entries e = j,
                # j + 8*PGRID, ... from the build kernel's per-config counts (prefix in registers) and lists; per entry: record +
                # rays by plain LDG (waited before the macro), prefilter, TTU, tally. No shared memory, no ordering prologue.
                assert _pias and _pf, "TRAV_ONLY needs PERSIST_IAS + PREFILTER"
                SUB=8; _ncfg=int(os.environ['HOME_NCFG']); _tloff=int(os.environ['WL_TL_OFF']); _nslots=NCH*SUB; NW=PGRID*8
                J,E,TOT,K,Q,LANE,ONE,INL,INH,TLB,EP1=56,54,55,58,59,61,60,52,53,50,47
                MSK,CFG,REC,EADR,TMP,SAV=39,44,48,42,45,46
                def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)
                if os.environ.get('PDL')=='1': entry+=[ACQBULK]
                # per-config traversing-item counts tl[0..NCFG) live in registers as 32-config QUARTERS: lane holds cnt[lane + 32h] in INQ[h]
                # (h < NH = ceil(NCFG/32) <= 4; until 2026-10-26 two halves, NCFG <= 64; the artifact's dense scenes have 67-68 configs)
                NH=(_ncfg+31)//32; assert 1<=NH<=4, 'TRAV_ONLY: at most 128 configs'
                INQ=[INL,INH,57,49][:NH]; TQ=[34,35,14,15][:NH]                                                                 # count quarters; shuffle temporaries
                entry+=[lop3_and(LANE,TID,0x1f), shf_r_u32(J,TID,5), mov(ONE,1), mov(29,0), _stl(NOP,4)]
                entry+=[imad_imm(J,ITEM,8,J), imad_wide(TLB,ONE,_tloff,WL), _stl(NOP,6)]                                        # j = ctaid*8 + warp ; &tl
                entry+=[imad_wide(26,LANE,4,TLB), _stl(NOP,7), ldg32(INL,26,0,wsb=0)]                                             # cnt[lane]
                for h in range(1,NH):                                                                                            # cnt[lane + 32h] where lane + 32h < NCFG, else 0
                    entry+=[mov(30,_ncfg-32*h), mov(INQ[h],0), _stl(NOP,4), isetp_lt_u32(LANE,30,pd=3), _stl(NOP,13), pred(ldg32(INQ[h],26,128*h,wsb=0),0x3)]
                entry+=[waitsb(0x1), _stl(NOP,4)]
                for d in (1,2,4,8,16):                                                                                        # inclusive prefix of every quarter
                    entry+=[shfl_up(TQ[h],INQ[h],d,pu=4,wsb=4) for h in range(NH)]+[waitsb(0x10)]+[pred(iadd3_rr(INQ[h],INQ[h],TQ[h]),0x4) for h in range(NH)]+[_stl(NOP,4)]
                entry+=[mov(32,31), mov(30,_ncfg-1-32*(NH-1)), _stl(NOP,4)]
                for h in range(1,NH):                                                                                            # quarter h += total of quarter h-1
                    entry+=[shfl_idx(34,INQ[h-1],32,wsb=4), waitsb(0x10), iadd3_rr(INQ[h],INQ[h],34), _stl(NOP,4)]
                entry+=[shfl_idx(TOT,INQ[NH-1],30,wsb=4), waitsb(0x10)]                                                          # TOT = inclusive prefix of the last config
                entry+=[movr(E,J), isetp_lt_u32(J,TOT,pd=2), _stl(NOP,12)]                                                       # P2 = this warp has an entry
                ibra_exit=len(entry); entry+=[None]                                                                              # @!P2 BRA exit
                top=len(entry); _marks={}
                # ---- entry e -> config c (= #configs whose inclusive prefix <= e), rank, sub-chunk q = tl[ncfg + c*NSLOTS + rank]
                entry+=[iadd3_imm(EP1,E,1), _stl(NOP,4)]
                for h0 in range(0,NH,2):                                                                                        # K = #configs whose inclusive prefix <= e, two quarters per pass (P3/P4)
                    hs=[h for h in (h0,h0+1) if h<NH]
                    entry+=[isetp_lt_u32(INQ[h],EP1,pd=3+(h-h0)) for h in hs]+[_stl(NOP,12)]+[vote_any_r(21+(h-h0),3+(h-h0)) for h in hs]+[_stl(NOP,5)]+[popc(23+(h-h0),21+(h-h0),wsb=1) for h in hs]+[waitsb(0x2)]
                    entry+=([iadd3_rr(K,23,24)] if len(hs)==2 else [movr(K,23)]) if h0==0 else ([iadd3_rr(K,K,23), iadd3_rr(K,K,24)] if len(hs)==2 else [iadd3_rr(K,K,23)])
                    entry+=[_stl(NOP,4)]
                entry+=[mov(20,0), imad_wide(REC,K,64,TAB), _stl(NOP,3)]                                                        # excl(K) = inclusive prefix of config K-1 (0 for K = 0), from quarter (K-1)>>5
                for h in range(NH):
                    entry+=[mov(30,32*h), iadd3_imm(24,K,-1-32*h), _stl(NOP,4), isetp_lt_u32(30,K,pd=3), shfl_idx(26,INQ[h],24,wsb=4), waitsb(0x10), _stl(NOP,8), pred(movr(20,26),0x3), _stl(NOP,4)]
                entry+=[lop3_not(20,20), _stl(NOP,4), iadd3_imm(20,20,1), _stl(NOP,4), iadd3_rr(20,E,20), _stl(NOP,4)]            # rank = e - excl
                entry+=[imad_imm(24,K,_nslots,20), _stl(NOP,4), iadd3_imm(24,24,_ncfg), _stl(NOP,4), imad_wide(26,24,4,TLB), _stl(NOP,6), ldg32(Q,26,0,wsb=0)]
                entry+=[ldg32(MSK,REC,0,wsb=0), ldg32(CFG,REC,4,wsb=0)]+[ldg32(22+i,REC,8+4*i,wsb=0) for i in range(6)]+[waitsb(0x1)]   # the record (TAB + c*64) shares the list-entry round trip (issued after R22-R27 are no longer scratch)
                # ---- rays (EPTR + q*896 + lane*28): the second round trip
                entry+=[imad_wide(EADR,Q,896,EPTR), _stl(NOP,6), imad_wide(EADR,LANE,28,EADR), _stl(NOP,6)]
                entry+=[ldg32(10,EADR,0,wsb=0),ldg32(11,EADR,4,wsb=0),ldg32(18,EADR,8,wsb=0),ldg32(12,EADR,12,wsb=0),ldg32(13,EADR,16,wsb=0),ldg32(20,EADR,20,wsb=0),ldg32(21,EADR,24,wsb=0), waitsb(0x1)]
                _marks['loads']=len(entry)
                _tw=os.environ.get('TALLY_WARP','1')=='1'
                entry+=[iadd3_imm(E,E,NW), imad_wide(REC,CFG,4,OUT) if not _tw else _stl(NOP,5), _stl(NOP,2), isetp_lt_u32(E,TOT,pd=2)]   # next entry ; tally address (per-lane tally; TALLY_WARP: a 5-cycle NOP keeps IADD3 E -> ISETP E at 7, checker rule 1) ; P2 = another entry
                entry+=prefilter_box_reg((10,11,18),(12,13,20),21,BLO=(22,23,24),BHI=(25,26,27),E=(28,29,30),SLO=(31,32,33),SHI=(34,35,14),A=(15,16,17))
                W=_setup_words(); W[6]=imad_wide(24,MSK,1,AS); entry+=W+[mov(MSK,1)]   # 64-bit node add (rule 11; IMAD.WIDE stall 5 covers the OR at W[7])
                _marks['prefetch']=len(entry); _marks['fk']=len(entry)
                entry+=_block(); _marks['block']=len(entry)
                entry+=_tally_fast([]); _marks['tally']=len(entry)
                if not _tw: entry+=[waitsb(0x8)]                                                                                # per-lane tally: the REDG has read REC/MSK before the next entry rewrites them (TALLY_WARP: R36:37 + SAV, never rewritten in this loop)
                ibra_top=len(entry); entry+=[None]
                iexit=len(entry); entry+=[EXIT]
                entry[ibra_exit]=pred(bra((iexit-(ibra_exit+1))*16),0x8|2)
                entry[ibra_top]=pred(bra((top-(ibra_top+1))*16),0x2)                                                            # @P2 loop
                T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","64")
                print(f"PERSIST(TRAV_ONLY): grid {PGRID} blocks, {NW} warps, loop top @{top}, body {ibra_top-top} instructions, exit @{iexit}; marks {_marks}")
            elif _pipe:
                # ---- BLOCK-LOCAL DYNAMIC WORK DISTRIBUTION (default; PERSIST_LEGACY=1 = static per-block striding) ----
                # Measured with static striding: SMs were active only ~65% of the kernel, because an item whose rays
                # survive the prefilter costs several times an all-miss item and every warp had a fixed ~7 of them.
                # A global atomic counter fixed the balance but cost more than it saved (thousands of same-address
                # atomics serialise at one L2 slice). Now each BLOCK owns a contiguous range of 32-edge warp-items
                # (block b: [floor(b*nitems/PGRID), floor((b+1)*nitems/PGRID)), computed with a reciprocal multiply so
                # the ranges tile exactly), and its 8 warps pull items from that range through a SHARED-memory atomic
                # (~tens of cycles, no contention). Item i -> 256-edge work-list entry i>>3, sub-chunk (i&7)*32, +lane.
                # The next item index is fetched while the current item's loads are in flight and the next entry's
                # {slot, edge_base[, edges_ptr]} are loaded during the current FK/traversal.
                SUB=8                                                                                 # warp-items per 256-edge entry
                NSLOT,NEBASE,NEPTR,START,END,NITEM,VAL,ONE,LANE=52,53,54,56,57,58,59,60,61             # R52:R55 next entry; R56/57 block range; R61 lane
                # PDL=1: with the runner's programmatic-stream-serialization attribute this kernel is launched while the producer
                # (cull / TLAS build) still runs; everything above is producer-independent, ACQBULK waits for the producer here.
                if os.environ.get('PDL')=='1': entry+=[ACQBULK]
                _wt=os.environ.get('WARP_TIMES')=='1'                                                # diagnostic: per-warp (after-ACQBULK, after-prologue, end) globaltimer at out+4096+(ctaid*8+warp)*16
                if _wt: entry+=[cs2r_gtlo(55)]+[NOP]*6                                                # R55 (NEPTR+1) is free in the IAS loop
                def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)              # set the stall count (cycles before the next issue)
                def _stg_rd5(a,b,o): x=stg32(a,b,o); return x[0], (x[1] & ~(7<<49)) | (5<<49)           # STG with read scoreboard 5 (diagnostic stamps)
                if not _order:
                    entry+=[ldg32(NIT,WL,0,wsb=0), ldg32(TMP,WL,4,wsb=0), waitsb(0x1)]                    # cnt0, cnt1
                    entry+=[iadd3_rr(NIT,NIT,TMP), NOP, NOP, NOP, imad_wide(REC,NIT,NCH*SUB,255), NOP, NOP, movr(NIT,REC), NOP, NOP, NOP, NOP]  # nitems = count*NCH*8
                    if os.environ.get('PERSIST_EMPTY')=='1': entry+=[mov(NIT,0), NOP, NOP, NOP]
                    entry+=[S2UR_UR5_CGA, UMOV_UR4_400, mov(ONE,1), mov(TMP,0), lop3_and(LANE,TID,0x1f), NOP, NOP, ULEA_UR4, NOP, NOP, sts32_ur4(TMP,255)]   # UR4 = shared window base; counter [UR4+0] = 0
                    # Block b's items are b, b+PGRID, b+2*PGRID, ... (the static loop's interleaving, which spreads every pair's
                    # expensive items over all blocks); its 8 warps take them in order through the shared counter: item =
                    # b + PGRID*grab. (A first version gave each block a CONTIGUOUS range: the within-block balance was fine
                    # but whole expensive pairs then landed on single blocks and the kernel got slower, 29 vs 21 us.)
                    entry+=[movr(START,ITEM), movr(END,NIT), NOP, NOP, NOP]                               # START = ctaid, END = nitems
                    entry+=[BAR_SYNC0]                                                                    # counter initialised before any warp grabs
                else:
                    # ---- WL_ORDER: this block's items (b, b+PGRID, ..., < nitems) are reordered so that the ones that CAN reach the
                    # RT core (bit set in the build kernel's per-item bitmask at WL+WL_BM_OFF: the item's 32-edge sub-chunk box
                    # overlaps the config's grown box) are grabbed FIRST and the provable misses last. A 4-6 us traversal then starts
                    # early instead of landing on an otherwise finished block, which was the IAS kernel's tail (7 of 8 warps idle).
                    # Warp 0 computes the sequence (warps 1-7 go straight to the barrier): lane handles grabs g0 = lane and
                    # g1 = lane+32 (<= 64 items per block), ballots give the ranks, s_seq[pos] = g lands in shared memory at
                    # [UR4+0x10] and the block's item count at [UR4+8]; the grab loop below looks its item up through s_seq (one
                    # LDS). This prologue runs once per block on a COLD instruction cache, so it is kept short: stall counts
                    # instead of NOP padding (every 5 NOPs were 80 B of code to fetch), and the bitmask loads are issued
                    # together with the count loads (one round trip, not two): 2.7 us -> 1.15 us after ACQBULK (0.4 without
                    # ordering). ORDER_IDENT=1 keeps the machinery but stores the identity sequence (A/B of the order itself).
                    _bmo=int(os.environ['WL_BM_OFF'])
                    entry+=[S2UR_UR5_CGA, UMOV_UR4_400, mov(ONE,1), mov(TMP,0), lop3_and(LANE,TID,0x1f), lop3_and(10,TID,0xffffffe0), movr(START,ITEM), _stl(NOP,2), ULEA_UR4, _stl(isetp_ne_s(10,0,2,stall=1),13)]   # UR4; START = ctaid; P2 = not warp 0
                    if _home:
                        # ---- HOME_SLOT staging (every thread, once per block): the block's home rays (slot b: 896 B at EPTR + b*896 ->
                        # shared 0x8a0) and all NCFG records' first 32 B (TAB + k*64 -> shared 0x120 + k*32, threads 0..2*NCFG-1): one
                        # cp.async group per thread, DEPBAR before the barrier.
                        _nslots=NCH*SUB; _ncfg=int(os.environ['HOME_NCFG']); _tloff=int(os.environ['WL_TL_OFF']); assert 8<_ncfg<=60
                        entry+=[mov_r_ur(20,4), shf_r_u32(22,TID,1), lop3_and(23,TID,1), iadd3_imm(27,TID,-2*_ncfg), mov(29,2*_ncfg), mov(33,56), _stl(NOP,3)]   # window base; rec idx; half; u = tid-2*NCFG
                        entry+=[imad_wide(24,22,64,TAB), isetp_lt_u32(TID,29,pd=3), imad_imm(26,TID,16,20), isetp_lt_u32(27,33,pd=4), _stl(NOP,3)]   # &rec half; P3 = record copier; dst; P4 = u < 56
                        entry+=[imad_wide(24,23,16,24), imad_wide(28,ITEM,896,EPTR), imad_imm(30,27,16,20), _stl(NOP,4)]
                        entry+=[imad_wide(28,27,16,28), _stl(NOP,7)]
                        entry+=[pred(ldgsts128(26,24,0x120),0x3), pred(ldgsts128(30,28,0x8a0),0x4), LDGDEPBAR, waitsb(0x2)]       # (operands are read late: wait before the registers are reused)
                        # ---- foreign items: warps 1-3 (f = w-1) resolve the global traversing-item entries e = b + PGRID*(f + 3i), i < 4,
                        # from the build kernel's per-config counts (prefix scan in registers) and lists: lane i keeps item e_i in FQ.
                        FQ,FCNT=52,55
                        entry+=[shf_r_u32(31,TID,5), mov(FCNT,0), mov(32,0 if os.environ.get('HOME_NOFOREIGN')=='1' else 3), _stl(NOP,3), iadd3_imm(31,31,-1), _stl(NOP,4), isetp_lt_u32(31,32,pd=6), _stl(NOP,12)]   # f = w-1 ; P6 = foreign warp
                        _ftr=int(os.environ.get('HOME_FTRUNC','0'))
                        def _ft(n): return [waitsb(0x3f), EXIT] if _ftr==n else []
                        _ibf=len(entry); entry+=[None]                                                                   # @!P6 BRA over
                        entry+=[imad_wide(50,ONE,_tloff,WL), mov(30,_ncfg-32), mov(29,0), _stl(NOP,4)]                     # TLB = &tl ; second-half limit
                        entry+=[imad_wide(26,LANE,4,50), isetp_lt_u32(LANE,30,pd=3), _stl(NOP,12)]
                        entry+=[ldg32(28,26,0,wsb=0), pred(ldg32(29,26,128,wsb=0),0x3), waitsb(0x1)]                        # cnt[lane], cnt[lane+32]
                        entry+=_ft(1)
                        for d in (1,2,4,8,16):                                                                             # inclusive prefix of both halves
                            entry+=[shfl_up(34,28,d,pu=4,wsb=4), shfl_up(35,29,d,pu=4,wsb=4), waitsb(0x10), pred(iadd3_rr(28,28,34),0x4), pred(iadd3_rr(29,29,35),0x4), _stl(NOP,4)]
                        entry+=[mov(32,31), mov(30,_ncfg-33), _stl(NOP,4), shfl_idx(34,28,32,wsb=4), waitsb(0x10), iadd3_rr(29,29,34), _stl(NOP,4), shfl_idx(33,29,30,wsb=4), waitsb(0x10)]   # hi += total(lo) ; R33 = total
                        entry+=_ft(2)
                        entry+=[imad_imm(32,LANE,3,31), mov(FQ,0xffffffff), _stl(NOP,4), imad_imm(32,32,PGRID,ITEM), _stl(NOP,4)]           # e_lane = b + PGRID*(f + 3*lane)
                        for i in range(4):
                            entry+=[mov(35,i), _stl(NOP,4), shfl_idx(34,32,35,wsb=4), waitsb(0x10), iadd3_imm(20,34,1), isetp_lt_u32(34,33,pd=5), _stl(NOP,4)]   # e_i ; e_i+1 ; P5 = e_i < total
                            entry+=[isetp_lt_u32(28,20,pd=3), isetp_lt_u32(29,20,pd=4), _stl(NOP,12), vote_any_r(21,3), vote_any_r(22,4), _stl(NOP,5), popc(23,21,wsb=1), popc(24,22,wsb=1), waitsb(0x2)]   # c = #(incl <= e)  (VOTE -> POPC needs ~5 cycles)
                            entry+=[iadd3_rr(23,23,24), mov(30,0), mov(20,0), _stl(NOP,3), iadd3_imm(24,23,-1), iadd3_imm(25,23,-33), isetp_lt_u32(30,23,pd=3), mov(30,32), _stl(NOP,3)]
                            entry+=[shfl_idx(26,28,24,wsb=4), shfl_idx(27,29,25,wsb=4), isetp_lt_u32(30,23,pd=4), waitsb(0x10), _stl(NOP,8), pred(movr(20,26),0x3), pred(movr(20,27),0x4), _stl(NOP,4)]   # excl(c) = incl(c-1)
                            entry+=[lop3_not(20,20), _stl(NOP,4), iadd3_imm(20,20,1), _stl(NOP,4), iadd3_rr(20,34,20), _stl(NOP,4)]                      # rank = e - excl
                            entry+=[imad_imm(24,23,_nslots,20), _stl(NOP,4), iadd3_imm(24,24,_ncfg), _stl(NOP,4), imad_wide(26,24,4,50), mov(21,0xffffffff), _stl(NOP,6)]
                            entry+=[pred(ldg32(21,26,0,wsb=0),0x5), isetp_ne_s(LANE,i,3,stall=1), waitsb(0x1), _stl(NOP,10), pred(imad_imm(21,23,_nslots,21),0x5), _stl(NOP,4), pred(movr(FQ,21),0x8|3)]   # item = c*NSLOTS + q (lane i keeps it; R21: not the address pair's high word)
                            if i==0: entry+=_ft(3)
                        entry+=_ft(4)
                        entry+=[isetp_ne_s(FQ,0xffffffff,3,stall=1), _stl(NOP,12), vote_any_r(21,3), _stl(NOP,5), popc(FCNT,21,wsb=1), waitsb(0x2)]      # FCNT = number of foreign items of this warp
                        entry[_ibf]=pred(bra((len(entry)-(_ibf+1))*16),0x8|6)
                    _ibra_skip=len(entry); entry+=[None]                                                               # @P2 BRA barrier
                    _gstep=NCH*SUB if _home else PGRID                                                                          # item of grab g: g*704 + b (HOME_SLOT) or b + g*PGRID
                    entry+=[imad_imm(10,LANE,_gstep,ITEM), s2r_ltmask(27), mov(24,1), sts32_ur4(TMP,255), ldg32(NIT,WL,0,wsb=0), _stl(ldg32(44,WL,4,wsb=0),3)]   # i0; LT mask; counter = 0; cnt0, cnt1
                    entry+=[iadd3_imm(11,10,32*_gstep), shf_r_u32(12,10,5), _stl(lop3_and(22,10,31),5)]                     # i1; word0; bit0
                    entry+=[shf_r_u32(13,11,5), lop3_and(23,11,31), imad_wide(14,12,4,WL), _stl(shf_l_w_u32(25,24,22),5)]   # word1; bit1; &word0; 1<<bit0
                    entry+=[imad_wide(16,13,4,WL), shf_l_w_u32(26,24,23), ldg32(18,14,_bmo,wsb=0), _stl(NOP,4), ldg32(20,16,_bmo,wsb=0), waitsb(0x1)]   # mask words (same round trip as the counts)
                    entry+=[iadd3_rr(NIT,NIT,44), lop3_p_and_rr(18,25,5), _stl(lop3_p_and_rr(20,26,6),5)]               # count; P5/P6 = bit set (HOME_SLOT keeps R44 = the warp's foreign config)
                    entry+=[_stl(imad_imm(NIT,NIT,NCH*SUB,255),8)]                                                       # nitems = count*NCH*8; the ISETPs below read P5/P6 13 cycles after their LOP3s
                    entry+=[isetp_lt_u32_pin(10,NIT,3,5), _stl(isetp_lt_u32_pin(11,NIT,4,6),5)]                          # P3/P4 = valid & traversing
                    entry+=[isetp_lt_u32_pin(10,NIT,5,8|5), _stl(isetp_lt_u32_pin(11,NIT,6,8|6),13)]                     # P5/P6 = valid & miss. A predicate needs ~13 cycles before VOTE reads it (9 gave stale ballots), like a guarded memory op
                    entry+=[vote_any_r(28,3), vote_any_r(29,5), vote_any_r(30,4), _stl(vote_any_r(31,6),5)]              # ballots Mt0 Mc0 Mt1 Mc1
                    entry+=[lop3_and_rr(32,28,27), lop3_and_rr(34,29,27), lop3_and_rr(14,30,27), _stl(lop3_and_rr(16,31,27),5)]   # & lanes below
                    entry+=[popc(33,32), popc(35,34), popc(15,14), popc(17,16), popc(12,28), popc(13,29), popc(22,30), popc(23,31), waitsb(0x2)]   # ranks; counts nt0 nc0 nt1 nc1
                    entry+=[iadd3_rr(24,12,13), iadd3_rr(25,22,23), iadd3_rr(26,12,15), iadd3_rr(44,13,17), _stl(iadd3_imm(39,LANE,32),5)]   # pos_t1 = nt0+rank; nc0+rank_c1; g1
                    entry+=[(iadd3_rr(END,13,23) if _home else iadd3_rr(END,24,25)), lop3_not(54,35), _stl(lop3_not(47,44),5)]   # END = nb (HOME_SLOT: nc = nc0+nc1, misses only); ~rank_c0; ~(nc0+rank_c1) (R45 = TMP = counter address: untouched)
                    entry+=[iadd3_rr(48,END,54), iadd3_rr(49,END,47), imad_imm(50,33,4,255), _stl(imad_imm(51,26,4,255),5)]   # pos_c = nb-1-rank; byte offsets
                    entry+=[imad_imm(52,48,4,255), _stl(imad_imm(53,49,4,255),5)]
                    if os.environ.get('ORDER_IDENT')=='1':   # diagnostic: same machinery, identity order (s_seq[g] = g)
                        entry+=[imad_imm(50,LANE,4,255), _stl(imad_imm(51,39,4,255),5), sts32_ur4_off(50,LANE,0x10), sts32_ur4_off(51,39,0x10)]
                    else:
                        entry+=([] if _home else [pred(sts32_ur4_off(50,LANE,0x10),3), pred(sts32_ur4_off(51,39,0x10),4)])+[pred(sts32_ur4_off(52,LANE,0x10),5), pred(sts32_ur4_off(53,39,0x10),6)]   # HOME_SLOT: traversing items are not in the block's sequence
                    entry+=[sts32_ur4_off(TMP,END,0x8), waitsb(0x4)]                                         # END (this block's count) -> shared [UR4+8] for the other warps; stores' operands read
                    if _home: entry+=[DEPBAR_SB0]                                                                                   # this thread's staging copies landed (the barrier then publishes everyone's)
                    entry[_ibra_skip]=pred(bra((len(entry)-(_ibra_skip+1))*16),0x2)                        # @P2 (warps 1-7): skip the prologue
                    entry+=[BAR_SYNC0]                                                                    # sequence, count and counter visible to every warp
                    entry+=[lds32_ur4(END,TMP,0x8,wsb=0), waitsb(0x1)]                                   # every warp: END = this block's item count
                    _htr=int(os.environ.get('HOME_TRUNC','0'))
                    def _trunc(n): return [waitsb(0x3f), EXIT] if _htr==n else []
                    if _home: entry+=_trunc(1)
                    if os.environ.get('PERSIST_EMPTY')=='1': entry+=[mov(END,0), NOP, NOP, NOP]           # diagnostic: no items at all (launch + prologue floor)
                if _wt: entry+=[cs2r_gtlo(NIT)]+[NOP]*6                                               # NIT is free once END holds nitems
                _lt=os.environ.get('LOOP_TIMES')=='1'                                                # diagnostic (IAS): per-item SR_CLOCKLO stamps at out+65536+item*16
                _bulk=os.environ.get('BULK')=='1'
                _ldg=os.environ.get('LDGSTS')=='1'
                if _home:
                    # ---- HOME_SLOT=1 (IAS): block b owns edge slot b (its 32 rays, 896 B) for all NCFG configs; the rays and all NCFG
                    # records were staged in shared memory by the ordering prologue, so a home item costs no global memory at all
                    # (15 LDS + prefilter + setup + TTU + one REDG). Home items = the slot's provable MISSES, assigned statically
                    # round-robin over the block's sequence (warp w: s_seq[w], s_seq[w+8], ...). The TRAVERSING items of the whole
                    # query (the build kernel's lists) are spread over all blocks: block b takes global entries b, b+PGRID, ...;
                    # warps 1-3 process them (rays prefetched by cp.async into a per-warp buffer one item ahead) right after
                    # their first home item. Shared: records 0x120+k*32, home rays 0x8a0, foreign rays 0xc20+f*0x380.
                    assert _pias and _order and _pf and not _wt and not _lt, "HOME_SLOT needs PERSIST_IAS + WL_ORDER + PREFILTER"
                    SB_REC,SB_HOME,SB_FOR=0x120,0x8a0,0xc20
                    K,K1,KH,RA,RAH,RA1,RAF,IDXN,FI,DLF,DUM=ITEM,NITEM,0,NIT,TID,43,42,VAL,53,EBASE,54
                    def _top_setup(): return []
                    # per-warp setup
                    entry+=[shf_r_u32(TMP,TID,5), shf_r_u32(DUM,TID,5), mov(MSK,1), mov(FI,0), mov_r_ur(20,4), _stl(NOP,4)]                        # warp id (TID is read before RAH overwrites R38)
                    entry+=[imad_imm(RAH,LANE,28,255), iadd3_imm(SAV,TMP,-1), iadd3_imm(IDXN,TMP,8), imad_imm(DLF,TMP,0x380,20), _stl(NOP,4)]
                    entry+=[iadd3_imm(RAH,RAH,SB_HOME), imad_imm(RAF,SAV,0x380,255), iadd3_imm(DLF,DLF,SB_FOR-0x380), imad_imm(SAV,TMP,4,255), _stl(NOP,4)]   # DLF = window + 0xc20 + f*0x380
                    entry+=[imad_imm(RAF,LANE,28,RAF), imad_imm(DLF,LANE,16,DLF), lds32_ur4(K,SAV,0x10,wsb=0), imad_imm(RA1,IDXN,4,255), isetp_lt_u32(TMP,END,pd=5), _stl(NOP,4)]   # K = s_seq[w] ; P5 = w < END  (the LDS reads SAV late: a different address register for the second one)
                    entry+=[iadd3_imm(RAF,RAF,SB_FOR), movr(RA,RAH), lds32_ur4(KH,RA1,0x10,wsb=0), waitsb(0x1), _stl(NOP,6), pred(mov(K,0xffffffff),0x8|5)]   # KH = s_seq[w+8] ; no home item for this warp -> dummy first item
                    entry+=[movr(1,TMP)]                                                                                       # R1 = warp id (diagnostics; R1 is the unused stack pointer)
                    if os.environ.get('HOME_NOHOME')=='1': entry+=[mov(K,0xffffffff), mov(IDXN,0x7fffffff), _stl(NOP,4)]   # diagnostic: no home items (first item is a dummy), foreign only
                    if os.environ.get('HOME_ZEROF')=='1':   # diagnostic: zero this warp's foreign buffer (reads of an unlanded copy then miss instead of hitting garbage)
                        entry+=[mov(50,0), _stl(NOP,4)]+[sts32_ur4_off(RAF,50,4*i) for i in range(7)]+[waitsb(0x4)]
                    top=len(entry); _marks={}
                    entry+=_trunc(8)
                    if _htr==18:   # dump block HOME_DUMP_BLOCK's s_seq[lane] (lanes 0-31) and END at out + 65536 + (w*32+lane)*8
                        _db=int(os.environ.get('HOME_DUMP_BLOCK','350'))
                        entry+=[imad_imm(55,LANE,4,255), imad_imm(50,1,32,LANE), _stl(NOP,4), lds32_ur4(52,55,0x10,wsb=0), imad_imm(50,50,8,255), _stl(NOP,4), imad_wide(50,50,1,OUT), waitsb(0x1), _stl(NOP,8)]
                        entry+=[isetp_ne_s(START,_db,2,stall=1), _stl(NOP,12), pred(stg32(50,52,65536),0xa), pred(stg32(50,END,65540),0xa), waitsb(0x3f), EXIT]
                    if _htr==9:   # dump (block 0, every warp): FQ FCNT K KH IDXN RA RAF DLF at out + 65536 + tid*32
                        entry+=[DEPBAR_SB0, isetp_ne_s(START,0,2,stall=1), shf_r_u32(50,TID,5)]   # (TID is RAH now: recover the warp from RAH? no -- use DUM = warp saved in setup)
                        entry+=[imad_imm(50,DUM,32,LANE), _stl(NOP,4), imad_imm(50,50,32,255), _stl(NOP,4), imad_wide(50,50,1,OUT), _stl(NOP,8)]
                        for i,r in enumerate([FQ,FCNT,K,KH,IDXN,RA,RAF,DLF]): entry+=[pred(stg32(50,r,65536+4*i),0xa)]
                        entry+=[waitsb(0x3f), EXIT]
                    if _htr==16:   # dump at the top of the SECOND item, every block (lane 0 of each warp): K K1 KH RA RA1 IDXN FI DUM ; R1 = w + 8*items
                        entry+=[DEPBAR_SB0, iadd3_imm(1,1,8), mov(50,8*int(os.environ.get('HOME_ITEM','2'))), _stl(NOP,4), isetp_lt_u32(1,50,pd=2), _stl(NOP,12)]      # P2 = fewer than HOME_ITEM items done
                        _ibd=len(entry); entry+=[None]                                                                             # @P2 skip
                        entry+=[isetp_ne_s(LANE,0,2,stall=1), iadd3_imm(50,1,-8), _stl(NOP,4), imad_imm(50,START,8,50), _stl(NOP,4), imad_imm(50,50,32,255), _stl(NOP,4), imad_wide(50,50,1,OUT), _stl(NOP,8)]
                        for i,r in enumerate([K,K1,KH,RA,RA1,IDXN,FI,END]): entry+=[pred(stg32(50,r,65536+4*i),0xa)]
                        entry+=[waitsb(0x3f), EXIT]
                        entry[_ibd]=pred(bra((len(entry)-(_ibd+1))*16),0x2)
                    entry+=[DEPBAR_SB0, isetp_ne_s(K,0xffffffff,4,stall=1), mov(DUM,0), _stl(NOP,11), pred(mov(DUM,1),0x8|4), pred(mov(K,0),0x8|4), _stl(NOP,4)]   # copies / lookups landed; dummy item (no config): tallies nothing
                    entry+=[imad_imm(TMP,K,32,255), waitsb(0x8)]                                                               # record address; previous REDG read its operands
                    entry+=[lds32_ur4(10,RA,0,wsb=0),lds32_ur4(11,RA,4,wsb=0),lds32_ur4(18,RA,8,wsb=0),lds32_ur4(12,RA,12,wsb=0),lds32_ur4(13,RA,16,wsb=0),lds32_ur4(20,RA,20,wsb=0),lds32_ur4(21,RA,24,wsb=0)]
                    entry+=[lds32_ur4(MSK,TMP,SB_REC,wsb=0), lds32_ur4(CFG,TMP,SB_REC+4,wsb=0)]+[lds32_ur4(22+i,TMP,SB_REC+8+4*i,wsb=0) for i in range(6)]
                    entry+=[isetp_lt_u32(FI,FCNT,pd=5), waitsb(0x1), _stl(NOP,11)]                                              # rays + record in registers ; P5 = the next item is foreign
                    entry+=_trunc(4)
                    _marks['loads']=len(entry)
                    _ibh=len(entry); entry+=[None]                                                                               # @!P5 BRA home_next
                    # foreign next: entry FI -> (k, q); its rays -> this warp's foreign buffer (free: this item's rays are in registers)
                    entry+=[mov(TMP,24), shfl_idx(SAV,FQ,FI,wsb=4), movr(RA1,RAF), _stl(NOP,4), isetp_lt_u32(LANE,TMP,pd=3), waitsb(0x10), iadd3_imm(FI,FI,1)]   # P3 = lane < 24 (second chunk); FI is read late by the SHFL: increment after its wait
                    entry+=[shf_r_u32(TMP,SAV,6), _stl(NOP,4), imad_imm(TMP,TMP,5958,255), _stl(NOP,4), shf_r_u32(K1,TMP,16), _stl(NOP,4)]   # k = (item>>6)/11
                    entry+=[imad_imm(TMP,K1,-(NCH*SUB),SAV), _stl(NOP,4), imad_wide(50,TMP,896,EPTR), _stl(NOP,6), imad_wide(50,LANE,16,50), _stl(NOP,6)]   # q ; &rays + lane*16
                    if _htr==10:   # dump (block 0, warps 1-3 lane 0..3): item k q src.lo src.hi DLF FI FCNT at out + 65536 + tid*32, then exit
                        entry+=[isetp_ne_s(START,0,2,stall=1), imad_imm(54,DUM,32,LANE), _stl(NOP,4), imad_imm(54,54,32,255), _stl(NOP,4), imad_wide(54,54,1,OUT), _stl(NOP,8)]
                        for i,r in enumerate([SAV,K1,TMP,50,51,DLF,FI,FCNT]): entry+=[pred(stg32(54,r,65536+4*i),0xa)]
                        entry+=[waitsb(0x3f), EXIT]
                    entry+=([NOP,NOP] if os.environ.get('HOME_NOFCOPY')=='1' else [ldgsts128(DLF,50,0), pred(ldgsts128(DLF,50,512,512),0x3)])+[LDGDEPBAR]
                    _ibj=len(entry); entry+=[None]                                                                               # BRA join
                    # home next: K1 = KH (= s_seq[IDXN]) or -1 past the end; refill KH one item ahead
                    _home_next=len(entry)
                    if _htr==10: entry+=[waitsb(0x3f), EXIT]
                    entry+=[movr(K1,KH), movr(RA1,RAH), isetp_lt_u32(IDXN,END,pd=5), iadd3_imm(IDXN,IDXN,8), _stl(NOP,4), imad_imm(SAV,IDXN,4,255), _stl(NOP,4), (NOP if os.environ.get('HOME_NOKH')=='1' else lds32_ur4(KH,SAV,0x10,wsb=0)), _stl(NOP,4), pred(mov(K1,0xffffffff),0x8|5)]   # (P5 is read 13 cycles after its ISETP)
                    _join=len(entry)
                    entry[_ibh]=pred(bra((_home_next-(_ibh+1))*16),0x8|5); entry[_ibj]=bra((_join-(_ibj+1))*16)
                    entry+=_trunc(5)
                    if os.environ.get('HOME_TALLY_BLOCK')=='1':   # diagnostic: tally into out[b*64 + cfg] (which block produced the hits)
                        entry+=[imad_imm(50,START,64,CFG), _stl(NOP,5), isetp_ne_s(K1,0xffffffff,2,stall=1), imad_wide(REC,50,4,OUT)]
                    else: entry+=[_stl(NOP,5), isetp_ne_s(K1,0xffffffff,2,stall=1), imad_wide(REC,CFG,4,OUT)]                         # (K1's predicated move needs 5 cycles) P2 = a next item exists ; tally address
                    entry+=prefilter_box_reg((10,11,18),(12,13,20),21,BLO=(22,23,24),BHI=(25,26,27),E=(28,29,30),SLO=(31,32,33),SHI=(34,35,14),A=(15,16,17))
                    W=_setup_words(); W[6]=imad_wide(24,MSK,1,AS); entry+=W+[mov(MSK,1)]   # 64-bit node add (rule 11; IMAD.WIDE stall 5 covers the OR at W[7])
                    _marks['prefetch']=len(entry); _marks['fk']=len(entry)
                    entry+=_block(); _marks['block']=len(entry)
                    entry+=_trunc(6)
                    entry+=[waitsb(0x3e), isetp_ne_s(DUM,0,4,stall=1), _stl(NOP,12), pred(mov(18,0xffffffff),0x4)]              # dummy item: force the miss result
                    entry+=_trunc(7)
                    if _htr==17:   # dump the resolved foreign entries, EVERY block (lanes 0-3 of each warp): FQ FCNT at out + 65536 + ((b*8+w)*4+lane)*8
                        entry+=[mov(50,4), _stl(NOP,4), isetp_lt_u32(LANE,50,pd=2), imad_imm(50,START,8,1), _stl(NOP,4), imad_imm(50,50,4,LANE), _stl(NOP,4), imad_imm(50,50,8,255), _stl(NOP,4), imad_wide(50,50,1,OUT), _stl(NOP,8)]
                        entry+=[pred(stg32(50,FQ,65536),0x2), pred(stg32(50,FCNT,65540),0x2), waitsb(0x3f), EXIT]
                    if _htr==15:   # dump right before the tally, EVERY block (lane 0 of each warp): K K1 CFG REC.lo FI FCNT RA TMP
                        entry+=[isetp_ne_s(LANE,0,2,stall=1), imad_imm(50,START,8,1), _stl(NOP,4), imad_imm(50,50,32,255), _stl(NOP,4), imad_wide(50,50,1,OUT), _stl(NOP,8)]
                        for i,r in enumerate([K,K1,CFG,REC,FI,FCNT,RA,RA1]): entry+=[pred(stg32(50,r,65536+4*i),0xa)]
                        entry+=[waitsb(0x3f), EXIT]
                    if _htr==12:   # dump right before the tally (block 0, every warp): REC.lo REC.hi CFG K MSK R18 K1 RA1
                        entry+=[isetp_ne_s(START,0,2,stall=1), imad_imm(50,DUM,32,LANE), _stl(NOP,4), imad_imm(50,50,32,255), _stl(NOP,4), imad_wide(50,50,1,OUT), _stl(NOP,8)]
                        for i,r in enumerate([REC,REC+1,CFG,K,MSK,18,K1,RA1]): entry+=[pred(stg32(50,r,65536+4*i),0xa)]
                        entry+=[waitsb(0x3f), EXIT]
                    if os.environ.get('HOME_NOTALLY')=='1': entry+=[waitsb(0x3e), isetp_ne_s(18,0xffffffff,0,1,pin=9), movr(K,K1), movr(RA,RA1), _stl(NOP,12)]   # diagnostic: no REDG
                    else: entry+=_tally_fast([movr(K,K1), movr(RA,RA1)], drain=0x3e)
                    _marks['tally']=len(entry)                                                                                   # sb0 (cp.async group / s_seq lookup) is not drained here
                    if _htr==14: entry+=[waitsb(0x3f), EXIT]                                                                    # exit after item 1 (before the loop-back branch)
                    ibra_top=len(entry); entry+=[None]
                    iexit=len(entry); entry+=[EXIT]
                    entry[ibra_top]=pred(bra((top-(ibra_top+1))*16),0x2)                                                        # @P2 loop
                    T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","64")
                    print(f"PERSIST(block-local dynamic, HOME_SLOT): grid {PGRID} blocks, {NCH*SUB} slots, loop top @{top}, body {ibra_top-top} instructions, exit @{iexit}; marks {_marks}")
                elif _ldg:
                    # ---- LDGSTS=1 (IAS): cp.async prefetch of the NEXT item into a per-warp shared buffer. Each lane copies 16 B:
                    # ray chunk `lane` (896 B = 56 chunks: lanes 0-31 and, @P3, lanes 0-23 again at +512) and @P4 lanes 0-1 the
                    # 32-B record; LDGDEPBAR commits the group on scoreboard 0, DEPBAR.LE SB0 at the next loop top waits for it.
                    # The group stays in flight across the TTU macro (the tally drain is narrowed to sb1-5). The work-list
                    # entry is arithmetic (slot = e/NCH, edge base = (e%NCH)*256), the grab chain for item N+2 overlaps item N.
                    # Shared: buffer[warp] at 0x200+warp*0x3a0 (rays @+0, record @+0x380). Registers: RA = lane's LDS ray
                    # address (offset form), DL = lane's cp.async destination (full window address), ZR = 0 (ATOMS address),
                    # NITEM = next item (-1 = none), NITEM2 = the one after. Same per-item LDS/prefilter/setup/block/tally as BULK.
                    assert _pias and _order and _pf and not _wt, "LDGSTS needs PERSIST_IAS + WL_ORDER + PREFILTER (and not WARP_TIMES)"
                    SB_BUF,SB_STRIDE,SB_REC=0x200,0x3a0,0x380
                    RA,DL,ZR,NITEM2=NIT,TID,EBASE,0
                    _mg=-(-(1<<23)//NCH); assert all(((e*_mg)>>23)==e//NCH for e in range(1<<16)), "magic divide by NCH"
                    entry+=[lop3_and(TMP,TID,0xffffffe0), mov_r_ur(WADDR+1,4), mov(ZR,0), mov(MSK,1), mov(SAV,24), _stl(NOP,5)]
                    entry+=[imad_imm(WADDR,TMP,SB_STRIDE//32,255), isetp_lt_u32(LANE,SAV,pd=3), mov(SAV,2), _stl(NOP,5)]           # warp*stride ; P3 = lane < 24
                    entry+=[imad_imm(RA,LANE,28,WADDR), iadd3_rr(WADDR,WADDR,WADDR+1), isetp_lt_u32(LANE,SAV,pd=4), _stl(NOP,4)]  # P4 = lane < 2 ; window base + warp*stride
                    entry+=[iadd3_imm(RA,RA,SB_BUF), iadd3_imm(WADDR,WADDR,SB_BUF), _stl(NOP,4)]
                    entry+=[imad_imm(DL,LANE,16,WADDR), _stl(NOP,5)]                                                              # lane's destination
                    def _issue(IR):   # IR = warp-uniform item index: entry arithmetic, per-lane source addresses, three cp.async, commit
                        s=[waitsb(0x2), shf_r_u32(TMP,IR,3), lop3_and(SAV,IR,7), _stl(NOP,3)]                # previous group has read its registers ; e ; sub
                        s+=[imad_imm(WADDR,TMP,_mg,255), imad_imm(SAV,SAV,32,255), _stl(NOP,3)]
                        s+=[shf_r_u32(NSLOT,WADDR,23), _stl(NOP,4)]                                             # k = e/NCH
                        s+=[imad_imm(NEBASE,NSLOT,-NCH,TMP), imad_wide(54,NSLOT,64,TAB), _stl(NOP,3)]          # r ; &rec[k]
                        s+=[imad_imm(NEBASE,NEBASE,256,SAV), _stl(NOP,4)]                                       # edge0
                        s+=[imad_wide(WADDR,NEBASE,28,EPTR), _stl(NOP,6)]                                       # &ray[edge0]
                        s+=[imad_wide(WADDR,LANE,16,WADDR), imad_wide(54,LANE,16,54), _stl(NOP,6)]              # + lane*16
                        if os.environ.get('LDG_NOCOPY')=='1': s+=[NOP,NOP,NOP,LDGDEPBAR]                   # diagnostic (with PF_FORCE_MISS): the copies' own cost
                        else: s+=[ldgsts128(DL,WADDR), pred(ldgsts128(DL,WADDR,512,512),3), pred(ldgsts128(DL,54,SB_REC),4), LDGDEPBAR]
                        return s
                    assert os.environ.get('LOOP_TIMES')!='2', "LOOP_TIMES=2 was the single-deep chain diagnostic"
                    VALB=43                                                                                 # grab value for item N+2 (EADR+1 is free in this loop)
                    # The grab is pipelined TWO items ahead and its ATOMS lives on scoreboard 0 with the copy group (sb1-5 are the TTULD results that the tally drains): the shared atomic (lane 0) for item N+3 is issued at the top of item N,
                    # its value is broadcast at the top of N+1 and looked up (s_seq) during N+1's prefilter; measured: SHFL and the
                    # s_seq LDS cost ~150 cycles each but the same-address ATOMS of 8 warps serialise to 1,100 cycles median (3,600 p90),
                    # which the old loop hid under its 2,100-cycle load round trip.
                    def _chain_b(NR):   # broadcast grab value (VALB) -> item index into NR (or -1 when the block's items are exhausted)
                        if os.environ.get('LDG_NOSEQ')=='1': c=[waitsb(0x10), movr(SAV,VALB), _stl(NOP,4)]   # diagnostic: identity order, no s_seq lookup
                        else: c=[waitsb(0x10), imad_imm(TMP,VALB,4,255), _stl(NOP,4), lds32_ur4(SAV,TMP,0x10,wsb=4), waitsb(0x10)]
                        c+=[imad_wide(WADDR,SAV,PGRID,255), _stl(NOP,6), iadd3_rr(NR,WADDR,START), isetp_lt_u32(VALB,END,pd=5), _stl(NOP,12), pred(mov(NR,0xffffffff),0x8|5)]
                        return c
                    # first item: grab 1 -> ITEM (exit if none), its copy; grab 2 -> NITEM; grab 3 issued (consumed at the first loop top)
                    entry+=[isetp_ne_s(LANE,0,0,stall=1), _stl(NOP,12), pred(atoms_add(VAL,ZR,ONE,wsb=0),0x8), waitsb(0x1), shfl_idx0(VALB,VAL,wsb=4), waitsb(0x10)]
                    entry+=[imad_imm(TMP,VALB,4,255), _stl(NOP,4), lds32_ur4(SAV,TMP,0x10,wsb=0), waitsb(0x1)]
                    entry+=[imad_wide(WADDR,SAV,PGRID,255), _stl(NOP,6), iadd3_rr(ITEM,WADDR,START), isetp_lt_u32(VALB,END), _stl(NOP,12)]
                    ibra_exit=len(entry); entry+=[None]                                                   # @!P0 BRA exit
                    entry+=[isetp_ne_s(LANE,0,0,stall=1), _stl(NOP,12), pred(atoms_add(VAL,ZR,ONE,wsb=0),0x8)]+_issue(ITEM)
                    entry+=[waitsb(0x1), shfl_idx0(VALB,VAL,wsb=4)]+_chain_b(NITEM)+[pred(atoms_add(VAL,ZR,ONE,wsb=0),0x8)]
                    top=len(entry); _marks={}
                    if _lt: entry+=[cs2r_clklo(42)]
                    entry+=[DEPBAR_SB0, isetp_ne_s(NITEM,0xffffffff,2,stall=1), isetp_ne_s(LANE,0,0,stall=1), imad_imm(TMP,LANE,-28,RA), waitsb(0x8)]   # this item's copy landed; P2 = a next item exists; P0 = lane != 0; record base; previous REDG has read MSK/REC
                    entry+=[lds32_ur4(10,RA,0,wsb=0),lds32_ur4(11,RA,4,wsb=0),lds32_ur4(18,RA,8,wsb=0),lds32_ur4(12,RA,12,wsb=0),lds32_ur4(13,RA,16,wsb=0),lds32_ur4(20,RA,20,wsb=0),lds32_ur4(21,RA,24,wsb=0)]
                    entry+=[lds32_ur4(MSK,TMP,SB_REC,wsb=0), lds32_ur4(CFG,TMP,SB_REC+4,wsb=0)]+[lds32_ur4(22+i,TMP,SB_REC+8+4*i,wsb=0) for i in range(6)]
                    entry+=[shfl_idx0(VALB,VAL,wsb=4), waitsb(0x1)]                                           # grab value for item N+2 (its ATOMS, on sb0 like the copy group, was waited by the DEPBAR) ; rays + record in registers
                    _marks['loads']=len(entry)
                    if _lt: entry+=[imad_wide(54,ITEM,16,OUT), cs2r_clklo(SAV), _stl(NOP,6), _stg_rd5(54,SAV,65540), waitsb(0x20)]
                    _ibs=len(entry); entry+=[None]                                                          # @!P2 BRA over the next item's copy
                    entry+=_issue(NITEM)
                    entry[_ibs]=pred(bra((len(entry)-(_ibs+1))*16),0xa)
                    entry+=[waitsb(0x10), pred(atoms_add(VAL,ZR,ONE,wsb=0),0x8)]                            # the SHFL has read VAL: lane 0 grabs item N+3
                    entry+=[imad_wide(REC,CFG,4,OUT)]                                                       # tally address
                    entry+=prefilter_box_reg((10,11,18),(12,13,20),21,BLO=(22,23,24),BHI=(25,26,27),E=(28,29,30),SLO=(31,32,33),SHI=(34,35,14),A=(15,16,17))
                    W=_setup_words(); W[6]=imad_wide(24,MSK,1,AS); entry+=W+[mov(MSK,1)]   # 64-bit node add (rule 11; IMAD.WIDE stall 5 covers the OR at W[7])
                    _marks['prefetch']=len(entry)
                    entry+=_chain_b(NITEM2)                                                                 # item N+2's index from the broadcast grab value
                    _marks['fk']=len(entry)
                    entry+=_block(); _marks['block']=len(entry)
                    if _lt: entry+=[waitsb(0x3e), cs2r_clklo(SAV), imad_wide(54,ITEM,16,OUT), _stl(NOP,6), _stg_rd5(54,42,65536), _stg_rd5(54,SAV,65544)]
                    entry+=_tally_fast([movr(ITEM,NITEM), movr(NITEM,NITEM2)], drain=0x3e); _marks['tally']=len(entry)   # sb0 (the prefetch group) is NOT drained here
                    if _lt: entry+=[cs2r_clklo(TMP), _stl(NOP,6), _stg_rd5(54,TMP,65548), waitsb(0x20)]
                    ibra_top=len(entry); entry+=[None]
                    iexit=len(entry); entry+=[EXIT]
                    entry[ibra_exit]=pred(bra((iexit-(ibra_exit+1))*16),0x8)
                    entry[ibra_top]=pred(bra((top-(ibra_top+1))*16),0x2)                                 # @P2 loop
                    T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","64")
                    print(f"PERSIST(block-local dynamic, LDGSTS prefetch): grid {PGRID} blocks, {NCH*SUB} warp-items/pair, loop top @{top}, body {ibra_top-top} instructions, exit @{iexit}; marks {_marks}")
                elif _bulk:
                    # ---- BULK=1 (IAS): the NEXT item's rays (896 B) and record (32 B) are fetched by the TMA unit -- UBLKCP, the 1-D
                    # bulk copy (no tensor map), completing on a per-warp mbarrier -- into a per-warp shared buffer while the current
                    # item runs. The item then starts with 15 LDS instead of 17 LDG round trips through a queue shared by 32 warps
                    # (measured: 2100 cycles from loop top to "loads landed", 766 more for the tally's REDG to read its operands).
                    # Nothing is left pending on a scoreboard across the TTU block: the copy is tracked by the mbarrier only.
                    # The IAS work-list entry is pure arithmetic (entry e = item>>3: slot = e/NCH, edge_base = (e%NCH)*256), so the
                    # entry loads disappear too; the grab chain (ATOMS -> SHFL -> LDS s_seq) is the only dependency before the copy.
                    # Shared memory: mbarrier[warp] at 0x180+warp*8; buffer[warp] at 0x200+warp*0x3a0 (rays @+0, record @+0x380).
                    # Uniform registers: UR8:9 {dst, mbarrier}, UR16:17 {dst+0x380, mbarrier}, UR10:11 src rays, UR12:13 src record,
                    # UR14 = 896, UR15 = 32. Registers: RA = this lane's ray slot address, PAR = mbarrier phase parity, TX = 928.
                    assert _pias and _order and _pf and not _wt, "BULK needs PERSIST_IAS + WL_ORDER + PREFILTER (and not WARP_TIMES)"
                    SB_BUF,SB_STRIDE,SB_REC,SB_MBAR=0x200,0x3a0,0x380,0x180                             # 8 x 928 B end at 0x1f00: shared offsets >= 0x2000 fault (the 9216 B the cubin declares include the 1 KB reserved window)
                    RA,PAR,TX=NIT,0,EBASE                                                             # NIT is dead after the prologue; R0 is free in the IAS loop; EBASE is not carried any more
                    URD,URM,URS,URR,URN,URN2,URD2=8,9,10,12,14,15,16
                    _mg=-(-(1<<23)//NCH); assert all(((e*_mg)>>23)==e//NCH for e in range(1<<16)), "magic divide by NCH"
                    _bp=int(os.environ.get('BULK_PROBE','0'))                                           # diagnostic bisection: dump registers from block 0 and EXIT at a chosen point
                    def _bp_dump(wait_mbar=False,lds=True):
                        d=[]; _so=os.environ.get('SMEM_OFF')
                        if wait_mbar: _t=len(entry)+len(d); d+=[syncs_trywait(3,URM,PAR), waitsb(0x1), pred(bra(-3*16),0xb)]
                        d+=[imad_imm(TMP,LANE,-28,RA), isetp_ne_s(START,0,2,stall=1), lop3_and(SAV,TID,0xff), _stl(NOP,3)]   # P2 = ctaid != 0
                        if _so: d+=[lds32_ur4(10+i,255,int(_so,0)+4*i,wsb=0) for i in range(7)]+[lds32_ur4(22+i,255,int(_so,0)+28+4*i,wsb=0) for i in range(8)]+[waitsb(0x1)]   # bounds probe: [RZ+UR4+SMEM_OFF]
                        elif lds: d+=[lds32_ur4(10+i,RA,4*i,wsb=0) for i in range(7)]+[lds32_ur4(22+i,TMP,SB_REC+4*i,wsb=0) for i in range(8)]+[waitsb(0x1)]
                        d+=[lop3_and(SAV,TID,0xff), _stl(NOP,4), imad_imm(SAV,SAV,128,255), _stl(NOP,4), imad_wide(EADR,SAV,1,OUT), _stl(NOP,6)]      # out + 65536 + tid*128
                        if _bp==2: d+=[_stl(NOP,15)]*200                                                   # ~3000 cycles for the copy to land before the dump
                        d+=[shf_r_u32(SAV,TID,5), _stl(NOP,4), imad_imm(SAV,SAV,8,255), _stl(NOP,4), lds32_ur4(30,SAV,SB_MBAR,wsb=0), lds32_ur4(31,SAV,SB_MBAR+4,wsb=0), waitsb(0x1)]   # the warp's mbarrier words
                        d+=[mov_r_ur(40+i,8+i) for i in range(2)]+[mov_r_ur(32+i,10+i) for i in range(4)]+[mov_r_ur(19,14), mov_r_ur(21,15), mov_r_ur(17,16), mov_r_ur(15,17), _stl(NOP,4)]   # UR8..UR17
                        _dv=[10+i for i in range(7)]+[22+i for i in range(8)]+[RA,NSLOT,NEBASE,WADDR,WADDR+1,54,55,ITEM,30,31,40,41,32,33,34,35,19,21,17,15]
                        d+=[pred(stg32(EADR,r,65536+4*i),0xa) for i,r in enumerate(_dv)]
                        return d+[waitsb(0x3f), EXIT]
                    if _bp==8: entry+=_bp_dump(lds=False)
                    # per-warp setup (once): addresses, mbarrier init (arrival count 1), fence to the async proxy, constants
                    entry+=[lop3_and(TMP,TID,0xffffffe0), shf_r_u32(SAV,TID,5), mov(TX,896+32), mov(PAR,0), mov(MSK,1), mov_r_ur(WADDR+1,4), _stl(NOP,2)]
                    entry+=[imad_imm(WADDR,TMP,SB_STRIDE//32,255), imad_imm(SAV,SAV,8,255), _stl(NOP,3)]      # warp*stride ; warp*8
                    entry+=[imad_imm(RA,LANE,28,WADDR), iadd3_imm(NSLOT,WADDR,SB_BUF), iadd3_imm(NEBASE,SAV,SB_MBAR), _stl(NOP,3)]
                    entry+=[iadd3_imm(RA,RA,SB_BUF), iadd3_rr(NSLOT,NSLOT,WADDR+1), iadd3_rr(NEBASE,NEBASE,WADDR+1), _stl(NOP,3)]   # full shared-window addresses (window base in UR4)
                    if _bp==9: entry+=_bp_dump(lds=False)
                    entry+=[iadd3_imm(TMP,NSLOT,SB_REC), r2ur(URD,NSLOT), r2ur(URM,NEBASE), r2ur(URD2+1,NEBASE), _stl(NOP,3), r2ur(URD2,TMP)]
                    entry+=[umov(URN,int(os.environ.get('BULK_RAYUNITS',896//16))), umov(URN2,32//16), umov(URS,0x1ffffe), umov(URS+1,0x7fff800), _stl(NOP,4)]   # copy sizes in 16-BYTE UNITS (nvcc: 1024 B -> UR 0x40); mbarrier init word for arrival count 1 = {(2^20-1)<<1, (2^20-1)<<11} exactly as nvcc lowers mbarrier.init ({1,0} raises an unspecified launch failure)
                    if _bp==10: entry+=_bp_dump(lds=False)
                    if _bp==5: entry+=_bp_dump()
                    entry+=[fence_view_async(1), waitsb(0x2), syncs_exch64(URM,URS), waitsb(0x3), MEMBAR_ALL_CTA, fence_view_async(1), waitsb(0x2)]   # exactly nvcc's mbarrier.init lowering: fence, EXCH, membar, fence (each waited)
                    if _bp==6: entry+=_bp_dump()
                    def _issue(IR,copies=True):   # IR = warp-uniform item index: entry arithmetic, source addresses, arrive+expect-tx, the two copies
                        s=[waitsb(0x2), shf_r_u32(TMP,IR,3), lop3_and(SAV,IR,7), _stl(NOP,3)]                # (previous copies have read their URs) e = item>>3 ; sub
                        s+=[imad_imm(WADDR,TMP,_mg,255), imad_imm(SAV,SAV,32,255), _stl(NOP,3)]              # e*magic ; sub*32
                        s+=[shf_r_u32(NSLOT,WADDR,23), _stl(NOP,4)]                                           # k = e/NCH (slot = config)
                        s+=[imad_imm(NEBASE,NSLOT,-NCH,TMP), imad_wide(54,NSLOT,64,TAB), _stl(NOP,3)]        # r = e - k*NCH ; &rec[k]
                        s+=[imad_imm(NEBASE,NEBASE,256,SAV), _stl(NOP,4)]                                     # edge0 = r*256 + sub*32
                        s+=[imad_wide(WADDR,NEBASE,28,EPTR), _stl(NOP,6)]                                     # &ray[edge0]
                        s+=[r2ur(URS,WADDR), r2ur(URS+1,WADDR+1), r2ur(URR,54), r2ur(URR+1,55)]
                        s+=[pred(syncs_arrive_tx(URM,TX),0x8), _stl(NOP,8)]                                   # lane 0: arrive + expect 928 bytes (P0 = lane != 0, >= 13 cycles old)
                        # UBLKCP is issued once per ACTIVE LANE (nvcc wraps it in an ELECT loop): issue from lane 0 only, inside a
                        # BSSY/BSYNC convergence region (P0 = lane != 0 is >= 13 cycles old here)
                        if copies:
                            cp=[ublkcp(URD,URS,URN)]+([] if os.environ.get('BULK_NOREC')=='1' else [ublkcp(URD2,URR,URN2)])
                            s+=[bssy(0,(len(cp)+1)*16), pred(bra(len(cp)*16),0x0)]+cp+[bsync(0)]
                        return s
                    # first item: grab, index, exit test, its copy
                    entry+=[isetp_ne_s(LANE,0,0,stall=1), mov(TMP,0), _stl(NOP,11), pred(atoms_add(VAL,TMP,ONE,wsb=2),0x8), waitsb(0x4), shfl_idx0(VAL,VAL), waitsb(0x1)]
                    entry+=[imad_imm(TMP,VAL,4,255), _stl(NOP,4), lds32_ur4(SAV,TMP,0x10,wsb=0), waitsb(0x1)]
                    entry+=[imad_wide(WADDR,SAV,PGRID,255), _stl(NOP,6), iadd3_rr(ITEM,WADDR,START), isetp_lt_u32(VAL,END), _stl(NOP,12)]
                    ibra_exit=len(entry); entry+=[None]                                                   # @!P0 BRA exit
                    if _bp==7: entry+=_bp_dump()
                    if _bp and os.environ.get('ZERO_BUF')=='1':                                            # probe: clear this warp's buffer first (stale data from earlier launches would mask a missing copy)
                        entry+=[mov(TMP,0), imad_imm(SAV,LANE,-28,RA), _stl(NOP,4)]+[sts32_ur4_off(RA,TMP,4*i) for i in range(7)]+[sts32_ur4_off(SAV,TMP,SB_REC+4*i) for i in range(8)]+[waitsb(0x4), _stl(NOP,8)]
                    entry+=[isetp_ne_s(LANE,0,0,stall=1)]+_issue(ITEM,copies=(_bp!=3))
                    if _bp in (1,2,3): entry+=_bp_dump(wait_mbar=(_bp==1))                                  # 1 = copies + wait; 2 = copies, no wait; 3 = no copies
                    top=len(entry); _marks={}
                    if _lt: entry+=[cs2r_clklo(TID), imad_wide(EADR,ITEM,16,OUT)]                       # TID is dead after the prologue
                    _tw=len(entry); entry+=[syncs_trywait(3,URM,PAR), waitsb(0x1), None]; entry[_tw+2]=pred(bra(-3*16),0xb)   # spin until this item's copy landed (phase PAR)
                    entry+=[lop3_xor_imm(PAR,PAR,1), isetp_ne_s(LANE,0,0,stall=1), imad_imm(TMP,LANE,-28,RA), mov(NITEM,0), waitsb(0x8)]   # next parity; P0 = lane != 0; record base; counter address; previous REDG has read MSK/REC
                    entry+=[lds32_ur4(10,RA,0,wsb=0),lds32_ur4(11,RA,4,wsb=0),lds32_ur4(18,RA,8,wsb=0),lds32_ur4(12,RA,12,wsb=0),lds32_ur4(13,RA,16,wsb=0),lds32_ur4(20,RA,20,wsb=0),lds32_ur4(21,RA,24,wsb=0)]
                    entry+=[lds32_ur4(MSK,TMP,SB_REC,wsb=0), lds32_ur4(CFG,TMP,SB_REC+4,wsb=0)]+[lds32_ur4(22+i,TMP,SB_REC+8+4*i,wsb=0) for i in range(6)]
                    entry+=[pred(atoms_add(VAL,NITEM,ONE,wsb=2),0x8), waitsb(0x1)]                          # lane 0: next grab ; rays + record in registers
                    _marks['loads']=len(entry)
                    if _lt: entry+=[cs2r_clklo(55), _stl(NOP,6), _stg_rd5(EADR,55,65540)]
                    entry+=[imad_wide(REC,CFG,4,OUT)]                                                       # tally address
                    entry+=prefilter_box_reg((10,11,18),(12,13,20),21,BLO=(22,23,24),BHI=(25,26,27),E=(28,29,30),SLO=(31,32,33),SHI=(34,35,14),A=(15,16,17))
                    W=_setup_words(); W[6]=imad_wide(24,MSK,1,AS); entry+=W+[mov(MSK,1)]   # 64-bit node add (rule 11; IMAD.WIDE stall 5 covers the OR at W[7])                        # node = AS + rec.node_off; MSK back to the tally's 1
                    _marks['prefetch']=len(entry)
                    if _lt: entry+=[waitsb(0x20)]
                    entry+=[waitsb(0x4), shfl_idx0(VAL,VAL,wsb=4), waitsb(0x10), imad_imm(TMP,VAL,4,255), _stl(NOP,4), lds32_ur4(SAV,TMP,0x10,wsb=4), waitsb(0x10)]   # next grab -> item index
                    entry+=[imad_wide(WADDR,SAV,PGRID,255), _stl(NOP,6), iadd3_rr(NITEM,WADDR,START), isetp_lt_u32(VAL,END,pd=2), _stl(NOP,12)]   # NITEM ; P2 = next item exists
                    _ibs=len(entry); entry+=[None]                                                          # @!P2 BRA over the copy
                    entry+=_issue(NITEM)
                    entry[_ibs]=pred(bra((len(entry)-(_ibs+1))*16),0xa)
                    _marks['fk']=len(entry)
                    entry+=_block(); _marks['block']=len(entry)
                    if _lt: entry+=[waitsb(0x3f), cs2r_clklo(SAV), _stl(NOP,6), _stg_rd5(EADR,TID,65536), _stg_rd5(EADR,SAV,65544)]
                    entry+=_tally_fast([movr(ITEM,NITEM)]); _marks['tally']=len(entry)
                    if _lt: entry+=[cs2r_clklo(TMP), _stl(NOP,6), _stg_rd5(EADR,TMP,65548), waitsb(0x20)]
                    ibra_top=len(entry); entry+=[None]
                    iexit=len(entry); entry+=[EXIT]
                    entry[ibra_exit]=pred(bra((iexit-(ibra_exit+1))*16),0x8)
                    entry[ibra_top]=pred(bra((top-(ibra_top+1))*16),0x2)                                 # @P2 loop
                    T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","64")
                    print(f"PERSIST(block-local dynamic, BULK prefetch): grid {PGRID} blocks, {NCH*SUB} warp-items/pair, loop top @{top}, body {ibra_top-top} instructions, exit @{iexit}; marks {_marks}")
                else:
                    entry+=[isetp_ne_p(LANE,0,0), NOP, NOP, pred(atoms_add(VAL,TMP,ONE,wsb=2),0x8), waitsb(0x4), shfl_idx0(VAL,VAL), waitsb(0x1)]  # first grab
                    if _order: entry+=[imad_imm(TMP,VAL,4,255), NOP, NOP, NOP, NOP, lds32_ur4(SAV,TMP,0x10,wsb=0), waitsb(0x1)]   # grab -> item index through s_seq
                    entry+=[imad_wide(WADDR,SAV if _order else VAL,PGRID,255), NOP, NOP, iadd3_rr(ITEM,WADDR,START), NOP, NOP, NOP, NOP, isetp_lt_u32(VAL if _order else ITEM,END), NOP, NOP, NOP, NOP]   # item = ctaid + PGRID*grab; P0 = item < nitems (WL_ORDER: grab < this block's count)
                    ibra_exit=len(entry); entry+=[None]                                                   # @!P0 BRA exit (patched below)
                    entry+=[lop3_and(TMP,ITEM,0xfffffff8), NOP, NOP, NOP, NOP, NOP, imad_wide(WADDR,TMP,WLS//SUB,WL), NOP, NOP]   # &entry[item>>3]
                    entry+=[ldg32(MSK,WADDR,64,wsb=0), ldg32(EBASE,WADDR,68,wsb=0)]
                    if not _pias: entry+=[ldg32(EPTR,WADDR,72,wsb=0), ldg32(EPTR+1,WADDR,76,wsb=0)]
                    entry+=[waitsb(0x1)]
                    top=len(entry); _marks={}
                    _lt=os.environ.get('LOOP_TIMES')=='1'                                                # diagnostic (IAS): per-item SR_CLOCKLO at loop top / loads landed / after the TTU drain / loop end -> out+65536+item*16
                    if _lt: assert _pias; entry+=[cs2r_clklo(55)]                                        # R55, R0 are free in the IAS loop
                    # ---- scheduled body: independent chains interleaved so that every dependent step is >= 5 cycles behind
                    # its producers without NOP padding (cycle counts in the comments assume stall 1 unless stated) ----
                    ESZ=28 if _pias else 24
                    entry+=[isetp_ne_s(LANE,0,0,stall=1), mov(NITEM,0), lop3_and(TMP,ITEM,7)]           # t0 P0 (ready t5); t1 shared addr; t2 TMP = item&7
                    entry+=[imad_wide(REC,MSK,64,TAB)]                                                    # t3 (stall 5) &rec[slot]
                    entry+=[imad_wide(EADR,TMP,32,255)]                                                   # t8 (stall 5) EADR.lo = sub*32
                    if _pias:
                        NODEOFF_R=MSK
                        recl=[ldg32(NODEOFF_R,REC,0,wsb=0), ldg32(CFG,REC,4,wsb=0)]+([ldg32(22+i,REC,8+4*i,wsb=0) for i in range(6)] if _pf else [])
                    else:
                        recl=[ldg32(CFG,REC,48,wsb=0)]+[ldg32(M[i],REC,4*i,wsb=0) for i in range(12)]
                    entry+=recl[:1]+[pred(atoms_add(VAL,NITEM,ONE,wsb=2),0x8)]+recl[1:5]                  # t13.. record loads; t14 lane 0: next grab (P0 from t0: 14 cycles; address NITEM untouched until the wait)
                    entry+=[iadd3_rr(TMP,EBASE,EADR)]                                                     # t20 (stall 2) edge_base + sub*32 (EADR ready t13)
                    entry+=recl[5:10]+[NOP]*max(0,5-len(recl[5:10]))                                      # >= 5 cycles
                    entry+=[iadd3_rr(TMP,TMP,LANE)]                                                       # + lane (stall 2)
                    entry+=recl[10:]+([mov(MSK,1)] if not _pias else [NOP])+[NOP]*max(0,4-len(recl[10:]))   # RAY: MSK (slot) is consumed, becomes the tally's 1; >= 5 cycles
                    entry+=[imad_wide(EADR,TMP,ESZ,EPTR)]                                                 # (stall 5) &ray/edge
                    if _pias:
                        entry+=[ldg32(10,EADR,0,wsb=0),ldg32(11,EADR,4,wsb=0),ldg32(18,EADR,8,wsb=0),ldg32(12,EADR,12,wsb=0),
                                ldg32(13,EADR,16,wsb=0),ldg32(20,EADR,20,wsb=0),ldg32(21,EADR,24,wsb=0)]
                    else:
                        entry+=[ldg32(LLO[0],EADR,0,wsb=0),ldg32(LLO[1],EADR,4,wsb=0),ldg32(LLO[2],EADR,8,wsb=0),
                                ldg32(LLD[0],EADR,12,wsb=0),ldg32(LLD[1],EADR,16,wsb=0),ldg32(LLD[2],EADR,20,wsb=0)]
                    _marks['loads']=len(entry)
                    # next item + its entry prefetch, overlapping the loads above (the shuffle lands on sb4, not the loads' sb0)
                    _ssb=int(os.environ.get('SCHED_SHFL_SB','4'))                                        # bisection knob: scoreboard of the broadcast
                    entry+=[waitsb(0x4), shfl_idx0(VAL,VAL,wsb=_ssb), waitsb(1<<_ssb)]
                    if _order: entry+=[imad_imm(TMP,VAL,4,255), NOP, NOP, NOP, NOP, lds32_ur4(SAV,TMP,0x10,wsb=_ssb), waitsb(1<<_ssb)]   # grab -> item index through s_seq
                    entry+=[imad_wide(WADDR,SAV if _order else VAL,PGRID,255), NOP, NOP, iadd3_rr(NITEM,WADDR,START), NOP, NOP, NOP]
                    entry+=[isetp_lt_u32(VAL if _order else NITEM,END,pd=2), lop3_and(TMP,NITEM,0xfffffff8), NOP, NOP, NOP, NOP]   # P2 = next item exists (stall 7)
                    # NOTE: these must NOT stay outstanding across the TTU block (loads left pending on sb4 hang the macro, like
                    # the MUFU-on-sb0 case): they go on sb0 with the item's loads and are drained by the same wait below.
                    entry+=[pred(imad_wide(WADDR,TMP,WLS//SUB,WL),0x2), pred(ldg32(NSLOT,WADDR,64,wsb=0),0x2), pred(ldg32(NEBASE,WADDR,68,wsb=0),0x2)]
                    if not _pias: entry+=[pred(ldg32(NEPTR,WADDR,72,wsb=0),0x2), pred(ldg32(NEPTR+1,WADDR,76,wsb=0),0x2)]
                    entry+=[waitsb(0x1)]                                                                  # all loads landed (the prefetch was issued ~20 cycles after the item's loads: same round trip)
                    entry+=[imad_wide(REC,CFG,4,OUT)]                                                     # tally address, off the tail (REC's loads are complete)
                    _marks['prefetch']=len(entry)
                    if _lt: entry+=[cs2r_clklo(0)]
                    if _pias:
                        if _pf: entry+=prefilter_box_reg((10,11,18),(12,13,20),21,BLO=(22,23,24),BHI=(25,26,27),E=(28,29,30),SLO=(31,32,33),SHI=(34,35,14),A=(15,16,17))
                        W=_setup_words(); W[6]=imad_wide(24,NODEOFF_R,1,AS)                                # node = AS + rec.node_off (64-bit; the OR at W[7] reads R25 >= 5 cycles later)
                        entry+=W+[mov(MSK,1)]+[NOP]*4                                                     # MSK (node_off) consumed by W[6]; now the tally's 1
                    else:
                        entry+=_fk_and_setup(interleave=os.environ.get('SCHED_INTERLEAVE','1')=='1')      # bisection knob
                    _marks['fk']=len(entry)
                    _it=os.environ.get('ITEM_TIMES')=='1'                                                # diagnostic: per-item (before,after macro) globaltimer at out+65536+item*8
                    if _it: entry+=[imad_wide(EADR,ITEM,8,OUT), isetp_ne_s(LANE,0,0,stall=1)]+[NOP]*12+[cs2r_gtlo(SAV)]+[NOP]*6+[pred(stg32(EADR,SAV,65536),0x8)]+[NOP]*2
                    entry+=_block(); _marks['block']=len(entry)
                    if _lt:
                            entry+=[waitsb(0x3f), cs2r_clklo(SAV), imad_wide(EADR,ITEM,16,OUT)]+[NOP]*5+[_stg_rd5(EADR,55,65536), _stg_rd5(EADR,0,65540), _stg_rd5(EADR,SAV,65544)]
                    if _it: entry+=[waitsb(0x3f), cs2r_gtlo(SAV)]+[NOP]*6+[pred(stg32(EADR,SAV,65540),0x8)]+[NOP]*2   # after the TTU results landed (the tally waits the same scoreboards)
                    _mv=[movr(ITEM,NITEM), movr(EBASE,NEBASE)]+([movr(EPTR,NEPTR), movr(EPTR+1,NEPTR+1)] if not _pias else [])
                    if os.environ.get('SCHED_TALLY','fast')=='fast': entry+=_tally_fast(_mv)              # bisection knob
                    else: entry+=_tally()+[movr(REC,EADR),movr(REC+1,EADR+1)]+_mv                         # legacy tally used EADR; loop end waits sb3 either way
                    _marks['tally']=len(entry)
                    # the REDG reads MSK (=1) and REC asynchronously after issue: wait on its read scoreboard (sb3) before reuse
                    entry+=[waitsb(0x8), movr(MSK,NSLOT)]
                    if _lt: entry+=[cs2r_clklo(TMP)]+[NOP]*5+[_stg_rd5(EADR,TMP,65548), waitsb(0x20)]
                    ibra_top=len(entry); entry+=[None]
                    iexit=len(entry)
                    if _wt:
                        entry+=[cs2r_gtlo(TMP), shf_r_u32(SAV,TID,5), imad_wide(WADDR,START,8,255)]+[NOP]*4+[iadd3_rr(WADDR,WADDR,SAV)]+[NOP]*4
                        entry+=[imad_wide(WADDR,WADDR,16,OUT), isetp_ne_s(LANE,0,0,stall=1)]+[NOP]*13
                        entry+=[pred(stg32(WADDR,55,4096),0x8), pred(stg32(WADDR,NIT,4100),0x8), pred(stg32(WADDR,TMP,4104),0x8)]+[NOP]*4
                    entry+=[EXIT]
                    entry[ibra_exit]=pred(bra((iexit-(ibra_exit+1))*16),0x8)
                    entry[ibra_top]=pred(bra((top-(ibra_top+1))*16),0x2)                                 # @P2 loop
                    T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","64")
                    print(f"PERSIST(block-local dynamic, scheduled): grid {PGRID} blocks, {NCH*SUB} warp-items/pair, loop top @{top}, body {ibra_top-top} instructions, exit @{iexit}; marks {_marks}")
            else:
              top=len(entry)
              entry+=[isetp_lt_u32(ITEM,NIT), NOP, NOP, NOP, NOP]                                  # P0 = item < nitems (strict)
              ibra_exit=len(entry); entry+=[None]                                                   # @!P0 BRA exit (patched below)
              _marks={}
              entry+=[imad_wide(WADDR,ITEM,WLS,WL), NOP, NOP, ldg32(MSK,WADDR,64,wsb=0), ldg32(EBASE,WADDR,68,wsb=0), waitsb(0x1)]
              _marks['worklist']=len(entry)
              entry+=[imad_wide(REC,MSK,64,TAB), NOP, NOP]                                          # &rec[slot]
              if _pias:
                  NODEOFF_R=MSK                                                                      # slot is consumed; reuse for node_off
                  entry+=[ldg32(NODEOFF_R,REC,0,wsb=0), ldg32(CFG,REC,4,wsb=0)]
                  if _pf: entry+=[ldg32(22+i,REC,8+4*i,wsb=0) for i in range(6)]                    # config box lo xyz, hi xyz (grown by eps)
                  entry+=[waitsb(0x1)]
                  _marks['record']=len(entry)
                  entry+=[iadd3_rr(TMP,EBASE,TID), NOP, NOP, imad_wide(EADR,TMP,28,EPTR), NOP, NOP] # &ray[edge_base + tid] (28B)
                  entry+=[ldg32(10,EADR,0,wsb=0),ldg32(11,EADR,4,wsb=0),ldg32(18,EADR,8,wsb=0),      # origin -> R10,R11,R18
                          ldg32(12,EADR,12,wsb=0),ldg32(13,EADR,16,wsb=0),ldg32(20,EADR,20,wsb=0),   # unit dir -> R12,R13,R20
                          ldg32(21,EADR,24,wsb=0),waitsb(0x1)]                                      # tmax = L -> R21
                  _marks['edge']=len(entry)
                  if _pf: entry+=prefilter_box_reg((10,11,18),(12,13,20),21,BLO=(22,23,24),BHI=(25,26,27),E=(28,29,30),SLO=(31,32,33),SHI=(34,35,14),A=(15,16,17))
                  entry+=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),
                          mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428))]
                  entry+=[(imad_wide(24,NODEOFF_R,1,AS)[0], (imad_wide(24,NODEOFF_R,1,AS)[1] & ~(0xf<<41)) | (6<<41)), (lop3_or(25,25,_ntag) if _ntag else NOP), mov(26,0), mov(27,0)]  # node = AS + rec.node_off, 64-bit (rule 11)
                  entry+=[mov(19,int(os.environ.get('TMIN','0x0'),0)), mov(28,0),mov(30,0),mov(32,0),mov(34,0)]+[NOP]*4
                  _marks['fk']=len(entry)
              else:
                  entry+=[ldg32(CFG,REC,48,wsb=0), ldg32(EPTR,REC,56,wsb=0), ldg32(EPTR+1,REC,60,wsb=0)]
                  entry+=[ldg32(M[i],REC,4*i,wsb=0) for i in range(12)]+[waitsb(0x1)]
                  _marks['record']=len(entry)
                  entry+=[iadd3_rr(TMP,EBASE,TID), NOP, NOP, imad_wide(EADR,TMP,24,EPTR), NOP, NOP]     # &edge[edge_base + tid]
                  entry+=[ldg32(LLO[0],EADR,0,wsb=0),ldg32(LLO[1],EADR,4,wsb=0),ldg32(LLO[2],EADR,8,wsb=0),
                          ldg32(LLD[0],EADR,12,wsb=0),ldg32(LLD[1],EADR,16,wsb=0),ldg32(LLD[2],EADR,20,wsb=0),waitsb(0x1)]
                  _marks['edge']=len(entry)
                  entry+=_fk_and_setup(); _marks['fk']=len(entry)
              entry+=_block(); _marks['block']=len(entry)
              entry+=_tally(); _marks['tally']=len(entry)
              entry+=[iadd3_imm(ITEM,ITEM,PGRID), NOP, NOP]
              ibra_top=len(entry); entry+=[None]                                                    # BRA top (patched below)
              iexit=len(entry); entry+=[EXIT]
              entry[ibra_exit]=pred(bra((iexit-(ibra_exit+1))*16),0x8)
              entry[ibra_top]=bra((top-(ibra_top+1))*16)
              T_OUT=OUT; os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PERSIST","56")
              print(f"PERSIST: grid {PGRID} blocks, {NCH} chunks/pair, loop top @{top}, body {ibra_top-top} instructions, exit @{iexit}; marks {_marks}")
    else:
      T_INC,T_CFG,T_OUT,T_ADR,T_GID=84,70,100,90,80
      entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388)]
      if not _fkcull: entry+=[ldc64_b3(96,0x138)]                                                 # R96:97 rays_base (per-ray templates)
      entry+=[ldcu64_ur6()]+[NOP]*2                                                              # R40:41 AS, R100:101 out, UR6 desc
      if _fk_reload: entry+=[ldc64_b3(86,0x100)]   # R86:R87 = scratch base (runner writes it to cp+0x100)
      entry+=[s2r_tid(80), s2r_ctaid(72), mov(76,0), mov(77,0)]                                  # tid(wsb0)->R80, ctaid(wsb3)->R72, zero pair for imad_wide Rc
      if _fkcull: entry+=[s2r_ctaid_y(73)]                                                       # pair index (wsb4) -> R73
      entry+=[(iadd64_imm(24,40,_noff)[0], (iadd64_imm(24,40,_noff)[1] & ~(0xf<<41)) | (6<<41)), (lop3_or(25,25,_ntag) if _ntag else NOP), mov(26,0),mov(27,0)]  # node
      _cw=lambda n,d:int(os.environ.get(n,str(d)),0)   # control-word regs (env-overridable for the mode/flag sweep)
      entry+=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428))]  # ctrl
      entry+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                                           # transform
      entry+=[mov(19,int(os.environ.get('TMIN','0x0'),0))]                                       # R19 = tmin (0 = full ray, matches raycast_buf FK path)
      entry+=[mov(21,int(os.environ.get('TMAX','0x42c80000'),0))]                                # R21 = tmax (large const; mode_0xe ignores far-clip -> FP expected)
      entry+=[waitsb(0x19 if _fkcull else 0x9)]                                                 # wait S2R scoreboards 0(tid),3(ctaid)[,4(ctaid.y)]
      entry+=[imad_wide(78,72,RW,76)]                                                            # R78:R79 = ctaid(R72)*RW  (ctaid was read into R72)
      entry+=[iadd3_rr(80,78,80)]                                                                # R80 = gid = ctaid*RW + tid  (kept in R80, like raycast_buf)
      entry+=[NOP, NOP]                                                                          # cover IADD3 R80 write latency before IMAD.WIDE reads it (else stale gid=tid -> all read rec0)
      _mtable=os.environ.get('M_TABLE')                                                          # read M' from a device-FK table (32B record) vs per-ray M-record (76B)
      _recsz=32 if _mtable else 76
      if _fkcull:
          _mtable=True                                                                           # downstream (tmax from |M_rot*lld|) is the M_TABLE path
          entry+=[ldc64_b3(86,0x108), waitsb(0x1)]                                               # R86:R87 = compacted record table
          entry+=[imad_wide(84,73,64,86), NOP, NOP]                                              # R84:R85 = &rec[ctaid.y]  (record i = i-th survivor)
          entry+=[ldg32(74,84,52,wsb=0), ldg32(70,84,48,wsb=0),                                  # mask -> R74, cfg -> R70
                  ldg32(96,84,56,wsb=0), ldg32(97,84,60,wsb=0)]                                  # edges_ptr lo/hi -> R96:R97
          entry+=[ldg32(48+i,84,4*i,wsb=0) for i in range(12)]                                   # M'0..M'11 -> R48..R59   (one round trip)
          entry+=[waitsb(0x1)]
          entry+=[isetp_ne(74,0), NOP, NOP, NOP, NOP]                                            # P0 = mask!=0 (always 1 for a compacted slot; safety)
          entry+=[pred(EXIT,0x8)]                                                                # @!P0 EXIT (whole block, uniform)
          entry+=[imad_wide(82,80,24,96), NOP, NOP]                                              # R82:R83 = edges_ptr + edge*24
          entry+=[ldg32(64,82, 0,wsb=0), ldg32(65,82, 4,wsb=0), ldg32(66,82, 8,wsb=0),           # llo x,y,z
                  ldg32(67,82,12,wsb=0), ldg32(68,82,16,wsb=0), ldg32(69,82,20,wsb=0)]           # lld x,y,z
          entry+=[waitsb(0x1)]
      else:
          entry+=[imad_wide(82,80,_recsz,96)]                                                    # R82:R83 = rays_base + gid*recsz (record addr)
          entry+=[ldg32(64,82, 0,wsb=0), ldg32(65,82, 4,wsb=0), ldg32(66,82, 8,wsb=0),           # llo x,y,z
                  ldg32(67,82,12,wsb=0), ldg32(68,82,16,wsb=0), ldg32(69,82,20,wsb=0)]           # lld x,y,z
      if _fkcull:
          pass                                                                                   # record already loaded above
      elif _mtable:
          # 32B record: llo(+0),lld(+12),link(+24 u32),cfg(+28 u32). M' from the device-FK table at
          # coreParams[0x108]; &M'[cfg,link] = base + cfg*384 + link*48 (48B = 12 f32 per transform).
          entry+=[ldg32(71,82,24,wsb=0), ldg32(70,82,28,wsb=0), ldc64_b3(86,0x108)]              # link->R71, cfg->R70, R86:R87=table base
          entry+=[waitsb(0x1)]
          entry+=[imad_wide(84,70,384,86), NOP, NOP]                                             # R84:R85 = base + cfg*384
          entry+=[imad_wide(84,71,48,84), NOP, NOP]                                              # R84:R85 += link*48 = &M'[cfg,link]
          entry+=[ldg32(48+i,84,4*i,wsb=0) for i in range(12)]                                   # M'0..M'11 -> R48..R59
          entry+=[waitsb(0x1)]
      else:
          entry+=[ldg32(48+i,82,24+4*i,wsb=0) for i in range(12)]                                # M0..M11 -> R48..R59
          entry+=[ldg32(70,82,72,wsb=0)]                                                         # configIdx -> R70
          entry+=[waitsb(0x1)]                                                                   # all loads retired
      # inline FK. ffma(rd,ra,rb,rc): rd = ra*rb + rc.
      # Each of the 6 outputs is a 3-deep Horner chain on its OWN accumulator; consecutive FFMAs in a chain are
      # read-after-write dependent, so the dependent one needs the FMA-pipe latency covered. We INTERLEAVE the 6
      # independent chains round-robin (stage0 x6, stage1 x6, stage2 x6) so 5 independent FFMAs sit between each
      # dependent pair -> the FMA latency is fully hidden with the native stall=1 (no long stalls, better TP).
      #   ox=R10 (M0..M3), oy=R11 (M4..M7), oz=R18 (M8..M11); dx=R12, dy=R13, dz=R20 (rotation only, +RZ seed).
      entry+=[ffma(10,50,66,51),  ffma(11,54,66,55),  ffma(18,58,66,59),                          # stage0: origin = M[2,6,10]*lloz + M[3,7,11]
              ffma(12,50,69,255), ffma(13,54,69,255), ffma(20,58,69,255)]                         # stage0: dir    = M[2,6,10]*lldz + RZ
      entry+=[ffma(10,49,65,10),  ffma(11,53,65,11),  ffma(18,57,65,18),                          # stage1: += M[1,5,9]*lloy
              ffma(12,49,68,12),  ffma(13,53,68,13),  ffma(20,57,68,20)]                          # stage1: += M[1,5,9]*lldy
      entry+=[ffma(10,48,64,10),  ffma(11,52,64,11),  ffma(18,56,64,18),                          # stage2: += M[0,4,8]*llox
              ffma(12,48,67,12),  ffma(13,52,67,13),  ffma(20,56,67,20)]                          # stage2: += M[0,4,8]*lldx
      # NORMALIZE the direction: the un-normalized edge vector has magnitude down to ~1e-5 (normalized units),
      # which drives the TTU traversal parameterization into a non-terminating / iteration-budget-exhausting
      # regime on some rays (empirically: raw-dir hangs the 737k launch; unit-dir is what raycast_buf uses and
      # is proven to complete). We compute inv=rsqrt(dx^2+dy^2+dz^2) and scale dx,dy,dz by it. Verdict-invariant
      # (direction magnitude doesn't change which triangle is closest). 4 FFMA + 1 RSQ + 3 FMUL.
      # NOTE: MUFU.RSQ is variable-latency and writes SCOREBOARD 0. The TTU block's TTUSTs have rd_sb=0 (they
      # wait on scoreboard 0). So the RSQ's scoreboard-0 MUST be drained (waitsb 0x1) before the TTU block, else
      # the TTUST waits on scoreboard 0 forever -> HARD HANG. We drain it right after the FMULs consume R71.
      if not os.environ.get("NO_NORM"):
        entry+=[ffma(71,12,12,255)]                                                                # R71 = dx*dx
        entry+=[NOP,NOP]
        entry+=[ffma(71,13,13,71)]
        entry+=[NOP,NOP]
        entry+=[ffma(71,20,20,71)]
        entry+=[NOP,NOP]
        if _fk_reload or _mtable:
          entry+=[movr(73,71)]                                                                     # R73 = mag2 (save before rsqrt overwrites R71)
        entry+=[mufu_rsq(71,71)]
        entry+=[waitsb(0x1)]
        entry+=[fmul(12,12,71), fmul(13,13,71), fmul(20,20,71)]
        if _fk_reload or _mtable:
          # PER-RAY tmax (segment length) = |M_rot*lld| = sqrt(mag2) = mag2 * rsqrt(mag2) = R73 * R71 -> R21.
          # The raw TTU respects R21 as the ray far-clip -> hits beyond the edge length are misses (no FP), so the
          # M_TABLE single kernel needs NO explicit SEG_CLIP. (Else: no far-clip -> config-0 extreme-pose FP.)
          entry+=[fmul(21,73,71)]                                                                   # R21 = mag2 * inv = sqrt(mag2) = tmax
          entry+=[NOP,NOP]
      if _fk_reload:
          # APPROACH (b) IN-WARP: store the FK-computed world-ray to a per-thread 32B scratch slot, then RELOAD it
          # via the EXACT raycast_buf LDG-7 + waitsb(0x1) prologue right before the block. This makes the mode_0xe
          # block's immediate-predecessor instruction layout BYTE-IDENTICAL to raycast_buf (which never hangs on
          # these rays) -- isolating the perturbing FK math from the block by a global-memory round-trip barrier.
          # scratch record = [ox,oy,oz, dx,dy,dz, tmax, cfg] 32B (8 u32). gid=R80, scratch base=R86:R87.
          entry+=[imad_wide(84,80,32,86)]                                                            # R84:R85 = scratch + gid*32
          entry+=[NOP,NOP]
          entry+=[stg32(84,10,0,waitall=True), stg32(84,11,4), stg32(84,18,8),                       # store world origin
                  stg32(84,12,12), stg32(84,13,16), stg32(84,20,20),                                 # store world dir
                  stg32(84,21,24), stg32(84,70,28)]                                                  # tmax, cfg
          entry+=[waitsb(0x3f), NOP, NOP]                                                            # drain the stores (round-trip barrier)
          # RELOAD exactly like raycast_buf: LDG 7 floats into the TTU ray regs (R10 ox,R11 oy,R18 oz,R12 dx,
          # R13 dy,R20 dz,R21 tmax), all wsb=0, then waitsb(0x1). configIdx (R70) already persists.
          if not os.environ.get('FK_RELOAD_NOLD'):
              entry+=[ldg32(10,84,0,wsb=0,stall=1), ldg32(11,84,4,wsb=0,stall=1),
                      ldg32(18,84,8,wsb=0,stall=1), ldg32(12,84,12,wsb=0,stall=1),
                      ldg32(13,84,16,wsb=0,stall=1), ldg32(20,84,20,wsb=0,stall=1),
                      ldg32(21,84,24,wsb=0,stall=1)]
              entry+=[waitsb(0x1)]
    entry+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                                           # transform (re-zero; keep TTU-input order)
    # KNOWN LIMITATION: the raw-CUDA TTU traversal macro is sensitive to this long FK prologue in a
    # data-dependent way -- on ~0.2% of the 737k rays the traversal fails to terminate (HARD HANG), even
    # though the TTU input regs (R10..R34) are byte-identical to raycast_buf's (which never hangs on those
    # same rays). Not a scoreboard leak (a full waitsb(0x3f) drain here does NOT fix it) and not the FK math
    # (identity-M passthrough of raycast_buf's exact unit rays still hangs). phase6 therefore runs the fused
    # kernel in <=100k-ray CHUNKS (proven stable) and sums the per-chunk KERNEL_MS for the end-to-end time.
    # NOTTU=1: skip the TTU block (compute-only baseline for a fair timing decomposition).
    _nottu=os.environ.get('NOTTU') or os.environ.get('PERSIST')=='1' or os.environ.get('PERSIST_BUF')=='1' or os.environ.get('PERSIST_POSE')=='1'   # PERSIST: the loop carries its own block; nothing after it runs
    if _nottu:
        block=[]
    else:
        raw=open("mode_0xe_block.bin","rb").read()
        block=[]
        for i in range(0,len(raw),16):
            lo,hi=struct.unpack_from("<QQ",raw,i)
            if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)
            block.append((lo,hi))
        _rm=os.environ.get('SLOT_REMAP')   # "0xOLD:0xNEW[,0xOLD:0xNEW...]": repurpose TTULD read slots (same dst regs)
        if _rm:
            for _pair in _rm.split(','):
                _old,_new=[int(x,0) for x in _pair.split(':')]
                for _k,(lo,hi) in enumerate(block):
                    if (lo&0xfff)==0x3d2 and ((lo>>40)&0xffff)==_old:
                        block[_k]=((lo & ~(0xffff<<40))|((_new&0xffff)<<40), hi)
        if os.environ.get('DUAL_OPEN'):
            # DUAL TTUOPEN test: prepend OptiX's mode-0x6 TLAS-lookup traversal (slot 0x0 ctrl + slot 0x280 node
            # ptr -> read 0x340/0x350/0x360) BEFORE our BLAS mode-0xe. Re-target its regs so it can't clobber the
            # mode-0xe inputs (R10-R35): slot0x0 Rb R10->R46, slot0x280 Rc R2->R44 (=TLAS root), TTULD dsts ->R48/50/52.
            dual=[iadd3_imm(44,40,0x700), movr(45,41), mov(46,int(os.environ.get('C14','0xff030207'),0))]
            raw6=open("mode_0x6_block.bin","rb").read()
            for i in range(0,len(raw6),16):
                lo,hi=struct.unpack_from("<QQ",raw6,i); o=lo&0xfff; slot=(lo>>40)&0xffff
                if o==0x3d1 and slot==0x000:  lo=(lo & ~(0xff<<32))|(46<<32)
                if o==0x3d1 and slot==0x280:  hi=(hi & ~0xff)|44
                if o==0x3d2:
                    _nd={0x340:48,0x350:50,0x360:52}.get(slot)
                    if _nd is not None: lo=(lo & ~(0xff<<16))|(_nd<<16)
                dual.append((lo,hi))
            block = dual + block
            print("DUAL_OPEN: prepended mode-0x6 TLAS-lookup (TTUOPEN+8) before mode-0xe BLAS traversal")
        if os.environ.get('MK11'):
            # Make our mode-0xe structurally mode-0x11: add the object-space-ray TTUSTs (0xc0=world origin,
            # 0xd0=world dir, identity xform) + bump the MFUSE fused count. Tests if a SINGLE mode-0x11 macro
            # is more robust than mode-0xe, or if it drops the same (=> robustness is the software loop, not the macro).
            t40=next(b for b in block if (b[0]&0xfff)==0x3d1 and ((b[0]>>40)&0xffff)==0x040)
            t50=next(b for b in block if (b[0]&0xfff)==0x3d1 and ((b[0]>>40)&0xffff)==0x050)
            ttc0=((t40[0] & ~(0xffff<<40))|(0xc0<<40), t40[1])   # obj-space origin = world origin
            ttd0=((t50[0] & ~(0xffff<<40))|(0xd0<<40), t50[1])   # obj-space dir = world dir
            gi=next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x3d3)   # before TTUGO
            block = block[:gi] + [ttc0, ttd0] + block[gi:]
            mfi=next(k for k,(lo,hi) in enumerate(block) if (lo&0xfff)==0x9d4)
            mlo,mhi=block[mfi]; cnt=((mlo>>40)&0x1f)+2; block[mfi]=((mlo & ~(0x1f<<40))|(cnt<<40), mhi)
            print(f"MK11: added TTUST 0xc0/0xd0 (object-space ray) + MFUSE count -> {cnt} (structurally mode-0x11)")
        if os.environ.get('FK_CONT'):
            # CONTINUATION LOOP (the driver's drop-free mechanism, on OUR working box-op): loop the box-op,
            # feeding the short-stack continuation slot0x3c0(->R10:R11)/0x3d0(->R14:R15) back into 0x180/0x190
            # (Rc=R28:R29/R32:R33) and re-issuing. Box-op clobbers R10/R14/R18/R19/R24 so reload ray+node each
            # iteration from saved copies (R84-R99). Accumulate ANY-hit -> R93 (best hit word), R92 (best t).
            # box-op CLOBBERS (TTULD dests): R10:R11(0x3c0), R14:R15(0x3d0), R18:R19(0x300), R22:R23(0x380),
            # R24:R25(0x320). R14/R15/R22/R23 are the CONTROL words (C14/C15/C22/C23) and R10/R11/R18/R19 the
            # ray -> ALL must be saved+reloaded each iteration (R12/R13/R16/R17/R20/R21 survive). Continuation
            # slot0x3c0(R10:R11)/0x3d0(R14:R15) fed to 0x180/0x190(R28:R29/R32:R33).
            # NOTE ON STALLS: the mode_0xe macro writes results via scoreboards 1-5, so waitsb(0x3f) lands
            # R18/R19/R10/R14. But hand-spliced MOV chains have a REGISTER RAW HAZARD -- the default MOV control
            # word has too little stall, so a dependent read (movr(x,Rn) right after movr(Rn,y)) reads the OLD
            # value. Every write->dependent-read pair below is spaced with NOPs (proven: 4 NOPs fixes it).
            NC=int(os.environ.get('FK_CONT','8')); boxop=list(block); L=[]; N4=[NOP]*4
            L+=[movr(84,10),movr(85,11),movr(86,18),movr(87,19)]                                                  # save ray ox,oy,oz,tmin
            L+=[movr(56,14),movr(57,15),movr(60,22),movr(61,23)]                                                  # save ctrl C14,C15,C22,C23
            L+=[movr(98,24),movr(99,25)]                                                                          # save node
            L+=[mov(93,0xffffffff),mov(92,0x7f800000)]                                                            # best=miss / +inf
            for it in range(NC):
                L+=boxop                                                                                          # -> R18=0x300,R19=t,R10=0x3c0,R14=0x3d0
                L+=[waitsb(0x3f),NOP,NOP]                                                                         # land TTU results (macro writes sb 1-5)
                if os.environ.get('FK_DUMPCONT'):
                    # DIAGNOSTIC: dump result slots. FK_DUMPCONT=380 -> 0x380(R22)/0x320(R24); else 0x3c0/0x3d0.
                    if os.environ.get('FK_DUMPCONT')=='380':
                        L+=[movr(93,22),movr(92,24)]+N4+[movr(18,93),movr(19,92)]; break
                    L+=[movr(93,10),movr(92,14)]+N4+[movr(18,93),movr(19,92)]; break
                L+=[isetp_ne(18,0xffffffff)]+N4                                                                   # P0=hit (R18 settled); stall before P0 read
                L+=[pred(movr(93,18),0x0),pred(movr(92,19),0x0)]                                                 # @P0 keep the hit (any-hit): R93=hit,R92=t
                # SHORT-STACK CONTINUATION FEED IS A DEAD-END on mode_0xe: PROVEN (FK_DUMPCONT) that 0x3c0/0x3d0/
                # 0x380/0x320 are ALL ZERO for every ray -- the default full-descent macro emits NO resume token,
                # only the final hit word (0x300). Feeding 0x180/0x190 back corrupts state (spurious hits @NC=2,
                # illegal-access @NC>=4). Drop-free in-kernel needs the C23-bit9 NodeRef descent (see memory), not
                # this. Gated behind FK_FEED so the default FK_CONT (accumulate-only) is safe.
                if it<NC-1:
                    if os.environ.get('FK_FEED'):
                        L+=[movr(94,10),movr(95,11),movr(96,14),movr(97,15)]+N4                                   # save continuation 0x3c0/0x3d0; stall (DEAD-END: they're 0)
                        L+=[movr(28,94),movr(29,95),movr(32,96),movr(33,97)]+N4                                   # -> 0x180/0x190 Rc; stall before box-op reads R28
                    # RELOAD the box-op inputs (always, for NC>1): the box-op's TTULDs clobber R10/R14/R18/R22/R24
                    # (= ray origin, ctrl C14, ray oz, ctrl C22, node), so a clean re-run must restore them.
                    L+=[movr(10,84),movr(11,85),movr(18,86),movr(19,87)]                                          # reload ray
                    L+=[movr(14,56),movr(15,57),movr(22,60),movr(23,61)]                                          # reload ctrl
                    L+=[movr(24,98),movr(25,99)]+N4                                                               # reload node; stall before box-op reads R24
            if not os.environ.get('FK_CONT_RAWR'):
                L+=N4+[movr(18,93),movr(19,92)]                                                                  # stall (R93/R92 RAW) then result -> R18/R19 for tail
            block=L
            print(f"FK_CONT: continuation loop x{NC} (any-hit accumulate). NC=1 = baseline; the RAW-hazard 'stale "
                  f"R18' bug is FIXED (NOP-spaced dependent MOVs).")
            if NC>1:
                print("  WARNING NC>1: PROVEN dead-end -- mode_0xe emits NO continuation token (0x3c0/0x3d0/0x380/"
                      "0x320 all zero) AND the macro is not naively loop-re-entrant (2nd TTUOPEN+TTUGO corrupts -> "
                      "spurious hits @NC=2, illegal-access @NC>=4). Drop-free in-kernel needs the C23-bit9 NodeRef "
                      "descent + a SW stack we maintain, not this loop.")
elif _mode == 'mode_0xe_iter':
    # ITERATED DESCENT: setup once, then N x {node TTUST, TTUGO, TTULD slot0x300->R18:R19, capture, feed-back}.
    # Captures the slot-0x300 trajectory to out[it*8]: does it reach 0x80000000 (hit) / 0xffffffff (terminate)?
    N=int(os.environ.get('ITER','4')); retag=os.environ.get('RETAG','1')!='0'
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0); _noff=int(os.environ.get('NODEOFF','0x700'),0)
    f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=0x3a83126f; f_tmax=0x42c80000
    raw=open("mode_0xe_block.bin","rb").read()
    I=[struct.unpack_from("<QQ",raw,i) for i in range(0,len(raw),16)]
    def pt(lo):
        return (lo & ~(0xf<<12))|(0x7<<12) if (lo&0xfff) in (0x3d1,0x3d3) else lo
    verb=[(pt(lo),hi) for lo,hi in I]                                       # VERBATIM block (preds forced PT)
    ST  ={(lo>>40)&0xffff:(pt(lo),hi) for lo,hi in I if (lo&0xfff)==0x3d1}
    GO  =[(pt(lo),hi) for lo,hi in I if (lo&0xfff)==0x3d3][0]
    LD300=[(lo,hi) for lo,hi in I if (lo&0xfff)==0x3d2 and ((lo>>40)&0xffff)==0x300][0]
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388)]+[NOP]*4
    entry+=[(iadd64_imm(24,40,_noff)[0], (iadd64_imm(24,40,_noff)[1] & ~(0xf<<41)) | (6<<41)), lop3_or(25,25,_ntag) if _ntag else NOP, mov(26,0),mov(27,0)]
    entry+=[mov(14,0xff030207),mov(15,0x50455428),mov(16,0x00ff0000),mov(17,0),mov(22,0xff030407),mov(23,0x50400428)]
    # env-overridable ray (AABB zero-length query): origin=(R10,R11,OZ) tmin/tmax dir=(DX,DY,DZ)
    _oz =int(os.environ.get('OZ',  str(f_m1)),0); _tmin=int(os.environ.get('TMIN',str(f_tmin)),0)
    _tmax=int(os.environ.get('TMAX',str(f_tmax)),0); _dz=int(os.environ.get('DZ',str(f_p1)),0)
    _dx =int(os.environ.get('DX','0'),0); _dy=int(os.environ.get('DY','0'),0)
    _r10=int(os.environ.get('R10','0'),0); _r11=int(os.environ.get('R11','0'),0)
    entry+=[mov(18,_oz),mov(19,_tmin),mov(10,_r10),mov(11,_r11),mov(20,_dz),mov(21,_tmax),mov(12,_dx),mov(13,_dy)]
    entry+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]
    reopen=os.environ.get('REOPEN')
    block=list(verb)                                                       # iteration 0 = verbatim (known-good)
    block.append(stg(100,18,0,waitall=True))                              # capture slot0x300
    for it in range(1,N):
        block += [movr(24,18), (lop3_or(25,19,_ntag) if retag else movr(25,19)), mov(26,0),mov(27,0)]  # feed-back next node
        if reopen:
            block += list(verb)                                          # full re-open: TTUOPEN..TTULDs again with new node
        else:
            if not os.environ.get('NORETTUST'):
                if 0x100 in ST: block.append(ST[0x100])
                if 0x200 in ST: block.append(ST[0x200])
            if not os.environ.get('NOREGO'):
                block.append(GO)                                          # re-TTUGO (the re-arm)
            block.append(LD300)
        block.append(stg(100,18,it*8,waitall=True))                      # capture slot0x300
elif _mode == 'march_rt':
    # RT-METHOD interior march (the paper's RT mode): re-cast the SAME ray N times, each with tmin advanced
    # past the previous hit's t, so successive TTU traversals return successive cell-boundary crossings =
    # the ordered interior march path. Per step stores u[2*step]=prim (0x80000xxx hit / 0xffffffff left
    # domain) and u[2*step+1]=t. R90=running tmin, R91=eps (persist across traversals; above the block scratch).
    N=int(os.environ.get('ITER','6'))
    f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=0x3a83126f; f_tmax=0x42c80000
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0); _noff=int(os.environ.get('NODEOFF','0x700'),0)
    _oz =int(os.environ.get('OZ',  str(f_m1)),0); _tmin0=int(os.environ.get('TMIN',str(f_tmin)),0)
    _tmax=int(os.environ.get('TMAX',str(f_tmax)),0); _dz=int(os.environ.get('DZ',str(f_p1)),0)
    _dx =int(os.environ.get('DX','0'),0); _dy=int(os.environ.get('DY','0'),0)
    _eps=int(os.environ.get('EPS','0x3ba3d70a'),0)                        # 0.005f, < cell z-spacing (skip current hit only)
    raw=open("mode_0xe_block.bin","rb").read()
    verb=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)             # force TTUST predicate -> PT
        verb.append((lo,hi))
    # MARCH_PHYS: integrate spectral radiance ALONG the marched cell sequence -- a real physics CONSUMER of the
    # RT-method march. Per marched cell: ds = marched Delta-t (from the TTU), then per band tr=exp(-k*ds),
    # L += trans*(1-tr)*B, trans *= tr; + wall term at the end. NB-parallel banks (ILP hides op latency, same
    # value-correct scheme as WS_PHYS). AS base moved to R36:R37 so the physics banks R48+ survive. Verifiable
    # vs a CPU oracle (ds=cell z-spacing since Delta-t == DZ for the column geometry).
    _mphys=os.environ.get('MARCH_PHYS')
    import struct as _st
    def fb(x): return _st.unpack("<I",_st.pack("<f",float(x)))[0]
    ASB=36 if _mphys else 40                                               # AS base reg pair
    entry=[ldcR1(),fralloc(),ldc64(100,0x388)]+[NOP]*4
    entry+=[mov(90,_tmin0), mov(91,_eps)]                                 # R90=running tmin, R91=eps
    if _mphys:
        NB=int(os.environ.get('MARCH_NB','4')); LOG2E=1.4426950408889634
        _dzf=_st.unpack("<f",_st.pack("<I",_dz))[0]; DZ=abs(_st.unpack("<f",_st.pack("<I",_eps))[0])  # placeholder
        DZ=float(os.environ.get('MARCH_DS','0.018'))                       # cell path length (== marched Delta-t)
        def kbase(b): return 8.0+3.0*float((b*2654435761)>>28 & 7)
        def planck(lam,T): return 1.191042e8/(lam**5*(2.718281828459045**(1.4387752e4/(lam*T))-1.0))
        def Tprof(i):
            x=i/(N-1) if N>1 else 0.0; return 600.0+800.0*(2.718281828459045**(-16.0*(x-0.5)**2))
        lam=[2.0+0.5*b for b in range(NB)]; KK=[-kbase(b)*LOG2E for b in range(NB)]
        Bw=[planck(lam[b],300.0) for b in range(NB)]
        def Lr(b):return 48+b*8
        def TRr(b):return 49+b*8
        def ARG(b):return 50+b*8
        def BR(b):return 51+b*8
        def EM(b):return 52+b*8
        def Wr(b):return 53+b*8
        def KKr(b):return 54+b*8
        entry+=[mov(40,fb(-1.0)), mov(41,fb(1.0)), mov(43,fb(-_st.unpack('<f',_st.pack('<I',_tmin0))[0]))]
        for b in range(NB):
            entry+=[mov(Lr(b),0), mov(TRr(b),fb(1.0)), mov(KKr(b),fb(KK[b]))]
    # LEAN mode hoists the setup that survives the traversal (dests are only R0 + pairs R10:11/14:15/18:19/
    # 22:23/24:25) so each re-cast issues ~6 SM movs instead of ~22 = far less issue-pipe contention with the
    # consumer physics -> real RT||SM overlap. MARCH_LEAN_PAD adds NOPs after the tmin FADD to cover its latency.
    _lean=os.environ.get('MARCH_LEAN'); _pad=int(os.environ.get('MARCH_LEAN_PAD','0'))
    _h=set((os.environ.get('MARCH_LEAN_HOIST','ctrl,dir,node,xform')).split(',')) if _lean else set()
    block=[]
    if 'ctrl' in _h:  block+=[mov(16,0x00ff0000),mov(17,0)]                                         # hoist ctrl survivors
    if 'dir'  in _h:  block+=[mov(20,_dz),mov(21,_tmax),mov(12,_dx),mov(13,_dy)]                    # hoist dir/tmax survivors
    if 'node' in _h:  block+=[mov(26,0),mov(27,0)]                                                  # hoist node-hi survivors
    if 'xform'in _h:  block+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                              # hoist transform survivors
    for it in range(N):
        block+=[ldc64_wait(ASB,0x380)]                                                            # AS base -> R36:R37 (or R40:R41)
        block+=[(iadd64_imm(24,ASB,_noff)[0], (iadd64_imm(24,ASB,_noff)[1] & ~(0xf<<41)) | (6<<41)), (lop3_or(25,25,_ntag) if _ntag else NOP)]   # node lo:hi (clobbered), 64-bit add (rule 11)
        if 'node' not in _h: block+=[mov(26,0),mov(27,0)]
        block+=[mov(14,0xff030207),mov(15,0x50455428),mov(22,0xff030407),mov(23,0x50400428)]       # ctrl0/ctrl2 pairs (clobbered)
        if 'ctrl' not in _h: block+=[mov(16,0x00ff0000),mov(17,0)]
        block+=[mov(18,_oz),movr(19,90),mov(10,_r10),mov(11,_r11)]                                 # origin+tmin pairs (clobbered)
        if 'dir'  not in _h: block+=[mov(20,_dz),mov(21,_tmax),mov(12,_dx),mov(13,_dy)]
        if 'xform'not in _h: block+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]
        block+=list(verb)                                                                          # full re-cast traversal
        block+=[stg(100,18,0x80+it*8,waitall=True)]                                               # debug: prim/t -> u[32+2*it]
        if _lean: block+=[stg(100,90,0xc0+it*8)]                                                  # debug: tmin R90:R91 -> u[48+2*it]
        if _mphys:
            # ds = marched Delta-t: cell 0 uses the fixed cell width; later cells use t - t_prev (TTU-provided).
            if it==0: block+=[mov(42,fb(DZ))]
            else:     block+=[fadd(42,19,43)]                                                     # ds = t + (-t_prev)
            block+=[mov(BR(b),fb(planck(lam[b],Tprof(it)))) for b in range(NB)]                    # B[b] (fills fadd latency)
            block+=[ffma(ARG(b),42,KKr(b),0xff) for b in range(NB)]                                # arg = ds*(-k*log2e)
            block+=[mufu_ex2(ARG(b),ARG(b)) for b in range(NB)]                                    # tr = exp(-k*ds)
            block+=[ffma(EM(b),ARG(b),40,41) for b in range(NB)]                                   # emit = 1 - tr
            block+=[ffma(Wr(b),EM(b),BR(b),0xff) for b in range(NB)]                               # w = emit*B
            block+=[ffma(Lr(b),TRr(b),Wr(b),Lr(b)) for b in range(NB)]                             # L += trans*w
            block+=[ffma(TRr(b),TRr(b),ARG(b),0xff) for b in range(NB)]                            # trans *= tr
            block+=[ffma(43,19,40,0xff)]                                                           # -t_prev = -t
        block+=[fadd(90,19,91)]                                                                    # tmin_next = t(R19) + eps
        if _lean: block+=[NOP]*_pad                                                                # cover FADD latency before next movr(19,90)
    if _mphys:
        block+=[mov(BR(b),fb(Bw[b])) for b in range(NB)]                                          # wall emission
        block+=[ffma(Lr(b),TRr(b),BR(b),Lr(b)) for b in range(NB)]                                 # L += trans*Bw
        block+=[stg(100,Lr(b),b*8,waitall=(b==0)) for b in range(NB)]                              # L[b] -> u[2*b]
        print("MARCH_PHYS: RT-method march (%d cells) + per-cell radiance integration NB=%d -> u[0..%d]=L[band]"%(N,NB,2*(NB-1)))
elif _mode == 'allhits':
    # SINGLE-LAUNCH ON-DEVICE ALL-HITS COUNT (ICRA T1 primitive: enumerate every hit along a ray with NO anyhit
    # SM round-trip). Per pixel: read the ray [ox,oy,oz,dx,dy,dz,tmax(=segment budget)]; UNROLL MAXHITS full
    # closest-hit traversals from the ROOT, each advancing the origin PAST the last hit (origin += dir*(t+eps)) and
    # decrementing the remaining budget; count hits with t<=remaining; store the count. One launch, no host re-cast.
    # Persistent (survive the mode_0xe block = writes R10/R14/R18/R22/R24/R28-34): R84 count, R85/86/87 origin,
    # R88/89/90 dir, R91 remaining, R92=-1.0, R80 gid, R82:R83 rec addr.
    MAXHITS=int(os.environ.get('MAXHITS','24')); RW=int(os.environ.get('RW','256'))
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0); _noff=int(os.environ.get('NODEOFF','0x700'),0)
    _cw=lambda n,d:int(os.environ.get(n,str(d)),0)   # env-overridable control words (C15 bit12 = BLAS-direct march start)
    # PERINSTANCE (T1 IAS): instead of a per-ray count, ON EACH HIT atomically increment hitBuffer[instance] where
    # instance = prim >> INST_SHIFT (tris laid out INST_SHIFT-power-of-2 tris per instance). = the per-instance
    # hit-count OptiX builds via per-hit anyhit atomicAdd -- here fully on-device (REDG desc[UR6]), no SM round-trip.
    _pi=os.environ.get('PERINSTANCE'); _ishift=int(os.environ.get('INST_SHIFT','4'))
    # instance = prim >> INST_SHIFT (power-of-2 tris/instance) OR (prim * INST_RECIP) >> 32 (fixed-point div by an
    # arbitrary tris/instance: INST_RECIP = ceil(2^32 / tris_per_instance)) -- same IMAD.WIDE, different immediate.
    _iimm=int(os.environ['INST_RECIP']) if os.environ.get('INST_RECIP') else (1<<(32-_ishift))
    import struct as _st
    _eps=_st.unpack('<I',_st.pack('<f',float(os.environ.get('ALLHITS_EPS','3e-5'))))[0]
    raw=open("mode_0xe_block.bin","rb").read(); verb=[]
    for i in range(0,len(raw),16):
        lo,hi=_st.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)
        verb.append((lo,hi))
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80),s2r_ctaid(81),mov(76,0),mov(77,0),waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76),iadd3_rr(80,78,80),NOP,NOP]
    entry+=[imad_wide(82,80,28,96)]                                   # rec addr = raysbase + gid*28
    entry+=[ldg32(85,82,0,wsb=0),ldg32(86,82,4,wsb=0),ldg32(87,82,8,wsb=0),
            ldg32(88,82,12,wsb=0),ldg32(89,82,16,wsb=0),ldg32(90,82,20,wsb=0),
            ldg32(91,82,24,wsb=0),waitsb(0x1)]                        # ox oy oz dx dy dz remaining(=tmax)
    entry+=[mov(84,0),mov(92,0xbf800000)]                            # count=0, R92=-1.0
    # STORE_HITS=1 (IAS in-kernel march): instead of a count, store every pass's {hitword, absolute t} to
    # out[gid*8*MAXHITS + k*8]; a miss/out-of-budget/done pass stores 0xffffffff. The on-device attribution
    # kernel (ias_attribute.cu) resolves each slot to an instance and config. R93 = segment length L (kept),
    # R94:R95 = this ray's slot base, R72 = t_abs = L - remaining_before + t.
    _sh=os.environ.get('STORE_HITS')=='1'
    if _sh: entry+=[movr(93,91), imad_wide(94,80,8*MAXHITS,100), NOP, NOP]
    if _pi: entry+=[ldcu64_ur6(),NOP,NOP]                            # UR6 = generic-global descriptor (for REDG)
    # EARLYOUT (opt-in): a ray becomes DONE once it misses -> remaining set to -1.0 (negative). P1 = (remaining<0)
    # = done; the TTU traversal is predicated @!P1 so finished lanes skip the RT-core work (unrolled, no branch).
    _eo=os.environ.get('EARLYOUT')
    block=[]
    for it in range(MAXHITS):
        if _eo: block+=[isetp_gt_u32_p1(91,0x7fffffff),NOP,NOP]     # P1 = (remaining bits > 0x7fffffff) = remaining<0 = DONE
        block+=[(iadd64_imm(24,40,_noff)[0], (iadd64_imm(24,40,_noff)[1] & ~(0xf<<41)) | (6<<41)),(lop3_or(25,25,_ntag) if _ntag else NOP),mov(26,0),mov(27,0)]
        block+=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428))]  # env-overridable (C15 bit12 = BLAS-direct)
        block+=[movr(10,85),movr(11,86),movr(18,87)]                 # origin (advanced) -> TTU inputs
        block+=[movr(12,88),movr(13,89),movr(20,90)]                 # dir
        block+=[mov(19,0),mov(21,0x42c80000)]                        # tmin=0, tmax big (TTU ignores far-clip)
        block+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]
        _blk=[pred(b,0x9) for b in verb] if _eo else list(verb)      # @!P1 (skip DONE lanes' traversal) when EARLYOUT
        block+=_blk+[waitsb(0x3f)]                                  # -> R18 hitword, R19 t
        if _eo: block+=[pred(mov(18,0xffffffff),0x1),NOP]           # @P1 DONE -> force miss (no count)
        block+=[ffma(70,19,92,91),NOP,NOP]                          # R70 = remaining - t
        block+=[lop3_p0_and(70,0x80000000),NOP]                     # P0 = (remaining-t < 0) = out of budget
        block+=[pred(mov(18,0xffffffff),0x0),NOP,NOP]               # @P0 out-of-budget -> force miss
        if os.environ.get('STRICT_HIT'):
            # A genuine hit's raw slot0x300 is NON-ZERO (0x40..|prim on the robot BVH, 0x00..|prim on a single-BLAS
            # BVH); a clean miss is 0xffffffff. A STALE/partial TTU re-arm result comes back as R18=0, which the loose
            # "!=0xffffffff" test below counts as a hit on prim 0 (== instance 0) -> the config-0 FP. Reject R18==0.
            block+=[isetp_ne(18,0),NOP]                            # P0 = (R18 != 0): genuine hit/miss true, stale-0 false
            block+=[pred(mov(18,0xffffffff),0x8),NOP]              # @!P0 (R18==0 stale) -> force miss
        block+=[isetp_ne(18,0xffffffff)]                           # P0 = hitvalid (in budget AND a real hit)
        block+=[fadd_imm(71,19,_eps),NOP,NOP]                       # R71 = t + eps
        if _sh:
            block+=[ffma(72,91,92,93),NOP,NOP,fadd(72,72,19),NOP,NOP]                         # t_abs = L - remaining + t
            block+=[stg32(94,18,it*8,waitall=True),stg32(94,72,it*8+4)]                        # slot k = {hitword, t_abs}
        block+=[pred(iadd3_imm(84,84,1),0x0)]                       # @P0 count++
        if _pi:
            # @P0 (hit): hitBuffer[prim>>INST_SHIFT] += 1 on-device (REDG desc[UR6]) -- the T1 per-instance atomic.
            block+=[lop3_and(72,18,0xffffff),NOP,NOP]              # R72 = prim (R18 hitword @P0); 24-bit mask drops the driver BVH's bit30/bit31 flags (prim<=2^24)
            block+=[imad_wide(62,72,_iimm,76),NOP,NOP]             # R63 = instance (high word: prim>>SHIFT or (prim*RECIP)>>32)
            block+=[imad_wide(66,63,4,100),mov(64,1),NOP,NOP,NOP]  # R66:R67 = hitBuffer_base + instance*4; R64=1
            block+=[redg_add(66,64,guard=0x0),NOP]                # @P0 REDG hitBuffer[instance] += 1
        block+=[pred(ffma(85,88,71,85),0x0),pred(ffma(86,89,71,86),0x0),pred(ffma(87,90,71,87),0x0)]  # @P0 origin += dir*(t+eps)
        block+=[pred(ffma(91,71,92,91),0x0),NOP,NOP]               # @P0 remaining -= (t+eps)
        if _eo: block+=[pred(mov(91,0xbf800000),0x8),NOP,NOP]      # @!P0 (miss) -> remaining=-1.0 (mark DONE, sticky)
    if _pi or _sh:
        block+=[waitsb(0x3f),EXIT]                                 # PERINSTANCE/STORE_HITS: output already written
    else:
        block+=[imad_wide(90,80,8,100),NOP,NOP]
        block+=[stg32(90,84,0,waitall=True),stg32(90,84,4),EXIT]
elif _mode == 'fetch_probe':
    # Triangle fetch probe. Our traversal block plus a TTULD 0x310 (fuse count 14 -> 15, as in the driver's position-fetch
    # ray query); then the driver's 5-instruction fetch macro verbatim (TTUOPEN nodual, ST[0x280] <- R4:5, GO,
    # LD 0x340 -> R2:3/R4:5, 0x350 -> R6:7/R8:9, 0x360 -> R20:21) with R4:5 = (0x310 lo & ~0x7f, 0x310 hi) as the driver
    # builds it. out[gid*64] = {R18 hit word, R19 t, 0x310 lo, 0x310 hi, R2..R9, R20, R21, 0, 0}.
    RW=int(os.environ.get('RW','128'))
    _noff=int(os.environ.get('NODEOFF','0x700'),0); _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _cw=lambda n,d:int(os.environ.get(n,str(d)),0)
    import struct as _st4
    raw=open("mode_0xe_block.bin","rb").read(); verb=[_st4.unpack_from("<QQ",raw,i) for i in range(0,len(raw),16)]
    i320=next(k for k,(lo,hi) in enumerate(verb) if (lo&0xfff)==0x3d2 and ((lo>>40)&0xffff)==0x320)
    i300=next(k for k,(lo,hi) in enumerate(verb) if (lo&0xfff)==0x3d2 and ((lo>>40)&0xffff)==0x300)
    ld310=((0x310<<40)|(36<<16)|0x73d2, verb[i320][1])                    # Rd = R36:37, Rd2 = RZ, scoreboard of the 0x320 load
    if os.environ.get('FP_NO310')!='1':
        verb=verb[:i300]+[ld310]+verb[i300:]
        verb=[((lo&~(0x1f<<40))|(15<<40),hi) if (lo&0xfff)==0x9d4 else (lo,hi) for lo,hi in verb]   # fused count 15
    FETCH=[(0x73d0,0xfec0000000000),(0x500000079d4,0x20fc80000000000),(0x280ff000073d1,0xfe20000000004),(0x73d3,0xfe20000000000),
           (0x34000000273d2,0xea200000e0004),(0x35000000673d2,0xee200000e0008),(0x36000001473d2,0xf2400000e04ff)]   # driver words, sass_fetch 391-397
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80),s2r_ctaid(81),mov(76,0),mov(77,0),waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76),iadd3_rr(80,78,80),NOP,NOP,NOP,NOP,imad_wide(82,80,28,96),NOP,NOP,NOP,NOP]
    entry+=[ldg32(10,82,0,wsb=0),ldg32(11,82,4,wsb=0),ldg32(18,82,8,wsb=0),ldg32(12,82,12,wsb=0),ldg32(13,82,16,wsb=0),ldg32(20,82,20,wsb=0),ldg32(21,82,24,wsb=0),waitsb(0x1)]
    entry+=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),
            mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428)),
            (iadd64_imm(24,40,_noff)[0], (iadd64_imm(24,40,_noff)[1] & ~(0xf<<41)) | (6<<41)),(lop3_or(25,25,_ntag) if _ntag else NOP),mov(26,0),mov(27,0),
            mov(28,0),mov(29,0),mov(30,0),mov(31,0),mov(32,0),mov(33,0),mov(34,0),mov(35,0),mov(19,_cw('TMIN',0)),mov(36,0),mov(37,0)]+[NOP]*6
    block=verb+[waitsb(0x3f)]
    block+=[movr(38,18),movr(39,19),lop3_and(4,36,0xffffff80),movr(5,37),isetp_ne_s(18,0xffffffff,pd=0,stall=13),NOP,NOP,NOP,NOP,NOP]
    # the fetch dereferences the reference: only lanes that hit a triangle may issue it (@P0), as the driver branches around it
    if os.environ.get('FP_NOFETCH')!='1': block+=[pred(w,0x0) for w in FETCH]+[waitsb(0x3f)]   # FP_NOFETCH=1: traversal + 0x310 only
    block+=[imad_wide(90,80,64,100),NOP,NOP,NOP,NOP]
    outs=[38,39,36,37,2,3,4,5,6,7,8,9,20,21]
    block+=[stg32(90,r,4*j,waitall=(j==0)) for j,r in enumerate(outs[:6])]+[waitsb(0x3f)]+[stg32(90,r,4*(j+6)) for j,r in enumerate(outs[6:])]+[waitsb(0x3f),EXIT]
elif _mode == 'dual_probe':
    # TTUOPEN /DUAL probe: each thread casts ray gid (block A, inputs R10-R35, results R10-R27) and ray gid^1 (block B, the
    # same fused block with every TTUST source and TTULD destination register moved up by DOFF, scoreboards unchanged).
    # DUAL_SCHED=serial: A, wait, B, wait.  =inter: A, B, one wait (two sessions in flight per thread).
    # DUAL_B=0/1: the /DUAL bit (bit 72) on block B's TTUOPEN (A keeps the captured 1).
    # out[gid*16] = {A hit word, A t, B hit word, B t}.
    RW=int(os.environ.get('RW','128')); DOFF=int(os.environ.get('DOFF','40')); sched=os.environ.get('DUAL_SCHED','inter')
    _noff=int(os.environ.get('NODEOFF','0x700'),0); _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _cw=lambda n,d:int(os.environ.get(n,str(d)),0)
    import struct as _st3
    raw=open("mode_0xe_block.bin","rb").read(); verbA=[_st3.unpack_from("<QQ",raw,i) for i in range(0,len(raw),16)]
    def remap(lo,hi):
        op=lo&0xfff
        if op==0x3d1:   # TTUST: Rb lo[32:40], Rc hi[0:8]
            rb=(lo>>32)&0xff; rc=hi&0xff
            lo=(lo&~(0xff<<32))|(((rb+DOFF) if rb!=0xff else rb)<<32); hi=(hi&~0xff)|((rc+DOFF) if rc!=0xff else rc)
        elif op==0x3d2: # TTULD: Rd lo[16:24], Rd2 hi[0:8]
            rd=(lo>>16)&0xff; r2=hi&0xff
            lo=(lo&~(0xff<<16))|(((rd+DOFF) if rd!=0xff else rd)<<16); hi=(hi&~0xff)|((r2+DOFF) if r2!=0xff else r2)
        elif op==0x3d0 and os.environ.get('DUAL_B') in ('0','1'):
            hi=(hi&~(1<<8))|(int(os.environ['DUAL_B'])<<8)
        return lo,hi
    verbB=[remap(lo,hi) for lo,hi in verbA]
    def setup(o):   # inputs of a block at register offset o for the ray in R85..R91 (A) / R92..R98? -> ray regs given by caller
        return [mov(14+o,_cw('C14',0xff030207)),mov(15+o,_cw('C15',0x50455428)),mov(16+o,_cw('C16',0x00ff0000)),mov(17+o,_cw('C17',0)),
                mov(22+o,_cw('C22',0xff030407)),mov(23+o,_cw('C23',0x50400428)),
                iadd3_imm(24+o,40,_noff),(lop3_or(25+o,41,_ntag) if _ntag else movr(25+o,41)),mov(26+o,0),mov(27+o,0),
                mov(28+o,0),mov(29+o,0),mov(30+o,0),mov(31+o,0),mov(32+o,0),mov(33+o,0),mov(34+o,0),mov(35+o,0),mov(19+o,_cw('TMIN',0))]
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80),s2r_ctaid(81),mov(76,0),mov(77,0),waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76),iadd3_rr(80,78,80),NOP,NOP,NOP,NOP,lop3_xor_imm(79,80,1),NOP,NOP,NOP,NOP]
    entry+=[imad_wide(82,80,28,96),imad_wide(86,79,28,96),NOP,NOP,NOP,NOP]
    entry+=[ldg32(10,82,0,wsb=0),ldg32(11,82,4,wsb=0),ldg32(18,82,8,wsb=0),ldg32(12,82,12,wsb=0),ldg32(13,82,16,wsb=0),ldg32(20,82,20,wsb=0),ldg32(21,82,24,wsb=0),
            ldg32(10+DOFF,86,0,wsb=0),ldg32(11+DOFF,86,4,wsb=0),ldg32(18+DOFF,86,8,wsb=0),ldg32(12+DOFF,86,12,wsb=0),ldg32(13+DOFF,86,16,wsb=0),
            ldg32(20+DOFF,86,20,wsb=0),ldg32(21+DOFF,86,24,wsb=0),waitsb(0x1)]
    # DUAL_REPS=n: the pair is cast n times (inputs rebuilt each time: the loads clobber them), so walks dominate the time;
    # the rays are kept in R110-R123 (A: 110-116, B: 117-123)
    REPS=int(os.environ.get('DUAL_REPS','1'))
    keep=[(10,110),(11,111),(18,112),(12,113),(13,114),(20,115),(21,116)]
    entry+=[movr(d,s_) for s_,d in keep]+[movr(d+7,s_+DOFF) for s_,d in keep]+[NOP]*4
    os.environ["REGCOUNT"]=os.environ.get("REGCOUNT","128")
    block=[]
    for _r in range(REPS):
        block+=[movr(s_,d) for s_,d in keep]+[movr(s_+DOFF,d+7) for s_,d in keep]+setup(0)+setup(DOFF)+[NOP]*6
        block+=list(verbA)
        if sched=='serial': block+=[waitsb(0x3f)]
        if sched!='one': block+=verbB                                        # DUAL_SCHED=one: block A only (single-walk baseline)
        block+=[waitsb(0x3f)]
    block+=[imad_wide(90,80,16,100),NOP,NOP,NOP,NOP,stg32(90,18,0,waitall=True),stg32(90,19,4),stg32(90,18+DOFF,8),stg32(90,19+DOFF,12),waitsb(0x3f),EXIT]
elif _mode == 'kbuf_resume':
    # 3DGRT's k-buffer on the TTU without callbacks: NoOpaque control words make the walk stop at every candidate; the
    # SM inserts it into a 16-entry sorted buffer and RESUMES the same walk (the 0x380/0x3c0/0x3d0 results go straight
    # into the @P0 slots 0x100/0x180/0x190 inputs R24-R35; slot 0x200 is skipped). Once the buffer is full the ray's
    # tmax is cut to its 16th entry (3dgrt accepts the 16th hit). When the walk ends the 16 entries are stored; a full
    # buffer starts the next round at tmin = 16th depth. out[gid*MAXHITS*8 + i*8] = {prim, t}; 0xffffffff ends the
    # list. A triangle our builder references twice comes back twice: consecutive repeats are skipped, the rest arrive
    # as adjacent equal entries (the consumer skips id == previous id). One ray per thread, 96 registers:
    #   R0-R35 entry scratch, then the block's inputs/outputs | R36-R51 T[16] | R52-R67 ID[16] | R68-R74 ray (o, d, L)
    #   R75 tmin | R76 tcut | R77 id | R78 t | R79 last id | R80 first | R81 stored | R82 issues | R83 finished
    #   R84-R88 insertion temps | R89 gid | R90:91 out pointer | R92:93 BLAS root (tagged); R94:95 reserved
    # KBUF_INST=1: 3dgrt's "instances" mode. The walk starts at a TLAS of one instance per Gaussian over a unit-box
    # custom-primitive BLAS; at a box candidate the 0x320 load's high word (R25) is the instance index + 1. The SM runs
    # 3dgrt's particleDensityHitInstance: canonical ray = M (o - p, d) from a per-Gaussian table (12 floats: M row-major,
    # p) appended to the ray buffer at rays + KI_NRAYS*28; t = -(co.cd)/(cd.cd); accept if tmin < t < tcut and
    # |cd x co|^2 < 9 |cd|^2. Rejected candidates become t = inf (a no-op insert).
    MAXH=int(os.environ.get('MAXHITS','32')); RW=int(os.environ.get('RW','128')); CAP=int(os.environ.get('ISSUE_CAP','4096'))
    _inst=os.environ.get('KBUF_INST')=='1'
    assert MAXH%16==0
    _keydist=os.environ.get('KI_KEY')=='dist'   # KI_KEY=dist (neighbour search, bench/nn): the k-buffer key is the canonical distance^2 from the SEGMENT MIDPOINT
    if _keydist:                                # (origin + KI_H * d) to the box centre instead of the depth t; no tmax cut; one round (MAXH 16)
        assert MAXH==16 and os.environ.get('KB_PIPE')!='1' and os.environ.get('KB_OVL_EARLY')!='1' and os.environ.get('KB_TIMES')!='1' and os.environ.get('KB_OVL')=='1', "KI_KEY=dist: MAXHITS 16, KB_OVL path"
        _hbits=int(os.environ['KI_H'],0)
    _flatnn=_keydist and not _inst   # flat box BLAS (bench/nn): the stop's R18 = leaf entry index (the builder writes h10 = entry index), the SM loads
                                     # the point {x, y, z, id} from a table at rays + KI_NRAYS*28 (entry order), key = |q - p|^2 * KI_INVR2, id = table word 3
    os.environ["REGCOUNT"]=os.environ.get("REGCOUNT","96")
    _noff=int(os.environ.get('NODEOFF','0x700'),0); _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _cw=lambda n,d:int(os.environ.get(n,str(d)),0)
    def shf_s32(rd,rc,stall=2): return (0x1f<<32)|(0xff<<24)|((rd&0xff)<<16)|0x7819, _st(stall)|0x11400|(rc&0xff)   # SHF.R.S32.HI Rd, RZ, 31, Rc (nvcc sm_120)
    def sel3(rd,m,a,b,stall=2): return ((b&0xff)<<32)|((a&0xff)<<24)|((rd&0xff)<<16)|0x7212, _st(stall)|0x78e0000|(0xe4<<8)|(m&0xff)   # LOP3 Rd = m ? a : b (lut 0xe4 = c ? a : b)
    def xor_rr(rd,a,b,stall=2): return ((b&0xff)<<32)|((a&0xff)<<24)|((rd&0xff)<<16)|0x7212, _st(stall)|0x78e0000|(0x3c<<8)|0xff        # LOP3 Rd = a ^ b
    def stl(insn,n): lo,hi=insn; return lo,(hi&~(0xf<<41))|((n&0xf)<<41)
    def isub(rd,a,b,stall=2): return ((0x80000000|(b&0xff))<<32)|((a&0xff)<<24)|((rd&0xff)<<16)|0x7210, _st(stall)|0x7ffe0ff     # IADD3 Rd = a - b (nvcc sm_120)
    def or3(rd,a,b,c,stall=2): return ((b&0xff)<<32)|((a&0xff)<<24)|((rd&0xff)<<16)|0x7212, _st(stall)|0x78e0000|(0xfe<<8)|(c&0xff)  # LOP3 Rd = a | b | c
    def not1(rd,a,stall=2): return (0xff<<32)|((a&0xff)<<24)|((rd&0xff)<<16)|0x7212, _st(stall)|0x78e0000|(0x0f<<8)|0xff         # LOP3 Rd = ~a
    import struct as _st2
    raw=open("mode_0xe_block.bin","rb").read(); verb=[_st2.unpack_from("<QQ",raw,i) for i in range(0,len(raw),16)]
    # KB_GUARD=1 (default): a finished lane issues no traversal: every unguarded instruction of the block runs @!P5, and the
    # guarded stores fold the lane state in: P0 = resume & active (slots 0x100/0x180/0x190), P1 = !(first & active) (0x200)
    _guard=os.environ.get('KB_GUARD','1')=='1'
    if _guard: verb=[((lo&~(0xf<<12))|(0xd<<12),hi) if ((lo>>12)&0xf)==0x7 else (lo,hi) for lo,hi in verb]
    INF=0x60ad78ec                                                   # 1e20f (3dgrt RayHit::InfiniteDistance)
    _st128=os.environ.get('KB_ST128','1')=='1'   # KB_ST128=1 (default): entries interleaved {ID[k], T[k]} in R36+2k:R37+2k, stored two per STG.128 (8 stores per round end instead of 32)
    T=[37+2*k for k in range(16)] if _st128 else [36+k for k in range(16)]; ID=[36+2*k for k in range(16)] if _st128 else [52+k for k in range(16)]
    def store_list(wait):   # the 16 {prim, t} entries of a finished round, @P4
        if _st128: return [x for k in range(0,16,2) for x in [pred(stg128(90,ID[k],k*8,waitall=(k==0)),0x4)]+([waitsb(wait)] if k%6==4 else [])]
        return [x for k in range(16) for x in [pred(stg32(90,ID[k],k*8,waitall=(k==0)),0x4),pred(stg32(90,T[k],k*8+4),0x4)]+([waitsb(wait)] if k%3==2 else [])]
    OX,TMIN,TCUT,IC,TC,LASTID,FIRST,NN,NISS,DIFF=68,75,76,77,78,79,80,81,82,83
    MA,MB,AA,TT,TI=84,85,86,87,88
    entry=[ldcR1(),fralloc(),ldc64_wait(2,0x380),ldc64(4,0x388),ldc64_b3(6,0x138)]          # R2:3 AS, R4:5 out, R6:7 rays
    entry+=[s2r_tid(8),s2r_ctaid(9),mov(12,0),mov(13,0),waitsb(0x9)]
    entry+=[stl(imad_wide(10,9,RW,12),5),stl(iadd3_rr(89,10,8),5)]                           # R89 = gid
    _d7=os.environ.get('KI_DBG') in ('7','8'); LOGN=int(os.environ.get('KI_LOGN','160'))   # debug: per-ray stop log after the list (out stride MAXH*8 + LOGN*8)
    _kt=os.environ.get('KB_TIMES')=='1'                       # diagnostic: per-ray {start, end} globaltimer (ns, low 32 bits) after the list (run with LOGB=8)
    _ktc=os.environ.get('KB_TIMES')=='clk'                    # per-ray {start, end SR_CLOCKLO, smid, 0} after the list (LOGB=16; flat NN kernel: R115-R117 are free)
    assert not _ktc or (_keydist and not _inst), "KB_TIMES=clk: flat NN kernel only"
    entry+=[stl(imad_wide(14,89,28,6),1),stl(imad_wide(90,89,MAXH*8+(LOGN*8 if _d7 else 0)+(8 if _kt else 16 if _ktc else 0)+int(os.environ.get('KI_DBG_BATCH','0'))*96,4),1),stl(iadd64_imm(92,2,_noff),6),
            stl((lop3_or(93,93,_ntag) if _ntag else NOP),5)]   # 64-bit node add (rule 11)
    entry+=[ldg32(OX+i,14,4*i,wsb=0) for i in range(7)]+[waitsb(0x1)]
    if os.environ.get('KI_START_OFF'):   # per-ray start complet (bench/nn): u32 byte offsets (from the AS base) at rays + KI_START_OFF + gid*4 -> R92:93 = AS + off | tag
        _so=int(os.environ['KI_START_OFF'],0)
        entry+=[stl(imad_wide(14,89,4,6),5),(iadd64_imm(14,14,_so)[0],(iadd64_imm(14,14,_so)[1]&~(0xf<<41))|(6<<41)),ldg32(16,14,0,wsb=0),waitsb(0x1),
                stl(imad_wide(92,16,1,2),5),stl((lop3_or(93,93,_ntag) if _ntag else NOP),5)]
    entry+=[mov(TMIN,0),mov(NN,0),mov(NISS,0),mov(LASTID,0xffffffff)]
    if _inst: entry+=[mov(12,1),NOP,NOP,NOP,NOP,stl(imad_wide(4,12,int(os.environ['KI_NRAYS'])*28,6),5)]   # R4:5 = per-Gaussian table (after the rays)
    _dbgb=int(os.environ.get('KI_DBG_BATCH','0'))   # flat NN debug: per stop {R18, R25, state before (8), state after (8), B1, B2, idx1, idx2, IC, valid, 0, 0} = 96 B at R90 + 8*MAXH + 16, first n stops; REGCOUNT_TRI >= 160
    _clampn=int(os.environ.get('KI_IDX_CLAMP','0'))  # flat NN debug: point indices >= n read entry 0 (no fault), so a debug run survives
    if _dbgb: entry+=[stl((iadd64_imm(126,90,MAXH*8+16)[0],(iadd64_imm(126,90,MAXH*8+16)[1]&~(0xf<<41))|(6<<41)),6),stl(mov(128,0),6)]
    _cmpl=_flatnn and os.environ.get('KI_CMPL')=='1'   # one stop per leaf complet (bench/nn): needs a pure-leaf-complet tree and the per-entry word table
    if _cmpl:   # R126:127 word table, R128 = (AS + KI_BROOT_OFF) >> 7 (low 32: complet c's pointer lo = R128 + c), R129 = last tested complet
        assert os.environ.get('KI_BATCH')!='1' and not int(os.environ.get('KI_DBG_BATCH','0')), "KI_CMPL replaces KI_BATCH; no debug dump"
        _t2=int(os.environ['KI_T2OFF'],0); _bro=int(os.environ['KI_BROOT_OFF'],0)
        entry+=[stl((iadd64_imm(126,6,_t2)[0],(iadd64_imm(126,6,_t2)[1]&~(0xf<<41))|(6<<41)),6),stl((iadd64_imm(106,2,_bro)[0],(iadd64_imm(106,2,_bro)[1]&~(0xf<<41))|(6<<41)),6),
                stl(shf_r_u32(128,106,7),5),stl(imad_imm(123,107,1<<25,255),5),stl(lop3_or_rr(128,128,123),5),stl(mov(129,0xffffffff),5)]
    if _flatnn:   # R96-98 q = o + h d, R99 1/r^2, R102:103 point table
        entry+=[mov(12,1),stl(mov(112,_hbits),6),stl(ffma_s(96,OX+3,112,OX),1),stl(ffma_s(97,OX+4,112,OX+1),1),stl(ffma_s(98,OX+5,112,OX+2),1),
                stl(mov(99,int(os.environ['KI_INVR2'],0)),1),stl(imad_wide(102,12,int(os.environ['KI_NRAYS'])*28,6),6)]
    DN,DIFF,BAL=83,AA,TI                                              # finished flag; DIFF and the vote ballot reuse insert temps
    L=[]; lab={}; fix=[]
    def label(n): lab[n]=len(L)
    def br(n,p=0x7): fix.append((len(L),n,p)); L.append(None)
    _ovl=os.environ.get('KB_OVL')=='1'
    if _ovl:
        # KB_OVL=1 (instances mode, state-pointer records): exact overlap. The next resume needs only the new cut, and under
        # 3dgrt's rule that depends on t, the cut and the new 16th entry max(T[14], min(t, T[15])) -- three instructions.
        # Each iteration: this stop's candidate -> record load + test -> new cut -> round end -> ISSUE the next resume ->
        # the 16-slot insert of this stop's candidate while the unit walks (registers outside R10-R35, no predicates).
        # Triangle mode (no KBUF_INST): the candidate comes from the unit, so the cut is known at once; R94:95 are used (REGCOUNT 104).
        if _inst: assert os.environ.get('KI_SRC')=='state'
        os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_TLAS","128") if _inst else os.environ.get("REGCOUNT_TRI","104")
        _lm=os.environ.get('KI_LDMODE','ef')
        def ldg128(rd,ra,off):
            lo,hi=ldg32(rd,ra,off,wsb=0); hi=(hi&~0xff00)|0x8d00
            if _lm=='ef': hi=(hi&~0xff0000)|0x0e0000
            return lo,hi
        F=list(range(96,108))
        def issue():
            return ([stl(lop3_or_rr(84,FIRST,DN),1),isetp_ne_s(DN,0,pd=5,stall=5),isetp_ne_s(FIRST,0,pd=0,pin=0xd,stall=1),isetp_ne_s(84,0,pd=1,stall=1),
                     stl(mov(14,_cw('C14',0xff030207 if _inst else 0xff030217)),1),stl(mov(15,_cw('C15',0x5045542a if _inst else 0x5045442a)),1),stl(mov(16,_cw('C16',0x00ff0000)),1),stl(mov(17,_cw('C17',0)),1),
                     stl(mov(22,_cw('C22',0xff030407 if _inst else 0xff030417)),1),stl(mov(23,_cw('C23',0x5040042a)),1),
                     stl(movr(10,OX),1),stl(movr(11,OX+1),1),stl(movr(18,OX+2),1),stl(movr(12,OX+3),1),stl(movr(13,OX+4),1),stl(movr(20,OX+5),1),
                     stl(movr(19,TMIN),1),stl(movr(21,TCUT),5)]+verb)
        def insert():
            I=[stl(fsub_s(AA,TC,T[15]),5),stl(shf_s32(MA,AA),1)]
            mk,mn=MA,MB
            for k in range(15,0,-1):
                I+=[stl(fsub_s(AA,TC,T[k-1]),1),stl(fmnmx_s(TT,TC,T[k],False),4),stl(shf_s32(mn,AA),1),stl(fmnmx_s(T[k],T[k-1],TT,True),4),
                    stl(sel3(TI,mn,ID[k-1],95),5),stl(sel3(ID[k],mk,TI,ID[k]),1)]
                mk,mn=mn,mk
            return I+[stl(fmnmx_s(T[0],TC,T[0],False),1),stl(sel3(ID[0],mk,95,ID[0]),5)]
        def insert_par():
            # KI_INS=par (flat NN, the default): the same insert without the serial chain. For the sorted list T and the candidate x (id R95), every
            # slot's new value depends only on the OLD list: T'[k] = max(T[k-1], min(x, T[k])), ID'[k] = m(k-1) ? ID[k-1] : (m(k) ? id : ID[k])
            # with m(j) = sign(x - T[j]) (the chain's own masks, so ties and inf behave as before: bit-identical). Slots in chunks of four,
            # descending (a slot reads its lower neighbour before that is rewritten), each chunk's instructions independent of one another
            # so they issue back to back. Temps: masks R84-R88 (one carried to the next chunk), R108-R111 (dead after the key calc).
            Mr=[84,85,86,87,88]; Q=[108,109,110,111]; x=TC
            I=[stl(fsub_s(Mr[0],x,T[15]),5),stl(shf_s32(Mr[0],Mr[0]),1)]
            carry=Mr[0]
            for hi in (15,11,7,3):
                js=list(range(hi,hi-4,-1)); newm=[j-1 for j in js if j-1>=0]
                free=[r for r in Mr if r!=carry]; mreg={hi:carry}
                for j,r in zip(newm,free): mreg[j]=r
                I+=[stl(fsub_s(mreg[j],x,T[j]),1) for j in newm]
                I+=[stl(fmnmx_s(Q[i],x,T[j],False),1) for i,j in enumerate(js) if j>0]
                I+=[stl(shf_s32(mreg[j],mreg[j]),1) for j in newm]
                I+=[stl(fmnmx_s(T[j],T[j-1],Q[i],True),1) if j>0 else stl(fmnmx_s(T[0],x,T[0],False),1) for i,j in enumerate(js)]
                I+=[stl(sel3(Q[i],mreg[j],95,ID[j]),2 if i==len(js)-1 else 1) for i,j in enumerate(js)]
                I+=[stl(sel3(ID[j],mreg[j-1],ID[j-1],Q[i]),1) if j>0 else stl(movr(ID[0],Q[i]),1) for i,j in enumerate(js)]
                carry=mreg.get(js[-1]-1)
            I[-1]=stl(I[-1],6)
            return I
        if _flatnn and os.environ.get('KI_INS','par')=='par': insert=insert_par   # default for flat NN since 2026-10-25; KI_INS=chain: the serial chain
        if _flatnn and os.environ.get('KI_INS')=='none': insert=lambda: []   # diagnostic: no insert at all (results meaningless): the bound on what any insert can save
        _skip=_flatnn and os.environ.get('KI_SKIP')=='1'
        _skn=[0]
        def emit_insert():
            # KI_SKIP=1 (flat NN): WarpSelect's filter. The candidate enters a list only if its key is below that list's 16th; when no lane of
            # the warp has such a candidate the insert is skipped (an insert with every mask 0 changes nothing, so this is exact). P2 carries the
            # vote: P0-P2 survive the macro (rule 14), so this also works in the insert that overlaps the walk.
            if not _skip: L.extend(insert()); return
            n='INSK%d'%_skn[0]; _skn[0]+=1
            L.extend([stl(fsub_s(112,TC,T[15]),5),stl(shf_s32(112,112),5),stl(isetp_ne_s(112,0,pd=2,stall=13),13),stl(vote_any_r(88,2),5),stl(isetp_ne_s(88,0,pd=2,stall=13),13)])
            br(n,0xa); L.extend(insert()); label(n)
        if _kt: assert _inst; L.extend([stl(cs2r_gtlo(125),2)])                              # start stamp (R125 is free in the instances kernel)
        if _ktc: L.extend([stl(cs2r_clklo(115),2)])
        _rcut=os.environ.get('KI_RCUT')=='1'   # KI_RCUT=1 (flat NN): a key above 1.00000095 (the largest f32 <= 1 + 1e-6, the host's cut) is no candidate
        def keycalc_at(adr,msk):   # flat NN: load a point {x, y, z, id} at R[adr]:R[adr+1], key -> TC, id -> R95; lanes with mask 0 -> inf
            rc=[stl(mov(113,0x3f800008),1),stl(mov(85,INF),5),stl(fsub_s(114,113,TC),5),stl(shf_s32(114,114),5),stl(sel3(TC,114,85,TC),5)] if _rcut else []   # MOV -> FADD/LOP3 need >= 5 (rule 1)
            return [ldg128(108,adr,0),waitsb(0x1),stl(fsub_s(113,108,96),1),stl(fsub_s(114,109,97),1),stl(fsub_s(117,110,98),2),stl(fmul_s(TC,113,113),4),
                    stl(ffma_s(TC,114,114,TC),4),stl(ffma_s(TC,117,117,TC),4),stl(fmul_s(TC,TC,99),5)]+rc+[stl(not1(84,msk),5),stl(mov(85,INF),5),stl(sel3(TC,84,85,TC),5),stl(movr(95,111),5)]
        def keycalc(): return keycalc_at(104,94)   # this stop's candidate (address formed before the issue)
        L.extend([stl(mov(T[k],INF),1) for k in range(16)]+[stl(mov(ID[k],0xffffffff),1) for k in range(16)])
        L.extend([stl(movr(TCUT,74),1),stl(mov(FIRST,0),1),stl(mov(DN,0),1),stl(movr(24,92),1),stl(movr(25,93),1),stl(mov(26,0),1),stl(mov(27,0),5)])
        L.extend(issue()+[waitsb(0x3f)])                                                        # prologue: the first stop
        def test_to_tc():
            global L
            _save=L; L=[]
            # ---- 3dgrt test on the record ----
            COr=(108,109,110); CDr=(111,112,113)
            for r in range(3):
                m0,m1,m2,tr=F[4*r],F[4*r+1],F[4*r+2],F[4*r+3]
                L.extend([stl(ffma_s(COr[r],m0,OX,tr),1),stl(fmul_s(CDr[r],m0,OX+3),4),stl(ffma_s(COr[r],m1,OX+1,COr[r]),1),stl(ffma_s(CDr[r],m1,OX+4,CDr[r]),4),
                          stl(ffma_s(COr[r],m2,OX+2,COr[r]),1),stl(ffma_s(CDr[r],m2,OX+5,CDr[r]),4)])
            DOT,DEN,RCP=114,115,116; CC=(117,118,119); TN2=(120,121,122)
            L.extend([stl(fmul_s(DOT,COr[0],CDr[0]),1),stl(fmul_s(DEN,CDr[0],CDr[0]),4),stl(ffma_s(DOT,COr[1],CDr[1],DOT),1),stl(ffma_s(DEN,CDr[1],CDr[1],DEN),4),
                      stl(ffma_s(DOT,COr[2],CDr[2],DOT),1),stl(ffma_s(DEN,CDr[2],CDr[2],DEN),5),mufu_rcp(RCP,DEN)])
            L.extend([stl(fsub_s(TN2[0],255,COr[0]),1),stl(fsub_s(TN2[1],255,COr[1]),1),stl(fsub_s(TN2[2],255,COr[2]),4),
                      stl(fmul_s(CC[0],CDr[1],COr[2]),1),stl(fmul_s(CC[1],CDr[2],COr[0]),1),stl(fmul_s(CC[2],CDr[0],COr[1]),4),
                      stl(ffma_s(CC[0],CDr[2],TN2[1],CC[0]),1),stl(ffma_s(CC[1],CDr[0],TN2[2],CC[1]),1),stl(ffma_s(CC[2],CDr[1],TN2[0],CC[2]),4)])
            L.extend([stl(fmul_s(123,CC[0],CC[0]),4),stl(ffma_s(123,CC[1],CC[1],123),4),stl(ffma_s(123,CC[2],CC[2],123),1),stl(mov(124,int(os.environ.get('KI_R2','0x41100000'),0)),6),
                      stl(ffma_s(124,DEN,124,255),4),stl(fsub_s(124,123,124),1),waitsb(0x1)])
            if _keydist:   # key = |co + h cd|^2 (canonical distance^2 of the box centre to the segment midpoint) -> R125; CC/TN2 are dead here
                L.extend([stl(mov(117,_hbits),6),stl(ffma_s(120,CDr[0],117,COr[0]),1),stl(ffma_s(121,CDr[1],117,COr[1]),1),stl(ffma_s(122,CDr[2],117,COr[2]),4),
                          stl(fmul_s(125,120,120),4),stl(ffma_s(125,121,121,125),4),stl(ffma_s(125,122,122,125),4)])
            L.extend([stl(fmul_s(TC,DOT,RCP),4),stl(fsub_s(TC,255,TC),6)])
            if _keydist: L.extend([stl(movr(TC,125),5)])   # every box candidate is a neighbour candidate; the key decides, the host keeps key <= 1
            else: L.extend([stl(isub(108,TC,TMIN),1),stl(isub(109,TCUT,TC),1),stl(shf_s32(110,124),4),stl(iadd3_imm(108,108,-1),1),stl(iadd3_imm(109,109,-1),4),
                      stl(shf_s32(108,108),1),stl(shf_s32(109,109),1),stl(not1(110,110),4),stl(or3(108,108,109,110),5),stl(mov(111,INF),5),stl(sel3(TC,108,111,TC),5)])
            L.extend([stl(not1(84,94),5),stl(mov(85,INF),5),stl(sel3(TC,84,85,TC),5)])   # invalid (mask) -> inf
            _r=L; L=_save; return _r
        label('TOP')
        L.extend([stl(NOP,15)]*int(os.environ.get('KB_PAD','0')))   # KB_PAD=n: n idle 15-cycle NOPs per stop (latency-sensitivity experiment)
        _early=os.environ.get('KB_OVL_EARLY')=='1'
        if _flatnn:
            # flat NN (one identity instance over a box BLAS of all points; a direct BLAS-root start gives no box stops): the stop's R18 = the leaf
            # entry index (the builder writes h10 = entry index), R25 = instance + 1; the key never moves the cut
            L.extend([stl(movr(IC,18),1),stl(isetp_ne_s(18,0xffffffff,pd=2,stall=1),5),stl(isetp_ne_s(25,0,pd=2,pin=2),5),stl(isetp_ne_s(DN,1,pd=2,pin=2),1),stl(iadd3_imm(NISS,NISS,1),1)])   # a box stop carries the instance (R25 = index + 1)
            L.extend([stl(movr(24,22),1),stl(movr(25,23),1),stl(movr(26,20),1),stl(movr(27,21),1),stl(movr(28,10),1),stl(movr(29,11),1),
                      stl(movr(30,12),1),stl(movr(31,13),1),stl(movr(32,14),1),stl(movr(33,15),1),stl(movr(34,16),1),stl(movr(35,17),1)])
            L.extend([stl(xor_rr(DIFF,IC,LASTID),5),stl(movr(LASTID,IC),1),stl(isetp_ne_s(DN,0,pd=5),1),stl(isetp_ne_s(DIFF,0,pd=3),13),
                      stl(mov(94,0),1),stl(pred(mov(94,0xffffffff),0x2),1),stl(pred(mov(94,0),0xb),1),stl(pred(mov(94,0),0x5),1),stl(movr(95,IC),1),stl(mov(FIRST,1),5)])
            L.extend([stl(sel3(112,94,IC,255),5)])
            if _clampn: L.extend([stl(mov(129,_clampn),6),stl(isetp_lt_u32(112,129,pd=3),13),stl(pred(mov(112,0),0xb),5)])
            L.extend([stl(imad_wide(104,112,16,102),6)])            # point address (invalid lanes read entry 0)
            if _dbgb: L.extend([stl(mov(130,_dbgb),6),stl(isetp_lt_u32(128,130,pd=3),13)]+[pred(stg32(126,r,4*j),0x3) for j,r in enumerate((18,25,28,29,30,31,32,33,34,35))]+[waitsb(0x3f),stl(NOP,4)])
            if _dbgb and os.environ.get('KI_BATCH')!='1': L.extend([stl(pred(iadd64_imm(126,126,96),0x3),6),stl(iadd3_imm(128,128,1),6)])   # debug without the batch: advance the record
            if _cmpl:
                # one stop per leaf complet: word table entry -> ordinal (bits 0-3), leaf count (4-7), complet index (8-31); test every leaf of the
                # complet unless it was the last one tested (R129); the state loses the cursor, the pending leaves and the complet's own continuation.
                L.extend([stl(mov(117,int(os.environ['KI_NPTS'],0)),6),stl(isetp_lt_u32(77,117,pd=3),13),stl(pred(mov(94,0),0xb),5),          # stops outside the table: not live
                          stl(sel3(112,94,77,255),5),stl(imad_wide(124,112,4,126),6),ldg32(116,124,0,wsb=0),waitsb(0x1),
                          stl(lop3_and(117,116,0xf),5),stl(shf_r_u32(119,116,4),5),stl(lop3_and(119,119,0xf),5),stl(shf_r_u32(121,116,8),5),stl(isub(118,77,117),5),
                          stl(xor_rr(123,121,129),5),stl(isetp_ne_s(123,0,pd=3,stall=13),13),stl(mov(120,0),1),stl(pred(mov(120,0xffffffff),0x3),5),
                          stl(sel3(120,94,120,255),5),stl(sel3(129,94,121,129),5),stl(iadd3_rr(122,128,121),5)])
                L.extend(nn_cmpl_rewrite([28,29,30,31,32,33,34,35],94,122))
                _pl=os.environ.get('KI_CMPL_PL')=='1'   # all 12 points of the complet loaded back to back into R136-R183 (one wait); REGCOUNT_TRI >= 192
                if _pl:   # first entry masked by the test mask (lanes without a test read entry 0); the complet's entries are contiguous
                    L.extend([stl(sel3(107,120,118,255),5),stl(imad_wide(124,107,16,102),6)]+[ldg128(136+4*_j,124,16*_j) for _j in range(12)]+[waitsb(0x1)])
                for _j in range(12):
                    L.extend([stl(mov(123,_j),6),stl(isetp_lt_u32(123,119,pd=3),13),stl(mov(106,0),1),stl(pred(mov(106,0xffffffff),0x3),5),stl(sel3(106,120,106,255),5)])
                    if not _pl: L.extend([stl(iadd3_imm(107,118,_j),5),stl(sel3(107,106,107,255),5),stl(imad_wide(124,107,16,102),6)])
                    L.extend([stl(isetp_ne_s(106,0,pd=3,stall=13),13),stl(vote_any_r(88,3),5),stl(isetp_ne_s(88,0,pd=6,stall=13),13)])
                    br('CMS%d'%_j,0xe)
                    if _pl:
                        _r=136+4*_j
                        L.extend([stl(fsub_s(113,_r,96),1),stl(fsub_s(114,_r+1,97),1),stl(fsub_s(117,_r+2,98),2),stl(fmul_s(TC,113,113),4),stl(ffma_s(TC,114,114,TC),4),
                                  stl(ffma_s(TC,117,117,TC),4),stl(fmul_s(TC,TC,99),5),stl(not1(84,106),5),stl(mov(85,INF),5),stl(sel3(TC,84,85,TC),5),stl(movr(95,_r+3),5)]+insert())
                    else: L.extend(keycalc_at(124,106)+insert())
                    label('CMS%d'%_j)
            if os.environ.get('KI_BATCH')=='1':
                # Leaf batch (bench/nn/skip_probe.py): entering a complet the unit returns its first intersected leaf child and stacks up to three
                # more as a leaf cursor: head {lo = first entry, hi = 0x9.......}, then entries {lo 0, hi 0x005008NN: entry + NN}, then a
                # continuation pointer {lo, hi = VA >> 7 | slot cursor}. When one or two pending leaves are followed by a pointer, the SM tests
                # those leaves now and the state becomes the pointer alone with flag byte 0x80 | 2n (n = entries left): one stop instead of 2-3.
                # State inputs: head R28:29, e1 R30:31, e2 R32:33, e3 R34:35 (lo:hi). Temps R106-107, R118-125; masks B1 R122, B2 R123.
                if os.environ.get('KI_BATCH_NOREWRITE')=='1': raise SystemExit('KI_BATCH_NOREWRITE retired')
                L.extend(nn_batch_rewrite([28,29,30,31,32,33,34,35],94,os.environ.get('KI_BATCH_ONLY','safe')))
                if _clampn: L.extend([stl(mov(129,_clampn),6),stl(isetp_lt_u32(120,129,pd=3),1),stl(isetp_lt_u32(121,129,pd=4),13),stl(pred(mov(120,0),0xb),1),stl(pred(mov(121,0),0xc),5)])
                if _dbgb: L.extend([stl(mov(130,_dbgb),6),stl(isetp_lt_u32(128,130,pd=3),13)]+[pred(stg32(126,r,40+4*j),0x3) for j,r in enumerate((28,29,30,31,32,33,34,35,122,123,120,121,IC,94))]+[waitsb(0x3f),stl(NOP,4),
                                   stl(pred(iadd64_imm(126,126,96),0x3),6),stl(iadd3_imm(128,128,1),6)])
                L.extend([stl(imad_wide(118,120,16,102),6),stl(imad_wide(124,121,16,102),6),
                          stl(isetp_ne_s(122,0,pd=3,stall=13),13),stl(vote_any_r(88,3),5),stl(isetp_ne_s(88,0,pd=6,stall=13),13)])
                if os.environ.get('KI_BATCH_NOTEST')=='1': L.extend([stl(mov(88,0),5),stl(isetp_ne_s(88,0,pd=6,stall=13),13)])   # diagnostic: never take the batch tests
                br('NB_SKIP',0xe)
                L.extend(keycalc_at(118,122)); emit_insert()
                L.extend([stl(isetp_ne_s(123,0,pd=3,stall=13),13),stl(vote_any_r(88,3),5),stl(isetp_ne_s(88,0,pd=6,stall=13),13)])
                br('NB_SKIP',0xe)
                L.extend(keycalc_at(124,123)); emit_insert()
                label('NB_SKIP')
        elif not _inst:
            # triangle mode: the unit returns the candidate (R18 = 0x80000000|prim, R19 = -t) inside [tmin, tcut]; no loads
            L.extend([stl(lop3_and(IC,18,0x7fffffff),1),stl(lop3_and(TC,19,0x7fffffff),1),stl(isetp_ne_s(18,0xffffffff,pd=2,stall=1),5),
                      stl(isetp_ne_s(DN,1,pd=2,pin=2),1),stl(iadd3_imm(NISS,NISS,1),1)])
            L.extend([stl(movr(24,22),1),stl(movr(25,23),1),stl(movr(26,20),1),stl(movr(27,21),1),stl(movr(28,10),1),stl(movr(29,11),1),
                      stl(movr(30,12),1),stl(movr(31,13),1),stl(movr(32,14),1),stl(movr(33,15),1),stl(movr(34,16),1),stl(movr(35,17),1)])
            L.extend([stl(xor_rr(DIFF,IC,LASTID),5),stl(movr(LASTID,IC),1),stl(isetp_ne_s(DN,0,pd=5),1),stl(isetp_ne_s(DIFF,0,pd=3),13),
                      stl(mov(94,0),1),stl(pred(mov(94,0xffffffff),0x2),1),stl(pred(mov(94,0),0xb),1),stl(pred(mov(94,0),0x5),1),stl(movr(95,IC),1),stl(mov(FIRST,1),3)])   # MOV -> LOP3 reads R94: 5 cycles (sass_check rule 1)
            L.extend([stl(not1(84,94),5),stl(mov(85,INF),5),stl(sel3(TC,84,85,TC),5)])      # miss / repeat / finished -> inf (a no-op insert)
            # the new cut exactly as after the insert: T15' = max(T14, min(t, T15)); tcut = min(L, T15')
            L.extend([stl(fmnmx_s(TT,TC,T[15],False),6),stl(fmnmx_s(TT,T[14],TT,True),6),stl(fmnmx_s(TCUT,74,TT,False),6)])
        else:
            # ---- this stop: candidate, record address, state -> next inputs, dedupe, validity mask ----
            L.extend([stl(iadd3_imm(IC,25,-1),1),stl(isetp_ne_s(18,0xffffffff,pd=2,stall=1),5),stl(isetp_ne_s(25,0,pd=2,pin=2),5),
                      stl(isetp_ne_s(DN,1,pd=2,pin=2),1),stl(iadd3_imm(NISS,NISS,1),1)])
            L.extend([stl(mov(108,0),1),stl(imad_imm(109,23,64,255),5),stl(imad_wide(110,22,64,108),5),stl(lop3_and(110,110,0xffffffc0),1),stl(lop3_and(111,111,0x1ffff),5)])
            L.extend([stl(movr(24,22),1),stl(movr(25,23),1),stl(movr(26,20),1),stl(movr(27,21),1),stl(movr(28,10),1),stl(movr(29,11),1),
                      stl(movr(30,12),1),stl(movr(31,13),1),stl(movr(32,14),1),stl(movr(33,15),1),stl(movr(34,16),1),stl(movr(35,17),1)])
            L.extend([stl(xor_rr(DIFF,IC,LASTID),5),stl(movr(LASTID,IC),1),stl(isetp_ne_s(DN,0,pd=5),1),stl(isetp_ne_s(DIFF,0,pd=3),13),
                      stl(mov(94,0),1),stl(pred(mov(94,0xffffffff),0x2),1),stl(pred(mov(94,0),0xb),1),stl(pred(mov(94,0),0x5),1),stl(movr(95,IC),1),stl(mov(FIRST,1),1)])   # R94 = valid mask; the next issue resumes (a round end resets it)
            if os.environ.get('KB_EARLY','1')=='1':
                # early issue when no lane holds 15+ entries (T[14] = inf: the cut cannot move) and no lane's walk ends here
                L.extend([stl(isetp_ne_s(25,0,pd=6),5),isetp_ne_s(DN,1,pd=4,pin=0xe,stall=5),isetp_ne_s(T[14],INF,pd=6,pin=0xd,stall=13),
                          stl(vote_any_r(BAL,4),5),stl(vote_any_r(84,6),5),stl(lop3_or_rr(BAL,BAL,84),5),stl(isetp_ne_s(BAL,0,pd=6),13)])
                br('OVL_SLOW',0x6)
                L.extend([stl(sel3(110,94,110,2),1),stl(sel3(111,94,111,3),5)])      # invalid lanes read the TLAS header instead (no guard)
                L.extend(issue())                                                     # out before the record load and the test
                L.extend([ldg128(F[4*j],110,0x10+16*j) for j in range(3)]+[waitsb(0x1)])   # unguarded: predicates may not survive the in-flight macro
                L.extend(test_to_tc()+insert()+[waitsb(0x3f)])
                br('TOP')
                label('OVL_SLOW')
            L.extend([pred(ldg128(F[4*j],110,0x10+16*j),0x2) for j in range(3)]+[waitsb(0x1)])
            L.extend(test_to_tc())
            _early=os.environ.get('KB_OVL_EARLY')=='1'      # bisection: insert right after the test (the unpipelined order)
            if _early:
                L.extend([stl(movr(95,IC),5)]+insert())
                L.extend([stl(fsub_s(AA,TC,T[15]),5),stl(fmnmx_s(TT,TCUT,TC,False),1),stl(shf_s32(MA,AA),5),stl(sel3(TCUT,MA,TCUT,TT),1),stl(mov(FIRST,1),1)])
            # ---- the new cut, exactly as after the insert: T15' = max(T14, min(t, T15)); cut = t >= T15' ? min(cut, t) : cut ----
            elif _keydist: L.extend([stl(movr(95,IC),1),stl(mov(FIRST,1),1)])                 # distance key: the cut never moves
            else: L.extend([stl(fmnmx_s(TT,TC,T[15],False),6),stl(fmnmx_s(TT,T[14],TT,True),6),stl(fsub_s(AA,TC,TT),1),stl(fmnmx_s(TI,TCUT,TC,False),6),
                      stl(shf_s32(MA,AA),6),stl(sel3(TCUT,MA,TCUT,TI),1),stl(movr(95,IC),1),stl(mov(FIRST,1),1)])   # FMNMX -> FADD/SHF cross pipes: 6
        # ---- round end. A walk can end on a stop that also carries its last candidate, so when any lane of the warp
        # ends its walk the insert runs first (serial path); otherwise the next issue goes out before the insert ----
        L.extend([stl(movr(95,IC),1),stl(isetp_ne_s(25,0,pd=6),5),isetp_ne_s(DN,1,pd=4,pin=0xe,stall=13)])
        L.extend([stl(vote_any_r(BAL,4),5),stl(isetp_ne_s(BAL,0,pd=6),13)]); br('OVL_FAST',0xe)
        if not _early:
            if _flatnn and not _cmpl: L.extend(keycalc()); emit_insert()
            else: L.extend([] if _cmpl else insert())
        L.extend(store_list(0x3f))
        L.extend([waitsb(0x3f),stl(pred(iadd64_imm(90,90,128),0x4),1),stl(pred(iadd3_imm(NN,NN,16),0x4),1),stl(pred(movr(TMIN,T[15]),0x4),1),
                  stl(pred(movr(LASTID,ID[15]),0x4),1),stl(pred(mov(FIRST,0),0x4),1),stl(pred(movr(TCUT,74),0x4),1),
                  stl(pred(movr(24,92),0x4),1),stl(pred(movr(25,93),0x4),1),stl(pred(mov(26,0),0x4),1),stl(pred(mov(27,0),0x4),1)])
        L.extend([stl(isetp_ne_s(ID[15],0xffffffff,pd=6,pin=0x4),5),stl(isetp_ne_s(NN,MAXH,pd=3,pin=0x6),13)])
        L.extend([stl(pred(mov(DN,1),0x4),1),stl(pred(mov(DN,0),0x3),1)])
        L.extend([stl(pred(mov(T[k],INF),0x4),1) for k in range(16)]+[stl(pred(mov(ID[k],0xffffffff),0x4),1) for k in range(16)])
        L.extend([stl(isetp_ne_s(NISS,CAP,pd=6),13),stl(pred(mov(DN,1),0xe),5)])
        L.extend([stl(isetp_ne_s(DN,1,pd=6),13),stl(vote_any_r(BAL,6),5),stl(isetp_ne_s(BAL,0,pd=6),13)])
        br('OVL_EXIT',0xe)
        L.extend(issue()+[waitsb(0x3f)])
        br('TOP')
        label('OVL_FAST')                                                         # no walk ended: overlap
        L.extend([stl(isetp_ne_s(NISS,CAP,pd=6),13),stl(pred(mov(DN,1),0xe),5)])
        if _early: L.extend(issue()+[waitsb(0x3f)])
        elif os.environ.get('KB_OVL_SERIAL')=='1': L.extend(insert()+issue()+[waitsb(0x3f)])
        elif _flatnn and not _cmpl: L.extend(issue()+keycalc()); emit_insert(); L.extend([waitsb(0x3f)])
        else: L.extend(issue()+([] if _cmpl else insert())+[waitsb(0x3f)])
        br('TOP')
        label('OVL_EXIT')
        L.extend([waitsb(0x3f)])
        if _ktc:                                                                                # out + gid*stride + 8*MAXH <- {start, end, smid}
            L.extend([ldc64(84,0x388),waitsb(0x3f),stl(NOP,6),stl(imad_wide(84,89,MAXH*8+16,84),6),stl(cs2r_clklo(116),2),s2r_smid(117),waitsb(0x1),stl(NOP,4),
                      stg32(84,115,8*MAXH,waitall=True),stg32(84,116,8*MAXH+4),stg32(84,117,8*MAXH+8),stg32(84,NISS,8*MAXH+12),waitsb(0x3f)])   # + issues
        if _kt:                                                                                 # out + gid*stride + 8*MAXH <- {start, end}
            L.extend([ldc64(84,0x388),waitsb(0x3f),stl(NOP,6),stl(imad_wide(84,89,MAXH*8+8,84),6),stl(cs2r_gtlo(86),6),
                      stg32(84,125,8*MAXH,waitall=True),stg32(84,86,8*MAXH+4),waitsb(0x3f)])
        L.extend([EXIT])
        for i,n,p in fix: L[i]=bra((lab[n]-(i+1))*16,p)
        _Lovl=L; L=[]; lab={}; fix=[]
    _pipe=_inst and os.environ.get('KB_PIPE')=='1'
    if _pipe:
        # KB_PIPE=1 (instances mode): software-pipelined loop. Each iteration issues the resume for the current walk and,
        # while the unit works, runs the 3dgrt test and the sorted insert for the PREVIOUS stop's candidate (table rows
        # loaded last iteration and complete before the issue: nothing may be pending across the macro). That code touches
        # only R84-R125 (the macro reads R10-R35 and writes R10-R27 asynchronously) and uses no predicates (P3+ do not
        # survive the macro): the candidate's validity travels as a register mask. The cut for an issue therefore lags one
        # candidate behind 3dgrt's, which only ever makes it looser (no hit can be lost to it).
        os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_PIPE","128")
        VM,ICP=94,95; MR=list(range(96,105)); PR=(105,106,107)
        U=(108,109,110); CO=(111,112,113); CD=(114,115,116); DOT,DEN,RCP=117,118,119; C=(120,121,122)
        L.extend([stl(mov(T[k],INF),1) for k in range(16)]+[stl(mov(ID[k],0xffffffff),1) for k in range(16)])
        L.extend([stl(movr(TCUT,74),1),stl(mov(FIRST,0),1),stl(mov(DN,0),1),stl(movr(24,92),1),stl(movr(25,93),1),stl(mov(26,0),1),stl(mov(27,0),1),
                  stl(mov(VM,0),1),stl(mov(ICP,0),1)]+[stl(mov(r,0),1) for r in MR+list(PR)])
        label('TOP')
        L.extend([stl(lop3_or_rr(84,FIRST,DN),1),isetp_ne_s(DN,0,pd=5,stall=5),isetp_ne_s(FIRST,0,pd=0,pin=0xd,stall=1),isetp_ne_s(84,0,pd=1,stall=1)])
        L.extend([stl(mov(14,_cw('C14',0xff030207)),1),stl(mov(15,_cw('C15',0x5045542a)),1),stl(mov(16,_cw('C16',0x00ff0000)),1),stl(mov(17,_cw('C17',0)),1),
                  stl(mov(22,_cw('C22',0xff030407)),1),stl(mov(23,_cw('C23',0x5040042a)),1)])
        L.extend([stl(movr(10,OX),1),stl(movr(11,OX+1),1),stl(movr(18,OX+2),1),stl(movr(12,OX+3),1),stl(movr(13,OX+4),1),stl(movr(20,OX+5),1),
                  stl(movr(19,TMIN),1),stl(movr(21,TCUT),1)])
        _late=os.environ.get('KB_LATELOAD')=='1'   # issue the previous candidate's row loads AFTER the macro (tests whether rule 6 covers them)
        L.extend([stl(pred(mov(19,INF),0x5),1),stl(pred(mov(21,0),0x5),5)]+([] if _late else [waitsb(0x1)]))      # the previous candidate's table rows have landed
        L.extend(verb)                                                                          # issue; results arrive on SB1-5
        if _late: L.extend([stl(imad_wide(108,ICP,48,4),5)]+[ldg32(MR[j] if j<9 else PR[j-9],108,4*j,wsb=0) for j in range(12)]+[waitsb(0x1)])
        # ---- the previous stop's candidate (ICP, rows MR/PR, validity VM), overlapped with the walk ----
        L.extend([stl(fsub_s(U[i],OX+i,PR[i]),1) for i in range(3)]+[NOP]*3)
        for r in range(3):
            L.extend([stl(fmul_s(CO[r],MR[3*r],U[0]),1),stl(fmul_s(CD[r],MR[3*r],OX+3),4),stl(ffma_s(CO[r],MR[3*r+1],U[1],CO[r]),1),stl(ffma_s(CD[r],MR[3*r+1],OX+4,CD[r]),4),
                      stl(ffma_s(CO[r],MR[3*r+2],U[2],CO[r]),1),stl(ffma_s(CD[r],MR[3*r+2],OX+5,CD[r]),4)])
        L.extend([stl(fmul_s(DOT,CO[0],CD[0]),1),stl(fmul_s(DEN,CD[0],CD[0]),4),stl(ffma_s(DOT,CO[1],CD[1],DOT),1),stl(ffma_s(DEN,CD[1],CD[1],DEN),4),
                  stl(ffma_s(DOT,CO[2],CD[2],DOT),1),stl(ffma_s(DEN,CD[2],CD[2],DEN),5)])
        L.extend([mufu_rcp(RCP,DEN),stl(fmul_s(C[0],CD[1],CO[2]),1),stl(fmul_s(123,CD[2],CO[1]),1),stl(fmul_s(C[1],CD[2],CO[0]),1),
                  stl(fmul_s(124,CD[0],CO[2]),1),stl(fmul_s(C[2],CD[0],CO[1]),1),stl(fmul_s(125,CD[1],CO[0]),4)])
        L.extend([stl(fsub_s(C[0],C[0],123),1),stl(fsub_s(C[1],C[1],124),1),stl(fsub_s(C[2],C[2],125),4)])
        L.extend([stl(fmul_s(123,C[0],C[0]),4),stl(ffma_s(123,C[1],C[1],123),4),stl(ffma_s(123,C[2],C[2],123),1),stl(mov(124,int(os.environ.get('KI_R2','0x41100000'),0)),6)])
        L.extend([stl(ffma_s(124,DEN,124,255),4),stl(fsub_s(124,123,124),1),waitsb(0x1)])             # w = |c|^2 - 9|cd|^2 (valid iff < 0); RCP landed
        L.extend([stl(fmul_s(TC,DOT,RCP),4),stl(fsub_s(TC,255,TC),6)])                                 # t
        L.extend([stl(isub(108,TC,TMIN),1),stl(isub(109,TCUT,TC),1),stl(shf_s32(110,124),4),stl(iadd3_imm(108,108,-1),1),stl(iadd3_imm(109,109,-1),4),
                  stl(shf_s32(108,108),1),stl(shf_s32(109,109),1),stl(not1(110,110),1),stl(not1(111,VM),4),stl(or3(108,108,109,110),5),stl(or3(108,108,111,255),1),
                  stl(mov(112,INF),5),stl(sel3(TC,108,112,TC),5)])                                      # rejected / invalid -> inf
        L.extend([stl(fsub_s(AA,TC,T[15]),5),stl(shf_s32(MA,AA),1)])
        mk,mn=MA,MB
        for k in range(15,0,-1):
            L.extend([stl(fsub_s(AA,TC,T[k-1]),1),stl(fmnmx_s(TT,TC,T[k],False),4),stl(shf_s32(mn,AA),1),stl(fmnmx_s(T[k],T[k-1],TT,True),4),
                      stl(sel3(TI,mn,ID[k-1],ICP),5),stl(sel3(ID[k],mk,TI,ID[k]),1)])
            mk,mn=mn,mk
        L.extend([stl(fmnmx_s(T[0],TC,T[0],False),1),stl(sel3(ID[0],mk,ICP,ID[0]),1)])
        L.extend([stl(fsub_s(AA,TC,T[15]),5),stl(fmnmx_s(TT,TCUT,TC,False),1),stl(shf_s32(MA,AA),5),stl(sel3(TCUT,MA,TCUT,TT),1)])   # 3dgrt's cut rule
        # ---- this stop ----
        L.extend([waitsb(0x3f)])
        L.extend([stl(iadd3_imm(IC,25,-1),1),stl(isetp_ne_s(18,0xffffffff,pd=2,stall=1),5),stl(isetp_ne_s(25,0,pd=2,pin=2),5),
                  stl(isetp_ne_s(DN,1,pd=2,pin=2),1),stl(iadd3_imm(NISS,NISS,1),1)])
        L.extend([stl(movr(24,22),1),stl(movr(25,23),1),stl(movr(26,20),1),stl(movr(27,21),1),stl(movr(28,10),1),stl(movr(29,11),1),
                  stl(movr(30,12),1),stl(movr(31,13),1),stl(movr(32,14),1),stl(movr(33,15),1),stl(movr(34,16),1),stl(movr(35,17),1)])
        L.extend([stl(xor_rr(DIFF,IC,LASTID),5),stl(movr(LASTID,IC),1),stl(isetp_ne_s(DN,0,pd=5),1),stl(isetp_ne_s(DIFF,0,pd=3),13)])
        L.extend([stl(mov(VM,0),1),stl(pred(mov(VM,0xffffffff),0x2),1),stl(pred(mov(VM,0),0xb),1),stl(pred(mov(VM,0),0x5),5),stl(lop3_and_rr(ICP,IC,VM),1),     # invalid -> row 0 (the late loads are unpredicated)
                  stl(imad_wide(108,IC,48,4),5)]+([] if _late else [pred(ldg32(MR[j] if j<9 else PR[j-9],108,4*j,wsb=0),0x2) for j in range(12)]))   # rows for the next iteration
        L.extend([stl(mov(FIRST,1),1),stl(isetp_ne_s(25,0,pd=6),5),isetp_ne_s(DN,1,pd=4,pin=0xe,stall=13)])
        L.extend([stl(vote_any_r(BAL,4),5),stl(isetp_ne_s(BAL,0,pd=6),13)]); br('PIPE_SKIP',0xe)
        L.extend(store_list(0x3e))
        L.extend([waitsb(0x3e),stl(pred(iadd64_imm(90,90,128),0x4),1),stl(pred(iadd3_imm(NN,NN,16),0x4),1),stl(pred(movr(TMIN,T[15]),0x4),1),
                  stl(pred(movr(LASTID,ID[15]),0x4),1),stl(pred(mov(FIRST,0),0x4),1),stl(pred(movr(TCUT,74),0x4),1),
                  stl(pred(movr(24,92),0x4),1),stl(pred(movr(25,93),0x4),1),stl(pred(mov(26,0),0x4),1),stl(pred(mov(27,0),0x4),1)])
        L.extend([stl(isetp_ne_s(ID[15],0xffffffff,pd=6,pin=0x4),5),stl(isetp_ne_s(NN,MAXH,pd=3,pin=0x6),13)])
        L.extend([stl(pred(mov(DN,1),0x4),1),stl(pred(mov(DN,0),0x3),1)])
        L.extend([stl(pred(mov(T[k],INF),0x4),1) for k in range(16)]+[stl(pred(mov(ID[k],0xffffffff),0x4),1) for k in range(16)])
        label('PIPE_SKIP')
        L.extend([stl(isetp_ne_s(NISS,CAP,pd=6),13),stl(pred(mov(DN,1),0xe),5)])
        L.extend([stl(isetp_ne_s(DN,1,pd=6),13),stl(vote_any_r(BAL,6),5),stl(isetp_ne_s(BAL,0,pd=6),13)])
        br('TOP',0x6)
        L.extend([waitsb(0x3f),EXIT])
        for i,n,p in fix: L[i]=bra((lab[n]-(i+1))*16,p)
        block=L
    # warp-uniform loop: every lane issues every iteration (a finished lane issues an empty interval), candidates that
    # are misses / repeats / of finished lanes become t = inf (a no-op insert), a lane whose walk ended stores its
    # buffer and starts the next round under a predicate; the loop ends when the warp votes that no lane is left.
    if _pipe: _Lpipe=L; L=[]; lab={}; fix=[]                     # the unpipelined loop below is built and discarded
    L.extend([stl(mov(T[k],INF),1) for k in range(16)]+[stl(mov(ID[k],0xffffffff),1) for k in range(16)])
    if os.environ.get('KI_DBG')=='6': L.extend([stl(mov(T[0],0),1),stl(mov(T[1],0),1)])   # KI_DBG=6 counters live in T[0], T[1] (stored as entries 0 and 1)
    L.extend([stl(movr(TCUT,74),1),stl(mov(FIRST,0),1),stl(mov(DN,0),1),stl(movr(24,92),1),stl(movr(25,93),1),stl(mov(26,0),1),stl(mov(27,0),4)])
    label('TOP')
    if _guard:
        L.extend([stl(lop3_or_rr(84,FIRST,DN),1),isetp_ne_s(DN,0,pd=5,stall=5),isetp_ne_s(FIRST,0,pd=0,pin=0xd,stall=1),isetp_ne_s(84,0,pd=1,stall=1)])
    else: L.extend([isetp_ne_s(FIRST,0,pd=0,stall=1),isetp_ne_s(FIRST,0,pd=1,stall=1),isetp_ne_s(DN,0,pd=5,stall=1)])   # P0=P1=resume, P5=finished
    L.extend([stl(mov(14,_cw('C14',0xff030207 if _inst else 0xff030217)),1),stl(mov(15,_cw('C15',0x5045542a if _inst else 0x5045442a)),1),stl(mov(16,_cw('C16',0x00ff0000)),1),stl(mov(17,_cw('C17',0)),1),
              stl(mov(22,_cw('C22',0xff030407 if _inst else 0xff030417)),1),stl(mov(23,_cw('C23',0x5040042a)),1)])
    L.extend([stl(movr(10,OX),1),stl(movr(11,OX+1),1),stl(movr(18,OX+2),1),stl(movr(12,OX+3),1),stl(movr(13,OX+4),1),stl(movr(20,OX+5),1),
              stl(movr(19,TMIN),1),stl(movr(21,TCUT),1)])
    L.extend([stl(pred(mov(19,INF),0x5),1),stl(pred(mov(21,0),0x5),5)])                  # @P5: empty interval
    L.extend(verb+[waitsb(0x3f)])
    if os.environ.get('KI_DBG')=='5':      # debug: stop k < 24 -> {R18 hit word, R25 instance word, R27 tag word, R23 state hi}
        L.extend([stl(mov(84,24),5),stl(isetp_lt_u32(NISS,84,pd=6),13),stl(imad_wide(84,NISS,16,90),5),
                  pred(stg32(84,18,0,waitall=True),0x6),pred(stg32(84,25,4),0x6),pred(stg32(84,27,8),0x6),pred(stg32(84,23,12),0x6),waitsb(0x3f)])
    if _inst: L.extend([stl(iadd3_imm(IC,25,-1),1),stl(isetp_ne_s(18,0xffffffff,pd=2,stall=1),5),stl(isetp_ne_s(25,0,pd=2,pin=2),5),
                        stl(isetp_ne_s(DN,1,pd=2,pin=2),1),                       # and the lane is not finished (its block did not run)
                        stl(iadd3_imm(NISS,NISS,1),1)])   # g = R25 - 1; P2 = a stop that names an instance
    else:
        L.extend([stl(lop3_and(IC,18,0x7fffffff),1),stl(lop3_and(TC,19,0x7fffffff),1),stl(isetp_ne_s(18,0xffffffff,pd=2,stall=1),1),
                  stl(iadd3_imm(NISS,NISS,1),1)])
    L.extend([stl(movr(24,22),1),stl(movr(25,23),1),stl(movr(26,20),1),stl(movr(27,21),1),stl(movr(28,10),1),stl(movr(29,11),1),
              stl(movr(30,12),1),stl(movr(31,13),1),stl(movr(32,14),1),stl(movr(33,15),1),stl(movr(34,16),1),stl(movr(35,17),1)])   # state -> next inputs
    L.extend([stl(xor_rr(DIFF,IC,LASTID),5),stl(movr(LASTID,IC),1),stl(isetp_ne_s(DN,0,pd=5),1),stl(isetp_ne_s(DIFF,0,pd=3),13)])   # P5 again: P3+ do not survive the macro
    if _inst and (os.environ.get('KI_DBG')=='1' or os.environ.get('KI_NOMATH')=='1'): L.extend([stl(mov(TC,0x40000000),5)])          # debug: no table loads, t = 2.0
    elif _inst and os.environ.get('KI_SRC')=='state':
        # The walk state names the instance: (0x380 Rd pair << 6) & 0x1ffff_ffffffc0 is the address of its 64-byte TLAS
        # record {0, index + 1, tagged BLAS pointer, world->object 3x4} -- the line the unit has just read. co = Mo + m,
        # cd = Md. The 0x380 Rd pair is already in R24:25 (moved for the resume). Registers R96-R125 (REGCOUNT 128).
        os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_TLAS","128")
        _lm=os.environ.get('KI_LDMODE','const')
        def ldgm(rd,ra,off):
            lo,hi=ldg32(rd,ra,off,wsb=0)
            if _lm=='ef': hi=(hi&~0xff0000)|0x0e0000
            return lo,hi
        F=list(range(96,108))
        L.extend([stl(mov(108,0),1),stl(imad_imm(109,25,64,255),5),stl(imad_wide(110,24,64,108),5),stl(lop3_and(110,110,0xffffffc0),1),stl(lop3_and(111,111,0x1ffff),5)]
                 +([pred(ldgm(F[j],110,0x10+4*j),0x2) for j in range(12)] if os.environ.get('KI_V4')=='0' else
                   [pred((lambda lh:(lh[0],(lh[1]&~0xff00)|0x8d00))(ldgm(F[4*j],110,0x10+16*j)),0x2) for j in range(3)])+[waitsb(0x1)])   # 3 x LDG.128
        COr=(108,109,110); CDr=(111,112,113)
        for r in range(3):
            m0,m1,m2,tr=F[4*r],F[4*r+1],F[4*r+2],F[4*r+3]
            L.extend([stl(ffma_s(COr[r],m0,OX,tr),1),stl(fmul_s(CDr[r],m0,OX+3),4),stl(ffma_s(COr[r],m1,OX+1,COr[r]),1),stl(ffma_s(CDr[r],m1,OX+4,CDr[r]),4),
                      stl(ffma_s(COr[r],m2,OX+2,COr[r]),1),stl(ffma_s(CDr[r],m2,OX+5,CDr[r]),4)])
        DOT,DEN,RCP=114,115,116; CC=(117,118,119); TN2=(120,121,122)
        L.extend([stl(fmul_s(DOT,COr[0],CDr[0]),1),stl(fmul_s(DEN,CDr[0],CDr[0]),4),stl(ffma_s(DOT,COr[1],CDr[1],DOT),1),stl(ffma_s(DEN,CDr[1],CDr[1],DEN),4),
                  stl(ffma_s(DOT,COr[2],CDr[2],DOT),1),stl(ffma_s(DEN,CDr[2],CDr[2],DEN),5),mufu_rcp(RCP,DEN)])
        L.extend([stl(fsub_s(TN2[0],255,COr[0]),1),stl(fsub_s(TN2[1],255,COr[1]),1),stl(fsub_s(TN2[2],255,COr[2]),4),
                  stl(fmul_s(CC[0],CDr[1],COr[2]),1),stl(fmul_s(CC[1],CDr[2],COr[0]),1),stl(fmul_s(CC[2],CDr[0],COr[1]),4),
                  stl(ffma_s(CC[0],CDr[2],TN2[1],CC[0]),1),stl(ffma_s(CC[1],CDr[0],TN2[2],CC[1]),1),stl(ffma_s(CC[2],CDr[1],TN2[0],CC[2]),4)])   # c = cd x co
        L.extend([stl(fmul_s(123,CC[0],CC[0]),4),stl(ffma_s(123,CC[1],CC[1],123),4),stl(ffma_s(123,CC[2],CC[2],123),1),stl(mov(124,int(os.environ.get('KI_R2','0x41100000'),0)),6),
                  stl(ffma_s(124,DEN,124,255),4),stl(fsub_s(124,123,124),1),waitsb(0x1)])                  # w = |c|^2 - 9|cd|^2
        L.extend([stl(fmul_s(TC,DOT,RCP),4),stl(fsub_s(TC,255,TC),6)])
        L.extend([stl(isub(108,TC,TMIN),1),stl(isub(109,TCUT,TC),1),stl(shf_s32(110,124),4),stl(iadd3_imm(108,108,-1),1),stl(iadd3_imm(109,109,-1),4),
                  stl(shf_s32(108,108),1),stl(shf_s32(109,109),1),stl(not1(110,110),4),stl(or3(108,108,109,110),5),stl(mov(111,INF),5),stl(sel3(TC,108,111,TC),5)])
    elif _inst and os.environ.get('KI_SRC')=='tlas':
        # 3dgrt particleDensityHitInstance from the TLAS's own instance transform (forward A|p, 12 floats at TLAS + 0x280 +
        # (g>>4)*0x480 + (g&15)*0x30, the line the unit just fetched): adj = [r1 x r2 | r2 x r0 | r0 x r1] (columns) is
        # det * A^-1, co = adj (o - p), cd = adj d; t = -(co.cd)/(cd.cd) is scale-free, the 3-sigma test becomes
        # |cd x co|^2 < 9 det^2 |cd|^2. Registers R96-R125 (REGCOUNT 128).
        os.environ["REGCOUNT"]=os.environ.get("REGCOUNT_TLAS","128")
        _lm=os.environ.get('KI_LDMODE','ef')
        def ldgm(rd,ra,off):
            lo,hi=ldg32(rd,ra,off,wsb=0)
            if _lm=='ef': hi=(hi&~0xff0000)|0x0e0000
            return lo,hi
        F=list(range(96,108)); R0,R1,R2_=(96,97,98),(100,101,102),(104,105,106); P_=(99,103,107)
        L.extend([stl(shf_r_u32(108,IC,4),1),stl(lop3_and(109,IC,15),5),stl(imad_imm(110,108,0x480,255),5),stl(iadd3_imm(110,110,0x280),5),
                  stl(imad_imm(110,109,0x30,110),5),stl(imad_wide(112,110,1,2),5)]+[pred(ldgm(F[j],112,4*j),0x2) for j in range(12)]+[waitsb(0x1)])
        def cross(dst,a,b):   # dst = a x b, temps 123-125 are not used here; dst may not alias a/b
            return [stl(fmul_s(dst[0],a[1],b[2]),1),stl(fmul_s(dst[1],a[2],b[0]),1),stl(fmul_s(dst[2],a[0],b[1]),4),
                    stl(ffma_s(dst[0],a[2],b[1],dst[0]),1),stl(ffma_s(dst[1],a[0],b[2],dst[1]),1),stl(ffma_s(dst[2],a[1],b[0],dst[2]),4)]
        # FFMA with the second product negated: write the negation as (-a)*b by negating via FSUB later is costlier; use
        # cross = a1*b2 - a2*b1 = fma(-a2, b1, a1*b2): negate b1 operand through a temp
        def cross_n(dst,a,b,tn):   # tn: 3 temps holding -b
            return [stl(fsub_s(tn[0],255,b[0]),1),stl(fsub_s(tn[1],255,b[1]),1),stl(fsub_s(tn[2],255,b[2]),4),
                    stl(fmul_s(dst[0],a[1],b[2]),1),stl(fmul_s(dst[1],a[2],b[0]),1),stl(fmul_s(dst[2],a[0],b[1]),4),
                    stl(ffma_s(dst[0],a[2],tn[1],dst[0]),1),stl(ffma_s(dst[1],a[0],tn[2],dst[1]),1),stl(ffma_s(dst[2],a[1],tn[0],dst[2]),4)]
        C0,C1,C2=(108,109,110),(111,112,113),(114,115,116); TN=(117,118,119)
        L.extend(cross_n(C0,R1,R2_,TN)+cross_n(C1,R2_,R0,TN)+cross_n(C2,R0,R1,TN))
        DET=117; Uu=(118,119,120); COr=(121,122,123); CDr=(124,125,96)
        L.extend([stl(fmul_s(DET,R0[0],C0[0]),4),stl(ffma_s(DET,R0[1],C0[1],DET),4),stl(ffma_s(DET,R0[2],C0[2],DET),1),
                  stl(fsub_s(Uu[0],OX,P_[0]),1),stl(fsub_s(Uu[1],OX+1,P_[1]),1),stl(fsub_s(Uu[2],OX+2,P_[2]),4)])
        for r in range(3):
            L.extend([stl(fmul_s(COr[r],C0[r],Uu[0]),1),stl(fmul_s(CDr[r],C0[r],OX+3),4),stl(ffma_s(COr[r],C1[r],Uu[1],COr[r]),1),stl(ffma_s(CDr[r],C1[r],OX+4,CDr[r]),4),
                      stl(ffma_s(COr[r],C2[r],Uu[2],COr[r]),1),stl(ffma_s(CDr[r],C2[r],OX+5,CDr[r]),4)])
        DOT,DEN,RCP=97,98,99; CC=(100,101,102); TN2=(103,104,105)
        L.extend([stl(fmul_s(DOT,COr[0],CDr[0]),1),stl(fmul_s(DEN,CDr[0],CDr[0]),4),stl(ffma_s(DOT,COr[1],CDr[1],DOT),1),stl(ffma_s(DEN,CDr[1],CDr[1],DEN),4),
                  stl(ffma_s(DOT,COr[2],CDr[2],DOT),1),stl(ffma_s(DEN,CDr[2],CDr[2],DEN),5),mufu_rcp(RCP,DEN)])
        L.extend(cross_n(CC,CDr,COr,TN2))
        L.extend([stl(fmul_s(106,CC[0],CC[0]),4),stl(ffma_s(106,CC[1],CC[1],106),4),stl(ffma_s(106,CC[2],CC[2],106),1),stl(mov(107,int(os.environ.get('KI_R2','0x41100000'),0)),6),
                  stl(fmul_s(108,DET,DET),4),stl(fmul_s(108,108,107),4),stl(fmul_s(108,108,DEN),4),stl(fsub_s(107,106,108),1),waitsb(0x1)])   # w = |c|^2 - 9 det^2 |cd|^2
        L.extend([stl(fmul_s(TC,DOT,RCP),4),stl(fsub_s(TC,255,TC),6)])
        L.extend([stl(isub(108,TC,TMIN),1),stl(isub(109,TCUT,TC),1),stl(shf_s32(110,107),4),stl(iadd3_imm(108,108,-1),1),stl(iadd3_imm(109,109,-1),4),
                  stl(shf_s32(108,108),1),stl(shf_s32(109,109),1),stl(not1(110,110),4),stl(or3(108,108,109,110),5),stl(mov(111,INF),5),stl(sel3(TC,108,111,TC),5)])
    elif _inst:
        # 3dgrt particleDensityHitInstance on the SM; R10-R23 and the insert temps are free until the next issue
        # KI_LDMODE: const (L1, read-only path) | cg (LDG.E.STRONG.GPU: L2 only, keeps the unit's nodes in L1) | ef (evict-first)
        _lm=os.environ.get('KI_LDMODE','const')
        def ldgm(rd,ra,off):
            lo,hi=ldg32(rd,ra,off,wsb=0)
            if _lm=='cg': hi=(hi&~0xff00)|0xe900
            if _lm=='ef': hi=(hi&~0xff0000)|0x0e0000
            return lo,hi
        L.extend([stl(imad_wide(22,IC,48,4),5)]+[pred(ldgm(10+j,22,4*j),0x2) for j in range(12)]+[waitsb(0x1)])   # @P2: M (R10-R18), p (R19-R21)
        L.extend([stl(fsub_s(19,OX,19),1),stl(fsub_s(20,OX+1,20),1),stl(fsub_s(21,OX+2,21),4)])                       # u = o - p
        CO=(22,23,84); CD=(85,86,87)
        for r in range(3):
            L.extend([stl(fmul_s(CO[r],10+3*r,19),1),stl(fmul_s(CD[r],10+3*r,OX+3),4),stl(ffma_s(CO[r],11+3*r,20,CO[r]),1),stl(ffma_s(CD[r],11+3*r,OX+4,CD[r]),4),
                      stl(ffma_s(CO[r],12+3*r,21,CO[r]),1),stl(ffma_s(CD[r],12+3*r,OX+5,CD[r]),4)])                  # co = M u, cd = M d
        L.extend([stl(fmul_s(88,CO[0],CD[0]),1),stl(fmul_s(19,CD[0],CD[0]),4),stl(ffma_s(88,CO[1],CD[1],88),1),stl(ffma_s(19,CD[1],CD[1],19),4),
                  stl(ffma_s(88,CO[2],CD[2],88),1),stl(ffma_s(19,CD[2],CD[2],19),4)])                                   # R88 = co.cd, R19 = cd.cd
        L.extend([mufu_rcp(20,19),stl(fmul_s(10,CD[1],CO[2]),1),stl(fmul_s(11,CD[2],CO[1]),1),stl(fmul_s(12,CD[2],CO[0]),1),
                  stl(fmul_s(13,CD[0],CO[2]),1),stl(fmul_s(14,CD[0],CO[1]),1),stl(fmul_s(15,CD[1],CO[0]),4)])
        L.extend([stl(fsub_s(10,10,11),1),stl(fsub_s(12,12,13),1),stl(fsub_s(14,14,15),4)])                           # c = cd x co
        L.extend([stl(fmul_s(16,10,10),4),stl(ffma_s(16,12,12,16),4),stl(ffma_s(16,14,14,16),1),stl(mov(17,int(os.environ.get('KI_R2','0x41100000'),0)),int(os.environ.get("KI_MSTALL","6")))])   # |c|^2, 9.0 (MOV -> FFMA crosses pipes: 5+ cycles)
        L.extend([stl(ffma_s(17,19,17,255),4),stl(fsub_s(17,16,17),1),waitsb(0x1)])                                    # w = |c|^2 - 9|cd|^2 (valid iff < 0)
        L.extend([stl(fmul_s(TC,88,20),4),stl(fsub_s(TC,255,TC),int(os.environ.get("KI_FSTALL","6")))])                # t = -(co.cd)/(cd.cd)
        if os.environ.get('KI_DBG')=='2': L.extend([stl(mov(11,0),1),stl(mov(13,0),1),stl(mov(17,0),5)])   # debug: keep t, no masks
        else: L.extend([stl(isub(11,TC,TMIN),1),stl(isub(13,TCUT,TC),1),stl(shf_s32(17,17),4),stl(iadd3_imm(11,11,-1),1),stl(iadd3_imm(13,13,-1),4)])
        if os.environ.get('KI_DBG')=='8':   # debug: stop k -> {g | inv1<<31 | inv2<<30 | inv3<<29, t before the masks} after the list
            L.extend([stl(shf_s32(11,11),1),stl(shf_s32(13,13),1),stl(not1(85,17),5),stl(shf_s32(85,85),1),       # inv3 back to a full mask in R85
                      stl(lop3_and(84,11,0x80000000),1),stl(lop3_and(86,13,0x40000000),1),stl(lop3_and(87,85,0x20000000),5),
                      stl(or3(84,84,86,87),5),stl(or3(84,84,IC,255),5),stl(mov(86,LOGN8:=int(os.environ.get('KI_LOGN','160'))),5),stl(isetp_lt_u32(NISS,86,pd=6),5),
                      stl(isub(86,NISS,NN),5),stl(iadd3_imm(86,86,MAXH),5),stl(imad_wide(86,86,8,90),5),
                      pred(stg32(86,84,0,waitall=True),0x6),pred(stg32(86,TC,4),0x6),waitsb(0x3f),
                      stl(isub(11,TC,TMIN),1),stl(isub(13,TCUT,TC),1),stl(iadd3_imm(11,11,-1),1),stl(iadd3_imm(13,13,-1),5)])
        if os.environ.get('KI_DBG')!='2': L.extend([stl(shf_s32(11,11),1),stl(shf_s32(13,13),1),stl(not1(17,17),4)]+[stl(mov(r,0),1) for r,bit in ((11,1),(13,2),(17,4)) if not int(os.environ.get('KI_MASK','7'))&bit]+[NOP]*4+[stl(or3(11,11,13,17),1),stl(mov(12,INF),5),stl(sel3(TC,11,12,TC),4)])
    L.extend([stl(pred(mov(TC,INF),0xa),1),stl(pred(mov(TC,INF),0xb),1),stl(pred(mov(TC,INF),0x5),5)])   # miss / repeat / finished -> no-op insert
    if os.environ.get('KI_DBG')=='7':   # stop k -> {g if a counted candidate (P2 & P3) else 0xfffffffe, or 0xffffffff when the state is zero; t after the tests}
        L.extend([stl(mov(84,LOGN),5),stl(isetp_lt_u32(NISS,84,pd=6),5),stl(mov(85,0xfffffffe),1),stl(movr(86,IC),5),stl(pred(movr(86,85),0xa),1),stl(pred(movr(86,85),0xb),5),
                  stl(isetp_ne_s(25,0,pd=4),13),stl(mov(85,0xffffffff),5),stl(pred(movr(86,85),0xc),5),
                  stl(isub(84,NISS,NN),5),stl(iadd3_imm(84,84,MAXH-1),5),stl(imad_wide(84,84,8,90),5),          # base + 8*(MAXH + NISS-1), base = R90 - 8*NN
                  pred(stg32(84,86,0,waitall=True),0x6),pred(stg32(84,TC,4),0x6),waitsb(0x3f)])
    if os.environ.get('KI_DBG')=='4':      # debug: log stop k = {g, t after the tests} at out + k*8 for the first MAXHITS stops
        L.extend([stl(mov(85,MAXH+1),5),stl(isetp_lt_u32(NISS,85,pd=6),13),stl(iadd3_imm(84,NISS,-1),5),stl(imad_wide(84,84,8,90),5),
                  pred(stg32(84,IC,0,waitall=True),0x6),pred(stg32(84,TC,4),0x6),waitsb(0x3f)])
    _d6=os.environ.get('KI_DBG')=='6'     # debug: one full walk, no tcut: R36 = candidate count, R37 = xor(g * 2654435761) (= rq_aabb_cand)
    if _d6:
        L.extend([stl(isetp_ne_s(DIFF,0,pd=3,pin=2),13),stl(imad_imm(84,IC,2654435761,255),5),stl(pred(iadd3_imm(T[0],T[0],1),0x3),1),stl(pred(xor_rr(T[1],T[1],84),0x3),5)])
    # rolling sorted insert, k = 15..1: T[k] = max(T[k-1], min(t, T[k])), ID[k] = M[k] ? (M[k-1] ? ID[k-1] : id) : ID[k]
    if not _d6: L.extend([stl(fsub_s(AA,TC,T[15]),5),stl(shf_s32(MA,AA),1)])
    mk,mn=MA,MB
    for k in (range(15,0,-1) if not _d6 else []):
        L.extend([stl(fsub_s(AA,TC,T[k-1]),1),stl(fmnmx_s(TT,TC,T[k],False),4),stl(shf_s32(mn,AA),1),stl(fmnmx_s(T[k],T[k-1],TT,True),4),
                  stl(sel3(TI,mn,ID[k-1],IC),5),stl(sel3(ID[k],mk,TI,ID[k]),1)])
        mk,mn=mn,mk
    if not _d6:
        L.extend([stl(fmnmx_s(T[0],TC,T[0],False),1),stl(sel3(ID[0],mk,IC,ID[0]),1)])
        if os.environ.get('KI_NOCUT')=='1': pass
        elif _inst:   # 3dgrt's any-hit: tmax shrinks to t only when the hit is the 16th or lies at/after it (buffer full); rejected = inf
            L.extend([stl(fsub_s(AA,TC,T[15]),5),stl(fmnmx_s(TT,TCUT,TC,False),1),stl(shf_s32(MA,AA),5),stl(sel3(TCUT,MA,TCUT,TT),1)])
        else: L.append(stl(fmnmx_s(TCUT,74,T[15],False),1))                                  # tcut = min(L, T[15])
    L.extend([stl(mov(FIRST,1),1)])
    # P4 = this lane's walk ended and it is not finished: store the buffer, start the next round or finish
    # P4 = this lane's walk is over: the 0x380 state (moved to R24:25) is zero, as the driver's loop tests -- NOT the hit
    # word: the unit can return with no candidate and a live state, and that walk must be resumed
    L.extend([stl(isetp_ne_s(25,0,pd=6),5),isetp_ne_s(DN,1,pd=4,pin=0xe,stall=13)])
    if os.environ.get('KB_VOTE','1')=='1':   # skip the round-end block unless some lane of the warp ended its walk
        L.extend([stl(vote_any_r(BAL,4),5),stl(isetp_ne_s(BAL,0,pd=6),13)]); br('ROUND_END_SKIP',0xe)
    if os.environ.get('KI_DBG') not in ('4','5'): L.extend(store_list(0x3f))
    L.extend([waitsb(0x3f),stl(pred(iadd64_imm(90,90,128 if os.environ.get('KI_DBG') not in ('4','5') else 0),0x4),1),stl(pred(iadd3_imm(NN,NN,16),0x4),1),stl(pred(movr(TMIN,T[15]),0x4),1),
              stl(pred(movr(LASTID,ID[15]),0x4),1),stl(pred(mov(FIRST,0),0x4),1),stl(pred(movr(TCUT,74),0x4),1),
              stl(pred(movr(24,92),0x4),1),stl(pred(movr(25,93),0x4),1),stl(pred(mov(26,0),0x4),1),stl(pred(mov(27,0),0x4),1)])
    L.extend([stl(isetp_ne_s(ID[15],0xffffffff,pd=6,pin=0x4),5),stl(isetp_ne_s(NN,MAXH,pd=3,pin=0x6),13)])   # P6 = ended with a full buffer, P3 = and room left
    L.extend([stl(pred(mov(DN,1),0x4),1),stl(pred(mov(DN,0),0x3),1)])
    L.extend([stl(pred(mov(T[k],INF),0x4),1) for k in range(16)]+[stl(pred(mov(ID[k],0xffffffff),0x4),1) for k in range(16)])
    label('ROUND_END_SKIP')
    L.extend([stl(isetp_ne_s(NISS,CAP,pd=6),13),stl(pred(mov(DN,1),0xe),5)])            # issue cap (safety)
    L.extend([stl(isetp_ne_s(DN,1,pd=6),13),stl(vote_any_r(BAL,6),5),stl(isetp_ne_s(BAL,0,pd=6),13)])
    br('TOP',0x6)                                                       # any lane of the warp still running
    L.extend([waitsb(0x3f),EXIT])
    for i,n,p in fix: L[i]=bra((lab[n]-(i+1))*16,p)
    block=L
    if _pipe: block=_Lpipe
    if _ovl: block=_Lovl
elif _mode == 'resume_probe':
    # RESUME PROBE (non-opaque candidates, the driver's rayQuery Proceed loop): issue the mode_0xe block K times per ray.
    # Issue 0 is a normal direct-path traversal (@!P1 slot 0x200 = BLAS root). Every later issue re-stores the ray and
    # control words and writes the PREVIOUS issue's three state loads into the @P0 slots, as the driver does:
    #   slot 0x100 <- 0x380 result (Rd pair, Rd2 pair), 0x180 <- 0x3c0 result, 0x190 <- 0x3d0 result; slot 0x200 skipped.
    # Per issue k, out[gid*K*32 + k*32] = {R18 hit word, R19 t, 0x380 Rd lo/hi, 0x380 Rd2 lo/hi, 0x320 Rd lo/hi (R24:25)}.
    K=int(os.environ.get('RESUME_K','8')); RW=int(os.environ.get('RW','32'))
    _noff=int(os.environ.get('NODEOFF','0x700'),0); _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _cw=lambda n,d:int(os.environ.get(n,str(d)),0)
    raw=open("mode_0xe_block.bin","rb").read(); verb=[]
    import struct as _st
    for i in range(0,len(raw),16):
        lo,hi=_st.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12) if ((lo>>12)&0xf)==0x7 else lo     # keep the @P0/@!P1 guards
        verb.append((lo,hi))
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80),s2r_ctaid(81),mov(76,0),mov(77,0),waitsb(0x9)]
    _migk=int(os.environ.get('MIG_K','0')); _migx=int(os.environ.get('MIG_XOR','1'))   # MIG_K=k: before issue k, swap walk state + ray with lane ^ MIG_XOR
    if _migk: entry+=[lop3_and(74,80,31),NOP,NOP,NOP,NOP,lop3_xor_imm(74,74,_migx),NOP,NOP,NOP,NOP]
    entry+=[imad_wide(78,81,RW,76),iadd3_rr(80,78,80),NOP,NOP]
    entry+=[imad_wide(82,80,28,96),NOP,NOP]
    entry+=[ldg32(85,82,0,wsb=0),ldg32(86,82,4,wsb=0),ldg32(87,82,8,wsb=0),ldg32(88,82,12,wsb=0),ldg32(89,82,16,wsb=0),
            ldg32(90,82,20,wsb=0),ldg32(91,82,24,wsb=0),waitsb(0x1)]
    entry+=[imad_wide(94,80,(64 if os.environ.get('RP_WIDE')=='1' else 32)*K,100),NOP,NOP,NOP]
    for r in (60,61,62,63,64,65,66,67,68,69,72,73): entry.append(mov(r,0))
    block=[]
    # CCTL_PROBE=none|cctl|ctrl (2026-10-18): does the unit see a structure modified INSIDE the kernel? Every issue is a fresh
    # direct traversal; before issue 1 (ctrl: before issue 0) lanes 0..11 overwrite the root complet's child records so that
    # every child is invalid (x_lo=0xff > x_hi=0), MEMBAR.ALL.GPU, and with 'cctl' a TTUCCTL.IVALL. A fresh read of the root
    # makes every ray miss; a cached root keeps the hit.
    _cctl=os.environ.get('CCTL_PROBE')
    MEMBAR_ALL_GPU=(0x0000000000007992,0x000fec000000a000)              # MEMBAR.ALL.GPU (scope field bits 76-78 = 2)
    TTUCCTL_IVALL=(0x00000000000073d5,0x000fec0000010000)               # TTUCCTL /IVALL (EoSS ttucctl_: ivall = bit 80)
    def _patch_root():
        _t=_noff-0x380+int(os.environ['CCTL_TARGET'],0) if os.environ.get('CCTL_TARGET') else _noff
        q=[lop3_and(56,80,31),_stl(NOP,5),imad_wide(58,56,8,40),_stl(NOP,6),(iadd64_imm(58,58,_t+0x20)[0],(iadd64_imm(58,58,_t+0x20)[1] & ~(0xf<<41))|(6<<41)),
           mov(57,0x000000ff),mov(55,12),_stl(NOP,5),isetp_lt_u32(56,55,pd=2),_stl(NOP,13),(NOP if os.environ.get('CCTL_NOSTG')=='1' else pred(stg32(58,57,0),0x2)),_stl(NOP,4),
           (NOP if os.environ.get('CCTL_NOMEMBAR')=='1' else MEMBAR_ALL_GPU),waitsb(0x3f)]
        if _cctl=='cctl': q+=[TTUCCTL_IVALL,waitsb(0x3f),_stl(NOP,6)]
        q=q+[_stl(NOP,6)]
        if os.environ.get('CCTL_ONLY'): q=q[:int(os.environ['CCTL_ONLY'])]                 # bisection: keep the first n instructions
        return q
    def _stl(insn,n): return insn[0], (insn[1] & ~(0xf<<41)) | ((n&0xf)<<41)
    for k in range(K):
        if _migk and k==_migk:                                           # walk migration: the resume state and the ray move to the partner lane
            for r in (60,61,62,63,64,65,66,67,68,69,72,73,85,86,87,88,89,90,91):
                block+=[shfl_idx(75,r,74,wsb=4),waitsb(0x10),movr(r,75),NOP,NOP,NOP,NOP]
        _tgt=_noff-0x380+int(os.environ['CCTL_TARGET'],0) if os.environ.get('CCTL_TARGET') else _noff   # CCTL_TARGET=<complet byte offset in the BLAS> (default: the root)
        if _cctl and k==0:   # each lane reads its own target child word (lane*8) at kernel start: word 6 of issue 0's record, and restored at exit
            block+=[lop3_and(56,80,31),_stl(NOP,5),imad_wide(50,56,8,40),_stl(NOP,6),(iadd64_imm(50,50,_tgt+0x20)[0],(iadd64_imm(50,50,_tgt+0x20)[1] & ~(0xf<<41))|(6<<41)),
                    ldg32(53,50,0,wsb=0),waitsb(0x1),_stl(NOP,4)]
        if _cctl and k==(0 if _cctl=='ctrl' else 1): block+=_patch_root()
        if _cctl and k==1 and os.environ.get('CCTL_EVICT'):
            for j in range(int(os.environ['CCTL_EVICT'])):   # evict: a fresh traversal of another ray (no stores); its 7 words sit 28*32*(j+1) bytes past this lane's record
                _eo=28*32*(j+1)
                block+=[ldg32(10,82,_eo,wsb=0),ldg32(11,82,_eo+4,wsb=0),ldg32(18,82,_eo+8,wsb=0),ldg32(12,82,_eo+12,wsb=0),ldg32(13,82,_eo+16,wsb=0),ldg32(20,82,_eo+20,wsb=0),ldg32(21,82,_eo+24,wsb=0),waitsb(0x1)]
                block+=[mov(70,0),_stl(NOP,5),isetp_ne_s(70,0,pd=0),isetp_ne_s(70,0,pd=1),_stl(NOP,13)]
                block+=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428)),mov(19,_cw('TMIN',0))]
                block+=[(iadd64_imm(24,40,_noff)[0],(iadd64_imm(24,40,_noff)[1] & ~(0xf<<41))|(6<<41)),(lop3_or(25,25,_ntag) if _ntag else NOP),mov(26,0),mov(27,0),mov(28,0),mov(30,0),mov(32,0),mov(34,0),_stl(NOP,6)]
                if os.environ.get('CCTL_EVICT_LANES'):   # only lanes < n traverse in the eviction steps (P3), so one step = n walks
                    block+=[mov(55,int(os.environ['CCTL_EVICT_LANES'])),_stl(NOP,5),isetp_lt_u32(56,55,pd=3),_stl(NOP,13)]
                    block+=[((lo & ~(0xf<<12))|(0x3<<12), hi) for lo,hi in verb]+[waitsb(0x3f)]
                else: block+=verb+[waitsb(0x3f)]
        if _cctl and k and os.environ.get('CCTL_SKIP1')=='1': continue                           # bisection: no second issue at all
        block+=[mov(70,(1 if (k and os.environ.get('CCTL_P01')=='1') else 0) if _cctl else (1 if k else 0)),NOP,NOP,NOP,NOP,NOP]
        block+=[isetp_ne_s(70,0,pd=0),isetp_ne_s(70,0,pd=1),NOP,NOP,NOP,NOP,NOP,NOP,NOP,NOP,NOP,NOP,NOP,NOP]   # P0 = P1 = (k > 0)
        block+=[mov(14,_cw('C14',0xff030207)),mov(15,_cw('C15',0x50455428)),mov(16,_cw('C16',0x00ff0000)),mov(17,_cw('C17',0)),
                mov(22,_cw('C22',0xff030407)),mov(23,_cw('C23',0x50400428))]
        block+=[movr(10,85),movr(11,86),movr(18,87),movr(12,88),movr(13,89),movr(20,90),mov(19,_cw('TMIN',0)),movr(21,91)]
        if k==0 or (_cctl and os.environ.get('CCTL_NODE_RESUME')!='1'): block+=[(iadd64_imm(24,40,_noff)[0], (iadd64_imm(24,40,_noff)[1] & ~(0xf<<41)) | (6<<41)),(lop3_or(25,25,_ntag) if _ntag else NOP),mov(26,0),mov(27,0)]
        else:
            # RP_ST_SET0/1=<hex>, RP_ST_XOR0/1=<hex>: edit the fed-back 0x380 state words (R60 = word 0, R61 = word 1) before the feed
            for _w,_r in (tuple(enumerate((60,61,62,63,64,65,66,67,68,69,72,73))) if (k==1 or os.environ.get('RP_ST_ONCE')!='1') else ()):   # words 0-3 = 0x380 (R22,R23,R20,R21), 4-7 = 0x3c0 (R10-13), 8-11 = 0x3d0 (R14-17); RP_ST_ONCE=1: edit only before issue 1
                if os.environ.get(f'RP_ST_SET{_w}'): block+=[mov(_r,int(os.environ[f'RP_ST_SET{_w}'],0))]+[NOP]*6
                if os.environ.get(f'RP_ST_XOR{_w}'): block+=[lop3_xor_imm(_r,_r,int(os.environ[f'RP_ST_XOR{_w}'],0))]+[NOP]*6
                if os.environ.get(f'RP_ST_ADD{_w}'): block+=[iadd3_imm(_r,_r,int(os.environ[f'RP_ST_ADD{_w}'],0))]+[NOP]*6
            if os.environ.get('RP_ST_MOV') and (k==1 or os.environ.get('RP_ST_ONCE')!='1'):   # RP_ST_MOV=d:s,...: register moves on the fed-back state (word indices as RP_ST_SETn), in order
                _wr=(60,61,62,63,64,65,66,67,68,69,72,73)
                for _pr in os.environ['RP_ST_MOV'].split(','):
                    _d,_s=_pr.split(':'); block+=[(mov(_wr[int(_d)],0) if _s=='z' else movr(_wr[int(_d)],_wr[int(_s)]))]+[NOP]*6
                for _w in range(12):
                    if os.environ.get(f'RP_ST_OR{_w}'): block+=[lop3_or(_wr[_w],_wr[_w],int(os.environ[f'RP_ST_OR{_w}'],0))]+[NOP]*6
            if os.environ.get('RP_ST_DUMMY'):   # sphere stops: move the cursor (0x380 word 0 = block VA >> 7) from the stopped block (VA low word in R18) to the dummy unit at R40 + RP_ST_DUMMY (above every block), clear flag bit 25
                _dum=int(os.environ['RP_ST_DUMMY'],0)
                block+=[iadd3_imm(56,40,_dum+1),lop3_not(57,59),NOP,NOP,NOP,NOP,iadd3_rr(56,56,57),NOP,NOP,NOP,NOP,shf_r_u32(56,56,7),NOP,NOP,NOP,NOP,
                        iadd3_rr(60,60,56),lop3_and(61,61,~int(os.environ.get('RP_ST_CLR','0x02000000'),0) & 0xffffffff),NOP,NOP,NOP,NOP]   # RP_ST_CLR: flag bits of word 1 to clear (default bit 25)
            if os.environ.get('RP_BATCH')=='1': block+=[mov(126,0xffffffff),NOP,NOP,NOP,NOP,NOP]+nn_batch_rewrite([64,65,66,67,68,69,72,73],126,os.environ.get('RP_BATCH_ONLY','safe'))+[NOP]*6   # the NN kernel's leaf-batch rewrite, without the SM tests
            block+=[movr(24,60),movr(25,61),movr(26,62),movr(27,63)]                       # slot 0x100 <- 0x380 (Rc=Rd, Rb=Rd2)
        block+=[movr(28,64),movr(29,65),movr(30,66),movr(31,67),movr(32,68),movr(33,69),movr(34,72),movr(35,73)]   # 0x180 <- 0x3c0, 0x190 <- 0x3d0
        block+=[NOP]*6
        block+=verb+[waitsb(0x3f)]
        block+=[movr(60,22),movr(61,23),movr(62,20),movr(63,21),movr(64,10),movr(65,11),movr(66,12),movr(67,13),
                movr(68,14),movr(69,15),movr(72,16),movr(73,17),movr(59,18),NOP,NOP]   # R59 = this issue's hit word (a sphere stop's block VA low word)
        o=k*32
        _w2=(26,27) if os.environ.get('RP_W2')=='1' else (20,21)          # RP_W2=1: words 4-5 = the 0x300 load's second pair (R26:R27)
        if k and os.environ.get('CCTL_NOOUT1')=='1': block+=[waitsb(0x3f)]                  # bisection: no output stores for issues > 0
        elif os.environ.get('RP_WIDE')=='1':   # 16 words per issue: R18 R19 | 0x380 R22 R23 R20 R21 | 0x3c0 R10-13 | 0x3d0 R14-17 | 0x320 R24 R25 (OUT_STRIDE 64*K)
            o=k*64; block+=[stg32(94,18,o,waitall=True)]+[stg32(94,rg,o+4*(j+1)) for j,rg in enumerate((19,22,23,20,21,10,11,12,13,14,15,16,17,24,25))]+[waitsb(0x3f)]
        else: block+=[stg32(94,18,o,waitall=True),stg32(94,19,o+4),stg32(94,22,o+8),stg32(94,23,o+12),stg32(94,_w2[0],o+16),stg32(94,_w2[1],o+20),
                (stg32(94,53,o+24) if (_cctl and k==0) else stg32(94,24,o+24)),stg32(94,25,o+28),waitsb(0x3f)]
    if _cctl:   # restore the root (the runner's warm-up launch would otherwise leave the patch in place for the measured launch)
        block+=[mov(55,12),_stl(NOP,5),isetp_lt_u32(56,55,pd=2),_stl(NOP,13),pred(stg32(50,53,0),0x2),_stl(NOP,4),MEMBAR_ALL_GPU,waitsb(0x3f)]
    block+=[waitsb(0x3f),EXIT]
elif _mode == 'bit9_2level':
    # PROOF of the IN-KERNEL bit9 descent atomic step (no host rasterization). Per pixel:
    #   TTUGO #1 at the TLAS root with C23 bit9 (return NodeRef) -> R19 = child_id<<24|flags of the nearest
    #   entered BLAS-root child. Extract child_id WITHOUT a shift: mask -> child_id<<24, then IMAD.WIDE x 2^15
    #   puts child_id<<7 (= child_id*0x80) in the HIGH word. child node_off = CHILDBASE + child_id*0x80.
    #   TTUGO #2 at that BLAS child (C15 bit12, default C23 = triangle mode) -> R18=prim, R19=t. Store to out[gid].
    # This proves the SM can read bit9's child_id and re-issue at the child entirely on-GPU (the descent the host
    # rasterization currently does). Matches the host descent-PoC primary-child result (152/158). Records: [ox,oy].
    RW=int(os.environ.get('RW','256'))
    f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=int(os.environ.get('TMIN','0x3a83126f'),0)
    f_tmax=int(os.environ.get('TMAXBITS',str(0x42c80000)),0)            # far clip (env-overridable for the tmax sweep)
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _c15=0x50455428; _c15b12=_c15^(1<<12); _c23=0x50400428; _c23b9=_c23^(1<<9)
    _cbase=int(os.environ.get('CHILDBASE','0x40400'),0)                 # AS-rel base of BLAS root's children
    raw=open("mode_0xe_block.bin","rb").read(); verb=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)
        verb.append((lo,hi))
    def _ray(node_hi_tag=True):                                        # restore all clobbered TTU inputs
        s=[mov(18,f_m1),mov(19,f_tmin),movr(10,86),movr(11,87)]        # origin z, tmin, ox, oy
        s+=[mov(20,f_p1),mov(21,f_tmax),mov(12,0),mov(13,0)]           # dir
        s+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]                   # transform
        return s
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80), s2r_ctaid(81), mov(76,0), mov(77,0), waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76), iadd3_rr(80,78,80), NOP, NOP]      # gid -> R80
    entry+=[imad_wide(82,80,8,96)]                                     # rec addr = leafbuf + gid*8  ([ox,oy])
    entry+=[ldg32(86,82,0,wsb=0), ldg32(87,82,4,wsb=0), waitsb(0x1)]   # ox->R86, oy->R87
    # ---- TTUGO #1: TLAS root, C23 bit9 ----
    block =[iadd3_imm(24,40,0x700), (lop3_or(25,41,_ntag) if _ntag else movr(25,41)), mov(26,0),mov(27,0)]
    block+=[mov(14,0xff030207),mov(15,_c15),mov(22,0xff030407),mov(23,_c23b9),mov(16,0x00ff0000),mov(17,0)]
    block+=_ray(); block+=list(verb); block+=[waitsb(0x3f)]
    if os.environ.get('B9_DUMPROOT'):
        # DIAGNOSTIC: dump the ROOT bit9 TTUGO's full slot set (16B/gid): 0x300(R18),child_id(R19),0x380(R22),0x320(R24).
        block+=[imad_wide(90,80,16,100),NOP,NOP]
        block+=[stg32(90,18,0,waitall=True),stg32(90,19,4),stg32(90,22,8),stg32(90,24,12),EXIT]
    else:
        # ---- extract child_id -> child node_off (R71) ----
        block+=[lop3_and(70,19,0xff000000), NOP, NOP]                      # R70 = child_id<<24
        block+=[imad_wide(72,70,0x8000,76), NOP, NOP]                      # R73 = child_id<<7 = child_id*0x80 (high word)
        block+=[iadd3_imm(71,73,_cbase)]                                   # R71 = CHILDBASE + child_id*0x80
        # guard: on a MISS (R18==0xffffffff) child_id is garbage -> point at child 0 (valid complet the miss-ray also
        # misses) so TTUGO #2 never dereferences a garbage node. R18 (slot0x300 from #1) is still intact here.
        block+=[isetp_ne(18,0xffffffff), NOP, NOP]                         # P0 = hit
        block+=[pred(mov(71,_cbase),0x8), NOP, NOP]                        # @!P0: child_off = CHILDBASE (child 0)
        # ---- TTUGO #2: BLAS child, C15 bit12, default C23 (triangle) ----
        block+=[iadd3_rr(24,40,71), (lop3_or(25,41,_ntag) if _ntag else movr(25,41)), mov(26,0),mov(27,0)]
        block+=[mov(14,0xff030207),mov(15,_c15b12),mov(22,0xff030407),mov(23,_c23),mov(16,0x00ff0000),mov(17,0)]
        block+=_ray(); block+=list(verb); block+=[waitsb(0x3f)]
        # ---- store {prim,t} = R18:R19 ----
        block+=[imad_wide(90,80,8,100), NOP, NOP]
        block+=[stg32(90,18,0,waitall=True), stg32(90,19,4), EXIT]
elif _mode == 'bit9_march':
    # GAP-FREE in-kernel bit9 descent via CHILD-ENUMERATION tmin-march. Per pixel, ONE launch, NO host raster.
    # PROVEN mechanism: at an internal node, C23-bit9 TTUGO returns the NEAREST-BOX child; advancing the ray tmin
    # makes it return the NEXT child (child_id flips as tmin passes each child box). So we loop MARCHN steps with
    # tmin = T0 + m*STEP, enumerating all entered children in z-order; descend each child (leaf, C15 bit12) to get
    # its triangle {prim,t}; keep the GLOBAL min-t (real reg-reg ISETP.LT.U32). Redundant re-selection of the same
    # child across adjacent tmin steps is idempotent. This closes the nearest-box!=nearest-triangle sibling drops
    # that the single-descent bit9_trav leaves (152/158 -> gap-free). NOP-spaced dependent chains (RAW hazard).
    #   R84 best_t(+inf), R85 best_prim(miss), R66 root-hit-flag, R86 ox, R87 oy, R50 cand_t, R51 cand_prim,
    #   R70-R73 child decode, R40:R41 AS, R96:R97 leafbuf, R100:R101 out, R76:R77 zero.
    M=int(os.environ.get('MARCHN','40')); RW=int(os.environ.get('RW','256'))
    STEP=float(os.environ.get('STEP','0.003')); T0=float(os.environ.get('T0','0.0'))
    f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=int(os.environ.get('TMIN','0x3a83126f'),0); f_tmax=0x42c80000
    f_inf=0x7f800000
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _c15=0x50455428; _c15b12=_c15^(1<<12); _c23=0x50400428; _c23b9=_c23^(1<<9)
    _cbase=int(os.environ.get('CHILDBASE','0x40400'),0)
    _rootnode=int(os.environ.get('ROOTNODE','0x700'),0)      # AS-rel node fed to the root bit9 TTUGO
    def fbits(x): return struct.unpack('<I',struct.pack('<f',x))[0]
    raw=open("mode_0xe_block.bin","rb").read(); verb=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)
        verb.append((lo,hi))
    N4=[NOP]*4
    def _ray(tmin_bits):
        return [mov(18,f_m1),mov(19,tmin_bits),movr(10,86),movr(11,87),
                mov(20,f_p1),mov(21,f_tmax),mov(12,0),mov(13,0),mov(28,0),mov(30,0),mov(32,0),mov(34,0)]
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80), s2r_ctaid(81), mov(76,0), mov(77,0), waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76), iadd3_rr(80,78,80), NOP, NOP]
    entry+=[imad_wide(82,80,8,96)]
    entry+=[ldg32(86,82,0,wsb=0), ldg32(87,82,4,wsb=0), waitsb(0x1)]
    entry+=[mov(84,f_inf), mov(85,0xffffffff)]                          # best_t=+inf, best_prim=miss
    block=[]
    for m in range(M):
        tmin_m=fbits(T0 + m*STEP)
        # ---- ROOT bit9 TTUGO at tmin_m -> R19=child_id, R18=root hit(parent ref)/miss ----
        block+=[iadd3_imm(24,40,_rootnode),(lop3_or(25,41,_ntag) if _ntag else movr(25,41)),mov(26,0),mov(27,0)]
        block+=[mov(14,0xff030207),mov(15,_c15),mov(22,0xff030407),mov(23,_c23b9),mov(16,0x00ff0000),mov(17,0)]
        block+=_ray(tmin_m)+list(verb)+[waitsb(0x3f)]
        block+=[isetp_ne(18,0xffffffff)]+N4                            # P0 = root hit
        block+=[mov(66,0)]+[NOP]*2+[pred(mov(66,1),0x0)]+N4            # R66 = root-hit flag (1/0)
        block+=[lop3_and(70,19,0xff000000)]+N4                        # R70 = child_id<<24
        block+=[imad_wide(72,70,0x8000,76)]+N4                        # R73 = child_id*0x80 (high word)
        block+=[iadd3_imm(71,73,_cbase)]+N4                           # R71 = CHILDBASE + child_id*0x80
        block+=[pred(mov(71,_cbase),0x8)]+N4                          # @!P0 root-miss: guard to child 0 (valid)
        # ---- LEAF descent at child (C15 bit12, default C23, tmin=f_tmin -> true triangle t) ----
        block+=[iadd3_rr(24,40,71),(lop3_or(25,41,_ntag) if _ntag else movr(25,41)),mov(26,0),mov(27,0)]
        block+=[mov(14,0xff030207),mov(15,_c15b12),mov(22,0xff030407),mov(23,_c23),mov(16,0x00ff0000),mov(17,0)]
        block+=_ray(f_tmin)+list(verb)+[waitsb(0x3f)]
        # ---- cand = leaf {prim,t}; invalidate (cand_t=+inf) if leaf-miss OR root-miss ----
        block+=[movr(50,19),movr(51,18)]+N4                           # R50=cand_t, R51=cand_prim
        block+=[isetp_ne(18,0xffffffff)]+N4                           # P0 = leaf hit
        block+=[pred(mov(50,f_inf),0x8)]+N4                           # @!P0 leaf-miss -> cand_t=+inf
        block+=[isetp_ne(66,0)]+N4                                    # P0 = root hit (R66!=0)
        block+=[pred(mov(50,f_inf),0x8)]+N4                           # @!P0 root-miss -> cand_t=+inf
        # ---- global min-t record: @ (cand_t < best_t) best=cand ----
        _upred=0x7 if os.environ.get('B9M_UNCOND') else 0x0           # DEBUG: PT (unconditional) to isolate ISETP
        block+=[isetp_lt_u32_reg(50,84)]+N4                           # P0 = cand_t < best_t
        block+=[pred(movr(84,50),_upred),pred(movr(85,51),_upred)]+N4 # @P0 best_t=cand_t, best_prim=cand_prim
    block+=[imad_wide(90,80,8,100), NOP, NOP]
    if os.environ.get('B9M_RAW'):    # DEBUG: store the LAST step's raw cand {prim,t} (isolate leaf query vs min-t record)
        block+=[stg32(90,51,0,waitall=True), stg32(90,50,4), EXIT]
    else:
        block+=[stg32(90,85,0,waitall=True), stg32(90,84,4), EXIT]
elif _mode == 'band_descent':
    # WINDOWED FULL DESCENT (spatial banding via a swept [tmin,tmax] window). Per pixel, ONE launch, K bands:
    # each band does a FULL HW descent at the TLAS root with the ray clipped to [T0+k*W, T0+(k+1)*W]. The tmax
    # clip bounds the pending-node frontier so the HW short-stack cannot overflow within a band -> the drops that
    # a single unclipped full descent suffers on dense z-columns disappear. min-t across bands. This is the
    # multipass z-band, folded into ONE in-kernel launch. NOP-spaced dependent chains (RAW hazard).
    K=int(os.environ.get('KBANDS','16')); RW=int(os.environ.get('RW','256'))
    T0=float(os.environ.get('T0','0.0')); BW=float(os.environ.get('BANDW','0.1'))
    OV=float(os.environ.get('OVERLAP','0.0'))                          # band overlap (avoid boundary-straddle miss)
    f_m1=0xbf800000; f_p1=0x3f800000; f_inf=0x7f800000
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _c15=int(os.environ.get('C15',str(0x50455428)),0); _c23=0x50400428  # DEFAULT full-descent control (no bit9)
    _rootnode=int(os.environ.get('ROOTNODE','0x700'),0)
    def fbits(x): return struct.unpack('<I',struct.pack('<f',x))[0]
    raw=open("mode_0xe_block.bin","rb").read(); verb=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)
        verb.append((lo,hi))
    N4=[NOP]*4
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80), s2r_ctaid(81), mov(76,0), mov(77,0), waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76), iadd3_rr(80,78,80), NOP, NOP]
    entry+=[imad_wide(82,80,8,96)]
    entry+=[ldg32(86,82,0,wsb=0), ldg32(87,82,4,wsb=0), waitsb(0x1)]
    entry+=[mov(84,f_inf), mov(85,0xffffffff)]                          # best_t=+inf, best_prim=miss
    block=[]
    for k in range(K):
        tlo=fbits(T0 + k*BW - OV); thi=fbits(T0 + (k+1)*BW + OV)
        block+=[iadd3_imm(24,40,_rootnode),(lop3_or(25,41,_ntag) if _ntag else movr(25,41)),mov(26,0),mov(27,0)]
        block+=[mov(14,0xff030207),mov(15,_c15),mov(22,0xff030407),mov(23,_c23),mov(16,0x00ff0000),mov(17,0)]
        block+=[mov(18,f_m1),mov(19,tlo),movr(10,86),movr(11,87)]       # origin (ox,oy,-1), tmin=tlo
        block+=[mov(20,f_p1),mov(21,thi),mov(12,0),mov(13,0),mov(28,0),mov(30,0),mov(32,0),mov(34,0)]  # dir +z, tmax=thi
        block+=list(verb)+[waitsb(0x3f)]                               # full descent -> R18=prim, R19=t
        block+=[movr(50,19),movr(51,18)]+N4                            # cand_t=R19, cand_prim=R18
        block+=[isetp_ne(18,0xffffffff)]+N4                            # P0 = hit
        block+=[pred(mov(50,f_inf),0x8)]+N4                            # @!P0 miss -> cand_t=+inf
        block+=[isetp_lt_u32_reg(50,84)]+N4                            # P0 = cand_t < best_t
        block+=[pred(movr(84,50),0x0),pred(movr(85,51),0x0)]+N4        # @P0 keep the nearer hit
    block+=[imad_wide(90,80,8,100), NOP, NOP]
    block+=[stg32(90,85,0,waitall=True), stg32(90,84,4), EXIT]
elif _mode == 'bit9_trav':
    # FULL IN-KERNEL bit9 TRAVERSAL (nearest-child descent, multi-level, general trees). Per pixel, ONE launch:
    # start at BLAS root; UNROLL NLEV levels; per level: LDG node[0x1c] (=meta) -> leaf iff meta==0x7fffffff;
    # bit9 TTUGO (C15 bit12) -> at a LEAF the result is the triangle hit (proven), at an INTERNAL node R19 =
    # child_id. INTERNAL: next node_off = node_off + (meta + child_id)*0x80 (general child-offset decode, no
    # hardcoded base). LEAF: record {prim,t}, stay put (idempotent re-hit on later levels). MISS at internal ->
    # child_id:=0 (descend child 0, valid) so no garbage-node CU700. Registers: R66:R67 node_off(pair), R70 meta,
    # R84 best_t, R85 best_prim, R86 ox, R87 oy, R76:R77 zero, R40:R41 AS.
    NLEV=int(os.environ.get('NLEV','6')); RW=int(os.environ.get('RW','256'))
    f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=int(os.environ.get('TMIN','0x3a83126f'),0); f_tmax=0x42c80000
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _c15leaf=0x50455428^(1<<12)          # bottom-level start, C15 bit9 CLEAR = traverse to triangle (leaf mode)
    _c15int =_c15leaf|(1<<9)             # + C15 bit9 = return NodeRef at a BLAS INTERNAL node (child_id in slot1)
    _c23=0x50400428                       # C23 default (C23 bit9 only works at the TLAS level, NOT here)
    _root=int(os.environ.get('ROOTOFF','0x40380'),0)                   # AS-rel BLAS root complet
    raw=open("mode_0xe_block.bin","rb").read(); verb=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)
        verb.append((lo,hi))
    def _restore():                       # C15 defaults to LEAF mode; @P0(internal) overridden to _c15int below
        return [mov(14,0xff030207),mov(15,_c15leaf),mov(22,0xff030407),mov(23,_c23),mov(16,0x00ff0000),mov(17,0),
                mov(18,f_m1),mov(19,f_tmin),movr(10,86),movr(11,87),
                mov(20,f_p1),mov(21,f_tmax),mov(12,0),mov(13,0),mov(28,0),mov(30,0),mov(32,0),mov(34,0)]
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80), s2r_ctaid(81), mov(76,0), mov(77,0), waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76), iadd3_rr(80,78,80), NOP, NOP]
    entry+=[imad_wide(82,80,8,96)]                                     # rec addr = leafbuf + gid*8 ([ox,oy])
    entry+=[ldg32(86,82,0,wsb=0), ldg32(87,82,4,wsb=0), waitsb(0x1)]
    entry+=[mov(66,_root), mov(67,0), mov(84,0x7f800000), mov(85,0xffffffff)]   # node_off=BLAS root, best=inf/miss
    block=[]
    for lv in range(NLEV):
        # LDG meta = node[0x1c]  (R25=clean AS_high for the load). NOPs cover the iadd3/movr write latency so the
        # LDG reads a SETTLED address (else stale R24:R25 -> illegal-access CU700).
        block+=[iadd3_rr(24,40,66), movr(25,41), NOP, NOP, NOP]
        if os.environ.get('B9_NOLDG'): block+=[mov(70,1), NOP]        # DEBUG: skip LDG, hardcode meta=1 (internal)
        else: block+=[ldg32(70,24,0x1c,wsb=0), waitsb(0x1)]
        block+=[(lop3_or(25,41,_ntag) if _ntag else movr(25,41)), mov(26,0), mov(27,0)]   # R25=AS_hi|tag; R26:R27=0 (node ptr tail)
        block+=[isetp_ne(70,0x7fffffff), NOP, NOP]                    # P0 = internal (meta != leaf) -> C15 select
        block+=_restore()                                            # C15 = leaf mode by default
        block+=[pred(mov(15,_c15int),0x0), NOP, NOP]                 # @P0 internal: C15 bit9 (return NodeRef)
        block+=list(verb)+[waitsb(0x3f)]                             # TTUGO -> internal:slot1=child_id / leaf:R18=tri
        # child_id*0x80 (0 on miss) -> R73
        block+=[lop3_and(72,19,0xff000000), isetp_ne(18,0xffffffff), pred(mov(72,0),0x8), NOP]   # P0=hit; @!P0 child_id:=0
        block+=[imad_wide(62,72,0x8000,76), NOP, NOP]                 # R63 = child_id*0x80 (rd!=ra: no WIDE self-alias)
        # next_off = node_off + meta*0x80 + child_id*0x80
        block+=[imad_wide(64,70,0x80,66), NOP, NOP]                   # R64 = meta*0x80 + node_off
        block+=[iadd3_rr(64,64,63)]                                   # R64 = next node_off
        # advance node_off IF internal (meta != 0x7fffffff)
        block+=[isetp_ne(70,0x7fffffff), NOP]                         # P0 = internal
        block+=[pred(movr(66,64),0x0), NOP]                           # @P0: node_off = next (leaf stays)
        # record IF leaf-hit: cand = R18; @P0(internal) cand=miss; @(cand!=miss) best=cand,R19
        block+=[movr(68,18), pred(mov(68,0xffffffff),0x0), NOP]       # @P0 internal -> cand=miss
        block+=[isetp_ne(68,0xffffffff), NOP]                         # P0 = leaf-hit (cand is a real prim)
        block+=[pred(movr(85,68),0x0), pred(movr(84,19),0x0), NOP]    # @P0 record best_prim,best_t
    block+=[imad_wide(90,80,8,100), NOP, NOP]
    block+=[stg32(90,85,0,waitall=True), stg32(90,84,4), EXIT]
elif _mode == 'wavefront':
    # SINGLE-LAUNCH in-kernel software-stack loop (the driver-identical form). Per-pixel record
    # (RECSZ = 8 + MAXD*4 bytes): [ox f32, oy f32, node_off_0 u32, ..., node_off_{MAXD-1} u32]. Each thread:
    # build ray (ox,oy,-1)+z; UNROLLED loop d=0..MAXD-1 issuing a TTUGO (C15 bit12 = start at that BLAS complet)
    # at AS+node_off_d, tracking min-t; store {0x80000000|prim, t} to out[gid]. ONE launch, no per-depth I/O.
    # Persistent regs (survive the TTU block, which writes only R10/R14/R18/R22/R24/R28-R34):
    #   R80 gid, R82:R83 rec addr, R84 best_t, R85 best_prim, R86 ox, R87 oy, R88 -1.0, R96:R97 leafbuf, R40:R41 AS.
    MAXD=int(os.environ.get('MAXD','16')); RW=int(os.environ.get('RW','256')); RECSZ=8+MAXD*4
    f_m1=0xbf800000; f_p1=0x3f800000; f_tmin=int(os.environ.get('TMIN','0x3a83126f'),0); f_tmax=0x42c80000
    _ntag=int(os.environ.get('NODETAG','0x10000000'),0)
    _c15=int(os.environ.get('C15',str(0x50455428^(1<<12))),0)          # C15 bit12 = bottom-level start (default ON)
    raw=open("mode_0xe_block.bin","rb").read(); verb=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x3d1: lo=(lo & ~(0xf<<12))|(0x7<<12)          # TTUST predicate -> PT
        verb.append((lo,hi))
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]  # AS, out, leafbuf base
    entry+=[s2r_tid(80), s2r_ctaid(81), mov(76,0), mov(77,0), waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76), iadd3_rr(80,78,80), NOP, NOP]     # gid = ctaid*RW + tid -> R80
    entry+=[imad_wide(82,80,RECSZ,96)]                               # rec addr R82:R83 = leafbuf + gid*RECSZ
    entry+=[ldg32(86,82,0,wsb=0), ldg32(87,82,4,wsb=0), waitsb(0x1)] # ox->R86, oy->R87
    entry+=[mov(84,0x7f800000), mov(85,0xffffffff), mov(88,f_m1)]    # best_t=+inf, best_prim=miss, R88=-1.0
    block=[]
    for d in range(MAXD):
        block+=[ldg32(71,82,8+d*4,wsb=0), waitsb(0x1)]              # node_off_d -> R71
        block+=[iadd3_rr(24,40,71), (lop3_or(25,41,_ntag) if _ntag else movr(25,41)), mov(26,0),mov(27,0)]  # node
        block+=[mov(14,0xff030207),mov(15,_c15),mov(22,0xff030407),mov(23,0x50400428),mov(16,0x00ff0000),mov(17,0)]  # ctrl (C15 bit12)
        block+=[mov(18,f_m1),mov(19,f_tmin),movr(10,86),movr(11,87)] # origin z=-1, tmin, ox, oy
        block+=[mov(20,f_p1),mov(21,f_tmax),mov(12,0),mov(13,0)]     # dir +z, tmax
        block+=[mov(28,0),mov(30,0),mov(32,0),mov(34,0)]            # transform
        block+=list(verb)                                           # TTU block -> R18=hitword, R19=t
        block+=[waitsb(0x3f)]                                       # drain TTULD before reading R18/R19
        block+=[isetp_ne(18,0xffffffff)]                           # P0 = hit (R18 != miss)
        block+=[pred(mov(19,0x7f800000),0x8)]                      # @!P0: t=+inf (miss can't beat best)
        block+=[NOP,NOP]
        block+=[ffma(70,19,88,84)]                                 # R70 = R84 - R19 = best_t - t (R88=-1.0)
        block+=[NOP,NOP]
        block+=[lop3_p0_and(70,0x80000000)]                       # P0 = (R70<0) = (best_t < t) = don't-update
        block+=[pred(movr(84,19),0x8), pred(movr(85,18),0x8)]     # @!P0: best_t=t, best_prim=hitword
        block+=[NOP,NOP]
    block+=[imad_wide(90,80,8,100), NOP, NOP]                       # out addr = out + gid*8
    block+=[stg32(90,85,0,waitall=True), stg32(90,84,4), EXIT]     # store {prim, t}
elif _mode in ('optix_mttu', 'fn4_mttu'):
    # OptiX traversal_mttu (MFUSE 0x11) TTU block + the CAPTURED OptiX regfile (R0-R99 at TTUOPEN).
    # Node R18:R19 = AS|0xa0c (HIGH-VA-NATIVE: tag in low 12 bits, address = page-aligned AS base).
    # Run with the OptiX AS (copy as_TLAS_optix -> as_TLAS.bin). control word R31=0x5a0e1bca (from regfile).
    rf=open("optix_regfile.bin","rb").read(); u=list(struct.unpack_from("<100I",rf,0))
    entry=[ldcR1(),fralloc()]
    for r in range(2,100): entry.append(mov(r,int(os.environ.get(f'R{r}',str(u[r])),0)))  # feed R2..R99 (override via env)
    entry+=[ldc64_wait(40,0x380),ldc64(100,0x388)]+[NOP]*4
    entry+=[lop3_or(18,40,int(os.environ.get('NODETAG','0xa0c'),0)), movr(19,41)]            # node R18:R19=AS|tag
    if os.environ.get("FN4_SEED_R6_LOW"):
        entry.append(mov(6,int(os.environ["FN4_SEED_R6_LOW"],0)))
    if os.environ.get("FN4_SEED_R7_AS_HI"):
        entry.append(movr(7,41))
    if os.environ.get("FN4_SLOT200_AS"):
        entry+=[movr(54,18), movr(55,19)]
    if os.environ.get("FN4_SLOT200_AS_TO_R34"):
        entry+=[movr(34,18), movr(35,19)]
    if os.environ.get("FN4_SET_P0"):
        p0=os.environ["FN4_SET_P0"].lower()
        if p0 not in ("true","false","1","0"):
            raise SystemExit("FN4_SET_P0 must be true/false")
        entry.append(mov(0,0 if p0 in ("true","1") else 1))
        entry.append(isetp_true())
    raw=open("fn4_live_ttu_block.bin" if _mode == 'fn4_mttu' else "optix_mttu_block.bin","rb").read()
    def mttu_block(pred_mode_override=None):
        out=[]
        for i in range(0,len(raw),16):
            lo,hi=struct.unpack_from("<QQ",raw,i)
            if (lo&0xfff)==0x3d1:
                pred_mode=pred_mode_override or os.environ.get("TTUST_PRED_MODE")
                pred=(lo>>12)&0xf
                if pred_mode:
                    if pred_mode not in ("first","reentry"):
                        raise SystemExit("TTUST_PRED_MODE must be first or reentry")
                    if pred==0x0:      # @P0
                        pred=0xf if pred_mode=="first" else 0x7
                    elif pred==0x8:    # @!P0
                        pred=0x7 if pred_mode=="first" else 0xf
                    lo=(lo & ~(0xf<<12))|(pred<<12)
                else:
                    lo=(lo & ~(0xf<<12))|(0x7<<12)   # historical default: force TTUST predicate -> PT
                keep_slots=os.environ.get("TTUST_KEEP_SLOTS")
                if keep_slots:
                    slot=(lo>>40)&0xffff
                    keep={int(x,0) for x in keep_slots.split(',') if x}
                    if slot not in keep:
                        lo=(lo & ~(0xf<<12))|(0xf<<12)  # @!PT: disabled
            out.append((lo,hi))
        return out
    if _mode == 'fn4_mttu' and os.environ.get("FN4_PASS_COUNT"):
        pass_count=int(os.environ["FN4_PASS_COUNT"],0)
        if pass_count < 1:
            raise SystemExit("FN4_PASS_COUNT must be >= 1")
        block=mttu_block("first")
        for _ in range(pass_count - 1):
            block+=mttu_block("reentry")
    elif _mode == 'fn4_mttu' and os.environ.get("FN4_TWO_PASS"):
        block=mttu_block("first")+mttu_block("reentry")
    else:
        block=mttu_block()
    if _mode == 'fn4_mttu' and os.environ.get("FN4_PRELOOP"):
        prefix_path=os.environ.get("FN4_PRELOOP_BIN","fn4_read_20260603_165917/fn_code_0x79ed4784c1e0.bin")
        prefix_raw=open(prefix_path,"rb").read()
        # Archive starts at TTUOPEN-0x500. Prepend TTUOPEN-0x4c0..-0x10;
        # PC-relative branches/BSSY targets stay valid because the whole
        # contiguous window is copied.
        prefix_start=int(os.environ.get("FN4_PRELOOP_START","0x40"),0)
        prefix_end=int(os.environ.get("FN4_PRELOOP_END","0x500"),0)
        if prefix_start < 0 or prefix_end > len(prefix_raw) or prefix_start >= prefix_end:
            raise SystemExit("bad FN4_PRELOOP_START/FN4_PRELOOP_END")
        if prefix_start % 16 or prefix_end % 16:
            raise SystemExit("FN4_PRELOOP_START/FN4_PRELOOP_END must be 16-byte aligned")
        prefix_nops={int(x,0) for x in os.environ.get("FN4_PRELOOP_NOP_OFFS","").split(",") if x}
        prefix=[]
        for i in range(prefix_start,prefix_end,16):
            prefix.append(NOP if i in prefix_nops else struct.unpack_from("<QQ",prefix_raw,i))
        block=prefix if os.environ.get("FN4_PREFIX_ONLY") else prefix+block
    if os.environ.get("EXTRA_TTUSTS"):
        extra=[]
        for spec in os.environ["EXTRA_TTUSTS"].split(","):
            if not spec:
                continue
            parts=spec.split(":")
            if len(parts)!=3:
                raise SystemExit("EXTRA_TTUSTS entries must be slot:rb:rc")
            extra.append(ttust(int(parts[0],0), int(parts[1],0), int(parts[2],0)))
        if extra:
            go_idx=next((i for i,(lo,_) in enumerate(block) if (lo&0xfff)==0x3d3), None)
            if go_idx is None:
                raise SystemExit("no TTUGO found for EXTRA_TTUSTS insertion")
            block=block[:go_idx]+extra+block[go_idx:]
elif _mode == 'trav_mttu_full':
    # Splice the ENTIRE self-contained OptiX traversal_mttu device function (4248 instrs, single RET@instr4238).
    # ABI (from static RE): ray R10-R17 (origin xyz=R10/11/12, dir xyz=R14/15/16, tmin=R13, tmax=R17),
    # AS NodeRef R18:R19 = AS|tag, LMEM scratch base R8, ray flags R20 / cull mask R21. Self-contained: no
    # external CALLs; PC-relative BRAs survive relocation as a unit. Replace the single RET (op 0x950) with NOP
    # so execution falls through to the output-capture tail. Stack via ldcR1/fralloc (reads c[0x0][0x37c]).
    RW=int(os.environ.get('RW','256')); _tag=int(os.environ.get('NODETAG','0xc'),0)
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]  # R40:AS R100:out R96:rays
    entry+=[s2r_tid(80),s2r_ctaid(81),mov(76,0),mov(77,0),waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76),iadd3_rr(80,78,80),NOP,NOP]                            # gid -> R80
    entry+=[imad_wide(82,80,32,96)]                                                       # rec addr = rays + gid*32
    entry+=[ldg32(10,82,0,wsb=0),ldg32(11,82,4,wsb=0),ldg32(12,82,8,wsb=0),               # origin xyz -> R10/11/12
            ldg32(14,82,12,wsb=0),ldg32(15,82,16,wsb=0),ldg32(16,82,20,wsb=0),            # dir xyz -> R14/15/16
            ldg32(13,82,24,wsb=0),ldg32(17,82,28,wsb=0),waitsb(0x1)]                      # tmin->R13 tmax->R17
    entry+=[lop3_or(18,40,_tag), movr(19,41)]                                             # R18:R19 = AS | tag (NodeRef)
    entry+=[mov(8,int(os.environ.get('R8','0'),0)),mov(20,int(os.environ.get('R20','0'),0)),
            mov(21,int(os.environ.get('R21','0xff'),0))]                                  # LMEM base, ray flags, cull mask
    raw=open("/tmp/traversal_mttu.bin","rb").read()
    block=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i)
        if (lo&0xfff)==0x950: block.append(NOP); continue      # RET -> NOP: fall through to tail
        if (lo&0xfff)==0x918: continue                          # drop trailing NOP padding
        block.append((lo,hi))
elif _mode == 'vk_traversal':
    # Splice the Vulkan driver's REAL traversal_ttu_cluster (the drop-free proceed-loop: 1 mode-0xf box-op
    # re-driven while the register-resident short-stack 0x180/0x190<->0x3c0/0x3d0 is non-empty).
    # ABI (RE'd): ray R10-R17 (origin R10/11/12, dir R14/15/16, tmin R13, tmax R17), AS-root descriptor R18:R19,
    # root-tag/flags R31, per-thread base R0:R1 (R1 from ldcR1), short-stack sentinel R46-R53=0.
    # RET (instr 400) -> fall-through to our epilogue; drop trap padding (401+); UFT leaf CALLs (op 0x343 @232,344)
    # -> NOP for the FIRST box-descent test (no triangle_fetch yet). coreParams (c[0x3]) set by runner VK_COREPARAMS.
    RW=int(os.environ.get('RW','256')); _tag=int(os.environ.get('NODETAG','0x0'),0)
    _skipcall=os.environ.get('VK_SKIP_LEAFCALL','1')=='1'
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80),s2r_ctaid(81),mov(76,0),mov(77,0),waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76),iadd3_rr(80,78,80),NOP,NOP]
    entry+=[imad_wide(82,80,32,96)]                                                       # rec = rays + gid*32
    entry+=[ldg32(10,82,0,wsb=0),ldg32(11,82,4,wsb=0),ldg32(12,82,8,wsb=0),
            ldg32(14,82,12,wsb=0),ldg32(15,82,16,wsb=0),ldg32(16,82,20,wsb=0),
            ldg32(13,82,24,wsb=0),ldg32(17,82,28,wsb=0),waitsb(0x1)]
    entry+=[lop3_or(18,40,_tag),movr(19,41)]                                              # R18:R19 = AS-root descriptor (= tlas|tag)
    entry+=[mov(31,int(os.environ.get('R31','0x0'),0))]                                   # root tag / ray flags
    entry+=[mov(r,0) for r in (46,47,48,49,50,51,52,53)]                                  # short-stack sentinel (empty)
    entry+=[mov(0,0)]                                                                     # R0 (R1 = stack ptr from ldcR1)
    # VK_CAP: instrumentation. 'in' = truncate before the first TTUGO (instr 72) to capture the box-op INPUTS
    # (ctrl/root-NodeRef the descent will use); 'out' = truncate after the box-op TTULDs (instr 79) to capture
    # its OUTPUTS (0x300 hit/next-NodeRef, 0x380 children, 0x3c0/0x3d0 stack state, tag). Reveals where descent stalls.
    _cap=os.environ.get('VK_CAP'); _cap_trunc={'in':62,'out':79}.get(_cap)   # 'in' before TTUOPEN(62) to avoid open-macro
    # VK_CTRL_FIX: the traversal computes the box-op ctrl word (slot 0x0 = R2:R3) from inputs that are 0 in our
    # standalone splice -> R2=0x00030207 (cull mask 0x00 = cull everything -> miss). Force R2:R3 to mode-0xe's
    # known-good ctrl (0xff030207:0x50455428) at instr 58 (MOV R2,R55) and 56 (LOP R3,R54,..) -- both single
    # instrs right before the TTUOPEN; ctrl is loop-invariant so this is safe every iteration.
    _ctrlfix=os.environ.get('VK_CTRL_FIX')=='1'
    _c14=int(os.environ.get('C14','0xff030207'),0); _c15=int(os.environ.get('C15','0x50455428'),0)
    # VK_RELOC (default ON): apply the coreParams relocations the .rela.text carries. The cubin's LDC/LDCU have
    # offset word=0; the reloc patches each to coreParams+{0x34,0x48,0x58,0x64}. Without this the traversal reads
    # c[0x3][0] (garbage) instead of the BVH descriptors -> box-op finds nothing. Offset field = lo[40:54] (word).
    _vkreloc={1:0x34,185:0x64,203:0x48,204:0x58,290:0x64,293:0x48,302:0x34,306:0x58} if os.environ.get('VK_RELOC','1')!='0' else {}
    raw=open("/tmp/vk_traversal_cluster.bin","rb").read(); block=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i); o=lo&0xfff; idx=i//16
        if _cap_trunc is not None and idx>=_cap_trunc: break     # truncate here for capture
        if idx in _vkreloc: lo=(lo & ~(0x3fff<<40))|(((_vkreloc[idx]>>2)&0x3fff)<<40)  # apply coreParams reloc
        # VK_UNPRED: the node TTUSTs are predicated (0x100 @!P0 / 0x200 @P0) so only one slot gets the node;
        # mode-0xe feeds BOTH slots. Force these TTUSTs (+ the stack ones) to @PT so the node lands unconditionally.
        if os.environ.get('VK_UNPRED')=='1' and (lo&0xfff)==0x3d1 and ((lo>>40)&0xffff) in (0x100,0x200,0x180,0x190):
            lo=(lo & ~(0xf<<12))|(0x7<<12)
        if idx>400: continue                                    # drop RET-trap padding
        if _ctrlfix and idx==58: block.append(mov(2,_c14)); continue   # slot0x0 ctrl R2 = C14 (cull mask 0xff)
        if _ctrlfix and idx==56: block.append(mov(3,_c15)); continue   # slot0x0 ctrl R3 = C15 (opaque)
        if _ctrlfix and idx==57: block.append(mov(6,int(os.environ.get('C22','0xff030407'),0))); continue  # slot0x80 ctrl2 R6
        if _ctrlfix and idx==59: block.append(mov(7,int(os.environ.get('C23','0x50400428'),0))); continue  # slot0x80 ctrl2 R7
        # VK_NODE_FIX: slot0x0 Rb (R8:R9) = "current NodeRef" reads 0 in our splice (PRMT of a 0 live-in).
        # Force it to the root NodeRef R24:R25 (which slot 0x100/0x200 also holds) at instr 60/61.
        if os.environ.get('VK_NODE_FIX')=='1' and idx==60: block.append(movr(8,24)); continue
        if os.environ.get('VK_NODE_FIX')=='1' and idx==61: block.append(movr(9,25)); continue
        if idx==400 and o==0x950: block.append(NOP); continue   # RET -> NOP -> fall through to epilogue
        if o==0x343 and _skipcall: block.append(NOP); continue  # UFT leaf CALL -> skip (box-only first test)
        block.append((lo,hi))
elif _mode == 'vk_mttu':
    # Splice cubin_01's traversal_mttu (mode-0x11, 2384 instrs): the ALL-IN-ONE instance+BLAS traversal with
    # object-space-ray slots 0xc0/0xd0 -> descends standalone (no preceding instance step, unlike mode-0xf).
    # box-op TTUOPEN@254/TTUGO@266, RET@2370, UFT CALLs(0x343)@1722,2046. coreParams offsets {0x34,0x48,0x58,0x64,0x6c}.
    RW=int(os.environ.get('RW','256')); _tag=int(os.environ.get('NODETAG','0x0'),0)
    entry=[ldcR1(),fralloc(),ldc64_wait(40,0x380),ldc64(100,0x388),ldc64_b3(96,0x138)]
    entry+=[s2r_tid(80),s2r_ctaid(81),mov(76,0),mov(77,0),waitsb(0x9)]
    entry+=[imad_wide(78,81,RW,76),iadd3_rr(80,78,80),NOP,NOP]
    entry+=[imad_wide(82,80,32,96)]
    entry+=[ldg32(10,82,0,wsb=0),ldg32(11,82,4,wsb=0),ldg32(12,82,8,wsb=0),
            ldg32(14,82,12,wsb=0),ldg32(15,82,16,wsb=0),ldg32(16,82,20,wsb=0),
            ldg32(13,82,24,wsb=0),ldg32(17,82,28,wsb=0),waitsb(0x1)]
    entry+=[lop3_or(18,40,_tag),movr(19,41)]                                              # R18:R19 = AS-root descriptor
    entry+=[mov(31,int(os.environ.get('R31','0x0'),0))]
    entry+=[mov(r,0) for r in (46,47,48,49,50,51,52,53)]                                  # short-stack sentinel
    entry+=[mov(0,0)]
    _cap=os.environ.get('VK_CAP'); _cap_trunc={'in':254,'out':273}.get(_cap)              # box-op window
    _vkreloc={9:0x6c,178:0x34,1677:0x64,1696:0x48,1697:0x58,1990:0x64,1993:0x48,2002:0x34,2004:0x58,2361:0x6c} if os.environ.get('VK_RELOC','1')!='0' else {}
    _skipcall=os.environ.get('VK_SKIP_LEAFCALL','1')=='1'
    raw=open("/tmp/vk_mttu.bin","rb").read(); block=[]
    for i in range(0,len(raw),16):
        lo,hi=struct.unpack_from("<QQ",raw,i); o=lo&0xfff; idx=i//16
        if _cap_trunc is not None and idx>=_cap_trunc: break
        if idx>2370: continue
        if idx in _vkreloc: lo=(lo & ~(0x3fff<<40))|(((_vkreloc[idx]>>2)&0x3fff)<<40)
        if idx==2370 and o==0x950: block.append(NOP); continue                            # RET -> fall through
        if o==0x343 and _skipcall: block.append(NOP); continue                            # UFT leaf CALL -> skip
        block.append((lo,hi))
else:
    raise SystemExit(f"bad MODE={_mode!r}; use minimal/formula_dump/helper/helper_dump/trav_min/trav_full/mode_0xe/optix_mttu/fn4_mttu/trav_mttu_full/vk_traversal/vk_mttu")

def _envint(name, default=None):
    v=os.environ.get(name)
    return default if v is None else int(v,0)

def _mutate_ttuopen(insns):
    """Optional TTUOPEN patch point for resource/open-mode sweeps."""
    if not any(k in os.environ for k in (
        "TTUOPEN_LO_XOR","TTUOPEN_HI_XOR","TTUOPEN_LO_OR","TTUOPEN_HI_OR",
        "TTUOPEN_LO_AND","TTUOPEN_HI_AND","TTUOPEN_LO_SET","TTUOPEN_HI_SET")):
        return insns
    idxs=[i for i,(lo,_) in enumerate(insns) if (lo&0xfff)==0x3d0]
    if not idxs:
        raise SystemExit("TTUOPEN mutation requested but no TTUOPEN found in block")
    out=list(insns)
    target=_envint("TTUOPEN_INDEX",0)
    if target < 0 or target >= len(idxs):
        raise SystemExit(f"TTUOPEN_INDEX={target} out of range; found {len(idxs)} TTUOPEN insns")
    i=idxs[target]
    lo,hi=out[i]
    if "TTUOPEN_LO_SET" in os.environ: lo=_envint("TTUOPEN_LO_SET")
    if "TTUOPEN_HI_SET" in os.environ: hi=_envint("TTUOPEN_HI_SET")
    lo &= _envint("TTUOPEN_LO_AND",0xffffffffffffffff)
    hi &= _envint("TTUOPEN_HI_AND",0xffffffffffffffff)
    lo |= _envint("TTUOPEN_LO_OR",0)
    hi |= _envint("TTUOPEN_HI_OR",0)
    lo ^= _envint("TTUOPEN_LO_XOR",0)
    hi ^= _envint("TTUOPEN_HI_XOR",0)
    out[i]=(lo & 0xffffffffffffffff, hi & 0xffffffffffffffff)
    print(f"TTUOPEN[{target}] patch: {insns[i][0]:016x}/{insns[i][1]:016x} -> {out[i][0]:016x}/{out[i][1]:016x}")
    return out

block=_mutate_ttuopen(block)

if _mode == 'fn4_mttu' and os.environ.get("FN4_POSTPREFIX_MOVS"):
    fixes=[]
    for spec in os.environ["FN4_POSTPREFIX_MOVS"].split(","):
        if not spec:
            continue
        r_s,v_s=spec.split(":",1)
        fixes.append(mov(int(r_s,0),int(v_s,0)))
    open_idx=next((i for i,(lo,_) in enumerate(block) if (lo&0xfff)==0x3d0), None)
    if open_idx is None:
        raise SystemExit("FN4_POSTPREFIX_MOVS requested but no TTUOPEN found")
    block=block[:open_idx]+fixes+block[open_idx:]

if _mode == 'fn4_mttu' and os.environ.get("FN4_PRECAP"):
    cap_base=int(os.environ.get("FN4_PRECAP_OFF","0x80"),0)
    cap_regs=[12,78,6,14,58,60,62,68,54,34,52,70,38,66]
    cap=[ldc64_wait(100,0x388)]
    for j,r in enumerate(cap_regs):
        cap.append(stg(100,r,cap_base+8*j,waitall=(j==0)))
    open_idx=next((i for i,(lo,_) in enumerate(block) if (lo&0xfff)==0x3d0), None)
    if open_idx is None:
        raise SystemExit("FN4_PRECAP requested but no TTUOPEN found")
    block=block[:open_idx]+cap+block[open_idx:]

_warpspec=os.environ.get('WARPSPEC')
if _warpspec:
    # TRUE WARP SPECIALIZATION: route warps by warp-id (bit5 of tid). P0 = (tid & 0x20)!=0 = CONSUMER.
    #   producer warps (P0 false, @!P0): run the TTU traversal block on the RT unit.
    #   consumer warps (P0 true,  @P0 ): run the heavy-FORCE FFMA chain on the SM, store result to 0x100.
    # All lanes of a warp share bit5(tid) -> warp-uniform predicate -> no intra-warp divergence (no BRA/BSSY).
    _wn=int(_warpspec) if _warpspec.isdigit() else 160
    _wr=int(os.environ.get('WS_REG','90'))   # warp-test scratch reg (R90: free in mode_0xe AND knn trav_full)
    entry = entry + [s2r_tid(_wr), lop3_p0_and(_wr,0x20)]
    if os.environ.get('WS_NOTTU'): block = []                            # force-only baseline (producers idle)
    block = [pred(b,0x8) for b in block]                                  # TTU @!P0 (producers)
    _ws_phys=os.environ.get('WS_PHYS'); _ws_exp=os.environ.get('WS_EXP')
    if _ws_phys:
        # FULL cellPhysics consumer: per band (NB, ILP) x per cell (NCELL): evolve state, compute planck
        # (TWO MUFU.RCP divides + exp), G-quadrature exps, accumulate. Mirrors rmcm constants. Verifiable.
        import struct as _st
        def fb(x): return _st.unpack("<I",_st.pack("<f",x))[0]
        NB=int(os.environ.get('WS_NB','4')); NCELL=int(_ws_phys); Gq=4
        LAM0,DLAM=2.0,0.5; C1v,C2v=1.191042e8,1.4387752e4; LOG2E=1.4426950408889634
        KMUL=[0.15,0.55,1.6,4.2]
        def kbase(b): return 8.0+3.0*float((b*2654435761)>>28 & 7)
        lam=[LAM0+DLAM*b for b in range(NB)]; lam5=[l**5 for l in lam]; kk=[-kbase(b)*LOG2E for b in range(NB)]
        # shared const regs
        Rlog2e,Rneg,Rc,Rn1,RC1,RC2,R200,R300,Rkg = 40,41,42,43,44,45,46,47,38
        seed=[mov(Rlog2e,fb(LOG2E)),mov(Rneg,fb(-LOG2E)),mov(Rc,fb(0.01)),mov(Rn1,fb(-1.0)),
              mov(RC1,fb(C1v)),mov(RC2,fb(C2v)),mov(R200,fb(200.0)),mov(R300,fb(300.0))]
        # per-band banks: base=48+b*8 -> L(base),x(base+1),lamb(base+2),lam5b(base+3),kkb(base+4),t1(base+5),t2(base+6),T(base+7)
        def L(b):return 48+b*8
        def X(b):return 49+b*8
        def LAMb(b):return 50+b*8
        def L5b(b):return 51+b*8
        def KKb(b):return 52+b*8
        def T1(b):return 53+b*8
        def T2(b):return 54+b*8
        def TT(b):return 55+b*8
        for b in range(NB):
            seed+=[mov(L(b),0),mov(X(b),fb(0.5)),mov(LAMb(b),fb(lam[b])),mov(L5b(b),fb(lam5[b])),mov(KKb(b),fb(kk[b]))]
        fblk=list(seed)
        for _ in range(NCELL):
            # state x = e^-x + c  (ffma arg=x*-log2e; ex2; fadd +c)
            fblk+=[ffma(T1(b),X(b),Rneg,0xff) for b in range(NB)]
            fblk+=[mufu_ex2(X(b),T1(b)) for b in range(NB)]
            fblk+=[fadd(X(b),Rc,X(b)) for b in range(NB)]
            # T = 200*x + 300
            fblk+=[ffma(TT(b),X(b),R200,R300) for b in range(NB)]
            # planck: inv1 = 1/(lam*T); a=C2*inv1; e=exp(a); d=e-1; inv2=1/(lam5*d); B=C1*inv2  (B->T2)
            fblk+=[ffma(T1(b),LAMb(b),TT(b),0xff) for b in range(NB)]
            fblk+=[mufu_rcp(T1(b),T1(b)) for b in range(NB)]
            fblk+=[ffma(T1(b),RC2,T1(b),0xff) for b in range(NB)]          # a=C2*inv1
            fblk+=[ffma(T1(b),Rlog2e,T1(b),0xff) for b in range(NB)]        # log2e*a
            fblk+=[mufu_ex2(T1(b),T1(b)) for b in range(NB)]                # e=exp(a)
            fblk+=[fadd(T1(b),Rn1,T1(b)) for b in range(NB)]                # d=e-1
            fblk+=[ffma(T2(b),L5b(b),T1(b),0xff) for b in range(NB)]        # lam5*d
            fblk+=[mufu_rcp(T2(b),T2(b)) for b in range(NB)]
            fblk+=[ffma(T2(b),RC1,T2(b),0xff) for b in range(NB)]           # B=C1*inv2
            # quadrature G: t=exp(-k0*KMUL_g*x); L += t*B
            for g in range(Gq):
                fblk+=[mov(Rkg,fb(KMUL[g]))]
                fblk+=[ffma(T1(b),X(b),KKb(b),0xff) for b in range(NB)]     # x*(-k0*log2e)
                fblk+=[ffma(T1(b),T1(b),Rkg,0xff) for b in range(NB)]       # *KMUL_g -> arg*log2e
                fblk+=[mufu_ex2(T1(b),T1(b)) for b in range(NB)]            # t=exp(-k0*KMUL*x)
                fblk+=[ffma(L(b),T1(b),T2(b),L(b)) for b in range(NB)]      # L += t*B
        fblk+=[ldc64(100,0x388), stg(100,L(0),0x100)]                       # store L_0 -> u[64]
        print("WARPSPEC: producer=TTU(@!P0) | consumer=FULL cellPhysics NB=%d NCELL=%d G=%d (planck 2xRCP + %d exps/cell/band, @P0) -> u[64]"%(NB,NCELL,Gq,2+Gq))
    elif _ws_exp:
        # EXP-HEAVY consumer = the REAL RMCM physics cost (expf-dominated). K INDEPENDENT accumulators
        # (like the G independent k-distribution quadrature exps) hide the fixed FFMA/MUFU latency with ILP
        # -> VALUE-CORRECT (no read-stale hazard) and no scoreboard surgery. Per round, per accumulator:
        #   arg = x*(-log2e); x = 2^arg = e^(-x); x = x + c.   (recurrence x <- e^-x + c, verifiable on CPU)
        _ne=int(_ws_exp); K=int(os.environ.get('WS_EXP_K','8'))
        accs=[60,62,64,66,68,70,72,74][:K]; tmps=[a+1 for a in accs]
        rounds=max(1,_ne//K)
        fblk = [mov(58,0xbfb8aa3b), mov(59,0x3c23d70a)]                      # R58=-log2(e), R59=c=0.01
        fblk += [mov(a,0x3f000000) for a in accs]                           # x_k = 0.5
        for _ in range(rounds):
            fblk += [ffma(tmps[k],accs[k],58,0xff) for k in range(K)]       # arg_k = x_k*-log2e
            fblk += [mufu_ex2(accs[k],tmps[k]) for k in range(K)]           # x_k = 2^arg_k = e^-x_k
            fblk += [fadd(accs[k],59,accs[k]) for k in range(K)]            # x_k = c + x_k
        fblk += [ldc64(100,0x388), stg(100,accs[0],0x100)]                  # store x_0 -> u[64]
        print("WARPSPEC: producer=TTU(@!P0) | consumer=%dx%d=%d exp units (K=%d indep accums, @P0) -> u[64]"%(rounds,K,rounds*K,K))
    else:
        fblk  = [mov(50,0x3f400000), mov(51,0x3f800001), mov(52,0x3dcccccd)]  # seed force chain
        fblk += [ffma(50,50,51,52) for _ in range(_wn)]                       # the heavy force FMA
        fblk += [ldc64(100,0x388), stg(100,50,0x100)]                         # consumers publish R50 -> u[64]
        print("WARPSPEC: producer warps=TTU(@!P0) | consumer warps=%d FFMA force(@P0) -> u[64]"%_wn)
    block = block + [pred(x,0x0) for x in fblk]                           # consumer @P0
ENTRY=b"".join(struct.pack("<QQ",lo,hi) for lo,hi in entry)
if os.environ.get("ENTRY_DUMP"): open(os.environ["ENTRY_DUMP"],"wb").write(ENTRY)   # debug: raw entry stream for nvdisasm -b SM120
BLOCK=b"".join(struct.pack("<QQ",lo,hi) for lo,hi in block)
# tail: out=param1. In normal modes, store the 3 result pairs
# (slots 0x340/0x350/0x360). In helper_dump, store pre-TTU helper live-outs.
# the tail reloads the out base; raycast_fk LOWREG keeps it in R2:3 (T_OUT), every other mode uses R100:101
tail=[ldc64(T_OUT if (_mode=='raycast_fk' and 'T_OUT' in dir()) else 100,0x388)]+[NOP]*4
if os.environ.get('CAPREGS'):
    # explicit register list -> u[i] = R(list[i]) at 4-byte spacing (clean capture)
    regs=[int(x,0) for x in os.environ['CAPREGS'].split(',')]
    res=[(r,8*i) for i,r in enumerate(regs)]   # 8-byte spacing (stg is 64-bit) -> u[2*i]=reg
elif os.environ.get('DUMP_REGS'):
    # full-descent mode: dump R0..R(2n-2) (even regs = low words of result pairs) to find the return values
    n=int(os.environ.get('DUMP_REGS','24'),0); n = n if n>1 else 24
    res=[(2*r,8*r) for r in range(0,n)]
elif _mode in ('helper_dump', 'formula_dump'):
    if _mode == 'helper_dump':
        res=[(2,0),(20,8),(8,16),(22,24),(10,32),(24,40),(12,48),(26,56),(14,64),(28,72),(16,80),(30,88)]
    else:
        res=[(2,0),(8,8),(10,16),(12,24),(14,32),(16,40)]
elif _mode == 'mode_0xe':
    # mode-0xe TTULD result regs: R18<-slot0x300(hit/descend), R22<-0x380(status), R24<-0x320, R10<-0x3c0, R14<-0x3d0
    res=[(18,0),(22,8),(24,16),(10,24),(14,32)]
    if os.environ.get('EXTRA_LD'):  # capture the inserted extra-slot regs R44,R46,... -> u[20],u[24],...
        _ns=len(os.environ.get('EXTRA_SLOTS','0x310').split(','))
        res += [(44+2*i, 40+8*i) for i in range(_ns)]
elif _mode in ('mode_0xe_iter', 'march_rt', 'wavefront', 'bit9_2level', 'bit9_trav', 'allhits', 'resume_probe', 'kbuf_resume', 'dual_probe', 'fetch_probe'):
    res=[]   # these modes store results per-iteration inside the block (EXIT is inside the block)
elif _mode == 'optix_mttu':
    # OptiX TTULD result regs: R84<-slot0x300(hit/descend), R30<-0x310, R6<-0x320, R34<-0x380, R56<-0x3c0, R60<-0x3d0
    res=[(84,0),(30,8),(6,16),(34,24),(56,32),(60,40)]
elif _mode == 'fn4_mttu':
    # Live fn[4] TTULD result regs: R66<-0x300, R62<-0x310, R38<-0x320, R34<-0x380, R56<-0x3c0, R60<-0x3d0.
    res=[(66,0),(62,8),(38,16),(34,24),(56,32),(60,40)]
elif _mode in ('trav_mttu_full','vk_traversal','vk_mttu'):
    res=[]   # per-gid store handled below
else:
    if _mode in ('trav_min','trav_full'):
        res=[(64,0),(58,8),(56,16),(42,24),(46,32),(50,40),(52,48)]
    else:
        res=[(2,0),(12,8),(16,16)]
if _mode == 'trav_mttu_full':
    # per-gid store of the full-function outputs: R84=slot0x300 {prim/hit,t}, R18/R19=state ptr, R34=slot0x380,
    # R30=0x310. 16B/ray (gid*16). Runner: RENDER_N with 16B stride (OUT_STRIDE=16). Full drain first.
    tail += [waitsb(0x3f), NOP, NOP]
    tail += [imad_wide(90,80,16,100)]
    tail += [stg32(90,84,0,waitall=True), stg32(90,18,4), stg32(90,34,8), stg32(90,30,12)]
    tail.append(EXIT)
elif _mode == 'vk_traversal':
    tail += [waitsb(0x3f), NOP, NOP]
    _cap=os.environ.get('VK_CAP')
    if _cap=='out':
        # box-op OUTPUTS: 0x300=R2:R3(+tag R8), 0x310=R6:R7, 0x320=R22:R23, 0x380=R24:R25(children),
        # 0x3c0=R46:R47(stack), 0x3d0=R50:R51(stack). 64B/ray (OUT_STRIDE=64).
        rs=[2,3,8,6,7,22,23,24,25,46,47,50,51]
    elif _cap=='in':
        # box-op INPUTS just before TTUGO: slot0x0=R2:R3/R8:R9(ctrl+root NodeRef), slot0x200=R24:R25(node),
        # ray R10-R17, stack R46/R50, flags R31. 64B/ray.
        rs=[2,3,8,9,24,25,10,11,12,13,14,15,16,17,46,50]
    else:
        rs=None
    if rs is not None:
        tail += [imad_wide(90,80,64,100)]
        tail += [stg32(90,rs[0],0,waitall=True)] + [stg32(90,rs[k],4*k) for k in range(1,len(rs))]
    else:
        tail += [imad_wide(90,80,16,100)]
        tail += [stg32(90,2,0,waitall=True), stg32(90,3,4), stg32(90,32,8), stg32(90,33,12)]
    tail.append(EXIT)
elif _mode == 'vk_mttu':
    tail += [waitsb(0x3f), NOP, NOP]
    if os.environ.get('VK_CAP')=='out':
        rs=[66,62,38,34,56,60]   # box-op TTULDs: 0x300,0x310,0x320,0x380,0x3c0,0x3d0
    elif os.environ.get('VK_CAP')=='in':
        # box-op INPUT slot source regs: 0x40 world-origin R78:R79/R12:R13, 0x50 world-dir R14:R15/R6:R7,
        # 0xc0 obj-origin R24:R25/R56, 0xd0 obj-dir R32:R33/R30, 0x100/0x200 node R34:R54, 0x0 ctrl R68
        rs=[78,79,12,13,14,15,6,7, 24,25,56,32,30, 34,54,68]
    else:
        rs=[66,34,18,19,32,33,2,3]   # full-loop: 0x300(R66) + candidates for the committed-hit epilogue
    tail += [imad_wide(90,80,64,100)]
    tail += [stg32(90,rs[0],0,waitall=True)] + [stg32(90,rs[k],4*k) for k in range(1,len(rs))]
    tail.append(EXIT)
elif _mode == 'render':
    # per-thread store of slot0x300 {prim,t}=R18:R19 to out[gid], gid=py*RW+px. Address via IMAD.WIDE:
    # R90:R91 = out_base(R100:R101) + py*(RW*8) + px*8. No sentinel (would clobber a pixel).
    # HIT_PRIM=1: polish the stored hit word to the driver-faithful 0x80000000|prim (t<=tmax) / 0xffffffff.
    # R92 = polished hit word (word0); R19 (the hit t) is kept as word1. Defaults (flag unset) store R18 raw.
    if os.environ.get('RENDER_DUMP4'):
        # OPT-IN frontier-slot probe (STEP-3): dump the 6 mode_0xe result-slot regs the block reads
        #   0x300->R18:R19(prim,t) | 0x320->R24 | 0x380->R22 | 0x3c0->R10 | 0x3d0->R14
        # as a 32-byte/pixel record (8 u32): [R18,R19,R24,R22,R10,R14,0,0]. gid=py*RW+px.
        # Runner: RENDER_N=W*H, out sized N*32 (RENDER_OUT). Defaults (flag unset) byte-identical.
        tail += [imad_wide(90,81,RW*32,100), imad_wide(90,80,32,90)]
        tail += [stg32(90,18, 0,waitall=True), stg32(90,19, 4), stg32(90,24, 8), stg32(90,22,12),
                 stg32(90,10,16), stg32(90,14,20)]
        # MFUSE_FRONTIER adds the 0x310 read in R60 -> dump it in the spare word[6] (offset 24).
        if os.environ.get('MFUSE_FRONTIER'): tail += [stg32(90,60,24)]
        tail.append(EXIT)
    else:
        tail += [imad_wide(90,81,RW*8,100), imad_wide(90,80,8,90)]
        if os.environ.get('HIT_PRIM'):
            tail += hit_prim_store(18, 19, 92) + [stg(90,92,0,waitall=True)]
        else:
            tail += [stg(90,18,0,waitall=True)]
        tail.append(EXIT)
elif _mode == 'raycast_fk':
    # TALLY on hit: P0 = (R18 != 0xffffffff)  [miss is exactly 0xffffffff; any hit is 0x80000000|prim < that].
    # On P0: atomically increment out[configIdx] via REDG desc[UR6]. Matches OptiX atomicAdd(hitBuffer[config]).
    # FK_STORE_HITS=1 debug fallback: store per-ray {hit R18, configIdx R70} to out[gid] (8B) instead of the
    # atomic; the host does the 737k->128 tally. The atomic tally IS the phase6 output; out must be zeroed by
    # the runner before each timed launch (and note the runner's warm-up launch also accumulates -> phase6
    # divides the atomic tally by the launch count, or re-zeros; see phase6).
    if os.environ.get('FK_STORE_RAY'):
        # DEBUG (device-FK capture): store the device-computed world ray {ox,oy,oz,dx,dy,dz,tmax,cfg} to out[gid*32].
        # Run with NOTTU=1 so there is no traversal (never hangs) -> captures exactly what the device FK produces.
        tail += [imad_wide(90,80,32,100)]
        tail += [stg32(90,10,0,waitall=True),stg32(90,11,4),stg32(90,18,8),stg32(90,12,12),
                 stg32(90,13,16),stg32(90,20,20),stg32(90,21,24),stg32(90,70,28)]
    elif os.environ.get('FK_STORE_HITS'):
        # FALLBACK: store per-ray {hit R18, configIdx R70} to out[gid] (8B), gid=R80. Host does the tally.
        tail += [imad_wide(T_ADR,T_GID,8,T_OUT), stg32(T_ADR,18,0,waitall=True), stg32(T_ADR,T_CFG,4)]
    elif os.environ.get('FK_STORE_HT'):
        # store per-ray {hit R18, t R19} to out[gid] (8B); host knows cfg -> applies the t<=L segment filter + tally.
        tail += [imad_wide(90,80,8,100), stg32(90,18,0,waitall=True), stg32(90,19,4)]
    elif os.environ.get('FK_STORE_SLOTS'):
        # DIAGNOSTIC: capture ALL TTU result slots per ray to tell true-miss from short-stack DROP. The macro
        # already reads 0x300->R18, 0x320->R24, 0x3c0->R10, 0x3d0->R14 (0x3c0/0x3d0 are the stack/continuation
        # slots traversal_mttu reads to drive its loop) and normally discards R10/R14/R24. Store all 4 (16B/ray,
        # gid*16; needs OUT_STRIDE=16). A "miss" (R18=0xffffffff) with a LIVE 0x3c0/0x3d0 = incomplete = a drop.
        # each TTULD is 64-bit -> Rd:Rd+1, so capture BOTH halves of all 5 slots (40B/ray, OUT_STRIDE=40):
        #   0x300=R18:R19  0x320=R24:R25  0x3c0=R10:R11  0x3d0=R14:R15  0x380=R22:R23
        tail += [imad_wide(90,80,40,100), stg32(90,18,0,waitall=True), stg32(90,19,4),
                 stg32(90,24,8), stg32(90,25,12), stg32(90,10,16), stg32(90,11,20),
                 stg32(90,14,24), stg32(90,15,28), stg32(90,22,32), stg32(90,23,36)]
    else:
        if os.environ.get('REISSUE_SPLIT')=='1' and int(os.environ.get('REISSUE','1'))>1:       # diagnostic: last chunk -> out[cfg+(K-1)*128]
            tail += [iadd3_imm(T_INC,T_CFG,(int(os.environ['REISSUE'])-1)*128), NOP, NOP, imad_wide(T_ADR,T_INC,4,T_OUT)]
        else:
            tail += [imad_wide(T_ADR,T_CFG,4,T_OUT)]                                            # addr = out_base + configIdx*4
        tail += [mov(T_INC,1)]                                                                  # increment value = 1
        tail += [isetp_ne(18, 0xffffffff)]                                                     # P0 = hit  (R18!=0xffffffff)
        tail += [NOP, NOP, NOP]                                                                 # cover IMAD.WIDE 64-bit result latency before REDG reads it
        tail += [redg_add(T_ADR,T_INC,guard=0x0)]                                               # @P0 REDG.E.ADD out[configIdx] += 1
    tail.append(EXIT)
elif _mode == 'slot_probe':
    tail=[EXIT]
elif _mode == 'raycast_buf':
    # HIT_PRIM=1: compute the driver-faithful polished hit word 0x80000000|prim (t<=tmax) / 0xffffffff into
    # R92 FIRST -- while R18=slot0x300 and R19=t are still intact (before the PAYLOAD fold clobbers R19).
    # The EMIT_T / default store paths below use R92 when HIT_PRIM is set (else the raw R18).
    _hit_prim = os.environ.get('HIT_PRIM')
    if _hit_prim:
        tail += hit_prim_store(18, 19, 92)
    # PAYLOAD fold: add the compute accumulator R84 into the SECOND output word R19 (never R18/hit word), so
    # ptxas/the runner cannot DCE the FFMA chain, while the HIT bit (R18 & 0x80000000) stays exact -> verdicts
    # unchanged. When PAYLOAD=0 this is a no-op and R19 keeps its native value (t under EMIT_T, or the loaded tmin).
    if _payload>0:
        tail += [iadd3_rr(19,19,84)]                                                           # R19 += acc (integer-bits fold; DCE-proof)
    if os.environ.get('BUF_TALLY') and os.environ.get('BUF_TALLY_DBG'):
        # DEBUG: store {hit R18, configIdx-as-read R70} per ray to out[gid] (8B) so the host can see whether the
        # device reads R70 correctly. gid=R80. out sized RENDER_N*8 via EMIT_T stride.
        _st = [imad_wide(90,80,8,100), stg32(90,18,0,waitall=True), stg32(90,70,4)]
        if _ws_fkcoexist_gate: _st = [pred(s,0x8) for s in _st]   # TTU-warps (@!P0) store the verdict; FK-warps skip
        tail += _st
        tail.append(EXIT)
    elif os.environ.get('BUF_TALLY') and os.environ.get('BUF_TALLY_DBG2'):
        # DEBUG2: replicate the EXACT atomic address computation but STORE it per-ray instead of REDG. Capture
        # {R18 hit, R70, R90(low addr word)} to out[gid] (12B). Lets us see for which rays R90 == out_base (R70=0).
        tail += [imad_wide(88,80,16,100)]                                                       # R88:R89 = out_base + gid*16  (dest addr, uses free R88)
        tail += [imad_wide(90,70,4,100)]                                                        # R90:R91 = REDG address (exact atomic computation)
        tail += [NOP, NOP, NOP]
        tail += [stg32(88,18,0,waitall=True), stg32(88,70,4), stg32(88,90,8), stg32(88,91,12)]  # {hit, R70, R90lo, R91hi}
        tail.append(EXIT)
    elif os.environ.get('BUF_TALLY'):
        # FUSED atomic verdict tally (single-launch): on HIT, REDG out[configIdx]+=1 (R70=configIdx from the
        # 32-byte record). P0 = hit = (R18 != 0xffffffff). Identical REDG pattern to raycast_fk's tally, but on
        # the DETERMINISTIC raycast_buf traversal. out is a 128-u32 hitBuffer. NOTE: the runner zeros out ONCE
        # before the warm-up + REP loop, and REDG ACCUMULATES across all (1+REP) launches -> the final counts are
        # an AGGREGATE, not per-launch. A per-launch miss is hidden unless the caller checks that each hit count is
        # divisible by the launch count (see rtcd_t1_mega.py per-launch-consistency gate). (audit finding #3)
        # HARD BARRIER: fully drain the TTU pipeline before ANY tail work. The REDG atomic, if issued while the
        # TTU block is still draining, PERTURBS the traversal for a handful of boundary rays (the per-ray STORE
        # tail does NOT perturb it -> proven FP0; the REDG tail flips ~43 boundary rays to spurious hits). A
        # full-scoreboard wait + NOP padding isolates the atomic from the traversal drain.
        tail += [waitsb(0x3f), NOP, NOP, NOP, NOP]
        # Polish R18 -> R92 with the driver-faithful hit test (0x80000000|prim on a GENUINE bit31 hit, else
        # 0xffffffff), matching the HOST confusion predicate ((hw&0x80000000)!=0)&(hw!=0xffffffff).
        tail += hit_prim_store(18, 19, 92)                                                      # R92 = 0x80000000|prim (genuine hit) / 0xffffffff (miss)
        if os.environ.get('SEG_CLIP_DBG'):
            # DIAGNOSTIC: store {R18 hitword, R19 t, R21 tmax, R92 polished} per ray (16B, OUT_STRIDE=16) to see
            # whether R19=t and R21=tmax survive to the tail, and their relative magnitudes.
            tail += [imad_wide(88,80,16,100), stg32(88,18,0,waitall=True), stg32(88,19,4), stg32(88,21,8), stg32(88,92,12)]
            tail.append(EXIT)
        elif os.environ.get('SEG_CLIP'):
            # PER-RAY SEGMENT CLIP (RAY-method T1): the raw mode_0xe TTU returns the nearest hit along the
            # INFINITE ray; OptiX clips at tmax. Each ray's tmax is its own edge length L (record @+24). The input
            # tmax reg R21 is CLOBBERED to 0 by the TTU block, so RELOAD L from the record (addr R82:R83 survives)
            # into R88 and compare. Kill hits beyond L so a robot edge that merely POINTS at an obstacle but does
            # not reach it is NOT a collision (matches host tt<=L; fixes the config-0 extreme-pose FP).
            tail += [ldg32(88,82,24,wsb=0), waitsb(0x1)]                                        # R88 = L (per-ray tmax) reloaded from record
            tail += [isetp_lt_u32_reg(88,19), NOP, NOP]                                         # P0 = (L < t) = beyond segment
            tail += [pred(mov(92,0xffffffff),0x0), NOP, NOP]                                    # @P0 R92 = 0xffffffff (miss)
        tail += [mov(84,1)]                                                                    # increment value = 1
        tail += [isetp_ne(92, 0xffffffff)]                                                     # P0 = HIT (R92 != 0xffffffff), matches host predicate
        tail += [imad_wide(90,70,4,100)]                                                        # R90:R91 = out_base + configIdx(R70)*4
        tail += [NOP, NOP, NOP]                                                                 # cover IMAD.WIDE 64-bit result latency before REDG reads R90:R91
        tail += [redg_add(90,84,guard=0x0)]                                                     # @P0 REDG.E.ADD out[configIdx] += 1
        tail.append(EXIT)
    elif os.environ.get('DUMP_PROBE'):
        # DEBUG (TASK1): dump the 6 PROBE_SLOTS result regs R60,R62,R64,R66,R68,R58 + R22(0x380) + R18(0x300).
        # 32-byte record/ray = 8 u32. RENDER_N=4*nrays (out sized N*32).
        tail += [imad_wide(90,80,32,100)]
        tail += [NOP,NOP]
        tail += [stg32(90,60, 0,waitall=True), stg32(90,62, 4), stg32(90,64, 8), stg32(90,66,12),
                 stg32(90,68,16), stg32(90,58,20), stg32(90,22,24), stg32(90,18,28)]
        tail.append(EXIT)
    elif os.environ.get('DUMP_R10_27'):
        # PROBE (resume): every register the mode_0xe block's five TTULDs write, R10..R27 (both destination pairs of
        # each load: 0x3c0 R10:11/R12:13, 0x3d0 R14:15/R16:17, 0x300 R18:19/R26:27, 0x380 R22:23/R20:21, 0x320 R24:25).
        # 72 B/ray = 18 u32 (OUT_STRIDE=72).
        tail += [imad_wide(90,80,72,100)]
        tail += [NOP,NOP]
        tail += [stg32(90,10,0,waitall=True)]+[stg32(90,r,(r-10)*4) for r in range(11,28)]
        tail.append(EXIT)
    elif os.environ.get('DUMP_RD2'):
        # DEBUG: dump the SECOND destination pair (Rd2) of each TTULD in the mode_0xe block, never inspected before:
        #   TTULD 0x300 Rd=R18 Rd2=R26:27 | 0x380 Rd=R22 Rd2=R20:21 | 0x3c0 Rd=R10 Rd2=R12:13 | 0x3d0 Rd=R14 Rd2=R16:17
        # plus R18 (hit word) and R19 (t). 40 B/ray = 10 u32 (OUT_STRIDE=40).
        tail += [imad_wide(90,80,40,100)]
        tail += [NOP,NOP]
        tail += [stg32(90,26, 0,waitall=True), stg32(90,27, 4), stg32(90,20, 8), stg32(90,21,12),
                 stg32(90,12,16), stg32(90,13,20), stg32(90,16,24), stg32(90,17,28), stg32(90,18,32), stg32(90,19,36)]
        tail.append(EXIT)
    elif os.environ.get('DUMP_SLOTS'):
        # DEBUG (TASK1): dump ALL 5 TTULD result-slot registers the mode_0xe block reads, plus R19(t):
        #   slot0x380->R22, slot0x3c0->R10, slot0x3d0->R14, slot0x320->R24, slot0x300->R18, R19(t).
        # 24-byte record/ray = 6 u32. Runner: RENDER_N with 24B stride (out sized N*24). Lets us see which
        # slot holds the hit when slot0x300(R18) returns 0x0 under byte1=0x5/6/7.
        tail += [imad_wide(90,80,24,100)]                                                       # R90:R91 = out_base + gid*24
        tail += [NOP,NOP]
        tail += [stg32(90,22, 0,waitall=True), stg32(90,10, 4), stg32(90,14, 8),
                 stg32(90,24,12), stg32(90,18,16), stg32(90,19,20)]
        tail.append(EXIT)
    elif os.environ.get('EMIT_T'):
        # store the {hit-word, t R19} PAIR (8 bytes/ray) to out[gid]. Runner must size out N*8 (HITS_OUT unset,
        # RENDER_N used with 8B stride). Lets the host far-clip a segment collision by t<=segment_length.
        # HIT_PRIM: word0 = polished R92 (0x80000000|prim, tmax-clipped); else raw R18.
        _w0 = 92 if _hit_prim else 18
        _st = [imad_wide(90,80,8,100), stg32(90,_w0,0,waitall=True), stg32(90,19,4)]
        if _ws_fkcoexist_gate: _st = [pred(s,0x8) for s in _st]   # TTU-warps (@!P0) store the verdict; FK-warps skip
        tail += _st
    else:
        # per-thread store of HIT WORD (u32) to out[gid], gid=R80. addr = out_base(R100:R101) + gid*4.
        # HIT_PRIM: store polished R92 (0x80000000|prim, tmax-clipped); else raw R18.
        _w0 = 92 if _hit_prim else 18
        _st = [imad_wide(90,80,4,100), stg32(90,_w0,0,waitall=True)]
        if _ws_fkcoexist_gate: _st = [pred(s,0x8) for s in _st]
        tail += _st
    tail.append(EXIT)
else:
    for j,(rd,off) in enumerate(res):
        s=stg(100,rd,off,waitall=(j==0))
        if _warpspec: s=pred(s,0x8)   # only producer warps store the TTU result (avoid consumer clobber)
        tail.append(s)
    tail.append(mov(0,0xC0DEEEEE)); tail.append(stg(100,0,0x1f0)); tail.append(EXIT)
TAIL=b"".join(struct.pack("<QQ",lo,hi) for lo,hi in tail)
NEW=ENTRY+BLOCK+TAIL
# A wait on a scoreboard issued too soon after the instruction that sets it can pass before the scoreboard is set:
# it needs MIN_WAIT_NEEDED+1 cycles (3 after a TTULD, 2 after S2R/SHFL/POPC/LDS/STS/ATOMS/REDG/LDG/MUFU and the
# rest). The block's last TTULD carries stall 2 and several helpers stall 1 with the next instruction waiting on
# them, so raise the producer's stall when its successor waits on its write or read scoreboard.
_w=[list(struct.unpack_from("<QQ",NEW,i)) for i in range(0,len(NEW),16)]
for _i in range(len(_w)-1):
    _lo,_hi=_w[_i]; _need=3 if (_lo&0xfff)==0x3d2 else 2
    _sbs=[sb for sb in ((_hi>>46)&7,(_hi>>49)&7) if sb!=7]
    if any((_w[_i+1][1]>>52)&(1<<sb) for sb in _sbs) and (_hi>>41)&15<_need:
        _w[_i][1]=(_hi&~(15<<41))|(_need<<41)
NEW=b"".join(struct.pack("<QQ",lo,hi) for lo,hi in _w)
if os.environ.get("CUT"):           # bisection aid: keep only the first CUT entry instructions, then EXIT (no block, no tail)
    _n=int(os.environ["CUT"]); NEW=ENTRY[:16*_n]+struct.pack("<QQ",*EXIT); print(f"CUT: {_n} entry instructions then EXIT")

b=bytearray(open(os.environ.get("TEMPLATE_CUBIN","ttu_trav.cubin"),"rb").read())
sh=struct.unpack_from("<Q",b,0x28)[0]; ent=struct.unpack_from("<H",b,0x3a)[0]
num=struct.unpack_from("<H",b,0x3c)[0]; strx=struct.unpack_from("<H",b,0x3e)[0]
S=[list(struct.unpack_from("<IIQQQQIIQQ",b,sh+i*ent)) for i in range(num)]
shstr=S[strx][4]
def nm(x):
    e=b.index(b'\0',shstr+x); return b[shstr+x:e].decode()
ti=[i for i,s in enumerate(S) if nm(s[0])=='.text.traverse'][0]; toff,tsz=S[ti][4],S[ti][5]
assert len(NEW)<=tsz, f"need {len(NEW)} have {tsz}"
b[toff:toff+len(NEW)]=NEW
for off in range(toff+len(NEW), toff+tsz, 16): struct.pack_into("<QQ",b,off,*EXIT)
# raise the baked-in EIATTR_MAX_THREADS (32,1,1) so multi-warp blocks (warp-spec) can launch
if struct.unpack_from("<III",b,0x1110)==(32,1,1): struct.pack_into("<I",b,0x1110,1024)  # allow wide render blocks
# REGCOUNT=<n>: override the kernel's declared register count (EIATTR_REGCOUNT in .nv.info). The template declares
# 255 (= one 256-thread block per SM). The spliced code is entry+block+tail only, so its true high-water mark is
# far lower; a smaller declared count raises occupancy. The caller is responsible for n > highest register used.
_rc=os.environ.get("REGCOUNT")
if _rc:
    _rc=int(_rc,0); _hits=0
    for i,sct in enumerate(S):
        if nm(sct[0])==".nv.info":
            o,sz=sct[4],sct[5]; j=o
            while j+4<=o+sz:
                fmt,attr=b[j],b[j+1]; asz=struct.unpack_from("<H",b,j+2)[0]
                if fmt==0x04 and attr==0x2f and asz==8:                       # EIATTR_REGCOUNT {sym, count}
                    struct.pack_into("<I",b,j+8,_rc); _hits+=1
                j+=4+(asz if fmt==0x04 else 0)
    assert _hits==1, f"REGCOUNT: found {_hits} EIATTR_REGCOUNT entries"
    print(f"REGCOUNT: declared register count -> {_rc}")
# SHARED_SIZE=<n>: override the template's static shared memory (.nv.shared.traverse, 0x2400 B). A kernel that never
# touches shared memory but declares 9 KB per block forces a carveout with less L1, and the RT core's node fetches go
# through L1 (measured on the RL sensing caster). The caller is responsible for the kernel using no more than n bytes.
_sh=os.environ.get("SHARED_SIZE")
if _sh:
    _sh=int(_sh,0); _shoff=struct.unpack_from("<Q",b,0x28)[0]; _shent=struct.unpack_from("<H",b,0x3a)[0]
    _si=[i for i,sct in enumerate(S) if nm(sct[0])==".nv.shared.traverse"]
    assert len(_si)==1, "SHARED_SIZE: no .nv.shared.traverse section"
    struct.pack_into("<Q",b,_shoff+_si[0]*_shent+0x20,_sh)                      # sh_size
    print(f"SHARED_SIZE: .nv.shared.traverse -> {_sh} bytes")
_out=os.environ.get("SPLICE_OUT","ttu_vk_spliced.cubin")   # per-run output path (the entry points pass a scratch-dir file)
open(_out,"wb").write(b)
print(f"wrote {_out} (MODE={_mode} R10={_r10:#x} R11={_r11:#x} NODE_LO={_node_lo} NODE_HI={_node_hi} SLOT0_MODE={_slot0_mode})")
