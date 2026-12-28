// Differential fuzzer for a64run's execution engines.
//
// Generates random, valid AArch64 instruction sequences, runs each one through two engines from
// identical random CPU state and memory, and compares everything the sequence can change:
// x0-x30, sp, NZCV, v0-v31, FPSR and the data buffer.
//
//   engine A: cpu_run with g_nojit = 1 (the plain interpreter, as A64RUN_NOJIT=1)
//   engine B: cpu_run with g_nojit = 0 (the normal engine: the JIT once there is one)
//
// The code lives in a fake guest image (a read/write, non-executable mapping registered in
// g_images, so image_for_code accepts it, like real guest __TEXT). Each sequence ends with `ret`
// and x30 = A64_MAGIC_RET, so cpu_run returns. Branches only go forward, so every sequence ends.
// After the code region is rewritten, cpu_code_changed() is called so a translation cache can
// drop stale blocks.
//
// Register conventions inside a sequence:
//   x0-x25   random values; the generator's destinations
//   x26      scratch index for register-offset addressing (masked before use)
//   x27      scratch base for writeback addressing (set from x28 before use)
//   x28      base of the data buffer (middle of a 64 KiB buffer); never written
//   x29      random, read only
//   x30      A64_MAGIC_RET; never written
//   sp       inside the buffer, 16-byte aligned; read (as a base) but never written
//
// usage: jitfuzz [--seed N] [--count N] [--case K] [--len N] [--repeat N] [--fp 0..100]
//                [--extra P] [--branch P] [--raw P] [--rawmem P] [--ind] [--loops] [--unpred]
//                [--noprefilter] [--hot N] [--regs N] [--vregs N] [--verbose] [--dump] [--stop] [--inject]
//   --case K    start at case K (a mismatch report gives --seed/--case/--len to rerun just it)
//   --repeat N  run engine B N times on each sequence (so linked blocks and, with --hot, the
//               switch from interpreting to translating are exercised); every run is compared.
//   --fp P      percent of instructions drawn from FP/SIMD (default 15)
//   --extra P   percent from targeted generators: SIMD unscaled/pre/post/register-offset forms,
//               literal loads, SP as destination and writeback base, every extend option,
//               flag producer + consumer pairs, bitfield aliases, division and shift edge
//               values, TBZ/TBNZ on high bits, logical ROR, FP arithmetic edge values
//   --branch P  percent of forward branches (default 8; 0 makes very long straight-line blocks)
//   --raw P / --rawmem P   percent of random data-processing / load-store words (words the
//               interpreter rejects are replaced by NOPs unless --noprefilter, which instead
//               checks that engine B rejects every word the interpreter rejects)
//   --ind       ADR + BR/BLR/RET to many targets;  --loops  backward counted loops
//   --unpred    allow Rn == Rt with writeback (CONSTRAINED UNPREDICTABLE; both engines agree)
//   --hot N     g_jit_hot for engine B (default 0: translate on first sight)
//   --regs N / --vregs N   take the general / V registers of each sequence from N random ones
//   --inject    self-test: corrupt one bit of engine B's result each run (every case must mismatch)
// Exit status: 0 if there were no mismatches.
#include "../../src/a64.h"
// --regs N / --vregs N: draw registers from a small per-sequence pool (so that
// Rd == Rn == Rm aliasing and register-cache pressure are common)
static int g_rp, g_vrp, g_gpool[24], g_vpool[32];
#include <setjmp.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <signal.h>
#include <unistd.h>

#ifndef BUF_SIZE
#define BUF_SIZE   (256 * 1024)
#endif
#define CODE_SIZE  (1 << 20)
#define MAX_LEN    4096

static uint8_t *g_buf, *g_buf_init, *g_buf_a;
static uint32_t *g_code;
static int g_fp_pct = 15, g_extra_pct = 0, g_branch_pct = 8, g_raw_pct = 0, g_unpred = 0, g_loops = 0, g_ind = 0, g_noprefilter = 0, g_rawmem_pct = 0;

// ---------------------------------------------------------------- random numbers
static uint64_t rs[2];
static uint64_t rnd(void) {   // xorshift128+
    uint64_t s1 = rs[0], s0 = rs[1];
    rs[0] = s0; s1 ^= s1 << 23; rs[1] = s1 ^ s0 ^ (s1 >> 17) ^ (s0 >> 26);
    return rs[1] + s0;
}
static void rnd_seed(uint64_t s) {
    rs[0] = s ^ 0x9e3779b97f4a7c15ull; rs[1] = (s * 0xbf58476d1ce4e5b9ull) | 1;
    for (int i = 0; i < 16; i++) rnd();
}
static unsigned R(unsigned n) { return (unsigned)(rnd() % n); }

static uint64_t interesting64(void) {
    static const uint64_t v[] = { 0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000,
        0xffffffff, 0x100000000ull, 0x7fffffffffffffffull, 0x8000000000000000ull, ~0ull, ~0ull - 1,
        0x5555555555555555ull, 0xaaaaaaaaaaaaaaaaull, 63, 64, 31, 32 };
    switch (R(4)) {
    case 0: return v[R(sizeof v / sizeof v[0])];
    case 1: return R(256) - 128;
    case 2: return (uint32_t)rnd();
    default: return rnd();
    }
}
static uint64_t interesting_fp64(void) {
    static const double d[] = { 0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 1e300, -1e-300, 3.141592653589793,
        4294967296.0, -2147483649.0, 9.2233720368547758e18, 1.5, 2.5, -2.5 };
    // around the smallest normal, and just below/above 1: products and quotients of these round to
    // +-min normal, where Arm (tininess before rounding) and x86 (after) differ
    static const uint64_t b[] = { 0x0010000000000000ull, 0x0010000000000001ull, 0x000fffffffffffffull, 0x3fefffffffffffffull,
                                  0x3ff0000000000001ull, 0x8010000000000001ull, 0x0010000000000003ull, 0x3feffffffffffffdull };
    uint64_t u;
    switch (R(7)) {
    case 6: return b[R(sizeof b / sizeof b[0])];
    case 0: { double x = d[R(sizeof d / sizeof d[0])]; memcpy(&u, &x, 8); return u; }
    case 1: return 0x7ff0000000000000ull | (R(2) ? 0x8000000000000000ull : 0);   // +-inf
    case 2: return 0x7ff8000000000000ull | (rnd() & 0x7ffffffffffffull);           // qNaN
    case 3: return rnd() & 0x800fffffffffffffull;                                  // denormal
    case 4: { double x = (double)(int64_t)(rnd() % 2000001) / 1000.0 - 1000.0; memcpy(&u, &x, 8); return u; }
    default: return rnd();
    }
}
static uint32_t interesting_fp32(void) {
    static const float f[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.0e38f, 1e-38f, 2.5f, -2.5f, 4294967296.0f };
    static const uint32_t b[] = { 0x00800000u, 0x00800001u, 0x007fffffu, 0x3f7fffffu, 0x3f800001u, 0x80800001u, 0x00800003u, 0x3f7ffffdu };
    uint32_t u;
    switch (R(7)) {
    case 6: return b[R(sizeof b / sizeof b[0])];
    case 0: { float x = f[R(sizeof f / sizeof f[0])]; memcpy(&u, &x, 4); return u; }
    case 1: return 0x7f800000u | (R(2) ? 0x80000000u : 0);
    case 2: return 0x7fc00000u | ((uint32_t)rnd() & 0x3fffff);
    case 3: return (uint32_t)rnd() & 0x807fffffu;
    case 4: { float x = (float)((int)R(20001) - 10000) / 100.0f; memcpy(&u, &x, 4); return u; }
    default: return (uint32_t)rnd();
    }
}

// ---------------------------------------------------------------- instruction generator
static uint32_t *out; static int nout, cap;
static int fixup_at[MAX_LEN * 4], fixup_kind[MAX_LEN * 4], fixup_target[MAX_LEN * 4], nfix;
enum { FX_B, FX_IMM19, FX_IMM14 };
static void emit(uint32_t w) { if (nout < cap) out[nout++] = w; }

static int D(void) { return g_rp ? g_gpool[R(g_rp)] : (int)R(24); }                        // destination GPR
static int Dz(void) { return R(16) ? D() : 31; }     // destination where 31 = xzr
static int S(void) { static const int extra[] = { 26, 27, 28, 29, 30, 31 }; if (g_rp && R(8)) return g_gpool[R(g_rp)]; return R(5) ? (int)R(26) : extra[R(6)]; }
static int VR(void) { return g_vrp ? g_vpool[R(g_vrp)] : (int)R(32); }
static int Ssp(void) { return R(12) ? S() : 31; }           // source where 31 = sp (reads only)

static int valid_bitmask(int N, int imms, int immr, int sf) {
    int comb = (N << 6) | (~imms & 0x3f);
    if (!comb) return 0;
    int len = 31 - __builtin_clz(comb);
    if (len < 1) return 0;
    if (!sf && len > 5) return 0;
    int levels = (1 << len) - 1;
    if ((imms & levels) == levels) return 0;
    (void)immr;
    return 1;
}

// x27 = x28 +/- off (off a multiple of align)
static void set_x27(int align) {
    int off = (int)(R(2048 / align) * align);
    if (R(2)) emit(0x91000000 | (off << 10) | (28 << 5) | 27);        // add x27, x28, #off
    else      emit(0xD1000000 | (off << 10) | (28 << 5) | 27);        // sub x27, x28, #off
}
// x26 = xS & 0x7f8 (an in-range, possibly sign-extended, index)
static void set_x26(void) {
    // and x26, xS, #0x7f8: N=1 immr=61 imms=7 (8 ones rotated to bit 3)
    emit(0x92400000 | (1 << 22) | (61 << 16) | (7 << 10) | (S() << 5) | 26);
}

static void gen_int(void) {
    int sf = R(2);
    switch (R(22)) {
    case 0: { // ADD/SUB imm
        int op = R(2), Sb = R(2), sh = R(4) == 0;
        int rd = Sb ? Dz() : D();
        emit((sf << 31) | (op << 30) | (Sb << 29) | 0x11000000 | (sh << 22) | (R(4096) << 10) | (Ssp() << 5) | rd);
        break;
    }
    case 1: { // logical imm
        int opc = R(4), N, immr, imms;
        do { N = sf ? R(2) : 0; immr = R(sf ? 64 : 32); imms = R(64); } while (!valid_bitmask(N, imms, immr, sf));
        int rd = opc == 3 ? Dz() : D();
        emit((sf << 31) | (opc << 29) | 0x12000000 | (N << 22) | (immr << 16) | (imms << 10) | (S() << 5) | rd);
        break;
    }
    case 2: { // MOVN/MOVZ/MOVK
        static const int opcs[] = { 0, 2, 3 };
        int hw = R(sf ? 4 : 2);
        emit((sf << 31) | (opcs[R(3)] << 29) | 0x12800000 | (hw << 21) | (R(65536) << 5) | D());
        break;
    }
    case 3: { // SBFM/BFM/UBFM
        int M = sf ? 64 : 32;
        emit((sf << 31) | (R(3) << 29) | 0x13000000 | (sf << 22) | (R(M) << 16) | (R(M) << 10) | (S() << 5) | D());
        break;
    }
    case 4: // EXTR
        emit((sf << 31) | 0x13800000 | (sf << 22) | (S() << 16) | (R(sf ? 64 : 32) << 10) | (S() << 5) | D());
        break;
    case 5: { // ADR / ADRP
        int imm = (int)R(1 << 16) - (1 << 15);
        emit((R(2) << 31) | ((imm & 3) << 29) | 0x10000000 | (((imm >> 2) & 0x7ffff) << 5) | D());
        break;
    }
    case 6: case 7: { // logical shifted register (AND BIC ORR ORN EOR EON ANDS BICS)
        emit((sf << 31) | (R(4) << 29) | 0x0A000000 | (R(4) << 22) | (R(2) << 21) | (S() << 16) |
             (R(sf ? 64 : 32) << 10) | (S() << 5) | Dz());
        break;
    }
    case 8: case 9: // ADD/SUB(S) shifted register
        emit((sf << 31) | (R(2) << 30) | (R(2) << 29) | 0x0B000000 | (R(3) << 22) | (S() << 16) |
             (R(sf ? 64 : 32) << 10) | (S() << 5) | Dz());
        break;
    case 10: { // ADD/SUB(S) extended register
        int Sb = R(2);
        emit((sf << 31) | (R(2) << 30) | (Sb << 29) | 0x0B200000 | (S() << 16) | (R(8) << 13) | (R(5) << 10) |
             (Ssp() << 5) | (Sb ? Dz() : D()));
        break;
    }
    case 11: // ADC/SBC(S)
        emit((sf << 31) | (R(2) << 30) | (R(2) << 29) | 0x1A000000 | (S() << 16) | (S() << 5) | Dz());
        break;
    case 12: { // CCMN/CCMP register or immediate
        int imm = R(2);
        emit((sf << 31) | (R(2) << 30) | (1 << 29) | 0x1A400000 | ((imm ? R(32) : (unsigned)S()) << 16) |
             (R(16) << 12) | (imm << 11) | (S() << 5) | R(16));
        break;
    }
    case 13: case 14: // CSEL CSINC CSINV CSNEG
        emit((sf << 31) | (R(2) << 30) | 0x1A800000 | (S() << 16) | (R(16) << 12) | (R(2) << 10) | (S() << 5) | Dz());
        break;
    case 15: { // UDIV SDIV LSLV LSRV ASRV RORV
        static const int ops[] = { 2, 3, 8, 9, 10, 11 };
        emit((sf << 31) | 0x1AC00000 | (S() << 16) | (ops[R(6)] << 10) | (S() << 5) | Dz());
        break;
    }
    case 16: { // RBIT REV16 REV32/REV REV CLZ CLS
        int op = R(6);
        if (!sf && op == 3) op = 2;
        emit((sf << 31) | 0x5AC00000 | (op << 10) | (S() << 5) | Dz());
        break;
    }
    case 17: case 18: { // MADD MSUB SMADDL SMSUBL SMULH UMADDL UMSUBL UMULH
        int k = sf ? R(5) : 0, op31, o0 = R(2), ra = S();
        switch (k) {
        case 0: op31 = 0; break;
        case 1: op31 = 1; break;
        case 2: op31 = 2; o0 = 0; ra = 31; break;
        case 3: op31 = 5; break;
        default: op31 = 6; o0 = 0; ra = 31; break;
        }
        if (k) sf = 1;
        emit((sf << 31) | 0x1B000000 | (op31 << 21) | (S() << 16) | (o0 << 15) | (ra << 10) | (S() << 5) | Dz());
        break;
    }
    case 19: // MRS xD, NZCV / MSR NZCV, xS
        if (R(2)) emit(0xD53B4200 | D()); else emit(0xD51B4200 | S());
        break;
    case 20: // CSET-like via CSINC with zr, and CMP/TST aliases (flag setters on zr)
        if (R(2)) emit((sf << 31) | 0x1A800000 | (31 << 16) | (R(16) << 12) | (1 << 10) | (31 << 5) | D());   // cset
        else emit((sf << 31) | (3 << 29) | 0x0A000000 | (S() << 16) | (S() << 5) | 31);
        break;
    default: // NOP / plain moves
        if (R(2)) emit(0xD503201F); else emit((sf << 31) | 0x2A0003E0 | (S() << 16) | D());
        break;
    }
}

static void gen_ldst(void) {
    switch (R(10)) {
    case 0: case 1: { // LDR/STR (unsigned offset), base x28 or sp
        int size = R(4), opc = R(4);
        if (opc == 2 && size == 3) opc = 1;
        if (opc == 3 && size >= 2) opc = 1;
        int base = R(5) ? 28 : 31, rt = opc ? D() : S();
        if (rt == 31 && opc) rt = 0;
        emit((size << 30) | 0x39000000 | (opc << 22) | (R(256) << 10) | (base << 5) | rt);
        break;
    }
    case 2: case 3: { // LDUR/STUR, pre- and post-index (writeback on x27)
        int size = R(4), opc = R(4);
        if (opc == 2 && size == 3) opc = 1;
        if (opc == 3 && size >= 2) opc = 1;
        static const int idxs[] = { 0, 1, 3 };
        int idx = idxs[R(3)], base = 28;
        if (idx) { set_x27(1); base = 27; }
        int rt = opc ? D() : S();
        if (idx && rt == 27) rt = 0;
        emit((size << 30) | 0x38000000 | (opc << 22) | ((R(512) & 0x1ff) << 12) | (idx << 10) | (base << 5) | rt);
        break;
    }
    case 4: { // register offset
        int size = R(4), opc = R(4);
        if (opc == 2 && size == 3) opc = 1;
        if (opc == 3 && size >= 2) opc = 1;
        static const int opts[] = { 2, 3, 6, 7 };
        set_x26();
        int rt = opc ? D() : S();
        emit((size << 30) | 0x38200800 | (opc << 22) | (26 << 16) | (opts[R(4)] << 13) | (R(2) << 12) | (28 << 5) | rt);
        break;
    }
    case 5: case 6: { // LDP/STP/LDPSW: offset, pre, post
        int opc = R(3), L = R(2);
        if (opc == 1) L = 1;            // LDPSW
        int idx = 1 + R(3), base = 28;
        if (idx != 2) { set_x27(8); base = 27; }
        int t1 = L ? D() : S(), t2 = L ? D() : S();
        if (L) while (t2 == t1) t2 = D();
        if (base == 27) { if (t1 == 27) t1 = 0; if (t2 == 27) t2 = 1; if (L && t1 == t2) t2 = (t1 + 1) % 26; }
        emit((opc << 30) | 0x28000000 | (idx << 23) | (L << 22) | ((R(128) & 0x7f) << 15) | (t2 << 10) | (base << 5) | t1);
        break;
    }
    case 7: { // LSE atomics: LDADD LDCLR LDEOR LDSET LDSMAX LDSMIN LDUMAX LDUMIN SWP, any ordering
        int size = R(4);
        set_x27(8);
        int o3 = R(9) == 0, opc = o3 ? 0 : R(8);
        emit((size << 30) | 0x38200000 | (R(2) << 23) | (R(2) << 22) | (S() << 16) | (o3 << 15) | (opc << 12) | (27 << 5) | Dz());
        break;
    }
    case 8: { // LDAR/STLR/LDAPR (any size), LDAR-like with xzr, and the barriers
        int size = R(4);
        set_x27(8);
        switch (R(5)) {
        case 0: case 1: emit((size << 30) | 0x08DFFC00 | (27 << 5) | Dz()); break;          // LDAR
        case 2: emit((size << 30) | 0x089FFC00 | (27 << 5) | S()); break;                   // STLR
        case 3: emit((size << 30) | 0x38BFC000 | (27 << 5) | Dz()); break;                  // LDAPR
        default: { static const uint32_t b[] = { 0xD5033BBF, 0xD5033B9F, 0xD50339BF, 0xD5033FDF, 0xD50330BF, 0xD5033ABF };
                   emit(b[R(6)]); break; }                                                  // DMB ISH/DSB ISH/DMB ISHLD/ISB/DMB/DMB ISHST
        }
        break;
    }
    default: { // CAS
        int size = R(4);
        set_x27(8);
        emit((size << 30) | 0x08A07C00 | (R(2) << 22) | (D() << 16) | (R(2) << 15) | (27 << 5) | S());
        break;
    }
    }
}

static void gen_fp(void) {
    int ft = R(2);    // 0 single, 1 double
    int vd = VR(), vn = VR(), vm = VR(), va = VR();
    switch (R(36)) {
    case 27: { // three different: SADDL UADDL SADDW UADDW SSUBL USUBL SSUBW USUBW SMLAL UMLAL SMLSL UMLSL SMULL UMULL
        static const int op[] = { 0, 1, 2, 3, 8, 10, 12 };
        emit(0x0E200000 | (R(2) << 30) | (R(2) << 29) | (R(3) << 22) | (vm << 16) | (op[R(7)] << 12) | (vn << 5) | vd); break;
    }
    case 28: { // SSHLL USHLL (any shift), SSRA
        int es = R(3), e = 8 << es;
        if (R(3)) emit(0x0F00A400 | (R(2) << 30) | (R(2) << 29) | ((e + R(e)) << 16) | (vn << 5) | vd);
        else { es = R(4); e = 8 << es; emit(0x0F001400 | ((es == 3 ? 1 : R(2)) << 30) | ((2 * e - 1 - R(e)) << 16) | (vn << 5) | vd); }
        break;
    }
    case 29: { // modified immediate: MOVI MVNI ORR BIC FMOV (vector)
        int op = R(2), cmode = R(16), Q = R(2), imm8 = R(256);
        if (op && cmode == 15) Q = 1;
        emit(0x0F000400 | (Q << 30) | (op << 29) | ((imm8 >> 5) << 16) | (cmode << 12) | ((imm8 & 31) << 5) | vd); break;
    }
    case 30: { // DUP (element), INS (element), SMOV, DUP (scalar element)
        int es = R(4), idx = R(16 >> es), imm5 = ((idx << 1) | 1) << es;
        switch (R(4)) {
        case 0: emit(0x0E000400 | ((es == 3 ? 1 : R(2)) << 30) | (imm5 << 16) | (vn << 5) | vd); break;
        case 1: emit(0x6E000400 | (imm5 << 16) | ((R(16 >> es) << es) << 11) | (vn << 5) | vd); break;
        case 2: { if (es == 3) es = R(3); idx = R(16 >> es); imm5 = ((idx << 1) | 1) << es;
                  emit(0x0E002C00 | ((es == 2 ? 1 : R(2)) << 30) | (imm5 << 16) | (vn << 5) | Dz()); break; }
        default: emit(0x5E000400 | (imm5 << 16) | (vn << 5) | vd); break;
        }
        break;
    }
    case 31: // TBL TBX (1-4 table registers)
        emit(0x0E000000 | (R(2) << 30) | (vm << 16) | (R(4) << 13) | (R(2) << 12) | (vn << 5) | vd); break;
    case 32: { // LD1/ST1 (1-4 registers), LD4, LD1R, LD1/ST1 (one lane); offset 0 or post-index
        int post = R(2), Q = R(2), size = R(4), L = R(2), base = 28, rm = 0;
        if (post) { set_x27(16); base = 27; if (R(2)) { set_x26(); rm = 26; } else rm = 31; }
        uint32_t w;
        switch (R(4)) {
        case 0: { static const int opc[] = { 7, 10, 6, 2 }; w = 0x0C000000 | (opc[R(4)] << 12); break; }
        case 1: L = 1; Q = 1; if (size == 3) size = R(3); w = 0x0C000000; break;                 // LD4
        case 2: L = 1; w = 0x0D00C000; break;                                                   // LD1R
        default: { int sc = R(4), S = R(2); if (sc == 3) sc = 0;
                   int sz = sc == 0 ? R(4) : sc == 1 ? 2 * R(2) : R(2);
                   w = 0x0D000000 | (sc << 14) | (S << 12); size = sz; break; }
        }
        w |= (Q << 30) | (L << 22) | (size << 10) | (base << 5) | vd;
        if (post) w |= (1 << 23) | (rm << 16);
        emit(w); break;
    }
    case 33: { // SCVTF UCVTF FCVTZS (vector), fixed-point SCVTF UCVTF, FCVTL FCVTN, FADDP (vector)
        int Q = R(2), U = R(2);
        switch (R(6)) {
        case 0: emit(0x0E21D800 | (Q << 30) | (U << 29) | (vn << 5) | vd); break;
        case 1: emit(0x0F00E400 | (Q << 30) | (U << 29) | ((64 - 1 - R(32)) << 16) | (vn << 5) | vd); break;
        case 2: { int sz = R(2); if (sz) Q = 1; emit(0x0EA1B800 | (Q << 30) | (U << 29) | (sz << 22) | (vn << 5) | vd); break; }
        case 3: emit(0x0E617800 | (Q << 30) | (vn << 5) | vd); break;
        case 4: emit(0x0E616800 | (Q << 30) | (vn << 5) | vd); break;
        default: { int sz = R(2); if (sz) Q = 1; emit(0x2E20D400 | (Q << 30) | (sz << 22) | (vm << 16) | (vn << 5) | vd); break; }
        }
        break;
    }
    case 34: case 35: { // CMGT CMGE CMEQ CMLE CMLT #0, XTN2, more FMLA forms
        int Q = R(2), size = R(4);
        switch (R(3)) {
        case 0: { static const int op5[] = { 0x08, 0x09, 0x0a }; int U = R(2), o = op5[R(U ? 2 : 3)]; if (size == 3) Q = 1;
                  emit(0x0E200800 | (Q << 30) | (U << 29) | (size << 22) | (o << 12) | (vn << 5) | vd); break; }
        case 1: emit(0x4E212800 | (R(3) << 22) | (vn << 5) | vd); break;
        default: { int sz = R(2); if (sz) Q = 1; emit(0x0E20CC00 | (Q << 30) | (R(2) << 23) | (sz << 22) | (vm << 16) | (vn << 5) | vd); break; }
        }
        break;
    }
    case 0: case 1: // FMUL FDIV FADD FSUB FMAX FMIN FMAXNM FMINNM FNMUL
        emit(0x1E200800 | (ft << 22) | (vm << 16) | (R(9) << 12) | (vn << 5) | vd); break;
    case 2: { // FMOV FABS FNEG FSQRT FCVT FRINT*
        static const int ops[] = { 0, 1, 2, 3, 8, 9, 10, 11, 12, 14, 15, 4, 5 };
        int op = ops[R(13)];
        if (op == 4 || op == 5) op = ft ? 4 : 5;    // FCVT to the other precision
        emit(0x1E204000 | (ft << 22) | (op << 15) | (vn << 5) | vd); break;
    }
    case 3: // FMADD FMSUB FNMADD FNMSUB
        emit(0x1F000000 | (ft << 22) | (R(2) << 21) | (vm << 16) | (R(2) << 15) | (va << 10) | (vn << 5) | vd); break;
    case 4: { // FCMP/FCMPE (reg or zero)
        static const int opcs[] = { 0x00, 0x10, 0x08, 0x18 };
        int opc = opcs[R(4)];
        emit(0x1E202000 | (ft << 22) | ((opc & 8) ? 0 : vm << 16) | (vn << 5) | opc); break;
    }
    case 5: // FCSEL
        emit(0x1E200C00 | (ft << 22) | (vm << 16) | (R(16) << 12) | (vn << 5) | vd); break;
    case 6: { // FMOV between GPR and FP
        switch (R(4)) {
        case 0: emit(0x1E270000 | (S() << 5) | vd); break;   // fmov sD, wN
        case 1: emit(0x1E260000 | (vn << 5) | Dz()); break;  // fmov wD, sN
        case 2: emit(0x9E670000 | (S() << 5) | vd); break;   // fmov dD, xN
        default: emit(0x9E660000 | (vn << 5) | Dz()); break; // fmov xD, dN
        }
        break;
    }
    case 7: // SCVTF/UCVTF (from w or x)
        emit((R(2) << 31) | 0x1E220000 | (ft << 22) | (R(2) << 16) | (S() << 5) | vd); break;
    case 8: { // FCVT{N,P,M,Z,A}{S,U} to w or x
        static const uint32_t ops[] = { 0x1E200000, 0x1E280000, 0x1E300000, 0x1E380000, 0x1E240000 };
        emit((R(2) << 31) | ops[R(5)] | (ft << 22) | (R(2) << 16) | (vn << 5) | Dz()); break;
    }
    case 9: case 10: { // vector integer three-same
        static const int opc[] = { 0x10, 0x10, 0x13, 0x03, 0x06, 0x07, 0x11, 0x0C, 0x0D, 0x01, 0x05, 0x00, 0x02, 0x04, 0x12, 0x17 };
        int o = opc[R(16)], U = R(2), size = R(4), Q = R(2);
        if (o == 0x12 && size == 3) size = 2;            // MLA MLS
        if (o == 0x13 && size == 3) size = 2;
        if (o == 0x13 && U) U = 0;                       // MUL (PMUL is not worth it)
        if ((o == 0x0C || o == 0x0D || o == 0x00 || o == 0x02 || o == 0x04) && size == 3) size = 2;  // max/min/hadd/rhadd/hsub
        if (size == 3) Q = 1;
        emit(0x0E200400 | (Q << 30) | (U << 29) | (size << 22) | (vm << 16) | (o << 11) | (vn << 5) | vd); break;
    }
    case 11: { // vector FP: FADD FSUB FMUL FDIV FMAX FMIN FCMEQ FCMGE FCMGT FMLA
        static const uint32_t ops[] = { 0x0E20D400, 0x0EA0D400, 0x2E20DC00, 0x2E20FC00, 0x0E20F400, 0x0EA0F400,
                                        0x0E20E400, 0x2E20E400, 0x2EA0E400, 0x0E20CC00, 0x0EA0CC00 };
        int sz = R(2), Q = sz ? 1 : R(2);
        emit(ops[R(11)] | (Q << 30) | (sz << 22) | (vm << 16) | (vn << 5) | vd); break;
    }
    case 12: { // DUP (general), INS (general), UMOV
        int es = R(4), idx = R(16 >> es), imm5 = ((idx << 1) | 1) << es;
        switch (R(3)) {
        case 0: emit(0x0E000C00 | ((es == 3 ? !R(16) : R(2)) << 30) | (imm5 << 16) | (S() << 5) | vd); break;   // (es 3 with Q 0 is unallocated)
        case 1: emit(0x4E001C00 | (imm5 << 16) | (S() << 5) | vd); break;
        default: emit(0x0E003C00 | ((es == 3) << 30) | (imm5 << 16) | (vn << 5) | Dz()); break;
        }
        break;
    }
    case 13: { // EXT
        int Q = R(2);
        emit(0x2E000000 | (Q << 30) | (vm << 16) | (R(Q ? 16 : 8) << 11) | (vn << 5) | vd); break;
    }
    case 14: { // SHL / SSHR / USHR / USRA (immediate)
        int es = R(4), e = 8 << es, Q = es == 3 ? 1 : R(2);
        switch (R(4)) {
        case 0: emit(0x0F005400 | (Q << 30) | ((e + R(e)) << 16) | (vn << 5) | vd); break;
        case 1: emit(0x0F000400 | (Q << 30) | ((2 * e - 1 - R(e)) << 16) | (vn << 5) | vd); break;
        case 2: emit(0x2F000400 | (Q << 30) | ((2 * e - 1 - R(e)) << 16) | (vn << 5) | vd); break;
        default: emit(0x2F001400 | (Q << 30) | ((2 * e - 1 - R(e)) << 16) | (vn << 5) | vd); break;
        }
        break;
    }
    case 15: { // ZIP/UZP/TRN
        static const int opc[] = { 1, 2, 3, 5, 6, 7 };
        int size = R(4), Q = size == 3 ? 1 : R(2);
        emit(0x0E000800 | (Q << 30) | (size << 22) | (vm << 16) | (opc[R(6)] << 12) | (vn << 5) | vd); break;
    }
    case 16: { // CNT, REV64, NOT, ABS, NEG
        int Q = R(2);
        switch (R(5)) {
        case 0: emit(0x0E205800 | (Q << 30) | (vn << 5) | vd); break;
        case 1: emit(0x0E200800 | (Q << 30) | (R(3) << 22) | (vn << 5) | vd); break;
        case 2: emit(0x2E205800 | (Q << 30) | (vn << 5) | vd); break;
        case 3: { int sz = R(4); if (sz == 3) Q = 1; emit(0x0E20B800 | (Q << 30) | (sz << 22) | (vn << 5) | vd); break; }
        default: { int sz = R(4); if (sz == 3) Q = 1; emit(0x2E20B800 | (Q << 30) | (sz << 22) | (vn << 5) | vd); break; }
        }
        break;
    }
    case 17: // XTN / UXTL / SXTL
        switch (R(3)) {
        case 0: emit(0x0E212800 | (R(3) << 22) | (vn << 5) | vd); break;
        case 1: emit(0x2F00A400 | ((1 << R(3)) << 19) | (vn << 5) | vd); break;
        default: emit(0x0F00A400 | ((1 << R(3)) << 19) | (vn << 5) | vd); break;
        }
        break;
    case 18: // ADDV / UMAXV / UADDLV
        if (!R(3)) emit(0x2E303800 | (R(2) << 30) | (R(3) << 22) | (vn << 5) | vd);
        else if (R(2)) emit(0x0E31B800 | (1 << 30) | (R(3) << 22) | (vn << 5) | vd);
        else emit(0x2E30A800 | (1 << 30) | (R(3) << 22) | (vn << 5) | vd);
        break;
    case 19: case 20: { // FP/SIMD loads and stores: STR/LDR B H S D Q (unsigned offset), LDUR/STUR q
        int k = R(6), L = R(2);
        if (k < 4) emit((k << 30) | 0x3D000000 | (L << 22) | (R(256) << 10) | (28 << 5) | vd);
        else if (k == 4) emit(0x3D800000 | (L << 22) | (R(256) << 10) | ((R(5) ? 28 : 31) << 5) | vd);
        else emit(0x3C800000 | (L << 22) | ((R(512) & 0x1ff) << 12) | (28 << 5) | vd);
        break;
    }
    case 21: { // LDP/STP S D Q, offset or writeback
        int opc = R(3), L = R(2), idx = 1 + R(3), base = 28;
        if (idx != 2) { set_x27(16); base = 27; }
        int t2 = R(32); if (L) while (t2 == vd) t2 = R(32);
        emit((opc << 30) | 0x2C000000 | (idx << 23) | (L << 22) | ((R(128) & 0x7f) << 15) | (t2 << 10) | (base << 5) | vd);
        break;
    }
    case 22: // vector bitwise: AND BIC ORR ORN EOR BSL BIT BIF
        emit(0x0E201C00 | (R(2) << 30) | (R(2) << 29) | (R(4) << 22) | (vm << 16) | (vn << 5) | vd); break;
    case 23: // FMOV (scalar immediate), FMOV Xd, Vn.D[1], FMOV Vd.D[1], Xn
        switch (R(3)) {
        case 0: emit(0x1E201000 | (ft << 22) | (R(256) << 13) | vd); break;
        case 1: emit(0x9EAE0000 | (vn << 5) | Dz()); break;
        default: emit(0x9EAF0000 | (S() << 5) | vd); break;
        }
        break;
    case 25: case 26: { // by element, pairwise, FP/integer compares with zero, vector FABS/FNEG
        int sz = R(2), Q = sz ? 1 : R(2);
        switch (R(6)) {
        case 0: { // FMUL FMLA FMLS (by element)
            static const int op4[] = { 9, 1, 5 };
            int H = R(2), L = sz ? 0 : R(2);
            emit(0x0F801000 | (Q << 30) | (sz << 22) | (L << 21) | (vm << 16) | (op4[R(3)] << 12) | (H << 11) | (vn << 5) | vd); break;
        }
        case 1: emit(0x7E30D800 | (sz << 22) | (vn << 5) | vd); break;                            // FADDP (scalar)
        case 2: { static const int op5[] = { 0x0c, 0x0d, 0x0e }; int U = R(2), o = op5[R(U ? 2 : 3)];  // FCMGT/EQ/LT/GE/LE #0
                  emit(0x0EA00800 | (Q << 30) | (U << 29) | (sz << 22) | (o << 12) | (vn << 5) | vd); break; }
        case 3: { int size = R(4); if (size == 3) Q = 1; emit(0x0E209800 | (Q << 30) | (size << 22) | (vn << 5) | vd); break; }   // CMEQ #0
        default: emit(0x0EA0F800 | (Q << 30) | (R(2) << 29) | (sz << 22) | (vn << 5) | vd); break;   // FABS FNEG (vector)
        }
        break;
    }
    case 24: // now and then a new FPCR: rounding mode, FZ, DN (half the time back to the default)
        if (!R(4)) {
            int d = D(); uint32_t v = R(2) ? 0 : (R(4) << 22) | (R(2) << 24) | (R(2) << 25);
            emit(0xD2A00000 | ((v >> 16) << 5) | d);   // movz xD, #(v >> 16), lsl 16
            emit(0xD51B4400 | d);                      // msr fpcr, xD
            break;
        }
        /* fall through */
    default: // MRS xD, FPSR (reads the pending host flags)
        emit(0xD53B4420 | D()); break;
    }
}


// ---------------------------------------------------------------- verify_isa extra generators
static int lit_at[MAX_LEN], lit_kind[MAX_LEN], lit_idx[MAX_LEN], nlit;   // literal fixups
static uint64_t lit_val[64];
static int g_pool_start;
static int nlitv;
static void sp_reset(void) {               // sp = x28 - 4096 - 16*k (always 16-byte aligned, in the buffer)
    switch (R(4)) {
    case 0: emit(0xD1400000 | (1 << 10) | (28 << 5) | 31); break;                        // sub sp, x28, #1, lsl 12
    case 1: emit(0x927CEF80 | 31); emit(0xD1400000 | (1 << 10) | (31 << 5) | 31); break; // and sp, x28, #~15 ; sub sp, sp, #4096
    case 2: set_x26(); emit(0xD1400000 | (2 << 10) | (28 << 5) | 27);                      // sub x27, x28, #8192
            emit(0x8B200000 | (26 << 16) | (2 << 13) | (0 << 10) | (27 << 5) | 31);            // add sp, x27, w26, uxtw  (x26 & 0x7f8)
            break;
    default: emit(0xD1000000 | ((R(256) * 16) << 10) | (28 << 5) | 31); emit(0xD1400000 | (1 << 10) | (31 << 5) | 31); break;
    }
}
static void gen_extra(void) {
    int vd = VR();
    switch (R(12)) {
    case 0: { // SIMD single register: unscaled/pre/post (x27 writeback), all sizes
        int k = R(5), L = R(2); int size = k == 4 ? 0 : k, opc = (k == 4 ? 2 : 0) | L;
        static const int idxs[] = { 0, 1, 3 };
        int idx = idxs[R(3)], base = 28;
        if (idx) { set_x27(16); base = 27; }
        emit((size << 30) | 0x3C000000 | (opc << 22) | ((R(512) & 0x1ff) << 12) | (idx << 10) | (base << 5) | vd);
        break;
    }
    case 1: { // SIMD register offset (any size, S bit; Q shifts by 4)
        int k = R(5), L = R(2); int size = k == 4 ? 0 : k, opc = (k == 4 ? 2 : 0) | L;
        static const int opts[] = { 2, 3, 6, 7 };
        set_x26();
        emit((size << 30) | 0x3C200800 | (opc << 22) | (26 << 16) | (opts[R(4)] << 13) | (R(2) << 12) | (28 << 5) | vd);
        break;
    }
    case 2: { // load literal: LDR w/x, LDRSW, PRFM, LDR s/d/q
        int V = R(3) == 0, opc = V ? R(3) : R(4);
        int rt = V ? vd : (opc == 3 ? (int)R(32) : D());
        lit_at[nlit] = nout; lit_idx[nlit] = R(nlitv); lit_kind[nlit] = 0; nlit++;
        emit((opc << 30) | 0x18000000 | (V << 26) | rt);
        break;
    }
    case 3: sp_reset(); break;
    case 4: { // SP-based writeback GPR loads/stores and pairs
        sp_reset();
        int L = R(2), size = 2 + R(2), rt = L ? D() : S();
        if (R(2)) { // str/ldr pre or post
            int idx = R(2) ? 1 : 3;
            emit((size << 30) | 0x38000000 | (L << 22) | ((R(512) & 0x1ff) << 12) | (idx << 10) | (31 << 5) | rt);
        } else {
            int opc = R(2) ? 2 : 0, t2 = L ? D() : S(); if (L) while (t2 == rt) t2 = D();
            int idx = R(2) ? 1 : 3;
            emit((opc << 30) | 0x28000000 | (idx << 23) | (L << 22) | ((R(128) & 0x7f) << 15) | (t2 << 10) | (31 << 5) | rt);
        }
        break;
    }
    case 5: { // extended register with every option and shift 0..4, incl. SP source/dest
        int sf = R(2), Sb = R(2), op = R(2);
        int rn = R(3) ? S() : 31;
        int rd = Sb ? Dz() : D();
        emit((sf << 31) | (op << 30) | (Sb << 29) | 0x0B200000 | (S() << 16) | (R(8) << 13) | (R(5) << 10) | (rn << 5) | rd);
        break;
    }
    case 6: { // flag producer immediately followed by a consumer (host-flag reuse paths)
        int sf = R(2);
        switch (R(6)) {
        case 0: emit((sf << 31) | (1 << 30) | (1 << 29) | 0x11000000 | (R(4096) << 10) | (S() << 5) | 31); break;   // cmp imm
        case 1: emit((sf << 31) | (0 << 30) | (1 << 29) | 0x11000000 | (R(4096) << 10) | (S() << 5) | 31); break;   // cmn imm
        case 2: emit((sf << 31) | (R(2) << 30) | (1 << 29) | 0x0B000000 | (R(3) << 22) | (S() << 16) | (R(sf ? 64 : 32) << 10) | (S() << 5) | 31); break;
        case 3: emit((sf << 31) | (3 << 29) | 0x0A000000 | (R(4) << 22) | (S() << 16) | (R(sf?64:32) << 10) | (S() << 5) | 31); break; // tst
        case 4: emit((sf << 31) | (R(2) << 30) | (1 << 29) | 0x1A000000 | (S() << 16) | (S() << 5) | Dz()); break;  // adcs/sbcs
        default: { int imm = R(2); emit((sf << 31) | (R(2) << 30) | (1 << 29) | 0x1A400000 | ((imm ? R(32) : (unsigned)S()) << 16) | (R(16) << 12) | (imm << 11) | (S() << 5) | R(16)); break; }
        }
        int sf2 = R(2);
        switch (R(3)) {
        case 0: emit((sf2 << 31) | (R(2) << 30) | 0x1A800000 | (S() << 16) | (R(16) << 12) | (R(2) << 10) | (S() << 5) | Dz()); break;
        case 1: { int imm = R(2); emit((sf2 << 31) | (R(2) << 30) | (1 << 29) | 0x1A400000 | ((imm ? R(32) : (unsigned)S()) << 16) | (R(16) << 12) | (imm << 11) | (S() << 5) | R(16)); break; }
        default: emit(0xD53B4200 | D()); break;   // mrs nzcv
        }
        break;
    }
    case 7: { // bitfield / extr with all immr/imms incl. aliases
        int sf = R(2), M = sf ? 64 : 32;
        if (R(2)) emit((sf << 31) | (R(3) << 29) | 0x13000000 | (sf << 22) | (R(M) << 16) | (R(M) << 10) | (S() << 5) | D());
        else { int r = R(M); int s2 = R(3) == 0 ? M - 1 : R(3) == 0 ? (r ? r - 1 : 0) : R(M);
               emit((sf << 31) | (R(3) << 29) | 0x13000000 | (sf << 22) | (r << 16) | (s2 << 10) | (S() << 5) | D()); }
        break;
    }
    case 8: { // div/shift edge values: force operands to interesting values first
        int sf = R(2), a = D(), b = D();
        static const uint64_t iv[] = { 0, 1, ~0ull, 0x8000000000000000ull, 0x80000000ull, 0xffffffffull, 63, 64, 32, 31, 0x7fffffffffffffffull };
        uint64_t va = iv[R(11)], vb = iv[R(11)];
        for (int k = 0; k < 4; k++) emit(0xF2800000 | (k << 21) | (((va >> (16 * k)) & 0xffff) << 5) | a);   // movk
        for (int k = 0; k < 4; k++) emit(0xF2800000 | (k << 21) | (((vb >> (16 * k)) & 0xffff) << 5) | b);
        static const int ops[] = { 2, 3, 8, 9, 10, 11 };
        emit((sf << 31) | 0x1AC00000 | (b << 16) | (ops[R(6)] << 10) | (a << 5) | Dz());
        break;
    }
    case 9: { // Rn == Rt writeback (constrained unpredictable; interpreter defines it)
        if (!g_unpred) { emit(0xD503201F); break; }
        set_x27(16);
        int L = R(2), size = 2 + R(2), idx = R(2) ? 1 : 3;
        emit((size << 30) | 0x38000000 | (L << 22) | ((R(64) * 8 & 0x1ff) << 12) | (idx << 10) | (27 << 5) | 27);
        set_x27(16);
        break;
    }
    case 10: { // TBZ/TBNZ/CBZ bits >= 32 on interesting values -- in-block (branch to next item)
        int b = 32 + R(32);
        uint32_t w = ((b >> 5) << 31) | 0x36000000 | (R(2) << 24) | ((b & 31) << 19) | S();
        w |= (2 & 0x3fff) << 5;          // skip one instruction
        emit(w); emit(0x91000400 | (S() << 5) | D());   // add xD, xS, #1 (maybe skipped)
        break;
    }
    default: { // logical shifted with ROR and every N/opc incl. 32-bit amounts
        int sf = R(2);
        emit((sf << 31) | (R(4) << 29) | 0x0A000000 | (3 << 22) | (R(2) << 21) | (S() << 16) | (R(sf ? 64 : 32) << 10) | (S() << 5) | Dz());
        break;
    }
    }
}
// random load/store word: Rn = x27 (reset before), Rm = x26 (masked index), Rt/Rt2 safe
static void raw_ldst(void) {
    static const int cls[] = { 0x4, 0x6, 0xc, 0xe };
    uint32_t w;
    do {
        w = (uint32_t)rnd();
        w = (w & ~(0xfu << 25)) | ((uint32_t)cls[R(4)] << 25);
    } while ((w & 0x3b000000) == 0x18000000 ||               // no literal loads (pc-relative)
             (w & 0xfc000000) == 0xec000000);                 // V pair opc=3: interpreter memcpy overflow (reported)
    w = (w & ~31u) | (R(8) ? R(24) : 31);                    // Rt
    w = (w & ~(31u << 5)) | (27u << 5);                      // Rn
    w = (w & ~(31u << 16)) | (26u << 16);                    // Rm / Rs
    w = (w & ~(31u << 10)) | ((uint32_t)R(24) << 10); // Rt2 (or part of an immediate)
    set_x26(); set_x27(16);
    emit(w);
}
// random data-processing word (classes 0x5, 0x8, 0x9, 0xd) with Rd in x0-x23 or 31
static uint32_t raw_dp(void) {
    static const int cls[] = { 0x5, 0x8, 0x9, 0xd };
    uint32_t w = (uint32_t)rnd();
    w = (w & ~(0xfu << 25)) | ((uint32_t)cls[R(4)] << 25);
    w = (w & ~31u) | ((R(8) || g_raw_pct + g_branch_pct < 100) ? R(24) : 31);   // 31 (may be sp) only in pure raw mode
    return w;
}

// Branch placeholder to the start of a later generated item or the final ret (resolved in
// generate()). Targets are item starts so the x26/x27 set-up before an access is never skipped.
static int starts[MAX_LEN + 1], nitem;
static void gen_branch(void) {
    int kind;
    uint32_t w;
    if (g_ind && R(3) == 0) {           // adr x24, target ; br/blr/ret x24
        fixup_at[nfix] = nout; fixup_kind[nfix] = 3; fixup_target[nfix] = nitem + 1 + (int)R(8); nfix++;
        emit(0x10000000 | 24);
        static const uint32_t ib[] = { 0xD61F0000, 0xD63F0000, 0xD65F0000 };
        emit(ib[R(3)] | (24 << 5));
        return;
    }
    switch (R(5)) {
    case 0: w = 0x14000000; kind = FX_B; break;
    case 1: case 2: w = 0x54000000 | R(16); kind = FX_IMM19; break;
    case 3: w = (R(2) << 31) | 0x34000000 | (R(2) << 24) | S(); kind = FX_IMM19; break;
    default: { int b = R(64); w = ((b >> 5) << 31) | 0x36000000 | (R(2) << 24) | ((b & 31) << 19) | S(); kind = FX_IMM14; break; }
    }
    fixup_at[nfix] = nout; fixup_kind[nfix] = kind;
    fixup_target[nfix] = nitem + 1 + (int)R(8);   // an item index; past the end means the final ret
    nfix++;
    emit(w);
}

static int generate(uint32_t *code, int len) {
    out = code; nout = 0; cap = MAX_LEN * 4; nfix = 0;
    nlit = 0; nlitv = 16;
    for (int i = 0; i < nlitv; i++) lit_val[i] = interesting64() ^ (R(2) ? rnd() << 32 : 0);
    lit_val[0] = A64_MAGIC_RET;
    int loop_start = -1, loop_left = 0;
    for (nitem = 0; nitem < len; nitem++) {
        starts[nitem] = nout;
        if (g_loops && loop_start < 0 && R(16) == 0 && nitem + 2 < len) {
            emit(0xD2800000 | ((1 + R(12)) << 5) | 25);          // movz x25, #n
            loop_start = nout; loop_left = 1 + R(10);
        }
        unsigned p = R(100);
        if ((int)p < g_raw_pct) emit(raw_dp());
        else if ((int)p < g_raw_pct + g_rawmem_pct) raw_ldst();
        else if ((int)p < g_raw_pct + g_rawmem_pct + g_extra_pct) gen_extra();
        else if ((int)p < g_raw_pct + g_rawmem_pct + g_extra_pct + g_fp_pct) gen_fp();
        else if ((int)p < 100 - g_branch_pct) { if (R(100) < 30) gen_ldst(); else gen_int(); }
        else gen_branch();
        if (loop_start >= 0 && --loop_left == 0) {
            emit(0xB4000000 | (3 << 5) | 25);                     // cbz x25, +12
            emit(0xD1000400 | (25 << 5) | 25);                    // sub x25, x25, #1
            emit(0xB5000000 | (((loop_start - nout) & 0x7ffff) << 5) | 25);   // cbnz x25, loop
            loop_start = -1;
        }
    }
    starts[len] = nout;
    int end = nout;
    lit_at[nlit] = nout; lit_idx[nlit] = 0; lit_kind[nlit] = 0; nlit++;
    emit(0x58000000 | 30);  // ldr x30, =A64_MAGIC_RET (blr may have changed it)
    emit(0xD65F03C0);   // ret (x30 = A64_MAGIC_RET)
    if (nout & 1) emit(0);
    int pool = nout; g_pool_start = nout;
    for (int i = 0; i < nlitv; i++) { emit((uint32_t)lit_val[i]); emit((uint32_t)(lit_val[i] >> 32)); emit((uint32_t)rnd()); emit((uint32_t)rnd()); }
    for (int i = 0; i < nlit; i++) {
        int d = pool + 4 * lit_idx[i] - lit_at[i];
        code[lit_at[i]] |= (d & 0x7ffff) << 5;
    }
    for (int i = 0; i < nfix; i++) {
        int t = fixup_target[i] > len ? end : starts[fixup_target[i]];
        int d = t - fixup_at[i];
        uint32_t *w = &code[fixup_at[i]];
        if (fixup_kind[i] == FX_B) *w |= d & 0x3ffffff;
        else if (fixup_kind[i] == FX_IMM19) *w |= (d & 0x7ffff) << 5;
        else if (fixup_kind[i] == FX_IMM14) *w |= (d & 0x3fff) << 5;
        else { int b = d * 4; *w |= ((b & 3) << 29) | (((b >> 2) & 0x7ffff) << 5); }
    }
    return nout;
}

// ---------------------------------------------------------------- state
static CPU *g_cpu;
static void random_state(CPU *s) {
    memset(s->x, 0, sizeof s->x);
    for (int i = 0; i < 30; i++) s->x[i] = interesting64();
    s->x[26] = 0; s->x[25] = 0;
    s->x[28] = (uint64_t)g_buf + BUF_SIZE / 2;
    s->x[27] = s->x[28];
    s->x[30] = A64_MAGIC_RET;
    s->sp = (uint64_t)g_buf + BUF_SIZE / 4;
    s->n = R(2); s->z = R(2); s->c = R(2); s->v = R(2);
    for (int i = 0; i < 32; i++) {
        switch (R(4)) {
        case 0: s->vr[i].d[0] = interesting_fp64(); s->vr[i].d[1] = interesting_fp64(); break;
        case 1: for (int k = 0; k < 4; k++) s->vr[i].s[k] = interesting_fp32(); break;
        default: s->vr[i].d[0] = interesting64(); s->vr[i].d[1] = rnd(); break;
        }
    }
    s->fpcr = 0; s->fpsr = 0;
    s->excl_addr = 0; s->excl_size = 0;
}

static int g_aborted;
static sigjmp_buf g_jb; static volatile int g_guard;
static const char *g_engine_name[2] = { "A (interpreter, g_nojit=1)", "B (normal, g_nojit=0)" };
static uint64_t g_cur_seed; static long g_cur_case; static int g_cur_len; static int g_cur_engine = -1;

static void run_engine(int nojit, const CPU *init, CPU *res) {
    CPU *c = g_cpu;
    memcpy(c->x, init->x, sizeof c->x);
    c->sp = init->sp; c->n = init->n; c->z = init->z; c->c = init->c; c->v = init->v;
    memcpy(c->vr, init->vr, sizeof c->vr);
    c->fpcr = init->fpcr;
    c->excl_addr = 0; c->excl_size = 0;
    a64_fpsr_set(c, init->fpsr);
    c->pc = (uint64_t)g_code;
    memcpy(g_buf, g_buf_init, BUF_SIZE);
    g_nojit = nojit;
    g_cur_engine = nojit ? 0 : 1;
    g_aborted = 0;
    if (sigsetjmp(g_jb, 1)) { g_aborted = 1; }
    else { g_guard = 1; cpu_run(c); g_guard = 0; }
    g_cur_engine = -1;
    *res = *c;
    res->fpsr = a64_fpsr_get(c);
}

static int compare(const CPU *a, const CPU *b, const uint8_t *ma, const uint8_t *mb, int verbose) {
    int bad = 0;
#define DIFF(fmt, ...) do { if (verbose) printf("    " fmt "\n", __VA_ARGS__); bad++; } while (0)
    for (int i = 0; i < 31; i++)
        if (a->x[i] != b->x[i]) DIFF("x%-2d A=%016llx B=%016llx", i, (unsigned long long)a->x[i], (unsigned long long)b->x[i]);
    if (a->sp != b->sp) DIFF("sp  A=%016llx B=%016llx", (unsigned long long)a->sp, (unsigned long long)b->sp);
    if (a->pc != b->pc) DIFF("pc  A=%016llx B=%016llx", (unsigned long long)a->pc, (unsigned long long)b->pc);
    if (a->n != b->n || a->z != b->z || a->c != b->c || a->v != b->v)
        DIFF("nzcv A=%d%d%d%d B=%d%d%d%d", a->n, a->z, a->c, a->v, b->n, b->z, b->c, b->v);
    for (int i = 0; i < 32; i++)
        if (memcmp(&a->vr[i], &b->vr[i], 16))
            DIFF("v%-2d A=%016llx:%016llx B=%016llx:%016llx", i, (unsigned long long)a->vr[i].d[1], (unsigned long long)a->vr[i].d[0],
                 (unsigned long long)b->vr[i].d[1], (unsigned long long)b->vr[i].d[0]);
    if (a->fpsr != b->fpsr) DIFF("fpsr A=%08x B=%08x", a->fpsr, b->fpsr);
    if (a->fpcr != b->fpcr) DIFF("fpcr A=%08x B=%08x", a->fpcr, b->fpcr);
    for (int i = 0; i < BUF_SIZE; i += 8)
        if (memcmp(ma + i, mb + i, 8)) {
            uint64_t x, y; memcpy(&x, ma + i, 8); memcpy(&y, mb + i, 8);
            DIFF("mem[x28%+d] A=%016llx B=%016llx", i - BUF_SIZE / 2, (unsigned long long)x, (unsigned long long)y);
        }
    return bad;
}

static void dump_code(int n) {
    printf("  code (%d words; to disassemble: tests/jitfuzz/disasm.sh < this output):\n", n);
    for (int i = 0; i < n; i++) printf("    %4d: 0x%08x\n", i, g_code[i]);
}

static void fault(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    if ((sig == SIGABRT && g_guard) || (g_guard == 2 && sig != SIGABRT)) { g_guard = 0; siglongjmp(g_jb, 1); }
    if ((sig == SIGSEGV || sig == SIGBUS) && bridge_fault(sig, si, uc)) return;
    fprintf(stderr, "\njitfuzz: signal %d (address %p) in engine %s, seed %llu case %ld\n", sig, si->si_addr,
            g_cur_engine >= 0 ? g_engine_name[g_cur_engine] : "-", (unsigned long long)g_cur_seed, g_cur_case);
    fprintf(stderr, "  reproduce: build/jitfuzz --seed %llu --case %ld --count 1 --len %d --fp %d --dump\n",
            (unsigned long long)g_cur_seed, g_cur_case, g_cur_len, g_fp_pct);
    signal(sig, SIG_DFL); raise(sig);
}

int main(int argc, char **argv) {
    uint64_t seed = 1; long count = 1000, first = 0; int len = 32, repeat = 1, verbose = 0, dump = 0, stop = 0, inject = 0, hot = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--seed") && v) { seed = strtoull(v, NULL, 0); i++; }
        else if (!strcmp(a, "--count") && v) { count = strtol(v, NULL, 0); i++; }
        else if (!strcmp(a, "--case") && v) { first = strtol(v, NULL, 0); i++; }
        else if (!strcmp(a, "--len") && v) { len = atoi(v); i++; }
        else if (!strcmp(a, "--repeat") && v) { repeat = atoi(v); i++; }
        else if (!strcmp(a, "--fp") && v) { g_fp_pct = atoi(v); i++; }
        else if (!strcmp(a, "--extra") && v) { g_extra_pct = atoi(v); i++; }
        else if (!strcmp(a, "--branch") && v) { g_branch_pct = atoi(v); i++; }
        else if (!strcmp(a, "--raw") && v) { g_raw_pct = atoi(v); i++; }
        else if (!strcmp(a, "--unpred")) g_unpred = 1;
        else if (!strcmp(a, "--loops")) g_loops = 1;
        else if (!strcmp(a, "--ind")) g_ind = 1;
        else if (!strcmp(a, "--noprefilter")) g_noprefilter = 1;
        else if (!strcmp(a, "--rawmem") && v) { g_rawmem_pct = atoi(v); i++; }
        else if (!strcmp(a, "--hot") && v) { hot = atoi(v); i++; }
        else if (!strcmp(a, "--regs") && v) { g_rp = atoi(v); if (g_rp > 24) g_rp = 24; i++; }
        else if (!strcmp(a, "--vregs") && v) { g_vrp = atoi(v); if (g_vrp > 32) g_vrp = 32; i++; }
        else if (!strcmp(a, "--verbose") || !strcmp(a, "-v")) verbose = 1;
        else if (!strcmp(a, "--dump")) dump = 1;
        else if (!strcmp(a, "--stop")) stop = 1;
        else if (!strcmp(a, "--inject")) inject = 1;
        else { fprintf(stderr, "usage: %s [--seed N] [--count N] [--case K] [--len N] [--repeat N] [--fp PCT] [--verbose] [--dump] [--stop] [--inject]\n", argv[0]); return 2; }
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (len < 1) len = 1;
    if (len > MAX_LEN) len = MAX_LEN;
    if (repeat < 1) repeat = 1;
    if (g_fp_pct < 0) g_fp_pct = 0;
    if (g_fp_pct > 100) g_fp_pct = 100;
    if (g_raw_pct + g_rawmem_pct + g_extra_pct + g_fp_pct > 100 - g_branch_pct) { fprintf(stderr, "percentages too large\n"); return 2; }

    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = fault; sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    stack_t ss; ss.ss_sp = malloc(1 << 16); ss.ss_size = 1 << 16; ss.ss_flags = 0; sigaltstack(&ss, NULL);
    sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL); sigaction(SIGILL, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL); sigaction(SIGFPE, &sa, NULL);

    // translate on first sight (engine B is the interpreter for a block's first g_jit_hot runs)
    g_jit_hot = hot;
    bridge_init();
    g_cpu = cpu_new(1 << 20);
    cur_cpu = g_cpu;

    // Guest code: readable, not executable on the host (like real guest __TEXT), registered as an image.
    g_code = mmap(NULL, CODE_SIZE, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    g_buf = mmap(NULL, BUF_SIZE, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    g_buf_init = malloc(BUF_SIZE); g_buf_a = malloc(BUF_SIZE);
    if (g_code == MAP_FAILED || g_buf == MAP_FAILED || !g_buf_init || !g_buf_a) { perror("jitfuzz: mmap"); return 1; }
    Image *im = calloc(1, sizeof *im);
    snprintf(im->path, sizeof im->path, "jitfuzz-code");
    im->header = (uint64_t)g_code;
    im->text_lo = (uint64_t)g_code; im->text_hi = (uint64_t)g_code + CODE_SIZE;
    im->code[0].lo = im->text_lo; im->code[0].hi = im->text_hi; im->ncode = 1;
    g_images[g_nimages++] = im;

    long mismatches = 0, skipped = 0;
    CPU init, ra, rb;
    for (long k = first; k < first + count; k++) {
        uint64_t cs = seed * 1000003ull + (uint64_t)k;
        g_cur_seed = seed; g_cur_case = k; g_cur_len = len;
        rnd_seed(cs);
        if (g_rp) { int p[24]; for (int i = 0; i < 24; i++) p[i] = i; for (int i = 0; i < g_rp; i++) { int j = i + (int)R(24 - i); int t = p[i]; p[i] = p[j]; p[j] = t; g_gpool[i] = p[i]; } }
        if (g_vrp) { int p[32]; for (int i = 0; i < 32; i++) p[i] = i; for (int i = 0; i < g_vrp; i++) { int j = i + (int)R(32 - i); int t = p[i]; p[i] = p[j]; p[j] = t; g_vpool[i] = p[i]; } }
        int n = generate(g_code, len);
        if ((g_raw_pct || g_rawmem_pct) && !g_noprefilter) {   // replace data-processing words the interpreter rejects by NOPs
            static CPU scratch; int nullfd = open("/dev/null", O_WRONLY), saved = dup(2); dup2(nullfd, 2);
            for (int i = 0; i < g_pool_start; i++) {
                unsigned cl = (g_code[i] >> 25) & 0xf;
                if (cl != 5 && cl != 8 && cl != 9 && cl != 0xd && cl != 4 && cl != 6 && cl != 0xc && cl != 0xe) continue;
                if (i > 0 && (g_code[i] & 0xff000000) == 0x58000000 && (g_code[i] & 31) == 30) continue;
                if ((cl & 5) == 4 && (g_code[i] & 0x3b000000) == 0x18000000) continue;   // literal loads
                scratch = *g_cpu; scratch.x[26] = 0x100; scratch.x[27] = scratch.x[28] = (uint64_t)g_buf + BUF_SIZE / 2; scratch.sp = (uint64_t)g_buf + BUF_SIZE / 4;
                if (sigsetjmp(g_jb, 1)) { g_code[i] = 0xD503201F; continue; }
                g_guard = 2; a64_exec_one(&scratch, g_code[i], (uint64_t)&g_code[i]); g_guard = 0;
            }
            dup2(saved, 2); close(saved); close(nullfd);
        }
        cpu_code_changed((uint64_t)g_code, (uint64_t)(g_code + n));
        memset(&init, 0, sizeof init);
        random_state(&init);
        for (int i = 0; i < BUF_SIZE; i += 8) { uint64_t v = R(4) ? rnd() : interesting64(); memcpy(g_buf_init + i, &v, 8); }
        if (dump) { printf("case %ld:\n", k); dump_code(n); }

        run_engine(1, &init, &ra);
        int a_ab = g_aborted;
        if (a_ab) {
            skipped++;
            if (g_noprefilter) {
                int nullfd = open("/dev/null", O_WRONLY), saved = dup(2); dup2(nullfd, 2);
                run_engine(0, &init, &rb);
                dup2(saved, 2); close(saved); close(nullfd);
                if (!g_aborted) { printf("ACCEPTS-INVALID case %ld: interpreter aborted, engine B did not:", k); for (int i = 0; i < n; i++) printf(" %08x", g_code[i]); printf("\n"); mismatches++; }
            }
            continue;
        }
        memcpy(g_buf_a, g_buf, BUF_SIZE);
        int bad = 0;
        for (int r = 0; r < repeat && !bad; r++) {
            run_engine(0, &init, &rb);
            if (inject) {
                unsigned w = R(6), bit = R(64);
                if (w == 0) rb.x[R(31)] ^= 1ull << bit;
                else if (w == 1) rb.vr[R(32)].d[R(2)] ^= 1ull << bit;
                else if (w == 2) rb.c ^= 1;
                else if (w == 3) rb.fpsr ^= 1u << R(5);
                else if (w == 4) rb.sp ^= 16;
                else g_buf[R(BUF_SIZE)] ^= 1u << (bit & 7);
            }
            bad = compare(&ra, &rb, g_buf_a, g_buf, 0) + (g_aborted ? 1000 : 0);
            if (g_aborted) printf("engine B aborted where the interpreter did not\n");
            if (bad) {
                mismatches++;
                printf("MISMATCH seed %llu case %ld (run %d of engine B): %d difference(s)\n", (unsigned long long)seed, k, r + 1, bad);
                compare(&ra, &rb, g_buf_a, g_buf, 1);
                if (verbose || stop) dump_code(n);
                printf("  reproduce: build/jitfuzz --seed %llu --case %ld --count 1 --len %d --fp %d --verbose\n",
                       (unsigned long long)seed, k, len, g_fp_pct);
            }
        }
        if (bad && stop) break;
        if (verbose && !bad) printf("case %ld ok (%d words)\n", k, n);
    }
    printf("jitfuzz: seed %llu, %ld sequences of %d items, engine B run %dx each: %ld mismatch(es), %ld skipped (interpreter aborted)\n",
           (unsigned long long)seed, count, len, repeat, mismatches, skipped);
    return mismatches != 0;
}
