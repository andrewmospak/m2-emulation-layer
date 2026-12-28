// Every FP/SIMD form the JIT translates natively, over a table of special values, under several
// FPCR modes: prints result bits and FPSR per case. The output must be identical under the JIT
// (default tiering and A64RUN_JIT_HOT=0) and the interpreter.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
typedef uint64_t u64; typedef uint32_t u32;
typedef struct { u64 lo, hi; } V128;
static const u64 SD[] = { 0, 0x8000000000000000ull, 1, 0x800fffffffffffffull, 0x000fffffffffffffull, 0x0010000000000000ull,
    0x8010000000000000ull, 0x0010000000000001ull, 0x3ff0000000000000ull, 0xbff0000000000000ull, 0x3fe0000000000000ull,
    0x3ff8000000000000ull, 0xc004000000000000ull, 0x4004000000000000ull, 0x7fefffffffffffffull, 0xffefffffffffffffull,
    0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000000000ull, 0xfff8000000000123ull, 0x7ff0000000000001ull,
    0xfff4000000000abcull, 0x41e0000000000000ull, 0xc1e0000000000000ull, 0x41dfffffffc00000ull, 0xc1e0000000200000ull,
    0x43e0000000000000ull, 0xc3e0000000000000ull, 0x43f0000000000000ull, 0x3fefffffffffffffull, 0x3ff0000000000001ull,
    0x4330000000000001ull, 0x432fffffffffffffull, 0x3ca0000000000000ull, 0x36a0000000000000ull, 0x380fffffe0000000ull,
    0x3810000000000000ull, 0x380ffffff0000000ull, 0x47efffffe0000000ull, 0x47efffffefffffffull, 0x47effffff0000000ull,
    0x3ff0000010000000ull, 0x3ff0000030000000ull, 0x4000000000000000ull, 0x400921fb54442d18ull };
static const u32 SS[] = { 0, 0x80000000u, 1, 0x807fffffu, 0x007fffffu, 0x00800000u, 0x80800000u, 0x00800001u, 0x3f800000u,
    0xbf800000u, 0x3f000000u, 0x3fc00000u, 0xc0200000u, 0x40200000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00123u, 0x7f800001u, 0xffa00abcu, 0x4f000000u, 0xcf000000u, 0x4effffffu, 0xcf000001u, 0x5f000000u,
    0xdf000000u, 0x5f800000u, 0x3f7fffffu, 0x3f800001u, 0x4b000001u, 0x4affffffu, 0x34000000u, 0x00400000u, 0x0c800000u,
    0x3f7ffffeu, 0x40490fdbu, 0x4f800000u, 0xcf7fffffu };
#define NSD (int)(sizeof SD / sizeof SD[0])
#define NSS (int)(sizeof SS / sizeof SS[0])
static u64 h = 1469598103934665603ull; static int verbose;
static void mix(u64 v) { h = (h ^ v) * 1099511628211ull; }
static inline u64 rd_fpsr(void) { u64 v; __asm__ volatile("mrs %0, fpsr" : "=r"(v)); return v; }
static inline void wr_fpsr(u64 v) { __asm__ volatile("msr fpsr, %0" :: "r"(v)); }
static inline void wr_fpcr(u64 v) { __asm__ volatile("msr fpcr, %0" :: "r"(v)); }
static const char *g_name; static int g_line;
static void out(u64 a, u64 b, u64 r0, u64 r1, u64 f) {
    mix(r0); mix(r1); mix(f);
    if (verbose) printf("%s %016llx %016llx -> %016llx %016llx fpsr %llx\n", g_name, (unsigned long long)a, (unsigned long long)b, (unsigned long long)r0, (unsigned long long)r1, (unsigned long long)f);
    g_line++;
}
// two-operand ops on d / s registers (results in the full V register)
#define OP2(name, insn, T)                                                                     \
    static __attribute__((noinline)) void name(u64 a, u64 b, u64 c, V128 *r) {               \
        __asm__ volatile("fmov d0, %2\n fmov d1, %3\n fmov d2, %4\n mov v0.d[1], %3\n mov v1.d[1], %2\n mov v2.d[1], %4\n" insn "\n stp q3, q4, [%1]" \
                         : "=m"(*r) : "r"(r), "r"(a), "r"(b), "r"(c) : "v0", "v1", "v2", "v3", "v4", "memory"); }
OP2(fmax_d, "movi v3.2d, #0\n fmax d3, d0, d1\n movi v4.2d, #0", d)
OP2(fmin_d, "movi v3.2d, #0\n fmin d3, d0, d1\n movi v4.2d, #0", d)
OP2(fmaxnm_d, "movi v3.2d, #0\n fmaxnm d3, d0, d1\n movi v4.2d, #0", d)
OP2(fminnm_d, "movi v3.2d, #0\n fminnm d3, d0, d1\n movi v4.2d, #0", d)
OP2(fmax_s, "mov v3.16b, v2.16b\n fmax s3, s0, s1\n movi v4.2d, #0", s)
OP2(fmin_s, "mov v3.16b, v2.16b\n fmin s3, s0, s1\n movi v4.2d, #0", s)
OP2(fmaxnm_s, "mov v3.16b, v2.16b\n fmaxnm s3, s0, s1\n movi v4.2d, #0", s)
OP2(fminnm_s, "mov v3.16b, v2.16b\n fminnm s3, s0, s1\n movi v4.2d, #0", s)
OP2(fnmul_d, "fnmul d3, d0, d1\n movi v4.2d, #0", d)
OP2(fnmul_s, "fnmul s3, s0, s1\n movi v4.2d, #0", s)
OP2(fadd_d, "fadd d3, d0, d1\n fsub d4, d0, d1", d)
OP2(fmul_d, "fmul d3, d0, d1\n fdiv d4, d0, d1", d)
OP2(fadd_s, "fadd s3, s0, s1\n fsub s4, s0, s1", s)
OP2(fmul_s, "fmul s3, s0, s1\n fdiv s4, s0, s1", s)
OP2(fmadd_d, "fmadd d3, d0, d1, d2\n fnmsub d4, d0, d1, d2", d)
OP2(fmsub_s, "fmsub s3, s0, s1, s2\n fnmadd s4, s0, s1, s2", s)
OP2(vmax_2d, "fmax v3.2d, v0.2d, v1.2d\n fminnm v4.2d, v0.2d, v1.2d", d)
OP2(vmin_2d, "fmin v3.2d, v0.2d, v1.2d\n fmaxnm v4.2d, v0.2d, v1.2d", d)
OP2(vmax_4s, "fmax v3.4s, v0.4s, v1.4s\n fminnm v4.4s, v0.4s, v1.4s", s)
OP2(vmin_2s, "movi v3.2d, #0\n fmin v3.2s, v0.2s, v1.2s\n fmaxnm v4.2s, v0.2s, v1.2s", s)
OP2(vfaddp_4s, "faddp v3.4s, v0.4s, v1.4s\n faddp v4.2d, v0.2d, v1.2d", s)
OP2(sfaddp, "faddp d3, v0.2d\n faddp s4, v1.2s", d)
OP2(vadd_2s, "fadd v3.2s, v0.2s, v1.2s\n fmul v4.2s, v0.2s, v1.2s", s)
OP2(vsub_4s, "fsub v3.4s, v0.4s, v1.4s\n fdiv v4.4s, v0.4s, v1.4s", s)
OP2(vadd_2d, "fadd v3.2d, v0.2d, v1.2d\n fmul v4.2d, v0.2d, v1.2d", d)
OP2(vfmla_4s, "mov v3.16b, v2.16b\n fmla v3.4s, v0.4s, v1.4s\n mov v4.16b, v2.16b\n fmls v4.4s, v0.4s, v1.4s", s)
OP2(vfmla_2d, "mov v3.16b, v2.16b\n fmla v3.2d, v0.2d, v1.2d\n mov v4.16b, v2.16b\n fmls v4.2d, v0.2d, v1.2d", d)
OP2(vfmla_2s, "mov v3.16b, v2.16b\n fmla v3.2s, v0.2s, v1.2s\n mov v4.16b, v2.16b\n fmls v4.2s, v0.2s, v1.2s", s)
OP2(elem_4s, "fmul v3.4s, v0.4s, v1.s[1]\n mov v4.16b, v2.16b\n fmla v4.4s, v0.4s, v1.s[3]", s)
OP2(elem_2d, "fmul v3.2d, v0.2d, v1.d[1]\n mov v4.16b, v2.16b\n fmls v4.2d, v0.2d, v1.d[0]", d)
OP2(elem_2s, "fmul v3.2s, v0.2s, v1.s[2]\n mov v4.16b, v2.16b\n fmla v4.2s, v0.2s, v1.s[0]", s)
OP2(fcm_4s, "fcmeq v3.4s, v0.4s, v1.4s\n fcmgt v4.4s, v0.4s, v1.4s", s)
OP2(fcm2_4s, "fcmge v3.4s, v0.4s, v1.4s\n fcmge v4.2d, v0.2d, v1.2d", s)
OP2(fcmz_4s, "fcmgt v3.4s, v0.4s, #0.0\n fcmle v4.4s, v0.4s, #0.0", s)
OP2(fcmz2_2d, "fcmlt v3.2d, v0.2d, #0.0\n fcmeq v4.2d, v0.2d, #0.0", d)
OP2(fcmz3_2s, "movi v3.2d, #0\n fcmge v3.2s, v0.2s, #0.0\n fcmeq v4.2s, v1.2s, #0.0", s)
OP2(frint_d, "frintn d3, d0\n frintp d4, d1\n mov v3.d[1], v4.d[0]\n frintm d4, d0", d)
OP2(frint2_d, "frintz d3, d0\n frintx d4, d1\n mov v3.d[1], v4.d[0]\n frinti d4, d0", d)
OP2(frint_s, "frintn s3, s0\n frintp s4, s1\n mov v3.s[1], v4.s[0]\n frintm s4, s0", s)
OP2(frint2_s, "frintz s3, s0\n frintx s4, s1\n mov v3.s[1], v4.s[0]\n frinti s4, s0", s)
OP2(fcvt_ds, "fcvt s3, d0\n fcvt d4, s1", d)
OP2(fcvt_sd, "fcvt d3, s0\n fcvt s4, d1", s)
OP2(fcvtl, "fcvtl v3.2d, v0.2s\n fcvtl2 v4.2d, v1.4s", s)
OP2(fcvtn, "mov v3.16b, v2.16b\n fcvtn v3.2s, v0.2d\n mov v4.16b, v2.16b\n fcvtn2 v4.4s, v1.2d", d)
OP2(fcvtzs_v, "fcvtzs v3.4s, v0.4s\n movi v4.2d, #0\n fcvtzs v4.2s, v1.2s", s)
OP2(scvtf_v, "scvtf v3.4s, v0.4s\n ucvtf v4.4s, v1.4s", s)
OP2(scvtf_v2, "movi v3.2d, #0\n ucvtf v3.2s, v0.2s\n scvtf v4.2s, v1.2s", s)
OP2(scvtf_fx, "scvtf v3.4s, v0.4s, #1\n ucvtf v4.4s, v1.4s, #32", s)
OP2(scvtf_fx2, "ucvtf v3.4s, v0.4s, #7\n scvtf v4.2s, v1.2s, #31", s)
OP2(fcmp_d, "fcmp d0, d1\n mrs x9, nzcv\n fmov d3, x9\n fcmpe d0, #0.0\n mrs x9, nzcv\n fmov d4, x9", d)
OP2(fcmp_s, "fcmp s0, s1\n cset w9, gt\n fmov s3, w9\n fcmpe s1, s0\n cset w9, mi\n fmov s4, w9", s)
OP2(fsqrt_ds, "fsqrt d3, d0\n fsqrt s4, s1", d)
OP2(fabsneg, "fabs v3.4s, v0.4s\n fneg v4.2d, v1.2d", d)
// integer <-> FP (scalar)
#define OPI(name, insn)                                                                          \
    static __attribute__((noinline)) void name(u64 a, u64 b, u64 c, V128 *r) { (void)c;        \
        __asm__ volatile("fmov d0, %2\n fmov d1, %3\n mov x10, %2\n mov x11, %3\n" insn "\n stp q3, q4, [%1]" \
                         : "=m"(*r) : "r"(r), "r"(a), "r"(b) : "v0", "v1", "v3", "v4", "x9", "x10", "x11", "memory"); }
OPI(fcvtzs_xd, "fcvtzs x9, d0\n fmov d3, x9\n fcvtzs w9, d1\n fmov d4, x9")
OPI(fcvtzs_xs, "fcvtzs x9, s0\n fmov d3, x9\n fcvtzs w9, s1\n fmov d4, x9")
OPI(fcvtzu_xd, "fcvtzu x9, d0\n fmov d3, x9\n fcvtzu w9, s1\n fmov d4, x9")
OPI(scvtf_xd, "scvtf d3, x10\n ucvtf d4, x11")
OPI(scvtf_ws, "scvtf s3, w10\n ucvtf s4, w11\n scvtf s5, x10\n mov v3.s[1], v5.s[0]\n ucvtf s5, x11\n mov v4.s[1], v5.s[0]")
OPI(scvtf_wd, "scvtf d3, w10\n ucvtf d4, w11")
typedef void (*Fn)(u64, u64, u64, V128 *);
static const struct { const char *n; Fn f; int sgl; } ops[] = {
#define E(n, s) { #n, n, s },
    E(fmax_d,0) E(fmin_d,0) E(fmaxnm_d,0) E(fminnm_d,0) E(fmax_s,1) E(fmin_s,1) E(fmaxnm_s,1) E(fminnm_s,1) E(fnmul_d,0) E(fnmul_s,1)
    E(fadd_d,0) E(fmul_d,0) E(fadd_s,1) E(fmul_s,1) E(fmadd_d,0) E(fmsub_s,1) E(vmax_2d,0) E(vmin_2d,0) E(vmax_4s,1) E(vmin_2s,1)
    E(vfaddp_4s,1) E(sfaddp,0) E(vadd_2s,1) E(vsub_4s,1) E(vadd_2d,0) E(vfmla_4s,1) E(vfmla_2d,0) E(vfmla_2s,1) E(elem_4s,1) E(elem_2d,0) E(elem_2s,1)
    E(fcm_4s,1) E(fcm2_4s,1) E(fcmz_4s,1) E(fcmz2_2d,0) E(fcmz3_2s,1) E(frint_d,0) E(frint2_d,0) E(frint_s,1) E(frint2_s,1) E(fcvt_ds,0) E(fcvt_sd,1)
    E(fcvtl,1) E(fcvtn,0) E(fcvtzs_v,1) E(scvtf_v,1) E(scvtf_v2,1) E(scvtf_fx,1) E(scvtf_fx2,1) E(fcmp_d,0) E(fcmp_s,1) E(fsqrt_ds,0) E(fabsneg,0)
    E(fcvtzs_xd,0) E(fcvtzs_xs,1) E(fcvtzu_xd,0) E(scvtf_xd,0) E(scvtf_ws,1) E(scvtf_wd,0)
};
static u64 val(int sgl, int i, int j) {   // a 64-bit operand: two singles (i, j) or one double
    if (sgl) return (u64)SS[i % NSS] | ((u64)SS[j % NSS] << 32);
    return SD[i % NSD];
}
int main(int argc, char **argv) {
    verbose = argc > 1;
    static const u64 fpcrs[] = { 0, 1u << 25, 1u << 24, 1u << 22, 2u << 22, 3u << 22, (1u << 24) | (1u << 25) | (1u << 22) };
    int nf = sizeof fpcrs / sizeof fpcrs[0];
    for (int m = 0; m < nf; m++) {
        for (unsigned o = 0; o < sizeof ops / sizeof ops[0]; o++) {
            u64 h0 = h; int sgl = ops[o].sgl; int n = sgl ? NSS : NSD;
            g_name = ops[o].n;
            for (int rep = 0; rep < 3; rep++)             // the first passes warm up the translation
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
                u64 a = val(sgl, i, j), b = val(sgl, j, i * 7 + 3), c = val(sgl, (i + j) % n, i);
                V128 r[2];
                wr_fpcr(fpcrs[m]); wr_fpsr(0);
                ops[o].f(a, b, c, r);
                u64 f = rd_fpsr();
                wr_fpcr(0);
                if (rep == 2) out(a, b, r[0].lo ^ (r[0].hi * 3), r[1].lo ^ (r[1].hi * 5), f);
            }
            printf("fpcr %08llx %-10s %016llx\n", (unsigned long long)fpcrs[m], ops[o].n, (unsigned long long)(h ^ h0));
        }
    }
    printf("total %016llx (%d cases)\n", (unsigned long long)h, g_line);
    return 0;
}
