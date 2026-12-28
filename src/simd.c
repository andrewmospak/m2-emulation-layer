// AArch64 floating point and Advanced SIMD (NEON), with the extensions Apple cores implement:
// FP16 arithmetic, dot product, RDM, complex numbers, AES/SHA1/SHA256/SHA512 and SHA3, plus SM3/SM4.
#include "a64.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <xmmintrin.h>
// Host FP flags become the guest's FPSR flags, so the compiler must not speculate or reorder FP
// operations across the MXCSR accesses.
#pragma STDC FENV_ACCESS ON

#define BITS(x, hi, lo) (((x) >> (lo)) & ((1ull << ((hi) - (lo) + 1)) - 1))
#define BIT(x, n) (((x) >> (n)) & 1)
static inline uint64_t sext(uint64_t v, int bits) { return (uint64_t)((int64_t)(v << (64 - bits)) >> (64 - bits)); }
static inline uint64_t rX(CPU *c, int r) { return r == 31 ? 0 : c->x[r]; }
static inline uint64_t rXSP(CPU *c, int r) { return r == 31 ? c->sp : c->x[r]; }
static inline void wX(CPU *c, int r, uint64_t v) { if (r != 31) c->x[r] = v; }
static inline void wXSP(CPU *c, int r, uint64_t v) { if (r == 31) c->sp = v; else c->x[r] = v; }

// ---- lane helpers (es = log2 bytes)
static inline uint64_t lane(const vreg_t *v, int es, int i) {
    switch (es) { case 0: return v->b[i]; case 1: return v->h[i]; case 2: return v->s[i]; default: return v->d[i]; }
}
static inline int64_t slane(const vreg_t *v, int es, int i) {
    switch (es) { case 0: return v->sb[i]; case 1: return v->sh[i]; case 2: return v->ss[i]; default: return v->sd[i]; }
}
static inline void setlane(vreg_t *v, int es, int i, uint64_t x) {
    switch (es) { case 0: v->b[i] = x; break; case 1: v->h[i] = x; break; case 2: v->s[i] = x; break; default: v->d[i] = x; break; }
}
static inline uint64_t emask(int es) { return es == 3 ? ~0ull : ((1ull << (8 << es)) - 1); }
// Write a vector result; Q=0 (and scalar results, built in a zeroed vreg) clear the upper 64 bits.
static inline void wV(CPU *c, int r, vreg_t v, int Q) { if (!Q) v.d[1] = 0; c->vr[r] = v; }
static inline void wS(CPU *c, int r, int es, uint64_t x) { c->vr[r].d[0] = x & emask(es); c->vr[r].d[1] = 0; }

#define FPCR_FZ16 (1u << 19)
#define FPCR_FZ   (1u << 24)
#define FPCR_DN   (1u << 25)
#define FPCR_HOST (FPCR_FZ | (3u << 22))   // RMode and FZ are carried out by the host MXCSR
#define FPSR_QC   (1u << 27)

// ---- host FP environment. FPCR.RMode and FPCR.FZ are mirrored into MXCSR (RC, FTZ+DAZ), so host
// arithmetic rounds and flushes the way the guest asked. Until a guest uses a non-default mode the
// MXCSR is left alone.
//
// FPSR cumulative exception flags are kept lazily. CPU.fpsr holds the flags already collected (and
// QC, which the integer saturation code sets directly); the flags raised since then are pending in
// the host MXCSR: host SSE arithmetic raises them there, the emulation raises the flags of the
// operations it computes in software there too (fpexc), and so does native code the guest calls.
// Native code may also compute with the x87 unit, whose status word is pending in the same way.
// Only `mrs fpsr` (and the fe* functions) look at the flags, through a64_fpsr_get, which folds the
// pending ones into CPU.fpsr; `msr fpsr` (a64_fpsr_set) drops them. FP instructions themselves
// do no bookkeeping.
// MXCSR.DE stands for FPSR.IDC: with FPCR.FZ set the host runs with DAZ, which never sets DE, so
// the only DE is ours (raised when an input is flushed); without DAZ the hardware's DE is dropped.
// Pending flags are therefore folded before the DAZ setting changes.
#define MX_IE 0x01u
#define MX_DE 0x02u
#define MX_ZE 0x04u
#define MX_OE 0x08u
#define MX_UE 0x10u
#define MX_PE 0x20u
#define MX_FLAGS 0x3fu
#define MX_DAZ 0x40u
static inline void fpexc(uint32_t mx) { _mm_setcsr(_mm_getcsr() | mx); }
// MXCSR/x87 flags -> FPSR IOC DZC OFC UFC IXC (bits 0-4), IDC (bit 7) when idc
static inline uint32_t mx_fpsr(uint32_t f, int idc) {
    return (f & 1) | ((f >> 1) & 0x1e) | ((f & MX_DE) && idc ? 0x80u : 0);
}
// Move the pending host flags into CPU.fpsr and clear them on the host.
static void fpsr_fold(CPU *c) {
    uint32_t mx = _mm_getcsr();
    if (mx & MX_FLAGS) { c->fpsr |= mx_fpsr(mx, mx & MX_DAZ); _mm_setcsr(mx & ~MX_FLAGS); }
    uint16_t sw; __asm__ volatile("fnstsw %0" : "=m"(sw));
    if (sw & 0x3d) { c->fpsr |= mx_fpsr(sw & 0x3d, 0); __asm__ volatile("fnclex"); }
}
int a64_fpcr_touched = 1;   // 1 at start: the first sync also drops flags the host raised before the guest ran
#define fpcr_touched a64_fpcr_touched
static __thread uint32_t fpcr_applied;
static void fp_sync_slow(CPU *c) {
    static const uint32_t rc[4] = { 0x0000, 0x4000, 0x2000, 0x6000 }; // RN, RP, RM, RZ
    static int started;
    uint32_t want = c->fpcr & FPCR_HOST;
    if (!started) {
        started = 1;
        _mm_setcsr(_mm_getcsr() & ~MX_FLAGS); __asm__ volatile("fnclex");
        if (!want && !fpcr_applied) { fpcr_touched = 0; return; }
    }
    fpcr_touched = 1;
    if (want == fpcr_applied) return;
    fpsr_fold(c);                  // flags raised under the old DAZ setting are read with it
    uint32_t mx = (_mm_getcsr() & ~0xe040u) | rc[(want >> 22) & 3];
    if (want & FPCR_FZ) mx |= 0x8040;
    _mm_setcsr(mx);
    // native libc code (printf's decimal conversion, libm) also consults the x87 rounding control
    uint16_t cw; __asm__ volatile("fnstcw %0" : "=m"(cw));
    static const uint16_t x87rc[4] = { 0x000, 0x800, 0x400, 0xc00 };   // RN, RP(up), RM(down), RZ
    cw = (cw & ~0xc00) | x87rc[(want >> 22) & 3];
    __asm__ volatile("fldcw %0" : : "m"(cw));
    fpcr_applied = want;
}
static inline void fp_sync(CPU *c) { if (__builtin_expect((c->fpcr & FPCR_HOST) | fpcr_touched, 0)) fp_sync_slow(c); }
// Called by the bridge before native code runs, so native math sees the guest's FPCR.
void a64_fp_sync(CPU *c) { fp_sync(c); }
void a64_fp_save(A64FpSave *s) {
    s->mx = _mm_getcsr(); __asm__ volatile("fnstcw %0" : "=m"(s->cw)); s->applied = fpcr_applied;
}
void a64_fp_restore(const A64FpSave *s) {
    _mm_setcsr(s->mx & ~MX_FLAGS); __asm__ volatile("fnclex; fldcw %0" : : "m"(s->cw)); fpcr_applied = s->applied;
}
// After a longjmp back into a level (a signal handler redirected it): _longjmp restored the MXCSR
// and x87 control word saved at its _setjmp, which need not match fpcr_applied any more. Drop the
// host flags (they belong to that older state) and apply c->fpcr again; FPSR becomes fpsr.
void a64_fp_resume(CPU *c, uint32_t fpsr) {
    _mm_setcsr(_mm_getcsr() & ~MX_FLAGS); __asm__ volatile("fnclex");
    fpcr_applied = ~0u;            // matches no FPCR: fp_sync_slow applies c->fpcr in full
    if (fpcr_touched || (c->fpcr & FPCR_HOST)) fp_sync_slow(c);
    else fpcr_applied = 0;         // no FPCR was ever applied: the host state is the default one
    _mm_setcsr(_mm_getcsr() & ~MX_FLAGS); __asm__ volatile("fnclex");
    c->fpsr = fpsr;
}
// FPSR as `mrs fpsr` reads it, with every pending host flag folded in.
uint32_t a64_fpsr_get(CPU *c) { fp_sync(c); fpsr_fold(c); return c->fpsr; }
// FPSR of this thread as it was when a signal interrupted it, from the MXCSR and x87 status word the
// host saved in the signal context (the handler itself may run with other host flags).
uint32_t a64_fpsr_at(CPU *c, uint32_t mx, uint32_t sw) {
    return c->fpsr | mx_fpsr(mx & MX_FLAGS, mx & MX_DAZ) | mx_fpsr(sw & 0x3d, 0);
}
// `msr fpsr`: the guest redefines its flags, so the pending host ones are dropped.
void a64_fpsr_set(CPU *c, uint32_t v) {
    fp_sync(c);
    _mm_setcsr(_mm_getcsr() & ~MX_FLAGS); __asm__ volatile("fnclex");
    c->fpsr = v;
}
// Rounding mode of FPCR, Arm encoding: 0 RN, 1 RP, 2 RM, 3 RZ.
static inline int fp_rm(uint32_t fpcr) { return (fpcr >> 22) & 3; }

// ---- FP values are handled as raw bits; es: 1 half, 2 single, 3 double
static inline int f_fb(int es) { return es == 1 ? 10 : es == 2 ? 23 : 52; }
static inline int f_bias(int es) { return es == 1 ? 15 : es == 2 ? 127 : 1023; }
static inline uint64_t f_sign(int es) { return 1ull << ((8 << es) - 1); }
static inline uint64_t f_fracm(int es) { return (1ull << f_fb(es)) - 1; }
static inline uint64_t f_expm(int es) { return (f_sign(es) - 1) & ~f_fracm(es); }
static inline uint64_t f_qbit(int es) { return 1ull << (f_fb(es) - 1); }
static inline int f_isnan(uint64_t v, int es) { return (v & f_expm(es)) == f_expm(es) && (v & f_fracm(es)); }
static inline int f_issnan(uint64_t v, int es) { return f_isnan(v, es) && !(v & f_qbit(es)); }
static inline int f_isqnan(uint64_t v, int es) { return f_isnan(v, es) && (v & f_qbit(es)); }
static inline int f_isinf(uint64_t v, int es) { return (v & ~f_sign(es)) == f_expm(es); }
static inline int f_iszero(uint64_t v, int es) { return !(v & ~f_sign(es)); }
static inline uint64_t f_defnan(int es) { return f_expm(es) | f_qbit(es); }
static inline uint64_t f_one(int es) { return (uint64_t)f_bias(es) << f_fb(es); }
static inline uint64_t f_two(int es) { return f_one(es) + (1ull << f_fb(es)); }
// FPCR.FZ (FZ16 for half): denormal inputs are read as zero
// (FPUnpack; flushing a single or double input raises Input Denormal, FZ16 flushing raises nothing)
static inline uint64_t f_flush(uint64_t v, int es, uint32_t fpcr) {
    if (__builtin_expect(!(v & f_expm(es)) && (v & f_fracm(es)) && (fpcr & (es == 1 ? FPCR_FZ16 : FPCR_FZ)), 0)) {
        if (es != 1) fpexc(MX_DE);
        return v & f_sign(es);
    }
    return v;
}

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

static double h2d(uint64_t h) { // exact
    uint64_t s = (h & 0x8000) << 48, e = (h >> 10) & 31, m = h & 0x3ff;
    if (e == 31) return u2d(s | 0x7ff0000000000000ull | (m << 42));
    if (e) return u2d(s | ((e + 1008) << 52) | (m << 42));
    double v = (double)m * 0x1p-24;
    return s ? -v : v;
}

// FPRound: round (-1)^sign * mag * 2^exp2 (exact) to format es and raise its exceptions.
// rm: 0 RN, 1 RP, 2 RM, 3 RZ, 4 round to odd. fz: flush a result that is tiny before rounding to zero.
static uint64_t fp_pack(int sign, uint64_t mag, int exp2, int es, int rm, int fz) {
    int fb = f_fb(es), bias = f_bias(es);
    uint64_t s = sign ? f_sign(es) : 0, q;
    if (!mag) return s;
    int e = 63 - __builtin_clzll(mag) + exp2;              // value is in [2^e, 2^(e+1))
    int tiny = e < 1 - bias;
    if (tiny && fz) { fpexc(MX_UE); return s; }            // flush to zero: Underflow, not Inexact
    int lsb = (tiny ? 1 - bias : e) - fb;                  // weight of the result's last bit
    int drop = lsb - exp2, inexact = 0;
    if (drop <= 0) q = mag << -drop;
    else {
        int cmp;                                           // cmp: remainder vs. half an ulp
        if (drop > 64) { q = 0; inexact = 1; cmp = -1; }
        else {
            unsigned __int128 m = mag, rem = m & (((unsigned __int128)1 << drop) - 1), half = (unsigned __int128)1 << (drop - 1);
            q = (uint64_t)(m >> drop); inexact = rem != 0; cmp = rem > half ? 1 : rem == half ? 0 : -1;
        }
        switch (rm) {
        case 0: q += cmp > 0 || (cmp == 0 && (q & 1)); break;
        case 1: q += inexact && !sign; break;
        case 2: q += inexact && sign; break;
        case 4: if (inexact) q |= 1; break;
        }
    }
    uint64_t bits = ((uint64_t)(lsb + fb + bias - 1) << fb) + q;  // the leading 1 of q carries into the exponent
    if (bits >= f_expm(es)) {
        bits = (rm == 0 || (rm == 1 && !sign) || (rm == 2 && sign)) ? f_expm(es) : f_expm(es) - 1;
        fpexc(MX_OE | MX_PE);
    } else if (inexact) fpexc(tiny ? MX_UE | MX_PE : MX_PE);
    return s | bits;
}
static uint64_t d2h(double x, int rm, int fz) {
    uint64_t u = d2u(x), m = u & ((1ull << 52) - 1); int sign = u >> 63, ef = (u >> 52) & 0x7ff;
    if (ef == 0x7ff) return (sign ? 0x8000 : 0) | 0x7c00 | (m ? 0x200 | (m >> 42) : 0);
    if (ef) m |= 1ull << 52; else ef = 1;
    return fp_pack(sign, m, ef - 1075, 1, rm, fz);
}
static inline double f2d(uint64_t v, int es) { return es == 3 ? u2d(v) : es == 2 ? (double)u2f((uint32_t)v) : h2d(v); }
// Exact double -> format es (integral values, so no rounding happens)
static inline uint64_t d2f(double x, int es) { return es == 3 ? d2u(x) : es == 2 ? f2u((float)x) : d2h(x, 0, 0); }

// ---- NaN propagation (FPProcessNaN/FPProcessNaNs/FPProcessNaNs3)
static inline uint64_t f_nanout(uint64_t v, int es, uint32_t fpcr) { return (fpcr & FPCR_DN) ? f_defnan(es) : v | f_qbit(es); }
static inline int fp_nan1(uint64_t a, int es, uint32_t fpcr, uint64_t *r) {
    if (!f_isnan(a, es)) return 0;
    if (f_issnan(a, es)) fpexc(MX_IE);
    *r = f_nanout(a, es, fpcr); return 1;
}
static inline int fp_nan2(uint64_t a, uint64_t b, int es, uint32_t fpcr, uint64_t *r) {
    int na = f_isnan(a, es), nb = f_isnan(b, es);
    if (!(na | nb)) return 0;
    int sa = f_issnan(a, es), sb = f_issnan(b, es);
    if (sa | sb) fpexc(MX_IE);
    *r = f_nanout(sa ? a : sb ? b : na ? a : b, es, fpcr); return 1;
}

enum { F_ADD, F_SUB, F_MUL, F_DIV, F_MAX, F_MIN, F_MAXNM, F_MINNM, F_MULX, F_RECPS, F_RSQRTS, F_ABD, F_NMUL };

static uint64_t fp_minmax(int op, uint64_t a, uint64_t b, int es, uint32_t fpcr) {
    int ismax = op == F_MAX || op == F_MAXNM; uint64_t r;
    a = f_flush(a, es, fpcr); b = f_flush(b, es, fpcr);
    if (op == F_MAXNM || op == F_MINNM) { // a lone quiet NaN loses against a number
        uint64_t inf = f_expm(es) | (ismax ? f_sign(es) : 0);
        int qa = f_isqnan(a, es), qb = f_isqnan(b, es);
        if (qa && !qb) a = inf; else if (qb && !qa) b = inf;
    }
    if (fp_nan2(a, b, es, fpcr, &r)) return r;
    double x = f2d(a, es), y = f2d(b, es);
    if (x == y) return ismax ? (a & b) : (a | b); // equal values differ at most in the sign of zero
    return (ismax ? x > y : x < y) ? a : b;
}

// ---- single/double arithmetic on the host
// Fused multiply-add with the FMA unit when there is one (libm's fma does not raise the right flags).
static int have_fma;
static inline float xfmaf(float a, float b, float c) {
    if (!__builtin_expect(have_fma, 1)) return fmaf(a, b, c);
    __asm__ volatile("vfmadd213ss %2, %1, %0" : "+x"(a) : "x"(b), "x"(c));
    return a;
}
static inline double xfma(double a, double b, double c) {
    if (!__builtin_expect(have_fma, 1)) return fma(a, b, c);
    __asm__ volatile("vfmadd213sd %2, %1, %0" : "+x"(a) : "x"(b), "x"(c));
    return a;
}
enum { H_ADD, H_SUB, H_MUL, H_DIV, H_RECPS, H_RSQRTS, H_FMA, H_CVT };
// FPRSqrtStepFused: (3 + x*y) / 2 with one rounding. Halving the larger operand is exact and keeps
// the intermediate from overflowing; when both are tiny the product only acts as a sticky bit.
static inline float rsqrts_s(float x, float y) {
    if (fabsf(x) < fabsf(y)) { float t = x; x = y; y = t; }
    return fabsf(x) >= 0x1p-125f ? xfmaf(x * 0.5f, y, 1.5f) : xfmaf(x, y, 3.0f) * 0.5f;
}
static inline double rsqrts_d(double x, double y) {
    if (fabs(x) < fabs(y)) { double t = x; x = y; y = t; }
    return fabs(x) >= 0x1p-1021 ? xfma(x * 0.5, y, 1.5) : xfma(x, y, 3.0) * 0.5;
}
// es: result format (2 single, 3 double); H_CVT converts the double a to single; H_FMA is acc + a*b.
static inline __attribute__((always_inline)) uint64_t hw_op(int op, uint64_t a, uint64_t b, uint64_t acc, int es) {
    if (es == 2) {
        float x = u2f((uint32_t)a), y = u2f((uint32_t)b), o;
        switch (op) {
        case H_ADD: o = x + y; break;
        case H_SUB: o = x - y; break;
        case H_DIV: o = x / y; break;
        case H_RECPS: o = xfmaf(x, y, 2.0f); break;
        case H_RSQRTS: o = rsqrts_s(x, y); break;
        case H_FMA: o = xfmaf(x, y, u2f((uint32_t)acc)); break;
        case H_CVT: o = (float)u2d(a); break;
        default: o = x * y; break;
        }
        return f2u(o);
    }
    double x = u2d(a), y = u2d(b), o;
    switch (op) {
    case H_ADD: o = x + y; break;
    case H_SUB: o = x - y; break;
    case H_DIV: o = x / y; break;
    case H_RECPS: o = xfma(x, y, 2.0); break;
    case H_RSQRTS: o = rsqrts_d(x, y); break;
    case H_FMA: o = xfma(x, y, u2d(acc)); break;
    default: o = x * y; break;
    }
    return d2u(o);
}
// Is the exact result of an operation that the host rounded to +-min normal below min normal?
// (Arm detects tininess before rounding, x86 after.) Redo it rounding toward zero.
static int hw_tiny(int op, uint64_t a, uint64_t b, uint64_t acc, int es) {
    uint32_t mx = _mm_getcsr();
    _mm_setcsr((mx & ~0xe000u) | 0x6000u);
    uint64_t r = hw_op(op, a, b, acc, es);
    _mm_setcsr(mx);
    return (r & ~f_sign(es)) < (1ull << f_fb(es));
}
// Host op with the inputs already unpacked (flushed, NaNs handled), raising the flags FPRound would.
static inline __attribute__((always_inline)) uint64_t hw_round(int op, uint64_t a, uint64_t b, uint64_t acc, int es, uint32_t fpcr) {
    uint64_t sg = f_sign(es), mn = 1ull << f_fb(es);
    if (!(fpcr & FPCR_FZ)) {
        uint64_t r = hw_op(op, a, b, acc, es);
        if (__builtin_expect((r & ~sg) == mn, 0) && hw_tiny(op, a, b, acc, es)) fpexc(MX_UE);
        return r;
    }
    // FZ: x86 FTZ raises Underflow and Inexact for a flushed result, Arm only Underflow
    uint32_t mx = _mm_getcsr();
    _mm_setcsr(mx & ~MX_FLAGS);
    uint64_t r = hw_op(op, a, b, acc, es);
    uint32_t f = _mm_getcsr() & MX_FLAGS;
    if (f & MX_UE) f &= ~MX_PE;
    else if ((r & ~sg) == mn && (f & MX_PE) && hw_tiny(op, a, b, acc, es)) { r &= sg; f = (f & ~MX_PE) | MX_UE; }
    _mm_setcsr(mx | f);
    return r;
}

// Fast path for single and double add, subtract, multiply, divide and fused multiply-add (H_FMA:
// acc + a*b) with FPCR.FZ clear: when no operand is a NaN and the result is neither a NaN nor
// +-min normal (where Arm and x86 tininess differ), the host result and the flags it raised are
// exactly what FPRound gives. Otherwise it returns 0 and the full emulation runs the operation again,
// which raises the same host flags a second time (harmlessly: they are sticky).
static inline __attribute__((always_inline)) int f_notnan(uint64_t v, int es) { return (v & ~f_sign(es)) <= f_expm(es); }
static inline __attribute__((always_inline)) int hw_fast(int op, uint64_t a, uint64_t b, uint64_t acc, int es, uint64_t *r) {
    if (!f_notnan(a, es) || !f_notnan(b, es) || (op == H_FMA && !f_notnan(acc, es))) return 0;
    uint64_t o = hw_op(op, a, b, acc, es), m = o & ~f_sign(es);
    *r = o;
    return m <= f_expm(es) && m != (1ull << f_fb(es));
}

static inline __attribute__((always_inline)) uint64_t fp_bin_es(int op, uint64_t a, uint64_t b, int es, uint32_t fpcr) {
    if (op >= F_MAX && op <= F_MINNM) return fp_minmax(op, a, b, es, fpcr);
    uint64_t r, sg = f_sign(es);
    if (op == F_RECPS || op == F_RSQRTS) a ^= sg;             // FPRecipStepFused negates op1 first
    a = f_flush(a, es, fpcr); b = f_flush(b, es, fpcr);
    if (fp_nan2(a, b, es, fpcr, &r)) return op == F_ABD ? r & ~sg : op == F_NMUL ? r ^ sg : r;
    if (op == F_MULX || op == F_RECPS || op == F_RSQRTS) {
        if ((f_isinf(a, es) && f_iszero(b, es)) || (f_iszero(a, es) && f_isinf(b, es)))
            return op == F_MULX ? ((a ^ b) & sg) | f_two(es) : op == F_RECPS ? f_two(es) : f_one(es) | f_qbit(es);
    }
    if (es != 1) {
        static const int hop[] = { [F_ADD] = H_ADD, [F_SUB] = H_SUB, [F_MUL] = H_MUL, [F_DIV] = H_DIV, [F_MULX] = H_MUL,
                                   [F_RECPS] = H_RECPS, [F_RSQRTS] = H_RSQRTS, [F_ABD] = H_SUB, [F_NMUL] = H_MUL };
        r = hw_round(hop[op], a, b, 0, es, fpcr);
    } else { // half: the double result is exact (or, for a quotient, rounds to the same half)
        double x = h2d(a), y = h2d(b), o;
        switch (op) {
        case F_ADD: o = x + y; break;
        case F_SUB: case F_ABD: o = x - y; break;
        case F_DIV: {                     // the only inexact one: d2h decides Inexact (none if it flushes)
            uint32_t mx = _mm_getcsr();
            o = x / y;
            _mm_setcsr((_mm_getcsr() & ~MX_PE) | (mx & MX_PE));
            break;
        }
        case F_RECPS: o = xfma(x, y, 2.0); break;
        case F_RSQRTS: o = xfma(x, y, 3.0) * 0.5; break;
        default: o = x * y; break;
        }
        r = d2h(o, fp_rm(fpcr), fpcr & FPCR_FZ16);
    }
    if (f_isnan(r, es)) r = f_defnan(es);                     // invalid operation on numbers
    if (op == F_ABD) r &= ~sg; else if (op == F_NMUL) r ^= sg;
    return r;
}
// Specialized for each format, so that the format-dependent masks and branches fold away.
static uint64_t fp_bin_h(int op, uint64_t a, uint64_t b, uint32_t fpcr) { return fp_bin_es(op, a, b, 1, fpcr); }
static uint64_t fp_bin_s(int op, uint64_t a, uint64_t b, uint32_t fpcr) { return fp_bin_es(op, a, b, 2, fpcr); }
static uint64_t fp_bin_d(int op, uint64_t a, uint64_t b, uint32_t fpcr) { return fp_bin_es(op, a, b, 3, fpcr); }
static inline uint64_t fp_bin(int op, uint64_t a, uint64_t b, int es, uint32_t fpcr) {
    return es == 3 ? fp_bin_d(op, a, b, fpcr) : es == 2 ? fp_bin_s(op, a, b, fpcr) : fp_bin_h(op, a, b, fpcr);
}

// FPMulAdd: acc + n*m, one rounding
static inline __attribute__((always_inline)) uint64_t fp_fma_es(uint64_t acc, uint64_t n, uint64_t m, int es, uint32_t fpcr) {
    acc = f_flush(acc, es, fpcr); n = f_flush(n, es, fpcr); m = f_flush(m, es, fpcr);
    int an = f_isnan(acc, es), nn = f_isnan(n, es), mn = f_isnan(m, es);
    if (an | nn | mn) {
        int sa = f_issnan(acc, es), sn = f_issnan(n, es), sm = f_issnan(m, es);
        if (sa | sn | sm) fpexc(MX_IE);
        if (f_isqnan(acc, es) && ((f_isinf(n, es) && f_iszero(m, es)) || (f_iszero(n, es) && f_isinf(m, es)))) { fpexc(MX_IE); return f_defnan(es); }
        uint64_t v = sa ? acc : sn ? n : sm ? m : an ? acc : nn ? n : m;
        return f_nanout(v, es, fpcr);
    }
    uint64_t r;
    if (es != 1) r = hw_round(H_FMA, n, m, acc, es, fpcr);
    else r = d2h(xfma(h2d(n), h2d(m), h2d(acc)), fp_rm(fpcr), fpcr & FPCR_FZ16);
    return f_isnan(r, es) ? f_defnan(es) : r;
}
static uint64_t fp_fma_h(uint64_t acc, uint64_t n, uint64_t m, uint32_t fpcr) { return fp_fma_es(acc, n, m, 1, fpcr); }
static uint64_t fp_fma_s(uint64_t acc, uint64_t n, uint64_t m, uint32_t fpcr) { return fp_fma_es(acc, n, m, 2, fpcr); }
static uint64_t fp_fma_d(uint64_t acc, uint64_t n, uint64_t m, uint32_t fpcr) { return fp_fma_es(acc, n, m, 3, fpcr); }
static inline uint64_t fp_fma(uint64_t acc, uint64_t n, uint64_t m, int es, uint32_t fpcr) {
    return es == 3 ? fp_fma_d(acc, n, m, fpcr) : es == 2 ? fp_fma_s(acc, n, m, fpcr) : fp_fma_h(acc, n, m, fpcr);
}

// FMLAL/FMLSL: single acc + half n * half m (the product is exact in single)
static uint64_t fp_cvt(uint64_t v, int from, int to, uint32_t fpcr);
static uint64_t fp_fmlal(uint64_t acc, uint64_t n, uint64_t m, uint32_t fpcr) {
    acc = f_flush(acc, 2, fpcr); n = f_flush(n, 1, fpcr); m = f_flush(m, 1, fpcr);
    int an = f_isnan(acc, 2), nn = f_isnan(n, 1), mn = f_isnan(m, 1);
    if (an | nn | mn) {
        if (f_isqnan(acc, 2) && ((f_isinf(n, 1) && f_iszero(m, 1)) || (f_iszero(n, 1) && f_isinf(m, 1)))) { fpexc(MX_IE); return f_defnan(2); }
        if (f_issnan(acc, 2) || f_issnan(n, 1) || f_issnan(m, 1)) fpexc(MX_IE);
        if (f_issnan(acc, 2)) return f_nanout(acc, 2, fpcr);
        if (f_issnan(n, 1)) return fp_cvt(n, 1, 2, fpcr);
        if (f_issnan(m, 1)) return fp_cvt(m, 1, 2, fpcr);
        if (an) return f_nanout(acc, 2, fpcr);
        return fp_cvt(nn ? n : m, 1, 2, fpcr);
    }
    return fp_fma(acc, fp_cvt(n, 1, 2, fpcr), fp_cvt(m, 1, 2, fpcr), 2, fpcr);
}

static uint64_t fp_sqrt(uint64_t a, int es, uint32_t fpcr) {
    uint64_t r;
    a = f_flush(a, es, fpcr);
    if (fp_nan1(a, es, fpcr, &r)) return r;
    if (f_iszero(a, es)) return a;
    if (a & f_sign(es)) { fpexc(MX_IE); return f_defnan(es); }
    if (es == 2) return f2u(sqrtf(u2f((uint32_t)a)));         // never tiny or huge: Inexact is all it raises
    if (es == 3) return d2u(sqrt(u2d(a)));
    return d2h(sqrt(h2d(a)), fp_rm(fpcr), 0);
}

// FP precision conversion (FCVT, FPConvert); NaNs keep sign and top payload bits
static uint64_t fp_cvt(uint64_t v, int from, int to, uint32_t fpcr) {
    if (f_isnan(v, from)) {
        if (f_issnan(v, from)) fpexc(MX_IE);
        if (fpcr & FPCR_DN) return f_defnan(to);
        uint64_t frac = (v & f_fracm(from)) << (52 - f_fb(from));
        return ((v & f_sign(from)) ? f_sign(to) : 0) | f_expm(to) | f_qbit(to) | (frac >> (52 - f_fb(to)));
    }
    if (from != 1) v = f_flush(v, from, fpcr);                // FPUnpackCV: half inputs ignore FZ16
    if (to == 3) return d2u(f2d(v, from));
    if (to == 2) return from == 3 ? hw_round(H_CVT, v, 0, 0, 2, fpcr) : f2u((float)h2d(v));
    return d2h(f2d(v, from), fp_rm(fpcr), 0);                 // FPRoundCV: half results ignore FZ16
}

// Round to an integral value, in the integer unit so that neither the host rounding mode nor
// host exceptions get involved. mode: 0 ties-even, 1 +inf, 2 -inf, 3 zero, 4 ties-away
static double fround(double v, int mode) {
    uint64_t u = d2u(v); int e = (int)((u >> 52) & 0x7ff) - 1023, sign = (int)(u >> 63);
    if (e >= 52) return v;                                   // already integral (or inf/NaN)
    if (e < 0) {                                             // |v| < 1: 0 or 1
        if (!(u << 1)) return v;
        int up = mode == 0 ? e == -1 && (u & ((1ull << 52) - 1)) : mode == 4 ? e == -1 : mode == 1 ? !sign : mode == 2 ? sign : 0;
        return u2d(((uint64_t)sign << 63) | (up ? 0x3ff0000000000000ull : 0));
    }
    uint64_t fm = (1ull << (52 - e)) - 1, rem = u & fm, half = 1ull << (51 - e), t = u & ~fm;
    if (!rem) return v;
    int up;
    switch (mode) {
    case 0: up = rem > half || (rem == half && (t & (fm + 1))); break;
    case 4: up = rem >= half; break;
    case 1: up = !sign; break;
    case 2: up = sign; break;
    default: up = 0; break;
    }
    return u2d(up ? t + fm + 1 : t);                          // a carry moves into the exponent
}
// FRINT*: exact (FRINTX) raises Inexact when the value changes
static uint64_t fp_rint(uint64_t a, int es, int mode, int exact, uint32_t fpcr) {
    uint64_t r;
    a = f_flush(a, es, fpcr);
    if (fp_nan1(a, es, fpcr, &r)) return r;
    if (f_isinf(a, es) || f_iszero(a, es)) return a;
    double v = f2d(a, es), t = fround(v, mode);
    if (exact && t != v) fpexc(MX_PE);
    return d2f(t, es);                                        // integral values convert back exactly
}
// FRINT32*/FRINT64* (FPRoundIntN): out of range, infinite and NaN inputs give the most negative
// integer and raise Invalid Operation
static uint64_t fp_rint_n(uint64_t a, int es, int mode, int bits, uint32_t fpcr) {
    double lim = u2d((uint64_t)(1023 + bits - 1) << 52);
    a = f_flush(a, es, fpcr);
    if (f_isnan(a, es) || f_isinf(a, es)) { fpexc(MX_IE); return d2f(-lim, es); }
    if (f_iszero(a, es)) return a;
    double v = f2d(a, es), t = fround(v, mode);
    if (t < -lim || t >= lim) { fpexc(MX_IE); return d2f(-lim, es); }
    if (t != v) fpexc(MX_PE);
    return d2f(t, es);
}

// FPToFixed: a (already unpacked) * 2^fbits -> integer of 'bits' bits with saturation
// (the result is sign-extended; callers mask)
static uint64_t f2int(uint64_t a, int es, int fbits, int mode, int bits, int uns) {
    if (f_isnan(a, es)) { fpexc(MX_IE); return 0; }
    double v = f2d(a, es);
    if (fbits && fabs(v) < 0x1p64) v *= u2d((uint64_t)(1023 + fbits) << 52);   // exact; larger values saturate anyway
    double t = fround(v, mode), lim = u2d((uint64_t)(1023 + bits - !uns) << 52);
    uint64_t r;
    if (uns ? t < 0 : t < -lim) { fpexc(MX_IE); return uns ? 0 : 0 - (1ull << (bits - 1)); }
    if (t >= lim) { fpexc(MX_IE); return uns ? (bits == 64 ? ~0ull : (1ull << bits) - 1) : (1ull << (bits - 1)) - 1; }
    if (t != v) fpexc(MX_PE);
    if (!uns) r = (uint64_t)(int64_t)t;
    else r = t >= 0x1p63 ? (uint64_t)(int64_t)(t - 0x1p63) ^ (1ull << 63) : (uint64_t)(int64_t)t;
    return r;
}
// FixedToFP: integer (64-bit, or 'sgn' sign-extended) / 2^fbits -> FP, one rounding
static inline __attribute__((always_inline)) uint64_t int2fp_es(uint64_t v, int sgn, int fbits, int es, uint32_t fpcr) {
    if (!v) return 0;                                         // +0 in every rounding mode
    int neg = sgn && (int64_t)v < 0;
    if (es == 1) return fp_pack(neg, neg ? 0 - v : v, -fbits, 1, fp_rm(fpcr), fpcr & FPCR_FZ16);
    if (es == 2) {
        float f;
        if (sgn || (int64_t)v >= 0) f = (float)(int64_t)v;
        else { f = (float)(int64_t)((v >> 1) | (v & 1)); f += f; }   // the sticky bit keeps the rounding right
        return f2u(fbits ? f * u2f((uint32_t)(127 - fbits) << 23) : f);
    }
    double d;
    if (sgn || (int64_t)v >= 0) d = (double)(int64_t)v;
    else { d = (double)(int64_t)((v >> 1) | (v & 1)); d += d; }
    return d2u(fbits ? d * u2d((uint64_t)(1023 - fbits) << 52) : d);
}
static uint64_t int2fp_h(uint64_t v, int sgn, int fbits, uint32_t fpcr) { return int2fp_es(v, sgn, fbits, 1, fpcr); }
static uint64_t int2fp_s(uint64_t v, int sgn, int fbits, uint32_t fpcr) { return int2fp_es(v, sgn, fbits, 2, fpcr); }
static uint64_t int2fp_d(uint64_t v, int sgn, int fbits, uint32_t fpcr) { return int2fp_es(v, sgn, fbits, 3, fpcr); }
static inline uint64_t int2fp(uint64_t v, int sgn, int fbits, int es, uint32_t fpcr) {
    return es == 3 ? int2fp_d(v, sgn, fbits, fpcr) : es == 2 ? int2fp_s(v, sgn, fbits, fpcr) : int2fp_h(v, sgn, fbits, fpcr);
}

// ---- reciprocal / reciprocal square root estimates (Arm ARM RecipEstimate, RecipSqrtEstimate)
static uint16_t rsqrt_tab[512];
static uint8_t aes_sbox[256], aes_isbox[256];
static uint8_t gmul(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    while (b) { if (b & 1) p ^= a; a = (uint8_t)((a << 1) ^ ((a & 0x80) ? 0x1b : 0)); b >>= 1; }
    return p;
}
__attribute__((constructor)) static void simd_tables_init(void) {
    __builtin_cpu_init();
    have_fma = __builtin_cpu_supports("fma");
    for (int a0 = 128; a0 < 512; a0++) {
        int a = a0 < 256 ? a0 * 2 + 1 : ((a0 >> 1) << 1) * 2 + 2, b = (int)sqrt((double)(1 << 28) / a) - 2;
        if (b < 512) b = 512;
        while ((int64_t)a * (b + 1) * (b + 1) < (1ll << 28)) b++;
        rsqrt_tab[a0] = (uint16_t)((b + 1) / 2);
    }
    uint8_t p = 1, q = 1;                    // AES S-box: walk GF(2^8) by powers of 3 and their inverses
    do {
        p = (uint8_t)(p ^ (p << 1) ^ ((p & 0x80) ? 0x1b : 0));
        q ^= (uint8_t)(q << 1); q ^= (uint8_t)(q << 2); q ^= (uint8_t)(q << 4);
        if (q & 0x80) q ^= 0x09;
        uint8_t s = q;
        for (int k = 1; k < 5; k++) s ^= (uint8_t)((q << k) | (q >> (8 - k)));
        aes_sbox[p] = s ^ 0x63;
    } while (p != 1);
    aes_sbox[0] = 0x63;
    for (int i = 0; i < 256; i++) aes_isbox[aes_sbox[i]] = (uint8_t)i;
}
static inline int recip_est(int a) { a = a * 2 + 1; int b = (1 << 19) / a; return (b + 1) / 2; }

static uint64_t fp_recpe(uint64_t v, int es, uint32_t fpcr) {
    int fb = f_fb(es), bias = f_bias(es); uint64_t sign = v & f_sign(es), r;
    v = f_flush(v, es, fpcr);
    if (fp_nan1(v, es, fpcr, &r)) return r;
    if (f_isinf(v, es)) return sign;
    if (f_iszero(v, es)) { fpexc(MX_ZE); return sign | f_expm(es); }
    int64_t e = (v & f_expm(es)) >> fb; uint64_t frac = v & f_fracm(es);
    if (e == 0 && frac < (1ull << (fb - 2))) { // tiny: 1/x overflows
        int rm = fp_rm(fpcr);
        fpexc(MX_OE | MX_PE);
        return sign | ((rm == 0 || (rm == 1 && !sign) || (rm == 2 && sign)) ? f_expm(es) : f_expm(es) - 1);
    }
    if (es != 1 && (fpcr & FPCR_FZ) && e >= 2 * bias - 1) { fpexc(MX_UE); return sign; } // result would be denormal
    uint64_t f52 = frac << (52 - fb), m52 = (1ull << 52) - 1;
    if (e == 0) { if (!BIT(f52, 51)) { e = -1; f52 = (f52 << 2) & m52; } else f52 = (f52 << 1) & m52; }
    int64_t rexp = 2 * bias - 1 - e;
    uint64_t rf = (uint64_t)(recip_est((int)(256 | (f52 >> 44))) & 0xff) << 44;
    if (rexp == 0) rf = (1ull << 51) | (rf >> 1);
    else if (rexp == -1) { rf = (1ull << 50) | (rf >> 2); rexp = 0; }
    return sign | ((uint64_t)rexp << fb) | (rf >> (52 - fb));
}
static uint64_t fp_rsqrte(uint64_t v, int es, uint32_t fpcr) {
    int fb = f_fb(es), bias = f_bias(es); uint64_t r;
    v = f_flush(v, es, fpcr);
    if (fp_nan1(v, es, fpcr, &r)) return r;
    if (f_iszero(v, es)) { fpexc(MX_ZE); return (v & f_sign(es)) | f_expm(es); }
    if (v & f_sign(es)) { fpexc(MX_IE); return f_defnan(es); }
    if (f_isinf(v, es)) return 0;
    int64_t e = (v & f_expm(es)) >> fb;
    uint64_t f52 = (v & f_fracm(es)) << (52 - fb), m52 = (1ull << 52) - 1;
    if (e == 0) { while (!BIT(f52, 51)) { f52 = (f52 << 1) & m52; e--; } f52 = (f52 << 1) & m52; }
    int scaled = (e & 1) == 0 ? (int)(256 | (f52 >> 44)) : (int)(128 | (f52 >> 45));
    int64_t rexp = (3 * bias - 1 - e) / 2;
    return ((uint64_t)rexp << fb) | ((uint64_t)(rsqrt_tab[scaled] & 0xff) << (fb - 8));
}
static uint64_t fp_recpx(uint64_t v, int es, uint32_t fpcr) {
    uint64_t r;
    v = f_flush(v, es, fpcr);
    if (fp_nan1(v, es, fpcr, &r)) return r;
    uint64_t e = v & f_expm(es);
    return (v & f_sign(es)) | (e ? ~e & f_expm(es) : f_expm(es) - (1ull << f_fb(es)));
}

// FPCompare: -2 unordered, -1 less, 0 equal, 1 greater. A NaN raises Invalid Operation if it is
// signalling or the comparison is (sig: FCMPE, FCCMPE, FCMGE/GT, FACGE/GT and the #0 forms but FCMEQ).
static inline int fp_cmp(uint64_t a, uint64_t b, int es, uint32_t fpcr, int sig) {
    a = f_flush(a, es, fpcr); b = f_flush(b, es, fpcr);
    if (f_isnan(a, es) || f_isnan(b, es)) {
        if (sig || f_issnan(a, es) || f_issnan(b, es)) fpexc(MX_IE);
        return -2;
    }
    double x = f2d(a, es), y = f2d(b, es);
    return x == y ? 0 : x < y ? -1 : 1;
}

// ---- integer saturation (sets FPSR.QC)
static inline uint64_t ssat(CPU *c, __int128 v, int es) {
    __int128 mx = ((__int128)1 << ((8 << es) - 1)) - 1;
    if (v > mx) { c->fpsr |= FPSR_QC; v = mx; } else if (v < -mx - 1) { c->fpsr |= FPSR_QC; v = -mx - 1; }
    return (uint64_t)v & emask(es);
}
static inline uint64_t usat(CPU *c, __int128 v, int es) {
    __int128 mx = (__int128)emask(es);
    if (v > mx) { c->fpsr |= FPSR_QC; v = mx; } else if (v < 0) { c->fpsr |= FPSR_QC; v = 0; }
    return (uint64_t)v;
}
// Shift an es-sized element by sh (negative: right), optionally rounding and/or saturating
// (SSHL/USHL, SRSHL/URSHL, SQSHL/UQSHL, SQRSHL/UQRSHL and the immediate forms).
static uint64_t vshift(CPU *c, uint64_t x, int es, int uns, int sh, int rnd, int sat) {
    int w = 8 << es;
    __int128 v = uns ? (__int128)(x & emask(es)) : (__int128)(int64_t)sext(x, w), r;
    if (sh >= 0) {
        if (v == 0) r = 0;
        else if (sh >= w) r = sat ? (v > 0 ? (__int128)1 << 100 : -((__int128)1 << 100)) : 0;
        else r = v << sh;
    } else {
        int k = -sh;
        if (rnd) r = k > w ? 0 : (v + ((__int128)1 << (k - 1))) >> k;
        else r = k >= w ? (v < 0 ? -1 : 0) : v >> k;
    }
    if (!sat) return (uint64_t)r & emask(es);
    return uns ? usat(c, r, es) : ssat(c, r, es);
}
static inline uint64_t sqdmulh(CPU *c, int64_t x, int64_t y, int es, int rnd) {
    int w = 8 << es; __int128 p = (__int128)x * y * 2;
    if (rnd) p += (__int128)1 << (w - 1);
    return ssat(c, p >> w, es);
}
static inline uint64_t sqrdmlah(CPU *c, int64_t acc, int64_t x, int64_t y, int es, int sub) {
    int w = 8 << es; __int128 p = (__int128)x * y * 2;
    return ssat(c, (((__int128)acc << w) + (sub ? -p : p) + ((__int128)1 << (w - 1))) >> w, es);
}
static inline uint64_t clmul64(uint64_t a, uint64_t b, uint64_t *hi) {
    uint64_t l = 0, h = 0;
    for (int k = 0; k < 64; k++) if (BIT(b, k)) { l ^= a << k; if (k) h ^= a >> (64 - k); }
    *hi = h; return l;
}
static inline uint8_t pmul8(uint64_t a, uint64_t b) { uint8_t p = 0; for (int k = 0; k < 8; k++) if (BIT(b, k)) p ^= (uint8_t)(a << k); return p; }

static void fcmp_flags(CPU *c, int r) {
    switch (r) {
    case -2: c->n = 0; c->z = 0; c->c = 1; c->v = 1; break;
    case 0: c->n = 0; c->z = 1; c->c = 1; c->v = 0; break;
    case -1: c->n = 1; c->z = 0; c->c = 0; c->v = 0; break;
    default: c->n = 0; c->z = 0; c->c = 1; c->v = 0; break;
    }
}

static int cond_holds(CPU *c, int cond) {
    int r;
    switch (cond >> 1) {
    case 0: r = c->z; break; case 1: r = c->c; break; case 2: r = c->n; break; case 3: r = c->v; break;
    case 4: r = c->c && !c->z; break; case 5: r = c->n == c->v; break; case 6: r = (c->n == c->v) && !c->z; break;
    default: r = 1;
    }
    if ((cond & 1) && cond != 15) r = !r;
    return r;
}

static uint64_t vfp_expand_imm(int type, int imm8) {
    int s = imm8 >> 7, b6 = (imm8 >> 6) & 1, e2 = (imm8 >> 4) & 3, f4 = imm8 & 15;
    if (type == 1) return ((uint64_t)s << 63) | ((uint64_t)(!b6) << 62) | (b6 ? (0xffull << 54) : 0) | ((uint64_t)e2 << 52) | ((uint64_t)f4 << 48);
    if (type == 0) return ((uint64_t)s << 31) | ((uint64_t)(!b6) << 30) | (b6 ? (0x1full << 25) : 0) | ((uint64_t)e2 << 23) | ((uint64_t)f4 << 19);
    return ((uint64_t)s << 15) | ((uint64_t)(!b6) << 14) | (b6 ? (0x3ull << 12) : 0) | ((uint64_t)e2 << 10) | ((uint64_t)f4 << 6);
}

// ================================================================ scalar FP
static int exec_fp_scalar(CPU *c, uint32_t in) {
    int type = BITS(in, 23, 22), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    int es = type == 0 ? 2 : type == 1 ? 3 : type == 3 ? 1 : 0;
    uint32_t fpcr = c->fpcr;
    if (BITS(in, 31, 24) == 0x1f) { // FMADD/FMSUB/FNMADD/FNMSUB
        if (!es) return 0;
        int o1 = BIT(in, 21), o0 = BIT(in, 15), Ra = BITS(in, 14, 10);
        uint64_t a = lane(&c->vr[Ra], es, 0), n = lane(&c->vr[Rn], es, 0), m = lane(&c->vr[Rm], es, 0);
        if (o1) a ^= f_sign(es);          // FNMADD, FNMSUB negate the addend
        if (o0 != o1) n ^= f_sign(es);    // FMSUB, FNMADD negate the product
        wS(c, Rd, es, fp_fma(a, n, m, es, fpcr));
        return 1;
    }
    if (BITS(in, 30, 24) != 0x1e) return 0;
    if (BIT(in, 31) && (BIT(in, 21) == 0 ? 0 : BITS(in, 15, 10) != 0)) return 0;
    if (!BIT(in, 21)) { // fixed-point conversions
        int sf = BIT(in, 31), rmode = BITS(in, 20, 19), opcode = BITS(in, 18, 16), scale = BITS(in, 15, 10);
        int fbits = 64 - scale;
        if (!es) return 0;
        if (rmode == 0 && (opcode == 2 || opcode == 3)) { // SCVTF/UCVTF fixed
            uint64_t v = rX(c, Rn); if (!sf) v = opcode == 2 ? sext(v, 32) : (uint32_t)v;
            wS(c, Rd, es, int2fp(v, opcode == 2, fbits, es, fpcr));
            return 1;
        }
        if (rmode == 3 && (opcode == 0 || opcode == 1)) { // FCVTZS/FCVTZU fixed
            uint64_t r = f2int(f_flush(lane(&c->vr[Rn], es, 0), es, fpcr), es, fbits, 3, sf ? 64 : 32, opcode == 1);
            wX(c, Rd, sf ? r : (r & 0xffffffff));
            return 1;
        }
        return 0;
    }
    int op1510 = BITS(in, 15, 10);
    if (op1510 == 0) { // FP <-> integer
        int sf = BIT(in, 31), rmode = BITS(in, 20, 19), opcode = BITS(in, 18, 16);
        if (opcode == 6 && rmode == 0) { // FMOV general <- fp
            uint64_t v = type == 0 ? c->vr[Rn].s[0] : type == 1 ? c->vr[Rn].d[0] : c->vr[Rn].h[0];
            wX(c, Rd, v); return 1;
        }
        if (opcode == 7 && rmode == 0) { // FMOV fp <- general
            vreg_t z; memset(&z, 0, sizeof z);
            if (type == 0) z.s[0] = (uint32_t)rX(c, Rn); else if (type == 1) z.d[0] = rX(c, Rn); else z.h[0] = (uint16_t)rX(c, Rn);
            c->vr[Rd] = z; return 1;
        }
        if (opcode == 6 && rmode == 1 && type == 2) { wX(c, Rd, c->vr[Rn].d[1]); return 1; }  // FMOV Xd, Vn.D[1]
        if (opcode == 7 && rmode == 1 && type == 2) { c->vr[Rd].d[1] = rX(c, Rn); return 1; } // FMOV Vd.D[1], Xn
        if (opcode == 6 && rmode == 3 && type == 1 && !sf) { // FJCVTZS
            uint64_t b = c->vr[Rn].d[0], fb = f_flush(b, 3, fpcr); double d = u2d(fb);
            uint32_t res = 0; int z = 0;
            if (f_isnan(fb, 3) || f_isinf(fb, 3)) fpexc(MX_IE);
            else {                                                // FPToFixedJS: truncate, keep the low 32 bits
                int e = (int)((fb >> 52) & 0x7ff), sh = e - 1075;
                uint64_t m = (fb & ((1ull << 52) - 1)) | (1ull << 52);
                if (e >= 1023) res = (uint32_t)(sh >= 0 ? (sh >= 32 ? 0 : m << sh) : m >> -sh);
                if (fb >> 63) res = 0 - res;
                if (d >= 2147483648.0 || d <= -2147483649.0) fpexc(MX_IE);
                else if (fround(d, 3) != d) fpexc(MX_PE);
                else z = !(d == 0 && (fb != 0 || b != 0));
            }
            wX(c, Rd, res); c->n = 0; c->z = z; c->c = 0; c->v = 0;
            return 1;
        }
        if (!es) return 0;
        if (opcode == 2 || opcode == 3) { // SCVTF/UCVTF
            uint64_t v = rX(c, Rn); if (!sf) v = opcode == 2 ? sext(v, 32) : (uint32_t)v;
            wS(c, Rd, es, int2fp(v, opcode == 2, 0, es, fpcr));
            return 1;
        }
        if (opcode <= 1 || opcode == 4 || opcode == 5) { // FCVT{N,P,M,Z,A}{S,U}
            int mode = opcode >= 4 ? 4 : rmode;
            uint64_t r = f2int(f_flush(lane(&c->vr[Rn], es, 0), es, fpcr), es, 0, mode, sf ? 64 : 32, opcode & 1);
            wX(c, Rd, sf ? r : (r & 0xffffffff));
            return 1;
        }
        return 0;
    }
    if (!es) return 0;
    uint64_t a = lane(&c->vr[Rn], es, 0), sg = f_sign(es);
    if ((op1510 & 0x1f) == 0x10) { // 1-source
        int opc = BITS(in, 20, 15);
        switch (opc) {
        case 0: wS(c, Rd, es, a); return 1;                          // FMOV
        case 1: wS(c, Rd, es, a & ~sg); return 1;                    // FABS
        case 2: wS(c, Rd, es, a ^ sg); return 1;                     // FNEG
        case 3: wS(c, Rd, es, fp_sqrt(a, es, fpcr)); return 1;
        case 4: case 5: case 7: {                                    // FCVT
            int to = opc == 4 ? 2 : opc == 5 ? 3 : 1;
            if (to == es) return 0;
            wS(c, Rd, to, fp_cvt(a, es, to, fpcr)); return 1;
        }
        case 8: case 9: case 10: case 11: case 12:                   // FRINTN/P/M/Z/A
            wS(c, Rd, es, fp_rint(a, es, opc - 8, 0, fpcr)); return 1;
        case 14: case 15: wS(c, Rd, es, fp_rint(a, es, fp_rm(fpcr), opc == 14, fpcr)); return 1; // FRINTX/FRINTI
        case 16: case 17: case 18: case 19:                          // FRINT32Z/32X/64Z/64X
            if (es == 1) return 0;
            wS(c, Rd, es, fp_rint_n(a, es, (opc & 1) ? fp_rm(fpcr) : 3, (opc & 2) ? 64 : 32, fpcr)); return 1;
        }
        return 0;
    }
    if ((op1510 & 0xf) == 0x8) { // FCMP/FCMPE
        fcmp_flags(c, fp_cmp(a, BIT(in, 3) ? 0 : lane(&c->vr[Rm], es, 0), es, fpcr, BIT(in, 4)));
        return 1;
    }
    if ((op1510 & 0x7) == 0x4) { // FMOV immediate
        wS(c, Rd, es, vfp_expand_imm(type == 3 ? 2 : type, BITS(in, 20, 13)));
        return 1;
    }
    if ((op1510 & 0x3) == 1) { // FCCMP
        if (cond_holds(c, BITS(in, 15, 12))) fcmp_flags(c, fp_cmp(a, lane(&c->vr[Rm], es, 0), es, fpcr, BIT(in, 4)));
        else { int f = in & 15; c->n = BIT(f, 3); c->z = BIT(f, 2); c->c = BIT(f, 1); c->v = BIT(f, 0); }
        return 1;
    }
    if ((op1510 & 0x3) == 2) { // 2-source
        static const int ops[9] = { F_MUL, F_DIV, F_ADD, F_SUB, F_MAX, F_MIN, F_MAXNM, F_MINNM, F_NMUL };
        int opc = BITS(in, 15, 12);
        if (opc > 8) return 0;
        wS(c, Rd, es, fp_bin(ops[opc], a, lane(&c->vr[Rm], es, 0), es, fpcr));
        return 1;
    }
    if ((op1510 & 0x3) == 3) { // FCSEL
        wS(c, Rd, es, lane(&c->vr[cond_holds(c, BITS(in, 15, 12)) ? Rn : Rm], es, 0));
        return 1;
    }
    return 0;
}

// ================================================================ Advanced SIMD
static uint64_t adv_simd_expand_imm(int op, int cmode, uint64_t imm8) {
    switch (cmode >> 1) {
    case 0: return (imm8) * 0x0000000100000001ull;
    case 1: return (imm8 << 8) * 0x0000000100000001ull;
    case 2: return (imm8 << 16) * 0x0000000100000001ull;
    case 3: return (imm8 << 24) * 0x0000000100000001ull;
    case 4: return (imm8) * 0x0001000100010001ull;
    case 5: return (imm8 << 8) * 0x0001000100010001ull;
    case 6: return (cmode & 1) ? ((imm8 << 16) | 0xffff) * 0x0000000100000001ull : ((imm8 << 8) | 0xff) * 0x0000000100000001ull;
    default:
        if (!(cmode & 1) && !op) return imm8 * 0x0101010101010101ull;
        if (!(cmode & 1) && op) { uint64_t r = 0; for (int i = 0; i < 8; i++) if (BIT(imm8, i)) r |= 0xffull << (8 * i); return r; }
        if ((cmode & 1) && !op) return vfp_expand_imm(0, (int)imm8) * 0x0000000100000001ull;
        return vfp_expand_imm(1, (int)imm8);
    }
}

static int exec_modimm(CPU *c, uint32_t in) {
    int Q = BIT(in, 30), op = BIT(in, 29), cmode = BITS(in, 15, 12), o2 = BIT(in, 11), Rd = BITS(in, 4, 0);
    uint64_t imm8 = (BITS(in, 18, 16) << 5) | BITS(in, 9, 5), imm;
    if (o2) { // FMOV Vd.4H/8H, #imm
        if (op || cmode != 15) return 0;
        imm = vfp_expand_imm(2, (int)imm8) * 0x0001000100010001ull;
    } else imm = adv_simd_expand_imm(op, cmode, imm8);
    vreg_t r = c->vr[Rd];
    int is_orr_bic = !o2 && (cmode < 12) && (cmode & 1);
    if (is_orr_bic) {
        if (op) { r.d[0] &= ~imm; r.d[1] &= ~imm; } else { r.d[0] |= imm; r.d[1] |= imm; }
    } else if (!o2 && op && cmode != 14 && cmode != 15) { r.d[0] = ~imm; r.d[1] = ~imm; } // MVNI
    else { r.d[0] = imm; r.d[1] = imm; }
    wV(c, Rd, r, Q);
    return 1;
}

static int exec_copy(CPU *c, uint32_t in, int scalar) {
    int Q = BIT(in, 30), op = BIT(in, 29), imm5 = BITS(in, 20, 16), imm4 = BITS(in, 14, 11);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    if (!imm5) return 0;
    int es = __builtin_ctz(imm5);
    int idx = imm5 >> (es + 1);
    int n = (Q ? 16 : 8) >> es;
    vreg_t r; memset(&r, 0, sizeof r);
    if (scalar) { setlane(&r, es, 0, lane(&c->vr[Rn], es, idx)); c->vr[Rd] = r; return 1; }
    if (op) { // INS (element)
        r = c->vr[Rd]; setlane(&r, es, idx, lane(&c->vr[Rn], es, imm4 >> es)); c->vr[Rd] = r; return 1;
    }
    switch (imm4) {
    case 0: { uint64_t v = lane(&c->vr[Rn], es, idx); for (int i = 0; i < n; i++) setlane(&r, es, i, v); wV(c, Rd, r, Q); return 1; }
    case 1: { uint64_t v = rX(c, Rn); for (int i = 0; i < n; i++) setlane(&r, es, i, v & emask(es)); wV(c, Rd, r, Q); return 1; }
    case 3: r = c->vr[Rd]; setlane(&r, es, idx, rX(c, Rn) & emask(es)); c->vr[Rd] = r; return 1;
    case 5: { int64_t v = slane(&c->vr[Rn], es, idx); wX(c, Rd, Q ? (uint64_t)v : ((uint64_t)v & 0xffffffff)); return 1; }
    case 7: wX(c, Rd, lane(&c->vr[Rn], es, idx)); return 1;
    }
    return 0;
}

// ---- FP "three same" by key = U:a:opcode (opcode 0x18-0x1f; a = size<1>)
static uint64_t fp_three(CPU *c, int key, uint64_t x, uint64_t y, uint64_t d, int es, int *ok) {
    uint32_t fpcr = c->fpcr; uint64_t m = emask(es), sg = f_sign(es);
    switch (key) {
    case 0x18: return fp_bin(F_MAXNM, x, y, es, fpcr);
    case 0x19: return fp_fma(d, x, y, es, fpcr);                  // FMLA
    case 0x1a: return fp_bin(F_ADD, x, y, es, fpcr);
    case 0x1b: return fp_bin(F_MULX, x, y, es, fpcr);
    case 0x1c: return fp_cmp(x, y, es, fpcr, 0) == 0 ? m : 0;     // FCMEQ
    case 0x1e: return fp_bin(F_MAX, x, y, es, fpcr);
    case 0x1f: return fp_bin(F_RECPS, x, y, es, fpcr);
    case 0x38: return fp_bin(F_MINNM, x, y, es, fpcr);
    case 0x39: return fp_fma(d, x ^ sg, y, es, fpcr);             // FMLS
    case 0x3a: return fp_bin(F_SUB, x, y, es, fpcr);
    case 0x3e: return fp_bin(F_MIN, x, y, es, fpcr);
    case 0x3f: return fp_bin(F_RSQRTS, x, y, es, fpcr);
    case 0x5b: return fp_bin(F_MUL, x, y, es, fpcr);
    case 0x5c: { int r = fp_cmp(x, y, es, fpcr, 1); return r == 0 || r == 1 ? m : 0; }               // FCMGE
    case 0x5d: { int r = fp_cmp(x & ~sg, y & ~sg, es, fpcr, 1); return r == 0 || r == 1 ? m : 0; }   // FACGE
    case 0x5f: return fp_bin(F_DIV, x, y, es, fpcr);
    case 0x7a: return fp_bin(F_ABD, x, y, es, fpcr);
    case 0x7c: return fp_cmp(x, y, es, fpcr, 1) == 1 ? m : 0;                                        // FCMGT
    case 0x7d: return fp_cmp(x & ~sg, y & ~sg, es, fpcr, 1) == 1 ? m : 0;                            // FACGT
    }
    *ok = 0; return 0;
}

static int exec_fp_three_same(CPU *c, uint32_t in, int es, int key, int scalar) {
    int Q = scalar ? 0 : BIT(in, 30), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    vreg_t *a = &c->vr[Rn], *b = &c->vr[Rm], d = c->vr[Rd], r; memset(&r, 0, sizeof r);
    int n = scalar ? 1 : (Q ? 16 : 8) >> es, ok = 1;
    if (es == 3 && !Q && !scalar) return 0;
    int pw = key == 0x58 ? F_MAXNM : key == 0x5a ? F_ADD : key == 0x5e ? F_MAX : key == 0x78 ? F_MINNM : key == 0x7e ? F_MIN : -1;
    if (pw >= 0) { // pairwise over the concatenation Vm:Vn
        if (scalar) return 0;
        for (int i = 0; i < n; i++) {
            vreg_t *src = i < n / 2 ? a : b; int j = (i % (n / 2)) * 2;
            setlane(&r, es, i, fp_bin(pw, lane(src, es, j), lane(src, es, j + 1), es, c->fpcr));
        }
        wV(c, Rd, r, Q); return 1;
    }
    for (int i = 0; i < n; i++) {
        setlane(&r, es, i, fp_three(c, key, lane(a, es, i), lane(b, es, i), lane(&d, es, i), es, &ok));
        if (!ok) return 0;
    }
    wV(c, Rd, r, Q);
    return 1;
}

// three same (vector or scalar)
static int exec_three_same(CPU *c, uint32_t in, int scalar) {
    int Q = scalar ? 0 : BIT(in, 30), U = BIT(in, 29), size = BITS(in, 23, 22), opc = BITS(in, 15, 11);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    vreg_t *a = &c->vr[Rn], *b = &c->vr[Rm], r; memset(&r, 0, sizeof r);
    if (opc == 3 && !scalar) { // logical
        vreg_t d = c->vr[Rd];
        for (int i = 0; i < 2; i++) {
            uint64_t x = a->d[i], y = b->d[i], z = d.d[i], o;
            if (!U) o = size == 0 ? x & y : size == 1 ? x & ~y : size == 2 ? x | y : x | ~y;
            else o = size == 0 ? x ^ y : size == 1 ? (z & x) | (~z & y) : size == 2 ? (z & ~y) | (x & y) : (z & y) | (x & ~y);
            r.d[i] = o;
        }
        wV(c, Rd, r, Q); return 1;
    }
    if (opc >= 0x18) { // floating point (single/double)
        int sz = size & 1, hi = size >> 1, key = (U << 6) | (hi << 5) | opc;
        if (!sz && !scalar && (key == 0x1d || key == 0x3d || key == 0x59 || key == 0x79)) { // FMLAL/FMLSL(2)
            int ne = Q ? 4 : 2, part = U, sub = hi; vreg_t d = c->vr[Rd];
            for (int i = 0; i < ne; i++) {
                uint64_t x = a->h[part * ne + i] ^ (sub ? 0x8000 : 0);
                r.s[i] = (uint32_t)fp_fmlal(d.s[i], x, b->h[part * ne + i], c->fpcr);
            }
            wV(c, Rd, r, Q); return 1;
        }
        return exec_fp_three_same(c, in, 2 + sz, key, scalar);
    }
    int es = size;
    int n = scalar ? 1 : (Q ? 16 : 8) >> es;
    uint64_t m = emask(es);
    if (opc == 0x17 || opc == 0x14 || opc == 0x15) { // ADDP, [SU]MAXP, [SU]MINP
        if (scalar) return 0;
        for (int i = 0; i < n; i++) {
            vreg_t *src = i < n / 2 ? a : b; int j = (i % (n / 2)) * 2;
            uint64_t x, y, o;
            if (U) { x = lane(src, es, j); y = lane(src, es, j + 1); } else { x = (uint64_t)slane(src, es, j); y = (uint64_t)slane(src, es, j + 1); }
            if (opc == 0x17) o = x + y;
            else if (opc == 0x14) o = U ? (x > y ? x : y) : ((int64_t)x > (int64_t)y ? x : y);
            else o = U ? (x < y ? x : y) : ((int64_t)x < (int64_t)y ? x : y);
            setlane(&r, es, i, o & m);
        }
        wV(c, Rd, r, Q); return 1;
    }
    vreg_t d = c->vr[Rd];
    for (int i = 0; i < n; i++) {
        uint64_t x = lane(a, es, i), y = lane(b, es, i), o;
        int64_t sx = slane(a, es, i), sy = slane(b, es, i);
        switch (opc) {
        case 0x00: o = U ? (x + y) >> 1 : (uint64_t)((sx + sy) >> 1); break;           // [SU]HADD
        case 0x01: o = U ? usat(c, (__int128)x + y, es) : ssat(c, (__int128)sx + sy, es); break; // [SU]QADD
        case 0x02: o = U ? (x + y + 1) >> 1 : (uint64_t)((sx + sy + 1) >> 1); break;   // [SU]RHADD
        case 0x04: o = U ? (x - y) >> 1 : (uint64_t)((sx - sy) >> 1); break;           // [SU]HSUB
        case 0x05: o = U ? usat(c, (__int128)x - y, es) : ssat(c, (__int128)sx - sy, es); break; // [SU]QSUB
        case 0x06: o = (U ? x > y : sx > sy) ? m : 0; break;                           // CMGT/CMHI
        case 0x07: o = (U ? x >= y : sx >= sy) ? m : 0; break;                         // CMGE/CMHS
        case 0x08: o = vshift(c, x, es, U, (int8_t)y, 0, 0); break;                    // [SU]SHL
        case 0x09: o = vshift(c, x, es, U, (int8_t)y, 0, 1); break;                    // [SU]QSHL
        case 0x0a: o = vshift(c, x, es, U, (int8_t)y, 1, 0); break;                    // [SU]RSHL
        case 0x0b: o = vshift(c, x, es, U, (int8_t)y, 1, 1); break;                    // [SU]QRSHL
        case 0x0c: o = U ? (x > y ? x : y) : (uint64_t)(sx > sy ? sx : sy); break;
        case 0x0d: o = U ? (x < y ? x : y) : (uint64_t)(sx < sy ? sx : sy); break;
        case 0x0e: o = U ? (x > y ? x - y : y - x) : (uint64_t)(sx > sy ? sx - sy : sy - sx); break; // [SU]ABD
        case 0x0f: o = lane(&d, es, i) + (U ? (x > y ? x - y : y - x) : (uint64_t)(sx > sy ? sx - sy : sy - sx)); break;
        case 0x10: o = U ? x - y : x + y; break;
        case 0x11: o = U ? (x == y ? m : 0) : ((x & y) ? m : 0); break;
        case 0x12: o = U ? lane(&d, es, i) - x * y : lane(&d, es, i) + x * y; break;
        case 0x13: if (U && es) return 0; o = U ? pmul8(x, y) : x * y; break;         // MUL / PMUL
        case 0x16: if (es != 1 && es != 2) return 0; o = sqdmulh(c, sx, sy, es, U); break; // SQDMULH/SQRDMULH
        default: return 0;
        }
        setlane(&r, es, i, o & m);
    }
    wV(c, Rd, r, Q);
    return 1;
}

// three same extra: SQRDMLAH/SQRDMLSH, dot products, matrix multiply, FCMLA/FCADD
static void fcmla_pair(vreg_t *r, const vreg_t *d, const vreg_t *n, const vreg_t *m, int es, int e, int me, int rot, uint32_t fpcr) {
    uint64_t sg = f_sign(es), e1, e2, e3, e4;
    uint64_t mr = lane(m, es, 2 * me), mi = lane(m, es, 2 * me + 1), nr = lane(n, es, 2 * e), ni = lane(n, es, 2 * e + 1);
    switch (rot) {
    case 0: e1 = mr; e2 = nr; e3 = mi; e4 = nr; break;
    case 1: e1 = mi ^ sg; e2 = ni; e3 = mr; e4 = ni; break;
    case 2: e1 = mr ^ sg; e2 = nr; e3 = mi ^ sg; e4 = nr; break;
    default: e1 = mi; e2 = ni; e3 = mr ^ sg; e4 = ni; break;
    }
    setlane(r, es, 2 * e, fp_fma(lane(d, es, 2 * e), e2, e1, es, fpcr));
    setlane(r, es, 2 * e + 1, fp_fma(lane(d, es, 2 * e + 1), e4, e3, es, fpcr));
}
static inline int64_t dotb(uint8_t v, int sgn) { return sgn ? (int64_t)(int8_t)v : (int64_t)v; }

static int exec_three_extra(CPU *c, uint32_t in, int scalar) {
    int Q = scalar ? 0 : BIT(in, 30), U = BIT(in, 29), size = BITS(in, 23, 22), opcode = BITS(in, 14, 11);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    vreg_t a = c->vr[Rn], b = c->vr[Rm], d = c->vr[Rd], r; memset(&r, 0, sizeof r);
    if (U && opcode <= 1) { // SQRDMLAH / SQRDMLSH
        int es = size; if (es != 1 && es != 2) return 0;
        int n = scalar ? 1 : (Q ? 16 : 8) >> es;
        for (int i = 0; i < n; i++) setlane(&r, es, i, sqrdmlah(c, slane(&d, es, i), slane(&a, es, i), slane(&b, es, i), es, opcode));
        wV(c, Rd, r, Q); return 1;
    }
    if (scalar) return 0;
    if (size == 2 && (opcode == 2 || (opcode == 3 && !U))) { // SDOT/UDOT/USDOT
        int sn = opcode == 2 ? !U : 0, sm = opcode == 2 ? !U : 1;
        for (int i = 0; i < (Q ? 4 : 2); i++) {
            int64_t s = 0;
            for (int k = 0; k < 4; k++) s += dotb(a.b[4 * i + k], sn) * dotb(b.b[4 * i + k], sm);
            r.s[i] = d.s[i] + (uint32_t)s;
        }
        wV(c, Rd, r, Q); return 1;
    }
    if (size == 2 && Q && (opcode == 4 || (opcode == 5 && !U))) { // SMMLA/UMMLA/USMMLA
        int sn = opcode == 4 ? !U : 0, sm = opcode == 4 ? !U : 1;
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                int64_t s = 0;
                for (int k = 0; k < 8; k++) s += dotb(a.b[8 * i + k], sn) * dotb(b.b[8 * j + k], sm);
                r.s[2 * i + j] = d.s[2 * i + j] + (uint32_t)s;
            }
        wV(c, Rd, r, Q); return 1;
    }
    if (U && (opcode & 0xc) == 8) { // FCMLA
        int es = size; if (!es || (es == 3 && !Q)) return 0;
        int n = (Q ? 16 : 8) >> es;
        for (int e = 0; e < n / 2; e++) fcmla_pair(&r, &d, &a, &b, es, e, e, opcode & 3, c->fpcr);
        wV(c, Rd, r, Q); return 1;
    }
    if (U && (opcode & 0xd) == 0xc) { // FCADD #90 / #270
        int es = size, rot = BIT(opcode, 1); if (!es || (es == 3 && !Q)) return 0;
        int n = (Q ? 16 : 8) >> es; uint64_t sg = f_sign(es);
        for (int e = 0; e < n / 2; e++) {
            uint64_t mr = lane(&b, es, 2 * e), mi = lane(&b, es, 2 * e + 1);
            uint64_t e1 = rot ? mi : mi ^ sg, e3 = rot ? mr ^ sg : mr;
            setlane(&r, es, 2 * e, fp_bin(F_ADD, lane(&a, es, 2 * e), e1, es, c->fpcr));
            setlane(&r, es, 2 * e + 1, fp_bin(F_ADD, lane(&a, es, 2 * e + 1), e3, es, c->fpcr));
        }
        wV(c, Rd, r, Q); return 1;
    }
    return 0;
}

// ---- FP two-register misc by key = U:a:opcode
static uint64_t fp_misc(CPU *c, int key, uint64_t x, int es, int *ok) {
    uint32_t fpcr = c->fpcr; uint64_t m = emask(es), sg = f_sign(es); int w = 8 << es;
    switch (key) {
    case 0x18: return fp_rint(x, es, 0, 0, fpcr);                   // FRINTN
    case 0x19: return fp_rint(x, es, 2, 0, fpcr);                   // FRINTM
    case 0x38: return fp_rint(x, es, 1, 0, fpcr);                   // FRINTP
    case 0x39: return fp_rint(x, es, 3, 0, fpcr);                   // FRINTZ
    case 0x58: return fp_rint(x, es, 4, 0, fpcr);                   // FRINTA
    case 0x59: case 0x79: return fp_rint(x, es, fp_rm(fpcr), key == 0x59, fpcr); // FRINTX / FRINTI
    case 0x1e: case 0x5e: case 0x1f: case 0x5f:                     // FRINT32Z/32X/64Z/64X
        if (es == 1) break;
        return fp_rint_n(x, es, (key & 0x40) ? fp_rm(fpcr) : 3, (key & 1) ? 64 : 32, fpcr);
    case 0x1a: case 0x1b: case 0x1c: case 0x3a: case 0x3b:          // FCVT{N,M,A,P,Z}S
    case 0x5a: case 0x5b: case 0x5c: case 0x7a: case 0x7b: {        // FCVT{N,M,A,P,Z}U
        static const int mode[8] = { 0, 2, 4, 0, 0, 0, 0, 0 };
        int md = (key & 0x20) ? ((key & 1) ? 3 : 1) : mode[(key & 0x1f) - 0x1a];
        return f2int(f_flush(x, es, fpcr), es, 0, md, w, (key & 0x40) != 0) & m;
    }
    case 0x1d: return int2fp(sext(x, w), 1, 0, es, fpcr);           // SCVTF
    case 0x5d: return int2fp(x, 0, 0, es, fpcr);                    // UCVTF
    case 0x2c: return fp_cmp(x, 0, es, fpcr, 1) == 1 ? m : 0;       // FCMGT #0
    case 0x2d: return fp_cmp(x, 0, es, fpcr, 0) == 0 ? m : 0;       // FCMEQ #0
    case 0x2e: return fp_cmp(x, 0, es, fpcr, 1) == -1 ? m : 0;      // FCMLT #0
    case 0x6c: { int r = fp_cmp(x, 0, es, fpcr, 1); return r == 0 || r == 1 ? m : 0; }   // FCMGE #0
    case 0x6d: { int r = fp_cmp(x, 0, es, fpcr, 1); return r == 0 || r == -1 ? m : 0; }  // FCMLE #0
    case 0x2f: return x & ~sg;                                      // FABS
    case 0x6f: return x ^ sg;                                       // FNEG
    case 0x7f: return fp_sqrt(x, es, fpcr);
    case 0x3d: return fp_recpe(x, es, fpcr);
    case 0x7d: return fp_rsqrte(x, es, fpcr);
    case 0x3f: return fp_recpx(x, es, fpcr);
    }
    *ok = 0; return 0;
}
static int fp_misc_vec(CPU *c, uint32_t in, int key, int es, int scalar) {
    int Q = scalar ? 0 : BIT(in, 30), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    vreg_t *a = &c->vr[Rn], r; memset(&r, 0, sizeof r);
    int n = scalar ? 1 : (Q ? 16 : 8) >> es, ok = 1;
    if (es == 3 && !Q && !scalar) return 0;
    if (key == 0x3f && !scalar) return 0;
    for (int i = 0; i < n; i++) {
        setlane(&r, es, i, fp_misc(c, key, lane(a, es, i), es, &ok));
        if (!ok) return 0;
    }
    wV(c, Rd, r, Q);
    return 1;
}

static int exec_two_misc(CPU *c, uint32_t in, int scalar) {
    int Q = scalar ? 0 : BIT(in, 30), U = BIT(in, 29), size = BITS(in, 23, 22), opc = BITS(in, 16, 12);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    vreg_t *a = &c->vr[Rn], r; memset(&r, 0, sizeof r);
    int es = size, n = scalar ? 1 : (Q ? 16 : 8) >> es;
    uint64_t m = emask(es);
    uint32_t fpcr = c->fpcr;
    // narrowing / widening ops first
    if (opc == 0x12 && !U) { // XTN / XTN2 (size = dest elem)
        if (scalar || es == 3) return 0;
        int de = es, ne = (8 >> de); r = c->vr[Rd];
        int base = Q ? ne : 0;
        if (!Q) memset(&r, 0, sizeof r);
        for (int i = 0; i < ne; i++) setlane(&r, de, base + i, lane(a, de + 1, i) & emask(de));
        c->vr[Rd] = r; return 1;
    }
    if (opc == 0x14 || (opc == 0x12 && U)) { // SQXTN/UQXTN/SQXTUN (size = dest elem)
        if (es == 3) return 0;
        int de = es, ne = scalar ? 1 : 8 >> de, base = Q ? ne : 0;
        vreg_t src = *a;
        if (Q) r = c->vr[Rd];
        for (int i = 0; i < ne; i++) {
            uint64_t o;
            if (opc == 0x12) o = usat(c, slane(&src, de + 1, i), de);                 // SQXTUN
            else if (U) o = usat(c, (__int128)lane(&src, de + 1, i), de);             // UQXTN
            else o = ssat(c, slane(&src, de + 1, i), de);                            // SQXTN
            setlane(&r, de, base + i, o);
        }
        wV(c, Rd, r, Q); return 1;
    }
    if (opc == 0x13 && U && !scalar) { // SHLL/SHLL2
        if (es == 3) return 0;
        int ne = 8 >> es, base = Q ? ne : 0;
        for (int i = 0; i < ne; i++) setlane(&r, es + 1, i, (lane(a, es, base + i) << (8 << es)) & emask(es + 1));
        c->vr[Rd] = r; return 1;
    }
    if (opc == 0x17 && !U && !scalar) { // FCVTL/FCVTL2
        int sz = size & 1, ne = sz ? 2 : 4, base = Q ? ne : 0;
        for (int i = 0; i < ne; i++) setlane(&r, 3 - !sz, i, fp_cvt(lane(a, 2 - !sz, base + i), 2 - !sz, 3 - !sz, fpcr));
        c->vr[Rd] = r; return 1;
    }
    if (opc == 0x16 && ((!U && size < 2) || (U && size == 1))) { // FCVTN/FCVTN2, FCVTXN/FCVTXN2
        int sz = size & 1, from = sz ? 3 : 2, to = from - 1, ne = scalar ? 1 : sz ? 2 : 4, base = Q ? ne : 0;
        if (scalar && !U) return 0;
        vreg_t src = *a;
        if (Q) r = c->vr[Rd];
        for (int i = 0; i < ne; i++) {
            uint64_t v = lane(&src, from, i), o;
            if (U) { // round to odd
                if (f_isnan(v, 3)) o = fp_cvt(v, 3, 2, fpcr);
                else {
                    uint64_t fv = f_flush(v, 3, fpcr), mag = fv & ((1ull << 52) - 1); int ef = (fv >> 52) & 0x7ff;
                    if (ef == 0x7ff) o = ((fv >> 32) & 0x80000000u) | 0x7f800000u;
                    else if (!(fv << 1)) o = (uint32_t)(fv >> 32) & 0x80000000u;
                    else { if (ef) mag |= 1ull << 52; else ef = 1; o = fp_pack(fv >> 63, mag, ef - 1075, 2, 4, fpcr & FPCR_FZ); }
                }
            } else o = fp_cvt(v, from, to, fpcr);
            setlane(&r, to, base + i, o);
        }
        wV(c, Rd, r, Q); return 1;
    }
    if ((opc == 0x02 || opc == 0x06) && !scalar) { // [SU]ADDLP / [SU]ADALP
        int ne = (Q ? 16 : 8) >> (es + 1);
        vreg_t d = c->vr[Rd];
        for (int i = 0; i < ne; i++) {
            uint64_t s = U ? lane(a, es, 2 * i) + lane(a, es, 2 * i + 1) : (uint64_t)(slane(a, es, 2 * i) + slane(a, es, 2 * i + 1));
            if (opc == 0x06) s += lane(&d, es + 1, i);
            setlane(&r, es + 1, i, s & emask(es + 1));
        }
        wV(c, Rd, r, Q); return 1;
    }
    if (opc == 0x1c && size == 2 && !scalar) { // URECPE / URSQRTE
        for (int i = 0; i < (Q ? 4 : 2); i++) {
            uint32_t x = a->s[i];
            if (!U) r.s[i] = !(x >> 31) ? 0xffffffffu : (uint32_t)(recip_est(x >> 23) & 0x1ff) << 23;
            else r.s[i] = !(x >> 30) ? 0xffffffffu : (uint32_t)(rsqrt_tab[x >> 23] & 0x1ff) << 23;
        }
        wV(c, Rd, r, Q); return 1;
    }
    // floating-point misc ops
    if (((opc >= 0x0c && opc <= 0x0f) && (size & 2)) || opc >= 0x18) {
        int sz = size & 1, hi = size >> 1;
        return fp_misc_vec(c, in, (U << 6) | (hi << 5) | opc, 2 + sz, scalar);
    }
    if (opc == 0x05 && U) { es = 0; n = scalar ? 1 : Q ? 16 : 8; m = 0xff; if (size > 1) return 0; } // NOT / RBIT
    vreg_t d = c->vr[Rd];
    for (int i = 0; i < n; i++) {
        uint64_t x = lane(a, es, i), o; int64_t sx = slane(a, es, i);
        int w = 8 << es;
        switch ((U << 5) | opc) {
        case 0x00: { int g = 8 / (1 << es); int blk = i / g, j = i % g; o = lane(a, es, blk * g + (g - 1 - j)); break; } // REV64
        case 0x01: { int g = 2 / (1 << es); if (g < 1) return 0; int blk = i / g, j = i % g; o = lane(a, es, blk * g + (g - 1 - j)); break; } // REV16
        case 0x20: { int g = 4 / (1 << es); if (g < 1) return 0; int blk = i / g, j = i % g; o = lane(a, es, blk * g + (g - 1 - j)); break; } // REV32
        case 0x03: o = ssat(c, (__int128)slane(&d, es, i) + (__int128)x, es); break;   // SUQADD
        case 0x23: o = usat(c, (__int128)lane(&d, es, i) + (__int128)sx, es); break;   // USQADD
        case 0x04: { uint64_t t = (x ^ (uint64_t)(sx >> 1)) & (m >> 1); o = t ? (uint64_t)(__builtin_clzll(t) - (64 - w) - 1) : (uint64_t)(w - 1); break; } // CLS
        case 0x24: o = x ? (uint64_t)(__builtin_clzll(x) - (64 - w)) : (uint64_t)w; break; // CLZ
        case 0x05: o = __builtin_popcountll(x); break;                                    // CNT
        case 0x25: if (size == 0) o = ~x; else { o = 0; for (int k = 0; k < 8; k++) if (BIT(x, k)) o |= 1u << (7 - k); } break; // NOT / RBIT
        case 0x07: o = ssat(c, sx < 0 ? -(__int128)sx : (__int128)sx, es); break;      // SQABS
        case 0x27: o = ssat(c, -(__int128)sx, es); break;                              // SQNEG
        case 0x08: o = sx > 0 ? m : 0; break;
        case 0x09: o = sx == 0 ? m : 0; break;
        case 0x0a: o = sx < 0 ? m : 0; break;
        case 0x0b: o = sx < 0 ? (uint64_t)-sx : x; break;
        case 0x28: o = sx >= 0 ? m : 0; break;
        case 0x29: o = sx <= 0 ? m : 0; break;
        case 0x2b: o = (uint64_t)-sx; break;
        default: return 0;
        }
        setlane(&r, es, i, o & m);
    }
    wV(c, Rd, r, Q);
    return 1;
}

// FP16 two-register misc (vector and scalar)
static int exec_two_misc_fp16(CPU *c, uint32_t in, int scalar) {
    int U = BIT(in, 29), a = BIT(in, 23), opc = BITS(in, 16, 12);
    if (!((opc >= 0x0c && opc <= 0x0f && a) || (opc >= 0x18 && opc <= 0x1d) || opc == 0x1f)) return 0;
    return fp_misc_vec(c, in, (U << 6) | (a << 5) | opc, 1, scalar);
}

// Arm's Reduce(): recursive halving, op(lower half, upper half)
static uint64_t fp_reduce(int op, const vreg_t *v, int lo, int n, int es, uint32_t fpcr) {
    if (n == 1) return lane(v, es, lo);
    return fp_bin(op, fp_reduce(op, v, lo, n / 2, es, fpcr), fp_reduce(op, v, lo + n / 2, n / 2, es, fpcr), es, fpcr);
}

static int exec_across(CPU *c, uint32_t in) {
    int Q = BIT(in, 30), U = BIT(in, 29), size = BITS(in, 23, 22), opc = BITS(in, 16, 12);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    vreg_t *a = &c->vr[Rn], r; memset(&r, 0, sizeof r);
    if (opc == 0x0c || opc == 0x0f) { // FMAXNMV/FMINNMV/FMAXV/FMINV: U=1 single, U=0 half
        int hi = size >> 1, es = U ? 2 : 1;
        if (size & 1) return 0;
        if (es == 2 && !Q) return 0;
        int op = opc == 0x0c ? (hi ? F_MINNM : F_MAXNM) : (hi ? F_MIN : F_MAX);
        wS(c, Rd, es, fp_reduce(op, a, 0, (Q ? 16 : 8) >> es, es, c->fpcr));
        return 1;
    }
    int es = size, n = (Q ? 16 : 8) >> es;
    if (opc == 0x03) { // [SU]ADDLV
        uint64_t s = 0; for (int i = 0; i < n; i++) s += U ? lane(a, es, i) : (uint64_t)slane(a, es, i);
        setlane(&r, es + 1, 0, s & emask(es + 1)); c->vr[Rd] = r; return 1;
    }
    uint64_t acc = U ? lane(a, es, 0) : (uint64_t)slane(a, es, 0);
    for (int i = 1; i < n; i++) {
        uint64_t x = U ? lane(a, es, i) : (uint64_t)slane(a, es, i);
        switch (opc) {
        case 0x1b: acc += x; break;
        case 0x0a: acc = U ? (x > acc ? x : acc) : ((int64_t)x > (int64_t)acc ? x : acc); break;
        case 0x1a: acc = U ? (x < acc ? x : acc) : ((int64_t)x < (int64_t)acc ? x : acc); break;
        default: return 0;
        }
    }
    setlane(&r, es, 0, acc & emask(es)); c->vr[Rd] = r; return 1;
}

static int exec_shift_imm(CPU *c, uint32_t in, int scalar) {
    int Q = scalar ? 0 : BIT(in, 30), U = BIT(in, 29), immh = BITS(in, 22, 19), immb = BITS(in, 18, 16), opc = BITS(in, 15, 11);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    if (!immh) return 0;
    int es = 31 - __builtin_clz(immh); int w = 8 << es;
    int immhb = (immh << 3) | immb;
    int rsh = 2 * w - immhb, lsh = immhb - w;
    vreg_t *a = &c->vr[Rn], r; memset(&r, 0, sizeof r);
    uint64_t m = emask(es);
    if (opc == 0x14) { // [SU]SHLL / [SU]XTL (es = source)
        if (scalar || es == 3) return 0;
        int ne = 8 >> es, base = Q ? ne : 0;
        for (int i = 0; i < ne; i++) {
            uint64_t v = U ? lane(a, es, base + i) : (uint64_t)slane(a, es, base + i);
            setlane(&r, es + 1, i, (v << lsh) & emask(es + 1));
        }
        c->vr[Rd] = r; return 1;
    }
    if (opc >= 0x10 && opc <= 0x13) { // narrowing right shifts (es = destination element)
        // U=0: SHRN RSHRN SQSHRN SQRSHRN; U=1: SQSHRUN SQRSHRUN UQSHRN UQRSHRN
        if (es == 3 || (scalar && !U && opc < 0x12)) return 0;
        int rnd = opc & 1, sat = U || opc >= 0x12, src_uns = U && opc >= 0x12, dst_uns = U;
        int ne = scalar ? 1 : 8 >> es, base = Q ? ne : 0;
        vreg_t src = *a;
        if (Q) r = c->vr[Rd];
        for (int i = 0; i < ne; i++) {
            uint64_t x = lane(&src, es + 1, i);
            int we = 16 << es;
            __int128 v = src_uns ? (__int128)x : (__int128)(int64_t)sext(x, we), o;
            o = rnd ? (v + ((__int128)1 << (rsh - 1))) >> rsh : v >> rsh;
            setlane(&r, es, base + i, !sat ? (uint64_t)o & m : dst_uns ? usat(c, o, es) : ssat(c, o, es));
        }
        wV(c, Rd, r, Q); return 1;
    }
    if (opc == 0x1c || opc == 0x1f) { // SCVTF/UCVTF/FCVTZS/FCVTZU fixed-point
        if (es == 0) return 0;
        int fbits = rsh, n = scalar ? 1 : (Q ? 16 : 8) >> es;
        if (es == 3 && !Q && !scalar) return 0;
        for (int i = 0; i < n; i++) {
            uint64_t x = lane(a, es, i), o;
            if (opc == 0x1c) o = int2fp(U ? x : sext(x, w), !U, fbits, es, c->fpcr);
            else o = f2int(f_flush(x, es, c->fpcr), es, fbits, 3, w, U) & m;
            setlane(&r, es, i, o);
        }
        wV(c, Rd, r, Q); return 1;
    }
    int n = scalar ? 1 : (Q ? 16 : 8) >> es;
    vreg_t d = c->vr[Rd];
    for (int i = 0; i < n; i++) {
        uint64_t x = lane(a, es, i), o; int64_t sx = slane(a, es, i);
        switch (opc) {
        case 0x00: o = U ? (rsh >= w ? 0 : x >> rsh) : (uint64_t)(sx >> (rsh >= w ? w - 1 : rsh)); break;                      // [SU]SHR
        case 0x02: o = lane(&d, es, i) + (U ? (rsh >= w ? 0 : x >> rsh) : (uint64_t)(sx >> (rsh >= w ? w - 1 : rsh))); break;  // [SU]SRA
        case 0x04: o = vshift(c, x, es, U, -rsh, 1, 0); break;                                                                 // [SU]RSHR
        case 0x06: o = lane(&d, es, i) + vshift(c, x, es, U, -rsh, 1, 0); break;                                               // [SU]RSRA
        case 0x0a: if (!U) o = x << lsh; else { uint64_t msk = (m << lsh) & m; o = (lane(&d, es, i) & ~msk) | ((x << lsh) & msk); } break; // SHL / SLI
        case 0x08: if (!U) return 0; { uint64_t msk = rsh >= w ? 0 : (m >> rsh); o = (lane(&d, es, i) & ~msk) | (rsh >= w ? 0 : x >> rsh); } break; // SRI
        case 0x0c: if (!U) return 0; o = usat(c, (__int128)sx << lsh, es); break;                                              // SQSHLU
        case 0x0e: o = vshift(c, x, es, U, lsh, 0, 1); break;                                                                  // [SU]QSHL
        default: return 0;
        }
        setlane(&r, es, i, o & m);
    }
    wV(c, Rd, r, Q);
    return 1;
}

static int exec_three_diff(CPU *c, uint32_t in, int scalar) {
    int Q = scalar ? 0 : BIT(in, 30), U = BIT(in, 29), es = BITS(in, 23, 22), opc = BITS(in, 15, 12);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    vreg_t *a = &c->vr[Rn], *b = &c->vr[Rm], r, d = c->vr[Rd]; memset(&r, 0, sizeof r);
    int ne = scalar ? 1 : 8 >> es, base = Q ? ne : 0; uint64_t wm = es < 3 ? emask(es + 1) : 0;
    if (!U && (opc == 9 || opc == 11 || opc == 13)) { // SQDMLAL / SQDMLSL / SQDMULL
        if (es != 1 && es != 2) return 0;
        for (int i = 0; i < ne; i++) {
            uint64_t p = ssat(c, (__int128)slane(a, es, base + i) * slane(b, es, base + i) * 2, es + 1);
            __int128 sp = (__int128)(int64_t)sext(p, 16 << es);
            uint64_t o = opc == 13 ? p : ssat(c, (__int128)slane(&d, es + 1, i) + (opc == 9 ? sp : -sp), es + 1);
            setlane(&r, es + 1, i, o);
        }
        wV(c, Rd, r, 1); return 1;
    }
    if (scalar) return 0;
    if (opc == 14 && !U && es == 3) { // PMULL/PMULL2 .1q
        uint64_t hi, lo = clmul64(a->d[Q], b->d[Q], &hi);
        r.d[0] = lo; r.d[1] = hi; c->vr[Rd] = r; return 1;
    }
    if (es == 3) return 0;
    if (opc == 4 || opc == 6) { // [R]ADDHN / [R]SUBHN
        vreg_t o = Q ? d : r;
        int w = 8 << es;
        for (int i = 0; i < ne; i++) {
            uint64_t v = opc == 4 ? lane(a, es + 1, i) + lane(b, es + 1, i) : lane(a, es + 1, i) - lane(b, es + 1, i);
            if (U) v += 1ull << (w - 1);
            setlane(&o, es, base + i, (v >> w) & emask(es));
        }
        wV(c, Rd, o, Q); return 1;
    }
    for (int i = 0; i < ne; i++) {
        int64_t xs = slane(a, es, base + i), ys = slane(b, es, base + i);
        uint64_t xu = lane(a, es, base + i), yu = lane(b, es, base + i);
        uint64_t x = U ? xu : (uint64_t)xs, y = U ? yu : (uint64_t)ys, o;
        switch (opc) {
        case 0: o = x + y; break;
        case 1: o = lane(a, es + 1, i) + y; break;
        case 2: o = x - y; break;
        case 3: o = lane(a, es + 1, i) - y; break;
        case 5: o = lane(&d, es + 1, i) + (U ? (xu > yu ? xu - yu : yu - xu) : (uint64_t)(xs > ys ? xs - ys : ys - xs)); break;
        case 7: o = U ? (xu > yu ? xu - yu : yu - xu) : (uint64_t)(xs > ys ? xs - ys : ys - xs); break;
        case 8: o = lane(&d, es + 1, i) + x * y; break;
        case 10: o = lane(&d, es + 1, i) - x * y; break;
        case 12: o = x * y; break;
        case 14: { if (es != 0 || U) return 0; uint64_t p = 0; for (int k = 0; k < 8; k++) if (BIT(xu, k)) p ^= yu << k; o = p; break; }
        default: return 0;
        }
        setlane(&r, es + 1, i, o & wm);
    }
    c->vr[Rd] = r; return 1;
}

static int exec_by_elem(CPU *c, uint32_t in, int scalar) {
    int Q = scalar ? 0 : BIT(in, 30), U = BIT(in, 29), size = BITS(in, 23, 22), L = BIT(in, 21), M = BIT(in, 20);
    int opc = BITS(in, 15, 12), H = BIT(in, 11);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm4 = BITS(in, 19, 16), Rm5 = (M << 4) | Rm4;
    vreg_t a = c->vr[Rn], d = c->vr[Rd], r; memset(&r, 0, sizeof r);
    uint32_t fpcr = c->fpcr;
    if (((opc == 1 || opc == 5) && !U) || opc == 9) { // FMLA / FMLS / FMUL / FMULX by element
        int es, idx, Rm;
        if (size == 0) { es = 1; idx = (H << 2) | (L << 1) | M; Rm = Rm4; }
        else if (size == 2) { es = 2; idx = (H << 1) | L; Rm = Rm5; }
        else if (size == 3 && !L) { es = 3; idx = H; Rm = Rm5; }
        else return 0;
        uint64_t e = lane(&c->vr[Rm], es, idx), sg = f_sign(es);
        int n = scalar ? 1 : (Q ? 16 : 8) >> es;
        if (es == 3 && !Q && !scalar) return 0;
        for (int i = 0; i < n; i++) {
            uint64_t x = lane(&a, es, i), o;
            if (opc == 9) o = fp_bin(U ? F_MULX : F_MUL, x, e, es, fpcr);
            else o = fp_fma(lane(&d, es, i), opc == 5 ? x ^ sg : x, e, es, fpcr);
            setlane(&r, es, i, o);
        }
        wV(c, Rd, r, Q); return 1;
    }
    if (size == 2 && !scalar && ((!U && (opc == 0 || opc == 4)) || (U && (opc == 8 || opc == 12)))) { // FMLAL/FMLSL(2) by element
        uint64_t e = c->vr[Rm4].h[(H << 2) | (L << 1) | M];
        int ne = Q ? 4 : 2, part = U, sub = (opc & 4) != 0;
        for (int i = 0; i < ne; i++) r.s[i] = (uint32_t)fp_fmlal(d.s[i], a.h[part * ne + i] ^ (sub ? 0x8000 : 0), e, fpcr);
        wV(c, Rd, r, Q); return 1;
    }
    if (U && (opc & 9) == 1) { // FCMLA by element
        int es, idx;
        if (size == 1) { es = 1; idx = (H << 1) | L; } else if (size == 2 && !L) { es = 2; idx = H; } else return 0;
        if (scalar) return 0;
        vreg_t mv = c->vr[Rm5];
        int n = (Q ? 16 : 8) >> es;
        for (int e = 0; e < n / 2; e++) fcmla_pair(&r, &d, &a, &mv, es, e, idx, (opc >> 1) & 3, fpcr);
        wV(c, Rd, r, Q); return 1;
    }
    if (!scalar && ((opc == 14 && size == 2) || (opc == 15 && !U && (size == 0 || size == 2)))) { // [SU]DOT, SUDOT, USDOT by element
        int idx = (H << 1) | L, sn, sm;
        if (opc == 14) sn = sm = !U; else if (size == 0) { sn = 1; sm = 0; } else { sn = 0; sm = 1; }
        vreg_t mv = c->vr[Rm5];
        for (int i = 0; i < (Q ? 4 : 2); i++) {
            int64_t s = 0;
            for (int k = 0; k < 4; k++) s += dotb(a.b[4 * i + k], sn) * dotb(mv.b[4 * idx + k], sm);
            r.s[i] = d.s[i] + (uint32_t)s;
        }
        wV(c, Rd, r, Q); return 1;
    }
    int es = size, idx, Rm;
    if (es == 1) { idx = (H << 2) | (L << 1) | M; Rm = Rm4; } else if (es == 2) { idx = (H << 1) | L; Rm = Rm5; } else return 0;
    uint64_t e = lane(&c->vr[Rm], es, idx); int64_t se = slane(&c->vr[Rm], es, idx);
    int n = scalar ? 1 : (Q ? 16 : 8) >> es; uint64_t m = emask(es);
    if ((!U && opc == 8) || (U && (opc == 0 || opc == 4))) { // MUL / MLA / MLS
        if (scalar) return 0;
        for (int i = 0; i < n; i++) {
            uint64_t p = lane(&a, es, i) * e, o = !U ? p : opc == 0 ? lane(&d, es, i) + p : lane(&d, es, i) - p;
            setlane(&r, es, i, o & m);
        }
        wV(c, Rd, r, Q); return 1;
    }
    if (opc == 10 || opc == 2 || opc == 6) { // [SU]MULL / [SU]MLAL / [SU]MLSL by element
        if (scalar) return 0;
        int ne = 8 >> es, base = Q ? ne : 0; uint64_t wm = emask(es + 1);
        for (int i = 0; i < ne; i++) {
            uint64_t p = U ? lane(&a, es, base + i) * e : (uint64_t)(slane(&a, es, base + i) * se);
            uint64_t o = opc == 10 ? p : opc == 2 ? lane(&d, es + 1, i) + p : lane(&d, es + 1, i) - p;
            setlane(&r, es + 1, i, o & wm);
        }
        c->vr[Rd] = r; return 1;
    }
    if (!U && (opc == 3 || opc == 7 || opc == 11)) { // SQDMLAL / SQDMLSL / SQDMULL by element
        int ne = scalar ? 1 : 8 >> es, base = Q ? ne : 0;
        for (int i = 0; i < ne; i++) {
            uint64_t p = ssat(c, (__int128)slane(&a, es, base + i) * se * 2, es + 1);
            __int128 sp = (__int128)(int64_t)sext(p, 16 << es);
            uint64_t o = opc == 11 ? p : ssat(c, (__int128)slane(&d, es + 1, i) + (opc == 3 ? sp : -sp), es + 1);
            setlane(&r, es + 1, i, o);
        }
        wV(c, Rd, r, 1); return 1;
    }
    if (!U && (opc == 12 || opc == 13)) { // SQDMULH / SQRDMULH by element
        for (int i = 0; i < n; i++) setlane(&r, es, i, sqdmulh(c, slane(&a, es, i), se, es, opc == 13));
        wV(c, Rd, r, Q); return 1;
    }
    if (U && (opc == 13 || opc == 15)) { // SQRDMLAH / SQRDMLSH by element
        for (int i = 0; i < n; i++) setlane(&r, es, i, sqrdmlah(c, slane(&d, es, i), slane(&a, es, i), se, es, opc == 15));
        wV(c, Rd, r, Q); return 1;
    }
    return 0;
}

static int exec_permute(CPU *c, uint32_t in) {
    int Q = BIT(in, 30), es = BITS(in, 23, 22), opc = BITS(in, 14, 12);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    vreg_t *a = &c->vr[Rn], *b = &c->vr[Rm], r; memset(&r, 0, sizeof r);
    int n = (Q ? 16 : 8) >> es, half = n / 2;
    for (int i = 0; i < n; i++) {
        uint64_t o;
        switch (opc) {
        case 1: o = (2 * i < n) ? lane(a, es, 2 * i) : lane(b, es, 2 * i - n); break;              // UZP1
        case 5: o = (2 * i < n) ? lane(a, es, 2 * i + 1) : lane(b, es, 2 * i - n + 1); break;      // UZP2
        case 2: o = (i & 1) ? lane(b, es, i - 1) : lane(a, es, i); break;                          // TRN1
        case 6: o = (i & 1) ? lane(b, es, i) : lane(a, es, i + 1); break;                          // TRN2
        case 3: o = (i & 1) ? lane(b, es, i / 2) : lane(a, es, i / 2); break;                      // ZIP1
        case 7: o = (i & 1) ? lane(b, es, half + i / 2) : lane(a, es, half + i / 2); break;        // ZIP2
        default: return 0;
        }
        setlane(&r, es, i, o);
    }
    wV(c, Rd, r, Q); return 1;
}

// scalar pairwise: ADDP Dd, Vn.2D ; FADDP / FMAXP / FMINP / FMAXNMP / FMINNMP (U=1 single/double, U=0 half)
static int exec_scalar_pairwise(CPU *c, uint32_t in) {
    int U = BIT(in, 29), size = BITS(in, 23, 22), opc = BITS(in, 16, 12);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    vreg_t *a = &c->vr[Rn];
    if (!U && opc == 0x1b && size == 3) { wS(c, Rd, 3, a->d[0] + a->d[1]); return 1; }
    if (opc != 0x0c && opc != 0x0d && opc != 0x0f) return 0;
    int hi = size >> 1, es = U ? 2 + (size & 1) : 1, op;
    if (!U && (size & 1)) return 0;
    if (opc == 0x0d) { if (hi) return 0; op = F_ADD; }
    else if (opc == 0x0f) op = hi ? F_MIN : F_MAX;
    else op = hi ? F_MINNM : F_MAXNM;
    wS(c, Rd, es, fp_bin(op, lane(a, es, 0), lane(a, es, 1), es, c->fpcr));
    return 1;
}

static int exec_tbl(CPU *c, uint32_t in) {
    int Q = BIT(in, 30), len = BITS(in, 14, 13) + 1, tbx = BIT(in, 12);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    uint8_t table[64];
    for (int i = 0; i < len; i++) memcpy(table + 16 * i, &c->vr[(Rn + i) & 31], 16);
    vreg_t idx = c->vr[Rm], r = tbx ? c->vr[Rd] : (vreg_t){0};
    for (int i = 0; i < (Q ? 16 : 8); i++) {
        int k = idx.b[i];
        if (k < 16 * len) r.b[i] = table[k]; else if (!tbx) r.b[i] = 0;
    }
    wV(c, Rd, r, Q); return 1;
}

static int exec_ext(CPU *c, uint32_t in) {
    int Q = BIT(in, 30), imm4 = BITS(in, 14, 11);
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    uint8_t buf[32]; int n = Q ? 16 : 8;
    memcpy(buf, &c->vr[Rn], n); memcpy(buf + n, &c->vr[Rm], n);
    vreg_t r; memset(&r, 0, sizeof r); memcpy(&r, buf + imm4, n);
    c->vr[Rd] = r; return 1;
}

// ================================================================ cryptographic extensions
static inline uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t rol32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
static inline uint64_t ror64(uint64_t x, int n) { return n ? (x >> n) | (x << (64 - n)) : x; }

static int exec_aes(CPU *c, uint32_t in) { // AESE / AESD / AESMC / AESIMC
    int opc = BITS(in, 16, 12), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    vreg_t s = c->vr[Rn], r;
    if (opc == 4 || opc == 5) {
        for (int i = 0; i < 16; i++) s.b[i] ^= c->vr[Rd].b[i];
        for (int col = 0; col < 4; col++)
            for (int row = 0; row < 4; row++) {
                int src = row + 4 * ((opc == 4 ? col + row : col - row + 4) & 3); // (Inv)ShiftRows
                r.b[row + 4 * col] = opc == 4 ? aes_sbox[s.b[src]] : aes_isbox[s.b[src]];
            }
    } else if (opc == 6 || opc == 7) {
        static const uint8_t mc[2][4] = { { 2, 3, 1, 1 }, { 14, 11, 13, 9 } };
        const uint8_t *k = mc[opc == 7];
        for (int col = 0; col < 4; col++)
            for (int row = 0; row < 4; row++) {
                uint8_t v = 0;
                for (int j = 0; j < 4; j++) v ^= gmul(s.b[4 * col + j], k[(j - row + 4) & 3]);
                r.b[row + 4 * col] = v;
            }
    } else return 0;
    c->vr[Rd] = r; return 1;
}

static inline uint32_t sha_ch(uint32_t x, uint32_t y, uint32_t z) { return ((y ^ z) & x) ^ z; }
static inline uint32_t sha_maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | ((x | y) & z); }
static inline uint32_t sha_par(uint32_t x, uint32_t y, uint32_t z) { return x ^ y ^ z; }

static int exec_sha_3reg(CPU *c, uint32_t in) { // SHA1C/P/M/SU0, SHA256H/H2/SU1
    int opc = BITS(in, 14, 12), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    vreg_t x = c->vr[Rd], y = c->vr[Rn], w = c->vr[Rm], r;
    if (opc <= 2) {
        uint32_t e = y.s[0];
        for (int i = 0; i < 4; i++) {
            uint32_t t = opc == 0 ? sha_ch(x.s[1], x.s[2], x.s[3]) : opc == 1 ? sha_par(x.s[1], x.s[2], x.s[3]) : sha_maj(x.s[1], x.s[2], x.s[3]);
            e += rol32(x.s[0], 5) + t + w.s[i];
            x.s[1] = rol32(x.s[1], 30);
            uint32_t top = x.s[3]; x.s[3] = x.s[2]; x.s[2] = x.s[1]; x.s[1] = x.s[0]; x.s[0] = e; e = top;
        }
        c->vr[Rd] = x; return 1;
    }
    if (opc == 3) { // SHA1SU0
        r.d[0] = x.d[1]; r.d[1] = y.d[0];
        r.d[0] ^= x.d[0] ^ w.d[0]; r.d[1] ^= x.d[1] ^ w.d[1];
        c->vr[Rd] = r; return 1;
    }
    if (opc == 4 || opc == 5) { // SHA256H / SHA256H2
        vreg_t X = opc == 4 ? x : y, Y = opc == 4 ? y : x;
        for (int i = 0; i < 4; i++) {
            uint32_t ch = sha_ch(Y.s[0], Y.s[1], Y.s[2]), maj = sha_maj(X.s[0], X.s[1], X.s[2]);
            uint32_t t = Y.s[3] + (ror32(Y.s[0], 6) ^ ror32(Y.s[0], 11) ^ ror32(Y.s[0], 25)) + ch + w.s[i];
            X.s[3] += t;
            Y.s[3] = t + (ror32(X.s[0], 2) ^ ror32(X.s[0], 13) ^ ror32(X.s[0], 22)) + maj;
            uint32_t yt = Y.s[3], xt = X.s[3];        // ROL(Y:X, 32)
            Y.s[3] = Y.s[2]; Y.s[2] = Y.s[1]; Y.s[1] = Y.s[0]; Y.s[0] = xt;
            X.s[3] = X.s[2]; X.s[2] = X.s[1]; X.s[1] = X.s[0]; X.s[0] = yt;
        }
        c->vr[Rd] = opc == 4 ? X : Y; return 1;
    }
    if (opc == 6) { // SHA256SU1
        uint32_t t0[4] = { y.s[1], y.s[2], y.s[3], w.s[0] };
        for (int i = 0; i < 4; i++) {
            uint32_t v = i < 2 ? w.s[2 + i] : r.s[i - 2];
            v = ror32(v, 17) ^ ror32(v, 19) ^ (v >> 10);
            r.s[i] = v + x.s[i] + t0[i];
        }
        c->vr[Rd] = r; return 1;
    }
    return 0;
}

static int exec_sha_2reg(CPU *c, uint32_t in) { // SHA1H, SHA1SU1, SHA256SU0
    int opc = BITS(in, 16, 12), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    vreg_t x = c->vr[Rd], y = c->vr[Rn], r; memset(&r, 0, sizeof r);
    if (opc == 0) { r.s[0] = rol32(y.s[0], 30); c->vr[Rd] = r; return 1; }
    if (opc == 1) {
        uint32_t t[4] = { x.s[0] ^ y.s[1], x.s[1] ^ y.s[2], x.s[2] ^ y.s[3], x.s[3] };
        r.s[0] = rol32(t[0], 1); r.s[1] = rol32(t[1], 1); r.s[2] = rol32(t[2], 1);
        r.s[3] = rol32(t[3], 1) ^ rol32(t[0], 2);
        c->vr[Rd] = r; return 1;
    }
    if (opc == 2) {
        uint32_t t[4] = { x.s[1], x.s[2], x.s[3], y.s[0] };
        for (int i = 0; i < 4; i++) r.s[i] = (ror32(t[i], 7) ^ ror32(t[i], 18) ^ (t[i] >> 3)) + x.s[i];
        c->vr[Rd] = r; return 1;
    }
    return 0;
}

// SM3 and SM4 (FEAT_SM3, FEAT_SM4), from the Arm ARM pseudocode. Lanes: s[0] = bits 31:0 ... s[3] = 127:96.
//   SM3SS1 Vd,Vn,Vm,Va:  d<127:96> = ROL(ROL(n<127:96>,12) + m<127:96> + a<127:96>, 7); d<95:0> = 0
//   SM3TT1A/B Vd,Vn,Vm.S[i]: Wj = m.s[i]
//       TT1 = A: d3^d2^d1 / B: (d3&d2)|(d3&d1)|(d2&d1);  SS2 = n3 ^ ROL(d3,12)
//       TT1 = TT1 + d0 + SS2 + Wj;  result = { d1, ROL(d2,9), d3, TT1 }   (s[0]..s[3])
//   SM3TT2A/B Vd,Vn,Vm.S[i]: TT2 = A: d3^d2^d1 / B: (d3&d2)|(~d3&d1)
//       TT2 = TT2 + d0 + n3 + Wj;  result = { d1, ROL(d2,19), d3, P0(TT2) },  P0(x) = x^ROL(x,9)^ROL(x,17)
//   SM3PARTW1 Vd,Vn,Vm: r<95:0> = (d^n)<95:0> ^ {ROL(m1,15), ROL(m2,15), ROL(m3,15)}  (lanes 0..2)
//       for i = 0..3: if i == 3: r3 = (d^n)3 ^ ROL(r0,15);  ri = P1(ri),  P1(x) = x^ROL(x,15)^ROL(x,23)
//   SM3PARTW2 Vd,Vn,Vm: t = n ^ ROL(m,7) (per lane); r = d ^ t; t2 = ROL(t0,15); r3 ^= P1(t2)
//   SM4E Vd,Vn:  x = Vd; for k = 0..3: t = x3^x2^x1^n.s[k]; t = Sbox bytes(t);
//       t ^= ROL(t,2)^ROL(t,10)^ROL(t,18)^ROL(t,24); x = { x1, x2, x3, t ^ x0 }
//   SM4EKEY Vd,Vn,Vm: as SM4E starting from Vn with constants m.s[k] and t ^= ROL(t,13)^ROL(t,23)
static const uint8_t sm4_sbox[256] = {
    0xd6,0x90,0xe9,0xfe,0xcc,0xe1,0x3d,0xb7,0x16,0xb6,0x14,0xc2,0x28,0xfb,0x2c,0x05,
    0x2b,0x67,0x9a,0x76,0x2a,0xbe,0x04,0xc3,0xaa,0x44,0x13,0x26,0x49,0x86,0x06,0x99,
    0x9c,0x42,0x50,0xf4,0x91,0xef,0x98,0x7a,0x33,0x54,0x0b,0x43,0xed,0xcf,0xac,0x62,
    0xe4,0xb3,0x1c,0xa9,0xc9,0x08,0xe8,0x95,0x80,0xdf,0x94,0xfa,0x75,0x8f,0x3f,0xa6,
    0x47,0x07,0xa7,0xfc,0xf3,0x73,0x17,0xba,0x83,0x59,0x3c,0x19,0xe6,0x85,0x4f,0xa8,
    0x68,0x6b,0x81,0xb2,0x71,0x64,0xda,0x8b,0xf8,0xeb,0x0f,0x4b,0x70,0x56,0x9d,0x35,
    0x1e,0x24,0x0e,0x5e,0x63,0x58,0xd1,0xa2,0x25,0x22,0x7c,0x3b,0x01,0x21,0x78,0x87,
    0xd4,0x00,0x46,0x57,0x9f,0xd3,0x27,0x52,0x4c,0x36,0x02,0xe7,0xa0,0xc4,0xc8,0x9e,
    0xea,0xbf,0x8a,0xd2,0x40,0xc7,0x38,0xb5,0xa3,0xf7,0xf2,0xce,0xf9,0x61,0x15,0xa1,
    0xe0,0xae,0x5d,0xa4,0x9b,0x34,0x1a,0x55,0xad,0x93,0x32,0x30,0xf5,0x8c,0xb1,0xe3,
    0x1d,0xf6,0xe2,0x2e,0x82,0x66,0xca,0x60,0xc0,0x29,0x23,0xab,0x0d,0x53,0x4e,0x6f,
    0xd5,0xdb,0x37,0x45,0xde,0xfd,0x8e,0x2f,0x03,0xff,0x6a,0x72,0x6d,0x6c,0x5b,0x51,
    0x8d,0x1b,0xaf,0x92,0xbb,0xdd,0xbc,0x7f,0x11,0xd9,0x5c,0x41,0x1f,0x10,0x5a,0xd8,
    0x0a,0xc1,0x31,0x88,0xa5,0xcd,0x7b,0xbd,0x2d,0x74,0xd0,0x12,0xb8,0xe5,0xb4,0xb0,
    0x89,0x69,0x97,0x4a,0x0c,0x96,0x77,0x7e,0x65,0xb9,0xf1,0x09,0xc5,0x6e,0xc6,0x84,
    0x18,0xf0,0x7d,0xec,0x3a,0xdc,0x4d,0x20,0x79,0xee,0x5f,0x3e,0xd7,0xcb,0x39,0x48 };
static inline uint32_t sm3_p1(uint32_t x) { return x ^ rol32(x, 15) ^ rol32(x, 23); }
static int exec_sm34(CPU *c, uint32_t in) {
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    vreg_t d = c->vr[Rd], n = c->vr[Rn], m = c->vr[Rm], r;
    if ((in & 0xffe08000) == 0xce400000) {                    // SM3SS1
        vreg_t a = c->vr[BITS(in, 14, 10)];
        memset(&r, 0, sizeof r);
        r.s[3] = rol32(rol32(n.s[3], 12) + m.s[3] + a.s[3], 7);
    } else if ((in & 0xffe0c000) == 0xce408000) {             // SM3TT1A/1B/2A/2B
        uint32_t wj = m.s[BITS(in, 13, 12)], t;
        int op = BITS(in, 11, 10);                            // 0 TT1A, 1 TT1B, 2 TT2A, 3 TT2B
        if (op < 2) {
            t = op == 0 ? d.s[3] ^ d.s[2] ^ d.s[1] : (d.s[3] & d.s[2]) | (d.s[3] & d.s[1]) | (d.s[2] & d.s[1]);
            t += d.s[0] + (n.s[3] ^ rol32(d.s[3], 12)) + wj;
            r.s[1] = rol32(d.s[2], 9);
        } else {
            t = op == 2 ? d.s[3] ^ d.s[2] ^ d.s[1] : (d.s[3] & d.s[2]) | (~d.s[3] & d.s[1]);
            t += d.s[0] + n.s[3] + wj;
            t = t ^ rol32(t, 9) ^ rol32(t, 17);
            r.s[1] = rol32(d.s[2], 19);
        }
        r.s[0] = d.s[1]; r.s[2] = d.s[3]; r.s[3] = t;
    } else if ((in & 0xffe0fc00) == 0xce60c000) {             // SM3PARTW1
        for (int i = 0; i < 3; i++) r.s[i] = d.s[i] ^ n.s[i] ^ rol32(m.s[i + 1], 15);
        for (int i = 0; i < 4; i++) {
            if (i == 3) r.s[3] = d.s[3] ^ n.s[3] ^ rol32(r.s[0], 15);
            r.s[i] = sm3_p1(r.s[i]);
        }
    } else if ((in & 0xffe0fc00) == 0xce60c400) {             // SM3PARTW2
        uint32_t t[4];
        for (int i = 0; i < 4; i++) { t[i] = n.s[i] ^ rol32(m.s[i], 7); r.s[i] = d.s[i] ^ t[i]; }
        r.s[3] ^= sm3_p1(rol32(t[0], 15));
    } else if ((in & 0xffe0fc00) == 0xce60c800 || (in & 0xfffffc00) == 0xcec08400) { // SM4EKEY, SM4E
        int key = BIT(in, 23) == 0;
        vreg_t x = key ? n : d, k = key ? m : n;
        for (int i = 0; i < 4; i++) {
            uint32_t t = x.s[3] ^ x.s[2] ^ x.s[1] ^ k.s[i], u = 0;
            for (int b = 0; b < 4; b++) u |= (uint32_t)sm4_sbox[(t >> (8 * b)) & 0xff] << (8 * b);
            u ^= key ? rol32(u, 13) ^ rol32(u, 23) : rol32(u, 2) ^ rol32(u, 10) ^ rol32(u, 18) ^ rol32(u, 24);
            u ^= x.s[0];
            x.s[0] = x.s[1]; x.s[1] = x.s[2]; x.s[2] = x.s[3]; x.s[3] = u;
        }
        r = x;
    } else return 0;
    c->vr[Rd] = r; return 1;
}

#define SIG512_0(x) (ror64(x, 28) ^ ror64(x, 34) ^ ror64(x, 39))
#define SIG512_1(x) (ror64(x, 14) ^ ror64(x, 18) ^ ror64(x, 41))
static int exec_sha3(CPU *c, uint32_t in) { // EOR3, BCAX, RAX1, XAR, SHA512H/H2/SU0/SU1
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16), Ra = BITS(in, 14, 10);
    vreg_t n = c->vr[Rn], m = c->vr[Rm], w = c->vr[Rd], r;
    // SHA512 (FEAT_SHA512), as the Arm ARM's pseudocode: lanes d[0] = bits 63:0, d[1] = 127:64
    if ((in & 0xffe0fc00) == 0xce608000) {                    // SHA512H Qd, Qn, Vm.2D
        uint64_t t = (m.d[1] & n.d[0]) ^ (~m.d[1] & n.d[1]);
        r.d[1] = t + SIG512_1(m.d[1]) + w.d[1];
        uint64_t u = r.d[1] + m.d[0];
        r.d[0] = ((u & m.d[1]) ^ (~u & n.d[0])) + SIG512_1(u) + w.d[0];
        c->vr[Rd] = r; return 1;
    }
    if ((in & 0xffe0fc00) == 0xce608400) {                    // SHA512H2 Qd, Qn, Vm.2D
        uint64_t t = (n.d[0] & m.d[1]) ^ (n.d[0] & m.d[0]) ^ (m.d[1] & m.d[0]);
        r.d[1] = t + SIG512_0(m.d[0]) + w.d[1];
        r.d[0] = ((r.d[1] & m.d[0]) ^ (r.d[1] & m.d[1]) ^ (m.d[1] & m.d[0])) + SIG512_0(r.d[1]) + w.d[0];
        c->vr[Rd] = r; return 1;
    }
    if ((in & 0xffe0fc00) == 0xce608800) {                    // SHA512SU1 Vd.2D, Vn.2D, Vm.2D
        for (int i = 0; i < 2; i++) r.d[i] = w.d[i] + (ror64(n.d[i], 19) ^ ror64(n.d[i], 61) ^ (n.d[i] >> 6)) + m.d[i];
        c->vr[Rd] = r; return 1;
    }
    if ((in & 0xfffffc00) == 0xcec08000) {                    // SHA512SU0 Vd.2D, Vn.2D
        r.d[0] = w.d[0] + (ror64(w.d[1], 1) ^ ror64(w.d[1], 8) ^ (w.d[1] >> 7));
        r.d[1] = w.d[1] + (ror64(n.d[0], 1) ^ ror64(n.d[0], 8) ^ (n.d[0] >> 7));
        c->vr[Rd] = r; return 1;
    }
    if (exec_sm34(c, in)) return 1;
    if ((in & 0xffe08000) == 0xce000000 || (in & 0xffe08000) == 0xce200000) {
        vreg_t a = c->vr[Ra];
        for (int i = 0; i < 2; i++) r.d[i] = BIT(in, 21) ? n.d[i] ^ (m.d[i] & ~a.d[i]) : n.d[i] ^ m.d[i] ^ a.d[i];
    } else if ((in & 0xffe0fc00) == 0xce608c00) {
        for (int i = 0; i < 2; i++) r.d[i] = n.d[i] ^ ror64(m.d[i], 63);
    } else if ((in & 0xffe00000) == 0xce800000) {
        int imm6 = BITS(in, 15, 10);
        for (int i = 0; i < 2; i++) r.d[i] = ror64(n.d[i] ^ m.d[i], imm6);
    } else return 0;
    c->vr[Rd] = r; return 1;
}

// The most common scalar instructions, single and double, decoded ahead of the general decoder:
// FADD/FSUB/FMUL/FDIV, FMADD/FMSUB/FNMADD/FNMSUB, FCMP/FCMPE (register) and SCVTF/UCVTF (integer),
// and vector FADD/FSUB/FMUL/FDIV/FMLA/FMLS.
// What a fast path cannot finish is left to exec_fp_scalar (0 is returned before anything is written).
static inline __attribute__((always_inline)) int fast_bin(int opc, uint64_t a, uint64_t b, int es, uint64_t *r) {
    switch (opc) {                // a case per operation, so that each host operation is inlined on its own
    case 0: return hw_fast(H_MUL, a, b, 0, es, r);
    case 1: return hw_fast(H_DIV, a, b, 0, es, r);
    case 2: return hw_fast(H_ADD, a, b, 0, es, r);
    case 3: return hw_fast(H_SUB, a, b, 0, es, r);
    }
    return 0;
}
// Vector FADD/FSUB/FMUL/FDIV/FMLA/FMLS (op; neg: FMLS) on n lanes of format es
static inline __attribute__((always_inline)) int fast_vec(int op, uint64_t neg, CPU *c, int Rd, int Rn, int Rm, int n, int es) {
    const vreg_t *a = &c->vr[Rn], *b = &c->vr[Rm], *d = &c->vr[Rd];
    vreg_t r; r.d[1] = 0;
    for (int i = 0; i < n; i++) {
        uint64_t o;
        if (!hw_fast(op, lane(a, es, i) ^ neg, lane(b, es, i), lane(d, es, i), es, &o)) return 0;
        setlane(&r, es, i, o);
    }
    c->vr[Rd] = r; return 1;
}
static inline __attribute__((always_inline)) int fp_fast(CPU *c, uint32_t in) {
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16), dbl = BIT(in, 22);
    uint64_t r;
    if ((in & 0x7fbefc00) == 0x1e220000) {                    // SCVTF/UCVTF (integer)
        uint64_t v = rX(c, Rn);
        if (!BIT(in, 31)) v = BIT(in, 16) ? (uint32_t)v : sext(v, 32);
        else if (BIT(in, 16) && (int64_t)v < 0) return 0;
        if (dbl) wS(c, Rd, 3, d2u((double)(int64_t)v)); else wS(c, Rd, 2, f2u((float)(int64_t)v));
        return 1;
    }
    if (c->fpcr & FPCR_FZ) return 0;
    if ((in & 0xffa00c00) == 0x1e200800) {                    // FMUL, FDIV, FADD, FSUB
        int opc = BITS(in, 15, 12);
        if (!(dbl ? fast_bin(opc, c->vr[Rn].d[0], c->vr[Rm].d[0], 3, &r) : fast_bin(opc, c->vr[Rn].s[0], c->vr[Rm].s[0], 2, &r))) return 0;
        wS(c, Rd, 2 + dbl, r); return 1;
    }
    if ((in & 0xff800000) == 0x1f000000) {                    // FMADD, FMSUB, FNMADD, FNMSUB
        int o1 = BIT(in, 21), o0 = BIT(in, 15), Ra = BITS(in, 14, 10);
        if (dbl) {
            uint64_t sg = f_sign(3), a = c->vr[Ra].d[0] ^ (o1 ? sg : 0), n = c->vr[Rn].d[0] ^ (o0 != o1 ? sg : 0);
            if (!hw_fast(H_FMA, n, c->vr[Rm].d[0], a, 3, &r)) return 0;
        } else {
            uint64_t sg = f_sign(2), a = c->vr[Ra].s[0] ^ (o1 ? sg : 0), n = c->vr[Rn].s[0] ^ (o0 != o1 ? sg : 0);
            if (!hw_fast(H_FMA, n, c->vr[Rm].s[0], a, 2, &r)) return 0;
        }
        wS(c, Rd, 2 + dbl, r); return 1;
    }
    if ((in & 0xffa0fc07) == 0x1e202000) {                    // FCMP, FCMPE: no NaN, so no exception
        uint64_t a = dbl ? c->vr[Rn].d[0] : c->vr[Rn].s[0], b = BIT(in, 3) ? 0 : dbl ? c->vr[Rm].d[0] : c->vr[Rm].s[0];
        if (dbl ? !f_notnan(a, 3) || !f_notnan(b, 3) : !f_notnan(a, 2) || !f_notnan(b, 2)) return 0;
        double x = dbl ? u2d(a) : u2f((uint32_t)a), y = dbl ? u2d(b) : u2f((uint32_t)b);
        c->n = x < y; c->z = x == y; c->c = !(x < y); c->v = 0;
        return 1;
    }
    if ((in & 0x9f200400) == 0x0e200400) {                    // vector three same
        int key = (BIT(in, 29) << 6) | (BIT(in, 23) << 5) | BITS(in, 15, 11), Q = BIT(in, 30);
        if (dbl) {
            if (!Q) return 0;
            switch (key) {
            case 0x1a: return fast_vec(H_ADD, 0, c, Rd, Rn, Rm, 2, 3);
            case 0x3a: return fast_vec(H_SUB, 0, c, Rd, Rn, Rm, 2, 3);
            case 0x5b: return fast_vec(H_MUL, 0, c, Rd, Rn, Rm, 2, 3);
            case 0x5f: return fast_vec(H_DIV, 0, c, Rd, Rn, Rm, 2, 3);
            case 0x19: return fast_vec(H_FMA, 0, c, Rd, Rn, Rm, 2, 3);
            case 0x39: return fast_vec(H_FMA, f_sign(3), c, Rd, Rn, Rm, 2, 3);
            }
        } else {
            int n = Q ? 4 : 2;
            switch (key) {
            case 0x1a: return fast_vec(H_ADD, 0, c, Rd, Rn, Rm, n, 2);
            case 0x3a: return fast_vec(H_SUB, 0, c, Rd, Rn, Rm, n, 2);
            case 0x5b: return fast_vec(H_MUL, 0, c, Rd, Rn, Rm, n, 2);
            case 0x5f: return fast_vec(H_DIV, 0, c, Rd, Rn, Rm, n, 2);
            case 0x19: return fast_vec(H_FMA, 0, c, Rd, Rn, Rm, n, 2);
            case 0x39: return fast_vec(H_FMA, f_sign(2), c, Rd, Rn, Rm, n, 2);
            }
        }
        return 0;
    }
    return 0;
}

static int fp_simd_dispatch(CPU *c, uint32_t in);
int exec_fp_simd(CPU *c, uint32_t in) {
    fp_sync(c);
    if (fp_fast(c, in)) return 1;
    return fp_simd_dispatch(c, in);
}
static int fp_simd_dispatch(CPU *c, uint32_t in) {
    // scalar floating point
    if ((in & 0x5f000000) == 0x1e000000 || (in & 0x5f000000) == 0x1f000000) {
        if (BIT(in, 30) == 0 && BIT(in, 28) == 1) return exec_fp_scalar(c, in);
    }
    // Advanced SIMD vector: 0 Q U 01110 ...
    if ((in & 0x9f000000) == 0x0e000000) {
        if (BIT(in, 21)) {
            if (BIT(in, 10)) return exec_three_same(c, in, 0);
            if (BITS(in, 11, 10) == 2) {
                switch (BITS(in, 20, 17)) {
                case 0: return exec_two_misc(c, in, 0);
                case 8: return exec_across(c, in);
                case 0xc: return exec_two_misc_fp16(c, in, 0);
                case 4: if ((in & 0xffff0c00) == 0x4e280800) return exec_aes(c, in); return 0;
                }
                return 0;
            }
            if (BITS(in, 11, 10) == 0) return exec_three_diff(c, in, 0);
            return 0;
        }
        // bit21 == 0
        if (BITS(in, 28, 21) == 0x70 && BIT(in, 15) == 0 && BIT(in, 10) == 1) return exec_copy(c, in, 0);
        if (BIT(in, 22) && BITS(in, 15, 14) == 0 && BIT(in, 10)) // FP16 three same
            return exec_fp_three_same(c, in, 1, (BIT(in, 29) << 6) | (BIT(in, 23) << 5) | 0x18 | BITS(in, 13, 11), 0);
        if (BIT(in, 15) && BIT(in, 10)) return exec_three_extra(c, in, 0);
        if (BITS(in, 29, 29) == 0 && BITS(in, 11, 10) == 2 && BIT(in, 15) == 0) return exec_permute(c, in);
        if (BITS(in, 29, 29) == 0 && BITS(in, 11, 10) == 0 && BIT(in, 15) == 0 && BITS(in, 23, 21) == 0) return exec_tbl(c, in);
        if (BITS(in, 29, 29) == 1 && BIT(in, 15) == 0 && BIT(in, 10) == 0 && BITS(in, 23, 21) == 0) return exec_ext(c, in);
        return 0;
    }
    if ((in & 0x9f000000) == 0x0f000000) {               // 0 Q U 01111 ...: modimm / shift imm / by element
        if (BIT(in, 10)) {
            if (BITS(in, 22, 19) == 0) return exec_modimm(c, in);
            return exec_shift_imm(c, in, 0);
        }
        return exec_by_elem(c, in, 0);
    }
    // Advanced SIMD scalar: 01 U 11110 ...
    if ((in & 0xdf000000) == 0x5e000000) {
        if (BIT(in, 21)) {
            if (BIT(in, 10)) return exec_three_same(c, in, 1);
            if (BITS(in, 11, 10) == 2) {
                switch (BITS(in, 20, 17)) {
                case 0: return exec_two_misc(c, in, 1);
                case 8: return exec_scalar_pairwise(c, in);
                case 0xc: return exec_two_misc_fp16(c, in, 1);
                case 4: if ((in & 0xffff0c00) == 0x5e280800) return exec_sha_2reg(c, in); return 0;
                }
                return 0;
            }
            if (BITS(in, 11, 10) == 0) return exec_three_diff(c, in, 1);
            return 0;
        }
        if (BITS(in, 28, 21) == 0xf0 && BIT(in, 10) && BIT(in, 15) == 0) return exec_copy(c, in, 1);
        if (BIT(in, 22) && BITS(in, 15, 14) == 0 && BIT(in, 10)) // FP16 scalar three same
            return exec_fp_three_same(c, in, 1, (BIT(in, 29) << 6) | (BIT(in, 23) << 5) | 0x18 | BITS(in, 13, 11), 1);
        if (BIT(in, 15) && BIT(in, 10)) return exec_three_extra(c, in, 1);
        if ((in & 0xffe08c00) == 0x5e000000) return exec_sha_3reg(c, in);
        return 0;
    }
    if ((in & 0xdf000000) == 0x5f000000) {
        if (BIT(in, 10)) return exec_shift_imm(c, in, 1);
        return exec_by_elem(c, in, 1);
    }
    if ((in >> 24) == 0xce) return exec_sha3(c, in);
    return 0;
}

// ---------------------------------------------------------------- SIMD structure loads/stores
int exec_simd_ldst(CPU *c, uint32_t in) {
    int Q = BIT(in, 30), L = BIT(in, 22), post = BIT(in, 23), single = BIT(in, 24);
    int Rm = BITS(in, 20, 16), Rn = BITS(in, 9, 5), Rt = BITS(in, 4, 0);
    int opc = BITS(in, 15, 12), size = BITS(in, 11, 10);
    uint64_t addr = rXSP(c, Rn), total = 0;
    if (!single) {
        int rpt, selem;
        switch (opc) {
        case 0: rpt = 1; selem = 4; break; case 2: rpt = 4; selem = 1; break;
        case 4: rpt = 1; selem = 3; break; case 6: rpt = 3; selem = 1; break;
        case 7: rpt = 1; selem = 1; break; case 8: rpt = 1; selem = 2; break;
        case 10: rpt = 2; selem = 1; break; default: return 0;
        }
        int es = size, eb = 1 << es, n = (Q ? 16 : 8) >> es;
        uint64_t a = addr;
        if (L) for (int r = 0; r < rpt * selem; r++) if (!Q) c->vr[(Rt + r) & 31].d[1] = 0;
        for (int r = 0; r < rpt; r++)
            for (int e = 0; e < n; e++)
                for (int s = 0; s < selem; s++) {
                    int reg = (Rt + r + s) & 31;
                    if (L) { uint64_t v = 0; memcpy(&v, (void *)a, eb); setlane(&c->vr[reg], es, e, v); }
                    else { uint64_t v = lane(&c->vr[reg], es, e); memcpy((void *)a, &v, eb); }
                    a += eb;
                }
        total = a - addr;
    } else {
        int R = BIT(in, 21), S = BIT(in, 12);
        int scale = BITS(in, 15, 14), selem = ((BIT(in, 13) << 1) | R) + 1, idx = 0, replicate = 0;
        switch (scale) {
        case 3: replicate = 1; scale = size; break;
        case 0: idx = (Q << 3) | (S << 2) | size; break;
        case 1: idx = (Q << 2) | (S << 1) | (size >> 1); break;
        case 2: if (!(size & 1)) idx = (Q << 1) | S; else { idx = Q; scale = 3; } break;
        }
        int eb = 1 << scale; uint64_t a = addr;
        for (int s = 0; s < selem; s++) {
            int reg = (Rt + s) & 31;
            if (replicate) {
                uint64_t v = 0; memcpy(&v, (void *)a, eb);
                vreg_t r; memset(&r, 0, sizeof r);
                for (int i = 0; i < (Q ? 16 : 8) / eb; i++) setlane(&r, scale, i, v);
                c->vr[reg] = r;
            } else if (L) { uint64_t v = 0; memcpy(&v, (void *)a, eb); setlane(&c->vr[reg], scale, idx, v); }
            else { uint64_t v = lane(&c->vr[reg], scale, idx); memcpy((void *)a, &v, eb); }
            a += eb;
        }
        total = a - addr;
    }
    if (post) wXSP(c, Rn, addr + (Rm == 31 ? total : rX(c, Rm)));
    return 1;
}

// ---------------------------------------------------------------- SVE, SVE2, SME, SME2
// The vector length is 128 bits, both for SVE and for streaming SVE (VL = SVL = 128, which the
// architecture allows). So Zn is exactly Vn (c->vr[n]), a predicate register has 16 bits (one per
// vector byte; element e of size 8 << es is active when bit e << es is set), and the ZA array is
// 16 vectors of 16 bytes (c->za). hw.optional.arm.FEAT_SVE/SVE2/SME/SME2 stay 0: what is here is
// the forms the arm64 programs a64run is used with contain (behind those feature checks), not
// the whole instruction sets. tests/sve_forms.c and tests/sme_forms.c check each one.
// The SVE and SME saturating instructions do not set FPSR.QC (the pseudocode discards SatQ's flag).
#define VB 16
static inline int pact(uint16_t p, int es, int e) { return (p >> (e << es)) & 1; }
static inline uint16_t pbit(int es, int e) { return (uint16_t)(1u << (e << es)); }
static inline uint16_t pones(int es) { uint16_t r = 0; for (int e = 0; e < (VB >> es); e++) r |= pbit(es, e); return r; }
// PredTest(mask, result, esize): N = the first active element of result, Z = no active element
// of result, C = NOT(the last active element of result), V = 0
static void pred_test(CPU *c, uint16_t mask, uint16_t res, int es) {
    int first = 0, last = 0, any = 0, seen = 0;
    for (int e = 0; e < (VB >> es); e++)
        if (pact(mask, es, e)) { int b = pact(res, es, e); if (!seen) first = b; seen = 1; last = b; any |= b; }
    c->n = first; c->z = !any; c->c = !last; c->v = 0;
}
// DecodePredCount(pattern, esize)
static int pred_count(int pat, int es) {
    int el = VB >> es;
    switch (pat) {
    case 0: { int n = 1; while (n * 2 <= el) n *= 2; return n; }            // POW2
    case 1 ... 8: return pat <= el ? pat : 0;                                // VL1-VL8
    case 9 ... 13: return (16 << (pat - 9)) <= el ? 16 << (pat - 9) : 0;     // VL16-VL256
    case 29: return el - el % 4;                                             // MUL4
    case 30: return el - el % 3;                                             // MUL3
    case 31: return el;                                                      // ALL
    }
    return 0;
}
static inline uint64_t sat_s(__int128 v, int es) {               // SignedSat, no QC
    __int128 mx = ((__int128)1 << ((8 << es) - 1)) - 1;
    return (uint64_t)(v > mx ? mx : v < -mx - 1 ? -mx - 1 : v) & emask(es);
}
static inline uint64_t sat_u(__int128 v, int es) { __int128 mx = (__int128)emask(es); return (uint64_t)(v > mx ? mx : v < 0 ? 0 : v); }
static inline uint64_t ror_es(uint64_t x, int r, int es) { int w = 8 << es; r %= w; return r ? ((x >> r) | (x << (w - r))) & emask(es) : x; }
// tsz (tszh:tszl) of the shift/rotate-by-immediate forms: element size = highest set bit
static inline int tsz_es(int tsz) { return tsz >= 8 ? 3 : tsz >= 4 ? 2 : tsz >= 2 ? 1 : 0; }

// 00000100: integer arithmetic, logical, shifts, INDEX, ADDVL, element counts
static int sve_int04(CPU *c, uint32_t in) {
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16), es = BITS(in, 23, 22), n = VB >> es;
    uint16_t pg = c->p[BITS(in, 12, 10)];
    vreg_t r, a = c->vr[Rn], b = c->vr[Rm], d = c->vr[Rd];
    if (BIT(in, 21)) {
        if ((in & 0xff20e000) == 0x04200000) {            // ADD, SUB, SQADD, UQADD, SQSUB, UQSUB (vectors, unpredicated)
            int opc = BITS(in, 12, 10);
            if (opc == 2 || opc == 3) return 0;
            for (int e = 0; e < n; e++) {
                uint64_t x = lane(&a, es, e), y = lane(&b, es, e), v;
                __int128 sx = slane(&a, es, e), sy = slane(&b, es, e);
                switch (opc) {
                case 0: v = x + y; break;
                case 1: v = x - y; break;
                case 4: v = sat_s(sx + sy, es); break;
                case 5: v = sat_u((__int128)x + y, es); break;
                case 6: v = sat_s(sx - sy, es); break;
                default: v = sat_u((__int128)x - y, es); break;
                }
                setlane(&r, es, e, v & emask(es));
            }
            c->vr[Rd] = r; return 1;
        }
        if ((in & 0xff20fc00) == 0x04203000) {            // AND, ORR (MOV), EOR, BIC (vectors, unpredicated)
            for (int i = 0; i < 2; i++)
                r.d[i] = es == 0 ? a.d[i] & b.d[i] : es == 1 ? a.d[i] | b.d[i] : es == 2 ? a.d[i] ^ b.d[i] : a.d[i] & ~b.d[i];
            c->vr[Rd] = r; return 1;
        }
        int tsz = (BITS(in, 23, 22) << 2) | BITS(in, 20, 19), imm = (tsz << 3) | BITS(in, 18, 16);
        if ((in & 0xff20fc00) == 0x04203400) {            // XAR Zdn, Zdn, Zm, #const: ROR(Zdn EOR Zm, 2*esize - tsz:imm3)
            if (!tsz) return 0;
            int e2 = tsz_es(tsz), rot = (16 << e2) - imm;
            for (int e = 0; e < (VB >> e2); e++) setlane(&r, e2, e, ror_es(lane(&d, e2, e) ^ lane(&a, e2, e), rot, e2));
            c->vr[Rd] = r; return 1;
        }
        if ((in & 0xff20f000) == 0x04209000) {            // ASR, LSR, LSL (immediate, unpredicated)
            int opc = BITS(in, 11, 10);
            if (!tsz || opc == 2) return 0;
            int e2 = tsz_es(tsz), w = 8 << e2, sh = opc == 3 ? imm - w : 2 * w - imm;   // LSL 0..w-1, ASR/LSR 1..w
            for (int e = 0; e < (VB >> e2); e++) {
                uint64_t x = lane(&a, e2, e), v;
                if (opc == 3) v = x << sh;
                else if (opc == 1) v = sh >= w ? 0 : x >> sh;
                else v = (uint64_t)(slane(&a, e2, e) >> (sh >= w ? w - 1 : sh));
                setlane(&r, e2, e, v & emask(e2));
            }
            c->vr[Rd] = r; return 1;
        }
        if ((in & 0xff20f000) == 0x04204000) {            // INDEX Zd, base, incr: element e = base + e * incr
            int f = BITS(in, 11, 10);
            uint64_t base = f & 1 ? rX(c, Rn) : sext(Rn, 5), incr = f & 2 ? rX(c, Rm) : sext(Rm, 5);
            for (int e = 0; e < n; e++) setlane(&r, es, e, (base + (uint64_t)e * incr) & emask(es));
            c->vr[Rd] = r; return 1;
        }
        if ((in & 0xffa0f000) == 0x04205000) {            // ADDVL, ADDPL, ADDSVL, ADDSPL: Xd|SP = Xn|SP + imm6 * (S)VL/8 (or /64)
            int64_t imm6 = (int64_t)sext(BITS(in, 10, 5), 6);
            wXSP(c, Rd, rXSP(c, Rm) + (uint64_t)(imm6 * (BIT(in, 22) ? VB / 8 : VB)));
            return 1;
        }
        if ((in & 0xfffff000) == 0x04bf5000) {            // RDVL, RDSVL Xd, #imm6: imm6 * (S)VL/8
            wX(c, Rd, (uint64_t)((int64_t)sext(BITS(in, 10, 5), 6) * VB));
            return 1;
        }
        if ((in & 0xff30fc00) == 0x0420e000) {            // CNTB/H/W/D Xd, pattern, MUL #imm
            wX(c, Rd, (uint64_t)pred_count(BITS(in, 9, 5), es) * (BITS(in, 19, 16) + 1));
            return 1;
        }
        if ((in & 0xff30f800) == 0x0430e000) {            // INCB/H/W/D, DECB/H/W/D Xdn, pattern, MUL #imm
            uint64_t k = (uint64_t)pred_count(BITS(in, 9, 5), es) * (BITS(in, 19, 16) + 1);
            wX(c, Rd, BIT(in, 10) ? rX(c, Rd) - k : rX(c, Rd) + k);
            return 1;
        }
        return 0;
    }
    if ((in & 0xff38e000) == 0x04000000) {                // ADD, SUB, SUBR Zdn, Pg/M, Zdn, Zm (predicated)
        int opc = BITS(in, 18, 16);
        if (opc != 0 && opc != 1 && opc != 3) return 0;
        r = d;
        for (int e = 0; e < n; e++) if (pact(pg, es, e)) {
            uint64_t x = lane(&d, es, e), y = lane(&a, es, e);
            setlane(&r, es, e, (opc == 0 ? x + y : opc == 1 ? x - y : y - x) & emask(es));
        }
        c->vr[Rd] = r; return 1;
    }
    if ((in & 0xff3ee000) == 0x04002000) {                // SADDV, UADDV Dd, Pg, Zn: 64-bit sum of the active elements
        int u = BIT(in, 16);
        if (!u && es == 3) return 0;
        uint64_t s = 0;
        for (int e = 0; e < n; e++) if (pact(pg, es, e)) s += u ? lane(&a, es, e) : (uint64_t)slane(&a, es, e);
        wS(c, Rd, 3, s); return 1;
    }
    if ((in & 0xff38e000) == 0x0410a000) {                // SXTB/UXTB/SXTH/UXTH/SXTW/UXTW, ABS, NEG (predicated, merging)
        int opc = BITS(in, 18, 16);
        if (opc < 6 && (opc >> 1) >= es) return 0;        // the source must be narrower than the element
        r = d;
        for (int e = 0; e < n; e++) if (pact(pg, es, e)) {
            uint64_t x = lane(&a, es, e), v;
            if (opc < 6) { int w = 8 << (opc >> 1); v = opc & 1 ? x & ((1ull << w) - 1) : sext(x, w); }
            else if (opc == 6) v = (int64_t)slane(&a, es, e) < 0 ? -x : x;
            else v = -x;
            setlane(&r, es, e, v & emask(es));
        }
        c->vr[Rd] = r; return 1;
    }
    return 0;
}

// 00000101: DUP (scalar), TBL, permutes, REVB/REVH/REVW/RBIT
static int sve_int05(CPU *c, uint32_t in) {
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16), es = BITS(in, 23, 22), n = VB >> es;
    vreg_t r, a = c->vr[Rn], b = c->vr[Rm], d = c->vr[Rd];
    if ((in & 0xff3ffc00) == 0x05203800) {                // DUP Zd, Wn|Xn|SP (MOV)
        uint64_t v = rXSP(c, Rn) & emask(es);
        for (int e = 0; e < n; e++) setlane(&r, es, e, v);
        c->vr[Rd] = r; return 1;
    }
    if ((in & 0xff20fc00) == 0x05203000) {                // TBL Zd, {Zn}, Zm: out-of-range indexes give 0
        for (int e = 0; e < n; e++) { uint64_t i = lane(&b, es, e); setlane(&r, es, e, i < (uint64_t)n ? lane(&a, es, (int)i) : 0); }
        c->vr[Rd] = r; return 1;
    }
    if ((in & 0xff20e000) == 0x05206000) {                // ZIP1, ZIP2, UZP1, UZP2, TRN1, TRN2 (vectors)
        int opc = BITS(in, 12, 10), h = n / 2;
        if (opc > 5) return 0;
        for (int e = 0; e < n; e++) {
            uint64_t v;
            switch (opc) {
            case 0: case 1: v = lane(e & 1 ? &b : &a, es, (opc ? h : 0) + e / 2); break;
            case 2: case 3: { int i = 2 * e + (opc & 1); v = i < n ? lane(&a, es, i) : lane(&b, es, i - n); break; }
            default: v = lane(e & 1 ? &b : &a, es, (e & ~1) + (opc & 1)); break;
            }
            setlane(&r, es, e, v);
        }
        c->vr[Rd] = r; return 1;
    }
    if ((in & 0xff3ce000) == 0x05248000) {                // REVB, REVH, REVW, RBIT Zd, Pg/M, Zn (within each element)
        int opc = BITS(in, 17, 16);
        if (opc < 3 && opc >= es) return 0;
        uint16_t pg = c->p[BITS(in, 12, 10)];
        r = d;
        for (int e = 0; e < n; e++) if (pact(pg, es, e)) {
            uint64_t x = lane(&a, es, e), v = 0; int w = 8 << es;
            if (opc == 3) { for (int i = 0; i < w; i++) v |= ((x >> i) & 1) << (w - 1 - i); }
            else { int u = 8 << opc, k = w / u; for (int i = 0; i < k; i++) v |= ((x >> (i * u)) & emask(opc)) << ((k - 1 - i) * u); }
            setlane(&r, es, e, v);
        }
        c->vr[Rd] = r; return 1;
    }
    return 0;
}

// 00100101: PTRUE(S), WHILELT/LE/LO/LS, predicate logical, DUP (immediate)
static int sve_pred(CPU *c, uint32_t in) {
    int es = BITS(in, 23, 22), Pd = BITS(in, 3, 0), n = VB >> es;
    if ((in & 0xff3efc10) == 0x2518e000) {                // PTRUE, PTRUES Pd.T, pattern
        int k = pred_count(BITS(in, 9, 5), es); uint16_t r = 0;
        for (int e = 0; e < k; e++) r |= pbit(es, e);
        c->p[Pd] = r;
        if (BIT(in, 16)) pred_test(c, pones(es), r, es);
        return 1;
    }
    if ((in & 0xff20e400) == 0x25200400) {                // WHILELT, WHILELE, WHILELO, WHILELS Pd.T, Rn, Rm
        // for e: last = last && (op1 <(=) op2); Pd[e] = last; op1 = op1 + 1 (unbounded integers);
        // then PredTest(all ones, Pd, esize)
        int sf = BIT(in, 12), u = BIT(in, 11), eq = BIT(in, 4);
        uint64_t xn = rX(c, BITS(in, 9, 5)), xm = rX(c, BITS(in, 20, 16));
        __int128 a = sf ? (u ? (__int128)xn : (__int128)(int64_t)xn) : (u ? (__int128)(uint32_t)xn : (__int128)(int32_t)xn);
        __int128 b = sf ? (u ? (__int128)xm : (__int128)(int64_t)xm) : (u ? (__int128)(uint32_t)xm : (__int128)(int32_t)xm);
        uint16_t r = 0; int last = 1;
        for (int e = 0; e < n; e++, a++) { last = last && (eq ? a <= b : a < b); if (last) r |= pbit(es, e); }
        c->p[Pd] = r; pred_test(c, pones(es), r, es);
        return 1;
    }
    if ((in & 0xff30c000) == 0x25004000) {                // AND/BIC/EOR/SEL/ORR/ORN/NOR/NAND(S) Pd.B, Pg/Z, Pn.B, Pm.B
        int key = (BIT(in, 23) << 2) | (BIT(in, 9) << 1) | BIT(in, 4), s = BIT(in, 22);
        uint16_t g = c->p[BITS(in, 13, 10)], x = c->p[BITS(in, 8, 5)], y = c->p[BITS(in, 19, 16)], r;
        switch (key) {
        case 0: r = x & y & g; break;
        case 1: r = x & ~y & g; break;
        case 2: r = (x ^ y) & g; break;
        case 3: if (s) return 0; r = (x & g) | (y & ~g); break;
        case 4: r = (x | y) & g; break;
        case 5: r = (x | ~y) & g; break;
        case 6: r = ~(x | y) & g; break;
        default: r = ~(x & y) & g; break;
        }
        c->p[Pd] = r;
        if (s) pred_test(c, g, r, 0);
        return 1;
    }
    if ((in & 0xfffffff0) == 0x2518e400) {                // PFALSE Pd.B (flags unchanged)
        c->p[Pd] = 0; return 1;
    }
    if ((in & 0xff3fc000) == 0x2538c000) {                // DUP Zd, #imm8{, LSL #8} (MOV)
        int sh = BIT(in, 13);
        if (sh && es == 0) return 0;
        uint64_t v = (sext(BITS(in, 12, 5), 8) << (sh ? 8 : 0)) & emask(es);
        vreg_t r; for (int e = 0; e < n; e++) setlane(&r, es, e, v);
        c->vr[BITS(in, 4, 0)] = r; return 1;
    }
    return 0;
}

// 01000100: SDOT, UDOT (vectors and indexed, 4-way); SCLAMP, UCLAMP Zd, Zn, Zm: Zd = Min(Max(Zd, Zn), Zm)
static int sve2_int44(CPU *c, uint32_t in) {
    int Rd = BITS(in, 4, 0), es = BITS(in, 23, 22), n = VB >> es;
    int vec = (in & 0xffa0f800) == 0x44800000, idx = (in & 0xffa0f800) == 0x44a00000;
    if (vec || idx) {
        // Zda.S += sum of 4 products of Zn.B and Zm.B (size 10), Zda.D of Zn.H and Zm.H (size 11).
        // Indexed: Zm is Z0-Z7 (.S, index i2 = <20:19>) or Z0-Z15 (.D, index i1 = <20>); the
        // index picks one element of each 128-bit segment of Zm.
        int d64 = BIT(in, 22), u = BIT(in, 10), ses = d64 ? 1 : 0, des = d64 ? 3 : 2, m, sel = -1;
        if (vec) m = BITS(in, 20, 16);
        else if (d64) { m = BITS(in, 19, 16); sel = BIT(in, 20); }
        else { m = BITS(in, 18, 16); sel = BITS(in, 20, 19); }
        vreg_t a = c->vr[BITS(in, 9, 5)], b = c->vr[m], d = c->vr[Rd];
        int ne = VB >> des;
        for (int e = 0; e < ne; e++) {
            uint64_t acc = lane(&d, des, e);
            int be = sel < 0 ? e : sel;
            for (int k = 0; k < 4; k++) {
                int64_t x = u ? (int64_t)lane(&a, ses, 4 * e + k) : slane(&a, ses, 4 * e + k);
                int64_t y = u ? (int64_t)lane(&b, ses, 4 * be + k) : slane(&b, ses, 4 * be + k);
                acc += (uint64_t)(x * y);
            }
            setlane(&d, des, e, acc & emask(des));
        }
        c->vr[Rd] = d; return 1;
    }
    if ((in & 0xff20f800) == 0x4400c000) {
        int u = BIT(in, 10);
        vreg_t r, a = c->vr[BITS(in, 9, 5)], b = c->vr[BITS(in, 20, 16)], d = c->vr[Rd];
        for (int e = 0; e < n; e++) {
            if (u) { uint64_t x = lane(&d, es, e), lo = lane(&a, es, e), hi = lane(&b, es, e); x = x < lo ? lo : x; setlane(&r, es, e, x > hi ? hi : x); }
            else { int64_t x = slane(&d, es, e), lo = slane(&a, es, e), hi = slane(&b, es, e); x = x < lo ? lo : x; setlane(&r, es, e, (uint64_t)(x > hi ? hi : x) & emask(es)); }
        }
        c->vr[Rd] = r; return 1;
    }
    return 0;
}

// Contiguous loads (1010010) and stores (1110010). Only active elements are accessed; inactive
// elements of a loaded register are zero. Each element is one access of its memory size.
static inline uint64_t sve_ldm(uint64_t a, int msz) { uint64_t v = 0; memcpy(&v, (void *)a, 1u << msz); return v; }
static inline void sve_stm(uint64_t a, int msz, uint64_t v) { memcpy((void *)a, &v, 1u << msz); }
// LD1* dtype: memory size, element size, signed
static const uint8_t ld1_dtype[16][3] = {
    {0,0,0}, {0,1,0}, {0,2,0}, {0,3,0}, {2,3,1}, {1,1,0}, {1,2,0}, {1,3,0},
    {1,3,1}, {1,2,1}, {2,2,0}, {2,3,0}, {0,3,1}, {0,2,1}, {0,1,1}, {3,3,0} };
static int sve_ldst(CPU *c, uint32_t in) {
    int Zt = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16), st = BIT(in, 30);
    uint16_t pg = c->p[BITS(in, 12, 10)];
    uint64_t base = rXSP(c, Rn);
    if ((in & 0xffc0a000) == (st ? 0xe5800000u : 0x85800000u) && ((in & 0x4000) || !BIT(in, 4))) {   // LDR, STR Pt|Zt, [Xn|SP{, #imm9, MUL VL}]
        int z = BIT(in, 14), len = z ? VB : VB / 8;
        uint64_t a = base + (uint64_t)((int64_t)sext((BITS(in, 21, 16) << 3) | BITS(in, 12, 10), 9) * len);
        void *r = z ? (void *)&c->vr[Zt] : (void *)&c->p[Zt & 15];
        if (st) memcpy((void *)a, r, len); else memcpy(r, (void *)a, len);
        return 1;
    }
    int imm_form = (in & 0xfe10e000) == (st ? 0xe400e000u : 0xa400a000u), ss_form = (in & 0xfe00e000) == (st ? 0xe4004000u : 0xa4004000u);
    if (imm_form || ss_form) {                            // LD1B..LD1D, LD1S*, ST1B..ST1D: [Xn|SP, #imm, MUL VL] or [Xn|SP, Xm, LSL #msz]
        int msz, es, sgn = 0;
        if (st) { msz = BITS(in, 24, 23); es = BITS(in, 22, 21); if (es < msz) return 0; }
        else { const uint8_t *t = ld1_dtype[BITS(in, 24, 21)]; msz = t[0]; es = t[1]; sgn = t[2]; }
        int n = VB >> es;
        if (ss_form && Rm == 31) return 0;
        uint64_t addr = imm_form ? base + (uint64_t)((int64_t)sext(BITS(in, 19, 16), 4) * (n << msz)) : base + (rX(c, Rm) << msz);
        if (st) {
            vreg_t z = c->vr[Zt];
            for (int e = 0; e < n; e++) if (pact(pg, es, e)) sve_stm(addr + ((uint64_t)e << msz), msz, lane(&z, es, e));
        } else {
            vreg_t r; memset(&r, 0, sizeof r);
            for (int e = 0; e < n; e++) if (pact(pg, es, e)) {
                uint64_t v = sve_ldm(addr + ((uint64_t)e << msz), msz);
                if (sgn) v = sext(v, 8 << msz);
                setlane(&r, es, e, v & emask(es));
            }
            c->vr[Zt] = r;
        }
        return 1;
    }
    // LD2/LD3/LD4 (scalar plus immediate, scalar plus scalar): element e of register r at
    // addr + (e * nreg + r) * mbytes; the immediate is a multiple of nreg vectors
    if (!st && BITS(in, 22, 21) && ((in & 0xfe10e000) == 0xa400e000 || (in & 0xfe00e000) == 0xa400c000)) {
        int es = BITS(in, 24, 23), nreg = BITS(in, 22, 21) + 1, n = VB >> es;
        uint64_t addr;
        if (BIT(in, 13)) addr = base + (uint64_t)((int64_t)sext(BITS(in, 19, 16), 4) * nreg * VB);
        else { if (Rm == 31) return 0; addr = base + (rX(c, Rm) << es); }
        vreg_t r[4]; memset(r, 0, sizeof r);
        for (int e = 0; e < n; e++) if (pact(pg, es, e))
            for (int k = 0; k < nreg; k++) setlane(&r[k], es, e, sve_ldm(addr + ((uint64_t)(e * nreg + k) << es), es));
        for (int k = 0; k < nreg; k++) c->vr[(Zt + k) & 31] = r[k];
        return 1;
    }
    return 0;
}

int exec_sve(CPU *c, uint32_t in) {
    switch (in >> 24) {
    case 0x04: return sve_int04(c, in);
    case 0x05: return sve_int05(c, in);
    case 0x25: return sve_pred(c, in);
    case 0x44: return sve2_int44(c, in);
    case 0x85: case 0xa4: case 0xa5: case 0xe4: case 0xe5: return sve_ldst(c, in);
    }
    return 0;
}

// SVCR writes (MSR SVCR, SMSTART, SMSTOP). Entering or leaving streaming mode resets the SVE
// state (ResetSVEState: Z0-Z31, P0-P15 and FFR become zero, FPSR = 0x0800009f); enabling ZA
// zeroes it (ResetSMEState).
void a64_svcr_write(CPU *c, uint32_t v) {
    v &= 3;
    if ((v ^ c->svcr) & 1) {
        memset(c->vr, 0, sizeof c->vr); memset(c->p, 0, sizeof c->p);
        a64_fpsr_set(c, 0x0800009f);
    }
    if ((v & 2) && !(c->svcr & 2)) memset(c->za, 0, sizeof c->za);
    c->svcr = v;
}

// SME/SME2 (class 0, bit 31 set). The ZA array vectors are c->za[0..15]; a tile ZAk of element
// size 8 << es has row i at vector i * (1 << es) + k. Multi-vector "ZA.T[Wv, offs, VGx4]" forms
// address vector (Wv + offs) MOD vstride, then + vstride for each further register, vstride =
// 16 / 4. W8-W11 are the vector select registers.
static int exec_sme_(CPU *c, uint32_t in) {
    int Rv = 8 + BITS(in, 14, 13);
    if ((in & 0xffffff00) == 0xc0080000) {                // ZERO {mask}: the ZAk.D tiles with bit k set
        for (int k = 0; k < 8; k++) if (BIT(in, k)) for (int i = 0; i < VB / 8; i++) memset(&c->za[i * 8 + k], 0, VB);
        return 1;
    }
    if ((in & 0xffdf9c10) == 0xe1000000) {                // LDR, STR ZA[Wv, imm4], [Xn|SP{, #imm4, MUL VL}]
        int imm = BITS(in, 3, 0), vec = (int)(((uint32_t)rX(c, 12 + BITS(in, 14, 13)) + imm) % VB);
        uint64_t a = rXSP(c, BITS(in, 9, 5)) + (uint64_t)imm * VB;
        if (BIT(in, 21)) memcpy((void *)a, &c->za[vec], VB); else memcpy(&c->za[vec], (void *)a, VB);
        return 1;
    }
    uint32_t vbase = (uint32_t)rX(c, Rv);
    if ((in & 0xffe39c68) == 0xc1e11400) {                // SDOT, UDOT ZA.D[Wv, offs, VGx4], {Zn.H-Zn+3.H}, {Zm.H-Zm+3.H}
        // for r = 0..3: ZA[vec] += sum over i of Zn+r.H[4e+i] * Zm+r.H[4e+i] (64-bit lanes); vec += vstride
        int Zn = BITS(in, 9, 7) * 4, Zm = BITS(in, 20, 18) * 4, u = BIT(in, 4), vec = (int)((vbase + BITS(in, 2, 0)) % 4);
        for (int r = 0; r < 4; r++, vec += 4) {
            vreg_t *z = &c->za[vec]; const vreg_t *a = &c->vr[Zn + r], *b = &c->vr[Zm + r];
            for (int e = 0; e < 2; e++) {
                uint64_t s = z->d[e];
                for (int i = 0; i < 4; i++) s += u ? (uint64_t)a->h[4 * e + i] * b->h[4 * e + i] : (uint64_t)((int64_t)a->sh[4 * e + i] * b->sh[4 * e + i]);
                z->d[e] = s;
            }
        }
        return 1;
    }
    if ((in & 0xffff9f03) == 0xc0060c00) {                // MOVA {Zd-Zd+3}, ZA[Wv, offs, VGx4] (MOV)
        int Zd = BITS(in, 4, 2) * 4, vec = (int)((vbase + BITS(in, 7, 5)) % 4);
        for (int r = 0; r < 4; r++, vec += 4) c->vr[Zd + r] = c->za[vec];
        return 1;
    }
    int es = BITS(in, 23, 22);
    if ((in & 0xff30ffe3) == 0xc120ab00) {                // ADD {Zdn-Zdn+3}, {Zdn-Zdn+3}, Zm
        int Zd = BITS(in, 4, 2) * 4; vreg_t m = c->vr[BITS(in, 19, 16)];
        for (int r = 0; r < 4; r++) for (int e = 0; e < (VB >> es); e++)
            setlane(&c->vr[Zd + r], es, e, (lane(&c->vr[Zd + r], es, e) + lane(&m, es, e)) & emask(es));
        return 1;
    }
    if ((in & 0xff3ffc61) == 0xc136e000) {                // ZIP, UZP {Zd-Zd+3}, {Zn-Zn+3}
        // ZIP: the four vectors viewed as one sequence of 4 * n elements, out[4k + j] = Zn+j[k];
        // UZP: Zd+j[k] = in[4k + j]. (For .D at VL 128 n is 2, fewer than the four
        // elements per register the pseudocode's quads loop assumes; this is the same interleave.)
        int Zd = BITS(in, 4, 2) * 4, Zn = BITS(in, 9, 7) * 4, n = VB >> es;
        vreg_t s[4], r[4];
        for (int j = 0; j < 4; j++) s[j] = c->vr[Zn + j];
        for (int k = 0; k < n; k++) for (int j = 0; j < 4; j++) {
            int o = 4 * k + j;
            if (BIT(in, 1)) setlane(&r[j], es, k, lane(&s[o / n], es, o % n));
            else setlane(&r[o / n], es, o % n, lane(&s[j], es, k));
        }
        for (int j = 0; j < 4; j++) c->vr[Zd + j] = r[j];
        return 1;
    }
    if ((in & 0xff20f800) == 0xc120d800 && es && BITS(in, 6, 5) != 3) {   // SQRSHR(N), UQRSHR(N), SQRSHRU(N) Zd, {Zn-Zn+3}, #shift
        // narrow 4 * esize source elements to esize with rounding (+ 1 << (shift-1)) and
        // saturation; SQRSHR/... concatenate (out[r * n + e]), the N forms interleave (out[4e + r])
        int op = BITS(in, 6, 5), il = BIT(in, 10), Zn = BITS(in, 9, 7) * 4;
        int ses = es >= 2 ? 3 : 2, des = ses - 2, sw = 8 << ses;                 // tsize 1x: .D -> .H, 01: .S -> .B
        int sh = 2 * sw - (int)((BITS(in, 23, 22) << 5) | BITS(in, 20, 16));
        int n = VB >> ses; vreg_t r;
        for (int k = 0; k < 4; k++) for (int e = 0; e < n; e++) {
            const vreg_t *z = &c->vr[Zn + k];
            __int128 v = op == 1 ? (__int128)lane(z, ses, e) : (__int128)slane(z, ses, e);
            v = (v + ((__int128)1 << (sh - 1))) >> sh;
            setlane(&r, des, il ? 4 * e + k : k * n + e, op == 0 ? sat_s(v, des) : sat_u(v, des));
        }
        c->vr[BITS(in, 4, 0)] = r; return 1;
    }
    if ((in & 0xff20fc02) == 0xc120cc00) {                // SCLAMP, UCLAMP {Zd-Zd+3}, Zn, Zm: Min(Max(Zd, Zn), Zm)
        int Zd = BITS(in, 4, 2) * 4, u = BIT(in, 0), n = VB >> es;
        vreg_t a = c->vr[BITS(in, 9, 5)], b = c->vr[BITS(in, 20, 16)];
        for (int r = 0; r < 4; r++) for (int e = 0; e < n; e++) {
            vreg_t *d = &c->vr[Zd + r];
            if (u) { uint64_t x = lane(d, es, e), lo = lane(&a, es, e), hi = lane(&b, es, e); x = x < lo ? lo : x; setlane(d, es, e, x > hi ? hi : x); }
            else { int64_t x = slane(d, es, e), lo = slane(&a, es, e), hi = slane(&b, es, e); x = x < lo ? lo : x; setlane(d, es, e, (uint64_t)(x > hi ? hi : x) & emask(es)); }
        }
        return 1;
    }
    return 0;
}
int exec_sme(CPU *c, uint32_t in) { return exec_sme_(c, in); }
