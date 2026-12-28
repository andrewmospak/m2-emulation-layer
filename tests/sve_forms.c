// SVE and SVE2 forms that real arm64 programs contain (PassMark PerformanceTest's OpenSSL
// ChaCha20 and its CPU test, ffmpeg's VVC filters in PT_Video, .NET's vector-length query in
// HytaleClient), plus the predicate/vector LDR/STR the tests use. Each instruction runs on random
// register contents (with edge values: 0, all ones, the signed limits) and its result (every Z,
// P and X register, NZCV, memory) is compared with a scalar C version of the Arm ARM's
// pseudocode. ChaCha20 (RFC 8439) is also computed with the SVE2 instructions the way
// OpenSSL's chacha-armv8-sve does, and compared with RFC 8439's test vector and a plain C
// ChaCha20. a64run's vector length is 128 bits; on other vector lengths the test is skipped.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

typedef union { uint8_t b[16]; uint16_t h[8]; uint32_t s[4]; uint64_t d[2]; } V;
typedef struct { V z[32]; uint16_t p[16]; uint64_t x[16]; uint64_t nzcv; } St;
static int fails, checks;

#define SVE ".arch_extension sve2\n.arch_extension sve2p1\n.arch_extension sme\n"
// Load every register from *s, run the instruction, store every register back.
#define LOADALL \
    "ldp q0, q1, [%0, #0]\n ldp q2, q3, [%0, #32]\n ldp q4, q5, [%0, #64]\n ldp q6, q7, [%0, #96]\n" \
    "ldp q8, q9, [%0, #128]\n ldp q10, q11, [%0, #160]\n ldp q12, q13, [%0, #192]\n ldp q14, q15, [%0, #224]\n" \
    "ldp q16, q17, [%0, #256]\n ldp q18, q19, [%0, #288]\n ldp q20, q21, [%0, #320]\n ldp q22, q23, [%0, #352]\n" \
    "ldp q24, q25, [%0, #384]\n ldp q26, q27, [%0, #416]\n ldp q28, q29, [%0, #448]\n ldp q30, q31, [%0, #480]\n" \
    "add x16, %0, #512\n" \
    "ldr p0, [x16, #0, mul vl]\n ldr p1, [x16, #1, mul vl]\n ldr p2, [x16, #2, mul vl]\n ldr p3, [x16, #3, mul vl]\n" \
    "ldr p4, [x16, #4, mul vl]\n ldr p5, [x16, #5, mul vl]\n ldr p6, [x16, #6, mul vl]\n ldr p7, [x16, #7, mul vl]\n" \
    "ldr p8, [x16, #8, mul vl]\n ldr p9, [x16, #9, mul vl]\n ldr p10, [x16, #10, mul vl]\n ldr p11, [x16, #11, mul vl]\n" \
    "ldr p12, [x16, #12, mul vl]\n ldr p13, [x16, #13, mul vl]\n ldr p14, [x16, #14, mul vl]\n ldr p15, [x16, #15, mul vl]\n" \
    "ldr x16, [%0, #672]\n msr nzcv, x16\n add x16, %0, #544\n" \
    "ldp x0, x1, [x16, #0]\n ldp x2, x3, [x16, #16]\n ldp x4, x5, [x16, #32]\n ldp x6, x7, [x16, #48]\n" \
    "ldp x8, x9, [x16, #64]\n ldp x10, x11, [x16, #80]\n ldp x12, x13, [x16, #96]\n ldp x14, x15, [x16, #112]\n"
#define STOREALL \
    "stp q0, q1, [%0, #0]\n stp q2, q3, [%0, #32]\n stp q4, q5, [%0, #64]\n stp q6, q7, [%0, #96]\n" \
    "stp q8, q9, [%0, #128]\n stp q10, q11, [%0, #160]\n stp q12, q13, [%0, #192]\n stp q14, q15, [%0, #224]\n" \
    "stp q16, q17, [%0, #256]\n stp q18, q19, [%0, #288]\n stp q20, q21, [%0, #320]\n stp q22, q23, [%0, #352]\n" \
    "stp q24, q25, [%0, #384]\n stp q26, q27, [%0, #416]\n stp q28, q29, [%0, #448]\n stp q30, q31, [%0, #480]\n" \
    "add x16, %0, #544\n stp x0, x1, [x16, #0]\n stp x2, x3, [x16, #16]\n stp x4, x5, [x16, #32]\n stp x6, x7, [x16, #48]\n" \
    "stp x8, x9, [x16, #64]\n stp x10, x11, [x16, #80]\n stp x12, x13, [x16, #96]\n stp x14, x15, [x16, #112]\n" \
    "mrs x16, nzcv\n str x16, [%0, #672]\n add x16, %0, #512\n" \
    "str p0, [x16, #0, mul vl]\n str p1, [x16, #1, mul vl]\n str p2, [x16, #2, mul vl]\n str p3, [x16, #3, mul vl]\n" \
    "str p4, [x16, #4, mul vl]\n str p5, [x16, #5, mul vl]\n str p6, [x16, #6, mul vl]\n str p7, [x16, #7, mul vl]\n" \
    "str p8, [x16, #8, mul vl]\n str p9, [x16, #9, mul vl]\n str p10, [x16, #10, mul vl]\n str p11, [x16, #11, mul vl]\n" \
    "str p12, [x16, #12, mul vl]\n str p13, [x16, #13, mul vl]\n str p14, [x16, #14, mul vl]\n str p15, [x16, #15, mul vl]\n"
#define CLOB "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16", \
    "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
    "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","cc","memory"
#define RUN(s, insn) __asm__ volatile(SVE LOADALL insn "\n" STOREALL : : "r"(s) : CLOB)

// ---- element helpers for the C models
static uint64_t M(int es) { return es == 3 ? ~0ull : (1ull << (8 << es)) - 1; }
static uint64_t g(const V *v, int es, int e) { switch (es) { case 0: return v->b[e]; case 1: return v->h[e]; case 2: return v->s[e]; default: return v->d[e]; } }
static int64_t sg(const V *v, int es, int e) { int w = 8 << es; uint64_t x = g(v, es, e); return w == 64 ? (int64_t)x : (int64_t)(x << (64 - w)) >> (64 - w); }
static void s_(V *v, int es, int e, uint64_t x) { x &= M(es); switch (es) { case 0: v->b[e] = x; break; case 1: v->h[e] = x; break; case 2: v->s[e] = x; break; default: v->d[e] = x; } }
static int act(uint16_t p, int es, int e) { return (p >> (e << es)) & 1; }
static int64_t smax(int es) { return (int64_t)(M(es) >> 1); }
static int64_t smin(int es) { return -smax(es) - 1; }
static uint64_t sext64(uint64_t x, int w) { return w == 64 ? x : (uint64_t)((int64_t)(x << (64 - w)) >> (64 - w)); }
static uint64_t ssat(__int128 v, int es) { return (uint64_t)(v > smax(es) ? smax(es) : v < smin(es) ? smin(es) : v) & M(es); }
static uint64_t usat(__int128 v, int es) { return (uint64_t)(v > (__int128)M(es) ? (__int128)M(es) : v < 0 ? 0 : v); }
static void flags(St *s, int n, int z, int c, int v) { s->nzcv = (uint64_t)n << 31 | (uint64_t)z << 30 | (uint64_t)c << 29 | (uint64_t)v << 28; }
// PredTest
static void ptest(St *s, uint16_t mask, uint16_t r, int es) {
    int first = -1, last = 0, any = 0;
    for (int e = 0; e < 16 >> es; e++) if (act(mask, es, e)) { int b = act(r, es, e); if (first < 0) first = b; last = b; any |= b; }
    flags(s, first > 0, !any, !last, 0);
}
static int count(int pat, int es) {
    int el = 16 >> es;
    if (pat == 0) { int n = 1; while (2 * n <= el) n *= 2; return n; }
    if (pat >= 1 && pat <= 8) return pat <= el ? pat : 0;
    if (pat >= 9 && pat <= 13) { int n = 16 << (pat - 9); return n <= el ? n : 0; }
    if (pat == 29) return el / 4 * 4;
    if (pat == 30) return el / 3 * 3;
    if (pat == 31) return el;
    return 0;
}

// ---- random state with edge values
static uint64_t rs = 0x2545f4914f6cdd1d;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void rvec(V *v) {
    for (int i = 0; i < 2; i++) v->d[i] = rnd();
    int es = rnd() & 3;
    for (int e = 0; e < 16 >> es; e++) switch (rnd() % 10) {
        case 0: s_(v, es, e, 0); break;
        case 1: s_(v, es, e, M(es)); break;
        case 2: s_(v, es, e, (uint64_t)smax(es)); break;
        case 3: s_(v, es, e, (uint64_t)smin(es)); break;
        case 4: s_(v, es, e, rnd() & 7); break;
        default: break;
    }
}
static uint8_t *buf;   // 64 KiB data area; x8-x15 point into it
static void rstate(St *s) {
    for (int i = 0; i < 32; i++) rvec(&s->z[i]);
    for (int i = 0; i < 16; i++) { int k = rnd() % 4; s->p[i] = k == 0 ? 0xffff : k == 1 ? 0 : (uint16_t)rnd(); }
    for (int i = 0; i < 8; i++) { uint64_t v = rnd(); int k = rnd() % 8; s->x[i] = k == 0 ? 0 : k == 1 ? ~0ull : k == 2 ? (uint32_t)v : k == 3 ? 0x7fffffff : k == 4 ? 0x80000000ull : k == 5 ? v % 40 : v; }
    for (int i = 8; i < 16; i++) s->x[i] = (uint64_t)(buf + 0x4000 + 0x800 * (i - 8));
    s->x[9] = rnd() % 64; s->x[10] = (uint64_t)-(int64_t)(rnd() % 64);   // register offsets (scaled by the element size)
    s->nzcv = (rnd() & 15) << 28;
}
static void cmp(const char *name, const St *got, const St *exp, const uint8_t *mgot, const uint8_t *mexp) {
    checks++;
    int bad = memcmp(got, exp, sizeof *got) || (mgot && memcmp(mgot, mexp, 0x10000));
    if (!bad) return;
    if (++fails > 30) return;
    printf("FAIL %s\n", name);
    for (int i = 0; i < 32; i++) if (memcmp(&got->z[i], &exp->z[i], 16)) printf("  z%d got %016llx%016llx exp %016llx%016llx\n", i, (unsigned long long)got->z[i].d[1], (unsigned long long)got->z[i].d[0], (unsigned long long)exp->z[i].d[1], (unsigned long long)exp->z[i].d[0]);
    for (int i = 0; i < 16; i++) if (got->p[i] != exp->p[i]) printf("  p%d got %04x exp %04x\n", i, got->p[i], exp->p[i]);
    for (int i = 0; i < 16; i++) if (got->x[i] != exp->x[i]) printf("  x%d got %llx exp %llx\n", i, (unsigned long long)got->x[i], (unsigned long long)exp->x[i]);
    if (got->nzcv != exp->nzcv) printf("  nzcv got %llx exp %llx\n", (unsigned long long)got->nzcv, (unsigned long long)exp->nzcv);
    if (mgot) for (int i = 0; i < 0x10000; i++) if (mgot[i] != mexp[i]) { printf("  mem +%x got %02x exp %02x\n", i, mgot[i], mexp[i]); break; }
}

// ---- C models. Register numbers follow the instruction texts in the table below.
typedef void model_fn(St *s, int a, int b);
// ADD/SUB/SQADD/UQADD/SQSUB/UQSUB z2, z0, z1 (a = op, b = es)
static void m_arith(St *s, int op, int es) {
    for (int e = 0; e < 16 >> es; e++) {
        uint64_t x = g(&s->z[0], es, e), y = g(&s->z[1], es, e); __int128 sx = sg(&s->z[0], es, e), sy = sg(&s->z[1], es, e), r;
        switch (op) { case 0: r = x + y; break; case 1: r = x - y; break; case 4: r = ssat(sx + sy, es); break; case 5: r = usat((__int128)x + y, es); break; case 6: r = ssat(sx - sy, es); break; default: r = usat((__int128)x - y, es); }
        s_(&s->z[2], es, e, (uint64_t)r);
    }
}
// AND/ORR/EOR/BIC z2.d, z0.d, z1.d; MOV z3.d, z5.d
static void m_logic(St *s, int op, int b) {
    (void)b;
    if (op == 4) { s->z[3] = s->z[5]; return; }
    for (int i = 0; i < 2; i++) { uint64_t x = s->z[0].d[i], y = s->z[1].d[i]; s->z[2].d[i] = op == 0 ? x & y : op == 1 ? x | y : op == 2 ? x ^ y : x & ~y; }
}
// XAR z4.T, z4.T, z6.T, #rot
static void m_xar(St *s, int es, int rot) {
    int w = 8 << es;
    for (int e = 0; e < 16 >> es; e++) { uint64_t x = g(&s->z[4], es, e) ^ g(&s->z[6], es, e); s_(&s->z[4], es, e, rot == w ? x : (x >> rot) | (x << (w - rot))); }
}
// LSL/LSR/ASR z7.T, z3.T, #sh (a = op | es << 2, b = shift)
static void m_shift(St *s, int a, int sh) {
    int op = a & 3, es = a >> 2, w = 8 << es;
    for (int e = 0; e < 16 >> es; e++) {
        uint64_t x = g(&s->z[3], es, e);
        s_(&s->z[7], es, e, op == 0 ? x << sh : op == 1 ? (sh == w ? 0 : x >> sh) : (uint64_t)(sg(&s->z[3], es, e) >> (sh == w ? w - 1 : sh)));
    }
}
// INDEX z5.T, base, incr (a = form | es << 2, b = the immediate increment): base #-3 or x1, incr #b or x2
static void m_index(St *s, int a, int b) {
    int f = a & 3, es = a >> 2;
    uint64_t base = f & 1 ? s->x[1] : (uint64_t)-3, incr = f & 2 ? s->x[2] : (uint64_t)(int64_t)b;
    for (int e = 0; e < 16 >> es; e++) s_(&s->z[5], es, e, base + (uint64_t)e * incr);
}
// ADDVL x3, x4, #a / ADDPL / ADDSVL / ADDSPL / RDVL / RDSVL (b selects)
static void m_vl(St *s, int a, int b) {
    switch (b) {
    case 0: s->x[3] = s->x[4] + (uint64_t)(a * 16); break;
    case 1: s->x[3] = s->x[4] + (uint64_t)(a * 2); break;
    case 2: s->x[3] = (uint64_t)(a * 16); break;
    }
}
// CNTx x6, pattern, MUL #m / INCx / DECx x7 (a = es | kind << 2, b = pattern | mul << 5)
static void m_cnt(St *s, int a, int b) {
    int es = a & 3, kind = a >> 2, pat = b & 31, mul = b >> 5;
    uint64_t k = (uint64_t)count(pat, es) * (uint64_t)mul;
    if (kind == 0) s->x[6] = k; else if (kind == 1) s->x[7] += k; else s->x[7] -= k;
}
// ADD/SUB/SUBR z1.T, p3/m, z1.T, z2.T (a = op, b = es)
static void m_parith(St *s, int op, int es) {
    for (int e = 0; e < 16 >> es; e++) if (act(s->p[3], es, e)) {
        uint64_t x = g(&s->z[1], es, e), y = g(&s->z[2], es, e);
        s_(&s->z[1], es, e, op == 0 ? x + y : op == 1 ? x - y : y - x);
    }
}
// SADDV/UADDV d9, p2, z4.T
static void m_addv(St *s, int u, int es) {
    uint64_t sum = 0;
    for (int e = 0; e < 16 >> es; e++) if (act(s->p[2], es, e)) sum += u ? g(&s->z[4], es, e) : (uint64_t)sg(&s->z[4], es, e);
    s->z[9].d[0] = sum; s->z[9].d[1] = 0;
}
// SXTB..UXTW/ABS/NEG z3.T, p5/m, z8.T (a = op, b = es)
static void m_unary(St *s, int op, int es) {
    for (int e = 0; e < 16 >> es; e++) if (act(s->p[5], es, e)) {
        uint64_t x = g(&s->z[8], es, e); int64_t sx = sg(&s->z[8], es, e), r;
        switch (op) {
        case 0: r = (int8_t)x; break; case 1: r = (uint8_t)x; break; case 2: r = (int16_t)x; break;
        case 3: r = (uint16_t)x; break; case 4: r = (int32_t)x; break; case 5: r = (uint32_t)x; break;
        case 6: r = sx < 0 ? (int64_t)(0 - (uint64_t)sx) : sx; break; default: r = (int64_t)(0 - x); break;
        }
        s_(&s->z[3], es, e, (uint64_t)r);
    }
}
// DUP z10.T, x5 / DUP z10.T, #imm
static void m_dup(St *s, int es, int imm) { for (int e = 0; e < 16 >> es; e++) s_(&s->z[10], es, e, imm == 99999 ? s->x[5] : (uint64_t)(int64_t)imm); }
// TBL z11.T, {z12.T}, z13.T
static void m_tbl(St *s, int a, int es) {
    (void)a; int n = 16 >> es;
    for (int e = 0; e < n; e++) { uint64_t i = g(&s->z[13], es, e); s_(&s->z[11], es, e, i < (uint64_t)n ? g(&s->z[12], es, (int)i) : 0); }
}
// ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 z14.T, z15.T, z16.T
static void m_perm(St *s, int op, int es) {
    int n = 16 >> es; V r, a = s->z[15], b = s->z[16];
    for (int e = 0; e < n; e++) {
        uint64_t v;
        if (op < 2) v = g(e % 2 ? &b : &a, es, e / 2 + (op ? n / 2 : 0));
        else if (op < 4) { int i = 2 * e + (op - 2); v = i < n ? g(&a, es, i) : g(&b, es, i - n); }
        else v = g(e % 2 ? &b : &a, es, e - e % 2 + (op - 4));
        s_(&r, es, e, v);
    }
    s->z[14] = r;
}
// REVB/REVH/REVW/RBIT z17.T, p6/m, z18.T
static void m_rev(St *s, int op, int es) {
    int w = 8 << es;
    for (int e = 0; e < 16 >> es; e++) if (act(s->p[6], es, e)) {
        uint64_t x = g(&s->z[18], es, e), r = 0;
        if (op == 3) for (int i = 0; i < w; i++) r |= ((x >> i) & 1) << (w - 1 - i);
        else { int u = 8 << op; for (int i = 0; i < w / u; i++) r |= ((x >> (i * u)) & M(op)) << (w - u - i * u); }
        s_(&s->z[17], es, e, r);
    }
}
// PTRUE(S) p7.T, pattern (a = es | s << 2, b = pattern)
static void m_ptrue(St *s, int a, int pat) {
    int es = a & 3, k = count(pat, es); uint16_t r = 0, all = 0;
    for (int e = 0; e < 16 >> es; e++) { all |= 1 << (e << es); if (e < k) r |= 1 << (e << es); }
    s->p[7] = r;
    if (a >> 2) ptest(s, all, r, es);
}
// WHILELT/LE/LO/LS p8.T, {w,x}3, {w,x}4 (a = op (0 LT, 1 LE, 2 LO, 3 LS) | sf << 2, b = es)
static void m_while(St *s, int a, int es) {
    int op = a & 3, sf = a >> 2; uint64_t xn = s->x[3], xm = s->x[4];
    __int128 x = op < 2 ? (sf ? (__int128)(int64_t)xn : (__int128)(int32_t)xn) : (sf ? (__int128)xn : (__int128)(uint32_t)xn);
    __int128 y = op < 2 ? (sf ? (__int128)(int64_t)xm : (__int128)(int32_t)xm) : (sf ? (__int128)xm : (__int128)(uint32_t)xm);
    uint16_t r = 0, all = 0; int last = 1;
    for (int e = 0; e < 16 >> es; e++, x++) { all |= 1 << (e << es); last = last && (op & 1 ? x <= y : x < y); if (last) r |= 1 << (e << es); }
    s->p[8] = r; ptest(s, all, r, es);
}
// AND/BIC/EOR/SEL/ORR/ORN/NOR/NAND(S) p9.b, p10/z, p11.b, p12.b (a = op, b = s)
static void m_plog(St *s, int op, int setf) {
    uint16_t g_ = s->p[10], x = s->p[11], y = s->p[12], r;
    switch (op) {
    case 0: r = x & y & g_; break; case 1: r = x & ~y & g_; break; case 2: r = (x ^ y) & g_; break; case 3: r = (x & g_) | (y & ~g_); break;
    case 4: r = (x | y) & g_; break; case 5: r = (x | ~y) & g_; break; case 6: r = ~(x | y) & g_; break; default: r = ~(x & y) & g_; break;
    }
    s->p[9] = r;
    if (setf) ptest(s, g_, r, 0);
}
// SCLAMP/UCLAMP z19.T, z20.T, z21.T
static void m_clamp(St *s, int u, int es) {
    for (int e = 0; e < 16 >> es; e++) {
        if (u) { uint64_t x = g(&s->z[19], es, e), lo = g(&s->z[20], es, e), hi = g(&s->z[21], es, e); x = x < lo ? lo : x; s_(&s->z[19], es, e, x > hi ? hi : x); }
        else { int64_t x = sg(&s->z[19], es, e), lo = sg(&s->z[20], es, e), hi = sg(&s->z[21], es, e); x = x < lo ? lo : x; s_(&s->z[19], es, e, (uint64_t)(x > hi ? hi : x)); }
    }
}

// SDOT/UDOT z22, z23, Zm{[idx]}: a = U | D<<1 | Zm<<2, b = index or -1 (vectors)
static void m_dot(St *s, int a, int b) {
    int u = a & 1, d = (a >> 1) & 1, m = a >> 2, ses = d ? 1 : 0, des = d ? 3 : 2;
    V z = s->z[22], x = s->z[23], y = s->z[m];
    for (int e = 0; e < 16 >> des; e++) {
        uint64_t acc = g(&z, des, e);
        int be = b < 0 ? e : b;
        for (int k = 0; k < 4; k++) {
            int64_t p = u ? (int64_t)g(&x, ses, 4 * e + k) : sg(&x, ses, 4 * e + k);
            int64_t q = u ? (int64_t)g(&y, ses, 4 * be + k) : sg(&y, ses, 4 * be + k);
            acc += (uint64_t)(p * q);
        }
        s_(&z, des, e, acc);
    }
    s->z[22] = z;
}
// PFALSE p13.b (flags unchanged)
static void m_pfalse(St *s, int a, int b) { (void)a; (void)b; s->p[13] = 0; }

// ---- the table: instruction text, model, a, b
typedef struct { const char *name; model_fn *m; int a, b; } Test;
#define ES4(fmt, m, a) X(fmt(b), m, a, 0) X(fmt(h), m, a, 1) X(fmt(s), m, a, 2) X(fmt(d), m, a, 3)
#define ADD_(t) "add z2." #t ", z0." #t ", z1." #t
#define SUB_(t) "sub z2." #t ", z0." #t ", z1." #t
#define SQADD_(t) "sqadd z2." #t ", z0." #t ", z1." #t
#define UQADD_(t) "uqadd z2." #t ", z0." #t ", z1." #t
#define SQSUB_(t) "sqsub z2." #t ", z0." #t ", z1." #t
#define UQSUB_(t) "uqsub z2." #t ", z0." #t ", z1." #t
#define PADD_(t) "add z1." #t ", p3/m, z1." #t ", z2." #t
#define PSUB_(t) "sub z1." #t ", p3/m, z1." #t ", z2." #t
#define PSUBR_(t) "subr z1." #t ", p3/m, z1." #t ", z2." #t
#define UADDV_(t) "uaddv d9, p2, z4." #t
#define NEG_(t) "neg z3." #t ", p5/m, z8." #t
#define ABS_(t) "abs z3." #t ", p5/m, z8." #t
#define TBL_(t) "tbl z11." #t ", {z12." #t "}, z13." #t
#define ZIP1_(t) "zip1 z14." #t ", z15." #t ", z16." #t
#define ZIP2_(t) "zip2 z14." #t ", z15." #t ", z16." #t
#define UZP1_(t) "uzp1 z14." #t ", z15." #t ", z16." #t
#define UZP2_(t) "uzp2 z14." #t ", z15." #t ", z16." #t
#define TRN1_(t) "trn1 z14." #t ", z15." #t ", z16." #t
#define TRN2_(t) "trn2 z14." #t ", z15." #t ", z16." #t
#define RBIT_(t) "rbit z17." #t ", p6/m, z18." #t
#define SCLAMP_(t) "sclamp z19." #t ", z20." #t ", z21." #t
#define UCLAMP_(t) "uclamp z19." #t ", z20." #t ", z21." #t
#define WLO_(t) "whilelo p8." #t ", x3, x4"
#define WLT_(t) "whilelt p8." #t ", w3, w4"
#define TESTLIST \
    ES4(ADD_, m_arith, 0) ES4(SUB_, m_arith, 1) ES4(SQADD_, m_arith, 4) ES4(UQADD_, m_arith, 5) ES4(SQSUB_, m_arith, 6) ES4(UQSUB_, m_arith, 7) \
    X("and z2.d, z0.d, z1.d", m_logic, 0, 0) X("orr z2.d, z0.d, z1.d", m_logic, 1, 0) X("eor z2.d, z0.d, z1.d", m_logic, 2, 0) \
    X("bic z2.d, z0.d, z1.d", m_logic, 3, 0) X("mov z3.d, z5.d", m_logic, 4, 0) \
    X("xar z4.b, z4.b, z6.b, #1", m_xar, 0, 1) X("xar z4.b, z4.b, z6.b, #8", m_xar, 0, 8) X("xar z4.h, z4.h, z6.h, #3", m_xar, 1, 3) \
    X("xar z4.h, z4.h, z6.h, #16", m_xar, 1, 16) X("xar z4.s, z4.s, z6.s, #7", m_xar, 2, 7) X("xar z4.s, z4.s, z6.s, #25", m_xar, 2, 25) \
    X("xar z4.s, z4.s, z6.s, #32", m_xar, 2, 32) X("xar z4.d, z4.d, z6.d, #1", m_xar, 3, 1) X("xar z4.d, z4.d, z6.d, #63", m_xar, 3, 63) \
    X("xar z4.d, z4.d, z6.d, #64", m_xar, 3, 64) \
    X("lsl z7.b, z3.b, #0", m_shift, 0, 0) X("lsl z7.b, z3.b, #7", m_shift, 0, 7) X("lsr z7.b, z3.b, #8", m_shift, 1, 8) X("asr z7.b, z3.b, #8", m_shift, 2, 8) \
    X("asr z7.b, z3.b, #3", m_shift, 2, 3) X("lsl z7.h, z3.h, #9", m_shift, 4, 9) X("lsr z7.h, z3.h, #1", m_shift, 5, 1) X("asr z7.h, z3.h, #16", m_shift, 6, 16) \
    X("lsl z7.s, z3.s, #7", m_shift, 8, 7) X("lsl z7.s, z3.s, #31", m_shift, 8, 31) X("lsr z7.s, z3.s, #25", m_shift, 9, 25) X("lsr z7.s, z3.s, #32", m_shift, 9, 32) \
    X("asr z7.s, z3.s, #31", m_shift, 10, 31) X("lsl z7.d, z3.d, #63", m_shift, 12, 63) X("lsr z7.d, z3.d, #64", m_shift, 13, 64) X("asr z7.d, z3.d, #64", m_shift, 14, 64) \
    X("asr z7.d, z3.d, #13", m_shift, 14, 13) \
    X("index z5.b, #-3, #7", m_index, 0, 7) X("index z5.h, w1, #7", m_index, 1 | 4, 7) X("index z5.s, #-3, w2", m_index, 2 | 8, 0) \
    X("index z5.s, w1, w2", m_index, 3 | 8, 0) X("index z5.d, x1, x2", m_index, 3 | 12, 0) X("index z5.s, w1, #1", m_index, 1 | 8, 1) X("index z5.h, w1, #-16", m_index, 1 | 4, -16) \
    X("index z5.d, x1, #7", m_index, 1 | 12, 7) X("index z5.b, w1, w2", m_index, 3, 0) \
    X("addvl x3, x4, #8", m_vl, 8, 0) X("addvl x3, x4, #-32", m_vl, -32, 0) X("addpl x3, x4, #31", m_vl, 31, 1) \
    X("addsvl x3, x4, #1", m_vl, 1, 0) X("addspl x3, x4, #-7", m_vl, -7, 1) X("rdvl x3, #-5", m_vl, -5, 2) X("rdsvl x3, #31", m_vl, 31, 2) \
    X("cntb x6", m_cnt, 0, 31 | 32) X("cnth x6", m_cnt, 1, 31 | 32) X("cntw x6", m_cnt, 2, 31 | 32) X("cntd x6", m_cnt, 3, 31 | 32) \
    X("cntb x6, pow2", m_cnt, 0, 0 | 32) X("cntb x6, vl7, mul #16", m_cnt, 0, 7 | 16 << 5) X("cnth x6, vl16", m_cnt, 1, 9 | 32) \
    X("cntw x6, mul3", m_cnt, 2, 30 | 32) X("cntb x6, mul3", m_cnt, 0, 30 | 32) X("cntb x6, vl16", m_cnt, 0, 9 | 32) X("cntb x6, #14", m_cnt, 0, 14 | 32) \
    X("cntd x6, vl2, mul #3", m_cnt, 3, 2 | 3 << 5) X("cnth x6, mul4", m_cnt, 1, 29 | 32) \
    X("incw x7", m_cnt, 2 | 4, 31 | 32) X("incb x7, all, mul #4", m_cnt, 0 | 4, 31 | 4 << 5) X("incd x7, vl1", m_cnt, 3 | 4, 1 | 32) \
    X("decd x7, all, mul #3", m_cnt, 3 | 8, 31 | 3 << 5) X("dech x7", m_cnt, 1 | 8, 31 | 32) X("decb x7, vl8", m_cnt, 0 | 8, 8 | 32) \
    ES4(PADD_, m_parith, 0) ES4(PSUB_, m_parith, 1) ES4(PSUBR_, m_parith, 3) \
    X("saddv d9, p2, z4.b", m_addv, 0, 0) X("saddv d9, p2, z4.h", m_addv, 0, 1) X("saddv d9, p2, z4.s", m_addv, 0, 2) ES4(UADDV_, m_addv, 1) \
    X("sxtb z3.h, p5/m, z8.h", m_unary, 0, 1) X("sxtb z3.d, p5/m, z8.d", m_unary, 0, 3) X("uxtb z3.s, p5/m, z8.s", m_unary, 1, 2) \
    X("sxth z3.s, p5/m, z8.s", m_unary, 2, 2) X("uxth z3.d, p5/m, z8.d", m_unary, 3, 3) X("sxtw z3.d, p5/m, z8.d", m_unary, 4, 3) \
    X("uxtw z3.d, p5/m, z8.d", m_unary, 5, 3) ES4(ABS_, m_unary, 6) ES4(NEG_, m_unary, 7) \
    X("mov z10.b, w5", m_dup, 0, 99999) X("mov z10.h, w5", m_dup, 1, 99999) X("mov z10.s, w5", m_dup, 2, 99999) X("mov z10.d, x5", m_dup, 3, 99999) \
    X("mov z10.b, #-128", m_dup, 0, -128) X("mov z10.h, #127", m_dup, 1, 127) X("mov z10.s, #0", m_dup, 2, 0) X("mov z10.s, #-256", m_dup, 2, -256) \
    X("mov z10.d, #32512", m_dup, 3, 32512) X("mov z10.h, #-32768", m_dup, 1, -32768) X("dup z10.b, #5", m_dup, 0, 5) \
    ES4(TBL_, m_tbl, 0) \
    ES4(ZIP1_, m_perm, 0) ES4(ZIP2_, m_perm, 1) ES4(UZP1_, m_perm, 2) ES4(UZP2_, m_perm, 3) ES4(TRN1_, m_perm, 4) ES4(TRN2_, m_perm, 5) \
    X("revb z17.h, p6/m, z18.h", m_rev, 0, 1) X("revb z17.s, p6/m, z18.s", m_rev, 0, 2) X("revb z17.d, p6/m, z18.d", m_rev, 0, 3) \
    X("revh z17.s, p6/m, z18.s", m_rev, 1, 2) X("revh z17.d, p6/m, z18.d", m_rev, 1, 3) X("revw z17.d, p6/m, z18.d", m_rev, 2, 3) \
    ES4(RBIT_, m_rev, 3) \
    X("ptrue p7.b", m_ptrue, 0, 31) X("ptrue p7.h", m_ptrue, 1, 31) X("ptrue p7.s", m_ptrue, 2, 31) X("ptrue p7.d", m_ptrue, 3, 31) \
    X("ptrues p7.s", m_ptrue, 2 | 4, 31) X("ptrues p7.b, vl3", m_ptrue, 0 | 4, 3) X("ptrues p7.h, vl16", m_ptrue, 1 | 4, 9) \
    X("ptrue p7.b, pow2", m_ptrue, 0, 0) X("ptrues p7.d, vl2", m_ptrue, 3 | 4, 2) X("ptrue p7.s, mul3", m_ptrue, 2, 30) \
    X("ptrues p7.b, mul3", m_ptrue, 0 | 4, 30) X("ptrue p7.h, vl7", m_ptrue, 1, 7) X("ptrues p7.b, #14", m_ptrue, 0 | 4, 14) \
    ES4(WLO_, m_while, 2 | 4) ES4(WLT_, m_while, 0) \
    X("whilelo p8.s, w3, w4", m_while, 2, 2) X("whilels p8.h, x3, x4", m_while, 3 | 4, 1) X("whilele p8.d, x3, x4", m_while, 1 | 4, 3) \
    X("whilelt p8.b, x3, x4", m_while, 0 | 4, 0) X("whilele p8.b, w3, w4", m_while, 1, 0) X("whilels p8.s, w3, w4", m_while, 3, 2) \
    X("and p9.b, p10/z, p11.b, p12.b", m_plog, 0, 0) X("bic p9.b, p10/z, p11.b, p12.b", m_plog, 1, 0) X("eor p9.b, p10/z, p11.b, p12.b", m_plog, 2, 0) \
    X("sel p9.b, p10, p11.b, p12.b", m_plog, 3, 0) X("orr p9.b, p10/z, p11.b, p12.b", m_plog, 4, 0) X("orn p9.b, p10/z, p11.b, p12.b", m_plog, 5, 0) \
    X("nor p9.b, p10/z, p11.b, p12.b", m_plog, 6, 0) X("nand p9.b, p10/z, p11.b, p12.b", m_plog, 7, 0) \
    X("ands p9.b, p10/z, p11.b, p12.b", m_plog, 0, 1) X("bics p9.b, p10/z, p11.b, p12.b", m_plog, 1, 1) X("eors p9.b, p10/z, p11.b, p12.b", m_plog, 2, 1) \
    X("orrs p9.b, p10/z, p11.b, p12.b", m_plog, 4, 1) X("orns p9.b, p10/z, p11.b, p12.b", m_plog, 5, 1) X("nors p9.b, p10/z, p11.b, p12.b", m_plog, 6, 1) \
    X("nands p9.b, p10/z, p11.b, p12.b", m_plog, 7, 1) \
    ES4(SCLAMP_, m_clamp, 0) ES4(UCLAMP_, m_clamp, 1) \
    X("sdot z22.s, z23.b, z24.b", m_dot, 0 | 24 << 2, -1) X("udot z22.s, z23.b, z24.b", m_dot, 1 | 24 << 2, -1) \
    X("sdot z22.d, z23.h, z24.h", m_dot, 2 | 24 << 2, -1) X("udot z22.d, z23.h, z24.h", m_dot, 3 | 24 << 2, -1) \
    X("sdot z22.s, z23.b, z22.b", m_dot, 0 | 22 << 2, -1) \
    X("sdot z22.s, z23.b, z4.b[0]", m_dot, 0 | 4 << 2, 0) X("udot z22.s, z23.b, z7.b[3]", m_dot, 1 | 7 << 2, 3) \
    X("sdot z22.s, z23.b, z5.b[2]", m_dot, 0 | 5 << 2, 2) X("udot z22.s, z23.b, z0.b[1]", m_dot, 1 | 0 << 2, 1) \
    X("sdot z22.d, z23.h, z15.h[1]", m_dot, 2 | 15 << 2, 1) X("udot z22.d, z23.h, z9.h[0]", m_dot, 3 | 9 << 2, 0) \
    X("pfalse p13.b", m_pfalse, 0, 0)
enum { C0 = __COUNTER__ + 1 };
static void run_test(int k, St *s) {
    switch (k) {
#define X(insn, m, a, b) case __COUNTER__ - C0: RUN(s, insn); break;
    TESTLIST
#undef X
    }
}
#define X(insn, m, a, b) { insn, m, a, b },
static Test tests[] = { TESTLIST };
#undef X
// MOV p.b, p.b is ORR Pd, Pn/Z, Pn, Pn
static void m_movp(St *s, int a, int b) { (void)a; (void)b; s->p[9] = s->p[11]; }
static void f_movp(St *s) { RUN(s, "mov p9.b, p11.b"); }

// ---- loads and stores: x8 = base, x9 = small index, x10 = negative index
typedef struct { const char *name; int kind, msz, es, sgn, nreg, imm, idx; } LsTest;
// kind 0: LD1 [x8, #imm, mul vl]; 1: LD1 [x8, x9/x10, lsl #msz]; 2: ST1 imm; 3: ST1 reg; 4: LDn imm; 5: LDn reg
#define LSLIST \
    LX("ld1b {z20.b}, p4/z, [x8]", 0, 0, 0, 0, 1, 0, 0) LX("ld1b {z20.h}, p4/z, [x8, #-8, mul vl]", 0, 0, 1, 0, 1, -8, 0) \
    LX("ld1b {z20.s}, p4/z, [x8, #7, mul vl]", 0, 0, 2, 0, 1, 7, 0) LX("ld1b {z20.d}, p4/z, [x8, #1, mul vl]", 0, 0, 3, 0, 1, 1, 0) \
    LX("ld1sb {z20.h}, p4/z, [x8]", 0, 0, 1, 1, 1, 0, 0) LX("ld1sb {z20.s}, p4/z, [x8, #-1, mul vl]", 0, 0, 2, 1, 1, -1, 0) \
    LX("ld1sb {z20.d}, p4/z, [x8, #3, mul vl]", 0, 0, 3, 1, 1, 3, 0) LX("ld1h {z20.h}, p4/z, [x8]", 0, 1, 1, 0, 1, 0, 0) \
    LX("ld1h {z20.s}, p4/z, [x8, #2, mul vl]", 0, 1, 2, 0, 1, 2, 0) LX("ld1h {z20.d}, p4/z, [x8, #-2, mul vl]", 0, 1, 3, 0, 1, -2, 0) \
    LX("ld1sh {z20.s}, p4/z, [x8, #1, mul vl]", 0, 1, 2, 1, 1, 1, 0) LX("ld1sh {z20.d}, p4/z, [x8]", 0, 1, 3, 1, 1, 0, 0) \
    LX("ld1h {z20.h}, p4/z, [x8, #1, mul vl]", 0, 1, 1, 0, 1, 1, 0) LX("ld1w {z20.s}, p4/z, [x8]", 0, 2, 2, 0, 1, 0, 0) \
    LX("ld1w {z20.s}, p4/z, [x8, #-7, mul vl]", 0, 2, 2, 0, 1, -7, 0) LX("ld1w {z20.d}, p4/z, [x8, #5, mul vl]", 0, 2, 3, 0, 1, 5, 0) \
    LX("ld1sw {z20.d}, p4/z, [x8, #-3, mul vl]", 0, 2, 3, 1, 1, -3, 0) LX("ld1d {z20.d}, p4/z, [x8, #4, mul vl]", 0, 3, 3, 0, 1, 4, 0) \
    LX("ld1b {z20.b}, p4/z, [x8, x9]", 1, 0, 0, 0, 1, 0, 9) LX("ld1b {z20.h}, p4/z, [x8, x10]", 1, 0, 1, 0, 1, 0, 10) \
    LX("ld1sb {z20.s}, p4/z, [x8, x9]", 1, 0, 2, 1, 1, 0, 9) LX("ld1h {z20.h}, p4/z, [x8, x9, lsl #1]", 1, 1, 1, 0, 1, 0, 9) \
    LX("ld1h {z20.h}, p4/z, [x8, x10, lsl #1]", 1, 1, 1, 0, 1, 0, 10) LX("ld1sh {z20.d}, p4/z, [x8, x9, lsl #1]", 1, 1, 3, 1, 1, 0, 9) \
    LX("ld1w {z20.s}, p4/z, [x8, x9, lsl #2]", 1, 2, 2, 0, 1, 0, 9) LX("ld1sw {z20.d}, p4/z, [x8, x10, lsl #2]", 1, 2, 3, 1, 1, 0, 10) \
    LX("ld1d {z20.d}, p4/z, [x8, x9, lsl #3]", 1, 3, 3, 0, 1, 0, 9) \
    LX("st1b {z21.b}, p4, [x8]", 2, 0, 0, 0, 1, 0, 0) LX("st1b {z21.h}, p4, [x8, #-8, mul vl]", 2, 0, 1, 0, 1, -8, 0) \
    LX("st1b {z21.s}, p4, [x8, #7, mul vl]", 2, 0, 2, 0, 1, 7, 0) LX("st1b {z21.d}, p4, [x8, #-1, mul vl]", 2, 0, 3, 0, 1, -1, 0) \
    LX("st1h {z21.h}, p4, [x8]", 2, 1, 1, 0, 1, 0, 0) LX("st1h {z21.s}, p4, [x8, #3, mul vl]", 2, 1, 2, 0, 1, 3, 0) \
    LX("st1h {z21.d}, p4, [x8, #1, mul vl]", 2, 1, 3, 0, 1, 1, 0) LX("st1w {z21.s}, p4, [x8, #1, mul vl]", 2, 2, 2, 0, 1, 1, 0) \
    LX("st1w {z21.s}, p4, [x8]", 2, 2, 2, 0, 1, 0, 0) LX("st1w {z21.d}, p4, [x8, #-4, mul vl]", 2, 2, 3, 0, 1, -4, 0) \
    LX("st1d {z21.d}, p4, [x8, #6, mul vl]", 2, 3, 3, 0, 1, 6, 0) \
    LX("st1b {z21.b}, p4, [x8, x9]", 3, 0, 0, 0, 1, 0, 9) LX("st1b {z21.h}, p4, [x8, x10]", 3, 0, 1, 0, 1, 0, 10) \
    LX("st1h {z21.h}, p4, [x8, x9, lsl #1]", 3, 1, 1, 0, 1, 0, 9) LX("st1h {z21.h}, p4, [x8, x10, lsl #1]", 3, 1, 1, 0, 1, 0, 10) \
    LX("st1w {z21.s}, p4, [x8, x9, lsl #2]", 3, 2, 2, 0, 1, 0, 9) LX("st1h {z21.d}, p4, [x8, x9, lsl #1]", 3, 1, 3, 0, 1, 0, 9) \
    LX("st1d {z21.d}, p4, [x8, x10, lsl #3]", 3, 3, 3, 0, 1, 0, 10) \
    LX("ld2b {z22.b, z23.b}, p4/z, [x8, #2, mul vl]", 4, 0, 0, 0, 2, 2, 0) LX("ld3h {z22.h - z24.h}, p4/z, [x8]", 4, 1, 1, 0, 3, 0, 0) \
    LX("ld3h {z22.h - z24.h}, p4/z, [x8, #-6, mul vl]", 4, 1, 1, 0, 3, -6, 0) LX("ld3w {z30.s, z31.s, z0.s}, p4/z, [x8, #3, mul vl]", 4, 2, 2, 0, 3, 3, 0) \
    LX("ld4d {z22.d - z25.d}, p4/z, [x8, #-4, mul vl]", 4, 3, 3, 0, 4, -4, 0) LX("ld4b {z22.b - z25.b}, p4/z, [x8]", 4, 0, 0, 0, 4, 0, 0) \
    LX("ld3h {z22.h - z24.h}, p4/z, [x8, x9, lsl #1]", 5, 1, 1, 0, 3, 0, 9) LX("ld2w {z22.s, z23.s}, p4/z, [x8, x10, lsl #2]", 5, 2, 2, 0, 2, 0, 10)
enum { L0 = __COUNTER__ + 1 };
static void run_ls(int k, St *s) {
    switch (k) {
#define LX(insn, ...) case __COUNTER__ - L0: RUN(s, insn); break;
    LSLIST
#undef LX
    }
}
#define LX(insn, ...) { insn, __VA_ARGS__ },
static LsTest lstests[] = { LSLIST };
#undef LX
static void ls_model(St *s, uint8_t *mem, const LsTest *t) {
    uint64_t base = s->x[8], addr; int n = 16 >> t->es, mb = 1 << t->msz;
    if (t->kind == 0 || t->kind == 2) addr = base + (uint64_t)(t->imm * n * mb);
    else if (t->kind == 4) addr = base + (uint64_t)(t->imm * 16);   // #imm, MUL VL: imm is a multiple of nreg
    else addr = base + (s->x[t->idx] << t->msz);
    uint8_t *m = mem + (addr - (uint64_t)buf);
    int zt = t->kind >= 4 ? 22 : t->kind >= 2 ? 21 : 20;
    if (t->kind == 4 && t->nreg == 3 && t->es == 2) zt = 30;
    for (int r = 0; r < t->nreg; r++) {
        V v; memset(&v, 0, sizeof v);
        for (int e = 0; e < n; e++) {
            if (!act(s->p[4], t->es, e)) continue;
            uint8_t *q = m + (t->nreg > 1 ? (e * t->nreg + r) * mb : e * mb);
            uint64_t x = 0;
            if (t->kind == 2 || t->kind == 3) { x = g(&s->z[21], t->es, e); memcpy(q, &x, mb); continue; }
            memcpy(&x, q, mb);
            if (t->sgn) x = sext64(x, 8 * mb);
            s_(&v, t->es, e, x);
        }
        if (t->kind != 2 && t->kind != 3) s->z[(zt + r) & 31] = v;
    }
}
// Loads and stores do not touch inactive elements: the last vector before a PROT_NONE page,
// with only the elements before the page active.
static void ls_guard(void) {
    long pg = getpagesize();
    uint8_t *m = mmap(NULL, 2 * pg, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    mprotect(m + pg, pg, PROT_NONE);
    St s; memset(&s, 0, sizeof s);
    for (int i = 0; i < 16; i++) m[pg - 16 + i] = (uint8_t)(0x40 + i);
    s.x[8] = (uint64_t)(m + pg - 8);       // elements 8..15 of a byte vector would be on the guard page
    s.p[4] = 0x00ff; s.z[21].d[0] = 0x0807060504030201ull; s.z[21].d[1] = ~0ull;
    __asm__ volatile(SVE LOADALL "ld1b {z20.b}, p4/z, [x8]\n st1b {z21.b}, p4, [x8]\n ld1w {z22.s}, p5/z, [x8, #-1, mul vl]\n" STOREALL : : "r"(&s) : CLOB);
    V e; memset(&e, 0, sizeof e); for (int i = 0; i < 8; i++) e.b[i] = (uint8_t)(0x48 + i);
    checks++;
    if (memcmp(&s.z[20], &e, 16) || memcmp(m + pg - 8, "\1\2\3\4\5\6\7\10", 8) || s.z[22].d[0] || s.z[22].d[1]) { fails++; printf("FAIL predicated access next to a guard page\n"); }
    munmap(m, 2 * pg);
}

// ---- ChaCha20 with SVE2 (four blocks at once, one per 32-bit lane), as OpenSSL's chacha-armv8-sve
static uint32_t rol32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
static void chacha_ref(const uint32_t in[16], uint8_t out[64]) {
    uint32_t x[16]; memcpy(x, in, 64);
#define QR(a, b, c, d) x[a] += x[b]; x[d] = rol32(x[d] ^ x[a], 16); x[c] += x[d]; x[b] = rol32(x[b] ^ x[c], 12); \
                       x[a] += x[b]; x[d] = rol32(x[d] ^ x[a], 8); x[c] += x[d]; x[b] = rol32(x[b] ^ x[c], 7);
    for (int i = 0; i < 10; i++) { QR(0, 4, 8, 12) QR(1, 5, 9, 13) QR(2, 6, 10, 14) QR(3, 7, 11, 15) QR(0, 5, 10, 15) QR(1, 6, 11, 12) QR(2, 7, 8, 13) QR(3, 4, 9, 14) }
    for (int i = 0; i < 16; i++) { uint32_t v = x[i] + in[i]; memcpy(out + 4 * i, &v, 4); }
}
#undef QR
// out: four consecutive 64-byte blocks for counters in[12] .. in[12] + 3
static void chacha_sve4(const uint32_t in[16], uint8_t out[256]) {
    uint32_t st[16]; memcpy(st, in, 64);
    __asm__ volatile(SVE
        "ptrues p0.s\n"
        "ldp w9, w10, [%0, #0]\n mov z0.s, w9\n mov z1.s, w10\n ldp w9, w10, [%0, #8]\n mov z2.s, w9\n mov z3.s, w10\n"
        "ldp w9, w10, [%0, #16]\n mov z4.s, w9\n mov z5.s, w10\n ldp w9, w10, [%0, #24]\n mov z6.s, w9\n mov z7.s, w10\n"
        "ldp w9, w10, [%0, #32]\n mov z8.s, w9\n mov z9.s, w10\n ldp w9, w10, [%0, #40]\n mov z10.s, w9\n mov z11.s, w10\n"
        "ldp w9, w10, [%0, #48]\n index z12.s, w9, #1\n mov z13.s, w10\n ldp w9, w10, [%0, #56]\n mov z14.s, w9\n mov z15.s, w10\n"
        "mov z16.d, z0.d\n mov z17.d, z1.d\n mov z18.d, z2.d\n mov z19.d, z3.d\n mov z20.d, z4.d\n mov z21.d, z5.d\n mov z22.d, z6.d\n mov z23.d, z7.d\n"
        "mov z24.d, z8.d\n mov z25.d, z9.d\n mov z26.d, z10.d\n mov z27.d, z11.d\n mov z28.d, z12.d\n mov z29.d, z13.d\n mov z30.d, z14.d\n mov z31.d, z15.d\n"
        "mov w11, #10\n"
        "1:\n"
#define QRS(a, b, c, d) \
        "add z" #a ".s, z" #a ".s, z" #b ".s\n xar z" #d ".s, z" #d ".s, z" #a ".s, #16\n" \
        "add z" #c ".s, z" #c ".s, z" #d ".s\n xar z" #b ".s, z" #b ".s, z" #c ".s, #20\n" \
        "add z" #a ".s, z" #a ".s, z" #b ".s\n xar z" #d ".s, z" #d ".s, z" #a ".s, #24\n" \
        "add z" #c ".s, z" #c ".s, z" #d ".s\n xar z" #b ".s, z" #b ".s, z" #c ".s, #25\n"
        QRS(0, 4, 8, 12) QRS(1, 5, 9, 13) QRS(2, 6, 10, 14) QRS(3, 7, 11, 15)
        QRS(0, 5, 10, 15) QRS(1, 6, 11, 12) QRS(2, 7, 8, 13) QRS(3, 4, 9, 14)
        "subs w11, w11, #1\n b.ne 1b\n"
        "add z0.s, z0.s, z16.s\n add z1.s, z1.s, z17.s\n add z2.s, z2.s, z18.s\n add z3.s, z3.s, z19.s\n"
        "add z4.s, z4.s, z20.s\n add z5.s, z5.s, z21.s\n add z6.s, z6.s, z22.s\n add z7.s, z7.s, z23.s\n"
        "add z8.s, z8.s, z24.s\n add z9.s, z9.s, z25.s\n add z10.s, z10.s, z26.s\n add z11.s, z11.s, z27.s\n"
        "add z12.s, z12.s, z28.s\n add z13.s, z13.s, z29.s\n add z14.s, z14.s, z30.s\n add z15.s, z15.s, z31.s\n"
        // transpose 4x4 groups of words (zip1/zip2 .s then .d), as OpenSSL's SVE code does:
        // block b, words 4q..4q+3 = lane b of z(4q)..z(4q+3)
#define TR(a, b, c, d) \
        "zip1 z16.s, z" #a ".s, z" #b ".s\n zip2 z17.s, z" #a ".s, z" #b ".s\n zip1 z18.s, z" #c ".s, z" #d ".s\n zip2 z19.s, z" #c ".s, z" #d ".s\n" \
        "zip1 z" #a ".d, z16.d, z18.d\n zip2 z" #b ".d, z16.d, z18.d\n zip1 z" #c ".d, z17.d, z19.d\n zip2 z" #d ".d, z17.d, z19.d\n"
        TR(0, 1, 2, 3) TR(4, 5, 6, 7) TR(8, 9, 10, 11) TR(12, 13, 14, 15)
        // block b = {z(b), z(4+b), z(8+b), z(12+b)} after the transposes
        "st1w {z0.s}, p0, [%1, #0, mul vl]\n st1w {z4.s}, p0, [%1, #1, mul vl]\n st1w {z8.s}, p0, [%1, #2, mul vl]\n st1w {z12.s}, p0, [%1, #3, mul vl]\n"
        "st1w {z1.s}, p0, [%1, #4, mul vl]\n st1w {z5.s}, p0, [%1, #5, mul vl]\n st1w {z9.s}, p0, [%1, #6, mul vl]\n st1w {z13.s}, p0, [%1, #7, mul vl]\n"
        "addvl x12, %1, #8\n"
        "st1w {z2.s}, p0, [x12, #0, mul vl]\n st1w {z6.s}, p0, [x12, #1, mul vl]\n st1w {z10.s}, p0, [x12, #2, mul vl]\n st1w {z14.s}, p0, [x12, #3, mul vl]\n"
        "st1w {z3.s}, p0, [x12, #4, mul vl]\n st1w {z7.s}, p0, [x12, #5, mul vl]\n st1w {z11.s}, p0, [x12, #6, mul vl]\n st1w {z15.s}, p0, [x12, #7, mul vl]\n"
        : : "r"(st), "r"(out) : "x9", "x10", "x11", "x12", "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","cc","memory");
}
static void chacha(void) {
    // RFC 8439 2.3.2: key 00..1f, nonce 000000090000004a00000000, block counter 1
    uint32_t in[16] = { 0x61707865, 0x3320646e, 0x79622d32, 0x6b206574 };
    uint8_t key[32]; for (int i = 0; i < 32; i++) key[i] = (uint8_t)i;
    memcpy(in + 4, key, 32); in[12] = 1; in[13] = 0x09000000; in[14] = 0x4a000000; in[15] = 0;
    uint8_t a[256], b[64];
    chacha_sve4(in, a);
    static const uint8_t want[64] = {
        0x10,0xf1,0xe7,0xe4,0xd1,0x3b,0x59,0x15,0x50,0x0f,0xdd,0x1f,0xa3,0x20,0x71,0xc4,0xc7,0xd1,0xf4,0xc7,0x33,0xc0,0x68,0x03,0x04,0x22,0xaa,0x9a,0xc3,0xd4,0x6c,0x4e,
        0xd2,0x82,0x64,0x46,0x07,0x9f,0xaa,0x09,0x14,0xc2,0xd7,0x05,0xd9,0x8b,0x02,0xa2,0xb5,0x12,0x9c,0xd1,0xde,0x16,0x4e,0xb9,0xcb,0xd0,0x83,0xe8,0xa2,0x50,0x3c,0x4e };
    checks++;
    if (memcmp(a, want, 64)) { fails++; printf("FAIL ChaCha20 (SVE2) block against RFC 8439 2.3.2\n"); }
    chacha_ref(in, b); checks++;
    if (memcmp(b, want, 64)) { fails++; printf("FAIL ChaCha20 (C) block against RFC 8439 2.3.2\n"); }
    for (int t = 0; t < 50; t++) {
        for (int i = 4; i < 16; i++) in[i] = (uint32_t)rnd();
        if (t == 1) in[12] = 0xfffffffe;            // the counter wraps inside the four blocks
        chacha_sve4(in, a);
        for (int k = 0; k < 4; k++) {
            uint32_t j[16]; memcpy(j, in, 64); j[12] += k; chacha_ref(j, b); checks++;
            if (memcmp(a + 64 * k, b, 64)) { fails++; printf("FAIL ChaCha20 (SVE2) block %d vs C\n", k); break; }
        }
    }
}

// int8 dot product in the shape of PassMark PT_CPU's mm_sve kernel; n is a multiple of 4
static int64_t dot_sve(const int8_t *a, const int8_t *b, uint64_t n, int streaming) {
    int64_t r = 0;
    __asm__ volatile(SVE
        "cbz %w4, 0f\n smstart sm\n0:\n"
        "mov x9, #0\n mov x10, #0\n lsr x11, %3, #2\n"
        "whilelo p0.s, x9, x11\n b.none 2f\n"
        "1:\n ld1w {z0.s}, p0/z, [%1, x9, lsl #2]\n ld1w {z2.s}, p0/z, [%2, x9, lsl #2]\n"
        "mov z1.s, #0\n sdot z1.s, z0.b, z2.b\n saddv d0, p0, z1.s\n fmov x12, d0\n add x10, x10, x12\n"
        "incw x9\n whilelo p0.s, x9, x11\n b.first 1b\n"
        "2:\n cbz %w4, 3f\n smstop sm\n3:\n mov %0, x10\n"
        : "=&r"(r) : "r"(a), "r"(b), "r"(n), "r"(streaming)
        : "x9", "x10", "x11", "x12", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory");
    return r;
}
static void dot_kernel(void) {
    static int8_t a[1028], b[1028];
    for (int t = 0; t < 40; t++) {
        uint64_t n = (rnd() % 257) * 4;
        for (uint64_t i = 0; i < n; i++) { a[i] = (int8_t)rnd(); b[i] = (int8_t)rnd(); }
        if (t == 0) { n = 1024; memset(a, 0x80, n); memset(b, 0x80, n); }   // 1024 * 16384
        int64_t want = 0; for (uint64_t i = 0; i < n; i++) want += a[i] * b[i];
        for (int sm = 0; sm < 2; sm++) {
            int64_t got = dot_sve(a, b, n, sm); checks++;
            if (got != want) { fails++; printf("FAIL mm_sve-style sdot loop (n=%llu, streaming=%d): %lld, want %lld\n", (unsigned long long)n, sm, (long long)got, (long long)want); }
        }
    }
}

int main(void) {
    uint64_t vl; __asm__(".arch_extension sve\n cntb %0" : "=r"(vl));
    if (vl != 16) { printf("skipped: vector length %llu bytes, the test assumes 16\n", (unsigned long long)vl); return 0; }
    buf = mmap(NULL, 0x10000, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    static uint8_t mexp[0x10000];
    for (int it = 0; it < 300; it++) {
        for (size_t k = 0; k < sizeof tests / sizeof *tests; k++) {
            St s, e; rstate(&s); e = s;
            run_test((int)k, &s); tests[k].m(&e, tests[k].a, tests[k].b);
            cmp(tests[k].name, &s, &e, NULL, NULL);
        }
        { St s, e; rstate(&s); e = s; f_movp(&s); m_movp(&e, 0, 0); cmp("mov p9.b, p11.b", &s, &e, NULL, NULL); }
        for (size_t k = 0; k < sizeof lstests / sizeof *lstests; k++) {
            St s, e; rstate(&s); e = s;
            for (int i = 0; i < 0x10000; i += 8) { uint64_t v = rnd(); memcpy(buf + i, &v, 8); }
            memcpy(mexp, buf, 0x10000);
            ls_model(&e, mexp, &lstests[k]);
            run_ls((int)k, &s);
            cmp(lstests[k].name, &s, &e, buf, mexp);
        }
        if (fails > 30) break;
    }
    ls_guard();
    chacha();
    dot_kernel();
    printf("%s (%d checks, %d failures)\n", fails ? "FAILED" : "all passed", checks, fails);
    return fails != 0;
}
