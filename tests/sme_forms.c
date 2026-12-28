// SME and SME2 forms that real arm64 programs contain (ffmpeg's VVC ALF luma filter in
// PassMark's PT_Video, the SME lazy-save routine in HytaleClient), plus SMSTART/SMSTOP, SVCR,
// TPIDR2_EL0, LDR/STR ZA and ZERO. Each instruction runs in streaming mode on random registers
// and a random ZA array; the result (Z, P, X registers, NZCV and all of ZA) is compared with a
// scalar C version of the Arm ARM's pseudocode. a64run's streaming vector length is 128 bits
// (ZA is 16 x 16 bytes); on other lengths the test is skipped.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

typedef union { uint8_t b[16]; uint16_t h[8]; uint32_t s[4]; uint64_t d[2]; int16_t sh[8]; int64_t sd[2]; } V;
typedef struct { V z[32]; uint16_t p[16]; uint64_t x[16]; uint64_t nzcv; uint64_t pad; V za[16]; } St;   // za at 688
static int fails, checks;
#define ARCH ".arch_extension sve2\n.arch_extension sme2\n.arch_extension sme-i16i64\n"
#define ZL(i) "ldr z" #i ", [x16, #" #i ", mul vl]\n"
#define ZS(i) "str z" #i ", [x16, #" #i ", mul vl]\n"
#define PL(i) "ldr p" #i ", [x16, #" #i ", mul vl]\n"
#define PS(i) "str p" #i ", [x16, #" #i ", mul vl]\n"
#define AL(i) "ldr za[w12, " #i "], [x17, #" #i ", mul vl]\n"
#define AS(i) "str za[w12, " #i "], [x17, #" #i ", mul vl]\n"
#define R8(m, a) m(a##0) m(a##1) m(a##2) m(a##3) m(a##4) m(a##5) m(a##6) m(a##7)
#define ALL16(m) m(0) m(1) m(2) m(3) m(4) m(5) m(6) m(7) m(8) m(9) m(10) m(11) m(12) m(13) m(14) m(15)
#define ALL32(m) ALL16(m) m(16) m(17) m(18) m(19) m(20) m(21) m(22) m(23) m(24) m(25) m(26) m(27) m(28) m(29) m(30) m(31)
#define LOADALL "smstart\n mov x16, %0\n" ALL32(ZL) "add x16, %0, #512\n" ALL16(PL) \
    "add x17, %0, #688\n mov w12, #0\n" ALL16(AL) "ldr x16, [%0, #672]\n msr nzcv, x16\n add x16, %0, #544\n" \
    "ldp x0, x1, [x16, #0]\n ldp x2, x3, [x16, #16]\n ldp x4, x5, [x16, #32]\n ldp x6, x7, [x16, #48]\n" \
    "ldp x8, x9, [x16, #64]\n ldp x10, x11, [x16, #80]\n ldp x12, x13, [x16, #96]\n ldp x14, x15, [x16, #112]\n"
#define STOREALL "add x16, %0, #544\n" \
    "stp x0, x1, [x16, #0]\n stp x2, x3, [x16, #16]\n stp x4, x5, [x16, #32]\n stp x6, x7, [x16, #48]\n" \
    "stp x8, x9, [x16, #64]\n stp x10, x11, [x16, #80]\n stp x12, x13, [x16, #96]\n stp x14, x15, [x16, #112]\n" \
    "mrs x16, nzcv\n str x16, [%0, #672]\n mov x16, %0\n" ALL32(ZS) "add x16, %0, #512\n" ALL16(PS) \
    "add x17, %0, #688\n mov w12, #0\n" ALL16(AS) "smstop\n"
#define CLOB "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17", \
    "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
    "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","cc","memory"
#define RUN(s, insn) __asm__ volatile(ARCH LOADALL insn "\n" STOREALL : : "r"(s) : CLOB)

static uint64_t M(int es) { return es == 3 ? ~0ull : (1ull << (8 << es)) - 1; }
static uint64_t g(const V *v, int es, int e) { switch (es) { case 0: return v->b[e]; case 1: return v->h[e]; case 2: return v->s[e]; default: return v->d[e]; } }
static int64_t sg(const V *v, int es, int e) { int w = 8 << es; uint64_t x = g(v, es, e); return w == 64 ? (int64_t)x : (int64_t)(x << (64 - w)) >> (64 - w); }
static void s_(V *v, int es, int e, uint64_t x) { x &= M(es); switch (es) { case 0: v->b[e] = x; break; case 1: v->h[e] = x; break; case 2: v->s[e] = x; break; default: v->d[e] = x; } }
static int64_t smax(int es) { return (int64_t)(M(es) >> 1); }

static uint64_t rs = 0x9e3779b97f4a7c15;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void rvec(V *v) {
    v->d[0] = rnd(); v->d[1] = rnd();
    int es = rnd() & 3;
    for (int e = 0; e < 16 >> es; e++) switch (rnd() % 10) {
        case 0: s_(v, es, e, 0); break; case 1: s_(v, es, e, M(es)); break;
        case 2: s_(v, es, e, (uint64_t)smax(es)); break; case 3: s_(v, es, e, (uint64_t)(-smax(es) - 1)); break;
        case 4: s_(v, es, e, rnd() & 7); break; default: break;
    }
}
static uint8_t *buf;
static void rstate(St *s) {
    memset(s, 0, sizeof *s);
    for (int i = 0; i < 32; i++) rvec(&s->z[i]);
    for (int i = 0; i < 16; i++) rvec(&s->za[i]);
    for (int i = 0; i < 16; i++) s->p[i] = (uint16_t)rnd();
    for (int i = 0; i < 16; i++) { uint64_t v = rnd(); s->x[i] = rnd() % 4 ? v : (uint32_t)-(int32_t)(v % 8); }
    s->x[9] = (uint64_t)(buf + 0x1000);
    s->nzcv = (rnd() & 15) << 28;
}
static void cmp(const char *name, const St *got, const St *exp) {
    checks++;
    if (!memcmp(got, exp, sizeof *got)) return;
    if (++fails > 30) return;
    printf("FAIL %s\n", name);
    for (int i = 0; i < 32; i++) if (memcmp(&got->z[i], &exp->z[i], 16)) printf("  z%d got %016llx%016llx exp %016llx%016llx\n", i, (unsigned long long)got->z[i].d[1], (unsigned long long)got->z[i].d[0], (unsigned long long)exp->z[i].d[1], (unsigned long long)exp->z[i].d[0]);
    for (int i = 0; i < 16; i++) if (memcmp(&got->za[i], &exp->za[i], 16)) printf("  za[%d] got %016llx%016llx exp %016llx%016llx\n", i, (unsigned long long)got->za[i].d[1], (unsigned long long)got->za[i].d[0], (unsigned long long)exp->za[i].d[1], (unsigned long long)exp->za[i].d[0]);
    for (int i = 0; i < 16; i++) if (got->p[i] != exp->p[i]) printf("  p%d got %04x exp %04x\n", i, got->p[i], exp->p[i]);
    for (int i = 0; i < 16; i++) if (got->x[i] != exp->x[i]) printf("  x%d got %llx exp %llx\n", i, (unsigned long long)got->x[i], (unsigned long long)exp->x[i]);
    if (got->nzcv != exp->nzcv) printf("  nzcv got %llx exp %llx\n", (unsigned long long)got->nzcv, (unsigned long long)exp->nzcv);
}

// ---- models. ZA is SVL/8 = 16 vectors; the VGx4 forms use vstride = 16 / 4 = 4 and start at
// vector (Wv + offset) MOD 4.
typedef void model_fn(St *s, int a, int b);
// SDOT/UDOT ZA.D[Wv, off, VGx4], {Zn-Zn+3}.H, {Zm-Zm+3}.H (a = Wv | off << 4 | u << 8, b = Zn | Zm << 8)
static void m_dot(St *s, int a, int b) {
    int wv = a & 15, off = (a >> 4) & 15, u = a >> 8, zn = b & 255, zm = b >> 8;
    int vec = (int)(((uint32_t)s->x[wv] + off) % 4);
    for (int r = 0; r < 4; r++, vec += 4)
        for (int e = 0; e < 2; e++) {
            uint64_t sum = s->za[vec].d[e];
            for (int i = 0; i < 4; i++) {
                int64_t x = u ? (int64_t)s->z[zn + r].h[4 * e + i] : s->z[zn + r].sh[4 * e + i];
                int64_t y = u ? (int64_t)s->z[zm + r].h[4 * e + i] : s->z[zm + r].sh[4 * e + i];
                sum += (uint64_t)(x * y);
            }
            s->za[vec].d[e] = sum;
        }
}
// MOVA {Zd-Zd+3}, ZA[Wv, off, VGx4] (a = Wv | off << 4, b = Zd)
static void m_mova(St *s, int a, int zd) {
    int vec = (int)(((uint32_t)s->x[a & 15] + (a >> 4)) % 4);
    for (int r = 0; r < 4; r++, vec += 4) s->z[zd + r] = s->za[vec];
}
// ADD {Zdn-Zdn+3}.T, {..}, Zm.T (a = Zdn | Zm << 8, b = es)
static void m_add4(St *s, int a, int es) {
    int zd = a & 255; V m = s->z[a >> 8];    // all four results are computed before any is written
    for (int r = 0; r < 4; r++) for (int e = 0; e < 16 >> es; e++) s_(&s->z[zd + r], es, e, g(&s->z[zd + r], es, e) + g(&m, es, e));
}
// ZIP/UZP {Zd-Zd+3}, {Zn-Zn+3} (a = Zd | Zn << 8 | uzp << 16, b = es): ZIP4 interleaves the four
// sources element by element into the four destinations taken as one sequence; UZP4 undoes it.
static void m_zip4(St *s, int a, int es) {
    int zd = a & 255, zn = (a >> 8) & 255, uzp = a >> 16, n = 16 >> es;
    V src[4], r[4]; for (int j = 0; j < 4; j++) src[j] = s->z[zn + j];
    uint64_t seq[64];
    if (!uzp) { for (int k = 0; k < n; k++) for (int j = 0; j < 4; j++) seq[4 * k + j] = g(&src[j], es, k);
                for (int i = 0; i < 4 * n; i++) s_(&r[i / n], es, i % n, seq[i]); }
    else { for (int i = 0; i < 4 * n; i++) seq[i] = g(&src[i / n], es, i % n);
           for (int k = 0; k < n; k++) for (int j = 0; j < 4; j++) s_(&r[j], es, k, seq[4 * k + j]); }
    for (int j = 0; j < 4; j++) s->z[zd + j] = r[j];
}
// SQRSHR/UQRSHR/SQRSHRU(N) Zd.T, {Zn-Zn+3}.4T, #sh (a = op | n << 2 | dst es << 4, b = sh); Zd = z0, Zn = z4
static void m_qrshr(St *s, int a, int sh) {
    int op = a & 3, il = (a >> 2) & 1, des = a >> 4, ses = des + 2, n = 16 >> ses; V r;
    for (int k = 0; k < 4; k++) for (int e = 0; e < n; e++) {
        __int128 v = op == 1 ? (__int128)g(&s->z[4 + k], ses, e) : (__int128)sg(&s->z[4 + k], ses, e);
        v = (v + ((__int128)1 << (sh - 1))) >> sh;
        __int128 lo = op == 0 ? -smax(des) - 1 : 0, hi = op == 0 ? smax(des) : (__int128)M(des);
        v = v < lo ? lo : v > hi ? hi : v;
        s_(&r, des, il ? 4 * e + k : k * n + e, (uint64_t)v);
    }
    s->z[0] = r;
}
// SCLAMP/UCLAMP {Zd-Zd+3}.T, Zn.T, Zm.T (a = u, b = es): Zd = z12, Zn = z9, Zm = z10
static void m_clamp4(St *s, int u, int es) {
    for (int r = 0; r < 4; r++) for (int e = 0; e < 16 >> es; e++) {
        V *d = &s->z[12 + r];
        if (u) { uint64_t x = g(d, es, e), lo = g(&s->z[9], es, e), hi = g(&s->z[10], es, e); x = x < lo ? lo : x; s_(d, es, e, x > hi ? hi : x); }
        else { int64_t x = sg(d, es, e), lo = sg(&s->z[9], es, e), hi = sg(&s->z[10], es, e); x = x < lo ? lo : x; s_(d, es, e, (uint64_t)(x > hi ? hi : x)); }
    }
}
// ZERO {mask}: ZAk.D (k = 0..7) holds vectors k and k + 8
static void m_zero(St *s, int mask, int b) { (void)b; for (int k = 0; k < 8; k++) if (mask >> k & 1) { memset(&s->za[k], 0, 16); memset(&s->za[k + 8], 0, 16); } }
// LDR/STR ZA[Wv, imm], [x9, #imm, MUL VL] (a = Wv, b = imm | st << 4): vector (Wv + imm) MOD 16
static void m_ldst(St *s, int wv, int b) {
    int imm = b & 15, st = b >> 4, vec = (int)(((uint32_t)s->x[wv] + imm) % 16);
    uint8_t *m = (uint8_t *)s->x[9] + 16 * imm;
    if (!st) memcpy(&s->za[vec], m, 16);
    else if (memcmp(m, &s->za[vec], 16)) s->pad = 1;   // the store already ran: check memory (got has pad 0)
}

#define LIST \
    X("sdot za.d[w10, 0, vgx4], {z20.h - z23.h}, {z28.h - z31.h}", m_dot, 10, 20 | 28 << 8) \
    X("sdot za.d[w10, 1, vgx4], {z24.h - z27.h}, {z28.h - z31.h}", m_dot, 10 | 1 << 4, 24 | 28 << 8) \
    X("sdot za.d[w8, 7, vgx4], {z0.h - z3.h}, {z4.h - z7.h}", m_dot, 8 | 7 << 4, 0 | 4 << 8) \
    X("sdot za.d[w11, 3, vgx4], {z28.h - z31.h}, {z0.h - z3.h}", m_dot, 11 | 3 << 4, 28 | 0 << 8) \
    X("sdot za.d[w9, 2, vgx4], {z4.h - z7.h}, {z4.h - z7.h}", m_dot, 9 | 2 << 4, 4 | 4 << 8) \
    X("udot za.d[w8, 5, vgx4], {z8.h - z11.h}, {z12.h - z15.h}", m_dot, 8 | 5 << 4 | 1 << 8, 8 | 12 << 8) \
    X("udot za.d[w11, 0, vgx4], {z16.h - z19.h}, {z16.h - z19.h}", m_dot, 11 | 1 << 8, 16 | 16 << 8) \
    X("mov {z16.d - z19.d}, za.d[w10, 0, vgx4]", m_mova, 10, 16) X("mov {z20.d - z23.d}, za.d[w10, 1, vgx4]", m_mova, 10 | 1 << 4, 20) \
    X("mov {z28.d - z31.d}, za.d[w10, 3, vgx4]", m_mova, 10 | 3 << 4, 28) X("mov {z0.d - z3.d}, za.d[w8, 7, vgx4]", m_mova, 8 | 7 << 4, 0) \
    X("mov {z4.s - z7.s}, za.s[w11, 6, vgx4]", m_mova, 11 | 6 << 4, 4) X("mov {z8.h - z11.h}, za.h[w9, 2, vgx4]", m_mova, 9 | 2 << 4, 8) \
    X("add {z20.h - z23.h}, {z20.h - z23.h}, z8.h", m_add4, 20 | 8 << 8, 1) X("add {z24.h - z27.h}, {z24.h - z27.h}, z8.h", m_add4, 24 | 8 << 8, 1) \
    X("add {z0.b - z3.b}, {z0.b - z3.b}, z15.b", m_add4, 0 | 15 << 8, 0) X("add {z4.s - z7.s}, {z4.s - z7.s}, z5.s", m_add4, 4 | 5 << 8, 2) \
    X("add {z28.d - z31.d}, {z28.d - z31.d}, z0.d", m_add4, 28 | 0 << 8, 3) \
    X("zip {z20.h - z23.h}, {z20.h - z23.h}", m_zip4, 20 | 20 << 8, 1) X("zip {z12.d - z15.d}, {z12.d - z15.d}", m_zip4, 12 | 12 << 8, 3) \
    X("zip {z0.b - z3.b}, {z4.b - z7.b}", m_zip4, 0 | 4 << 8, 0) X("zip {z8.s - z11.s}, {z28.s - z31.s}", m_zip4, 8 | 28 << 8, 2) \
    X("uzp {z0.h - z3.h}, {z4.h - z7.h}", m_zip4, 0 | 4 << 8 | 1 << 16, 1) X("uzp {z16.d - z19.d}, {z16.d - z19.d}", m_zip4, 16 | 16 << 8 | 1 << 16, 3) \
    X("uzp {z20.b - z23.b}, {z24.b - z27.b}", m_zip4, 20 | 24 << 8 | 1 << 16, 0) X("uzp {z8.s - z11.s}, {z12.s - z15.s}", m_zip4, 8 | 12 << 8 | 1 << 16, 2) \
    X("sqrshr z0.h, {z4.d - z7.d}, #7", m_qrshr, 0 | 1 << 4, 7) X("sqrshr z0.h, {z4.d - z7.d}, #10", m_qrshr, 0 | 1 << 4, 10) \
    X("sqrshr z0.h, {z4.d - z7.d}, #1", m_qrshr, 0 | 1 << 4, 1) X("sqrshr z0.h, {z4.d - z7.d}, #64", m_qrshr, 0 | 1 << 4, 64) \
    X("uqrshr z0.h, {z4.d - z7.d}, #7", m_qrshr, 1 | 1 << 4, 7) X("sqrshru z0.h, {z4.d - z7.d}, #33", m_qrshr, 2 | 1 << 4, 33) \
    X("sqrshr z0.b, {z4.s - z7.s}, #1", m_qrshr, 0, 1) X("sqrshr z0.b, {z4.s - z7.s}, #32", m_qrshr, 0, 32) \
    X("uqrshr z0.b, {z4.s - z7.s}, #9", m_qrshr, 1, 9) X("sqrshru z0.b, {z4.s - z7.s}, #3", m_qrshr, 2, 3) \
    X("sqrshrn z0.h, {z4.d - z7.d}, #7", m_qrshr, 0 | 4 | 1 << 4, 7) X("uqrshrn z0.b, {z4.s - z7.s}, #17", m_qrshr, 1 | 4, 17) \
    X("sqrshrun z0.h, {z4.d - z7.d}, #64", m_qrshr, 2 | 4 | 1 << 4, 64) \
    X("sclamp {z12.h - z15.h}, z9.h, z10.h", m_clamp4, 0, 1) X("sclamp {z12.b - z15.b}, z9.b, z10.b", m_clamp4, 0, 0) \
    X("sclamp {z12.s - z15.s}, z9.s, z10.s", m_clamp4, 0, 2) X("sclamp {z12.d - z15.d}, z9.d, z10.d", m_clamp4, 0, 3) \
    X("uclamp {z12.h - z15.h}, z9.h, z10.h", m_clamp4, 1, 1) X("uclamp {z12.b - z15.b}, z9.b, z10.b", m_clamp4, 1, 0) \
    X("uclamp {z12.d - z15.d}, z9.d, z10.d", m_clamp4, 1, 3) \
    X("zero {za}", m_zero, 0xff, 0) X("zero {za0.d}", m_zero, 1, 0) X("zero {za1.d, za7.d}", m_zero, 0x82, 0) X("zero {za2.d, za3.d, za4.d}", m_zero, 0x1c, 0) \
    X("ldr za[w13, 5], [x9, #5, mul vl]", m_ldst, 13, 5) X("ldr za[w15, 0], [x9]", m_ldst, 15, 0) X("ldr za[w14, 15], [x9, #15, mul vl]", m_ldst, 14, 15) \
    X("str za[w13, 3], [x9, #3, mul vl]", m_ldst, 13, 3 | 16) X("str za[w15, 0], [x9]", m_ldst, 15, 0 | 16) X("str za[w12, 9], [x9, #9, mul vl]", m_ldst, 12, 9 | 16)
enum { C0 = __COUNTER__ + 1 };
static void run_test(int k, St *s) {
    switch (k) {
#define X(insn, m, a, b) case __COUNTER__ - C0: RUN(s, insn); break;
    LIST
#undef X
    }
}
typedef struct { const char *name; model_fn *m; int a, b; } Test;
#define X(insn, m, a, b) { insn, m, a, b },
static Test tests[] = { LIST };
#undef X

// SMSTART/SMSTOP and SVCR: entering or leaving streaming mode zeroes Z0-Z31 and P0-P15 and sets
// FPSR to 0x0800009f; enabling ZA zeroes ZA; a write that does not change a bit changes nothing.
static void modes(void) {
    uint64_t r[24]; uint8_t za[16];
    memset(r, 0xee, sizeof r);
    for (int i = 0; i < 16; i++) za[i] = (uint8_t)(i + 1);
    __asm__ volatile(ARCH
        "mrs x0, svcr\n str x0, [%0, #0]\n"
        "movi v3.16b, #0x5a\n ptrue p3.b\n msr fpsr, xzr\n"
        "smstart sm\n mrs x0, svcr\n str x0, [%0, #8]\n"
        "str q3, [%0, #16]\n mrs x0, fpsr\n str x0, [%0, #32]\n add x1, %0, #40\n str p3, [x1]\n"
        "movi v4.16b, #0x33\n smstart sm\n str q4, [%0, #48]\n"
        "smstart za\n mrs x0, svcr\n str x0, [%0, #64]\n"
        "mov w12, #0\n ldr za[w12, 0], [%1]\n smstart za\n add x1, %0, #72\n str za[w12, 0], [x1]\n"
        "smstop za\n smstart za\n add x1, %0, #88\n str za[w12, 0], [x1]\n"
        "movi v5.16b, #0x77\n smstop\n mrs x0, svcr\n str x0, [%0, #104]\n str q5, [%0, #112]\n"
        "movi v6.16b, #0x11\n mov x0, #3\n msr svcr, x0\n mrs x0, svcr\n str x0, [%0, #128]\n str q6, [%0, #136]\n"
        "msr svcr, xzr\n mrs x0, svcr\n str x0, [%0, #168]\n"
        "mov x0, #0x1234\n movk x0, #0xabcd, lsl #48\n msr tpidr2_el0, x0\n mrs x1, tpidr2_el0\n str x1, [%0, #152]\n"
        "msr tpidr2_el0, xzr\n mrs x1, tpidr2_el0\n str x1, [%0, #160]\n"
        : : "r"(r), "r"(za) : "x0", "x1", "x12", "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31", "memory");   // SMSTART/SMSTOP zero every vector register
    int ok = r[0] == 0 && r[1] == 1 && r[2] == 0 && r[3] == 0 && (uint32_t)r[4] == 0x0800009f
          && (uint16_t)r[5] == 0 && r[6] == 0x3333333333333333ull && r[7] == r[6] && r[8] == 3
          && r[9] == 0x0807060504030201ull && r[10] == 0x100f0e0d0c0b0a09ull && r[11] == 0 && r[12] == 0
          && r[13] == 0 && r[14] == 0 && r[15] == 0 && r[16] == 3 && r[17] == 0 && r[18] == 0
          && r[19] == 0xabcd000000001234ull && r[20] == 0 && r[21] == 0;
    checks++;
    if (!ok) { fails++; printf("FAIL SMSTART/SMSTOP/SVCR/TPIDR2_EL0:"); for (int i = 0; i < 22; i++) printf(" %d:%llx", i, (unsigned long long)r[i]); printf("\n"); }
}

int main(void) {
    uint64_t svl; __asm__ volatile(ARCH "rdsvl %0, #1" : "=r"(svl));
    if (svl != 16) { printf("skipped: streaming vector length %llu bytes, the test assumes 16\n", (unsigned long long)svl); return 0; }
    buf = mmap(NULL, 0x4000, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    for (int it = 0; it < 300 && fails <= 30; it++)
        for (size_t k = 0; k < sizeof tests / sizeof *tests; k++) {
            for (int i = 0; i < 0x4000; i += 8) { uint64_t v = rnd(); memcpy(buf + i, &v, 8); }
            St s, e; rstate(&s); e = s;
            run_test((int)k, &s); tests[k].m(&e, tests[k].a, tests[k].b);
            cmp(tests[k].name, &s, &e);
        }
    modes();
    printf("%s (%d checks, %d failures)\n", fails ? "FAILED" : "all passed", checks, fails);
    return fails != 0;
}
