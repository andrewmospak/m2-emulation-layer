// SM3 and SM4 instructions (FEAT_SM3, FEAT_SM4) checked end to end: the SM3 hash computed with
// SM3SS1/SM3TT1A/1B/2A/2B/SM3PARTW1/2 against GB/T 32905-2016's examples ("abc" and "abcd" x 16)
// and a plain C SM3 on many lengths, and SM4 (SM4EKEY key schedule, SM4E rounds) against
// GB/T 32907-2016's example, including its 1,000,000-fold encryption. Each instruction is also
// compared with a scalar C version of the Arm ARM's pseudocode on random inputs.
#include <arm_neon.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#pragma clang attribute push (__attribute__((target("sm4"))), apply_to = function)
static int fails;
static void hex(const uint8_t *p, int n, char *o) { for (int i = 0; i < n; i++) sprintf(o + 2 * i, "%02x", p[i]); }
static void expect(const char *what, const uint8_t *got, int n, const char *want) {
    char h[257]; hex(got, n, h);
    if (strcmp(h, want)) { fails++; printf("FAIL %s\n  got  %s\n  want %s\n", what, h, want); }
}
static void expect_same(const char *what, const void *a, const void *b, int n) {
    if (memcmp(a, b, n)) { char x[257], y[257]; hex(a, n, x); hex(b, n, y); fails++; printf("FAIL %s\n  insn %s\n  ref  %s\n", what, x, y); }
}
static uint32_t rol(uint32_t x, int n) { n &= 31; return n ? (x << n) | (x >> (32 - n)) : x; }
static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }
static void put32(uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }

// ---- SM3, plain C (GB/T 32905)
static uint32_t P0(uint32_t x) { return x ^ rol(x, 9) ^ rol(x, 17); }
static uint32_t P1(uint32_t x) { return x ^ rol(x, 15) ^ rol(x, 23); }
static void sm3_ref_block(uint32_t v[8], const uint8_t *p) {
    uint32_t W[68], A = v[0], B = v[1], C = v[2], D = v[3], E = v[4], F = v[5], G = v[6], H = v[7];
    for (int j = 0; j < 16; j++) W[j] = be32(p + 4 * j);
    for (int j = 16; j < 68; j++) W[j] = P1(W[j-16] ^ W[j-9] ^ rol(W[j-3], 15)) ^ rol(W[j-13], 7) ^ W[j-6];
    for (int j = 0; j < 64; j++) {
        uint32_t T = j < 16 ? 0x79cc4519 : 0x7a879d8a;
        uint32_t SS1 = rol(rol(A, 12) + E + rol(T, j), 7), SS2 = SS1 ^ rol(A, 12);
        uint32_t FF = j < 16 ? A ^ B ^ C : (A & B) | (A & C) | (B & C);
        uint32_t GG = j < 16 ? E ^ F ^ G : (E & F) | (~E & G);
        uint32_t TT1 = FF + D + SS2 + (W[j] ^ W[j+4]), TT2 = GG + H + SS1 + W[j];
        D = C; C = rol(B, 9); B = A; A = TT1; H = G; G = rol(F, 19); F = E; E = P0(TT2);
    }
    v[0] ^= A; v[1] ^= B; v[2] ^= C; v[3] ^= D; v[4] ^= E; v[5] ^= F; v[6] ^= G; v[7] ^= H;
}
// ---- SM3 with the instructions. Lane 3 holds A (E), lane 0 D (H): Vd of SM3TT1x = {D,C,B,A},
// of SM3TT2x = {H,G,F,E}; SM3SS1 takes A, E and ROL(Tj, j) from lane 3.
#define RND(ab, lane) do { \
    uint32x4_t ss1 = vsm3ss1q_u32(abcd, efgh, vsetq_lane_u32(rol(T, j), z, 3)); \
    uint32x4_t wp = veorq_u32(vld1q_u32(W + j - lane), vld1q_u32(W + j - lane + 4)), w = vld1q_u32(W + j - lane); \
    abcd = vsm3tt1##ab##q_u32(abcd, ss1, wp, lane); efgh = vsm3tt2##ab##q_u32(efgh, ss1, w, lane); j++; } while (0)
static void sm3_ce_block(uint32_t v[8], const uint8_t *p) {
    uint32_t W[68];
    for (int j = 0; j < 16; j++) W[j] = be32(p + 4 * j);
    for (int j = 16; j < 68; j += 4) {
        // W[j..j+3]: SM3PARTW1(W[j-16..], W[j-9..], W[j-4..]) then SM3PARTW2(.., W[j-6..], W[j-13..])
        uint32x4_t t = vsm3partw1q_u32(vld1q_u32(W + j - 16), vld1q_u32(W + j - 9), vld1q_u32(W + j - 4));
        t = vsm3partw2q_u32(t, vld1q_u32(W + j - 6), vld1q_u32(W + j - 13));
        vst1q_u32(W + j, t);
    }
    uint32x4_t z = vdupq_n_u32(0);
    uint32_t a0[4] = { v[3], v[2], v[1], v[0] }, e0[4] = { v[7], v[6], v[5], v[4] };
    uint32x4_t abcd = vld1q_u32(a0), efgh = vld1q_u32(e0);
    int j = 0; uint32_t T = 0x79cc4519;
    while (j < 16) { RND(a, 0); RND(a, 1); RND(a, 2); RND(a, 3); }
    T = 0x7a879d8a;
    while (j < 64) { RND(b, 0); RND(b, 1); RND(b, 2); RND(b, 3); }
    vst1q_u32(a0, abcd); vst1q_u32(e0, efgh);
    for (int i = 0; i < 4; i++) { v[i] ^= a0[3 - i]; v[4 + i] ^= e0[3 - i]; }
}
static void sm3(void (*blk)(uint32_t *, const uint8_t *), const uint8_t *m, size_t n, uint8_t out[32]) {
    uint32_t v[8] = { 0x7380166f, 0x4914b2b9, 0x172442d7, 0xda8a0600, 0xa96f30bc, 0x163138aa, 0xe38dee4d, 0xb0fb0e4e };
    size_t i = 0; uint8_t b[128];
    for (; i + 64 <= n; i += 64) blk(v, m + i);
    size_t r = n - i; memset(b, 0, sizeof b); memcpy(b, m + i, r); b[r] = 0x80;
    size_t tot = r + 9 <= 64 ? 64 : 128;
    uint64_t bits = (uint64_t)n * 8; for (int k = 0; k < 8; k++) b[tot - 1 - k] = (uint8_t)(bits >> (8 * k));
    for (size_t k = 0; k < tot; k += 64) blk(v, b + k);
    for (int k = 0; k < 8; k++) put32(out + 4 * k, v[k]);
}

// ---- SM4 (GB/T 32907), plain C
static const uint8_t SB[256] = {
    0xd6,0x90,0xe9,0xfe,0xcc,0xe1,0x3d,0xb7,0x16,0xb6,0x14,0xc2,0x28,0xfb,0x2c,0x05,0x2b,0x67,0x9a,0x76,0x2a,0xbe,0x04,0xc3,0xaa,0x44,0x13,0x26,0x49,0x86,0x06,0x99,
    0x9c,0x42,0x50,0xf4,0x91,0xef,0x98,0x7a,0x33,0x54,0x0b,0x43,0xed,0xcf,0xac,0x62,0xe4,0xb3,0x1c,0xa9,0xc9,0x08,0xe8,0x95,0x80,0xdf,0x94,0xfa,0x75,0x8f,0x3f,0xa6,
    0x47,0x07,0xa7,0xfc,0xf3,0x73,0x17,0xba,0x83,0x59,0x3c,0x19,0xe6,0x85,0x4f,0xa8,0x68,0x6b,0x81,0xb2,0x71,0x64,0xda,0x8b,0xf8,0xeb,0x0f,0x4b,0x70,0x56,0x9d,0x35,
    0x1e,0x24,0x0e,0x5e,0x63,0x58,0xd1,0xa2,0x25,0x22,0x7c,0x3b,0x01,0x21,0x78,0x87,0xd4,0x00,0x46,0x57,0x9f,0xd3,0x27,0x52,0x4c,0x36,0x02,0xe7,0xa0,0xc4,0xc8,0x9e,
    0xea,0xbf,0x8a,0xd2,0x40,0xc7,0x38,0xb5,0xa3,0xf7,0xf2,0xce,0xf9,0x61,0x15,0xa1,0xe0,0xae,0x5d,0xa4,0x9b,0x34,0x1a,0x55,0xad,0x93,0x32,0x30,0xf5,0x8c,0xb1,0xe3,
    0x1d,0xf6,0xe2,0x2e,0x82,0x66,0xca,0x60,0xc0,0x29,0x23,0xab,0x0d,0x53,0x4e,0x6f,0xd5,0xdb,0x37,0x45,0xde,0xfd,0x8e,0x2f,0x03,0xff,0x6a,0x72,0x6d,0x6c,0x5b,0x51,
    0x8d,0x1b,0xaf,0x92,0xbb,0xdd,0xbc,0x7f,0x11,0xd9,0x5c,0x41,0x1f,0x10,0x5a,0xd8,0x0a,0xc1,0x31,0x88,0xa5,0xcd,0x7b,0xbd,0x2d,0x74,0xd0,0x12,0xb8,0xe5,0xb4,0xb0,
    0x89,0x69,0x97,0x4a,0x0c,0x96,0x77,0x7e,0x65,0xb9,0xf1,0x09,0xc5,0x6e,0xc6,0x84,0x18,0xf0,0x7d,0xec,0x3a,0xdc,0x4d,0x20,0x79,0xee,0x5f,0x3e,0xd7,0xcb,0x39,0x48 };
static uint32_t tau(uint32_t a) { uint32_t r = 0; for (int i = 0; i < 4; i++) r |= (uint32_t)SB[(a >> (8 * i)) & 0xff] << (8 * i); return r; }
static uint32_t Lr(uint32_t b) { return b ^ rol(b, 2) ^ rol(b, 10) ^ rol(b, 18) ^ rol(b, 24); }
static uint32_t Lk(uint32_t b) { return b ^ rol(b, 13) ^ rol(b, 23); }
static const uint32_t FK[4] = { 0xa3b1bac6, 0x56aa3350, 0x677d9197, 0xb27022dc };
static uint32_t CK(int i) { uint32_t r = 0; for (int j = 0; j < 4; j++) r = r << 8 | (uint8_t)((4 * i + j) * 7); return r; }
static void sm4_ref_keys(const uint8_t key[16], uint32_t rk[32]) {
    uint32_t K[36]; for (int i = 0; i < 4; i++) K[i] = be32(key + 4 * i) ^ FK[i];
    for (int i = 0; i < 32; i++) K[i + 4] = rk[i] = K[i] ^ Lk(tau(K[i+1] ^ K[i+2] ^ K[i+3] ^ CK(i)));
}
static void sm4_ref_enc(const uint32_t rk[32], const uint8_t in[16], uint8_t out[16]) {
    uint32_t X[36]; for (int i = 0; i < 4; i++) X[i] = be32(in + 4 * i);
    for (int i = 0; i < 32; i++) X[i + 4] = X[i] ^ Lr(tau(X[i+1] ^ X[i+2] ^ X[i+3] ^ rk[i]));
    for (int i = 0; i < 4; i++) put32(out + 4 * i, X[35 - i]);
}
// ---- SM4 with SM4EKEY / SM4E: lanes hold the words in order (lane 0 = K0 / X0)
static void sm4_ce_keys(const uint8_t key[16], uint32x4_t rk[8]) {
    uint32_t k[4], ck[4]; for (int i = 0; i < 4; i++) k[i] = be32(key + 4 * i) ^ FK[i];
    uint32x4_t K = vld1q_u32(k);
    for (int r = 0; r < 8; r++) { for (int i = 0; i < 4; i++) ck[i] = CK(4 * r + i); K = rk[r] = vsm4ekeyq_u32(K, vld1q_u32(ck)); }
}
static void sm4_ce_enc(const uint32x4_t rk[8], const uint8_t in[16], uint8_t out[16]) {
    uint32_t x[4]; for (int i = 0; i < 4; i++) x[i] = be32(in + 4 * i);
    uint32x4_t X = vld1q_u32(x);
    for (int r = 0; r < 8; r++) X = vsm4eq_u32(X, rk[r]);
    vst1q_u32(x, X);
    for (int i = 0; i < 4; i++) put32(out + 4 * i, x[3 - i]);
}

// ---- each instruction against the pseudocode, lane by lane (s[0] = bits 31:0)
static uint64_t rs = 0x9e3779b97f4a7c15;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; uint32_t r = (uint32_t)(rs >> 16); return (rs & 0x300) == 0 ? (rs & 0x400 ? 0xffffffff : 0) : r; }
static void fill(uint32_t *v) { for (int i = 0; i < 4; i++) v[i] = rnd(); }
static void lanes(void) {
    for (int it = 0; it < 2000; it++) {
        uint32_t d[4], n[4], m[4], a[4], e[4], g[4];
        fill(d); fill(n); fill(m); fill(a);
        uint32x4_t D = vld1q_u32(d), N = vld1q_u32(n), M = vld1q_u32(m), A = vld1q_u32(a);
        // SM3SS1
        memset(e, 0, 16); e[3] = rol(rol(n[3], 12) + m[3] + a[3], 7);
        vst1q_u32(g, vsm3ss1q_u32(N, M, A)); expect_same("sm3ss1", g, e, 16);
        // SM3TT1A/B, SM3TT2A/B, all four lane indexes
        for (int i = 0; i < 4; i++) {
            for (int op = 0; op < 4; op++) {
                uint32_t t;
                if (op < 2) {
                    t = op == 0 ? d[3] ^ d[2] ^ d[1] : (d[3] & d[2]) | (d[3] & d[1]) | (d[2] & d[1]);
                    t = t + d[0] + (n[3] ^ rol(d[3], 12)) + m[i];
                    e[1] = rol(d[2], 9);
                } else {
                    t = op == 2 ? d[3] ^ d[2] ^ d[1] : (d[3] & d[2]) | (~d[3] & d[1]);
                    t = P0(t + d[0] + n[3] + m[i]);
                    e[1] = rol(d[2], 19);
                }
                e[0] = d[1]; e[2] = d[3]; e[3] = t;
                uint32x4_t R;
#define TT(OP, I) case (OP) * 4 + (I): R = OP == 0 ? vsm3tt1aq_u32(D, N, M, I) : OP == 1 ? vsm3tt1bq_u32(D, N, M, I) : OP == 2 ? vsm3tt2aq_u32(D, N, M, I) : vsm3tt2bq_u32(D, N, M, I); break;
#define TT4(OP) TT(OP, 0) TT(OP, 1) TT(OP, 2) TT(OP, 3)
                switch (op * 4 + i) { TT4(0) TT4(1) TT4(2) TT4(3) default: R = D; }
                vst1q_u32(g, R);
                static const char *nm[4] = { "sm3tt1a", "sm3tt1b", "sm3tt2a", "sm3tt2b" };
                expect_same(nm[op], g, e, 16);
            }
        }
        // SM3PARTW1
        for (int i = 0; i < 3; i++) e[i] = d[i] ^ n[i] ^ rol(m[i + 1], 15);
        for (int i = 0; i < 4; i++) { if (i == 3) e[3] = d[3] ^ n[3] ^ rol(e[0], 15); e[i] = P1(e[i]); }
        vst1q_u32(g, vsm3partw1q_u32(D, N, M)); expect_same("sm3partw1", g, e, 16);
        // SM3PARTW2
        uint32_t t[4]; for (int i = 0; i < 4; i++) { t[i] = n[i] ^ rol(m[i], 7); e[i] = d[i] ^ t[i]; }
        e[3] ^= P1(rol(t[0], 15));
        vst1q_u32(g, vsm3partw2q_u32(D, N, M)); expect_same("sm3partw2", g, e, 16);
        // SM4E / SM4EKEY
        for (int key = 0; key < 2; key++) {
            uint32_t x[4]; memcpy(x, key ? n : d, 16);
            for (int i = 0; i < 4; i++) {
                uint32_t u = tau(x[3] ^ x[2] ^ x[1] ^ (key ? m : n)[i]);
                u = (key ? Lk(u) : Lr(u)) ^ x[0];
                x[0] = x[1]; x[1] = x[2]; x[2] = x[3]; x[3] = u;
            }
            vst1q_u32(g, key ? vsm4ekeyq_u32(N, M) : vsm4eq_u32(D, N)); expect_same(key ? "sm4ekey" : "sm4e", g, x, 16);
        }
        if (fails > 20) return;
    }
}

int main(void) {
    uint8_t a[32], b[32];
    // SM3, GB/T 32905-2016 appendix A
    sm3(sm3_ce_block, (const uint8_t *)"abc", 3, a);
    expect("SM3(abc)", a, 32, "66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0");
    sm3(sm3_ref_block, (const uint8_t *)"abc", 3, b); expect_same("SM3(abc) C", b, a, 32);
    const char *m64 = "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd";
    sm3(sm3_ce_block, (const uint8_t *)m64, 64, a);
    expect("SM3(abcd x 16)", a, 32, "debe9ff92275b8a138604889c18e5a4d6fdb70e5387e5765293dcba39c0c5732");
    uint8_t data[300]; for (int i = 0; i < 300; i++) data[i] = (uint8_t)(i * 151 + 7);
    for (int n = 0; n <= 300; n += 13) { sm3(sm3_ce_block, data, n, a); sm3(sm3_ref_block, data, n, b); expect_same("SM3 vs C", a, b, 32); }
    // SM4, GB/T 32907-2016 appendix A: key = plaintext = 0123456789abcdeffedcba9876543210
    static const uint8_t k[16] = { 0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10 };
    uint32x4_t rk[8]; uint32_t rkr[32], rkc[32];
    sm4_ce_keys(k, rk); sm4_ref_keys(k, rkr);
    for (int i = 0; i < 8; i++) vst1q_u32(rkc + 4 * i, rk[i]);
    expect_same("SM4 key schedule", rkc, rkr, 128);
    sm4_ce_enc(rk, k, a); expect("SM4 encrypt", a, 16, "681edf34d206965e86b3e94f536e4246");
    sm4_ref_enc(rkr, k, b); expect_same("SM4 encrypt C", b, a, 16);
    memcpy(a, k, 16);
    for (int i = 0; i < 1000000; i++) sm4_ce_enc(rk, a, a);
    expect("SM4 encrypt x 1000000", a, 16, "595298c7c6fd271f0402f804c33d3f66");
    lanes();
    printf("%s (%d failures)\n", fails ? "FAILED" : "all passed", fails);
    return fails != 0;
}
#pragma clang attribute pop
