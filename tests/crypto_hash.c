// The ARMv8 crypto instructions checked end to end: SHA-512, SHA-256 and SHA-1 hashes computed
// with the SHA instructions (in the round order Linux's sha*-ce code uses) against plain C
// versions and the FIPS 180 test vectors, and AES-128 (AESE/AESMC) against FIPS-197's example.
#include <arm_neon.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#pragma clang attribute push (__attribute__((target("aes,sha2,sha3"))), apply_to = function)
static int fails;
static void hex(const uint8_t *p, int n, char *o) { for (int i = 0; i < n; i++) sprintf(o + 2 * i, "%02x", p[i]); }
static void expect(const char *what, const uint8_t *got, int n, const char *want) {
    char h[257]; hex(got, n, h);
    if (strcmp(h, want)) { fails++; printf("FAIL %s\n  got  %s\n  want %s\n", what, h, want); }
}
static void expect_same(const char *what, const uint8_t *a, const uint8_t *b, int n) {
    if (memcmp(a, b, n)) { char x[257], y[257]; hex(a, n, x); hex(b, n, y); fails++; printf("FAIL %s\n  insn %s\n  ref  %s\n", what, x, y); }
}

// ---- SHA-512
static const uint64_t K512[80] = {
0x428a2f98d728ae22,0x7137449123ef65cd,0xb5c0fbcfec4d3b2f,0xe9b5dba58189dbbc,0x3956c25bf348b538,0x59f111f1b605d019,0x923f82a4af194f9b,0xab1c5ed5da6d8118,
0xd807aa98a3030242,0x12835b0145706fbe,0x243185be4ee4b28c,0x550c7dc3d5ffb4e2,0x72be5d74f27b896f,0x80deb1fe3b1696b1,0x9bdc06a725c71235,0xc19bf174cf692694,
0xe49b69c19ef14ad2,0xefbe4786384f25e3,0x0fc19dc68b8cd5b5,0x240ca1cc77ac9c65,0x2de92c6f592b0275,0x4a7484aa6ea6e483,0x5cb0a9dcbd41fbd4,0x76f988da831153b5,
0x983e5152ee66dfab,0xa831c66d2db43210,0xb00327c898fb213f,0xbf597fc7beef0ee4,0xc6e00bf33da88fc2,0xd5a79147930aa725,0x06ca6351e003826f,0x142929670a0e6e70,
0x27b70a8546d22ffc,0x2e1b21385c26c926,0x4d2c6dfc5ac42aed,0x53380d139d95b3df,0x650a73548baf63de,0x766a0abb3c77b2a8,0x81c2c92e47edaee6,0x92722c851482353b,
0xa2bfe8a14cf10364,0xa81a664bbc423001,0xc24b8b70d0f89791,0xc76c51a30654be30,0xd192e819d6ef5218,0xd69906245565a910,0xf40e35855771202a,0x106aa07032bbd1b8,
0x19a4c116b8d2d0c8,0x1e376c085141ab53,0x2748774cdf8eeb99,0x34b0bcb5e19b48a8,0x391c0cb3c5c95a63,0x4ed8aa4ae3418acb,0x5b9cca4f7763e373,0x682e6ff3d6b2b8a3,
0x748f82ee5defb2fc,0x78a5636f43172f60,0x84c87814a1f0ab72,0x8cc702081a6439ec,0x90befffa23631e28,0xa4506cebde82bde9,0xbef9a3f7b2c67915,0xc67178f2e372532b,
0xca273eceea26619c,0xd186b8c721c0c207,0xeada7dd6cde0eb1e,0xf57d4f7fee6ed178,0x06f067aa72176fba,0x0a637dc5a2c898a6,0x113f9804bef90dae,0x1b710b35131c471b,
0x28db77f523047d84,0x32caab7b40c72493,0x3c9ebe0a15c9bebc,0x431d67c49c100d4c,0x4cc5d4becb3e42b6,0x597f299cfc657e2a,0x5fcb6fab3ad6faec,0x6c44198c4a475817};
static const uint64_t H512[8] = {0x6a09e667f3bcc908,0xbb67ae8584caa73b,0x3c6ef372fe94f82b,0xa54ff53a5f1d36f1,0x510e527fade682d1,0x9b05688c2b3e6c1f,0x1f83d9abfb41bd6b,0x5be0cd19137e2179};
static uint64_t ror(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }
static void sha512_ref_block(uint64_t s[8], const uint8_t *p) {
    uint64_t w[80]; for (int i = 0; i < 16; i++) { w[i] = 0; for (int k = 0; k < 8; k++) w[i] = w[i] << 8 | p[8 * i + k]; }
    for (int i = 16; i < 80; i++) w[i] = w[i-16] + (ror(w[i-15],1)^ror(w[i-15],8)^(w[i-15]>>7)) + w[i-7] + (ror(w[i-2],19)^ror(w[i-2],61)^(w[i-2]>>6));
    uint64_t a=s[0],b=s[1],c=s[2],d=s[3],e=s[4],f=s[5],g=s[6],h=s[7];
    for (int i = 0; i < 80; i++) {
        uint64_t t1 = h + (ror(e,14)^ror(e,18)^ror(e,41)) + ((e&f)^(~e&g)) + K512[i] + w[i];
        uint64_t t2 = (ror(a,28)^ror(a,34)^ror(a,39)) + ((a&b)^(a&c)^(b&c));
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    s[0]+=a; s[1]+=b; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
}
static void sha512_ce_block(uint64_t s[8], const uint8_t *p) {
    uint64x2_t st[5], w[8], save[4];
    for (int i = 0; i < 4; i++) save[i] = st[i] = vld1q_u64(s + 2 * i);
    st[4] = vdupq_n_u64(0);
    for (int i = 0; i < 8; i++) w[i] = vreinterpretq_u64_u8(vrev64q_u8(vld1q_u8(p + 16 * i)));
    static const int pat[5][5] = {{0,1,2,3,4},{3,0,4,2,1},{2,3,1,4,0},{4,2,0,1,3},{1,4,3,0,2}};
    for (int r = 0; r < 40; r++) {
        const int *q = pat[r % 5]; int i0 = q[0], i1 = q[1], i2 = q[2], i3 = q[3], i4 = q[4];
        int n0 = r % 8, n1 = (r + 1) % 8, n2 = (r + 7) % 8, n3 = (r + 4) % 8, n4 = (r + 5) % 8;
        uint64x2_t v5 = vaddq_u64(vld1q_u64(K512 + 2 * r), w[n0]);
        uint64x2_t v6 = vextq_u64(st[i2], st[i3], 1);
        v5 = vextq_u64(v5, v5, 1);
        uint64x2_t v7 = vextq_u64(st[i1], st[i2], 1);
        st[i3] = vaddq_u64(st[i3], v5);
        uint64x2_t x5 = v5;
        if (r < 32) { x5 = vextq_u64(w[n3], w[n4], 1); w[n0] = vsha512su0q_u64(w[n0], w[n1]); }
        st[i3] = vsha512hq_u64(st[i3], v6, v7);
        if (r < 32) w[n0] = vsha512su1q_u64(w[n0], w[n2], x5);
        st[i4] = vaddq_u64(st[i1], st[i3]);
        st[i3] = vsha512h2q_u64(st[i3], st[i1], st[i0]);
    }
    for (int i = 0; i < 4; i++) vst1q_u64(s + 2 * i, vaddq_u64(st[i], save[i]));
}
static void sha512(void (*blk)(uint64_t *, const uint8_t *), const uint8_t *m, size_t n, uint8_t out[64]) {
    uint64_t s[8]; memcpy(s, H512, sizeof s);
    uint8_t buf[256]; size_t i = 0;
    for (; i + 128 <= n; i += 128) blk(s, m + i);
    size_t r = n - i; memset(buf, 0, sizeof buf); memcpy(buf, m + i, r); buf[r] = 0x80;
    size_t tot = r + 1 + 16 <= 128 ? 128 : 256; uint64_t bits = (uint64_t)n * 8;
    for (int k = 0; k < 8; k++) buf[tot - 1 - k] = (uint8_t)(bits >> (8 * k));
    for (size_t o = 0; o < tot; o += 128) blk(s, buf + o);
    for (int k = 0; k < 8; k++) for (int j = 0; j < 8; j++) out[8 * k + j] = (uint8_t)(s[k] >> (56 - 8 * j));
}

// ---- SHA-256
static const uint32_t K256[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static void sha256_ce(const uint8_t *blk, uint8_t out[32]) {   // one padded block
    uint32x4_t s0 = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a}, s1 = {0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint32x4_t a0 = s0, a1 = s1, m[4];
    for (int i = 0; i < 4; i++) m[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16 * i)));
    for (int i = 0; i < 16; i++) {
        uint32x4_t wk = vaddq_u32(m[i % 4], vld1q_u32(K256 + 4 * i));
        if (i < 12) m[i % 4] = vsha256su1q_u32(vsha256su0q_u32(m[i % 4], m[(i + 1) % 4]), m[(i + 2) % 4], m[(i + 3) % 4]);
        uint32x4_t t = s0;
        s0 = vsha256hq_u32(s0, s1, wk);
        s1 = vsha256h2q_u32(s1, t, wk);
    }
    s0 = vaddq_u32(s0, a0); s1 = vaddq_u32(s1, a1);
    uint32_t r[8]; vst1q_u32(r, s0); vst1q_u32(r + 4, s1);
    for (int k = 0; k < 8; k++) for (int j = 0; j < 4; j++) out[4 * k + j] = (uint8_t)(r[k] >> (24 - 8 * j));
}
// ---- SHA-1
static void sha1_ce(const uint8_t *blk, uint8_t out[20]) {
    uint32x4_t abcd = {0x67452301,0xefcdab89,0x98badcfe,0x10325476}; uint32_t e = 0xc3d2e1f0;
    uint32x4_t abcd0 = abcd; uint32_t e0 = e, m[4][4]; uint32x4_t w[4];
    for (int i = 0; i < 4; i++) w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16 * i)));
    (void)m;
    for (int i = 0; i < 20; i++) {
        uint32_t k = i < 5 ? 0x5a827999 : i < 10 ? 0x6ed9eba1 : i < 15 ? 0x8f1bbcdc : 0xca62c1d6;
        uint32x4_t wk = vaddq_u32(w[i % 4], vdupq_n_u32(k));
        uint32_t ne = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        if (i < 5) abcd = vsha1cq_u32(abcd, e, wk); else if (i < 10 || i >= 15) abcd = vsha1pq_u32(abcd, e, wk); else abcd = vsha1mq_u32(abcd, e, wk);
        e = ne;
        if (i < 16) w[i % 4] = vsha1su1q_u32(vsha1su0q_u32(w[i % 4], w[(i + 1) % 4], w[(i + 2) % 4]), w[(i + 3) % 4]);
    }
    abcd = vaddq_u32(abcd, abcd0); e += e0;
    uint32_t r[5]; vst1q_u32(r, abcd); r[4] = e;
    for (int k = 0; k < 5; k++) for (int j = 0; j < 4; j++) out[4 * k + j] = (uint8_t)(r[k] >> (24 - 8 * j));
}
static void pad1(const char *msg, uint8_t blk[64]) { size_t n = strlen(msg); memset(blk, 0, 64); memcpy(blk, msg, n); blk[n] = 0x80; blk[63] = (uint8_t)(n * 8); blk[62] = (uint8_t)((n * 8) >> 8); }

// ---- AES-128 (FIPS-197 appendix C.1), with the key schedule computed in C
static uint8_t sbox[256];
static uint8_t xt(uint8_t x) { return (uint8_t)((x << 1) ^ ((x >> 7) * 0x1b)); }
static void make_sbox(void) {
    uint8_t p = 1, q = 1;
    do { p = p ^ (uint8_t)(p << 1) ^ (p & 0x80 ? 0x1b : 0); q ^= q << 1; q ^= q << 2; q ^= q << 4; if (q & 0x80) q ^= 0x09;
         uint8_t x = q ^ (uint8_t)((q << 1) | (q >> 7)) ^ (uint8_t)((q << 2) | (q >> 6)) ^ (uint8_t)((q << 3) | (q >> 5)) ^ (uint8_t)((q << 4) | (q >> 4));
         sbox[p] = x ^ 0x63; } while (p != 1);
    sbox[0] = 0x63;
}
int main(void) {
    uint8_t a[64], b[64];
    // SHA-512: FIPS 180 vectors, then lengths 0..300 against the C version
    sha512(sha512_ce_block, (const uint8_t *)"abc", 3, a);
    expect("SHA-512(abc)", a, 64, "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
    const char *two = "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    sha512(sha512_ce_block, (const uint8_t *)two, strlen(two), a);
    expect("SHA-512(two blocks)", a, 64, "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909");
    uint8_t data[300]; for (int i = 0; i < 300; i++) data[i] = (uint8_t)(i * 151 + 7);
    for (int n = 0; n <= 300; n += 17) { sha512(sha512_ce_block, data, n, a); sha512(sha512_ref_block, data, n, b); expect_same("SHA-512 vs C", a, b, 64); }
    // SHA-256, SHA-1
    uint8_t blk[64]; pad1("abc", blk);
    sha256_ce(blk, a); expect("SHA-256(abc)", a, 32, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    sha1_ce(blk, a); expect("SHA-1(abc)", a, 20, "a9993e364706816aba3e25717850c26c9cd0d89d");
    // AES-128
    make_sbox();
    uint8_t key[16], rk[11][16]; for (int i = 0; i < 16; i++) key[i] = (uint8_t)i;
    memcpy(rk[0], key, 16); uint8_t rc = 1;
    for (int r = 1; r <= 10; r++) {
        uint8_t t[4] = { sbox[rk[r-1][13]] ^ rc, sbox[rk[r-1][14]], sbox[rk[r-1][15]], sbox[rk[r-1][12]] }; rc = xt(rc);
        for (int i = 0; i < 16; i++) rk[r][i] = rk[r-1][i] ^ (i < 4 ? t[i] : rk[r][i - 4]);
    }
    uint8_t pt[16]; for (int i = 0; i < 16; i++) pt[i] = (uint8_t)(i * 0x11);
    uint8x16_t s = vld1q_u8(pt);
    for (int r = 0; r < 9; r++) s = vaesmcq_u8(vaeseq_u8(s, vld1q_u8(rk[r])));
    s = veorq_u8(vaeseq_u8(s, vld1q_u8(rk[9])), vld1q_u8(rk[10]));
    vst1q_u8(a, s); expect("AES-128 encrypt", a, 16, "69c4e0d86a7b0430d8cdb78070b4c55a");
    // and back: AESD/AESIMC with the equivalent inverse key schedule
    uint8x16_t d = vld1q_u8(a);
    d = vaesimcq_u8(vaesdq_u8(d, vld1q_u8(rk[10])));
    for (int r = 9; r > 1; r--) d = vaesimcq_u8(vaesdq_u8(d, vaesimcq_u8(vld1q_u8(rk[r]))));
    d = veorq_u8(vaesdq_u8(d, vaesimcq_u8(vld1q_u8(rk[1]))), vld1q_u8(rk[0]));
    vst1q_u8(b, d); expect_same("AES-128 decrypt", b, pt, 16);
    printf("%s (%d failures)\n", fails ? "FAILED" : "all passed", fails);
    return fails != 0;
}
#pragma clang attribute pop
