// Mixed LSE (ldadd/cas/swp/ldclr/ldset/ldeor/ldsmax) and LL/SC (ldxr/stxr) atomics on shared words.
#include <stdio.h>
#include <stdint.h>
#include <pthread.h>
#define N 4
#define ITERS 200000
static volatile uint64_t c64; static volatile uint32_t c32; static volatile uint16_t c16; static volatile uint8_t c8;
static volatile uint64_t bits; static volatile int64_t smax;
static void *lse(void *a) {
    long id = (long)a;
    for (int i = 0; i < ITERS; i++) {
        uint64_t o; uint32_t w; uint16_t h; uint8_t b;
        __asm__ volatile("ldaddal %x1, %x0, [%2]" : "=&r"(o) : "r"((uint64_t)1), "r"(&c64) : "memory");
        __asm__ volatile("ldadd %w1, %w0, [%2]" : "=&r"(w) : "r"(3u), "r"(&c32) : "memory");
        __asm__ volatile("ldaddh %w1, %w0, [%2]" : "=&r"(h) : "r"(5u), "r"(&c16) : "memory");
        __asm__ volatile("ldaddb %w1, %w0, [%2]" : "=&r"(b) : "r"(7u), "r"(&c8) : "memory");
        uint64_t m = 1ull << ((id * 16 + (i & 15)) & 63);
        __asm__ volatile("ldset %x1, %x0, [%2]" : "=&r"(o) : "r"(m), "r"(&bits) : "memory");
        __asm__ volatile("ldclr %x1, %x0, [%2]" : "=&r"(o) : "r"(m), "r"(&bits) : "memory");
        __asm__ volatile("ldeor %x1, %x0, [%2]" : "=&r"(o) : "r"(m), "r"(&bits) : "memory");
        __asm__ volatile("ldeor %x1, %x0, [%2]" : "=&r"(o) : "r"(m), "r"(&bits) : "memory");
        int64_t v = (int64_t)(i * 7919 % 100003) - 50000;
        __asm__ volatile("ldsmax %x1, %x0, [%2]" : "=&r"(o) : "r"(v), "r"(&smax) : "memory");
    }
    return 0;
}
static void *llsc(void *a) {
    (void)a;
    for (int i = 0; i < ITERS; i++) {
        uint64_t t; uint32_t f;
        __asm__ volatile("1: ldaxr %0, [%2]\n add %0, %0, #1\n stlxr %w1, %0, [%2]\n cbnz %w1, 1b" : "=&r"(t), "=&r"(f) : "r"(&c64) : "memory");
        uint32_t w;
        __asm__ volatile("1: ldxr %w0, [%2]\n add %w0, %w0, #3\n stxr %w1, %w0, [%2]\n cbnz %w1, 1b" : "=&r"(w), "=&r"(f) : "r"(&c32) : "memory");
        uint64_t exp, cur = c64;
        do { exp = cur; __asm__ volatile("mov %0, %1\n casal %0, %2, [%3]" : "=&r"(cur) : "r"(exp), "r"(exp + 1), "r"(&c64) : "memory"); } while (cur != exp);
        uint16_t he, hc = c16;
        do { he = hc; uint32_t r = he; __asm__ volatile("cash %w0, %w1, [%2]" : "+r"(r) : "r"((uint32_t)(uint16_t)(he + 5)), "r"(&c16) : "memory"); hc = (uint16_t)r; } while (hc != he);
        uint8_t be, bc = c8;
        do { be = bc; uint32_t r = be; __asm__ volatile("casb %w0, %w1, [%2]" : "+r"(r) : "r"((uint32_t)(uint8_t)(be + 7)), "r"(&c8) : "memory"); bc = (uint8_t)r; } while (bc != be);
    }
    return 0;
}
int main(void) {
    pthread_t t[2 * N];
    smax = -1000000;
    for (long i = 0; i < N; i++) { pthread_create(&t[i], 0, lse, (void *)i); pthread_create(&t[N + i], 0, llsc, (void *)i); }
    for (int i = 0; i < 2 * N; i++) pthread_join(t[i], 0);
    uint64_t e64 = (uint64_t)N * ITERS * 3; uint32_t e32 = (uint32_t)((uint64_t)N * ITERS * 6);
    uint16_t e16 = (uint16_t)((uint64_t)N * ITERS * 10); uint8_t e8 = (uint8_t)((uint64_t)N * ITERS * 14);
    int ok = c64 == e64 && c32 == e32 && c16 == e16 && c8 == e8 && bits == 0 && smax == 50002;
    printf("%s c64=%llu/%llu c32=%u/%u c16=%u/%u c8=%u/%u bits=%llx smax=%lld\n", ok ? "OK" : "BAD",
           (unsigned long long)c64, (unsigned long long)e64, c32, e32, c16, e16, c8, e8, (unsigned long long)bits, (long long)smax);
    return !ok;
}
