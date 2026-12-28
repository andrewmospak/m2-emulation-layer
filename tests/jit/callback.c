// Native->guest callbacks (qsort comparators, pthread start routines, atexit-free) from hot loops
// that keep many values live in callee-saved registers, with longjmp out of a comparator and FP
// state in d8-d15. Output must match between the JIT and the interpreter.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <setjmp.h>
#include <pthread.h>
#include <string.h>
static jmp_buf jb; static long ncalls, jump_at = -1;
static double fsum;
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    fsum += x * 0.5 - y * 0.25;
    if (++ncalls == jump_at) longjmp(jb, 7);
    return (x > y) - (x < y);
}
static int cmp_u(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    uint64_t hx = x * 0x9E3779B97F4A7C15ull, hy = y * 0x9E3779B97F4A7C15ull;
    return (hx > hy) - (hx < hy);
}
static __attribute__((noinline)) uint64_t work(int seed) {
    uint64_t a = seed, b = seed * 3 + 1, c = seed ^ 0x55, d = 7, e = 11, f = 13, g = 17, k = 19, m = 23, n = 29;
    double fa = seed * 0.5, fb = 1.25, fc = -3.0, fd = 0.125, fe = 2.0, ff = 1e-3, fg = 7.5, fh = -0.5;
    double arr[64]; uint64_t ua[64];
    for (int it = 0; it < 40; it++) {
        for (int i = 0; i < 64; i++) { arr[i] = (double)((i * 37 + it * 11 + seed) % 101) - 50.0; ua[i] = (uint64_t)(i * 1103515245u + it + seed); }
        qsort(arr, 64, sizeof arr[0], cmp_d);
        qsort(ua, 64, sizeof ua[0], cmp_u);
        a += arr[0] < arr[63]; b ^= ua[0]; c += ua[63] >> 7; d = d * 3 + (uint64_t)arr[5]; e ^= d; f += e; g ^= f >> 3; k += g; m ^= k; n += m;
        fa += arr[10]; fb *= 1.0001; fc -= arr[20] * fd; fd += 1e-4; fe = fe * 0.999 + fa * 1e-6; ff += fg * fh; fg -= 0.01; fh *= -1.0;
    }
    return a ^ b ^ c ^ d ^ e ^ f ^ g ^ k ^ m ^ n ^ (uint64_t)(fa * 1000) ^ (uint64_t)(fb * 1e6) ^ (uint64_t)(fc * 1000) ^ (uint64_t)(fd * 1e6)
           ^ (uint64_t)(fe * 1e6) ^ (uint64_t)(ff * 1000) ^ (uint64_t)(fg * 1000) ^ (uint64_t)(fh * 10);
}
static void *thr(void *p) { uint64_t r = 0; for (int i = 0; i < 20; i++) r = r * 31 + work((int)(intptr_t)p * 100 + i); return (void *)(uintptr_t)r; }
int main(void) {
    uint64_t r = 0;
    for (int i = 0; i < 30; i++) r = r * 31 + work(i);
    printf("work: %016llx fsum %.6f\n", (unsigned long long)r, fsum);
    // longjmp out of the comparator at varying depths, with live callee-saved state in main
    for (int t = 0; t < 30; t++) {
        volatile uint64_t live = 0x1234 + t; double dl = t * 1.5;
        uint64_t x19ish = t * 0x1111, x20ish = t * 0x2222;
        ncalls = 0; jump_at = 50 + t * 37;
        int v = setjmp(jb);
        if (!v) { uint64_t w = work(t); printf("no jump %d %llx\n", t, (unsigned long long)w); }
        else printf("jump %d v=%d live=%llx dl=%.1f %llx %llx calls=%ld\n", t, v, (unsigned long long)live, dl, (unsigned long long)x19ish, (unsigned long long)x20ish, ncalls);
        jump_at = -1;
    }
    // threads: the same blocks and comparator call sites from 6 threads
    pthread_t th[6]; uint64_t res[6];
    fsum = 0;
    for (int i = 0; i < 6; i++) pthread_create(&th[i], 0, thr, (void *)(intptr_t)i);
    for (int i = 0; i < 6; i++) { void *p; pthread_join(th[i], &p); res[i] = (uint64_t)(uintptr_t)p; }
    for (int i = 0; i < 6; i++) printf("thread %d %016llx\n", i, (unsigned long long)res[i]);
    return 0;
}
