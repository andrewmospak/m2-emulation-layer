// Float loops that clang -O2 vectorizes: saxpy, elementwise min/max/abs, int16 widening, byte histogram-ish.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#define N 4096
static float X[N], Y[N], Z[N];
static int16_t S[N]; static int32_t T[N]; static uint8_t U[N];
__attribute__((noinline)) static void saxpy(float a, const float *x, float *y, int n) { for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i]; }
__attribute__((noinline)) static void clampabs(const float *x, const float *y, float *z, int n) {
    for (int i = 0; i < n; i++) { float v = x[i] - y[i]; v = v < 0 ? -v : v; z[i] = v > 4.0f ? 4.0f : v; }
}
__attribute__((noinline)) static void widen(const int16_t *s, int32_t *t, int n) { for (int i = 0; i < n; i++) t[i] = t[i] + (int32_t)s[i] * s[i]; }
__attribute__((noinline)) static uint32_t bytesum(const uint8_t *u, int n) { uint32_t s = 0; for (int i = 0; i < n; i++) s += u[i] ^ 0x5a; return s; }
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 2500;
    for (int i = 0; i < N; i++) { X[i] = (i % 101) * 0.01f; Y[i] = (i % 37) * -0.03f; S[i] = (int16_t)(i * 7 - 9000); U[i] = (uint8_t)(i * 13); }
    uint32_t bs = 0;
    for (int r = 0; r < reps; r++) {
        saxpy(0.999f, X, Y, N);
        clampabs(X, Y, Z, N);
        saxpy(-0.5f, Z, Y, N);
        widen(S, T, N);
        bs += bytesum(U, N);
        U[r % N] += 1;
    }
    double s = 0; for (int i = 0; i < N; i++) s += (double)Y[i] + (double)Z[i] * 0.5;
    int64_t ts = 0; for (int i = 0; i < N; i++) ts += T[i];
    printf("float sum=%.6f int sum=%lld bytes=%u\n", s, (long long)ts, bs);
    return 0;
}
