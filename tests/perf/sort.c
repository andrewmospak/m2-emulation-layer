// Sorting: libc qsort calling back into guest code, plus an inline quicksort/insertion sort.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static uint64_t rng = 88172645463325252ull;
static uint32_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; }
static int cmp(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static void isort(int *a, int n) {
    for (int i = 1; i < n; i++) { int v = a[i], j = i - 1; while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
}
static void qs(int *a, int lo, int hi) {
    while (hi - lo > 16) {
        int p = a[lo + (hi - lo) / 2], i = lo, j = hi;
        while (i <= j) { while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j) { int t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } }
        if (j - lo < hi - i) { qs(a, lo, j); lo = i; } else { qs(a, i, hi); hi = j; }
    }
    isort(a + lo, hi - lo + 1);
}
static uint64_t sum(const int *a, int n) { uint64_t h = 0; for (int i = 0; i < n; i++) h = h * 1000003 + (uint32_t)a[i]; return h; }
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 2;
    int n = 200000;
    int *a = malloc(n * sizeof *a);
    uint64_t h1 = 0, h2 = 0;
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < n; i++) a[i] = (int)(xr() % 1000000) - 500000;
        qsort(a, n, sizeof *a, cmp); h1 ^= sum(a, n) + r;
        for (int i = 0; i < n; i++) a[i] = (int)xr();
        qs(a, 0, n - 1); h2 ^= sum(a, n) + r;
        for (int i = 1; i < n; i++) if (a[i - 1] > a[i]) { printf("not sorted\n"); return 1; }
    }
    printf("qsort=%016llx inline=%016llx\n", (unsigned long long)h1, (unsigned long long)h2);
    return 0;
}
