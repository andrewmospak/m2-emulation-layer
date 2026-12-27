// Sieve of Eratosthenes: byte stores, tight loops, branches.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 4;
    int n = 4000000;
    unsigned char *s = malloc(n + 1);
    long total = 0; unsigned long h = 0;
    for (int r = 0; r < reps; r++) {
        memset(s, 1, n + 1); s[0] = s[1] = 0;
        for (long i = 2; i * i <= n; i++)
            if (s[i]) for (long j = i * i; j <= n; j += i) s[j] = 0;
        long cnt = 0;
        for (int i = 0; i <= n; i++) if (s[i]) { cnt++; h = h * 31 + i; }
        total += cnt;
    }
    printf("primes<=%d: %ld (x%d) hash=%016lx\n", n, total / reps, reps, h);
    free(s);
    return 0;
}
