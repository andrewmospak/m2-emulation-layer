// 8 threads first-run 1500 distinct functions concurrently (translation races), plus thread churn.
// Prints one checksum per thread: the same under the JIT and the interpreter.
#include <pthread.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include FUNCS

static volatile int go;
static uint64_t run(int tid) { uint64_t s = tid; for (int r = 0; r < 20; r++) for (int i = 0; i < N; i++) { int j = (tid & 1) ? N - 1 - i : (i * 7 + tid * 131) % N; s = tab[j](s) + j; } return s; }
static uint64_t res[8];
static void *th(void *a) { int t = (int)(intptr_t)a; while (!go) { } res[t] = run(t); return NULL; }
static void *tiny(void *a) { return (void *)((intptr_t)a * 3); }
static volatile int stop;
static void *churn(void *a) { (void)a; long n = 0; while (!stop) { pthread_t t; pthread_create(&t, NULL, tiny, (void *)n); void *r; pthread_join(t, &r); if ((intptr_t)r != n * 3) { printf("FAIL churn\n"); exit(1); } n++; } return (void *)n; }
int main(void) {
    pthread_t t[8], c;
    pthread_create(&c, NULL, churn, NULL);
    for (int i = 0; i < 8; i++) pthread_create(&t[i], NULL, th, (void *)(intptr_t)i);
    go = 1;
    for (int i = 0; i < 8; i++) pthread_join(t[i], NULL);
    stop = 1; void *nch; pthread_join(c, &nch);
    for (int i = 0; i < 8; i++) printf("%d %llx\n", i, (unsigned long long)res[i]);
    return 0;
}
