// Shared indirect call / return sites whose targets differ per thread (the JIT's per-site
// last-target cell is rewritten by every thread), plus async signals. Output must be
// deterministic and equal to the interpreter's.
#include <stdio.h>
#include <stdint.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
typedef uint64_t (*F)(uint64_t);
#define DEF(n, k) static __attribute__((noinline)) uint64_t f##n(uint64_t x) { return (x ^ (x >> 13)) * (k) + n; }
DEF(0, 0x9E3779B97F4A7C15ull) DEF(1, 0xBF58476D1CE4E5B9ull) DEF(2, 0x94D049BB133111EBull) DEF(3, 0x2545F4914F6CDD1Dull)
DEF(4, 0xD6E8FEB86659FD93ull) DEF(5, 0xA0761D6478BD642Full) DEF(6, 0xE7037ED1A0B428DBull) DEF(7, 0x8EBC6AF09C88C6E3ull)
static F tab[8] = { f0, f1, f2, f3, f4, f5, f6, f7 };
static __attribute__((noinline)) uint64_t shared_call(F f, uint64_t x) { return f(x) + 1; }   // one BLR site, many targets
static __attribute__((noinline)) uint64_t chain(int t, uint64_t x, int depth) {               // returns to many callers
    if (!depth) return shared_call(tab[(t + x) & 7], x);
    return chain(t, x * 3 + depth, depth - 1) ^ depth;
}
static volatile int go;
static void *run(void *p) {
    int t = (int)(intptr_t)p; uint64_t x = t;
    while (!go) ;
    for (int i = 0; i < 300000; i++) x = chain(t, x, (i + t) & 7) + shared_call(tab[(t * 3 + i) & 7], x);
    return (void *)(uintptr_t)x;
}
static void on_usr1(int s) { (void)s; }
int main(void) {
    signal(SIGUSR1, on_usr1);
    enum { NT = 8 };
    pthread_t th[NT];
    for (int i = 0; i < NT; i++) pthread_create(&th[i], 0, run, (void *)(intptr_t)i);
    usleep(10000); go = 1;
    for (int k = 0; k < 2000; k++) { pthread_kill(th[k % NT], SIGUSR1); usleep(100); }
    for (int i = 0; i < NT; i++) { void *r; pthread_join(th[i], &r); printf("thread %d: %016llx\n", i, (unsigned long long)(uintptr_t)r); }
    return 0;
}
