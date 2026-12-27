// Signals landing in JIT block-exit stubs: a guest handler runs while the main thread makes
// host calls (through __stubs: ldr x16; br x16) and indirect guest calls. The result must be
// the same as without signals and the program must not crash.
#include <signal.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <stdlib.h>
static volatile long hits;
static void h(int s) { (void)s; hits++; }
static pthread_t mainth;
static volatile int stop;
static void *spam(void *a) { (void)a; while (!stop) pthread_kill(mainth, SIGUSR1); return 0; }
#define F(n) __attribute__((noinline)) static long f##n(long x) { return x * (n + 3) + n; }
#define F8(a) F(a##0) F(a##1) F(a##2) F(a##3) F(a##4) F(a##5) F(a##6) F(a##7)
F8(1) F8(2) F8(3) F8(4) F8(5) F8(6) F8(7) F8(8)
#define T8(a) f##a##0, f##a##1, f##a##2, f##a##3, f##a##4, f##a##5, f##a##6, f##a##7
static long (*tab[64])(long) = { T8(1), T8(2), T8(3), T8(4), T8(5), T8(6), T8(7), T8(8) };
static char buf[64] = "abcdefghijklmnopqrstuvwxyz0123456789";
static long work(long n) {
    long sum = 0;
    for (long i = 0; i < n; i++) {
        sum += (long)strlen(buf + (i & 15));
        sum ^= tab[i & 63](i);
        sum += labs(-(i & 1023));
    }
    return sum;
}
int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 3000000;
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = h; sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, NULL);
    long expect = work(n);
    mainth = pthread_self();
    pthread_t t; pthread_create(&t, NULL, spam, NULL);
    long got = work(n);
    stop = 1; pthread_join(t, NULL);
    printf("%s expect=%ld got=%ld signals=%ld\n", expect == got ? "OK" : "MISMATCH", expect, got, hits);
    return expect != got;
}
