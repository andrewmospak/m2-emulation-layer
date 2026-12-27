// Threads that end with pthread_exit (from inside guest code) while guest pthread_key destructors
// are registered: the destructors run during native thread teardown. Run with MallocScribble=1 so a
// use of freed emulator state shows.
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_key_t k1, k2;
static volatile long g_dtor;
static void dtor(void *p) {
    char buf[256]; memset(buf, (int)(long)p & 0xff, sizeof buf);   // uses the guest stack
    long s = 0; for (int i = 0; i < 256; i++) s += buf[i];
    if (s == (long)256 * (signed char)((long)p & 0xff)) __atomic_fetch_add(&g_dtor, 1, __ATOMIC_RELAXED);
}
__attribute__((noinline)) static void inner(long i) {
    pthread_setspecific(k1, (void *)(i * 2 + 1));
    pthread_setspecific(k2, (void *)(i * 2 + 2));
#ifndef NOEXIT
    if (i & 1) pthread_exit((void *)i);
#endif
}
static void *th(void *a) { inner((long)a); return a; }

int main(void) {
    pthread_key_create(&k1, dtor); pthread_key_create(&k2, dtor);
    int bad = 0;
    for (long r = 0; r < 200; r++) {
        pthread_t t[8];
        for (long i = 0; i < 8; i++) pthread_create(&t[i], NULL, th, (void *)(r * 8 + i));
        for (long i = 0; i < 8; i++) { void *v; pthread_join(t[i], &v); if ((long)v != r * 8 + i) bad++; }
    }
    printf("%s dtors %ld (want 3200) bad %d\n", g_dtor == 3200 && !bad ? "ok" : "FAIL", g_dtor, bad);
    return g_dtor != 3200 || bad;
}
