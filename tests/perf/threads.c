// pthreads: 4 workers with atomics, a mutex-protected shared table, and a barrier-free join.
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#define NT 4
static atomic_long counter; static atomic_ulong xorsum;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static long table[64]; static int iters;
static void *work(void *arg) {
    long id = (long)arg; uint32_t x = (uint32_t)id * 2654435761u + 1;
    long local = 0;
    for (int i = 0; i < iters; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        local += x & 0xff;
        atomic_fetch_add_explicit(&counter, 1, memory_order_relaxed);
        if (!(i & 63)) atomic_fetch_xor(&xorsum, (unsigned long)x);
        if (!(i & 255)) { pthread_mutex_lock(&mu); table[x & 63] += id + 1; pthread_mutex_unlock(&mu); }
    }
    return (void *)local;
}
int main(int argc, char **argv) {
    iters = argc > 1 ? atoi(argv[1]) : 5000000;
    pthread_t t[NT]; long tot = 0;
    for (long i = 0; i < NT; i++) pthread_create(&t[i], NULL, work, (void *)i);
    for (int i = 0; i < NT; i++) { void *r; pthread_join(t[i], &r); tot += (long)r; }
    long th = 0; for (int i = 0; i < 64; i++) th = th * 3 + table[i];
    printf("counter=%ld xor=%lx local=%ld table=%ld\n", (long)atomic_load(&counter), (unsigned long)atomic_load(&xorsum), tot, th);
    return 0;
}
