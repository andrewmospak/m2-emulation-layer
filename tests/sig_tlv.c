// Thread-local variables used by signal handlers that interrupt thread-local accesses, some of
// them leaving with siglongjmp (bridge.c h_tlv_bootstrap). A lock held across a thread-local
// lookup would be left held by the siglongjmp, or waited for by a handler on the thread holding
// it: the program would hang (tests/run.sh then reports a timeout) or abort.
// Then signals sent to threads that have only just started, while a64run is still setting the
// thread up (bridge.c a64_thread_cpu, nest_new: malloc interrupted by a handler that would need
// the same set-up).
// Exit status is the number of failures.
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define NT 4
static __thread sigjmp_buf tjb;
static __thread volatile int tarmed, tjumps, thits;
static __thread volatile long tcount;
static volatile int stop, ready;
static int jumps[NT];

static void handler(int s) {
    (void)s;
    thits++;
    if (tarmed && thits % 3 == 0) { tarmed = 0; tjumps++; siglongjmp(tjb, 1); }
}

// one thread-local lookup per call (the compiler cannot keep the address across calls)
static __attribute__((noinline)) void bump(void) { tcount++; __asm__ volatile("" ::: "memory"); }

static void *worker(void *a) {
    long id = (long)a;
    __atomic_add_fetch(&ready, 1, __ATOMIC_SEQ_CST);
    sigsetjmp(tjb, 1);
    while (!stop) {
        tarmed = 1;
        for (int i = 0; i < 200; i++) bump();      // thread-local lookups, interrupted
    }
    jumps[id] = tjumps;
    return NULL;
}

static volatile int fresh_hits;
static void fresh_handler(int s) { (void)s; thits++; __atomic_add_fetch(&fresh_hits, 1, __ATOMIC_RELAXED); }
static void *fresh(void *a) { (void)a; bump(); return NULL; }

int main(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = handler; sigaction(SIGUSR1, &sa, NULL);
    pthread_t t[NT];
    for (long i = 0; i < NT; i++) pthread_create(&t[i], NULL, worker, (void *)i);
    while (__atomic_load_n(&ready, __ATOMIC_SEQ_CST) < NT) usleep(100);
    for (int r = 0; r < 2000; r++) { pthread_kill(t[r % NT], SIGUSR1); usleep(40); }
    stop = 1;
    int fails = 0;
    for (int i = 0; i < NT; i++) { pthread_join(t[i], NULL); if (jumps[i] < 5) { fails++; printf("FAIL thread %d: %d jumps\n", i, jumps[i]); } }
    struct sigaction sf; memset(&sf, 0, sizeof sf); sf.sa_handler = fresh_handler; sigaction(SIGUSR2, &sf, NULL);
    for (int r = 0; r < 300; r++) {
        pthread_t f[4];
        for (int i = 0; i < 4; i++) { pthread_create(&f[i], NULL, fresh, NULL); pthread_kill(f[i], SIGUSR2); }
        for (int i = 0; i < 4; i++) pthread_join(f[i], NULL);
    }
    if (fresh_hits == 0) { fails++; printf("FAIL no signal reached a fresh thread\n"); }
    printf("sig_tlv: %d failures\n", fails);
    return fails;
}
