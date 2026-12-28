// A hot loop that moves sp, with a helper and an FP slow path in it, while thousands of SIGUSR1
// handlers with large frames run: the guest signal frame must be placed below the current sp.
#include <stdio.h>
#include <stdint.h>
#include <signal.h>
#include <pthread.h>
#include <unistd.h>
#include <string.h>
#include <stdlib.h>
uint64_t sp_spin(volatile int *stop, uint64_t *bad);
static volatile long nsig;
static void on_usr1(int s) { (void)s; volatile char junk[3000]; memset((char *)junk, 0xA5, sizeof junk); nsig += junk[100] & 1; }
static volatile int stop, started; static uint64_t bad, iters;
static void *spin(void *p) { (void)p; started = 1; iters = sp_spin(&stop, &bad); return NULL; }
int main(void) {
    signal(SIGUSR1, on_usr1);
    pthread_t th; pthread_create(&th, 0, spin, 0);
    while (!started) usleep(1000);
    usleep(20000);
    for (int i = 0; i < 20000; i++) { pthread_kill(th, SIGUSR1); if (i % 8 == 0) usleep(20); }
    stop = 1; pthread_join(th, 0);
    printf("stack pattern: %s\n", bad ? "CORRUPTED" : "ok");
    if (bad || getenv("A64RUN_TEST_VERBOSE")) fprintf(stderr, "%llu iterations, %llu corrupted, %ld signals\n", (unsigned long long)iters, (unsigned long long)bad, nsig);
    return 0;
}
