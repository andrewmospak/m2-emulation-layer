// An asynchronous signal must never see a value in a register that the guest never wrote there.
// orr x3, x1, x2 translated as "mov r3, r1; or r3, r2" with x3 cached in r3 exposes x3 = x1.
#include <stdio.h>
#include <stdint.h>
#include <signal.h>
#include <pthread.h>
#include <unistd.h>
#include <string.h>
#include <stdlib.h>
#include <sys/ucontext.h>
uint64_t mv_spin(volatile int *stop);
extern char mv_loop[], mv_end[];
static volatile long nin, bad3, bad5, bad9; static volatile uint64_t last3, last5, last9;
static void on_usr1(int s, siginfo_t *si, void *uc_) {
    (void)s; (void)si; ucontext_t *uc = uc_;
    uint64_t pc = uc->uc_mcontext->__ss.__pc;
    if (pc < (uint64_t)mv_loop || pc >= (uint64_t)mv_end) return;
    nin++;
    const uint64_t *x = uc->uc_mcontext->__ss.__x;
    if (x[3] != 0x3333) { bad3++; last3 = x[3]; }
    if (x[5] != 0x5555) { bad5++; last5 = x[5]; }
    if (x[9] != 0x9999) { bad9++; last9 = x[9]; }
}
static volatile int stop, started;
static void *spin(void *p) { (void)p; started = 1; mv_spin(&stop); return NULL; }
int main(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = on_usr1; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGUSR1, &sa, 0);
    pthread_t th; pthread_create(&th, 0, spin, 0);
    while (!started) usleep(1000);
    usleep(20000);
    for (int i = 0; i < 20000; i++) { pthread_kill(th, SIGUSR1); if (i % 8 == 0) usleep(20); }
    stop = 1; pthread_join(th, 0);
    printf("%s (%s)\n", bad3 || bad5 || bad9 ? "INTERMEDIATE VALUES SEEN" : "ok", nin > 100 ? "signals in loop" : "few signals in loop");
    if (bad3 || bad5 || bad9 || getenv("A64RUN_TEST_VERBOSE")) fprintf(stderr, "%ld in loop; bad x3 %ld (last %llx), x5 %ld (last %llx), x9 %ld (last %llx)\n", nin, bad3, (unsigned long long)last3,
            bad5, (unsigned long long)last5, bad9, (unsigned long long)last9);
    return 0;
}
