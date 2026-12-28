// A SIGSEGV handler that redirects the faulting thread to a recovery function by editing
// its ucontext, as .NET does to turn a null reference into an exception. a64run must apply
// the edited context (and keep handling later faults: the signal mask is restored).
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sys/ucontext.h>
static __thread volatile long recovered;
static long recover(long code, long addr);
static void handler(int sig, siginfo_t *si, void *uv) {
    ucontext_t *uc = uv;
    uc->uc_mcontext->__ss.__x[0] = 1234;
    uc->uc_mcontext->__ss.__x[1] = (long)si->si_addr;
    uc->uc_mcontext->__ss.__pc = (long)recover;
}
static long recover(long code, long addr) {
    if (code != 1234 || addr != 0x10) { printf("bad recover %ld %lx\n", code, addr); exit(1); }
    recovered++;
    return 7;
}
static long __attribute__((noinline)) touch(volatile long *p) { return *p; }
static void *worker(void *arg) {
    long n = (long)arg, sum = 0;
    for (long i = 0; i < n; i++) { sum += touch((volatile long *)0x10); sum += i; }
    return (void *)(recovered == n ? sum : -1);
}
int main(void) {
    stack_t ss = { .ss_sp = malloc(1 << 16), .ss_size = 1 << 16 }; sigaltstack(&ss, 0);
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler; sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigaction(SIGSEGV, &sa, 0); sigaction(SIGBUS, &sa, 0);
    long r = (long)worker((void *)20000);
    pthread_t t[4]; void *rv[4];
    for (int i = 0; i < 4; i++) pthread_create(&t[i], 0, worker, (void *)5000);
    int ok = r != -1;
    for (int i = 0; i < 4; i++) { pthread_join(t[i], &rv[i]); ok &= (long)rv[i] != -1; }
    printf("%s main=%ld recovered=%ld\n", ok ? "ok" : "FAIL", r, recovered);
    return !ok;
}
