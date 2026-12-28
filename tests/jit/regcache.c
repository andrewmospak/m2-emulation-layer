// Register-cache edge cases: a fault with dirty cached registers (the handler prints the
// registers from its context), a signal handler that checks registers at random points of a hot
// loop, longjmp out of a loop with cached registers, interpreter helpers inside cached blocks.
// The output must be the same under the JIT and the interpreter.
#include <stdio.h>
#include <stdint.h>
#include <signal.h>
#include <setjmp.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
uint64_t rc_fault(uint64_t addr);
uint64_t rc_spin(volatile int *stop);
uint64_t rc_helper(uint64_t x);
static sigjmp_buf jb;
static uint64_t fx[12]; static __uint128_t fv[5]; static uint64_t fpc;
static void on_fault(int s, siginfo_t *si, void *uc_) {
    (void)s; (void)si;
    ucontext_t *uc = uc_;
    for (int i = 0; i < 12; i++) fx[i] = uc->uc_mcontext->__ss.__x[i];
    for (int i = 0; i < 5; i++) fv[i] = uc->uc_mcontext->__ns.__v[i];
    fpc = uc->uc_mcontext->__ss.__pc - (uint64_t)rc_fault;
    siglongjmp(jb, 1);
}
static volatile int stop; static volatile long nsig, bad, inside;
static pthread_t spinner;
static void on_usr1(int s, siginfo_t *si, void *uc_) {
    (void)s; (void)si;
    ucontext_t *uc = uc_;
    uint64_t pc = uc->uc_mcontext->__ss.__pc;
    nsig++;
    if (pc < (uint64_t)rc_spin || pc >= (uint64_t)rc_helper) return;   // not in the loop yet (or done)
    inside++;
    const uint64_t *x = uc->uc_mcontext->__ss.__x;
    __uint128_t v1 = uc->uc_mcontext->__ns.__v[1], v2 = uc->uc_mcontext->__ns.__v[2], v3 = uc->uc_mcontext->__ns.__v[3];
    __uint128_t b11 = ((__uint128_t)0x1111111111111111ull << 64) | 0x1111111111111111ull;
    if (x[1] != 0x1111 || x[2] != 0x22220000ull || x[3] != 0x333300000000ull || x[4] != ~0x4444ull || x[5] != 0x5555 || x[6] != 0x6666) bad++;
    else if (v1 != b11 || v2 != 2 * b11 || v3 != 3 * b11) bad++;
}
static volatile int started;
static void *spin(void *p) { (void)p; started = 1; rc_spin(&stop); return NULL; }
static jmp_buf ljb;
static __attribute__((noinline)) void maybe_jump(long i, long k) { if (i == k) longjmp(ljb, (int)i); }
int main(void) {
    // 1. faults with dirty cached registers
    uint8_t *m = mmap(0, 32768, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    mprotect(m + 16384, 16384, PROT_NONE);
    *(uint64_t *)m = 1000;
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = on_fault; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0); sigaction(SIGBUS, &sa, 0);
    for (int rep = 0; rep < 40; rep++) {
        uint64_t addr = (rep & 1) ? (uint64_t)m + 16384 : (uint64_t)m;
        if (!sigsetjmp(jb, 1)) { uint64_t r = rc_fault(addr); if (rep >= 38) printf("fault rep %d: no fault, %llx\n", rep, (unsigned long long)r); }
        else if (rep >= 38) {
            printf("fault rep %d: pc=+%llx", rep, (unsigned long long)fpc);
            for (int i = 1; i < 10; i++) printf(" x%d=%llx", i, (unsigned long long)fx[i]);
            for (int i = 1; i < 5; i++) printf(" v%d=%016llx%016llx", i, (unsigned long long)(fv[i] >> 64), (unsigned long long)fv[i]);
            printf("\n");
        }
    }
    // 2. asynchronous signals inspecting cached registers
    sa.sa_sigaction = on_usr1; sigaction(SIGUSR1, &sa, 0);
    pthread_create(&spinner, 0, spin, 0);
    while (!started) usleep(1000);   // (a signal while a new thread sets up its thread-local storage is not this test's business)
    usleep(2000);
    for (int i = 0; i < 400; i++) { pthread_kill(spinner, SIGUSR1); usleep(200); }
    stop = 1; pthread_join(spinner, 0);
    printf("spin: %s, %s\n", bad ? "BAD REGISTERS" : "registers ok", inside > 0 ? "signals seen in the loop" : "no signal in the loop");
    // 3. longjmp out of a loop with cached registers
    for (long k = 5; k < 2000; k += 397) {
        volatile long acc = 0; long a = 1, b = 2, c = 3;
        int r = setjmp(ljb);
        if (!r) for (long i = 0; i < 3000; i++) { a += b ^ i; b = b * 3 + c; c ^= a; acc = a + b + c; maybe_jump(i, k); }
        printf("longjmp k=%ld r=%d acc=%lx\n", k, r, (long)acc);
    }
    // 4. interpreter helpers in the middle of cached blocks
    uint64_t h = 0;
    for (int i = 0; i < 50; i++) h = h * 31 + rc_helper(h + (uint64_t)i * 0x9e3779b97f4a7c15ull);
    printf("helpers: %llx\n", (unsigned long long)h);
    return 0;
}
