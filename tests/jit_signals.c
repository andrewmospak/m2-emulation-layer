// Signals that arrive while hot (translated) guest code runs:
//  1. a load in a loop faults; the SIGSEGV handler must see the faulting instruction's pc
//     (a64run reports the pc of the next instruction, as its interpreter always has) and the
//     register values of that moment, then siglongjmps out.
//  2. a timer signal (SIGALRM) arrives many times during a tight loop that never leaves translated
//     code; every delivery must happen (the loop waits for them) and report a pc inside the loop
//     with the loop's registers intact.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <signal.h>
#include <setjmp.h>
#include <sys/time.h>
#include <sys/ucontext.h>

static int failures;
#define CHECK(c, ...) do { if (!(c)) { failures++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

extern char fault_insn[], spin_start[], spin_end[];

static sigjmp_buf jb;
static volatile uint64_t f_pc, f_x19, f_x9, f_addr;
static void segv(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = ucv;
    f_pc = uc->uc_mcontext->__ss.__pc;
    f_x19 = uc->uc_mcontext->__ss.__x[19];
    f_x9 = uc->uc_mcontext->__ss.__x[9];
    f_addr = (uint64_t)si->si_addr;
    siglongjmp(jb, sig);
}

static uint64_t fault_loop(const uint64_t *p, uint64_t n) {
    uint64_t r;
    __asm__ volatile(
        "mov x19, #0x1234\n"
        "mov x9, #0\n"
        "1: add x9, x9, #1\n"
        "   cmp x9, %[n]\n"
        "   b.ne 1b\n"
        "   .globl _fault_insn\n"
        "_fault_insn:\n"
        "   ldr %[r], [%[p]]\n"
        : [r] "=&r"(r) : [p] "r"(p), [n] "r"(n) : "x9", "x19", "cc", "memory");
    return r;
}

static volatile int ticks, in_loop, regs_ok;
static void alarm_handler(int sig, siginfo_t *si, void *ucv) {
    (void)sig; (void)si;
    ucontext_t *uc = ucv;
    uint64_t pc = uc->uc_mcontext->__ss.__pc;
    if (pc >= (uint64_t)spin_start && pc <= (uint64_t)spin_end) {
        in_loop++;
        if (uc->uc_mcontext->__ss.__x[20] == 0x5a5a) regs_ok++;
    }
    ticks++;
}
static uint64_t spin_until(volatile int *t, int target) {
    uint64_t iters;
    __asm__ volatile(
        "mov x20, #0x5a5a\n"
        "mov %[it], #0\n"
        "   .globl _spin_start\n"
        "_spin_start:\n"
        "1: add %[it], %[it], #1\n"
        "   ldr w10, [%[t]]\n"
        "   cmp w10, %w[target]\n"
        "   b.lt 1b\n"
        "   .globl _spin_end\n"
        "_spin_end:\n"
        : [it] "=&r"(iters) : [t] "r"(t), [target] "r"(target) : "x10", "x20", "cc", "memory");
    return iters;
}

int main(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = segv; sa.sa_flags = SA_SIGINFO; sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL);
    for (int k = 0; k < 3; k++) {
        const uint64_t *bad = (const uint64_t *)(uintptr_t)(0x10 + 0x1000 * k);
        if (!sigsetjmp(jb, 1)) { fault_loop(bad, 1000 + k); CHECK(0, "no fault"); }
        int64_t off = (int64_t)(f_pc - (uint64_t)fault_insn);
        CHECK(off == 0 || off == 4, "fault pc %+lld from the load", (long long)off);
        CHECK(f_x19 == 0x1234 && f_x9 == 1000u + k, "fault registers x19=%llx x9=%llu", (unsigned long long)f_x19, (unsigned long long)f_x9);
        CHECK(f_addr == (uint64_t)bad, "fault address %llx", (unsigned long long)f_addr);
    }

    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = alarm_handler; sa.sa_flags = SA_SIGINFO | SA_RESTART; sigemptyset(&sa.sa_mask);
    sigaction(SIGALRM, &sa, NULL);
    struct itimerval it = { { 0, 2000 }, { 0, 2000 } };
    setitimer(ITIMER_REAL, &it, NULL);
    uint64_t iters = spin_until(&ticks, 25);
    struct itimerval off = { { 0, 0 }, { 0, 0 } };
    setitimer(ITIMER_REAL, &off, NULL);
    CHECK(ticks >= 25 && iters > 0, "ticks %d", ticks);
    CHECK(in_loop > 0 && regs_ok == in_loop, "deliveries in the loop %d, with intact registers %d", in_loop, regs_ok);

    printf("%s\n", failures ? "jit_signals: FAILED" : "jit_signals: ok");
    return failures != 0;
}
