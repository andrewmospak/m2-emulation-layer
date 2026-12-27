// System-level checks for the JIT (each subtest prints "ok <name>" or "FAIL <name> ...").
//   systest [name...]   names: segv longjmpcb nest alarm altstack atomics
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/ucontext.h>
#include <unistd.h>

static int g_fail;
#define CHECK(name, cond, ...) do { if (cond) printf("ok   %s\n", name); else { g_fail++; printf("FAIL %s: ", name); printf(__VA_ARGS__); printf("\n"); } fflush(stdout); } while (0)

// ---- segv: guest SIGSEGV handler gets the faulting pc, recovers with siglongjmp (1000 times)
static sigjmp_buf g_jb;
static volatile uint64_t g_fault_pc, g_fault_addr;
extern char fault_insn[];
static void on_segv(int sig, siginfo_t *si, void *ucv) {
    (void)sig;
    ucontext_t *uc = ucv;
    g_fault_pc = uc->uc_mcontext->__ss.__pc;
    g_fault_addr = (uint64_t)si->si_addr;
    siglongjmp(g_jb, 1);
}
__attribute__((noinline)) static long hot_then_fault(volatile long *p, long n) {
    long s = 0;
    for (long i = 0; i < n; i++) s += i ^ (s >> 3);
    long v;
    __asm__ volatile(".globl _fault_insn\n_fault_insn: ldr %0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return s + v;
}
static void t_segv(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_segv; sa.sa_flags = SA_SIGINFO; sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL);
    int got = 0, pcok = 0, addrok = 0;
    for (int i = 0; i < 1000; i++) {
        if (sigsetjmp(g_jb, 1) == 0) {
            hot_then_fault((volatile long *)(uintptr_t)(0x10 + 8 * (i % 7)), 1000);
        } else {
            got++;
            if (g_fault_pc == (uint64_t)fault_insn) pcok++;
            if (g_fault_addr == (uint64_t)(0x10 + 8 * (i % 7))) addrok++;
        }
    }
    signal(SIGSEGV, SIG_DFL); signal(SIGBUS, SIG_DFL);
    CHECK("segv", got == 1000 && pcok == 1000 && addrok == 1000, "recovered %d, pc ok %d (last %llx want %llx), addr ok %d",
          got, pcok, (unsigned long long)g_fault_pc, (unsigned long long)(uintptr_t)fault_insn, addrok);
}

// ---- longjmpcb: longjmp out of a qsort comparator, 2000 times
static jmp_buf g_cbjb; static int g_cbn;
static int cmp_jump(const void *a, const void *b) { (void)a; (void)b; if (++g_cbn > 3) longjmp(g_cbjb, 7); return 0; }
static void t_longjmpcb(void) {
    int arr[64]; for (int i = 0; i < 64; i++) arr[i] = 64 - i;
    int ok = 0;
    for (int i = 0; i < 2000; i++) {
        g_cbn = 0;
        int r = setjmp(g_cbjb);
        if (r == 0) qsort(arr, 64, sizeof arr[0], cmp_jump);
        else if (r == 7) ok++;
    }
    CHECK("longjmpcb", ok == 2000, "only %d longjmps landed", ok);
}

// ---- nest: callbacks nested 100 deep (a comparator that sorts again)
static int g_depth, g_maxdepth;
static int cmp_nest(const void *a, const void *b) {
    if (g_depth < 100) { g_depth++; if (g_depth > g_maxdepth) g_maxdepth = g_depth; int t[2] = { 2, 1 }; qsort(t, 2, sizeof t[0], cmp_nest); g_depth--; }
    return *(const int *)a - *(const int *)b;
}
static void t_nest(void) {
    int t[2] = { 2, 1 };
    qsort(t, 2, sizeof t[0], cmp_nest);
    CHECK("nest", g_maxdepth == 100 && t[0] == 1, "max depth %d", g_maxdepth);
}

// ---- alarm: SIGALRM (setitimer, 1 ms) must interrupt a tight translated loop and be delivered
static volatile sig_atomic_t g_ticks;
static void on_alrm(int s) { (void)s; g_ticks++; }
static void t_alarm(void) {
    signal(SIGALRM, on_alrm);
    struct itimerval it = { { 0, 1000 }, { 0, 1000 } };
    setitimer(ITIMER_REAL, &it, NULL);
    while (g_ticks < 200) { }                                  // a self-loop block
    long spins = 0; uint64_t x = 1;
    int start = g_ticks;
    while (g_ticks < start + 100) { x = x * 6364136223846793005ull + 1; spins++; }  // longer loop body
    struct itimerval off = { { 0, 0 }, { 0, 0 } };
    setitimer(ITIMER_REAL, &off, NULL);
    signal(SIGALRM, SIG_DFL);
    CHECK("alarm", g_ticks >= 300, "ticks %d spins %ld (%llx)", (int)g_ticks, spins, (unsigned long long)x);
}

// ---- altstack: SA_ONSTACK handler on 4 threads runs on that thread's alternate stack (Go-like)
#define NT 4
static __thread char *t_alt; static __thread size_t t_altsz;
static __thread volatile int t_onalt, t_offalt, t_hits;
static volatile int g_go;
static void on_usr2(int s) {
    (void)s; char probe;
    if (&probe >= t_alt && &probe < t_alt + t_altsz) t_onalt++; else t_offalt++;
    t_hits++;
}
typedef struct { pthread_t th; int onalt, offalt; volatile int ready, done; uint64_t sum; } AltT;
static void *alt_thread(void *arg) {
    AltT *a = arg;
    t_altsz = 64 * 1024; t_alt = malloc(t_altsz);
    stack_t ss = { .ss_sp = t_alt, .ss_size = t_altsz, .ss_flags = 0 };
    sigaltstack(&ss, NULL);
    a->ready = 1;
    uint64_t s = 0;
    while (t_hits < 500) s = s * 31 + (uint64_t)t_hits;     // hot loop until 500 signals arrived
    a->sum = s;
    a->onalt = t_onalt; a->offalt = t_offalt;
    ss.ss_flags = SS_DISABLE; sigaltstack(&ss, NULL);
    a->done = 1;
    return NULL;
}
static void t_altstack(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_usr2; sa.sa_flags = SA_ONSTACK | SA_RESTART; sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR2, &sa, NULL);
    AltT t[NT]; memset(t, 0, sizeof t);
    for (int i = 0; i < NT; i++) pthread_create(&t[i].th, NULL, alt_thread, &t[i]);
    for (int i = 0; i < NT; i++) while (!t[i].ready) usleep(100);
    int alive = NT;
    while (alive) {
        alive = 0;
        for (int i = 0; i < NT; i++) if (!t[i].done) { alive++; pthread_kill(t[i].th, SIGUSR2); }
        usleep(50);
    }
    int on = 0, off = 0;
    for (int i = 0; i < NT; i++) { pthread_join(t[i].th, NULL); on += t[i].onalt; off += t[i].offalt; }
    signal(SIGUSR2, SIG_DFL);
    CHECK("altstack", on >= NT * 500 && off == 0, "on alt %d, off alt %d", on, off);
}

// ---- atomics: 8 threads, CAS loops / fetch_add / exchange-lock under contention
#define AT 8
#define AN 200000
static volatile long g_cnt, g_cas, g_lockcnt; static volatile int g_spin; static volatile unsigned char g_b; static volatile short g_h;
static void *atom_thread(void *arg) {
    (void)arg;
    for (int i = 0; i < AN; i++) {
        __atomic_fetch_add(&g_cnt, 1, __ATOMIC_SEQ_CST);
        long o = g_cas; while (!__atomic_compare_exchange_n(&g_cas, &o, o + 2, 1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) { }
        while (__atomic_exchange_n(&g_spin, 1, __ATOMIC_ACQUIRE)) { }
        g_lockcnt++;
        __atomic_store_n(&g_spin, 0, __ATOMIC_RELEASE);
        __atomic_fetch_add(&g_b, 1, __ATOMIC_RELAXED);
        __atomic_fetch_sub(&g_h, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}
static void t_atomics(void) {
    pthread_t t[AT];
    for (int i = 0; i < AT; i++) pthread_create(&t[i], NULL, atom_thread, NULL);
    for (int i = 0; i < AT; i++) pthread_join(t[i], NULL);
    long n = (long)AT * AN;
    CHECK("atomics", g_cnt == n && g_cas == 2 * n && g_lockcnt == n && g_b == (unsigned char)n && g_h == (short)-n,
          "cnt %ld cas %ld lock %ld b %d h %d (want %ld)", g_cnt, g_cas, g_lockcnt, g_b, g_h, n);
}

int main(int argc, char **argv) {
    struct { const char *n; void (*f)(void); } T[] = {
        { "segv", t_segv }, { "longjmpcb", t_longjmpcb }, { "nest", t_nest }, { "alarm", t_alarm },
        { "altstack", t_altstack }, { "atomics", t_atomics },
    };
    for (unsigned i = 0; i < sizeof T / sizeof T[0]; i++) {
        int want = argc < 2;
        for (int k = 1; k < argc; k++) if (!strcmp(argv[k], T[i].n)) want = 1;
        if (want) T[i].f();
    }
    return g_fail != 0;
}
