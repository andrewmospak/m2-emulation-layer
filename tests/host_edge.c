// Edge cases of the guest -> host call path (bridge.c bridge_host_call / host_call_generic):
//  1. A call down the generic path (a host function with no signature) with an argument on the
//     arm64 stack, made from assembly that uses x29 as a scratch register holding sp. The
//     generic path bounds its copy of the guest stack by x29 only when x29 addresses a frame
//     record; here it does not, and the 9th argument must still arrive.
//  2. Threads that make their first counted host calls at the same moment. tests/run.sh also
//     runs this program with A64RUN_HOST_STATS=1, where those calls are counted: the counting
//     table must be in place before any thread can see the switch on.
// Exit status is the number of failures.
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fails;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// vDSP_mmulD(A, IA, B, IB, C, IC, M, N, P): 9 arguments, P on the stack. No signature entry, so
// it takes the generic path.
typedef void (*mmul_t)(const double *, long, const double *, long, double *, long, unsigned long, unsigned long, unsigned long);
static double A[4] = {1, 2, 3, 4}, B[4] = {5, 6, 7, 8}, C[4];
mmul_t g_mmul;

__attribute__((naked, noinline)) static void call_x29_scratch(void) {
    __asm__ volatile(
        "stp x29, x30, [sp, #-32]!\n"
        "sub sp, sp, #16\n"
        "mov x9, #2\n str x9, [sp]\n"            // 9th argument (P) on the stack
        "str xzr, [sp, #8]\n"
        "adrp x0, _A@PAGE\n add x0, x0, _A@PAGEOFF\n mov x1, #1\n"
        "adrp x2, _B@PAGE\n add x2, x2, _B@PAGEOFF\n mov x3, #1\n"
        "adrp x4, _C@PAGE\n add x4, x4, _C@PAGEOFF\n mov x5, #1\n"
        "mov x6, #2\n mov x7, #2\n"
        "adrp x16, _g_mmul@PAGE\n ldr x16, [x16, _g_mmul@PAGEOFF]\n"
        "mov x29, sp\n"                           // x29 used as scratch: equals sp
        "blr x16\n"
        "add sp, sp, #16\n"
        "ldp x29, x30, [sp], #32\n ret\n");
}

static void x29_scratch(void) {
    void *acc = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY);
    g_mmul = acc ? (mmul_t)dlsym(acc, "vDSP_mmulD") : NULL;
    CHECK(g_mmul != NULL, "dlsym vDSP_mmulD");
    if (!g_mmul) return;
    for (int i = 0; i < 300; i++) {      // cold and hot (JIT host thunk) calls
        memset(C, 0, sizeof C);
        g_mmul(A, 1, B, 1, C, 1, 2, 2, 2);
        CHECK(C[0] == 19 && C[1] == 22 && C[2] == 43 && C[3] == 50, "normal call %g %g %g %g", C[0], C[1], C[2], C[3]);
        memset(C, 0, sizeof C);
        call_x29_scratch();
        CHECK(C[0] == 19 && C[1] == 22 && C[2] == 43 && C[3] == 50, "x29 scratch call %g %g %g %g", C[0], C[1], C[2], C[3]);
        if (fails) break;
    }
}

// The threads spin (no host calls) until all are up, then make host calls of every path.
#define NT 8
static volatile int g_go, g_up;
static void *worker(void *arg) {
    __atomic_add_fetch(&g_up, 1, __ATOMIC_SEQ_CST);
    while (!__atomic_load_n(&g_go, __ATOMIC_ACQUIRE)) { }
    long bad = 0;
    for (int i = 0; i < 2000; i++) {
        void *p = i % 200 ? (void *)1 : dlsym(RTLD_DEFAULT, "strlen");   // special (dlsym is slow)
        char buf[32]; snprintf(buf, sizeof buf, "%d", i);     // signature (variadic)
        if (!p || strlen(buf) == 0) bad++;
        double c[4]; double a[4] = {1, 2, 3, 4}, b[4] = {5, 6, 7, 8};
        if (g_mmul) { g_mmul(a, 1, b, 1, c, 1, 2, 2, 2); if (c[0] != 19 || c[3] != 50) bad++; }   // generic
    }
    return (void *)bad;
}

static void threads(void) {
    for (int round = 0; round < 3; round++) {
        pthread_t t[NT];
        g_go = 0; g_up = 0;
        for (long i = 0; i < NT; i++) pthread_create(&t[i], NULL, worker, NULL);
        while (__atomic_load_n(&g_up, __ATOMIC_SEQ_CST) < NT) { }
        __atomic_store_n(&g_go, 1, __ATOMIC_RELEASE);
        for (int i = 0; i < NT; i++) { void *r; pthread_join(t[i], &r); CHECK(r == NULL, "thread %d: %ld bad", i, (long)r); }
    }
}

int main(void) {
    threads();          // first, so the threads make some of the first counted calls
    x29_scratch();
    threads();
    printf("host_edge: %d failures\n", fails);
    return fails;
}
