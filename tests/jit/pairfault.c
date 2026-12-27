// A load/store pair whose second half faults (next page PROT_NONE): the guest SIGSEGV handler must
// see the same registers, memory and pc under the JIT as under the interpreter. Prints the state.
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ucontext.h>

static sigjmp_buf jb;
static uint64_t seen[6];
static void on_segv(int s, siginfo_t *si, void *ucv) {
    (void)s; ucontext_t *uc = ucv;
    seen[0] = uc->uc_mcontext->__ss.__x[0]; seen[1] = uc->uc_mcontext->__ss.__x[1];
    seen[2] = uc->uc_mcontext->__ss.__x[2]; seen[3] = uc->uc_mcontext->__ss.__pc;
    seen[4] = (uint64_t)si->si_addr;
    siglongjmp(jb, 1);
}
int main(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = on_segv; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL);
    uint8_t *m = mmap(NULL, 2 * 16384, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    mprotect(m + 16384, 16384, PROT_NONE);
    uint64_t *edge = (uint64_t *)(m + 16384 - 8);
    *edge = 0x1111222233334444ull;
    for (int k = 0; k < 6; k++) {
        memset(seen, 0, sizeof seen);
        volatile uint64_t x0 = 0xaaaa, x1 = 0xbbbb, base = (uint64_t)edge;
        if (!sigsetjmp(jb, 1)) {
            for (int warm = 0; warm < 3; warm++) { }        // (a loop so the code below is in a hot function)
            switch (k) {
            case 0: __asm__ volatile("mov x0, %0\n mov x1, %1\n mov x2, %2\n ldp x0, x1, [x2]" :: "r"(x0), "r"(x1), "r"(base) : "x0", "x1", "x2", "memory"); break;
            case 1: __asm__ volatile("mov x0, %0\n mov x1, %1\n mov x2, %2\n ldp x0, x1, [x2], #16" :: "r"(x0), "r"(x1), "r"(base) : "x0", "x1", "x2", "memory"); break;
            case 2: __asm__ volatile("mov x0, %0\n mov x1, %1\n mov x2, %2\n ldp x1, x2, [x2]" :: "r"(x0), "r"(x1), "r"(base) : "x0", "x1", "x2", "memory"); break;
            case 3: __asm__ volatile("mov x0, %0\n mov x1, %1\n mov x2, %2\n stp x0, x1, [x2]" :: "r"(x0), "r"(x1), "r"(base) : "x0", "x1", "x2", "memory"); break;
            case 4: __asm__ volatile("mov x0, %0\n mov x1, %1\n mov x2, %2\n stp x0, x1, [x2, #-8]!\n stp x0, x1, [x2, #8]!" :: "r"(x0), "r"(x1), "r"(base) : "x0", "x1", "x2", "memory"); break;
            case 5: __asm__ volatile("mov x0, %0\n mov x1, %1\n mov x2, %2\n ldr q0, [x2]" :: "r"(x0), "r"(x1), "r"(base) : "x0", "x1", "x2", "v0", "memory"); break;
            }
            printf("case %d: no fault\n", k);
        } else {
            printf("case %d: x0=%llx x1=%llx x2-base=%lld pcoff=%llx addr-base=%lld mem=%llx\n", k,
                   (unsigned long long)seen[0], (unsigned long long)seen[1], (long long)(seen[2] - base),
                   (unsigned long long)(seen[3] & 0xfff), (long long)(seen[4] - base), (unsigned long long)*edge);
        }
        *edge = 0x1111222233334444ull;
    }
    return 0;
}
