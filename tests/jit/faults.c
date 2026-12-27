#include <stdio.h>
#include <stdint.h>
#include <signal.h>
#include <setjmp.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
typedef uint64_t (*fn)(uint64_t);
#define L(X) X(f_ldr) X(f_ldrb) X(f_ldrsw) X(f_str_post) X(f_str_pre) X(f_ldr_post) X(f_ldp) X(f_ldp_pre) X(f_stp) X(f_stp_post) X(f_ldpsw) X(f_ldr_reg) X(f_ldr_q) X(f_ldp_q) X(f_str_q_post) X(f_ldar) X(f_stlr) X(f_ldadd) X(f_swp) X(f_ldset) X(f_cas) X(f_ldxr) X(f_ld1) X(f_ldapr) X(f_strb_reg) X(f_hot)
#define DECL(n) uint64_t n(uint64_t);
L(DECL)
#define ENT(n) { #n, n },
static struct { const char *name; fn f; } tab[] = { L(ENT) };
static sigjmp_buf jb;
static uint64_t r_pc, r_x[10], r_far; static uint64_t r_v1;
static void h(int s, siginfo_t *si, void *uc_) {
    (void)s;
    ucontext_t *uc = uc_;
    r_pc = uc->uc_mcontext->__ss.__pc; r_far = (uint64_t)si->si_addr;
    for (int i = 0; i < 10; i++) r_x[i] = uc->uc_mcontext->__ss.__x[i];
    memcpy(&r_v1, &uc->uc_mcontext->__ns.__v[1], 8);
    siglongjmp(jb, 1);
}
int main(void) {
    uint8_t *m = mmap(0, 3 * 16384, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    mprotect(m + 16384, 16384, PROT_NONE);
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = h; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0); sigaction(SIGBUS, &sa, 0);
    uint64_t base = (uint64_t)m;
    uint64_t addrs[] = { base + 16384 + 64, base + 16384 - 8, base + 16384 - 4, base + 16384, base + 100 };
    for (unsigned i = 0; i < sizeof tab / sizeof tab[0]; i++)
        for (unsigned k = 0; k < 5; k++)
            for (int rep = 0; rep < 30; rep++) {
                r_pc = 0;
                if (!sigsetjmp(jb, 1)) { uint64_t r = tab[i].f(addrs[k]); if (rep == 29) printf("%-12s a%u ok %llx\n", tab[i].name, k, (unsigned long long)r); }
                else if (rep == 29) {
                    printf("%-12s a%u pc=+%llx far=%llx x1=%llx x2=%llx x3=%llx x4=%llx x5=%llx x6=%llx x9=%llx v1=%llx\n", tab[i].name, k,
                           (unsigned long long)(r_pc - (uint64_t)tab[i].f), (unsigned long long)(r_far - base),
                           (unsigned long long)r_x[1], (unsigned long long)r_x[2], (unsigned long long)r_x[3], (unsigned long long)r_x[4],
                           (unsigned long long)r_x[5], (unsigned long long)r_x[6], (unsigned long long)(r_x[9] - base), (unsigned long long)r_v1);
                }
            }
    return 0;
}
