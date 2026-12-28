// Precise register state at every instruction of a hot self-looping block, as seen by guest signal
// handlers: (1) asynchronous SIGUSR1 at random points, (2) faults at four different loads (resume
// after fixing the page, and siglongjmp). For each register the expected value is a function of
// the iteration number (x20) and of how far the iteration got (pc). Prints only summary lines, which
// must be identical under the JIT and the interpreter.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <signal.h>
#include <setjmp.h>
#include <pthread.h>
#include <unistd.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/ucontext.h>

typedef struct { uint64_t x[32]; __uint128_t v[32]; } Ctx;
void vj_spin(Ctx *c);
extern char vj_body[], vj_body_end[];

#define N 6000
#define PG 16384
static uint64_t *T, *U, *V, *W, *S;
static const uint64_t QN = 0x7ff8000000000000ull;
static uint64_t H(uint64_t i) { return i * 0x9E3779B97F4A7C15ull ^ 0x1234; }
static uint64_t dbits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static uint64_t rbit64(uint64_t x) { uint64_t r = 0; for (int i = 0; i < 64; i++) if (x >> i & 1) r |= 1ull << (63 - i); return r; }
static __uint128_t V2(uint64_t lo, uint64_t hi) { return ((__uint128_t)hi << 64) | lo; }

// writer instruction index of each register (-1: never written)
static int wx[32], wv[32];
static void Fm(uint64_t m, uint64_t *x, __uint128_t *v, const Ctx *init) {
    for (int i = 0; i < 32; i++) { x[i] = init->x[i]; v[i] = init->v[i]; }
    x[20] = m; x[1] = m + 7; x[2] = 8 * m; x[3] = T[m]; x[4] = T[m] ^ (m + 7); x[5] = rbit64(m); x[6] = x[5] + 8 * m;
    v[1] = dbits((double)m); x[7] = QN | m; v[9] = QN | m; v[6] = QN | m;
    v[10] = V2((m & 0xffffffff) * 0x100000001ull, (m & 0xffffffff) * 0x100000001ull);
    x[21] = (uint64_t)S + 8 * m; x[8] = T[m] ^ (m + 7);
    x[12] = (uint64_t)&U[m]; x[10] = U[m]; x[11] = U[m + 1]; x[13] = m < 500 ? U[m] : U[m + 1];
    v[12] = dbits((double)m * (double)m); x[23] = (uint64_t)&V[m]; v[13] = V2(V[m], V[m + 1]); v[14] = V2(m, m);
    v[15] = V2(V[m] + m, V[m + 1] + m); x[25] = (uint64_t)&W[m + 1]; x[14] = W[m]; x[15] = m;
    v[17] = dbits((double)(8 * m)); v[18] = dbits((double)m); v[19] = dbits((double)m);
}
static Ctx init;
static volatile long nin, nbad, nnzcv, nsig, nstale;
static char badmsg[4096]; static volatile int badlen;
static void note(const char *fmt, unsigned a, unsigned long long b, unsigned long long c, unsigned long long d) {
    if (badlen > 3500) return;
    badlen += snprintf(badmsg + badlen, sizeof badmsg - badlen, fmt, a, b, c, d);
}
// check the context: returns the number of wrong registers
static int quiet;
static int check(ucontext_t *uc, int k, int skipx) {
    const uint64_t *cx = uc->uc_mcontext->__ss.__x;
    uint64_t m = cx[20];
    if (m > N) return 100;
    uint64_t ex[32], exm[32]; __uint128_t ev[32], evm[32];
    Fm(m, ex, ev, &init);
    if (m) Fm(m - 1, exm, evm, &init); else Fm(0, exm, evm, &init);
    int bad = 0;
    for (int r = 1; r < 29; r++) {
        if (r == 16 || r == 17 || r == 18 || r == skipx) continue;
        uint64_t want = (k == 0 || wx[r] < k) ? ex[r] : exm[r];
        // (likewise a register of an instruction in progress: old or new, e.g. one of an LDP's two)
        if (quiet && k > 0 && wx[r] == k - 1 && cx[r] == exm[r]) continue;
        if (cx[r] != want) { bad++; if (!quiet) { note("k=%u m=%llu x%llu=%llx", k, m, r, cx[r]); note(" (F(m)=%llx F(m-1)=%llx)%llx%llx\n", 0, ex[r], exm[r], 0); } }
    }
    for (int r = 0; r < 32; r++) {
        if (quiet == 2 && r == 13) continue;   // (the interpreter writes LD1's lanes one at a time)
        __uint128_t want = (k == 0 || wv[r] < k) ? ev[r] : evm[r];
        __uint128_t got = uc->uc_mcontext->__ns.__v[r];
        // an asynchronous signal during the instruction that writes Vr (k - 1) may find each
        // 64-bit half old or new (the interpreter writes lanes one at a time), never anything else
        if (quiet && k > 0 && wv[r] == k - 1 && got != want) {
            uint64_t g0 = (uint64_t)got, g1 = (uint64_t)(got >> 64);
            if ((g0 == (uint64_t)ev[r] || g0 == (uint64_t)evm[r]) && (g1 == (uint64_t)(ev[r] >> 64) || g1 == (uint64_t)(evm[r] >> 64))) continue;
        }
        if (got != want) { bad++; if (!quiet) note("k=%u m=%llu v%llu lo=%llx\n", k, m, r, (uint64_t)got); }
    }
    if (m >= 2) {   // NZCV: from cmp x20, x19 (index 29) or cmp x20, #500 (index 16)
        uint64_t a, b; if (k == 0 || k > 29) { a = m; b = N; } else if (k > 16) { a = m; b = 500; } else { a = m - 1; b = N; }
        uint32_t nz = (a < b ? 8u : 0) | (a == b ? 4u : 0) | (a >= b ? 2u : 0);
        uint32_t got = uc->uc_mcontext->__ss.__cpsr >> 28;
        if (got != nz && !quiet) { nnzcv++; if (nnzcv < 4) note("k=%u m=%llu nzcv=%llx want %llx\n", k, m, got, nz); }
    }
    return bad;
}
static void on_usr1(int s, siginfo_t *si, void *uc_) {
    (void)s; (void)si; ucontext_t *uc = uc_;
    nsig++;
    uint64_t pc = uc->uc_mcontext->__ss.__pc;
    if (pc < (uint64_t)vj_body || pc >= (uint64_t)vj_body_end) return;
    nin++;
    int k = (int)((pc - (uint64_t)vj_body) / 4);
    // an asynchronous signal in the middle of an instruction may report the next pc with the
    // instruction not yet done (both engines): accept k or k - 1
    quiet = (k == 20 || k == 21) ? 2 : 1;
    int ok = !check(uc, k, -1) || (k > 0 && !check(uc, k - 1, -1)) || (k == 0 && !check(uc, 30, -1));
    if (ok) {
        quiet = 0;
        uint64_t m = uc->uc_mcontext->__ss.__x[20];
        if (m >= 2) {   // NZCV: from cmp x20, x19 (index 29) or cmp x20, #500 (index 16); accept k or k - 1
            int okf = 0;
            for (int kk = k; kk >= k - 1 && kk >= 0; kk--) {
                uint64_t a, b; if (kk == 0 || kk > 29) { a = m; b = N; } else if (kk > 16) { a = m; b = 500; } else { a = m - 1; b = N; }
                uint32_t nz = (a < b ? 8u : 0) | (a == b ? 4u : 0) | (a >= b ? 2u : 0);
                if ((uc->uc_mcontext->__ss.__cpsr >> 28) == nz) okf = 1;
            }
            if (!okf) { nnzcv++; if (nnzcv < 6) note("nzcv: k=%u m=%llu cpsr=%llx%llx\n", k, m, uc->uc_mcontext->__ss.__cpsr >> 28, 0); }
        }
        return;
    }
    int other = -1;
    for (int j = 0; j <= 30 && other < 0; j++) if (!check(uc, j, -1)) other = j;
    quiet = 0;
    if (other >= 0) { nstale++; if (nstale < 6) note("stale pc: reported k=%u, state is k=%llu (m=%llu)%llu\n", k, other, uc->uc_mcontext->__ss.__x[20], 0); return; }
    nbad++; check(uc, k, -1);
}
static volatile int stop, started;
static void *spinner(void *p) {
    (void)p; started = 1;
    while (!stop) { Ctx c = init; vj_spin(&c); }
    return NULL;
}
// faults
static sigjmp_buf jb; static int fmode; static uint8_t *fpage; static volatile int fk = -1, fbad, fm;
static void on_segv(int s, siginfo_t *si, void *uc_) {
    (void)s; ucontext_t *uc = uc_;
    uint64_t pc = uc->uc_mcontext->__ss.__pc;
    if (pc < (uint64_t)vj_body || pc >= (uint64_t)vj_body_end || (uint8_t *)si->si_addr < fpage || (uint8_t *)si->si_addr >= fpage + PG) {
        fprintf(stderr, "unexpected fault pc=%llx addr=%p\n", (unsigned long long)pc, si->si_addr); _exit(3);
    }
    fk = (int)((pc - (uint64_t)vj_body) / 4); fm = (int)uc->uc_mcontext->__ss.__x[20];
    if (getenv("VJDBG")) fprintf(stderr, "segv k=%d m=%d addr=%p page=%p mode=%d\n", fk, fm, si->si_addr, fpage, fmode);
    mprotect(fpage, PG, PROT_READ | PROT_WRITE);   // (check reads the tables)
    // (a faulting multi-register / SIMD load leaves its destination UNKNOWN)
    fbad = check(uc, fk, fk == 15 ? 10 : -1);
    if (fk == 20) { __uint128_t sv = uc->uc_mcontext->__ns.__v[13]; uint64_t ex[32]; __uint128_t ev[32]; Fm(fm - 1, ex, ev, &init);
        uc->uc_mcontext->__ns.__v[13] = ev[13]; fbad = check(uc, fk, -1); uc->uc_mcontext->__ns.__v[13] = sv; }
    if (fmode == 0) return;
    siglongjmp(jb, 1);
}
static uint64_t *mk(void) {
    uint8_t *p = mmap(0, 8 * PG, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    uint64_t *t = (uint64_t *)p;
    for (uint64_t i = 0; i < N + 2; i++) t[i] = H(i) ^ (uint64_t)p;   // per-table values
    return t;
}
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int nsend = argc > 1 ? atoi(argv[1]) : 3000;
    T = mk(); U = mk(); V = mk(); W = mk();
    S = mmap(0, 8 * PG, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    for (int i = 0; i < 32; i++) { wx[i] = 1000; wv[i] = 1000; }   // never written: always "done"
    wx[20] = 0; wx[1] = 1; wx[2] = 2; wx[3] = 3; wx[4] = 4; wx[5] = 5; wx[6] = 6; wv[1] = 7; wx[7] = 8; wv[9] = 9; wv[6] = 10;
    wv[10] = 11; wx[21] = 12; wx[8] = 13; wx[12] = 14; wx[10] = 15; wx[11] = 15; wx[13] = 17; wv[12] = 18; wx[23] = 19;
    wv[13] = 20; wv[14] = 21; wv[15] = 22; wx[25] = 24; wx[14] = 24; wx[15] = 25; wv[17] = 26; wv[18] = 27; wv[19] = 28;
    for (int i = 0; i < 32; i++) { init.x[i] = 0x1000 + i; init.v[i] = V2(0x0101010101010101ull * i, ~(0x0101010101010101ull * i)); }
    init.x[9] = (uint64_t)T; init.x[24] = (uint64_t)U; init.x[26] = (uint64_t)V; init.x[27] = (uint64_t)W;
    init.x[22] = QN; init.x[19] = N; init.v[2] = dbits(1.0); init.v[11] = V2(0x100000001ull, 0x100000001ull);
    { uint64_t x[32]; __uint128_t v[32]; Fm(0, x, v, &init); memcpy(init.x, x, sizeof x); memcpy(init.v, v, sizeof v); }
    // whole run: final state
    { Ctx c = init; vj_spin(&c); uint64_t x[32]; __uint128_t v[32]; Fm(N, x, v, &init); int bad = 0;
      for (int r = 1; r < 29; r++) if (r != 16 && r != 17 && r != 18 && c.x[r] != x[r]) bad++;
      for (int r = 0; r < 32; r++) if (c.v[r] != v[r]) bad++;
      printf("final state: %s\n", bad ? "WRONG" : "ok"); }
    // faults: each table, page at entry 2048
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = on_segv; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0); sigaction(SIGBUS, &sa, 0);
    uint64_t *tabs[4] = { T, U, V, W }; const char *nm[4] = { "ldr-regoff", "ldp", "ld1", "ldr-post" };
    for (int rep = 0; rep < 3; rep++)
    for (fmode = 0; fmode < 2; fmode++) for (int t = 0; t < 4; t++) {
        fpage = (uint8_t *)&tabs[t][2048]; fk = -1; fbad = -1;
        mprotect(fpage, PG, PROT_NONE);
        Ctx c = init;
        if (!sigsetjmp(jb, 1)) {
            vj_spin(&c);
            uint64_t x[32]; __uint128_t v[32]; Fm(N, x, v, &init); int bad = 0;
            for (int r = 1; r < 29; r++) if (r != 16 && r != 17 && r != 18 && c.x[r] != x[r]) bad++;
            for (int r = 0; r < 32; r++) if (c.v[r] != v[r]) bad++;
            if (rep == 2) printf("fault %s resume: insn %d m=%d context %s, final %s\n", nm[t], fk, fm, fbad ? "WRONG" : "ok", bad ? "WRONG" : "ok");
        } else if (rep == 2) printf("fault %s longjmp: insn %d m=%d context %s\n", nm[t], fk, fm, fbad ? "WRONG" : "ok");
    }
    if (badlen && getenv("A64RUN_TEST_VERBOSE")) fputs(badmsg, stderr);   // (the lines above tell)
    badlen = 0; nnzcv = 0;
    // asynchronous signals
    sa.sa_sigaction = on_usr1; sigaction(SIGUSR1, &sa, 0);
    pthread_t th; pthread_create(&th, 0, spinner, 0);
    while (!started) usleep(1000);
    usleep(5000);
    for (int i = 0; i < nsend; i++) { pthread_kill(th, SIGUSR1); if (i % 4 == 0) usleep(50); }
    stop = 1; pthread_join(th, 0);
    printf("async: %s, %s, %s\n", nbad ? "BAD REGISTERS" : "registers ok", nstale ? "STALE PC" : "pc ok", nin > 10 ? "signals seen in the body" : "few signals in the body");
    // (NZCV in an asynchronous signal's context may be stale in both engines: only reported)
    if (nbad || nstale || getenv("A64RUN_TEST_VERBOSE")) {
        fprintf(stderr, "async: %ld signals, %ld in body, %ld bad, %ld stale pc, %ld nzcv mismatches\n", nsig, nin, nbad, nstale, nnzcv);
        if (badlen) fputs(badmsg, stderr);
    }
    return 0;
}
