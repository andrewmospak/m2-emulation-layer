// Asynchronous signals and the interrupted context, as on Darwin arm64: a handler sees the exact
// state at an instruction boundary (every register, sp, pc = the next instruction, NZCV, the V
// registers), and every change it makes to its ucontext takes effect when it returns, a new pc
// included. (.NET suspends threads for its garbage collector this way: the collector reads and
// updates the interrupted registers, and may redirect pc.) Run by make check, and again with
// A64RUN_NOJIT=1 (tests/run.sh).
//
// The loops below are written in assembly so that every expected value follows from the
// instructions alone:
//  - edit loops: x19 and x20 count iterations (add x19 first, then add x20, then add v16.2d with
//    v17 = {1, 1}); each handler run adds 1000 to x20 and to v16.d[0], 3 to fp, 5 to lr and takes 16
//    from sp. So before the k-th edit x20 = x19 + 1000k, minus 1 when pc is the `add x20` (x19 is
//    one ahead there); v16.d[0] = x19 + 1000k and v16.d[1] = x19, minus 1 when pc is the `add x20`
//    or the `add v16`; fp = 3k, lr = 5k, sp = the loop's sp - 16k; x23 holds the thread's record. At
//    the end the same holds with k = the number of edits. x15 sums x19 over the iterations (x19's
//    triangular number). Variants add loads and stores, SIMD and an FP slow path (a NaN operand),
//    instructions the JIT leaves to helpers (an exclusive pair, MRS), and chained blocks.
//  - hijack: some handler runs move pc to hijack_stub instead, which counts and branches back
//    to the interrupted pc (as a return-address hijack does): no instruction may be skipped or
//    repeated, which the counters above would show.
//  - flags: right after ADDS/SUBS/FCMP (whose result the next instruction consumes) and anywhere
//    else in the loop, NZCV must equal the flags of the last flag-setting instruction, computed
//    from the registers in the context. Another loop only reads NZCV; the handler sets it to a new
//    value each time and checks it saw the previous one.
//  - many threads with a signal storm, masks (uc_sigmask, sa_mask, nesting, an edited mask),
//    SA_NODEFER, SA_RESETHAND, siglongjmp out of a handler interrupting a hot loop, and EINTR from
//    a blocking read.
//  - regressions: FPCR (a rounding mode set by the guest, or by the handler) still applies after
//    a handler changed the context; a loop whose NZCV is never read (no precise flags anywhere)
//    still gets its signals; two signals close together leave the thread's mask as it was; async
//    signals racing with NULL-pointer faults that the SIGSEGV handler redirects (its sa_mask
//    blocks them) keep SIGSEGV deliverable and edit the loop's registers; fork with a SIGCHLD
//    handler and timers running.
#include <errno.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/ucontext.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int failures;
static volatile const char *g_section = "start";
static void *watchdog(void *a) {                 // a hang fails with the section's name
    (void)a;
    struct timespec t0, t; clock_gettime(CLOCK_MONOTONIC, &t0);
    do { sleep(5); clock_gettime(CLOCK_MONOTONIC, &t); } while (t.tv_sec - t0.tv_sec < 240);   // (signals cut sleeps short)
    printf("FAIL: hang in %s\nasync_ctx: FAILED\n", g_section); fflush(stdout); _exit(1);
}
#define CHECK(c, ...) do { if (!(c)) { failures++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

enum { M_EDIT, M_HIJACK, M_FADD, M_FSUB, M_FCMP, M_NZCV, M_NONE };
typedef struct R {
    volatile int *stop;                       // @0
    uint64_t loopsp;                          // @8   sp in the loop (set by the loop)
    uint64_t k;                               // @16  edits made
    uint64_t fails;                           // @24
    uint64_t outside;                         // @32  deliveries outside the loop
    volatile uint64_t hijacks;                // @40  hijack_stub runs
    uint64_t ret_pc;                          // @48
    uint64_t *buf;                            // @56  x13
    uint64_t o_x19, o_x20, o_sp, o_fp, o_lr;  // @64..@96
    uint64_t o_v16[2];                        // @104
    uint64_t o_x15;                           // @120
    // not used by the assembly
    int mode, variant;
    uint64_t redirects, in_loop, special, exp_nzcv;
    const char *start, *lo, *mid, *hi, *end;
    pthread_t th; volatile int ready;
    char fail_msg[160];
} R;
_Static_assert(offsetof(R, hijacks) == 40 && offsetof(R, buf) == 56 && offsetof(R, o_x19) == 64 &&
               offsetof(R, o_v16) == 104 && offsetof(R, o_x15) == 120, "layout");

// ---- the loops (x0 = R *)
#define SAVE "sub sp, sp, #128\n stp x29, x30, [sp]\n stp x19, x20, [sp, #16]\n stp x21, x22, [sp, #32]\n" \
             "stp x23, x24, [sp, #48]\n stp x25, x26, [sp, #64]\n stp x27, x28, [sp, #80]\n"
#define RESTORE "ldp x29, x30, [sp]\n ldp x19, x20, [sp, #16]\n ldp x21, x22, [sp, #32]\n ldp x23, x24, [sp, #48]\n" \
                "ldp x25, x26, [sp, #64]\n ldp x27, x28, [sp, #80]\n add sp, sp, #128\n ret\n"
#define EDIT_LOOP(N, EXTRA)                                                                           \
    ".globl _" N "\n .p2align 4\n_" N ":\n" SAVE                                                     \
    "mov x23, x0\n mov x24, sp\n str x24, [x23, #8]\n ldr x9, [x23]\n ldr x13, [x23, #56]\n"          \
    "mov x19, #0\n mov x20, #0\n mov x29, #0\n mov x30, #0\n mov x15, #0\n mov x11, #0\n"            \
    "movi v16.2d, #0\n mov x10, #1\n dup v17.2d, x10\n movi v19.2d, #0\n movi v20.2d, #0\n"           \
    "movz x10, #0x7ff8, lsl #48\n fmov d23, x10\n"                                                    \
    ".globl _" N "_start\n_" N "_start:\nL" N "_s:\n add x19, x19, #1\n"                                         \
    ".globl _" N "_lo\n_" N "_lo:\n add x20, x20, #1\n"                                               \
    ".globl _" N "_mid\n_" N "_mid:\n add v16.2d, v16.2d, v17.2d\n"                                   \
    ".globl _" N "_hi\n_" N "_hi:\n" EXTRA                                                            \
    "ldr w10, [x9]\n cbz w10, L" N "_s\n"                                                         \
    ".globl _" N "_end\n_" N "_end:\n"                                                                \
    "str x19, [x23, #64]\n str x20, [x23, #72]\n mov x10, sp\n str x10, [x23, #80]\n"                 \
    "str x29, [x23, #88]\n str x30, [x23, #96]\n str q16, [x23, #104]\n str x15, [x23, #120]\n"       \
    "mov sp, x24\n" RESTORE
__asm__(
    EDIT_LOOP("lp_plain", "add x15, x15, x19\n")
    EDIT_LOOP("lp_ldst", "str x19, [x13, #8]\n ldr x14, [x13, #8]\n add x15, x15, x14\n"
                         "stp x19, x20, [x13, #16]\n ldp x11, x12, [x13, #16]\n sub x11, x12, x11\n"
                         "ldrb w12, [x13, #8]\n strh w12, [x13, #32]\n")
    EDIT_LOOP("lp_simd", "ext v18.16b, v16.16b, v16.16b, #8\n add v19.4s, v19.4s, v17.4s\n"
                         "fadd d22, d23, d23\n"                       // NaN: the JIT's out-of-line slow path
                         "umov x14, v16.d[1]\n add x15, x15, x14\n"
                         "cnt v20.8b, v18.8b\n eor v19.16b, v19.16b, v20.16b\n")
    EDIT_LOOP("lp_helper", "1: ldaxr x12, [x13]\n add x12, x12, #1\n stlxr w14, x12, [x13]\n cbnz w14, 1b\n"
                           "mrs x14, nzcv\n crc32cx w11, w11, x19\n add x15, x15, x19\n"
                           "mrs x12, tpidrro_el0\n")
    EDIT_LOOP("lp_chain", "b 2f\n .p2align 6\n2: add x15, x15, x19\n b 3f\n .p2align 6\n3: nop\n")
    // hijack target: count, then go on at the interrupted pc (x16 is free in the loops)
    ".globl _hijack_stub\n .p2align 2\n_hijack_stub:\n"
    "ldr x16, [x23, #40]\n add x16, x16, #1\n str x16, [x23, #40]\n ldr x16, [x23, #48]\n br x16\n"
    // flags after ADDS / SUBS: x20 = a constant that makes N, Z, C and V all vary, x21 accumulates
#define FLAG_LOOP(N, OP)                                                                              \
    ".globl _" N "\n .p2align 4\n_" N ":\n" SAVE                                                     \
    "mov x23, x0\n ldr x9, [x23]\n movz x20, #0x7c15\n movk x20, #0x7f4a, lsl #16\n"                  \
    "movk x20, #0x79b9, lsl #32\n movk x20, #0x9e37, lsl #48\n mov x21, #0\n mov x19, #0\n mov x22, #0\n" \
    OP " x21, x21, x20\n"                                                                            \
    ".globl _" N "_start\n_" N "_start:\nL" N "_s:\n" OP " x21, x21, x20\n"                                     \
    ".globl _" N "_lo\n_" N "_lo:\n csinc x22, x22, x22, cs\n"                                       \
    "add x19, x19, #1\n ldr w10, [x9]\n cbz w10, L" N "_s\n"                                       \
    ".globl _" N "_end\n_" N "_end:\n str x19, [x23, #64]\n str x21, [x23, #72]\n" RESTORE
    FLAG_LOOP("lp_adds", "adds")
    FLAG_LOOP("lp_subs", "subs")
    // flags after FCMP: d16 counts up by 1.0 past d17 = 3000.5
    ".globl _lp_fcmp\n .p2align 4\n_lp_fcmp:\n" SAVE
    "mov x23, x0\n ldr x9, [x23]\n mov x19, #0\n mov x22, #0\n fmov d18, #1.0\n movi d16, #0\n"
    "mov x10, #3000\n scvtf d17, x10\n fmov d19, #0.5\n fadd d17, d17, d19\n fcmp d16, d17\n"
    ".globl _lp_fcmp_start\n_lp_fcmp_start:\nLfc_s:\n fadd d16, d16, d18\n"
    ".globl _lp_fcmp_lo\n_lp_fcmp_lo:\n fcmp d16, d17\n"
    ".globl _lp_fcmp_mid\n_lp_fcmp_mid:\n csinc x22, x22, x22, mi\n add x19, x19, #1\n"
    "ldr w10, [x9]\n cbz w10, Lfc_s\n"
    ".globl _lp_fcmp_end\n_lp_fcmp_end:\n str x19, [x23, #64]\n" RESTORE
    // NZCV only read in the loop (the handler sets it)
    ".globl _lp_nzcv\n .p2align 4\n_lp_nzcv:\n" SAVE
    "mov x23, x0\n ldr x9, [x23]\n mov x19, #0\n mov x21, #0\n mov x22, #0\n msr nzcv, xzr\n"
    ".globl _lp_nzcv_start\n_lp_nzcv_start:\nLnz_s:\n csinc x22, x22, x22, eq\n csinc x21, x21, x21, cs\n"
    "add x19, x19, #1\n ldr w10, [x9]\n cbz w10, Lnz_s\n"
    ".globl _lp_nzcv_end\n_lp_nzcv_end:\n mrs x10, nzcv\n str x10, [x23, #72]\n str x19, [x23, #64]\n" RESTORE
);
#define DECL(N) extern void N(R *); extern char N##_start[], N##_lo[], N##_mid[], N##_hi[], N##_end[];
DECL(lp_plain) DECL(lp_ldst) DECL(lp_simd) DECL(lp_helper) DECL(lp_chain)
extern void lp_adds(R *), lp_subs(R *), lp_fcmp(R *), lp_nzcv(R *);
extern char lp_adds_start[], lp_adds_lo[], lp_adds_end[], lp_subs_start[], lp_subs_lo[], lp_subs_end[];
extern char lp_fcmp_start[], lp_fcmp_lo[], lp_fcmp_mid[], lp_fcmp_end[], lp_nzcv_start[], lp_nzcv_end[];
extern char hijack_stub[];

static const struct { const char *name; void (*fn)(R *); const char *s, *lo, *mid, *hi, *e; } g_var[] = {
#define V(N) { #N, N, N##_start, N##_lo, N##_mid, N##_hi, N##_end }
    V(lp_plain), V(lp_ldst), V(lp_simd), V(lp_helper), V(lp_chain),
};
#define NVAR 5

// ---- thread records
#define MAXT 32
static R *g_rec[MAXT]; static pthread_t g_tid[MAXT]; static int g_nrec;
static pthread_mutex_t g_reclock = PTHREAD_MUTEX_INITIALIZER;
static R *self_rec(void) {
    pthread_t me = pthread_self();
    for (int i = g_nrec - 1; i >= 0; i--) if (pthread_equal(g_tid[i], me)) return g_rec[i];   // the newest (ids are reused)
    return NULL;
}
static void fail(R *r, const char *msg, uint64_t a, uint64_t b) {
    if (!r->fails) snprintf(r->fail_msg, sizeof r->fail_msg, "%s: got %#llx expected %#llx", msg, (unsigned long long)a, (unsigned long long)b);
    r->fails++;
}
static uint32_t nzcv_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    uint32_t n = s >> 63, z = s == 0, c = s < a, v = ((~(a ^ b) & (a ^ s)) >> 63) & 1;
    return n << 31 | z << 30 | c << 29 | v << 28;
}
static uint32_t nzcv_sub(uint64_t a, uint64_t b) {
    uint64_t s = a - b;
    uint32_t n = s >> 63, z = s == 0, c = a >= b, v = (((a ^ b) & (a ^ s)) >> 63) & 1;
    return n << 31 | z << 30 | c << 29 | v << 28;
}
static uint32_t nzcv_fcmp(double a, double b) { return a < b ? 0x80000000u : a == b ? 0x60000000u : 0x20000000u; }

// SIGUSR1: the context checks and edits described at the top
static void h_ctx(int sig, siginfo_t *si, void *ucv) {
    (void)sig; (void)si;
    ucontext_t *uc = ucv;
    R *r = self_rec();
    if (!r) return;
    _STRUCT_ARM_THREAD_STATE64 *ss = &uc->uc_mcontext->__ss;
    _STRUCT_ARM_NEON_STATE64 *ns = &uc->uc_mcontext->__ns;
    const char *pc = (const char *)ss->__pc;
    if (pc < r->start || pc >= r->end) { r->outside++; return; }
    r->in_loop++;
    if (ss->__x[23] != (uint64_t)r && r->mode <= M_NZCV) { fail(r, "x23", ss->__x[23], (uint64_t)r); return; }
    uint32_t nz = ss->__cpsr & 0xf0000000u;
    switch (r->mode) {
    case M_EDIT: case M_HIJACK: {
        uint64_t k = r->k, x19 = ss->__x[19];
        uint64_t b20 = pc == r->lo, b16 = pc == r->lo || pc == r->mid;
        uint64_t v0, v1; memcpy(&v0, &ns->__v[16], 8); memcpy(&v1, (char *)&ns->__v[16] + 8, 8);
        if (ss->__x[20] != x19 + 1000 * k - b20) fail(r, "x20", ss->__x[20], x19 + 1000 * k - b20);
        if (v0 != x19 + 1000 * k - b16) fail(r, "v16.d[0]", v0, x19 + 1000 * k - b16);
        if (v1 != x19 - b16) fail(r, "v16.d[1]", v1, x19 - b16);
        if (ss->__fp != 3 * k) fail(r, "fp", ss->__fp, 3 * k);
        if (ss->__lr != 5 * k) fail(r, "lr", ss->__lr, 5 * k);
        if (ss->__sp != r->loopsp - 16 * k) fail(r, "sp", ss->__sp, r->loopsp - 16 * k);
        if (r->mode == M_HIJACK && r->in_loop % 3 == 0) {
            r->ret_pc = ss->__pc; ss->__pc = (uint64_t)hijack_stub; r->redirects++;
            break;
        }
        ss->__x[20] += 1000; v0 += 1000; memcpy(&ns->__v[16], &v0, 8);
        ss->__fp += 3; ss->__lr += 5; ss->__sp -= 16;
        r->k++;
        break;
    }
    case M_FADD: case M_FSUB: {
        uint64_t x20 = ss->__x[20], x21 = ss->__x[21];
        uint32_t e = r->mode == M_FADD ? nzcv_add(x21 - x20, x20) : nzcv_sub(x21 + x20, x20);
        if (nz != e) fail(r, "NZCV after ADDS/SUBS", nz, e);
        if (pc == r->lo) r->special++;
        break;
    }
    case M_FCMP: {
        double d16, d17; memcpy(&d16, &ns->__v[16], 8); memcpy(&d17, &ns->__v[17], 8);
        uint32_t e = nzcv_fcmp(pc == r->lo ? d16 - 1.0 : d16, d17);
        if (nz != e) fail(r, "NZCV after FCMP", nz, e);
        if (pc == r->mid) r->special++;
        break;
    }
    case M_NZCV:
        if (nz != r->exp_nzcv) fail(r, "NZCV", nz, r->exp_nzcv);
        r->k++;
        r->exp_nzcv = (uint32_t)((r->k * 7 + 3) & 15) << 28;
        ss->__cpsr = (ss->__cpsr & 0x0fffffffu) | (uint32_t)r->exp_nzcv;
        break;
    }
}

static void *worker(void *arg) {
    R *r = arg;
    r->ready = 1;
    switch (r->mode) {
    case M_FADD: lp_adds(r); break;
    case M_FSUB: lp_subs(r); break;
    case M_FCMP: lp_fcmp(r); break;
    case M_NZCV: lp_nzcv(r); break;
    default: g_var[r->variant].fn(r); break;
    }
    return NULL;
}
static R *start_worker(int mode, int variant, volatile int *stop) {
    R *r = calloc(1, sizeof *r);
    r->mode = mode; r->variant = variant; r->stop = stop;
    r->buf = calloc(8, sizeof(uint64_t));
    switch (mode) {
    case M_FADD: r->start = lp_adds_start; r->lo = lp_adds_lo; r->end = lp_adds_end; break;
    case M_FSUB: r->start = lp_subs_start; r->lo = lp_subs_lo; r->end = lp_subs_end; break;
    case M_FCMP: r->start = lp_fcmp_start; r->lo = lp_fcmp_lo; r->mid = lp_fcmp_mid; r->end = lp_fcmp_end; break;
    case M_NZCV: r->start = lp_nzcv_start; r->end = lp_nzcv_end; break;
    default: r->start = g_var[variant].s; r->lo = g_var[variant].lo; r->mid = g_var[variant].mid; r->hi = g_var[variant].hi; r->end = g_var[variant].e;
    }
    pthread_mutex_lock(&g_reclock);
    pthread_create(&r->th, NULL, worker, r);
    g_rec[g_nrec] = r; g_tid[g_nrec] = r->th; __sync_synchronize(); g_nrec++;
    pthread_mutex_unlock(&g_reclock);
    while (!r->ready) usleep(100);
    usleep(2000);
    return r;
}
static void finish_min(R *r, const char *what, uint64_t min);
static void finish(R *r, const char *what) { finish_min(r, what, 10); }
static void finish_min(R *r, const char *what, uint64_t min) {
    pthread_join(r->th, NULL);
    uint64_t x19 = r->o_x19;
    if (r->mode == M_EDIT || r->mode == M_HIJACK) {
        uint64_t k = r->k;
        if (r->o_x20 != x19 + 1000 * k) fail(r, "final x20", r->o_x20, x19 + 1000 * k);
        if (r->o_v16[0] != x19 + 1000 * k) fail(r, "final v16.d[0]", r->o_v16[0], x19 + 1000 * k);
        if (r->o_v16[1] != x19) fail(r, "final v16.d[1]", r->o_v16[1], x19);
        if (r->o_fp != 3 * k) fail(r, "final fp", r->o_fp, 3 * k);
        if (r->o_lr != 5 * k) fail(r, "final lr", r->o_lr, 5 * k);
        if (r->o_sp != r->loopsp - 16 * k) fail(r, "final sp", r->o_sp, r->loopsp - 16 * k);
        if (r->o_x15 != x19 * (x19 + 1) / 2) fail(r, "final x15 (sum of x19)", r->o_x15, x19 * (x19 + 1) / 2);
        if (r->variant == 3 && r->buf[0] != x19) fail(r, "exclusive counter", r->buf[0], x19);
        if (r->hijacks != r->redirects) fail(r, "hijack stub runs", r->hijacks, r->redirects);
        CHECK(r->k >= min, "%s: only %llu context edits (%llu outside, %llu in loop)", what, (unsigned long long)r->k, (unsigned long long)r->outside, (unsigned long long)r->in_loop);
        if (r->mode == M_HIJACK) CHECK(r->redirects >= (min + 1) / 2, "%s: only %llu redirects", what, (unsigned long long)r->redirects);
    } else if (r->mode == M_NZCV) {
        if ((r->o_x20 & 0xf0000000u) != r->exp_nzcv) fail(r, "final NZCV", r->o_x20, r->exp_nzcv);
        CHECK(r->k >= 10, "%s: only %llu NZCV edits", what, (unsigned long long)r->k);
    } else {
        CHECK(r->in_loop >= 10, "%s: only %llu deliveries in the loop", what, (unsigned long long)r->in_loop);
    }
    CHECK(r->fails == 0, "%s: %llu wrong values (%s)", what, (unsigned long long)r->fails, r->fail_msg);
}
// send n signals to r, spaced us apart
static void pelt(R *r, int sig, int n, int us) {
    for (int i = 0; i < n; i++) { pthread_kill(r->th, sig); if (us) usleep(us); }
}

// ---- masks and nesting
static volatile int hup_n, prof_n, usr2_n, usr2_bad, prof_bad, usr2_last, info_added, usr2_why; static volatile sigset_t usr2_seen;
static void h_hup(int sig) { (void)sig; hup_n++; }
static sigset_t g_wmask;   // what the mask worker blocks itself (SIGWINCH)
static void h_prof(int sig, siginfo_t *si, void *ucv) {
    (void)sig; (void)si; ucontext_t *uc = ucv;
    // nested inside h_usr2: its mask is the one h_usr2 runs with
    sigset_t want = g_wmask; sigaddset(&want, SIGUSR2); sigaddset(&want, SIGHUP);
    if (uc->uc_sigmask != want) prof_bad++;
    prof_n++;
}
static void h_usr2(int sig, siginfo_t *si, void *ucv) {
    (void)sig; (void)si; ucontext_t *uc = ucv;
    R *r = self_rec();
    usr2_n++;
    sigset_t want_old = g_wmask, cur, want_cur = g_wmask;
    sigaddset(&want_cur, SIGUSR2); sigaddset(&want_cur, SIGHUP);     // + the signal + sa_mask
    pthread_sigmask(SIG_BLOCK, NULL, &cur);
    if (uc->uc_sigmask != want_old) { usr2_bad++; usr2_why |= 1; usr2_seen = uc->uc_sigmask; }
    if (cur != want_cur) { usr2_bad++; usr2_why |= 2; usr2_seen = cur; }
    if (r && (const char *)uc->uc_mcontext->__ss.__pc >= r->start && (const char *)uc->uc_mcontext->__ss.__pc < r->end) r->in_loop++;
    if (usr2_n == 1) {
        int h0 = hup_n, p0 = prof_n;
        pthread_kill(pthread_self(), SIGHUP);    // blocked by sa_mask: after this handler
        pthread_kill(pthread_self(), SIGPROF);   // not blocked: runs nested, right away
        if (hup_n != h0) { usr2_bad++; usr2_why |= 4; }
        if (prof_n != p0 + 1) { usr2_bad++; usr2_why |= 8; }
    }
    if (usr2_last && !info_added) { sigaddset(&uc->uc_sigmask, SIGINFO); info_added = 1; }   // stays blocked
}

// ---- SA_NODEFER, SA_RESETHAND
static volatile int nd_depth, nd_max, nd_n, rh_n;
static void h_nodefer(int sig) {
    nd_depth++; nd_n++;
    if (nd_depth > nd_max) nd_max = nd_depth;
    if (nd_n == 1) raise(sig);                   // delivered at once, nested
    nd_depth--;
}
static void h_resethand(int sig) { (void)sig; rh_n++; }

// ---- siglongjmp out of a handler that interrupted a hot loop
static sigjmp_buf g_jb; static volatile int lj_in_loop;
static void h_urg(int sig, siginfo_t *si, void *ucv) {
    (void)sig; (void)si; ucontext_t *uc = ucv;
    R *r = self_rec();
    const char *pc = (const char *)uc->uc_mcontext->__ss.__pc;
    if (r && pc >= r->start && pc < r->end) lj_in_loop++;
    siglongjmp(g_jb, 1);
}
static volatile int lj_rounds, lj_bad, lj_done;
static void *lj_worker(void *arg) {
    R *r = arg;
    sigset_t m; sigemptyset(&m); sigaddset(&m, SIGWINCH); pthread_sigmask(SIG_SETMASK, &m, NULL);
    static volatile int never;
    r->stop = &never;
    if (sigsetjmp(g_jb, 1)) {
        lj_rounds++;
        sigset_t cur; pthread_sigmask(SIG_BLOCK, NULL, &cur);
        if (cur != m) lj_bad++;                  // the mask sigsetjmp saved
        if (lj_rounds >= 20) { lj_done = 1; return NULL; }
    }
    r->ready = 1;
    g_var[0].fn(r);                              // never returns by itself
    return NULL;
}

// ---- EINTR
static volatile int alrm_n;
static void h_alrm(int sig) { (void)sig; alrm_n++; }
static int g_pipe[2]; static volatile int eintr_ok, eintr_flag_first, eintr_ready;
static void *eintr_worker(void *arg) {
    (void)arg;
    char b;
    eintr_ready = 1;
    ssize_t n = read(g_pipe[0], &b, 1);
    eintr_ok = n == -1 && errno == EINTR;
    eintr_flag_first = alrm_n > 0;               // the handler ran before read returned
    return NULL;
}

// ---- FPCR after a handler changed the context
#define ONE_THIRD_RP 0x3FD5555555555556ull       // 1/3 rounded up (round to nearest: ...555)
static volatile uint32_t fp_go; static volatile int fp_mode; static uint64_t fp_out[2];
static void h_fp(int sig, siginfo_t *si, void *ucv) {
    (void)sig; (void)si; ucontext_t *uc = ucv;
    uc->uc_mcontext->__ss.__x[19] += 7;          // a register update, as a GC makes
    if (fp_mode) uc->uc_mcontext->__ns.__fpcr |= 0x400000;   // RMode = RP, set by the handler
    fp_go = 1;
}
static void *fp_worker(void *a) {
    (void)a;
    double three = 3.0, one = 1.0, t = 0;
    if (fp_mode == 0)                            // the guest sets RP itself and uses it once
        __asm__ volatile("mov x19, #0\n mrs x9, fpcr\n orr x9, x9, #0x400000\n msr fpcr, x9\n fdiv d31, %d[one], %d[three]\n"
                         "1: ldr w9, [%[go]]\n cbz w9, 1b\n"
                         "fdiv %d[t], %d[one], %d[three]\n fmov x13, %d[t]\n stp x13, x19, [%[out]]\n msr fpcr, xzr\n"
                         : [t] "+w"(t) : [go] "r"(&fp_go), [one] "w"(one), [three] "w"(three), [out] "r"(fp_out) : "x9", "x13", "x19", "d31", "memory");
    else
        __asm__ volatile("mov x19, #0\n msr fpcr, xzr\n"
                         "1: ldr w9, [%[go]]\n cbz w9, 1b\n"
                         "fdiv %d[t], %d[one], %d[three]\n fmov x13, %d[t]\n stp x13, x19, [%[out]]\n msr fpcr, xzr\n"
                         : [t] "+w"(t) : [go] "r"(&fp_go), [one] "w"(one), [three] "w"(three), [out] "r"(fp_out) : "x9", "x13", "x19", "memory");
    return NULL;
}
// ---- a loop with no precise NZCV anywhere: flag results never read, a helper instruction, B back
static volatile uint64_t df_pub, df_seen; static volatile int df_n, df_quit;
extern char ac_dead_exit[];
static void h_dead(int sig, siginfo_t *si, void *ucv) {
    (void)sig; (void)si; ucontext_t *uc = ucv;
    df_seen = uc->uc_mcontext->__ss.__x[19];
    uc->uc_mcontext->__ss.__x[19] += 1000000000;
    if (df_quit) uc->uc_mcontext->__ss.__pc = (uint64_t)ac_dead_exit;
    df_n++;
}
static void *dead_worker(void *a) {
    (void)a;
    __asm__ volatile("mov x19, #0\n"
                     "1: adds x19, x19, #1\n crc32x w9, w9, x19\n crc32x w9, w9, x19\n crc32x w9, w9, x19\n str x19, [%0]\n b 1b\n"
                     ".globl _ac_dead_exit\n_ac_dead_exit:\n"
                     : : "r"(&df_pub) : "x9", "x19", "memory", "cc");
    return NULL;
}
// ---- two signals close together
static volatile uint64_t ts_n1, ts_n2, ts_leaks; static volatile int ts_stop;
static void h_ts1(int sig) { (void)sig; ts_n1++; }
static void h_ts2(int sig) { (void)sig; ts_n2++; }
static volatile uint64_t ts_sink;
static void *ts_worker(void *a) {
    (void)a;
    uint64_t x = 1;
    while (!ts_stop) {
        for (int i = 0; i < 200; i++) { x = x * 6364136223846793005ull + i; __asm__ volatile("crc32x %w0, %w0, %1" : "+r"(x) : "r"(x)); }
        ts_sink = x;
        sigset_t m; pthread_sigmask(SIG_BLOCK, NULL, &m);
        if (m) { ts_leaks++; sigset_t z; sigemptyset(&z); pthread_sigmask(SIG_SETMASK, &z, NULL); }
    }
    return NULL;
}
// ---- async signals racing with NULL faults that the SIGSEGV handler redirects (as .NET's
// NullReferenceException path does); the SIGSEGV handler's sa_mask blocks the async signals
static volatile int fm_runs[NSIG], fm_stop, fm_unexpected; static uint64_t fm_r19, fm_r20;
extern char ac_faultpc[], ac_resume[];
static void h_fm(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = ucv;
    if (sig != SIGSEGV && sig != SIGBUS) { uc->uc_mcontext->__ss.__x[19] += 1000; fm_runs[sig]++; return; }
    if (uc->uc_mcontext->__ss.__pc == (uint64_t)ac_faultpc) { uc->uc_mcontext->__ss.__pc = (uint64_t)ac_resume; fm_runs[0]++; return; }
    (void)si; fm_unexpected++; uc->uc_mcontext->__ss.__pc = (uint64_t)ac_resume;
}
static void *fm_worker(void *a) {
    (void)a;
    __asm__ volatile("mov x19, #0\n mov x20, #0\n 1: add x19, x19, #1\n add x20, x20, #1\n"
                     "tst x20, #0xffff\n b.ne 2f\n mov x9, #0\n .globl _ac_faultpc\n_ac_faultpc: ldr x9, [x9]\n .globl _ac_resume\n_ac_resume:\n"
                     "2: ldr w9, [%2]\n cbz w9, 1b\n mov %0, x19\n mov %1, x20\n" : "=r"(fm_r19), "=r"(fm_r20) : "r"(&fm_stop) : "x9", "x19", "x20", "memory", "cc");
    return NULL;
}
// ---- fork while signals arrive
static volatile int fk_chld, fk_alrm;
static void h_chld(int sig) { (void)sig; int e = errno; while (waitpid(-1, NULL, WNOHANG) > 0) fk_chld++; errno = e; }
static void h_fkalrm(int sig) { (void)sig; fk_alrm++; }

static void install(int sig, void (*fn)(int, siginfo_t *, void *), int flags, sigset_t mask) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = fn; sa.sa_flags = SA_SIGINFO | flags; sa.sa_mask = mask;
    sigaction(sig, &sa, NULL);
}
static void install1(int sig, void (*fn)(int), int flags) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = fn; sa.sa_flags = flags; sigemptyset(&sa.sa_mask);
    sigaction(sig, &sa, NULL);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void) {
    sigset_t none; sigemptyset(&none);
    { pthread_t wd; pthread_create(&wd, NULL, watchdog, NULL); pthread_detach(wd); }
    // ASYNC_CTX_ONLY=n runs only section n (1-4 together, or 5 and up)
    const char *only = getenv("ASYNC_CTX_ONLY");
#define WANT(n) (!only || atoi(only) == (n))
    install(SIGUSR1, h_ctx, 0, none);
    if (!only) {

    // 1. edits in each loop variant (hot translated code, helpers, slow paths, chained blocks)
    for (int v = 0; v < NVAR; v++) {
        static volatile int stop; stop = 0;
        R *r = start_worker(M_EDIT, v, &stop);
        pelt(r, SIGUSR1, 300, 300);
        stop = 1; finish(r, g_var[v].name);
    }
    // 2. pc redirects (a hijack that returns to the interrupted pc)
    for (int v = 0; v < 3; v++) {
        static volatile int stop; stop = 0;
        R *r = start_worker(M_HIJACK, v, &stop);
        pelt(r, SIGUSR1, 300, 300);
        stop = 1; finish(r, "hijack");
    }
    // 3. NZCV: after ADDS, SUBS, FCMP; edited
    {
        static const int modes[4] = { M_FADD, M_FSUB, M_FCMP, M_NZCV };
        static const char *names[4] = { "flags after ADDS", "flags after SUBS", "flags after FCMP", "NZCV edits" };
        for (int i = 0; i < 4; i++) {
            static volatile int stop; stop = 0;
            R *r = start_worker(modes[i], 0, &stop);
            pelt(r, SIGUSR1, 300, 300);
            stop = 1; finish(r, names[i]);
        }
    }
    // 4. a signal storm on many threads
    {
        static volatile int stop; stop = 0;
        R *w[10];
        for (int i = 0; i < 10; i++) w[i] = start_worker(i < 8 ? M_EDIT : M_HIJACK, i % NVAR, &stop);
        unsigned s = 12345;
        for (int i = 0; i < 40000; i++) { s = s * 1103515245 + 12345; pthread_kill(w[(s >> 16) % 10]->th, SIGUSR1); if (i % 64 == 0) usleep(50); }
        usleep(20000);
        stop = 1;
        for (int i = 0; i < 10; i++) finish_min(w[i], "storm", 1);   // (few may land under load)
    }
    }
    // 5. masks: uc_sigmask is the mask before the signal, the handler runs with sa_mask and the
    //    signal added, a signal it blocks waits until it returns, one it does not runs nested at
    //    once, and the mask it leaves in its context is the one the thread continues with
    if (WANT(5)) {
        sigset_t m; sigemptyset(&m); sigaddset(&m, SIGHUP); install(SIGUSR2, h_usr2, 0, m);
        install1(SIGHUP, h_hup, 0);
        install(SIGPROF, h_prof, 0, none);
        sigemptyset(&g_wmask); sigaddset(&g_wmask, SIGWINCH);
        static volatile int stop; stop = 0;
        R *r = calloc(1, sizeof *r);
        r->mode = M_NONE; r->variant = 0; r->stop = &stop; r->buf = calloc(8, 8);
        r->start = g_var[0].s; r->end = g_var[0].e;
        pthread_sigmask(SIG_BLOCK, &g_wmask, NULL);    // the worker inherits SIGWINCH blocked
        pthread_mutex_lock(&g_reclock);
        pthread_create(&r->th, NULL, worker, r);
        g_rec[g_nrec] = r; g_tid[g_nrec] = r->th; __sync_synchronize(); g_nrec++;
        pthread_mutex_unlock(&g_reclock);
        pthread_sigmask(SIG_UNBLOCK, &g_wmask, NULL);
        while (!r->ready) usleep(100);
        usleep(2000);
        pelt(r, SIGUSR2, 100, 300);
        usr2_last = 1; pthread_kill(r->th, SIGUSR2); usleep(5000);
        stop = 1; pthread_join(r->th, NULL);
        CHECK(usr2_bad == 0 && prof_bad == 0, "masks in handlers wrong (%d, %d; checks %#x, mask %#x)", usr2_bad, prof_bad, usr2_why, usr2_seen);
        CHECK(hup_n == 1 && prof_n == 1, "blocked/nested signals: SIGHUP %d SIGPROF %d", hup_n, prof_n);
        CHECK(info_added && r->in_loop >= 10, "mask deliveries in the loop %llu", (unsigned long long)r->in_loop);
    }
    // the edited mask stays: the worker's mask at its end, read in its own handler run would need
    // the thread; check the same on the main thread instead (a host call: raise)
    if (WANT(5)) {
        install(SIGUSR2, h_usr2, 0, none);
        usr2_last = 1; info_added = 0;
        sigset_t before; pthread_sigmask(SIG_BLOCK, NULL, &before);
        int u0 = usr2_n; g_wmask = before;
        raise(SIGUSR2);
        sigset_t after; pthread_sigmask(SIG_BLOCK, NULL, &after);
        sigset_t want = before; sigaddset(&want, SIGINFO);
        CHECK(usr2_n == u0 + 1 && after == want, "mask edited by the handler: %#x, expected %#x", after, want);
        sigset_t i1; sigemptyset(&i1); sigaddset(&i1, SIGINFO); pthread_sigmask(SIG_UNBLOCK, &i1, NULL);
    }
    // 6. SA_NODEFER (the signal may interrupt its own handler), SA_RESETHAND (one delivery)
    if (WANT(6)) {
        install1(SIGXFSZ, h_nodefer, SA_NODEFER);
        raise(SIGXFSZ);
        CHECK(nd_n == 2 && nd_max == 2, "SA_NODEFER: %d runs, depth %d", nd_n, nd_max);
        install1(SIGEMT, h_resethand, SA_RESETHAND);
        raise(SIGEMT);
        struct sigaction q; sigaction(SIGEMT, NULL, &q);
        CHECK(rh_n == 1 && q.sa_handler == SIG_DFL, "SA_RESETHAND: %d runs, handler now %p", rh_n, (void *)q.sa_handler);
    }
    // 7. siglongjmp out of handlers that interrupted a hot loop
    if (WANT(7)) {
        install(SIGURG, h_urg, 0, none);
        R *r = calloc(1, sizeof *r);
        r->mode = M_NONE; r->buf = calloc(8, 8); r->start = g_var[0].s; r->end = g_var[0].e;
        pthread_mutex_lock(&g_reclock);
        pthread_create(&r->th, NULL, lj_worker, r);
        g_rec[g_nrec] = r; g_tid[g_nrec] = r->th; __sync_synchronize(); g_nrec++;
        pthread_mutex_unlock(&g_reclock);
        for (int i = 0; i < 2000 && !lj_done; i++) {
            while (!r->ready && !lj_done) usleep(100);
            usleep(1000);
            r->ready = 0;
            pthread_kill(r->th, SIGURG);
        }
        pthread_join(r->th, NULL);
        CHECK(lj_rounds == 20 && lj_bad == 0 && lj_in_loop >= 10, "siglongjmp: %d rounds, %d bad masks, %d in the loop", lj_rounds, lj_bad, lj_in_loop);
    }
    // 8. a signal while blocked in a host call: read returns EINTR after the handler ran
    if (WANT(8)) {
        install1(SIGALRM, h_alrm, 0);               // no SA_RESTART
        pipe(g_pipe);
        pthread_t t; pthread_create(&t, NULL, eintr_worker, NULL);
        while (!eintr_ready) usleep(100);
        usleep(50000);
        pthread_kill(t, SIGALRM);
        pthread_join(t, NULL);
        CHECK(eintr_ok && eintr_flag_first && alrm_n == 1, "EINTR: ok %d, handler first %d, runs %d", eintr_ok, eintr_flag_first, alrm_n);
    }
    // 9. FPCR: a rounding mode the guest set, or the handler set, applies after the handler
    //    changed the context
    g_section = "FPCR";
    install(SIGVTALRM, h_fp, 0, none);
    for (int mode = 0; mode < 2 && WANT(9); mode++) {
        int bad = 0;
        for (int k = 0; k < 30; k++) {               // (later runs are in translated code)
            fp_go = 0; fp_mode = mode; pthread_t t; pthread_create(&t, NULL, fp_worker, NULL);
            usleep(3000);
            pthread_kill(t, SIGVTALRM); pthread_join(t, NULL);
            if (fp_out[0] != ONE_THIRD_RP || fp_out[1] != 7) bad++;
        }
        CHECK(!bad, "FPCR %s: %d of 30 runs wrong (last 1/3 = %#llx, x19 %llu)", mode ? "set by the handler" : "set by the guest", bad,
              (unsigned long long)fp_out[0], (unsigned long long)fp_out[1]);
    }
    // 10. NZCV dead at every pc of a loop: signals still arrive, promptly
    g_section = "dead NZCV";
    if (WANT(10)) {
        install(SIGVTALRM, h_dead, 0, none);
        pthread_t t; pthread_create(&t, NULL, dead_worker, NULL);
        usleep(20000);
        int bad = 0; double worst = 0;
        for (int i = 0; i < 20 && !bad; i++) {
            usleep(2000); int d0 = df_n; double t0 = now();
            pthread_kill(t, SIGVTALRM);
            while (df_n == d0 && now() - t0 < 5) ;
            double dt = now() - t0; if (dt > worst) worst = dt;
            if (df_n == d0) { bad = 1; break; }
            uint64_t s0 = df_seen; double t1 = now();
            while (df_pub < s0 + 1000000000 && now() - t1 < 2) ;
            if (df_pub < s0 + 1000000000) bad = 2;
        }
        CHECK(!bad, "dead NZCV loop: %s (worst latency %.3f s)", bad == 1 ? "a signal was not delivered" : "an x19 edit was lost", worst);
        df_quit = 1; int d0 = df_n;
        for (int i = 0; i < 100 && df_n == d0; i++) { pthread_kill(t, SIGVTALRM); usleep(20000); }
        if (df_n != d0) pthread_join(t, NULL);
    }
    // 11. two signals a few microseconds apart, many times: the thread's mask stays as it was,
    //     and it keeps receiving signals
    g_section = "two signals";
    if (WANT(11)) {
        install1(SIGXCPU, h_ts1, SA_RESTART); install1(SIGTTOU, h_ts2, SA_RESTART);
        pthread_t t; pthread_create(&t, NULL, ts_worker, NULL);
        usleep(20000);
        unsigned r = 5;
        for (int i = 0; i < 4000; i++) {
            r = r * 1103515245 + 12345;
            pthread_kill(t, SIGXCPU);
            for (volatile unsigned k = 0; k < (r >> 16) % 4000; k++) ;
            pthread_kill(t, SIGTTOU);
            usleep(30);
        }
        usleep(50000);
        uint64_t n0 = ts_n1; int deaf = 0;
        for (int i = 0; i < 20; i++) {
            uint64_t a = ts_n1; pthread_kill(t, SIGXCPU);
            double t0 = now(); while (ts_n1 == a && now() - t0 < 1) usleep(10);
            if (ts_n1 == a) deaf++;
        }
        ts_stop = 1; pthread_join(t, NULL);
        CHECK(ts_leaks == 0 && deaf == 0 && ts_n1 >= n0 + 20, "two signals: the mask leaked %llu times, %d of 20 later signals not handled",
              (unsigned long long)ts_leaks, deaf);
    }
    // 12. async signals while the loop takes NULL faults that the SIGSEGV handler redirects
    g_section = "faults with async signals";
    if (WANT(12)) {
        static const int sg[4] = { SIGXCPU, SIGTTOU, SIGTTIN, SIGVTALRM };
        sigset_t am; sigemptyset(&am); for (int i = 0; i < 4; i++) sigaddset(&am, sg[i]);
        // (each async handler blocks the others too: one interrupting another would edit that
        // handler's registers instead of the loop's, natively as well)
        for (int i = 0; i < 4; i++) install(sg[i], h_fm, 0, am);
        install(SIGSEGV, h_fm, 0, am);
        pthread_t t; pthread_create(&t, NULL, fm_worker, NULL);
        usleep(20000);
        int sent = 0, lost = 0;
        for (int i = 0; i < 1000 && !lost; i++) {
            int s = sg[i % 4], r0 = fm_runs[s];
            pthread_kill(t, s); sent++;
            double t0 = now(); while (fm_runs[s] == r0 && now() - t0 < 5) usleep(1);
            if (fm_runs[s] == r0) lost = 1;
        }
        usleep(1000);
        int f0 = fm_runs[0]; double t0 = now();
        while (fm_runs[0] < f0 + 2 && now() - t0 < 5) usleep(100);   // faults still handled
        int faults_ok = fm_runs[0] >= f0 + 2;
        fm_stop = 1;
        if (!lost && faults_ok) pthread_join(t, NULL);
        int tot = 0; for (int i = 0; i < 4; i++) tot += fm_runs[sg[i]];
        CHECK(!lost && faults_ok && !fm_unexpected && tot == sent && fm_r19 - fm_r20 == 1000ull * tot,
              "faults with async signals: lost %d, faults go on %d, unexpected %d, handled %d of %d, x19-x20 %lld (expected %d)",
              lost, faults_ok, fm_unexpected, tot, sent, (long long)(fm_r19 - fm_r20), 1000 * tot);
        install1(SIGSEGV, SIG_DFL, 0);
    }
    // 13. fork, with a SIGCHLD handler and a timer interrupting the forking thread
    g_section = "fork";
    if (WANT(13)) {
        install1(SIGCHLD, h_chld, SA_RESTART | SA_NOCLDSTOP);
        install1(SIGALRM, h_fkalrm, SA_RESTART);
        struct itimerval it = { { 0, 500 }, { 0, 500 } }; setitimer(ITIMER_REAL, &it, NULL);
        int forks = 0;
        for (int i = 0; i < 150; i++) {
            pid_t p = fork();
            if (p == 0) _exit(0);
            if (p > 0) forks++;
            for (volatile int k = 0; k < 20000; k++) ;
        }
        struct itimerval z = { { 0, 0 }, { 0, 0 } }; setitimer(ITIMER_REAL, &z, NULL);
        double t0 = now();
        while (fk_chld < forks && now() - t0 < 10) { usleep(10000); h_chld(0); }
        CHECK(fk_chld == forks, "fork: %d of %d children reaped", fk_chld, forks);
        install1(SIGCHLD, SIG_DFL, 0);
    }
    printf("%s\n", failures ? "async_ctx: FAILED" : "async_ctx: ok");
    return failures != 0;
}
