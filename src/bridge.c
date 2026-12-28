// Bridge between guest (arm64) code and the host's native x86_64 libraries.
//
// Imports are bound straight to host function/data addresses. When guest code
// jumps to an address outside guest code, the interpreter calls the host
// function with the arm64 argument registers mapped onto the x86_64 SysV ABI.
// Functions whose ABI differs (variadic functions, setjmp, ...) get handlers.
// Guest function pointers passed to the host are wrapped in small native
// stubs that re-enter the interpreter.
#include "a64.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <signal.h>
#include <sys/ucontext.h>
#include <setjmp.h>
#include <err.h>
#include <syslog.h>
#include <wchar.h>
#include <xlocale.h>
#include <stdarg.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <fenv.h>
#include <limits.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>

#define GPAGE 0x4000ull   // the guest's page size (see h_getpagesize)
static const vm_size_t g_vm_page_size = GPAGE, g_vm_page_mask = GPAGE - 1; static const int g_vm_page_shift = 14;

__thread A64Tls a64_tls;
uint64_t A64_MAGIC_RET;

// a64run's own thread-locals (a64_tls and the others: one block per thread for the whole image)
// are made by dyld on a thread's first use, with malloc. A signal handler of ours that touched
// them while that malloc runs would make them again inside it (malloc's lock taken twice: an
// abort). So the code native threads enter us through first makes them with signals blocked.
// dyld's thread-local descriptor is { thunk, pthread key, offset }; the key's slot stays NULL until
// the block exists.
static size_t g_tlv_key;
static void tlv_key_init(void) {
    void **d; __asm__("movq _a64_tls@TLVP(%%rip), %0" : "=r"(d));
    g_tlv_key = (uint32_t)(size_t)d[1];   // (the upper half holds other bits in larger images)
}
static __attribute__((noinline)) void tlv_make(void) {
    sigset_t all, old; sigfillset(&all); pthread_sigmask(SIG_BLOCK, &all, &old);
    A64Tls *volatile t = &a64_tls; (void)t;
    pthread_sigmask(SIG_SETMASK, &old, NULL);
}
static inline __attribute__((always_inline)) void tlv_ensure(void) {
    void *v; __asm__("movq %%gs:(,%1,8), %0" : "=r"(v) : "r"(g_tlv_key));   // pthread_getspecific
    if (__builtin_expect(!v, 0)) tlv_make();
}
int g_trace, g_log_calls;

extern void a64_cb_entry(void);
static int guest_fn_takes_sret(uint64_t fn);

// ---------------------------------------------------------------- address -> handler table
typedef void (*special_fn)(CPU *c);
typedef struct { uint64_t addr; special_fn fn; const char *name; int ret_this; int cxx; Sig *sig; int nfixed; int swift; int fmt; uint64_t target; HostPlan *plan; } Special;
#define SPECIAL_CAP 32768
static Special specials[SPECIAL_CAP];
static uint8_t *fake_region; static uint64_t fake_next;

static Special *special_slot(uint64_t addr, int create) {
    uint64_t h = (addr * 0x9E3779B97F4A7C15ull) >> 49;
    for (int i = 0; i < SPECIAL_CAP; i++) {
        Special *s = &specials[(h + i) & (SPECIAL_CAP - 1)];
        if (s->addr == addr) return s;
        if (!s->addr) { if (!create) return NULL; s->addr = addr; return s; }
    }
    return NULL;
}

static uint64_t fake_addr(void) { uint64_t a = (uint64_t)fake_region + fake_next; fake_next += 16; return a; }

static void missing_symbol(CPU *c) {
    Special *s = special_slot(c->pc, 0);
    fprintf(stderr, "a64run: guest called %s, which the host system does not provide\n", s && s->name ? s->name : "an unknown function");
    exit(127);
}

// ---------------------------------------------------------------- calls into the guest
// Every host->guest call is a nesting level with its own cpu_run. A guest longjmp
// whose target frame belongs to an outer level (out of a qsort comparator, a
// signal handler, ...) jumps natively back to that level's guest_invoke, which
// discards the native frames in between (as a native longjmp would) and resumes
// the guest at the setjmp point.
#define JB_WORDS 21            // x19-x30, sp, d8-d15
#define JB_MASK  21            // saved signal mask
#define JB_FLAG  22            // JB_SAVED if the mask is to be restored
#define JB_SAVED 0x6d61736bull
typedef struct Level {
    jmp_buf jb;
    CPU *c;
    uint64_t entry_sp;         // guest frames of this level lie below this
    struct Level *prev;
    uint64_t lj[JB_WORDS]; int ljval;
} Level;
#define cur_level (a64_tls.level)

static void apply_longjmp(CPU *c, const uint64_t *buf, int v) {
    for (int i = 0; i < 12; i++) c->x[19 + i] = buf[i];
    c->sp = buf[12];
    for (int i = 0; i < 8; i++) { c->vr[8 + i].d[0] = buf[13 + i]; c->vr[8 + i].d[1] = 0; }
    c->x[0] = (uint32_t)(v ? v : 1);
    c->excl_addr = 0;
}

// Each nesting level runs on its own CPU struct (one spare per thread and depth, in a table that
// grows as deep as the calls nest), so the caller's register state is never touched and needs no
// save/restore. The callee starts with the arguments, x18, x29 (the frame chain), and the caller's
// thread state (TPIDR, FPCR, FPSR, stack bounds); its other registers hold whatever the last call at
// that depth left, which the AAPCS allows. FPSR is thread state, not a register the callee saves:
// what the guest code did to its flags stays (as the host MXCSR does), so it is copied back.
// Signals: a guest signal handler is itself a nested call (sig_dispatch), and it may interrupt
// guest_invoke anywhere. So a level's slot is claimed (depth + 1) before its CPU is written, and
// released only after the results were read from it.
typedef struct NestTab { int cap; CPU *c[]; } NestTab;
static pthread_key_t nest_key; static pthread_once_t nest_once = PTHREAD_ONCE_INIT;
// Thread exit. The table is malloc'd, not part of the thread's TLS block (macOS frees that block
// before this destructor runs).
// The table and the level CPUs are mmap'd, as cpu_new's are (made inside signal handlers too),
// and freed with signals blocked (a handler interrupting the teardown would need a level).
static void *nest_alloc(size_t n) {
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}
static size_t nest_tab_size(int cap) { return sizeof(NestTab) + (size_t)cap * sizeof(CPU *); }
static void nest_free(void *p) {
    sigset_t all, old; sigfillset(&all); pthread_sigmask(SIG_BLOCK, &all, &old);
    NestTab *t = p;
    for (int i = 0; i < t->cap; i++) if (t->c[i]) munmap(t->c[i], sizeof(CPU));
    munmap(t, nest_tab_size(t->cap));
    pthread_sigmask(SIG_SETMASK, &old, NULL);
}
static void nest_init(void) { pthread_key_create(&nest_key, nest_free); }
// A thread a64run did not start (a native thread calling a guest callback, a signal on a native
// thread) gets its CPU and guest stack on first use; they are freed when the thread exits. The key's
// value, not the TLS block (see above), holds the CPU.
static pthread_key_t tcpu_key; static pthread_once_t tcpu_once = PTHREAD_ONCE_INIT;
// Set (it has no destructor) once the thread's CPU was freed as the thread exits: from then on the
// thread may be inside free() of its other thread-local data, where neither the TLS block nor a
// CPU may be made (see a64_thread_exiting).
static pthread_key_t texit_key; static volatile int texit_made;
static void tcpu_free(void *p) {
    sigset_t all, old; sigfillset(&all); pthread_sigmask(SIG_BLOCK, &all, &old);
    pthread_setspecific(texit_key, (void *)1);
    if (a64_tls.cpu == p) a64_tls.cpu = NULL;   // a later destructor running guest code makes a new one
    cpu_free(p);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
}
static void tcpu_init(void) { pthread_key_create(&texit_key, NULL); texit_made = 1; pthread_key_create(&tcpu_key, tcpu_free); }
// A signal reached a thread that is exiting and has no CPU (or TLS block) left: a guest handler
// cannot run there (making them could re-enter the free() it interrupted), so the signal is
// dropped, as for a thread that is gone.
// That holds from the moment the TLS block's own destructor runs: dyld's key was made before
// ours, so it is destroyed first, and the signal may land in its free(). A thread that still
// holds a CPU under tcpu_key had its TLS block made first (a64_thread_cpu), so a NULL block
// there means it is already being torn down.
static int a64_thread_exiting(void) {
    if (!texit_made) return 0;
    void *v; __asm__("movq %%gs:(,%1,8), %0" : "=r"(v) : "r"(g_tlv_key));   // the TLS block, if any
    if (!pthread_getspecific(texit_key)) return !v && pthread_getspecific(tcpu_key);
    return !v || !a64_tls.cpu;
}
CPU *a64_thread_cpu(void) {
    tlv_ensure();
    CPU *c = cur_cpu;
    if (c) return c;
    // A guest signal handler may run on this thread while its CPU is being made (a signal sent
    // to a thread that has just started): it would make one too, inside the interrupted malloc.
    // So signals wait until the CPU is in place.
    sigset_t all, old; sigfillset(&all); pthread_sigmask(SIG_BLOCK, &all, &old);
    pthread_once(&tcpu_once, tcpu_init);
    c = cur_cpu;
    if (!c) {
        c = cpu_new(8 << 20);
        cur_cpu = c;
        pthread_setspecific(tcpu_key, c);
    }
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    return c;
}
static CPU *nest_new_locked(A64Tls *T, int depth);
// Made with signals blocked: a guest handler interrupting the callocs below would need a level
// of its own and call calloc inside the interrupted one. (Once per depth and thread.)
static __attribute__((noinline)) CPU *nest_new(A64Tls *T, int depth) {
    sigset_t all, old; sigfillset(&all); pthread_sigmask(SIG_BLOCK, &all, &old);
    CPU *g = nest_new_locked(T, depth);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    return g;
}
static CPU *nest_new_locked(A64Tls *T, int depth) {
    pthread_once(&nest_once, nest_init);
    NestTab *t = T->ntab;
    if (!t || depth >= t->cap) {
        int cap = t ? t->cap * 2 : 16;
        while (cap <= depth) cap *= 2;
        NestTab *n = nest_alloc(nest_tab_size(cap));
        if (!n) { fprintf(stderr, "a64run: out of memory for host->guest call level %d\n", depth); abort(); }
        n->cap = cap;
        if (t) memcpy(n->c, t->c, (size_t)t->cap * sizeof(CPU *));
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
        T->ntab = n;
        pthread_setspecific(nest_key, n);
        t = n;   // the old table is not freed: a signal handler on this thread may be reading it
    }
    CPU *g = t->c[depth];
    if (!g) {
        g = nest_alloc(sizeof *g);
        if (!g) { fprintf(stderr, "a64run: out of memory for host->guest call level %d\n", depth); abort(); }
        g->tsd[0] = (uint64_t)g->tsd;
        g->pend = T->sigp;
        t->c[depth] = g;
    }
    return g;
}
// n 16-byte units with SSE moves (memcpy and rep movsq are slow to start at these sizes)
typedef uint64_t u64x2 __attribute__((vector_size(16), aligned(8)));
static inline __attribute__((always_inline)) void copy16(void *d, const void *s, int n) {
    u64x2 *dv = d; const u64x2 *sv = s;
    _Pragma("clang loop unroll(full)") for (int i = 0; i < n; i++) { u64x2 t; __asm__("movups %1, %0" : "=x"(t) : "m"(sv[i])); dv[i] = t; }
}
// The steps of a nesting level, shared by guest_invoke and the callback fast path.
// level_claim: reserve this thread's next level and its CPU (before anything is written to it).
static inline __attribute__((always_inline)) CPU *level_claim(A64Tls *T, int *depth_out) {
    int depth = T->depth;
    NestTab *t = T->ntab;
    CPU *g = t && depth < t->cap ? t->c[depth] : NULL;
    if (__builtin_expect(!g, 0)) g = nest_new(T, depth);
    T->depth = depth + 1;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    *depth_out = depth;
    return g;
}
// The callee runs on its own CPU, so the caller's registers need not be copied: the AAPCS gives a
// callee nothing in x9-x29 or v8-v31 to rely on. Only the frame chain (x29 for backtraces), the
// platform register and the thread state come along.
static inline __attribute__((always_inline)) void level_state(CPU *g, const CPU *c) {
    g->x[18] = c->x[18]; g->x[29] = c->x[29];
    g->fpcr = c->fpcr; g->fpsr = c->fpsr; g->tpidr = c->tpidr;
    g->excl_addr = 0; g->excl_size = 0;
    g->stack_lo = c->stack_lo; g->stack_hi = c->stack_hi;
    g->code_lo = c->code_lo; g->code_hi = c->code_hi;
    g->x[30] = A64_MAGIC_RET;
}
// Run g from fn (its registers and stack are set up) until it returns to A64_MAGIC_RET.
static void resume_fp(CPU *g);
static __attribute__((noinline)) void level_run(A64Tls *T, CPU *g, uint64_t fn, int depth) {
    g->pc = fn;
    CPU *prev = T->cpu;
    Level lv; lv.c = g; lv.entry_sp = g->sp; lv.prev = T->level;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    T->cpu = g;
    T->level = &lv;
    int jr = _setjmp(lv.jb);
    if (jr) {                  // a guest longjmp from a deeper level landed here (1), or a guest fault
        T->cpu = g; T->level = &lv; T->depth = depth + 1;   // handler redirected this level (2)
        if (jr != 2) { apply_longjmp(g, lv.lj, lv.ljval); g->pc = g->x[30]; }
        else resume_fp(g);     // _longjmp put back the host FP control state of the _setjmp
        if (T->sigp) g->pend = 1;   // a signal waiting for delivery (pend_flags flags every level's CPU)
    }
    cpu_run(g);
    T->level = lv.prev;
    T->cpu = prev;
}
// Release the level after its results were read from g.
static inline __attribute__((always_inline)) void level_release(A64Tls *T, CPU *c, CPU *g, int depth) {
    c->fpsr = g->fpsr;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    T->depth = depth;
}

void guest_invoke(CPU *c, uint64_t fn, GuestArgs *a) {
    A64Tls *T = &a64_tls;
    int depth;
    CPU *g = level_claim(T, &depth);
    level_state(g, c);
    uint64_t sp = (c->sp - 256) & ~15ull;
    if (a->nstk) {
        sp -= (uint64_t)((a->nstk * 8 + 15) & ~15);
        // up to 8 words: a fixed 64-byte copy (the words past nstk land in the 256-byte gap above)
        if (a->nstk <= 8) copy16((void *)sp, a->stk, 4); else memcpy((void *)sp, a->stk, a->nstk * 8);
    }
    g->sp = sp;
    for (int i = 0; i < 8; i++) { g->x[i] = a->i[i]; g->vr[i].d[0] = a->f[i]; g->vr[i].d[1] = 0; }
    g->x[8] = a->x8;
    g->x[20] = a->x20; g->x[21] = a->x21; g->x[22] = a->x22;
    level_run(T, g, fn, depth);
    for (int i = 0; i < 4; i++) a->ret[i] = g->x[i];
    for (int i = 0; i < 4; i++) a->fret[i] = g->vr[i].d[0];
    a->x21_out = g->x[21];
    level_release(T, c, g, depth);
}

uint64_t guest_call4(uint64_t fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    GuestArgs a; memset(&a, 0, sizeof a);
    a.i[0] = a0; a.i[1] = a1; a.i[2] = a2; a.i[3] = a3;
    CPU *c = a64_thread_cpu();
    guest_invoke(c, fn, &a);
    return a.ret[0];
}

// called from a64_cb_entry: frame = ints[6], xmm[8], stack[8]. A C function pointer called
// natively: fills the level's CPU straight from the native frame (what guest_invoke would do with
// the equivalent GuestArgs).
// sret: the stub's answer of guest_fn_takes_sret for gaddr (found when the stub was made).
void a64_callback(uint64_t gaddr, uint64_t *frame, uint64_t sret) {
    tlv_ensure();
    A64Tls *T = &a64_tls;
    CPU *c = T->cpu;
    if (!c) c = a64_thread_cpu();
    int k = (int)(sret & 1);   // the native sret pointer (first int) goes to x8
    int depth;
    CPU *g = level_claim(T, &depth);
    level_state(g, c);
    // native ints: frame[0..5], then the caller's stack words frame[14..21]
    #define NI(j) ((j) < 6 ? frame[(j)] : frame[14 + (j) - 6])
    uint64_t sret_ptr = k ? frame[0] : 0;
    for (int i = 0; i < 8; i++) { g->x[i] = NI(k + i); g->vr[i].d[0] = frame[6 + i]; g->vr[i].d[1] = 0; }
    g->x[8] = sret_ptr;
    g->x[20] = g->x[21] = g->x[22] = 0;
    // the remaining 5 - k words become guest stack arguments
    uint64_t sp = ((c->sp - 256) & ~15ull) - (k ? 32 : 48);
    uint64_t *st = (uint64_t *)sp;
    for (int i = 0; i < 4; i++) st[i] = NI(k + 8 + i);
    if (!k) st[4] = NI(12);
    #undef NI
    g->sp = sp;
    level_run(T, g, gaddr, depth);
    frame[0] = k ? sret_ptr : g->x[0]; frame[1] = g->x[1]; frame[6] = g->vr[0].d[0]; frame[7] = g->vr[1].d[0];
    level_release(T, c, g, depth);
}

// native stubs that jump into a64_cb_entry with the guest address in r11
static uint8_t *stub_region; static size_t stub_used;
static pthread_mutex_t stub_lock = PTHREAD_MUTEX_INITIALIZER;
typedef struct { uint64_t g, h; } StubEnt;
// Every guest code address passed to native code gets a stub (native code may call it), so a
// large program can need many: the table holds STUB_CAP of them. Once it is full, guest
// addresses go to native code as they are: calling one still works through the fault path
// (bridge_fault). (The table must never be overrun: a full table used to reuse an occupied slot
// and keep writing stubs past the end of their region.)
#define STUB_CAP_LOG2 18
#define STUB_CAP (1u << STUB_CAP_LOG2)
#define STUB_SIZE 32
#define STUB_REGION ((size_t)STUB_CAP * STUB_SIZE)
static StubEnt stubs[STUB_CAP];

uint64_t bridge_host_ptr_for_guest_fn(uint64_t gaddr) {
    int sret = guest_fn_takes_sret(gaddr);
    pthread_mutex_lock(&stub_lock);
    uint64_t h = (gaddr * 0x9E3779B97F4A7C15ull) >> (64 - STUB_CAP_LOG2);
    StubEnt *e = NULL;
    for (uint32_t i = 0; i < STUB_CAP; i++) {
        e = &stubs[(h + i) & (STUB_CAP - 1)];
        if (e->g == gaddr || !e->g) break;
    }
    if (e->g != gaddr) {
        if (e->g || stub_used + STUB_SIZE > STUB_REGION) { pthread_mutex_unlock(&stub_lock); return gaddr; }   // full
        uint8_t *p = stub_region + stub_used; stub_used += STUB_SIZE;
        uint64_t entry = (uint64_t)a64_cb_entry;
        p[0] = 0x49; p[1] = 0xBB; memcpy(p + 2, &gaddr, 8);  // movabs r11, gaddr
        p[10] = 0x48; p[11] = 0xB8; memcpy(p + 12, &entry, 8); // movabs rax, entry
        p[20] = 0x41; p[21] = 0xBA; uint32_t k = (uint32_t)sret; memcpy(p + 22, &k, 4);   // mov r10d, sret
        p[26] = 0xFF; p[27] = 0xE0;                            // jmp rax
        e->g = gaddr; e->h = (uint64_t)p;
    }
    uint64_t r = e->h;
    pthread_mutex_unlock(&stub_lock);
    return r;
}

// Stubs into a64_fault_entry, which takes both the C and the Swift register
// conventions (deciding per target): for guest functions handed to native Swift
// code, and for witness table entries. Same effect as the fault path, without the
// signal. Layout: movabs r11, gaddr; jmp *[rip+0]; .quad a64_fault_entry
// (rax, an argument register in swiftcc, stays untouched).
extern void a64_fault_entry(void);
static uint8_t *xstub_region; static size_t xstub_used;
static StubEnt xstubs[STUB_CAP];
#define XSTUB_SIZE 24
#define XSTUB_REGION ((size_t)STUB_CAP * XSTUB_SIZE)
uint64_t bridge_any_stub(uint64_t gaddr) {
    pthread_mutex_lock(&stub_lock);
    uint64_t h = (gaddr * 0x9E3779B97F4A7C15ull) >> (64 - STUB_CAP_LOG2);
    StubEnt *e = NULL;
    for (uint32_t i = 0; i < STUB_CAP; i++) {
        e = &xstubs[(h + i) & (STUB_CAP - 1)];
        if (e->g == gaddr || !e->g) break;
    }
    if (e->g != gaddr) {
        if (e->g || xstub_used + XSTUB_SIZE > XSTUB_REGION) { pthread_mutex_unlock(&stub_lock); return gaddr; } // full: the fault path still works
        uint8_t *p = xstub_region + xstub_used; xstub_used += XSTUB_SIZE;
        uint64_t entry = (uint64_t)a64_fault_entry;
        p[0] = 0x49; p[1] = 0xBB; memcpy(p + 2, &gaddr, 8);        // movabs r11, gaddr
        p[10] = 0xFF; p[11] = 0x25; memset(p + 12, 0, 4);          // jmp *0(%rip)
        memcpy(p + 16, &entry, 8);
        e->g = gaddr; e->h = (uint64_t)p;
    }
    uint64_t r = e->h;
    pthread_mutex_unlock(&stub_lock);
    return r;
}

uint64_t abi_guest_for_stub(uint64_t h);
static uint64_t guest_for_any_stub(uint64_t h) {
    if (stub_region && h >= (uint64_t)stub_region && h < (uint64_t)stub_region + stub_used) { uint64_t g; memcpy(&g, (void *)(h + 2), 8); return g; }
    if (xstub_region && h >= (uint64_t)xstub_region && h < (uint64_t)xstub_region + xstub_used) { uint64_t g; memcpy(&g, (void *)(h + 2), 8); return g; }
    return abi_guest_for_stub(h);
}
uint64_t bridge_guest_for_stub(uint64_t h) { return guest_for_any_stub(h); }

// Blocks: a guest block passed to native code has an arm64 invoke pointer (and
// maybe copy/dispose helpers). Swap them for native stubs, in place.
struct gblock_desc { uint64_t reserved, size, copy, dispose; };
struct gblock { uint64_t isa; int32_t flags, reserved; uint64_t invoke; struct gblock_desc *desc; };
#define BLK_HAS_COPY (1 << 25)
#define BLK_HAS_SIG  (1 << 30)
static uint64_t blk_isa[3];
static void make_writable(void *p, size_t n) {
    uint64_t pg = (uint64_t)p & ~0x3fffull; mprotect((void *)pg, ((uint64_t)p + n - pg + 0x3fff) & ~0x3fffull, PROT_READ | PROT_WRITE);
}
static int maybe_block_c(CPU *c, uint64_t v);
static int maybe_block(uint64_t v) { return maybe_block_c(cur_cpu, v); }
static int maybe_block_c(CPU *c, uint64_t v) {
    int on_stack = c && v >= c->stack_lo && v <= c->stack_hi - 32;
    if (!on_stack && !image_for_addr(v)) return 0;
    if (v & 7) return 0;
    struct gblock *b = (struct gblock *)v;
    if (!blk_isa[0]) {
        blk_isa[0] = (uint64_t)dlsym(RTLD_DEFAULT, "_NSConcreteStackBlock");
        blk_isa[1] = (uint64_t)dlsym(RTLD_DEFAULT, "_NSConcreteGlobalBlock");
        blk_isa[2] = (uint64_t)dlsym(RTLD_DEFAULT, "_NSConcreteMallocBlock");
    }
    if (!b->isa || (b->isa != blk_isa[0] && b->isa != blk_isa[1] && b->isa != blk_isa[2])) return 0;
    if (!is_guest_text(b->invoke)) return 1;
    const char *sig = NULL;
    struct gblock_desc *d = b->desc;
    if (d) {
        uint64_t *after = (uint64_t *)(d + 1) - ((b->flags & BLK_HAS_COPY) ? 0 : 2);
        if (b->flags & BLK_HAS_SIG) sig = (const char *)after[0];
        if ((b->flags & BLK_HAS_COPY) && (is_guest_text(d->copy) || is_guest_text(d->dispose))) {
            make_writable(&d->copy, 16);
            if (is_guest_text(d->copy)) d->copy = bridge_host_ptr_for_guest_fn(d->copy);
            if (is_guest_text(d->dispose)) d->dispose = bridge_host_ptr_for_guest_fn(d->dispose);
        }
    }
    Sig *sg = sig ? sig_parse(sig) : NULL;
    uint64_t stub = sg && abi_needs_marshal(sg) ? abi_host_stub(b->invoke, sg) : bridge_host_ptr_for_guest_fn(b->invoke);
    if (!on_stack) make_writable(&b->invoke, 8);
    b->invoke = stub;
    return 1;
}
static uint64_t host_call_ints_fwd(void *fn, const uint64_t *args, int n);
// __block variables with object/block type carry keep/destroy helpers that native
// _Block_byref_copy calls directly.
static void fix_byref(uint64_t v) {
    if (!v || (v & 7)) return;
    struct { uint64_t isa, forwarding; int32_t flags; uint32_t size; uint64_t keep, destroy; } *b = (void *)v;
    if (!(b->flags & (1 << 25))) return;
    if (is_guest_text(b->keep)) b->keep = bridge_host_ptr_for_guest_fn(b->keep);
    if (is_guest_text(b->destroy)) b->destroy = bridge_host_ptr_for_guest_fn(b->destroy);
}
static void h_Block_object_assign(CPU *c) {
    int flags = (int)c->x[2];
    if (flags & 8) fix_byref(c->x[1]);             // BLOCK_FIELD_IS_BYREF
    else if ((flags & 7) == 7) maybe_block(c->x[1]); // BLOCK_FIELD_IS_BLOCK
    static void (*fn)(void *, const void *, int);
    if (!fn) fn = dlsym(RTLD_DEFAULT, "_Block_object_assign");
    uint64_t args[3] = { c->x[0], c->x[1], c->x[2] };
    host_call_ints_fwd((void *)fn, args, 3);
}

// Fast rejection for argument scanning: the smallest range holding every guest image (widened as
// images are added; it only grows, so a stale view is merely less tight). A value outside it and
// outside the guest stack is neither guest code nor a guest block, so conv_arg would return it
// unchanged.
uint64_t a64_hull_lo = ~0ull, a64_hull_hi; int a64_hull_n;
#define hull_lo a64_hull_lo
#define hull_hi a64_hull_hi
#define hull_n a64_hull_n
void a64_hull_update(void) {
    int n = __atomic_load_n(&g_nimages, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++) {
        Image *im = g_images[i];
        uint64_t lo = (uint64_t)im->map, hi = lo + im->maplen;
        if (im->text_lo < lo) lo = im->text_lo;
        if (im->text_hi > hi) hi = im->text_hi;
        uint64_t o = __atomic_load_n(&hull_lo, __ATOMIC_RELAXED);
        while (lo < o && !__atomic_compare_exchange_n(&hull_lo, &o, lo, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { }
        o = __atomic_load_n(&hull_hi, __ATOMIC_RELAXED);
        while (hi > o && !__atomic_compare_exchange_n(&hull_hi, &o, hi, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { }
    }
    __atomic_store_n(&hull_n, n, __ATOMIC_RELEASE);
}
static inline int maybe_guest_ptr(CPU *c, uint64_t v) {
    if (__builtin_expect(__atomic_load_n(&hull_n, __ATOMIC_ACQUIRE) != g_nimages, 0)) a64_hull_update();
    return (v >= __atomic_load_n(&hull_lo, __ATOMIC_RELAXED) && v < __atomic_load_n(&hull_hi, __ATOMIC_RELAXED)) ||
           (v >= c->stack_lo && v <= c->stack_hi);
}

// bridge_prepare_ptr for an argument of a call made by c (c's stack is the one to check)
uint64_t bridge_prepare_arg(CPU *c, uint64_t v) { return maybe_guest_ptr(c, v) ? bridge_prepare_ptr(v) : v; }
uint64_t bridge_prepare_ptr(uint64_t v) {
    if (is_guest_text(v)) return bridge_host_ptr_for_guest_fn(v);
    maybe_block(v);
    return v;
}
#define conv_arg bridge_prepare_ptr

// Addresses inside a guest image's mapping (not merely inside the hull, which can take in heap
// memory between images) that conv_arg returned unchanged: data such as CFSTR constants and C
// strings, or a global block already converted. What lies at an image address does not turn into
// code or a new block later, so the answer is kept (a direct-mapped table of single words: a
// racing write loses an entry, never corrupts one). Heap addresses are never kept: a freed
// buffer's address can come back as a new block.
static uint64_t g_noconv[4096];
static inline uint64_t conv_image(uint64_t v) {
    uint64_t *e = &g_noconv[(v >> 3) * 0x9E3779B97F4A7C15ull >> 52];
    if (__atomic_load_n(e, __ATOMIC_RELAXED) == v) return v;
    uint64_t w = conv_arg(v);
    if (w == v && image_for_addr(v)) __atomic_store_n(e, v, __ATOMIC_RELAXED);
    return w;
}

// ---------------------------------------------------------------- indirect-result (sret) detection
// arm64 passes the address for a large returned value in x8; x86_64 passes it as
// a hidden first argument. x8 is not otherwise an argument register, so if guest
// code writes x8 right before a call without reading it, it is the sret pointer.
// classify one instruction: returns 1 = writes x8, 2 = reads x8, 3 = control flow, 0 = neither
static int x8_use(uint32_t in) {
    uint32_t op0 = (in >> 25) & 0xf;
    int Rd = in & 31, Rn = (in >> 5) & 31, Rm = (in >> 16) & 31, Ra = (in >> 10) & 31;
    if (op0 == 0xa || op0 == 0xb) return 3;                    // branches & system
    if (op0 == 0x8 || op0 == 0x9) {                            // data-processing immediate
        int k = (in >> 23) & 7;
        if (k >= 2 && Rn == 8 && !(k == 5)) return 2;          // MOVZ/MOVN/MOVK (k=5) have no Rn
        if (k == 5 && ((in >> 29) & 3) == 3 && Rd == 8) return 2; // MOVK reads Rd
        if (k == 6 && ((in >> 29) & 3) == 1 && Rd == 8) return 2; // BFM reads Rd
        if (k == 7 && (Rn == 8 || Rm == 8)) return 2;
        return Rd == 8 ? 1 : 0;
    }
    if (op0 == 0x5 || op0 == 0xd) {                            // data-processing register
        if (Rn == 8 || Rm == 8) return 2;
        if (((in >> 24) & 0x1f) == 0x1b && Ra == 8) return 2;  // 3-source
        return Rd == 8 ? 1 : 0;
    }
    if (op0 == 0x7 || op0 == 0xf) {                            // FP/SIMD data processing
        if ((in & 0x7f200000) == 0x1e200000 && ((in >> 10) & 0x3f) == 0) { // FP<->GPR
            int opc = (in >> 16) & 7;
            if (opc == 2 || opc == 3 || opc == 7) return Rn == 8 ? 2 : 0;
            return Rd == 8 ? 1 : 0;
        }
        return 0;
    }
    // loads and stores
    int V = (in >> 26) & 1;
    int base = Rn;
    if (((in >> 27) & 7) == 3 && ((in >> 24) & 3) == 0) return (!V && Rd == 8) ? 1 : 0; // literal load
    if (base == 8) return 2;
    int isload;
    if (((in >> 27) & 7) == 5) {                               // pair
        isload = (in >> 22) & 1;
        if (!V && (Rd == 8 || Ra == 8)) return isload ? 1 : 2;
        return 0;
    }
    if ((in & 0x3f000000) == 0x08000000) { if (Rd == 8 || Rm == 8 || Ra == 8) return 2; return 0; }
    if (((in >> 27) & 7) == 7) {
        if (!(in >> 24 & 1) && (in >> 21 & 1) && ((in >> 10) & 3) == 2 && Rm == 8) return 2; // register offset
        if (!(in >> 24 & 1) && (in >> 21 & 1) && ((in >> 10) & 3) == 0) // LSE atomics (LDADD/SWP/...): Rs read, Rt written
            return V ? 0 : Rm == 8 ? 2 : Rd == 8 ? 1 : 0;
        isload = ((in >> 22) & 3) != 0;
        if (!V && Rd == 8) return isload ? 1 : 2;
        return 0;
    }
    return 0;
}

typedef struct { uint64_t key; int val; } SiteEnt;
#define SITE_CAP 16384
static SiteEnt sites[SITE_CAP];
static pthread_mutex_t site_lock = PTHREAD_MUTEX_INITIALIZER;
// Lookups are lock-free (an entry's value is written before its key, and keys never change);
// insertions and updates take the lock.
static int site_cache(uint64_t key, int val) { // val < 0: lookup
    uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> 50; int r = -1;
    if (val < 0) {
        for (int i = 0; i < SITE_CAP; i++) {
            SiteEnt *e = &sites[(h + i) & (SITE_CAP - 1)];
            uint64_t k = __atomic_load_n(&e->key, __ATOMIC_ACQUIRE);
            if (k == key) return __atomic_load_n(&e->val, __ATOMIC_RELAXED);
            if (!k) return -1;
        }
        return -1;
    }
    pthread_mutex_lock(&site_lock);
    for (int i = 0; i < SITE_CAP; i++) {
        SiteEnt *e = &sites[(h + i) & (SITE_CAP - 1)];
        if (e->key == key) { __atomic_store_n(&e->val, val, __ATOMIC_RELAXED); r = val; break; }
        if (!e->key) { e->val = val; __atomic_store_n(&e->key, key, __ATOMIC_RELEASE); r = val; break; }
    }
    pthread_mutex_unlock(&site_lock);
    return r;
}

// Does the guest call that returns to `lr` pass an sret pointer in x8?
static int call_site_has_sret(uint64_t lr) {
    if (!is_guest_text(lr - 4)) return 0;
    int r = site_cache(lr, -1); if (r >= 0) return r;
    uint32_t call = *(uint32_t *)(lr - 4);
    int is_call = (call >> 26) == 0x25 || (call & 0xfffffc1f) == 0xd63f0000;
    if ((call & 0xfffffc1f) == 0xd63f0000 && ((call >> 5) & 31) == 8) is_call = 0; // blr x8: x8 is the target
    r = 0;
    if (is_call) {
        uint64_t p = lr - 8;
        for (int i = 0; i < 24 && is_guest_text(p); i++, p -= 4) {
            int u = x8_use(*(uint32_t *)p);
            if (u == 1) { r = 1; break; }
            if (u) break;
        }
    }
    site_cache(lr, r);
    return r;
}

// Does this guest function expect an sret pointer in x8 (reads x8 before writing it)?
static uint64_t sret_last;   // the last answer: function address | result << 63
static int guest_fn_takes_sret(uint64_t fn) {
    uint64_t l = __atomic_load_n(&sret_last, __ATOMIC_RELAXED);
    if ((l & ~(1ull << 63)) == fn) return (int)(l >> 63);
    int r = site_cache(fn | 1ull << 63, -1);
    if (r >= 0) { __atomic_store_n(&sret_last, fn | (uint64_t)r << 63, __ATOMIC_RELAXED); return r; }
    r = 0;
    uint64_t p = fn;
    for (int i = 0; i < 48 && is_guest_text(p); i++, p += 4) {
        uint32_t in = *(uint32_t *)p;
        int u = x8_use(in);
        if (u == 2) { r = 1; break; }
        if (u == 1 || u == 3) {
            // a BL (call) before any x8 use means x8 is not an argument; plain branches end the scan too
            break;
        }
    }
    site_cache(fn | 1ull << 63, r);
    return r;
}

// ---------------------------------------------------------------- generic host call
static uint64_t host_call_ints(void *fn, const uint64_t *args, int n);
static uint64_t host_call_ints_fwd(void *fn, const uint64_t *args, int n) { return host_call_ints(fn, args, n); }
static uint64_t host_call_ints(void *fn, const uint64_t *args, int n) {
    HostCtx ctx; memset(&ctx, 0, sizeof ctx);
    for (int i = 0; i < n && i < 6; i++) ctx.i[i] = args[i];
    ctx.nstk = n > 6 ? n - 6 : 0;
    if (ctx.nstk > 64) ctx.nstk = 64;
    for (uint64_t i = 0; i < ctx.nstk; i++) ctx.stk[i] = args[6 + i];
    a64_hostcall_safe(fn, &ctx);
    return ctx.rax;
}

// Is the native function at `fn` Swift code (so it may take guest closures as raw
// code pointers)? Bound imports are classified by name; other addresses (witness
// and vtable entries of native types) by the library they live in.
static int host_fn_is_swift(uint64_t fn) {
    int r = site_cache(fn | 1ull << 61, -1); if (r >= 0) return r;
    Dl_info di; r = 0;
    if (dladdr((void *)fn, &di)) {
        if (di.dli_fname && (strstr(di.dli_fname, "/libswift") || strstr(di.dli_fname, "/usr/lib/swift/"))) r = 1;
        else if (di.dli_sname && di.dli_saddr == (void *)fn && !strncmp(di.dli_sname, "$s", 2)) r = 1;
    }
    site_cache(fn | 1ull << 61, r);
    return r;
}

#define HOST_STACK_WORDS 48   // guest stack words passed on to unsignatured native calls

// A64RUN_LOG=3: show the arguments that are readable, printable C strings.
static void log_str_args(CPU *c) {
    for (int i = 0; i < 4; i++) {
        uint64_t v = c->x[i];
        if (v < 0x10000 || v >> 48) continue;
        char raw[160]; size_t got = 0;
        while (got < sizeof raw - 1) {     // copy page by page; stop at an unreadable page
            uint64_t a = v + got, pg_end = (a | 4095) + 1;
            vm_size_t want = (vm_size_t)(pg_end - a), outn = 0;
            if (want > sizeof raw - 1 - got) want = sizeof raw - 1 - got;
            if (vm_read_overwrite(mach_task_self(), a, want, (vm_address_t)(raw + got), &outn) != KERN_SUCCESS || !outn) break;
            got += outn;
            if (memchr(raw, 0, got)) break;
        }
        int n = 0;
        for (; n < (int)got; n++) {
            unsigned char ch = (unsigned char)raw[n];
            if (!ch) break;
            if (ch < 0x20 && ch != '\t' && ch != '\n') { n = -1; break; }
        }
        if (n < 2) continue;
        raw[n] = 0;
        fprintf(stderr, "[a64run]    x%d=\"%s\"%s\n", i, raw, n == (int)sizeof raw - 1 ? "..." : "");
    }
}

// A function with a call plan (HostPlan, set_plan): its arguments go straight from the guest
// registers (and stack) to the native ones; only the parameters that may hold guest code or a
// block are looked at, and the result is extended as the arm64 caller expects (Apple: to 32 bits
// for the small types; to 64 here, as abi_call_host does).
static inline uint64_t plan_ptr(CPU *c, uint64_t v) {
    if (!maybe_guest_ptr(c, v)) return v;
    if (v >= c->stack_lo && v <= c->stack_hi) { maybe_block_c(c, v); return v; }   // the guest stack holds no code
    return conv_image(v);
}
// The argument registers that may hold guest code or a block, converted where they are (x0-x5
// are not preserved across a call, so the guest cannot tell).
void bridge_plan_args(CPU *c, const HostPlan *p) {
    for (int i = 0; i < 6; i++) if (p->chk >> i & 1) { uint64_t v = c->x[i], w = plan_ptr(c, v); if (w != v) c->x[i] = w; }
}
void bridge_plan_arg(CPU *c, int i) { uint64_t v = c->x[i], w = plan_ptr(c, v); if (w != v) c->x[i] = w; }
// Plan entry stubs (HostPlan.stub): mov rax, rdi; the argument registers from the CPU struct at rax;
// jmp fn. Frameless, so an exception thrown by fn unwinds straight into a64_plan_entry.
static uint8_t *pstub_region; static size_t pstub_used;
#define PSTUB_SIZE 128
#define PSTUB_REGION ((size_t)32768 * PSTUB_SIZE)
static void *plan_stub(uint64_t fn, const HostPlan *p) {
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    if (!pstub_region) {
        void *m = mmap(NULL, PSTUB_REGION, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANON | MAP_PRIVATE | MAP_JIT, -1, 0);
        pstub_region = m == MAP_FAILED ? NULL : m;
    }
    if (!pstub_region || pstub_used + PSTUB_SIZE > PSTUB_REGION) { pthread_mutex_unlock(&lock); return NULL; }
    uint8_t *q = pstub_region + pstub_used, *b = q; pstub_used += PSTUB_SIZE;
    pthread_mutex_unlock(&lock);
    static const uint8_t ireg[6] = { 7, 6, 2, 1, 8, 9 };   // rdi rsi rdx rcx r8 r9
    *q++ = 0x48; *q++ = 0x89; *q++ = 0xF8;                  // mov rax, rdi
    for (int k = 0; k < p->nint && k < 6; k++) {           // mov reg, [rax + x_k]
        int32_t d = (int32_t)offsetof(CPU, x) + 8 * k;
        *q++ = (uint8_t)(0x48 | (ireg[k] >= 8 ? 4 : 0)); *q++ = 0x8B; *q++ = (uint8_t)(0x80 | ((ireg[k] & 7) << 3));
        memcpy(q, &d, 4); q += 4;
    }
    for (int k = 0; k < p->nflt && k < 8; k++) {           // movq xmmk, [rax + v_k]
        int32_t d = (int32_t)(offsetof(CPU, vr) + 16 * k);
        *q++ = 0xF3; *q++ = 0x0F; *q++ = 0x7E; *q++ = (uint8_t)(0x80 | (k << 3));
        memcpy(q, &d, 4); q += 4;
    }
    *q++ = 0x49; *q++ = 0xBB; memcpy(q, &fn, 8); q += 8;     // mov r11, fn
    *q++ = 0x41; *q++ = 0xFF; *q++ = 0xE3;                  // jmp r11
    return b;
}

static __attribute__((noinline)) int plan_call(CPU *c, uint64_t fn, const HostPlan *p) {
    HostCtx ctx;
    for (int i = 0; i < 6; i++) ctx.i[i] = c->x[i];
    if (__builtin_expect(p->chk, 0))
        for (int i = 0; i < 6; i++) if (p->chk >> i & 1) ctx.i[i] = plan_ptr(c, ctx.i[i]);
    for (int i = 0; i < 8; i++) ctx.f[i] = c->vr[i].d[0];
    ctx.nstk = p->nstk;
    for (int k = 0; k < p->nstk; k++) {
        uint64_t v;
        switch (p->stk[k].src) {
        case PS_X: v = c->x[p->stk[k].off]; break;
        case PS_V: v = c->vr[p->stk[k].off].d[0]; break;
        default: {
            const uint8_t *a = (const uint8_t *)(c->sp + p->stk[k].off);
            switch (p->stk[k].size) {
            case 1: v = p->stk[k].sign ? (uint64_t)(int64_t)*(const int8_t *)a : *a; break;
            case 2: { uint16_t h; memcpy(&h, a, 2); v = p->stk[k].sign ? (uint64_t)(int64_t)(int16_t)h : h; break; }
            case 4: { uint32_t w; memcpy(&w, a, 4); v = p->stk[k].sign ? (uint64_t)(int64_t)(int32_t)w : w; break; }
            default: memcpy(&v, a, 8); break;
            }
        } }
        if (p->stk[k].chk) v = plan_ptr(c, v);
        ctx.stk[k] = v;
    }
    a64_hostcall_safe((void *)fn, &ctx);
    uint64_t r = ctx.rax;
    switch (p->ret) {
    case PR_PTR: { uint64_t g0 = guest_for_any_stub(r); if (g0) r = g0; break; }   // a guest function handed back
    case PR_I32S: r = (uint64_t)(int64_t)(int32_t)r; break;
    case PR_I32U: r = (uint32_t)r; break;
    case PR_I16S: r = (uint64_t)(int64_t)(int16_t)r; break;
    case PR_I16U: r = (uint16_t)r; break;
    case PR_I8S: r = (uint64_t)(int64_t)(int8_t)r; break;
    case PR_I8U: r = (uint8_t)r; break;
    default: break;
    }
    c->x[0] = r; c->x[1] = ctx.rdx;
    memset(&c->vr[0], 0, 16);
    if (p->ret == PR_F32) c->vr[0].s[0] = (uint32_t)ctx.xmm0; else c->vr[0].d[0] = ctx.xmm0;
    memset(&c->vr[1], 0, 16); c->vr[1].d[0] = ctx.xmm1;
    return 0;
}

// A64RUN_JIT_STATS=1 (or A64RUN_HOST_STATS=1): calls through bridge_host_call per host function and
// path, printed at exit (calls translated code makes straight to a pure function are not counted).
enum { HS_PLAN, HS_SPECIAL, HS_SIG, HS_GENERIC, HS_SWIFT, HS_N };
typedef struct { uint64_t fn, n[HS_N]; } HostStat;
#define HSTAT_CAP 4096
static HostStat *g_hstat; static int g_hstat_on = -1;
static void hstat_report(void) {
    uint64_t tot[HS_N] = {0}; int nz = 0;
    for (int i = 0; i < HSTAT_CAP; i++) if (g_hstat[i].fn) { nz++; for (int k = 0; k < HS_N; k++) tot[k] += g_hstat[i].n[k]; }
    fprintf(stderr, "a64run host calls: %llu plan, %llu special, %llu signature, %llu generic, %llu generic swift (%d functions)\n",
            (unsigned long long)tot[0], (unsigned long long)tot[1], (unsigned long long)tot[2], (unsigned long long)tot[3], (unsigned long long)tot[4], nz);
    for (int r = 0; r < 25; r++) {
        int best = -1; uint64_t bn = 0;
        for (int i = 0; i < HSTAT_CAP; i++) {
            uint64_t n = 0; for (int k = 0; k < HS_N; k++) n += g_hstat[i].n[k];
            if (g_hstat[i].fn && n > bn) { bn = n; best = i; }
        }
        if (best < 0) break;
        HostStat *h = &g_hstat[best];
        Special *sp = special_slot(h->fn, 0); Dl_info di;
        const char *nm = sp && sp->name ? sp->name : dladdr((void *)h->fn, &di) && di.dli_sname ? di.dli_sname : "?";
        static const char *const pn[HS_N] = { "plan", "special", "signature", "generic", "swift" };
        int k = 0; for (int j = 1; j < HS_N; j++) if (h->n[j] > h->n[k]) k = j;
        fprintf(stderr, "  %12llu  %-9s %s\n", (unsigned long long)bn, pn[k], nm);
        h->fn = 0;
    }
}
// Set up once by bridge_init, before any guest code (or thread) runs: the table is in place before
// the switch turns on, so no thread can see the switch on and the table missing.
static void hstat_init(void) {
    if (getenv("A64RUN_JIT_STATS") || getenv("A64RUN_JITSTATS") || getenv("A64RUN_HOST_STATS")) {
        g_hstat = calloc(HSTAT_CAP, sizeof *g_hstat);
        if (g_hstat) { atexit(hstat_report); __atomic_store_n(&g_hstat_on, 1, __ATOMIC_RELEASE); return; }
    }
    __atomic_store_n(&g_hstat_on, 0, __ATOMIC_RELEASE);
}
static __attribute__((noinline)) void hstat_count(uint64_t fn, int path) {
    if (__atomic_load_n(&g_hstat_on, __ATOMIC_ACQUIRE) <= 0) return;   // (not set up yet, or off)
    uint64_t h = (fn * 0x9E3779B97F4A7C15ull) >> 52;
    for (int i = 0; i < HSTAT_CAP; i++) {
        HostStat *e = &g_hstat[(h + i) & (HSTAT_CAP - 1)];
        uint64_t k = __atomic_load_n(&e->fn, __ATOMIC_RELAXED);
        if (!k && __atomic_compare_exchange_n(&e->fn, &k, fn, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) k = fn;
        if (k == fn) { __atomic_add_fetch(&e->n[path], 1, __ATOMIC_RELAXED); return; }
    }
}
#define HSTAT(fn, path) do { if (__builtin_expect(g_hstat_on != 0, 0)) hstat_count(fn, path); } while (0)

static int host_call_generic(CPU *c, uint64_t fn, Special *s);
// The hot path stays small (the generic call's large frame is out of line): the FP environment
// and pending-exception checks are inline, and so are the stub and table lookups.
int bridge_host_call(CPU *c, uint64_t fn) {
    if (__builtin_expect((c->fpcr & A64_FPCR_HOST) | a64_fpcr_touched, 0)) a64_fp_sync(c);
    int r;
    uint64_t g = guest_for_any_stub(fn);
    Special *s;
    if (g) { c->pc = g; r = 1; }      // our own stub around guest code: run it directly
    else if ((s = special_slot(fn, 0)) && s->plan && !s->fn && !s->sig && !g_log_calls) {
        HSTAT(fn, HS_PLAN);
        if (s->plan->stub) return a64_plan_entry(c, s->plan);   // (which takes a pending exception itself)
        r = plan_call(c, fn, s->plan);
    }
    else if (s && s->fn) { HSTAT(fn, HS_SPECIAL); c->pc = fn; s->fn(c); r = c->pc != fn; }
    else r = host_call_generic(c, fn, s);
    if (__builtin_expect(__atomic_load_n(&a64_any_pending, __ATOMIC_RELAXED), 0) && exc_take_pending(c)) return 1;
    return r;
}
static __attribute__((noinline)) int host_call_generic(CPU *c, uint64_t fn, Special *s) {
    if (s && s->sig) {
        HSTAT(fn, HS_SIG);
        if (g_log_calls) fprintf(stderr, "[a64run] -> %s (marshalled)\n", s->name ? s->name : "?");
        abi_call_host(c, fn, s->sig, s->sig ? s->nfixed : -1); return 0;
    }
    uint64_t this_ptr = c->x[0];
    if (g_log_calls) {
        if (g_log_calls > 1) fprintf(stderr, "[a64run]    before: x0=%llx x19=%llx x20=%llx\n", (unsigned long long)c->x[0], (unsigned long long)c->x[19], (unsigned long long)c->x[20]);
        Dl_info di; if (dladdr((void *)fn, &di) && di.dli_sname) fprintf(stderr, "[a64run] -> %s\n", di.dli_sname);
        else fprintf(stderr, "[a64run] -> %p\n", (void *)fn);
        if (g_log_calls > 2) log_str_args(c);
    }
    HostCtx ctx;
    uint64_t ints[9]; int ni = 0;
    // Swift functions get guest code pointers as they are (a closure's function and
    // its context travel separately; a C callback stub would drop swiftself). If
    // native code calls one, the fault handler runs it with the right convention.
    int swift = (s && s->swift) || host_fn_is_swift(fn);
    HSTAT(fn, swift ? HS_SWIFT : HS_GENERIC);
    // C functions with struct results are described by the signature table; this
    // heuristic only covers C++ (mangled) host functions returning classes by value.
    if (s && s->cxx && call_site_has_sret(c->x[30])) ints[ni++] = c->x[8];
    for (int i = 0; i < 8; i++) {
        uint64_t v = c->x[i];
        if (maybe_guest_ptr(c, v)) {
            if (v >= c->stack_lo && v <= c->stack_hi) maybe_block_c(c, v);   // the guest stack holds no code
            else if (!swift) v = conv_image(v);
            else if (is_guest_text(v)) v = bridge_any_stub(v);
            else maybe_block_c(c, v);
        }
        ints[ni++] = v;
    }
    // The size of the caller's outgoing argument area is unknown: pass a generous
    // part of the guest stack (Swift initializers such as DateComponents' take
    // dozens of scalars). Stay inside the guest stack when sp is in it.
    const uint64_t *gs = (const uint64_t *)c->sp;
    int nw = HOST_STACK_WORDS;
    if (c->sp >= c->stack_lo && c->sp < c->stack_hi && (c->stack_hi - c->sp) / 8 < (uint64_t)nw) nw = (int)((c->stack_hi - c->sp) / 8);
    // The caller's outgoing argument area lies below its frame record: on Darwin x29 always
    // addresses a valid frame record (of the caller, or of an ancestor when the caller is
    // frameless), so no argument is at or above x29. (Swift async frames tag x29 with bit 60:
    // outside the range, the full count stays.) Most calls copy a few words instead of 48.
    // Code that uses x29 as a scratch register (hand-written assembly) breaks that rule, so the
    // bound is taken only when x29 looks like a frame record: the saved frame pointer ends the
    // chain or lies above it (inside the guest stack), and the saved return address is guest code
    // (or the end of a host->guest call).
    uint64_t fp = c->x[29];
    if (fp >= c->sp && fp < c->sp + (uint64_t)nw * 8 && !(fp & 15)) {
        uint64_t sfp = ((const uint64_t *)fp)[0], slr = ((const uint64_t *)fp)[1];
        int in_stk = c->sp >= c->stack_lo && c->sp < c->stack_hi;
        if ((sfp == 0 || (sfp > fp && !(sfp & 7) && (!in_stk || sfp <= c->stack_hi))) &&
            (slr - c->code_lo < c->code_hi - c->code_lo || slr == A64_MAGIC_RET || is_guest_text(slr)))
            nw = (int)((fp - c->sp) / 8);
    }
    for (int i = 0; i < 6; i++) ctx.i[i] = ints[i];
    for (int k = 6; k < ni; k++) ctx.stk[k - 6] = ints[k];
    memcpy(&ctx.stk[ni - 6], gs, (size_t)nw * 8);   // the guest stack words, copied once
    ctx.nstk = ni - 6 + nw;
    for (int i = 0; i < 8; i++) ctx.f[i] = c->vr[i].d[0];
    // The Swift calling convention's extra registers. Harmless for C functions:
    // r12-r14 are callee-saved there and rax only bounds the vector registers of a
    // variadic call (which these generic calls never pass).
    ctx.r12 = c->x[21]; ctx.r13 = c->x[20]; ctx.r14 = c->x[22]; ctx.rax_in = c->x[8];
    a64_hostcall_swift_safe((void *)fn, &ctx);
    if (g_log_calls > 1) fprintf(stderr, "[a64run]    (x0=%llx x1=%llx) = %llx  lr=%llx sp=%llx\n", (unsigned long long)ctx.i[0], (unsigned long long)ctx.i[1], (unsigned long long)ctx.rax, (unsigned long long)c->x[30], (unsigned long long)c->sp);
    c->x[0] = ctx.rax; c->x[1] = ctx.rdx; c->x[2] = ctx.rcx; c->x[3] = ctx.r8;
    { uint64_t g0 = guest_for_any_stub(ctx.rax); if (g0) c->x[0] = g0; }   // a guest function handed back
    c->x[21] = ctx.r12_out;
    if (s && s->ret_this) c->x[0] = this_ptr; // arm64 C++ ctors/dtors return this
    memset(&c->vr[0], 0, 16); c->vr[0].d[0] = ctx.xmm0;
    memset(&c->vr[1], 0, 16); c->vr[1].d[0] = ctx.xmm1;
    memset(&c->vr[2], 0, 16); c->vr[2].d[0] = ctx.xmm2;
    memset(&c->vr[3], 0, 16); c->vr[3].d[0] = ctx.xmm3;
    return 0;
}

// ---------------------------------------------------------------- native -> guest through a fault
// Guest images are mapped without execute permission. When native code calls (or
// jumps to) guest code through a pointer it got some other way than a callback
// stub - a Swift value/protocol witness table, a vtable, a metadata accessor
// reached through a relative pointer, an Objective-C IMP of a Swift class - the
// fetch faults. bridge_fault resumes at a64_fault_entry, which takes the
// arguments in the C and Swift conventions at once and runs the guest function.
static int guest_fault_handler(int sig, void *info, void *uc);

// Calling convention of the guest function at `g`: 0 C (or Objective-C), 1 swiftcc,
// 2 swifttailcc (async functions and their partial functions). Decided from the
// symbol table; without a symbol, functions in Swift images are taken as swiftcc.
enum { CONV_C, CONV_SWIFT, CONV_SWIFTTAIL };
// Does a demangled Swift name describe an async function? Only the function's own
// type counts: the entity comes first and its context follows a top-level " in ",
// so a closure or local type inside an async function, or a function that merely
// takes an async closure (parenthesized), is not async. For thunks ("... from A to
// B") the type converted to decides.
static int demangled_is_async(const char *d) {
    int depth = 0, seen = 0, verdict = -1;
    for (const char *p = d; *p; p++) {
        if (p[0] == '-' && p[1] == '>') {
            if (depth == 0 && verdict < 0) verdict = seen;   // the result type follows
            p++; continue;
        }
        char ch = *p;
        if (ch == '(' || ch == '[' || ch == '<' || ch == '{') { depth++; continue; }
        if (ch == ')' || ch == ']' || ch == '>' || ch == '}') { if (depth) depth--; continue; }
        if (depth || ch != ' ') continue;
        if (!strncmp(p, " in ", 4)) break;
        if (!strncmp(p, " to ", 4)) { seen = 0; verdict = -1; continue; }
        if ((!strncmp(p, " async", 6) && (p[6] == ' ' || !p[6])) || (!strncmp(p, " @async", 7) && (p[7] == ' ' || !p[7])))
            seen = 1;
    }
    return verdict >= 0 ? verdict : seen;
}
static int swift_name_is_async(const char *n) {
    size_t l = strlen(n);
    // async partial functions: ...TQ<n>_ (await resume) and ...TY<n>_ (suspend resume)
    if (l > 4 && n[l - 1] == '_') {
        const char *p = n + l - 2;
        while (p > n && p[0] >= '0' && p[0] <= '9') p--;
        if (p > n + 1 && p[-1] == 'T' && (p[0] == 'Q' || p[0] == 'Y')) return 1;
    }
    static char *(*demangle)(const char *, size_t, char *, size_t *, uint32_t);
    static int looked;
    if (!looked) { demangle = (char *(*)(const char *, size_t, char *, size_t *, uint32_t))dlsym(RTLD_DEFAULT, "swift_demangle"); looked = 1; }
    if (!demangle) return 0;
    const char *m = n[0] == '_' ? n + 1 : n;
    char *d = demangle(m, strlen(m), NULL, NULL, 0);
    if (!d) return 0;
    int r = demangled_is_async(d);
    if (g_log_calls > 1) fprintf(stderr, "[a64run]    %s: %s%s\n", n, d, r ? " [async]" : "");
    free(d);
    return r;
}
// A reabstraction thunk (<from-type><to-type>TR) whose target impl function type has
// the block (B) or C (C) convention is a block invoke function or a C function pointer.
static int thunk_to_foreign(const char *n) {
    const char *tr = strstr(n, "TR");
    if (!tr) return 0;
    int last = 0;
    for (const char *p = n + 3; p < tr; p++) {
        if (p[0] != 'I' || (p[-1] >= '0' && p[-1] <= '9')) continue;
        const char *q = p + 1; int k = 0;
        while (k < 3 && *q >= 'a' && *q <= 'z') { q++; k++; }
        if (k >= 1 && *q >= 'A' && *q <= 'Z') last = *q;
    }
    return last == 'B' || last == 'C';
}
static int guest_fn_conv(uint64_t g) {
    int r = site_cache(g | 1ull << 62, -1); if (r >= 0) return r;
    uint64_t start = 0;
    const char *n = guest_symbol_at(g, &start);
    if (n && start == g) {
        size_t l = strlen(n);
        if (!strncmp(n, "_$s", 3) || !strncmp(n, "_$S", 3) || !strncmp(n, "_$e", 3)) {
            // Objective-C and C entry points of Swift code ("To" thunks: @objc methods,
            // @convention(c) closures) and block invoke thunks use the C convention.
            if ((l > 2 && !strcmp(n + l - 2, "To")) || thunk_to_foreign(n)) r = CONV_C;
            else r = guest_fn_is_async(g) || swift_name_is_async(n) ? CONV_SWIFTTAIL : CONV_SWIFT;
        } else if (!strncmp(n, "_async_Main", 11)) r = CONV_SWIFTTAIL;   // async top-level code and its partials
        else r = (!strncmp(n, "___swift_", 9) || !strncmp(n, "__swift_", 8)) ? CONV_SWIFT : CONV_C;
    } else {
        Image *im = image_for_code(g);
        r = guest_fn_is_async(g) ? CONV_SWIFTTAIL : im && im->is_swift ? CONV_SWIFT : CONV_C;
    }
    site_cache(g | 1ull << 62, r);
    return r;
}

typedef struct { uint64_t i[6], f[8], rax, r12, r13, r14, pop; } FaultFrame;
void a64_callback_any(uint64_t g, FaultFrame *fr, const uint64_t *stk) {
    CPU *c = a64_thread_cpu();
    GuestArgs a; memset(&a, 0, sizeof a);
    int conv = guest_fn_conv(g), swift = conv != CONV_C;
    // Stack arguments: the callee's argument count is unknown, so pass on a generous
    // part of the caller's frame (reading past it is harmless).
    enum { NSTK = 34 };
    uint64_t ints[6 + NSTK]; for (int i = 0; i < 6; i++) ints[i] = fr->i[i]; for (int i = 0; i < NSTK; i++) ints[6 + i] = stk[i];
    int k = 0;
    uint64_t sret = 0;
    if (swift) a.x8 = fr->rax;                       // swiftcc indirect result: rax <-> x8
    else if (guest_fn_takes_sret(g)) { sret = ints[0]; a.x8 = sret; k = 1; } // C: hidden first argument
    for (int i = 0; i < 8; i++) a.i[i] = ints[k + i];
    a.nstk = NSTK - 2 - k;
    for (int i = 0; i < a.nstk; i++) a.stk[i] = ints[k + 8 + i];
    for (int i = 0; i < 8; i++) a.f[i] = fr->f[i];
    a.x20 = fr->r13; a.x21 = fr->r12; a.x22 = fr->r14;
    if (g_log_calls) {
        const char *n = guest_symbol_at(g, NULL);
        fprintf(stderr, "[a64run] <- native calls guest %s (%s)\n", n ? n : "?", conv == CONV_SWIFTTAIL ? "swifttailcc" : swift ? "swiftcc" : "C");
    }
    guest_invoke(c, g, &a);
    for (int i = 0; i < 4; i++) fr->i[i] = a.ret[i];
    if (sret) fr->i[0] = sret;
    for (int i = 0; i < 4; i++) fr->f[i] = a.fret[i];
    fr->r12 = a.x21_out;
    // x86_64 swifttailcc: the callee pops its argument area, which the caller pads to
    // 16n+8 bytes (8 when every argument is in a register)
    fr->pop = conv == CONV_SWIFTTAIL ? 8 : 0;
}

static uint64_t g_nfaults;
static void report_faults(void) { fprintf(stderr, "a64run: %llu native calls into guest code went through the fault path\n", (unsigned long long)g_nfaults); }
int bridge_fault(int sig, void *info_, void *uc_) {
    (void)sig; (void)info_;
    ucontext_t *uc = uc_;
    if (!uc || !uc->uc_mcontext) return 0;
    uint64_t rip = uc->uc_mcontext->__ss.__rip;
    if (is_guest_text(rip)) {
        if (g_log_calls) {
            __atomic_fetch_add(&g_nfaults, 1, __ATOMIC_RELAXED);
            if (g_log_calls > 1) { const char *n = guest_symbol_at(rip, NULL); fprintf(stderr, "[a64run] fault: native jumped to guest %s\n", n ? n : "?"); }
        }
        uc->uc_mcontext->__ss.__r11 = rip;
        uc->uc_mcontext->__ss.__rip = (uint64_t)a64_fault_entry;
        return 1;
    }
    // a guest load/store in translated code faulted: c->pc as the interpreter would have it
    // (not for a SIGSEGV or SIGBUS sent with kill: sig_dispatch takes those as asynchronous)
    if (!info_ || ((siginfo_t *)info_)->si_code != 0) jit_fix_pc(uc, 1);
    return guest_fault_handler(sig, info_, uc_);
}

// ---------------------------------------------------------------- printf engine
typedef struct { char *p; size_t n, cap; } Buf;
static void bput(Buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2 + 64; b->p = realloc(b->p, b->cap); }
    memcpy(b->p + b->n, s, n); b->n += n; b->p[b->n] = 0;
}
typedef struct { const uint64_t *p; } VA; // guest va_list: 8-byte slots

// withVaList/getVaList called from guest code at -Onone run in the native x86_64
// Swift runtime, which builds an x86_64 va_list (a __va_list_tag inside its
// __VaListBuilder: gp area, fp area, then the overflow words, 176 bytes after the
// start of the register save area). Such a va_list goes to native code as it is.
int a64_is_host_va(uint64_t p) {
    if (!p || (p & 7) || is_guest_text(p)) return 0;
    const uint32_t *w = (const uint32_t *)p;
    uint64_t ovf = *(const uint64_t *)(p + 8), save = *(const uint64_t *)(p + 16);
    return w[0] <= 48 && !(w[0] & 7) && w[1] >= 48 && w[1] <= 176 && !(w[1] & 15) && save && !(save & 7) && ovf == save + 176;
}
static uint64_t va_next(VA *va) { return *va->p++; }

static void bfmt(Buf *b, const char *spec, ...) {
    char tmp[256]; va_list ap; va_start(ap, spec);
    int n = vsnprintf(tmp, sizeof tmp, spec, ap); va_end(ap);
    if (n < (int)sizeof tmp) { bput(b, tmp, n); return; }
    char *big = malloc(n + 1); va_start(ap, spec); vsnprintf(big, n + 1, spec, ap); va_end(ap);
    bput(b, big, n); free(big);
}

// Formats like the host's (FreeBSD-derived) vfprintf. Every Apple arm64 variadic
// argument occupies one 8-byte slot, so positional arguments (%2$d, %1$*3$d) are
// simply slot n-1. As in the host libc, a "%n$" conversion moves the running
// argument index to n (later plain conversions continue from there), "*m$"
// leaves it alone, and an unknown conversion character (including '%' after
// flags or width, and 'm', which Darwin's printf does not implement) prints that
// character with the given width and flags. allow_m: expand %m to strerror
// (syslog semantics).
static void guest_format_ex(Buf *out, const char *fmt, VA *va, int allow_m) {
    int saved_errno = errno;
    if (!out->p) { out->cap = 64; out->p = malloc(64); out->p[0] = 0; }
    if (!fmt) { bput(out, "(null)", 6); return; }
    if (a64_is_host_va((uint64_t)va->p)) {   // a native va_list: let the host format it
        uint64_t tag[3]; int (*vsn)(char *, size_t, const char *, void *) = (int (*)(char *, size_t, const char *, void *))vsnprintf;
        memcpy(tag, va->p, sizeof tag);
        int n = vsn(NULL, 0, fmt, tag);
        if (n > 0) {
            char *t = malloc(n + 1); memcpy(tag, va->p, sizeof tag); vsn(t, n + 1, fmt, tag);
            bput(out, t, n); free(t);
        }
        memcpy((void *)va->p, tag, sizeof tag);
        return;
    }
    const uint64_t *base = va->p;
    int next = 0, maxused = 0;   // 0-based slot index of the next sequential argument
#define NEXTARG() (next >= maxused ? (maxused = next + 1) : 0, base[next++])
#define ARGAT(k) ((k) > maxused ? (maxused = (k)) : 0, base[(k) - 1])
    const char *p = fmt;
    while (*p) {
        if (*p != '%') { const char *q = strchr(p, '%'); size_t n = q ? (size_t)(q - p) : strlen(p); bput(out, p, n); p += n; continue; }
        p++;
        if (*p == '%') { bput(out, "%", 1); p++; continue; }
        char spec[96]; int sl = 0; spec[sl++] = '%';
        // %n$: positional argument
        { const char *t = p; int n = 0; while (*t >= '0' && *t <= '9') n = n * 10 + (*t++ - '0');
          if (*t == '$' && n > 0) { next = n - 1; p = t + 1; } }
        for (;;) {
            if (*p && strchr("-+ #0'", *p)) { if (sl < 40) spec[sl++] = *p; p++; continue; }
            if (*p == '*') {
                p++; const char *t = p; int n = 0; while (*t >= '0' && *t <= '9') n = n * 10 + (*t++ - '0');
                int w;
                if (*t == '$' && n > 0) { w = (int)ARGAT(n); p = t + 1; } else w = (int)NEXTARG();
                if (w < 0) { if (sl < 40) spec[sl++] = '-'; w = w == INT32_MIN ? INT32_MAX : -w; }
                sl += snprintf(spec + sl, 20, "%d", w);
                continue;
            }
            if (*p >= '1' && *p <= '9') { while (*p >= '0' && *p <= '9') { if (sl < 60) spec[sl++] = *p; p++; } continue; }
            break;
        }
        if (*p == '.') {
            p++;
            if (*p == '*') {
                p++; const char *t = p; int n = 0; while (*t >= '0' && *t <= '9') n = n * 10 + (*t++ - '0');
                int pr;
                if (*t == '$' && n > 0) { pr = (int)ARGAT(n); p = t + 1; } else pr = (int)NEXTARG();
                if (pr >= 0) sl += snprintf(spec + sl, 20, ".%d", pr);
            } else { spec[sl++] = '.'; while (*p >= '0' && *p <= '9') { if (sl < 80) spec[sl++] = *p; p++; } }
        }
        int lm = 0; // 0 none, 1 hh, 2 h, 3 l, 4 ll/q/j/z/t, 5 L
        for (;;) {
            if (*p == 'h') { lm = lm == 2 ? 1 : 2; p++; }
            else if (*p == 'l') { lm = lm == 3 ? 4 : 3; p++; }
            else if (*p == 'q' || *p == 'j' || *p == 'z' || *p == 't') { lm = 4; p++; }
            else if (*p == 'L') { lm = 5; p++; }
            else break;
        }
        if (!*p) break;            // incomplete conversion at the end: dropped, as the host does
        char conv = *p++;
        switch (conv) {
        case 'D': lm = 4; conv = 'd'; /* fallthrough */
        case 'd': case 'i': {
            int64_t v = (int64_t)NEXTARG();
            if (lm == 1) v = (signed char)v; else if (lm == 2) v = (short)v; else if (lm == 0) v = (int)v;
            spec[sl++] = 'l'; spec[sl++] = 'l'; spec[sl++] = conv; spec[sl] = 0;
            bfmt(out, spec, (long long)v); break;
        }
        case 'O': case 'U': lm = 4; conv = conv == 'O' ? 'o' : 'u'; /* fallthrough */
        case 'o': case 'u': case 'x': case 'X': {
            uint64_t v = NEXTARG();
            if (lm == 1) v = (unsigned char)v; else if (lm == 2) v = (unsigned short)v; else if (lm == 0) v = (unsigned)v;
            spec[sl++] = 'l'; spec[sl++] = 'l'; spec[sl++] = conv; spec[sl] = 0;
            bfmt(out, spec, (unsigned long long)v); break;
        }
        case 'C': lm = 3; /* fallthrough */
        case 'c':
            if (lm == 3) { spec[sl++] = 'l'; } spec[sl++] = 'c'; spec[sl] = 0;
            bfmt(out, spec, (int)NEXTARG()); break;
        case 'S': lm = 3; /* fallthrough */
        case 's':
            if (lm == 3) { spec[sl++] = 'l'; } spec[sl++] = 's'; spec[sl] = 0;
            bfmt(out, spec, (void *)NEXTARG()); break;
        case 'p': spec[sl++] = 'p'; spec[sl] = 0; bfmt(out, spec, (void *)NEXTARG()); break;
        case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A': {
            uint64_t bits = NEXTARG(); double d; memcpy(&d, &bits, 8);   // long double is double on arm64
            spec[sl++] = conv; spec[sl] = 0; bfmt(out, spec, d); break;
        }
        case 'n': {
            void *ptr = (void *)NEXTARG();
            if (lm == 1) *(signed char *)ptr = (signed char)out->n; else if (lm == 2) *(short *)ptr = (short)out->n;
            else if (lm >= 3) *(long long *)ptr = (long long)out->n; else *(int *)ptr = (int)out->n;
            break;
        }
        default:
            if (conv == 'm' && allow_m) { spec[sl++] = 's'; spec[sl] = 0; bfmt(out, spec, strerror(saved_errno)); break; }
            // the host prints the character itself, padded like %c
            spec[sl++] = 'c'; spec[sl] = 0; bfmt(out, spec, (int)(unsigned char)conv); break;
        }
    }
#undef NEXTARG
#undef ARGAT
    va->p = base + maxused;
}
static void guest_format(Buf *out, const char *fmt, VA *va) { guest_format_ex(out, fmt, va, 0); }

static VA va_stack(CPU *c) { VA v = { (const uint64_t *)c->sp }; return v; }
static VA va_ptr(uint64_t p) { VA v = { (const uint64_t *)p }; return v; }

static uint64_t emit_snprintf(char *dst, size_t n, Buf *b) {
    if (n) { size_t k = b->n < n - 1 ? b->n : n - 1; memcpy(dst, b->p ? b->p : "", k); dst[k] = 0; }
    return b->n;
}

#define FMTX(c_, fmtreg, vaexpr) Buf b = {0}; VA va = vaexpr; guest_format(&b, (const char *)(c_)->x[fmtreg], &va)

static void h_printf(CPU *c)   { FMTX(c, 0, va_stack(c)); fwrite(b.p, 1, b.n, stdout); c->x[0] = b.n; free(b.p); }
static void h_vprintf(CPU *c)  { FMTX(c, 0, va_ptr(c->x[1])); fwrite(b.p, 1, b.n, stdout); c->x[0] = b.n; free(b.p); }
static void h_fprintf(CPU *c)  { FMTX(c, 1, va_stack(c)); fwrite(b.p, 1, b.n, (FILE *)c->x[0]); c->x[0] = b.n; free(b.p); }
static void h_vfprintf(CPU *c) { FMTX(c, 1, va_ptr(c->x[2])); fwrite(b.p, 1, b.n, (FILE *)c->x[0]); c->x[0] = b.n; free(b.p); }
static void h_dprintf(CPU *c)  { FMTX(c, 1, va_stack(c)); c->x[0] = write((int)c->x[0], b.p, b.n); free(b.p); }
static void h_vdprintf(CPU *c) { FMTX(c, 1, va_ptr(c->x[2])); c->x[0] = write((int)c->x[0], b.p, b.n); free(b.p); }
static void h_sprintf(CPU *c)  { FMTX(c, 1, va_stack(c)); memcpy((void *)c->x[0], b.p, b.n + 1); c->x[0] = b.n; free(b.p); }
static void h_vsprintf(CPU *c) { FMTX(c, 1, va_ptr(c->x[2])); memcpy((void *)c->x[0], b.p, b.n + 1); c->x[0] = b.n; free(b.p); }
static void h_snprintf(CPU *c) { FMTX(c, 2, va_stack(c)); c->x[0] = emit_snprintf((char *)c->x[0], c->x[1], &b); free(b.p); }
static void h_vsnprintf(CPU *c){ FMTX(c, 2, va_ptr(c->x[3])); c->x[0] = emit_snprintf((char *)c->x[0], c->x[1], &b); free(b.p); }
static void h_asprintf(CPU *c) { FMTX(c, 1, va_stack(c)); *(char **)c->x[0] = b.p; c->x[0] = b.n; }
static void h_vasprintf(CPU *c){ FMTX(c, 1, va_ptr(c->x[2])); *(char **)c->x[0] = b.p; c->x[0] = b.n; }
static void h_sprintf_chk(CPU *c)  { FMTX(c, 3, va_stack(c)); memcpy((void *)c->x[0], b.p, b.n + 1); c->x[0] = b.n; free(b.p); }
static void h_vsprintf_chk(CPU *c) { FMTX(c, 3, va_ptr(c->x[4])); memcpy((void *)c->x[0], b.p, b.n + 1); c->x[0] = b.n; free(b.p); }
static void h_snprintf_chk(CPU *c) { FMTX(c, 4, va_stack(c)); c->x[0] = emit_snprintf((char *)c->x[0], c->x[1], &b); free(b.p); }
static void h_vsnprintf_chk(CPU *c){ FMTX(c, 4, va_ptr(c->x[5])); c->x[0] = emit_snprintf((char *)c->x[0], c->x[1], &b); free(b.p); }
// locale-taking variants (used heavily by libc++): the locale argument is ignored for formatting
static void h_snprintf_l(CPU *c)  { FMTX(c, 3, va_stack(c)); c->x[0] = emit_snprintf((char *)c->x[0], c->x[1], &b); free(b.p); }
static void h_vsnprintf_l(CPU *c) { FMTX(c, 3, va_ptr(c->x[4])); c->x[0] = emit_snprintf((char *)c->x[0], c->x[1], &b); free(b.p); }
static void h_sprintf_l(CPU *c)   { FMTX(c, 2, va_stack(c)); memcpy((void *)c->x[0], b.p, b.n + 1); c->x[0] = b.n; free(b.p); }
static void h_vsprintf_l(CPU *c)  { FMTX(c, 2, va_ptr(c->x[3])); memcpy((void *)c->x[0], b.p, b.n + 1); c->x[0] = b.n; free(b.p); }
static void h_asprintf_l(CPU *c)  { FMTX(c, 2, va_stack(c)); *(char **)c->x[0] = b.p; c->x[0] = b.n; }
static void h_vasprintf_l(CPU *c) { FMTX(c, 2, va_ptr(c->x[3])); *(char **)c->x[0] = b.p; c->x[0] = b.n; }
static void h_printf_l(CPU *c)    { FMTX(c, 1, va_stack(c)); fwrite(b.p, 1, b.n, stdout); c->x[0] = b.n; free(b.p); }
static void h_vprintf_l(CPU *c)   { FMTX(c, 1, va_ptr(c->x[2])); fwrite(b.p, 1, b.n, stdout); c->x[0] = b.n; free(b.p); }
static void h_fprintf_l(CPU *c)   { FMTX(c, 2, va_stack(c)); fwrite(b.p, 1, b.n, (FILE *)c->x[0]); c->x[0] = b.n; free(b.p); }
static void h_vfprintf_l(CPU *c)  { FMTX(c, 2, va_ptr(c->x[3])); fwrite(b.p, 1, b.n, (FILE *)c->x[0]); c->x[0] = b.n; free(b.p); }

static void h_syslog(CPU *c)   { Buf b = {0}; VA va = va_stack(c); guest_format_ex(&b, (const char *)c->x[1], &va, 1); syslog((int)c->x[0], "%s", b.p); free(b.p); }
static void h_vsyslog(CPU *c)  { Buf b = {0}; VA va = va_ptr(c->x[2]); guest_format_ex(&b, (const char *)c->x[1], &va, 1); syslog((int)c->x[0], "%s", b.p); free(b.p); }

static void h_err(CPU *c)   { int e = errno; if (!c->x[1]) { errno = e; err((int)c->x[0], NULL); } FMTX(c, 1, va_stack(c)); errno = e; err((int)c->x[0], "%s", b.p); }
static void h_errx(CPU *c)  { if (!c->x[1]) errx((int)c->x[0], NULL); FMTX(c, 1, va_stack(c)); errx((int)c->x[0], "%s", b.p); }
static void h_verr(CPU *c)  { int e = errno; if (!c->x[1]) { errno = e; err((int)c->x[0], NULL); } FMTX(c, 1, va_ptr(c->x[2])); errno = e; err((int)c->x[0], "%s", b.p); }
static void h_verrx(CPU *c) { if (!c->x[1]) errx((int)c->x[0], NULL); FMTX(c, 1, va_ptr(c->x[2])); errx((int)c->x[0], "%s", b.p); }
static void h_warn(CPU *c)  { int e = errno; if (!c->x[0]) { errno = e; warn(NULL); return; } FMTX(c, 0, va_stack(c)); errno = e; warn("%s", b.p); free(b.p); }
static void h_warnx(CPU *c) { if (!c->x[0]) { warnx(NULL); return; } FMTX(c, 0, va_stack(c)); warnx("%s", b.p); free(b.p); }
static void h_vwarn(CPU *c) { int e = errno; if (!c->x[0]) { errno = e; warn(NULL); return; } FMTX(c, 0, va_ptr(c->x[1])); errno = e; warn("%s", b.p); free(b.p); }
static void h_vwarnx(CPU *c){ if (!c->x[0]) { warnx(NULL); return; } FMTX(c, 0, va_ptr(c->x[1])); warnx("%s", b.p); free(b.p); }

// scanf family: every argument is a pointer, so collect them from the guest's
// 8-byte slots and pass them on as integers (the v* variants call the plain
// host function). arm64 long double is double: %Lf/%Le/%Lg/%La scan into a host
// long double temporary that is stored back as a double. Narrow and wide
// formats are parsed alike.
#define SCAN_MAX 64
typedef struct { double *g; long double t; } LDFix;
static unsigned fmt_ch(const void *f, int wide, size_t i) { return wide ? (unsigned)((const wchar_t *)f)[i] : ((const unsigned char *)f)[i]; }
static int ch_in(unsigned ch, const char *set) { return ch && ch < 128 && strchr(set, (int)ch); }
static void do_scanf_ex(CPU *c, void *fn, int named, VA va, int wide) {
    uint64_t args[6 + SCAN_MAX + 8]; int n = 0;
    LDFix fix[SCAN_MAX]; int nfix = 0;
    for (int i = 0; i < named; i++) args[n++] = c->x[i];
    const void *f = (const void *)c->x[named - 1];
    for (size_t i = 0; f && fmt_ch(f, wide, i); ) {
        if (fmt_ch(f, wide, i++) != '%') continue;
        if (fmt_ch(f, wide, i) == '%') { i++; continue; }
        int suppress = 0, L = 0;
        if (fmt_ch(f, wide, i) == '*') { suppress = 1; i++; }
        for (unsigned ch; (ch = fmt_ch(f, wide, i)) && ((ch >= '0' && ch <= '9') || ch_in(ch, "hlLqjzt")); i++) if (ch == 'L') L = 1;
        unsigned conv = fmt_ch(f, wide, i);
        if (!conv) break;
        i++;
        if (conv == '[') {
            if (fmt_ch(f, wide, i) == '^') i++;
            if (fmt_ch(f, wide, i) == ']') i++;
            while (fmt_ch(f, wide, i) && fmt_ch(f, wide, i) != ']') i++;
            if (fmt_ch(f, wide, i)) i++;
        }
        if (suppress) continue;
        if (n >= 6 + SCAN_MAX) break;
        uint64_t ptr = va_next(&va);
        if (L && ch_in(conv, "eEfFgGaA") && nfix < SCAN_MAX) {
            LDFix *x = &fix[nfix++]; x->g = (double *)ptr; x->t = ptr ? *x->g : 0;
            ptr = (uint64_t)&x->t;
        }
        args[n++] = ptr;
    }
    c->x[0] = host_call_ints(fn, args, n);
    for (int i = 0; i < nfix; i++) if (fix[i].g) *fix[i].g = (double)fix[i].t;
}
static void do_scanf(CPU *c, void *fn, int named, VA va) { do_scanf_ex(c, fn, named, va, 0); }
static void h_scanf(CPU *c)   { do_scanf(c, (void *)scanf, 1, va_stack(c)); }
static void h_sscanf(CPU *c)  { do_scanf(c, (void *)sscanf, 2, va_stack(c)); }
static void h_fscanf(CPU *c)  { do_scanf(c, (void *)fscanf, 2, va_stack(c)); }
static void h_vscanf(CPU *c)  { do_scanf(c, (void *)scanf, 1, va_ptr(c->x[1])); }
static void h_vsscanf(CPU *c) { do_scanf(c, (void *)sscanf, 2, va_ptr(c->x[2])); }
static void h_vfscanf(CPU *c) { do_scanf(c, (void *)fscanf, 2, va_ptr(c->x[2])); }
static void h_sscanf_l(CPU *c)  { do_scanf(c, (void *)sscanf_l, 3, va_stack(c)); }
static void h_vsscanf_l(CPU *c) { do_scanf(c, (void *)sscanf_l, 3, va_ptr(c->x[3])); }
static void h_fscanf_l(CPU *c)  { do_scanf(c, (void *)fscanf_l, 3, va_stack(c)); }
static void h_vfscanf_l(CPU *c) { do_scanf(c, (void *)fscanf_l, 3, va_ptr(c->x[3])); }
static void h_scanf_l(CPU *c)   { do_scanf(c, (void *)scanf_l, 2, va_stack(c)); }
static void h_vscanf_l(CPU *c)  { do_scanf(c, (void *)scanf_l, 2, va_ptr(c->x[2])); }
static void h_wscanf(CPU *c)    { do_scanf_ex(c, (void *)wscanf, 1, va_stack(c), 1); }
static void h_swscanf(CPU *c)   { do_scanf_ex(c, (void *)swscanf, 2, va_stack(c), 1); }
static void h_fwscanf(CPU *c)   { do_scanf_ex(c, (void *)fwscanf, 2, va_stack(c), 1); }
static void h_vwscanf(CPU *c)   { do_scanf_ex(c, (void *)wscanf, 1, va_ptr(c->x[1]), 1); }
static void h_vswscanf(CPU *c)  { do_scanf_ex(c, (void *)swscanf, 2, va_ptr(c->x[2]), 1); }
static void h_vfwscanf(CPU *c)  { do_scanf_ex(c, (void *)fwscanf, 2, va_ptr(c->x[2]), 1); }
static void h_wscanf_l(CPU *c)  { do_scanf_ex(c, (void *)wscanf_l, 2, va_stack(c), 1); }
static void h_swscanf_l(CPU *c) { do_scanf_ex(c, (void *)swscanf_l, 3, va_stack(c), 1); }
static void h_fwscanf_l(CPU *c) { do_scanf_ex(c, (void *)fwscanf_l, 3, va_stack(c), 1); }
static void h_vwscanf_l(CPU *c) { do_scanf_ex(c, (void *)wscanf_l, 2, va_ptr(c->x[2]), 1); }
static void h_vswscanf_l(CPU *c){ do_scanf_ex(c, (void *)swscanf_l, 3, va_ptr(c->x[3]), 1); }
static void h_vfwscanf_l(CPU *c){ do_scanf_ex(c, (void *)fwscanf_l, 3, va_ptr(c->x[3]), 1); }

// other variadic syscall wrappers: the optional argument lives on the guest stack
static uint64_t stack_arg(CPU *c, int i) { return ((uint64_t *)c->sp)[i]; }
static void h_open(CPU *c)   { c->x[0] = (uint64_t)(int64_t)open((const char *)c->x[0], (int)c->x[1], (int)stack_arg(c, 0)); }
static void h_openat(CPU *c) { c->x[0] = (uint64_t)(int64_t)openat((int)c->x[0], (const char *)c->x[1], (int)c->x[2], (int)stack_arg(c, 0)); }
static void h_fcntl(CPU *c)  { c->x[0] = (uint64_t)(int64_t)fcntl((int)c->x[0], (int)c->x[1], stack_arg(c, 0)); }
static void h_ioctl(CPU *c)  { c->x[0] = (uint64_t)(int64_t)ioctl((int)c->x[0], (unsigned long)c->x[1], stack_arg(c, 0)); }

static void exec_list(CPU *c, int mode) { // 0 execl, 1 execlp, 2 execle
    const char *argv[256]; int n = 0;
    argv[n++] = (const char *)c->x[1];
    VA va = va_stack(c);
    if (argv[0]) for (; n < 255;) { const char *a = (const char *)va_next(&va); argv[n++] = a; if (!a) break; }
    argv[n] = NULL;
    int r;
    if (mode == 0) r = a64_execv((const char *)c->x[0], (char *const *)argv);
    else if (mode == 1) r = a64_execvp((const char *)c->x[0], (char *const *)argv);
    else r = a64_execve((const char *)c->x[0], (char *const *)argv, (char *const *)va_next(&va));
    c->x[0] = (uint64_t)(int64_t)r;
}
static void h_execl(CPU *c) { exec_list(c, 0); }
static void h_execlp(CPU *c) { exec_list(c, 1); }
static void h_execle(CPU *c) { exec_list(c, 2); }

// setjmp/longjmp keep guest registers in the guest's jmp_buf (arm64 jmp_buf is
// 24 words, sigjmp_buf one int more). Like Darwin: setjmp saves the signal mask
// and longjmp restores it, _setjmp/_longjmp leave it alone, sigsetjmp saves it
// if savemask is nonzero and siglongjmp then restores it.
static void save_jmp(CPU *c, uint64_t *buf, int savemask) {
    for (int i = 0; i < 12; i++) buf[i] = c->x[19 + i];
    buf[12] = c->sp;
    for (int i = 0; i < 8; i++) buf[13 + i] = c->vr[8 + i].d[0];
    if (savemask) {
        sigset_t m; pthread_sigmask(SIG_BLOCK, NULL, &m);
        buf[JB_MASK] = 0; memcpy(&buf[JB_MASK], &m, sizeof m < 8 ? sizeof m : 8);
        buf[JB_FLAG] = JB_SAVED;
    } else buf[JB_FLAG] = 0;
}
static void h_setjmp(CPU *c)    { save_jmp(c, (uint64_t *)c->x[0], 1); c->x[0] = 0; }
static void h__setjmp(CPU *c)   { save_jmp(c, (uint64_t *)c->x[0], 0); c->x[0] = 0; }
static void h_sigsetjmp(CPU *c) { save_jmp(c, (uint64_t *)c->x[0], (int)c->x[1] != 0); c->x[0] = 0; }

static void guest_longjmp(CPU *c, int restore_mask) {
    uint64_t *buf = (uint64_t *)c->x[0]; int v = (int)c->x[1];
    if (restore_mask && buf[JB_FLAG] == JB_SAVED) {
        sigset_t m; memset(&m, 0, sizeof m); memcpy(&m, &buf[JB_MASK], sizeof m < 8 ? sizeof m : 8);
        pthread_sigmask(SIG_SETMASK, &m, NULL);
    }
    // Which nesting level owns the target frame? The innermost one whose entry sp
    // is at or above it. If that is not the current level, unwind natively to it.
    uint64_t t = buf[12];
    Level *own = NULL;
    for (Level *l = cur_level; l; l = l->prev) if (t <= l->entry_sp) { own = l; break; }   // levels of this thread
    if (own && own != cur_level) {
        memcpy(own->lj, buf, sizeof own->lj); own->ljval = v;
        _longjmp(own->jb, 1);
    }
    apply_longjmp(c, buf, v);  // same level: returns to the setjmp caller via x30
}
static void h_longjmp(CPU *c)    { guest_longjmp(c, 1); }
static void h__longjmp(CPU *c)   { guest_longjmp(c, 0); }

// Wide-character printf family: classify the variable arguments from the format
// string, then place them in x86_64 GP/SSE registers (long double on the stack).
// Classify the variable arguments of a wide format by argument position:
// 0 = integer class, 1 = double, 2 = long double (a double on arm64, 80-bit on x86_64).
// Handles %n$ / *m$ positional forms; arguments are numbered from 1.
static int wide_classify(const wchar_t *f, signed char *cls, int max) {
    int n = 0, seq = 0;
    for (const wchar_t *p = f; *p; p++) {
        if (*p != L'%') continue;
        p++; if (*p == L'%') continue;
        int pos = 0;
        const wchar_t *q = p; int v = 0; while (*q >= L'0' && *q <= L'9') v = v * 10 + (*q++ - L'0');
        if (*q == L'$' && v > 0) { pos = v; p = q + 1; }
        int L = 0;
        for (; *p && !wcschr(L"diouxXeEfFgGaAcspnCS", *p); p++) {
            if (*p == L'*') {
                const wchar_t *r = p + 1; int m = 0; while (*r >= L'0' && *r <= L'9') m = m * 10 + (*r++ - L'0');
                int at = (*r == L'$' && m > 0) ? (p = r, m) : ++seq;
                if (at <= max) { if (cls[at - 1] < 0) cls[at - 1] = 0; if (at > n) n = at; }
            }
            if (*p == L'L') L = 1;
        }
        if (!*p) break;
        int at = pos ? pos : ++seq;
        if (at > max) continue;
        cls[at - 1] = wcschr(L"eEfFgGaA", *p) ? (L ? 2 : 1) : 0;
        if (at > n) n = at;
    }
    for (int i = 0; i < n; i++) if (cls[i] < 0) cls[i] = 0;
    return n;
}

static void wide_printf_call(CPU *c, int nfixed, int fmt_index, int from_valist) {
    const wchar_t *f = (const wchar_t *)c->x[fmt_index];
    const uint64_t *va = from_valist ? (const uint64_t *)c->x[nfixed] : (const uint64_t *)c->sp;
    signed char cls[96]; memset(cls, -1, sizeof cls);
    int n = wide_classify(f, cls, 96);
    HostCtx ctx; memset(&ctx, 0, sizeof ctx);
    int gi = 0, fi = 0, ns = 0;
    for (int i = 0; i < nfixed; i++) ctx.i[gi++] = c->x[i];
    if (from_valist) {
        // vswprintf etc.: an x86 va_list whose overflow area holds the arguments in order
        static __thread uint64_t area[200]; int na = 0;
        for (int k = 0; k < n; k++) {
            if (cls[k] == 2) { double d; memcpy(&d, va++, 8); long double ld = d; if (na & 1) na++; memcpy(&area[na], &ld, 16); na += 2; }
            else area[na++] = *va++;
        }
        static __thread uint32_t xva[6];
        xva[0] = 48; xva[1] = 176; uint64_t ap = (uint64_t)area; memcpy(&xva[2], &ap, 8); memset(&xva[4], 0, 8);
        ctx.i[gi++] = (uint64_t)xva;
    } else {
        for (int k = 0; k < n; k++) {
            uint64_t v = *va++;
            if (cls[k] == 2) { double d; memcpy(&d, &v, 8); long double ld = d; if (ns & 1) ns++; if (ns < 62) { memcpy(&ctx.stk[ns], &ld, 16); ns += 2; } }
            else if (cls[k] == 1) { if (fi < 8) ctx.f[fi++] = v; else if (ns < 64) ctx.stk[ns++] = v; }
            else { if (gi < 6) ctx.i[gi++] = v; else if (ns < 64) ctx.stk[ns++] = v; }
        }
    }
    ctx.nstk = ns;
    a64_hostcall_safe((void *)c->pc, &ctx);
    c->x[0] = ctx.rax;
}
static void h_wprintf(CPU *c)    { wide_printf_call(c, 1, 0, 0); }
static void h_fwprintf(CPU *c)   { wide_printf_call(c, 2, 1, 0); }
static void h_swprintf(CPU *c)   { wide_printf_call(c, 3, 2, 0); }
static void h_vwprintf(CPU *c)   { wide_printf_call(c, 1, 0, 1); }
static void h_vfwprintf(CPU *c)  { wide_printf_call(c, 2, 1, 1); }
static void h_vswprintf(CPU *c)  { wide_printf_call(c, 3, 2, 1); }

static void h_nop(CPU *c) { (void)c; } // ___chkstk_darwin: stack probe, nothing to do

// thread-local variables: descriptor = { thunk, key, offset }
// A thread's block for an image is freed by a _tlv_atexit handler registered when the block is made,
// as dyld does for native thread-locals: handlers run last-in first-out, so the destructors of
// thread_local objects (registered by __cxa_thread_atexit after the block exists) run before it is
// freed, also when a pthread key destructor touches a thread_local again after teardown began.
static pthread_key_t tlv_keys[A64_MAX_IMAGES]; static int tlv_key_made[A64_MAX_IMAGES];
static pthread_mutex_t tlv_lock = PTHREAD_MUTEX_INITIALIZER;
extern void _tlv_atexit(void (*fn)(void *), void *arg);
typedef struct { int idx; int pad[3]; } TlvHdr;   // 16 bytes before the block's data
static void tlv_block_free(void *p) {   // (signals blocked: a handler using a thread-local would make a block inside this free)
    sigset_t all, old; sigfillset(&all); pthread_sigmask(SIG_BLOCK, &all, &old);
    TlvHdr *h = p;
    if (pthread_getspecific(tlv_keys[h->idx]) == p) pthread_setspecific(tlv_keys[h->idx], NULL);
    free(p);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
}
static void h_tlv_bootstrap(CPU *c) {
    uint64_t *desc = (uint64_t *)c->x[0];
    Image *im = image_for_addr((uint64_t)desc);
    int idx = 0; for (int i = 0; i < g_nimages; i++) if (g_images[i] == im) idx = i;
    // Guest signal handlers use thread-locals too, also when the signal interrupted this function:
    // the common case takes no lock (a handler that siglongjmps out, or one on the same thread
    // waiting for the lock it interrupted, would leave it held for good), and the key is made with
    // signals blocked.
    // The block is made (calloc, _tlv_atexit: both take locks) with signals blocked as well, so a
    // handler using a thread-local cannot interrupt it and recurse into those locks.
    TlvHdr *h = __atomic_load_n(&tlv_key_made[idx], __ATOMIC_ACQUIRE) ? pthread_getspecific(tlv_keys[idx]) : NULL;
    if (!h) {
        sigset_t all, old; sigfillset(&all); pthread_sigmask(SIG_BLOCK, &all, &old);
        pthread_mutex_lock(&tlv_lock);
        if (!tlv_key_made[idx]) { pthread_key_create(&tlv_keys[idx], NULL); __atomic_store_n(&tlv_key_made[idx], 1, __ATOMIC_RELEASE); }
        pthread_mutex_unlock(&tlv_lock);
        h = pthread_getspecific(tlv_keys[idx]);
        if (!h && im) {
            h = calloc(1, sizeof *h + im->tlv_total_len + 16);
            h->idx = idx;
            if (im->tlv_init_len) memcpy(h + 1, (void *)im->tlv_init, im->tlv_init_len);
            pthread_setspecific(tlv_keys[idx], h);
            _tlv_atexit(tlv_block_free, h);
        }
        pthread_sigmask(SIG_SETMASK, &old, NULL);
    }
    c->x[0] = (uint64_t)(h + 1) + desc[2];
}

static void h_NSGetExecutablePath(CPU *c) {
    const char *p = g_images[0]->path; uint32_t *sz = (uint32_t *)c->x[1];
    size_t n = strlen(p) + 1;
    if (n > *sz) { *sz = (uint32_t)n; c->x[0] = (uint64_t)-1; return; }
    memcpy((void *)c->x[0], p, n); c->x[0] = 0;
}

// libunwind (arm64, running as guest code) asks dyld where an image's unwind tables are
static void h_dyld_find_unwind_sections(CPU *c) {
    Image *im = image_for_code(c->x[0]);
    uint64_t *info = (uint64_t *)c->x[1];
    if (!im) { c->x[0] = 0; return; }
    info[0] = im->header; info[1] = im->eh_frame; info[2] = im->eh_frame_len; info[3] = im->unwind_info; info[4] = im->unwind_info_len;
    c->x[0] = 1;
}

// dladdr for guest addresses (used for diagnostics, backtraces, symbolication)
static void h_dladdr(CPU *c) {
    Image *im = image_for_addr(c->x[0]);
    if (!im) { c->x[0] = (uint64_t)dladdr((void *)c->x[0], (Dl_info *)c->x[1]); return; }
    Dl_info *di = (Dl_info *)c->x[1];
    di->dli_fname = im->path; di->dli_fbase = (void *)im->header; di->dli_sname = NULL; di->dli_saddr = NULL;
    uint64_t start = 0; const char *nm = guest_symbol_at(c->x[0], &start);   // nearest symbol, as dyld does
    if (nm && start && image_for_addr(start) == im) { di->dli_sname = nm[0] == '_' ? nm + 1 : nm; di->dli_saddr = (void *)start; }
    c->x[0] = 1;
}

// sigaction/signal: the guest handler runs through a native stub. Queries for the
// old handler report the guest's own function pointer (so comparisons work), and
// a64run's internal crash handler shows as SIG_DFL. SA_SIGINFO handlers receive
// (sig, siginfo_t *, ucontext_t *); siginfo_t has the same layout on both
// architectures, and the ucontext carries an arm64 mcontext (see "Guest signal
// handlers" below).
static int is_own_code(uint64_t a) {
    static void *self_base;
    if (!self_base) { Dl_info di; if (dladdr((void *)bridge_init, &di)) self_base = di.dli_fbase; }
    Dl_info di; return a && self_base && dladdr((void *)a, &di) && di.dli_fbase == self_base;
}
static uint64_t handler_to_host(uint64_t h) { return is_guest_text(h) ? bridge_host_ptr_for_guest_fn(h) : h; }
static uint64_t handler_to_guest(uint64_t h) {
    if (h == (uint64_t)SIG_DFL || h == (uint64_t)SIG_IGN || h == (uint64_t)SIG_HOLD || h == (uint64_t)SIG_ERR) return h;
    uint64_t g = guest_for_any_stub(h);
    if (g) return g;
    return is_own_code(h) ? (uint64_t)SIG_DFL : h;
}
// ---- Guest signal handlers
// Guest handlers are installed natively as sig_dispatch (SIGSEGV, SIGBUS and SIGTRAP stay with
// a64run's own host handlers, which pass the guest's on). A handler gets an arm64 ucontext (its
// mcontext is A64Mcontext, Darwin's arm64 layout) and runs as a nested call, with the guest's own
// alternate signal stack (sigaltstack is emulated per thread; the host keeps its own).
//
// Synchronous faults of a guest load or store (sig_sync): the faulting instruction is known
// exactly and has not completed. Runtimes such as .NET turn such a fault into an exception by
// pointing the context at their throw helper. When the handler changes the context, execution
// resumes from it: the host context is sent to a64_resume_level, which leaves the interrupted
// engine code after sigreturn (so the kernel restores the signal mask and stack state) and
// longjmps to the level, whose engine goes on from the CPU struct (resume_fp applies FPCR and
// FPSR again: _longjmp restores the host FP control state of the level's _setjmp). The handler
// runs with the guest's mask plus its sa_mask (and the signal, unless SA_NODEFER); a signal that
// was waiting for a boundary (below) goes back to the kernel, pending, so it never runs with the
// fault handler's registers instead of the interrupted ones, nor with a stale mask.
//
// Asynchronous signals (everything else: pthread_kill, kill, timers, raise, BRK): as on Darwin
// arm64 the handler sees the exact state at an instruction boundary - every register, sp, pc (the
// next instruction), NZCV, the V registers, FPSR/FPCR - and every change it makes to the context
// (a new pc included) takes effect when it returns. (.NET suspends threads for its garbage
// collector this way: the activation handler lets the collector scan and update the interrupted
// context's registers, and may hijack lr or redirect pc.) Where the thread is decides how:
// - In translated code exactly at an instruction boundary where NZCV is known (jit_precise):
//   delivered at once from the host handler; a changed context is written to the CPU struct and
//   resumed through a64_resume_level, as for faults.
// - In a host call (the CPU's pc is not guest code: native code, a64run's emulation of a library
//   function, the bridge around them): delivered at once, with the CPU struct as it is and pc the
//   native function's address, which a real arm64 process would show as non-guest code too.
//   Changes are not applied (they would be to native registers). A blocking call returns EINTR
//   after the handler ran, as natively; handlers may siglongjmp out.
// - Anywhere else (the interpreter or the dispatcher mid-instruction, a JIT helper, translated
//   code between boundaries, a64run's own code): the signal waits in a one-entry per-thread slot
//   (t_pend, a64_tls.sigp, CPU.pend), and every other asynchronous signal stays blocked until it is
//   delivered (the host context's mask is extended on return; the original one is kept for the
//   handler). Delivery happens at the next instruction boundary: the interpreter loops and the JIT
//   dispatcher test CPU.pend between instructions, block entry (g_enter) and the JIT's helper calls
//   leave translated code when it is set, and in translated code the host thread single-steps
//   (EFLAGS.TF, step_trap) until it reaches a precise boundary or leaves the code cache for one of
//   those (or for a host call, which delivers it as above). The handler runs with the mask a
//   kernel would give it (the original mask, sa_mask, the signal unless SA_NODEFER); afterwards the
//   mask it left in its context is installed (a signal deferred meanwhile takes that as its own and
//   keeps the others blocked). At a dispatcher or interpreter boundary where NZCV may never have
//   been stored (the JIT proved it dead there: jit_flags_dead) delivery waits a few interpreted
//   instructions, until NZCV has been computed (at most 64: a loop that never reads its flags
//   has no point where they are live).
// - Every host handler that can see a guest signal (sig_dispatch, the fault handlers, trap_host)
//   runs with all asynchronous signals blocked (its sa_mask), so none can nest between deferring
//   a signal and returning; the guest handler gets its own mask from run_handler. Only one that
//   cannot be blocked (a SIGSEGV, SIGBUS, SIGILL, SIGFPE or SIGTRAP sent with kill) can arrive
//   while one waits: the waiting one then goes back to the kernel, pending.
typedef struct {                       // Darwin _STRUCT_MCONTEXT64 (arm64)
    uint64_t far; uint32_t esr, exc;
    uint64_t x[29], fp, lr, sp, pc; uint32_t cpsr, pad;
    vreg_t v[32]; uint32_t fpsr, fpcr;
} A64Mcontext;
static uint64_t g_sig_guest[NSIG]; static int g_sig_flags[NSIG]; static sigset_t g_sig_samask[NSIG];
static __thread stack_t g_altstack = { 0, 0, SS_DISABLE };
static __thread int g_on_altstack;
typedef struct { int sig, flags; uint64_t gh; sigset_t omask, samask; siginfo_t info; } PendSig;
static __thread PendSig t_pend;        // the deferred signal, while a64_tls.sigp
static __thread int t_stepping, t_steps;
static __thread uint32_t t_resume_fpsr;   // the guest's FPSR once a64_resume_level has resumed the level
static sigset_t g_async_set;           // what stays blocked while a signal is deferred
#define A64_EFL_TF 0x100ull
static __attribute__((noreturn, used)) void a64_resume_level(void) { _longjmp(a64_tls.level->jb, 2); }
// In level_run after that longjmp: _longjmp restored the MXCSR and x87 control word saved at the
// level's _setjmp, so the guest's FPCR (perhaps changed since, or by the handler) is applied again,
// and FPSR is the one the handler's context held (the host flags pending at the interruption are
// folded into it; the restored host ones are older and dropped).
static void resume_fp(CPU *g) { a64_fp_resume(g, t_resume_fpsr); }
// CPU.pend of every CPU the thread has, for its levels (each tests its own; one made later takes
// its value from T->sigp, nest_new_locked)
static void pend_flags(A64Tls *T, uint32_t v) {
    if (T->cpu) T->cpu->pend = v;
    NestTab *t = T->ntab;
    if (t) for (int k = 0; k < t->cap; k++) if (t->c[k]) t->c[k]->pend = v;
}
static void ctx_redirect(ucontext_t *huc) {         // resume the level from the CPU struct
    uint64_t rsp = huc->uc_mcontext->__ss.__rsp;
    huc->uc_mcontext->__ss.__rsp = ((rsp - 512) & ~15ull) - 8;   // below the red zone, as after a call
    huc->uc_mcontext->__ss.__rip = (uint64_t)a64_resume_level;
    huc->uc_mcontext->__ss.__rflags &= ~A64_EFL_TF;
    t_stepping = 0;
}
// Returning to translated code with a signal still deferred: single-step to a boundary.
static void ctx_tail(A64Tls *T, ucontext_t *huc) {
    if (!huc || !huc->uc_mcontext) return;
    uint64_t *fl = &huc->uc_mcontext->__ss.__rflags;
    if (T->sigp && jit_in_cache(huc->uc_mcontext->__ss.__rip)) { *fl |= A64_EFL_TF; t_stepping = 1; t_steps = 0; }
    else { *fl &= ~A64_EFL_TF; t_stepping = 0; }   // (a nested delivery may have ended the stepping)
}
static uint32_t cpu_nzcv(const CPU *c) {
    return ((uint32_t)c->n << 31) | ((uint32_t)c->z << 30) | ((uint32_t)c->c << 29) | ((uint32_t)c->v << 28);
}
enum { DL_HOST, DL_JIT, DL_ENGINE };
static sigset_t pend_mask(A64Tls *T, sigset_t m);
static __thread uint32_t t_fwait;
// Runs e's guest handler for c, whose struct holds the interrupted state (exactly, for DL_JIT and
// DL_ENGINE), with pc. huc: the host signal context (DL_HOST, DL_JIT), whose mask becomes the
// guest's afterwards; for DL_ENGINE (an ordinary call at a boundary) the thread's mask does.
// Returns 1 if the context changed and was written to c (DL_JIT; DL_ENGINE always writes it).
static int run_handler(CPU *c, PendSig *e, ucontext_t *huc, int mode, uint64_t pc) {
    A64Tls *T = &a64_tls;
    struct { ucontext_t uc; A64Mcontext mc; } f;
    memset(&f, 0, sizeof f);
    if (huc) f.uc = *huc;
    f.uc.uc_sigmask = e->omask;
    f.uc.uc_mcsize = sizeof(A64Mcontext); f.uc.uc_mcontext = (void *)&f.mc;
    uint64_t pc_saved = c->pc, sp_saved = c->sp;
    for (int i = 0; i < 29; i++) f.mc.x[i] = c->x[i];
    f.mc.fp = c->x[29]; f.mc.lr = c->x[30]; f.mc.sp = c->sp; f.mc.pc = pc;
    f.mc.cpsr = cpu_nzcv(c);
    for (int i = 0; i < 32; i++) f.mc.v[i] = c->vr[i];
    uint32_t fpsr_saved = c->fpsr;   // FPSR: the collected flags plus those pending in the host FP state
    if (huc && huc->uc_mcontext) {
        uint16_t sw; memcpy(&sw, &huc->uc_mcontext->__fs.__fpu_fsw, sizeof sw);
        f.mc.fpsr = a64_fpsr_at(c, huc->uc_mcontext->__fs.__fpu_mxcsr, sw);
    } else f.mc.fpsr = a64_fpsr_get(c);
    f.mc.fpcr = c->fpcr;
    f.mc.far = (uint64_t)e->info.si_addr;
    A64FpSave fps; a64_fp_save(&fps);
    int use_alt = (e->flags & SA_ONSTACK) && !(g_altstack.ss_flags & SS_DISABLE) && !g_on_altstack;
    if (use_alt) {
        f.uc.uc_stack = g_altstack; f.uc.uc_onstack = 1;
        // guest_invoke places the frame 256 bytes below c->sp
        c->sp = ((uint64_t)g_altstack.ss_sp + g_altstack.ss_size) & ~15ull;
        g_on_altstack = 1;
    } else if (g_on_altstack) f.uc.uc_onstack = 1;
    A64Mcontext given = f.mc;
    sigset_t hm = e->omask | e->samask;
    if (!(e->flags & SA_NODEFER)) sigaddset(&hm, e->sig);
    pthread_sigmask(SIG_SETMASK, &hm, NULL);
    GuestArgs a; memset(&a, 0, sizeof a);
    a.i[0] = (uint64_t)e->sig; a.i[1] = (uint64_t)&e->info; a.i[2] = (uint64_t)&f.uc;
    guest_invoke(c, e->gh, &a);
    if (use_alt) g_on_altstack = 0;
    a64_fp_restore(&fps);            // drops the FP flags the handler raised (sigreturn restores FPSR)
    // The mask the handler left in its context. A signal deferred during the handler (it found
    // every other one blocked) keeps them blocked and takes this mask as its own; if the mask now
    // blocks it, it goes back to the kernel, pending.
    pthread_sigmask(SIG_BLOCK, &g_async_set, NULL);
    sigset_t m = pend_mask(T, f.uc.uc_sigmask);
    if (huc) huc->uc_sigmask = m; else pthread_sigmask(SIG_SETMASK, &m, NULL);
    int changed = memcmp(given.x, f.mc.x, sizeof given.x) || given.fp != f.mc.fp || given.lr != f.mc.lr ||
                  given.sp != f.mc.sp || given.pc != f.mc.pc || ((given.cpsr ^ f.mc.cpsr) & 0xf0000000u) ||
                  memcmp(given.v, f.mc.v, sizeof given.v) || given.fpsr != f.mc.fpsr || given.fpcr != f.mc.fpcr;
    if (mode == DL_JIT && changed && !(T->level && T->level->c == c && T->cpu == c)) {
        if (g_log_calls) fprintf(stderr, "a64run: signal %d: the handler's changes to the context cannot be applied here\n", e->sig);
        changed = 0;
    }
    if (mode == DL_ENGINE || (mode == DL_JIT && changed)) {
        for (int i = 0; i < 29; i++) c->x[i] = f.mc.x[i];
        c->x[29] = f.mc.fp; c->x[30] = f.mc.lr; c->sp = f.mc.sp; c->pc = f.mc.pc;
        c->n = f.mc.cpsr >> 31 & 1; c->z = f.mc.cpsr >> 30 & 1; c->c = f.mc.cpsr >> 29 & 1; c->v = f.mc.cpsr >> 28 & 1;
        for (int i = 0; i < 32; i++) c->vr[i] = f.mc.v[i];
        c->excl_addr = 0; c->excl_size = 0;    // exception return clears the exclusive monitor
        uint32_t fpcr0 = c->fpcr;
        c->fpcr = f.mc.fpcr;
        if (mode == DL_ENGINE) {
            c->fpsr = f.mc.fpsr;               // the host flags were folded in (a64_fpsr_get) and dropped
            if (c->fpcr != fpcr0) a64_fp_sync(c);
        } else {
            c->fpsr = fpsr_saved;
            t_resume_fpsr = f.mc.fpsr;         // applied by resume_fp, with FPCR
        }
        if (g_log_calls > 1 && given.pc != f.mc.pc) fprintf(stderr, "a64run: signal %d handler redirected the guest to pc=0x%llx\n", e->sig, (unsigned long long)c->pc);
        return mode == DL_JIT;
    }
    c->sp = sp_saved;
    c->pc = pc_saved;
    c->fpsr = fpsr_saved;            // sigreturn restores FPSR (the host restores its MXCSR itself)
    if (mode == DL_JIT) c->excl_addr = 0;
    return 0;
}
// Translated code at a precise boundary (jit_precise): run the handler from the host handler.
static void deliver_jit(CPU *c, PendSig *e, ucontext_t *huc, uint64_t pc) {
    A64Tls *T = &a64_tls;
    if (run_handler(c, e, huc, DL_JIT, pc)) ctx_redirect(huc);
    else ctx_tail(T, huc);
}
// Delivery at an engine boundary where NZCV is dead (the JIT may never have stored it): the
// instructions interpreted since, and bit 31 once one of them set NZCV (the struct is exact again).
// (t_fwait, declared above)
static void pend_take(A64Tls *T, PendSig *e) {
    t_fwait = 0;
    *e = t_pend;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    T->sigp = 0;
    pend_flags(T, 0);
}
// The guest's mask m becomes the thread's (a handler returned with it in its context). A signal
// deferred meanwhile takes m as its own mask and keeps the others blocked until it is delivered;
// if m blocks it, it goes back to the kernel, pending. Returns the mask to install.
static sigset_t pend_mask(A64Tls *T, sigset_t m) {
    if (T->sigp) {
        if (sigismember(&m, t_pend.sig)) { int s = t_pend.sig; T->sigp = 0; pend_flags(T, 0); t_fwait = 0; pthread_kill(pthread_self(), s); }
        else { t_pend.omask = m; m |= g_async_set; }
    }
    return m;
}
int a64_sig_deliver(CPU *c) {
    A64Tls *T = &a64_tls;
    if (!T->sigp) {
        c->pend = 0;
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
        if (T->sigp) c->pend = 1;
        return 0;
    }
    // NZCV may be stale here: interpret on until an instruction has set it, or for at most 64
    // instructions (a loop that never reads its flags may never stop at a point where they are
    // live; there the handler sees the last stored NZCV, which the code ahead overwrites anyway).
    if (!(t_fwait >> 31) && (t_fwait & 0xff) < 64 && jit_flags_dead(c->pc)) {
        t_fwait = (t_fwait + 1) | (jit_sets_flags(c->pc) ? 1u << 31 : 0);
        return -1;
    }
    int saved_errno = errno;
    PendSig e; pend_take(T, &e);
    run_handler(c, &e, NULL, DL_ENGINE, c->pc);
    errno = saved_errno;
    return 1;
}
// A single-step trap (see the comment above): deliver at a precise boundary, or stop stepping
// where translated code is left.
static void step_trap(ucontext_t *huc) {
    int saved_errno = errno;
    A64Tls *T = &a64_tls;
    CPU *c = T->cpu;
    if (!T->sigp || !c) { huc->uc_mcontext->__ss.__rflags &= ~A64_EFL_TF; t_stepping = 0; errno = saved_errno; return; }
    CPU *jc = NULL; uint64_t jpc = 0;
    int w = jit_precise(huc, &jc, &jpc);
    PendSig e;
    if (w == 1 && jc == c) { pend_take(T, &e); deliver_jit(c, &e, huc, jpc); errno = saved_errno; return; }
    if (w == 0 && ++t_steps < 200000) { errno = saved_errno; return; }   // inside translated code: step on
    huc->uc_mcontext->__ss.__rflags &= ~A64_EFL_TF; t_stepping = 0;
    if (w == 0) {                    // no boundary found (should not happen): deliver as before
        if (g_log_calls) fprintf(stderr, "a64run: signal %d: no instruction boundary reached\n", t_pend.sig);
        pend_take(T, &e); run_handler(c, &e, huc, DL_HOST, c->pc); ctx_tail(T, huc);
    } else if (!image_for_code(c->pc)) {   // into a host call
        pend_take(T, &e); run_handler(c, &e, huc, DL_HOST, c->pc); ctx_tail(T, huc);
    }                                // else into a helper or the dispatcher: they test CPU.pend
    errno = saved_errno;
}
static void sig_sync(int sig, siginfo_t *info, void *uc_);
static void sig_dispatch(int sig, siginfo_t *info, void *uc_) {
    int saved_errno = errno;
    uint64_t gh = (sig > 0 && sig < NSIG) ? g_sig_guest[sig] : 0;
    if (!gh || a64_thread_exiting()) { errno = saved_errno; return; }
    CPU *c = a64_thread_cpu();
    // A fault (kill and pthread_kill give si_code 0). (The kernel fills in si_code from the
    // thread's last exception even for a sent signal: after a64run's single steps a sent SIGILL
    // or SIGFPE reads as ILL_ILLOPC or FPE_FLTINV. Guest code never raises those two - the engines
    // do not fault that way - so a real one comes from native code, in a host call.)
    if (info && info->si_code != 0 &&
        (sig == SIGSEGV || sig == SIGBUS || ((sig == SIGILL || sig == SIGFPE) && !image_for_code(c->pc)))) {
        errno = saved_errno;
        sig_sync(sig, info, uc_);
        return;
    }
    A64Tls *T = &a64_tls;
    ucontext_t *huc = (ucontext_t *)uc_;
    if (!huc || !huc->uc_mcontext) huc = NULL;
    PendSig e;
    memset(&e, 0, sizeof e);
    e.sig = sig; e.flags = g_sig_flags[sig]; e.gh = gh; e.samask = g_sig_samask[sig];
    if (huc) e.omask = huc->uc_sigmask; else pthread_sigmask(SIG_BLOCK, NULL, &e.omask);
    if (info) e.info = *info;
    if ((sig == SIGILL || sig == SIGFPE) && e.info.si_code) e.info.si_code = 0;   // sent: the code was stale (above)
    // (Every asynchronous signal is blocked here: the host handlers have them all in sa_mask.)
    // Another signal waits already: only one that cannot be blocked gets here then (a SIGSEGV,
    // SIGBUS, SIGILL, SIGFPE or SIGTRAP sent with kill). The waiting one goes back to the kernel,
    // pending (the mask still blocks it), and this one takes its place.
    if (T->sigp) {
        PendSig o; pend_take(T, &o);
        pthread_kill(pthread_self(), o.sig);
        e.omask = o.omask;           // the guest's mask (the thread's has every async signal blocked)
    }
    CPU *jc = NULL; uint64_t jpc = 0;
    int w = huc ? jit_precise(huc, &jc, &jpc) : -1;
    if (w == 1 && jc == c) deliver_jit(c, &e, huc, jpc);
    else if ((w < 0 && !image_for_code(c->pc)) || !huc) {
        // in a host call
        run_handler(c, &e, huc, DL_HOST, c->pc);
        ctx_tail(T, huc);
    } else {                         // wait for the next instruction boundary
        t_pend = e;
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
        T->sigp = 1;
        pend_flags(T, 1);
        huc->uc_sigmask |= g_async_set;
        if (w >= 0) { huc->uc_mcontext->__ss.__rflags |= A64_EFL_TF; t_stepping = 1; t_steps = 0; }
    }
    errno = saved_errno;
}
// A synchronous fault: the guest load or store is redirected when the handler changes the context.
static void sig_sync(int sig, siginfo_t *info, void *uc_) {
    int saved_errno = errno;
    uint64_t gh = (sig > 0 && sig < NSIG) ? g_sig_guest[sig] : 0;
    CPU *c = a64_thread_cpu();
    if (!gh) { errno = saved_errno; return; }
    ucontext_t *huc = (ucontext_t *)uc_;
    if (huc && !huc->uc_mcontext) huc = NULL;
    A64Tls *T = &a64_tls;
    // The guest's signal mask: an asynchronous signal waiting for an instruction boundary (it may
    // wait on through a fault, while single-stepping) has every other one blocked. It goes back to
    // the kernel, pending: it runs when the guest's mask allows (in or after this handler, or once
    // a handler that jumps out restored its mask), and never with the fault handler's registers
    // in the place of the interrupted ones.
    sigset_t gmask;
    if (huc) gmask = huc->uc_sigmask; else pthread_sigmask(SIG_BLOCK, NULL, &gmask);
    if (T->sigp) { PendSig o; pend_take(T, &o); pthread_kill(pthread_self(), o.sig); gmask = o.omask; }
    // Interrupted translated code: c->pc becomes the guest pc of that instruction, for the context
    // the handler sees. It is put back afterwards: the translated code may already have stored the
    // next pc (a block exit on its way to the dispatcher), and that must not be lost.
    uint64_t pc_saved = c->pc;
    if (huc && huc->uc_mcontext)
        jit_fix_pc(huc,
                   sig == SIGSEGV || sig == SIGBUS || sig == SIGILL || sig == SIGFPE || sig == SIGTRAP);
    struct { ucontext_t uc; A64Mcontext mc; } f;
    int sync_fault = 0;
    memset(&f, 0, sizeof f);
    if (huc) f.uc = *huc;
    f.uc.uc_sigmask = gmask;
    f.uc.uc_mcsize = sizeof(A64Mcontext); f.uc.uc_mcontext = (void *)&f.mc;
    for (int i = 0; i < 29; i++) f.mc.x[i] = c->x[i];
    f.mc.fp = c->x[29]; f.mc.lr = c->x[30]; f.mc.sp = c->sp; f.mc.pc = c->pc;
    // A guest load or store faulted: both engines have already advanced c->pc past it, while Arm
    // reports the faulting instruction itself. (In a host call c->pc is the host function, so a
    // fault in native code is left as it is.)
    if ((sig == SIGSEGV || sig == SIGBUS) && info && info->si_code != SI_USER && is_guest_text(c->pc) &&
        is_guest_text(c->pc - 4)) {
        uint32_t op = (*(const uint32_t *)(c->pc - 4) >> 25) & 0xf;
        if (op == 0x4 || op == 0x6 || op == 0xc || op == 0xe) { f.mc.pc = c->pc - 4; sync_fault = 1; }
    }
    f.mc.cpsr = ((uint32_t)c->n << 31) | ((uint32_t)c->z << 30) | ((uint32_t)c->c << 29) | ((uint32_t)c->v << 28);
    for (int i = 0; i < 32; i++) f.mc.v[i] = c->vr[i];
    uint32_t fpsr_saved = c->fpsr;   // FPSR: the collected flags plus those pending in the host FP state
    if (huc) {
        uint16_t sw; memcpy(&sw, &huc->uc_mcontext->__fs.__fpu_fsw, sizeof sw);
        f.mc.fpsr = a64_fpsr_at(c, huc->uc_mcontext->__fs.__fpu_mxcsr, sw);
    } else f.mc.fpsr = a64_fpsr_get(c);
    f.mc.fpcr = c->fpcr;
    if (info) f.mc.far = (uint64_t)info->si_addr;
    uint64_t sp_saved = c->sp;
    int use_alt = (g_sig_flags[sig] & SA_ONSTACK) && !(g_altstack.ss_flags & SS_DISABLE) && !g_on_altstack;
    if (use_alt) {
        f.uc.uc_stack = g_altstack; f.uc.uc_onstack = 1;
        // guest_invoke places the frame 256 bytes below c->sp
        c->sp = ((uint64_t)g_altstack.ss_sp + g_altstack.ss_size) & ~15ull;
        g_on_altstack = 1;
    } else if (g_on_altstack) f.uc.uc_onstack = 1;
    A64Mcontext given = f.mc;
    // the handler's mask: the guest's, its sa_mask, and the signal itself unless SA_NODEFER
    sigset_t hm = gmask | g_sig_samask[sig];
    if (!(g_sig_flags[sig] & SA_NODEFER)) sigaddset(&hm, sig);
    pthread_sigmask(SIG_SETMASK, &hm, NULL);
    GuestArgs a; memset(&a, 0, sizeof a);
    a.i[0] = (uint64_t)sig; a.i[1] = (uint64_t)info; a.i[2] = (uint64_t)&f.uc;
    guest_invoke(c, gh, &a);
    if (use_alt) g_on_altstack = 0;
    // On return, the mask the handler left in its context (a signal deferred during the handler
    // takes it as its own, pend_mask).
    pthread_sigmask(SIG_BLOCK, &g_async_set, NULL);
    sigset_t m = pend_mask(T, f.uc.uc_sigmask);
    if (huc) huc->uc_sigmask = m; else pthread_sigmask(SIG_SETMASK, &m, NULL);
    if (sync_fault && huc && T->level && T->level->c == c && T->cpu == c &&
        (memcmp(given.x, f.mc.x, sizeof given.x) || given.fp != f.mc.fp || given.lr != f.mc.lr ||
         given.sp != f.mc.sp || given.pc != f.mc.pc || given.cpsr != f.mc.cpsr ||
         memcmp(given.v, f.mc.v, sizeof given.v) || given.fpcr != f.mc.fpcr)) {
        for (int i = 0; i < 29; i++) c->x[i] = f.mc.x[i];
        c->x[29] = f.mc.fp; c->x[30] = f.mc.lr; c->sp = f.mc.sp; c->pc = f.mc.pc;
        c->n = f.mc.cpsr >> 31 & 1; c->z = f.mc.cpsr >> 30 & 1; c->c = f.mc.cpsr >> 29 & 1; c->v = f.mc.cpsr >> 28 & 1;
        for (int i = 0; i < 32; i++) c->vr[i] = f.mc.v[i];
        c->fpcr = f.mc.fpcr; c->fpsr = fpsr_saved; c->excl_addr = 0; c->excl_size = 0;
        t_resume_fpsr = f.mc.fpsr;           // applied by resume_fp, with FPCR
        if (g_log_calls) fprintf(stderr, "a64run: signal %d handler redirected the guest to pc=0x%llx\n", sig, (unsigned long long)c->pc);
        ctx_redirect(huc);
        errno = saved_errno;
        return;
    }
    c->sp = sp_saved;
    c->pc = pc_saved;
    c->fpsr = fpsr_saved;            // sigreturn restores FPSR (the host restores its MXCSR itself)
    ctx_tail(T, huc);                // a signal deferred during the handler waits on (single-steps)
    errno = saved_errno;
}
static void h_sigaltstack(CPU *c) {
    const stack_t *in = (const stack_t *)c->x[0]; stack_t *out = (stack_t *)c->x[1];
    stack_t old = g_altstack; if (g_on_altstack) old.ss_flags |= SS_ONSTACK;
    if (in) {
        if (g_on_altstack) { errno = EPERM; c->x[0] = (uint64_t)-1; return; }
        if (!(in->ss_flags & SS_DISABLE) && in->ss_size < MINSIGSTKSZ) { errno = ENOMEM; c->x[0] = (uint64_t)-1; return; }
        if (in->ss_flags & ~SS_DISABLE) { errno = EINVAL; c->x[0] = (uint64_t)-1; return; }
        g_altstack = *in;
    }
    if (out) *out = old;
    c->x[0] = 0;
}
// SIGSEGV and SIGBUS stay with a64run's own handler (it catches native calls into
// guest code); the guest's handlers for them are kept here and run from there.
// SIGTRAP too: a64run single-steps with it (step_trap).
static struct sigaction g_fault_act[3];   // SIGSEGV, SIGBUS, SIGTRAP as the guest set them
static int fault_idx(int sig) { return sig == SIGSEGV ? 0 : sig == SIGBUS ? 1 : sig == SIGTRAP ? 2 : -1; }
static int guest_fault_handler(int sig, void *info, void *uc) {
    if (fault_idx(sig) < 0 || sig == SIGTRAP || !g_sig_guest[sig]) return 0;
    if (g_log_calls) {   // the guest's handler takes the fault over (and may end the process its own way)
        const siginfo_t *si = info; const ucontext_t *u = uc; CPU *c = cur_cpu;
        Dl_info hd; uint64_t rip = u && u->uc_mcontext ? u->uc_mcontext->__ss.__rip : 0;
        fprintf(stderr, "a64run: signal %d (fault address %p) goes to the guest's handler: native rip=0x%llx%s%s, guest pc=0x%llx lr=0x%llx\n",
                sig, si ? si->si_addr : NULL, (unsigned long long)rip,
                rip && dladdr((void *)rip, &hd) && hd.dli_sname ? " in " : "", rip && dladdr((void *)rip, &hd) && hd.dli_sname ? hd.dli_sname : "",
                (unsigned long long)(c ? c->pc : 0), (unsigned long long)(c ? c->x[30] : 0));
        if (rip && dladdr((void *)rip, &hd) && hd.dli_sname) fprintf(stderr, "  native %s+0x%llx in %s\n", hd.dli_sname, (unsigned long long)(rip - (uint64_t)hd.dli_saddr), hd.dli_fname);
        Image *li = c ? image_for_addr(c->x[30]) : NULL;
        if (li) fprintf(stderr, "  lr is %s+0x%llx\n", li->path, (unsigned long long)(c->x[30] - li->header));
        if (c) { uint64_t fp = c->x[29];   // the guest's frame chain
            for (int k = 0; k < 16 && fp >= c->stack_lo && fp + 16 <= c->stack_hi && !(fp & 7); k++) {
                uint64_t ra = ((uint64_t *)fp)[1]; Image *ri = image_for_addr(ra);
                fprintf(stderr, "  #%d %s+0x%llx\n", k, ri ? ri->path : "?", (unsigned long long)(ri ? ra - ri->header : ra));
                fp = ((uint64_t *)fp)[0]; } }
        if (c) fprintf(stderr, "  x0=%llx x1=%llx x2=%llx sp=%llx stack=%llx-%llx\n", (unsigned long long)c->x[0], (unsigned long long)c->x[1], (unsigned long long)c->x[2], (unsigned long long)c->sp, (unsigned long long)c->stack_lo, (unsigned long long)c->stack_hi);
    }
    sig_dispatch(sig, info, uc);
    return 1;
}
// The host SIGTRAP handler: a64run's single steps (step_trap), else the guest's disposition.
static void trap_host(int sig, siginfo_t *info, void *uc) {
    ucontext_t *huc = uc;
    // (TF is only ever set by a64run: a trap with it set is a step, even after the stepping ended)
    if (huc && huc->uc_mcontext && (huc->uc_mcontext->__ss.__rflags & A64_EFL_TF)) { step_trap(huc); return; }
    if (g_sig_guest[SIGTRAP]) { sig_dispatch(sig, info, uc); return; }
    struct sigaction *ga = &g_fault_act[2];
    if (ga->sa_handler == SIG_IGN) return;
    if (ga->sa_handler != SIG_DFL) {           // a native handler
        if (ga->sa_flags & SA_SIGINFO) ga->sa_sigaction(sig, info, uc); else ga->sa_handler(sig);
        return;
    }
    signal(SIGTRAP, SIG_DFL);                  // the default action: the process ends
    sigset_t s; sigemptyset(&s); sigaddset(&s, SIGTRAP); pthread_sigmask(SIG_UNBLOCK, &s, NULL);
    raise(SIGTRAP);
}
static void signals_init(void) {
    sigfillset(&g_async_set);
    sigdelset(&g_async_set, SIGSEGV); sigdelset(&g_async_set, SIGBUS); sigdelset(&g_async_set, SIGILL);
    sigdelset(&g_async_set, SIGFPE); sigdelset(&g_async_set, SIGTRAP);
    sigdelset(&g_async_set, SIGKILL); sigdelset(&g_async_set, SIGSTOP);
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = trap_host; sa.sa_flags = SA_SIGINFO | SA_NODEFER; sa.sa_mask = g_async_set;
    sigaction(SIGTRAP, &sa, NULL);
    // The fault handlers (main.c) pass faults and kill-sent SIGSEGV/SIGBUS to sig_dispatch and
    // sig_sync: they too run with every asynchronous signal blocked.
    int fs[] = { SIGSEGV, SIGBUS, SIGILL };
    for (int i = 0; i < 3; i++) {
        struct sigaction o;
        if (sigaction(fs[i], NULL, &o) == 0 && (o.sa_flags & SA_SIGINFO)) { o.sa_mask |= g_async_set; sigaction(fs[i], &o, NULL); }
    }
}
static void h_sigaction(CPU *c) {
    int sig = (int)c->x[0];
    struct sigaction *in = (struct sigaction *)c->x[1], copy, old;
    struct sigaction *outp = (struct sigaction *)c->x[2];
    int fi = fault_idx(sig);
    if (fi >= 0) {
        struct sigaction prev = g_fault_act[fi];
        if (in) {
            g_fault_act[fi] = *in;
            uint64_t h = (uint64_t)in->sa_handler;
            g_sig_guest[sig] = is_guest_text(h) ? h : 0;
            g_sig_flags[sig] = in->sa_flags; g_sig_samask[sig] = in->sa_mask;
        }
        if (outp) *outp = prev;
        c->x[0] = 0;
        return;
    }
    uint64_t prev_guest = (sig > 0 && sig < NSIG) ? g_sig_guest[sig] : 0;
    int prev_flags = (sig > 0 && sig < NSIG) ? g_sig_flags[sig] : 0;
    sigset_t prev_samask = (sig > 0 && sig < NSIG) ? g_sig_samask[sig] : 0;
    if (in) {
        copy = *in;
        uint64_t h = (uint64_t)copy.sa_handler;
        if (sig > 0 && sig < NSIG && is_guest_text(h)) {
            g_sig_guest[sig] = h; g_sig_flags[sig] = copy.sa_flags; g_sig_samask[sig] = copy.sa_mask;
            copy.sa_sigaction = sig_dispatch; copy.sa_flags |= SA_SIGINFO;
            // sig_dispatch runs with every asynchronous signal blocked (it may defer this one, and
            // nothing may nest before it returns); the guest's handler gets its own sa_mask.
            copy.sa_mask |= g_async_set;
        } else {
            if (sig > 0 && sig < NSIG) g_sig_guest[sig] = 0;
            copy.sa_handler = (void (*)(int))handler_to_host(h);
        }
    }
    int r = sigaction(sig, in ? &copy : NULL, outp ? &old : NULL);
    if (r != 0 && in && sig > 0 && sig < NSIG) { g_sig_guest[sig] = prev_guest; g_sig_flags[sig] = prev_flags; g_sig_samask[sig] = prev_samask; }
    if (r == 0 && outp) {
        uint64_t h = (uint64_t)old.sa_handler, g;
        if (h == (uint64_t)sig_dispatch && prev_guest) { g = prev_guest; old.sa_flags = prev_flags; old.sa_mask = prev_samask; }
        else {
            g = handler_to_guest(h);
            if (g == (uint64_t)SIG_DFL && h != g) { memset(&old, 0, sizeof old); }
        }
        old.sa_handler = (void (*)(int))g;
        *outp = old;
    }
    c->x[0] = (uint64_t)(int64_t)r;
}
static void h_signal(CPU *c) { // also bsd_signal: identical on Darwin (SA_RESTART semantics)
    int sig = (int)c->x[0];
    struct sigaction sa, old; memset(&sa, 0, sizeof sa);
    sa.sa_handler = (void (*)(int))c->x[1]; sa.sa_flags = SA_RESTART;
    uint64_t saved[3] = { c->x[0], c->x[1], c->x[2] };
    c->x[0] = (uint64_t)sig; c->x[1] = (uint64_t)&sa; c->x[2] = (uint64_t)&old;
    h_sigaction(c);
    uint64_t r = c->x[0];
    c->x[1] = saved[1]; c->x[2] = saved[2];
    c->x[0] = r == 0 ? (uint64_t)old.sa_handler : (uint64_t)SIG_ERR;
}

// ---------------------------------------------------------------- long double helpers
// nexttoward*(x, long double y): arm64 passes y as a double in d1; the x86_64
// functions want an 80-bit long double on the stack.
static void h_nexttoward(CPU *c)  { double x = c->vr[0].df[0], y = c->vr[1].df[0]; memset(&c->vr[0], 0, 16); c->vr[0].df[0] = nexttoward(x, (long double)y); }
static void h_nexttowardf(CPU *c) { float x = c->vr[0].f[0]; double y = c->vr[1].df[0]; memset(&c->vr[0], 0, 16); c->vr[0].f[0] = nexttowardf(x, (long double)y); }

// ---------------------------------------------------------------- floating-point environment
// The interpreter does guest FP arithmetic with host SSE instructions, so the live rounding mode is
// the host MXCSR's. The fe* functions work on that, translated to the arm64 encodings (FPCR[23:22]
// rounding, FPSR[4:0] IOC DZC OFC UFC IXC, FPSR[7] IDC). The exception flags are read and written
// only through a64_fpsr_get/a64_fpsr_set (simd.c), as `mrs fpsr`/`msr fpsr` do: flags raised by guest
// FP instructions and by native code stay pending in MXCSR and the x87 status word until then.
// Apple arm64 fenv_t is { u64 fpsr; u64 fpcr; }.
#define A_INVALID 1
#define A_DIVBYZERO 2
#define A_OVERFLOW 4
#define A_UNDERFLOW 8
#define A_INEXACT 16
#define A_FLUSHTOZERO 0x80
#define A_ALL 0x9f
#define A_RMASK 0x00C00000u
#define A_FZ 0x01000000u
typedef struct { uint64_t fpsr, fpcr; } a64_fenv_t;
static const a64_fenv_t g_dfl_env = { 0, 0 }, g_dfl_nodenorm_env = { 0, A_FZ };
static int x_round_from_a(uint32_t r) {
    r &= A_RMASK; return r == 0x00400000u ? FE_UPWARD : r == 0x00800000u ? FE_DOWNWARD : r == 0x00C00000u ? FE_TOWARDZERO : FE_TONEAREST;
}
static uint32_t mxcsr_get(void) { uint32_t m; __asm__ volatile("stmxcsr %0" : "=m"(m)); return m; }
static void mxcsr_set(uint32_t m) { __asm__ volatile("ldmxcsr %0" : : "m"(m)); }
static int fe_flags(CPU *c) { return (int)(a64_fpsr_get(c) & A_ALL); }
static void fe_sync(CPU *c) {   // CPU.fpcr rounding/FZ follow the host
    // read SSE's MXCSR (what the interpreter computes with), not the x87 word the host fegetround reports
    uint32_t m = mxcsr_get();
    static const uint32_t a_rc[4] = { 0, 0x00800000u, 0x00400000u, 0x00C00000u }; // MXCSR RC: RN, RM(down), RP(up), RZ
    c->fpcr = (c->fpcr & ~(A_RMASK | A_FZ)) | a_rc[(m >> 13) & 3] | ((m & 0x8000) ? A_FZ : 0);
}
static void fe_set_flags(CPU *c, int a) {   // set exactly the arm64 flags `a`
    a64_fpsr_set(c, (a64_fpsr_get(c) & ~(uint32_t)A_ALL) | (uint32_t)(a & A_ALL));
}
static void fe_set_control(CPU *c, uint32_t fpcr) {
    a64_fpsr_get(c);                       // collect flags raised under the old control first
    fesetround(x_round_from_a(fpcr));
    uint32_t m = mxcsr_get() & ~0x8040u;
    if (fpcr & A_FZ) m |= 0x8040;          // flush-to-zero + denormals-are-zero
    mxcsr_set(m);
    c->fpcr = fpcr;
}
// The guest runs on a stack a64run allocated, not the host thread's: report that one for the
// current thread (Go's cgo checks its sp lies within these bounds).
static void h_pthread_get_stackaddr_np(CPU *c) {
    if ((pthread_t)c->x[0] == pthread_self()) c->x[0] = c->stack_hi;
    else c->x[0] = (uint64_t)pthread_get_stackaddr_np((pthread_t)c->x[0]);
}
static void h_pthread_get_stacksize_np(CPU *c) {
    if ((pthread_t)c->x[0] == pthread_self()) c->x[0] = c->stack_hi - c->stack_lo;
    else c->x[0] = pthread_get_stacksize_np((pthread_t)c->x[0]);
}

static void h_fegetround(CPU *c) { fe_sync(c); c->x[0] = c->fpcr & A_RMASK; }
static void h_fesetround(CPU *c) {
    uint32_t r = (uint32_t)c->x[0];
    if (r & ~A_RMASK) { c->x[0] = (uint64_t)-1; return; }
    fe_sync(c); fe_set_control(c, (c->fpcr & ~A_RMASK) | r); c->x[0] = 0;
}
static void h_fetestexcept(CPU *c) { c->x[0] = (uint32_t)(fe_flags(c) & (int)c->x[0]); }
static void h_feclearexcept(CPU *c) {
    int e = (int)c->x[0] & A_ALL;
    fe_set_flags(c, fe_flags(c) & ~e); c->x[0] = 0;
}
static void h_feraiseexcept(CPU *c) {
    int e = (int)c->x[0] & A_ALL;
    fe_set_flags(c, fe_flags(c) | e); c->x[0] = 0;
}
static void h_fegetexceptflag(CPU *c) { *(uint16_t *)c->x[0] = (uint16_t)(fe_flags(c) & (int)c->x[1]); c->x[0] = 0; }
static void h_fesetexceptflag(CPU *c) {
    int e = (int)c->x[1] & A_ALL, v = *(const uint16_t *)c->x[0];
    fe_set_flags(c, (fe_flags(c) & ~e) | (v & e)); c->x[0] = 0;
}
static const a64_fenv_t *fe_env_arg(uint64_t p) {
    static uint64_t host_dfl, host_nodenorm;
    if (!host_dfl) { host_dfl = (uint64_t)dlsym(RTLD_DEFAULT, "_FE_DFL_ENV"); host_nodenorm = (uint64_t)dlsym(RTLD_DEFAULT, "_FE_DFL_DISABLE_SSE_DENORMS_ENV"); }
    if (p && p == host_dfl) return &g_dfl_env;          // in case the guest holds the host's object
    if (p && p == host_nodenorm) return &g_dfl_nodenorm_env;
    return (const a64_fenv_t *)p;
}
static void h_fegetenv(CPU *c) {
    a64_fenv_t *e = (a64_fenv_t *)c->x[0];
    fe_sync(c); e->fpsr = a64_fpsr_get(c); e->fpcr = c->fpcr; c->x[0] = 0;
}
static void h_fesetenv(CPU *c) {
    const a64_fenv_t *e = fe_env_arg(c->x[0]);
    a64_fenv_t v = *e;
    fe_set_control(c, (uint32_t)v.fpcr);
    a64_fpsr_set(c, (uint32_t)v.fpsr);
    c->x[0] = 0;
}
static void h_feholdexcept(CPU *c) {
    h_fegetenv(c);                          // x0 = 0 afterwards; the env pointer was read first
    fe_set_flags(c, 0);                     // non-stop mode: arm64 traps are never enabled here
    c->x[0] = 0;
}
static void h_feupdateenv(CPU *c) {
    int raised = fe_flags(c);
    h_fesetenv(c);
    fe_set_flags(c, fe_flags(c) | raised);
    c->x[0] = 0;
}

// ---------------------------------------------------------------- pthread cleanup handlers
// pthread_cleanup_push/pop are macros that link a record (routine, arg) into
// pthread_self()->__cleanup_stack; the host's pthread_exit (also reached from
// cancellation) calls the routines natively. Swap guest routines for native
// stubs before that can happen.
static void fix_cleanup_stack(pthread_t t) {
    if (!t) return;
    struct __darwin_pthread_handler_rec *h = t->__cleanup_stack;
    for (int n = 0; h && n < 4096; h = h->__next, n++)
        if (is_guest_text((uint64_t)h->__routine)) h->__routine = (void (*)(void *))bridge_host_ptr_for_guest_fn((uint64_t)h->__routine);
}
static void h_pthread_exit(CPU *c) { fix_cleanup_stack(pthread_self()); pthread_exit((void *)c->x[0]); }
static void h_pthread_testcancel(CPU *c) { (void)c; fix_cleanup_stack(pthread_self()); pthread_testcancel(); }
static void h_pthread_cancel(CPU *c) {
    pthread_t t = (pthread_t)c->x[0];
    if (t == pthread_self()) fix_cleanup_stack(t);
    else if (pthread_kill(t, 0) == 0) fix_cleanup_stack(t);   // best effort: handlers pushed so far
    c->x[0] = (uint64_t)(int64_t)pthread_cancel(t);
}

// ---------------------------------------------------------------- symbol resolution
static void h_dlsym(CPU *c);
static void h_dlopen(CPU *c);
static void h_dlclose(CPU *c);
static void h_sysctlbyname(CPU *c); static void h_sysctl(CPU *c); static void h_uname(CPU *c);
static void h_cond_wake(CPU *c); static void h_cond_signal(CPU *c); static void h_cond_wait(CPU *c); static void h_cond_timedwait(CPU *c); static void h_cond_destroy(CPU *c);
static void h_vm_remap(CPU *c);
static void h_mmap(CPU *c); static void h_getpagesize(CPU *c); static void h_sysconf(CPU *c); static void h_vm_allocate(CPU *c);
static void h_SSLGetNegotiatedCipher(CPU *c); static void h_SSLGetSupportedCiphers(CPU *c);
static void h_SSLGetEnabledCiphers(CPU *c); static void h_SSLSetEnabledCiphers(CPU *c);
static void h_CFStringGetCStringPtr(CPU *c); static void h_CFStringGetCString(CPU *c);
static void h_CFStringGetCharactersPtr(CPU *c); static void h_CFStringGetLength(CPU *c);
static struct { const char *name; special_fn fn; } special_names[] = {
    {"printf", h_printf}, {"vprintf", h_vprintf}, {"fprintf", h_fprintf}, {"vfprintf", h_vfprintf},
    {"dprintf", h_dprintf}, {"vdprintf", h_vdprintf}, {"sprintf", h_sprintf}, {"vsprintf", h_vsprintf},
    {"snprintf", h_snprintf}, {"vsnprintf", h_vsnprintf}, {"asprintf", h_asprintf}, {"vasprintf", h_vasprintf},
    {"__sprintf_chk", h_sprintf_chk}, {"__vsprintf_chk", h_vsprintf_chk}, {"__snprintf_chk", h_snprintf_chk},
    {"__vsnprintf_chk", h_vsnprintf_chk}, {"syslog", h_syslog}, {"vsyslog", h_vsyslog},
    {"err", h_err}, {"errx", h_errx}, {"verr", h_verr}, {"verrx", h_verrx},
    {"warn", h_warn}, {"warnx", h_warnx}, {"vwarn", h_vwarn}, {"vwarnx", h_vwarnx},
    {"scanf", h_scanf}, {"sscanf", h_sscanf}, {"fscanf", h_fscanf}, {"vscanf", h_vscanf}, {"vsscanf", h_vsscanf}, {"vfscanf", h_vfscanf},
    {"snprintf_l", h_snprintf_l}, {"vsnprintf_l", h_vsnprintf_l}, {"sprintf_l", h_sprintf_l}, {"vsprintf_l", h_vsprintf_l},
    {"asprintf_l", h_asprintf_l}, {"vasprintf_l", h_vasprintf_l}, {"printf_l", h_printf_l}, {"vprintf_l", h_vprintf_l},
    {"fprintf_l", h_fprintf_l}, {"vfprintf_l", h_vfprintf_l},
    {"sscanf_l", h_sscanf_l}, {"vsscanf_l", h_vsscanf_l}, {"fscanf_l", h_fscanf_l}, {"scanf_l", h_scanf_l},
    {"vfscanf_l", h_vfscanf_l}, {"vscanf_l", h_vscanf_l},
    {"wscanf", h_wscanf}, {"swscanf", h_swscanf}, {"fwscanf", h_fwscanf},
    {"vwscanf", h_vwscanf}, {"vswscanf", h_vswscanf}, {"vfwscanf", h_vfwscanf},
    {"wscanf_l", h_wscanf_l}, {"swscanf_l", h_swscanf_l}, {"fwscanf_l", h_fwscanf_l},
    {"vwscanf_l", h_vwscanf_l}, {"vswscanf_l", h_vswscanf_l}, {"vfwscanf_l", h_vfwscanf_l},
    {"open", h_open}, {"openat", h_openat}, {"fcntl", h_fcntl}, {"ioctl", h_ioctl},
    {"execl", h_execl}, {"execlp", h_execlp}, {"execle", h_execle},
    {"setjmp", h_setjmp}, {"_setjmp", h__setjmp}, {"sigsetjmp", h_sigsetjmp},
    {"longjmp", h_longjmp}, {"_longjmp", h__longjmp}, {"siglongjmp", h_longjmp},
    {"__chkstk_darwin", h_nop}, {"_tlv_bootstrap", h_tlv_bootstrap},
    {"_NSGetExecutablePath", h_NSGetExecutablePath}, {"sigaction", h_sigaction}, {"sigaltstack", h_sigaltstack},
    {"signal", h_signal}, {"bsd_signal", h_signal}, {"dlsym", h_dlsym}, {"dlopen", h_dlopen}, {"dlclose", h_dlclose}, {"sysctlbyname", h_sysctlbyname}, {"sysctl", h_sysctl}, {"uname", h_uname},
    {"pthread_cond_broadcast", h_cond_wake}, {"pthread_cond_signal", h_cond_signal}, {"pthread_cond_wait", h_cond_wait},
    {"pthread_cond_timedwait", h_cond_timedwait}, {"pthread_cond_destroy", h_cond_destroy}, {"vm_remap", h_vm_remap},
    {"mmap", h_mmap}, {"getpagesize", h_getpagesize}, {"sysconf", h_sysconf}, {"vm_allocate", h_vm_allocate}, {"mach_vm_allocate", h_vm_allocate}, {"mach_vm_remap", h_vm_remap},
    {"SSLGetNegotiatedCipher", h_SSLGetNegotiatedCipher}, {"SSLGetSupportedCiphers", h_SSLGetSupportedCiphers},
    {"SSLGetEnabledCiphers", h_SSLGetEnabledCiphers}, {"SSLSetEnabledCiphers", h_SSLSetEnabledCiphers},
    {"CFStringGetCStringPtr", h_CFStringGetCStringPtr}, {"CFStringGetCString", h_CFStringGetCString},
    {"CFStringGetCharactersPtr", h_CFStringGetCharactersPtr}, {"CFStringGetLength", h_CFStringGetLength},
    {"nexttoward", h_nexttoward}, {"nexttowardf", h_nexttowardf},
    {"pthread_get_stackaddr_np", h_pthread_get_stackaddr_np}, {"pthread_get_stacksize_np", h_pthread_get_stacksize_np},
    {"fegetround", h_fegetround}, {"fesetround", h_fesetround}, {"fetestexcept", h_fetestexcept},
    {"feclearexcept", h_feclearexcept}, {"feraiseexcept", h_feraiseexcept},
    {"fegetexceptflag", h_fegetexceptflag}, {"fesetexceptflag", h_fesetexceptflag},
    {"fegetenv", h_fegetenv}, {"fesetenv", h_fesetenv}, {"feholdexcept", h_feholdexcept}, {"feupdateenv", h_feupdateenv},
    {"pthread_exit", h_pthread_exit}, {"pthread_testcancel", h_pthread_testcancel}, {"pthread_cancel", h_pthread_cancel},
    {"_dyld_find_unwind_sections", h_dyld_find_unwind_sections}, {"dladdr", h_dladdr},
    {"_Block_object_assign", h_Block_object_assign},
    {"wprintf", h_wprintf}, {"fwprintf", h_fwprintf}, {"swprintf", h_swprintf},
    {"vwprintf", h_vwprintf}, {"vfwprintf", h_vfwprintf}, {"vswprintf", h_vswprintf},
};

// long double is 64-bit on arm64 but 80-bit on x86_64: route to the double versions
static const char *long_double_fns[] = {
    "acosl","asinl","atanl","atan2l","cosl","sinl","tanl","acoshl","asinhl","atanhl","coshl","sinhl","tanhl",
    "expl","exp2l","expm1l","logl","log10l","log2l","log1pl","powl","sqrtl","cbrtl","fabsl","floorl","ceill",
    "roundl","truncl","fmodl","hypotl","frexpl","ldexpl","modfl","fmal","fmaxl","fminl","copysignl","nanl",
    "rintl","nearbyintl","lroundl","llroundl","lrintl","llrintl","remainderl","remquol","scalbnl","scalblnl",
    "logbl","ilogbl","erfl","erfcl","lgammal","tgammal","fdiml","nextafterl",
    "cabsl","cargl","cimagl","creall","conjl","cprojl","cexpl","clogl","cpowl","csqrtl",
    "csinl","ccosl","ctanl","casinl","cacosl","catanl","csinhl","ccoshl","ctanhl","casinhl","cacoshl","catanhl", NULL };
static const char *long_double_alias[][2] = {
    {"strtold", "strtod"}, {"strtold_l", "strtod_l"}, {"wcstold", "wcstod"}, {"wcstold_l", "wcstod_l"},
    {"nexttowardl", "nextafter"}, {NULL, NULL} };

static struct { const char *name; special_fn fn; } extra_specials[256]; static int n_extra;
static void reg_special(const char *name, special_fn fn) { if (n_extra < 256) { extra_specials[n_extra].name = name; extra_specials[n_extra].fn = fn; n_extra++; } }
static uint64_t special_by_name(const char *name) {
    for (int i = 0; i < n_extra; i++) {
        if (strcmp(extra_specials[i].name, name)) continue;
        uint64_t a = (uint64_t)dlsym(RTLD_DEFAULT, name);
        if (!a) a = fake_addr();
        Special *s = special_slot(a, 1); s->fn = extra_specials[i].fn; s->name = extra_specials[i].name;
        return a;
    }
    for (size_t i = 0; i < sizeof special_names / sizeof *special_names; i++) {
        if (strcmp(special_names[i].name, name)) continue;
        uint64_t a = (uint64_t)dlsym(RTLD_DEFAULT, name);
        if (!a) a = fake_addr();
        Special *s = special_slot(a, 1); s->fn = special_names[i].fn; s->name = special_names[i].name;
        return a;
    }
    return 0;
}

static void *lib_handle(const char *libpath) {
    if (!libpath) return NULL;
    for (int i = 0; i < g_nimages; i++)
        for (int k = 0; k < g_images[i]->ndylibs; k++)
            if (g_images[i]->dylib_names[k] == libpath || !strcmp(g_images[i]->dylib_names[k], libpath)) return g_images[i]->dylib_handles[k];
    return NULL;
}

// Itanium-mangled complete/base constructor or destructor (C1/C2/C3/D1/D2)?
static int is_ctor_dtor(const char *name) {
    if (strncmp(name, "_ZN", 3)) return 0;
    for (const char *p = name + 3; p[0] && p[1] && p[2]; p++)
        if ((p[0] == 'C' && p[1] >= '1' && p[1] <= '3') || (p[0] == 'D' && (p[1] == '1' || p[1] == '2')))
            if ((p[2] == 'E' || p[2] == 'I' || p[2] == 'B') && (p[-1] < '0' || p[-1] > '9' || p - name > 3)) {
                // must follow a complete source name: preceding char is a letter/digit/underscore ending an identifier
                char q = p[-1];
                if ((q >= 'a' && q <= 'z') || (q >= 'A' && q <= 'Z') || (q >= '0' && q <= '9') || q == '_' || q == 'E') return 1;
            }
    return 0;
}

// C signatures missing from the generated table (compiler runtime helpers)
static const struct CSig extra_csigs[] = {
    {"__mulsc3", "jfffff", -1}, {"__divsc3", "jfffff", -1},
    {"__muldc3", "jddddd", -1}, {"__divdc3", "jddddd", -1},
    {NULL, NULL, 0} };
static const struct CSig *csig_lookup(const char *name) {
    const struct CSig *cs = csig_find(name);
    for (int i = 0; !cs && extra_csigs[i].name; i++) if (!strcmp(extra_csigs[i].name, name)) cs = &extra_csigs[i];
    return cs;
}

// printf- and scanf-like functions of the host libraries (fmt from hostsigs.inc: kind << 8 |
// format parameter + 1). The guest's arguments are formatted here the Apple arm64 way (every
// variable argument in an 8-byte stack slot), then the native function gets "%s" and the text,
// through the signature path (so its other arguments are placed as usual). scanf-likes collect the
// pointers and call the "..." version natively.
static void h_hostfmt(CPU *c) {
    Special *s = special_slot(c->pc, 0);
    if (!s || !s->sig) return;
    int kind = s->fmt >> 8, fi = (s->fmt & 0xff) - 1;
    int reg[32];   // the x register of each parameter (-1: not in one)
    abi_sig_int_regs(s->sig, reg, 32);
    if (fi < 0 || fi >= 31 || reg[fi] < 0 || (kind % 2 == 0 && reg[fi + 1] != reg[fi] + 1)) { abi_call_host(c, c->pc, s->sig, s->nfixed); return; }
    if (kind == 5) { wide_printf_call(c, s->nfixed, fi, 0); return; }   // wchar_t printf "..."
    const char *fmt = (const char *)c->x[reg[fi]];
    if (kind == 3 || kind == 4) {   // scanf: the pointers go to the native "..." function
        uint64_t fn = c->pc;
        if (kind == 4) {   // SDL_vsscanf -> SDL_sscanf
            Dl_info di; char nm[256];
            const char *base = s->name; const char *v = strstr(base, "vs");
            if (!v || !dladdr((void *)fn, &di)) { abi_call_host(c, fn, s->sig, s->nfixed); return; }
            snprintf(nm, sizeof nm, "%.*s%s", (int)(v - base), base, v + 1);
            void *h = dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
            fn = h ? (uint64_t)dlsym(h, nm) : 0;
            if (!fn) { abi_call_host(c, c->pc, s->sig, s->nfixed); return; }
        }
        do_scanf(c, (void *)fn, fi + 1, kind == 3 ? va_stack(c) : va_ptr(c->x[reg[fi] + 1]));
        return;
    }
    Buf b = {0};
    VA va = kind == 1 ? va_stack(c) : va_ptr(c->x[reg[fi] + 1]);
    guest_format(&b, fmt, &va);
    uint64_t save_sp = c->sp;
    static const char pct_s[] = "%s";
    uint64_t slots[8] = { (uint64_t)b.p };   // the one variable argument, as the arm64 caller would have passed it
    c->x[reg[fi]] = (uint64_t)pct_s;
    if (kind == 1) c->sp = (uint64_t)slots;   // abi_call_host reads the variable part at sp
    else c->x[reg[fi] + 1] = (uint64_t)slots; // a guest va_list is a pointer to the slots
    abi_call_host(c, c->pc, s->sig, s->nfixed);
    c->sp = save_sp;   // argument registers need no restoring (x0 holds the result)
    free(b.p);
}

// Functions returning other functions of their library by name (GL, AL extension and Vulkan
// entry points): the result is annotated like an import of that name, so the guest's calls
// through it get the signature it needs. arg: the parameter holding the name (-1: fixed name).
static struct { const char *name; int arg; const char *fixed; } procaddr_fns[] = {
    {"SDL_GL_GetProcAddress", 0, NULL}, {"SDL_EGL_GetProcAddress", 0, NULL},
    {"alGetProcAddress", 0, NULL}, {"alcGetProcAddress", 1, NULL},
    {"vkGetInstanceProcAddr", 1, NULL}, {"vkGetDeviceProcAddr", 1, NULL},
    {"SDL_Vulkan_GetVkGetInstanceProcAddr", -1, "vkGetInstanceProcAddr"},
    {NULL, 0, NULL} };
static void annotate_host_fn(uint64_t a, const char *name);
static void h_procaddr(CPU *c) {
    Special *s = special_slot(c->pc, 0);
    uint64_t args[8]; for (int i = 0; i < 8; i++) args[i] = c->x[i];
    uint64_t r = host_call_ints((void *)c->pc, args, 8);
    const char *nm = NULL;
    for (int i = 0; procaddr_fns[i].name; i++)
        if (s && s->name && !strcmp(procaddr_fns[i].name, s->name)) nm = procaddr_fns[i].arg < 0 ? procaddr_fns[i].fixed : (const char *)c->x[procaddr_fns[i].arg];
    if (r && nm && !image_for_addr(r)) annotate_host_fn(r, nm);
    c->x[0] = r;
}

// A name the native library has under another name (hostlib_alias): called with the guest's
// registers as they are (the wrappers take the same arguments as their target's ctl call).
static void h_alias(CPU *c) {
    Special *s = special_slot(c->pc, 0);
    uint64_t args[8]; for (int i = 0; i < 8; i++) args[i] = c->x[i];
    c->x[0] = host_call_ints((void *)s->target, args, 8);
}

// A plain C function (scalars in registers only): calls to it skip the generic path's argument
// scan and guest stack copy (see bridge_host_call_inner). Not for anything Swift, C++ or special.
// Pure functions (HostPlan.pure): libSystem functions that only work on the data they are given:
// they never call back into the program, never throw, and take no pointer that would need
// converting (a guest function or block) - translated code calls them directly (jit.c), with the
// arguments in registers. Those that compute with the FP environment are marked 'f' (the guest's
// rounding mode must be applied first: a64_fp_sync).
static const char *const g_pure_names[] = {
    "memcpy", "memmove", "memset", "memcmp", "bcmp", "bzero", "bcopy", "memchr", "memrchr", "memmem", "memccpy",
    "memset_pattern4", "memset_pattern8", "memset_pattern16",
    "strlen", "strnlen", "strcmp", "strncmp", "strcasecmp", "strncasecmp", "strchr", "strrchr", "strstr",
    "strcasestr", "strnstr", "strcpy", "strncpy", "strlcpy", "strlcat", "strcat", "strncat", "stpcpy", "stpncpy",
    "strspn", "strcspn", "strpbrk", "strdup", "strndup", "strsep", "strtok_r", "index", "rindex",
    "wcslen", "wcscmp", "wcsncmp", "wcschr", "wcsrchr", "wcscpy", "wcsncpy", "wmemcpy", "wmemmove", "wmemset", "wmemcmp", "wmemchr",
    "__memcpy_chk", "__memmove_chk", "__memset_chk", "__strcpy_chk", "__strncpy_chk", "__strcat_chk",
    "__strncat_chk", "__stpcpy_chk", "__stpncpy_chk", "__strlcpy_chk", "__strlcat_chk", "__memccpy_chk",
    "malloc", "calloc", "realloc", "reallocf", "free", "valloc", "aligned_alloc", "posix_memalign", "malloc_size",
    "malloc_good_size", "malloc_usable_size",
    "abs", "labs", "llabs", "imaxabs", "rand", "random", "srand", "srandom", "rand_r", "arc4random", "arc4random_uniform",
    "atoi", "atol", "atoll", "strtol", "strtoul", "strtoll", "strtoull", "strtoimax", "strtoumax",
    "toupper", "tolower", "__toupper", "__tolower", "__tolower_l", "__toupper_l", "toupper_l", "tolower_l",
    "isalnum", "isalpha", "isdigit", "isspace", "isupper", "islower", "isxdigit", "ispunct", "isprint", "isgraph",
    "iscntrl", "isblank", "isascii", "digittoint", "__maskrune", "__maskrune_l", "___tolower", "___toupper",
    "towlower", "towupper", "iswalpha", "iswspace", "iswdigit", "iswalnum", "iswupper", "iswlower",
    "__error", "pthread_self", "pthread_getspecific", "pthread_setspecific", "pthread_mutex_lock",
    "pthread_mutex_unlock", "pthread_mutex_trylock", "os_unfair_lock_lock", "os_unfair_lock_unlock",
    "os_unfair_lock_trylock", "mach_absolute_time", "clock_gettime", "clock_gettime_nsec_np", "gettimeofday",
    "f:strtod", "f:strtof", "f:atof",
    "f:sqrt", "f:sqrtf", "f:sin", "f:sinf", "f:cos", "f:cosf", "f:tan", "f:tanf", "f:asin", "f:asinf",
    "f:acos", "f:acosf", "f:atan", "f:atanf", "f:atan2", "f:atan2f", "f:sinh", "f:cosh", "f:tanh",
    "f:sinhf", "f:coshf", "f:tanhf", "f:exp", "f:expf", "f:exp2", "f:exp2f", "f:expm1", "f:expm1f",
    "f:log", "f:logf", "f:log2", "f:log2f", "f:log10", "f:log10f", "f:log1p", "f:log1pf", "f:pow", "f:powf",
    "f:cbrt", "f:cbrtf", "f:hypot", "f:hypotf", "f:fmod", "f:fmodf", "f:floor", "f:floorf", "f:ceil", "f:ceilf",
    "f:round", "f:roundf", "f:trunc", "f:truncf", "f:rint", "f:rintf", "f:nearbyint", "f:nearbyintf",
    "f:lround", "f:lroundf", "f:llround", "f:lrint", "f:lrintf", "f:fabs", "f:fabsf", "f:fmin", "f:fmax",
    "f:fminf", "f:fmaxf", "f:fma", "f:fmaf", "f:copysign", "f:copysignf", "f:ldexp", "f:ldexpf", "f:scalbn",
    "f:remainder", "f:erf", "f:erfc", "f:tgamma", "f:lgamma", "f:__sincos_stret", "f:__exp10", "f:__exp10f",
    NULL };
static int pure_kind(const char *name) {   // 0 not pure, 1 pure, 2 pure and uses the FP environment
    if (!name) return 0;
    for (int i = 0; g_pure_names[i]; i++) {
        const char *p = g_pure_names[i]; int f = !strncmp(p, "f:", 2);
        if (!strcmp(f ? p + 2 : p, name)) return f ? 2 : 1;
    }
    return 0;
}

// A function whose parameters and result are all scalars gets a call plan (HostPlan): calls to it
// skip the generic path's argument scan and guest stack copy (see plan_call). Not for anything
// Swift (except the C-convention runtime entry points, swift_*), C++ or special.
static int set_plan(uint64_t a, Sig *sg, const char *name) {
    HostPlan hp;
    if (!abi_host_plan(sg, &hp) || image_for_addr(a)) return 0;
    if (host_fn_is_swift(a) && strncmp(name, "swift_", 6)) return 0;
    Special *s = special_slot(a, 1);
    if (s->fn || s->sig || s->cxx || s->ret_this || s->swift) return 0;
    if (s->plan) return 1;
    int pk = pure_kind(name);
    if (pk && !hp.nstk && hp.nflt <= 8 && hp.nint <= 6) { hp.pure = 1; hp.fp = pk == 2; hp.chk = 0; }   // its pointers are data
    hp.fn = a;
    if (!hp.nstk) hp.stub = plan_stub(a, &hp);
    HostPlan *p = malloc(sizeof *p); *p = hp;
    __atomic_store_n(&s->plan, p, __ATOMIC_RELEASE);
    if (!s->name) s->name = name;
    return 1;
}
const HostPlan *bridge_host_plan(uint64_t fn) {   // the plan translated code may use for fn, or NULL
    if (g_log_calls) return NULL;
    Special *s = special_slot(fn, 0);
    if (!s || s->fn || s->sig) return NULL;
    return __atomic_load_n(&s->plan, __ATOMIC_ACQUIRE);
}

// Attach what calling the host function at `a` needs: ctor/dtor `this` return,
// C++ sret detection, or a marshalling signature from the C signature table.
static void annotate_host_fn(uint64_t a, const char *name) {
    if (!a) return;
    if (!strncmp(name, "$s", 2) && !image_for_addr(a)) { Special *s = special_slot(a, 1); s->swift = 1; if (!s->name) s->name = strdup(name); }
    if (is_ctor_dtor(name)) { Special *s = special_slot(a, 1); s->ret_this = 1; if (!s->name) s->name = strdup(name); }
    if (!strncmp(name, "_Z", 2) && !image_for_addr(a)) { Special *s = special_slot(a, 1); s->cxx = 1; if (!s->name) s->name = strdup(name); }
    for (int i = 0; procaddr_fns[i].name; i++)
        if (!strcmp(procaddr_fns[i].name, name)) {
            Special *s = special_slot(a, 1);
            if (!s->fn) { s->fn = h_procaddr; s->fmt = procaddr_fns[i].arg; if (!s->name) s->name = procaddr_fns[i].name; }
            return;
        }
    Special *s0 = special_slot(a, 0);
    if (!s0 || (!s0->fn && !s0->sig)) {
        const struct CSig *cs = csig_lookup(name);
        if (cs && cs->fmt) {   // printf/scanf-like (hostsigs.inc): formatted the arm64 way
            Special *s = special_slot(a, 1); s->sig = sig_parse(cs->types); s->nfixed = cs->nfixed; s->fmt = cs->fmt;
            s->fn = h_hostfmt; if (!s->name) s->name = cs->name;
            return;
        }
        if (cs) {
            Sig *sg = sig_parse(cs->types);
            // variadic: arm64 passes the variable part on the stack, x86_64 in registers
            // (getters with T ** parameters too: a guest function they hand back is mapped back)
            int full = cs->nfixed >= 0 || (strstr(name, "Get") && abi_has_outptr(sg));
            if (!full && set_plan(a, sg, cs->name)) { }
            else if (full || abi_needs_marshal(sg)) { Special *s = special_slot(a, 1); s->sig = sg; s->nfixed = cs->nfixed; if (!s->name) s->name = cs->name; }
        } else {
            const char *ty = csimple_find(name);
            if (ty) set_plan(a, sig_parse(ty), name);
        }
    }
}

// Host address for `name` (no leading underscore). h: library to search first
// (NULL: none); search_all: also search every loaded image.
static uint64_t resolve_host(const char *name, void *h, int search_all) {
    char buf[1024];
    uint64_t a = special_by_name(name);
    if (a) return a;
    for (int i = 0; long_double_fns[i]; i++)
        if (!strcmp(long_double_fns[i], name)) { snprintf(buf, sizeof buf, "%.*s", (int)strlen(name) - 1, name); return (uint64_t)dlsym(RTLD_DEFAULT, buf); }
    for (int i = 0; long_double_alias[i][0]; i++)
        if (!strcmp(long_double_alias[i][0], name)) return (uint64_t)dlsym(RTLD_DEFAULT, long_double_alias[i][1]);
    // arm64 fenv_t objects (the host's _FE_DFL_ENV has the x86 layout)
    if (!strcmp(name, "_FE_DFL_ENV")) return (uint64_t)&g_dfl_env;
    if (!strcmp(name, "_FE_DFL_DISABLE_DENORMS_ENV")) return (uint64_t)&g_dfl_nodenorm_env;
    // the guest's page size (see h_getpagesize)
    if (!strcmp(name, "vm_page_size") || !strcmp(name, "vm_kernel_page_size")) return (uint64_t)&g_vm_page_size;
    if (!strcmp(name, "vm_page_mask") || !strcmp(name, "vm_kernel_page_mask")) return (uint64_t)&g_vm_page_mask;
    if (!strcmp(name, "vm_page_shift") || !strcmp(name, "vm_kernel_page_shift")) return (uint64_t)&g_vm_page_shift;
    // x86_64 keeps the 32-bit-inode stat/dirent ABI under the plain name
    if (!strchr(name, '$')) {
        snprintf(buf, sizeof buf, "%s$INODE64", name);
        if (h && (a = (uint64_t)dlsym(h, buf))) return a;
        if (search_all && (a = (uint64_t)dlsym(RTLD_DEFAULT, buf))) return a;
    }
    if (h && (a = (uint64_t)dlsym(h, name))) return a;
    if (search_all && (a = (uint64_t)dlsym(RTLD_DEFAULT, name))) return a;
    // strip a $VARIANT suffix the host may not have
    const char *dollar = strchr(name, '$');
    if (dollar && search_all) {
        snprintf(buf, sizeof buf, "%.*s", (int)(dollar - name), name);
        if ((a = (uint64_t)dlsym(RTLD_DEFAULT, buf))) return a;
    }
    // a native library used in place of a guest one may have the function under another name
    const char *to = hostlib_alias(name);
    if (to && (a = (h ? (uint64_t)dlsym(h, to) : 0) | (!h && search_all ? (uint64_t)dlsym(RTLD_DEFAULT, to) : 0))) {
        static pthread_mutex_t alias_lock = PTHREAD_MUTEX_INITIALIZER;
        static struct { const char *name; uint64_t target, fake; } made[64]; static int nmade;
        pthread_mutex_lock(&alias_lock);
        uint64_t f = 0;
        for (int i = 0; i < nmade; i++) if (made[i].target == a && !strcmp(made[i].name, name)) f = made[i].fake;
        if (!f) {
            f = fake_addr();
            Special *s = special_slot(f, 1); s->fn = h_alias; s->target = a; s->name = strdup(name);
            if (nmade < 64) { made[nmade].name = s->name; made[nmade].target = a; made[nmade].fake = f; nmade++; }
        }
        pthread_mutex_unlock(&alias_lock);
        return f;
    }
    return 0;
}

uint64_t bridge_resolve(const char *mangled, const char *libpath, int weak) {
    const char *name = mangled[0] == '_' ? mangled + 1 : mangled;
    uint64_t a = resolve_host(name, lib_handle(libpath), 1);
    if (a) { annotate_host_fn(a, name); return a; }
    if (weak) return 0;
    a = fake_addr();
    Special *s = special_slot(a, 1); s->fn = missing_symbol; s->name = strdup(mangled);
    if (g_log_calls) fprintf(stderr, "a64run: unresolved symbol %s (%s)\n", mangled, libpath ? libpath : "?");
    return a;
}

// dlsym from the guest: exported guest symbols first (for the global handles),
// then the host lookup with the same treatment as an import, so variadic and
// specially handled functions called through the returned pointer still work.
// a64run's own exported symbols are not visible to the guest.
static uint64_t guest_handle_sym(Image *im, const char *m, int depth) {
    uint64_t a = macho_image_symbol(im, m);
    if (a || depth > 4) return a;
    for (int d = 0; d < im->ndylibs && !a; d++) {   // dependencies, in load order
        if (im->dylib_images[d]) a = guest_handle_sym(im->dylib_images[d], m, depth + 1);
        else if (im->dylib_handles[d]) {
            uint64_t r = (uint64_t)dlsym(im->dylib_handles[d], m + 1);
            if (r) { a = resolve_host(m + 1, im->dylib_handles[d], 0); if (!a) a = r; annotate_host_fn(a, m + 1); }
        }
    }
    return a;
}
static void h_dlsym(CPU *c) {
    void *h = (void *)c->x[0]; const char *name = (const char *)c->x[1];
    if (!name) { c->x[0] = (uint64_t)dlsym(h, ""); return; }
    Image *gim = macho_image_for_handle(h);
    if (gim) {   // a guest library the guest dlopened
        char m[1024]; snprintf(m, sizeof m, "_%s", name);
        c->x[0] = guest_handle_sym(gim, m, 0);
        return;
    }
    static void *self_handle;
    if (!self_handle) self_handle = dlopen(NULL, RTLD_NOW | RTLD_NOLOAD);
    // RTLD_NEXT skips the calling image, so it never finds the guest's own exports
    // (an interposer looking up the function it wraps must get the host one).
    int global = h == RTLD_DEFAULT || h == RTLD_SELF || h == RTLD_MAIN_ONLY || h == RTLD_NEXT || (self_handle && h == self_handle);
    char m[1024]; snprintf(m, sizeof m, "_%s", name);
    if (global && h != RTLD_NEXT) { uint64_t g = guest_symbol_global(m); if (g) { c->x[0] = g; return; } }
    uint64_t raw = (uint64_t)dlsym(h, name);
    if (raw && is_own_code(raw)) raw = 0;
    uint64_t a = 0;
    if (global) a = resolve_host(name, NULL, 1);
    else if (raw || special_by_name(name) || (hostlib_is_handle(h) && hostlib_alias(name))) a = resolve_host(name, h, 0);
    if (a && is_own_code(a) && special_slot(a, 0) == NULL) a = 0;
    if (!a) a = raw;
    if (a) annotate_host_fn(a, name);
    c->x[0] = a;
}

// SecureTransport: SSLCipherSuite is 16 bits on arm64 macOS but 32 bits on x86_64, so the
// functions that store or read cipher suites through a pointer need converting (a native
// SSLGetNegotiatedCipher would write 4 bytes into the guest's 2-byte variable).
typedef int32_t (*ssl_get1_fn)(void *, uint32_t *);
typedef int32_t (*ssl_getn_fn)(void *, uint32_t *, size_t *);
typedef int32_t (*ssl_setn_fn)(void *, const uint32_t *, size_t);
static void *ssl_fn(const char *n) { void *f = dlsym(RTLD_DEFAULT, n); if (!f) { void *h = dlopen("/System/Library/Frameworks/Security.framework/Security", RTLD_LAZY); f = h ? dlsym(h, n) : NULL; } return f; }
static void h_SSLGetNegotiatedCipher(CPU *c) {
    static ssl_get1_fn f; if (!f) f = (ssl_get1_fn)ssl_fn("SSLGetNegotiatedCipher");
    uint32_t v = 0; int32_t r = f((void *)c->x[0], &v);
    if (c->x[1]) *(uint16_t *)c->x[1] = (uint16_t)v;
    c->x[0] = (uint64_t)(int64_t)r;
}
static void ssl_get_list(CPU *c, const char *name) {
    ssl_getn_fn f = (ssl_getn_fn)ssl_fn(name);
    size_t *np = (size_t *)c->x[2]; uint16_t *out = (uint16_t *)c->x[1];
    size_t n = np ? *np : 0;
    uint32_t *tmp = calloc(n ? n : 1, 4);
    int32_t r = f((void *)c->x[0], out ? tmp : NULL, np);
    if (out && np) for (size_t i = 0; i < *np && i < n; i++) out[i] = (uint16_t)tmp[i];
    free(tmp);
    c->x[0] = (uint64_t)(int64_t)r;
}
static void h_SSLGetSupportedCiphers(CPU *c) { ssl_get_list(c, "SSLGetSupportedCiphers"); }
static void h_SSLGetEnabledCiphers(CPU *c) { ssl_get_list(c, "SSLGetEnabledCiphers"); }
static void h_SSLSetEnabledCiphers(CPU *c) {
    static ssl_setn_fn f; if (!f) f = (ssl_setn_fn)ssl_fn("SSLSetEnabledCiphers");
    const uint16_t *in = (const uint16_t *)c->x[1]; size_t n = (size_t)c->x[2];
    uint32_t *tmp = calloc(n ? n : 1, 4);
    for (size_t i = 0; in && i < n; i++) tmp[i] = in[i];
    int32_t r = f((void *)c->x[0], in ? tmp : NULL, n);
    free(tmp);
    c->x[0] = (uint64_t)(int64_t)r;
}

// CFString getters handed an object that is not a string. The IORegistry describes the same
// device differently on Intel Macs, where a64run's guest sees the real hardware: an IOPCIDevice's
// "model" is CFData there, a property arm64 code (written for Apple silicon, where no such
// device exists) may read with CFStringGetCStringPtr. CF would read the CFData's fields as a
// string and return a wild pointer (PassMark PerformanceTest's GPU detection crashed in strlen of
// one). Here a non-string gives what an empty or unavailable string gives: NULL, false, 0.
#include <CoreFoundation/CoreFoundation.h>
static int cf_not_string(uint64_t v) { return v && CFGetTypeID((CFTypeRef)v) != CFStringGetTypeID(); }
static void cf_log_not_string(const char *fn, uint64_t v) {
    if (!g_log_calls) return;
    CFStringRef d = CFCopyTypeIDDescription(CFGetTypeID((CFTypeRef)v)); char b[64] = "?";
    if (d) { CFStringGetCString(d, b, sizeof b, kCFStringEncodingUTF8); CFRelease(d); }
    fprintf(stderr, "a64run: %s called with a %s, not a CFString\n", fn, b);
}
static void h_CFStringGetCStringPtr(CPU *c) {
    if (cf_not_string(c->x[0])) { cf_log_not_string("CFStringGetCStringPtr", c->x[0]); c->x[0] = 0; return; }
    c->x[0] = (uint64_t)CFStringGetCStringPtr((CFStringRef)c->x[0], (CFStringEncoding)c->x[1]);
}
static void h_CFStringGetCString(CPU *c) {
    if (cf_not_string(c->x[0])) {
        cf_log_not_string("CFStringGetCString", c->x[0]);
        if (c->x[1] && (CFIndex)c->x[2] > 0) *(char *)c->x[1] = 0;
        c->x[0] = 0; return;
    }
    c->x[0] = (uint64_t)(uint8_t)CFStringGetCString((CFStringRef)c->x[0], (char *)c->x[1], (CFIndex)c->x[2], (CFStringEncoding)c->x[3]);
}
static void h_CFStringGetCharactersPtr(CPU *c) {
    if (cf_not_string(c->x[0])) { cf_log_not_string("CFStringGetCharactersPtr", c->x[0]); c->x[0] = 0; return; }
    c->x[0] = (uint64_t)CFStringGetCharactersPtr((CFStringRef)c->x[0]);
}
static void h_CFStringGetLength(CPU *c) {
    if (cf_not_string(c->x[0])) { cf_log_not_string("CFStringGetLength", c->x[0]); c->x[0] = 0; return; }
    c->x[0] = (uint64_t)CFStringGetLength((CFStringRef)c->x[0]);
}

// Guest page size. Apple's arm64 pages are 16 KB and arm64 code relies on it: allocators find a
// chunk's header by masking an address with ~(page size - 1), thunk pools put their data one
// page after their code. The host has 4 KB pages, so the guest is told 16 KB, and anonymous
// memory it maps comes 16 KB-aligned and in whole 16 KB pages.
static uint64_t gpage_round(uint64_t n) { return (n + GPAGE - 1) & ~(GPAGE - 1); }
// Map `len` bytes 16 KB-aligned (anywhere): over-allocate, then give the slack back.
static void *map_aligned(void *hint, size_t len, int prot, int flags, int fd, off_t off) {
    size_t big = len + GPAGE;
    uint8_t *p, *a;
    if (fd >= 0 && !(flags & MAP_ANON)) {
        // A file or shared memory object is mapped at exactly its length (a POSIX shared memory
        // object cannot be mapped past its size: EINVAL), into a reserved, aligned range.
        p = mmap(hint, big, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (p == MAP_FAILED) return p;
        a = (uint8_t *)(((uint64_t)p + GPAGE - 1) & ~(GPAGE - 1));
        void *r = mmap(a, len, prot, flags | MAP_FIXED, fd, off);
        if (r == MAP_FAILED) { int e = errno; munmap(p, big); errno = e; return r; }
    } else {
        p = mmap(hint, big, prot, flags, fd, off);
        if (p == MAP_FAILED) return p;
        a = (uint8_t *)(((uint64_t)p + GPAGE - 1) & ~(GPAGE - 1));
    }
    if (a > p) munmap(p, a - p);
    uint8_t *e = a + gpage_round(len), *pe = p + big;
    if (pe > e) munmap(e, pe - e);
    return a;
}
static void h_mmap(CPU *c) {
    void *addr = (void *)c->x[0]; size_t len = c->x[1]; int prot = (int)c->x[2], flags = (int)c->x[3], fd = (int)c->x[4];
    off_t off = (off_t)c->x[5];
    if (flags & MAP_FIXED) { c->x[0] = (uint64_t)mmap(addr, len, prot, flags, fd, off); return; }
    if (flags & MAP_ANON) len = gpage_round(len);
    c->x[0] = (uint64_t)map_aligned(addr, len, prot, flags, fd, off);
}
static void h_getpagesize(CPU *c) { c->x[0] = GPAGE; }
static void h_sysconf(CPU *c) {
    int name = (int)c->x[0];
    if (name == _SC_PAGESIZE) { c->x[0] = GPAGE; return; }   // _SC_PAGE_SIZE is the same constant
    c->x[0] = (uint64_t)sysconf(name);
}
// vm_allocate / mach_vm_allocate anywhere: 16 KB-aligned, whole 16 KB pages
static void h_vm_allocate(CPU *c) {
    vm_map_t task = (vm_map_t)c->x[0]; mach_vm_address_t *ap = (mach_vm_address_t *)c->x[1];
    mach_vm_size_t size = gpage_round(c->x[2]); int flags = (int)c->x[3];
    if (!(flags & VM_FLAGS_ANYWHERE) || task != mach_task_self()) {
        c->x[0] = (uint64_t)(int64_t)mach_vm_allocate(task, ap, c->x[2], flags); return;
    }
    // mach_vm_map takes an alignment mask
    kern_return_t r = mach_vm_map(task, ap, size, GPAGE - 1, flags, MEMORY_OBJECT_NULL, 0, FALSE,
                                  VM_PROT_DEFAULT, VM_PROT_ALL, VM_INHERIT_DEFAULT);
    c->x[0] = (uint64_t)(int64_t)r;
}

// vm_remap: a remapped copy of guest code is guest code (see macho_add_code_alias). The
// arguments past the eighth are on the guest stack, packed by size as Apple's arm64 ABI has it.
static void h_vm_remap(CPU *c) {
    typedef kern_return_t (*fn_t)(vm_map_t, mach_vm_address_t *, mach_vm_size_t, mach_vm_offset_t, int, vm_map_t,
                                  mach_vm_address_t, boolean_t, vm_prot_t *, vm_prot_t *, vm_inherit_t);
    static fn_t f; if (!f) f = (fn_t)dlsym(RTLD_DEFAULT, "vm_remap");
    const uint8_t *st = (const uint8_t *)c->sp;
    vm_prot_t *cur = *(vm_prot_t **)st, *max = *(vm_prot_t **)(st + 8);
    vm_inherit_t inh = *(const uint32_t *)(st + 16);
    mach_vm_address_t *addr = (mach_vm_address_t *)c->x[1];
    mach_vm_address_t src = c->x[6]; mach_vm_size_t size = c->x[2];
    kern_return_t r = f((vm_map_t)c->x[0], addr, size, c->x[3], (int)c->x[4], (vm_map_t)c->x[5], src,
                        (boolean_t)c->x[7], cur, max, inh);
    if (g_log_calls) { Image *si = image_for_addr(src); fprintf(stderr, "a64run: vm_remap(size 0x%llx, flags 0x%x, from 0x%llx = %s+0x%llx) = %d at 0x%llx\n", (unsigned long long)size, (int)c->x[4], (unsigned long long)src, si ? si->path : "?", (unsigned long long)(si ? src - si->header : 0), r, (unsigned long long)(addr ? *addr : 0)); }
    if (r == KERN_SUCCESS && addr && (vm_map_t)c->x[5] == mach_task_self() && image_for_code(src) && !image_for_code(*addr))
        macho_add_code_alias(*addr, src, size);
    c->x[0] = (uint64_t)(int64_t)r;
}

// sysctlbyname: the CPU the guest asks about is the arm64 one a64run emulates. Feature keys
// (hw.optional.*) report 1 for what the interpreter and JIT implement (LSE atomics, CRC32, AES,
// PMULL, SHA1/SHA256/SHA512/SHA3, SM3/SM4, RDM, dot product, FP16, FHM, FCMA, JSCVT, RCpc 1 and 2,
// FRINTTS, I8MM, FlagM 1 and 2) and 0 for other arm64 features; the CPU type is arm64. Everything else is the
// host's answer.
static const struct { const char *name; int64_t v; } arm_sysctl[] = {
    {"hw.optional.arm64", 1}, {"hw.optional.floatingpoint", 1}, {"hw.optional.neon", 1}, {"hw.optional.neon_hpfp", 1},
    {"hw.optional.neon_fp16", 1}, {"hw.optional.AdvSIMD", 1}, {"hw.optional.AdvSIMD_HPFPCvt", 1},
    {"hw.optional.armv8_crc32", 1}, {"hw.optional.armv8_1_atomics", 1}, {"hw.optional.armv8_2_fhm", 1},
    {"hw.optional.armv8_2_sha512", 1}, {"hw.optional.armv8_2_sha3", 1}, {"hw.optional.armv8_3_compnum", 1},
    {"hw.optional.armv8_gpi", 0}, {"hw.optional.ucnormal_mem", 1},
    {"hw.optional.arm.FEAT_AES", 1}, {"hw.optional.arm.FEAT_PMULL", 1}, {"hw.optional.arm.FEAT_SHA1", 1},
    {"hw.optional.arm.FEAT_SHA256", 1}, {"hw.optional.arm.FEAT_SHA3", 1}, {"hw.optional.arm.FEAT_SHA512", 1},
    {"hw.optional.arm.FEAT_SM3", 1}, {"hw.optional.arm.FEAT_SM4", 1},
    {"hw.optional.arm.FEAT_CRC32", 1}, {"hw.optional.arm.FEAT_LSE", 1}, {"hw.optional.arm.FEAT_LSE2", 0},
    {"hw.optional.arm.FEAT_RDM", 1}, {"hw.optional.arm.FEAT_DotProd", 1}, {"hw.optional.arm.FEAT_FP16", 1},
    {"hw.optional.arm.FEAT_FHM", 1}, {"hw.optional.arm.FEAT_FCMA", 1}, {"hw.optional.arm.FEAT_JSCVT", 1},
    {"hw.optional.arm.FEAT_LRCPC", 1}, {"hw.optional.arm.FEAT_LRCPC2", 1}, {"hw.optional.arm.FEAT_FRINTTS", 1},
    {"hw.optional.arm.FEAT_I8MM", 1}, {"hw.optional.arm.FEAT_FlagM", 1}, {"hw.optional.arm.FEAT_FlagM2", 1},
    {"hw.optional.arm.FEAT_BF16", 0}, {"hw.optional.arm.FEAT_DPB", 0}, {"hw.optional.arm.FEAT_DPB2", 0},
    {"hw.optional.arm.FEAT_PAuth", 0}, {"hw.optional.arm.FEAT_PAuth2", 0}, {"hw.optional.arm.FEAT_FPAC", 0},
    {"hw.optional.arm.FEAT_BTI", 0}, {"hw.optional.arm.FEAT_SB", 0}, {"hw.optional.arm.FEAT_SSBS", 0},
    {"hw.optional.arm.FEAT_SPECRES", 0}, {"hw.optional.arm.FEAT_DIT", 0}, {"hw.optional.arm.FEAT_CSV2", 0},
    {"hw.optional.arm.FEAT_CSV3", 0}, {"hw.optional.arm.FEAT_ECV", 0}, {"hw.optional.arm.FEAT_AFP", 0},
    {"hw.optional.arm.FEAT_RPRES", 0}, {"hw.optional.arm.FEAT_WFxT", 0}, {"hw.optional.arm.FEAT_SME", 0},
    {"hw.optional.arm.FEAT_SME2", 0}, {"hw.optional.arm.FEAT_SVE", 0}, {"hw.optional.arm.FEAT_SVE2", 0},
    {"hw.optional.arm.FEAT_EBF16", 0}, {"hw.optional.arm.FEAT_CSSC", 0}, {"hw.optional.arm.FEAT_HBC", 0},
    {"hw.optional.arm.FEAT_LSE128", 0}, {"hw.optional.arm.FEAT_FPACCOMBINE", 0}, {"hw.optional.arm.FEAT_MTE", 0},
    {"hw.cputype", 0x0100000c}, {"hw.cpusubtype", 0}, {"hw.cpufamily", 0x1b588bb3}, {"hw.cpu64bit_capable", 1},
    {"sysctl.proc_translated", 0}, {"sysctl.proc_native", 1},
    {NULL, 0} };
// Condition variables. A wakeup that lands while a thread is between publishing "I am about to
// wait" and actually waiting is lost, and a program that waits only once, with no predicate
// loop (PassMark's CPU tests wait for "start" this way, then give up after 30 s), relies on that
// window being a few native instructions. Under emulation it is the mutex handoff plus a few
// bridged calls per thread, long enough for the race to be lost every other run with a dozen
// threads. POSIX allows a wait to return spuriously at any time, so a wait that begins shortly
// (COND_RECENT_NS) after a wakeup on the same condition variable, one this thread has not
// already returned for, returns at once, still holding its mutex. A correct program rechecks
// its predicate and waits again (once; the next wait is a real one).
#define COND_SLOTS 1024
#define COND_RECENT_NS 50000000ull
static struct { _Atomic uint64_t cond, gen, ns; } g_cond_wakes[COND_SLOTS];
static __thread uint64_t t_cond_seen, t_cond_seen_gen;
static unsigned cond_slot(uint64_t cv) { return (unsigned)((cv >> 3) * 0x9E3779B97F4A7C15ull >> 54) & (COND_SLOTS - 1); }
static void cond_note_wake(uint64_t cv) {
    if (!cv) return;
    unsigned k = cond_slot(cv);
    g_cond_wakes[k].ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    g_cond_wakes[k].cond = cv;
    g_cond_wakes[k].gen++;
}
static void h_cond_wake(CPU *c) {      // pthread_cond_broadcast
    cond_note_wake(c->x[0]);
    c->x[0] = (uint64_t)(int64_t)pthread_cond_broadcast((pthread_cond_t *)c->x[0]);
}
static void h_cond_signal(CPU *c) {
    cond_note_wake(c->x[0]);
    c->x[0] = (uint64_t)(int64_t)pthread_cond_signal((pthread_cond_t *)c->x[0]);
}
// whether a wait on cv should return at once (and note the wakeup as seen); after a real wait
// returns, cond_seen() marks every wakeup up to now as seen by this thread
static int cond_recent_wake(uint64_t cv) {
    unsigned k = cond_slot(cv);
    uint64_t g = g_cond_wakes[k].gen;
    if (g_cond_wakes[k].cond != cv || (t_cond_seen == cv && t_cond_seen_gen == g)) return 0;
    if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - g_cond_wakes[k].ns > COND_RECENT_NS) return 0;
    t_cond_seen = cv; t_cond_seen_gen = g;
    return 1;
}
static void cond_seen(uint64_t cv) { unsigned k = cond_slot(cv); t_cond_seen = cv; t_cond_seen_gen = g_cond_wakes[k].gen; }
static void h_cond_wait(CPU *c) {
    uint64_t cv = c->x[0];
    if (cv && cond_recent_wake(cv)) { c->x[0] = 0; return; }
    int r = pthread_cond_wait((pthread_cond_t *)cv, (pthread_mutex_t *)c->x[1]);
    if (cv) cond_seen(cv);
    c->x[0] = (uint64_t)(int64_t)r;
}
static void h_cond_timedwait(CPU *c) {
    uint64_t cv = c->x[0];
    if (cv && cond_recent_wake(cv)) { c->x[0] = 0; return; }
    int r = pthread_cond_timedwait((pthread_cond_t *)cv, (pthread_mutex_t *)c->x[1], (const struct timespec *)c->x[2]);
    if (cv) cond_seen(cv);
    c->x[0] = (uint64_t)(int64_t)r;
}
static void h_cond_destroy(CPU *c) {
    uint64_t cv = c->x[0];
    if (cv) { unsigned k = cond_slot(cv); if (g_cond_wakes[k].cond == cv) g_cond_wakes[k].cond = 0; }
    c->x[0] = (uint64_t)(int64_t)pthread_cond_destroy((pthread_cond_t *)cv);
}

// String-valued keys that name the machine's architecture, and the page size (64-bit or 32-bit
// integer, as the host has it) that the guest sees (16 KB, see h_getpagesize).
static const struct { const char *name; const char *v; } arm_sysctl_str[] = {
    {"hw.machine", "arm64"}, {NULL, NULL} };
static int sysctl_reply(void *oldp, size_t *oldlenp, const void *val, size_t n) {
    if (oldlenp) {
        if (oldp) {
            if (*oldlenp < n) { *oldlenp = n; errno = ENOMEM; return -1; }
            memcpy(oldp, val, n);
        }
        *oldlenp = n;
    }
    return 0;
}
static int sysctl_guest_view(const char *name, void *oldp, size_t *oldlenp, int *handled) {
    *handled = 1;
    for (int i = 0; arm_sysctl_str[i].name; i++)
        if (!strcmp(name, arm_sysctl_str[i].name)) return sysctl_reply(oldp, oldlenp, arm_sysctl_str[i].v, strlen(arm_sysctl_str[i].v) + 1);
    if (!strcmp(name, "hw.pagesize") || !strcmp(name, "hw.pagesize32") || !strcmp(name, "vm.pagesize")) {
        // hw.pagesize is a 64-bit quad on macOS; hw.pagesize32 and vm.pagesize are ints. A caller
        // with a 4-byte buffer gets the int, as the kernel's sysctl does for quads.
        int64_t q = GPAGE; int32_t w = GPAGE;
        if (!strcmp(name, "hw.pagesize") && !(oldlenp && oldp && *oldlenp == 4)) return sysctl_reply(oldp, oldlenp, &q, 8);
        return sysctl_reply(oldp, oldlenp, &w, 4);
    }
    *handled = 0;
    return 0;
}
// sysctl(): the CTL_HW names of the keys above
static void h_sysctl(CPU *c) {
    int *mib = (int *)c->x[0]; unsigned n = (unsigned)c->x[1];
    void *oldp = (void *)c->x[2]; size_t *oldlenp = (size_t *)c->x[3];
    if (mib && n == 2 && mib[0] == CTL_HW && !c->x[4]) {
        const char *name = mib[1] == HW_MACHINE ? "hw.machine" : mib[1] == HW_PAGESIZE ? "hw.pagesize32" : NULL;
        if (name) { int handled; c->x[0] = (uint64_t)(int64_t)sysctl_guest_view(name, oldp, oldlenp, &handled); return; }
    }
    c->x[0] = (uint64_t)(int64_t)sysctl(mib, n, oldp, oldlenp, (void *)c->x[4], (size_t)c->x[5]);
}
// uname(): the machine is arm64 (the release and version strings stay the host's)
#include <sys/utsname.h>
static void h_uname(CPU *c) {
    struct utsname *u = (struct utsname *)c->x[0];
    int r = uname(u);
    if (!r && u) snprintf(u->machine, sizeof u->machine, "arm64");
    c->x[0] = (uint64_t)(int64_t)r;
}
static void h_sysctlbyname(CPU *c) {
    const char *name = (const char *)c->x[0];
    void *oldp = (void *)c->x[1]; size_t *oldlenp = (size_t *)c->x[2];
    if (name && !c->x[3]) {
        int handled; int r = sysctl_guest_view(name, oldp, oldlenp, &handled);
        if (handled) { c->x[0] = (uint64_t)(int64_t)r; return; }
    }
    for (int i = 0; name && arm_sysctl[i].name; i++) {
        if (strcmp(name, arm_sysctl[i].name)) continue;
        if (c->x[3]) { errno = EPERM; c->x[0] = (uint64_t)-1; return; }
        int32_t w = (int32_t)arm_sysctl[i].v;   // all of these are 32-bit integers
        if (oldlenp) {
            if (oldp) {
                if (*oldlenp < 4) { errno = ENOMEM; c->x[0] = (uint64_t)-1; return; }
                memcpy(oldp, &w, 4);
            }
            *oldlenp = 4;
        }
        c->x[0] = 0;
        return;
    }
    c->x[0] = (uint64_t)(int64_t)sysctlbyname(name, oldp, oldlenp, (void *)c->x[3], (size_t)c->x[4]);
}

// dlopen from the guest. An arm64 library becomes a guest image (its handle is the Image), unless
// hostlibs.c has a native build for it; anything else is the native dlopen. Leaf names are looked
// up as dyld does: $DYLD_LIBRARY_PATH, the current directory, $DYLD_FALLBACK_LIBRARY_PATH (default
// ~/lib:/usr/local/lib:/usr/lib); a native library of that name may still be found by dlopen.
static pthread_mutex_t dlopen_lock = PTHREAD_RECURSIVE_MUTEX_INITIALIZER;
static const char *dlopen_guest_file(const char *path, Image *loader, char *out, size_t n) {
    if (path[0] == '@') return macho_find_guest_file(path, loader, out, n);
    if (strchr(path, '/')) {
        if (!strncmp(path, "/System/", 8) || !strncmp(path, "/usr/lib/", 9)) return NULL;
        if (macho_is_arm64_file(path) && realpath(path, out)) return out;
        return NULL;
    }
    char fb[PATH_MAX + 64]; const char *home = getenv("HOME");
    snprintf(fb, sizeof fb, "%s/lib:/usr/local/lib", home ? home : "");
    const char *lists[3] = { getenv("DYLD_LIBRARY_PATH"), ".", getenv("DYLD_FALLBACK_LIBRARY_PATH") ? getenv("DYLD_FALLBACK_LIBRARY_PATH") : fb };
    for (int k = 0; k < 3; k++) {
        if (!lists[k]) continue;
        char *dup = strdup(lists[k]);
        for (char *d = strtok(dup, ":"); d; d = strtok(NULL, ":")) {
            char cand[PATH_MAX * 2]; snprintf(cand, sizeof cand, "%s/%s", d, path);
            if (macho_is_arm64_file(cand) && realpath(cand, out)) { free(dup); return out; }
        }
        free(dup);
    }
    return NULL;
}
static void h_dlopen(CPU *c) {
    const char *path = (const char *)c->x[0]; int mode = (int)c->x[1];
    if (!path) { c->x[0] = (uint64_t)dlopen(NULL, mode); return; }
    Image *loader = image_for_code(c->x[30]);
    char gp[PATH_MAX];
    pthread_mutex_lock(&dlopen_lock);
    const char *g = dlopen_guest_file(path, loader, gp, sizeof gp);
    void *r = NULL;
    if (mode & RTLD_NOLOAD) {
        for (int i = 0; g && i < g_nimages && !r; i++) if (!strcmp(g_images[i]->path, g)) r = g_images[i];
        if (!r && g) r = hostlib_loaded(g, path);                   // substituted by a native build
        if (!r) r = dlopen(path, mode);
    } else if ((g || !strchr(path, '/')) &&                    // a path to nothing stays a failure
               (r = hostlib_open(g, path, (mode & (RTLD_LAZY | RTLD_NOW)) ? mode : mode | RTLD_LAZY))) {
    } else if (g) {
        if (g_log_calls) fprintf(stderr, "a64run: dlopen %s: guest image %s\n", path, g);
        int before = g_nimages;
        Image *im = macho_load(g, loader);
        if (g_nimages > before && (mode & RTLD_LOCAL) && !(mode & RTLD_GLOBAL)) im->local = 1;   // new, opened RTLD_LOCAL
        else if (mode & RTLD_GLOBAL) im->local = 0;
        macho_init_late(im, c);
        r = im;
    } else r = dlopen(path, mode);
    pthread_mutex_unlock(&dlopen_lock);
    c->x[0] = (uint64_t)r;
}
static void h_dlclose(CPU *c) {
    // Guest images stay loaded, and so do the native builds hostlibs.c substitutes: its cache
    // hands the same handle to every later dlopen, and stubs may point into the library.
    if (macho_image_for_handle((void *)c->x[0]) || hostlib_is_handle((void *)c->x[0])) { c->x[0] = 0; return; }
    c->x[0] = (uint64_t)(int64_t)dlclose((void *)c->x[0]);
}

// ---------------------------------------------------------------- Swift's __VaListBuilder
// withVaList and getVaList are inlined into optimized guest code, built against the
// arm64 stdlib's __VaListBuilder: { alignment @16, count @24, allocated @32,
// storage @40 }, 48 bytes, a plain array of 8-byte words that is the arm64
// va_list. The native class has the x86_64 layout (register save areas), so its
// methods and deinit cannot work on these objects. The guest gets a copy of the
// native class metadata whose destroy function frees the arm64 storage, and the
// two non-inlined methods are implemented here.
enum { VAB_ALIGN = 16, VAB_ALLOCATED = 32, VAB_STORAGE = 40, VAB_SIZE = 48 };
static void vab_free_storage(void *storage, uint64_t words, uint64_t align) {
    static void (*slow_dealloc)(void *, size_t, size_t);
    if (!slow_dealloc) slow_dealloc = (void (*)(void *, size_t, size_t))dlsym(RTLD_DEFAULT, "swift_slowDealloc");
    if (slow_dealloc) slow_dealloc(storage, words * 8, align ? align - 1 : 7); else free(storage);
}
// The heap object destroyer is swiftcc with the object as swiftself (r13).
void a64_vab_destroy_c(uint8_t *obj) {
    void *st = *(void **)(obj + VAB_STORAGE);
    if (st) vab_free_storage(st, *(uint64_t *)(obj + VAB_ALLOCATED), *(uint64_t *)(obj + VAB_ALIGN));
    static void (*dealloc_obj)(void *, size_t, size_t);
    if (!dealloc_obj) dealloc_obj = (void (*)(void *, size_t, size_t))dlsym(RTLD_DEFAULT, "swift_deallocObject");
    dealloc_obj(obj, VAB_SIZE, 7);
}
extern void a64_vab_destroy(void);
__asm__(".text\n.p2align 4\n_a64_vab_destroy:\n    movq %r13, %rdi\n    jmp _a64_vab_destroy_c\n");
static uint8_t *g_vab_meta;
static void vab_make_meta(void) {
    void *(*ma)(uint64_t) = (void *(*)(uint64_t))dlsym(RTLD_DEFAULT, "$ss15__VaListBuilderCMa");
    if (!ma) return;
    uint8_t *md = ma(0);                                 // request: complete metadata
    uint32_t size = *(uint32_t *)(md + 56), apt = *(uint32_t *)(md + 60);   // classSize, classAddressPoint
    if (!size || apt < 16 || apt > size) return;
    uint8_t *copy = calloc(1, size); memcpy(copy, md - apt, size);
    uint8_t *m = copy + apt;
    *(void **)(m - 16) = (void *)a64_vab_destroy;       // full metadata: destroy, value witnesses, then the class
    *(uint32_t *)(m + 48) = VAB_SIZE;                    // instance size
    *(uint16_t *)(m + 52) = 7;                           // instance align mask
    *(void **)(m + 72) = NULL;                           // ivar destroyer
    g_vab_meta = m;
}
static void h_vab_metadata(CPU *c) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, vab_make_meta);
    if (!g_vab_meta) { fprintf(stderr, "a64run: cannot set up Swift's __VaListBuilder\n"); exit(127); }
    c->x[0] = (uint64_t)g_vab_meta; c->x[1] = 0;      // metadata, state: complete
}
static void h_vab_va_list(CPU *c) {
    static uint64_t empty[2];
    uint64_t st = *(uint64_t *)(c->x[20] + VAB_STORAGE);
    c->x[0] = st ? st : (uint64_t)empty;
}
static void h_vab_dealloc_storage(CPU *c) {
    vab_free_storage((void *)c->x[1], c->x[0], *(uint64_t *)(c->x[20] + VAB_ALIGN));
}

// fork() in one thread while another holds one of these locks would leave it locked forever in
// the child (a guest that forks and then runs guest code, e.g. Go's os/exec, would hang there).
static void fork_prepare(void) { pthread_mutex_lock(&stub_lock); pthread_mutex_lock(&site_lock); pthread_mutex_lock(&tlv_lock); }
static void fork_parent(void) { pthread_mutex_unlock(&tlv_lock); pthread_mutex_unlock(&site_lock); pthread_mutex_unlock(&stub_lock); }
static void fork_child(void) { pthread_mutex_init(&stub_lock, NULL); pthread_mutex_init(&site_lock, NULL); pthread_mutex_init(&tlv_lock, NULL); }
void bridge_init(void) {
    pthread_atfork(fork_prepare, fork_parent, fork_child);
    tlv_key_init();
    hstat_init();
    fake_region = mmap(NULL, 1 << 22, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
    fake_next = 16;
    A64_MAGIC_RET = (uint64_t)fake_region;
    stub_region = mmap(NULL, STUB_REGION, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANON | MAP_PRIVATE | MAP_JIT, -1, 0);
    if (stub_region == MAP_FAILED) { perror("a64run: cannot allocate callback stubs"); exit(127); }
    xstub_region = mmap(NULL, XSTUB_REGION, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANON | MAP_PRIVATE | MAP_JIT, -1, 0);
    if (xstub_region == MAP_FAILED) { perror("a64run: cannot allocate callback stubs"); exit(127); }
    reg_special("$ss15__VaListBuilderCMa", h_vab_metadata);
    reg_special("$ss15__VaListBuilderC7va_lists03CVaB7PointerVyF", h_vab_va_list);
    reg_special("$ss15__VaListBuilderC14deallocStorage9wordCount7storageySi_SpySiGtF", h_vab_dealloc_storage);
    objc_bridge_register(reg_special);
    exec_register(reg_special);
    signals_init();
    if (g_log_calls) atexit(report_faults);
}
