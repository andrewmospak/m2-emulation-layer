// a64run - user-mode arm64 macOS app translation layer for Intel Macs.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

typedef union {
    uint8_t b[16]; uint16_t h[8]; uint32_t s[4]; uint64_t d[2];
    int8_t sb[16]; int16_t sh[8]; int32_t ss[4]; int64_t sd[2];
    float f[4]; double df[2];
} vreg_t;

typedef struct CPU {
    uint64_t x[32];          // x[31] is never read (XZR) - SP is separate
    uint64_t sp, pc;
    uint32_t n, z, c, v;     // NZCV flags, each 0 or 1
    vreg_t vr[32];
    uint32_t fpcr, fpsr;
    uint64_t tpidr;
    uint64_t excl_addr, excl_val, excl_val2;
    int excl_size;
    uint64_t stack_lo, stack_hi;
    uint64_t tsd[16];        // fake TPIDRRO_EL0 area
    uint64_t code_lo, code_hi; // __TEXT range of the image currently executing
    // SVE and SME state (simd.c; vector length 128 bits, so Zn is vr[n]): P0-P15 (one bit per
    // vector byte), SVCR (bit 0 PSTATE.SM, bit 1 PSTATE.ZA), TPIDR2_EL0 and the ZA array
    uint16_t p[16];
    uint32_t svcr;
    uint64_t tpidr2;
    vreg_t za[16];
    // Nonzero while an asynchronous signal waits for this thread to reach an instruction boundary
    // (bridge.c, "Asynchronous signals"): the interpreter loops, the JIT dispatcher, block entry
    // and the JIT's helper calls test it.
    volatile uint32_t pend;
} CPU;

// Address the guest "returns" to when a host->guest call finishes.
extern uint64_t A64_MAGIC_RET;

// ---- cpu.c
void cpu_run(CPU *c);
// Engine select: 1 forces the plain interpreter (A64RUN_NOJIT=1, read once in main); 0 lets
// cpu_run use its fast engine (a JIT, when there is one). tests/jitfuzz flips it per run.
extern int g_nojit;
// Guest code bytes in [lo, hi) changed (tests/jitfuzz rewrites its code region): drop anything
// derived from them. A no-op while there is no translation cache.
void cpu_code_changed(uint64_t lo, uint64_t hi);
CPU *cpu_new(size_t stack_size);
void cpu_free(CPU *c);                 // its stack too
CPU *a64_thread_cpu(void);             // this thread's CPU, made (and freed at thread exit) on first use
void a64_exec_one(CPU *c, uint32_t in, uint64_t pc);   // one instruction as the interpreter runs it
void a64_exec_fp(CPU *c, uint32_t in, uint64_t pc);    // same, FP/SIMD classes only
void a64_interp_block(CPU *c);                         // interpret up to the next branch
int a64_decode_bitmasks(int N, int imms, int immr, int immediate, int M, uint64_t *wm, uint64_t *tm);

// ---- jit.c: translates guest basic blocks to x86-64 (see the comment at the top of jit.c)
int jit_run(CPU *c);                          // 0 if the JIT cannot run here (the caller interprets)
extern int g_jit_hot;                         // times a block start is interpreted before it is translated (A64RUN_JIT_HOT)
void jit_invalidate(uint64_t lo, uint64_t hi);// drop translations of guest code in [lo, hi)
// A host signal (uc: its ucontext_t) interrupted translated code (CPU* in the context's rbx): set
// that CPU's pc to the guest pc the interpreter would show, and store the guest registers the
// block keeps in host registers. fault: the signal is a fault of the instruction itself. Returns
// the CPU it fixed, or NULL if the context's rip is not in a translated block.
CPU *jit_fix_pc(void *uc, int fault);
// The same for an asynchronous signal, without changing anything unless the interruption point is
// exact. Returns -1 if the context's rip is not in the code cache; 0 if it is but not at an
// instruction boundary where the guest state can be recovered exactly (inside an instruction's
// code, a helper call, a slow path, an exit stub, or where NZCV is not known); 1 at such a
// boundary: *cp is the CPU, whose struct now holds every guest register (the cached ones copied
// from the context, NZCV too), and *pc the guest pc of the next instruction.
int jit_precise(void *uc, CPU **cp, uint64_t *pc);
int jit_in_cache(uint64_t rip);               // rip lies in the JIT's code cache
int jit_flags_dead(uint64_t pc);              // NZCV is provably overwritten before it is read from pc on
int jit_sets_flags(uint64_t pc);              // the instruction at pc sets all of NZCV without reading it

void a64_fatal_insn(CPU *c, uint32_t insn, uint64_t pc, const char *what);

// ---- simd.c
#define A64_FPCR_HOST ((1u << 24) | (3u << 22))   // FPCR.FZ and RMode, which the host MXCSR carries out
int exec_fp_simd(CPU *c, uint32_t in);
int exec_simd_ldst(CPU *c, uint32_t in);
int exec_sve(CPU *c, uint32_t in);              // class 0x2 (SVE, SVE2): 0 if not implemented
int exec_sme(CPU *c, uint32_t in);              // class 0x0 with bit 31 set (SME, SME2)
void a64_svcr_write(CPU *c, uint32_t svcr);     // MSR SVCR / SMSTART / SMSTOP, with their side effects

// ---- bridge.c
typedef struct {
    uint64_t i[8];      // x0-x7
    uint64_t f[8];      // d0-d7 (raw low 64 bits)
    uint64_t stk[64];   // stack argument area (bytes as 8-byte words)
    int nstk;           // number of 8-byte words in stk
    uint64_t x8;        // indirect result pointer
    uint64_t ret[4];    // x0-x3
    uint64_t fret[4];   // d0-d3
    uint64_t x20, x21, x22; // swiftself, swifterror, swift async context
    uint64_t x21_out;   // swifterror after the call
} GuestArgs;

// Native x86_64 call frame for a64_hostcall (offsets are used by hostcall.S)
typedef struct {
    uint64_t i[6];      // @0   rdi rsi rdx rcx r8 r9
    uint64_t f[8];      // @48  xmm0-7 (low 64 bits)
    uint64_t nstk;      // @112
    uint64_t rax, rdx, xmm0, xmm1; // @120 @128 @136 @144
    uint64_t stk[64];   // @152
    // a64_hostcall_swift only: swiftcc registers in, extra results out
    uint64_t r12, r13, r14, rax_in;      // @664 @672 @680 @688  (swifterror, swiftself, async ctx, indirect result)
    uint64_t rcx, r8, xmm2, xmm3, r12_out; // @696 @704 @712 @720 @728
} HostCtx;
void a64_hostcall(void *fn, HostCtx *ctx);
void a64_hostcall_swift(void *fn, HostCtx *ctx);       // also passes/returns the swiftcc registers
void a64_hostcall_swift_safe(void *fn, HostCtx *ctx);  // ... catching native exceptions

// ---- abi.c: signature-driven marshalling between AAPCS64 (Apple) and SysV x86_64
typedef struct Sig Sig;
Sig *sig_parse(const char *types);          // Objective-C type encoding (offsets allowed)
void abi_call_host(CPU *c, uint64_t fn, const Sig *sig, int nfixed);  // nfixed: -1 if not variadic
uint64_t abi_host_stub(uint64_t guest_fn, const Sig *sig);           // native-callable wrapper
int abi_needs_marshal(const Sig *sig);      // false if generic register mapping is exact
int abi_has_outptr(const Sig *sig);         // has a T ** parameter
int abi_simple_plan(const Sig *sig);        // scalars in registers only: see abi.c (0: no)
// A compiled call plan for a host function whose parameters and result are scalars (built once
// per function, at bind time, from its signature): the generic marshalling is skipped. Guest
// x0-x5 and d0-d7 map one to one onto rdi..r9 and xmm0-7; what overflows (guest x6/x7, d8+, or
// the guest stack, which Apple packs by natural alignment) becomes host stack words.
enum { PR_VOID, PR_I64, PR_I32S, PR_I32U, PR_I16S, PR_I16U, PR_I8S, PR_I8U, PR_F32, PR_F64, PR_PTR };
enum { PS_X, PS_V, PS_STK };          // HostPlan.stk[].src: guest x register, V register (low 64), guest stack offset
typedef struct HostPlan {
    uint8_t ret;           // PR_*
    uint8_t nstk;          // host stack words (at most 16)
    uint8_t nint, nflt;    // integer / FP parameters (all of them)
    uint8_t chk;           // bit k: guest x register k (k < 6) holds a pointer that may be guest code or a block
    uint8_t pure;          // callable straight from translated code: a libSystem function that never calls
                           // back, never throws and has no pointer to check (bridge.c: g_pure_names)
    uint8_t fp;            // pure and uses the FP environment (rounding mode): a64_fp_sync needed first
    struct { uint8_t src, size, sign, chk; uint16_t off; } stk[16];
    uint64_t fn;           // the host function
    void *stub;            // no stack words: generated entry, called as stub(CPU *): loads the argument
                           // registers from the CPU struct and jumps to fn (a64_plan_entry calls it)
} HostPlan;
int a64_plan_entry(CPU *c, const HostPlan *p);     // exc.m: call through p->stub; 1 if pc was redirected (exception)
void bridge_plan_args(CPU *c, const HostPlan *p);  // convert p->chk's argument registers in place (guest code -> stub)
void bridge_plan_arg(CPU *c, int i);               // the same for x_i
// Could v be guest code, a guest block or other guest image data (inside the hull of the guest
// images), or on the guest stack? If not, no argument conversion is needed. (bridge.c)
extern uint64_t a64_hull_lo, a64_hull_hi; extern int a64_hull_n, g_nimages;
void a64_hull_update(void);
static inline int a64_maybe_guest_ptr(CPU *c, uint64_t v) {
    if (__builtin_expect(__atomic_load_n(&a64_hull_n, __ATOMIC_ACQUIRE) != g_nimages, 0)) a64_hull_update();
    return v - a64_hull_lo < a64_hull_hi - a64_hull_lo || v - c->stack_lo <= c->stack_hi - c->stack_lo;
}
int abi_host_plan(const Sig *sig, HostPlan *p);   // 1 and *p filled if sig can be called with a plan
const char *csimple_find(const char *name);  // csimple.inc types of a plain C function
void abi_init(void);
extern const struct CSig { const char *name, *types; int nfixed; int fmt; } g_csigs[];  // fmt: hostsigs.inc printf/scanf kinds
extern const int g_ncsigs;

// Per-thread bridge state, in one TLS block (on macOS every __thread variable costs a call to
// reach): the running CPU, the host->guest nesting levels and their spare CPU structs.
// sigp: an asynchronous signal waits for delivery (bridge.c, "Asynchronous signals").
typedef struct A64Tls { CPU *cpu; struct Level *level; int depth; struct NestTab *ntab; volatile int sigp; } A64Tls;
extern __thread A64Tls a64_tls;
#define cur_cpu (a64_tls.cpu)
void bridge_init(void);
int bridge_host_call(CPU *c, uint64_t fn);   // 1: pc was redirected into guest code
const HostPlan *bridge_host_plan(uint64_t fn);   // fn's call plan, if translated code may use it (NULL: call bridge_host_call)
extern int a64_fpcr_touched;                  // simd.c: nonzero once the guest used a non-default FP mode (a64_fp_sync needed)
uint64_t bridge_prepare_ptr(uint64_t v);
uint64_t bridge_prepare_arg(CPU *c, uint64_t v);   // the same for an argument of a call c makes (fast for non-pointers)
const struct CSig *csig_find(const char *name);
void objc_bridge_register(void (*reg)(const char *name, void (*fn)(CPU *)));
int abi_sig_ret_in_memory(const Sig *s);
void abi_sig_int_regs(const Sig *s, int *reg, int n);   // x register of each parameter, -1 if none
void a64_fp_sync(CPU *c);                     // apply guest FPCR rounding/FZ to the host MXCSR
uint32_t a64_fpsr_get(CPU *c);                // FPSR with the pending host exception flags folded in
void a64_fpsr_set(CPU *c, uint32_t v);        // set FPSR, dropping the pending host flags
uint32_t a64_fpsr_at(CPU *c, uint32_t mxcsr, uint32_t x87sw); // FPSR from a host signal context's FP state
// The host FP control state (MXCSR, x87 control word, the FPCR it was set up for), saved around a
// guest signal handler run outside a host signal context: restoring it drops the handler's flags.
typedef struct { uint32_t mx, applied; uint16_t cw; } A64FpSave;
void a64_fp_save(A64FpSave *s);
void a64_fp_restore(const A64FpSave *s);
void a64_fp_resume(CPU *c, uint32_t fpsr);   // re-apply c->fpcr after a longjmp into a level; FPSR = fpsr
uint64_t guest_symbol(const char *mangled);   // export of any loaded guest image ("_foo")
uint64_t guest_symbol_global(const char *mangled);   // the same, skipping images dlopened RTLD_LOCAL
void a64_hostcall_safe(void *fn, HostCtx *ctx); // a64_hostcall that catches native ObjC/C++ exceptions
int exc_take_pending(CPU *c);                  // start unwinding a caught native exception in the guest
extern int a64_any_pending;                    // exc.m: nonzero while a caught native exception waits on some thread
void exc_register(void (*reg)(const char *name, void (*fn)(CPU *)));
void guest_invoke(CPU *c, uint64_t fn, GuestArgs *a);
uint64_t guest_call4(uint64_t fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t bridge_resolve(const char *name, const char *libpath, int weak);
uint64_t bridge_host_ptr_for_guest_fn(uint64_t gaddr);
uint64_t bridge_any_stub(uint64_t gaddr);      // native entry for a guest function, C or Swift convention by symbol
uint64_t bridge_guest_for_stub(uint64_t h);    // guest function behind any of our stubs (0 if none)

// ---- exec.c: guest exec/posix_spawn of arm64-only programs (run them under a64run)
void exec_set_self(const char *path);        // host path of the a64run executable
void exec_register(void (*reg)(const char *name, void (*fn)(CPU *)));
int a64_execve(const char *path, char *const argv[], char *const envp[]);
int a64_execv(const char *path, char *const argv[]);
int a64_execvp(const char *file, char *const argv[]);

// ---- macho.c
typedef struct { uint64_t lo, hi; } Range;
typedef struct Image {
    char path[1024];
    uint8_t *map; size_t maplen;
    uint64_t slide, header;       // header = runtime address of mach header
    uint64_t entry;               // absolute entry point (0 if none)
    Range code[32]; int ncode;
    struct Image *alias_of;       // a remapped copy of this image's code (macho_add_code_alias)
    uint64_t *inits; int ninits, cinits;   // initializers, in order (a large C++ library has hundreds)
    uint64_t tlv_init, tlv_init_len, tlv_total_len;
    void *dylib_handles[256]; char *dylib_names[256]; struct Image *dylib_images[256]; int ndylibs;
    uint64_t text_lo, text_hi;
    const uint8_t *trie; uint64_t trie_size;
    char install_name[1024];
    char *rpaths[32]; int nrpaths;
    uint64_t eh_frame, eh_frame_len, unwind_info, unwind_info_len;
    int is_dylib, inited;
    int is_swift;                 // has __swift5_* sections
    int local;                    // dlopened RTLD_LOCAL (and never RTLD_GLOBAL): hidden from RTLD_DEFAULT
    uint64_t *sym_addr; const char **sym_name; int nsyms; // defined symbols, sorted by address
    uint64_t *async_fn; int nasync; // targets of the image's async function pointers, sorted
} Image;

#define A64_MAX_IMAGES 256
extern Image *g_images[A64_MAX_IMAGES];
extern int g_nimages;
extern uint64_t g_code_lo, g_code_hi;   // fast path: main image __TEXT
int is_guest_code(uint64_t a);
struct Image *image_for_code(uint64_t a);
int is_guest_text(uint64_t a);
Image *macho_load(const char *path, Image *loader);
void macho_add_code_alias(uint64_t dst, uint64_t src, uint64_t size);
void macho_run_initializers(Image *im, CPU *c, int argc, char **argv, char **envp, char **apple, void *progvars);
// guest dlopen (bridge.c): the arm64 file for a name, images as handles, late initializers
const char *macho_find_guest_file(const char *name, Image *loader, char *out, size_t n);
int macho_is_arm64_file(const char *path);
Image *macho_image_for_handle(void *h);
uint64_t macho_image_symbol(Image *im, const char *sym);   // "_name"
void macho_set_init_args(int argc, char **argv, char **envp, char **apple, void *progvars);
void macho_init_late(Image *im, CPU *c);

// ---- hostlibs.c: native builds of app-bundled libraries (see the comment there)
void *hostlib_open(const char *guest_path, const char *name, int mode);   // native handle, or NULL to emulate
int hostlib_is_handle(void *h);
void *hostlib_loaded(const char *guest_path, const char *name);   // already substituted for that arm64 file (RTLD_NOLOAD)
int hostlib_enabled(void);
const char *hostlib_alias(const char *name);   // a name the native library provides under another name
extern char g_runtime_dir[1024];
Image *image_for_addr(uint64_t a);
extern int g_nwatch;
void a64_watch_init(void);
int a64_watch_hit(uint64_t pc, const Image *im);

extern int g_trace, g_log_calls;
void objc_register_image(Image *im, CPU *c);
void objc_set_process_arguments(char **argv, int argc);
const char *guest_symbol_at(uint64_t a, uint64_t *start); // nearest symbol at or below a guest address
int guest_fn_is_async(uint64_t g);
int a64_is_host_va(uint64_t p);      // an x86_64 va_list built by the native Swift runtime (withVaList)?   // target of a Swift async function pointer (swifttailcc)?
void swift_register_image(Image *im);
int bridge_fault(int sig, void *info, void *uc);
// An asynchronous signal waits (c->pend): run its guest handler now if c is at a point where its
// context is exact. 1: delivered (the guest state, pc included, may have changed); 0: nothing
// waits; -1: not yet (NZCV may be stale here: interpret on, instruction by instruction).
int a64_sig_deliver(CPU *c);   // 1 if a host signal was a native jump into guest code (handled)
