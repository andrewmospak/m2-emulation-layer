// a64run JIT: translates guest (AArch64) basic blocks to x86-64 machine code.
//
// Design
// - Unit of translation: a guest basic block, keyed by its guest pc: consecutive instructions up to
//   and including the first branch (or BLOCK_MAX instructions, or the end of the image's __TEXT).
// - Guest state stays in the CPU struct at all times. Translated code keeps the CPU* in rbx and
//   works on memory operands, so at every guest instruction boundary the CPU struct is exactly what
//   the interpreter would have. Signal handlers (sig_dispatch), helpers, host calls and the
//   interpreter fallback therefore see consistent state. NZCV is stored after every flag-setting
//   instruction (as bytes; the fields only ever hold 0 or 1); an immediately following B.cond,
//   CSEL or CCMP may use the host flags directly instead of reloading them.
// - Natively translated: the common integer subset (ADD/SUB/logical/move-wide/bitfield/EXTR/ADR,
//   shifted and extended register forms, ADC/SBC, CCMP/CCMN, CSEL family, REV/CLZ, MUL family,
//   UDIV/SDIV, variable shifts), GPR and FP/SIMD scalar loads/stores (all addressing modes, pairs,
//   literals), branches (B, BL, B.cond, CBZ/CBNZ, TBZ/TBNZ, BR, BLR, RET), NOP/hints and barriers,
//   and (tr_fp) the hot FP/SIMD forms: see "FP/SIMD" below. Everything else (other FP/SIMD
//   instructions, exclusives and atomics, system registers, PAC forms, unallocated encodings) is a
//   call to a64_exec_one/a64_exec_fp, i.e. the interpreter on that single instruction. Helpers that
//   can change pc (BRK, ...) end the block.
// - FP/SIMD (tr_fp): bit moves (FMOV, FABS/FNEG, FCSEL, vector logical, BSL/BIT/BIF, EXT, DUP,
//   integer ADD/SUB/CMEQ, shifts by immediate) are exact on the host and always native. FP
//   arithmetic (FADD/FSUB/FMUL/FDIV/FMADD family/FSQRT, FCMP, conversions, .4s/.2d vector forms,
//   by-element FMUL/FMLA/FMLS, FADDP, FCMxx) uses the host's SSE/FMA result only where it is
//   bit-identical to the interpreter's: the FPCR must be FZ = 0, DN = 0 and round to nearest
//   (checked once per run of FP instructions, with MXCSR, which mirrors the FPCR), and each
//   instruction checks that no input is a NaN and no result is a NaN or below the smallest normal
//   (where x86 and AArch64 differ in NaN propagation and in tininess detection). Anything else
//   goes to an out-of-line slow path that calls a64_exec_fp for that instruction. FPSR exception
//   flags stay lazy (the interpreter derives them from MXCSR), so native code leaves them to the
//   host's sticky MXCSR bits.
// - Tiering: a block is translated the A64RUN_JIT_HOT'th time (default 2) the dispatcher reaches
//   its pc; before that it is interpreted (code that runs once, such as start-up code, costs less to
//   interpret than to translate). Counters live in a hashed table (g_hot) that is never checked
//   again once a block exists.
// - Block exits: direct branches jump through a per-exit 8-byte slot (`jmp [rip+slot]`). The slot
//   first points at a stub that stores the target pc and returns to the dispatcher (jit_run), which
//   finds or translates the target and then writes the target's code address into the slot (block
//   chaining; no code is ever patched). Indirect branches store pc and probe the global hash table
//   inline; on a miss they return to the dispatcher. The dispatcher keeps the interpreter's semantics
//   for everything outside guest text: A64_MAGIC_RET ends cpu_run, other addresses are host calls.
//   The hash mixes the high pc bits into the slot (functions 16 MiB apart once always collided).
// - Code cache: one RWX mapping for code (plus a RW area for the exit slots, within rel32 reach),
//   bump-allocated, shared by all threads. Translation is serialized by a mutex; lookup is lock-free
//   (an open-addressing table whose entries are written once, code before key). Signals are not
//   blocked while translating: a thread-local flag (t_translating) tells jit_run, when a signal
//   handler re-enters guest code on that thread, that the lock is held, so it interprets instead. The lock is
//   taken around fork() (pthread_atfork), so a child never inherits it held. The cache is never
//   flushed while a program runs: when it is full (g_full) new blocks are interpreted without
//   further attempts (A64RUN_JIT_CACHE_KB=n shrinks it, for tests). jit_invalidate
//   (cpu_code_changed) flushes everything; it may only be called while no thread executes guest
//   code (tests/jitfuzz does that between runs). Guest text is read-only, so self-modifying guest
//   code is not supported (it never was).
// - Precise faults and signals: a side table per block maps each guest instruction to its host code
//   range. When a host signal arrives in translated code, jit_fix_pc (called from bridge_fault and
//   sig_dispatch) sets the CPU's pc to what the interpreter would show (the next instruction's pc
//   for a fault, as the interpreter has already advanced c->pc when an access faults; the guest's
//   signal context then reports the faulting load/store itself). A signal that arrives in an exit
//   stub, after the stub stored the next pc, leaves that pc alone. Helpers set c->pc themselves.
// - A64RUN_NOJIT=1 (g_nojit) and A64RUN_TRACE select the plain interpreter.
#include "a64.h"
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <signal.h>
#include <pthread.h>
#include <sys/mman.h>
#include <cpuid.h>

#define BITS(x, hi, lo) (((x) >> (lo)) & ((1ull << ((hi) - (lo) + 1)) - 1))
#define BIT(x, n) (((x) >> (n)) & 1)
static inline uint64_t sext(uint64_t v, int bits) { return (uint64_t)((int64_t)(v << (64 - bits)) >> (64 - bits)); }

#define CODE_SIZE   (768ull << 20)
#define SLOT_SIZE   (64ull << 20)
#define META_SIZE   (256ull << 20)
#define HBITS       22
#define HSIZE       (1u << HBITS)
#define HMUL        0x9E3779B1u
#define MAXBLOCKS   (4u << 20)
#define BLOCK_MAX   128
#define BLOCK_ROOM  (64 * 1024)   // free code space required to start a block

typedef struct { uint64_t pc; uint8_t *code; } HEnt;
typedef struct JBlock {
    uint64_t pc;
    uint8_t *code;
    uint32_t len, ninsn, hidx, pad;
    uint32_t ioff[];              // host offset of each instruction's code (ninsn entries)
} JBlock;

static HEnt *g_htab;
static uint8_t *g_code, *g_code_end, *g_code_ptr;
static uint64_t *g_slots, *g_slot_end, *g_slot_ptr;
static uint8_t *g_meta, *g_meta_end, *g_meta_ptr;
static JBlock **g_blist;
static uint32_t g_nblocks, g_hcount;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static int g_ok, g_has_lzcnt;
static uint64_t *(*g_enter)(CPU *, void *);
static uint8_t *g_exit_link, *g_exit_nolink;
static __thread int t_translating;
static int g_full;                 // the code cache is full: stop trying to translate
int g_jit_hot = 2;                 // a block start is interpreted this many times before it is translated
#define HOT_BITS 20
static uint8_t g_hot[1 << HOT_BITS]; // per block start (hashed like hslot): times it was interpreted
static int g_stats;
static uint64_t g_ntrans, g_ninsn_tr, g_nhelper;

// ================================================================ x86-64 encoder
enum { RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 };
enum { CC_O, CC_NO, CC_B, CC_AE, CC_E, CC_NE, CC_BE, CC_A, CC_S, CC_NS, CC_P, CC_NP, CC_L, CC_GE, CC_LE, CC_G };
#define CC_ALWAYS 16
enum { A_ADD, A_OR, A_ADC, A_SBB, A_AND, A_SUB, A_XOR, A_CMP };
enum { S_ROL = 0, S_ROR = 1, S_SHL = 4, S_SHR = 5, S_SAR = 7 };

typedef struct { uint8_t *p; } Em;
typedef struct { int base, index, scale; int32_t disp; } Mem;
static inline Mem MB(int b, int32_t d) { Mem m = { b, -1, 0, d }; return m; }
static inline Mem MBI(int b, int i, int s, int32_t d) { Mem m = { b, i, s, d }; return m; }
#define OFF_X(r)  ((int32_t)(offsetof(CPU, x) + 8 * (r)))
#define OFF_SP    ((int32_t)offsetof(CPU, sp))
#define OFF_PC    ((int32_t)offsetof(CPU, pc))
#define OFF_N     ((int32_t)offsetof(CPU, n))
#define OFF_Z     ((int32_t)offsetof(CPU, z))
#define OFF_C     ((int32_t)offsetof(CPU, c))
#define OFF_V     ((int32_t)offsetof(CPU, v))
#define OFF_VR(r) ((int32_t)(offsetof(CPU, vr) + 16 * (r)))
#define OFF_FPCR  ((int32_t)offsetof(CPU, fpcr))
#define MC(off) MB(RBX, (off))
#define MX(r) MC(OFF_X(r))

static inline void B(Em *e, uint8_t v) { *e->p++ = v; }
static inline void D(Em *e, uint32_t v) { memcpy(e->p, &v, 4); e->p += 4; }
static inline void Q(Em *e, uint64_t v) { memcpy(e->p, &v, 8); e->p += 8; }
static void rex(Em *e, int w, int r, int x, int b, int force) {
    int v = 0x40 | (w ? 8 : 0) | ((r & 8) ? 4 : 0) | ((x & 8) ? 2 : 0) | ((b & 8) ? 1 : 0);
    if (v != 0x40 || force) B(e, (uint8_t)v);
}
static void opc(Em *e, uint32_t o) {
    if (o > 0xffff) B(e, (uint8_t)(o >> 16));
    if (o > 0xff) B(e, (uint8_t)(o >> 8));
    B(e, (uint8_t)o);
}
static void modrm_mem(Em *e, int reg, Mem m) {
    int r = (reg & 7) << 3, b = m.base & 7, mod;
    if (m.disp == 0 && b != 5) mod = 0;
    else if (m.disp >= -128 && m.disp <= 127) mod = 1;
    else mod = 2;
    if (m.index >= 0 || b == 4) {
        B(e, (uint8_t)((mod << 6) | r | 4));
        B(e, (uint8_t)((m.scale << 6) | (((m.index >= 0 ? m.index : 4) & 7) << 3) | b));
    } else B(e, (uint8_t)((mod << 6) | r | b));
    if (mod == 1) B(e, (uint8_t)m.disp); else if (mod == 2) D(e, (uint32_t)m.disp);
}
// [pfx] [REX] opcode modrm(reg, mem); b8: reg is a byte register (spl..dil need a REX)
static void op_m(Em *e, int pfx, int w, uint32_t o, int reg, Mem m, int b8) {
    if (pfx) B(e, (uint8_t)pfx);
    rex(e, w, reg, m.index >= 0 ? m.index : 0, m.base, b8 && reg >= 4 && reg < 8);
    opc(e, o); modrm_mem(e, reg, m);
}
static void op_r(Em *e, int pfx, int w, uint32_t o, int reg, int rm, int b8) {
    if (pfx) B(e, (uint8_t)pfx);
    rex(e, w, reg, 0, rm, b8 && ((reg >= 4 && reg < 8) || (rm >= 4 && rm < 8)));
    opc(e, o); B(e, (uint8_t)(0xC0 | ((reg & 7) << 3) | (rm & 7)));
}
static void mov_rm(Em *e, int w, int r, Mem m) { op_m(e, 0, w, 0x8B, r, m, 0); }
static void mov_mr(Em *e, int w, Mem m, int r) { op_m(e, 0, w, 0x89, r, m, 0); }
static void mov_m8r(Em *e, Mem m, int r) { op_m(e, 0, 0, 0x88, r, m, 1); }
static void mov_m16r(Em *e, Mem m, int r) { op_m(e, 0x66, 0, 0x89, r, m, 0); }
static void mov_rr(Em *e, int w, int d, int s) { op_r(e, 0, w, 0x89, s, d, 0); }
static void movzx8(Em *e, int r, Mem m) { op_m(e, 0, 0, 0x0FB6, r, m, 0); }
static void movzx16(Em *e, int r, Mem m) { op_m(e, 0, 0, 0x0FB7, r, m, 0); }
static void movsx8(Em *e, int w, int r, Mem m) { op_m(e, 0, w, 0x0FBE, r, m, 0); }
static void movsx16(Em *e, int w, int r, Mem m) { op_m(e, 0, w, 0x0FBF, r, m, 0); }
static void movsxd(Em *e, int r, Mem m) { op_m(e, 0, 1, 0x63, r, m, 0); }
static void mov_ri(Em *e, int r, uint64_t v) {      // never touches the flags
    if (v <= 0xffffffffull) { rex(e, 0, 0, 0, r, 0); B(e, (uint8_t)(0xB8 + (r & 7))); D(e, (uint32_t)v); }
    else if ((int64_t)v == (int32_t)v) { rex(e, 1, 0, 0, r, 0); B(e, 0xC7); B(e, (uint8_t)(0xC0 | (r & 7))); D(e, (uint32_t)v); }
    else { rex(e, 1, 0, 0, r, 0); B(e, (uint8_t)(0xB8 + (r & 7))); Q(e, v); }
}
static void mov_m8i(Em *e, Mem m, uint8_t v) { op_m(e, 0, 0, 0xC6, 0, m, 0); B(e, v); }
static void alu_rr(Em *e, int w, int op, int d, int s) { op_r(e, 0, w, (uint32_t)(op * 8 + 1), s, d, 0); }
static void alu_rm(Em *e, int w, int op, int d, Mem m) { op_m(e, 0, w, (uint32_t)(op * 8 + 3), d, m, 0); }
static void alu_ri(Em *e, int w, int op, int d, int32_t imm) {
    if (imm >= -128 && imm <= 127) { op_r(e, 0, w, 0x83, op, d, 0); B(e, (uint8_t)imm); }
    else { op_r(e, 0, w, 0x81, op, d, 0); D(e, (uint32_t)imm); }
}
static void alu_mi(Em *e, int w, int op, Mem m, int32_t imm) {
    if (imm >= -128 && imm <= 127) { op_m(e, 0, w, 0x83, op, m, 0); B(e, (uint8_t)imm); }
    else { op_m(e, 0, w, 0x81, op, m, 0); D(e, (uint32_t)imm); }
}
static void alu_m8i(Em *e, int op, Mem m, uint8_t imm) { op_m(e, 0, 0, 0x80, op, m, 0); B(e, imm); }
static void alu_r8i(Em *e, int op, int r, uint8_t imm) { op_r(e, 0, 0, 0x80, op, r, 1); B(e, imm); }
static void alu_r8m(Em *e, int op, int r, Mem m) { op_m(e, 0, 0, (uint32_t)(op * 8 + 2), r, m, 1); }
static void mov_r8m(Em *e, int r, Mem m) { op_m(e, 0, 0, 0x8A, r, m, 1); }
static void sh_ri(Em *e, int w, int op, int r, int n) { if (n) { op_r(e, 0, w, 0xC1, op, r, 0); B(e, (uint8_t)n); } }
static void sh_rcl(Em *e, int w, int op, int r) { op_r(e, 0, w, 0xD3, op, r, 0); }
static void not_r(Em *e, int w, int r) { op_r(e, 0, w, 0xF7, 2, r, 0); }
static void neg_r(Em *e, int w, int r) { op_r(e, 0, w, 0xF7, 3, r, 0); }
static void f7_r(Em *e, int w, int ext, int r) { op_r(e, 0, w, 0xF7, ext, r, 0); }   // 4 mul 5 imul 6 div 7 idiv
static void imul_rr(Em *e, int w, int d, int s) { op_r(e, 0, w, 0x0FAF, d, s, 0); }
static void bswap_r(Em *e, int w, int r) { rex(e, w, 0, 0, r, 0); B(e, 0x0F); B(e, (uint8_t)(0xC8 + (r & 7))); }
static void lzcnt_rr(Em *e, int w, int d, int s) { op_r(e, 0xF3, w, 0x0FBD, d, s, 0); }
static void setcc_m(Em *e, int cc, Mem m) { op_m(e, 0, 0, (uint32_t)(0x0F90 + cc), 0, m, 0); }
static void cmov_rr(Em *e, int w, int cc, int d, int s) { op_r(e, 0, w, (uint32_t)(0x0F40 + cc), d, s, 0); }
static void lea(Em *e, int w, int r, Mem m) { op_m(e, 0, w, 0x8D, r, m, 0); }
static void test_rr(Em *e, int w, int a, int b) { op_r(e, 0, w, 0x85, b, a, 0); }
static void test_m8i(Em *e, Mem m, uint8_t v) { op_m(e, 0, 0, 0xF6, 0, m, 0); B(e, v); }
static void shrd_rri(Em *e, int w, int d, int s, int n) { op_r(e, 0, w, 0x0FAC, s, d, 0); B(e, (uint8_t)n); }
static void movsx_rr8(Em *e, int w, int d, int s) { op_r(e, 0, w, 0x0FBE, d, s, 1); }
static void movsx_rr16(Em *e, int w, int d, int s) { op_r(e, 0, w, 0x0FBF, d, s, 0); }
static void movsxd_rr(Em *e, int d, int s) { op_r(e, 0, 1, 0x63, d, s, 0); }
static void cqo(Em *e, int w) { if (w) B(e, 0x48); B(e, 0x99); }
static void mfence(Em *e) { B(e, 0x0F); B(e, 0xAE); B(e, 0xF0); }
static void movups_xm(Em *e, int x, Mem m) { op_m(e, 0, 0, 0x0F10, x, m, 0); }
static void movups_mx(Em *e, Mem m, int x) { op_m(e, 0, 0, 0x0F11, x, m, 0); }
static void movq_xm(Em *e, int x, Mem m) { op_m(e, 0xF3, 0, 0x0F7E, x, m, 0); }
static void movd_xm(Em *e, int x, Mem m) { op_m(e, 0x66, 0, 0x0F6E, x, m, 0); }
static void movd_xr(Em *e, int x, int r) { op_r(e, 0x66, 0, 0x0F6E, x, r, 0); }
// lock-prefixed / exchange forms on 1/2/4/8 bytes: [m] <op> reg
static void sized_rm(Em *e, int lock, uint32_t o8, uint32_t o, int reg, Mem m, int bytes) {
    if (lock) B(e, 0xF0);
    if (bytes == 1) op_m(e, 0, 0, o8, reg, m, 1);
    else op_m(e, bytes == 2 ? 0x66 : 0, bytes == 8, o, reg, m, 0);
}
static void zx_r(Em *e, int r, int bytes) {   // r = zero-extended low `bytes` of r
    if (bytes == 1) op_r(e, 0, 0, 0x0FB6, r, r, 1);
    else if (bytes == 2) op_r(e, 0, 0, 0x0FB7, r, r, 0);
    else if (bytes == 4) mov_rr(e, 0, r, r);
}
static void full_fence(Em *e) { B(e, 0xF0); op_m(e, 0, 0, 0x83, 1, MB(RSP, 0), 0); B(e, 0); }   // lock or dword [rsp], 0
static uint8_t *jcc32(Em *e, int cc) { B(e, 0x0F); B(e, (uint8_t)(0x80 + cc)); D(e, 0); return e->p - 4; }
static uint8_t *jmp32(Em *e) { B(e, 0xE9); D(e, 0); return e->p - 4; }
static void patch(uint8_t *at, const uint8_t *target) { int32_t d = (int32_t)(target - (at + 4)); memcpy(at, &d, 4); }
static void jmp_to(Em *e, const uint8_t *t) { patch(jmp32(e), t); }
static void jcc_to(Em *e, int cc, const uint8_t *t) { patch(jcc32(e, cc), t); }
static void call_abs(Em *e, void *fn) { mov_ri(e, RAX, (uint64_t)fn); op_r(e, 0, 0, 0xFF, 2, RAX, 0); }
static void jmp_rip(Em *e, const void *slot) {       // jmp qword [rip + slot]
    B(e, 0xFF); B(e, 0x25); D(e, (uint32_t)(int32_t)((const uint8_t *)slot - (e->p + 4)));
}
static void lea_rip(Em *e, int r, const void *t) {
    rex(e, 1, r, 0, 0, 0); B(e, 0x8D); B(e, (uint8_t)(0x05 | ((r & 7) << 3)));
    D(e, (uint32_t)(int32_t)((const uint8_t *)t - (e->p + 4)));
}

// ================================================================ guest state access
// All of these leave the host flags alone.
static void ldx(Em *e, int w, int h, int r) { if (r == 31) mov_ri(e, h, 0); else mov_rm(e, w, h, MX(r)); }
static void ldxsp(Em *e, int w, int h, int r) { mov_rm(e, w, h, r == 31 ? MC(OFF_SP) : MX(r)); }
static void stx(Em *e, int h, int r) { if (r != 31) mov_mr(e, 1, MX(r), h); }
static void stxsp(Em *e, int h, int r) { mov_mr(e, 1, r == 31 ? MC(OFF_SP) : MX(r), h); }
// h = extend(Xm, option) (64 bits; the interpreter's extreg before the shift)
static void ld_ext(Em *e, int h, int r, int opt) {
    if (r == 31) { mov_ri(e, h, 0); return; }
    switch (opt) {
    case 0: movzx8(e, h, MX(r)); break;
    case 1: movzx16(e, h, MX(r)); break;
    case 2: mov_rm(e, 0, h, MX(r)); break;
    case 4: movsx8(e, 1, h, MX(r)); break;
    case 5: movsx16(e, 1, h, MX(r)); break;
    case 6: movsxd(e, h, MX(r)); break;
    default: mov_rm(e, 1, h, MX(r)); break;
    }
}
// r &= k in width w (scratch t may be clobbered)
static void and_const(Em *e, int w, int r, uint64_t k, int t) {
    if (!w) { if ((uint32_t)k != 0xffffffffu) alu_ri(e, 0, A_AND, r, (int32_t)(uint32_t)k); return; }
    if (k == ~0ull) return;
    if (k == 0xffffffffull) { mov_rr(e, 0, r, r); return; }
    if ((int64_t)k == (int32_t)k) { alu_ri(e, 1, A_AND, r, (int32_t)k); return; }
    mov_ri(e, t, k); alu_rr(e, 1, A_AND, r, t);
}
static void sh_type(Em *e, int w, int type, int r, int amt) {
    static const int ops[4] = { S_SHL, S_SHR, S_SAR, S_ROR };
    sh_ri(e, w, ops[type], r, amt);
}
// loads of 1/2/4/8 bytes into a 64-bit host register
static void ld_zx(Em *e, int h, Mem m, int bytes) {
    switch (bytes) { case 1: movzx8(e, h, m); break; case 2: movzx16(e, h, m); break; case 4: mov_rm(e, 0, h, m); break; default: mov_rm(e, 1, h, m); break; }
}
static void ld_sx64(Em *e, int h, Mem m, int bytes) {
    switch (bytes) { case 1: movsx8(e, 1, h, m); break; case 2: movsx16(e, 1, h, m); break; case 4: movsxd(e, h, m); break; default: mov_rm(e, 1, h, m); break; }
}
static void ld_sx32(Em *e, int h, Mem m, int bytes) {
    switch (bytes) { case 1: movsx8(e, 0, h, m); break; case 2: movsx16(e, 0, h, m); break; default: mov_rm(e, 0, h, m); break; }
}
static void st_n(Em *e, Mem m, int h, int bytes) {
    switch (bytes) { case 1: mov_m8r(e, m, h); break; case 2: mov_m16r(e, m, h); break; case 4: mov_mr(e, 0, m, h); break; default: mov_mr(e, 1, m, h); break; }
}
// FP/SIMD register loads and stores: xmm x = zero-extended bytes at m; Vt = xmm x
static void vld(Em *e, int x, Mem m, int bytes) {
    switch (bytes) {
    case 1: movzx8(e, RAX, m); movd_xr(e, x, RAX); break;
    case 2: movzx16(e, RAX, m); movd_xr(e, x, RAX); break;
    case 4: movd_xm(e, x, m); break;
    case 8: movq_xm(e, x, m); break;
    default: movups_xm(e, x, m); break;
    }
}
static void vset(Em *e, int r, int x) { movups_mx(e, MC(OFF_VR(r)), x); }
static void vst(Em *e, Mem m, int r, int bytes) {
    switch (bytes) {
    case 1: movzx8(e, RAX, MC(OFF_VR(r))); mov_m8r(e, m, RAX); break;
    case 2: movzx16(e, RAX, MC(OFF_VR(r))); mov_m16r(e, m, RAX); break;
    case 4: mov_rm(e, 0, RAX, MC(OFF_VR(r))); mov_mr(e, 0, m, RAX); break;
    case 8: mov_rm(e, 1, RAX, MC(OFF_VR(r))); mov_mr(e, 1, m, RAX); break;
    default: movups_xm(e, 0, MC(OFF_VR(r))); movups_mx(e, m, 0); break;
    }
}

// ================================================================ flags and conditions
enum { HF_NONE, HF_SUB, HF_ADD, HF_FCMP };   // host flags valid after a sub/cmp (C = !CF), an add/logic op (C = CF), ucomis
static void store_flags(Em *e, int sub) {
    setcc_m(e, CC_S, MC(OFF_N)); setcc_m(e, CC_E, MC(OFF_Z));
    setcc_m(e, sub ? CC_AE : CC_B, MC(OFF_C)); setcc_m(e, CC_O, MC(OFF_V));
}
static void set_flags_imm(Em *e, int nzcv) {
    mov_m8i(e, MC(OFF_N), BIT(nzcv, 3)); mov_m8i(e, MC(OFF_Z), BIT(nzcv, 2));
    mov_m8i(e, MC(OFF_C), BIT(nzcv, 1)); mov_m8i(e, MC(OFF_V), BIT(nzcv, 0));
}
static int cc_host(int hf, int cond) {
    static const int sub[7] = { CC_E, CC_AE, CC_S, CC_O, CC_A, CC_GE, CC_G };
    static const int add[7] = { CC_E, CC_B, CC_S, CC_O, -1, CC_GE, CC_G };
    // after ucomis of non-NaN values: N = CF, Z = ZF, C = !CF, V = 0
    static const int fcmp[7] = { CC_E, CC_AE, CC_B, -1, CC_A, CC_AE, CC_A };
    int b = cond >> 1;
    if (b == 7) return CC_ALWAYS;
    if (hf == HF_NONE) return -1;
    int cc = (hf == HF_SUB ? sub : hf == HF_FCMP ? fcmp : add)[b];
    if (cc < 0) return -1;
    return (cond & 1) ? cc ^ 1 : cc;
}
// Test the condition from the NZCV fields; returns the x86 condition that means "holds".
static int cc_mem(Em *e, int cond) {
    int cc;
    switch (cond >> 1) {
    case 0: alu_m8i(e, A_CMP, MC(OFF_Z), 0); cc = CC_NE; break;
    case 1: alu_m8i(e, A_CMP, MC(OFF_C), 0); cc = CC_NE; break;
    case 2: alu_m8i(e, A_CMP, MC(OFF_N), 0); cc = CC_NE; break;
    case 3: alu_m8i(e, A_CMP, MC(OFF_V), 0); cc = CC_NE; break;
    case 4: mov_r8m(e, R11, MC(OFF_C)); alu_r8m(e, A_CMP, R11, MC(OFF_Z)); cc = CC_A; break;   // C > Z
    case 5: mov_r8m(e, R11, MC(OFF_N)); alu_r8m(e, A_CMP, R11, MC(OFF_V)); cc = CC_E; break;   // N == V
    case 6: mov_r8m(e, R11, MC(OFF_N)); alu_r8m(e, A_XOR, R11, MC(OFF_V)); alu_r8m(e, A_OR, R11, MC(OFF_Z)); cc = CC_E; break;
    default: return CC_ALWAYS;
    }
    return (cond & 1) ? cc ^ 1 : cc;
}
static int cond_cc(Em *e, int hf, int cond) { int cc = cc_host(hf, cond); return cc >= 0 ? cc : cc_mem(e, cond); }

// ================================================================ block exits
static uint64_t g_cur_bpc; static uint8_t *g_cur_entry; static int g_fail;
static void exit_direct(Em *e, uint64_t target) {
    if (target == g_cur_bpc) { jmp_to(e, g_cur_entry); return; }   // loop to the block itself
    uint64_t *s = g_slot_ptr < g_slot_end ? g_slot_ptr++ : NULL;
    if (!s) { g_fail = 1; return; }
    jmp_rip(e, s);
    *s = (uint64_t)e->p;                     // the stub, until the dispatcher links the target
    mov_ri(e, RAX, target); mov_mr(e, 1, MC(OFF_PC), RAX);
    lea_rip(e, RAX, s);
    jmp_to(e, g_exit_link);
}
static void jcc_exit(Em *e, int cc, uint64_t target) {
    if (target == g_cur_bpc) { jcc_to(e, cc, g_cur_entry); return; }
    uint8_t *j = jcc32(e, cc ^ 1);
    exit_direct(e, target);
    patch(j, e->p);
}
// pc = rax; continue at its translation if the hash table's primary slot has it
static void exit_indirect(Em *e) {
    mov_mr(e, 1, MC(OFF_PC), RAX);
    mov_rr(e, 1, RCX, RAX); sh_ri(e, 1, S_SHR, RCX, 24);          // rcx = hslot(rax) * 16
    op_r(e, 0, 0, 0x69, RCX, RCX, 0); D(e, HMUL);
    mov_rr(e, 0, RDX, RAX); sh_ri(e, 0, S_SHR, RDX, 2);
    alu_rr(e, 0, A_XOR, RCX, RDX); alu_ri(e, 0, A_AND, RCX, (int32_t)(HSIZE - 1)); sh_ri(e, 1, S_SHL, RCX, 4);
    op_m(e, 0, 1, 0x3B, RAX, MBI(R12, RCX, 0, 0), 0);        // cmp rax, [r12 + rcx]
    jcc_to(e, CC_NE, g_exit_nolink);
    op_m(e, 0, 0, 0xFF, 4, MBI(R12, RCX, 0, 8), 0);          // jmp [r12 + rcx + 8]
}
static void emit_helper(Em *e, void *fn, uint32_t in, uint64_t pc) {
    mov_rr(e, 1, RDI, RBX); mov_ri(e, RSI, in); mov_ri(e, RDX, pc); call_abs(e, fn);
    g_nhelper++;
}

// ================================================================ translators
// Each returns 0 (translated, block continues), 1 (translated, block ended), -1 (use the
// interpreter helper; the block continues) or -2 (helper, then end the block). -1/-2 are only
// returned before anything was emitted.
static int tr_dpimm(Em *e, int *hf, uint32_t in, uint64_t pc) {
    int sf = BIT(in, 31), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    switch (BITS(in, 25, 23)) {
    case 0: case 1: { // ADR / ADRP
        uint64_t imm = (BITS(in, 23, 5) << 2) | BITS(in, 30, 29);
        uint64_t v = BIT(in, 31) ? (pc & ~0xfffull) + (sext(imm, 21) << 12) : pc + sext(imm, 21);
        if (Rd != 31) { mov_ri(e, RAX, v); stx(e, RAX, Rd); }
        return 0;
    }
    case 2: { // ADD/SUB immediate
        int op = BIT(in, 30), S = BIT(in, 29);
        int32_t imm = (int32_t)(BITS(in, 21, 10) << (BIT(in, 22) ? 12 : 0));
        if (!S && Rd == 31 && Rn == 31 && !imm && sf) return 0;   // mov sp, sp
        ldxsp(e, sf, RAX, Rn);
        if (S || imm) alu_ri(e, sf, op ? A_SUB : A_ADD, RAX, imm);
        if (S) { store_flags(e, op); stx(e, RAX, Rd); *hf = op ? HF_SUB : HF_ADD; }
        else stxsp(e, RAX, Rd);
        return 0;
    }
    case 4: { // logical immediate
        int opc = BITS(in, 30, 29); uint64_t imm;
        if (!a64_decode_bitmasks(BIT(in, 22), BITS(in, 15, 10), BITS(in, 21, 16), 1, sf ? 64 : 32, &imm, NULL)) return -1;
        int aop = opc == 1 ? A_OR : opc == 2 ? A_XOR : A_AND;
        ldx(e, sf, RAX, Rn);
        if (sf && (int64_t)imm != (int32_t)imm) { mov_ri(e, RCX, imm); alu_rr(e, 1, aop, RAX, RCX); }
        else alu_ri(e, sf, aop, RAX, (int32_t)imm);
        if (opc == 3) { store_flags(e, 0); stx(e, RAX, Rd); *hf = HF_ADD; }
        else stxsp(e, RAX, Rd);
        return 0;
    }
    case 5: { // move wide
        int opc = BITS(in, 30, 29), hw = BITS(in, 22, 21);
        if (opc == 1) return -1;
        uint64_t imm = BITS(in, 20, 5) << (hw * 16);
        if (Rd == 31) return 0;
        if (opc != 3) {
            uint64_t r = opc == 0 ? ~imm : imm;
            if (!sf) r &= 0xffffffff;
            mov_ri(e, RAX, r); stx(e, RAX, Rd);
        } else {
            uint64_t mask = ~(0xffffull << (hw * 16));
            mov_rm(e, sf, RAX, MX(Rd));
            if (sf) {
                and_const(e, 1, RAX, mask, RCX);
                if (imm) { if ((int64_t)imm == (int32_t)imm) alu_ri(e, 1, A_OR, RAX, (int32_t)imm); else { mov_ri(e, RCX, imm); alu_rr(e, 1, A_OR, RAX, RCX); } }
            } else {
                and_const(e, 0, RAX, mask, RCX);
                if ((uint32_t)imm) alu_ri(e, 0, A_OR, RAX, (int32_t)(uint32_t)imm);
            }
            stx(e, RAX, Rd);
        }
        return 0;
    }
    case 6: { // bitfield
        int opc = BITS(in, 30, 29), N = BIT(in, 22), immr = BITS(in, 21, 16), imms = BITS(in, 15, 10);
        int M = sf ? 64 : 32;
        uint64_t mm = sf ? ~0ull : 0xffffffffull;
        if (opc == 3 || N != sf || immr >= M || imms >= M) return -1;
        uint64_t wmask, tmask;
        if (!a64_decode_bitmasks(N, imms, immr, 0, M, &wmask, &tmask)) return -1;
        if (Rd == 31) return 0;
        ldx(e, sf, RAX, Rn);
        uint64_t K = wmask & tmask & mm;
        if (opc == 2) {                                   // UBFM
            if (imms == M - 1) sh_ri(e, sf, S_SHR, RAX, immr);
            else if (imms + 1 == immr) sh_ri(e, sf, S_SHL, RAX, M - 1 - imms);
            else { sh_ri(e, sf, S_ROR, RAX, immr); and_const(e, sf, RAX, K, RDX); }
        } else if (opc == 0) {                            // SBFM
            if (imms == M - 1) sh_ri(e, sf, S_SAR, RAX, immr);
            else if (immr == 0 && imms == 7) movsx_rr8(e, sf, RAX, RAX);
            else if (immr == 0 && imms == 15) movsx_rr16(e, sf, RAX, RAX);
            else if (immr == 0 && imms == 31) movsxd_rr(e, RAX, RAX);
            else {
                mov_rr(e, sf, RCX, RAX);
                sh_ri(e, sf, S_ROR, RCX, immr); and_const(e, sf, RCX, K, RDX);
                sh_ri(e, sf, S_SHL, RAX, M - 1 - imms); sh_ri(e, sf, S_SAR, RAX, M - 1);
                and_const(e, sf, RAX, ~tmask & mm, RDX);
                alu_rr(e, sf, A_OR, RAX, RCX);
            }
        } else {                                          // BFM
            sh_ri(e, sf, S_ROR, RAX, immr); and_const(e, sf, RAX, K, RDX);
            mov_rm(e, sf, RCX, MX(Rd)); and_const(e, sf, RCX, ~K & mm, RDX);
            alu_rr(e, sf, A_OR, RAX, RCX);
        }
        stx(e, RAX, Rd);
        return 0;
    }
    case 7: { // EXTR
        int Rm = BITS(in, 20, 16), lsb = BITS(in, 15, 10);
        if (!sf && lsb >= 32) return -1;
        if (Rd == 31) return 0;
        ldx(e, sf, RAX, Rm);
        if (lsb) { ldx(e, sf, RCX, Rn); shrd_rri(e, sf, RAX, RCX, lsb); }
        stx(e, RAX, Rd);
        return 0;
    }
    }
    return -1;
}

static int tr_branch(Em *e, int hf_in, uint32_t in, uint64_t pc) {
    uint32_t top6 = in >> 26;
    if (top6 == 0x05 || top6 == 0x25) {                                   // B, BL
        uint64_t t = pc + sext(BITS(in, 25, 0) << 2, 28);
        if (top6 == 0x25) { mov_ri(e, RAX, pc + 4); mov_mr(e, 1, MX(30), RAX); }
        exit_direct(e, t);
        return 1;
    }
    if ((in >> 24) == 0x54 && !BIT(in, 4)) {                              // B.cond
        uint64_t t = pc + sext(BITS(in, 23, 5) << 2, 21);
        int cc = cond_cc(e, hf_in, in & 15);
        if (cc == CC_ALWAYS) { exit_direct(e, t); return 1; }
        jcc_exit(e, cc, t);
        exit_direct(e, pc + 4);
        return 1;
    }
    if (BITS(in, 30, 25) == 0x1a || BITS(in, 30, 25) == 0x1b) {           // CBZ/CBNZ, TBZ/TBNZ
        int nz = BIT(in, 24), Rt = BITS(in, 4, 0), tb = BITS(in, 30, 25) == 0x1b;
        uint64_t t = tb ? pc + sext(BITS(in, 18, 5) << 2, 16) : pc + sext(BITS(in, 23, 5) << 2, 21);
        if (Rt == 31) { exit_direct(e, nz ? pc + 4 : t); return 1; }
        if (tb) {
            int bit = (BIT(in, 31) << 5) | BITS(in, 23, 19);
            test_m8i(e, MC(OFF_X(Rt) + bit / 8), (uint8_t)(1u << (bit & 7)));
        } else alu_mi(e, BIT(in, 31), A_CMP, MX(Rt), 0);
        jcc_exit(e, nz ? CC_NE : CC_E, t);
        exit_direct(e, pc + 4);
        return 1;
    }
    uint32_t bk = in & 0xfffffc1f;
    if (bk == 0xd61f0000 || bk == 0xd63f0000 || bk == 0xd65f0000) {      // BR, BLR, RET
        ldx(e, 1, RAX, BITS(in, 9, 5));
        if (bk == 0xd63f0000) { mov_ri(e, RCX, pc + 4); mov_mr(e, 1, MX(30), RCX); }
        exit_indirect(e);
        return 1;
    }
    if ((in >> 22) == 0x354) {                                            // system
        if ((in & 0xfffff01f) == 0xd503201f) return 0;                    // NOP and other hints
        if ((in & 0xfffff09f) == 0xd503309f) {                            // DSB/DMB/ISB/SB
            // x86 already keeps loads and stores in order (TSO) except store->load, so only the
            // DMB/DSB forms that order all accesses need a fence; ISB and SB need nothing here.
            int op2 = BITS(in, 7, 5), crm = BITS(in, 11, 8);
            if ((op2 == 4 || op2 == 5) && (crm & 3) == 3) full_fence(e);
            return 0;
        }
        return -1;                                                        // cannot change pc
    }
    return -2;                                                            // BRK, HLT, SVC, PAC branches, ...
}

static int tr_dpreg(Em *e, int hf_in, int *hf, uint32_t in) {
    int sf = BIT(in, 31), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    if (!BIT(in, 28)) {
        if (!BIT(in, 24)) { // logical (shifted register)
            int opc = BITS(in, 30, 29), N = BIT(in, 21), type = BITS(in, 23, 22), amt = BITS(in, 15, 10) & (sf ? 63 : 31);
            if (Rd == 31 && opc != 3) return 0;
            ldx(e, sf, RCX, Rm); sh_type(e, sf, type, RCX, amt);
            if (N) not_r(e, sf, RCX);
            if (Rn == 31 && opc != 3) {
                if (opc == 0) mov_ri(e, RCX, 0);
                stx(e, RCX, Rd);
                return 0;
            }
            ldx(e, sf, RAX, Rn);
            alu_rr(e, sf, opc == 1 ? A_OR : opc == 2 ? A_XOR : A_AND, RAX, RCX);
            if (opc == 3) { store_flags(e, 0); *hf = HF_ADD; }
            stx(e, RAX, Rd);
            return 0;
        }
        int op = BIT(in, 30), S = BIT(in, 29);
        if (!BIT(in, 21)) { // add/sub (shifted register)
            int type = BITS(in, 23, 22), amt = BITS(in, 15, 10) & (sf ? 63 : 31);
            if (Rd == 31 && !S) return 0;
            ldx(e, sf, RCX, Rm); sh_type(e, sf, type, RCX, amt);
            ldx(e, sf, RAX, Rn);
            alu_rr(e, sf, op ? A_SUB : A_ADD, RAX, RCX);
            if (S) { store_flags(e, op); *hf = op ? HF_SUB : HF_ADD; }
            stx(e, RAX, Rd);
            return 0;
        }
        // add/sub (extended register)
        int opt = BITS(in, 15, 13), sh = BITS(in, 12, 10);
        ld_ext(e, RCX, Rm, opt); sh_ri(e, 1, S_SHL, RCX, sh);
        ldxsp(e, sf, RAX, Rn);
        alu_rr(e, sf, op ? A_SUB : A_ADD, RAX, RCX);
        if (S) { store_flags(e, op); stx(e, RAX, Rd); *hf = op ? HF_SUB : HF_ADD; }
        else stxsp(e, RAX, Rd);
        return 0;
    }
    int op2 = BITS(in, 24, 21);
    if (op2 == 0) { // ADC/SBC (RMIF, SETF and other forms with bits 15:10 set go to the interpreter)
        if (BITS(in, 15, 10)) return -1;
        int op = BIT(in, 30), S = BIT(in, 29);
        if (Rd == 31 && !S) return 0;
        ldx(e, sf, RAX, Rn); ldx(e, sf, RDX, Rm);
        if (!op) { mov_r8m(e, R11, MC(OFF_C)); alu_r8i(e, A_ADD, R11, 0xff); alu_rr(e, sf, A_ADC, RAX, RDX); }   // CF = C
        else { alu_m8i(e, A_CMP, MC(OFF_C), 1); alu_rr(e, sf, A_SBB, RAX, RDX); }                               // CF = !C
        if (S) { store_flags(e, op); *hf = op ? HF_SUB : HF_ADD; }
        stx(e, RAX, Rd);
        return 0;
    }
    if (op2 == 2) { // CCMN/CCMP
        int op = BIT(in, 30), cond = BITS(in, 15, 12), imm = BIT(in, 11);
        ldx(e, sf, RAX, Rn);
        if (!imm) ldx(e, sf, RCX, Rm);
        int cc = cond_cc(e, hf_in, cond);
        uint8_t *jf = cc == CC_ALWAYS ? NULL : jcc32(e, cc ^ 1);
        if (imm) alu_ri(e, sf, op ? A_CMP : A_ADD, RAX, Rm);
        else alu_rr(e, sf, op ? A_CMP : A_ADD, RAX, RCX);
        store_flags(e, op);
        if (jf) {
            uint8_t *jd = jmp32(e);
            patch(jf, e->p);
            set_flags_imm(e, in & 15);
            patch(jd, e->p);
        } else *hf = op ? HF_SUB : HF_ADD;
        return 0;
    }
    if (op2 == 4) { // CSEL, CSINC, CSINV, CSNEG
        int op = BIT(in, 30), o2 = BITS(in, 11, 10), cond = BITS(in, 15, 12);
        if (Rd == 31) return 0;
        ldx(e, sf, RAX, Rn);
        if ((cond >> 1) != 7) {
            ldx(e, sf, RCX, Rm);
            if (op) not_r(e, sf, RCX);
            if (o2 & 1) lea(e, sf, RCX, MB(RCX, 1));
            int cc = cond_cc(e, hf_in, cond);
            cmov_rr(e, sf, cc ^ 1, RAX, RCX);
        }
        stx(e, RAX, Rd);
        return 0;
    }
    if (op2 == 6) {
        int opc = BITS(in, 15, 10);
        if (BIT(in, 30)) { // 1-source
            if (sf && Rm == 1 && (opc <= 7 || (opc <= 17 && Rn == 31))) return 0;   // PAC/AUT/XPAC: no keys
            if (Rm != 0) return -1;
            if (opc == 2) {
                if (Rd == 31) return 0;
                ldx(e, sf, RAX, Rn); bswap_r(e, sf, RAX);
                if (sf) sh_ri(e, 1, S_ROR, RAX, 32);       // REV32: bytes reversed within each word
            } else if (opc == 3 && sf) {
                if (Rd == 31) return 0;
                ldx(e, 1, RAX, Rn); bswap_r(e, 1, RAX);
            } else if (opc == 4 && g_has_lzcnt) {
                if (Rd == 31) return 0;
                ldx(e, sf, RCX, Rn); lzcnt_rr(e, sf, RAX, RCX);
            } else return -1;                               // RBIT, REV16, CLS, ...
            stx(e, RAX, Rd);
            return 0;
        }
        // 2-source
        if (opc == 2 || opc == 3) {
            if (Rd == 31) return 0;
            ldx(e, sf, RCX, Rm);
            if (opc == 2) {                                 // UDIV: x / 0 = 0
                test_rr(e, sf, RCX, RCX); uint8_t *jz = jcc32(e, CC_E);
                ldx(e, sf, RAX, Rn); alu_rr(e, 0, A_XOR, RDX, RDX); f7_r(e, sf, 6, RCX);
                uint8_t *jd = jmp32(e);
                patch(jz, e->p); mov_ri(e, RAX, 0);
                patch(jd, e->p);
            } else {                                        // SDIV: x / 0 = 0, INT_MIN / -1 = INT_MIN
                ldx(e, sf, RAX, Rn);
                test_rr(e, sf, RCX, RCX); uint8_t *jz = jcc32(e, CC_E);
                alu_ri(e, sf, A_CMP, RCX, -1); uint8_t *jn = jcc32(e, CC_E);
                cqo(e, sf); f7_r(e, sf, 7, RCX);
                uint8_t *jd1 = jmp32(e);
                patch(jn, e->p); neg_r(e, sf, RAX);
                uint8_t *jd2 = jmp32(e);
                patch(jz, e->p); mov_ri(e, RAX, 0);
                patch(jd1, e->p); patch(jd2, e->p);
            }
            stx(e, RAX, Rd);
            return 0;
        }
        if (opc >= 8 && opc <= 11) {                        // LSLV LSRV ASRV RORV
            if (Rd == 31) return 0;
            static const int ops[4] = { S_SHL, S_SHR, S_SAR, S_ROR };
            ldx(e, sf, RCX, Rm); ldx(e, sf, RAX, Rn);
            sh_rcl(e, sf, ops[opc - 8], RAX);
            stx(e, RAX, Rd);
            return 0;
        }
        return -1;                                          // CRC32 and unallocated
    }
    if (op2 & 8) { // 3-source
        int op31 = BITS(in, 23, 21), o0 = BIT(in, 15), Ra = BITS(in, 14, 10);
        if (op31 != 0 && op31 != 1 && op31 != 5 && op31 != 2 && op31 != 6) return -1;
        if (Rd == 31) return 0;
        if (op31 == 2 || op31 == 6) {                       // SMULH, UMULH
            ldx(e, 1, RAX, Rn); ldx(e, 1, RCX, Rm);
            f7_r(e, 1, op31 == 2 ? 5 : 4, RCX);
            stx(e, RDX, Rd);
            return 0;
        }
        int w = op31 == 0 ? sf : 1;
        if (op31 == 0) { ldx(e, sf, RAX, Rn); ldx(e, sf, RCX, Rm); }
        else if (op31 == 1) {                               // SMADDL/SMSUBL
            if (Rn == 31) mov_ri(e, RAX, 0); else movsxd(e, RAX, MX(Rn));
            if (Rm == 31) mov_ri(e, RCX, 0); else movsxd(e, RCX, MX(Rm));
        } else { ldx(e, 0, RAX, Rn); ldx(e, 0, RCX, Rm); }  // UMADDL/UMSUBL
        imul_rr(e, w, RAX, RCX);
        if (Ra != 31) {
            if (o0) { ldx(e, w, RDX, Ra); alu_rr(e, w, A_SUB, RDX, RAX); mov_rr(e, 1, RAX, RDX); }
            else alu_rm(e, w, A_ADD, RAX, MX(Ra));
        } else if (o0) neg_r(e, w, RAX);
        stx(e, RAX, Rd);
        return 0;
    }
    return -1;
}

static int tr_ldst(Em *e, uint32_t in, uint64_t pc) {
    int V = BIT(in, 26);
    if ((in & 0x3f000000) == 0x08000000) {                                // exclusives, LDAR/STLR, CAS
        int size = BITS(in, 31, 30), o2 = BIT(in, 23), L = BIT(in, 22), o1 = BIT(in, 21);
        int Rs = BITS(in, 20, 16), Rn = BITS(in, 9, 5), Rt = BITS(in, 4, 0), bytes = 1 << size;
        if (o2 && !o1) {            // LDAR/STLR family: TSO loads are acquire; a locked xchg is a full barrier
            ldxsp(e, 1, RCX, Rn);
            if (L) { ld_zx(e, RAX, MB(RCX, 0), bytes); stx(e, RAX, Rt); }
            else { ldx(e, 1, RAX, Rt); sized_rm(e, 0, 0x86, 0x87, RAX, MB(RCX, 0), bytes); }
            return 0;
        }
        if (o2 && o1) {             // CAS{A,L,AL}{B,H,,}: Rs = old value
            ldxsp(e, 1, RCX, Rn);
            ldx(e, 1, RAX, Rs); zx_r(e, RAX, bytes);
            ldx(e, 1, RDX, Rt);
            sized_rm(e, 1, 0x0FB0, 0x0FB1, RDX, MB(RCX, 0), bytes);
            stx(e, RAX, Rs);
            return 0;
        }
        return -1;                  // LDXR/STXR, LDXP/STXP, CASP: the interpreter (exclusive monitor)
    }
    if (V && (in & 0xbe000000) == 0x0c000000) return -1;                  // SIMD structure loads/stores
    int op = BITS(in, 29, 27), Rt = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    if (op == 3 && BITS(in, 25, 24) == 0) {                               // load literal
        if (V) return -1;
        int opc = BITS(in, 31, 30);
        if (opc == 3) return 0;                                           // PRFM
        mov_ri(e, RCX, pc + sext(BITS(in, 23, 5) << 2, 21));
        if (opc == 0) mov_rm(e, 0, RAX, MB(RCX, 0));
        else if (opc == 1) mov_rm(e, 1, RAX, MB(RCX, 0));
        else movsxd(e, RAX, MB(RCX, 0));
        stx(e, RAX, Rt);
        return 0;
    }
    if (op == 3 && BITS(in, 25, 24) == 1 && !V && !BIT(in, 21) && BITS(in, 11, 10) == 0) return -1;   // RCpc
    if (op == 5) {                                                        // load/store pair
        int opc = BITS(in, 31, 30), mode = BITS(in, 24, 23), L = BIT(in, 22), Rt2 = BITS(in, 14, 10);
        if (V && opc == 3) return -1;
        int scale = V ? 2 + opc : 2 + (opc >> 1), bytes = 1 << scale;
        int32_t off = (int32_t)((int64_t)sext(BITS(in, 21, 15), 7) * bytes);
        int32_t d = mode == 1 ? 0 : off;
        ldxsp(e, 1, RCX, Rn);
        if (!V) {
            if (L) {
                if (opc == 1) { ld_sx64(e, RAX, MB(RCX, d), 4); ld_sx64(e, RDX, MB(RCX, d + bytes), 4); }
                else { ld_zx(e, RAX, MB(RCX, d), bytes); ld_zx(e, RDX, MB(RCX, d + bytes), bytes); }
                stx(e, RAX, Rt); stx(e, RDX, Rt2);
            } else {
                ldx(e, 1, RAX, Rt); st_n(e, MB(RCX, d), RAX, bytes);
                ldx(e, 1, RDX, Rt2); st_n(e, MB(RCX, d + bytes), RDX, bytes);
            }
        } else {
            if (L) { vld(e, 0, MB(RCX, d), bytes); vld(e, 1, MB(RCX, d + bytes), bytes); vset(e, Rt, 0); vset(e, Rt2, 1); }
            else { vst(e, MB(RCX, d), Rt, bytes); vst(e, MB(RCX, d + bytes), Rt2, bytes); }
        }
        if (mode == 1 || mode == 3) { lea(e, 1, RCX, MB(RCX, off)); stxsp(e, RCX, Rn); }
        return 0;
    }
    if (op == 7) {                                                        // load/store register
        int size = BITS(in, 31, 30), opc = BITS(in, 23, 22);
        int scale = (V && size == 0 && (opc & 2)) ? 4 : size, bytes = 1 << scale;
        if (!V && size == 3 && opc == 3) return -1;
        Mem m; int wb = 0; int32_t wbimm = 0;
        if (BIT(in, 24)) { ldxsp(e, 1, RCX, Rn); m = MB(RCX, (int32_t)(BITS(in, 21, 10) << scale)); }
        else if (!BIT(in, 21)) {
            int32_t imm = (int32_t)sext(BITS(in, 20, 12), 9);
            int mode = BITS(in, 11, 10);
            ldxsp(e, 1, RCX, Rn);
            if (mode == 1) { m = MB(RCX, 0); wb = 1; wbimm = imm; }
            else if (mode == 3) { m = MB(RCX, imm); wb = 1; wbimm = imm; }
            else m = MB(RCX, imm);
        } else if (BITS(in, 11, 10) == 2) {
            int sh = BIT(in, 12) ? scale : 0;
            ldxsp(e, 1, RCX, Rn);
            ld_ext(e, RDX, BITS(in, 20, 16), BITS(in, 15, 13));
            if (sh > 3) { sh_ri(e, 1, S_SHL, RDX, sh); sh = 0; }
            m = MBI(RCX, RDX, sh, 0);
        } else if (BITS(in, 11, 10) == 0 && !V) {                         // LSE atomics
            int o3 = BIT(in, 15), aop = BITS(in, 14, 12), Rs = BITS(in, 20, 16), rop = o3 ? (aop == 4 ? -1 : 8) : aop;
            if (rop > 3 && rop != 8 && rop != -1) return -1;              // LDSMAX/LDSMIN/LDUMAX/LDUMIN
            ldxsp(e, 1, RCX, Rn);
            Mem a = MB(RCX, 0);
            if (rop == -1) ld_zx(e, RAX, a, bytes);                       // LDAPR
            else if (rop == 0 || rop == 8) {                              // LDADD (lock xadd), SWP (xchg)
                ldx(e, 1, RAX, Rs);
                if (rop == 0) sized_rm(e, 1, 0x0FC0, 0x0FC1, RAX, a, bytes);
                else sized_rm(e, 0, 0x86, 0x87, RAX, a, bytes);
                zx_r(e, RAX, bytes);
            } else {                                                      // LDCLR LDEOR LDSET: cmpxchg loop
                ldx(e, 1, RSI, Rs);
                if (rop == 1) not_r(e, 1, RSI);
                ld_zx(e, RAX, a, bytes);
                uint8_t *loop = e->p;
                mov_rr(e, 1, RDX, RAX);
                alu_rr(e, 1, rop == 2 ? A_XOR : rop == 1 ? A_AND : A_OR, RDX, RSI);
                sized_rm(e, 1, 0x0FB0, 0x0FB1, RDX, a, bytes);
                jcc_to(e, CC_NE, loop);
            }
            stx(e, RAX, Rt);
            return 0;
        } else return -1;                                                 // LDRAA/LDRAB, unallocated
        if (!V) {
            if (opc == 0) { ldx(e, 1, RAX, Rt); st_n(e, m, RAX, bytes); }
            else if (opc == 1) { ld_zx(e, RAX, m, bytes); stx(e, RAX, Rt); }
            else if (size == 3 && opc == 2) { /* PRFM */ }
            else if (opc == 2) { ld_sx64(e, RAX, m, bytes); stx(e, RAX, Rt); }
            else { ld_sx32(e, RAX, m, bytes); stx(e, RAX, Rt); }
        } else {
            if (opc & 1) { vld(e, 0, m, bytes); vset(e, Rt, 0); }
            else vst(e, m, Rt, bytes);
        }
        if (wb) { lea(e, 1, RCX, MB(RCX, wbimm)); stxsp(e, RCX, Rn); }
        return 0;
    }
    return -1;
}

// ================================================================ FP / SIMD
// Native SSE code for the common FP instructions, under the same rule as simd.c's fp_fast: with
// FPCR.FZ clear and round-to-nearest (so the host MXCSR is in its default state), an add, subtract,
// multiply, divide, square root, fused multiply-add, conversion or compare whose inputs are not
// NaN, and whose result is neither NaN nor +-min normal (where Arm and x86 tininess differ), gives
// exactly the Arm result, and raises the same host exception flags (FPSR is folded from them
// lazily). Anything else runs a64_exec_fp on that instruction (the inline slow path), which redoes
// it from the unchanged inputs; flags the native attempt raised are raised again there (sticky).
//
// The condition (FPCR has neither FZ nor a rounding mode set, and the host MXCSR is in its default
// state: round to nearest, no FTZ/DAZ) is checked once per run of native FP instructions (g_fpg):
// only helpers that are not FP arithmetic (a64_exec_one: MSR FPCR, system instructions) can change
// it (a signal handler's MXCSR changes are undone by sigreturn). If it fails,
// the instruction runs in the helper and the block is left for the interpreter (jit_run sees 1),
// so code running with a non-default FPCR is interpreted.
// Bit moves (FMOV, FABS, FNEG, FCSEL, FMOV immediate, moves to and from general registers) need
// neither check.
static int g_fpg, g_has_fma;
static uint8_t *g_kpool;   // 16-byte constants: abs mask .2d, min normal .2d, abs mask .4s, min normal .4s
enum { K_ABSD = 0, K_MND = 16, K_ABSS = 32, K_MNS = 48 };
enum { X0, X1, X2, X3, X4 };
// SSE op xmm(reg), xmm(rm) / memory; pfx: 0, 0x66, 0xF2, 0xF3
static void sse_rr(Em *e, int pfx, uint32_t o, int x, int y) { op_r(e, pfx, 0, o, x, y, 0); }
static void sse_rm(Em *e, int pfx, uint32_t o, int x, Mem m) { op_m(e, pfx, 0, o, x, m, 0); }
static void sse_rip(Em *e, int pfx, uint32_t o, int x, const void *t) {
    if (pfx) B(e, (uint8_t)pfx);
    rex(e, 0, x, 0, 0, 0); opc(e, o); B(e, (uint8_t)(0x05 | ((x & 7) << 3)));
    D(e, (uint32_t)(int32_t)((const uint8_t *)t - (e->p + 4)));
}
// VEX.128.66.0F38 op xmm0, xmm1, xmm2 (the FMA3 forms; w: double)
static void vex_fma(Em *e, int w, uint8_t o) { B(e, 0xC4); B(e, 0xE2); B(e, w ? 0xF1 : 0x71); B(e, o); B(e, 0xC2); }
static void fp_guard(Em *e, uint32_t in, uint64_t pc) {
    if (g_fpg) return;
    op_m(e, 0, 0, 0xF7, 0, MC(OFF_FPCR), 0); D(e, A64_FPCR_HOST);          // test dword [fpcr], FZ|RMode
    uint8_t *j1 = jcc32(e, CC_NE);
    op_m(e, 0, 0, 0x0FAE, 3, MB(RSP, 0), 0);                               // stmxcsr [rsp] (our slot, see jit_init)
    op_m(e, 0, 0, 0xF7, 0, MB(RSP, 0), 0); D(e, 0xE040);                   // RC, FTZ, DAZ all clear?
    uint8_t *ok = jcc32(e, CC_E);
    patch(j1, e->p);
    emit_helper(e, (void *)a64_exec_fp, in, pc);
    mov_ri(e, RAX, pc + 4); mov_mr(e, 1, MC(OFF_PC), RAX);
    mov_ri(e, RAX, 1); jmp_to(e, g_exit_link);                             // 1: interpret on
    patch(ok, e->p);
    g_fpg = 1;
}
// pending jumps to the inline slow path of the current instruction
static uint8_t *g_slow[16]; static int g_nslow;
static void to_slow(Em *e, int cc) { g_slow[g_nslow++] = jcc32(e, cc); }
static void nan_in(Em *e, int dbl, int x) { sse_rr(e, dbl ? 0x66 : 0, 0x0F2E, x, x); to_slow(e, CC_P); }   // ucomis x, x
// xmm0 holds a scalar result: not NaN and not +-min normal (else the slow path)
static void res_check_s(Em *e, int dbl) {
    nan_in(e, dbl, X0);
    if (dbl) { op_r(e, 0x66, 1, 0x0F7E, X0, RAX, 0); lea(e, 1, RCX, MBI(RAX, RAX, 0, 0)); mov_ri(e, R11, 0x0020000000000000ull); alu_rr(e, 1, A_CMP, RCX, R11); }
    else { op_r(e, 0x66, 0, 0x0F7E, X0, RAX, 0); lea(e, 0, RCX, MBI(RAX, RAX, 0, 0)); alu_ri(e, 0, A_CMP, RCX, 0x01000000); }
    to_slow(e, CC_E);
}
// xmm0 holds a vector result: no lane NaN or +-min normal
static void res_check_v(Em *e, int dbl) {
    int p = dbl ? 0x66 : 0;
    sse_rr(e, 0, 0x0F28, X3, X0); sse_rr(e, p, 0x0FC2, X3, X3); B(e, 3);          // cmpunord x3, x3
    sse_rr(e, 0, 0x0F28, X4, X0); sse_rip(e, p, 0x0F54, X4, g_kpool + (dbl ? K_ABSD : K_ABSS));
    if (dbl) sse_rip(e, 0x66, 0x0F3829, X4, g_kpool + K_MND); else sse_rip(e, 0x66, 0x0F76, X4, g_kpool + K_MNS);
    sse_rr(e, 0, 0x0F56, X3, X4);                                                // orps
    op_r(e, p, 0, 0x0F50, RAX, X3, 0); test_rr(e, 0, RAX, RAX); to_slow(e, CC_NE); // movmsk
}
// inputs x and y (vectors): no lane NaN
static void nan_in_v(Em *e, int dbl, int x, int y) {
    int p = dbl ? 0x66 : 0;
    sse_rr(e, 0, 0x0F28, X3, x); sse_rr(e, p, 0x0FC2, X3, y); B(e, 3);
    op_r(e, p, 0, 0x0F50, RAX, X3, 0); test_rr(e, 0, RAX, RAX); to_slow(e, CC_NE);
}
static void ld_s(Em *e, int dbl, int x, int r) { if (dbl) movq_xm(e, x, MC(OFF_VR(r))); else movd_xm(e, x, MC(OFF_VR(r))); }
// finish an instruction that has a slow path: done -> skip it; the slow path runs the helper
static void slow_tail(Em *e, uint32_t in, uint64_t pc) {
    uint8_t *jd = jmp32(e);
    for (int i = 0; i < g_nslow; i++) patch(g_slow[i], e->p);
    g_nslow = 0;
    emit_helper(e, (void *)a64_exec_fp, in, pc);
    patch(jd, e->p);
}
static uint64_t fp_imm(int dbl, int imm8) {   // VFPExpandImm
    uint64_t s = imm8 >> 7, b6 = (imm8 >> 6) & 1, lo = imm8 & 0x3f;
    if (dbl) return s << 63 | (uint64_t)(!b6) << 62 | (b6 ? 0xffull : 0) << 54 | lo << 48;
    return s << 31 | (uint64_t)(!b6) << 30 | (b6 ? 0x1full : 0) << 25 | lo << 19;
}
// vector operand: 128 bits, or the low 64 (upper lanes zero) for Q = 0
static void vldq(Em *e, int Q, int x, int r) { if (Q) movups_xm(e, x, MC(OFF_VR(r))); else movq_xm(e, x, MC(OFF_VR(r))); }
// Vd = xmm0 (Q = 0: the upper 64 bits cleared)
static void vstq(Em *e, int Q, int r) { if (!Q) sse_rr(e, 0xF3, 0x0F7E, X0, X0); movups_mx(e, MC(OFF_VR(r)), X0); }
static int cc_host(int hf, int cond);
// Returns 0 if it translated the instruction, -1 for the helper (nothing emitted).
static int tr_fp(Em *e, int hf_in, int *hf, uint32_t in, uint64_t pc) {
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16), dbl = BIT(in, 22);
    int sp = dbl ? 0xF2 : 0xF3;                                    // scalar prefix
    g_nslow = 0;
    if ((in & 0xffa00c00) == 0x1e200800 && BITS(in, 15, 12) <= 3) {          // FMUL FDIV FADD FSUB (scalar)
        static const uint8_t ops[4] = { 0x59, 0x5E, 0x58, 0x5C };
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Rn); ld_s(e, dbl, X1, Rm);
        nan_in(e, dbl, X0); nan_in(e, dbl, X1);
        sse_rr(e, sp, 0x0F00 | ops[BITS(in, 15, 12)], X0, X1);
        res_check_s(e, dbl);
        movups_mx(e, MC(OFF_VR(Rd)), X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xff800000) == 0x1f000000 && g_has_fma) {                     // FMADD FMSUB FNMADD FNMSUB
        static const uint8_t ops[4] = { 0xB9, 0xBD, 0xBF, 0xBB };            // [o1][o0]: a+nm, a-nm, -a-nm, nm-a
        int o1 = BIT(in, 21), o0 = BIT(in, 15), Ra = BITS(in, 14, 10);
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Ra); ld_s(e, dbl, X1, Rn); ld_s(e, dbl, X2, Rm);
        nan_in(e, dbl, X0); nan_in(e, dbl, X1); nan_in(e, dbl, X2);
        vex_fma(e, dbl, ops[o1 * 2 + o0]);
        res_check_s(e, dbl);
        movups_mx(e, MC(OFF_VR(Rd)), X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xffbffc00) == 0x1e21c000) {                                   // FSQRT
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Rn);
        nan_in(e, dbl, X0);
        sse_rr(e, sp, 0x0F51, X0, X0);
        nan_in(e, dbl, X0);                    // negative input (the result cannot be +-min normal)
        movups_mx(e, MC(OFF_VR(Rd)), X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xffa0fc07) == 0x1e202000) {                                   // FCMP FCMPE
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Rn);
        if (BIT(in, 3)) sse_rr(e, 0, 0x0F57, X1, X1); else ld_s(e, dbl, X1, Rm);
        nan_in(e, dbl, X0); nan_in(e, dbl, X1);
        sse_rr(e, dbl ? 0x66 : 0, 0x0F2E, X0, X1);                          // CF: less, ZF: equal
        setcc_m(e, CC_B, MC(OFF_N)); setcc_m(e, CC_E, MC(OFF_Z)); setcc_m(e, CC_AE, MC(OFF_C)); mov_m8i(e, MC(OFF_V), 0);
        uint8_t *jd = jmp32(e);
        for (int i = 0; i < g_nslow; i++) patch(g_slow[i], e->p);
        g_nslow = 0;
        emit_helper(e, (void *)a64_exec_fp, in, pc);
        exit_direct(e, pc + 4);   // the slow path leaves the block: what follows may use the host flags
        patch(jd, e->p);
        return 0;
    }
    if ((in & 0x7fbefc00) == 0x1e220000) {                                   // SCVTF UCVTF (integer)
        int sf = BIT(in, 31), U = BIT(in, 16);
        fp_guard(e, in, pc);
        if (Rn == 31) mov_ri(e, RAX, 0);
        else if (sf) mov_rm(e, 1, RAX, MX(Rn));
        else if (U) mov_rm(e, 0, RAX, MX(Rn));
        else movsxd(e, RAX, MX(Rn));
        if (sf && U) { test_rr(e, 1, RAX, RAX); to_slow(e, CC_S); }
        sse_rr(e, 0, 0x0F57, X0, X0);
        op_r(e, sp, 1, 0x0F2A, X0, RAX, 0);                                   // cvtsi2sd/ss xmm0, rax
        movups_mx(e, MC(OFF_VR(Rd)), X0);
        if (g_nslow) slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0x7fbffc00) == 0x1e380000) {                                   // FCVTZS (integer)
        int sf = BIT(in, 31);
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Rn);
        op_r(e, sp, sf, 0x0F2C, RAX, X0, 0);                                  // cvtt -> rax (NaN, overflow: INT_MIN)
        if (sf) { mov_ri(e, R11, 1ull << 63); alu_rr(e, 1, A_CMP, RAX, R11); } else alu_ri(e, 0, A_CMP, RAX, (int32_t)0x80000000u);
        to_slow(e, CC_E);
        stx(e, RAX, Rd);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xfffffc00) == 0x1e22c000 || (in & 0xfffffc00) == 0x1e624000) { // FCVT d<-s, s<-d
        int todbl = !dbl;
        fp_guard(e, in, pc);
        ld_s(e, dbl, X1, Rn);
        nan_in(e, dbl, X1);
        sse_rr(e, 0, 0x0F57, X0, X0);
        sse_rr(e, dbl ? 0xF2 : 0xF3, 0x0F5A, X0, X1);
        if (!todbl) res_check_s(e, 0);
        movups_mx(e, MC(OFF_VR(Rd)), X0);
        slow_tail(e, in, pc);
        return 0;
    }
    // ---- bit moves: no FPCR dependence, no slow path
    if ((in & 0xffbffc00) == 0x1e204000 || (in & 0xffbffc00) == 0x1e20c000 || (in & 0xffbffc00) == 0x1e214000) { // FMOV FABS FNEG
        int op = BITS(in, 16, 15);
        mov_rm(e, dbl, RAX, MC(OFF_VR(Rn)));
        if (op == 1) { if (dbl) { lea(e, 1, RAX, MBI(RAX, RAX, 0, 0)); sh_ri(e, 1, S_SHR, RAX, 1); } else alu_ri(e, 0, A_AND, RAX, 0x7fffffff); }
        else if (op == 2) { if (dbl) { mov_ri(e, RCX, 1ull << 63); alu_rr(e, 1, A_XOR, RAX, RCX); } else alu_ri(e, 0, A_XOR, RAX, (int32_t)0x80000000u); }
        mov_mr(e, 1, MC(OFF_VR(Rd)), RAX); alu_rr(e, 0, A_XOR, RAX, RAX); mov_mr(e, 1, MC(OFF_VR(Rd) + 8), RAX);
        return 0;
    }
    if ((in & 0xff201fe0) == 0x1e201000 && BIT(in, 23) == 0) {              // FMOV (scalar, immediate)
        mov_ri(e, RAX, fp_imm(dbl, BITS(in, 20, 13)));
        mov_mr(e, 1, MC(OFF_VR(Rd)), RAX); alu_rr(e, 0, A_XOR, RAX, RAX); mov_mr(e, 1, MC(OFF_VR(Rd) + 8), RAX);
        return 0;
    }
    if ((in & 0xffa00c00) == 0x1e200c00) {                                   // FCSEL
        int cond = BITS(in, 15, 12);
        mov_rm(e, dbl, RAX, MC(OFF_VR(Rn)));
        if ((cond >> 1) != 7) {
            mov_rm(e, dbl, RCX, MC(OFF_VR(Rm)));
            int cc = cc_host(hf_in, cond);
            if (cc < 0) cc = cc_mem(e, cond);
            cmov_rr(e, 1, cc ^ 1, RAX, RCX);
        }
        mov_mr(e, 1, MC(OFF_VR(Rd)), RAX); alu_rr(e, 0, A_XOR, RAX, RAX); mov_mr(e, 1, MC(OFF_VR(Rd) + 8), RAX);
        return 0;
    }
    {
        uint32_t k = in & 0xfffffc00;
        if (k == 0x1e260000 || k == 0x9e660000) {                           // FMOV Wd, Sn / Xd, Dn
            if (Rd != 31) { mov_rm(e, k >> 31, RAX, MC(OFF_VR(Rn))); stx(e, RAX, Rd); }
            return 0;
        }
        if (k == 0x1e270000 || k == 0x9e670000) {                           // FMOV Sd, Wn / Dd, Xn
            ldx(e, k >> 31, RAX, Rn);
            mov_mr(e, 1, MC(OFF_VR(Rd)), RAX); alu_rr(e, 0, A_XOR, RAX, RAX); mov_mr(e, 1, MC(OFF_VR(Rd) + 8), RAX);
            return 0;
        }
        if (k == 0x9eae0000) { if (Rd != 31) { mov_rm(e, 1, RAX, MC(OFF_VR(Rn) + 8)); stx(e, RAX, Rd); } return 0; }   // FMOV Xd, Vn.D[1]
        if (k == 0x9eaf0000) { ldx(e, 1, RAX, Rn); mov_mr(e, 1, MC(OFF_VR(Rd) + 8), RAX); return 0; }                 // FMOV Vd.D[1], Xn
    }
    int Q = BIT(in, 30), size = BITS(in, 23, 22), U = BIT(in, 29);
    if ((in & 0x9f200400) == 0x0e200400) {                                   // vector three same
        int key = (U << 6) | (BIT(in, 23) << 5) | BITS(in, 15, 11), p = dbl ? 0x66 : 0, op = 0;
        switch (key) {
        case 0x1a: op = 0x58; break; case 0x3a: op = 0x5C; break;
        case 0x5b: op = 0x59; break; case 0x5f: op = 0x5E; break;
        case 0x19: case 0x39: op = g_has_fma ? 1 : 0; break;
        }
        if (op && Q) {                                                      // FADD FSUB FMUL FDIV FMLA FMLS .4s .2d
            fp_guard(e, in, pc);
            if (key == 0x19 || key == 0x39) {                               // d = d +- n*m
                movups_xm(e, X0, MC(OFF_VR(Rd))); movups_xm(e, X1, MC(OFF_VR(Rn))); movups_xm(e, X2, MC(OFF_VR(Rm)));
                nan_in_v(e, dbl, X1, X2); nan_in_v(e, dbl, X0, X0);
                vex_fma(e, dbl, key == 0x19 ? 0xB8 : 0xBC);                  // vfmadd231p / vfnmadd231p
            } else {
                movups_xm(e, X0, MC(OFF_VR(Rn))); movups_xm(e, X1, MC(OFF_VR(Rm)));
                nan_in_v(e, dbl, X0, X1);
                sse_rr(e, p, 0x0F00 | (uint32_t)op, X0, X1);
            }
            res_check_v(e, dbl);
            movups_mx(e, MC(OFF_VR(Rd)), X0);
            slow_tail(e, in, pc);
            return 0;
        }
        if ((key == 0x1c || key == 0x5c || key == 0x7c) && (Q || !dbl)) {   // FCMEQ FCMGE FCMGT (register)
            fp_guard(e, in, pc);
            vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
            nan_in_v(e, dbl, X0, X1);
            if (key == 0x1c) { sse_rr(e, p, 0x0FC2, X0, X1); B(e, 0); }    // n == m
            else { sse_rr(e, p, 0x0FC2, X1, X0); B(e, key == 0x5c ? 2 : 1); sse_rr(e, 0, 0x0F28, X0, X1); }   // m <= n, m < n
            vstq(e, Q, Rd);
            slow_tail(e, in, pc);
            return 0;
        }
        int opc5 = BITS(in, 15, 11);
        if (opc5 == 0x03) {                                                 // AND BIC ORR ORN EOR BSL BIT BIF
            vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
            switch (U * 4 + size) {
            case 0: sse_rr(e, 0x66, 0x0FDB, X0, X1); break;                                     // n & m
            case 1: sse_rr(e, 0x66, 0x0FDF, X1, X0); sse_rr(e, 0, 0x0F28, X0, X1); break;      // n & ~m
            case 2: sse_rr(e, 0x66, 0x0FEB, X0, X1); break;                                     // n | m
            case 3: sse_rr(e, 0x66, 0x0F76, X2, X2); sse_rr(e, 0x66, 0x0FEF, X1, X2); sse_rr(e, 0x66, 0x0FEB, X0, X1); break;   // n | ~m
            case 4: sse_rr(e, 0x66, 0x0FEF, X0, X1); break;                                     // n ^ m
            case 5:                                                                              // BSL: m ^ ((m ^ n) & d)
                vldq(e, Q, X2, Rd); sse_rr(e, 0x66, 0x0FEF, X0, X1); sse_rr(e, 0x66, 0x0FDB, X0, X2); sse_rr(e, 0x66, 0x0FEF, X0, X1); break;
            case 6:                                                                              // BIT: d ^ ((d ^ n) & m)
                vldq(e, Q, X2, Rd); sse_rr(e, 0x66, 0x0FEF, X0, X2); sse_rr(e, 0x66, 0x0FDB, X0, X1); sse_rr(e, 0x66, 0x0FEF, X0, X2); break;
            default:                                                                             // BIF: d ^ ((d ^ n) & ~m)
                vldq(e, Q, X2, Rd); sse_rr(e, 0x66, 0x0FEF, X0, X2); sse_rr(e, 0x66, 0x0FDF, X1, X0); sse_rr(e, 0x66, 0x0FEF, X1, X2);
                sse_rr(e, 0, 0x0F28, X0, X1); break;
            }
            vstq(e, Q, Rd);
            return 0;
        }
        if ((opc5 == 0x10 || (opc5 == 0x11 && U)) && (size != 3 || Q)) {   // ADD SUB CMEQ
            static const uint32_t add[4] = { 0x0FFC, 0x0FFD, 0x0FFE, 0x0FD4 }, sub[4] = { 0x0FF8, 0x0FF9, 0x0FFA, 0x0FFB },
                                  eq[4] = { 0x0F74, 0x0F75, 0x0F76, 0x0F3829 };
            vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
            sse_rr(e, 0x66, opc5 == 0x11 ? eq[size] : U ? sub[size] : add[size], X0, X1);
            vstq(e, Q, Rd);
            return 0;
        }
        return -1;
    }
    if ((in & 0x9fbe0c00) == 0x0ea00800 && (Q || !dbl)) {                   // FP two-register misc
        int op5 = BITS(in, 16, 12), p = dbl ? 0x66 : 0;
        if (op5 == 0x0f) {                                                  // FABS FNEG: bit operations
            vldq(e, Q, X0, Rn);
            if (U) {                                                        // FNEG: x ^ ~absmask
                sse_rip(e, 0, 0x0F28, X1, g_kpool + (dbl ? K_ABSD : K_ABSS));
                sse_rr(e, 0x66, 0x0F76, X2, X2); sse_rr(e, 0x66, 0x0FEF, X1, X2); sse_rr(e, 0x66, 0x0FEF, X0, X1);
            } else sse_rip(e, 0, 0x0F54, X0, g_kpool + (dbl ? K_ABSD : K_ABSS));   // FABS: x & absmask
            vstq(e, Q, Rd);
            return 0;
        }
        if (op5 >= 0x0c && op5 <= 0x0e && !(U && op5 == 0x0e)) {           // FCMGT FCMEQ FCMLT FCMGE FCMLE #0
            fp_guard(e, in, pc);
            vldq(e, Q, X0, Rn);
            nan_in_v(e, dbl, X0, X0);
            sse_rr(e, 0, 0x0F57, X1, X1);
            int k = U * 4 + op5 - 0x0c;   // 0 GT 1 EQ 2 LT 4 GE 5 LE
            if (k == 0) { sse_rr(e, p, 0x0FC2, X1, X0); B(e, 1); sse_rr(e, 0, 0x0F28, X0, X1); }        // 0 < n
            else if (k == 1) { sse_rr(e, p, 0x0FC2, X0, X1); B(e, 0); }                               // n == 0
            else if (k == 2) { sse_rr(e, p, 0x0FC2, X0, X1); B(e, 1); }                               // n < 0
            else if (k == 4) { sse_rr(e, p, 0x0FC2, X1, X0); B(e, 2); sse_rr(e, 0, 0x0F28, X0, X1); }  // 0 <= n
            else { sse_rr(e, p, 0x0FC2, X0, X1); B(e, 2); }                                           // n <= 0
            vstq(e, Q, Rd);
            slow_tail(e, in, pc);
            return 0;
        }
    }
    if ((in & 0xbf3ffc00) == 0x0e209800 && (size != 3 || Q)) {               // CMEQ #0
        static const uint32_t eq[4] = { 0x0F74, 0x0F75, 0x0F76, 0x0F3829 };
        vldq(e, Q, X0, Rn); sse_rr(e, 0, 0x0F57, X1, X1);
        sse_rr(e, 0x66, eq[size], X0, X1);
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0xbfe08400) == 0x2e000000 && (Q || !BIT(in, 14))) {            // EXT
        int imm = BITS(in, 14, 11);
        if (Q) { movups_xm(e, X0, MC(OFF_VR(Rm))); movups_xm(e, X1, MC(OFF_VR(Rn))); op_r(e, 0x66, 0, 0x0F3A0F, X0, X1, 0); B(e, (uint8_t)imm); }
        else {
            movq_xm(e, X0, MC(OFF_VR(Rm))); movq_xm(e, X1, MC(OFF_VR(Rn)));
            sse_rr(e, 0x66, 0x0F6C, X1, X0);                                 // punpcklqdq: n.lo, m.lo
            op_r(e, 0x66, 0, 0x0F73, 3, X1, 0); B(e, (uint8_t)imm);         // psrldq
            sse_rr(e, 0, 0x0F28, X0, X1);
        }
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0xbfe0fc00) == 0x0e000c00 && (BITS(in, 18, 16) || (BITS(in, 19, 16) == 8 && Q))) {   // DUP (general)
        int imm5 = BITS(in, 20, 16);
        if (imm5 & 1) { ldx(e, 0, RAX, Rn); zx_r(e, RAX, 1); op_r(e, 0, 0, 0x69, RAX, RAX, 0); D(e, 0x01010101); movd_xr(e, X0, RAX); }
        else if (imm5 & 2) { ldx(e, 0, RAX, Rn); zx_r(e, RAX, 2); op_r(e, 0, 0, 0x69, RAX, RAX, 0); D(e, 0x00010001); movd_xr(e, X0, RAX); }
        else if (imm5 & 4) { ldx(e, 0, RAX, Rn); movd_xr(e, X0, RAX); }
        else { ldx(e, 1, RAX, Rn); op_r(e, 0x66, 1, 0x0F6E, X0, RAX, 0); }   // movq xmm0, rax
        if ((imm5 & 15) == 8) sse_rr(e, 0x66, 0x0F6C, X0, X0); else { op_r(e, 0x66, 0, 0x0F70, X0, X0, 0); B(e, 0); }   // punpcklqdq / pshufd 0
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0x9f800400) == 0x0f000400 && BITS(in, 22, 19)) {               // SHL SSHR USHR (immediate)
        int immh = BITS(in, 22, 19), ih = BITS(in, 22, 16), op5 = BITS(in, 15, 11);
        int es = immh >= 8 ? 3 : immh >= 4 ? 2 : immh >= 2 ? 1 : 0, eb = 8 << es;
        if (es == 0 || (es == 3 && !Q)) return -1;
        static const uint32_t ops[4] = { 0, 0x0F71, 0x0F72, 0x0F73 };
        int ext, sh;
        if (op5 == 0x0a && !U) { ext = 6; sh = ih - eb; }                   // SHL: psll
        else if (op5 == 0 && U) { ext = 2; sh = 2 * eb - ih; }              // USHR: psrl
        else if (op5 == 0 && !U && es != 3) { ext = 4; sh = 2 * eb - ih; }  // SSHR: psra
        else return -1;
        vldq(e, Q, X0, Rn);
        op_r(e, 0x66, 0, ops[es], ext, X0, 0); B(e, (uint8_t)sh);
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0xbf803400) == 0x0f801000 && BITS(in, 15, 14) != 3 && Q && (!dbl || !BIT(in, 21)) && (BITS(in, 15, 12) == 9 || g_has_fma)) {                             // FMLA FMLS FMUL (by element) .4s .2d
        int op4 = BITS(in, 15, 12), idx = dbl ? BIT(in, 11) : (BIT(in, 11) << 1) | BIT(in, 21), p = dbl ? 0x66 : 0;
        fp_guard(e, in, pc);
        if (dbl) sse_rm(e, 0xF2, 0x0F12, X2, MC(OFF_VR(Rm) + 8 * idx));                            // movddup
        else { movd_xm(e, X2, MC(OFF_VR(Rm) + 4 * idx)); op_r(e, 0x66, 0, 0x0F70, X2, X2, 0); B(e, 0); }
        if (op4 == 9) {
            movups_xm(e, X0, MC(OFF_VR(Rn)));
            nan_in_v(e, dbl, X0, X2);
            sse_rr(e, p, 0x0F59, X0, X2);
        } else {
            movups_xm(e, X0, MC(OFF_VR(Rd))); movups_xm(e, X1, MC(OFF_VR(Rn)));
            nan_in_v(e, dbl, X1, X2); nan_in_v(e, dbl, X0, X0);
            vex_fma(e, dbl, op4 == 1 ? 0xB8 : 0xBC);
        }
        res_check_v(e, dbl);
        movups_mx(e, MC(OFF_VR(Rd)), X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xffbffc00) == 0x7e30d800) {                                   // FADDP (scalar)
        fp_guard(e, in, pc);
        if (dbl) { movq_xm(e, X0, MC(OFF_VR(Rn))); movq_xm(e, X1, MC(OFF_VR(Rn) + 8)); }
        else { movd_xm(e, X0, MC(OFF_VR(Rn))); movd_xm(e, X1, MC(OFF_VR(Rn) + 4)); }
        nan_in(e, dbl, X0); nan_in(e, dbl, X1);
        sse_rr(e, dbl ? 0xF2 : 0xF3, 0x0F58, X0, X1);
        res_check_s(e, dbl);
        movups_mx(e, MC(OFF_VR(Rd)), X0);
        slow_tail(e, in, pc);
        return 0;
    }
    return -1;
}

static int tr_insn(Em *e, int *hf, uint32_t in, uint64_t pc) {
    int hf_in = *hf, r;
    *hf = HF_NONE;
    uint8_t *start = e->p;
    switch ((in >> 25) & 0xf) {
    case 0x8: case 0x9: r = tr_dpimm(e, hf, in, pc); break;
    case 0xa: case 0xb: r = tr_branch(e, hf_in, in, pc); break;
    case 0x4: case 0x6: case 0xc: case 0xe: r = tr_ldst(e, in, pc); break;
    case 0x5: case 0xd: r = tr_dpreg(e, hf_in, hf, in); break;
    case 0x7: case 0xf:
        r = tr_fp(e, hf_in, hf, in, pc);
        if (r < 0) { e->p = start; emit_helper(e, (void *)a64_exec_fp, in, pc); }
        else if ((in & 0xffa0fc07) == 0x1e202000) *hf = HF_FCMP;
        return 0;
    default: r = -1; break;                                   // undefined: the interpreter reports it
    }
    if (r >= 0) return r;
    e->p = start; *hf = HF_NONE;
    emit_helper(e, (void *)a64_exec_one, in, pc);
    g_fpg = 0;                                 // a system instruction may have changed FPCR
    if (r == -1) return 0;
    mov_rm(e, 1, RAX, MC(OFF_PC));
    exit_indirect(e);
    return 1;
}

// ================================================================ cache
// Neighbouring pcs get neighbouring slots (the table's pages are touched in proportion to the code
// translated), and each 16 MiB of address space gets its own scrambled offset, so code that lies
// a multiple of 16 MiB apart does not collide. exit_indirect computes the same inline.
static inline uint32_t hslot(uint64_t pc) { return ((uint32_t)(pc >> 2) ^ (uint32_t)(pc >> 24) * HMUL) & (HSIZE - 1); }
static inline uint8_t *hotc(uint64_t pc) { return &g_hot[((uint32_t)(pc >> 2) ^ (uint32_t)(pc >> 22) * HMUL) & ((1u << HOT_BITS) - 1)]; }
static uint8_t *hlookup(uint64_t pc) {
    for (uint32_t i = hslot(pc);; i = (i + 1) & (HSIZE - 1)) {
        uint64_t k = __atomic_load_n(&g_htab[i].pc, __ATOMIC_ACQUIRE);
        if (k == pc) return g_htab[i].code;
        if (!k) return NULL;
    }
}
static uint32_t hinsert(uint64_t pc, uint8_t *code) {
    uint32_t i = hslot(pc);
    while (g_htab[i].pc) i = (i + 1) & (HSIZE - 1);
    g_htab[i].code = code;
    __atomic_store_n(&g_htab[i].pc, pc, __ATOMIC_RELEASE);
    g_hcount++;
    return i;
}

static uint8_t *translate(uint64_t pc, Image *im) {
    if ((size_t)(g_code_end - g_code_ptr) < BLOCK_ROOM || (size_t)(g_meta_end - g_meta_ptr) < 4096 ||
        g_nblocks >= MAXBLOCKS || g_hcount >= HSIZE / 2 || g_slot_end - g_slot_ptr < 2 * BLOCK_MAX) {
        __atomic_store_n(&g_full, 1, __ATOMIC_RELAXED);
        return NULL;
    }
    if (pc < im->text_lo || pc + 4 > im->text_hi || (pc & 3)) return NULL;
    uint32_t ioff[BLOCK_MAX];
    uint8_t *code = g_code_ptr;
    uint64_t *slots0 = g_slot_ptr;
    Em e = { code };
    g_cur_bpc = pc; g_cur_entry = code; g_fail = 0; g_fpg = 0;
    int hf = HF_NONE, n = 0, ended = 0;
    uint64_t p = pc;
    while (n < BLOCK_MAX && p >= im->text_lo && p + 4 <= im->text_hi) {
        ioff[n++] = (uint32_t)(e.p - code);
        if (tr_insn(&e, &hf, *(const uint32_t *)p, p)) { ended = 1; break; }
        p += 4;
    }
    if (!ended) exit_direct(&e, p);
    if (g_fail) { g_slot_ptr = slots0; __atomic_store_n(&g_full, 1, __ATOMIC_RELAXED); return NULL; }
    JBlock *b = (JBlock *)g_meta_ptr;
    b->pc = pc; b->code = code; b->len = (uint32_t)(e.p - code); b->ninsn = (uint32_t)n;
    memcpy(b->ioff, ioff, n * sizeof ioff[0]);
    g_meta_ptr += (sizeof *b + n * sizeof ioff[0] + 15) & ~(size_t)15;
    g_code_ptr = (uint8_t *)(((uintptr_t)e.p + 15) & ~(uintptr_t)15);
    g_blist[g_nblocks] = b;
    __atomic_store_n(&g_nblocks, g_nblocks + 1, __ATOMIC_RELEASE);
    b->hidx = hinsert(pc, code);
    g_ntrans++; g_ninsn_tr += (uint64_t)n;
    return code;
}

// No signal mask is needed: a signal handler that runs guest code on this thread while it
// translates (t_translating) only interprets (jit_run), so it never waits for g_lock or touches the
// translator's state; lookups and jit_fix_pc read only published blocks.
static uint8_t *translate_locked(uint64_t pc, Image *im) {
    t_translating = 1;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    pthread_mutex_lock(&g_lock);
    uint8_t *code = hlookup(pc);
    if (!code) code = translate(pc, im);
    pthread_mutex_unlock(&g_lock);
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    t_translating = 0;
    return code;
}

// fork() while another thread translates would leave g_lock locked in the child.
static int g_fork_locked;
static void jit_fork_prepare(void) { g_fork_locked = !t_translating; if (g_fork_locked) pthread_mutex_lock(&g_lock); }
static void jit_fork_parent(void) { if (g_fork_locked) pthread_mutex_unlock(&g_lock); }
static void jit_fork_child(void) { if (g_fork_locked) pthread_mutex_init(&g_lock, NULL); }

static void report_stats(void) {
    fprintf(stderr, "a64run jit: %llu blocks, %llu guest instructions, %llu helper calls, %zu KiB code, %zu KiB slots\n",
            (unsigned long long)g_ntrans, (unsigned long long)g_ninsn_tr, (unsigned long long)g_nhelper,
            (size_t)(g_code_ptr - g_code) >> 10, (size_t)((uint8_t *)g_slot_ptr - (uint8_t *)g_slots) >> 10);
}

static void jit_init(void) {
    uint8_t *m = mmap(NULL, CODE_SIZE + SLOT_SIZE, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (m == MAP_FAILED) m = mmap(NULL, CODE_SIZE + SLOT_SIZE, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANON | MAP_PRIVATE | MAP_JIT, -1, 0);
    if (m == MAP_FAILED) { if (g_log_calls) fprintf(stderr, "a64run: no executable memory for the JIT; interpreting\n"); return; }
    mprotect(m + CODE_SIZE, SLOT_SIZE, PROT_READ | PROT_WRITE);
    g_htab = mmap(NULL, sizeof(HEnt) * HSIZE, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    g_meta = mmap(NULL, META_SIZE, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    g_blist = mmap(NULL, sizeof(JBlock *) * MAXBLOCKS, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (g_htab == MAP_FAILED || g_meta == MAP_FAILED || g_blist == MAP_FAILED) return;
    g_code = g_code_ptr = m; g_code_end = m + CODE_SIZE;
    g_slots = g_slot_ptr = (uint64_t *)(m + CODE_SIZE); g_slot_end = (uint64_t *)(m + CODE_SIZE + SLOT_SIZE);
    g_meta_ptr = g_meta; g_meta_end = g_meta + META_SIZE;
    unsigned a, b, c, d;
    if (__get_cpuid(0x80000001, &a, &b, &c, &d)) g_has_lzcnt = (c >> 5) & 1;
    // enter(CPU *rdi, code rsi): save callee-saved registers, rbx = CPU, r12 = hash table
    Em e = { g_code_ptr };
    g_enter = (uint64_t *(*)(CPU *, void *))(void *)e.p;
    B(&e, 0x55); B(&e, 0x53); B(&e, 0x41); B(&e, 0x54); B(&e, 0x41); B(&e, 0x55); B(&e, 0x41); B(&e, 0x56); B(&e, 0x41); B(&e, 0x57);
    alu_ri(&e, 1, A_SUB, RSP, 8);                                 // rsp is 16-byte aligned in blocks
    mov_rr(&e, 1, RBX, RDI);
    mov_ri(&e, R12, (uint64_t)g_htab);
    op_r(&e, 0, 0, 0xFF, 4, RSI, 0);                              // jmp rsi
    g_exit_nolink = e.p;
    alu_rr(&e, 0, A_XOR, RAX, RAX);
    g_exit_link = e.p;                                            // rax = slot to link (or 0)
    alu_ri(&e, 1, A_ADD, RSP, 8);
    B(&e, 0x41); B(&e, 0x5F); B(&e, 0x41); B(&e, 0x5E); B(&e, 0x41); B(&e, 0x5D); B(&e, 0x41); B(&e, 0x5C); B(&e, 0x5B); B(&e, 0x5D);
    B(&e, 0xC3);
    g_kpool = (uint8_t *)(((uintptr_t)e.p + 15) & ~(uintptr_t)15);
    { uint64_t k[8] = { ~0ull >> 1, ~0ull >> 1, 1ull << 52, 1ull << 52, 0x7fffffff7fffffffull, 0x7fffffff7fffffffull, 0x0080000000800000ull, 0x0080000000800000ull };
      memcpy(g_kpool, k, sizeof k); e.p = g_kpool + sizeof k; }
    g_has_fma = __builtin_cpu_supports("fma");
    g_code_ptr = (uint8_t *)(((uintptr_t)e.p + 63) & ~(uintptr_t)63);
    // A64RUN_JIT_CACHE_KB=n: a smaller code cache (for tests of what happens when it fills up)
    const char *ck = getenv("A64RUN_JIT_CACHE_KB");
    if (ck && atol(ck) > 0 && (uint64_t)atol(ck) < (CODE_SIZE >> 10)) g_code_end = g_code_ptr + BLOCK_ROOM + ((uint64_t)atol(ck) << 10);
    g_stats = getenv("A64RUN_JITSTATS") != NULL;
    if (getenv("A64RUN_JIT_HOT")) g_jit_hot = atoi(getenv("A64RUN_JIT_HOT"));
    if (g_jit_hot < 0) g_jit_hot = 0;
    if (g_jit_hot > 250) g_jit_hot = 250;
    pthread_atfork(jit_fork_prepare, jit_fork_parent, jit_fork_child);
    if (g_stats) atexit(report_stats);
    g_ok = 1;
}

// ================================================================ dispatcher
int jit_run(CPU *c) {
    if (__builtin_expect(!g_ok, 0)) {
        pthread_once(&g_once, jit_init);
        if (!g_ok) return 0;
        // the first FP sync drops host flags raised before the guest ran (simd.c); do it before
        // native FP code can run
        static int synced; if (!__atomic_exchange_n(&synced, 1, __ATOMIC_RELAXED)) a64_fp_sync(c);
    }
    uint64_t *link = NULL;
    for (;;) {
        uint64_t pc = c->pc;
        if (pc == A64_MAGIC_RET) return 1;
        // A block start that was not interpreted g_jit_hot times yet has no translation (its counter
        // only grows); skipping the table there keeps run-once code from touching its pages.
        uint8_t *hc = hotc(pc);
        uint8_t *code = *hc >= g_jit_hot ? hlookup(pc) : NULL;
        if (!code) {
            Image *im = image_for_code(pc);
            if (!im) {
                if (!bridge_host_call(c, pc)) c->pc = c->x[30];
                link = NULL;
                continue;
            }
            // Run-once code is cheaper to interpret than to translate: a block start is translated
            // once it was reached g_jit_hot times. (A signal handler running during a translation
            // on this thread must not translate again; a full cache translates nothing more.)
            if (!t_translating && !__atomic_load_n(&g_full, __ATOMIC_RELAXED)) {
                if (*hc >= g_jit_hot) code = translate_locked(pc, im);
                else (*hc)++;
            }
            if (!code) { a64_interp_block(c); link = NULL; continue; }
        }
        if (link) __atomic_store_n(link, (uint64_t)code, __ATOMIC_RELEASE);
        link = g_enter(c, code);
        if (__builtin_expect((uintptr_t)link == 1, 0)) { a64_interp_block(c); link = NULL; }   // FP deopt (tr_fp)
    }
}

void jit_invalidate(uint64_t lo, uint64_t hi) {
    (void)lo; (void)hi;
    if (!g_ok) return;
    pthread_mutex_lock(&g_lock);
    for (uint32_t i = 0; i < g_nblocks; i++) { g_htab[g_blist[i]->hidx].code = NULL; g_htab[g_blist[i]->hidx].pc = 0; }
    g_nblocks = 0; g_hcount = 0; g_full = 0;
    memset(g_hot, 0, sizeof g_hot);
    g_code_ptr = (uint8_t *)(((uintptr_t)g_kpool + 64 + 63) & ~(uintptr_t)63);
    g_slot_ptr = g_slots; g_meta_ptr = g_meta;
    pthread_mutex_unlock(&g_lock);
}

CPU *jit_fix_pc(uint64_t rip, uint64_t rbx, int fault) {
    if (!g_ok || rip < (uint64_t)g_code || rip >= (uint64_t)g_code_end) return NULL;
    uint32_t n = __atomic_load_n(&g_nblocks, __ATOMIC_ACQUIRE);
    uint32_t lo = 0, hi = n;                          // last block starting at or below rip
    while (lo < hi) { uint32_t mid = (lo + hi) / 2; if ((uint64_t)g_blist[mid]->code <= rip) lo = mid + 1; else hi = mid; }
    if (!lo) return NULL;
    JBlock *b = g_blist[lo - 1];
    if (rip >= (uint64_t)b->code + b->len) return NULL;
    uint32_t off = (uint32_t)(rip - (uint64_t)b->code), i = 0;
    while (i + 1 < b->ninsn && b->ioff[i + 1] <= off) i++;
    CPU *c = (CPU *)rbx;
    uint64_t ipc = b->pc + 4ull * i;
    c->pc = (fault || off > b->ioff[i]) ? ipc + 4 : ipc;
    return c;
}
