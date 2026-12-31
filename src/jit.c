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
// - Asynchronous signals (bridge.c, "Guest signal handlers") need the exact state at an instruction
//   boundary: jit_precise accepts a host rip only at the start of an instruction's code, outside
//   windows and slow paths, where the block's NZCV table (FL_*, made in pass 2) says where NZCV is
//   (the CPU struct, or the host flags of an unstored result a following consumer uses). Elsewhere
//   the signal waits (CPU.pend) and the thread single-steps to such a boundary; block entry
//   (g_enter) and every helper call test CPU.pend and leave for the dispatcher, which delivers it,
//   as the interpreter does between instructions. A handler's changes resume from the CPU struct
//   (a64_resume_level), so no host register or flag is ever edited.
// - A64RUN_NOJIT=1 (g_nojit) and A64RUN_TRACE select the plain interpreter.
#include "a64.h"
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <signal.h>
#include <pthread.h>
#include <sys/mman.h>
#include <cpuid.h>
#include <unistd.h>
#include <sys/ucontext.h>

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
#define BLOCK_ROOM  (128 * 1024)   // free code space required to start a block

typedef struct { uint64_t pc; uint8_t *code; } HEnt;
typedef struct JBlock {
    uint64_t pc;
    uint8_t *code;
    uint32_t len, ninsn, hidx, nwin, ncold;
    int8_t rmap[32];              // guest register (31: SP) -> host register while in the block, -1
    int8_t vmap[32];              // guest V register -> xmm register, -1
    uint32_t ioff[];              // host offset of each instruction's code (ninsn entries), then
                                  // nwin [start, end) ranges where the CPU struct holds the registers,
                                  // ncold (offset, instruction) pairs of the slow paths, then (as
                                  // bytes, see FL_*) where NZCV is at the start of each instruction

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
static int g_fail_win;
static int g_full;                 // the code cache is full: stop trying to translate
int g_jit_hot = 2;                 // a block start is interpreted this many times before it is translated
#define HOT_BITS 20
static uint8_t g_hot[1 << HOT_BITS]; // per block start (hashed like hslot): times it was interpreted
static int g_stats;
static int g_direct = 1, g_thunks = 1;   // A64RUN_JIT_NODIRECT=1 / A64RUN_JIT_NOTHUNKS=1 turn the host-call shortcuts off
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
#define OFF_PEND  ((int32_t)offsetof(CPU, pend))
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
// Register cache (see "Register cache" at the top): within a block, the most used guest registers
// live in host registers (g_rmap; index 31 is SP). All of these leave the host flags alone.
#define NPOOL 9
static const int g_pool[NPOOL] = { R13, R14, R15, RBP, RSI, RDI, R8, R9, R10 };
static int8_t g_rmap[32];          // guest register (0-30, 31 = SP) -> host register, or -1
static uint32_t g_wmask;           // pass 1: guest registers written in the block (bit 31: SP)
static uint32_t g_dirty;           // pass 2: cached registers to store at exits (= g_wmask & cached)
static uint32_t g_cnt[32];         // pass 1: accesses per guest register
static int g_pass;                 // 1: analysis pass (nothing cached), 2: final code
static inline void note_rd(int r) { if (g_pass == 1) g_cnt[r]++; }
static inline void note_wr(int r) { if (g_pass == 1) { g_cnt[r]++; g_wmask |= 1u << r; } }
static inline int hreg(int r) { return g_rmap[r]; }            // r: 0-30 or 31 (SP)
static inline int hx(int r) { return r == 31 ? -1 : g_rmap[r]; } // XZR reading: never cached
static void ldx(Em *e, int w, int h, int r) {
    if (r == 31) { mov_ri(e, h, 0); return; }
    note_rd(r);
    int H = g_rmap[r];
    if (H >= 0) { if (H != h || !w) mov_rr(e, w, h, H); }
    else mov_rm(e, w, h, MX(r));
}
static void ldxsp(Em *e, int w, int h, int r) {
    note_rd(r);
    int H = g_rmap[r];
    if (H >= 0) { if (H != h || !w) mov_rr(e, w, h, H); }
    else mov_rm(e, w, h, r == 31 ? MC(OFF_SP) : MX(r));
}
static void stx(Em *e, int h, int r) {
    if (r == 31) return;
    note_wr(r);
    int H = g_rmap[r];
    if (H >= 0) { if (H != h) mov_rr(e, 1, H, h); }
    else mov_mr(e, 1, MX(r), h);
}
static void stxsp(Em *e, int h, int r) {
    note_wr(r);
    int H = g_rmap[r];
    if (H >= 0) { if (H != h) mov_rr(e, 1, H, h); }
    else mov_mr(e, 1, r == 31 ? MC(OFF_SP) : MX(r), h);
}
// h = sign-extended low 32 bits of Xr
static void ldsx32(Em *e, int h, int r) {
    if (r == 31) { mov_ri(e, h, 0); return; }
    note_rd(r);
    int H = g_rmap[r];
    if (H >= 0) movsxd_rr(e, h, H); else movsxd(e, h, MX(r));
}
// h <op>= Xr (w: 64-bit)
static void alu_rx(Em *e, int w, int op, int h, int r) {
    if (r == 31) { alu_ri(e, w, op, h, 0); return; }
    note_rd(r);
    int H = g_rmap[r];
    if (H >= 0) alu_rr(e, w, op, h, H); else alu_rm(e, w, op, h, MX(r));
}
// h = extend(Xm, option) (64 bits; the interpreter's extreg before the shift)
static void ld_ext(Em *e, int h, int r, int opt) {
    if (r == 31) { mov_ri(e, h, 0); return; }
    note_rd(r);
    int H = g_rmap[r];
    if (H >= 0) {
        switch (opt) {
        case 0: op_r(e, 0, 0, 0x0FB6, h, H, 1); break;
        case 1: op_r(e, 0, 0, 0x0FB7, h, H, 0); break;
        case 2: mov_rr(e, 0, h, H); break;
        case 4: op_r(e, 0, 1, 0x0FBE, h, H, 1); break;
        case 5: op_r(e, 0, 1, 0x0FBF, h, H, 0); break;
        case 6: movsxd_rr(e, h, H); break;
        default: if (h != H) mov_rr(e, 1, h, H); break;
        }
        return;
    }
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
// Signal safety: ranges of a block's code where the CPU struct, not the host registers, holds the
// guest registers (the prologue that loads them, and the reloads after helper calls); jit_fix_pc
// writes the host registers back everywhere else.
#define MAX_WIN 512
static uint32_t g_win[MAX_WIN][2]; static int g_nwin; static uint8_t *g_code0;
static void win_add(uint8_t *a, uint8_t *b) {
    if (a == b) return;
    if (g_nwin == MAX_WIN) { g_fail_win = 1; return; }
    g_win[g_nwin][0] = (uint32_t)(a - g_code0); g_win[g_nwin][1] = (uint32_t)(b - g_code0); g_nwin++;
}
static void store_cached(Em *e, uint32_t mask) {
    for (int r = 0; r < 32; r++) if ((mask >> r & 1) && g_rmap[r] >= 0) mov_mr(e, 1, r == 31 ? MC(OFF_SP) : MX(r), g_rmap[r]);
}
static void load_cached(Em *e) {
    for (int r = 0; r < 32; r++) if (g_rmap[r] >= 0) mov_rm(e, 1, g_rmap[r], r == 31 ? MC(OFF_SP) : MX(r));
}
// before code that reads or writes guest registers in the CPU struct (helpers) / leaves the block
static void vstore_cached(Em *e, uint32_t mask);
static void vload_cached(Em *e);
static uint32_t g_vdirty;
static void flush_regs(Em *e) { store_cached(e, g_dirty); vstore_cached(e, g_vdirty); }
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
// ---- FP/SIMD registers. The most used V registers of a block live in xmm5-xmm15 (g_vmap), like
// the general registers (same prologue, exit stores, helper reloads and signal write-back).
// xmm0-xmm4 are scratch. Needs SSE4.1 (g_vcache).
#define NVPOOL 11
static int8_t g_vmap[32];
static uint32_t g_vcnt[32], g_vwmask;
static int g_has_sse41, g_has_sse42, g_has_ssse3;
static inline void vnote_rd(int r) { if (g_pass == 1) g_vcnt[r]++; }
static inline void vnote_wr(int r) { if (g_pass == 1) { g_vcnt[r]++; g_vwmask |= 1u << r; } }
static inline int vx(int r) { return g_vmap[r]; }
static void mov_mi64z(Em *e, Mem m) { op_m(e, 0, 1, 0xC7, 0, m, 0); D(e, 0); }   // qword [m] = 0 (flags kept)
static void movaps_rr(Em *e, int x, int y) { if (x != y) op_r(e, 0, 0, 0x0F28, x, y, 0); }
static void movq_xx(Em *e, int x, int y) { op_r(e, 0xF3, 0, 0x0F7E, x, y, 0); }          // x = y.d[0], upper 0
static void movq_mx(Em *e, Mem m, int x) { op_m(e, 0x66, 0, 0x0FD6, x, m, 0); }
static void movd_mx(Em *e, Mem m, int x) { op_m(e, 0x66, 0, 0x0F7E, x, m, 0); }
static void movd_rx(Em *e, int w, int r, int x) { op_r(e, 0x66, w, 0x0F7E, x, r, 0); }   // r = x low 32/64
static void movd_xrw(Em *e, int w, int x, int r) { op_r(e, 0x66, w, 0x0F6E, x, r, 0); }  // x = r, zero-extended
static void insertps(Em *e, int x, int y, int imm) { op_r(e, 0x66, 0, 0x0F3A21, x, y, 0); B(e, (uint8_t)imm); }
static void pextr(Em *e, int es, int r, int x, int idx) {     // r = lane idx of x, zero-extended
    if (es == 1) { op_r(e, 0x66, 0, 0x0FC5, r, x, 0); B(e, (uint8_t)idx); }               // pextrw r32, xmm
    else { op_r(e, 0x66, es == 3, es == 0 ? 0x0F3A14 : 0x0F3A16, x, r, 0); B(e, (uint8_t)idx); }
}
static void pinsr(Em *e, int es, int x, int r, int idx) {     // lane idx of x = r
    if (es == 1) { op_r(e, 0x66, 0, 0x0FC4, x, r, 0); B(e, (uint8_t)idx); }
    else { op_r(e, 0x66, es == 3, es == 0 ? 0x0F3A20 : 0x0F3A22, x, r, 0); B(e, (uint8_t)idx); }
}
// a register holding all of Vr: its cache register, or scratch x loaded with it
static int vsrc(Em *e, int r, int x) {
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) return X;
    movups_xm(e, x, MC(OFF_VR(r)));
    return x;
}
static void vload(Em *e, int x, int r) { int X = vsrc(e, r, x); movaps_rr(e, x, X); }
// x = Vr's low 64 / 32 bits, zero-extended
static void vload64(Em *e, int x, int r) {
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) movq_xx(e, x, X); else movq_xm(e, x, MC(OFF_VR(r)));
}
static void vload32(Em *e, int x, int r) {
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) insertps(e, x, X, 0x0E); else movd_xm(e, x, MC(OFF_VR(r)));
}
static void vloadq(Em *e, int Q, int x, int r) { if (Q) vload(e, x, r); else vload64(e, x, r); }
// Vr = x (all 128 bits)
static void vput(Em *e, int r, int x) {
    vnote_wr(r);
    int X = g_vmap[r];
    if (X >= 0) movaps_rr(e, X, x); else movups_mx(e, MC(OFF_VR(r)), x);
}
// Vr = x, upper 64 bits cleared for Q = 0 (x may be changed)
static void vputq(Em *e, int Q, int r, int x) {
    vnote_wr(r);
    int X = g_vmap[r];
    if (!Q) { if (X >= 0) { movq_xx(e, X, x); return; } movq_xx(e, x, x); }
    if (X >= 0) movaps_rr(e, X, x); else movups_mx(e, MC(OFF_VR(r)), x);
}
// Vr = low 32 bits of x, zero-extended (x may be changed)
static void vput32(Em *e, int r, int x) {
    vnote_wr(r);
    int X = g_vmap[r];
    if (X >= 0) { insertps(e, X, x, 0x0E); return; }
    insertps(e, x, x, 0x0E); movups_mx(e, MC(OFF_VR(r)), x);
}
// general register <-> V register (low 32/64 bits, or the D[1] half)
static void vgpr(Em *e, int w, int h, int r) {       // h = Vr low 32 (w = 0, zero-extended) or 64 bits
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) movd_rx(e, w, h, X); else mov_rm(e, w, h, MC(OFF_VR(r)));
}
static void vgpr_hi(Em *e, int h, int r) {           // h = Vr.D[1]
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) pextr(e, 3, h, X, 1); else mov_rm(e, 1, h, MC(OFF_VR(r) + 8));
}
static void vset_gpr(Em *e, int r, int h) {          // Vr = h (64 bits), zero-extended
    vnote_wr(r);
    int X = g_vmap[r];
    if (X >= 0) movd_xrw(e, 1, X, h);
    else { mov_mr(e, 1, MC(OFF_VR(r)), h); mov_mi64z(e, MC(OFF_VR(r) + 8)); }
}
static void vset_gpr_hi(Em *e, int r, int h) {       // Vr.D[1] = h
    vnote_rd(r); vnote_wr(r);
    int X = g_vmap[r];
    if (X >= 0) pinsr(e, 3, X, h, 1); else mov_mr(e, 1, MC(OFF_VR(r) + 8), h);
}
// lane of Vr into general register h (zero-extended)
static void vlane(Em *e, int es, int h, int r, int idx) {
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) pextr(e, es, h, X, idx);
    else ld_zx(e, h, MC(OFF_VR(r) + (idx << es)), 1 << es);
}
static void vset_lane(Em *e, int es, int r, int h, int idx) {
    vnote_rd(r); vnote_wr(r);
    int X = g_vmap[r];
    if (X >= 0) pinsr(e, es, X, h, idx);
    else st_n(e, MC(OFF_VR(r) + (idx << es)), h, 1 << es);
}
// FP/SIMD register loads and stores: Vt = zero-extended bytes at m / bytes at m = low bytes of Vt
static void vld(Em *e, int x, Mem m, int bytes) {
    switch (bytes) {
    case 1: movzx8(e, RAX, m); movd_xr(e, x, RAX); break;
    case 2: movzx16(e, RAX, m); movd_xr(e, x, RAX); break;
    case 4: movd_xm(e, x, m); break;
    case 8: movq_xm(e, x, m); break;
    default: movups_xm(e, x, m); break;
    }
}
static void vmem_ld(Em *e, int Rt, Mem m, int bytes) {     // (for pairs: vld both into scratch first)
    vnote_wr(Rt);
    int X = g_vmap[Rt];
    if (X >= 0) vld(e, X, m, bytes);
    else { vld(e, 0, m, bytes); movups_mx(e, MC(OFF_VR(Rt)), 0); }
}
static void vset(Em *e, int r, int x) { vput(e, r, x); }
static void vst(Em *e, Mem m, int r, int bytes) {
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) {
        switch (bytes) {
        case 1: movd_rx(e, 0, RAX, X); mov_m8r(e, m, RAX); break;
        case 2: movd_rx(e, 0, RAX, X); mov_m16r(e, m, RAX); break;
        case 4: movd_mx(e, m, X); break;
        case 8: movq_mx(e, m, X); break;
        default: movups_mx(e, m, X); break;
        }
        return;
    }
    switch (bytes) {
    case 1: movzx8(e, RAX, MC(OFF_VR(r))); mov_m8r(e, m, RAX); break;
    case 2: movzx16(e, RAX, MC(OFF_VR(r))); mov_m16r(e, m, RAX); break;
    case 4: mov_rm(e, 0, RAX, MC(OFF_VR(r))); mov_mr(e, 0, m, RAX); break;
    case 8: mov_rm(e, 1, RAX, MC(OFF_VR(r))); mov_mr(e, 1, m, RAX); break;
    default: movups_xm(e, 0, MC(OFF_VR(r))); movups_mx(e, m, 0); break;
    }
}
static void vstore_cached(Em *e, uint32_t mask) {
    for (int r = 0; r < 32; r++) if ((mask >> r & 1) && g_vmap[r] >= 0) movups_mx(e, MC(OFF_VR(r)), g_vmap[r]);
}
static void vload_cached(Em *e) {
    for (int r = 0; r < 32; r++) if (g_vmap[r] >= 0) movups_xm(e, g_vmap[r], MC(OFF_VR(r)));
}

// ================================================================ flags and conditions
enum { HF_NONE, HF_SUB, HF_ADD, HF_FCMP };   // host flags valid after a sub/cmp (C = !CF), an add/logic op (C = CF), ucomis
static uint8_t g_fw[BLOCK_MAX + 1], g_fst[BLOCK_MAX + 1], g_fr[BLOCK_MAX + 1];   // see flags_plan
// Where NZCV is at the start of each instruction (JBlock, for jit_precise): in the CPU struct, in
// the host flags only (HF_SUB/HF_ADD/HF_FCMP: an unstored result an immediately following consumer
// uses), or nowhere (dead: overwritten before any read, so the translator never stored it).
#define FL_STRUCT 0
#define FL_LOST   0xff
static uint8_t g_flst[BLOCK_MAX];
static int g_cur_i;                                   // index of the instruction being translated
static int g_keep;   // the instruction's code leaves the host flags alone (a following consumer may use them)
static inline void flags_read(void) { g_fr[g_cur_i] = 1; }
// NZCV is stored only where a later reader needs it (pass 1 records, flags_plan decides)
static inline int flags_wanted(void) { g_fw[g_cur_i] = 1; return g_pass == 1 || g_fst[g_cur_i]; }
static void store_flags(Em *e, int sub) {
    if (!flags_wanted()) return;
    setcc_m(e, CC_S, MC(OFF_N)); setcc_m(e, CC_E, MC(OFF_Z));
    setcc_m(e, sub ? CC_AE : CC_B, MC(OFF_C)); setcc_m(e, CC_O, MC(OFF_V));
}
static void set_flags_imm(Em *e, int nzcv) {
    if (!flags_wanted()) return;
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
    if ((cond >> 1) != 7) flags_read();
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
static int flags_dead_at(uint64_t pc);
static int g_selfloop;                                // pass 1: the block branches to its own start
static void exit_direct(Em *e, uint64_t target) {
    if (!flags_dead_at(target)) flags_read();
    if (target == g_cur_bpc) { g_selfloop = 1; jmp_to(e, g_cur_entry); return; }   // loop to the block itself (registers stay cached)
    uint64_t *s = g_slot_ptr < g_slot_end ? g_slot_ptr++ : NULL;
    if (!s) { g_fail = 1; return; }
    flush_regs(e);
    jmp_rip(e, s);
    *s = (uint64_t)e->p;                     // the stub, until the dispatcher links the target
    mov_ri(e, RAX, target); mov_mr(e, 1, MC(OFF_PC), RAX);
    lea_rip(e, RAX, s);
    jmp_to(e, g_exit_link);
}
static void jcc_exit(Em *e, int cc, uint64_t target) {
    if (target == g_cur_bpc) { if (!flags_dead_at(target)) flags_read(); g_selfloop = 1; jcc_to(e, cc, g_cur_entry); return; }
    uint8_t *j = jcc32(e, cc ^ 1);
    exit_direct(e, target);
    patch(j, e->p);
}
// pc = rax; continue at its translation. Each site remembers the hash table entry of its last
// target (a cell in the slot area, away from the code): a site with one usual target (most
// returns) costs a compare and a well-predicted jump. Otherwise the hash table's primary slot.
static const struct { uint64_t pc; void *code; } g_nocell = { ~0ull, NULL };   // matches no pc
static void ind_tail(Em *e);
static void exit_indirect(Em *e) {
    flags_read();
    flush_regs(e);
    ind_tail(e);
}
static void ind_tail(Em *e) {
    mov_mr(e, 1, MC(OFF_PC), RAX);
    uint64_t *cell = g_slot_ptr < g_slot_end ? g_slot_ptr++ : NULL;
    if (!cell) { g_fail = 1; return; }
    *cell = (uint64_t)&g_nocell;
    rex(e, 1, RCX, 0, 0, 0); B(e, 0x8B); B(e, 0x0D); D(e, (uint32_t)(int32_t)((uint8_t *)cell - (e->p + 4)));   // mov rcx, [cell]
    op_m(e, 0, 1, 0x3B, RAX, MB(RCX, 0), 0);                 // cmp rax, [rcx]
    uint8_t *jp = jcc32(e, CC_NE);
    op_m(e, 0, 0, 0xFF, 4, MB(RCX, 8), 0);                   // jmp [rcx + 8]
    patch(jp, e->p);
    mov_rr(e, 1, RCX, RAX); sh_ri(e, 1, S_SHR, RCX, 24);          // rcx = hslot(rax) * 16
    op_r(e, 0, 0, 0x69, RCX, RCX, 0); D(e, HMUL);
    mov_rr(e, 0, RDX, RAX); sh_ri(e, 0, S_SHR, RDX, 2);
    alu_rr(e, 0, A_XOR, RCX, RDX); alu_ri(e, 0, A_AND, RCX, (int32_t)(HSIZE - 1)); sh_ri(e, 1, S_SHL, RCX, 4);
    op_m(e, 0, 1, 0x3B, RAX, MBI(R12, RCX, 0, 0), 0);        // cmp rax, [r12 + rcx]
    jcc_to(e, CC_NE, g_exit_nolink);
    lea(e, 1, RCX, MBI(R12, RCX, 0, 0));
    rex(e, 1, RCX, 0, 0, 0); B(e, 0x89); B(e, 0x0D); D(e, (uint32_t)(int32_t)((uint8_t *)cell - (e->p + 4)));   // mov [cell], rcx
    op_m(e, 0, 0, 0xFF, 4, MB(RCX, 8), 0);                   // jmp [rcx + 8]
}
// A64RUN_JITSTATS=1: every helper site counts its calls (see report_stats)
typedef struct { uint64_t n; uint32_t in, kind; uint64_t pc; } HSite;
#define MAX_HSITES (1u << 18)
static HSite *g_hsites; static uint32_t g_nhsites;
static void count_site(Em *e, uint32_t in, uint64_t pc, int kind) {
    if (!g_stats || g_pass != 2 || !g_hsites || g_nhsites >= MAX_HSITES) return;
    HSite *s = &g_hsites[g_nhsites++];
    s->in = in; s->pc = pc; s->kind = (uint32_t)kind; s->n = 0;
    mov_ri(e, RAX, (uint64_t)&s->n); op_m(e, 0, 1, 0xFF, 0, MB(RAX, 0), 0);   // inc qword [rax]
}
// Calls fn(cpu, in, pc), the interpreter on one instruction: the cached registers are stored
// before and loaded again after (the helper may read or write any of them, and NZCV). From the
// argument setup to the end of the reload the CPU struct holds the registers (a window).
static int g_hlp;   // the instruction being translated became a helper call
static void emit_helper(Em *e, void *fn, uint32_t in, uint64_t pc) {
    g_hlp = 1;
    flags_read();
    count_site(e, in, pc, fn == (void *)a64_exec_fp ? 1 : 0);
    flush_regs(e);
    uint8_t *a = e->p;
    mov_rr(e, 1, RDI, RBX); mov_ri(e, RSI, in); mov_ri(e, RDX, pc);
    lea(e, 1, RAX, MB(RDX, 4)); mov_mr(e, 1, MC(OFF_PC), RAX);   // c->pc = pc + 4 before the call, as the
    call_abs(e, fn);                                             // helper sets it (a signal in its prologue)
    // An asynchronous signal arrived during the helper (and waits for an instruction boundary): the
    // CPU struct holds the complete state after this instruction, c->pc included, so leave the
    // block for the dispatcher, which delivers it. (Translated code never checks otherwise.)
    alu_m8i(e, A_CMP, MC(OFF_PEND), 0);
    jcc_to(e, CC_NE, g_exit_nolink);
    load_cached(e); vload_cached(e);
    win_add(a, e->p);
    if (g_pass == 2) g_nhelper++;
}

// ================================================================ translators
// Each returns 0 (translated, block continues), 1 (translated, block ended), -1 (use the
// interpreter helper; the block continues) or -2 (helper, then end the block). -1/-2 are only
// returned before anything was emitted.
// Xd = constant (Rd != 31)
static void set_x(Em *e, int Rd, uint64_t v) {
    int D = hx(Rd);
    if (D >= 0) { note_wr(Rd); mov_ri(e, D, v); }
    else { mov_ri(e, RAX, v); stx(e, RAX, Rd); }
}
static void set_xsp(Em *e, int Rd, uint64_t v) {
    int D = hreg(Rd);
    if (D >= 0) { note_wr(Rd); mov_ri(e, D, v); }
    else { mov_ri(e, RAX, v); stxsp(e, RAX, Rd); }
}
// A host register holding Xr / Xr-or-SP for reading: the cached one, or `t` loaded with it. With
// w = 0 a cached register's upper half is not cleared: the caller must only use 32-bit operations.
static int src_x(Em *e, int w, int r, int t) {
    int H = hx(r);
    if (H >= 0) { note_rd(r); return H; }
    ldx(e, w, t, r);
    return t;
}
static int src_sp(Em *e, int w, int r, int t) {
    int H = hreg(r);
    if (H >= 0) { note_rd(r); return H; }
    ldxsp(e, w, t, r);
    return t;
}
static int tr_dpimm(Em *e, int *hf, uint32_t in, uint64_t pc) {
    int sf = BIT(in, 31), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    switch (BITS(in, 25, 23)) {
    case 0: case 1: { // ADR / ADRP
        uint64_t imm = (BITS(in, 23, 5) << 2) | BITS(in, 30, 29);
        uint64_t v = BIT(in, 31) ? (pc & ~0xfffull) + (sext(imm, 21) << 12) : pc + sext(imm, 21);
        if (Rd != 31) set_x(e, Rd, v);
        g_keep = 1;
        return 0;
    }
    case 2: { // ADD/SUB immediate
        int op = BIT(in, 30), S = BIT(in, 29);
        int32_t imm = (int32_t)(BITS(in, 21, 10) << (BIT(in, 22) ? 12 : 0));
        if (!S && Rd == 31 && Rn == 31 && !imm && sf) return 0;   // mov sp, sp
        if (!S) {                                                  // lea: the host flags survive
            int N = src_sp(e, sf, Rn, RAX), D = hreg(Rd);
            if (D < 0) D = RAX;
            if (imm || !sf || D != N) lea(e, sf, D, MB(N, op ? -imm : imm));
            stxsp(e, D, Rd);
            g_keep = 1;
            return 0;
        }
        int N = src_sp(e, sf, Rn, RAX);
        if (Rd == 31 && op) alu_ri(e, sf, A_CMP, N, imm);          // CMP
        else {
            int D = hx(Rd) == N ? N : RAX;                          // in place, or built in RAX
            if (D != N || (!sf && D == RAX)) mov_rr(e, sf, D, N);
            alu_ri(e, sf, op ? A_SUB : A_ADD, D, imm);
            stx(e, D, Rd);
        }
        store_flags(e, op); *hf = op ? HF_SUB : HF_ADD;
        return 0;
    }
    case 4: { // logical immediate
        int opc = BITS(in, 30, 29); uint64_t imm;
        if (!a64_decode_bitmasks(BIT(in, 22), BITS(in, 15, 10), BITS(in, 21, 16), 1, sf ? 64 : 32, &imm, NULL)) return -1;
        int aop = opc == 1 ? A_OR : opc == 2 ? A_XOR : A_AND;
        int big = sf && (int64_t)imm != (int32_t)imm;
        if (opc == 3 && Rd == 31) {                                 // TST
            int N = src_x(e, sf, Rn, RAX);
            if (big) { mov_ri(e, RCX, imm); test_rr(e, 1, N, RCX); }
            else { op_r(e, 0, sf, 0xF7, 0, N, 0); D(e, (uint32_t)imm); }   // test r, imm32
            store_flags(e, 0); *hf = HF_ADD;
            return 0;
        }
        if (opc == 1 && Rn == 31) {                                 // MOV (bitmask immediate)
            if (sf) set_xsp(e, Rd, imm); else set_xsp(e, Rd, (uint32_t)imm);
            g_keep = 1;
            return 0;
        }
        int D = opc == 3 ? hx(Rd) : hreg(Rd);
        if (D < 0 || Rn != Rd || Rn == 31) D = RAX;                 // in place, or built in RAX
        if (D == RAX) ldx(e, sf, D, Rn); else note_rd(Rn);
        if (big) { mov_ri(e, RCX, imm); alu_rr(e, 1, aop, D, RCX); }
        else alu_ri(e, sf, aop, D, (int32_t)imm);
        if (opc == 3) { store_flags(e, 0); stx(e, D, Rd); *hf = HF_ADD; }
        else stxsp(e, D, Rd);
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
            set_x(e, Rd, r);
            g_keep = 1;
        } else {
            uint64_t mask = ~(0xffffull << (hw * 16));
            ldx(e, sf, RAX, Rd);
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
            ldx(e, sf, RCX, Rd); and_const(e, sf, RCX, ~K & mm, RDX);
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

// ================================================================ host calls
// A guest call into a native function normally leaves translated code: the dispatcher (jit_run)
// sees a pc outside guest code and calls bridge_host_call. Two shortcuts keep it inside:
// - Host thunks: once the dispatcher has called a host function a few times, the function's
//   address gets an entry in the block table whose code is a thunk: it makes the call and goes on
//   at x30 like a return. Indirect branches (the BR x16 of an import stub, BLR to a function
//   pointer) find it inline, as they find blocks.
// - Direct calls: a BL (or B, a tail call) to an import stub (adrp x16; ldr x16, [x16, #off];
//   br x16) whose pointer is bound to a host function is translated into the call itself: the
//   pointer is loaded and compared at run time (a rebinding takes the stub path), x30 and x16 are
//   set as the stub would leave them, the cached registers the block changed are stored, and the
//   call goes to bridge_host_call - or, for the pure functions with a call plan (bridge.c), straight
//   to the native function with the arguments loaded from the CPU struct. After it the block exits
//   to pc + 4 (chained), or to x30 if a special function changed it.
// In both, the CPU struct holds the guest state for the whole call (a window for jit_fix_pc), so
// signals, faults in native code, callbacks into guest code (nested levels run on their own CPU
// structs and host frames), native exceptions (caught in bridge_host_call, which redirects pc:
// the code then leaves through g_exit_nolink) and thread switches see what they would see with the
// dispatcher. The pure functions never throw or call back, so they need no exception frame.
static const int g_argreg[6] = { RDI, RSI, RDX, RCX, R8, R9 };
static uint64_t g_nthunk_made, g_ndirect_sites;
// The call: CPU struct current, c->pc = fn. Falls through when the guest goes on at x30.
static void emit_host_body(Em *e, uint64_t fn) {
    const HostPlan *hp = bridge_host_plan(fn);
    uint8_t *jgen = NULL;
    if (hp && hp->pure) {
        if (hp->fp) {                                         // guest FP mode not the default: generic
            op_m(e, 0, 0, 0x8B, RAX, MC(OFF_FPCR), 0);        // mov eax, [fpcr]
            alu_ri(e, 0, A_AND, RAX, (int32_t)A64_FPCR_HOST);
            mov_ri(e, RCX, (uint64_t)&a64_fpcr_touched);
            alu_rm(e, 0, A_OR, RAX, MB(RCX, 0));
            jgen = jcc32(e, CC_NE);
        }
        for (int k = 0; k < hp->nint; k++) mov_rm(e, 1, g_argreg[k], MX(k));
        for (int k = 0; k < hp->nflt; k++) movq_xm(e, k, MC(OFF_VR(k)));
        mov_ri(e, RAX, fn); op_r(e, 0, 0, 0xFF, 2, RAX, 0);   // call rax
        switch (hp->ret) {
        case PR_VOID: break;
        case PR_F64: movq_mx(e, MC(OFF_VR(0)), 0); mov_mi64z(e, MC(OFF_VR(0) + 8)); break;
        case PR_F32: movd_mx(e, MC(OFF_VR(0)), 0); op_m(e, 0, 0, 0xC7, 0, MC(OFF_VR(0) + 4), 0); D(e, 0); mov_mi64z(e, MC(OFF_VR(0) + 8)); break;
        default:
            switch (hp->ret) {
            case PR_I32S: movsxd_rr(e, RAX, RAX); break;
            case PR_I32U: mov_rr(e, 0, RAX, RAX); break;
            case PR_I16S: movsx_rr16(e, 1, RAX, RAX); break;
            case PR_I16U: op_r(e, 0, 0, 0x0FB7, RAX, RAX, 0); break;
            case PR_I8S: movsx_rr8(e, 1, RAX, RAX); break;
            case PR_I8U: op_r(e, 0, 0, 0x0FB6, RAX, RAX, 1); break;
            default: break;
            }
            mov_mr(e, 1, MX(0), RAX);
        }
        if (!jgen) return;
        uint8_t *jdone = jmp32(e);
        patch(jgen, e->p);
        mov_rr(e, 1, RDI, RBX); mov_ri(e, RSI, fn); call_abs(e, (void *)bridge_host_call);
        test_rr(e, 0, RAX, RAX);
        uint8_t *jr = jcc32(e, CC_NE);                         // pc redirected (an exception)
        patch(jdone, e->p);
        uint8_t *jok = jmp32(e);
        patch(jr, e->p);
        mov_rm(e, 1, RAX, MC(OFF_PC)); ind_tail(e);
        patch(jok, e->p);
        return;
    }
    if (hp && hp->stub) { mov_rr(e, 1, RDI, RBX); mov_ri(e, RSI, (uint64_t)hp); call_abs(e, (void *)a64_plan_entry); }
    else { mov_rr(e, 1, RDI, RBX); mov_ri(e, RSI, fn); call_abs(e, (void *)bridge_host_call); }
    test_rr(e, 0, RAX, RAX);
    uint8_t *jr = jcc32(e, CC_E);
    // pc redirected: a guest method (objc_msgSend), our own stub, a longjmp or an exception
    // unwinding. Go there as an indirect branch does (this site's last target is checked first).
    mov_rm(e, 1, RAX, MC(OFF_PC)); ind_tail(e);
    patch(jr, e->p);
}
// The import stub at t: the address of its pointer (adrp x16, page; ldr x16, [x16, #off]; br x16),
// and the host function it is bound to now. 0 if t is not such a stub or not bound to host code.
static int host_stub_target(uint64_t t, uint64_t *got, uint64_t *fn) {
    Image *im = image_for_code(t);
    if (!im || t < im->text_lo || t + 12 > im->text_hi || (t & 3)) return 0;
    const uint32_t *p = (const uint32_t *)t;
    if ((p[0] & 0x9f00001f) != 0x90000010 || (p[1] & 0xffc003ff) != 0xf9400210 || p[2] != 0xd61f0200) return 0;
    uint64_t imm = ((uint64_t)BITS(p[0], 23, 5) << 2) | BITS(p[0], 30, 29);
    uint64_t a = (t & ~0xfffull) + (sext(imm, 21) << 12) + BITS(p[1], 21, 10) * 8;
    if (!image_for_addr(a)) return 0;
    uint64_t v = __atomic_load_n((uint64_t *)a, __ATOMIC_RELAXED);
    if (!v || v == A64_MAGIC_RET || image_for_code(v) || bridge_guest_for_stub(v)) return 0;
    *got = a; *fn = v;
    return 1;
}
static void emit_direct_host(Em *e, uint64_t t, uint64_t got, uint64_t fn, int link, uint64_t pc) {
    flags_read();
    mov_ri(e, RAX, got); mov_rm(e, 1, RAX, MB(RAX, 0));
    mov_ri(e, RCX, fn); alu_rr(e, 1, A_CMP, RAX, RCX);
    uint8_t *j = jcc32(e, CC_E);
    exit_direct(e, t);                                          // rebound since: through the stub
    patch(j, e->p);
    stx(e, RCX, 16);                                            // x16 as the stub leaves it
    flush_regs(e);
    uint32_t sd = g_dirty, svd = g_vdirty;
    g_dirty = g_vdirty = 0;                                     // from here on the CPU struct is current
    uint8_t *w = e->p;
    mov_mr(e, 1, MC(OFF_PC), RCX);
    const HostPlan *hp = bridge_host_plan(fn);
    emit_host_body(e, fn);
    if (!link) { mov_rm(e, 1, RAX, MX(30)); exit_indirect(e); }
    else if (hp && hp->pure && !hp->fp) exit_direct(e, pc + 4);
    else {                                                      // a special function may have changed x30
        mov_rm(e, 1, RAX, MX(30)); mov_ri(e, RCX, pc + 4); alu_rr(e, 1, A_CMP, RAX, RCX);
        uint8_t *jn = jcc32(e, CC_NE);
        exit_direct(e, pc + 4);
        patch(jn, e->p);
        exit_indirect(e);
    }
    win_add(w, e->p);
    g_dirty = sd; g_vdirty = svd;
    if (g_pass == 2) g_ndirect_sites++;
}

static int tr_branch(Em *e, int hf_in, uint32_t in, uint64_t pc) {
    uint32_t top6 = in >> 26;
    if (top6 == 0x05 || top6 == 0x25) {                                   // B, BL
        uint64_t t = pc + sext(BITS(in, 25, 0) << 2, 28), got, fn;
        if (top6 == 0x25) { mov_ri(e, RAX, pc + 4); stx(e, RAX, 30); }
        if (g_direct && host_stub_target(t, &got, &fn)) emit_direct_host(e, t, got, fn, top6 == 0x25, pc);
        else exit_direct(e, t);
        return 1;
    }
    if ((in >> 24) == 0x54) {                                           // B.cond, BC.cond (the hinted form runs the same)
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
        int set = CC_NE;                                              // the condition that means "bit set" / "nonzero"
        note_rd(Rt);
        int H = hx(Rt);
        if (tb) {
            int bit = (BIT(in, 31) << 5) | BITS(in, 23, 19);
            if (H < 0) test_m8i(e, MC(OFF_X(Rt) + bit / 8), (uint8_t)(1u << (bit & 7)));
            else if (bit < 32) { op_r(e, 0, 0, 0xF7, 0, H, 0); D(e, 1u << bit); }          // test r32, imm32
            else { op_r(e, 0, 1, 0x0FBA, 4, H, 0); B(e, (uint8_t)bit); set = CC_B; }      // bt r64, bit: CF
        } else if (H >= 0) test_rr(e, BIT(in, 31), H, H);
        else alu_mi(e, BIT(in, 31), A_CMP, MX(Rt), 0);
        jcc_exit(e, nz ? set : set ^ 1, t);
        exit_direct(e, pc + 4);
        return 1;
    }
    uint32_t bk = in & 0xfffffc1f;
    if (bk == 0xd61f0000 || bk == 0xd63f0000 || bk == 0xd65f0000) {      // BR, BLR, RET
        ldx(e, 1, RAX, BITS(in, 9, 5));
        if (bk == 0xd63f0000) { mov_ri(e, RCX, pc + 4); stx(e, RCX, 30); }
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
            if (opc == 1 && Rn == 31 && !N && !amt) {                 // MOV (register)
                int D = hx(Rd), M = hx(Rm);
                if (D >= 0 && M >= 0) { note_rd(Rm); note_wr(Rd); mov_rr(e, sf, D, M); }
                else if (D >= 0) ldx(e, sf, D, Rm), note_wr(Rd);
                else { ldx(e, sf, RCX, Rm); stx(e, RCX, Rd); }
                g_keep = 1;
                return 0;
            }
            int M;
            if (!amt && !N && hx(Rm) >= 0) M = src_x(e, sf, Rm, RCX);
            else {
                ldx(e, sf, RCX, Rm); sh_type(e, sf, type, RCX, amt);
                if (N) not_r(e, sf, RCX);
                M = RCX;
            }
            if (Rn == 31 && opc != 3) {
                if (opc == 0) mov_ri(e, RCX, 0), M = RCX;
                if (M != RCX && !sf) { mov_rr(e, 0, RCX, M); M = RCX; }
                stx(e, M, Rd);
                return 0;
            }
            int aop = opc == 1 ? A_OR : opc == 2 ? A_XOR : A_AND;
            if (opc == 3 && Rd == 31) {                                // TST
                int Nn = src_x(e, sf, Rn, RAX);
                test_rr(e, sf, Nn, M);
                store_flags(e, 0); *hf = HF_ADD;
                return 0;
            }
            int D = hx(Rd);
            if (D < 0 || D == M || Rn != Rd) D = RAX;                  // in place, or built in RAX
            if (D == RAX) ldx(e, sf, D, Rn); else note_rd(Rn);
            alu_rr(e, sf, aop, D, M);
            if (opc == 3) { store_flags(e, 0); *hf = HF_ADD; }
            stx(e, D, Rd);
            return 0;
        }
        int op = BIT(in, 30), S = BIT(in, 29);
        if (!BIT(in, 21)) { // add/sub (shifted register)
            int type = BITS(in, 23, 22), amt = BITS(in, 15, 10) & (sf ? 63 : 31);
            if (Rd == 31 && !S) return 0;
            int M;
            if (!amt && hx(Rm) >= 0) M = src_x(e, sf, Rm, RCX);
            else { ldx(e, sf, RCX, Rm); sh_type(e, sf, type, RCX, amt); M = RCX; }
            if (S && op && Rd == 31) {                                 // CMP
                int Nn = src_x(e, sf, Rn, RAX);
                alu_rr(e, sf, A_CMP, Nn, M);
            } else if (!S && !op && Rn != 31 && hx(Rd) >= 0) {          // ADD: lea (flags survive)
                int Nn = src_x(e, sf, Rn, RAX);
                note_wr(Rd);
                lea(e, sf, hx(Rd), MBI(Nn, M, 0, 0));
                g_keep = M != RCX || !amt;                             // (a shift clobbered the flags)
            } else {
                int D = hx(Rd);
                if (D < 0 || D == M || Rn != Rd) D = RAX;              // in place, or built in RAX
                if (D == RAX) ldx(e, sf, D, Rn); else note_rd(Rn);
                alu_rr(e, sf, op ? A_SUB : A_ADD, D, M);
                stx(e, D, Rd);
            }
            if (S) { store_flags(e, op); *hf = op ? HF_SUB : HF_ADD; }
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
        flags_read();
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
            g_keep = cc_host(hf_in, cond) >= 0;
            int cc = cond_cc(e, hf_in, cond);
            cmov_rr(e, sf, cc ^ 1, RAX, RCX);
        } else g_keep = 1;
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
            ldsx32(e, RAX, Rn);
            ldsx32(e, RCX, Rm);
        } else { ldx(e, 0, RAX, Rn); ldx(e, 0, RCX, Rm); }  // UMADDL/UMSUBL
        imul_rr(e, w, RAX, RCX);
        if (Ra != 31) {
            if (o0) { ldx(e, w, RDX, Ra); alu_rr(e, w, A_SUB, RDX, RAX); mov_rr(e, 1, RAX, RDX); }
            else alu_rx(e, w, A_ADD, RAX, Ra);
        } else if (o0) neg_r(e, w, RAX);
        stx(e, RAX, Rd);
        return 0;
    }
    return -1;
}

// Base register of an access: a cached guest register is used in place (copy: into RCX instead).
static int base_reg(Em *e, int Rn, int copy) {
    int H = hreg(Rn);
    if (H >= 0 && !copy) { note_rd(Rn); return H; }
    ldxsp(e, 1, RCX, Rn);
    return RCX;
}
static void writeback(Em *e, int base, int Rn, int32_t imm) {
    if (base != RCX) { note_wr(Rn); lea(e, 1, base, MB(base, imm)); }
    else { lea(e, 1, RCX, MB(RCX, imm)); stxsp(e, RCX, Rn); }
}
// store the low `bytes` of Xt (XZR: 0)
static void st_x(Em *e, Mem m, int Rt, int bytes) {
    int H = hx(Rt);
    if (H >= 0) { note_rd(Rt); st_n(e, m, H, bytes); }
    else { ldx(e, 1, RAX, Rt); st_n(e, m, RAX, bytes); }
}
static int tr_simd_ldst(Em *e, uint32_t in);
static int tr_ldst(Em *e, uint32_t in, uint64_t pc) {
    int V = BIT(in, 26);
    if ((in & 0xbe000000) == 0x0c000000) return tr_simd_ldst(e, in);    // LD1 ST1 LD4 LD1R ...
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
        int wb = mode == 1 || mode == 3;
        // a cached base is used in place unless a load with writeback also writes it
        int base = base_reg(e, Rn, wb && L && !V && (Rt == Rn || Rt2 == Rn));
        if (!V) {
            if (L) {
                if (opc == 1) { ld_sx64(e, RAX, MB(base, d), 4); ld_sx64(e, RDX, MB(base, d + bytes), 4); }
                else { ld_zx(e, RAX, MB(base, d), bytes); ld_zx(e, RDX, MB(base, d + bytes), bytes); }
                stx(e, RAX, Rt); stx(e, RDX, Rt2);
            } else {
                st_x(e, MB(base, d), Rt, bytes);
                st_x(e, MB(base, d + bytes), Rt2, bytes);
            }
        } else {
            if (L) { vld(e, 0, MB(base, d), bytes); vld(e, 1, MB(base, d + bytes), bytes); vset(e, Rt, 0); vset(e, Rt2, 1); }
            else { vst(e, MB(base, d), Rt, bytes); vst(e, MB(base, d + bytes), Rt2, bytes); }
        }
        if (wb) writeback(e, base, Rn, off);
        g_keep = 1;
        return 0;
    }
    if (op == 7) {                                                        // load/store register
        int size = BITS(in, 31, 30), opc = BITS(in, 23, 22);
        int scale = (V && size == 0 && (opc & 2)) ? 4 : size, bytes = 1 << scale;
        int lse = !BIT(in, 24) && BIT(in, 21) && !BITS(in, 11, 10);    // atomics: bits 23:22 are A and R
        if (!V && size == 3 && opc == 3 && !lse) return -1;
        Mem m; int wb = 0; int32_t wbimm = 0, base;
        // a load with writeback whose base is also the destination copies the base first
        int conflict = !V && opc != 0 && Rt == Rn;
        g_keep = 1;
        if (BIT(in, 24)) { base = base_reg(e, Rn, 0); m = MB(base, (int32_t)(BITS(in, 21, 10) << scale)); }
        else if (!BIT(in, 21)) {
            int32_t imm = (int32_t)sext(BITS(in, 20, 12), 9);
            int mode = BITS(in, 11, 10);
            wb = mode == 1 || mode == 3;
            base = base_reg(e, Rn, wb && conflict);
            if (mode == 1) { m = MB(base, 0); wbimm = imm; }
            else if (mode == 3) { m = MB(base, imm); wbimm = imm; }
            else m = MB(base, imm);
        } else if (BITS(in, 11, 10) == 2) {
            int sh = BIT(in, 12) ? scale : 0, Rm = BITS(in, 20, 16), opt = BITS(in, 15, 13);
            base = base_reg(e, Rn, 0);
            int H = hx(Rm);
            if (H >= 0 && (opt == 3 || opt == 7) && sh <= 3) { note_rd(Rm); m = MBI(base, H, sh, 0); }
            else {
                ld_ext(e, RDX, Rm, opt);
                if (sh > 3) { sh_ri(e, 1, S_SHL, RDX, sh); sh = 0; g_keep = 0; }
                m = MBI(base, RDX, sh, 0);
            }
        } else if (BITS(in, 11, 10) == 0 && !V) {                         // LSE atomics
            int o3 = BIT(in, 15), aop = BITS(in, 14, 12), Rs = BITS(in, 20, 16), rop = o3 ? (aop == 4 ? -1 : 8) : aop;
            if (rop > 3 && rop != 8 && rop != -1) return -1;              // LDSMAX/LDSMIN/LDUMAX/LDUMIN
            ldxsp(e, 1, RCX, Rn);
            Mem a = MB(RCX, 0);
            g_keep = rop == -1 || rop == 8;
            if (rop == -1) ld_zx(e, RAX, a, bytes);                       // LDAPR
            else if (rop == 0 || rop == 8) {                              // LDADD (lock xadd), SWP (xchg)
                ldx(e, 1, RAX, Rs);
                if (rop == 0) sized_rm(e, 1, 0x0FC0, 0x0FC1, RAX, a, bytes);
                else sized_rm(e, 0, 0x86, 0x87, RAX, a, bytes);
                zx_r(e, RAX, bytes);
            } else {                                                      // LDCLR LDEOR LDSET: cmpxchg loop
                ldx(e, 1, R11, Rs);
                if (rop == 1) not_r(e, 1, R11);
                ld_zx(e, RAX, a, bytes);
                uint8_t *loop = e->p;
                mov_rr(e, 1, RDX, RAX);
                alu_rr(e, 1, rop == 2 ? A_XOR : rop == 1 ? A_AND : A_OR, RDX, R11);
                sized_rm(e, 1, 0x0FB0, 0x0FB1, RDX, a, bytes);
                jcc_to(e, CC_NE, loop);
            }
            stx(e, RAX, Rt);
            return 0;
        } else return -1;                                                 // LDRAA/LDRAB, unallocated
        if (!V) {
            int dst = hx(Rt) >= 0 ? hx(Rt) : RAX;                        // load straight into a cached Rt
            if (opc == 0) st_x(e, m, Rt, bytes);
            else if (opc == 1) { ld_zx(e, dst, m, bytes); stx(e, dst, Rt); }
            else if (size == 3 && opc == 2) { /* PRFM */ }
            else if (opc == 2) { ld_sx64(e, dst, m, bytes); stx(e, dst, Rt); }
            else { ld_sx32(e, dst, m, bytes); stx(e, dst, Rt); }
        } else {
            if (opc & 1) vmem_ld(e, Rt, m, bytes);
            else vst(e, m, Rt, bytes);
        }
        if (wb) writeback(e, base, Rn, wbimm);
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
static uint8_t *g_kpool;   // 16-byte constants (see jit_init)
enum { K_ABSD = 0, K_MND = 16, K_ABSS = 32, K_MNS = 48, K_70 = 64, K_10 = 80, K_20 = 96, K_30 = 112, K_40 = 128,
       K_LD4B = 144, K_LD4H = 160, K_XTNB = 176, K_XTNH = 192, K_MND2 = 208, K_SGND = 224, K_SGNS = 240, K_0F = 256, K_POP = 272, KPOOL_SIZE = 288 };
enum { X0, X1, X2, X3, X4 };
// SSE op xmm(reg), xmm(rm) / memory; pfx: 0, 0x66, 0xF2, 0xF3
static void sse_rr(Em *e, int pfx, uint32_t o, int x, int y) { op_r(e, pfx, 0, o, x, y, 0); }
static void sse_rm(Em *e, int pfx, uint32_t o, int x, Mem m) { op_m(e, pfx, 0, o, x, m, 0); }
static void sse_rip(Em *e, int pfx, uint32_t o, int x, const void *t) {
    if (pfx) B(e, (uint8_t)pfx);
    rex(e, 0, x, 0, 0, 0); opc(e, o); B(e, (uint8_t)(0x05 | ((x & 7) << 3)));
    D(e, (uint32_t)(int32_t)((const uint8_t *)t - (e->p + 4)));
}
static void pshufd(Em *e, int x, int y, int imm) { sse_rr(e, 0x66, 0x0F70, x, y); B(e, (uint8_t)imm); }
// op x, Vr: the cache register, or Vr in memory (only for ops that read 64 bits or less of memory)
static void sse_rv(Em *e, int pfx, uint32_t o, int x, int r) {
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) sse_rr(e, pfx, o, x, X); else sse_rm(e, pfx, o, x, MC(OFF_VR(r)));
}
// VEX.128.66.0F38 FMA3 op d, s1, s2 (w: double): the 231 forms compute d = d +- s1*s2
static void vex_fma(Em *e, int w, uint8_t o, int d, int s1, int s2) {
    B(e, 0xC4); B(e, (uint8_t)(((d & 8) ? 0 : 0x80) | 0x40 | ((s2 & 8) ? 0 : 0x20) | 0x02));
    B(e, (uint8_t)((w ? 0x80 : 0) | ((~s1 & 15) << 3) | 0x01)); B(e, o); B(e, (uint8_t)(0xC0 | ((d & 7) << 3) | (s2 & 7)));
}
// cold code: slow paths run out of line after the block (g_cold), so the main path stays short
enum { COLD_SLOW, COLD_EXIT, COLD_DEOPT };
#define MAX_COLD (2 * BLOCK_MAX + 8)
typedef struct { uint8_t *jmp[8]; uint8_t *ret; uint32_t in; uint64_t pc; int nj, kind, idx; } Cold;
static Cold g_cold[MAX_COLD]; static int g_ncold, g_cur_slow;
static uint32_t g_coldtab[2 * MAX_COLD]; static int g_ncoldtab;
static int cold_new(uint32_t in, uint64_t pc, int kind) {
    if (g_ncold == MAX_COLD) { g_fail = 1; g_ncold = 0; }
    Cold *c = &g_cold[g_ncold];
    c->nj = 0; c->in = in; c->pc = pc; c->kind = kind; c->idx = g_cur_i; c->ret = NULL;
    return g_ncold++;
}
static void cold_jcc(Em *e, int k, int cc) {
    Cold *c = &g_cold[k];
    uint8_t *j = cc < 0 ? jmp32(e) : jcc32(e, cc);
    if (c->nj == 8) { g_fail = 1; return; }
    c->jmp[c->nj++] = j;
}
static void emit_cold(Em *e, uint8_t *code) {
    int save = g_cur_i;
    g_ncoldtab = 0;
    for (int k = 0; k < g_ncold; k++) {
        Cold *c = &g_cold[k];
        g_cur_i = c->idx;
        g_coldtab[g_ncoldtab++] = (uint32_t)(e->p - code); g_coldtab[g_ncoldtab++] = (uint32_t)c->idx;
        for (int i = 0; i < c->nj; i++) patch(c->jmp[i], e->p);
        emit_helper(e, (void *)a64_exec_fp, c->in, c->pc);
        if (c->kind == COLD_SLOW) jmp_to(e, c->ret);
        else if (c->kind == COLD_EXIT) exit_direct(e, c->pc + 4);
        else { mov_ri(e, RAX, c->pc + 4); mov_mr(e, 1, MC(OFF_PC), RAX); mov_ri(e, RAX, 1); jmp_to(e, g_exit_link); }   // 1: interpret on
    }
    g_ncold = 0;
    g_cur_i = save;
}
static void fp_guard(Em *e, uint32_t in, uint64_t pc) {
    if (g_fpg) return;
    int k = cold_new(in, pc, COLD_DEOPT);
    op_m(e, 0, 0, 0xF7, 0, MC(OFF_FPCR), 0); D(e, A64_FPCR_HOST);          // test dword [fpcr], FZ|RMode
    cold_jcc(e, k, CC_NE);
    op_m(e, 0, 0, 0x0FAE, 3, MB(RSP, 0), 0);                               // stmxcsr [rsp] (our slot, see jit_init)
    op_m(e, 0, 0, 0xF7, 0, MB(RSP, 0), 0); D(e, 0xE040);                   // RC, FTZ, DAZ all clear?
    cold_jcc(e, k, CC_NE);
    g_fpg = 1;
}
// jumps to the slow path of the current instruction (helper, then back after it)
static void to_slow(Em *e, int cc) {
    if (g_cur_slow < 0) g_cur_slow = cold_new(0, 0, COLD_SLOW);
    cold_jcc(e, g_cur_slow, cc);
}
static void slow_tail(Em *e, uint32_t in, uint64_t pc) {
    if (g_cur_slow < 0) return;
    Cold *c = &g_cold[g_cur_slow];
    c->in = in; c->pc = pc; c->ret = e->p;
    g_cur_slow = -1;
}
static void nan_in(Em *e, int dbl, int x) { sse_rr(e, dbl ? 0x66 : 0, 0x0F2E, x, x); to_slow(e, CC_P); }   // ucomis x, x
// xmm0 holds a scalar result: not NaN and not +-min normal (else the slow path). A NaN input gives
// a NaN result for every operation this is used for, so inputs need no check.
static void res_check_s(Em *e, int dbl) {
    nan_in(e, dbl, X0);
    movd_rx(e, dbl, RAX, X0); alu_rr(e, dbl, A_ADD, RAX, RAX);              // drop the sign
    if (dbl) { rex(e, 1, RAX, 0, 0, 0); B(e, 0x3B); B(e, 0x05); D(e, (uint32_t)(int32_t)(g_kpool + K_MND2 - (e->p + 4))); }   // cmp rax, [2 * min normal]
    else alu_ri(e, 0, A_CMP, RAX, 0x01000000);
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
static void res_nan_v(Em *e, int dbl) {   // xmm0: no lane NaN (results that cannot be +-min normal)
    int p = dbl ? 0x66 : 0;
    sse_rr(e, 0, 0x0F28, X3, X0); sse_rr(e, p, 0x0FC2, X3, X3); B(e, 3);
    op_r(e, p, 0, 0x0F50, RAX, X3, 0); test_rr(e, 0, RAX, RAX); to_slow(e, CC_NE);
}
// inputs x and y (vectors): no lane NaN
static void nan_in_v(Em *e, int dbl, int x, int y) {
    int p = dbl ? 0x66 : 0;
    sse_rr(e, 0, 0x0F28, X3, x); sse_rr(e, p, 0x0FC2, X3, y); B(e, 3);
    op_r(e, p, 0, 0x0F50, RAX, X3, 0); test_rr(e, 0, RAX, RAX); to_slow(e, CC_NE);
}
// x = Vr with its low single/double valid (the upper bits may be anything)
static void ld_s(Em *e, int dbl, int x, int r) {
    vnote_rd(r);
    int X = g_vmap[r];
    if (X >= 0) movaps_rr(e, x, X);
    else if (dbl) movq_xm(e, x, MC(OFF_VR(r))); else movd_xm(e, x, MC(OFF_VR(r)));
}
// Vd = the scalar in x (zero-extended)
static void st_s(Em *e, int dbl, int r, int x) { if (dbl) vputq(e, 0, r, x); else vput32(e, r, x); }
static uint64_t fp_imm(int dbl, int imm8) {   // VFPExpandImm
    uint64_t s = imm8 >> 7, b6 = (imm8 >> 6) & 1, lo = imm8 & 0x3f;
    if (dbl) return s << 63 | (uint64_t)(!b6) << 62 | (b6 ? 0xffull : 0) << 54 | lo << 48;
    return s << 31 | (uint64_t)(!b6) << 30 | (b6 ? 0x1full : 0) << 25 | lo << 19;
}
// Vd = xmm0 (Q = 0: the upper 64 bits cleared)
static void vldq(Em *e, int Q, int x, int r) { vloadq(e, Q, x, r); }
static void vstq(Em *e, int Q, int r) { vputq(e, Q, r, X0); }
// x = the low (hi = 0) or high half of Vr, each lane widened (U: zero-extended) from 8 << es bits
static void ext_half(Em *e, int x, int r, int hi, int U, int es) {
    static const uint32_t zx[3] = { 0x0F3830, 0x0F3833, 0x0F3835 }, sx[3] = { 0x0F3820, 0x0F3823, 0x0F3825 };
    uint32_t o = U ? zx[es] : sx[es];
    vnote_rd(r);
    int X = g_vmap[r];
    if (X < 0) sse_rm(e, 0x66, o, x, MC(OFF_VR(r) + 8 * hi));
    else if (!hi) sse_rr(e, 0x66, o, x, X);
    else { pshufd(e, x, X, 0xEE); sse_rr(e, 0x66, o, x, x); }
}
static const uint32_t P_ADD[4] = { 0x0FFC, 0x0FFD, 0x0FFE, 0x0FD4 }, P_SUB[4] = { 0x0FF8, 0x0FF9, 0x0FFA, 0x0FFB };
// x0 = broadcast of the low 8 << es bits of rax
static void bcast_rax(Em *e, int es) {
    if (es == 0) { zx_r(e, RAX, 1); op_r(e, 0, 0, 0x69, RAX, RAX, 0); D(e, 0x01010101); }
    else if (es == 1) { zx_r(e, RAX, 2); op_r(e, 0, 0, 0x69, RAX, RAX, 0); D(e, 0x00010001); }
    if (es == 3) { movd_xrw(e, 1, X0, RAX); sse_rr(e, 0x66, 0x0F6C, X0, X0); }   // movq, punpcklqdq
    else { movd_xrw(e, 0, X0, RAX); pshufd(e, X0, X0, 0); }
}
// x0 = the 64-bit constant v in both halves
static void vconst(Em *e, int x, uint64_t v) {
    if (!v) { sse_rr(e, 0x66, 0x0FEF, x, x); return; }
    if (v == ~0ull) { sse_rr(e, 0x66, 0x0F76, x, x); return; }
    mov_ri(e, RAX, v); movd_xrw(e, 1, x, RAX); sse_rr(e, 0x66, 0x0F6C, x, x);
}
static uint64_t simd_imm(int op, int cmode, uint64_t imm8, int *ok) {   // AdvSIMDExpandImm
    *ok = 1;
    switch (cmode >> 1) {
    case 0: return imm8 * 0x0000000100000001ull;
    case 1: return (imm8 << 8) * 0x0000000100000001ull;
    case 2: return (imm8 << 16) * 0x0000000100000001ull;
    case 3: return (imm8 << 24) * 0x0000000100000001ull;
    case 4: return imm8 * 0x0001000100010001ull;
    case 5: return (imm8 << 8) * 0x0001000100010001ull;
    case 6: return (cmode & 1) ? ((imm8 << 16) | 0xffff) * 0x0000000100000001ull : ((imm8 << 8) | 0xff) * 0x0000000100000001ull;
    default:
        if (!(cmode & 1) && !op) return imm8 * 0x0101010101010101ull;
        if (!(cmode & 1) && op) { uint64_t r = 0; for (int i = 0; i < 8; i++) if (BIT(imm8, i)) r |= 0xffull << (8 * i); return r; }
        if ((cmode & 1) && !op) return fp_imm(0, (int)imm8) * 0x0000000100000001ull;
        return fp_imm(1, (int)imm8);
    }
}
static int cc_host(int hf, int cond);
// x = ~x
static void pnot(Em *e, int x, int t) { sse_rr(e, 0x66, 0x0F76, t, t); sse_rr(e, 0x66, 0x0FEF, x, t); }
// Advanced SIMD integer instructions (bit-exact by construction: no FPCR or FPSR involvement)
static int tr_simd_int(Em *e, uint32_t in, uint64_t pc) {
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    int Q = BIT(in, 30), size = BITS(in, 23, 22), U = BIT(in, 29);
    (void)pc;
    if (!g_has_sse41) return -1;
    if ((in & 0x9f200400) == 0x0e200400) {                                   // three same
        int opc5 = BITS(in, 15, 11);
        if (opc5 == 0x03) {                                                 // AND BIC ORR ORN EOR BSL BIT BIF
            vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
            switch (U * 4 + size) {
            case 0: sse_rr(e, 0x66, 0x0FDB, X0, X1); break;                                     // n & m
            case 1: sse_rr(e, 0x66, 0x0FDF, X1, X0); sse_rr(e, 0, 0x0F28, X0, X1); break;      // n & ~m
            case 2: sse_rr(e, 0x66, 0x0FEB, X0, X1); break;                                     // n | m
            case 3: pnot(e, X1, X2); sse_rr(e, 0x66, 0x0FEB, X0, X1); break;                   // n | ~m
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
        if (size == 3 && !Q) return -1;
        uint32_t o = 0; int post = 0;   // post: 1 invert, 2 accumulate into Vd, 3 subtract from Vd
        static const uint32_t eq[4] = { 0x0F74, 0x0F75, 0x0F76, 0x0F3829 }, gt[4] = { 0x0F64, 0x0F65, 0x0F66, 0x0F3837 };
        static const uint32_t smax[3] = { 0x0F383C, 0x0FEE, 0x0F383D }, umax[3] = { 0x0FDE, 0x0F383E, 0x0F383F };
        static const uint32_t smin[3] = { 0x0F3838, 0x0FEA, 0x0F3839 }, umin[3] = { 0x0FDA, 0x0F383A, 0x0F383B };
        int swap = 0, cmphs = 0;
        switch (opc5) {
        case 0x10: o = U ? P_SUB[size] : P_ADD[size]; break;                // ADD SUB
        case 0x11: if (U) o = eq[size]; else { o = 1; } break;              // CMEQ, CMTST
        case 0x06: if (U) { if (size == 3) return -1; cmphs = 2; } else { if (size == 3 && !g_has_sse42) return -1; o = gt[size]; } break;   // CMHI CMGT
        case 0x07: if (U) { if (size == 3) return -1; cmphs = 1; } else { if (size == 3 && !g_has_sse42) return -1; o = gt[size]; swap = 1; post = 1; } break;   // CMHS CMGE
        case 0x0c: if (size == 3) return -1; o = U ? umax[size] : smax[size]; break;   // SMAX UMAX
        case 0x0d: if (size == 3) return -1; o = U ? umin[size] : smin[size]; break;   // SMIN UMIN
        case 0x13: if (U || size == 0 || size == 3) return -1; o = size == 1 ? 0x0FD5 : 0x0F3840; break;   // MUL
        case 0x12: if (size == 0 || size == 3) return -1; o = size == 1 ? 0x0FD5 : 0x0F3840; post = U ? 3 : 2; break;   // MLA MLS
        case 0x17: if (U || !g_has_ssse3) return -1;                         // ADDP
            if (size == 3) {
                vload(e, X0, Rn); vload(e, X1, Rm);
                sse_rr(e, 0, 0x0F28, X2, X0); sse_rr(e, 0x66, 0x0F6C, X0, X1); sse_rr(e, 0x66, 0x0F6D, X2, X1);   // [n0 m0], [n1 m1]
                sse_rr(e, 0x66, 0x0FD4, X0, X2);
                vstq(e, Q, Rd);
                return 0;
            }
            if (size == 0) return -1;
            vload(e, X0, Rn);
            if (Q) { int M = vsrc(e, Rm, X1); sse_rr(e, 0x66, size == 1 ? 0x0F3801 : 0x0F3802, X0, M); }
            else { vload(e, X1, Rm); sse_rr(e, 0x66, 0x0F6C, X0, X1); sse_rr(e, 0x66, size == 1 ? 0x0F3801 : 0x0F3802, X0, X0); }   // [n.lo m.lo]
            vstq(e, Q, Rd);
            return 0;
        default: return -1;
        }
        if (cmphs) {                                                        // unsigned: n >= m <=> max(n, m) == n
            vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
            if (cmphs == 2) { sse_rr(e, 0, 0x0F28, X2, X0); sse_rr(e, 0x66, umax[size], X2, X1); sse_rr(e, 0x66, eq[size], X1, X2); pnot(e, X1, X3); sse_rr(e, 0, 0x0F28, X0, X1); }   // n > m: !(max == m)
            else { sse_rr(e, 0, 0x0F28, X2, X0); sse_rr(e, 0x66, umax[size], X2, X1); sse_rr(e, 0x66, eq[size], X0, X2); }
            vstq(e, Q, Rd);
            return 0;
        }
        if (o == 1) {                                                       // CMTST: (n & m) != 0
            vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
            sse_rr(e, 0x66, 0x0FDB, X0, X1); sse_rr(e, 0x66, 0x0FEF, X1, X1); sse_rr(e, 0x66, eq[size], X0, X1); pnot(e, X0, X1);
            vstq(e, Q, Rd);
            return 0;
        }
        if (swap) { vldq(e, Q, X0, Rm); vldq(e, Q, X1, Rn); }               // CMGE: !(m > n)
        else if (post >= 2) { vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm); }
        else if (Q && vx(Rd) >= 0 && Rd == Rn) {                            // in place
            int M = vsrc(e, Rm, X1);
            vnote_rd(Rd); vnote_wr(Rd);
            sse_rr(e, 0x66, o, vx(Rd), M);
            return 0;
        } else { vldq(e, Q, X0, Rn); int M = Q ? vsrc(e, Rm, X1) : (vldq(e, Q, X1, Rm), X1); sse_rr(e, 0x66, o, X0, M); vstq(e, Q, Rd); return 0; }
        sse_rr(e, 0x66, o, X0, X1);
        if (post == 1) pnot(e, X0, X1);
        if (post >= 2) { vldq(e, Q, X1, Rd); sse_rr(e, 0x66, post == 2 ? P_ADD[size] : P_SUB[size], X1, X0); sse_rr(e, 0, 0x0F28, X0, X1); }
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0x9f200c00) == 0x0e200000 && size != 3) {                      // three different: widening
        int op = BITS(in, 15, 12), w = size + 1;
        static const uint32_t pmul[3] = { 0x0FD5, 0x0F3840, 0 };
        if (op == 1 || op == 3) {                                           // ADDW SUBW: d = n +- ext(m)
            vload(e, X0, Rn); ext_half(e, X1, Rm, Q, U, size);
            sse_rr(e, 0x66, op == 1 ? P_ADD[w] : P_SUB[w], X0, X1);
            vput(e, Rd, X0);
            return 0;
        }
        if (op == 0 || op == 2) {                                           // ADDL SUBL
            ext_half(e, X0, Rn, Q, U, size); ext_half(e, X1, Rm, Q, U, size);
            sse_rr(e, 0x66, op == 0 ? P_ADD[w] : P_SUB[w], X0, X1);
            vput(e, Rd, X0);
            return 0;
        }
        if (op == 8 || op == 10 || op == 12) {                              // MLAL MLSL MULL
            ext_half(e, X1, Rn, Q, U, size); ext_half(e, X2, Rm, Q, U, size);
            if (size == 2) sse_rr(e, 0x66, U ? 0x0FF4 : 0x0F3828, X1, X2);  // pmuludq / pmuldq
            else sse_rr(e, 0x66, pmul[size], X1, X2);
            if (op == 12) { vput(e, Rd, X1); return 0; }
            if (op == 8 && vx(Rd) >= 0) { vnote_rd(Rd); vnote_wr(Rd); sse_rr(e, 0x66, P_ADD[w], vx(Rd), X1); return 0; }
            vload(e, X0, Rd);
            sse_rr(e, 0x66, op == 8 ? P_ADD[w] : P_SUB[w], X0, X1);
            vput(e, Rd, X0);
            return 0;
        }
        return -1;
    }
    if ((in & 0x9f800400) == 0x0f000400 && BITS(in, 22, 19)) {               // shift by immediate
        int immh = BITS(in, 22, 19), ih = BITS(in, 22, 16), op5 = BITS(in, 15, 11);
        int es = immh >= 8 ? 3 : immh >= 4 ? 2 : immh >= 2 ? 1 : 0, eb = 8 << es;
        if (es == 3 && !Q) return -1;
        static const uint32_t ops[4] = { 0, 0x0F71, 0x0F72, 0x0F73 };
        if (op5 == 0x14) {                                                  // SSHLL USHLL (SXTL UXTL)
            if (es == 3) return -1;
            int sh = ih - eb;
            ext_half(e, X0, Rn, Q, U, es);
            if (sh) { op_r(e, 0x66, 0, ops[es + 1], 6, X0, 0); B(e, (uint8_t)sh); }
            vput(e, Rd, X0);
            return 0;
        }
        if (es == 0) return -1;
        int ext, sh;
        if (op5 == 0x0a && !U) { ext = 6; sh = ih - eb; }                   // SHL: psll
        else if ((op5 == 0 || op5 == 2) && U) { ext = 2; sh = 2 * eb - ih; }   // USHR USRA: psrl
        else if ((op5 == 0 || op5 == 2) && !U && es != 3) { ext = 4; sh = 2 * eb - ih; }   // SSHR SSRA: psra
        else return -1;
        vldq(e, Q, X0, Rn);
        op_r(e, 0x66, 0, ops[es], ext, X0, 0); B(e, (uint8_t)sh);
        if (op5 == 2) { vldq(e, Q, X1, Rd); sse_rr(e, 0x66, P_ADD[es], X0, X1); }
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0x9ff80400) == 0x0f000400) {                                   // modified immediate: MOVI MVNI ORR BIC FMOV
        int op = BIT(in, 29), cmode = BITS(in, 15, 12), ok;
        if (BIT(in, 11) || (op && cmode == 15 && !Q)) return -1;
        uint64_t imm = simd_imm(op, cmode, (uint64_t)(BITS(in, 18, 16) << 5 | BITS(in, 9, 5)), &ok);
        if (cmode < 12 && (cmode & 1)) {                                    // ORR BIC (immediate)
            vldq(e, Q, X0, Rd); vconst(e, X1, op ? ~imm : imm);
            sse_rr(e, 0x66, op ? 0x0FDB : 0x0FEB, X0, X1);
        } else {
            if (op && cmode != 14 && cmode != 15) imm = ~imm;               // MVNI
            int X = vx(Rd);
            if (X >= 0 && (!imm || (Q && imm == ~0ull))) { vnote_wr(Rd); vconst(e, X, imm); return 0; }   // one instruction
            vconst(e, X0, imm);
        }
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0x9fe08400) == 0x0e000400) {                                   // copy: DUP INS UMOV SMOV
        int op = BIT(in, 29), imm5 = BITS(in, 20, 16), imm4 = BITS(in, 14, 11);
        if (!(imm5 & 15)) return -1;
        int es = __builtin_ctz(imm5), idx = imm5 >> (es + 1);
        if (op) {                                                           // INS (element)
            if (!Q) return -1;
            vlane(e, es, RAX, Rn, imm4 >> es); vset_lane(e, es, Rd, RAX, idx);
            return 0;
        }
        switch (imm4) {
        case 0:                                                             // DUP (element)
            if (es == 3 && !Q) return -1;
            if (es >= 2) {
                vnote_rd(Rn);
                int N = vx(Rn);
                if (N < 0) { if (es == 3) sse_rm(e, 0xF2, 0x0F12, X0, MC(OFF_VR(Rn) + 8 * idx)); else { movd_xm(e, X0, MC(OFF_VR(Rn) + 4 * idx)); pshufd(e, X0, X0, 0); } }
                else pshufd(e, X0, N, es == 3 ? (idx ? 0xEE : 0x44) : idx * 0x55);
            } else { vlane(e, es, RAX, Rn, idx); bcast_rax(e, es); }
            vstq(e, Q, Rd);
            return 0;
        case 1:                                                             // DUP (general)
            if (es == 3 && !Q) return -1;
            ldx(e, es == 3, RAX, Rn); bcast_rax(e, es);
            vstq(e, Q, Rd);
            return 0;
        case 3:                                                             // INS (general)
            if (!Q) return -1;
            ldx(e, es == 3, RAX, Rn); vset_lane(e, es, Rd, RAX, idx);
            return 0;
        case 5: case 7: {                                                   // SMOV UMOV
            if (imm4 == 5 ? (es == 3 || (es == 2 && !Q)) : (Q ? es != 3 : es == 3)) return -1;
            vlane(e, es, RAX, Rn, idx);
            if (imm4 == 5) { int sh = (Q ? 64 : 32) - (8 << es); sh_ri(e, Q, S_SHL, RAX, sh); sh_ri(e, Q, S_SAR, RAX, sh); }
            if (Rd != 31) stx(e, RAX, Rd);
            return 0;
        }
        }
        return -1;
    }
    if ((in & 0xffe0fc00) == 0x5e000400) {                                   // DUP (element, scalar): MOV Bd/Hd/Sd/Dd, Vn.T[i]
        int imm5 = BITS(in, 20, 16);
        if (!(imm5 & 15)) return -1;
        int es = __builtin_ctz(imm5), idx = imm5 >> (es + 1);
        vlane(e, es, RAX, Rn, idx); movd_xrw(e, 1, X0, RAX);
        vput(e, Rd, X0);
        return 0;
    }
    if ((in & 0x9f3e0c00) == 0x0e200800) {                                   // two-register misc (integer)
        int op5 = BITS(in, 16, 12);
        static const uint32_t eq[4] = { 0x0F74, 0x0F75, 0x0F76, 0x0F3829 }, gt[4] = { 0x0F64, 0x0F65, 0x0F66, 0x0F3837 };
        if (size == 3 && !Q && op5 != 0x12) return -1;
        if (op5 == 0x12 && !U) {                                            // XTN XTN2
            if (size == 3) return -1;
            vload(e, X0, Rn);
            if (size == 2) pshufd(e, X0, X0, 0x08);
            else { if (!g_has_ssse3) return -1; sse_rip(e, 0x66, 0x0F3800, X0, g_kpool + (size ? K_XTNH : K_XTNB)); }
            if (Q) { vload(e, X1, Rd); sse_rr(e, 0x66, 0x0F6C, X1, X0); vput(e, Rd, X1); }
            else vputq(e, 0, Rd, X0);
            return 0;
        }
        if (op5 == 0x05 && U && size == 0) { vldq(e, Q, X0, Rn); pnot(e, X0, X1); vstq(e, Q, Rd); return 0; }   // NOT
        if (op5 == 0x05 && !U && size == 0 && g_has_ssse3) {                // CNT: popcount of each nibble from a table
            vldq(e, Q, X0, Rn); sse_rr(e, 0, 0x0F28, X1, X0); op_r(e, 0x66, 0, 0x0F71, 2, X1, 0); B(e, 4);   // psrlw 4
            sse_rip(e, 0x66, 0x0FDB, X0, g_kpool + K_0F); sse_rip(e, 0x66, 0x0FDB, X1, g_kpool + K_0F);
            sse_rip(e, 0, 0x0F28, X2, g_kpool + K_POP); sse_rip(e, 0, 0x0F28, X3, g_kpool + K_POP);
            sse_rr(e, 0x66, 0x0F3800, X2, X0); sse_rr(e, 0x66, 0x0F3800, X3, X1); sse_rr(e, 0x66, 0x0FFC, X2, X3);
            sse_rr(e, 0, 0x0F28, X0, X2);
            vstq(e, Q, Rd);
            return 0;
        }
        if (op5 == 0x0b && U) { sse_rr(e, 0x66, 0x0FEF, X0, X0); vldq(e, Q, X1, Rn); sse_rr(e, 0x66, P_SUB[size], X0, X1); vstq(e, Q, Rd); return 0; }   // NEG
        if (op5 == 0x0b && !U && size < 3 && g_has_ssse3) { vldq(e, Q, X1, Rn); sse_rr(e, 0x66, 0x0F381C + size, X0, X1); vstq(e, Q, Rd); return 0; }   // ABS
        if ((op5 == 0x08 || op5 == 0x09 || op5 == 0x0a) && !(op5 == 0x0a && U)) {   // CMGT CMGE CMEQ CMLE CMLT #0
            if (size == 3 && !g_has_sse42 && !(op5 == 0x09 && !U)) return -1;
            int k = op5 * 2 + U;
            vldq(e, Q, X0, Rn); sse_rr(e, 0x66, 0x0FEF, X1, X1);
            switch (k) {
            case 0x10: sse_rr(e, 0x66, gt[size], X0, X1); break;                                     // n > 0
            case 0x11: sse_rr(e, 0x66, gt[size], X1, X0); pnot(e, X1, X2); sse_rr(e, 0, 0x0F28, X0, X1); break;   // n >= 0: !(0 > n)
            case 0x12: sse_rr(e, 0x66, eq[size], X0, X1); break;                                     // n == 0
            case 0x13: sse_rr(e, 0x66, gt[size], X0, X1); pnot(e, X0, X2); break;                    // n <= 0: !(n > 0)
            default: sse_rr(e, 0x66, gt[size], X1, X0); sse_rr(e, 0, 0x0F28, X0, X1); break;          // n < 0
            }
            vstq(e, Q, Rd);
            return 0;
        }
        return -1;
    }
    if ((in & 0xbf3ffc00) == 0x2e303800 && size == 0) {                      // UADDLV .8b .16b
        vldq(e, Q, X0, Rn); sse_rr(e, 0x66, 0x0FEF, X1, X1); sse_rr(e, 0x66, 0x0FF6, X0, X1);   // psadbw
        pshufd(e, X1, X0, 0x4E); sse_rr(e, 0x66, 0x0FFE, X0, X1);
        vputq(e, 0, Rd, X0);                                                // (the sum fits in 16 bits)
        return 0;
    }
    if ((in & 0xbf3ffc00) == 0x0e31b800 && size != 3 && (Q || size != 2)) { // ADDV
        vldq(e, Q, X0, Rn);
        if (size == 0) { sse_rr(e, 0x66, 0x0FEF, X1, X1); sse_rr(e, 0x66, 0x0FF6, X0, X1); }      // psadbw: two 64-bit sums
        else if (size == 1) { sse_rr(e, 0x66, 0x0F75, X1, X1); op_r(e, 0x66, 0, 0x0F71, 2, X1, 0); B(e, 15); sse_rr(e, 0x66, 0x0FF5, X0, X1); }   // pmaddwd by 1
        if (size) { pshufd(e, X1, X0, 0xB1); sse_rr(e, 0x66, 0x0FFE, X0, X1); }
        pshufd(e, X1, X0, 0x4E); sse_rr(e, 0x66, 0x0FFE, X0, X1);
        movd_rx(e, 0, RAX, X0);
        if (size < 2) zx_r(e, RAX, 1 << size);
        movd_xrw(e, 0, X0, RAX);
        vput(e, Rd, X0);
        return 0;
    }
    if ((in & 0xbf208c00) == 0x0e000800 && (BITS(in, 14, 12) == 3 || BITS(in, 14, 12) == 7) && (size != 3 || Q)) {   // ZIP1 ZIP2
        static const uint32_t lo[4] = { 0x0F60, 0x0F61, 0x0F62, 0x0F6C }, hi[4] = { 0x0F68, 0x0F69, 0x0F6A, 0x0F6D };
        int z2 = BITS(in, 14, 12) == 7;
        vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
        if (Q) sse_rr(e, 0x66, z2 ? hi[size] : lo[size], X0, X1);
        else { sse_rr(e, 0x66, lo[size], X0, X1); if (z2) { op_r(e, 0x66, 0, 0x0F73, 3, X0, 0); B(e, 8); } }   // psrldq 8
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0xbfe08400) == 0x2e000000 && (Q || !BIT(in, 14))) {            // EXT
        int imm = BITS(in, 14, 11);
        if (Q) { vload(e, X0, Rm); int N = vsrc(e, Rn, X1); op_r(e, 0x66, 0, 0x0F3A0F, X0, N, 0); B(e, (uint8_t)imm); }
        else {
            vload64(e, X0, Rm); vload64(e, X1, Rn);
            sse_rr(e, 0x66, 0x0F6C, X1, X0);                                 // punpcklqdq: n.lo, m.lo
            op_r(e, 0x66, 0, 0x0F73, 3, X1, 0); B(e, (uint8_t)imm);         // psrldq
            sse_rr(e, 0, 0x0F28, X0, X1);
        }
        vstq(e, Q, Rd);
        return 0;
    }
    if ((in & 0xbfe08c00) == 0x0e000000 && g_has_ssse3) {                    // TBL TBX
        static const int kk[4] = { 0, K_10, K_20, K_30 }, lim[4] = { K_10, K_20, K_30, K_40 };
        int len = BITS(in, 14, 13), tbx = BIT(in, 12);
        vldq(e, Q, X1, Rm);
        for (int k = 0; k <= len; k++) {
            sse_rr(e, 0, 0x0F28, X2, X1);
            if (k) sse_rip(e, 0x66, 0x0FF8, X2, g_kpool + kk[k]);           // psubb
            sse_rip(e, 0x66, 0x0FDC, X2, g_kpool + K_70);                   // paddusb: out of range -> bit 7
            int T = (Rn + k) & 31;
            vload(e, k ? X3 : X0, T);
            sse_rr(e, 0x66, 0x0F3800, k ? X3 : X0, X2);                      // pshufb
            if (k) sse_rr(e, 0x66, 0x0FEB, X0, X3);
        }
        if (tbx) {                                                          // idx >= 16 * regs: keep Vd
            sse_rr(e, 0, 0x0F28, X2, X1); sse_rip(e, 0x66, 0x0FDE, X2, g_kpool + lim[len]); sse_rr(e, 0x66, 0x0F74, X2, X1);   // pmaxub, pcmpeqb
            vldq(e, Q, X3, Rd); sse_rr(e, 0x66, 0x0FDB, X3, X2); sse_rr(e, 0x66, 0x0FDF, X2, X0); sse_rr(e, 0x66, 0x0FEB, X2, X3);
            sse_rr(e, 0, 0x0F28, X0, X2);
        }
        vstq(e, Q, Rd);
        return 0;
    }
    return -1;
}
// Advanced SIMD load/store: LD1/ST1 (1-4 registers), LD4 (.16b .8h .4s), LD1R, LD1/ST1 (one lane)
static int tr_simd_ldst(Em *e, uint32_t in) {
    int Q = BIT(in, 30), L = BIT(in, 22), post = BIT(in, 23), single = BIT(in, 24);
    int Rm = BITS(in, 20, 16), Rn = BITS(in, 9, 5), Rt = BITS(in, 4, 0), opc = BITS(in, 15, 12), size = BITS(in, 11, 10);
    if (!g_has_sse41) return -1;
    if (!post && Rm) return -1;
    int base, total;
    if (!single) {
        int nreg = opc == 7 ? 1 : opc == 10 ? 2 : opc == 6 ? 3 : opc == 2 ? 4 : 0, bytes = Q ? 16 : 8;
        if (opc == 0 && L && Q && size < 3 && g_has_ssse3) {               // LD4
            base = base_reg(e, Rn, 0);
            for (int k = 0; k < 4; k++) {
                movups_xm(e, k, MB(base, 16 * k));
                if (size < 2) sse_rip(e, 0x66, 0x0F3800, k, g_kpool + (size ? K_LD4H : K_LD4B));
            }
            sse_rr(e, 0, 0x0F28, X4, X0); sse_rr(e, 0x66, 0x0F62, X0, X1); sse_rr(e, 0x66, 0x0F6A, X4, X1);
            sse_rr(e, 0, 0x0F28, X1, X2); sse_rr(e, 0x66, 0x0F62, X2, X3); sse_rr(e, 0x66, 0x0F6A, X1, X3);
            sse_rr(e, 0, 0x0F28, X3, X0); sse_rr(e, 0x66, 0x0F6C, X3, X2); sse_rr(e, 0x66, 0x0F6D, X0, X2);
            sse_rr(e, 0, 0x0F28, X2, X4); sse_rr(e, 0x66, 0x0F6C, X2, X1); sse_rr(e, 0x66, 0x0F6D, X4, X1);
            vput(e, Rt, X3); vput(e, (Rt + 1) & 31, X0); vput(e, (Rt + 2) & 31, X2); vput(e, (Rt + 3) & 31, X4);
            total = 64;
        } else if (nreg) {
            base = base_reg(e, Rn, 0);
            if (L) {
                for (int k = 0; k < nreg; k++) vld(e, k, MB(base, bytes * k), bytes);   // all loads first (a fault changes nothing)
                for (int k = 0; k < nreg; k++) vput(e, (Rt + k) & 31, k);
            } else for (int k = 0; k < nreg; k++) vst(e, MB(base, bytes * k), (Rt + k) & 31, bytes);
            total = nreg * bytes;
        } else return -1;
    } else {
        int R = BIT(in, 21), S = BIT(in, 12), scale = BITS(in, 15, 14), idx = 0;
        if (R || BIT(in, 13)) return -1;                                    // LD1 / ST1 / LD1R only
        if (scale == 3) {                                                   // LD1R
            if (!L || S) return -1;
            base = base_reg(e, Rn, 0);
            if (size == 2) { movd_xm(e, X0, MB(base, 0)); pshufd(e, X0, X0, 0); }
            else if (size == 3) { movq_xm(e, X0, MB(base, 0)); sse_rr(e, 0x66, 0x0F6C, X0, X0); }
            else { ld_zx(e, RAX, MB(base, 0), 1 << size); bcast_rax(e, size); }
            vputq(e, Q, Rt, X0);
            total = 1 << size;
        } else {
            if (scale == 1 && (size & 1)) return -1;
            if (scale == 2 && (size & 2)) return -1;
            if (scale == 2 && (size & 1)) { if (S) return -1; scale = 3; idx = Q; }
            else if (scale == 0) idx = (Q << 3) | (S << 2) | size;
            else if (scale == 1) idx = (Q << 2) | (S << 1) | (size >> 1);
            else idx = (Q << 1) | S;
            base = base_reg(e, Rn, 0);
            if (L) { ld_zx(e, RAX, MB(base, 0), 1 << scale); vset_lane(e, scale, Rt, RAX, idx); }
            else { vlane(e, scale, RAX, Rt, idx); st_n(e, MB(base, 0), RAX, 1 << scale); }
            total = 1 << scale;
        }
    }
    if (post) {
        if (Rm == 31) writeback(e, base, Rn, total);
        else if (base != RCX) { note_wr(Rn); alu_rx(e, 1, A_ADD, base, Rm); }
        else { alu_rx(e, 1, A_ADD, RCX, Rm); stxsp(e, RCX, Rn); }
    }
    return 0;
}
// Returns 0 if it translated the instruction, -1 for the helper (nothing emitted).
static int tr_simd_int(Em *e, uint32_t in, uint64_t pc);
static int tr_fp(Em *e, int hf_in, int *hf, uint32_t in, uint64_t pc) {
    int Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16), dbl = BIT(in, 22);
    int sp = dbl ? 0xF2 : 0xF3, pp = dbl ? 0x66 : 0;               // scalar / packed prefixes
    (void)hf;
    g_cur_slow = -1;
    if ((in & 0xffa00c00) == 0x1e200800 && BITS(in, 15, 12) <= 8) {          // FMUL FDIV FADD FSUB FMAX FMIN FMAXNM FMINNM FNMUL
        static const uint8_t ops[9] = { 0x59, 0x5E, 0x58, 0x5C, 0x5F, 0x5D, 0x5F, 0x5D, 0x59 };
        int op = BITS(in, 15, 12);
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Rn);
        if (op >= 4 && op <= 7) {        // no NaN input (else the slow path); max/min of both orders settles +-0
            ld_s(e, dbl, X1, Rm);
            sse_rr(e, pp, 0x0F2E, X0, X1); to_slow(e, CC_P);
            sse_rr(e, 0, 0x0F28, X2, X0);
            sse_rr(e, sp, 0x0F00 | ops[op], X0, X1); sse_rr(e, sp, 0x0F00 | ops[op], X1, X2);
            sse_rr(e, pp, (op & 1) ? 0x0F56 : 0x0F54, X0, X1);                // min: or, max: and
        } else {
            sse_rv(e, sp, 0x0F00 | ops[op], X0, Rm);
            if (op == 8) sse_rip(e, pp, 0x0F57, X0, g_kpool + (dbl ? K_SGND : K_SGNS));   // FNMUL: negate
            res_check_s(e, dbl);
        }
        st_s(e, dbl, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xff800000) == 0x1f000000 && g_has_fma && !BIT(in, 23)) {    // FMADD FMSUB FNMADD FNMSUB
        static const uint8_t ops[4] = { 0xB9, 0xBD, 0xBF, 0xBB };            // [o1][o0]: a+nm, a-nm, -a-nm, nm-a
        int o1 = BIT(in, 21), o0 = BIT(in, 15), Ra = BITS(in, 14, 10);
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Ra);
        vnote_rd(Rn); vnote_rd(Rm);
        int N = vx(Rn), M = vx(Rm);
        if (N < 0) { ld_s(e, dbl, X1, Rn); N = X1; }
        if (M < 0) { ld_s(e, dbl, X2, Rm); M = X2; }
        vex_fma(e, dbl, ops[o1 * 2 + o0], X0, N, M);
        res_check_s(e, dbl);
        st_s(e, dbl, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xffbffc00) == 0x1e21c000) {                                   // FSQRT
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Rn);
        sse_rr(e, sp, 0x0F51, X0, X0);
        nan_in(e, dbl, X0);                    // NaN or negative input (the result cannot be +-min normal)
        st_s(e, dbl, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xffbc7c00) == 0x1e244000 && g_has_sse41) {                    // FRINTN FRINTP FRINTM FRINTZ FRINTX FRINTI
        static const int8_t mode[8] = { 8, 10, 9, 11, -1, -1, 0, 8 };        // roundsd imm (8: no inexact)
        int m = mode[BITS(in, 17, 15)];
        if (m < 0) return -1;
        fp_guard(e, in, pc);
        ld_s(e, dbl, X1, Rn);
        sse_rr(e, 0x66, dbl ? 0x0F3A0B : 0x0F3A0A, X0, X1); B(e, (uint8_t)m);
        nan_in(e, dbl, X0);
        st_s(e, dbl, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xffa0fc07) == 0x1e202000) {                                   // FCMP FCMPE
        fp_guard(e, in, pc);
        ld_s(e, dbl, X0, Rn);
        if (BIT(in, 3)) { sse_rr(e, 0, 0x0F57, X1, X1); sse_rr(e, pp, 0x0F2E, X0, X1); }
        else sse_rv(e, pp, 0x0F2E, X0, Rm);                                  // CF: less, ZF: equal, PF: unordered
        to_slow(e, CC_P);
        if (flags_wanted()) { setcc_m(e, CC_B, MC(OFF_N)); setcc_m(e, CC_E, MC(OFF_Z)); setcc_m(e, CC_AE, MC(OFF_C)); mov_m8i(e, MC(OFF_V), 0); }
        Cold *c = &g_cold[g_cur_slow];
        c->kind = COLD_EXIT; c->in = in; c->pc = pc;   // the slow path leaves the block: what follows may use the host flags
        g_cur_slow = -1;
        return 0;
    }
    if ((in & 0x7fbefc00) == 0x1e220000) {                                   // SCVTF UCVTF (integer)
        int sf = BIT(in, 31), U = BIT(in, 16);
        fp_guard(e, in, pc);
        if (sf || U) ldx(e, sf, RAX, Rn);
        else ldsx32(e, RAX, Rn);
        if (sf && U) { test_rr(e, 1, RAX, RAX); to_slow(e, CC_S); }
        sse_rr(e, 0, 0x0F57, X0, X0);
        op_r(e, sp, 1, 0x0F2A, X0, RAX, 0);                                   // cvtsi2sd/ss xmm0, rax
        st_s(e, dbl, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0x7fbffc00) == 0x1e380000) {                                   // FCVTZS (integer)
        // (no FCVTZU: a native attempt that ends in the slow path must raise no flag Arm does not,
        // and x86 reports inexact for out-of-range unsigned values where Arm reports only invalid)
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
        sse_rr(e, 0, 0x0F57, X0, X0);
        sse_rr(e, dbl ? 0xF2 : 0xF3, 0x0F5A, X0, X1);
        if (!todbl) res_check_s(e, 0); else nan_in(e, 1, X0);
        st_s(e, todbl, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    // ---- bit moves: no FPCR dependence, no slow path
    if ((in & 0xffbffc00) == 0x1e204000 || (in & 0xffbffc00) == 0x1e20c000 || (in & 0xffbffc00) == 0x1e214000) { // FMOV FABS FNEG
        int op = BITS(in, 16, 15);
        vgpr(e, dbl, RAX, Rn);
        if (op == 1) { if (dbl) { lea(e, 1, RAX, MBI(RAX, RAX, 0, 0)); sh_ri(e, 1, S_SHR, RAX, 1); } else alu_ri(e, 0, A_AND, RAX, 0x7fffffff); }
        else if (op == 2) { if (dbl) { mov_ri(e, RCX, 1ull << 63); alu_rr(e, 1, A_XOR, RAX, RCX); } else alu_ri(e, 0, A_XOR, RAX, (int32_t)0x80000000u); }
        vset_gpr(e, Rd, RAX);
        return 0;
    }
    if ((in & 0xff201fe0) == 0x1e201000 && BIT(in, 23) == 0) {              // FMOV (scalar, immediate)
        mov_ri(e, RAX, fp_imm(dbl, BITS(in, 20, 13)));
        vset_gpr(e, Rd, RAX);
        return 0;
    }
    if ((in & 0xffa00c00) == 0x1e200c00) {                                   // FCSEL
        int cond = BITS(in, 15, 12);
        vgpr(e, dbl, RAX, Rn);
        if ((cond >> 1) != 7) {
            vgpr(e, dbl, RCX, Rm);
            int cc = cc_host(hf_in, cond);
            if (cc < 0) cc = cc_mem(e, cond);
            cmov_rr(e, 1, cc ^ 1, RAX, RCX);
        }
        vset_gpr(e, Rd, RAX);
        return 0;
    }
    {
        uint32_t k = in & 0xfffffc00;
        if (k == 0x1e260000 || k == 0x9e660000) {                           // FMOV Wd, Sn / Xd, Dn
            if (Rd != 31) { vgpr(e, k >> 31, RAX, Rn); stx(e, RAX, Rd); }
            return 0;
        }
        if (k == 0x1e270000 || k == 0x9e670000) {                           // FMOV Sd, Wn / Dd, Xn
            ldx(e, k >> 31, RAX, Rn);
            vset_gpr(e, Rd, RAX);
            return 0;
        }
        if (k == 0x9eae0000) { if (Rd != 31) { vgpr_hi(e, RAX, Rn); stx(e, RAX, Rd); } return 0; }   // FMOV Xd, Vn.D[1]
        if (k == 0x9eaf0000) { ldx(e, 1, RAX, Rn); vset_gpr_hi(e, Rd, RAX); return 0; }             // FMOV Vd.D[1], Xn
    }
    int Q = BIT(in, 30), U = BIT(in, 29);
    if ((in & 0x9f200400) == 0x0e200400 && BITS(in, 15, 14) == 3 && (Q || !dbl)) {   // vector three same, FP
        int key = (U << 6) | (BIT(in, 23) << 5) | BITS(in, 15, 11), op = 0;
        switch (key) {
        case 0x1a: op = 0x58; break; case 0x3a: op = 0x5C; break;
        case 0x5b: op = 0x59; break; case 0x5f: op = 0x5E; break;
        case 0x19: case 0x39: op = g_has_fma ? 1 : 0; break;
        case 0x18: case 0x1e: op = 0x5F; break; case 0x38: case 0x3e: op = 0x5D; break;   // FMAXNM FMAX, FMINNM FMIN
        case 0x5a: op = Q && g_has_ssse3 ? 2 : 0; break;                    // FADDP
        }
        if (op) {
            fp_guard(e, in, pc);
            if (key == 0x19 || key == 0x39) {                               // d = d +- n*m
                vloadq(e, Q, X0, Rd);               // (Q = 0: upper lanes 0, which raise no flags)
                vnote_rd(Rn); vnote_rd(Rm);
                int N = Q ? vx(Rn) : -1, M = Q ? vx(Rm) : -1;
                if (N < 0) { vldq(e, Q, X1, Rn); N = X1; }
                if (M < 0) { vldq(e, Q, X2, Rm); M = X2; }
                vex_fma(e, dbl, key == 0x19 ? 0xB8 : 0xBC, X0, N, M);        // vfmadd231p / vfnmadd231p
            } else if (op == 0x5F || op == 0x5D) {                           // no NaN input; both orders for +-0
                vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
                nan_in_v(e, dbl, X0, X1);
                sse_rr(e, 0, 0x0F28, X2, X0);
                sse_rr(e, pp, 0x0F00 | (uint32_t)op, X0, X1); sse_rr(e, pp, 0x0F00 | (uint32_t)op, X1, X2);
                sse_rr(e, pp, op == 0x5D ? 0x0F56 : 0x0F54, X0, X1);
                vputq(e, Q, Rd, X0);
                slow_tail(e, in, pc);
                return 0;
            } else {
                if (!Q && op == 0x5E) return -1;    // 0 / 0 in the unused lanes would raise invalid
                vldq(e, Q, X0, Rn);
                int M = X1;
                if (Q) M = vsrc(e, Rm, X1); else vldq(e, Q, X1, Rm);
                if (op == 2) sse_rr(e, dbl ? 0x66 : 0xF2, 0x0F7C, X0, M);    // haddps / haddpd
                else sse_rr(e, pp, 0x0F00 | (uint32_t)op, X0, M);
            }
            if (!Q) movq_xx(e, X0, X0);
            res_check_v(e, dbl);
            vputq(e, Q, Rd, X0);
            slow_tail(e, in, pc);
            return 0;
        }
        if ((key == 0x1c || key == 0x5c || key == 0x7c)) {                  // FCMEQ FCMGE FCMGT (register)
            fp_guard(e, in, pc);
            vldq(e, Q, X0, Rn); vldq(e, Q, X1, Rm);
            nan_in_v(e, dbl, X0, X1);
            if (key == 0x1c) { sse_rr(e, pp, 0x0FC2, X0, X1); B(e, 0); }    // n == m
            else { sse_rr(e, pp, 0x0FC2, X1, X0); B(e, key == 0x5c ? 2 : 1); sse_rr(e, 0, 0x0F28, X0, X1); }   // m <= n, m < n
            vstq(e, Q, Rd);
            slow_tail(e, in, pc);
            return 0;
        }
        return -1;
    }
    if ((in & 0x9fbe0c00) == 0x0ea00800 && (Q || !dbl)) {                   // FP two-register misc (size 1x)
        int op5 = BITS(in, 16, 12);
        if (op5 == 0x0f) {                                                  // FABS FNEG: bit operations
            vldq(e, Q, X0, Rn);
            sse_rip(e, 0, U ? 0x0F57 : 0x0F54, X0, g_kpool + (U ? (dbl ? K_SGND : K_SGNS) : (dbl ? K_ABSD : K_ABSS)));
            vstq(e, Q, Rd);
            return 0;
        }
        if (op5 >= 0x0c && op5 <= 0x0e && !(U && op5 == 0x0e)) {           // FCMGT FCMEQ FCMLT FCMGE FCMLE #0
            fp_guard(e, in, pc);
            vldq(e, Q, X0, Rn);
            nan_in_v(e, dbl, X0, X0);
            sse_rr(e, 0, 0x0F57, X1, X1);
            int k = U * 4 + op5 - 0x0c;   // 0 GT 1 EQ 2 LT 4 GE 5 LE
            if (k == 0) { sse_rr(e, pp, 0x0FC2, X1, X0); B(e, 1); sse_rr(e, 0, 0x0F28, X0, X1); }        // 0 < n
            else if (k == 1) { sse_rr(e, pp, 0x0FC2, X0, X1); B(e, 0); }                               // n == 0
            else if (k == 2) { sse_rr(e, pp, 0x0FC2, X0, X1); B(e, 1); }                               // n < 0
            else if (k == 4) { sse_rr(e, pp, 0x0FC2, X1, X0); B(e, 2); sse_rr(e, 0, 0x0F28, X0, X1); }  // 0 <= n
            else { sse_rr(e, pp, 0x0FC2, X0, X1); B(e, 2); }                                           // n <= 0
            vstq(e, Q, Rd);
            slow_tail(e, in, pc);
            return 0;
        }
        if (op5 == 0x1b && !U && !dbl) {                                    // FCVTZS .4s .2s
            fp_guard(e, in, pc);
            vldq(e, Q, X1, Rn);
            sse_rr(e, 0xF3, 0x0F5B, X0, X1);                                // cvttps2dq (NaN, overflow: 0x80000000)
            sse_rr(e, 0, 0x0F28, X3, X0); sse_rip(e, 0x66, 0x0F76, X3, g_kpool + K_SGNS);
            op_r(e, 0, 0, 0x0F50, RAX, X3, 0); test_rr(e, 0, RAX, RAX); to_slow(e, CC_NE);
            vstq(e, Q, Rd);
            slow_tail(e, in, pc);
            return 0;
        }
    }
    if ((in & 0x9fbffc00) == 0x0e21d800 && !dbl) {                           // SCVTF UCVTF .4s .2s
        fp_guard(e, in, pc);
        vldq(e, Q, X1, Rn);
        if (U) { op_r(e, 0, 0, 0x0F50, RAX, X1, 0); test_rr(e, 0, RAX, RAX); to_slow(e, CC_NE); }   // a lane >= 2^31
        sse_rr(e, 0, 0x0F5B, X0, X1);                                       // cvtdq2ps (exact rounding, same flags)
        vstq(e, Q, Rd);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0x9f80fc00) == 0x0f00e400 && BITS(in, 22, 21) == 1) {          // SCVTF UCVTF .4s .2s, fixed point
        int fbits = 64 - BITS(in, 22, 16);
        fp_guard(e, in, pc);
        vldq(e, Q, X1, Rn);
        if (U) { op_r(e, 0, 0, 0x0F50, RAX, X1, 0); test_rr(e, 0, RAX, RAX); to_slow(e, CC_NE); }
        sse_rr(e, 0, 0x0F5B, X0, X1);
        // * 2^-fbits: exact (|x| >= 1 stays normal), so the single rounding is the conversion's
        mov_ri(e, RAX, (uint64_t)(127 - fbits) << 23); movd_xrw(e, 0, X2, RAX); pshufd(e, X2, X2, 0);
        sse_rr(e, 0, 0x0F59, X0, X2);
        vstq(e, Q, Rd);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xbffffc00) == 0x0e617800) {                                   // FCVTL FCVTL2 (s -> d)
        fp_guard(e, in, pc);
        vnote_rd(Rn);
        int N = vx(Rn);
        if (N < 0) sse_rm(e, 0, 0x0F5A, X0, MC(OFF_VR(Rn) + 8 * Q));        // cvtps2pd xmm0, m64
        else if (!Q) sse_rr(e, 0, 0x0F5A, X0, N);
        else { pshufd(e, X1, N, 0xEE); sse_rr(e, 0, 0x0F5A, X0, X1); }
        res_nan_v(e, 1);
        vput(e, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xbffffc00) == 0x0e616800) {                                   // FCVTN FCVTN2 (d -> s)
        fp_guard(e, in, pc);
        vload(e, X1, Rn);
        sse_rr(e, 0x66, 0x0F5A, X0, X1);                                    // cvtpd2ps: the upper half 0
        res_check_v(e, 0);
        if (Q) { vload(e, X1, Rd); sse_rr(e, 0x66, 0x0F6C, X1, X0); vput(e, Rd, X1); }   // punpcklqdq: keep the low half
        else vput(e, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xbf803400) == 0x0f801000 && BITS(in, 15, 14) != 3 && (Q || !dbl) && (!dbl || !BIT(in, 21)) && (BITS(in, 15, 12) == 9 || g_has_fma)) {   // FMLA FMLS FMUL (by element)
        int op4 = BITS(in, 15, 12), idx = dbl ? BIT(in, 11) : (BIT(in, 11) << 1) | BIT(in, 21);
        fp_guard(e, in, pc);
        vnote_rd(Rm);
        int Mx = vx(Rm);
        if (Mx >= 0) pshufd(e, X2, Mx, dbl ? (idx ? 0xEE : 0x44) : idx * 0x55);
        else if (dbl) sse_rm(e, 0xF2, 0x0F12, X2, MC(OFF_VR(Rm) + 8 * idx));                          // movddup
        else { movd_xm(e, X2, MC(OFF_VR(Rm) + 4 * idx)); pshufd(e, X2, X2, 0); }
        if (!Q) movq_xx(e, X2, X2);              // unused lanes 0 (no flags)
        if (op4 == 9) {
            vldq(e, Q, X0, Rn);
            sse_rr(e, pp, 0x0F59, X0, X2);
        } else {
            vloadq(e, Q, X0, Rd);
            vnote_rd(Rn);
            int N = Q ? vx(Rn) : -1;
            if (N < 0) { vldq(e, Q, X1, Rn); N = X1; }
            vex_fma(e, dbl, op4 == 1 ? 0xB8 : 0xBC, X0, N, X2);
        }
        if (!Q) movq_xx(e, X0, X0);
        res_check_v(e, dbl);
        vputq(e, Q, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    if ((in & 0xffbffc00) == 0x7e30d800) {                                   // FADDP (scalar)
        fp_guard(e, in, pc);
        vnote_rd(Rn);
        int N = vx(Rn);
        if (N >= 0) { movaps_rr(e, X0, N); pshufd(e, X1, N, dbl ? 0xEE : 0x55); }
        else if (dbl) { movq_xm(e, X0, MC(OFF_VR(Rn))); movq_xm(e, X1, MC(OFF_VR(Rn) + 8)); }
        else { movd_xm(e, X0, MC(OFF_VR(Rn))); movd_xm(e, X1, MC(OFF_VR(Rn) + 4)); }
        sse_rr(e, sp, 0x0F58, X0, X1);
        res_check_s(e, dbl);
        st_s(e, dbl, Rd, X0);
        slow_tail(e, in, pc);
        return 0;
    }
    return tr_simd_int(e, in, pc);
}

static int tr_insn(Em *e, int *hf, uint32_t in, uint64_t pc) {
    int hf_in = *hf, r;
    *hf = HF_NONE;
    g_keep = 0;
    uint8_t *start = e->p;
    switch ((in >> 25) & 0xf) {
    case 0x8: case 0x9: r = tr_dpimm(e, hf, in, pc); break;
    case 0xa: case 0xb: r = tr_branch(e, hf_in, in, pc); break;
    case 0x4: case 0x6: case 0xc: case 0xe: r = tr_ldst(e, in, pc); break;
    case 0x5: case 0xd: r = tr_dpreg(e, hf_in, hf, in); break;
    case 0x7: case 0xf: {
        int nc = g_ncold, fpg = g_fpg;
        r = tr_fp(e, hf_in, hf, in, pc);
        if (r < 0) { e->p = start; g_ncold = nc; g_fpg = fpg; g_cur_slow = -1; emit_helper(e, (void *)a64_exec_fp, in, pc); }
        else if ((in & 0xffa0fc07) == 0x1e202000) *hf = HF_FCMP;
        return 0;
    }
    default: r = -1; break;                                   // undefined: the interpreter reports it
    }
    if (r >= 0) {
        if (g_keep && *hf == HF_NONE) *hf = hf_in;   // the host flags still hold the last producer's
        return r;
    }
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

// ---- NZCV liveness. flag_use classifies an instruction for flags_dead_at: 0 leaves NZCV alone,
// 1 sets all four without reading them, 2 reads them, may, or is not known (and branches).
static int flag_use(uint32_t in) {
    uint32_t op0 = (in >> 25) & 0xf;
    switch (op0) {
    case 0x8: case 0x9:                                                   // data processing, immediate
        if ((in & 0x3f800000) == 0x31000000) return 1;                    // ADDS/SUBS (immediate)
        if ((in & 0x7f800000) == 0x72000000) return 1;                    // ANDS (immediate)
        return 0;
    case 0x5: case 0xd:                                                   // data processing, register
        if (!BIT(in, 28)) {
            if ((in & 0x3f000000) == 0x2b000000) return 1;                // ADDS/SUBS (shifted, extended)
            if ((in & 0x7f000000) == 0x6a000000) return 1;                // ANDS/BICS (shifted)
            return 0;
        }
        switch (BITS(in, 24, 21)) {
        case 6: return 0;                                                 // 1- and 2-source
        case 8: case 9: case 10: case 11: case 12: case 13: case 14: case 15: return 0;   // 3-source
        default: return 2;                                                // ADC/SBC, CCMP, CSEL, RMIF, ...
        }
    case 0x4: case 0x6: case 0xc: case 0xe: return 0;                     // loads and stores
    case 0x7: case 0xf:
        if ((in & 0xff20fc07) == 0x1e202000 && BITS(in, 23, 22) < 2) return 1;   // FCMP, FCMPE
        if ((in & 0xff200c00) == 0x1e200400 || (in & 0xff200c00) == 0x1e200c00) return 2;   // FCCMP, FCSEL
        if ((in & 0x5f200000) == 0x1e200000 || BIT(in, 28) == 0 || (in & 0xdf000000) == 0x5e000000 || (in & 0xdf000000) == 0x5f000000) return 0;
        return 2;
    case 0xa: case 0xb:
        if ((in & 0xfffff01f) == 0xd503201f) return 0;                    // hints
        if ((in & 0xfffff09f) == 0xd503309f) return 0;                    // barriers
        return 2;
    }
    return 2;
}
// NZCV is dead at guest pc: straight-line code from there sets all of it before anything that
// reads it, a branch or an unknown instruction. (Unconditional B is followed.)
static int flags_dead_at(uint64_t pc) {
    Image *im = image_for_code(pc);
    if (!im) return 0;
    for (int n = 0; n < 32; n++, pc += 4) {
        if (pc < im->text_lo || pc + 4 > im->text_hi) return 0;
        uint32_t in = *(const uint32_t *)pc;
        if ((in >> 26) == 0x05 || (in >> 26) == 0x25) { pc += sext(BITS(in, 25, 0) << 2, 28) - 4; continue; }   // B, BL
        int u = flag_use(in);
        if (u == 1) return 1;
        if (u == 2) return 0;
    }
    return 0;
}
// After pass 1: g_fst[i] = instruction i must store the NZCV it computes (a later instruction,
// helper or exit of this block reads it before it is overwritten). g_fr[n] is the end of the block.
static void flags_plan(int n) {
    int live = g_fr[n];
    for (int i = n - 1; i >= 0; i--) {
        g_fst[i] = g_fw[i] && live;
        live = g_fr[i] || (live && !g_fw[i]);
    }
}
// Pick the guest registers to keep in host registers for the block (from pass 1's counts): a
// register used at least twice (a load saved, or a store-to-load round trip), or any register in a
// block that loops to itself; the most used first. V registers likewise, in xmm5-xmm15.
static void alloc_regs(void) {
    memset(g_rmap, -1, sizeof g_rmap);
    int cand[32], nc = 0;
    for (int r = 0; r < 32; r++) {
        int c = (int)g_cnt[r];
        if (c >= 1 && (g_selfloop || c >= 2)) cand[nc++] = r;
    }
    for (int i = 1; i < nc; i++) for (int j = i; j > 0 && g_cnt[cand[j]] > g_cnt[cand[j - 1]]; j--) { int t = cand[j]; cand[j] = cand[j - 1]; cand[j - 1] = t; }
    for (int i = 0; i < nc && i < NPOOL; i++) g_rmap[cand[i]] = (int8_t)g_pool[i];
    memset(g_vmap, -1, sizeof g_vmap);
    if (!g_has_sse41) return;
    nc = 0;
    for (int r = 0; r < 32; r++) {
        int c = (int)g_vcnt[r];
        if (c >= 1 && (g_selfloop || c >= 2)) cand[nc++] = r;
    }
    for (int i = 1; i < nc; i++) for (int j = i; j > 0 && g_vcnt[cand[j]] > g_vcnt[cand[j - 1]]; j--) { int t = cand[j]; cand[j] = cand[j - 1]; cand[j - 1] = t; }
    for (int i = 0; i < nc && i < NVPOOL; i++) g_vmap[cand[i]] = (int8_t)(5 + i);
}
static int g_nocache;   // A64RUN_JIT_NOREGS=1: no register cache (for comparisons)

static uint8_t *translate(uint64_t pc, Image *im) {
    if ((size_t)(g_code_end - g_code_ptr) < BLOCK_ROOM || (size_t)(g_meta_end - g_meta_ptr) < 16384 ||
        g_nblocks >= MAXBLOCKS || g_hcount >= HSIZE / 2 || g_slot_end - g_slot_ptr < 4 * BLOCK_MAX) {
        __atomic_store_n(&g_full, 1, __ATOMIC_RELAXED);
        return NULL;
    }
    if (pc < im->text_lo || pc + 4 > im->text_hi || (pc & 3)) return NULL;
    if (__builtin_expect(g_nwatch, 0) && a64_watch_hit(pc, im)) return NULL;   // watched: interpreted
    uint32_t ioff[BLOCK_MAX];
    uint8_t *code = g_code_ptr;
    uint64_t *slots0 = g_slot_ptr;
    int n = 0;
    Em e;
    // Pass 1 translates without the register cache to learn which registers the block uses and
    // where NZCV is read; pass 2 emits the final code with that knowledge.
    for (g_pass = 1; g_pass <= 2; g_pass++) {
        e.p = code; g_code0 = code;
        g_cur_bpc = pc; g_fail = 0; g_fpg = 0; g_nwin = 0; g_fail_win = 0; g_ncold = 0; g_cur_slow = -1;
        g_slot_ptr = slots0;
        if (g_pass == 1) {
            memset(g_rmap, -1, sizeof g_rmap);
            memset(g_cnt, 0, sizeof g_cnt); g_wmask = 0; g_selfloop = 0;
            memset(g_vmap, -1, sizeof g_vmap); memset(g_vcnt, 0, sizeof g_vcnt); g_vwmask = 0; g_vdirty = 0;
            memset(g_fr, 0, sizeof g_fr); memset(g_fw, 0, sizeof g_fw);
            g_dirty = 0;
            g_cur_entry = code;
        } else {
            flags_plan(n);
            if (!g_nocache) alloc_regs();
            g_dirty = 0;
            for (int r = 0; r < 32; r++) if (g_rmap[r] >= 0 && (g_wmask >> r & 1)) g_dirty |= 1u << r;
            g_vdirty = 0;
            for (int r = 0; r < 32; r++) if (g_vmap[r] >= 0 && (g_vwmask >> r & 1)) g_vdirty |= 1u << r;
            load_cached(&e); vload_cached(&e);       // prologue
            win_add(code, e.p);
            g_cur_entry = e.p;                       // a loop to the block itself skips the prologue
        }
        int hf = HF_NONE, ended = 0;
        uint64_t p = pc;
        // fs: the CPU struct's NZCV is current (for g_flst, pass 2). At the block start it is unless
        // NZCV is dead there (a predecessor may then have left it unstored, see exit_direct).
        int fs = !flags_dead_at(pc);
        n = 0;
        while (n < BLOCK_MAX && p >= im->text_lo && p + 4 <= im->text_hi) {
            g_cur_i = n;
            g_flst[n] = fs ? FL_STRUCT : hf != HF_NONE ? (uint8_t)hf : FL_LOST;
            ioff[n++] = (uint32_t)(e.p - code);
            uint32_t in = *(const uint32_t *)p;
            g_hlp = 0;
            int r = tr_insn(&e, &hf, in, p);
            if (g_hlp) { if (flag_use(in) == 1) fs = 1; }          // the interpreter wrote NZCV to the struct
            else if (g_fw[n - 1]) fs = g_pass == 2 && g_fst[n - 1]; // a producer: stored only if read later
            if (r) { ended = 1; break; }
            p += 4;
        }
        g_cur_i = n;
        if (!ended) exit_direct(&e, p);
        emit_cold(&e, code);                         // out-of-line slow paths
        if (g_fail) break;
    }
    if (g_fail || g_fail_win) { g_slot_ptr = slots0; __atomic_store_n(&g_full, 1, __ATOMIC_RELAXED); return NULL; }
    JBlock *b = (JBlock *)g_meta_ptr;
    b->pc = pc; b->code = code; b->len = (uint32_t)(e.p - code); b->ninsn = (uint32_t)n;
    memcpy(b->rmap, g_rmap, sizeof b->rmap);
    memcpy(b->vmap, g_vmap, sizeof b->vmap);
    memcpy(b->ioff, ioff, n * sizeof ioff[0]);
    b->nwin = (uint32_t)g_nwin;
    memcpy(b->ioff + n, g_win, g_nwin * sizeof g_win[0]);
    b->ncold = (uint32_t)g_ncoldtab / 2;
    memcpy(b->ioff + n + 2 * g_nwin, g_coldtab, g_ncoldtab * sizeof g_coldtab[0]);
    memcpy(b->ioff + n + 2 * g_nwin + g_ncoldtab, g_flst, (size_t)n);
    g_meta_ptr += (sizeof *b + (n + 2 * g_nwin + g_ncoldtab) * sizeof ioff[0] + n + 15) & ~(size_t)15;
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
// Asynchronous signals stay blocked while g_lock is held: a guest handler run in the middle of a
// translation may wait for another thread (a garbage collector's suspend signal waits for the
// collection to finish), and that thread may need g_lock to translate: a deadlock. Faults
// (SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP) are left alone: they are synchronous.
static void jit_lock(sigset_t *old) {
    sigset_t all; sigfillset(&all);
    sigdelset(&all, SIGSEGV); sigdelset(&all, SIGBUS); sigdelset(&all, SIGILL); sigdelset(&all, SIGFPE); sigdelset(&all, SIGTRAP);
    pthread_sigmask(SIG_BLOCK, &all, old);
    pthread_mutex_lock(&g_lock);
}
static void jit_unlock(const sigset_t *old) {
    pthread_mutex_unlock(&g_lock);
    pthread_sigmask(SIG_SETMASK, old, NULL);
}
static uint8_t *translate_locked(uint64_t pc, Image *im) {
    t_translating = 1;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    sigset_t old; jit_lock(&old);
    uint8_t *code = hlookup(pc);
    if (!code) code = translate(pc, im);
    jit_unlock(&old);
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    t_translating = 0;
    return code;
}

// Host thunks (see "host calls"): the block table entry for a host function's address.
#define MAX_THUNKS 65536
static uint32_t g_thunk_hidx[MAX_THUNKS], g_nthunks;
static uint8_t *host_thunk(uint64_t fn) {
    uint8_t *code = hlookup(fn);
    if (code) return code;
    if ((size_t)(g_code_end - g_code_ptr) < BLOCK_ROOM || g_hcount >= HSIZE / 2 || g_slot_end - g_slot_ptr < 4 ||
        g_nthunks >= MAX_THUNKS) return NULL;
    code = g_code_ptr;
    Em e = { code };
    uint32_t sd = g_dirty, svd = g_vdirty; int sp = g_pass;
    g_dirty = g_vdirty = 0; g_pass = 2;
    emit_host_body(&e, fn);
    mov_rm(&e, 1, RAX, MX(30));
    ind_tail(&e);
    g_dirty = sd; g_vdirty = svd; g_pass = sp;
    g_code_ptr = (uint8_t *)(((uintptr_t)e.p + 15) & ~(uintptr_t)15);
    g_thunk_hidx[g_nthunks++] = hinsert(fn, code);
    g_nthunk_made++;
    return code;
}
static uint8_t *host_thunk_locked(uint64_t fn) {
    t_translating = 1;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    sigset_t old; jit_lock(&old);
    uint8_t *code = host_thunk(fn);
    jit_unlock(&old);
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    t_translating = 0;
    return code;
}

// fork() while another thread translates would leave g_lock locked in the child.
static int g_fork_locked;
// While fork holds g_lock, a signal handler on the forking thread must not translate (it would
// wait for g_lock, held by its own thread): t_translating makes it interpret, as during a translation.
static void jit_fork_prepare(void) { g_fork_locked = !t_translating; if (g_fork_locked) { pthread_mutex_lock(&g_lock); t_translating = 1; } }
static void jit_fork_parent(void) { if (g_fork_locked) { t_translating = 0; pthread_mutex_unlock(&g_lock); } }
static void jit_fork_child(void) { if (g_fork_locked) { t_translating = 0; pthread_mutex_init(&g_lock, NULL); } }

// Helper calls grouped by encoding with the register fields masked off (an "opcode class")
static int hs_cmp(const void *a, const void *b) {
    uint64_t x = ((const uint64_t *)a)[0], y = ((const uint64_t *)b)[0];
    return x < y ? 1 : x > y ? -1 : 0;
}
static uint32_t insn_key(uint32_t in) {
    uint32_t op0 = (in >> 25) & 0xf;
    if (op0 == 0x8 || op0 == 0x9) return in & 0xff800000u;                 // dp immediate
    if (op0 == 0xa || op0 == 0xb) return in & 0xffc00000u;                 // branch/system
    return in & ~0x001f03ffu;                                                // Rm, Rn, Rd masked
}
// A64RUN_JIT_DUMP=file: at exit, every block as ".quad guest pc, host address" + ".byte" code lines (an
// assembler file: clang -c -arch x86_64 it and objdump -d to read the code)
static char *g_dump_path;   // read at start-up (the guest may replace the environment)
static void dump_blocks(void) {
    FILE *f = g_dump_path ? fopen(g_dump_path, "w") : NULL;
    if (!f) return;
    for (uint32_t i = 0; i < g_nblocks; i++) {
        JBlock *b = g_blist[i];
        fprintf(f, "# block pc=0x%llx code=%p len=%u ninsn=%u\nblk_%llx:\n", (unsigned long long)b->pc, (void *)b->code, b->len, b->ninsn, (unsigned long long)b->pc);
        for (uint32_t j = 0; j < b->len; j++) fprintf(f, "%s0x%02x%s", j % 16 ? "," : ".byte ", b->code[j], j % 16 == 15 || j + 1 == b->len ? "\n" : "");
    }
    fclose(f);
}
// A64RUN_JIT_STATS_LOG=file: the report goes to that file (rewritten every 10 s while the program runs,
// for apps whose stderr is not visible) instead of stderr; it implies A64RUN_JIT_STATS
static char *g_stats_log;
static void report_stats_to(FILE *sf, int top);
static void report_stats(void) {
    dump_blocks();
    if (g_stats_log) {
        static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
        pthread_mutex_lock(&mu);
        char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", g_stats_log);
        FILE *f = fopen(tmp, "w");
        if (f) { report_stats_to(f, 120); fclose(f); rename(tmp, g_stats_log); }
        pthread_mutex_unlock(&mu);
        return;
    }
    report_stats_to(stderr, 40);
}
static void *stats_thread(void *a) {
    (void)a;
    for (;;) { sleep(10); report_stats(); }
    return NULL;
}
static void report_stats_to(FILE *sf, int top) {
    if (g_hsites && g_nhsites) {
        uint32_t n = g_nhsites;
        uint64_t (*agg)[4] = calloc(n, sizeof *agg);   // count, key, sample in, sample pc
        uint32_t na = 0; uint64_t tot = 0;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = insn_key(g_hsites[i].in) | (g_hsites[i].kind ? 0 : 0);
            uint32_t j = 0;
            while (j < na && (uint32_t)agg[j][1] != k) j++;
            if (j == na) { agg[na][0] = 0; agg[na][1] = k; agg[na][2] = g_hsites[i].in; agg[na][3] = g_hsites[i].pc; na++; }
            agg[j][0] += g_hsites[i].n; tot += g_hsites[i].n;
            if (na > 4096) break;
        }
        qsort(agg, na, sizeof *agg, hs_cmp);
        fprintf(sf, "a64run jit: %llu helper calls executed at %u sites; top classes (key, sample encoding, sample pc):\n", (unsigned long long)tot, n);
        for (uint32_t j = 0; j < na && j < (uint32_t)top && agg[j][0]; j++) {
            uint64_t start = 0; const char *sym = guest_symbol_at(agg[j][3], &start);
            Image *im = image_for_addr(agg[j][3]);
            fprintf(sf, "  %12llu %5.1f%%  %08x  %08x  %s+0x%llx (image off 0x%llx)\n", (unsigned long long)agg[j][0], tot ? 100.0 * agg[j][0] / tot : 0.0,
                    (uint32_t)agg[j][1], (uint32_t)agg[j][2], sym ? sym : "?", (unsigned long long)(agg[j][3] - start),
                    (unsigned long long)(im ? agg[j][3] - im->header : 0));
        }
        free(agg);
    }
    fprintf(sf, "a64run jit: %llu blocks, %llu guest instructions, %llu helper calls, %zu KiB code, %zu KiB slots\n",
            (unsigned long long)g_ntrans, (unsigned long long)g_ninsn_tr, (unsigned long long)g_nhelper,
            (size_t)(g_code_ptr - g_code) >> 10, (size_t)((uint8_t *)g_slot_ptr - (uint8_t *)g_slots) >> 10);
    fprintf(sf, "a64run jit: %llu direct host call sites, %llu host thunks\n",
            (unsigned long long)g_ndirect_sites, (unsigned long long)g_nthunk_made);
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
    // A signal waits (it arrived in the dispatcher after its check): back to the dispatcher.
    // Past this check a signal in translated code is single-stepped to a boundary (bridge.c).
    alu_m8i(&e, A_CMP, MC(OFF_PEND), 0);
    uint8_t *jpend = jcc32(&e, CC_NE);
    op_r(&e, 0, 0, 0xFF, 4, RSI, 0);                              // jmp rsi
    g_exit_nolink = e.p;
    patch(jpend, e.p);
    alu_rr(&e, 0, A_XOR, RAX, RAX);
    g_exit_link = e.p;                                            // rax = slot to link (or 0)
    alu_ri(&e, 1, A_ADD, RSP, 8);
    B(&e, 0x41); B(&e, 0x5F); B(&e, 0x41); B(&e, 0x5E); B(&e, 0x41); B(&e, 0x5D); B(&e, 0x41); B(&e, 0x5C); B(&e, 0x5B); B(&e, 0x5D);
    B(&e, 0xC3);
    g_kpool = (uint8_t *)(((uintptr_t)e.p + 15) & ~(uintptr_t)15);
    { uint64_t k[KPOOL_SIZE / 8] = { ~0ull >> 1, ~0ull >> 1, 1ull << 52, 1ull << 52, 0x7fffffff7fffffffull, 0x7fffffff7fffffffull, 0x0080000000800000ull, 0x0080000000800000ull,
          0x7070707070707070ull, 0x7070707070707070ull, 0x1010101010101010ull, 0x1010101010101010ull, 0x2020202020202020ull, 0x2020202020202020ull,
          0x3030303030303030ull, 0x3030303030303030ull, 0x4040404040404040ull, 0x4040404040404040ull,
          0x0d0905010c080400ull, 0x0f0b07030e0a0602ull,       // LD4 .16b: bytes 4i+s grouped by s
          0x0b0a030209080100ull, 0x0f0e07060d0c0504ull,       // LD4 .8h
          0x0e0c0a0806040200ull, 0x8080808080808080ull,       // XTN .8b
          0x0d0c090805040100ull, 0x8080808080808080ull,       // XTN .4h
          1ull << 53, 1ull << 53, 1ull << 63, 1ull << 63, 0x8000000080000000ull, 0x8000000080000000ull,
          0x0f0f0f0f0f0f0f0full, 0x0f0f0f0f0f0f0f0full, 0x0302020102010100ull, 0x0403030203020201ull };   // popcount of 0-15
      memcpy(g_kpool, k, sizeof k); e.p = g_kpool + sizeof k; }
    g_has_fma = __builtin_cpu_supports("fma");
    g_has_sse41 = __builtin_cpu_supports("sse4.1") && !getenv("A64RUN_JIT_NOVREGS");
    g_has_sse42 = __builtin_cpu_supports("sse4.2");
    g_has_ssse3 = __builtin_cpu_supports("ssse3");
    g_code_ptr = (uint8_t *)(((uintptr_t)e.p + 63) & ~(uintptr_t)63);
    // A64RUN_JIT_CACHE_KB=n: a smaller code cache (for tests of what happens when it fills up)
    const char *ck = getenv("A64RUN_JIT_CACHE_KB");
    if (ck && atol(ck) > 0 && (uint64_t)atol(ck) < (CODE_SIZE >> 10)) g_code_end = g_code_ptr + BLOCK_ROOM + ((uint64_t)atol(ck) << 10);
    g_stats = getenv("A64RUN_JITSTATS") != NULL || getenv("A64RUN_JIT_STATS") != NULL || getenv("A64RUN_JIT_STATS_LOG") != NULL;
    if (getenv("A64RUN_JIT_STATS_LOG") && *getenv("A64RUN_JIT_STATS_LOG")) g_stats_log = strdup(getenv("A64RUN_JIT_STATS_LOG"));
    g_nocache = getenv("A64RUN_JIT_NOREGS") != NULL;
    g_direct = getenv("A64RUN_JIT_NODIRECT") == NULL;
    g_thunks = getenv("A64RUN_JIT_NOTHUNKS") == NULL;
    if (getenv("A64RUN_JIT_HOT")) g_jit_hot = atoi(getenv("A64RUN_JIT_HOT"));
    if (g_jit_hot < 0) g_jit_hot = 0;
    if (g_jit_hot > 250) g_jit_hot = 250;
    pthread_atfork(jit_fork_prepare, jit_fork_parent, jit_fork_child);
    if (getenv("A64RUN_JIT_DUMP")) { g_dump_path = strdup(getenv("A64RUN_JIT_DUMP")); if (!g_stats) atexit(dump_blocks); }
    if (g_stats) { g_hsites = calloc(MAX_HSITES, sizeof *g_hsites); atexit(report_stats); }
    if (g_stats_log) {   // the thread runs no guest code: it takes no signals
        sigset_t all, old; sigfillset(&all); pthread_sigmask(SIG_SETMASK, &all, &old);
        pthread_t t; if (pthread_create(&t, NULL, stats_thread, NULL) == 0) pthread_detach(t);
        pthread_sigmask(SIG_SETMASK, &old, NULL);
    }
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
        if (__builtin_expect(c->pend, 0)) {           // an asynchronous signal waits: deliver it here
            link = NULL;
            // not yet (NZCV may be stale at this pc): interpret, which delivers it as soon as it can
            if (a64_sig_deliver(c) < 0) a64_interp_block(c);
            continue;
        }
        uint64_t pc = c->pc;
        if (pc == A64_MAGIC_RET) return 1;
        // A block start that was not interpreted g_jit_hot times yet has no translation (its counter
        // only grows); skipping the table there keeps run-once code from touching its pages.
        uint8_t *hc = hotc(pc);
        uint8_t *code = *hc >= g_jit_hot ? hlookup(pc) : NULL;
        if (!code) {
            Image *im = image_for_code(pc);
            if (!im) {
                // a host function called often enough gets a thunk (see "host calls")
                if (g_thunks && pc && !t_translating && !__atomic_load_n(&g_full, __ATOMIC_RELAXED)) {
                    if (*hc >= g_jit_hot) code = host_thunk_locked(pc);
                    else (*hc)++;
                }
                if (!code) {
                    if (!bridge_host_call(c, pc)) c->pc = c->x[30];
                    link = NULL;
                    continue;
                }
                goto enter;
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
    enter:
        if (link) __atomic_store_n(link, (uint64_t)code, __ATOMIC_RELEASE);
        link = g_enter(c, code);
        if (__builtin_expect((uintptr_t)link == 1, 0)) { a64_interp_block(c); link = NULL; }   // FP deopt (tr_fp)
    }
}

void jit_invalidate(uint64_t lo, uint64_t hi) {
    (void)lo; (void)hi;
    if (!g_ok) return;
    sigset_t old; jit_lock(&old);
    for (uint32_t i = 0; i < g_nblocks; i++) { g_htab[g_blist[i]->hidx].code = NULL; g_htab[g_blist[i]->hidx].pc = 0; }
    for (uint32_t i = 0; i < g_nthunks; i++) { g_htab[g_thunk_hidx[i]].code = NULL; g_htab[g_thunk_hidx[i]].pc = 0; }
    g_nblocks = 0; g_hcount = 0; g_full = 0; g_nthunks = 0;
    memset(g_hot, 0, sizeof g_hot);
    g_code_ptr = (uint8_t *)(((uintptr_t)g_kpool + KPOOL_SIZE + 63) & ~(uintptr_t)63);
    g_slot_ptr = g_slots; g_meta_ptr = g_meta;
    jit_unlock(&old);
}

static uint64_t *ss_reg(_STRUCT_X86_THREAD_STATE64 *ss, int r) {
    switch (r) {
    case RAX: return &ss->__rax; case RCX: return &ss->__rcx; case RDX: return &ss->__rdx; case RBX: return &ss->__rbx;
    case RSP: return &ss->__rsp; case RBP: return &ss->__rbp; case RSI: return &ss->__rsi; case RDI: return &ss->__rdi;
    case R8: return &ss->__r8; case R9: return &ss->__r9; case R10: return &ss->__r10; case R11: return &ss->__r11;
    case R12: return &ss->__r12; case R13: return &ss->__r13; case R14: return &ss->__r14; default: return &ss->__r15;
    }
}
// A host signal arrived at rip (uc: its ucontext_t). If rip is in a translated block, make that
// CPU's struct what the interpreter would show: the pc (see the top of the file), and the guest
// registers the block keeps in host registers, from the signal context (unless rip is in one of
// the block's windows, where the struct already holds them).
CPU *jit_fix_pc(void *uc_, int fault) {
    ucontext_t *uc = uc_;
    if (!g_ok || !uc || !uc->uc_mcontext) return NULL;
    _STRUCT_X86_THREAD_STATE64 *ss = &uc->uc_mcontext->__ss;
    uint64_t rip = ss->__rip;
    if (rip < (uint64_t)g_code || rip >= (uint64_t)g_code_end) return NULL;
    uint32_t n = __atomic_load_n(&g_nblocks, __ATOMIC_ACQUIRE);
    uint32_t lo = 0, hi = n;                          // last block starting at or below rip
    while (lo < hi) { uint32_t mid = (lo + hi) / 2; if ((uint64_t)g_blist[mid]->code <= rip) lo = mid + 1; else hi = mid; }
    if (!lo) return NULL;
    JBlock *b = g_blist[lo - 1];
    if (rip >= (uint64_t)b->code + b->len) return NULL;
    uint32_t off = (uint32_t)(rip - (uint64_t)b->code), i = 0;
    CPU *c = (CPU *)ss->__rbx;
    const uint32_t *win = b->ioff + b->ninsn;
    int inwin = 0;
    for (uint32_t k = 0; k < b->nwin; k++) if (off >= win[2 * k] && off < win[2 * k + 1]) { inwin = 1; break; }
    if (!inwin)
        for (int r = 0; r < 32; r++) if (b->rmap[r] >= 0) {
            uint64_t v = *ss_reg(ss, b->rmap[r]);
            if (r == 31) c->sp = v; else c->x[r] = v;
        }
    if (!inwin)
        for (int r = 0; r < 32; r++) if (b->vmap[r] >= 0) memcpy(&c->vr[r], (&uc->uc_mcontext->__fs.__fpu_xmm0) + b->vmap[r], 16);
    const uint32_t *cold = win + 2 * b->nwin;
    if (b->ncold && off >= cold[0]) {                 // out-of-line slow path of instruction cold[2k+1]
        uint32_t k = 0;
        while (k + 1 < b->ncold && cold[2 * (k + 1)] <= off) k++;
        i = cold[2 * k + 1];
        // The fast path of instruction i has begun (its slow path finishes it): as in the
        // interpreter, an instruction in progress or done reports the next pc.
        c->pc = b->pc + 4ull * i + 4;
        return c;
    }
    while (i + 1 < b->ninsn && b->ioff[i + 1] <= off) i++;
    uint64_t ipc = b->pc + 4ull * i;
    c->pc = (fault || off > b->ioff[i]) ? ipc + 4 : ipc;
    return c;
}

int jit_in_cache(uint64_t rip) { return g_ok && rip >= (uint64_t)g_code && rip < (uint64_t)g_code_end; }
// (Without the JIT the CPU struct's NZCV is always exact: only translated code leaves it stale.)
int jit_flags_dead(uint64_t pc) { return g_ok && flags_dead_at(pc); }
int jit_sets_flags(uint64_t pc) {
    Image *im = image_for_code(pc);
    return im && pc >= im->text_lo && pc + 4 <= im->text_hi && flag_use(*(const uint32_t *)pc) == 1;
}

int jit_precise(void *uc_, CPU **cp, uint64_t *pcp) {
    ucontext_t *uc = uc_;
    if (!g_ok || !uc || !uc->uc_mcontext) return -1;
    _STRUCT_X86_THREAD_STATE64 *ss = &uc->uc_mcontext->__ss;
    uint64_t rip = ss->__rip;
    if (rip < (uint64_t)g_code || rip >= (uint64_t)g_code_end) return -1;
    uint32_t n = __atomic_load_n(&g_nblocks, __ATOMIC_ACQUIRE);
    uint32_t lo = 0, hi = n;
    while (lo < hi) { uint32_t mid = (lo + hi) / 2; if ((uint64_t)g_blist[mid]->code <= rip) lo = mid + 1; else hi = mid; }
    if (!lo) return 0;
    JBlock *b = g_blist[lo - 1];
    if (rip >= (uint64_t)b->code + b->len) return 0;        // a stub, a thunk, the entry/exit code
    uint32_t off = (uint32_t)(rip - (uint64_t)b->code);
    const uint32_t *win = b->ioff + b->ninsn, *cold = win + 2 * b->nwin;
    for (uint32_t k = 0; k < b->nwin; k++) if (off >= win[2 * k] && off < win[2 * k + 1]) return 0;
    if (b->ncold && off >= cold[0]) return 0;
    // the instruction whose code starts here (the last one: an instruction without code has no effect)
    int i = -1;
    for (uint32_t k = 0; k < b->ninsn && b->ioff[k] <= off; k++) if (b->ioff[k] == off) i = (int)k;
    if (i < 0) return 0;
    const uint8_t *fl = (const uint8_t *)(cold + 2 * b->ncold);
    if (fl[i] == FL_LOST) return 0;
    CPU *c = (CPU *)ss->__rbx;
    for (int r = 0; r < 32; r++) if (b->rmap[r] >= 0) {
        uint64_t v = *ss_reg(ss, b->rmap[r]);
        if (r == 31) c->sp = v; else c->x[r] = v;
    }
    for (int r = 0; r < 32; r++) if (b->vmap[r] >= 0) memcpy(&c->vr[r], (&uc->uc_mcontext->__fs.__fpu_xmm0) + b->vmap[r], 16);
    if (fl[i] != FL_STRUCT) {                                // NZCV in the host flags (see cc_host)
        uint64_t f = ss->__rflags;
        int cf = f & 1, zf = (f >> 6) & 1, sf = (f >> 7) & 1, of = (f >> 11) & 1;
        if (fl[i] == HF_FCMP) { c->n = cf; c->z = zf; c->c = !cf; c->v = 0; }
        else { c->n = sf; c->z = zf; c->c = fl[i] == HF_SUB ? !cf : cf; c->v = of; }
    }
    *cp = c; *pcp = b->pc + 4ull * (uint64_t)i;
    return 1;
}
