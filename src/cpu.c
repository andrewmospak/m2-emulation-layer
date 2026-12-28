// AArch64 interpreter: integer, branch, system and load/store instructions.
// Guest memory is host memory (identity mapped), so loads/stores are direct.
#include "a64.h"
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mach/mach_time.h>
#include <signal.h>

#define BITS(x, hi, lo) (((x) >> (lo)) & ((1ull << ((hi) - (lo) + 1)) - 1))
#define BIT(x, n) (((x) >> (n)) & 1)

static inline uint64_t sext(uint64_t v, int bits) { return (uint64_t)((int64_t)(v << (64 - bits)) >> (64 - bits)); }
static inline uint64_t rX(CPU *c, int r) { return r == 31 ? 0 : c->x[r]; }
static inline uint64_t rXSP(CPU *c, int r) { return r == 31 ? c->sp : c->x[r]; }
static inline void wX(CPU *c, int r, uint64_t v) { if (r != 31) c->x[r] = v; }
static inline void wXSP(CPU *c, int r, uint64_t v) { if (r == 31) c->sp = v; else c->x[r] = v; }

static inline uint64_t ld(uint64_t a, int bytes) {
    switch (bytes) {
    case 1: return *(volatile uint8_t *)a;
    case 2: { uint16_t v; memcpy(&v, (void *)a, 2); return v; }
    case 4: { uint32_t v; memcpy(&v, (void *)a, 4); return v; }
    default: { uint64_t v; memcpy(&v, (void *)a, 8); return v; }
    }
}
static inline void st(uint64_t a, int bytes, uint64_t v) {
    switch (bytes) {
    case 1: *(volatile uint8_t *)a = (uint8_t)v; break;
    case 2: { uint16_t t = v; memcpy((void *)a, &t, 2); break; }
    case 4: { uint32_t t = v; memcpy((void *)a, &t, 4); break; }
    default: memcpy((void *)a, &v, 8); break;
    }
}

void a64_fatal_insn(CPU *c, uint32_t insn, uint64_t pc, const char *what) {
    Image *im = image_for_addr(pc);
    fprintf(stderr, "\na64run: %s: instruction 0x%08x at pc=0x%llx", what, insn, (unsigned long long)pc);
    if (im) fprintf(stderr, " (%s +0x%llx)", strrchr(im->path, '/') ? strrchr(im->path, '/') + 1 : im->path,
                    (unsigned long long)(pc - im->header));
    fprintf(stderr, "\n  x0=%llx x1=%llx x2=%llx x3=%llx lr=%llx sp=%llx\n",
            (unsigned long long)c->x[0], (unsigned long long)c->x[1], (unsigned long long)c->x[2],
            (unsigned long long)c->x[3], (unsigned long long)c->x[30], (unsigned long long)c->sp);
    fprintf(stderr, "  (disassemble with: echo 0x%08x | llvm-mc --disassemble -triple=arm64)\n", insn);
    abort();
}

static int cond_holds(CPU *c, int cond) {
    int r;
    switch (cond >> 1) {
    case 0: r = c->z; break;
    case 1: r = c->c; break;
    case 2: r = c->n; break;
    case 3: r = c->v; break;
    case 4: r = c->c && !c->z; break;
    case 5: r = c->n == c->v; break;
    case 6: r = (c->n == c->v) && !c->z; break;
    default: r = 1;
    }
    if ((cond & 1) && cond != 15) r = !r;
    return r;
}

static uint64_t addc(CPU *c, uint64_t a, uint64_t b, int carry, int sf, int setflags) {
    if (sf) {
        unsigned __int128 full = (unsigned __int128)a + b + carry;
        uint64_t r = (uint64_t)full;
        if (setflags) {
            c->n = r >> 63; c->z = r == 0; c->c = (uint32_t)(full >> 64);
            c->v = (uint32_t)(((~(a ^ b)) & (a ^ r)) >> 63);
        }
        return r;
    } else {
        uint32_t a32 = (uint32_t)a, b32 = (uint32_t)b;
        uint64_t full = (uint64_t)a32 + b32 + carry;
        uint32_t r = (uint32_t)full;
        if (setflags) {
            c->n = r >> 31; c->z = r == 0; c->c = (uint32_t)(full >> 32);
            c->v = ((~(a32 ^ b32)) & (a32 ^ r)) >> 31;
        }
        return r;
    }
}

static uint64_t shiftreg(uint64_t v, int type, int amt, int sf) {
    if (!sf) { v &= 0xffffffff; amt &= 31; } else amt &= 63;
    switch (type) {
    case 0: v <<= amt; break;
    case 1: v >>= amt; break;
    case 2: v = sf ? (uint64_t)((int64_t)v >> amt) : (uint32_t)((int32_t)(uint32_t)v >> amt); break;
    case 3: if (amt) v = sf ? (v >> amt) | (v << (64 - amt)) : (uint32_t)(((uint32_t)v >> amt) | ((uint32_t)v << (32 - amt))); break;
    }
    return sf ? v : (v & 0xffffffff);
}

static uint64_t extreg(uint64_t v, int opt, int shift) {
    switch (opt) {
    case 0: v = (uint8_t)v; break;
    case 1: v = (uint16_t)v; break;
    case 2: v = (uint32_t)v; break;
    case 4: v = (uint64_t)(int64_t)(int8_t)v; break;
    case 5: v = (uint64_t)(int64_t)(int16_t)v; break;
    case 6: v = (uint64_t)(int64_t)(int32_t)v; break;
    default: break;
    }
    return v << shift;
}

static int decode_bitmasks(int N, int imms, int immr, int immediate, int M, uint64_t *wm, uint64_t *tm) {
    int comb = (N << 6) | (~imms & 0x3f);
    if (!comb) return 0;
    int len = 31 - __builtin_clz(comb);
    if (len < 1) return 0;
    int levels = (1 << len) - 1;
    if (immediate && (imms & levels) == levels) return 0;
    int S = imms & levels, R = immr & levels;
    int esize = 1 << len;
    int d = (S - R) & (esize - 1);
    uint64_t emask = esize == 64 ? ~0ull : ((1ull << esize) - 1);
    uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
    uint64_t telem = (d + 1 >= 64) ? ~0ull : ((1ull << (d + 1)) - 1);
    if (R) welem = ((welem >> R) | (welem << (esize - R))) & emask;
    uint64_t w = 0, t = 0;
    for (int i = 0; i < M; i += esize) { w |= welem << i; t |= telem << i; }
    if (M == 32) { w &= 0xffffffff; t &= 0xffffffff; }
    *wm = w; if (tm) *tm = t;
    return 1;
}

static inline uint64_t ror(uint64_t v, int r, int M) {
    if (!r) return v;
    if (M == 64) return (v >> r) | (v << (64 - r));
    uint32_t x = (uint32_t)v; return (uint32_t)((x >> r) | (x << (32 - r)));
}

// ---------------------------------------------------------------- data processing (immediate)
// always_inline: the interpreter loop's speed depends on these being inlined into it
static inline __attribute__((always_inline)) void exec_dpimm(CPU *c, uint32_t in, uint64_t pc) {
    int sf = BIT(in, 31), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5);
    switch (BITS(in, 25, 23)) {
    case 0: case 1: { // ADR / ADRP
        uint64_t imm = (BITS(in, 23, 5) << 2) | BITS(in, 30, 29);
        if (BIT(in, 31)) wX(c, Rd, (pc & ~0xfffull) + (sext(imm, 21) << 12));
        else wX(c, Rd, pc + sext(imm, 21));
        return;
    }
    case 2: { // ADD/SUB immediate
        int op = BIT(in, 30), S = BIT(in, 29);
        uint64_t imm = BITS(in, 21, 10) << (BIT(in, 22) ? 12 : 0);
        uint64_t a = rXSP(c, Rn), r;
        r = op ? addc(c, a, ~imm, 1, sf, S) : addc(c, a, imm, 0, sf, S);
        if (!sf) r &= 0xffffffff;
        if (S) wX(c, Rd, r); else wXSP(c, Rd, r);
        return;
    }
    case 4: { // logical immediate
        int opc = BITS(in, 30, 29); uint64_t imm;
        if (!decode_bitmasks(BIT(in, 22), BITS(in, 15, 10), BITS(in, 21, 16), 1, sf ? 64 : 32, &imm, NULL)) break;
        uint64_t a = rX(c, Rn), r;
        switch (opc) {
        case 0: r = a & imm; break;
        case 1: r = a | imm; break;
        case 2: r = a ^ imm; break;
        default: r = a & imm; break;
        }
        if (!sf) r &= 0xffffffff;
        if (opc == 3) { c->n = sf ? r >> 63 : (r >> 31) & 1; c->z = r == 0; c->c = 0; c->v = 0; wX(c, Rd, r); }
        else wXSP(c, Rd, r);
        return;
    }
    case 5: { // move wide
        int opc = BITS(in, 30, 29), hw = BITS(in, 22, 21);
        uint64_t imm = BITS(in, 20, 5) << (hw * 16), r;
        if (opc == 0) r = ~imm;
        else if (opc == 2) r = imm;
        else if (opc == 3) r = (rX(c, Rd) & ~(0xffffull << (hw * 16))) | imm;
        else break;
        if (!sf) r &= 0xffffffff;
        wX(c, Rd, r);
        return;
    }
    case 6: { // bitfield
        int opc = BITS(in, 30, 29), N = BIT(in, 22), immr = BITS(in, 21, 16), imms = BITS(in, 15, 10);
        int M = sf ? 64 : 32;
        uint64_t wmask, tmask;
        if (!decode_bitmasks(N, imms, immr, 0, M, &wmask, &tmask)) break;
        uint64_t src = rX(c, Rn), dst = rX(c, Rd), r;
        if (!sf) src &= 0xffffffff;
        uint64_t bot;
        if (opc == 0) { // SBFM
            bot = ror(src, immr, M) & wmask;
            uint64_t top = BIT(src, imms) ? (M == 64 ? ~0ull : 0xffffffffull) : 0;
            r = (top & ~tmask) | (bot & tmask);
        } else if (opc == 1) { // BFM
            bot = (dst & ~wmask) | (ror(src, immr, M) & wmask);
            r = (dst & ~tmask) | (bot & tmask);
        } else if (opc == 2) { // UBFM
            r = ror(src, immr, M) & wmask & tmask;
        } else break;
        if (!sf) r &= 0xffffffff;
        wX(c, Rd, r);
        return;
    }
    case 7: { // EXTR
        int Rm = BITS(in, 20, 16), lsb = BITS(in, 15, 10);
        uint64_t hi = rX(c, Rn), lo = rX(c, Rm), r;
        if (sf) r = lsb ? (lo >> lsb) | (hi << (64 - lsb)) : lo;
        else { uint32_t h = hi, l = lo; r = lsb ? (uint32_t)((l >> lsb) | (h << (32 - lsb))) : l; }
        wX(c, Rd, r);
        return;
    }
    }
    a64_fatal_insn(c, in, pc, "unimplemented data-processing immediate");
}

// ---------------------------------------------------------------- system registers
// The generic timer counts in mach_absolute_time units, so every time source the guest has agrees:
// CNTVCT_EL0 = mach_absolute_time() (which the native libraries and their time stamps, such as
// CoreAudio's host time, also use), and CNTFRQ_EL0 its rate, as mach_timebase_info and
// hw.tbfrequency report it (1 GHz on Intel Macs; Armv8.6 mandates a 1 GHz counter too).
static uint64_t cntvct(void) { return mach_absolute_time(); }
static uint64_t cntfrq(void) {
    static uint64_t f;
    if (!f) { mach_timebase_info_data_t tb; mach_timebase_info(&tb); f = tb.numer ? 1000000000ull * tb.denom / tb.numer : 1000000000ull; }
    return f;
}

// The host thread's TSD array (x86_64 %gs base). Slot numbers and pthread keys are the same on
// arm64, so guest code that indexes TPIDRRO_EL0 directly (Go's TLS probe, inlined
// _os_tsd_get_direct) sees the values native pthread_getspecific/setspecific use.
#include <pthread.h>
static long tsd_off = -1;
static uint64_t host_tsd_base(void) {
    if (__builtin_expect(tsd_off < 0, 0)) {
        pthread_key_t k; const uint64_t magic = 0x5a5a3c3ca64a64ull;
        pthread_key_create(&k, NULL); pthread_setspecific(k, (void *)magic);
        const uint64_t *self = (const uint64_t *)pthread_self();
        for (long i = 0; i < 2048; i++) if (self[i] == magic) { tsd_off = (long)((char *)&self[i - k] - (char *)self); break; }
        pthread_setspecific(k, NULL); pthread_key_delete(k);
        if (tsd_off < 0) tsd_off = 0;
    }
    return (uint64_t)pthread_self() + tsd_off;
}

static inline __attribute__((always_inline)) void exec_system(CPU *c, uint32_t in, uint64_t pc) {
    if ((in & 0xfffff01f) == 0xd503201f) return;              // HINT (NOP, YIELD, BTI, PAC hints...)
    if ((in & 0xfffff0ff) == 0xd503305f) { c->excl_addr = 0; return; } // CLREX
    if ((in & 0xfffff09f) == 0xd503309f) { __sync_synchronize(); return; } // DSB/DMB/ISB/SB
    if ((in & 0xffffff1f) == 0xd500401f && BITS(in, 7, 5) <= 2) { // op1=0 CRm=0: CFINV / XAFLAG / AXFLAG
        int z = c->z, cf = c->c, v = c->v;
        switch (BITS(in, 7, 5)) {
        case 0: c->c = !cf; break;                                                          // CFINV
        case 1: c->n = !cf && !z; c->z = z && cf; c->c = cf || z; c->v = !cf && z; break; // XAFLAG
        case 2: c->n = 0; c->z = z || v; c->c = cf && !v; c->v = 0; break;                 // AXFLAG
        }
        return;
    }
    if ((in & 0xfffff8ff) == 0xd503407f && BITS(in, 10, 9)) { // MSR SVCRSM/SVCRZA/SVCRSMZA, #imm (SMSTART, SMSTOP); CRm<3> = 1 is unallocated
        uint32_t m = BITS(in, 10, 9);                         // CRm<2:1>: 1 SM, 2 ZA, 3 both; CRm<0>: the value
        a64_svcr_write(c, BIT(in, 8) ? c->svcr | m : c->svcr & ~m);
        return;
    }
    if ((in & 0xfff8f01f) == 0xd500401f) return;              // MSR (immediate) to PSTATE fields
    int L = BIT(in, 21), Rt = BITS(in, 4, 0);
    uint32_t key = BITS(in, 20, 5); // op0:op1:CRn:CRm:op2
    if (BITS(in, 31, 22) == 0x354 && BIT(in, 20) == 0 && BIT(in, 19) == 1) { // SYS / SYSL (DC, IC, ...)
        // DC ZVA = op1=3 CRn=7 CRm=4 op2=1
        if (!L && BITS(in, 18, 16) == 3 && BITS(in, 15, 12) == 7 && BITS(in, 11, 8) == 4 && BITS(in, 7, 5) == 1)
            memset((void *)(rX(c, Rt) & ~63ull), 0, 64);
        return;
    }
    if (BITS(in, 31, 22) == 0x354 && BIT(in, 20) == 1) { // MRS / MSR (register)
#define SR(op0, op1, crn, crm, op2) (((op0 & 1) << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2)
        uint64_t *slot = NULL; uint64_t val = 0; uint64_t dummy;
        switch (key & 0x7fff) {
        case SR(3, 3, 4, 2, 0): // NZCV
            if (L) { wX(c, Rt, ((uint64_t)c->n << 31) | ((uint64_t)c->z << 30) | ((uint64_t)c->c << 29) | ((uint64_t)c->v << 28)); }
            else { uint64_t v = rX(c, Rt); c->n = BIT(v, 31); c->z = BIT(v, 30); c->c = BIT(v, 29); c->v = BIT(v, 28); }
            return;
        case SR(3, 3, 4, 4, 0): if (L) wX(c, Rt, c->fpcr); else c->fpcr = (uint32_t)rX(c, Rt); return;
        case SR(3, 3, 4, 4, 1): if (L) wX(c, Rt, a64_fpsr_get(c)); else a64_fpsr_set(c, (uint32_t)rX(c, Rt)); return;
        case SR(3, 3, 13, 0, 2): slot = &c->tpidr; break;
        case SR(3, 3, 13, 0, 5): slot = &c->tpidr2; break;  // TPIDR2_EL0 (SME lazy ZA save)
        case SR(3, 3, 4, 2, 2):                              // SVCR
            if (L) wX(c, Rt, c->svcr); else a64_svcr_write(c, (uint32_t)rX(c, Rt));
            return;
        case SR(3, 3, 13, 0, 3): (void)val; dummy = host_tsd_base(); slot = &dummy; break; // TPIDRRO_EL0: the real thread TSD
        case SR(3, 3, 14, 0, 0): dummy = cntfrq(); slot = &dummy; break;   // CNTFRQ
        case SR(3, 3, 14, 0, 1): case SR(3, 3, 14, 0, 2): // CNTPCT / CNTVCT
        case SR(3, 3, 14, 0, 5): case SR(3, 3, 14, 0, 6): // CNTPCTSS / CNTVCTSS
            dummy = cntvct(); slot = &dummy; break;
        case SR(3, 3, 0, 0, 7): dummy = 4; slot = &dummy; break; // DCZID_EL0: 64-byte DC ZVA
        case SR(3, 0, 0, 0, 0): dummy = 0x610f0000; slot = &dummy; break; // MIDR
        default: dummy = 0; slot = &dummy; break;
        }
        if (L) wX(c, Rt, *slot); else *slot = rX(c, Rt);
        return;
    }
    a64_fatal_insn(c, in, pc, "unimplemented system instruction");
}

// ---------------------------------------------------------------- branches
// BRK / HLT: __builtin_trap() and Swift runtime checks. As on Apple silicon the
// process gets SIGTRAP; a guest handler that returns re-runs the trap.
// The location is only printed with A64RUN_LOG: real hardware prints nothing.
static __attribute__((noinline, cold)) void guest_trap(CPU *c, uint32_t in, uint64_t pc) {
    if (g_log_calls) {
        Image *im = image_for_addr(pc); uint64_t start = 0;
        const char *fn = guest_symbol_at(pc, &start);
        fprintf(stderr, "a64run: guest trap (brk #0x%x) at pc=0x%llx", (unsigned)BITS(in, 20, 5), (unsigned long long)pc);
        if (im) fprintf(stderr, " (%s +0x%llx", strrchr(im->path, '/') ? strrchr(im->path, '/') + 1 : im->path, (unsigned long long)(pc - im->header));
        if (im && fn) fprintf(stderr, ", in %s+0x%llx", fn, (unsigned long long)(pc - start));
        fprintf(stderr, "%s\n", im ? ")" : "");
    }
    raise(SIGTRAP);
    c->pc = pc;
}

static inline __attribute__((always_inline)) void exec_branch(CPU *c, uint32_t in, uint64_t pc) {
    uint32_t top6 = in >> 26;
    if (top6 == 0x05) { c->pc = pc + sext(BITS(in, 25, 0) << 2, 28); return; }                         // B
    if (top6 == 0x25) { c->x[30] = pc + 4; c->pc = pc + sext(BITS(in, 25, 0) << 2, 28); return; }        // BL
    if ((in >> 24) == 0x54) {                                                                          // B.cond, BC.cond (the hinted form runs the same)
        if (cond_holds(c, in & 0xf)) c->pc = pc + sext(BITS(in, 23, 5) << 2, 21);
        return;
    }
    if (BITS(in, 30, 25) == 0x1a) {                                                                      // CBZ/CBNZ
        uint64_t v = rX(c, in & 31); if (!BIT(in, 31)) v &= 0xffffffff;
        if ((v == 0) != BIT(in, 24)) c->pc = pc + sext(BITS(in, 23, 5) << 2, 21);
        return;
    }
    if (BITS(in, 30, 25) == 0x1b) {                                                                      // TBZ/TBNZ
        int bit = (BIT(in, 31) << 5) | BITS(in, 23, 19);
        if (BIT(rX(c, in & 31), bit) == BIT(in, 24)) c->pc = pc + sext(BITS(in, 18, 5) << 2, 16);
        return;
    }
    if (BITS(in, 31, 25) == 0x6b) {                                                                      // BR/BLR/RET (+PAC forms)
        int opc = BITS(in, 24, 21), Rn = BITS(in, 9, 5);
        uint64_t target = rX(c, Rn);
        if (opc == 0 || opc == 2 || opc == 8 || opc == 10) { // BR, RET, BRAA*, RETAA*
            if (opc == 2 && BITS(in, 15, 10) != 0) target = c->x[30]; // RETAA/RETAB
            c->pc = target; return;
        }
        if (opc == 1 || opc == 9) { c->x[30] = pc + 4; c->pc = target; return; }
    }
    if ((in >> 24) == 0xd4) {                                                                            // exceptions
        int opc = BITS(in, 23, 21);
        if (opc == 1 || opc == 2) { guest_trap(c, in, pc); return; } // BRK / HLT
        if (opc == 0) a64_fatal_insn(c, in, pc, "direct system call (svc) is not supported");
    }
    if ((in >> 22) == 0x354) { exec_system(c, in, pc); return; }
    a64_fatal_insn(c, in, pc, "unimplemented branch/system");
}

// ---------------------------------------------------------------- data processing (register)
static inline __attribute__((always_inline)) void exec_dpreg(CPU *c, uint32_t in, uint64_t pc) {
    int sf = BIT(in, 31), Rd = BITS(in, 4, 0), Rn = BITS(in, 9, 5), Rm = BITS(in, 20, 16);
    if (!BIT(in, 28)) {
        if (!BIT(in, 24)) { // logical (shifted register)
            int opc = BITS(in, 30, 29), N = BIT(in, 21);
            uint64_t b = shiftreg(rX(c, Rm), BITS(in, 23, 22), BITS(in, 15, 10), sf);
            if (N) b = ~b;
            uint64_t a = rX(c, Rn), r;
            switch (opc) { case 0: case 3: r = a & b; break; case 1: r = a | b; break; default: r = a ^ b; break; }
            if (!sf) r &= 0xffffffff;
            if (opc == 3) { c->n = sf ? r >> 63 : (r >> 31) & 1; c->z = r == 0; c->c = 0; c->v = 0; }
            wX(c, Rd, r);
            return;
        }
        int op = BIT(in, 30), S = BIT(in, 29);
        if (!BIT(in, 21)) { // add/sub shifted
            uint64_t b = shiftreg(rX(c, Rm), BITS(in, 23, 22), BITS(in, 15, 10), sf);
            uint64_t r = op ? addc(c, rX(c, Rn), ~b, 1, sf, S) : addc(c, rX(c, Rn), b, 0, sf, S);
            wX(c, Rd, sf ? r : (r & 0xffffffff));
        } else { // add/sub extended
            uint64_t b = extreg(rX(c, Rm), BITS(in, 15, 13), BITS(in, 12, 10));
            uint64_t r = op ? addc(c, rXSP(c, Rn), ~b, 1, sf, S) : addc(c, rXSP(c, Rn), b, 0, sf, S);
            if (!sf) r &= 0xffffffff;
            if (S) wX(c, Rd, r); else wXSP(c, Rd, r);
        }
        return;
    }
    int op2 = BITS(in, 24, 21);
    if (op2 == 0 && BITS(in, 30, 29) == 1 && BITS(in, 14, 10) == 1 && !BIT(in, 4) && sf) { // RMIF
        uint64_t t = ror(rX(c, Rn), BITS(in, 20, 15), 64);
        int mask = in & 15;
        if (mask & 8) c->n = BIT(t, 3);
        if (mask & 4) c->z = BIT(t, 2);
        if (mask & 2) c->c = BIT(t, 1);
        if (mask & 1) c->v = BIT(t, 0);
        return;
    }
    if (op2 == 0 && BITS(in, 30, 29) == 1 && !sf && BITS(in, 20, 15) == 0 && BITS(in, 13, 10) == 2 && Rd == 13) { // SETF8/SETF16
        int msb = BIT(in, 14) ? 15 : 7;
        uint64_t a = rX(c, Rn);
        c->n = BIT(a, msb); c->z = (a & ((2ull << msb) - 1)) == 0; c->v = BIT(a, msb + 1) ^ BIT(a, msb);
        return;
    }
    if (op2 == 0) { // ADC/SBC
        if (BITS(in, 15, 10)) a64_fatal_insn(c, in, pc, "unimplemented add/sub with carry form");
        int op = BIT(in, 30), S = BIT(in, 29);
        uint64_t b = rX(c, Rm); if (op) b = ~b;
        uint64_t r = addc(c, rX(c, Rn), b, c->c, sf, S);
        wX(c, Rd, sf ? r : (r & 0xffffffff));
        return;
    }
    if (op2 == 2) { // CCMN/CCMP
        int op = BIT(in, 30);
        uint64_t b = BIT(in, 11) ? (uint64_t)Rm : rX(c, Rm);
        if (cond_holds(c, BITS(in, 15, 12))) {
            if (op) addc(c, rX(c, Rn), ~b, 1, sf, 1); else addc(c, rX(c, Rn), b, 0, sf, 1);
        } else { int f = in & 15; c->n = BIT(f, 3); c->z = BIT(f, 2); c->c = BIT(f, 1); c->v = BIT(f, 0); }
        return;
    }
    if (op2 == 4) { // conditional select
        int op = BIT(in, 30), o2 = BITS(in, 11, 10);
        uint64_t r;
        if (cond_holds(c, BITS(in, 15, 12))) r = rX(c, Rn);
        else {
            r = rX(c, Rm);
            if (op) r = ~r;
            if (o2 & 1) r += 1;
        }
        wX(c, Rd, sf ? r : (r & 0xffffffff));
        return;
    }
    if (op2 == 6) {
        if (BIT(in, 30)) { // 1-source
            int opc = BITS(in, 15, 10); uint64_t a = rX(c, Rn), r = 0;
            // PAC*/AUT*/XPAC*: no PAC keys, so pointers are never signed. The Z forms (opc 8-15) and
            // XPACI/XPACD (16, 17) exist only with Rn = 31; other Rn values are unallocated.
            if (sf && Rm == 1 && (opc <= 7 || (opc <= 17 && Rn == 31))) return;
            if (Rm != 0) a64_fatal_insn(c, in, pc, "unimplemented 1-source op");
            if (!sf) a &= 0xffffffff;
            switch (opc) {
            case 0: { // RBIT
                r = 0; int w = sf ? 64 : 32;
                for (int i = 0; i < w; i++) if (BIT(a, i)) r |= 1ull << (w - 1 - i);
                break;
            }
            case 1: { // REV16
                r = ((a & 0x00ff00ff00ff00ffull) << 8) | ((a >> 8) & 0x00ff00ff00ff00ffull);
                break;
            }
            case 2: r = sf ? (((uint64_t)__builtin_bswap32((uint32_t)(a >> 32)) << 32) | __builtin_bswap32((uint32_t)a))
                           : __builtin_bswap32((uint32_t)a); break; // REV32 / REV (32-bit)
            case 3: r = __builtin_bswap64(a); break;
            case 4: r = sf ? (a ? __builtin_clzll(a) : 64) : ((uint32_t)a ? __builtin_clz((uint32_t)a) : 32); break;
            case 5: { // CLS
                if (sf) { uint64_t t = a ^ (uint64_t)((int64_t)a >> 1); t &= ~(1ull << 63); r = t ? __builtin_clzll(t) - 1 : 63; }
                else { uint32_t x = (uint32_t)a; uint32_t t = x ^ (uint32_t)((int32_t)x >> 1); t &= 0x7fffffff; r = t ? __builtin_clz(t) - 1 : 31; }
                break;
            }
            default: a64_fatal_insn(c, in, pc, "unimplemented 1-source op");
            }
            wX(c, Rd, sf ? r : (r & 0xffffffff));
            return;
        } else { // 2-source
            int opc = BITS(in, 15, 10);
            uint64_t a = rX(c, Rn), b = rX(c, Rm), r = 0;
            switch (opc) {
            case 2: r = sf ? (b ? a / b : 0) : ((uint32_t)b ? (uint32_t)a / (uint32_t)b : 0); break;
            case 3:
                if (sf) { int64_t x = a, y = b; r = y == 0 ? 0 : (y == -1 ? (uint64_t)(-(uint64_t)x) : (uint64_t)(x / y)); }
                else { int32_t x = a, y = b; r = y == 0 ? 0 : (y == -1 ? (uint32_t)(-(uint32_t)x) : (uint32_t)(x / y)); }
                break;
            case 8: case 9: case 10: case 11: r = shiftreg(a, opc - 8, (int)(b & (sf ? 63 : 31)), sf); break;
            case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: { // CRC32{B,H,W,X}, CRC32C
                int sz = 1 << (opc & 3); int cc = BIT(opc, 2);
                uint32_t poly = cc ? 0x82F63B78u : 0xEDB88320u, crc = (uint32_t)a;
                for (int i = 0; i < sz; i++) { crc ^= (uint8_t)(b >> (8 * i)); for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (poly & -(crc & 1)); }
                r = crc; break;
            }
            default: a64_fatal_insn(c, in, pc, "unimplemented 2-source op");
            }
            wX(c, Rd, sf ? r : (r & 0xffffffff));
            return;
        }
    }
    if (op2 & 8) { // 3-source
        int op31 = BITS(in, 23, 21), o0 = BIT(in, 15), Ra = BITS(in, 14, 10);
        uint64_t a = rX(c, Rn), b = rX(c, Rm), acc = rX(c, Ra), r;
        switch (op31) {
        case 0: r = o0 ? acc - a * b : acc + a * b; if (!sf) r &= 0xffffffff; break;
        case 1: { int64_t p = (int64_t)(int32_t)a * (int64_t)(int32_t)b; r = o0 ? acc - p : acc + p; break; }
        case 5: { uint64_t p = (uint64_t)(uint32_t)a * (uint32_t)b; r = o0 ? acc - p : acc + p; break; }
        case 2: r = (uint64_t)(((__int128)(int64_t)a * (int64_t)b) >> 64); break;
        case 6: r = (uint64_t)(((unsigned __int128)a * b) >> 64); break;
        default: a64_fatal_insn(c, in, pc, "unimplemented 3-source op"); return;
        }
        wX(c, Rd, r);
        return;
    }
    a64_fatal_insn(c, in, pc, "unimplemented data-processing register");
}

// ---------------------------------------------------------------- loads & stores
static uint64_t atomic_rmw(uint64_t addr, int bytes, int op, uint64_t operand) {
    // op: 0 add 1 clr 2 eor 3 set 4 smax 5 smin 6 umax 7 umin 8 swp
    uint64_t mask = bytes == 8 ? ~0ull : ((1ull << (bytes * 8)) - 1);
    for (;;) {
        uint64_t old = ld(addr, bytes) & mask, nv;
        int64_t so = (int64_t)sext(old, bytes * 8), sv = (int64_t)sext(operand & mask, bytes * 8);
        uint64_t v = operand & mask;
        switch (op) {
        case 0: nv = old + v; break;
        case 1: nv = old & ~v; break;
        case 2: nv = old ^ v; break;
        case 3: nv = old | v; break;
        case 4: nv = so > sv ? old : v; break;
        case 5: nv = so < sv ? old : v; break;
        case 6: nv = old > v ? old : v; break;
        case 7: nv = old < v ? old : v; break;
        default: nv = v; break;
        }
        nv &= mask;
        int ok;
        switch (bytes) {
        case 1: { uint8_t e = old; ok = __atomic_compare_exchange_n((uint8_t *)addr, &e, (uint8_t)nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); break; }
        case 2: { uint16_t e = old; ok = __atomic_compare_exchange_n((uint16_t *)addr, &e, (uint16_t)nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); break; }
        case 4: { uint32_t e = old; ok = __atomic_compare_exchange_n((uint32_t *)addr, &e, (uint32_t)nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); break; }
        default: { uint64_t e = old; ok = __atomic_compare_exchange_n((uint64_t *)addr, &e, nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); break; }
        }
        if (ok) return old;
    }
}

static int cas(uint64_t addr, int bytes, uint64_t *expected, uint64_t nv) {
    switch (bytes) {
    case 1: { uint8_t e = *expected; int ok = __atomic_compare_exchange_n((uint8_t *)addr, &e, (uint8_t)nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); *expected = e; return ok; }
    case 2: { uint16_t e = *expected; int ok = __atomic_compare_exchange_n((uint16_t *)addr, &e, (uint16_t)nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); *expected = e; return ok; }
    case 4: { uint32_t e = *expected; int ok = __atomic_compare_exchange_n((uint32_t *)addr, &e, (uint32_t)nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); *expected = e; return ok; }
    default: { uint64_t e = *expected; int ok = __atomic_compare_exchange_n((uint64_t *)addr, &e, nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); *expected = e; return ok; }
    }
}

static int cas128(uint64_t addr, uint64_t *e0, uint64_t *e1, uint64_t n0, uint64_t n1) {
    unsigned __int128 e = ((unsigned __int128)*e1 << 64) | *e0, n = ((unsigned __int128)n1 << 64) | n0;
    int ok = __sync_bool_compare_and_swap((unsigned __int128 *)addr, e, n);
    if (!ok) { unsigned __int128 cur = __sync_val_compare_and_swap((unsigned __int128 *)addr, e, e); *e0 = (uint64_t)cur; *e1 = (uint64_t)(cur >> 64); }
    return ok;
}

static void exec_exclusive(CPU *c, uint32_t in, uint64_t pc) {
    int size = BITS(in, 31, 30), o2 = BIT(in, 23), L = BIT(in, 22), o1 = BIT(in, 21);
    int Rs = BITS(in, 20, 16), Rt2 = BITS(in, 14, 10), Rn = BITS(in, 9, 5), Rt = BITS(in, 4, 0);
    uint64_t addr = rXSP(c, Rn);
    int bytes = 1 << size;
    uint64_t mask = bytes == 8 ? ~0ull : ((1ull << (bytes * 8)) - 1);
    if (!o2 && !o1) { // LDXR/STXR
        if (L) { uint64_t v = ld(addr, bytes); c->excl_addr = addr; c->excl_val = v; c->excl_size = bytes; wX(c, Rt, v); }
        else {
            int fail = 1;
            if (c->excl_addr == addr && c->excl_size == bytes) { uint64_t e = c->excl_val; fail = !cas(addr, bytes, &e, rX(c, Rt) & mask); }
            c->excl_addr = 0; wX(c, Rs, fail);
        }
        return;
    }
    if (!o2 && o1) {
        if (size >= 2) { // LDXP/STXP
            int eb = size == 3 ? 8 : 4;
            if (L) {
                uint64_t a = ld(addr, eb), b = ld(addr + eb, eb);
                c->excl_addr = addr; c->excl_val = a; c->excl_val2 = b; c->excl_size = eb * 2;
                wX(c, Rt, a); wX(c, Rt2, b);
            } else {
                int fail = 1;
                if (c->excl_addr == addr && c->excl_size == eb * 2) {
                    if (eb == 8) { uint64_t e0 = c->excl_val, e1 = c->excl_val2; fail = !cas128(addr, &e0, &e1, rX(c, Rt), rX(c, Rt2)); }
                    else { uint64_t e = c->excl_val | (c->excl_val2 << 32); fail = !cas(addr, 8, &e, (rX(c, Rt) & 0xffffffff) | (rX(c, Rt2) << 32)); }
                }
                c->excl_addr = 0; wX(c, Rs, fail);
            }
            return;
        }
        // CASP (size 0 = 32-bit pair, 1 = 64-bit pair)
        if (size == 1) {
            uint64_t e0 = rX(c, Rs), e1 = rX(c, Rs + 1);
            cas128(addr, &e0, &e1, rX(c, Rt), rX(c, Rt + 1));
            wX(c, Rs, e0); wX(c, Rs + 1, e1);
        } else {
            uint64_t e = (rX(c, Rs) & 0xffffffff) | (rX(c, Rs + 1) << 32);
            cas(addr, 8, &e, (rX(c, Rt) & 0xffffffff) | (rX(c, Rt + 1) << 32));
            wX(c, Rs, e & 0xffffffff); wX(c, Rs + 1, e >> 32);
        }
        return;
    }
    if (o2 && !o1) { // LDAR/STLR family
        __sync_synchronize();
        if (L) wX(c, Rt, ld(addr, bytes)); else st(addr, bytes, rX(c, Rt));
        __sync_synchronize();
        return;
    }
    // CAS
    uint64_t e = rX(c, Rs) & mask;
    cas(addr, bytes, &e, rX(c, Rt) & mask);
    wX(c, Rs, e);
}

static inline __attribute__((always_inline)) void exec_ldst(CPU *c, uint32_t in, uint64_t pc) {
    int V = BIT(in, 26);
    if ((in & 0x3f000000) == 0x08000000) { exec_exclusive(c, in, pc); return; }
    if (V && (in & 0xbe000000) == 0x0c000000) { if (exec_simd_ldst(c, in)) return; a64_fatal_insn(c, in, pc, "unimplemented SIMD load/store"); }
    int op = BITS(in, 29, 27), Rt = BITS(in, 4, 0), Rn = BITS(in, 9, 5);

    if (op == 3 && BITS(in, 25, 24) == 0) { // load literal
        int opc = BITS(in, 31, 30);
        uint64_t addr = pc + sext(BITS(in, 23, 5) << 2, 21);
        if (!V) {
            if (opc == 0) wX(c, Rt, ld(addr, 4));
            else if (opc == 1) wX(c, Rt, ld(addr, 8));
            else if (opc == 2) wX(c, Rt, sext(ld(addr, 4), 32));
        } else {
            int bytes = 4 << opc;
            memset(&c->vr[Rt], 0, 16); memcpy(&c->vr[Rt], (void *)addr, bytes);
        }
        return;
    }
    if (op == 3 && BITS(in, 25, 24) == 1 && !V && !BIT(in, 21) && BITS(in, 11, 10) == 0) { // LDAPUR*/STLUR (RCpc, unscaled)
        int size = BITS(in, 31, 30), opc = BITS(in, 23, 22), bytes = 1 << size;
        if ((opc == 2 && size == 3) || (opc == 3 && size >= 2)) a64_fatal_insn(c, in, pc, "unallocated RCpc load/store");
        uint64_t addr = rXSP(c, Rn) + sext(BITS(in, 20, 12), 9);
        if (opc == 0) { __sync_synchronize(); st(addr, bytes, rX(c, Rt)); return; }
        uint64_t v = ld(addr, bytes);
        if (opc == 2) v = sext(v, bytes * 8);
        else if (opc == 3) v = sext(v, bytes * 8) & 0xffffffff;
        wX(c, Rt, v);
        __sync_synchronize();
        return;
    }
    if (op == 5) { // load/store pair
        int opc = BITS(in, 31, 30), mode = BITS(in, 24, 23), L = BIT(in, 22), Rt2 = BITS(in, 14, 10);
        if (V && opc == 3) a64_fatal_insn(c, in, pc, "unallocated load/store pair");
        int scale = V ? 2 + opc : 2 + (opc >> 1);
        int bytes = 1 << scale;
        uint64_t off = sext(BITS(in, 21, 15), 7) << scale;
        uint64_t base = rXSP(c, Rn), addr = (mode == 1) ? base : base + off;
        if (!V) {
            if (L) {
                uint64_t a = ld(addr, bytes), b = ld(addr + bytes, bytes);
                if (opc == 1) { a = sext(a, 32); b = sext(b, 32); }
                wX(c, Rt, a); wX(c, Rt2, b);
            } else { st(addr, bytes, rX(c, Rt)); st(addr + bytes, bytes, rX(c, Rt2)); }
        } else {
            if (L) {
                vreg_t a = {0}, b = {0};
                memcpy(&a, (void *)addr, bytes); memcpy(&b, (void *)(addr + bytes), bytes);
                c->vr[Rt] = a; c->vr[Rt2] = b;
            } else { memcpy((void *)addr, &c->vr[Rt], bytes); memcpy((void *)(addr + bytes), &c->vr[Rt2], bytes); }
        }
        if (mode == 1 || mode == 3) wXSP(c, Rn, base + off);
        return;
    }
    if (op == 7) { // load/store register
        int size = BITS(in, 31, 30), opc = BITS(in, 23, 22);
        int scale = (V && size == 0 && (opc & 2)) ? 4 : size;
        int bytes = 1 << scale;
        uint64_t base = rXSP(c, Rn), addr; int wb = 0; uint64_t wbaddr = 0;
        if (BIT(in, 24)) addr = base + (BITS(in, 21, 10) << scale);
        else if (!BIT(in, 21)) {
            uint64_t imm = sext(BITS(in, 20, 12), 9);
            int mode = BITS(in, 11, 10);
            if (mode == 1) { addr = base; wb = 1; wbaddr = base + imm; }
            else if (mode == 3) { addr = base + imm; wb = 1; wbaddr = addr; }
            else addr = base + imm;
        } else if (BITS(in, 11, 10) == 2) {
            int S = BIT(in, 12);
            addr = base + extreg(rX(c, BITS(in, 20, 16)), BITS(in, 15, 13), S ? scale : 0);
        } else if (BITS(in, 11, 10) == 0 && !V) { // atomic memory operations
            int o3 = BIT(in, 15), aop = BITS(in, 14, 12), Rs = BITS(in, 20, 16);
            int b = 1 << size;
            if (o3 && aop == 4) { wX(c, Rt, ld(base, b)); return; } // LDAPR
            uint64_t old = atomic_rmw(base, b, o3 ? 8 : aop, rX(c, Rs));
            wX(c, Rt, old);
            return;
        } else if (BIT(in, 10) && size == 3 && !V) { // LDRAA/LDRAB: no PAC keys, so the base is used unchanged
            addr = base + (sext((BIT(in, 22) << 9) | BITS(in, 20, 12), 10) << 3);
            wX(c, Rt, ld(addr, 8));
            if (BIT(in, 11)) wXSP(c, Rn, addr);
            return;
        } else { a64_fatal_insn(c, in, pc, "unimplemented load/store form"); return; }

        if (!V) {
            if (opc == 0) st(addr, bytes, rX(c, Rt));
            else if (opc == 1) wX(c, Rt, ld(addr, bytes));
            else if (size == 3 && opc == 2) { /* PRFM */ }
            else if (opc == 2) wX(c, Rt, sext(ld(addr, bytes), bytes * 8));
            else wX(c, Rt, sext(ld(addr, bytes), bytes * 8) & 0xffffffff);
        } else {
            if (opc & 1) { vreg_t t = {0}; memcpy(&t, (void *)addr, bytes); c->vr[Rt] = t; }
            else memcpy((void *)addr, &c->vr[Rt], bytes);
        }
        if (wb) wXSP(c, Rn, wbaddr);
        return;
    }
    a64_fatal_insn(c, in, pc, "unimplemented load/store");
}

// ---------------------------------------------------------------- main loop
// The struct is mmap'd, not malloc'd: a CPU can be made inside a signal handler (the first guest
// signal on a native thread, or one arriving while a thread exits), which may have interrupted
// malloc itself.
CPU *cpu_new(size_t stack_size) {
    CPU *c = mmap(NULL, sizeof *c, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (c == MAP_FAILED) { perror("a64run: cannot allocate a CPU"); abort(); }
    size_t guard = 0x4000;
    uint8_t *stk = mmap(NULL, stack_size + guard, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    mprotect(stk, guard, PROT_NONE);
    c->stack_lo = (uint64_t)stk + guard;
    c->stack_hi = (uint64_t)stk + guard + stack_size;
    c->sp = (c->stack_hi - 512) & ~15ull; // keep slack above sp for stack-arg peeking
    c->tsd[0] = (uint64_t)c->tsd;
    return c;
}
void cpu_free(CPU *c) {
    if (!c) return;
    size_t guard = 0x4000;
    munmap((void *)(c->stack_lo - guard), (size_t)(c->stack_hi - c->stack_lo) + guard);
    munmap(c, sizeof *c);
}

int g_nojit;
void cpu_code_changed(uint64_t lo, uint64_t hi) { jit_invalidate(lo, hi); }

// Decode bitmask immediates exactly as the interpreter does (for the JIT).
int a64_decode_bitmasks(int N, int imms, int immr, int immediate, int M, uint64_t *wm, uint64_t *tm) {
    return decode_bitmasks(N, imms, immr, immediate, M, wm, tm);
}

static inline __attribute__((always_inline)) void exec_insn(CPU *c, uint32_t in, uint64_t pc) {
    switch ((in >> 25) & 0xf) {
    case 0x8: case 0x9: exec_dpimm(c, in, pc); break;
    case 0xa: case 0xb: exec_branch(c, in, pc); break;
    case 0x4: case 0x6: case 0xc: case 0xe: exec_ldst(c, in, pc); break;
    case 0x5: case 0xd: exec_dpreg(c, in, pc); break;
    case 0x7: case 0xf: if (!exec_fp_simd(c, in)) a64_fatal_insn(c, in, pc, "unimplemented FP/SIMD instruction"); break;
    case 0x2: if (!exec_sve(c, in)) a64_fatal_insn(c, in, pc, "unimplemented SVE instruction"); break;
    case 0x0: if (BIT(in, 31)) { if (!exec_sme(c, in)) a64_fatal_insn(c, in, pc, "unimplemented SME instruction"); break; }
        a64_fatal_insn(c, in, pc, "undefined instruction"); break;        // UDF and the reserved space
    default: a64_fatal_insn(c, in, pc, "undefined instruction");
    }
}

// The out-of-line copy of exec_insn, for the JIT's helpers (interp_run has its own inlined copy).
static __attribute__((noinline)) void exec_insn_out(CPU *c, uint32_t in, uint64_t pc) { exec_insn(c, in, pc); }

// One instruction exactly as the interpreter loop runs it (c->pc = pc + 4 first, so branches
// overwrite it and signal handlers see the next pc). The JIT calls this for instructions it
// does not translate itself.
void a64_exec_one(CPU *c, uint32_t in, uint64_t pc) {
    c->pc = pc + 4;
    exec_insn_out(c, in, pc);
}
// FP/SIMD only (the JIT's helper for classes 0x7/0xf).
void a64_exec_fp(CPU *c, uint32_t in, uint64_t pc) {
    c->pc = pc + 4;
    if (!exec_fp_simd(c, in)) a64_fatal_insn(c, in, pc, "unimplemented FP/SIMD instruction");
}


// ---------------------------------------------------------------- watch points (A64RUN_WATCH)
// A64RUN_WATCH=Image+0xOFF[,Image+0xOFF...]: each time the guest reaches one of these addresses
// (offsets from the image's Mach-O header, as in a crash log), the registers and the frame-pointer
// call chain are appended to A64RUN_WATCH_LOG (default ~/Library/Logs/a64run/watch.log; "-" for
// stderr: a program's launcher may swallow its stderr), at most A64RUN_WATCH_MAX times in all (default 40). Blocks
// starting there are interpreted (jit.c), so this costs nothing elsewhere. A diagnostic aid.
typedef struct { char name[64]; uint64_t off; } Watch;
static Watch g_watch[16];
int g_nwatch;
static int g_watch_left = 40;
static FILE *g_wf;
void a64_watch_init(void) {
    const char *w = getenv("A64RUN_WATCH");
    if (!w || !*w) return;
    if (getenv("A64RUN_WATCH_MAX")) g_watch_left = atoi(getenv("A64RUN_WATCH_MAX"));
    const char *lp = getenv("A64RUN_WATCH_LOG"); char lb[1024];
    if (!lp && getenv("HOME")) { snprintf(lb, sizeof lb, "%s/Library/Logs/a64run", getenv("HOME")); mkdir(lb, 0755);
        snprintf(lb, sizeof lb, "%s/Library/Logs/a64run/watch.log", getenv("HOME")); lp = lb; }
    g_wf = lp && strcmp(lp, "-") ? fopen(lp, "a") : NULL;
    if (!g_wf) g_wf = stderr;
    fprintf(g_wf, "--- a64run pid %d watching %s\n", (int)getpid(), w); fflush(g_wf);
    char buf[1024]; snprintf(buf, sizeof buf, "%s", w);
    for (char *t = strtok(buf, ", "); t && g_nwatch < 16; t = strtok(NULL, ", ")) {
        char *plus = strrchr(t, '+'); if (!plus) continue;
        *plus = 0; Watch *x = &g_watch[g_nwatch];
        snprintf(x->name, sizeof x->name, "%s", t); x->off = strtoull(plus + 1, NULL, 0);
        g_nwatch++;
    }
}
static const char *img_base(const Image *im) { const char *b = strrchr(im->path, '/'); return b ? b + 1 : im->path; }
int a64_watch_hit(uint64_t pc, const Image *im) {
    if (!im) im = image_for_addr(pc);
    if (!im) return 0;
    for (int i = 0; i < g_nwatch; i++)
        if (pc - im->header == g_watch[i].off && !strcmp(img_base(im), g_watch[i].name)) return 1;
    return 0;
}
static void sym_addr(char *out, size_t n, uint64_t a) {
    Image *im = image_for_addr(a);
    if (im) snprintf(out, n, "%s+0x%llx", img_base(im), (unsigned long long)(a - im->header));
    else snprintf(out, n, "0x%llx", (unsigned long long)a);
}
static pthread_mutex_t g_watch_mu = PTHREAD_MUTEX_INITIALIZER;
void a64_watch_check(CPU *c, uint64_t pc) {
    if (__atomic_load_n(&g_watch_left, __ATOMIC_RELAXED) <= 0 || !a64_watch_hit(pc, NULL)) return;
    pthread_mutex_lock(&g_watch_mu);
    if (g_watch_left > 0) {
        g_watch_left--;
        char where[96], lr[96]; sym_addr(where, sizeof where, pc); sym_addr(lr, sizeof lr, c->x[30]);
        fprintf(g_wf, "a64run watch: %s thread %p lr=%s sp=%llx nzcv=%d%d%d%d\n", where, (void *)pthread_self(), lr,
                (unsigned long long)c->sp, c->n, c->z, c->c, c->v);
        for (int r = 0; r < 31; r++)
            fprintf(g_wf, "  x%-2d=%016llx%s", r, (unsigned long long)c->x[r], r % 4 == 3 ? "\n" : "");
        fprintf(g_wf, "\n  frames:");
        uint64_t fp = c->x[29];
        for (int k = 0; k < 16 && fp && !(fp & 7) && fp >= c->sp && fp - c->sp < (64u << 20); k++) {
            uint64_t ret = ((uint64_t *)fp)[1], nfp = ((uint64_t *)fp)[0];
            char b[96]; sym_addr(b, sizeof b, ret); fprintf(g_wf, " %s", b);
            if (nfp <= fp) break;
            fp = nfp;
        }
        fprintf(g_wf, "\n");
        fflush(g_wf);
    }
    pthread_mutex_unlock(&g_watch_mu);
}

// Interpret from c->pc until a branch-class instruction ran or pc left the current image's text
// (the JIT's fallback when it cannot translate a block).
void a64_interp_block(CPU *c) {
    for (int n = 0; n < 1024; n++) {
        // a signal waits: deliver it between instructions (then the dispatcher goes on at its pc)
        if (__builtin_expect(c->pend, 0) && a64_sig_deliver(c) > 0) return;
        uint64_t pc = c->pc;
        if (pc - c->code_lo >= c->code_hi - c->code_lo) {
            Image *im = image_for_code(pc);
            if (!im) return;
            c->code_lo = im->text_lo; c->code_hi = im->text_hi;
        }
        if (__builtin_expect(g_nwatch, 0)) a64_watch_check(c, pc);
        uint32_t in = *(uint32_t *)pc;
        c->pc = pc + 4;
        exec_insn_out(c, in, pc);
        if (((in >> 26) & 7) == 5) return;   // classes 0xa/0xb: branches, exceptions, system
    }
}

static void interp_run(CPU *c) {
    for (;;) {
        if (__builtin_expect(c->pend, 0)) a64_sig_deliver(c);   // a signal waits: deliver it here
        uint64_t pc = c->pc;
        if (__builtin_expect(pc - c->code_lo >= c->code_hi - c->code_lo, 0)) {
            if (pc == A64_MAGIC_RET) return;
            Image *im = image_for_code(pc);
            if (!im) {
                if (g_trace) fprintf(stderr, "[host call 0x%llx]\n", (unsigned long long)pc);
                if (!bridge_host_call(c, pc)) c->pc = c->x[30];
                continue;
            }
            c->code_lo = im->text_lo; c->code_hi = im->text_hi;
        }
        uint32_t in = *(uint32_t *)pc;
        c->pc = pc + 4;
        if (__builtin_expect(g_trace, 0)) fprintf(stderr, "%llx: %08x\n", (unsigned long long)pc, in);
        if (__builtin_expect(g_nwatch, 0)) a64_watch_check(c, pc);
        exec_insn(c, in, pc);
    }
}

void cpu_run(CPU *c) {
    if (g_nojit || g_trace || !jit_run(c)) interp_run(c);
}
