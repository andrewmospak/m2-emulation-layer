// Exceptions across the arm64/x86_64 boundary.
//
//  * Native code that throws (Foundation raising NSRangeException, [NSException raise])
//    is caught at the host-call boundary and re-thrown inside the guest.
//  * Guest @throw / objc_exception_throw unwinds guest frames with the guest (arm64)
//    libunwind; __objc_personality_v0 is implemented here, reading each frame's LSDA.
//  * C++ exceptions that pass through Objective-C frames are handed to the guest
//    libc++abi personality.
#include "a64.h"
#import <Foundation/Foundation.h>
#include <objc/runtime.h>
#include <string.h>
#include <stdlib.h>
#include <dlfcn.h>

// --------------------------------------------------------------- native catch
static __thread id pending_exc;
static __thread int pending_cxx;
// pending exceptions on any thread: exc_take_pending, which runs after every host call, looks at
// the thread-local state (a _tlv_get_addr call) only when this is nonzero
int a64_any_pending;
#define g_any_pending a64_any_pending
static void note_pending(void) { __atomic_add_fetch(&g_any_pending, 1, __ATOMIC_RELAXED); }

void a64_hostcall_safe(void *fn, HostCtx *ctx) {
    HostCtx *volatile vctx = ctx;   // a stack slot survives unwinding regardless of register state
    @try {
        a64_hostcall(fn, ctx);
    } @catch (id e) {
        pending_exc = [e retain]; note_pending();
        HostCtx *x = vctx;
        x->rax = x->rdx = x->xmm0 = x->xmm1 = 0;
    } @catch (...) {
        pending_cxx = 1; note_pending();
    }
}

void a64_hostcall_swift_safe(void *fn, HostCtx *ctx) {
    HostCtx *volatile vctx = ctx;
    @try {
        a64_hostcall_swift(fn, ctx);
    } @catch (id e) {
        pending_exc = [e retain]; note_pending();
        HostCtx *x = vctx;
        x->rax = x->rdx = x->xmm0 = x->xmm1 = x->rcx = x->r8 = x->xmm2 = x->xmm3 = 0;
        x->r12_out = x->r12;
    } @catch (...) {
        pending_cxx = 1; note_pending();
    }
}

// A host function with a call plan (bridge.c set_plan): p->stub loads the argument registers from
// the CPU struct and jumps to the function, which returns here. Native exceptions are caught as
// a64_hostcall_safe catches them. Returns 1 if pc was redirected (the exception is being thrown in
// the guest).
typedef struct { uint64_t a, d; } A64R2;
int a64_plan_entry(CPU *c, const HostPlan *p) {
    if (__builtin_expect((c->fpcr & A64_FPCR_HOST) | a64_fpcr_touched, 0)) a64_fp_sync(c);
    if (__builtin_expect(p->chk, 0))
        for (int i = 0; i < 6; i++) if ((p->chk >> i & 1) && a64_maybe_guest_ptr(c, c->x[i])) bridge_plan_arg(c, i);
    CPU *volatile vc = c;
    @try {
        switch (p->ret) {
        case PR_VOID: ((void (*)(CPU *))p->stub)(c); break;
        case PR_F64: { double d = ((double (*)(CPU *))p->stub)(c); memset(&c->vr[0], 0, 16); memcpy(&c->vr[0].d[0], &d, 8); break; }
        case PR_F32: { float f = ((float (*)(CPU *))p->stub)(c); memset(&c->vr[0], 0, 16); memcpy(&c->vr[0].s[0], &f, 4); break; }
        default: {
            A64R2 r = ((A64R2 (*)(CPU *))p->stub)(c);
            uint64_t v = r.a;
            switch (p->ret) {
            case PR_PTR: { uint64_t g = bridge_guest_for_stub(v); if (g) v = g; break; }   // a guest function handed back
            case PR_I32S: v = (uint64_t)(int64_t)(int32_t)v; break;
            case PR_I32U: v = (uint32_t)v; break;
            case PR_I16S: v = (uint64_t)(int64_t)(int16_t)v; break;
            case PR_I16U: v = (uint16_t)v; break;
            case PR_I8S: v = (uint64_t)(int64_t)(int8_t)v; break;
            case PR_I8U: v = (uint8_t)v; break;
            default: break;
            }
            c->x[0] = v; c->x[1] = r.d;
        } }
    } @catch (id e) {
        pending_exc = [e retain]; note_pending();
        CPU *x = vc; x->x[0] = x->x[1] = 0; memset(&x->vr[0], 0, 16);
    } @catch (...) {
        pending_cxx = 1; note_pending();
    }
    if (__builtin_expect(__atomic_load_n(&g_any_pending, __ATOMIC_RELAXED), 0) && exc_take_pending(vc)) return 1;
    return 0;
}

// --------------------------------------------------------------- guest-side exception objects
#define OBJC_EXC_CLASS 0x4136344f424a4300ull   // "A64OBJC\0" (any non-C++ class works)
#define CXX_EXC_CLASS  0x434c4e47432b2b00ull   // "CLNGC++\0"

typedef struct {               // guest-visible; _Unwind_Exception must be 16-byte aligned
    id obj;
    uint64_t pad;
    uint64_t exception_class;  // struct _Unwind_Exception (arm64 LLVM libunwind layout)
    uint64_t cleanup;
    uint64_t private_1, private_2;
} GExc;

static uint64_t g_raise, g_get_lsda, g_get_region, g_get_ipinfo, g_set_gr, g_set_ip, g_gxx_personality;
static uint64_t ehtype_id, ehtype_vtable;

static int resolve_unwinder(void) {
    if (g_raise) return 1;
    g_raise = guest_symbol("__Unwind_RaiseException");
    g_get_lsda = guest_symbol("__Unwind_GetLanguageSpecificData");
    g_get_region = guest_symbol("__Unwind_GetRegionStart");
    g_get_ipinfo = guest_symbol("__Unwind_GetIPInfo");
    g_set_gr = guest_symbol("__Unwind_SetGR");
    g_set_ip = guest_symbol("__Unwind_SetIP");
    g_gxx_personality = guest_symbol("___gxx_personality_v0");
    ehtype_id = (uint64_t)dlsym(RTLD_DEFAULT, "OBJC_EHTYPE_id");
    uint64_t nsexc = (uint64_t)dlsym(RTLD_DEFAULT, "OBJC_EHTYPE_$_NSException");
    if (nsexc) ehtype_vtable = *(uint64_t *)nsexc;
    if (!g_raise) { fprintf(stderr, "a64run: no arm64 unwinder loaded (runtime/lib/libunwind.1.dylib); cannot throw exceptions in the guest\n"); return 0; }
    return 1;
}

static void uncaught(id obj) {
    fprintf(stderr, "a64run: uncaught Objective-C exception: %s: %s\n",
            [[obj respondsToSelector:@selector(name)] ? [obj name] : NSStringFromClass([obj class]) UTF8String],
            [[obj respondsToSelector:@selector(reason)] ? [obj reason] ?: @"" : [obj description] UTF8String]);
    abort();
}

// Tail-call the guest unwinder from the current call site (x30 stays the caller's).
static void guest_throw(CPU *c, id obj) {
    if (!resolve_unwinder()) uncaught(obj);
    GExc *e = aligned_alloc(16, sizeof *e);
    memset(e, 0, sizeof *e);
    e->obj = obj;                      // retained by our caller
    e->exception_class = OBJC_EXC_CLASS;
    c->x[0] = (uint64_t)&e->exception_class;
    c->pc = g_raise;
    // If no guest frame catches it, _Unwind_RaiseException returns to x30, the
    // instruction after a call that never returns. Record the object so the
    // fallback in h_raise_returned can report it.
}

int exc_take_pending(CPU *c) {
    if (!__atomic_load_n(&g_any_pending, __ATOMIC_RELAXED)) return 0;
    if (pending_cxx || pending_exc) __atomic_sub_fetch(&g_any_pending, 1, __ATOMIC_RELAXED);
    if (pending_cxx) { pending_cxx = 0; fprintf(stderr, "a64run: native C++ exception crossed into arm64 code; aborting\n"); abort(); }
    if (!pending_exc) return 0;
    id e = pending_exc; pending_exc = nil;
    guest_throw(c, e);
    return 1;
}

static void h_objc_exception_throw(CPU *c) {
    id obj = [(id)c->x[0] retain];
    guest_throw(c, obj);
}

// catch-stack for objc_begin_catch / objc_end_catch / objc_exception_rethrow
static __thread GExc *caught[64]; static __thread int ncaught;

static void h_objc_begin_catch(CPU *c) {
    uint64_t *ue = (uint64_t *)c->x[0];
    if (ue[0] != OBJC_EXC_CLASS) { c->x[0] = 0; return; } // foreign (C++) exception caught by @catch(...)
    GExc *e = (GExc *)((char *)ue - 16);
    if (ncaught < 64) caught[ncaught++] = e;
    c->x[0] = (uint64_t)e->obj;
}
static void h_objc_end_catch(CPU *c) {
    (void)c;
    if (!ncaught) return;
    GExc *e = caught[--ncaught];
    [e->obj release];
    free(e);
}
static void h_objc_exception_rethrow(CPU *c) {
    if (!ncaught) { fprintf(stderr, "a64run: objc_exception_rethrow with no exception\n"); abort(); }
    GExc *e = caught[--ncaught];
    id obj = e->obj; free(e);
    guest_throw(c, obj);
}

// --------------------------------------------------------------- personality
static uint64_t read_uleb(const uint8_t **p) { uint64_t r = 0; int s = 0; uint8_t b; do { b = *(*p)++; r |= (uint64_t)(b & 0x7f) << s; s += 7; } while (b & 0x80); return r; }
static int64_t read_sleb(const uint8_t **p) { int64_t r = 0; int s = 0; uint8_t b; do { b = *(*p)++; r |= (int64_t)(b & 0x7f) << s; s += 7; } while (b & 0x80); if (s < 64 && (b & 0x40)) r |= -(1ll << s); return r; }
static uint64_t read_enc(const uint8_t **p, uint8_t enc) {
    if (enc == 0xff) return 0;
    const uint8_t *start = *p; uint64_t v = 0;
    switch (enc & 0x0f) {
    case 0x00: memcpy(&v, *p, 8); *p += 8; break;
    case 0x01: v = read_uleb(p); break;
    case 0x02: { uint16_t x; memcpy(&x, *p, 2); *p += 2; v = x; break; }
    case 0x03: { uint32_t x; memcpy(&x, *p, 4); *p += 4; v = x; break; }
    case 0x04: memcpy(&v, *p, 8); *p += 8; break;
    case 0x09: v = (uint64_t)read_sleb(p); break;
    case 0x0a: { int16_t x; memcpy(&x, *p, 2); *p += 2; v = (uint64_t)(int64_t)x; break; }
    case 0x0b: { int32_t x; memcpy(&x, *p, 4); *p += 4; v = (uint64_t)(int64_t)x; break; }
    case 0x0c: memcpy(&v, *p, 8); *p += 8; break;
    }
    if (v && (enc & 0x70) == 0x10) v += (uint64_t)start;  // pcrel
    if (v && (enc & 0x80)) v = *(uint64_t *)v;            // indirect
    return v;
}
static int enc_size(uint8_t enc) { switch (enc & 0x0f) { case 0: case 4: case 0xc: return 8; case 2: case 0xa: return 2; case 3: case 0xb: return 4; } return 0; }

typedef struct { const char *vt; const char *name; Class cls; } objc_typeinfo;

static int objc_type_matches(uint64_t type, id obj) {
    if (!type) return 1;                                 // catch (...)
    if (type == ehtype_id) return 1;                     // @catch (id)
    objc_typeinfo *t = (objc_typeinfo *)type;
    if (ehtype_vtable && (uint64_t)t->vt != ehtype_vtable) return 0;   // a C++ type
    if (t->name && !strcmp(t->name, "id")) return 1;
    Class cls = t->cls;
    if (!cls && t->name) cls = objc_getClass(t->name);
    if (!cls) return 0;
    for (Class k = object_getClass(obj); k; k = class_getSuperclass(k)) if (k == cls) return 1;
    return 0;
}

// returns 0 = nothing here, 1 = cleanup only, 2 = handler (sets *lp, *sel)
static int scan_lsda(uint64_t ctx, id obj, uint64_t *lp_out, int64_t *sel_out) {
    const uint8_t *lsda = (const uint8_t *)guest_call4(g_get_lsda, ctx, 0, 0, 0);
    if (!lsda) return 0;
    uint64_t func = guest_call4(g_get_region, ctx, 0, 0, 0);
    int before = 0;
    GuestArgs a; memset(&a, 0, sizeof a); a.i[0] = ctx; a.i[1] = (uint64_t)&before;
    guest_invoke(cur_cpu, g_get_ipinfo, &a);
    uint64_t ip = a.ret[0]; if (!before) ip--;

    const uint8_t *p = lsda;
    uint8_t lpenc = *p++;
    uint64_t lpstart = lpenc != 0xff ? read_enc(&p, lpenc) : func;
    uint8_t ttenc = *p++;
    const uint8_t *classinfo = NULL;
    if (ttenc != 0xff) { uint64_t off = read_uleb(&p); classinfo = p + off; }
    uint8_t csenc = *p++;
    uint64_t cslen = read_uleb(&p);
    const uint8_t *cs = p, *csend = p + cslen, *actions = csend;
    while (cs < csend) {
        uint64_t start = read_enc(&cs, csenc), len = read_enc(&cs, csenc), lp = read_enc(&cs, csenc), act = read_uleb(&cs);
        if (ip < func + start) return 0;                // table is sorted
        if (ip >= func + start + len) continue;
        if (!lp) return 0;
        if (!act) { *lp_out = lpstart + lp; *sel_out = 0; return 1; }
        const uint8_t *ar = actions + act - 1;
        int has_cleanup = 0;
        for (;;) {
            const uint8_t *here = ar;
            int64_t ti = read_sleb(&ar);
            const uint8_t *dispp = ar;
            int64_t disp = read_sleb(&ar);
            (void)here;
            if (ti > 0 && classinfo) {
                const uint8_t *tp = classinfo - ti * enc_size(ttenc);
                uint64_t type = read_enc(&tp, ttenc);
                if (objc_type_matches(type, obj)) { *lp_out = lpstart + lp; *sel_out = ti; return 2; }
            } else if (ti == 0) has_cleanup = 1;
            if (!disp) break;
            ar = dispp + disp;
        }
        if (has_cleanup) { *lp_out = lpstart + lp; *sel_out = 0; return 1; }
        return 0;
    }
    return 0;
}

// _Unwind_Reason_Code __objc_personality_v0(int version, _Unwind_Action actions,
//     uint64_t exceptionClass, struct _Unwind_Exception *ue, struct _Unwind_Context *ctx)
static void h_objc_personality(CPU *c) {
    uint64_t actions = c->x[1], cls = c->x[2], ue = c->x[3], ctx = c->x[4];
    if (cls != OBJC_EXC_CLASS) {          // C++ (or foreign) exception: let libc++abi decide
        if (g_gxx_personality || (resolve_unwinder() && g_gxx_personality)) { c->pc = g_gxx_personality; return; }
        c->x[0] = 8; return;              // _URC_CONTINUE_UNWIND
    }
    resolve_unwinder();
    id obj = ((GExc *)((char *)ue - 16))->obj;
    uint64_t lp = 0; int64_t sel = 0;
    int r = scan_lsda(ctx, obj, &lp, &sel);
    if (actions & 1) {                    // _UA_SEARCH_PHASE
        c->x[0] = r == 2 ? 6 : 8;         // _URC_HANDLER_FOUND : _URC_CONTINUE_UNWIND
        return;
    }
    if (r == 0 || (r == 2 && !(actions & 4) && 0)) { c->x[0] = 8; return; }
    if (!(actions & 4) && r == 2) sel = 0; // not the handler frame: only run cleanups
    if (!(actions & 4) && r == 2) {
        // a catch that is not the chosen handler in phase 2 cannot happen for one exception,
        // but be safe: treat as cleanup-less
    }
    guest_call4(g_set_gr, ctx, 0, ue, 0);
    guest_call4(g_set_gr, ctx, 1, (uint64_t)sel, 0);
    guest_call4(g_set_ip, ctx, lp, 0, 0);
    c->x[0] = 7;                          // _URC_INSTALL_CONTEXT
}

static void h_objc_terminate(CPU *c) { (void)c; fprintf(stderr, "a64run: objc_terminate\n"); abort(); }

// If the guest unwinder found no handler, _Unwind_RaiseException returns
// _URC_END_OF_STACK to the instruction after the throwing call.
static void h_raise_end(CPU *c) { (void)c; }

void exc_register(void (*reg)(const char *name, void (*fn)(CPU *))) {
    reg("objc_exception_throw", h_objc_exception_throw);
    reg("objc_exception_rethrow", h_objc_exception_rethrow);
    reg("objc_begin_catch", h_objc_begin_catch);
    reg("objc_end_catch", h_objc_end_catch);
    reg("__objc_personality_v0", h_objc_personality);
    reg("objc_terminate", h_objc_terminate);
    (void)h_raise_end; (void)uncaught;
}
