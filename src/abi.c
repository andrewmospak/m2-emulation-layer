// Signature-driven argument marshalling between the Apple arm64 calling
// convention (AAPCS64 with Apple's deviations) and x86_64 System V.
//
// Signatures are Objective-C type encodings ("v@:{CGRect={CGPoint=dd}{CGSize=dd}}").
// Each argument is first collected as raw bytes according to the source ABI,
// then placed according to the destination ABI.
#include "a64.h"
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <pthread.h>
#include <sys/mman.h>

typedef enum { K_VOID, K_INT, K_FLT, K_DBL, K_STRUCT } Kind;
typedef struct { int off, size; Kind kind; } Scalar;
typedef struct {
    Kind kind; int size, align, sign;
    int nsc; Scalar sc[32];
    int complex;            // too many members / unions / bitfields: treat as plain bytes
    int valist;             // x86 va_list parameter (array of __va_list_tag)
    int unsupported;        // SIMD vector etc.: do not marshal
    struct Sig *cb;         // function pointer with a known signature (^?<sig>, hostsigs.inc)
    int outptr;             // a pointer to a pointer (^^...): may receive a function pointer
    int ptr;                // any pointer (data, string, function, block, object)
    int dptr;               // a pointer to plain data (^c, ^i, ^{...}, ...): never guest code or a block
} AType;
struct Sig { AType ret; int nargs; AType arg[32]; int unsupported; };

// ---------------------------------------------------------------- type encoding parser
// 'j' is not a qualifier: it introduces _Complex T (see parse_type)
static const char *skip_quals(const char *p) { while (*p && strchr("rnNoORVA+|", *p)) p++; return p; }
static const char *skip_off(const char *p) { if (*p == '-') p++; while (isdigit((unsigned char)*p)) p++; return p; }
static const char *parse_type(const char *p, AType *t);

static void scalar(AType *t, Kind k, int size, int sign) {
    memset(t, 0, sizeof *t);
    t->kind = k; t->size = t->align = size; t->sign = sign;
    t->nsc = 1; t->sc[0] = (Scalar){ 0, size, k };
}

static const char *skip_type(const char *p) { AType tmp; return parse_type(p, &tmp); }

static const char *parse_fields(const char *p, AType *t, char close, int is_union) {
    memset(t, 0, sizeof *t);
    t->kind = K_STRUCT; t->align = 1;
    int off = 0;
    while (*p && *p != close) {
        if (*p == '"') { p++; while (*p && *p != '"') p++; if (*p) p++; continue; } // field name
        AType f; p = parse_type(p, &f);
        if (f.kind == K_VOID) continue;
        if (f.align < 1) f.align = 1;
        int at = is_union ? 0 : (off + f.align - 1) / f.align * f.align;
        for (int i = 0; i < f.nsc; i++) {
            if (t->nsc >= 32) { t->complex = 1; break; }
            Scalar s = f.sc[i]; s.off += at; t->sc[t->nsc++] = s;
        }
        if (f.complex) t->complex = 1;
        if (f.unsupported) t->unsupported = 1;
        if (is_union) { if (f.size > t->size) t->size = f.size; t->complex = 1; }
        else off = at + f.size;
        if (f.align > t->align) t->align = f.align;
    }
    if (*p == close) p++;
    if (!is_union) t->size = off;
    t->size = (t->size + t->align - 1) / t->align * t->align;
    return p;
}

static const char *parse_type(const char *p, AType *t) {
    p = skip_quals(p);
    switch (*p) {
    case 'c': scalar(t, K_INT, 1, 1); return p + 1;
    case 'C': case 'B': scalar(t, K_INT, 1, 0); return p + 1;
    case 's': scalar(t, K_INT, 2, 1); return p + 1;
    case 'S': scalar(t, K_INT, 2, 0); return p + 1;
    case 'i': case 'l': scalar(t, K_INT, 4, 1); return p + 1;
    case 'I': case 'L': scalar(t, K_INT, 4, 0); return p + 1;
    case 'q': scalar(t, K_INT, 8, 1); return p + 1;
    case 'Q': scalar(t, K_INT, 8, 0); return p + 1;
    case 'f': scalar(t, K_FLT, 4, 0); return p + 1;
    case 'd': case 'D': scalar(t, K_DBL, 8, 0); return p + 1;  // long double is double on arm64
    case 'v': memset(t, 0, sizeof *t); t->kind = K_VOID; return p + 1;
    case '*': case '#': case ':': case '%': scalar(t, K_INT, 8, 0); t->ptr = 1; return p + 1;
    case '?': scalar(t, K_INT, 8, 0); t->ptr = 1; return p + 1;
    case '@':
        scalar(t, K_INT, 8, 0); t->ptr = 1; p++;
        if (*p == '?') { p++; if (*p == '<') { int depth = 0; do { if (*p == '<') depth++; else if (*p == '>') depth--; p++; } while (*p && depth); } }
        else if (*p == '"') { p++; while (*p && *p != '"') p++; if (*p) p++; }
        return p;
    case '^':
        scalar(t, K_INT, 8, 0); t->ptr = 1; p++;
        if (*p == '^') t->outptr = 1;
        if (*p && strchr("cCsSiIlLqQfdB{([", *p)) t->dptr = 1;
        if (*p == '?') {
            p++;
            if (*p == '<') {   // ^?<sig>: a callback whose signature is known
                const char *q = p + 1; int depth = 1;
                while (*q && depth) { if (*q == '<') depth++; else if (*q == '>') depth--; if (depth) q++; }
                char *inner = strndup(p + 1, q - (p + 1));
                t->cb = sig_parse(inner);
                free(inner);
                p = *q ? q + 1 : q;
            }
            return p;
        }
        return skip_type(p);
    case 'b': scalar(t, K_INT, 4, 0); p++; while (isdigit((unsigned char)*p)) p++; t->complex = 1; return p;
    case '[': {
        p++; int n = 0; while (isdigit((unsigned char)*p)) n = n * 10 + (*p++ - '0');
        AType e; p = parse_type(p, &e);
        if (*p == ']') p++;
        memset(t, 0, sizeof *t); t->kind = K_STRUCT; t->align = e.align ? e.align : 1; t->size = n * e.size;
        for (int k = 0; k < n; k++) for (int i = 0; i < e.nsc; i++) {
            if (t->nsc >= 32) { t->complex = 1; break; }
            Scalar s = e.sc[i]; s.off += k * e.size; t->sc[t->nsc++] = s;
        }
        if (e.complex) t->complex = 1;
        return p;
    }
    case '{': case '(': {
        char close = *p == '{' ? '}' : ')';
        int is_union = *p == '(';
        p++;
        while (*p && *p != '=' && *p != close) p++;
        if (*p == close) { memset(t, 0, sizeof *t); t->kind = K_STRUCT; t->align = 1; return p + 1; } // opaque
        return parse_fields(p + 1, t, close, is_union);
    }
    case 'j': { // _Complex T: like struct { T re, im; }. arm64: an HFA (s0,s1 / d0,d1).
        // x86_64: float complex is one SSE eightbyte (both floats packed in xmm0),
        // double complex two (xmm0, xmm1); x86_classify handles both as structs.
        AType e; p = parse_type(p + 1, &e);
        memset(t, 0, sizeof *t); t->kind = K_STRUCT; t->align = e.align; t->size = 2 * e.size; t->nsc = 2;
        t->sc[0] = (Scalar){ 0, e.size, e.kind }; t->sc[1] = (Scalar){ e.size, e.size, e.kind };
        return p;
    }
    case '!': { // generator's SIMD vector notation ![N<elem>]
        p++; if (*p == '[') { int depth = 0; do { if (*p == '[') depth++; else if (*p == ']') depth--; p++; } while (*p && depth); }
        scalar(t, K_INT, 16, 0); t->unsupported = 1; return p;
    }
    case 'h': scalar(t, K_INT, 2, 0); t->unsupported = 1; return p + 1;
    case 0: memset(t, 0, sizeof *t); t->kind = K_VOID; return p;
    default: scalar(t, K_INT, 8, 0); return p + 1;
    }
}

Sig *sig_parse(const char *types) {
    if (!types) return NULL;
    Sig *s = calloc(1, sizeof *s);
    const char *p = parse_type(types, &s->ret);
    if (s->ret.unsupported) s->unsupported = 1;
    p = skip_off(p);
    while (*p && s->nargs < 32) {
        const char *q = skip_quals(p);
        if (*q == '[') { // array parameter decays to a pointer
            AType *t = &s->arg[s->nargs];
            const char *e = parse_type(q, t);
            int va = 0; for (const char *k = q; k < e; k++) if (!strncmp(k, "__va_list_tag", 13)) va = 1;
            scalar(t, K_INT, 8, 0); t->valist = va;
            s->nargs++; p = skip_off(e); continue;
        }
        int va = !strncmp(q, "^{va_list=}", 11) || !strncmp(q, "^{__va_list_tag=", 16);
        p = parse_type(p, &s->arg[s->nargs]);
        if (va) s->arg[s->nargs].valist = 1;
        if (s->arg[s->nargs].unsupported) s->unsupported = 1;
        if (s->arg[s->nargs].kind != K_VOID) s->nargs++;
        p = skip_off(p);
    }
    return s;
}

// ---------------------------------------------------------------- classification
static int hfa(const AType *t, Kind *ek) {
    if (t->kind != K_STRUCT || t->complex || t->nsc < 1 || t->nsc > 4) return 0;
    Kind k = t->sc[0].kind; if (k != K_FLT && k != K_DBL) return 0;
    int es = k == K_FLT ? 4 : 8;
    for (int i = 0; i < t->nsc; i++) if (t->sc[i].kind != k || t->sc[i].off != i * es) return 0;
    if (t->size != t->nsc * es) return 0;
    *ek = k; return t->nsc;
}

enum { C_INT = 1, C_SSE = 2 };
// x86_64: returns eightbyte count (1-2) with classes, or 0 for MEMORY
static int x86_classify(const AType *t, int cls[2]) {
    if (t->size > 16 || t->size == 0) return 0;
    int n = (t->size + 7) / 8;
    cls[0] = cls[1] = 0;
    if (t->complex) { cls[0] = cls[1] = C_INT; return n; }
    for (int i = 0; i < t->nsc; i++) {
        const Scalar *s = &t->sc[i];
        if (s->off % s->size) return 0; // unaligned field
        int eb = s->off / 8;
        if (s->kind == K_INT) cls[eb] = C_INT; else if (cls[eb] != C_INT) cls[eb] = C_SSE;
    }
    for (int i = 0; i < n; i++) if (!cls[i]) cls[i] = C_SSE;
    return n;
}

// A function whose parameters and result are all scalars, with every parameter in a register on
// both sides (at most 6 integer, 8 FP): 1 | integer parameter count << 1 | pointer mask << 4 (bit i:
// integer parameter i is a pointer). 0 if the generic path is needed.
int abi_simple_plan(const Sig *s) {
    if (!s || s->unsupported) return 0;
    const AType *r = &s->ret;
    if (r->kind == K_STRUCT || r->unsupported || r->valist || (r->kind == K_INT && r->size > 8)) return 0;
    int ni = 0, nf = 0, mask = 0;
    for (int i = 0; i < s->nargs; i++) {
        const AType *t = &s->arg[i];
        if (t->unsupported || t->valist || t->complex) return 0;
        if (t->kind == K_INT && t->size <= 8) { if (t->ptr) mask |= 1 << ni; ni++; }
        else if (t->kind == K_FLT || t->kind == K_DBL) nf++;
        else return 0;
        if (t->cb && abi_needs_marshal(t->cb)) return 0;
    }
    if (ni > 6 || nf > 8) return 0;
    return 1 | ni << 1 | mask << 4;
}
// See HostPlan (a64.h). Integer parameters k < 6 and FP parameters k < 8 are in the same register
// on both sides; the rest become host stack words in parameter order (System V), taken from guest
// x6/x7 or from the guest stack (integer parameters from the ninth on, FP from the ninth on).
static uint64_t align_up(uint64_t v, uint64_t a);
int abi_host_plan(const Sig *s, HostPlan *p) {
    if (!s || s->unsupported) return 0;
    memset(p, 0, sizeof *p);
    const AType *r = &s->ret;
    if (r->unsupported || r->valist) return 0;
    switch (r->kind) {
    case K_VOID: p->ret = PR_VOID; break;
    case K_FLT: p->ret = PR_F32; break;
    case K_DBL: p->ret = PR_F64; break;
    case K_INT:
        if (r->size == 8) p->ret = r->ptr && !r->dptr ? PR_PTR : PR_I64;
        else if (r->size == 4) p->ret = r->sign ? PR_I32S : PR_I32U;
        else if (r->size == 2) p->ret = r->sign ? PR_I16S : PR_I16U;
        else if (r->size == 1) p->ret = r->sign ? PR_I8S : PR_I8U;
        else return 0;
        break;
    default: return 0;
    }
    int ni = 0, nf = 0; uint64_t goff = 0;
    for (int i = 0; i < s->nargs; i++) {
        const AType *t = &s->arg[i];
        if (t->unsupported || t->valist || t->complex) return 0;
        if (t->cb && abi_needs_marshal(t->cb)) return 0;
        int chk = t->kind == K_INT && t->ptr && !t->dptr;
        if (t->kind == K_INT && t->size <= 8 && t->size > 0) {
            int k = ni++;
            if (k < 6) { if (chk) p->chk |= 1 << k; continue; }
            if (p->nstk >= 16) return 0;
            if (k < 8) p->stk[p->nstk] = (typeof(p->stk[0])){ PS_X, 8, 0, (uint8_t)chk, (uint16_t)k };
            else {
                goff = align_up(goff, t->size);
                p->stk[p->nstk] = (typeof(p->stk[0])){ PS_STK, (uint8_t)t->size, (uint8_t)t->sign, (uint8_t)chk, (uint16_t)goff };
                goff += t->size;
            }
            p->nstk++;
        } else if (t->kind == K_FLT || t->kind == K_DBL) {
            int k = nf++;
            if (k < 8) continue;
            if (p->nstk >= 16) return 0;
            goff = align_up(goff, t->size);
            p->stk[p->nstk++] = (typeof(p->stk[0])){ PS_STK, (uint8_t)t->size, 0, 0, (uint16_t)goff };
            goff += t->size;
        } else return 0;
        if (goff > 4096) return 0;
    }
    p->nint = (uint8_t)ni; p->nflt = (uint8_t)nf;
    return 1;
}
int abi_has_outptr(const Sig *s) {   // a T ** parameter (a getter may store a function pointer there)
    for (int i = 0; i < s->nargs; i++) if (s->arg[i].outptr) return 1;
    return 0;
}
int abi_needs_marshal(const Sig *s) {
    if (!s || s->unsupported) return 0;
    for (int i = 0; i < s->nargs; i++) if (s->arg[i].valist || (s->arg[i].cb && abi_needs_marshal(s->arg[i].cb))) return 1;
    if (s->ret.kind == K_STRUCT) return 1;
    int ni = 0, nf = 0;
    for (int i = 0; i < s->nargs; i++) {
        const AType *t = &s->arg[i];
        if (t->kind == K_STRUCT) return 1;
        if (t->kind == K_INT) ni++; else nf++;
    }
    return ni > 6 || nf > 8 || (s->ret.kind == K_INT && s->ret.size < 4);
}

static uint64_t ext(const uint8_t *b, const AType *t) {
    uint64_t v = 0; memcpy(&v, b, t->size > 8 ? 8 : t->size);
    if (t->size < 8 && t->kind == K_INT) {
        int bits = t->size * 8;
        if (t->sign) v = (uint64_t)((int64_t)(v << (64 - bits)) >> (64 - bits));
        else v &= (1ull << bits) - 1;
    }
    return v;
}

static uint64_t align_up(uint64_t v, uint64_t a) { return a ? (v + a - 1) / a * a : v; }

// ---------------------------------------------------------------- guest -> host
// Word k of a struct passed by value to native code: a guest function pointer in a pointer
// field (ov_callbacks, ...) becomes a native C stub, as a pointer argument does.
static uint64_t struct_word(const AType *t, int k, uint64_t w) {
    if (t->complex) return w;
    for (int i = 0; i < t->nsc; i++)
        if (t->sc[i].off == k * 8 && t->sc[i].size == 8 && t->sc[i].kind == K_INT)
            return is_guest_text(w) ? bridge_host_ptr_for_guest_fn(w) : w;
    return w;
}

void abi_call_host(CPU *c, uint64_t fn, const Sig *s, int nfixed) {
    uint8_t arena[8192]; size_t used = 0;
    const uint8_t *src[32];
    int ngrn = 0, nsrn = 0; uint64_t nsaa = c->sp;
    for (int i = 0; i < s->nargs; i++) {
        const AType *t = &s->arg[i];
        size_t need = align_up(t->size > 8 ? t->size : 8, 8);
        uint8_t *dst = used + need <= sizeof arena ? arena + used : NULL;
        if (dst) used += need;
        Kind ek; int nh = hfa(t, &ek), es = ek == K_FLT ? 4 : 8;
        src[i] = dst;
        if (nfixed >= 0 && i >= nfixed) { // variadic: 8-byte stack slots
            if (t->kind == K_STRUCT && t->size > 16 && !nh) { src[i] = (const uint8_t *)*(uint64_t *)nsaa; nsaa += 8; }
            else { if (dst) memcpy(dst, (void *)nsaa, t->size); nsaa += align_up(t->size, 8); }
            continue;
        }
        if (!dst && !(t->kind == K_STRUCT && t->size > 16 && !nh)) { fprintf(stderr, "a64run: argument too large\n"); abort(); }
        switch (t->kind) {
        case K_INT:
            if (ngrn < 8) memcpy(dst, &c->x[ngrn++], t->size);
            else { nsaa = align_up(nsaa, t->size); memcpy(dst, (void *)nsaa, t->size); nsaa += t->size; }
            break;
        case K_FLT: case K_DBL:
            if (nsrn < 8) memcpy(dst, &c->vr[nsrn++], t->size);
            else { nsaa = align_up(nsaa, t->size); memcpy(dst, (void *)nsaa, t->size); nsaa += t->size; }
            break;
        case K_STRUCT:
            if (nh) {
                if (nsrn + nh <= 8) { for (int k = 0; k < nh; k++) memcpy(dst + k * es, &c->vr[nsrn + k], es); nsrn += nh; }
                else { nsrn = 8; nsaa = align_up(nsaa, 8); memcpy(dst, (void *)nsaa, t->size); nsaa += align_up(t->size, 8); }
            } else if (t->size > 16) {
                uint64_t ptr;
                if (ngrn < 8) ptr = c->x[ngrn++]; else { nsaa = align_up(nsaa, 8); ptr = *(uint64_t *)nsaa; nsaa += 8; }
                src[i] = (const uint8_t *)ptr;
            } else {
                int words = (t->size + 7) / 8;
                if (ngrn + words <= 8) { memcpy(dst, &c->x[ngrn], t->size); ngrn += words; }
                else { ngrn = 8; nsaa = align_up(nsaa, 8); memcpy(dst, (void *)nsaa, t->size); nsaa += words * 8; }
            }
            break;
        default: break;
        }
    }

    HostCtx ctx; memset(&ctx, 0, sizeof ctx);
    int gi = 0, fi = 0, ns = 0;
    uint8_t retbuf[512]; uint64_t sret = 0;
    int rcls[2] = {0, 0}, rn = 0; Kind rek; int rhfa = 0;
    if (s->ret.kind == K_STRUCT) {
        rhfa = hfa(&s->ret, &rek);
        rn = x86_classify(&s->ret, rcls);
        if (!rn) { sret = (s->ret.size > 16 && !rhfa) ? c->x[8] : (uint64_t)retbuf; ctx.i[gi++] = sret; }
    }
    for (int i = 0; i < s->nargs; i++) {
        const AType *t = &s->arg[i];
        const uint8_t *b = src[i];
        if (ns > 60) break;
        if (t->kind == K_INT) {
            uint64_t v = ext(b, t);
            if (t->valist && a64_is_host_va(v)) { /* built by the native Swift runtime: already x86 */ }
            else if (t->valist) { // guest va_list is a plain pointer to 8-byte stack slots
                uint32_t *va = (uint32_t *)(arena + used); used += 24;
                va[0] = 48; va[1] = 176; memcpy(va + 2, &v, 8); memset(va + 4, 0, 8);
                v = (uint64_t)va;
            } else if (t->size == 8) {
                // a guest callback whose signature needs marshalling gets a stub made for it
                if (t->cb && is_guest_text(v) && abi_needs_marshal(t->cb)) v = abi_host_stub(v, t->cb);
                else v = bridge_prepare_ptr(v);
            }
            if (gi < 6) ctx.i[gi++] = v; else ctx.stk[ns++] = v;
        }
        else if (t->kind == K_FLT || t->kind == K_DBL) { uint64_t v = 0; memcpy(&v, b, t->size); if (fi < 8) ctx.f[fi++] = v; else ctx.stk[ns++] = v; }
        else if (t->kind == K_STRUCT) {
            int cls[2]; int n = x86_classify(t, cls);
            int needi = 0, needf = 0;
            for (int k = 0; k < n; k++) { if (cls[k] == C_INT) needi++; else needf++; }
            if (n && gi + needi <= 6 && fi + needf <= 8) {
                for (int k = 0; k < n; k++) {
                    uint64_t w = 0; memcpy(&w, b + k * 8, (t->size - k * 8) < 8 ? (t->size - k * 8) : 8);
                    if (cls[k] == C_INT) ctx.i[gi++] = struct_word(t, k, w); else ctx.f[fi++] = w;
                }
            } else {
                int words = (t->size + 7) / 8;
                for (int k = 0; k < words && ns < 64; k++) { uint64_t w = 0; memcpy(&w, b + k * 8, (t->size - k * 8) < 8 ? (t->size - k * 8) : 8); ctx.stk[ns++] = struct_word(t, k, w); }
            }
        }
    }
    if (nfixed >= 0) {
        // Variable arguments, types unknown: Apple arm64 put each in an 8-byte stack
        // slot. Forward them as integer-class arguments (right for the common
        // integer/pointer varargs such as open's mode or sem_open's value).
        const uint64_t *va = (const uint64_t *)align_up(nsaa, 8);
        for (int k = 0; k < 8 && ns < 60; k++) { if (gi < 6) ctx.i[gi++] = va[k]; else ctx.stk[ns++] = va[k]; }
    }
    ctx.nstk = ns;
    a64_hostcall_safe((void *)fn, &ctx);

    // A guest function the library hands back (a result, or through a T ** parameter) was given
    // to it as a host stub: the guest gets its own function again, as natively.
    for (int i = 0; i < s->nargs; i++)
        if (s->arg[i].outptr && src[i]) {
            uint64_t p = ext(src[i], &s->arg[i]), g;
            if (p && (g = bridge_guest_for_stub(*(uint64_t *)p))) *(uint64_t *)p = g;
        }
    if (s->ret.kind == K_INT && s->ret.size == 8) { uint64_t g = bridge_guest_for_stub(ctx.rax); if (g) ctx.rax = g; }

    const AType *r = &s->ret;
    if (r->kind == K_INT) c->x[0] = r->size < 8 ? ext((uint8_t *)&ctx.rax, r) : ctx.rax;
    else if (r->kind == K_FLT || r->kind == K_DBL) {
        memset(&c->vr[0], 0, 16); if (r->kind == K_FLT) c->vr[0].s[0] = (uint32_t)ctx.xmm0; else c->vr[0].d[0] = ctx.xmm0;
    } else if (r->kind == K_STRUCT) {
        uint8_t bytes[512]; const uint8_t *rb = bytes;
        if (!rn) rb = (const uint8_t *)sret;
        else {
            uint64_t iregs[2] = { ctx.rax, ctx.rdx }, fregs[2] = { ctx.xmm0, ctx.xmm1 }; int ii = 0, ff = 0;
            for (int k = 0; k < rn; k++) { uint64_t w = rcls[k] == C_INT ? iregs[ii++] : fregs[ff++]; memcpy(bytes + k * 8, &w, 8); }
        }
        if (rhfa) {
            int es = rek == K_FLT ? 4 : 8;
            for (int k = 0; k < rhfa; k++) { memset(&c->vr[k], 0, 16); memcpy(&c->vr[k], rb + k * es, es); }
        } else if (r->size > 16) {
            if ((uint64_t)rb != c->x[8]) memcpy((void *)c->x[8], rb, r->size);
        } else {
            uint64_t w[2] = {0, 0}; memcpy(w, rb, r->size); c->x[0] = w[0]; c->x[1] = w[1];
        }
    }
}

// ---------------------------------------------------------------- host -> guest
typedef struct { uint64_t g; const Sig *sig; uint64_t h; } AStub;
#define ASTUB_CAP_LOG2 17
#define ASTUB_CAP (1u << ASTUB_CAP_LOG2)
#define ASTUB_REGION ((size_t)ASTUB_CAP * 32)
static AStub astubs[ASTUB_CAP];
static uint8_t *astub_mem; static size_t astub_used;
static pthread_mutex_t astub_lock = PTHREAD_MUTEX_INITIALIZER;
extern void a64_cb_entry_sig(void);

uint64_t abi_host_stub(uint64_t gfn, const Sig *sig) {
    pthread_mutex_lock(&astub_lock);
    if (!astub_mem) astub_mem = mmap(NULL, ASTUB_REGION, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANON | MAP_PRIVATE | MAP_JIT, -1, 0);
    uint64_t h = ((gfn ^ (uint64_t)sig) * 0x9E3779B97F4A7C15ull) >> (64 - ASTUB_CAP_LOG2);
    AStub *e = NULL;
    for (uint32_t i = 0; i < ASTUB_CAP; i++) {
        e = &astubs[(h + i) & (ASTUB_CAP - 1)];
        if ((e->g == gfn && e->sig == sig) || !e->g) break;
    }
    if (e->g != gfn || e->sig != sig) {
        if (e->g || astub_used + 32 > ASTUB_REGION) {   // full (never overrun the table or the region)
            static int warned; if (!warned) { warned = 1; fprintf(stderr, "a64run: too many signature callback stubs; further ones use the generic convention\n"); }
            pthread_mutex_unlock(&astub_lock);
            return bridge_host_ptr_for_guest_fn(gfn);
        }
        uint8_t *p = astub_mem + astub_used; astub_used += 32;
        uint64_t entry = (uint64_t)a64_cb_entry_sig, sp = (uint64_t)sig;
        p[0] = 0x49; p[1] = 0xBB; memcpy(p + 2, &gfn, 8);     // movabs r11, gfn
        p[10] = 0x49; p[11] = 0xBA; memcpy(p + 12, &sp, 8);   // movabs r10, sig
        p[20] = 0x48; p[21] = 0xB8; memcpy(p + 22, &entry, 8); // movabs rax, entry
        p[30] = 0xFF; p[31] = 0xE0;                           // jmp rax
        // that is 32 bytes exactly
        e->g = gfn; e->sig = sig; e->h = (uint64_t)p;
    }
    uint64_t r = e->h;
    pthread_mutex_unlock(&astub_lock);
    return r;
}

// If `h` is one of our signature stubs, return the guest function it wraps.
uint64_t abi_guest_for_stub(uint64_t h) {
    if (!astub_mem || h < (uint64_t)astub_mem || h >= (uint64_t)astub_mem + astub_used) return 0;
    uint64_t g; memcpy(&g, (void *)(h + 2), 8); return g;
}

void a64_callback_sig(uint64_t gaddr, uint64_t *frame, const uint64_t *stk, const Sig *s) {
    CPU *c = a64_thread_cpu();
    uint8_t arena[8192]; size_t used = 0;
    const uint8_t *src[32];
    int gi = 0, fi = 0;
    uint64_t sret = 0; int rcls[2] = {0, 0}, rn = 0; Kind rek; int rhfa = 0;
    if (s->ret.kind == K_STRUCT) {
        rhfa = hfa(&s->ret, &rek);
        rn = x86_classify(&s->ret, rcls);
        if (!rn) sret = frame[gi++];
    }
    for (int i = 0; i < s->nargs; i++) {
        const AType *t = &s->arg[i];
        size_t need = align_up(t->size > 8 ? t->size : 8, 8);
        if (used + need > sizeof arena) { fprintf(stderr, "a64run: callback argument too large\n"); abort(); }
        uint8_t *dst = arena + used; used += need; src[i] = dst;
        if (t->kind == K_INT) { uint64_t v = gi < 6 ? frame[gi++] : *stk++; memcpy(dst, &v, 8); }
        else if (t->kind == K_FLT || t->kind == K_DBL) { uint64_t v = fi < 8 ? frame[6 + fi++] : *stk++; memcpy(dst, &v, 8); }
        else if (t->kind == K_STRUCT) {
            int cls[2]; int n = x86_classify(t, cls), needi = 0, needf = 0;
            for (int k = 0; k < n; k++) { if (cls[k] == C_INT) needi++; else needf++; }
            if (n && gi + needi <= 6 && fi + needf <= 8) {
                for (int k = 0; k < n; k++) { uint64_t w = cls[k] == C_INT ? frame[gi++] : frame[6 + fi++]; memcpy(dst + k * 8, &w, 8); }
            } else { int words = (t->size + 7) / 8; memcpy(dst, stk, t->size); stk += words; }
        }
    }
    GuestArgs a; memset(&a, 0, sizeof a);
    uint8_t *gstk = (uint8_t *)a.stk; uint64_t soff = 0;
    int ngrn = 0, nsrn = 0;
    for (int i = 0; i < s->nargs; i++) {
        const AType *t = &s->arg[i];
        const uint8_t *b = src[i];
        Kind ek; int nh = hfa(t, &ek), es = ek == K_FLT ? 4 : 8;
        if (soff > sizeof a.stk - 64) break;
        if (t->kind == K_INT) {
            uint64_t v = ext(b, t);
            if (ngrn < 8) a.i[ngrn++] = v; else { soff = align_up(soff, t->size); memcpy(gstk + soff, b, t->size); soff += t->size; }
        } else if (t->kind == K_FLT || t->kind == K_DBL) {
            uint64_t v = 0; memcpy(&v, b, t->size);
            if (nsrn < 8) a.f[nsrn++] = v; else { soff = align_up(soff, t->size); memcpy(gstk + soff, b, t->size); soff += t->size; }
        } else if (t->kind == K_STRUCT) {
            if (nh) {
                if (nsrn + nh <= 8) { for (int k = 0; k < nh; k++) { uint64_t v = 0; memcpy(&v, b + k * es, es); a.f[nsrn++] = v; } }
                else { nsrn = 8; soff = align_up(soff, 8); memcpy(gstk + soff, b, t->size); soff += align_up(t->size, 8); }
            } else if (t->size > 16) {
                uint64_t ptr = (uint64_t)b; // arena copy stays alive for the call
                if (ngrn < 8) a.i[ngrn++] = ptr; else { soff = align_up(soff, 8); memcpy(gstk + soff, &ptr, 8); soff += 8; }
            } else {
                int words = (t->size + 7) / 8;
                if (ngrn + words <= 8) { memcpy(&a.i[ngrn], b, t->size); ngrn += words; }
                else { ngrn = 8; soff = align_up(soff, 8); memcpy(gstk + soff, b, t->size); soff += words * 8; }
            }
        }
    }
    a.nstk = (int)align_up(soff, 8) / 8;
    uint8_t rtmp[512];
    if (s->ret.kind == K_STRUCT && s->ret.size > 16 && !rhfa) a.x8 = sret ? sret : (uint64_t)rtmp;
    guest_invoke(c, gaddr, &a);

    const AType *r = &s->ret;
    if (r->kind == K_INT) frame[0] = a.ret[0];
    else if (r->kind == K_FLT || r->kind == K_DBL) frame[6] = a.fret[0];
    else if (r->kind == K_STRUCT) {
        uint8_t bytes[512];
        if (rhfa) { int es = rek == K_FLT ? 4 : 8; for (int k = 0; k < rhfa; k++) memcpy(bytes + k * es, &a.fret[k], es); }
        else if (r->size > 16) memcpy(bytes, (void *)a.x8, r->size);
        else memcpy(bytes, a.ret, r->size > 16 ? 16 : r->size);
        if (!rn) { if (sret != a.x8) memcpy((void *)sret, bytes, r->size); frame[0] = sret; }
        else {
            int ii = 0, ff = 0;
            for (int k = 0; k < rn; k++) {
                uint64_t w = 0; memcpy(&w, bytes + k * 8, 8);
                if (rcls[k] == C_INT) frame[ii++ == 0 ? 0 : 1] = w; else frame[ff++ == 0 ? 6 : 7] = w;
            }
        }
    }
}

// The x register (0-7) each parameter of s is passed in on arm64, or -1 (FP register, stack).
void abi_sig_int_regs(const Sig *s, int *reg, int n) {
    int ngrn = 0;
    for (int i = 0; i < n; i++) reg[i] = -1;
    for (int i = 0; i < s->nargs && i < n; i++) {
        const AType *t = &s->arg[i]; Kind ek;
        if (t->kind == K_INT) { if (ngrn < 8) reg[i] = ngrn++; }
        else if (t->kind == K_STRUCT && !hfa(t, &ek)) ngrn += t->size > 16 ? 1 : (t->size + 7) / 8;
        if (ngrn > 8) ngrn = 8;
    }
}

int abi_sig_ret_in_memory(const Sig *s) {
    int cls[2];
    return s && s->ret.kind == K_STRUCT && x86_classify(&s->ret, cls) == 0;
}

void abi_init(void) {}
