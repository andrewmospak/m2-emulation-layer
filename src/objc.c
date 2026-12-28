// Objective-C support: registers classes, categories, protocols and selectors
// from arm64 guest images with the native (x86_64) Objective-C runtime, and
// bridges objc_msgSend using each method's type encoding.
#include "a64.h"
#include <malloc/malloc.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <objc/runtime.h>
#include <objc/message.h>
#include <mach-o/loader.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>

uint64_t abi_guest_for_stub(uint64_t h);
extern void objc_msgSendSuper2(void);
extern Class objc_readClassPair(Class cls, const void *image_info);
extern void objc_msgSendSuper2_stret(void);

// ---------------------------------------------------------------- guest metadata layouts (64-bit)
typedef struct { uint64_t isa, superclass, cache, vtable, data; } gclass_t;
typedef struct {
    uint32_t flags, instanceStart, instanceSize, reserved;
    uint64_t ivarLayout, name, baseMethods, baseProtocols, ivars, weakIvarLayout, baseProperties;
} gclass_ro_t;
typedef struct { uint32_t entsizeAndFlags, count; } glist_t;
typedef struct { uint64_t offset, name, type; uint32_t alignment, size; } givar_t;
typedef struct { uint64_t name, attributes; } gprop_t;
typedef struct {
    uint64_t isa, name, protocols, instanceMethods, classMethods, optInstanceMethods, optClassMethods, instanceProperties;
    uint32_t size, flags; uint64_t extendedMethodTypes, demangledName, classProperties;
} gproto_t;
typedef struct { uint64_t name, cls, instanceMethods, classMethods, protocols, instanceProperties, classProperties; } gcat_t;

#define RO_META 1
#define DATA_MASK 0x00007ffffffffff8ull

// A guest class's read-only part. Once the native runtime has realized a class read in place,
// its data word points at the runtime's class_rw_t (RW_REALIZED, bit 31 of its flags, which a
// compiled class_ro_t never has) and the class_ro_t hangs off that (directly, or through a
// class_rw_ext_t when the low bit is set).
static gclass_ro_t *guest_ro(const gclass_t *g) {
    uint64_t d = g->data & DATA_MASK;
    if (!d || !(*(const uint32_t *)d & 0x80000000u)) return (gclass_ro_t *)d;
    uint64_t p = ((const uint64_t *)d)[1];
    if (p & 1) p = *(const uint64_t *)(p & ~1ull);
    return (gclass_ro_t *)p;
}
static int guest_class_realized(const gclass_t *g) { uint64_t d = g->data & DATA_MASK; return d && (*(const uint32_t *)d & 0x80000000u); }

typedef struct { uint64_t g, h; } Map;
static Map cmap[8192]; static int ncmap;   // guest class/metaclass/protocol -> host
static uint64_t map_get(uint64_t g) { for (int i = 0; i < ncmap; i++) if (cmap[i].g == g) return cmap[i].h; return 0; }
static void map_put(uint64_t g, uint64_t h) { if (ncmap < 8192) cmap[ncmap++] = (Map){ g, h }; }

static int in_image(Image *im, uint64_t a) { return a >= (uint64_t)im->map && a < (uint64_t)im->map + im->maplen; }

typedef struct { uint64_t addr, size; } Sect;
static Sect find_sect(Image *im, const char *name) {
    const struct mach_header_64 *mh = (const void *)im->header;
    const uint8_t *lc = (const uint8_t *)(mh + 1);
    for (uint32_t i = 0; i < mh->ncmds; i++, lc += ((const struct load_command *)lc)->cmdsize) {
        if (((const struct load_command *)lc)->cmd != LC_SEGMENT_64) continue;
        const struct segment_command_64 *sg = (const void *)lc;
        const struct section_64 *sec = (const void *)(sg + 1);
        for (uint32_t k = 0; k < sg->nsects; k++, sec++)
            if (!strncmp(sec->sectname, name, 16)) return (Sect){ sec->addr + im->slide, sec->size };
    }
    return (Sect){ 0, 0 };
}

// iterate a method list: calls fn(sel, types, imp)
typedef void (*meth_fn)(void *ctx, SEL sel, const char *types, uint64_t imp);
static void each_method(uint64_t list, meth_fn fn, void *ctx) {
    if (!list) return;
    glist_t *l = (glist_t *)list;
    uint32_t flags = l->entsizeAndFlags, ent = flags & 0xfffc;
    uint8_t *e = (uint8_t *)(l + 1);
    for (uint32_t i = 0; i < l->count; i++, e += ent) {
        const char *name, *types; uint64_t imp;
        if (flags & 0x80000000) { // relative method list
            int32_t *r = (int32_t *)e;
            uint64_t selref = (uint64_t)&r[0] + r[0];
            name = (flags & 0x40000000) ? (const char *)selref : *(const char **)selref;
            types = (const char *)((uint64_t)&r[1] + r[1]);
            imp = r[2] ? (uint64_t)&r[2] + r[2] : 0;
        } else {
            uint64_t *w = (uint64_t *)e;
            name = (const char *)w[0]; types = (const char *)w[1]; imp = w[2];
        }
        fn(ctx, sel_registerName(name), types, imp);
    }
}

static IMP imp_for(uint64_t gimp, const char *types) {
    if (!gimp) return NULL;
    if (!is_guest_text(gimp)) return (IMP)gimp; // already native
    return (IMP)abi_host_stub(gimp, sig_parse(types));
}

static void add_meth_cb(void *ctx, SEL sel, const char *types, uint64_t imp) {
    Class cls = ctx; IMP h = imp_for(imp, types);
    if (!h) return;
    class_replaceMethod(cls, sel, h, types); // adds, or overrides (categories)
}

static Protocol *realize_proto(uint64_t gp);
static uint64_t find_imp_named(uint64_t list, const char *want);

static void add_protocols(Class cls, uint64_t plist) {
    if (!plist) return;
    uint64_t n = *(uint64_t *)plist;
    for (uint64_t i = 0; i < n; i++) { Protocol *p = realize_proto(((uint64_t *)plist)[1 + i]); if (p) class_addProtocol(cls, p); }
}

static void parse_attrs(const char *attrs, objc_property_attribute_t *out, int *n, char storage[][256]) {
    *n = 0;
    const char *p = attrs;
    while (p && *p && *n < 16) {
        const char *comma = p;
        int depth = 0;
        while (*comma && !(*comma == ',' && depth == 0)) { if (*comma == '"') depth ^= 1; comma++; }
        size_t len = comma - p;
        snprintf(storage[*n], 256, "%.*s", (int)len, p);
        char name[2] = { storage[*n][0], 0 };
        snprintf(storage[*n + 16], 256, "%s", name);
        out[*n].name = storage[*n + 16];
        out[*n].value = storage[*n] + 1;
        (*n)++;
        p = *comma ? comma + 1 : comma;
    }
}

static void add_properties(Class cls, uint64_t plist) {
    if (!plist) return;
    glist_t *l = (glist_t *)plist;
    gprop_t *pr = (gprop_t *)(l + 1);
    for (uint32_t i = 0; i < l->count; i++) {
        objc_property_attribute_t a[16]; int n; char st[32][256];
        parse_attrs((const char *)pr[i].attributes, a, &n, st);
        class_addProperty(cls, (const char *)pr[i].name, a, n);
    }
}

typedef struct { Protocol *p; BOOL req, inst; } ProtoCtx;
static void proto_meth_cb(void *ctx, SEL sel, const char *types, uint64_t imp) {
    (void)imp; ProtoCtx *pc = ctx; protocol_addMethodDescription(pc->p, sel, types, pc->req, pc->inst);
}

static Protocol *realize_proto(uint64_t gp) {
    if (!gp) return NULL;
    if (!image_for_addr(gp)) return (Protocol *)gp; // native protocol object
    uint64_t h = map_get(gp); if (h) return (Protocol *)h;
    gproto_t *p = (gproto_t *)gp;
    const char *name = (const char *)p->name;
    Protocol *proto = objc_getProtocol(name);
    if (!proto) {
        proto = objc_allocateProtocol(name);
        if (proto) {
            if (p->protocols) { uint64_t n = *(uint64_t *)p->protocols; for (uint64_t i = 0; i < n; i++) { Protocol *q = realize_proto(((uint64_t *)p->protocols)[1 + i]); if (q) protocol_addProtocol(proto, q); } }
            ProtoCtx c1 = { proto, YES, YES }, c2 = { proto, YES, NO }, c3 = { proto, NO, YES }, c4 = { proto, NO, NO };
            each_method(p->instanceMethods, proto_meth_cb, &c1); each_method(p->classMethods, proto_meth_cb, &c2);
            each_method(p->optInstanceMethods, proto_meth_cb, &c3); each_method(p->optClassMethods, proto_meth_cb, &c4);
            objc_registerProtocol(proto);
        } else proto = objc_getProtocol(name);
    }
    map_put(gp, (uint64_t)proto);
    return proto;
}

// Swift classes: their metadata embeds the Objective-C class object, and Swift
// code (and the native Swift runtime) refers to it by identity, also through
// relative pointers in __TEXT. So they are not copied: the native Objective-C
// runtime reads them in place, as it does for Swift's own runtime-built classes.
// Their IMPs stay guest code; native objc_msgSend reaching one faults into the
// interpreter (bridge_fault).
#define FAST_IS_SWIFT_LEGACY 1
#define FAST_IS_SWIFT_STABLE 2
static int is_swift_class(uint64_t gc) { return image_for_addr(gc) && (((gclass_t *)gc)->data & (FAST_IS_SWIFT_LEGACY | FAST_IS_SWIFT_STABLE)); }
static void native_protolist(uint64_t plist) {
    if (!plist) return;
    uint64_t n = *(uint64_t *)plist;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t *e = &((uint64_t *)plist)[1 + i];
        Protocol *p = realize_proto(*e); if (p) *e = (uint64_t)p;
    }
}
// The IMPs of a Swift class get the same signature-aware stubs as copied classes
// (struct arguments such as NSRect differ between the two ABIs). A relative method
// list cannot point outside its image, so it is replaced by an absolute copy.
static uint64_t native_imps(uint64_t list) {
    if (!list) return 0;
    glist_t *l = (glist_t *)list;
    uint32_t flags = l->entsizeAndFlags, ent = flags & 0xfffc;
    uint8_t *e = (uint8_t *)(l + 1);
    if (!(flags & 0x80000000)) {
        for (uint32_t i = 0; i < l->count; i++, e += ent) {
            uint64_t *w = (uint64_t *)e;
            if (is_guest_text(w[2])) w[2] = (uint64_t)imp_for(w[2], (const char *)w[1]);
        }
        return list;
    }
    glist_t *nl = calloc(1, sizeof *nl + (size_t)l->count * 24);
    nl->entsizeAndFlags = 24; nl->count = l->count;
    uint64_t *out = (uint64_t *)(nl + 1);
    for (uint32_t i = 0; i < l->count; i++, e += ent, out += 3) {
        int32_t *r = (int32_t *)e;
        uint64_t selref = (uint64_t)&r[0] + r[0];
        const char *name = (flags & 0x40000000) ? (const char *)selref : *(const char **)selref;
        const char *types = (const char *)((uint64_t)&r[1] + r[1]);
        uint64_t imp = r[2] ? (uint64_t)&r[2] + r[2] : 0;
        out[0] = (uint64_t)sel_registerName(name); out[1] = (uint64_t)types; out[2] = (uint64_t)imp_for(imp, types);
    }
    return (uint64_t)nl;
}
static Class realize_class(Image *im, uint64_t gc);
static Class realize_inplace(Image *im, uint64_t gc, int objc);
static Class realize_swift_class(Image *im, uint64_t gc) { return realize_inplace(im, gc, 0); }
// objc: an Objective-C class (realizing its superclass must not run +initialize, which only the
// first message may do); otherwise a Swift class.
static Class realize_inplace(Image *im, uint64_t gc, int objc) {
    gclass_t *g = (gclass_t *)gc, *gm = (gclass_t *)g->isa;
    map_put(gc, gc); map_put((uint64_t)gm, (uint64_t)gm);
    if (g->superclass) {
        Class super = realize_class(im, g->superclass);
        if ((uint64_t)super != g->superclass) { g->superclass = (uint64_t)super; gm->superclass = (uint64_t)object_getClass((id)super); }
        // the superclass must be realized (objc_readClassPair checks); +class does it, and a
        // lookup that does not initialize (class_respondsToSelector) for Objective-C classes
        if (objc) class_respondsToSelector(object_getClass((id)super), sel_registerName("class"));
        else ((id (*)(id, SEL))objc_msgSend)((id)super, sel_registerName("class"));
    }
    if (image_for_addr(gm->isa) && map_get(gm->isa)) gm->isa = map_get(gm->isa); // root metaclass copied from guest ObjC
    gclass_ro_t *ro = guest_ro(g), *mro = guest_ro(gm);
    native_protolist(ro->baseProtocols);
    native_protolist(mro->baseProtocols);
    ro->baseMethods = native_imps(ro->baseMethods);
    mro->baseMethods = native_imps(mro->baseMethods);
    static const uint32_t image_info[2] = { 0, 0 };
    Class r = objc_readClassPair((Class)gc, image_info);
    if (r != (Class)gc && g_log_calls) fprintf(stderr, "a64run: objc_readClassPair(%s) failed\n", (const char *)ro->name);
    return (Class)gc;
}

static Class realize_class(Image *im, uint64_t gc) {
    if (!gc) return Nil;
    if (!image_for_addr(gc)) return (Class)gc; // native class (bound by fixups)
    uint64_t h = map_get(gc); if (h) return (Class)h;
    if (is_swift_class(gc)) return realize_swift_class(im, gc);
    gclass_t *g = (gclass_t *)gc;
    if (guest_class_realized(g)) return (Class)gc;   // read in place already
    gclass_ro_t *ro = (gclass_ro_t *)(g->data & DATA_MASK);
    gclass_t *gm = (gclass_t *)g->isa;
    gclass_ro_t *mro = gm ? (gclass_ro_t *)(gm->data & DATA_MASK) : NULL;
    const char *name = (const char *)ro->name;
    // Read in place, as Swift classes are: guest code may refer to its own classes directly
    // (clang emits adrp+add of _OBJC_CLASS_$_X, with no classref to rewrite, for a class defined
    // in the same image), so the class object must keep its guest address. A class whose name
    // the native runtime already has is copied and merged into the native one instead.
    if (g->superclass && gm && !objc_getClass(name) && !getenv("A64RUN_OBJC_COPY_CLASSES")) return realize_inplace(im, gc, 1);
    Class super = realize_class(im, g->superclass);
    Class cls = objc_allocateClassPair(super, name, 0);
    int fresh = cls != Nil;
    if (!cls) {
        cls = objc_getClass(name);
        if (g_log_calls) fprintf(stderr, "a64run: class %s already exists natively; extending it\n", name);
    }
    if (fresh && ro->ivars) {
        glist_t *l = (glist_t *)ro->ivars;
        givar_t *iv = (givar_t *)(l + 1);
        for (uint32_t i = 0; i < l->count; i++) {
            uint32_t al = iv[i].alignment == 0xffffffff ? 3 : iv[i].alignment;
            class_addIvar(cls, (const char *)iv[i].name, iv[i].size, (uint8_t)al, iv[i].type ? (const char *)iv[i].type : "?");
        }
    }
    each_method(ro->baseMethods, add_meth_cb, cls);
    if (mro) each_method(mro->baseMethods, add_meth_cb, object_getClass((id)cls));
    add_protocols(cls, ro->baseProtocols);
    if (fresh) add_properties(cls, ro->baseProperties);
    if (fresh) objc_registerClassPair(cls);
    if (fresh) {
        // Runtime-built classes never get the C++ structor flags, so ARC's .cxx_destruct
        // (which releases strong ivars) would not run. x86_64 objc4 keeps them in the
        // cache flags halfword: bit 1 = has .cxx_construct, bit 2 = has .cxx_destruct.
        uint16_t *flags = (uint16_t *)((char *)cls + 30), *sflags = super ? (uint16_t *)((char *)super + 30) : NULL;
        if (find_imp_named(ro->baseMethods, ".cxx_destruct") || (sflags && (*sflags & 4))) *flags |= 4;
        if (find_imp_named(ro->baseMethods, ".cxx_construct") || (sflags && (*sflags & 2))) *flags |= 2;
    }
    if (ro->ivars) { // publish final ivar offsets to the guest's offset variables
        glist_t *l = (glist_t *)ro->ivars;
        givar_t *iv = (givar_t *)(l + 1);
        for (uint32_t i = 0; i < l->count; i++) {
            Ivar v = class_getInstanceVariable(cls, (const char *)iv[i].name);
            if (v && iv[i].offset) *(int32_t *)iv[i].offset = (int32_t)ivar_getOffset(v);
        }
    }
    map_put(gc, (uint64_t)cls);
    if (gm) map_put((uint64_t)gm, (uint64_t)object_getClass((id)cls));
    return cls;
}

static uint64_t find_imp_named(uint64_t list, const char *want) {
    if (!list) return 0;
    glist_t *l = (glist_t *)list; uint32_t flags = l->entsizeAndFlags, ent = flags & 0xfffc;
    uint8_t *e = (uint8_t *)(l + 1);
    for (uint32_t i = 0; i < l->count; i++, e += ent) {
        const char *name; uint64_t imp;
        if (flags & 0x80000000) { int32_t *r = (int32_t *)e; uint64_t sr = (uint64_t)&r[0] + r[0]; name = (flags & 0x40000000) ? (const char *)sr : *(const char **)sr; imp = (uint64_t)&r[2] + r[2]; }
        else { uint64_t *w = (uint64_t *)e; name = (const char *)w[0]; imp = w[2]; }
        if (!strcmp(name, want)) return imp ? imp : 1;
    }
    return 0;
}

static uint64_t find_load_imp(uint64_t list) {
    if (!list) return 0;
    glist_t *l = (glist_t *)list; uint32_t flags = l->entsizeAndFlags, ent = flags & 0xfffc;
    uint8_t *e = (uint8_t *)(l + 1);
    for (uint32_t i = 0; i < l->count; i++, e += ent) {
        const char *name; uint64_t imp;
        if (flags & 0x80000000) { int32_t *r = (int32_t *)e; uint64_t sr = (uint64_t)&r[0] + r[0]; name = (flags & 0x40000000) ? (const char *)sr : *(const char **)sr; imp = (uint64_t)&r[2] + r[2]; }
        else { uint64_t *w = (uint64_t *)e; name = (const char *)w[0]; imp = w[2]; }
        if (!strcmp(name, "load")) return imp;
    }
    return 0;
}

void objc_register_image(Image *im, CPU *c) {
    Sect selrefs = find_sect(im, "__objc_selrefs");
    for (uint64_t o = 0; o < selrefs.size; o += 8) { uint64_t *s = (uint64_t *)(selrefs.addr + o); if (*s) *s = (uint64_t)sel_registerName((const char *)*s); }
    Sect protos = find_sect(im, "__objc_protolist");
    for (uint64_t o = 0; o < protos.size; o += 8) realize_proto(*(uint64_t *)(protos.addr + o));
    Sect classes = find_sect(im, "__objc_classlist");
    for (uint64_t o = 0; o < classes.size; o += 8) realize_class(im, *(uint64_t *)(classes.addr + o));
    Sect cats = find_sect(im, "__objc_catlist");
    for (uint64_t o = 0; o < cats.size; o += 8) {
        gcat_t *cat = (gcat_t *)*(uint64_t *)(cats.addr + o);
        Class cls = realize_class(im, cat->cls);
        if (!cls) continue;
        each_method(cat->instanceMethods, add_meth_cb, cls);
        each_method(cat->classMethods, add_meth_cb, object_getClass((id)cls));
        add_protocols(cls, cat->protocols);
        add_properties(cls, cat->instanceProperties);
    }
    if (!ncmap && !selrefs.size) return;
    // Repoint every reference to a guest class/metaclass/protocol at its native twin.
    const struct mach_header_64 *mh = (const void *)im->header;
    const uint8_t *lc = (const uint8_t *)(mh + 1);
    for (uint32_t i = 0; i < mh->ncmds; i++, lc += ((const struct load_command *)lc)->cmdsize) {
        if (((const struct load_command *)lc)->cmd != LC_SEGMENT_64) continue;
        const struct segment_command_64 *sg = (const void *)lc;
        if (strncmp(sg->segname, "__DATA", 6) && strncmp(sg->segname, "__AUTH", 6)) continue;
        uint64_t *w = (uint64_t *)(sg->vmaddr + im->slide);
        for (uint64_t k = 0; k < sg->vmsize / 8; k++) {
            uint64_t v = w[k];
            if (!in_image(im, v)) continue;
            uint64_t h = map_get(v);
            if (h && h != v) w[k] = h;
        }
    }
    // +load methods
    Sect nl = find_sect(im, "__objc_nlclslist");
    for (uint64_t o = 0; o < nl.size; o += 8) {
        uint64_t gc = *(uint64_t *)(nl.addr + o);
        if (map_get(gc) == gc && is_swift_class(gc)) continue;     // Swift class read in place (no +load)
        Class cls = (Class)(map_get(gc) ? map_get(gc) : gc);
        gclass_t *g = (gclass_t *)gc; gclass_t *gm = (gclass_t *)g->isa;
        if (!in_image(im, (uint64_t)gm)) { // metaclass pointer was repointed; look the guest one up again
            for (int m = 0; m < ncmap; m++) if (cmap[m].h == (uint64_t)object_getClass((id)cls) && in_image(im, cmap[m].g)) gm = (gclass_t *)cmap[m].g;
        }
        if (!in_image(im, (uint64_t)gm)) continue;
        gclass_ro_t *mro = guest_ro(gm);
        uint64_t imp = find_load_imp(mro->baseMethods);
        if (imp && !is_guest_text(imp)) imp = abi_guest_for_stub(imp);   // read in place: the list holds native stubs
        if (imp) guest_call4(imp, (uint64_t)cls, (uint64_t)sel_registerName("load"), 0, 0);
    }
    Sect nlc = find_sect(im, "__objc_nlcatlist");
    for (uint64_t o = 0; o < nlc.size; o += 8) {
        gcat_t *cat = (gcat_t *)*(uint64_t *)(nlc.addr + o);
        uint64_t imp = find_load_imp(cat->classMethods);
        uint64_t cls = map_get(cat->cls) ? map_get(cat->cls) : cat->cls;
        if (imp) guest_call4(imp, cls, (uint64_t)sel_registerName("load"), 0, 0);
    }
    (void)c;
}

// ---------------------------------------------------------------- objc_msgSend bridging
// Per (class, selector): the signature when the call needs marshalling, else the simple plan
// (abi_simple_plan: which argument registers hold pointers; 0: unknown, all are converted), and
// whether the selector is one handle_variadic takes over.
typedef struct { Class cls; SEL sel; Sig *sig; int known; int plan; int vari; } SigEnt;
static int is_variadic_sel(SEL sel);
#define SIGC_CAP 65536
static SigEnt sigc[SIGC_CAP];
static pthread_mutex_t sigc_lock = PTHREAD_MUTEX_INITIALIZER;

static const SigEnt *method_ent(Class cls, SEL sel) {
    uint64_t h = (((uint64_t)cls * 31) ^ (uint64_t)sel) * 0x9E3779B97F4A7C15ull >> 48;
    // lock-free lookup: an entry's fields are written before `known` (release), never changed after
    for (int i = 0; i < SIGC_CAP; i++) {
        SigEnt *e = &sigc[(h + i) & (SIGC_CAP - 1)];
        if (!__atomic_load_n(&e->known, __ATOMIC_ACQUIRE)) break;
        if (e->cls == cls && e->sel == sel) return e;
    }
    static const SigEnt none = { 0, 0, NULL, 1, 0, 1 };   // (full table: the slow, general path)
    pthread_mutex_lock(&sigc_lock);
    for (int i = 0; i < SIGC_CAP; i++) {
        SigEnt *e = &sigc[(h + i) & (SIGC_CAP - 1)];
        if (e->known && e->cls == cls && e->sel == sel) { pthread_mutex_unlock(&sigc_lock); return e; }
        if (!e->known) {
            Method m = class_getInstanceMethod(cls, sel);
            const char *types = m ? method_getTypeEncoding(m) : NULL;
            Sig *s = types ? sig_parse(types) : NULL;
            e->plan = 0;
            if (s && !abi_needs_marshal(s)) { e->plan = abi_simple_plan(s); s = NULL; }
            e->vari = is_variadic_sel(sel);
            e->cls = cls; e->sel = sel; e->sig = s; __atomic_store_n(&e->known, 1, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&sigc_lock);
            return e;
        }
    }
    pthread_mutex_unlock(&sigc_lock);
    return &none;
}

// x86_64 va_list whose register areas are "used up", so every va_arg reads the
// next 8-byte slot of the overflow area - exactly the arm64 stack layout.
typedef struct { uint32_t gp_offset, fp_offset; void *overflow, *reg_save; } x86_va;
static x86_va *make_va(x86_va *va, uint64_t slots) { if (a64_is_host_va(slots)) return (x86_va *)slots; va->gp_offset = 48; va->fp_offset = 176; va->overflow = (void *)slots; va->reg_save = NULL; return va; }

static uint64_t call_ints(void *fn, const uint64_t *args, int n) {
    HostCtx ctx; memset(&ctx, 0, sizeof ctx);
    for (int i = 0; i < n && i < 6; i++) ctx.i[i] = args[i];
    for (int i = 6; i < n && i - 6 < 64; i++) ctx.stk[ctx.nstk++] = args[i];
    a64_hostcall_safe(fn, &ctx);
    return ctx.rax;
}

static uint64_t send2(id self, const char *sel, uint64_t a, uint64_t b) {
    uint64_t args[4] = { (uint64_t)self, (uint64_t)sel_registerName(sel), a, b };
    return call_ints((void *)objc_msgSend, args, 4);
}

// Variadic methods put their variable arguments on the stack on arm64.
static const char *const g_vnames[] = { "stringWithFormat:", "localizedStringWithFormat:", "initWithFormat:",
    "initWithFormat:locale:", "appendFormat:", "stringByAppendingFormat:", "raise:format:", "predicateWithFormat:",
    // every selector handle_variadic knows must be listed here (the nil-terminated lists below too)
    "arrayWithObjects:", "initWithObjects:", "setWithObjects:", "orderedSetWithObjects:",
    "dictionaryWithObjectsAndKeys:", "initWithObjectsAndKeys:", "addObjects:" };
#define NVSEL (int)(sizeof g_vnames / sizeof *g_vnames)
static SEL g_vsel[NVSEL]; static int g_vsel_ready;
static int is_variadic_sel(SEL sel) {
    // selectors are unique: compare pointers before looking at names
    if (!__atomic_load_n(&g_vsel_ready, __ATOMIC_ACQUIRE)) {
        for (int i = 0; i < NVSEL; i++) g_vsel[i] = sel_registerName(g_vnames[i]);
        __atomic_store_n(&g_vsel_ready, 1, __ATOMIC_RELEASE);
    }
    for (int i = 0; i < NVSEL; i++) if (sel == g_vsel[i]) return 1;
    return 0;
}
static int handle_variadic(CPU *c, id self, SEL sel) {
    if (!is_variadic_sel(sel)) return 0;
    const char *n = sel_getName(sel);
    uint64_t sp = c->sp; x86_va va;
    if (!strcmp(n, "stringWithFormat:") || !strcmp(n, "localizedStringWithFormat:")) {
        id obj = (id)send2(self, "alloc", 0, 0);
        uint64_t args[4] = { (uint64_t)obj, (uint64_t)sel_registerName("initWithFormat:arguments:"), c->x[2], (uint64_t)make_va(&va, sp) };
        id r = (id)call_ints((void *)objc_msgSend, args, 4);
        c->x[0] = (uint64_t)send2(r, "autorelease", 0, 0); return 1;
    }
    if (!strcmp(n, "initWithFormat:")) {
        uint64_t args[4] = { (uint64_t)self, (uint64_t)sel_registerName("initWithFormat:arguments:"), c->x[2], (uint64_t)make_va(&va, sp) };
        c->x[0] = call_ints((void *)objc_msgSend, args, 4); return 1;
    }
    if (!strcmp(n, "initWithFormat:locale:")) {
        uint64_t args[5] = { (uint64_t)self, (uint64_t)sel_registerName("initWithFormat:locale:arguments:"), c->x[2], c->x[3], (uint64_t)make_va(&va, sp) };
        c->x[0] = call_ints((void *)objc_msgSend, args, 5); return 1;
    }
    if (!strcmp(n, "appendFormat:") || !strcmp(n, "stringByAppendingFormat:")) {
        id str = (id)send2((id)objc_getClass("NSString"), "alloc", 0, 0);
        uint64_t args[4] = { (uint64_t)str, (uint64_t)sel_registerName("initWithFormat:arguments:"), c->x[2], (uint64_t)make_va(&va, sp) };
        str = (id)call_ints((void *)objc_msgSend, args, 4);
        c->x[0] = send2(self, n[0] == 'a' ? "appendString:" : "stringByAppendingString:", (uint64_t)str, 0);
        send2(str, "autorelease", 0, 0);
        return 1;
    }
    if (!strcmp(n, "raise:format:")) {
        uint64_t args[5] = { (uint64_t)self, (uint64_t)sel_registerName("raise:format:arguments:"), c->x[2], c->x[3], (uint64_t)make_va(&va, sp) };
        call_ints((void *)objc_msgSend, args, 5); return 1;
    }
    if (!strcmp(n, "predicateWithFormat:")) {
        uint64_t args[4] = { (uint64_t)self, (uint64_t)sel_registerName("predicateWithFormat:arguments:"), c->x[2], (uint64_t)make_va(&va, sp) };
        c->x[0] = call_ints((void *)objc_msgSend, args, 4); return 1;
    }
    // nil-terminated object lists: first object is named (x2), the rest are on the stack
    static const char *lists[] = { "arrayWithObjects:", "initWithObjects:", "setWithObjects:", "orderedSetWithObjects:",
        "dictionaryWithObjectsAndKeys:", "initWithObjectsAndKeys:", "addObjects:", NULL };
    for (int i = 0; lists[i]; i++) if (!strcmp(n, lists[i])) {
        uint64_t args[70]; int k = 0;
        args[k++] = (uint64_t)self; args[k++] = (uint64_t)sel; args[k++] = c->x[2];
        if (c->x[2]) for (const uint64_t *p = (const uint64_t *)sp; k < 69; p++) { args[k++] = *p; if (!*p) break; }
        else args[k++] = 0;
        c->x[0] = call_ints((void *)objc_msgSend, args, k); return 1;
    }
    return 0;
}

// guest code behind an IMP: one of our stubs, or (Swift classes) the guest function itself
static uint64_t guest_imp(uint64_t imp) {
    uint64_t g = abi_guest_for_stub(imp);
    if (!g && is_guest_text(imp)) g = imp;
    return g;
}

static void zero_ret(CPU *c) { c->x[0] = c->x[1] = 0; for (int i = 0; i < 4; i++) memset(&c->vr[i], 0, 16); }

// What a message to (class, selector) needs, keyed by the method's current IMP too: the guest
// function behind the IMP (0: native) and the method's signature entry. The IMP is looked up on
// every send (class_getMethodImplementation: the runtime's own cache, and it sees swizzling,
// categories, method_setImplementation, +initialize and resolveInstanceMethod), so an entry is
// never stale; it saves guest_imp's image scan and method_ent's table probe. Entries are written
// under a sequence count (odd while being written); a reader that sees it change ignores the entry.
typedef struct { uint64_t seq; Class cls; SEL sel; IMP imp; uint64_t g; const SigEnt *e; } SendEnt;
#define SENDC_N 4096
static SendEnt sendc[SENDC_N];
static inline int sendc_get(Class cls, SEL sel, IMP imp, uint64_t *g, const SigEnt **e) {
    SendEnt *m = &sendc[((((uint64_t)cls >> 3) * 31) ^ ((uint64_t)sel >> 3)) * 0x9E3779B97F4A7C15ull >> 52];
    uint64_t s1 = __atomic_load_n(&m->seq, __ATOMIC_ACQUIRE);
    if (s1 & 1 || m->cls != cls || m->sel != sel || m->imp != imp) return 0;
    *g = m->g; *e = m->e;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return __atomic_load_n(&m->seq, __ATOMIC_RELAXED) == s1;
}
static void sendc_put(Class cls, SEL sel, IMP imp, uint64_t g, const SigEnt *e) {
    SendEnt *m = &sendc[((((uint64_t)cls >> 3) * 31) ^ ((uint64_t)sel >> 3)) * 0x9E3779B97F4A7C15ull >> 52];
    uint64_t s1 = __atomic_load_n(&m->seq, __ATOMIC_RELAXED);
    if ((s1 & 1) || !__atomic_compare_exchange_n(&m->seq, &s1, s1 + 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
    m->cls = cls; m->sel = sel; m->imp = imp; m->g = g; m->e = e;
    __atomic_store_n(&m->seq, s1 + 2, __ATOMIC_RELEASE);
}

// returns 1 if the call was redirected into guest code (pc already set).
// direct: host_fn is objc_msgSend itself (x0 is the receiver), so the IMP may be called directly.
static int send_common_ex(CPU *c, id self, SEL sel, Class lookup, void *host_fn, void *host_fn_stret, int direct) {
    IMP imp = class_getMethodImplementation(lookup, sel);
    uint64_t g; const SigEnt *e;
    if (!sendc_get(lookup, sel, imp, &g, &e)) {
        g = guest_imp((uint64_t)imp);
        e = g ? NULL : method_ent(lookup, sel);
        sendc_put(lookup, sel, imp, g, e);
    }
    if (g) { c->x[0] = (uint64_t)self; c->pc = g; return 1; }   // guest method: run it directly
    // calling the IMP is what objc_msgSend would do after its lookup (_objc_msgForward included)
    if (direct && !e->vari && !e->sig) host_fn = (void *)imp;
    if (e->vari && handle_variadic(c, self, sel)) return 0;
    Sig *s = e->sig;
    if (!s) { // generic register mapping is exact
        HostCtx ctx;                     // (a64_hostcall reads i, f, nstk and stk[0, nstk) only)
        if (e->plan) {                   // the method's types are known: convert only its pointers
            unsigned mask = (unsigned)e->plan >> 4;
            for (int i = 0; i < 6; i++) ctx.i[i] = (mask >> i & 1) ? bridge_prepare_arg(c, c->x[i]) : c->x[i];
            ctx.nstk = 0;
        } else {
            for (int i = 0; i < 6; i++) ctx.i[i] = bridge_prepare_arg(c, c->x[i]);
            ctx.stk[0] = bridge_prepare_arg(c, c->x[6]); ctx.stk[1] = bridge_prepare_arg(c, c->x[7]); ctx.nstk = 2;
        }
        for (int i = 0; i < 8; i++) ctx.f[i] = c->vr[i].d[0];
        a64_hostcall_safe(host_fn, &ctx);
        c->x[0] = ctx.rax; c->x[1] = ctx.rdx;
        memset(&c->vr[0], 0, 16); c->vr[0].d[0] = ctx.xmm0; memset(&c->vr[1], 0, 16); c->vr[1].d[0] = ctx.xmm1;
        return 0;
    }
    abi_call_host(c, (uint64_t)(abi_sig_ret_in_memory(s) ? host_fn_stret : host_fn), s, -1);
    return 0;
}
static int send_common(CPU *c, id self, SEL sel, Class lookup, void *host_fn, void *host_fn_stret) {
    return send_common_ex(c, self, sel, lookup, host_fn, host_fn_stret, 0);
}

// A64RUN_LOG_OBJC=1: print every message the guest sends (receiver class, selector, guest or native)
static int g_log_objc = -1;
static void log_send(CPU *c, id self, SEL sel, Class lookup, const char *how) {
    IMP imp = class_getMethodImplementation(lookup, sel);
    fprintf(stderr, "[objc] %c[%s %s]%s%s\n", class_isMetaClass(object_getClass(self)) ? '+' : '-',
            class_getName(lookup), sel_getName(sel), how, guest_imp((uint64_t)imp) ? " (guest)" : "");
    if (g_log_objc < 2) return;
    // A64RUN_LOG_OBJC=2: also the first two arguments that are NSStrings (heap or tagged)
    static Class nsstring; if (!nsstring) nsstring = objc_getClass("NSString");
    Method m = class_getInstanceMethod(lookup, sel);
    for (int i = 2; i < 4 && m; i++) {
        uint64_t v = c->x[i];
        char t[8]; method_getArgumentType(m, (unsigned)i, t, sizeof t);
        if (t[0] != '@' || !v) continue;      // only arguments the method declares as objects
        int obj = (v >> 63) ? 1 : (v > 0x100000 && !(v & 15) && malloc_size((void *)v) > 0);
        if (!obj) continue;
        Class k = object_getClass((id)v);
        if (!k || !class_respondsToSelector(k, sel_registerName("isKindOfClass:"))) continue;
        if (!((BOOL (*)(id, SEL, Class))objc_msgSend)((id)v, sel_registerName("isKindOfClass:"), nsstring)) continue;
        const char *u = ((const char *(*)(id, SEL))objc_msgSend)((id)v, sel_registerName("UTF8String"));
        if (u) fprintf(stderr, "[objc]    arg%d: \"%.400s\"%s\n", i - 2, u, strlen(u) > 400 ? "..." : "");
    }
}
static void h_objc_msgSend(CPU *c) {
    id self = (id)c->x[0]; SEL sel = (SEL)c->x[1];
    if (__builtin_expect(g_log_objc != 0, 0)) {
        if (g_log_objc < 0) { const char *e = getenv("A64RUN_LOG_OBJC"); g_log_objc = e && *e && strcmp(e, "0") ? (atoi(e) > 1 ? 2 : 1) : 0; }
        if (g_log_objc && self) log_send(c, self, sel, object_getClass(self), "");
    }
    if (!self) { zero_ret(c); return; }
    send_common_ex(c, self, sel, object_getClass(self), (void *)objc_msgSend, (void *)objc_msgSend_stret, 1);
}

struct gsuper { id receiver; Class cls; };
static void h_objc_msgSendSuper2(CPU *c) { // cls = current class; lookup starts at its superclass
    struct gsuper *s = (struct gsuper *)c->x[0];
    for (int i = 2; i < 8; i++) c->x[i] = bridge_prepare_arg(c, c->x[i]);
    Class lookup = class_getSuperclass(s->cls);
    IMP imp = class_getMethodImplementation(lookup, (SEL)c->x[1]);
    uint64_t g = guest_imp((uint64_t)imp);
    if (g) { c->x[0] = (uint64_t)s->receiver; c->pc = g; return; }
    send_common(c, s->receiver, (SEL)c->x[1], lookup, (void *)objc_msgSendSuper2, (void *)objc_msgSendSuper2_stret);
}
static void h_objc_msgSendSuper(CPU *c) { // cls = superclass itself
    struct gsuper *s = (struct gsuper *)c->x[0];
    for (int i = 2; i < 8; i++) c->x[i] = bridge_prepare_arg(c, c->x[i]);
    IMP imp = class_getMethodImplementation(s->cls, (SEL)c->x[1]);
    uint64_t g = guest_imp((uint64_t)imp);
    if (g) { c->x[0] = (uint64_t)s->receiver; c->pc = g; return; }
    Sig *sg = method_ent(s->cls, (SEL)c->x[1])->sig;
    if (sg) { abi_call_host(c, (uint64_t)(abi_sig_ret_in_memory(sg) ? (void *)objc_msgSendSuper_stret : (void *)objc_msgSendSuper), sg, -1); return; }
    HostCtx ctx; memset(&ctx, 0, sizeof ctx);
    for (int i = 0; i < 6; i++) ctx.i[i] = c->x[i];
    ctx.stk[0] = c->x[6]; ctx.stk[1] = c->x[7]; ctx.nstk = 2;
    for (int i = 0; i < 8; i++) ctx.f[i] = c->vr[i].d[0];
    a64_hostcall_safe((void *)objc_msgSendSuper, &ctx);
    c->x[0] = ctx.rax; c->x[1] = ctx.rdx; memset(&c->vr[0], 0, 16); c->vr[0].d[0] = ctx.xmm0; memset(&c->vr[1], 0, 16); c->vr[1].d[0] = ctx.xmm1;
}

// C variadic Foundation/CoreFoundation functions -> their va_list versions
static void h_NSLog(CPU *c) { x86_va va; void (*f)(id, x86_va *) = dlsym(RTLD_DEFAULT, "NSLogv"); f((id)c->x[0], make_va(&va, c->sp)); }
static void h_NSLogv(CPU *c) { x86_va va; void (*f)(id, x86_va *) = dlsym(RTLD_DEFAULT, "NSLogv"); f((id)c->x[0], make_va(&va, c->x[1])); }
static void h_CFStringCreateWithFormat(CPU *c) { x86_va va; c->x[0] = (uint64_t)CFStringCreateWithFormatAndArguments((CFAllocatorRef)c->x[0], (CFDictionaryRef)c->x[1], (CFStringRef)c->x[2], (void *)make_va(&va, c->sp)); }
static void h_CFStringCreateWithFormatAndArguments(CPU *c) { x86_va va; c->x[0] = (uint64_t)CFStringCreateWithFormatAndArguments((CFAllocatorRef)c->x[0], (CFDictionaryRef)c->x[1], (CFStringRef)c->x[2], (void *)make_va(&va, c->x[3])); }
static void h_CFStringAppendFormat(CPU *c) { x86_va va; CFStringAppendFormatAndArguments((CFMutableStringRef)c->x[0], (CFDictionaryRef)c->x[1], (CFStringRef)c->x[2], (void *)make_va(&va, c->sp)); }
static void h_CFStringAppendFormatAndArguments(CPU *c) { x86_va va; CFStringAppendFormatAndArguments((CFMutableStringRef)c->x[0], (CFDictionaryRef)c->x[1], (CFStringRef)c->x[2], (void *)make_va(&va, c->x[3])); }
// methods taking a va_list from the guest: initWithFormat:arguments: etc. are handled by
// wrapping the guest va_list in send_common? They arrive as plain pointers; fix the common ones:
static void h_objc_msgSend_va_fix(CPU *c) { (void)c; }

// NSProcessInfo read a64run's own arguments at start-up: give it the guest's.
static id g_guest_args;
static id guest_arguments(id self, SEL cmd) { (void)self; (void)cmd; return g_guest_args; }
void objc_set_process_arguments(char **argv, int argc) {
    Class pic = objc_getClass("NSProcessInfo"), strc = objc_getClass("NSString"), arrc = objc_getClass("NSMutableArray");
    if (!pic || !strc || !arrc) return;
    id (*send0)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
    id (*send1)(id, SEL, id) = (id (*)(id, SEL, id))objc_msgSend;
    id (*sendc)(id, SEL, const char *) = (id (*)(id, SEL, const char *))objc_msgSend;
    BOOL (*resp)(id, SEL, SEL) = (BOOL (*)(id, SEL, SEL))objc_msgSend;
    id pool = send0(send0((id)objc_getClass("NSAutoreleasePool"), sel_registerName("alloc")), sel_registerName("init"));
    id pi = send0((id)pic, sel_registerName("processInfo"));
    id arr = send0((id)arrc, sel_registerName("array"));
    for (int i = 0; i < argc; i++) {
        id s = sendc((id)strc, sel_registerName("stringWithUTF8String:"), argv[i]);
        if (s) send1(arr, sel_registerName("addObject:"), s);
    }
    // no setter on current Foundation: answer -arguments for the process-info object's class
    g_guest_args = send0(arr, sel_registerName("copy"));
    class_replaceMethod(object_getClass(pi), sel_registerName("arguments"), (IMP)guest_arguments, "@@:");
    const char *base = strrchr(argv[0], '/');
    id name = sendc((id)strc, sel_registerName("stringWithUTF8String:"), base ? base + 1 : argv[0]);
    if (name && resp(pi, sel_registerName("respondsToSelector:"), sel_registerName("setProcessName:")))
        send1(pi, sel_registerName("setProcessName:"), name);
    send0(pool, sel_registerName("drain"));
}

void objc_bridge_register(void (*reg)(const char *name, void (*fn)(CPU *))) {
    reg("objc_msgSend", h_objc_msgSend);
    reg("objc_msgSendSuper2", h_objc_msgSendSuper2);
    reg("objc_msgSendSuper", h_objc_msgSendSuper);
    reg("NSLog", h_NSLog); reg("NSLogv", h_NSLogv);
    reg("CFStringCreateWithFormat", h_CFStringCreateWithFormat);
    reg("CFStringCreateWithFormatAndArguments", h_CFStringCreateWithFormatAndArguments);
    reg("CFStringAppendFormat", h_CFStringAppendFormat);
    reg("CFStringAppendFormatAndArguments", h_CFStringAppendFormatAndArguments);
    (void)h_objc_msgSend_va_fix;
    exc_register(reg);
}
