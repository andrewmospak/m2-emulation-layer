// Mach-O loader for arm64 images: fat slices, segment mapping, chained fixups
// and classic dyld-info rebase/bind opcodes.
#include "a64.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <dlfcn.h>
#include <mach-o/loader.h>
#include <mach-o/fat.h>
#include <libkern/OSByteOrder.h>
#include <limits.h>
#include <mach-o/nlist.h>

Image *g_images[A64_MAX_IMAGES];
int g_nimages;
uint64_t g_code_lo = 1, g_code_hi = 0;

#ifndef LC_DYLD_CHAINED_FIXUPS
#define LC_DYLD_CHAINED_FIXUPS 0x80000034
#endif

static void die(const char *fmt, const char *a) { fprintf(stderr, "a64run: "); fprintf(stderr, fmt, a); fprintf(stderr, "\n"); exit(127); }

Image *image_for_code(uint64_t a) {
    for (int i = 0; i < g_nimages; i++) {
        Image *im = g_images[i];
        if (a >= im->text_lo && a < im->text_hi) return im;
    }
    return NULL;
}
int is_guest_code(uint64_t a) { return image_for_code(a) != NULL; }

int is_guest_text(uint64_t a) {
    for (int i = 0; i < g_nimages; i++) {
        Image *im = g_images[i];
        if (a < im->text_lo || a >= im->text_hi) continue;
        for (int k = 0; k < im->ncode; k++)
            if (a >= im->code[k].lo && a < im->code[k].hi) return 1;
    }
    return 0;
}

// Guest code mapped a second time: vm_remap of a guest text range (.NET NativeAOT builds its
// thunk pools from a template in its __text this way). The copy runs as guest code too, so it
// gets an Image of its own: the remapped range, with the source's code sections moved along.
// It has no symbols, exports or unwind tables.
static pthread_mutex_t alias_lock = PTHREAD_MUTEX_INITIALIZER;
void macho_add_code_alias(uint64_t dst, uint64_t src, uint64_t size) {
    Image *im = image_for_code(src);
    if (!im || !size) return;
    pthread_mutex_lock(&alias_lock);
    for (int i = 0; i < g_nimages; i++)   // a range seen before (remapped again at the same place)
        if (g_images[i]->alias_of && g_images[i]->text_lo == dst && g_images[i]->text_hi == dst + size) { pthread_mutex_unlock(&alias_lock); return; }
    if (g_nimages >= A64_MAX_IMAGES) { pthread_mutex_unlock(&alias_lock); fprintf(stderr, "a64run: too many remapped guest code ranges\n"); return; }
    Image *a = calloc(1, sizeof *a);
    snprintf(a->path, sizeof a->path, "%s", im->path);
    a->alias_of = im;
    a->map = (uint8_t *)dst; a->maplen = size;
    a->header = dst; a->slide = im->slide + (dst - src);
    a->text_lo = dst; a->text_hi = dst + size;
    for (int k = 0; k < im->ncode; k++) {
        uint64_t lo = im->code[k].lo > src ? im->code[k].lo : src;
        uint64_t hi = im->code[k].hi < src + size ? im->code[k].hi : src + size;
        if (lo < hi && a->ncode < 32) a->code[a->ncode++] = (Range){ lo - src + dst, hi - src + dst };
    }
    g_images[g_nimages] = a;
    __atomic_store_n(&g_nimages, g_nimages + 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&alias_lock);
    if (g_log_calls) fprintf(stderr, "a64run: guest code of %s remapped at 0x%llx-0x%llx\n", im->path, (unsigned long long)dst, (unsigned long long)(dst + size));
}

Image *image_for_addr(uint64_t a) {
    for (int i = 0; i < g_nimages; i++) {
        Image *im = g_images[i];
        if (a >= (uint64_t)im->map && a < (uint64_t)im->map + im->maplen) return im;
    }
    return NULL;
}

static uint64_t uleb(const uint8_t **p) {
    uint64_t r = 0; int s = 0; uint8_t b;
    do { b = *(*p)++; r |= (uint64_t)(b & 0x7f) << s; s += 7; } while (b & 0x80);
    return r;
}
static int64_t sleb(const uint8_t **p) {
    int64_t r = 0; int s = 0; uint8_t b;
    do { b = *(*p)++; r |= (int64_t)(b & 0x7f) << s; s += 7; } while (b & 0x80);
    if (s < 64 && (b & 0x40)) r |= -((int64_t)1 << s);
    return r;
}

// ---------------------------------------------------------------- exports & symbol resolution
static Image *find_loaded(const char *real) {
    for (int i = 0; i < g_nimages; i++) if (!strcmp(g_images[i]->path, real)) return g_images[i];
    return NULL;
}

// Look a symbol up in an image's export trie. Returns 1 if found.
static int trie_lookup(Image *im, const char *sym, uint64_t *out, int depth) {
    if (!im->trie || !im->trie_size || depth > 8) return 0;
    const uint8_t *start = im->trie, *end = im->trie + im->trie_size, *p = start;
    const char *s = sym;
    for (;;) {
        if (p >= end) return 0;
        uint64_t term = uleb(&p);
        if (*s == 0 && term) {
            uint64_t flags = uleb(&p);
            if (flags & 0x08) { // re-export
                uint64_t ord = uleb(&p);
                const char *iname = (const char *)p;
                if (!*iname) iname = sym;
                if (ord >= 1 && ord <= (uint64_t)im->ndylibs && im->dylib_images[ord - 1])
                    return trie_lookup(im->dylib_images[ord - 1], iname, out, depth + 1);
                if (ord >= 1 && ord <= (uint64_t)im->ndylibs) { *out = bridge_resolve(iname, im->dylib_names[ord - 1], 1); return *out != 0; }
                return 0;
            }
            uint64_t off = uleb(&p); // for stub+resolver this is the stub
            if ((flags & 3) == 2) *out = off;               // absolute
            else *out = im->header + off;
            return 1;
        }
        p += term;
        uint8_t nchild = *p++;
        const uint8_t *next = NULL;
        for (uint8_t i = 0; i < nchild; i++) {
            const char *edge = (const char *)p; size_t el = strlen(edge);
            p += el + 1;
            uint64_t child = uleb(&p);
            if (!next && !strncmp(s, edge, el)) { next = start + child; s += el; }
        }
        if (!next) return 0;
        p = next;
    }
}

static int guest_lookup_all(const char *sym, uint64_t *out) {
    for (int i = 0; i < g_nimages; i++) if (trie_lookup(g_images[i], sym, out, 0)) return 1;
    return 0;
}
uint64_t guest_symbol(const char *sym) { uint64_t a; return guest_lookup_all(sym, &a) ? a : 0; }
uint64_t guest_symbol_global(const char *sym) {
    uint64_t a;
    for (int i = 0; i < g_nimages; i++) if (!g_images[i]->local && trie_lookup(g_images[i], sym, &a, 0)) return a;
    return 0;
}

static uint64_t resolve(Image *im, const char *sym, int64_t ord, int weak) {
    uint64_t a;
    if (ord == 0 && trie_lookup(im, sym, &a, 0)) return a;                    // self
    if (ord == -1 && trie_lookup(g_images[0], sym, &a, 0)) return a;          // main executable
    if (ord >= 1 && ord <= im->ndylibs && im->dylib_images[ord - 1] && trie_lookup(im->dylib_images[ord - 1], sym, &a, 0)) return a;
    // Anything a guest (arm64) library provides wins over the native one: this keeps
    // C++ runtime and unwinder symbols inside the arm64 world, and coalesces weak defs.
    if (guest_lookup_all(sym, &a)) return a;
    const char *lib = (ord >= 1 && ord <= im->ndylibs) ? im->dylib_names[ord - 1] : NULL;
    return bridge_resolve(sym, lib, weak || ord == -3);
}

// ---------------------------------------------------------------- chained fixups
struct cf_header { uint32_t fixups_version, starts_offset, imports_offset, symbols_offset, imports_count, imports_format, symbols_format; };
struct cf_starts_seg { uint32_t size; uint16_t page_size, pointer_format; uint64_t segment_offset; uint32_t max_valid_pointer; uint16_t page_count; uint16_t page_start[]; };

static void do_chained(Image *im, const uint8_t *data) {
    const struct cf_header *h = (const void *)data;
    uint64_t *targets = calloc(h->imports_count + 1, sizeof(uint64_t));
    int64_t *addends = calloc(h->imports_count + 1, sizeof(int64_t));
    const char *syms = (const char *)data + h->symbols_offset;
    const uint8_t *imp = data + h->imports_offset;
    for (uint32_t i = 0; i < h->imports_count; i++) {
        int64_t ord = 0; int weak = 0; uint32_t name_off = 0; int64_t addend = 0;
        if (h->imports_format == 1 || h->imports_format == 2) {
            uint32_t v = ((const uint32_t *)imp)[h->imports_format == 1 ? i : i * 2];
            ord = (int8_t)(v & 0xff); weak = (v >> 8) & 1; name_off = v >> 9;
            if (h->imports_format == 2) addend = ((const int32_t *)imp)[i * 2 + 1];
        } else if (h->imports_format == 3) {
            uint64_t v = ((const uint64_t *)imp)[i * 2];
            ord = (int16_t)(v & 0xffff); weak = (v >> 16) & 1; name_off = (uint32_t)(v >> 32);
            addend = ((const int64_t *)imp)[i * 2 + 1];
        } else die("unsupported chained import format %s", "");
        targets[i] = resolve(im, syms + name_off, ord, weak);
        addends[i] = addend;
    }
    const uint8_t *starts = data + h->starts_offset;
    uint32_t seg_count = *(const uint32_t *)starts;
    for (uint32_t s = 0; s < seg_count; s++) {
        uint32_t off = ((const uint32_t *)(starts + 4))[s];
        if (!off) continue;
        const struct cf_starts_seg *ss = (const void *)(starts + off);
        int fmt = ss->pointer_format;
        if (fmt != 2 && fmt != 6) {
            char b[64]; snprintf(b, sizeof b, "%d", fmt);
            die("unsupported chained pointer format %s (arm64e binaries are not supported)", b);
        }
        for (int pg = 0; pg < ss->page_count; pg++) {
            uint16_t start = ss->page_start[pg];
            if (start == 0xFFFF) continue;
            uint8_t *loc = (uint8_t *)(im->header + ss->segment_offset + (uint64_t)pg * ss->page_size + start);
            for (;;) {
                uint64_t raw; memcpy(&raw, loc, 8);
                uint64_t next = (raw >> 51) & 0xfff;
                uint64_t val;
                if (raw >> 63) { // bind
                    uint32_t ordinal = raw & 0xffffff;
                    int64_t add = (int64_t)((raw >> 24) & 0xff);
                    val = targets[ordinal] ? targets[ordinal] + add + addends[ordinal] : 0;
                } else {
                    uint64_t target = raw & 0xFFFFFFFFFull;
                    uint64_t high8 = (raw >> 36) & 0xff;
                    if (fmt == 2) val = target + im->slide; else val = im->header + target;
                    val |= high8 << 56;
                }
                memcpy(loc, &val, 8);
                if (!next) break;
                loc += next * 4;
            }
        }
    }
    free(targets); free(addends);
}

// ---------------------------------------------------------------- dyld info opcodes
static void do_rebase(Image *im, uint64_t *segaddr, const uint8_t *p, const uint8_t *end) {
    uint64_t addr = 0;
    while (p < end) {
        uint8_t b = *p++, op = b & 0xF0, imm = b & 0x0F;
        switch (op) {
        case 0x00: return;
        case 0x10: break;
        case 0x20: addr = segaddr[imm] + uleb(&p); break;
        case 0x30: addr += uleb(&p); break;
        case 0x40: addr += imm * 8; break;
        case 0x50: for (int i = 0; i < imm; i++) { *(uint64_t *)addr += im->slide; addr += 8; } break;
        case 0x60: { uint64_t n = uleb(&p); for (uint64_t i = 0; i < n; i++) { *(uint64_t *)addr += im->slide; addr += 8; } break; }
        case 0x70: *(uint64_t *)addr += im->slide; addr += 8 + uleb(&p); break;
        case 0x80: { uint64_t n = uleb(&p), skip = uleb(&p); for (uint64_t i = 0; i < n; i++) { *(uint64_t *)addr += im->slide; addr += 8 + skip; } break; }
        default: die("bad rebase opcode%s", "");
        }
    }
}

static void do_bind(Image *im, uint64_t *segaddr, const uint8_t *p, const uint8_t *end, int lazy) {
    uint64_t addr = 0; int64_t ord = 0, addend = 0; const char *sym = ""; int weak = 0;
    while (p < end) {
        uint8_t b = *p++, op = b & 0xF0, imm = b & 0x0F;
        switch (op) {
        case 0x00: if (!lazy) return; break;
        case 0x10: ord = imm; break;
        case 0x20: ord = (int64_t)uleb(&p); break;
        case 0x30: ord = imm ? (int8_t)(0xF0 | imm) : 0; break;
        case 0x40: sym = (const char *)p; weak = imm & 1; p += strlen(sym) + 1; break;
        case 0x50: break;
        case 0x60: addend = sleb(&p); break;
        case 0x70: addr = segaddr[imm] + uleb(&p); break;
        case 0x80: addr += uleb(&p); break;
        case 0x90: { uint64_t t = resolve(im, sym, ord, weak); *(uint64_t *)addr = t ? t + addend : 0; addr += 8; break; }
        case 0xA0: { uint64_t t = resolve(im, sym, ord, weak); *(uint64_t *)addr = t ? t + addend : 0; addr += 8 + uleb(&p); break; }
        case 0xB0: { uint64_t t = resolve(im, sym, ord, weak); *(uint64_t *)addr = t ? t + addend : 0; addr += 8 + imm * 8; break; }
        case 0xC0: { uint64_t n = uleb(&p), skip = uleb(&p); uint64_t t = resolve(im, sym, ord, weak);
                     for (uint64_t i = 0; i < n; i++) { *(uint64_t *)addr = t ? t + addend : 0; addr += 8 + skip; } break; }
        default: die("unsupported bind opcode%s", "");
        }
    }
}

// ---------------------------------------------------------------- symbol table
// Defined symbols (local ones too), sorted by address: tells native->guest calls
// whether the target is a Swift function (swiftcc) or a C/ObjC one.
static int cmp_sym(const void *a, const void *b) {
    const struct { uint64_t a; const char *n; } *x = a, *y = b;
    return x->a < y->a ? -1 : x->a > y->a;
}
static int cmp_u64(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
static void load_symbols(Image *im, const uint8_t *m, const struct symtab_command *st) {
    const struct nlist_64 *nl = (const void *)(m + st->symoff);
    const char *strs = (const char *)m + st->stroff;
    struct { uint64_t a; const char *n; } *tmp = malloc(sizeof *tmp * (st->nsyms + 1));
    int n = 0;
    for (uint32_t i = 0; i < st->nsyms; i++) {
        if (nl[i].n_type & N_STAB) continue;
        if ((nl[i].n_type & N_TYPE) != N_SECT) continue;
        const char *name = strs + nl[i].n_un.n_strx;
        if (!name[0] || !strncmp(name, "ltmp", 4) || !strncmp(name, "l_", 2) || !strncmp(name, "L", 1)) continue;
        tmp[n].a = nl[i].n_value + im->slide; tmp[n].n = name; n++;
    }
    qsort(tmp, n, sizeof *tmp, cmp_sym);
    im->sym_addr = malloc(sizeof(uint64_t) * (n + 1)); im->sym_name = malloc(sizeof(char *) * (n + 1));
    for (int i = 0; i < n; i++) { im->sym_addr[i] = tmp[i].a; im->sym_name[i] = tmp[i].n; }
    im->nsyms = n;
    // Async function pointers (<name>Tu: a relative pointer to the function and its
    // context size). Native code only reaches a guest async function through one,
    // so their targets are the functions that use the swifttailcc convention.
    int na = 0;
    for (int i = 0; i < n; i++) {
        const char *s = tmp[i].n; size_t l = strlen(s);
        if (l > 5 && !strncmp(s, "_$s", 3) && !strcmp(s + l - 2, "Tu")) tmp[na++].a = tmp[i].a;
    }
    im->async_fn = malloc(sizeof(uint64_t) * (na + 1)); im->nasync = 0;
    for (int i = 0; i < na; i++) {
        uint64_t afp = tmp[i].a;
        uint64_t f = afp + (int64_t)*(const int32_t *)afp;
        if (f >= im->text_lo && f < im->text_hi) im->async_fn[im->nasync++] = f;
    }
    qsort(im->async_fn, im->nasync, sizeof(uint64_t), cmp_u64);
    free(tmp);
}
int guest_fn_is_async(uint64_t g) {
    Image *im = image_for_addr(g);
    if (!im || !im->nasync) return 0;
    int lo = 0, hi = im->nasync - 1;
    while (lo <= hi) { int mid = (lo + hi) / 2; if (im->async_fn[mid] == g) return 1; if (im->async_fn[mid] < g) lo = mid + 1; else hi = mid - 1; }
    return 0;
}

const char *guest_symbol_at(uint64_t a, uint64_t *start) {
    Image *im = image_for_addr(a);
    if (!im || !im->nsyms) return NULL;
    int lo = 0, hi = im->nsyms - 1, best = -1;
    while (lo <= hi) { int mid = (lo + hi) / 2; if (im->sym_addr[mid] <= a) { best = mid; lo = mid + 1; } else hi = mid - 1; }
    if (best < 0) return NULL;
    if (start) *start = im->sym_addr[best];
    return im->sym_name[best];
}

// ---------------------------------------------------------------- Swift metadata
// dyld tells the native Swift runtime about every image it loads; it never sees
// guest images, so hand their protocol, conformance and type records over directly.
static Range sect_range(Image *im, const char *seg, const char *sect) {
    const struct mach_header_64 *mh = (const void *)im->header;
    const uint8_t *lc = (const uint8_t *)(mh + 1);
    for (uint32_t i = 0; i < mh->ncmds; i++, lc += ((const struct load_command *)lc)->cmdsize) {
        if (((const struct load_command *)lc)->cmd != LC_SEGMENT_64) continue;
        const struct segment_command_64 *sg = (const void *)lc;
        if (strncmp(sg->segname, seg, 16)) continue;
        const struct section_64 *sc = (const void *)(sg + 1);
        for (uint32_t k = 0; k < sg->nsects; k++, sc++)
            if (!strncmp(sc->sectname, sect, 16)) return (Range){ sc->addr + im->slide, sc->addr + im->slide + sc->size };
    }
    return (Range){ 0, 0 };
}
// Native Swift code calls into guest types mostly through protocol witness
// tables and value witness tables. Point their entries at native stubs, so these
// calls avoid the fault path (bridge_fault), which costs a signal each time.
static int is_witness_fn(const char *n) {
    size_t l = strlen(n);
    if (!strncmp(n, "___swift_memcpy", 15) || !strncmp(n, "___swift_noop", 13)) return 1;
    if (strncmp(n, "_$s", 3) || l < 6) return 0;
    if (!strcmp(n + l - 2, "TW")) return 1;                           // protocol witness thunk
    const char *t = n + l - 4;                                         // value witness: <type>[VOC]w??
#define ALPHA(ch) (((ch) >= 'a' && (ch) <= 'z') || ((ch) >= 'A' && (ch) <= 'Z'))
    return (t[0] == 'V' || t[0] == 'O' || t[0] == 'C') && t[1] == 'w' && ALPHA(t[2]) && ALPHA(t[3]);
#undef ALPHA
}
static void stub_witnesses(Image *im) {
    const struct mach_header_64 *mh = (const void *)im->header;
    const uint8_t *lc = (const uint8_t *)(mh + 1);
    int n = 0;
    for (uint32_t i = 0; i < mh->ncmds; i++, lc += ((const struct load_command *)lc)->cmdsize) {
        if (((const struct load_command *)lc)->cmd != LC_SEGMENT_64) continue;
        const struct segment_command_64 *sg = (const void *)lc;
        if (strncmp(sg->segname, "__DATA", 6) && strncmp(sg->segname, "__AUTH", 6)) continue;
        uint64_t *w = (uint64_t *)(sg->vmaddr + im->slide);
        for (uint64_t k = 0; k < sg->vmsize / 8; k++) {
            uint64_t v = w[k], start;
            if (v < im->text_lo || v >= im->text_hi || !is_guest_text(v)) continue;
            const char *name = guest_symbol_at(v, &start);
            if (name && start == v && is_witness_fn(name)) { w[k] = bridge_any_stub(v); n++; }
        }
    }
    if (g_log_calls) fprintf(stderr, "a64run: %d witness entries of %s get native stubs\n", n, im->path);
}

// Conformances to resilient protocols (all of the standard library's) have no
// static witness table: the runtime builds one from the conformance descriptor's
// "resilient witnesses", relative pointers in __TEXT. Repoint those at native stubs
// when one is within reach of a 32-bit offset.
static int rel_to_stub(int32_t *field) {
    uint64_t target = (uint64_t)field + (int64_t)*field;
    if (!is_guest_text(target)) return 0;
    uint64_t stub = bridge_any_stub(target);
    int64_t d = (int64_t)(stub - (uint64_t)field);
    if (stub == target || d != (int32_t)d) return 0;
    *field = (int32_t)d;
    return 1;
}
static int stub_resilient_witnesses(Image *im) {
    Range r = sect_range(im, "__TEXT", "__swift5_proto");
    int n = 0;
    for (uint64_t a = r.lo; a + 4 <= r.hi; a += 4) {
        const uint8_t *d = (const uint8_t *)(a + (int64_t)*(int32_t *)a);   // ProtocolConformanceDescriptor
        uint32_t flags = *(const uint32_t *)(d + 12);
        if (!(flags & (1u << 16))) continue;                                   // HasResilientWitnesses
        if (flags >> 24) continue;                                             // conditional pack shapes: layout not handled
        uint64_t off = 16;
        if (flags & (1u << 6)) off += 4;                                       // retroactive context
        off += ((flags >> 8) & 0xff) * 12;                                     // conditional requirements
        uint32_t nw = *(const uint32_t *)(d + off); off += 4;
        for (uint32_t i = 0; i < nw; i++, off += 8) n += rel_to_stub((int32_t *)(d + off + 4));
    }
    return n;
}

void swift_register_image(Image *im) {
    if (!im->is_swift) return;
    stub_witnesses(im);
    int nr = stub_resilient_witnesses(im);
    if (g_log_calls) fprintf(stderr, "a64run: %d resilient witnesses of %s get native stubs\n", nr, im->path);
    static const struct { const char *sect, *fn; } regs[] = {
        { "__swift5_protos", "swift_registerProtocols" },
        { "__swift5_proto", "swift_registerProtocolConformances" },
        { "__swift5_types", "swift_registerTypeMetadataRecords" },
        { "__swift5_types2", "swift_registerTypeMetadataRecords" },
    };
    for (size_t i = 0; i < sizeof regs / sizeof *regs; i++) {
        Range r = sect_range(im, "__TEXT", regs[i].sect);
        if (!r.lo || r.hi <= r.lo) continue;
        void (*fn)(const void *, const void *) = (void (*)(const void *, const void *))dlsym(RTLD_DEFAULT, regs[i].fn);
        if (!fn) { if (g_log_calls) fprintf(stderr, "a64run: host Swift runtime has no %s\n", regs[i].fn); continue; }
        fn((const void *)r.lo, (const void *)r.hi);
    }
}

// ---------------------------------------------------------------- loader
static const uint8_t *pick_slice(const uint8_t *file, size_t len, size_t *slen) {
    uint32_t magic = *(const uint32_t *)file;
    if (magic == FAT_CIGAM || magic == FAT_CIGAM_64) {
        int is64 = magic == FAT_CIGAM_64;
        uint32_t n = OSSwapBigToHostInt32(((const struct fat_header *)file)->nfat_arch);
        const uint8_t *a = file + sizeof(struct fat_header);
        for (uint32_t i = 0; i < n; i++) {
            uint32_t cpu, sub; uint64_t off, sz;
            if (is64) { const struct fat_arch_64 *fa = (const void *)a; cpu = OSSwapBigToHostInt32(fa->cputype); sub = OSSwapBigToHostInt32(fa->cpusubtype);
                        off = OSSwapBigToHostInt64(fa->offset); sz = OSSwapBigToHostInt64(fa->size); a += sizeof *fa; }
            else { const struct fat_arch *fa = (const void *)a; cpu = OSSwapBigToHostInt32(fa->cputype); sub = OSSwapBigToHostInt32(fa->cpusubtype);
                   off = OSSwapBigToHostInt32(fa->offset); sz = OSSwapBigToHostInt32(fa->size); a += sizeof *fa; }
            if (cpu == CPU_TYPE_ARM64 && (sub & 0xff) != 2 && off + sz <= len) { *slen = sz; return file + off; }
        }
        die("%s: no arm64 slice in universal binary", "");
    }
    *slen = len;
    return file;
}

char g_runtime_dir[1024];

static int file_exists(const char *p) { struct stat st; return stat(p, &st) == 0 && S_ISREG(st.st_mode); }

static int is_arm64_macho(const char *path) {
    int fd = open(path, O_RDONLY); if (fd < 0) return 0;
    uint8_t hdr[4096]; ssize_t n = read(fd, hdr, sizeof hdr); close(fd);
    if (n < 32) return 0;
    uint32_t magic = *(uint32_t *)hdr;
    if (magic == MH_MAGIC_64) return ((struct mach_header_64 *)hdr)->cputype == CPU_TYPE_ARM64;
    if (magic == FAT_CIGAM || magic == FAT_CIGAM_64) {
        uint32_t cnt = OSSwapBigToHostInt32(((struct fat_header *)hdr)->nfat_arch);
        size_t step = magic == FAT_CIGAM_64 ? sizeof(struct fat_arch_64) : sizeof(struct fat_arch);
        for (uint32_t i = 0; i < cnt && 8 + (i + 1) * step <= (size_t)n; i++) {
            uint32_t cpu = OSSwapBigToHostInt32(*(uint32_t *)(hdr + 8 + i * step));
            if (cpu == CPU_TYPE_ARM64) return 1;
        }
    }
    return 0;
}

static void dir_of(const char *path, char *out, size_t n) {
    snprintf(out, n, "%s", path);
    char *sl = strrchr(out, '/'); if (sl) *sl = 0; else snprintf(out, n, ".");
}

// Map an install name to an arm64 file that should run as guest code, or NULL.
static const char *find_guest_dylib(const char *name, Image *loader, char *out, size_t n) {
    const char *base = strrchr(name, '/'); base = base ? base + 1 : name;
    // The system C++ runtime is replaced by our arm64 build (x86_64 libc++ has a different ABI).
    static const struct { const char *sys, *ours; } redirect[] = {
        {"/usr/lib/libc++.1.dylib", "libc++.1.dylib"}, {"/usr/lib/libc++abi.dylib", "libc++abi.1.dylib"},
        {"/usr/lib/libunwind.dylib", "libunwind.1.dylib"},
    };
    for (size_t i = 0; i < sizeof redirect / sizeof *redirect; i++)
        if (!strcmp(name, redirect[i].sys)) {
            if (g_runtime_dir[0]) {
                snprintf(out, n, "%s/%s", g_runtime_dir, redirect[i].ours);
                if (file_exists(out)) return out;
            }
            // The host's x86_64 libc++ would be used instead: its std::string and container layouts
            // differ from Apple arm64's, so C++ code runs but can compute wrong results.
            static int warned;
            if (!warned++)
                fprintf(stderr, "a64run: warning: the arm64 C++ runtime (%s) was not found%s%s; C++ library calls will "
                        "use the host's libc++ and may give wrong results (set A64RUN_RUNTIME to its directory)\n",
                        redirect[i].ours, g_runtime_dir[0] ? " in " : "", g_runtime_dir);
            return NULL;
        }
    char cand[2048];
    if (!strncmp(name, "@rpath/", 7)) {
        Image *chain[2] = { loader, g_nimages ? g_images[0] : NULL };
        for (int k = 0; k < 2; k++) {
            Image *im = chain[k]; if (!im) continue;
            for (int r = 0; r < im->nrpaths; r++) {
                const char *rp = im->rpaths[r]; char expanded[1024], d[1024];
                if (!strncmp(rp, "@executable_path", 16)) { dir_of(g_images[0]->path, d, sizeof d); snprintf(expanded, sizeof expanded, "%s%s", d, rp + 16); }
                else if (!strncmp(rp, "@loader_path", 12)) { dir_of(im->path, d, sizeof d); snprintf(expanded, sizeof expanded, "%s%s", d, rp + 12); }
                else snprintf(expanded, sizeof expanded, "%s", rp);
                snprintf(cand, sizeof cand, "%s/%s", expanded, name + 7);
                if (file_exists(cand) && is_arm64_macho(cand)) { snprintf(out, n, "%s", cand); return out; }
            }
        }
        if (g_runtime_dir[0]) { snprintf(cand, sizeof cand, "%s/%s", g_runtime_dir, name + 7); if (file_exists(cand)) { snprintf(out, n, "%s", cand); return out; } }
        return NULL;
    }
    char d[1024];
    if (!strncmp(name, "@executable_path", 16)) { dir_of(g_images[0]->path, d, sizeof d); snprintf(cand, sizeof cand, "%s%s", d, name + 16); }
    else if (!strncmp(name, "@loader_path", 12)) { dir_of(loader->path, d, sizeof d); snprintf(cand, sizeof cand, "%s%s", d, name + 12); }
    else if (!strncmp(name, "/System/", 8) || !strncmp(name, "/usr/lib/", 9)) return NULL; // OS libraries stay native
    else snprintf(cand, sizeof cand, "%s", name);
    (void)base;
    if (file_exists(cand) && is_arm64_macho(cand)) { snprintf(out, n, "%s", cand); return out; }
    return NULL;
}

static void add_init(Image *im, uint64_t fn) {
    if (im->ninits == im->cinits) {
        im->cinits = im->cinits ? im->cinits * 2 : 64;
        im->inits = realloc(im->inits, (size_t)im->cinits * sizeof *im->inits);
        if (!im->inits) { fprintf(stderr, "a64run: out of memory\n"); exit(1); }
    }
    im->inits[im->ninits++] = fn;
}

Image *macho_load(const char *path, Image *loader) {
    char real[PATH_MAX];
    if (!realpath(path, real)) die("cannot find %s", path);
    Image *existing = find_loaded(real);
    if (existing) return existing;

    int fd = open(real, O_RDONLY);
    if (fd < 0) die("cannot open %s", real);
    struct stat st; fstat(fd, &st);
    uint8_t *file = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file == MAP_FAILED) die("cannot map %s", real);
    size_t slen;
    const uint8_t *m = pick_slice(file, st.st_size, &slen);
    const struct mach_header_64 *mh = (const void *)m;
    if (mh->magic != MH_MAGIC_64) die("%s: not a 64-bit Mach-O file", real);
    if (mh->cputype != CPU_TYPE_ARM64) die("%s: not an arm64 binary", real);
    if ((mh->cpusubtype & 0xff) == 2) die("%s: arm64e (pointer-authenticated) binaries are not supported", real);

    Image *im = calloc(1, sizeof *im);
    snprintf(im->path, sizeof im->path, "%s", real);
    im->is_dylib = mh->filetype == MH_DYLIB;

    uint64_t lo = ~0ull, hi = 0;
    const uint8_t *lc = m + sizeof *mh;
    for (uint32_t i = 0; i < mh->ncmds; i++, lc += ((const struct load_command *)lc)->cmdsize) {
        const struct load_command *l = (const void *)lc;
        if (l->cmd == LC_SEGMENT_64) {
            const struct segment_command_64 *sg = (const void *)lc;
            if (!strcmp(sg->segname, "__PAGEZERO")) continue;
            if (sg->vmaddr < lo) lo = sg->vmaddr;
            if (sg->vmaddr + sg->vmsize > hi) hi = sg->vmaddr + sg->vmsize;
        }
    }
    im->maplen = hi - lo;
    im->map = mmap(NULL, im->maplen, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (im->map == MAP_FAILED) die("cannot reserve memory for %s", real);
    im->slide = (uint64_t)im->map - lo;

    uint64_t segaddr[64] = {0}; int nseg = 0;
    const struct linkedit_data_command *chained = NULL, *exports = NULL;
    const struct dyld_info_command *dinfo = NULL;
    const struct symtab_command *symtab = NULL;
    uint64_t entryoff = 0; int has_main = 0;
    int reexport_ord[256]; int nre = 0;

    lc = m + sizeof *mh;
    for (uint32_t i = 0; i < mh->ncmds; i++, lc += ((const struct load_command *)lc)->cmdsize) {
        const struct load_command *l = (const void *)lc;
        switch (l->cmd) {
        case LC_SEGMENT_64: {
            const struct segment_command_64 *sg = (const void *)lc;
            if (nseg < 64) segaddr[nseg++] = sg->vmaddr + im->slide;
            if (!strcmp(sg->segname, "__PAGEZERO")) break;
            if (sg->filesize) memcpy((void *)(sg->vmaddr + im->slide), m + sg->fileoff, sg->filesize);
            if (sg->fileoff == 0 && sg->filesize) im->header = sg->vmaddr + im->slide;
            if (!strcmp(sg->segname, "__TEXT")) { im->text_lo = sg->vmaddr + im->slide; im->text_hi = im->text_lo + sg->vmsize; }
            const struct section_64 *sec = (const void *)(sg + 1);
            for (uint32_t k = 0; k < sg->nsects; k++, sec++) {
                uint64_t a = sec->addr + im->slide;
                uint32_t type = sec->flags & SECTION_TYPE;
                if ((sec->flags & (S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS)) && im->ncode < 32)
                    im->code[im->ncode++] = (Range){ a, a + sec->size };
                if (type == S_THREAD_LOCAL_REGULAR) { if (!im->tlv_init) im->tlv_init = a; im->tlv_init_len += sec->size; im->tlv_total_len += sec->size; }
                if (type == S_THREAD_LOCAL_ZEROFILL) { if (!im->tlv_init) im->tlv_init = a; im->tlv_total_len += sec->size; }
                if (!strcmp(sec->sectname, "__eh_frame")) { im->eh_frame = a; im->eh_frame_len = sec->size; }
                if (!strcmp(sec->sectname, "__unwind_info")) { im->unwind_info = a; im->unwind_info_len = sec->size; }
                if (!strncmp(sec->sectname, "__swift5_", 9)) im->is_swift = 1;
            }
            break;
        }
        case LC_ID_DYLIB: {
            const struct dylib_command *dc = (const void *)lc;
            snprintf(im->install_name, sizeof im->install_name, "%s", (const char *)lc + dc->dylib.name.offset);
            break;
        }
        case LC_RPATH: {
            const struct rpath_command *rc = (const void *)lc;
            if (im->nrpaths < 32) im->rpaths[im->nrpaths++] = strdup((const char *)lc + rc->path.offset);
            break;
        }
        case LC_LOAD_DYLIB: case LC_LOAD_WEAK_DYLIB: case LC_REEXPORT_DYLIB: case LC_LAZY_LOAD_DYLIB: case LC_LOAD_UPWARD_DYLIB: {
            const struct dylib_command *dc = (const void *)lc;
            if (im->ndylibs < 256) {
                if (l->cmd == LC_REEXPORT_DYLIB && nre < 256) reexport_ord[nre++] = im->ndylibs;
                im->dylib_names[im->ndylibs++] = strdup((const char *)lc + dc->dylib.name.offset);
            }
            break;
        }
        case LC_DYLD_CHAINED_FIXUPS: chained = (const void *)lc; break;
        case 0x80000033: exports = (const void *)lc; break; // LC_DYLD_EXPORTS_TRIE
        case LC_DYLD_INFO: case LC_DYLD_INFO_ONLY: dinfo = (const void *)lc; break;
        case LC_MAIN: entryoff = ((const struct entry_point_command *)lc)->entryoff; has_main = 1; break;
        case LC_SYMTAB: symtab = (const void *)lc; break;
        }
    }
    (void)reexport_ord;
    if (!im->header) im->header = (uint64_t)im->map;
    if (symtab) load_symbols(im, m, symtab);
    if (has_main) im->entry = im->header + entryoff;
    if (exports) { im->trie = m + exports->dataoff; im->trie_size = exports->datasize; }
    else if (dinfo && dinfo->export_size) { im->trie = m + dinfo->export_off; im->trie_size = dinfo->export_size; }

    if (g_nimages >= A64_MAX_IMAGES) die("too many guest images loading %s", real);
    g_images[g_nimages++] = im;
    if (g_nimages == 1) { g_code_lo = im->text_lo; g_code_hi = im->text_hi; }
    if (g_log_calls) fprintf(stderr, "a64run: loaded guest image %s\n", real);

    // The guest always gets the arm64 unwinder, so Objective-C and C++ exceptions
    // can unwind through arm64 frames.
    if (!loader && g_runtime_dir[0]) {
        char up[PATH_MAX + 32]; snprintf(up, sizeof up, "%s/libunwind.1.dylib", g_runtime_dir);
        if (access(up, R_OK) == 0) macho_load(up, im);
    }

    // dependencies: arm64 libraries become guest images (unless a native build replaces them,
    // see hostlibs.c), everything else is native
    for (int d = 0; d < im->ndylibs; d++) {
        char gpath[2048];
        const char *gp = find_guest_dylib(im->dylib_names[d], im, gpath, sizeof gpath);
        // (a path naming no file is not replaced: a leaf name only, as dlopen's search would find)
        void *hh = (gp || !strchr(im->dylib_names[d], '/')) ? hostlib_open(gp, im->dylib_names[d], 0) : NULL;
        if (hh) {
            im->dylib_handles[d] = hh;
        } else if (gp) {
            im->dylib_images[d] = macho_load(gpath, im);
        } else {
            im->dylib_handles[d] = dlopen(im->dylib_names[d], RTLD_LAZY | RTLD_GLOBAL);
            if (!im->dylib_handles[d] && g_log_calls) fprintf(stderr, "a64run: note: host has no %s\n", im->dylib_names[d]);
        }
    }

    if (chained) do_chained(im, m + chained->dataoff);
    if (dinfo) {
        if (dinfo->rebase_size) do_rebase(im, segaddr, m + dinfo->rebase_off, m + dinfo->rebase_off + dinfo->rebase_size);
        if (dinfo->bind_size) do_bind(im, segaddr, m + dinfo->bind_off, m + dinfo->bind_off + dinfo->bind_size, 0);
        if (dinfo->weak_bind_size) { /* weak defs are coalesced by guest-first lookup */ }
        if (dinfo->lazy_bind_size) do_bind(im, segaddr, m + dinfo->lazy_bind_off, m + dinfo->lazy_bind_off + dinfo->lazy_bind_size, 1);
    }

    lc = m + sizeof *mh;
    for (uint32_t i = 0; i < mh->ncmds; i++, lc += ((const struct load_command *)lc)->cmdsize) {
        if (((const struct load_command *)lc)->cmd != LC_SEGMENT_64) continue;
        const struct segment_command_64 *sg = (const void *)lc;
        const struct section_64 *sec = (const void *)(sg + 1);
        for (uint32_t k = 0; k < sg->nsects; k++, sec++) {
            uint32_t type = sec->flags & SECTION_TYPE;
            uint64_t a = sec->addr + im->slide;
            if (type == S_MOD_INIT_FUNC_POINTERS)
                for (uint64_t o = 0; o < sec->size; o += 8) add_init(im, *(uint64_t *)(a + o));
            if (type == 0x16 /* S_INIT_FUNC_OFFSETS */)
                for (uint64_t o = 0; o < sec->size; o += 4) add_init(im, im->header + *(uint32_t *)(a + o));
        }
    }
    // the file mapping stays: the export trie points into it
    return im;
}

// ---------------------------------------------------------------- guest dlopen support
// The arm64 file a guest dlopen of `name` would load, or NULL (then it is a native library).
const char *macho_find_guest_file(const char *name, Image *loader, char *out, size_t n) {
    if (!loader && g_nimages) loader = g_images[0];
    if (!loader) return NULL;
    return find_guest_dylib(name, loader, out, n);
}
int macho_is_arm64_file(const char *path) { return file_exists(path) && is_arm64_macho(path); }
Image *macho_image_for_handle(void *h) {
    for (int i = 0; i < g_nimages; i++) if ((void *)g_images[i] == h) return g_images[i];
    return NULL;
}
uint64_t macho_image_symbol(Image *im, const char *sym) { uint64_t a; return trie_lookup(im, sym, &a, 0) ? a : 0; }

// main's arguments for the initializers of images the guest dlopens later
static struct { int argc; char **argv, **envp, **apple; void *progvars; } g_iargs;
void macho_set_init_args(int argc, char **argv, char **envp, char **apple, void *progvars) {
    g_iargs.argc = argc; g_iargs.argv = argv; g_iargs.envp = envp; g_iargs.apple = apple; g_iargs.progvars = progvars;
}
void macho_init_late(Image *im, CPU *c) {
    macho_run_initializers(im, c, g_iargs.argc, g_iargs.argv, g_iargs.envp, g_iargs.apple, g_iargs.progvars);
}

// Run initializers depth-first so libraries are ready before their users.
void macho_run_initializers(Image *im, CPU *c, int argc, char **argv, char **envp, char **apple, void *progvars) {
    if (im->inited) return;
    im->inited = 1;
    for (int d = 0; d < im->ndylibs; d++)
        if (im->dylib_images[d]) macho_run_initializers(im->dylib_images[d], c, argc, argv, envp, apple, progvars);
    swift_register_image(im);
    objc_register_image(im, c);
    for (int i = 0; i < im->ninits; i++) {
        GuestArgs a; memset(&a, 0, sizeof a);
        a.i[0] = argc; a.i[1] = (uint64_t)argv; a.i[2] = (uint64_t)envp; a.i[3] = (uint64_t)apple; a.i[4] = (uint64_t)progvars;
        guest_invoke(c, im->inits[i], &a);
    }
}
