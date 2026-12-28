// Native host libraries: an app's bundled arm64 dylib (libSDL3, libopenal, ...) for which an
// ABI-compatible x86_64 build exists is not loaded as guest code; the native build is dlopened
// instead and the guest's imports from it (and its dlopen/dlsym) bind to native functions, which
// the bridge calls like any system library (with signatures from hostsigs.inc).
//
// Which libraries: a built-in table, changed by ~/.a64run/hostlibs/map.json (or
// $A64RUN_HOSTLIBS_DIR/map.json). A64RUN_HOSTLIBS=0 turns the whole thing off. A mapping is used
// only when its version rule holds and every symbol the guest library exports exists in the
// native one (or is one of the aliases below), so the guest cannot reach a function the native
// library lacks.
#include "a64.h"
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <mach-o/loader.h>
#include <mach-o/fat.h>
#include <libkern/OSByteOrder.h>
#include <mach-o/dyld.h>
#include <limits.h>

enum { V_NONE, V_SONAME, V_SDL3 };
typedef struct {
    char *names[8]; int nnames;    // guest file / install-name basenames
    char *hosts[4]; int nhosts;    // candidates: a file in <dir>/lib, an absolute path, or "self"
    int version;                   // V_*
    int no_export_check;
    int disabled;
} Entry;

static Entry *entries; static int nentries, capentries;
static struct { char *from, *to; } *aliases; static int naliases, capaliases;
static int g_enabled = -1, g_verbose;
static char g_dir[1024];
static pthread_mutex_t hl_lock = PTHREAD_MUTEX_INITIALIZER;

// Native handles we opened for guest libraries (for dlsym routing and logging).
typedef struct { void *h; const Entry *e; char path[1024]; } Opened;
static Opened opened[64]; static int nopened;

// Decided mappings, so a library is checked once (key: guest file path or name).
typedef struct { char *key; void *h; } Decision;
static Decision decided[256]; static int ndecided;

static char *xstrdup(const char *s) { return s ? strdup(s) : NULL; }
static const char *base_of(const char *p) { const char *s = strrchr(p, '/'); return s ? s + 1 : p; }

static Entry *entry_named(const char *n, int create) {
    for (int i = 0; i < nentries; i++)
        for (int k = 0; k < entries[i].nnames; k++) if (!strcmp(entries[i].names[k], n)) return &entries[i];
    if (!create) return NULL;
    if (nentries == capentries) { capentries = capentries ? capentries * 2 : 32; entries = realloc(entries, capentries * sizeof *entries); }
    Entry *e = &entries[nentries++]; memset(e, 0, sizeof *e);
    e->names[e->nnames++] = xstrdup(n);
    e->version = V_SONAME;
    return e;
}
static void add_alias(const char *from, const char *to) {
    for (int i = 0; i < naliases; i++) if (!strcmp(aliases[i].from, from)) { aliases[i].to = xstrdup(to); return; }
    if (naliases == capaliases) { capaliases = capaliases ? capaliases * 2 : 16; aliases = realloc(aliases, capaliases * sizeof *aliases); }
    aliases[naliases].from = xstrdup(from); aliases[naliases].to = xstrdup(to); naliases++;
}

static void builtin(const char *names, const char *hosts, int version) {
    char buf[512]; snprintf(buf, sizeof buf, "%s", names);
    Entry *e = NULL;
    for (char *t = strtok(buf, " "); t; t = strtok(NULL, " ")) {
        if (!e) { e = entry_named(t, 1); continue; }
        if (e->nnames < 8) e->names[e->nnames++] = xstrdup(t);
    }
    snprintf(buf, sizeof buf, "%s", hosts);
    for (char *t = strtok(buf, " "); t; t = strtok(NULL, " ")) if (e->nhosts < 4) e->hosts[e->nhosts++] = xstrdup(t);
    e->version = version;
}

// ---------------------------------------------------------------- map.json (a small JSON reader)
typedef struct { const char *p, *end; int err; } J;
static void jws(J *j) { while (j->p < j->end && isspace((unsigned char)*j->p)) j->p++; }
static char *jstr(J *j) {
    jws(j);
    if (j->p >= j->end || *j->p != '"') { j->err = 1; return NULL; }
    j->p++;
    char *o = malloc(j->end - j->p + 1); size_t n = 0;
    while (j->p < j->end && *j->p != '"') {
        char ch = *j->p++;
        if (ch == '\\' && j->p < j->end) {
            ch = *j->p++;
            if (ch == 'n') ch = '\n'; else if (ch == 't') ch = '\t';
            else if (ch == 'u') { j->p += 4 <= j->end - j->p ? 4 : j->end - j->p; ch = '?'; }
        }
        o[n++] = ch;
    }
    if (j->p < j->end) j->p++; else j->err = 1;
    o[n] = 0; return o;
}
static void jskip(J *j);
static void jskip_container(J *j, char open, char close) {
    j->p++;
    for (;;) {
        jws(j); if (j->p >= j->end) { j->err = 1; return; }
        if (*j->p == close) { j->p++; return; }
        if (open == '{') { free(jstr(j)); jws(j); if (j->p < j->end && *j->p == ':') j->p++; }
        jskip(j); if (j->err) return;
        jws(j); if (j->p < j->end && *j->p == ',') j->p++;
    }
}
static void jskip(J *j) {
    jws(j); if (j->p >= j->end) { j->err = 1; return; }
    if (*j->p == '"') free(jstr(j));
    else if (*j->p == '{') jskip_container(j, '{', '}');
    else if (*j->p == '[') jskip_container(j, '[', ']');
    else while (j->p < j->end && !strchr(",}] \t\r\n", *j->p)) j->p++;
}
// value: true/false/null or a string; returns 1 for a literal true, 0 false/null, 2 for anything else
static int jlit(J *j) {
    jws(j);
    if (j->end - j->p >= 4 && !strncmp(j->p, "true", 4)) { j->p += 4; return 1; }
    if (j->end - j->p >= 5 && !strncmp(j->p, "false", 5)) { j->p += 5; return 0; }
    if (j->end - j->p >= 4 && !strncmp(j->p, "null", 4)) { j->p += 4; return 0; }
    return 2;
}
static void jlist(J *j, char **out, int *n, int cap) {   // string or [strings]
    jws(j);
    if (j->p < j->end && *j->p == '"') { char *s = jstr(j); if (*n < cap) out[(*n)++] = s; else free(s); return; }
    if (j->p >= j->end || *j->p != '[') { jskip(j); return; }
    j->p++;
    for (;;) {
        jws(j); if (j->p >= j->end) { j->err = 1; return; }
        if (*j->p == ']') { j->p++; return; }
        char *s = jstr(j); if (j->err) return;
        if (*n < cap) out[(*n)++] = s; else free(s);
        jws(j); if (j->p < j->end && *j->p == ',') j->p++;
    }
}
static void parse_entry(J *j, const char *name) {
    int lit = jlit(j);
    Entry *e = entry_named(name, 1);
    if (lit == 0) { e->disabled = 1; return; }
    if (lit == 1) { e->disabled = 0; return; }
    jws(j);
    if (*j->p == '"') { e->nhosts = 0; jlist(j, e->hosts, &e->nhosts, 4); e->disabled = 0; return; }
    if (*j->p != '{') { jskip(j); return; }
    j->p++;
    for (;;) {
        jws(j); if (j->p >= j->end) { j->err = 1; return; }
        if (*j->p == '}') { j->p++; break; }
        char *k = jstr(j); if (j->err) { free(k); return; }
        jws(j); if (j->p < j->end && *j->p == ':') j->p++;
        if (!strcmp(k, "host")) { e->nhosts = 0; jlist(j, e->hosts, &e->nhosts, 4); }
        else if (!strcmp(k, "names")) jlist(j, e->names, &e->nnames, 8);
        else if (!strcmp(k, "version")) {
            char *v = jstr(j);
            if (v) e->version = !strcmp(v, "sdl3") ? V_SDL3 : !strcmp(v, "none") ? V_NONE : V_SONAME;
            free(v);
        } else if (!strcmp(k, "check_exports")) e->no_export_check = jlit(j) == 0;
        else if (!strcmp(k, "enabled")) e->disabled = jlit(j) == 0;
        else jskip(j);
        free(k);
        jws(j); if (j->p < j->end && *j->p == ',') j->p++;
    }
}
static void load_map(const char *path) {
    int fd = open(path, O_RDONLY); if (fd < 0) return;
    struct stat st; fstat(fd, &st);
    char *buf = malloc(st.st_size + 1); ssize_t n = read(fd, buf, st.st_size); close(fd);
    if (n < 0) n = 0;
    buf[n] = 0;
    J j = { buf, buf + n, 0 };
    jws(&j);
    if (j.p >= j.end || *j.p != '{') goto bad;
    j.p++;
    for (;;) {
        jws(&j); if (j.p >= j.end) goto bad;
        if (*j.p == '}') break;
        char *k = jstr(&j); if (j.err) { free(k); goto bad; }
        jws(&j); if (j.p < j.end && *j.p == ':') j.p++;
        if (!strcmp(k, "enabled")) { if (jlit(&j) == 0) g_enabled = 0; }
        else if (!strcmp(k, "libs") || !strcmp(k, "aliases")) {
            int is_alias = k[0] == 'a';
            jws(&j); if (j.p >= j.end || *j.p != '{') { free(k); goto bad; }
            j.p++;
            for (;;) {
                jws(&j); if (j.p >= j.end) { free(k); goto bad; }
                if (*j.p == '}') { j.p++; break; }
                char *name = jstr(&j); if (j.err) { free(name); free(k); goto bad; }
                jws(&j); if (j.p < j.end && *j.p == ':') j.p++;
                if (is_alias) { char *to = jstr(&j); if (to) add_alias(name, to); free(to); }
                else parse_entry(&j, name);
                free(name);
                if (j.err) { free(k); goto bad; }
                jws(&j); if (j.p < j.end && *j.p == ',') j.p++;
            }
        } else jskip(&j);
        free(k);
        if (j.err) goto bad;
        jws(&j); if (j.p < j.end && *j.p == ',') j.p++;
    }
    free(buf); return;
bad:
    fprintf(stderr, "a64run: %s: cannot parse (near offset %ld); its settings are ignored\n", path, (long)(j.p - buf));
    free(buf);
}

static void hl_init(void) {
    if (g_enabled >= 0) return;
    const char *env = getenv("A64RUN_HOSTLIBS");
    g_enabled = !(env && (!strcmp(env, "0") || !strcmp(env, "off") || !strcmp(env, "no")));
    g_verbose = g_log_calls || (env && !strcmp(env, "verbose"));
    const char *d = getenv("A64RUN_HOSTLIBS_DIR");
    if (d && *d) snprintf(g_dir, sizeof g_dir, "%s", d);
    else snprintf(g_dir, sizeof g_dir, "%s/.a64run/hostlibs", getenv("HOME") ? getenv("HOME") : "");
    // Built-in mappings: guest basenames, then host candidates. libsodium first tries the x86_64
    // slice of the app's own (universal) file, the exact same build.
    builtin("libSDL3.dylib libSDL3.0.dylib", "libSDL3.0.dylib", V_SDL3);
    builtin("libopenal.dylib libopenal.1.dylib", "libopenal.1.dylib", V_SONAME);
    builtin("libopus.dylib libopus.0.dylib", "libopus.0.dylib", V_SONAME);
    builtin("libogg.dylib libogg.0.dylib", "libogg.0.dylib", V_SONAME);
    builtin("libvorbis.dylib libvorbis.0.dylib", "libvorbis.0.dylib", V_SONAME);
    builtin("libvorbisfile.dylib libvorbisfile.3.dylib", "libvorbisfile.3.dylib", V_SONAME);
    builtin("libvorbisenc.dylib libvorbisenc.2.dylib", "libvorbisenc.2.dylib", V_SONAME);
    builtin("libsodium.dylib libsodium.26.dylib", "self libsodium.26.dylib", V_SONAME);
    // Non-variadic wrappers some apps add to libopus for FFI callers (same arguments as the ctl call).
    add_alias("opus_encoder_ctl_nv", "opus_encoder_ctl"); add_alias("opus_encoder_ctl_get_nv", "opus_encoder_ctl");
    add_alias("opus_decoder_ctl_nv", "opus_decoder_ctl"); add_alias("opus_decoder_ctl_get_nv", "opus_decoder_ctl");
    char mp[1100]; snprintf(mp, sizeof mp, "%s/map.json", g_dir);
    if (g_enabled) load_map(mp);
}

const char *hostlib_alias(const char *name) {
    pthread_mutex_lock(&hl_lock); hl_init(); pthread_mutex_unlock(&hl_lock);
    if (!g_enabled) return NULL;
    for (int i = 0; i < naliases; i++) if (!strcmp(aliases[i].from, name)) return aliases[i].to;
    return NULL;
}

// ---------------------------------------------------------------- reading the guest file
typedef struct {
    uint8_t *file; size_t len;
    const uint8_t *m;              // arm64 slice
    int has_x86;                   // the file also has an x86_64 slice
    uint32_t compat, current;      // LC_ID_DYLIB versions
    char install[1024];
    const uint8_t *trie; uint32_t trie_size;
} GFile;

static int gfile_open(const char *path, GFile *g) {
    memset(g, 0, sizeof *g);
    int fd = open(path, O_RDONLY); if (fd < 0) return 0;
    struct stat st; if (fstat(fd, &st) || st.st_size < 4096) { close(fd); return 0; }
    g->file = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (g->file == MAP_FAILED) { g->file = NULL; return 0; }
    g->len = st.st_size;
    uint32_t magic = *(uint32_t *)g->file;
    if (magic == FAT_CIGAM || magic == FAT_CIGAM_64) {
        int is64 = magic == FAT_CIGAM_64;
        uint32_t n = OSSwapBigToHostInt32(((struct fat_header *)g->file)->nfat_arch);
        const uint8_t *a = g->file + sizeof(struct fat_header);
        for (uint32_t i = 0; i < n && i < 16; i++) {
            uint32_t cpu, sub; uint64_t off, sz;
            if (is64) { const struct fat_arch_64 *fa = (const void *)a; cpu = OSSwapBigToHostInt32(fa->cputype); sub = OSSwapBigToHostInt32(fa->cpusubtype);
                        off = OSSwapBigToHostInt64(fa->offset); sz = OSSwapBigToHostInt64(fa->size); a += sizeof *fa; }
            else { const struct fat_arch *fa = (const void *)a; cpu = OSSwapBigToHostInt32(fa->cputype); sub = OSSwapBigToHostInt32(fa->cpusubtype);
                   off = OSSwapBigToHostInt32(fa->offset); sz = OSSwapBigToHostInt32(fa->size); a += sizeof *fa; }
            if (off + sz > g->len) continue;
            if (cpu == CPU_TYPE_X86_64) g->has_x86 = 1;
            if (cpu == CPU_TYPE_ARM64 && (sub & 0xff) != 2) g->m = g->file + off;
        }
    } else if (magic == MH_MAGIC_64 && ((struct mach_header_64 *)g->file)->cputype == CPU_TYPE_ARM64) g->m = g->file;
    if (!g->m) { munmap(g->file, g->len); g->file = NULL; return 0; }
    const struct mach_header_64 *mh = (const void *)g->m;
    const uint8_t *lc = g->m + sizeof *mh;
    for (uint32_t i = 0; i < mh->ncmds; i++, lc += ((const struct load_command *)lc)->cmdsize) {
        const struct load_command *l = (const void *)lc;
        if (l->cmd == LC_ID_DYLIB) {
            const struct dylib_command *dc = (const void *)lc;
            g->compat = dc->dylib.compatibility_version; g->current = dc->dylib.current_version;
            snprintf(g->install, sizeof g->install, "%s", (const char *)lc + dc->dylib.name.offset);
        } else if (l->cmd == 0x80000033) {   // LC_DYLD_EXPORTS_TRIE
            const struct linkedit_data_command *ld = (const void *)lc;
            g->trie = g->m + ld->dataoff; g->trie_size = ld->datasize;
        } else if ((l->cmd == LC_DYLD_INFO || l->cmd == LC_DYLD_INFO_ONLY) && !g->trie) {
            const struct dyld_info_command *di = (const void *)lc;
            if (di->export_size) { g->trie = g->m + di->export_off; g->trie_size = di->export_size; }
        }
    }
    return 1;
}
static void gfile_close(GFile *g) { if (g->file) munmap(g->file, g->len); g->file = NULL; }

static uint64_t uleb(const uint8_t **p, const uint8_t *end) {
    uint64_t r = 0; int s = 0; uint8_t b;
    do { if (*p >= end) return 0; b = *(*p)++; if (s < 64) r |= (uint64_t)(b & 0x7f) << s; s += 7; } while (b & 0x80);
    return r;
}
// Calls fn for every symbol the trie exports (re-exports excluded); stops when fn returns nonzero.
static int trie_walk(const uint8_t *start, const uint8_t *end, const uint8_t *node, char *name, int nlen,
                     int (*fn)(const char *, void *), void *ctx, int depth) {
    if (node >= end || depth > 128) return 0;
    const uint8_t *p = node;
    uint64_t term = uleb(&p, end);
    if (term) {
        const uint8_t *q = p; uint64_t flags = uleb(&q, end);
        if (!(flags & 0x08)) { name[nlen] = 0; if (fn(name, ctx)) return 1; }
    }
    p += term;
    if (p >= end) return 0;
    uint8_t n = *p++;
    for (uint8_t i = 0; i < n; i++) {
        const char *edge = (const char *)p; size_t el = strnlen(edge, end - p);
        p += el + 1;
        uint64_t child = uleb(&p, end);
        if (nlen + el >= 1023) continue;
        memcpy(name + nlen, edge, el);
        if (trie_walk(start, end, start + child, name, nlen + (int)el, fn, ctx, depth + 1)) return 1;
    }
    return 0;
}

typedef struct { void *h; int missing; char first[256]; int count; } ExpCheck;
static int check_one(const char *sym, void *ctx) {
    ExpCheck *x = ctx;
    x->count++;
    const char *n = sym[0] == '_' ? sym + 1 : sym;
    if (dlsym(x->h, n)) return 0;
    for (int i = 0; i < naliases; i++) if (!strcmp(aliases[i].from, n) && dlsym(x->h, aliases[i].to)) return 0;
    if (!x->missing++) snprintf(x->first, sizeof x->first, "%s", n);
    return 0;
}

// "libsodium.26.dylib" -> 26; -1 if the name has no version number.
static int soname_of(const char *path) {
    const char *b = base_of(path);
    const char *dot = strchr(b, '.');
    if (!dot || !isdigit((unsigned char)dot[1])) return -1;
    return atoi(dot + 1);
}
// The compatibility version in the LC_ID_DYLIB of the loaded native library at `path`.
static int host_compat(const char *path, uint32_t *compat) {
    char want[PATH_MAX], got[PATH_MAX];
    if (!realpath(path, want)) return 0;
    for (uint32_t i = 0, n = _dyld_image_count(); i < n; i++) {
        const char *nm = _dyld_get_image_name(i);
        if (!nm || (strcmp(nm, want) && (!realpath(nm, got) || strcmp(got, want)))) continue;
        const struct mach_header_64 *mh = (const void *)_dyld_get_image_header(i);
        const uint8_t *lc = (const uint8_t *)(mh + 1);
        for (uint32_t k = 0; k < mh->ncmds; k++, lc += ((const struct load_command *)lc)->cmdsize)
            if (((const struct load_command *)lc)->cmd == LC_ID_DYLIB) { *compat = ((const struct dylib_command *)lc)->dylib.compatibility_version; return 1; }
        return 0;
    }
    return 0;
}

static void note(const char *fmt, const char *a, const char *b, const char *c) {
    if (!g_verbose) return;
    fprintf(stderr, "a64run: hostlibs: "); fprintf(stderr, fmt, a, b ? b : "", c ? c : ""); fprintf(stderr, "\n");
}

// Try one host candidate for entry e. guest: the arm64 file (NULL if there is none).
static void *try_host(const Entry *e, const char *cand, const char *guest_path, GFile *g, int mode, char *path, size_t pathlen) {
    if (!strcmp(cand, "self")) {
        if (!g || !g->has_x86) return NULL;
        snprintf(path, pathlen, "%s", guest_path);
    } else if (cand[0] == '/') snprintf(path, pathlen, "%s", cand);
    else snprintf(path, pathlen, "%s/lib/%s", g_dir, cand);
    if (access(path, R_OK)) return NULL;
    void *h = dlopen(path, mode);
    if (!h) { note("cannot load %s: %s%s", path, dlerror(), NULL); return NULL; }
    if (g) {
        if (e->version == V_SDL3) {
            uint32_t hc = 0;
            int gm = (int)(g->compat >> 16), hm = host_compat(path, &hc) ? (int)(hc >> 16) : -1;
            // SDL 3.x: compatibility version 100 * minor + 1; a newer minor keeps the ABI
            if (gm < 1 || gm > 999 || hm < 1 || hm > 999 || (hm - 1) / 100 < (gm - 1) / 100) {
                char v[64]; snprintf(v, sizeof v, "%d vs %d", gm, hm);
                note("%s: SDL3 version mismatch (compatibility %s)%s", guest_path, v, NULL);
                dlclose(h); return NULL;
            }
        } else if (e->version == V_SONAME && strcmp(cand, "self")) {
            int gs = soname_of(g->install[0] ? g->install : guest_path), hs = soname_of(path);
            if (gs >= 0 && hs >= 0 && gs != hs) { note("%s: ABI version differs from %s%s", guest_path, path, NULL); dlclose(h); return NULL; }
        }
        if (!e->no_export_check && g->trie) {
            ExpCheck x = { h, 0, "", 0 };
            char name[1024];
            trie_walk(g->trie, g->trie + g->trie_size, g->trie, name, 0, check_one, &x, 0);
            if (x.missing) {
                char cnt[32]; snprintf(cnt, sizeof cnt, "%d", x.missing);
                note("%s: %s exported symbols missing natively (first: %s); emulating it", guest_path, cnt, x.first);
                dlclose(h); return NULL;
            }
        }
    }
    return h;
}

static void remember(const char *key, void *h) {
    if (ndecided < 256) { decided[ndecided].key = strdup(key); decided[ndecided].h = h; ndecided++; }
}

// Native replacement for the guest library at guest_path (an arm64 Mach-O file; NULL if none was
// found) with install name or dlopen name `name`. Returns a native dlopen handle, or NULL to load
// the guest copy.
void *hostlib_open(const char *guest_path, const char *name, int mode) {
    pthread_mutex_lock(&hl_lock);
    hl_init();
    void *h = NULL;
    if (!g_enabled) goto out;
    const char *key = guest_path ? guest_path : name;
    for (int i = 0; i < ndecided; i++) if (!strcmp(decided[i].key, key)) {
        h = decided[i].h;
        // dlopen again with this mode (RTLD_GLOBAL promotes a library first opened RTLD_LOCAL);
        // the reference it adds is never dropped (the guest's dlclose leaves these loaded)
        for (int k = 0; h && mode && k < nopened; k++) if (opened[k].h == h) { dlopen(opened[k].path, mode); break; }
        goto out;
    }
    GFile g; int have = guest_path && gfile_open(guest_path, &g);
    const Entry *e = NULL;
    if (guest_path) e = entry_named(base_of(guest_path), 0);
    if (!e && have && g.install[0]) e = entry_named(base_of(g.install), 0);
    if (!e && name) e = entry_named(base_of(name), 0);
    if (e && !e->disabled) {
        char hp[2048] = "";
        for (int i = 0; i < e->nhosts && !h; i++)
            h = try_host(e, e->hosts[i], guest_path, have ? &g : NULL, mode ? mode : RTLD_LAZY | RTLD_GLOBAL, hp, sizeof hp);
        if (h) {
            int known = 0;
            for (int i = 0; i < nopened; i++) if (opened[i].h == h) known = 1;
            if (!known && nopened < 64) {
                opened[nopened].h = h; opened[nopened].e = e;
                snprintf(opened[nopened].path, sizeof opened[nopened].path, "%s", hp);
                nopened++;
            }
            note("%s -> native %s%s", guest_path ? guest_path : name, hp, NULL);
        } else if (e->nhosts) note("%s: no usable native build; emulating it%s%s", guest_path ? guest_path : name, NULL, NULL);
    }
    if (have) gfile_close(&g);
    remember(key, h);
out:
    pthread_mutex_unlock(&hl_lock);
    return h;
}

// The native build already substituted for the arm64 file guest_path, if any: for RTLD_NOLOAD,
// which must find it without loading anything. (A leaf name is left to the native dlopen.)
void *hostlib_loaded(const char *guest_path, const char *name) {
    void *h = NULL;
    pthread_mutex_lock(&hl_lock);
    for (int i = 0; i < ndecided && !h; i++)
        if (guest_path && !strcmp(decided[i].key, guest_path)) h = decided[i].h;
    pthread_mutex_unlock(&hl_lock);
    return h;
}

int hostlib_is_handle(void *h) {
    for (int i = 0; i < nopened; i++) if (opened[i].h == h) return 1;
    return 0;
}

int hostlib_enabled(void) {
    pthread_mutex_lock(&hl_lock); hl_init(); pthread_mutex_unlock(&hl_lock);
    return g_enabled;
}
