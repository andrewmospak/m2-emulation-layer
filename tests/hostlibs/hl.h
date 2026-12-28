// Shared by the tests/hostlibs programs: they reach their library only through dlopen/dlsym
// (no arm64 build of it is needed to link), by name ("libSDL3.dylib") or in $HL_DIR.
// The same source is built for arm64 (run under a64run) and x86_64 (the native reference).
// Lines starting with '#' print values that depend on the library build (versions, results of
// floating-point codecs): run.sh compares them only between the native reference and a64run with
// the same native library, not against an app's own (emulated) arm64 copy.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static void *hl_open(const char *name) {
    const char *dir = getenv("HL_DIR");
    char p[2048];
    void *h = NULL;
    if (dir && *dir) { snprintf(p, sizeof p, "%s/%s", dir, name); h = dlopen(p, RTLD_NOW | RTLD_GLOBAL); }
    if (!h) h = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("SKIP: cannot load %s: %s\n", name, dlerror()); exit(0); }
    return h;
}
static void *hl_sym(void *h, const char *n) {
    void *p = dlsym(h, n);
    if (!p) { printf("missing symbol %s\n", n); exit(1); }
    return p;
}
// FN(h, name): a pointer p_name of the declared type of `name`
#define FN(h, f) p_##f = (__typeof__(&f))hl_sym(h, #f)
#define DECL(f) static __typeof__(&f) p_##f

static inline uint32_t hl_fnv(const void *p, size_t n) {
    const uint8_t *b = p; uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u;
    return h;
}
static inline void hl_hex(const char *label, const unsigned char *b, size_t n) {
    printf("%s ", label);
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
    printf("\n");
}
