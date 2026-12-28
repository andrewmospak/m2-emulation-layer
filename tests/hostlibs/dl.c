// Adversarial dlopen/dlsym/dlclose/dladdr behaviour for mapped host libraries (libogg, libopus).
// Built for arm64 (under a64run) and x86_64 (native reference); outputs must match.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct { unsigned char *data; int storage, fill, returned, unsynced, headerbytes, bodybytes; } my_sync;   // ogg_sync_state layout
typedef int (*sync_init_t)(void *);
typedef int (*sync_clear_t)(void *);
typedef char *(*sync_buffer_t)(void *, long);

static const char *dir;
static void *open_lib(const char *name, int mode) {
    char p[2048];
    if (dir && *dir) { snprintf(p, sizeof p, "%s/%s", dir, name); return dlopen(p, mode); }
    return dlopen(name, mode);
}
static int use_ogg(void *h, const char *tag) {
    sync_init_t si = (sync_init_t)dlsym(h, "ogg_sync_init");
    sync_buffer_t sb = (sync_buffer_t)dlsym(h, "ogg_sync_buffer");
    sync_clear_t sc = (sync_clear_t)dlsym(h, "ogg_sync_clear");
    if (!si || !sb || !sc) { printf("%s: dlsym failed (%s)\n", tag, dlerror()); return 0; }
    my_sync s; memset(&s, 0x55, sizeof s);
    int r = si(&s);
    char *b = sb(&s, 4096);
    printf("%s: init %d fill %d buffer %s storage>=4096 %d\n", tag, r, s.fill, b ? "ok" : "NULL", s.storage >= 4096);
    sc(&s);
    return 1;
}

int main(void) {
    dir = getenv("HL_DIR");
    const char *ogg = "libogg.dylib";
    // 1. NOLOAD before anything loaded it
    void *n0 = open_lib(ogg, RTLD_NOLOAD | RTLD_LAZY);
    printf("noload before: %s\n", n0 ? "handle" : "NULL");
    // 2. open twice: same handle; NOLOAD now finds it
    void *h1 = open_lib(ogg, RTLD_NOW | RTLD_LOCAL);
    void *h2 = open_lib(ogg, RTLD_NOW | RTLD_LOCAL);
    printf("open1 %s open2 %s same %d\n", h1 ? "ok" : "NULL", h2 ? "ok" : "NULL", h1 == h2);
    void *n1 = open_lib(ogg, RTLD_NOLOAD | RTLD_LAZY);
    printf("noload after: %s same %d\n", n1 ? "handle" : "NULL", n1 == h1);
    if (n1) dlclose(n1);
    if (!h1) return 1;
    use_ogg(h1, "first");
    // 3. RTLD_LOCAL: not visible through RTLD_DEFAULT
    printf("local in default: %s\n", dlsym(RTLD_DEFAULT, "ogg_sync_init") ? "found" : "NULL");
    // 4. missing symbol and dlerror
    dlerror();
    void *miss = dlsym(h1, "ogg_no_such_function");
    const char *e = dlerror();
    printf("missing: %s dlerror %s\n", miss ? "found" : "NULL", e ? "set" : "NULL");
    // 5. dladdr of a function from the handle
    Dl_info di; memset(&di, 0, sizeof di);
    void *f = dlsym(h1, "ogg_sync_init");
    int ok = dladdr(f, &di);
    printf("dladdr %d sname %s fname has libogg %d\n", ok != 0, di.dli_sname ? di.dli_sname : "(null)", di.dli_fname && strstr(di.dli_fname, "libogg") != NULL);
    // 6. close both references, then reopen and use it again
    printf("dlclose %d %d\n", dlclose(h1), dlclose(h2));
    void *n2 = open_lib(ogg, RTLD_NOLOAD | RTLD_LAZY);
    printf("noload after close: %s\n", n2 ? "handle" : "NULL");
    if (n2) dlclose(n2);
    void *h3 = open_lib(ogg, RTLD_NOW | RTLD_GLOBAL);
    printf("reopen %s\n", h3 ? "ok" : "NULL");
    if (!h3) return 1;
    use_ogg(h3, "reopened");
    // 7. RTLD_GLOBAL: now visible in the default namespace, same address as through the handle
    void *g = dlsym(RTLD_DEFAULT, "ogg_sync_init");
    printf("global in default: %s same %d\n", g ? "found" : "NULL", g == dlsym(h3, "ogg_sync_init"));
    // 8. a second library that depends on the first (libvorbis -> libogg), and dlsym through it
    void *hv = open_lib("libvorbis.dylib", RTLD_NOW | RTLD_LOCAL);
    printf("vorbis %s\n", hv ? "ok" : "NULL");
    if (hv) {
        void *vi = dlsym(hv, "vorbis_info_init");
        printf("vorbis_info_init %s\n", vi ? "found" : "NULL");
        const char *(*ver)(void) = (const char *(*)(void))dlsym(hv, "vorbis_version_string");
        printf("# version %s\n", ver ? ver() : "(none)");
        printf("vorbis version call %d\n", ver && ver() && strstr(ver(), "libVorbis") != NULL);
        dlclose(hv);
    }
    // 9. dlopen of a missing library fails cleanly
    void *bad = dlopen("libnosuchlib_a64run.dylib", RTLD_NOW);
    printf("missing lib: %s dlerror %s\n", bad ? "handle" : "NULL", dlerror() ? "set" : "NULL");
    // 10. many open/close cycles
    int fails = 0;
    for (int i = 0; i < 200; i++) {
        void *t = open_lib("libopus.dylib", RTLD_NOW | RTLD_LOCAL);
        if (!t) { fails++; continue; }
        const char *(*vs)(void) = (const char *(*)(void))dlsym(t, "opus_get_version_string");
        if (!vs || !vs()) fails++;
        dlclose(t);
    }
    printf("opus open/close cycles fails %d\n", fails);
    return 0;
}
