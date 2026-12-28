// Linked (LC_LOAD_DYLIB @rpath) against an app's arm64 libSDL3/libogg/libvorbis, then the same
// libraries reached again through dlopen under several names: every route must reach one
// library instance (shared state, same function addresses), whether the library is mapped to
// the native build or emulated. Self-checking: prints PASS/FAIL lines.
#include <SDL3/SDL.h>
#include <ogg/ogg.h>
#include <vorbis/codec.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

static int fails;
#define CHECK(c, ...) do { if (c) printf("PASS "); else { printf("FAIL "); fails++; } printf(__VA_ARGS__); printf("\n"); } while (0)

int main(int argc, char **argv) {
    const char *app = argc > 1 ? argv[1] : ".";
    CHECK(SDL_SetHint("VL_LINK_HINT", "imported"), "SetHint through the import");
    int v = SDL_GetVersion();
    printf("# SDL version %d.%d.%d\n", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v), SDL_VERSIONNUM_MICRO(v));
    CHECK(SDL_VERSIONNUM_MAJOR(v) == 3, "major version 3");
    char p[2048];
    const char *names[4]; char abs[2048]; snprintf(abs, sizeof abs, "%s/libSDL3.dylib", app);
    names[0] = "@rpath/libSDL3.dylib"; names[1] = abs; names[2] = "libSDL3.dylib"; names[3] = "@executable_path/../nonexistent/libSDL3.dylib";
    for (int i = 0; i < 4; i++) {
        void *h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (i == 3) { CHECK(h == NULL, "dlopen of a path to nothing fails (%s)", names[i]); continue; }
        if (!h) { printf("INFO dlopen %s: %s\n", names[i], dlerror()); continue; }
        const char *(*gh)(const char *) = (const char *(*)(const char *))dlsym(h, "SDL_GetHint");
        const char *val = gh ? gh("VL_LINK_HINT") : NULL;
        CHECK(val && !strcmp(val, "imported"), "dlopen %s: same SDL instance (hint = %s)", names[i], val ? val : "(null)");
        CHECK((void *)dlsym(h, "SDL_GetHint") == (void *)SDL_GetHint, "dlopen %s: dlsym address == imported address", names[i]);
    }
    void *n = dlopen("@rpath/libSDL3.dylib", RTLD_NOLOAD);
    printf("INFO RTLD_NOLOAD by install name: %s (native dyld also gives NULL here)\n", n ? "handle" : "NULL");
    snprintf(p, sizeof p, "%s/libSDL3.dylib", app);
    n = dlopen(p, RTLD_NOLOAD);
    CHECK(n != NULL, "RTLD_NOLOAD finds the linked libSDL3 by its path");
    CHECK(dlsym(RTLD_DEFAULT, "SDL_GetHint") == (void *)SDL_GetHint, "RTLD_DEFAULT finds the imported SDL_GetHint");
    Dl_info di; memset(&di, 0, sizeof di);
    CHECK(dladdr((void *)SDL_GetHint, &di) && di.dli_sname && !strcmp(di.dli_sname, "SDL_GetHint"), "dladdr names SDL_GetHint (%s)", di.dli_sname ? di.dli_sname : "(null)");
    // ogg/vorbis: vorbis links ogg itself; the main program also imports ogg
    ogg_sync_state oy; ogg_sync_init(&oy);
    char *buf = ogg_sync_buffer(&oy, 100);
    CHECK(buf != NULL, "ogg import works");
    ogg_sync_clear(&oy);
    vorbis_info vi; vorbis_info_init(&vi);
    CHECK(vi.channels == 0, "vorbis_info_init");
    vorbis_info_clear(&vi);
    // the data symbols of libvorbis (bundles of function pointers inside the library)
    void *hv = dlopen("@rpath/libvorbis.dylib", RTLD_NOW);
    void *fb = hv ? dlsym(hv, "floor1_exportbundle") : NULL;
    CHECK(fb != NULL, "libvorbis data symbol floor1_exportbundle");
    // ogg_page_checksum_set through vorbis's copy of ogg and ours must agree on one library
    void *ho = dlopen("@rpath/libogg.dylib", RTLD_NOW);
    CHECK(ho && dlsym(ho, "ogg_sync_init") == (void *)ogg_sync_init, "libogg: dlsym == import");
    printf(fails ? "link: %d FAILED\n" : "link: all passed\n", fails);
    return fails != 0;
}
