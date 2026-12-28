// Function pointers crossing the boundary in both directions: SDL_SetMemoryFunctions with guest
// allocators (SDL then allocates through guest code on every thread), SDL_GetMemoryFunctions /
// SDL_GetOriginalMemoryFunctions / SDL_GetLogOutputFunction / SDL_GetDefaultLogOutputFunction
// handing pointers back, which the guest compares and calls.
#include <SDL3/SDL.h>
#include "hl.h"

DECL(SDL_SetMemoryFunctions); DECL(SDL_GetMemoryFunctions); DECL(SDL_GetOriginalMemoryFunctions); DECL(SDL_malloc); DECL(SDL_free);
DECL(SDL_realloc); DECL(SDL_calloc); DECL(SDL_GetNumAllocations); DECL(SDL_strdup); DECL(SDL_CreateThreadRuntime); DECL(SDL_WaitThread);
DECL(SDL_SetLogOutputFunction); DECL(SDL_GetLogOutputFunction); DECL(SDL_GetDefaultLogOutputFunction); DECL(SDL_Log); DECL(SDL_Init); DECL(SDL_Quit);
DECL(SDL_SetHint); DECL(SDL_GetHint); DECL(SDL_CreateProperties); DECL(SDL_SetStringProperty); DECL(SDL_GetStringProperty); DECL(SDL_DestroyProperties);
DECL(SDL_SetPointerPropertyWithCleanup); DECL(SDL_EnumerateProperties);

static long n_m, n_c, n_r, n_f;
static void *my_malloc(size_t n) { __atomic_add_fetch(&n_m, 1, __ATOMIC_RELAXED); return malloc(n); }
static void *my_calloc(size_t a, size_t b) { __atomic_add_fetch(&n_c, 1, __ATOMIC_RELAXED); return calloc(a, b); }
static void *my_realloc(void *p, size_t n) { __atomic_add_fetch(&n_r, 1, __ATOMIC_RELAXED); return realloc(p, n); }
static void my_free(void *p) { __atomic_add_fetch(&n_f, 1, __ATOMIC_RELAXED); free(p); }
static int thr(void *ud) { for (int i = 0; i < 200; i++) { char *s = p_SDL_strdup("threaded"); p_SDL_free(s); } return (int)(intptr_t)ud; }
static int logs;
static void my_log(void *ud, int cat, SDL_LogPriority pr, const char *m) { (void)cat; (void)pr; logs++; if (ud) *(int *)ud = (int)strlen(m); }
static int cleanups;
static void cleanup(void *ud, void *v) { (void)ud; (void)v; cleanups++; }
static int enums;
static void enum_cb(void *ud, SDL_PropertiesID p, const char *name) { (void)p; (void)name; ++*(int *)ud; enums++; }

int main(void) {
    void *h = hl_open("libSDL3.dylib");
    FN(h, SDL_SetMemoryFunctions); FN(h, SDL_GetMemoryFunctions); FN(h, SDL_GetOriginalMemoryFunctions); FN(h, SDL_malloc); FN(h, SDL_free);
    FN(h, SDL_realloc); FN(h, SDL_calloc); FN(h, SDL_GetNumAllocations); FN(h, SDL_strdup); FN(h, SDL_CreateThreadRuntime); FN(h, SDL_WaitThread);
    FN(h, SDL_SetLogOutputFunction); FN(h, SDL_GetLogOutputFunction); FN(h, SDL_GetDefaultLogOutputFunction); FN(h, SDL_Log); FN(h, SDL_Init); FN(h, SDL_Quit);
    FN(h, SDL_SetHint); FN(h, SDL_GetHint); FN(h, SDL_CreateProperties); FN(h, SDL_SetStringProperty); FN(h, SDL_GetStringProperty); FN(h, SDL_DestroyProperties);
    FN(h, SDL_SetPointerPropertyWithCleanup); FN(h, SDL_EnumerateProperties);

    // the original allocator, called from guest code
    SDL_malloc_func om; SDL_calloc_func oc; SDL_realloc_func orr; SDL_free_func of;
    p_SDL_GetOriginalMemoryFunctions(&om, &oc, &orr, &of);
    char *p = om(32); strcpy(p, "orig"); p = orr(p, 4096); int *q = oc(4, 4);
    printf("original functions: %s calloc zero %d\n", p, q[0] == 0 && q[3] == 0);
    of(p); of(q);
    // guest allocators
    printf("set %d\n", p_SDL_SetMemoryFunctions(my_malloc, my_calloc, my_realloc, my_free));
    SDL_malloc_func gm; SDL_calloc_func gc; SDL_realloc_func gr; SDL_free_func gf;
    p_SDL_GetMemoryFunctions(&gm, &gc, &gr, &gf);
    printf("get returns ours: %d %d %d %d\n", gm == my_malloc, gc == my_calloc, gr == my_realloc, gf == my_free);
    long m0 = n_m;
    void *a = gm(10); gf(a);   // through the pointers SDL gave back
    printf("calling returned malloc reaches ours %d\n", n_m == m0 + 1);
    char *s = p_SDL_strdup("hello"); s = p_SDL_realloc(s, 100); void *z = p_SDL_calloc(3, 3); p_SDL_free(s); p_SDL_free(z);
    SDL_Thread *ts[6]; int st_sum = 0;
    for (int i = 0; i < 6; i++) ts[i] = p_SDL_CreateThreadRuntime(thr, "alloc", (void *)(intptr_t)(i + 1), NULL, NULL);
    for (int i = 0; i < 6; i++) { int st = 0; p_SDL_WaitThread(ts[i], &st); st_sum += st; }
    printf("guest allocators used: malloc %d calloc %d realloc %d free %d thread status %d\n", n_m > 1200, n_c > 0, n_r > 0, n_f > 1200, st_sum);
    p_SDL_SetMemoryFunctions(om, oc, orr, of);   // back to the original
    // log output functions
    SDL_LogOutputFunction def = p_SDL_GetDefaultLogOutputFunction();
    int len = 0;
    p_SDL_SetLogOutputFunction(my_log, &len);
    SDL_LogOutputFunction cur = NULL; void *ud = NULL; p_SDL_GetLogOutputFunction(&cur, &ud);
    printf("log fn back: ours %d ud ok %d default non-null %d\n", cur == my_log, ud == &len, def != NULL);
    p_SDL_Log("%s %d", "abc", 12345);
    if (cur) cur(ud, 0, SDL_LOG_PRIORITY_INFO, "direct");
    printf("logs %d len %d\n", logs, len);
    // properties with cleanup and enumeration callbacks
    SDL_PropertiesID pr = p_SDL_CreateProperties();
    p_SDL_SetStringProperty(pr, "a", "1"); p_SDL_SetStringProperty(pr, "b", "2");
    p_SDL_SetPointerPropertyWithCleanup(pr, "c", (void *)0x55, cleanup, NULL);
    int count = 0; p_SDL_EnumerateProperties(pr, enum_cb, &count);
    p_SDL_SetPointerPropertyWithCleanup(pr, "c", (void *)0x66, cleanup, NULL);   // replaces: first cleanup runs
    p_SDL_DestroyProperties(pr);
    printf("props enumerated %d cleanups %d b=%s\n", count, cleanups, "2");
    return 0;
}
