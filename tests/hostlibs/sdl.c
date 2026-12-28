// SDL3 through dlopen, without a window: init, logging through an output callback (variadic
// formats with floats), errors, string formatting and scanning, qsort/bsearch callbacks, timers
// (callbacks on SDL's timer thread), threads, events with a watch callback, hints, IO streams
// (memory, dynamic, and a custom interface whose functions SDL calls), GUIDs (a struct by value),
// CRCs, math.
#include <SDL3/SDL.h>
#include <stdarg.h>
#include "hl.h"

DECL(SDL_GetVersion); DECL(SDL_Init); DECL(SDL_Quit); DECL(SDL_WasInit); DECL(SDL_GetError); DECL(SDL_SetError);
DECL(SDL_ClearError); DECL(SDL_SetLogOutputFunction); DECL(SDL_Log); DECL(SDL_LogError); DECL(SDL_LogMessage);
DECL(SDL_LogMessageV); DECL(SDL_SetLogPriorities); DECL(SDL_snprintf); DECL(SDL_vsnprintf); DECL(SDL_asprintf); DECL(SDL_sscanf);
DECL(SDL_free); DECL(SDL_qsort); DECL(SDL_qsort_r); DECL(SDL_bsearch); DECL(SDL_AddTimer); DECL(SDL_AddTimerNS); DECL(SDL_RemoveTimer);
DECL(SDL_Delay); DECL(SDL_GetTicksNS); DECL(SDL_CreateThreadRuntime); DECL(SDL_WaitThread); DECL(SDL_CreateMutex);
DECL(SDL_LockMutex); DECL(SDL_UnlockMutex); DECL(SDL_DestroyMutex); DECL(SDL_GetAtomicInt); DECL(SDL_AddAtomicInt);
DECL(SDL_RegisterEvents); DECL(SDL_PushEvent); DECL(SDL_PollEvent); DECL(SDL_AddEventWatch); DECL(SDL_RemoveEventWatch);
DECL(SDL_SetHint); DECL(SDL_GetHint); DECL(SDL_AddHintCallback); DECL(SDL_RemoveHintCallback);
DECL(SDL_IOFromConstMem); DECL(SDL_IOFromDynamicMem); DECL(SDL_IOprintf); DECL(SDL_ReadU32LE); DECL(SDL_WriteU16BE);
DECL(SDL_GetIOSize); DECL(SDL_SeekIO); DECL(SDL_ReadIO); DECL(SDL_CloseIO); DECL(SDL_OpenIO); DECL(SDL_LoadFile_IO); DECL(SDL_WriteIO);
DECL(SDL_StringToGUID); DECL(SDL_GUIDToString); DECL(SDL_crc32); DECL(SDL_crc16); DECL(SDL_murmur3_32);
DECL(SDL_strtod); DECL(SDL_strlcpy); DECL(SDL_utf8strlen); DECL(SDL_uitoa); DECL(SDL_sqrt); DECL(SDL_powf); DECL(SDL_atan2f);
DECL(SDL_GetPlatform); DECL(SDL_iconv_string); DECL(SDL_GetPerformanceFrequency); DECL(SDL_lltoa); DECL(SDL_strtoll);
DECL(SDL_GetNumLogicalCPUCores); DECL(SDL_GetSystemRAM); DECL(SDL_fabsf); DECL(SDL_roundf); DECL(SDL_lround); DECL(SDL_copysign);

static void log_cb(void *ud, int category, SDL_LogPriority prio, const char *msg) {
    printf("log[%s] cat=%d prio=%d: %s\n", (const char *)ud, category, (int)prio, msg);
}
static void logv(int cat, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); p_SDL_LogMessageV(cat, SDL_LOG_PRIORITY_WARN, fmt, ap); va_end(ap);
}
static int vsn(char *buf, size_t n, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = p_SDL_vsnprintf(buf, n, fmt, ap); va_end(ap); return r;
}
static int cmp_int(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static int cmp_r(void *ud, const void *a, const void *b) { ++*(int *)ud; return cmp_int(b, a); }

static SDL_AtomicInt ticks;
static Uint32 timer_cb(void *ud, SDL_TimerID id, Uint32 interval) {
    (void)id;
    int n = p_SDL_AddAtomicInt(&ticks, 1) + 1;
    *(int *)ud = n;
    return n < 3 ? interval : 0;   // three ticks, then stop
}
static SDL_AtomicInt ns_ticks;
static Uint64 timer_ns_cb(void *ud, SDL_TimerID id, Uint64 interval) {
    (void)ud; (void)id;
    return p_SDL_AddAtomicInt(&ns_ticks, 1) + 1 < 2 ? interval : 0;
}
static SDL_Mutex *mtx; static long shared;
static int thread_fn(void *ud) {
    for (int i = 0; i < 1000; i++) { p_SDL_LockMutex(mtx); shared += (long)(intptr_t)ud; p_SDL_UnlockMutex(mtx); }
    return (int)(intptr_t)ud * 10;
}
static int watched;
static bool watch_cb(void *ud, SDL_Event *e) {
    if (e->type == *(Uint32 *)ud) watched += e->user.code;
    return true;
}
static void hint_cb(void *ud, const char *name, const char *oldv, const char *newv) {
    printf("hint %s %s: %s -> %s\n", (const char *)ud, name, oldv ? oldv : "(null)", newv ? newv : "(null)");
}
// a custom stream: reads a counting pattern, remembers writes
typedef struct { Sint64 pos, size; unsigned char wrote[64]; size_t nw; } MyIO;
static Sint64 my_size(void *ud) { return ((MyIO *)ud)->size; }
static Sint64 my_seek(void *ud, Sint64 off, SDL_IOWhence w) {
    MyIO *m = ud; Sint64 p = w == SDL_IO_SEEK_SET ? off : w == SDL_IO_SEEK_CUR ? m->pos + off : m->size + off;
    if (p < 0 || p > m->size) return -1;
    return m->pos = p;
}
static size_t my_read(void *ud, void *ptr, size_t n, SDL_IOStatus *st) {
    MyIO *m = ud; size_t k = 0;
    while (k < n && m->pos < m->size) ((unsigned char *)ptr)[k++] = (unsigned char)(m->pos++ * 3);
    if (k < n) *st = SDL_IO_STATUS_EOF;
    return k;
}
static size_t my_write(void *ud, const void *ptr, size_t n, SDL_IOStatus *st) {
    (void)st; MyIO *m = ud; for (size_t i = 0; i < n && m->nw < sizeof m->wrote; i++) m->wrote[m->nw++] = ((const unsigned char *)ptr)[i];
    return n;
}
static bool my_close(void *ud) { printf("custom io closed after %zu bytes written\n", ((MyIO *)ud)->nw); return true; }

int main(void) {
    void *h = hl_open("libSDL3.dylib");
    FN(h, SDL_GetVersion); FN(h, SDL_Init); FN(h, SDL_Quit); FN(h, SDL_WasInit); FN(h, SDL_GetError); FN(h, SDL_SetError);
    FN(h, SDL_ClearError); FN(h, SDL_SetLogOutputFunction); FN(h, SDL_Log); FN(h, SDL_LogError); FN(h, SDL_LogMessage);
    FN(h, SDL_LogMessageV); FN(h, SDL_SetLogPriorities); FN(h, SDL_snprintf); FN(h, SDL_vsnprintf); FN(h, SDL_asprintf); FN(h, SDL_sscanf);
    FN(h, SDL_free); FN(h, SDL_qsort); FN(h, SDL_qsort_r); FN(h, SDL_bsearch); FN(h, SDL_AddTimer); FN(h, SDL_AddTimerNS); FN(h, SDL_RemoveTimer);
    FN(h, SDL_Delay); FN(h, SDL_GetTicksNS); FN(h, SDL_CreateThreadRuntime); FN(h, SDL_WaitThread); FN(h, SDL_CreateMutex);
    FN(h, SDL_LockMutex); FN(h, SDL_UnlockMutex); FN(h, SDL_DestroyMutex); FN(h, SDL_GetAtomicInt); FN(h, SDL_AddAtomicInt);
    FN(h, SDL_RegisterEvents); FN(h, SDL_PushEvent); FN(h, SDL_PollEvent); FN(h, SDL_AddEventWatch); FN(h, SDL_RemoveEventWatch);
    FN(h, SDL_SetHint); FN(h, SDL_GetHint); FN(h, SDL_AddHintCallback); FN(h, SDL_RemoveHintCallback);
    FN(h, SDL_IOFromConstMem); FN(h, SDL_IOFromDynamicMem); FN(h, SDL_IOprintf); FN(h, SDL_ReadU32LE); FN(h, SDL_WriteU16BE);
    FN(h, SDL_GetIOSize); FN(h, SDL_SeekIO); FN(h, SDL_ReadIO); FN(h, SDL_CloseIO); FN(h, SDL_OpenIO); FN(h, SDL_LoadFile_IO); FN(h, SDL_WriteIO);
    FN(h, SDL_StringToGUID); FN(h, SDL_GUIDToString); FN(h, SDL_crc32); FN(h, SDL_crc16); FN(h, SDL_murmur3_32);
    FN(h, SDL_strtod); FN(h, SDL_strlcpy); FN(h, SDL_utf8strlen); FN(h, SDL_uitoa); FN(h, SDL_sqrt); FN(h, SDL_powf); FN(h, SDL_atan2f);
    FN(h, SDL_GetPlatform); FN(h, SDL_iconv_string); FN(h, SDL_GetPerformanceFrequency); FN(h, SDL_lltoa); FN(h, SDL_strtoll);
    FN(h, SDL_GetNumLogicalCPUCores); FN(h, SDL_GetSystemRAM); FN(h, SDL_fabsf); FN(h, SDL_roundf); FN(h, SDL_lround); FN(h, SDL_copysign);

    int v = p_SDL_GetVersion();
    printf("# version %d.%d.%d\n", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v), SDL_VERSIONNUM_MICRO(v));
    printf("major %d\n", SDL_VERSIONNUM_MAJOR(v));
    printf("init %d was %u\n", p_SDL_Init(SDL_INIT_EVENTS), (unsigned)p_SDL_WasInit(SDL_INIT_EVENTS));
    printf("platform %s\n", p_SDL_GetPlatform());

    p_SDL_SetLogOutputFunction(log_cb, "ud");
    p_SDL_SetLogPriorities(SDL_LOG_PRIORITY_VERBOSE);
    p_SDL_Log("hello %d %s %.3f %c %5.1e %llx %p", 42, "world", 3.14159, 'z', 12345.678, 0x123456789abcull, (void *)0);
    p_SDL_LogError(SDL_LOG_CATEGORY_AUDIO, "error %s=%g", "x", 0.25);
    p_SDL_LogMessage(SDL_LOG_CATEGORY_APPLICATION, SDL_LOG_PRIORITY_INFO, "%d+%d=%d %.2f%%", 2, 2, 4, 99.5);
    logv(SDL_LOG_CATEGORY_RENDER, "va_list %s %d %f", "path", -7, 1.5);
    printf("seterror %d: %s\n", (int)p_SDL_SetError("failed %d times at %.1f (%s)", 3, 2.5, "here"), p_SDL_GetError());
    p_SDL_ClearError();
    printf("cleared [%s]\n", p_SDL_GetError());

    char buf[256];
    int n = p_SDL_snprintf(buf, sizeof buf, "%5.2f|%-4d|%x|%s|%lld", 3.14159, 7, 255, "s", -1234567890123ll);
    printf("snprintf %d %s\n", n, buf);
    n = p_SDL_snprintf(buf, 8, "%s", "truncated string"); printf("snprintf trunc %d %s\n", n, buf);
    n = vsn(buf, sizeof buf, "%08.3f %u %%", -2.5, 4000000000u); printf("vsnprintf %d %s\n", n, buf);
    char *as = NULL; n = p_SDL_asprintf(&as, "asprintf %d %.1f", 99, 0.5); printf("%d %s\n", n, as); p_SDL_free(as);
    int si = 0; float sf = 0; char ss[32] = ""; double sd = 0;
    n = p_SDL_sscanf("12 3.5 abc 1e3", "%d %f %31s %lf", &si, &sf, ss, &sd);
    printf("sscanf %d %d %.2f %s %.1f\n", n, si, sf, ss, sd);

    int arr[12] = { 5, 3, 9, -1, 12, 0, 7, 7, 100, -50, 2, 8 };
    p_SDL_qsort(arr, 12, sizeof(int), cmp_int);
    printf("qsort"); for (int i = 0; i < 12; i++) printf(" %d", arr[i]); printf("\n");
    int key = 12; int *found = p_SDL_bsearch(&key, arr, 12, sizeof(int), cmp_int);
    printf("bsearch %ld\n", found ? (long)(found - arr) : -1L);
    int calls = 0; p_SDL_qsort_r(arr, 12, sizeof(int), cmp_r, &calls);
    printf("qsort_r desc %d %d %d calls>0 %d\n", arr[0], arr[1], arr[11], calls > 0);

    int last = 0;
    SDL_TimerID t = p_SDL_AddTimer(5, timer_cb, &last);
    SDL_TimerID t2 = p_SDL_AddTimerNS(3000000, timer_ns_cb, NULL);
    for (int i = 0; i < 400 && (p_SDL_GetAtomicInt(&ticks) < 3 || p_SDL_GetAtomicInt(&ns_ticks) < 2); i++) p_SDL_Delay(5);
    p_SDL_Delay(30);
    printf("timer ids %d ticks %d last %d ns ticks %d\n", t != 0 && t2 != 0, p_SDL_GetAtomicInt(&ticks), last, p_SDL_GetAtomicInt(&ns_ticks));
    printf("remove finished timer %d\n", (int)p_SDL_RemoveTimer(t));

    mtx = p_SDL_CreateMutex();
    SDL_Thread *th1 = p_SDL_CreateThreadRuntime(thread_fn, "w1", (void *)(intptr_t)1, NULL, NULL);
    SDL_Thread *th2 = p_SDL_CreateThreadRuntime(thread_fn, "w2", (void *)(intptr_t)2, NULL, NULL);
    int s1 = 0, s2 = 0; p_SDL_WaitThread(th1, &s1); p_SDL_WaitThread(th2, &s2);
    printf("threads %d %d shared %ld\n", s1, s2, shared);
    p_SDL_DestroyMutex(mtx);

    Uint32 ev = p_SDL_RegisterEvents(1);
    p_SDL_AddEventWatch(watch_cb, &ev);
    for (int i = 1; i <= 3; i++) { SDL_Event e; memset(&e, 0, sizeof e); e.type = ev; e.user.code = i * 10; p_SDL_PushEvent(&e); }
    int got = 0, sum = 0; SDL_Event e;
    while (p_SDL_PollEvent(&e)) if (e.type == ev) { got++; sum += e.user.code; }
    p_SDL_RemoveEventWatch(watch_cb, &ev);
    printf("events %d sum %d watched %d\n", got, sum, watched);

    p_SDL_AddHintCallback("A64RUN_TEST_HINT", hint_cb, "cb");
    p_SDL_SetHint("A64RUN_TEST_HINT", "one");
    p_SDL_SetHint("A64RUN_TEST_HINT", "two");
    p_SDL_RemoveHintCallback("A64RUN_TEST_HINT", hint_cb, "cb");
    printf("hint now %s\n", p_SDL_GetHint("A64RUN_TEST_HINT"));

    static const unsigned char mem[] = { 1, 2, 3, 4, 0x78, 0x56, 0x34, 0x12, 9 };
    SDL_IOStream *io = p_SDL_IOFromConstMem(mem, sizeof mem);
    Uint32 u = 0; p_SDL_SeekIO(io, 4, SDL_IO_SEEK_SET); p_SDL_ReadU32LE(io, &u);
    printf("io size %lld u32 %08x\n", (long long)p_SDL_GetIOSize(io), (unsigned)u);
    p_SDL_CloseIO(io);
    io = p_SDL_IOFromDynamicMem();
    p_SDL_IOprintf(io, "line %d %s %.2f\n", 1, "two", 3.0);
    p_SDL_WriteU16BE(io, 0xabcd);
    Sint64 sz = p_SDL_GetIOSize(io); p_SDL_SeekIO(io, 0, SDL_IO_SEEK_SET);
    char rb[64] = ""; size_t rn = p_SDL_ReadIO(io, rb, sizeof rb - 1);
    printf("dyn io %lld read %zu last %02x%02x text %.16s", (long long)sz, rn, (unsigned char)rb[rn - 2], (unsigned char)rb[rn - 1], rb);
    printf("\n");
    p_SDL_CloseIO(io);
    SDL_IOStreamInterface iface; SDL_INIT_INTERFACE(&iface);
    iface.size = my_size; iface.seek = my_seek; iface.read = my_read; iface.write = my_write; iface.close = my_close;
    MyIO my = { 0, 20, {0}, 0 };
    io = p_SDL_OpenIO(&iface, &my);
    size_t fl = 0; unsigned char *data = p_SDL_LoadFile_IO(io, &fl, false);
    printf("custom io loaded %zu:", fl); for (size_t i = 0; i < fl; i++) printf(" %d", data[i]); printf("\n");
    p_SDL_free(data);
    p_SDL_WriteIO(io, "abc", 3);
    p_SDL_CloseIO(io);

    SDL_GUID g = p_SDL_StringToGUID("030000005e0400008e02000001007200");
    char gs[33]; p_SDL_GUIDToString(g, gs, sizeof gs);
    printf("guid %s byte4 %02x\n", gs, g.data[4]);

    const char *txt = "The quick brown fox";
    printf("crc32 %08x crc16 %04x murmur %08x\n", (unsigned)p_SDL_crc32(0, txt, strlen(txt)), (unsigned)p_SDL_crc16(0, txt, strlen(txt)),
           (unsigned)p_SDL_murmur3_32(txt, strlen(txt), 7));
    char *end; double d = p_SDL_strtod("  -12.375e2xyz", &end);
    printf("strtod %.4f rest %s\n", d, end);
    char small[6]; size_t L = p_SDL_strlcpy(small, "abcdefgh", sizeof small); printf("strlcpy %zu %s\n", L, small);
    printf("utf8len %zu\n", p_SDL_utf8strlen("h\xc3\xa9llo \xe2\x82\xac"));
    char nb[40]; printf("uitoa %s lltoa %s strtoll %lld\n", p_SDL_uitoa(4096, nb, 16), p_SDL_lltoa(-9876543210ll, nb + 20, 10), p_SDL_strtoll("0x7fff", NULL, 0));
    printf("math %.6f %.6f %.6f %.1f %.1f %ld %.1f\n", p_SDL_sqrt(2.0), (double)p_SDL_powf(1.5f, 2.5f), (double)p_SDL_atan2f(1.0f, -1.0f),
           (double)p_SDL_fabsf(-2.5f), (double)p_SDL_roundf(2.5f), p_SDL_lround(-3.5), p_SDL_copysign(4.0, -0.0));
    char *conv = p_SDL_iconv_string("UTF-16LE", "UTF-8", "A\xc3\xa9", 4);
    printf("iconv %02x %02x %02x %02x\n", (unsigned char)conv[0], (unsigned char)conv[1], (unsigned char)conv[2], (unsigned char)conv[3]);
    p_SDL_free(conv);
    printf("cores>0 %d ram>0 %d freq>0 %d ticks>0 %d\n", p_SDL_GetNumLogicalCPUCores() > 0, p_SDL_GetSystemRAM() > 0,
           p_SDL_GetPerformanceFrequency() > 0, p_SDL_GetTicksNS() > 0);
    p_SDL_Quit();
    printf("quit was %u\n", (unsigned)p_SDL_WasInit(SDL_INIT_EVENTS));
    return 0;
}
