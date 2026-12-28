// Native SDL threads calling guest code: many short-lived threads, concurrent callbacks into
// guest comparators, thread-local storage seen from native-created threads, re-entrant calls
// from a timer callback, and the dummy audio driver's device thread calling a guest stream
// callback and a postmix callback (float buffer).
#include <SDL3/SDL.h>
#include <sys/resource.h>
#include "hl.h"

DECL(SDL_Init); DECL(SDL_Quit); DECL(SDL_SetHint); DECL(SDL_CreateThreadRuntime); DECL(SDL_WaitThread); DECL(SDL_DetachThread);
DECL(SDL_AddAtomicInt); DECL(SDL_GetAtomicInt); DECL(SDL_SetAtomicInt); DECL(SDL_qsort); DECL(SDL_qsort_r); DECL(SDL_Delay); DECL(SDL_AddTimer); DECL(SDL_RemoveTimer);
DECL(SDL_snprintf); DECL(SDL_GetError); DECL(SDL_OpenAudioDeviceStream); DECL(SDL_ResumeAudioStreamDevice); DECL(SDL_DestroyAudioStream);
DECL(SDL_PutAudioStreamData); DECL(SDL_GetAudioStreamDevice); DECL(SDL_SetAudioPostmixCallback); DECL(SDL_GetCurrentAudioDriver);
DECL(SDL_GetCurrentThreadID); DECL(SDL_CreateSemaphore); DECL(SDL_SignalSemaphore); DECL(SDL_WaitSemaphoreTimeout); DECL(SDL_GetThreadName);
DECL(SDL_PauseAudioStreamDevice); DECL(SDL_LockAudioStream); DECL(SDL_UnlockAudioStream);
DECL(SDL_SetTLS); DECL(SDL_GetTLS);

static SDL_AtomicInt counter;
static _Thread_local int tls_val = 5;
static _Thread_local char tls_buf[64];
static int short_fn(void *ud) {
    int bad = tls_val != 5;               // fresh TLS on every new thread
    tls_val += (int)(intptr_t)ud;
    snprintf(tls_buf, sizeof tls_buf, "t%d", (int)(intptr_t)ud);
    p_SDL_AddAtomicInt(&counter, 1);
    return bad;
}
static int cmp_calls_bad;
static int cmp_int(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static int cmp_r(void *ud, const void *a, const void *b) { (*(long *)ud)++; return cmp_int(a, b); }
static int sorter(void *ud) {
    int n = 20000, seed = (int)(intptr_t)ud;
    int *v = malloc(n * sizeof *v);
    for (int i = 0; i < n; i++) { seed = seed * 1103515245 + 12345; v[i] = (seed >> 8) & 0xffff; }
    long calls = 0;
    p_SDL_qsort_r(v, n, sizeof *v, cmp_r, &calls);
    int ok = 1; for (int i = 1; i < n; i++) if (v[i - 1] > v[i]) ok = 0;
    free(v);
    if (!ok) cmp_calls_bad++;
    return ok && calls > n;
}
// timer callback re-entering SDL with variadic formatting, a nested guest callback and TLS
static int timer_ok, timer_runs; static char timer_text[128];
static Uint32 timer_cb(void *ud, SDL_TimerID id, Uint32 interval) {
    (void)id; (void)ud;
    tls_val++;
    int v[5] = { 5, 3, 9, 1, 7 };
    p_SDL_qsort(v, 5, sizeof *v, cmp_int);
    p_SDL_snprintf(timer_text, sizeof timer_text, "%d %f %s %d %f %d %f %d %f %d", v[0], 1.25, "tm", v[4], 2.5, 3, 3.75, 4, 5.5, tls_val);
    timer_ok = v[0] == 1 && v[4] == 9;
    timer_runs++;
    return timer_runs < 3 ? interval : 0;
}
static SDL_AtomicInt audio_calls, post_calls; static long audio_bytes; static int post_bad;
static void audio_cb(void *ud, SDL_AudioStream *s, int additional, int total) {
    (void)total;
    static float buf[8192];
    int n = additional / (int)sizeof(float); if (n > 8192) n = 8192;
    for (int i = 0; i < n; i++) buf[i] = 0.0f;   // silence
    p_SDL_PutAudioStreamData(s, buf, n * (int)sizeof(float));
    audio_bytes += additional;
    *(int *)ud = 1;
    p_SDL_AddAtomicInt(&audio_calls, 1);
}
static void postmix_cb(void *ud, const SDL_AudioSpec *spec, float *buffer, int buflen) {
    (void)ud;
    if (!spec || spec->channels < 1 || buflen <= 0) post_bad++;
    for (int i = 0; i < buflen / 4; i++) if (buffer[i] != 0.0f) { post_bad++; break; }
    p_SDL_AddAtomicInt(&post_calls, 1);
}
static void tls_destructor(void *p) { p_SDL_AddAtomicInt(&counter, 1000); (void)p; }
static SDL_TLSID tlsid;
static int tls_thread(void *ud) { p_SDL_SetTLS(&tlsid, ud, tls_destructor); return p_SDL_GetTLS(&tlsid) == ud; }

static long rss_kb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / 1024; }

int main(void) {
    void *h = hl_open("libSDL3.dylib");
    FN(h, SDL_Init); FN(h, SDL_Quit); FN(h, SDL_SetHint); FN(h, SDL_CreateThreadRuntime); FN(h, SDL_WaitThread); FN(h, SDL_DetachThread);
    FN(h, SDL_AddAtomicInt); FN(h, SDL_GetAtomicInt); FN(h, SDL_SetAtomicInt); FN(h, SDL_qsort); FN(h, SDL_qsort_r); FN(h, SDL_Delay); FN(h, SDL_AddTimer); FN(h, SDL_RemoveTimer);
    FN(h, SDL_snprintf); FN(h, SDL_GetError); FN(h, SDL_OpenAudioDeviceStream); FN(h, SDL_ResumeAudioStreamDevice); FN(h, SDL_DestroyAudioStream);
    FN(h, SDL_PutAudioStreamData); FN(h, SDL_GetAudioStreamDevice); FN(h, SDL_SetAudioPostmixCallback); FN(h, SDL_GetCurrentAudioDriver);
    FN(h, SDL_GetCurrentThreadID); FN(h, SDL_CreateSemaphore); FN(h, SDL_SignalSemaphore); FN(h, SDL_WaitSemaphoreTimeout); FN(h, SDL_GetThreadName);
    FN(h, SDL_PauseAudioStreamDevice); FN(h, SDL_LockAudioStream); FN(h, SDL_UnlockAudioStream); FN(h, SDL_SetTLS); FN(h, SDL_GetTLS);
    int nthreads = getenv("VL_THREADS") ? atoi(getenv("VL_THREADS")) : 1500;

    // 1. many short-lived threads, waited for
    long rss0 = rss_kb();
    int bad = 0;
    for (int i = 0; i < nthreads; i++) {
        SDL_Thread *t = p_SDL_CreateThreadRuntime(short_fn, "short", (void *)(intptr_t)i, NULL, NULL);
        if (!t) { bad++; continue; }
        int st = -1; p_SDL_WaitThread(t, &st); if (st) bad++;
    }
    long rss1 = rss_kb();
    printf("short threads: count %d bad %d main tls %d\n", p_SDL_GetAtomicInt(&counter), bad, tls_val);
    fprintf(stderr, "rss growth over %d threads: %ld KB (start %ld KB)\n", nthreads, rss1 - rss0, rss0);
    // 2. detached threads
    p_SDL_SetAtomicInt(&counter, 0);
    for (int i = 0; i < 64; i++) { SDL_Thread *t = p_SDL_CreateThreadRuntime(short_fn, "det", (void *)(intptr_t)i, NULL, NULL); if (t) p_SDL_DetachThread(t); }
    for (int i = 0; i < 400 && p_SDL_GetAtomicInt(&counter) < 64; i++) p_SDL_Delay(5);
    printf("detached threads: count %d\n", p_SDL_GetAtomicInt(&counter));
    // 3. eight threads sorting concurrently through a guest comparator
    SDL_Thread *ts[8]; int okc = 0;
    for (int i = 0; i < 8; i++) ts[i] = p_SDL_CreateThreadRuntime(sorter, "sort", (void *)(intptr_t)(i + 1), NULL, NULL);
    for (int i = 0; i < 8; i++) { int st = 0; p_SDL_WaitThread(ts[i], &st); okc += st; }
    printf("concurrent sorts ok %d/8 bad %d\n", okc, cmp_calls_bad);
    // 4. SDL TLS with a destructor run when the native thread exits
    p_SDL_SetAtomicInt(&counter, 0);
    for (int i = 0; i < 4; i++) { SDL_Thread *t = p_SDL_CreateThreadRuntime(tls_thread, "tls", (void *)(intptr_t)(i + 1), NULL, NULL); int st = 0; p_SDL_WaitThread(t, &st); if (st != 1) printf("tls thread %d status %d\n", i, st); }
    printf("tls destructors %d\n", p_SDL_GetAtomicInt(&counter) / 1000);
    // 5. timer
    if (!p_SDL_Init(0)) printf("init failed %s\n", p_SDL_GetError());
    SDL_TimerID tid = p_SDL_AddTimer(5, timer_cb, NULL);
    for (int i = 0; i < 300 && timer_runs < 3; i++) p_SDL_Delay(5);
    printf("timer runs %d ok %d text [%s]\n", timer_runs, timer_ok, timer_text);
    (void)tid;
    // 6. dummy audio device: the device thread pulls from a guest callback
    p_SDL_SetHint("SDL_AUDIO_DRIVER", "dummy");
    if (!p_SDL_Init(SDL_INIT_AUDIO)) { printf("audio init failed %s\n", p_SDL_GetError()); return 0; }
    printf("audio driver %s\n", p_SDL_GetCurrentAudioDriver());
    SDL_AudioSpec spec = { SDL_AUDIO_F32, 2, 48000 };
    int seen = 0;
    SDL_AudioStream *as = p_SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, audio_cb, &seen);
    if (!as) { printf("open stream failed %s\n", p_SDL_GetError()); return 0; }
    SDL_AudioDeviceID dev = p_SDL_GetAudioStreamDevice(as);
    printf("postmix set %d\n", p_SDL_SetAudioPostmixCallback(dev, postmix_cb, NULL));
    p_SDL_ResumeAudioStreamDevice(as);
    for (int i = 0; i < 400 && (p_SDL_GetAtomicInt(&audio_calls) < 20 || p_SDL_GetAtomicInt(&post_calls) < 20); i++) p_SDL_Delay(5);
    p_SDL_PauseAudioStreamDevice(as);
    printf("audio callbacks>=20 %d postmix>=20 %d postmix bad %d seen %d bytes>0 %d\n", p_SDL_GetAtomicInt(&audio_calls) >= 20,
           p_SDL_GetAtomicInt(&post_calls) >= 20, post_bad, seen, audio_bytes > 0);
    p_SDL_DestroyAudioStream(as);
    p_SDL_Quit();
    printf("done\n");
    return 0;
}
