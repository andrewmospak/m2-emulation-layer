// SDL3 printf/scanf-family functions with hard formats: compare the arm64 build under a64run
// (native SDL through h_hostfmt) with the x86_64 build (native SDL directly).
#include <SDL3/SDL.h>
#include <stdarg.h>
#include <wchar.h>
#include <stddef.h>
#include "hl.h"

DECL(SDL_snprintf); DECL(SDL_vsnprintf); DECL(SDL_asprintf); DECL(SDL_free); DECL(SDL_SetError); DECL(SDL_GetError);
DECL(SDL_sscanf); DECL(SDL_vsscanf); DECL(SDL_swprintf); DECL(SDL_vswprintf); DECL(SDL_SetLogOutputFunction); DECL(SDL_Log);
DECL(SDL_LogMessage); DECL(SDL_IOFromDynamicMem); DECL(SDL_IOprintf); DECL(SDL_IOvprintf); DECL(SDL_GetIOSize); DECL(SDL_SeekIO);
DECL(SDL_ReadIO); DECL(SDL_CloseIO); DECL(SDL_SetErrorV); DECL(SDL_vasprintf);

static int vss(const char *s, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = p_SDL_vsscanf(s, fmt, ap); va_end(ap); return r; }
static int vsw(wchar_t *b, size_t n, const wchar_t *fmt, ...) { va_list ap; va_start(ap, fmt); int r = p_SDL_vswprintf(b, n, fmt, ap); va_end(ap); return r; }
static size_t iovp(SDL_IOStream *io, const char *fmt, ...) { va_list ap; va_start(ap, fmt); size_t r = p_SDL_IOvprintf(io, fmt, ap); va_end(ap); return r; }
static void seterrv(const char *fmt, ...) { va_list ap; va_start(ap, fmt); p_SDL_SetErrorV(fmt, ap); va_end(ap); }
static int vas(char **o, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = p_SDL_vasprintf(o, fmt, ap); va_end(ap); return r; }
static void logcb(void *ud, int cat, SDL_LogPriority p, const char *m) { (void)ud; printf("log cat=%d prio=%d [%s]\n", cat, (int)p, m); }

#define SN(...) do { char b[512]; memset(b, 'Z', sizeof b); int r = p_SDL_snprintf(b, sizeof b, __VA_ARGS__); printf("snprintf %-28s r=%d [%s]\n", #__VA_ARGS__ + 0 == 0 ? "" : "", r, b); } while (0)

int main(void) {
    void *h = hl_open("libSDL3.dylib");
    FN(h, SDL_snprintf); FN(h, SDL_vsnprintf); FN(h, SDL_asprintf); FN(h, SDL_free); FN(h, SDL_SetError); FN(h, SDL_GetError);
    FN(h, SDL_sscanf); FN(h, SDL_vsscanf); FN(h, SDL_swprintf); FN(h, SDL_vswprintf); FN(h, SDL_SetLogOutputFunction); FN(h, SDL_Log);
    FN(h, SDL_LogMessage); FN(h, SDL_IOFromDynamicMem); FN(h, SDL_IOprintf); FN(h, SDL_IOvprintf); FN(h, SDL_GetIOSize); FN(h, SDL_SeekIO);
    FN(h, SDL_ReadIO); FN(h, SDL_CloseIO); FN(h, SDL_SetErrorV); FN(h, SDL_vasprintf);

    int line = 0;
#define T(...) do { char b[512]; memset(b, 'Z', sizeof b); b[511] = 0; int r = p_SDL_snprintf(b, sizeof b, __VA_ARGS__); printf("%02d r=%d [%s]\n", line++, r, b); } while (0)
    T("%.20f", 0.1);
    T("%f %f %f", 1e300, -0.0, 123456789.125);
    T("%e|%g|%G", 12345.678, 0.0001234, 1e-10);
    T("%a", 1.5);
    T("%Lf", (long double)2.5);
    T("%hhd %hhu %hd %hu", 300, 300, 70000, 70000);
    T("%zu %zd %td %jd %ju", (size_t)-1, (ssize_t)-2, (ptrdiff_t)-3, (intmax_t)-4, (uintmax_t)5);
    T("%lld %llu %llx %llX %llo", -1234567890123LL, 18446744073709551615ULL, 0xdeadbeefcafeULL, 0xabcULL, 8ULL);
    T("%#x %#o %+d % d %05d %-5d|", 255, 8, 5, 5, 42, 42);
    T("%*d|%-*d|%.*f|%*.*f", 6, 1, 6, 2, 3, 3.14159, 10, 2, 2.71828);
    T("%.3s|%10.2s|%-10s|", "abcdef", "xyz", "left");
    T("%c%c%c", 'a', 0x62, 'c');
    T("%ls", L"wide\u00e9");
    T("%p %p", (void *)0x1234, (void *)NULL);
    T("%s", (char *)NULL);
    T("%%|%5%|");
    // more variable arguments than registers, ints and doubles interleaved
    T("%d %f %d %f %d %f %d %f %d %f %d %f %d %f %d %f %d %f %d %f",
      1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5);
    T("%s %ld %f %c %u %lld %g %s %x %d %e %s", "a", 123456789012L, 0.25, 'Q', 4000000000u, -5LL, 1e20, "b", 0xff, -7, 3.0, "end");
    // truncation
    { char b[8]; int r = p_SDL_snprintf(b, sizeof b, "%s-%d", "truncated", 12345); printf("trunc r=%d [%s]\n", r, b); }
    { int r = p_SDL_snprintf(NULL, 0, "%d %s", 99, "count"); printf("count-only r=%d\n", r); }
    // asprintf / vasprintf
    { char *o = NULL; int r = p_SDL_asprintf(&o, "%s=%d %.2f %ls", "k", 7, 9.875, L"w"); printf("asprintf r=%d [%s]\n", r, o ? o : "(null)"); p_SDL_free(o); }
    { char *o = NULL; int r = vas(&o, "%d %f %d %f %d %f %d %f %d %f", 1, 1.0, 2, 2.0, 3, 3.0, 4, 4.0, 5, 5.0); printf("vasprintf r=%d [%s]\n", r, o ? o : "(null)"); p_SDL_free(o); }
    // errors
    p_SDL_SetError("err %s %d %.1f %llu", "x", -1, 0.5, 1ULL << 40); printf("error [%s]\n", p_SDL_GetError());
    seterrv("errv %d %f %d %f %d %f %d %f %d %f", 1, 0.1, 2, 0.2, 3, 0.3, 4, 0.4, 5, 0.5); printf("errorv [%s]\n", p_SDL_GetError());
    // log through a guest output callback
    p_SDL_SetLogOutputFunction(logcb, NULL);
    p_SDL_Log("log %d %f %s %d %f %d %f %d %f %d", 1, 2.5, "s", 3, 4.5, 5, 6.5, 7, 8.5, 9);
    p_SDL_LogMessage(SDL_LOG_CATEGORY_APPLICATION, SDL_LOG_PRIORITY_CRITICAL, "msg %c %lu %.3e", 'z', 42UL, 6.02e23);
    // IO printf
    SDL_IOStream *io = p_SDL_IOFromDynamicMem();
    size_t w1 = p_SDL_IOprintf(io, "%d|%f|%s|", 10, 0.125, "io");
    size_t w2 = iovp(io, "%d %f %d %f %d %f %d %f %d %f", 1, 1.0, 2, 2.0, 3, 3.0, 4, 4.0, 5, 5.0);
    { char rb[256] = {0}; p_SDL_SeekIO(io, 0, SDL_IO_SEEK_SET); size_t n = p_SDL_ReadIO(io, rb, sizeof rb - 1); printf("io w=%zu,%zu read=%zu [%s]\n", w1, w2, n, rb); }
    p_SDL_CloseIO(io);
    // wide printf (not handled by the format machinery)
    { wchar_t wb[128]; memset(wb, 0, sizeof wb); int r = p_SDL_swprintf(wb, 128, L"%d %ls %d", 5, L"wide", 6); printf("swprintf ints r=%d [%ls]\n", r, wb); }
    { wchar_t wb[128]; memset(wb, 0, sizeof wb); int r = p_SDL_swprintf(wb, 128, L"%d %f %d", 5, 2.5, 6); printf("swprintf double r=%d [%ls]\n", r, wb); }
    { wchar_t wb[128]; memset(wb, 0, sizeof wb); int r = p_SDL_swprintf(wb, 128, L"%d %d %d %d %d %d %d %d %d %d", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10); printf("swprintf 10 ints r=%d [%ls]\n", r, wb); }
    { wchar_t wb[128]; memset(wb, 0, sizeof wb); int r = vsw(wb, 128, L"%d %f %ls", 7, 0.5, L"v"); printf("vswprintf r=%d [%ls]\n", r, wb); }
    // scanf
    {
        int a = 0, b = 0, n1 = 0; unsigned char hh = 0; short sh = 0; long long ll = 0; unsigned long long ux = 0; float f = 0; double d = 0;
        char s1[16] = {0}, s2[16] = {0}, c = 0; size_t z = 0;
        int r = p_SDL_sscanf("12 skip 34 200 -7 -99999999999 ff 1.5 2.25 hello world Xq 77",
                             "%d %*s %d %hhu %hd %lld %llx %f %lf %15s %5s %c%n %zu", &a, &b, &hh, &sh, &ll, &ux, &f, &d, s1, s2, &c, &n1, &z);
        printf("sscanf r=%d a=%d b=%d hh=%u sh=%d ll=%lld ux=%llx f=%g d=%g s1=%s s2=%s c=%c n=%d z=%zu\n", r, a, b, hh, sh, ll, ux, f, d, s1, s2, c, n1, z);
        int v[14] = {0};
        r = p_SDL_sscanf("1 2 3 4 5 6 7 8 9 10 11 12 13 14", "%d %d %d %d %d %d %d %d %d %d %d %d %d %d",
                         &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10], &v[11], &v[12], &v[13]);
        printf("sscanf14 r=%d", r); for (int i = 0; i < 14; i++) printf(" %d", v[i]); printf("\n");
        a = b = 0; d = 0;
        r = vss("5 6.5 7", "%d %lf %d", &a, &d, &b);
        printf("vsscanf r=%d %d %g %d\n", r, a, d, b);
        char set[16] = {0}; r = p_SDL_sscanf("abc123", "%[a-z]%d", set, &a); printf("scanset r=%d [%s] %d\n", r, set, a);
    }
    return 0;
}
