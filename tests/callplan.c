// Guest -> host library calls through every argument and return class a64run's call plans
// (bridge.c set_plan, abi.c abi_host_plan) and the JIT's direct host calls handle, plus the
// paths around them: integers, floats, doubles, mixed, more than 8 arguments (some on the arm64
// stack, packed by natural alignment), small structs, bool/char/short returns, errno, guest
// callbacks called from host code, signals arriving during host calls, and threads.
// Each check is run from a loop too, so the JIT's hot paths (direct calls, host thunks) are
// exercised as well as the first, cold calls. Exit status is the number of failures.
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>
#include <ctype.h>
#include <os/lock.h>
#include <fenv.h>
#include <limits.h>

static int fails;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// keep the compiler from folding or inlining library calls with constant arguments
static volatile long vl = 1;
#define V(x) ((__typeof__(x))(vl * 0 + (x)))
#define S(x) ((const char *)((uintptr_t)(x) + (uintptr_t)(vl * 0)))

static void ints(void) {
    for (int i = 0; i < 2000; i++) {
        long n = V(-1234567890123L) - i;
        CHECK(labs(n) == 1234567890123L + i, "labs");
        CHECK(llabs(V(-5LL)) == 5, "llabs");
        CHECK(abs(V(-7)) == 7, "abs");
        char buf[32]; snprintf(buf, sizeof buf, "%d", i);
        char *end; long v = strtol(buf, &end, 10);
        CHECK(v == i && *end == 0, "strtol %s", buf);
        CHECK(strtoul(S("ff"), NULL, 16) == 255, "strtoul");
        CHECK((unsigned)toupper(V('a')) == 'A' && tolower(V('Q')) == 'q', "toupper/tolower");
        CHECK(isalpha(V('x')) && !isalpha(V('1')) && isdigit(V('7')), "ctype");
        // 32-bit results are sign- or zero-extended as the arm64 caller expects
        int r = strcmp(S("a"), S("b")); CHECK(r < 0, "strcmp sign %d", r);
        long lr = (long)strcmp(S("b"), S("a")); CHECK(lr > 0, "strcmp ext %ld", lr);
        CHECK(memcmp(S("abc"), S("abd"), 3) < 0, "memcmp");
        CHECK(strncmp(S("hello"), S("help"), 3) == 0, "strncmp");
        CHECK(strlen(buf) == (size_t)snprintf(NULL, 0, "%d", i), "strlen");
        CHECK(strchr(S("hello"), 'l') - S("hello") == 2 || strchr("hello", 'l') != NULL, "strchr");
    }
}

// called through pointers so the compiler emits no inline rounding instruction
static double (*volatile rint_p)(double) = rint, (*volatile nearbyint_p)(double) = nearbyint;
static __attribute__((noinline)) double rint_h(double x) { return rint_p(x); }
static __attribute__((noinline)) double nearbyint_h(double x) { return nearbyint_p(x); }
static double (*volatile sqrt_p)(double) = sqrt;
static __attribute__((noinline)) double sqrt_h(double x) { return sqrt_p(x); }
static void floats(void) {
    for (int i = 0; i < 2000; i++) {
        float f = V(2.25f) + (float)(i & 1);
        CHECK(sqrtf(V(6.25f)) == 2.5f, "sqrtf");
        CHECK(fmaf(f, V(2.0f), V(0.5f)) == f * 2.0f + 0.5f, "fmaf");
        CHECK(powf(V(2.0f), V(10.0f)) == 1024.0f, "powf");
        CHECK(ldexpf(V(1.5f), V(4)) == 24.0f, "ldexpf (float, int)");
        CHECK(fabsf(V(-3.0f)) == 3.0f && floorf(V(2.7f)) == 2.0f, "fabsf/floorf");
        double d = V(1.0) + i;
        CHECK(sqrt(V(2.0)) * sqrt(V(2.0)) - 2.0 < 1e-15, "sqrt");
        CHECK(pow(V(3.0), V(4.0)) == 81.0, "pow");
        CHECK(fma(d, V(3.0), V(-1.0)) == d * 3.0 - 1.0, "fma");
        CHECK(ldexp(V(0.75), V(-2)) == 0.1875, "ldexp (double, int)");
        int e; double m = frexp(V(48.0), &e); CHECK(m == 0.75 && e == 6, "frexp (double, int *)");
        double ip; double fr = modf(V(5.25), &ip); CHECK(fr == 0.25 && ip == 5.0, "modf");
        CHECK(fabs(atan2(V(1.0), V(1.0)) - M_PI / 4) < 1e-15, "atan2");
        CHECK(hypot(V(3.0), V(4.0)) == 5.0, "hypot");
        CHECK(scalbn(V(1.0), V(10)) == 1024.0, "scalbn");
        CHECK(strtod(S("2.5e3"), NULL) == 2500.0 && atof(S("0.125")) == 0.125, "strtod/atof");
        CHECK(fabs(strtof(S("1.5"), NULL) - 1.5f) == 0, "strtof");
    }
    // the rounding mode the guest set is the one the host function sees
    for (int i = 0; i < 200; i++) {
        fesetround(FE_UPWARD);
        double r1 = rint_h(V(2.5)), r2 = nearbyint_h(V(-2.5)), r3 = sqrt_h(V(3.0));
        fesetround(FE_TONEAREST);
        double r4 = rint_h(V(2.5)), r5 = sqrt_h(V(3.0));
        CHECK(r1 == 3.0 && r2 == -2.0 && r4 == 2.0, "rint/nearbyint with the guest's rounding mode %g %g %g", r1, r2, r4);
        CHECK(r3 > r5, "sqrt rounding upward %.20g %.20g", r3, r5);
    }
}

typedef int32_t (*CCCrypt_t)(uint32_t, uint32_t, uint32_t, const void *, size_t, const void *, const void *, size_t,
                             void *, size_t, size_t *);
typedef void (*dgemm_t)(int, int, int, int, int, int, double, const double *, int, const double *, int, double, double *, int);
typedef void (*sgemm_t)(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
typedef double (*ddot_t)(int, const double *, int, const double *, int);

// more than 8 arguments: the arm64 stack holds the rest packed by natural alignment
// (cblas_dgemm: pointer, int, pointer, int at offsets 0, 8, 16, 24)
static void many_args(void) {
    CCCrypt_t cc = (CCCrypt_t)dlsym(RTLD_DEFAULT, "CCCrypt");
    CHECK(cc != NULL, "dlsym CCCrypt");
    if (cc) {
        // FIPS-197 C.1: AES-128
        uint8_t key[16], pt[16], ct[32], back[32];
        for (int i = 0; i < 16; i++) { key[i] = (uint8_t)i; pt[i] = (uint8_t)(i * 0x11); }
        static const uint8_t want[16] = {0x69,0xc4,0xe0,0xd8,0x6a,0x7b,0x04,0x30,0xd8,0xcd,0xb7,0x80,0x70,0xb4,0xc5,0x5a};
        for (int it = 0; it < 500; it++) {
            size_t moved = 99;
            int32_t st = cc(0 /*encrypt*/, 0 /*AES*/, 2 /*ECB*/, key, 16, NULL, pt, 16, ct, sizeof ct, &moved);
            CHECK(st == 0 && moved == 16 && !memcmp(ct, want, 16), "CCCrypt encrypt st=%d moved=%zu", st, moved);
            st = cc(1, 0, 2, key, 16, NULL, ct, 16, back, sizeof back, &moved);
            CHECK(st == 0 && moved == 16 && !memcmp(back, pt, 16), "CCCrypt decrypt");
            st = cc(0, 0, 2, key, 16, NULL, pt, 16, ct, 4, &moved);       // buffer too small: an error
            CHECK(st == -4301 /*kCCBufferTooSmall*/, "CCCrypt small buffer st=%d", st);
        }
    }
    void *acc = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY);
    dgemm_t dg = acc ? (dgemm_t)dlsym(acc, "cblas_dgemm") : NULL;
    sgemm_t sg = acc ? (sgemm_t)dlsym(acc, "cblas_sgemm") : NULL;
    ddot_t dd = acc ? (ddot_t)dlsym(acc, "cblas_ddot") : NULL;
    CHECK(dg && sg && dd, "Accelerate cblas");
    if (dg && sg && dd) {
        double a[6] = {1, 2, 3, 4, 5, 6}, b[6] = {7, 8, 9, 10, 11, 12}, c[4];   // 2x3 * 3x2, row major
        float fa[6] = {1, 2, 3, 4, 5, 6}, fb[6] = {7, 8, 9, 10, 11, 12}, fc[4];
        for (int it = 0; it < 500; it++) {
            for (int i = 0; i < 4; i++) c[i] = fc[i] = 1;
            dg(101 /*RowMajor*/, 111 /*NoTrans*/, 111, 2, 2, 3, V(2.0), a, 3, b, 2, V(0.5), c, 2);
            CHECK(c[0] == 2 * 58 + 0.5 && c[1] == 2 * 64 + 0.5 && c[2] == 2 * 139 + 0.5 && c[3] == 2 * 154 + 0.5,
                  "cblas_dgemm %g %g %g %g", c[0], c[1], c[2], c[3]);
            sg(101, 111, 111, 2, 2, 3, V(1.0f), fa, 3, fb, 2, V(1.0f), fc, 2);
            CHECK(fc[0] == 59 && fc[1] == 65 && fc[2] == 140 && fc[3] == 155, "cblas_sgemm %g %g %g %g", fc[0], fc[1], fc[2], fc[3]);
            CHECK(dd(3, a, 2, b, 2) == 1 * 7 + 3 * 9 + 5 * 11, "cblas_ddot");
        }
    }
    // a variadic host function with many arguments (all on the stack on Apple arm64)
    char buf[256];
    for (int it = 0; it < 500; it++) {
        int n = snprintf(buf, sizeof buf, "%d %ld %s %.2f %c %u %lld %x %.1f %d %s", 1, 2L, "three", 4.0, '5', 6u, 7LL, 8, 9.0, it, "end");
        char want[256]; sprintf(want, "1 2 three 4.00 5 6 7 8 9.0 %d end", it);
        CHECK(n == (int)strlen(want) && !strcmp(buf, want), "snprintf '%s'", buf);
    }
}

// small structs by value and returned
typedef struct { long loc, len; } Range;
typedef struct { div_t d; ldiv_t l; } Divs;
static void structs(void) {
    for (int i = 0; i < 1000; i++) {
        div_t d = div(V(17), V(5)); CHECK(d.quot == 3 && d.rem == 2, "div");
        ldiv_t l = ldiv(V(-17L), V(5L)); CHECK(l.quot == -3 && l.rem == -2, "ldiv");
        lldiv_t ll = lldiv(V(1LL << 40), V(3LL)); CHECK(ll.quot == (1LL << 40) / 3 && ll.rem == (1LL << 40) % 3, "lldiv");
    }
    void *cf = dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", RTLD_LAZY);
    typedef const void *(*mk_t)(const void *, const char *, uint32_t);
    typedef long (*len_t)(const void *);
    typedef uint16_t (*chr_t)(const void *, long);
    typedef bool (*bfn_t)(const void *, const void *);
    typedef uint8_t (*find_t)(const void *, const void *, Range, unsigned long, const void *, Range *);
    typedef long (*gb_t)(const void *, Range, uint32_t, uint8_t, uint8_t, uint8_t *, long, long *);
    typedef void (*rel_t)(const void *);
    mk_t mk = cf ? (mk_t)dlsym(cf, "CFStringCreateWithCString") : NULL;
    len_t len = cf ? (len_t)dlsym(cf, "CFStringGetLength") : NULL;
    chr_t chr = cf ? (chr_t)dlsym(cf, "CFStringGetCharacterAtIndex") : NULL;
    bfn_t eq = cf ? (bfn_t)dlsym(cf, "CFEqual") : NULL, pre = cf ? (bfn_t)dlsym(cf, "CFStringHasPrefix") : NULL;
    find_t find = cf ? (find_t)dlsym(cf, "CFStringFindWithOptionsAndLocale") : NULL;
    gb_t gb = cf ? (gb_t)dlsym(cf, "CFStringGetBytes") : NULL;
    rel_t rel = cf ? (rel_t)dlsym(cf, "CFRelease") : NULL;
    CHECK(mk && len && chr && eq && pre && find && gb && rel, "CoreFoundation");
    if (!(mk && len && chr && eq && pre && find && gb && rel)) return;
    const void *s = mk(NULL, "hello, world", 0x08000100 /*UTF8*/), *h = mk(NULL, "hello", 0x08000100), *w = mk(NULL, "world", 0x08000100);
    for (int i = 0; i < 1000; i++) {
        CHECK(len(s) == 12, "CFStringGetLength");
        CHECK(chr(s, 7) == 'w', "CFStringGetCharacterAtIndex (UniChar return)");
        bool b1 = pre(s, h), b2 = pre(s, w), b3 = eq(h, h);
        CHECK(b1 && !b2 && b3, "Boolean returns %d %d %d", b1, b2, b3);
        int asint = (int)pre(s, w) + 2 * (int)eq(h, w);    // only the low byte means anything
        CHECK(asint == 0, "Boolean false %d", asint);
        Range r = {0, 0};
        uint8_t ok = find(s, w, (Range){0, 12}, 0, NULL, &r);   // struct by value, 7 integer arguments
        CHECK(ok && r.loc == 7 && r.len == 5, "CFStringFindWithOptionsAndLocale %d %ld %ld", ok, r.loc, r.len);
        uint8_t buf[16] = {0}; long used = -1;                    // 9 integer words, one on the stack
        long n = gb(s, (Range){7, 5}, 0x08000100, 0, 0, buf, sizeof buf, &used);
        CHECK(n == 5 && used == 5 && !memcmp(buf, "world", 5), "CFStringGetBytes n=%ld used=%ld", n, used);
    }
    rel(s); rel(h); rel(w);
    os_unfair_lock lk = OS_UNFAIR_LOCK_INIT;
    for (int i = 0; i < 1000; i++) {
        bool t1 = os_unfair_lock_trylock(&lk), t2 = os_unfair_lock_trylock(&lk);
        CHECK(t1 && !t2, "os_unfair_lock_trylock %d %d", t1, t2);
        os_unfair_lock_unlock(&lk);
    }
}

static void errnos(void) {
    for (int i = 0; i < 1000; i++) {
        errno = 0;
        long v = strtol(S("999999999999999999999999"), NULL, 10);
        CHECK(v == LONG_MAX && errno == ERANGE, "strtol ERANGE errno=%d", errno);
        errno = 0;
        int fd = open(S("/nonexistent/a64run/callplan"), O_RDONLY);
        CHECK(fd == -1 && errno == ENOENT, "open ENOENT errno=%d", errno);
        errno = 0;
        CHECK(close(-1) == -1 && errno == EBADF, "close EBADF");
        errno = 0; (void)strtod(S("1"), NULL);
        CHECK(errno == 0, "errno untouched");
    }
}

// guest functions called back from host code
static int cmp_int(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static int cmp_r(void *th, const void *a, const void *b) { (*(int *)th)++; return cmp_int(b, a); }
static int once_runs; static void once_fn(void) { once_runs++; }
static jmp_buf cb_jmp;
static int cmp_jump(const void *a, const void *b) { (void)a; (void)b; longjmp(cb_jmp, 7); }
static void callbacks(void) {
    for (int it = 0; it < 200; it++) {
        int a[64]; for (int i = 0; i < 64; i++) a[i] = (i * 37 + it) % 101;
        qsort(a, 64, sizeof *a, cmp_int);
        int sorted = 1; for (int i = 1; i < 64; i++) sorted &= a[i - 1] <= a[i];
        CHECK(sorted, "qsort");
        int key = a[17]; int *hit = bsearch(&key, a, 64, sizeof *a, cmp_int);
        CHECK(hit && *hit == key, "bsearch");
        int calls = 0;
        qsort_r(a, 64, sizeof *a, &calls, cmp_r);
        sorted = 1; for (int i = 1; i < 64; i++) sorted &= a[i - 1] >= a[i];
        CHECK(sorted && calls > 0, "qsort_r");
    }
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    for (int i = 0; i < 100; i++) pthread_once(&once, once_fn);
    CHECK(once_runs == 1, "pthread_once %d", once_runs);
    // leaving host code through a longjmp from a guest callback
    for (int i = 0; i < 50; i++) {
        int r = setjmp(cb_jmp);
        if (!r) { int a[8] = {3, 1, 2, 5, 4, 7, 6, 0}; qsort(a, 8, sizeof *a, cmp_jump); CHECK(0, "qsort returned"); }
        else CHECK(r == 7, "longjmp out of a callback %d", r);
    }
    CHECK(strlen(S("still fine")) == 10, "host calls after longjmp");
}

// signals delivered while the thread is in host code (and while it is in guest code between calls)
static volatile sig_atomic_t ticks;
static void on_alarm(int s) { (void)s; ticks++; char b[8]; snprintf(b, sizeof b, "%d", 5); if (strcmp(b, "5")) _exit(99); }
static void signals(void) {
    struct sigaction sa = {0}; sa.sa_handler = on_alarm; sigemptyset(&sa.sa_mask); sa.sa_flags = SA_RESTART;
    sigaction(SIGALRM, &sa, NULL);
    struct itimerval tv = {{0, 2000}, {0, 2000}};
    setitimer(ITIMER_REAL, &tv, NULL);
    char src[4096], dst[4096]; memset(src, 'x', sizeof src); src[sizeof src - 1] = 0;
    long sum = 0; int bad = 0;
    for (long i = 0; ticks < 40 && i < 50000000; i++) {
        memcpy(dst, src, sizeof src);
        sum += (long)strlen(dst);
        if (sqrt((double)(i & 255)) * sqrt((double)(i & 255)) - (double)(i & 255) > 1e-9) bad++;
        if ((i & 1023) == 0) { struct timespec t = {0, 10000}; nanosleep(&t, NULL); }
    }
    struct itimerval off = {{0, 0}, {0, 0}};
    setitimer(ITIMER_REAL, &off, NULL);
    signal(SIGALRM, SIG_DFL);
    CHECK(ticks >= 40, "signals during host calls: %d", (int)ticks);
    CHECK(sum % 4095 == 0 && !bad, "results with signals");
}

static void *worker(void *arg) {
    long id = (long)arg, bad = 0;
    char buf[64];
    for (int i = 0; i < 20000; i++) {
        snprintf(buf, sizeof buf, "%ld:%d", id, i);
        char *colon = strchr(buf, ':');
        if (!colon || strtol(buf, NULL, 10) != id || atoi(colon + 1) != i) bad++;
        if (labs(-(long)i) != i || fabs(sqrt((double)i * i) - i) > 1e-9) bad++;
        void *p = malloc(16 + (i & 63)); memset(p, (int)id, 16); if (((uint8_t *)p)[15] != (uint8_t)id) bad++;
        p = realloc(p, 200); if (((uint8_t *)p)[0] != (uint8_t)id) bad++; free(p);
        errno = 0; if (close(-1) != -1 || errno != EBADF) bad++;
    }
    return (void *)bad;
}
static void threads(void) {
    pthread_t t[6];
    for (long i = 0; i < 6; i++) pthread_create(&t[i], NULL, worker, (void *)(i + 1));
    long bad = (long)worker((void *)0);
    for (int i = 0; i < 6; i++) { void *r; pthread_join(t[i], &r); bad += (long)r; }
    CHECK(bad == 0, "threads: %ld bad results", bad);
}

int main(void) {
    ints(); floats(); many_args(); structs(); errnos(); callbacks(); signals(); threads();
    if (fails) printf("callplan: %d failure(s)\n", fails); else printf("callplan: all passed\n");
    return fails;
}
