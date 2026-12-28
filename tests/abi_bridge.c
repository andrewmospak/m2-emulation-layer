// Bridge / ABI edge cases: setjmp signal masks, longjmp out of callbacks and
// signal handlers, signal handler identity, printf positional arguments,
// scanf long double / many arguments / wide family, pthread cleanup handlers,
// complex numbers, the floating-point environment, long double helpers,
// syscall/sem_open/shm_open and functions reached through dlsym.
//
// Self-checking: prints "ALL PASSED: 0 failure(s)" and exits 0, otherwise
// lists the failures and exits 1. Must behave identically when built natively
// for x86_64 and when built for arm64 and run under a64run.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <unistd.h>
#include <fcntl.h>
#include <math.h>
#include <complex.h>
#include <fenv.h>
#include <wchar.h>
#include <dlfcn.h>
#include <pthread.h>
#include <semaphore.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <dispatch/dispatch.h>

#pragma STDC FENV_ACCESS ON
// the printf tests use invalid / mixed conversions on purpose
#pragma clang diagnostic ignored "-Wformat"
#pragma clang diagnostic ignored "-Wformat-invalid-specifier"

static int failures, checks;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { failures++; printf("FAIL %s:%d: ", __func__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int blocked(int sig) { sigset_t s; sigprocmask(SIG_BLOCK, NULL, &s); return sigismember(&s, sig); }
static void block(int sig) { sigset_t s; sigemptyset(&s); sigaddset(&s, sig); sigprocmask(SIG_BLOCK, &s, NULL); }
static void unblock(int sig) { sigset_t s; sigemptyset(&s); sigaddset(&s, sig); sigprocmask(SIG_UNBLOCK, &s, NULL); }

// ------------------------------------------------------------------ 1. setjmp signal masks
static jmp_buf jb;
static sigjmp_buf sjb;
static void test_setjmp_masks(void) {
    unblock(SIGUSR1);
    if (setjmp(jb) == 0) { block(SIGUSR1); longjmp(jb, 1); }
    CHECK(!blocked(SIGUSR1), "longjmp did not restore the mask saved by setjmp");

    unblock(SIGUSR1);
    if (_setjmp(jb) == 0) { block(SIGUSR1); _longjmp(jb, 1); }
    CHECK(blocked(SIGUSR1), "_longjmp restored the signal mask");

    unblock(SIGUSR1);
    if (sigsetjmp(sjb, 1) == 0) { block(SIGUSR1); siglongjmp(sjb, 1); }
    CHECK(!blocked(SIGUSR1), "siglongjmp with savemask=1 did not restore the mask");

    unblock(SIGUSR1);
    if (sigsetjmp(sjb, 0) == 0) { block(SIGUSR1); siglongjmp(sjb, 1); }
    CHECK(blocked(SIGUSR1), "siglongjmp with savemask=0 restored the mask");
    unblock(SIGUSR1);

    volatile int v = 0;
    int r = setjmp(jb);
    if (r == 0) { v = 1; longjmp(jb, 0); }
    CHECK(r == 1 && v == 1, "longjmp(buf, 0) should return 1 (got %d)", r);
}

// ------------------------------------------------------------------ 2. longjmp out of callbacks
static int cmp_calls;
static int cmp_jump(const void *a, const void *b) {
    if (++cmp_calls == 3) longjmp(jb, 42);
    return *(const int *)a - *(const int *)b;
}
static jmp_buf inner_jb;
static int cmp_inner_jump(const void *a, const void *b) { (void)a; (void)b; longjmp(inner_jb, 7); }
static volatile int middle_result;
static int cmp_middle(const void *a, const void *b) {
    int r = setjmp(inner_jb);
    if (r == 0) { int x[4] = {4, 3, 2, 1}; qsort(x, 4, sizeof *x, cmp_inner_jump); middle_result = -1; }
    else middle_result = r;
    return *(const int *)a - *(const int *)b;
}
static volatile sig_atomic_t handler_runs;
static void jump_handler(int sig) { handler_runs++; siglongjmp(sjb, sig); }
static void plain_jump_handler(int sig) { handler_runs++; longjmp(jb, sig); }
static volatile int *volatile null_ptr;
static void segv_handler(int sig) { siglongjmp(sjb, sig + 100); }

static void test_longjmp_callbacks(void) {
    int arr[16]; for (int i = 0; i < 16; i++) arr[i] = 16 - i;
    volatile int r = setjmp(jb);
    if (r == 0) { qsort(arr, 16, sizeof *arr, cmp_jump); CHECK(0, "qsort returned normally"); }
    CHECK(r == 42 && cmp_calls == 3, "longjmp out of qsort comparator: r=%d calls=%d", r, cmp_calls);

    // many escapes must not leak host stack
    int n = 0;
    for (int k = 0; k < 2000; k++) {
        cmp_calls = 0;
        if (setjmp(jb) == 0) qsort(arr, 16, sizeof *arr, cmp_jump);
        else n++;
    }
    CHECK(n == 2000, "repeated longjmp out of qsort: %d/2000", n);

    // longjmp from a nested callback to a setjmp in the middle callback
    int y[3] = {3, 1, 2};
    middle_result = 0;
    qsort(y, 3, sizeof *y, cmp_middle);
    CHECK(middle_result == 7 && y[0] == 1 && y[1] == 2 && y[2] == 3, "nested callback longjmp: %d [%d %d %d]", middle_result, y[0], y[1], y[2]);

    // siglongjmp out of a signal handler raised synchronously
    signal(SIGUSR1, jump_handler);
    handler_runs = 0;
    r = sigsetjmp(sjb, 1);
    if (r == 0) { raise(SIGUSR1); CHECK(0, "raise returned"); }
    CHECK(r == SIGUSR1 && handler_runs == 1, "siglongjmp out of handler: r=%d runs=%d", r, (int)handler_runs);
    CHECK(!blocked(SIGUSR1), "SIGUSR1 still blocked after siglongjmp out of its handler");
    // a second time, to make sure the signal is deliverable again
    r = sigsetjmp(sjb, 1);
    if (r == 0) raise(SIGUSR1);
    CHECK(r == SIGUSR1 && handler_runs == 2, "second siglongjmp out of handler: r=%d runs=%d", r, (int)handler_runs);

    // plain longjmp out of a handler: Darwin's setjmp saved the mask, longjmp restores it
    signal(SIGUSR2, plain_jump_handler);
    r = setjmp(jb);
    if (r == 0) raise(SIGUSR2);
    CHECK(r == SIGUSR2 && !blocked(SIGUSR2), "longjmp out of handler: r=%d blocked=%d", r, blocked(SIGUSR2));
    signal(SIGUSR1, SIG_DFL); signal(SIGUSR2, SIG_DFL);

    // a fault in plain code, caught by a handler that siglongjmps out
    struct sigaction sa, old; memset(&sa, 0, sizeof sa);
    sa.sa_handler = segv_handler; sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &old); sigaction(SIGBUS, &sa, NULL);
    int faults = 0;
    for (int k = 0; k < 3; k++) {
        r = sigsetjmp(sjb, 1);
        if (r == 0) { *null_ptr = 1; CHECK(0, "store to NULL did not fault"); }
        else faults += (r == SIGSEGV + 100 || r == SIGBUS + 100);
    }
    CHECK(faults == 3, "recovered from %d/3 faults", faults);
    CHECK(!blocked(SIGSEGV), "SIGSEGV blocked after recovery");
    sigaction(SIGSEGV, &old, NULL); sigaction(SIGBUS, &old, NULL);
}

// A callback whose first instruction writes w8 through an LSE atomic
// (ldaddal w1, w8, [x0]) must not be taken for one expecting an sret pointer in x8.
static void apply_add(void *ctx, size_t i) { __sync_fetch_and_add((int *)ctx, (int)i); }
static void test_callback_atomic(void) {
    int acc = 0;
    dispatch_queue_t q = dispatch_queue_create("abi_bridge", NULL);
    dispatch_apply_f(10, q, &acc, apply_add);
    dispatch_release(q);
    CHECK(acc == 45, "dispatch_apply_f with atomic callback: %d", acc);
}

// ------------------------------------------------------------------ 3. signal handler identity
static void h1(int s) { (void)s; }
static void h2(int s) { (void)s; }
static volatile int si_ok;
static void info_handler(int sig, siginfo_t *info, void *uc) { si_ok = sig == SIGUSR1 && info && info->si_signo == SIGUSR1 && uc != NULL; }
static void test_signal_identity(void) {
    struct sigaction q;
    sigaction(SIGSEGV, NULL, &q);
    CHECK(q.sa_handler == SIG_DFL, "initial SIGSEGV handler is not SIG_DFL");
    void (*old)(int) = signal(SIGUSR2, h1);
    CHECK(old == SIG_DFL, "first signal() should return SIG_DFL");
    old = signal(SIGUSR2, h2);
    CHECK(old == h1, "signal() returned %p, expected h1 %p", (void *)old, (void *)h1);
    sigaction(SIGUSR2, NULL, &q);
    CHECK(q.sa_handler == h2, "sigaction query: %p, expected h2 %p", (void *)q.sa_handler, (void *)h2);
    struct sigaction sa, prev; memset(&sa, 0, sizeof sa);
    sa.sa_handler = SIG_IGN;
    sigaction(SIGUSR2, &sa, &prev);
    CHECK(prev.sa_handler == h2, "sigaction old action: %p, expected h2", (void *)prev.sa_handler);
    old = signal(SIGUSR2, SIG_DFL);
    CHECK(old == SIG_IGN, "expected SIG_IGN back");

    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = info_handler; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGUSR1, &sa, NULL);
    sigaction(SIGUSR1, NULL, &q);
    CHECK(q.sa_sigaction == info_handler && (q.sa_flags & SA_SIGINFO), "SA_SIGINFO handler identity");
    si_ok = 0; raise(SIGUSR1);
    CHECK(si_ok, "SA_SIGINFO handler arguments");
    signal(SIGUSR1, SIG_DFL);
}

// ------------------------------------------------------------------ 4. printf formats
static void test_printf(void) {
    char b[300];
    errno = 2;
    snprintf(b, sizeof b, "[%m] [%5%] [%-5%] [%.3%] [%05%] [%ld%]", 7L);
    CHECK(!strcmp(b, "[m] [    %] [%    ] [%] [0000%] [7]"), "percent forms: %s", b);
    snprintf(b, sizeof b, "[%2$s %1$d] [%1$*3$d] [%1$-*3$d|] [%4$.*3$f] [%4$*3$.*1$f]", 7, "str", 5, 2.5);
    CHECK(!strcmp(b, "[str 7] [    7] [7    |] [2.50000] [2.5000000]"), "positional: %s", b);
    errno = 13;
    snprintf(b, sizeof b, "[%20m] [%-20m|] [%.4m]");
    CHECK(!strcmp(b, "[                   m] [m                   |] [m]"), "%%m: %s", b);
    snprintf(b, sizeof b, "[%1$s %1$s %2$x %3$lld %4$c %5$p]", "ab", 255, -3LL, 'z', (void *)0x10);
    CHECK(!strcmp(b, "[ab ab ff -3 z 0x10]"), "positional reuse: %s", b);
    snprintf(b, sizeof b, "[%2$.*1$s] [%3$#o] [%3$hhd]", 2, "hello", 300);
    CHECK(!strcmp(b, "[he] [0454] [44]"), "positional precision: %s", b);
    snprintf(b, sizeof b, "[%y] [%-3y] [%*y] [%2$d %d %d]", 4, 1, 2, 3);
    CHECK(!strcmp(b, "[y] [y  ] [   y] [1 2 3]"), "unknown conversions / mixed: %s", b);
    int n = snprintf(b, sizeof b, "[abc%5");
    CHECK(n == 4 && !strcmp(b, "[abc"), "trailing incomplete spec: %d %s", n, b);
    snprintf(b, sizeof b, "%3$s-%2$s-%1$s", "a", "b", "c");
    CHECK(!strcmp(b, "c-b-a"), "reverse positional: %s", b);
    snprintf(b, sizeof b, "%2$g|%1$d|%3$Lg", 3, 0.5, (long double)1.25);
    CHECK(!strcmp(b, "0.5|3|1.25"), "positional doubles: %s", b);
}

// ------------------------------------------------------------------ 5. scanf family
static int my_vswscanf(const wchar_t *s, const wchar_t *f, ...) { va_list ap; va_start(ap, f); int r = vswscanf(s, f, ap); va_end(ap); return r; }
static int my_vsscanf(const char *s, const char *f, ...) { va_list ap; va_start(ap, f); int r = vsscanf(s, f, ap); va_end(ap); return r; }
static void test_scanf(void) {
    long double a = 0, b = 0, c = 0; double d = 0;
    int r = sscanf("1.5 2.25e1 -0.125 7.75", "%Lf %Le %Lg %lf", &a, &b, &c, &d);
    CHECK(r == 4 && a == 1.5L && b == 22.5L && c == -0.125L && d == 7.75, "%%Lf: r=%d %g %g %g %g", r, (double)a, (double)b, (double)c, d);
    long double e = 9;
    r = sscanf("3.5 x", "%Lf %Lf", &a, &e);
    CHECK(r == 1 && a == 3.5L && e == 9.0L, "%%Lf partial: r=%d %g %g", r, (double)a, (double)e);
    r = my_vsscanf("6.5", "%Lf", &a);
    CHECK(r == 1 && a == 6.5L, "vsscanf %%Lf: r=%d %g", r, (double)a);

    int v[30]; memset(v, 0, sizeof v);
    r = sscanf("1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30",
               "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d",
               &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10], &v[11], &v[12], &v[13], &v[14],
               &v[15], &v[16], &v[17], &v[18], &v[19], &v[20], &v[21], &v[22], &v[23], &v[24], &v[25], &v[26], &v[27], &v[28], &v[29]);
    int ok = r == 30; for (int i = 0; i < 30; i++) ok &= v[i] == i + 1;
    CHECK(ok, "30 scanf arguments: r=%d v[29]=%d", r, v[29]);

    int i1 = 0; wchar_t ws[16] = {0}; double wd = 0; long double wl = 0; char cs[8] = {0};
    r = swscanf(L"12 abc 3.5 4.25 xy", L"%d %ls %lf %Lf %s", &i1, ws, &wd, &wl, cs);
    CHECK(r == 5 && i1 == 12 && !wcscmp(ws, L"abc") && wd == 3.5 && wl == 4.25L && !strcmp(cs, "xy"), "swscanf: r=%d %d %g %g %s", r, i1, wd, (double)wl, cs);
    i1 = 0; wd = 0;
    r = my_vswscanf(L"-8:0.5", L"%d:%lf", &i1, &wd);
    CHECK(r == 2 && i1 == -8 && wd == 0.5, "vswscanf: r=%d %d %g", r, i1, wd);
    int a1 = 0, a2 = 0; char nm[8] = {0};
    r = sscanf("ab 5 % 6", "%7s %*d %% %d%n", nm, &a1, &a2);
    CHECK(r == 2 && !strcmp(nm, "ab") && a1 == 6 && a2 == 8, "suppress/%%/%%n: r=%d %s %d %d", r, nm, a1, a2);
}

// ------------------------------------------------------------------ 6. pthread cleanup handlers
static volatile int cleanup_ran, cleanup2_ran, cancel_cleanup_ran;
static volatile int thread_ready;
static void cleanup_fn(void *p) { *(volatile int *)p += 1; }
static void *exit_thread(void *arg) {
    (void)arg;
    pthread_cleanup_push(cleanup_fn, (void *)&cleanup_ran);
    pthread_cleanup_push(cleanup_fn, (void *)&cleanup2_ran);
    pthread_exit((void *)5);
    pthread_cleanup_pop(0);
    pthread_cleanup_pop(0);
    return NULL;
}
static void *cancel_thread(void *arg) {
    (void)arg;
    pthread_cleanup_push(cleanup_fn, (void *)&cancel_cleanup_ran);
    thread_ready = 1;
    for (;;) { pthread_testcancel(); usleep(1000); }
    pthread_cleanup_pop(0);
    return NULL;
}
static void test_pthread_cleanup(void) {
    pthread_t t; void *ret = NULL;
    pthread_create(&t, NULL, exit_thread, NULL);
    pthread_join(t, &ret);
    CHECK(ret == (void *)5 && cleanup_ran == 1 && cleanup2_ran == 1, "pthread_exit cleanup: ret=%p ran=%d,%d", ret, cleanup_ran, cleanup2_ran);
    pthread_create(&t, NULL, cancel_thread, NULL);
    while (!thread_ready) usleep(1000);
    pthread_cancel(t);
    pthread_join(t, &ret);
    CHECK(ret == PTHREAD_CANCELED && cancel_cleanup_ran == 1, "cancel cleanup: ret=%p ran=%d", ret, cancel_cleanup_ran);
    volatile int popped = 0;
    pthread_cleanup_push(cleanup_fn, (void *)&popped);
    pthread_cleanup_pop(1);
    CHECK(popped == 1, "pthread_cleanup_pop(1)");
}

// ------------------------------------------------------------------ 7. complex numbers
static int near(double a, double b) { return fabs(a - b) < 1e-5 * (1 + fabs(b)); }
float complex __mulsc3(float, float, float, float);
float complex __divsc3(float, float, float, float);
double complex __muldc3(double, double, double, double);
double complex __divdc3(double, double, double, double);
static void test_complex(void) {
    volatile float fr = 3, fi = 4; volatile double dr = 3, di = 4;
    float complex fz = fr + fi * I; double complex dz = dr + di * I; long double complex lz = dz;
    CHECK(near(cabsf(fz), 5), "cabsf %g", (double)cabsf(fz));
    CHECK(near(cargf(fz), atan2(4, 3)), "cargf %g", (double)cargf(fz));
    CHECK(near(cabs(dz), 5), "cabs %g", cabs(dz));
    CHECK(near(carg(dz), atan2(4, 3)), "carg %g", carg(dz));
    CHECK(near((double)cabsl(lz), 5), "cabsl %g", (double)cabsl(lz));
    volatile float pf = (float)M_PI; volatile double pd = M_PI;
    float complex ef = cexpf(pf * I);
    CHECK(near(crealf(ef), -1) && fabsf(cimagf(ef)) < 1e-5, "cexpf %g %g", (double)crealf(ef), (double)cimagf(ef));
    double complex ed = cexp(pd * I);
    CHECK(near(creal(ed), -1) && fabs(cimag(ed)) < 1e-12, "cexp %g %g", creal(ed), cimag(ed));
    long double complex el = cexpl(pd * I);
    CHECK(near((double)creall(el), -1), "cexpl %g", (double)creall(el));
    float complex sf = csqrtf(-4.0f * fr / 3);
    CHECK(near(crealf(sf), 0) && near(cimagf(sf), 2), "csqrtf %g %g", (double)crealf(sf), (double)cimagf(sf));
    double complex sd = csqrt(dz);
    CHECK(near(creal(sd), 2) && near(cimag(sd), 1), "csqrt %g %g", creal(sd), cimag(sd));
    double complex pw = cpow(dz, 2.0 + 0.0 * I);
    CHECK(near(creal(pw), -7) && near(cimag(pw), 24), "cpow %g %g", creal(pw), cimag(pw));
    float complex mf = cpowf(fz, 2.0f + 0.0f * I);
    CHECK(near(crealf(mf), -7) && near(cimagf(mf), 24), "cpowf %g %g", (double)crealf(mf), (double)cimagf(mf));
    float complex lf = clogf(fz);
    CHECK(near(crealf(lf), log(5)) && near(cimagf(lf), atan2(4, 3)), "clogf");
    // compiler-runtime helpers for complex multiply/divide (normally only on the NaN path)
    float complex m1 = __mulsc3(fr, fi, 2.0f, -1.0f), d1 = __divsc3(fr, fi, 1.0f, 2.0f);
    CHECK(near(crealf(m1), 10) && near(cimagf(m1), 5), "__mulsc3 %g %g", (double)crealf(m1), (double)cimagf(m1));
    CHECK(near(crealf(d1), 2.2) && near(cimagf(d1), -0.4), "__divsc3 %g %g", (double)crealf(d1), (double)cimagf(d1));
    double complex m2 = __muldc3(dr, di, 2.0, -1.0), d2 = __divdc3(dr, di, 1.0, 2.0);
    CHECK(near(creal(m2), 10) && near(cimag(m2), 5), "__muldc3 %g %g", creal(m2), cimag(m2));
    CHECK(near(creal(d2), 2.2) && near(cimag(d2), -0.4), "__divdc3 %g %g", creal(d2), cimag(d2));
    volatile float finf = INFINITY, fnan = NAN;
    float complex zi; __real__ zi = finf; __imag__ zi = fnan;
    float complex mi = zi * (fr + fi * I);   // NaN result on the fast path: calls __mulsc3
    CHECK(isinf(crealf(mi)) || isinf(cimagf(mi)), "inf*z should be infinite: %g %g", (double)crealf(mi), (double)cimagf(mi));
    float complex cj = conjf(fz) * cprojf(fz);
    CHECK(near(crealf(cj), 25) && near(cimagf(cj), 0), "conjf*cprojf %g %g", (double)crealf(cj), (double)cimagf(cj));
}

// ------------------------------------------------------------------ 8. floating-point environment
static void test_fenv(void) {
    volatile double one = 1, three = 3, zero = 0, big = 1e308;
    CHECK(fegetround() == FE_TONEAREST, "initial rounding %x", fegetround());
    double nearest = one / three;
    CHECK(fesetround(FE_UPWARD) == 0 && fegetround() == FE_UPWARD, "FE_UPWARD");
    double up = one / three;
    fesetround(FE_DOWNWARD);
    double down = one / three;
    CHECK(fegetround() == FE_DOWNWARD, "FE_DOWNWARD");
    fesetround(FE_TOWARDZERO);
    double tz = -one / three;
    CHECK(fegetround() == FE_TOWARDZERO, "FE_TOWARDZERO");
    fesetround(FE_TONEAREST);
    double neg = -one / three;
    CHECK(up > nearest && down < up && (down == nearest || up == nearest), "directed rounding: %a %a %a", down, nearest, up);
    CHECK(tz > neg || tz == -down, "toward zero: %a %a", tz, neg);
    CHECK(fesetround(0x12345) != 0, "invalid rounding mode accepted");

    feclearexcept(FE_ALL_EXCEPT);
    CHECK(!fetestexcept(FE_DIVBYZERO | FE_OVERFLOW | FE_INVALID), "flags after clear: %x", fetestexcept(FE_ALL_EXCEPT));
    volatile double inf = one / zero; (void)inf;
    CHECK(fetestexcept(FE_DIVBYZERO) == FE_DIVBYZERO, "FE_DIVBYZERO not raised: %x", fetestexcept(FE_ALL_EXCEPT));
    CHECK(!fetestexcept(FE_OVERFLOW), "spurious FE_OVERFLOW");
    volatile double ov = big * big; (void)ov;
    CHECK(fetestexcept(FE_OVERFLOW), "FE_OVERFLOW not raised");
    feclearexcept(FE_DIVBYZERO);
    CHECK(!fetestexcept(FE_DIVBYZERO) && fetestexcept(FE_OVERFLOW), "feclearexcept(FE_DIVBYZERO)");
    feclearexcept(FE_ALL_EXCEPT);
    feraiseexcept(FE_UNDERFLOW | FE_INVALID);
    CHECK(fetestexcept(FE_ALL_EXCEPT & ~FE_INEXACT) == (FE_UNDERFLOW | FE_INVALID), "feraiseexcept: %x", fetestexcept(FE_ALL_EXCEPT));
    fexcept_t fl; fegetexceptflag(&fl, FE_INVALID);
    feclearexcept(FE_ALL_EXCEPT);
    fesetexceptflag(&fl, FE_INVALID);
    CHECK(fetestexcept(FE_ALL_EXCEPT & ~FE_INEXACT) == FE_INVALID, "fesetexceptflag: %x", fetestexcept(FE_ALL_EXCEPT));

    fenv_t env;
    fesetround(FE_UPWARD); feclearexcept(FE_ALL_EXCEPT); feraiseexcept(FE_DIVBYZERO);
    fegetenv(&env);
    fesetround(FE_TONEAREST); feclearexcept(FE_ALL_EXCEPT);
    fesetenv(&env);
    CHECK(fegetround() == FE_UPWARD && fetestexcept(FE_DIVBYZERO), "fegetenv/fesetenv round trip");
    fesetenv(FE_DFL_ENV);
    CHECK(fegetround() == FE_TONEAREST && !fetestexcept(FE_DIVBYZERO), "FE_DFL_ENV");

    fesetround(FE_DOWNWARD); feraiseexcept(FE_OVERFLOW);
    CHECK(feholdexcept(&env) == 0, "feholdexcept");
    CHECK(!fetestexcept(FE_OVERFLOW), "feholdexcept cleared flags");
    feraiseexcept(FE_DIVBYZERO);
    feupdateenv(&env);
    CHECK(fegetround() == FE_DOWNWARD && fetestexcept(FE_OVERFLOW) && fetestexcept(FE_DIVBYZERO), "feupdateenv");
    fesetenv(FE_DFL_ENV);
}

// ------------------------------------------------------------------ 9. sincos, nexttoward, strtold
static void test_long_double_helpers(void) {
    volatile float xf = 0.5f; volatile double xd = 0.5;
    float sf = sinf(xf), cf = cosf(xf);
    CHECK(near(sf, sin(0.5)) && near(cf, cos(0.5)), "sinf/cosf (__sincosf_stret): %g %g", (double)sf, (double)cf);
    double sd = sin(xd), cd = cos(xd);
    CHECK(near(sd, sin(0.5)) && near(cd, 0.8775825618903728), "sin/cos (__sincos_stret): %g %g", sd, cd);
    struct __float2 f2 = __sincosf_stret(xf);
    CHECK(near(f2.__sinval, sin(0.5)) && near(f2.__cosval, cos(0.5)), "__sincosf_stret: %g %g", (double)f2.__sinval, (double)f2.__cosval);
    struct __double2 d2 = __sincos_stret(xd);
    CHECK(near(d2.__sinval, sin(0.5)) && near(d2.__cosval, cos(0.5)), "__sincos_stret: %g %g", d2.__sinval, d2.__cosval);
    struct __float2 p2 = __sincospif_stret(xf);
    CHECK(near(p2.__sinval, 1) && fabsf(p2.__cosval) < 1e-6, "__sincospif_stret: %g %g", (double)p2.__sinval, (double)p2.__cosval);
    volatile double one = 1; volatile long double two = 2;
    CHECK(nexttoward(one, two) == nextafter(1.0, 2.0), "nexttoward: %a", nexttoward(one, two));
    CHECK(nexttoward(one, -two) == nextafter(1.0, 0.0), "nexttoward down: %a", nexttoward(one, -two));
    CHECK(nexttowardf((float)one, two) == nextafterf(1.0f, 2.0f), "nexttowardf: %a", (double)nexttowardf((float)one, two));
    CHECK(nexttowardf((float)one, 1.0L) == 1.0f, "nexttowardf equal");
    char *end; wchar_t *wend;
    long double l = strtold("2.5e3xyz", &end);
    CHECK(l == 2500.0L && !strcmp(end, "xyz"), "strtold %g", (double)l);
    l = wcstold(L"-0.75rest", &wend);
    CHECK(l == -0.75L && !wcscmp(wend, L"rest"), "wcstold %g", (double)l);
    long double m = 7.5L, ip;
    long double fr = modfl(m, &ip);
    CHECK(fr == 0.5L && ip == 7.0L, "modfl");
    CHECK(fabsl(-3.0L) == 3.0L && sqrtl(16.0L) == 4.0L, "fabsl/sqrtl");
}

// ------------------------------------------------------------------ 10. syscall, sem_open, shm_open
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static void test_syscalls(void) {
    CHECK(syscall(SYS_getpid) == getpid(), "syscall(SYS_getpid)");
    CHECK(syscall(SYS_kill, getpid(), 0) == 0, "syscall(SYS_kill, pid, 0)");
    char name[64]; snprintf(name, sizeof name, "/abi_bridge_%d", (int)getpid());
    sem_t *s = sem_open(name, O_CREAT | O_EXCL, 0600, 3);
    CHECK(s != SEM_FAILED, "sem_open: %s", strerror(errno));
    if (s != SEM_FAILED) {
        int got = 0; while (got < 5 && sem_trywait(s) == 0) got++;
        CHECK(got == 3, "sem_open initial value: %d", got);
        sem_close(s); sem_unlink(name);
    }
    int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0640);
    CHECK(fd >= 0, "shm_open: %s", strerror(errno));
    if (fd >= 0) {
        struct stat st; fstat(fd, &st);
        CHECK((st.st_mode & 0777) == 0640, "shm_open mode %o", st.st_mode & 0777);
        // a shared memory object maps at exactly its size, which need not be a multiple of
        // any page size (mapping past the object's size fails with EINVAL)
        size_t sz = 0x16410;
        CHECK(ftruncate(fd, sz) == 0, "ftruncate shm: %s", strerror(errno));
        char *a = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        char *b = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        CHECK(a != MAP_FAILED && b != MAP_FAILED, "mmap shm of 0x%zx bytes: %s", sz, strerror(errno));
        if (a != MAP_FAILED && b != MAP_FAILED) {
            a[0] = 'x'; a[sz - 1] = 'y';
            CHECK(b[0] == 'x' && b[sz - 1] == 'y' && a != b, "shm mappings do not share memory");
        }
        if (a != MAP_FAILED) munmap(a, sz);
        if (b != MAP_FAILED) munmap(b, sz);
        close(fd); shm_unlink(name);
    }
    fd = open("/dev/null", O_WRONLY | O_APPEND);
    CHECK(fd >= 0 && (fcntl(fd, F_GETFL) & O_APPEND), "open/fcntl");
    if (fd >= 0) close(fd);
}

// ------------------------------------------------------------------ 11. dlsym
typedef int (*asprintf_fn)(char **, const char *, ...);
typedef int (*sscanf_fn)(const char *, const char *, ...);
typedef long double (*strtold_fn)(const char *, char **);
typedef int (*fegetround_fn)(void);
int main(void);
static void test_dlsym(void) {
    asprintf_fn ap = (asprintf_fn)dlsym(RTLD_DEFAULT, "asprintf");
    char *s = NULL;
    int n = ap ? ap(&s, "%d-%s-%.2f-%2$s", 12, "ab", 1.5) : -1;
    CHECK(n == 13 && s && !strcmp(s, "12-ab-1.50-ab"), "asprintf via dlsym: %d %s", n, s ? s : "(null)");
    free(s);
    sscanf_fn sc = (sscanf_fn)dlsym(RTLD_DEFAULT, "sscanf");
    long double ld = 0; int k = 0;
    n = sc ? sc("4.5 9", "%Lf %d", &ld, &k) : -1;
    CHECK(n == 2 && ld == 4.5L && k == 9, "sscanf via dlsym: %d %g %d", n, (double)ld, k);
    void *self = dlopen(NULL, RTLD_NOW);
    strtold_fn st = (strtold_fn)dlsym(self ? self : RTLD_DEFAULT, "strtold");
    CHECK(st && st("0.25", NULL) == 0.25L, "strtold via dlsym");
    fegetround_fn fg = (fegetround_fn)dlsym(RTLD_DEFAULT, "fegetround");
    fesetround(FE_TOWARDZERO);
    CHECK(fg && fg() == FE_TOWARDZERO, "fegetround via dlsym");
    fesetround(FE_TONEAREST);
    CHECK(dlsym(RTLD_DEFAULT, "no_such_symbol_abi_bridge") == NULL, "missing symbol");
    CHECK(dlsym(RTLD_DEFAULT, "main") == (void *)main, "dlsym(main) should find the program's own main");
    CHECK(dlsym(RTLD_DEFAULT, "cpu_run") == NULL && dlsym(RTLD_DEFAULT, "bridge_init") == NULL, "emulator internals visible");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    test_signal_identity();
    test_setjmp_masks();
    test_longjmp_callbacks();
    test_callback_atomic();
    test_printf();
    test_scanf();
    test_pthread_cleanup();
    test_complex();
    test_fenv();
    test_long_double_helpers();
    test_syscalls();
    test_dlsym();
    if (failures) { printf("%d of %d checks FAILED\n", failures, checks); return 1; }
    printf("ALL PASSED: 0 failure(s) (%d checks)\n", checks);
    return 0;
}
