// Edge cases of the host call paths (call plans, direct import-stub calls, host thunks, pure calls):
// packed stack arguments, guest function pointers kept by native code, guest callbacks in structs,
// hot indirect calls mixing native and guest targets, the FP environment around libm calls, errno
// and variadic calls, a GOT slot rebound at run time, signals during host calls, and guest
// callbacks run on many native threads. Self-checking: exit 0 when everything matches.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <math.h>
#include <fenv.h>
#include <pthread.h>
#include <dispatch/dispatch.h>
#include <limits.h>
#include <sys/stat.h>
#include <CoreFoundation/CoreFoundation.h>
#include <CommonCrypto/CommonCryptor.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <sys/mman.h>
#include <mach/mach.h>
#include <signal.h>
#include <sys/time.h>

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// 1. packed byte arguments on the stack (CFUUIDCreateWithBytes: 16 UInt8, 10 of them on the stack)
static void t_uuid(void) {
    for (int r = 0; r < 3000; r++) {
        UInt8 b[16]; for (int i = 0; i < 16; i++) b[i] = (UInt8)(r * 7 + i * 31 + (i & 1 ? 0x80 : 0));
        CFUUIDRef u = CFUUIDCreateWithBytes(NULL, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
        CFUUIDBytes o = CFUUIDGetUUIDBytes(u);
        if (memcmp(&o, b, 16)) { CHECK(0, "uuid round %d", r); CFRelease(u); return; }
        CFRelease(u);
    }
    printf("uuid ok\n");
}

// 2. CCCrypt: 11 arguments, mixed sizes; AES-128 ECB known answer (FIPS-197)
static void t_cccrypt(void) {
    static const uint8_t key[16] = {0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f};
    static const uint8_t pt[16] = {0x00,0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88,0x99,0xaa,0xbb,0xcc,0xdd,0xee,0xff};
    static const uint8_t ct[16] = {0x69,0xc4,0xe0,0xd8,0x6a,0x7b,0x04,0x30,0xd8,0xcd,0xb7,0x80,0x70,0xb4,0xc5,0x5a};
    for (int r = 0; r < 2000; r++) {
        uint8_t out[32]; size_t moved = 12345;
        CCCryptorStatus s = CCCrypt(kCCEncrypt, kCCAlgorithmAES, kCCOptionECBMode, key, 16, NULL, pt, 16, out, sizeof out, &moved);
        if (s != kCCSuccess || moved != 16 || memcmp(out, ct, 16)) { CHECK(0, "cccrypt r=%d s=%d moved=%zu", r, s, moved); return; }
    }
    printf("cccrypt ok\n");
}

// 3. guest function pointers through native storage keep their identity and stay callable
static int gfn(int x) { return x * 3 + 1; }
static void t_fnptr_identity(void) {
    const void *vals[2] = { (const void *)gfn, (const void *)t_uuid };
    CFArrayRef a = CFArrayCreate(NULL, vals, 2, NULL);
    for (int r = 0; r < 2000; r++) {
        const void *p = CFArrayGetValueAtIndex(a, 0);
        if (p != (const void *)gfn) { CHECK(0, "cfarray identity %p != %p", p, (void *)gfn); break; }
        if (((int (*)(int))p)(r) != r * 3 + 1) { CHECK(0, "cfarray call"); break; }
    }
    CFRelease(a);
    pthread_key_t k; pthread_key_create(&k, NULL);
    for (int r = 0; r < 2000; r++) {
        pthread_setspecific(k, (const void *)gfn);
        void *p = pthread_getspecific(k);
        if (p != (void *)gfn) { CHECK(0, "tsd identity %p != %p", p, (void *)gfn); break; }
        if (((int (*)(int))p)(r) != r * 3 + 1) { CHECK(0, "tsd call"); break; }
    }
    printf("fnptr identity ok\n");
}

// 4. CFArray with guest callbacks (a struct of guest function pointers passed as "*")
static int n_retain, n_release, n_equal;
static const void *cb_retain(CFAllocatorRef al, const void *v) { (void)al; n_retain++; return v; }
static void cb_release(CFAllocatorRef al, const void *v) { (void)al; (void)v; n_release++; }
static Boolean cb_equal(const void *a, const void *b) { n_equal++; return (*(const int *)a % 100) == (*(const int *)b % 100); }
static void t_callbacks(void) {
    CFArrayCallBacks cb = { 0, cb_retain, cb_release, NULL, cb_equal };
    static int v[50]; const void *vp[50];
    for (int i = 0; i < 50; i++) { v[i] = i; vp[i] = &v[i]; }
    for (int r = 0; r < 200; r++) {
        CFMutableArrayRef a = CFArrayCreateMutable(NULL, 0, &cb);
        for (int i = 0; i < 50; i++) CFArrayAppendValue(a, vp[i]);
        int probe = 1000 + r % 50;
        CFIndex ix = CFArrayGetFirstIndexOfValue(a, CFRangeMake(0, 50), &probe);
        if (ix != r % 50) { CHECK(0, "callbacks ix=%ld", (long)ix); CFRelease(a); break; }
        CFRelease(a);
    }
    CHECK(n_retain == 200 * 50 && n_release == 200 * 50, "retain %d release %d", n_retain, n_release);
    CHECK(n_equal > 0, "equal callback never called");
    printf("callbacks ok\n");
}

// 5. hot indirect calls alternating between native (pure and plan) and guest functions
static size_t my_len(const char *s) { size_t n = 0; while (s[n]) n++; return n + 1000; }
static void t_mixed_indirect(void) {
    size_t (*volatile f[3])(const char *) = { strlen, my_len, (size_t (*)(const char *))atol };
    const char *strs[4] = { "12", "345", "", "9999999" };
    unsigned long long acc = 0;
    unsigned long long ref = 0;
    for (int r = 0; r < 300000; r++) acc = acc * 31 + f[r % 3](strs[(r / 3) % 4]);
    for (int r = 0; r < 300000; r++) {
        const char *t = strs[(r / 3) % 4]; size_t n = 0, v = 0; while (t[n]) v = v * 10 + (size_t)(t[n++] - '0');
        ref = ref * 31 + (r % 3 == 0 ? n : r % 3 == 1 ? n + 1000 : v);
    }
    CHECK(acc == ref, "mixed indirect %llu != %llu", acc, ref);
    printf("mixed indirect ok\n");
}

// 6. FP environment around libm calls made through pointers: rounding mode in, exception flags out
static void t_fenv(void) {
    double (*volatile frint)(double) = rint, (*volatile fsqrt)(double) = sqrt, (*volatile flog)(double) = log;
    long (*volatile flrint)(double) = lrint;
    int modes[4] = { FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO };
    double sum = 0; long ls = 0;
    for (int r = 0; r < 40000; r++) {
        fesetround(modes[r & 3]);
        double x = (r % 7) - 3.5 + (r % 3) * 0.25;
        sum += frint(x); ls += flrint(x);
        double want; long lwant;
        __asm__ volatile("frintx %d0, %d1" : "=w"(want) : "w"(x));
        lwant = (long)want;
        if (frint(x) != want || flrint(x) != lwant) { CHECK(0, "rint mode %d x %f got %f want %f", r & 3, x, frint(x), want); break; }
    }
    fesetround(FE_TONEAREST);
    printf("fenv rint ok\n"); (void)sum; (void)ls;
    int bad = 0;
    for (int r = 0; r < 2000; r++) {
        feclearexcept(FE_ALL_EXCEPT);
        volatile double y = fsqrt(-1.0 - r); (void)y;
        if (!fetestexcept(FE_INVALID)) bad |= 1;
        feclearexcept(FE_ALL_EXCEPT);
        y = flog(0.0);
        if (!fetestexcept(FE_DIVBYZERO)) bad |= 2;
        feclearexcept(FE_ALL_EXCEPT);
        y = fsqrt(4.0);
        if (fetestexcept(FE_INVALID | FE_DIVBYZERO)) bad |= 4;
    }
    static volatile double vz = 0.0, vm1 = -1.0, vbig = 1000.0;
    for (int r = 0; r < 2000; r++) {              // direct calls (through the import stub)
        feclearexcept(FE_ALL_EXCEPT);
        volatile double y = log(vz); (void)y;
        if (!fetestexcept(FE_DIVBYZERO)) bad |= 8;
        feclearexcept(FE_ALL_EXCEPT);
        y = pow(vm1, 0.5);
        if (!fetestexcept(FE_INVALID)) bad |= 16;
        feclearexcept(FE_ALL_EXCEPT);
        y = exp(vbig);
        if (!fetestexcept(FE_OVERFLOW)) bad |= 32;
        feclearexcept(FE_ALL_EXCEPT);
        y = exp(vz);
        if (fetestexcept(FE_ALL_EXCEPT & ~FE_INEXACT)) bad |= 64;
    }
    CHECK(!bad, "fenv flags bad=%d", bad);
    printf("fenv flags ok\n");
}

// 7. errno set by native functions on the fast paths, and variadic open/fcntl
static void t_errno_variadic(void) {
    long (*volatile fstrtol)(const char *, char **, int) = strtol;
    int bad = 0;
    for (int r = 0; r < 20000; r++) {
        errno = 0;
        long v = fstrtol(r & 1 ? "99999999999999999999999" : "42", NULL, 10);
        if (r & 1 ? (v != LONG_MAX || errno != ERANGE) : (v != 42 || errno != 0)) bad++;
        errno = 0;
        if (close(-1) != -1 || errno != EBADF) bad++;
    }
    CHECK(!bad, "errno bad=%d", bad);
    printf("errno ok\n");
    char path[] = "/tmp/a64run_call_edgeXXXXXX";
    int t = mkstemp(path); close(t); unlink(path);
    umask(022);
    int fd = open(path, O_CREAT | O_WRONLY | O_EXCL, 0640);
    struct stat st; fstat(fd, &st);
    CHECK((st.st_mode & 0777) == 0640, "open mode %o", st.st_mode & 0777);
    CHECK(fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 && fcntl(fd, F_GETFD) == FD_CLOEXEC, "fcntl");
    close(fd); unlink(path);
    printf("variadic ok\n");
}

// 8. a GOT slot rebound at run time (fishhook style): calls must follow the slot
static size_t fake_strlen(const char *s) { (void)s; return 777; }
static const char *volatile hello = "hello";
static __attribute__((noinline)) size_t call_strlen(const char *s) { (void)s; return strlen(hello); }
static void t_rebind(void) {
    extern const struct mach_header_64 __dso_handle; const struct mach_header_64 *mh = &__dso_handle;
    unsigned long sz = 0;
    uint8_t *got = getsectiondata(mh, "__DATA_CONST", "__got", &sz);
    if (!got) got = getsectiondata(mh, "__DATA", "__got", &sz);
    void **slot = NULL;
    for (unsigned long i = 0; got && i + 8 <= sz; i += 8) if (*(void **)(got + i) == (void *)strlen) slot = (void **)(got + i);
    if (!slot) { printf("rebind: no slot\n"); return; }
    uintptr_t ps = (uintptr_t)getpagesize(), pg = (uintptr_t)slot & ~(ps - 1);
    if (vm_protect(mach_task_self(), pg, ps, 0, VM_PROT_READ | VM_PROT_WRITE | VM_PROT_COPY)) { printf("rebind: vm_protect failed\n"); return; }
    size_t a = 0, b = 0, c = 0;
    for (int r = 0; r < 50000; r++) a += call_strlen("hello");
    *slot = (void *)fake_strlen;
    for (int r = 0; r < 50000; r++) b += call_strlen("hello");
    *slot = (void *)strlen;
    for (int r = 0; r < 50000; r++) c += call_strlen("hello");
    CHECK(a == 5 * 50000 && b == 777 * 50000 && c == 5 * 50000, "rebind %zu %zu %zu", a, b, c);
    printf("rebind ok\n");
}

// 9. a signal handler making host calls while the interrupted thread is in hot host calls
static volatile sig_atomic_t n_sig; static volatile size_t sig_acc;
static void on_alrm(int s) { (void)s; char b[64]; memcpy(b, "tick 12345", 11); sig_acc += strlen(b) + (size_t)labs(-(long)n_sig); n_sig++; }
static void t_signals(void) {
    signal(SIGALRM, on_alrm);
    struct itimerval it = { { 0, 500 }, { 0, 500 } };
    setitimer(ITIMER_REAL, &it, NULL);
    unsigned long long acc = 0;
    char buf[64];
    for (int r = 0; n_sig < 200 && r < 50000000; r++) {
        snprintf(buf, sizeof buf, "%d", r & 1023);
        acc += strlen(buf) + (unsigned long long)atoi(buf) + (unsigned long long)labs(-(long)r & 7);
        if (r < 20000000 && acc == 0) break;
    }
    struct itimerval off = { { 0, 0 }, { 0, 0 } };
    setitimer(ITIMER_REAL, &off, NULL);
    signal(SIGALRM, SIG_DFL);
    CHECK(n_sig >= 200, "signals %d", (int)n_sig);
    printf("signals ok\n");
}

// 10. guest comparators and work functions handed to native code, on many threads at once
static int cmp_int(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static int sorted[1000];
static volatile long apply_bad;
static void apply_work(void *ctx, size_t i) {
    int key = (int)(i * 7 % 1000) * 3;
    int *p = bsearch(&key, sorted, 1000, sizeof(int), cmp_int);
    char buf[32]; int n = snprintf(buf, sizeof buf, "%d", key);
    if (!p || *p != key || (int)strlen(buf) != n || ctx != (void *)sorted) __atomic_add_fetch(&apply_bad, 1, __ATOMIC_RELAXED);
}
static void t_threads(void) {
    for (int i = 0; i < 1000; i++) sorted[i] = i * 3;
    for (int r = 0; r < 20; r++) dispatch_apply_f(2000, dispatch_get_global_queue(0, 0), sorted, apply_work);
    CHECK(apply_bad == 0, "apply bad %ld", apply_bad);
    printf("threads ok\n");
}

int main(void) { setvbuf(stdout, NULL, _IONBF, 0);
    t_uuid(); t_cccrypt(); t_fnptr_identity(); t_callbacks(); t_mixed_indirect(); t_fenv(); t_errno_variadic(); t_rebind(); t_signals(); t_threads();
    printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
