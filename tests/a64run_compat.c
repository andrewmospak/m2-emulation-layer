// What a64run presents to arm64 programs beyond plain emulation: the machine as an Apple
// silicon Mac sees it (sysctl, uname, page size; these checks also hold natively on Apple
// silicon), and compatibility behavior of a64run's own (CFString accessors given a non-string,
// condition-variable wakeups that come just before the wait; these are a64run-specific).
//
// Self-checking: prints "ALL PASSED: 0 failure(s)" and exits 0, otherwise lists the failures.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>

static int failures, checks;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { failures++; printf("FAIL %s:%d: ", __func__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void test_machine(void) {
    char m[64] = ""; size_t n = sizeof m;
    CHECK(sysctlbyname("hw.machine", m, &n, NULL, 0) == 0 && !strcmp(m, "arm64") && n == 6, "hw.machine '%s' (%zu)", m, n);
    n = 2; char small[2];
    CHECK(sysctlbyname("hw.machine", small, &n, NULL, 0) == -1 && errno == ENOMEM, "hw.machine into a short buffer");
    n = 0;
    CHECK(sysctlbyname("hw.machine", NULL, &n, NULL, 0) == 0 && n == 6, "hw.machine size query: %zu", n);
    int mib[2] = { CTL_HW, HW_MACHINE }; n = sizeof m; m[0] = 0;
    CHECK(sysctl(mib, 2, m, &n, NULL, 0) == 0 && !strcmp(m, "arm64"), "CTL_HW/HW_MACHINE '%s'", m);
    struct utsname u;
    CHECK(uname(&u) == 0 && !strcmp(u.machine, "arm64") && !strcmp(u.sysname, "Darwin"), "uname machine '%s'", u.machine);
    int ps = getpagesize();
    CHECK(ps == 16384, "getpagesize %d", ps);
    int64_t q = 0; n = sizeof q;
    CHECK(sysctlbyname("hw.pagesize", &q, &n, NULL, 0) == 0 && q == ps && n == 8, "hw.pagesize %lld (%zu bytes)", (long long)q, n);
    int w = 0; n = sizeof w;
    CHECK(sysctlbyname("hw.pagesize", &w, &n, NULL, 0) == 0 && w == ps && n == 4, "hw.pagesize as int %d", w);
    w = 0; n = sizeof w;
    CHECK(sysctlbyname("vm.pagesize", &w, &n, NULL, 0) == 0 && w == ps, "vm.pagesize %d", w);
    mib[1] = HW_PAGESIZE; w = 0; n = sizeof w;
    CHECK(sysctl(mib, 2, &w, &n, NULL, 0) == 0 && w == ps, "CTL_HW/HW_PAGESIZE %d", w);
    int ncpu = 0; n = sizeof ncpu;
    CHECK(sysctlbyname("hw.ncpu", &ncpu, &n, NULL, 0) == 0 && ncpu > 0 && ncpu == sysconf(_SC_NPROCESSORS_CONF), "hw.ncpu %d", ncpu);
    int arm64 = 0; n = sizeof arm64;
    CHECK(sysctlbyname("hw.optional.arm64", &arm64, &n, NULL, 0) == 0 && arm64 == 1, "hw.optional.arm64");
    // CPU feature flags must match what the interpreter implements: SHA512/SM3/SM4 are complete
    // (tests/crypto_hash.c, tests/sm_crypto.c); SVE/SME are only partly implemented, so report 0
    static const struct { const char *name; int want; } feat[] = {
        {"hw.optional.arm.FEAT_SHA512", 1}, {"hw.optional.armv8_2_sha512", 1},
        {"hw.optional.arm.FEAT_SM3", 1}, {"hw.optional.arm.FEAT_SM4", 1},
        {"hw.optional.arm.FEAT_SVE", 0}, {"hw.optional.arm.FEAT_SVE2", 0},
        {"hw.optional.arm.FEAT_SME", 0}, {"hw.optional.arm.FEAT_SME2", 0},
    };
    for (size_t i = 0; i < sizeof feat / sizeof *feat; i++) {
        int v = -1; n = sizeof v;
        int r = sysctlbyname(feat[i].name, &v, &n, NULL, 0);
        CHECK(r == 0 && v == feat[i].want, "%s = %d (rc %d), want %d", feat[i].name, v, r, feat[i].want);
    }
}

// CFStringGetCStringPtr and friends given a CFData (an IORegistry property that is a string
// on Apple silicon and data on Intel Macs): no string, rather than a pointer into the data
static void test_cfstring_guard(void) {
    void *cf = dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", RTLD_NOW);
    CHECK(cf != NULL, "dlopen CoreFoundation");
    if (!cf) return;
    void *(*data_create)(void *, const void *, long) = dlsym(cf, "CFDataCreate");
    void *(*str_create)(void *, const char *, unsigned) = dlsym(cf, "CFStringCreateWithCString");
    const char *(*cstr_ptr)(void *, unsigned) = dlsym(cf, "CFStringGetCStringPtr");
    unsigned char (*get_cstr)(void *, char *, long, unsigned) = dlsym(cf, "CFStringGetCString");
    long (*get_len)(void *) = dlsym(cf, "CFStringGetLength");
    const void *(*chars_ptr)(void *) = dlsym(cf, "CFStringGetCharactersPtr");
    void (*release)(void *) = dlsym(cf, "CFRelease");
    const unsigned utf8 = 0x08000100;
    void *d = data_create(NULL, "AMD Radeon\0", 11);
    CHECK(cstr_ptr(d, utf8) == NULL, "CFStringGetCStringPtr(CFData) is not NULL");
    char buf[32] = "unchanged";
    CHECK(!get_cstr(d, buf, sizeof buf, utf8) && buf[0] == 0, "CFStringGetCString(CFData) '%s'", buf);
    CHECK(get_len(d) == 0 && chars_ptr(d) == NULL, "CFStringGetLength/CharactersPtr(CFData)");
    void *s = str_create(NULL, "Radeon", utf8);
    CHECK(get_len(s) == 6 && get_cstr(s, buf, sizeof buf, utf8) && !strcmp(buf, "Radeon"), "real CFString '%s'", buf);
    const char *p = cstr_ptr(s, utf8);
    CHECK(!p || !strcmp(p, "Radeon"), "CFStringGetCStringPtr of a CFString");
    release(d); release(s);
}

// A wakeup that comes after a thread has said it is about to wait but before it waits: the
// wait returns (a spurious wakeup, which POSIX allows) instead of sleeping out its timeout.
// A predicate loop still waits for the real condition.
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static volatile int go;
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void *late_broadcast(void *arg) {
    usleep(300000);
    pthread_mutex_lock(&mu); go = 1; pthread_cond_broadcast(&cv); pthread_mutex_unlock(&mu);
    return arg;
}
static void test_cond_early_wakeup(void) {
    pthread_cond_broadcast(&cv);                 // the "start" signal, sent just before the wait
    pthread_mutex_lock(&mu);
    struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl); dl.tv_sec += 5;
    double t0 = now_s();
    int r = pthread_cond_timedwait(&cv, &mu, &dl);
    double dt = now_s() - t0;
    CHECK(r == 0 && dt < 1.0, "wait right after a broadcast: r=%d after %.2fs", r, dt);
    // the same broadcast does not end a second wait
    clock_gettime(CLOCK_REALTIME, &dl); dl.tv_nsec += 200000000; if (dl.tv_nsec >= 1000000000) { dl.tv_sec++; dl.tv_nsec -= 1000000000; }
    r = pthread_cond_timedwait(&cv, &mu, &dl);
    CHECK(r == ETIMEDOUT, "second wait after one broadcast: r=%d", r);
    pthread_mutex_unlock(&mu);
    // predicate loop: one spurious return at most, then a real wait until the condition holds
    pthread_cond_broadcast(&cv);
    pthread_t th; pthread_create(&th, NULL, late_broadcast, NULL);
    pthread_mutex_lock(&mu);
    t0 = now_s(); int spins = 0;
    while (!go) { pthread_cond_wait(&cv, &mu); spins++; }
    dt = now_s() - t0;
    pthread_mutex_unlock(&mu);
    pthread_join(th, NULL);
    CHECK(go && dt > 0.25 && spins <= 2, "predicate loop: %.2fs, %d wakeups", dt, spins);
    pthread_cond_t c2; pthread_cond_init(&c2, NULL);
    CHECK(pthread_cond_signal(&c2) == 0 && pthread_cond_destroy(&c2) == 0, "signal/destroy");
}

// The guest's time sources agree: CNTVCT_EL0 / CNTFRQ_EL0, mach_absolute_time with
// mach_timebase_info, and hw.tbfrequency all measure the same interval.
#include <mach/mach_time.h>
static uint64_t rd_cntvct(void) { uint64_t v; __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v)); return v; }
static uint64_t rd_cntfrq(void) { uint64_t v; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v)); return v; }
static void test_timers(void) {
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    uint64_t tbf = 0; size_t sz = sizeof tbf; sysctlbyname("hw.tbfrequency", &tbf, &sz, 0, 0);
    uint64_t m0 = mach_absolute_time(), c0 = rd_cntvct(), u0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    usleep(200000);
    uint64_t m1 = mach_absolute_time(), c1 = rd_cntvct(), u1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    double ref = (u1 - u0) / 1e9;
    double mach = (double)(m1 - m0) * tb.numer / tb.denom / 1e9, cf = (double)(c1 - c0) / rd_cntfrq();
    double ctf = tbf ? (double)(c1 - c0) / tbf : 0, cmt = (double)(c1 - c0) * tb.numer / tb.denom / 1e9;
    #define NEAR(x) ((x) > ref * 0.9 && (x) < ref * 1.1)
    CHECK(NEAR(mach), "mach_absolute_time: %.3f s, uptime %.3f s", mach, ref);
    CHECK(NEAR(cf), "cntvct/cntfrq: %.3f s, uptime %.3f s", cf, ref);
    CHECK(NEAR(ctf), "cntvct/hw.tbfrequency: %.3f s, uptime %.3f s", ctf, ref);
    CHECK(NEAR(cmt), "cntvct as mach ticks: %.3f s, uptime %.3f s", cmt, ref);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    test_machine();
    test_cfstring_guard();
    test_cond_early_wakeup();
    test_timers();
    if (failures) { printf("%d of %d checks FAILED\n", failures, checks); return 1; }
    printf("ALL PASSED: 0 failure(s) (%d checks)\n", checks);
    return 0;
}
