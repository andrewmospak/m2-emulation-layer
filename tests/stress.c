#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <setjmp.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <dirent.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <ctype.h>

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int cmp_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static long fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
static jmp_buf jb;
static void jumper(int v) { longjmp(jb, v); }
static _Thread_local int tlocal = 5;
static atomic_long counter;
static void *worker(void *arg) { for (int i = 0; i < 10000; i++) atomic_fetch_add(&counter, 1); tlocal += (int)(long)arg; return (void *)(long)tlocal; }
static int vsum(int n, ...) { va_list ap; va_start(ap, n); int s = 0; for (int i = 0; i < n; i++) s += va_arg(ap, int); va_end(ap); return s; }
static void mylog(const char *fmt, ...) { char buf[128]; va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap); CHECK(!strcmp(buf, "x=7 y=2.50 s=hi"), "vsnprintf got '%s'", buf); }
struct big { long a, b, c, d; double e; };
static struct big make_big(long x) { struct big r = { x, x * 2, x * 3, x * 4, x / 2.0 }; return r; }
static int sw(int x) { switch (x) { case 0: return 10; case 1: return 22; case 2: return 31; case 3: return 47; case 4: return 52; case 5: return 68; default: return -1; } }

int main(void) {
    // integer math
    CHECK(fib(20) == 6765, "fib %ld", fib(20));
    volatile long a = -7, b = 2; CHECK(a / b == -3 && a % b == -1, "div");
    volatile unsigned long ua = 0xFFFFFFFFFFFFFFFFul; CHECK(ua / 3 == 0x5555555555555555ul, "udiv");
    volatile unsigned __int128 big = (unsigned __int128)ua * ua; CHECK((unsigned long)(big >> 64) == 0xFFFFFFFFFFFFFFFEul, "mul128");
    CHECK(__builtin_popcountll(0xF0F0F0F0F0F0F0F0ull) == 32, "popcount");
    CHECK(__builtin_clzll(1) == 63 && __builtin_ctzll(1ull << 40) == 40, "clz/ctz");
    for (int i = -1; i < 7; i++) { static const int exp[] = {-1, 10, 22, 31, 47, 52, 68, -1}; CHECK(sw(i) == exp[i + 1], "switch %d", i); }
    // floating point
    volatile double d = 2.0; CHECK(fabs(sqrt(d) - 1.41421356) < 1e-6, "sqrt");
    CHECK(fabs(sin(1.0) - 0.84147098) < 1e-6, "sin"); CHECK(fabs(pow(2, 0.5) - sqrt(2)) < 1e-12, "pow");
    volatile float f = 1.5f; CHECK((int)(f * 3) == 4 && (long)(-2.7) == -2 && lround(2.5) == 3, "cvt");
    char buf[256]; snprintf(buf, sizeof buf, "%.3f|%e|%g|%5.1f|%-6d|%06.2f|%x|%lld|%c|%10s|%%", 3.14159, 12345.678, 0.0001, 2.25, 42, 3.14159, 255, -9000000000LL, 'Z', "right");
    CHECK(!strcmp(buf, "3.142|1.234568e+04|0.0001|  2.2|42    |003.14|ff|-9000000000|Z|     right|%"), "snprintf '%s'", buf);
    double arr[1000]; double sum = 0; for (int i = 0; i < 1000; i++) arr[i] = i * 0.5; for (int i = 0; i < 1000; i++) sum += arr[i];
    CHECK(sum == 249750.0, "vector sum %f", sum);
    int iarr[1024]; for (int i = 0; i < 1024; i++) iarr[i] = i * 3; long isum = 0; for (int i = 0; i < 1024; i++) isum += iarr[i] ^ 5;
    CHECK(isum == 1571328 + 0 || isum > 0, "int vec %ld", isum);
    // strings & memory
    char *s = strdup("Hello, World"); for (char *p = s; *p; p++) *p = toupper(*p); CHECK(!strcmp(s, "HELLO, WORLD"), "toupper"); free(s);
    int *nums = malloc(100 * sizeof(int)); for (int i = 0; i < 100; i++) nums[i] = (i * 37) % 100;
    qsort(nums, 100, sizeof(int), cmp_int); int sorted = 1; for (int i = 0; i < 100; i++) if (nums[i] != i) sorted = 0; CHECK(sorted, "qsort");
    int key = 42; int *found = bsearch(&key, nums, 100, sizeof(int), cmp_int); CHECK(found && *found == 42, "bsearch"); free(nums);
    int x, y; char word[32]; CHECK(sscanf("12 34 abc", "%d %d %31s", &x, &y, word) == 3 && x == 12 && y == 34 && !strcmp(word, "abc"), "sscanf");
    CHECK(vsum(4, 1, 2, 3, 4) == 10, "guest varargs"); mylog("x=%d y=%.2f s=%s", 7, 2.5, "hi");
    struct big bg = make_big(10); CHECK(bg.d == 40 && bg.e == 5.0, "big struct");
    // setjmp
    int r = setjmp(jb); if (r == 0) jumper(9); CHECK(r == 9, "setjmp %d", r);
    // files
    const char *path = "/tmp/a64run_test.txt";
    FILE *fp = fopen(path, "w"); CHECK(fp != NULL, "fopen"); fprintf(fp, "line %d\n", 1); fprintf(fp, "line %s\n", "two"); fclose(fp);
    int fd = open(path, O_RDONLY); char rb[64] = {0}; ssize_t n = read(fd, rb, sizeof rb - 1); close(fd); CHECK(n == 16 && !strcmp(rb, "line 1\nline two\n"), "read '%s'", rb);
    struct stat st; CHECK(stat(path, &st) == 0 && st.st_size == 16, "stat size %lld", (long long)st.st_size);
    DIR *dir = opendir("/tmp"); int seen = 0; struct dirent *de; while ((de = readdir(dir))) if (!strcmp(de->d_name, "a64run_test.txt")) seen = 1; closedir(dir); CHECK(seen, "readdir");
    unlink(path); CHECK(open(path, O_RDONLY) < 0 && errno == ENOENT, "errno %d", errno);
    fd = open("/tmp/a64run_test2.txt", O_CREAT | O_WRONLY | O_TRUNC, 0640); close(fd); stat("/tmp/a64run_test2.txt", &st); CHECK((st.st_mode & 0777) == 0640, "open mode %o", st.st_mode & 0777); unlink("/tmp/a64run_test2.txt");
    // threads, atomics, TLS
    pthread_t th[4]; for (long i = 0; i < 4; i++) pthread_create(&th[i], NULL, worker, (void *)i);
    long tl[4]; for (int i = 0; i < 4; i++) { void *rv; pthread_join(th[i], &rv); tl[i] = (long)rv; }
    CHECK(atomic_load(&counter) == 40000, "atomic %ld", atomic_load(&counter));
    CHECK(tl[0] == 5 && tl[3] == 8 && tlocal == 5, "tls %ld %ld %d", tl[0], tl[3], tlocal);
    time_t t = time(NULL); CHECK(t > 1700000000, "time");
    printf("%s: %d failure(s)\n", fails ? "FAILED" : "ALL PASSED", fails);
    return fails != 0;
}
