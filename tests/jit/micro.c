// Micro-benchmarks for the JIT's weak spots. Usage: micro <kernel> [n]
// Every kernel prints a checksum, so JIT and interpreter output can be compared.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>
#include <stdint.h>
#include <math.h>

static size_t (*volatile p_strlen)(const char *) = strlen;
static int (*volatile p_abs)(int) = abs;

typedef long (*op_fn)(long, long);
static long f0(long a, long b) { return a + b; }
static long f1(long a, long b) { return a - b; }
static long f2(long a, long b) { return a ^ b; }
static long f3(long a, long b) { return a * 3 + b; }
static long f4(long a, long b) { return (a << 1) | (b & 1); }
static long f5(long a, long b) { return a > b ? a : b; }
static long f6(long a, long b) { return a & ~b; }
static long f7(long a, long b) { return a + (b >> 2); }
static op_fn ops[8] = { f0, f1, f2, f3, f4, f5, f6, f7 };

static __attribute__((noinline)) long tiny(long x) { return x * 7 + 1; }
static __attribute__((noinline)) long tiny2(long x) { return tiny(x) ^ (x >> 3); }

static jmp_buf jb;
static __attribute__((noinline)) void thrower(int v) { if (v & 1) longjmp(jb, v); }

static int cmp_int(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    const char *k = argc > 1 ? argv[1] : "all";
    long n = argc > 2 ? atol(argv[2]) : 0;
    int all = !strcmp(k, "all");
    unsigned long h = 0;
    if (all || !strcmp(k, "hostcall")) {          // trivial libc call in a loop
        long m = n ? n : 3000000; const char *s = "abc";
        for (long i = 0; i < m; i++) h += p_strlen(s + (i & 1)) + p_abs((int)i);
        printf("hostcall %lx\n", h);
    }
    if (all || !strcmp(k, "indcall")) {           // BLR through a table: indirect branch probe
        long m = n ? n : 20000000, a = 1;
        for (long i = 0; i < m; i++) a = ops[(i ^ (a & 3)) & 7](a, i);
        printf("indcall %lx\n", (unsigned long)a);
    }
    if (all || !strcmp(k, "calls")) {            // BL/RET of tiny functions
        long m = n ? n : 30000000, a = 1;
        for (long i = 0; i < m; i++) a += tiny2(a + i);
        printf("calls %lx\n", (unsigned long)a);
    }
    if (all || !strcmp(k, "switch")) {           // jump-table bytecode loop (BR)
        long m = n ? n : 30000000; unsigned long a = 1, b = 2; unsigned x = 12345;
        for (long i = 0; i < m; i++) {
            x = x * 1103515245u + 12345u;
            switch ((x >> 16) % 12) {
            case 0: a += b; break; case 1: a ^= b << 1; break; case 2: b += a >> 3; break;
            case 3: a = a * 5 + 1; break; case 4: b ^= a; break; case 5: a -= b; break;
            case 6: b = b * 3; break; case 7: a = (a << 7) | (a >> 57); break; case 8: b -= 7; break;
            case 9: a += i; break; case 10: b ^= i; break; default: a ^= 0x55; break;
            }
        }
        printf("switch %lx\n", a ^ b);
    }
    if (all || !strcmp(k, "fp")) {               // scalar double arithmetic
        long m = n ? n : 10000000; double a = 1.0, b = 0.5, s = 0;
        for (long i = 0; i < m; i++) { a = a * 1.0000001 + b; b = b * 0.999999 - 1e-9; s += a / (b + 2.0); if (a > 1e6) a = 1.0; }
        printf("fp %.17g\n", s);
    }
    if (all || !strcmp(k, "fcvt")) {             // int<->fp conversions and compares
        long m = n ? n : 10000000; long acc = 0;
        for (long i = 0; i < m; i++) { double d = (double)i * 0.37; long t = (long)d; acc += t > (long)(i / 3) ? t : -t; }
        printf("fcvt %lx\n", (unsigned long)acc);
    }
    if (all || !strcmp(k, "sqrt")) {             // libm call vs inline fsqrt
        long m = n ? n : 5000000; double s = 0;
        for (long i = 0; i < m; i++) s += sqrt((double)i) + floor((double)i * 0.5);
        printf("sqrt %.17g\n", s);
    }
    if (all || !strcmp(k, "longjmp")) {          // setjmp/longjmp (host calls)
        long m = n ? n : 300000; volatile long c = 0;
        for (long i = 0; i < m; i++) { if (setjmp(jb)) c++; else thrower((int)i); }
        printf("longjmp %ld\n", (long)c);
    }
    if (all || !strcmp(k, "qsort")) {            // many small qsorts: callbacks
        long m = n ? n : 20000; int v[64];
        for (long r = 0; r < m; r++) {
            unsigned x = (unsigned)r * 2654435761u;
            for (int i = 0; i < 64; i++) { x = x * 1664525u + 1013904223u; v[i] = (int)(x >> 8); }
            qsort(v, 64, sizeof v[0], cmp_int);
            h = h * 31 + (unsigned)v[17];
        }
        printf("qsort %lx\n", h);
    }
    if (all || !strcmp(k, "malloc")) {           // malloc/free host calls
        long m = n ? n : 2000000; void *p[16] = {0};
        for (long i = 0; i < m; i++) { int j = (int)(i & 15); free(p[j]); p[j] = malloc((size_t)(16 + (i & 255))); ((char *)p[j])[0] = (char)i; h += ((unsigned char *)p[j])[0]; }
        for (int j = 0; j < 16; j++) free(p[j]);
        printf("malloc %lx\n", h);
    }
    if (all || !strcmp(k, "memcpy")) {           // memcpy/memcmp host calls on short buffers
        long m = n ? n : 3000000; char a[64], b[64]; memset(a, 1, 64); memset(b, 0, 64);
        for (long i = 0; i < m; i++) { a[i & 63] = (char)i; memcpy(b, a, 8 + (i & 31)); h += (unsigned)(memcmp(a, b, 40) > 0) + (unsigned char)b[3];   /* only the sign is portable */ }
        printf("memcpy %lx\n", h);
    }
    if (all || !strcmp(k, "excl")) {             // LDXR/STXR loop (exclusives run in the helper)
        long m = n ? n : 10000000; static uint64_t ctr;
        for (long i = 0; i < m; i++) {
            uint64_t t; uint32_t fail;
#ifdef __aarch64__
            __asm__ volatile("1: ldaxr %0, [%2]\n add %0, %0, #1\n stlxr %w1, %0, [%2]\n cbnz %w1, 1b" : "=&r"(t), "=&r"(fail) : "r"(&ctr) : "memory");
#else
            (void)t; (void)fail; __atomic_fetch_add(&ctr, 1, __ATOMIC_SEQ_CST);
#endif
        }
        printf("excl %llu\n", (unsigned long long)ctr);
    }
    if (all || !strcmp(k, "vec")) {              // integer NEON in a loop (all helper today)
        long m = n ? n : 2000000; uint32_t x[4] = { 1, 2, 3, 4 };
        for (long i = 0; i < m; i++) {
#ifdef __aarch64__
            __asm__ volatile("ld1 {v0.4s}, [%0]\n movi v1.4s, #3\n add v0.4s, v0.4s, v1.4s\n eor v0.16b, v0.16b, v1.16b\n ushr v2.4s, v0.4s, #3\n orr v0.16b, v0.16b, v2.16b\n st1 {v0.4s}, [%0]" : : "r"(x) : "v0", "v1", "v2", "memory");
#else
            for (int j = 0; j < 4; j++) { uint32_t v = (x[j] + 3) ^ 3; x[j] = v | (v >> 3); }
#endif
        }
        printf("vec %x %x %x %x\n", x[0], x[1], x[2], x[3]);
    }
    return 0;
}
