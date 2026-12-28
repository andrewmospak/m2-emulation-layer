// An image with more initializers than a small fixed table holds (large C++ libraries have
// hundreds of static initializers): every one runs, once, in order, before main.
// Self-checking: prints "ALL PASSED" and exits 0.
#include <stdio.h>

static int order[600];
static volatile int ran;   // volatile: the compiler must not evaluate the initializers at build time
__attribute__((noinline)) static void record(int n) { int r = ran; if (r < 600) order[r] = n; ran = r + 1; }
#define CTOR(n) __attribute__((constructor)) static void init_##n(void) { record(n); }
#define C10(n) CTOR(n##0) CTOR(n##1) CTOR(n##2) CTOR(n##3) CTOR(n##4) CTOR(n##5) CTOR(n##6) CTOR(n##7) CTOR(n##8) CTOR(n##9)
#define C100(n) C10(n##0) C10(n##1) C10(n##2) C10(n##3) C10(n##4) C10(n##5) C10(n##6) C10(n##7) C10(n##8) C10(n##9)
C100(1) C100(2) C100(3) C100(4) C100(5)   // init_100 .. init_599: 500 initializers

int main(void) {
    int bad = 0;
    if (ran != 500) { printf("FAIL: %d of 500 initializers ran\n", ran); bad = 1; }
    for (int i = 1; i < ran && i < 500; i++)
        if (order[i] != order[i - 1] + 1) { printf("FAIL: initializer %d ran after %d\n", order[i], order[i - 1]); bad = 1; break; }
    if (bad) return 1;
    printf("ALL PASSED: 0 failure(s) (500 initializers, %d..%d)\n", order[0], order[499]);
    return 0;
}
