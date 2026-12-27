#include <stdio.h>
#include <time.h>
static long fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
int main(void) {
    clock_t t = clock();
    long r = fib(30);
    double s = (double)(clock() - t) / CLOCKS_PER_SEC;
    printf("fib(30)=%ld in %.2fs\n", r, s);
    return r != 832040;
}
