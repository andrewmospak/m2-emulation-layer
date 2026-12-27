// Two functions whose addresses differ by 16 MiB, called alternately through pointers: they once
// shared one slot of the JIT's lookup table, so every indirect call missed the inline probe.
#include <stdio.h>
#include <stdlib.h>
long fa(long), fb(long);
long (*volatile tab[2])(long) = { fa, fb };
int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 50000000, x = 1;
    long (*a)(long) = tab[0], (*b)(long) = tab[1];
    for (long i = 0; i < n; i++) { x = a(x); x = b(x); }
    printf("%lx\n", x);
    return 0;
}
