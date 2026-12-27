// Run-once code: 20000 distinct functions, each called once (argv[1] times). Models start-up code,
// where translating costs more than interpreting once (the JIT's tiering keeps this cheap).
#include <stdio.h>
#include <stdlib.h>
#include FUNCS
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 1; uint64_t h = 1;
    for (int r = 0; r < reps; r++) for (int i = 0; i < N; i++) h = tab[i](h) + i;
    printf("%llx\n", (unsigned long long)h);
    return 0;
}
