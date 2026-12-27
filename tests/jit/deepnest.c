// Nested host->guest calls: a qsort comparator that recurses through qsort again.
// Depth comes from argv[1]; native code handles any depth the stack allows.
#include <stdio.h>
#include <stdlib.h>
static int depth_left, maxd;
static int cmp(const void *a, const void *b) {
    if (depth_left > 0) { depth_left--; int v[2] = { 2, 1 }; qsort(v, 2, sizeof v[0], cmp); }
    return *(const int *)a - *(const int *)b;
}
int main(int argc, char **argv) {
    maxd = argc > 1 ? atoi(argv[1]) : 100; depth_left = maxd;
    int v[2] = { 5, 3 };
    qsort(v, 2, sizeof v[0], cmp);
    printf("depth %d ok %d %d\n", maxd, v[0], v[1]);
    return 0;
}
