// Short native library calls from a hot guest loop (rand, strlen, memcmp, memchr, toupper, labs):
// what each crossing into the host libraries costs. Real programs do this a lot (PassMark's test
// set-up calls rand() for every matrix element).
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 3000000;
    static char buf[64] = "the quick brown fox jumps over the lazy dog";
    unsigned long s = 0;
    srand(1);
    for (long i = 0; i < n; i++) {
        unsigned r = (unsigned)rand();
        buf[r % 40] = (char)('a' + r % 26);
        s += r + strlen(buf) + (unsigned)(memcmp(buf, buf + 1, 8) > 0);
        s += (unsigned long)(memchr(buf, 'z', 43) != NULL) + (unsigned)toupper(buf[i & 31]) + (unsigned long)labs((long)r - 1000000000L);
    }
    printf("%lu\n", s);
    return 0;
}
