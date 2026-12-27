// libc-heavy: memcpy, strlen, strcmp, snprintf, strchr, strtol and string building.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 400000;
    char buf[512], tmp[64], *big = malloc(1 << 16);
    uint64_t h = 0; size_t total = 0;
    for (int r = 0; r < reps; r++) {
        int n = snprintf(buf, sizeof buf, "item-%d:%x:%s", r, r * 2654435761u, (r & 1) ? "odd" : "even");
        size_t len = strlen(buf);
        h = h * 131 + len + (size_t)n;
        memcpy(big + (r % 1000) * 64, buf, len + 1);
        strcpy(tmp, buf + 5);
        char *colon = strchr(tmp, ':'); if (colon) *colon = 0;
        long v = strtol(tmp, NULL, 10);
        h += (uint64_t)v;
        if (strcmp(buf, big + ((r + 7) % 1000) * 64) < 0) h ^= 0x9e3779b97f4a7c15ull;
        if (!(r % 64)) {
            big[0] = 0;
            for (int k = 0; k < 40; k++) strcat(big, "ab");
            total += strlen(big);
            memmove(big + 1, big, 60);
        }
        h ^= (uint64_t)(memchr(buf, ':', len) ? 1 : 0) << (r & 31);
    }
    printf("hash=%016llx total=%zu\n", (unsigned long long)h, total);
    free(big);
    return 0;
}
