// Conway's Game of Life: a small terminal "app".
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#define W 40
#define H 20
int main(int argc, char **argv) {
    int gens = argc > 1 ? atoi(argv[1]) : 30;
    static unsigned char g[H][W], n[H][W];
    srand(42);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) g[y][x] = rand() % 4 == 0;
    for (int k = 0; k < gens; k++) {
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            int c = 0;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++)
                if (dx || dy) c += g[(y + dy + H) % H][(x + dx + W) % W];
            n[y][x] = c == 3 || (c == 2 && g[y][x]);
        }
        memcpy(g, n, sizeof g);
    }
    int alive = 0;
    for (int y = 0; y < H; y++) { for (int x = 0; x < W; x++) { putchar(g[y][x] ? '#' : '.'); alive += g[y][x]; } putchar('\n'); }
    printf("generation %d: %d alive\n", gens, alive);
    return 0;
}
