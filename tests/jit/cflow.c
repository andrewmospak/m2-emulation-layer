#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
uint64_t fall_a(uint64_t), fall_b(uint64_t), mid_top(uint64_t), mid_1(uint64_t), mid_2(uint64_t), mid_3(uint64_t);
uint64_t long_block(uint64_t, uint64_t), straddle(uint64_t, uint64_t), selfloop(uint64_t, uint64_t), tbits(uint64_t), jtab(uint64_t, uint64_t);
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
// computed-goto interpreter with many indirect targets
static uint64_t vm(const uint8_t *prog, int n, uint64_t acc) {
    static void *ops[16] = { &&o0, &&o1, &&o2, &&o3, &&o4, &&o5, &&o6, &&o7, &&o8, &&o9, &&o10, &&o11, &&o12, &&o13, &&o14, &&o15 };
    int pc = 0;
#define NEXT do { if (pc >= n) return acc; goto *ops[prog[pc++] & 15]; } while (0)
    NEXT;
o0: acc += 1; NEXT;  o1: acc ^= acc >> 3; NEXT; o2: acc *= 3; NEXT; o3: acc -= 7; NEXT;
o4: acc = (acc << 5) | (acc >> 59); NEXT; o5: acc += pc; NEXT; o6: acc ^= 0x5555; NEXT; o7: acc = ~acc; NEXT;
o8: acc += acc >> 1; NEXT; o9: acc = acc * 2654435761u; NEXT; o10: acc -= acc >> 7; NEXT; o11: acc += 0x10001; NEXT;
o12: acc ^= acc << 9; NEXT; o13: acc = (int64_t)acc >> 3; NEXT; o14: acc += (acc & 1) ? 11 : 13; NEXT; o15: acc ^= pc * 77; NEXT;
}
typedef uint64_t (*fn_t)(uint64_t);
int main(void) {
    uint64_t h = 0;
    fn_t mids[4] = { mid_top, mid_1, mid_2, mid_3 };
    for (int r = 0; r < 20000; r++) {
        uint64_t a = rnd(), b = rnd();
        h = h * 31 + fall_a(a); h = h * 31 + fall_b(b);
        h = h * 31 + mids[r & 3](a); h = h * 31 + mids[(r >> 2) & 3](b);
        if ((r & 63) == 0) h = h * 31 + long_block(a, b);
        h = h * 31 + straddle(a, b) + straddle(b, a) + straddle(a & 0xff, a & 0xfff);
        h = h * 31 + selfloop(a & 255, b & 1);
        h = h * 31 + tbits(a) + tbits(r) + tbits(~(uint64_t)r << 32);
        h = h * 31 + jtab(a, b) + jtab(r, h);
    }
    printf("asm %016llx\n", (unsigned long long)h);
    uint8_t prog[4096];
    for (int i = 0; i < 4096; i++) prog[i] = (uint8_t)rnd();
    uint64_t acc = 1;
    for (int r = 0; r < 400; r++) acc = vm(prog + (r % 64), 4096 - 64, acc);
    printf("vm  %016llx\n", (unsigned long long)acc);
    // qsort with an indirect comparator, deep recursion through function pointers
    int *v = malloc(100000 * sizeof *v);
    for (int i = 0; i < 100000; i++) v[i] = (int)(rnd() & 0xffffff) - 0x800000;
    int cmp(const void *x, const void *y);
    qsort(v, 100000, sizeof *v, cmp);
    uint64_t s = 0; for (int i = 0; i < 100000; i++) s = s * 1000003 + (uint32_t)v[i];
    printf("qs  %016llx\n", (unsigned long long)s);
    return 0;
}
int cmp(const void *x, const void *y) { int a = *(const int *)x, b = *(const int *)y; return (a > b) - (a < b); }
