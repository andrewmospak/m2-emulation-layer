// An unallocated encoding must stop the program with a64run's "undefined instruction"-style
// report, the same under the JIT and the interpreter: here a SIMD load/store pair with opc = 3
// (which a64run once executed as a 128-bit pair).
#include <stdio.h>
int main(void) {
    static char buf[64];
    printf("before\n"); fflush(stdout);
    __asm__ volatile("mov x0, %0\n .inst 0xed000000 | (0 << 5) | 1" :: "r"(buf) : "x0", "memory");   // "stp" opc=3 q1, q0, [x0]
    printf("after: not stopped\n");
    return 0;
}
