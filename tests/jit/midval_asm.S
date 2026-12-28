// mv_spin(volatile int *stop): x3, x5, x9 only ever hold 0x3333 / 0x5555 / 0x9999 (their inputs are
// constants), so a signal handler must never see anything else in them.
    .text
    .p2align 4
    .globl _mv_spin, _mv_loop, _mv_end
_mv_spin:
    mov x1, #0x1111
    mov x2, #0x2222
    mov x3, #0x3333
    mov x4, #0x4444
    mov x5, #0x5555
    mov x6, #0x9999
    mov x9, #0x9999
    mov x8, #0
_mv_loop:
    orr x3, x1, x2          // logical (shifted register): x3 = x1, then |= x2
    add x5, x4, x1          // add (shifted register)
    eor x9, x6, x8          // x8 = 0
    add x3, x3, #0          // more uses so that x3, x5, x9 are cached
    add x5, x5, #0
    add x9, x9, #0
    orr x3, x3, x3
    orr x5, x5, x5
    ldr w7, [x0]
    cbz w7, _mv_loop
_mv_end:
    mov x0, x3
    ret
