// Register-cache edge cases (see regcache.c): guest registers live in host registers inside a
// translated block, so every way out of a block must show the guest the right values.
    .text
    .p2align 2
// rc_fault(addr): a loop that keeps x1-x8 and v1-v4 dirty in cache registers, then a load from
// addr in the same block as more register updates (the fault must report all of them)
    .globl _rc_fault
_rc_fault:
    mov     x9, #10
    mov     x1, #1
    mov     x2, #2
    mov     x3, #3
    mov     x4, #4
    mov     x5, #5
    mov     x6, #6
    mov     x7, #7
    mov     x8, #8
    movi    v1.4s, #1
    movi    v2.4s, #2
    movi    v3.4s, #3
    movi    v4.2d, #0
1:  add     x1, x1, x2
    add     x2, x2, #3
    eor     x3, x3, x1
    lsl     x4, x1, #2
    add     x5, x4, x3
    sub     x6, x5, x2
    add     x7, x7, x6
    mul     x8, x7, x1
    add     v1.4s, v1.4s, v2.4s
    mul     v3.4s, v1.4s, v2.4s
    eor     v4.16b, v4.16b, v3.16b
    ext     v2.16b, v2.16b, v1.16b, #4
    subs    x9, x9, #1
    b.ne    1b
    add     x1, x1, #5
    add     v1.4s, v1.4s, v2.4s
    ldr     x10, [x0]
    add     x0, x10, x1
    ret
// rc_spin(&stop): x1-x6 and v1-v3 are rewritten with their own values in a hot loop until *stop;
// a signal handler checks them at whatever point the signal lands. Returns the iteration count.
    .globl _rc_spin
_rc_spin:
    movz    x1, #0x1111
    movz    x2, #0x2222, lsl #16
    movz    x3, #0x3333, lsl #32
    movn    x4, #0x4444
    movz    x5, #0x5555
    movz    x6, #0x6666
    movi    v1.16b, #0x11
    movi    v2.16b, #0x22
    movi    v3.16b, #0x33
    mov     x8, #0
1:  add     x1, x1, #0
    add     x2, x2, #0
    orr     x3, x3, xzr
    eor     x4, x4, xzr
    bic     x5, x5, xzr
    csel    x6, x6, x6, eq
    orr     v1.16b, v1.16b, v1.16b
    and     v2.16b, v2.16b, v2.16b
    mov     v3.d[1], v3.d[0]
    dup     v3.16b, v3.b[5]
    add     x8, x8, #1
    ldr     w9, [x0]
    cbz     w9, 1b
    mov     x0, x8
    ret
// rc_helper(x0): registers cached across instructions the JIT leaves to the interpreter (CNT,
// UADDLV, CRC32X, MRS FPSR) in the middle of a loop
    .globl _rc_helper
_rc_helper:
    mov     x9, #100
    mov     x2, #0
    mov     x3, x0
    dup     v1.2d, x0
    movi    v5.2d, #0
1:  add     x3, x3, x9
    eor     v1.16b, v1.16b, v5.16b
    cnt     v2.8b, v1.8b
    uaddlv  h3, v2.8b
    crc32x  w4, w4, x3
    fmov    w5, s3
    add     x2, x2, x5
    mrs     x6, fpsr
    add     x2, x2, x6
    add     x2, x2, x4
    dup     v5.2d, x2
    subs    x9, x9, #1
    b.ne    1b
    add     x0, x2, x3
    ret
