// sp_spin(volatile int *stop, uint64_t *bad): a hot loop that moves sp down by 1 KiB, fills the
// area with a pattern (pre-index pushes and plain stores), runs an interpreter helper (rbit) and
// an FP slow path, re-reads the pattern and moves sp back. A signal handler's frame placed from a
// stale sp would overwrite the pattern.
    .text
    .p2align 4
    .globl _sp_spin, _sp_loop, _sp_end
_sp_spin:
    stp x29, x30, [sp, #-16]!
    mov x2, #0
    movz x3, #0x7ff8, lsl #48
    fmov d3, x3
_sp_loop:
    add x2, x2, #1
    sub sp, sp, #1024
    mov x4, sp
    add x5, x2, #0x55
    mov x6, #0
1:  str x5, [x4], #8          // fill 1 KiB
    eor x5, x5, x2, lsl #3
    add x6, x6, #1
    cmp x6, #128
    b.lo 1b
    stp x2, x5, [sp, #-32]!   // push below the area (pre-index on sp)
    rbit x7, x2               // helper
    fmov d1, x2
    fadd d2, d1, d3           // NaN input: slow path
    ldp x8, x9, [sp], #32
    cmp x8, x2
    b.ne 9f
    mov x4, sp
    add x5, x2, #0x55
    mov x6, #0
2:  ldr x10, [x4], #8
    cmp x10, x5
    b.ne 9f
    eor x5, x5, x2, lsl #3
    add x6, x6, #1
    cmp x6, #128
    b.lo 2b
    add sp, sp, #1024
    ldr w11, [x0]
    cbz w11, _sp_loop
    b _sp_end
9:  add sp, sp, #1024
    ldr x12, [x1]
    add x12, x12, #1
    str x12, [x1]
    ldr w11, [x0]
    cbz w11, _sp_loop
_sp_end:
    ldp x29, x30, [sp], #16
    mov x0, x2
    ret
