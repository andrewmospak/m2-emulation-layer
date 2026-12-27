// Control-flow shapes for the JIT: fall-through into the next function, entry into the middle
// of an already translated block, very long blocks, page-straddling blocks, self loops with
// flag reuse, TBZ on high bits, indirect branches to many targets.
    .text
    .p2align 2
// x0 += 1 then falls through into fall_b (no ret)
    .globl _fall_a
_fall_a:
    add x0, x0, #1
    add x0, x0, x0, lsl #1
    .globl _fall_b
_fall_b:
    add x0, x0, #100
    ret

// mid_entry(x0, which): which==0 enters at the top, 1..3 at later instructions of the same block
    .globl _mid_top
_mid_top:
    add x0, x0, #1
    .globl _mid_1
_mid_1:
    eor x0, x0, x0, lsl #3
    .globl _mid_2
_mid_2:
    add x0, x0, #7
    .globl _mid_3
_mid_3:
    ror x0, x0, #5
    ret

// long straight-line block: 1500 instructions, no branch
    .globl _long_block
_long_block:
    .rept 500
    add x0, x0, x1
    eor x1, x1, x0, ror #13
    adds x2, x2, x0
    .endr
    adc x0, x0, x2
    ret

// block straddling a page boundary, with a flag-setter / consumer pair across it
    .p2align 12
    .space 4096 - 12
    .globl _straddle
_straddle:
    subs x2, x0, x1
    cset x3, hi
    csneg x0, x0, x1, ge
    add x0, x0, x3
    tbz x0, #40, 1f
    add x0, x0, #1
1:  ret

// self loop: count down x0 with sbcs/adcs flags carried through the backedge
    .globl _selfloop
_selfloop:
    mov x2, #0
    cmp x1, #0
1:  adcs x2, x2, x0
    sub x0, x0, #1
    ccmp x0, #0, #4, cs
    b.ne 1b
    mov x0, x2
    ret

// tbz/tbnz on every bit of x0: returns a bitmask rebuilt from branches
    .globl _tbits
_tbits:
    mov x1, #0
    .irp b, 0,1,2,3,5,8,13,21,31,32,33,34,40,47,48,55,62,63
    tbz x0, #\b, 1f
    orr x1, x1, #(1 << (\b % 32))
    eor x1, x1, #(1 << ((\b / 2) % 32))
1:
    tbnz w0, #(\b % 32), 2f
    add x1, x1, #3
2:
    .endr
    mov x0, x1
    ret

// computed jump over 256 targets (each target: 2 instructions), x0 = index, x1 = value
    .globl _jtab
_jtab:
    adr x9, 3f
    and x0, x0, #255
    add x9, x9, x0, lsl #3
    br x9
    .p2align 3
3:
    .set i, 0
    .rept 256
    add x1, x1, #(i % 4096)
    b 4f
    .set i, i + 1
    .endr
4:  mov x0, x1
    ret
