// vj_spin(Ctx *x0): loads x1-x16, x19-x28, q1-q31 from the context, runs the body x19 times
// (counter x20), stores them back. The body is one self-looping block mixing cached GPR/V
// registers, an interpreter helper (RBIT), FP slow paths (NaN inputs), writeback addressing,
// pairs, SIMD loads and flags. Every register j holds F_j(n) after iteration n (see sigctx.c).
    .text
    .p2align 4
    .globl _vj_spin, _vj_body, _vj_body_end
_vj_spin:
    stp x29, x30, [sp, #-176]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    ldp x1, x2, [x0, #8]
    ldp x3, x4, [x0, #24]
    ldp x5, x6, [x0, #40]
    ldp x7, x8, [x0, #56]
    ldp x9, x10, [x0, #72]
    ldp x11, x12, [x0, #88]
    ldp x13, x14, [x0, #104]
    ldp x15, x16, [x0, #120]
    ldp x19, x20, [x0, #152]
    ldp x21, x22, [x0, #168]
    ldp x23, x24, [x0, #184]
    ldp x25, x26, [x0, #200]
    ldp x27, x28, [x0, #216]
    add x17, x0, #256
    ldr q0, [x17]
    ldp q1, q2, [x17, #16]
    ldp q3, q4, [x17, #48]
    ldp q5, q6, [x17, #80]
    ldp q7, q8, [x17, #112]
    ldp q9, q10, [x17, #144]
    ldp q11, q12, [x17, #176]
    ldp q13, q14, [x17, #208]
    ldp q15, q16, [x17, #240]
    ldp q17, q18, [x17, #272]
    ldp q19, q20, [x17, #304]
    ldp q21, q22, [x17, #336]
    ldp q23, q24, [x17, #368]
    ldp q25, q26, [x17, #400]
    ldp q27, q28, [x17, #432]
    ldp q29, q30, [x17, #464]
    ldr q31, [x17, #496]
    b _vj_body
    .p2align 4
_vj_body:
    add x20, x20, #1                 // 0
    add x1, x20, #7                  // 1
    lsl x2, x20, #3                  // 2
    ldr x3, [x9, x20, lsl #3]        // 3  T[n]
    eor x4, x3, x1                   // 4
    rbit x5, x20                     // 5  (interpreter helper)
    add x6, x5, x2                   // 6
    fadd d1, d1, d2                  // 7  n
    orr x7, x22, x20                 // 8
    fmov d9, x7                      // 9
    fadd d6, d1, d9                  // 10 NaN input: slow path
    add v10.4s, v10.4s, v11.4s       // 11
    str x4, [x21, #8]!               // 12
    ldr x8, [x21]                    // 13
    add x12, x24, x20, lsl #3        // 14
    ldp x10, x11, [x12]              // 15 U[n], U[n+1]
    cmp x20, #500                    // 16
    csel x13, x10, x11, lo           // 17
    fmul d12, d1, d1                 // 18
    add x23, x26, x20, lsl #3        // 19
    ld1 {v13.2d}, [x23]              // 20 V[n], V[n+1]
    dup v14.2d, x20                  // 21
    add v15.2d, v13.2d, v14.2d       // 22
    add x25, x27, x20, lsl #3        // 23
    ldr x14, [x25], #8               // 24 W[n]; x25 = &W[n+1]
    fcvtzs x15, d1                   // 25
    scvtf d17, x2                    // 26
    fmin d18, d1, d12                // 27
    fmaxnm d19, d6, d1               // 28 NaN input: slow path
    cmp x20, x19                     // 29
    b.lo _vj_body                    // 30
_vj_body_end:
    stp x1, x2, [x0, #8]
    stp x3, x4, [x0, #24]
    stp x5, x6, [x0, #40]
    stp x7, x8, [x0, #56]
    stp x9, x10, [x0, #72]
    stp x11, x12, [x0, #88]
    stp x13, x14, [x0, #104]
    stp x15, x16, [x0, #120]
    stp x19, x20, [x0, #152]
    stp x21, x22, [x0, #168]
    stp x23, x24, [x0, #184]
    stp x25, x26, [x0, #200]
    stp x27, x28, [x0, #216]
    add x17, x0, #256
    str q0, [x17]
    stp q1, q2, [x17, #16]
    stp q3, q4, [x17, #48]
    stp q5, q6, [x17, #80]
    stp q7, q8, [x17, #112]
    stp q9, q10, [x17, #144]
    stp q11, q12, [x17, #176]
    stp q13, q14, [x17, #208]
    stp q15, q16, [x17, #240]
    stp q17, q18, [x17, #272]
    stp q19, q20, [x17, #304]
    stp q21, q22, [x17, #336]
    stp q23, q24, [x17, #368]
    stp q25, q26, [x17, #400]
    stp q27, q28, [x17, #432]
    stp q29, q30, [x17, #464]
    str q31, [x17, #496]
    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #176
    ret
