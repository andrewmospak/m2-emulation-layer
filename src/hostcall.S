# x86_64 glue between the arm64 interpreter and native host code.

    .text

# void a64_hostcall(void *fn, HostCtx *ctx)
#   HostCtx: i[6] @0, f[8] @48, nstk @112, out rax @120, rdx @128,
#            xmm0 @136, xmm1 @144, stk[64] @152
    .globl _a64_hostcall
    .p2align 4
_a64_hostcall:
    .cfi_startproc
    pushq   %rbp
    .cfi_def_cfa_offset 16
    .cfi_offset %rbp, -16
    movq    %rsp, %rbp
    .cfi_def_cfa_register %rbp
    pushq   %rbx
    pushq   %r12
    .cfi_offset %rbx, -24
    .cfi_offset %r12, -32
    movq    %rsi, %rbx
    movq    %rdi, %r12
    movq    112(%rbx), %rcx
    testq   $1, %rcx
    jz      1f
    subq    $8, %rsp
1:  testq   %rcx, %rcx
    jz      2f
    decq    %rcx
    pushq   152(%rbx,%rcx,8)
    jmp     1b
2:  movq    48(%rbx), %xmm0
    movq    56(%rbx), %xmm1
    movq    64(%rbx), %xmm2
    movq    72(%rbx), %xmm3
    movq    80(%rbx), %xmm4
    movq    88(%rbx), %xmm5
    movq    96(%rbx), %xmm6
    movq    104(%rbx), %xmm7
    movq    0(%rbx), %rdi
    movq    8(%rbx), %rsi
    movq    16(%rbx), %rdx
    movq    24(%rbx), %rcx
    movq    32(%rbx), %r8
    movq    40(%rbx), %r9
    movl    $8, %eax
    callq   *%r12
    movq    %rax, 120(%rbx)
    movq    %rdx, 128(%rbx)
    movq    %xmm0, 136(%rbx)
    movq    %xmm1, 144(%rbx)
    leaq    -16(%rbp), %rsp
    popq    %r12
    popq    %rbx
    popq    %rbp
    retq
    .cfi_endproc

# Entry for native code calling a guest (arm64) function through a generated
# stub. The stub puts the guest address in %r11.
#   frame: ints[6] @0, xmm[8] @48, caller stack words[8] @112
    .globl _a64_cb_entry
    .p2align 4
_a64_cb_entry:
    pushq   %rbp
    movq    %rsp, %rbp
    subq    $192, %rsp
    movq    %rdi, 0(%rsp)
    movq    %rsi, 8(%rsp)
    movq    %rdx, 16(%rsp)
    movq    %rcx, 24(%rsp)
    movq    %r8, 32(%rsp)
    movq    %r9, 40(%rsp)
    movq    %xmm0, 48(%rsp)
    movq    %xmm1, 56(%rsp)
    movq    %xmm2, 64(%rsp)
    movq    %xmm3, 72(%rsp)
    movq    %xmm4, 80(%rsp)
    movq    %xmm5, 88(%rsp)
    movq    %xmm6, 96(%rsp)
    movq    %xmm7, 104(%rsp)
    movq    16(%rbp), %rax
    movq    %rax, 112(%rsp)
    movq    24(%rbp), %rax
    movq    %rax, 120(%rsp)
    movq    32(%rbp), %rax
    movq    %rax, 128(%rsp)
    movq    40(%rbp), %rax
    movq    %rax, 136(%rsp)
    movq    48(%rbp), %rax
    movq    %rax, 144(%rsp)
    movq    56(%rbp), %rax
    movq    %rax, 152(%rsp)
    movq    64(%rbp), %rax
    movq    %rax, 160(%rsp)
    movq    72(%rbp), %rax
    movq    %rax, 168(%rsp)
    movq    %r11, %rdi
    movq    %rsp, %rsi
    callq   _a64_callback
    movq    0(%rsp), %rax
    movq    8(%rsp), %rdx
    movq    48(%rsp), %xmm0
    movq    56(%rsp), %xmm1
    leave
    retq

# Signature-aware variant: stub puts guest address in %r11 and Sig* in %r10.
# a64_callback_sig(gaddr, frame, caller_stack_args, sig)
    .globl _a64_cb_entry_sig
    .p2align 4
_a64_cb_entry_sig:
    pushq   %rbp
    movq    %rsp, %rbp
    subq    $128, %rsp
    movq    %rdi, 0(%rsp)
    movq    %rsi, 8(%rsp)
    movq    %rdx, 16(%rsp)
    movq    %rcx, 24(%rsp)
    movq    %r8, 32(%rsp)
    movq    %r9, 40(%rsp)
    movq    %xmm0, 48(%rsp)
    movq    %xmm1, 56(%rsp)
    movq    %xmm2, 64(%rsp)
    movq    %xmm3, 72(%rsp)
    movq    %xmm4, 80(%rsp)
    movq    %xmm5, 88(%rsp)
    movq    %xmm6, 96(%rsp)
    movq    %xmm7, 104(%rsp)
    movq    %r11, %rdi
    movq    %rsp, %rsi
    leaq    16(%rbp), %rdx
    movq    %r10, %rcx
    callq   _a64_callback_sig
    movq    0(%rsp), %rax
    movq    8(%rsp), %rdx
    movq    48(%rsp), %xmm0
    movq    56(%rsp), %xmm1
    leave
    retq
