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
    movq    112(%rbx), %rcx        # nstk words from stk, 16 bytes at a time (an odd count
    leaq    1(%rcx), %rax          # copies one more word, into the alignment pad; stk is
    andq    $-2, %rax              # followed by other HostCtx fields, so the read stays inside)
    shlq    $3, %rax
    subq    %rax, %rsp
    xorl    %eax, %eax
1:  cmpq    %rcx, %rax
    jae     2f
    movups  152(%rbx,%rax,8), %xmm0
    movups  %xmm0, (%rsp,%rax,8)
    addq    $2, %rax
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
# stub. The stub puts the guest address in %r11 and whether it takes an sret
# pointer (bridge.c guest_fn_takes_sret) in %r10.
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
    movq    %r10, %rdx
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

# void a64_hostcall_swift(void *fn, HostCtx *ctx)
# Like a64_hostcall, plus the Swift calling convention's extra registers:
#   in:  r12 @664 (swifterror), r13 @672 (swiftself), r14 @680 (async context),
#        rax @688 (indirect result; al for C varargs, any value works for clang's prologue)
#   out: rcx @696, r8 @704, xmm2 @712, xmm3 @720 (3rd/4th results), r12 @728 (swifterror)
    .globl _a64_hostcall_swift
    .p2align 4
_a64_hostcall_swift:
    .cfi_startproc
    pushq   %rbp
    .cfi_def_cfa_offset 16
    .cfi_offset %rbp, -16
    movq    %rsp, %rbp
    .cfi_def_cfa_register %rbp
    pushq   %rbx
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15
    .cfi_offset %rbx, -24
    .cfi_offset %r12, -32
    .cfi_offset %r13, -40
    .cfi_offset %r14, -48
    .cfi_offset %r15, -56
    subq    $8, %rsp
    movq    %rsi, %rbx
    movq    %rdi, %r15
    movq    112(%rbx), %rcx        # nstk words from stk, 16 bytes at a time (an odd count
    leaq    1(%rcx), %rax          # copies one more word, into the alignment pad; stk is
    andq    $-2, %rax              # followed by other HostCtx fields, so the read stays inside)
    shlq    $3, %rax
    subq    %rax, %rsp
    xorl    %eax, %eax
1:  cmpq    %rcx, %rax
    jae     2f
    movups  152(%rbx,%rax,8), %xmm0
    movups  %xmm0, (%rsp,%rax,8)
    addq    $2, %rax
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
    movq    664(%rbx), %r12
    movq    672(%rbx), %r13
    movq    680(%rbx), %r14
    movq    688(%rbx), %rax
    callq   *%r15
    movq    %rax, 120(%rbx)
    movq    %rdx, 128(%rbx)
    movq    %xmm0, 136(%rbx)
    movq    %xmm1, 144(%rbx)
    movq    %rcx, 696(%rbx)
    movq    %r8, 704(%rbx)
    movq    %xmm2, 712(%rbx)
    movq    %xmm3, 720(%rbx)
    movq    %r12, 728(%rbx)
    leaq    -40(%rbp), %rsp
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbx
    popq    %rbp
    retq
    .cfi_endproc

# Native code called or jumped to an address in guest (arm64) code. The guest
# text is mapped without execute permission, so that faulted; the signal handler
# (bridge_fault) resumed here with the target in %r11. The stack is exactly as
# the native caller left it (return address on top), so this is a function entry
# that accepts both the C and the Swift register conventions.
#   frame: ints[6] @0, xmm[8] @48, rax @112, r12 @120, r13 @128, r14 @136
#   a64_callback_any(gaddr, frame, caller_stack_args) writes the results back:
#   rax rdx rcx r8 @0..24, xmm0-3 @48..72, r12 @120, and @144 the number of
#   argument bytes the callee pops (swifttailcc)
    .globl _a64_fault_entry
    .p2align 4
_a64_fault_entry:
    .cfi_startproc
    pushq   %rbp
    .cfi_def_cfa_offset 16
    .cfi_offset %rbp, -16
    movq    %rsp, %rbp
    .cfi_def_cfa_register %rbp
    subq    $160, %rsp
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
    movq    %rax, 112(%rsp)
    movq    %r12, 120(%rsp)
    movq    %r13, 128(%rsp)
    movq    %r14, 136(%rsp)
    movq    $0, 144(%rsp)
    movq    %r11, %rdi
    movq    %rsp, %rsi
    leaq    16(%rbp), %rdx
    callq   _a64_callback_any
    movq    0(%rsp), %rax
    movq    8(%rsp), %rdx
    movq    16(%rsp), %rcx
    movq    24(%rsp), %r8
    movq    48(%rsp), %xmm0
    movq    56(%rsp), %xmm1
    movq    64(%rsp), %xmm2
    movq    72(%rsp), %xmm3
    movq    120(%rsp), %r12
    movq    144(%rsp), %r11
    leave
    testq   %r11, %r11
    jnz     1f
    retq
1:  popq    %r10
    addq    %r11, %rsp
    jmpq    *%r10
    .cfi_endproc
