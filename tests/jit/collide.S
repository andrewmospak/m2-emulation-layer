// Two leaf functions whose addresses differ by exactly OFFSET (16 MiB): with the JIT's former
// hash slot = (pc >> 2) & (4M - 1) both mapped to the same slot, so one of them always missed the
// inline indirect-branch probe (the hash now mixes in the higher bits).
    .text
    .globl _fa
    .p2align 6
_fa:
    add x0, x0, #3
    ret
    .space OFFSET - 8
    .globl _fb
_fb:
    eor x0, x0, #4
    ret
