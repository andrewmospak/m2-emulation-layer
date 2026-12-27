#!/bin/sh
# Disassembles the code words in jitfuzz output (--dump / --verbose / a MISMATCH report) read
# from stdin: lines like "   12: 0x8b020020".
#   build/jitfuzz --seed 3 --case 17 --count 1 --dump | tests/jitfuzz/disasm.sh
T=$(mktemp -d)
awk '/^ +[0-9]+: 0x[0-9a-f]+$/ { print ".inst " $2 }' > "$T/d.s"
clang -arch arm64 -c "$T/d.s" -o "$T/d.o" && xcrun llvm-objdump -d --no-show-raw-insn "$T/d.o" | sed -n '/<ltmp0>:/,$p' | tail -n +2
rm -rf "$T"
