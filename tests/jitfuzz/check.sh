#!/bin/sh
# Fixed-seed jitfuzz runs for make check (a few seconds): plain, FP-heavy, the targeted generators,
# indirect branches and loops, tiered translation, raw encodings, and the --inject self-test.
cd "$(dirname "$0")/../.." || exit 1
F=build/jitfuzz; fail=0
r() { out=$($F "$@" | tail -1); case "$out" in *" 0 mismatch"*) echo "ok    jitfuzz $*";; *) fail=1; echo "FAIL  jitfuzz $*: $out";; esac; }
r --seed 1 --count 1500 --len 60
r --seed 2 --count 1500 --len 60 --fp 70 --repeat 2
r --seed 3 --count 800 --len 50 --extra 40 --repeat 2
r --seed 4 --count 800 --len 40 --ind --loops --repeat 3
r --seed 5 --count 800 --len 40 --extra 20 --ind --loops --fp 30 --repeat 3 --hot 1
r --seed 6 --count 800 --len 40 --raw 10 --rawmem 10
r --seed 8 --count 800 --len 50 --regs 4 --vregs 4 --fp 50 --repeat 2
r --seed 9 --count 600 --len 40 --regs 3 --vregs 3 --ind --loops --hot 1
# self-test: every case must mismatch when engine B's result is corrupted
out=$($F --seed 7 --count 50 --len 20 --inject | tail -1)
case "$out" in *" 50 mismatch"*) echo "ok    jitfuzz --inject (50/50 detected)";; *) fail=1; echo "FAIL  jitfuzz --inject: $out";; esac
[ $fail -eq 0 ] && echo "jitfuzz: all passed"
exit $fail
