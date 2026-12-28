#!/bin/sh
# Builds the JIT regression tests (tests/jit/*) for arm64 into build/tests/jit/. Run by tests/jit/run.sh.
set -e
cd "$(dirname "$0")/../.."
S=tests/jit O=build/tests/jit; mkdir -p $O
# cc <output> "<inputs, also the dependencies>" [compiler flags...]
cc() { out=$O/$1 in=$2; shift 2
    if [ -x "$out" ] && [ -z "$(find $in $S/build.sh -newer "$out")" ]; then return 0; fi
    echo "  build $out"; clang -arch arm64 "$@" -o "$out" $in; }
gen() { f=$O/funcs$1$2.inc; [ -f $f ] && [ $f -nt $S/gen_funcs.pl ] || { perl $S/gen_funcs.pl $1 $2 > $f; rm -f $O/transrace $O/forkrace $O/cold; }; }
gen 1500 loops; gen 4000; gen 20000
cc sigexit   "$S/sigexit.c" -O2
cc cflow     "$S/cflow.c $S/cflow_asm.S" -O2
cc atomics   "$S/atomics.c" -O2 -march=armv8.1-a
cc faults    "$S/faults.c $S/faults_asm.S" -O1 -march=armv8.3-a
cc regcache  "$S/regcache.c $S/regcache_asm.S" -O1 -march=armv8.1-a+crc
cc sigctx    "$S/sigctx.c $S/sigctx_asm.S" -O1 -march=armv8.2-a+fp16
cc midval    "$S/midval.c $S/midval_asm.S" -O1
cc spsig     "$S/spsig.c $S/spsig_asm.S" -O1
cc fpops     "$S/fpops.c" -O1 -march=armv8.2-a+fp16 -lm
cc callback  "$S/callback.c" -O1
cc indthreads "$S/indthreads.c" -O1
cc alarmcall "$S/alarmcall.c" -O2
cc sigstorm  "$S/sigstorm.c" -O2
cc systest   "$S/systest.c" -O2
cc tsdexit   "$S/tsdexit.c" -O2
cc pairfault "$S/pairfault.c" -O2
cc deepnest  "$S/deepnest.c" -O2
cc collide   "$S/collide.c $S/collide.S" -O2 -DOFFSET=16777216
cc unalloc   "$S/unalloc.c" -O2
cc micro     "$S/micro.c" -O2 -ffp-contract=off -lm
cc transrace "$S/transrace.c" -O1 -DFUNCS='"funcs1500loops.inc"' -I$O
cc forkrace  "$S/forkrace.c" -O1 -DFUNCS='"funcs4000.inc"' -I$O
cc cold      "$S/cold.c" -O1 -DFUNCS='"funcs20000.inc"' -I$O
cc cppexc    "$S/cppexc.cpp" -O2 -std=c++17 -x c++ -lc++
cc deepblock "$S/deepblock.m" -O2 -fobjc-arc -framework Foundation
