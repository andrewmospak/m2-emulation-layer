#!/bin/sh
# Micro-benchmarks of the JIT's weak spots (not part of make check): each kernel runs natively
# (x86-64 build), under the JIT and under A64RUN_NOJIT=1, best of RUNS; outputs must agree.
#   tests/jit/micro.sh [kernel...]
cd "$(dirname "$0")/../.." || exit 1
tests/jit/build.sh >/dev/null || exit 1
A=${A64RUN:-build/a64run}; RUNS=${RUNS:-3}; M=build/tests/jit/micro
[ "$M.x86_64" -nt tests/jit/micro.c ] || clang -O2 -ffp-contract=off -o $M.x86_64 tests/jit/micro.c -lm
tm() { perl -MTime::HiRes=time -e 'my $r=shift; my $b=1e9; for(1..$r){my $t=time; system(@ARGV); my $d=time-$t; $b=$d if $d<$b} printf "%.3f",$b' "$RUNS" "$@"; }
printf "%-9s %8s %8s %8s %7s %s\n" kernel native jit interp int/jit same
for k in ${*:-hostcall indcall calls switch fp fcvt sqrt longjmp qsort malloc memcpy excl vec}; do
  o1=$($M.x86_64 $k); o2=$($A $M $k); o3=$(A64RUN_NOJIT=1 $A $M $k)
  s=ok; [ "$o1" = "$o2" ] && [ "$o2" = "$o3" ] || s="DIFF native=[$o1] jit=[$o2] interp=[$o3]"
  n=$(tm sh -c "$M.x86_64 $k >/dev/null"); j=$(tm sh -c "$A $M $k >/dev/null"); i=$(tm sh -c "A64RUN_NOJIT=1 $A $M $k >/dev/null")
  printf "%-9s %8s %8s %8s %7s %s\n" $k $n $j $i $(perl -e 'printf "%.2fx",$ARGV[1]/$ARGV[0]' $j $i) "$s"
done
