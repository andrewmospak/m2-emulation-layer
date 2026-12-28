#!/bin/sh
# JIT regression tests: each program runs under the JIT and under the interpreter (A64RUN_NOJIT=1);
# both must exit 0 and, for the deterministic ones, print the same output.
#   tests/jit/run.sh [name...]      A64RUN=path picks the a64run binary (default build/a64run)
cd "$(dirname "$0")/../.." || exit 1
tests/jit/build.sh || exit 1
A=${A64RUN:-build/a64run}; O=build/tests/jit
# name | arguments | check: same = outputs must match, any = only the exit status counts, other text =
# both outputs must contain it, !text = both must fail with text in the output | environment
LIST='sigexit|300000|OK|
cflow||same|
atomics||same|
faults||same|
regcache||same|
regcache||same|A64RUN_JIT_HOT=0
sigctx||same|
sigctx||same|A64RUN_JIT_HOT=0
midval||same|
midval||same|A64RUN_JIT_HOT=0
spsig||same|
fpops||same|
fpops||same|A64RUN_JIT_HOT=0
callback||same|
indthreads||same|
pairfault||same|
alarmcall|3000000|any|
sigstorm|100000 1|any|
sigstorm|100000 2|any|
sigstorm|100000 3|any|
systest||any|
tsdexit||same|MallocScribble=1
deepnest|200|same|
deepblock|100|same|
cppexc|300|same|
collide|2000000|same|
transrace||same|
forkrace||any|
cold||same|
cold||same|A64RUN_JIT_CACHE_KB=256 A64RUN_JIT_HOT=0
transrace||same|A64RUN_JIT_CACHE_KB=64 A64RUN_JIT_HOT=0
unalloc||!unallocated load/store pair|'
pass=0; fail=0; failed=
# run with a time limit (a hang is a failure): run <seconds> <cmd...>
# (exit status 124: timed out; 128 + n: killed by signal n)
run() { perl -e 'my $t = shift; my $p = fork; if (!$p) { exec @ARGV; exit 127 } my $to; local $SIG{ALRM} = sub { $to = 1; kill 9, $p; }; alarm $t; waitpid $p, 0; exit($to ? 124 : $? & 127 ? 128 + ($? & 127) : $? >> 8)' "$@"; }
IFS='
'
for line in $LIST; do
    name=${line%%|*}; rest=${line#*|}; args=${rest%%|*}; rest=${rest#*|}; mode=${rest%%|*}; envs=${rest#*|}
    if [ $# -gt 0 ]; then want=; for n in "$@"; do [ "$n" = "$name" ] && want=1; done; [ -n "$want" ] || continue; fi
    t0=$(date +%s)
    IFS=' '
    oj=$(run 120 env $envs "$A" $O/$name $args 2>&1 </dev/null); rj=$?
    oi=$(run 120 env $envs A64RUN_NOJIT=1 "$A" $O/$name $args 2>&1 </dev/null); ri=$?
    IFS='
'
    why=
    case "$mode" in
    !*) [ $rj -ne 0 ] && [ $rj -ne 124 ] || why="jit exit $rj (should fail)"
        [ $ri -ne 0 ] && [ $ri -ne 124 ] || why="$why interpreter exit $ri (should fail)"
        mode=${mode#!};;
    *)  [ $rj -eq 0 ] || why="jit exit $rj"
        [ $ri -eq 0 ] || why="$why interpreter exit $ri";;
    esac
    [ "$mode" = same ] && [ -z "$why" ] && [ "$oj" != "$oi" ] && why="outputs differ"
    case "$mode" in same|any) ;; *) case "$oj" in *"$mode"*) ;; *) why="$why jit output lacks '$mode'";; esac
                                   case "$oi" in *"$mode"*) ;; *) why="$why interpreter output lacks '$mode'";; esac;; esac
    label="$name${args:+ $args}${envs:+ ($envs)}"
    if [ -z "$why" ]; then pass=$((pass+1)); echo "ok    $label ($(( $(date +%s) - t0 ))s)"
    else fail=$((fail+1)); failed="$failed $name"; echo "FAIL  $label: $why"
         echo "$oj" | tail -4 | sed 's/^/      jit: /'; echo "$oi" | tail -4 | sed 's/^/      int: /'; fi
done
echo "jit tests: $pass passed, $fail failed${failed:+ (:$failed)}"
[ $fail -eq 0 ]
