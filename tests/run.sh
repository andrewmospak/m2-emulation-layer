#!/bin/sh
# Runs every test program natively-built for arm64 under a64run and compares
# against expectations.
cd "$(dirname "$0")/.." || exit 1
pass=0; fail=0
for t in build/tests/*; do [ -d "$t" ] && continue
    [ -x "$t" ] || continue
    name=$(basename "$t")
    # (a hang ends after 300 s with exit 142, SIGALRM)
    out=$(perl -e 'alarm shift; exec @ARGV or die' 300 ./build/a64run "$t" 2>&1); rc=$?
    if [ $rc -eq 0 ]; then pass=$((pass+1)); echo "ok    $name"; else fail=$((fail+1)); echo "FAIL  $name (exit $rc)"; echo "$out" | tail -5 | sed 's/^/      /'; fi
done
# The host-call statistics switch with threads making their first counted calls at once
# (bridge.c hstat_init); the output goes to stderr, so it is dropped here.
if [ -x build/tests/host_edge ]; then
    for e in A64RUN_HOST_STATS=1 "A64RUN_HOST_STATS=1 A64RUN_JIT_HOT=0" A64RUN_JIT_STATS=1; do
        for i in 1 2 3; do
            out=$(env $e ./build/a64run build/tests/host_edge 2>/dev/null); rc=$?
            [ $rc -eq 0 ] || break
        done
        if [ $rc -eq 0 ]; then pass=$((pass+1)); echo "ok    host_edge ($e)"; else fail=$((fail+1)); echo "FAIL  host_edge ($e) (exit $rc)"; echo "$out" | tail -5 | sed 's/^/      /'; fi
    done
fi
# Tests of instructions the JIT leaves to the interpreter run a second time on the interpreter alone
for name in sve_forms sme_forms sm_crypto async_ctx; do t=build/tests/$name
    [ -x "$t" ] || continue
    out=$(A64RUN_NOJIT=1 ./build/a64run "$t" 2>&1); rc=$?
    if [ $rc -eq 0 ]; then pass=$((pass+1)); echo "ok    $name (A64RUN_NOJIT=1)"; else fail=$((fail+1)); echo "FAIL  $name (A64RUN_NOJIT=1, exit $rc)"; echo "$out" | tail -5 | sed 's/^/      /'; fi
done
echo "$pass passed, $fail failed"
[ $fail -eq 0 ]
