#!/bin/sh
# Runs every test program natively-built for arm64 under a64run and compares
# against expectations.
cd "$(dirname "$0")/.." || exit 1
pass=0; fail=0
for t in build/tests/*; do [ -d "$t" ] && continue
    [ -x "$t" ] || continue
    name=$(basename "$t")
    out=$(./build/a64run "$t" 2>&1); rc=$?
    if [ $rc -eq 0 ]; then pass=$((pass+1)); echo "ok    $name"; else fail=$((fail+1)); echo "FAIL  $name (exit $rc)"; echo "$out" | tail -5 | sed 's/^/      /'; fi
done
echo "$pass passed, $fail failed"
[ $fail -eq 0 ]
