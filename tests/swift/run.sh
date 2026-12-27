#!/bin/sh
# Swift tests: each NN_name.swift is built for arm64 (run under a64run) and for
# x86_64 (the native reference). A test passes when both outputs are identical.
#   tests/swift/run.sh            build what is out of date, run all
#   tests/swift/run.sh 01 05      run only tests whose names start with these
# TIMEOUT (seconds, default 60) bounds each run. SWIFTFLAGS defaults to -O.
# A "// FLAGS: ..." line in a test adds compiler flags (e.g. -parse-as-library).
cd "$(dirname "$0")/../.." || exit 1
if ! command -v swiftc >/dev/null 2>&1; then echo "swiftc not found: skipping Swift tests"; exit 0; fi
OUT=${OUT:-build/tests/swift}
mkdir -p "$OUT"
TIMEOUT=${TIMEOUT:-60}
SWIFTFLAGS=${SWIFTFLAGS:--O}
# Dictionary/Set order is seeded per process unless this is set
SWIFT_DETERMINISTIC_HASHING=1; export SWIFT_DETERMINISTIC_HASHING

run_with_timeout() {
    perl -e '
        my $t = shift;
        my $pid = fork();
        die "fork: $!" unless defined $pid;
        if ($pid == 0) { setpgrp(0, 0); exec @ARGV; die "exec: $!\n"; }
        local $SIG{ALRM} = sub { kill "TERM", -$pid; sleep 1; kill "KILL", -$pid; waitpid($pid, 0); exit 124; };
        alarm $t;
        waitpid($pid, 0);
        alarm 0;
        my $s = $?;
        exit(($s & 127) ? 128 + ($s & 127) : $s >> 8);
    ' "$@"
}

want() { [ $# -le 1 ] && [ -z "$FILTER" ] && return 0; for f in $FILTER; do case "$1" in "$f"*) return 0;; esac; done; return 1; }
FILTER="$*"

pass=0; fail=0; failed=""
for src in tests/swift/[0-9]*.swift; do
    name=$(basename "$src" .swift)
    want "$name" || continue
    for arch in arm64 x86_64; do
        bin=$OUT/$name.$arch
        if [ ! -x "$bin" ] || [ "$src" -nt "$bin" ]; then
            extra=$(sed -n 's,^// FLAGS: ,,p' "$src")
            if ! swiftc -target $arch-apple-macos13 $SWIFTFLAGS $extra "$src" -o "$bin" > "$OUT/$name.$arch.build.log" 2>&1; then
                echo "FAIL  $name (does not compile for $arch, see $OUT/$name.$arch.build.log)"; fail=$((fail+1)); failed="$failed $name"; continue 2
            fi
        fi
    done
    run_with_timeout "$TIMEOUT" "$OUT/$name.x86_64" > "$OUT/$name.expected" 2>&1; erc=$?
    start=$(date +%s)
    run_with_timeout "$TIMEOUT" ./build/a64run "$OUT/$name.arm64" > "$OUT/$name.out" 2>&1; rc=$?
    secs=$(( $(date +%s) - start ))
    if [ $rc -eq $erc ] && cmp -s "$OUT/$name.expected" "$OUT/$name.out"; then
        pass=$((pass+1)); echo "ok    $name (${secs}s)"
    else
        fail=$((fail+1)); failed="$failed $name"
        why="exit $rc, native exit $erc"; [ $rc -eq 124 ] && why="timeout after ${TIMEOUT}s"
        echo "FAIL  $name ($why; diff $OUT/$name.expected $OUT/$name.out)"
        diff "$OUT/$name.expected" "$OUT/$name.out" | head -8 | sed 's/^/      /'
    fi
done
echo "$pass passed, $fail failed${failed:+ (:$failed)}"
[ $fail -eq 0 ]
