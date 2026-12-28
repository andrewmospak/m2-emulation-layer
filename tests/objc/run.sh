#!/bin/sh
# Runs the arm64 Objective-C / Cocoa tests under build/a64run with a timeout.
#   tests/objc/run.sh            run every test under a64run
#   tests/objc/run.sh --native   run the x86_64 reference builds instead
#   tests/objc/run.sh [--native] name...   run only the named tests
# CLI tests pass on exit 0 + "ALL PASSED: 0 failure(s)"; GUI tests pass when
# their output contains "GUI OK". Set TIMEOUT (seconds, default 20) and
# GUI_TEST_CLICK (default 1: gui_hello clicks its button and must see ACTION FIRED).
cd "$(dirname "$0")/../.." || exit 1
OUT=build/tests/objc
TIMEOUT=${TIMEOUT:-20}
NATIVE=0
GUI_TEST_CLICK=${GUI_TEST_CLICK:-1}; export GUI_TEST_CLICK
if [ "$1" = "--native" ]; then NATIVE=1; shift; fi
TESTS=${*:-"foundation_basics objc_classes callplan_exc call_cache gui_hello gui_controls"}

if [ $NATIVE -eq 0 ] && [ ! -x build/a64run ]; then echo "build/a64run missing (run make)"; exit 1; fi

# run_with_timeout SECS cmd...  (macOS has no timeout(1)); exit 124 on timeout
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

pass=0; fail=0; failed=""
log_dir=$OUT/logs
mkdir -p "$log_dir"
for name in $TESTS; do
    if [ $NATIVE -eq 1 ]; then bin=$OUT/$name.x86_64; cmd="$bin"; label="$name.x86_64"
    else bin=$OUT/$name; cmd="./build/a64run $bin"; label="$name"; fi
    if [ ! -x "$bin" ]; then echo "SKIP  $label (not built: run tests/objc/build.sh)"; fail=$((fail+1)); failed="$failed $label"; continue; fi
    log=$log_dir/$label.log
    start=$(date +%s)
    # shellcheck disable=SC2086
    run_with_timeout "$TIMEOUT" $cmd > "$log" 2>&1; rc=$?
    secs=$(( $(date +%s) - start ))
    case $name in
        gui_*) grep -q "GUI OK" "$log" && ok=1 || ok=0 ;;
        *)     [ $rc -eq 0 ] && grep -q "ALL PASSED: 0 failure(s)" "$log" && ok=1 || ok=0 ;;
    esac
    if [ $ok -eq 1 ]; then
        note=""; [ $rc -ne 0 ] && note=", but exit $rc"
        pass=$((pass+1)); echo "ok    $label (${secs}s$note)"
    else
        fail=$((fail+1)); failed="$failed $label"
        why="exit $rc"; [ $rc -eq 124 ] && why="timeout after ${TIMEOUT}s"
        echo "FAIL  $label ($why, log: $log)"
        tail -8 "$log" | sed 's/^/      /'
    fi
done
echo "$pass passed, $fail failed${failed:+ (:$failed)}"
[ $fail -eq 0 ]
