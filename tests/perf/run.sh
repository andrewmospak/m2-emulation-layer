#!/bin/sh
# Performance benchmarks: each program is built for arm64 (run under a64run)
# and x86_64 (native reference) from the same source into build/perf/.
#   tests/perf/run.sh              build what is out of date, run all
#   tests/perf/run.sh fib sort     run only benchmarks whose names start with these
# Environment:
#   RUNS=3            timed runs per program (best is reported)
#   A64RUN_NOJIT=1    passed through to a64run (plain interpreter)
#   A64RUN=path       a64run binary (default build/a64run)
#   TIMEOUT=120       seconds per run
# The a64run output must equal the native output; a mismatch is a failure.
cd "$(dirname "$0")/../.." || exit 1
OUT=build/perf
mkdir -p "$OUT"
RUNS=${RUNS:-3}
TIMEOUT=${TIMEOUT:-120}
A64RUN=${A64RUN:-./build/a64run}
SWIFT_DETERMINISTIC_HASHING=1; export SWIFT_DETERMINISTIC_HASHING
[ -n "$A64RUN_NOJIT" ] && export A64RUN_NOJIT
CFLAGS="-O2 -ffp-contract=off"
SDKMIN=-mmacosx-version-min=11.0

FILTER="$*"
want() { [ -z "$FILTER" ] && return 0; for f in $FILTER; do case "$1" in "$f"*) return 0;; esac; done; return 1; }

build() {   # build <src> <arch> <out>
    src=$1; arch=$2; bin=$3
    [ -x "$bin" ] && [ ! "$src" -nt "$bin" ] && [ ! "$0" -nt "$bin" ] && return 0
    case "$src" in
    *.c)     clang   -arch $arch $SDKMIN $CFLAGS "$src" -o "$bin" -lm -lpthread ;;
    *.cpp)   clang++ -arch $arch $SDKMIN $CFLAGS -std=c++17 "$src" -o "$bin" ;;
    *.m)     clang   -arch $arch $SDKMIN $CFLAGS -fobjc-arc -framework Foundation "$src" -o "$bin" ;;
    *.swift) command -v swiftc >/dev/null 2>&1 || return 2
             swiftc -target $arch-apple-macos13 -O "$src" -o "$bin" ;;
    esac > "$bin.build.log" 2>&1
}

# best wall-clock seconds of RUNS runs of "$@"; output of the last run in $OUT/.last; exit status in $OUT/.rc
timeit() {
    perl -MTime::HiRes=time -e '
        my ($runs, $tmo, $outf) = (shift, shift, shift);
        my ($best, $rc) = (1e9, 0);
        for (1..$runs) {
            my $t0 = time;
            my $pid = fork(); die unless defined $pid;
            if (!$pid) { open STDOUT, ">", $outf; open STDERR, ">&STDOUT"; setpgrp(0,0); exec @ARGV; exit 127; }
            local $SIG{ALRM} = sub { kill "KILL", -$pid; };
            alarm $tmo; waitpid($pid, 0); alarm 0;
            my $s = $?; $rc = ($s & 127) ? 128 + ($s & 127) : $s >> 8;
            my $dt = time - $t0; $best = $dt if $dt < $best;
            last if $rc;
        }
        printf "%.3f %d\n", $best, $rc;
    ' "$RUNS" "$TIMEOUT" "$OUT/.last" "$@"
}

printf "%-10s %10s %10s %9s  %s\n" name a64run_s native_s slowdown result
fail=0
for src in tests/perf/*.c tests/perf/*.cpp tests/perf/*.m tests/perf/*.swift; do
    [ -f "$src" ] || continue
    name=$(basename "$src"); name=${name%.*}
    want "$name" || continue
    ok=1
    for arch in arm64 x86_64; do
        build "$src" $arch "$OUT/$name.$arch"; r=$?
        if [ $r -eq 2 ]; then printf "%-10s %10s\n" "$name" "skipped (no swiftc)"; continue 2; fi
        if [ $r -ne 0 ]; then printf "%-10s build failed for %s (see %s)\n" "$name" $arch "$OUT/$name.$arch.build.log"; fail=$((fail+1)); continue 2; fi
    done
    set -- $(timeit "$OUT/$name.x86_64"); nat=$1; nrc=$2; cp "$OUT/.last" "$OUT/$name.expected"
    set -- $(timeit "$A64RUN" "$OUT/$name.arm64"); emu=$1; erc=$2; cp "$OUT/.last" "$OUT/$name.out"
    if [ "$erc" = "$nrc" ] && cmp -s "$OUT/$name.expected" "$OUT/$name.out"; then res=ok
    else res="MISMATCH (exit $erc vs native $nrc; diff $OUT/$name.expected $OUT/$name.out)"; fail=$((fail+1)); fi
    slow=$(perl -e 'printf "%.1fx", $ARGV[1] > 0 ? $ARGV[0] / $ARGV[1] : 0' "$emu" "$nat")
    printf "%-10s %10s %10s %9s  %s\n" "$name" "$emu" "$nat" "$slow" "$res"
done
rm -f "$OUT/.last"
[ $fail -eq 0 ]
