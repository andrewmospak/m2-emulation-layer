#!/bin/bash
# Native host libraries (src/hostlibs.c): each program reaches its library through dlopen (by
# name, or in $HL_DIR) and is built for arm64 (run under a64run, which loads the native x86_64
# build from ~/.a64run/hostlibs) and for x86_64 (the reference, run natively against the same
# libraries). The outputs must match.
# If an app bundle with arm64 copies of the libraries is present ($HL_APP_DIR, default: the
# Hytale client's), the arm64 programs also run against those copies, emulated
# (A64RUN_HOSTLIBS=0) and mapped to the native builds after the export check; lines starting
# with '#' (versions, floating-point codec output) are not compared there. `link` is linked against
# the app's own libraries (@rpath) and checks itself.
#   programs: sodium sdl opus vorbis openal (library coverage), dl (dlopen/dlclose/RTLD_* on mapped
#   libraries), fmt (printf/scanf-family formats), thr (native threads calling guest code), al
#   (OpenAL extensions and callbacks), mem (function pointers handed back), sodium_impl (data
#   symbols, a struct of guest functions), render (many-argument calls), appcb (app callbacks)
cd "$(dirname "$0")/../.."
HL=${A64RUN_HOSTLIBS_DIR:-$HOME/.a64run/hostlibs}
OUT=build/tests/hostlibs
A64=${A64RUN:-./build/a64run}
if [ ! -d "$HL/lib" ] || [ ! -d "$HL/include" ]; then echo "hostlibs tests skipped (no $HL)"; exit 0; fi
mkdir -p $OUT
APP=${HL_APP_DIR:-"$HOME/Library/Application Support/Hytale/install/release/package/game/latest/Client/Hytale.app/Contents/MacOS"}
PROGS="${HL_TESTS:-sodium sdl opus vorbis openal dl fmt thr al mem sodium_impl render appcb}"
STRICT=" sodium sdl opus vorbis openal "     # '#' lines compared too in the native mode
CFLAGS="-O1 -ffp-contract=off -I$HL/include -Wall -Wno-deprecated-declarations -Wno-format -Wno-format-extra-args -Wno-unused-function"
export ALSOFT_DRIVERS=null                   # OpenAL: never the speakers
pass=0; fail=0
# run with a time limit (a hang is a failure)
# (DYLD_LIBRARY_PATH must be set inside: SIP drops it when perl starts)
run() { perl -e 'alarm 300; exec @ARGV' "$@"; }
check() {   # name expected actual
    if cmp -s "$2" "$3"; then pass=$((pass+1)); echo "  ok   $1"
    else fail=$((fail+1)); echo "  FAIL $1"; diff "$2" "$3" | head -20; fi
}
filtered() { grep -v '^#' "$1"; }
for p in $PROGS; do
    src=tests/hostlibs/$p.c
    case "$STRICT" in *" $p "*) O=-O2;; *) O=;; esac
    clang -arch arm64 $CFLAGS $O -o $OUT/$p $src || { fail=$((fail+1)); continue; }
    clang -arch x86_64 $CFLAGS $O -o $OUT/$p.x86 $src || { fail=$((fail+1)); continue; }
    args=""; [ $p = vorbis ] && args="$OUT/tone.ogg"
    run env DYLD_LIBRARY_PATH=$HL/lib $OUT/$p.x86 $args > $OUT/$p.native 2>/dev/null; echo "exit $?" >> $OUT/$p.native
    if grep -q '^SKIP' $OUT/$p.native; then echo "  skip $p: $(grep '^SKIP' $OUT/$p.native)"; continue; fi
    filtered $OUT/$p.native > $OUT/$p.native.f
    # (this mode needs the mapping, whatever A64RUN_HOSTLIBS the caller has set)
    A64RUN_HOSTLIBS=1 run $A64 $OUT/$p $args > $OUT/$p.out 2>$OUT/$p.err; echo "exit $?" >> $OUT/$p.out
    case "$STRICT" in *" $p "*) check "$p (native build under a64run)" $OUT/$p.native $OUT/$p.out;;
        *) filtered $OUT/$p.out > $OUT/$p.out.f; check "$p (native build under a64run)" $OUT/$p.native.f $OUT/$p.out.f;; esac
    if [ -d "$APP" ] && [ $p != dl ]; then   # (dl compares dlopen-by-name behaviour only)
        for mode in 0 1; do
            HL_DIR="$APP" A64RUN_HOSTLIBS=$mode run $A64 $OUT/$p $args > $OUT/$p.app$mode 2>/dev/null; echo "exit $?" >> $OUT/$p.app$mode
            if grep -q '^SKIP' $OUT/$p.app$mode; then echo "  skip $p (app copy): $(grep '^SKIP' $OUT/$p.app$mode)"; continue; fi
            filtered $OUT/$p.app$mode > $OUT/$p.app$mode.f
            [ $mode = 0 ] && what="app's arm64 copy, emulated" || what="app's copy mapped to the native build"
            check "$p ($what)" $OUT/$p.native.f $OUT/$p.app$mode.f
        done
    fi
done
if [ -d "$APP" ] && [ -z "$HL_TESTS" ] && [ -f "$APP/libSDL3.dylib" ]; then
    clang -arch arm64 -O1 -I$HL/include -o $OUT/link tests/hostlibs/link.c -L"$APP" -lSDL3 -logg -lvorbis -Wl,-rpath,"$APP"
    for mode in 1 0; do
        if A64RUN_HOSTLIBS=$mode run $A64 $OUT/link "$APP" > $OUT/link.$mode 2>&1; then pass=$((pass+1)); echo "  ok   link (A64RUN_HOSTLIBS=$mode)"
        else fail=$((fail+1)); echo "  FAIL link (A64RUN_HOSTLIBS=$mode)"; grep FAIL $OUT/link.$mode; fi
    done
fi
echo "hostlibs: $pass passed, $fail failed"
[ $fail = 0 ]
