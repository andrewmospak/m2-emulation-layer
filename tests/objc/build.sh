#!/bin/sh
# Builds the Objective-C / Cocoa test programs:
#   build/tests/objc/<name>          arm64 (what a64run runs)
#   build/tests/objc/<name>.x86_64   x86_64 native reference build
#   build/tests/objc/<Name>.app      .app bundles (arm64) for the GUI tests
# Usage: tests/objc/build.sh [name...]   (default: all)
set -e
cd "$(dirname "$0")/../.." || exit 1
SRC=tests/objc
OUT=build/tests/objc
mkdir -p "$OUT"
CC=${CC:-clang}
CFLAGS=${CFLAGS:-"-O1 -g -Wall -fobjc-arc -mmacosx-version-min=11.0"}

CLI_TESTS="foundation_basics objc_classes callplan_exc call_cache"
GUI_TESTS="gui_hello gui_controls"

want() { [ -z "$ONLY" ] && return 0; case " $ONLY " in *" $1 "*) return 0;; esac; return 1; }
ONLY="$*"

# gui_hello -> GuiHello
bundle_name() { echo "$1" | awk -F_ '{ s=""; for (i=1;i<=NF;i++) s = s toupper(substr($i,1,1)) substr($i,2); print s }'; }

build_one() {
    name=$1; fw=$2
    echo "build $name (arm64, x86_64)"
    $CC -arch arm64  $CFLAGS $fw "$SRC/$name.m" -o "$OUT/$name"
    $CC -arch x86_64 $CFLAGS $fw "$SRC/$name.m" -o "$OUT/$name.x86_64"
}

make_app() {
    name=$1
    app="$OUT/$(bundle_name "$name").app"
    rm -rf "$app"
    mkdir -p "$app/Contents/MacOS"
    cp "$OUT/$name" "$app/Contents/MacOS/$name"
    cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>$name</string>
    <key>CFBundleIdentifier</key>
    <string>local.a64run.tests.$name</string>
    <key>CFBundleName</key>
    <string>$(bundle_name "$name")</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>LSMinimumSystemVersion</key>
    <string>11.0</string>
</dict>
</plist>
PLIST
    printf 'APPL????' > "$app/Contents/PkgInfo"
    # cp keeps the ad-hoc linker signature of the Mach-O; sign the bundle as a whole.
    codesign -s - -f "$app" >/dev/null 2>&1 || true
    echo "  -> $app"
}

for t in $CLI_TESTS; do want "$t" && build_one "$t" "-framework Foundation -framework AppKit"; done
for t in $GUI_TESTS; do
    if want "$t"; then build_one "$t" "-framework Cocoa"; make_app "$t"; fi
done
echo "done: $OUT"
