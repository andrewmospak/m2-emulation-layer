#!/bin/bash
# Make a double-clickable wrapper app that opens an arm64 app through a64run.
# usage: tools/make-wrapper.sh /path/to/App.app [output-dir]   (default: next to the app)
# Makes "<output-dir>/<Name> (a64run).app". An existing bundle of that name is
# replaced only if it is one of our wrappers. The wrapper runs ~/.a64run/bin/a64run
# when installed (tools/install-auto-wrappers.sh), else build/a64run;
# A64RUN_BIN overrides.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
. "$here/a64run-common.sh"

[ $# -ge 1 ] || { echo "usage: $0 /path/to/App.app [output-dir]" >&2; exit 2; }
src="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
src="${src%/}"
[ -d "$src/Contents" ] || { echo "not an app bundle: $1" >&2; exit 1; }
case "$src" in *$'\n'*|*$'\r'*) echo "app path contains a line break, skipped: $src" >&2; exit 1;; esac

a64run="$(a64_default_bin "$here")"
[ -x "$a64run" ] || echo "warning: $a64run does not exist yet (run make, then tools/install-auto-wrappers.sh)" >&2

name="$(basename "$src" .app)"
outdir="${2:-$(dirname "$src")}"
outdir="$(cd "$outdir" && pwd)"
out="$outdir/$name (a64run).app"
if [ -e "$out" ] && ! a64_is_wrapper "$out"; then
	echo "refusing to replace $out: it is not an a64run wrapper" >&2; exit 1
fi

bid="$(a64_plist_get "$src/Contents/Info.plist" CFBundleIdentifier)"
icon="$(a64_icon_path "$src")"
sig="$(a64_src_sig "$src")"

# Build next to the destination, then swap it in.
tmp="$(mktemp -d "$outdir/.a64run-wrapper.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
w="$tmp/w.app"
mkdir -p "$w/Contents/MacOS" "$w/Contents/Resources"
[ -n "$icon" ] && cp "$icon" "$w/Contents/Resources/AppIcon.icns"

{
	printf '#!/bin/bash\n'
	printf '%s %s\n' "$A64_MARKER" "$A64_WRAPPER_VERSION"
	printf '# opens "%s" through a64run; output goes to ~/Library/Logs/a64run/\n' "$src"
	printf '# a64run-source: %s\n' "$src"
	printf '# a64run-bin: %s\n' "$a64run"
	printf '# a64run-sig: %s\n' "$sig"
	printf 'src=%s\n' "$(a64_sq "$src")"
	printf 'bin=%s\n' "$(a64_sq "$a64run")"
	printf 'log=%s\n' "$(a64_sq "$name.log")"
	cat <<'SH'
mkdir -p "$HOME/Library/Logs/a64run"
exec "$bin" "$src" "$@" >> "$HOME/Library/Logs/a64run/$log" 2>&1
SH
} > "$w/Contents/MacOS/run"
chmod 755 "$w/Contents/MacOS/run"

xname="$(a64_xml "$name")"
cat > "$w/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>run</string>
<key>CFBundleIdentifier</key><string>$(a64_xml "$A64_BID_PREFIX${bid:-wrapper}")</string>
<key>CFBundleName</key><string>$xname</string>
<key>CFBundleDisplayName</key><string>$xname</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>NSHighResolutionCapable</key><true/>
<key>A64RunSource</key><string>$(a64_xml "$src")</string>
</dict></plist>
PL

rm -rf "$out"
mv "$w" "$out"
touch "$out"
echo "$out"
