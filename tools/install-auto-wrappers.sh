#!/bin/bash
# Install automatic wrappers for arm64-only apps:
#   ~/.a64run/bin/a64run, ~/.a64run/runtime/lib   copy of this build (outside
#       ~/Documents, which macOS guards with a consent prompt)
#   ~/.a64run/tools/                               the scanner and its helpers
#   ~/.a64run/a64run Scanner.app                   tiny launcher the agent runs, so
#       macOS can ask once to let the scan read ~/Desktop and ~/Downloads
#   ~/Library/LaunchAgents/local.a64run.scan.plist  runs the scanner at login, when
#       the watched folders change, and every 10 minutes
#   ~/Library/Services/Open with a64run.workflow   Finder Quick Action
# Safe to run again, for example after rebuilding a64run.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
. "$repo/tools/a64run-common.sh"
label=local.a64run.scan
plist="$HOME/Library/LaunchAgents/$label.plist"
dom="gui/$(id -u)"

[ -x "$repo/build/a64run" ] || { echo "build a64run first: make" >&2; exit 1; }
[ -d "$repo/runtime/lib" ] || { echo "missing $repo/runtime/lib: run make first" >&2; exit 1; }

# 1. a64run and its arm64 C++ runtime (a64run finds ../runtime/lib next to itself).
mkdir -p "$A64_HOME/bin" "$A64_HOME/runtime" "$A64_HOME/tools" "$A64_LOG_DIR" "$HOME/Library/LaunchAgents"
cp "$repo/build/a64run" "$A64_HOME/bin/.a64run.new" && mv -f "$A64_HOME/bin/.a64run.new" "$A64_HOME/bin/a64run"
rm -rf "$A64_HOME/runtime/.lib.new" && cp -R "$repo/runtime/lib" "$A64_HOME/runtime/.lib.new"
rm -rf "$A64_HOME/runtime/lib" && mv "$A64_HOME/runtime/.lib.new" "$A64_HOME/runtime/lib"
for f in a64run-common.sh make-wrapper.sh a64run-scan.sh make-quick-action.sh uninstall-auto-wrappers.sh; do
	cp "$repo/tools/$f" "$A64_HOME/tools/$f"
done
chmod 755 "$A64_HOME/tools/"*.sh
printf '%s\n' "$repo" > "$A64_HOME/source-checkout"
export A64RUN_BIN="$A64_HOME/bin/a64run"

# 2. The launcher app. Rebuilt only when its source changes: macOS ties the
# Desktop/Downloads consent to this exact binary.
app="$A64_HOME/a64run Scanner.app"
helper="$app/Contents/MacOS/a64run-scanner"
want="$(shasum -a 256 "$repo/tools/scan-helper.c" | cut -d' ' -f1)"
if [ ! -x "$helper" ] || [ "$(cat "$app/Contents/Resources/source.sha256" 2>/dev/null)" != "$want" ]; then
	rm -rf "$app.new"; mkdir -p "$app.new/Contents/MacOS" "$app.new/Contents/Resources"
	cat > "$app.new/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>a64run-scanner</string>
<key>CFBundleIdentifier</key><string>local.a64run.scanner</string>
<key>CFBundleName</key><string>a64run Scanner</string>
<key>CFBundleDisplayName</key><string>a64run Scanner</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSBackgroundOnly</key><true/>
<key>LSUIElement</key><true/>
</dict></plist>
PL
	clang -O2 -o "$app.new/Contents/MacOS/a64run-scanner" "$repo/tools/scan-helper.c"
	printf '%s\n' "$want" > "$app.new/Contents/Resources/source.sha256"
	codesign --force -s - -i local.a64run.scanner "$app.new" 2>/dev/null || true
	rm -rf "$app" && mv "$app.new" "$app"
fi

# 3. The LaunchAgent.
x() { a64_xml "$1"; }
cat > "$plist.new" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>$label</string>
	<key>ProgramArguments</key>
	<array>
		<string>$(x "$helper")</string>
		<string>/bin/bash</string>
		<string>$(x "$A64_HOME/tools/a64run-scan.sh")</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>A64RUN_BIN</key>
		<string>$(x "$A64RUN_BIN")</string>
		<key>PATH</key>
		<string>/usr/bin:/bin:/usr/sbin:/sbin</string>
	</dict>
	<key>RunAtLoad</key>
	<true/>
	<key>WatchPaths</key>
	<array>
		<string>/Applications</string>
		<string>$(x "$HOME/Applications")</string>
		<string>$(x "$HOME/Desktop")</string>
		<string>$(x "$HOME/Downloads")</string>
	</array>
	<key>StartInterval</key>
	<integer>600</integer>
	<key>ThrottleInterval</key>
	<integer>30</integer>
	<key>Nice</key>
	<integer>10</integer>
	<key>LowPriorityIO</key>
	<true/>
	<key>LowPriorityBackgroundIO</key>
	<true/>
	<key>ProcessType</key>
	<string>Background</string>
	<key>StandardOutPath</key>
	<string>$(x "$A64_LOG_DIR/scan-agent.log")</string>
	<key>StandardErrorPath</key>
	<string>$(x "$A64_LOG_DIR/scan-agent.log")</string>
</dict>
</plist>
PL
plutil -lint -s "$plist.new"
mv -f "$plist.new" "$plist"
launchctl bootout "$dom/$label" 2>/dev/null || true
launchctl bootout "$dom" "$plist" 2>/dev/null || true
for try in 1 2 3 4 5; do
	launchctl bootstrap "$dom" "$plist" 2>/dev/null && break
	[ $try = 5 ] && { launchctl bootstrap "$dom" "$plist"; exit 1; }
	sleep 1
done

# 4. The Finder Quick Action.
wf="$("$A64_HOME/tools/make-quick-action.sh" "$HOME/Library/Services")"
/System/Library/CoreServices/pbs -flush 2>/dev/null || true
/System/Library/CoreServices/pbs -update 2>/dev/null || true

echo "installed:"
echo "  $A64_HOME/bin/a64run (+ runtime/lib, tools/, a64run Scanner.app)"
echo "  $plist (loaded; first scan is running now)"
echo "  $wf"
echo "logs: $A64_LOG_DIR/scan.log, $A64_LOG_DIR/<App>.log"
