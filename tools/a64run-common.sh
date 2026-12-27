# Shared helpers for make-wrapper.sh, a64run-scan.sh and the installers.
# Sourced, not run. Works with the bash 3.2 that ships with macOS.

A64_WRAPPER_VERSION=2
A64_MARKER="# a64run-wrapper:"           # line written into every wrapper's run script
A64_BID_PREFIX="local.a64run."
A64_LOG_DIR="$HOME/Library/Logs/a64run"

# Value of a top-level Info.plist key (binary or XML plists), empty if missing.
a64_plist_get() { /usr/libexec/PlistBuddy -c "Print :$2" "$1" 2>/dev/null || true; }

# The .icns file an app's Info.plist names, or nothing.
a64_icon_path() {
	local icon
	icon="$(a64_plist_get "$1/Contents/Info.plist" CFBundleIconFile)"
	[ -n "$icon" ] || return 0
	[[ "$icon" == *.icns ]] || icon="$icon.icns"
	[ -f "$1/Contents/Resources/$icon" ] && printf '%s\n' "$1/Contents/Resources/$icon"
	return 0
}

# What a wrapper depends on in its source app: Info.plist and icon identity.
# Changes when the app is updated or its icon changes.
a64_src_sig() {
	local ic sig
	sig="$(stat -f '%m:%c:%z:%i' "$1/Contents/Info.plist" 2>/dev/null)"
	ic="$(a64_icon_path "$1")"
	[ -n "$ic" ] && sig="$sig/$(stat -f '%m:%c:%z:%i' "$ic" 2>/dev/null)"
	printf '%s\n' "$sig"
}

# A field ("source", "bin", "sig") from a wrapper's run script.
a64_wrapper_field() {
	sed -n "s/^# a64run-$2: //p" "$1/Contents/MacOS/run" 2>/dev/null | head -n 1
}

# Succeeds only for bundles this tool made: bundle id local.a64run.* AND the
# marker in the run script. Wrappers from the first make-wrapper.sh have no
# marker line but carry its '# opens "..." through a64run' line, which counts.
a64_is_wrapper() {
	local run="$1/Contents/MacOS/run" bid
	[ -f "$run" ] || return 1
	head -n 3 "$run" 2>/dev/null | grep -qE '^(# a64run-wrapper: |# opens ".*" through a64run)' || return 1
	bid="$(a64_plist_get "$1/Contents/Info.plist" CFBundleIdentifier)"
	[[ "$bid" == "$A64_BID_PREFIX"* ]]
}

# Source app path of a wrapper (also understands the first, marker-less format).
a64_wrapper_source() {
	local s
	s="$(a64_wrapper_field "$1" source)"
	[ -n "$s" ] || s="$(sed -n 's/^# opens "\(.*\)" through a64run.*/\1/p' "$1/Contents/MacOS/run" 2>/dev/null | head -n 1)"
	printf '%s\n' "$s"
}

# XML-escape for plist strings.
a64_xml() {
	local s="$1"
	s="${s//&/&amp;}"; s="${s//</&lt;}"; s="${s//>/&gt;}"
	printf '%s' "$s"
}

# Single-quote a string for bash source (safe for any bytes, unlike bash 3.2's %q with UTF-8).
a64_sq() { local q="'\\''"; local s="${1//\'/$q}"; printf "'%s'" "$s"; }

# The a64run binary wrappers and the Quick Action use: $A64RUN_BIN if set, else
# the installed copy (~/.a64run/bin/a64run, outside the privacy-protected
# Documents folder, so double-clicked wrappers don't hang on a consent prompt),
# else build/a64run of the checkout. $1 is the tools directory.
A64_HOME="$HOME/.a64run"
a64_default_bin() {
	if [ -n "${A64RUN_BIN:-}" ]; then printf '%s\n' "$A64RUN_BIN"
	elif [ -x "$A64_HOME/bin/a64run" ]; then printf '%s\n' "$A64_HOME/bin/a64run"
	else printf '%s\n' "$(cd "$1/.." && pwd)/build/a64run"; fi
}
