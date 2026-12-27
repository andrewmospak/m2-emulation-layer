#!/bin/bash
# Keep a64run wrappers next to every arm64-only macOS app.
#
# usage: tools/a64run-scan.sh [-v] [--remove-wrappers] [DIR[:DEPTH] ...]
#
# Looks for .app bundles in each DIR and in up to DEPTH levels of subfolders
# below it (never inside a bundle). Default:
#   /Applications:1  ~/Applications:1  ~/Desktop:0  ~/Downloads:1
# For each app whose main executable has an arm64 slice and no x86_64 slice
# it makes sure "<Name> (a64run).app" exists and is current, next to the app,
# or in ~/Applications/a64run/ when the app's folder is not writable.
# Wrappers whose app is gone are removed. Only bundles with a local.a64run.*
# bundle id AND the a64run marker in their run script are ever changed.
#
#   --remove-wrappers  remove every a64run wrapper found instead
#   -v                 log a summary line even when nothing changed
#
# Environment: A64RUN_BIN (a64run binary), A64RUN_ALT_DIR, A64RUN_SCAN_CACHE,
# A64RUN_SCAN_LOG override the defaults (used by the tests).
export LC_ALL=en_US.UTF-8
here="$(cd "$(dirname "$0")" && pwd)"
. "$here/a64run-common.sh"

BIN="$(a64_default_bin "$here")"
ALT="${A64RUN_ALT_DIR:-$HOME/Applications/a64run}"
CACHE="${A64RUN_SCAN_CACHE:-$HOME/Library/Caches/a64run/scan.cache}"
LOG="${A64RUN_SCAN_LOG:-$A64_LOG_DIR/scan.log}"
export A64RUN_BIN="$BIN"

remove_all=0 verbose=0 specs=()
for a in "$@"; do
	case "$a" in
	--remove-wrappers) remove_all=1 ;;
	-v) verbose=1 ;;
	-h|--help) sed -n '2,22p' "$0"; exit 0 ;;
	*) specs+=("$a") ;;
	esac
done
[ ${#specs[@]} -gt 0 ] || specs=("/Applications:1" "$HOME/Applications:1" "$HOME/Desktop:0" "$HOME/Downloads:1")

mkdir -p "$(dirname "$CACHE")" "$(dirname "$LOG")"
if [ -f "$LOG" ] && [ "$(stat -f %z "$LOG")" -gt 1048576 ]; then mv -f "$LOG" "$LOG.old"; fi
log() {
	printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG"
	[ -t 1 ] && printf '%s\n' "$*"
	return 0
}

# One scan at a time.
lock="$CACHE.lock"
if ! mkdir "$lock" 2>/dev/null; then
	pid="$(cat "$lock/pid" 2>/dev/null)"
	if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then exit 0; fi
	rm -rf "$lock"; mkdir "$lock" || exit 1
fi
echo $$ > "$lock/pid"
work="$(mktemp -d "${TMPDIR:-/tmp}/a64run-scan.XXXXXX")"
trap 'rm -rf "$work" "$lock"' EXIT

# Run a command, giving up after $1 seconds (status 124), like coreutils timeout.
limited() {
	local secs="$1"; shift
	local flag; flag="$(mktemp "${TMPDIR:-/tmp}/a64run-lim.XXXXXX")"; rm -f "$flag"
	"$@" & local cpid=$!
	( sleep "$secs"; : > "$flag"; kill -TERM "$cpid" 2>/dev/null; sleep 1; kill -KILL "$cpid" 2>/dev/null ) & local wpid=$!
	wait "$cpid" 2>/dev/null; local st=$?
	kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
	if [ -e "$flag" ]; then rm -f "$flag"; return 124; fi
	return $st
}
skipped_dirs=()

# 1. Every .app in the watched folders, plus the fallback wrapper folder.
: > "$work/apps"
: > "$work/denied"
[ -d "$ALT" ] && specs+=("$ALT:0")
for spec in "${specs[@]}"; do
	d="$spec" depth=0
	case "$spec" in *:[0-9]) d="${spec%:*}"; depth="${spec##*:}" ;; esac
	d="${d%/}"; [ -n "$d" ] || d=/
	[ -d "$d" ] || continue
	# A folder behind a privacy prompt nobody has answered yet blocks its reader
	# until the prompt is answered; skip it this round instead of stalling the
	# whole scan (the other folders, /Applications included, still get done).
	if ! limited 15 find "$d" -mindepth 1 -maxdepth $((depth + 1)) \
		\( -name '.*' -prune \) -o \( -name '*.app' -type d -prune -print \) \
		>> "$work/apps" 2>> "$work/denied"; then
		[ $? = 124 ] && { echo "find: $d: waiting for permission" >> "$work/denied"; skipped_dirs+=("$d"); }
	fi
done
sort -u "$work/apps" -o "$work/apps"

# Report folders we may not read (privacy settings) once, not on every run.
grep -o '^find: .*' "$work/denied" | sort -u > "$work/denied.now"
if ! cmp -s "$work/denied.now" "$CACHE.denied" 2>/dev/null; then
	while IFS= read -r l; do log "cannot read: ${l#find: }"; done < "$work/denied.now"
	cp "$work/denied.now" "$CACHE.denied"
fi

# 2. Identity of each app's Info.plist, joined with the cache (path+mtime).
sed 's|$|/Contents/Info.plist|' "$work/apps" | tr '\n' '\0' |
	xargs -0 stat -f '%m:%c:%z:%i%t%N' 2>/dev/null |
	sed 's|/Contents/Info\.plist$||' > "$work/stats"
touch "$CACHE"
awk -F'\t' '
	FILENAME == ARGV[1] { p = $0; sub(/^[^\t]*\t[^\t]*\t/, "", p); sig[p] = $1; ver[p] = $2; next }
	{ p = $0; sub(/^[^\t]*\t/, "", p)
	  v = ((p in sig) && sig[p] == $1) ? ver[p] : "?"
	  print $1 "\t" v "\t" p }' "$CACHE" "$work/stats" > "$work/joined"

classify() {
	local app="$1" exe archs pl="$1/Contents/Info.plist"
	if a64_is_wrapper "$app"; then echo wrap; return; fi
	# iOS/iPadOS apps installed on a Mac: arm64-only but not ours to run.
	if [ -e "$app/Wrapper" ] || [ -e "$app/WrappedBundle" ]; then echo no; return; fi
	[ "$(a64_plist_get "$pl" LSRequiresIPhoneOS)" = true ] && { echo no; return; }
	exe="$(a64_plist_get "$pl" CFBundleExecutable)"
	[ -n "$exe" ] && [ -f "$app/Contents/MacOS/$exe" ] || { echo no; return; }
	archs=" $(lipo -archs "$app/Contents/MacOS/$exe" 2>/dev/null) "
	case "$archs" in *" x86_64 "*|*" x86_64h "*) echo no; return ;; esac
	case "$archs" in *" arm64 "*) echo arm ;; *) echo no ;; esac
}

W_PATH=() W_SRC=() W_USED=() ARMS=()
: > "$work/cache.new"
checked=0
while IFS= read -r line; do
	sig="${line%%$'\t'*}"; rest="${line#*$'\t'}"
	v="${rest%%$'\t'*}"; app="${rest#*$'\t'}"
	if [ "$v" = "?" ]; then v="$(classify "$app")"; checked=$((checked + 1)); fi
	printf '%s\t%s\t%s\n' "$sig" "$v" "$app" >> "$work/cache.new"
	case "$v" in
	wrap) a64_is_wrapper "$app" || continue
	      W_PATH+=("$app"); W_SRC+=("$(a64_wrapper_source "$app")"); W_USED+=(0) ;;
	arm)  ARMS+=("$app") ;;
	esac
done < "$work/joined"
mv -f "$work/cache.new" "$CACHE"

created=0 refreshed=0 removed=0 errors=0 new_errors=0
: > "$work/errors.now"
# Errors are logged once, not again on every run while they persist.
err() {
	local key
	key="$(printf '%s' "$*" | tr '\n' ' ')"
	errors=$((errors + 1))
	printf '%s\n' "$key" >> "$work/errors.now"
	if ! grep -qxF -- "$key" "$CACHE.errors" 2>/dev/null; then
		log "error: $key"; new_errors=$((new_errors + 1))
	fi
}
rm_wrapper() {  # $1 wrapper, $2 reason
	a64_is_wrapper "$1" || return 1
	if rm -rf "$1"; then log "removed \"$1\" ($2)"; removed=$((removed + 1))
	else err "could not remove \"$1\""; fi
}
make_wrapper() {  # $1 app, $2 output dir; sets $out
	if out="$("$here/make-wrapper.sh" "$1" "$2" 2>&1)"; then out="$(printf '%s' "$out" | tail -n 1)"; return 0; fi
	err "wrapper for \"$1\": $out"; return 1
}

if [ $remove_all = 1 ]; then
	for i in "${!W_PATH[@]}"; do rm_wrapper "${W_PATH[$i]}" "--remove-wrappers"; done
	log "scan: removed $removed wrapper(s)"
	exit 0
fi

# 3. Each arm64-only app gets exactly one current wrapper.
for app in "${ARMS[@]}"; do
	[ -n "$app" ] || continue
	name="$(basename "$app" .app)"
	# Prefer the wrapper right next to the app, then any other one.
	keep=""
	for i in "${!W_PATH[@]}"; do
		[ "${W_SRC[$i]}" = "$app" ] || continue
		W_USED[$i]=1
		if [ -z "$keep" ] || [ "${W_PATH[$i]}" = "$(dirname "$app")/$name (a64run).app" ]; then keep="${W_PATH[$i]}"; fi
	done
	for i in "${!W_PATH[@]}"; do
		[ "${W_SRC[$i]}" = "$app" ] && [ "${W_PATH[$i]}" != "$keep" ] && rm_wrapper "${W_PATH[$i]}" "duplicate of \"$keep\""
	done
	if [ -z "$keep" ]; then
		dir="$(dirname "$app")"
		[ -w "$dir" ] || { dir="$ALT"; mkdir -p "$ALT"; }
		# Two same-named apps in unwritable folders would share one fallback
		# wrapper name and overwrite each other on every scan; first one wins.
		t="$dir/$name (a64run).app"
		if a64_is_wrapper "$t"; then
			s="$(a64_wrapper_source "$t")"
			if [ "$s" != "$app" ] && [ -e "$s" ]; then
				err "no wrapper for \"$app\": \"$t\" is already the wrapper of \"$s\""; continue
			fi
		fi
		if make_wrapper "$app" "$dir"; then
			log "created \"$out\" for \"$app\""; created=$((created + 1))
		fi
		continue
	fi
	why=""
	head -n 3 "$keep/Contents/MacOS/run" | grep -q "^$A64_MARKER $A64_WRAPPER_VERSION\$" || why="old wrapper format"
	[ -z "$why" ] && [ "$(a64_wrapper_field "$keep" bin)" != "$BIN" ] && why="a64run moved"
	[ -z "$why" ] && [ "$(a64_wrapper_field "$keep" sig)" != "$(a64_src_sig "$app")" ] && why="app or icon changed"
	[ -z "$why" ] && [ "$(basename "$keep")" != "$name (a64run).app" ] && why="app renamed"
	[ -n "$why" ] || continue
	if make_wrapper "$app" "$(dirname "$keep")"; then
		log "refreshed \"$out\" ($why)"; refreshed=$((refreshed + 1))
		[ "$out" != "$keep" ] && rm_wrapper "$keep" "replaced by \"$out\""
	fi
done

# 4. Wrappers whose app is gone. If the app's folder cannot be read (privacy
# settings, unmounted volume) we cannot tell, so the wrapper stays.
gone() {
	local s="$1" p
	[ -n "$s" ] || return 1
	[ -e "$s" ] && return 1
	case "$s" in /Volumes/*) p="${s#/Volumes/}"; [ -d "/Volumes/${p%%/*}" ] || return 1 ;; esac
	for p in "${skipped_dirs[@]}"; do case "$s" in "$p"/*) return 1 ;; esac; done
	p="$(dirname "$s")"
	while [ ! -e "$p" ] && [ "$p" != / ]; do p="$(dirname "$p")"; done
	limited 15 ls "$p" > /dev/null 2>&1
}
for i in "${!W_PATH[@]}"; do
	[ "${W_USED[$i]}" = 1 ] && continue
	gone "${W_SRC[$i]}" && rm_wrapper "${W_PATH[$i]}" "app \"${W_SRC[$i]}\" is gone"
done

mv -f "$work/errors.now" "$CACHE.errors"
if [ $((created + refreshed + removed + new_errors)) -gt 0 ] || [ $verbose = 1 ]; then
	log "scan: $(wc -l < "$CACHE" | tr -d ' ') apps, ${#ARMS[@]} arm64-only, $checked inspected; created $created, refreshed $refreshed, removed $removed, errors $errors (${SECONDS}s)"
fi
exit 0
