#!/bin/bash
# Undo install-auto-wrappers.sh.
# usage: uninstall-auto-wrappers.sh [--remove-wrappers]
# Removes the LaunchAgent and the Quick Action. Wrappers keep working, so the
# installed a64run copy in ~/.a64run stays. With --remove-wrappers, every
# "<Name> (a64run).app" wrapper in the scanned folders is removed too, along
# with ~/.a64run/bin, runtime, tools and a64run Scanner.app (~/.a64run/jdk is left alone).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
. "$here/a64run-common.sh"
label=local.a64run.scan
plist="$HOME/Library/LaunchAgents/$label.plist"
remove=0
for a in "$@"; do
	case "$a" in
	--remove-wrappers) remove=1 ;;
	*) echo "usage: $0 [--remove-wrappers]" >&2; exit 2 ;;
	esac
done

launchctl bootout "gui/$(id -u)/$label" 2>/dev/null && echo "stopped $label"
[ -f "$plist" ] && rm -f "$plist" && echo "removed $plist"
wf="$HOME/Library/Services/Open with a64run.workflow"
[ -d "$wf" ] && rm -rf "$wf" && echo "removed $wf"
/System/Library/CoreServices/pbs -flush 2>/dev/null || true

if [ $remove = 1 ]; then
	scan="$A64_HOME/tools/a64run-scan.sh"
	[ -f "$scan" ] || scan="$here/a64run-scan.sh"
	/bin/bash "$scan" --remove-wrappers
	echo "wrappers removed (see $A64_LOG_DIR/scan.log)"
	rm -rf "$A64_HOME/bin" "$A64_HOME/runtime" "$A64_HOME/tools" "$A64_HOME/source-checkout" \
		"$A64_HOME/a64run Scanner.app"
	rm -f "$HOME/Library/Caches/a64run/scan.cache" "$HOME/Library/Caches/a64run/scan.cache".*
	echo "removed $A64_HOME/{bin,runtime,tools,a64run Scanner.app}"
fi
exit 0
