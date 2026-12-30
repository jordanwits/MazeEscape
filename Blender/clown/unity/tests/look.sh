#!/bin/bash
# look.sh <outdir> [more player arguments, e.g. -force-d3d11] : stills of Clown and Jailor from the BUILT game, per mesh LOD. No editor, no network, no Steam.
. "$(dirname "$0")/common.sh"; D="$S/${1:?output folder}"; shift; rm -rf "$D"; mkdir -p "$D"
DLL=$(find "$S/player" -name steam_api64.dll); [ -n "$DLL" ] && mv "$DLL" "$DLL.off"
python "$HERE/prefs.py" save || exit 1
timeout 170 "$S/player/ClownTest.exe" -screen-width 640 -screen-height 480 -screen-fullscreen 0 -clownlook "$D" -logFile "$D/player.log" "$@" > /dev/null 2>&1; echo "exit $?"
python "$HERE/prefs.py" restore; cat "$D/done.txt"; grep -c "Crash!!!" "$D/player.log"
