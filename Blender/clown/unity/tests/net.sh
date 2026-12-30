#!/bin/bash
# net.sh <outdir> [prey] [late] : the editor hosts Level02, a second player from player.cs joins on this machine; both write
# what they see. "prey": the client is hunted, not the host. "late": the client joins when the hunt is already on.
# EXTRA="-nopics -hideclown -lodswitch -force-d3d11" in the environment goes to the client.
# Before: copyin.sh nettest, then python run.py player.cs. Afterwards: copyin.sh nettest out.
. "$(dirname "$0")/common.sh"; N=${1:?name of the output folder}; D="$S/$N"; shift; PREY=""; LATE=""; for a in "$@"; do [ "$a" = prey ] && PREY=1; [ "$a" = late ] && LATE=1; done
EXE="$S/player/ClownTest.exe"; [ -f "$EXE" ] || { echo "no $EXE: python run.py player.cs first"; exit 1; }
DLL=$(find "$S/player" -name steam_api64.dll); [ -n "$DLL" ] && mv "$DLL" "$DLL.off"          # without Steam: else it starts the real game through Steam and unlocks achievements on the user's account
free; rm -rf "${S:?}/$N"; mkdir -p "$D"
python "$HERE/prefs.py" save || exit 1
join() { "$EXE" -screen-width 640 -screen-height 480 -screen-fullscreen 0 -clowntest "$D" ${PREY:+-prey} $EXTRA -logFile "$D/player.log" > /dev/null 2>&1 & P=$!; for i in $(seq 1 60); do grep -q connected "$D/log.txt" 2>/dev/null && break; sleep 1; done; grep -m1 connected "$D/log.txt"; }
quit() { [ -n "$P" ] && kill "$P" 2>/dev/null; sleep 2; python "$HERE/prefs.py" restore; python "$HERE/run.py" stop.cs | grep '"result"'; exit "$1"; }
ask 'asked\|ours is running' 20 play.cs SCENE=Assets/Scenes/Menu.unity || quit 1
ask "hosting True" 90 host1.cs || quit 1; sleep 2
[ -z "$LATE" ] && { join; sleep 3; }
ask "asked for" 60 host2.cs || quit 1
HOST=true; [ -n "$PREY" ] && HOST=false
if [ -n "$LATE" ]; then ask watching 90 nethost.cs OUTDIR=$N WAITFOR=1 HOSTPREY=$HOST || quit 1; join # it needs some 25 s to get in: by then the hunt is on
else ask watching 90 nethost.cs OUTDIR=$N HOSTPREY=$HOST || quit 1; fi
for i in $(seq 1 150); do grep -q "^end" "$D/log.txt" 2>/dev/null && break; kill -0 $P 2>/dev/null || break; sleep 1; done
echo "--- client"; cat "$D/log.txt"; echo "--- host"; cat "$D/host.txt"; echo "--- exceptions in the client's log: $(grep -c Exception "$D/player.log")"; grep -m5 -A3 Exception "$D/player.log"
quit 0
