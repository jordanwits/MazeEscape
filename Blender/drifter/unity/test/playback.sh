#!/bin/bash
# playback.sh sound.wav ...   runs the game's own VoicePlaybackStream (with voice_patch.py applied to a copy) and VoiceMouth without Unity, on good and bad networks
cd "$(dirname "$0")"; G="../../../../Assets/Scripts/Multiplayer"; B=/h/Unity/6000.4.1f1/Editor/Data/MonoBleedingEdge; T=$(mktemp -d); W=$(cygpath -m "$T"); cp "$G/VoicePlaybackStream.cs" "$G/NetworkPlayerVoice.cs" "$T/"; python ../voice_patch.py "$W"
"$B/bin/mono.exe" "$B/lib/mono/4.5/csc.exe" -nologo -langversion:9 -optimize -nowarn:0649 -out:"$W/p.exe" Playback.cs FakeUnity.cs ../VoiceMouth.cs ../VoiceMouthShapes.cs "$W/VoicePlaybackStream.cs" || exit 1
for f in "$@"; do echo "$(basename "$f")"; for c in "60 0 5" "144 .02 30" "30 .05 60" "20 .10 90"; do echo -n "  fps/loss/jitter $c "; "$B/bin/mono.exe" "$W/p.exe" "$f" "$W/o.txt" $c && python playback.py "$f" "$W/o.txt"; done; done; rm -f "$T"/*; rmdir "$T"
