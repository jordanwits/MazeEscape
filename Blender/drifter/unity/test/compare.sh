#!/bin/bash
# compare.sh sound.wav ...   the C# port of the speech analysis against talk.py, on the same recordings (16 kHz, mono)
cd "$(dirname "$0")"; B=/h/Unity/6000.4.1f1/Editor/Data/MonoBleedingEdge/bin; T=$(mktemp -d); "$B/mono.exe" "$B/../lib/mono/4.5/csc.exe" -nologo -langversion:latest -optimize -out:"$(cygpath -w "$T")\\t.exe" Program.cs ../VoiceMouthShapes.cs || exit 1
for f in "$@"; do "$B/mono.exe" "$T/t.exe" "$f" "$T/w.txt"; python compare.py "$f" "$(cygpath -m "$T")/w.txt"; done; rm -f "$T/t.exe" "$T/w.txt"; rmdir "$T"
