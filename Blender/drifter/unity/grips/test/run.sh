#!/bin/bash
# run.sh   1. the real components with the real JSON on a stand-in skeleton, followed by the game's own follower, against holds_check.py
#          2. CharacterGripMath with Unity's real Vector3 and Quaternion against the stand-in used in 1.
cd "$(dirname "$0")"; U=/h/Unity/6000.4.1f1/Editor/Data; B=$U/MonoBleedingEdge; A="H:/Unity/Maze Escape/Assets/Scripts/Player"; G=${GRIPS:-..}; T=$(mktemp -d "$PWD/tmp.XXXXXX"); trap 'rm -rf "$T"' EXIT; W=$(cygpath -m "$T"); L=$(cygpath -m $B/lib/mono/4.5)
csc() { "$B/bin/mono.exe" "$L/csc.exe" -nologo -langversion:9 -optimize "$@"; }
PYTHONDONTWRITEBYTECODE=1 python expect.py "$W" || exit 1
ALL=(FakeUnity.cs Program.cs MathTwice.cs "$W/Seat.cs" "$G"/CharacterGrip{Math,Arm,Set,Pose,LeftHand,Importer}.cs "$A/HeldItemHandSocketFollow.cs" "$A/HarmonicaItem.cs" "$A/PlayerMouthFrame.cs" "$A/HeldGripStyle.cs")
csc -nowarn:0649,0414,0108,0114 -main:Program -out:"$W/t.exe" "${ALL[@]}" && csc -nowarn:0649,0414,0108,0114 -main:MathTwice -out:"$W/fake.exe" "${ALL[@]}" || exit 1
"$B/bin/mono.exe" "$W/t.exe" ../../../../export/drifter/Drifter_holds.json "$W/expect.txt"; r=$?
cp "$U/Managed/UnityEngine/UnityEngine.CoreModule.dll" "$T/"; csc -out:"$W/real.exe" -r:"$W/UnityEngine.CoreModule.dll" -r:"$L/Facades/netstandard.dll" MathTwice.cs "$G/CharacterGripMath.cs" || exit 1
"$B/bin/mono.exe" "$W/fake.exe" > "$T/fake.txt"; "$B/bin/mono.exe" "$W/real.exe" > "$T/real.txt" 2> "$T/error.txt" || cat "$T/error.txt"; python - "$W" <<'P' || r=1
import sys, re
a, b = ([re.findall(r"-?\d+\.\d+", l) for l in open(sys.argv[1] + "/%s.txt" % n) if re.match(r"-?\d", l)] for n in ("fake", "real")); d = max(abs(float(x) - float(y)) for p, q in zip(a, b) for x, y in zip(p, q)) if a and len(a) == len(b) and all(len(p) == len(q) for p, q in zip(a, b)) else 9
miss = sum("misses" in l for l in open(sys.argv[1] + "/fake.txt")); print("maths with Unity's own Vector3 and Quaternion: %d lines, largest difference %.4f, two-bone misses %d" % (len(b), d, miss)); d > 2e-3 and print(open(sys.argv[1] + "/real.txt").read()[:800]); sys.exit(d > 2e-3 or miss > 0)
P
exit $r
