#!/bin/bash
# compile.sh   compiles the game files, then game files and importer together, against Unity's own and the game's compiled assemblies (read only)
# (0436: once the files are in Assets the game's assembly has the same classes; the ones here win)
cd "$(dirname "$0")/.."; U=/h/Unity/6000.4.1f1/Editor/Data; B=$U/MonoBleedingEdge; S="/h/Unity/Maze Escape/Library/ScriptAssemblies"; T=$(mktemp -d "$PWD/test/tmp.XXXXXX"); trap 'rm -rf "$T"' EXIT; W=$(cygpath -m "$T"); GAME="CharacterGripMath.cs CharacterGripArm.cs CharacterGripSet.cs CharacterGripPose.cs CharacterGripLeftHand.cs"
ref() { echo "-r:\"$(cygpath -m "$1")\""; }; { ref $U/NetStandard/ref/2.1.0/netstandard.dll; for d in "$U"/Managed/UnityEngine/UnityEngine.*Module.dll "$S"/Assembly-CSharp.dll "$S"/Unity.Netcode.Runtime.dll; do ref "$d"; done; } > "$T/game.rsp"; for d in "$U"/Managed/UnityEngine/UnityEditor.*Module.dll; do ref "$d"; done > "$T/editor.rsp"
csc() { "$B/bin/mono.exe" "$(cygpath -m $B/lib/mono/4.5/csc.exe)" -noconfig -nostdlib+ -nologo -langversion:9 -warn:4 -nowarn:0436,0649 -target:library "$@"; }
csc -out:"$W/game.dll" @"$W/game.rsp" $GAME && echo "game files: compiled, no other warnings than printed above" && csc -out:"$W/editor.dll" @"$W/game.rsp" @"$W/editor.rsp" $GAME CharacterGripImporter.cs && echo "importer: compiled"
