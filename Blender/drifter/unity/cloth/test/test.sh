#!/bin/bash
# test.sh work_folder   1. compiles CharacterClothFit against Unity's own assemblies   2. runs it on a stand-in skeleton made from the FBX and compares it with drive.py. Needs python with numpy; leaves its files in the work folder
W=$(cygpath -m "${1:?name a work folder}"); mkdir -p "$W"; cd "$(dirname "$0")" || exit 1; U=/h/Unity/6000.4.1f1/Editor/Data; B=$U/MonoBleedingEdge; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; bad=0
csc() { nice -n 5 "$B/bin/mono.exe" "$B/lib/mono/4.5/csc.exe" -nologo -langversion:9.0 "$@"; }
R=(); for f in "$U"/Managed/UnityEngine/UnityEngine.*Module.dll; do R+=("-r:$(cygpath -w "$f")"); done
csc -target:library -warnaserror+ -nowarn:0649 -noconfig -nostdlib+ -r:"$(cygpath -w $U/NetStandard/ref/2.1.0/netstandard.dll)" "${R[@]}" -r:"$(cygpath -w "../../../../../Library/ScriptAssemblies/Assembly-CSharp.dll")" -out:"$W/lib.dll" ../CharacterClothFit.cs && echo "ok    compiles against Unity 6000.4.1f1" || bad=1
python make_data.py "$W" || bad=1; cp "$U"/Managed/UnityEngine/UnityEngine.{Core,SharedInternals}Module.dll "$W/"
csc -optimize -nowarn:0436,0649 -r:"$W/UnityEngine.CoreModule.dll" -r:"$(cygpath -w $B/lib/mono/4.5/Facades/netstandard.dll)" -r:System.Web.Extensions.dll -out:"$W/t.exe" Program.cs FakeUnity.cs ../CharacterClothFit.cs && nice -n 5 "$B/bin/mono.exe" "$W/t.exe" "$W/data.txt" ../../../../export/drifter/Drifter_drive.json || bad=1
exit $bad
