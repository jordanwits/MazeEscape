#!/bin/bash
# copyin.sh assets <fbx folder> <texture folder>   model, clips, ClownClips.json and textures into Assets/Characters/Clown
# copyin.sh code                                   the drafts from unity/runtime and unity/editor to their places
# copyin.sh nettest [out]                          the temporary network client into Assets/_TmpClown, or out again
# Only when nobody uses the editor. What is replaced is kept in the scratch folder under backup/. Afterwards refresh Unity with
# scope "all" and read the console at once; with compile errors nobody can enter play mode, so then put the backup back.
. "$(dirname "$0")/common.sh"
A="$ROOT/Assets/Characters/Clown"
case "$1" in
assets)
  [ -f "$2/Clown.fbx" ] && [ -f "$2/ClownClips.json" ] && ls "$3"/Clown_*_BaseColor.png > /dev/null || { echo "need <folder with Clown.fbx, Clown@*.fbx, ClownClips.json> <folder with Clown_*.png>"; exit 1; }
  free; mkdir -p "$A/Models" "$A/Animations" "$A/Textures"
  cp "$2/Clown.fbx" "$A/Models/" && cp "$2"/Clown@*.fbx "$2/ClownClips.json" "$A/Animations/" && cp "$3"/Clown_{Skin,Cloth,Props}_{BaseColor,Normal,MetallicSmoothness}.png "$A/Textures/" && ls "$A/Models" "$A/Animations" "$A/Textures" ;;
code)
  bash "$HERE/../compile.sh" || { echo "The drafts do not compile; nothing copied."; exit 1; }
  free; B="$S/backup/$(date +%m%d_%H%M%S)"; mkdir -p "$B"
  for f in "$HERE"/../runtime/*.cs "$HERE"/../editor/*.cs; do n=$(basename "$f"); to=$(find "$ROOT/Assets" -name "$n" -not -path '*/_Tmp*' | head -1)
    [ -z "$to" ] && { case "$f" in */editor/*) to="$ROOT/Assets/Editor/$n" ;; *) to="$ROOT/Assets/Scripts/Enemy/$n" ;; esac; }
    [ -f "$to" ] && { cmp -s "$f" "$to" && continue; cp "$to" "$B/"; }
    cp "$f" "$to" && echo "$to"; done; echo "replaced files are in $B" ;;
nettest)
  free; if [ "$2" = out ]; then rm -f "$ROOT/Assets/_TmpClown/ClownNetTest.cs"{,.meta} && rmdir "$ROOT/Assets/_TmpClown" && rm -f "$ROOT/Assets/_TmpClown.meta" && echo "taken out"
  else mkdir -p "$ROOT/Assets/_TmpClown" && cp "$HERE/ClownNetTest.cs" "$ROOT/Assets/_TmpClown/" && echo "put in: do not commit"; fi ;;
*) sed -n 2,6p "$0"; exit 1 ;;
esac
