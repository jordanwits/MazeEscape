#!/bin/bash
# The whole Jailor from the sculpt and the clips to the files Unity reads.  bash all.sh <out .blend> <fbx dir> <texture dir> [res=2048] [mesh] [cloth] [paint]
# mesh = rebuild the game mesh, tangents and bake first; cloth = simulate the robe for all clips again; paint = paint the textures again
set -eo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 JAILOR_SCALE=0.580144; B="H:/blender/blender.exe --background --factory-startup --threads 4 --python-exit-code 1 --python rig.py --"; BLEND=$(realpath -m "$1" | sed "s#^/\([a-z]\)/#\1:/#"); OUT=$(realpath -m "$2" | sed "s#^/\([a-z]\)/#\1:/#"); TEX=$(realpath -m "$3" | sed "s#^/\([a-z]\)/#\1:/#"); echo "to $BLEND | $OUT | $TEX"; RES=${4:-2048}; has() { [[ " ${@:2} " == *" $1 "* ]]; }
# the iron lies on the robe: both are laid again whenever their script or the robe is newer than what is on disk
if has mesh "$@"; then { [ cache/wraps.npz -nt wraps.py ] && [ cache/wraps.npz -nt cache/cloth_robe.npz ]; } || python wraps.py; { [ cache/iron.npz -nt iron.py ] && [ cache/iron.npz -nt cache/wraps.npz ]; } || python iron.py; python game.py; $B tangents | tail -2; fi
# textures and robe do not need each other
tex() { if has mesh "$@"; then python bake.py $RES; fi; if has mesh "$@" || has paint "$@"; then python paint.py $RES --out="$TEX"; fi; }
tex "$@" & TP=$!
python clips_extra.py
if has mesh "$@" || has cloth "$@"; then has mesh "$@" && rm -f cache/robesim_mesh.npz; [ -f cache/robesim_mesh.npz ] || python -c "import robesim; robesim.build()"; printf '%s\n' "idle grab" "search" "patrol chase jump carry_jump" "stagger flash_hit" "carry_idle carry_run put_down" | xargs -P 5 -I{} bash -c "python robesim.py {}" ; python robesim.py --land; fi
wait $TP; python export.py; python links.py "$OUT/JailorClips.json"; $B save "$BLEND" "$OUT" "$TEX" | tail -5
