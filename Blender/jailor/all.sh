#!/bin/bash
# The whole Jailor from the sculpt and the clips to the files Unity reads.  bash all.sh <out .blend> <fbx dir> <texture dir> [res=2048] [mesh] [arms] [cloth] [paint]
# mesh = rebuild the game mesh, tangents and bake first; arms = find the room his arms need for robe and chain again (elbowroom.py, after a change of robe, chain or clips);
# cloth = simulate the robe for all clips again; paint = paint the textures again
set -eo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 JAILOR_SCALE=0.580144; B="H:/blender/blender.exe --background --factory-startup --threads 4 --python-exit-code 1 --python rig.py --"; BLEND=$(realpath -m "$1" | sed "s#^/\([a-z]\)/#\1:/#"); OUT=$(realpath -m "$2" | sed "s#^/\([a-z]\)/#\1:/#"); TEX=$(realpath -m "$3" | sed "s#^/\([a-z]\)/#\1:/#"); echo "to $BLEND | $OUT | $TEX"; mkdir -p "$OUT" "$TEX" "$(dirname "$BLEND")"; RES=${4:-2048}; has() { [[ " ${@:2} " == *" $1 "* ]]; }
sims() { printf '%s\n' "$@" | xargs -P 5 -I{} bash -c "python -W ignore robesim.py {}"; }
# the iron lies on the robe: both are laid again whenever their script or the robe is newer than what is on disk
if has mesh "$@"; then { [ cache/wraps.npz -nt wraps.py ] && [ cache/wraps.npz -nt cache/cloth_robe.npz ]; } || python wraps.py; { [ cache/iron.npz -nt iron.py ] && [ cache/iron.npz -nt cache/wraps.npz ]; } || python iron.py; python game.py & GP=$!; rm -f cache/robesim_mesh.npz; fi
python clips_extra.py; [ -f cache/robesim_mesh.npz ] || python -c "import robesim; robesim.build()"
# the arms: first the robe hangs as if they were not there, then every clip gets as much room as it needs
if has arms "$@"; then rm -f cache/clips/arm_out.npz; sims "idle --noarms" "search --noarms" "patrol chase --noarms" "stagger --noarms" "carry_idle carry_run --noarms"; [ -z "$GP" ] || { wait $GP; GP=; }; python -W ignore elbowroom.py; fi
if has mesh "$@" || has arms "$@" || has cloth "$@"; then sims "idle grab" "search" "patrol chase jump carry_jump" "stagger flash_hit" "carry_idle carry_run put_down"; python -W ignore robesim.py --land; fi
[ -z "$GP" ] || wait $GP
# skin that would come through the cloth sinks under it: this changes the mesh, so tangents and textures come after it
if has mesh "$@" || has arms "$@" || has cloth "$@"; then python -W ignore settle.py; $B tangents | tail -2; fi
tex() { if has mesh "$@"; then python bake.py $RES; fi; if has mesh "$@" || has paint "$@"; then python paint.py $RES --out="$TEX"; fi; }
tex "$@" & TP=$!
python export.py; python links.py "$OUT/JailorClips.json"; wait $TP; $B save "$BLEND" "$OUT" "$TEX" | tail -5
