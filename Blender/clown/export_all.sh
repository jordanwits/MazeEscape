#!/bin/bash
# From finished clips (cache/clips) and the finished mesh (cache/game.pkl, after settle.py) to everything Unity reads.   bash export_all.sh [textures] [out dir]
#   writes  export/Clown.fbx  export/Clown@<Name>.fbx (ten)  export/ClownClips.json  export/Clown.blend          (out dir: another folder instead of export)
#   textures = bake and paint again as well: textures/Clown_<Skin|Cloth|Props>_*.png. Needed after every change of game.pkl, not after a change of clips
# Never more than 6 threads at once. Every step stops the script when it fails; the files are good when the last line says PASS.
# Another mesh or clip set for trials: GAME=rig_game EXP=rig_export OUTTAN=rig_tangents bash export_all.sh H:/somewhere
set -eo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1; T0=$SECONDS
TEXTURES=; [ "$1" = textures ] && { TEXTURES=1; shift; }; OUT="${1:-export}"; mkdir -p "$OUT"; GAME=${GAME:-game}; EXP=${EXP:-export}; TAN=${OUTTAN:-tangents}; TEX="$(pwd -W)/textures"; LOG=cache/export_log; mkdir -p $LOG
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1; }
rig() { local n=$1; shift; "H:/blender/blender.exe" --background --factory-startup --threads "$n" --python-exit-code 1 --python "$@"; }
say() { printf '%4d s  %s\n' $((SECONDS - T0)) "$1"; }
# runs "name:command" side by side, shows what matters of each log, fails if one fails
side() { local p=() n=() i bad=0; for c in "$@"; do ( eval "${c#*:}" ) > "$LOG/${c%%:*}.log" 2>&1 & p+=($!); n+=("${c%%:*}"); done
  for i in "${!p[@]}"; do if wait "${p[$i]}"; then grep -a "^MODEL\|^CLIP\|^BLEND\|^TANGENTS\|^export:\|^SAVED\|^CHECK\|^NO TEXTURES\|MISSING" "$LOG/${n[$i]}.log" || true; else bad=1; echo "FAILED: ${n[$i]}"; tail -25 "$LOG/${n[$i]}.log"; fi; done; return $bad; }
[ -f "cache/$GAME.pkl" ] || { echo "cache/$GAME.pkl is missing: python game.py, then python settle.py"; exit 1; }
# 1. bones of every frame (4 threads) beside what Unity must know of the clips (1) and the corner tangents (1)
side "export:threads 1; python export.py --out=$EXP --jobs=4" "links:threads 1; python links.py '$OUT/ClownClips.json'" "tangents:threads 1; rig 1 rig.py -- tangents --game=$GAME --out=$TAN"; say "bones, links, tangents"
# 2. textures: they need the tangents of this very mesh, and the .blend and Clown.fbx point at them
if [ -n "$TEXTURES" ]; then [ "$GAME" = game ] || { echo "textures are for the finished mesh only"; exit 1; }; threads 6; python bake.py; threads 1; PAINT_THREADS=3 python paint.py; say "textures"; fi
# 3. the files, 6 threads: model, two halves of the clips, .blend
side "model:threads 1; rig 1 rig.py -- model '$OUT' '$TEX' --game=$GAME" "clips1:threads 2; rig 2 rig.py -- clips '$OUT' Idle,Chase,Swing,Flash,Flinch --exp=$EXP" "clips2:threads 1; rig 1 rig.py -- clips '$OUT' Patrol,Stagger,Search,Laugh,Death --exp=$EXP" "blend:threads 2; rig 2 rig.py -- blend '$OUT/Clown.blend' '$TEX' --game=$GAME --exp=$EXP"; say "FBX and .blend"
# 4. what was written, read back
side "check:threads 4; rig 4 check_export.py -- '$OUT' --game=$GAME --exp=$EXP --report=$LOG/check.json" || { grep -a "FAIL" $LOG/check.log; exit 1; }
if [ "$GAME" = game ]; then rm -f "$OUT/STAND_IN.txt"; else echo "Clown.fbx and Clown.blend hold the trial mesh cache/$GAME.pkl, not the finished one. The clips and ClownClips.json are real. Run: bash export_all.sh textures" > "$OUT/STAND_IN.txt"; fi
ls -l "$OUT" | awk 'NR>1 && $5>0 {printf "  %9.0f kB  %s\n", $5/1024, $9}'; say "done"
