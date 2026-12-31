#!/bin/bash
# meshes, tangents and maps of the hard parts in one go, and a folder with the maps under the names view.py wants. Hair maps and choice of cards only with "hair"
cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; HERE="$(pwd -W)"; T="$HERE/../../textures/nurse/game/part"; V="C:/Users/jorda/AppData/Local/Temp/claude/s/595746591596/scratchpad/hardtex"; mkdir -p "$V"
[ "$1" = hair ] && nice -n 5 python hair_game.py tex pick
nice -n 5 python hard.py && nice -n 5 python assemble.py hard --out="$HERE/cache/game_hard.pkl" && TRIAL=_hard nice -n 5 H:/blender/blender.exe --background --factory-startup --threads 2 --python rig.py -- tangents | grep TANG && nice -n 5 python hard_bake.py
python hard_viewtex.py
