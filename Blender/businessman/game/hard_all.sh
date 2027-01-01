#!/bin/bash
# meshes, tangents and maps of the hard parts in one go, and a folder with the maps (2048, as in the game) under the names view.py wants
cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; HERE="$(pwd -W)"
nice -n 5 python hard.py "$@" && nice -n 5 python assemble.py hard --out="$HERE/cache/game_hard.pkl" && TRIAL=_hard nice -n 5 H:/blender/blender.exe --background --factory-startup --threads 2 --python rig.py -- tangents | grep TANG && nice -n 5 python hard_bake.py && python hard_viewtex.py
