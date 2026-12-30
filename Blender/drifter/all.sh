#!/bin/bash
# everything after the sculpt: mesh and weights, how the clothes follow the body, tangents, 4096 textures, rigged .blend and .fbx, checks
cd "$(dirname "$0")"; V=$(python -c "import view; print(view.level())"); T0=$SECONDS; B="H:/Unity/Maze Escape/Blender"; X="$B/textures/drifter"; BL="nice -n $V /h/blender/blender.exe --background --factory-startup --threads 2"
if [ "$1" != keep ]; then nice -n $V python game.py > cache/game.log 2>&1 || { echo "game.py failed"; tail -3 cache/game.log; exit 1; }; fi; echo "mesh $((SECONDS-T0))s"
if [ "$1" != keep ]; then nice -n $V python drape_fix.py > cache/drape.log 2>&1 || { echo "drape_fix.py failed"; tail -3 cache/drape.log; exit 1; }; fi; echo "clothes follow the body $((SECONDS-T0))s"
$BL --python rig.py -- tangents 2>&1 | grep -E "TANG|Error"
bash textures.sh 4096 "$X"
$BL --python rig.py -- save "$B/Drifter.blend" "$B/export/drifter/Drifter.fbx" "$X" 2>&1 | grep -E "SAVED|Error|Traceback"
$BL --python check_export.py -- "$B/export/drifter/Drifter.fbx" "$B/Drifter.blend" 2>&1 | grep -E "CHECK|Error|Traceback"
$BL --python check_fit.py -- "$B/export/drifter/Drifter.fbx" "$B/Drifter.blend" 2>&1 | grep -E "CHECK|Error|Traceback"
echo "all done $((SECONDS-T0))s"
