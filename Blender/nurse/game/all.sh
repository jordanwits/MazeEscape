#!/bin/bash
# all.sh   joins the parts and maps, writes Blender/Nurse.blend and Blender/export/nurse/Nurse.fbx and checks them. The builders run before: head.py, hands_game.py, garments.py, hard.py, hair_game.py; the grips after: holds.py
cd "$(dirname "$0")"; B="H:/Unity/Maze Escape/Blender"; X="$B/textures/nurse/game"; BL="nice -n 5 /h/blender/blender.exe --background --factory-startup --threads 3"
nice -n 5 python assemble.py || exit 1; [ "$1" = nomaps ] || nice -n 5 python atlas.py
$BL --python rig.py -- save "$B/Nurse.blend" "$B/export/nurse/Nurse.fbx" "$X" 2>&1 | grep -E "SAVED|Error|Traceback"
$BL --python check_export.py -- "$B/export/nurse/Nurse.fbx" "$B/Nurse.blend" 2>&1 | grep -E "CHECK|Error|Traceback"
