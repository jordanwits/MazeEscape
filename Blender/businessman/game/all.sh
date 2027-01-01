#!/bin/bash
# all.sh   joins the parts and maps, writes Blender/Businessman.blend and Blender/export/businessman/Businessman.fbx and checks them. The builders run before: head.py, hair_game.py, hands_game.py, garments.py, hard.py; the grips after: holds.py
cd "$(dirname "$0")"; B="H:/Unity/Maze Escape/Blender"; X="$B/textures/businessman/game"; BL="nice -n 5 /h/blender/blender.exe --background --factory-startup --threads 3"
nice -n 5 python assemble.py || exit 1; [ "$1" = nomaps ] || nice -n 5 python atlas.py
$BL --python rig.py -- save "$B/Businessman.blend" "$B/export/businessman/Businessman.fbx" "$X" 2>&1 | grep -E "SAVED|Error|Traceback"
$BL --python check_export.py -- "$B/export/businessman/Businessman.fbx" "$B/Businessman.blend" 2>&1 | grep -E "CHECK|Error|Traceback"
