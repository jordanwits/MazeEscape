#!/bin/bash
# the head from start to finish: mesh, check, tangents, textures, and a folder with maps named as view.py wants them.   bash head_all.sh [mesh|bake]
cd "$(dirname "$0")"; W="$(pwd -W 2>/dev/null || pwd)"; T="C:/Users/jorda/AppData/Local/Temp/claude/s/595746591596/scratchpad/head_tex"; mkdir -p "$T"
if [ "$1" != bake ]; then nice -n 5 python head.py || exit 1; nice -n 5 python assemble.py head --out="$W/cache/game_head.pkl"; TRIAL=_head nice -n 5 /h/blender/blender.exe --background --factory-startup --threads 2 --python rig.py -- tangents 2>&1 | grep -E "TANG|Error|Trace"; fi
if [ "$1" != mesh ]; then nice -n 5 python head_bake.py || exit 1; for k in BaseColor Normal MetallicOcclusionSmoothness; do for m in Skin Hair; do cp "../../textures/nurse/game/part/head_${m}_$k.png" "$T/Nurse_${m}_$k.png"; done; done; fi
