#!/bin/bash
# quick look at the hand: view_hand.sh <tag> [lighting]
S="C:/Users/jorda/AppData/Local/Temp/claude/s/993413141030/scratchpad"; T=$1; LI=${2:-face}
python - "$S" "$T" "$LI" <<'PY'
import json,sys
S,T,LI=sys.argv[1:]; c="H:/Unity/Maze Escape/Blender/drifter/cache/"; at=[.405,-.098,.800]
json.dump(dict(out=S+"/r",samples=20,lights=LI,meshes=[dict(npz=c+"hand_hi.npz",color=[.50,.38,.31],rough=.5)],cams=[
 dict(name=T+"_b",loc=[at[0]+.62,at[1]-.42,at[2]+.22],at=at,lens=110,res=[620,800]),dict(name=T+"_p",loc=[at[0]-.62,at[1]+.2,at[2]+.05],at=at,lens=110,res=[620,800]),dict(name=T+"_t",loc=[at[0]+.05,at[1]-.74,at[2]+.05],at=at,lens=110,res=[620,800])]),open(S+"/%s.json"%T,"w"))
PY
for v in b p t; do nice -n 10 /h/blender/blender.exe --background --factory-startup --threads 3 --python preview.py -- "$S/$T.json" ${T}_$v 2>&1 | grep -E "Error|Traceback" & done; wait
python "$S/sheet.py" "$S/r/$T.png" 800 "$S/r/${T}_b.png" "$S/r/${T}_p.png" "$S/r/${T}_t.png"
