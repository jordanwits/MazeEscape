#!/bin/bash
# quick look at the head: view_face.sh <tag> [lighting]
S="C:/Users/jorda/AppData/Local/Temp/claude/s/993413141030/scratchpad"; T=$1; LI=${2:-face}
python - "$S" "$T" "$LI" <<'PY'
import json,sys
S,T,LI=sys.argv[1:]; c="H:/Unity/Maze Escape/Blender/drifter/cache/"; h=1.548
json.dump(dict(out=S+"/r",samples=20,lights=LI,meshes=[dict(npz=c+"head_hi.npz",color=[.50,.38,.31],rough=.5),dict(npz=c+"eyes_tmp.npz",attr="col",rough=.06)],cams=[
 dict(name=T+"_f",loc=[0,-1.15,h+.01],at=[0,-.06,h],lens=95,res=[620,800]),dict(name=T+"_q",loc=[.62,-.95,h+.03],at=[0,-.06,h],lens=95,res=[620,800]),dict(name=T+"_s",loc=[1.12,-.12,h],at=[0,-.06,h],lens=95,res=[620,800])]),open(S+"/%s.json"%T,"w"))
PY
for v in f q s; do nice -n 10 /h/blender/blender.exe --background --factory-startup --threads 3 --python preview.py -- "$S/$T.json" ${T}_$v 2>&1 | grep -E "Error|Traceback" & done; wait
python "$S/sheet.py" "$S/r/$T.png" 800 "$S/r/${T}_f.png" "$S/r/${T}_q.png" "$S/r/${T}_s.png"
