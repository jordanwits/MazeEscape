#!/bin/bash
# close-ups of the mouth in every shape: head_mouths.sh tag "mix mix ..." [view options]
cd "$(dirname "$0")"; W="$(pwd -W)"; R="C:/Users/jorda/AppData/Local/Temp/claude/s/595746591596/scratchpad"; t=$1; m=$2; shift 2; L=""
for k in $m; do n=${t}_$(echo $k | tr -d '=.,'); nice -n 5 python view.py $n 1.657 .092 ${VIEWS:-f,q} --y=-.14 --dist=1.6 --pkl="$W/cache/${PKL:-game_head}.pkl" --tex="$R/head_tex" --res=460 --w=1 --samples=16 --mouth=$k "$@" 2>&1 | grep -E "Error|Trace"; L="$L $R/r/$n.png"; done; python - "$R/r/$t.png" $L <<'P'
import sys, cv2, numpy as np
I=[cv2.imread(f) for f in sys.argv[2:]]; I=[i for i in I if i is not None]; h=max(i.shape[0] for i in I); w=max(i.shape[1] for i in I); I=[cv2.copyMakeBorder(i,0,h-i.shape[0],0,w-i.shape[1],cv2.BORDER_CONSTANT) for i in I]; c=2; I+=[I[0]*0]*(-len(I)%c); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(I[k:k+c]) for k in range(0,len(I),c)]))
P
