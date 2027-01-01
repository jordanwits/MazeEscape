#!/bin/bash
# paint the four garments, then render the approval pictures.   bash assemble.sh [res] [paint|shots|all]
cd "$(dirname "$0")"; R=${1:-4096}; W=${2:-all}
if [ $W != shots ]; then
  for g in jacket trousers; do [ -f cache/$g.npz ] && nice -n 5 python cloth_tex.py $g --res=$R & done; wait
  for g in shirt tie; do [ -f cache/$g.npz ] && nice -n 5 python cloth_tex.py $g --res=$([ $g = tie ] && echo $((R / 2)) || echo $R) & done; wait
fi
if [ $W != paint ]; then
  python shot.py turn .95 1.98 f,q,l,b --light=studio --res=1100 --w=.56 --samples=48 &
  python shot.py face 1.66 .46 f,q,p --light=studio --res=1000 --w=.8 --samples=48 &
  wait
  python shot.py hero .95 1.98 q --light=hero --res=1600 --w=.66 --samples=64
fi
