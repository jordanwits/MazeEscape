#!/bin/bash
# paint the four garments, then render the approval pictures.   bash assemble.sh [res] [paint|shots|all]
cd "$(dirname "$0")"; R=${1:-4096}; W=${2:-all}
if [ $W != shots ]; then
  for g in undershirt shirt; do [ -f cache/$g.npz ] && nice -n 5 python cloth_tex.py $g --res=$([ $g = undershirt ] && echo 1024 || echo $R) & done; wait
  for g in vest jeans; do [ -f cache/$g.npz ] && nice -n 5 python cloth_tex.py $g --res=$R & done; wait
fi
if [ $W != paint ]; then
  python shot.py turn .93 1.95 f,q,l,b --light=studio --res=1100 --w=.56 --samples=48 &
  python shot.py face 1.66 .46 f,q --light=studio --res=1000 --w=.85 --samples=64 &
  wait
  python shot.py hero .95 1.95 q --light=hero --res=1600 --w=.66 --samples=64
fi
