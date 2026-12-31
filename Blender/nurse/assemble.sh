#!/bin/bash
# paint the three garments, then render the approval pictures.   bash assemble.sh [res] [paint|shots|all]
cd "$(dirname "$0")"; R=${1:-4096}; W=${2:-all}
if [ $W != shots ]; then for g in top trousers cardigan; do [ -f cache/$g.npz ] && nice -n 5 python cloth_tex.py $g --res=$R & done; wait; fi
if [ $W != paint ]; then
  python shot.py turn .93 1.95 f,q,l,b --light=studio --res=1100 --w=.5 --samples=48 &
  python shot.py hero .95 1.95 q --light=hero --res=1600 --w=.62 --samples=64 &
  python shot.py face 1.66 .42 f,q --light=studio --res=1000 --w=.8 --samples=64 &
  wait
fi
