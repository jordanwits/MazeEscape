#!/bin/bash
# textures.sh <resolution> <out folder> [cloth|skin]   bakes the buffers in parallel pieces, then paints
cd "$(dirname "$0")"; V=$(python -c "import view; print(view.level())"); R=$1; O=$2; W=${3:-both}; B=${4:-bake}; export OMP_NUM_THREADS=3; N="nice -n $V python bake.py"; if [ $B = paint ]; then N=true; fi; L=cache/log_$R; mkdir -p $L; T0=$SECONDS
if [ $W != skin ]; then $N cloth $R init > $L/i1 2>&1; fi; if [ $W != cloth ]; then $N skin $R init > $L/i2 2>&1; fi
if [ $W != skin ]; then $N cloth $R jacket > $L/c1 2>&1 & $N cloth $R jeans > $L/c2 2>&1 & $N cloth $R hoodie hood collar rest > $L/c3 2>&1 & wait; echo "cloth buffers $((SECONDS-T0))s"; fi
if [ $W != cloth ]; then $N skin $R head eyes mouth > $L/s1 2>&1 & $N skin $R hand_l > $L/s2 2>&1 & $N skin $R hand_r > $L/s3 2>&1 & wait; echo "skin buffers $((SECONDS-T0))s"; fi
P="nice -n $V python paint.py"
if [ $W != skin ]; then $P cloth $R "$O" init > $L/p0 2>&1; $P cloth $R "$O" jacket collar > $L/p1 2>&1 & $P cloth $R "$O" sleeve hoodie hood hat > $L/p2 2>&1 & $P cloth $R "$O" jeans boot sole lining lining_g lining_d hood_in button string lace fray > $L/p3 2>&1 & wait; $P cloth $R "$O" finish > $L/p4 2>&1; echo "cloth painted $((SECONDS-T0))s"; fi
if [ $W != cloth ]; then $P skin $R "$O" init > $L/q0 2>&1; $P skin $R "$O" head eye_l eye_r tooth gum tongue > $L/q1 2>&1 & $P skin $R "$O" hand_l > $L/q2 2>&1 & $P skin $R "$O" hand_r > $L/q3 2>&1 & wait; $P skin $R "$O" finish > $L/q4 2>&1; fi; echo "painted $((SECONDS-T0))s"
bad=$(grep -l "Error" $L/* 2>/dev/null); for f in $bad; do echo "== $f"; tail -n 3 "$f" | cut -c1-300; done; [ -z "$bad" ] || { echo "TEXTURES FAILED"; exit 1; }
