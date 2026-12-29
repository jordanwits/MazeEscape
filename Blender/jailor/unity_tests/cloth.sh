#!/bin/bash
# cloth.sh <name> [end s] : live cloth on (filmed) and off (measured) side by side; the editor must be in play mode in _JailorTest
S=C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity; P=Assets/Prefabs/Enemies/Dungeon/Jailor/Jailor.prefab; N=$1; E=${2:-16.5}f; rm -rf $S/${N}_on $S/${N}_off
go() { for i in $(seq 1 40); do o=$(python $S/run.py $S/play6.cs "$@" PREFAB=$P ENDT=$E 2>&1 | grep '"result"\|error' | tail -1); echo "$o" | grep -q "started at" && return; sleep 1; done; echo "$o" | cut -c1-260; }
go OUTDIR=${N}_on ORIGINX=0f PLANT=${3:-true} CLOTH=true PICS=${4:-true} EVERY=2 LASTONE=false; go OUTDIR=${N}_off ORIGINX=60f PLANT=true CLOTH=false PICS=false EVERY=2 LASTONE=true
for i in $(seq 1 240); do [ -f $S/${N}_off/log.txt ] && [ -f $S/${N}_on/log.txt ] && break; sleep 1; done; python $S/tips.py ${N}_on ${N}_off; python $S/meshlog.py ${N}_on ${N}_off; [ "${4:-true}" = true ] && python $S/sheet.py ${N}_on 6 4 2.2 16.4
