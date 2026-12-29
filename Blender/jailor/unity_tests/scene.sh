#!/bin/bash
# scene.sh <outdir> <full|flash|carryflash> [light] [video true/false] [save every n-th frame]
S="C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity"; rm -rf "$S/$1"; b=$(date +%s)
for i in $(seq 1 60); do o=$(python "$S/run.py" "$S/host4.cs" OUTDIR=$1 MODE=$2 LIGHT=${3:-5} VIDEO=${4:-true} STEP=${5:-3} PLANT=${6:-true} START=${7:-near} WIDE=${8:-854} 2>&1 | grep '"result"' | tail -1); echo "$o" | grep -q started && break; sleep 1; done; echo "$o" | cut -c1-200
for i in $(seq 1 200); do [ -f "$S/$1/log.txt" ] && break; sleep 1; done; cat "$S/$1/log.txt"; echo "took $(( $(date +%s)-b )) s"
