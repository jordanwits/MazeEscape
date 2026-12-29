#!/bin/bash
# host.sh <outdir> : editor must already be in play mode from the Menu scene
S="C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity"; rm -rf "$S/$1"
try() { for i in $(seq 1 20); do o=$(python "$S/run.py" "$@" 2>&1 | grep '"result"' | tail -1); echo "$o" | cut -c1-300; echo "$o" | grep -q "$WANT" && return 0; sleep 4; done; return 1; }
WANT=hosting try "$S/host1.cs" || exit 1; sleep 5; WANT="asked for" try "$S/host2.cs" || exit 1; sleep 12; WANT=started try "$S/host3.cs" OUTDIR=$1 LIGHT=${2:-5} || exit 1
for i in $(seq 1 100); do [ -f "$S/$1/log.txt" ] && break; sleep 5; done; ls "$S/$1" | wc -l; cat "$S/$1/log.txt"
