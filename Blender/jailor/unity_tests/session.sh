#!/bin/bash
# session.sh : editor is in play mode from the Menu scene -> hosted Level01. Polls every second, no fixed waits.
S="C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity"
try() { for i in $(seq 1 60); do o=$(python "$S/run.py" "$@" 2>&1 | grep '"result"' | tail -1); echo "$o" | grep -q "$WANT" && { echo "$o" | cut -c1-200; return 0; }; sleep 1; done; echo "gave up: $o"; return 1; }
WANT=hosting try "$S/host1.cs" || exit 1; sleep 2; WANT="asked for" try "$S/host2.cs" || exit 1
