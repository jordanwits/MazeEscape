#!/bin/bash
# checks.sh [mesh.pkl]   every check of the finished mesh, a few at a time; the full output of each goes to cache/checks/
cd "$(dirname "$0")"; export DRIFTER_PKL="${1:-$(pwd -W)/cache/game.pkl}" OMP_NUM_THREADS=2; O=cache/checks; mkdir -p $O; T0=$SECONDS
run() { local n=$1 t=$SECONDS; shift; nice -n 5 "$@" > $O/$n.txt 2>&1; local e=$?; printf '%-12s %s %3ds  %s\n' "$n" "$([ $e = 0 ] && echo ran || echo FAILED)" $((SECONDS-t)) "$(tail -n ${TAIL:-1} $O/$n.txt | cut -c1-330)"; }
run mouth python check_mouth.py & run teeth python cache/teeth_test.py & run gaps python cache/teeth_gaps.py & run cuffs python check_cuffs.py & wait
run folds python check_folds.py quiet & run cracks python cache/cracks.py "$DRIFTER_PKL" & run holes python cache/holes.py "$DRIFTER_PKL" .85 1.15 & wait
run poke_idle python check_poke.py idle & run poke_crouch python check_poke.py crouch & run poke_run python check_poke.py run & wait
run poke_swing python check_poke.py swing & run poke_flash python check_poke.py flash & run seen python cache/seen.py & wait
echo "all checks $((SECONDS-T0))s"
