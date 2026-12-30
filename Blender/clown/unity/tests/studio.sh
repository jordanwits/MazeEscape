#!/bin/bash
# studio.sh <lineup|film1|grow> <outdir> [KEY=VALUE ...] : one of the tests in the empty scene, from start to stop.
# The prefab made by build.cs without REAL=true: PREFAB=Assets/Characters/Clown/ClownTest.prefab
. "$(dirname "$0")/common.sh"; T=${1:?test}; N=${2:?name of the output folder}; shift 2; free; rm -rf "${S:?}/$N"
ask 'asked\|ours is running' 20 play.cs || exit 1
ask started 60 $T.cs OUTDIR=$N "$@" || { python "$HERE/run.py" stop.cs > /dev/null; exit 1; }
for i in $(seq 1 600); do [ -f "$S/$N/log.txt" ] && break; sleep 1; done
python "$HERE/run.py" stop.cs | grep '"result"'; cat "$S/$N/log.txt"; [ -f "$S/$N/frames.csv" ] && python "$HERE/slide.py" $N; echo "pictures in $S/$N"
