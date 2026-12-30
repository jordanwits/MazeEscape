#!/bin/bash
# scene.sh <outdir> [KEY=VALUE ...] : films and logs one run in the hosted Level02 (session.sh first), settings see host4.cs
. "$(dirname "$0")/common.sh"; N=${1:?name of the output folder}; shift; rm -rf "${S:?}/$N"; b=$(date +%s)
ask started 90 host4.cs OUTDIR=$N "$@" || exit 1
for i in $(seq 1 600); do [ -f "$S/$N/log.txt" ] && break; sleep 1; done
cat "$S/$N/log.txt"; python "$HERE/slide.py" $N; echo "took $(( $(date +%s)-b )) s, pictures in $S/$N"
