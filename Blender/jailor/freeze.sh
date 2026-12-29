#!/bin/bash
# A frozen copy of everything the build reads, so that sculptors and animators can keep saving while it runs.  bash freeze.sh <folder>/jailor
# Then:  cd <folder>/jailor && bash all.sh ...
set -e; cd "$(dirname "$0")"; D=$1; [ -n "$D" ] && [ "$(basename "$D")" = jailor ] || { echo "target folder must be called jailor"; exit 1; }
mkdir -p "$D/cache/clips" "$D/renders"; cp -u -p *.py *.sh *.md "$D/"; cp -r -u -p kit "$D/"
for f in cache/*; do b=$(basename "$f"); case "$b" in a_*|shots|bk_*|hang|hang_*|clips|export.*|game.pkl|tangents.*|robesim_mesh.npz) ;; *) [ -f "$f" ] && cp -u -p "$f" "$D/cache/";; esac; done
cp -p cache/clips/*.npz "$D/cache/clips/"
cd "$D"; python - <<'PY'
import glob, numpy as np
bad = []
for f in glob.glob("cache/*.npz") + glob.glob("cache/clips/*.npz"):
    try:
        d = np.load(f, allow_pickle=True)
        for k in d.files: d[k]
    except Exception as e: bad.append((f, repr(e)[:80]))
print("frozen;", "all files readable" if not bad else "BROKEN, copied in the middle of a save: %s" % bad)
PY
