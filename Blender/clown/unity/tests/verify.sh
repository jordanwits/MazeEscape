#!/bin/bash
# verify.sh [git revision] : the prefab as it is now against the one in git (default HEAD). Reads only.
. "$(dirname "$0")/common.sh"
git -C "$ROOT" show "${1:-HEAD}:Assets/Prefabs/Enemies/Carnival/Clown/Clown.prefab" > "$S/before.prefab" || exit 1
rm -f "$S/verify.txt"
ask verified 30 verify.cs BEFORE="$S/before.prefab" && cat "$S/verify.txt"
