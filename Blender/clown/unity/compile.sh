#!/bin/bash
# Compiles the project's scripts with the drafts in place of the live files of the same name.
# Nothing in the project is written; the result goes to a temp folder.
#
#   bash "H:/Unity/Maze Escape/Blender/clown/unity/compile.sh"            game scripts, then editor scripts
#   bash ".../compile.sh" runtime                                         game scripts only
#
# Drafts:  unity/runtime/*.cs -> Assembly-CSharp
#          unity/editor/*.cs  -> Assembly-CSharp-Editor (skipped when there are none)
# Options (environment):
#   OUT=<folder>      keep the dlls and logs there (default: a temp folder that is removed again)
#   RUNTIME=<folder>  take the game drafts from there instead of unity/runtime
#   WARN=1            also show warnings in the drafts
# Exit code: 0 = both compile, 1 = errors.
#
# Defines, references and analyzers come from the response files Unity itself used last
# (Library/Bee/artifacts/*E.dag/Assembly-CSharp*.rsp); the project has no .csproj.
# The Netcode post-processor (RPC code) does not run here, so this proves types and names, not RPCs.

ROOT="H:/Unity/Maze Escape"
DATA="H:/Unity/6000.4.1f1/Editor/Data"
HERE="$ROOT/Blender/clown/unity"
RUNTIME="${RUNTIME:-$HERE/runtime}"
if [ -z "$OUT" ]; then
  OUT="$(cygpath -m "${TEMP:-/tmp}")/clown_compile_$$"
  trap 'rm -rf "$OUT"' EXIT
fi
export DOTNET_PROCESSOR_COUNT=3 DOTNET_gcServer=0

mkdir -p "$OUT" || exit 1
cd "$ROOT" || exit 1

# $1 assembly name   $2 draft folder   $3 live scripts: "game" or "editor"
build() {
  local name="$1" drafts="$2" kind="$3" rsp list
  rsp=$(ls -t Library/Bee/artifacts/*E.dag/"$name".rsp 2>/dev/null | head -1)
  [ -z "$rsp" ] && { echo "$name: no response file in Library/Bee"; return 1; }
  list="$OUT/$name.rsp"

  # Everything but sources and outputs. References to Unity's half-built .ref.dll files are
  # pointed at Library/ScriptAssemblies, and the game assembly at the one built just now.
  grep -v -e '\.cs"' -e '^-out:' -e '^-refout:' -e '^/debug' -e '^/deterministic' "$rsp" | tr -d '\r' |
    sed -E 's#^-r:"Library/Bee/artifacts/[^/]+/(.+)\.ref\.dll"#-r:"Library/ScriptAssemblies/\1.dll"#' |
    sed "s#^-r:\"Library/ScriptAssemblies/Assembly-CSharp\.dll\"#-r:\"$OUT/Assembly-CSharp.dll\"#" > "$list"
  echo "-out:\"$OUT/$name.dll\"" >> "$list"

  if [ "$kind" = game ]; then
    find Assets -name '*.cs' -not -path '*/Editor/*'
  else
    find Assets -name '*.cs' -path '*/Editor/*'
  fi | grep -v '/_Tmp' | awk -v d="$drafts" '
      BEGIN { while (("ls \"" d "\" 2>/dev/null" | getline f) > 0) if (f ~ /\.cs$/) mine[f] = 1 }
      { n = split($0, p, "/"); if (p[n] in mine) next; print "\"" $0 "\"" }
      END { for (f in mine) print "\"" d "/" f "\"" }' >> "$list"

  "$DATA/NetCoreRuntime/dotnet.exe" exec "$DATA/DotNetSdkRoslyn/csc.dll" -noconfig "@$list" > "$OUT/$name.log" 2>&1
  local code=$?

  local pattern='error CS'
  [ -n "$WARN" ] && pattern='(error|warning) CS'
  tr -d '\r' < "$OUT/$name.log" | tr '\\' '/' | sort -u > "$OUT/$name.sorted"
  grep -E "$pattern" "$OUT/$name.sorted" | grep -F "$drafts/" | sed -E 's#^.*/([^/]+\.cs\()#\1#'
  grep 'error CS' "$OUT/$name.sorted" | grep -vF "$drafts/" | sed 's#^#(not a draft) #'
  if [ $code -eq 0 ] && [ -f "$OUT/$name.dll" ]; then
    echo "$name: OK, $(ls "$drafts"/*.cs 2>/dev/null | wc -l) drafts, $(grep -c '\.cs"' "$list") files"
  else
    grep -q 'error CS' "$OUT/$name.sorted" || head -20 "$OUT/$name.log"
    echo "$name: FAILED, $(grep -c 'error CS' "$OUT/$name.sorted") errors"
    return 1
  fi
}

SECONDS=0
build Assembly-CSharp "$RUNTIME" game
result=$?
if [ $result -eq 0 ] && [ "$1" != runtime ] && ls "$HERE"/editor/*.cs >/dev/null 2>&1; then
  build Assembly-CSharp-Editor "$HERE/editor" editor
  result=$?
fi
echo "took $SECONDS s"
exit $result
