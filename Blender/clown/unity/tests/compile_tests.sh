#!/bin/bash
# compile_tests.sh : checks all snippets and ClownNetTest.cs against the drafts, without Unity (runs ../compile.sh first).
. "$(dirname "$0")/common.sh"
export OUT="${OUT:-$S/compile}" DOTNET_PROCESSOR_COUNT=3; mkdir -p "$OUT/snippets"; rm -f "$OUT"/snippets/*.cs
bash "$HERE/../compile.sh" || exit 1
DATA="H:/Unity/6000.4.1f1/Editor/Data"; RESULT=0; cd "$ROOT" || exit 1
check() { # <name> <response file to take references from> <C# version> <sources>
  local name=$1 from=$2 version=$3; shift 3
  { grep -v -e '\.cs"' -e '^-out:' -e '^-langversion' -e '^-a' -e '^-r:.*/Assembly-CSharp\.dll"' "$from"; echo "-langversion:$version"; echo "-out:\"$OUT/$name.dll\""; echo "-r:\"$OUT/Assembly-CSharp.dll\""; [ "$name" = snippets ] && echo "-r:\"$OUT/Assembly-CSharp-Editor.dll\""; for f in "$@"; do echo "\"$f\""; done; } > "$OUT/$name.rsp"
  "$DATA/NetCoreRuntime/dotnet.exe" exec "$DATA/DotNetSdkRoslyn/csc.dll" -noconfig "@$OUT/$name.rsp" 2>&1 | tr -d '\r' | grep 'error' | sort -u | sed -E 's#^.*[/\\]([^/\\]+\.cs\()#\1#' > "$OUT/$name.errors"
  if [ -s "$OUT/$name.errors" ]; then cat "$OUT/$name.errors"; echo "$name: FAILED"; RESULT=1; else echo "$name: OK, $# files"; fi
}
for f in "$HERE"/*.cs; do n=$(basename "$f" .cs); case $n in *.inc|ClownNetTest) continue ;; esac
  # what execute_code wraps around a snippet
  { echo 'using System; using System.Collections.Generic; using System.Linq; using System.Reflection; using UnityEngine; using UnityEditor;'; echo "namespace Snippet_$n { public static class MCPDynamicCode { public static object Execute() {"; echo "#line 1 \"$n.cs\""; python "$HERE/run.py" --print $n.cs || echo "#error $n.cs has an unknown setting"; echo '} } }'; } | tr -d '\r' > "$OUT/snippets/$n.cs"; done
check snippets "$OUT/Assembly-CSharp-Editor.rsp" 6 "$OUT"/snippets/*.cs
check ClownNetTest "$OUT/Assembly-CSharp.rsp" 9 "$HERE/ClownNetTest.cs"
exit $RESULT
