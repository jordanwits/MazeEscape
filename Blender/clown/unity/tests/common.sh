# source this: S = scratch folder, ask <text the answer has to contain> <seconds> <snippet> [KEY=VALUE ...]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -W 2>/dev/null || pwd)"
ROOT="H:/Unity/Maze Escape"
S="$(python "$HERE/config.py" | tr -d '\r')"
[ -z "$S" ] && { echo "no scratch folder"; exit 1; }
ask() { # asks once a second until the editor gives the wanted answer
  local want="$1" tries="$2" all answer; shift 2
  for i in $(seq 1 "$tries"); do
    all=$(python "$HERE/run.py" "$@" 2>&1)
    answer=$(echo "$all" | grep '"result"' | tail -1)
    echo "$answer" | grep -q "$want" && { echo "$answer" | cut -c1-400; return 0; }
    echo "$all" | grep -q "error CS\|knows no" && break
    sleep 1
  done
  echo "gave up waiting for \"$want\"; the last answer was:"; echo "$all" | grep -i 'result"\|error\|knows no' | cut -c1-600 | tail -5
  return 1
}
free() { ask 'all free' 20 guard.cs > /dev/null || { echo "The editor is not free:"; python "$HERE/run.py" guard.cs | grep '"result"'; exit 1; }; }
