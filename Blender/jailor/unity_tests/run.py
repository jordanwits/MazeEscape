"""python run.py file.cs [KEY=VALUE ...]  sends a C# snippet to the Unity editor through the project's helper"""
import sys, subprocess, json
s = open(sys.argv[1], encoding="utf8").read()
for a in sys.argv[2:]: k, v = a.split("=", 1); s = s.replace(k, v)
sys.path.insert(0, "H:/Unity/Maze Escape"); r = subprocess.run([sys.executable, "H:/Unity/Maze Escape/unity_mcp.py", "call", "execute_code", json.dumps(dict(action="execute", code=s, safety_checks=False))], capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-1500:])
