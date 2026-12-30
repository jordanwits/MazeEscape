"""python run.py snippet.cs [KEY=VALUE ...]          sends a C# snippet to the open Unity editor (unity_mcp.py, execute_code)
python run.py --print snippet.cs [KEY=VALUE ...]  only shows what would be sent

In a snippet __KEY__ is replaced by KEY=VALUE from the command line, else by the default from a line "//! KEY=value" at
its top. "//#include x.cs" puts another file of this folder in its place. __SCRATCH__ comes from config.py.
Snippets are bodies of a method: they end with "return ...". They are kept to C# 6, in case the editor's Roslyn is off.

The editor is shared with other sessions and the user. Order for every test:
  guard.cs says "all free" -> copyin.sh / build.cs -> play.cs -> film or session -> stop.cs -> git status
stop.cs only ends a play session that play.cs started."""
import json, os, re, subprocess, sys
import config

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    text = open(os.path.join(HERE, name), encoding="utf8").read()
    return re.sub(r"^//#include (\S+)[^\n]*$", lambda m: load(m.group(1)), text, flags=re.M)


def fill(name, given):
    text = load(os.path.basename(name))
    values = dict(re.findall(r"^//! (\w+)=(.*?)\s*$", text, flags=re.M))
    unknown = set(given) - set(values)
    if unknown:
        sys.exit("%s knows no %s; it has %s" % (name, ", ".join(sorted(unknown)), ", ".join(sorted(values)) or "no settings"))
    values.update(given, SCRATCH=config.SCRATCH)
    values = {k: v.replace("__SCRATCH__", config.SCRATCH) for k, v in values.items()}
    text = re.sub(r"^//! .*$", "", text, flags=re.M)
    text = re.sub(r"__([A-Z][A-Z0-9]*)__", lambda m: values[m.group(1)], text)
    return text


if __name__ == "__main__":
    args = sys.argv[1:]
    show = args[0] == "--print"
    args = args[show:]
    code = fill(args[0], dict(a.split("=", 1) for a in args[1:]))
    if show:
        print(code)
        sys.exit()
    os.makedirs(config.SCRATCH, exist_ok=True)
    call = json.dumps(dict(action="execute", code=code, safety_checks=False))
    done = subprocess.run([sys.executable, config.PROJECT + "/unity_mcp.py", "call", "execute_code", call], capture_output=True, text=True)
    print(done.stdout[-4000:], done.stderr[-1500:])
