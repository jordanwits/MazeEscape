"""prefs.py save|restore : the test player shares the registry key of the real game (settings, achievements). save it before net.sh, restore it afterwards: every value as it was, new ones gone."""
import sys, os, json, base64, winreg, config
K, F = r"Software\Detour\Detour", config.SCRATCH + "/prefs.json"
def read():
    o = {}
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, K) as k:
        for i in range(winreg.QueryInfoKey(k)[1]):
            n, v, t = winreg.EnumValue(k, i); o[n] = [t, base64.b64encode(v).decode() if isinstance(v, bytes) else v, isinstance(v, bytes)]
    return o
if sys.argv[1] == "save":
    if os.path.exists(F): sys.exit("there is a saved copy that was not restored yet: " + F)
    json.dump(read(), open(F, "w")); print("saved", len(read()), "values")
else:
    old, now = json.load(open(F)), read(); n = [0, 0]
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, K, 0, winreg.KEY_ALL_ACCESS) as k:
        for a in now:
            if a not in old: winreg.DeleteValue(k, a); n[0] += 1; print("new, removed:", a)
        for a, (t, v, b) in old.items():
            if now.get(a) != [t, v, b]: winreg.SetValueEx(k, a, 0, t, base64.b64decode(v) if b else v); n[1] += 1; print("put back:", a)
    ok = read() == old; print("restored" if ok else "NOT THE SAME", n)
    if ok: os.replace(F, F + ".done")
