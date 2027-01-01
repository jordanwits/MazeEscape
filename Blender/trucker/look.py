"""Quick clay look at any set of meshes.  look.py tag z_centre height views mesh[:r,g,b[:rough]] ...
views: comma list of f b l r q (front 3/4) k (back 3/4), optionally with @lights, e.g. f@rake"""
import sys, json, subprocess, os, math
S = "C:/Users/jorda/AppData/Local/Temp/claude/s/285626338292/scratchpad"; HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
def look(tag, z, hgt, views, meshes, x=0.0, y=-0.01, w=None, res=800, samples=18, extra=None):
    A = dict(f=0, q=35, r=-90, l=90, b=180, k=145, p=-35, o=-145); dist = 6.0; lens = 36 * dist / hgt; w = w or 0.62; cams = []; ms = []
    for v in views.split(","):
        n, _, li = v.partition("@"); a = math.radians(A[n[0]]); el = 0.10 if len(n) == 1 else float(n[1:]) / 100
        cams.append(dict(name=tag + "_" + n, loc=[x + dist * math.sin(a) * math.cos(el), y - dist * math.cos(a) * math.cos(el), z + dist * math.sin(el)], at=[x, y, z], lens=lens, res=[int(res * w), res], lights=li or "body"))
    for m in meshes:
        p = m.split(":"); p = [p[0] + ":" + p[1]] + p[2:] if len(p) > 1 and len(p[0]) == 1 else p; c = p[1] if len(p) > 1 and p[1] else "0.42,0.37,0.34"; d = dict(npz=p[0] if ":" in p[0] else HERE + "/cache/" + p[0] + ".npz", rough=float(p[2]) if len(p) > 2 else 0.75)
        if c[0].isalpha(): d["attr"] = c
        else: d["color"] = [float(q) for q in c.split(",")]
        if len(p) > 3: d["wire"] = float(p[3])
        ms.append(d)
    os.makedirs(S + "/r", exist_ok=True); json.dump(dict(out=S + "/r", samples=samples, meshes=ms, cams=cams), open(S + "/%s.json" % tag, "w"))
    n = len(cams); th = 2 if n > 3 else (3 if n > 1 else 5); run = []
    for i in range(0, n, 3 if n > 3 else n):
        run = [subprocess.Popen(["nice", "-n", "10", "H:/blender/blender.exe", "--background", "--factory-startup", "--threads", str(th), "--python", HERE + "/preview.py", "--", S + "/%s.json" % tag, c["name"]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for c in cams[i:i + 3 if n > 3 else n]]
        for r in run:
            o = r.communicate()[0]
            for l in o.splitlines():
                if "Error" in l or "Traceback" in l: print(l)
    subprocess.run([sys.executable, HERE + "/tools/sheet.py", S + "/r/%s.png" % tag, str(res)] + [S + "/r/%s.png" % c["name"] for c in cams])
if __name__ == "__main__":
    a = sys.argv[1:]; kw = {}
    while a and a[-1].startswith("--"): k, v = a.pop()[2:].split("="); kw[k] = int(v) if k in ("res", "samples") else float(v)
    look(a[0], float(a[1]), float(a[2]), a[3], a[4:], **kw)
