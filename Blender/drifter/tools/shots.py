"""several textured close-ups on one sheet.  shots.py sheet.png [--tex=dir --samples=40 --res=900 --cols=4 --n=3 --light=] "pose z height view [x=.. y=.. w=.. dist=.. prop=.. mouth=..]" ...   (views as in view.py: f q r l b k p o, plus how far up the camera is, e.g. q-35)"""
import sys, os, json; sys.path.insert(0, "."); from view import run, cams, S, HERE
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
O = dict(tex=S + "/tex1k", samples="40", res="900", cols="4", n="3", light="", th="2"); O.update(a[2:].split("=", 1) for a in sys.argv[2:] if a[:2] == "--"); L = [a.split() for a in sys.argv[2:] if a[:2] != "--"]; tag = os.path.basename(sys.argv[1])[:-4]
def one(q):
    i, (pose, z, h, v, *k) = q; k = dict(a.split("=", 1) for a in k); prop = k.pop("prop", None); mo = k.pop("mouth", None); nm = "%s_%d" % (tag, i); k = {a: float(b) for a, b in k.items()}; w = k.pop("w", 1.0); C = cams(nm, float(z), float(h), v, w=w, res=int(O["res"]), dist=k.pop("dist", 2.4 if float(h) < .9 else 7), **k); f = S + "/r/%s.png" % C[0]["name"]; os.path.exists(f) and os.remove(f)
    j = dict(out=S + "/r", tex=O["tex"], pose=pose, samples=int(O["samples"]), clay=0, denoise=1, cyc=1, noise=.02, prop=prop, cams=C)
    if O["light"]: j["light"] = O["light"]
    if mo: j["mouth"] = mo
    run(j, S + "/%s.json" % nm, threads=int(O["th"])); return f if os.path.exists(f) else None
with ThreadPoolExecutor(int(O["n"])) as ex: F = list(ex.map(one, enumerate(L)))
im = [Image.open(f).convert("RGB") for f in F if f]; H = max(q.height for q in im); c = int(O["cols"]); rows = [im[i:i + c] for i in range(0, len(im), c)]; W = max(sum(q.width + 4 for q in r) for r in rows); g = Image.new("RGB", (W, (H + 4) * len(rows)))
for y, r in enumerate(rows):
    x = 0
    for q in r: g.paste(q, (x, y * (H + 4))); x += q.width + 4
g.save(sys.argv[1]); print(g.size, [f is not None for f in F])
