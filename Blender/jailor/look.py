"""Clay pictures of working meshes in one call.

python look.py <tag> <meshes> [--at=x,y,z] [--h=3.0] [--views=f,q,s,b] [--res=620,860] [--lights=body] [--persp=mm] [--samples=24]
meshes: name[:r,g,b[:rough]] of cache/<name>.npz, or a path; '@attr' after the name colours it by that array (cage@col)
views: f front, q 35 deg, s his left side, r his right side, b back, k back quarter, or a number of degrees; add ^20 to look down from 20 deg
writes renders/<tag>.png (a strip of the views)"""
import os, sys, json, subprocess, math
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ANG = dict(f=0, q=35, s=90, r=-90, b=180, k=145, p=-35, o=-145)

def run(tag, meshes, at=(0, 0, 1.4), h=3.0, views="f,q,s,b", res=(620, 860), lights="body", persp=None, samples=24, out=None, world=None):
    ms = []
    for m in meshes:
        if isinstance(m, dict): ms.append(m); continue
        q = m.split(":"); n, _, a = q[0].partition("@"); d = dict(npz=n if n.endswith(".npz") else HERE + "/cache/%s.npz" % n)
        if len(q) > 1 and q[1]: d["color"] = [float(v) for v in q[1].split(",")]
        if len(q) > 2: d["rough"] = float(q[2])
        if a: d["attr"] = a
        ms.append(d)
    cams = []; dist = h * 2.6 if not persp else h / (24.0 / persp)
    for i, v in enumerate(views.split(",")):
        v, _, e = v.partition("^"); a = math.radians(ANG[v] if v in ANG else float(v)); e = math.radians(float(e or 0)); D = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        c = dict(name="%s_%d" % (tag, i), at=list(at), loc=list(np.array(at) + D * dist), res=list(res)); c.update(dict(lens=persp) if persp else dict(ortho=h)); cams.append(c)
    tmp = HERE + "/cache/shots"; os.makedirs(tmp, exist_ok=True); job = dict(out=tmp, samples=samples, lights=lights, meshes=ms, cams=cams)
    if world: job["world"] = world
    jp = tmp + "/%s.json" % tag; json.dump(job, open(jp, "w"))
    for c in cams:
        if os.path.exists(tmp + "/%s.png" % c["name"]): os.remove(tmp + "/%s.png" % c["name"])
    r = subprocess.run(["H:/blender/blender.exe", "--background", "--factory-startup", "--threads", "4", "--python", HERE + "/preview.py", "--", jp], capture_output=True, text=True, errors="replace")
    miss = [c["name"] for c in cams if not os.path.exists(tmp + "/%s.png" % c["name"])]
    if miss: print("RENDER FAILED", miss, "\n", r.stdout[-1500:], r.stderr[-1500:]); sys.exit(1)
    im = [Image.open(tmp + "/%s.png" % c["name"]).convert("RGB") for c in cams]; W = Image.new("RGB", (sum(i.width for i in im) + 4 * (len(im) - 1), im[0].height), (15, 15, 15)); x = 0
    for i in im: W.paste(i, (x, 0)); x += i.width + 4
    out = out or HERE + "/renders/%s.png" % tag; W.save(out); print("SAVED", out)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; o = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--")); k = {}
    if "at" in o: k["at"] = [float(v) for v in o["at"].split(",")]
    if "h" in o: k["h"] = float(o["h"])
    if "views" in o: k["views"] = o["views"]
    if "res" in o: k["res"] = [int(v) for v in o["res"].split(",")]
    if "lights" in o: k["lights"] = o["lights"]
    if "persp" in o: k["persp"] = float(o["persp"])
    if "samples" in o: k["samples"] = int(o["samples"])
    run(a[0], a[1:], **k)
