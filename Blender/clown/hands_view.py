"""Scratch of the hands builder: pictures of one hand in its own frame (fingers up, back of the hand to the camera), several views in one render.

sheet(tag, items, h, res, lights): items = [(meshes, view, at)] with meshes = [(co, tris, colour or (n,3) array, rough)] in the hand frame, world metres.
views: b back, p palm, t thumb side, l little-finger side, i tips from above, w from the wrist, or (turn, tilt) degrees"""
import os, sys, json, subprocess
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); SH = HERE + "/cache/shots"
VIEW = dict(b=(0, 0), p=(180, 0), t=(-90, 0), l=(90, 0), i=(0, 78), j=(180, 70), w=(0, -70), bt=(-40, 12), bl=(40, 12), pt=(-140, 12), pl=(140, 12), k=(-25, 45))
def rz(a): a = np.radians(a); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
def rx(a): a = np.radians(a); return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

def sheet(tag, items, h=.34, res=(520, 720), lights="face", samples=20, cols=None, grid=0, dots=None):
    os.makedirs(SH, exist_ok=True); ms, cams = [], []
    for k, it in enumerate(items):
        meshes, view, at = it[:3]; hh = it[3] if len(it) > 3 else h; a, e = VIEW[view] if isinstance(view, str) else view; M = rx(e) @ rz(a); off = np.array((6. * k, 0, 0)); at = np.asarray(at, float)
        for j, (co, t, col, rough) in enumerate(meshes):
            f = "%s/%s_%d_%d.npz" % (SH, tag, k, j); d = dict(co=((co - at) @ M.T + off).astype(np.float32), tris=t.astype(np.int32)); m = dict(npz=f, rough=rough)
            if np.ndim(col) == 2: d["col"] = np.asarray(col, np.float32); m["attr"] = "col"
            else: m["color"] = list(col)
            np.savez(f, **d); ms.append(m)
        cams.append(dict(name="%s_%d" % (tag, k), at=off.tolist(), loc=(off + (0, -2., 0)).tolist(), ortho=hh * max(1, res[0] / res[1]), res=list(res)))
    jp = SH + "/%s.json" % tag; json.dump(dict(out=SH, samples=samples, lights=lights, meshes=ms, cams=cams), open(jp, "w"))
    for c in cams:
        if os.path.exists(SH + "/%s.png" % c["name"]): os.remove(SH + "/%s.png" % c["name"])
    r = subprocess.run(["H:/blender/blender.exe", "--background", "--factory-startup", "--threads", "3", "--python", HERE + "/preview.py", "--", jp], capture_output=True, text=True, errors="replace")
    im = []
    for c in cams:
        if not os.path.exists(SH + "/%s.png" % c["name"]): print("RENDER FAILED", r.stdout[-1500:], r.stderr[-1500:]); sys.exit(1)
        im.append(Image.open(SH + "/%s.png" % c["name"]).convert("RGB"))
    if grid or dots is not None:          # a grid in mm in the hand frame, points marked
        from PIL import ImageDraw
        for k, it in enumerate(items):
            view, at = it[1], np.asarray(it[2], float); hh = it[3] if len(it) > 3 else h; a, e = VIEW[view] if isinstance(view, str) else view; M = rx(e) @ rz(a); d = ImageDraw.Draw(im[k]); px = res[1] / hh if res[1] >= res[0] else res[1] / hh; P = lambda q: ((np.asarray(q) - at) @ M.T)[..., [0, 2]] * (px, -px) + (res[0] / 2, res[1] / 2)
            if grid:
                for v in range(-160, 340, grid):
                    c = (230, 120, 60) if v % (5 * grid) == 0 else (110, 90, 80); ax = 0 if abs(M[0, 0]) > .5 else 1; w = np.zeros(3); w[ax] = v / 1e3; q = P(w); d.line([(q[0], 0), (q[0], res[1])], fill=c); q = P((0, 0, v / 1e3)); d.line([(0, q[1]), (res[0], q[1])], fill=c)
                    if v % (5 * grid) == 0: d.text((P(w)[0] + 2, 2), str(v), fill=(255, 200, 120)); d.text((2, q[1] + 1), str(v), fill=(255, 200, 120))
            if dots is not None:
                for q in P(np.asarray(dots)): d.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], outline=(60, 255, 120), width=2)
    n = cols or len(im); rows = -(-len(im) // n); W = Image.new("RGB", (n * (res[0] + 4) - 4, rows * (res[1] + 4) - 4), (15, 15, 15))
    for i, p in enumerate(im): W.paste(p, ((i % n) * (res[0] + 4), (i // n) * (res[1] + 4)))
    o = HERE + "/renders/%s.png" % tag; W.save(o); print("SAVED", o)
    for k, it in enumerate(items):
        for j in range(len(it[0])): os.remove("%s/%s_%d_%d.npz" % (SH, tag, k, j))
