"""Quick look at the posed mesh without Blender: a picture in seconds, from the processor alone.
quick.py tag pose[,pose...] views z height [--w=.8 --x= --y= --res=600 --pkl= --tex=dir --col=1 --bare=1]   -> $S/r/tag.png. A pose may be a:b:0.5, half way from a to b. --col=1 every garment in its own colour, --only=jeans+hoodie nothing else, --bare=1 without the correction shapes"""
import sys, os, pickle, math
import numpy as np
from tailor import kit
import poses
from view import S, A
from PIL import Image, ImageDraw
COL = dict(jacket=(.62, .46, .26), collar=(.42, .22, .12), hoodie=(.25, .60, .70), hood=(.18, .46, .62), jeans=(.22, .27, .66), hand=(.75, .50, .40), head=(.75, .50, .40), strings=(.8, .8, .7), buttons=(.8, .8, .3), boot=(.4, .3, .2), sole=(.2, .2, .2), frays=(.8, .4, .8))
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
_T = {}
def tex(d, m, k):
    f = "%s/Drifter_%s_%s.png" % (d, m, k)
    if f not in _T: _T[f] = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255
    return _T[f]
def shot(G, SK, view, z, hgt, w=.8, x=0., y=-.01, res=600, dist=2.4, col=False, texdir=None, only=None):
    P = G["parts"]; X = np.concatenate([q[0] for q in SK]).astype(float); N = np.concatenate([q[1] for q in SK]); o = np.cumsum([0] + [len(p["x"]) for p in P]); T = np.concatenate([p["t"] + a for p, a in zip(P, o)]); pid = np.concatenate([np.full(len(p["t"]), i) for i, p in enumerate(P)]); UV = np.concatenate([p["auv"] for p in P]); skin = np.array([p["mat"] == "skin" for p in P])
    fr = np.array([p["name"] == "frays" or bool(only) and p["name"].split(".")[0] not in only.split("+") for p in P])[pid]; T, pid, UV = T[~fr], pid[~fr], UV[~fr]
    a = math.radians(A[view[0]]); el = .05 if len(view) == 1 else float(view[1:]) / 100; at = np.array([x, y, z]); C = at + dist * np.array([math.sin(a) * math.cos(el), -math.cos(a) * math.cos(el), math.sin(el)]); f = unit(at - C); r = unit(np.cross(f, (0, 0, 1.))); u = np.cross(r, f); W_, H_ = int(res * w), res; s = hgt / dist
    j, i = np.meshgrid(np.arange(W_), np.arange(H_)); D = unit(f + ((j.reshape(-1, 1) + .5) / W_ - .5) * s * w * r + (.5 - (i.reshape(-1, 1) + .5) / H_) * s * u); O = np.repeat(C[None], len(D), 0); B = kit.BVH(X, T); t, b, d = B.rays(O, D, 0, 20.); h = t >= 0; img = np.full((len(D), 3), .16); th, bh, dh = t[h], b[h], d[h]; n = unit(np.einsum("nk,nkj->nj", bh, N[T[th]])); fn = unit(np.cross(X[T[th, 1]] - X[T[th, 0]], X[T[th, 2]] - X[T[th, 0]])); back = (fn * D[h]).sum(1) > 0; p = O[h] + D[h] * dh[:, None]
    if texdir and not col:
        q = np.einsum("nk,nkj->nj", bh, UV[th]); c = np.zeros((len(th), 3)); sk = skin[pid[th]]
        for m, g in (("Cloth", ~sk), ("Skin", sk)):
            if g.any(): I = tex(texdir, m, "BaseColor"); c[g] = I[np.clip(((1 - q[g, 1] % 1) * I.shape[0]).astype(int), 0, I.shape[0] - 1), np.clip((q[g, 0] % 1 * I.shape[1]).astype(int), 0, I.shape[1] - 1)]
        c = c ** 2.2 * 2.2
    else: C_ = np.array([next((np.array(v) * (.4 if pn["name"].endswith(".in") else 1) for k, v in COL.items() if pn["name"].startswith(k)), np.array((.5, .5, .5))) for pn in P]); c = C_[pid[th]] ** 2.2
    c[back] = (.8, .02, .02) if col else c[back] * .15          # one looks at the wrong side of a face
    m = n * np.where((n * D[h]).sum(1) > 0, -1, 1)[:, None] if False else n; L = [(unit(-.62 * r + .45 * u - .64 * f), 1.05, True), (unit(.8 * r + .25 * u - .55 * f), .30, False), (unit(.1 * r + .9 * u + .4 * f), .28, False)]; lit = np.full(len(p), .16) + .10 * (m @ -f).clip(0)
    ao = B.ao(p + fn * np.where(back, -1, 1)[:, None] * 3e-4, fn * np.where(back, -1, 1)[:, None], 12, tmax=.12)
    for l, k, sh in L:
        v = (m @ l).clip(0) * k
        if sh: g = v > 0; e = B.rays(p[g] + fn[g] * np.where(back[g], -1, 1)[:, None] * 8e-4, np.repeat(l[None], g.sum(), 0), 0, 3.)[0] >= 0; v[np.nonzero(g)[0][e]] *= .12
        lit += v
    img[h] = c * (lit * (.35 + .65 * ao))[:, None]; img[h] = (img[h] * 1.5).clip(0, 1) ** (1 / 2.2); return (img.reshape(H_, W_, 3) * 255).astype(np.uint8)
def sheet(tag, G, ps, views, z, hgt, label=None, **k):
    rows = []
    for q in ps: SK = poses.skin(G, q); rows.append(np.concatenate([np.pad(shot(G, SK, v, z, hgt, **k), ((0, 4), (0, 4), (0, 0))) for v in views], 1))
    im = Image.fromarray(np.concatenate(rows, 0)); d = ImageDraw.Draw(im)
    for i, q in enumerate(ps): d.text((6, i * rows[0].shape[0] + 4), (label or "") + q, fill=(255, 255, 90))
    im.save(S + "/r/%s.png" % tag); print(S + "/r/%s.png" % tag, im.size)
if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if q[:2] != "--"]; kw = dict(q[2:].split("=", 1) for q in sys.argv[1:] if q[:2] == "--"); G = pickle.load(open(kw.get("pkl") or poses.HERE + "/cache/game.pkl", "rb"))
    if kw.get("bare"): G.pop("drive", None)
    sheet(a[0], G, a[1].split(","), a[2].split(","), float(a[3]), float(a[4]), w=float(kw.get("w", .8)), x=float(kw.get("x", 0)), y=float(kw.get("y", -.01)), res=int(kw.get("res", 600)), dist=float(kw.get("dist", 2.4)), col=bool(kw.get("col")), texdir=kw.get("tex", S + "/tex2k"), only=kw.get("only"))
