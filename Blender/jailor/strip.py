"""Contact sheets of a clip in a second or two, drawn on the CPU (flat shaded painter's algorithm, no Blender).

python strip.py <clip or npz> [--views=s,f] [--n=10] [--frames=0,3,6] [--size=300] [--ghost] [--out=path] [--zoom=cx,cz,height] [--cloth]
views: f front, b back, s his left, r his right, q three-quarter, or degrees. The floor marks run back with the clip's speed: a planted foot must stay on its mark."""
import os, sys
import numpy as np, cv2
import body, motion
HERE = motion.HERE; ANG = dict(f=0, q=35, s=90, r=-90, b=180, p=-35, k=145)
_M = {}

def dummy():
    """light stand-in of him in BIND space: base body with the big masses, plus hood shell"""
    if _M: return _M["d"]
    n0 = len(np.load(HERE + "/cache/base_L0.npz")["co"]); co, t = body.load(0); c3 = np.load(HERE + "/cache/base_L3.npz")["co"][:n0].astype(float); d = np.load(HERE + "/cache/d_bulk.npz")["d"][:n0]; W = body.weights_for(c3); P = body.bind(); x = P.skin(c3 + d, W); col = np.tile([150, 170, 190], (len(t), 1)).astype(float)
    parts = [(x, t, W, col)]; h = np.load(HERE + "/cache/hood_form.npz"); w = np.zeros((len(h["co"]), motion.N)); w[:, motion.IX["Head"]] = 1; parts.append((h["co"].astype(float), h["tris"], w, np.tile([70, 66, 62], (len(h["tris"]), 1)).astype(float)))
    # hands and right side tinted so left and right can be told apart
    c = x[t].mean(1); hw = W[:, [i for i, n in enumerate(motion.NAMES) if "Hand" in n]].sum(1)[t].mean(1) > .5; col[c[:, 0] < 0] *= (.80, .95, 1.05); col[hw] *= (.75, .85, 1.1)
    X, T, WW, C = [], [], [], []; o = 0
    for a, b, w, k in parts: X.append(a); T.append(b + o); WW.append(w); C.append(k); o += len(a)
    _M["d"] = (np.concatenate(X), np.concatenate(T), np.concatenate(WW), np.concatenate(C)); return _M["d"]

def draw(x, t, col, ang, size, cz, h, cx=0.0, floor=None, prisoner=None):
    a = np.radians(ang); r = np.array([np.cos(a), np.sin(a), 0]); d = np.array([np.sin(a), -np.cos(a), 0]); W_ = int(size * .86); im = np.full((size, W_, 3), (74, 70, 66), np.uint8); k = size / h
    def pr(p): return np.stack([(p @ r - cx) * k + W_ / 2, size / 2 - (p[..., 2] - cz) * k], -1)
    y0 = int(size / 2 + cz * k); cv2.rectangle(im, (0, y0), (W_, size), (58, 55, 52), -1)
    if floor is not None:
        for g in np.arange(-3, 3.01, .5):
            for gx in (-1.2, 1.2) if abs(np.sin(a)) < .5 else (0,):
                p = pr(np.array([[gx, ((g + floor + 3) % 6) - 3, 0.]]))[0]; cv2.line(im, (int(p[0]), y0), (int(p[0]), y0 + max(3, size // 40)), (150, 150, 150), 1)
    P = pr(x); q = x[t]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); f = n @ d > 0; z = (q.mean(1) @ d)[f]; o = np.argsort(z); L = d * .75 + r * -.45 + np.array([0, 0, .6]); L /= np.linalg.norm(L); s = .28 + .80 * np.clip(n[f] @ L, 0, 1); c = np.clip(col[f] * s[:, None], 0, 255); tp = np.round(P[t[f]] * 16).astype(np.int32)
    for i in o: cv2.fillConvexPoly(im, tp[i], c[i].tolist(), cv2.LINE_8, 4)
    return im

def sheet(m, views="s,f", n=10, frames=None, size=300, out=None, zoom=None, extra=None, title=True):
    x, t, W, col = dummy(); fr = frames if frames is not None else np.unique(np.round(np.linspace(0, m.F - (m.F / n if m.loop else 1), n)).astype(int)).tolist(); S = m.skin(x, W, fr); rows = []; cx, cz, h = zoom or (0, 1.45, 3.35); n0 = len(x)
    for v in views.split(","):
        a = ANG[v] if v in ANG else float(v); r = []
        for i, f in enumerate(fr):
            X_, T_, C_ = S[i], t, col
            if extra is not None:
                ex, et, ec = extra(m, f); T_ = np.concatenate([t, et + n0]); X_ = np.concatenate([X_, ex]); C_ = np.concatenate([col, np.tile(ec, (len(et), 1))])
            im = draw(X_, T_, C_, a, size, cz, h, cx, floor=m.speed * f / motion.FPS)
            if title: cv2.putText(im, "%d  %.2fs" % (f, f / motion.FPS), (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .38, (220, 220, 220), 1, cv2.LINE_AA)
            r.append(im); r.append(np.full((size, 2, 3), 20, np.uint8))
        rows.append(np.concatenate(r[:-1], 1)); rows.append(np.full((2, rows[0].shape[1], 3), 20, np.uint8))
    im = np.concatenate(rows[:-1]); out = out or HERE + "/renders/anim_%s.png" % m.name; cv2.imwrite(out, im); return out, im.shape

def video(m, out=None, views="q,s", size=420, loops=3, extra=None):
    """mp4 for a person to look at"""
    x, t, W, col = dummy(); fr = list(range(m.F)) * (loops if m.loop else 1); S = m.skin(x, W); out = out or HERE + "/renders/anim_%s.mp4" % m.name; w = None
    fl = 0.0; cache = {}
    for f in fr:
        ims = []
        for v in views.split(","):
            X_, T_, C_ = S[f], t, col
            if extra is not None: ex, et, ec = extra(m, f); T_ = np.concatenate([t, et + len(x)]); X_ = np.concatenate([X_, ex]); C_ = np.concatenate([col, np.tile(ec, (len(et), 1))])
            ims.append(draw(X_, T_, C_, ANG[v] if v in ANG else float(v), size, 1.45, 3.35, floor=fl))
        im = np.concatenate(ims, 1); im = im[:im.shape[0] // 2 * 2, :im.shape[1] // 2 * 2]; fl += m.speed / motion.FPS
        if w is None: w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (im.shape[1], im.shape[0]))
        w.write(im)
    w.release(); return out

if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if not q.startswith("--")]; o = dict((q[2:].split("=", 1) + [""])[:2] for q in sys.argv[1:] if q.startswith("--")); m = motion.load(a[0])
    print(sheet(m, o.get("views", "s,f"), int(o.get("n", 10)), [int(q) for q in o["frames"].split(",")] if "frames" in o else None, int(o.get("size", 300)), o.get("out"), [float(q) for q in o["zoom"].split(",")] if "zoom" in o else None))
