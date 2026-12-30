"""The skinned game mesh in his clips, seen as the game shows it: one-sided skin and props, two-sided cloth. Every pixel is a ray, so what hides what is exact.

python gview.py <clip> [clip ...] [--frames=0,12] [--x=4 the most extreme, or --n=6 even ones] [--views=q,s] [--at=x,y,z | --on=Bone[,dx,dy,dz]] [--h=2.6] [--size=420] [--aspect=.8] [--mode=col,clay,part,wire] [--file=game] [--stiff] [--only=head,suit] [--skip=mallet] [--jaw=14] [--out=path] [--video]
'bind' instead of a clip shows the bind pose. Views: strip.py's letters or degrees, ^20 from above, ^-20 from below. --on follows a bone. Modes: col = the sculpt's rough colours, clay, part = a colour a part, wire = clay with the edges.
Magenta = the outside of nothing: the back of one-sided skin lies there with nothing behind it, the player would look through him."""
import os, sys, pickle
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k_, "3")
import numpy as np, cv2
import body, kit, motion, strip, rigbones as R          # body first: it puts the folder kit/ on the path
unit = R.unit
class Game:
    """all parts in one piece: X, W, T, part of every triangle, two_sided"""
    def __init__(s, f="game", only=None, skip=()):
        s.G = pickle.load(open(f if os.path.exists(f) else R.C_ + f + ".pkl", "rb")); s.p = [p for p in s.G["parts"] if (only is None or p["name"].startswith(tuple(only))) and not (skip and p["name"].startswith(tuple(skip)))]; o = np.cumsum([0] + [len(p["x"]) for p in s.p]); cat = lambda k: np.concatenate([p[k] for p in s.p]); s.X, s.W, s.N0 = cat("x"), cat("W"), cat("n"); s.T = np.concatenate([p["t"] + a for p, a in zip(s.p, o)]).astype(np.int32); s.part = np.repeat(np.arange(len(s.p)), [len(p["t"]) for p in s.p]); s.names = [p["name"] for p in s.p]; s.off = o
        s.two = np.array([p["mat"] == "cloth" for p in s.p])[s.part]; s.col = np.concatenate([p["col"] if "col" in p else np.tile((.45, .42, .38), (len(p["x"]), 1)) for p in s.p]); g = np.random.default_rng(3).uniform(.15, .75, (len(s.p), 3)); s.pcol = g; s.M = None
    def clip(s, name, stiff=False, frames=None, jaw=None):
        m = motion.load(name) if isinstance(name, str) else name; m = m if frames is None else pick(m, frames)
        if jaw is not None: m.jaw[:] = jaw
        s.m = m; s.M, s.H = R.world(m, ruffle_=not stiff); return m
    def at(s, f, x=None, W=None): return R.skin(s.X if x is None else x, s.W if W is None else W, s.M, s.H, f)
    def of(s, *names): return np.array([n.startswith(names) for n in s.names])

def pick(m, frames):
    """only these frames of a clip (the collar is solved frame by frame, so a few are enough)"""
    q = m.copy(); f = np.asarray(frames, int)
    for k, v in list(vars(q).items()):
        if isinstance(v, np.ndarray) and v.ndim and len(v) == m.F: setattr(q, k, v[f])
        elif isinstance(v, dict): setattr(q, k, {a: (b[f] if isinstance(b, np.ndarray) and b.ndim and len(b) == m.F else b) for a, b in v.items()})
    q.loop = False; return q

def extremes(m, k=4):
    """the k frames of a clip that bend him most and differ most from each other"""
    D = np.einsum("fbij,bkj->fbik", m.D, motion.BD); a = np.arccos(np.clip((np.trace(np.einsum("fbji,fbjk->fbik", D[:, motion.PAR], D)[:, 1:], axis1=2, axis2=3) - 1) / 2, -1, 1)); w = np.array([0 if "Hand" in n and n not in ("LeftHand", "RightHand") else 1. for n in motion.NAMES[1:]]); L = np.einsum("fbji,fbjk->fbik", D[:, motion.PAR], D)[:, 1:] * w[None, :, None, None]; L = L.reshape(m.F, -1); f = [int((a * w).sum(1).argmax())]
    while len(f) < min(k, m.F): d = np.min([np.linalg.norm(L - L[i], axis=1) for i in f], 0); f.append(int((d + .25 * (a * w).sum(1) / w.sum()).argmax()))
    return sorted(f)

def picture(g, S, view="q", at=(0, 0, 1.15), h=2.6, size=420, aspect=.8, mode="col", N=None, ssaa=1, holes=True, light=None, tint=None):
    """one frame S (points) -> picture (size, size*aspect, 3) BGR, and the number of pixels that look through him"""
    r, u, w = strip.camera(view); H_, W_ = size * ssaa, int(size * aspect) * ssaa; k = h / H_; yy, xx = np.mgrid[0:H_, 0:W_]; O = np.asarray(at, float) + ((xx - W_ / 2 + .5) * k)[..., None] * r + ((H_ / 2 - yy - .5) * k)[..., None] * u + w * 3.; O = O.reshape(-1, 3); D = np.tile(-w, (len(O), 1)); B = kit.BVH(S, g.T); N = kit.vertex_normals(S, g.T) if N is None else N
    F = np.cross(S[g.T[:, 1]] - S[g.T[:, 0]], S[g.T[:, 2]] - S[g.T[:, 0]]); hit = np.full(len(O), -1); bc = np.zeros((len(O), 3)); dep = np.zeros(len(O)); back = np.zeros(len(O), bool); go = np.arange(len(O)); t0 = np.zeros(len(O))
    for _ in range(8):
        i, b, d = B.rays(O[go], D[go], 0, 1e9) if _ == 0 else B.rays(O[go] + D[go] * t0[go][:, None], D[go], 0, 1e9); ok = i >= 0; f = np.zeros(len(go), bool); f[ok] = (F[i[ok]] @ -w > 0) & ~g.two[i[ok]]; good = ok & ~f; q = go[good]; hit[q] = i[good]; bc[q] = b[good]; dep[q] = t0[q] + d[good]; thru = go[ok & f]; back[thru] = True; t0[thru] += d[ok & f] + 2e-5; go = thru
        if not len(go): break
    hole = back & (hit < 0); m = hit >= 0; im = np.tile(np.array((.155, .150, .145)), (len(O), 1)); i = hit[m]; n = unit((bc[m][:, :, None] * N[g.T[i]]).sum(1)); fl = F[i] @ w < 0; n[fl] *= -1; key = unit(w * .55 - r * .65 + u * .62) if light is None else unit(np.asarray(light, float)); rim = unit(-w * .35 + r * .8 + u * .3); sh = .16 + .80 * np.clip(n @ key, 0, 1) + .20 * np.clip(n @ rim, 0, 1) + .08 * n[:, 2]
    if mode in ("clay", "wire"): c = np.tile((.44, .42, .40), (len(i), 1))
    elif mode == "part": c = g.pcol[g.part[i]]
    else: c = (bc[m][:, :, None] * g.col[g.T[i]]).sum(1)
    if tint is not None: v = (bc[m] * tint[g.T[i]]).sum(1)[:, None]; c = c * (1 - v) + np.array((1., .1, .05)) * v
    c = c * np.where(fl & g.two[i], .55, 1.)[:, None] * sh[:, None]
    if mode == "wire":
        e = S[g.T[i]]; ln = np.stack([np.linalg.norm(e[:, (a + 1) % 3] - e[:, (a + 2) % 3], axis=1) for a in range(3)], 1); ar = np.linalg.norm(F[i], axis=1)[:, None]; c = np.where(((bc[m] * ar / np.maximum(ln, 1e-9)).min(1) < .55 * k)[:, None], c * .15, c)
    im[m] = c * 1.25
    if holes: im[hole] = (1, 0, 1)
    im = np.clip(im, 0, 1) ** (1 / 2.2); im = im.reshape(H_, W_, 3)[..., ::-1]; im = cv2.resize(im, (W_ // ssaa, H_ // ssaa), interpolation=cv2.INTER_AREA) if ssaa > 1 else im; return (im * 255).astype(np.uint8).copy(), int(hole.sum()) // ssaa ** 2

def where(g, f, on, at):
    if on:
        q = on.split(","); b = R.IX[q[0]]; off = np.array([float(v) for v in q[1:4]]) if len(q) > 3 else np.zeros(3); return g.H[f, b] + off
    return np.asarray(at, float) + ((np.r_[g.m.hips[f, :2], 0]) if g.m is not None else 0)

if __name__ == "__main__":
    o = dict((a[2:].split("=", 1) + ["1"])[:2] for a in sys.argv[1:] if a.startswith("--")); clips = [a for a in sys.argv[1:] if not a.startswith("--")]; g = Game(o.get("file", "game"), o["only"].split(",") if "only" in o else None, o["skip"].split(",") if "skip" in o else ()); at = [float(v) for v in o.get("at", "0,0,1.12").split(",")]; h, size, asp = float(o.get("h", 2.6)), int(o.get("size", 420)), float(o.get("aspect", .8)); rows = []; views = o.get("views", "q,s").split(","); modes = o.get("mode", "col").split(",")
    for n in clips:
        if n == "bind":
            for md in modes: rows.append(np.concatenate([picture(g, g.X, v, at, h, size, asp, md, g.N0, 2)[0] for v in views], 1))
            continue
        F = motion.load(n).F; fr = [int(v) for v in o["frames"].split(",")] if "frames" in o else extremes(motion.load(n), int(o.get("x", 4))) if "x" in o or "n" not in o else np.unique(np.round(np.linspace(0, F - 1, int(o["n"]))).astype(int)).tolist()
        if "video" in o:
            g.clip(n, "stiff" in o); f_ = R.HERE + "/renders/game_%s.mp4" % n; w = None
            for f in range(g.m.F):
                S = g.at(f); im = np.concatenate([picture(g, S, v, where(g, f, o.get("on"), at), h, size, asp, modes[0])[0] for v in views], 1); im = im[:im.shape[0] // 2 * 2, :im.shape[1] // 2 * 2]; w = w or cv2.VideoWriter(f_, cv2.VideoWriter_fourcc(*"mp4v"), 30, (im.shape[1], im.shape[0])); w.write(im)
            w.release(); print("SAVED", f_); continue
        g.clip(n, "stiff" in o, fr, float(o["jaw"]) if "jaw" in o else None); S = [g.at(k) for k in range(len(fr))]
        for md in modes:
            for v in views:
                r = []
                for k, f in enumerate(fr): im, hl = picture(g, S[k], v, where(g, k, o.get("on"), at), h, size, asp, md, None, 2); cv2.putText(im, "%s %d%s" % (n, f, "  holes %d" % hl if hl else ""), (4, 14), 0, .42, (235, 235, 235), 1, 16); r.append(im)
                rows.append(np.concatenate(r, 1))
    w = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 2), (0, w - r.shape[1]), (0, 0))) for r in rows]; f_ = o.get("out", R.HERE + "/renders/game_%s.png" % "_".join(clips)); cv2.imwrite(f_, np.concatenate(rows)); print("SAVED", f_)
