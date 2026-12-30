"""Clean pictures of the textured game model in a few seconds, on the processor: for painting. (shot.py = Blender, slower, soft light; seen.py = as the player sees him.)

python look.py <tag> [--clip=stance] [--frame=0] [--views=f,q] [--at=head|hand|lhand|feet|boot|mallet|chest|belly|knee|x,y,z] [--h=2.4] [--size=900] [--aspect=1] [--light=studio|torch|flat|soft] [--map=all|col|rough|metal|normal|occ|clay] [--tex=dir] [--skip=mallet,hair] [--only=ruffle]
views: strip.py's letters (f front, q three quarter, s his left, b back ...) or degrees, ^20 from above, ^-20 from below. --h = metres from the bottom to the top of the picture.
light: studio = key from upper left with a soft shadow, cool fill, rim; torch = only the player's flashlight beside the camera, dark room (the corpse on the floor, a close look); flat = colour alone; soft = even light from all sides, shaded by the occlusion map.
--map=clay shows relief without colour. Several maps: --map=all,clay,col puts them under each other. writes renders/<tag>.png"""
import os, sys, pickle, zlib
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k_, "3")
import numpy as np, cv2
import body, kit, strip, rigbones as R
from bake import MATS, HERE, C
unit = R.unit; lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4); srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def found(d, m, k):
    """a map from folder d, or the common one in textures/ when d does not have it"""
    f = "%s/Clown_%s_%s.png" % (d, m.capitalize(), k); return f if os.path.exists(f) else "%s/textures/Clown_%s_%s.png" % (HERE, m.capitalize(), k)
class Tex:
    """the four maps of every material: colour linear, normal, rough, metal, occlusion; bilinear, half-size steps for far pictures"""
    def __init__(s, d, use=range(3)):
        s.L = {}
        for i in use:
            rd = lambda k: cv2.imread(found(d, MATS[i], k), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255; q = rd("MetallicSmoothness"); oc = rd("Occlusion"); a = np.dstack([lin(rd("BaseColor")[..., :3][..., ::-1]), rd("Normal")[..., :3][..., ::-1] * 2 - 1, 1 - q[..., 3:4], q[..., 2:3], oc[..., None] if oc.ndim == 2 else oc[..., :1]]).astype(np.float32); s.L[i] = [a]
            while s.L[i][-1].shape[0] > 128: b = s.L[i][-1]; s.L[i].append(b.reshape(b.shape[0] // 2, 2, b.shape[1] // 2, 2, 9).mean((1, 3)))
    def __call__(s, mi, uv, lod):
        o = np.zeros((len(uv), 9), np.float32)
        for m, py in s.L.items():
            for l, a in enumerate(py):
                k = np.nonzero((mi == m) & (np.clip(np.floor(lod + .5), 0, len(py) - 1) == l))[0]
                if not len(k): continue
                r = a.shape[0]; x = np.clip(uv[k, 0] * r - .5, 0, r - 1.001); y = np.clip((1 - uv[k, 1]) * r - .5, 0, r - 1.001); i, j = x.astype(int), y.astype(int); fx, fy = (x - i)[:, None], (y - j)[:, None]; o[k] = (a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy
        return o
class Model:
    def __init__(s, clip="stance", frame=0, only=None, skip=(), game="game", tan="tangents"):
        import motion
        G = pickle.load(open(C + game + ".pkl", "rb"))["parts"]; T = np.load(C + tan + ".npy").astype(float); o = np.cumsum([0] + [len(p["t"]) for p in G]); keep = [i for i, p in enumerate(G) if (only is None or p["name"].startswith(tuple(only)) or p["src"][-1] in only or p["src"][0] in only) and not (skip and (p["name"].startswith(tuple(skip)) or p["src"][0] in skip or p["src"][-1] in skip))]; T = np.concatenate([T[o[i]:o[i + 1]] for i in keep]); G = [G[i] for i in keep]
        k = np.cumsum([0] + [len(p["x"]) for p in G]); X, N, W = (np.concatenate([p[q] for p in G]).astype(float) for q in ("x", "n", "W")); s.t = np.concatenate([p["t"] + a for p, a in zip(G, k)]).astype(np.int32); s.uv = np.concatenate([p["auv"] for p in G]); s.mi = np.concatenate([np.full(len(p["t"]), MATS.index(p["mat"])) for p in G]); s.T, s.sg = T[..., :3], T[..., 6]; s.H = R.HEADS; s.M = np.tile(np.eye(3), (R.NB, 1, 1))
        if clip != "bind": m = motion.load(clip); import gview; m = gview.pick(m, [min(frame, m.F - 1)]); M, H = R.world(m); X = R.skin(X, W, M, H, 0); A = np.einsum("vb,bij->vij", W, M[0]); N = np.einsum("vij,vj->vi", A, N); s.T = np.einsum("tkij,tkj->tki", A[s.t], s.T); s.H, s.M = H[0], M[0]
        s.x, s.n = X, unit(N); s.B = kit.BVH(X, s.t)
    def spot(s, w):
        b = lambda n, off=(0, 0, 0): s.H[R.IX[n]] + s.M[R.IX[n]] @ np.array(off, float); P = dict(head=lambda: b("Head", (0, -.02, .115)), hand=lambda: b("RightHandMiddle1"), lhand=lambda: b("LeftHandMiddle1"), feet=lambda: (b("LeftFoot") + b("RightFoot")) / 2 * (1, 1, 0) + (0, -.12, .16), boot=lambda: b("LeftFoot") * (1, 1, 0) + (0, -.14, .16), mallet=lambda: b("Mallet") + s.M[R.IX["Mallet"]] @ (R.TAILS[R.IX["Mallet"]] - R.HEADS[R.IX["Mallet"]]), chest=lambda: b("Spine2", (0, -.12, .05)), belly=lambda: b("Spine", (0, -.1, 0)), knee=lambda: b("LeftLeg", (0, -.05, 0)))
        return P[w]() if w in P else np.array([float(v) for v in w.split(",")])
def ggx(n, v, l, rough, f0):
    h = unit(v + l); a = np.maximum(rough, .08) ** 2; nh, nl, nv, lh = (np.clip((p * q).sum(1), 1e-4, 1) for p, q in ((n, h), (n, l), (n, v), (l, h))); d = (nh * nh * (a * a - 1) + 1); return (a * a / (4 * d * d * np.maximum(lh * lh, .1) * (rough * 4 + 2)) * 4)[:, None] * f0 * nl[:, None]          # URP's direct specular
def picture(g, tex, view="q", at=(0, 0, 1.2), h=2.4, size=900, aspect=1., light="studio", what="all", ss_=1):
    r, u, w = strip.camera(view); H, W = size * ss_, int(size * aspect) * ss_; k = h / H; yy, xx = np.mgrid[0:H, 0:W]; O = (np.asarray(at, float) + ((xx - W / 2 + .5) * k)[..., None] * r + ((H / 2 - yy - .5) * k)[..., None] * u + w * 4.).reshape(-1, 3); F = np.cross(g.x[g.t[:, 1]] - g.x[g.t[:, 0]], g.x[g.t[:, 2]] - g.x[g.t[:, 0]]); hit = np.full(len(O), -1); bc = np.zeros((len(O), 3)); dep = np.zeros(len(O)); go = np.arange(len(O)); t0 = np.zeros(len(O))
    for _ in range(6):          # skin and props are one-sided
        i, b, d = g.B.rays(O[go] - w * t0[go][:, None], np.tile(-w, (len(go), 1)), 0, 1e9); ok = i >= 0; back = np.zeros(len(go), bool); back[ok] = (F[i[ok]] @ w < 0) & (g.mi[i[ok]] != 1); q = go[ok & ~back]; hit[q] = i[ok & ~back]; bc[q] = b[ok & ~back]; dep[q] = t0[q] + d[ok & ~back]; go2 = go[back]; t0[go2] += d[back] + 2e-5; go = go2
        if not len(go): break
    m = hit >= 0; i = hit[m]; b = bc[m][:, :, None]; uv = (b * g.uv[i]).sum(1); e = np.abs(np.linalg.norm(F[i], axis=1)); a_ = g.uv[i, 1] - g.uv[i, 0]; c_ = g.uv[i, 2] - g.uv[i, 0]; au = np.abs(a_[:, 0] * c_[:, 1] - a_[:, 1] * c_[:, 0]); lod = np.log2(np.maximum(np.sqrt(au / np.maximum(e, 1e-14)) * 2048 * k, 1e-3)); q = tex(g.mi[i], uv, lod); n = unit((b * g.n[g.t[i]]).sum(1)); T = (b * g.T[i]).sum(1); T = unit(T - n * (T * n).sum(1, keepdims=True)); Bt = np.cross(n, T) * g.sg[i, 0][:, None]; s = q[:, 3:6]; fl = F[i] @ w < 0; N = unit(T * s[:, :1] + Bt * s[:, 1:2] + n * s[:, 2:3]); N[fl] *= -1; n[fl] *= -1; P = O[m] - w * dep[m][:, None]; V = np.tile(w, (len(P), 1)); col = q[:, :3].astype(float); ro = q[:, 6].astype(float); me = q[:, 7:8].astype(float); oc = q[:, 8:9].astype(float); im = np.tile(np.array((.030, .031, .034)), (len(O), 1))
    if what in ("col", "rough", "metal", "normal", "occ") or light == "flat": c = lin(np.clip(N @ np.stack([r, u, w]).T * .5 + .5, 0, 1)) if what == "normal" else np.repeat(lin({"rough": ro[:, None], "metal": me, "occ": oc}[what]), 3, 1) if what in ("rough", "metal", "occ") else col
    else:
        if what == "clay": col = np.full_like(col, .30); ro = np.full_like(ro, .7); me = me * 0
        f0 = .04 * (1 - me) + col * me; di = col * .96 * (1 - me); c = np.zeros_like(col); po = P + n * .0015
        def lamp(d, power, tint, soft=0., n_=1, seed=0):
            nonlocal c
            sh = np.zeros(len(P)); g_ = np.random.default_rng(seed)
            for j in range(n_): dj = unit(d + soft * g_.normal(size=(len(P), 3))) if soft else np.broadcast_to(d, P.shape); sh += g.B.rays(po, np.ascontiguousarray(dj), .001, 6.)[0] < 0
            L = np.broadcast_to(d, P.shape) if np.ndim(d) == 1 else d; c += (di * np.clip((N * L).sum(1), 0, 1)[:, None] + ggx(N, V, L, ro, f0)) * (sh / n_)[:, None] * np.asarray(tint) * power
        up = np.array((0, 0, 1.))
        if light == "studio": lamp(unit(w * .60 - r * .62 + u * .60), 2.9, (1, .95, .87), .035, 4); lamp(unit(w * .6 + r * .85 + u * .05), .55, (.75, .87, 1), .15, 1, 1); lamp(unit(-w * .55 + r * .55 + u * .62), 1.9, (.85, .92, 1), 0, 1); c += di * oc * (.30 + .14 * (N @ up)[:, None]) * np.array((.92, .96, 1))
        elif light == "torch": lamp(unit(w + r * .10 - u * .06), 3.2, (1, .95, .86), 0, 1); rr = np.linalg.norm((P - np.asarray(at)) @ np.stack([r, u]).T, axis=1) / (h * .5); c *= (1.06 - .75 * np.clip((rr - .45) / .75, 0, 1) ** 1.2)[:, None]; c += di * oc * .035
        else: c += di * oc * (.85 + .35 * (N @ up)[:, None])
        c = c / (1 + .22 * c) if light != "soft" else c
    im[m] = c; im = im.reshape(H, W, 3); im = cv2.resize(im, (W // ss_, H // ss_), interpolation=cv2.INTER_AREA) if ss_ > 1 else im; return (np.clip(srgb(np.clip(im, 0, 1)), 0, 1) * 255 + .5).astype(np.uint8)[..., ::-1].copy()
if __name__ == "__main__":
    o = dict((a[2:].split("=", 1) + ["1"])[:2] for a in sys.argv[1:] if a.startswith("--")); tag = next(a for a in sys.argv[1:] if not a.startswith("--")); ls = lambda k: o[k].split(",") if k in o else None; g = Model(o.get("clip", "stance"), int(o.get("frame", 0)), ls("only"), ls("skip") or ()); tex = Tex(o.get("tex", HERE + "/textures"), sorted(set(g.mi.tolist()))); at = g.spot(o.get("at", "0,0,1.18")); rows = []
    for what in o.get("map", "all").split(","): rows.append(np.concatenate([picture(g, tex, v, at, float(o.get("h", 2.4)), int(o.get("size", 900)), float(o.get("aspect", 1)), o.get("light", "studio"), what, int(o.get("ss", 1 if int(o.get("size", 900)) > 700 else 2))) for v in o.get("views", "f,q").split(",")], 1))
    f = HERE + "/renders/%s.png" % tag; cv2.imwrite(f, np.concatenate(rows)); print("SAVED", f)
