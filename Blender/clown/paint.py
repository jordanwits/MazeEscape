"""Turns the baked buffers into the finished textures.

python paint.py [res] [--only=skin,eye,teeth,hair,suit,patches,ruff,socks,boots,laces,poms,mallet] [--out=dir]      (no res: skin 4096 reduced to 2048, the others 2048)
Each group is painted by one function  f(X, mm) -> dict(col (n,3) LINEAR base colour, rough (n,), metal (n,), h (n,) relief in metres, shade 0..1 how much of the shadowing goes into the colour, occ (n,) 0..1 the occlusion map and that shadowing itself; left out = the baked ao)
It is called many times, each time with some of the texels (CHUNK), from several threads at once: every texel must come out the same whatever others are in the call. No percentiles, no normalising over the call, no neighbours, no global state that changes.
The functions are found in paint_skin.py (skin) / paint_parts.py (eye, teeth, hair) / paint_cloth.py / paint_props.py; the painted layers are kept, so --only repaints just those and reuses the rest. A group whose function does not exist yet gets the sculpt's own colour.
X: arrays with one row per texel: P bind-pose place (m), rest place on the unsculpted unit body (skin: feed it to makeup.makeup), uv pattern metres (cloth) or metres along / round (hard parts), N sculpt normal, col the sculpt's own colour,
   ao 1 = open, k1 / k2 fine / broad curvature (1/m, + = bulge), m_<name> the sculpt's masks (bake.MASKS; bake.SIGNED ones in world metres, + = inside), pid = pattern piece (index into names of the garment's npz), loc = see bake.py,
   name = part names and pi = index into them, isl = island names and ii = index into them.  mm = METRES per texel."""
import os, sys, json, time, importlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
import bake
from bake import Buffers, unit, MASKS, MATS, RES, HERE
from sculpt import noise3, ss
OUT = HERE + "/textures"; cv2.setNumThreads(4); CHUNK, THREADS = 700_000, int(os.environ.get("PAINT_THREADS", 3))
GROUPS = dict(skin=("skin", "paint_skin", "skin", ("flesh",)), eye=("skin", "paint_parts", "eye", ("eyes",)), teeth=("skin", "paint_parts", "teeth", ("teeth",)), hair=("skin", "paint_parts", "hair", ("hair",)),
              suit=("cloth", "paint_cloth", "suit", ("suit",)), patches=("cloth", "paint_cloth", "patches", ("patches",)), ruff=("cloth", "paint_cloth", "ruff", ("ruffle", "cuffs")), socks=("cloth", "paint_cloth", "socks", ("socks",)),
              boots=("props", "paint_props", "boots", ("boots",)), laces=("props", "paint_props", "laces", ("laces",)), poms=("props", "paint_props", "poms", ("poms",)), mallet=("props", "paint_props", "mallet", ("mallet",)))          # group: material, file, function, sources in game.pkl
to_srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - .055)

# ---------------------------------------------------------------- helpers for the painters
def lin(r, g, b):
    """0..255 screen colour -> linear"""
    c = np.array([r, g, b]) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def mix(a, b, t): t = np.clip(t, 0, 1); t = t[:, None] if np.ndim(t) else t; return a + (np.asarray(b) - a) * t
def _turns(k):
    r = np.random.default_rng(k); o = []
    for _ in range(8): q, u = np.linalg.qr(r.normal(size=(3, 3))); o.append(q * np.sign(np.diag(u)))
    return o
TURN = _turns(12)
def fbm(p, octaves=4, seed=0, gain=.5):
    """layered noise about -1..1 (std .3); p already multiplied by the frequency in 1/m"""
    p = np.asarray(p, float); r = 0; a = 1; s = 0
    for o in range(octaves): r = r + a * noise3(p @ TURN[(o + seed) % 8] * 2 ** o + 17.3 * o, seed + o); s += a; a *= gain
    return r / s
def org(P, freq, seed, octaves=5, warp=1.1):
    """stain-like shapes: noise bent by more noise"""
    Q = np.asarray(P, float) * freq; w = np.stack([fbm(Q * .7 + 9.1 * k, 3, seed + 3 * k) for k in range(3)], 1); return fbm(Q + warp * w, octaves, seed + 11, .56)
def wear(X, a=1.0): return np.clip(.55 * ss((X["k1"] - 25) / 160) + .55 * ss((X["k2"] - 5) / 40), 0, 1) * a          # bulges and edges rub pale
def crook(X): return np.clip(.60 * ss((-X["k1"] - 25) / 160) + .70 * ss((-X["k2"] - 5) / 40), 0, 1)                      # valleys collect dirt
def dirt(c, r, col, k, cover=.85, rough=None):
    """dirt darkens first, then covers"""
    k = np.clip(k, 0, 1); c = c * (1 - .38 * k)[:, None]; c = c + (np.asarray(col) - c) * (cover * k ** 1.25)[:, None]; return c, (r if rough is None else r + (rough - r) * k)
def splat(P, seed, cell=.030, prob=.7, rmin=.0009, rmax=.012, power=4.2, soft=.35):
    """irregular drops: cover 0..1, a random number per drop"""
    import kit; Q = P + .005 * np.stack([noise3(P @ TURN[k] * 110, seed + k) for k in (1, 2, 3)], 1) + .002 * np.stack([noise3(P @ TURN[k] * 320, seed + k) for k in (4, 5, 6)], 1); return kit.drops(Q, cell, prob, rmin, rmax, power, soft, seed)

# ---------------------------------------------------------------- relief -> normal map
def dpix(A, cov):
    out = []; c = cov.reshape(cov.shape + (1,) * (A.ndim - 2))
    for ax in (1, 0):
        f = np.zeros_like(A); b = np.zeros_like(A); mf = np.zeros(c.shape, A.dtype); mb = np.zeros(c.shape, A.dtype); s0 = [slice(None)] * A.ndim; s1 = list(s0); s0[ax] = slice(0, -1); s1[ax] = slice(1, None); s0, s1 = tuple(s0), tuple(s1); d = A[s1] - A[s0]; m = (c[s1] & c[s0]).astype(A.dtype); f[s0] = d * m; b[s1] = d * m; mf[s0] = m; mb[s1] = m; out.append((f + b) / np.maximum(mf + mb, 1))
    return out
def bump(P, N, h, cov):
    Px, Py = dpix(P, cov); hx, hy = dpix(h, cov); a, b = np.cross(Py, N), np.cross(N, Px); det = (Px * a).sum(-1); lim = .12 * np.linalg.norm(Px, axis=-1) * np.linalg.norm(Py, axis=-1); g = (hx[..., None] * a + hy[..., None] * b) * (det / np.maximum(det ** 2 + lim ** 2, 1e-28))[..., None]; l = np.linalg.norm(g, axis=-1, keepdims=True); return unit(N - g * np.minimum(1, 1.6 / np.maximum(l, 1e-9)))
def to_ts(Nw, Nl, T, sg):
    B = np.cross(Nl, T) * sg[..., None]; a, b, c = np.cross(B, Nl), np.cross(Nl, T), np.cross(T, B); det = (T * a).sum(-1); s = np.sign(det); t = np.stack([(Nw * a).sum(-1), (Nw * b).sum(-1), (Nw * c).sum(-1)], -1) * s[..., None]; t = unit(t); t[..., 2] = np.maximum(t[..., 2], .12); return unit(t)

def despeckle(ts, cov):
    """single texels that point somewhere else than everything round them (a ray that hit an inner side, a folded triangle) show as black dots: give them the direction of their neighbours"""
    for r in range(3):
        m = unit(np.dstack([cv2.medianBlur(ts[..., k].astype(np.float32), 5) for k in range(3)])); bad = cov & ((ts * m).sum(-1) < .80); ts = np.where(bad[..., None], m, ts)
        if bad.sum() < 50: break
    return ts

def put(f, a): cv2.imwrite(f[:-4] + ".tmp.png", a); os.replace(f[:-4] + ".tmp.png", f)          # nobody ever reads half a picture
def layers(B, new=False):
    o = {}
    for k, c in (("col", 3), ("rough", 0), ("metal", 0), ("h", 0), ("shade", 0), ("occ", 0)): f = B.d + "p_%s.npy" % k; o[k] = np.lib.format.open_memmap(f, "w+", "f4", (B.res, B.res) + ((c,) if c else ())) if new or not os.path.exists(f) else np.load(f, mmap_mode="r+")
    return o

def plain(X, mm): return dict(col=np.where(X["col"].sum(1, keepdims=True) > 0, X["col"], .3), rough=.8)
def paint(mat, res, only, out):
    t0 = time.time(); B = Buffers(mat, res); names = json.load(open(B.d + "names.json")); isn = np.array(json.load(open(B.d + "islands.json"))); part = np.asarray(B.part); L = layers(B); mm = bake.texel(B, part > 0); import pickle; src = [("cloth:" + p["src"][1]) if p["src"][0] == "cloth" else p["src"][0] for p in pickle.load(open(bake.C + "game.pkl", "rb"))["parts"]]
    for g, (gm, mod, fn, pre) in GROUPS.items():
        ids = [i + 1 for i, n in enumerate(src) if n.split(":")[-1] in pre]; m = np.isin(part, ids)
        if gm != mat or not m.any() or (only and g not in only): continue
        try: f = getattr(importlib.import_module(mod), fn)
        except (ModuleNotFoundError, AttributeError) as e:
            if isinstance(e, ModuleNotFoundError) and e.name != mod: raise
            f = plain
        ys, xs = np.nonzero(m); size = float(np.median(mm[m])); names_ = np.array(names)
        def some(a):
            y, x = ys[a:a + CHUNK], xs[a:a + CHUNK]; g_ = lambda k: np.asarray(getattr(B, k)[y, x]); X = dict(P=g_("P").astype(float), rest=g_("rest").astype(float), uv=g_("uv").astype(float), N=unit(g_("Nw").astype(float)), col=g_("col"), ao=g_("ao"), k1=g_("k1"), k2=g_("k2"), name=names_, pi=part[y, x].astype(int) - 1, isl=isn, ii=g_("isl").astype(int), pid=g_("pid").astype(int), loc=g_("loc").astype(float))
            if mat == "skin": K = g_("mask"); X.update({"m_" + n: K[:, i] for i, n in enumerate(MASKS)})
            r = f(X, size)
            for k in L: v = r.get(k); L[k][y, x] = np.asarray(v if v is not None else X["ao"] if k == "occ" else dict(rough=.8, metal=0., h=0., shade=.5)[k])
        some(0)          # alone first: helpers that load something once do so in peace
        with ThreadPoolExecutor(THREADS) as ex: list(ex.map(some, range(CHUNK, len(ys), CHUNK)))
        print("  %-8s %8d texels, %.2f mm each, %.1fs%s" % (g, m.sum(), np.median(mm[m]) * 1e3, time.time() - t0, "  NOT PAINTED YET" if f is plain else ""), flush=True)
    del mm; F = np.float32; cov = part > 0; col, ro, me, h, sh, ao = (np.asarray(L[k]) for k in ("col", "rough", "metal", "h", "shade", "occ")); N = unit(np.asarray(B.Nw, F)); N = bump(np.asarray(B.P, F), N, h.astype(F), cov).astype(F); ts = despeckle(to_ts(N, np.asarray(B.Nl, F), np.asarray(B.T, F), np.asarray(B.sg, F)).astype(F), cov); del N; c = col * (1 - sh * (1 - np.clip(ao * 1.1, 0, 1)))[..., None]
    if res > 2048:          # work big, deliver small
        k = res // 2048; w = cov.astype(np.float32); f = lambda a: cv2.resize((a * (w[..., None] if a.ndim == 3 else w)).astype(np.float32), (2048, 2048), interpolation=cv2.INTER_AREA) / (np.maximum(cv2.resize(w, (2048, 2048), interpolation=cv2.INTER_AREA), 1e-3)[..., None] if a.ndim == 3 else np.maximum(cv2.resize(w, (2048, 2048), interpolation=cv2.INTER_AREA), 1e-3)); c, ts, ro, me, ao = f(c), unit(f(ts)), f(ro), f(me), f(ao); cov = cv2.resize(w, (2048, 2048), interpolation=cv2.INTER_AREA) > .2
    _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(cov); i = np.zeros(l.max() + 1, np.int64); i[l[y, x]] = np.arange(len(y)); j = i[l[~cov]]; os.makedirs(out, exist_ok=True)
    def fill(a): a[~cov] = a[y[j], x[j]]; return a
    q = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); nm = out + "/Clown_%s_" % mat.capitalize(); z = np.zeros_like(q(ro)); put(nm + "BaseColor.png", fill(q(to_srgb(np.clip(c, .0015, .9))))[..., ::-1]); put(nm + "Normal.png", fill(q(ts * .5 + .5))[..., ::-1]); M = fill(np.dstack([q(me), q(np.clip(ao * 1.05, 0, 1)), q(me), q(1 - np.clip(ro, .1, 1))])); put(nm + "MetallicSmoothness.png", M); put(nm + "Occlusion.png", fill(q(np.clip(ao * 1.05, 0, 1)))); print("  %s written, %.1fs" % (mat, time.time() - t0), flush=True)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; o = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--")); only = o["only"].split(",") if "only" in o else None
    for mat in MATS:
        if not only or any(GROUPS[g][0] == mat for g in only): paint(mat, int(a[0]) if a else RES[mat], only, o.get("out", OUT))
