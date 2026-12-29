"""Paints the drifter: turns the baked geometry buffers into base colour, normal and metallic/occlusion/smoothness maps.
Dirt is placed by where it would come from (mud from the ground up, grease where hands go, sweat at the neck) and broken up by
noise in 3D, so it runs across seams and never repeats.

paint.py cloth|skin <resolution> [out folder]"""
from bake import *
import skin as SK
from sculpt import noise3, fbm, ss
SRC = os.path.join(os.path.dirname(HERE), "source_cc0", "polyhaven"); OUT = os.path.join(os.path.dirname(HERE), "textures", "drifter")
to_srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - .055)
def _turns(k):
    r = np.random.default_rng(k); o = []
    for _ in range(8): q, u = np.linalg.qr(r.normal(size=(3, 3))); o.append(q * np.sign(np.diag(u)))
    return o
TURN = _turns(12)
def fbm(p, octaves=4, seed=0, gain=.5):
    """layered noise for the cloth stains; every layer's grid is turned another way, so no stain gets straight edges along the body's axes"""
    p = np.asarray(p, float); r = 0; a = 1; s = 0
    for o in range(octaves): r = r + a * noise3(p @ TURN[(o + seed) % 8] * 2 ** o + 17.3 * o, seed + o); s += a; a *= gain
    return r / s
def lin(r, g, b): c = np.array([r, g, b]) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def mix(a, b, t): t = np.clip(t, 0, 1); t = t[:, None] if np.ndim(t) else t; return a + (np.asarray(b) - a) * t
def lum(c): return c @ np.array([.2126, .7152, .0722])

class Scan:
    """a scanned fabric as pure detail: brightness ratio and height, shrunk to the texel size so it cannot shimmer"""
    def __init__(self, name, size, mm, rot=False):
        f = {k: "%s/%s/%s_%s_2k.jpg" % (SRC, name, name, k) for k in ("diff", "albedo", "disp")}; d = cv2.imread(f["diff"] if os.path.exists(f["diff"]) else f["albedo"]).astype(np.float32)[..., ::-1] / 255; d = np.where(d <= .04045, d / 12.92, ((d + .055) / 1.055) ** 2.4).astype(np.float32); h = cv2.imread(f["disp"], cv2.IMREAD_UNCHANGED); h = (h if h.ndim == 2 else h[..., 0]).astype(np.float32); h = cv2.resize(h, (d.shape[1], d.shape[0]))
        l = d @ np.array([.2126, .7152, .0722], np.float32)
        def b(a, s):          # wide blur that wraps round, done on a small copy
            q = cv2.resize(a, (a.shape[1] // 8, a.shape[0] // 8), interpolation=cv2.INTER_AREA); n, m = q.shape; return cv2.resize(cv2.GaussianBlur(np.tile(q, (3, 3)), (0, 0), s / 8)[n - 1:2 * n + 1, m - 1:2 * m + 1], (a.shape[1] + 16, a.shape[0] + 16), interpolation=cv2.INTER_LINEAR)[8:8 + a.shape[0], 8:8 + a.shape[1]]
        r = l / np.maximum(b(l, 60), 1e-3); h = h - b(h, 60); h /= max(h.std(), 1e-6); tint = d / np.maximum(l[..., None], 1e-3); tint = tint / tint.reshape(-1, 3).mean(0)
        self.size = size; n = max(16, int(round(size / mm))); m = max(16, int(round(n * d.shape[0] / d.shape[1]))); q = (n, m) if n < d.shape[1] else (d.shape[1], d.shape[0]); S = lambda a: cv2.resize(a, q, interpolation=cv2.INTER_AREA); self.r, self.h, self.t = S(r), S(h), S(tint.astype(np.float32)); self.n, self.m = q; self.rot = rot
    def __call__(self, u, v):
        if self.rot: u, v = v, u
        x = np.mod(u / self.size * self.n, self.n).astype(np.float32); y = np.mod(-v / self.size * self.n, self.m).astype(np.float32); x, y = x[None], y[None]; g = lambda a: cv2.remap(np.concatenate([np.concatenate([a, a[:, :1]], 1), np.concatenate([a[:1], a[:1, :1]], 1)]), x, y, cv2.INTER_LINEAR)[0]
        o = [np.concatenate([g(a[:, i:i + 30000]) for i in (0,)]) if False else None for a in ()]; return self._long(g, u, v)
    def _long(self, g, u, v):
        # remap takes at most 32k columns: fold the list of points into a picture
        n = len(u); w = 4096; k = -(-n // w); pad = k * w - n; x = np.pad(np.mod(u / self.size * self.n, self.n), (0, pad)).reshape(k, w).astype(np.float32); y = np.pad(np.mod(-v / self.size * self.n, self.m), (0, pad)).reshape(k, w).astype(np.float32); wrap = lambda a: np.concatenate([np.concatenate([a, a[:, :1]], 1), np.concatenate([a[:1], a[:1, :1]], 1)]); f = lambda a: cv2.remap(wrap(a), x, y, cv2.INTER_LINEAR); return f(self.r).ravel()[:n], f(self.h).ravel()[:n], f(self.t).reshape(-1, 3)[:n]

def island_curvature(B, R, sig):
    """how strongly the finished surface bulges (+) or folds in (-) over a few millimetres, per texel (1/m)"""
    part = np.asarray(B.part); m = (part > 0).astype(np.float32); s = max(sig / B.mm, .8); den = cv2.GaussianBlur(m, (0, 0), s); N = np.empty((R, R, 3), np.float32)
    for k in range(3): N[..., k] = cv2.GaussianBlur(np.asarray(B.Nw[..., k], np.float32) * m, (0, 0), s) / np.maximum(den, 1e-4)
    out = np.zeros((R, R), np.float32); cnt = np.zeros((R, R), np.float32)
    for ax in (0, 1):
        a = [slice(None)] * 2; b = list(a); a[ax] = slice(0, -2); b[ax] = slice(2, None); c = list(slice(None) for _ in range(2)); c[ax] = slice(1, -1); a, b, c = tuple(a), tuple(b), tuple(c); dP = np.asarray(B.P[b]) - np.asarray(B.P[a]); l2 = (dP ** 2).sum(-1); ok = (part[a] == part[b]) & (part[a] > 0) & (l2 > 1e-12) & (l2 < (8 * B.mm) ** 2); k = ((N[b] - N[a]) * dP).sum(-1) / np.maximum(l2, 1e-12); out[c] += np.where(ok, k, 0); cnt[c] += ok
    return out / np.maximum(cnt, 1)

def finish(name, col, ts, met, occ, rough, part, R, out):
    """fill the space between the islands and write the maps"""
    cov = part > 0; _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(cov); i = np.zeros(l.max() + 1, np.int64); i[l[y, x]] = np.arange(len(y)); j = i[l[~cov]]; os.makedirs(out, exist_ok=True)
    def fill(a): a[~cov] = a[y[j], x[j]]; return a
    c = np.clip(to_srgb(col) * 255 + .5, 0, 255).astype(np.uint8); cv2.imwrite("%s/Drifter_%s_BaseColor.png" % (out, name), fill(c)[..., ::-1]); n = np.clip((ts * .5 + .5) * 255 + .5, 0, 255).astype(np.uint8); cv2.imwrite("%s/Drifter_%s_Normal.png" % (out, name), fill(n)[..., ::-1]); q = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); m = np.dstack([q(met), q(occ), np.zeros((R, R), np.uint8), q(1 - rough)]); cv2.imwrite("%s/Drifter_%s_MetallicOcclusionSmoothness.png" % (out, name), fill(m)[..., [2, 1, 0, 3]]); return c

# ---------------------------------------------------------------- where hands, mud and sweat have been
class Marks:
    """distance to lines drawn on the finished clothes"""
    def __init__(self): self.S = {}; self.T = {}
    def surf(self, n):
        if n not in self.S: self.S[n] = Surf(n)
        return self.S[n]
    def add(self, key, garment, piece, pts, n=40): self.T.setdefault(key, []).append(self.surf(garment).at(piece, resample(np.array(pts, float), n))[0])
    def near(self, key, P, r):
        if not isinstance(self.T[key], cKDTree): self.T[key] = cKDTree(np.concatenate(self.T[key]))
        d, _ = self.T[key].query(P, distance_upper_bound=3 * r, workers=4); return np.exp(-(np.where(np.isfinite(d), d, 9) / r) ** 2)
def marks(cache=HERE + "/cache/marks.pkl"):
    M = Marks(); L = D.JN.RISE; key = [os.path.getmtime(HERE + "/cache/%s.npz" % n) for n in ("jacket", "hoodie2", "jeans2")]
    if os.path.exists(cache):
        k, T = pickle.load(open(cache, "rb"))
        if k == key: M.T = T; return M
    for s, k in (("l", 1), ("r", -1)): f = "front_" + s; M.add("jpocket", "jacket", f, [(.044 * k, .222), (.226 * k, .222)]); M.add("jflap", "jacket", f, [(.070 * k, .462), (.133 * k, .452), (.196 * k, .462)]); M.add("jfront", "jacket", f, [(.004 * k, .02), (.004 * k, .50)], 90); M.add("jcorner", "jacket", f, [(.004 * k, .004), (.05 * k, .004)])
    for a in (1, -1): M.add("kang", "hoodie2", "front", [(.150 * a, .092), (.098 * a, .208)])
    fl = lambda p: -1 if p in ("front_l", "back_r") else 1
    for p in ("front_l", "front_r"): k = fl(p); M.add("npocket", "jeans2", p, [(.112 * k, L - .004), (.100 * k, L - .050), (.060 * k, L - .088), (.004 * k, L - .098)]); M.add("knee", "jeans2", p, [(.090 * k, -.40), (.170 * k, -.40)]); M.add("wipe", "jeans2", p, [(.060 * k, .02), (.075 * k, -.16)])
    for p in ("back_l", "back_r"): k = fl(p); M.add("bpocket", "jeans2", p, [(.092 * k, .150), (.228 * k, .150)]); M.add("seat", "jeans2", p, [(.130 * k, .02), (.180 * k, .02)])
    pickle.dump((key, M.T), open(cache, "wb")); return M

# ---------------------------------------------------------------- palette (sRGB)
C = dict(canvas=lin(82, 69, 50), canvas_fade=lin(128, 111, 85), canvas_dark=lin(40, 33, 24), cord=lin(66, 47, 34), cord_fade=lin(112, 88, 66), fleece=lin(77, 76, 78), fleece_fade=lin(112, 110, 109), denim=lin(49, 58, 77), denim_fade=lin(112, 124, 142), denim_dark=lin(26, 31, 43), rust=lin(74, 45, 36), rust_fade=lin(106, 77, 63), leather=lin(50, 34, 24), leather_worn=lin(122, 100, 78), rubber=lin(33, 31, 29), mud=lin(80, 65, 49), mud_dry=lin(118, 105, 88), dust=lin(128, 113, 92), grease=lin(27, 23, 19), soot=lin(40, 36, 32), tan=lin(160, 134, 92), gold=lin(158, 116, 62), bone=lin(150, 140, 122), brass=lin(142, 122, 86))

def layer(B, R, new=False):
    f = lambda n, c: np.lib.format.open_memmap("%s/p_%s.npy" % (B.dir, n), "w+", np.float32, (R, R) + ((c,) if c > 1 else ())) if new else np.load("%s/p_%s.npy" % (B.dir, n), mmap_mode="r+"); return f("col", 3), f("ro", 1), f("met", 1), f("wv", 1)
def paint_cloth(R, out, only=None):
    t0 = time.time(); B = Buffers("cloth", R); codes = CODE; s, _ = pickle.load(open(HERE + "/cache/game.pkl", "rb"))["atlas"]["cloth"]; B.mm = mm = 1 / s / R; part = np.asarray(B.part); 
    if only == ["init"]: layer(B, R, True); np.save(B.dir + "/k1.npy", island_curvature(B, R, .0011)); np.save(B.dir + "/k2.npy", island_curvature(B, R, .0055)); marks(); return
    if only == ["finish"]: return finish_cloth(B, R, out)
    k1, k2 = (np.load(B.dir + "/k%d.npy" % i, mmap_mode="r") for i in (1, 2))
    SC = dict(jacket=Scan("rough_linen", .72, mm), jeans=Scan("denim_fabric_04", 1.15, mm), hoodie=Scan("jogging_melange", .74, mm), knit=Scan("knitted_fleece", .36, mm), leather=Scan("brown_leather", .26, mm)); M = marks(); P_ = B.P; rng = np.random.default_rng(0)
    col, ro, met, wv = layer(B, R); step = 1 << 19; name = {v: k for k, v in codes.items()}
    for cd in np.unique(part[part > 0]):
        nm = name[cd]
        if only and nm not in only: continue
        ys, xs = np.nonzero(part == cd)
        for i in range(0, len(ys), step):
            y, x = ys[i:i + step], xs[i:i + step]; g = lambda a: np.asarray(a[y, x], np.float32); X = dict(P=g(B.P).astype(float), q=g(B.q).astype(float), N=g(B.Nw).astype(float), h=g(B.h), ao=lift(g(B.ao)), thread=g(B.thread), gap=g(B.gap), rub=g(B.rub), tone=g(B.tone), mat=g(B.mat).astype(int), k1=k1[y, x], k2=k2[y, x]); c, r, m, w = PAINT[nm](X, SC, M, mm); col[y, x] = np.clip(c, .0025, .85); ro[y, x] = np.clip(r, .12, .98); met[y, x] = m; wv[y, x] = w
        print("  %-9s %.1fs" % (nm, time.time() - t0), flush=True)
    [a.flush() for a in (col, ro, met, wv)]
def finish_cloth(B, R, out):
    t0 = time.time(); part = np.asarray(B.part); mm = B.mm; col, ro, met, wv = (np.asarray(a) for a in layer(B, R)); occ = lift(np.asarray(B.ao, np.float32)); ts = np.asarray(B.ts).copy(); gy, gx = np.gradient(wv, mm); same = np.ones((R, R), bool)
    for ax in (0, 1): d = part != np.roll(part, 1, ax); same &= ~d & ~np.roll(d, -1, ax)
    ts[..., 0] -= np.where(same, gx, 0) * ts[..., 2]; ts[..., 1] += np.where(same, gy, 0) * ts[..., 2]; ts = unit(ts); finish("Cloth", col, ts, met, np.clip(occ, 0, 1), ro, part, R, out); print("cloth painted %.1fs" % (time.time() - t0))

# ---------------------------------------------------------------- one function per material: colour, roughness, metal, weave height
def field(P, seed): return fbm(P * 3.3, 3, seed), fbm(P * (11, 11, 8), 4, seed + 3), fbm(P * 42, 3, seed + 7), fbm(P * 150, 2, seed + 11)
def org(P, freq, seed, octaves=5, warp=1.1):
    """stain-like shapes: noise whose own coordinates are bent by more noise, so no grid shows through"""
    Q = P * freq; w = np.stack([fbm(Q * .7 + 9.1 * k, 3, seed + 3 * k) for k in range(3)], 1); return fbm(Q + warp * w, octaves, seed + 11, .56)
def wear(X, a=1.0): return np.clip(.65 * X["rub"] + .50 * ss((X["k1"] - 60) / 420) + .55 * ss((X["k2"] - 8) / 60), 0, 1) * a          # edges, seams and the crests of folds rub pale
def crook(X): return np.clip(.60 * ss((-X["k1"] - 60) / 420) + .70 * ss((-X["k2"] - 8) / 60) + .5 * X["gap"], 0, 1)                 # valleys and gaps collect dirt
def lift(a): return np.where(a < .35, .20 + a * (.15 / .35), a)          # where two layers of cloth touch, no light at all is measured; that would show as black specks
def shade(c, X, a=.42): return c * (1 - a + a * np.clip(X["ao"] * 1.12, 0, 1))[:, None] * (1 - .35 * X["gap"])[:, None]
def dirt(c, r, col, k, cover=.85, rough=None):
    """dirt darkens the cloth first, then covers it"""
    k = np.clip(k, 0, 1); c = c * (1 - .38 * k)[:, None]; c = c + (np.asarray(col) - c) * (cover * k ** 1.25)[:, None]; return c, (r if rough is None else r + (rough - r) * k)
def splat(P, seed, cell=.020, prob=.7, rmin=.0006, rmax=.0080, power=4.2, soft=.35):
    """irregular drops: round ones, bent by noise at two sizes"""
    Q = P + .0034 * np.stack([noise3(P @ TURN[k] * 170, seed + k) for k in (1, 2, 3)], 1) + .0013 * np.stack([noise3(P @ TURN[k] * 480, seed + k) for k in (4, 5, 6)], 1) + .0005 * np.stack([noise3(P @ TURN[k % 8] * 1300, seed + k) for k in (7, 8, 9)], 1); return kit.drops(Q, cell, prob, rmin, rmax, power, soft, seed)
def mud(X, F, top, soft, seed, amount=1.0):
    """walked-in mud: (damp stain that climbs the cloth, dried crumbs and splashes). A splash is crumbled off in places and sits in a wider, darker damp spot"""
    b, m, s, f = F; P = X["P"]; z = P[:, 2]; g = ss((top - z + .070 * m + .050 * b + .022 * s) / soft); low = ss((top * .40 - z + .034 * m + .030 * s) / (top * .36)); grain = fbm(P * 270, 3, seed + 2); crust = low * ss((.75 * grain + .45 * s + .40 * f + 1.60 * low - .72) / .60); sp, rn = splat(P, seed + 40); far = ss((top * 1.9 - z) / (top * 1.3)); sp = sp * ss((far - rn) / .12 + .5) * far ** .5; wet, rw = splat(P, seed + 40, rmin=.0009, rmax=.0122, soft=.95); wet = wet * ss((far - rw) / .12 + .5) * far ** .5; sp = sp * (.30 + .70 * ss((.9 * grain + .5 * f + .42) / .6)); fine, r2 = splat(P, seed + 50, .009, .8, .0003, .0022, 3.0, .5); fine = fine * ss((far * .9 - r2) / .2 + .5)
    return amount * np.clip(.78 * g + .50 * wet + .25 * sp + .4 * fine, 0, 1), amount * np.clip(crust + .56 * sp + .40 * fine, 0, 1)
def thread(c, r, X, base, k=.45): t = np.clip(X["thread"], 0, 1) * (1 - .15 * X["gap"]); d = mix(np.tile(base, (len(c), 1)), C["grease"], k * (.5 + .5 * fbm(X["P"] * 60, 2, 5))); return mix(c, d, t * .92), r + (.75 - r) * t

def canvas(X, SC, M, mm, sleeve=False):
    F = b, m, s, f = field(X["P"], 101); q = X["q"]; w, h, _ = SC["jacket"](q[:, 0], q[:, 1]); n = len(q); up = X["N"][:, 2]; z = X["P"][:, 2]; W = wear(X); fade = np.clip(.20 + .26 * b + .17 * m + .36 * ss((up - .15) / .6) + .85 * W * (.55 + .6 * ss(s + .4)), 0, 1); c = mix(np.tile(C["canvas"], (n, 1)), C["canvas_fade"], fade); c = mix(c, C["canvas_dark"], .55 * crook(X) + .20 * ss((-m - .05) / .4)); c *= (w ** .72)[:, None]
    if sleeve: el = ss(X["tone"]); c = mix(c, C["cord"] * 1.25, .62 * el); c = mix(c, C["dust"], el * .38 * ss((s + .25) / .5))
    r = np.full(n, .90); near = M.near; gr = np.zeros(n); wrist = np.zeros(n)
    if sleeve: v = q[:, 1]; wrist = ss((.095 - v + .030 * m) / .080); gr = .72 * wrist * (.45 + .75 * ss((s + .5) / .8)) + .30 * np.exp(-((v - .14) / .10) ** 2) * ss((-s + .1) / .5)
    else: gr = .80 * near("jpocket", X["P"], .036) * (.22 + .95 * ss((org(X["P"], 11, 333) + .10) / .38)) + .60 * near("jflap", X["P"], .024) + .66 * near("jfront", X["P"], .030) + .50 * near("jcorner", X["P"], .070)
    gr = np.clip(gr * (.60 + .85 * ss((m + .50) / .8)) + .58 * ss((org(X["P"], 6.5, 301) + .02) / .36) * (.55 + .45 * ss((s + .5) / .9)) + .22 * ss((org(X["P"], 26, 320) - .02) / .34), 0, 1); c, r = dirt(c, r, C["grease"], gr, .84, .66)
    du = np.clip(.30 * ss((up - .1) / .7) + .55 * ss((b + .15 * s - .05) / .35), 0, 1) * ss((s + .8 * f + .15) / .6); c = mix(c, C["dust"], .34 * du)
    a, k = mud(dict(X, P=X["P"] - (0, 0, .78)), F, .22, .15, 7, .66); c, r = dirt(c, r, C["mud"], a * .85, .80, .93); c = mix(c, C["mud_dry"], .70 * k)
    st = org(X["P"], 4.6, 340) + .04 * f; c = c * (1 - .20 * ss((st - .20) / .05) - .22 * np.exp(-((st - .205) / .014) ** 2) * ss((m + .5) / .7))[:, None]          # old water stains with a darker rim
    sp, rn = splat(X["P"], 19, .034, .55, .0008, .0120, 4.5, .30); c, r = dirt(c, r, C["soot"], sp * (.25 + .5 * rn) * ss((b + m + .35) / .5), .62, .78)
    c, r = thread(c, r, X, C["tan"]); return shade(c, X), r + .02 * h * .3, 0, .00011 * h * (1 - .5 * gr)

def cord(X, SC, M, mm):
    F = b, m, s, f = field(X["P"], 131); n = len(b); r = np.full(n, .92); rib = ss((X["h"] - .0001) / .0006) if mm < .0012 else np.full(n, .5); c = mix(np.tile(C["cord"], (n, 1)), C["cord_fade"], .20 + .45 * wear(X) * (.6 + .5 * s) + .25 * rib * ss(s + .5) + .12 * b); c *= (.55 + .55 * rib)[:, None]; c, r = dirt(c, r, C["grease"], .30 + .35 * ss((m + .2) / .6), .55, .74); c = mix(c, C["dust"], .24 * ss((s + .5 * f + .8 * m + .30) / 1.1)); c, r = thread(c, r, X, C["tan"]); return shade(c, X), r, 0, .00005 * noise3(X["q"].repeat(1, 0) @ np.array([[900., 0, 0], [0, 900., 0]]), 3)

def fleece(X, SC, M, mm, hood=False):
    F = b, m, s, f = field(X["P"], 151); q = X["q"]; w, h, t = SC["hoodie"](q[:, 0], q[:, 1]); n = len(b); up = X["N"][:, 2]; z = X["P"][:, 2]; fade = np.clip(.18 + .22 * b + .15 * m + .30 * ss((up - .1) / .6) + .55 * wear(X), 0, 1); c = mix(np.tile(C["fleece"], (n, 1)), C["fleece_fade"], fade); c *= np.clip(1 + 1.9 * (w - 1), .45, 1.7)[:, None] * (1 + .5 * (t - 1)); fl = noise3(np.c_[q[:, 0] * 210, q[:, 1] * 620, q[:, 0] * 0], 21); c *= (1 + .20 * ss((fl - .35) / .3) - .20 * ss((-fl - .35) / .3))[:, None]; r = np.full(n, .94)
    pill = ss((noise3(np.c_[q * 480, q[:, :1] * 0], 23) - .55) / .15) * ss((m + .2) / .5); c = mix(c, C["fleece_fade"], .35 * pill)
    if hood: gr = .30 * ss((m - .02) / .35) + .20 * X["rub"]; sweat = np.zeros(n)
    else:
        neck = ss((z - 1.415 + .030 * m + .016 * s) / .060) * (X["P"][:, 1] < .02); sweat = np.clip(neck, 0, 1); belly = np.exp(-(((X["P"][:, 0] - .02) / .11) ** 2 + ((z - 1.18) / .10) ** 2)) * (X["P"][:, 1] < 0); gr = .85 * M.near("kang", X["P"], .024) + .55 * belly * ss((m + .15) / .5) + .55 * ss((1.045 - z + .02 * m) / .05) * (np.abs(X["P"][:, 0]) < .3) + .75 * (np.abs(X["P"][:, 0]) > .42)
    gr = np.clip(gr * (.55 + .8 * ss((s + .5) / .8)) + .52 * ss((org(X["P"], 7.5, 360) - .00) / .36), 0, 1); c, r = dirt(c, r, C["grease"], .92 * gr, .76, .74); edge = np.exp(-((sweat - .42) / .16) ** 2); c = mix(c, np.array([.055, .046, .036]), .50 * sweat); c = mix(c, C["dust"], .28 * edge); r = r - .14 * sweat
    c = mix(c, C["dust"], .22 * ss((b + .6 * s - .05) / .5)); sp, rn = splat(X["P"], 29, .040, .45, .001, .013, 4.0, .30); c, r = dirt(c, r, C["mud"], sp * (.25 + .5 * rn), .7, .9); ey = X["mat"] == 3; c[ey] = C["brass"] * .55; r[ey] = .5; ho = X["mat"] == 4; c[ho] = (.0035, .0032, .0030); r[ho] = .95; c, r = thread(c, r, X, C["fleece_fade"] * .9, .3); return shade(c, X), r, np.where(ey, .8, 0), .00016 * h * ~ey

def kicked(P, F, seed):
    """mud his own boots throw up: a dense spray of fine drops low down, thinning out below the knee, hardly any big ones"""
    b, m, s, f = F; z = P[:, 2]; Q = P * (1, 1, .60); thick = ss((.44 - z + .05 * m) / .40) * (.30 + .70 * ss((m + .8 * b + .25) / .5)); o = np.zeros(len(P))          # drops run upwards
    for i, (cell, prob, lo, hi, pw, k) in enumerate(((.0080, .80, .0003, .0013, 3.0, 1.0), (.0150, .60, .0005, .0028, 3.6, .80), (.0380, .40, .0012, .0068, 5.0, .42))): d, r = splat(Q, seed + 10 * i, cell, prob, lo, hi, pw, .30); o = np.maximum(o, d * ss((thick * k - r) / .06 + .5))
    return o

def denim(X, SC, M, mm):
    """indigo worn off where he kneels, sits and rubs, and left in seams, folds and between the legs. Filthy thighs, muddy knees and hems"""
    P = X["P"]; F = b, m, s, f = field(P, 171); q = X["q"]; w, h, t = SC["jeans"](q[:, 0], q[:, 1]); n = len(b); z = P[:, 2]; o = np.zeros(n); fine = ss((.00125 - mm) / .0005); u, v = q[:, 0], q[:, 1]
    slub = .6 * noise3(np.c_[u * 1100, v * 34, o], 35) + .5 * noise3(np.c_[u * 480, v * 14, o + 3], 36); tw = np.sin(2 * np.pi * (u * .84 + v * .54 + .00022 * noise3(np.c_[u * 260, v * 60, o], 37)) / .00155) * (.65 + .5 * noise3(np.c_[u * 300, v * 90, o + 7], 38)) * fine          # yarns of uneven thickness run along the leg, the twill's fine ribs slant across them
    th = np.exp(-(((z - .74) / .17) ** 2)) * ss(-X["N"][:, 1] * 1.4); kn = M.near("knee", P, .085); se = M.near("seat", P, .085); W = wear(X); C_ = crook(X); between = ss(-X["N"][:, 0] * np.sign(P[:, 0]) * 1.5 - .35) * ss((z - .42) / .2) * ss((.90 - z) / .08)
    fade = np.clip(.10 + .50 * th + .56 * kn + .46 * se + .18 * b + .12 * m + .95 * W * (.55 + .5 * ss(s + .5)) - .30 * between, 0, 1); c = mix(np.tile(C["denim"], (n, 1)), C["denim_fade"], fade); c = mix(c, C["denim_dark"], np.clip(.72 * C_ - .2 * fade + .34 * between, 0, 1)); c *= np.clip(1 + .70 * (w - 1) + .085 * slub + .085 * tw, .6, 1.5)[:, None]; r = np.full(n, .90)
    tone = np.clip(X["tone"], 0, 1); cloth = X["mat"] == 0; pale = mix(np.tile(C["denim_fade"] * 1.12, (n, 1)), C["bone"] * .80, ss((tone - .55) / .35)); c = np.where(cloth[:, None], mix(c, pale, np.clip(1.35 * tone, 0, .92)), c); hole = X["mat"] == 5
    skin = mix(np.tile(lin(116, 86, 70), (n, 1)), lin(58, 46, 38), .34 + .56 * ss((s + .7 * m + .3) / .8)); c[hole] = mix(skin * (1 - .88 * X["gap"])[:, None], C["bone"] * (.80 + .16 * f)[:, None], X["thread"])[hole]; r[hole] = .72 + .2 * X["thread"][hole]
    gr = .80 * M.near("npocket", P, .026) + .60 * M.near("bpocket", P, .024) + .95 * M.near("wipe", P, .074) * ss((s + .9 * m + .42) / .55); gr = np.clip(gr * (.5 + .7 * ss((s + .4) / .8)) + .30 * ss((m - .10) / .3) + .44 * th * ss((org(P * (1, 1, .55), 6.0, 377) + .05) / .30), 0, 1) * ~hole; c, r = dirt(c, r, C["grease"], .66 * gr, .66, .80)
    kd = kn * ss((s * .8 + m * .8 + .42) / .6) * ~hole; c, r = dirt(c, r, C["mud"], .78 * kd, .72, .93); c = mix(c, C["mud_dry"], .26 * kd * ss((f + s) / .5)); o1 = org(P * (1, 1, .62), 8.0, 380); c = mix(c, C["mud"] * (1.00 + .25 * s)[:, None], (.08 + .34 * ss((o1 + .10) / .62)) * ~hole); c, r = dirt(c, r, C["grease"], .30 * ss((org(P * (1, 1, .7), 15, 399) - .04) / .40), .55, .85)
    g = ss((.360 - z + .070 * m + .050 * b + .022 * s) / .26); low = ss((.150 - z + .036 * m + .030 * s) / .130); grain = fbm(P * 270, 3, 11); crust = low * ss((.75 * grain + .45 * s + .40 * f + 1.60 * low - .78) / .60); sp = kicked(P, F, 49); a = np.clip(.74 * g + .45 * sp, 0, 1); k = np.clip(crust, 0, 1)
    c = mix(c, C["mud"] * (1 + .25 * s)[:, None] * (1 - .20 * C_)[:, None], .86 * a * (1 - .35 * np.clip(tone * 1.6 - .5, 0, 1))); r = r + (.95 - r) * a; c = mix(c, C["mud"] * (.80 + .20 * f)[:, None], .82 * sp); c = mix(c, C["mud_dry"] * (.92 + .30 * f)[:, None], .74 * k)
    c, r = thread(c, r, dict(X, thread=X["thread"] * ~hole), C["gold"], .5); return shade(c, X), r, 0, (.00010 * h + .000045 * tw + .000035 * slub) * ~hole * (1 - .6 * k) + .00020 * k * (.7 + .5 * f) + .00010 * sp

def leather(X, SC, M, mm):
    """dark oiled leather: dull all over, rubbed pale and scratched where it knocks against things, dust in the creases, dried mud only along the welt"""
    P = X["P"]; F = b, m, s, f = field(P * 1.6, 191); q = np.abs(X["N"]) ** 3; q /= q.sum(1, keepdims=True); u = [SC["leather"](P[:, a], P[:, c_]) for a, c_ in ((1, 2), (0, 2), (0, 1))]; w = sum(q[:, k] * u[k][0] for k in range(3)); h = sum(q[:, k] * u[k][1] for k in range(3)); n = len(b); z = P[:, 2]; W = wear(X)
    l = np.c_[np.abs(P[:, 0]), P[:, 1]] - BT.ORG; x, y = l @ BT.RT, l @ BT.FW; tongue = X["mat"] == 2; ey = X["mat"] == 3; over = z - BT.welt(np.clip(y, 0, .2825))
    toe = ss((y - .238 + .010 * m) / .030) * ss((.060 - z + .008 * s) / .026); heel = ss((.016 - y + .008 * m) / .018) * ss((.075 - z) / .03); ball = np.exp(-((y - .190) / .034) ** 2) * ss((np.abs(x) - .040) / .012) * ss((.052 - z) / .02); knock = np.clip(toe + .8 * heel + .7 * ball, 0, 1)
    lines = sum(ss((noise3(np.c_[(P @ np.array(d)) * 1500, (P @ np.array(e)) * 90, P @ np.array(d) * 7], 60 + i) - .30) / .22) * ss((noise3(P * 95, 70 + i) + .05) / .35) for i, (d, e) in enumerate((((.3, .2, .93), (.9, -.4, .1)), ((.75, .1, -.65), (.6, .3, .74)), ((-.2, .5, .85), (.8, .55, -.1)))))          # scratches, in three directions
    fade = np.clip(.06 + .14 * b + .10 * m, 0, 1); c = mix(np.tile(C["leather"], (n, 1)), C["leather_worn"], fade); pale = np.clip(knock * (.22 + .50 * ss((s + .8 * m + .10) / .5) + .45 * np.clip(lines, 0, 1)) + .16 * np.clip(lines, 0, 1) + .55 * W * ss((s + .8 * m + .45) / .8), 0, 1); c = mix(c, C["leather_worn"], .86 * pale); c *= (w ** .8)[:, None]
    r = .74 + .05 * s + .08 * pale; shine = toe * ss((.4 * m - s - .05) / .3) * (1 - np.clip(lines, 0, 1)); r = r - .16 * shine; dark = crook(X); c = mix(c, C["grease"], .72 * dark); c[tongue] *= .60; r = np.where(tongue, .84, r)
    film = np.clip(.62 * ss((.030 - over + .014 * m + .010 * s) / .026) + .20 * ss((X["N"][:, 2] - .3) / .5) * ss((org(P, 16, 440) + .15) / .4) + .34 * dark * ss((.090 - z) / .04) * ss(s + .7), 0, 1); c = mix(c, C["mud"] * 1.08, .70 * film); r = r + (.93 - r) * film
    cake = np.clip(np.exp(-(np.maximum(over - .0015, 0) / (.0042 + .0030 * np.clip(m + .4 * s, -.6, 1))) ** 2) * ss((m + .8 * s + .60) / .6) + .5 * ss((.012 - over) / .008) * ss((s + .7 * f - .05) / .35), 0, 1) * (over < .03); c = mix(c, C["mud_dry"] * (.92 + .22 * f)[:, None], .80 * cake); r = r + (.95 - r) * cake
    c[ey] = C["brass"] * .42; r = np.where(ey, .50, r); c, r = thread(c, r, X, C["tan"], .6); return shade(c, X), r, np.where(ey, .85, 0), .00010 * h * (1 - .6 * cake) * (1 - .5 * dark) - .00006 * np.clip(lines, 0, 1) * knock + .00022 * cake * (.7 + .5 * f)

def rubber(X, SC, M, mm):
    """dark rubber with scuffed edges; one tone of dried mud, only on the lowest centimetre, in the grooves and on top of the welt"""
    P = X["P"]; F = b, m, s, f = field(P * 1.8, 211); n = len(b); tread = X["mat"] == 7; z = P[:, 2]; c = np.tile(C["rubber"], (n, 1)) * (1 + .16 * s + .10 * f)[:, None]; r = np.full(n, .86); c = mix(c, lin(92, 84, 74), .42 * wear(X) * ~tread * ss((s + .7 * m + .4) / .7))
    low = ss((.0105 - z + .0060 * m + .0035 * s) / .0060); up = ss((X["N"][:, 2] - .25) / .4); k = np.clip(.12 + .62 * low * ss((m + .8 * s + .75) / .7) + .55 * up * ss((s + .7 * m + .50) / .7) + .50 * X["gap"] * ss((m + .5) / .5), 0, 1); k = np.where(tread, .35 + .60 * ss((.003 - X["h"]) / .002), k)
    c = mix(c, C["mud"] * (1.12 + .16 * f)[:, None], .74 * k); r = r + (.95 - r) * k; c, r = thread(c, r, X, C["tan"] * .8, .7); return shade(c, X), r, 0, .00012 * f + .00015 * k * s

def beanie(X, SC, M, mm):
    F = b, m, s, f = field(X["P"], 231); q = X["q"]; n = len(b); cuff = X["tone"] > .5; w, h, _ = SC["knit"](q[:, 0], q[:, 1]); top = ss((X["h"] - np.where(cuff, -.0002, -.0001)) / .0009); fade = np.clip(.22 + .12 * b + .12 * m + .32 * top + .55 * X["rub"] + .20 * ss((X["N"][:, 2] - .2) / .6), 0, 1); c = mix(np.tile(C["rust"], (n, 1)), C["rust_fade"], fade); c *= (.62 + .46 * top)[:, None] * np.clip(1 + .7 * (w - 1), .6, 1.5)[:, None]; fuzz = noise3(np.c_[X["P"] * 900], 41); c *= (1 + .10 * fuzz)[:, None]; r = np.full(n, .95)
    P = X["P"]; o1 = org(P, 11, 420); o2 = org(P, 24, 422); fr = np.exp(-(P[:, 0] / .085) ** 2) * ss((.012 - P[:, 1]) / .055) * cuff; edge = cuff * np.exp(-((P[:, 2] - 1.772 - .010 * b) / .016) ** 2); gr = np.clip(.26 + .62 * fr * ss((m + .8 * s + .65) / .8) + .40 * edge * ss((s + .5) / .7) + .66 * ss((o1 + .04) / .40) + .26 * ss((o2 - .02) / .32) + .45 * X["gap"], 0, 1); c, r = dirt(c, r, C["grease"], .80 * gr, .62, .80)
    st = org(P, 7.5, 424) + .03 * f; c = c * (1 - .20 * ss((st - .16) / .05) - .20 * np.exp(-((st - .165) / .016) ** 2) * ss((m + .5) / .7))[:, None]; c = mix(c, C["dust"], (.10 + .24 * ss((org(P, 9, 426) + .34 + .22 * s + .10 * f) / 1.0) * (.55 + .45 * ss((X["N"][:, 2] + .1) / .6))) * (.55 + .60 * top)); c = c * (1 - .10 * ss((-o2 - .05) / .3))[:, None]; pill = ss((noise3(X["P"] * 420, 43) - .58) / .14) * ss((m + .3) / .5); c = mix(c, C["rust_fade"] * 1.05, .20 * pill); return shade(c, X), r, 0, .00010 * h + .00005 * fuzz

def plain(base, rough=.92, metal=0.0, worn=None, gr=.4, amp=.00008):
    def f(X, SC, M, mm):
        q = np.c_[X["q"] * 1.0, np.full(len(X["q"]), .3)]; m, s = fbm(q * 14, 3, 5), fbm(q * 90, 3, 9); n = len(q); c = np.tile(base, (n, 1)) * (1 + .22 * m + .14 * s)[:, None]; r = np.full(n, rough)
        if worn is not None: c = mix(c, worn, ss((X["h"] - .0001) / .0003) * (.5 + .5 * ss(s + .5)))
        c, r = dirt(c, r, C["grease"], gr * ss((s + .5) / .8), .7); c = c * np.clip(X["ao"], 0, 1)[:, None]; return c, r, metal * (1 - .6 * gr * ss((s + .5) / .8)), amp * noise3(q * 900, 3)
    return f
def frayed(X, SC, M, mm):
    """loose thread ends: undyed cotton, grey with dirt near the cloth, muddy at the trousers"""
    u, v = X["q"][:, 0], X["q"][:, 1]; o = np.zeros(len(u)); leg = u < .020; k = np.floor((u + .0002 * np.sin(v * 900)) / .0009); a, b = D.hash1(k, 3), D.hash1(k, 5); c = np.where(leg[:, None], mix(np.tile(C["denim_fade"], (len(u), 1)), C["bone"] * .95, .25 + .75 * a), mix(np.tile(C["canvas_fade"], (len(u), 1)), C["bone"] * .80, .65 * a)); s = noise3(np.c_[u * 500, v * 120, o], 5); c = c * (.80 + .36 * b)[:, None]; c = mix(c, C["mud"] * (.9 + .3 * b)[:, None], np.where(leg, .62, .34) + .30 * s - .16 * ss((v - .004) / .010)); c = c * (.72 + .28 * ss((v - .001) / .006))[:, None]; return c, np.full(len(u), .95), 0, 0 * u
PAINT = dict(fray=frayed, jacket=canvas, sleeve=lambda *a: canvas(*a, sleeve=True), collar=cord, hoodie=fleece, hood=lambda *a: fleece(*a, hood=True), jeans=denim, boot=leather, sole=rubber, hat=beanie, lining=plain(lin(62, 53, 45)), lining_g=plain(lin(60, 59, 60)), lining_d=plain(lin(96, 100, 106), gr=.7), hood_in=plain(lin(80, 78, 78), gr=.45), button=plain(C["brass"] * .62, .46, .85, C["brass"] * 1.2, .7, .00002), string=plain(lin(128, 120, 106), gr=.75), lace=plain(lin(112, 98, 78), gr=.75))

# ---------------------------------------------------------------- skin
def paint_skin(R, out, only=None):
    t0 = time.time(); B = Buffers("skin", R); codes = CODE; s, _ = pickle.load(open(HERE + "/cache/game.pkl", "rb"))["atlas"]["skin"]; mm = 1 / s / R; part = np.asarray(B.part)
    if only == ["init"]: layer(B, R, True); return
    col, ro, _, _ = layer(B, R); step = 1 << 19
    for nm, cd in codes.items():
        if only and nm not in only: continue
        ys, xs = np.nonzero(part == cd)
        for i in range(0, len(ys), step):
            y, x = ys[i:i + step], xs[i:i + step]; g = lambda a: np.asarray(a[y, x], np.float32)
            if nm[:3] == "eye":
                q = g(B.q).astype(float); c = FC_eye(q, 0 if nm[-1] == "l" else 1); up = np.sin(q[:, 0]) * np.sin(q[:, 1]); c = c * (1 - .72 * ss((up + .11) / .36) - .18 * ss((-up - .22) / .3))[:, None]; col[y, x] = c; ro[y, x] = np.where(np.degrees(q[:, 0]) < 31, .06, .20)
            elif nm in ("tooth", "gum", "tongue"): c, r = SK.wet(nm, g(B.P).astype(float), g(B.ao).astype(float), g(B.gap).astype(float), g(B.rub).astype(float)); col[y, x] = c; ro[y, x] = r
            else:
                c, r = SK.colour("head" if nm == "head" else "hand", g(B.rest).astype(float), g(B.h), g(B.ao), g(B.gap), g(B.rub), -1 if nm == "hand_r" else 1)
                if nm == "head":          # past the line where the lips meet the skin turns wet
                    w = g(B.thread).astype(float); i_ = np.nonzero(w > .40)[0]
                    if len(i_): c2, r2 = SK.wet("lining", g(B.P)[i_].astype(float), g(B.ao)[i_].astype(float), 0, 0); m_ = ss((w[i_] - .43) / .16); c[i_] = c[i_] * (1 - m_[:, None]) + c2 * m_[:, None]; r[i_] = r[i_] * (1 - m_) + r2 * m_
                col[y, x] = c; ro[y, x] = r
        print("  %-7s %.1fs" % (nm, time.time() - t0), flush=True)
    if only and "finish" not in only: [a.flush() for a in (col, ro)]; return
    col, ro = np.array(col), np.array(ro); d = np.load(HERE + "/cache/skin_uv_head.npz"); x = np.load(HERE + "/cache/head_hi.npz")["co"].astype(float); im = SK.head_hair(x, d["t"], d["U"].astype(float), R, mm); m = part == codes["head"]; hh = np.zeros((R, R), np.float32); 
    root = cv2.GaussianBlur(np.clip(sum(im.values()), 0, 1), (0, 0), max(.8, .0009 / mm))
    col = np.where(m[..., None], col * (1 - .30 * np.clip(root * 1.4, 0, 1))[..., None], col)
    for k in ("grey", "mid", "dark"): a = np.where(m, im[k], 0); col = col * (1 - a[..., None]) + np.array(SK.HAIR[k], np.float32) * a[..., None]; hh += a
    ro = np.where(m, np.minimum(ro + .13 * np.clip(hh, 0, 1), .93), ro); hh = cv2.GaussianBlur(np.clip(hh, 0, 1), (0, 0), .7); ts = np.asarray(B.ts).copy(); gy, gx = np.gradient(hh * .00007, mm); ts[..., 0] -= np.where(m, gx, 0); ts[..., 1] += np.where(m, gy, 0); ts = unit(ts); finish("Skin", col, ts, np.zeros((R, R), np.float32), np.clip(np.asarray(B.ao, np.float32), 0, 1), ro, part, R, out); print("skin painted %.1fs" % (time.time() - t0))

def FC_eye(q, seed):
    import face; c = face.eye_colour(q[:, 0], q[:, 1], seed); d = np.degrees(q[:, 0]); g = lum(c)[:, None]; ir = ss((29 - d) / 2); c = c * (1 - .52 * ir)[:, None] + g * (.52 * ir)[:, None]; return c * np.where(ir[:, None] > .5, .46, np.array([.62, .56, .51]))

if __name__ == "__main__":
    a = sys.argv; R = int(a[2]); (paint_cloth if a[1] == "cloth" else paint_skin)(R, a[3] if len(a) > 3 else OUT, a[4:] or None)
