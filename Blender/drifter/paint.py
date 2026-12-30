"""Paints the drifter: turns the baked geometry buffers into base colour, normal and metallic/occlusion/smoothness maps.
Dirt is placed by where it would come from (mud from the ground up, grease where hands go, sweat at the neck) and broken up by
noise in 3D, so it runs across seams and never repeats.

paint.py cloth|skin <resolution> [out folder]"""
from bake import *
import skin as SK, fringe as FG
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

def finish(name, col, ts, met, occ, rough, part, R, out, alpha=None):
    """fill the space between the islands and write the maps"""
    cov = part > 0; _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(cov); i = np.zeros(l.max() + 1, np.int64); i[l[y, x]] = np.arange(len(y)); j = i[l[~cov]]; os.makedirs(out, exist_ok=True)
    def fill(a): a[~cov] = a[y[j], x[j]]; return a
    c = np.clip(to_srgb(col) * 255 + .5, 0, 255).astype(np.uint8); fill(c); cv2.imwrite("%s/Drifter_%s_BaseColor.png" % (out, name), c[..., ::-1] if alpha is None else np.dstack([c[..., ::-1], np.clip(alpha * 255 + .5, 0, 255).astype(np.uint8)])); n = np.clip((ts * .5 + .5) * 255 + .5, 0, 255).astype(np.uint8); cv2.imwrite("%s/Drifter_%s_Normal.png" % (out, name), fill(n)[..., ::-1]); q = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); m = np.dstack([q(met), q(occ), np.zeros((R, R), np.uint8), q(1 - rough)]); cv2.imwrite("%s/Drifter_%s_MetallicOcclusionSmoothness.png" % (out, name), fill(m)[..., [2, 1, 0, 3]]); return c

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
    M = Marks(); L = D.JN.RISE; key = [os.path.getmtime(HERE + "/cache/%s.npz" % n) for n in ("jacket", "hoodie2", "jeans2")] + [6]          # the last number: raise it when a line below changes
    if os.path.exists(cache):
        k, T = pickle.load(open(cache, "rb"))
        if k == key: M.T = T; return M
    for s, k in (("l", 1), ("r", -1)): f = "front_" + s; M.add("jpocket", "jacket", f, [(.044 * k, .222), (.226 * k, .222)]); M.add("jflap", "jacket", f, [(.070 * k, .462), (.133 * k, .452), (.196 * k, .462)]); M.add("jfront", "jacket", f, [(.004 * k, .02), (.004 * k, .50)], 90); M.add("jcorner", "jacket", f, [(.004 * k, .004), (.05 * k, .004)])
    for a in (1, -1): M.add("kang", "hoodie2", "front", [(.150 * a, .092), (.098 * a, .208)])
    fl = lambda p: -1 if p in ("front_l", "back_r") else 1
    for p in ("front_l", "front_r"): k = fl(p); M.add("npocket", "jeans2", p, [(.112 * k, L - .004), (.104 * k, L - .055), (.068 * k, L - .108), (.004 * k, L - .142)]); M.add("knee", "jeans2", p, [(.095 * k, -.312), (.175 * k, -.312)])          # where the kneecap comes to lie when he bends the leg
    for p in ("back_l", "back_r"): k = fl(p); M.add("bpocket", "jeans2", p, [(.092 * k, .150), (.228 * k, .150)]); M.add("seat", "jeans2", p, [(.130 * k, .02), (.180 * k, .02)])
    for i, (p, a) in enumerate(DN_GROUND): M.add("g%d" % i, "jeans2", p, [(x * fl(p), y) for x, y in a[:-2]])
    pickle.dump((key, M.T), open(cache, "wb")); return M

# ---------------------------------------------------------------- palette (sRGB)
C = dict(canvas=lin(82, 69, 50), canvas_fade=lin(128, 111, 85), canvas_dark=lin(40, 33, 24), cord=lin(66, 47, 34), cord_fade=lin(112, 88, 66), fleece=lin(77, 76, 78), fleece_fade=lin(112, 110, 109), denim=lin(49, 58, 77), denim_fade=lin(112, 124, 142), denim_dark=lin(26, 31, 43), rust=lin(74, 45, 36), rust_fade=lin(106, 77, 63), leather=lin(50, 34, 24), leather_worn=lin(122, 100, 78), rubber=lin(33, 31, 29), mud=lin(80, 65, 49), mud_dry=lin(118, 105, 88), dust=lin(128, 113, 92), grease=lin(27, 23, 19), soot=lin(40, 36, 32), tan=lin(160, 134, 92), gold=lin(158, 116, 62), bone=lin(150, 140, 122), brass=lin(142, 122, 86))

def layer(B, R, new=False):
    f = lambda n, c: np.lib.format.open_memmap("%s/p_%s.npy" % (B.dir, n), "w+", np.float32, (R, R) + ((c,) if c > 1 else ())) if new else np.load("%s/p_%s.npy" % (B.dir, n), mmap_mode="r+"); return f("col", 3), f("ro", 1), f("met", 1), f("wv", 1)
def paint_cloth(R, out, only=None):
    t0 = time.time(); B = Buffers("cloth", R); codes = CODE; s, _ = pickle.load(open(HERE + "/cache/game%s.pkl" % os.environ.get("TRIAL", ""), "rb"))["atlas"]["cloth"]; B.mm = mm = 1 / s / R; part = np.asarray(B.part); 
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
            if nm == "sleeve": ro[y, x] = np.maximum(ro[y, x], .84)          # grease on a sleeve stays dull: with any gloss the dark inner side mirrors the sky as a blue-grey smear
        print("  %-9s %.1fs" % (nm, time.time() - t0), flush=True)
    [a.flush() for a in (col, ro, met, wv)]
def finish_cloth(B, R, out):
    t0 = time.time(); part = np.asarray(B.part); mm = B.mm; col, ro, met, wv = (np.asarray(a) for a in layer(B, R)); occ = lift(np.asarray(B.ao, np.float32)); ts = np.asarray(B.ts).copy(); gy, gx = np.gradient(wv, mm); same = np.ones((R, R), bool)
    for ax in (0, 1): d = part != np.roll(part, 1, ax); same &= ~d & ~np.roll(d, -1, ax)
    ts[..., 0] -= np.where(same, gx, 0) * ts[..., 2]; ts[..., 1] += np.where(same, gy, 0) * ts[..., 2]; ts = unit(ts); al = np.ones((R, R), np.float32); y, x = np.nonzero(part == CODE["fray"]); al[y, x] = FG.look(np.asarray(B.q[y, x], float) / FG.DENS, mm / FG.DENS)["alpha"]; finish("Cloth", col, ts, met, np.clip(occ, 0, 1), ro, part, R, out, al); print("cloth painted %.1fs" % (time.time() - t0))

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
GROUND = lin(72, 61, 49)          # street dirt that has been pressed into cloth
def ground(k, P, seed, h=0., run=(1, 1, 1)):
    """dirt pressed and rubbed into cloth, k: how much (0..1). Where there is little it clings to fewer threads instead of getting paler, so a patch has neither an outline nor an airbrushed edge. run: which way it was smeared"""
    Q = P * run; n = .34 * noise3(Q @ TURN[1] * 34, seed) + .32 * noise3(Q @ TURN[2] * 92, seed + 1) + .27 * noise3(Q @ TURN[3] * 250, seed + 2) + .20 * noise3(Q @ TURN[4] * 640, seed + 3); k = np.clip(k, 0, 1); return ss((1.30 * k - .62 + 1.05 * n * (.40 + 2.4 * k * (1 - k)) + .10 * h) / .95 + .5) * ss(k / .16)
def plates(P, size, seed):
    """dried mud breaks into plates: for every point the number of its plate (0..1), metres to the nearest crack, the middle of the plate"""
    Q = (P + .26 * size * np.stack([noise3(P @ TURN[k] * 1.1 / size, seed + k) + .5 * noise3(P @ TURN[k + 3] * 3.1 / size, seed + k) for k in (1, 2, 3)], 1)) / size; i = np.floor(Q).astype(np.int64); n = len(Q); d1, d2 = np.full(n, 9.), np.full(n, 9.); c1, c2 = np.zeros((n, 3)), np.zeros((n, 3)); g = np.zeros(n)
    for a in range(27):
        s = i + (a // 9 - 1, a // 3 % 3 - 1, a % 3 - 1); w = s[:, 0] * 7919 + s[:, 1] * 104729 + s[:, 2] * 1299709; c = s + .5 + .84 * (np.stack([D.hash1(w, seed + j) for j in (1, 2, 3)], 1) - .5); d = ((Q - c) ** 2).sum(1); m = d < d1; q = ~m & (d < d2); d2 = np.where(m, d1, np.where(q, d, d2)); c2 = np.where(m[:, None], c1, np.where(q[:, None], c, c2)); c1 = np.where(m[:, None], c, c1); g = np.where(m, D.hash1(w, seed + 4), g); d1 = np.where(m, d, d1)
    return g, (d2 - d1) / 2 / np.maximum(np.linalg.norm(c2 - c1, axis=1), 1e-6) * size, c1 * size
def crust(P, k, size, seed, mm, lift=.0010, crack=1.):
    """a layer of plates: (cover, height, own number of the plate, shadow at its foot). k(points): how likely a plate still holds there, asked once for each plate, so that the layer ends along its cracks. A plate is thickest a little inside its edge, for its rim has curled up"""
    o = [np.zeros(len(P)) for _ in range(4)]; i = np.nonzero(k(P, slice(None)) > .02)[0]
    if not len(i): return o
    g, e, c = plates(P[i], size, seed); there = k(c, i) + .55 * (D.hash1((g * 65535).astype(np.int64), seed + 7) - .5) > .5; gape = crack * ss((noise3(P[i] @ TURN[5] * 95, seed + 5) + .6 * noise3(P[i] @ TURN[6] * 260, seed + 6) - .02) / .42); e = e - size * .085 * gape; a = there * np.maximum(ss(e / max(.0005, .75 * mm) + .5), .93 * (1 - gape) * ss((e + .0004) / .0004)); o[0][i] = a; o[1][i] = a * lift * (.55 + .75 * D.hash1((g * 65535).astype(np.int64), seed + 9)) * (.72 + .28 * np.exp(-((e - .0010) / .0011) ** 2)); o[2][i] = g; o[3][i] = (1 - a) * np.exp(-np.abs(e) / .0012) * there; o[1][i] += a * .00022 * fbm(P[i] * 620, 2, seed + 10); return o
def caked(P, T, size, seed, mm, lift, crack=1.):
    """dried mud that crumbles away at its edge: big plates where it lies thick, smaller ones past them, then single crumbs, each lot under the larger one. T(points, which): metres inside the crust, asked once for each piece. Returns (cover, height, a number for each piece, shadow at its foot)"""
    O, H, G, W, F = (np.zeros(len(P)) for _ in range(5))
    for i, (z, at, wide, most, high) in enumerate(((1., -.0040, .010, 1., 1.), (.52, .0025, .012, .66, .72), (.29, .0085, .019, .50, .55), (.17, .0150, .028, .44, .40))):
        if z * size < 1.7 * mm: continue          # finer than the texture can show
        a, h, g, s = crust(P, lambda x, q: most * ss((T(x, q) + at) / wide + .5), z * size, seed + 6 * i, mm, lift * high, crack); free = 1 - O; F = np.maximum(F, s * free); a = a * free; H = np.maximum(H, h * free); G += g * a; W += a; O = O + a
    return O, H, G / np.maximum(W, 1e-6), F * (1 - O)
_flown = {}
def jn_drops():
    """mud his boots have thrown at his own trousers: every drop as place, radius, way it flew, stretch, share of dried mud. Bursts from the heels, close together at the hem, single ones up to the back of the knee; in front only what the other foot throws"""
    S = Surf("jeans2"); g = np.random.default_rng(612); a = np.linalg.norm(np.cross(S.co[S.t[:, 1]] - S.co[S.t[:, 0]], S.co[S.t[:, 2]] - S.co[S.t[:, 0]]), axis=1); f = g.choice(len(a), 900000, p=a / a.sum()); b = g.dirichlet((1, 1, 1), len(f)); p = np.einsum("nk,nkj->nj", b, S.co[S.t[f]]); n = unit(np.einsum("nk,nkj->nj", b, S.n[S.t[f]])); m = p[:, 2] < .55; p, n = p[m], n[m]; e = p[:, 2] - .062; sd = np.sign(p[:, 0]); back = ss((.30 + n[:, 1]) / 1.0); inner = ss((-n[:, 0] * sd - .1) / .8); H = .034 + .042 * back + .018 * inner + .012 * (sd < 0)
    burst = ss((fbm(p * (17, 17, 5.5), 2, 61) + .16) / .42); k = (.055 + 1.0 * back + .42 * inner) * (.10 + .90 * burst) * np.exp(-e / H) + .016 * (.25 + back) * np.exp(-e / .16) * (.2 + .8 * burst); keep = g.random(len(p)) < 2.4 * k; p, n, e, sd = p[keep], n[keep], e[keep], sd[keep]; r = np.clip(.00048 * (1 - g.random(len(p))) ** (-1 / 2.35), 0, .0031) * (1 - .45 * np.clip(e / .30, 0, 1))
    O = np.c_[sd * .165 + g.normal(0, .035, len(p)), np.full(len(p), .115), np.full(len(p), .0)]; d = p - O + g.normal(0, .02, p.shape); d -= (d * n).sum(1)[:, None] * n; return np.c_[p, r, unit(d), 1.15 + 1.7 * g.random(len(p)) ** (2 - 1.2 * ss(r / .0022)), g.random(len(p))]
def flown(P, key, make, mm):
    """(cover, height, how dry) of single drops. No two lie equally thick: some have dried to a rim with little in the middle, others are a clot that thins out into the cloth"""
    if key not in _flown: A = make(); big = A[:, 3] > .0017; _flown[key] = [(A[q], cKDTree(A[q, :3])) for q in (big, ~big)]
    o = np.zeros(len(P)); h = np.zeros(len(P)); y = np.zeros(len(P)); q = P @ TURN[3]; bend = 1 + .42 * noise3(q * 330, 77) + .26 * noise3(q * 900, 78); grit = .5 + .5 * noise3(q * 1300, 79) + .7 * noise3(q * 520, 80); sf = max(.0007, 1.0 * mm)
    for (A, T), reach, k in zip(_flown[key], (.0150, .0052), (6, 10)):
        d, i = T.query(P, k=k, distance_upper_bound=reach, workers=4); far = i == len(A); B = A[np.where(far, 0, i)]; x = P[:, None] - B[..., :3]; al = (x * B[..., 4:7]).sum(-1); e = np.hypot(np.sqrt(np.maximum((x ** 2).sum(-1) - al ** 2, 0)), al / B[..., 7]) * bend[:, None]; c = np.where(far, 0, ss((B[..., 3] - e) / sf + .5) * np.minimum(1, (B[..., 3] / (.50 * mm)) ** 2)); u_ = np.clip(e / np.maximum(B[..., 3], 1e-5), 0, 1.2); t_ = B[..., 8] * 7.13 % 1; thick = np.where(t_ < .5, .48 + .52 * ss((u_ - .35) / .55), 1 - .55 * ss((u_ - .30) / .70)) * (.68 + .32 * (B[..., 8] * 3.77 % 1)); big_ = ss((B[..., 3] - .0007) / .0007); c = c * (1 - big_ * (1 - np.clip(thick + .30 * (grit[:, None] - .5), .22, 1))); j = c.argmax(1); r_ = np.arange(len(P)); c = c[r_, j]; m = c > o; o = np.where(m, c, o); y = np.where(m, B[r_, j, 8], y); h = np.maximum(h, c * np.minimum(B[r_, j, 3] * .12, .00045))
    return o, h, y
def thread(c, r, X, base, k=.45): t = np.clip(X["thread"], 0, 1) * (1 - .15 * X["gap"]); d = mix(np.broadcast_to(base, c.shape), C["grease"], k * (.5 + .5 * fbm(X["P"] * 60, 2, 5))); return mix(c, d, t * .92), r + (.75 - r) * t

# ---- the jacket. Every mark has a cause and a place; places are pattern coordinates in metres, u counted from the front edge outwards on both sides alike
JK_CORE = lin(163, 147, 119); JK_GREASY = np.array([.31, .275, .24]); JK_OIL = np.array([.31, .275, .24]); JK_COFFEE = np.array([.42, .374, .296]); JK_DAMP = np.array([.50, .455, .41])          # the last four darken the cloth instead of covering it, so the weave stays
JK_SPILL = {1: dict(oil=[(.104, .262, .0118, 11, 1.7), (.121, .281, .0056, 12, 1.2), (.092, .243, .0038, 13, 1.), (.214, .374, .0085, 14, 1.4), (.196, .352, .0030, 15, 1.), (.088, .2895, .0021, 18, 1.)]),
            2: dict(coffee=[(.047, .5030, .0056, 21, 1.3), (.071, .447, .0026, 22, 1.), (.030, .392, .0021, 23, 1.), (.056, .3400, .0030, 24, 1.2)], drip=[(.046, .503, .396, .0036, 25), (.034, .470, .341, .0027, 26), (.060, .420, .378, .0021, 27)], oil=[(.118, .116, .0165, 28, .92), (.149, .101, .0042, 29, 1.), (.092, .139, .0030, 30, 1.), (.138, .139, .0019, 31, 1.), (.127, .084, .0024, 32, 1.3), (.088, .098, .0015, 33, 1.)]),
            3: dict(tide=[(.112, .168, .066, 41, .86), (.036, .214, .030, 116, 1.0)]), 4: dict(coffee=[(-.034, .392, .0066, 51, 1.25), (-.010, .357, .0034, 52, 1.3), (-.060, .340, .0050, 56, 1.4), (.014, .414, .0021, 54, 1.), (-.021, .371, .0017, 57, 1.)], drip=[(-.036, .392, .366, .0046, 55)]), 5: dict(oil=[(-.050, .172, .0190, 65, 1.5), (-.036, .146, .0120, 68, .8), (-.012, .150, .0036, 62, 1.), (-.078, .135, .0026, 63, 1.), (-.060, .121, .0044, 66, 1.4)])}
JK_WIPE = {1: [(.236, .178, 12, .19, .082, .80, 1)], 2: [(.262, .176, -8, .20, .086, 1.0, 2), (.150, .120, 18, .15, .074, .80, 7)], 3: [(-.250, .150, -7, .16, .078, .55, 4), (.262, .200, 9, .16, .080, .85, 5)]}          # where he wipes his hands: u, v, lean in degrees, length, width, strength, seed
JK_GROUND = {1: [(.250, .455, .085, .080, -24, .66), (.056, .330, .080, .115, 8, .52), (.075, .085, .095, .080, 18, .66), (.016, .215, .034, .085, 0, .62), (.215, .050, .110, .055, -4, .58), (.185, .600, .090, .040, 10, .34)],
             2: [(.022, .335, .044, .115, 5, .80), (.215, .125, .110, .115, -14, .86), (.060, .040, .080, .040, 6, .55), (.140, .575, .110, .045, -8, .50), (.120, .300, .070, .050, 32, .36)],
             3: [(.168, .418, .100, .078, -16, .98), (-.150, .392, .082, .062, 12, .74), (.030, .530, .210, .030, 3, .50), (-.070, .105, .180, .062, 4, .84), (.225, .130, .085, .120, -6, .66), (.012, .285, .046, .130, 3, .46), (-.262, .290, .050, .100, 0, .40)],
             4: [(.082, .236, .064, .088, 4, .80), (.075, .092, .080, .068, -6, .78), (-.060, .050, .090, .036, 8, .60), (-.040, .420, .080, .052, 12, .42), (-.120, .200, .050, .080, 0, .34)],
             5: [(.080, .246, .070, .092, -6, 1.0), (.080, .110, .076, .092, 5, .92), (-.030, .165, .066, .090, 14, .50), (.030, .425, .105, .066, -10, .62), (-.090, .030, .100, .028, 0, .56)]}          # dirt ground into the canvas: u, v, half width, half height, lean, how much. What he has lain and leant on, crawled on, taken hold of; the back piece from his left (-) to his right (+)
GREYED = np.array([.40, .365, .325])
def jk_zone(u, v, A, seed):
    """how much dirt all these places together leave at a point"""
    o = np.ones(len(u))
    for i, (u0, v0, a, b, turn, k) in enumerate(A): t = np.radians(turn); x, y = u - u0, v - v0; x, y = (x * np.cos(t) + y * np.sin(t)) / a, (y * np.cos(t) - x * np.sin(t)) / b; z = np.full(len(u), 1.7 * i + seed); o *= 1 - k * ss((1.62 - np.hypot(x, y) - .34 * noise3(np.c_[u * 12, v * 12, z], seed) - .20 * noise3(np.c_[u * 31, v * 31, z], seed + 1)) / 1.35)
    return 1 - o
def jk_rain(u, v, top, seed):
    """rain that ran down from the shoulders and dried: how dark the soaked cloth stayed, and the broken lines where it stopped"""
    z = np.full(len(u), .3 * seed); n = lambda f, g, k: noise3(np.c_[u * f, v * g, z + k], seed + k); a = np.zeros(len(u)); rim = np.zeros(len(u))
    for i, (d, k) in enumerate(((.050, 1.), (.098, .75), (.150, .5))): l = top - d + .034 * n(8, .1, 11 * i + 1) + .013 * n(27, .1, 11 * i + 2) + .004 * n(90, 3, 11 * i + 3); e = v - l; a += k * .34 * ss(e / .010 + .5) * np.exp(-np.maximum(e, 0) / .045); rim = np.maximum(rim, k * np.exp(-(e / (.0016 + .0012 * n(14, 2, 11 * i + 5) ** 2)) ** 2) * ss((n(16, 6, 11 * i + 4) + .12) / .40))
    w = u + .0040 * n(3, 22, 41); st = noise3(np.c_[w * 74, v * 2.6, z], seed + 42) * .62 + noise3(np.c_[w * 210, v * 5, z], seed + 43) * .38; run = ss((st - .10) / .34) * ss((top - v) / .06) * ss((v - top + .30 + .10 * n(19, .1, 44)) / .16); return np.clip(a, 0, 1), rim, run
def jk_behind(X, SC, mm, pc):
    """what one sees through a hole in the jacket, in its shadow: behind the front the brown blanket cloth, in the sleeve the hoodie; across it the bared yarns"""
    q = X["q"]; n = len(q); f = fbm(np.c_[q, q[:, :1] * 0 + .4] * 160, 2, 169)
    if pc == 1: c = np.tile(lin(80, 60, 45), (n, 1)) * (.70 + .34 * np.sin(6.283 * (q[:, 1] + .0010 * f) / max(.0036, 3.2 * mm)) + .16 * f)[:, None]
    else: w = SC["hoodie"](q[:, 0], q[:, 1])[0]; c = np.tile(C["fleece"] * .82, (n, 1)) * np.clip(1 + 1.9 * (w - 1), .4, 1.8)[:, None]; c = mix(c, GROUND, .34 + .2 * f)
    c = c * (1 - .93 * X["gap"])[:, None] * .80; y = mix(np.tile(C["tan"], (n, 1)), GROUND, .52 + .22 * f); return mix(c, y * .82, np.clip(X["thread"], 0, 1)), np.full(n, .94), 0, np.zeros(n)
JK_SCRAPE = {3: [(-.150, .425, 14, .19, .105, .32, 1)], 5: [(.055, .400, 6, .13, .060, .26, 3)]}          # leant against a wall: pale plaster dust on the high threads
def jk_blot(u, v, u0, v0, r, seed, tall=1.0):
    """a spill: metres to its outline, + inside. The outline is bent at three sizes and wicks a little way along the yarns"""
    o = np.full(len(u), -1.); m = np.nonzero((np.abs(u - u0) < 2.1 * r + .02) & (np.abs(v - v0) < 2.1 * r * max(tall, 1) + .02))[0]
    if not len(m): return o
    Q = np.c_[u[m], v[m], np.full(len(m), .37 * seed)]; b = lambda f, k: np.stack([noise3(Q @ TURN[(k + j) % 8] * f + 5.1 * j, seed + k + j) for j in (0, 1)], 1); p = np.c_[u[m] - u0, (v[m] - v0) / tall] + r * (.40 * b(.70 / r, 1) + .20 * b(1.9 / r, 3) + .07 * b(5.2 / r, 5)) + min(.0012, .10 * r) * b(300, 7); o[m] = r - np.hypot(p[:, 0], p[:, 1]) + min(1., r / .012) * .0007 * (noise3(Q * (900, 110, 1), seed + 8) + noise3(Q * (110, 900, 1), seed + 9)); return o
def jk_run(u, v, u0, v0, v1, w, seed):
    """a trickle down the cloth: metres to its edge, + inside. It starts round where the drop fell, wanders, gets thinner and soaks away"""
    o = np.full(len(u), -1.); m = np.nonzero((np.abs(u - u0) < .034) & (v < v0 + 2 * w) & (v > v1 - .02))[0]
    if not len(m): return o
    y = v[m]; n = lambda f, k: noise3(np.c_[y * f, np.full(len(m), 1.7 * k), np.full(len(m), .61 * seed)], seed + k); x = u[m] - u0 - .0050 * n(17, 1) - .0016 * n(64, 2); t = np.clip((v0 - y) / (v0 - v1), 0, 1); d = w * (1 - .50 * t ** .7 + .38 * np.exp(-((y - v0) / (2.2 * w)) ** 2)) * (1 + .34 * n(34, 3) + .16 * n(120, 4)) - np.hypot(x + .20 * w * n(80, 5), np.maximum(y - v0, 0)); o[m] = np.minimum(d, (y - v1) * .8 + .0012 * noise3(np.c_[x * 420, y * 60, x * 0], seed + 6)) + .0005 * noise3(np.c_[x * 700, y * 700, x * 0], seed + 7); return o
def jk_soak(c, r, d, mm, tint, k, rim=0., rough=.86, soft=.0017):
    """darkens the cloth inside an outline, a little more just behind the edge where the spill dried last. The outline is hard in the colour and soft in the roughness"""
    a = ss(d / max(soft, 1.2 * mm) + .5); a = np.clip(a * (k + rim * np.exp(-((d - .0012) / max(.0013, .8 * mm)) ** 2)), 0, 1); return c * (1 - a[:, None] * (1 - tint)), r + (rough - r) * np.clip(k * 1.2, 0, 1) * ss(d / .009 + .6)
def jk_wipe(u, v, u0, v0, turn, L, wd, k, seed):
    """dirty fingers wiped down the cloth: four lanes, streaky along the way, strongest where they start"""
    a = np.radians(turn); x, y = u - u0, v - v0; x, y = (x * np.cos(a) + y * np.sin(a)) / wd, (y * np.cos(a) - x * np.sin(a)) / L; m = (np.abs(x) < .8) & (np.abs(y) < .8); o = np.zeros(len(u))
    if not m.any(): return o
    z = np.full(m.sum(), .7 * seed); x, y = x[m] + .11 * noise3(np.c_[y[m] * 2.2, z, z], seed) + .05 * noise3(np.c_[x[m] * 5, y[m] * 6, z], seed + 7), y[m]; lane = x * 4 + .30 * noise3(np.c_[x * 2.5, z, z], seed + 8); i = np.floor(lane); rnd = lambda j: D.hash1(i + 40, 17 * seed + j); top = .22 + .26 * rnd(1); low = -.10 - .38 * rnd(2); fing = (.35 + .65 * ss((.50 - np.abs(lane % 1 - .5)) / .42)) * (.50 + .50 * rnd(3)); st = noise3(np.c_[x * 22, y * 1.5, z], seed + 3) * .55 + .45 * noise3(np.c_[x * 60, y * 5.0, z], seed + 4)
    o[m] = k * fing * ss((.55 - np.abs(x)) / .16) * ss((top - y) / .10) * ss((y - low) / .40) * np.clip(.66 + .70 * st, 0, 1.2); return o
def jk_scrape(u, v, h, u0, v0, turn, L, wd, k, seed):
    """dust off a wall he leant and slid against: smeared along the way, thickest on the high threads"""
    a = np.radians(turn); x, y = u - u0, v - v0; x, y = (x * np.cos(a) + y * np.sin(a)) / wd, (y * np.cos(a) - x * np.sin(a)) / L; m = (np.abs(x) < .9) & (np.abs(y) < .9); o = np.zeros(len(u))
    if not m.any(): return o
    x, y = x[m], y[m]; z = np.full(len(x), 1.3 * seed); e = np.hypot(x * 2 + .5 * noise3(np.c_[x * 3, y * 4, z], seed), y * 2 + .5 * noise3(np.c_[x * 9, y * 2, z], seed + 1)); o[m] = k * ss((1.05 - e) / .85) * np.clip(.46 + .34 * noise3(np.c_[x * 7, y * 3, z], seed + 5) + .26 * noise3(np.c_[x * 30, y * 3.2, z], seed + 2) + .16 * noise3(np.c_[x * 90, y * 9, z], seed + 3) + .22 * h[m], 0, 1); return o
def jk_spray(piece):
    """mud thrown up from the ground: every drop of one pattern piece as u, v, radius, direction, stretch, share of dried mud. Bursts, many small drops and few big ones, thick at the hem"""
    g = np.random.default_rng(900 + piece); lo, hi = (-.020, .306) if piece < 3 else (-.306, .306); top = .150 if piece < 3 else .165; nb = 7 if piece < 3 else 13; N = 2300 if piece < 3 else 4600; bu = g.uniform(lo, hi, nb); bh = top * g.uniform(.45, 1.0, nb) * (1 if piece < 3 else 1.0); b = g.integers(0, nb, N); free = g.random(N) < .35; y = g.random(N); h = np.where(free, .6 * top, bh[b]) * (1 - (1 - y) ** (1 / 1.9)); u = np.where(free, g.uniform(lo, hi, N), bu[b] + g.normal(0, 1, N) * (.010 + .34 * h)); r = np.clip(.00046 * (1 - g.random(N)) ** (-1 / 1.80), 0, .0060) * (1 - .35 * h / top); an = np.arctan2(np.where(free, g.normal(0, .3, N), (u - bu[b]) / (h + .035)), 1.); return np.c_[u, h, r, an, 1 + 1.1 * g.random(N) ** 2, g.random(N)]
_jk = {}
def jk_mud(u, v, piece, mm):
    """(damp mark, dried crumb) of the spray"""
    if piece not in _jk: A = jk_spray(piece); _jk[piece] = (A, cKDTree(A[:, :2]))
    A, T = _jk[piece]; wet = np.zeros(len(u)); dry = np.zeros(len(u)); m = np.nonzero(v < .18)[0]
    if not len(m): return wet, dry
    d, i = T.query(np.c_[u[m], v[m]], k=10, distance_upper_bound=.0085, workers=4); far = i == len(A); B = A[np.where(far, 0, i)]; x, y = u[m, None] - B[..., 0], v[m, None] - B[..., 1]; ca, sa = np.cos(B[..., 3]), np.sin(B[..., 3]); q = np.c_[u[m], v[m], v[m] * 0]; e = np.hypot(x * ca - y * sa, (x * sa + y * ca) / B[..., 4]) * (1 + .30 * noise3(q * 420, 77) + .20 * noise3(q * 1100, 78))[:, None]; sf = max(.0009, 1.1 * mm); cov = np.minimum(1, (B[..., 2] / (.45 * mm)) ** 2)
    wet[m] = np.where(far, 0, ss((B[..., 2] - e) / sf + .5) * cov).max(1); dry[m] = np.where(far, 0, ss((B[..., 2] * .62 - e) / sf + .5) * cov * (B[..., 5] > .68) * .55 * ss((B[..., 2] - .0024) / .0010)).max(1); return wet, dry
def jk_weave(u, v, mm):
    """(brightness, relief) of dense duck. The linen scan is far too open for it: drawn together to finer yarns, its long pale threads and the holes between them held back, or the jacket would look like sacking"""
    k = "weave%.7f" % mm
    if k not in _jk:
        S = _jk[k] = Scan("rough_linen", .50, mm); L = max(3, int(round(.013 / (S.size / S.n)))); l, h = np.log(np.clip(S.r, .3, 2)), S.h
        for ax in (1, 0):          # the mean over 13 mm along a yarn is what makes it stand out as a line
            w = np.zeros(l.shape[ax]); w[:L] = 1 / L; w = np.fft.rfft(np.roll(w, -(L // 2))).reshape((-1, 1) if ax == 0 else (1, -1)); g = lambda a: np.fft.irfft(np.fft.rfft(a, axis=ax) * w, a.shape[ax], axis=ax); x, y = g(l), g(h); l, h = l - .70 * (x - x.mean()), h - .70 * (y - y.mean())
        S.r, S.h = np.exp(l - l.mean()).astype(np.float32), (h / h.std()).astype(np.float32)
    w, h, _ = _jk[k](u, v); a = np.clip((.0018 - mm) / .0009, 0, 1); q = np.c_[u, v, u * 0]; yarn = .6 * noise3(q * (420, 1500, 1), 181) + .4 * noise3(q * (1500, 420, 1), 182)          # and every yarn is spun a little unevenly
    return w ** 1.9 * (1 - .06 * ss((-h - .2) / 1.2)) * (1 + a * (.06 * yarn + .03 * noise3(q * 1700, 184))), h
def jk_thread(c, r, X, gr):
    """sewing thread, as dirty as the cloth around it and as dull"""
    t = np.clip(X["thread"], 0, 1) * (1 - .15 * X["gap"]); k = np.clip(.16 + .16 * fbm(X["P"] * 60, 2, 5) + .42 * gr, 0, .70); return mix(c, mix(np.tile(C["tan"], (len(c), 1)), C["grease"], k), t * .92), r + (.86 - r) * t

def canvas(X, SC, M, mm, sleeve=False):
    ids = np.unique(X["mat"])
    if len(ids) > 1:          # one pattern piece at a time, each has its own marks
        n = len(X["mat"]); o = [np.zeros((n, 3)), np.zeros(n), 0, np.zeros(n)]
        for k in ids: i = X["mat"] == k; a = jk_behind({g: x[i] for g, x in X.items()}, SC, mm, int(k) - 8) if k > 8 else canvas({g: x[i] for g, x in X.items()}, SC, M, mm, sleeve); o[0][i], o[1][i], o[3][i] = a[0], a[1], a[3]
        return o
    if ids[0] > 8: return jk_behind(X, SC, mm, int(ids[0]) - 8)
    F = b, m, s, f = field(X["P"], 101); q = X["q"]; pc = int(ids[0]); w, h = jk_weave(q[:, 0], q[:, 1], mm); n = len(q); P = X["P"]; up = X["N"][:, 2]; u, v = q[:, 0] * (-1 if pc in (2, 5) else 1), q[:, 1]; near = lambda x, y, a, e: np.exp(-((u - x) / a) ** 2 - ((v - y) / e) ** 2)
    # the cloth itself: sun on shoulders and on everything that faces up, grime in the hollows of the weave
    rub = X["rub"] * (.70 + .30 * ss(.55 + .9 * s)); W = wear(dict(X, rub=rub)); sun = ss((up - .12) / .62); fade = np.clip(.24 + .07 * b + .05 * m + .44 * sun + .62 * W * (.6 + .5 * ss(s + .4)), 0, 1); c = mix(np.tile(C["canvas"], (n, 1)), C["canvas_fade"], fade); c = mix(c, C["canvas_dark"], .52 * crook(X) + .06 * ss((-m - .05) / .4)); c = mix(c, C["mud"] * .50, np.clip(.22 + .10 * b + .08 * m - .08 * sun, 0, 1) * (.80 + .16 * ss((-h + .3) / 1.2) + .20 * s)); weave = (w * (1 + .05 * m))[:, None]; c *= weave; r = np.full(n, .91)
    if sleeve: el = ss(X["tone"]); c = mix(c, C["cord"] * 1.45 * weave, .58 * el); c = mix(c, C["dust"], el * .14 * ss((s + .25) / .5))
    else: c = mix(c, C["canvas"] * .86 * weave, .85 * np.clip(X["tone"], 0, 1)); c = c * (1 - .86 * X["gap"] * ss((X["tone"] - .3) / .4))[:, None]          # cloth that the torn pocket used to cover: neither sun nor dirt got there
    # rain down from the shoulders, then what the street has ground into it, unlike on both sides
    a, rim, run = jk_rain(u + (0 if pc != 2 else .4), v, .600 if not sleeve else .530, 700 + pc); c = c * (1 - np.clip(.50 * a + .24 * run + .42 * rim, 0, .8)[:, None] * (1 - JK_DAMP)); k = jk_zone(u, v, JK_GROUND[pc], 740 + pc); k = k * (1 - .8 * np.clip(X["tone"], 0, 1) * (not sleeve)); g1 = (.34 * k + .72 * ground(1.12 * k, P, 750, h, (1, 1, .55))) * np.clip(.86 + .60 * m + .24 * s, .30, 1.1); fold = np.clip(.86 + .30 * ss((X["k2"] - 4) / 40) - .10 * ss((-X["k2"] - 4) / 40), 0, 1.2); g1 = np.clip(g1 * fold, 0, 1); film = org(P * (1, 1, .6), 3.1, 751, 4); c = mix(c, GROUND * .80 * weave ** .7, .08 + .26 * ss((film + .30) / .75) * (.7 + .3 * ss(s + .5)) * (1 - .6 * W)); c = c * (1 - .84 * g1[:, None] * (1 - GREYED)); c = mix(c, GROUND * .60 * weave ** .5, .42 * g1); r = r + (.93 - r) * g1
    # hands: pocket mouths, flap edges, buttons, cuffs
    br = np.clip(.80 + .42 * m + .28 * s + .10 * f, .18, 1.12)
    ln_ = lambda k_, f_: noise3(np.c_[u * f_, u * 0 + k_, u * 0 + pc], 780)          # nothing runs along an edge with the same strength
    if sleeve: gr = np.max([(1.0 if pc == 5 else .74) * ss((.019 + .020 * ln_(1, 15) + .008 * ln_(2, 44) + .004 * s - v) / .013), .66 * ss((.066 + .034 * ln_(3, 9) + .014 * m + .012 * s - v) / .040) * ss((ln_(4, 11) + .34) / .5)], 0)
    elif pc == 3: gr = .26 * near(.135, .455, .070, .050) + .12 * near(-.120, .470, .060, .040)
    else:
        y = v - (np.interp(u, D.JK_MOUTH[::-1, 0], D.JK_MOUTH[::-1, 1]) - .225 if pc == 2 else 0); at, wd, kp = (.112, .058, 1.40) if pc == 2 else (.172, .040, .86); gr = kp * np.exp(-((u - at) / wd) ** 2) * np.exp(-(np.where(y > .223, (y - .223) / (.013 + .009 * m), (.223 - y) / (.034 + .020 * m))) ** 2) * (.50 + .50 * ss(noise3(np.c_[u * 95, v * 11, u * 0], 71) + .45)); y = v - .4595 + .05 * np.abs(u - .133); at, wd, kp = (.118, .036, 1.15) if pc == 2 else (.160, .026, .50); gr = np.maximum(gr, kp * np.exp(-((u - at) / wd) ** 2) * np.exp(-(np.where(y > 0, y / (.018 + .005 * m), y / (.022 + .014 * m))) ** 2))
        gr = np.maximum(gr, np.max([k_ * np.exp(-(np.hypot(u + .001 - o_, (v - y_ - .003) / 1.25) / .0225) ** 2) for y_, k_, o_ in zip(D.BUTTON_V, (.30, .85, 1.2, 1.0, .25) if pc == 2 else (.75, .20, .95, .45, .10), (0, .006, -.004, .003, 0))], 0)); gr = np.maximum(gr, 1.10 * ss((.012 + .014 * noise3(np.c_[v * 13, v * 0 + pc, v * 0], 781) + .008 * m - u) / .018) * ss((noise3(np.c_[v * 9, v * 0 + pc, v * 0 + 4], 782) + .20) / .45) * ss((.52 - v) / .10))
    for a_ in JK_WIPE.get(pc, ()): gr = np.maximum(gr, jk_wipe(u, v, *a_))
    gr = np.clip(gr * br * (1 + .20 * h * (gr < .8)) * (1 - .9 * (X["tone"] if not sleeve else 0)), 0, 1); c = c * (1 - .92 * gr[:, None] * (1 - JK_GREASY)); c = mix(c, C["grease"], .20 * gr); r = r + (.87 - r) * gr
    c = mix(c, C["dust"], .16 * ss((up - .25) / .55) * ss((s + .8 * f + .35) / .7) * (1 - gr))
    for a_ in JK_SCRAPE.get(pc, ()): c = mix(c, JK_CORE * .94, jk_scrape(u, v, h, *a_))
    # from below: wet grass, mud and what he sat in
    if not sleeve:
        grain = fbm(P * 330, 3, 142); hl = .010 + .046 * ss(.42 + .95 * noise3(np.c_[u * 7.5, u * 0 + pc, u * 0], 783) + .40 * noise3(np.c_[u * 24, u * 0 + pc, u * 0], 784)); hem = ground(ss((1.75 * hl - v + .010 * m) / (1.5 * hl)), P, 760, h); line = np.exp(-((v - 1.55 * hl - .006 * m - .003 * s) / .0019) ** 2) * ss((ln_(6, 13) + .05) / .4); wet, crumb = jk_mud(u, v, pc, mm); c = c * (1 - np.max([.72 * hem, .50 * wet, .40 * line], 0)[:, None] * (1 - JK_DAMP)); c = mix(c, MUD[1] * .86 * weave ** .6, np.maximum(.44 * hem, .26 * wet)); r = r + (.93 - r) * np.maximum(hem, wet)
        c = mix(c, C["mud_dry"] * (.50 + .16 * f)[:, None], .46 * crumb * ss((grain + .6 * f + .22) / .50)); T = hl * .55 - .030 * (1 - ss((ln_(8, 10) + (.34 if pc == 3 else .02)) / .3)); cake, rise, g_, sh = caked(P, lambda x, i: T[i] + (P[i, 2] - x[:, 2]) - v[i], .0044, 787, mm, .0006, .30); dust = ss((T + .020 - v + .006 * s) / .026) * ss((grain + .8 * s + .30) / .8); c = mix(c, MUD[2] * .66 * weave ** .6, .46 * dust); c = c * (1 - .30 * sh)[:, None]; c = mix(c, MUD[2] * (.47 + .24 * g_ + .24 * m + .14 * f)[:, None] * weave ** .4, .70 * cake); X = dict(X, thread=X["thread"] * (1 - .94 * cake)); soiled = np.maximum(.9 * hem, .8 * dust)          # and the mud has covered and stained the stitches
    else: rise = soiled = 0
    # spills
    sp = JK_SPILL.get(pc, {}); D_ = lambda k, fn: np.max([fn(u, v, *a) for a in sp[k]], 0)
    if "oil" in sp: A = [(jk_blot(u, v, *a), min(.0056, .17 * a[2])) for a in sp["oil"]] + [(jk_run(u, v, *a), .32 * a[3]) for a in sp.get("run", ())]; d = np.max([a for a, _ in A], 0); core = np.clip(.52 + .30 * ss((d - .003) / .012) + .46 * m + .34 * s, .10, 1); c, r = jk_soak(c, r, np.max([a + e * (1 + .8 * m) for a, e in A], 0), mm, JK_OIL, .26, 0, soft=.0060); c, r = jk_soak(c, r, d + .0012 * s, mm, JK_OIL, .56 * core, 0, soft=.0046)          # oil creeps on through the cloth: a dark core in a lighter outer ring
    if "coffee" in sp: d = np.maximum(D_("coffee", jk_blot), D_("drip", jk_run)); c, r = jk_soak(c, r, d, mm, JK_COFFEE, .50 + .14 * np.clip(m + s, -1, 1), .42)
    if "tide" in sp:          # dirty water dried here: it took the dirt along to its rim, so the stain is darkest there and fades inwards, more so on the side it ran to
        A = []
        for a_ in sp["tide"]: d = jk_blot(u, v, *a_) + .0008 * f; g_ = np.clip(.66 + .75 * noise3(np.c_[u * 11, v * 11, u * 0 + a_[3]], 5) + 5 * (a_[1] - v), .25, 1); d0 = np.maximum(d, 0); A.append(ss(d / max(.0020, 1.2 * mm) + .5) * (g_ * (.26 * np.exp(-d0 / .0032) * ss((noise3(np.c_[u * 21, v * 21, u * 0 + a_[3]], 6) + .02) / .45) + .20 * np.exp(-d0 / .016)) + .03 + .16 * np.clip(m + .5 * s, -.2, .8)))
        a = np.max(A, 0); c = c * (1 - np.clip(a, 0, 1)[:, None] * (1 - JK_COFFEE * .8)); r = r + (.88 - r) * a
    # edges rubbed through to the pale core of the yarn, high threads first
    thin = ss((rub - .12 - .34 * ss(.5 - .42 * h)) / .70); c = mix(c, JK_CORE * (.78 + .10 * s)[:, None], .78 * thin * (1 - .40 * gr)); r = r + (.92 - r) * thin
    c, r = jk_thread(c, r, X, np.maximum(np.maximum(gr, .9 * g1), soiled)); return shade(c, X), np.clip(r + .02 * h * .3, .83, .97), 0, .00008 * h * (1 - .35 * gr) + rise

def cord(X, SC, M, mm):
    F = b, m, s, f = field(X["P"], 131); n = len(b); u, v = X["q"].T; W = np.clip(wear(X) * (.75 + .5 * s), 0, 1); L = D._cached_collar().edge("neck")[:, 0].max(); tip = np.exp(-(np.minimum(u, L - u) / .040) ** 2) * ss((v - .050) / .030)          # v: 0 at the neck seam, .031 where it folds over, .09 to .10 at its outer edge
    pile = noise3(np.c_[u * 1500, v * 420, u * 0], 137); rib = np.clip(X["tone"] + .10 * pile * (mm < .0012), 0, 1); c = mix(np.tile(C["cord"], (n, 1)), C["cord_fade"], np.clip(.15 + .62 * W + .22 * rib * ss(s + .6) + .05 * b, 0, 1)); c *= ((.34 + (.86 - .22 * W) * rib + .10 * W) * (1 + .10 * s + .06 * f))[:, None]          # rubbed places are paler and flatter, but the furrows between the wales stay dark
    gr = np.clip((.24 + .50 * ss((.042 - v) / .018) + .24 * np.exp(-((v - .036) / .010) ** 2) + .34 * tip) * (.90 + .45 * m), 0, 1); c = c * (1 - gr[:, None] * (1 - np.array([.50, .45, .41]))); c = mix(c, C["dust"], .15 * ss((s + .7 * f + .10) / .9) * (1 - gr) * (.5 + .5 * rib)); r = .92 - .05 * gr          # neck side and fold are greasy, the tips where he takes hold of it too
    c, r = jk_thread(c, r, X, gr); return shade(c, X), r, 0, .00005 * noise3(X["q"].repeat(1, 0) @ np.array([[900., 0, 0], [0, 900., 0]]), 3)

# ---- the grey knit of hoodie, hood and cuffs
def jk_heather(X, SC, hood):
    """brightness, relief and tint of the melange yarn, and its short flecks. A dropped hood lies on its side, its u runs down his back: turned by a quarter the flecks lie as level on it as on the hoodie, whatever way it falls"""
    q = X["q"][:, ::-1] if hood else X["q"]; S = SC["hoodie"]
    if hood:          # the light falls on it from above, there the melange looks coarser than on his chest: a finer copy of it, its broad streaks held back
        k = "hood%d" % S.n
        if k not in _jk: h_ = _jk[k] = Scan("jogging_melange", .54, S.size / S.n); a, b = h_.r.shape; g = cv2.GaussianBlur(np.tile(h_.r, (3, 3)), (0, 0), .0045 / (S.size / S.n))[a:2 * a, b:2 * b]; h_.r = h_.r / g ** .65
        S = _jk[k]
    return S(q[:, 0], q[:, 1]) + (noise3(np.c_[q[:, 0] * 210, q[:, 1] * 620, q[:, 0] * 0], 21),)
HO_SPILL = dict(blot=[(-.016, .286, .034, 171, 1.25), (.036, .250, .016, 174, 1.), (-.056, .262, .0052, 75, 1.2), (.060, .340, .0040, 76, 1.), (-.018, .222, .0024, 79, 1.)], run=[(.022, .238, .196, .0042, 73)])
HO_GROUND = [(-.006, .232, .092, .070, -10, .86), (.044, .118, .076, .062, 14, .74), (-.060, .330, .050, .060, 20, .40), (-.075, .060, .070, .040, -6, .60)]          # belly and pocket, where he eats, wipes and warms his hands
def lived(c, r, X, F, mm):
    """the front of the hoodie, where he eats, sweats and wipes his hands: an old spill that ran down, a neckline dark with sweat and pale with its salt, one large dark place over belly and pocket, grime along the pocket's seams and a brown haze lower down, from sitting on the ground"""
    b, m, s, f = F; i = np.nonzero((X["P"][:, 1] < 0) & (X["mat"] != 1) & (X["mat"] != 2) & (np.abs(X["q"][:, 0]) < .22))[0]
    if not len(i): return c, r
    c, r = c.copy(), r.copy(); u, v = X["q"][i].T; m, s, f = m[i], s[i], f[i]; C_, R_ = c[i], r[i]; a = np.abs(u)
    low = ss((.170 - v + .05 * m) / .13) * (.55 + .45 * ss((s + .4) / .8)); C_ = C_ * (1 - .42 * low[:, None] * (1 - np.array([.62, .50, .38])))
    d = v - (.372 + .22 * a) + .018 * m + .008 * s; C_ = C_ * (1 - (.80 * ss(d / .040))[:, None] * (1 - JK_DAMP)); C_ = mix(C_, C["dust"], .13 * np.exp(-((d + .002) / .0065) ** 2) * (.5 + .5 * ss((s + .3) / .6)))
    k = jk_zone(u, v, HO_GROUND, 830); g = np.clip(.88 * ss(1.25 * k + .10 * m + .07 * s - .05), 0, .92);          # one large dark place: from a few steps away finger marks and rings would break up into scribble
    C_ = C_ * (1 - np.clip(g, 0, 1)[:, None] * (1 - JK_GREASY)); R_ = R_ - .06 * np.clip(g, 0, 1)
    top = a < .100; e = np.where(top, v - .208, np.where((v > .088) & (v < .212), (a - (.150 - (v - .092) * .448)) * .912, 1.)); seam = np.exp(-((e - .0020) / .0045) ** 2) * (.45 + .75 * ss((m + .5 * s + .4) / .9)); C_ = C_ * (1 - .62 * np.clip(seam, 0, 1)[:, None] * (1 - JK_GREASY)); C_ = mix(C_, C["fleece_fade"], .30 * np.exp(-((e + .0034) / .0020) ** 2) * ss((s + f + .5) / .8))
    d = np.maximum(np.max([jk_blot(u, v, *k) for k in HO_SPILL["blot"]], 0), np.max([jk_run(u, v, *k) for k in HO_SPILL["run"]], 0)); C_, R_ = jk_soak(C_, R_, d, mm, JK_COFFEE, .20 + .10 * np.clip(m + s, -1, 1), .16 * ss((m + .2) / .5), .88, .0040); c[i], r[i] = C_, R_; return c, r
def fleece(X, SC, M, mm, hood=False, inside=False):
    if hood: X = dict(X, P=np.c_[X["q"], np.full(len(X["q"]), .9)])          # all of it lies on the pattern, nothing in the room: the hood may be laid down another way and still looks the same
    F = b, m, s, f = field(X["P"], 151); q = X["q"]; w, h, t, fl = jk_heather(X, SC, hood); n = len(b); up = X["N"][:, 2]; z = X["P"][:, 2]; cuff = X["mat"] == 2; rib = (X["mat"] == 1) | cuff; ax = np.abs(X["P"][:, 0])
    fade = np.clip(.25 + .05 * b + .04 * m + .10 * ss((up - .1) / .6) + .26 * wear(X), 0, 1) if hood else np.clip(.20 + .12 * b + .09 * m + .28 * ss((up - .1) / .6) + .50 * wear(X), 0, 1); c = mix(np.tile(C["fleece"], (n, 1)), C["fleece_fade"], fade); c *= np.clip(1 + 1.7 * (w - 1), .45, 1.7)[:, None] * (1 + .5 * (t - 1)); c *= (1 + .20 * ss((fl - .35) / .3) - .20 * ss((-fl - .35) / .3))[:, None]; c = mix(c, C["mud"] * 1.05, .17 + .08 * ss((s + .6 * f + .2) / .8)); r = np.full(n, .94)          # the brown film of a year without a wash
    pill = ss((noise3(np.c_[X["P"] * 480], 23) - .55) / .15) * ss((m + .2) / .5); c = mix(c, C["fleece_fade"], .35 * pill * ~rib)
    if hood:          # greasy where he pulls it up and where it rubs on neck and hat, a sooty patch at the back from leaning on walls, sweat along the neck
        a, v = np.abs(q[:, 0]), q[:, 1]; rim = np.exp(-(a / .019) ** 2) * (.50 + .50 * np.maximum(ss((.12 - v) / .05), ss((v - .20) / .06))); hand = np.exp(-((a - .024) / .024) ** 2 - ((v - .056) / .040) ** 2); soot = np.exp(-((q[:, 0] - .150) / .070) ** 2 - ((v - .215) / .075) ** 2) + .60 * np.exp(-((q[:, 0] + .120) / .050) ** 2 - ((v - .130) / .055) ** 2)
        gr = .22 + .34 * X["rub"] * ss((s + .5) / .8) + (.46 * rim + .40 * hand) * (.45 + .75 * ss((s + .5 * m + .4) / .9)) + (.25 if inside else .60) * soot * ss((org(X["P"], 9.0, 363) + .22 * soot + .14) / .62) + .12 * ss((org(X["P"], 8.0, 365) - .05) / .50); gr = np.clip(gr, 0, 1); sweat = .55 * ss((.040 - v + .016 * m + .006 * s) / .026)
    else:
        neck = ss((z - 1.415 + .030 * m + .016 * s) / .060) * (X["P"][:, 1] < .02); sweat = np.clip(neck, 0, 1); belly = np.exp(-(((X["P"][:, 0] - .02) / .11) ** 2 + ((z - 1.18) / .10) ** 2)) * (X["P"][:, 1] < 0); gr = .85 * M.near("kang", X["P"], .024) + .46 * belly * ss((m + .15) / .5) + .42 * ss((1.045 - z + .02 * m) / .05) * (ax < .3) + .30 * (ax > .42)
        gr = np.clip(gr * (.55 + .8 * ss((s + .5) / .8)) + .24 * ss((org(X["P"], 7.5, 360) - .06) / .34), 0, 1)
    gr = np.where(cuff, np.clip(.34 + .38 * ss((.024 - q[:, 1] + .010 * m) / .022) + .22 * m, 0, 1), gr); c, r = dirt(c, r, C["grease"], .92 * gr, .62, .87); c, r = (c, r) if hood else lived(c, r, X, F, mm)
    if rib.any(): cr = np.where(rib, X["tone"], .5); c = c * np.where(rib, .58 + .84 * cr, 1)[:, None] * np.where(cuff, .70, 1)[:, None]; c = mix(c, C["fleece_fade"] * .80, np.where(rib, .26 * ss((cr - .55) / .35) * ss((s + f + .5) / .9), 0))          # the ribs stand out pale and fluffy, dirt sits between them
    edge = np.exp(-((sweat - .42) / .16) ** 2); c = mix(c, np.array([.055, .046, .036]), .50 * sweat); c = mix(c, C["dust"], .28 * edge); r = r - .05 * sweat
    c = mix(c, C["dust"], .10 * ss((b + .6 * s - .05) / .5))
    if not hood: sp, rn = splat(X["P"], 29, .026, .35, .0006, .0050, 4.0, .30); c, r = dirt(c, r, C["mud"] * .8, sp * (.25 + .5 * rn) * ~cuff, .7, .9)
    ey = X["mat"] == 3; c[ey] = C["brass"] * .55; r[ey] = .5; ho = X["mat"] == 4; c[ho] = (.0035, .0032, .0030); r[ho] = .95; c, r = thread(c, r, X, C["fleece_fade"] * .9, .3); r = np.where(ey, r, np.maximum(r, .85)); return shade(c, X, .24 if hood else .42), r, np.where(ey, .8, 0), .00016 * h * ~ey
def jk_hood_in(X, SC, M, mm):
    """inside of the hood: the same knit, a little darker because no sun ever got there"""
    c, r, me, w = fleece(dict(X, N=X["N"] * 0), SC, M, mm, hood=True, inside=True); return c * .84, r, me, w
def jk_lining(X, SC, M, mm):
    """inside of the jacket. 1: facing, the same canvas as outside, but neither sun nor street ever got there; 2: brown blanket cloth"""
    q = X["q"]; n = len(q); P = np.c_[q, np.full(n, .4)]; m, s, f = fbm(P * 13, 3, 163), fbm(P * 48, 3, 166), fbm(P * 160, 2, 169); w, h = jk_weave(q[:, 0] + .31, q[:, 1] + .17, mm); v = q[:, 1]
    c = mix(np.tile(C["canvas"], (n, 1)), C["canvas_fade"], .10 + .06 * m + .30 * wear(X)); c *= w[:, None]; gr = np.clip(.55 * np.exp(-(v / .012) ** 2) * (.7 + .6 * m) + .10 * ss((s + .3) / .6), 0, 1); c = c * (1 - .92 * gr[:, None] * (1 - JK_GREASY)); c = mix(c, C["mud"] * .5, .05)
    b = X["mat"] == 2; y = np.clip(X["tone"], 0, 1); d = np.tile(lin(74, 56, 42), (n, 1)) * (.62 + .66 * y + .10 * f)[:, None]; c = np.where(b[:, None], d, c); r = np.where(b, .95, .91 - .04 * gr); c, r = jk_thread(c, r, X, gr); return c * (1 - .55 * X["gap"])[:, None], r, 0, np.where(b, 0, .00008 * h)
def jk_lining_g(X, SC, M, mm):
    """turned-in edge of the hoodie: its own knit from behind"""
    q = X["q"]; w, h, t = SC["hoodie"](q[:, 0], q[:, 1]); P = np.c_[q, np.full(len(q), .4)]; s = fbm(P * 48, 3, 171); c = np.tile(C["fleece"] * .62, (len(q), 1)) * (np.clip(1 + 1.7 * (w - 1), .45, 1.7) * (1 + .12 * s))[:, None]; return mix(c, C["mud"] * .8, .20), np.full(len(q), .94), 0, .00016 * h

MUD = lin(53, 44, 34), lin(79, 67, 52), lin(110, 97, 79)          # soaked, damp, dry. Warmer than on the jacket: over blue cloth a duller brown turns mauve
DN_GROUND = [("front_r", [(.095, -.300), (.165, -.325), .088, 1.0]), ("front_r", [(.130, -.400), (.165, -.460), .060, .62]), ("front_l", [(.100, -.330), (.180, -.300), .076, .88]), ("front_l", [(.185, -.410), (.150, -.440), .050, .44]), ("back_r", [(.110, .055), (.200, .010), .092, .92]), ("back_l", [(.150, .035), (.205, -.030), .080, .74]), ("back_r", [(.150, -.130), (.175, -.200), .066, .46]), ("back_l", [(.090, -.300), (.130, -.360), .060, .40]), ("back_r", [(.030, -.040), (.020, -.110), .070, .50]), ("front_l", [(.030, -.060), (.050, -.130), .055, .42]), ("front_r", [(.022, -.275), (.034, -.365), .056, .34]), ("back_r", [(-.004, -.285), (.022, -.330), (.030, -.400), .062, .27])]          # ground-in dirt: piece, points of a line, reach, how much. Knees he crawls on, seat, hip he lies on; no two alike
def boggy(X, F, seed, mm):
    """what walking through mud leaves on trousers. It climbs the cloth from the hem and thins out over a hand's width and more, held by ever fewer threads; two older lines where it dried, broken; drops; plates of dried mud at the hem and crumbs and dust above them. Returns (soaked, lines, drops with their height and dryness, plates with height, number and shadow, dust)"""
    b, m, s, f = F; P, N, v = X["P"], X["N"], X["q"][:, 1]; e = v + .760; left = P[:, 0] > 0; back = ss((.35 + N[:, 1]) / 1.1); inner = ss((.20 - N[:, 0] * np.sign(P[:, 0])) / .9); L1 = fbm(P @ TURN[2] * (9, 9, 9), 3, seed); L2 = fbm(P @ TURN[4] * 27, 3, seed + 4); up_ = .078 + .060 * back + .022 * inner + .018 * (left < .5) + .085 * L1 + .030 * L2
    k = np.exp(-(np.maximum(e, 0) / np.maximum(up_, .018)) ** 1.25); soak = ground(1.14 * k, P, seed + 70, 0, (1, 1, .60)); o = np.zeros(len(P)); lines = o
    for i, (a_, w_) in enumerate(((1.45, .0030), (2.35, .0024))): d = e - a_ * up_ - .010 * L2 - .004 * s; lines = np.maximum(lines, (1 - .35 * i) * (np.exp(-(d / w_) ** 2) + .34 * ss(-d / .030) * ss((d + .05) / .05)) * ss((fbm(P @ TURN[5] * 15, 2, seed + 30 + i) + .10) / .30))
    dr, dh, dy = o.copy(), o.copy(), o.copy(); i = np.nonzero(e < .50)[0]
    if len(i): dr[i], dh[i], dy[i] = flown(P[i], "jeans", jn_drops, mm)
    T = lambda x, q, more: .004 + (.040 - .016 * left[q]) * back[q] + .012 * inner[q] + more + .034 * fbm(x @ TURN[6] * 24, 2, seed + 40) - (e[q] + x[:, 2] - P[q, 2]); a, hi, g_, sh = caked(P, lambda x, q: np.where(e[q] < .13, T(x, q, 0), -1), .0078, seed + 41, mm, .0013); dust = ss((T(P, slice(None), .024) + .012 * s) / .034) * (e < .16)
    return soak, lines, dr, dh, dy, a, hi, g_, sh, dust
DN_GRIME = np.array([.235, .195, .150]); DN_WIPE = [(-.088, -.010, 7, .230, .090, 1.0, 91), (.084, .010, -9, .250, .092, .9, 92), (-.120, -.130, 4, .170, .080, .6, 93), (.112, -.110, -13, .160, .078, .7, 94)]          # front pieces: u, v, lean, length, width, strength, seed
def denim(X, SC, M, mm):
    """indigo worn off in one long soft zone down the thigh, at knees and seat, left in seams, folds and between the legs. Filthy: grease on the thighs, brown knees, mud from the hems up"""
    P = X["P"]; F = b, m, s, f = field(P, 171); q = X["q"]; w, h, t = SC["jeans"](q[:, 0], q[:, 1]); n = len(b); z = P[:, 2]; o = np.zeros(n); u, v = q[:, 0], q[:, 1]; Ny = X["N"][:, 1]
    slub = .6 * noise3(np.c_[u * 1100, v * 34, o], 35) + .5 * noise3(np.c_[u * 480, v * 14, o + 3], 36); lam = max(.0021, 3.4 * mm); ph = (u * .84 + v * .54 + .00016 * noise3(np.c_[u * 200, v * 60, o], 37)) / lam; tw = np.sin(2 * np.pi * ph) * (.62 + .62 * D.hash1(np.floor(ph + .25), 38)) * (.86 + .30 * noise3(np.c_[u * 120, v * 40, o + 7], 39))          # the twill's ribs slant across the cloth, crisp and even, each as thick as its yarn; the yarns themselves are too fine for the texture and show only as a faint streakiness along the leg
    th = np.exp(-(np.abs(z - .70) / .25) ** 2.4) * (.30 + .70 * ss((.75 - Ny) / 1.6)); kn = M.near("knee", P, .080); se = M.near("seat", P, .105); W = wear(X); C_ = crook(X); between = ss(-X["N"][:, 0] * np.sign(P[:, 0]) * 1.5 - .35) * ss((z - .42) / .2) * ss((.90 - z) / .08)
    fade = np.clip(.23 + .35 * th + .34 * kn + .26 * se + .09 * b + .09 * m + .05 * s + .85 * W * (.55 + .5 * ss(s + .5)) - .24 * between, 0, 1); c = mix(np.tile(C["denim"], (n, 1)), C["denim_fade"], fade); c = mix(c, C["denim_dark"], np.clip(.62 * C_ - .2 * fade + .30 * between, 0, 1)); weave = np.clip(1 + .46 * (w - 1) + .040 * slub + .150 * min(1, .0028 / lam) * tw, .55, 1.5); c *= weave[:, None]; r = np.full(n, .90)
    tone = np.clip(X["tone"], 0, 1); cloth = X["mat"] == 0; hole = X["mat"] == 5; pale = mix(mix(np.tile(C["denim_fade"], (n, 1)), np.tile(C["bone"] * .82, (n, 1)), ss((tone - .45) / .40)), GROUND * 1.35, np.clip(.50 + .24 * s + .16 * m, 0, 1)); c = np.where(cloth[:, None], mix(c, pale * (.86 + .14 * weave)[:, None], np.clip(1.15 * tone, 0, .84)), c)          # bared yarns, as grubby as the cloth around them
    skin = mix(mix(np.tile(lin(138, 107, 89), (n, 1)), lin(134, 94, 78), .5 * ss((m + .2) / .6)), lin(54, 44, 35), np.clip(.40 + .60 * ss((.8 * s + .7 * m + .34) / .7) + .26 * f, 0, .94)) * .64          # a filthy knee in the shadow of the cloth
    c[hole] = mix(skin * (1 - .90 * X["gap"])[:, None], mix(np.tile(RAW, (n, 1)), GROUND * 1.2, np.clip(.56 + .26 * s, 0, 1)) * (.74 + .16 * f)[:, None], X["thread"])[hole]; r[hole] = .70 + .24 * X["thread"][hole]; dry = ~hole * 1.
    gr = .80 * M.near("npocket", P, .026) + .60 * M.near("bpocket", P, .024); gr = np.clip(gr * (.5 + .7 * ss((s + .4) / .8)) + .16 * ss((m + .10) / .7), 0, 1) * dry; c, r = dirt(c, r, C["grease"], .66 * gr, .66, .80)
    # weeks of hands wiped down his thighs: one dark zone without an outline, streaked along the leg, and in it the last few wipes. It runs on round the side seam
    lap = np.exp(-(np.abs(z - .745) / .205) ** 3) * (.30 + .70 * ss((.70 - Ny) / 1.35)); along = .52 * noise3(np.c_[P[:, 0] * 26, P[:, 1] * 26, z * 3.1], 441) + .34 * noise3(np.c_[P[:, 0] * 80, P[:, 1] * 80, z * 8.0], 442) + .20 * noise3(np.c_[P[:, 0] * 230, P[:, 1] * 230, z * 26], 443); big = org(P * (1, 1, .50), 2.9, 444, 4)
    grime = np.clip(ss((1.00 * lap + .80 * big + .44 * along - .26) / .98) * (.80 + .30 * along), 0, 1); wp = np.max([jk_wipe(u, v, *k) for k in DN_WIPE], 0) * ss((.35 - Ny) / .3); grime = np.maximum(grime, np.clip(1.7 * wp, 0, 1)) * dry; c = c * (1 - .80 * grime[:, None] * (1 - DN_GRIME)); r = r - .05 * grime; film = org(P * (1, 1, .50), 3.4, 380, 4); c = mix(c, GROUND * (1.05 + .22 * s)[:, None] * weave[:, None] ** .7, (.15 + .24 * ss((film + .30) / .80) + .12 * ss((s + .5 * f + .1) / .8) + .27 * ss((.52 - z) / .34) * (.6 + .8 * ss(m + .5 * s + .4))) * dry)
    # ground in: knees, seat, hips. Pressed in deepest where the cloth stands out, scraped along the leg, and rubbed bare again on the highest threads
    k = o + 1
    for i, (_, a) in enumerate(DN_GROUND): k = k * (1 - a[-1] * np.clip(1.22 * M.near("g%d" % i, P + (.016 * np.stack([noise3(P @ TURN[j] * 17, 90 + j) for j in (1, 2, 3)], 1)), a[-2]), 0, 1))
    k = 1 - k; g1 = ground(k, P, 470, h, (1, 1, .60)) * np.clip(.86 + .28 * ss((X["k2"] - 4) / 40), 0, 1.1) * dry; g1 = np.clip(g1, 0, 1); c = c * (1 - .46 * g1)[:, None]; c = mix(c, GROUND * (.92 + .20 * f + .16 * s)[:, None] * weave[:, None] ** .8, g1 * np.clip(.50 + .24 * m + .20 * b, .3, .72)); rub = .6 * noise3(np.c_[P[:, 0] * 34, P[:, 1] * 34, z * 15], 445) + .4 * noise3(np.c_[P[:, 0] * 120, P[:, 1] * 120, z * 44], 446) + .5 * f + .3 * tw; c = mix(c, MUD[2] * .92, .30 * g1 * ss((rub - .02) / .60)); r = r + (.94 - r) * g1
    blot = ss((org(P * (1, 1, .55), 3.6, 402) + .10 * m + .05 * s - .20) / .24) * ss((z - .36) / .20) * (.55 + .45 * ss((s + .5 * f + .35) / .6)); c, r = dirt(c, r, C["grease"], .40 * blot * dry, .62, .84)          # what he has sat and leant on
    st = org(P * (1, 1, .8), 6.6, 405) + .03 * f; c = c * (1 - .12 * ss((st - .10) / .07) * dry - .16 * np.exp(-((st - .105) / .013) ** 2) * ss((m + .1) / .5) * dry)[:, None]          # dried puddle water with what is left of its darker rim
    soak, lines, dr, dh, dy, a, hi, g_, sh, dust = boggy(X, F, 49, mm); soak, dr, a = soak * dry, dr * dry, a * dry; wv_ = weave[:, None] ** .8; c = c * (1 - .20 * lines * dry)[:, None]; c = mix(c, MUD[1] * wv_, .16 * lines * dry); c = c * (1 - .42 * soak)[:, None]; c = mix(c, mix(np.tile(MUD[0], (n, 1)), MUD[1], ss(.42 + .8 * m + .5 * s)) * (1.0 + .24 * s + .12 * f)[:, None] * wv_ * (1 - .18 * C_)[:, None], .76 * soak); r = r + (.95 - r) * soak
    grain = noise3(P * 760, 57) + .6 * noise3(P * 330, 58); c = mix(c, mix(np.tile(MUD[1], (n, 1)), MUD[2], .55 + .5 * m) * (.92 + .16 * f)[:, None] * wv_, .74 * dust * ss((.45 * f + .45 * s + .55 * grain + .22 * tw + .20 + .35 * dust) / .75) * dry); c = c * (1 - .26 * dr)[:, None]; c = mix(c, mix(np.tile(MUD[1] * .78, (n, 1)), MUD[2] * .74, ss((dy - .2) / .8)) * (1 + .18 * f)[:, None] * weave[:, None] ** .6, .84 * dr * (1 - .55 * soak)); c = c * (1 - .46 * sh * dry)[:, None]; c = mix(c, mix(np.tile(MUD[1] * .90, (n, 1)), MUD[2] * 1.02, np.clip(.02 + .58 * g_ + .62 * m + .28 * s, 0, 1)) * (.92 + .22 * f + .16 * s)[:, None], .92 * a)
    t_ = np.clip(X["thread"], 0, 1) * ~hole * (1 - .15 * X["gap"]) * (1 - .92 * a); dk = np.clip(.40 + .16 * fbm(P * 60, 2, 5) + .50 * np.max([soak, g1, .8 * dr], 0), 0, .93); c = mix(c, mix(np.tile(C["gold"] * .92, (n, 1)), c * 1.12, dk), t_ * .92); r = r + (.80 - r) * t_          # the sewing thread takes the colour of what the cloth lies in
    frayed_ = (v < -.7602) & cloth; tuft = ss(.5 + .9 * noise3(np.c_[u * 620, v * 40, o], 47) + .4 * noise3(np.c_[u * 1500, v * 90, o], 48)); c = np.where(frayed_[:, None], mix(c, MUD[1], .4) * (.16 + .95 * tuft)[:, None], c)          # the worn edge itself is a row of broken yarns
    return shade(c, X), r, 0, (.00007 * h + .000062 * tw * (1 - .35 * soak) + .000014 * slub) * ~hole * (1 - .8 * a) + hi * dry + dh * dry + .00016 * a * f + .0004 * tuft * frayed_

def leather(X, SC, M, mm):
    """dark oiled leather: dull all over, rubbed pale and scratched where it knocks against things, dust in the creases, dried mud only along the welt"""
    P = X["P"]; F = b, m, s, f = field(P * 1.6, 191); q = np.abs(X["N"]) ** 3; q /= q.sum(1, keepdims=True); u = [SC["leather"](P[:, a], P[:, c_]) for a, c_ in ((1, 2), (0, 2), (0, 1))]; w = sum(q[:, k] * u[k][0] for k in range(3)); h = sum(q[:, k] * u[k][1] for k in range(3)); n = len(b); z = P[:, 2]; W = wear(X)
    l = np.c_[np.abs(P[:, 0]), P[:, 1]] - BT.ORG; x, y = l @ BT.RT, l @ BT.FW; tongue = X["mat"] == 2; ey = X["mat"] == 3; over = z - BT.welt(np.clip(y, 0, .2825))
    toe = ss((y - .238 + .010 * m) / .030) * ss((.060 - z + .008 * s) / .026); heel = ss((.016 - y + .008 * m) / .018) * ss((.075 - z) / .03); ball = np.exp(-((y - .190) / .034) ** 2) * ss((np.abs(x) - .040) / .012) * ss((.052 - z) / .02); knock = np.clip(toe + .8 * heel + .7 * ball, 0, 1)
    Pw = P + .0040 * np.stack([noise3(P @ TURN[k] * 42, 80 + k) for k in (0, 1, 2)], 1); lines = sum(ss((noise3(np.c_[(Pw @ TURN[i][0]) * 1300, (Pw @ TURN[i][1]) * (55 + 20 * i), Pw @ TURN[i][2] * 90], 60 + i) - .36 - .03 * i) / .16) * ss((noise3(P @ TURN[i + 2] * (60 + 25 * i), 70 + i) - .02) / .25) for i in range(5))          # scratches: single ones, each group its own way, curved a little
    fade = np.clip(.06 + .14 * b + .10 * m, 0, 1); c = mix(np.tile(C["leather"], (n, 1)), C["leather_worn"], fade); pale = np.clip(knock * (.22 + .50 * ss((s + .8 * m + .10) / .5) + .45 * np.clip(lines, 0, 1)) + .16 * np.clip(lines, 0, 1) + .55 * W * ss((s + .8 * m + .45) / .8), 0, 1); c = mix(c, C["leather_worn"], .86 * pale); c *= (w ** .5)[:, None]
    r = .74 + .05 * s + .08 * pale; shine = toe * ss((.4 * m - s - .05) / .3) * (1 - np.clip(lines, 0, 1)); r = r - .16 * shine; dark = crook(X); c = mix(c, C["grease"], .72 * dark); c[tongue] *= .60; r = np.where(tongue, .84, r)
    c = mix(c, C["dust"], (.07 + .16 * ss((org(P, 16, 440) + .22) / .6)) * (.55 + .45 * ss((X["N"][:, 2] + .1) / .6))); toe_, heel_ = ss((y - .205) / .05), ss((.045 - y) / .04); inner = ss((.010 - x) / .040); line = .013 + .015 * heel_ + .010 * toe_ + .008 * inner + .030 * fbm(P * 22, 3, 441) + .012 * m + .006 * s
    film = np.clip(.88 * ss((line - over) / .011 + .5) + .26 * ss((X["N"][:, 2] - .35) / .5) * ss((s + .8 * m + .05) / .5) + .55 * dark * ss((.100 - z) / .05), 0, 1); c = mix(c * (1 - .20 * film)[:, None], mix(np.tile(MUD[0] * 1.15, (n, 1)), MUD[1], ss(.55 + .9 * m + .6 * s)) * (1.02 + .20 * f)[:, None], .80 * film); r = r + (.94 - r) * film; d1, r1 = splat(P, 446, .0120, .66, .0004, .0024, 3.0, .24); d2, r2 = splat(P, 456, .0260, .50, .0008, .0021, 3.6, .40); hi = ss((.115 - over + .020 * m) / .085); dr = np.maximum(d1 * ss((hi - r1) / .12 + .5), d2 * ss((hi * .85 - r2) / .12 + .5)) * (.35 + .65 * ss((f + .8 * s + .30) / .6)); c = mix(c, mix(np.tile(MUD[1] * .80, (n, 1)), MUD[2] * .60, ss((f + s + .1) / .5)), .70 * dr); r = r + (.94 - r) * dr
    low = ss((.010 + .010 * heel_ + .006 * toe_ + .016 * fbm(P * 30, 2, 449) - over) / .010); T = .009 + .010 * heel_ + .006 * toe_ + .016 * fbm(P * 30, 2, 449) - over; ck, hi, g_, sh = caked(P, lambda x, i: np.where(over[i] < .05, T[i] - .014 * (1 - ss((fbm(x @ TURN[2] * 30, 2, 453) + .30 * low[i] + .12) / .34)), -1), .0056, 455, mm, .0009); welt = np.exp(-(np.maximum(over - .0015, 0) / (.0050 + .0040 * np.clip(m + .4 * s, -.6, 1))) ** 2) * ss((m + .8 * s + .60 + .5 * f) / .7) * (over < .045); c = mix(c, MUD[2] * (.80 + .20 * f + .16 * s)[:, None], .66 * welt * ss((f + .8 * s + .55) / .7)); c = mix(c, MUD[2] * .84, .50 * ss(low / .6) * ss((f + .7 * s + .6) / 1.0)); c = c * (1 - .24 * sh)[:, None]; c = mix(c, mix(np.tile(MUD[1] * .95, (n, 1)), MUD[2], np.clip(.12 + .50 * g_ + .5 * m + .25 * s, 0, 1)) * (.94 + .16 * f + .12 * s)[:, None], .86 * ck); cake = np.maximum(ck, .6 * welt); r = r + (.95 - r) * cake
    c[ey] = C["brass"] * .42; r = np.where(ey, .50, r); c, r = thread(c, r, X, C["tan"] * (1 - .52 * np.maximum(film, .8 * low))[:, None], .6); return shade(c, X), r, np.where(ey, .85, 0), .00010 * h * (1 - .6 * cake) * (1 - .5 * dark) - .00006 * np.clip(lines, 0, 1) * knock + .00016 * welt * (.7 + .5 * f) + hi

def rubber(X, SC, M, mm):
    """dark rubber, scuffed at its edges and caked with mud: on the lowest centimetre, in the grooves, on top of the welt and in patches in between. Underneath the mud sits between the lugs, and the lugs he walks on most are worn grey"""
    P = X["P"]; F = b, m, s, f = field(P * 1.8, 211); n = len(b); tread = X["mat"] == 7; z = P[:, 2]; c = np.tile(C["rubber"], (n, 1)) * (1 + .16 * s + .10 * f)[:, None]; r = np.full(n, .86); c = mix(c, lin(92, 84, 74), .42 * wear(X) * ~tread * ss((s + .7 * m + .4) / .7)); c = mix(c, lin(88, 83, 76), np.where(tread, .70 * np.clip(X["rub"], 0, 1) * (.7 + .5 * s), 0))
    low = ss((.0125 - z + .0110 * m + .0050 * s) / .0065); up = ss((X["N"][:, 2] - .25) / .4); shape = org(P, 30, 447); k = np.clip(.16 + .34 * low * ss((.8 * m + .4 * s + .95) / .9) + .70 * up * ss((s + .7 * m + .60) / .7) + .75 * X["gap"] * ss((m + .7) / .5) + .12 * ss((shape + .6 * s + .5 * f) / .6), 0, 1); t = np.clip(X["tone"], 0, 1); k = np.where(tread, np.maximum(t, .16 + .12 * s), k); k = k * (1 - .75 * (np.clip(X["thread"], 0, 1) > .3) * ~tread)
    c = mix(c, mix(np.tile(MUD[0] * 1.1, (n, 1)), MUD[1], ss(.5 + 1.0 * m + .5 * s)) * (1.02 + .20 * f)[:, None], .84 * np.maximum(k, .42 + .22 * m + .12 * s)); dry = np.where(tread, ss((.7 * shape + .5 * s + .4 * f + .35 * m - .06) / .50) * ss((k - .35) / .5), .8 * np.maximum(up, X["gap"]) * ss((.30 * s + .55 * f + .35 * m + .40) / 1.0)); c = mix(c, MUD[2] * (.80 + .22 * f)[:, None], np.where(tread, .50, .42) * dry); T = .0095 + .0080 * fbm(P * 12, 2, 461) + .0040 * m - z; cake, hi, g_, sh = caked(P, lambda x, i: np.where(tread[i], -1., T[i] + z[i] - x[:, 2] + .0050 * X["gap"][i]), .0046, 463, mm, .0008, .6); dust = ss((T + .007) / .010) * ss((s + .8 * f + .35) / .8) * ~tread; c = mix(c, MUD[1] * (.95 + .2 * f)[:, None], .42 * dust); c = c * (1 - .35 * sh)[:, None]; c = mix(c, mix(np.tile(MUD[1] * .80, (n, 1)), MUD[2] * .94, np.clip(.08 + .50 * g_ + .5 * m + .25 * s, 0, 1)) * (.94 + .20 * f)[:, None], .90 * cake); k = np.maximum(k, cake); c = mix(c, lin(116, 112, 104) * (1 + .3 * s)[:, None], .9 * (X["tone"] > 1.5)); r = r + (.95 - r) * k; c, r = thread(c, r, X, C["tan"] * .8, .7); return shade(c, X), r, 0, .00012 * f + .00022 * k * s + .00020 * dry * ~tread + hi

def beanie(X, SC, M, mm):
    """weeks on an unwashed head: sweat has crept up the ribs from the edge and left a pale line of salt, hands have pulled at the cuff, a wall and a machine have rubbed off on it, dust lies on top"""
    import parts as PT
    H = PT.Hat(); P_, l_, tn = H.prof(); F = b, m, s, f = field(X["P"], 231); q = X["q"]; P = X["P"]; n = len(b); cuff = X["tone"] > .5; w, h, _ = SC["knit"](q[:, 0], q[:, 1]); top = ss((X["h"] - np.where(cuff, -.0002, -.0001)) / .0009); fade = np.clip(.20 + .14 * b + .14 * m + .30 * top + .55 * X["rub"] + .20 * ss((X["N"][:, 2] - .2) / .6), 0, 1); c = mix(np.tile(C["rust"], (n, 1)), C["rust_fade"], fade); c *= (.58 + .50 * top)[:, None] * np.clip(1 + .7 * (w - 1), .6, 1.5)[:, None]; fuzz = noise3(np.c_[P * 900], 41); c *= (1 + .10 * fuzz)[:, None]; r = np.full(n, .95)
    a = np.arctan2(P[:, 0], -P[:, 1]); at = lambda g, k: np.exp(-((np.mod(a - g + np.pi, 2 * np.pi) - np.pi) / k) ** 2); up = np.where(cuff, q[:, 1] - tn, 9.); rib = noise3(np.c_[a * 34, up * 40, up * 0], 44); o1 = org(P, 13, 420); o2 = org(P, 30, 422); g = lambda c_, r_: np.exp(-(((P - c_) / r_) ** 2).sum(1))
    # a line that dirty sweat has reached, and an older one further up
    line = .0085 + .0095 * at(0, .75) + .0050 * at(1.9, .5) + .0060 * at(-1.6, .4) + .0170 * o1 + .0110 * o2 + .0020 * rib + .0016 * s; wet = ss((line - up) / .0085 + .5) * (.62 + .38 * ss((.007 - up) / .012)); salt = np.exp(-((up - line - .0050) / .0019) ** 2) * ss((o2 + .5 * m - .02) / .3); old = ss((line * 1.5 + .0095 + .007 * o2 - up) / .006 + .5); rim2 = np.exp(-((up - line * 1.5 - .0095 - .007 * o2 - .003) / .0013) ** 2) * ss((s - .02) / .3)
    grab = np.clip(at(.62, .24) + .80 * at(-.80, .30) + .55 * at(2.5, .30), 0, 1) * cuff * ss((.9 * o1 + .5 * o2 + .30) / .42)
    # soot from leaning on a wall (his left, across the fold), oil from a machine (right front of the crown), and vaguer patches all over
    k1 = g((.084, -.052, 1.836), (.060, .046, .030)); soot = ss((k1 + .62 * o1 + .34 * o2 + .14 * s - .36) / .34); k2 = g((-.050, -.082, 1.862), (.030, .034, .019)); oil = ss((k2 + .40 * o2 + .10 * s - .46) / .12); k3 = g((-.030, .085, 1.846), (.050, .050, .024)); mark = ss((k3 + .70 * o1 + .30 * o2 - .50) / .30); vague = ss((o1 + .05) / .34)
    gr = np.clip(.26 + .50 * vague + .30 * ss((o2 - .02) / .3) + .62 * grab + .30 * old * cuff + .40 * X["gap"], 0, 1); c, r = dirt(c, r, C["grease"], .82 * gr, .62, .80); c = mix(c, (.0175, .0118, .0082), .80 * wet); r = r - .07 * wet - .06 * grab; c = mix(c, (.0135, .0120, .0110), np.clip(.80 * soot * (.62 + .38 * top) + .50 * mark, 0, .85)); c = mix(c, (.0110, .0082, .0060), .84 * oil); r = r - .03 * oil; c = c * (1 - .45 * X["gap"])[:, None]
    c = mix(c, (.215, .190, .155), np.clip(.17 * salt + .08 * rim2, 0, .3) * (.45 + .55 * top) * cuff)
    # dust and lint
    high = np.maximum(ss((X["N"][:, 2] - .05) / .6), .8 * np.exp(-((up - (l_[P_[:, 0].argmax()] - tn) + .002) / .006) ** 2)); du = high * ss((org(P, 10, 426) + .30 + .24 * s + .14 * f) / .62) * (.40 + .75 * top); c = mix(c, C["dust"] * 1.15, np.clip(.06 * top + .42 * du * (1 - .7 * oil) * (1 - .5 * vague), 0, .5)); pill = ss((noise3(P * 420, 43) - .55) / .14) * ss((m + .35) / .5); c = mix(c, C["rust_fade"] * 1.15, .30 * pill * (1 - .6 * wet)); lint = splat(P, 47, .011, .42, .00016, .00075, 2.4, .5)[0] * ss((o2 + .25) / .4); c = mix(c, (.30, .275, .235), .55 * lint * (1 - .7 * wet))
    # a ladder where a stitch has dropped, a moth hole near the fold: dark behind, thin threads left across, fuzzy loops round it
    hurt = np.zeros(n); lace = np.zeros(n)
    for ang, lo, hi, wd in ((.36, .083, .118, .0022), (-1.05, .078, .097, .0017)):
        d = (np.mod(a - ang + np.pi, 2 * np.pi) - np.pi) * .095; v = np.where(cuff, -1., q[:, 1] - .10); e = ss((v - lo) / .004) * ss((hi - v) / .012); k = e * ss((wd * (.45 + .55 * e) - np.abs(d + .0006 * m)) / .0006); rung = np.exp(-((np.mod(v + .0004 * s, .0026) - .0013) / .00038) ** 2); hurt = np.maximum(hurt, k * (1 - .85 * rung)); lace = np.maximum(lace, e * np.exp(-((np.abs(d + .0006 * m) - wd) / .0007) ** 2))
    for ang, v0, rr in ((-.52, .0385, .0030), (1.32, .0290, .0021)):
        d = np.hypot((np.mod(a - ang + np.pi, 2 * np.pi) - np.pi) * .104, up - v0) * (1 + .34 * o2 + .30 * s); k = ss((rr - d) / .0007); thr = np.exp(-(noise3(np.c_[P * (420, 420, 900)], 48) / .16) ** 2); hurt = np.maximum(hurt, k * (1 - .45 * thr)); lace = np.maximum(lace, np.exp(-((d - rr - .0005) / .0009) ** 2))
    c = mix(c, C["rust_fade"] * (1.05 + .3 * f)[:, None], .55 * lace * (1 - hurt)); c = c * (1 - .84 * hurt)[:, None]; return shade(c, X), np.clip(r, .45, .97), 0, .00010 * h + .00005 * fuzz + .00006 * pill - .00050 * hurt + .00012 * lace

def plain(base, rough=.92, metal=0.0, worn=None, gr=.4, amp=.00008):
    def f(X, SC, M, mm):
        q = np.c_[X["q"] * 1.0, np.full(len(X["q"]), .3)]; m, s = fbm(q * 14, 3, 5), fbm(q * 90, 3, 9); n = len(q); c = np.tile(base, (n, 1)) * (1 + .22 * m + .14 * s)[:, None]; r = np.full(n, rough)
        if worn is not None: c = mix(c, worn, ss((X["h"] - .0001) / .0003) * (.5 + .5 * ss(s + .5)))
        c, r = dirt(c, r, C["grease"], gr * ss((s + .5) / .8), .7); c = c * np.clip(X["ao"], 0, 1)[:, None]; return c, r, metal * (1 - .6 * gr * ss((s + .5) / .8)), amp * noise3(q * 900, 3)
    return f
RAW = lin(181, 175, 161)          # undyed cotton that has seen some weather
def frayed(X, SC, M, mm):
    """loose threads: undyed cotton, faded blue or the jacket's canvas, twisted; muddy at the trouser hems, greasy at the jacket, dusty in the torn knee"""
    q = X["q"] / FG.DENS; F = FG.look(q, mm / FG.DENS); k, t, al, sd = F["kind"], F["tone"], F["along"], F["side"]; n = len(q); o = np.zeros(n); bx = lambda *N: np.any([(q[:, 0] > FG.AT[i][0] - .0008) & (q[:, 0] < FG.AT[i][0] + FG.AT[i][2] + .0008) & (q[:, 1] > FG.AT[i][1] - .0012) & (q[:, 1] < FG.AT[i][1] + FG.AT[i][3] + .0008) for i in N], 0); hem, cv, wb, jh = bx("back", "front"), bx("canvas"), bx("knee", "slit"), bx("elbow", "snag")
    c = np.where((k < .5)[:, None], RAW, np.where((k < 1.5)[:, None], mix(np.tile(C["denim_fade"], (n, 1)), C["bone"], .22), C["canvas_fade"] * 1.05)); c = c * (.74 + .40 * t + .13 * np.sin(6.283 * (al / .0011 + .30 * sd)) + .10 * noise3(np.c_[q * 2600, o], 5))[:, None]; s = noise3(np.c_[q * 330, o + 3], 6); m = noise3(np.c_[q * 95, o + 5], 7); v = q[:, 1] - np.where(cv, FG.AT["canvas"][1], FG.AT["back"][1])
    k_ = np.where(hem, .93 + .06 * s + .05 * m - .05 * ss((v - .004) / .009), np.where(cv | jh, .58 + .26 * s, np.where(wb, .82 + .14 * s + .12 * m, .56 + .3 * s))); c = mix(c, np.where(hem[:, None], MUD[1] * (.80 + .45 * t + .5 * m)[:, None], np.where((cv | jh)[:, None], GROUND * .9, GROUND * (1.0 + .3 * t)[:, None])), np.clip(k_, 0, .95)); c = mix(c, MUD[2] * .85, .40 * hem * ss((s + .6 * m - .22) / .25)); deep = ss((F["h"] - .00004) / .00055); return c * (.62 + .38 * deep)[:, None], np.full(n, .95), 0, 0 * o
PAINT = dict(fray=frayed, jacket=canvas, sleeve=lambda *a: canvas(*a, sleeve=True), collar=cord, hoodie=fleece, hood=lambda *a: fleece(*a, hood=True), jeans=denim, boot=leather, sole=rubber, hat=beanie, lining=plain(lin(62, 53, 45)), lining_g=plain(lin(60, 59, 60)), lining_d=plain(lin(96, 100, 106), gr=.7), hood_in=plain(lin(80, 78, 78), gr=.45), button=plain(C["brass"] * .62, .46, .85, C["brass"] * 1.2, .7, .00002), string=plain(lin(128, 120, 106), gr=.75), lace=plain(lin(112, 98, 78), gr=.75))
PAINT.update(hood_in=jk_hood_in, lining=jk_lining, lining_g=jk_lining_g)          # the insides of jacket, hood and hoodie

# ---------------------------------------------------------------- skin
def paint_skin(R, out, only=None):
    t0 = time.time(); B = Buffers("skin", R); codes = CODE; s, _ = pickle.load(open(HERE + "/cache/game%s.pkl" % os.environ.get("TRIAL", ""), "rb"))["atlas"]["skin"]; mm = 1 / s / R; part = np.asarray(B.part)
    if only == ["init"]: layer(B, R, True); return
    col, ro, _, _ = layer(B, R); step = 1 << 19
    for nm, cd in codes.items():
        if only and nm not in only: continue
        ys, xs = np.nonzero(part == cd)
        for i in range(0, len(ys), step):
            y, x = ys[i:i + step], xs[i:i + step]; g = lambda a: np.asarray(a[y, x], np.float32)
            if nm[:3] == "eye":
                c, r = SK.eye(g(B.q).astype(float), 1 if nm[-1] == "l" else -1); col[y, x] = c; ro[y, x] = r
            elif nm in ("tooth", "gum", "tongue"): c, r = SK.wet(nm, g(B.P).astype(float), g(B.ao).astype(float), g(B.gap).astype(float), g(B.rub).astype(float)); col[y, x] = c; ro[y, x] = r
            else:
                c, r = SK.colour("head" if nm == "head" else "hand", g(B.rest).astype(float), g(B.h), g(B.ao), g(B.gap), g(B.rub), -1 if nm == "hand_r" else 1)
                if nm != "head": c, r = SK.worn(g(B.rest).astype(float), c, r, -1 if nm == "hand_r" else 1, g(B.h), g(B.ao), g(B.gap), g(B.rub)); c, r = SK.soiled(g(B.rest).astype(float), c, r, -1 if nm == "hand_r" else 1, g(B.h), g(B.gap), g(B.rub))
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

if __name__ == "__main__":
    a = sys.argv; R = int(a[2]); (paint_cloth if a[1] == "cloth" else paint_skin)(R, a[3] if len(a) > 3 else OUT, a[4:] or None)
