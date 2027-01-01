"""Paints the Oxfords and the socks and writes the finished parts: cache/final/shoes_{upper,sole,laces}.npz, socks_cloth.npz and ../textures/businessman/{Shoes,Socks}_{BaseColor,Normal,MOS}.png.
Every grid of shoes.py is one rectangle of an atlas, so a texel knows its row and column, its place on the last and with that every seam and crease.   python shoes_tex.py [size, 4096] [socks size, 1024]   (SUIT_TEX, SUIT_OUT = other folders for trials)
Thinning for the game: the parts are regular grids, the last column repeats the first; GRIDS in every npz lists their rows and columns in order. A light mesh is a choice of rows and columns and keeps the unwrap."""
import sys, time
from shoes import *
import cv2
OUT_T = os.environ.get("SUIT_TEX", os.path.join(os.path.dirname(HERE), "textures", "businessman")); OUT_P = os.environ.get("SUIT_OUT", HERE + "/cache/final"); SRC = os.path.join(os.path.dirname(HERE), "source_cc0", "polyhaven"); A = 4096
def lin(*c): c = np.array(c) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(x): return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def mix(a, b, t): return a + (b - a) * np.clip(t, 0, 1)[..., None]
RECT = dict(upper=[(8, 8, 4080, 1300), (8, 1316, 4080, 1300)], sole=[(8, 2624, 4080, 170), (8, 2802, 4080, 170)], heel=[(8, 2980, 2030, 236), (2050, 2980, 2030, 236)], under=[(8, 3224, 1060, 440), (1080, 3224, 1060, 440)], tip=[(2152, 3224, 440, 440), (2604, 3224, 440, 440)], tongue=[(8, 3672, 488, 416), (504, 3672, 488, 416)], lace=(1020, 3672, 3068, 90), ring=(1020, 3780, 120, 60))
C = dict(leather=lin(33, 32, 31), deep=lin(20, 19, 19), raw=lin(112, 107, 100), lining=lin(104, 88, 68), thread=lin(42, 40, 38), welt=lin(44, 41, 38), edge=lin(34, 31, 29), stack=lin(33, 30, 28), rubber=lin(30, 29, 28), sole=lin(92, 74, 56), lace=lin(31, 30, 30), dark=lin(13, 12, 11), dust=lin(124, 117, 105), mud=lin(92, 77, 59), salt=lin(158, 153, 143), sock=lin(44, 48, 58))
def turned(k): q, u = np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3))); return q * np.sign(np.diag(u))
def fb(P, k, o=4, seed=0):
    """layered noise, every layer turned another way"""
    q = P.reshape(-1, 3); r = 0; a = 1; s = 0
    for i in range(o): r = r + a * noise3(q @ turned(seed + i) * k * 2 ** i + 13.7 * i, seed + i); s += a; a *= .55
    return (r / s).reshape(P.shape[:-1])
_d = cv2.imread(SRC + "/brown_leather/brown_leather_disp_2k.jpg", 0).astype(np.float32); _d -= cv2.GaussianBlur(_d, (0, 0), 24, borderType=cv2.BORDER_REFLECT); _d /= _d.std()
def grain(P, N, size=.17):
    """scanned leather from three sides, no finer than the texels, laid over itself crosswise; fine as calf"""
    global _d
    if _d.shape[0] == 2048: k = max(1, round(.64 / 4080 / (size / 2048) * 4096 / A * 1.3)); _d = cv2.resize(_d, (2048 // k, 2048 // k), interpolation=cv2.INTER_AREA); _d /= _d.std()
    n = _d.shape[0]; w = np.abs(N) ** 4; w /= w.sum(-1, keepdims=True); f = lambda u, v: cv2.remap(_d, np.mod(u / size * n, n - 1).astype(np.float32), np.mod(v / size * n, n - 1).astype(np.float32), cv2.INTER_LINEAR); h = lambda u, v: .72 * (f(u, v) + f(v + .37, u)); return w[..., 0] * h(P[..., 1], P[..., 2]) + w[..., 1] * h(P[..., 0], P[..., 2]) + w[..., 2] * h(P[..., 0], P[..., 1])
def close(G): return np.concatenate([G, G[:, :1]], 1)
def nrm(G, outward=None):
    """normals of a grid closed round its columns"""
    n = kit.vertex_normals(G.reshape(-1, 3), grid_tris(*G.shape[:2])).reshape(G.shape); s = np.sign(((G - G.mean((0, 1))) * n).sum()) if outward is None else outward; return n * s
class Isle:
    """one grid on an atlas"""
    def __init__(self, rect, G, dens=None, size=None):
        S = size or A; k = 1 if size else A / 4096; x, y, w, h = (int(round(q * k)) for q in rect); self.r = (x, y, w, h); G = close(G); self.G = G; n, m = G.shape[:2]; l = np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1) * (1 if dens is None else dens(np.arange(n - 1) + .5)); l = np.r_[0, np.cumsum(l)]; self.v = l / l[-1]
        self.uv = np.stack(np.broadcast_arrays((x + .5 + np.linspace(0, 1, m)[None] * (w - 1)) / S, 1 - (y + .5 + (1 - self.v[:, None]) * (h - 1)) / S), -1); r = np.interp(1 - np.arange(h) / (h - 1), self.v, np.arange(n)); self.my, self.mx = (q.astype(np.float32) for q in np.broadcast_arrays(r[:, None], np.linspace(0, m - 1, w)[None])); self.P = self.map(G); self.su = self.step(1); self.sv = self.step(0)
    def map(self, F, closed=True): F = np.asarray(F, np.float32); F = F if closed else close(F); return cv2.remap(F, self.mx, self.my, cv2.INTER_LINEAR)
    def step(self, ax): d = np.linalg.norm(np.gradient(self.P.astype(float), axis=ax), axis=-1).astype(np.float32); return np.maximum(cv2.GaussianBlur(d, (0, 0), 6 * A / 4096 + 1), 2e-5)
    def put(self, T, col, H, rough, ao, metal=0.): x, y, w, h = self.r; write(T, x, y, col, np.gradient(H, axis=1) / self.su, np.gradient(H, axis=0) / self.sv, rough, ao, metal)
def write(T, x, y, col, gx, gy, rough, ao, metal=0.):
    n = unit(np.stack([-gx, gy, np.ones_like(gx)], -1)); s = (slice(y, y + gx.shape[0]), slice(x, x + gx.shape[1])); T["c"][s] = col; T["n"][s] = n; T["m"][s] = np.stack(np.broadcast_arrays(metal, ao, 0., 1 - rough), -1); T["k"][s] = 1
def atlas(S): return dict(c=np.zeros((S, S, 3), np.float32), n=np.tile(np.float32([0, 0, 1]), (S, S, 1)), m=np.zeros((S, S, 4), np.float32), k=np.zeros((S, S), np.uint8))
def store(T, name):
    """fills the gaps between the islands with the nearest texel and writes the three pictures"""
    _, l = cv2.distanceTransformWithLabels(1 - T["k"], cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); yy, xx = np.nonzero(T["k"]); i = np.zeros(l.max() + 1, np.int64); i[l[yy, xx]] = np.arange(len(yy)); hole = T["k"] == 0; i = i[l[hole]]; q8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8)
    for k in "cnm": T[k][hole] = T[k][yy[i], xx[i]]
    cv2.imwrite(OUT_T + "/%s_BaseColor.png" % name, q8(srgb(np.maximum(T["c"], 0)))[..., ::-1]); cv2.imwrite(OUT_T + "/%s_Normal.png" % name, q8(T["n"] * .5 + .5)[..., ::-1]); cv2.imwrite(OUT_T + "/%s_MOS.png" % name, q8(T["m"])[..., [2, 1, 0, 3]])
def stitch(v, l, off, pitch=.0027, ln=.0020, r=.00032):
    """a row of stitches at distance `off` inside an edge: thread height 0..1, and the dimple it pulls into the leather"""
    s = np.abs((l / pitch) % 1 - .5) * pitch; d = np.hypot(np.maximum(s - (ln / 2 - r), 0), v - off) / r; return np.sqrt(np.clip(1 - d * d, 0, 1)), np.exp(-((v - off) / (2.2 * r)) ** 2)
def scratches(I, where, n, seed, length=(.004, .022), width=(.00018, .0005), tilt=.30):
    """single strokes with a sweep and a taper, as kerbs, pedals and door sills leave them; `where` (0..1) says how likely a place is to be hit"""
    w, h = I.r[2:]; r = np.random.default_rng(seed); o = np.zeros((h, w), np.float32); p = cv2.resize(where.astype(np.float32), (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA).astype(float).ravel(); j = r.choice(len(p), n, p=p / p.sum()); cy, cx = np.divmod(j, max(1, w // 8)); mm = 1 / np.median(I.su)
    for x, y in zip(cx * 8 + r.uniform(0, 8, n), cy * 8 + r.uniform(0, 8, n)):
        L, t, k = r.uniform(*length) * mm * r.uniform(.4, 1), r.normal(0, tilt), r.normal(0, .25); m = r.integers(1, 5); a0 = r.uniform(.35, 1)
        for q in range(m):          # a stroke is a bundle of a few lines
            u = np.linspace(-.5, .5, 14); d = np.c_[x + u * L * np.cos(t) + r.normal(0, .06) * L, y + u * L * np.sin(t) + k * u * u * L + r.normal(0, .0006) * mm]; g = a0 * r.uniform(.4, 1) * (1 - np.abs(2 * u) ** 2.2); wd = r.uniform(*width) * mm
            for i in range(13):
                v = float(max(g[i], 0))
                if v > .03: cv2.line(o, tuple(int(c * 16) for c in d[i]), tuple(int(c * 16) for c in d[i + 1]), v, max(1, int(round(wd))), cv2.LINE_AA, 4)
    return cv2.GaussianBlur(o, (0, 0), .55)
def soft(fn, *maps):
    """evaluates smooth functions on every second texel"""
    h, w = maps[0].shape[:2]; r = fn(*[m[::2, ::2] for m in maps]); up = lambda a: cv2.warpAffine(a.astype(np.float32), np.float32([[2, 0, 0], [0, 2, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float); return {k: up(v) for k, v in r.items()} if isinstance(r, dict) else tuple(up(v) for v in r)
def earth(shape, k): return mix(np.broadcast_to(C["mud"], shape + (3,)), C["dust"], k)

RIBS = 118          # of a sock
def paint_upper(I, U, side, ao):
    P0 = I.map(U["last"], False).astype(float); e, f = (I.map(U[k], False).astype(float) for k in "ef"); W = I.P.astype(float) + (side * 3.1, 0, 0); N = I.map(nrm(U["P"]), False); x, y, z = P0[..., 0], P0[..., 1], P0[..., 2]; m = soft(panels, P0); over = z - welt(y); out = ss(e / .0006 + 1); fac = f > .5; T = np.zeros(x.shape); D = np.zeros(x.shape); gap = np.zeros(x.shape); rub = np.zeros(x.shape); st = lambda v, w: ss(v / w * .5 + .5); vm = st(m["vamp"], .0006); ct = st(m["counter"], .0006)
    for k, rows, on in (("cap", (.0015, .0064), 1.), ("vamp", (.0014, .0034), 1.), ("counter", (.0014, .0034), (e > PAD) * 1.)):
        for o in rows: t, d = stitch(m[k], m[k + "_l"] + .0011 * (o > .003), o); T = np.maximum(T, t * on); D = np.maximum(D, d * on)
        gap = np.maximum(gap, np.exp(-((m[k] + .0004) / .0007) ** 2)); rub = np.maximum(rub, np.exp(-((m[k] - .0005) / .0011) ** 2))
    way = np.where(fac, y * 1.12 + (x > mid_x(y)) * .0007, z * .6 + y)
    for v, l, o, on in ((e, way, .0017, fac * 1.), (e, way, PAD, ~fac * 1.), (m["stay"], m["stay_l"], -.0010, (1 - vm) * (e > PAD)), (m["stay"], m["stay_l"], .0010, (1 - vm) * (e > PAD))): t, d = stitch(v, l + o, o); T = np.maximum(T, t * on); D = np.maximum(D, d * on)
    l = m["cap_l"]; hole = ss((.00082 - np.hypot(np.abs((l / .0046) % 1 - .5) * .0046, m["cap"] - .00395)) / .0003) * ss((over - .004) / .003)          # the row of punched holes on the cap
    va, ro = soft(lambda p: folds(p, side, .0011), P0); vb, rb = soft(lambda p: folds(p + (.004, .0032, 0), side + 5, .0006), P0); near = ss((va + ro) * 3); crack = np.clip(.8 * va + .5 * vb * near, 0, 1)
    Ey = np.array([q[0] for r in eyelets(U) for q in r]); dy = cKDTree(Ey).query(I.P.reshape(-1, 3), distance_upper_bound=.01)[0].reshape(x.shape).clip(0, .01); eye = ss((.0065 - dy) / .004)
    n1, n2, n3, n4, n5 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21), fb(W, 26, 4, 31), fb(W, 420, 2, 25); g = grain(I.P + side, N); toe, heel_ = ss((y - .232 + .012 * n1) / .038), ss((.022 - y + .010 * n1) / .026); up = ss((N[..., 2] - .25) / .6); inn = 1 - out
    H = .00030 * T - .00016 * D - .00030 * gap + .000015 * g * (1 - T) - .00030 * crack - .0006 * hole + .000025 * n3 - .00008 * near * ss((np.abs(fb(W * (1, 1, .4), 260, 2, 51)) * -1 + .10) / .10)          # small wrinkles between the creases
    c = np.broadcast_to(C["leather"], x.shape + (3,)) * (1 + .12 * n1 + .10 * n4 + .012 * g)[..., None]; rough = .55 + .05 * n2 + .03 * n4          # black, its shine gone
    pol = np.clip(ss((m["counter"] - .002) / .006) * ss((over - .010 + .008 * n1) / .012) * (1 - .6 * ss((n4 - .05) / .3)) + .30 * ss((m["vamp"] * -1 - .004) / .01) * ss((over - .018) / .015) * ss((n1 + .1) / .4) * (e > .016), 0, 1); rough -= .24 * pol          # a rest of polish at the heel, a hint of it on the quarters
    c = mix(c, C["leather"] * 2.2, .26 * np.clip(ro + .5 * rb * near, 0, 1) * ss((n2 + .5) / .8)); rough += .07 * ro; c = mix(c, C["thread"] * (1 + .25 * n3)[..., None], .80 * T)          # the rolls beside the creases have gone grey
    soak = np.clip(.95 * gap + .55 * crack + .5 * D * (1 - T) + .3 * eye * (.6 + n2), 0, 1) * (.75 + .5 * n2); c = mix(c, C["dark"], .7 * soak); rough += .20 * soak; c = mix(c, C["dark"] * .6, .9 * hole)
    # dust: a thin film on everything that looks up, caught in creases, seams and holes
    film = np.clip(.10 + .22 * n1 + .22 * n4 + .50 * up * ss((n1 + .6 * n2 + .55) / .9) + .22 * ss((.026 - over + .012 * n1) / .022), 0, 1) * out; c = mix(c, C["dust"], .090 * film * (1 - .5 * pol)); rough += .20 * film; c = mix(c, C["dust"] * .8, np.clip(.26 * crack * ss((n2 + .4) / .6) + .22 * gap * ss((n2 + n4 + .1) / .5) + .10 * T * ss(n4 + .6) + .25 * hole * ss((n2 + .1) / .3) + .07 * D, 0, .6))
    # where the water stood: dull below, a pale edge of salt, dried in steps
    wl = .0125 + .0170 * fb(W, 12, 3, 71) + .0022 * n2 + .0070 * toe - .002 * heel_; there = ss((fb(W, 21, 2, 77) + .05) / .30); dw = over - wl; wet = ss(-dw / .004) * out; edge_ = lambda d, w: np.exp(-(np.maximum(d, 0) / (.35 * w)) ** 2) * np.exp(-(np.minimum(d, 0) / (1.6 * w)) ** 2); salt = np.clip(edge_(dw, .0009) * ss((n4 + n2 + .55) / .6) + .5 * edge_(dw + .0042 + .0015 * n4, .0008) * ss((n2 - n4 + .15) / .4), 0, 1) * there * out; c = mix(c, C["mud"] * .5, .13 * wet); rough += .10 * wet; c = mix(c, C["salt"], .30 * salt * (.7 + .6 * n3)); H += .000030 * salt * (1 + n5); rough += .14 * salt
    # scuffed toes: the finish is rubbed through to raw, fuzzy grey leather
    low = ss((.030 - over + .010 * n2) / .020); hit = np.clip(np.maximum(toe * (.42 + .58 * low), heel_ * low * (.45 if side > 0 else .65)) + .22 * np.exp(-((y - .190) / .035) ** 2) * low, 0, 1) * out; hz = .015 * (over > 0) * out; s1, s2, s3 = scratches(I, hit ** 1.5 + hz, 420, 41 + side), scratches(I, hit ** 2 + hz * .5, 60, 57 + side, (.006, .030), (.0004, .0011)), scratches(I, hit + hz * 2, 420, 73 + side, (.003, .016), (.00015, .00035), .5); ed = hit * 1.5 + .62 * n2 + .42 * n3 + .50 * n5 + .6 * s1
    bare = ss((ed - 1.12) / .80) * ss(hit / .25); rag = ss((ed - .68) / .75) * ss(hit / .25); c = mix(c, C["raw"] * .45, .50 * rag); c = mix(c, C["raw"] * (.88 + .22 * n3 + .20 * n5)[..., None], .66 * bare); c = mix(c, C["raw"] * .9, .38 * s3 * (1 - bare)); c = mix(c, C["raw"] * .6, .35 * s1 * (1 - bare)); c = mix(c, C["dark"], .5 * s2); H += -.00012 * bare - .00005 * s1 + .00004 * n5 * bare; rough += .26 * bare + .14 * rag; c = mix(c, C["raw"] * .7, .36 * rub * ss((n2 + .25) / .5) * (1 - bare) * out)
    # dried mud where the leather meets the welt, a few old splashes above it
    reach = .0034 + .0085 * np.clip(1.5 * n1 + n2 - .02, -.4, 1); line = np.exp(-(np.maximum(over + .0005, 0) / np.maximum(reach, .0009)) ** 2) * ss((n2 + 1.5 * n1 + .50) / .6); cr = 1 - np.abs(fb(W, 230, 2, 61)); flake = ss((.94 - cr) / .05); q, _ = kit.drops(W.reshape(-1, 3), .019, .38, .0004, .0018, 3.0, .4, 9); q = q.reshape(x.shape) * ss((.042 - over) / .03) * ss((n1 + .25) / .4); mu = np.clip(line * (.84 + .16 * flake) + .60 * q, 0, 1) * out; c = mix(c, earth(x.shape, .45 + .5 * n3 + .3 * n4), .80 * mu); H += .00020 * line * flake * (.6 + n3) + .00009 * q; rough += .3 * mu
    c = mix(c, C["lining"] * (1 + .10 * n1 + .02 * g)[..., None] * (1 - .55 * ss((-e - .004) / .012))[..., None], inn * ss((-e - .0024) / .0015)); H = H * out + .00002 * g * inn; I.put(TX, c, H, np.clip(rough * out + .75 * inn, .27, .95), ao)

def paint_tongue(I, K, side, ao):
    W = I.P.astype(float) + (side * 3.1, 0, 0); v = np.interp(I.my, np.arange(len(K["v"])), K["v"]); fr = np.abs(I.mx / I.mx.max() - .75) > .225; n1, n2, n3 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21); g = grain(I.P + side + .5, I.map(nrm(K["P"]), False)); cr = np.exp(-(((v * 9 + .8 * n1 + .5 * n2) % 1 - .5) / .12) ** 2) * ss((n2 + .3) / .5)
    H = .00002 * g - .00012 * cr; c = np.broadcast_to(C["leather"], v.shape + (3,)) * (1 + .12 * n1 + .015 * g)[..., None]; c = mix(c, C["lining"], (~fr) * 1.); c = mix(c, C["dust"], np.clip(.05 + .10 * n1 + .10 * n2, 0, .3)); I.put(TX, c, H, np.where(fr, .56 + .08 * n2, .85), ao)

def paint_sole(I, F, side, ao):
    P0 = I.P.astype(float); W = P0 + (side * 3.1, 0, 0); f = np.interp(I.my, np.arange(len(F["f"])), F["f"]); y = P0[..., 1]; u = I.mx / I.mx.max() * F["len"]; e = edge(y); front = ss((y - .074) / .012); n1, n2, n3, n5 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21), fb(W, 420, 2, 25); top = ss((4.6 - f) / .8); joint = np.exp(-((f - 8.0) / .75) ** 2); inner = np.exp(-(np.maximum(f - 1.2, 0) / .8) ** 2)
    T, D = stitch((f - 2.62) * np.maximum(e - .0014, .0006), u, 0., F["len"] / round(F["len"] / .0032), .0024, .00046); T, D = T * front, D * front; toe, heel_ = ss((y - .232) / .040), ss((.030 - y) / .03); g = fb(W * (1, 1, 6), 60, 3, 71)
    c = np.broadcast_to(C["edge"], y.shape + (3,)) * (1 + .15 * n1 + .10 * n3)[..., None]; c = mix(c, C["welt"] * (1 + .15 * n2)[..., None], top * (.35 + .55 * front)); c = mix(c, C["raw"] * .6, .22 * (1 - top) * ss((g + .1) / .4)); rough = .54 + .08 * n2; H = .00036 * T - .00022 * D * top + .00004 * n3 - .00004 * ss(g * 2) * (1 - top)          # the cut edge of leather shows its layers under the ink
    c = mix(c, C["dark"], .75 * np.clip(joint + .6 * D * (1 - T) * top, 0, 1)); c = mix(c, C["dust"] * .40 * (1 + .25 * n3)[..., None], .75 * T)
    hit = np.clip(.30 + toe + .7 * heel_, 0, 1) * (f > 2); s1, s3 = scratches(I, hit, 420, 141 + side), scratches(I, hit, 380, 173 + side, (.004, .020)); bare = ss((toe * .9 + .45 * heel_ + .8 * n2 + .6 * n3 + .4 * s1 - .95) / .35) * (1 - joint); c = mix(c, C["sole"] * (1 + .25 * n5)[..., None], .60 * bare); c = mix(c, C["raw"], .26 * s3); c = mix(c, C["dark"], .35 * s1); H -= .00006 * s1 + .00007 * bare; rough += .15 * bare
    mu = np.clip(.95 * inner * ss((n1 + n2 + .65) / .6) + .80 * joint * ss((n1 + n2 + .30) / .5) + .70 * ss((f - 9.0) / 5 + .7 * n1 + .6 * n2 - .45) + .30 * top * ss((n2 + .3 + .4 * n1) / .7), 0, 1); c = mix(c, earth(y.shape, .5 + .6 * n3 + .3 * n1), .62 * mu * (1 - .45 * T)); H += .00012 * mu * (.6 + n3) * (1 - T); c = mix(c, C["dust"], .12 * ss(n1 + .5)); I.put(TX, c, H, np.clip(rough + .22 * mu, .4, .95), ao)

def paint_heel(I, F, side, ao):
    W = I.P.astype(float) + (side * 3.1, 0, 0); q = np.interp(I.my, np.arange(len(F["f"])), F["f"]); brk = 1 - I.map(np.broadcast_to(F["g"], I.G[:, :-1].shape[:2]), False); n1, n2, n3, n5 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21), fb(W, 420, 2, 25); w = q + .004 * n2; L = (.18, .36, .54, .74); line = sum(np.exp(-((w - a) / (.010 if a < .7 else .014)) ** 2) * (.45 + .55 * ss((fb(W * (1, 1, 3) + a, 50, 2, 81) + .4) / .5)) * (.5 if a < .7 else 1) for a in L); cap = ss((w - .745) / .012); k = np.searchsorted(L, w); g = fb(W * (1, 1, 6), 60, 3, 71)
    c = C["stack"] * (np.array([.97, 1.03, .95, 1.02, 1.])[k] * (1 + .14 * n1 + .05 * g))[..., None]; c = mix(c, C["rubber"] * (1 + .15 * n2)[..., None], cap); rough = .48 + .06 * n2 + .28 * cap; H = -.00012 * line + .00003 * n3 - .00001 * ss(g * 2) * (1 - cap); c = mix(c, C["dark"], .70 * line)
    hit = np.clip(.35 + .7 * ss((.03 - W[..., 1]) / .04), 0, 1) * (1 - .6 * brk); s1, s3 = scratches(I, hit, 90, 241 + side, (.003, .014), tilt=.6), scratches(I, hit, 90, 273 + side, (.003, .012), tilt=.8); bare = ss((.50 * hit + .35 * q + .8 * n2 + .6 * n3 + .4 * s1 - .88) / .35) * (1 - cap); c = mix(c, C["sole"] * .6 * (1 + .25 * n5)[..., None], .45 * bare); c = mix(c, C["raw"], .20 * s3 * (1 - cap)); c = mix(c, C["dark"], .35 * s1); H -= .00007 * s1
    mu = np.clip(.65 * ss((w - .62 + .45 * n1 + .35 * n2) / .5) + .5 * line * ss(n1 + n2 + .5) + .5 * brk * ss(n2 + .6) + .16 * ss(n2 + .3), 0, 1); c = mix(c, earth(q.shape, .5 + .6 * n3 + .3 * n1), .55 * mu); H += .00012 * mu * (.6 + n3); I.put(TX, c, H, np.clip(rough + .2 * mu, .38, .95), ao * (1 - .25 * brk))

UN = (.320, .128)          # the piece of floor each sole's picture covers, metres
def flat_uv(P, rect, size, y0): x, y, w, h = (q * A / 4096 for q in rect); return np.stack([(x + .5 + (P[..., 1] - y0) / size[0] * (w - 1)) / A, 1 - (y + .5 + (.5 - (P[..., 0] + .001) / size[1]) * (h - 1)) / A], -1)
def paint_flat(rect, size, y0, side, tip):
    """underside: worn leather with the channel of the seam, or the rubber of the heel tip"""
    x, y, w, h = (int(round(q * A / 4096)) for q in rect); a, b = np.meshgrid(np.arange(w) / (w - 1) * size[0] + y0, (.5 - np.arange(h) / (h - 1)) * size[1]); q = np.stack([a + side, b, b * 0 + tip], -1); n1, n2, n3 = fb(q, 14, 3, 5), fb(q, 60, 3, 8), fb(q, 220, 2, 9)
    if tip: nail = sum(ss((.0011 - np.hypot(a - p, b - r)) / .0003) for p, r in ((.006, 0), (.012, .016), (.012, -.016), (.030, .022), (.030, -.022), (.050, .020), (.050, -.020))); H = -.0004 * nail + .00006 * n3; c = np.broadcast_to(C["rubber"], a.shape + (3,)) * (1 + .15 * n1)[..., None]; c = mix(c, C["raw"] * .6, .6 * nail); mu = ss(n1 + n2 + .35)
    else: d = depth(b, a); chan = np.exp(-((d - .0050) / .0008) ** 2) * ss((a - .080) / .01); wear = np.exp(-((a - .190) / .045) ** 2); H = -.0004 * chan + .00008 * n3 + .00008 * n2; c = np.broadcast_to(C["sole"], a.shape + (3,)) * (1 + .15 * n1 - .15 * wear)[..., None]; c = mix(c, C["dark"], .6 * chan + .35 * wear * ss(n2 + .4)); mu = np.clip(ss(n1 + n2 + .1) * (1 - .5 * wear) + chan * .6, 0, 1)
    c = mix(c, earth(a.shape, .4 + n3), .60 * mu); write(TX, x, y, c, np.gradient(H, axis=1) / (size[0] / w), np.gradient(H, axis=0) / (size[1] / h), np.clip(.74 + .1 * mu, 0, .95), .8)
LACE = .34          # metres of cord on the atlas
def paint_lace():
    x, y, w, h = (int(round(q * A / 4096)) for q in RECT["lace"]); a, l = np.meshgrid(np.arange(w) / (w - 1), np.arange(h) / (h - 1)); s = a * LACE; q = np.stack([s, l * .008, l * 0], -1); n1, n2, n3 = fb(q, 30, 3, 5), fb(q, 110, 3, 8), fb(q, 500, 2, 9); k = (s / .0011 + np.abs((l * 2) % 1 - .5) * 2.4) % 1; H = .00007 * np.sin(np.pi * k) + .00002 * n3; c = np.broadcast_to(C["lace"], a.shape + (3,)) * (.80 + .30 * np.sin(np.pi * k) + .10 * n1)[..., None]; c = mix(c, C["dust"], np.clip(.05 + .16 * n1 + .12 * n2, 0, .35)); write(TX, x, y, c, np.gradient(H, axis=1) / (LACE / w), np.gradient(H, axis=0) / (.008 / h), .58 + .1 * n2, .9)
def paint_ring(): x, y, w, h = (int(round(q * A / 4096)) for q in RECT["ring"]); r = np.linspace(1, 0, h)[:, None] * np.ones(w); wear = ss(1 - np.abs(r - .6) / .25); write(TX, x, y, mix(np.broadcast_to(C["leather"] * .8, (h, w, 3)), lin(96, 90, 80), .55 * wear), r * 0, r * 0, .42, .85, .35 * wear)
def paint_sock(I, S, side, ao):
    W = I.P.astype(float) + (side * 3.1, 0, 0); a = I.mx / I.mx.max() * 2 * np.pi; z = I.P[..., 2]; n1, n2, n3 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 260, 3, 21); rib = .5 + .5 * np.cos(a * RIBS); H = .00026 * rib + .00005 * n3
    c = np.broadcast_to(C["sock"], z.shape + (3,)) * (.66 + .50 * rib + .12 * n1 + .10 * n3)[..., None]; c = mix(c, C["dust"] * .75, np.clip(.03 + .07 * n1 + .05 * n2 + .12 * ss((.128 - z + .016 * n1) / .035), 0, .4)); pill = ss((fb(W, 620, 2, 33) - .42) / .12) * ss((.15 - z + .02 * n1) / .04); c = mix(c, C["sock"] * 2.0, .30 * pill); H += .00006 * pill; I.put(TK, c, H, np.clip(.90 + .03 * n2, 0, .95), ao)

class Part:
    def __init__(s, name, tex, kind): s.name, s.tex, s.kind = name, tex, kind; s.d = {k: [] for k in ("co", "stand", "uv", "nrm", "nrm_stand", "tris")}; s.n = 0; s.g = []
    def add(s, G, N, uv, side, move=flat_foot, world=False):
        """a grid whose last column repeats the first, local axes unless world"""
        t = grid_tris(*G.shape[:2], False); g, q = G.reshape(-1, 3).astype(float), N.reshape(-1, 3).astype(float); w = g if world else to_world(g, side); wn = q if world else to_world(q, side) - to_world(np.zeros((1, 3)), side); e = move(w, side); en = unit(move(w + wn * .002, side) - e); a, b, c = (w[t[:, k]] for k in range(3)); f = np.cross(b - a, c - a); t = t if (f * wn[t[:, 0]]).sum() > 0 else t[:, [0, 2, 1]]; t = t[np.linalg.norm(f, axis=1) > 1e-12]; s.g.append(G.shape[:2])
        for k, v in zip(("co", "stand", "uv", "nrm", "nrm_stand", "tris"), (w, e, uv.reshape(-1, 2), wn, en, t + s.n)): s.d[k].append(v)
        s.n += len(w)
    def save(s): np.savez(OUT_P + "/%s.npz" % s.name, kind=s.kind, tex=s.tex, GRIDS=np.array(s.g), **{k: np.concatenate(v).astype(np.int32 if k == "tris" else np.float32) for k, v in s.d.items()}); print("  %s: %d points, %d triangles, floor %.4f / %.4f" % (s.name, s.n, sum(map(len, s.d["tris"])), np.concatenate(s.d["co"])[:, 2].min(), np.concatenate(s.d["stand"])[:, 2].min()))

if __name__ == "__main__":
    A = int(sys.argv[1]) if len(sys.argv) > 1 else 4096; AK = int(sys.argv[2]) if len(sys.argv) > 2 else 1024; t0 = time.time(); TX, TK = atlas(A), atlas(AK); PU, PS, PL, PK = Part("shoes_upper", "Shoes", "hard"), Part("shoes_sole", "Shoes", "hard"), Part("shoes_laces", "Shoes", "cloth"), Part("socks_cloth", "Socks", "cloth"); os.makedirs(OUT_T, exist_ok=True); os.makedirs(OUT_P, exist_ok=True); say = lambda *a: print("  %5.1fs" % (time.time() - t0), *a, flush=True)
    for j, side in enumerate((1, -1)):
        U, K = upper(side), tongue(side); R, F = sole(); B = under(R[-1]); Hl, Hb, Fh = heel(); G3 = [U["P"], np.concatenate([R, B]), np.concatenate([Hl, Hb])]; L = laces(U, side); S = sock(side); loc = to_local(S["P"], side); c, t = [], []; o = 0
        for G in G3 + [K["P"], loc] + [q[0] for q in L]: c.append(G.reshape(-1, 3)); t.append(grid_tris(*G.shape[:2]) + o); o += len(c[-1])
        bv = kit.BVH(np.concatenate(c), np.concatenate(t)); say("shapes")
        def ao(I, G, N, k=4):
            n, m = G.shape[:2]; i, l = np.unique(np.r_[np.arange(0, n, min(k, max(1, n // 12))), n - 1]), np.unique(np.r_[np.arange(0, m, k), m - 1]); a = bv.ao((G + N * .0006)[np.ix_(i, l)].reshape(-1, 3), N[np.ix_(i, l)].reshape(-1, 3), 48, .0003, .05).reshape(len(i), len(l)); return I.map(cv2.remap(a.astype(np.float32), np.interp(np.arange(m), l, np.arange(len(l)))[None].repeat(n, 0).astype(np.float32), np.interp(np.arange(n), i, np.arange(len(i)))[:, None].repeat(m, 1).astype(np.float32), cv2.INTER_LINEAR), False)
        n0 = U["nout"]; N = nrm(U["P"], np.sign((nrm(U["P"], 1)[:n0] * nrm(U["P"][:n0])).sum())); I = Isle(RECT["upper"][j], U["P"], lambda r: np.where(r > n0, .5, 1)); paint_upper(I, U, side, ao(I, U["P"], N)); PU.add(I.G, close(N), I.uv, side); say("upper, texels %.2f x %.2f mm" % (1e3 * np.median(I.su), 1e3 * np.median(I.sv)))
        N = nrm(K["P"]); I = Isle(RECT["tongue"][j], K["P"]); paint_tongue(I, K, side, ao(I, K["P"], N)); PU.add(I.G, close(N), I.uv, side); x, y, w, h = RECT["ring"]; v = np.linspace(0, 1, 6)
        for G in (ring(*q) for r in eyelets(U) for q in r): a = np.linspace(0, 1, G.shape[1] + 1); PU.add(close(G), close(nrm(G)), np.stack(np.broadcast_arrays((x + 4 + a[None] * (w - 8)) / 4096, 1 - (y + 4 + (1 - v[:, None]) * (h - 8)) / 4096), -1), side)
        N = nrm(G3[1]); I = Isle(RECT["sole"][j], R); paint_sole(I, F, side, ao(I, R, N[:len(R)])); PS.add(I.G, close(N[:len(R)]), I.uv, side); b = close(G3[1][len(R) - 1:]); PS.add(b, close(N[len(R) - 1:]), flat_uv(b, RECT["under"][j], UN, -.018), side); paint_flat(RECT["under"][j], UN, -.018, side, 0)
        N = nrm(G3[2]); I = Isle(RECT["heel"][j], Hl); paint_heel(I, Fh, side, ao(I, Hl, N[:len(Hl)])); PS.add(I.G, close(N[:len(Hl)]), I.uv, side); b = close(G3[2][len(Hl) - 1:]); PS.add(b, close(N[len(Hl) - 1:]), flat_uv(b, RECT["tip"][j], (.092, .092), -.014), side); paint_flat(RECT["tip"][j], (.092, .092), -.014, side, 1); x, y, w, h = RECT["lace"]; o = .01 * j
        for G, l in L: o = o if o + l[-1] < LACE - .01 else .004 * j; a = np.linspace(0, 1, G.shape[1] + 1); PL.add(close(G), close(nrm(G)), np.stack(np.broadcast_arrays((x + .5 + (o + l[:, None]) / LACE * (w - 1)) / 4096, 1 - (y + .5 + a[None] * (h - 1)) / 4096), -1), side); o += l[-1] + .005
        s = AK / 1024; I = Isle([int(q * s) for q in ((4, 4, 1016, 504), (4, 516, 1016, 504))[j]], S["P"], size=AK); N = nrm(S["P"]); paint_sock(I, S, side, ao(I, loc, to_local(S["P"] + N, side) - loc)); PK.add(I.G, close(N), I.uv, side, stand_sock, True); say("left foot" if side > 0 else "right foot")
    paint_lace(); paint_ring(); store(TX, "Shoes"); store(TK, "Socks"); [p.save() for p in (PU, PS, PL, PK)]; say("saved")
