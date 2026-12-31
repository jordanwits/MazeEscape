"""Paints the trainers and socks and writes the finished parts: cache/final/shoes_{upper,sole,laces,socks}.npz and ../textures/nurse/Shoes_{BaseColor,Normal,MOS}.png.
Every grid of shoes.py is one rectangle of the atlas, so a texel knows its row and column, its place on the last and with that every seam and crease.   python shoes_tex.py [size, 4096]"""
import sys
from shoes import *
import cv2
OUT_T = os.path.join(os.path.dirname(HERE), "textures", "nurse"); SRC = os.path.join(os.path.dirname(HERE), "source_cc0", "polyhaven"); A = 4096
def lin(*c): c = np.array(c) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(x): return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def mix(a, b, t): return a + (b - a) * np.clip(t, 0, 1)[..., None]
RECT = dict(upper=[(8, 8, 4080, 884), (8, 908, 4080, 884)], sole=[(8, 1808, 4080, 392), (8, 2216, 4080, 392)], tongue=[(8, 2624, 840, 716), (864, 2624, 840, 716)], sock=[(1720, 2624, 1180, 716), (2908, 2624, 1180, 716)], under=[(8, 3356, 930, 374), (954, 3356, 930, 374)], lace=[(1900, 3356, 2188, 100)] * 2, ring=[(1900, 3480, 120, 60)] * 2)
C = dict(leather=lin(184, 179, 168), worn=lin(128, 116, 99), lining=lin(126, 124, 120), foam=lin(176, 168, 150), rubber=lin(118, 110, 96), lace=lin(142, 138, 130), sock=lin(170, 163, 150), grime=lin(80, 73, 62), dark=lin(40, 35, 30), dust=lin(136, 122, 100), mud=lin(82, 67, 50), black=lin(38, 37, 36))
for k_, on in dict(grime=.45, dark=.60, dust=.50, mud=.50, black=.55).items(): C[k_] = C["leather"] + (C[k_] - C["leather"]) * on          # how much of the dirt shows, 1 = as filthy as the Drifter's boots. The user wanted her cleaner
def turned(k): q, u = np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3))); return q * np.sign(np.diag(u))
def fb(P, k, o=4, seed=0):
    """layered noise, every layer turned another way"""
    q = P.reshape(-1, 3); r = 0; a = 1; s = 0
    for i in range(o): r = r + a * noise3(q @ turned(seed + i) * k * 2 ** i + 13.7 * i, seed + i); s += a; a *= .55
    return (r / s).reshape(P.shape[:-1])
_d = cv2.imread(SRC + "/brown_leather/brown_leather_disp_2k.jpg", 0).astype(np.float32); _d -= cv2.GaussianBlur(_d, (0, 0), 24, borderType=cv2.BORDER_REFLECT); _d /= _d.std()
def grain(P, N, size=.20):
    """scanned leather from three sides, no finer than the texels"""
    global _d
    if _d.shape[0] == 2048: k = max(1, round(.63 / 4080 / (size / 2048) * 4096 / A * 1.3)); _d = cv2.resize(_d, (2048 // k, 2048 // k), interpolation=cv2.INTER_AREA); _d /= _d.std()
    n = _d.shape[0]; w = np.abs(N) ** 4; w /= w.sum(-1, keepdims=True); f = lambda u, v: cv2.remap(_d, np.mod(u / size * n, n - 1).astype(np.float32), np.mod(v / size * n, n - 1).astype(np.float32), cv2.INTER_LINEAR); return w[..., 0] * f(P[..., 1], P[..., 2]) + w[..., 1] * f(P[..., 0], P[..., 2]) + w[..., 2] * f(P[..., 0], P[..., 1])
def close(G): return np.concatenate([G, G[:, :1]], 1)
def nrm(G, outward=None):
    """normals of a grid closed round its columns"""
    n = kit.vertex_normals(G.reshape(-1, 3), grid_tris(*G.shape[:2])).reshape(G.shape); s = np.sign(((G - G.mean(1, keepdims=True)) * n).sum()) if outward is None else outward; return n * s
def rows_v(G): l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1))]; return l / l[-1]

class Isle:
    """one grid on the atlas"""
    def __init__(self, rect, G, v=None, up=True):
        x, y, w, h = (int(round(q * A / 4096)) for q in rect); self.r = (x, y, w, h); G = close(G); self.G = G; n, m = G.shape[:2]; self.v = rows_v(G) if v is None else v; self.uv = np.stack(np.broadcast_arrays((x + .5 + np.linspace(0, 1, m)[None] * (w - 1)) / A, 1 - (y + .5 + (1 - self.v[:, None]) * (h - 1)) / A), -1); r = np.interp(1 - np.arange(h) / (h - 1), self.v, np.arange(n)); self.my, self.mx = (q.astype(np.float32) for q in np.broadcast_arrays(r[:, None], np.linspace(0, m - 1, w)[None]))
        self.P = self.map(G); self.su = self.step(1); self.sv = self.step(0)
    def map(self, F, closed=True):
        """grid values to texels; three channels at a time, straight lines between the points"""
        F = np.asarray(F, np.float32); F = F if closed else close(F); return cv2.remap(F, self.mx, self.my, cv2.INTER_LINEAR)
    def step(self, ax): d = np.linalg.norm(np.gradient(self.P.astype(float), axis=ax), axis=-1).astype(np.float32); return np.maximum(cv2.GaussianBlur(d, (0, 0), 6 * A / 4096 + 1), 2e-5)
    def put(self, T, col, H, rough, ao, metal=0.):
        x, y, w, h = self.r; gx = np.gradient(H, axis=1) / self.su; gy = np.gradient(H, axis=0) / self.sv; n = np.stack([-gx, gy, np.ones_like(H)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); s = (slice(y, y + h), slice(x, x + w)); T["c"][s] = col; T["n"][s] = n; T["m"][s] = np.stack(np.broadcast_arrays(metal, ao, 0., 1 - rough), -1); T["k"][s] = 1

def stitch(v, l, off, pitch=.0031, ln=.0022, r=.00036):
    """a row of stitches at distance `off` inside an edge: thread height 0..1, and the dimple it pulls into the leather"""
    s = np.abs((l / pitch) % 1 - .5) * pitch; d = np.hypot(np.maximum(s - (ln / 2 - r), 0), v - off) / r; return np.sqrt(np.clip(1 - d * d, 0, 1)), np.exp(-((v - off) / (2.2 * r)) ** 2) * (v > -9)
def scratches(I, where, n, seed, length=(.004, .022), width=(.00018, .0005), tilt=.30):
    """single strokes with a sweep and a taper, as kerbs, bed wheels and door sills leave them; `where` (0..1) says how likely a place is to be hit"""
    w, h = I.r[2:]; r = np.random.default_rng(seed); o = np.zeros((h, w), np.float32); p = cv2.resize(where.astype(np.float32), (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA).astype(float).ravel(); j = r.choice(len(p), n, p=p / p.sum()); cy, cx = np.divmod(j, max(1, w // 8)); mm = 1 / np.median(I.su)
    for x, y in zip(cx * 8 + r.uniform(0, 8, n), cy * 8 + r.uniform(0, 8, n)):
        L, t, k = r.uniform(*length) * mm * r.uniform(.4, 1), r.normal(0, tilt), r.normal(0, .25); m = r.integers(1, 5); a0 = r.uniform(.35, 1)
        for q in range(m):          # a stroke is a bundle of a few lines
            u = np.linspace(-.5, .5, 14); d = np.c_[x + u * L * np.cos(t) + r.normal(0, .06) * L, y + u * L * np.sin(t) + k * u * u * L + r.normal(0, .0006) * mm]; g = a0 * r.uniform(.4, 1) * (1 - np.abs(2 * u) ** 2.2); wd = r.uniform(*width) * mm
            for i in range(13):
                v = float(max(g[i], 0)); 
                if v > .03: cv2.line(o, tuple(int(c * 16) for c in d[i]), tuple(int(c * 16) for c in d[i + 1]), v, max(1, int(round(wd))), cv2.LINE_AA, 4)
    return cv2.GaussianBlur(o, (0, 0), .55)
def soft(fn, *maps):
    """evaluates smooth functions on every second texel"""
    h, w = maps[0].shape[:2]; r = fn(*[m[::2, ::2] for m in maps]); up = lambda a: cv2.warpAffine(a.astype(np.float32), np.float32([[2, 0, 0], [0, 2, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float); return {k: up(v) for k, v in r.items()} if isinstance(r, dict) else tuple(up(v) for v in r)

def paint_upper(I, U, side, ao):
    P0 = I.map(U["last"], False).astype(float); e = I.map(U["e"], False).astype(float); f = I.map(U["f"], False).astype(float); W = I.P.astype(float) + (side * 3.1, 0, 0); N = I.map(nrm(U["P"]), False); x, y, z = P0[..., 0], P0[..., 1], P0[..., 2]; m = soft(panels, P0, e, f); out = ss(e / .0006 + 1); ss_ = lambda v, w: ss(v / w * .5 + .5)
    al = np.abs(x - mid_x(y)); L = dict(guard=np.abs(x) * .9 + (.07 - z) * .9 + (.229 - y) * .5, stay=m["stay_l"] + al * ss((y - .184) / .004), counter=m["counter_l"], collar=y * 1.1 + z * .3); T = np.zeros(x.shape); D = np.zeros(x.shape); gap = np.zeros(x.shape); rub = np.zeros(x.shape)
    under_collar = ss_(m["collar"], .002)
    for i, k in enumerate(("guard", "stay", "counter", "collar")):
        v = m[k]; on = 1 - under_collar if k != "collar" else (f < .5) * 1.
        for o in (.0019, .0043)[:1 if k == "collar" else 2]: t, d = stitch(v if k != "collar" else -v, L[k] + i, o); T = np.maximum(T, t * on * out); D = np.maximum(D, d * on * out)
        gap = np.maximum(gap, np.exp(-((v + .0004) / .0007) ** 2) * on); rub = np.maximum(rub, np.exp(-((v - .0004) / .0011) ** 2) * on * (k != "collar"))
    t, d = stitch(e, np.where(f > .5, y * 1.12, 9), .0026); T = np.maximum(T, t * (f > .5)); D = np.maximum(D, d * (f > .5))
    va, ro = soft(lambda p: folds(p, side, .0011), P0); vb, _ = soft(lambda p: folds(p + (.004, .0032, 0), side + 5, .0006), P0); crack = np.clip(va + .5 * vb * ss((va + ro) * 3), 0, 1); vamp = (m["guard"] < -.0045) & (m["stay"] < -.0040) & (y > .19)
    hx, hy = (x - mid_x(y)) / .0056, (y - .1975) / .0049; r_ = np.round(hy); hx = hx - .5 * (r_ % 2); hole = np.hypot((hx - np.round(hx)) * .0056, (hy - r_) * .0049); hole = ss((.00085 - hole) / .00035) * vamp
    Ey = np.array([q[0] for r in eyelets(U) for q in r]); d = cKDTree(Ey).query(I.P.reshape(-1, 3), distance_upper_bound=.01)[0].reshape(x.shape).clip(0, .01); eye = ss((.0072 - d) / .004)
    n1, n2, n3, n4 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21), fb(W, 26, 4, 31); g = grain(I.P + side, N); over = z - welt(y); inn = ss(-e / .002); lining = inn * (1 - ss_(f - .5, .2)); toe, heel = ss((y - .226 + .012 * n1) / .034), ss((.022 - y + .010 * n1) / .024)
    H = .00034 * T - .00016 * D - .00030 * gap + .000019 * g * (1 - T) - .00035 * crack - .0006 * hole + .00004 * n3
    c = np.broadcast_to(C["leather"], x.shape + (3,)) * (1 + .07 * n1 + .05 * n4 + .012 * g)[..., None]; c = c * np.where(m["stay"] > 0, .95, 1.)[..., None] * np.where(m["counter"] > 0, .97, 1.)[..., None]; c = mix(c, C["leather"] * (.93, .88, .76), .35 * ss((n4 + .3) / .6)); rough = .50 + .05 * n2
    c = mix(c, C["leather"] * .82, .7 * T)
    # greyed all over, more where it is low, in seams, folds and round the holes
    film = np.clip(.44 + .34 * n1 + .32 * n4 + .34 * ss((.026 - over + .014 * n1) / .022) + .12 * ss((N[..., 2] - .3) / .5), 0, 1); c = mix(c, C["grime"], .68 * film); rough += .16 * film
    soak = np.clip(.95 * gap + 1.0 * crack + .35 * va + .35 * D + .40 * eye * (.6 + n2) + .5 * np.exp(-np.maximum(e, 0) / .0035) * (.35 + .3 * (f < .5)) , 0, 1) * (.75 + .5 * n2); c = mix(c, C["dark"], .82 * soak); rough += .18 * soak; c = mix(c, C["dark"] * .7, .85 * hole)
    # knocked toes and heels: the white coat is rubbed through, streaks of black from kerbs and beds
    low = ss((.034 - over + .010 * n2) / .020); hit = np.clip(np.maximum(toe * (.35 + .65 * low), heel * low * (.62 if side > 0 else .85)) + .30 * np.exp(-((y - .185) / .03) ** 2) * low, 0, 1) * (inn < .5); hz = .03 * (e > 0) * (over > 0); s1, s2, s3 = scratches(I, hit ** 1.5 + hz, 420, 41 + side), scratches(I, hit ** 2 + hz * .5, 90, 57 + side, (.006, .030), (.0004, .0011)), scratches(I, hit + hz, 380, 73 + side, (.003, .016), (.00015, .00035), .5)
    n5 = fb(W, 420, 2, 25); bare_ = ss((hit * 1.5 + .75 * n2 + .70 * n3 + .45 * n5 + .6 * s1 - 1.36) / .16) * ss(hit / .25); rag = ss((hit * 1.5 + .75 * n2 + .70 * n3 + .45 * n5 + .6 * s1 - 1.02) / .22) * ss(hit / .25); c = mix(c, C["grime"], .40 * rag); c = mix(c, C["worn"] * (1 + .30 * n3 + .25 * n5)[..., None], .85 * bare_); c = mix(c, C["leather"] * 1.08, .45 * s3 * (1 - bare_)); c = mix(c, C["black"], np.clip(.70 * s2, 0, 1)); c = mix(c, C["grime"] * .8, .60 * s1); H += -.00016 * bare_ - .00006 * s1 + .00005 * n5 * bare_; rough += .24 * bare_ + .1 * rag; c = mix(c, C["leather"] * 1.10, .30 * rub * ss((n2 + .2) / .4) * (1 - bare_))
    # dust and old mud along the sole
    line = np.exp(-(np.maximum(over + .001, 0) / (.0036 + .0030 * np.clip(n1 + n2, -.6, 1))) ** 2); c = mix(c, C["dust"], .55 * ss((N[..., 2] - .25) / .6) * ss((n4 + .5 * n2 + .12) / .5)); c = mix(c, mix(np.broadcast_to(C["mud"], c.shape), C["dust"], .5 + n3), .78 * line * ss((n2 + n1 + .75) / .6)); q, _ = kit.drops(W.reshape(-1, 3), .017, .5, .0004, .0020, 3.2, .4, 9); q = q.reshape(x.shape) * ss((.045 - over) / .03) * ss((n1 + .35) / .4); c = mix(c, C["mud"] * 1.1, .60 * q); H += .00010 * q; rough += .2 * np.maximum(line, q)
    knit = .5 + .5 * np.sin(I.mx / I.mx.max() * 2 * np.pi * 330) * np.sin(I.my * 1.9); c = mix(c, mix(C["lining"] * (.75 + .30 * knit + .2 * n2)[..., None], C["grime"], .45 + .4 * n1), lining); H = H * (1 - lining) + .00012 * knit * lining; rough = rough * (1 - lining) + .92 * lining; c = mix(c, C["grime"] * .8, inn * (1 - lining)); I.put(TX, c, H, np.clip(rough, .35, .95), ao)

def paint_sole(I, F, side, ao):
    P0 = I.P.astype(float); W = P0 + (side * 3.1, 0, 0); f = np.interp(I.my, np.arange(len(F["f"])), F["f"]); y, z = P0[..., 1], P0[..., 2]; u = I.mx / I.mx.max() * F["len"]; nt = I.map(np.broadcast_to(F["notch"], I.G[:, :-1].shape[:2]), False); n1, n2, n3 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21); h = z - low(y); out = ss((f - 15.2) / .5); groove = np.exp(-((f - 9.6) / 1.1) ** 2); line = np.exp(-((f - 16) / .5) ** 2); lip = np.exp(-(f / 1.3) ** 2)
    toe, heel = ss((y - .226) / .034), ss((.030 - y) / .03); ball = np.exp(-((y - .180) / .030) ** 2); wr = noise3(np.c_[(u * 22).ravel(), (h * 420 + 3 * n2).ravel(), np.full(u.size, side)], 5).reshape(u.shape); wrink = ss((wr - .30) / .25) * (ball + .6 * heel) * (1 - out); H = .00005 * n3 + .00002 * fb(W, 500, 2, 3) - .00007 * wrink
    c = np.broadcast_to(C["foam"], u.shape + (3,)) * (1 + .06 * n1)[..., None]; c = mix(c, C["rubber"], out); rough = .62 + .06 * n2 + .1 * out; film = np.clip(.46 + .36 * n1 + .28 * n2 + .55 * ss((.020 - h) / .017), 0, 1); c = mix(c, C["grime"], .70 * film); soak = np.clip(.85 * groove + .8 * line + .8 * lip + .3 * wrink + .75 * nt * out, 0, 1) * (.8 + .4 * n2); c = mix(c, C["dark"], .72 * soak)
    hit = np.clip(.35 + toe + .7 * heel, 0, 1); wh = hit * (1 - .8 * groove) * (f > 1.5); s1, s2, s3 = scratches(I, wh, 700, 141 + side), scratches(I, wh, 170, 157 + side, (.006, .034), (.0004, .0013)), scratches(I, wh, 500, 173 + side, (.004, .02)); c = mix(c, C["grime"] * .8, .65 * s1); c = mix(c, C["foam"] * 1.1, .40 * s3 * (1 - out)); c = mix(c, C["black"], .78 * s2); H -= .00007 * s1
    mud = ss((.0085 + .010 * n1 + .007 * n2 + .003 * (toe + heel) - h) / .005); mu = np.clip(np.maximum(mud, .75 * groove * ss((n1 + n2 + .3) / .4)), 0, 1); c = mix(c, mix(np.broadcast_to(C["mud"], c.shape), C["dust"], .45 + 1.2 * n3 + .5 * n2), .80 * mu); H += .00018 * mu * (.6 + n3); rough = np.clip(rough + .2 * mu + .1 * film, .4, .95); I.put(TX, c, H, rough, ao)

def paint_tongue(I, K, side, ao):
    W = I.P.astype(float) + (side * 3.1, 0, 0); v = np.interp(I.my, np.arange(len(K["v"])), K["v"]); a = I.mx / I.mx.max(); fr = a < .5; x = np.cos(2 * np.pi * a) * np.interp(v, [0, .5, .75, 1], [.0180, .0235, .0275, .0300]); s = v * .125; n1, n2, n3 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21); N = I.map(nrm(K["P"]), False); g = grain(I.P + side + .5, N)
    edge = np.minimum(np.minimum(.0215 - np.abs(x), (1 - v) * .125 - .003), 1); t, d = stitch(edge, np.where(np.abs(x) > .018, s, x + 5), .0010); t2, d2 = stitch(np.minimum(.013 - np.abs(x), .009 - np.abs(s - .1045)), np.where(np.abs(x) > .0115, s, x + 7), .0010, .0022, .0016, .00028); lab = ss(np.minimum(.013 - np.abs(x), .009 - np.abs(s - .1045)) / .0004) * fr; bar = ss((.0009 - np.abs(np.abs(s - .1045) - .0030)) / .0003) * (np.abs(x) < .0085) * lab
    H = np.where(fr, .00032 * np.maximum(t, t2) - .00020 * d + .00003 * g * (1 - lab) + .00035 * lab, .00010 * np.sin(a * 900) * np.sin(s * 5200)); c = np.broadcast_to(C["leather"] * .86, x.shape + (3,)) * (1 + .08 * n1 + .015 * g)[..., None]; c = mix(c, lin(120, 122, 124), lab * .9); c = mix(c, C["leather"] * .8, .7 * bar); c = mix(c, C["lining"], (~fr) * 1.); film = np.clip(.30 + .3 * n1 + .25 * n2 + .35 * ss((.8 - v) / .5), 0, 1); c = mix(c, C["grime"], .60 * film); c = mix(c, C["dark"], .45 * np.clip(d * .5 + .6 * np.exp(-((v - .62) / .3) ** 2) * ss((n2 + .3) / .5), 0, 1)); I.put(TX, c, H, np.where(fr, .62 + .2 * film, .92), ao)

def paint_sock(I, K, side, ao):
    P = I.P.astype(float); W = P + (side * 3.1, 0, 0); a = I.mx / I.mx.max() * 2 * np.pi; z = P[..., 2]; n1, n2, n3 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 210, 3, 21); rib = np.abs(np.sin(a * 46)); w = a * 46 * 3 / np.pi; r = z / .0011; k = np.abs((r + np.abs((w % 1) - .5) * 1.2) % 1 - .5) * 2; loop = 1 - np.clip(np.abs((w % 1) - .5) * 2, 0, 1) ** 3; H = .00016 * loop * (1 - k ** 3) + .00004 * n3
    c = np.broadcast_to(C["sock"], P.shape) * (.80 + .16 * rib + .10 * loop * (1 - k) + .06 * n1)[..., None]; film = np.clip(.34 + .34 * n1 + .28 * n2 + .55 * ss((.135 - z + .02 * n1) / .04), 0, 1); c = mix(c, C["grime"], .55 * film); c = mix(c, C["dust"], .35 * ss((n2 + n1 + .1) / .5)); I.put(TX, c, H, np.full(z.shape, .92), ao)

def paint_lace(rect):
    x, y, w, h = (int(round(q * A / 4096)) for q in rect); a, l = np.meshgrid(np.arange(w) / (w - 1), np.arange(h) / (h - 1)); s = a * .34; q = np.stack([s, l * .014, l * 0], -1); n1, n2, n3 = fb(q, 30, 3, 5), fb(q, 110, 3, 8), fb(q, 500, 2, 9); c_ = np.abs((l * 2) % 1 - .5) * 2; k = (s / .0011 + c_ * 3.2) % 1; H = .00010 * np.sin(np.pi * k) + .00003 * n3; c = np.broadcast_to(C["lace"], a.shape + (3,)) * (.80 + .28 * np.sin(np.pi * k) + .10 * n1)[..., None]; c = mix(c, C["grime"], np.clip(.38 + .45 * n1 + .3 * n2, 0, .9)); c = mix(c, C["dark"], .4 * ss((n2 + n1 - .1) / .4)); ps = .34 / w; pl = .014 / h; n = np.stack([-np.gradient(H, axis=1) / ps, np.gradient(H, axis=0) / pl, np.ones_like(H)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); g = (slice(y, y + h), slice(x, x + w)); TX["c"][g] = c; TX["n"][g] = n; TX["m"][g] = (0, .9, 0, .10); TX["k"][g] = 1
def paint_under(rect, side):
    """tread: a wavy pattern of blocks, worn smooth under ball and heel, dirt between them"""
    x, y, w, h = (int(round(q * A / 4096)) for q in rect); a, b = np.meshgrid(np.arange(w) / (w - 1) * .310 - .015, .0625 - np.arange(h) / (h - 1) * .125); q = np.stack([a + side, b, b * 0], -1); n1, n2, n3 = fb(q, 14, 3, 5), fb(q, 60, 3, 8), fb(q, 220, 2, 9); k = np.abs(((a + .0035 * np.sin(b * 420)) / .0088) % 1 - .5) * 2; block = ss((k - .30) / .12); rim_ = ss((depth(b, a) - .0075) / .0015); block = np.maximum(block, 1 - rim_) * (1 - np.exp(-((depth(b, a) - .0085) / .0012) ** 2)); wear = ss(n1 + .5 + np.exp(-((a - .19) / .035) ** 2) + np.exp(-((a - .03) / .03) ** 2) - .6)
    H = .0014 * block + .00006 * n3; c = np.broadcast_to(C["rubber"], a.shape + (3,)) * (1 + .1 * n1)[..., None]; c = mix(c, C["dark"], .75 * (1 - block)); c = mix(c, C["grime"], .5 + .4 * n2 - .3 * wear * block); c = mix(c, mix(np.broadcast_to(C["mud"], c.shape), C["dust"], .5 + n3), .8 * (1 - block) * ss((n1 + n2 + .3) / .4)); n = np.stack([-np.gradient(H, axis=1) / (.310 / w), np.gradient(H, axis=0) / (.125 / h), np.ones_like(H)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); g = (slice(y, y + h), slice(x, x + w)); TX["c"][g] = c; TX["n"][g] = n; TX["m"][g] = np.stack(np.broadcast_arrays(0, .55 + .45 * block, 0, .22), -1); TX["k"][g] = 1
def under_uv(P, rect): x, y, w, h = (q * A / 4096 for q in rect); return np.stack([(x + .5 + (P[..., 1] + .015) / .310 * (w - 1)) / A, 1 - (y + .5 + (.0625 - P[..., 0]) / .125 * (h - 1)) / A], -1)

class Part:
    def __init__(s): s.d = {k: [] for k in ("co", "stand", "uv", "nrm", "nrm_stand", "tris")}; s.n = 0
    def add(s, G, N, uv, side, sew=True, world=False, st=None, nst=None):
        """a grid whose last column repeats the first (sew), local axes unless world"""
        n, m = G.shape[:2]; t = grid_tris(n, m, False); g, q = G.reshape(-1, 3), N.reshape(-1, 3); w = g if world else to_world(g, side); wn = q if world else to_world(q, side) - to_world(np.zeros((1, 3)), side); e = st if st is not None else flat_foot(w, side); en = nst if nst is not None else flat_foot(w + wn * .01, side) - e; en = en / np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-9)
        a, b, c = (w[t[:, k]] for k in range(3)); f = np.cross(b - a, c - a); t = t if (f * wn[t[:, 0]]).sum() > 0 else t[:, [0, 2, 1]]; t = t[np.linalg.norm(f, axis=1) > 1e-12]
        for k, v in zip(("co", "stand", "uv", "nrm", "nrm_stand", "tris"), (w, e, uv.reshape(-1, 2), wn, en, t + s.n)): s.d[k].append(v)
        s.n += len(w)
    def save(s, name, kind): np.savez(HERE + "/cache/final/shoes_%s.npz" % name, kind=kind, tex="Shoes", **{k: np.concatenate(v).astype(np.int32 if k == "tris" else np.float32) for k, v in s.d.items()}); print("  shoes_%s: %d points, floor %.4f / %.4f" % (name, s.n, np.concatenate(s.d["co"])[:, 2].min(), np.concatenate(s.d["stand"])[:, 2].min()))

if __name__ == "__main__":
    A = int(sys.argv[1]) if len(sys.argv) > 1 else 4096; t0 = time.time(); TX = dict(c=np.zeros((A, A, 3), np.float32), n=np.tile(np.float32([0, 0, 1]), (A, A, 1)), m=np.zeros((A, A, 4), np.float32), k=np.zeros((A, A), np.uint8)); PU, PS, PL, PK = Part(), Part(), Part(), Part(); os.makedirs(OUT_T, exist_ok=True); import tailor as T, stance
    for j, side in enumerate((1, -1)):
        U, K = upper(side), tongue(side); R, F = sole(); B = under(R[-1]); L = laces(U, side); E = [ring(*q) for r in eyelets(U) for q in r]; S = sock(side); s = S["P"]; loc = to_local(s, side); c, t = [], []; o = 0
        for G in (U["P"], K["P"], np.concatenate([R, B]), loc, *[q[0] for q in L]): c.append(G.reshape(-1, 3)); t.append(grid_tris(*G.shape[:2]) + o); o += len(c[-1])
        bv = kit.BVH(np.concatenate(c), np.concatenate(t))
        def ao(I, G, N, k=4, up=1.):
            n, m = G.shape[:2]; i, l = np.unique(np.r_[np.arange(0, n, k), n - 1]), np.unique(np.r_[np.arange(0, m, k), m - 1]); a = bv.ao((G + N * .0006)[np.ix_(i, l)].reshape(-1, 3), N[np.ix_(i, l)].reshape(-1, 3), 48, .0003, .05).reshape(len(i), len(l)); a = cv2.remap(a.astype(np.float32), np.interp(np.arange(m), l, np.arange(len(l)))[None].repeat(n, 0).astype(np.float32), np.interp(np.arange(n), i, np.arange(len(i)))[:, None].repeat(m, 1).astype(np.float32), cv2.INTER_LINEAR); return I.map(a, False)
        N = nrm(U["P"][:U["nout"]]); N = nrm(U["P"], np.sign((nrm(U["P"], 1)[:U["nout"]] * N).sum())); I = Isle(RECT["upper"][j], U["P"]); paint_upper(I, U, side, ao(I, U["P"], N)); PU.add(I.G, close(N), I.uv, side); print("  upper %.1fs" % (time.time() - t0), flush=True)
        N = nrm(K["P"]); I = Isle(RECT["tongue"][j], K["P"]); paint_tongue(I, K, side, ao(I, K["P"], N)); PU.add(I.G, close(N), I.uv, side)
        x, y, w, h = RECT["ring"][j]; v = np.linspace(0, 1, 6)
        for G in E: a = np.linspace(0, 1, 21); PU.add(close(G), close(nrm(G)), np.stack(np.broadcast_arrays((x + 4 + a[None] * (w - 8)) / 4096, 1 - (y + 4 + v[:, None] * (h - 8)) / 4096), -1), side)
        N = nrm(np.concatenate([R, B])); I = Isle(RECT["sole"][j], R); paint_sole(I, F, side, ao(I, R, N[:len(R)])); PS.add(I.G, close(N[:len(R)]), I.uv, side); b = close(np.concatenate([R[-1:], B])); d = close(np.concatenate([N[len(R) - 1:len(R)], N[len(R):]])); PS.add(b, d, under_uv(b, RECT["under"][j]), side); paint_under(RECT["under"][j], side)
        x, y, w, h = RECT["lace"][0]; o = .01 * j
        for G, l in L: o = o if o + l[-1] < .33 else .004 * j; a = np.linspace(0, 1, G.shape[1] + 1); PL.add(close(G), close(nrm(G)), np.stack(np.broadcast_arrays((x + .5 + (o + l[:, None]) / .34 * (w - 1)) / 4096, 1 - (y + .5 + a[None] * (h - 1)) / 4096), -1), side); o += l[-1] + .005
        N = nrm(s); I = Isle(RECT["sock"][j], s); la = ao(I, loc, to_local(s + N, side) - loc); paint_sock(I, S, side, la); q = close(s).reshape(-1, 3); A0, A1 = T.pose(), stance.pose(); W = S["W"].cloth_weights(q, A0); b = S["W"].carry(q, W, A0, A1); f = flat_foot(q, side); m = ss((q[:, 2] - .10) / .06)[:, None]; st = f * (1 - m) + b * m; g = st.reshape(s.shape[0], -1, 3)[:, :-1]; PK.add(I.G, close(N), I.uv, side, world=True, st=st, nst=close(nrm(g)).reshape(-1, 3)); print("  %s foot %.1fs" % ("left" if side > 0 else "right", time.time() - t0), flush=True)
    paint_lace(RECT["lace"][0]); x, y, w, h = (int(q * A / 4096) for q in RECT["ring"][0]); g = (slice(y, y + h), slice(x, x + w)); TX["c"][g] = lin(104, 101, 95); TX["m"][g] = (.55, .85, 0, .45); TX["k"][g] = 1
    _, l = cv2.distanceTransformWithLabels(1 - TX["k"], cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); yy, xx = np.nonzero(TX["k"]); i = np.zeros(l.max() + 1, np.int64); i[l[yy, xx]] = np.arange(len(yy)); hole_ = TX["k"] == 0; i = i[l[hole_]]
    for k in "cnm": TX[k][hole_] = TX[k][yy[i], xx[i]]
    q8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); cv2.imwrite(OUT_T + "/Shoes_BaseColor.png", q8(srgb(np.maximum(TX["c"], 0)))[..., ::-1]); cv2.imwrite(OUT_T + "/Shoes_Normal.png", q8(TX["n"] * .5 + .5)[..., ::-1]); cv2.imwrite(OUT_T + "/Shoes_MOS.png", q8(TX["m"])[..., [2, 1, 0, 3]]); PU.save("upper", "hard"); PS.save("sole", "hard"); PL.save("laces", "cloth"); PK.save("socks", "cloth"); print("shoes %.1fs" % (time.time() - t0))
