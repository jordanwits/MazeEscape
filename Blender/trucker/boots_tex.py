"""Paints the boots and writes the finished parts: cache/final/boots_{upper,sole}.npz and ../textures/trucker/Boots_{BaseColor,Normal,MOS}.png.
Every grid of boots.py is one rectangle of the atlas, so a texel knows its row and column, its place on the last and with that every seam and crease.   python boots_tex.py [size, 4096]   (BOOTS_TEX, BOOTS_OUT = other folders for trials)"""
import sys, time
from boots import *
import cv2
OUT_T = os.environ.get("BOOTS_TEX", os.path.join(os.path.dirname(HERE), "textures", "trucker")); OUT_P = os.environ.get("BOOTS_OUT", HERE + "/cache/final"); SRC = os.path.join(os.path.dirname(HERE), "source_cc0", "polyhaven"); A = 4096
def lin(*c): c = np.array(c) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(x): return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def mix(a, b, t): return a + (b - a) * np.clip(t, 0, 1)[..., None]
RECT = dict(upper=[(8, 8, 4080, 1490), (8, 1510, 4080, 1490)], sole=[(8, 3012, 4080, 176), (8, 3200, 4080, 176)], heel=[(8, 3388, 2030, 236), (2050, 3388, 2030, 236)], under=[(8, 3636, 1060, 440), (1080, 3636, 1060, 440)], tip=[(2152, 3636, 440, 440), (2604, 3636, 440, 440)])
C = dict(leather=lin(80, 52, 34), deep=lin(38, 25, 18), raw=lin(126, 104, 82), lining=lin(120, 96, 70), thread=lin(132, 112, 82), welt=lin(112, 82, 54), edge=lin(56, 38, 26), stack=lin(74, 50, 34), rubber=lin(40, 37, 34), sole=lin(104, 80, 58), grime=lin(50, 42, 33), dark=lin(24, 19, 15), dust=lin(142, 126, 104), mud=lin(96, 78, 58))
def turned(k): q, u = np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3))); return q * np.sign(np.diag(u))
def fb(P, k, o=4, seed=0):
    """layered noise, every layer turned another way"""
    q = P.reshape(-1, 3); r = 0; a = 1; s = 0
    for i in range(o): r = r + a * noise3(q @ turned(seed + i) * k * 2 ** i + 13.7 * i, seed + i); s += a; a *= .55
    return (r / s).reshape(P.shape[:-1])
_d = cv2.imread(SRC + "/brown_leather/brown_leather_disp_2k.jpg", 0).astype(np.float32); _d -= cv2.GaussianBlur(_d, (0, 0), 24, borderType=cv2.BORDER_REFLECT); _d /= _d.std()
def grain(P, N, size=.26):
    """scanned leather from three sides, no finer than the texels; laid over itself crosswise, the scan runs in one direction like wood"""
    global _d
    if _d.shape[0] == 2048: k = max(1, round(.64 / 4080 / (size / 2048) * 4096 / A * 1.3)); _d = cv2.resize(_d, (2048 // k, 2048 // k), interpolation=cv2.INTER_AREA); _d /= _d.std()
    n = _d.shape[0]; w = np.abs(N) ** 4; w /= w.sum(-1, keepdims=True); f = lambda u, v: cv2.remap(_d, np.mod(u / size * n, n - 1).astype(np.float32), np.mod(v / size * n, n - 1).astype(np.float32), cv2.INTER_LINEAR); h = lambda u, v: .72 * (f(u, v) + f(v + .37, u)); return w[..., 0] * h(P[..., 1], P[..., 2]) + w[..., 1] * h(P[..., 0], P[..., 2]) + w[..., 2] * h(P[..., 0], P[..., 1])
def close(G): return np.concatenate([G, G[:, :1]], 1)
def nrm(G, outward=None):
    """normals of a grid closed round its columns"""
    n = kit.vertex_normals(G.reshape(-1, 3), grid_tris(*G.shape[:2])).reshape(G.shape); s = np.sign(((G - G.mean((0, 1))) * n).sum()) if outward is None else outward; return n * s
class Isle:
    """one grid on the atlas"""
    def __init__(self, rect, G, dens=None):
        x, y, w, h = (int(round(q * A / 4096)) for q in rect); self.r = (x, y, w, h); G = close(G); self.G = G; n, m = G.shape[:2]; l = np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1) * (1 if dens is None else dens(np.arange(n - 1) + .5)); l = np.r_[0, np.cumsum(l)]; self.v = l / l[-1]
        self.uv = np.stack(np.broadcast_arrays((x + .5 + np.linspace(0, 1, m)[None] * (w - 1)) / A, 1 - (y + .5 + (1 - self.v[:, None]) * (h - 1)) / A), -1); r = np.interp(1 - np.arange(h) / (h - 1), self.v, np.arange(n)); self.my, self.mx = (q.astype(np.float32) for q in np.broadcast_arrays(r[:, None], np.linspace(0, m - 1, w)[None])); self.P = self.map(G); self.su = self.step(1); self.sv = self.step(0)
    def map(self, F, closed=True): F = np.asarray(F, np.float32); F = F if closed else close(F); return cv2.remap(F, self.mx, self.my, cv2.INTER_LINEAR)
    def step(self, ax): d = np.linalg.norm(np.gradient(self.P.astype(float), axis=ax), axis=-1).astype(np.float32); return np.maximum(cv2.GaussianBlur(d, (0, 0), 6 * A / 4096 + 1), 2e-5)
    def put(self, col, H, rough, ao): x, y, w, h = self.r; write(TX, x, y, col, np.gradient(H, axis=1) / self.su, np.gradient(H, axis=0) / self.sv, rough, ao)
def write(T, x, y, col, gx, gy, rough, ao):
    n = unit(np.stack([-gx, gy, np.ones_like(gx)], -1)); s = (slice(y, y + gx.shape[0]), slice(x, x + gx.shape[1])); T["c"][s] = col; T["n"][s] = n; T["m"][s] = np.stack(np.broadcast_arrays(0., ao, 0., 1 - rough), -1); T["k"][s] = 1
def stitch(v, l, off, pitch=.0037, ln=.0027, r=.00042):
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

def paint_upper(I, U, side, ao):
    P0 = I.map(U["last"], False).astype(float); row = I.my; out = ss((U["nout"] + 2 - row) / 1.5); W = I.P.astype(float) + (side * 3.1, 0, 0); N = I.map(nrm(U["P"]), False); x, y, z = P0[..., 0], P0[..., 1], P0[..., 2]; m = soft(panels, P0); over = z - welt(y); st = lambda v, w: ss(v / w * .5 + .5); T = np.zeros(x.shape); D = np.zeros(x.shape); gap = np.zeros(x.shape); rub = np.zeros(x.shape)
    vm, ct = st(m["vamp"], .0008), st(m["counter"], .0008)
    for k, rows, on in (("vamp", (.0024, .0052), 1.), ("counter", (.0024, .0052), 1.), ("bug", (-.0018, .0018), ss((over - .006) / .004) * (m["vamp"] > .004)), ("side", (-.0034, .0034), (1 - vm) * (1 - ct))):
        l = m[k + "_l"] if k + "_l" in m else z
        for o in rows: t, d = stitch(m[k], l + .0011 * (o > 0), o); T = np.maximum(T, t * on * out); D = np.maximum(D, d * on * out)
        if k in ("vamp", "counter"): gap = np.maximum(gap, np.exp(-((m[k] + .0005) / .0009) ** 2)); rub = np.maximum(rub, np.exp(-((m[k] - .0005) / .0013) ** 2))
    gap = np.maximum(gap, (np.exp(-((np.abs(m["side"]) - .0021) / .0006) ** 2)) * (1 - vm) * (1 - ct))
    va, ro = soft(lambda p: folds(p, side, .0013), P0); vb, rb = soft(lambda p: folds(p + (.004, .0036, 0), side + 5, .0007), P0); near = ss((va + ro) * 3); crack = np.clip(.8 * va + .5 * vb * near, 0, 1)
    n1, n2, n3, n4, n5 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21), fb(W, 26, 4, 31), fb(W, 420, 2, 25); g = grain(I.P + side, N); toe, heel = ss((y - .222 + .012 * n1) / .040), ss((.024 - y + .010 * n1) / .026); fine = np.exp(-((z - .122) / .030) ** 2) * ss((z - .085) / .02)
    H = .00036 * T - .00020 * D - .00034 * gap + .000024 * g * (1 - T) - .00026 * crack + .00004 * n3 - .00010 * near * ss((np.abs(fb(W * (1, 1, .4), 260, 2, 51)) * -1 + .10) / .10)          # small wrinkles between the creases
    c = np.broadcast_to(C["leather"], x.shape + (3,)) * (1 + .20 * n1 + .15 * n4 + .022 * g)[..., None]; c = mix(c, C["deep"], .55 * np.clip(ss((.020 - over + .012 * n1) / .022) + .7 * fine * ss(n4 + .4) + .35 * ss((n4 - .1) / .5), 0, 1)); c = c * np.where(m["counter"] > 0, .93, 1.)[..., None]; rough = .47 + .06 * n2          # oiled once, darker low down and where he gripped it
    c = mix(c, C["leather"] * (1.55, 1.50, 1.45), .38 * np.clip(ro + .5 * rb * near, 0, 1) * ss((n2 + .5) / .8)); rough += .06 * ro          # the rolls beside the creases have lost their colour
    c = mix(c, C["thread"] * (1 + .25 * n3)[..., None], .85 * T)
    soak = np.clip(.95 * gap + .85 * crack + .30 * va + .55 * D * (1 - T), 0, 1) * (.75 + .5 * n2); c = mix(c, C["dark"], .82 * soak); rough += .20 * soak
    film = np.clip(.24 + .40 * n1 + .42 * n4 + .34 * ss((.030 - over + .014 * n1) / .026) + .28 * ss((N[..., 2] - .25) / .6), 0, 1); c = mix(c, .45 * C["grime"] + .45 * C["dust"], .44 * film * (1 - .5 * T)); rough += .26 * film; c = mix(c, C["dust"] * .85, .22 * T * ss(n4 + .6))
    # scuffed toes and heels: the finish is rubbed through to raw, fuzzy leather
    low = ss((.036 - over + .010 * n2) / .022); hit = np.clip(np.maximum(toe * (.50 + .50 * low), heel * low * (.62 if side > 0 else .80)) + .34 * np.exp(-((y - .185) / .035) ** 2) * low, 0, 1) * out; hz = .02 * (over > 0) * out; s1, s2, s3 = scratches(I, hit ** 1.5 + hz, 480, 41 + side), scratches(I, hit ** 2 + hz * .5, 70, 57 + side, (.006, .030), (.0004, .0011)), scratches(I, hit + hz * 2, 420, 73 + side, (.003, .016), (.00015, .00035), .5); ed = hit * 1.5 + .60 * n2 + .42 * n3 + .60 * n5 + .7 * s1
    bare = ss((ed - 1.10) / .75) * ss(hit / .25); rag = ss((ed - .70) / .70) * ss(hit / .25); c = mix(c, C["raw"] * .62, .50 * rag); c = mix(c, C["raw"] * (.92 + .16 * n3 + .16 * n5)[..., None], .62 * bare); c = mix(c, C["raw"], .42 * s3 * (1 - bare)); c = mix(c, C["dark"], .55 * s2); c = mix(c, C["deep"], .45 * s1 * (1 - bare)); H += -.00014 * bare - .00006 * s1 + .00005 * n5 * bare; rough += .24 * bare + .12 * rag; c = mix(c, C["raw"] * .8, .42 * rub * ss((n2 + .3) / .5) * (1 - bare))
    # dried mud where the leather meets the welt, a few old splashes above it
    reach = .0056 + .0085 * np.clip(n1 + n2 + .15, -.5, 1); line = np.exp(-(np.maximum(over + .0005, 0) / np.maximum(reach, .0012)) ** 2) * ss((n2 + n1 + .70) / .6); cr = 1 - np.abs(fb(W, 230, 2, 61)); flake = ss((.94 - cr) / .05); q, _ = kit.drops(W.reshape(-1, 3), .019, .45, .0004, .0021, 3.0, .4, 9); q = q.reshape(x.shape) * ss((.050 - over) / .03) * ss((n1 + .30) / .4); mu = np.clip(line * (.65 + .35 * flake) + .65 * q, 0, 1) * out; c = mix(c, earth(x.shape, .45 + .5 * n3 + .3 * n4), .80 * mu); H += .00022 * line * flake * (.6 + n3) + .00010 * q; rough += .3 * mu
    lin_ = 1 - out; c = mix(c, C["lining"] * (1 + .10 * n1 + .02 * g)[..., None], lin_); H = H * out + .00002 * g * lin_; I.put(c, H, np.clip(rough * out + .85 * lin_, .34, .95), ao)

def paint_sole(I, F, side, ao):
    P0 = I.P.astype(float); W = P0 + (side * 3.1, 0, 0); f = np.interp(I.my, np.arange(len(F["f"])), F["f"]); y = P0[..., 1]; u = I.mx / I.mx.max() * F["len"]; e = edge(y); front = ss((y - .074) / .012); n1, n2, n3, n5 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21), fb(W, 420, 2, 25); top = ss((4.6 - f) / .8); joint = np.exp(-((f - 8.0) / .75) ** 2); inner = np.exp(-(np.maximum(f - 1.2, 0) / .8) ** 2)
    T, D = stitch((f - 2.62) * np.maximum(e - .0016, .0006), u, 0., F["len"] / round(F["len"] / .0046), .0034, .00062); T, D = T * front, D * front; toe, heel = ss((y - .222) / .040), ss((.030 - y) / .03); g = fb(W * (1, 1, 6), 60, 3, 71)
    c = np.broadcast_to(C["edge"], y.shape + (3,)) * (1 + .15 * n1 + .10 * n3)[..., None]; c = mix(c, C["welt"] * (1 + .15 * n2)[..., None], top * (.35 + .55 * front)); c = mix(c, C["raw"] * .8, .30 * (1 - top) * ss((g + .1) / .4)); rough = .60 + .08 * n2; H = .00045 * T - .00025 * D * top + .00004 * n3 - .00004 * ss(g * 2) * (1 - top)          # the cut edge of leather shows its layers
    c = mix(c, C["dark"], .75 * np.clip(joint + .6 * D * (1 - T) * top, 0, 1)); c = mix(c, C["thread"] * 1.1 * (1 + .25 * n3)[..., None], .9 * T)
    hit = np.clip(.30 + toe + .7 * heel, 0, 1) * (f > 2); s1, s3 = scratches(I, hit, 520, 141 + side), scratches(I, hit, 420, 173 + side, (.004, .020)); bare = ss((toe * .9 + .5 * heel + .8 * n2 + .6 * n3 + .4 * s1 - .95) / .35) * (1 - joint); c = mix(c, C["raw"] * .85 * (1 + .25 * n5)[..., None], .60 * bare); c = mix(c, C["raw"], .30 * s3); c = mix(c, C["dark"], .35 * s1); H -= .00007 * s1 + .00008 * bare; rough += .15 * bare
    mu = np.clip(.95 * inner * ss((n1 + n2 + .75) / .6) + .85 * joint * ss((n1 + n2 + .35) / .5) + .80 * ss((f - 9.0) / 5 + .7 * n1 + .6 * n2 - .35) + .35 * top * ss((n2 + .4 + .4 * n1) / .7), 0, 1); c = mix(c, earth(y.shape, .5 + .6 * n3 + .3 * n1), .66 * mu * (1 - .45 * T)); H += .00014 * mu * (.6 + n3) * (1 - T); c = mix(c, C["dust"], .16 * ss(n1 + .5)); I.put(c, H, np.clip(rough + .22 * mu, .4, .95), ao)

def paint_heel(I, F, side, ao):
    W = I.P.astype(float) + (side * 3.1, 0, 0); q = np.interp(I.my, np.arange(len(F["f"])), F["f"]); brk = 1 - I.map(np.broadcast_to(F["g"], I.G[:, :-1].shape[:2]), False); n1, n2, n3, n5 = fb(W, 13, 4, 1), fb(W, 42, 4, 11), fb(W, 150, 3, 21), fb(W, 420, 2, 25); w = q + .006 * n2; L = (.19, .38, .57, .76); line = sum(np.exp(-((w - a) / (.012 if a < .7 else .016)) ** 2) * (.45 + .55 * ss((fb(W * (1, 1, 3) + a, 50, 2, 81) + .4) / .5)) for a in L); cap = ss((w - .765) / .012); k = np.searchsorted(L, w); g = fb(W * (1, 1, 6), 60, 3, 71)
    c = C["stack"] * (np.array([.92, 1.10, .84, 1.04, 1.])[k] * (1 + .14 * n1 + .05 * g))[..., None]; c = mix(c, C["rubber"] * (1 + .15 * n2)[..., None], cap); rough = .56 + .06 * n2 + .20 * cap; H = -.00022 * line + .00004 * n3 - .00005 * ss(g * 2) * (1 - cap); c = mix(c, C["dark"], .70 * line)
    hit = np.clip(.35 + .7 * ss((.03 - W[..., 1]) / .04), 0, 1) * (1 - .6 * brk); s1, s3 = scratches(I, hit, 220, 241 + side), scratches(I, hit, 200, 273 + side, (.004, .018)); bare = ss((.55 * hit + .35 * q + .8 * n2 + .6 * n3 + .4 * s1 - .80) / .35) * (1 - cap); c = mix(c, C["raw"] * .72 * (1 + .25 * n5)[..., None], .50 * bare); c = mix(c, C["raw"], .30 * s3 * (1 - cap)); c = mix(c, C["dark"], .35 * s1); H -= .00008 * s1
    mu = np.clip(.75 * ss((w - .55 + .45 * n1 + .35 * n2) / .5) + .5 * line * ss(n1 + n2 + .5) + .5 * brk * ss(n2 + .6) + .20 * ss(n2 + .3), 0, 1); c = mix(c, earth(q.shape, .5 + .6 * n3 + .3 * n1), .60 * mu); H += .00014 * mu * (.6 + n3); I.put(c, H, np.clip(rough + .2 * mu, .4, .95), ao * (1 - .25 * brk))

UN = (.320, .128)          # the piece of floor each sole's picture covers, metres
def flat_uv(P, rect, size, y0): x, y, w, h = (q * A / 4096 for q in rect); return np.stack([(x + .5 + (P[..., 1] - y0) / size[0] * (w - 1)) / A, 1 - (y + .5 + (.5 - (P[..., 0] + .001) / size[1]) * (h - 1)) / A], -1)
def paint_flat(rect, size, y0, side, tip):
    """underside: worn leather, or the ribbed rubber of the heel tip"""
    x, y, w, h = (int(round(q * A / 4096)) for q in rect); a, b = np.meshgrid(np.arange(w) / (w - 1) * size[0] + y0, (.5 - np.arange(h) / (h - 1)) * size[1]); q = np.stack([a + side, b, b * 0 + tip], -1); n1, n2, n3 = fb(q, 14, 3, 5), fb(q, 60, 3, 8), fb(q, 220, 2, 9)
    if tip: k = np.abs((a / .0060) % 1 - .5) * 2; rib = ss((k - .35) / .15); H = .0008 * rib * ss(n1 + .7) + .00006 * n3; c = np.broadcast_to(C["rubber"], a.shape + (3,)) * (.8 + .3 * rib + .1 * n1)[..., None]; mu = (1 - rib) * ss(n1 + n2 + .6)
    else: d = depth(b, a); chan = np.exp(-((d - .0060) / .0009) ** 2) * ss((a - .080) / .01); wear = np.exp(-((a - .185) / .045) ** 2); H = -.0004 * chan + .00008 * n3 + .00008 * n2; c = np.broadcast_to(C["sole"], a.shape + (3,)) * (1 + .15 * n1 - .15 * wear)[..., None]; c = mix(c, C["dark"], .6 * chan + .35 * wear * ss(n2 + .4)); mu = np.clip(ss(n1 + n2 + .2) * (1 - .5 * wear) + chan * .6, 0, 1)
    c = mix(c, earth(a.shape, .4 + n3), .65 * mu); write(TX, x, y, c, np.gradient(H, axis=1) / (size[0] / w), np.gradient(H, axis=0) / (size[1] / h), np.clip(.78 + .1 * mu, 0, .95), .8)

class Part:
    def __init__(s): s.d = {k: [] for k in ("co", "stand", "uv", "nrm", "nrm_stand", "tris")}; s.n = 0
    def add(s, G, N, uv, side):
        """a grid whose last column repeats the first, local axes"""
        t = grid_tris(*G.shape[:2], False); w = to_world(G.reshape(-1, 3), side); wn = to_world(N.reshape(-1, 3), side) - to_world(np.zeros((1, 3)), side); e = stand(w, side); en = unit(stand(w + wn * .002, side) - e); a, b, c = (w[t[:, k]] for k in range(3)); f = np.cross(b - a, c - a); t = t if (f * wn[t[:, 0]]).sum() > 0 else t[:, [0, 2, 1]]; t = t[np.linalg.norm(f, axis=1) > 1e-12]
        for k, v in zip(("co", "stand", "uv", "nrm", "nrm_stand", "tris"), (w, e, uv.reshape(-1, 2), wn, en, t + s.n)): s.d[k].append(v)
        s.n += len(w)
    def save(s, name): np.savez(OUT_P + "/boots_%s.npz" % name, kind="hard", tex="Boots", **{k: np.concatenate(v).astype(np.int32 if k == "tris" else np.float32) for k, v in s.d.items()}); print("  boots_%s: %d points, floor %.4f / %.4f" % (name, s.n, np.concatenate(s.d["co"])[:, 2].min(), np.concatenate(s.d["stand"])[:, 2].min()))

if __name__ == "__main__":
    A = int(sys.argv[1]) if len(sys.argv) > 1 else 4096; t0 = time.time(); TX = dict(c=np.zeros((A, A, 3), np.float32), n=np.tile(np.float32([0, 0, 1]), (A, A, 1)), m=np.zeros((A, A, 4), np.float32), k=np.zeros((A, A), np.uint8)); PU, PS = Part(), Part(); os.makedirs(OUT_T, exist_ok=True); os.makedirs(OUT_P, exist_ok=True); say = lambda *a: print("  %5.1fs" % (time.time() - t0), *a, flush=True)
    for j, side in enumerate((1, -1)):
        U = upper(side); R, F = sole(); B = under(R[-1]); Hl, Hb, Fh = heel(); G3 = [U["P"], np.concatenate([R, B]), np.concatenate([Hl, Hb])]; c, t = [], []; o = 0
        for G in G3: c.append(G.reshape(-1, 3)); t.append(grid_tris(*G.shape[:2]) + o); o += len(c[-1])
        bv = kit.BVH(np.concatenate(c), np.concatenate(t))
        def ao(I, G, N, k=4):
            n, m = G.shape[:2]; i, l = np.unique(np.r_[np.arange(0, n, min(k, max(1, n // 12))), n - 1]), np.unique(np.r_[np.arange(0, m, k), m - 1]); a = bv.ao((G + N * .0006)[np.ix_(i, l)].reshape(-1, 3), N[np.ix_(i, l)].reshape(-1, 3), 48, .0003, .05).reshape(len(i), len(l)); return I.map(cv2.remap(a.astype(np.float32), np.interp(np.arange(m), l, np.arange(len(l)))[None].repeat(n, 0).astype(np.float32), np.interp(np.arange(n), i, np.arange(len(i)))[:, None].repeat(m, 1).astype(np.float32), cv2.INTER_LINEAR), False)
        N = nrm(U["P"], np.sign((nrm(U["P"], 1)[:U["nout"]] * nrm(U["P"][:U["nout"]])).sum())); n0 = U["nout"]; I = Isle(RECT["upper"][j], U["P"], lambda r: np.where(r < n0 * .52, 1., np.where(r < n0 * .62, 1 - (r / n0 - .52) * 5.5, .45)) * np.where(r > n0, .5, 1)); paint_upper(I, U, side, ao(I, U["P"], N)); PU.add(I.G, close(N), I.uv, side); say("upper, texels %.2f x %.2f mm" % (1e3 * np.median(I.su), 1e3 * np.median(I.sv[I.my < n0 * .5])))
        N = nrm(G3[1]); I = Isle(RECT["sole"][j], R); paint_sole(I, F, side, ao(I, R, N[:len(R)])); PS.add(I.G, close(N[:len(R)]), I.uv, side); b = close(G3[1][len(R) - 1:]); PS.add(b, close(N[len(R) - 1:]), flat_uv(b, RECT["under"][j], UN, -.018), side); paint_flat(RECT["under"][j], UN, -.018, side, 0)
        N = nrm(G3[2]); I = Isle(RECT["heel"][j], Hl); paint_heel(I, Fh, side, ao(I, Hl, N[:len(Hl)])); PS.add(I.G, close(N[:len(Hl)]), I.uv, side); b = close(G3[2][len(Hl) - 1:]); PS.add(b, close(N[len(Hl) - 1:]), flat_uv(b, RECT["tip"][j], (.092, .092), -.014), side); paint_flat(RECT["tip"][j], (.092, .092), -.014, side, 1); say("left foot" if side > 0 else "right foot")
    _, l = cv2.distanceTransformWithLabels(1 - TX["k"], cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); yy, xx = np.nonzero(TX["k"]); i = np.zeros(l.max() + 1, np.int64); i[l[yy, xx]] = np.arange(len(yy)); hole = TX["k"] == 0; i = i[l[hole]]
    for k in "cnm": TX[k][hole] = TX[k][yy[i], xx[i]]
    q8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); cv2.imwrite(OUT_T + "/Boots_BaseColor.png", q8(srgb(np.maximum(TX["c"], 0)))[..., ::-1]); cv2.imwrite(OUT_T + "/Boots_Normal.png", q8(TX["n"] * .5 + .5)[..., ::-1]); cv2.imwrite(OUT_T + "/Boots_MOS.png", q8(TX["m"])[..., [2, 1, 0, 3]]); PU.save("upper"); PS.save("sole"); say("saved")
