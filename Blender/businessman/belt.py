"""The black leather belt with its plain steel frame buckle; it lies on the waistband of cache/trousers.npz, in both poses.   python belt.py [mesh] [tex] [--res=2048]
mesh: cache/final/belt_leather.npz, belt_buckle.npz (under 1,500 triangles together).  tex: ../textures/businessman/Belt_{BaseColor,Normal,MOS}.png, one atlas for both.  loops(q) is used by trousers.py: the cloth belt loops over the belt.
Belt coordinates: u along the waistband from the front middle round his left side (metres, L once round), y across the belt, o out from the waistband."""
import os, sys, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import noise3, ss
OUT_T, SRC, ATLAS = HERE + "/../textures/businessman", HERE + "/../source_cc0/polyhaven", 2048
WIDE, THICK, LIE, V0 = .032, .0035, .0008, -.0190          # belt; how far its back lies off the cloth; its middle on the waistband
START, TONGUE = .0195, .150          # the strap begins behind the buckle's bar on his left and ends as a tongue past it, through the keeper and the first loop
LOOPS = (.112, .345, None, -.345, -.112)          # None = middle of the back; negative = counted from the front on his right
RAIL, BAR, TALL, RW, RT = -.0165, .0160, .0192, .0042, .0025          # buckle: u of the free rail and of the bar with the prong, half height (middle of the rail), width and thickness of the rail
PITCH, IN_USE = .025, .0140          # holes, and where the one in use lies
USUAL, KEEPER = IN_USE + PITCH, .0505          # he normally buckles it one hole tighter: there the leather is creased; the small leather loop that holds the tongue
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def grid_tris(n, m, close=False):
    j = np.arange(m if close else m - 1); i = np.arange(n - 1)[:, None]; a = i * m + j; b = i * m + (j + 1) % m; return np.stack([a, a + m, b, b, a + m, b + m], -1).reshape(-1, 3).astype(np.int32)

# ---------------------------------------------------------------- the waistband underneath
class Strip:
    def __init__(self, q, key):
        self.names = [str(n) for n in q["names"]]; self.uv, self.pid, self.ptri = q["uv"].astype(float), q["pid"], q["ptri"]; self.X = q[key].astype(float)[q["wid"]]; self.n = kit.vertex_normals(q[key].astype(float), q["tris"])[q["wid"]]; self.B = {}; u = self.uv[self.pid == self.names.index("band")]; self.L, self.H = u[:, 0].max(), -u[:, 1].min(); self.q, self.key = q, key
        s = np.arange(2048) / 2048 * self.L; f = lambda a, w: np.stack([cv2.GaussianBlur(np.r_[c, c, c].astype(np.float64)[None], (0, 0), w, borderType=cv2.BORDER_REPLICATE)[0, 2048:4096] for c in a.T], 1); v = np.full(2048, -.5 * self.H); C = self.at("band", np.c_[s, v])[0]; self.C = f(C, 12); self.up = unit(f(unit(self.at("band", np.c_[s, v * .3])[0] - self.at("band", np.c_[s, v * 1.7])[0]), 24)); self.out = unit(np.cross(np.roll(self.C, -3, 0) - np.roll(self.C, 3, 0), self.up)); self.up = unit(self.up - (self.up * self.out).sum(1)[:, None] * self.out)
        self.proud = max(0., max(float(((self.at("band", np.c_[s, np.full(2048, a)])[0] - self.C) * self.out).sum(1).max()) for a in (-.003, -.010, -.028, -.035)))          # the band is not quite flat across; the belt lies on its highest line
    def at(self, piece, q):
        """point and normal at pattern coordinates"""
        i = self.names.index(piece)
        if i not in self.B: f = np.nonzero(self.pid[self.ptri[:, 0]] == i)[0]; self.B[i] = (f, kit.BVH(np.c_[self.uv, np.zeros(len(self.uv))], self.ptri[f]))
        f, b = self.B[i]; t, w, _ = b.closest(np.c_[q, np.zeros(len(q))]); T = self.ptri[f[t]]; return np.einsum("nk,nkd->nd", w, self.X[T]), unit(np.einsum("nk,nkd->nd", w, self.n[T]))
    def frame(self, u):
        k = np.asarray(u, float) / self.L * 2048; i = np.floor(k).astype(int); a = (k - i)[:, None]; g = lambda F: F[i % 2048] * (1 - a) + F[(i + 1) % 2048] * a; return g(self.C), unit(g(self.up)), unit(g(self.out))
    def lay(self, u, y, o):
        """a point of the belt; away from the buckle it has worked itself a little up and down"""
        u, y, o = np.broadcast_arrays(*(np.asarray(k, float) for k in (u, y, o))); C, up, n = self.frame(u); d = np.mod(u, self.L); d = np.minimum(d, self.L - d); wav = .0007 * noise3(np.c_[np.mod(u, self.L) * 9, 0 * u, 0 * u], 5) * ss(d / .10); return C + up * (V0 + .5 * self.H + wav + y)[:, None] + n * (o + self.proud)[:, None]
def loop_u(L): return [L / 2 if a is None else a % L for a in LOOPS]
def loops(q):
    """five loops of the suit's cloth for trousers.npz: vertices for every pose, pattern, triangles. A folded strip: face 9.6 mm, sides turned in"""
    prof = np.array([(-.0048, -.0012), (-.0048, .0002), (-.0041, .0008), (-.0021, .0011), (0, .0012), (.0021, .0011), (.0041, .0008), (.0048, .0002), (.0048, -.0012)]); x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; x -= x.mean(); M = []; co = {}
    for key in ("co", "stand"):
        S = Strip(q, key); X = []
        for i, u0 in enumerate(loop_u(S.L)):
            hi = LIE + THICK + .0008 + (THICK + .0004) * (i == 0); y = np.r_[.0196, .0200, .0195, .0182, np.linspace(.0155, -.0155, 9), -.0176, -.0190, -.0207, -.0232, -.0258, -.0275]; o = np.r_[.0002, .0022, hi - .0010, hi, np.full(9, hi), hi - .0001, hi - .0008, min(.0040, hi - .0015), .0030, .0020, .0003]; o = o + .0003 * np.sin(np.arange(len(y)) * 1.7 + i); u = np.full(len(y), u0) + .0009 * np.sin(np.linspace(0, 3, len(y)) + 2 * i) + (y * (-.05, .04, .02, -.03, .06)[i])
            P = S.lay(u, y, o); _, up, n = S.frame(u); c = q[key].astype(float); T = q["tris"][:q["base"][1]] if "base" in q else q["tris"]; t, w, _ = kit.BVH(c, T).closest(P); N = kit.vertex_normals(c, T); f = ss((-.0192 - y) / .006)[:, None]          # below the waistband it lies on the panel
            P = P * (1 - f) + (np.einsum("nk,nkd->nd", w, c[T[t]]) + unit(np.einsum("nk,nkd->nd", w, N[T[t]])) * (o + .0003)[:, None]) * f; U = -unit(np.gradient(P, axis=0)); R = np.cross(up, n); R = unit(R - (R * U).sum(1)[:, None] * U); X.append((P[:, None] + R[:, None] * prof[None, :, :1] + np.cross(R, U)[:, None] * prof[None, :, 1:]).reshape(-1, 3))
            if key == "co": l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; M.append(np.stack(np.broadcast_arrays(x[None], l[-1] - l[:, None]), -1).reshape(-1, 2))
        co[key] = X
    return co, M, len(M[0]) // len(prof), len(prof)

# ---------------------------------------------------------------- leather
def ring():
    """cross-section from the lower back edge up the front and down, then across the back; (y, o), place round for the texture (the back gets little room)"""
    h, t = WIDE / 2, THICK; p = np.array([(-h, 0), (-h, t - .0011), (-h + .0014, t), (0, t + .0001), (h - .0014, t), (h, t - .0011), (h, 0), (-h, 0)]); d = np.linalg.norm(np.diff(p, axis=0), axis=1); d[-1] *= .25; return p, np.r_[0, np.cumsum(d)]
def second(S, u): return ss((u - (S.L - .0145)) / .0285)          # 1 where the strap lies on its own beginning
def leather(S):
    """rings of points (stations, 8, 3) and how far along the strap each lies"""
    p, tv = ring(); e = S.L + TONGUE; u = np.r_[np.linspace(START, S.L - .030, 58), np.linspace(S.L - .020, S.L + .030, 11), S.L + USUAL - .003, S.L + USUAL, S.L + USUAL + .004, np.linspace(S.L + .055, e - .020, 7), e - np.array([.013, .008, .004, .0015, .0002])]; m = len(p); U = np.repeat(u, m); tip = np.sqrt(np.clip(1 - (1 - np.minimum((e - U) / .0165, 1)) ** 2.3, 0, 1)); y = np.tile(p[:, 0], len(u)) * (.03 + .97 * tip)
    th = np.tile(p[:, 1], len(u)) * np.minimum(1, .03 + 1.6 * tip); free = np.clip((U - S.L - .118) / .032, 0, 1); o = LIE + th + second(S, U) * (THICK + .0004) + .0016 * np.exp(-((U - S.L - USUAL) / .0055) ** 2) + .0007 * free ** 1.6; return (S.lay(U, y, o) - S.frame(U)[1] * (.0016 * free)[:, None]).reshape(len(u), m, 3), u - START, tv
def keeper(S):
    """the small leather loop that holds the tongue: (7, 4, 3)"""
    hi = LIE + 2 * THICK + .0009; w = [(-.0166, LIE + .0006), (-.0174, hi - .0012), (-.0160, hi + .0006), (0, hi + .0010), (.0160, hi + .0006), (.0174, hi - .0012), (.0166, LIE + .0006)]; k = [(-.0046, -.0013), (-.0045, 0), (.0045, 0), (.0046, -.0013)]; return np.stack([S.lay(KEEPER + np.array([a for a, _ in k]) + .0006 * np.sin(y * 70), np.full(4, y), o + np.array([b for _, b in k])) for y, o in w])
RECT = dict(strap=[(8, 8 + 366 * k, 2032, 354) for k in range(4)], frame=(8, 1482, 2032, 190), prong=(8, 1686, 720, 120), keeper=(744, 1686, 560, 150))          # x, y, w, h at 2048
def to_uv(rect, a, b): x, y, w, h = rect; return np.stack([(x + .5 + a * (w - 1)) / 2048, 1 - (y + .5 + (1 - b) * (h - 1)) / 2048], -1)
def split_strap(G, s, tv):
    """the strap in four rows of the atlas"""
    n, m = G.shape[:2]; W = kit.vertex_normals(G.reshape(-1, 3), grid_tris(n, m)).reshape(n, m, 3); cut = np.array([np.argmin(np.abs(s - s[-1] * i / 4)) for i in range(5)]); ln = max(np.diff(s[cut])); out = []
    for i in range(4): r = slice(cut[i], cut[i + 1] + 1); g = G[r]; a = (s[r] - s[cut[i]]) / ln; out.append((g.reshape(-1, 3), W[r].reshape(-1, 3), to_uv(RECT["strap"][i], *np.broadcast_arrays(a[:, None], tv[None] / tv[-1])).reshape(-1, 2), grid_tris(len(g), m)))
    return out, cut, ln

# ---------------------------------------------------------------- buckle
def facets(G, close):
    """a bar with flat sides: rings (n, m, 3) -> every long side with its own points, so the edges stay crisp"""
    n, m = G.shape[:2]; P, N, W, T, k = [], [], [], [], 0; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1))]; l /= l[-1]; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=2).mean(0))]; c /= c[-1]
    for j in range(m - 1):
        g = G[:, j:j + 2]; t = grid_tris(n, 2); w = kit.vertex_normals(g.reshape(-1, 3), t).reshape(n, 2, 3)
        if close: w[0] = w[-1] = unit(w[0] + w[-1])
        P.append(g.reshape(-1, 3)); N.append(w.reshape(-1, 3)); W.append(np.stack(np.broadcast_arrays(l[:, None], c[None, j:j + 2]), -1).reshape(-1, 2)); T.append(t + k); k += 2 * n
    return np.concatenate(P), np.concatenate(N), np.concatenate(W), np.concatenate(T)
def buckle(S):
    f = lambda u: LIE + .0004 + THICK * np.clip((BAR - u) / (BAR - RAIL), 0, 1); r = .0042; a = np.radians([0, 30, 60, 90]); hw, hh = (BAR - RAIL) / 2, TALL; c = np.concatenate([np.c_[sx * (hw - r) + r * np.cos(a + a0), sy * (hh - r) + r * np.sin(a + a0)] for sx, sy, a0 in ((1, 1, 0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 1.5 * np.pi))]); c = np.r_[c, c[:1]]; t = unit(np.roll(c[:-1], -1, 0) - np.roll(c[:-1], 1, 0)); t = np.r_[t, t[:1]]; nn = np.c_[t[:, 1], -t[:, 0]]; m = (BAR + RAIL) / 2
    sec = np.array([(-.5, 0), (-.5, .55), (-.26, 1), (.26, 1), (.5, .55), (.5, 0), (-.5, 0)])[::-1] * (RW, RT); G = np.stack([S.lay(m + c[:, 0] + nn[:, 0] * k, c[:, 1] + nn[:, 1] * k, f(m + c[:, 0]) + o) for k, o in sec], 1); P, N, W, T = facets(G, True); out = [(P, N, to_uv(RECT["frame"], *W.T), T)]
    top = f(RAIL) + RT; u = np.array([IN_USE + .0004, IN_USE - .0022, IN_USE - .0060, 0, RAIL + .004, RAIL - .0015, RAIL - .0036]); o = np.array([LIE + 2 * THICK - .0012, LIE + 2 * THICK + .0009, LIE + 2 * THICK + .0012, top + .0006, top + .0002, top + .0001, top - .0009]); w = np.array([.0030, .0032, .0032, .0031, .0029, .0026, .0017]); sec = np.array([(-.5, 0), (-.5, .5), (-.24, 1), (.24, 1), (.5, .5), (.5, 0), (-.5, 0)]); G = np.stack([S.lay(u, w * k, o + .0019 * b) for k, b in sec], 1); P, N, W, T = facets(G, False); e = len(P); q = G[-1, :-1]; n = unit(np.cross(G[-1, 2] - G[-1, 0], G[-1, 4] - G[-1, 0])); d = q.mean(0) - G[-2].mean(0); n = n * np.sign(n @ d); cap = np.array([(0, i, i + 1) for i in range(1, len(q) - 1)]); out.append((np.r_[P, q], np.r_[N, np.repeat(n[None], len(q), 0)], to_uv(RECT["prong"], *np.r_[W, np.c_[np.full(len(q), .99), np.linspace(.2, .8, len(q))]].T), np.r_[T, cap + e])); return out
def outward(part):
    """triangles turned to the side their normals look to"""
    P, N, U, T = part; f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); T = np.where(((f * N[T].sum(1)).sum(1) < 0)[:, None], T[:, [0, 2, 1]], T); return P, N, U, T

# ---------------------------------------------------------------- textures
def lin(*c): c = np.array(c) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(x): return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def mix(a, b, t): return a + (b - a) * np.clip(t, 0, 1)[..., None]
def turned(k): q, u = np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3))); return q * np.sign(np.diag(u))
def fb(p, k, o=4, seed=0):
    q = p.reshape(-1, 3); r = 0; a = 1; s = 0
    for i in range(o): r = r + a * noise3(q @ turned(seed + i) * k * 2 ** i + 13.7 * i, seed + i); s += a; a *= .55
    return (r / s).reshape(p.shape[:-1])
class Sheet:
    def __init__(self, A): self.A = A; self.c = np.zeros((A, A, 3), np.float32); self.c[:] = lin(34, 32, 31); self.n = np.zeros((A, A, 3), np.float32); self.n[..., 2] = 1; self.m = np.zeros((A, A, 4), np.float32); self.m[..., 1] = 1; self.m[..., 3] = .3
    def r(self, rect): return [int(round(q * self.A / 2048)) for q in rect]
    def put(self, rect, col, H, rough, ao, metal, sx, sy, pad=3):
        """sx, sy: metres per texel along and across"""
        x, y, w, h = self.r(rect); gx = np.gradient(H, axis=1) / sx; gy = np.gradient(H, axis=0) / sy; n = np.stack([-gx, gy, np.ones_like(H)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); full = lambda a: np.broadcast_to(a, H.shape); m = np.stack([full(metal), full(ao), np.zeros(H.shape), 1 - full(rough)], -1); P = lambda a: np.pad(a, ((pad, pad), (pad, pad), (0, 0)), "edge"); s = (slice(y - pad, y + h + pad), slice(x - pad, x + w + pad)); self.c[s] = P(col); self.n[s] = P(n); self.m[s] = P(m)
    def save(self):
        os.makedirs(OUT_T, exist_ok=True); w = lambda k, a: cv2.imwrite(OUT_T + "/Belt_%s.png" % k, (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)); w("BaseColor", srgb(self.c)[..., ::-1]); w("Normal", (self.n * .5 + .5)[..., ::-1]); w("MOS", self.m[..., [2, 1, 0, 3]])
def grain(s, c, size=.11):
    d = cv2.imread(SRC + "/brown_leather/brown_leather_disp_2k.jpg", 0).astype(np.float32); d -= cv2.GaussianBlur(d, (0, 0), 30, borderType=cv2.BORDER_REFLECT); d /= d.std(); n = d.shape[0]; return cv2.remap(d, np.mod(s / size * n, n - 1).astype(np.float32), np.mod(c / size * n, n - 1).astype(np.float32), cv2.INTER_LINEAR)
LEATHER, WORN, DARK, DUST = lin(34, 32, 31), lin(90, 84, 78), lin(17, 16, 16), lin(112, 104, 90)
def hide(s, y, face, back, holes, usual, seed=0):
    """black leather: s along, y across (metres), face 1 on the front, back 1 behind; holes: places along, the first is the one in use. Colour, height, roughness, occlusion"""
    p = np.stack([s, y, .05 * back], -1); a, b, c = fb(p, 9, 3, seed), fb(p, 45, 4, seed + 3), fb(p, 260, 3, seed + 7); g = grain(s, y + .07 * back); rim = np.clip(1 - (WIDE / 2 - np.abs(y)) / .0026, 0, 1) * (1 - back); H = 2.6e-5 * g + 3e-5 * b; col = mix(LEATHER * np.ones(s.shape + (1,)), DARK, .22 + .5 * a + .25 * b) * (1 + .07 * np.clip(g, -2.5, 2.5) + .08 * c)[..., None]; ro = .54 + .06 * b + .03 * g
    q = np.stack([s * 170 + 1.2 * fb(p, 120, 2, seed + 20), y * 24, 0 * s], -1); r = 1 - np.abs(noise3(q.reshape(-1, 3), seed + 21).reshape(s.shape)) * 9; use = np.clip(.02 + .45 * fb(p, 14, 2, seed + 24) + .25 * rim, 0, 1)          # cracked across by bending, most at the holes
    for i, h in enumerate(holes): use = np.maximum(use, (.9 if abs(h - usual) < 1e-4 else .35) * np.exp(-((s - h) / .007) ** 2))
    crack = np.clip(r, 0, 1) * use * face; H -= 1.0e-4 * crack; col = mix(col, DARK, .4 * crack); fold = np.exp(-((s - usual + .0007 * noise3(np.stack([y * 190, 0 * y, 0 * y], -1).reshape(-1, 3), 4).reshape(s.shape)) / .0011) ** 2) * face; H -= 2.2e-4 * fold; side = np.exp(-((np.abs(s - usual) - .0028) / .0018) ** 2) * face; col = mix(col, WORN, .42 * side * np.clip(.65 + b, 0, 1)); col = mix(col, DARK, .6 * fold)          # the crease at the usual hole, rubbed pale on both lips
    for sg in (1, -1): H -= 1.6e-4 * np.exp(-((y * sg - WIDE / 2 + .0032) / .00035) ** 2) * face; k = np.abs(np.mod(s / .0030, 1) - .5) * .0030; d = np.hypot(np.maximum(k - .0009, 0), y * sg - WIDE / 2 + .0032) / .00030; th = np.sqrt(np.clip(1 - d * d, 0, 1)) * face; H += 2.2e-4 * th; col = mix(col, lin(52, 49, 47), .8 * th)          # black stitches in a pressed line
    patch = np.clip(.35 + 1.5 * fb(p, 16, 3, seed + 13) + .9 * b, 0, 1); wear = np.clip(rim ** 1.6 * (.20 + 1.0 * patch) + .14 * np.clip(a + .1, 0, 1) * face * np.clip(.5 + b, 0, 1) - .05, 0, 1); col = mix(col, WORN, .42 * wear); ro = ro + .14 * wear; soil = np.clip(.7 * fb(p, 24, 4, seed + 31) + .2 * np.clip(-g, 0, 2), 0, 1); col = mix(col, DUST, .08 * soil); ro += .14 * soil; col = mix(col, lin(74, 62, 52) * (.8 + .2 * c)[..., None], .8 * back); ao = np.ones_like(s)
    for i, h in enumerate(holes): ln = .0026 if i == 0 or abs(h - usual) < 1e-4 else .0016; d = np.hypot(np.maximum(np.abs(s - h) - (ln - .0016), 0), y); rr = d / .0017; ins = ss((1.10 - rr) / .2) * face; col = mix(col, WORN * .8, .5 * np.exp(-((rr - 1.4) / .35) ** 2) * face); H -= 8e-4 * ins; col = mix(col, lin(8, 7, 7), ins); ro = np.where(ins > .5, .95, ro); ao = ao * (1 - .75 * ins)
    return col, H, np.clip(ro, .32, .97), ao
def steel(w, h, lw, lh, seed, edges=()):
    """plain nickelled steel, dull, scratched; edges: where the corners between its flat sides lie (0..1 across), rubbed bright"""
    U, V = np.meshgrid(np.arange(w) / (w - 1) * lw, np.arange(h) / (h - 1)); P = np.stack([U, V * lh, 0 * U], -1); a, b, c = fb(P, 60, 3, seed), fb(P, 260, 4, seed + 3), fb(P, 1400, 3, seed + 7); E = np.zeros(U.shape)
    for e in edges: E = np.maximum(E, np.exp(-(((1 - V) - e) * lh / .00028) ** 2))
    rg = np.random.default_rng(seed); sc = np.zeros((h, w), np.float32)
    for _ in range(240): q = rg.uniform((0, 0), (w, h)); L = rg.uniform(.0015, .009) / lw * w; t = rg.normal(.1, .5); v = np.array([np.cos(t), np.sin(t)]) * L / 2; cv2.line(sc, tuple(int(n * 16) for n in q - v), tuple(int(n * 16) for n in q + v), float(rg.uniform(.2, 1)), 1, cv2.LINE_AA, 4)
    dirt = np.clip(.18 + .9 * a + .5 * b, 0, 1) * (1 - E); col = mix(lin(150, 149, 146) * np.ones(U.shape + (1,)), lin(206, 205, 202), .7 * E + .35 * sc); col = mix(col, lin(44, 41, 38), .55 * dirt); return col, 4e-6 * c + 8e-6 * b - 9e-6 * sc, np.clip(.34 + .12 * b + .34 * dirt - .06 * E + .08 * sc, .22, .9), 1 - .25 * dirt, np.clip(.97 - .45 * dirt, 0, 1)
def textures(A, cut, ln, tv, total):
    T = Sheet(A); p, _ = ring(); hole = [total - TONGUE + IN_USE + PITCH * k for k in (0, -1, 1, 2, 3)]; usual = total - TONGUE + USUAL
    for i in range(4):
        x, y, w, h = T.r(RECT["strap"][i]); a = np.arange(w) / (w - 1) * ln + cut[i]; b = np.interp(1 - np.arange(h) / (h - 1), tv / tv[-1], np.arange(len(tv))); yy = np.interp(b, np.arange(len(tv)), p[:, 0]); oo = np.interp(b, np.arange(len(tv)), p[:, 1]); S_, Y = np.meshgrid(a, yy); back = np.broadcast_to((b > len(tv) - 2)[:, None] * 1., S_.shape); face = np.broadcast_to(ss((oo - .0026) / .0008)[:, None], S_.shape); c, H, r, ao = hide(S_, Y, face, back, hole, usual); T.put(RECT["strap"][i], c, H, r, ao, 0., ln / (w - 1), tv[-1] / h)
    x, y, w, h = T.r(RECT["keeper"]); S_, Y = np.meshgrid(np.arange(w) / (w - 1) * .044, (.5 - np.arange(h) / (h - 1)) * .0116); c, H, r, ao = hide(S_ + 3, Y, np.ones_like(S_), 0 * S_, [], -9., 5); T.put(RECT["keeper"], mix(c, WORN, .35 * np.clip(np.abs(Y) / .0040 - .75, 0, 1)), H, r, ao, 0., .044 / w, .0116 / h)
    for nm, lw, lh, sd in (("frame", .140, .0110, 40), ("prong", .040, .0086, 41)): x, y, w, h = T.r(RECT[nm]); c, H, r, ao, me = steel(w, h, lw, lh, sd, (.33, .55) if nm == "frame" else (.35, .55)); T.put(RECT[nm], c, H, r, ao, me, lw / w, lh / h)
    T.save(); print("textures", A)

def save(name, parts):
    """parts: per pose a list of (points, normals, uv, tris)"""
    a, b = parts; k = np.cumsum([0] + [len(p[0]) for p in a]); J = lambda P, i: np.concatenate([p[i] for p in P]).astype(np.float32); np.savez(HERE + "/cache/final/belt_%s.npz" % name, co=J(a, 0), stand=J(b, 0), nrm=J(a, 1), nrm_stand=J(b, 1), uv=J(a, 2), tris=np.concatenate([p[3] + o for p, o in zip(a, k)]).astype(np.int32), kind="hard", tex="Belt"); print("belt_%s: %d points, %d triangles" % (name, k[-1], sum(len(p[3]) for p in a)))
if __name__ == "__main__":
    a = [k for k in sys.argv[1:] if k[:2] != "--"] or ["mesh", "tex"]; o = dict(k[2:].split("=", 1) for k in sys.argv[1:] if k[:2] == "--"); t0 = time.time(); q = dict(np.load(HERE + "/cache/%s.npz" % o.get("on", "trousers"))); S = [Strip(q, k) for k in ("co", "stand")]; L = [leather(s) for s in S]; St = [split_strap(*l) for l in L]; os.makedirs(HERE + "/cache/final", exist_ok=True)
    if "mesh" in a:
        save("buckle", [[outward(p) for p in buckle(s)] for s in S]); K = []
        for s in S: P, N, W, T = facets(keeper(s), False); K.append((P, N, to_uv(RECT["keeper"], *W.T), T))
        fix = lambda p, s: p if ((p[1] * (p[0] - s.C.mean(0))).sum() > 0) else (p[0], -p[1], p[2], p[3][:, [0, 2, 1]]); save("leather", [St[i][0] + [fix(K[i], S[i])] for i in (0, 1)])
    if "tex" in a: textures(int(o.get("res", ATLAS)), L[0][1][St[0][1]], St[0][2], L[0][2], L[0][1][-1])
    print("%.0f s" % (time.time() - t0))
