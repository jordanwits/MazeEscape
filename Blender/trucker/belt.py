"""The leather belt, its big brass-coloured buckle and the steel wallet chain; everything lies on cache/jeans.npz, in both poses.   python belt.py [mesh] [tex] [--res=4096]
mesh: cache/final/belt_leather.npz, belt_buckle.npz, belt_chain.npz.  tex: ../textures/trucker/Belt_{BaseColor,Normal,MOS}.png (one atlas for all three).  loops(q) is used by jeans.py: the denim belt loops over the belt.
Belt coordinates: u along the waistband from the front middle round his left side (metres, L once round), y across the belt, o out from the waistband."""
import os, sys, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import noise3, ss
OUT_T, SRC, ATLAS = HERE + "/../textures/trucker", HERE + "/../source_cc0/polyhaven", 4096
WIDE, THICK, LIE, V0 = .038, .0040, .0014, -.0205          # belt; how far its back lies off the denim; its middle on the waistband
START, TONGUE = .022, .108          # the strap begins under the buckle on his left and ends as a loose tongue past it
LOOPS = (.128, .400, None, -.400, -.128)          # None = middle of the back; negative = counted from the front on his right
BW, BH, BT = .0455, .0330, .0028          # buckle: half width, half height, thickness of the plate
LINK, LW, LR, PITCH = .0056, .0031, .00100, .0068          # chain link: half length and half width of the wire's middle line, wire radius, distance link to link
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def grid_tris(n, m, close=False):
    j = np.arange(m if close else m - 1); i = np.arange(n - 1)[:, None]; a = i * m + j; b = i * m + (j + 1) % m; return np.stack([a, a + m, b, b, a + m, b + m], -1).reshape(-1, 3).astype(np.int32)

# ---------------------------------------------------------------- the waistband underneath
class Strip:
    def __init__(self, q, key):
        self.names = [str(n) for n in q["names"]]; self.uv, self.pid, self.ptri = q["uv"].astype(float), q["pid"], q["ptri"]; self.X = q[key].astype(float)[q["wid"]]; self.n = kit.vertex_normals(q[key].astype(float), q["tris"])[q["wid"]]; self.B = {}; u = self.uv[self.pid == self.names.index("band")]; self.L, self.H = u[:, 0].max(), -u[:, 1].min(); self.q, self.key = q, key
        s = np.arange(2048) / 2048 * self.L; f = lambda a, w: np.stack([cv2.GaussianBlur(np.r_[c, c, c].astype(np.float64)[None], (0, 0), w, borderType=cv2.BORDER_REPLICATE)[0, 2048:4096] for c in a.T], 1); v = np.full(2048, -.5 * self.H); C = self.at("band", np.c_[s, v])[0]; self.C = f(C, 12); self.up = unit(f(unit(self.at("band", np.c_[s, v * .3])[0] - self.at("band", np.c_[s, v * 1.7])[0]), 24)); self.out = unit(np.cross(np.roll(self.C, -3, 0) - np.roll(self.C, 3, 0), self.up)); self.up = unit(self.up - (self.up * self.out).sum(1)[:, None] * self.out)
        self.proud = max(0., max(float(((self.at("band", np.c_[s, np.full(2048, a)])[0] - self.C) * self.out).sum(1).max()) for a in (-.002, -.010, -.030, -.038)))          # the band is not quite flat across; the belt lies on its highest line
    def at(self, piece, q):
        """point and normal at pattern coordinates"""
        i = self.names.index(piece)
        if i not in self.B: f = np.nonzero(self.pid[self.ptri[:, 0]] == i)[0]; self.B[i] = (f, kit.BVH(np.c_[self.uv, np.zeros(len(self.uv))], self.ptri[f]))
        f, b = self.B[i]; t, w, _ = b.closest(np.c_[q, np.zeros(len(q))]); T = self.ptri[f[t]]; return np.einsum("nk,nkd->nd", w, self.X[T]), unit(np.einsum("nk,nkd->nd", w, self.n[T]))
    def frame(self, u):
        k = np.asarray(u, float) / self.L * 2048; i = np.floor(k).astype(int); a = (k - i)[:, None]; g = lambda F: F[i % 2048] * (1 - a) + F[(i + 1) % 2048] * a; return g(self.C), unit(g(self.up)), unit(g(self.out))
    def front(self, u): d = np.mod(np.asarray(u, float), self.L); return np.minimum(d, self.L - d)
    def lay(self, u, y, o):
        """a point of the belt: pushed down in front by the belly, its upper edge folded over a little"""
        u, y, o = np.broadcast_arrays(*(np.asarray(k, float) for k in (u, y, o))); C, up, n = self.frame(u); w = np.exp(-(self.front(u) / .13) ** 2); t = np.clip((y + .003) / .022, 0, None) ** 2; wav = .0010 * noise3(np.c_[np.mod(u, self.L) * 9, 0 * u, 0 * u], 5) * ss(self.front(u) / .10)
        return C + up * ((V0 + .5 * self.H) - .0034 * w + wav + y - .0014 * w * t)[:, None] + n * (o + self.proud + .0058 * w * t)[:, None]
def loop_u(L): return [L / 2 if a is None else a % L for a in LOOPS]
def loops(q):
    """five denim loops for jeans.npz: vertices for every pose, pattern, triangles. A folded strip: face 11 mm, sides turned in"""
    prof = np.array([(-.0056, -.0014), (-.0056, .0002), (-.0048, .0010), (-.0024, .0013), (0, .0014), (.0024, .0013), (.0048, .0010), (.0056, .0002), (.0056, -.0014)]); x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; x -= x.mean(); M = []; co = {}
    for key in ("co", "stand"):
        S = Strip(q, key); X = []
        for i, u0 in enumerate(loop_u(S.L)):
            hi = LIE + THICK + .0009; y = np.r_[.0212, .0214, .0208, .0196, np.linspace(.0170, -.0170, 9), -.0196, -.0212, -.0232, -.0262, -.0292, -.0310]; o = np.r_[.0002, .0024, hi - .0010, hi, np.full(9, hi), hi - .0001, hi - .0007, .0044, .0034, .0024, .0004]; o = o + .0004 * np.sin(np.arange(len(y)) * 1.7 + i); u = np.full(len(y), u0) + .0011 * np.sin(np.linspace(0, 3, len(y)) + 2 * i) + (y * (-.05, .04, .02, -.03, .06)[i])
            P = S.lay(u, y, o); _, up, n = S.frame(u); c = q[key].astype(float); T = q["tris"][:q["base"][1]] if "base" in q else q["tris"]; t, w, _ = kit.BVH(c, T).closest(P); N = kit.vertex_normals(c, T); f = ss((-.0215 - y) / .006)[:, None]          # below the waistband it lies on the panel
            P = P * (1 - f) + (np.einsum("nk,nkd->nd", w, c[T[t]]) + unit(np.einsum("nk,nkd->nd", w, N[T[t]])) * (o + .0003)[:, None]) * f; U = -unit(np.gradient(P, axis=0)); R = np.cross(up, n); R = unit(R - (R * U).sum(1)[:, None] * U); X.append((P[:, None] + R[:, None] * prof[None, :, :1] + np.cross(R, U)[:, None] * prof[None, :, 1:]).reshape(-1, 3))
            if key == "co": l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; M.append(np.stack(np.broadcast_arrays(x[None], l[-1] - l[:, None]), -1).reshape(-1, 2))
        co[key] = X
    return co, M, len(M[0]) // len(prof), len(prof)

# ---------------------------------------------------------------- leather
def ring():
    """cross-section, once round: from the middle of the back down, up the front, back down behind; (y, o), place round (metres), texture height"""
    h, t, r = WIDE / 2, THICK, .0013; a = np.linspace(0, np.pi / 2, 4); arc = lambda cy, co_, s0: np.c_[cy + r * np.cos(s0 + a), co_ + r * np.sin(s0 + a)]; e = h - r
    p = np.concatenate([np.c_[np.linspace(0, -e, 4)[:-1], np.zeros(3)], np.c_[-e - r * np.sin(a), r - r * np.cos(a)], np.c_[-e - r * np.cos(a), t - r + r * np.sin(a)], np.c_[np.linspace(-e, e, 11)[1:-1], np.full(9, t)], np.c_[e + r * np.sin(a), t - r + r * np.cos(a)], np.c_[e + r * np.cos(a), r - r * np.sin(a)], np.c_[np.linspace(e, 0, 4)[1:], np.zeros(3)]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; back = p[:, 1] < 1e-6; d = np.diff(s) * np.where(back[1:] & back[:-1], .35, 1); return p, s, np.r_[0, np.cumsum(d)]
def second(S, u): return ss((u - (S.L - .034)) / .050)          # 1 where the strap lies on its own beginning
def leather(S, n=420):
    p, s, tv = ring(); u = np.linspace(START, S.L + TONGUE, n); u = np.sort(np.r_[u, S.L + TONGUE - np.array([.0002, .0008, .0016, .0028, .0044, .0064, .009, .012])]); e = S.L + TONGUE - u; tip = np.sqrt(np.clip(1 - (1 - np.minimum(e / .017, 1)) ** 2, 0, 1)); m = len(p); U = np.repeat(u, m); y = np.outer(.02 + .98 * tip, p[:, 0]).ravel(); th = np.outer(np.minimum(1, .15 + 1.4 * tip), p[:, 1] - THICK / 2).ravel() + THICK / 2; edge = np.abs(np.tile(p[:, 0], len(u))) / (WIDE / 2)
    y = y + edge ** 4 * np.sign(y) * .00030 * (noise3(np.c_[U * 60, np.sign(y) * 5, 0 * U], 2) + .6 * noise3(np.c_[U * 170, np.sign(y) * 5, 0 * U], 3)); w = second(S, U); free = np.clip((U - S.L - .050) / (TONGUE - .050), 0, 1); o = LIE + th + w * (THICK + .0008) + .0065 * free ** 2; P = S.lay(U, y, o); up = S.frame(U)[1]; P -= up * (.0045 * free ** 1.6 - .0010 * w)[:, None]; G = P.reshape(len(u), m, 3); return G, u - START, tv
RECT = dict(strap=[(8, 8 + 556 * k, 4080, 544) for k in range(3)], buckle=(8, 1688, 1860, 1350), back=(8, 3052, 700, 510), tab=(1884, 1688, 420, 150), steel=[(1884, 1852 + 88 * k, 600, 80) for k in range(8)])          # x, y, w, h at 4096
def to_uv(rect, a, b): x, y, w, h = rect; return np.stack([(x + .5 + a * (w - 1)) / 4096, 1 - (y + .5 + (1 - b) * (h - 1)) / 4096], -1)
def split_strap(G, s, tv, S):
    """the strap in three rows of the atlas"""
    n, m = G.shape[:2]; N = kit.vertex_normals(G.reshape(-1, 3), grid_tris(n, m)); W = N.reshape(n, m, 3); W[:, 0] = W[:, -1] = unit(W[:, 0] + W[:, -1]); k = np.linspace(0, n - 1, 4).round().astype(int); ln = max(s[k[i + 1]] - s[k[i]] for i in range(3)); out = []
    for i in range(3): r = slice(k[i], k[i + 1] + 1); g = G[r]; a = (s[r] - s[k[i]]) / ln; out.append((g.reshape(-1, 3), W[r].reshape(-1, 3), to_uv(RECT["strap"][i], *np.broadcast_arrays(a[:, None], tv[None] / tv[-1])).reshape(-1, 2), grid_tris(len(g), m)))
    return out, k, ln

# ---------------------------------------------------------------- buckle
def oval(x, z): """signed distance to the rim, inside positive (metres, good near the rim)"""; f = (np.abs(x / BW) ** 2.25 + np.abs(z / BH) ** 2.25) ** (1 / 2.25); return (1 - f) / np.maximum(np.hypot(x / BW ** 2, z / BH ** 2) / np.maximum(f, 1e-6), 1e-3)
def relief(x, z):
    """height of the face above the plate, metres. x to the right as seen from the front, z up"""
    X, Z = x * 1e3, z * 1e3; d = oval(x, z) * 1e3; th = 40 * np.arctan2(z / BH, x / BW); up = lambda q, b=.5: ss(np.clip(q / b + .5, 0, 1)); 
    def box(cx, cz, hx, hz, r=.8): a, b = np.abs(X - cx) - hx + r, np.abs(Z - cz) - hz + r; return r - np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - np.minimum(np.maximum(a, b), 0)
    H = .8 * ss(d / 1.2); e = (d - 3.6) / 2.6; rope = np.sqrt(np.clip(1 - e * e, 0, 1)); tw = np.abs(np.sin(th * .775 + e * 1.15)); H = np.maximum(H, .5 + rope * 2.3 * (.62 + .38 * tw ** .6) * (rope > 0)); H -= .35 * np.exp(-((d - 7.1) / .45) ** 2); H = np.maximum(H, .8 + .9 * np.sqrt(np.clip(1 - ((d - 8.3) / .75) ** 2, 0, 1)))
    ray = np.abs(np.sin(np.arctan2(Z + 6, X) * 44)); f = (d > 9.2); H = np.where(f, .55 + .22 * ray ** 2 * ss((np.hypot(X, Z + 6) - 8) / 8), H)          # engraved rays behind the lorry
    def add(q, h, b=.6): nonlocal H; H = np.maximum(H, (.55 + h * up(q, b)) * (q > -b))
    def cut(q, h, b=.5): nonlocal H; H = H - h * up(q, b)
    A = np.abs(X)
    for s in (-1, 1):
        add(box(s * 16.4, 8.2, 1.25, 11.2, 1.2), 1.5, .5); add(box(s * 16.4, 1.5, 1.7, 5.6, .8), 1.8, .5)          # exhaust stacks with their heat shields
        add(box(s * 20.2, 8.2, 1.5, 3.5, .6), 1.5, .5); add(box(s * 18.3, 10.6, 2.2, .45, .3), .9, .4); add(box(s * 18.3, 6.0, 2.2, .45, .3), .9, .4)          # mirrors
        add(box(s * 14.2, -18.6, 3.0, 3.8, 1.0), 1.1, .5)          # tyres
    add(box(0, 9.6, 13.4, 9.6, 3.0), 1.7, .6); add(np.minimum(3.4 - np.abs(Z - 17.0), 12.6 - A), 2.2, .7)          # cab and roof
    [add(1.0 - np.hypot(X - k, Z - 20.2), 2.7, .5) for k in (-8.4, -4.2, 0, 4.2, 8.4)]          # marker lamps
    add(np.minimum(1.1 - np.abs(Z - 15.2 + .012 * X * X), 12.4 - A), 2.7, .6)          # sun visor
    cut(np.minimum(2.7 - np.abs(Z - 10.9), np.minimum(11.4 - A, A - .75)), 1.05, .5)          # split windscreen
    [add(np.minimum(.32 - np.abs((X - k) * .82 + (Z - 10.6) * .57), 2.2 - np.abs(Z - 10.6)), 1.35, .4) for k in (-6.2, 5.2)]          # wipers
    hood = 9.6 + (7.4 - Z) * .10; q = np.minimum(np.minimum(hood - A, 7.6 - Z), Z + 14.5); H = np.maximum(H, (.55 + 2.7 * up(q, .7) * (1 - .10 * (X / 10) ** 2)) * (q > -.7)); [add(7.2 - np.hypot((X - s * 14.0) * 1.05, (Z + 9.6) * .92), 2.1, 2.6) for s in (-1, 1)]          # bonnet and wings
    add(np.minimum(np.minimum(7.4 - A, Z + 13.6), 5.6 - Z - .035 * X * X), 3.5, .5); g = np.minimum(np.minimum(6.4 - A, Z + 12.6), 4.6 - Z - .035 * X * X); cut(g, 1.5, .5); bars = np.sqrt(np.clip(1 - ((np.mod(X + .8, 1.6) - .8) / .52) ** 2, 0, 1)); H = np.where(g > 0, np.maximum(H, 2.35 + 1.25 * bars), H); add(np.minimum(.45 - A, np.minimum(Z + 12.6, 5.4 - Z)), 3.4, .3)          # grille with its bars
    for s in (-1, 1): r = np.hypot(X - s * 13.4, Z + 7.6); add(2.9 - r, 3.3, .5); cut(2.2 - r, 1.0, .4); H = np.where(r < 2.05, np.maximum(H, 2.6 + 1.0 * np.sqrt(np.clip(1 - (r / 2.1) ** 2, 0, 1))), H)          # headlamps
    add(np.minimum(np.minimum(2.3 - np.abs(Z + 16.4), 18.6 - A), 30.6 + Z * .8 - A), 3.2, .7); cut(np.minimum(.28 - np.abs(Z + 16.4), 17.6 - A), .5, .3); [add(1.25 - np.hypot(X - k, Z + 16.4), 3.6, .4) for k in (-11, 11)]; add(box(0, -16.4, 3.4, 1.35, .3), 3.7, .3)          # bumper, fog lamps, blank plate
    for s in (-1, 1):          # a star either side
        a = np.arctan2(X - s * 29.2, Z + .5); r = np.hypot(X - s * 29.2, Z + .5); k = np.mod(a, 2 * np.pi / 5) - np.pi / 5; R = 4.9 * np.cos(np.pi / 5) * .52 / np.maximum(np.cos(np.pi / 5 - np.abs(np.abs(k) - np.pi / 5) * 1.0) * .52 + .42 * (1 - np.cos((np.pi / 5 - np.abs(k)) * 2.5)) * .62, .2); q = R - r; H = np.maximum(H, (.55 + np.clip(q * .75, 0, 1.9) + .35 * up(q, .3)) * (q > -.15) * f + H * (q <= -.15))
    return H * 1e-3
class Face:
    """relief on a fine raster, and a blurred copy for the mesh"""
    def __init__(self, w=1860, h=1350):
        self.w, self.h = w, h; self.mm = 2 * BW * 1.02 / (w - 1); x = (np.arange(w) / (w - 1) - .5) * 2 * BW * 1.02; z = (.5 - np.arange(h) / (h - 1)) * 2 * BH * 1.02; self.x, self.z = np.meshgrid(x, z); self.H = relief(self.x, self.z); self.M = cv2.GaussianBlur(self.H, (0, 0), .00042 / self.mm)
    def mesh_h(self, x, z): f = lambda a, r, n: ((a / (2 * r * 1.02) + .5) * (n - 1)).astype(np.float32); return cv2.remap(self.M.astype(np.float32), f(x, BW, self.w)[None], f(-z, BH, self.h)[None], cv2.INTER_LINEAR)[0].astype(float)
    def uv(self, x, z): return to_uv(RECT["buckle"], x / (2 * BW * 1.02) + .5, z / (2 * BH * 1.02) + .5)
def buckle(F, nr=84, nc=288):
    """plate in its own axes: x right, z up, out. Front with the relief, then rim and back"""
    a = np.arange(nc) / nc * 2 * np.pi; c, s = np.cos(a), np.sin(a); k = (np.abs(c) ** 2.25 + np.abs(s) ** 2.25) ** (-1 / 2.25); rim = np.c_[c * k * BW, s * k * BH]; r = np.r_[np.linspace(.004, 1, nr) ** .82]; r = r / r[-1]; bow = lambda x, z: -x * x / (2 * .19) - z * z / (2 * .60)
    q = (r[:, None, None] * rim[None]).reshape(-1, 2); top = np.c_[q, bow(*q.T) + F.mesh_h(*(q * .999).T) * np.repeat(np.minimum(1, (1 - r) / .02 + .25), nc)]; f = grid_tris(nr, nc, True); side = [(1.0, .0), (.995, -.0008), (.985, -BT + .0008), (.965, -BT), (.60, -BT), (.20, -BT), (.004, -BT)]; b = np.concatenate([np.c_[rim * k_, bow(*(rim * k_).T) + (top[-nc:, 2] - bow(*q[-nc:].T) if i == 0 else o)] for i, (k_, o) in enumerate(side)]); g = grid_tris(len(side), nc, True)
    P = np.concatenate([top, b]); T = np.concatenate([f, g + len(top)]); n = kit.vertex_normals(P, T); j = slice(len(top) - nc, len(top)); i = slice(len(top), len(top) + nc); n[j] = n[i] = unit(n[j] + n[i]); s_ = np.sign(n[nc * 5, 2]); T = T if s_ > 0 else T[:, [0, 2, 1]]; w = np.r_[np.linspace(1, .86, 4), .55, .2, .004]; uv = np.concatenate([F.uv(q[:, 0], q[:, 1]), np.concatenate([to_uv(RECT["back"], .5 - rim[:, 0] * k_ / (2 * BW * 1.04), rim[:, 1] * k_ / (2 * BH * 1.04) + .5) for k_ in w])]); return P, n * s_, uv, T
def seat(S, P, n):
    """the plate on the front of the belt, top tipped forward by the belly"""
    C, up, out = (v[0] for v in S.frame(np.zeros(1))); r = unit(np.cross(up, out)); a = np.radians(5); up, out = up * np.cos(a) + out * np.sin(a), out * np.cos(a) - up * np.sin(a); o = C - up * .0035 + out * (S.proud + LIE + 2 * THICK + .0008 + BT + .0022); B = np.stack([r, up, out]); return o + P @ B, n @ B

# ---------------------------------------------------------------- chain
def link(ns=26, nw=8):
    """one curb link: an oval of wire, twisted so that its two ends stand across each other"""
    t = np.arange(ns) / ns * 2 * np.pi; x = LINK * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .80; r = LW * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .80; th = np.radians(44) * x / LINK; C = np.c_[x, r * np.cos(th), r * np.sin(th)]; return tube(C, LR, nw)
def tube(C, r, nw=8):
    """closed wire through the points C: ring grid (n + 1, nw + 1), doubled at both seams, and normals"""
    n = len(C); T = unit(np.roll(C, -1, 0) - np.roll(C, 1, 0)); c = C.mean(0); A = unit((C - c) - ((C - c) * T).sum(1)[:, None] * T); B = np.cross(T, A); a = np.arange(nw + 1) / nw * 2 * np.pi; N = A[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]; i = np.arange(n + 1) % n; return (C[:, None] + N * r)[i], N[i]
class Metal:
    def __init__(self): self.P, self.N, self.U, self.T, self.k = [], [], [], [], 0
    def add(self, G, N, R, o, bay=None):
        n, m = G.shape[:2]; g = o + G.reshape(-1, 3) @ R; t = grid_tris(n, m) + self.k; w = N.reshape(-1, 3) @ R; a, b, c = (g[t[:, j] - self.k] for j in range(3)); t = t if (np.cross(b - a, c - a) * w[t[:, 0] - self.k]).sum() > 0 else t[:, [0, 2, 1]]; r = RECT["steel"][(len(self.P) * 5 + len(self.P) // 8) % 8 if bay is None else bay]; self.U.append(to_uv(r, *np.broadcast_arrays(np.linspace(0, 1, n)[:, None], np.linspace(0, 1, m)[None])).reshape(-1, 2)); self.P.append(g); self.N.append(w); self.T.append(t); self.k += len(g)
def skin_of(q, S):
    """the jeans as a surface to lie on: nearest point and outward normal"""
    c = q[S.key].astype(float); t = q["tris"][:q["base"][1]]; n = kit.vertex_normals(c, t); b = kit.BVH(c, t)
    def go(p): i, w, _ = b.closest(p); return np.einsum("nk,nkd->nd", w, c[t[i]]), unit(np.einsum("nk,nkd->nd", w, n[t[i]]))
    return go
def rope(a, b, n, lie, go, it=2600):
    """n links hanging from a to b and lying on the cloth"""
    x = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]; s, m = go(x); x = s + m * .03; x[0], x[-1] = a, b; v = np.zeros_like(x); dt = .004; W = np.r_[0, np.ones(n - 1), 0]
    for k in range(it):
        x0 = x.copy(); v *= .985 if k < it * .6 else .95; v[:, 2] -= 9.81 * dt; x[1:-1] += v[1:-1] * dt
        for _ in range(14):
            for o in (0, 1): i = np.arange(o, n, 2); d = x[i + 1] - x[i]; l = np.linalg.norm(d, axis=1); w = W[i] + W[i + 1]; c = ((l - PITCH) / np.maximum(l * w, 1e-9))[:, None] * d; x[i] += c * W[i, None]; x[i + 1] -= c * W[i + 1, None]
        s, m = go(x); h = ((x - s) * m).sum(1); t = np.maximum(lie - h, 0) * (W > 0); x += t[:, None] * m; mv = x - x0; on = t > 0; tg = mv - (mv * m).sum(1)[:, None] * m; x[on] -= tg[on] * min(.5, .1 + .4 * k / it); v = (x - x0) / dt
    return x
def chain(q, S, res):
    """ring at the belt loop on his right, chain, leather tab out of the back pocket"""
    go = skin_of(q, S); M = Metal(); u0 = loop_u(S.L)[4]; C, up, _ = (v[0] for v in S.frame(np.array([u0]))); p0 = C - up * (.0305 + .0068); s, m = go(p0[None]); o = s[0] + m[0] * .0026; m = m[0]; dn = unit(-up + m * (up @ m)); R = np.stack([dn, np.cross(m, dn), m]); a = np.arange(40) / 40 * 2 * np.pi
    M.add(*tube(np.c_[np.cos(a), np.sin(a), 0 * a] * .0098, .0012), R, o, 0); A = o + dn * .0112
    w = q["patch_back_r"].astype(float); w = w[np.argsort(-w[:, 1])[:2]]; w = w[np.argsort(np.abs(w[:, 0]))]; e = unit(w[1] - w[0]); nn = np.array([-e[1], e[0]]); nn = nn * np.sign(nn[1]); c = w[0] + e * .026; ys = np.linspace(-.006, .019, 16); P, Np = S.at("back_r", np.array([c + nn * y for y in ys])); E, _ = S.at("back_r", np.array([c + nn * y + e * .004 for y in ys])); X = unit(E - P); half = .0055 * np.sqrt(np.clip(1 - np.clip((ys - .0135) / .0056, 0, 1) ** 2, .02, 1)); lift = .0012 + .0022 * ss((ys + .004) / .012); pr = [(-1, -.0006), (-1, .0006), (-.8, .0012), (0, .0013), (.8, .0012), (1, .0006), (1, -.0006)]; Tab = np.stack([P + X * (half * a_)[:, None] + Np * (lift + b_)[:, None] for a_, b_ in pr], 1)
    i = int(np.argmin(np.abs(ys - .0125))); hole = P[i] + Np[i] * (lift[i] + .0004); down = np.array([0, 0, -1.]); m = Np[i]; t = unit(X[i] * -1. + down * .9); t = unit(t - m * (t @ m)); R = np.stack([t, np.cross(m, t), m]); M.add(*tube(np.c_[np.cos(a), np.sin(a), 0 * a] * .0030, .0007), R, hole + m * .0010, 1); r2 = .0072; tilt = np.radians(24); R2 = np.stack([t * np.cos(tilt) + m * np.sin(tilt) * .35, np.cross(m, t), m]); R2[0] = unit(R2[0]); M.add(*tube(np.c_[np.cos(a), np.sin(a), 0 * a] * r2, .0011), R2, hole + t * (r2 - .0012) + m * .0024, 2); B = hole + t * (2 * r2 - .0002) + m * .0024
    if "N" not in res: g = np.linspace(0, 1, 60)[:, None]; y = A + (B - A) * g; y = go(y)[0]; res["N"] = int(round(1.36 * np.linalg.norm(np.diff(y, axis=0), axis=1).sum() / PITCH)); print("  chain: way %.3f, %d links" % (np.linalg.norm(np.diff(y, axis=0), axis=1).sum(), res["N"]))
    x = rope(A, B, res["N"], .0029, go); s, m = go(x); c = (x[1:] + x[:-1]) / 2; T = unit(x[1:] - x[:-1]); m = (m[1:] + m[:-1]) / 2
    for _ in range(3): m[1:-1] = (m[:-2] + m[1:-1] + m[2:]) / 3
    m = unit(m - (m * T).sum(1)[:, None] * T); G, N = link(); rg = np.random.default_rng(4); roll = np.radians(7 * rg.normal(size=len(c)) + 16 * noise3(np.c_[np.arange(len(c)) / 9., np.zeros(len(c)), np.zeros(len(c))], 3))
    for i in range(len(c)): b = np.cross(m[i], T[i]); ca, sa = np.cos(roll[i]), np.sin(roll[i]); M.add(G, N, np.stack([T[i], b * ca + m[i] * sa, m[i] * ca - b * sa]), c[i])
    h = ((x - go(x)[0]) * go(x)[1]).sum(1); print("  %s: chain %.1f to %.1f mm off the denim, lowest %.3f" % (S.key, h.min() * 1e3, h.max() * 1e3, x[:, 2].min())); return M, Tab, x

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
    def __init__(self, A): self.A = A; self.c = np.zeros((A, A, 3), np.float32); self.c[:] = lin(60, 45, 32); self.n = np.zeros((A, A, 3), np.float32); self.n[..., 2] = 1; self.m = np.zeros((A, A, 4), np.float32); self.m[..., 1] = 1; self.m[..., 3] = .3
    def r(self, rect): return [int(round(q * self.A / 4096)) for q in rect]
    def put(self, rect, col, H, rough, ao, metal, sx, sy, pad=3):
        """sx, sy: metres per texel along and across"""
        x, y, w, h = self.r(rect); gx = np.gradient(H, axis=1) / sx; gy = np.gradient(H, axis=0) / sy; n = np.stack([-gx, gy, np.ones_like(H)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); full = lambda a: np.broadcast_to(a, H.shape); m = np.stack([full(metal), full(ao), np.zeros(H.shape), 1 - full(rough)], -1); P = lambda a: np.pad(a, ((pad, pad), (pad, pad), (0, 0)), "edge"); s = (slice(y - pad, y + h + pad), slice(x - pad, x + w + pad)); self.c[s] = P(col); self.n[s] = P(n); self.m[s] = P(m)
    def save(self):
        os.makedirs(OUT_T, exist_ok=True); w = lambda k, a: cv2.imwrite(OUT_T + "/Belt_%s.png" % k, (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)); w("BaseColor", srgb(self.c)[..., ::-1]); w("Normal", (self.n * .5 + .5)[..., ::-1]); w("MOS", self.m[..., [2, 1, 0, 3]])
def grain(s, c, size=.16):
    d = cv2.imread(SRC + "/brown_leather/brown_leather_disp_2k.jpg", 0).astype(np.float32); d -= cv2.GaussianBlur(d, (0, 0), 30, borderType=cv2.BORDER_REFLECT); d /= d.std(); n = d.shape[0]; return cv2.remap(d, np.mod(s / size * n, n - 1).astype(np.float32), np.mod(c / size * n, n - 1).astype(np.float32), cv2.INTER_LINEAR)
LEATHER, WORN, DARK, THREAD, DUST = lin(68, 43, 27), lin(128, 90, 57), lin(27, 20, 16), lin(142, 116, 80), lin(112, 98, 78)
def hide(s, y, face, back, holes, seed=0, lined=True):
    """leather: s along, y across (metres), face 1 on the front, back 1 behind. Colour, height, roughness, occlusion"""
    p = np.stack([s, y, .05 * back], -1); a, b, c = fb(p, 9, 3, seed), fb(p, 45, 4, seed + 3), fb(p, 260, 3, seed + 7); g = grain(s, y + .07 * back); e = WIDE / 2 - np.abs(y); rim = np.clip(1 - e / .0032, 0, 1) * (1 - back)
    H = 5.5e-5 * g + 6e-5 * b; col = mix(LEATHER * np.ones(s.shape + (1,)), DARK, .30 + .55 * a + .28 * b); col = col * (1 + .10 * np.clip(g, -2.5, 2.5) + .10 * c)[..., None]; ro = .62 + .06 * b + .03 * g
    # bending has cracked it across, most where it always folds: at the holes
    q = np.stack([s * 150 + 1.2 * fb(p, 120, 2, seed + 20), y * 26, 0 * s], -1); r = 1 - np.abs(noise3(q.reshape(-1, 3), seed + 21).reshape(s.shape)) * 9; use = np.clip(.10 + .55 * fb(p, 14, 2, seed + 24) + .40 * rim, 0, 1)
    for h in holes: use = np.maximum(use, .75 * np.exp(-((s - h) / .010) ** 2))
    crack = np.clip(r, 0, 1) * use * face; H -= 1.3e-4 * crack; col = mix(col, DARK, .55 * crack)
    if lined:
        for sg in (1, -1):          # a pressed line and a row of thick stitches inside either edge
            H -= 2.6e-4 * np.exp(-((y * sg - WIDE / 2 + .0036) / .00038) ** 2) * face; pit = .0046; k = np.abs(np.mod(s / pit, 1) - .5) * pit; d = np.hypot(np.maximum(k - .00125, 0), y * sg - WIDE / 2 + .0036) / .00046; th = np.sqrt(np.clip(1 - d * d, 0, 1)) * face * (fb(np.stack([np.round(s / pit) * .05, 0 * s + sg, 0 * s], -1), 9, 1, 3) < .42); H += 5.2e-4 * th; col = mix(col, THREAD * (.62 + .30 * b)[..., None], (th > .05) * .92); ro = np.where(th > .05, .85, ro)
    patch = np.clip(.40 + 1.5 * fb(p, 16, 3, seed + 13) + .9 * b, 0, 1); wear = np.clip(rim ** 1.8 * (.22 + .95 * patch) + .28 * np.clip(a + .25, 0, 1) * face * np.clip(.5 + b, 0, 1) - .08, 0, 1); col = mix(col, DARK, .45 * rim * (1 - patch)); col = mix(col, WORN, .60 * wear)          # edges: burnished dark, rubbed pale in places; ro = ro - .16 * face * np.clip(.4 + a, 0, 1) + .10 * rim; soil = np.clip(.75 * fb(p, 24, 4, seed + 31) + .30 * np.clip(-g, 0, 2) * .5, 0, 1); col = mix(col, DUST, .30 * soil * (1 - .4 * rim)); ro += .12 * soil; col = mix(col, lin(104, 82, 60) * (.8 + .2 * c)[..., None], .75 * back)          # flesh side
    ao = np.ones_like(s)
    for i, h in enumerate(holes):
        L = .0021 if i != 1 else .0036; d = np.hypot(np.maximum(np.abs(s - h) - (L - .0021), 0), y); rr = d / .0024; ins = ss((1.10 - rr) / .18) * face; col = mix(col, WORN * .8, .8 * np.exp(-((rr - 1.35) / .35) ** 2) * face * (1 if i == 1 else .5)); H -= 1.1e-3 * ins - 1.6e-4 * np.exp(-((rr - 1.5) / .45) ** 2) * face; col = mix(col, lin(9, 7, 6), ins); ro = np.where(ins > .5, .95, ro); ao = ao * (1 - .75 * ins)
    return col, H, np.clip(ro, .30, .97), ao
def textures(A, k, ln, tv, total):
    T = Sheet(A); p, s, _ = ring(); E = np.cumsum(np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)]); hole = [total - .030 - .025 * i for i in range(6)]          # from the tip inwards
    for i in range(3):
        x, y, w, h = T.r(RECT["strap"][i]); a = np.arange(w) / (w - 1) * ln + k[i]; b = np.interp(1 - np.arange(h) / (h - 1), tv / tv[-1], np.arange(len(tv))); yy = np.interp(b, np.arange(len(tv)), p[:, 0]); oo = np.interp(b, np.arange(len(tv)), p[:, 1]); S_, Y = np.meshgrid(a, yy); back = np.broadcast_to((oo < .0005)[:, None] * 1., S_.shape); face = np.broadcast_to(ss((oo - .0028) / .0011)[:, None], S_.shape); step = np.abs(np.gradient(np.interp(b, np.arange(len(tv)), s))); c, H, r, ao = hide(S_, Y, face, back, hole); T.put(RECT["strap"][i], c, H, r, ao, 0., ln / (w - 1), np.maximum(step, 1e-6)[:, None])
    x, y, w, h = T.r(RECT["tab"]); S_, Y = np.meshgrid(np.arange(w) / (w - 1) * .026, (.5 - np.arange(h) / (h - 1)) * .013); c, H, r, ao = hide(S_ + 3, Y, np.ones_like(S_), 0 * S_, [], 5, False); T.put(RECT["tab"], c, H, r, ao, 0., .026 / w, .013 / h)
    # buckle: the mesh carries the soft half of the relief, the normal map the rest
    x, y, w, h = T.r(RECT["buckle"]); F = Face(w, h); X, Z, H = F.x, F.z, F.H; mm = F.mm; bl = lambda a, r: cv2.GaussianBlur(a, (0, 0), r / mm, borderType=cv2.BORDER_REPLICATE); hi = H - bl(H, .0009); wide = H - bl(H, .0030); P = np.stack([X, Z, 0 * X], -1); a, b, c = fb(P, 40, 3, 40), fb(P, 160, 4, 43), fb(P, 900, 3, 47)
    deep = np.clip(-hi / 2.0e-4 + .25 + .45 * b, 0, 1) * .7 + np.clip(-wide / 7e-4 + .15 + .5 * a, 0, 1) * .5; deep = np.clip(deep, 0, 1); high = np.clip(hi / 1.6e-4 + wide / 1.0e-3 - .15 + .35 * b, 0, 1); fine = 7e-6 * c + 1.5e-5 * b
    rg = np.random.default_rng(8); sc = np.zeros((h, w), np.float32)
    for _ in range(420): q = rg.uniform((0, 0), (w, h)); L = rg.uniform(.002, .014) / mm; t = rg.normal(.25, .7); v = np.array([np.cos(t), np.sin(t)]) * L / 2; cv2.line(sc, tuple(int(n * 16) for n in q - v), tuple(int(n * 16) for n in q + v), float(rg.uniform(.2, 1)), 1, cv2.LINE_AA, 4)
    sc = cv2.GaussianBlur(sc, (0, 0), .6) * np.clip(high + .2, 0, 1); brass, bright, tarn, dirt = lin(170, 136, 74), lin(218, 188, 122), lin(104, 80, 44), lin(38, 31, 24); col = mix(brass * np.ones(H.shape + (1,)), tarn, .45 + .8 * a + .4 * b); col = mix(col, bright, high * .85); col = mix(col, bright, .35 * sc); col = mix(col, dirt, .92 * deep ** 1.1); me = np.clip(.86 - .78 * deep ** 1.3, 0, 1); ro = np.clip(.47 - .15 * high + .10 * b + .10 * sc + .48 * deep, .22, .95); ao = 1 - np.clip(-wide / 1.0e-3, 0, .55)
    T.put(RECT["buckle"], col, (H - bl(H, .00042)) + fine - 1.2e-5 * sc, ro, ao, me, mm, mm); x, y, w, h = T.r(RECT["back"]); X, Z = np.meshgrid(np.arange(w) / w * .094, np.arange(h) / h * .068); P = np.stack([X, Z, 0 * X + 1], -1); b, a = fb(P, 160, 4, 53), fb(P, 40, 3, 50); T.put(RECT["back"], mix(brass * .8 * np.ones(X.shape + (1,)), dirt, .40 + .5 * a + .3 * b), 2e-5 * b, .50 + .15 * b, 1., .85, .094 / w, .068 / h)
    steel, shine, rust, grim = lin(150, 149, 145), lin(205, 204, 200), lin(92, 66, 46), lin(38, 35, 32)
    for i in range(8):
        x, y, w, h = T.r(RECT["steel"][i]); U, V = np.meshgrid(np.arange(w) / (w - 1), 1 - np.arange(h) / (h - 1)); t = U * 2 * np.pi; f = V * 2 * np.pi; P = np.stack([(.006 + .001 * np.cos(f)) * np.cos(t), (.004 + .001 * np.cos(f)) * np.sin(t), .001 * np.sin(f) + .1 * i], -1); b, c, a = fb(P, 500, 3, 60 + i), fb(P, 2200, 3, 66), fb(P, 160, 2, 69 + i); inn = ss((-np.cos(f) + .15) / .8); end = np.cos(t) ** 8 * inn; k = np.clip(.62 * inn - .9 * end + .35 * a + .3 * b, 0, 1); col = mix(steel * np.ones(U.shape + (1,)), shine, .5 * (1 - inn) * np.clip(.6 + b, 0, 1) + .8 * end); col = mix(col, grim, .8 * k); col = mix(col, rust, .35 * np.clip(2 * a - .5, 0, 1)); T.put(RECT["steel"][i], col, 6e-6 * c + 8e-6 * b, np.clip(.36 + .10 * b + .42 * k, .2, .9), 1 - .35 * k, np.clip(.96 - .6 * k, 0, 1), .030 / w, .0063 / h)
    T.save(); print("textures", A)

def save(name, parts, **kw):
    """parts: per pose a list of (points, normals, uv, tris)"""
    a, b = parts; k = np.cumsum([0] + [len(p[0]) for p in a]); J = lambda P, i: np.concatenate([p[i] for p in P]).astype(np.float32); np.savez(HERE + "/cache/final/belt_%s.npz" % name, co=J(a, 0), stand=J(b, 0), nrm=J(a, 1), nrm_stand=J(b, 1), uv=J(a, 2), tris=np.concatenate([p[3] + o for p, o in zip(a, k)]).astype(np.int32), kind="hard", tex="Belt", **kw); print("belt_%s: %d points, %d triangles" % (name, k[-1], sum(len(p[3]) for p in a)))
if __name__ == "__main__":
    a = [k for k in sys.argv[1:] if k[:2] != "--"] or ["mesh", "tex"]; o = dict(k[2:].split("=", 1) for k in sys.argv[1:] if k[:2] == "--"); t0 = time.time(); q = dict(np.load(HERE + "/cache/jeans.npz")); S = [Strip(q, k) for k in ("co", "stand")]; L = [leather(s) for s in S]; St = [split_strap(*l, s) for l, s in zip(L, S)]; os.makedirs(HERE + "/cache/final", exist_ok=True)
    if "mesh" in a:
        F = Face(); B = buckle(F); save("buckle", [[(*seat(s, B[0], B[1]), B[2], B[3])] for s in S]); res = {}; ch = [chain(q, s, res) for s in S]; tabs = []
        for M, Tab, _ in ch: n, m = Tab.shape[:2]; t = grid_tris(n, m); N = kit.vertex_normals(Tab.reshape(-1, 3), t); tabs.append((Tab.reshape(-1, 3), N, to_uv(RECT["tab"], *np.broadcast_arrays(np.linspace(0, 1, n)[:, None], np.linspace(.02, .98, m)[None])).reshape(-1, 2), t))
        s0 = [np.sign((p[1] * (p[0] - np.array([0, 0, .9])) * (1, 1, 0)).sum()) for p in tabs]; tabs = [(p[0], p[1] * s, p[2], p[3] if s > 0 else p[3][:, [0, 2, 1]]) for p, s in zip(tabs, s0)]; save("leather", [St[i][0] + [tabs[i]] for i in (0, 1)]); save("chain", [[(np.concatenate(M.P), np.concatenate(M.N), np.concatenate(M.U), np.concatenate(M.T))] for M, _, _ in ch])
    if "tex" in a: k = St[0][1]; textures(int(o.get("res", ATLAS)), L[0][1][k], St[0][2], L[0][2], L[0][1][-1])
    print("%.0f s" % (time.time() - t0))
