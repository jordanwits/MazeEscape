"""The inside of the mouth: teeth from the CC0 anatomical skull, gums grown over its jawbone, palate and tongue.

    python mouth.py            sculpts it: cache/hi_teeth.npz, hi_gums.npz, hi_tongue.npz
    parts(...)                 the light game meshes fitted to that sculpt (called by game.py)
    jaw(x, a)                  where the lower jaw goes when it opens by a degrees

Everything is in the head's own place in the A-pose, metres, face towards -y, z up."""
import copy
from tailor import *
import scipy.ndimage as nd
from mixing import SHAPES, mixed
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

# ---------------------------------------------------------------- the skull inside the sculpted head
EDGE = np.array([0, -.0748, -.0617]); SIZE, AT = 1.06, (0, -.1545, 1.6555)          # its upper incisors' edge, and where that sits behind the lips
HINGE = np.array([0, -.0557, 1.7095])          # jaw joint, just in front of the ear
UPPER = ((2, 9, 8, 7, 6, 5, 4), (3, 16, 15, 14, 13, 12, 11)); LOWER = ((17, 23, 24, 20, 19, 22, 21), (18, 30, 31, 27, 26, 29, 28))          # piece numbers from the middle to the back, left then right
CROWN = {1: (.0092, .0084, .0090, .0070, .0066, .0060, .0052), -1: (.0070, .0068, .0072, .0061, .0060, .0058, .0056)}          # how much of each tooth stands out of the gum
def place(co): return (co - EDGE) * SIZE + AT

def jaw(x, a, slide=.00040):
    """the lower jaw opened by a degrees (one number, or one per point): it turns about its joint, which slides forward a little"""
    a = np.broadcast_to(np.asarray(a, float), x.shape[:-1]); c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); q = x - HINGE; return np.stack([q[..., 0], c * q[..., 1] - s * q[..., 2] - slide * a, s * q[..., 1] + c * q[..., 2] - .35 * slide * a], -1) + HINGE

def teeth_list():
    """(piece, +1 upper / -1 lower, +1 left / -1 right, number from the middle)"""
    return [(k, up, s, i) for up, R in ((1, UPPER), (-1, LOWER)) for s, r in zip((1, -1), R) for i, k in enumerate(r)]

def skull():
    d = np.load(HERE + "/cache/skull_L3.npz"); q = d["quads"]; return place(d["co"].astype(float)), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), np.load(HERE + "/cache/skull_lab.npz")["lab"]

class Tooth:
    """one tooth: own axis from the biting edge to the root, height along it, and the frame across it"""
    def __init__(self, x, t, up, side, i):
        self.x, self.t, self.up, self.side, self.i = x, t, up, side, i; h = (x[:, 2] - (x[:, 2].min() if up > 0 else x[:, 2].max())) * up; H = h.max(); a = x[(h > .35 * H) & (h < .7 * H)].mean(0) - x[h < .35 * H].mean(0); self.ax = unit(a); s = x @ self.ax; self.s0 = s.min(); self.crown = CROWN[up][i]; self.s = s - self.s0
        q = x[self.s < self.crown]; q = q - q.mean(0); q = q - np.outer(q @ self.ax, self.ax); c = x[self.s < self.crown].mean(0); r = np.array([0, -.100, c[2]]) - c; self.lab = unit(-(r - self.ax * (r @ self.ax)))          # towards lips or cheek
        self.mes = np.cross(self.ax, self.lab); self.c = c
    def level(self, s):
        """middle of the tooth at that height"""
        m = np.abs(self.s - s) < .0005; q = self.x[m]; lo, hi = [], []
        for d in (self.lab, self.mes): v = q @ d; lo.append(v.min()); hi.append(v.max())
        o = self.ax * (self.s0 + s); return o + self.lab * (lo[0] + hi[0]) / 2 + self.mes * (lo[1] + hi[1]) / 2

def teeth(worn=True):
    """all 28, set a little crooked the way real ones are, worn at the edges, one front tooth chipped"""
    X, T, lab = skull(); out = []; r = np.random.default_rng(11)
    for k, up, side, i in teeth_list():
        m = lab == k; g = np.full(len(X), -1); g[m] = np.arange(m.sum()); t = g[T[m[T[:, 0]]]]; q = Tooth(X[m], t, up, side, i)
        if worn:
            crowd = {(-1, 1, 0): -7, (-1, -1, 0): 5, (-1, 1, 1): 9, (-1, -1, 1): -6, (1, 1, 1): -5, (1, -1, 1): 7}.get((up, side, i), r.uniform(-3, 3)); x = q.x - q.c; x = x @ rot(q.ax, crowd).T @ rot(q.lab, r.uniform(-1.6, 1.6)).T @ rot(q.mes, r.uniform(-1.5, 1.5)).T + q.c + q.ax * (r.uniform(-.00035, .00025) * (i > 0) - .0007 * (up > 0) - .0006 * (up > 0 and i == 1)) + q.lab * r.uniform(-.0002, .0002)          # the upper row hangs a little lower than on the skull, so it shows under the lip
            q = Tooth(x, t, up, side, i); e = noise3(x * 900 + 7 * k, 5); w = .00028 + .00018 * e; q.x = x + np.outer(np.maximum(w - q.s, 0) * .8, q.ax)          # flat, slightly uneven biting edge
            if (up, side, i) == (1, -1, 0):          # the chip: outer corner of his right upper front tooth
                mm = (q.x - q.c) @ q.mes; s_ = np.sign((q.x[q.s < .003] - q.c) @ q.mes @ np.ones(1) if False else ((q.c - np.array([0, q.c[1], q.c[2]])) @ q.mes)); far = mm * s_; pl = (far - .00245) * .78 + (.0021 - q.s) * .62 + .00022 * noise3(q.x * 1500, 6); d = np.maximum(pl, 0); q.x = q.x + np.outer(d, .62 * q.ax - .78 * s_ * q.mes) * .92
            q = Tooth(q.x, t, up, side, i)
        q.k = k; out.append(q)
    return out

# ---------------------------------------------------------------- gums
def nets(D, org, h):
    """surface where the grid D (x, y, z) crosses zero, negative inside"""
    s = D < 0; I = [np.arange(n - 1) for n in D.shape]; c = np.zeros(tuple(n - 1 for n in D.shape), np.int8); C = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for i, j, k in C: c += s[i:D.shape[0] - 1 + i, j:D.shape[1] - 1 + j, k:D.shape[2] - 1 + k]
    act = (c > 0) & (c < 8); A = np.argwhere(act); idx = np.full(act.shape, -1, np.int32); idx[act] = np.arange(len(A)); P = np.zeros((len(A), 3)); n = np.zeros(len(A))
    for a in C:
        for ax in range(3):
            if a[ax]: continue
            b = list(a); b[ax] = 1; va = D[tuple((A + a).T)]; vb = D[tuple((A + b).T)]; m = (va < 0) != (vb < 0); t = np.where(m, va / np.where(m, va - vb, 1), 0); q = np.tile(np.array(a, float), (len(A), 1)); q[:, ax] = t; P[m] += q[m]; n[m] += 1
    P = np.asarray(org) + (A + P / n[:, None]) * h; F = []
    for ax in range(3):
        e1, e2 = [(1, 2), (2, 0), (0, 1)][ax]; lo = [slice(1, -1)] * 3; lo[ax] = slice(0, -1); hi = list(lo); hi[ax] = slice(1, None); a, b = s[tuple(lo)], s[tuple(hi)]; w = np.argwhere(a != b); o = np.ones(3, int); o[ax] = 0; w = w + o; f = a[tuple((w - o).T)]; d1, d2 = np.zeros(3, int), np.zeros(3, int); d1[e1] = 1; d2[e2] = 1; q = np.stack([idx[tuple((w - u).T)] for u in (0 * d1, d1, d1 + d2, d2)], 1); q[~f] = q[~f][:, ::-1]; F.append(q)
    F = np.concatenate(F); F = F[(F >= 0).all(1)]; return P, np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]).astype(np.int32)

BOX = {1: ((-.041, -.1625, 1.6500), (.041, -.0830, 1.6900)), -1: ((-.041, -.1580, 1.6270), (.041, -.0830, 1.6610))}; STEP = .00036
def capsule(q, a, b, ra, rb):
    d = b - a; u = np.clip((q - a) @ d / (d @ d), 0, 1); return np.linalg.norm(q - a - u[:, None] * d, axis=1) - (ra + (rb - ra) * u)
def gum_field(up, TE):
    """distance to the gum: the jawbone with a soft layer over it, drawn up between the teeth"""
    X, T, lab = skull(); lo, hi = (np.array(v) for v in BOX[up]); b = T[lab[T[:, 0]] == (0 if up > 0 else 1)]; c = X[b].mean(1); b = b[((c > lo - .006) & (c < hi + .006)).all(1)]; S = kit.SDF(X, b, STEP, lo=lo, hi=hi, band=.006, rc=.0004); D = S.d.reshape(S.dim[::-1]).transpose(2, 1, 0).astype(np.float32) - .00125; ax = [lo[k] + np.arange(D.shape[k]) * STEP for k in range(3)]; k_ = .00055
    row = [q for q in TE if q.up == up]; ls, rs = [q for q in row if q.side > 0], [q for q in row if q.side < 0]; pairs = [(ls[0], rs[0])] + [(r[i], r[i + 1]) for r in (ls, rs) for i in range(6)]
    for a, b_ in pairs:          # the little points between neighbours
        s = max(a.crown, b_.crown); f = lambda q, s: q.level(s); m = (f(a, s * .98) + f(b_, s * .98)) / 2; o = -unit(a.ax + b_.ax); l = unit(a.lab + b_.lab); th = .0021 if max(a.i, b_.i) < 3 else .0034; tip = (.0030 if up > 0 else .0038) if max(a.i, b_.i) < 4 else .0020
        for e in (-1, 0, 1):
            p0, p1 = m - o * .0035 + l * e * th, m + o * (tip - .0009 * (e == 0)) + l * e * th * .62; w = [np.nonzero(np.abs(ax[k] - m[k]) < .0085)[0] for k in range(3)]; g = np.stack(np.meshgrid(*[ax[k][w[k]] for k in range(3)], indexing="ij"), -1); d = capsule(g.reshape(-1, 3), p0, p1, .0024, .0008).reshape(g.shape[:3]); s_ = tuple(slice(v[0], v[-1] + 1) for v in w); v = D[s_]; D[s_] = np.minimum(v, d) - k_ * np.log1p(np.exp(-np.abs(v - d) / k_))
    D = nd.gaussian_filter(D, 1.15); return D.astype(np.float32), lo

def tongue_xyz(u, v, fine=True):
    """u -1..1 from under one side over the top to under the other, v 0..1 from the tip to the root"""
    y = np.interp(v, [0, .10, .25, .45, .70, 1], [-.1392, -.1370, -.1300, -.1180, -.1010, -.0700]); top = np.interp(y, [-.1392, -.1370, -.1300, -.1180, -.1010, -.0850, -.0700], [1.6532, 1.6562, 1.6586, 1.6608, 1.6618, 1.6602, 1.6530]); w = np.interp(y, [-.1392, -.1370, -.1300, -.1180, -.1010, -.0850, -.0700], [.0030, .0098, .0146, .0178, .0196, .0204, .0190]); th = np.interp(v, [0, .1, .3, 1], [.0020, .0050, .0084, .0125])
    a = u * 2.05; x = w * np.sign(a) * np.abs(np.sin(np.clip(np.abs(a), 0, np.pi / 2 + .48))) ** .80; c = np.cos(a); z = top - th * (1 - np.sign(c) * np.abs(c) ** .72)
    gr = np.exp(-(x / .0016) ** 2) * np.interp(v, [0, .08, .3, .75, 1], [0, .4, 1, .7, 0]) * .0010 * (c > 0); z = z - gr + .0006 * np.exp(-((np.abs(x) / np.maximum(w, 1e-4) - .55) / .3) ** 2) * (c > 0) * np.minimum(v * 5, 1)
    p = np.stack([x + .0009 * np.sin(v * 5) * v, y, z], -1)
    if fine: q = p.reshape(-1, 3); p = p + np.stack([0 * z, 0 * z, (.00030 * noise3(q * 300, 41) + .00016 * noise3(q * 760, 42)).reshape(z.shape)], -1)
    return p
def grid_tris(m, n):
    i = np.arange(m * n).reshape(m, n); a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); return np.concatenate([np.c_[a, b, c], np.c_[a, c, d]]).astype(np.int32)

def sculpt():
    t0 = time.time(); TE = teeth(); C, T, K, o = [], [], [], 0
    for q in TE:
        t = q.t[(q.s[q.t] < q.crown + .0040).all(1)]; u, i = np.unique(t, return_inverse=True); C.append(q.x[u]); T.append(i.reshape(-1, 3) + o); K.append(np.full(len(t), q.k)); o += len(u)
    np.savez(HERE + "/cache/hi_teeth.npz", co=np.concatenate(C), tris=np.concatenate(T).astype(np.int32), piece=np.concatenate(K)); print("teeth %d tris %.1fs" % (sum(map(len, T)), time.time() - t0), flush=True); G = {}; C, T, K, o = [], [], [], 0
    for up in (1, -1):
        D, lo = gum_field(up, TE); x, t = nets(D, lo, STEP); G["D%d" % up] = D; G["lo%d" % up] = lo; C.append(x); T.append(t + o); K.append(np.full(len(t), up)); o += len(x)
    np.savez(HERE + "/cache/hi_gums.npz", co=np.concatenate(C), tris=np.concatenate(T), jaw=np.concatenate(K), **G); print("gums %d tris %.1fs" % (sum(map(len, T)), time.time() - t0), flush=True)
    u, v = np.meshgrid(np.linspace(-1, 1, 321), np.linspace(0, 1, 301)); x = tongue_xyz(u, v).reshape(-1, 3); t = grid_tris(*u.shape); n = kit.vertex_normals(x, t); t = t if n[np.argmax(x[:, 2]), 2] > 0 else t[:, [0, 2, 1]]; np.savez(HERE + "/cache/hi_tongue.npz", co=x, tris=t); print("tongue %d tris %.1fs" % (len(t), time.time() - t0), flush=True)

# ---------------------------------------------------------------- light meshes
def biting_edge(q):
    """a front tooth's edge as a bent line of three points (left, middle, right) that keeps to the sculpt's outline as well as three can: places across, heights, and for each the points on the lips' side, the tongue's side and the flank"""
    a, l = (q.x - q.c) @ q.mes, (q.x - q.c) @ q.lab; m = q.s < .0016; lo, hi = a[m].min(), a[m].max(); mid, half = (lo + hi) / 2, (hi - lo) / 2; low = lambda v: q.s[np.abs(a - v) < .00025].min(); out = [None, mid, None]; m = q.s < .0040; wide = a[m].min(), a[m].max()
    for side in (-1, 1):
        far = wide[(side + 1) // 2]; g = np.linspace(mid, far, 24)[:-1]; real = np.array([low(v) for v in g]); best = None
        for f in np.linspace(.45, 1.05, 25):
            v = mid + side * half * f
            if (v - far) * side > -.0002: continue
            h = low(v); r = max(.0013, h + .0008); m = np.abs(q.s - r) < .0003; end = (a[m].max() if side > 0 else a[m].min()); u = np.abs(g - mid); line = np.interp(u, [0, abs(v - mid), max(abs(end - mid), abs(v - mid) + 1e-5)], [low(mid), h, r]); e = np.abs(line - np.minimum(real, r)).sum()
            if best is None or e < best[0]: best = e, v
        out[side + 1] = best[1]
    B = kit.BVH(q.x, q.t); h = np.array([low(v) for v in out]) + .00012; P = []
    def hit(o, d): k, _, r = B.rays((o - d * .02)[None], d[None], 0, .04); return o + d * (r[0] - .02) if k[0] >= 0 else None
    for n, u in enumerate((-1, 0, 1)):
        while True:          # a hair further from the tip if both sides cannot be hit there
            o = q.c + q.mes * out[n]; o = o + q.ax * (q.s0 + h[n] - o @ q.ax); f, b = hit(o, -q.lab), hit(o, q.lab)
            if f is not None and b is not None: break
            h[n] += .00005
        P.append((f, b, hit((f + b) / 2 + q.ax * .0003, -q.mes * u) if u else None))
    return np.array(out), h, P

def tooth_mesh(q):
    """a barrel round the crown, fitted to the sculpted tooth; its open end is hidden in the gum"""
    front = q.i < 3
    if front:          # across means along its own edge, however crooked it stands
        p = q.x[q.s < .0016]; p = p - p.mean(0); p = p - np.outer(p @ q.ax, q.ax); w = np.linalg.eigh(p.T @ p)[1][:, 2]; q = copy.copy(q); q.mes = unit(w * np.sign(w @ q.mes)); q.lab = unit(q.lab - q.mes * (q.lab @ q.mes))
    B = kit.BVH(q.x, q.t); m = 8; w = .50 if front else .62; a = [(-1, w), (0, 1), (1, w), (1, 0), (1, -w), (0, -1), (-1, -w), (-1, 0)]; edge = biting_edge(q) if front else None; lv = [q.crown + .0028, q.crown * (.56 if front else .66), max(.0013, edge[1].max() + .0008) if front else q.crown * .40]; P = []          # the last ring stays below the corners of the biting edge
    for s in lv:
        c = q.level(s); n = q.x[np.abs(q.s - s) < .0005] - c; e = np.abs(n @ q.mes).max(), np.abs(n @ q.lab).max(); d = np.array([unit(q.mes * u * e[0] + q.lab * v * e[1]) for u, v in a]); k, b, r = _first(B, c, d); P.append(c + d * r[:, None])
    c = q.level(.0009 if front else .0016); n = q.x[q.s < (.0011 if front else .0024)] - c; e = np.abs(n @ q.mes).max() * (.97 if front else .90), np.abs(n @ q.lab).max() * (.80 if front else .86); top = np.array([c + q.mes * u * e[0] + q.lab * v * e[1] for u, v in a])
    if front:          # along the sculpted biting edge: lips' side, tongue's side and the two corners
        top = np.array([edge[2][int(u) + 1][0 if v > 0 else 1 if v < 0 else 2] for u, v in a])
    else:          # laid on the chewing surface from above; points beyond its rounded corners are pulled in until they land on it
        for _ in range(14):
            k, b, r = B.rays(top - q.ax * .006, np.tile(q.ax, (m, 1)), .0002, .02); miss = (k < 0) | (r - .0044 > .66 * lv[2])
            if not miss.any(): break
            top[miss] += (c - top[miss]) * .06
        assert not miss.any(), "tooth %d" % q.i; top = top + q.ax * (r - .006)[:, None]
    P.append(top); P = np.array(P); x = P.reshape(-1, 3); r = len(P); T, U = [], []; per = np.r_[0, np.cumsum(np.linalg.norm(np.roll(P[1], -1, 0) - P[1], axis=1))]; hv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]
    for i in range(r - 1):
        for j in range(m): k = (j + 1) % m; A, B_, C, D = i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j; uv = lambda p, c_: (per[c_], hv[p]); T += [(A, B_, C), (A, C, D)]; U += [(uv(i, j), uv(i, j + 1), uv(i + 1, j + 1)), (uv(i, j), uv(i + 1, j + 1), uv(i + 1, j))]
    g = lambda p: ((p - c) @ q.mes + per[-1] / 2, (p - c) @ q.lab + hv[-1] + .0014 + e[1]); o = (r - 1) * m
    if front:
        for A, B_, C in ((0, 1, 5), (0, 5, 6), (1, 2, 4), (1, 4, 5), (2, 3, 4), (6, 7, 0)):          # across the thin edge from front to back; running along it they would tip over, its middle stands higher than its corners
            T.append((o + A, o + B_, o + C)); U.append((g(top[A]), g(top[B_]), g(top[C])))
    else:
        k, b, h = _first(B, (c - q.ax * .006)[None], q.ax[None]); mid = c + q.ax * (h[0] - .006); x = np.concatenate([x, mid[None]])
        for j in range(m): k = (j + 1) % m; T.append((o + j, o + k, o + m)); U.append((g(top[j]), g(top[k]), g(mid)))
    T, U = np.array(T, np.int32), np.array(U); n = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])
    if (n * (x[T].mean(1) - P.mean((0, 1)))).sum() < 0: T, U = T[:, [0, 2, 1]], U[:, [0, 2, 1]]
    return x, T, U
def _first(B, c, d):
    """distance from c (one point, or one per ray) along the directions d to the first face"""
    f, b, r = B.rays(np.broadcast_to(c, d.shape), d, .0002, .02); assert (f >= 0).all(), "tooth is open"; return f, b, r

def arch(TE, up):
    """columns along the row of teeth from the back on his left round the front to the back on his right: at every front tooth and every gap"""
    row = [q for q in TE if q.up == up]; L, R = ([q for q in row if q.side == s] for s in (1, -1)); mid = lambda a, b: (a.level(a.crown) + b.level(b.crown)) / 2; o = []
    for r in (L, R):
        c = []
        for i, q in enumerate(r):
            if i < 4: c.append((q.level(q.crown), i, True))
            if i < 6: c.append((mid(q, r[i + 1]), i, False))
        b = r[-1]; e = b.level(b.crown); e2 = r[-2].level(r[-2].crown); c.append((e + (e - e2) * .62, 6, False)); o.append(c)
    return o[0][::-1] + [(mid(L[0], R[0]), 0, False)] + o[1]

def gum_mesh(TE, up, D, lo):
    A = arch(TE, up); p = np.array([a[0] for a in A]); s = np.gradient(p, axis=0); s[:, 2] = 0; s = unit(s); l = np.c_[s[:, 1], -s[:, 0], 0 * s[:, 0]]; l *= np.sign((l * (p - (0, -.105, 0))).sum(1))[:, None]; o = np.array([0, 0, -up]); n = len(A); R = []
    f = lambda q: nd.map_coordinates(D, ((q - lo) / STEP).T, order=1, mode="nearest")
    for k in range(n):
        C = p[k] - o * .0050 + l[k] * (0 if up > 0 else -.0002); th = np.radians(np.r_[-112:113:2]); r = np.arange(.0145, .0008, -.00012); d = np.sin(th)[:, None] * -l[k] * -1 * -1 + np.cos(th)[:, None] * o; q = C + d[:, None] * r[None, :, None]; v = f(q.reshape(-1, 3)).reshape(len(th), len(r)); inside = v < 0; i = np.where(inside.any(1), inside.argmax(1), len(r) - 1); rr = r[np.maximum(i - 1, 0)]; q = C + d * rr[:, None]; h = (q - C) @ o - 9 * (np.abs((q - p[k]) @ l[k]) > .0068); out, inn = th < -.09, th > .09          # th < 0: lip side
        a, b = np.nonzero(out)[0][np.argmax(h[out])], np.nonzero(inn)[0][np.argmax(h[inn])]
        def w(t): v = q[np.argmin(np.abs(np.degrees(th) - t))]; k_ = (v - p[k]) @ l[k]; return v - l[k] * (np.maximum(k_ - .0072, 0) + np.minimum(k_ + .0100, 0))          # further back the jaw's upright branch would pull it outwards
        R.append([w(-104), w(-74), q[a], q[b], w(72), w(102)])
    P = np.array(R).transpose(1, 0, 2)
    for r in (0, 1, 4, 5): P[r] = nd.gaussian_filter1d(P[r], .7, axis=0, mode="nearest")
    m = len(P); x = P.reshape(-1, 3); T = grid_tris(m, n); al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[1:5].mean(0), axis=0), axis=1))]; hv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]; uv = np.stack(np.meshgrid(al, hv), -1).reshape(-1, 2); isl = ["gum_%s" % ("u" if up > 0 else "l")] * len(T); U = uv[T]
    if up > 0:          # palate: across from one side to the other, vaulted
        h_ = n // 2; e = 4; top = []
        for k in range(1, h_ + 1):          # rows from the front to the back
            a, b = P[-1, h_ - k], P[-1, h_ + k]; q = [a + (b - a) * j / e for j in range(1, e)]
            for v in q: z = np.arange(1.6925, 1.6540, -.0002); i = np.nonzero(f(np.c_[np.tile(v[:2], (len(z), 1)), z]) < 0)[0]; v[2] = max(z[i[-1]] - .0002 if len(i) else 1.682, min(a[2], b[2]) - .002)
            top.append(q)
        top = np.array(top); o_ = len(x); x = np.concatenate([x, top.reshape(-1, 3)]); I = lambda k, j: (m - 1) * n + h_ - k if j == 0 else ((m - 1) * n + h_ + k if j == e else o_ + (k - 1) * (e - 1) + j - 1); q = [(I(k, j), I(k, j + 1), I(k + 1, j + 1), I(k + 1, j)) for k in range(1, h_) for j in range(e)]; f0 = (m - 1) * n + h_; t2 = [(f0, I(1, j), I(1, j + 1)) for j in range(e)] + [t for a, b, c, d in q for t in ((a, b, c), (a, c, d))]; T = np.concatenate([T, t2]); U = np.concatenate([U, x[np.array(t2)][:, :, :2] + (0, .3)]); isl += ["palate"] * len(t2)
    T = T.astype(np.int32); c = x[T].mean(1); nn = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]); g = np.stack([f(c + np.eye(3)[k] * .0004) - f(c - np.eye(3)[k] * .0004) for k in range(3)], 1); isl = np.array(isl)
    for k in np.unique(isl):          # facing out of the flesh
        w = isl == k
        if (nn[w] * g[w]).sum() < 0: T[w] = T[w][:, [0, 2, 1]]; U[w] = U[w][:, [0, 2, 1]]
    return x, T, U, isl

def tongue_mesh():
    u, v = np.meshgrid(np.array([-1, -.70, -.40, -.16, 0, .16, .40, .70, 1]), np.array([0, .06, .18, .34, .52, .74, 1.])); x = tongue_xyz(u, v, False).reshape(-1, 3); T = grid_tris(*u.shape); n = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]); T = T if n[:, 2].sum() > 0 else T[:, [0, 2, 1]]; g = x.reshape(u.shape + (3,)); w = np.linalg.norm(np.diff(g, axis=1), axis=2); a = np.concatenate([np.zeros((len(g), 1)), np.cumsum(w, 1)], 1); a -= a[:, 4:5]; l = np.linalg.norm(np.diff(g[:, 4], axis=0), axis=1); return x, T, np.stack([a, np.tile(np.r_[0, np.cumsum(l)][:, None], (1, u.shape[1]))], -1).reshape(-1, 2)[T]

def parts():
    """[(name, x, t, uv per corner in metres, island per triangle, +1 upper / -1 lower jaw)]"""
    TE = teeth(); d = np.load(HERE + "/cache/hi_gums.npz"); o = []
    for up, nm in ((1, "teeth_u"), (-1, "teeth_l")):
        X, T, U, I, n = [], [], [], [], 0
        for q in TE:
            if q.up != up: continue
            x, t, u = tooth_mesh(q); X.append(x); T.append(t + n); U.append(u * (1.7 if q.i < 4 else 1.1)); I += ["tooth/%d" % q.k] * len(t); n += len(x)
        o.append((nm, np.concatenate(X), np.concatenate(T), np.concatenate(U), np.array(I), up))
    for up, nm in ((1, "gums_u"), (-1, "gums_l")): x, t, u, i = gum_mesh(TE, up, d["D%d" % up], d["lo%d" % up]); o.append((nm, x, t, u * .9, i, up))
    x, t, u = tongue_mesh(); o.append(("tongue", x, t, u * 1.1, np.array(["tongue"] * len(t)), -1)); return o

# ---------------------------------------------------------------- shapes for talking
TURN = dict(Mouth_Open=14.0, Mouth_Wide=1.2, Mouth_Round=5.0, Mouth_Press=0., Mouth_Teeth=.5)          # degrees the jaw drops in each

def laplace(x, t):
    """how much every point differs from its neighbours, for smooth fields on the skin"""
    import scipy.sparse as sp
    n = len(x); I, J, V = [], [], []; A = np.zeros(n)
    for k in range(3):
        i, j, o = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]; u, v = x[i] - x[o], x[j] - x[o]; c = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12); c = np.clip(c, .02, 20) / 2; I += [i, j]; J += [j, i]; V += [c, c]; A += np.bincount(i, np.linalg.norm(np.cross(u, v), axis=1) / 6, n)
    W = sp.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr(); return sp.diags(np.asarray(W.sum(1)).ravel()) - W, np.maximum(A, 1e-12)
def smooth_field(L, A, fixed, val, soft=0.):
    """the smoothest field on the skin that takes the given values at the fixed points"""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    Q = (L.T @ sp.diags(1 / A) @ L + soft * L).tocsc(); fr = np.nonzero(~fixed)[0]; fx = np.nonzero(fixed)[0]; return_ = np.zeros((len(fixed),) + val.shape[1:]); return_[fx] = val[fx]; return_[fr] = sl.splu(Q[fr][:, fr]).solve(-(Q[fr][:, fx] @ val[fx])); return return_

def slit():
    """where the closed lips meet, from corner to corner"""
    import skin as SK
    P = pose(); q = SK.traces()["slit"]; W = np.zeros((len(q), len(NAMES))); W[:, IX["Head"]] = 1; q = P.skin(q, W); return q[np.argsort(q[:, 0])]

def sp_eye(n, v=1e-9):
    import scipy.sparse as sp; return sp.identity(n) * v
class Lips:
    """which points of the head belong to the upper and the lower lip, and how far along they lie. The rings round the mouth turn the
    corner at different places, the inner ones earlier than the outer ones, so each point is measured against its own ring's corner"""
    def __init__(self, x, t, inn, L):
        import scipy.sparse.linalg as sl; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        S = slit(); self.S = S; self.d = d = cKDTree(resample(S, 400)).query(x)[0]; N = len(x); X = x[:, 0]; free = d < .0125; ring = inn * 1.; fr, fx = np.nonzero(free)[0], np.nonzero(~free)[0]; ring[fr] = sl.splu(L.tocsc()[fr][:, fr]).solve(-(L.tocsr()[fr][:, fx] @ ring[fx])); self.ring = ring          # 0 on the face to 1 inside, level lines run round the mouth
        xc = np.full(N, .030); w = np.nonzero(d < .0115)[0]
        for g in (1, -1):
            q = w[g * X[w] > 0]; top = np.array([np.sort(g * X[q][np.abs(ring[q] - r) < .035])[-3:].mean() for r in ring[q]]); xc[q] = top
        self.xc = xc; self.s = np.clip(X / xc, -1, 1); self.a = np.minimum(np.abs(X) / xc, 1); E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); reg = (d < .0105) & (self.a < .93); e = E[reg[E].all(1)]; l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)), directed=False)[1]; u, c = np.unique(l[reg], return_counts=True); b = u[np.argsort(-c)[:2]]; m = sorted([reg & (l == k) for k in b], key=lambda q: -x[q, 2].mean()); self.n = [int(q.sum()) for q in m]; assert len(m) == 2 and min(self.n) > 100, "lips not told apart: %s" % c
        side = m[0] * 1. - m[1]; un = (d < .0125) & (side == 0) & (self.a > .85); fr, fx = np.nonzero(un)[0], np.nonzero(~un)[0]; side[fr] = sl.splu((L.tocsc()[fr][:, fr] + sp_eye(len(fr))).tocsc()).solve(-(L.tocsr()[fr][:, fx] @ side[fx])); self.side = side; self.near = (d < .0027) & (side != 0)          # +1 upper, -1 lower, running through zero where a ring turns the corner

def _two(side, up, lo): return np.where(side > 0, up, lo) * np.abs(side)          # one movement for the upper lip, one for the lower, none where they join
def face_shapes(p):
    """{name: how far every point of the head moves}, and how much of the jaw's turn each takes"""
    x, t, n = p["x"], p["t"], p["n"]; inn = p["v_in"] > .5; L, A = laplace(x, t); K = Lips(x, t, inn, L); X, Y, Z = x.T; ax = np.abs(X); hw = p["W"][:, IX["Head"]]; out = ~inn; s, sd, a = K.s, K.side, np.minimum(K.a, 1); f = np.clip(1 - a ** 2, 0, 1) ** .66
    still = out & ((Z > 1.693) | (Y > -.040) | (hw < .60) | (Z < 1.574) | ((Z > 1.6675) & (ax < .017) & (Y < -.150)) | ((Z > 1.686) & (Y < -.10))) | inn & (Z > 1.676); chin = out & (ax < .026) & (Y < -.138) & (Z > 1.600) & (Z < 1.641) & (K.d > .010) | out & (ax < .020) & (Y < -.125) & (Z < 1.612) & (Z > 1.585) | inn & (Z < 1.640) & (Y > -.150) & (Y < -.080)
    side = out & (ax > .030) & (ax < .055) & (Y < -.095) & (Y > -.125) & (Z < 1.618) & (Z > 1.600)          # the jawbone's lower edge
    fixed = still | chin | K.near; v = np.zeros(len(x)); v[chin] = 1; v[K.near] = (.5 - .5 * f * sd)[K.near]; fixed |= side; v[side & ~chin] = np.clip((-.070 - Y) / .040, .45, 1)[side & ~chin]; w = smooth_field(L, A, fixed, v[:, None], 1.)[:, 0]; w = np.clip(w, 0, 1.03)
    turn = lambda deg: jaw(x, deg * w) - x; e, k = 1 - a ** 2, ss((a - .45) / .55); g = np.sign(s); mm = .001; z0 = np.zeros(len(x))
    hole = np.clip(1 - (a / .54) ** 2, 0, 1) ** .55; seal = _two(sd, -.5, .5) * 1.64 * TURN["Mouth_Round"] * f * (1 - hole)          # "oo": only the middle half of the narrowed mouth stands open, towards the corners the lips stay together although the jaw drops
    lip = dict(Mouth_Open=(-g * 2.6 * k, .3 * k, _two(sd, 2.6 * e ** .5, -.2 * e)),
               Mouth_Wide=(g * 7.4 * a ** 1.25, 3.4 * k + .9 * e, 1.7 * k + _two(sd, 1.7 * e, -1.5 * e)),
               Mouth_Round=(-g * 15.2 * a, -(7.4 + 1.8 * k), seal + _two(sd, 1.1 * hole, .7 * hole)),
               Mouth_Press=(g * .6 * k, 1.9 * e + .5, _two(sd, -.9 - 0 * e, 1.6 + 0 * e)),
               Mouth_Teeth=(-g * 1.0 * k, -.9 * e, _two(sd, 2.6 * e ** .7, -3.2 * e ** .7)))
    red = out & (K.d > .0054) & (K.d < .0084) & (sd != 0)          # the edge of the red, held too where lips push out or roll in
    edge = dict(Mouth_Wide=(g * 6.6 * a ** 1.25, 3.0 * k + 1.1 * e, 1.6 * k + _two(sd, .8 * e, -.6 * e)), Mouth_Round=(-g * 13.4 * a, -(6.4 + 1.6 * k), seal * .9 + _two(sd, .2 * hole, .2 * hole)), Mouth_Press=(z0, .3 * e, _two(sd, -1.3 * e, .8 * e)))
    # what the rest of the face does along with the lips
    G_ = lambda c, r, d: (lambda m: np.stack([g * d[0] * m, d[1] * m, d[2] * m], 1))(np.exp(-((ax - c[0]) / r[0]) ** 2 - ((Y - c[1]) / r[1]) ** 2 - ((Z - c[2]) / r[2]) ** 2)) * mm
    def fold(p0, p1, r, d):
        """a soft crease along the line from the wing of the nose past the corner of the mouth"""
        q = np.stack([ax, Z], 1) - p0; l = np.subtract(p1, p0); u = np.clip(q @ l / (l @ l), 0, 1); m = np.exp(-((q - u[:, None] * l) ** 2).sum(1) / r ** 2) * (Y < -.105) * np.interp(u, [0, .2, .8, 1], [.5, 1, 1, .4]); return np.stack([g * 0, d * m, 0 * m], 1) * mm
    face = dict(Mouth_Open=G_((.047, -.106, 1.652), (.015, .026, .021), (-2.6, 1.4, -1.0)) + G_((.029, -.138, 1.675), (.008, .016, .013), (-.8, 1.1, -1.6)),
                Mouth_Wide=G_((.043, -.124, 1.680), (.014, .022, .013), (1.6, -2.4, 2.6)) + fold((.0225, 1.690), (.0385, 1.655), .0046, 1.9) + G_((.050, -.112, 1.655), (.010, .022, .016), (1.6, -.6, .4)),
                Mouth_Round=G_((.044, -.114, 1.655), (.015, .024, .018), (-2.6, .6, 0)) + G_((.026, -.140, 1.676), (.009, .016, .012), (-1.2, -.8, -.8)),
                Mouth_Press=G_((0, -.150, 1.630), (.015, .020, .009), (0, -1.0, 1.6)) + G_((.034, -.132, 1.652), (.007, .014, .010), (.6, .8, 0)),
                Mouth_Teeth=G_((.040, -.126, 1.678), (.014, .022, .013), (.5, -.9, .9)))
    top = still & ~(out & (Z > 1.6675) & (ax < .017) & (Y < -.150) & (Z < 1.6815)); hold = top | out & (ax < .020) & (Y < -.135) & (Z > 1.600) & (Z < 1.632) | inn & ((Z < 1.640) | (Y > -.110)) | out & (Z < 1.600); o = {}
    for q in SHAPES:
        fx = hold | K.near; v = np.zeros((len(x), 3)); v[K.near] = np.stack(np.broadcast_arrays(*lip[q]), 1)[K.near] * mm
        if q in edge: m = red & ~fx; fx = fx | m; v[m] = np.stack(np.broadcast_arrays(*edge[q]), 1)[m] * mm
        o[q] = smooth_field(L, A, fx, v, 1.) + turn(TURN[q]) + face[q] * (out * ss((K.d - .004) / .010) * ss((1.6955 - Z) / .010))[:, None]
    return o, w, K

def add_shapes(G):
    """stores the shapes in every part of the head: p['sh'][name] = movement in the A-pose, p['sht'] the same in the T-pose"""
    h = next(p for p in G["parts"] if p["name"] == "head"); o, w, K = face_shapes(h); h["sh"] = o; h["v_jaw"] = w; h["v_ring"] = K.ring
    for p in G["parts"]:
        if p["kind"] == "mouth": p["sh"] = {q: (jaw(p["x"], TURN[q]) - p["x"] if p["up"] < 0 else np.zeros_like(p["x"])) for q in SHAPES}
        if "sh" in p: Ai = np.linalg.inv(p["M"]); p["sht"] = {q: np.einsum("nij,nj->ni", Ai, v) for q, v in p["sh"].items()}
    return K
posed_with = mixed

if __name__ == "__main__":
    import pickle
    if sys.argv[1:] == ["shapes"]: f_ = HERE + "/cache/game.pkl"; G = pickle.load(open(f_, "rb")); t0 = time.time(); K = add_shapes(G); c = K.xc[K.near]; print("lips: corners from %.1f (inside) to %.1f mm (outside), points upper %d lower %d, %.1fs" % (1e3 * c.min(), 1e3 * c.max(), *K.n, time.time() - t0)); pickle.dump(G, open(f_ + ".tmp", "wb")); os.replace(f_ + ".tmp", f_); sys.exit()
    sculpt(); t0 = time.time()
    for nm, x, t, u, i, up in parts(): print("  %-8s %4d points %4d tris, islands %d, box %s %s" % (nm, len(x), len(t), len(np.unique(i)), x.min(0).round(4), x.max(0).round(4)))
    print("light meshes %.1fs" % (time.time() - t0))
