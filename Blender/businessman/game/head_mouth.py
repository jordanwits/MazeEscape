"""The inside of the businessman's mouth and its five shapes: the Drifter's (../drifter/mouth.py, corners.py), fitted into a skull of his own.
All shapes and measures are worked out on the head before its face is drawn out and reshaped (`mark` in head_hi.npz), because there his mouth lies within a millimetre of the Drifter's and every number in here was tuned for that.
    to_his(x) / to_mine(q)            teeth, gums, tongue and lining: the Drifter's place and the businessman's. A plain scale and shift fitted to face.shape(face.longer()) round the front teeth, so no tooth is bent
    own(p)                            skin: a place on the head before it is reshaped (metres) -> the same place on his, as sculpted
    wide(q) / narrow(q)               skin: places round the lips at the Drifter's width, and back: his mouth is narrower
    parts()                           teeth, gums, tongue in the A-pose
    lining(co, idx)                   lays the cheeks' lining against the teeth and takes apart lips that run through each other (sculpt points)
    add_shapes(P)                     Mouth_Open, _Wide, _Round, _Press, _Teeth for the head's parts; the jaw's turn is that of jaw.py"""
import copy
from game_base import *
import scipy.ndimage as nd, scipy.sparse as sp
from scipy.interpolate import UnivariateSpline
from mixing import SHAPES
import jaw as JW, face as FC
V_ = ""; HIS = HERE + "/../drifter/cache"; MINE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/cache"          # his is only read
def own(p): return FC.shape(FC.longer((p - (0, 0, joints.LIFT)) / joints.SCALE)) * joints.SCALE + (0, 0, joints.LIFT)
FROM = np.array([0, -.1545, 1.6555]); TO = np.array(eval(os.environ.get("M_AT", "(0., -.1517, 1.6501)"))); SIZE_ = np.array(eval(os.environ.get("M_SIZE", "(.85, .93, 1.0)")))          # the edge of the upper front teeth, in the Drifter's head and in this one; how much narrower his jaw is
def to_his(x): return (x - TO) / SIZE_ + FROM
def to_mine(q): return (q - FROM) * SIZE_ + TO
MID = .0012; _W = np.array([(0, 0), (.0135, .0146), (.0272, .0301), (.0400, .0428), (.0560, .0582), (.0800, .0800), (.1200, .1200), (.4, .4)])          # the middle of his lips lies a little to his left; half widths: here, at the Drifter's
def _bend(v, a, b):
    from scipy.interpolate import PchipInterpolator
    g = np.linspace(0, .4, 40001); y = PchipInterpolator(_W[:, 0], _W[:, 1])(g); return np.sign(v) * (np.interp(np.abs(v), g, y) if a else np.interp(np.abs(v), y, g))
def wide(q): q = q.copy(); q[:, 0] = _bend(q[:, 0] - MID, 1, 0); return q
def narrow(q): q = q.copy(); q[:, 0] = _bend(q[:, 0], 0, 1) + MID; return q

# ---------------------------------------------------------------- the skull inside the sculpted head
EDGE = np.array([0, -.0748, -.0617]); SIZE, AT = 1.06, (0, -.1545, 1.6555)          # its upper incisors' edge, and where that sits behind the lips
HINGE = np.array([0, -.0557, 1.7095])          # jaw joint, just in front of the ear, in the Drifter; on his own head jaw.py has it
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
    d = np.load(HIS + "/skull_L3.npz"); q = d["quads"]; return place(d["co"].astype(float)), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), np.load(HIS + "/skull_lab.npz")["lab"]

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

def square(q, mesial, distal, r=.0007):
    """fills the worn-round corners of a front tooth's biting edge, on the side towards the middle of the mouth (mesial) and away from it (distal), 0..1"""
    a = (q.x - q.c) @ q.mes; m = -q.side * np.sign(q.mes[0]); out = q.x.copy(); h = np.arange(.0001, .0050, .0001)
    for way, amt in ((m, mesial), (-m, distal)):
        if not amt: continue
        b = a * way; w = np.array([(lambda v: v.max() if len(v) else np.nan)(b[np.abs(q.s - v_) < .00015]) for v_ in h]); ok = np.isfinite(w); w = np.interp(h, h[ok], w[ok]); top = np.argmax(np.where((h > .0012) & (h < .0036), w, -1)); goal = np.where(h < h[top], w[top] - np.where(h < r, r - np.sqrt(np.maximum(r * r - (r - h) ** 2, 0)), 0), w); k = nd.gaussian_filter1d(1 + amt * (np.maximum(goal, w) / w - 1), 1.5, mode="nearest"); f = np.where(b > 0, np.interp(q.s, h, k, right=1.), 1); out += np.outer((f - 1) * a, q.mes)
    return out
def straight(q, keep=.90):
    """a front tooth of the lower jaw gets narrow towards its root. In a living mouth gum hides that; here both sides run down almost parallel as far as the tooth can be seen, and a little deeper"""
    a = (q.x - q.c) @ q.mes; h = np.arange(.0001, q.crown + .0062, .0001); out = q.x.copy()
    for way in (1, -1):
        b = a * way; w = np.array([(lambda v: v.max() if len(v) else np.nan)(b[np.abs(q.s - v_) < .00015]) for v_ in h]); ok = np.isfinite(w); w = np.interp(h, h[ok], w[ok]); top = np.argmax(np.where((h > .0012) & (h < q.crown * .8), w, -1)); goal = w[top] * (1 - (1 - keep) * ss((h - h[top]) / max(q.crown - h[top], .002))); goal = w + (np.maximum(goal, w) - w) * ss((h - h[top]) / .0010) * ss((q.crown + .0060 - h) / .0024); out += np.outer((np.interp(q.s, h, nd.gaussian_filter1d(goal / w, 3, mode="nearest"), right=1.) - 1) * a * (b > 0), q.mes)
    return out
class Arch:
    """the line a row of teeth stands on, seen from above, measured from the middle, his left positive"""
    def __init__(self, row):
        L, R = ([q for q in row if q.side == s] for s in (1, -1)); p = np.array([q.level(.0025)[:2] for q in R[::-1] + L]); s = arclen(p); f = [UnivariateSpline(s, p[:, k], k=3, s=len(p) * .0003 ** 2) for k in (0, 1)]; g = np.linspace(-.014, s[-1] + .014, 5000); i = np.clip(g, 0, s[-1]); self.c = np.stack([h(i) + h.derivative()(i) * (g - i) for h in f], 1); self.d = unit(np.gradient(self.c, axis=0)); l = arclen(self.c); self.l = l - np.interp((s[len(R) - 1] + s[len(R)]) / 2, g, l); self.tree = cKDTree(self.c); self.moved = [], []
    def of(self, x): return self.l[self.tree.query(x[:, :2])[1]]
    def at(self, l): return [np.stack([np.interp(l, self.l, v[:, k]) for k in (0, 1)], -1) for v in (self.c, self.d)]
    def slide(self, x, l0, l1):
        """carries points that belong to place l0 of the line along to place l1"""
        (c0, d0), (c1, d1) = self.at(l0), self.at(l1); a = x[:, :2] - c0; u, v = (a * d0).sum(-1), a[:, 1] * d0[..., 0] - a[:, 0] * d0[..., 1]; o = x.copy(); o[:, :2] = c1 + u[:, None] * d1 + v[:, None] * np.stack([-d1[..., 1], d1[..., 0]], -1); return o
    def follow(self, x):
        """the jawbone goes with its teeth"""
        l = self.of(x); a, b = np.sort(self.moved[0]), np.sort(self.moved[1]); return self.slide(x, l, l + np.interp(l, a, b - a))
ARCH = {}
def close_up(TE, touch=.00005):
    """on the dry skull the teeth stand apart; in a living mouth neighbours touch. Every tooth slides along its row, from the middle outwards, until it meets the one before it"""
    for up in (1, -1):
        row = [q for q in TE if q.up == up]; A = ARCH[up] = Arch(row); L, R = ([q for q in row if q.side == s] for s in (1, -1)); l0 = {q.k: A.of(q.level(.0025)[None])[0] for q in row}; crown = lambda q: q.s < q.crown + .0004
        def solid(q, x): m = crown(q); return kit.BVH(x, q.t[m[q.t].all(1)])
        def close(q, goal, both=None):
            t = 0.
            for _ in range(80):
                x = A.slide(q.x, l0[q.k], l0[q.k] - q.side * t); B = goal if both is None else solid(both, A.slide(both.x, l0[both.k], l0[both.k] - both.side * t)); d = B.closest(x[crown(q)])[2].min()
                if d < touch or t > .0045: break
                t += max(d * (.9 if both is None else .45), 4e-6)
            return t
        def put(q, t): A.moved[0].append(l0[q.k]); A.moved[1].append(l0[q.k] - q.side * t); q.x = A.slide(q.x, l0[q.k], l0[q.k] - q.side * t)
        t = close(L[0], None, R[0]); put(L[0], t); put(R[0], t)
        for r in (L, R):
            for a, b in zip(r, r[1:]): put(b, close(b, solid(a, a.x)))
    out = []
    for q in TE: n = Tooth(q.x, q.t, q.up, q.side, q.i); n.k = q.k; out.append(n)
    return out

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
            if i < 2: q = Tooth(square(q, *((.95, .90) if up < 0 else ((1., 0 if side < 0 else .55), (.80, .35))[i])), t, up, side, i)
            if up < 0 and i == 2: q = Tooth(q.x + np.outer(np.maximum(.0011 - q.s, 0) * .85, q.ax), t, up, side, i); q = Tooth(square(q, .60, .50), t, up, side, i)          # the pointed one ground down by the years
            if up < 0 and i < 3: q = Tooth(straight(q), t, up, side, i)
        q.k = k; out.append(q)
    return close_up(out) if worn else out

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
    X, T, lab = skull(); lo, hi = (np.array(v) for v in BOX[up]); b = T[lab[T[:, 0]] == (0 if up > 0 else 1)]; c = X[b].mean(1); b = b[((c > lo - .006) & (c < hi + .006)).all(1)]; k = np.unique(b); X = X.copy(); X[k] = ARCH[up].follow(X[k]); S = kit.SDF(X, b, STEP, lo=lo, hi=hi, band=.006, rc=.0004); D = S.d.reshape(S.dim[::-1]).transpose(2, 1, 0).astype(np.float32) - .00125; ax = [lo[k] + np.arange(D.shape[k]) * STEP for k in range(3)]; k_ = .00055
    row = [q for q in TE if q.up == up]; ls, rs = [q for q in row if q.side > 0], [q for q in row if q.side < 0]; pairs = [(ls[0], rs[0])] + [(r[i], r[i + 1]) for r in (ls, rs) for i in range(6)]
    def join(p0, p1, ra, rb, at):          # flows into the gum round it
        w = [np.nonzero(np.abs(ax[k] - at[k]) < .0085)[0] for k in range(3)]; g = np.stack(np.meshgrid(*[ax[k][w[k]] for k in range(3)], indexing="ij"), -1); d = capsule(g.reshape(-1, 3), p0, p1, ra, rb).reshape(g.shape[:3]); s_ = tuple(slice(v[0], v[-1] + 1) for v in w); v = D[s_]; D[s_] = np.minimum(v, d) - k_ * np.log1p(np.exp(-np.abs(v - d) / k_))
    for a, b_ in pairs:          # the little points between neighbours
        s = max(a.crown, b_.crown); f = lambda q, s: q.level(s); m = (f(a, s * .98) + f(b_, s * .98)) / 2; o = -unit(a.ax + b_.ax); l = unit(a.lab + b_.lab); far = max(a.i, b_.i); th = .0021 if far < 3 else .0034; tip = (.0032 if up > 0 else .0023) if far < 4 else .0022; ra, rb = (.0023, .0008) if far > 3 else (.0017, .0007) if up > 0 else (.0014, .0010)
        for e in (-1, 0, 1):
            if up < 0 and far < 4: p0, p1, r0, r1 = m - o * .0035 + l * e * .0017, m + o * (.0013, .0020, .0009)[e + 1] + l * e * .0010, .0024, .0009          # below, where one looks at them from above: low, broad at the foot, lying back between the teeth instead of standing in front of them
            else: p0, p1, r0, r1 = m - o * .0035 + l * e * th, m + o * (tip - .0009 * (e == 0)) + l * e * th * .62, ra, rb
            join(p0, p1, r0, r1, m)
    if up < 0:          # and before each front tooth the gum ends in a flat bow, not in a pointed one
        for q in row:
            if q.i < 3: c = q.level(q.crown + .0007); v = q.x[np.abs(q.s - q.crown) < .0006] - c; w_, u = v @ q.mes, v @ q.lab; at = lambda k: c + q.mes * np.abs(w_).max() * k + q.lab * (u[np.abs(w_ - np.abs(w_).max() * k) < .0005].max() - .00055); [join(at(k), at(k + .3), .0011, .0011, c) for k in (-.6, -.3, 0, .3)]          # follows the tooth's round face
    D = nd.gaussian_filter(D, 1.15); return D.astype(np.float32), lo

RIDGE = ((-.1452, .0028, .0098, .24, .00085), (-.1408, .0022, .0125, .30, .00100), (-.1362, .0026, .0138, .34, .00090), (-.1312, .0034, .0120, .30, .00065))          # where each begins beside the middle line, from where to where outwards, how far it bends back, how high
def ridges(D, lo):
    """behind the upper front teeth the palate carries a few low folds running outwards, and a seam down its middle"""
    n = D.shape; x, y, z = (lo[k] + np.arange(n[k]) * STEP for k in range(3)); X, Y = np.meshgrid(x, y, indexing="ij"); a = np.abs(X); h = np.zeros(X.shape)
    for i, (y0, x0, x1, bend, high) in enumerate(RIDGE):
        for side in (1, -1): r = noise3(np.stack([a * 190, 0 * X + 7.3 * i + 3 * side, 0 * X], -1).reshape(-1, 3), 51).reshape(X.shape); q = Y - (y0 + .0006 * side * (i % 2) + bend * a ** 1.5 * 9 + .0011 * r); h += (X * side > 0) * high * (.75 + .5 * r) * np.exp(-(q / .00105) ** 2) * ss((a - x0 * (1.15 - .3 * (side > 0))) / .0022) * (1 - ss((a - x1 * (1 - .12 * r)) / .0030))
    h += .00045 * np.exp(-(X / .0009) ** 2) * ss((Y + .1455) / .006) * (1 - ss((Y + .112) / .012)) + .0011 * np.exp(-(X / .0022) ** 2 - ((Y + .1462) / .0026) ** 2); return D - (h[..., None] * ((z > 1.6600) & (z < 1.6900))[None, None]).astype(np.float32)

VEIL = np.array([(0, -84.4, 59.2, 0, -105.3, 82.9), (1.2, -84.5, 60.2, 2.6, -105.3, 82.9), (2.0, -84.9, 64.4, 5.2, -105.3, 82.9), (3.9, -85.6, 68.6, 8.4, -105.3, 82.8), (8.2, -86.4, 70.2, 12.0, -105.3, 82.6), (12.8, -87.4, 67.4, 18.0, -105.2, 77.3), (16.4, -88.3, 61.0, 24.0, -104.8, 71.8), (19.4, -88.4, 52.0, 29.0, -97.5, 66.0), (22.2, -86.6, 40.0, 32.0, -88.0, 42.0)])          # his left half in millimetres, heights above 1600: for places from the middle outwards the free edge and where it begins
def veil(u, v, fine=True):
    """the soft palate: a curtain that hangs from the end of the hard one, the uvula in its middle, at its sides two folds running down to the tongue. Without it one looks past the teeth into an empty bag.
    u -1..1 from his right to his left, v 0..1 from where it begins to its free edge, ..2 round the edge, ..3 up its back"""
    from scipy.interpolate import PchipInterpolator
    k = np.linspace(0, 1, len(VEIL)); q = PchipInterpolator(np.r_[-k[:0:-1], k], np.concatenate([VEIL[:0:-1] * (-1, 1, 1, -1, 1, 1), VEIL])); u, v = np.asarray(u, float), np.asarray(v, float)
    def front(u, v): e = q(u) * 1e-3 + (0, 0, 1.6, 0, 0, 1.6); w = v[:, None] * np.pi / 2; E, R = e[None, :, :3], e[None, :, 3:]; p = R + (E - R) * np.stack([v[:, None] + 0 * u, np.sin(w) + 0 * u, 1 - np.cos(w) + 0 * u], -1); p[..., 1] -= .0014 * np.exp(-(p[..., 0] / .0025) ** 2) * ss((1.6700 - p[..., 2]) / .006); return p
    d = 1e-3; f = np.clip(v, 0, 1); f = np.where(v > 2, 3 - v, f); P = front(u, f); du, dv = front(u + d, f) - front(u - d, f), front(u, f + d) - front(u, f - d); N = unit(np.cross(du, dv)); N *= -np.sign(N[..., 1:2]); T = unit(du); M = unit(dv - (dv * T).sum(-1, keepdims=True) * T); r = (.0014 + .0004 * np.exp(-(u / .20) ** 2))[None, :, None]; s = (np.clip(v - 1, 0, 1) * np.pi)[:, None, None]
    if fine: g = P.reshape(-1, 3); P = P + N * ((.00028 * noise3(g * 130, 43) + .00010 * noise3(g * 420, 44)) * 1.).reshape(P.shape[:2])[..., None] + N * (.00035 * np.exp(-(P[..., 0] / .0010) ** 2) * ss(f / .25)[:, None])[..., None]          # a seam down its middle
    return P + M * r * np.sin(s) - N * r * (1 - np.cos(s))

ROUND = np.pi / 2.05
def tongue_xyz(u, v, fine=True):
    """u -ROUND..ROUND once around from the middle of the underside, 0 = middle of the top, v 0..1 from the tip to the root. Broad and flat: it lies in the lower jaw and
    fills it from the side teeth on his left to those on his right, its tip behind the lower front teeth"""
    y = np.interp(v, [0, .012, .04, .10, .22, .42, .68, 1], [-.1431, -.1429, -.1420, -.1398, -.1335, -.1210, -.1020, -.0700]); Y_ = np.array([-1431, -1429, -1420, -1398, -1370, -1335, -1290, -1210, -1120, -1020, -920, -820, -700]) * 1e-4
    top = np.interp(y, Y_, np.array([16524, 16534, 16546, 16562, 16576, 16590, 16603, 16622, 16638, 16650, 16652, 16632, 16570]) * 1e-4); w = np.interp(y, Y_, np.array([.05, 2.8, 6.0, 9.4, 12.0, 14.4, 16.6, 19.2, 21.2, 22.8, 23.6, 23.4, 21.6]) * 1e-3); th = np.interp(v, [0, .012, .04, .1, .3, 1], [.00003, .0014, .0028, .0043, .0064, .0095]); dome = np.interp(v, [0, .08, .3, .7, 1], [0, .0006, .0018, .0026, .0014])          # rounded off to a point at the tip
    a = u * 2.05; c = np.cos(a); q = np.abs(np.sin(np.clip(np.abs(a), 0, np.pi))) ** .66; x = w * np.sign(a) * q; z = top - dome * q ** 2 - th * (1 - np.sign(c) * np.abs(c) ** .66)
    z = z - np.exp(-(x / .0023) ** 2) * np.interp(v, [0, .06, .25, .75, 1], [0, .3, 1, .8, 0]) * .00075 * (c > 0); p = np.stack([x + .0007 * np.sin(v * 5) * v, y, z], -1)
    if fine: q = p.reshape(-1, 3); p = p + np.stack([0 * z, 0 * z, (.00026 * noise3(q * 85, 41) + .00007 * noise3(q * 330, 42)).reshape(z.shape) * (c > 0)], -1)
    return p
def grid_tris(m, n):
    i = np.arange(m * n).reshape(m, n); a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); return np.concatenate([np.c_[a, b, c], np.c_[a, c, d]]).astype(np.int32)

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
            if f is not None and b is not None and np.linalg.norm(f - b) > .0004: break
            h[n] += .00005
        P.append((f, b, hit((f + b) / 2 + q.ax * .0003, -q.mes * u) if u else None))
    return np.array(out), h, P

def tooth_mesh(q):
    """a barrel round the crown, fitted to the sculpted tooth; its open end is hidden in the gum"""
    front = q.i < 3
    if front:          # across means along its own edge, however crooked it stands
        p = q.x[q.s < .0016]; p = p - p.mean(0); p = p - np.outer(p @ q.ax, q.ax); w = np.linalg.eigh(p.T @ p)[1][:, 2]; q = copy.copy(q); q.mes = unit(w * np.sign(w @ q.mes)); q.lab = unit(q.lab - q.mes * (q.lab @ q.mes))
    B = kit.BVH(q.x, q.t); m = 8; w = .50 if front else .62; a = [(-1, w), (0, 1), (1, w), (1, 0), (1, -w), (0, -1), (-1, -w), (-1, 0)]; edge = biting_edge(q) if front else None; h_ = np.arange(.30 if front else .50, .62 if front else .80, .03) * q.crown; wide = h_[np.argmax([np.ptp(q.x[np.abs(q.s - v) < .0003] @ q.mes) for v in h_])]; lv = [q.crown + .0028, wide, max(.0013, edge[1].max() + .0008) if front else q.crown * .40]; P = []          # the last ring stays below the corners of the biting edge
    for s in lv:
        c = q.level(s); n = q.x[np.abs(q.s - s) < .0005] - c; e = np.abs(n @ q.mes).max(), np.abs(n @ q.lab).max(); d = np.array([unit(q.mes * u * e[0] + q.lab * v * e[1]) for u, v in a]); k, b, r = _first(B, c, d); w_ = c + d * r[:, None]
        if s < q.crown:          # the flanks go out to where the tooth meets its neighbours, wherever that is between front and back
            for j, (u, v) in enumerate(a):
                if v == 0: w_[j] = c + q.mes * (n @ q.mes * u).max() * u + q.lab * (((w_[j - 1] + w_[(j + 1) % m]) / 2 - c) @ q.lab); w_[j] += q.ax * (q.s0 + s - w_[j] @ q.ax)
        P.append(w_)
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

def margin(q, light, p, l, o, f):
    """where the gum's edge crosses a tooth in the plane through p: height by the sculpt, place just before the face of the light tooth"""
    h = np.arange(-.0050, .0036, .00010); O = p + o * h[:, None] + l * .013; d = np.tile(-l, (len(h), 1)); a = []
    for B in (q.bvh, light): k, _, r = B.rays(O, d, .0002, .016); a.append(np.where(k >= 0, r, np.nan))
    r = np.arange(.0020, .0160, .00010); v = f((O[:, None] - l * r[None, :, None]).reshape(-1, 3)).reshape(len(h), len(r)) < 0; g = np.where(v.any(1), r[v.argmax(1)], 9.); m = np.isfinite(a[0]) & (g > a[0]); i = np.nonzero(m)[0][-1] if m.any() else len(h) - 1; i = i - (m[i::-1].argmin() if not m[i::-1].all() else i + 1) + 1 if m.any() else i; return O[i] - l * ((a[1][i] if np.isfinite(a[1][i]) else a[0][i]) - (.00022 if o[2] < 0 else .00040))
def bow(K, h, n):
    """the n places whose straight joints keep closest to the bow h over K; its two ends are always taken"""
    m = len(K); c = np.full((m, m), np.inf)
    for a in range(m):
        for b in range(a + 1, m): v = np.abs(np.interp(K[a:b + 1], K[[a, b]], h[[a, b]]) - h[a:b + 1]); c[a, b] = ((v[1:] + v[:-1]) / 2 * np.diff(K[a:b + 1])).sum()
    e = c[0]; way = []
    for _ in range(n): v = e[:, None] + c; way.append(v.argmin(0)); e = v.min(0)
    o = [m - 1]
    for w in way[::-1]: o.append(w[o[-1]])
    return K[o[:0:-1]]
def arch(TE, up, f):
    """columns along the row of teeth from the back on his left round the front to the back on his right: one at every gap, and at a front tooth as many as its gum needs to run in a bow.
    Each with its place, the direction to the lips and, before a tooth, where the gum's edge crosses it on the lips' side and on the tongue's"""
    T = [q for q in TE if q.up == up and q.side > 0][::-1] + [q for q in TE if q.up == up and q.side < 0]; o = np.array([0, 0, -up]); v = np.array([q.level(q.crown) for q in T]); g = np.concatenate([[v[0] + (v[0] - v[1]) * .62], (v[1:] + v[:-1]) / 2, [v[-1] + (v[-1] - v[-2]) * .62]]); s = np.gradient(g, axis=0); s[:, 2] = 0; s = unit(s); l = np.c_[s[:, 1], -s[:, 0], 0 * s[:, 0]]; l *= np.sign((l * (g - (0, -.105, 0))).sum(1))[:, None]; out = [(g[0], l[0], None)]
    for i, q in enumerate(T):
        if q.i < 4:
            q.bvh = kit.BVH(q.x, q.t); B = kit.BVH(*tooth_mesh(q)[:2]); K = np.arange(-.9, .91, .1); at = lambda k: (v[i] + (g[i + (k > 0)] - v[i]) * abs(k), unit((l[i] + l[i + 1]) / 2 * (1 - abs(k)) + l[i + (k > 0)] * abs(k))); h = np.array([margin(q, B, *at(k), o, f) @ o for k in K]); k = np.isfinite(h); e = np.r_[-1, K[k], 1]; h = np.r_[0, h[k], 0]; h -= h[1:-1].min(); h[[0, -1]] = np.maximum(h[[1, -2]], (.0062 if up > 0 else .0042) if q.i < 3 else .0045 if up > 0 else .0040); k = np.linspace(-1, 1, 41); c = bow(k, np.interp(k, e, h), (7 if up < 0 else 4) if q.i < 3 else 3 if up < 0 else 2)
            if up < 0: c[np.abs(c).argmin()] = 0          # one at the ridge down the light tooth's face, or it would come out as a spike below the gum's edge
            for k in c: p, d = at(k); out.append((p, d, [margin(q, B, p, d * e, o, f) for e in (1, -1)]))
        out.append((g[i + 1], l[i + 1], None))
    return out

def gum_mesh(TE, up, D, lo):
    f = lambda q: nd.map_coordinates(D, ((q - lo) / STEP).T, order=1, mode="nearest"); A = arch(TE, up, f); p, l = (np.array([a[k] for a in A]) for k in (0, 1)); o = np.array([0, 0, -up]); n = len(A); R = []
    for k in range(n):
        C = p[k] - o * .0050 + l[k] * (0 if up > 0 else -.0002); th = np.radians(np.r_[-112:113:2]); r = np.arange(.0145, .0008, -.00012); d = np.sin(th)[:, None] * -l[k] * -1 * -1 + np.cos(th)[:, None] * o; q = C + d[:, None] * r[None, :, None]; v = f(q.reshape(-1, 3)).reshape(len(th), len(r)); inside = v < 0; i = np.where(inside.any(1), inside.argmax(1), len(r) - 1); rr = r[np.maximum(i - 1, 0)]; q = C + d * rr[:, None]; h = (q - C) @ o - 9 * (np.abs((q - p[k]) @ l[k]) > .0068); out, inn = th < -.09, th > .09          # th < 0: lip side
        a, b = np.nonzero(out)[0][np.argmax(h[out])], np.nonzero(inn)[0][np.argmax(h[inn])]
        if A[k][2] is None and np.abs(p[k][0]) < .018: z = np.nonzero((np.arange(len(h)) < a) & (h < h[a] - .0014))[0]; b, a = a if h[a] > h[b] else b, z[-1] if len(z) else a          # between front teeth: the face of the little point, then its top; it lies deeper than the teeth and would leave a slot
        def w(t): v = q[np.argmin(np.abs(np.degrees(th) - t))]; k_ = (v - p[k]) @ l[k]; return v - l[k] * (np.maximum(k_ - .0072, 0) + np.minimum(k_ + .0100, 0))          # further back the jaw's upright branch would pull it outwards
        e = [v - o * .00016 for v in A[k][2]] if A[k][2] else [q[a], q[b]]; R.append(([w(-76)] if up > 0 else [w(-104), w(-74)]) + [e[j] if np.isfinite(e[j]).all() else q[(a, b)[j]] for j in (0, 1)] + ([w(72), w(102)] if up > 0 else [w(80)]))          # under the tongue nobody sees the lower gum
    P = np.array(R).transpose(1, 0, 2)
    i = 1 if up > 0 else 2          # rows before the gum's edge; the upper lip never bares more
    for r in (*range(i), *range(i + 2, len(P))): P[r] = nd.gaussian_filter1d(P[r], 1.5, axis=0, mode="nearest")
    m = len(P); x = P.reshape(-1, 3); T = grid_tris(m, n); al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[i - 1:i + 3].mean(0), axis=0), axis=1))]; hv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]; uv = np.stack(np.meshgrid(al, hv), -1).reshape(-1, 2); isl = ["gum_%s" % ("u" if up > 0 else "l")] * len(T); U = uv[T]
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
    if up > 0:          # behind it, in the same island of the texture, the soft palate
        k = np.linspace(0, 1, 9); q = veil(np.r_[-k[:0:-1], k], np.array([0, .36, .70, .97, 1.62]), False); t2 = grid_tris(*q.shape[:2]); a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[1:3].mean(0), axis=0), axis=1))]; b = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=2)[:, 4:-4].mean(1))]; uv = np.stack(np.meshgrid(a - a[8], b), -1).reshape(-1, 2) * .55 + (0, x[T[isl == "palate"]][:, :, 1].max() + .3035); q = q.reshape(-1, 3); nn = np.cross(q[t2[:, 1]] - q[t2[:, 0]], q[t2[:, 2]] - q[t2[:, 0]]); t2 = t2 if nn[:, 1].sum() < 0 else t2[:, [0, 2, 1]]; T = np.concatenate([T, (t2 + len(x)).astype(np.int32)]); x = np.concatenate([x, q]); U = np.concatenate([U, uv[t2]]); isl = np.r_[isl, ["palate"] * len(t2)]
    return x, T, U, isl

def tongue_mesh():
    """rings from the tip to the root and one point that closes the tip"""
    U_ = np.array([-ROUND, -1, -.72, -.44, -.19, -.055, 0, .055, .19, .44, .72, 1, ROUND]); u, v = np.meshgrid(U_, np.array([.030, .09, .18, .30, .44, .60, .79, 1.])); g = tongue_xyz(u, v, False); tip = tongue_xyz(np.zeros((1, 1)), np.zeros((1, 1)), False)[0]; x = np.concatenate([g.reshape(-1, 3), tip]); T = grid_tris(*u.shape); n = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]); T = T if n[:, 2].sum() > 0 else T[:, [0, 2, 1]]; m = len(U_); f = np.stack([np.full(m - 1, len(x) - 1), np.arange(m - 1), np.arange(m - 1) + 1], 1); n = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]); f = f if n[:, 1].sum() < 0 else f[:, [0, 2, 1]]
    w = np.linalg.norm(np.diff(g, axis=1), axis=2); w[:, [0, -1]] *= .35; a = np.concatenate([np.zeros((len(g), 1)), np.cumsum(w, 1)], 1); a -= a[:, m // 2:m // 2 + 1]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g[:, m // 2], axis=0), axis=1))]; uv = np.concatenate([np.stack([a, np.tile(l[:, None], (1, m))], -1).reshape(-1, 2), [[0, -np.linalg.norm(tip[0] - g[0, m // 2]) - .0006]]]); T = np.concatenate([T, f]); return x, T, uv[T]

def his_parts():
    """[(name, x, t, uv per corner in metres, island per triangle, +1 upper / -1 lower jaw)]"""
    TE = teeth(); d = np.load(HIS + "/hi_gums%s.npz" % V_); o = []
    for up, nm in ((1, "teeth_u"), (-1, "teeth_l")):
        X, T, U, I, n = [], [], [], [], 0
        for q in TE:
            if q.up != up: continue
            x, t, u = tooth_mesh(q); X.append(x); T.append(t + n); U.append(u * (1.7 if q.i < 4 else 1.1)); I += ["tooth/%d" % q.k] * len(t); n += len(x)
        o.append((nm, np.concatenate(X), np.concatenate(T), np.concatenate(U), np.array(I), up))
    for up, nm in ((1, "gums_u"), (-1, "gums_l")): x, t, u, i = gum_mesh(TE, up, d["D%d" % up], d["lo%d" % up]); o.append((nm, x, t, u * .9, i, up))
    x, t, u = tongue_mesh(); o.append(("tongue", x, t, u * 1.1, np.array(["tongue"] * len(t)), -1)); return o

# ---------------------------------------------------------------- shapes for talking
TURN = JW.TURN          # degrees the jaw drops in each; ROUND_ of everything is used for "oo": all the way to the end it stands off like a tube, a voice never needs that
ROUND_ = .60
LIPS_ = np.array([0, .0003, -.0006])          # the last bit between his lips before the reshaping and the Drifter's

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
    """where the closed lips meet, from corner to corner, before the face is reshaped, at the Drifter's width"""
    q = np.load(MINE + "/head_marks.npz")["slit"] * joints.SCALE + (0, 0, joints.LIFT); return wide(q[np.argsort(q[:, 0])] + LIPS_)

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
            q = w[g * X[w] > 0]; top = np.array([np.sort(g * X[q][np.abs(ring[q] - r) < .035])[-3:].mean() for r in ring[q]]); b = np.exp(-((ring[q][:, None] - ring[q]) / .045) ** 2); m = b @ ring[q] / b.sum(1); d_ = ring[q] - m[:, None]; xc[q] = ((b * (1 + (ring[q][:, None] - m[:, None]) * d_ / np.maximum((b * d_ ** 2).sum(1) / b.sum(1), 1e-9)[:, None])) @ top) / b.sum(1)          # smoothed over the rings, or neighbours on one lip would get uneven places and the open lip a step
        self.xc = xc; self.s = np.clip(X / xc, -1, 1); self.a = np.minimum(np.abs(X) / xc, 1); E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); reg = (d < .0105) & (self.a < .93); e = E[reg[E].all(1)]; l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)), directed=False)[1]; u, c = np.unique(l[reg], return_counts=True); b = u[np.argsort(-c)[:2]]; m = sorted([reg & (l == k) for k in b], key=lambda q: -x[q, 2].mean()); self.n = [int(q.sum()) for q in m]; assert len(m) == 2 and min(self.n) > 100, "lips not told apart: %s" % c
        side = m[0] * 1. - m[1]; un = (d < .0125) & (side == 0) & (self.a > .85); fr, fx = np.nonzero(un)[0], np.nonzero(~un)[0]; side[fr] = sl.splu((L.tocsc()[fr][:, fr] + sp_eye(len(fr))).tocsc()).solve(-(L.tocsr()[fr][:, fx] @ side[fx])); self.side = side; self.near = (d < .0027) & (side != 0)          # +1 upper, -1 lower, running through zero where a ring turns the corner

def _two(side, up, lo): return np.where(side > 0, up, lo) * np.abs(side)          # one movement for the upper lip, one for the lower, none where they join
gape = lambda a: np.clip(1 - a ** 2, 0, 1) ** .76          # how far the lips stand apart along the mouth when the jaw drops, 1 in the middle, 0 at the corners
def purse(K, x):
    """"oo": the ring muscle draws the mouth together like a purse. Over a good half of their length the lips run round an oval opening as a thick rounded ring; from its sides to the corners, which come
    in and forward, they lie pressed on each other. How far they press there is weighed against Mouth_Open: while the jaw is nearly shut they stay closed right up to the oval, and the more it drops the
    further the opening runs out towards the corners, always as one curve. Every point has a place along the lip (0 middle, 1 corner) and one across it (ring: .13 above the red, .3 crest, .48 the edge
    one looks past, .65 inside); the two say where it goes. Returns how far the points move and which points they are"""
    from scipy.interpolate import PchipInterpolator as P_, RBFInterpolator
    X, Y, Z = 1e3 * x.T; Z = Z - 1650; s, u, r, sd = K.s, K.a, K.ring, K.side; W, H, IN, SIDE = 6.3, 6.5, 14.0, .58; led = (r > .13) & (r < .67) & (K.d < .0125) & (sd != 0); v = np.zeros((len(x), 3)); g = np.linspace(0, 1, 401)
    def line(k, y): c = P_(k, y)(g); c = np.r_[c[80:0:-1], c, 2 * c[-1] - c[-2:-82:-1]]; return np.interp(u, g, nd.gaussian_filter1d(c, 7)[80:-80])          # a soft curve through these heights at these places along the lip
    xc = 1e3 * K.xc; cor = np.where(X > 0, *(np.median(xc[led & (np.abs(r - .45) < .03) & (X * i > 0) & (u > .5)]) for i in (1, -1))); a = np.pi / 2 * np.minimum(u / SIDE, 1); k = (0, .13, .25, .36, .47)
    rx = W * np.sin(a) + (cor - IN - W) * line((0, .60, .67, .76, .88, 1), (0, 0, .06, .28, .65, 1)); rz = line(k + (.55, .61, .68, .78, .88, .95, 1), tuple(H * np.cos(np.pi / 2 * np.array(k) / SIDE)) + (.50, -1.2, -2.7, -3.4, -3.0, -1.9, 0)); ry = line((0, .42, .62, .75, .88, 1), (-169.6, -169.6, -169.0, -166.4, -162.2, -157.6))          # the inner edge of the ring; where its height falls below nothing it slips behind the other lip
    turn = np.radians(52) * ss(u / .54); end = ss((u - .54) / .46); thick = np.maximum(1 - (np.maximum(u - .62, 0) / .38) ** 2.2, 0) ** .7
    for up in (1, -1):
        m, f = led & (up * sd > -1), led & (up * sd > .05); O, F = (P_((.10, .18, .25, .31, .37, .43, .48, .54, .62, .68), q)(r[m]) for q in ((9.6, 7.3, 5.6, 3.9, 1.8, .4, 0, .2, 1.3, 2.7) if up > 0 else (10.4, 8.0, 6.1, 4.2, 1.9, .4, 0, .2, 1.4, 2.8), (.2, 2.6, 3.9, 4.2, 3.2, 1.1, -1.0, -3.3, -6.0, -7.2) if up > 0 else (-1.5, 1.4, 3.1, 3.7, 3.0, 1.1, -1.0, -3.3, -6.0, -7.2)))          # across the lip: how far out from that edge, how far in front of it
        q = lambda w: np.c_[s[w] * 29, r[w] * 18]; y0, z0 = RBFInterpolator(q(f), np.c_[Y, Z][f], smoothing=2., neighbors=80)(q(m)).T; y0, z0 = (b + (c[m] - b) * ss((u[m] - .80) / .13) for b, c in ((y0, Y), (z0, Z)))          # the lip at rest, smoothed: its own unevenness stays, except the dimple at the corner, which the stretched skin takes out
        T = np.stack([np.sign(s[m]) * (rx[m] + O * np.sin(turn[m]) * (1 - end[m]) + (xc - cor)[m] * end[m]), ry[m] - F * (.2 + .8 * thick[m]) - (up < 0) * .9 * np.exp(-((u[m] - .62) / .16) ** 2), 2.8 + .5 * s[m] + up * (rz[m] + O * np.cos(turn[m]) * thick[m])], 1); v[m] += (.5 + .5 * up * sd[m])[:, None] * (T - np.stack([X[m], y0, z0], 1))
    return v * 1e-3, led

def face_shapes(p):
    """{name: how far every point of the head moves}, and how much of the jaw's turn each takes"""
    x, t, n = p["x"], p["t"], p["n"]; inn = p["v_in"] > .5; L, A = laplace(x, t); K = Lips(x, t, inn, L); X, Y, Z = x.T; ax = np.abs(X); out = ~inn; s, sd, a = K.s, K.side, np.minimum(K.a, 1); f = gape(a)
    still = out & ((Z > 1.693) | (Y > -.040) | (Z < 1.546) | ((Z > 1.6675) & (ax < .017) & (Y < -.150)) | ((Z > 1.686) & (Y < -.10))) | inn & (Z > np.where(Y > -.141, 1.6685, 1.676)); chin = out & (ax < .026) & (Y < -.138) & (Z > 1.600) & (Z < 1.641) & (K.d > .010) | out & (ax < .020) & (Y < -.120) & (Z < 1.612) & (Z > 1.598) | inn & (Z < np.where(Y > -.141, 1.6478, 1.640)) & (Y > -.150) & (Y < -.070)
    side = out & (ax > .030) & (ax < .055) & (Y < -.095) & (Y > -.125) & (Z < 1.618) & (Z > 1.600)          # the jawbone's lower edge
    fixed = still | chin | K.near; v = np.zeros(len(x)); v[chin] = 1; v[K.near] = (.5 - .5 * f * sd)[K.near]; fixed |= side; v[side & ~chin] = np.clip((-.070 - Y) / .040, .45, 1)[side & ~chin]; w = smooth_field(L, A, fixed, v[:, None], 1.)[:, 0]; w = np.clip(w, 0, 1.03)
    turn = lambda deg: jaw(x, deg * w) - x; e, k = 1 - a ** 2, ss((a - .45) / .55); g = np.sign(s); mm = .001; z0 = np.zeros(len(x))
    lip = dict(Mouth_Open=(-g * 2.6 * k, .3 * k, _two(sd, 2.6 * e ** .5, -.2 * e)),
               Mouth_Wide=(g * 7.4 * a ** 1.25, 3.4 * k + .9 * e, 1.7 * k + _two(sd, 1.7 * e, -1.5 * e)),
               Mouth_Press=(g * .6 * k, 1.9 * e + .5, _two(sd, -.9 + .40 * k, 1.6 - .75 * k)),          # hard in the middle, at the corners the lips only rest on each other, or the line between them would end in a hook
               Mouth_Teeth=(-g * 1.0 * k, -.9 * e, _two(sd, 2.6 * e ** .7, -3.2 * e ** .7)))
    red = out & (K.d > .0054) & (K.d < .0084) & (sd != 0)          # the edge of the red, held too where lips push out or roll in
    edge = dict(Mouth_Wide=(g * 6.6 * a ** 1.25, 3.0 * k + 1.1 * e, 1.6 * k + _two(sd, .8 * e, -.6 * e)), Mouth_Press=(z0, .3 * e, _two(sd, -1.3 * e, .8 * e)))
    # what the rest of the face does along with the lips
    G_ = lambda c, r, d: (lambda m: np.stack([g * d[0] * m, d[1] * m, d[2] * m], 1))(np.exp(-((ax - c[0]) / r[0]) ** 2 - ((Y - c[1]) / r[1]) ** 2 - ((Z - c[2]) / r[2]) ** 2)) * mm
    q = np.stack([ax, Z], 1) - (.0225, 1.690); l = np.array([.0160, -.0350]); u = np.clip(q @ l / (l @ l), 0, 1); q = q - u[:, None] * l; far = np.linalg.norm(q, axis=1) * np.sign(q[:, 0] * -l[1] + q[:, 1] * l[0]); along = (Y < -.105) * np.interp(u, [0, .2, .8, 1], [.5, 1, 1, .4])          # the fold from the wing of the nose past the corner of the mouth: distance to it, + towards the cheek
    fold = lambda r, d: np.stack([g * 0, d * np.exp(-(far / r) ** 2) * along, g * 0], 1) * mm; pad = ss((far + .0010) / .0060)[:, None]          # the cheek slides over it when he grins and stops there
    low, high = (ss((z_ - Z) / w_)[:, None] for z_, w_ in ((1.6955, .010), (1.7240, .026)))          # the eyelids never move; in a grin the skin below them still rises a hair
    face = dict(Mouth_Open=low * (G_((.047, -.108, 1.652), (.015, .026, .023), (-4.4, 2.2, -1.6)) + G_((.030, -.138, 1.676), (.009, .017, .014), (-1.0, 1.7, -2.6)) + fold(.0050, -.8)) + high * G_((.041, -.126, 1.697), (.017, .026, .013), (-.5, .9, -2.0)),
                Mouth_Wide=high * pad * (G_((.045, -.124, 1.683), (.016, .026, .015), (3.0, -5.6, 5.2)) + G_((.050, -.112, 1.655), (.011, .024, .017), (2.6, -1.8, .8))) + high * G_((.034, -.132, 1.710), (.020, .024, .011), (.2, -1.0, 1.4)) + low * fold(.0042, 3.6),
                Mouth_Round=low * (G_((.045, -.114, 1.655), (.015, .025, .020), (-4.2, 1.0, 0)) + G_((.027, -.140, 1.677), (.010, .017, .013), (-1.6, -1.2, -1.0)) + fold(.0052, -1.5)),
                Mouth_Press=low * (G_((0, -.150, 1.629), (.017, .022, .010), (0, -2.3, 2.9)) + G_((.036, -.132, 1.652), (.008, .015, .011), (.9, -1.0, 0))),
                Mouth_Teeth=low * (G_((.040, -.126, 1.679), (.015, .023, .014), (1.1, -2.2, 2.4)) + fold(.0044, 1.9)) + high * G_((.0190, -.1560, 1.692), (.0070, .0130, .0085), (.9, .1, 2.2)))
    top = still & ~(out & (Z > 1.6675) & (ax < .017) & (Y < -.150) & (Z < 1.6815)); hold = top | out & (ax < .020) & (Y < -.135) & (Z > 1.600) & (Z < 1.632) | inn & ((Z < 1.640) | (Y > -.110) | (Y > -.141) & ((Z < 1.6478) | (Z > 1.6685))) | out & (Z < 1.600); o = {}
    for q in SHAPES:
        if q == "Mouth_Round": v, m = purse(K, x); fx = hold | m; v[m] -= turn(TURN[q])[m]
        else: fx = hold | K.near; v = np.zeros((len(x), 3)); v[K.near] = np.stack(np.broadcast_arrays(*lip[q]), 1)[K.near] * mm
        if q in edge: m = red & ~fx; fx = fx | m; v[m] = np.stack(np.broadcast_arrays(*edge[q]), 1)[m] * mm
        o[q] = smooth_field(L, A, fx, v, 1.) + turn(TURN[q]) + face[q] * (out * ss((K.d - .004) / .010))[:, None]
    return o, w, K

def parts():
    """the Drifter's teeth, gums and tongue in this head. His chipped front tooth is whole here: the one beside it, mirrored, with the same painting"""
    f = MINE + "/head_mouth_parts.pkl"; import pickle
    if os.path.exists(f): P = pickle.load(open(f, "rb"))
    else: P = his_parts(); pickle.dump(P, open(f, "wb"))
    o = []
    for nm, x, t, u, isl, up in P:
        if nm == "teeth_u":
            good, bad = "tooth/%d" % UPPER[0][0], "tooth/%d" % UPPER[1][0]; g, b = isl == good, isl == bad; v = np.unique(t[g]); w = np.unique(t[b]); y = x[v].copy(); mid = (x[v][:, 0].min() + x[w][:, 0].max()) / 2; y[:, 0] = 2 * mid - y[:, 0]; keep = np.setdiff1d(np.arange(len(x)), w); new = np.full(len(x), -1); new[keep] = np.arange(len(keep)); at = np.full(len(x), -1); at[v] = len(keep) + np.arange(len(v))
            t = np.concatenate([new[t[~b]], at[t[g]][:, [0, 2, 1]]]); u = np.concatenate([u[~b], u[g][:, [0, 2, 1]]]); isl = np.r_[isl[~b], isl[g]]; x = np.concatenate([x[keep], y])
        o.append((nm, to_mine(x), t.astype(np.int32), u, isl, up))
    return o

# ---------------------------------------------------------------- the lining, as in ../drifter/corners.py
def soften(co, t, w, times=14):
    """rounds the bottom of the dimple where the lips no longer meet"""
    k = np.nonzero((w[t] > .01).any(1))[0]; e = np.concatenate([t[k][:, [0, 1]], t[k][:, [1, 2]], t[k][:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(co),) * 2).tocsr(); A.data[:] = 1; g = np.asarray(A.sum(1)).ravel(); i = np.nonzero((w > .01) & (g > 2))[0]; x = co.copy()
    for _ in range(times): x[i] += (A[i] @ x / g[i, None] - x[i]) * (.6 * w[i])[:, None]
    return x
def untangle_(co, t, e, sg, inside):
    """near the corner e of the mouth both lips go back to where they just press together, then the fold behind it is rounded off"""
    q = (co - e) * (sg, 1, 1); m = (np.abs(q[:, 2]) < .0065) & (q[:, 0] > -.0120) & (q[:, 0] < .0040) & (q[:, 1] > -.0070) & (q[:, 1] < .0120); T = t[m[t].any(1)]; B = kit.BVH(co, T); n = kit.vertex_normals(co, t); nn = np.cross(co[T[:, 1]] - co[T[:, 0]], co[T[:, 2]] - co[T[:, 0]]); nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-15); x = co.copy(); deep = 0
    for way in (1, -1):
        i = np.nonzero(m & (n[:, 2] * way < -.12))[0]; k, _, r = B.rays(co[i] + (0, 0, way * 1e-5), np.tile([0, 0, float(way)], (len(i), 1)), 0, .0025); h = np.where((k >= 0) & (nn[np.maximum(k, 0), 2] * way > .1), r, 0); deep = max(deep, h.max()); x[i, 2] += way * np.maximum(h / 2 - 1e-4, 0) * ss((q[i, 0] + .0120) / .0030)
    w = np.zeros(len(co)); w[inside] = 1.; w *= ss((q[:, 0] + .0105) / .0030) * ss((-q[:, 0] - .0012) / .0014) * ss((q[:, 1] + .0016) / .0014) * (1 - ss((np.abs(q[:, 2] - .0008) - .0030) / .0030)) * (1 - ss((q[:, 1] - .0065) / .0035)); return soften(x, t, w, 500), deep
def snug(X, off=.0016):
    """where a point of the mouth's lining belongs: the cheeks lie close along teeth and gums, and behind the last teeth it narrows to the width of the throat"""
    from scipy.spatial import ConvexHull
    te, gu, to = (np.load(HIS + "/hi_%s.npz" % k)["co"] for k in ("teeth", "gums", "tongue")); a = np.abs(gu[:, 0]); gu = gu[(gu[:, 2] > 1.6455) & (gu[:, 2] < 1.6705) & (a < np.where(gu[:, 2] > 1.6585, .0350, .0325))]; B = np.concatenate([te, gu, to[to[:, 2] > 1.6475]]); ys, zs = np.arange(-.152, -.0549, .001), np.arange(1.6460, 1.67051, .0005); w = np.zeros((len(ys), len(zs)))
    for i, y in enumerate(ys):
        q = np.abs(B[np.abs(B[:, 1] - min(y, -.1000)) < .0012][:, [0, 2]]); q = np.concatenate([q, [(0, 1.640), (0, 1.676)]]); q = q[ConvexHull(q).vertices]; o = np.argsort(q[:, 1]); q = q[o]; e = ConvexHull(q).equations; e = e[e[:, 0] > 1e-6]; w[i] = np.min((-e[:, 2] - e[:, 1] * zs[:, None]) / e[:, 0], axis=1) * (1 - .15 * ss((y + .098) / .009))
    w = nd.gaussian_filter(w, (2.2, 2), mode="nearest") + off; x, y, z = X.T; t = nd.map_coordinates(w, [(y - ys[0]) / .001, (np.clip(z, zs[0], zs[-1]) - zs[0]) / .0005], order=1, mode="nearest") + 1.1 * (np.maximum(z - 1.6710, 0) + np.maximum(1.6460 - z, 0)); k = .0007; a = np.abs(x); r = a - k * np.logaddexp(0, (a - t) / k); o = X.copy(); o[:, 0] = np.sign(x) * (a + (r - a) * ss((y + .1465) / .0105)); return o
def lining(w, t, inn):
    """w: points of the sculpt in the A-pose; inn: numbers of those in the mouth. Returns the changed points"""
    x = to_his(w); q = np.load(MINE + "/head_marks.npz")["slit"] * joints.SCALE + (0, 0, joints.LIFT); S = to_his(own(q[np.argsort(q[:, 0])]))
    for e, sg in ((S[0], -1), (S[-1], 1)): x, h = untangle_(x, t, e, sg, inn); print("  %s corner: the lips ran %.2f mm through each other" % ("left" if sg > 0 else "right", h * 1e3))
    v = snug(x[inn]) - x[inn]; x[inn] += v; print("  lining: %d of %d points moved towards the teeth, at most %.1f mm" % ((np.linalg.norm(v, axis=1) > 1e-4).sum(), len(inn), 1e3 * np.linalg.norm(v, axis=1).max())); return to_mine(x)

def add_shapes(P, PA, PT):
    """p['sh'][name] = movement in the A-pose, p['sht'] the same in the T-pose. v_jaw: share of the jaw's turn.
    The jaw turns as one stiff piece about his own joint; what the lips and cheeks do on top of that is worked out before the reshaping and carried over"""
    h = next(p for p in P if p["name"] == "head"); m = h["mark"] + LIPS_; q = dict(h, x=wide(m), n=h["n"]); o, w, K = face_shapes(q); h["v_ring"], h["v_jaw"] = K.ring, w; h["sh"] = {}
    for k, v in o.items():
        r_ = ROUND_ if k == "Mouth_Round" else 1; own_ = v - (jaw(q["x"], TURN[k] * w) - q["x"]); d = (narrow(q["x"] + own_ * r_) - m) * SIZE_ + (JW.jaw(h["x"], TURN[k] * w) - h["x"]) * r_; d[np.linalg.norm(d, axis=1) < 2e-6] = 0; h["sh"][k] = d          # "oo" all the way to the end stands off like a tube; a voice never needs that
    for p in P:
        if "up" in p: p["sh"] = {k: (JW.jaw(p["x"], TURN[k]) - p["x"]) * (ROUND_ if k == "Mouth_Round" else 1) if p["up"] < 0 else np.zeros_like(p["x"]) for k in SHAPES}
        if "sh" in p: M = blend(p["W"], PA, PT)[0]; p["sht"] = {k: np.linalg.solve(M, v[..., None])[..., 0] for k, v in p["sh"].items()}
    return K
