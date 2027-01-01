"""White business shirt under the jacket: trunk without sleeves, spread collar on a stand with the top button open, two loose cuffs. Worn for two days; only the V between the lapels, the collar and the cuffs are really seen.
python shirt.py [cut] [wear] [fine] [collar] [parts]   one step after the other; without a name: all. The state between two steps lies in cache/shirt_state_*.pkl.
--coarse (collar and parts on the coarse cloth) writes cache/shirt_a.npz, the collider for the jacket. Result: cache/shirt.npz = the format of tailor.Drape.save + stand, cache/final/shirt_buttons.npz. tie.py comes after it: it lies on this shirt.
Pieces: front_l, front_r (one pattern coordinate system: u = 0 is the middle of the placket, front_r lies at u < 0; they meet at u = -PL, the edge of the placket strip, which stands 1.8 mm proud), back, yoke (u = 0 middle back, v goes on from the back),
lip (the turned-in edge of the placket), stand (its side towards the neck) and collar (the outer side of the fall): one strip, v = 0 neck seam, fold at v = HS, -u runs from his left front end round the neck to the right one; stand_out and collar_in: the other side of the same strip, +u;
cuff_l/r (v = 0 is the lower edge, the sleeve begins at v = CH; u = 0 opposite the button, which sits at the end with the greater |u|, on the side of the little finger), cuff_in_l/r the inside, sleeve_l/r the end of the sleeve. mid|piece: middle of the placket. button_*: places (piece name, u, v), hole_*: the buttonhole of the open collar.
The cloth is made to measure: wrapped round his skin once, its rest shape taken from there, then a little extra cut in where folds are wanted (ease()); limits() keeps it within 5 mm of him wherever the jacket covers it."""
import os, pickle, subprocess, sys
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
os.environ.setdefault("OMP_NUM_THREADS", "1")          # with other jobs on every core two threads wait for each other: 30 times slower than one
import tailor; tailor.THREADS = 1
from tailor import *
import stance
from scipy.spatial import ConvexHull

COTTON = dict(rho=.13, ku=2200, kv=2200, ks=90, B=1.3e-5); BACKING = dict(COTTON, rho=.25, B=5e-5); COLL = dict(rho=.34, ku=4000, kv=4000, ks=400, B=1.6e-4); CUFF = dict(rho=.16, ku=2600, kv=2600, ks=120, B=2.0e-5)
ZB = 1.315                                                       # height of the chest line (bottom of the armhole) on him
VA, LF, LB = .316, .636, .624                                    # the same line on the pattern; neck point in front and behind
NK, TIP, TIPB = .081, (.196, .588), (.196, .590)                  # half neck, shoulder tip
PL, NDROP, OPEN_V, CUTB, BDROP = .016, .092, .052, .012, .034    # half placket, front neck drop, how far the top is unbuttoned, how far the open edges are cut back, back neck drop
YK = .085                                                        # yoke depth
TUCK = .040                                                      # what hangs inside the trousers
HS, HB, HP = .035, .046, .073                                    # collar: stand, fall behind, length of the points
CH, CL = .065, .110                                              # cuff height, and with the piece of sleeve above it
BOX = dict(h=.0055, rc=.0048, band=.042, lo=[-.27, -.26, .96], hi=[.27, .18, 1.62])
TRY = os.environ.get("SUIT_SCRATCH", HERE + "/cache/steps") + "/shirt/"; STATE = HERE + "/cache/shirt_state_%s.pkl"
m = lambda p: p[::-1] * (-1, 1)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def soft(p, it=4):
    p = p.copy()
    for _ in range(it): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return p
def keep(path, **kw): kw["g"].place = {}; pickle.dump(kw, open(path, "wb"))
def back(path): return pickle.load(open(path, "rb"))

# ---------------------------------------------------------------- where things are on him
def body_ring(man, x, p, n, k=241):
    """hull of the trunk cut by a plane: points from the middle of the front round his left side to the middle of the back, parameter 0..1 to the side (y = 0), 1..2 to the back"""
    arm = man.W[:, [i for i, q in enumerate(NAMES) if "Arm" in q or "Hand" in q]].sum(1) < .5; n = np.array(n, float) / np.linalg.norm(n); t = man.t[arm[man.t].all(1)]; d = (x - p) @ n; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); a, b = d[e[:, 0]], d[e[:, 1]]; c = a * b < 0
    q = x[e[c, 0]] + (x[e[c, 1]] - x[e[c, 0]]) * (a[c] / (a[c] - b[c]))[:, None]; q = np.concatenate([q, q * (-1, 1, 1)]); q = q[ConvexHull(q[:, :2]).vertices]; q = q[np.argsort(np.arctan2(q[:, 0], -(q[:, 1] + .04)))]; q = q[q[:, 0] >= -1e-6]; q = np.concatenate([[q[0] * (0, 1, 1)], q[q[:, 0] > 1e-4], [q[-1] * (0, 1, 1)]]); l = arclen(q); i = np.interp(0, q[:, 1], l)
    s = np.r_[np.linspace(0, i, k // 2 + 1), np.linspace(i, l[-1], k // 2 + 1)[1:]]; return np.stack([np.interp(s, l, q[:, j]) for j in range(3)], 1), i, l[-1] - i
class Trunk:
    """his trunk in the A-pose as tables: at(f, z) and belt(f, depth) with f from -2 (middle back, his right side) over 0 (middle front) to 2; over(x, s, front): slices from the chest line up to the shoulder"""
    X = np.arange(0, .2101, .01); S = np.arange(0, .3001, .01)
    def __init__(self, man):
        x = man.at(pose()); self.Z = np.arange(.97, 1.421, .01); r = [body_ring(man, x, np.array([0, 0, z]), (0, 0, 1)) for z in self.Z]; self.R = np.stack([q[0] for q in r]); self.R[:, :, :2] = self._soft(self.R[:, :, :2]); self.a = np.array([q[1:] for q in r])
        n = np.cross((1, 0, 0), (0, .245, .020)); self.D = np.arange(0, .0601, .005); r = [body_ring(man, x, np.array([0, -.162, 1.035 - d]), n) for d in self.D]; self.Q = np.stack([q[0] for q in r]); self.q = np.array([q[1:] for q in r]); B = kit.BVH(x, man.t[(man.W[:, [IX["Head"]]].sum(1) < .35)[man.t].all(1)]); self.C = {}; self.top = {}          # without the head, or the slices would climb his jaw
        for fr in (1, 0):
            T, L_ = [], []
            for X in self.X:
                th = np.linspace(0, np.pi * .85, 120); d = np.c_[0 * th, -np.cos(th) * (1 if fr else -1), np.sin(th)]; o = np.array([X, 0, ZB]) + d * .45; f, _, s = B.rays(o, -d, 0, .45); p = (o - d * s[:, None])[f >= 0]; l = arclen(p); j = np.nonzero(p[:, 1] > .010 if fr else p[:, 1] < .010)[0]; L_.append(l[j[0]] if len(j) else l[-1]); T.append(np.stack([np.interp(self.S, l, p[:, k]) for k in range(3)], 1))
            self.C[fr] = np.stack(T); self.top[fr] = np.where(self.X < .10, np.array(L_)[10], L_)
    def _soft(self, r):
        for _ in range(3): r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
        return r
    def _grid(self, T, i, j): i, j = np.clip(i, 0, T.shape[0] - 1.001), np.clip(j, 0, T.shape[1] - 1.001); a, b = i.astype(int), j.astype(int); u, v = (i - a)[:, None], (j - b)[:, None]; return (T[a, b] * (1 - v) + T[a, b + 1] * v) * (1 - u) + (T[a + 1, b] * (1 - v) + T[a + 1, b + 1] * v) * u
    def _look(self, T, ax, f, s): return self._grid(T, (np.broadcast_to(np.asarray(s, float), len(f)) - ax[0]) / (ax[1] - ax[0]), np.abs(f) * 120) * np.c_[np.where(f < 0, -1, 1), np.ones((len(f), 2))]
    def at(self, f, z): return self._look(self.R, self.Z, f, z)
    def belt(self, f, d): return self._look(self.Q, self.D, f, d)
    def over(self, x, s, fr): return self._grid(self.C[fr], np.abs(x) / .01, s / .01) * np.c_[np.where(x < 0, -1, 1), np.ones((len(x), 2))]
    def width(self, z, fr): return np.interp(z, self.Z, self.a[:, 0 if fr else 1])
    def path(self, f): zb = self.belt(np.array([f]), 0.)[0, 2]; z = np.linspace(zb, ZB, 60); return z, arclen(self.at(np.full(60, float(f)), z))          # the way down his skin from the chest line to the belt line
class Bind:
    """points that move with the skin underneath them: nearest spot plus a distance"""
    def __init__(self, man, P, x, gap=None): y = man.at(P); t, b, _ = kit.BVH(y, man.t).closest(x); self.t, self.b, self.man = man.t[t], b, man; q, n = self._at(P); self.d = ((x - q) * n).sum(1) if gap is None else np.broadcast_to(np.asarray(gap, float), len(x)).copy(); self.off = None if gap is not None else x - (q + n * self.d[:, None])
    def _at(self, P): y = self.man.at(P); n = kit.vertex_normals(y, self.man.t); q = np.einsum("nk,nkc->nc", self.b, y[self.t]); n = np.einsum("nk,nkc->nc", self.b, n[self.t]); return q, unit(n)
    def __call__(self, P): q, n = self._at(P); return q + n * self.d[:, None] + (0 if self.off is None else self.off)

# ---------------------------------------------------------------- pattern
class Cut:
    """the numbers of the pattern that come from his body"""
    def __init__(self, T):
        self.T = T; z = np.linspace(.99, ZB, 40); pth = T.path(1.)[1][-1]; self.v = np.linspace(VA - pth - .006, VA, 40); self.wf, self.wb = ((np.array([T.width(a, k) for a in z]) + (.003 if k else .002)) for k in (1, 0)); self.hf, self.hb = self._belt(1), self._belt(0); s = (self.hf[-1, 1] + self.hb[-1, 1]) / 2
        for c in (self.hf, self.hb): c[:, 1] += (s - c[-1, 1]) * (c[:, 0] / c[-1, 0]) ** 2
        self.side = s
    def _belt(self, fr): f = np.linspace(0, 1, 13) if fr else np.linspace(2, 1, 13); v = np.array([VA - self.T.path(q)[1][-1] - .006 for q in f]); return np.c_[np.linspace(0, (self.wf if fr else self.wb)[0], 13), v]
    def w(self, v, fr): return np.interp(v, self.v, self.wf if fr else self.wb)
    def pieces(self, h):
        s = self.side; sd = lambda fr: np.array([[self.w(v, fr), v] for v in np.linspace(s - TUCK, VA, 30)]); low = lambda c: c - (0, TUCK); arm = lambda w, x, tip: spline((w, VA), (w - .034, VA + .009), (x + .030, VA + .038), (x + .004, VA + .088), (x, VA + .145), (x + .005, VA + .215), tip); tc = LF - NDROP; vo = tc - OPEN_V; hf, hb = low(self.hf), low(self.hb); mid = hf[0, 1]
        nf = spline((NK, LF), (NK - .006, LF - .040), (.046, LF - .078), (CUTB, tc)); sh = line(TIP, (NK, LF)); shb = line(TIPB, (NK, LB)); af, ab = arm(self.wf[-1], .172, TIP), arm(self.wb[-1], .182, TIPB); hm = np.concatenate([[(-PL, mid), (0, mid)], hf[1:]])
        F = Piece("front_l", [("hem", hm), ("side", sd(1)), ("arm", af), ("sh", sh), ("neck", nf), ("cf_open", spline((CUTB, tc), (.002, vo + .022), (-PL, vo))), ("cf", line((-PL, vo), (-PL, mid)))], COTTON)
        hr = np.concatenate([[(PL, np.interp(PL, *hf.T))], hf[hf[:, 0] > PL + .006]]); nr = spline((NK, LF), (NK - .006, LF - .040), (.048, LF - .078), (CUTB + .006, tc)); R = Piece("q", [("hem", hr), ("side", sd(1)), ("arm", af), ("sh", sh), ("neck", nr), ("cf_open", spline((CUTB + .006, tc), (PL - .001, vo + .022), (PL, vo))), ("cf", line((PL, vo), hr[0]))], COTTON).mirror("front_r")
        hh = np.concatenate([m(hb)[:-1], hb]); vy = LB - YK; i = np.searchsorted(ab[:, 1], vy); xy = np.interp(vy, ab[:, 1], ab[:, 0]); a1, a2 = np.concatenate([ab[:i], [(xy, vy)]]), np.concatenate([[(xy, vy)], ab[i:]]); cut = line((xy, vy), (-xy, vy)); nb = spline((NK, LB), (.058, LB - .024), (0, LB - BDROP), (-.058, LB - .024), (-NK, LB)); sb = sd(0)
        B = Piece("back", [("hem", hh), ("side_r", sb), ("arm_r", a1), ("top", cut), ("arm_l", m(a1)), ("side_l", m(sb))], COTTON); Y = Piece("yoke", [("low", cut[::-1]), ("arm_r", a2), ("sh_r", shb), ("neck", nb), ("sh_l", m(shb)), ("arm_l", m(a2))], BACKING)          # seen from outside: +u is his right
        B.h = Y.h = h * 1.3; return F, R, B, Y
    def fraction(self, n, u, v):
        """place round the trunk of a pattern point: -2..2. The back piece is seen from outside: +u is his right"""
        b = n in ("back", "yoke"); q = np.clip(np.abs(u) / self.w(v, not b), 0, 1); s = np.where(u < 0, -1, 1); return -s * (2 - q) if b else s * q
    def belt_at(self, n, u): return np.interp(np.abs(u), *(self.hb if n == "back" else self.hf).T)
    def armhole(self, g):
        """points of both armholes and their places: straight from the pattern, one even line from the side seam in front over the shoulder to the side seam behind"""
        I, X = [], []
        for sd, k in (("l", 1), ("r", -1)): e = [g.eid(n, q)[::k] for n, q in (("front_" + sd, "arm"), ("yoke", "arm_" + sd), ("back", "arm_" + sd))]; x = np.concatenate([self.place(n)(g.uv[i]) for n, i in zip(("front_" + sd, "yoke", "back"), e)]); I.append(np.concatenate(e)); X.append(soft(x, 14))
        return np.concatenate(I), np.concatenate(X)
    def height(self, n, u, v):
        """height on him of a pattern point of the fronts, roughly"""
        vb = self.belt_at(n, u); return np.where(v < VA, 1.035 + (ZB - 1.035) * (v - vb) / (VA - vb), ZB + .93 * (v - VA))
    def place(self, n, off=.004):
        fr = n.startswith("front"); T = self.T; XF = np.arange(-2, 2.001, .05); PT = [T.path(abs(f)) for f in XF]
        def go(q):
            u, v = q.T; f = self.fraction(n, u, v); x = u if fr else -u; out = np.zeros((len(q), 3)); i = np.zeros(len(q), bool) if n == "yoke" else v <= self.belt_at(n, u); vb = self.belt_at(n, u) if n != "yoke" else np.full(len(u), 0.); out[i] = T.belt(f[i], (vb - v)[i]); j = ~i & (v < VA); r = np.clip((v - vb) / (VA - vb), 0, 1); k = np.clip(np.round((f + 2) / .05).astype(int), 0, len(XF) - 1); z = np.array([np.interp(a * PT[b][1][-1], PT[b][1], PT[b][0]) for a, b in zip(r, k)]); out[j] = T.at(f, z)[j]
            o = v >= VA; e = T.at(f, np.full(len(f), ZB)); L_, tip = (LF, TIP) if fr else (LB, TIPB); vt = np.interp(np.abs(u), [NK, tip[0]], [L_, tip[1]]); a = np.clip((v - VA) / (vt - VA), 0, 1); x3 = e[:, 0] * (1 - a) + x * a; s = (v - VA) * np.where(np.abs(x3) < NK, 1, np.interp(np.abs(x3), T.X, T.top[fr]) / (vt - VA)); p = T.over(x3, s, fr); c = ss(a / .35)[:, None]; e[:, 2] = ZB + s; out[o] = (e * (1 - c) + p * c)[o]; return out
        return go
TC = LF - NDROP          # pattern height of the neck seam in front
BUTTONS = [TC - .056 - .088 * k for k in range(6)]          # on the placket, all done up; the collar has one more, which is open
def make(h, C):
    g = Garment(h)
    for p in C.pieces(h): g.add(p, C.place(p.name))
    g.sew("front_l.cf", "front_r.cf"); g.sew("back.top", "yoke.low"); g.stiffen("front_l.cf", 4, .030); g.stiffen("front_r.cf", 2, .010); g.stiffen("front_l.cf_open", 5, .030); g.stiffen("front_r.cf_open", 5, .030)
    for s in "lr": g.sew("front_%s.side" % s, "back.side_" + s); g.sew("front_%s.sh" % s, "yoke.sh_" + s); g.stiffen("front_%s.sh" % s, 3, .010); g.pucker("front_%s.sh" % s, .985, .010); g.stiffen("front_%s.neck" % s, 5, .012)
    return g.build()

# ---------------------------------------------------------------- made to measure
def measured(g, x, it=12):
    """how the cloth lies now against how it was cut: one stretch matrix per triangle, smoothed inside each piece"""
    import scipy.sparse as sp
    d = x[g.wid[g.tri]]; E = np.stack([d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]], 2); F = E @ np.linalg.inv(g.e); C = np.einsum("nki,nkj->nij", F, F); w, V = np.linalg.eigh(C); U = np.einsum("nik,nk,njk->nij", V, np.sqrt(np.maximum(w, 1e-8)), V); m_ = len(g.tri); n = len(g.uv); A = sp.csr_matrix((np.ones(3 * m_), (np.repeat(np.arange(m_), 3), g.tri.ravel())), (m_, n)); D = sp.diags(1 / np.maximum(np.asarray(A.sum(0)).ravel(), 1)); U = U.reshape(m_, 4)
    for _ in range(it): U = .5 * U + .5 * (A @ (D @ (A.T @ U))) / 3
    return U.reshape(m_, 2, 2)
def refit(g, U, eu, ev):
    """new rest shape: as measured, plus extra across (eu) and along (ev)"""
    if len(U) < len(g.tri): U = np.tile(U, (len(g.tri) // len(U), 1, 1))
    e = U @ g.e; e[:, 0] *= (1 + eu)[:, None]; e[:, 1] *= (1 + ev)[:, None]; g.e = e; g.area = .5 * np.abs(np.linalg.det(e)); g.dminv = np.linalg.inv(e).reshape(-1, 4); return g
def vee(z): return np.clip(.125 * (z - 1.11) / .39, 0, .135)          # half width of the V between the lapels at a height, with a margin
def tie_mid(z): return np.interp(z, [1.03, 1.30, 1.46, 1.52], [-.003, -.006, -.012, -.012])
def ease(g, C):
    """extra cloth: in the V, most of it beside the tie; short of cloth at the buttons, so lines pull towards them"""
    c = g.uv[g.tri].mean(1); tp = g.pid[g.tri[:, 0]]; eu, ev = np.full(len(c), .006), np.full(len(c), .006)
    for n in ("front_l", "front_r"):
        i = tp == g.names.index(n); u, v = c[i].T; z = C.height(n, u, v); k = ss((vee(z) + .012 - np.abs(u)) / .03); a = np.abs(u - tie_mid(z)); eu[i] += k * (.022 + .050 * np.exp(-((a - .052) / .022) ** 2) * ss((1.50 - z) / .08)); ev[i] += k * .030 + .012 * ss((1.20 - z) / .05)
        for b in BUTTONS: eu[i] -= .060 * np.exp(-(((np.abs(u) - .004) / .030) ** 2 + ((v - b) / .011) ** 2)) * (k > 0)
    return eu, ev
def limits(g, C):
    """how far off his skin the cloth may stand: 4.6 mm, in the V 10, flat again under the tie"""
    o = np.full(len(g.uv), .0046)
    for n in ("front_l", "front_r"): i = g.pid == g.names.index(n); u, v = g.uv[i].T; z = C.height(n, u, v); a = np.abs(u - tie_mid(z)); w = np.interp(z, [1.03, 1.13, 1.45, 1.50, 1.53], [.040, .040, .018, .018, .010]); o[i] = .0046 + .0062 * ss((vee(z) - np.abs(u)) / .022) * ss((a - w + .004) / .014)
    l = np.full(g.nw, 9.); np.minimum.at(l, g.wid, o); return l

# ---------------------------------------------------------------- simulation
def plugs(P):
    """small balls turned inside out along the bones of shoulders and arms: where the box of a distance field cuts through him, his inside would read as air and let the cloth in"""
    g = (1 + 5 ** .5) / 2; b = unit(np.array([(0, i, j * g) for i in (-1, 1) for j in (-1, 1)] + [(i, j * g, 0) for i in (-1, 1) for j in (-1, 1)] + [(j * g, 0, i) for i in (-1, 1) for j in (-1, 1)], float)); t = ConvexHull(b).simplices; c = b[t]; f = np.einsum("ij,ij->i", c[:, 0], np.cross(c[:, 1], c[:, 2])) > 0; t[f] = t[f][:, ::-1]; b = b * .013; X, T = [], []
    for s in ("Left", "Right"):
        h = [P.heads["mixamorig:" + s + k] for k in ("Shoulder", "Arm", "ForeArm", "Hand")]; l = arclen(np.array(h)); c = np.array([np.interp(np.arange(.10, l[-1] - .03, .020), l, np.array(h)[:, k]) for k in range(3)]).T
        for q in c: T.append(t + 12 * len(X)); X.append(q + b)
    return np.concatenate(X), np.concatenate(T).astype(np.int32)
class Dress(Wear):
    """Wear, with points that hang on his skin: still = (points, Bind) never simulated, held = (points, Bind, strength); limit = how far every point may stand off him"""
    still = held = limit = None
    def field(self, P): y, t = self.man.at(P), self.man.t; b, bt = plugs(P); return kit.SDF(np.concatenate([y, b]), np.concatenate([t, bt + len(y)]), **self.kw)
    def fix(self, P):
        if self.still is not None: self.d.x[self.still[0]] = self.still[1](P); self.d.w[self.still[0]] = 0
        return self
    def pins(self):
        if self.held is None: return {}
        i, B, k = self.held; t = B(self.P); return dict(pins=i, a=t, b=t, k=np.broadcast_to(np.asarray(k, float), len(i)).copy())
    def to(self, turns, steps, frames, **kw):
        keys = set(turns) | set(self.turn); a0 = {k: self.turn.get(k, (turns.get(k, (None, 0))[0], 0)) for k in keys}; a1 = {k: turns.get(k, (a0[k][0], 0)) for k in keys}; t = time.time()
        for s in range(1, steps + 1):
            f = s / steps; P1 = pose(**{k: rot(a0[k][0] if a0[k][1] else a1[k][0], a0[k][1] * (1 - f) + a1[k][1] * f) for k in keys}); self.d.x[:] = self.man.carry(self.d.x, self.W, self.P, P1); self.d.v[:] = 0; self.P = P1; self.sdf = self.field(P1); self.d.clear(self.sdf, .0012, 12); self.fix(P1); self.d.run(frames, self.sdf, **self.pins(), **kw)
        self.turn = {k: v for k, v in a1.items() if v[1]}; self.d.t = time.time() - t; self.skin = None; return self
    skin = None
    def press(self, most=.006):
        if self.skin is None: y = self.man.at(self.P); a = self.man.W[:, [i for i, q in enumerate(NAMES) if "ForeArm" in q or "Hand" in q]].sum(1) < .5; t = self.man.t[a[self.man.t].all(1)]; self.skin = (y, t, kit.BVH(y, t))
        y, t, B = self.skin; i = np.nonzero(self.d.w > 0)[0]; x = self.d.x[i]; k, b, d = B.closest(x); c = np.einsum("nk,nkc->nc", b, y[t[k]]); self.d.x[i] = x + (c - x) * (np.clip(d - self.limit[i], 0, most) / np.maximum(d, 1e-6))[:, None]
    def settle(self, turns, frames, **kw):
        for _ in range(turns): self.press(); self.d.run(frames, self.sdf, **self.pins(), **kw)
        self.press(); return self
    def stand(self, steps, frames, **kw):
        T = stance.turns(fingers=False)
        for s in range(1, steps + 1): self.to({k: (a, d * s / steps) for k, (a, d) in T.items()}, 1, frames, **kw); self.press()
        return self
KW = dict(damping=4, thickness=.0022, friction=.4, max_push=.002)
NS = ([15., 36, 62, 92], [1.531, 1.543, 1.5625, 1.580]); OVAL = (.083, -.0765, .0465)          # the neck seam: height against the angle round the neck from the middle of the front; seen from above an oval, half width, front and back y
def neck_seam(man):
    """the seam between shirt and collar on him, A-pose: an even run of points from his left front end round the back to the right one, about 4 mm off the skin. In front its height is given; at the sides and behind it lies where the oval meets his neck"""
    y = man.at(pose()); B = kit.BVH(y, man.t); p = np.linspace(15, 180, 90); a = np.radians(p); d = np.c_[np.sin(a), -np.cos(a), 0 * a]; A, yf, yb = OVAL; yc, b = (yf + yb) / 2, (yb - yf) / 2; r = A * b / np.hypot(b * d[:, 0], A * d[:, 1]); gap = np.interp(p, [15, 60, 110, 180], [.0045, .0042, .0064, .0054])
    def skin(z): o = np.c_[0 * z, 0 * z + yc, z]; return .2 - B.rays(o + d * .2, -d, 0, .2)[2] + gap
    lo, hi = np.full(90, 1.555), np.full(90, 1.605)
    for _ in range(16): m_ = (lo + hi) / 2; g = skin(m_) > r; lo, hi = np.where(g, m_, lo), np.where(g, hi, m_)
    z = CubicSpline(*NS)(np.minimum(p, 92)); w = ss((p - 62) / 30); z = soft(z * (1 - w) + np.minimum(m_, 1.5850) * w, 25); R = soft(skin(z), 12); q = np.c_[0 * z, 0 * z + yc, z] + d * R[:, None]; e = q[-2::-1] * (-1, 1, 1); e[:, 2] -= .002 * ss((60 - p[-2::-1]) / 40); return soft(resample(np.concatenate([q, e]), 180), 6)
def neck_ids(g):
    """welded points of the neck edges from the left front end round to the right, and where each sits along the seam (0..1)"""
    I, S = [], []; cuts = (0, .30, .70, 1.)
    for k, n in enumerate(("front_l", "yoke", "front_r")): e = g.eid(n, "neck")[::-1]; l = arclen(g.uv[e]); I.append(g.wid[e]); S.append(cuts[k] + (cuts[k + 1] - cuts[k]) * l / l[-1])
    return np.concatenate(I), np.concatenate(S)
def along(N, s): l = arclen(N); return np.stack([np.interp(np.asarray(s) * l[-1], l, N[:, k]) for k in range(3)], 1)
def hooks(g, C, man, N):
    """points of the shirt that do not move on him: what is tucked in, the armholes, the neck seam (still); the edges of the open front (held)"""
    I, X, G = [], [], []
    for i, n in enumerate(("front_l", "front_r", "back")): k = np.nonzero(g.pid == g.names.index(n))[0]; d = C.belt_at(n, g.uv[k, 0]) - g.uv[k, 1]; k, d = k[d > -.001], d[d > -.001]; I.append(g.wid[k]); X.append(C.T.belt(C.fraction(n, *g.uv[k].T), np.maximum(d, 0))); G.append(np.full(len(k), .0026))
    a, x = C.armhole(g); I.append(g.wid[a]); X.append(x); G.append(np.full(len(a), .0032)); i, j, r = np.unique(np.concatenate(I), return_index=True, return_inverse=True); X = np.concatenate(X); B1 = Bind(man, pose(), np.stack([np.bincount(r.ravel(), X[:, k]) for k in range(3)], 1) / np.bincount(r.ravel())[:, None], np.concatenate(G)[j])
    k, s = neck_ids(g); k, q = np.unique(k, return_index=True); B2 = Bind(man, pose(), along(N, s[q])); new = ~np.isin(i, k); B1.t, B1.b, B1.d = B1.t[new], B1.b[new], B1.d[new]; both = (np.r_[i[new], k], lambda P: np.concatenate([B1(P), B2(P)]))
    O, Y = [], []
    for n, sd in (("front_l", 1), ("front_r", -1)): e = g.eid(n, "cf_open"); v = g.uv[e, 1]; f = np.clip((v - (TC - OPEN_V)) / OPEN_V, 0, 1); O.append(g.wid[e]); z = N[0, 2] - (1 - f) * OPEN_V * .95; Y.append(np.c_[(.0195 * f ** .8 - (PL * (1 - f) if sd > 0 else -PL * (1 - f))) * sd if sd > 0 else -(.0195 * f ** .8 + PL * (1 - f)), np.full(len(e), -.4), z])
    O, j = np.unique(np.concatenate(O), return_index=True); Y = np.concatenate(Y)[j]; new = ~np.isin(O, both[0]); O, Y = O[new], Y[new]; y = man.at(pose()); _, _, s = kit.BVH(y, man.t).rays(Y, np.tile([0, 1., 0], (len(Y), 1)), 0, 1.); Y[:, 1] += s; return both, (O, Bind(man, pose(), Y, .0038), 60.)
def dress(d, man, P, C, g, N, wrap=None, k=5.):
    """wrap: the cloth as first wrapped round him; where the jacket covers it soft springs hold it there, or its slack would slide down and lie on the belt as a roll"""
    wr = Dress(d, man, P, BOX); wr.still, wr.held = hooks(g, C, man, N); wr.limit = limits(g, C)
    if wrap is not None: i = np.setdiff1d(np.nonzero(wr.limit < .0049)[0], np.r_[wr.still[0], wr.held[0]]); O, B, ko = wr.held; B2 = Bind(man, pose(), wrap[i], .0030); wr.held = (np.r_[O, i], lambda P: np.concatenate([B(P), B2(P)]), np.r_[np.full(len(O), ko), np.full(len(i), k)])
    return wr
# ---------------------------------------------------------------- collar: one strip, stand and fall, and the band of the tie that lies between the two
TAB = .011          # the stand reaches so far in front of the fall (buttonhole and button sit there)
KNOT = np.array([(-.012, 1.499), (-.0105, 1.453)])          # the tie's knot, upper and lower end: to the side, height
def knot_frame(man, P):
    """where the knot sits on his skin in any pose: upper end, and the directions across, down, outwards"""
    y = man.at(pose()); q = np.array([(x, -.4, z) for x, z in KNOT]); q[:, 1] += kit.BVH(y, man.t).rays(q, np.tile([0, 1., 0], (2, 1)), 0, 1.)[2]; a, b = Bind(man, pose(), q)(P); d = unit(b - a); x = unit(np.cross((0, -1., 0), d)); x = x * np.sign(x[0]); n = np.cross(x, d); return a, x, d, n * -np.sign(n[1]), np.linalg.norm(b - a)
RF = .0030                                 # radius of the fold: room for the band
class Ring:
    """the neck seam with its directions: along, outwards, up, and how far the stand leans out so that its upper edge keeps its distance from the neck"""
    def __init__(self, man, P, N, lean=None):
        self.N, self.L = N, arclen(N)[-1]; self.l = arclen(N); n = len(N); t = unit(np.gradient(soft(N, 10), axis=0)); o = N - (0, -.006, 0); o[:, 2] = 0; o -= t * (o * t).sum(1, keepdims=True); self.t, self.o = t, unit(o); up = np.cross(t, self.o); self.up = up * np.sign(up[:, 2:3]); y = man.at(P); B = kit.BVH(y, man.t); f = np.linspace(0, 1, n); a, b = np.full(n, -.50), np.full(n, .75); c0 = P.heads["mixamorig:Neck"] - np.array([0, .004, 1.541]); yf, yb, ax = -.0925, .0375, .0805          # the upper edge is an oval round the neck: it touches him nowhere, in front it has come open
        for _ in range(18): m_ = (a + b) / 2; q = N + HS * (self.o * m_[:, None] + self.up * np.sqrt(1 - m_ ** 2)[:, None]) - c0; g = (q[:, 0] / ax) ** 2 + ((q[:, 1] - (yf + yb) / 2) / ((yb - yf) / 2)) ** 2 > 1; b, a = np.where(g, m_, b), np.where(g, a, m_)
        k, w, d = B.closest(q + c0); print("    stand off the neck mm", (d * 1e3)[::20].round(1), "lean", m_[::20].round(2))
        self.lean = soft(m_, 40) + .05 * noise3(np.c_[f * 7, 0 * f, 0 * f], 3)
    def at(self, u, A): return np.stack([np.interp(u, self.l, A[:, k]) for k in range(3)], 1)
    def put(self, uv, ang=(1, 12, 17, 12, 1)):
        """flat strip -> standing on the seam, folded over at HS, falling outwards"""
        u = np.clip(uv[:, 0], 0, self.L); v = uv[:, 1]; b = self.at(u, self.N) + self.at(u, self.t) * (uv[:, 0] - u)[:, None]; o, up = unit(self.at(u, self.o)), unit(self.at(u, self.up)); f = u / self.L; ln = np.interp(u, self.l, self.lean); a = np.radians(np.interp(f, [0, .2, .5, .8, 1], ang)); arc = np.pi - a; w = np.clip((v - HS) / (RF * arc), 0, 1); th = w * arc; d = np.maximum(v - HS - RF * arc, 0); q = np.minimum(v, HS); k = np.sqrt(1 - ln ** 2); D, E = o * ln[:, None] + up * k[:, None], o * k[:, None] - up * ln[:, None]          # along the stand and square to it
        return b + D * q[:, None] + E * (RF * (1 - np.cos(th)))[:, None] + D * (RF * np.sin(th))[:, None] + (o * np.sin(a)[:, None] - up * np.cos(a)[:, None]) * d[:, None]
def strip(Ln, h):
    """collar pattern: u from his left front end round the neck to the right one, v up. Points 73 mm long, 46 mm behind, a little less over the shoulders, where they rise against it"""
    f = lambda u: np.interp(u, [0, .05, .10, .16, .30, .5], [HP, .063, .0505, .0445, .0458, HB]); u = np.linspace(TAB - .003, Ln / 2, 40); top = np.c_[u, HS + soft(f(u - TAB), 12)]; top = np.concatenate([top, (top * (-1, 1) + (Ln, 0))[-2::-1]])[::-1]
    end = spline((0, 0), (-.0004, .018), (.0016, .027), (.0062, HS - .001), (TAB, HS + .002), n=24); fr = np.concatenate([end, spline((TAB, HS + .002), (TAB - .0012, HS + .035), tuple(top[-1]), n=20)[1:]]); right = fr * (-1, 1) + (Ln, 0); LINES["strip"] = [np.c_[np.linspace(.008, Ln - .008, int(Ln / h)), np.full(int(Ln / h), HS + j)] for j in (0, .0045)]
    g = Garment(h); p = Piece("strip", [("neck", line((0, 0), (Ln, 0))), ("end_r", right), ("fall", top), ("end_l", fr[::-1])], COLL); return g, p
def to_shape(g, x):
    """rest shape = the shape it has now, seen in pattern directions"""
    d = x[g.wid[g.tri]]; E = np.stack([d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]], 2); F = E @ np.linalg.inv(g.e); w, V = np.linalg.eigh(np.einsum("nki,nkj->nij", F, F)); U = np.einsum("nik,nk,njk->nij", V, np.sqrt(np.maximum(w, 1e-8)), V); return refit(g, U, np.zeros(len(U)), np.zeros(len(U)))
def band_piece(h, Lb):
    w = lambda u: np.interp(np.minimum(u, Lb - u), [0, .02, .05, .10], [.0070, .0090, .0130, .0128]); u = np.linspace(0, Lb, 60); g = Garment(h); p = Piece("band", [("low", np.c_[u, -w(u)]), ("end_r", line((Lb, -w(Lb)), (Lb, w(Lb)))), ("top", np.c_[u, w(u)][::-1]), ("end_l", line((0, w(0)), (0, -w(0))))], dict(rho=.45, ku=5000, kv=5000, ks=500, B=4e-4)); return g, p
def band_path(R, hit, K, skin):
    """middle line of the tie band and its width direction: in the knot, up under the left point of the collar, round the neck outside the stand, down into the knot. skin(points) -> normals of his skin there"""
    f = lambda s: R.at(np.array(s) * R.L, R.N); st = np.linspace(.17, .83, 50); ln = np.interp(st * R.L, R.l, R.lean); o, up = unit(R.at(st * R.L, R.o)), unit(R.at(st * R.L, R.up)); D = o * ln[:, None] + up * np.sqrt(1 - ln ** 2)[:, None]; E = np.cross(R.at(st * R.L, R.t), D); E *= np.sign((E * o).sum(1, keepdims=True)); mid = f(st) + D * .0178 + E * .0030; x0, z0 = K[0], K[2]
    leg = lambda sd, e: hit(np.array([(x0 + sd * .0045, 0, z0 - .016), (x0 + sd * .0075, 0, z0 - .004), (x0 + sd * .0135, 0, z0 + .008), (.5 * x0 + .5 * sd * (.047 + .004 * sd), 0, z0 + .026), (sd * .050, 0, z0 + .050)])); L_, Q = leg(1, mid[0]), leg(-1, mid[-1]); p = np.concatenate([L_, mid, Q[::-1]]); k = np.r_[np.zeros(len(L_)), ss(np.minimum(np.arange(50), np.arange(50)[::-1]) / 9.), np.zeros(len(Q))]; l0 = arclen(p); p = soft(resample(p, 240), 10); t = unit(np.gradient(p, axis=0)); l = arclen(p) / arclen(p)[-1] * l0[-1]; lay = np.cross(skin(p), t); own = np.stack([np.interp(l, l0[len(L_):-len(Q)], D[:, j]) for j in range(3)], 1); lay *= np.sign((lay * own).sum(1, keepdims=True)); k = np.interp(l, l0, k)[:, None]
    w = unit(own * k + unit(lay) * (1 - k)); return p, t, unit(np.stack([np.convolve(np.pad(w[:, j], 8, "edge"), np.ones(17) / 17, "valid") for j in range(3)], 1))
def sheet_sdf(parts, h=.0036, rc=.0033, lo=(-.20, -.17, 1.43), hi=(.20, .11, 1.64)): o = np.cumsum([0] + [len(x) for x, _ in parts]); return kit.SDF(np.concatenate([x for x, _ in parts]), np.concatenate([t + k for (_, t), k in zip(parts, o)]), h=h, rc=rc, band=.042, lo=lo, hi=hi)
def collar(man, sh, xa, xs, h=.0042):
    """strip and band in both poses, laid onto the finished shirt. sh: triangles of the shirt (welded); returns {strip: (g, a, s), band: (g, a, s)}"""
    out = {}; rest = None; restb = None; N0 = neck_seam(man)
    for z, x, P in ((0, xa, pose()), (1, xs, stance.pose())):
        y = man.at(P); N = soft(Bind(man, pose(), N0)(P), 6); R = Ring(man, P, N)
        if not z: g, p = strip(R.L, h); g.add(p, R.put); g.stiffen("strip.fall", 1.6, .007); g.stiffen("strip.end_l", 1.6, .007); g.stiffen("strip.end_r", 1.6, .007); g.build(); LINES.pop("strip"); to_shape(g, R.put(g.uv))
        q = R.put(g.uv * (1, 1)); up = g.uv[:, 1] < HS + .0005; stand_t = g.tri[up[g.tri].all(1)]; base = [(y, man.t), plugs(P), (x, sh), (q, stand_t)]
        # the band
        B = kit.BVH(np.concatenate([y, x]), np.concatenate([man.t, sh + len(y)])); hit = lambda c: np.array([(px, -.3 + B.rays(np.array([[px, -.3, pz]]), np.array([[0, 1., 0]]), 0, 1.)[2][0] - .0030, pz) for px, _, pz in c]); yn = kit.vertex_normals(y, man.t); YB = kit.BVH(y, man.t); skin = lambda q: (lambda r: unit(np.einsum("nk,nkc->nc", r[1], yn[man.t[r[0]]])))(YB.closest(q)); p, t, side = band_path(R, hit, knot_frame(man, P)[0], skin)
        if not z: Lb = arclen(p)[-1]; gb, pb = band_piece(.0045, Lb); gb.add(pb, lambda uv: np.c_[uv, 0 * uv[:, 0]]); gb.build()
        l = arclen(p); u = gb.uv[:, 0] / Lb * l[-1]; c = np.stack([np.interp(u, l, p[:, k]) for k in range(3)], 1); w = np.stack([np.interp(u, l, side[:, k]) for k in range(3)], 1); tt = np.stack([np.interp(u, l, t[:, k]) for k in range(3)], 1); w = unit(w - tt * (w * tt).sum(1, keepdims=True)); xb = c + w * gb.uv[:, 1:2]; sdf = sheet_sdf(base)
        if not z: to_shape(gb, xb)
        d = Drape(gb, True, xb); restb = .6 * kit.bend_angles(d.B, d.x) if restb is None else restb; d.rest = restb.copy(); d.clear(sdf, .0022, 30); k = np.minimum(gb.uv[:, 0], Lb - gb.uv[:, 0]) < .012; f = gb.uv[:, 0] / Lb; k |= (f > .30) & (f < .70); e = np.nonzero(k)[0]; a = d.x[e].copy(); kw = dict(thickness=.0019, friction=.5, damping=5, max_push=.0012, max_speed=1.); d.run(30, sdf, e, a, a, np.zeros(len(e)), gravity=9.81, **kw); d.report("band", sdf); xb = d.x; tb = gb.tri if (kit.vertex_normals(xb, gb.tri) * (xb - (0, -.006, 0)))[:, :2].sum() > 0 else gb.tri[:, ::-1]
        for _ in range(3): xb = off(xb, tb, (x, sh), .0019, it=3, spread=1); xb = off(xb, tb, (y, man.t), .0062, it=2, spread=1); xb = off(xb, tb, (q, stand_t), .0033, it=3, spread=1)
        out.setdefault("band", [gb]).append(xb)
        # the fall over it
        sdf = sheet_sdf(base + [(xb + kit.vertex_normals(xb, gb.tri) * s * .0014, gb.tri) for s in (1, -1)]); d = Drape(g, True, q); rest = .97 * kit.bend_angles(d.B, d.x) if rest is None else rest; d.rest = rest.copy(); free = ~up
        for _ in range(40):
            dd, n = sdf(d.x, True); i = free & (dd < .0022); d.x[i] += n[i] * np.minimum(.0022 - dd[i], .002)[:, None]
        e = np.nonzero(up)[0]; a = d.x[e].copy(); kw = dict(thickness=.0017, friction=.4, max_push=.0012, damping=5, self_dist=.0026, max_speed=1.); d.run(24, sdf, e, a, a, np.zeros(len(e)), gravity=4, **kw); d.run(36, sdf, e, a, a, np.zeros(len(e)), gravity=9.81, **kw); d.report("collar", sdf); xc = curl(g, d.x); tf = g.tri[:, ::-1]; fall = tf[free[tf].all(1)]
        for _ in range(2): xc = off(xc, fall, (xb, tb), .0024, it=3, move=free, spread=4); xc = off(xc, fall, (x, sh), .0012, it=3, move=free, both=False)
        out.setdefault("strip", [g]).append(xc)
    return out
def curl(g, x, at=.022, turn=62, r=.011):
    """the left collar point has been slept on: its last two centimetres roll upwards, away from the shirt"""
    i = np.array([g.eid("strip", "end_l")[0], g.eid("strip", "end_l")[-1]]); tip = i[np.argmax(g.uv[i, 1])]; q = g.uv - g.uv[tip]; d = unit(np.array([.55, -.83])); s = at - q @ d; n = kit.vertex_normals(x, g.tri); near = np.hypot(*q.T) < .05; f = np.nonzero(near & (s > 0) & (s < .03) & (g.uv[:, 1] > HS + .02))[0]; l = near & (np.abs(s) < .006); ax = x[l]; u = g.uv[l]; A = np.linalg.lstsq(np.c_[u, np.ones(len(u))], ax, rcond=None)[0]; down = unit(-(A[0] * d[0] + A[1] * d[1])); up = unit(n[l].mean(0)); up = up * np.sign(up @ (0, -1, .3)); up = unit(up - down * (up @ down)); th = np.minimum(s[f] / r, np.radians(turn)); rest = s[f] - r * th; x = x.copy(); flat = x[f] - down * s[f][:, None]; x[f] = flat + down * (r * np.sin(th) + rest * np.cos(th))[:, None] + up * (r * (1 - np.cos(th)) + rest * np.sin(th))[:, None]; return x

# ---------------------------------------------------------------- putting it together
class Sheet:
    """finished clothing in both poses: welded points co, stand; pattern points uv with piece numbers"""
    def __init__(self): self.co, self.stand, self.uv, self.pt, self.pid, self.wid, self.names, self.edge = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), np.int32), np.zeros(0, int), np.zeros(0, int), [], {}
    def points(self, a, s): n = len(self.co); self.co, self.stand = np.concatenate([self.co, a]), np.concatenate([self.stand, s]); return np.arange(n, n + len(a))
    def piece(self, name, uv, tri, w, edge={}):
        """a new piece: pattern points, triangles (counter-clockwise seen from outside), the welded point of each"""
        o = len(self.uv); self.uv = np.concatenate([self.uv, uv]); self.pt = np.concatenate([self.pt, tri + o]).astype(np.int32); self.wid = np.concatenate([self.wid, w]); self.pid = np.concatenate([self.pid, np.full(len(uv), len(self.names))]); self.names.append(name); self.edge.update({(name, k): np.asarray(v) + o for k, v in edge.items()}); return o
    def garment(self, g, a, s):
        o, n = len(self.uv), len(self.names); w = self.points(a, s); self.uv = np.concatenate([self.uv, g.uv]); self.pt = np.concatenate([self.pt, g.tri + o]).astype(np.int32); self.wid = np.concatenate([self.wid, w[g.wid]]); self.pid = np.concatenate([self.pid, g.pid + n]); self.names += g.names; self.edge.update({(p, e): g.eid(p, e) + o for p, q in g.P.items() for e in q.eidx}); return self
    def shell(self, out, inn, uv, tri, a, s, t, split=None, edge={}, flip=False):
        """a sheet becomes cloth with two sides and a rounded edge. t: thickness (one number or one per point). flip: the outside is the other side. split: (height v, name outside below it, name inside below it)"""
        t = np.broadcast_to(np.asarray(t, float), len(uv)); B = loop_of(tri); nx, pv = np.roll(B, -1), np.roll(B, 1); rim = np.zeros(len(uv), bool); rim[B] = True; k = np.where(rim, .36, .5) * t; X = []
        for x in (a, s): n = kit.vertex_normals(x, tri); m_ = unit(np.cross(x[nx] - x[pv], n[B])); X.append((x + n * k[:, None], x - n * k[:, None], x[B] + m_ * (.5 * t[B])[:, None]))
        o, i, r = (self.points(X[0][j], X[1][j]) for j in range(3)); d2 = unit(uv[nx] - uv[pv]); ur = uv[B] + np.c_[d2[:, 1], -d2[:, 0]] * (.6 * t[B])[:, None]; n, b = len(uv), len(B); j = np.arange(b); R = np.concatenate([np.c_[B, n + j, n + (j + 1) % b], np.c_[B, n + (j + 1) % b, nx]]); T = np.concatenate([tri, R]); U = np.concatenate([uv, ur]); M = U * (-1, 1)
        for name, W, mirror in ((inn if flip else out, np.r_[o, r], False), (out if flip else inn, np.r_[i, r], True)):
            V, Q = (M, T[:, [0, 2, 1]]) if mirror else (U, T)
            if split is None: self.piece(name, V, Q, W, edge)
            else:
                low = U[T].mean(1)[:, 1] < split[0]
                for nm, f in ((split[1] if name == out else split[2], low), (name, ~low)): u, q = np.unique(Q[f], return_inverse=True); back_ = np.full(len(V), -1); back_[u] = np.arange(len(u)); self.piece(nm, V[u], q.reshape(-1, 3), W[u], {k: back_[v][back_[v] >= 0] for k, v in edge.items() if (back_[v] >= 0).sum() > 1})
        return o, i, r
    def normals(self): t = self.wid[self.pt]; return kit.vertex_normals(self.co, t), kit.vertex_normals(self.stand, t)
    def save(self, path, **kw):
        use = np.unique(self.wid); new = np.full(len(self.co), -1); new[use] = np.arange(len(use)); self.co, self.stand, self.wid = self.co[use], self.stand[use], new[self.wid]; np.savez(path, co=self.co, stand=self.stand, tris=self.wid[self.pt].astype(np.int32), uv=self.uv, ptri=self.pt, pid=self.pid, wid=self.wid, names=np.array(self.names), **{"edge|%s|%s" % k: v for k, v in self.edge.items()}, **kw)
    def at(self, piece, q):
        """places and directions of pattern points in both poses"""
        f = np.nonzero(self.pid[self.pt[:, 0]] == self.names.index(piece))[0]; q = np.asarray(q, float); t, w, _ = kit.BVH(np.c_[self.uv, 0 * self.uv[:, 0]], self.pt[f]).closest(np.c_[q, 0 * q[:, 0]]); i = self.wid[self.pt[f[t]]]; n, k = self.normals(); return [np.einsum("nk,nkc->nc", w, a[i]) for a in (self.co, self.stand, n, k)]
    def join(self, o): n, m_, k = len(self.co), len(self.uv), len(self.names); self.points(o.co, o.stand); self.uv = np.concatenate([self.uv, o.uv]); self.pt, self.pid, self.wid = np.concatenate([self.pt, o.pt + m_]).astype(np.int32), np.concatenate([self.pid, o.pid + k]), np.concatenate([self.wid, o.wid + n]); self.names += o.names; self.edge.update({q: e + m_ for q, e in o.edge.items()}); return self
    def drop(self, names):
        """leave pieces out"""
        bad = [self.names.index(n) for n in names]; self.pt = self.pt[~np.isin(self.pid[self.pt[:, 0]], bad)]; return self
def loop_of(tri):
    """the boundary of a sheet as one run of points, in the direction of its triangles"""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); have = set(map(tuple, e.tolist())); nx = {a: b for a, b in have if (b, a) not in have}; s = min(nx); o = [s]
    while nx[o[-1]] != s: o.append(nx[o[-1]])
    assert len(o) == len(nx), "the sheet has holes"; return np.array(o)
def rings(tri, n, v, it, top=False):
    """a value per point handed on to the neighbours: the highest (top) or the mean"""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); dg = np.maximum(np.bincount(e.ravel(), minlength=n), 1)
    for _ in range(it):
        if top: w = v.copy(); [np.maximum.at(w, e[:, i], v[e[:, 1 - i]]) for i in (0, 1)]; v = w
        else: v = .5 * v + .5 * (np.bincount(e[:, 0], v[e[:, 1]], n) + np.bincount(e[:, 1], v[e[:, 0]], n)) / dg
    return v
def off(x, tri, B, lo, hi=9., it=6, move=None, spread=0, both=True):
    """keeps the points of a sheet between lo and hi above the surface B = (points, triangles), then looks the other way: points of B that stand out through its triangles push these away. move: which points may go. spread: a stiff sheet
    gives way as a whole, so many rings of neighbours go along. Where the nearest spot of B is its open edge nothing is done. both=False: only the first look, for a sheet that meets B at a steep angle with its edge"""
    b = kit.BVH(*B); nb = kit.vertex_normals(*B); x = x.copy(); N_ = len(x); move = np.ones(N_, bool) if move is None else move; u = np.unique(tri); hi = np.broadcast_to(np.asarray(hi, float), N_); e = np.concatenate([B[1][:, [0, 1]], B[1][:, [1, 2]], B[1][:, [2, 0]]]); k = np.sort(e, 1); k = k[:, 0].astype(np.int64) * len(B[0]) + k[:, 1]; o, c = np.unique(k, return_counts=True); rim = np.zeros(len(B[0]), bool); rim[np.unique(e[np.isin(k, o[c == 1])])] = True
    for _ in range(it):
        i = u[move[u]]; k, w, d = b.closest(x[i]); q = np.einsum("nk,nkc->nc", w, B[0][B[1][k]]); n = unit(np.einsum("nk,nkc->nc", w, nb[B[1][k]])); h = ((x[i] - q) * n).sum(1); near = (d < .016) & ~((w < 1e-5) | rim[B[1][k]]).all(1); V = np.zeros((N_, 3)); V[i] = n * (np.where(near, np.clip(lo - h, 0, .004), 0) - np.where(near, np.clip(h - hi[i], 0, .004), 0))[:, None]
        t = kit.BVH(x, tri); ns = kit.vertex_normals(x, tri); c = np.nonzero((B[0] > x[u].min(0) - .01).all(1) & (B[0] < x[u].max(0) + .01).all(1))[0]; push = np.zeros(N_)
        if both and len(c): k, w, d = t.closest(B[0][c]); q = np.einsum("nk,nkc->nc", w, x[tri[k]]); n = unit(np.einsum("nk,nkc->nc", w, ns[tri[k]])); h = ((B[0][c] - q) * n).sum(1); g = (d < .012) & (h > -.9 * lo) & ((n * nb[c]).sum(1) > .2) & (w.min(1) > 1e-6); [np.maximum.at(push, tri[k[g], j], np.minimum(h[g] + lo, .004)) for j in range(3)]
        push[~move] = 0
        if spread: m_ = np.maximum(np.maximum((V * ns).sum(1), 0), push); m_ = rings(tri, N_, rings(tri, N_, m_, spread, True), spread); m_[~move] = 0; x += ns * m_[:, None]
        else: x += V + ns * np.maximum(push - np.maximum((V * ns).sum(1), 0), 0)[:, None]
        if max(np.abs(V).max(), push.max()) < 1e-4: break
    return x

def placket(S, C):
    """the button strip of the left front is doubled and lies on top: it stands 1.8 mm proud, with a turned-in edge (piece lip) down to the right front"""
    w = np.nonzero(S.pid == S.names.index("front_l"))[0]; cf, op = S.edge[("front_l", "cf")], S.edge[("front_l", "cf_open")]; e = np.r_[op, cf[1:]]; old = S.wid[e].copy(); new = S.points(S.co[old], S.stand[old]); m_ = np.isin(S.wid, old) & (S.pid == S.names.index("front_l")); lut = dict(zip(old, new)); S.wid[m_] = [lut[i] for i in S.wid[m_]]
    u, v = S.uv[w].T; d = cKDTree(S.uv[e]).query(S.uv[w])[0]; h = .0018 * ss((.0365 - d) / .0070) * ss((v - C.belt_at("front_l", u)) / .02); ids = S.wid[w]; H = np.zeros(len(S.co)); H[ids] = h; na, ns = S.normals(); S.co += na * H[:, None]; S.stand += ns * H[:, None]
    low = S.wid[S.edge[("front_r", "cf")]]; pos = cKDTree(S.co[np.unique(low)]); d, j = pos.query(S.co[new] - na[new] * H[new][:, None]); low = np.where(d < 1e-6, np.unique(low)[j], -1); f = low < 0; low[f] = S.points(S.co[new[f]] - na[new[f]] * H[new[f]][:, None], S.stand[new[f]] - ns[new[f]] * H[new[f]][:, None])          # the open part has no right front under it
    side = [unit(np.cross(np.gradient(x[new], axis=0), n[new])) for x, n in ((S.co, na), (S.stand, ns))]; q = S.at("front_l", S.uv[e] + (.004, 0)); sg = -np.sign(((q[0] - S.co[new]) * side[0]).sum()); mid = S.points(S.co[new] - na[new] * H[new][:, None] * .5 + side[0] * sg * .0006, S.stand[new] - ns[new] * H[new][:, None] * .5 + side[1] * sg * .0006); y = S.uv[e, 1]; rows = np.stack([new, mid, low]); uv = np.stack([np.c_[np.full(len(y), -PL - k * .001), y] for k in range(3)]); a, b, c = S.co[rows[0, 0]], S.co[rows[0, 1]], S.co[rows[1, 0]]
    if np.cross(b - a, c - a) @ (side[0][0] * sg) < 0: rows, uv = rows[:, ::-1], uv[:, ::-1]
    n = rows.shape[1]; i = np.arange(3 * n).reshape(3, n); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); S.piece("lip", uv.reshape(-1, 2), np.concatenate([np.c_[a, b, c], np.c_[a, c, d]]), rows.ravel(), dict(a=i[0], b=i[2])); return S

# ---------------------------------------------------------------- cuffs
EDGE, OV, PSI = .003, .020, -115.          # the cuff ends so far above the wrist joint; overlap; where it is buttoned: degrees from the back of the wrist, minus = towards the little finger
class Wrist:
    """his forearm seen from its axis: s metres up from the wrist joint, angle f in radians from the back of the hand towards the thumb"""
    def __init__(self, man, side):
        P = pose(); n = "Left" if side > 0 else "Right"; self.n, self.side = n, side; w, e = P.heads["mixamorig:%sHand" % n], P.heads["mixamorig:%sForeArm" % n]; A = P.A[IX[n + "ForeArm"]]; _, _, sd, bk = stance.frame(); mir = np.array([side, 1, 1]); self.w, self.ax = w, unit(e - w); self.bk = unit(A @ (bk * mir)); self.bk = unit(self.bk - self.ax * (self.bk @ self.ax)); th = np.cross(self.ax, self.bk); self.th = th * np.sign(th @ (A @ (sd * mir)))
        y = man.at(P); k = man.W[:, [i for i, q in enumerate(NAMES) if q.startswith(n + "ForeArm") or q == n + "Hand"]].sum(1) > .5; self.t = man.t[k[man.t].all(1)]; B = kit.BVH(y, self.t); self.S = np.arange(-.01, .1301, .005); self.F = np.linspace(0, 2 * np.pi, 73); self.c = np.zeros((len(self.S), 2)); self.R = np.zeros((len(self.S), 73))
        for _ in range(3):          # from the middle of each section
            for i, s in enumerate(self.S): d = np.cos(self.F)[:, None] * self.bk + np.sin(self.F)[:, None] * self.th; o = w + self.ax * s + self.bk * self.c[i, 0] + self.th * self.c[i, 1]; f, _, r = B.rays(o + d * .09, -d, 0, .09); self.R[i] = np.where(f >= 0, .09 - r, np.nan); self.R[i] = np.where(np.isnan(self.R[i]), np.nanmedian(self.R[i]), self.R[i]); q = self.R[i][:, None] * np.c_[np.cos(self.F), np.sin(self.F)]; self.c[i] += .5 * (q.max(0) + q.min(0))
            self.c = soft(self.c, 6)
        kern = np.exp(-np.linspace(-1.6, 1.6, 15) ** 2); kern /= kern.sum(); R = self.R[:, :-1]; self.R = np.stack([np.convolve(np.r_[r[-7:], r, r[:7]], kern, "valid") for r in R]); self.R = soft(np.c_[self.R, self.R[:, :1]], 3)
    def grid(self, T, s, f): i = np.clip((s - self.S[0]) / .005, 0, len(self.S) - 1.001); j = np.mod(f, 2 * np.pi) / (2 * np.pi) * 72; j = np.minimum(j, 71.999); a, b = i.astype(int), j.astype(int); u, v = i - a, j - b; return (T[a, b] * (1 - v) + T[a, b + 1] * v) * (1 - u) + (T[a + 1, b] * (1 - v) + T[a + 1, b + 1] * v) * u
    def put(self, s, f, off_): r = self.grid(self.R, s, f) + off_; c = np.stack([np.interp(s, self.S, self.c[:, k]) for k in (0, 1)], 1); return self.w + self.ax * s[:, None] + self.bk * (c[:, 0] + r * np.cos(f))[:, None] + self.th * (c[:, 1] + r * np.sin(f))[:, None]
    def room(self, s, f):
        """how far the cuff stands off his wrist: 16 mm wider round than he is, on the left more over the watch on the back of the wrist"""
        g = (f + np.pi) % (2 * np.pi) - np.pi; o = .0031 + .0010 * ss((s - .035) / .02) + .0009 * np.cos(f + 2.2) + .0005 * noise3(np.c_[np.cos(f) * 1.2, np.sin(f) * 1.2, s * 25 + self.side], 11); return o + (.0076 * np.exp(-(np.abs(g) / .78) ** 2.4) * (1 - ss((s - .030) / .035)) + .0008 if self.side > 0 else 0)
def cuffs(S, man):
    for side, n in ((1, "l"), (-1, "r")):
        H_ = Wrist(man, side); b = np.radians(PSI); q = np.linspace(0, 2 * np.pi, 181); ring = H_.put(np.full(181, EDGE + .03), q, H_.room(np.full(181, .03), q)); cw = arclen(ring)[-1] / 2; PP = (pose(), stance.pose()); M = np.zeros((1, len(NAMES))); M[0, IX[H_.n + "ForeArm"]] = 1
        fa = lambda u: b + np.pi + u / cw * np.pi; go = lambda x: man.carry(x, np.repeat(M, len(x), 0), *PP); skin = [(man.at(p), H_.t) for p in PP]
        g = Garment(.0036); p = Piece("cuff_" + n, [("bottom", line((-cw, 0), (cw + OV, 0))), ("end", line((cw + OV, 0), (cw + OV, CH))), ("top", line((cw + OV, CH), (-cw, CH))), ("start", line((-cw, CH), (-cw, 0)))], CUFF); lap = lambda u: .0026 * ss((u - cw + .012) / .012) - .0004 * ss((-cw + .02 - u) / .01)
        g.add(p, lambda q: H_.put(EDGE + q[:, 1], fa(q[:, 0]), H_.room(EDGE + q[:, 1], fa(q[:, 0])) + lap(q[:, 0]) + .0009 * ss((.012 - q[:, 1]) / .012))); g.build(); T = g.tri; n_ = kit.vertex_normals(g.x, T); c = g.x.mean(0); flip = np.median(((g.x - c) * n_).sum(1)) < 0; a = off(g.x, T, skin[0], .0022, it=4); s_ = off(go(a), T, skin[1], .0022, it=4); t = np.where(g.uv[:, 1] < .010, .0026, .0020)
        S.shell("cuff_" + n, "cuff_in_" + n, g.uv, T, a, s_, t, None, {e: g.eid("cuff_" + n, e) for e in ("bottom", "end", "top", "start")}, flip)
        # the end of the sleeve, gathered into the cuff
        g = Garment(.0042); p = Piece("sleeve_" + n, [("low", line((-cw, CH - .008), (cw, CH - .008))), ("right", line((cw, CH - .008), (cw, CL))), ("top", line((cw, CL), (-cw, CL))), ("left", line((-cw, CL), (-cw, CH - .008)))], COTTON); ang = fa
        def puff(q):
            u, v = q.T; f = fa(u); h = v - CH; k = ss(h / .018); r = noise3(np.c_[np.cos(f) * 3.1, np.sin(f) * 3.1, h * 9 + side], 21); pl = np.exp(-((np.mod(f - b, 2 * np.pi) - 5.2) / .16) ** 2) + .8 * np.exp(-((np.mod(f - b, 2 * np.pi) - 4.6) / .16) ** 2); return H_.put(EDGE + v, f, H_.room(EDGE + np.minimum(v, CH), f) * (1 - k) - .0026 * (1 - ss((h + .001) / .006)) + k * (.0044 + .0018 * r) + .0016 * pl * np.exp(-h / .03) * ss(h / .006))
        g.add(p, puff); g.sew("sleeve_%s.right" % n, "sleeve_%s.left" % n); g.build(); d = Drape(g); a = off(d.x, d.T, skin[0], .0012, it=4); o = Sheet().garment(g, a, off(go(a), d.T, skin[1], .0012, it=4)); nn = kit.vertex_normals(a, d.T)
        if ((a - a.mean(0)) * nn).sum(1).mean() < 0: o.pt = o.pt[:, [0, 2, 1]]; o.uv = o.uv * (-1, 1)
        S.join(o); S.cw = dict(getattr(S, "cw", {}), **{n: (cw, -1 if flip else 1)})
    return S

# ---------------------------------------------------------------- buttons
def spots(S):
    """(piece, place): placket, the open collar (on the right end of the stand, under the loose hole of the left one), cuffs"""
    ln = np.abs(S.uv[S.pid == S.names.index("stand_out"), 0]).max(); return [("front_l", (0., v)) for v in BUTTONS[:6]] + [("stand_out", (ln - .0085, .0165))] + [("cuff_" + n, (S.cw[n][1] * (S.cw[n][0] + OV - .011), v)) for n in "lr" for v in (.032,)]
BTN = [(0, .0021), (.0021, .0021), (.0030, .0024), (.0036, .0030), (.0045, .0031), (.0052, .0025), (.0053, .0016), (.0048, .0006), (.0030, .0002)]          # 10.6 mm across, rim and dish
def buttons(S, path):
    """every button in both poses: a turned disc with four holes and a cross of thread, lying flat on the cloth"""
    C, Z, K, T = [], [], [], []; o = 0; rng = np.random.default_rng(6); sp = spots(S); n = 24; ph = np.linspace(0, 2 * np.pi, n, endpoint=False); loc = np.array([(0, 0, BTN[0][1])] + [(r * np.cos(a), r * np.sin(a), h) for r, h in BTN[1:] for a in ph]); t = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)] + [q for i in range(len(BTN) - 2) for k in range(n) for a, b in [(1 + i * n + k, 1 + i * n + (k + 1) % n)] for q in ((a, a + n, b + n), (a, b + n, b))]
    sp_ = sp[1:]          # the first one lies wholly under the tie's knot: it has its place in the list for the painter, but no body
    def disc(c, r=.00062): a = np.arange(8) * np.pi / 4; return np.array([(c[0], c[1], .00225)] + [(c[0] + r * np.cos(q), c[1] + r * np.sin(q), .00222) for q in a]), np.array([(0, 1 + k, 1 + (k + 1) % 8) for k in range(8)])
    box = lambda c, d: (np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * (.0013, .00024, .00024) @ np.array([[np.cos(d), np.sin(d), 0], [-np.sin(d), np.cos(d), 0], [0, 0, 1]]) + c, np.array([(0, 1, 3), (0, 3, 2), (4, 7, 5), (4, 6, 7), (0, 5, 1), (0, 4, 5), (2, 3, 7), (2, 7, 6), (1, 5, 7), (1, 7, 3), (0, 2, 6), (0, 6, 4)])); PEARL = np.array([.52, .50, .44]); parts = [(loc, np.array(t), np.tile(PEARL, (len(loc), 1)))]
    for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)): p, q = disc((x * .00105, y * .00105)); parts.append((p, q, np.tile((.05, .045, .04), (len(p), 1))))
    for d in (.785, -.785): p, q = box((0, 0, .00235), d); parts.append((p, q, np.tile((.42, .40, .34), (8, 1))))
    of = np.cumsum([0] + [len(p[0]) for p in parts]); L_, T_, C_ = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] + k for p, k in zip(parts, of)]), np.concatenate([p[2] for p in parts]); a16 = np.arange(12) * np.pi / 6
    for piece, uv in sp_:
        q = S.at(piece, np.asarray(uv) + .0045 * np.c_[np.cos(a16), np.sin(a16)]); c = S.at(piece, [uv]); tilt = rng.normal(0, .03, 3); turn = rng.uniform(0, 6.28)
        for k, out in ((0, C), (1, Z)): z = unit(np.cross(q[k] - q[k].mean(0), np.roll(q[k], -1, 0) - q[k].mean(0)).sum(0)); z = unit(z * np.sign(z @ c[2 + k][0]) + tilt); x = unit(np.cross((0, 0, 1), z)); y = np.cross(z, x); x, y = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn); g = max(0., ((q[k] - c[k][0]) @ z).max()); out.append(c[k][0] + z * (g * .6 + .0003) + L_[:, :1] * x + L_[:, 1:2] * y + L_[:, 2:] * z)
        T.append(T_ + o); o += len(L_); K.append(C_ * rng.uniform(.88, 1.06))
    co, st, t = np.concatenate(C), np.concatenate(Z), np.concatenate(T).astype(np.int32); v = co[t[:len(T_)]]; w = np.einsum("ij,ij->i", v[:, 0] - co[0], np.cross(v[:, 1] - co[0], v[:, 2] - co[0])).sum(); np.savez(path, co=co.astype(np.float32), stand=st.astype(np.float32), tris=t if w > 0 else t[:, ::-1], col=np.concatenate(K).astype(np.float32), kind="hard", rough=.38, metal=0.); print("  %d buttons" % len(sp_)); return sp

if __name__ == "__main__":
    t0 = time.time(); os.makedirs(TRY, exist_ok=True); STEPS = ("cut", "wear", "fine", "collar", "parts"); todo = [a for a in sys.argv[1:] if a in STEPS] or STEPS; P = pose(); man = Mannequin(boots=0); C = Cut(Trunk(man)); N = neck_seam(man)
    if "cut" in todo:
        g = make(.0066, C); print("pieces", {p.name: len(p.uv) for p in g.P.values()}); d = Drape(g); wr = dress(d, man, P, C, g, N); wr.limit = np.full(g.nw, .0036); wr.sdf = wr.field(P); d.clear(wr.sdf, .0024); wr.fix(P); wr.settle(14, 4, **dict(KW, gravity=0, friction=.02, damping=6)); d.report("wrapped", wr.sdf); U = measured(g, d.x); print("    stretch of the pattern on him", np.percentile(np.linalg.eigvalsh(U), [1, 10, 50, 90, 99]).round(3)); keep(STATE % "cut", g=g, d=d, U=U)
    if "wear" in todo:          # two days and a night in it: bent forward and twisted, then straight again
        q = back(STATE % "cut"); g, d, U = q["g"], q["d"], q["U"]; refit(g, U, *ease(g, C)); W = d.x.copy(); d = Drape(g, True, d.x); crumple(g, d, .0030, .075, 5, 1 + .5 * (limits(g, C)[g.wid] > .006)); wr = dress(d, man, P, C, g, N, W); wr.sdf = wr.field(P); wr.fix(P); kw = dict(KW, plastic=6, yield_angle=.12, gravity=9.81, self_dist=.0036); wr.settle(6, 4, **kw); d.report("eased", wr.sdf)
        wr.to(dict(Spine1=((.8, 0, .6), 9), LeftArm=((-.8, 0, -.6), 18), RightArm=((-.8, 0, .6), 12)), 3, 5, **kw); wr.press(); wr.to({}, 3, 5, **kw); wr.settle(8, 4, **dict(kw, plastic=0)); d.report("worn", wr.sdf); a = d.x.copy(); wr.stand(5, 4, **dict(kw, plastic=0)); wr.settle(6, 4, **dict(kw, plastic=0)); d.report("standing", wr.sdf); s = d.x.copy(); d.x[:] = a; keep(STATE % "wear", g=g, d=d, U=U, stand=s); np.savez(TRY + "wear.npz", co=a, stand=s, tris=d.T)
    COARSE = "--coarse" in sys.argv; 
    if "fine" in todo:          # the same cloth with four times as many triangles, small creases of its own, settled in both poses
        r = []; rest = None; q = back(STATE % "cut"); W = q["g"].subdivide(q["d"].x)
        for z in (0, 1):
            q = back(STATE % "wear"); g, d, U = q["g"], q["d"], q["U"]; x = g.subdivide(q["stand"] if z else d.x, d.rest, d.B); refit(g, U, *ease(g, C)); f = Drape(g, True, x); Q = stance.pose() if z else P
            if rest is None: crumple(g, f, .0012, .030, 2); rest = f.rest.copy()
            f.rest = rest.copy(); wr = dress(f, man, P, C, g, N, W, 1.5); wr.P = Q; wr.sdf = wr.field(Q); wr.fix(Q); f.clear(wr.sdf, .0020, 10); kw = dict(KW, gravity=9.81, self_dist=.0022); wr.settle(6, 4, **kw); wr.settle(3, 4, **dict(kw, damping=8)); f.report("fine" + " standing" * z, wr.sdf); r.append(f.x.copy())
        f.x[:] = r[0]; keep(STATE % "fine", g=g, d=f, stand=r[1]); np.savez(TRY + "fine.npz", co=r[0], stand=r[1], tris=f.T)
    if "collar" in todo:
        q = back(STATE % ("wear" if COARSE else "fine")); S = placket(Sheet().garment(q["g"], q["d"].x, q["stand"]), C); o = collar(man, S.wid[S.pt], S.co, S.stand); g, a, b = o["strip"]; t = np.where(g.uv[:, 1] < HS, .0017, .0015); S.shell("collar", "collar_in", g.uv, g.tri, a, b, t, (HS, "stand", "stand_out"), {e: g.eid("strip", e) for e in ("neck", "fall", "end_l", "end_r")}, True); o["strip"][0].place = o["band"][0].place = {}; pickle.dump(dict(S=S, **o), open(STATE % ("collar_a" if COARSE else "collar"), "wb"))
        np.savez(TRY + "body_c.npz", co=S.co, stand=S.stand, tris=S.wid[S.pt]); np.savez(TRY + "band_c.npz", co=o["band"][1], stand=o["band"][2], tris=o["band"][0].tri)
    if "parts" in todo:
        S = cuffs(pickle.load(open(STATE % ("collar_a" if COARSE else "collar"), "rb"))["S"], man); os.makedirs(HERE + "/cache/final", exist_ok=True); sp = buttons(S, TRY + "buttons_a.npz" if COARSE else HERE + "/cache/final/shirt_buttons.npz"); S.save(HERE + "/cache/shirt%s.npz" % ("_a" if COARSE else ""), **{"mid|front_l": 0., "mid|front_r": 0.}, button_piece=np.array([p for p, _ in sp]), button_uv=np.array([u for _, u in sp]), hole_piece=np.array("stand"), hole_uv=np.array([-.0085, .0165])); print("  shirt: %d points, %d triangles" % (len(S.co), len(S.pt)), S.names)
    print("%s: %.1fs" % (" ".join(todo), time.time() - t0))
