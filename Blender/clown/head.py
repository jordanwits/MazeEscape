"""The Clown's head, sculpted on the finest level of the base body in head space (unit-scale rest metres, face towards -y, z up, his left +x).
A tall thin man past sixty who has smiled for a living: long narrow skull, high dome, sharp cheekbones pushed up by the grin, a nose with a lump of red wax on it.
Every line is one named change, so a note such as 'the chin is too long' maps to one place. World sizes are 1.404 times larger.

    python head.py          writes cache/d_head.npz (d, masks m_*, jaw), cache/eyes.npz + eyes_lo.npz (head space), cache/teeth.npz + teeth_lo.npz (BIND)
    python head.py try      the same into cache/hd_*.npz only, for trials (hd_head, hd_eyes, hd_teeth in head space)
    build("hi"|"lo")        eyeballs, teeth, gums and tongue as parts in head space"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit, body, design
import scipy.ndimage as nd, scipy.sparse as sp
import scipy.sparse.linalg as spl
from sculpt import Clay, ss, fbm
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
noise = kit.noise3
C = HERE + "/cache/"; M_ = np.array([-1., 1, 1])
gauss = lambda x: np.exp(-x * x)
_Q = [np.linalg.qr(np.random.RandomState(k).normal(size=(3, 3)))[0] for k in range(4)]
def lumps(p, f, seed=0):
    """soft bumps without the squares of the lattice showing: two turned copies, pushed about by a third"""
    w = p + (.22 / f) * np.stack([noise(p @ _Q[2] * f * .9 + 7.1 * k, seed + 60 + k) for k in range(3)], 1); return .62 * (noise(w @ _Q[0] * f, seed) + noise(w @ _Q[1] * f * 1.23 + 3.3, seed + 31))
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

NARROW = .905                                                       # how much narrower his skull is than the base body's at the height of the eyes
EYE0 = design.EYE * (NARROW, 1, 1)                                  # centre of the base's left eye socket after that
EYE = EYE0 + (0, .0020, -.0002); BALL = .0107                       # his left eyeball: centre and radius. The right one mirrors x
HINGE = np.array([0, -.0530, 1.5560])                               # jaw joint, just in front of the ear hole
from makeup import jaw

def head_part():
    co, t = body.load(3); b = np.load(C + "d_bulk.npz")["d"]
    keep = (co[t][:, :, 2].min(1) > 1.36) & (np.abs(co[t][:, :, 0]).max(1) < .17); t = t[keep]; u, inv = np.unique(t, return_inverse=True)
    return (co + b)[u], inv.reshape(-1, 3).astype(np.int32), u, len(co), co[u]

class Face(Clay):
    """Clay with paths drawn from the front or the side and work limited to the points near them (from the Jailor's head.py), and a solver that spreads a few set moves smoothly over the rest"""
    def __init__(s, co, t, u=None): s.age, s.bvh = 9, None; super().__init__(co, t); s.r0 = s.co.copy(); s.u = u; s.masks = {}
    def recalc(s): super().recalc(); s.age += 1
    def tree(s):
        if s.age > 4: s.bvh = kit.BVH(s.co, s.tris); s.age = 0
        return s.bvh
    def broad(s, it=12):
        s.recalc(); n = s.n
        for _ in range(it): n = s.L @ n
        return unit(n)
    # ---- paths
    def front(s, q):
        """points (x, z) as seen from the front -> on the surface"""
        q = np.asarray(q, float); o = np.c_[q[:, 0], np.full(len(q), -.30), q[:, 1]]; i, b, _ = s.tree().rays(o, np.tile((0., 1, 0), (len(q), 1))); assert (i >= 0).all(), "path leaves the face"; return np.einsum("nk,nkj->nj", b, s.co[s.tris[i]])
    def turned(s, q):
        """points (degrees round the head, z): 0 = straight ahead, 90 = his left ear"""
        q = np.asarray(q, float); a = np.radians(q[:, 0]); d = np.c_[np.sin(a), -np.cos(a), 0 * a]; c = np.array([0, -.055, 0]) + np.c_[0 * a, 0 * a, q[:, 1]]; i, b, _ = s.tree().rays(c + d * .3, -d); assert (i >= 0).all(); return np.einsum("nk,nkj->nj", b, s.co[s.tris[i]])
    def line(s, P, step=.0004):
        P = np.asarray(P, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(int(l[-1] / step), 4); u = np.linspace(0, l[-1], n)
        q = CubicSpline(l, P)(u) if len(P) > 2 else P[0] + (P[-1] - P[0]) * (u / l[-1])[:, None]; i, b, _ = s.tree().closest(q); return np.einsum("nk,nkj->nj", b, s.co[s.tris[i]]), u / l[-1], l[-1]
    def at(s, F, q): i, b, _ = s.tree().closest(q); return np.einsum("nk,nkj->nj", b, F[s.tris[i]])
    def near(s, q, reach):
        i = np.nonzero(((s.co > q.min(0) - reach) & (s.co < q.max(0) + reach)).all(1))[0]; d, k = cKDTree(q).query(s.co[i], distance_upper_bound=reach); m = np.isfinite(d); return i[m], d[m], k[m]
    # ---- marks
    def fold(s, P, w, dep, lip=.35, taper=(.25, .35), bank=0, wob=.12, seed=1):
        """a skin fold: groove of half width w, dep deep; bank = +1/-1 raises only the outer or the inner side (outer = away from x = 0)"""
        s.recalc(); q, u, L = s.line(P); i, d, k = s.near(q, w * 4.2); t = u[k]; end = ss(t / max(taper[0], 1e-6)) * ss((1 - t) / max(taper[1], 1e-6)); W = w * (1 + wob * noise(np.c_[t * L * 160, 0 * t, 0 * t], seed)); r = d / W
        b = 1.
        if bank: sd = np.sign((np.abs(s.co[i, 0]) - np.abs(q[k, 0]))); b = .5 + .5 * np.tanh(sd * r * bank * 2.)
        s.co[i] += s.n[i] * (dep * end * (-gauss(r / .72) + lip * b * gauss((r - 1.75) / .85)))[:, None]
    def pair(s, P, w, dep, L=1., R=1., **k):
        P = np.asarray(P, float)
        if L: s.fold(P, w, dep * L, **k)
        if R: s.fold(P * M_, w, dep * R, **{**k, "seed": k.get("seed", 1) + 50})
    def mark(s, name, i, v): a = s.masks.setdefault(name, np.zeros(len(s.co))); np.maximum.at(a, i, v)
    def melt(s, m, it, lam=.7, even=False):
        """relaxes the surface itself under the mask"""
        if even: s.smooth(m, it, lam); return
        i = np.nonzero(m > 1e-3)[0]; on = np.zeros(len(s.co), bool); on[i] = True; t = s.tris[on[s.tris].any(1)]; I, J, V = [], [], []
        for k in range(3): a, b, o = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]; u, v = s.co[a] - s.co[o], s.co[b] - s.co[o]; w = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-14), .03, 8); I += [a, b]; J += [b, a]; V += [w, w]
        L = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (len(s.co),) * 2)[i]; L = sp.diags(1 / np.asarray(L.sum(1)).ravel()) @ L; w = (m[i] * lam)[:, None]
        for _ in range(it): s.co[i] += w * (L @ s.co - s.co[i])
    def soften(s, ref, sig, m=None, h=.0016):
        """let the last changes flow into each other: blurs the displacement since ref in space (sig metres), so the anatomy of the base stays crisp"""
        D = s.co - ref; lo = ref.min(0) - 4 * h; dim = np.ceil((ref.max(0) - lo) / h).astype(int) + 5; q = (ref - lo) / h; i = np.floor(q).astype(int); f = q - i; F = np.zeros((4,) + tuple(dim)); K = []
        if not hasattr(s, "area"): p = s.co[s.tris]; a = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1); s.area = np.bincount(s.tris.ravel(), np.repeat(a, 3), len(s.co)); s.area /= s.area.mean()
        for c in np.ndindex(2, 2, 2):
            w = np.prod(np.where(c, f, 1 - f), 1); j = tuple((i + c).T); K.append((j, w)); fl = np.ravel_multi_index(j, dim); n = int(np.prod(dim))
            F[3] += np.bincount(fl, w * s.area, n).reshape(dim)
            for k in range(3): F[k] += np.bincount(fl, w * s.area * D[:, k], n).reshape(dim)
        for k in range(4): F[k] = nd.gaussian_filter(F[k], sig / h, mode="constant", truncate=3.)
        S = sum(w[:, None] * F[(slice(None),) + j].T for j, w in K); E = S[:, :3] / np.maximum(S[:, 3:], 1e-12); s.co = ref + (E if m is None else D + m[:, None] * (E - D))
    def drape(s, P, up, Lu, dn, Ld, w=.0012, taper=(.25, .30), sharp=0., reach=None):
        """skin hanging over a line: LEFT of the way the path runs (seen from outside) it swells by up and thins out over Lu, on the right it sinks by dn over Ld; w = how sudden the step is, sharp = depth of the crease in the corner"""
        nb = s.broad(6); q, u, L = s.line(P); T = unit(np.gradient(q, axis=0)); nq = s.at(nb, q); left = unit(np.cross(nq, T))
        i, d, k = s.near(q, reach or 3.2 * max(Lu, Ld)); v = s.co[i] - q[k]; sd = (v * left[k]).sum(1); t = u[k] + 0.; end = ss(t / max(taper[0], 1e-6)) * ss((1 - t) / max(taper[1], 1e-6)); past = np.abs((v * T[k]).sum(1)) / np.maximum(d, 1e-9); end = end * (1 - ss((past - .55) / .4) * (d > .001))
        st = .5 + .5 * np.tanh(sd / w); h = up * st * np.exp(-(np.maximum(sd, 0) / Lu) ** 1.6) - dn * (1 - st) * np.exp(-(np.maximum(-sd, 0) / Ld) ** 1.6) - sharp * gauss(sd / w * .8); h *= np.exp(-(np.maximum(d - np.abs(sd), 0) / max(Lu, Ld)) ** 2)
        s.co[i] += nb[i] * (h * end)[:, None]
    def drapes(s, P, up, Lu, dn, Ld, L=1., R=1., **k):
        """both sides; the path is given for his left"""
        P = np.asarray(P, float); sh = k.pop("sharp", 0.)
        if L: s.drape(P, up * L, Lu, dn * L, Ld, sharp=sh * L, **k)
        if R: tp = k.pop("taper", (.25, .30)); s.drape((P * M_)[::-1], up * R, Lu, dn * R, Ld, sharp=sh * R, taper=tp[::-1], **k)
    def ball(s, c, r): return np.linalg.norm((s.co - np.asarray(c)) / r, axis=1)
    # ---- spreading
    def level2(s):
        """the level 2 points inside this piece: their numbers here, their triangles"""
        if not hasattr(s, "l2"):
            f = body.fine_of(2); inv = np.full(677442, -1); inv[s.u] = np.arange(len(s.u)); g = inv[f]; t = body.load(2)[1]; t = g[t]; t = t[(t >= 0).all(1)]; k = np.unique(t); m = np.full(len(s.co), -1); m[k] = np.arange(len(k)); s.l2 = (k, m[t])
        return s.l2
    def spread(s, free, D, order=2, w=None):
        """D (n, k) is given everywhere outside `free` (bool per point); inside it is filled in as smoothly as a thin plate (order 2) or a membrane (order 1) allows. Solved on level 2, then carried to the points between"""
        k, t = s.level2(); x = s.r0[k] if w is None else w[k]; n = len(k); I, J, V = [], [], []; A = np.zeros(n)
        for a in range(3):
            p, q, o = t[:, a], t[:, (a + 1) % 3], t[:, (a + 2) % 3]; u, v = x[p] - x[o], x[q] - x[o]; cr = np.linalg.norm(np.cross(u, v), axis=1); c = np.clip((u * v).sum(1) / np.maximum(cr, 1e-14), .02, 8) / 2; I += [p, q]; J += [q, p]; V += [c, c]; A += np.bincount(p, cr / 6, n)
        L = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)); L = sp.diags(np.asarray(L.sum(1)).ravel()) - L; Q = L if order == 1 else L @ sp.diags(1 / np.maximum(A, 1e-12)) @ L
        f = free[k]; Q = Q.tocsr(); a = np.nonzero(f)[0]; b = np.nonzero(~f)[0]; Dk = D[k]; X = Dk.copy(); lu = spl.splu(Q[a][:, a].tocsc()); X[a] = lu.solve(np.asarray(-(Q[a][:, b] @ Dk[b])))
        E = D.copy(); known = ~free; on2 = np.zeros(len(s.co), bool); on2[k] = True; E[k] = X; rest = np.nonzero(free & ~on2)[0]; Lr = s.L[rest]; E[rest] = 0; have = (known | on2).astype(float); nb = Lr @ have; E[rest] = (Lr @ (E * have[:, None])) / np.maximum(nb, 1e-9)[:, None]; bad = nb < 1e-9
        for _ in range(24): E[rest] = Lr @ E
        fr = np.nonzero(free)[0]; Lf = s.L[fr]
        for _ in range(8): E[fr] += .5 * (Lf @ E - E[fr])
        return E

# ---------------------------------------------------------------- skull and proportions
def skull(c):
    g, inf = c.grab, c.inflate; x, y, z = c.co.T.copy()
    # long and narrow: everything is pressed in from the sides, the jaw and the neck more than the brain-case
    k = np.interp(z, [1.40, 1.437, 1.460, 1.49, 1.53, 1.574, 1.61, 1.65, 1.69], [.80, .745, .752, .792, .858, NARROW, .885, .89, .90]); c.co[:, 0] = x * k
    # high dome
    c.co[:, 2] += .0130 * ss((z - 1.603) / .085); up = ss((z - 1.603) / .040); c.co[:, 1] -= up * (.0085 * gauss((y + .118) / .040) * ss((1.690 - z) / .03) + .003 * ss((y - .0) / .05))
    # long lower face, thin neck
    front = ss((-.040 - y) / .05); c.co[:, 2] -= (.0022 * ss((1.535 - z) / .03) + .0052 * ss((1.496 - z) / .030)) * front * ss((z - 1.415) / .035)
    low = ss((1.500 - z) / .05); back = ss((y + .030) / .035); c.co[:, 1] -= .0105 * low * back; under = ss((1.462 - z) / .016) * ss((y + .118) / .035) * ss((-.030 - y) / .03); c.co[:, 1] += .0075 * under
    r0 = c.co.copy()
    # temples fallen in, with the bony line of the forehead in front of them
    inf((.0655, -.088, 1.6080), (.030, .046, .054), -.0078); inf((.0640, -.100, 1.5880), (.018, .020, .016), -.0030)
    g((.0440, -.122, 1.6260), (.020, .028, .034), (.0012, -.0034, 0))
    # brow: a heavy bar of bone, low, knitted in the middle
    g((.0200, -.143, 1.5920), (.026, .028, .0150), (0, -.0072, -.0022)); g((.0400, -.131, 1.5920), (.022, .028, .0150), (.0022, -.0072, -.0036))
    g((0, -.143, 1.5915), (.016, .026, .0150), (0, -.0042, -.0010), sym=False)
    # eyes lie deep
    for s in (1, -1): c.co[:, 1] += .0030 * ss(c.fall(EYE0 * (s, 1, 1), (.030, .032, .0225), .9) * 1.8)
    inf((.0160, -.128, 1.5815), (.0110, .018, .0090), -.0042)                                    # hollow between brow and nose root
    # cheekbones stand out, under them the cheeks have fallen in
    g((.0510, -.110, 1.5530), (.0250, .036, .0210), (.0030, -.0040, .0010)); inf((.0650, -.080, 1.5560), (.020, .044, .0230), .0022)
    inf((.0510, -.098, 1.5130), (.0270, .046, .0320), -.0090); inf((.0570, -.070, 1.5250), (.022, .038, .0260), -.0058)
    # jaw: a clear bony edge from the ear to a long, strong, squarish chin
    inf((.0480, -.050, 1.4880), (.024, .040, .024), .0030); inf((.0400, -.092, 1.4630), (.028, .040, .018), .0026)
    g((0, -.146, 1.4640), (.030, .034, .0230), (0, -.0078, -.0016), sym=False); g((.0150, -.140, 1.4600), (.016, .024, .0170), (.0036, -.0034, -.0008))
    c.soften(r0, .0042)
    # the back of the head is round
    inf((0, .056, 1.6020), (.060, .030, .0260), -.0040, sym=False); inf((0, .040, 1.6480), (.055, .034, .0280), .0042, sym=False); inf((0, .040, 1.5480), (.045, .030, .0280), .0024, sym=False); return c

# ---------------------------------------------------------------- the grin
CORNER = .0250                                                      # where the lips join on the base head (before NARROW)
def lips(c):
    """+1 for points of the upper lip and roof of the mouth, -1 for the lower: followed along the skin of the untouched head, because its closed lips touch"""
    X = np.linspace(-.031, .031, 63); Z = np.linspace(1.4965, 1.5075, 111); G = np.stack(np.meshgrid(X, [-.3], Z, indexing="ij"), -1).reshape(-1, 3); r = c.r0; d = kit.BVH(r, c.tris).rays(G, np.tile((0., 1, 0), (len(G), 1)))[2]
    z = nd.gaussian_filter1d(nd.median_filter(Z[d.reshape(len(X), len(Z)).argmax(1)], 5), 1.5); dz = r[:, 2] - np.interp(r[:, 0], X, z); L = np.where(np.abs(dz) > .0022, np.sign(dz), 0.)
    for _ in range(80):
        o = L == 0
        if not o.any(): break
        v = c.L @ L; L[o] = np.sign(v[o]) * (np.abs(v[o]) > 1e-9)
    return np.where(L == 0, np.sign(dz), L), np.abs(dz)

# middle of the rounded end of each lip on the base head: way out from the middle x -> (y, z)
REST_UP = np.array([(0, -.1505, 1.5070), (.015, -.1468, 1.5070), (.0215, -.1418, 1.5062), (.0250, -.1378, 1.5030), (.0275, -.1350, 1.5012)])
REST_LO = np.array([(0, -.1487, 1.4975), (.015, -.1455, 1.4972), (.0215, -.1405, 1.4970), (.0250, -.1366, 1.4992), (.0275, -.1348, 1.5010)])

def jaw_field(c):
    """how far every point goes along with the lower jaw, 0..1: solved like a warm plate between bone that moves and bone that does not"""
    r = c.r0; x, y, z = r.T; side = c.side; ax = np.abs(x); w = np.zeros(len(r)); lipz = (y < -.1265) & (ax < CORNER) & (np.abs(z - 1.502) < .0095)
    up = (side > 0) & lipz & (ax < .0215); lo = (side < 0) & lipz & (ax < .0205)
    bag = c.bag; floor = bag & (z < 1.487) & (y < -.085); roof = bag & (z > 1.520); throat = bag & (y > -.074)
    line = 1.4680 + (y + .125) * -.20                                                              # lower edge of the jaw bone, rising to its corner
    chin = ~bag & (y < -.112) & (z < 1.484) & (z > 1.4545); edge = ~bag & (y < -.070) & (z < line + .012) & (z > line - .010) & (ax > .015) & (z > 1.4545)
    corner = ~bag & (np.abs(y + .055) < .012) & (z < 1.505) & (z > 1.478) & (ax > .045)
    top = ~bag & ((z > 1.5325) | (y > -.030) | (z < 1.4380) | ((y > -.088) & (z < 1.4500)))
    one = lo | floor | chin | edge; zero = up | roof | throat | top; set_ = one | zero | corner; w[one] = 1; w[corner] = .55
    k = ss((-.066 - y) / .03); w[floor] = k[floor]
    f = c.spread(~set_, w[:, None], order=1)[:, 0]; f = np.clip(f, 0, 1)
    m = (~up & ~lo) * 1.
    for _ in range(260): f = f + .8 * m * (c.L @ f - f)
    return np.clip(f, 0, 1)

GRIN = dict(w=.0400, up=1.5128, lo=1.4925, cz=(1.5225, 1.5180), y0=-.1452, cy=-.1195)             # half width of the mouth, height of the lips' middle lines at x = 0, height of his left and right corner, depth in the middle and at the corners
def lip_goal(u, up):
    """u -1..1 from his right to his left corner -> middle line of the stretched lip"""
    a = np.abs(u); x = GRIN["w"] * np.sign(u) * a ** .97; cz = np.where(u > 0, *GRIN["cz"]); y = GRIN["y0"] + (GRIN["cy"] - GRIN["y0"]) * a ** 1.75
    z = GRIN["up"] + (cz - GRIN["up"]) * a ** 2.1 if up else GRIN["lo"] + (cz - GRIN["lo"]) * a ** 2.45; return np.stack([x, y + (.0000 if up else .0018 * (1 - a)), z], -1)

def corners(c, it=60):
    """the little web of skin where the lips join: smoothed until it lies still"""
    v = (c.r0 - (.0252, -.1365, 1.5012) * np.c_[np.sign(c.r0[:, 0]), np.ones(len(c.r0)), np.ones(len(c.r0))]) / (.0036, .0052, .0036); c.melt(ss((1.15 - np.linalg.norm(v, axis=1)) / .7), it, .7, even=True)

def grin(c):
    """opens the mouth and draws it wide. The lips keep their own rounded form and are carried to a new line; everything round them follows like a stretched skin"""
    r = c.r0; x, y, z = r.T; ax = np.abs(x)
    c.co = jaw(c.co, 2.6 * c.jw)
    # carry the lips
    now = c.co.copy(); D = np.zeros_like(now); hold = np.zeros(len(r), bool); R = [REST_UP, REST_LO]
    for up in (1, 0):
        q = R[1 - up]; u = np.clip(x / q[-1, 0], -1, 1); cy = np.interp(np.abs(u) * q[-1, 0], q[:, 0], q[:, 1]); cz = np.interp(np.abs(u) * q[-1, 0], q[:, 0], q[:, 2]); cx = u * q[-1, 0]
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2); m = (c.side > 0) == bool(up); m &= d < .0050 * (1 - .72 * np.abs(u) ** 5)
        G = lip_goal(u, up); e = 1e-3; T = unit(lip_goal(np.clip(u + e, -1, 1), up) - lip_goal(np.clip(u - e, -1, 1), up)); n = unit(np.c_[-T[:, 1], T[:, 0], 0 * u]); n *= -np.sign(n[:, 1:2])          # outwards from the teeth
        dyR = np.interp(np.abs(u) * q[-1, 0], q[:, 0], np.gradient(q[:, 1], q[:, 0])); co_ = 1 / np.sqrt(1 + dyR ** 2)
        off = (y - cy) * co_; a = np.abs(u); thin = (.56 if up else .50) - .06 * a; high = (.70 if up else .56) - .10 * a
        P = G - n * (off * thin)[:, None] + np.c_[0 * u, 0 * u, (z - cz) * high] + np.c_[(x - cx) * 1.0, 0 * u, 0 * u]; i = np.nonzero(m)[0]; D[i] = P[i] - now[i]; hold[i] = True
    # what stays: skull, eyes, nose, chin, everything far away, the depth of the mouth
    zone = (ax < .098) & (y < -.030) & (z > 1.4520) & (z < 1.566); nose = (ax < .0125) & (z > 1.5305); chin = ~c.bag & (z < 1.4800) & (y < -.105) & (ax < .021); deep = c.bag & (y > -.088)
    free = zone & ~nose & ~chin & ~deep & ~hold; c.co = now + c.spread(free, D, w=now); c.hold = hold; corners(c); return c


# ---------------------------------------------------------------- eyes
# edge of the lids as seen from straight ahead, from the inner to the outer corner, relative to the middle of the eyeball
UPPER = np.array([(-.0118, -.0019), (-.0098, -.0003), (-.0070, .0012), (-.0035, .0025), (.0000, .0031), (.0040, .0032), (.0080, .0024), (.0100, .0016), (.0113, .0008)])
LOWER = np.array([(-.0118, -.0019), (-.0098, -.0028), (-.0065, -.0035), (-.0030, -.0037), (.0010, -.0034), (.0050, -.0024), (.0085, -.0009), (.0100, .0000), (.0113, .0008)])
WIDE = {1: (.0007, -.0004), -1: (.0000, .0000)}                    # his left eye is a little wider open: added to upper and lower edge in the middle
def opening(c, s):
    """the lid edges as they are now: x, upper z, lower z, by looking in from the front into the eye socket"""
    X = np.arange(-.0145, .0145, .00025); Z = np.arange(-.0085, .0085, .00012); G = np.stack(np.meshgrid(EYE[0] * s + X * s, [-.30], EYE[2] + Z, indexing="ij"), -1).reshape(-1, 3); i, b, d = kit.BVH(c.co, c.tris).rays(G, np.tile((0., 1, 0), (len(G), 1)))
    o = (c.socket[c.tris[i]].all(1) & (-.30 + d > EYE[1] - .0085)).reshape(len(X), len(Z)); o = nd.binary_opening(o, np.ones((2, 2))); l, k = nd.label(o); o = l == 1 + np.argmax(nd.sum(o, l, np.arange(1, k + 1))); i = np.nonzero(o.any(1))[0]; up = np.array([Z[o[k]].max() for k in i]); lo = np.array([Z[o[k]].min() for k in i]); f = lambda v: nd.gaussian_filter1d(v, 1.5, mode="nearest"); return X[i], f(up), f(lo)

def lids(c):
    """each lid edge is carried, thickness and all, from where it is to its new line on the ball; the skin round it follows"""
    from scipy.interpolate import PchipInterpolator as P_
    from posing import rot
    now = c.co.copy(); D = np.zeros_like(now); hold = np.zeros(len(now), bool); zone = np.zeros(len(now), bool)
    for s in (1, -1):
        E = EYE * (s, 1, 1); X, up, lo = opening(c, s); n = len(X); tr = kit.BVH(now, c.tris); k = np.linspace(0, 1, 120); xx = np.interp(k, np.linspace(0, 1, n), X); wide = np.sin(np.pi * k) ** 1.2; xg = UPPER[0, 0] + k * (UPPER[-1, 0] - UPPER[0, 0]); V = (now - E) * (s, 1, 1)
        near = np.nonzero((np.linalg.norm(V, axis=1) < .030) & (V[:, 1] < .008))[0]; best = np.full(len(near), 9.); goal = np.zeros((len(near), 3))
        for top, z, tab, wd in ((1, up, UPPER, WIDE[s][0]), (-1, lo, LOWER, WIDE[s][1])):
            z = np.interp(k, np.linspace(0, 1, n), z); o = np.c_[E[0] + s * xx, np.full(120, -.30), E[2] + z + top * .0009]; i, b, d = tr.rays(o, np.tile((0., 1, 0), (120, 1))); y = nd.gaussian_filter1d(nd.median_filter(-.30 + d - E[1], 9, mode="nearest"), 3, mode="nearest"); A = np.c_[xx, y + .0014, z + top * .0009]
            zg = P_(*tab.T)(xg) + wd * wide; yg = -np.sqrt(np.maximum((BALL + .0012) ** 2 - xg ** 2 - zg ** 2, .0046 ** 2)); G = np.c_[xg, yg, zg + top * .0009]
            turn = np.arctan2(G[:, 2], -G[:, 1]) - np.arctan2(A[:, 2], -A[:, 1]); d, j = cKDTree(A).query(V[near]); q = V[near] - A[j]; ca, sa = np.cos(turn[j]), np.sin(turn[j]); P = G[j] + np.c_[q[:, 0], q[:, 1] * ca + q[:, 2] * sa, -q[:, 1] * sa + q[:, 2] * ca]
            el = np.arctan2(V[near, 2], -V[near, 1]); mid = np.interp(V[near, 0], xx, (up_ := np.interp(k, np.linspace(0, 1, n), up)) * .5 + np.interp(k, np.linspace(0, 1, n), lo) * .5); ok = ((V[near, 2] - mid) * top > 0) & (d < best); best[ok] = d[ok]; goal[ok] = P[ok]
        h = best < .0024; i = near[h]; D[i] = goal[h] * (s, 1, 1) + E - now[i]; hold[i] = True; zone[near[(V[near, 1] < .002) & (np.linalg.norm(V[near] * (.8, 1, 1.05), axis=1) < .0235)]] = True
    c.co = now + c.spread(zone & ~hold, D, w=now); return c

def seat(c):
    """the lids lie against the eyeballs, whatever has been done round them"""
    for s in (1, -1):
        E = EYE * (s, 1, 1); v = c.co - E; d = np.linalg.norm(v, axis=1); q = d - BALL; m = (v[:, 1] < .003) & (q < .0040) & (q > -.0050); k = q[m]; new = np.where(k > 0, k * (.45 + .55 * ss(k / .0040)), 0) + .00014 + .0001 * ss(-k / .003); c.co[m] = E + v[m] * ((BALL + new) / d[m])[:, None]
    return c

def eye_ball(hi=True, R=BALL):
    """eyeball with the bulge of the cornea, pole towards -y: points, triangles, angle from the pole, place round it"""
    rings, segs = (90, 128) if hi else (9, 16)
    th = np.r_[0, np.radians(np.linspace(1.2, 84, rings * 4 // 5)), np.radians(np.linspace(90, 178, rings - rings * 4 // 5))] if hi else np.radians([0, 9, 20, 27, 40, 60, 84, 120]); r = R + .00070 * np.clip(1 - (np.degrees(th) / 28) ** 2, 0, None) ** .9
    ph = np.linspace(0, 2 * np.pi, segs, endpoint=False); v = [(0, -r[0], 0)]; an = [0.]; az = [0.]
    for a, q in zip(th[1:], r[1:]): v += [(q * np.sin(a) * np.cos(p), -q * np.cos(a), q * np.sin(a) * np.sin(p)) for p in ph]; an += [a] * segs; az += list(ph)
    t = [(0, 1 + k, 1 + (k + 1) % segs) for k in range(segs)]
    for i in range(len(th) - 2):
        for k in range(segs): a, b = 1 + i * segs + k, 1 + i * segs + (k + 1) % segs; t += [(a, a + segs, b + segs), (a, b + segs, b)]
    return np.array(v), np.array(t, np.int32), np.array(an), np.array(az)

IRIS = 24.6                                                         # degrees from the pole to the edge of the iris: 12.6 mm across in the world
def eye_colour(an, az, seed=0):
    """pale grey-green iris with a dark ring, small pupil, yellowed bloodshot white (linear rgb)"""
    d = np.degrees(an); ca, sa = np.cos(az), np.sin(az); n = noise(np.c_[ca * 9, sa * 9, d * .12], 5 + seed); f = noise(np.c_[ca * 24, sa * 24, d * .05], 8 + seed)
    white = np.array([.56, .49, .37]) * (1 - .42 * ss((d - 34) / 42))[:, None] * (1 + .08 * noise(np.c_[ca * 3, sa * 3, d * .05], 4 + seed))[:, None]; q = np.c_[ca * 12, sa * 12, d * .040] + .42 * noise(np.c_[ca * 16, sa * 16, d * .16], 11 + seed)[:, None]
    v = np.maximum(gauss(noise(q, 3 + seed) / .060), .75 * gauss(noise(q * (1.9, 1.9, 1.5) + 5, 17 + seed) / .075)) * ss((d - 29) / 20) * np.clip(.45 + .75 * ss((noise(np.c_[ca * 4, sa * 4, d * .02], 13 + seed) + .15) / .4), 0, 1); white = white * (1 - v[:, None] * np.array([.16, .60, .62])) * (1 - np.clip(.9 * ss((d - 38) / 24), 0, 1)[:, None] * np.array([.12, .42, .44]))
    iris = np.array([.30, .40, .335]) * (1 + .38 * f + .16 * n)[:, None]; iris = iris * (1 + np.array([.42, .16, -.20]) * (ss((14.5 - d) / 6) * (.6 + .5 * n))[:, None]); rim = IRIS + .7 * noise(np.c_[ca * 3, sa * 3, 0 * d], 21 + seed); iris = iris * (1 - .86 * ss((d - rim + 4.6) / 4.2))[:, None]
    c = iris + (white - iris) * ss((d - rim + .2) / 2.4)[:, None]; return c * (1 - .985 * ss((8.6 + .5 * n - d) / 1.2))[:, None]

def eyes(level="hi", look=(0., 3.5)):
    """look: degrees to his left, degrees up"""
    from posing import rot
    out = []
    for i, s in enumerate((1, -1)):
        v, t, an, az = eye_ball(level == "hi"); M = rot((0, 0, 1), look[0]) @ rot((1, 0, 0), -look[1]); uv = np.stack([an * np.cos(az), an * np.sin(az)], -1) * BALL * design.HEAD_K
        out.append(dict(name=("eyeL", "eyeR")[i], bone="Head", co=v @ M.T + EYE * (s, 1, 1), tris=t, uv=uv[t], isl=np.full(len(t), ("eyeL", "eyeR")[i]), col=eye_colour(an, az, 7 * i)))
    return out

# ---------------------------------------------------------------- teeth, gums, tongue
ARC = dict(a=.0308, b=.0375, y=-.1408); LOW_BACK, LOW_UP = .0058, .0016          # how far behind and above the drawn heights the lower row stands
def arch(x, up=True, inn=0.):
    """front of the tooth row seen from above; the lower row stands a little behind the upper one"""
    a, b, y = ARC["a"] - inn - (0 if up else .0016), ARC["b"] - inn, ARC["y"] + inn + (0 if up else LOW_BACK); return y + b * (1 - np.sqrt(np.clip(1 - (np.asarray(x) / a) ** 2, 0, 1)))
def arch_path(up, n=2000):
    t = np.linspace(-1.32, 1.32, n); a, b, y = ARC["a"] - (0 if up else .0016), ARC["b"], ARC["y"] + (0 if up else LOW_BACK); p = np.c_[a * np.sin(t), y + b * (1 - np.cos(t))]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return l - np.interp(0, t, l), p
# from the middle outwards; way along the row, width, gum line z, edge z, thickness, then crookedness: roll, turn, lean (degrees), slope of the edge, kind ("" whole, "chip", "stump")
UPPER_ROW = [(.0050, .0096, 1.5118, 1.4990, .0070, -2, 5, 0, .05, ""), (.0143, .0078, 1.5122, 1.5012, .0062, 5, -13, 3, .10, ""), (.0227, .0082, 1.5135, 1.5004, .0076, -4, 7, -2, .03, ""), (.0312, .0072, 1.5140, 1.5043, .0080, 3, -5, 0, .06, "chip"), (.0390, .0072, 1.5145, 1.5046, .0085, -2, 6, 0, .0, ""), (.0484, .0098, 1.5150, 1.5062, .0095, 0, 0, 0, .0, ""),
             (-.0048, .0091, 1.5120, 1.5001, .0068, 3, -4, 2, .12, "chip"), (-.0141, .0080, 1.5118, 1.4998, .0062, -6, 11, -2, .04, ""), (-.0228, .0080, 1.5128, 1.5015, .0076, 3, -8, 0, .05, ""), (-.0312, .0062, 1.5140, 1.5092, .0072, 4, 10, 0, .30, "stump"), (-.0392, .0074, 1.5140, 1.5045, .0085, 2, -4, 0, .0, ""), (-.0486, .0098, 1.5145, 1.5055, .0095, 0, 0, 0, .0, "")]
LOWER_ROW = [(.0030, .0056, 1.4850, 1.4941, .0056, 4, -12, 0, .08, ""), (.0092, .0060, 1.4850, 1.4934, .0056, -6, 14, 3, .05, ""), (.0162, .0068, 1.4855, 1.4949, .0066, 3, -6, 0, .10, ""), (.0240, .0070, 1.4865, 1.4951, .0076, 0, 5, 0, .0, ""), (.0318, .0074, 1.4875, 1.4958, .0085, 0, 0, 0, .0, ""), (.0410, .0098, 1.4885, 1.4972, .0090, 0, 0, 0, .0, ""),
             (-.0031, .0057, 1.4850, 1.4936, .0056, -5, 9, 2, .12, ""), (-.0095, .0060, 1.4850, 1.4943, .0056, 7, -10, 0, .05, ""), (-.0166, .0068, 1.4858, 1.4952, .0066, -3, 8, 0, .06, ""), (-.0242, .0070, 1.4865, 1.4946, .0076, 0, -6, 0, .0, "chip"), (-.0400, .0098, 1.4885, 1.4970, .0090, 0, 0, 0, .0, "")]

def tooth(q, up, seed, hi=True):
    """one old tooth from inside the gum to its worn edge: v along it, a round it (0 = his left side, 90 = towards the lips)"""
    from posing import rot
    s0, wide, gz, ez, thick, roll, turn, lean, slope, kind = q; gz, ez = (gz, ez) if up else (gz + LOW_UP, ez + LOW_UP); l, p = arch_path(up); H = abs(ez - gz); sg = -1. if up else 1.; deep = .0032
    v = np.r_[np.linspace(-deep / H, 0, 6)[:-1], np.linspace(0, 1, 34)] if hi else np.array([-.08, .55, 1.] if up else [-.05, 1.]); n = 56 if hi else 6 if up else 5; a = np.linspace(0, 2 * np.pi, n, endpoint=False) + (0 if hi else np.pi / 6 if up else np.pi / 2); ca, sa = np.cos(a), np.sin(a); V = []; S = []
    k = kind == "stump"
    for h in v:
        e = np.clip((h - .90) / .10, 0, 1); w = wide / 2 * np.interp(h, [-.3, 0, .35, .75, .93, 1], [.70, .86, .96, 1., .99, .94]); d = thick / 2 * np.interp(h, [-.3, 0, .3, .7, 1], [.95, 1., .86, .58, .36]); fw, fd = .56, .78          # squarish seen from below, flat face
        px = w * np.sign(ca) * np.abs(ca) ** fw; py = -d * np.sign(sa) * np.abs(sa) ** fd; bulge = -.00055 * np.sin(np.clip(h, 0, 1) * np.pi * .9)
        cut = slope * (px / wide + .5) + (.05 * noise(np.c_[px * 500, py * 300, 0 * px], seed) if hi else 0)
        if kind == "chip": cut = cut + .30 * ss((px / wide * (1 if seed % 2 else -1) - .02) / .30)
        if k: cut = cut + .12 * noise(np.c_[px * 420, py * 420, 0 * px + 3], seed + 5)
        z = np.minimum(h, 1 - np.clip(cut, 0, .8)); V.append(np.c_[px, py + bulge + thick / 2, sg * H * z]); S.append(np.full(n, h))
    m = len(v); V = np.concatenate(V + [V[-1].mean(0)[None]]); S = np.r_[np.concatenate(S), 1.]
    if hi: V[:, 1] += .00010 * noise(V * (900, 200, 70) + seed, seed + 3) + (.00016 * noise(V * (260, 260, 260), seed + 4)); V[:, 0] *= 1 + .035 * noise(np.c_[S * 5, 0 * S + seed, np.sign(V[:, 0])], seed + 9)
    t = []; uv = []; g = design.HEAD_K; per = np.r_[0, np.cumsum(np.full(n, 1 / n))] * (wide + thick) * 1.7 * g
    for i in range(m - 1):
        for j in range(n):
            p0, p1, p2, p3 = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j; U = [(per[j], v[i] * H * g), (per[j + 1], v[i] * H * g), (per[j + 1], v[i + 1] * H * g), (per[j], v[i + 1] * H * g)]; t += [(p0, p1, p2), (p0, p2, p3)]; uv += [(U[0], U[1], U[2]), (U[0], U[2], U[3])]
    b = (m - 1) * n; o = np.c_[ca * wide * .40, sa * thick * .2] * g + (.5 * per[-1], H * g + thick * .3 * g)
    if hi:
        for j in range(n): t.append((b + j, b + (j + 1) % n, len(V) - 1)); uv.append((o[j], o[(j + 1) % n], o.mean(0)))
    else:
        for j in range(1, n - 1): t.append((b, b + j, b + j + 1)); uv.append((o[0], o[j], o[j + 1]))
        V = V[:-1]; S = S[:-1]
    t = np.array(t, np.int32); uv = np.array(uv)
    P0 = np.array([np.interp(s0, l, p[:, 0]), np.interp(s0, l, p[:, 1])]); T = np.array([np.interp(s0 + e, l, p[:, i]) - np.interp(s0 - e, l, p[:, i]) for i in (0, 1) for e in (.001,)]); th = np.degrees(np.arctan2(T[1], T[0])); M = rot((0, 0, 1), th + turn) @ rot((0, 1, 0), roll) @ rot((1, 0, 0), lean * -sg); X = V @ M.T + (P0[0], P0[1], gz)
    f = X[t]; nn = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]); mid = X.mean(0)
    if ((f.mean(1) - mid) * nn).sum() < 0: t = t[:, ::-1]; uv = uv[:, ::-1]
    c = np.array([.40, .31, .17]) * (1 + .14 * noise(V * (420, 420, 60) + seed, seed + 6))[:, None] * (.92 + .16 * ((seed * 37) % 10) / 10); c = c + (np.array([.17, .095, .035]) - c) * np.clip(ss((.50 - S + .20 * noise(V * (330, 330, 120), seed + 7)) / .50), 0, 1)[:, None] * .85; side = ss((np.abs(V[:, 0]) / wide - .30) / .18); c = c + (np.array([.075, .040, .018]) - c) * (side * .75)[:, None]
    c = c + (np.array([.10, .058, .024]) - c) * (ss((noise(V * (900, 900, 90) + 9 * seed, seed + 8) - .28) / .35) * .55)[:, None]; back = ss(V[:, 1] / thick * 1.6 - .35); c = c * (1 - .8 * back)[:, None]
    if k: c = c * (.45, .36, .32)
    return X, t, uv, c

def gum(row, up, hi=True):
    """the gum: a rounded band along the row that swells round every tooth and rises in points between them"""
    l, p = arch_path(up); sg = 1. if up else -1.; q = sorted(row); s0 = np.array([a[0] for a in q]); gz = np.array([a[2] for a in q]) + (0 if up else LOW_UP); n, m = (420, 34) if hi else (2 * len(q) + 5, 3 if up else 2); s = np.linspace(s0[0] - .007, s0[-1] + .007, n) if hi else np.sort(np.r_[s0, (s0[1:] + s0[:-1]) / 2, np.linspace(s0[0] - .007, s0[0] - .002, 3), np.linspace(s0[-1] + .002, s0[-1] + .007, 3)])[:n]; n = len(s)
    base = np.interp(s, s0, gz); wd = np.array([a[1] for a in q]); k = np.abs(s[:, None] - s0[None]).argmin(1); r = np.clip((s - s0[k]) / (wd[k] / 2), -1.6, 1.6); base = CubicSpline(s0, gz)(np.clip(s, s0[0], s0[-1])) * .5 + base * .5; edge = base - sg * .0024 * np.clip(np.abs(r), 0, 1.15) ** 2.6; root = gauss(r / .75)
    X, Y = np.interp(s, l, p[:, 0]), np.interp(s, l, p[:, 1]); T = unit(np.c_[np.gradient(X, s), np.gradient(Y, s)]); N = np.c_[T[:, 1], -T[:, 0]]          # outwards, towards the lips
    w = np.linspace(0, 1, m) if hi else np.array([.38, .62, 1.])[-m:]; prof = np.array([(-.0066, .0008), (.0001, -.0002), (.0011, .0008), (.0010, .0022), (.0000, .0045), (-.0018, .0064)]); lw = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; lw /= lw[-1]; po, pz = np.interp(w, lw, prof[:, 0]), np.interp(w, lw, prof[:, 1])
    out = po[None] + (.0010 * (root - .4))[:, None] * ss(pz / .003)[None]; V = np.stack([X[:, None] + N[:, :1] * out, Y[:, None] + N[:, 1:] * out, edge[:, None] + sg * pz[None]], -1).reshape(-1, 3)
    if hi: V += .00022 * np.stack([noise(V * 300, 80 + j) for j in range(3)], 1)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij"); a = (i * m + j).ravel(); t = np.concatenate([np.stack([a, a + m, a + m + 1], 1), np.stack([a, a + m + 1, a + 1], 1)]).astype(np.int32); g = design.HEAD_K; uv = np.stack([np.repeat(s, m), np.tile(w * .018, n)], 1) * g; f = V[t[len(t) // 4]]; nn = np.cross(f[1] - f[0], f[2] - f[0])
    fc = V[t]; nn = np.cross(fc[:, 1] - fc[:, 0], fc[:, 2] - fc[:, 0]); outw = np.c_[np.repeat(N, m, 0), np.zeros(n * m)][t[:, 0]]
    if (nn * outw).sum() < 0: t = t[:, ::-1]
    c = np.array([.135, .040, .030]) * (1 + .35 * noise(V * 300, 85))[:, None]; W_ = np.tile(w, n); c = c * (1 - .55 * ss((.30 - W_) / .15))[:, None]; return V, t, uv[t], c

def tongue(hi=True):
    m, n = (70, 48) if hi else (6, 6); v = np.linspace(0, 1, m); a = np.linspace(-np.pi, np.pi, n, endpoint=False); y = np.interp(v, [0, .05, .2, .5, 1], [-.1268, -.1262, -.1210, -.1060, -.0820]); top = np.interp(v, [0, .05, .2, .5, 1], [1.4880, 1.4902, 1.4930, 1.4962, 1.4970]); w = np.interp(v, [0, .05, .2, .5, 1], [.0010, .0060, .0120, .0165, .0180]); th = np.interp(v, [0, .05, .2, .5, 1], [.0004, .0022, .0050, .0080, .0100])
    x = w[:, None] * np.sin(a)[None]; z = top[:, None] - th[:, None] * (1 - np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .7)[None] - (.0012 * np.exp(-(np.sin(a) / .14) ** 2) * (np.cos(a) > 0))[None] * ss(v / .15)[:, None]; V = np.stack([x, np.repeat(y[:, None], n, 1), z], -1).reshape(-1, 3)
    if hi: V[:, 2] += .00030 * noise(V * 380, 90)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij"); p, q = (i * n + j).ravel(), (i * n + (j + 1) % n).ravel(); t = np.concatenate([np.stack([p, q, q + n], 1), np.stack([p, q + n, p + n], 1)]); U = np.stack([np.repeat(v * .05, n), np.tile(np.arange(n) / n * .06, m)], 1); uv = U[t]; w_ = uv[:, :, 1].max(1) - uv[:, :, 1].min(1) > .03; uv[w_, :, 1] = np.where(uv[w_, :, 1] < .03, uv[w_, :, 1] + .06, uv[w_, :, 1])
    fc = V[t]; nn = np.cross(fc[:, 1] - fc[:, 0], fc[:, 2] - fc[:, 0])
    if ((fc.mean(1) - V.mean(0)) * nn).sum() < 0: t = t[:, ::-1]; uv = uv[:, ::-1]
    return V, t.astype(np.int32), uv * design.HEAD_K, np.array([.085, .030, .026]) * (1 + .3 * noise(V * 260, 91))[:, None]

def teeth(level="hi"):
    """named parts in head space; jaw = 1 for what belongs to the lower jaw"""
    hi = level == "hi"; out = []
    def add(name, X, t, uv, c, low, isl=None): out.append(dict(name=name, bone="Head", co=X, tris=t, uv=uv, isl=np.full(len(t), isl or name), col=np.clip(c, .004, .75), jaw=np.full(len(X), float(low))))
    for i, q in enumerate(UPPER_ROW): add("up%02d" % i, *tooth(q, True, 20 + i, hi), 0)
    for i, q in enumerate(LOWER_ROW): add("lo%02d" % i, *tooth(q, False, 50 + i, hi), 1)
    add("gum_up", *gum(UPPER_ROW, True, hi), 0); add("gum_lo", *gum(LOWER_ROW, False, hi), 1); add("tongue", *tongue(hi), 1); return out

def build(level="hi"): return eyes(level) + teeth(level)

def join(parts):
    """one mesh of many parts in the form of ref/jailor/iron.py: co, tris, W, part (per point), names, uv, isl (ids per triangle), islands, col, and jaw"""
    n = np.cumsum([0] + [len(p["co"]) for p in parts]); W = np.zeros((n[-1], len(body.NAMES)), np.float32); W[:, body.IX["Head"]] = 1; isl = np.concatenate([p["isl"] for p in parts]); names, ids = np.unique(isl, return_inverse=True)
    return dict(co=np.concatenate([p["co"] for p in parts]).astype(np.float32), tris=np.concatenate([p["tris"] + a for p, a in zip(parts, n)]).astype(np.int32), W=W, part=np.repeat(np.arange(len(parts)), np.diff(n)).astype(np.int16), names=np.array([p["name"] for p in parts]), uv=np.concatenate([p["uv"] for p in parts]).astype(np.float32), isl=ids.ravel().astype(np.int16), islands=names, col=np.concatenate([p["col"] for p in parts]).astype(np.float32), jaw=np.concatenate([p.get("jaw", np.zeros(len(p["co"]))) for p in parts]).astype(np.float32))


# ---------------------------------------------------------------- nose, cheeks, brow
WAX = [((.0006, -.1598, 1.5388), (.0137, .0138, .0124)), ((-.0010, -.1560, 1.5440), (.0092, .0120, .0100)), ((.0114, -.1518, 1.5362), (.0067, .0098, .0082)), ((-.0111, -.1514, 1.5370), (.0063, .0096, .0078))]          # lumps of the kneaded wax: middles and half sizes
def wax_body(p, k=.0026):
    """depth inside the melted-together lumps, metres, and the way out"""
    D = []; G = []
    for c, r in WAX: v = (p - c) / r; l = np.maximum(np.linalg.norm(v, axis=1), 1e-3); g = v / r; m = np.maximum(np.linalg.norm(g, axis=1), 1e-6); D.append(l * (1 - l) / m); G.append(g / m[:, None])
    D = np.array(D); w = np.exp((D - D.max(0)) / k); s_ = w.sum(0); return D.max(0) + k * np.log(s_) - .0004, unit((np.array(G) * w[:, :, None]).sum(0) / s_[:, None])
def nose(c):
    g, inf = c.grab, c.inflate; r0 = c.co.copy()
    # his own: long, bony, a hump in the middle, the end sinking with age
    g((0, -.150, 1.5640), (.0115, .020, .0135), (.0008, -.0054, 0), sym=False); g((0, -.158, 1.5520), (.0130, .022, .0125), (.0004, -.0066, .0006), sym=False); inf((.0095, -.143, 1.5620), (.0060, .012, .0120), -.0012)
    g((0, -.164, 1.5380), (.0240, .026, .0170), (0, -.0010, -.0024), sym=False); inf((.0160, -.1480, 1.5355), (.0105, .014, .0110), .0008); g((.0165, -.147, 1.5350), (.011, .014, .011), (.0002, .0004, .0004)); c.soften(r0, .0014)
    # the wax: a lump kneaded over the end and the wings of it, uneven, with the flats of a thumb
    c.recalc(); keep = (1 - c.nostril) * ss((-.1405 - c.co[:, 1]) / .006) * (np.linalg.norm(c.co - (0, -.155, 1.539), axis=1) < .030); m = np.zeros(len(keep)); d, _ = wax_body(c.co); c.melt(keep * ss((d + .0030) / .0015), 90, .65); c.recalc()          # the grooves beside the wings are filled first
    for i in range(5):
        p = c.co; d, out = wax_body(p + .0016 * np.stack([noise(p * 95, 31 + j) for j in range(3)], 1) * (1, .5, 1)); d = d + .0011 * noise(p * 78, 35) + .00045 * noise(p * 210, 36)
        for q, n, k in (((.0085, -.1712, 1.5450), (.52, -.80, .32), .0010), ((-.0075, -.1715, 1.5335), (-.42, -.86, -.26), .0012), ((.0010, -.1665, 1.5492), (.10, -.62, .78), .0010)): n = unit(np.array(n)[None])[0]; d = np.minimum(d, k - (p - q) @ n)          # flats
        h = np.clip(.0012 * np.log1p(np.exp(np.clip(d / .0012, -30, 30))) , 0, .006) * keep * (d > -.004); h = np.where(i > 0, np.maximum(d, 0) * keep, h); nb = c.broad(16); c.co = p + nb * np.clip(h * .8 / np.maximum((nb * out).sum(1), .45), 0, .004)[:, None]; m = np.maximum(m, ss(h / .0006)); c.melt(keep * m, 3, .55, even=True); c.recalc()
    c.wax = m * keep; c.melt(np.clip(4 * c.nostril * (1 - c.nostril), 0, 1), 14, .6); return c
def edge(c):
    """the wax stands a little proud of the skin along its worn edge"""
    from makeup import makeup
    c.recalc(); d = makeup(c.r0, c.co)["nose"]; k = 1 - c.nostril; c.co += c.n * ((.00062 * ss(d / .0011) - .00022 * gauss((d + .0006) / .0007)) * k)[:, None]; return c

FOLD = np.array([(.0180, 1.5435), (.0262, 1.5400), (.0360, 1.5325), (.0440, 1.5225), (.0472, 1.5115), (.0462, 1.4990), (.0420, 1.4880)])          # from the nose round the corner of the mouth, seen from the front
def cheeks(c):
    """the grin pushes the cheeks up into two round apples; the skin breaks along the fold beside them"""
    g, inf = c.grab, c.inflate; F, T = c.front, c.turned; r0 = c.co.copy()
    inf((.0365, -.124, 1.5470), (.0230, .030, .0190), .0060); g((.0380, -.125, 1.5450), (.022, .026, .018), (.0004, -.0014, .0036)); g((.0490, -.110, 1.5510), (.022, .030, .018), (0, -.0012, .0006)); c.soften(r0, .0030)
    c.drapes(F(FOLD), .0040, .0110, .0034, .0085, w=.0017, taper=(.14, .42), sharp=.0011, R=.92)
    c.drapes(T([(49, 1.5400), (54, 1.5290), (56.5, 1.5150), (54, 1.4990), (48, 1.4850)]), .0018, .0080, .0026, .0075, w=.0019, taper=(.35, .45), sharp=.0006, L=1.0, R=.75)
    c.drapes(T([(64, 1.5330), (67, 1.5200), (67, 1.5040), (62, 1.4880)]), .0010, .0070, .0018, .0070, w=.0022, taper=(.4, .5), sharp=.0003, L=.6, R=1.0)
    # chin: a ball of muscle, a crease under the lower lip
    c.fold(F([(-.0210, 1.4800), (-.0110, 1.4795), (0, 1.4790), (.0110, 1.4797), (.0210, 1.4808)]), .0046, .0022, lip=.12, taper=(.3, .3)); return c

def arc(c): return np.arctan2(c.co[:, 0], -c.co[:, 1] - .055) * .085          # way round the head from the middle of the face, metres
def pleats(c, phase, along, amp, env, pitch, seed=0, w=.15, roll=.55, freq=60, low=.15):
    """a set of skin folds side by side: soft rolls with sharp uneven valleys where the phase is a whole number"""
    w = np.maximum(w, 1.45 * c.gap / pitch); amp = amp * np.minimum(1, 1.6 * .15 / w); k = np.round(phase); f = phase - k; st = np.clip(.72 + 1.0 * noise(np.c_[along * freq, k * 7.3 + seed, 0 * k], seed) + .35 * noise(np.c_[k * 3.7, 0 * k + seed, 0 * k + 5], seed + 1), low, 1.35)
    h = roll * np.sin(np.pi * f) ** 2 * (.6 + .4 * st) - st * np.exp(-(np.abs(f) / w) ** 1.5); c.co += c.nb * (amp * env * h)[:, None]; return st * np.exp(-(np.abs(f) / w) ** 1.5) * env

def brow(c):
    F = c.front; r0 = c.co.copy(); g = c.grab
    g((.0145, -.146, 1.5900), (.0165, .022, .0130), (-.0020, -.0036, -.0046)); g((-.0125, -.146, 1.5900), (.0120, .020, .0110), (.0004, -.0008, -.0008), sym=False); g((.0400, -.128, 1.5930), (.018, .024, .0140), (.0004, -.0010, .0022)); g((.0420, -.128, 1.5930), (.018, .024, .0120), (0, -.0006, .0014), sym=False); c.soften(r0, .0018)
    c.fold(F([(.0052, 1.5810), (.0066, 1.5900), (.0082, 1.6035)]), .0024, .0024, lip=.45, taper=(.35, .5), seed=3); c.fold(F([(-.0058, 1.5815), (-.0074, 1.5905), (-.0076, 1.6010)]), .0022, .0018, lip=.45, taper=(.35, .5), seed=4)
    c.fold(F([(.0135, 1.5850), (.0152, 1.5930), (.0160, 1.6000)]), .0016, .0008, lip=.4, taper=(.4, .5), seed=6); c.fold(F([(-.0120, 1.5775), (-.0020, 1.5792), (.0100, 1.5772)]), .0018, .0014, lip=.4, taper=(.35, .35), seed=5); c.fold(F([(-.0090, 1.5735), (.0010, 1.5748), (.0085, 1.5730)]), .0014, .0008, lip=.4, taper=(.35, .35), seed=7)
    # five deep uneven lines across the forehead
    c.nb = c.broad(10); s = arc(c); z = c.co[:, 2]; bend = .0030 * np.cos(np.clip(s / .0235, -2.1, 2.1) * np.pi / 1.0 + np.pi) * ss((1.650 - z) / .04) - .0050 * np.clip(np.abs(s) - .030, 0, None) / .02; zz = z - bend - .0022 * noise(np.c_[s * 34, z * 26, 0 * z], 11) - .0004 * noise(np.c_[s * 80, z * 30, 0 * z], 12)
    ph = np.interp(zz, [1.600, 1.6090, 1.6175, 1.6268, 1.6368, 1.6470, 1.6580], [0, 1, 2, 3, 4, 5, 6.1]); env = ss((zz - 1.6030) / .006) * ss((1.6540 - zz) / .008) * ss((.060 - np.abs(s) - .008 * noise(np.c_[ph * .9, 0 * s, 0 * s], 13)) / .022) * (c.co[:, 1] < -.05); c.mark("wrinkle", np.arange(len(s)), pleats(c, ph, s, .00135, env, .0092, 20, w=.14)); return c

def eyeskin(c):
    """hoods over the lids, bags under them, crow's feet"""
    F = c.front
    c.drapes(F([(.0165, 1.5795), (.0215, 1.5822), (.0290, 1.5832), (.0360, 1.5815), (.0415, 1.5770), (.0450, 1.5700)]), .0026, .0062, .0004, .0024, w=.0009, taper=(.25, .30), sharp=.0007, L=.8, R=1.1)          # the brow's loose skin lies on the lid
    c.drapes(F([(.0170, 1.5655), (.0215, 1.5600), (.0290, 1.5568), (.0375, 1.5575), (.0440, 1.5625)]), .0020, .0050, .0012, .0050, w=.0010, taper=(.22, .40), sharp=.0007, R=1.15)                              # bag, pushed up by the cheek
    c.nb = c.broad(8)
    for s in (1, -1):
        E = EYE * (s, 1, 1); v = c.co - E; q = v[:, 0] * s; low = np.interp(q, LOWER[:, 0], LOWER[:, 1]); d = low - v[:, 2] + .0006 * noise(c.co * 160, 14 + s); env = ss((d - .0012) / .001) * ss((.0085 - d) / .003) * ss((.0125 - np.abs(q)) / .006) * (v[:, 1] < -.002); c.mark("wrinkle", np.arange(len(q)), .7 * pleats(c, d / .0024 + .5, q, .00040, env, .0024, 30 + s, w=.20, freq=130))
        a0 = (EYE[0] + .0125); O = np.array([np.arctan2(a0, -EYE[1] - .055 + .006) * .085, EYE[2] + .0005]); p = np.c_[arc(c) * s, c.co[:, 2]] - O; rho = np.linalg.norm(p, axis=1); al = np.degrees(np.arctan2(p[:, 1], p[:, 0])) + 16 * noise(np.c_[p * 60, 0 * rho + s], 15) * ss(rho / .02); L = .026 + .010 * noise(np.c_[np.round(al / 17) * 5.1, 0 * al + s, 0 * al], 16)
        env = ss((rho - .0025) / .005) * ss((L - rho) / .014) * ss((60 - np.abs(al - 8)) / 18) * (np.abs(c.co[:, 0]) > .03) * (c.co[:, 0] * s > 0); c.mark("wrinkle", np.arange(len(q)), pleats(c, al / 17., rho, .00095 * ss(rho / .014), env, np.maximum(rho * .297, .0006), 40 + s, w=.15, freq=70))
    return c

def ears(c):
    """old ears: they have grown a little, the lobes hang, they stand out"""
    from scipy.interpolate import RBFInterpolator
    x, y, z = c.r0.T; sg = np.sign(x); q = np.c_[(y + .036) / .0370, (z - 1.550) / .0480]; rr = np.linalg.norm(q, axis=1); ax = np.abs(x); ring = np.nonzero((rr > 1.0) & (rr < 1.35) & (ax > .05))[0]; ring = ring[::max(len(ring) // 700, 1)]; m = np.nonzero((rr < 1.05) & (ax > .055))[0]
    e = np.zeros(len(x)); e[m] = ss((ax[m] - RBFInterpolator(q[ring], ax[ring], smoothing=1e-3)(q[m]) - .0008) / .0042) * ss((1.05 - rr[m]) / .12); c.mark("ear", np.arange(len(x)), e); O = np.array([.0745 * NARROW, -.052, 1.553]); m1 = np.c_[sg, sg * 0 + 1, sg * 0 + 1]
    v = c.co * m1 - O; q = v * (1.0, 1.05, 1.04); a = np.radians(9 + 4 * (x > 0)); back = np.maximum(q[:, 1], 0); q = np.c_[q[:, 0] + back * np.sin(a), q[:, 1] - back * (1 - np.cos(a)), q[:, 2] - .0050 * ss((-q[:, 2] - .016) / .016)]; c.co += ((q + O) * m1 - c.co) * e[:, None]; return c

def neck(c):
    g, inf = c.grab, c.inflate; r0 = c.co.copy()
    g((0, -.090, 1.4490), (.032, .044, .020), (0, .0010, -.0085), sym=False); inf((0, -.072, 1.4420), (.020, .026, .020), .0040, sym=False); g((.0390, -.090, 1.4640), (.022, .036, .018), (.0004, 0, -.0036)); inf((0, -.080, 1.4300), (.012, .022, .015), .0040, sym=False); c.soften(r0, .0035)
    for s in (1, -1):          # two cords of slack skin from the chin, the big neck muscles behind them
        for P, w, h in (([(.0090, -.108, 1.4500), (.0110, -.088, 1.4420), (.0135, -.074, 1.4250), (.0160, -.068, 1.4000)], .0058, .0030), ([(.0480, -.026, 1.4900), (.0400, -.046, 1.4500), (.0260, -.060, 1.4150), (.0180, -.064, 1.3900)], .0080, .0034)): c.fold(np.array(P) * (s, 1, 1), w, -h * (1 if s > 0 else .8), lip=.30, taper=(.25, .15), seed=40 + s)
    c.nb = c.broad(10); z = c.co[:, 2]; a = np.arctan2(c.co[:, 0], -c.co[:, 1] - .035); zz = z + .010 * np.cos(a) + .0030 * noise(np.c_[a * 2.2, z * 20, 0 * z], 17); env = ss((1.4560 - zz) / .006) * ss((zz - 1.400) / .012) * ss((1.9 - np.abs(a)) / .7); c.mark("wrinkle", np.arange(len(z)), .8 * pleats(c, (zz - 1.400) / .0145, a * .05, .00085, env, .0145, 50, w=.13, freq=40)); return c

def life(c):
    """nobody is symmetrical, no skin is smooth"""
    x, y, z = c.co.T; f = ss((-.065 - y) / .05); c.co[:, 0] += f * .0012 * ss((1.545 - z) / .05); c.co[:, 2] += f * (.018 * x * ss((z - 1.585) / .015))
    c.nb = c.broad(8); r = c.r0; lid = ss((np.minimum(np.linalg.norm(c.co - EYE, axis=1), np.linalg.norm(c.co - EYE * M_, axis=1)) - .0135) / .006); lip = 1 - c.near_lip; c.co += c.nb * (lid * lip * (.00080 * lumps(r, 38, 83) + .00032 * lumps(r, 90, 84)) * ss((z - 1.40) / .03))[:, None]; return c

def red(c):
    """the lips themselves: a soft border, thin dry skin with a few upright cracks, pulled flat over the teeth"""
    r = c.r0; x, y, z = r.T; f = (np.abs(x) < CORNER + .001) * (y < -.126) * ss((CORNER + .001 - np.abs(x)) / .006); c.nb = c.broad(4); d = c.dz; top = c.side > 0; b = np.where(top, .0082, .0094) + .0006 * noise(np.c_[x * 130, top * 5., 0 * x], 71); some = .35 + .8 * ss(noise(np.c_[x * 60, top * 9., 0 * x], 72) + .5)
    c.co += c.nb * (f * some * (.00026 * gauss((d - b) / .0012) - .00012 * gauss((d - b + .0026) / .0016)))[:, None]; n = noise(np.c_[x * 260, z * 50, y * 50] + .25 * noise(r * 150, 76)[:, None], 75); k = ss(noise(np.c_[x * 85, top * 3., 0 * x], 77) * 1.6 + .35); c.co -= c.nb * (f * ss((b - d) / .0015) * k * (.00040 * gauss(n / .17)))[:, None]
    for px, top, ln, dp in ((-.0245, 1.5225, .008, .0005), (-.0150, 1.5215, .006, .00028), (-.0112, 1.5230, .009, .00045), (.0065, 1.5205, .006, .0003), (.0172, 1.5240, .010, .0005), (.0212, 1.5225, .006, .0003)): c.fold(c.front([(px, top - ln), (px * .985, top - ln * .5), (px * .95, top + .0005)]), .0013, dp, lip=.45, taper=(.35, .6), seed=int(px * 1e4) + 400)
    c.fold(c.front([(-.0190, 1.4850), (-.0080, 1.4838), (.0020, 1.4836), (.0120, 1.4845), (.0210, 1.4862)]), .0020, .0006, lip=.2, taper=(.35, .35), seed=95); return c

def skin(c):
    """the hollow cheek and the jaw have gone to long soft pleats, the chin is pitted, fine leather lines everywhere the mesh can carry them"""
    r = c.r0; p = c.co; x, y, z = p.T; u = arc(c); side = ss((np.abs(u) - .044) / .012) * ss((1.548 - z) / .018) * ss((z - 1.440) / .02) * ss((-.010 - y) / .03) * (1 - np.clip(c.masks["ear"] * 2, 0, 1)); g = lambda n, w: gauss(n / w); c.nb = c.broad(10)
    q = np.c_[(np.abs(u) + .40 * (z - 1.52)) * 95, (z - .3 * np.abs(u)) * 22, np.sign(u)] + .30 * noise(p * 42, 71)[:, None]; a = g(noise(q, 72), .16); b = g(noise(q * (2.1, 2.4, 1) + 31, 73), .18); c.co -= c.nb * (side * (.00100 * (a - .3) + .00040 * b) * (.35 + .9 * ss((noise(p * 30, 74) + .3) / .6)))[:, None]
    ball = gauss(c.ball((0, -.150, 1.4620), (.020, .03, .013))); c.co += c.nb * (ball * (.00055 * noise(p * 150, 82) + .0006 * noise(p * 75, 85)))[:, None]
    lid = ss((np.minimum(np.linalg.norm(p - EYE, axis=1), np.linalg.norm(p - EYE * M_, axis=1)) - .0135) / .006) * (1 - c.near_lip); fine = ss((.0014 - c.gap) / .0006); n = g(noise(np.c_[u * 260, z * 200, y * 100] + .4 * noise(p * 100, 78)[:, None], 79), .16); c.co -= c.nb * (lid * fine * .00012 * n * ss((-.03 - y) / .04) * (1 - .7 * c.wax))[:, None]
    # the skull under thin skin: seams and shallow dents, a vein on each temple
    top = ss((z - 1.640) / .02); c.co += c.nb * (top * (.0012 * lumps(p, 17, 86) + .00045 * lumps(p, 48, 87)))[:, None]
    for P, h in (([(44, 1.6020), (52, 1.6100), (50, 1.6200), (57, 1.6300), (59, 1.6410), (70, 1.6480)], .00062), ([(51, 1.6215), (46, 1.6290), (43, 1.6400)], .0004), ([(-46, 1.6050), (-55, 1.6120), (-54, 1.6240), (-63, 1.6330), (-70, 1.6460)], .00055)): c.fold(c.turned(P), .0026, -h, lip=.15, taper=(.25, .4), seed=int(P[0][0]) + 200)
    return c

def clean(c):
    """where a fold is finer than the mesh can carry it breaks up into beads: these places are smoothed, the rest is left alone"""
    for _ in range(2): c.recalc(); d = ((c.L @ c.co - c.co) * c.n).sum(1); d = np.abs(d - c.L @ d) / np.maximum(c.gap, 5e-4); m = ss((d - .055) / .12) * (c.co[:, 2] > 1.40); [m := np.maximum(m, c.L @ m) for _ in range(2)]; c.melt(m, 3, .6)
    # skin folded over itself where two folds meet: smoothed until every triangle faces outwards again
    free = (c.near_lip < .05) & ~c.bag & (c.nostril < .02) & (c.masks["ear"] < .05) & (np.minimum(np.linalg.norm(c.co - EYE, axis=1), np.linalg.norm(c.co - EYE * M_, axis=1)) > .0175) & (c.co[:, 2] > 1.41)
    for i in range(6):
        c.recalc(); nb = c.broad(10); f = c.co[c.tris]; fn = unit(np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])); bad = (fn * nb[c.tris].sum(1)).sum(1) / 3 < .25; m = np.zeros(len(c.co)); m[c.tris[bad].ravel()] = 1; m *= free
        if not m.any(): break
        for _ in range(4): m = np.maximum(m, c.L @ m)
        c.melt(nd_smooth(c, m, 3) * free, 12, .6, even=True)
    print("  folded over:", int(bad.sum()), int((bad & free[c.tris].all(1)).sum()))
    # little knobs where a fold runs out on a lid: what stands off the smoothed lid by more than a hair is let down onto it
    e = np.minimum(np.linalg.norm(c.co - EYE, axis=1), np.linalg.norm(c.co - EYE * M_, axis=1)); zone = ss((.0205 - e) / .004) * (c.co[:, 1] < EYE[1] + .006) * (e > BALL + .0001); ax = np.abs(c.co[:, 0]); zone = zone * np.maximum(ss((ax - .031) / .004), ss((.0215 - ax) / .003)); was = c.co.copy(); c.melt(zone, 40, .6); c.recalc(); off = ((was - c.co) * c.n).sum(1); m = ss((np.abs(off) - .00013) / .00020)
    for _ in range(4): m = np.maximum(m, c.L @ m)
    c.co = was + (c.co - was) * (nd_smooth(c, m, 4) * (zone > 0))[:, None]; c.recalc(); corners(c, 25); return c

STAGES = [skull, grin, nose, cheeks, brow, lids, eyeskin, ears, neck, red, skin, life, clean, edge, seat]
def nd_smooth(c, m, it):
    m = m * 1.
    for _ in range(it): m = c.L @ m
    return m
def prepare(c):
    """what is what on the untouched head"""
    c.side, c.dz = lips(c); r = c.r0; c.recalc(); x, y, z = r.T; into = ((np.array([0, -.100, 1.505]) - r) * c.n).sum(1) > 0; c.bag = into & (np.abs(x) < .055) & (y > -.1475) & (y < -.040) & (np.abs(z - 1.508) < .036); c.jw = jaw_field(c)
    d = np.load(C + 'base_L3.npz'); q = d['loops'].reshape(-1, 4)[np.isin(d['face_set'], (2, 3))]; f = np.zeros(677442, bool); f[q] = True; c.socket = f[c.u]
    e = np.concatenate([c.tris[:, [0, 1]], c.tris[:, [1, 2]]]); l = np.linalg.norm(r[e[:, 0]] - r[e[:, 1]], axis=1); c.gap = np.bincount(e.ravel(), np.repeat(l, 2), len(r)) / np.maximum(np.bincount(e.ravel(), minlength=len(r)), 1)
    c.near_lip = np.exp(-(c.dz / .0085) ** 4) * (np.abs(x) < CORNER + .003) * (y < -.122); hole = ((np.array([.0085, -.148, 1.536]) * np.c_[np.sign(x), 0 * x + 1, 0 * x + 1] - r) * c.n).sum(1) > 0; d = np.linalg.norm((r - np.array([.0085, -.150, 1.5355]) * np.c_[np.sign(x), 0 * x + 1, 0 * x + 1]) / (.0085, .0110, .0090), axis=1); c.nostril = nd_smooth(c, hole & (d < 1), 6)

# ---------------------------------------------------------------- masks and preview colours
def masks(c):
    """what the painter needs: paint shapes in signed world metres, the rest 0..1"""
    from makeup import makeup
    r, p = c.r0, c.co; c.recalc(); x, y, z = r.T; M = {k: v for k, v in makeup(r, p).items()}
    s_ = p.copy()
    for _ in range(14): s_ = s_ + .6 * (c.L @ s_ - s_)
    cav = ((s_ - p) * c.n).sum(1); deep = ss((cav * np.minimum(1, .0008 / c.gap) ** 2 - .00006) / .00050) * ss((z - 1.405) / .03); M["wrinkle"] = np.clip(np.maximum(deep, .8 * c.masks["wrinkle"]), 0, 1) * (1 - c.bag)
    e = np.minimum(np.linalg.norm(p - EYE, axis=1), np.linalg.norm(p - EYE * M_, axis=1)); g = lambda q, w: np.exp(-(np.linalg.norm((p * np.c_[np.sign(p[:, 0]), 0 * x + 1, 0 * x + 1] - q) / w, axis=1)) ** 4)
    zone = np.maximum.reduce([np.exp(-(e / .030) ** 4), g((.043, -.115, 1.520), (.022, .05, .030)), g((0, -.140, 1.622), (.050, .07, .034)), g((0, -.145, 1.590), (.020, .05, .020)), .7 * g((0, -.09, 1.440), (.050, .06, .022))]); M["crack"] = np.clip(.55 * zone + .75 * M["wrinkle"] * (.4 + .6 * zone), 0, 1)
    from hair import hairline
    M["bald"] = (1 - ss(hairline(r) / .006 + .5)) * ss((z - 1.44) / .03); M["mouth"] = 1. * (c.bag & (np.abs(r[:, 1] + .100) < .046)); d = e - BALL; M["rim"] = ss((.0022 - d) / .0012) * (p[:, 1] < EYE[1] + .004); M["ear"] = np.clip(c.masks["ear"], 0, 1); return M

def preview_colour(c, M):
    """rough linear colours by the masks, only to judge the head with; the real paint comes later"""
    n = noise(c.r0 * 45, 60)[:, None]; f = noise(c.r0 * 140, 61)[:, None]; k = lambda v: np.clip(v, 0, 1)[:, None]; cov = lambda m, soft=.0008: k(ss(M[m] / soft + .5)); col = np.array([.32, .21, .15]) * (1 + .14 * n + .08 * f); worn = k(ss(M["crack"] * 1.15 - .30 + .30 * noise(c.r0 * 75, 62)))
    hold = 1 - np.clip(.85 * k(M["wrinkle"]) + .35 * worn, 0, .9)
    for name, rgb, a in (("white", (.56, .50, .41), .96), ("diamond", (.014, .064, .068), .94), ("brow", (.20, .020, .014), .9), ("cheek", (.20, .020, .014), .9), ("lip", (.17, .012, .008), .95), ("nose", (.30, .020, .015), .97)): col = col + (np.array(rgb) * (1 + .10 * n) - col) * cov(name) * a * (1 if name == "nose" else 1 - .5 * (1 - hold) if name == "lip" else hold)
    col = col * (1 - .45 * k(M["wrinkle"])); col = col + (np.array([.20, .055, .045]) - col) * k(M["rim"]) * .6; col = col + (np.array([.030, .010, .009]) - col) * k(M["mouth"]) * .97; return np.clip(col, .004, .75).astype(np.float32)

def save(f, **k):
    """through a temporary name: others read these files at any moment, and Windows refuses the exchange while one is open"""
    np.savez(C + "hd_tmp.npz", **k)
    for i in range(40):
        try: os.replace(C + "hd_tmp.npz", C + f); return
        except PermissionError: time.sleep(.25)
    raise RuntimeError("cannot replace " + f)

if __name__ == "__main__":
    t0 = time.time(); trial = "try" in sys.argv; co, t, u, N, rest = head_part(); c = Face(co, t, u); prepare(c); stop = next((a[3:] for a in sys.argv[1:] if a.startswith("to=")), None)
    names = [f.__name__ for f in STAGES]; start = next((a[5:] for a in sys.argv[1:] if a.startswith("from=")), None); st = lambda n: C + "hd_state_%s.npz" % n          # trials: from=<stage> takes up the shape as it was before that stage
    if start: g = np.load(st(names[names.index(start) - 1])); c.co = g["co"]; c.wax = g["wax"]; c.masks = {k[2:]: g[k] for k in g.files if k[:2] == "m_"}; STAGES = STAGES[names.index(start):]
    for f in STAGES:
        t1 = time.time(); f(c)
        if trial: np.savez(st(f.__name__), co=c.co, wax=getattr(c, "wax", np.zeros(1)), **{"m_" + k: v for k, v in c.masks.items()})
        print("  %-8s %.1f s" % (f.__name__, time.time() - t1), flush=True)
        if f.__name__ == stop: break
    k = ss((rest[:, 2] - 1.40) / .035)[:, None]; c.co = co + (c.co - co) * k; E, T = join(eyes()), join(teeth()); save("hd_eyes.npz", **E); save("hd_teeth.npz", **T)
    if stop: save("hd_head.npz", co=c.co.astype(np.float32), tris=t); sys.exit()
    M = masks(c); save("hd_head.npz", co=c.co.astype(np.float32), tris=t, col=preview_colour(c, M), jaw=c.jw.astype(np.float32), jw=np.repeat(c.jw[:, None], 3, 1), wr=np.repeat(M["wrinkle"][:, None], 3, 1), cr=np.repeat(M["crack"][:, None], 3, 1), bald=np.repeat(M["bald"][:, None], 3, 1))
    print("teeth", len(T["tris"]), "teeth lo", len(join(teeth("lo"))["tris"]), "eyes lo", len(join(eyes("lo"))["tris"]))
    if not trial:
        d = np.zeros((N, 3), np.float32); d[u] = c.co - co; o = {}
        for n, v in M.items(): o["m_" + n] = np.full(N, -.05 if n in ("diamond", "brow", "cheek", "lip", "nose", "white") else 0., np.float32); o["m_" + n][u] = v
        J = np.zeros(N, np.float32); J[u] = c.jw * k[:, 0]; save("d_head.npz", d=d, jaw=J, **o)
        for lv, e in (("hi", ""), ("lo", "_lo")):
            save("eyes%s.npz" % e, **join(eyes(lv))); T = join(teeth(lv)); T["co"] = design.head_to(design.P, T["co"].astype(float)).astype(np.float32); save("teeth%s.npz" % e, **T)
        print("largest move %.1f mm" % (np.linalg.norm(d, axis=1).max() * 1e3))
    print("head %.1f s" % (time.time() - t0))
