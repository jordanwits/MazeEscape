"""Black cap-toe Oxfords, once good, now worn for two days through dust and mud, with thin ribbed socks. Local axes: X outwards (his left foot), Y heel -> toe, Z up, metres, floor at 0.
The upper is one grid on an implicit last: columns round the outline, rows from the welt up to the edge of the opening (topline and lace facings), so every edge lies on a grid line. Welt and sole, heel block, tongue, laces and socks are grids too. shoes_tex.py paints them.
   python shoes.py      cache/shoes_a.npz: co (A-pose), stand, tris; both shoes and socks up to z .30, closed and coarse, with a low swelling over the bow, for the trousers to fall on"""
import os, sys
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import ss, noise3, fbm

ORG = np.array([.1785, .1106]); RT = np.array([.928, .371]); FW = np.array([.371, -.928]); RT, FW = RT / np.linalg.norm(RT), FW / np.linalg.norm(FW)          # the Drifter's feet
def to_world(p, side=1):
    """side +1 = his left foot, -1 = right (mirror)"""
    q = np.empty_like(p); xy = ORG + p[..., 0:1] * RT + p[..., 1:2] * FW; q[..., 0] = xy[..., 0] * side; q[..., 1] = xy[..., 1]; q[..., 2] = p[..., 2]; return q
def to_local(w, side=1): q = np.array(w, float); r = q[..., :2] * (side, 1) - ORG; return np.stack([r @ RT, r @ FW, q[..., 2]], -1)
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

# ---------------------------------------------------------------- the last: the bare shape of the upper
# outline at the widest height, closed: heel back -> outside -> toe -> inside. Narrow heel and waist, slim toe
OUT = np.array([(-.0010, -.0092), (.0155, -.0058), (.0272, .0068), (.0318, .028), (.0328, .052), (.0340, .082), (.0390, .113), (.0455, .142), (.0490, .168), (.0484, .191), (.0435, .2140), (.0345, .2360), (.0232, .2570), (.0100, .2745), (-.0065, .2838), (-.0220, .2775), (-.0328, .2610), (-.0405, .2390), (-.0455, .2150), (-.0475, .192), (-.0455, .168), (-.0390, .138), (-.0335, .108), (-.0322, .080), (-.0330, .052), (-.0322, .028), (-.0280, .0068), (-.0170, -.0058)])
def closed(p, n, m=6000):
    """periodic spline through points, n evenly spaced points on it"""
    p = np.asarray(p, float); p = np.r_[p, p[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .75)]; q = CubicSpline(l, p, bc_type="periodic")(np.linspace(0, l[-1], m)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, s[-1], n, endpoint=False); return np.stack([np.interp(t, s, q[:, k]) for k in range(p.shape[1])], 1)
_o = closed(OUT, 3000); _i0, _i1 = _o[:, 1].argmin(), _o[:, 1].argmax(); _r = np.roll(_o, -_i0, 0); _k = (_i1 - _i0) % 3000; _a = _r[:_k + 1]; _b = np.r_[_r[_k:], _r[:1]][::-1]; Y0, Y1 = _o[_i0, 1], _o[_i1, 1]
def half(y): return np.interp(y, _b[:, 1], _b[:, 0]), np.interp(y, _a[:, 1], _a[:, 0])
TOP = PchipInterpolator([.085, .100, .115, .130, .145, .160, .175, .190, .205, .220, .235, .250, .265, .284], [.1400, .1230, .1085, .0975, .0882, .0795, .0712, .0634, .0568, .0520, .0488, .0466, .0448, .0425])          # ridge of vamp and instep
YB = PchipInterpolator([.02, .045, .065, .085, .105, .14], [-.0085, -.0099, -.0084, -.0048, -.0014, -.0012]); YF = PchipInterpolator([.02, .08, .10, .12, .14], [.108, .1120, .1140, .1110, .1060])
WX = PchipInterpolator([.02, .05, .07, .085, .10, .12, .14], [.0340, .0354, .0388, .0418, .0424, .0424, .0426]); XC = PchipInterpolator([.02, .05, .07, .085, .10, .14], [-.0005, -.0012, -.0046, -.0068, -.0079, -.0088])
SOLE, WELT = .0082, .0022          # thickness of sole and welt together, of the welt alone
def welt(y): return .0084 + .0240 * ss((.158 - y) / .088) + .0080 * np.clip((y - .205) / .080, 0, 1) ** 1.7          # upper face of the welt: on the heel, down through the arch, flat under the ball, a little spring at the toe
def _depth(h=.0008):
    """how far inside the outline a spot of the sole lies, as a table; without the ridge along the middle, which would show as a keel on the toe cap"""
    from tailor import inside
    gx, gy = np.arange(-.080, .081, h), np.arange(-.03, .310, h); q = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2); d = cKDTree(_o).query(q)[0]; d = np.where(inside(_o, q), d, -d).reshape(len(gx), len(gy)); k = ss((d - .006) / .016); d = d * (1 - k) + gaussian_filter(d, .0065 / h) * k; return lambda x, y: map_coordinates(d, [(np.ravel(x) + .080) / h, (np.ravel(y) + .03) / h], order=1, mode="nearest").reshape(np.shape(x))
depth = _depth()
def last(p):
    """approximate signed distance to the last, negative inside"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; yc = np.clip(y, Y0 + .0008, Y1 - .0008); lo, hi = half(yc); xc, hw = (lo + hi) / 2, np.maximum((hi - lo) / 2, .006); zc = welt(yc) + .0110 - .0035 * ss((yc - .20) / .06); hh = np.maximum(TOP(np.clip(y, .085, Y1)) - zc, .006)
    ridge = np.interp(y, [.10, .15, .20, .27], [-.004, -.0085, -.0085, -.0020]); up = np.maximum(z - zc, 0) / hh; dn = np.maximum(zc - z, 0) / .0125; tuck = 1 - .055 * dn ** 2; u = np.abs(x - xc - ridge * np.clip(up, 0, 1.2) ** 1.2) / (hw * tuck); g = ss((y - .185) / .050); u = u * (1 - g) + g * np.maximum(1 - depth(x, y) / (.044 * tuck), 0)          # over the toes the wall turns in from the outline on all sides alike
    e = np.interp(y, [.12, .20, .26], [2.05, 2.12, 2.05]); r = (u ** e + up ** e + 1e-12) ** (1 / e); a = (r - 1) * np.minimum(hw, hh)
    a = np.maximum(a, Y0 - y); t = np.clip(.112 - y, 0, None); a = a + .8 * np.where(t < .05, t * t / .10, t - .025) * ss((z - welt(yc) - .006) / .05)
    zz = np.clip(z, .02, .14); f, b = YF(zz), YB(zz); ry, my = (f - b) / 2, (f + b) / 2; w = WX(zz); n = 2.25; s = ((np.abs((x - XC(zz)) / w) ** n + np.abs((y - my) / ry) ** n + 1e-12) ** (1 / n) - 1) * np.minimum(w, ry)
    k = .004 + .016 * ss((z - welt(yc) - .008) / .040); h = np.clip(.5 + .5 * (a - s) / k, 0, 1); return a * (1 - h) + s * h - k * h * (1 - h)
def grad(p, f=last, e=2e-4): return np.stack([f(p + d) - f(p - d) for d in np.eye(3) * e], -1) / (2 * e)
def onto(p, f=last, it=14, off=0.):
    """slide points along the gradient until they lie `off` outside the shape"""
    for _ in range(it): g = grad(p, f); p = p - np.clip(f(p) - off, -.012, .012)[..., None] * g / np.maximum((g * g).sum(-1, keepdims=True), .15)
    return p
def hit(o, d, far=.10):
    """from inside the last straight out to its surface"""
    lo, hi = np.zeros(len(o)), np.full(len(o), far)
    for _ in range(40): m = (lo + hi) / 2; i = last(o + d * m[:, None]) < 0; lo, hi = np.where(i, m, lo), np.where(i, hi, m)
    return o + d * hi[:, None]

# ---------------------------------------------------------------- upper
def mid_x(y): return np.interp(y, [.100, .150, .190], [-.0080, -.0100, -.0100])          # middle of the lacing
THROAT = .1835
def rim(n):
    """edge of the opening, n points, same direction as OUT: back seam -> outside topline -> facing -> throat -> inside. The topline dips below the ankle bone; the facings almost meet"""
    hx = lambda s: [(-.0060 + s * .0140, .0010, .1010), (-.0060 + s * .0280, .012, .0955), (-.0065 + s * .0365, .032, .0862), (-.0070 + s * .0400, .055, .0822), (-.0075 + s * .0385, .077, .0850), (-.0080 + s * .0315, .095, .0935), (-.0080 + s * .0190, .1085, .1045), (-.0080 + s * .0085, .1160, .1078)]
    fx = lambda s: [(mid_x(y) + s * g, y, TOP(y)) for y, g in ((.1260, .0052), (.140, .0042), (.155, .0034), (.170, .0027), (.1795, .0020))]
    o, i = hx(1) + fx(1), hx(-1) + fx(-1); p = np.array([(-.0055, -.0015, .1025)] + o + [(mid_x(THROAT), THROAT, TOP(THROAT))] + i[::-1]); q = closed(onto(p), n); return onto(q)
def grid_tris(n, m, wrap=True):
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing="ij"); a = i * m + j; b = i * m + (j + 1) % m; c = a + m; d = b + m; return np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]).astype(np.int32)
def even(P):
    """same spacing all along every column"""
    l = np.concatenate([np.zeros((1,) + P.shape[1:2]), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)]); t = np.linspace(0, 1, len(P)); Q = np.empty_like(P)
    for j in range(P.shape[1]):
        for k in range(3): Q[:, j, k] = np.interp(t * l[-1, j], l[:, j], P[:, j, k])
    return Q
def skin(nr, nc):
    """bare upper: nr rows from just below the welt's edge to the opening, nc columns"""
    o = closed(OUT, nc); y = o[:, 1]; B = np.c_[o, welt(y) + .001]; B = onto(B, it=10); B[:, 2] = welt(y) - .0015; E = rim(nc)
    # pair the two curves: equal shares of their own length, except that the toe gets its fair part of the throat
    lb = np.linspace(0, 1, nc, endpoint=False)
    def mark(C, ys, first):
        """share of the curve's length at which it passes y"""
        m = C[:, 1].argmax(); r = np.arange(m + 1) if first else np.arange(m, len(C)); v = C[r, 1]; v = v if first else v[::-1]; r = r if first else r[::-1]; return np.interp(ys, np.maximum.accumulate(v), r) / len(C)
    yb = np.array([.03, .08, .125, .165, .205, .250]); ye = np.array([.025, .073, .112, .138, .159, .1785]); tb = np.r_[0, mark(B, yb, True), B[:, 1].argmax() / nc, mark(B, yb, False)[::-1], 1]; te = np.r_[0, mark(E, ye, True), E[:, 1].argmax() / nc, mark(E, ye, False)[::-1], 1]
    s = PchipInterpolator(tb, te)(lb) * nc; i = np.floor(s).astype(int) % nc; f = (s - np.floor(s))[:, None]; E = E[i] * (1 - f) + E[(i + 1) % nc] * f; t = np.linspace(0, 1, 40)[:, None, None]; bow = np.maximum(TOP(np.clip(B[:, 1], .085, Y1)) - .038, 0) * ss((B[:, 1] - .19) / .05); P = B * (1 - t) + E * t; P[..., 2] += np.sin(np.pi * t[..., 0]) * (.010 + bow)
    for _ in range(3): P[1:-1] = onto(P[1:-1], it=5); P = even(P)
    for _ in range(8): P[1:-1] = P[1:-1] * .4 + .15 * (np.roll(P[1:-1], 1, 1) + np.roll(P[1:-1], -1, 1) + P[2:] + P[:-2])
    P[1:-1] = onto(P[1:-1], it=5); l = np.linspace(0, 39, nr); i = np.minimum(l.astype(int), 38); f = (l - i)[:, None, None]; P = even(P); P = P[i] * (1 - f) + P[i + 1] * f; P[1:-1] = onto(P[1:-1], it=4); return P

# ---------------------------------------------------------------- welt, sole, heel
def edge(y): return .0012 + .0030 * ss((y - .066) / .030)          # how far the welt stands out: trimmed close round the heel
def rings(nc, prof):
    """rings round the outline; prof(y, top) gives [(out, z)]"""
    o = closed(OUT, nc); t = unit(np.roll(o, -1, 0) - np.roll(o, 1, 0)); nr = np.c_[t[:, 1], -t[:, 0]]; y = o[:, 1]; return np.stack([np.c_[o + nr * np.broadcast_to(a, y.shape)[:, None], np.broadcast_to(b, y.shape)] for a, b in prof(y, welt(y))]), o
def under(r, n=7):
    y = np.clip(r[:, 1], .030, .245); c = np.c_[np.interp(y, [.03, .12, .20, .245], [-.001, 0, .001, -.005]), y]; out = []
    for f in np.linspace(0, .98, n)[1:]: q = r.copy(); q[:, :2] = r[:, :2] * (1 - f) + c * f; q[:, 2] = welt(q[:, 1]) - SOLE + .0003; out.append(q)
    return np.stack(out)
def simple(y, top): e = edge(y); return [(-.004, top), (e, top), (e, top - SOLE + .001), (-.002, top - SOLE)]
def sole_prof(y, top):
    """welt with a rounded lip, the joint below it, the edge of the leather sole"""
    e = edge(y); w, s = WELT, SOLE; return [(-.0070, top - .0010), (-.0030, top - .0002), (0 * e, top), (e - .0014, top + .0001), (e - .0005, top - .0001), (e, top - .0007), (e, top - w + .0005), (e - .0004, top - w), (e - .0010, top - w - .0003), (e - .0004, top - w - .0006), (e, top - w - .0012), (e + .0001, top - s + .0021), (e - .0003, top - s + .0009), (e - .0013, top - s + .0001), (-.0020, top - s)]
def sole(nc=760, per=2):
    R, o = rings(nc, sole_prof); n = len(R); f = np.linspace(0, n - 1, (n - 1) * per + 1); R = PchipInterpolator(np.arange(n), R, axis=0)(f); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[o, o[:1]], axis=0), axis=1))]; t = unit(np.roll(o, -1, 0) - np.roll(o, 1, 0)); nr = np.c_[t[:, 1], -t[:, 0]]; wob = noise3(np.c_[o * 30, o[:, :1] * 0 + 3], 2) * .00035 + noise3(np.c_[o * 95, o[:, :1] * 0 + 7], 4) * .00018; R[..., :2] += nr[None] * (wob[None] * (f > 2)[:, None])[..., None]; return R, dict(u=l[:-1], len=l[-1], f=f)
BREAST = .0665
def heel(na=300, nb=90, nz=34):
    """stacked heel block: rings from the sole down to the floor; columns run round the back first, then along the breast"""
    o = np.roll(_o, -_i1, 0); k = o[:, 1] < BREAST; o = o[k]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]; a = np.linspace(0, l[-1], na); A = np.stack([np.interp(a, l, o[:, j]) for j in (0, 1)], 1); A[[0, -1], 1] = BREAST; t = np.linspace(0, 1, nb + 2)[1:-1]; Bx = A[-1] * (1 - t[:, None]) + A[0] * t[:, None]; Bx[:, 1] -= .0045 * np.sin(np.pi * t) ** .8; o = np.r_[A, Bx]; g = np.r_[np.ones(na), np.zeros(nb)]
    for _ in range(3): o = (np.roll(o, 1, 0) + 2 * o + np.roll(o, -1, 0)) / 4
    tg = unit(np.roll(o, -1, 0) - np.roll(o, 1, 0)); nr = np.c_[tg[:, 1], -tg[:, 0]]; nr = nr * np.sign(((o - o.mean(0)) * nr).sum()); f = np.linspace(0, 1, nz); y = o[:, 1]; back = ss((.050 - y) / .055); worn = .0018 * ss((.020 - y) / .026) * ss((o[:, 0] + .012) / .030); top = welt(y) - SOLE + .0006; P = []
    for q in f: r = o + nr * (.0008 * g - .0016 * g * q ** 1.3 - .0005 * np.exp(-((1 - q) / .03) ** 2))[:, None]; r = r + np.c_[0 * y, back * .0032 * q ** 1.2 - .0016 * q * (1 - g) - .0016 * q * ss((y - .058) / .008) * g]; P.append(np.c_[r, top * (1 - q) + worn * q])
    P = np.stack(P); c = P[-1].mean(0); B = np.stack([P[-1] * (1 - s) + np.r_[c[:2], 0] * s for s in (.03, .3, .65, .98)]); return P, B, dict(g=g, f=f)

# ---------------------------------------------------------------- seams and creases, shared by sculpt and texture
def over_last(pts, n=1600):
    """a smooth line on the last through points: ("s", side, y, z) on the wall, ("t", x, y) from above. Dense points, their side direction (positive = to the right of the way), length"""
    o, d = [], []
    for p in pts:
        if p[0] == "s": lo, hi = half(np.clip(p[2], Y0, Y1)); o.append(((lo + hi) / 2 if p[3] < .07 else float(XC(p[3])), p[2], p[3])); d.append((p[1], 0, 0))
        else: o.append((p[1], p[2], .035)); d.append((0, 0, 1.))
    q = hit(np.array(o, float), np.array(d, float)); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; q = onto(CubicSpline(l, q)(np.linspace(0, l[-1], 400))); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; q = CubicSpline(l, q)(np.linspace(0, l[-1], n)); t = unit(np.gradient(q, axis=0)); N = unit(grad(q)); return dict(q=q, t=t, r=unit(np.cross(t, N)), l=np.linspace(0, l[-1], n), T=cKDTree(q))
def from_line(p, L):
    """signed distance to a line on the last, and the way along it"""
    i = L["T"].query(p.reshape(-1, 3))[1]; d = p.reshape(-1, 3) - L["q"][i]; r = np.linalg.norm(d, axis=1) * np.sign((d * L["r"][i]).sum(1)); return r.reshape(p.shape[:-1]), (L["l"][i] + (d * L["t"][i]).sum(1)).reshape(p.shape[:-1])
CAP = .2225          # how far from the heel the toe cap begins
_w = lambda s, y, up: ("s", s, y, float(welt(y)) + up)
LINES = dict(
    cap=[_w(1, CAP - .0075, .0005), _w(1, CAP - .0045, .012), ("t", .022, CAP - .0008), ("t", .006, CAP + .0010), ("t", -.010, CAP + .0012), ("t", -.026, CAP - .0004), _w(-1, CAP - .0050, .012), _w(-1, CAP - .0075, .0005)],
    vamp=[_w(1, .1020, .0005), ("s", 1, .1080, .038), ("s", 1, .1230, .054), ("s", 1, .1450, .0655), ("t", .0075, .1760), ("t", -.0100, .1875), ("t", -.0260, .1765), ("s", -1, .1480, .0655), ("s", -1, .1260, .054), ("s", -1, .1100, .038), _w(-1, .1030, .0005)],
    counter=[_w(-1, .0640, .0005), ("s", -1, .0610, .050), ("s", -1, .0480, .0660), ("s", -1, .0300, .0760), ("s", -1, .0160, .0840), ("s", -1, .0080, .0960)])
LINES["counter2"] = [(p[0], 1, *p[2:]) for p in LINES["counter"]][::-1]
LINES.update({k: [("s", s, y, z) for y, z in ((.1030, .0990), (.1120, .0975), (.1250, .0930), (.1450, .0822), (.1680, .0700))] for k, s in (("stay", -1), ("stay2", 1))}); _L = {}
def panels(p):
    """distances to the edges of the leather pieces, positive on the piece that lies on top, and the way along them"""
    if not _L: _L.update({k: over_last(v) for k, v in LINES.items()})
    m = {}
    for k in ("cap", "vamp"): m[k], m[k + "_l"] = from_line(p, _L[k])
    for k, c, g in (("counter", -.001, 1), ("stay", -.008, -1)): a, l = from_line(p, _L[k]); b, l2 = from_line(p, _L[k + "2"]); on = p[..., 0] < c; m[k] = np.where(on, a, b * g); m[k + "_l"] = np.where(on, l, l2 + .3)
    return m
# creases across the ball of the foot, each its own: middle x, y, half length, slope, bend, depth
FOLDS = [(.014, .1845, .036, .22, 1.6, .85), (-.020, .1935, .032, -.16, 2.2, 1.00), (.018, .1990, .034, .24, .8, 1.10), (-.008, .2070, .034, .04, 2.0, .90), (-.033, .1975, .018, -.42, .0, .85), (.034, .2065, .016, .46, .0, .80), (.006, .2130, .026, -.08, 1.2, .55), (.041, .1850, .015, .55, .0, .85), (-.040, .1840, .015, -.50, .0, .75)]
def folds(p, side, w=.0017):
    """depth of the valleys and height of the rolls beside them, both 0..1"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; v = np.zeros(x.shape); r = np.zeros(x.shape); q = p.reshape(-1, 3); rng = np.random.default_rng(25 + side)
    for i, (x0, y0, L, sl, bd, dp) in enumerate(FOLDS):
        j = rng.uniform(-1, 1, 5); x0 = x0 + .005 * j[0]; y0 = y0 + .0025 * j[1]; L = L * (1 + .25 * j[2]); s = x - x0; d = y - y0 - (sl + .12 * j[3]) * s - bd * s * s - .0022 * noise3(np.c_[q[:, 0] * 60, q[:, 2] * 60, np.full(len(q), i * 7.7 + side)], 5).reshape(x.shape); g = ss((L - np.abs(s)) / (.45 * L)) * dp * (1 + .3 * j[4]); ww = w * (.8 + .5 * ss(1 - np.abs(s) / L)); v = np.maximum(v, g * np.exp(-(d / ww) ** 2)); r = np.maximum(r, g * (np.exp(-((d - 2.6 * ww) / (1.7 * ww)) ** 2) + .8 * np.exp(-((d + 2.6 * ww) / (1.7 * ww)) ** 2)))
    top = ss((z - welt(y) - .011) / .018) * ss((CAP - .001 - y) / .004); return v * top, r * top          # the stiff cap does not crease
PAD = .0070          # width of the padded edge of the topline
def coarse(p, e, f, side):
    """what the sculpt carries: thickness of the pieces, creases, a shoe that has been slept in; metres along the normal"""
    m = panels(p); q = p.reshape(-1, 3); y, z = p[..., 1], p[..., 2]; N = lambda k, s: noise3(q * k + side * 31., s).reshape(y.shape); st = lambda v, w=.0006: ss(v / w * .5 + .5); c = ss((PAD - e) / .0025) * (1 - f); d = .0010 * st(m["cap"]) + .0010 * st(m["vamp"]) + .0009 * st(m["counter"]) * (1 - c) + c * .0008 * np.sin(np.pi * np.clip(e / PAD, 0, 1) ** .8) ** .8
    v, r = folds(p, side); d += -.0019 * v + .0010 * r; an = np.exp(-((y - .088) / .015) ** 2) * ss((z - .050) / .02) * (1 - c); d += an * .0007 * np.sin(z * 330 + 60 * y + 2.2 * N(34, 7)); d += (.0007 * N(26, 9) + .00025 * N(62, 11)) * ss((z - welt(y) - .004) / .012) - .0011 * np.exp(-((y - .258) / .016) ** 2) * ss((z - .036) / .008) * (.4 + .6 * N(40, 13)); return d
def upper(side, nr=130, nc=760, lining=14):
    """finished upper: outside, rolled edge, lining. Also per grid point: way to the edge (negative inside), facing mask, bare last"""
    P = skin(nr, nc); N = unit(grad(P)); l = np.concatenate([np.zeros((1, nc)), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)]); e = l[-1] - l; E = P[-1]; f = ss((E[:, 1] - .110) / .008); f = np.broadcast_to(f, e.shape); U = P + N * coarse(P, e, f, side)[..., None]
    n = N[-1]; dn = U[-4] - U[-1]; dn -= (dn * n).sum(1, keepdims=True) * n; dn = unit(dn); r = (.0014 * (1 - f[0]) + .0008 * f[0])[:, None]
    for _ in range(12): n = (np.roll(n, 1, 0) + n + np.roll(n, -1, 0)) / 3; dn = (np.roll(dn, 1, 0) + dn + np.roll(dn, -1, 0)) / 3; r = (np.roll(r, 1, 0) + r + np.roll(r, -1, 0)) / 3
    n = unit(n); a = np.linspace(0, np.pi, 9)[1:]; roll = np.stack([U[-1] - dn * r * np.sin(t) - n * r * (1 - np.cos(t)) for t in a]); er = np.stack([-(r[:, 0]) * t for t in a]); D = .024 * (1 - f[0]) + .010 * f[0]; k = np.linspace(0, 1, lining + 1)[1:]; lin_ = np.stack([roll[-1] + dn * D[:, None] * t for t in k]); lim = np.minimum(-last(roll[-1]), .0030) + .0014 * k[:, None] * f[0]; el = np.stack([er[-1] - D * t for t in k])
    for _ in range(4): g = grad(lin_); lin_ = lin_ - (np.maximum(last(lin_) + lim, 0) / np.maximum((g * g).sum(-1), .3))[..., None] * g          # the lining follows the wall, it must not come out through it
    G = np.concatenate([U, roll, lin_]); return dict(P=G, e=np.concatenate([e, er, el]), f=np.broadcast_to(f[0], G.shape[:2]), nout=nr, last=np.concatenate([P, np.repeat(P[-1:], len(G) - nr, 0)]))

def tongue(side, nv=90, nu=120):
    """thin leather tongue: a closed flat tube from under the throat to just above the lacing"""
    yc = PchipInterpolator([0, .25, .5, .72, .88, 1], [.1900, .1680, .1450, .1240, .1110, .1045]); zc = PchipInterpolator([0, .25, .5, .72, .88, 1], [.0630, .0745, .0880, .1020, .1135, .1230]); v = np.linspace(0, 1, nv); w = np.interp(v, [0, .5, .75, 1], [.0150, .0200, .0235, .0250]); w = w * np.sqrt(np.clip(1 - np.clip((v - .90) / .1001, 0, 1) ** 2.6, 0, 1)); ph = np.linspace(0, 2 * np.pi, nu, endpoint=False); c, s = np.cos(ph), np.sin(ph); uu = np.sign(c) * np.abs(c) ** .85; tt = np.sign(s) * np.abs(s) ** .7
    X = mid_x(yc(v))[:, None] + w[:, None] * uu; p = np.stack([X, np.repeat(yc(v)[:, None], nu, 1) - .25 * np.abs(uu) ** 2 * .012, np.repeat(zc(v)[:, None], nu, 1) - 12 * (w[:, None] * uu) ** 2 * .9], -1); q = onto(p.copy(), off=0., it=10); n = unit(grad(q)); up = np.clip((v - .78) / .22, 0, 1); off = -.0026 - .0016 * ss((.16 - v) / .16) + .0022 * up ** 1.3; th = np.interp(v, [0, .2, .7, .92, 1], [.0016, .0022, .0028, .0030, .0016]); d = noise3(q.reshape(-1, 3) * 55 + side * 9, 6).reshape(q.shape[:2]) * .0005
    q[..., 2] = np.where(up[:, None] > 0, p[..., 2], q[..., 2]); q = q + n * (off[:, None] - th[:, None] / 2 + tt * th[:, None] / 2 + d * (tt > 0))[..., None]; return dict(P=q, v=v, u=uu, front=tt > 0)

# ---------------------------------------------------------------- laces
def tube(path, w, h, up, sides=12, cap=True):
    """flat or round cord; also the way along it"""
    p = np.asarray(path, float); t = unit(np.gradient(p, axis=0)); up = np.broadcast_to(up, p.shape); b = unit(np.cross(up, t)); n = np.cross(t, b); a = np.linspace(0, 2 * np.pi, sides, endpoint=False); c, s = np.cos(a), np.sin(a); w, h = (np.broadcast_to(q, len(p)).astype(float).copy() for q in (w, h))
    R = p[:, None] + b[:, None] * (c[None] * w[:, None] / 2)[..., None] + n[:, None] * (s[None] * h[:, None] / 2)[..., None]
    if cap: R = np.concatenate([p[:1, None] + (R[:1] - p[:1, None]) * .05, R, p[-1:, None] + (R[-1:] - p[-1:, None]) * .05])
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R.mean(1), axis=0), axis=1))]; return R, l
ROWS_Y = (.1225, .1355, .1480, .1600, .1715); EYE = .0065          # eyelets: how far from the heel, how far from the facing's edge
def eyelets(U):
    """five pairs of holes in the lace facing: position and outward normal, [row][outside, inside]"""
    P, e, f, k = U["P"], U["e"], U["f"], U["nout"]; N = kit.vertex_normals(P.reshape(-1, 3), grid_tris(*P.shape[:2])).reshape(P.shape); N = N if ((P[10] - P[10].mean(0)) * N[10]).sum() > 0 else -N; out = []
    for y in ROWS_Y:
        r = []
        for s in (1, -1): c = np.abs(P[:k, :, 1] - y) / .3 + np.abs(e[:k] - EYE) + (f[:k] < .6) * 1. + (s * (P[:k, :, 0] - mid_x(y)) < 0) * 1.; i = np.unravel_index(c.argmin(), c.shape); r.append((P[i], N[i]))
        out.append(r)
    return out
def rest(p, off, it=8):
    """lift points that lie deeper than `off` above the last out to there"""
    off = np.broadcast_to(off, len(p))
    for _ in range(it): d = last(p); g = grad(p); m = d < off; p = p + (np.clip(off - d, 0, .01) * m)[:, None] * g / np.maximum((g * g).sum(-1, keepdims=True), .3)
    return p
W_, H_ = .0031, .0021          # thin waxed cord, a little flattened
def ring(at, n, prof=((0, -.0012), (.0013, -.0010), (.0015, .0002), (.0019, .0005), (.0024, .0004), (.0027, -.0003)), sides=20):
    """a small enamelled eyelet, hole to rim"""
    u = unit(np.cross(n, (.1, 1, .2))); v = np.cross(n, u); a = np.linspace(0, 2 * np.pi, sides, endpoint=False); return np.stack([at + n * h + (u * np.cos(a)[:, None] + v * np.sin(a)[:, None]) * r for r, h in prof])
def laces(U, side):
    """straight bars over the closed facings, a bow on top with loops and ends lying on the shoe"""
    E = eyelets(U); out = []; nz = unit
    def over(a, b, lift, n=36):
        (x0, n0), (x1, n1) = a, b; t = np.linspace(0, 1, n)[:, None]; p = x0 * (1 - t) + x1 * t; h = np.interp(t[:, 0], [0, .10, .24, .5, .76, .90, 1], [-.0030, .0008, .0013, .0011 + lift, .0013, .0008, -.0030]); m = np.interp(t[:, 0], [0, .16, .30, .70, .84, 1], [-1, .0016, .0012 + lift, .0012 + lift, .0016, -1]); q = rest(p + nz(n0 * (1 - t) + n1 * t) * h[:, None], m)
        for _ in range(2): q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        return tube(q, W_ * (1 + .05 * noise3(np.c_[t * 9, t * 0 + lift * 999, t * 0 + side], 2)), H_, nz(grad(q)))
    k = len(E) - 1; j = np.random.default_rng(7 + side).uniform(-1, 1, 12); out.append(over(E[k][0], E[k][1], .0))
    for i in range(k, 0, -1): a, b = (0, 1) if i % 2 else (1, 0); out.append(over(E[i][a], E[i - 1][b], .0002)); out.append(over(E[i][b], E[i - 1][a], .0022))
    xm, y0 = float(mid_x(.118)) + .0015 * j[8], .1245; K = rest(np.array([[xm, y0, TOP(y0)]]), .0036)[0]
    for s in (0, 1): x0, n0 = E[0][s]; t = np.linspace(0, 1, 22)[:, None]; p = x0 * (1 - t) + K * t; h = np.interp(t[:, 0], [0, .2, .5, 1], [-.003, .0008, .0014, .0004]); q = rest(p + n0 * h[:, None], np.interp(t[:, 0], [0, .3, .6, 1], [-1, .0014, .0016, .0036])); out.append(tube(q, W_, H_, nz(grad(q))))
    def lie(pts, w, h=H_, n=80):
        """cord through (x from the middle, y, height above the last)"""
        c = np.array(pts, float); q = np.c_[c[:, 0] + xm, c[:, 1], TOP(c[:, 1]) - 7 * c[:, 0] ** 2]; q = onto(q, off=0, it=10); g = nz(grad(q)); q = q + g * c[:, 2:3]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; q = CubicSpline(l, q)(np.linspace(0, l[-1], n)); q = rest(q, np.interp(np.linspace(0, l[-1], n), l, c[:, 2]) * .85); g = nz(grad(q)); return tube(q, w, h, g, 10)
    for s in (1, -1):
        a, b, c = j[:3] if s > 0 else j[3:6]; L = .034 + .005 * a; o = .004 * b
        out.append(lie([(s * .001, y0, .0044), (s * .009, y0 + .002, .0054), (s * .022, y0 + .008 + o, .0044), (s * L, y0 + .019 + o, .0036), (s * (L + .002), y0 + .027 + o, .0032), (s * (L - .006), y0 + .027 + o, .0034), (s * .014, y0 + .013 + .5 * o, .0040), (s * .001, y0 + .002, .0046)], W_))          # loop, slumped over the facing
        e = [(s * .000, y0 + .001, .0036), (s * .006, y0 + .012, .0044), (s * (.016 + .003 * c), y0 + .026, .0037), (s * (.026 + .005 * a), y0 + .038, .0030), (s * (.039 + .004 * b), y0 + .046 + .005 * c, .0028)]; w = np.interp(np.linspace(0, 1, 80), [0, .84, .86, 1], [W_, W_, .0021, .0020]); out.append(lie(e, w, np.minimum(H_, w)))          # end, its tip bound
    t = np.linspace(0, 1, 20)[:, None]; g = nz(grad(K[None]))[0]; fw = nz(np.cross(np.array([1., 0, 0]), g)); q = K + fw * (t - .5) * .0066 + g * (.0026 * np.sin(np.pi * t) + .0002); out.append(tube(q, .0044, .0028, np.broadcast_to(g, q.shape))); return out

# ---------------------------------------------------------------- socks
SOCK = .300
def sock_low(a): return .0690 + .0165 * np.exp(-((np.angle(np.exp(1j * (a + np.pi / 2)))) / .85) ** 2)          # lower end, well inside the shoe: higher in front, over the instep
def sock(side, nr=130, nc=240, detail=True):
    """thin ribbed sock on his own ankle: rows from inside the shoe to z .30, every column over one direction. World space, A-pose"""
    import tailor as T; m = T.Mannequin(level=1, boots=0); P = T.pose(); x = m.at(P); s = x[m.t] * (side, 1, 1); b = kit.BVH(x * (side, 1, 1), m.t[(s[:, :, 0].min(1) > .01) & (s[:, :, 2].max(1) < .42)]); a = np.linspace(0, 2 * np.pi, nc, endpoint=False); D = np.c_[np.cos(a), np.sin(a), a * 0]; t = np.linspace(0, 1, nr)[:, None]; z = sock_low(a) * (1 - t) + SOCK * t; zz = np.array([.05, .08, .10, .13, .16, .20, .25, .30]); cx, cy = [], []
    for h in zz: v = x[(x[:, 0] * side > .01) & (np.abs(x[:, 2] - h) < .006)]; v = v[to_local(v, side)[:, 1] < .10]; cx.append((v[:, 0] * side).min() / 2 + (v[:, 0] * side).max() / 2); cy.append(v[:, 1].min() / 2 + v[:, 1].max() / 2)
    C = np.stack([np.interp(z, zz, cx), np.interp(z, zz, cy), z], -1); i, _, s = b.rays(C.reshape(-1, 3), np.broadcast_to(D, C.shape).reshape(-1, 3), 0, .2); s = np.where(i < 0, np.nan, s).reshape(nr, nc)
    for r in s: g = np.isnan(r); r[g] = np.interp(a[g], a[~g], r[~g], period=2 * np.pi)
    R = C + D * s[..., None]
    for _ in range(8 if detail else 1): R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4; R = (np.roll(R, 1, 1) + 2 * R + np.roll(R, -1, 1)) / 4
    tr = grid_tris(nr, nc); n = kit.vertex_normals(R.reshape(-1, 3), tr).reshape(R.shape); n = n * np.sign((n * D).sum()); q = R.reshape(-1, 3) + (side * 5., 0, 0); N = lambda k, sd: noise3(q * k, sd).reshape(z.shape); d = np.full(z.shape, .0013 if detail else .0024)
    if detail: d = d + wrinkles(R, a, z, side)
    R = R + n * d[..., None]; loc = to_local(R); g = grad(loc); h = np.maximum(last(loc) + .0026, 0) * ss((.118 - z) / .012); loc = loc - g / np.maximum((g * g).sum(-1, keepdims=True), .3) * h[..., None]; R = to_world(loc) * (side, 1, 1); return dict(P=R, W=m, a=a, z=z)          # below the topline it stays inside the leather
# soft wrinkles: height, direction they face (0 outside, -90 in front), tilt, half length in radians, depth. His right sock has slid down and sags over the topline
WR = {1: [(.132, -70, .010, 1.5, .8), (.149, 150, -.008, 1.2, .7), (.166, -40, .012, 1.0, .5)], -1: [(.1235, -80, .006, 2.4, 1.5), (.1365, 30, -.009, 1.8, 1.5), (.1480, -130, .010, 1.7, 1.35), (.1620, -40, -.012, 1.5, 1.1), (.1790, 140, .010, 1.2, .8), (.2050, -60, -.010, 1.0, .5)]}
def wrinkles(R, a, z, side):
    q = np.stack([np.broadcast_to(np.cos(a), z.shape), np.broadcast_to(np.sin(a), z.shape), z * 20], -1).reshape(-1, 3); d = 0
    for i, (h, dr, tl, L, k) in enumerate(WR[side]): b = np.angle(np.exp(1j * (a - np.radians(dr)))); c = z - h - tl * np.sin(b) - .0035 * noise3(q * 1.3 + i * 5.1, i).reshape(z.shape); g = ss((L - np.abs(b)) / (.6 * L)); d = d + k * g * (.0019 * np.exp(-(c / .0036) ** 2) - .0008 * np.exp(-((c + .0062) / .0030) ** 2))
    return d + .0005 * noise3(q * (1.6, 1.6, 2.5), 31).reshape(z.shape)

# ---------------------------------------------------------------- poses
def flat_foot(w, side):
    """standing pose: the shoe follows the foot of stance.py, but with its sole flat on the floor (the ankle takes the last degrees)"""
    import tailor as T, stance; A, B = T.pose(), stance.pose(); s = "Left" if side > 0 else "Right"; i = T.IX[s + "Foot"]; M = B.A[i] @ np.linalg.inv(A.A[i]); u, _, v = np.linalg.svd(M[:2, :2]); R = np.eye(3); R[:2, :2] = u @ v; c = A.heads["mixamorig:" + s + "Foot"] * (1, 1, .35); c1 = (c - A.t[i]) @ M.T + B.t[i]; r = (w - c * (1, 1, 0)) @ R.T; r[..., :2] += c1[:2]; return r
def stand_sock(w, side):
    """the sock follows the shoe at its lower end and the shin above"""
    import tailor as T, stance; A, B = T.pose(), stance.pose(); j = T.IX[("Left" if side > 0 else "Right") + "Leg"]; L = B.A[j] @ np.linalg.inv(A.A[j]); q = (w - A.t[j]) @ L.T + B.t[j]; k = ss((w[..., 2:] - .100) / .085); return flat_foot(w, side) * (1 - k) + q * k
def outward(q, t):
    a, b, c = (q[t[:, k]] for k in range(3)); return t if (np.cross(b - a, c - a) * (a + b + c - 3 * q.mean(0))).sum() > 0 else t[:, [0, 2, 1]]
def bulge(p):
    """room for knot, loops and ends of the bow"""
    x = p[..., 0] - mid_x(.12); y = p[..., 1]; return .0060 * ss((.046 - np.abs(x)) / .014) * ss((y - .104) / .010) * ss((.176 - y) / .016)
def collider(nr=24, nc=120):
    """both shoes and socks closed and light, 1.5 mm fat: co, stand, tris"""
    P = skin(nr, nc); P = P + unit(grad(P)) * (.0024 + bulge(P))[..., None]; ly = np.clip(P[-1][:, 1], .03, .180); ridge = np.c_[np.full(nc, -.008), ly, np.interp(ly, [.03, .07, .10, .112, .125, .18], [.100, .108, .124, .1215, .1085, .0715])]; lid = np.stack([P[-1] * (1 - f) + ridge * f for f in (.35, .7, .98)]); U = np.concatenate([P[:1] * .02 + .98 * P[:1].mean(1, keepdims=True), P, lid]); R, _ = rings(nc, simple); R = np.concatenate([R[:1] * .02 + .98 * R[:1].mean(1, keepdims=True), R, under(R[-1], 4)]); H, B, _ = heel(60, 20, 5); H = np.concatenate([H[:1] * .02 + .98 * H[:1].mean(1, keepdims=True), H, B]); co, st, tr = [], [], []; o = 0
    for side in (1, -1):
        S = sock(side, 44, 56, False)["P"]; S = np.concatenate([S[:1] * .02 + .98 * S[:1].mean(1, keepdims=True), S, S[-1:] * .02 + .98 * S[-1:].mean(1, keepdims=True)])
        for G, f in ((to_world(U, side), flat_foot), (to_world(R, side), flat_foot), (to_world(H, side), flat_foot), (S, stand_sock)): g = G.reshape(-1, 3); co.append(g); st.append(f(g, side)); tr.append(outward(g, grid_tris(*G.shape[:2])) + o); o += len(g)
    co, t = np.concatenate(co), np.concatenate(tr); a, b, c = (co[t[:, j]] for j in range(3)); return co, np.concatenate(st), t[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-9].astype(np.int32)          # no triangles without area: they give the distance field NaNs

if __name__ == "__main__":
    co, st, t = collider(); np.savez(HERE + "/cache/shoes_a.npz", co=co, stand=st, tris=t); l = to_local(co[(co[:, 0] > 0) & (co[:, 2] < .03)]); print("shoes_a:", len(co), "points, z %.4f to %.3f, standing %.4f to %.3f, long %.3f, wide %.3f" % (co[:, 2].min(), co[:, 2].max(), st[:, 2].min(), st[:, 2].max(), np.ptp(l[:, 1]), np.ptp(l[:, 0])))
