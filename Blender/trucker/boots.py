"""Pull-on western work boots, worn for years: rounded toe, low stacked heel, stitched welt, plain shaft that disappears in the jeans. Local axes: X outwards (his left foot), Y heel -> toe, Z up, metres, floor at 0.
The upper is one grid (columns round the outline, rows from the welt up to the top of the shaft) laid on an implicit last; welt and sole, heel block and lining are grids too. boots_tex.py paints them.
   python boots.py      cache/boots_a.npz: co (A-pose), stand, tris; both boots, closed and coarse, for the jeans to fall on"""
import os, sys
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit, joints
from sculpt import ss, noise3, fbm

ORG = np.array([.1785 + joints.HIPS * joints.SCALE, .1106]); RT = np.array([.928, .371]); FW = np.array([.371, -.928]); RT, FW = RT / np.linalg.norm(RT), FW / np.linalg.norm(FW)          # the Drifter's feet, set further apart
def to_world(p, side=1):
    """side +1 = his left foot, -1 = right (mirror)"""
    q = np.empty_like(p); xy = ORG + p[..., 0:1] * RT + p[..., 1:2] * FW; q[..., 0] = xy[..., 0] * side; q[..., 1] = xy[..., 1]; q[..., 2] = p[..., 2]; return q

# ---------------------------------------------------------------- the last: the bare shape of the upper
# outline at the widest height, closed: heel back -> outside -> toe -> inside
OUT = np.array([(-.0010, -.0100), (.0165, -.0060), (.0290, .0080), (.0340, .030), (.0350, .055), (.0362, .085), (.0420, .117), (.0502, .147), (.0552, .175), (.0545, .200), (.0488, .224), (.0390, .2465), (.0258, .2660), (.0095, .2795), (-.0080, .2850), (-.0250, .2790), (-.0382, .2632), (-.0468, .2415), (-.0515, .217), (-.0528, .194), (-.0500, .168), (-.0425, .138), (-.0365, .108), (-.0352, .080), (-.0362, .055), (-.0352, .030), (-.0300, .0080), (-.0180, -.0060)])
def closed(p, n, m=6000):
    """periodic spline through points, n evenly spaced points on it"""
    p = np.asarray(p, float); p = np.r_[p, p[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .75)]; q = CubicSpline(l, p, bc_type="periodic")(np.linspace(0, l[-1], m)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, s[-1], n, endpoint=False); return np.stack([np.interp(t, s, q[:, k]) for k in range(p.shape[1])], 1)
_o = closed(OUT, 3000); _i0, _i1 = _o[:, 1].argmin(), _o[:, 1].argmax(); _r = np.roll(_o, -_i0, 0); _k = (_i1 - _i0) % 3000; _a = _r[:_k + 1]; _b = np.r_[_r[_k:], _r[:1]][::-1]; Y0, Y1 = _o[_i0, 1], _o[_i1, 1]
def half(y): return np.interp(y, _b[:, 1], _b[:, 0]), np.interp(y, _a[:, 1], _a[:, 0])
TOP = PchipInterpolator([.088, .098, .110, .124, .145, .165, .185, .205, .225, .245, .262, .285], [.186, .166, .1455, .1265, .1050, .0890, .0762, .0665, .0592, .0540, .0500, .0455])          # ridge of vamp and instep
YB = PchipInterpolator([.02, .045, .07, .10, .13, .17, .22, .26, .31], [-.0095, -.0110, -.0095, -.0060, -.0055, -.0085, -.0130, -.0175, -.0220]); YF = PchipInterpolator([.02, .10, .13, .16, .20, .25, .31], [.110, .116, .1155, .1100, .1065, .1080, .1140])
WX = PchipInterpolator([.02, .05, .08, .11, .15, .20, .25, .31], [.0360, .0372, .0375, .0390, .0418, .0465, .0535, .0600]); XC = PchipInterpolator([.02, .06, .10, .15, .20, .25, .31], [-.0005, -.0015, -.0050, -.0080, -.0100, -.0140, -.0195]); ZTOP = .300
SOLE, WELT = .0085, .0032          # thickness of sole and welt together, of the welt alone
def welt(y): return .0092 + .0208 * ss((.158 - y) / .092) + .0095 * np.clip((y - .200) / .085, 0, 1) ** 1.7          # upper face of the welt: on the heel, down through the arch, flat under the ball, a little spring at the toe
def _depth(h=.0008):
    """how far inside the outline a spot of the sole lies, as a table"""
    from tailor import inside
    gx, gy = np.arange(-.080, .081, h), np.arange(-.03, .310, h); q = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2); d = cKDTree(_o).query(q)[0]; d = np.where(inside(_o, q), d, -d).reshape(len(gx), len(gy)); return lambda x, y: map_coordinates(d, [(np.ravel(x) + .080) / h, (np.ravel(y) + .03) / h], order=1, mode="nearest").reshape(np.shape(x))
depth = _depth()
def last(p):
    """approximate signed distance to the last, negative inside"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; yc = np.clip(y, Y0 + .0008, Y1 - .0008); lo, hi = half(yc); xc, hw = (lo + hi) / 2, np.maximum((hi - lo) / 2, .006); zc = welt(yc) + .0125; hh = np.maximum(TOP(np.clip(y, .088, Y1)) - zc, .006)
    ridge = np.interp(y, [.10, .15, .20, .27], [-.003, -.0065, -.0070, -.0020]); up = np.maximum(z - zc, 0) / hh; dn = np.maximum(zc - z, 0) / .0155; tuck = 1 - .055 * dn ** 2; u = np.abs(x - xc - ridge * np.clip(up, 0, 1.2) ** 1.2) / (hw * tuck); g = ss((y - .185) / .050); u = u * (1 - g) + g * np.maximum(1 - depth(x, y) / (.047 * tuck), 0)          # over the toes the wall turns in from the outline on all sides alike
    e = np.interp(y, [.12, .20, .26], [2.10, 2.30, 2.35]); r = (u ** e + up ** e + 1e-12) ** (1 / e); a = (r - 1) * np.minimum(hw, hh)
    a = np.maximum(a, Y0 - y); t = np.clip(.112 - y, 0, None); a = a + .8 * np.where(t < .05, t * t / .10, t - .025) * ss((z - welt(yc) - .006) / .05)
    zz = np.clip(z, .02, .31); f, b = YF(zz), YB(zz); ry, my = (f - b) / 2, (f + b) / 2; w = WX(zz); n = np.interp(zz, [.05, .15, .30], [2.40, 2.25, 2.05]); s = ((np.abs((x - XC(zz)) / w) ** n + np.abs((y - my) / ry) ** n + 1e-12) ** (1 / n) - 1) * np.minimum(w, ry)
    k = .004 + .020 * ss((z - welt(yc) - .008) / .040); h = np.clip(.5 + .5 * (a - s) / k, 0, 1); return a * (1 - h) + s * h - k * h * (1 - h)
def grad(p, f=last, e=2e-4): return np.stack([f(p + d) - f(p - d) for d in np.eye(3) * e], -1) / (2 * e)
def onto(p, f=last, it=14, off=0.):
    """slide points along the gradient until they lie `off` outside the shape"""
    for _ in range(it): g = grad(p, f); p = p - np.clip(f(p) - off, -.012, .012)[..., None] * g / np.maximum((g * g).sum(-1, keepdims=True), .15)
    return p
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

# ---------------------------------------------------------------- upper
def grid_tris(n, m, wrap=True):
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing="ij"); a = i * m + j; b = i * m + (j + 1) % m; c = a + m; d = b + m; return np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]).astype(np.int32)
def even(P):
    """same spacing all along every column"""
    l = np.concatenate([np.zeros((1,) + P.shape[1:2]), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)]); t = np.linspace(0, 1, len(P)); Q = np.empty_like(P)
    for j in range(P.shape[1]):
        for k in range(3): Q[:, j, k] = np.interp(t * l[-1, j], l[:, j], P[:, j, k])
    return Q
_skin = {}
def skin(nr, nc, C=144, R=64):
    """bare upper: nr rows from just below the welt's edge to the top of the shaft, nc columns"""
    if "P" not in _skin:
        o = closed(OUT, C); y = o[:, 1]; B = np.c_[o, welt(y) + .001]; B = onto(B, it=10); B[:, 2] = welt(y) - .0015; ft, bk = float(YF(ZTOP)), float(YB(ZTOP)); a = np.linspace(0, 2 * np.pi, 4000, endpoint=False); n = 2.05; c, s = np.sin(a), -np.cos(a); E = np.c_[XC(ZTOP) + WX(ZTOP) * np.sign(c) * np.abs(c) ** (2 / n), (ft + bk) / 2 + (ft - bk) / 2 * np.sign(s) * np.abs(s) ** (2 / n), a * 0 + ZTOP]
        it = y.argmax(); s = np.where(np.arange(C) <= it, 1, -1); ye = PchipInterpolator([Y0, .03, .08, .13, .18, .23, Y1], [bk, .012, .052, .079, .097, .108, ft])(y); e = np.empty((C, 3))
        for q in (1, -1): k = np.nonzero((E[:, 0] - XC(ZTOP)) * q >= -1e-9)[0]; k = k[E[k, 1].argsort(kind="stable")]; m = s == q; e[m] = np.stack([np.interp(ye[m], E[k, 1], E[k, j]) for j in range(3)], 1)
        t = np.linspace(0, 1, R)[:, None, None]; K = e + (B - e) * .12; K[:, 2] = np.interp(y, [0, .10, .20, Y1], [.17, .13, .100, .085]); P = B * (1 - t) ** 2 + 2 * K * t * (1 - t) + e * t * t; P[1:-1] = onto(P[1:-1], it=22); P = even(P); P[1:-1] = onto(P[1:-1], it=8)
        for i in range(90): P[1:-1] = P[1:-1] * .3 + .175 * (np.roll(P[1:-1], 1, 1) + np.roll(P[1:-1], -1, 1) + P[2:] + P[:-2]); P[1:-1] = onto(P[1:-1], it=2)
        _skin["P"] = even(P)
    P = _skin["P"]; Q = np.concatenate([P, P[:, :1]], 1); Q = CubicSpline(np.linspace(0, 1, C + 1), Q, axis=1, bc_type="periodic")(np.linspace(0, 1, nc, endpoint=False)); Q = CubicSpline(np.linspace(0, 1, R), Q, axis=0)(np.linspace(0, 1, nr) ** 1.12); Q[1:-1] = onto(Q[1:-1], it=4); return Q
def seg_dist(y, z, pts):
    """signed distance in the side view to a smooth line (positive on its left), and the way along it"""
    p = np.asarray(pts, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = CubicSpline(l, p)(np.linspace(0, l[-1], 50)) if len(p) > 2 else p; best = np.full(y.shape, 1e9); sg = np.ones(y.shape); al = np.zeros(y.shape); L = 0
    for a, b in zip(q[:-1], q[1:]):
        ab = b - a; n2 = ab @ ab; t = np.clip(((y - a[0]) * ab[0] + (z - a[1]) * ab[1]) / n2, 0, 1); dy, dz = y - a[0] - t * ab[0], z - a[1] - t * ab[1]; d = np.hypot(dy, dz); m = d < best; best = np.where(m, d, best); sg = np.where(m, np.sign(ab[0] * dz - ab[1] * dy), sg); al = np.where(m, L + t * np.sqrt(n2), al); L += np.sqrt(n2)
    return best * sg, al
SEAM = .0600          # where vamp and counter meet at the side
def panels(p):
    """distances to the edges of the leather pieces (positive on the piece that lies on top) and the way along them"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; s = np.where(x > XC(np.clip(z, .02, .31)), 1., -1.); m = {}
    m["vamp"], m["vamp_l"] = seg_dist(y, z, [(SEAM, .0150), (SEAM + .0010, .0450), (SEAM + .0035, .0720), (.0720, .0920), (.0860, .1080), (.1020, .1290), (.1080, .1560), (.1300, .1780)]); m["vamp"] = -m["vamp"]          # rises over the instep to a rounded tongue
    m["counter"], m["counter_l"] = seg_dist(y, z, [(SEAM - .0006, .0150), (SEAM, .0450), (SEAM - .0010, .0700), (.0480, .0850), (.0330, .0930), (.0160, .1030), (.0040, .1180), (-.0300, .1260)])
    m["side"] = np.where(z > .080, y - np.interp(z, [.08, .15, .30], [SEAM + .001, .0520, .0470]), 1.)          # side seam of the shaft
    a = np.clip(np.abs(x + .0055), 0, .0599) / .0002; i = a.astype(int); a = a - i; at = lambda t: t[i] * (1 - a) + t[i + 1] * a; m["bug"] = (y - at(_bug[0])) / at(_bug[1]); m["bug_l"] = s * (at(_bug[2]) + .9 * np.maximum(.045 - z, 0)) + 1; return m          # the stitched figure behind the toes
_g = np.arange(0, .0604, .0002); _y = .2065 + .0135 * ss(_g / .021) - .0230 * ss((_g - .020) / .036); _s = np.sqrt(1 + np.gradient(_y, .0002) ** 2); _bug = _y, _s, np.cumsum(_s) * .0002          # its line on one half: way forward, slope, length
# creases across the ball of the foot, each its own: middle x, y, half length, slope, bend, depth
FOLDS = [(.014, .1560, .034, .22, 1.8, .55), (-.022, .1650, .034, -.20, 2.4, 1.00), (.020, .1720, .042, .20, .9, 1.20), (-.010, .1812, .030, .10, 2.2, .60), (.036, .1850, .022, .50, .0, .85), (-.034, .1800, .020, -.36, .0, .75), (.004, .1905, .034, -.08, 1.4, .95), (-.028, .1520, .016, -.60, .0, .40)]
def folds(p, side, w=.0021):
    """depth of the valleys and height of the rolls beside them, both 0..1"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; v = np.zeros(x.shape); r = np.zeros(x.shape); q = p.reshape(-1, 3); rng = np.random.default_rng(15 + side)
    for i, (x0, y0, L, sl, bd, dp) in enumerate(FOLDS):
        j = rng.uniform(-1, 1, 5); x0 = x0 + .006 * j[0]; y0 = y0 + .003 * j[1]; L = L * (1 + .25 * j[2]); s = x - x0; d = y - y0 - (sl + .12 * j[3]) * s - bd * s * s - .0026 * noise3(np.c_[q[:, 0] * 55, q[:, 2] * 55, np.full(len(q), i * 7.7 + side)], 5).reshape(x.shape); g = ss((L - np.abs(s)) / (.45 * L)) * dp * (1 + .3 * j[4]); ww = w * (.8 + .5 * ss(1 - np.abs(s) / L)); v = np.maximum(v, g * np.exp(-(d / ww) ** 2)); r = np.maximum(r, g * (np.exp(-((d - 2.6 * ww) / (1.7 * ww)) ** 2) + .8 * np.exp(-((d + 2.6 * ww) / (1.7 * ww)) ** 2)))
    top = ss((z - welt(y) - .013) / .026); return v * top, r * top
def coarse(p, side):
    """what the sculpt carries: thickness of the pieces, creases, a boot that has been worn for years; metres along the normal"""
    m = panels(p); q = p.reshape(-1, 3); y, z = p[..., 1], p[..., 2]; N = lambda k, s: noise3(q * k + side * 31., s).reshape(y.shape); st = lambda v, w=.0008: ss(v / w * .5 + .5); d = .0015 * st(m["vamp"]) + .0014 * st(m["counter"]) + .0011 * np.exp(-(m["side"] / .0022) ** 4) - .0004 * np.exp(-((m["bug"]) / .0024) ** 2) * ss((z - .03) / .01)
    v, r = folds(p, side); d += -.0025 * v + .0013 * r; an = np.exp(-((z - .122) / .022) ** 2) * ss((z - .09) / .02); d += an * .0022 * np.sin(z * 235 + 26 * y + 2.0 * N(26, 7)) * (.6 + .5 * N(17, 3)); sh = ss((z - .15) / .04); d += sh * (.0024 * N(17, 9) + .0010 * N(38, 12))          # slack at the ankle, the shaft gives a little everywhere
    d += .0010 * N(24, 19) * ss((z - welt(y) - .004) / .012) + .0003 * N(62, 11) - .0018 * np.exp(-((y - .250) / .016) ** 2) * ss((z - .045) / .008) * (.4 + .6 * N(34, 13)); return np.where(d > .0023, .0023 + .0007 * np.tanh((d - .0023) / .0007), d)          # the toe box has been knocked in a little; nothing stands out farther than the collider the jeans fell on
def upper(side, nr=210, nc=760, lining=14):
    """finished upper: outside, the shaft's bound edge, lining. Also per grid point the bare last, for finding seams and creases again"""
    P = skin(nr, nc); N = unit(grad(P)); U = P + N * coarse(P, side)[..., None]; n = unit(N[-1] * (1, 1, 0)); r = .0020; a = np.linspace(0, np.pi, 9)[1:]; roll = np.stack([U[-1] + (0, 0, r * np.sin(t)) - n * r * (1 - np.cos(t)) for t in a]); k = np.linspace(0, 1, lining + 1)[1:]
    my = lambda z: (YF(z) + YB(z)) / 2; zs = ZTOP - .10 * k; low = np.repeat(roll[-1:], lining, 0); low[..., 0] = (low[..., 0] - XC(ZTOP)) * (.985 * WX(zs) / WX(ZTOP))[:, None] + XC(zs)[:, None]; low[..., 1] = (low[..., 1] - my(ZTOP)) * (.985 * (YF(zs) - YB(zs)) / (YF(ZTOP) - YB(ZTOP)))[:, None] + my(zs)[:, None]; low[..., 2] = zs[:, None]
    G = np.concatenate([U, roll, low]); return dict(P=G, nout=nr, last=np.concatenate([P, np.repeat(P[-1:], len(G) - nr, 0)]))

# ---------------------------------------------------------------- welt, sole, heel
def edge(y): return .0014 + .0046 * ss((y - .066) / .030)          # how far the welt stands out: trimmed close round the heel
def rings(nc, prof):
    """rings round the outline; prof(y, top) gives [(out, z)]"""
    o = closed(OUT, nc); t = unit(np.roll(o, -1, 0) - np.roll(o, 1, 0)); nr = np.c_[t[:, 1], -t[:, 0]]; y = o[:, 1]; return np.stack([np.c_[o + nr * np.broadcast_to(a, y.shape)[:, None], np.broadcast_to(b, y.shape)] for a, b in prof(y, welt(y))]), o
def under(r, n=7):
    y = np.clip(r[:, 1], .030, .245); c = np.c_[np.interp(y, [.03, .12, .20, .245], [-.001, 0, .001, -.006]), y]; out = []
    for f in np.linspace(0, .98, n)[1:]: q = r.copy(); q[:, :2] = r[:, :2] * (1 - f) + c * f; q[:, 2] = welt(q[:, 1]) - SOLE + .0004; out.append(q)
    return np.stack(out)
def simple(y, top): e = edge(y); return [(-.004, top), (e, top), (e, top - SOLE + .001), (-.002, top - SOLE)]
def sole_prof(y, top):
    """welt with a rounded lip, the joint below it, the edge of the leather sole"""
    e = edge(y); w, s = WELT, SOLE; return [(-.0070, top - .0010), (-.0030, top - .0002), (0 * e, top), (e - .0016, top + .0001), (e - .0006, top - .0001), (e, top - .0009), (e, top - w + .0006), (e - .0005, top - w), (e - .0011, top - w - .0003), (e - .0004, top - w - .0007), (e, top - w - .0014), (e + .0001, top - s + .0022), (e - .0003, top - s + .0009), (e - .0014, top - s + .0001), (-.0020, top - s)]
def sole(nc=760, per=2):
    R, o = rings(nc, sole_prof); n = len(R); f = np.linspace(0, n - 1, (n - 1) * per + 1); R = PchipInterpolator(np.arange(n), R, axis=0)(f); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[o, o[:1]], axis=0), axis=1))]; t = unit(np.roll(o, -1, 0) - np.roll(o, 1, 0)); nr = np.c_[t[:, 1], -t[:, 0]]; wob = noise3(np.c_[o * 30, o[:, :1] * 0 + 3], 2) * .0005 + noise3(np.c_[o * 95, o[:, :1] * 0 + 7], 4) * .00022; R[..., :2] += nr[None] * (wob[None] * (f > 2)[:, None])[..., None]; return R, dict(u=l[:-1], len=l[-1], f=f)
BREAST = .0705
def heel(na=300, nb=90, nz=34):
    """stacked heel block: rings from the sole down to the floor; columns run round the back first, then along the breast"""
    o = np.roll(_o, -_i1, 0); k = o[:, 1] < BREAST; o = o[k]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]; a = np.linspace(0, l[-1], na); A = np.stack([np.interp(a, l, o[:, j]) for j in (0, 1)], 1); A[[0, -1], 1] = BREAST; t = np.linspace(0, 1, nb + 2)[1:-1]; Bx = A[-1] * (1 - t[:, None]) + A[0] * t[:, None]; Bx[:, 1] -= .0045 * np.sin(np.pi * t) ** .8; o = np.r_[A, Bx]; g = np.r_[np.ones(na), np.zeros(nb)]
    for _ in range(3): o = (np.roll(o, 1, 0) + 2 * o + np.roll(o, -1, 0)) / 4
    tg = unit(np.roll(o, -1, 0) - np.roll(o, 1, 0)); nr = np.c_[tg[:, 1], -tg[:, 0]]; nr = nr * np.sign(((o - o.mean(0)) * nr).sum()); f = np.linspace(0, 1, nz); y = o[:, 1]; back = ss((.050 - y) / .055); worn = .0026 * ss((.020 - y) / .026) * ss((o[:, 0] + .012) / .030); top = welt(y) - SOLE + .0006; P = []
    for q in f: r = o + nr * (.0010 * g - .0022 * g * q ** 1.3 - .0006 * np.exp(-((1 - q) / .03) ** 2))[:, None]; r = r + np.c_[0 * y, back * .0060 * q ** 1.2 - .0030 * q * (1 - g) - .0030 * q * ss((y - .062) / .008) * g]; P.append(np.c_[r, top * (1 - q) + worn * q])
    P = np.stack(P); c = P[-1].mean(0); B = np.stack([P[-1] * (1 - s) + np.r_[c[:2], 0] * s for s in (.03, .3, .65, .98)]); B[..., 2] = np.maximum(B[..., 2], P[-1][None, :, 2] * 0); return P, B, dict(g=g, f=f)

# ---------------------------------------------------------------- poses
def stand(w, side):
    """standing pose: the foot follows stance.py but with its sole flat on the floor, the shaft goes with the shin, the slack ankle takes the difference"""
    import tailor as T, stance; A, B = T.pose(), stance.pose(); s = "Left" if side > 0 else "Right"; i = T.IX[s + "Foot"]; M = B.A[i] @ np.linalg.inv(A.A[i]); u, _, v = np.linalg.svd(M[:2, :2]); R = np.eye(3); R[:2, :2] = u @ v; c = A.heads["mixamorig:" + s + "Foot"] * (1, 1, .35); c1 = (c - A.t[i]) @ M.T + B.t[i]; r = (w - c * (1, 1, 0)) @ R.T; r[..., :2] += c1[:2]
    j = T.IX[s + "Leg"]; L = B.A[j] @ np.linalg.inv(A.A[j]); q = (w - A.t[j]) @ L.T + B.t[j]; k = ss((w[..., 2:] - .080) / .130); return r * (1 - k) + q * k
def outward(q, t):
    a, b, c = (q[t[:, k]] for k in range(3)); return t if (np.cross(b - a, c - a) * (a + b + c - 3 * q.mean(0))).sum() > 0 else t[:, [0, 2, 1]]
def collider(nr=46, nc=108):
    """both boots closed and light, 1.5 mm fat: co, stand, tris"""
    P = skin(nr, nc); P = P + unit(grad(P)) * .0030; lid = np.stack([P[-1] * (1 - f) + P[-1].mean(0) * f for f in (.5, .98)]); bot = P[:1] * .02 + .98 * P[:1].mean(1, keepdims=True); U = np.concatenate([bot, P, lid]); R, _ = rings(nc, simple); R = np.concatenate([R[:1] * .02 + .98 * R[:1].mean(1, keepdims=True), R, under(R[-1], 4)]); H, B, _ = heel(60, 20, 5); H = np.concatenate([H[:1] * .02 + .98 * H[:1].mean(1, keepdims=True), H, B]); q, t = [], []; o = 0
    for G in (U, R, H): g = G.reshape(-1, 3); q.append(g); t.append(outward(g, grid_tris(*G.shape[:2])) + o); o += len(g)
    q, t = np.concatenate(q), np.concatenate(t); w = [to_world(q, s) for s in (1, -1)]; return np.concatenate(w), np.concatenate([stand(x, s) for x, s in zip(w, (1, -1))]), np.concatenate([t[:, [0, 2, 1]], t + len(q)]).astype(np.int32)

if __name__ == "__main__":
    co, st, t = collider(); np.savez(HERE + "/cache/boots_a.npz", co=co, stand=st, tris=t); print("boots_a:", len(co), "points, z %.4f to %.3f, standing %.4f to %.3f" % (co[:, 2].min(), co[:, 2].max(), st[:, 2].min(), st[:, 2].max()))
