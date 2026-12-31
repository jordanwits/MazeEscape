"""Chunky white nursing trainers gone grey, with laces and short ribbed socks. Local axes: X outwards (her left foot), Y heel -> toe, Z up, metres, floor at 0.
The upper is one grid: columns round the outline, rows from the sole up to the edge of the opening (collar and lace facings), so every edge lies on a grid line."""
import os, sys, time
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import ss, noise3, fbm

TURN = np.radians(10.5); ORG = np.array([.1355, .0993]); RT = np.array([np.cos(TURN), np.sin(TURN)]); FW = np.array([np.sin(TURN), -np.cos(TURN)])
def to_world(p, side=1):
    """side +1 = her left foot, -1 = right (mirror)"""
    q = np.empty_like(p); xy = ORG + p[..., 0:1] * RT + p[..., 1:2] * FW; q[..., 0] = xy[..., 0] * side; q[..., 1] = xy[..., 1]; q[..., 2] = p[..., 2]; return q
def to_local(w, side=1): q = np.array(w, float); r = q[..., :2] * (side, 1) - ORG; return np.stack([r @ RT, r @ FW, q[..., 2]], -1)

# ---------------------------------------------------------------- the last: the bare shape of the upper, a few mm round her foot
# outline at the widest height, closed: heel back -> outside -> toe -> inside
OUT = np.array([(-.0050, -.0080), (.0150, -.0045), (.0275, .0110), (.0325, .035), (.0345, .060), (.0385, .090), (.0460, .120), (.0525, .148), (.0552, .172), (.0535, .197), (.0470, .220), (.0372, .2405), (.0212, .2580), (.0005, .2680), (-.0195, .2695), (-.0355, .2622), (-.0460, .2465), (-.0503, .226), (-.0512, .203), (-.0502, .178), (-.0475, .150), (-.0452, .120), (-.0432, .090), (-.0418, .060), (-.0402, .035), (-.0350, .0110), (-.0235, -.0040)])
def closed(p, n, m=6000):
    """periodic spline through points, n evenly spaced points on it"""
    p = np.asarray(p, float); p = np.r_[p, p[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .75)]; q = CubicSpline(l, p, bc_type="periodic")(np.linspace(0, l[-1], m)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, s[-1], n, endpoint=False); return np.stack([np.interp(t, s, q[:, k]) for k in range(p.shape[1])], 1)
_o = closed(OUT, 3000); _i0, _i1 = _o[:, 1].argmin(), _o[:, 1].argmax(); _r = np.roll(_o, -_i0, 0); _k = (_i1 - _i0) % 3000; _a = _r[:_k + 1]; _b = np.r_[_r[_k:], _r[:1]][::-1]; Y0, Y1 = _o[_i0, 1], _o[_i1, 1]
def half(y): return np.interp(y, _b[:, 1], _b[:, 0]), np.interp(y, _a[:, 1], _a[:, 0])
TOP = PchipInterpolator([.080, .095, .110, .125, .140, .155, .170, .185, .200, .215, .230, .244, .2695], [.150, .141, .1305, .1195, .1095, .1005, .0920, .0848, .0790, .0752, .0728, .0708, .0680])
YB = PchipInterpolator([.02, .04, .06, .08, .095, .11, .13], [-.0070, -.0082, -.0078, -.0055, -.0035, -.0040, -.0060]); YF = PchipInterpolator([.02, .08, .10, .12, .14], [.105, .112, .1140, .1130, .1080])
WX = PchipInterpolator([.02, .04, .06, .08, .10, .12, .14], [.0365, .0372, .0390, .0398, .0396, .0400, .0410]); XC = PchipInterpolator([.02, .04, .06, .08, .10, .14], [-.0035, -.0037, -.0052, -.0070, -.0082, -.0092]); ZC, ZB = .043, .018
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
def _depth(h=.0008):
    """how far inside the outline a spot of the sole lies, as a table"""
    from tailor import inside
    gx, gy = np.arange(-.075, .076, h), np.arange(-.03, .295, h); q = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2); d = cKDTree(_o).query(q)[0]; d = np.where(inside(_o, q), d, -d).reshape(len(gx), len(gy)); return lambda x, y: map_coordinates(d, [(np.ravel(x) + .075) / h, (np.ravel(y) + .03) / h], order=1, mode="nearest").reshape(np.shape(x))
depth = _depth()
def last(p):
    """approximate signed distance to the last, negative inside"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; yc = np.clip(y, Y0 + .0008, Y1 - .0008); lo, hi = half(yc); xc, hw = (lo + hi) / 2, np.maximum((hi - lo) / 2, .006); hh = np.maximum(TOP(np.clip(y, .08, Y1)) - ZC, .006)
    ridge = np.interp(y, [.10, .15, .20, .25], [-.004, -.0100, -.0120, -.0060]); up = np.maximum(z - ZC, 0) / hh; dn = np.maximum(ZC - z, 0) / .05; u = np.abs(x - xc - ridge * np.clip(up, 0, 1.2) ** 1.2) / (hw * (1 - .10 * dn ** 1.5)); g = ss((y - .180) / .045); u = u * (1 - g) + g * np.maximum(1 - depth(x, y) / (.046 * (1 - .10 * dn ** 1.5)), 0)          # over the toes the wall turns in from the outline on all sides alike
    e = np.interp(y, [.12, .20, .25], [2.15, 2.35, 2.3]); r = (u ** e + up ** e + 1e-12) ** (1 / e); a = (r - 1) * np.minimum(hw, hh)
    a = np.maximum(a, Y0 - y); t = np.clip(.112 - y, 0, None); a = a + .8 * np.where(t < .05, t * t / .10, t - .025) * ss((z - .035) / .05)
    zz = np.clip(z, .02, .14); f, b = YF(zz), YB(zz); ry, my = (f - b) / 2, (f + b) / 2; w = WX(zz); s = ((np.abs((x - XC(zz)) / w) ** 2.35 + np.abs((y - my) / ry) ** 2.35 + 1e-12) ** (1 / 2.35) - 1) * np.minimum(w, ry)
    k = .004 + .018 * ss((z - .035) / .040); h = np.clip(.5 + .5 * (a - s) / k, 0, 1); return a * (1 - h) + s * h - k * h * (1 - h)
def grad(p, f=last, e=2e-4): g = np.stack([f(p + d) - f(p - d) for d in np.eye(3) * e], -1) / (2 * e); return g
def onto(p, f=last, it=14, off=0.):
    """slide points along the gradient until they lie `off` outside the shape"""
    for _ in range(it): g = grad(p, f); p = p - np.clip(f(p) - off, -.012, .012)[..., None] * g / np.maximum((g * g).sum(-1, keepdims=True), .15)
    return p

# ---------------------------------------------------------------- upper
def mid_x(y): return np.interp(y, [.105, .150, .190], [-.0085, -.0095, -.0095])          # middle of the lacing
def rim(n):
    """edge of the opening, n points, same direction as OUT: heel tab -> outside collar -> facing -> throat -> inside. Also a mask that is 1 on the lace facings"""
    hx = lambda s: [(-.0060 + s * .0135, -.001, .1130), (-.0070 + s * .027, .012, .1060), (-.0075 + s * .0345, .032, .0940), (-.0075 + s * .0375, .055, .0860), (-.0080 + s * .0370, .077, .0860), (-.0085 + s * .0315, .095, .0940), (-.0085 + s * .0220, .1075, .1080), (-.0085 + s * .0150, .1165, .1165)]
    fx = lambda s: [(mid_x(y) + s * g, y, TOP(y)) for y, g in ((.128, .0128), (.145, .0118), (.162, .0106), (.178, .0092), (.1875, .0062))]
    o, i = hx(1) + fx(1), hx(-1) + fx(-1); p = np.array([(-.0060, -.0040, .1145)] + o + [(mid_x(.19), .1912, TOP(.1912))] + i[::-1]); q = closed(onto(p), n); q = onto(q); return q
def grid_tris(n, m, wrap=True):
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing="ij"); a = i * m + j; b = i * m + (j + 1) % m; c = a + m; d = b + m; return np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]).astype(np.int32)
def welt(y): return .0330 + .0070 * ss((.050 - y) / .06) - .0020 * ss((y - .10) / .05) + .0065 * ss((y - .215) / .055)          # upper edge of the sole
def even(P):
    """same spacing all along every column"""
    l = np.concatenate([np.zeros((1,) + P.shape[1:2]), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)]); t = np.linspace(0, 1, len(P)); Q = np.empty_like(P)
    for j in range(P.shape[1]):
        for k in range(3): Q[:, j, k] = np.interp(t * l[-1, j], l[:, j], P[:, j, k])
    return Q
def skin(nr, nc):
    """bare upper: nr rows from just inside the sole to the opening, nc columns"""
    o = closed(OUT, nc); y = o[:, 1]; B = np.c_[o, welt(y) - .006]; B = onto(B, it=8); B[:, 2] = welt(y) - .006; E = rim(nc)
    # pair the two curves: equal shares of their own length, except that the toe gets its fair part of the throat
    lb = np.linspace(0, 1, nc, endpoint=False);
    def mark(C, ys, first):
        """share of the curve's length at which it passes y"""
        m = C[:, 1].argmax(); r = np.arange(m + 1) if first else np.arange(m, len(C)); v = C[r, 1]; v = v if first else v[::-1]; r = r if first else r[::-1]; return np.interp(ys, np.maximum.accumulate(v), r) / len(C)
    yb = np.array([.03, .08, .125, .165, .205, .245]); ye = np.array([.025, .073, .114, .140, .163, .182]); tb = np.r_[0, mark(B, yb, True), B[:, 1].argmax() / nc, mark(B, yb, False)[::-1], 1]; te = np.r_[0, mark(E, ye, True), E[:, 1].argmax() / nc, mark(E, ye, False)[::-1], 1]
    s = PchipInterpolator(tb, te)(lb) * nc; i = np.floor(s).astype(int) % nc; f = (s - np.floor(s))[:, None]; E = E[i] * (1 - f) + E[(i + 1) % nc] * f; t = np.linspace(0, 1, 40)[:, None, None]; bow = np.maximum(TOP(np.clip(B[:, 1], .08, Y1)) - .055, 0) * ss((B[:, 1] - .19) / .05); P = B * (1 - t) + E * t; P[..., 2] += np.sin(np.pi * t[..., 0]) * (.012 + bow)
    for _ in range(3): P[1:-1] = onto(P[1:-1], it=5); P = even(P)
    for _ in range(6): P[1:-1] = P[1:-1] * .4 + .15 * (np.roll(P[1:-1], 1, 1) + np.roll(P[1:-1], -1, 1) + P[2:] + P[:-2])
    P[1:-1] = onto(P[1:-1], it=5); l = np.linspace(0, 39, nr); i = np.minimum(l.astype(int), 38); f = (l - i)[:, None, None]; P = even(P); P = P[i] * (1 - f) + P[i + 1] * f; P[1:-1] = onto(P[1:-1], it=4); return P

# ---------------------------------------------------------------- sole
def low(y): return .0002 + .0135 * np.clip((y - .185) / .095, 0, 1) ** 1.9 + .0050 * np.clip((.030 - y) / .040, 0, 1) ** 1.8 + .0012 * ss((y - .085) / .02) * ss((.135 - y) / .02)          # tread height: slightly rocker-shaped
def sole_rings(nc, prof):
    """rings round the outline; prof(y, top, low) gives [(out, z)]"""
    o = closed(OUT, nc); t = np.roll(o, -1, 0) - np.roll(o, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); nr = np.c_[t[:, 1], -t[:, 0]]; y = o[:, 1]; return np.stack([np.c_[o + nr * np.broadcast_to(a, y.shape)[:, None], np.broadcast_to(b, y.shape)] for a, b in prof(y, welt(y), low(y))]), o
def under(r, n=6):
    y = np.clip(r[:, 1], .035, .225); c = np.c_[np.interp(y, [.03, .12, .23], [-.004, 0, .000]), y, low(y)]; out = []
    for f in np.linspace(0, .98, n)[1:]: q = r * (1 - f) + c * f; q[:, 2] = low(q[:, 1]) + (r[:, 2] - low(r[:, 1])) * (1 - f) ** 6; out.append(q)
    return np.stack(out)
def simple(y, top, lo): h = top - lo; return [(-.004, top), (.0035, top), (.0055, top - .003), (.0062, lo + h * .5), (.0070, lo + .006), (.0060, lo + .001), (.0030, lo)]

def sole_prof(y, top, lo):
    """midsole with a rounded lip, a groove all the way round, a thin line above the outsole; (out, z, name of the place)"""
    h = top - lo; f = .0012 * ss((.04 - y) / .05); g0, g1 = lo + .60 * h, lo + .44 * h; z = lambda q: lo + q * h
    return [(-.0050, top - .0040), (-.0012, top + .0002), (.0014, top + .0012), (.0034, top + .0007), (.0046, top - .0009), (.0052, top - .0034), (.0054, g0 + .0030), (.0052, g0 + .0009), (.0043, g0), (.0030, g0 - .0011), (.0030, g1 + .0013), (.0046, g1 + .0002), (.0058 + f, g1 - .0010), (.0063 + f, g1 - .0030), (.0065 + f, lo + .0088), (.0060 + f, lo + .0076), (.0050 + f, lo + .0070), (.0060 + f, lo + .0063), (.0068 + f, lo + .0054), (.0068 + f, lo + .0022), (.0056 + f, lo + .0006), (.0030, lo)]
NOTCH = .0098
def sole(nc=760, per=2):
    """rings of the finished sole, the lowest `under` it; also the way along the outline and along the profile"""
    R, o = sole_rings(nc, sole_prof); n = len(R); f = np.linspace(0, n - 1, (n - 1) * per + 1); R = PchipInterpolator(np.arange(n), R, axis=0)(f); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[o, o[:1]], axis=0), axis=1))]; u = l[:-1]; k = max(1, round(l[-1] / NOTCH)); c = np.abs((u / l[-1] * k) % 1 - .5); nt = ss((c - .31) / .07); t = np.roll(R[-1], -1, 0) - np.roll(R[-1], 1, 0); nr = np.c_[t[:, 1], -t[:, 0]]; nr /= np.linalg.norm(nr, axis=1, keepdims=True); low_ = ss((f - 17.6) / .8); wob = .0004 * noise3(np.c_[o * 34, o[:, :1] * 0 + 3], 2)
    R[..., :2] += nr[None] * (wob[None] * (f > 3)[:, None] - .0017 * low_[:, None] * nt[None])[..., None]; return R, dict(u=u, len=l[-1], notch=nt, f=f)

# ---------------------------------------------------------------- details of the upper, shared by sculpt and texture
def seg_dist(y, z, pts):
    """signed distance in the side view to a smooth line (positive on its left)"""
    p = np.asarray(pts, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = CubicSpline(l, p)(np.linspace(0, l[-1], 50)) if len(p) > 2 else p; best = np.full(y.shape, 1e9); sg = np.ones(y.shape); al = np.zeros(y.shape); L = 0
    for a, b in zip(q[:-1], q[1:]):
        ab = b - a; n2 = ab @ ab; t = np.clip(((y - a[0]) * ab[0] + (z - a[1]) * ab[1]) / n2, 0, 1); dy, dz = y - a[0] - t * ab[0], z - a[1] - t * ab[1]; d = np.hypot(dy, dz); m = d < best; best = np.where(m, d, best); sg = np.where(m, np.sign(ab[0] * dz - ab[1] * dy), sg); al = np.where(m, L + t * np.sqrt(n2), al); L += np.sqrt(n2)
    return best * sg, al
EDGE, COLLAR = .0185, .0270          # width of the lace facing, of the padded collar
def panels(p, e, f):
    """distances to the edges of the leather pieces, positive on the piece that lies on top. e: way to the opening's edge, f: 1 on the lace facing, 0 on the collar"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; q = (.069 - z) / .032; yb = .2290 - .054 * ss(q); sl = .054 * 6 * np.clip(q, 0, 1) * (1 - np.clip(q, 0, 1)) / .032; m = {}
    m["guard"] = (y - yb) / np.sqrt(1 + sl * sl); m["guard_l"] = np.where(x > 0, 1, -1) * z * 1.15 + x * .8 + 1
    a, l = seg_dist(y, z, [(.1290, .0240), (.1330, .0480), (.1455, .0720), (.1700, .0880)]); b, l2 = seg_dist(y, z, [(.0930, .0240), (.0970, .0480), (.1050, .0720), (.1120, .1050)]); sd = np.minimum(a, -b); st = np.where(f > .5, EDGE - e, -1.); m["stay"] = np.maximum(sd * (z < .105), st); m["stay_l"] = np.where(st > sd, y * 1.1 + np.where(x > 0, .0, .3), np.where(a < -b, l, l2) + 1)
    m["counter"], m["counter_l"] = seg_dist(y, z, [(-.0200, .0900), (.0060, .0850), (.0300, .0770), (.0540, .0650), (.0720, .0480), (.0790, .0240)]); m["counter"] = -m["counter"]
    m["collar"] = np.where(f > .5, -1., np.minimum(COLLAR - e, .112 - y)); m["collar_l"] = y * 1.2 + z; return m
# creases across the ball of the foot, each its own: middle x, y, half length, slope, bend, depth
FOLDS = [(.012, .1880, .042, .20, 1.6, 1.00), (-.022, .1955, .032, -.16, 2.2, .90), (.020, .2010, .034, .24, .8, 1.10), (-.008, .2085, .038, .04, 2.0, .95), (-.036, .1990, .020, -.42, .0, .90), (.037, .2090, .018, .46, .0, .85), (.004, .2160, .030, -.08, 1.2, .75), (.046, .1880, .016, .55, .0, .95), (-.044, .1860, .015, -.50, .0, .80)]
def folds(p, side, w=.0017):
    """depth of the valleys and height of the rolls beside them, both 0..1"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; v = np.zeros(x.shape); r = np.zeros(x.shape); q = p.reshape(-1, 3); rng = np.random.default_rng(5 + side)
    for i, (x0, y0, L, sl, bd, dp) in enumerate(FOLDS):
        j = rng.uniform(-1, 1, 5); x0 = x0 + .006 * j[0]; y0 = y0 + .003 * j[1]; L = L * (1 + .25 * j[2]); s = x - x0; d = y - y0 - (sl + .12 * j[3]) * s - bd * s * s - .0022 * noise3(np.c_[q[:, 0] * 60, q[:, 2] * 60, np.full(len(q), i * 7.7 + side)], 5).reshape(x.shape); g = ss((L - np.abs(s)) / (.45 * L)) * dp * (1 + .3 * j[4]); ww = w * (.8 + .5 * ss(1 - np.abs(s) / L)); v = np.maximum(v, g * np.exp(-(d / ww) ** 2)); r = np.maximum(r, g * (np.exp(-((d - 2.6 * ww) / (1.7 * ww)) ** 2) + .8 * np.exp(-((d + 2.6 * ww) / (1.7 * ww)) ** 2)))
    top = ss((z - .044) / .016); return v * top, r * top
def coarse(p, e, f, side):
    """what the sculpt carries: thickness of the pieces, padding, creases, a shoe that has been worn for years; metres along the normal"""
    m = panels(p, e, f); q = p.reshape(-1, 3); N = lambda k, s: noise3(q * k + side * 31., s).reshape(e.shape); st = lambda v, w=.0007: ss(v / w * .5 + .5); d = .0013 * st(m["guard"]) + .0013 * st(m["stay"]) * (1 - st(m["collar"])) + .0012 * st(m["counter"])
    puff = np.clip(e / COLLAR, 0, 1); c = st(m["collar"], .003); d += c * (.0036 * np.sin(np.pi * puff ** .8) ** .8 + .0007 * N(70, 3)) - .0008 * np.exp(-((m["collar"]) / .0016) ** 2) * (f < .5)
    v, r = folds(p, side); vamp = ss((.0006 - m["guard"]) / .004); d += (-.0021 * v + .0011 * r) * (.35 + .65 * vamp); y, z = p[..., 1], p[..., 2]
    an = np.exp(-((y - .098) / .016) ** 2) * ss((z - .045) / .02) * (1 - c); d += an * .0010 * np.sin(z * 330 + 60 * y + 2.2 * N(34, 7)); d += .0011 * N(26, 9) * ss((z - .036) / .012) + .0004 * N(62, 11) - .0016 * np.exp(-((y - .246) / .016) ** 2) * ss((z - .052) / .008) * (.5 + .5 * N(40, 13)); return d

def upper(side, nr=112, nc=760, lining=16):
    """finished upper: outside, rolled edge, lining. Also per grid point: way to the edge (negative inside), facing mask, bare last"""
    P = skin(nr, nc); N = grad(P); N /= np.linalg.norm(N, axis=-1, keepdims=True); l = np.concatenate([np.zeros((1, nc)), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)]); e = l[-1] - l; E = P[-1]; f = ss((E[:, 1] - .106) / .010); f = np.broadcast_to(f, e.shape); U = P + N * coarse(P, e, f, side)[..., None]
    n = N[-1]; dn = U[-4] - U[-1]; dn -= (dn * n).sum(1, keepdims=True) * n; dn /= np.linalg.norm(dn, axis=1, keepdims=True); r = (.0040 * (1 - f[0]) + .0010 * f[0])[:, None]
    for _ in range(12): n = (np.roll(n, 1, 0) + n + np.roll(n, -1, 0)) / 3; dn = (np.roll(dn, 1, 0) + dn + np.roll(dn, -1, 0)) / 3; r = (np.roll(r, 1, 0) + r + np.roll(r, -1, 0)) / 3
    n /= np.linalg.norm(n, axis=1, keepdims=True); a = np.linspace(0, np.pi, 11)[1:]; roll = np.stack([U[-1] - dn * r * np.sin(t) - n * r * (1 - np.cos(t)) for t in a]); er = np.stack([-(r[:, 0]) * t for t in a]); D = .030 * (1 - f[0]) + .012 * f[0]; k = np.linspace(0, 1, lining + 1)[1:]; lin_ = np.stack([roll[-1] + dn * D[:, None] * t for t in k]); el = np.stack([er[-1] - D * t for t in k])
    G = np.concatenate([U, roll, lin_]); return dict(P=G, e=np.concatenate([e, er, el]), f=np.broadcast_to(f[0], G.shape[:2]), nout=nr, last=np.concatenate([P, np.repeat(P[-1:], len(G) - nr, 0)]))

def tongue(side, nv=90, nu=120):
    """padded tongue: a closed flat tube from under the throat up past the collar"""
    yc = PchipInterpolator([0, .25, .5, .72, .86, 1], [.2020, .1760, .1480, .1240, .1140, .1105]); zc = PchipInterpolator([0, .25, .5, .72, .86, 1], [.0730, .0830, .1000, .1215, .1360, .1520]); v = np.linspace(0, 1, nv); w = np.interp(v, [0, .5, .75, 1], [.0180, .0235, .0275, .0300]); w = w * np.sqrt(np.clip(1 - np.clip((v - .90) / .1001, 0, 1) ** 2.6, 0, 1)); ph = np.linspace(0, 2 * np.pi, nu, endpoint=False); c, s = np.cos(ph), np.sin(ph); uu = np.sign(c) * np.abs(c) ** .85; tt = np.sign(s) * np.abs(s) ** .7
    X = mid_x(yc(v))[:, None] + w[:, None] * uu; p = np.stack([X, np.repeat(yc(v)[:, None], nu, 1) - .25 * np.abs(uu) ** 2 * .012, np.repeat(zc(v)[:, None], nu, 1) - 12 * (w[:, None] * uu) ** 2 * .9], -1); q = p.copy(); q = onto(q, off=0., it=10); n = grad(q); n /= np.linalg.norm(n, axis=-1, keepdims=True); up = np.clip((v - .74) / .26, 0, 1); off = -.0034 + .0060 * up ** 1.3; th = np.interp(v, [0, .2, .7, .92, 1], [.0020, .0036, .0060, .0078, .0030]); d = noise3(q.reshape(-1, 3) * 55 + side * 9, 6).reshape(q.shape[:2]) * .0007
    # above the last the tongue goes straight on, leaning a little forwards
    q[..., 2] = np.where(up[:, None] > 0, p[..., 2], q[..., 2]); q = q + n * (off[:, None] - th[:, None] / 2 + tt * th[:, None] / 2 + d * (tt > 0))[..., None]; return dict(P=q, v=v, u=uu, front=tt > 0)

def tube(path, w, h, up, sides=12, cap=True):
    """flat ribbon with rounded edges; also the way along and round it"""
    p = np.asarray(path, float); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); up = np.broadcast_to(up, p.shape); b = np.cross(up, t); b /= np.linalg.norm(b, axis=1, keepdims=True); n = np.cross(t, b); a = np.linspace(0, 2 * np.pi, sides, endpoint=False); c, s = np.cos(a), np.sin(a); c = np.sign(c) * np.abs(c) ** .8; w, h = (np.broadcast_to(q, len(p)).astype(float).copy() for q in (w, h))
    R = p[:, None] + b[:, None] * (c[None] * w[:, None] / 2)[..., None] + n[:, None] * (s[None] * h[:, None] / 2)[..., None]
    if cap: R = np.concatenate([p[:1, None] + (R[:1] - p[:1, None]) * .05, R, p[-1:, None] + (R[-1:] - p[-1:, None]) * .05])
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R.mean(1), axis=0), axis=1))]; return R, l
ROWS_Y = (.1235, .1375, .1510, .1640, .1765)
def eyelets(U):
    """five pairs of holes in the lace facing: position and outward normal, [row][outside, inside]"""
    P, e, f, k = U["P"], U["e"], U["f"], U["nout"]; N = kit.vertex_normals(P.reshape(-1, 3), grid_tris(*P.shape[:2])).reshape(P.shape); N = N if ((P[10] - P[10].mean(0)) * N[10]).sum() > 0 else -N; out = []
    for y in ROWS_Y:
        r = []
        for s in (1, -1): c = np.abs(P[:k, :, 1] - y) / .3 + np.abs(e[:k] - .0072) + (f[:k] < .6) * 1. + (s * (P[:k, :, 0] - mid_x(y)) < 0) * 1.; i = np.unravel_index(c.argmin(), c.shape); r.append((P[i], N[i]))
        out.append(r)
    return out
def rest(p, off, it=8):
    """lift points that lie deeper than `off` above the last out to there"""
    off = np.broadcast_to(off, len(p))
    for _ in range(it): d = last(p); g = grad(p); m = d < off; p = p + (np.clip(off - d, 0, .01) * m)[:, None] * g / np.maximum((g * g).sum(-1, keepdims=True), .3)
    return p
def laces(U, side):
    """criss-cross from the toe up, a bow on top with loops and ends lying on the shoe"""
    E = eyelets(U); out = []; W, H = .0062, .0017; nz = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    def over(a, b, lift, n=40):
        (x0, n0), (x1, n1) = a, b; t = np.linspace(0, 1, n)[:, None]; p = x0 * (1 - t) + x1 * t; h = np.interp(t[:, 0], [0, .07, .18, .5, .82, .93, 1], [-.0030, .0006, .0014, .0014 + lift, .0014, .0006, -.0030]); m = np.interp(t[:, 0], [0, .16, .30, .70, .84, 1], [-1, .0024, -.0008 + lift, -.0008 + lift, .0024, -1]); q = rest(p + nz(n0 * (1 - t) + n1 * t) * h[:, None], m); q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4; g = nz(grad(q)); w = np.interp(t[:, 0], [0, .1, .25, .75, .9, 1], [.0034, .0042, W, W, .0042, .0034]); return tube(q, w * (1 + .05 * noise3(np.c_[t * 9, t * 0 + lift * 999, t * 0 + side], 2)), H, g)
    k = len(E) - 1; out.append(over(E[k][0], E[k][1], .0002))
    for i in range(k, 0, -1): a, b = (0, 1) if i % 2 else (1, 0); out.append(over(E[i][a], E[i - 1][b], .0004)); out.append(over(E[i][b], E[i - 1][a], .0024))
    xm, y0 = float(mid_x(.118)), .1255; K = rest(np.array([[xm, y0, TOP(y0)]]), .0046)[0]; j = np.random.default_rng(3 + side).uniform(-1, 1, 8)
    for s in (0, 1): x0, n0 = E[0][s]; t = np.linspace(0, 1, 26)[:, None]; p = x0 * (1 - t) + K * t; h = np.interp(t[:, 0], [0, .15, .4, 1], [-.003, .0008, .0016, .0004]); q = rest(p + n0 * h[:, None], np.interp(t[:, 0], [0, .3, .6, 1], [-1, .002, .0010, .0045])); out.append(tube(q, np.interp(t[:, 0], [0, .12, .3, 1], [.0034, .0045, W, .0042]), H, nz(grad(q))))
    def lie(pts, w, n=90):
        """ribbon through (x from the middle, y, height above the last)"""
        c = np.array(pts, float); q = np.c_[c[:, 0] + xm, c[:, 1], TOP(c[:, 1]) - 7 * c[:, 0] ** 2]; q = onto(q, off=0, it=10); g = nz(grad(q)); q = q + g * c[:, 2:3]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; q = CubicSpline(l, q)(np.linspace(0, l[-1], n)); q = rest(q, np.interp(np.linspace(0, l[-1], n), l, c[:, 2]) * .8); g = nz(grad(q)); return tube(q, w, H, g)
    for s in (1, -1):
        a, b, c = j[:3] if s > 0 else j[3:6]; L = .036 + .004 * a; o = .003 * b
        out.append(lie([(s * .001, y0, .0056), (s * .012, y0 + .004, .0068), (s * .026, y0 + .011 + o, .0060), (s * L, y0 + .022 + o, .0046), (s * (L - .001), y0 + .031 + o, .0040), (s * (L - .010), y0 + .029 + o, .0044), (s * .013, y0 + .013, .0058), (s * .001, y0 + .002, .0062)], np.interp(np.linspace(0, 1, 90), [0, .08, .25, .75, .92, 1], [.0032, .0050, W, W, .0050, .0032])))          # loop, slumped over the facing
        out.append(lie([(s * .000, y0 + .001, .0050), (s * .008, y0 + .014, .0058), (s * (.019 + .003 * c), y0 + .030, .0042), (s * (.026 + .004 * a), y0 + .044, .0034), (s * (.036 + .003 * b), y0 + .056 + .004 * c, .0030)], np.interp(np.linspace(0, 1, 90), [0, .1, .25, .90, .93, 1], [.0032, .0050, W, W, .0026, .0024])))          # end, its tip bound
    t = np.linspace(0, 1, 30)[:, None]; g = nz(grad(K[None]))[0]; fw = nz(np.cross(np.array([1., 0, 0]), g)); q = K + fw * (t - .5) * .0088 + g * (.0036 * np.sin(np.pi * t) + .0002); out.append(tube(q, .0068, .0026, np.broadcast_to(g, q.shape))); return out
def ring(at, n, prof=((0, -.0014), (.0018, -.0012), (.0020, .0003), (.0026, .0009), (.0033, .0007), (.0037, -.0003)), sides=20):
    u = np.cross(n, (.1, 1, .2)); u /= np.linalg.norm(u); v = np.cross(n, u); a = np.linspace(0, 2 * np.pi, sides, endpoint=False); return np.stack([at + n * h + (u * np.cos(a)[:, None] + v * np.sin(a)[:, None]) * r for r, h in prof])

SOCK = (.060, .212)
def sock(side, nr=150, nc=300):
    """ribbed sock on her own ankle: horizontal rings, a slack turned-down top, a few slouched folds. World space, A-pose"""
    import tailor as T; m = T.Mannequin(level=1, boots=0); P = T.pose(); x = m.at(P); k = x[m.t][:, :, 0].min(1) * side > .01 if side > 0 else x[m.t][:, :, 0].max(1) < -.01; b = kit.BVH(x, m.t[k & (x[m.t][:, :, 2].max(1) < .40)]); z = np.linspace(*SOCK, nr); lo = x[(x[:, 0] * side > 0) & (x[:, 2] < .30)]; a = np.linspace(0, 2 * np.pi, nc, endpoint=False); D = np.c_[np.cos(a) * side, np.sin(a), a * 0]; R = np.empty((nr, nc, 3))
    zz = np.array([.05, .10, .13, .16, .20, .25]); C = np.array([[.130, .050], [.1345, .050], [.1355, .046], [.1365, .046], [.1375, .048], [.1375, .048]]); c = np.stack([np.interp(z, zz, C[:, i]) for i in (0, 1)], 1)
    for i in range(nr): o = np.tile([c[i, 0] * side, c[i, 1], z[i]], (nc, 1)); t, _, s = b.rays(o, D, 0, .2); s = np.where(t < 0, np.nan, s); g = np.isnan(s); s[g] = np.interp(a[g], a[~g], s[~g], period=2 * np.pi); R[i] = o + D * s[:, None]
    for _ in range(8): R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4; R = (np.roll(R, 1, 1) + 2 * R + np.roll(R, -1, 1)) / 4
    n = kit.vertex_normals(R.reshape(-1, 3), grid_tris(nr, nc)).reshape(R.shape); n = n * np.sign(((R - R.mean(1, keepdims=True)) * n).sum()); v = (z - SOCK[0]) / (SOCK[1] - SOCK[0]); q = R.reshape(-1, 3); h = z[:, None]; rib = np.abs(np.sin(a * 46)) ** .7 * .0009; band = ss((h - .178) / .002); slouch = ss((h - .112) / .02) * ss((.182 - h) / .02); w = h * 420 + 2.4 * noise3(np.c_[np.cos(a) * 1.6, np.sin(a) * 1.6, a * 0 + side * 3], 4)[None] + 1.4 * noise3(q * 30, 5).reshape(R.shape[:2])
    d = .0016 + rib[None] * (.45 + .55 * band) + .0007 * band + slouch * .0017 * np.maximum(np.sin(w), -.5) * (.55 + .7 * noise3(np.c_[np.cos(a) * 1.2, np.sin(a) * 1.2, a * 0 + side * 5 + 1], 9)[None] + .5 * noise3(q * 22, 15).reshape(R.shape[:2])) + .0005 * noise3(q * 60, 8).reshape(R.shape[:2]) + .0004 * np.exp(-((h - SOCK[1]) / .002) ** 2); R = R + n * d[..., None]; top = np.stack([R[-1] - n[-1] * .0016 + (0, 0, .0010), R[-1] - n[-1] * .0032 - (0, 0, .001), R[-1] - n[-1] * .0034 - (0, 0, .010)]); return dict(P=np.concatenate([R, top]), W=m, z=z)

def weights(p, side=1):
    from body import IX, NAMES
    W = np.zeros((len(p), len(NAMES))); s = "Left" if side > 0 else "Right"; toe = ss((p[:, 1] - .170) / .045) * ss((.13 - p[:, 2]) / .03); W[:, IX[s + "ToeBase"]] = toe; W[:, IX[s + "Foot"]] = 1 - toe; return W
def flat_foot(w, side):
    """standing pose: the shoe follows the foot of stance.py, but with its sole flat on the floor (the ankle takes the last three degrees)"""
    import tailor as T, stance; A, B = T.pose(), stance.pose(); i = T.IX[("Left" if side > 0 else "Right") + "Foot"]; M = B.A[i] @ np.linalg.inv(A.A[i]); u, _, v = np.linalg.svd(M[:2, :2]); R = np.eye(3); R[:2, :2] = u @ v; c = A.heads["mixamorig:" + ("Left" if side > 0 else "Right") + "Foot"] * (1, 1, .35); c1 = (c - A.t[i]) @ M.T + B.t[i]; r = (w - c * (1, 1, 0)) @ R.T; r[..., :2] += c1[:2]; return r
def collider(side=1, stand=False, nr=26, nc=120, bow=True):
    """closed, light version of the shoe for the trousers to fall on, tongue and laces included"""
    P = skin(nr, nc); n = grad(P); n /= np.linalg.norm(n, axis=-1, keepdims=True); P = P + n * .0018; ly = np.clip(P[-1][:, 1], .03, .185); ridge = np.c_[np.full(nc, -.009), ly, np.interp(ly, [.03, .07, .10, .115, .14, .185], [.108, .118, .142, .137, .1155, .0895])]; lid = np.stack([P[-1] * (1 - f) + ridge * f for f in (.35, .7, .98)]); U = np.concatenate([P[:1] * (1, 1, 0) + (0, 0, .03), P, lid])
    R, _ = sole_rings(nc, simple); B = under(R[-1], 4); R = np.concatenate([R[:1] * .02 + .98 * R[:1].mean(1, keepdims=True), R, B]); bot = U[:1] * .02 + .98 * U[:1].mean(1, keepdims=True); U = np.concatenate([bot, U]); q = np.concatenate([U.reshape(-1, 3), R.reshape(-1, 3)]); tu = grid_tris(*U.shape[:2]); tr = grid_tris(*R.shape[:2])[:, ::-1]; 
    t = np.concatenate([tu, tr + U.shape[0] * nc])
    if bow:
        for g in [tongue(side, 40, 48)["P"]] + [G[::2] for G, _ in laces(upper(side, 60, 380), side)]: t = np.concatenate([t, grid_tris(*g.shape[:2]) + len(q)]); q = np.concatenate([q, g.reshape(-1, 3)])
    W = weights(q, side); w = to_world(q, side); k = [0, len(tu), len(tu) + len(tr)]; w = flat_foot(w, side) if stand else w; k = k + [len(t)] if bow else k
    for z in (slice(i, j) for i, j in zip(k[:-1], k[1:])):
        a, b, c = (w[t[z][:, j]] - w[t[z]].mean((0, 1)) for j in range(3))
        if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0: t[z] = t[z][:, [0, 2, 1]]
    a, b, c = (w[t[:, j]] for j in range(3)); return w, t[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-9].astype(np.int32), W          # no triangles without area: they give the distance field NaNs
