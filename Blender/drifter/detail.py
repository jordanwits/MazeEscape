"""Everything a tailor or cobbler adds on top of the draped cloth: seams, stitches, hems, pockets, flaps, ribs, rips.
Each garment has one function of pattern coordinates (metres) that returns a height along the surface plus masks. The
high-poly sculpt evaluates it at mesh resolution, the texture bake evaluates the very same function at texel resolution."""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import ss, noise3
from tailor import arclen, resample, spline, line, inside
import fringe as FG

WORK = 4
def n2(q, f, seed=0, k=0.0): return noise3(np.c_[q[:, 0] * f, q[:, 1] * f, np.full(len(q), k + .37)], seed)
def hash1(i, seed=0): h = (i.astype(np.int64) * 374761393 + seed * 668265263) & 0xFFFFFFFF; h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF; return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0

class Line:
    """a drawn line on the pattern: signed distance (+ = left of its direction) and arc length for any point"""
    def __init__(self, p, step=.0006):
        p = np.asarray(p, float); self.L = arclen(p)[-1]; self.p = resample(p, max(2, int(self.L / step))); self.s = arclen(self.p); t = np.gradient(self.p, axis=0); self.t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12); self.tree = cKDTree(self.p)
    def __call__(self, q, reach=.05):
        d, i = self.tree.query(q, distance_upper_bound=reach, workers=WORK); far = i == len(self.p); i = np.where(far, 0, i); r = q - self.p[i]; t = self.t[i]; al = (r * t).sum(1); sd = t[:, 0] * r[:, 1] - t[:, 1] * r[:, 0]; s = self.s[i] + al
        out = (s < -.0004) | (s > self.L + .0004); sd = np.where(out, np.sign(sd + 1e-12) * d, sd); return np.where(far, reach, sd), np.where(far, 0, s), out | far

def poly(q, P, margin=.03):
    """signed distance to a closed outline (+ inside) and arc length along it"""
    P = np.asarray(P, float); d = np.full(len(q), -margin); s = np.zeros(len(q)); m = ((q > P.min(0) - margin) & (q < P.max(0) + margin)).all(1)
    if m.any():
        L = Line(np.r_[P, P[:1]]); a, b, _ = L(q[m], 1.0); r = np.abs(a); d[m] = np.where(inside(P, q[m]), r, -r); s[m] = b
    return d, s

def rrect(u0, v0, u1, v1, r=.006, n=5):
    """rounded rectangle, counter-clockwise from the lower left; r may be (ll, lr, ur, ul)"""
    r = np.broadcast_to(r, 4); o = []
    for (x, y), k, a0 in (((u0, v0), r[0], 180), ((u1, v0), r[1], 270), ((u1, v1), r[2], 0), ((u0, v1), r[3], 90)):
        c = np.array([x + k * (1 if x == u0 else -1), y + k * (1 if y == v0 else -1)]); a = np.radians(np.linspace(a0, a0 + 90, n)); o.append(c + k * np.c_[np.cos(a), np.sin(a)])
    return np.concatenate(o)

def stitch(s, d, pitch=.0034, ln=.0027, r=.00043, seed=0, gone=.05, lost=None):
    """a row of thread: height and mask. A few stitches have broken and gone; lost = (from, to), the one stretch where they are missing"""
    k = np.floor(s / pitch); f = (s / pitch - k - .5) * pitch; j = (hash1(k, seed) - .5) * .00022; e = np.hypot(np.maximum(np.abs(f) - (ln / 2 - r), 0), d + j); live = hash1(np.floor(k / 3), seed + 9) > gone
    if lost: live = live & (np.abs((k + .5) * pitch - sum(lost) / 2) > (lost[1] - lost[0]) / 2)
    return np.sqrt(np.clip(1 - (e / r) ** 2, 0, 1)) * r * live, ss((r * 1.05 - e) / .00022 + .5) * live

class Sheet:
    """accumulates height and masks for one set of points; res = spacing of the points, so nothing finer is drawn"""
    def __init__(self, q, res, **sew): self.q, self.res, self.sew = q, res, sew; n = len(q); self.h = np.zeros(n); self.thread = np.zeros(n); self.gap = np.zeros(n); self.rub = np.zeros(n); self.tone = np.zeros(n); self.mat = np.zeros(n, np.int8)
    def w(self, x): return max(x, 1.3 * self.res)
    def step(self, d, x=.0008): return ss(d / self.w(x) * .5 + .5)
    def groove(self, d, x, dp): self.h -= dp * min(1, x / self.w(x)) * np.exp(-(d / self.w(x)) ** 2); return self
    def row(self, s, d, off, seed=0, m=None, **k):
        """stitches sunk into the cloth at distance off from a line"""
        m = np.ones(len(d)) if m is None else m; e = d - off; self.groove(np.where(m > .5, e, 1), .0011, .00032); near = (np.abs(e) < .0012) & (m > .5)
        if self.res < .0009 and near.any(): a, b = stitch(s[near], e[near], seed=seed, **{**self.sew, **k}); self.h[near] += a * 1.15 - .0001; self.thread[near] = np.maximum(self.thread[near], b)
        return self
    def ripple(self, s, d, amp, wave=.012, reach=.018, slant=.35, seed=0): self.h += amp * np.exp(-(np.abs(d) / reach) ** 2) * noise3(np.c_[(s + slant * d) / wave, d / .03, np.zeros(len(s))], seed + 31); return self      # a stitched edge draws up into little puckers
    def felled(self, ln, width=.0085, off=(.0018, .0068), amp=.0005, seed=0, reach=.03, h=.0009, over=True, worn=1.):
        """flat-felled seam lying on this side of a sewn edge"""
        d, s, out = ln(self.q, reach); a = np.abs(d)
        if over:
            self.h += h * self.step(width - a) * (a < reach * .98); self.groove(a, .0010, .0010); self.rub = np.maximum(self.rub, worn * np.exp(-((a - width) / .0014) ** 2) * (a < reach * .98))
            for i, o in enumerate(off): self.row(s, a, o, seed + i)
        else: self.groove(a, .0012, .0008)
        return self.ripple(s, a, amp, seed=seed)
    def hem(self, ln, width=.020, amp=.0010, h=.0012, seed=0, rows=(-.0022,), reach=.05, wave=.014, **k):
        d, s, out = ln(self.q, reach); a = np.abs(d); self.h += h * self.step(width - a) * (a < reach * .98)
        for i, o in enumerate(rows): self.row(s, a, width + o, seed + i, **k)
        self.ripple(s, a - width * .5, amp, wave=wave, reach=width * .9, slant=.8, seed=seed); self.rub = np.maximum(self.rub, np.exp(-(a / .0022) ** 2)); return self
    def patch(self, P, h=.0016, bulge=.0, rows=(.0018, .0075), seed=0, open_top=None, amp=.0005, bag=.03, tone=0.0, wave=.013, close=None):
        """a piece of cloth sewn on: pocket, flap, patch. open_top = height of an edge that is not sewn down"""
        d, s = poly(self.q, P); i = d > -.03; self.h += h * self.step(d) * i + bulge * (1 - np.exp(-np.maximum(d, 0) / bag)) * (d > 0) * (1 + .5 * n2(self.q, 24, seed + 3)); m = np.ones(len(d))
        if open_top is not None: v = self.q[:, 1]; m = (v < open_top - .0008).astype(float); up = (np.abs(v - open_top) < .014) & (np.abs(d) < .012); self.h += np.where(up & (d > 0), .0014 * np.exp(-((open_top - v) / .010) ** 2), 0)
        for k, o in enumerate(rows): self.row(s, d, o, seed + k, m)
        self.groove(np.where(i, d + .0006, 1), .0011, .0009); self.gap = np.maximum(self.gap, np.exp(-((d + .0008) / self.w(.0009)) ** 2) * i); self.rub = np.maximum(self.rub, np.exp(-((d - .0008) / .0015) ** 2) * i); self.ripple(s, np.where(i, d, 1), amp if not close else amp * jk_bends(P, s, d, close), seed=seed, wave=wave); self.tone += tone * self.step(d) * i; return d, s          # close: the puckers would not fit together where an outline starts and where it turns sharply, so there they die away
    def out(self): return dict(h=self.h, thread=self.thread, gap=self.gap, rub=self.rub, tone=self.tone, mat=self.mat)

def crease_field(q, scale, seed, sharp=2.0):
    """criss-cross memory creases, 0..1, 1 on a crease"""
    w = .8 * n2(q, .6 / scale, seed + 5); p = np.c_[q[:, 0] / scale + w, q[:, 1] / scale + .7 * n2(q, .7 / scale, seed + 6), np.full(len(q), seed * 1.7)]; return (1 - np.abs(noise3(p, seed))) ** sharp

# ---------------------------------------------------------------- jacket
import jacket as JK, hoodie as HD, jeans as JN
_JF, _JB = JK.patterns()
CHEST = JK.POCKETS["chest"]; HAND = JK.POCKETS["hand"]; FLAP = np.array([(.0665, .5080), (.0665, .4700), (.0800, .4590), (.1330, .4520), (.1860, .4590), (.1995, .4700), (.1995, .5080)])          # flap: straight top, clipped corners
HANDP = rrect(.044, .040, .226, .225, (.022, .022, .001, .001)); CHESTP = rrect(.070, .392, .196, .490, (.012, .012, .001, .001))
BUTTON_V = [.050, .152, .254, .356, .458]; BUTTONS_X = .0005; ELBOW = rrect(.030, .180, .128, .315, .026, 7); YOKE_V = .508
_js = HD.sleeve_pattern(JK.SL, JK.SA, JK.SW, JK.SH, JK.DUCK)
_L = {}
def ln(key, p):
    if key not in _L: _L[key] = Line(p)
    return _L[key]

def jk_bends(P, s, d, close):
    """0 where an outline starts and along the line where two of its edges meet in a sharp corner, else 1: puckers that run along the outline would break off there"""
    q = resample(np.r_[P, P[:1]], 1200); l = arclen(q); k = max(2, int(round(.0025 / l[1]))); t = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12); q = q[:-1]; c = (t(np.roll(q, -k, 0) - q) * t(q - np.roll(q, k, 0))).sum(1); o = ss(np.minimum(s, l[-1] - s) / close); i = np.nonzero(c < .72)[0]
    for g in np.split(i, np.nonzero(np.diff(i) > 3)[0] + 1) if len(i) else (): m = g[c[g].argmin()]; e = np.abs(s - l[m]); o = np.minimum(o, ss((np.minimum(e, l[-1] - e) - np.abs(d) * np.sqrt((1 - c[m]) / (1 + c[m]))) / .010))
    return o
# the pocket on his right has come loose at its upper outer corner: the outline it has now, and the height of its mouth along u
JK_TIP = (.2100, .1850); JK_MOUTH = spline(JK_TIP, (.2030, .1911), (.1940, .1989), (.1850, .2067), (.1765, .2139), (.1690, .2196), (.1620, .2231), (.1530, .2246), (.1400, .2250), (.1200, .2250), (.1000, .2250)); JK_FOLD = np.array([(.1640, .2222), (.2238, .1640)]); JK_TORN = np.concatenate([HANDP[:10], spline((.2260, .1460), (.2264, .1560), (.2246, .1655), (.2196, .1738), (.2142, .1800), JK_TIP, n=20), JK_MOUTH[1:], HANDP[15:]])
JK_PIECE = dict(front_l=1, front_r=2, back=3, sleeve_l=4, sleeve_r=5); JK_LOST = dict(front=(.2660, .2805), yoke=(-.1190, -.1015))          # where on the whole jacket a few stitches are missing, apart from the torn corner
def jk_worn(S, a, s, seed, w=.0036, k=1.0, m=1.0):
    """an edge rubbed through to the pale core of the yarn: worst on the very edge, dying away over a centimetre. Width and strength swell slowly along it, or it would look drawn; quick changes would look like chipped paint"""
    n = lambda f, i: noise3(np.c_[s * f, np.full(len(s), i), np.full(len(s), .7)], seed); a = np.maximum(a, 0); b = w * (.62 + 1.05 * ss(.9 * n(10, .3) + .35 * n(34, 1.7) + .38)); S.rub = np.maximum(S.rub, k * m * (.34 + .66 * ss(.9 * n(8, 2.9) + .40 * n(29, 4.1) + .52)) * (.66 * np.exp(-(a / b) ** 1.7) + .34 * np.exp(-(a / (3.0 * b)) ** 1.3))); return S
def jk_corner(S, pts, m=1.0, r=.0062, k=1.0):
    """corners take the most rubbing"""
    d = cKDTree(np.array(pts, float)).query(S.q)[0] * (1 + .30 * n2(S.q, 120, 61)); S.rub = np.maximum(S.rub, k * m * (.70 * np.exp(-(d / r) ** 2) + .30 * np.exp(-(d / (2.1 * r)) ** 1.5))); return S
def jk_thread(S, p, r=.00040, m=1.0):
    """a loose bit of yarn lying on the cloth"""
    if S.res > .0009: return S
    e, _, out = ln("jt%s" % hash(np.asarray(p, float).round(6).tobytes()), p)(S.q, .004); e = np.abs(e); S.h += np.sqrt(np.clip(1 - (e / r) ** 2, 0, 1)) * r * 1.5; S.thread = np.maximum(S.thread, m * ss((r * 1.05 - e) / .00022 + .5)); S.gap = np.maximum(S.gap, .45 * np.exp(-((e - r * 1.7) / .0005) ** 2)); return S
def jk_holes(S, s, e, m, pitch=.0034):
    """needle holes where a row of stitches used to be"""
    f = np.abs((s / pitch + .5) % 1 - .5) * pitch; d = np.hypot(f, e); m = m * (np.abs(e) < .002) * min(1, (.0009 / S.res) ** 2); S.h -= .00045 * m * np.exp(-(d / S.w(.00045)) ** 2); S.gap = np.maximum(S.gap, .95 * m * ss((S.w(.00062) - d) / .00035 + .5)); return S

JK_SNAG = (.158, .312, 1.65, 1, "snag"); JK_HOLE = (.079, .246, 1.25, -1, "elbow")          # what a nail has torn in his left front, and the elbow of his right sleeve
def jk_bald(S, u, v, mid, size, seed):
    """canvas rubbed thin round the elbow: the pale core of the yarns shows, more of it towards the middle"""
    x, y = (u - mid[0]) / size[0], (v - mid[1]) / size[1]; q = np.c_[u, v]; r = np.hypot(x, y) + .30 * n2(q, 38, seed) + .16 * n2(q, 120, seed + 1); S.rub = np.maximum(S.rub, .62 * ss((1.10 - r) / .75) * (.50 + .50 * ss(.45 + 1.1 * n2(q * (.6, 1), 700, seed + 2) + .8 * n2(q, 190, seed + 3)))); S.h -= .0005 * ss((1.0 - r) / .5)

def jacket(piece, uv, res):
    side = -1 if piece.endswith("_r") else 1; q = uv * (side, 1); S = Sheet(q, res, gone=-1); u, v = q[:, 0], q[:, 1]; sd = 0 if side > 0 else 50; arm_ = ss((n2(uv, 30, 91) + .45 * n2(uv, 95, 92) - .04) / .42) * (.16 + .46 * ss((v - .47) / .09)); S.mat[:] = JK_PIECE[piece]
    if piece.startswith("front"):
        E = lambda e: ln("jf" + e, _JF.edge(e)); S.felled(E("side"), over=False); S.felled(E("arm"), .0085, seed=sd + 2, worn=arm_); S.felled(E("sh"), over=False); S.hem(E("hem"), .021, seed=sd + 5)
        d, s, _ = E("cf")(q, .08); d = np.abs(d); S.h += .0011 * S.step(.040 - d) * (d < .079); S.row(s, d, .0022, sd + 7); S.row(s, d, .0378, sd + 8); S.row(s, d, .0325, sd + 9, lost=JK_LOST["front"] if side > 0 else None); S.ripple(s, d - .02, .0006, wave=.020, reach=.024, seed=sd + 3)
        if side > 0: a = JK_LOST["front"][0]; jk_holes(S, s, d - .0325, (np.abs(s - sum(JK_LOST["front"]) / 2) < .0085) * 1.); jk_thread(S, spline((.0125, .571 - a), (.0141, .571 - a + .0010), (.0162, .571 - a - .0022), (.0156, .571 - a - .0068), (.0175, .571 - a - .0108), (.0169, .571 - a - .0152), (.0186, .571 - a - .0176)))          # the loose end hangs down beside its row
        sag = 0 * u if side > 0 else np.interp(u, JK_MOUTH[::-1, 0], JK_MOUTH[::-1, 1]) - .225; hp = HANDP if side > 0 else JK_TORN; loose = 0 * u if side > 0 else np.maximum(ss((v - .1440) / .003) * ss((u - .205) / .004), ss((.0125 - np.hypot(np.maximum(np.abs((u - .1985) * .76 - (v - .1915) * .65) - .020, 0), (u - .1985) * .65 + (v - .1915) * .76)) / .002)); dd, ds = S.patch(hp, .0017, .0032, (), sd + 11, open_top=.225 + sag, amp=.0008, close=.014); m = (v < .2242 + sag) * (loose < .5); ends = lambda k: 1. if side > 0 else (u < k) | (v < .160); S.row(ds, dd, .0020, sd + 11, m * ends(.1600)); S.row(ds, dd, .0085, sd + 12, m * ends(.1585)); vs = v - sag; band = (dd > 0) & (vs > .198) & (loose < .5) & (u < (9. if side > 0 else .1615 + .0020 * (vs < .2035))); S.h += .0009 * S.step(vs - .199) * (dd > 0) * (1 - (side < 0) * ss((u - .160) / .012)); S.row(u, vs, .2010, sd + 13, band.astype(float)); S.row(u, vs, .2055, sd + 14, band.astype(float))
        if side < 0:          # the corner hangs down and stands off; where the pocket used to be the cloth is clean, with the old needle holes in it
            r = np.hypot(u - JK_TIP[0], v - JK_TIP[1]); od = poly(q, HANDP)[0]; bare = S.step(od) * (1 - S.step(dd)) * (v > .135); S.h += (.0058 * np.exp(-(r / .026) ** 2)) * S.step(dd); S.tone = np.maximum(S.tone, bare); S.gap = np.maximum(S.gap, bare * np.clip(1.25 * np.exp(-(np.maximum(-dd, 0) / (.0098 + .0030 * n2(q, 60, 66))) ** 2.4), 0, 1) * ss((u - .150) / .022)); m = bare * (v > .150) * (v < .2236) * (S.gap < .75); jk_holes(S, v, u - .2240, m); jk_holes(S, v, u - .2175, m); S.gap = np.maximum(S.gap, .55 * np.exp(-((od + .0006) / .0010) ** 2) * ss((v - .150) / .004) * (u > .12))
            A_, B_ = JK_FOLD; w_ = B_ - A_; l_ = np.linalg.norm(w_); t_ = np.clip(((u - A_[0]) * w_[0] + (v - A_[1]) * w_[1]) / l_ ** 2, 0, 1); deep = ((u - A_[0]) * w_[1] - (v - A_[1]) * w_[0]) / l_; tri = np.minimum(t_ / .43, (1 - t_) / .57); fold = .0245 * (tri - .16 * tri ** 5) * (1 + .10 * n2(q, 90, 63) + .07 * n2(q, 330, 64)) * ((t_ > 0) & (t_ < 1)) * (np.abs(deep) < .030); over = S.step(fold - dd, .0006) * S.step(dd, .0006) * (fold > .0012); lip = fold - dd; S.h += .0020 * over * np.exp(-((dd - .16 * fold) / np.maximum(.34 * fold, .001)) ** 2) + .0011 * over; S.thread *= 1 - over; under = np.exp(-(np.maximum(-lip, 0) / .0030) ** 1.4) * (lip < 0) * (dd > 0) * ss((fold - .0012) / .003); S.gap = np.maximum(S.gap * (1 - over), .95 * under); S.rub = np.maximum(S.rub * (1 - over) * (1 - under), over * (.16 + .62 * np.exp(-(np.maximum(lip, 0) / (.0021 + .0015 * n2(q, 260, 65))) ** 1.5))); S.tone = np.maximum(S.tone, np.maximum(over * np.clip(.52 + .40 * n2(q, 75, 67) + .25 * n2(q, 240, 68), .1, .85), .75 * under))          # the corner has turned over: one sees the back of the cloth, clean but for its ragged edge, and under it a shadow
            S.rub = np.maximum(S.rub, .85 * np.exp(-(np.maximum(dd, 0) / (.0016 + .0012 * n2(q, 300, 8))) ** 2) * (dd > -.0004) * np.exp(-(r / .040) ** 2))
            for i, p in enumerate((((.1630, .2008), (.1656, .1998), (.1662, .1958), (.1690, .1925), (.1682, .1888)), ((.1612, .2054), (.1640, .2050), (.1652, .2026)), ((.1826, .1856), (.1810, .1838), (.1824, .1812), (.1811, .1786)), ((.2240, .2189), (.2251, .2180), (.2266, .2176)), ((.2175, .2203), (.2183, .2214), (.2197, .2220)), ((.2240, .2050), (.2252, .2068), (.2250, .2090)), ((.2240, .1520), (.2262, .1500), (.2268, .1452), (.2284, .1414), (.2280, .1378)), ((.2168, .1500), (.2150, .1470), (.2160, .1430)))): jk_thread(S, spline(*p, n=24), .00036 if i % 2 else .00042)          # ends of the broken seam, stubs of the old one
        S.patch(CHESTP, .0016, .0018, (.0020, .0085), sd + 17, amp=.0006, close=.014); f, fs = S.patch(FLAP, .0030, .0010, (.0022, .0085), sd + 21, amp=.0006, close=.014)          # its top edge has these two rows like the others
        if side > 0:
            for k, y in enumerate(BUTTON_V): e = np.hypot(np.maximum(np.abs(u - BUTTONS_X) - .0085, 0), v - y); S.h += .0006 * np.exp(-((e - .0014) / S.w(.0009)) ** 2) - .0012 * np.exp(-(e / S.w(.0007)) ** 2); S.gap = np.maximum(S.gap, ss((.0010 - e) / .0006)); S.thread = np.maximum(S.thread, .8 * np.exp(-((e - .0017) / .0008) ** 2) * (res < .0009))       # worked buttonholes on his left front
        for y in (.4660,): e = np.hypot(np.maximum(np.abs(v - .4690) - .0060, 0), u - .133); S.h -= .0009 * np.exp(-(e / S.w(.0007)) ** 2); S.gap = np.maximum(S.gap, ss((.0009 - e) / .0006))
        cz = crease_field(q, .055, 3 + sd); S.h += .0007 * cz * np.exp(-((v - .30) / .20) ** 2)
        S.rub *= .30 + .70 * ss(.5 + .8 * n2(q, 26, 71 + sd) + .4 * n2(q, 85, 72)); jk_worn(S, d, v, sd + 1, .0042); jk_worn(S, v, u, sd + 2, .0042); jk_worn(S, np.where(f > -.0005, np.maximum(f, 0), 1), fs, sd + 3, .0034, m=(v < .4995) * 1.); jk_worn(S, np.where(dd > -.0005, .225 - vs, 1), u, sd + 4, .0034); jk_worn(S, np.where(dd > -.0005, dd, 1), ds, sd + 5, .0022, .75)
        if side > 0: tear(S, u, v, JK_SNAG, 41, "rub")
        jk_corner(S, [(-.019, .001)], r=.013 if side < 0 else .020); jk_corner(S, [(.0675, .4710), (.0805, .4600), (.1855, .4600), (.1985, .4710)], f > -.0004); jk_corner(S, [(.0452, .2238), (.0512, .0470), (.2188, .0470), (.2248, .2238) if side > 0 else JK_TIP], dd > -.0004, .0085)
    elif piece == "back":
        for s_ in "lr": S.felled(ln("jbs" + s_, _JB.edge("side_" + s_)), .0085, seed=30); S.felled(ln("jba" + s_, _JB.edge("arm_" + s_)), .0085, seed=33, worn=arm_); S.felled(ln("jbh" + s_, _JB.edge("sh_" + s_)), .0085, seed=36)
        S.hem(ln("jbhem", _JB.edge("hem")), .021, seed=40); y = YOKE_V + .010 * np.cos(u / .24 * np.pi / 2 * 1.2); d = v - y; S.h += .0010 * S.step(d); S.groove(d + .0006, .0010, .0009); S.gap = np.maximum(S.gap, .8 * np.exp(-((d + .0008) / S.w(.0009)) ** 2)); S.row(u, d, .0020, 43); S.row(u, d, .0080, 44, lost=JK_LOST["yoke"]); S.ripple(u, d, .0006, seed=41); S.rub = np.maximum(S.rub, np.exp(-((d - .0006) / .0014) ** 2)); a = JK_LOST["yoke"][1]; b = YOKE_V + .0080 + .010 * np.cos(a / .24 * np.pi / 2 * 1.2); jk_holes(S, u, d - .0080, (np.abs(u - sum(JK_LOST["yoke"]) / 2) < .0100) * 1.); jk_thread(S, spline((a, b), (a - .0030, b + .0008), (a - .0060, b - .0030), (a - .0052, b - .0082), (a - .0082, b - .0118), (a - .0068, b - .0150)))
        S.rub *= .30 + .70 * ss(.5 + .8 * n2(q, 26, 73) + .4 * n2(q, 85, 74)); jk_worn(S, v, u, 6, .0040)
    else:
        E = lambda e: ln("js" + e, _js.edge(e)); S.felled(E("under_f"), .0085, seed=sd + 60); S.felled(E("under_b"), over=False); S.felled(E("cap_f"), over=False); S.felled(E("cap_b"), over=False)
        d = v; S.h += .0013 * S.step(.052 - d); S.row(u, d, .0022, sd + 63); S.row(u, d, .0495, sd + 64); S.row(u, d, .0440, sd + 65); S.ripple(u, d - .026, .0008, wave=.018, reach=.030, seed=sd + 62); S.rub = np.maximum(S.rub, np.exp(-(d / .0024) ** 2)); e = np.where(v < .10, np.abs(u - .062), 1); S.h += .0010 * S.step(.0105 - np.abs(u - .070)) * S.step(.118 - v); S.groove(np.where(v < .118, u - .0595, 1), .0010, .0010); S.gap = np.maximum(S.gap, .7 * np.exp(-(np.where(v < .118, u - .0592, 1) / .0009) ** 2))      # cuff and its slit
        if side > 0: S.patch(ELBOW, .0015, .0004, (.0030,), 71, amp=.0009, tone=1.0, wave=.010, close=.014)
        S.rub *= .30 + .70 * ss(.5 + .8 * n2(q, 26, 75 + sd) + .4 * n2(q, 85, 76)); jk_worn(S, v, u, sd + 7, .0046); jk_worn(S, np.where(v < .118, np.abs(u - .0595), 1), v, sd + 8, .0018, .62); jk_corner(S, [(.0605, .0005)], r=.008); jk_corner(S, [(.0600, .1165)], r=.0050, k=.60)
        if side < 0: jk_bald(S, u, v, (.078, .246), (.040, .034), 57); tear(S, u, v, JK_HOLE, 43, "rub")
        k = np.exp(-((v - .250) / .11) ** 2) * (.45 + .55 * ss((.12 - np.abs(u + .02)) / .10)); S.h += .0012 * k * crease_field(q * (1, 1.7), .040, 9 + sd); S.h += .0005 * crease_field(q, .026, 12 + sd)
    S.h += .00042 * crease_field(q, .021, 21 + sd) + .00028 * crease_field(q, .0105, 25 + sd); return S.out()

# ---------------------------------------------------------------- collar (corduroy, wales run up and over the fold)
def jk_inset(edges, off, step=.0002):
    """one line that keeps its distance from several edges in a row and turns the corners between them; also the way along it to each corner"""
    O = []
    for e in edges: p = resample(e, max(8, int(arclen(e)[-1] / step))); t = np.gradient(p, axis=0); O.append(p + off * np.c_[-t[:, 1], t[:, 0]] / np.linalg.norm(t, axis=1, keepdims=True))
    for k in range(len(O) - 1): d, j = cKDTree(O[k + 1]).query(O[k]); i = int(d.argmin()); O[k], O[k + 1] = O[k][:i + 1], O[k + 1][j[i]:]          # cut both where they cross
    return np.concatenate(O), np.cumsum([arclen(o)[-1] for o in O])
def collar(piece, uv, res):
    S = Sheet(uv, res, gone=-1); u, v = uv[:, 0], uv[:, 1]; P = _cached_collar(); E = [P.edge(e) for e in ("end_r", "fall", "end_l")]; p, L = jk_inset(E, .0057)
    d = np.min([np.abs(ln("co%d" % i, e)(uv, .03)[0]) for i, e in enumerate(E)], 0); a, s, _ = ln("corow", p)(uv, .03); pitch = .0034; k = np.r_[0, np.round(L / pitch) * pitch]; s = np.interp(s, np.r_[0, L], k)          # a needle hole falls exactly on each tip, so that the row turns there like one sewn in one go
    S.h += .0007 * S.step(.0075 - d); S.row(s, a, 0, 80); S.rub = np.maximum(S.rub, np.exp(-(d / .0030) ** 2)); S.ripple(s, d - .0040, .0006 * ss(np.min([np.abs(s - c) for c in k[1:3]], 0) / .016), wave=.011, reach=.0075, slant=.8, seed=80); S.h += .0006 * crease_field(uv, .030, 5)
    worn = np.clip(S.rub * (.5 + .5 * n2(uv, 60, 83)) + .8 * np.exp(-((v - .038) / .012) ** 2) * ss(n2(uv, 34, 84) + .35), 0, 1); w = np.abs(np.cos(np.pi * u / .0027 + .5 * n2(uv, 30, 3)))
    S.tone[:] = w ** .8 if res < .0012 else .64          # the wales by themselves, for the paint: neither hem nor crease may drown them
    if res < .0012: S.h += .00050 * (1 - .45 * worn) * w ** .7
    return S.out()
_col = {}
def _cached_collar():
    if "p" not in _col: import collar as C; _col["p"] = C.build().P["collar"]
    return _col["p"]

# ---------------------------------------------------------------- hoodie
_HF, _HB = HD.torso_pattern(); _hs = HD.sleeve_pattern(); KANG = np.array([(-.158, .006), (.158, .006), (.158, .078), (.150, .092), (.098, .208), (-.098, .208), (-.150, .092), (-.158, .078)])
def ribs(S, u, w, amp): S.h += amp * (np.abs(np.cos(np.pi * u / w)) ** .8 - .5) if S.res < w * .45 else 0; return S
def hoodie(piece, uv, res):
    S = Sheet(uv, res, gone=-1); u, v = uv[:, 0], uv[:, 1]
    if piece[:3] == "rib" or piece[:4] == "cuff":
        S.mat[:] = 1 + (piece[:4] == "cuff"); x = (u + .0005 * n2(uv, 40, 3)) / .0054; a = np.abs(np.cos(np.pi * x)); S.tone[:] = .5          # 5.4 mm from rib to rib, each a column of little loops
        if res < .0017: S.tone = ss((a - .12) / .62); S.h += .0013 * (a ** .7 - .5) + .00016 * a * np.cos(2 * np.pi * (v / .0021 + 1.1 * np.abs((x + .5) % 1 - .5))) * (res < .0008)
        S.ripple(u, v - .034, .0006, wave=.03, reach=.05, seed=5); S.rub = np.exp(-(v / .003) ** 2); return S.out()
    if piece == "front":
        for e in ("arm_l", "arm_r", "sh_l", "sh_r"): S.felled(ln("hf" + e, _HF.edge(e)), .0050, (.0012, .0040), .0004, h=.0004)
        d, s = S.patch(KANG, .0018, .0045, (.0022, .0062), 91, amp=.0008, bag=.045); slant = np.minimum(np.abs(poly(uv, KANG)[0]), 1); o = np.zeros(len(u))
        for sg in (1, -1): L = ln("kang%d" % sg, np.array([(.150 * sg, .092), (.098 * sg, .208)])); a, b, _ = L(uv, .04); a = np.abs(a); o = np.maximum(o, np.exp(-(a / .0045) ** 2)); S.gap = np.maximum(S.gap, np.exp(-((a) / .0016) ** 2) * (d < .0004) * (a < .03))
        S.h += .0020 * o * (d > 0); N = ln("hfneck", _HF.edge("neck")); a, b, _ = N(uv, .05); a = np.abs(a); S.groove(a, .0014, .0007); S.row(b, a, .0052, 95); S.ripple(b, a, .0005, seed=96)
    elif piece == "back":
        for e in ("arm_l", "arm_r", "sh_l", "sh_r"): S.felled(ln("hb" + e, _HB.edge(e)), .0050, (.0012, .0040), .0004, h=.0004)
    elif piece.startswith("sleeve"): S.h += .0008 * np.exp(-((v - .28) / .10) ** 2) * crease_field(uv, .035, 7)
    S.h += .0005 * crease_field(uv, .030, 14) + .00025 * n2(uv, 90, 4); return S.out()

_hd = {}
def hood(piece, uv, res):
    if not _hd: import hood as K; _hd["p"] = K.panel()
    p = _hd["p"]; q = uv * (-1 if piece.endswith("_r") else 1, 1); S = Sheet(q, res, gone=-1); S.felled(ln("hoseam", p.edge("seam")), .0050, (.0012, .0040), .0005, h=.0005, seed=101); S.hem(ln("hofront", p.edge("front")), .026, seed=104, amp=.0014, h=.0011, wave=.020); S.felled(ln("honeck", p.edge("neck")), .0050, (.0040,), .0005, h=.0005, seed=107)
    e = np.hypot(q[:, 0] - .0145, q[:, 1] - .030); S.h += .0010 * np.exp(-((e - .0042) / S.w(.0010)) ** 2) - .0022 * ss((.0032 - e) / S.w(.0008)); S.gap = np.maximum(S.gap, ss((.0031 - e) / .0006)); S.mat[e < .0056] = 3; S.mat[e < .0027] = 4           # eyelet of the drawstring
    S.h += .0005 * crease_field(q, .030, 17) + .00025 * n2(q, 90, 4); return S.out()

# ---------------------------------------------------------------- jeans. canonical: u from the side seam to the crotch
_NF, _NB = JN.panels(); R_ = JN.RISE
BACKP = np.array([(.092, .150), (.098, .030), (.160, .002), (.222, .030), (.228, .150)]); RIP = (.146, -.306, 1.0, 1, "knee"); RIP2 = (.128, -.148, 1.20, 1, "slit"); WORN = np.array([(.0970, .058), (.0977, .044), (.0988, .0308), (.112, .0246), (.127, .0179)])          # middle, size, mirrored or not, which hole. The first lies over the kneecap when he kneels; a pocket worn through at its lower corner
def tear(S, u, v, T, seed, pale="tone"):
    """a hole in the cloth: the threads that still hang across it are real strips of mesh (fringe.py), here is only their blurred light underneath, and what one sees behind lies in the shadow. pale: the mask that takes the bared fibres along the edge"""
    a, b, k, flip, kind = T; hw, hh = FG.BOX[kind]; m = np.nonzero((np.abs(u - a) < 1.35 * hw * k + .012) & (np.abs(v - b) < 1.35 * hh * k + .012))[0]
    if not len(m): return
    x, y, uu, vv = (u[m] - a) * flip / k, (v[m] - b) / k, u[m], v[m]; q = np.c_[uu, vv]; H = lambda dx=0., dy=0.: k * FG.hole(kind, x + dx / k, y + dy / k); d = H(); hole = S.step(d, .0004); deep = S.step(d - .0004, .0016); out = np.maximum(-d, 0); fine = min(1., .0008 / S.res)
    along, over = (.10, 1.) if kind != "slit" else (1., .10); c1 = n2(np.c_[uu * (over if kind == "slit" else 1), vv * along], 290, seed + 8); c2 = n2(np.c_[uu * (over if kind == "slit" else 1), vv * along], 1050, seed + 12) * fine; row = np.clip(.52 + .62 * n2(np.c_[uu * .10, vv], 900, seed + 9) * fine, 0, 1)
    x0, y0, *_ = FG.AT[kind]; th = FG.covered(np.c_[x0 + x + hw, y0 + y + hh], max(S.res, .0004) / k) * (np.abs(x) < hw) * (np.abs(y) < hh); up, lo = H(0., .0046), H(0., -.0024); dark = np.clip(.38 + .62 * ss((.0036 - up) / .0056) + .30 * ss((.0010 - lo) / .0024) + .34 * np.exp(-(np.maximum(d, 0) / .0017) ** 2), 0, 1)          # the cloth stands off the body: shadow under the upper edge, a little all round
    ang = n2(q, 46, seed + 3); wide = (.0034 + .0060 * ss(.5 + 1.3 * n2(q, 24, seed + 4))) * k ** .5; L = .0006 + .0036 * k ** .5 * np.clip(.34 + 1.05 * c1 + .60 * c2, 0, 1.4); fray = ss((L - out) / (.75 * L)) * (1 - hole)          # the yarns have let go one by one: ragged, but no yarn is wide enough to see as a block
    thin = ss((wide - out) / (.8 * wide)) * (1 - hole) * (.30 + .70 * row) * np.clip(.8 + 1.0 * ang, .1, 1); S.h[m] += deep * (-.0017 + .0006 * th) + (.0011 if kind != "knee" else .0008) * np.exp(-(out / .0024) ** 2) * (1 - hole) - .0004 * thin * row + .00026 * fray * c2; P_ = getattr(S, pale); lit = np.maximum(np.maximum(fray * (.78 + .22 * c2), .34 * thin), .80 * th * (1 - hole))
    if kind == "snag":          # the corner of cloth between the two cuts hangs down and has curled over: its back is pale, a shadow lies behind the curl
        R = np.array(FG.RING[kind], float) / 1000; at = np.c_[x, y]; g1, g2 = (cKDTree(resample(p, 120)) for p in (R[:7], np.r_[R[6:], R[:1]])); p0, w = R[0], R[6] - R[0]; al = ((x - p0[0]) * w[0] + (y - p0[1]) * w[1]) / (w @ w); fl = ss((g1.query(at)[0] - g2.query(at)[0]) / .0012 + .5) * ss(al / .18) * ss((1 - al) / .18) * (1 - hole); wd = k * .0034 * (.45 + .75 * np.sin(np.pi * np.clip(al, 0, 1))) * (1 + .22 * c1); curl = fl * S.step(wd - out, .0005); S.h[m] += .0021 * curl * np.exp(-((out - .45 * wd) / (.6 * wd)) ** 2) + .0010 * fl * np.exp(-out / .012); lit = np.maximum(lit * (1 - .5 * fl), .52 * curl * (.8 + .3 * c2)); S.gap[m] = np.maximum(S.gap[m], fl * (1 - curl) * .85 * np.exp(-np.maximum(out - wd, 0) / .0020))
    P_[m] = np.maximum(P_[m], np.clip(lit, 0, 1)); S.gap[m] = np.where(hole > .5, dark * (1 - .70 * th), S.gap[m]); S.mat[m] = np.where(hole > .5, 5 if pale == "tone" else S.mat[m] % 8 + 8, S.mat[m]); S.thread[m] = np.where(hole > .5, th, S.thread[m] * (hole < .3) * (1 - ss((.0024 - out) / .0010)))
def loose_ends(S, s, e, gone, seed, pitch=.0034):
    """where stitches of a row are missing: the needle holes, and the thread that hangs out at the last stitch. e: how far above the row"""
    i = np.nonzero((np.abs(e + .006) < .008))[0]; S_ = s[i]; y = -e[i]; g = np.floor(np.floor(S_ / pitch) / 3); dead = hash1(g, seed + 9) <= gone; m = np.zeros(len(s)); m[i] = dead; jk_holes(S, s, e, m, pitch)
    if S.res > .0013: return
    r = max(.00038, .42 * S.res)
    for sd in (-1, 1):
        nb = hash1(g + sd, seed + 9) > gone; s0 = (g + (sd > 0)) * 3 * pitch; j = g + 50 * (sd > 0); L = .0045 + .0070 * hash1(j, seed + 21); k = hash1(j, seed + 22); w = np.clip(y / L, 0, 1); x = s0 - sd * (.0004 + (.0004 + .0034 * k) * w + .0009 * np.sin(6.283 * (1.4 * w + k)) * ss(w * 3)); o = np.hypot(np.abs(S_ - x) * .86, np.maximum(y - L, 0) + np.maximum(-y, 0)); a = dead & nb & (hash1(j, seed + 23) > .22) & (o < 3 * r); a_ = i[a]; S.h[a_] += np.sqrt(np.clip(1 - (o[a] / r) ** 2, 0, 1)) * r * 1.3; S.thread[a_] = np.maximum(S.thread[a_], ss((r * 1.05 - o[a]) / .00022 + .5)); S.gap[a_] = np.maximum(S.gap[a_], .4 * np.exp(-((o[a] - r * 1.7) / .0005) ** 2))
def burst(S, u, v, ln, mid, long, seed):
    """a stretch of a seam that has come open: the leg in shadow between the two edges, both a little drawn back; a few stitches still hold, others hang from one side"""
    d, s, out = ln(S.q, .03); a = np.abs(d); m = np.nonzero((a < .012) & (np.abs(v - mid) < long / 2 + .004) & ~out)[0]
    if not len(m): return
    q = np.c_[u, v][m]; w = np.clip(1 - (2 * (v[m] - mid) / long) ** 2, 0, 1) ** .7 * .0022 * (1 + .80 * n2(q * (0, 1), 160, seed) + .5 * n2(q * (0, 1), 420, seed + 2)); g = np.floor(v[m] / .0031); k = hash1(g, seed + 5); y = np.abs(v[m] - (g + .5 + .5 * (hash1(g, seed + 6) - .5)) * .0031 - (k - .3) * 1.1 * d[m]); r = max(.00036, .45 * S.res); t = ss((r - y) / .00020 + .5) * ((k < .42) | (k < .74) & (d[m] * (hash1(g, seed + 7) - .5) > 0)); o = S.step(w - a[m], .0004) * (w > .0004); S.h[m] -= .0016 * o - .0007 * np.exp(-((a[m] - w) / .0018) ** 2) * (w > .0004); S.mat[m] = np.where(o > .5, 5, S.mat[m]); S.gap[m] = np.where(o > .5, .93 - .36 * ss((w - a[m]) / .0016), S.gap[m]); S.thread[m] *= 1 - ss((w * 3 - np.abs(a[m] - .0018)) / .001) * (w > .0004); S.thread[m] = np.where(o > .5, t, S.thread[m]); S.h[m] += .0013 * o * t; S.tone[m] = np.maximum(S.tone[m], .75 * (1 - o) * np.exp(-((a[m] - w) / .0011) ** 2) * (w > .0004) * (.6 + .4 * n2(q, 700, seed + 1)))
def thinned(S, u, v, mid, size, seed):
    """rubbed so thin that the white cross threads show, not yet a hole"""
    x, y = (u - mid[0]) / size[0], (v - mid[1]) / size[1]; m = np.nonzero(x * x + y * y < 3.2)[0]
    if not len(m): return
    q = np.c_[u, v][m]; r = np.hypot(x[m], y[m]) + .34 * n2(q, 30, seed) + .20 * n2(q, 85, seed + 1); row = hash1(np.floor((v[m] + .0004 * n2(q, 60, seed + 2)) / .00095), seed + 3); run = .5 + .8 * noise3(np.c_[u[m] * 55, np.floor(v[m] / .00095) * .37, u[m] * 0], seed + 4); a = ss((1.02 - r) / .50); S.tone[m] = np.maximum(S.tone[m], a * np.clip(.16 + .46 * row * np.clip(run, 0, 1), 0, .62)); S.h[m] -= .0004 * a * (.5 + .5 * row)
def roped(S, ln, off, width, seed, k=1.0, wave=.0075):
    """washed seams twist: a row of slanting pale puffs with dark dents between them, the mark of old jeans"""
    d, s, out = ln(S.q, .035); a = np.abs(d); m = np.nonzero((a < .030) & ~out)[0]; a, s = a[m], s[m]; z = np.zeros(len(m)); p = noise3(np.c_[(s + .8 * a) / wave, a / .02, z + seed], seed) + .45 * noise3(np.c_[(s + .8 * a) / (.42 * wave), a / .008, z + seed], seed + 1); e = np.exp(-((a - off) / width) ** 2) * k; S.rub[m] = np.maximum(S.rub[m], e * np.clip(.42 + 1.15 * p, 0, 1)); S.h[m] += .0007 * e * p
def trodden(S, ln, seed, back):
    """a hem that has been walked on: scuffed pale, single threads standing out, behind worn right through"""
    d, s, out = ln(S.q, .05); a = np.abs(d); m = np.nonzero(a < .030)[0]; a, s = a[m], s[m]; z = np.zeros(len(m)); N = lambda l, k: noise3(np.c_[s / l, z + k, z], seed + k); k = hash1(np.floor(s / .0008), seed + 3); w = np.maximum(.0040 + .0040 * N(.024, 1) + .0024 * N(.007, 2) + (.0075 * ss((N(.050, 3) + .30) / .5) if back else 0), .0010)
    worn = ss((w - a) / .0040) * (.40 + .60 * k); tip = .0010 + .0085 * k ** 2.4; ends = np.clip((tip - a) / (.45 * tip + .0004), 0, 1) * (.35 + .65 * ss((N(.018, 4) + .45) / .5)); S.tone[m] = np.maximum(S.tone[m], np.maximum(.72 * worn, ends)); S.h[m] += .0005 * ends * (k - .4) - .0005 * worn * hash1(np.floor(s / .0016), seed + 5)
    if back: h = ss((.0095 * ss((N(.019, 6) + .02) / .42) - .0010 - a + .0030 * (hash1(np.floor(s / .0013), seed + 11) - .5)) / .0016); S.h[m] -= .0011 * h; S.tone[m] = np.maximum(S.tone[m], h * (.45 + .50 * hash1(np.floor(s / .0009), seed + 12))); S.thread[m] *= 1 - h          # the fold itself worn through to the white threads inside
def wallet(S, u, v, seed):
    """years of a wallet in the same pocket: its outline rubbed pale into the cloth"""
    q = np.c_[u, v]; w = .0022 * n2(q, 26, seed); x, y = np.abs(u + .05 * (v - .08) - .160 + w) - .0400, np.abs(v - .0790 + w) - .0440; d = np.hypot(np.maximum(x + .006, 0), np.maximum(y + .006, 0)) + np.minimum(np.maximum(x, y) + .006, 0) - .006; e = np.exp(-(d / .0030) ** 2) * ss(.62 + .9 * n2(q, 34, seed + 1)) + .30 * ss((-d) / .006) * ss(.5 + 1.2 * n2(q, 60, seed + 2)); S.rub = np.maximum(S.rub, .72 * np.clip(e, 0, 1)); S.h += .0005 * ss(-d / .004)
def jeans(piece, uv, res):
    flip = piece in ("front_l", "back_r"); q = uv * (-1 if flip else 1, 1); S = Sheet(q, res); u, v = q[:, 0], q[:, 1]; fr = piece.startswith("front"); P = _NF if fr else _NB; k = ("nf" if fr else "nb"); sd = 0 if piece.endswith("_l") else 40; E = lambda e: ln(k + e, P.edge(e))
    S.felled(E("side"), .0070, (.0018,), .0007, over=not fr, seed=sd + 110); S.felled(E("inseam"), .0095, (.0020, .0078), .0008, over=fr, seed=sd + 113); S.felled(E("rise"), .0095, (.0020, .0078), .0007, over=(piece in ("front_l", "back_l")), seed=sd + 116); S.hem(E("hem"), .0155, amp=.0016, h=.0016, seed=sd + 119, wave=.016, gone=.30); loose_ends(S, *(lambda a: (a[1], np.where(a[2], 9, np.abs(a[0]) - .0133)))(E("hem")(q, .05)), .30, sd + 119); trodden(S, E("hem"), sd + 160, not fr); roped(S, E("hem"), .0125, .0052, sd + 171); roped(S, E("side"), .0050 if fr else .0045, .0050, sd + 173, .9); roped(S, E("side"), .0145, .0030, sd + 175, .55, .012); roped(S, E("inseam"), .0060, .0050, sd + 177, .55); roped(S, E("rise"), .0055, .0050, sd + 179, .8)
    w = P.edge("waist"); d, s, _ = E("waist")(q, .07); d = np.abs(d); S.h += .0016 * S.step(.038 - d) * (d < .069); S.row(s, d, .0025, sd + 121); S.row(s, d, .0358, sd + 122); S.ripple(s, d - .02, .0008, seed=sd + 123)
    if fr:
        L = ln("npocket", spline((.112, R_ - .004), (.104, R_ - .055), (.068, R_ - .108), (.004, R_ - .142))); d, s, out = L(q, .03); S.h += .0011 * S.step(d) * (1 - ss((d - .011) / .017)); S.gap = np.maximum(S.gap, np.exp(-((d + .0008) / .0011) ** 2) * ~out); S.row(s, d, .0020, sd + 125); S.row(s, d, .0078, sd + 126); S.rub = np.maximum(S.rub, np.exp(-((d - .0006) / .0016) ** 2) * ~out)
        if piece == "front_l": J = ln("nfly", spline((JN.HF - .048, R_ - .030), (JN.HF - .047, .080), (JN.HF - .030, .048), (JN.HF + .004, .040))); d, s, _ = J(q, .055); S.h += .0010 * S.step(d) * (d < .0545) + .0006 * np.exp(-((d - .003) / .006) ** 2) * noise3(np.c_[s / .012, s * 0, s * 0], 133); S.rub = np.maximum(S.rub, .9 * np.exp(-((d - .0012) / .0020) ** 2)); S.gap = np.maximum(S.gap, .75 * np.exp(-((d + .0014) / .0016) ** 2)); S.row(s, d, .0016, 131); S.row(s, d, .0076, 132)
        tear(S, u, v, RIP if piece == "front_l" else RIP2, 7 if piece == "front_l" else 23); thinned(S, u, v, *(((.132, -.318), (.040, .030)) if piece == "front_r" else ((.200, -.262), (.020, .015))), sd + 61)
        kn = np.exp(-((v + .40) / .085) ** 2); S.h += .0009 * kn * crease_field(q * (.7, 1.3), .045, 6 + sd); wh = np.exp(-(np.hypot(u - .235, (v - .02) * .9) / .12) ** 2); a = np.arctan2(v - .055, .33 - u); S.h += .0009 * wh * np.abs(np.sin(a * 13 + .6 * n2(q, 20, 3))) ** 3          # knee folds; whiskers fanning out from the fly
    else:
        S.sew = dict(gone=-1); S.patch(BACKP, .0014, .0012, (.0018, .0075), sd + 141, open_top=.150, amp=.0007); S.sew = {}; piece == "back_r" and (thinned(S, u, v, (.104, .034), (.013, .011), 71), wallet(S, u, v, 73)); d, _ = poly(q, BACKP); S.row(u, v, .1360, sd + 143, (d > 0).astype(float)); y = .1880 - (u - .02) * .10; e = v - y; S.h += .0009 * S.step(e); S.row(u, e, .0020, sd + 145); S.row(u, e, .0078, sd + 146); S.groove(e, .001, .0007)
        S.rub = np.maximum(S.rub, .9 * np.exp(-((_ := poly(q, BACKP)[0]) / .0022) ** 2) * ss((.066 - v) / .012) * ss((.135 - u) / .012)) if piece == "back_r" else S.rub          # the worn edge that the threads come out of
        kb = np.exp(-((v + .385) / .07) ** 2); S.h += .0011 * kb * crease_field(q * (.8, 1.4), .034, 8 + sd)
    if piece in ("front_l", "back_l"): burst(S, u, v, E("side"), -.188, .040, 91)
    st = ss((-.60 - v) / .12); S.h += .0008 * st * crease_field(q * (.8, 1.3), .034, 10 + sd) + .00035 * crease_field(q, .020, 23 + sd) + .00022 * crease_field(q, .0100, 27 + sd); return S.out()

FN = dict(jacket=jacket, collar=collar, hoodie=hoodie, hood=hood, jeans=jeans)
