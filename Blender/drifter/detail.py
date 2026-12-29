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

def stitch(s, d, pitch=.0034, ln=.0027, r=.00043, seed=0, gone=.05):
    """a row of thread: height and mask. A few stitches have broken and gone"""
    k = np.floor(s / pitch); f = (s / pitch - k - .5) * pitch; j = (hash1(k, seed) - .5) * .00022; e = np.hypot(np.maximum(np.abs(f) - (ln / 2 - r), 0), d + j); live = hash1(np.floor(k / 3), seed + 9) > gone
    return np.sqrt(np.clip(1 - (e / r) ** 2, 0, 1)) * r * live, ss((r * 1.05 - e) / .00022 + .5) * live

class Sheet:
    """accumulates height and masks for one set of points; res = spacing of the points, so nothing finer is drawn"""
    def __init__(self, q, res): self.q, self.res = q, res; n = len(q); self.h = np.zeros(n); self.thread = np.zeros(n); self.gap = np.zeros(n); self.rub = np.zeros(n); self.tone = np.zeros(n); self.mat = np.zeros(n, np.int8)
    def w(self, x): return max(x, 1.3 * self.res)
    def step(self, d, x=.0008): return ss(d / self.w(x) * .5 + .5)
    def groove(self, d, x, dp): self.h -= dp * min(1, x / self.w(x)) * np.exp(-(d / self.w(x)) ** 2); return self
    def row(self, s, d, off, seed=0, m=None, **k):
        """stitches sunk into the cloth at distance off from a line"""
        m = np.ones(len(d)) if m is None else m; e = d - off; self.groove(np.where(m > .5, e, 1), .0011, .00032); near = (np.abs(e) < .0012) & (m > .5)
        if self.res < .0009 and near.any(): a, b = stitch(s[near], e[near], seed=seed, **k); self.h[near] += a * 1.15 - .0001; self.thread[near] = np.maximum(self.thread[near], b)
        return self
    def ripple(self, s, d, amp, wave=.012, reach=.018, slant=.35, seed=0): self.h += amp * np.exp(-(np.abs(d) / reach) ** 2) * noise3(np.c_[(s + slant * d) / wave, d / .03, np.zeros(len(s))], seed + 31); return self      # a stitched edge draws up into little puckers
    def felled(self, ln, width=.0085, off=(.0018, .0068), amp=.0005, seed=0, reach=.03, h=.0009, over=True):
        """flat-felled seam lying on this side of a sewn edge"""
        d, s, out = ln(self.q, reach); a = np.abs(d)
        if over:
            self.h += h * self.step(width - a) * (a < reach * .98); self.groove(a, .0010, .0010); self.rub = np.maximum(self.rub, np.exp(-((a - width) / .0014) ** 2) * (a < reach * .98))
            for i, o in enumerate(off): self.row(s, a, o, seed + i)
        else: self.groove(a, .0012, .0008)
        return self.ripple(s, a, amp, seed=seed)
    def hem(self, ln, width=.020, amp=.0010, h=.0012, seed=0, rows=(-.0022,), reach=.05, wave=.014, **k):
        d, s, out = ln(self.q, reach); a = np.abs(d); self.h += h * self.step(width - a) * (a < reach * .98)
        for i, o in enumerate(rows): self.row(s, a, width + o, seed + i, **k)
        self.ripple(s, a - width * .5, amp, wave=wave, reach=width * .9, slant=.8, seed=seed); self.rub = np.maximum(self.rub, np.exp(-(a / .0022) ** 2)); return self
    def patch(self, P, h=.0016, bulge=.0, rows=(.0018, .0075), seed=0, open_top=None, amp=.0005, bag=.03, tone=0.0, wave=.013):
        """a piece of cloth sewn on: pocket, flap, patch. open_top = height of an edge that is not sewn down"""
        d, s = poly(self.q, P); i = d > -.03; self.h += h * self.step(d) * i + bulge * (1 - np.exp(-np.maximum(d, 0) / bag)) * (d > 0) * (1 + .5 * n2(self.q, 24, seed + 3)); m = np.ones(len(d))
        if open_top is not None: v = self.q[:, 1]; m = (v < open_top - .0008).astype(float); up = (np.abs(v - open_top) < .014) & (np.abs(d) < .012); self.h += np.where(up & (d > 0), .0014 * np.exp(-((open_top - v) / .010) ** 2), 0)
        for k, o in enumerate(rows): self.row(s, d, o, seed + k, m)
        self.groove(np.where(i, d + .0006, 1), .0011, .0009); self.gap = np.maximum(self.gap, np.exp(-((d + .0008) / self.w(.0009)) ** 2) * i); self.rub = np.maximum(self.rub, np.exp(-((d - .0008) / .0015) ** 2) * i); self.ripple(s, np.where(i, d, 1), amp, seed=seed, wave=wave); self.tone += tone * self.step(d) * i; return d, s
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

def jacket(piece, uv, res):
    side = -1 if piece.endswith("_r") else 1; q = uv * (side, 1); S = Sheet(q, res); u, v = q[:, 0], q[:, 1]; sd = 0 if side > 0 else 50
    if piece.startswith("front"):
        E = lambda e: ln("jf" + e, _JF.edge(e)); S.felled(E("side"), over=False); S.felled(E("arm"), .0085, seed=sd + 2); S.felled(E("sh"), over=False); S.hem(E("hem"), .021, seed=sd + 5)
        d, s, _ = E("cf")(q, .08); d = np.abs(d); S.h += .0011 * S.step(.040 - d) * (d < .079); S.row(s, d, .0022, sd + 7); S.row(s, d, .0378, sd + 8); S.row(s, d, .0325, sd + 9); S.ripple(s, d - .02, .0006, wave=.020, reach=.024, seed=sd + 3); S.rub = np.maximum(S.rub, np.exp(-(d / .0020) ** 2))
        S.patch(HANDP, .0017, .0032, (.0020, .0085), sd + 11, open_top=.225, amp=.0008); dd, _ = poly(q, HANDP); band = (dd > 0) & (v > .198); S.h += .0009 * S.step(v - .199) * (dd > 0); S.row(u, v, .2010, sd + 13, band.astype(float)); S.row(u, v, .2055, sd + 14, band.astype(float))
        S.patch(CHESTP, .0016, .0018, (.0020, .0085), sd + 17, amp=.0006); f, fs = S.patch(FLAP, .0030, .0010, (.0022, .0085), sd + 21, amp=.0006); S.row(u, v, .5045, sd + 23, (f > 0).astype(float))
        if side > 0:
            for k, y in enumerate(BUTTON_V): e = np.hypot(np.maximum(np.abs(u - BUTTONS_X) - .0085, 0), v - y); S.h += .0006 * np.exp(-((e - .0014) / S.w(.0009)) ** 2) - .0012 * np.exp(-(e / S.w(.0007)) ** 2); S.gap = np.maximum(S.gap, ss((.0010 - e) / .0006)); S.thread = np.maximum(S.thread, .8 * np.exp(-((e - .0017) / .0008) ** 2) * (res < .0009))       # worked buttonholes on his left front
        for y in (.4660,): e = np.hypot(np.maximum(np.abs(v - .4690) - .0060, 0), u - .133); S.h -= .0009 * np.exp(-(e / S.w(.0007)) ** 2); S.gap = np.maximum(S.gap, ss((.0009 - e) / .0006))
        cz = crease_field(q, .055, 3 + sd); S.h += .0007 * cz * np.exp(-((v - .30) / .20) ** 2)
    elif piece == "back":
        for s_ in "lr": S.felled(ln("jbs" + s_, _JB.edge("side_" + s_)), .0085, seed=30); S.felled(ln("jba" + s_, _JB.edge("arm_" + s_)), .0085, seed=33); S.felled(ln("jbh" + s_, _JB.edge("sh_" + s_)), .0085, seed=36)
        S.hem(ln("jbhem", _JB.edge("hem")), .021, seed=40); y = YOKE_V + .010 * np.cos(u / .24 * np.pi / 2 * 1.2); d = v - y; S.h += .0010 * S.step(d); S.groove(d + .0006, .0010, .0009); S.gap = np.maximum(S.gap, .8 * np.exp(-((d + .0008) / S.w(.0009)) ** 2)); S.row(u, d, .0020, 43); S.row(u, d, .0080, 44); S.ripple(u, d, .0006, seed=41); S.rub = np.maximum(S.rub, np.exp(-((d - .0006) / .0014) ** 2))
    else:
        E = lambda e: ln("js" + e, _js.edge(e)); S.felled(E("under_f"), .0085, seed=sd + 60); S.felled(E("under_b"), over=False); S.felled(E("cap_f"), over=False); S.felled(E("cap_b"), over=False)
        d = v; S.h += .0013 * S.step(.052 - d); S.row(u, d, .0022, sd + 63); S.row(u, d, .0495, sd + 64); S.row(u, d, .0440, sd + 65); S.ripple(u, d - .026, .0008, wave=.018, reach=.030, seed=sd + 62); S.rub = np.maximum(S.rub, np.exp(-(d / .0024) ** 2)); e = np.where(v < .10, np.abs(u - .062), 1); S.h += .0010 * S.step(.0105 - np.abs(u - .070)) * S.step(.118 - v); S.groove(np.where(v < .118, u - .0595, 1), .0010, .0010); S.gap = np.maximum(S.gap, .7 * np.exp(-(np.where(v < .118, u - .0592, 1) / .0009) ** 2))      # cuff and its slit
        if side > 0: S.patch(ELBOW, .0015, .0004, (.0030,), 71, amp=.0009, tone=1.0, wave=.010)
        k = np.exp(-((v - .250) / .11) ** 2) * (.45 + .55 * ss((.12 - np.abs(u + .02)) / .10)); S.h += .0012 * k * crease_field(q * (1, 1.7), .040, 9 + sd); S.h += .0005 * crease_field(q, .026, 12 + sd)
    S.h += .00042 * crease_field(q, .021, 21 + sd) + .00028 * crease_field(q, .0105, 25 + sd); return S.out()

# ---------------------------------------------------------------- collar (corduroy, wales run up and over the fold)
def collar(piece, uv, res):
    S = Sheet(uv, res); u, v = uv[:, 0], uv[:, 1]; import collar as C; P = _cached_collar(); w = .00031
    if res < .0012: S.h += .00045 * np.abs(np.cos(np.pi * u / .0027 + .5 * n2(uv, 30, 3))) ** .7
    for e in ("fall", "end_l", "end_r"): S.hem(ln("co" + e, P.edge(e)), .0075, seed=80, amp=.0006, h=.0007, rows=(-.0018,), reach=.03, wave=.011)
    S.h += .0006 * crease_field(uv, .030, 5); return S.out()
_col = {}
def _cached_collar():
    if "p" not in _col: import collar as C; _col["p"] = C.build().P["collar"]
    return _col["p"]

# ---------------------------------------------------------------- hoodie
_HF, _HB = HD.torso_pattern(); _hs = HD.sleeve_pattern(); KANG = np.array([(-.158, .006), (.158, .006), (.158, .078), (.150, .092), (.098, .208), (-.098, .208), (-.150, .092), (-.158, .078)])
def ribs(S, u, w, amp): S.h += amp * (np.abs(np.cos(np.pi * u / w)) ** .8 - .5) if S.res < w * .45 else 0; return S
def hoodie(piece, uv, res):
    S = Sheet(uv, res); u, v = uv[:, 0], uv[:, 1]
    if piece[:3] == "rib" or piece[:4] == "cuff": ribs(S, u + .0004 * n2(uv, 40, 3), .0042, .0009); S.ripple(u, v - .034, .0006, wave=.03, reach=.05, seed=5); S.rub = np.exp(-(v / .003) ** 2); return S.out()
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
    p = _hd["p"]; q = uv * (-1 if piece.endswith("_r") else 1, 1); S = Sheet(q, res); S.felled(ln("hoseam", p.edge("seam")), .0050, (.0012, .0040), .0005, h=.0005, seed=101); S.hem(ln("hofront", p.edge("front")), .026, seed=104, amp=.0014, h=.0011, wave=.020); S.felled(ln("honeck", p.edge("neck")), .0050, (.0040,), .0005, h=.0005, seed=107)
    e = np.hypot(q[:, 0] - .0145, q[:, 1] - .030); S.h += .0010 * np.exp(-((e - .0042) / S.w(.0010)) ** 2) - .0022 * ss((.0032 - e) / S.w(.0008)); S.gap = np.maximum(S.gap, ss((.0031 - e) / .0006)); S.mat[e < .0056] = 3; S.mat[e < .0027] = 4           # eyelet of the drawstring
    S.h += .0005 * crease_field(q, .030, 17) + .00025 * n2(q, 90, 4); return S.out()

# ---------------------------------------------------------------- jeans. canonical: u from the side seam to the crotch
_NF, _NB = JN.panels(); R_ = JN.RISE
BACKP = np.array([(.092, .150), (.098, .030), (.160, .002), (.222, .030), (.228, .150)]); RIP = (.150, -.392, .046, .0150, 8); RIP2 = (.120, -.175, .024, .0055, 4)          # middle, half size, loose threads
def strands(ru, rv, n, seed):
    """the white threads still hanging across a tear: where each starts and ends (in half widths), its height, sag and droop"""
    r = np.random.default_rng(seed); o = []
    for i in range(n):
        y = rv * (-.86 + 1.74 * (i + .5 + r.uniform(-.38, .38)) / n); a, b, dr = -1.08, 1.08, 0.
        if r.random() < .34: c = r.uniform(-.35, .45); a, b = (a, c) if r.random() < .5 else (c, b); dr = r.uniform(.0030, .0090)
        o.append((a, b, y, r.uniform(-.0034, .0034), r.uniform(.0002, .0052) * min(1, rv / .012), dr, r.uniform(.00036, .00058), r.uniform(0, 99)))
    return o
def strand_y(t, x, lens, rv):
    """height of one such thread over the tear"""
    a, b, y, sl, sag, dr, _, k = t; free = np.clip((x - a) / (b - a), 0, 1); free = free if a < -1 else 1 - free; return y * (.45 + .55 * lens ** .5) + sl * x - sag * np.clip(1 - x * x, 0, 1) - dr * free ** 3 * (dr > 0) + .0014 * noise3(np.c_[x * 2.3, x * 0 + k, x * 0], 11)
def tear_edge(x, u, ru, rv, seed):
    """upper and lower border of a tear, ragged by the broken ends of the blue threads"""
    z = np.zeros(len(x)); N = lambda f, k: noise3(np.c_[x * f, z + k * 3.7, z + .5], seed + k); lens = np.clip(1 - np.abs(x + .10 * N(1.1, 1)) ** 3.6, 0, 1) ** .62 * (.90 - .20 * x); k = np.floor(u / .0009)
    return lens, rv * lens * (.90 + .46 * N(2.1, 2) + .24 * N(6, 3)) - lens * .0030 * hash1(k, seed + 6) ** 2.5, -rv * lens * (1.02 + .44 * N(1.9, 4) + .26 * N(7, 5)) + lens * .0034 * hash1(k, seed + 7) ** 2.5
def tear(S, u, v, T, seed):
    """cloth worn through: the blue warp is gone, the white weft hangs across in loose threads, skin in the shadow behind"""
    a, b, ru, rv, n = T; x = (u - a) / ru; m = np.nonzero((np.abs(x) < 1.7) & (np.abs(v - b) < rv * 2.4 + .014))[0]
    if not len(m): return
    x, y, uu = x[m], (v - b)[m], u[m]; q = np.c_[uu, v[m]]; lens, top, low = tear_edge(x, uu, ru, rv, seed); d = np.where(np.abs(x) < 1.02, np.minimum(top - y, y - low), -np.hypot((np.abs(x) - 1.0) * ru, y)); hole = S.step(d, .0004); deep = S.step(d - .0004, .0016); col = hash1(np.floor(uu / .0008), seed + 8); row = hash1(np.floor(v[m] / .0007), seed + 9); out = np.maximum(-d, 0)
    th = np.zeros(len(m)); hi = np.full(len(m), -.0016)
    for t in strands(ru, rv, n, seed): e = np.abs(y - strand_y(t, x, lens, rv)); on = np.clip((t[6] + .5 * S.res - e) / max(S.res, .0002), 0, 1) * (x > t[0]) * (x < t[1]) * (.62 + .38 * ss(np.minimum(x - t[0], t[1] - x) / .2)); th = np.maximum(th, on); hi = np.maximum(hi, -.0016 + .0006 * on)
    fray = ss((.0016 + .0050 * col ** 1.6 - out) / .0010) * (1 - hole); thin = ss((.017 - out) / .013) * (1 - hole) * (.45 + .55 * row) * ss(1.45 - np.abs(x) + .3 * n2(q, 90, seed + 3)); S.h[m] += deep * hi + .0007 * np.exp(-(out / .0022) ** 2) * (1 - hole) - .0004 * thin * row + .0004 * fray * (col - .5)
    S.tone[m] = np.maximum(S.tone[m], np.maximum(fray * (.60 + .40 * col), .42 * thin)); dark = np.clip(.16 + .84 * np.exp(-np.maximum(top - y, 0) / .0042) + .40 * np.exp(-np.maximum(y - low, 0) / .0022), 0, 1); S.gap[m] = np.where(hole > .5, dark * (1 - .85 * th), S.gap[m]); S.mat[m] = np.where(hole > .5, 5, S.mat[m]); S.thread[m] = np.where(hole > .5, th, S.thread[m] * (hole < .3))
def roped(S, ln, off, width, seed, k=1.0, wave=.0075):
    """washed seams twist: a row of slanting pale puffs with dark dents between them, the mark of old jeans"""
    d, s, out = ln(S.q, .035); a = np.abs(d); m = np.nonzero((a < .030) & ~out)[0]; a, s = a[m], s[m]; z = np.zeros(len(m)); p = noise3(np.c_[(s + .8 * a) / wave, a / .02, z + seed], seed) + .45 * noise3(np.c_[(s + .8 * a) / (.42 * wave), a / .008, z + seed], seed + 1); e = np.exp(-((a - off) / width) ** 2) * k; S.rub[m] = np.maximum(S.rub[m], e * np.clip(.42 + 1.15 * p, 0, 1)); S.h[m] += .0007 * e * p
def trodden(S, ln, seed, back):
    """a hem that has been walked on: scuffed pale, single threads standing out, behind worn right through"""
    d, s, out = ln(S.q, .05); a = np.abs(d); m = np.nonzero(a < .030)[0]; a, s = a[m], s[m]; z = np.zeros(len(m)); N = lambda l, k: noise3(np.c_[s / l, z + k, z], seed + k); k = hash1(np.floor(s / .0008), seed + 3); w = np.maximum(.0040 + .0040 * N(.024, 1) + .0024 * N(.007, 2) + (.0075 * ss((N(.050, 3) + .30) / .5) if back else 0), .0010)
    worn = ss((w - a) / .0040) * (.40 + .60 * k); tip = .0010 + .0085 * k ** 2.4; ends = np.clip((tip - a) / (.45 * tip + .0004), 0, 1) * (.35 + .65 * ss((N(.018, 4) + .45) / .5)); S.tone[m] = np.maximum(S.tone[m], np.maximum(.72 * worn, ends)); S.h[m] += .0005 * ends * (k - .4) - .0005 * worn * hash1(np.floor(s / .0016), seed + 5)
    if back: k2 = hash1(np.floor(s / .0013), seed + 11); h = ss((.0100 * ss((N(.019, 6) + .02) / .42) - .0016 - a + .0030 * (k2 - .5)) / .0006); S.h[m] -= .0012 * h; gone = k2 < .55; S.gap[m] = np.maximum(S.gap[m], .86 * h * gone); S.tone[m] = np.where((h > .5) & gone, .20, S.tone[m]); S.thread[m] *= 1 - h
def jeans(piece, uv, res):
    flip = piece in ("front_l", "back_r"); q = uv * (-1 if flip else 1, 1); S = Sheet(q, res); u, v = q[:, 0], q[:, 1]; fr = piece.startswith("front"); P = _NF if fr else _NB; k = ("nf" if fr else "nb"); sd = 0 if piece.endswith("_l") else 40; E = lambda e: ln(k + e, P.edge(e))
    S.felled(E("side"), .0070, (.0018,), .0007, over=not fr, seed=sd + 110); S.felled(E("inseam"), .0095, (.0020, .0078), .0008, over=fr, seed=sd + 113); S.felled(E("rise"), .0095, (.0020, .0078), .0007, over=(piece in ("front_l", "back_l")), seed=sd + 116); S.hem(E("hem"), .0155, amp=.0016, h=.0016, seed=sd + 119, wave=.016, gone=.42); trodden(S, E("hem"), sd + 160, not fr); roped(S, E("hem"), .0125, .0052, sd + 171); roped(S, E("side"), .0050 if fr else .0045, .0050, sd + 173, .9); roped(S, E("side"), .0145, .0030, sd + 175, .55, .012); roped(S, E("inseam"), .0060, .0050, sd + 177, .55); roped(S, E("rise"), .0055, .0050, sd + 179, .8)
    w = P.edge("waist"); d, s, _ = E("waist")(q, .07); d = np.abs(d); S.h += .0016 * S.step(.038 - d) * (d < .069); S.row(s, d, .0025, sd + 121); S.row(s, d, .0358, sd + 122); S.ripple(s, d - .02, .0008, seed=sd + 123)
    if fr:
        L = ln("npocket", spline((.112, R_ - .004), (.100, R_ - .050), (.060, R_ - .088), (.004, R_ - .098))); d, s, out = L(q, .03); S.h += .0011 * S.step(d) * (np.abs(d) < .029); S.gap = np.maximum(S.gap, np.exp(-((d + .0008) / .0011) ** 2) * ~out); S.row(s, d, .0020, sd + 125); S.row(s, d, .0078, sd + 126); S.rub = np.maximum(S.rub, np.exp(-((d - .0006) / .0016) ** 2) * ~out)
        if piece == "front_l": J = ln("nfly", spline((JN.HF - .048, R_ - .030), (JN.HF - .047, .080), (JN.HF - .030, .048), (JN.HF + .004, .040))); d, s, _ = J(q, .055); S.h += .0010 * S.step(d) * (d < .0545) + .0006 * np.exp(-((d - .003) / .006) ** 2) * noise3(np.c_[s / .012, s * 0, s * 0], 133); S.rub = np.maximum(S.rub, .9 * np.exp(-((d - .0012) / .0020) ** 2)); S.gap = np.maximum(S.gap, .75 * np.exp(-((d + .0014) / .0016) ** 2)); S.row(s, d, .0016, 131); S.row(s, d, .0076, 132)
        tear(S, u, v, RIP if piece == "front_l" else RIP2, 7 if piece == "front_l" else 23)
        kn = np.exp(-((v + .40) / .085) ** 2); S.h += .0009 * kn * crease_field(q * (.7, 1.3), .045, 6 + sd); wh = np.exp(-(np.hypot(u - .235, (v - .02) * .9) / .12) ** 2); a = np.arctan2(v - .055, .33 - u); S.h += .0009 * wh * np.abs(np.sin(a * 13 + .6 * n2(q, 20, 3))) ** 3          # knee folds; whiskers fanning out from the fly
    else:
        S.patch(BACKP, .0014, .0012, (.0018, .0075), sd + 141, open_top=.150, amp=.0007); d, _ = poly(q, BACKP); S.row(u, v, .1360, sd + 143, (d > 0).astype(float)); y = .1880 - (u - .02) * .10; e = v - y; S.h += .0009 * S.step(e); S.row(u, e, .0020, sd + 145); S.row(u, e, .0078, sd + 146); S.groove(e, .001, .0007)
        kb = np.exp(-((v + .385) / .07) ** 2); S.h += .0011 * kb * crease_field(q * (.8, 1.4), .034, 8 + sd)
    st = ss((-.60 - v) / .12); S.h += .0008 * st * crease_field(q * (.8, 1.3), .034, 10 + sd) + .00035 * crease_field(q, .020, 23 + sd) + .00022 * crease_field(q, .0100, 27 + sd); return S.out()

FN = dict(jacket=jacket, collar=collar, hoodie=hoodie, hood=hood, jeans=jeans)
