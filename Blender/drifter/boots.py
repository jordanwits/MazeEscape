"""Scuffed lace-up work boot. Local axes: X outwards (his left foot), Y heel -> toe, Z up. Built as a sock-shaped grid
(s: shaft top -> toe, p: round the section) wrapped onto an implicit boot shape, then detailed; the game mesh is the same grid, coarser."""
import os, sys
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import ss, noise3, fbm

ORG = np.array([.1785, .1106]); RT = np.array([.928, .371]); FW = np.array([.371, -.928])
def to_world(p, side=1):
    """side +1 = his left foot, -1 = right (mirror)"""
    q = np.empty_like(p); xy = ORG + p[..., 0:1] * RT + p[..., 1:2] * FW; q[..., 0] = xy[..., 0] * side; q[..., 1] = xy[..., 1]; q[..., 2] = p[..., 2]; return q

# outline of the upper at the welt: closed curve, heel back -> outside -> toe -> inside
OUT = np.array([(-.001, -.0090), (.0270, .0055), (.0375, .032), (.0400, .062), (.0415, .092), (.0460, .124), (.0532, .155), (.0568, .182), (.0545, .207), (.0455, .232), (.0300, .2555), (.0098, .2745), (-.0120, .2825), (-.0325, .2745), (-.0452, .2530), (-.0518, .2270), (-.0535, .2020), (-.0478, .176), (-.0392, .148), (-.0360, .118), (-.0385, .090), (-.0402, .060), (-.0380, .031), (-.0272, .0055)])
def outline(n=400):
    p = np.r_[OUT, OUT[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = CubicSpline(l, p, bc_type="periodic")(np.linspace(0, l[-1], 4000)); m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, m[-1], n, endpoint=False); return np.c_[np.interp(t, m, q[:, 0]), np.interp(t, m, q[:, 1])]
_o = outline(2000); _i0, _i1 = _o[:, 1].argmin(), _o[:, 1].argmax(); _a = _o[_i0:_i1 + 1]; _b = np.r_[_o[_i1:], _o[:_i0 + 1]][::-1]
def half(y): return np.interp(y, _b[:, 1], _b[:, 0]), np.interp(y, _a[:, 1], _a[:, 0])
TOP = PchipInterpolator([.095, .110, .125, .145, .165, .185, .203, .218, .231, .246, .260, .271, .278, .2835], [.128, .119, .1065, .0918, .0795, .0690, .0614, .0566, .0560, .0546, .0498, .0428, .0352, .0240])
YF = PchipInterpolator([.02, .08, .11, .13, .15, .172, .20], [.120, .122, .118, .1085, .1035, .1025, .1040]); YB = PchipInterpolator([.02, .04, .06, .085, .11, .14, .172, .20], [-.0085, -.0095, -.0085, -.0040, -.0005, -.0010, -.0050, -.0080])
WX = PchipInterpolator([.02, .05, .08, .10, .13, .172, .20], [.0395, .0400, .0385, .0405, .0400, .0425, .0440]); ZB = .0095; ZTOP = .176

def ring_cols(n, N=900):
    """n places round the outline of N points, closer together where it bends (toe and heel)"""
    o = outline(N); d = np.roll(o, -1, 0) - o; l = np.linalg.norm(d, axis=1); a = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); b = np.abs(np.diff(np.r_[a, a[0] + 2 * np.pi * np.sign(a[-1] - a[0])])); w = .45 * l / l.sum() + .55 * b / b.sum(); c = np.r_[0, np.cumsum(w)]; return np.unique(np.round(np.interp(np.linspace(0, c[-1], n + 1), c, np.arange(N + 1))).astype(int))
def welt(y):
    """height of the sole's upper edge above the ground: 18 mm under the ball of the foot, a stacked heel, a little spring at the toe"""
    return .0185 + .0085 * ss((.150 - y) / .085) + .0085 * ss((y - .205) / .075) ** 1.3
def mid_x(y): return np.interp(y, [.105, .165, .200], [-.0065, -.0005, -.0010])          # middle of the lacing
def gap_half(z): return np.interp(z, [.060, .070, .080, .10, .13, .18], [.0066, .0076, .0092, .0125, .0145, .0155])          # half the opening between the facings

def field(p):
    """approximate signed distance to the bare boot shape"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; yc = np.clip(y, -.0080, .2822); lo, hi = half(yc); xc, hw = (lo + hi) / 2, np.maximum((hi - lo) / 2, .004); zt = TOP(np.clip(y, .095, .2835)); hh = np.maximum(zt - ZB, .006)
    lean = np.interp(y, [.10, .20, .27], [-.004, -.007, -.006]); v = np.clip((z - ZB) / hh, -.4, 3); u = (x - xc - lean * np.clip(v, 0, 1)) / hw; r = (np.abs(u) ** 2.5 + np.maximum(v, 0) ** 2.5 + 1e-12) ** (1 / 2.5)
    a = (r - 1) * np.minimum(hw, hh); a = np.maximum(a, ZB - z); a = np.maximum(np.maximum(a, y - .2835), -.0085 - y); t = np.clip(.110 - y, 0, None); a = a + .8 * np.where(t < .05, t * t / .10, t - .025) * ss((z - .026) / .055)          # near the sole the wall follows the outline all the way back
    zz = np.clip(z, .02, .20); f, b = YF(zz), YB(zz); ry, my = (f - b) / 2, (f + b) / 2; w = WX(zz); xc = np.interp(zz, [.02, .08, .11], [.0005, -.004, -.0065]); rr = (np.abs((x - xc) / w) ** 2.3 + np.abs((y - my) / ry) ** 2.3 + 1e-12) ** (1 / 2.3); s = (rr - 1) * np.minimum(w, ry); s = np.maximum(s, ZB - z)
    k = .003 + .019 * ss((z - .026) / .040); h = np.clip(.5 + .5 * (a - s) / k, 0, 1); return a * (1 - h) + s * h - k * h * (1 - h)

PIV = np.array([0, .136, .132]); YE = .2816; LEN = np.array([ZTOP - PIV[2], .165, YE - PIV[1]]); SEG = np.r_[0, np.cumsum(LEN)] / LEN.sum()          # the fan turns about a point well above the instep, so its rays never meet inside the leather
def s_fan(deg): return SEG[1] + (SEG[2] - SEG[1]) * np.asarray(deg, float) / 90          # where on the grid a ray of the fan is
def s_toe(y): return SEG[2] + (1 - SEG[2]) * (1 - (1 - (np.asarray(y, float) - PIV[1]) / (YE - PIV[1])) ** .8)          # ... and an upright slice through the forefoot
def sock(ns, np_):
    """grid of rays: horizontal slices down the shaft, a fan round the ankle, upright slices to the toe"""
    s = np.linspace(0, 1, ns); c = SEG; C = np.empty((ns, 3)); E = np.empty((ns, 3)); xe = sum(half(PIV[1])) / 2
    for i, q in enumerate(s):
        if q < c[1]: z = ZTOP - (q / c[1]) * (ZTOP - PIV[2]); C[i] = (-.0065, PIV[1] - .085, z); E[i] = (0, -1, 0)
        elif q < c[2]: f = (q - c[1]) / (c[2] - c[1]); a = f * np.pi / 2; r = .085 - .0135 * np.sin(2 * a) - .002 * f; E[i] = (0, -np.cos(a), -np.sin(a)); C[i] = PIV + E[i] * r; C[i, 0] = -.0065 * (1 - f) + xe * f
        else: f = (q - c[2]) / (1 - c[2]); y = PIV[1] + (YE - PIV[1]) * (1 - (1 - f) ** 1.25); lo, hi = half(y); C[i] = ((lo + hi) / 2, y, ZB + (TOP(y) - ZB) * .40); E[i] = (0, 0, -1)
    ph = np.linspace(0, 2 * np.pi, np_, endpoint=False); D = np.cos(ph)[None, :, None] * E[:, None, :] + np.sin(ph)[None, :, None] * np.array([1., 0, 0]); return s, ph, C, D       # p = 0 points at the heel / sole, pi at the lace side

def bare(ns=320, np_=256):
    """rays from the inside out to the boot shape: coarse steps first, then halving; rows are shared out over a few threads"""
    from concurrent.futures import ThreadPoolExecutor
    s, ph, C, D = sock(ns, np_); g = np.linspace(0, .16, 46)
    def rows(k):
        c, e = C[k, None, :], D[k]; n = e.shape[:2]; lo = np.zeros(n); hi = np.full(n, .16); todo = np.ones(n, bool)
        for r0, r1 in zip(g[:-1], g[1:]):
            out = field(c + e * r1) > 0; new = todo & out; lo[new], hi[new] = r0, r1; todo &= ~out
            if not todo.any(): break
        for _ in range(17): m = (lo + hi) / 2; o = field(c + e * m[..., None]) > 0; hi = np.where(o, m, hi); lo = np.where(o, lo, m)
        return c + e * hi[..., None]
    with ThreadPoolExecutor(4) as ex: P = np.concatenate(list(ex.map(rows, np.array_split(np.arange(ns), 16))))
    return P, s, ph

def grid_tris(n, m, wrap=True):
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing="ij"); a = i * m + j; b = i * m + (j + 1) % m; c = a + m; d = b + m; return np.concatenate([np.stack([a, c, d], -1).reshape(-1, 3), np.stack([a, d, b], -1).reshape(-1, 3)]).astype(np.int32)

def seg_dist(y, z, pts):
    """signed distance in the side view to a polyline (positive on its left)"""
    p = np.asarray(pts, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = CubicSpline(l, p)(np.linspace(0, l[-1], 60)) if len(p) > 2 else p; best = np.full(y.shape, 1e9); sg = np.ones(y.shape); al = np.zeros(y.shape); L = 0
    for a, b in zip(q[:-1], q[1:]):
        ab = b - a; n2 = ab @ ab; t = np.clip(((y - a[0]) * ab[0] + (z - a[1]) * ab[1]) / n2, 0, 1); dy, dz = y - a[0] - t * ab[0], z - a[1] - t * ab[1]; d = np.hypot(dy, dz); m = d < best; best = np.where(m, d, best); sg = np.where(m, np.sign(ab[0] * dz - ab[1] * dy), sg); al = np.where(m, L + t * np.sqrt(n2), al); L += np.sqrt(n2)
    return best * sg, al

def midline(y): lo, hi = half(np.clip(y, .0, .28)); return (lo + hi) / 2 - .004
def panels(p):
    """seam lines of the upper at any points: distances used by both the sculpt and the texture. Positive = on the overlapping piece."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; m = {}; xm = midline(y)
    m["cap"] = y - (.2255 - 7.0 * (x - xm + .003) ** 2)                                                      # toe cap over the vamp
    qd, ql = seg_dist(y, z, [(.1720, .0900), (.1600, .0660), (.1440, .0480), (.1300, .0330), (.1235, .0140)])            # quarters over the vamp
    m["counter"], m["counter_l"] = seg_dist(y, z, [(.0620, .0150), (.0560, .0400), (.0400, .0640), (.0170, .0800), (.0120, .1100), (.0100, .1800)])
    ln = np.where(z > .118, np.abs(x + .0065), np.abs(x - mid_x(y))); e = np.maximum(y - .1850, 0); m["front"] = (y > .085) & (z > .045); m["throat"] = np.where(m["front"], np.hypot(ln, e) - gap_half(z), .05)          # the opening ends in a half circle just behind the toe cap
    strip = np.interp(y, [.14, .20], [.0215, .0150]) - m["throat"]; f = strip > qd; m["quarter"] = np.where(m["front"], np.maximum(qd, strip), qd); m["quarter_l"] = np.where(m["front"] & f, y * 1.2 + np.where(e > 0, ln, 0), ql); return m          # quarters and lace facings are one piece

def detail(p, s, ph):
    """leather thickness, creases and slouch, in metres along the normal"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; m = panels(p); d = np.zeros(x.shape); q = p.reshape(-1, 3); N = lambda f, sd: noise3(q * f, sd).reshape(x.shape)
    st = lambda v, w=.0007: ss(v / w * .5 + .5); d += .0016 * st(m["cap"]) + .0005 * np.exp(-((m["cap"] - .0016) / .0016) ** 2) - .0006 * np.exp(-((m["cap"] + .0010) / .0012) ** 2); d += .0014 * st(m["quarter"]); d += .0012 * st(m["counter"]) * (y < .08); thr = m["front"] & (m["throat"] < 0)
    tn = ss(-m["throat"] / .0014 + .5) * ss((y - .088) / .012) * m["front"]; d -= tn * (.0034 - .0010 * ss(-m["throat"] / .009))                    # the tongue sits lower between the facings, a little padded
    d += .0008 * np.exp(-((m["throat"] - .0012) / .0014) ** 2) * m["front"] * (y > .09)                                                       # rounded edge of the facing
    fx = ss((y - .158 - .25 * np.abs(x)) / .012) * ss((.2235 - y) / .006) * ss((z - .026) / .010) * ss(m["throat"] / .004); w = y * 640 + 2.6 * N(30, 2) + 38 * x * np.sin(y * 50); on = .35 + .65 * ss((N(22, 5) + .15) / .5)
    d += fx * on * (-.0017 * np.clip(np.sin(w), 0, 1) ** 5 + .0008 * np.clip(-np.sin(w), 0, 1) + .0004 * N(70, 4))                                         # toe-bend creases: sharp valleys, soft rolls
    an = np.exp(-((z - .112) / .026) ** 2) * ss((.105 - y) / .02); w2 = z * 190 + 2.4 * N(24, 7) + 9 * (y - .05) * 6; d += an * .0017 * np.sin(w2); sh = ss((z - .125) / .03); d += sh * .0016 * N(30, 9)     # slouched ankle and shaft
    d += .0013 * np.exp(-((s[:, None] - .012) / .012) ** 2) + .0007 * N(26, 11) + .00012 * N(120, 13); return d

def normals(P, wrap=True):
    n, m = P.shape[:2]; t = grid_tris(n, m, wrap); return kit.vertex_normals(P.reshape(-1, 3), t).reshape(P.shape)

def upper(ns=420, np_=320):
    P, s, ph = bare(ns, np_); n = normals(P); c = P.mean(1, keepdims=True); 
    if ((P - c) * n).sum() < 0: n = -n
    U = P + n * detail(P, s, ph)[..., None]; k = np.cos(np.linspace(0, np.pi / 2, 9)[1:]) ; r = U[-1]; c = r.mean(0); cap = np.stack([c + (r - c) * max(q, .02) + np.array([0, .0014 * np.sqrt(1 - q * q), 0]) for q in k]); U = np.concatenate([U, cap]); st = s[1] - s[0]; s = np.r_[s, s[-1] + .045 * np.linspace(0, 1, 9)[1:]]       # rounded toe tip
    m = normals(U); m = m if (m[:-9] * n[:-1]).sum() > 0 else -m; return U, s, ph, m

def sole(nu=360, prof=None):
    """welt, midsole and heel block as rings swept round the outline"""
    o = outline(nu); t = np.roll(o, -1, 0) - np.roll(o, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); nr = np.c_[t[:, 1], -t[:, 0]]; y = o[:, 1]
    spring = .0085 * ss((y - .205) / .075) ** 1.3; heel = ss((.078 - y) / .004); top = welt(y); arch = .0115 * ss((y - .080) / .006) * ss((.135 - y) / .035); low = arch + spring + .0005
    R = [(-.004, top + .0026), (.0008, top + .0018), (.0044, top + .0010), (.0053, top - .0006), (.0050, top - .0034), (.0036, top - .0044), (.0042, top - .0062), (.0044 - .0012 * heel, low + .0035), (.0034 - .0012 * heel, low + .0008), (.0012, low)]
    P = np.stack([np.c_[o + nr * np.broadcast_to(a, y.shape)[:, None], b] for a, b in R]); return P, o

def under(low_ring, n=5):
    """flat bottom: rings shrinking to the foot's long axis"""
    c = low_ring.copy(); y = np.clip(c[:, 1], .035, .235); cx = np.interp(y, [.03, .12, .24], [0, .004, -.004]); ctr = np.c_[cx, y, c[:, 2]]; return np.stack([low_ring * (1 - f) + ctr * f for f in np.linspace(0, 1, n)[1:]])

def weights(p):
    """how a boot follows the foot: sole to the foot bone, toe to the toe bone, a little shin at the top of the shaft"""
    from body import IX, NAMES
    W = np.zeros((len(p), len(NAMES))); toe = ss((p[:, 1] - .165) / .05) * ss((.10 - p[:, 2]) / .02); shin = .75 * ss((p[:, 2] - .105) / .065) * ss((.13 - p[:, 1]) / .02); W[:, IX["LeftToeBase"]] = toe; W[:, IX["LeftLeg"]] = shin * (1 - toe); W[:, IX["LeftFoot"]] = 1 - W.sum(1); return W

def collider(side=1, ns=90, np_=64):
    """closed, light version of the boot for the jeans to fall on"""
    P, s, ph = bare(ns, np_); n = normals(P); c = P.mean(1, keepdims=True); n = n if ((P - c) * n).sum() > 0 else -n; P = P + n * detail(P, s, ph)[..., None] + n * .0015; S, o = sole(np_ * 2); B = under(S[-1], 3); SB = np.concatenate([S, B])
    top = P[:1] * .02 + .98 * P[:1].mean(1, keepdims=True); toe = P[-1:] * .02 + .98 * P[-1:].mean(1, keepdims=True); U = np.concatenate([top, P, toe]); lid = SB[:1].copy(); lid[..., :2] = lid[..., :2] * .02 + .98 * lid[..., :2].mean(1, keepdims=True); SB = np.concatenate([lid, SB])
    q = np.concatenate([U.reshape(-1, 3), SB.reshape(-1, 3)]); t = np.concatenate([grid_tris(*U.shape[:2]), grid_tris(*SB.shape[:2]) + U.shape[0] * U.shape[1]]); W = weights(q); w = to_world(q, side)
    a, b, c = (w[t[:, k]] for k in range(3)); vol = np.einsum("ij,ij->i", a - w.mean(0), np.cross(b, c)).sum()
    # make every shell face outwards
    k = len(grid_tris(*U.shape[:2])); f = lambda tt: np.einsum("ij,ij->i", w[tt[:, 0]] - w[tt].mean((0, 1)), np.cross(w[tt[:, 1]] - w[tt].mean((0, 1)), w[tt[:, 2]] - w[tt].mean((0, 1)))).sum()
    for z in (slice(0, k), slice(k, len(t))):
        if f(t[z]) < 0: t[z] = t[z][:, [0, 2, 1]]
    if side < 0:
        from body import IX
        W2 = np.zeros_like(W)
        for nme in ("Leg", "Foot", "ToeBase"): W2[:, IX["Right" + nme]] = W[:, IX["Left" + nme]]
        W = W2
    return w, t, W

if __name__ == "__main__":
    U, s, ph, n = upper(); S, o = sole(); B = under(S[-1]); m = U.shape[1]; k = S.shape[1]; tu = grid_tris(*U.shape[:2]); SB = np.concatenate([S, B]); ts = grid_tris(*SB.shape[:2])
    co = np.concatenate([to_world(U.reshape(-1, 3)), to_world(SB.reshape(-1, 3))]); t = np.concatenate([tu, ts + U.shape[0] * m]); np.savez(HERE + "/cache/boot_l.npz", co=co, tris=t); np.savez(HERE + "/cache/boot_local.npz", co=np.concatenate([U.reshape(-1, 3), SB.reshape(-1, 3)]), tris=t)
    print("boot verts", len(co), "z", co[:, 2].min().round(4), co[:, 2].max().round(3))
