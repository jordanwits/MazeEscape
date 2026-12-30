"""The Clown's boots, laces and socks. Writes cache/boot_solid.npz, boots.npz + boots_lo.npz, laces.npz + laces_lo.npz, socks.npz.

python boots.py [all | solid | boots | laces | socks] [--res=.0015] [--lres=.0009]        (all: about 1.5 minutes; no word = all; check with boots_check.py)

LOCAL SPACE of a boot: x outwards, y from the heel's back to the toe, z up, metres; the ankle joint stands at y .105, the ball joint at y .345,
the bulb ends at y .518. world(p, side) puts it into BIND space, side +1 = his left (blue), -1 = his right (red).
The upper is a sock-shaped grid of rays (s along the sock: rim -> ankle -> toe, ph round it: 0 = heel / sole, pi = the lacing) on an implicit
boot, plus leather(): seams, folds, rolls, eyelets, stitches as height along the normal. panels(p) gives the signed distance to every seam at any
local point and is what the painter uses too; at(island, uv) finds the local point of a place on the texture ("loc" in boots.npz holds the same per point).
Islands of a boot: shaft_out, shaft_in (outer and inner half, parted at the back seam and under the laces), cap (the bulb), tongue, sole_out, sole_in, under.
The laces are cords laid on the finished boot by a small rope solver (settle); the light meshes are chosen points of a middling one, pushed to the middle of
the fine surface (thin, fit)."""
import os, sys, time
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator as PC, RectBivariateSpline
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from scipy.spatial import cKDTree
import design as D, body, kit
from sculpt import ss, noise3
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"; IX, NAMES = body.IX, body.NAMES
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
ORG = D.BOOT_O - D.BOOT_FW * .105; RT, FW = D.BOOT_RT, D.BOOT_FW
def world(p, side=1): return (ORG + p[..., :1] * RT + p[..., 1:2] * FW + p[..., 2:] * np.array([0, 0, 1.])) * (side, 1, 1)
def local(x, side=1): q = np.asarray(x) * (side, 1, 1) - ORG; return np.stack([q @ RT, q @ FW, q[..., 2]], -1)
def put(f, **k): t = f + ".tmp.npz"; np.savez(t, **k); os.replace(t, f)

# ------------------------------------------------------------------ the shape
def arclen(p): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
OUT = np.array([(-.002, .003), (.044, .020), (.0615, .055), (.0640, .105), (.0610, .165), (.0635, .220), (.0735, .280), (.0865, .335), (.0955, .392), (.0905, .442), (.0680, .483), (.0290, .505), (-.0120, .507),
                (-.0530, .489), (-.0790, .450), (-.0875, .400), (-.0800, .340), (-.0665, .280), (-.0550, .220), (-.0520, .165), (-.0600, .105), (-.0600, .055), (-.0440, .020)])          # the upper where it meets the sole
def outline(n=400):
    p = np.r_[OUT, OUT[:1]]; l = arclen(p); q = CubicSpline(l, p, bc_type="periodic")(np.linspace(0, l[-1], 4000)); m = arclen(q); t = np.linspace(0, m[-1], n, endpoint=False); return np.c_[np.interp(t, m, q[:, 0]), np.interp(t, m, q[:, 1])]
_o = outline(2000); _i0, _i1 = _o[:, 1].argmin(), _o[:, 1].argmax(); _r = np.roll(_o, -_i0, 0); _k = (_i1 - _i0) % 2000; _a, _b = _r[:_k + 1], np.r_[_r[_k:], _r[:1]][::-1]
def half(y): return np.interp(y, _b[:, 1], _b[:, 0]), np.interp(y, _a[:, 1], _a[:, 0])          # x of the inner and the outer side
Y0, Y1 = _o[:, 1].min(), _o[:, 1].max()
TOP = PC([.17, .20, .235, .27, .300, .330, .360, .40, .45, .485, .500, .510], [.252, .224, .191, .164, .145, .133, .126, .118, .108, .090, .070, .046])          # instep; the bulb is a body of its own
YF = PC([.045, .15, .20, .235, .28, .345], [.215, .222, .222, .211, .203, .205]); YB = PC([.045, .08, .12, .17, .22, .28, .345], [.004, -.001, .001, .012, .018, .013, .002]); WX = PC([.045, .10, .16, .20, .26, .345], [.0625, .0650, .0640, .0625, .0685, .0785]); ZTOP = .345; ZS = .358; ZB = .022          # rim, where the grid of rays starts, bottom
XC = PC([.045, .16, .22, .345], [.001, .000, -.002, -.008])          # the shaft leans inwards with the shin
BULB = np.array([.004, .4115, .1055]); AXES = np.array([.1020, .1062, .1005])
def welt(y): return .045 + .008 * ss((.24 - y) / .10) + .015 * ss((y - .37) / .13) ** 1.3          # upper edge of the sole
def smin(a, b, k): h = np.clip(.5 + .5 * (a - b) / k, 0, 1); return a * (1 - h) + b * h - k * h * (1 - h)
def field(p):
    """about the signed distance to the bare boot"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; yc = np.clip(y, Y0 + .001, Y1 - .001); lo, hi = half(yc); xc, hw = (lo + hi) / 2, np.maximum((hi - lo) / 2, .006); hh = np.maximum(TOP(np.clip(y, .17, .51)) - ZB, .010); v = (z - ZB) / hh
    r = (np.abs((x - xc) / hw) ** 2.5 + np.maximum(v, 0) ** 2.5 + 1e-12) ** .4; a = (r - 1) * np.minimum(hw, hh); a = np.maximum(np.maximum(np.maximum(a, ZB - z), y - Y1), Y0 - y); t = np.clip(.205 - y, 0, None); a = a + .8 * np.where(t < .09, t * t / .18, t - .045) * ss((z - .055) / .10)
    zz = np.clip(z, .045, .345); f, b = YF(zz), YB(zz); ry, my = (f - b) / 2, (f + b) / 2; w = WX(zz); s = ((np.abs((x - XC(zz)) / w) ** 2.3 + np.abs((y - my) / ry) ** 2.3 + 1e-12) ** (1 / 2.3) - 1) * np.minimum(w, ry); s = np.maximum(s, ZB - z)
    a = smin(a, s, .005 + .035 * ss((z - .055) / .075)); q = (p - BULB) / AXES; e = ((np.abs(q) ** 2.12).sum(-1) + 1e-12) ** (1 / 2.12); return smin(a, np.maximum((e - 1) * .101, ZB - z), .016)

PIV = np.array([0, .250, .262]); BC = np.array([.003, .392, .106]); LEN = np.array([ZS - PIV[2], .300, BC[1] - PIV[1], .165]); SEG = np.r_[0, np.cumsum(LEN)] / LEN.sum()
def sock(s):
    """centre and first direction of the rays of row s: level slices down the shaft, a fan round the ankle, upright slices to the middle of the bulb, cones to its tip"""
    s = np.asarray(s, float); C_ = np.empty(s.shape + (3,)); E = np.empty_like(C_); T = np.zeros_like(C_); f = [np.clip((s - SEG[i]) / (SEG[i + 1] - SEG[i]), 0, 1) for i in range(4)]; g = np.clip(np.searchsorted(SEG, s, side="right") - 1, 0, 3); a = f[1] * np.pi / 2; zero = 0 * s
    z = ZS - f[0] * LEN[0]; c0 = np.stack([XC(np.clip(z, .045, .345)), PIV[1] - .152 + zero, z], -1); e0 = np.stack([zero, zero - 1, zero], -1); r = .152 - .012 * np.sin(2 * a) - .012 * f[1]; e1 = np.stack([zero, -np.cos(a), -np.sin(a)], -1); c1 = PIV + e1 * r[..., None]; c1[..., 0] = XC(.262) * (1 - f[1])
    y = PIV[1] + LEN[2] * f[2]; lo, hi = half(y); c2 = np.stack([((lo + hi) / 2 * ss(f[2] / .3)) * (1 - f[2]) + BC[0] * f[2], y, (PIV[2] - .140) * (1 - f[2]) + BC[2] * f[2]], -1); e2 = np.stack([zero, zero, zero - 1], -1); b = f[3] * np.pi / 2; c3 = np.broadcast_to(BC, c2.shape)
    for i, (c, e) in enumerate(((c0, e0), (c1, e1), (c2, e2), (c3, e2))): m = g == i; C_[m] = c[m]; E[m] = e[m]
    lean = np.where(g == 3, b, 0); T[..., 1] = np.sin(lean); return C_, E * np.cos(lean)[..., None], np.stack([np.cos(lean), zero, zero], -1), T
def s_y(y): return SEG[2] + (SEG[3] - SEG[2]) * (np.asarray(y, float) - PIV[1]) / LEN[2]          # row of an upright slice
def s_z(z): return SEG[1] * (ZS - np.asarray(z, float)) / LEN[0]
def s_fan(deg): return SEG[1] + (SEG[2] - SEG[1]) * np.asarray(deg, float) / 90
def s_bulb(deg): return SEG[3] + (1 - SEG[3]) * np.asarray(deg, float) / 90
def rays(s, ph): c, e, x, t = sock(s); return c, np.cos(ph)[..., None] * e + np.sin(ph)[..., None] * x + t
_sp = None
def reach(s, ph):
    """how far from the middle of the sock the boot's skin is; smooth in both"""
    global _sp
    if _sp is None:
        S = np.linspace(0, 1, 281); P = np.arange(208) * 2 * np.pi / 208; A, B = np.meshgrid(S, P, indexing="ij"); c, d = rays(A, B); lo = np.zeros(A.shape); hi = np.full(A.shape, .24); todo = np.ones(A.shape, bool); g = np.linspace(0, .24, 60)
        for r0, r1 in zip(g[:-1], g[1:]): out = field(c + d * r1) > 0; new = todo & out; lo[new], hi[new] = r0, r1; todo &= ~out
        for _ in range(17): m = (lo + hi) / 2; o = field(c + d * m[..., None]) > 0; hi = np.where(o, m, hi); lo = np.where(o, lo, m)
        R = np.concatenate([hi[:, -8:], hi, hi[:, :8]], 1); _sp = RectBivariateSpline(S, np.arange(-8, 216) * 2 * np.pi / 208, R, kx=3, ky=3, s=0)
    return _sp.ev(s, np.mod(ph, 2 * np.pi))
def skin(s, ph): c, d = rays(s, ph); return c + d * reach(s, ph)[..., None]

def grid_tris(n, m, wrap=True):
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing="ij"); a = i * m + j; b = i * m + (j + 1) % m; c = a + m; d = b + m; return np.concatenate([np.stack([a, c, d], -1).reshape(-1, 3), np.stack([a, d, b], -1).reshape(-1, 3)]).astype(np.int32)          # faces outwards in LOCAL space
def normals(P, wrap=True): return kit.vertex_normals(P.reshape(-1, 3), grid_tris(*P.shape[:2], wrap)).reshape(P.shape)
def flip(t, side): return t[:, [0, 2, 1]] if side > 0 else t          # the local axes of his left boot are left-handed

# ------------------------------------------------------------------ how it moves
def weights(p, side=1):
    """toe cap and bulb rigid on the toe bone, bend spread over 115 mm round the ball joint, the shaft partly on the shin"""
    W = np.zeros((len(p), len(NAMES)), np.float32); toe = ss((p[:, 1] - .285) / .115); shin = .75 * ss((p[:, 2] - .20) / .12) * ss((.24 - p[:, 1]) / .04); S = "Left" if side > 0 else "Right"; W[:, IX[S + "ToeBase"]] = toe; W[:, IX[S + "Leg"]] = shin * (1 - toe); W[:, IX[S + "Foot"]] = (1 - toe) * (1 - shin); return W

# ------------------------------------------------------------------ closed light boot for the cloth to lie on
def solid(side=1, ns=110, m=84):
    s = np.unique(np.r_[np.linspace(s_z(ZTOP), .97, ns), s_bulb([80, 85, 88.5])]); ph = np.arange(m) * 2 * np.pi / m; A, B = np.meshgrid(s, ph, indexing="ij"); P = skin(A, B); n = normals(P)
    top = np.clip(1 - (ZTOP - P[..., 2]) / .012, 0, 1); P = P + n * (.0012 + .0060 * top)[..., None]          # leather and the rolled rim
    fr = ss((np.cos(B - np.pi) - .72) / .24) * ss((.31 - P[..., 1]) / .05) * ss((P[..., 2] - .13) / .06); P = P + n * (.012 * fr)[..., None]          # laces and knot
    rim = P[0]; c = rim.mean(0); up = fr[0][:, None] * np.array([0, .004, .024]); lid = [c + (rim - c) * k + (0, 0, h) + up * q for k, h, q in ((.985, .0045, .8), (.94, .0065, 1.), (.88, .0055, .9), (.80, .004, 0), (.45, .004, 0), (.10, .004, 0))]; P = np.concatenate([np.stack(lid[::-1]), P]); n_, m = P.shape[:2]
    x = np.concatenate([P.reshape(-1, 3), P[0].mean(0)[None], P[-1].mean(0)[None] + (0, .0006, 0)]); j = np.arange(m); k = (j + 1) % m; t = np.concatenate([grid_tris(n_, m), np.c_[np.full(m, n_ * m), j, k], np.c_[np.full(m, n_ * m + 1), (n_ - 1) * m + k, (n_ - 1) * m + j]]).astype(np.int32)
    return x, t

def save_solid():
    X, T, W, o = [], [], [], 0
    for sd in (1, -1):
        x, t = solid(sd); w = world(x, sd); f = flip(t, sd); v = np.einsum("ij,ij->i", w[f[:, 0]] - w.mean(0), np.cross(w[f[:, 1]] - w.mean(0), w[f[:, 2]] - w.mean(0))).sum() / 6; ar = np.linalg.norm(np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]), axis=1).min() / 2; print("solid side %+d: volume %.5f m3 (must be positive), smallest triangle %.2e m2, z %.3f..%.3f" % (sd, v, ar, w[:, 2].min(), w[:, 2].max())); X.append(w); T.append(f + o); W.append(weights(x, sd)); o += len(x)
    put(C + "boot_solid.npz", co=np.concatenate(X), tris=np.concatenate(T), W=np.concatenate(W)); return X, T, W

# ------------------------------------------------------------------ the seams: signed distances, positive on the piece that lies on top
XM = lambda z: XC(np.clip(z, .045, .345)); END = .287          # middle of the lacing; where the opening ends
def gap_half(z): return np.interp(z, [.13, .16, .20, .28, .345], [.0135, .0160, .0195, .0255, .0300])          # half the opening between the facings
FACING = lambda z: np.interp(z, [.14, .20, .345], [.0265, .0300, .0320])          # width of the lace stay
def line2(y, z, pts, n=80):
    """signed distance in the side view to a smooth line (positive on its left when seen with y to the right) and the way along it"""
    p = np.asarray(pts, float); l = arclen(p); q = CubicSpline(l, p)(np.linspace(0, l[-1], n)) if len(p) > 2 else p; best = np.full(y.shape, 1e9); sg = np.ones(y.shape); al = np.zeros(y.shape); L = 0
    for a, b in zip(q[:-1], q[1:]):
        ab = b - a; n2 = ab @ ab; t = np.clip(((y - a[0]) * ab[0] + (z - a[1]) * ab[1]) / n2, 0, 1); dy, dz = y - a[0] - t * ab[0], z - a[1] - t * ab[1]; d = np.hypot(dy, dz); m = d < best; best = np.where(m, d, best); sg = np.where(m, np.sign(ab[0] * dz - ab[1] * dy), sg); al = np.where(m, L + t * np.sqrt(n2), al); L += np.sqrt(n2)
    return best * sg, al
STAR = {1: (.103, .2065, 9.0), -1: (.100, .2045, -13.0)}; STAR_R, STAR_I = .0445, .0195          # y, z, turn in degrees; tips and notches
def star(p, side):
    """distance to the edge of the star on the outer ankle, positive inside, and the way round it"""
    y0, z0, a = STAR[side]; a = np.radians(a); u, v = p[..., 1] - y0, p[..., 2] - z0; u, v = u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a); d = np.full(u.shape, -.1); s = np.zeros(u.shape); m = (np.hypot(u, v) < STAR_R + .015) & (p[..., 0] > 0)
    if m.any():
        g = np.arange(11) * np.pi / 5; r = np.where(np.arange(11) % 2 == 0, STAR_R, STAR_I); P = np.c_[r * np.sin(g), r * np.cos(g)]; best = np.full(m.sum(), 1e9); al = np.zeros(m.sum()); L = 0; q = np.c_[u[m], v[m]]
        for k in range(10): ab = P[k + 1] - P[k]; t = np.clip((q - P[k]) @ ab / (ab @ ab), 0, 1); e = np.linalg.norm(q - P[k] - t[:, None] * ab, axis=1); c = e < best; best = np.where(c, e, best); al = np.where(c, L + t * np.linalg.norm(ab), al); L += np.linalg.norm(ab)
        k = np.abs((np.arctan2(q[:, 0], q[:, 1]) + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5); inside = np.hypot(q[:, 0], q[:, 1]) < STAR_R * STAR_I * np.sin(np.pi / 5) / (STAR_I * np.sin(np.pi / 5 - k) + STAR_R * np.sin(k)); d[m] = np.where(inside, best, -best); s[m] = al
    return d, s
def panels(p, side=1):
    """seam distances (metres, positive on the piece lying on top) at local points p (...,3) of the bare boot: cap, quarter, counter, facing, throat (positive outside the opening), stay (strip up the heel), collar, star; <name>_l = way along"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]; m = {}; lx = x - XM(z); bx = x - BULB[0]; m["cap"] = y - (.3485 - 2.6 * bx * bx - .0015 * np.sin(bx * 60 + side)); m["cap_l"] = np.arctan2(bx, z - .06) * .085
    m["quarter"], m["quarter_l"] = line2(y, z, [(.338, .150), (.316, .118), (.284, .100), (.250, .088), (.227, .070), (.219, .040)]); m["quarter"] = -m["quarter"]
    m["counter"], m["counter_l"] = line2(y, z, [(.146, .030), (.138, .072), (.116, .104), (.082, .127), (.040, .139), (-.020, .143)])
    e = np.maximum(y - END, 0); fr = (y > .145) & (z > .10); m["throat"] = np.where(fr, np.hypot(lx, e) - gap_half(z), .08); m["facing"] = np.where(fr, FACING(z) - m["throat"], -.08); m["facing_l"] = np.where(e > 0, np.arctan2(np.abs(lx), e) * .04, .063 + (END - y) * .75 + np.maximum(z - .17, 0) * .80) + .3 * (lx > 0)
    m["stay"] = np.where(y < .07, .0135 - np.abs(lx), -.05); m["stay_l"] = z; m["collar"] = z - .3165; m["collar_l"] = np.arctan2(lx, y - .10) * .085; m["star"], m["star_l"] = star(p, side); return m

# ------------------------------------------------------------------ the leather: everything the hand has done to the bare boot
def fb(p, f, seed, oct=3, gain=.5):
    s = p.shape[:-1]; p = p.reshape(-1, 3); r = 0; a = 1; t = 0
    for o in range(oct): r = r + a * noise3(p * f * 2 ** o + 11.7 * o + seed * .37, seed + o); t += a; a *= gain
    return (r / t * 1.6).reshape(s)
step = lambda d, w=.0010: ss(d / w * .5 + .5)
def fold(d, w, depth, roll=.45): return -depth * np.exp(-(np.abs(d) / w) ** 1.25) + roll * depth * np.exp(-((np.abs(d) - 2.5 * w) / (1.35 * w)) ** 2)          # a crease in leather: sharp valley, round shoulders
def thread(s, d, pitch, ln, r, seed=0, gone=.05):
    """a row of stitches: raised threads that dive into the leather -> height, thread 0..1"""
    k = np.floor(s / pitch); a = (s / pitch - k - .5) * pitch; h = lambda c: np.abs(np.sin(k * 127.1 + seed * 31.7 + c) * 43758.5453) % 1; dd = np.hypot(np.maximum(np.abs(a) - (ln / 2 - r), 0), d + (h(1) - .5) * r * .5 + a * (h(2) - .5) * .16); on = h(3) > gone; t = np.sqrt(np.maximum(1 - (dd / r) ** 2, 0)) * on
    return r * (1.25 * t - .7 * np.exp(-((dd - r) / (r * .55)) ** 2) * on - .6 * np.exp(-(d / (r * .8)) ** 2) * (1 - t)), ss(t * 1.8)
_ey = {}
def eyelets(n=6):
    """lace holes, bottom pair first: (n,2,3) places on the bare boot, (n,2,3) normals; second index 0 = inner side, 1 = outer side"""
    if n in _ey: return _ey[n]
    S = np.linspace(s_z(.338), s_y(.300), 400); mid = skin(S, np.full(400, np.pi)); l = arclen(mid); a, b = np.interp(.3305, mid[::-1, 2], l[::-1]), np.interp(.2820, mid[:, 1], l); out = np.empty((n, 2, 3)); nn = np.empty((n, 2, 3))
    for i, q in enumerate(np.linspace(b, a, n)):
        s0 = np.interp(q, l, S)
        for j, sg in enumerate((-1, 1)):
            ph = np.pi - sg * np.linspace(.02, 1.5, 600); p = skin(np.full(600, s0), ph); w = np.abs(p[:, 0] - XM(p[:, 2])) - gap_half(p[:, 2]) - .0125; k = np.argmax(w > 0); out[i, j] = p[k]; e = 2e-3; P = skin(s0 + np.array([[-e, -e], [e, e]]), ph[k] + np.array([[-.02, .02], [-.02, .02]])); v = np.cross(P[1, 0] - P[0, 0], P[0, 1] - P[0, 0]); v /= np.linalg.norm(v); nn[i, j] = v * np.sign(v @ (p[k] - np.array([XM(p[k, 2]), .10, p[k, 2] - .05])))
    _ey[n] = (out, nn); return out, nn
def vamp_t(p): return np.arctan2(np.abs(p[..., 0] - BULB[0]), np.maximum(p[..., 2] - .055, 1e-3)) / 1.45          # 0 on the ridge of the instep, 1 at the welt
VAMP = {1: [(.335, .012, .010, .0050, .0040), (.323, -.014, -.014, .0080, .0052), (.309, -.018, -.034, .0062, .0046), (.300, -.026, -.050, .0034, .0040), (.340, .026, .016, .0036, .0036)],          # y on the ridge, slope, bow, depth, width
        -1: [(.337, .006, .002, .0062, .0046), (.321, -.008, -.024, .0076, .0054), (.310, -.030, -.018, .0050, .0040), (.298, -.028, -.046, .0050, .0046), (.342, .030, .024, .0030, .0036)]}
ANKLE = {1: [(.184, .046, .0046, .0056, .25, 1.55), (.214, .014, .0072, .0072, -.25, 2.1), (.252, .020, .0050, .0060, .9, 1.1), (.259, -.016, .0056, .0066, -.7, 1.2), (.291, .000, .0030, .0050, -.2, .9)],          # z behind, how much higher in front, depth, width, middle of the fold (angle from the heel), half its length
         -1: [(.176, .050, .0044, .0056, -.45, 1.4), (.205, .030, .0074, .0074, .15, 2.1), (.236, -.006, .0056, .0064, -.8, 1.2), (.247, .024, .0060, .0066, .75, 1.2), (.285, -.012, .0036, .0052, .3, 1.0)]}
DENT = {1: ((.052, .452, .172), .034, .0060), -1: ((-.040, .468, .160), .050, .0150)}
def off_welt(p):
    """how far local points stand outside the outline of the foot, metres"""
    if "off" not in _cw: o = outline(3000); n = np.roll(o, -1, 0) - np.roll(o, 1, 0); n = unit(np.c_[n[:, 1], -n[:, 0]]); n *= np.sign((n * (o - o.mean(0))).sum()); _cw["off"] = cKDTree(o), o, n
    t, o, n = _cw["off"]; i = t.query(p[..., :2])[1]; return ((p[..., :2] - o[i]) * n[i]).sum(-1)
_cw = {}
def leather(p, side=1, fine=True):
    """height along the normal (metres) and masks 0..1 at local points of the bare boot. fine=False leaves out what the light mesh cannot show"""
    m = panels(p, side); x, y, z = p[..., 0], p[..., 1], p[..., 2]; q = p + (0, 0, 3. * side); sd = 100 + 50 * side; d = np.zeros(x.shape); M = {}; N = lambda f, k, o=1: fb(q, f, sd + k, o)
    front = m["throat"] < .06; thr = step(-m["throat"], .0016); up = z - welt(y); w1 = .0010 + 0 * x
    # slack leather: broad unevenness, folds over the toe joint, rolls at the ankle
    d += .0026 * N(11, 1) * ss(up / .03) + .0011 * N(27, 2) * ss(up / .02); t = vamp_t(p); wob = .0050 * N(16, 3) + .0016 * N(48, 4); vz = ss((y - .235) / .03) * ss((.385 - y) / .03) * step(m["throat"] - .004, .006); V = np.zeros(x.shape)
    for i, (y0, a, b, h, w) in enumerate(VAMP[side]):
        for sg in (-1, 1): on = np.exp(-((t - .50 - .12 * np.sin(i * 2.1 + sg)) / .52) ** 4) * (np.where(sg * (x - BULB[0]) > 0, 1, 0)); e = y - (y0 + (a + .006 * np.sin(i * 1.7 + sg * 2)) * t + b * t * t + wob * (1 + t)); f = fold(e, w, h * (1 + .25 * sg * np.sin(i * 3.3)), .5) * on * vz; d += f; V = np.maximum(V, np.exp(-(e / (w * 1.1)) ** 2) * on * vz)
    th = np.arctan2(x - XM(z), .1 - y + 1e-9); az = ss((z - .150) / .02) * ss((.318 - z) / .02) * step(m["facing"] * -1 - .002, .012); A = np.zeros(x.shape); wob = .0085 * N(11, 5) + .0018 * N(44, 6); az = az * (1 - .85 * ss((m["star"] + .014) / .014)); fat = .75 + .7 * N(17, 16)
    for i, (z0, a, h, w, c, l) in enumerate(ANKLE[side]): on = np.exp(-((th - c) / l) ** 6); e = z - (z0 + a * (1 - np.cos(th)) / 2 + wob); d += fold(e, w * (1 + .3 * np.cos(th - c)), h, .50) * on * az * np.clip(fat + .2 * np.sin(i * 2.7 + th * 2), .25, 1.35); A = np.maximum(A, np.exp(-(e / w) ** 2) * on * az)
    c, r, h = DENT[side]; k = np.linalg.norm((p - np.array(c)) * (1, 1, 1.15), axis=-1) * (1 + .10 * N(16, 7)); d += -h * (1 - ss(k / (r * 1.05))); al = np.arctan2(z - c[2], x - c[0]); arc = ss((np.cos(al - 2.2) - .35) / .5) + .8 * ss((np.cos(al + .9) - .72) / .25); d += arc * h * .10 * np.exp(-((k - r * .98) / (r * .13)) ** 2); u_ = (x - c[0]) * .82 + (z - c[2]) * .57; v_ = -(x - c[0]) * .57 + (z - c[2]) * .82 + .004 * N(30, 78); d -= .0022 * np.exp(-np.abs(v_ / .0030) ** 1.4) * (1 - ss(np.abs(u_) / (r * .72))) * (h > .01) * (y > .38)          # one soft crease where it gave way
    D_ = np.exp(-((k - r * .95) / (r * .16)) ** 2) * arc
    k = np.linalg.norm((p - (.010 * side, .5175, .085)) / (.050, .05, .026), axis=-1); d -= .0032 * (1 - ss(k / 1.1)); knock = np.exp(-k * k * .8)          # the tip, flattened by forty years of kicking
    ang = np.arctan2(y - BULB[1], x - BULB[0]); d += .0011 * np.sin(ang * 34 + 2.5 * N(20, 8)) * np.exp(-((up - .006) / .010) ** 2) * ss((y - .36) / .05)          # small pleats where the toe is pulled under
    # the pieces and their edges
    hum = lambda k: 1 + .35 * N(34, k); thick = lambda e, h, w=w1: h * step(e, w) + .35 * h * np.exp(-((e - .0022) / .0018) ** 2) - .45 * h * np.exp(-((e + .0013) / .0013) ** 2)
    cap = m["cap"]; qr = np.where(m["throat"] > 0, m["quarter"], -.05); st = m["star"]; d += thick(cap, .0024) * step(m["throat"] - .003, .004) + thick(qr, .0019) * step(-m["cap"] - .001, .002) + thick(m["counter"], .0018) * (y < .16) + thick(m["stay"], .0016) * step(z - .1) * (z > .09); d += thick(np.where(front, m["facing"], -.05), .0018) * step(-cap, .002)
    for e, a, k in ((cap, .0010, 9), (qr, .0008, 10), (m["counter"], .0006, 11), (np.where(front, m["facing"], .05), .0006, 12)): d += a * np.sin(m["cap_l" if k == 9 else "quarter_l" if k == 10 else "counter_l" if k == 11 else "facing_l"] * 430 + 7 * N(24, k)) * ss(N(15, k + 60) + .7) * np.exp(-((e - .006) / .009) ** 2) * step(m["throat"] - .002, .003)          # puckers along the seams
    band = ss(m["collar"] / .006) * step(-m["facing"] - .001, .003); d += band * (.0022 + .0010 * N(22, 13)) - .0016 * np.exp(-(m["collar"] / .0022) ** 2) * step(-m["facing"], .003)          # padded edge of the shaft
    # the opening: the tongue lies 7 mm deeper, the facings curl where no lace holds them
    E, EN = eyelets(); r_ = np.full(x.shape, 1.); near = front & (m["facing"] > -.004) & (m["throat"] > -.02)
    if near.any(): r_[near] = cKDTree(E.reshape(-1, 3)).query(p[near], distance_upper_bound=.03)[0].clip(0, 1)
    hold = np.exp(-(r_ / .014) ** 2); edge = np.exp(-((m["throat"] - .003) / .0055) ** 2) * front; d += edge * (.0022 * (1 - 1.5 * hold) + .0008 * N(40, 14)); d = d * (1 - .75 * thr) - thr * (.0070 + .0016 * np.sin(z * 210 + 3 * N(25, 15)) * ss((END - y) / .03) - .0012 * np.exp(-((x - XM(z)) / .008) ** 2)); d += .0008 * ss(-m["throat"] / .012) * thr
    b = up < .040; b &= up > -.02; d[b] -= ss((.040 - up[b]) / .038) ** 1.6 * np.maximum(off_welt(p[b]) + d[b] - .0006 - .0046 * ss((y[b] - .29) / .08) - .0008 * N(30, 77)[b], 0)          # drawn in under the welt
    T = np.zeros(x.shape); ring = np.zeros(x.shape); hole = np.zeros(x.shape)
    if fine:
        def row(s, e, pitch=.0072, ln=.0054, r=.00095, seed=0, on=1.):
            nonlocal d, T
            b = (np.abs(e) < .004) & (np.broadcast_to(on, x.shape) > .02)
            if b.any(): h, t_ = thread(s[b], e[b], pitch, ln, r, seed); k_ = np.broadcast_to(on, x.shape)[b]; d[b] += h * k_; T[b] = np.maximum(T[b], t_ * k_)
        ok = step(m["throat"] - .003, .002); row(m["cap_l"], cap - .0036, seed=1, on=ok); row(m["cap_l"] + .003, cap - .0084, seed=2, on=ok); k = ok * (cap < -.003) * (m["facing"] < -.001); row(m["quarter_l"], qr - .0034, seed=3, on=k); row(m["quarter_l"] + .003, qr - .0080, seed=4, on=k); k = (y < .15) * (m["stay"] < -.001); row(m["counter_l"], m["counter"] - .0034, seed=5, on=k); row(m["counter_l"] + .003, m["counter"] - .0080, seed=6, on=k)
        k = front * (cap < -.003); row(m["facing_l"], np.where(front, m["facing"] - .0034, 1), seed=7, on=k); row(m["facing_l"], np.where(front, m["throat"] - .0048, 1), .0066, .0050, seed=8, on=front * (r_ > .0095)); k = (z > .15) & (z < .34); row(m["stay_l"], np.where(k, m["stay"] - .0030, 1), seed=9); row(m["collar_l"], np.where(m["facing"] < -.001, m["collar"] + .0052, 1), seed=10)
        row(m["star_l"], st - .0040, .0078, .0056, .00115, seed=11); d += thick(st, .0018)
        b = r_ < .012; g = r_[b]; d[b] = d[b] * (1 - ss((.0085 - g) / .002)) + ss((.0085 - g) / .002) * (.0018 + .0021 * np.sqrt(np.maximum(1 - ((g - .0056) / .0024) ** 2, 0)) - .0065 * ss((.0036 - g) / .0010)); ring[b] = ss((.0082 - g) / .0006) * ss((g - .0030) / .0006); hole[b] = ss((.0034 - g) / .0006)
        d += (.00022 * N(150, 20, 2) + .00010 * N(420, 21)) * (1 - T) * (1 - ring)          # grain
        cr = np.abs(N(60, 22, 2) + .10 * N(170, 23)); web = np.exp(-(cr / .055) ** 2) * ss((N(9, 24) + .15) / .4); d -= .00042 * web * (1 - ring) * (1 - T); M["crackle"] = web
        lick = np.zeros(x.shape); rs = np.random.RandomState(60 + side)          # scratches on the bulb
        for i in range(16):
            a, b_ = rs.uniform(-1.25, 1.25), rs.uniform(.15, 1.25); c = BULB + np.array([np.sin(a) * np.cos(b_), np.cos(a) * np.cos(b_), np.sin(b_)]) * AXES; v = rs.normal(size=3) * (1, 1, .6); n_ = unit((c - BULB) / AXES); v = unit(v - (v @ n_) * n_); u_ = np.cross(n_, v); L = rs.uniform(.004, .009) if i % 5 else rs.uniform(.016, .026); e = p - c; s_ = e @ v; b = (np.abs(s_) < L) & (np.abs(e @ n_) < .02); w_ = rs.uniform(.0008, .0020)
            if b.any(): o = (e @ u_)[b] + rs.uniform(-.35, .35) * s_[b] ** 2 / L; g = np.exp(-(o / w_) ** 2) * (1 - (s_[b] / L) ** 2); d[b] -= .0005 * g - .00015 * np.exp(-((np.abs(o) - 2 * w_) / w_) ** 2); lick[b] = np.maximum(lick[b], g)
        M["scratch"] = lick
    else: d += .0018 * step(st, .003)
    M.update(thread=T, ring=ring, hole=hole, star=ss(st / .0008 + .5), vamp=V, ankle=A, dent=D_, knock=knock, tongue=thr, front=front * 1., up=up); return d, M, m

# ------------------------------------------------------------------ the upper as one grid: lining, rolled rim, shaft, vamp, bulb
RIM = [(-.0100, -.075), (-.0098, -.055), (-.0095, -.035), (-.0088, -.016), (-.0078, -.005), (-.0052, .0016), (-.0012, .0042), (.0028, .0034), (.0052, .0006), (.0050, -.0030), (.0026, -.0066), (.0006, -.0100)]          # outwards, up: from inside the shaft over the rolled edge to its outer face
CAPROW = float(s_y(.3420))
def edge_angles():
    """how far from the ridge the edges of the opening are, per row: columns of the grid follow them"""
    if "S" not in _cw:
        S = np.linspace(0, 1, 300); th = np.linspace(.01, 1.3, 500); r = {}
        for sg in (1, -1):
            p = skin(np.repeat(S[:, None], 500, 1), np.pi - sg * np.repeat(th[None], 300, 0)); w = np.abs(p[..., 0] - XM(p[..., 2])) - gap_half(p[..., 2]); a = th[np.argmax(w > 0, 1)]; last = np.nonzero(p[:, 0, 1] < END - .002)[0]; last = last[last < SEG[3] * 299].max(); a[last:] = a[last]; a = gaussian_filter1d(a, 2.5); k = ss((S - S[last]) / .10); r[sg] = a * (1 - k) + .085 * 2 * np.pi * k
        _cw.update(S=S, r=r)
    return _cw["S"], _cw["r"]
def upper_grid(side, res, fine=True):
    """-> U (r,m,3) local points, B the same before the leather was worked, masks, rows' share u, number of rim rows, column share q. Column m/2 is the ridge, column 0 the back seam"""
    nr, m = int(.86 / res), int(.60 / res / 4) * 4; u = np.unique(np.r_[np.linspace(0, .985, nr), np.linspace(.985, .9985, max(int(.010 / res), 3))]); q = np.arange(m) / m; S, r = edge_angles(); w = .085
    def angle(s):
        ph = np.empty(s.shape)
        for sg, h in ((1, q <= .5), (-1, q > .5)): a = np.interp(s[:, h], S, r[sg]); f = q[h] if sg > 0 else 1 - q[h]; v = np.where(f < .5 - w, f / (.5 - w) * (np.pi - a), np.pi - a * (.5 - f) / w); ph[:, h] = v if sg > 0 else 2 * np.pi - v
        return ph
    s1 = np.full((1, m), s_z(ZTOP)); p = skin(s1, angle(s1))[0]; tr = np.abs(p[:, 0] - XM(p[:, 2])) - gap_half(p[:, 2]); tr = np.where(p[:, 1] > .145, tr, .1); g = 2 * np.pi * q; drop = .0145 * np.exp(-(np.maximum(tr, 0) / .0085) ** 2) + .0022 * np.sin(g + 1.0 + side) + .0014 * np.sin(2 * g + 2 * side) + .0008 * np.sin(5 * g)
    s0 = s_z(ZTOP - .0100 - drop); s = u[:, None] + s0[None] * np.clip(1 - u[:, None] / .30, 0, 1); ph = angle(s); B = skin(s, np.broadcast_to(ph, s.shape)); n = normals(B); d, M, pn = leather(B, side, fine); U = B + n * d[..., None]; b = d[-1].copy(); k = ss((u - .93) / .06)[:, None]; U = B + n * (d * (1 - k) + b.mean() * k)[..., None]          # quiet at the very tip, where all columns meet
    o = n[0] * (1, 1, 0); o = unit(np.stack([gaussian_filter1d(o[:, i], 3 * .0012 / res, mode="wrap") for i in range(3)], 1)); top = U[0]; T = np.asarray(RIM); l = arclen(T); k = max(int(l[-1] / res), 14); T = CubicSpline(l, T)(np.linspace(0, l[-1], k)); calm = (1 - .92 * M["tongue"][0]) * (1 + .25 * fb(top, 30, 70 + side)); R = top[None] + o[None] * (T[:, 0, None] * np.where(T[:, 0, None] > -.0006, calm[None], 1))[..., None]; R[..., 2] += (T[:, 1] + .0100)[:, None] * np.where(T[:, 1, None] > -.0100, .45 + .55 * calm[None], 1)
    zl = ZTOP + T[:, 1] - .004; li = zl < ZTOP - .006; ph0 = angle(np.repeat(s0[None], 1, 0)); sl = np.repeat(s_z(zl)[:, None], m, 1); IN = skin(sl, np.broadcast_to(ph0, sl.shape)); INo = IN - unit((IN - np.stack([XM(IN[..., 2]), 0 * IN[..., 0] + .105, IN[..., 2]], -1)) * (1, 1, 0)) * (.0098 + .006 * M["tongue"][0][None])[..., None]; k_ = (T[:, 0] < -.0070) * ss((-.004 - T[:, 1]) / .016); R = R * (1 - k_)[:, None, None] + INo * k_[:, None, None]; R = R[:-1]; e = lambda a, v: np.concatenate([np.repeat(a[:1] * v, len(R), 0), a]); M = {k_: e(a, float(k_ == "up")) for k_, a in M.items()}; M["rim"] = np.concatenate([np.repeat((l[-1] * np.linspace(0, 1, k)[:-1])[:, None], m, 1), np.full(s.shape, 1.)])
    return np.concatenate([R, U]), np.concatenate([np.repeat(B[:1], len(R), 0) + (0, 0, 0), B]), M, np.r_[np.linspace(-.12, 0, len(R), endpoint=False), u], len(R), q

RED, BLUE, YEL, TAN, SOLE_C, THREAD, DIRT, BARE, BRASS = [np.array(c) for c in ((.165, .026, .017), (.034, .066, .100), (.36, .20, .028), (.20, .115, .045), (.150, .100, .052), (.27, .19, .085), (.050, .036, .022), (.175, .098, .052), (.16, .115, .05))]
def mix(a, b, k): k = np.clip(k, 0, 1)[..., None]; return a * (1 - k) + b * k
def colour(p, side, M):
    """rough colours for judging shapes: worn paint on leather, a painted star, dirt from below"""
    q = p + (0, 0, 3. * side); n1, n2, n3 = fb(q, 14, 31, 4, .6), fb(q, 60, 32, 3, .6), fb(q, 5, 33, 2); c = np.broadcast_to(RED if side < 0 else BLUE, p.shape) * (1 + .22 * n3 + .12 * n1)[..., None]; c = mix(c, YEL * (1 + .15 * n1)[..., None], M["star"] * ss((n2 + .75) / .25)); c = mix(c, TAN * (.8 if side > 0 else .45) + .25 * (RED if side < 0 else 0), M["tongue"])
    bulb = ss((p[..., 1] - .36) / .05); worn = ss((.62 * M["knock"] + .20 * bulb + .30 * M["scratch"] + .25 * M["vamp"] + .20 * M["ankle"] + .30 * M["dent"] + .42 * n1 + .30 * n2 - .52) / .10); c = mix(c, BARE * (1 + .25 * n2)[..., None], worn * .85); c = mix(c, DIRT, .75 * M["crackle"] * (1 - worn)); c = mix(c, DIRT, .72 * ss((.055 - M["up"] + .030 * n1) / .055)); c = mix(c, DIRT, .55 * np.maximum(M["vamp"], M["ankle"]) * ss(.6 - n2))
    c = mix(c, THREAD, M["thread"] * .9); c = mix(c, BRASS, M["ring"]); c = mix(c, np.array((.004, .003, .003)), M["hole"]); r = M["rim"]; c = mix(c, TAN * .42, ss((.066 - r) / .010)); return np.clip(c, 0, 1).astype(np.float32)

# ------------------------------------------------------------------ unwrapping
def flatten(x, t, it=60):
    """as-rigid-as-possible unwrapping of an open sheet, true to size (from the Drifter's game.py)"""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    n = len(x); a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]; e1 = b - a; l = np.linalg.norm(e1, axis=1); ex = e1 / l[:, None]; nn = np.cross(e1, c - a); ar = np.linalg.norm(nn, axis=1); ey = np.cross(nn / ar[:, None], ex); L = np.stack([np.zeros((len(t), 2)), np.c_[l, l * 0], np.c_[((c - a) * ex).sum(1), ((c - a) * ey).sum(1)]], 1)
    cot = np.stack([(lambda u, v: (u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-12))(L[:, (k + 1) % 3] - L[:, k], L[:, (k + 2) % 3] - L[:, k]) for k in range(3)], 1).clip(.05, 20)
    M = []; R = []; C_ = []; w = 1 / np.sqrt(ar); m = len(t)
    for k in range(3): d = (L[:, (k + 2) % 3] - L[:, (k + 1) % 3]) * w[:, None]; r = np.arange(m); R += [r, r, r + m, r + m]; C_ += [t[:, k], t[:, k] + n, t[:, k], t[:, k] + n]; M += [d[:, 0], -d[:, 1], d[:, 1], d[:, 0]]
    A = sp.csr_matrix((np.concatenate(M), (np.concatenate(R), np.concatenate(C_))), (2 * m, 2 * n)); far = np.argmax(((x - x[t[0, 0]]) ** 2).sum(1)); i0 = np.argmax(((x - x[far]) ** 2).sum(1)); pins = [i0, far, i0 + n, far + n]; val = np.array([0, np.linalg.norm(x[i0] - x[far]), 0, 0]); fr = np.setdiff1d(np.arange(2 * n), pins); sol = sl.spsolve((A[:, fr].T @ A[:, fr]).tocsc(), -(A[:, fr].T @ (A[:, pins] @ val))); u = np.zeros(2 * n); u[fr] = sol; u[pins] = val; u = u.reshape(2, n).T
    r = []; cc = []; v = []
    for k in range(3): i, j = t[:, (k + 1) % 3], t[:, (k + 2) % 3]; w = cot[:, k]; r += [i, j, i, j]; cc += [i, j, j, i]; v += [w, w, -w, -w]
    f = sl.splu((sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(cc))), (n, n)) + 1e-9 * sp.eye(n)).tocsc())
    for _ in range(it):
        S = np.zeros((m, 2, 2))
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; S += cot[:, k, None, None] * (u[t[:, i]] - u[t[:, j]])[:, :, None] * (L[:, i] - L[:, j])[:, None, :]
        w_ = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1]); c_, s_ = np.cos(w_), np.sin(w_); Q = np.stack([np.stack([c_, -s_], 1), np.stack([s_, c_], 1)], 1); B = np.zeros((n, 2))
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; d = cot[:, k, None] * np.einsum("nij,nj->ni", Q, L[:, i] - L[:, j]); np.add.at(B, t[:, i], d); np.add.at(B, t[:, j], -d)
        u = f.solve(B)
    p = u[t]; s = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]); st = np.linalg.norm(p[:, 1] - p[:, 0], axis=1) / l; print("  unwrapped %d triangles: %d turned over, stretch %.2f..%.2f" % (len(t), min((s < 0).sum(), (s > 0).sum()), *np.percentile(st, [1, 99]))); u = u - u.min(0); return u if s.sum() > 0 else u * (-1, 1) + (u[:, 0].max(), 0)

_uv = {}
def layout():
    """one (u, v) for every (row share, column share) of the upper, the same for both levels and both boots: islands 'shaft_out' and 'shaft_in' = the outer and the inner half, parted at the back seam and in the middle of the front (one sheet would lie on itself at the instep), island 'cap' = the bulb"""
    if not _uv:
        U, B, M, u, nrim, q = upper_grid(1, .0075, False); m = len(q); U = np.concatenate([U, U[:, :1]], 1); qq = np.r_[q, 1.]; zc = np.concatenate([np.full((nrim, m + 1), .2), (B[nrim:, :, 2] - welt(np.clip(B[nrim:, :, 1], Y0, Y1)))[:, np.r_[np.arange(m), 0]]]); r = np.argmin(np.abs(u - CAPROW)); _uv["cap_u"] = CAPROW
        # rows exactly at the border between the islands
        for name, rows, cols in (("shaft_out", np.arange(0, r + 1), np.arange(m // 2 + 1)), ("shaft_in", np.arange(0, r + 1), np.arange(m // 2, m + 1)), ("cap", np.arange(r, len(u)), np.arange(m + 1))):
            uu = u[rows].copy(); X = U[rows]; k = 0 if name == "cap" else -1; uu[k] = CAPROW
            if abs(u[r] - CAPROW) > 1e-9: a, b = (r - 1, r) if u[r] > CAPROW else (r, r + 1); f = (CAPROW - u[a]) / (u[b] - u[a]); X = X.copy(); X[k] = U[a] * (1 - f) + U[b] * f
            X = X[:, cols]; Z = zc[rows][:, cols]; nc = len(cols); t = grid_tris(len(rows), nc, False); keep = (Z.ravel()[t] > -.016).any(1); x = X.reshape(-1, 3)
            if name == "cap": last = (len(rows) - 1) * (m + 1); w = np.arange(len(x)); w[m::m + 1] = np.arange(len(rows)) * (m + 1); w[last:] = last; t = w[t]; keep &= (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); x = x.copy(); x[last] = X[-1, :-1].mean(0)
            t = t[keep]; i, tt = np.unique(t, return_inverse=True); f = flatten(x[i], tt.reshape(-1, 3)); F = np.full((len(x), 2), np.nan); F[i] = f
            if name == "cap": F = F[w]
            F = F.reshape(len(rows), nc, 2)
            for _ in range(40):          # places under the sole, never seen: go on outwards
                bad = np.isnan(F[..., 0])
                if not bad.any(): break
                P_ = np.pad(F, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan); s = np.stack([P_[:-2, 1:-1], P_[2:, 1:-1], P_[1:-1, :-2], P_[1:-1, 2:]]); n = (~np.isnan(s[..., 0])).sum(0); a = np.nansum(s, 0) / np.maximum(n, 1)[..., None]; g = bad & (n > 0); F[g] = a[g]
            _uv[name] = (uu, qq[cols], F)
    return _uv
def uv_at(name, u, q):
    uu, qq, F = layout()[name]; i = np.clip(np.searchsorted(uu, u, side="right") - 1, 0, len(uu) - 2); j = np.clip(np.searchsorted(qq, q, side="right") - 1, 0, len(qq) - 2); a = np.clip((u - uu[i]) / (uu[i + 1] - uu[i]), 0, 1)[..., None]; b = ((q - qq[j]) / (qq[j + 1] - qq[j]))[..., None]; return (F[i, j] * (1 - b) + F[i, j + 1] * b) * (1 - a) + (F[i + 1, j] * (1 - b) + F[i + 1, j + 1] * b) * a
SN = {1: "l", -1: "r"}
def upper(side, res, fine=True):
    """the upper as a part: everything above the sole, both islands"""
    U, B, M, u, nrim, q = upper_grid(side, res, fine); n, m = U.shape[:2]; c = np.argmin(np.abs(u - CAPROW)); u = u.copy(); u[c] = CAPROW; col = colour(B, side, M) if fine else np.zeros(U.shape, np.float32); wr = welt(np.clip(B[..., 1], Y0, Y1)); keep = B[..., 2] > wr - (.009 if fine else .015); keep[:nrim] = True
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij"); i, j = i.ravel(), j.ravel(); jj = (j + 1) % m; tri = np.concatenate([np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + jj], 1), np.stack([i * m + j, (i + 1) * m + jj, i * m + jj], 1)]); R = np.concatenate([np.stack([i, i + 1, i + 1], 1), np.stack([i, i + 1, i], 1)]); K = np.concatenate([np.stack([j, j, j + 1], 1), np.stack([j, j + 1, j + 1], 1)])
    tip = len(U.reshape(-1, 3)); jt = np.arange(m); tri = np.concatenate([tri, np.stack([(n - 1) * m + jt, np.full(m, tip), (n - 1) * m + (jt + 1) % m], 1)]); R = np.concatenate([R, np.full((m, 3), n - 1)]); K = np.concatenate([K, np.stack([jt, jt, jt + 1], 1)]); x = np.vstack([U.reshape(-1, 3), U[-1].mean(0) + (0, .0003, 0)]); b = np.vstack([B.reshape(-1, 3), B[-1].mean(0)]); kp = np.r_[keep.ravel(), True]
    R = np.where(tri == tip, n - 1, R); tri = np.where(tri >= (n - 1) * m, tip, tri); kp[tip] = True          # the last ring is one point, as in the unwrap
    ok = kp[tri].all(1) & (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2]); tri, R, K = tri[ok], R[ok], K[ok]; cap = R.min(1) >= c; far = K.max(1) > m // 2; uv = np.where(cap[:, None, None], uv_at("cap", u[R], K / m), np.where(far[:, None, None], uv_at("shaft_in", u[R], np.maximum(K / m, .5)), uv_at("shaft_out", u[R], np.minimum(K / m, .5)))); used, t = np.unique(tri, return_inverse=True); t = t.reshape(-1, 3); nm = "boot_" + SN[side]
    d = finish(nm + "_upper", x[used], b[used], t, uv, np.where(cap, nm + "/cap", np.where(far, nm + "/shaft_in", nm + "/shaft_out")), np.vstack([col.reshape(-1, 3), col[-1].mean(0)])[used], side); d["rim"] = np.r_[(M["rim"] / M["rim"][:nrim].max()).ravel(), 1.][used]; return d

# ------------------------------------------------------------------ the tongue
def tongue(side, res, fine=True):
    """a padded strip in the opening that stands 25 to 30 mm out of the shaft and tips forward. Closed section, one island: front and back unrolled"""
    zf = lambda z: YF(np.clip(z, .045, .345)); y0 = float(zf(.345)) - .0030; tilt = .006 * side; path = np.array([(float(zf(.272)) - .0034, .272), (float(zf(.30)) - .0032, .300), (float(zf(.325)) - .0030, .325), (y0, .345), (y0 + .0034, .3575), (y0 + .0105, .3680), (y0 + .0205, .3745)]); L = arclen(path); f = CubicSpline(L, path); n = int(L[-1] / res) + 1; s = np.linspace(0, L[-1], n); P = f(s); T = unit(f(s, 1)); N = np.c_[T[:, 1], -T[:, 0]]; N *= np.sign(N[:1, :1])
    e = L[-1] - s; w = np.interp(P[:, 1], [.272, .325, .340, .354, .366, .380], [.0225, .0262, .0285, .0370, .0385, .0385]); w = gaussian_filter1d(w, .004 / res); w = w * np.sqrt(np.clip(1 - np.clip(1 - e / .024, 0, 1) ** 2.6, .0004, 1)); th = .0056 * np.sqrt(np.clip(1 - np.clip(1 - e / .004, 0, 1) ** 2, .02, 1)); m = int(.160 / res / 2) * 2; a = np.arange(m) / m; k = m // 2; g = np.where(a < .5, a * 4 - 1, 3 - a * 4); up = np.where(a < .5, 1., -1.)          # g -1..1 across, front first
    X = g[None] * w[:, None]; rim = np.sqrt(np.clip(1 - np.clip((np.abs(g)[None] - 1) * w[:, None] / .0028 + 1, 0, 1) ** 2, 0, 1)); H = up * th[:, None] / 2 * rim; xm = XM(P[:, 1])[:, None]; q = np.stack([np.broadcast_to(xm, X.shape), X, np.broadcast_to(s[:, None], X.shape) + 5. * side], -1)
    bend = -5.4 * X ** 2 * np.interp(P[:, 1], [.30, .345, .375], [1, 1, .55])[:, None] + tilt * (X / .036) * ss((P[:, 1] - .345) / .02)[:, None] + .0035 * fb(np.stack([X * 0, X, np.broadcast_to(s[:, None], X.shape)], -1), 22, 40 + side, 2) * ss((s - .055) / .03)[:, None]; d = .0014 * fb(q + up[:, None] * .7, 30, 41, 3); M = np.zeros(X.shape)
    if fine:
        ed = np.minimum(w[:, None] - np.abs(X), e[:, None]); h, M = thread((np.abs(X) < w[:, None] - .008) * X + s[:, None], ed - .0055, .0072, .0054, .00095, 5); fr = up > 0; M = M * fr; d = d + h * fr - .0006 * np.exp(-((ed - .0055) / .0022) ** 2) * fr + .00022 * fb(q + up[:, None], 160, 42, 2)
        for y1 in (.316, .334, .352): d = d + fold(P[:, 1, None] - y1 - .004 * np.sin(X * 90 + y1 * 400), .0022, .0017, .4) * fr
    H = H + d * np.where(rim > .3, 1, 0) * up + bend; co = np.stack([xm + X, P[:, 0, None] + N[:, 0, None] * H, P[:, 1, None] + N[:, 1, None] * H], -1); per = np.r_[0, np.cumsum(np.full(m, .160 / m))]; tr = grid_tris(n, m); i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij"); i, j = i.ravel(), j.ravel()
    R = np.concatenate([np.stack([i, i + 1, i + 1], 1), np.stack([i, i + 1, i], 1)]); K = np.concatenate([np.stack([j, j, j + 1], 1), np.stack([j, j + 1, j + 1], 1)]); uv = np.stack([per[K], s[R]], -1); x = co.reshape(-1, 3)
    v = np.einsum("ij,ij->i", x[tr[:, 0]] - x.mean(0), np.cross(x[tr[:, 1]] - x.mean(0), x[tr[:, 2]] - x.mean(0))).sum(); c = mix(np.broadcast_to(TAN * (.95 if side > 0 else .5) + (0 if side > 0 else .3) * RED, co.shape) * (1 + .3 * fb(q, 30, 43, 3))[..., None], THREAD, M); c = mix(c, DIRT, .6 * ss(fb(q, 18, 44, 3) + .2)).reshape(-1, 3)
    if v < 0: tr = tr[:, [0, 2, 1]]; uv = uv[:, [0, 2, 1]]
    p = x.copy(); nm = "boot_" + SN[side]; return finish(nm + "_tongue", x, p, tr, uv, np.full(len(tr), nm + "/tongue"), c.astype(np.float32), side)

def finish(name, x, loc, tr, uv, isl, col, side, W=None):
    """local mesh -> part in the world: faces outwards, texture never mirrored"""
    t = flip(tr, side); uv = uv[:, [0, 2, 1]] if side > 0 else uv; p = uv; s = np.sign((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])); uv = uv.copy()
    for i in np.unique(isl): k = isl == i; uv[k] *= (1 if s[k].sum() >= 0 else -1, 1)
    return dict(name=name, co=world(x, side), loc=loc, tris=t, uv=uv, isl=isl, W=weights(loc, side) if W is None else W, col=col)

# ------------------------------------------------------------------ the sole
def edge(y): return .0070 + .0048 * ss((y - .20) / .15)          # how far the welt stands out
def ground(x, y, side=1):
    """underside of the sole: toe spring, arch in front of the heel block, heel worn down on the outside, ball worn hollow"""
    wear = .0068 if side < 0 else .0055; z = .015 * ss((y - .365) / .15) ** 1.5 + .0120 * ss((y - .1690) / .0022) * ss((.290 - y) / .085); z = z + wear * ss((.060 - y) / .060) ** 1.4 * ss((x + .012) / .060) + .0022 * ss((y - .44) / .07) * ss((.02 - x) / .06); return z
def sole(side, res, fine=True):
    n = int(1.36 / res / 2) * 2; o = _r; l = arclen(np.r_[_r, _r[:1]]); lt = l[_k]; o = np.r_[_r, _r[:1]]; q = np.r_[np.linspace(0, lt, n // 2, endpoint=False), np.linspace(lt, l[-1], n // 2, endpoint=False)]; o = np.stack([np.interp(q, l, o[:, i]) for i in (0, 1)], 1); o[0], o[n // 2] = _r[0], _r[_k]          # column 0 = middle of the heel, n/2 = tip of the toe: both sides count alike
    t = unit(np.roll(o, -1, 0) - np.roll(o, 1, 0)); nn = np.c_[t[:, 1], -t[:, 0]]; nn *= np.sign((nn * (o - o.mean(0))).sum()); y, w = o[:, 1], welt(o[:, 1]); e = edge(y) * (1 + .10 * fb(np.c_[o, o[:, :1] * 0], 18, 51 + side, 2)); a = o + nn * (e + .001)[:, None]; g = ground(a[:, 0], a[:, 1], side); Z = 0 * w; mid = (w + g) / 2
    prof = [(Z - .0125, w + .0010), (e - .0022, w + .0004), (e - .0004, w - .0012), (e, w - .0030), (e - .0004, w - .0052), (e - .0020, w - .0066), (e - .0020, w - .0076), (e - .0002, w - .0092), (e + .0006, mid + .003), (e + .0001, g + .0168), (e - .0013, g + .0152), (e - .0013, g + .0142), (e + .0006, g + .0126), (e + .0010, g + .0060), (e + .0002, g + .0022), (e - .0030, g + .0002)]
    A = np.stack([np.c_[p, q] for p, q in prof]); l = arclen(A[:, n // 4]); K = max(int(l[-1] / res), 9); keys = np.linspace(0, l[-1], K) if fine else np.array([0, l[2], l[4], l[8], l[13], l[-1]]); S = np.stack([np.stack([np.interp(keys, l, A[:, i, c]) for i in range(n)], 1) for c in range(2)], -1); z = S[..., 1]; P = np.concatenate([o[None] + nn[None] * S[..., :1], z[..., None]], -1)
    per = arclen(np.vstack([a, a[:1]])); q = P + (0, 0, 3. * side); d = .0011 * fb(q, 20, 52, 2) + .0006 * fb(q, 70, 53, 2); T = np.zeros(z.shape); vis = ss((S[..., 0] - .001) / .003); M_c = np.zeros(z.shape); up = w[None] - z
    if fine:
        s_ = np.broadcast_to(per[None, :-1], z.shape); on = (S[..., 0] < e[None] - .0004) & (up < .002) & (S[..., 0] > -.004); off = S[..., 0] - np.maximum(e * .50, .0024)[None]; h, t_ = thread(s_, off, .0090, .0068, .00150, 9 + side, .04); d = np.where(on, d * .5 + h - .0006 * np.exp(-(off / .0028) ** 2), d); T = np.where(on, t_, 0)
        side_ = np.clip((up - .004) / .003, 0, 1)
        for i, (y1, k, h) in enumerate(((.297, .30, .0016), (.321, -.25, .0034), (.338, .20, .0024), (.349, -.10, .0030), (.379, .35, .0018))): v = np.clip((z - g[None]) / (w - g)[None], 0, 1); v = 1 - v if i % 2 == 0 else v; wd = .0006 + .0030 * np.clip(.72 - .22 * (i % 3) - v, 0, 1); f = np.exp(-(np.abs(P[..., 1] - y1 - k * (z - .03) - .0045 * fb(q, 42, 54 + i, 3)) / wd) ** 1.6) * side_ * ss((.80 - .22 * (i % 3) - v) / .12); d -= h * f; M_c = np.maximum(M_c, f)          # cracks where the sole bends
        c1, _ = kit.drops(q.reshape(-1, 3), .020, .6, .002, .0075, 1.8, .5, 55 + side); c1 = c1.reshape(z.shape); low = np.exp(-((z - g[None]) / .008) ** 2); d -= c1 * (.0006 + .0022 * low) * side_; c2, _ = kit.drops(q.reshape(-1, 3), .0065, .5, .0008, .0024, 2.2, .5, 56); d -= .0005 * c2.reshape(z.shape) * side_ + .00025 * fb(q * (1, 1, 5), 90, 57, 2) * side_
        k = (P[..., 1] < .1685) * side_; d -= .0009 * np.exp(-((z - .0285) / .0010) ** 2) * k          # lifts of the heel
    N = normals(P); P = P + N * (d * np.clip(vis + .0, 0, 1))[..., None]; R = P[-1]; pair = (n - np.arange(n)) % n; yc = np.clip((R[:, 1] + R[pair, 1]) / 2, .045, .455); lo, hi = half(yc); ax = np.c_[(lo + hi) / 2, yc]; Ku = max(int(.075 / res), 3) if fine else 4; f = np.linspace(0, 1, Ku + 1)[1:] ** .9; Q = R[None, :, :2] * (1 - f)[:, None, None] + ax[None] * f[:, None, None]; zu = ground(Q[..., 0], Q[..., 1], side); qz = np.concatenate([Q, zu[..., None]], -1); du = .0010 * fb(qz, 14, 58 + side, 2); cu = np.zeros(zu.shape)
    if fine:
        din = (f[:, None] * np.linalg.norm(R[:, :2] - ax, axis=1)[None]); du += .0016 * np.exp(-((din - .0120) / .0014) ** 2) - .0016 * ss((np.hypot(Q[..., 0] / .055, (Q[..., 1] - .365) / .075) - 1) / -.5); h, tt = thread(np.broadcast_to(per[None, :-1], din.shape), din - .0120, .0090, .0062, .0012, 12, .30); du = du - h * .5
        for i, y1 in enumerate((.318, .334, .351, .370)): c = np.exp(-(np.abs(Q[..., 1] - y1 - .004 * fb(qz, 34, 60 + i, 2)) / .0013) ** 1.3) * ss(fb(qz, 12, 64 + i, 2) + .55); du += .0020 * c; cu = np.maximum(cu, c)
        for i, (nx, ny) in enumerate([(sx * r_ * np.sin(t_), .078 + .058 * r_ / .042 * np.cos(t_)) for r_, k in ((.042, 11), (.022, 6)) for sx in (1,) for t_ in np.arange(k) * 2 * np.pi / k + .3] + [(0, .455), (.03, .44), (-.03, .44), (.05, .41), (-.048, .405)]): r = np.hypot(Q[..., 0] - nx, Q[..., 1] - ny); du = np.where(r < .0034, -.0011 * np.sqrt(np.clip(1 - (r / .0034) ** 2, 0, 1)), du); cu = np.where(r < .0032, -1, cu)          # nails
        c1, _ = kit.drops(qz.reshape(-1, 3), .024, .6, .002, .009, 1.8, .5, 66); du += c1.reshape(zu.shape) * .0011 + .0004 * fb(qz, 110, 67, 2)
    qz[..., 2] = np.maximum(zu + du, 0); G = np.concatenate([P, qz]); r, m = G.shape[:2]; i, j = np.meshgrid(np.arange(r - 1), np.arange(m), indexing="ij"); i, j = i.ravel(), j.ravel(); tr = grid_tris(r, m); I = np.concatenate([np.stack([i, i + 1, i + 1], 1), np.stack([i, i + 1, i], 1)]); J = np.concatenate([np.stack([j, j, j + 1], 1), np.stack([j, j + 1, j + 1], 1)]); x = G.reshape(-1, 3)
    h0, t0 = 0, n // 2; k = (j - h0) % m; outer = np.tile(k < (t0 - h0) % m, 2); ref = np.where(outer[:, None], h0, t0); u = per[-1] * ((J - ref) % (m + 0) + np.where((J - ref) % m == 0, np.where((J.min(1, keepdims=True) - ref) % m == 0, 0, m), 0)) / m; v = -np.r_[keys, np.full(Ku, keys[-1])][I]; us = np.stack([u, v], -1); xy = x[tr][:, :, :2]; nu = len(P); und = I.min(1) >= nu - 1; uv = np.where(und[:, None, None], xy, us); nm = "boot_" + SN[side]
    isl = np.where(und, nm + "/under", np.where(outer, nm + "/sole_out", nm + "/sole_in")); vv = np.einsum("ij,ij->i", x[tr[:, 0]] - x.mean(0), np.cross(x[tr[:, 1]] - x.mean(0), x[tr[:, 2]] - x.mean(0)))
    c = np.broadcast_to(SOLE_C, G.shape) * (1 + .32 * fb(G + 3 * side, 16, 68, 4))[..., None]; tn = np.concatenate([T, 0 * zu]); c = mix(c, DIRT, .55 * ss((.016 - G[..., 2] + .014 * fb(G, 40, 69, 3)) / .014)); c = mix(c, DIRT * .7, np.concatenate([np.maximum(M_c, .8 * np.exp(-((up - .0071) / .0011) ** 2)), np.maximum(cu, 0)])); c = mix(c, BRASS * .5, np.concatenate([0 * z, np.maximum(-cu, 0)])); c = mix(c, THREAD, tn)
    if vv.sum() < 0: tr = tr[:, [0, 2, 1]]; uv = uv[:, [0, 2, 1]]
    loc = np.concatenate([np.concatenate([o[None] + nn[None] * S[..., :1], z[..., None]], -1), np.concatenate([Q, zu[..., None]], -1)]).reshape(-1, 3); ar = np.linalg.norm(np.cross(x[tr[:, 1]] - x[tr[:, 0]], x[tr[:, 2]] - x[tr[:, 0]]), axis=1); ok = ar > 1e-12; _, i0, wl = np.unique(np.round(x[-m:] * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True); w_ = np.arange(len(x)); w_[-m:] = len(x) - m + i0[wl.ravel()]; tr = w_[tr]          # the two sides are one along the middle
    return finish(nm + "_sole", x, loc, tr[ok], uv[ok], isl[ok], np.clip(c, 0, 1).reshape(-1, 3).astype(np.float32), side)

# ------------------------------------------------------------------ the laces: cords that were laid on the boot by a little rope solver
CORD = .0056          # radius
def settle(ropes, fix, V, T, frames=220, g=.00016, r=CORD, bend=.25, hold=None):
    """ropes: list of (n,3) points; fix: list of bool (n,) held points. They keep their length and curl, fall, lie on the mesh V, T and on each other. hold: per rope, how strongly it is drawn back to where it was laid"""
    x = np.concatenate(ropes); f = np.concatenate(fix); rid = np.repeat(np.arange(len(ropes)), [len(a) for a in ropes]); w = np.where(f, 0., 1.); n = np.arange(len(x)); x0 = x.copy(); hd = np.repeat(np.zeros(len(ropes)) if hold is None else np.asarray(hold, float), [len(a) for a in ropes])[:, None] * w[:, None]; B = kit.BVH(V, T); N = kit.vertex_normals(V, T); v = np.zeros_like(x); sets = []
    for hop, k in ((1, 1.), (2, bend), (4, bend * .5)):
        i = n[:-hop][rid[:-hop] == rid[hop:]]; l = np.linalg.norm(x[i + hop] - x[i], axis=1)
        for c in range(2 * hop): m = (i // hop if hop > 1 else i) % 2 == c // hop; m &= (i % hop) == c % hop; sets.append((i[m], i[m] + hop, l[m], k))
    for it in range(frames):
        o = x.copy(); v *= .90; v[:, 2] -= g; x = x + np.clip(v, -.0012, .0012) * w[:, None]; x += (x0 - x) * hd
        for _ in range(3):
            for i, j, l, k in sets: d = x[j] - x[i]; q = np.linalg.norm(d, axis=1); s = np.maximum(w[i] + w[j], 1e-9); c = (d * ((q - l) / np.maximum(q, 1e-9) * k / s)[:, None]); x[i] += c * w[i, None]; x[j] -= c * w[j, None]
            p = cKDTree(x).query_pairs(1.9 * r, output_type="ndarray"); p = p[(rid[p[:, 0]] != rid[p[:, 1]]) | (np.abs(p[:, 0] - p[:, 1]) > 7)]
            if len(p): d = x[p[:, 1]] - x[p[:, 0]]; q = np.linalg.norm(d, axis=1); c = d * ((1.9 * r - q) / np.maximum(q, 1e-9) * .5)[:, None]; a = np.zeros_like(x); k = np.zeros(len(x)); np.add.at(a, p[:, 1], c); np.add.at(a, p[:, 0], -c); np.add.at(k, p.ravel(), 1); x += a / np.maximum(k, 1)[:, None] * w[:, None] * 1.4
            t, b, _ = B.closest(x); y = np.einsum("nk,nkj->nj", b, V[T[t]]); m = unit(np.einsum("nk,nkj->nj", b, N[T[t]])); h = ((x - y) * m).sum(1); push = np.clip(r * .90 - h, 0, .004); x += m * (push * w)[:, None]
        v = (x - o) * .9; hit = push > 0; v[hit] *= .5
    out = np.split(x, np.cumsum([len(a) for a in ropes])[:-1]); up = np.split(m, np.cumsum([len(a) for a in ropes])[:-1]); return out, up
_tb = {}
def tube(name, P, up, r, side, level, res, rows=4, sides=4, open_=True, ends=(1., 1.), v0=0., isl="lace/cord", seed=0, fray=(False, False), w=None, braid=True, taper=.010):
    """a cord along points P. r = radius, ends = how thick it is at its two ends, up (n,3) = away from the boot. lo: `rows` spans, sides points round it (open_: the side towards the boot is left out)"""
    P = np.asarray(P, float); l = arclen(P); L = l[-1]; cs = CubicSpline(l, P); us = CubicSpline(l, np.broadcast_to(up, P.shape)); hi = level == "hi"
    if hi: s = np.linspace(0, L, max(int(L / res), 6) + 1); m = max(int(2 * np.pi * CORD / res), 14); a = np.linspace(0, 2 * np.pi, m + 1) - np.pi
    else:
        g = np.linspace(0, L, 200); k = np.linalg.norm(cs(g, 2), axis=1); q = np.r_[0, np.cumsum((.6 / L + np.sqrt(k) * .30)[1:] * np.diff(g))]; s = np.interp(np.linspace(0, q[-1], rows + 1), q, g); s[1:-1] = np.clip(s[1:-1], .003, L - .003); s = s if rows != 3 else L * np.array([0, .24, .76, 1.]); a = np.linspace(-2.05, 2.05, sides) if open_ else np.linspace(-np.pi, np.pi, sides + 1)
    p, t = cs(s), unit(cs(s, 1)); n = us(s); n = unit(n - (n * t).sum(1, keepdims=True) * t); b = np.cross(t, n); q = lambda e, k: k + (1 - k) * ss(e / taper); R = r * q(s, ends[0]) * q(L - s, ends[1]) * (1 + .06 * noise3(np.c_[s * 70, s * 0 + seed, s * 0], 5)); A, S = np.meshgrid(a, s); C_, D_ = np.cos(A), np.sin(A); H = 0 * A; fr = np.zeros(A.shape)
    for e, on in zip((s, L - s), fray):
        if on: R = R * (1 + .16 * ss((.009 - e) / .009) - .20 * np.exp(-((e - .0115) / .0030) ** 2)); fr = np.maximum(fr, ss((.0115 - e) / .004)[:, None] + 0 * A); far = e
    if hi and braid: k = 2 * np.pi * (S + v0) / .0105; H = .00072 * (np.maximum(np.sin(3 * A + k), np.sin(3 * A - k)) - .35) * (1 - fr) + .0019 * (np.abs(np.sin(4 * A + 2 * noise3(np.stack([A * 2, S * 120, 0 * A], -1).reshape(-1, 3), 3).reshape(A.shape))) - .6) * fr
    fat = 1.0 if hi else 1.06 if not open_ else 1.03; X = p[:, None] + n[:, None] * ((R[:, None] * fat + H) * C_ * .90)[..., None] + b[:, None] * ((R[:, None] * fat + H) * D_ * 1.04)[..., None]; k_ = X.shape[1]
    tr = grid_tris(len(s), k_, False); uvg = np.stack([A * CORD, S + v0], -1).reshape(-1, 2); x = X.reshape(-1, 3); uv = uvg[tr]
    if hi or not open_:          # sew the seam, close the ends
        w_ = np.arange(len(x)); w_[k_ - 1::k_] = np.arange(len(s)) * k_; tr = w_[tr]
        for e, row, sg in ((ends[0], 0, 0), (ends[1], len(s) - 1, 1)):
            if e < .5: continue
            c = len(x); x = np.vstack([x, p[row] + (t[row] * R[row] * .35) * (1 if sg else -1)]); j = row * k_ + np.arange(k_ - 1); f = np.stack([w_[j], w_[j + 1], np.full(k_ - 1, c)], 1); f = f if not sg else f[:, [1, 0, 2]]; g = np.stack([uvg[j], uvg[j + 1], np.stack([uvg[j, 0], uvg[j, 1] + (-.002, .002)[sg]], 1)], 1); g = g if not sg else g[:, [1, 0, 2]]; tr = np.vstack([tr, f]); uv = np.concatenate([uv, g])
    mid = np.arange(len(tr))[len(tr) // 3]; q0 = x[tr[mid]]; nn = np.cross(q0[1] - q0[0], q0[2] - q0[0]); c = q0.mean(0); ax = p[np.argmin(np.linalg.norm(p - c, axis=1))]
    if nn @ (c - ax) < 0: tr = tr[:, [0, 2, 1]]; uv = uv[:, [0, 2, 1]]
    col = np.zeros((len(x), 3), np.float32)
    if hi: gr = fb(x + 2. * side, 26, 81, 3); c_ = mix(np.broadcast_to(np.array((.34, .185, .030)), x.shape) * (1 + .25 * gr)[:, None], DIRT * 1.6, .75 * ss(gr * 1.1 + .15)); hh = np.r_[H.ravel(), np.zeros(len(x) - H.size)]; c_ = mix(c_, DIRT, .38 * ss((-.00008 - hh) / .0003) * (hh != 0)); col = np.clip(c_, 0, 1).astype(np.float32)
    W = np.repeat(weights(np.asarray(w, float)[None], side), len(x), 0) if w is not None else None; used, inv = np.unique(tr, return_inverse=True); return finish(name, x[used], x[used], inv.reshape(-1, 3).astype(np.int32), uv, np.full(len(tr), isl), col[used], side, W if W is None else W[used])

BROKEN = {1: None, -1: (2, 1)}          # which strand is broken and knotted: between eyelet pairs k and k + 1, 1 = the one on top
def knot(name, c, ax, out_, side, level, res, k=1.0, turns=1.45):
    """the cord slung round a bundle: c middle, ax along the bundle, out_ away from the boot"""
    ax = unit(ax); n = unit(out_ - (out_ @ ax) * ax); b = np.cross(ax, n); a = np.linspace(-.35, turns, 60) * 2 * np.pi - np.pi / 2; q = (a - a[0]) / (a[-1] - a[0]); P = c + (n[None] * np.sin(a)[:, None] * .0088 + b[None] * np.cos(a)[:, None] * .0100) * k + ax[None] * ((q - .5) * .0115 * k)[:, None]; up = unit(P - c - ((P - c) @ ax)[:, None] * ax); return tube(name, P, up, CORD * .97 * k, side, level, res, 8, 3, True, (.6, .6), .02, w=c)
def lay(side):
    """where every cord of one boot runs: dict name -> (points, up)"""
    if side in _tb: return _tb[side]
    M = [upper(side, .0036, False), tongue(side, .0040, False)]; V = np.concatenate([local(p["co"], side) for p in M]); T = np.concatenate([flip(p["tris"], side) + o for p, o in zip(M, (0, len(M[0]["co"])))]).astype(np.int32); E, EN = eyelets(); rs = np.random.RandomState(5 + side); R, F, K = [], [], []; n_of = lambda L: max(int(L / .0036), 8) + 1
    B = kit.BVH(V, T); vn = kit.vertex_normals(V, T)
    def front(x, z):          # place and direction of the surface in front, seen from the front
        o = np.array([[x, .36, z]]); t, b, d = B.rays(o, np.array([[0, -1., 0]])); return o[0] - (0, d[0], 0), unit(np.einsum("k,kj->j", b[0], vn[T[t[0]]]))
    def strand(a, b, na, nb, lift, slack):
        L = np.linalg.norm(b - a); n = n_of(L * (1 + slack)); t = np.linspace(0, 1, n)[:, None]; h = np.interp(t[:, 0], [0, .06, .16, .5, .84, .94, 1], [-.0030, .0035, .0065, .0085 + lift, .0065, .0035, -.0030])[:, None]; m = unit(na * (1 - t) + nb * t); p = a * (1 - t) + b * t + m * h; p[:, 2] -= .9 * slack ** .5 * L * .25 * np.sin(np.pi * t[:, 0]); f = np.zeros(n, bool); f[:2] = f[-2:] = True; return p, f
    for k in range(5):
        top = (k + (side > 0)) % 2
        for j in (0, 1): s = {(1, 3, 0): .10, (1, 1, 1): .06, (-1, 2, 0): .12}.get((side, k, j), rs.uniform(.004, .03)); p, f = strand(E[k, j], E[k + 1, 1 - j], EN[k, j], EN[k + 1, 1 - j], .012 if j == top else 0., s); R.append(p); F.append(f); K.append("x%d%s" % (k, "ab"[j]))
    p, f = strand(E[0, 0], E[0, 1], EN[0, 0], EN[0, 1], 0, .01); R.append(p); F.append(f); K.append("bar")
    zk = .3235 + .002 * side; c, cn = front(float(XM(zk)) + .004 * side, zk); c = c + cn * .0185; ex = np.array([1., 0, 0]); dn = unit(np.cross(ex, cn)); dn = dn * (-1 if dn[2] > 0 else 1)
    for j, sg in enumerate((-1, 1)):          # from the top eyelets into the knot, the loops, the ends
        p, f = strand(E[5, j], c + ex * sg * .003 - dn * .001 - cn * .005, EN[5, j], cn, .002, .01); R.append(p); F.append(f); K.append("top%d" % j)
        def on(a, b, h):          # a metres round the shaft from the ridge, b metres down from the knot, h metres above the leather
            th = a / .080; z = zk - b; z_ = np.clip(z, .19, .336); o = np.stack([XM(z_) + .30 * np.sin(th), .105 + .30 * np.cos(th), z_], -1); d = np.stack([-np.sin(th), -np.cos(th), 0 * th], -1); t, bc, q = B.rays(o, d); return o + d * (q - h)[:, None] + np.stack([0 * z, 0 * z, z - z_], -1)
        ln, wd, dr = {(1, -1): (.088, .046, .42), (1, 1): (.076, .042, .80), (-1, -1): (.070, .040, 1.05), (-1, 1): (.090, .047, .34)}[side, sg]; t = np.linspace(0, 1, 120); a = 2 * np.pi * t; far = ln * (1 - np.cos(a)) / 2; sway = -wd / 2 * np.sin(a) * np.sin(a / 2) ** 1.0 * 1.30; e1 = unit(np.array([1, dr])); A_ = far * e1[0] - sway * e1[1]; B_ = far * e1[1] + sway * e1[0] + .022 * (far / ln) ** 2; near = np.exp(-np.minimum(t, 1 - t) / .06); P = on(sg * A_, B_, .0068 + .0045 * np.sin(np.pi * t) + .007 * (t > .5) * np.exp(-((t - .82) / .12) ** 2)); P = P * (1 - near)[:, None] + (c + ex * sg * (.004 + 40 * .0006 * np.minimum(t, 1 - t)[:, None] * 6)) * near[:, None]
        q = arclen(P); m = n_of(q[-1]); P = np.stack([np.interp(np.linspace(0, q[-1], m), q, P[:, i]) for i in range(3)], 1); f = np.zeros(m, bool); f[:3] = f[-3:] = True; R.append(P); F.append(f); K.append("loop%d" % j)
        ln, dr, cu = {(1, -1): (.112, .42, .010), (1, 1): (.088, .75, -.012), (-1, -1): (.092, .95, .012), (-1, 1): (.118, .30, -.008)}[side, sg]; t = np.linspace(0, 1, n_of(ln)); e1 = unit(np.array([dr, 1])); P = on(sg * (ln * t * e1[0] + cu * np.sin(np.pi * t)) + .003 * sg, .006 + ln * t * e1[1], .0066 + .008 * np.exp(-((t - .25) / .2) ** 2)); near = np.exp(-t / .07)[:, None]; P = P * (1 - near) + (c + ex * sg * .004 + dn * .005 - cn * .001) * near; f = np.zeros(len(P), bool); f[:3] = True; R.append(P); F.append(f); K.append("end%d" % j)
    X, U = settle(R, F, V, T, hold=[.05 if k[:4] == "loop" else .02 if k[:3] == "end" else 0 for k in K]); out = {}
    for k, x, u, f in zip(K, X, U, F): s = np.stack([gaussian_filter1d(x[:, i], 1.6, mode="nearest") for i in range(3)], 1); s[f] = x[f]; u = unit(np.stack([gaussian_filter1d(u[:, i], 4, mode="nearest") for i in range(3)], 1)); out[k] = (s, u)
    _tb[side] = (out, c, cn, ex, dn, B, vn, V, T); return _tb[side]
def laces(level="hi", res=None):
    res = res or .0009; out = []
    for side in (1, -1):
        L, c, cn, ex, dn, B, vn, V, T = lay(side); nm = "lace_%s_" % SN[side]; order = sorted(L, key=lambda k: (not k.startswith("loop"), k)); longest = max(L, key=lambda k: arclen(L[k][0])[-1]); order.remove(longest); order.insert(0, longest)
        for i, k in enumerate(order):
            p, u = L[k]; kind = k.rstrip("0123456789ab"); sunk = .60; e = dict(x=(sunk, sunk), bar=(sunk, sunk), top=(sunk, .75), loop=(.72, .72), end=(.75, 1.)); g = dict(x=(3, 4, True), bar=(2, 4, True), top=(2, 4, True), loop=(10, 4, True), end=(4, 4, True))[kind]
            if BROKEN[side] and k == "x%d%s" % (BROKEN[side][0], "ab"[BROKEN[side][1]]):
                h = len(p) // 2; q = p + u * (.0035 * np.exp(-((np.arange(len(p)) - h) / 3.) ** 2))[:, None]; ax = unit(q[h + 2] - q[h - 2]); out.append(tube(nm + k, q, u, CORD, side, level, res, 4, 4, True, (sunk, sunk), .01, seed=i)); out.append(knot(nm + "mend", q[h] + u[h] * .001, ax, u[h], side, level, res, .92, 1.2)); b = np.cross(u[h], ax)
                for z, (s1, s2, ln) in enumerate(((1, .9, .027), (-1, -.7, .021))): t = np.linspace(0, 1, 9)[:, None]; P = q[h] + u[h] * .004 + ln * t * (unit(b * s1 + ax * s2 * .8 + u[h] * .55)) - np.array([0, 0, 1.]) * .010 * t ** 2; out.append(tube(nm + "stub%d" % z, P, u[h], CORD * .95, side, level, res, 2, 3, True, (.8, 1.), .03, fray=(False, True), seed=i + z, w=q[h]))
                continue
            fr = kind == "end" and (k[-1] == "0") == (side > 0); out.append(tube(nm + k, p, u, CORD, side, level, res, *g, e[kind], .0 if kind == "loop" else .01 + .004 * (i % 7), seed=i, fray=(False, fr)))
            if kind == "end" and not fr: t = unit(p[-1] - p[-4]); P = p[-1] + t * np.linspace(-.004, .019, 8)[:, None]; q = tube(nm + "tag", P, u[-1], CORD * .74, side, level, res, 2, 4, False, (1., .8), 0., "lace/tag", braid=False, taper=.004); q["col"] = np.zeros_like(q["col"]) + np.array((.17, .13, .07), np.float32); out.append(q)
        out.append(knot(nm + "knot", c, ex + .12 * side * dn, cn, side, level, res))
    return out

# ------------------------------------------------------------------ the socks (cloth file, see ref/jailor/cloth.py Grid)
def socks(rows=84, cols=112):
    """tubes 4 mm over the skin from inside the boot to under the trouser band, slouched in two rolls above the shaft. His left one blue with dots, the right one another, plain dark"""
    co, t = body.load(3); wt = np.load(C + "W3.npy"); co = co + np.load(C + "d_bulk.npz")["d"]; Pz = body.bind(); G = dict(co=[], tris=[], uv=[], ptri=[], pid=[], wid=[], W=[], col=[]); tags = {}; n = m = 0
    for k, side in enumerate((1, -1)):
        S = "Left" if side > 0 else "Right"; g = wt[:, [IX[S + "Leg"], IX[S + "Foot"]]].sum(1) > .5; g &= co[:, 2] < .45; f = g[t].all(1); i, tt = np.unique(t[f], return_inverse=True); X = Pz.skin(co[i], wt[i]); tt = tt.reshape(-1, 3).astype(np.int32); B = kit.BVH(X, tt); vn = kit.vertex_normals(X, tt); a, b = Pz.heads["mixamorig:%sFoot" % S], Pz.heads["mixamorig:%sLeg" % S]
        z = np.linspace(.250, .474, rows); th = np.arange(cols) * 2 * np.pi / cols; Z, H = np.meshgrid(z, th, indexing="ij"); o = a + (b - a) * ((Z - a[2]) / (b[2] - a[2]))[..., None]; o[..., 2] = Z; d = np.stack([np.cos(H), np.sin(H), 0 * H], -1); ti, bc, r = B.rays(o.reshape(-1, 3), d.reshape(-1, 3)); assert (ti >= 0).all(), "sock: a ray missed the leg"; r = r.reshape(Z.shape); w = np.einsum("nk,nkb->nb", bc, wt[i][tt[ti]]); r = gaussian_filter(np.concatenate([r[:, -9:], r, r[:, :9]], 1), (1.2, 1.2), mode="nearest")[:, 9:-9]
        q = np.stack([np.cos(H) * .05, np.sin(H) * .05, Z + side], -1); wob = .006 * fb(q, 14, 90 + k, 2); h = .0040 + 0 * Z; lie = ss((.424 - Z) / .012) * ss((Z - .318) / .02)
        for z0, tilt, big, c in ((.350, .010, .0110, .4), (.3780, -.012, .0170, 2.2), (.4060, .009, .0110, 4.0)): e = Z - (z0 + tilt * np.cos(H - c) + wob); y = np.exp(-(e / .0088) ** 2) * (.72 + .5 * fb(q, 9, 93 + k, 1)) - .42 * np.exp(-((e + .0125) / .0034) ** 2); h += lie * big * y
        h += .0012 * fb(q, 34, 96, 2) + .0007 * np.sin(H * 22 + 40 * wob) * ss((Z - .32) / .02); h = np.maximum(h, .0030); P = o + d * (r + h)[..., None]; per = np.linalg.norm(np.diff(np.concatenate([P, P[:, :1]], 1), axis=1), axis=2).sum(1).mean(); up = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]; ac = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.concatenate([P, P[:, :1]], 1), axis=1), axis=2).mean(0))]; U = np.stack(np.meshgrid(up, ac, indexing="ij")[::-1], -1).reshape(-1, 2)
        T = grid_tris(rows, cols + 1, False); wid = (np.arange(rows)[:, None] * cols + np.r_[np.arange(cols), 0][None]).ravel(); x = P.reshape(-1, 3); q3 = x[wid[T]]; out_ = np.einsum("ij,ij->i", np.cross(q3[:, 1] - q3[:, 0], q3[:, 2] - q3[:, 0]), d.reshape(-1, 3)[wid[T[:, 0]]]).sum(); T = T if out_ > 0 else T[:, [0, 2, 1]]
        u_ = U[np.unique(wid, return_index=True)[1]]; rowi = np.floor(u_[:, 1] / .040); du = (u_[:, 0] / .0475 + .5 * (rowi % 2)) % 1 - .5; dv = u_[:, 1] / .040 - rowi - .5; dot = ss((.0135 - np.hypot(du * .0475, dv * .040)) / .0015 + .5); c_ = np.broadcast_to(np.array((.024, .050, .082) if side > 0 else (.030, .026, .024)), x.shape) * (1 + .3 * fb(x, 30, 97, 3))[:, None]; c_ = mix(c_, np.array((.26, .15, .03)), dot * (side > 0) * .9); c_ = mix(c_, DIRT, .45 * ss((.40 - x[:, 2]) / .08))
        G["co"].append(x); G["tris"].append(wid[T] + n); G["uv"].append(U); G["ptri"].append(T + m); G["pid"].append(np.full(len(U), k)); G["wid"].append(wid + n); G["W"].append(w); G["col"].append(np.clip(c_, 0, 1)); nm = "sock_" + SN[side]; tags["edge|%s|bottom" % nm] = np.arange(cols + 1) + m; tags["edge|%s|top" % nm] = np.arange(cols + 1) + m + (rows - 1) * (cols + 1); n += len(x); m += len(U)
    j = {k: np.concatenate(v) for k, v in G.items()}; w = np.where(j["W"] < 1e-3, 0, j["W"]); put(C + "socks.npz", co=j["co"], tris=j["tris"].astype(np.int32), uv=j["uv"], ptri=j["ptri"].astype(np.int32), pid=j["pid"], wid=j["wid"], names=np.array(["sock_l", "sock_r"]), rest=np.zeros(0), quads=np.zeros((0, 4), np.int32), W=(w / w.sum(1, keepdims=True)).astype(np.float32), col=j["col"].astype(np.float32), **tags); return j

# ------------------------------------------------------------------ both levels, saving
def fit(d, p, rim, it=4, stiff=.002, calm=.12):
    """pushes the points of the light mesh d along their normals until its faces run through the middle of the fine surface p, instead of cutting its corners"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    x0 = d["co"].astype(float).copy(); x = x0.copy(); T = d["tris"]; n = len(x); f = p["tris"]; a = np.linalg.norm(np.cross(p["co"][f[:, 1]] - p["co"][f[:, 0]], p["co"][f[:, 2]] - p["co"][f[:, 0]]), axis=1); m = p["co"][f].mean(1); fn = unit(np.cross(p["co"][f[:, 1]] - p["co"][f[:, 0]], p["co"][f[:, 2]] - p["co"][f[:, 0]]))
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); hold = np.zeros(n, bool); hold[u[c == 1].ravel()] = True; hold |= rim          # open edges and the lining stay
    G = coo_matrix((np.ones(2 * len(u)), (np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]])), (n, n)).tocsr(); G = diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G - diags(np.ones(n)); G = calm * len(p["tris"]) / n * (G.T @ G)          # neighbours move together
    for _ in range(it):
        N = kit.vertex_normals(x, T); t, b, q = kit.BVH(x, T).closest(m); tn = unit(np.cross(x[T[t, 1]] - x[T[t, 0]], x[T[t, 2]] - x[T[t, 0]])); y = np.einsum("nk,nkj->nj", b, x[T[t]]); g = ((tn * fn).sum(1) > .5) & (q < .016); h = ((m - y) * tn).sum(1); w = np.sqrt(a * g / a.mean()); k = (N[T[t]] * tn[:, None]).sum(2) * b
        A = coo_matrix(((k * w[:, None]).ravel(), (np.repeat(np.arange(len(m)), 3), T[t].ravel())), (len(m), n)).tocsr(); s = spsolve((A.T @ A + G + diags(np.where(hold, 1e6, stiff * len(m) / n))).tocsc(), A.T @ (h * w)); x = x + N * np.clip(s, -.004, .004)[:, None]
    s = np.clip(((x - x0) * N).sum(1), -.0055, .0055)          # where a push folds a face over, take it back step by step
    for _ in range(12):
        x = x0 + s[:, None] * N; c = unit(np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])); m0 = unit(np.cross(x0[T[:, 1]] - x0[T[:, 0]], x0[T[:, 2]] - x0[T[:, 0]])); w = (c * m0).sum(1) < .90
        if not w.any(): break
        k = np.unique(T[w]); s[k] *= .7
    d["co"] = x.astype(np.float32); return d
def thin(p, target, bend=True):
    """light version of a part: chosen points of the medium mesh, seams and rims kept, more of them where the toe bends"""
    from slim import slim, wedges
    x, l = p["co"], p["loc"]; wed, uv, t = wedges(p["tris"], p["uv"]); z = np.exp(-((l[:, 1] - .342) / .050) ** 2) if bend else np.zeros(len(x)); im = 1 + 1.6 * z + 1.3 * ss((l[:, 1] - .37) / .03) * (l[:, 2] > .06) if p["name"].endswith("upper") else 1 + 1.0 * z; rm = p.get("rim", np.ones(len(x))); im = im * np.where(rm < .5, .35, np.where((rm > .62) & (rm < 1), 5.0, 1)) * np.where((rm == 1) & (l[:, 2] > .325), 2.0, 1); far = np.where(z > .45, .042, .10)
    if p["name"].endswith("upper"):          # the lower edge stays in the sole, the edges of the opening stay clean
        wl = l[:, 2] - welt(np.clip(l[:, 1], Y0, Y1)); far = np.where((wl < .004) & (rm == 1), .048, far); im = im * (1 - .9 * np.exp(-((l[:, 1] - l[:, 1].max()) / .0020) ** 2)) * np.where((wl < -.006) & (rm == 1), 1.6, 1) * (1 + 2.0 * np.exp(-(panels(l, 1)["throat"] / .005) ** 2) * (rm == 1) * (l[:, 1] > .13))
    o = slim(x, wed, uv, t, target, imp=im, cap=far, seam=.02, flat=3e-5); q, inv = np.unique(wed[o], return_inverse=True); d = {k: v[q] for k, v in p.items() if k in ("co", "loc", "W", "col")}; T = inv.reshape(-1, 3).astype(np.int32)
    key = {}          # island of a triangle = the island its texture points belong to
    for w_, i in zip(t.ravel(), np.repeat(p["isl"], 3)): key.setdefault(int(w_), i)
    n = np.zeros(len(wed), object); n[list(key)] = list(key.values()); d.update(name=p["name"], tris=T, uv=uv[o], isl=np.array([n[a] for a in o[:, 0]], dtype=str)); return fit(d, p, (p["rim"][q] < .60) if "rim" in p else np.zeros(len(q), bool))
LOW = dict(upper=1370, tongue=70, sole=340); HI = .0015
def build(level="hi", res=None):
    out = []
    for side in (1, -1):
        for f, k in ((upper, "upper"), (tongue, "tongue"), (sole, "sole")): p = f(side, res or HI) if level == "hi" else thin(f(side, .0034 if k != "tongue" else .0040, False), LOW[k]); out.append(p)
    return out
_at = {}
def at(island, uv):
    """(island, texture places in metres (n,2)) -> local points of the bare boot (n,3), for panels(p, side) and leather(p, side); side is +1 for boot_l, -1 for boot_r. Needs cache/boots.npz"""
    if island not in _at: b = np.load(C + "boots.npz"); k = b["isl"] == list(b["islands"]).index(island); q = b["uv"][k].astype(float).reshape(-1, 2); _at[island] = kit.BVH(np.c_[q, 0 * q[:, 0]], np.arange(len(q), dtype=np.int32).reshape(-1, 3)), b["loc"][b["tris"][k]].astype(float)
    B, l = _at[island]; uv = np.asarray(uv, float).reshape(-1, 2); t, b, _ = B.closest(np.c_[uv, 0 * uv[:, 0]]); return np.einsum("nk,nkj->nj", b, l[t])
def join(parts):
    n = np.cumsum([0] + [len(p["co"]) for p in parts]); isl = np.concatenate([p["isl"] for p in parts]); names, ids = np.unique(isl, return_inverse=True); c = lambda k: np.concatenate([p[k] for p in parts]).astype(np.float32)
    return dict(co=c("co"), tris=np.concatenate([p["tris"] + a for p, a in zip(parts, n)]).astype(np.int32), W=c("W"), part=np.repeat(np.arange(len(parts)), np.diff(n)).astype(np.int16), names=np.array([p["name"] for p in parts]), uv=c("uv"), isl=ids.astype(np.int16), islands=names, col=c("col"), **(dict(loc=c("loc")) if "loc" in parts[0] else {}))
def save(name, parts): j = join(parts); put(C + name + ".npz", **j); return j

if __name__ == "__main__":
    t0 = time.time(); w = [a for a in sys.argv[1:] if not a.startswith("--")] or ["all"]; o = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--")); res = float(o.get("res", HI)); say = lambda *a: print(*a, "%.1fs" % (time.time() - t0), flush=True)
    if "solid" in w or "all" in w: save_solid(); say("solid")
    if "boots" in w or "all" in w:
        j = save("boots", build("hi", res)); say("boots hi", len(j["co"]), "points", len(j["tris"]), "triangles"); k = save("boots_lo", build("lo")); say("boots lo", {str(n): int((k["part"][k["tris"][:, 0]] == i).sum()) for i, n in enumerate(k["names"])}, len(k["tris"]))
    if "laces" in w or "all" in w:
        j = save("laces", laces("hi", float(o.get("lres", .0009)))); say("laces hi", len(j["tris"]), "triangles"); k = save("laces_lo", laces("lo")); say("laces lo", len(k["tris"]), "triangles", len(k["names"]), "cords")
    if "socks" in w or "all" in w: j = socks(); say("socks", len(j["tris"]), "triangles")
