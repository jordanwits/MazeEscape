"""The trucker's head as finished parts: its place on the texture, pores, colour, dirt, the shadow of beard and hair, brows, lashes and eyes. face.py has to have run before.
Everything is placed by position on the unit-scale rest head, so nothing repeats and nothing breaks at a texture seam.
    python head_skin.py [resolution, 4096]        writes cache/final/head_skin.npz, head_eyes.npz, head_lashes.npz and ../textures/trucker/Head_Skin_*.png, Head_Eyes_*.png (HEAD_TEX, HEAD_OUT = other folders for trials)
For the hands: tone(p, red, pale), freckles(p), spots(p), pores(p, k), skin_net(p), org(p, ...), film(p), grain(p), soil(c, r, amount, soot, tex) take unit-scale points and know nothing about the head."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, cv2, scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
import face as FC, kit, sculpt as SC
from sculpt import ss
from body import HERE, lean, weights_for, tris_of
cv2.setNumThreads(2); TEX = os.environ.get("HEAD_TEX") or HERE + "/../textures/trucker"; OUT = os.environ.get("HEAD_OUT") or HERE + "/cache/final"
_ROT = np.linalg.qr(np.array([[.61, .47, -.64], [-.33, .88, .34], [.72, -.02, .69]]))[0]          # the lattice of the noise is turned out of the body's axes, so no grid lines up with the skin
def noise3(p, seed=0): return SC.noise3(np.asarray(p, float) @ _ROT, seed)
def fbm(p, *a, **k): return SC.fbm(np.asarray(p, float) @ _ROT, *a, **k)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
mix = lambda a, b, t: a + (np.asarray(b) - a) * np.clip(t, 0, 1)[:, None]
lay = lambda d, a: d + (1 - d) * np.clip(a, 0, 1)          # one coat over another
def resample(P, n): l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, l[-1], n); return np.stack([np.interp(t, l, P[:, k]) for k in range(P.shape[1])], 1)
def curve(P, n=120): P = np.asarray(P, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return CubicSpline(l, P)(np.linspace(0, l[-1], n))
def G_(p, c, r, sym=True): return np.exp(-((np.c_[np.abs(p[:, 0]) if sym else p[:, 0], p[:, 1:]] - c) ** 2 / np.broadcast_to(np.asarray(r, float), 3) ** 2).sum(1))

# ---------------------------------------------------------------- bare skin, for head and hands alike
TONE, BLOOD, SALLOW = np.array([.480, .236, .148]), np.array([.450, .140, .092]), np.array([.560, .345, .240])          # ruddy and sun-worn; where blood shows through; what the sun never reached
ASKEW = np.array([[.7893, -.4423, .4260], [.5534, .8088, -.1984], [-.2568, .3917, .8835]])
def pores(p, k):
    """how deep in a pore each point lies, 0..1; k: how open the pores are here"""
    q = p + .00022 * np.c_[noise3(p * 1500, 81), noise3(p * 1500, 82), noise3(p * 1500, 83)]; a = kit.drops(q, .00100, .92, .00018, .00040, 1.6, .9, 84)[0]; b = kit.drops(q + .5, .00068, .80, .00013, .00025, 1.6, .9, 85)[0]; return np.clip(np.maximum(a * k, .55 * b * (.35 + .65 * k)), 0, 1)
def skin_net(p):
    """the fine net of lines all skin is crossed by, cells about half a millimetre wide, 0..1"""
    p = p @ ASKEW; p = p + .00016 * np.c_[noise3(p * 800, 411), noise3(p * 800, 412), noise3(p * 800, 413)]; return np.clip(.62 * (1 - np.abs(noise3(p * 1150, 14))) ** 5 + .55 * (1 - np.abs(noise3(p * 1950, 87))) ** 5, 0, 1)
def org(p, freq, seed, octaves=5, warp=1.1):
    """cloudy noise with ragged, drifting edges, for stains"""
    q = p * freq; return fbm(q + warp * np.stack([fbm(q * .7 + 9.1 * k, 3, seed + 3 * k) for k in range(3)], 1), octaves, seed + 11, .56)
def freckles(p, seed=51):
    """a few freckles and sun spots of all sizes, 0..1"""
    return kit.drops(p + .0004 * np.c_[noise3(p * 900, 74), noise3(p * 900, 75), noise3(p * 900, 76)], .0095, .55, .0003, .0013, 3.0, .85, seed)[0]
def spots(p, seed=0):
    """sun spots: flat brown patches of 2 to 6 mm with soft, uneven edges, few and far between, 0..1"""
    q = p + .0011 * np.c_[noise3(p * 420, 174), noise3(p * 420, 175), noise3(p * 420, 176)]; return kit.drops(q, .0190, .60, .0008, .0030, 2.2, .85, 53 + seed)[0]
def tone(p, red=0., pale=0., seed=0):
    """clean skin, linear rgb: base colour, blood and yellow in soft patches. red, pale: 0..1 per point"""
    n = len(p); b3, b4 = fbm(p * 62, 3, 31 + seed), fbm(p * 190, 2, 35 + seed); c = np.tile(TONE, (n, 1)); c = mix(c, BLOOD, np.clip(np.zeros(n) + red, 0, 1) * (1 + .5 * b3)); c = mix(c, SALLOW, np.zeros(n) + pale); c = c * (1 + .110 * b3 + .075 * b4 + .035 * noise3(p * 430, 91) + .030 * noise3(p * 950, 92))[:, None]
    c = c + np.array([.034, -.013, -.014]) * fbm(p * 105, 2, 33 + seed)[:, None] + np.array([.012, -.003, -.004]) * noise3(p * 330, 93)[:, None]; return mix(mix(c, (.150, .062, .034), .30 * freckles(p, 51 + seed)), (.230, .098, .052), .60 * spots(p, seed) * (1 - np.clip(np.zeros(n) + pale, 0, 1)))
GRIME = .80          # how much of the dirt below is really laid on, 1 = as filthy as the Drifter
FILM, GREY, SOOT = np.array([.070, .052, .037]), np.array([.092, .073, .055]), np.array([.034, .0268, .0210])
def grain(p): return .30 * noise3(p * 900, 206) + .45 * noise3(p * 1900, 207) + .45 * noise3(p * 3100, 208)
def film(p, seed=0):
    """how thick the thin coat of dust and fat lies, about 0..1: thick in one place, rubbed off in the next"""
    return ss((.34 + 1.00 * org(p, 25, 201 + seed, 4) + .60 * org(p, 82, 203 + seed, 4, .8) + .12 * fbm(p * 300, 3, 205 + seed)) / 1.0)
def soil(c, r, d, s, tex):
    """lays dirt on clean skin: d = coat of dust and fat, s = soot, both 0..1; tex: how much the skin holds back, -1..1. Dirt darkens and dulls before it covers, and thin soot takes the red out of the skin, or a smear looks like a bruise"""
    d, s = d * GRIME, s * GRIME * .85; d = np.clip(d + .26 * tex * np.clip(d * 1.7, 0, 1), 0, .92)[:, None]; s = np.clip(s + .24 * tex * np.clip(s * 1.7, 0, 1), 0, .92)[:, None]; dc = FILM + (GREY - FILM) * (.5 + .5 * np.clip(tex, -1, 1))[:, None]
    c = c * (1 - .38 * d * (1 - np.array([.55, .505, .47]))); c = c + (dc - c) * d * .80; c = c + ((c @ (.30, .59, .11))[:, None] * (1.36, .94, .62) - c) * np.clip(.9 * s, 0, .50); c = c * (1 - .22 * s); return c + (SOOT - c) * .86 * s, r + .10 * d[:, 0] + .13 * s[:, 0]

# ---------------------------------------------------------------- the head and the marks on it
UPPER = [(-.0284, -.1370, 1.5008), (-.0237, -.1438, 1.5031), (-.0180, -.1495, 1.5072), (-.0119, -.1527, 1.5101), (-.0070, -.1544, 1.5110), (-.0040, -.1549, 1.5104), (-.0014, -.1549, 1.5099), (.0012, -.1547, 1.5100), (.0039, -.1547, 1.5102), (.0106, -.1534, 1.5098), (.0181, -.1495, 1.5081), (.0244, -.1436, 1.5041), (.0297, -.1371, 1.5007)]          # traced on the Drifter and carried over by vertex number; all marks lie on the base head and move with the sculpt
LOWER = [(.0297, -.1371, 1.5006), (.0258, -.1418, 1.4969), (.0212, -.1474, 1.4942), (.0152, -.1526, 1.4921), (.0075, -.1552, 1.4909), (-.0007, -.1556, 1.4907), (-.0088, -.1549, 1.4913), (-.0170, -.1513, 1.4931), (-.0235, -.1443, 1.4960), (-.0285, -.1370, 1.5008)]
SLIT = [(-.0285, -.1370, 1.5008), (-.0236, -.1399, 1.5009), (-.0180, -.1442, 1.5019), (-.0123, -.1486, 1.5027), (-.0052, -.1496, 1.5024), (.0012, -.1501, 1.5024), (.0083, -.1493, 1.5027), (.0144, -.1456, 1.5022), (.0198, -.1432, 1.5014), (.0246, -.1403, 1.5005), (.0297, -.1371, 1.5007)]
BROW = dict(l=[(.0098, 1.5868), (.0183, 1.5892), (.0283, 1.5916), (.0382, 1.5924), (.0468, 1.5902), (.0540, 1.5852)], r=[(-.0112, 1.5866), (-.0193, 1.5890), (-.0286, 1.5908), (-.0383, 1.5914), (-.0458, 1.5892), (-.0528, 1.5846)])          # the middle line of the brows, x and z
BROW_W = ([0, .10, .35, .6, .82, 1], [.0032, .0048, .0052, .0046, .0034, .0016])
MOLES = [((.0480, 1.5450), .00095, .6), ((-.0350, 1.6120), .00075, .5), ((-.0555, 1.5560), .00070, .5), ((.0230, 1.4050), .00110, .6), ((-.0360, 1.3900), .00080, .6)]
LINE = [(0, -.128, 1.838), (.020, -.127, 1.840), (.040, -.121, 1.838), (.056, -.112, 1.828), (.067, -.103, 1.810), (.0735, -.095, 1.790), (.078, -.088, 1.765), (.079, -.084, 1.740), (.078, -.081, 1.715), (.078, -.077, 1.702), (.079, -.064, 1.702), (.081, -.0585, 1.720), (.082, -.053, 1.746), (.083, -.042, 1.756), (.083, -.028, 1.754), (.082, -.019, 1.740), (.079, -.0165, 1.715), (.076, -.015, 1.690), (.074, -.008, 1.660), (.072, .004, 1.635), (.060, .022, 1.612), (.040, .036, 1.602), (.020, .042, 1.600), (0, .044, 1.600)]          # his hairline in world metres, down into the sideburns, round the ear, to the nape
CAP = 1.6335          # the lower edge of the cap on his forehead
to_unit = lambda q: (np.asarray(q, float) - (0, 0, FC.joints.LIFT)) / FC.joints.SCALE
class Head:
    def __init__(self):
        d = np.load(HERE + "/cache/head_hi.npz"); self.co, self.t, self.idx = d["co"].astype(float), d["tris"], d["idx"]; b = np.load(HERE + "/cache/base_L3.npz"); self.base = b["co"][self.idx].astype(float); self.n = kit.vertex_normals(self.co, self.t); self.B = kit.BVH(self.co, self.t)
        num = np.full(len(b["co"]), -1); num[self.idx] = np.arange(len(self.idx)); T = tris_of(b); st = b["start"]; L = np.concatenate([np.stack([st, st + 1, st + 2], 1), np.stack([st, st + 2, st + 3], 1)]); assert (b["loops"][L] == T).all(); key = lambda t: t[:, 0].astype(np.int64) * 700000 ** 2 % (2 ** 61 - 1) + t[:, 1].astype(np.int64) * 700000 + t[:, 2]          # which corner of the base body's faces each triangle has, for its uv
        o = np.argsort(key(T)); self.uv0 = b["uv"].astype(float)[L[o[np.searchsorted(key(T)[o], key(self.idx[self.t]))]]]; self.path = {}
        e = np.load(HERE + "/cache/head_ball.npz"); self.eye = {k: e[k] for k in e.files}; nt = len(self.t); self.B2 = kit.BVH(np.concatenate([self.co, e["co"]]), np.concatenate([self.t, e["tris"] + len(self.co)])); self.nt = nt
        s = lambda P: self.stick(np.asarray(P, float)); self.lips = resample(np.concatenate([s(UPPER), s(LOWER)]), 900); self.slit = resample(s(SLIT), 400); self.brow = {k: curve(self.front(np.array(v)), 80) for k, v in BROW.items()}
        q = to_unit(LINE); q = np.concatenate([q, (q * (-1, 1, 1))[-2:0:-1]]); q = np.concatenate([q, q[:1]]); q = curve(q, 900)[:-1]; self.C = to_unit([0, -.045, 1.765]); q = q + .0016 * np.c_[noise3(q * 80, 5), noise3(q * 80, 6), noise3(q * 80, 7)]; self.hP = Plan(self.flat(q), (-3.3, -3.3), (3.3, 3.3), .003); self.lipP = Plan(self.lips[:, [0, 2]], (-.046, 1.470), (.046, 1.536), .00005); self.slitP = Plan(self.slit[:, [0, 2]], (-.046, 1.470), (.046, 1.536), .00005, False); self.lids()
        q = self.co.copy(); e = np.concatenate([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(q),) * 2); A.data[:] = 1; A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; o = []; k = 0
        for m in (8, 45, 220):
            for _ in range(m - k): q += .6 * (A @ q - q)
            k = m; o.append(((q - self.co) * self.n).sum(1) * 1e3)
        self.fold = np.stack(o, 1)          # how deep every point lies in a fold, millimetres, at three sizes: lines, creases, hollows
        self.ao = self.B2.ao(self.co, self.n, 64, .0003, .06)
    def on(self, p, *a): i, b, _ = self.B.closest(p); return [np.einsum("nk,nk...->n...", b, v[self.t[i]]) for v in a]
    def stick(self, p): i, b, _ = kit.BVH(self.base, self.t).closest(p); return np.einsum("nk,nkj->nj", b, self.co[self.t[i]])
    def front(self, q): f, b, _ = self.B.rays(np.c_[q[:, 0], np.full(len(q), -.3), q[:, 1]], np.tile([0, 1., 0], (len(q), 1))); return np.einsum("nk,nkj->nj", b, self.co[self.t[f]])          # x, z -> the point seen there from the front
    def flat(self, p): v = unit(p - self.C); s = .5 ** .5; a = np.arccos(np.clip(v @ (0, s, s), -1, 1)); q = np.stack([v[:, 0], v @ (0, s, -s)], 1); return q * (a / np.maximum(np.sin(a), 1e-9))[:, None]
    def hair(self, p):
        """how far inside the hairline, metres (minus: on bare skin)"""
        o = np.full(len(p), -.1); m = p[:, 2] > 1.43; o[m] = np.minimum(self.hP(self.flat(p[m])) * np.linalg.norm(p[m] - self.C, axis=1), p[m, 2] - 1.462 + .004 * noise3(p[m] * 70, 145)); return o
    def lids(self):
        """edges of the eyelids: where, seen from the front, skin gives way to the eyeball"""
        self.lid = {}
        for sd, i in ((1, "l"), (-1, "r")):
            X = np.linspace(-.0118, .0118, 60); Z = np.arange(-.0125, .0125, .00005); C = FC.EYE * (sd, 1, 1); o = np.stack(np.broadcast_arrays(C[0] + sd * X[:, None], -.30, C[2] + Z[None]), -1).reshape(-1, 3); f, _, u = self.B2.rays(o, np.tile([0, 1., 0], (len(o), 1))); eye = (f >= self.nt).reshape(len(X), -1); u = u.reshape(eye.shape); k = np.nonzero(eye.sum(1) > 4)[0]
            for nm, e in (("up_", len(Z) - 1 - eye[k, ::-1].argmax(1) + 2), ("low_", eye[k].argmax(1) - 2)): q = np.c_[C[0] + sd * X[k], -.30 + u[k, e], C[2] + Z[e]]; q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4; self.lid[nm + i] = resample(q, 300)
            m = np.abs(X[k]).argmin(); print("  lid edge above the centre of the pupil, %s: %.1f mm; below %.1f" % (i, 1095 * (self.lid["up_" + i][:, 2].max() - C[2]), 1095 * (C[2] - self.lid["low_" + i][:, 2].min())))
    def along(self, p, pts, reach):
        """places relative to a line over the skin, given by x and z seen from the front or as points: metres along it, metres to its side, 0..1 along it. Points further off than reach get 9 metres"""
        key = tuple(np.ravel(pts))
        if key not in self.path:
            q = np.asarray(pts, float); q = self.front(q) if q.shape[1] == 2 else q; q = self.on(curve(q, 80), self.co)[0]; q = gaussian_filter1d(resample(q, 300), 8, axis=0, mode="nearest"); d = unit(np.gradient(q, axis=0)); self.path[key] = (q, unit(np.cross(unit(self.on(q, self.n)[0]), d)), np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))], cKDTree(q))
        q, s, l, T = self.path[key]; u = np.full(len(p), 9.); v = np.full(len(p), 9.); t = np.zeros(len(p)); m = np.nonzero(((p > q.min(0) - reach) & (p < q.max(0) + reach)).all(1))[0]
        if len(m): d, i = T.query(p[m], workers=2); near = d < reach; w = ((p[m] - q[i]) * s[i]).sum(1); m, i, d, w = m[near], i[near], d[near], w[near]; u[m] = l[i]; v[m] = np.where(w < 0, -d, d); t[m] = l[i] / l[-1]
        return u, v, t
class Plan:
    """signed distance (+ inside) to an outline, or distance to a line, looked up in a fine grid"""
    def __init__(self, q, lo, hi, step, closed=True):
        self.lo, self.k = np.array(lo, float), 1 / step; w, h = (np.ceil((np.array(hi) - lo) / step).astype(int) + 1); px = [np.round((q - self.lo) * self.k * 16).astype(np.int32)]; line = np.full((h, w), 255, np.uint8); cv2.polylines(line, px, closed, 0, 1, cv2.LINE_8, 4); d = cv2.distanceTransform(line, cv2.DIST_L2, 5) * step
        if closed: m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, px, 1, cv2.LINE_8, 4); d = np.where(m > 0, d, -d)
        self.d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1)
    def __call__(self, q): x, y = ((q - self.lo) * self.k).T.astype(np.float32); o = np.empty(len(q), np.float32); [o.__setitem__(slice(i, i + 30000), cv2.remap(self.d, x[i:i + 30000, None], y[i:i + 30000, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]) for i in range(0, len(q), 30000)]; return o.astype(float)
H = None
theta = lambda p: np.degrees(np.arctan2(np.abs(p[:, 0]), -(p[:, 1] + .045)))          # how far round the side of the head, 0 = nose, 90 = ear
def lip_field(p):
    """signed distance to the edge of the red of the lips (+ inside), and distance to the slit between them, which fades towards the corners"""
    o = np.full(len(p), -.05); s = np.full(len(p), .05); m = (p[:, 1] < -.10) & (np.abs(p[:, 0]) < .045) & (np.abs(p[:, 2] - 1.503) < .030); q = p[m][:, [0, 2]]; o[m] = H.lipP(q); s[m] = H.slitP(q); c = ss((np.abs(q[:, 0]) - .0205) / .0095); s[m] = s[m] / (1 - .55 * c) + .0012 * c ** 2; return o, s
def lip_lines(p):
    """dry lips crease upright, a little fanned out, unevenly deep"""
    x = p[:, 0] * (1 - 9 * np.abs(p[:, 2] - 1.5030)); q = np.c_[x * 1100 + 1.5 * noise3(p * 240, 5), p[:, 1] * 50, p[:, 2] * 90]; a = (1 - np.abs(noise3(q, 18))) ** 4 * (.30 + .70 * ss((noise3(p * 330, 88) + .25) / .5)); q = np.c_[x * 430 + .9 * noise3(p * 200, 6), p[:, 1] * 30, p[:, 2] * 60]; return np.clip(.70 * a + .60 * (1 - np.abs(noise3(q, 19))) ** 9 * ss((noise3(p * 260, 92) + .15) / .4), 0, 1)
def lip_flakes(p): return ss((noise3(np.c_[p[:, 0] * 2100, p[:, 1] * 900, p[:, 2] * 1500], 38) - .16) / .22) * ss((noise3(p * 380, 39) - .02) / .28)          # tiny ragged scales of dead skin
def oily(p): return np.clip(np.maximum.reduce([1.15 * G_(p, (0, -.160, 1.542), (.024, .03, .022)), .90 * G_(p, (.036, -.124, 1.545), (.024, .04, .020)), .60 * G_(p, (0, -.145, 1.478), (.030, .03, .018)), .70 * G_(p, (0, -.140, 1.605), (.040, .04, .026)), .46 * ss((theta(p) - 24) / 14) * ss((p[:, 2] - 1.470) / .02)]) + .16, 0, 1)
def beard(p):
    """how thickly the beard grows, 0..1: from the line between the corner of the mouth and the middle of the ear down to the middle of the neck, upper lip and chin; a few strays above it on the cheek"""
    th = theta(p); z = p[:, 2]; hi = np.interp(th, [0, 9, 16, 24, 34, 48, 62, 71, 77, 92, 98], [1.5275, 1.5265, 1.5215, 1.5170, 1.5190, 1.5270, 1.5400, 1.5530, 1.5780, 1.6000, 1.54]) + .0050 * noise3(p * 34, 48) * ss((th - 20) / 8); lo = np.interp(th, [0, 25, 45, 65, 80, 98], [1.3930, 1.3970, 1.4080, 1.4280, 1.4540, 1.490]); w = .0085 * fbm(p * 75, 3, 5); d, _ = lip_field(p)
    b = ss((hi - z + .0020 + w) / (.0190 + .0060 * ss((th - 20) / 8))) * ss((z - lo + w) / .0200) * ss((np.interp(z, [1.455, 1.490, 1.525, 1.560], [92, 92, 86, 88]) + 900 * w - th) / 9) * ss((.0010 - d + .0007 * noise3(p * 900, 44)) / .0019) * (p[:, 1] < .01); o = b * (1 - .35 * ss((1.440 - z) / .03)) * (.86 + .14 * ss((fbm(p * 75, 2, 9) + .35) / .5))
    return np.maximum(o, .012 * ss((hi + .016 - z) / .012) * (z > lo) * (th < 80) * (th > 14) * (d < -.0004))
def greying(p):
    """share of grey hairs: most at the chin and beside the mouth, fewest at the sideburns"""
    return np.clip(.26 + .40 * G_(p, (0, -.145, 1.472), (.028, .04, .024)) + .30 * G_(p, (.034, -.128, 1.492), (.012, .03, .020)) + .10 * noise3(p * 60, 141), 0, .8)
class Spot:
    """everything the painting needs to know about a set of points on the head"""
    def __init__(s, p):
        s.p = p; s.th = theta(p); s.lip, s.slit = lip_field(p); s.L = ss((s.lip + .0008) / .0018); sd = np.where(p[:, 0] > 0, 1., -1.); E = p - FC.EYE * np.c_[sd, 1 + 0 * sd, 1 + 0 * sd]; s.ex, s.ey, s.ez = E[:, 0] * sd, E[:, 1], E[:, 2]; s.r = np.linalg.norm(E, axis=1); s.fr = ss((.007 - s.ey) / .010); s.hair = H.hair(p); s.C1, s.C2, s.C3, s.ao = H.on(p, *H.fold.T, H.ao)
        s.ear = ss((np.abs(p[:, 0]) - .0725) / .003) * ss((p[:, 1] + .0545) / .005) * ss((-.015 - p[:, 1]) / .006) * ss((p[:, 2] - 1.519) / .005) * ss((1.590 - p[:, 2]) / .005); s.beard = beard(p) * (1 - s.ear); s.du = np.full(len(p), 1.); s.dl = s.du.copy(); m = np.nonzero((s.r < .021) & (s.ey < .002))[0]
        if len(m): s.du[m], s.dl[m] = (cKDTree(np.concatenate([H.lid[k + "l"], H.lid[k + "r"]])).query(p[m], workers=2)[0] for k in ("up_", "low_"))
        s.po = pores(p, oily(p)) * (1 - s.L); s.net = skin_net(p); s.eye = np.exp(-(s.r / .0185) ** 4); s.x, s.y, s.z = p.T

def relief(s, mm):
    """height in metres on top of the sculpt; mm: size of a texel in metres"""
    p = s.p; f = lambda k, q: noise3(p * k, q); fine = .0002 / max(mm, .0002); out = (1 - s.L) * (1 - .75 * s.eye); h = -.000120 * s.po * out * fine - (.000022 + .000014 * ss((fbm(p * 60, 2, 86) + .2) / .5)) * s.net * (1 - s.L) * (1 - .4 * s.eye) * fine + .000010 * f(2300, 13) * (1 - s.L) * fine + .000034 * f(210, 15) * out + .000020 * f(480, 16) * out
    fore = ss((s.z - 1.598) / .008) * ss((58 - s.th) / 16) * ss((-s.hair) / .008); q = np.c_[s.x * 75 + 2 * noise3(p * 60, 3), s.y * 40, s.z * 420 + 2.6 * noise3(p * 55, 4)]; h -= .000048 * fore * (1 - np.abs(noise3(q, 17))) ** 4 * ss((fbm(p * 70, 2, 18) + .25) / .5)          # soft lines across the forehead
    side = np.exp(-((s.ex - .0215) / .0070) ** 2 - (s.ez / .0100) ** 2) * s.fr; q = np.c_[s.ex * 90, s.ey * 90, (s.ez - .30 * (s.ex - .014) * np.sign(s.ez)) * 640 + 1.6 * noise3(p * 150, 6)]; h -= .000070 * side * (1 - np.abs(noise3(q, 23))) ** 4 * ss((noise3(p * 160, 24) + .4) / .7)          # and beside the eyes
    under = np.exp(-((s.ex - .001) / .0140) ** 4 - ((s.ez + .0125) / .0050) ** 2) * s.fr; q = np.c_[s.ex * 160 + 1.2 * noise3(p * 200, 7), s.ey * 60, (s.ez - 3.0 * s.ex ** 2) * 900 + 1.4 * noise3(p * 210, 8)]; h -= .000030 * under * (1 - np.abs(noise3(q, 25))) ** 3
    r = lip_lines(p); h -= .000150 * s.L * r * ss(s.lip / .0016 + .4); h += (.000040 * lip_flakes(p) * ss(s.lip / .0016) * (1 - np.exp(-(s.slit / .0016) ** 2)) + .000022 * f(1300, 19)) * s.L; h -= .00012 * np.exp(-(s.slit / .0007) ** 2) * s.L
    nk = ss((1.462 - s.z) / .02) * ss((110 - s.th) / 20); q = np.c_[s.x * 60, s.y * 60, s.z * 260 + 2.2 * noise3(p * 45, 6)]; h -= .000070 * nk * (1 - np.abs(noise3(q, 21))) ** 5
    back = ss((s.th - 100) / 20) * ss((1.52 - s.z) / .03); a, b = noise3(p * 95 + .9 * np.c_[noise3(p * 60, 151), noise3(p * 60, 152), noise3(p * 60, 153)], 154), noise3(p * 150, 155); h -= .000110 * back * np.maximum((1 - np.abs(a)) ** 7, .6 * (1 - np.abs(b)) ** 7)          # the nape, cracked like old leather
    for (x, z), rr, a in MOLES: c = H.front(np.array([[x, z]]))[0]; h += .00022 * a * ss(1.25 - np.linalg.norm(p - c, axis=1) / rr / 1.2)
    return h

def rubbed(p, tilt, k, g, seed):
    """streaks a hand or a sleeve leaves going outwards over the skin, tilt degrees downwards, -1..1: k and g cells a metre along and across. The same on no two sides"""
    a = np.abs(np.arctan2(p[:, 0], -(p[:, 1] + .045))) * .09; z = p[:, 2] - 1.5; c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt)); u, v = a * c - z * s, a * s + z * c; w = noise3(p * 45, seed); x = p[:, 0] * 18
    return .60 * noise3(np.c_[u * k, v * g + .8 * w, x], seed + 1) + .36 * noise3(np.c_[u * k * 1.8, v * g * 2.6 + 1.8 * w, x + 3], seed + 2) + .22 * noise3(np.c_[u * k * 3, v * g * 6.5 + 3.5 * w, x + 7], seed + 3)
def smudge(p, tex, pts, w, seed, fade=(.20, .55)):
    """a smear of soot along the way a hand went: dense where it pressed, its edges and its end torn into streaks and into the grain of the skin"""
    u, v, t = H.along(p, pts, 2.2 * w); o = np.zeros(len(p)); m = np.nonzero(v < 8)[0]
    if not len(m): return o
    q, u, v, t, x = p[m], u[m], v[m], t[m], tex[m]; one = np.zeros(len(m)); wob = noise3(q * 50, seed); st = .52 * noise3(np.c_[u * 18, v * 230 + .8 * wob, one], seed + 1) + .36 * noise3(np.c_[u * 30, v * 560 + 1.6 * wob, one + 2], seed + 2) + .22 * noise3(np.c_[u * 52, v * 1300 + 3 * wob, one + 5], seed + 3); fine = fbm(q * 420, 3, seed + 4)
    r = np.abs(v + .22 * w * wob) / (w * (1 - .30 * t)); k = 1.14 - r + .42 * st + .26 * fine + .16 * x - 1.05 * ss((t + .10 * wob - (1 - fade[1])) / fade[1]) - .9 * ss((fade[0] - t) / fade[0]) * .6; o[m] = ss(k / 1.05) * np.clip(.80 + .30 * st * (.4 + .8 * t) + .24 * x + .34 * fine, 0, 1.15) * ss((t + .03) / .05) * ss((1.0 - t) / .06); return np.clip(o, 0, 1)
def wipe(p, tex, pts, w, seed):
    """a swipe with the back of a hand: how clean it has left the skin, 0..1, in streaks; and the dirt it has pushed to its edges and dropped at its end"""
    u, v, t = H.along(p, pts, 2.0 * w); o = np.zeros(len(p)); b = o.copy(); m = np.nonzero(v < 8)[0]
    if len(m):
        q, u, v, t, x = p[m], u[m], v[m], t[m], tex[m]; one = np.zeros(len(m)); wob = noise3(q * 50, seed); s = .55 * noise3(np.c_[u * 14, v * 210 + .8 * wob, one], seed + 1) + .40 * noise3(np.c_[u * 26, v * 560 + 1.6 * wob, one + 3], seed + 2); r = np.abs(v + .20 * w * wob) / w; on = ss((t + .04) / .12) * ss((1.02 - t + .30 * s) / .40)
        o[m] = ss((1.10 - r + .30 * s) / .55) * on * np.clip(.84 + .55 * s - .22 * x, 0, 1); b[m] = (np.exp(-((r - 1.12 - .25 * s) / .20) ** 2) * ss(t / .3) * ss((1 - t) / .1) + .8 * np.exp(-((t - .93 - .12 * s) / .07) ** 2) * ss((1.2 - r) / .5)) * np.clip(.60 + .8 * s + .25 * x, 0, 1)
    return o, b
def dirt(s, tex):
    """three days on the wrong road and thirty years under lorries, half of what the Drifter carries: road dust rubbed about by hands and sleeves, thick towards hair, ears, jaw and neck; sweat that carried it down from under the cap; dirt in every fold; a few smears of engine grease; a forehead and a cheek wiped with the back of a hand; the line where the collar rubs. Thinnest behind the sunglasses and round the mouth"""
    p = s.p; x, z = s.x, s.z; mouth = np.exp(-(np.maximum(-s.lip, 0) / .0060) ** 2); eye = np.exp(-((s.ex - .002) / .0240) ** 4 - ((s.ez + .005) / .0190) ** 4) * s.fr; clear = (1 - .66 * eye) * (1 - .55 * mouth) * (1 - .45 * G_(p, (0, -.155, 1.5210), (.020, .03, .0090))); nk = ss((1.476 - z) / .024); chest = ss((1.392 - z) / .050); up = ss((z - 1.588) / .018)
    broad = org(p, 24, 201, 4); mid = org(p, 84, 203, 4, .8); fine = fbm(p * 440, 3, 205); rub = rubbed(p, 38, 24, 125, 241) * (1 - up) * (1 - nk) + rubbed(p, 4, 20, 115, 251) * up + rubbed(p, -16, 22, 120, 261) * .55 * nk
    zone = .36 + .27 * ss((s.th - 32) / 34) * (1 - nk) + .15 * ss((1.550 - z) / .040) * (1 - nk) + .40 * nk * (1 - .62 * chest) + .32 * s.ear + .12 * ss((s.hair + .030) / .030); d = .10 + .14 * nk * (1 - .5 * chest); d = d + (.84 - d) * ss((zone + (.52 - .20 * nk) * broad + .62 * rub + (.26 - .12 * nk) * mid + .30 * fine - .10) / (.86 + .24 * nk))
    b = np.maximum(np.minimum(CAP - z, np.maximum(-s.hair, 0) + .004), 0); run = noise3(np.c_[x * 120, s.y * 60, b * 16 + z * 14], 271) * .6 + .4 * noise3(np.c_[x * 300, s.y * 150, b * 36 + z * 30], 272); fat = ss((1.18 - b / (.0050 + .0200 * ss((run + .30) / .9))) / 1.05) * (.60 + .25 * mid + .20 * fine) * (z > 1.55)          # sweat and fat run out from under the cap
    crease = np.clip(.30 * ss(s.C1 / .12) + .62 * np.clip(s.C2 / .70, 0, 1.1) + .16 * np.clip(s.C3 / 3.0, 0, 1) + s.ear * .45 * ss(s.C2 / .55), 0, 1) * (.55 + .45 * ss((fbm(p * 210, 3, 231) + .30) / .6)) * (1 - s.L) * (1 - .8 * np.exp(-(s.r / .0170) ** 6))
    side = np.zeros(len(p))
    for k in (1, -1): _, v, t = H.along(p, [(k * .0215, -.1450, 1.5400), (k * .0245, -.1425, 1.5430), (k * .0288, -.1375, 1.5340), (k * .0345, -.1315, 1.5200), (k * .0385, -.1270, 1.5070)], .012); side = np.maximum(side, np.exp(-(v / .0036) ** 2) * (1 - .75 * t) * ss((1 - t) / .3) * ss((t + .10) / .15))          # beside the nose and down the fold of the cheek
    q = np.c_[x * 30, s.y * 30, z * 210 + 2.4 * noise3(p * 40, 221)]; ring = nk * (1 - .70 * chest) * (.16 + .36 * ss((broad + .30) / .6) + .50 * ss((noise3(q, 222) + .25 * fine - .02) / .45)); d = lay(lay(lay(lay(d * clear, .60 * fat), .80 * crease), .58 * side * np.clip(.75 + .7 * mid + .3 * fine, 0, 1)), .60 * ring)
    v = z - (1.402 + .34 * (s.y + .02)); d = lay(d, np.exp(-(np.abs(v + .0030 * mid) / .0085) ** 1.6) * np.clip(.40 + .55 * ss((broad + .35) / .7) + .55 * mid + .25 * fine, 0, 1) * .60)          # the shirt collar
    fg = lambda *a, **k: smudge(p, tex, *a, **k); so = .66 * fg([(.0360, 1.5520), (.0450, 1.5470), (.0540, 1.5390), (.0615, 1.5270)], .0140, 611); so = lay(so, .56 * fg([(-.0560, 1.5960), (-.0440, 1.6060), (-.0300, 1.6110), (-.0140, 1.6120)], .0085, 601)); so = lay(so, .60 * fg([(.0600, -.0450, 1.4800), (.0560, -.0620, 1.4600), (.0450, -.0800, 1.4420), (.0300, -.0920, 1.4300)], .0120, 631)); so = lay(so, .34 * fg([(.0030, 1.5700), (.0060, 1.5580), (.0100, 1.5460)], .0070, 651)); so = lay(so, (.16 * fat + .24 * ring) * np.clip(.7 + .8 * mid, 0, 1)); so = lay(so, .36 * fg([(-.0620, -.0700, 1.5450), (-.0600, -.0860, 1.5380), (-.0540, -.1030, 1.5320)], .0090, 621))
    c1, b1 = wipe(p, tex, [(.0480, 1.6060), (.0280, 1.6160), (.0040, 1.6190), (-.0160, 1.6180)], .0090, 701); c2, b2 = wipe(p, tex, [(-.0300, 1.5530), (-.0400, 1.5480), (-.0510, 1.5380), (-.0600, 1.5250)], .0120, 711); clean = np.maximum(.92 * c1, c2); so = so * (1 - .80 * clean) * clear; d = lay(d * (1 - .74 * clean), .50 * np.maximum(b1, b2) * clear); s.clean = clean; return np.clip(d, 0, 1), np.clip(so, 0, 1)

SCALP = np.array([.066, .047, .035])
def scalp(s): return ss((s.hair + .0010 + .0030 * noise3(s.p * 150, 66) + .0016 * noise3(s.p * 520, 67)) / .0140)          # hair cropped by the cap: how densely it grows, 0..1
def colour(s, h):
    """linear base colour and roughness"""
    p = s.p; n = len(p); f = lambda k, q: noise3(p * k, q); b3 = fbm(p * 62, 3, 31); nose = G_(p, (0, -.166, 1.539), (.019, .02, .0150)); wing = G_(p, (.0190, -.148, 1.539), (.0075, .014, .0085)); cheek = G_(p, (.0460, -.120, 1.546), (.022, .038, .0150)); chin = G_(p, (0, -.145, 1.474), (.018, .02, .011)); low = ss((1.440 - s.z) / .03)
    band = ss((s.z - 1.6235 + .0030 * f(70, 161) + .0010 * f(300, 162)) / .0090) * ss((75 - s.th) / 15); shade = np.exp(-((s.ex - .003) / .0245) ** 4 - ((s.ez + .0035) / .0175) ** 4) * s.fr          # what the cap and the sunglasses have kept from the sun
    c = tone(p, np.clip(.72 * nose + .70 * wing + .52 * cheek * (1 + .5 * b3) + .50 * s.ear + .16 * chin + .30 * low * (1 + b3) + .22 * G_(p, (0, -.140, 1.600), (.040, .04, .012)), 0, 1) * (1 - .7 * band), np.clip(.80 * band + .42 * shade, 0, 1)); c = c * (1 - s.po[:, None] * np.array([.15, .22, .24])) * (1 - .06 * s.net[:, None])
    q = p + .0011 * np.c_[f(260, 301), f(260, 302), f(260, 303)]; v = lambda k, wd, sd: ss(1 - np.abs(noise3(q * k, sd)) / wd); veins = np.clip(v(360, .110, 304) * ss((f(150, 305) + .20) / .4) + .7 * v(760, .13, 306) * ss((f(210, 307) + .05) / .4), 0, 1); c = mix(c, (.300, .062, .048), .72 * veins * np.clip(1.0 * nose + 1.1 * wing + .85 * cheek, 0, 1))          # broken veins, soft
    # eyes: brown-violet shadows under them and at the inner corner, darker lids, raw rims, a moist edge
    low_ = s.ez + .0128 + .10 * (s.ex + .004); bag = np.exp(-((s.ex + .002) / .0155) ** 4) * np.exp(-(low_ / np.where(low_ > 0, .0062, .0076)) ** 2) * s.fr; inner = np.exp(-((s.ex + .0160) / .0050) ** 2 - ((s.ez + .0030) / .0080) ** 2) * s.fr; lidz = np.exp(-(s.ex / .0165) ** 4) * np.exp(-((s.ez - .0085) / .0052) ** 2) * s.fr; c = mix(c, (.270, .118, .096), .56 * bag * (.88 + .5 * b3) + .50 * inner); c = mix(c, (.370, .180, .130), .50 * lidz)
    dl = np.minimum(s.dl, s.du); rim = np.exp(-(dl / .00080) ** 2); car = np.exp(-((s.ex + .0131) / .0029) ** 2 - ((s.ez + .0028) / .0019) ** 2) * s.fr; c = mix(c, (.310, .112, .092), .46 * np.exp(-(dl / .0028) ** 2)); c = mix(c, (.350, .118, .098), .66 * rim); c = mix(c, (.060, .034, .024), .52 * np.exp(-((s.du - .00020) / .00055) ** 2) * ss((s.ex + .0100) / .0080)); c = mix(c, (.370, .140, .115), .75 * car)
    c = mix(c, (.120, .080, .055), .50 * brow_shade(p))
    gr = greying(p); under = np.array([.058, .038, .027]) + (np.array([.125, .104, .084]) - (.058, .038, .027)) * (.75 * gr)[:, None]; k = (.82 * s.beard * (1 + .22 * f(150, 143) + .22 * f(420, 144)))[:, None]; c = c + (under - c) * np.clip(k, 0, .85)          # the shadow of the beard on the skin
    # lips: their own colour, dull and dry, darkest where they meet
    ll = lip_lines(p); part = np.exp(-(s.slit / .0014) ** 2); lc = mix(np.tile([.330, .138, .108], (n, 1)), (.270, .098, .082), np.exp(-(s.slit / .0042) ** 2)); lc = lc * (1 + .16 * b3 + .10 * f(520, 37) - .42 * ll)[:, None]; lc = mix(lc, (.060, .022, .018), .85 * part); lc = mix(lc, (.500, .340, .270), .34 * lip_flakes(p) * (1 - part) * ss(s.lip / .0016)); La = .80 * ss((s.lip + .0016 + .0008 * f(420, 40)) / .0032); c = c * (1 - La[:, None]) + lc * La[:, None]
    for (x, z), rr, a in MOLES: q = H.front(np.array([[x, z]]))[0]; c = mix(c, (.085, .042, .027), a * ss((1.35 - np.linalg.norm(p - q, axis=1) / rr + .20 * f(1200, 60)) / .7))
    ro = .56 - .07 * G_(p, (0, -.135, 1.612), (.034, .04, .020)) - .05 * G_(p, (.046, -.120, 1.553), (.018, .03, .010)) + .03 * ss((s.th - 45) / 20) + .04 * low + .05 * s.L + .05 * s.po - .15 * oily(p) * ss((fbm(p * 48, 3, 63) + .45) / .6) * (1 - s.L) + .10 * s.beard + .04 * fbm(p * 140, 2, 61)
    ro = ro + .30 * G_(p, (.0100, -.146, 1.5270), (.0065, .012, .0060))          # the crease between nostril and lip stays dull: a lamp from behind made it shine like a drip
    # dirt, then the scalp under the hair
    g = grain(p); tex = np.clip(.95 * s.net + .9 * s.po + .42 * g - .25 * ss((h - .00001) / .00005) - .32, -1, 1); d, so = dirt(s, tex); keep = (1 - .8 * rim) * (1 - .8 * car) * (1 - .4 * s.L); c, ro = soil(c, ro, d * keep, so * keep, tex); ro = ro - .035 * s.clean; wet = np.maximum(ss((rim - .45) / .4), ss((car - .3) / .5)); ro = ro * (1 - wet) + .20 * wet
    c = c * (.66 + .34 * np.clip(s.ao * 1.15, 0, 1))[:, None]; c = mix(c, (.200, .082, .048), .34 * np.clip(s.C2 / .8, 0, 1) * (1 - s.L) * (1 - .6 * rim)); k = scalp(s) * (1 - s.ear); c = mix(c, SCALP * (1 + .10 * noise3(p * 300, 65))[:, None], .78 * k); return np.clip(c, .003, .9), np.clip(ro + .12 * k, .18, .95)

# ---------------------------------------------------------------- hairs
HAIRS = dict(dark=(.0300, .0195, .0130), mid=(.0740, .0480, .0310), grey=(.2300, .1980, .1600))
def grow(p, flow, length, r, steps=5, wild=.2, bend=.2, lift=0.):
    """strands along the skin from the roots p: (k, steps + 1, 3). lift: how far their tips stand off, metres"""
    k = len(p); w = r.normal(size=(k, 3)) * wild; turn = r.normal(size=k) * bend / steps; st = (length / steps)[:, None]; P = [p]; cur = p.copy(); N0 = unit(H.on(p, H.n)[0]); N = [N0]
    for s in range(steps): n = N[-1]; d = flow(cur) + w; d = unit(d - (d * n).sum(1, keepdims=True) * n); d = d + np.cross(n, d) * (turn * (s + .5))[:, None]; q = cur + d * st; cur, n = H.on(q, H.co, H.n); P.append(cur); N.append(unit(n))
    P, N = np.stack(P, 1), np.stack(N, 1); return P + N * (lift * np.linspace(0, 1, steps + 1) ** .7)[None, :, None] * r.uniform(.4, 1, k)[:, None, None]
def roots(dens, fn, seed, box=None):
    """random follicles, dens per square metre where fn is 1"""
    r = np.random.default_rng(seed); a = H.co[H.t]; m = a.mean(1); i = np.nonzero(box(m))[0]; a = a[i]; w = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2 * fn(m[i]); k = int(dens * w.sum()); j = r.choice(len(a), k, p=w / w.sum()); u = np.sqrt(r.random(k)); v = r.random(k); return np.einsum("nk,nkj->nj", np.c_[1 - u, u * (1 - v), u * v], a[j]), r
def brow_hairs(i):
    """bushy: long hairs that stand off the skin, some of them wild; upwards at the inner end, then outwards, at the tail outwards and down; the hairs of the upper edge lean down and those of the lower edge up, so they close towards the middle"""
    B = H.brow[i]; T = cKDTree(B); t = unit(np.gradient(B, axis=0)); u = np.linspace(0, 1, len(B)); hw = np.interp(u, *BROW_W); sd = 1 if i == "l" else -1
    dens = lambda p: (lambda d, j: np.maximum(ss((1.18 + .34 * noise3(p * 170, 89) + .18 * noise3(p * 520, 88) - d / hw[j]) / .80), .09 * ss((1.8 - d / hw[j]) / .4)) * np.interp(u[j], [0, .07, .22, .9, 1], [.35, .70, 1, .85, .4]))(*T.query(p))
    def flow(p): d, j = T.query(p); a = u[j]; above = (p[:, 2] - B[j][:, 2]) / .0036; return t[j] * (.35 + .95 * ss(a / .30))[:, None] + np.array([0, -.15, 1.]) * (1.05 * (1 - ss(a / .42)) + .10 - .46 * ss((a - .50) / .35) - .42 * np.clip(above, -1, 1) * ss((a - .08) / .25))[:, None] + .13 * np.stack([noise3(p * 260, 77), 0 * a, noise3(p * 260, 78)], -1)
    p, r = roots(230e4, dens, 3 + (sd < 0), lambda m: (np.abs(m - B.mean(0)) < (.036, .03, .018)).all(1) & (m[:, 0] * sd > 0)); d, j = T.query(p); L = np.interp(u[j], [0, .12, .35, .75, 1], [.0058, .0080, .0098, .0100, .0078]) * (1 - .30 * ss((d / hw[j] - .55) / .7)) * r.uniform(.55, 1.25, len(p)); return grow(p, flow, L, r, 5, .20, .45, .0024), r
def brow_shade(p):
    """the soft shadow the brows' hairs cast on the skin between them, 0..1"""
    o = np.zeros(len(p)); m = np.nonzero((np.abs(np.abs(p[:, 0]) - .032) < .031) & (np.abs(p[:, 2] - 1.589) < .017) & (p[:, 1] < -.10))[0]
    for B in H.brow.values(): d, j = cKDTree(B).query(p[m], workers=2); u = j / (len(B) - 1); o[m] = np.maximum(o[m], ss((1.35 + .3 * noise3(p[m] * 300, 87) - d / np.interp(u, *BROW_W)) / 1.1) * np.interp(u, [0, .10, .25, .85, 1], [.25, .7, 1, .8, .3]))
    return o
def flow_beard(p):
    """neighbours point the same way, and the way turns slowly from place to place: on the upper lip down and outwards, on chin and jaw down, on the cheeks down and a little forwards, on the throat sideways and up"""
    s = np.sign(p[:, 0]); th = theta(p); z = p[:, 2]; o = 0 * s; d = np.stack([s * .22 * ss(th / 25) - s * .30 * ss((th - 34) / 22), -.34 * ss((th - 34) / 26), -1 + o], -1); lip = ss((z - 1.508) / .004) * ss((29 - th) / 7) * ss((1.531 - z) / .006); nk = ss((1.440 - z) / .016)
    d = d + (np.stack([s * (.40 + 15 * np.abs(p[:, 0])), .15 + o, -1 + o], -1) - d) * lip[:, None]; d = unit(d) + (np.stack([s * .80, .32 + o, .22 + o], -1) - unit(d)) * nk[:, None]; return unit(d) + .30 * np.stack([noise3(p * 95, 71), noise3(p * 95, 72), noise3(p * 95, 73)], -1) + .16 * np.stack([noise3(p * 300, 74), noise3(p * 300, 75), noise3(p * 300, 76)], -1)
def stubble(long=True):
    """the beard's own short hairs and roots on the skin; the long beard is built elsewhere and stands on them"""
    ear = lambda m: 1 - ss((np.abs(m[:, 0]) - .0735) / .002) * ss((m[:, 1] + .053) / .003) * (m[:, 2] > 1.52); p, r = roots(62e4 if long else 90e4, lambda m: beard(m) * ear(m), 1 if long else 11, lambda m: (m[:, 2] < 1.60) & (m[:, 2] > 1.38) & (m[:, 1] < .01)); return grow(p, flow_beard, r.uniform(.0026, .0058, len(p)) if long else np.full(len(p), .0011), r, 4 if long else 2, .18, .45), r
def cropped():
    """short hair at the temples, sides and nape, combed down and back by the cap; its edge dissolves into single hairs"""
    fn = lambda m: (lambda d: ss((d + .0035 + .0030 * noise3(m * 160, 68)) / .0100))(H.hair(m)) * (1 - ss((np.abs(m[:, 0]) - .0725) / .003) * ss((m[:, 1] + .0545) / .004) * ss((-.015 - m[:, 1]) / .004) * ss((1.592 - m[:, 2]) / .004)); p, r = roots(95e4, fn, 21, lambda m: (m[:, 2] > 1.43) & (m[:, 2] < 1.665))
    def flow(q): th = theta(q); k = ss((th - 105) / 40); return np.stack([k * (.34 + .30 * noise3(q * 60, 47)), .30 + .15 * ss((th - 70) / 30), -1 + 0 * th], -1) + .22 * np.stack([noise3(q * 90, 71), noise3(q * 90, 72), noise3(q * 90, 73)], -1)
    return grow(p, flow, r.uniform(.0050, .0110, len(p)), r, 5, .16, .28), r
def lashes():
    """single curved hairs from the edges of the lids, short and natural, fanned out, longer towards the outer corner"""
    r = np.random.default_rng(9); out = []
    for sd, i in ((1, "l"), (-1, "r")):
        for nm, up, L, k in (("up_", 1, .0042, 66), ("up_", 1, .0027, 42), ("low_", -1, .0024, 36)):
            e = H.lid[nm + i]; at = (.05 + .93 * (np.arange(k) + .5 + r.uniform(-.42, .42, k)) / k) * (len(e) - 1); q = np.stack([np.interp(at, np.arange(len(e)), e[:, j]) for j in range(3)], 1); o = (q[:, 0] * sd - FC.EYE[0]) / .0125; q = q + np.c_[0 * o, np.full(k, -.00015), up * .00015 * np.ones(k)]          # o: -1 inner corner .. 1 outer
            f = sd * np.interp(o, [-1, -.3, .4, 1], [-.45, -.05, .42, .95]) + r.normal(0, .10, k); l = L * np.interp(o, [-1, -.5, .5, 1], [.50, .85, 1.10, .95]) * r.uniform(.70, 1.12, k); d0 = unit(np.c_[f * .8, -np.ones(k), up * (-.10 if up > 0 else .45) * np.ones(k)]); d1 = unit(np.c_[f, -.45 * np.ones(k), up * (1.05 + r.normal(0, .14, k))]); s = np.linspace(0, 1, 7); P = [q]          # forwards out of the lid, then curling away from the eye
            for a in (s[1:] + s[:-1]) / 2: P.append(P[-1] + unit(d0 * (1 - a) + d1 * a) * (l / 6)[:, None])
            out.append(np.stack(P, 1))
    return out
def tubes(P, rad, sides=3):
    """thin tapering tubes round the strands P (k, m, 3)"""
    k, m, _ = P.shape; d = unit(np.gradient(P, axis=1)); a = unit(np.cross(d, unit(np.array([.31, .22, .93])))); b = np.cross(d, a); w = rad * (1 - .75 * np.linspace(0, 1, m) ** 1.5); ph = np.arange(sides) * 2 * np.pi / sides; n = np.cos(ph)[None, None, :, None] * a[:, :, None] + np.sin(ph)[None, None, :, None] * b[:, :, None]; v = P[:, :, None] + n * (w[None, :] * np.ones((k, 1)))[:, :, None, None]
    i = np.arange(k * m * sides).reshape(k, m, sides); q0, q1, q2, q3 = i[:, :-1], np.roll(i, -1, 2)[:, :-1], np.roll(i, -1, 2)[:, 1:], i[:, 1:]; return v.reshape(-1, 3), n.reshape(-1, 3), np.concatenate([np.stack([q0, q1, q2], -1).reshape(-1, 3), np.stack([q0, q2, q3], -1).reshape(-1, 3)]).astype(np.int32)

# ---------------------------------------------------------------- the texture's plan
def islands():
    """the base body's own unwrap, its islands packed anew on one square: both halves of the head large, chest and back smaller, what nobody sees tiny. Returns uv per corner and island per triangle"""
    U = H.uv0; f = os.path.join(HERE, "cache", "head_atlas.npz"); q = np.round(U.reshape(-1, 2) * 20000).astype(np.int64); u, inv = np.unique(q[:, 0] * 200000 + q[:, 1], return_inverse=True); inv = inv.reshape(-1, 3); A = sp.csr_matrix((np.ones(2 * len(inv)), (np.r_[inv[:, 0], inv[:, 1]], np.r_[inv[:, 1], inv[:, 2]])), (len(u),) * 2); isl = sp.csgraph.connected_components(A, False)[1][inv[:, 0]]
    d = np.load(f) if os.path.exists(f) else {}
    if "of" in d and int(d["of"]) == len(U): M = d["M"]; return np.einsum("tij,tcj->tci", M[isl][:, :, :2], U) + M[isl][:, None, :, 2], isl
    n = isl.max() + 1; c = H.base[H.t].mean(1); R = 512; occ = np.zeros((R, R), np.float32); M = np.zeros((n, 2, 3)); info = []
    for i in range(n):
        m = isl == i; b = c[m].mean(0); lo, hi = U[m].reshape(-1, 2).min(0), U[m].reshape(-1, 2).max(0); s = 1. if m.sum() > 9e4 else (.72 if abs(b[0]) > .066 and b[2] > 1.50 else (.50 if b[1] < -.03 and b[2] < 1.42 else (.36 if b[2] < 1.44 else .10))); info.append((i, s, lo, hi, m)); print("  island", i, m.sum(), b.round(3), s)
    info.sort(key=lambda q: -q[1] ** 2 * np.prod(q[3] - q[2]))
    def pack(S):
        occ[:] = 0
        for i, s, lo, hi, m in info:
            best = None
            for rot in range(4):
                a = rot * np.pi / 2; Q = S * s * np.round(np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])); q = (U[m] - lo) @ Q.T; o = q.reshape(-1, 2).min(0); q = q - o; w, h = (np.ceil(q.reshape(-1, 2).max(0) * R) + 1).astype(int)
                if w > R - 4 or h > R - 4: continue
                t = np.zeros((h, w), np.uint8); cv2.fillPoly(t, [np.int32(v) for v in np.round(q * R * 16)], 1, shift=4) if len(q) < 3000 else [cv2.fillConvexPoly(t, np.int32(np.round(v * R * 16)), 1, shift=4) for v in q]; k = cv2.dilate(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT), np.ones((5, 5), np.uint8)).astype(np.float32); hit = fftconvolve(occ, k[::-1, ::-1], "valid") > .5; y, x = np.nonzero(~hit)
                if len(y): j = np.argmin(np.maximum(y + k.shape[0], x + k.shape[1]) * 1000 + y + x); v = max(y[j] + k.shape[0], x[j] + k.shape[1]); best = min(best, (v, rot, y[j], x[j]), key=lambda b: b[0]) if best else (v, rot, y[j], x[j]); K = k if best[1] == rot else K; F = (Q, (x[j] + 2, y[j] + 2), o) if best[1] == rot else F
            if best is None: return False
            _, _, y, x = best; occ[y:y + K.shape[0], x:x + K.shape[1]] += K; Q, at, o = F; M[i, :, :2] = Q; M[i, :, 2] = np.array(at) / R - o - Q @ lo
        return True
    S = .80
    while not pack(S): S *= .975
    print("  atlas: scale %.3f" % S); np.savez(f, M=M, of=len(U)); return islands()

def dpix(A, cov):
    """differences to the right and downwards that never reach across the edge of an island"""
    out = []; c = cov.reshape(cov.shape + (1,) * (A.ndim - 2))
    for ax in (1, 0):
        s0 = [slice(None)] * A.ndim; s1 = list(s0); s0[ax] = slice(0, -1); s1[ax] = slice(1, None); s0, s1 = tuple(s0), tuple(s1); m = (c[s1[:2]] & c[s0[:2]]).astype(np.float32); d = (A[s1] - A[s0]) * m; f = np.zeros_like(A); w = np.zeros(c.shape, np.float32); f[s0] = d; w[s0] = m; f[s1] += d; w[s1] += m; out.append(f / np.maximum(w, 1))
    return out
def spread(cov, *A):
    """values run outwards over the empty texels"""
    _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(cov); i = np.zeros(l.max() + 1, int); i[l[y, x]] = np.arange(len(y)); j = i[l]; return [a[y[j], x[j]] for a in A]
srgb = lambda c: np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
def save(name, col, nrm, met, occ, smooth): os.makedirs(TEX, exist_ok=True); w = lambda k, a: cv2.imwrite("%s/%s_%s.png" % (TEX, name, k), np.clip(a[..., ::-1] * 255 + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2]) if a.shape[-1] == 3 else cv2.imwrite("%s/%s_%s.png" % (TEX, name, k), np.clip(a[..., [2, 1, 0, 3]] * 255 + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2]); w("BaseColor", srgb(col)); w("Normal", nrm * .5 + .5); w("MOS", np.stack([met, occ, occ * 0, smooth], -1))
def tangents(co, t, uv, n):
    e1, e2 = co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]; d1, d2 = uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; g = np.sign(det); T = unit((e1 * d2[:, 1:] - e2 * d1[:, 1:]) * g[:, None]); o = np.zeros_like(co); sg = np.zeros(len(co))
    for k in range(3): sg[t[:, k]] = g; [np.add.at(o[:, a], t[:, k], T[:, a]) for a in range(3)]
    return unit(o - (o * n).sum(1, keepdims=True) * n), sg
def paint_hairs(tr, P, uv, r, R, mm, d=.00012, grey=.25):
    """draws strands into the see-through maps tr (dark, mid, grey; grey = share of grey ones, one number or one per strand); a hair is thinner than a texel, so one alone only tints it"""
    k, m, _ = P.shape; i, b, _ = H.B.closest(P.reshape(-1, 3)); q = np.einsum("nk,nkj->nj", b, uv[i]).reshape(k, m, 2); px = np.stack([q[..., 0] * R - .5, (1 - q[..., 1]) * R - .5], -1); jump = np.linalg.norm(np.diff(px, axis=1), axis=2) > R * .02; ok = ~jump.any(1); XY = np.round(px * 16).astype(np.int32); g = np.where(r.random(k) < grey, 2, r.random(k) < .40); w = float(np.clip(d / mm, .05, .95))
    for nm, sel in (("dark", 1), ("mid", 0), ("grey", 2)):
        j = np.nonzero((g == sel) & ok)[0]
        for q in range(6):
            for z, a in ((m, .40), (max(2, round(m * .7)), .35), (max(2, round(m * .4)), .35)): im = np.zeros((R, R), np.uint8); cv2.polylines(im, list(XY[j[q::6], :z]), False, 255, 1, cv2.LINE_AA, 4); tr[nm] *= 1 - im.astype(np.float32) * (w * a / 255)

def poses():
    import tailor, stance; return tailor.pose(), stance.pose()
def worn(x, n, W, lean_=True, up=None):
    """points and normals in the A-pose and in the standing pose; up: other points and normals for the standing pose"""
    A, S = poses(); y, m = up or (x, n); x, y = (lean(x, n, W), lean(y, m, W)) if lean_ else (x, y); return dict(co=A.skin(x, W).astype(np.float32), stand=S.skin(y, W).astype(np.float32), nrm=A.skin_vec(n, W).astype(np.float32), nrm_stand=S.skin_vec(m, W).astype(np.float32))
def gaze():
    """standing he carries his head a little forward, but looks straight ahead: how the eyeballs turn for that, and by how many degrees the lids follow them upwards"""
    S = poses()[1]; R = S.A[S.names.index("mixamorig:Head")]; v = unit(R.T @ (0, -1., 0)); el = np.arcsin(v[2]); az = np.arctan2(v[0], -v[1]); from posing import rot; return rot((0, 0, 1), np.degrees(az)) @ rot((1, 0, 0), -np.degrees(el)), np.degrees(el)
def lifted():
    """the head with its lids raised after the gaze"""
    c = SC.Clay(H.co, H.t); a = gaze()[1]; c.lid(FC.EYE, .90 * a, True); c.lid(FC.EYE, .45 * a, False); c.recalc(); return c.co, c.n

def skin(R):
    t0 = time.time(); say = lambda *a: print("  %5.1fs" % (time.time() - t0), *a, flush=True); uv, isl = islands(); t = H.t; k = t.astype(np.int64) * (isl.max() + 1) + isl[:, None]; u, first, inv = np.unique(k.ravel(), return_index=True, return_inverse=True); T = inv.reshape(-1, 3).astype(np.int32); own = t.ravel()[first]; vu = uv.reshape(-1, 2)[first]          # points are split where the unwrap is cut
    W = weights_for(H.base); np.savez(OUT + "/head_skin.npz", tris=T, uv=vu.astype(np.float32), kind="skin", tex="Head_Skin", **{a: b[own] for a, b in worn(H.co, H.n, W, True, lifted()).items()}); say("mesh", len(own), "points", len(T), "triangles")
    x, n = H.co[own], H.n[own]; Tn, sg = tangents(x, T, vu, n); img, tid = kit.raster(vu[T], np.concatenate([x, n, Tn, sg[:, None]], 1)[T], R, R); cov = tid >= 0; P, N, Tx = img[..., :3], unit(img[..., 3:6]), img[..., 6:9]; sg = np.sign(img[..., 9]); a3 = np.linalg.norm(np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]), axis=1); a2 = np.abs(np.linalg.det(np.stack([vu[T[:, 1]] - vu[T[:, 0]], vu[T[:, 2]] - vu[T[:, 0]]], 1))); big = np.bincount(isl).argmax(); mm = np.sqrt(np.median(a3[isl == big] / a2[isl == big])) / R; say("raster, %.0f %% used, %.3f mm a texel" % (100 * cov.mean(), mm * 1e3))
    p = P[cov].astype(float); h = np.empty(len(p)); c = np.empty((len(p), 3)); ro = np.empty(len(p)); ao = np.empty(len(p))
    deep = (H.hair(p) > .016) & (p[:, 2] > 1.67); h[deep] = 0; c[deep] = SCALP * (1 + .10 * noise3(p[deep] * 300, 65))[:, None]; ro[deep] = .68; ao[deep] = 1          # under the cap nobody sees the scalp
    for j in np.array_split(np.nonzero(~deep)[0], max(1, (~deep).sum() // 1000000)): s = Spot(p[j]); h[j] = relief(s, mm); c[j], ro[j] = colour(s, h[j]); ao[j] = s.ao
    say("painted"); tr = {k: np.ones((R, R), np.float32) for k in HAIRS}; strands = []
    for long in (False, True): q, r = stubble(long); paint_hairs(tr, q, uv, r, R, mm, .00011 if long else .00014, greying(q[:, 0]))
    q, r = cropped(); paint_hairs(tr, q, uv, r, R, mm, .00012, .20)
    for i in "lr": q, r = brow_hairs(i); strands.append(q); paint_hairs(tr, q, uv, r, R, mm, .00010, .45)
    C = np.zeros((R, R, 3), np.float32); C[cov] = c; w = 1
    for k in ("grey", "mid", "dark"): C = C * tr[k][..., None] + np.array(HAIRS[k], np.float32) * (1 - tr[k][..., None]); w = w * tr[k]
    hidden = 1 - w
    hh = np.zeros((R, R), np.float32); hh[cov] = h; hh += .00005 * hidden; Px, Py = dpix(P, cov); hx, hy = dpix(hh, cov); a, b = np.cross(Py, N), np.cross(N, Px); det = (Px * a).sum(-1); det = np.where(np.abs(det) < 1e-14, 1e-14, det); g = (hx[..., None] * a + hy[..., None] * b) / det[..., None]; l = np.linalg.norm(g, axis=-1, keepdims=True); Nw = unit(N - g * np.minimum(1, 1.2 / np.maximum(l, 1e-9))); Tx = unit(Tx - (Tx * N).sum(-1, keepdims=True) * N); Bt = np.cross(N, Tx) * sg[..., None]; ts = np.stack([(Nw * Tx).sum(-1), (Nw * Bt).sum(-1), (Nw * N).sum(-1)], -1).astype(np.float32)
    Ro = np.zeros((R, R), np.float32); Ro[cov] = ro; Ro = Ro + (.55 - Ro) * .5 * hidden; Ao = np.zeros((R, R), np.float32); Ao[cov] = ao; C, ts, Ro, Ao = spread(cov, C, ts, Ro, Ao); save("Head_Skin", C, ts, 0 * Ro, Ao, 1 - Ro); say("saved"); return strands

def hair_part(strands):
    V, Nn, T, C, D, o = [], [], [], [], [], 0; move = lifted()[0] - H.co; r = np.random.default_rng(4)
    for P, rad, share in [(q[r.random(len(q)) < .60], .000052, None) for q in strands] + [(q, .000055, 1.) for q in lashes()]: v, n, t = tubes(P, rad); g = np.repeat(np.where(r.random(len(P)) < .45, 2, r.random(len(P)) < .5) if share is None else np.zeros(len(P), int), P.shape[1] * 3); V.append(v); Nn.append(n); T.append(t + o); D.append(np.repeat(H.on(P[:, 0], move)[0], P.shape[1] * 3, 0)); C.append(np.array([HAIRS[a] for a in ("dark", "mid", "grey")])[g]); o += len(v)
    V, Nn = np.concatenate(V), np.concatenate(Nn); W = np.zeros((len(V), len(FC.joints.bones()))); W[:, [b[0] for b in FC.joints.bones()].index("mixamorig:Head")] = 1; np.savez(OUT + "/head_lashes.npz", tris=np.concatenate(T), col=np.concatenate(C).astype(np.float32), kind="hair", rough=.7, **worn(V, Nn, W, False, (V + np.concatenate(D), Nn))); print("  %d points of hair" % o)

# ---------------------------------------------------------------- eyes
def eye_paint(an, az, sd):
    """colour and roughness of an eyeball; an: angle from the pole, az: round it. Faded blue-grey iris with a warmer ring round the pupil, tired yellowish whites with red corners and thin crooked veins; the lids' shadow lies on it"""
    d = np.degrees(an); seed = int(sd < 0) * 100; X = .0121 * np.sin(an) * np.cos(az) * sd; Z = .0121 * np.sin(an) * np.sin(az); i = "lr"[sd < 0]; C = FC.EYE * (sd, 1, 1); gap = []
    for nm in ("up_", "low_"): q = (H.lid[nm + i] - C)[:, [0, 2]] * (sd, 1); q = q[np.argsort(q[:, 0])]; q = np.r_[[(-.0140, -.0030)], q, [(.0140, -.0018)]]; gap.append(np.interp(X, q[:, 0], q[:, 1]))
    up, low = gap[0] - Z, Z - gap[1]; w = np.c_[X, Z, .4 * an * .0121]; n = noise3(w * 420, 5 + seed); side = np.abs(X) / .0121; rag = noise3(w * 300, 35 + seed)
    c = np.tile([.395, .335, .262], (len(X), 1)) * (1 + .07 * n + .04 * noise3(w * 1500, 6 + seed))[:, None]; c = mix(c, (.330, .150, .110), .62 * np.clip(ss((side - .42 + .09 * rag) / .56) + .50 * ss((.0016 - low) / .0016), 0, 1)); b = Z + .0011 * noise3(w * 330, 15 + seed) + .0005 * noise3(w * 1100, 16 + seed); v = lambda f, k, wd: ss(1 - np.abs(noise3(np.c_[b * f, X * f * .09, 0 * X + k], 23 + seed)) / wd); veins = (v(520, 0, .080) * ss((noise3(w * 260, 25 + seed) + .30) / .3) + .7 * v(1150, 3, .13) * ss((noise3(w * 420, 26 + seed) + .12) / .3)) * ss((side - .46) / .30); c = mix(c, (.240, .045, .032), .62 * np.clip(veins, 0, 1))
    f = noise3(np.c_[np.cos(az) * 26, np.sin(az) * 26, d * .05], 8 + seed); f2 = noise3(np.c_[np.cos(az) * 60, np.sin(az) * 60, d * .10], 9 + seed); m = noise3(np.c_[np.cos(az) * 9, np.sin(az) * 9, d * .12], 5 + seed); iris = np.array([.0580, .0760, .0830]) * (1 + .50 * f + .30 * f2 + .25 * m)[:, None]; iris = iris + np.array([.040, .026, .010]) * (ss((21 - d) / 7) * (.7 + .5 * m))[:, None]; iris = iris * (1 - .80 * ss((d - 24.0) / 4.0))[:, None]; iris = iris * (1 - .985 * ss((12.6 - d) / 1.8))[:, None]
    k = ss((d - 27.4) / 2.2)[:, None]; c = iris * (1 - k) + c * k; dark = np.clip(.62 * np.exp(-(np.maximum(up, 0) / .0028) ** 1.3) + .28 * np.exp(-(np.maximum(low, 0) / .0007) ** 1.5) + .30 * ss((side - .76) / .24), 0, .8); c = c * (1 - dark)[:, None]; ro = .07 + (.30 + .04 * n) * ss((d - 25) / 3); return np.clip(c, .0015, .9), ro
def eye_part(R=1024):
    """each eyeball seen along its axis on one half of a 2:1 map, 100 degrees from the pole at the rim"""
    e = H.eye; sd = e["sd"]; keep = (np.degrees(e["an"])[e["tris"]] < 100).all(1); t = e["tris"][keep]; i, inv = np.unique(t, return_inverse=True); t = inv.reshape(-1, 3).astype(np.int32); x, an, az, sd = e["co"][i], e["an"][i], e["az"][i], sd[i]; q = .49 * np.degrees(an) / 100; uv = np.c_[(.5 + q * np.cos(az)) / 2 + .5 * (sd < 0), .5 + q * np.sin(az)]; n = kit.vertex_normals(e["co"], e["tris"])[i]; C, Ro = np.zeros((R, 2 * R, 3), np.float32), np.zeros((R, 2 * R), np.float32); Y, X = np.mgrid[0:R, 0:R]; a, b = (X + .5) / R - .5, .5 - (Y + .5) / R; r = np.hypot(a, b).ravel() / .49 * 100; ph = np.arctan2(b, a).ravel()
    for k, s in enumerate((1, -1)): c, ro = eye_paint(np.radians(np.minimum(r, 100)), ph, s); C[:, k * R:(k + 1) * R] = c.reshape(R, R, 3); Ro[:, k * R:(k + 1) * R] = ro.reshape(R, R)
    M = gaze()[0]; nm = np.zeros_like(C); nm[..., 2] = 1; save("Head_Eyes", C, nm, 0 * Ro, 0 * Ro + 1, 1 - Ro); W = np.zeros((len(x), len(FC.joints.bones()))); W[:, [b[0] for b in FC.joints.bones()].index("mixamorig:Head")] = 1; np.savez(OUT + "/head_eyes.npz", tris=t, uv=uv.astype(np.float32), kind="eye", tex="Head_Eyes", **worn(x, n, W, False, ((x - FC.EYE * np.c_[sd, sd * 0 + 1, sd * 0 + 1]) @ M.T + FC.EYE * np.c_[sd, sd * 0 + 1, sd * 0 + 1], n @ M.T))); print("  eyes turned up by %.1f degrees when he stands" % gaze()[1])

if __name__ == "__main__":
    H = Head(); hair_part(skin(int(sys.argv[1]) if len(sys.argv) > 1 else 4096)); eye_part()
