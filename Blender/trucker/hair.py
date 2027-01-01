"""The trucker's beard, moustache and the hair his cap leaves free.
Everything hangs on guide surfaces: a grid whose columns are the way the hair grows (root to tip) and whose rows run round the head. The beard is one such surface from the sideburns over cheeks and jaw to the ragged
tips below the chin, the moustache two (one to each side), the hair one from temple to temple round the back plus the two sideburns. In the lower half the hair gathers in locks of uneven length: the surfaces have a ridge for each,
the painted strands and the cards run together to the same ridges. On each surface lie a closed under-layer (own map, every strand painted, dark ground between them) and cards in layers, each a bundle from the strand sheet that follows
the surface at a height of its own; short thin cards grow out of the skin along the edge of the beard. Three sorts of card, brown, mixed and grey, are dealt out by place: greyest at the chin and beside the mouth.
Nothing bridges the mouth: moustache cards end above the slit or outside its corners, beard cards start below the lower lip or outside them. "jaw" (0..1 per point) says how much a point goes with the lower jaw. All of it is rigid on the head bone.
python hair.py [tex] [geo]   (both if none is named; HAIR_OUT / HAIR_TEX = other folders for trials, HAIR_HEAD=base for the bare base head)
Reads cache/head_hi.npz once cache/face_done.txt is there, else cache/base_L2.npz. Writes cache/final/hair_beard.npz, hair_under.npz, hair_head.npz and ../textures/trucker/Hair_Cards_*.png, Hair_Under_*.png"""
import sys, os
import numpy as np, scipy.sparse as sp, cv2
from scipy.sparse.linalg import splu
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline, PchipInterpolator
from body import HERE, IX, a_pose, tris_of, kit
from sculpt import ss, noise3
from tailor import spline
cv2.setNumThreads(2)
OUT = os.environ.get("HAIR_OUT") or HERE + "/cache/final"; TEX = os.environ.get("HAIR_TEX") or HERE + "/../textures/trucker"; RNG = np.random.default_rng; mm = .001
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); cat = np.concatenate
BROWN = np.array([(30, 21, 15), (80, 60, 44), (113, 88, 65)], float) / 255; GREY = np.array([(52, 47, 41), (134, 126, 114), (160, 152, 139)], float) / 255          # gaps and roots, the hair, its light ends
JAW, SKULL = -.060, -.045          # y of the upright axes round which beard and hair are measured; angles in degrees from straight ahead, + to his left
def rim(y): return 1.745 + (.06 - y) * .238          # the cap's lower edge

# ---------------------------------------------------------------- the head
def head():
    """the bare head and neck in the A-pose"""
    P = a_pose(); i = IX["Head"]; hi = os.path.exists(HERE + "/cache/face_done.txt") and os.environ.get("HAIR_HEAD") != "base"; d = np.load(HERE + ("/cache/head_hi.npz" if hi else "/cache/base_L2.npz")); X = d["co"].astype(float) @ P.A[i].T + P.t[i]; t = d["tris"] if hi else tris_of(d); t = t[X[t][:, :, 2].min(1) > 1.47]; u, inv = np.unique(t, return_inverse=True); print("head:", "sculpted" if hi else "base", len(u)); return X[u], inv.reshape(-1, 3).astype(np.int32)
class Head:
    def __init__(self):
        self.X, self.t = head(); self.B = kit.BVH(self.X, self.t); self.n = kit.vertex_normals(self.X, self.t); self.a = np.arange(-180, 181, 1.5); self.z = np.arange(1.50, 1.861, .0015)
        A, Z = np.meshgrid(self.a, self.z, indexing="ij"); self.jaw = self.table(JAW, A, Z, .19); self.jaw = gaussian_filter(self.jaw, (1.2, 1.8), mode="nearest"); r = self.table(SKULL, A, Z, .15)
        y = SKULL - np.cos(np.radians(A)) * r; ear = ((abs(abs(A) - 90) / 30) ** 2 + ((Z - 1.717) / .044) ** 2 < 1) & (y > -.079); self.skull = gaussian_filter(self.fill(r, ear), (1.5, 1.8), mode="nearest")          # the skull as if he had no ears
    def table(self, y0, A, Z, far): a = np.radians(A.ravel()); d = np.stack([np.sin(a), -np.cos(a), 0 * a], 1); o = np.stack([0 * a, 0 * a + y0, Z.ravel()], 1) + d * far; i, _, s = self.B.rays(o, -d); return np.where(i >= 0, far - np.where(i >= 0, s, 0), .02).reshape(A.shape)
    @staticmethod
    def fill(r, hole):
        n, m = r.shape; k = np.arange(n * m).reshape(n, m); e = cat([np.stack([k[:-1].ravel(), k[1:].ravel()], 1), np.stack([k[:, :-1].ravel(), k[:, 1:].ravel()], 1)]); W = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n * m, n * m)); W = W + W.T; L = sp.diags(np.asarray(W.sum(1)).ravel()) - W; w = np.where(hole.ravel(), 0., 1e3); return splu((L @ L + sp.diags(w)).tocsc()).solve(w * r.ravel()).reshape(n, m)
    def r(self, which, a, z): return map_coordinates(getattr(self, which), [(np.asarray(a, float) + 180) / 1.5, (np.asarray(z, float) - 1.50) / .0015], order=1, mode="nearest")
    def front(self, x, z):
        """y of the face there, seen from the front"""
        x, z = np.broadcast_arrays(np.asarray(x, float), z); o = np.stack([x.ravel(), 0 * x.ravel() - .4, z.ravel()], 1); return -.4 + self.B.rays(o, np.broadcast_to((0., 1, 0), o.shape))[2].reshape(x.shape)
    def off(self, p, gap, rounds=3, most=.02):
        """moves points out of the skin until they are gap away from it"""
        s = p.shape; p = p.reshape(-1, 3).copy(); gap = np.broadcast_to(gap, s[:-1]).ravel()
        for _ in range(rounds): i, b, d = self.B.closest(p); c = np.einsum("nk,nkb->nb", b, self.X[self.t[i]]); n = unit(np.einsum("nk,nkb->nb", b, self.n[self.t[i]])); e = ((p - c) * n).sum(1); p += n * np.clip(gap - e, 0, most)[:, None]
        return p.reshape(s)
def jaw_part(p):
    """how much the skin at a point goes with the lower jaw: none above the mouth and in front of the ear, all of it at the chin (his jaw joint is at y -.056, z 1.710)"""
    x, y, z = np.moveaxis(p, -1, 0); return ss((-.050 - y) / .075) ** .8 * ss((1.694 - z) / .050)

# ---------------------------------------------------------------- guide surfaces
class Locks:
    """where the hair gathers: middle, length and sideways lean of every lock, across = 0..1 from one side of the surface to the other"""
    def __init__(self, seed, n, lean=.5, uneven=.12, hold=.62, start=.38):
        r = RNG(seed); self.n = n; self.c = (np.arange(-1, n + 1) + .5 + r.uniform(-.30, .30, n + 2)) / n; self.L = 1 + r.normal(0, uneven, n + 2).clip(-1.8 * uneven, 1.8 * uneven); self.d = r.normal(0, lean, n + 2).clip(-1.5 * lean, 1.5 * lean) / n; self.hold, self.start, self.seed = hold, start, seed
    def of(self, u, v): w = u + .30 / self.n * noise3(np.stack([u * self.n * .45, v * 2.2, 0 * u], -1).reshape(-1, 3), self.seed).reshape(np.shape(u)); k = np.searchsorted((self.c[1:] + self.c[:-1]) / 2, w); return k, w
    def ridge(self, u, v): k, w = self.of(u, v); return 1 - np.clip((w - self.c[k]) * self.n * 1.7, -1, 1) ** 2
    def pull(self, u, v, k=None):
        """where hair that starts at u has got to at v: drawn towards the middle of its lock, which leans"""
        k = self.of(u, v)[0] if k is None else k; g = ss((v - self.start) / (1.02 - self.start)); return u + (self.c[k] - u) * self.hold * g + self.d[k] * np.maximum(v - .25, 0) ** 1.6
class Surf:
    """G (across, along, 3): along runs from 0 at the roots to 1 at the tips and on to END beyond them"""
    END = 1.30
    def __init__(self, G, locks, bump, grey, out, soft=(5, 5)):
        """bump(u, v, ridge) how far it bulges out, grey(u, v) 0..1, out = point the surface faces away from"""
        n, m = G.shape[:2]; self.n, self.m = n, m; u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, self.END, m), indexing="ij"); self.locks, self.grey = locks, grey; S = np.stack([gaussian_filter(G[..., k], soft, mode="nearest") for k in range(3)], -1); N = np.cross(np.gradient(S, axis=0), np.gradient(S, axis=1)); N = unit(N); self.sg = 1 if (N * (S - out)).sum() > 0 else -1; self.N = N * self.sg
        self.G = G + self.N * bump(u, v, locks.ridge(u, np.minimum(v, 1)) - .5)[..., None]; self.G = np.stack([gaussian_filter(self.G[..., k], (.9, 1.2), mode="nearest") for k in range(3)], -1); self.wide = np.linalg.norm(np.diff(self.G, axis=0), axis=2).sum(0); self.long = np.linalg.norm(np.diff(self.G[:, :int(m / self.END)], axis=1), axis=2).sum(1)
    def at(self, u, v, F=None): F = self.G if F is None else F; c = [np.asarray(u, float) * (self.n - 1), np.asarray(v, float) / self.END * (self.m - 1)]; return np.stack([map_coordinates(F[..., k], c, order=1, mode="nearest") for k in range(3)], -1)
    def pace(self, u, v): e = 1.5 / self.n; return np.linalg.norm(self.at(np.clip(u + e, 0, 1), v) - self.at(np.clip(u - e, 0, 1), v), axis=-1) / (np.clip(u + e, 0, 1) - np.clip(u - e, 0, 1))          # metres per unit across
def columns(ctrl, at, n, m):
    """ctrl (across, k, 3) points down each column at the heights `at` -> smooth grid; beyond the tip it runs on, straighter down"""
    a = np.linspace(0, 1, len(ctrl)); C = np.stack([gaussian_filter1d(ctrl[..., k], 1.2, axis=0, mode="nearest") for k in range(3)], -1); C = CubicSpline(a, C, axis=0)(np.linspace(0, 1, n)); v = np.linspace(0, Surf.END, m); S = PchipInterpolator(at, C, axis=1); G = S(np.minimum(v, 1)); T = (C[:, -1] - S(.90)) * (.6, .35, 1) / .10; return G + T[:, None] * np.maximum(v - 1, 0)[None, :, None]
def beard(H, n=241, m=105):
    """columns from -97 to 97 degrees; six points down each: edge on the skin, two on cheek or chin, the jaw, half way, the tip"""
    s = np.linspace(-97, 97, 98); q = abs(s); f = lambda *p: np.interp(q, *np.array(p, float).T); n1 = lambda k, sd: noise3(np.c_[s * k, 0 * s, 0 * s], sd); T = f((0, 1.6400), (5, 1.6395), (10, 1.6355), (17, 1.6365), (21, 1.6430), (24, 1.6510), (28, 1.6620), (34, 1.6680), (42, 1.6725), (52, 1.6800), (60, 1.6920), (66, 1.7100), (72, 1.7230), (80, 1.7210), (84, 1.7010), (90, 1.6770), (97, 1.6520)); T = T + .0024 * n1(.16, 5) * ss((q - 24) / 8)
    d = lambda a: np.stack([np.sin(np.radians(a)), -np.cos(np.radians(a))], -1); at = lambda a, r, z: np.c_[r[:, None] * d(a) + (0, JAW), z]; skin = lambda a, z, up: at(a, H.r("jaw", a, z) + up, z); g = lambda *p: np.sign(s) * f(*p)
    J = f((0, 1.606), (40, 1.607), (60, 1.614), (80, 1.632), (97, 1.636)); ja = g((0, 0), (40, 39), (60, 57), (75, 70), (90, 80), (97, 84)); r = f((0, .121), (20, .123), (40, .118), (60, .110), (75, .102), (90, .088), (97, .080)) * (1 + .030 * n1(.045, 6)); r = np.maximum(r, H.r("jaw", ja, J) + .0035 + .003 * f((0, 1), (84, 1), (97, 0))); jw = at(ja, r, J)          # the jaw: well in front of the skin, so the beard hides that his chin runs into his neck
    tip = np.c_[g((0, 0), (20, .027), (40, .055), (60, .077), (75, .086), (90, .084), (97, .080)), f((0, -.155), (20, -.156), (40, -.146), (60, -.124), (75, -.103), (90, -.086), (97, -.078)), f((0, 1.522), (20, 1.520), (40, 1.526), (60, 1.546), (75, 1.572), (90, 1.603), (97, 1.618)) + .005 * n1(.05, 7)]
    mid = .5 * (jw + tip) + np.c_[d(s * .85) * ((.0100 + .003 * n1(.05, 8)) * f((0, 1), (75, .8), (97, .2)))[:, None], 0 * s]; full = f((0, 1), (75, 1), (97, .4)); e = skin(s, T, 0 * s + .0002); a1, a2 = s + .22 * (ja - s), s + .60 * (ja - s); C = np.stack([e, skin(a1, T + .30 * (J - T), .0062 * full + .0008), skin(a2, T + .64 * (J - T), .0135 * full + .0012), jw, mid, tip], 1); G = columns(C, (0, .15, .32, .52, .77, 1), n, m)
    G[:, 0] = H.off(G[:, 0], .0002); G[:, 1:] = np.where((G[:, 1:, 2] > 1.560)[..., None], H.off(G[:, 1:], .0015 + .004 * ss(np.linspace(0, 1.3, m)[1:] / .4)), G[:, 1:]); G[:, 1:] = np.stack([gaussian_filter(G[:, 1:, k], (1.5, 1.5), mode="nearest") for k in range(3)], -1); S = lambda u: (u * 2 - 1) * 97
    def grey(u, v): a = abs(S(u)); return .15 + .44 * np.exp(-(a / 21) ** 2) * (.55 + .45 * ss((v - .1) / .5)) + .38 * np.exp(-((a - 27) / 8) ** 2) * np.exp(-(v / .42) ** 2) + .10 * ss((v - .5) / .5)
    L = Locks(41, 27, .55, .09, .44); i = np.argmin(abs(L.c - .5)); L.c[i - 1:i + 2] = (.470, .512, .549); L.L = np.clip(L.L, .93, 1.02); L.L[i - 1:i + 2] = (.98, .88, .97)          # the loose parting: one short lock in the middle between two longer ones
    return Surf(G, L, lambda u, v, k: (.35 + .65 * ss((1 - abs(2 * u - 1)) / .3)) * (.0068 * ss((v - .12) / .6) * k + .0045 * ss(v / .35) * noise3(np.stack([u * 9, v * 3.2, 0 * u], -1).reshape(-1, 3), 43).reshape(u.shape) + .0020 * ss(v / .3) * noise3(np.stack([u * 24, v * 7, 0 * u], -1).reshape(-1, 3), 44).reshape(u.shape)), grey, np.array([0, JAW, 1.62]))
def moustache(H, side, n=81, m=53):
    """from the groove under the nose (0) to beside the wing of the nose (1); it falls over the upper lip and sweeps down past the corner of the mouth"""
    a = np.linspace(0, 1, 34); f = lambda *p: PchipInterpolator(*np.array(p, float).T)(a); x0, z0 = f((0, -.0045), (.3, .0085), (.5, .0165), (.7, .0240), (.85, .0305), (1, .0365)), f((0, 1.6815), (.3, 1.6825), (.5, 1.6830), (.7, 1.6825), (.85, 1.6795), (1, 1.6750)); x1, z1 = f((0, -.0030), (.3, .0150), (.5, .0275), (.7, .0395), (.85, .0480), (1, .0545)), f((0, 1.6590), (.3, 1.6588), (.5, 1.6575), (.7, 1.6500), (.85, 1.6405), (1, 1.6330)); C = []
    for v, up in ((0, .0002), (.22, .0045), (.5, .0085), (.78, .0100), (1, .0092)): e = v ** 1.25; x = x0 + (x1 - x0) * e; z = z0 + (z1 - z0) * (.72 * v + .28 * v ** 2); y = H.front(x * side, z); y = gaussian_filter1d(y, 2.) if v else y; back = np.array([(q := H.front(x * side, z + k)) for k in (-.004, 0, .004)]).min(0); C.append(np.c_[x * side, (back if v else y) - up * (.75 + .25 * ss(a / .3)) - .0025 * ss((a - .6) / .4) * v, z])          # over the lips it lies on the outermost point nearby, not in the slit
    G = columns(np.stack(C, 1), (0, .22, .5, .78, 1), n, m); return Surf(G, Locks(51 + side, 7, .4, .07, .5), lambda u, v, k: .0030 * ss((v - .1) / .5) * k, lambda u, v: .22 + .42 * ss((u - .45) / .4), np.array([0, -.10, 1.66]), (4, 4))
def nape(H, n=241, m=79):
    """from the left temple round the back to the right one. Above the ears the hair runs back over them and down behind, at the back it ends just above the collars of shirt and vest (tops at z 1.675 and 1.66); flat under the cap, fuller below its edge, the ends flick out. At the back it reaches higher, for the opening over the cap's strap"""
    s = np.linspace(58, 302, 123); q = np.where(s > 180, 360 - s, s); sg = np.where(s > 180, -1, 1); f = lambda *p: PchipInterpolator(*np.array(p, float).T)(q); a = lambda q_: np.where(sg > 0, q_, -q_); top = lambda q_: rim(SKULL - .083 * np.cos(np.radians(q_))); w = noise3(np.c_[s * .05, 0 * s, 0 * s], 15); C = []; e = (180, 180)
    A = [q, f((58, 60), (68, 70), (90, 93), (110, 111), e), f((58, 72), (68, 80), (80, 88), (95, 101), (110, 113), (130, 131), e), f((58, 94), (68, 99), (80, 103), (95, 109), (110, 116), (130, 132), e), f((58, 108), (68, 109), (80, 110.5), (95, 113), (110, 118), (130, 133), e), f((58, 110), (68, 111), (80, 112.5), (95, 115), (110, 120), (130, 134), e)]
    Z = [top(q) + .020 + .058 * ss((q - 122) / 22), top(q) + .001 + .010 * ss((q - 122) / 22), f((58, 1.7670), (68, 1.7640), (80, 1.7600), (95, 1.7480), (110, 1.7290), (140, 1.7130), (180, 1.7070)), f((58, 1.7580), (68, 1.7520), (80, 1.7410), (95, 1.7160), (110, 1.7030), (140, 1.7000), (180, 1.6970)), f((58, 1.7230), (68, 1.7140), (80, 1.7020), (95, 1.6850), (110, 1.6830), (140, 1.6900), (180, 1.6885)), f((58, 1.6900), (68, 1.6800), (80, 1.6700), (95, 1.6650), (110, 1.6670), (140, 1.6800), (180, 1.6790)) + .006 * w]
    for k, up in enumerate((.0014, .0018, .0062, .0095, .0110, .0160)): h = up * (1 - (k in (2, 3)) * .55 * ss((97 - q) / 12)) * (1 + .22 * noise3(np.c_[s * .06, 0 * s + k * .6, 0 * s], 16)); g = np.radians(a(A[k])); r = H.r("skull", a(A[k]), Z[k]) + h; C.append(np.c_[np.sin(g) * r, SKULL - np.cos(g) * r, Z[k]])
    C = np.stack(C, 1); G = columns(C, (0, .16, .36, .58, .80, 1), n, m); return Surf(G, Locks(61, 23, .9, .17, .55, .20), lambda u, v, k: ss((v - .16) / .4) * (.0050 * k + .0030 * noise3(np.stack([u * 12, v * 2.5, 0 * u], -1).reshape(-1, 3), 63).reshape(u.shape)) * (.4 + .6 * ss((np.minimum(u, 1 - u) - .14) / .1)), lambda u, v: .17 + .22 * ss((abs(2 * u - 1) - .55) / .3), np.array([0, SKULL, 1.70]))
def sideburn(H, side, n=41, m=53):
    """in front of the ear, from under the cap down into the beard"""
    a = np.linspace(0, 1, 12); C = []
    for z, y0, y1, up in ((1.800, -.108, -.064, .0014), (1.780, -.105, -.065, .0018), (1.757, -.0990, -.0590, .0030), (1.735, -.0955, -.0605, .0036), (1.712, -.0960, -.0640, .0042), (1.690, -.099, -.0670, .0052)):
        y = y0 + (y1 - y0) * a; o = np.stack([0 * y + side * .16, y, 0 * y + z], 1); x = .16 - H.B.rays(o, np.broadcast_to((-side * 1., 0, 0), o.shape))[2]; C.append(np.c_[side * (gaussian_filter1d(x, 1.5) + up), y, 0 * y + z])
    return Surf(columns(np.stack(C, 1), (0, .18, .4, .6, .8, 1), n, m), Locks(71 + side, 5, .3, .08, .4), lambda u, v, k: .0012 * ss((v - .2) / .4) * k, lambda u, v: 0 * u + .34, np.array([0, SKULL, 1.75]), (3, 4))

# ---------------------------------------------------------------- strands on paper
def ramp(t, g): t = np.clip(t, 0, 1)[..., None] * 2; f = lambda S: np.where(t < 1, S[0] + (S[1] - S[0]) * t, S[1] + (S[2] - S[1]) * (t - 1)); g = np.clip(g, 0, 1)[..., None]; return (f(BROWN) * (1 - g) + f(GREY) * g).astype(np.float32)
class Paper:
    """an 8-bit sheet with the channels tone, height and how grey; a second one for how much is covered. One strand is drawn over the other"""
    def __init__(self, W, H): self.im = np.zeros((H, W, 3), np.uint8); self.a = np.zeros((H, W), np.uint8)
    def part(self, x, y, w, h): V = Paper(1, 1); V.im, V.a = self.im[y:y + h, x:x + w], self.a[y:y + h, x:x + w]; return V
    def strand(self, p, tone, high, grey, w, tip, root):
        """p (n,2) pixels. Towards tip and root (as fractions of the length) it thins out to one pixel"""
        q = np.round(p * 16).astype(np.int32)[:, None]; n = len(q); c = tuple(int(np.clip(v, 0, 1) * 255) for v in (tone, high, grey)); k = [(0, n, 1)] + ([(int(n * root), n - int(n * tip), w)] if w > 1 else [])
        for a, b, w_ in k:
            if b - a > 1: cv2.polylines(self.im, [q[a:b]], False, c, w_, cv2.LINE_AA, 4); cv2.polylines(self.a, [q[a:b]], False, 255, w_, cv2.LINE_AA, 4)
    def bleed(self):
        """carries the colours on beyond the strands, so no background shows along their edges in the distance"""
        a = self.a.astype(np.float32) / 255; c = self.im.astype(np.float32) / 255; g, w = c * a[..., None], a.copy(); out = np.zeros_like(c); have = np.zeros_like(a)
        for s in (1.2, 4, 16, 64):
            z = min(1, 4 / s); G, Wt = (cv2.GaussianBlur(cv2.resize(q, None, fx=z, fy=z, interpolation=cv2.INTER_AREA), (0, 0), s * z) for q in (g, w)); G, Wt = (cv2.resize(q, a.shape[::-1], interpolation=cv2.INTER_LINEAR) for q in (G, Wt)); m = np.clip(Wt * 12, 0, 1) * (1 - have); out += (G / np.maximum(Wt, 1e-4)[..., None]) * m[..., None]; have += m
        out += (1 - have)[..., None] * (.4, .3, .3); return c * a[..., None] + out * (1 - a[..., None]), a
def slopes(h, soft): h = cv2.GaussianBlur(h, (0, 0), soft); return cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8
def write(name, tone, high, grey, alpha, fine=2.2, broad=(8., 4.)):
    """height -> normal map (green up), gaps between strands -> occlusion. Hardly any smoothness, or lamps from behind turn the hair white"""
    gx, gy = slopes(high, .8); bx, by = slopes(high, broad[0]); nx, ny = -(gx * fine + bx * broad[1] * 2), (gy * fine + by * broad[1] * 2); l = np.hypot(nx, ny); k = np.tanh(l) / np.maximum(l, 1e-6); nx, ny = nx * k, ny * k; n = np.stack([nx, ny, np.sqrt(np.maximum(1 - nx * nx - ny * ny, .15))], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    low = np.clip((cv2.GaussianBlur(high, (0, 0), 7) - high) * 1.6 + (.42 - high) * .5, 0, 1); occ = 1 - .75 * low; c = ramp(tone * (1 - .40 * low), grey); u8 = lambda v: np.clip(v * 255 + .5, 0, 255).astype(np.uint8); os.makedirs(TEX, exist_ok=True)
    cv2.imwrite("%s/%s_BaseColor.png" % (TEX, name), np.dstack([u8(c[..., ::-1]), u8(alpha)])); cv2.imwrite("%s/%s_Normal.png" % (TEX, name), u8(n[..., ::-1] * .5 + .5)); s = .10 + .05 * high - .05 * low; cv2.imwrite("%s/%s_MOS.png" % (TEX, name), np.dstack([u8(s * 0), u8(occ), u8(s * 0), u8(s)]))
def greys(r, p, n):
    """how grey n strands are when a share p of them has turned"""
    return np.where(r.random(n) < p, r.uniform(.60, 1.05, n), np.clip(r.normal(.06, .08, n), 0, .3))

# ---------------------------------------------------------------- the sheet of cards
SHEET, W3 = 4096, 341
SLOT = {k + str(i): (x * W3, 0, W3, 2048) for x, (k, i) in enumerate([(k, i) for k in "DMSP" for i in range(3)])}; SLOT.update({"W%d" % i: (i * 256, 2048, 256, 2048) for i in range(6)}); SLOT.update({"F%d" % i: (1536 + i * 128, 2048, 128, 2048) for i in range(4)}); SLOT.update({"Q%d" % i: (2048 + i * 256, 2048, 256, 2048) for i in range(4)}); SLOT.update({"U%d" % i: (3072 + i * W3, 2048, W3, 1024) for i in range(3)}); SLOT.update({"H%d" % i: (3072 + (i % 3) * W3, 3072 + (i // 3) * 512, W3, 512) for i in range(6)})
SHARE = (.07, .40, .80)          # of the strands on a brown, a mixed and a grey card have turned
#          tufts, strands in each, how wide, where strands start, where they end, pixels, waves along the card, how far they swing
KINDS = dict(D=(10, 46, .30, (.0, .24), (.66, 1.), 2, (3.5, 6.5), .032), M=(6, 26, .28, (.0, .26), (.58, 1.), 2, (3.5, 7.0), .042), S=(5, 9, .28, (.0, .24), (.50, 1.), 2, (3.0, 7.0), .040), P=(7, 44, .28, (.0, .22), (.62, 1.), 2, (.5, 1.6), .022),
             W=(1, 34, .36, (.0, .10), (.55, 1.), 3, (2.0, 4.5), .036), F=(1, 2, .35, (.0, .05), (.8, 1.), 3, (1.5, 4.0), .080), Q=(1, 34, .34, (.0, .06), (.62, 1.), 3, (.5, 1.8), .040), U=(6, 20, .30, (.0, .22), (.62, 1.), 2, (.8, 2.0), .020), H=(8, 3, .34, (.0, .55), (.50, 1.), 2, (.5, 1.5), .020))
def sheet():
    """beard: D dense, M medium, S sparse, W wisps that run together at the tip, F stray hairs, U moustache, H short growth along the edge; straight, greasy hair of the head: P dense, Q wisps. Number modulo 3 = brown, mixed, grey"""
    r = RNG(21); H = Paper(SHEET, SHEET); t = np.linspace(0, 1, 90); G = np.zeros((SHEET, SHEET), np.float32)
    for name, (X0, Y0, w, h) in SLOT.items():
        k = name[0]; n, per, wide, st, en, px, (w0, w1), amp = KINDS[k]; V = H.part(X0, Y0, w, h); G[Y0:Y0 + h, X0:X0 + w] = np.linspace(0, 1, h)[:, None]; i = int(name[1:]); share = .10 if k == "P" else .16 if k == "Q" else SHARE[i % 3]
        for lay in range(2 if k in "DMPU" else 1):          # two passes of tufts, the upper ones thinner and lighter
            C = (r.permutation(n) + r.uniform(.1, .9, n)) / n * .74 + .13 if n > 1 else np.array([.5])
            for c in C:
                T = r.normal(0, .07) + .06 * lay - .08 * (k in "PQ"); hh = r.uniform(.35, .6) + .22 * lay; W = wide * r.uniform(.6, 1.35) * (1 if n == 1 else 1.6 / n ** .5); f = r.uniform(w0, w1) * 6.28; ph = r.uniform(0, 6.3); grow = np.interp(t, [0, .25, 1], [.3, 1, 1.25]); sway = grow * amp * (np.sin(t * f * (1 + .22 * np.sin(t * 5 + ph)) + ph) + .5 * np.sin(t * f * .43 + 2 * ph)) * (.65 + .35 * np.sin(t * 7 + 3 * ph)) + r.uniform(-.05, .05) * t ** 2 * (k not in "HU"); m = max(1, int(per * r.uniform(.65, 1.35) * (.5 if lay else 1))) if k != "F" else i % 3 + 1
                pull = np.interp(t, [0, .25, .7, 1], [.22, 1, .60, .08]) if k in "WQ" else np.ones(90) if k == "F" else 1 - .45 * ss((t - .3) / .7); o = np.clip(r.normal(0, .42, m), -1, 1); o = o[np.argsort(-abs(o) + r.uniform(0, .6, m))]; gr = greys(r, share, m)
                for u, g_ in zip(o, gr):
                    stray = r.random() < (.10 if k in "WQ" else .06); x = np.clip(c + W * u * pull ** (.35 if stray else 1) * (1.5 if stray else 1) + sway * (.7 + .6 * r.random()) + grow * amp * r.uniform(.15, .55) * np.sin(t * f * r.uniform(.7, 1.5) + ph + r.normal(0, .8)) * (1.8 if stray else 1), .015, .985)
                    a, b = st[0] + (st[1] - st[0]) * r.random() ** (.5 if k in "DMSP" else 1), r.uniform(*en); a += .10 * max(0, abs(c - .5) - .22) * (k in "DMHU"); g = np.linspace(a, b, 90); V.strand(np.stack([np.interp(g, t, x) * w, g * h], 1), .46 + T + r.normal(0, .11) - .14 * u * u + .10 * (k == "F"), hh * (1 - .5 * u * u) + r.normal(0, .09), g_, px if r.random() < .6 else px - 1, .25, .06)
    c, a = H.bleed(); write("Hair_Cards", c[..., 0] + (G - .45) * .14 - .10 * (1 - ss(G / .15)), c[..., 1], c[..., 2], a)
def rect(name, v0=0., v1=1., flip=False):
    """uv corners of a card: (u left, u right, v at the root, v at the tip)"""
    x, y, w, h = SLOT[name]; a, b = (x + 2) / SHEET, (x + w - 2) / SHEET; y0, y1 = y + 2 + (h - 4) * v0, y + 2 + (h - 4) * v1; return (b, a, 1 - y0 / SHEET, 1 - y1 / SHEET) if flip else (a, b, 1 - y0 / SHEET, 1 - y1 / SHEET)

# ---------------------------------------------------------------- under-layers
UNDER = dict(beard=(0, 0, 4096, 1900), nape=(0, 1920, 4096, 1420), mouth1=(0, 3360, 900, 720), mouth2=(920, 3360, 900, 720), side1=(1840, 3360, 640, 720), side2=(2500, 3360, 640, 720)); STOP = dict(beard=.80, nape=1., mouth1=1., mouth2=1., side1=1., side2=1.)          # places in the map; at STOP the outside of the beard ends and its underside begins
REACH = dict(beard=.86, nape=.88, mouth1=.88, mouth2=.88, side1=1., side2=1.)          # how far down the guide surface the under-layer goes; the cards go on from there
def under_paint(S):
    """every strand runs down its column and with it into its lock. The ground between them is dark and closed, only along the edges on the skin it frays out"""
    H = Paper(SHEET, SHEET); r = RNG(11); t = np.linspace(0, 1, 60); D = np.zeros((SHEET, SHEET), np.float32)
    for name, (x0, y0, w, h) in UNDER.items():
        s, L, V = S[name], S[name].locks, H.part(x0, y0, w, h); stop, reach = STOP[name], REACH[name]; wide, long = np.median(s.wide), np.median(s.long); U, T = np.meshgrid((np.arange(w // 4) + .5) / (w // 4), (np.arange(h // 4) + .5) / (h // 4)); q = np.stack([U * wide * 1e3, T * long * 1e3, 0 * U], -1).reshape(-1, 3); nz = (noise3(q * .45, 3) * .5 + noise3(q * .13, 4) * .5).reshape(U.shape)
        top = {"b": .085, "n": -1., "m": .16, "s": -1.}[name[0]]; e = np.minimum((T - top) * long, (np.minimum(U, 1 - U) - (.12 if name[0] == "s" else .010)) * wide if name[0] != "m" else 1.); e = np.minimum(e, ((.80 + .20 * L.ridge(U, T * reach) if name[0] == "n" else .98) + .04 * nz - T) * long) if name[0] in "ns" else e; g = (e + .0030 * nz > .0012) * 255; V.a[:] = cv2.resize(g.astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR); V.im[:] = (28, 0, 40)
        curl = name[0] == "b"; swing = {"b": .0013, "m": .0004}.get(name[0], .0007)
        for per, count, thin, hi, tones in ((34, 14, .0052, (.30, .55), .05), (22, 16, .0040, (.45, .75), .07), (7, 30, .0030, (.55, .85), .09), (1, 60, .001, (.7, 1.), .13)):
            for _ in range(int(count * wide / .030)):
                c = r.uniform(-.01, 1.01); v0 = r.uniform(0, .92) ** 1.6 if r.random() < .75 else r.uniform(0, .06); v1 = min(v0 + r.uniform(.35, .75), 1.02); v0 = max(v0, -.02) + (1.5 * top * r.random() ** .5 if top > 0 else 0); m = max(1, int(per * r.uniform(.6, 1.4))); o = np.clip(r.normal(0, .42, m), -1, 1); f, ph = r.uniform(3, 6) * 6.28 * (1 if curl else .3), r.uniform(0, 6.3); v = np.linspace(v0, v1, 60); lk = L.of(np.array([c]), np.array([min(v0 + .2, 1)]))[0][0]; mid = L.pull(np.full(60, c), v / stop * reach, lk); gr = greys(r, float(np.clip(s.grey(np.clip(c, 0, 1), (v0 + v1) / 2), 0, 1)), m); TT, hh = r.normal(0, tones), r.uniform(*hi); wv = swing * np.sin(v * f + ph)
                for j in range(m): x = mid + (o[j] * thin * r.uniform(.7, 1.2) * (1 - .5 * ss((v / stop - .5) / .5)) + wv + swing * .4 * np.sin(v * f * r.uniform(.7, 1.4) + r.uniform(0, 6.3))) / wide; k = 60 if r.random() < .7 else r.integers(30, 60); V.strand(np.stack([x * w, v * h], 1)[:k], .42 + TT + r.normal(0, .10) - .14 * o[j] ** 2, hh * (1 - .5 * o[j] ** 2) + r.normal(0, .08), gr[j], 2 if r.random() < .7 else 1, .15, .06)
        k = L.ridge(np.clip(U, 0, 1), np.clip(T / stop * reach, 0, 1)); d = 1 - .42 * ss((T - .2) / .4) * (1 - k) - .55 * ss((T - stop) / .04) * (stop < 1); d = d * (.70 + .30 * ss(T / .15)) if top > 0 else d * (.86 if name[0] == "n" else 1); D[y0:y0 + h, x0:x0 + w] = cv2.resize(d.astype(np.float32), (w, h))          # darker between the locks, on the underside and at the roots
    D[D == 0] = 1; c, a = H.bleed(); write("Hair_Under", c[..., 0] * D, c[..., 1], c[..., 2], a)
class Shapes:
    def __init__(self): self.co, self.n, self.uv, self.j, self.t, self.k = [], [], [], [], [], 0
    def grid(self, P, N, UV, J):
        """P, N (rows, columns, 3), UV (rows, columns, 2), J (rows, columns)"""
        r, c = P.shape[:2]; i = np.arange(r * c).reshape(r, c) + self.k; a, b, d, e = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; t = cat([np.stack([a, b, e], -1).reshape(-1, 3), np.stack([b, d, e], -1).reshape(-1, 3)]); p, n = P.reshape(-1, 3), N.reshape(-1, 3); f = t - self.k; f = (np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]) * n[f[:, 0]]).sum(); self.t.append(t if f > 0 else t[:, [0, 2, 1]]); [q.append(v) for q, v in ((self.co, p), (self.n, unit(n)), (self.uv, UV.reshape(-1, 2)), (self.j, np.ravel(J)))]; self.k += r * c
    def out(self): return dict(co=cat(self.co), nrm=cat(self.n), uv=cat(self.uv), jaw=cat(self.j).astype(np.float32), tris=cat(self.t).astype(np.int32))
def under(H, S, G):
    for name, nu, nv in (("beard", 57, 15), ("nape", 47, 10), ("mouth1", 12, 8), ("mouth2", 12, 8), ("side1", 5, 7), ("side2", 5, 7)):
        s = S[name]; x0, y0, w, h = UNDER[name]; stop, reach = STOP[name], REACH[name]; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv)); deep = {"b": .0048, "n": .0030, "m": .0024, "s": .0008}[name[0]]; N = s.at(u, v * reach, s.N); P = s.at(u, v * reach) - N * (deep * ss(v / .45))[..., None]; ty = v * stop; J = jaw_part(P) if name[0] == "b" else jaw_part(P) * .35 * ss((abs(P[..., 0]) - .034) / .014) if name[0] == "m" else jaw_part(P) * (name[0] == "s")
        if name[0] == "m": P[1:] = H.off(P[1:], .0012)
        if name[0] == "b":
            J = np.maximum.accumulate(J, 0); e = P[-1]; a = np.arctan2(e[:, 0], JAW - e[:, 1]); d = np.stack([np.sin(a), -np.cos(a), 0 * a], 1); z = np.maximum(np.interp(abs(np.degrees(a)), (0, 45, 70, 90), (1.572, 1.576, 1.592, 1.610)), e[:, 2] + .001); r_ = np.minimum(H.r("jaw", np.degrees(a), z) + .001, np.hypot(e[:, 0], e[:, 1] - JAW) - .001); nk = d * r_[:, None] + np.c_[0 * a, 0 * a + JAW, z]; k = np.clip(np.linalg.norm((e - nk)[:, :2], axis=1) / .05, 0, 1)[:, None]
            R = [e - d * .008 * k + np.c_[a * 0, a * 0, -.0025 * k], e - d * .020 * k + np.c_[a * 0, a * 0, .003 * k], .5 * e + .5 * nk + np.c_[a * 0, a * 0, .004 * k], nk]; M = [unit(d + (0, 0, -1.2)), unit(-.2 * d + (0, 0, -1)), unit(-.5 * d + (0, 0, -1)), unit(-.5 * d + (0, 0, -1))]; P = np.concatenate([P, np.stack(R)]); N = np.concatenate([N, np.stack(M)]); u = np.concatenate([u, u[:4]]); ty = np.concatenate([ty, np.repeat(np.linspace(stop, 1, 5)[1:, None], nu, 1)]); J = np.concatenate([J, np.stack([J[-1], J[-1], .9 * J[-1], .7 * J[-1]])])
        G.grid(P, N, np.stack([(x0 + 1 + u * (w - 2)) / SHEET, 1 - (y0 + 1 + ty * (h - 2)) / SHEET], -1), J)

# ---------------------------------------------------------------- cards
def lay(G, H, s, r, n, kind, wide, u, v0, long, high, lift=0., m=8, cols=2, stray=.010, follow=1., twist=.25, low=0., bow=.10, grey=0., end=None, jaw=None, gap=None, pick=None, taper=(.6, 1, .75), lean=.4, slant=0., wave=0.):
    """n cards on a guide surface: kind of card, width in metres, where they start (u, v0: ranges or arrays) and how long they are (fraction of the way), height above the surface and how much more towards the tip (lift).
    follow = how closely they run into the locks, stray = how far they wander to the side, end = where the tips may lie at most, as a share of the length of the lock"""
    rg = lambda q: r.uniform(*q, n) if np.size(q) == 2 else np.asarray(q); L = s.locks; U, V, Z, Hh = rg(u), rg(v0), rg(long), rg(high); order = np.argsort(-V)
    for j in order:
        k = L.of(np.array([np.clip(U[j], 0, 1)]), np.array([min(V[j] + .5 * Z[j], 1)]))[0][0]; b = V[j] + Z[j]; b = min(b, (end if end else 1.12) * L.L[k] * r.uniform(.93, 1.05));
        if b - V[j] < .10 and end != 9: continue
        t = np.linspace(0, 1, m); v = V[j] + (b - V[j]) * t; c = np.full(m, U[j]); c = c + follow * (L.pull(c, v, k) - c); W = wide * r.uniform(.7, 1.3); pc = float(np.median(s.pace(np.clip(c, .01, .99), np.minimum(v, 1.05)))); z = r.uniform(0, 99, 3); c = c + (stray * noise3(np.c_[t * 2.2, 0 * t, 0 * t] + z, 7) * (.2 + t) + slant * r.normal() * t + wave * np.sin(v * r.uniform(6, 11) + z[1]) * ss(t / .3)) / pc; f = np.interp(t, [0, .45, 1], taper); e = np.linspace(-1, 1, cols); Q = c[:, None] + e[None] * (W / 2 * f)[:, None] / pc; vv = np.repeat(v[:, None], cols, 1)
        if Q.min() < -.03 or Q.max() > 1.03: continue
        P, N = s.at(np.clip(Q, 0, 1), vv), s.at(np.clip(Q, 0, 1), vv, s.N); hgt = Hh[j] * ss(t / .22) * (1 + .35 * np.sin(t * r.uniform(3, 7) + r.uniform(0, 6.3))) + lift * r.uniform(-.25, 1.) * t ** 2; tw = twist * r.normal() * ss(t / .5) + .3 * twist * np.sin(t * 5 + z[0]); T = unit(np.gradient(P, axis=0)); A = np.cross(T, N); P = P + N * (hgt[:, None] + low - (e[None] ** 2) * (W * bow * f)[:, None] + e[None] * (W / 2 * f * np.sin(tw))[:, None])[..., None]; M = N + A * (e[None] * lean)[..., None]
        if gap is not None: P = H.off(P, gap * np.minimum(ss(t / .2) + .15, 1)[:, None] + (.0003 * (j % 4)))
        q = float(np.clip(s.grey(np.clip(U[j], 0, 1), V[j] + .5 * (b - V[j])), 0, 1)) + grey + r.normal(0, .12); g = int(np.digitize(q, (.24, .56))); sl = pick(r) if pick else {"W": g + 3 * r.integers(2), "H": g + 3 * r.integers(2), "F": r.integers(4), "Q": r.integers(4), "P": r.integers(3)}.get(kind, g); u0, u1, w0, w1 = rect(kind + str(sl), 0, 1, r.random() < .5); J = jaw(P) if jaw else np.zeros(P.shape[:2]); G.grid(P, M, np.stack([np.broadcast_to(u0 + (u1 - u0) * (e + 1) / 2, P.shape[:2]), np.broadcast_to((w0 + (w1 - w0) * t)[:, None], P.shape[:2])], -1), J)
def beard_cards(H, S, G):
    s, r = S["beard"], RNG(31); J = lambda P: np.maximum.accumulate(jaw_part(P), 0); on = lambda n, p=0.: (np.arange(n) + r.uniform(0, 1, n)) / n * (1 - 2 * p) + p
    lay(G, H, s, r, 78, "D", .020, on(78, .02), (.035, .14), (.50, .70), (.0004, .0020), 0, 7, 3, jaw=J, twist=.12, slant=.004); lay(G, H, s, r, 70, "D", .021, on(70, .02), (.25, .48), (.55, .75), (.0004, .0025), .003, 7, 3, jaw=J, twist=.16, slant=.005, end=1.06)          # closed below
    lay(G, H, s, r, 72, "M", .018, on(72, .02), (.08, .30), (.55, .80), (.0020, .0050), .005, 8, 3, jaw=J, slant=.007, wave=.0018, end=1.08); lay(G, H, s, r, 72, "M", .017, on(72, .03), (.32, .58), (.55, .75), (.0020, .0060), .008, 7, 3, jaw=J, slant=.007, wave=.0018, end=1.08)
    lay(G, H, s, r, 72, "W", .015, on(72, .03), (.18, .60), (.40, .70), (.0035, .0085), .011, 9, 2, jaw=J, end=1.09, stray=.014, twist=.45, taper=(.6, 1, .9), slant=.006, wave=.0026); lay(G, H, s, r, 50, "S", .018, on(50, .06), (.10, .55), (.45, .75), (.0045, .0100), .013, 8, 2, jaw=J, follow=.5, end=1.11, stray=.020, twist=.5, slant=.0065, wave=.0026)
    lay(G, H, s, r, 36, "F", .012, on(36, .09), (.15, .60), (.40, .65), (.004, .009), .008, 8, 2, jaw=J, follow=.3, end=1.13, stray=.018, twist=.45, slant=.007, wave=.003)
    q = np.r_[r.uniform(.02, .40, 78), r.uniform(.60, .98, 78), r.uniform(.40, .60, 34)]; e = dict(jaw=J, follow=0, stray=.003, twist=.2, end=9, bow=.04, low=.0003); lay(G, H, s, r, len(q), "H", .0085, q, np.r_[r.uniform(0, 1, 156) ** 1.4 * .11, r.uniform(0, .08, 34)], np.r_[r.uniform(.06, .14, 190)], (.0003, .0014), .0015, 3, 2, slant=.0075, **e); q = np.r_[r.uniform(.03, .40, 34), r.uniform(.60, .97, 34)]; lay(G, H, s, r, 68, "F", .010, q, (0, .05), (.10, .22), (.0004, .0018), .002, 3, 2, slant=.0085, **e)          # the edge on the cheeks and below the lip: thin, uneven, every which way
def moustache_cards(H, S, G):
    r = RNG(33); J = lambda P: jaw_part(P) * .35 * ss((abs(P[..., 0]) - .034) / .014); on = lambda n: (np.arange(n) + r.uniform(0, 1, n)) / n * .96 + .02
    for k in ("mouth1", "mouth2"): s = S[k]; o = dict(jaw=J, gap=.0009, stray=.0025, bow=.10); lay(G, H, s, r, 22, "U", .0088, on(22), (.0, .10), (.75, .95), (.0003, .0012), 0, 6, 3, twist=.12, end=1.02, **o); lay(G, H, s, r, 20, "U", .0080, on(20), (.10, .40), (.55, .85), (.0012, .0030), .001, 5, 3, twist=.2, end=1.03, **o); lay(G, H, s, r, 12, "W", .0060, on(12), (.10, .35), (.6, .85), (.0020, .0040), .002, 6, 2, twist=.4, end=1.05, **o); lay(G, H, s, r, 16, "H", .0070, on(16), (.0, .10), (.25, .4), (.0002, .001), .001, 3, 2, twist=.2, end=9, slant=.003, **o)
def over_ear(G, H, r, side):
    """flat locks that the cap has pressed over the upper edge of the ear; they come down behind it"""
    for j, (dy, dz, sl) in enumerate(((0, 0, "P1"), (.006, -.001, "Q0"), (-.006, -.004, "P0"), (.010, .002, "Q1"), (-.002, -.006, "Q3"), (.004, .004, "F1"))):
        m = 11; p = spline((.0790, -.082 + dy, 1.786), (.0835, -.071 + dy, 1.768), (.0880, -.056 + dy, 1.753 + dz), (.0965, -.040 + .7 * dy, 1.742 + dz), (.0990, -.026 + .6 * dy, 1.725 + dz), (.0930, -.0135 + .5 * dy, 1.703 + dz), (.0870, -.006 + .8 * dy, 1.678 - 2 * dz), (.0850, -.002 + dy, 1.652 - 3 * dz), n=60)[: 60 - 4 * (j % 3)]; p = p[np.linspace(0, len(p) - 1, m).round().astype(int)]; t = np.linspace(0, 1, m); p = p + np.stack([noise3(np.c_[t * 2.4, 0 * t, 0 * t] + 9.1 * j + 31 * (side > 0) + 5 * k, 71 + k) for k in range(3)], 1) * .003 * ss(t / .3)[:, None]; w = np.interp(t, [0, .3, .7, 1], [.013, .012, .011, .008]) * (.7 if sl[0] == "F" else 1); T = unit(np.gradient(p, axis=0)); N = unit(np.array([1, 0, .25]) - (T @ (1, 0, .25))[:, None] * T); A = np.cross(T, N); e = np.linspace(-1, 1, 3); Q = p[:, None] + A[:, None] * (e[None] * w[:, None] / 2)[..., None]; an = np.degrees(np.arctan2(Q[..., 0], SKULL - Q[..., 1])); k = H.r("skull", an, Q[..., 2]) + .0032 + .0005 * j; k = np.stack([np.sin(np.radians(an)) * k, SKULL - np.cos(np.radians(an)) * k, Q[..., 2]], -1); Q = k + (Q - k) * ss((t - .22) / .22)[:, None, None]; Q = H.off(Q * (side, 1, 1), .0012 + .0006 * j); u0, u1, v0, v1 = rect(sl, .05, 1, r.random() < .5); G.grid(Q, (N[:, None] + A[:, None] * (e * .4)[None, :, None]) * (side, 1, 1), np.stack([np.broadcast_to(u0 + (u1 - u0) * (e + 1) / 2, (m, 3)), np.broadcast_to((v0 + (v1 - v0) * t)[:, None], (m, 3))], -1), np.zeros((m, 3)))
def head_cards(H, S, G):
    s, r = S["nape"], RNG(35); on = lambda n, p=.02: (np.arange(n) + r.uniform(0, 1, n)) / n * (1 - 2 * p) + p; o = dict(gap=.0010)
    lay(G, H, s, r, 50, "P", .022, on(50), (.0, .012), (.62, .85), (.0003, .0012), 0, 8, 3, twist=.10, slant=.005, **o); lay(G, H, s, r, 50, "P", .019, on(50), (.21, .47), (.55, .80), (.0010, .0032), .003, 7, 3, twist=.2, end=1.10, slant=.008, wave=.0014, **o)
    lay(G, H, s, r, 46, "Q", .014, on(46), (.21, .52), (.5, .8), (.0025, .0055), .008, 8, 2, twist=.4, end=1.16, stray=.012, slant=.010, wave=.0018, **o); lay(G, H, s, r, 22, "F", .010, on(22), (.22, .52), (.5, .8), (.003, .008), .014, 8, 2, twist=.5, follow=.4, end=1.20, stray=.020, slant=.012, wave=.002, **o); [over_ear(G, H, r, k) for k in (1, -1)]
    for k in ("side1", "side2"): lay(G, H, S[k], r, 14, "P", .0125, on(14, .16), (.0, .30), (.55, .8), (.0003, .0014), 0, 6, 2, twist=.1, follow=.4, stray=.002, end=1.1, jaw=None, **o); lay(G, H, S[k], r, 26, "H", .0085, np.r_[r.uniform(.03, .20, 13), r.uniform(.80, .97, 13)], (.20, .85), (.16, .24), (.0004, .0018), .001, 3, 2, twist=.2, follow=0, stray=.002, end=9, slant=.003, **o)
def save(name, d, **k):
    """the standing pose turns the whole hair with the head bone"""
    import stance; A, B = a_pose(), stance.pose(); i = IX["Head"]; M = B.A[i] @ np.linalg.inv(A.A[i]); c = d["co"]; R = M / np.cbrt(np.linalg.det(M)); os.makedirs(OUT, exist_ok=True); d = dict(d, stand=(c - A.t[i]) @ M.T + B.t[i], nrm_stand=d["nrm"] @ R.T); np.savez(OUT + "/%s.npz" % name, **{q: v.astype(np.float32) if v.dtype == float else v for q, v in d.items()}, **k); print("%-11s %5d points %5d triangles" % (name, len(c), len(d["tris"])))
if __name__ == "__main__":
    todo = sys.argv[1:] or ("tex", "geo"); H = Head(); S = dict(beard=beard(H), nape=nape(H), mouth1=moustache(H, 1), mouth2=moustache(H, -1), side1=sideburn(H, 1), side2=sideburn(H, -1))
    if "sheet" in todo or "tex" in todo: sheet()
    if "under" in todo or "tex" in todo: under_paint(S)
    if "geo" in todo:
        o = dict(kind="hair", alpha=1); G = Shapes(); under(H, S, G); save("hair_under", G.out(), tex="Hair_Under", **o); G = Shapes(); beard_cards(H, S, G); moustache_cards(H, S, G); save("hair_beard", G.out(), tex="Hair_Cards", **o); G = Shapes(); head_cards(H, S, G); save("hair_head", G.out(), tex="Hair_Cards", **o)
