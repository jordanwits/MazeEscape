"""The businessman's hair: a side parting on his left, the long top combed over to his right and back with gel two days ago and come apart since, short back and sides, grey at the temples.
Everything follows one flow field on the skull without ears: away from the parting to both sides, back and down, round a whorl at the crown. long() is the length of the hair anywhere, cover() how thick it lies, thin() how far it has thinned out towards the hairline.
hair_under is a closed layer under the long hair (own map, every strand painted, scalp in the parting), on the sides it lies close and its edge dissolves into single hairs. Over it lie cards from a strand sheet, each following the flow at a height of its own:
hair_top the long locks that rise from the forehead, strands that have fallen over it, tufts at the crown, stray hairs; hair_sides short cards, shingled downwards. Cards share the soft normals of the whole shape. All of it is rigid on the head bone.
python hair.py [tex] [geo]   (both if none is named; HAIR_OUT / HAIR_TEX = other folders for trials, HAIR_RES = size of the maps, HAIR_HEAD=base for the bare base head)
Reads cache/head_hi.npz once cache/face_done.txt is there, else cache/base_L3.npz. Writes cache/final/hair_under.npz, hair_top.npz, hair_sides.npz, cache/hairline.npz and ../textures/businessman/Hair_Under_*.png, Hair_Cards_*.png"""
import sys, os; os.environ.setdefault("OMP_NUM_THREADS", "1")          # thousands of tiny queries: more threads only wait for each other
import numpy as np, scipy.sparse as sp, cv2
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree
from body import HERE, IX, a_pose, tris_of, kit
from sculpt import ss, noise3
from tailor import inside, spline
cv2.setNumThreads(2)
OUT = os.environ.get("HAIR_OUT") or HERE + "/cache/final"; TEX = os.environ.get("HAIR_TEX") or HERE + "/../textures/businessman"; RES = int(os.environ.get("HAIR_RES", 4096)); RNG = np.random.default_rng
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); cat = np.concatenate
O = np.array([0, -.045, 1.765])          # middle of the skull; the scalp is star-shaped seen from here. All in metres in the A-pose
LINE = [(0, -.1275, 1.8225), (.014, -.1268, 1.8235), (.027, -.1215, 1.8275), (.038, -.1085, 1.8305), (.0465, -.0960, 1.8285), (.0545, -.0935, 1.8210), (.0625, -.0955, 1.8080), (.0680, -.0990, 1.7930), (.0700, -.0990, 1.7800), (.0735, -.0935, 1.7660), (.0750, -.0890, 1.7510), (.0757, -.0860, 1.7360), (.0760, -.0835, 1.7230), (.0765, -.0800, 1.7125), (.0770, -.0725, 1.7110),
        (.0775, -.0662, 1.7200), (.0785, -.0640, 1.7310), (.0805, -.0580, 1.7410), (.0825, -.0455, 1.7485), (.0830, -.0315, 1.7480), (.0820, -.0210, 1.7390), (.0790, -.0165, 1.7230), (.0740, -.0135, 1.7020), (.0660, -.0060, 1.6820), (.0540, .0060, 1.6660), (.0370, .0190, 1.6560), (.0190, .0260, 1.6510), (0, .0270, 1.6530)]          # his hairline from the middle of the forehead past the corner, where it has gone back, temple, sideburn, round the ear to the nape
SOFT = [.009, .009, .010, .012, .011, .010, .009, .009, .009, .009, .008, .008, .009, .010, .010, .009, .009, .010, .011, .012, .014, .016, .019, .022, .026, .030, .032, .032]          # how wide the strip is, in which the hair thins out there
BROWN = np.array([(20, 14, 11), (50, 38, 30), (82, 63, 48)], float) / 255; GREY = np.array([(62, 58, 53), (146, 140, 131), (178, 171, 160)], float) / 255; SKIN = np.array((164, 130, 109), float) / 255          # gaps and roots, the hair, its light ends; the scalp in the parting
CROWN = np.array([.008, .030, 1.834])
def parting(y): return .0345 - .0150 * ss((y + .110) / .120) + .0012 * np.sin(y * 140) + .0006 * np.sin(y * 410)          # x of the parting

# ---------------------------------------------------------------- the skull without ears, and which way the hair lies on it
def icosphere(k):
    g = (1 + 5 ** .5) / 2; v = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]; v = unit(np.array(v, float))
    t = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(k):
        e = np.sort(cat([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, i = np.unique(e, axis=0, return_inverse=True); i = i.ravel() + len(v); v = cat([v, unit(v[u].sum(1))]); a, b, c = i.reshape(3, -1); t = cat([np.stack(q, 1) for q in ((t[:, 0], a, c), (t[:, 1], b, a), (t[:, 2], c, b), (a, b, c))])
    return v, t.astype(np.int32)
def head():
    """the bare head in the A-pose, ears and all"""
    P = a_pose(); i = IX["Head"]; hi = os.path.exists(HERE + "/cache/face_done.txt") and os.environ.get("HAIR_HEAD") != "base"; d = np.load(HERE + ("/cache/head_hi.npz" if hi else "/cache/base_L3.npz")); X = d["plain" if hi else "co"].astype(float) @ P.A[i].T + P.t[i]; t = d["tris"] if hi else tris_of(d); c = X[t]; t = t[(c[:, :, 2].min(1) > 1.60) & (abs(c[:, :, 0]).max(1) < .12)]; u, inv = np.unique(t, return_inverse=True); print("head:", "sculpted" if hi else "base", len(u)); return X[u], inv.reshape(-1, 3).astype(np.int32)
def own(p):
    """the same places on his own skull: everything here is laid out on the head before face.shape()"""
    import face; P = a_pose(); i = IX["Head"]; return face.shape((p - P.t[i]) @ np.linalg.inv(P.A[i]).T) @ P.A[i].T + P.t[i]
def laplace(X, t):
    """cotangent weights and areas of a mesh"""
    n = len(X); I, J, V = [], [], []
    for k in range(3): a, b, c = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]; u, v = X[b] - X[a], X[c] - X[a]; w = .5 * (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12); w = np.maximum(w, 1e-4); I += [b, c]; J += [c, b]; V += [w, w]
    W = sp.csr_matrix((cat(V), (cat(I), cat(J))), (n, n)); A = np.linalg.norm(np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]), axis=1) / 6; return sp.diags(np.asarray(W.sum(1)).ravel()) - W, np.bincount(t.ravel(), np.repeat(A, 3), n)
class Scalp:
    def __init__(self):
        self.HX, self.Ht = head(); self.HB = kit.BVH(self.HX, self.Ht); self.Hn = kit.vertex_normals(self.HX, self.Ht); D, t = icosphere(6); r = self.HB.rays(np.broadcast_to(O, D.shape), D)[2]; r = np.where(np.isfinite(r) & (r > 0), np.clip(r, .03, .19), .1); p = O + D * r[:, None]          # from within: from outside a ray to the nape would stop at the shoulders
        q = np.stack([p[:, 1], p[:, 2]], 1); ear = (abs(p[:, 0]) > .066) & (((q - (-.042, 1.708)) / (.030, .044)) ** 2).sum(1).__lt__(1); L, A = laplace(D, t); w = np.where(ear, 0., 1e3); r = splu((L @ sp.diags(1 / A) @ L * 1e-3 + sp.diags(w * A)).tocsc()).solve(w * A * r)          # bridges the ears with the smoothest surface
        self.X = X = O + D * r[:, None]; self.t = t; self.n = kit.vertex_normals(X, t); self.B = kit.BVH(X, t); f = lambda s: [(s * x, y, z) for x, y, z in LINE]; c = np.array(f(1) + f(-1)[-2:0:-1]); w = np.array(SOFT + SOFT[-2:0:-1]); c = cat([c, c[:1]]); c = spline(*c, n=900)[:-1]; k = np.linspace(0, len(w), 900)[:-1]
        c[:, 2] += .0020 * noise3(c * 75, 5) + .0013 * noise3(c * 190, 6); c[:, 1] += .0018 * noise3(c * 80, 7); self.line = self.at(*self.near(O + unit(c - O) * .1)[:2]); self.soft = np.interp(k, np.arange(len(w) + 1), np.r_[w, w[0]]) * (1 + .25 * noise3(c * 60, 8)); self.poly = self.flat(self.line); self.tree = cKDTree(self.line); self.d = self.edge(X)
        self.flow(); self.vol = self.cover(X); S = X + self.n * self.vol[:, None]; n = kit.vertex_normals(S, t); m = self.mean();
        for _ in range(30): n = .5 * n + .5 * (m @ n)
        self.nv = unit(.75 * unit(n) + .25 * self.n); self.low = self.under_height(X)          # soft normals of the whole shape; the under-layer
    def flat(self, p):
        """azimuthal map of the skull about a point at the top of its back"""
        v = unit(p - O); s = .5 ** .5; a = np.arccos(np.clip(v @ (0, s, s), -1, 1)); q = np.stack([v[:, 0], v @ (0, s, -s)], 1); return q * (a / np.maximum(np.sin(a), 1e-9))[:, None]
    def edge(self, p):
        """how far inside the hairline, metres"""
        d = self.tree.query(p)[0]; return np.where(inside(self.poly, self.flat(p)), d, -d)
    def thin(self, p):
        """how dense the hair grows, 0 at the hairline to 1"""
        d, i = self.tree.query(p); return np.where(inside(self.poly, self.flat(p)), ss(d / self.soft[i]), 0)
    def near(self, p):
        """the surface point on the ray from the middle of the head"""
        v = unit(p - O); return self.B.rays(O + v * .3, -v)
    def at(self, i, b, a=None): return np.einsum("nk,nk...->n...", b, (self.X if a is None else a)[self.t[i]])
    def of(self, p, a): i, b, _ = self.B.closest(p); return self.at(i, b, a)
    def mean(self): L = laplace(self.X, self.t)[0]; L = L - sp.diags(L.diagonal()); return sp.diags(1 / np.maximum(-L.sum(1).A1, 1e-9)) @ -L
    @staticmethod
    def part(p):
        """how far to his right of the parting a point lies, and how much of a parting there is (1 at the forehead, 0 at the crown)"""
        return parting(p[:, 1]) - p[:, 0], ss((.002 - p[:, 1]) / .050) * ss((p[:, 2] - 1.805) / .012)
    def top(self, p):
        """where the long hair grows: right of the parting, above the edge of the skull on his right, as far back as the crown"""
        return ss((self.part(p)[0] + .0005) / .0030) * ss((p[:, 2] - 1.8020 - .010 * ss((p[:, 1] + .03) / .05)) / .016) * ss((.030 - p[:, 1]) / .034)
    def long(self, p):
        """length of the hair"""
        d = np.maximum(self.edge(p), 0); z = p[:, 2]; s = .0028 + .0129 * ss(d / .042) + .004 * ss((z - 1.775) / .030) + .018 * ss((z - 1.812) / .022); return s + (.083 - s) * self.top(p)
    def cover(self, p):
        """how thick the hair lies over the skin: close on the sides, over the forehead it rises steeply to about 20 mm, flat on both sides of the parting"""
        d = np.maximum(self.edge(p), 0); z, y = p[:, 2], p[:, 1]; u, m = self.part(p); side = .0008 + .0034 * ss(d / .030) * (.45 + .55 * ss((z - 1.69) / .060)) + .0016 * ss((z - 1.775) / .03) + .0022 * ss((z - 1.815) / .02); t = self.top(p) * ss(d / .010); front = ss((-.068 - y) / .035); w = u - .55 * (y + .11)
        lump = 1 + .16 * noise3(np.c_[w * 46, p[:, 0] * 9, 0 * w], 9) + .12 * noise3(p * 34, 10); top = (.0135 + .0105 * front) * lump * (1 - .30 * ss((abs(p[:, 0] + .005) - .045) / .030)); return (side + (top - side) * t) * (1 - m * .86 * np.exp(-(u / np.where(u > 0, .010, .006)) ** 2))
    def under_height(self, p):
        """the under-layer: 3 to 6 mm under the long hair, about half the thickness of the short hair"""
        v = self.cover(p); t = self.top(p); return np.maximum(v * (.48 * (1 - t) + .36 * t), .0005)
    def flow(self):
        X, n = self.X, self.n; x, y, z = X.T; u, m = self.part(X); right = np.tanh(u / .002) * m + np.tanh(-x / .03) * (1 - m); back = ss((y + .030) / .055); side = ss((1.800 - z) / .03)
        v = np.stack([-right * (1 - .88 * back), .62 - .50 * back + .10 * side, -.30 - .55 * side - .5 * back], 1); burn = ss((1.752 - z) / .018) * ss((-.060 - y) / .008); v = v * (1 - burn)[:, None] + np.array([0, .16, -1]) * burn[:, None]; nape = ss((1.715 - z) / .04) * ss((y + .015) / .02); v[:, 0] -= np.sign(x) * .22 * nape * ss(abs(x) / .01)
        g = np.cross(X[self.t[:, 1]] - X[self.t[:, 0]], X[self.t[:, 2]] - X[self.t[:, 0]]); e = sum(self.d[self.t[:, k]][:, None] * np.cross(g, X[self.t[:, (k + 2) % 3]] - X[self.t[:, (k + 1) % 3]]) for k in range(3)); E = np.zeros_like(X); [np.add.at(E, self.t[:, k], e) for k in range(3)]; M = self.mean()
        for _ in range(40): E = .5 * E + .5 * (M @ E)
        v += unit(E) * (.75 * np.exp(-np.maximum(self.d, 0) / .016) * ss((z - 1.800) / .02) * ss((-.06 - y) / .03))[:, None]          # the roots at the forehead point back
        r = X - CROWN; r -= (r * n).sum(1, keepdims=True) * n; l = np.linalg.norm(r, axis=1); w = np.exp(-(l / .030) ** 2) * ss((y - CROWN[1] + .022) / .030); v = v * (1 - w)[:, None] + (unit(r) + .5 * np.cross(n, unit(r))) * w[:, None] * 1.2
        F = unit(v - (v * n).sum(1, keepdims=True) * n)
        for _ in range(5): F = .5 * F + .5 * (M @ F)
        self.F = unit(F - (F * n).sum(1, keepdims=True) * n)
    def trace(self, q, long, turn=None, step=.0025, over=.004):
        """walks from the points q with the flow, long metres each; turn(q, k) = how far to stray from it, radians. Paths end where they leave the hair by more than `over`, at the ears at once. Returns a list of paths"""
        long = np.broadcast_to(long, len(q)); P = [q]
        for k in range(int(np.ceil(long.max() / step))):
            i, b, _ = self.B.closest(q); N = unit(self.at(i, b, self.n)); f = self.at(i, b, self.F)
            if turn is not None: a = turn(q, k)[:, None]; f = f * np.cos(a) + np.cross(N, f) * np.sin(a)
            q = q + unit(f - (f * N).sum(1, keepdims=True) * N) * step; i, b, _ = self.B.closest(q); q = self.at(i, b); P.append(q)
        P = np.stack(P, 1); e = self.edge(P.reshape(-1, 3)); z, y, x = P[..., 2].ravel(), P[..., 1].ravel(), P[..., 0].ravel(); ear = (y > -.066) & (y < -.012) & (z < 1.765) & (abs(x) > .06); out = (e < np.where(ear, .0005, -over)).reshape(P.shape[:2]); out[:, 0] = False; stop = np.where(out.any(1), out.argmax(1), P.shape[1]); return [p[:max(2, min(int(l / step) + 1, s))] for p, l, s in zip(P, long, stop)]
    def scatter(self, w, gap, seed):
        """points at least gap apart where the density w (per scalp point, 0..1) allows"""
        r = RNG(seed); pool = np.nonzero(w > .02)[0]; pool = pool[r.permutation(len(pool))]; p = self.X[pool]; g = gap / np.sqrt(np.clip(w[pool], .12, 1)); tr = cKDTree(p); gone = np.zeros(len(p), bool); keep = []
        for i in range(len(p)):
            if not gone[i]: keep.append(i); gone[tr.query_ball_point(p[i], g[i])] = True
        return p[keep]
    def grey(self, p):
        """share of grey hairs: most at temples and sideburns, a few on top"""
        x, y, z = p.T; return .04 + .04 * ss((1.805 - z) / .03) + .52 * ss((-.030 - y) / .050) * ss((1.846 - z) / .060)
    def rank(self, p): u = self.part(p)[0]; t = self.top(p); return (1 - t) * (p[:, 2] - 1.85) + t * (.3 - u)          # what is drawn later lies on top: hair from nearer the parting, or from higher up
def even(P, m):
    """path of any number of points -> m points, evenly spaced; and its length"""
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, l[-1], m); return np.stack([np.interp(t, l, P[:, k]) for k in range(P.shape[1])], 1), l[-1]

# ---------------------------------------------------------------- strands on paper
def ramp(t, g): t = np.clip(t, 0, 1)[..., None] * 2; f = lambda S: np.where(t < 1, S[0] + (S[1] - S[0]) * t, S[1] + (S[2] - S[1]) * (t - 1)); g = np.clip(g, 0, 1)[..., None]; return (f(BROWN) * (1 - g) + f(GREY) * g).astype(np.float32)
def greys(r, p, n): return np.where(r.random(n) < p, r.uniform(.55, 1.05, n), np.clip(r.normal(.04, .06, n), 0, .2))          # how grey n strands are when a share p of them has turned
class Paper:
    """an 8-bit sheet with the channels tone, height, how grey and how much is covered. One strand is drawn over the other. Sizes are in pixels of a 4096 sheet"""
    def __init__(self, W, H): self.see(np.zeros((H, W, 4), np.uint8)); self.k = RES / 4096
    def see(self, all_): self.all, self.im, self.a = all_, all_[..., :3], all_[..., 3]
    def part(self, x, y, w, h): V = Paper(1, 1); k = self.k; s = (slice(round(y * k), round((y + h) * k)), slice(round(x * k), round((x + w) * k))); V.see(self.all[s]); return V
    def strand(self, p, tone, high, grey, w, tip, root):
        """p (n,2) pixels. Towards tip and root (as fractions of the length) it thins out to one pixel"""
        q = np.round(p * self.k * 16).astype(np.int32)[:, None]; n = len(q); w = max(1, round(w * self.k)); c = tuple(int(np.clip(v, 0, 1) * 255) for v in (tone, high, grey, 1)); k = [(0, n, 1)] + ([(int(n * root), n - int(n * tip), w)] if w > 1 else [])
        for a, b, w_ in k:
            if b - a > 1: cv2.polylines(self.all, [q[a:b]], False, c, w_, cv2.LINE_AA, 4)
    def bleed(self):
        """carries the colours on beyond the strands, so no background shows along their edges in the distance"""
        a = self.a.astype(np.float32) / 255; c = self.im.astype(np.float32) / 255; g, w = c * a[..., None], a.copy(); out = np.zeros_like(c); have = np.zeros_like(a)
        for s in (1.2, 4, 16, 64):
            z = min(1, 4 / s); G, Wt = (cv2.GaussianBlur(cv2.resize(q, None, fx=z, fy=z, interpolation=cv2.INTER_AREA), (0, 0), s * z) for q in (g, w)); G, Wt = (cv2.resize(q, a.shape[::-1], interpolation=cv2.INTER_LINEAR) for q in (G, Wt)); m = np.clip(Wt * 12, 0, 1) * (1 - have); out += (G / np.maximum(Wt, 1e-4)[..., None]) * m[..., None]; have += m
        out += (1 - have)[..., None] * (.4, .3, .1); return c * a[..., None] + out * (1 - a[..., None]), a
def slopes(h, soft): h = cv2.GaussianBlur(h, (0, 0), soft); return cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8
def write(name, tone, high, grey, alpha, fine=2.2, broad=(8., 4.), skin=None):
    """height -> normal map (green up), gaps between strands -> occlusion. Hardly any smoothness, or lamps from behind turn the hair white"""
    k = RES / 4096; gx, gy = slopes(high, max(.8 * k, .5)); bx, by = slopes(high, broad[0] * k); nx, ny = -(gx * fine + bx * broad[1] * 2), (gy * fine + by * broad[1] * 2); l = np.hypot(nx, ny); q = np.tanh(l) / np.maximum(l, 1e-6); nx, ny = nx * q, ny * q; n = np.stack([nx, ny, np.sqrt(np.maximum(1 - nx * nx - ny * ny, .15))], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    low = np.clip((cv2.GaussianBlur(high, (0, 0), 7 * k) - high) * 1.6 + (.42 - high) * .5, 0, 1); occ = 1 - .75 * low; c = ramp(tone * (1 - .40 * low), grey); u8 = lambda v: np.clip(v * 255 + .5, 0, 255).astype(np.uint8); os.makedirs(TEX, exist_ok=True)
    if skin is not None: c = c * (1 - skin[..., None]) + SKIN.astype(np.float32) * skin[..., None]; occ = np.maximum(occ, skin)
    cv2.imwrite("%s/%s_BaseColor.png" % (TEX, name), np.dstack([u8(c[..., ::-1]), u8(alpha)])); cv2.imwrite("%s/%s_Normal.png" % (TEX, name), u8(n[..., ::-1] * .5 + .5)); s = .10 + .06 * high - .05 * low; cv2.imwrite("%s/%s_MOS.png" % (TEX, name), np.dstack([u8(s * 0), u8(occ), u8(s * 0), u8(s)]))

# ---------------------------------------------------------------- the under-layer
def arap(X, t, uv, rounds=40):
    """relaxes a flat map until its triangles keep their shape and size as well as they can"""
    e1, e2 = X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]; l = np.linalg.norm(e1, axis=1); x = e1 / l[:, None]; q = np.zeros((len(t), 3, 2)); q[:, 1, 0] = l; q[:, 2, 0] = (e2 * x).sum(1); q[:, 2, 1] = np.linalg.norm(np.cross(x, e2), axis=1); w = np.zeros((len(t), 3))
    for k in range(3): a, b, c = q[:, k], q[:, (k + 1) % 3], q[:, (k + 2) % 3]; u, v = b - a, c - a; w[:, k] = np.maximum(.5 * (u * v).sum(1) / np.maximum(abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-12), .02)          # weight of the edge opposite corner k
    n = len(X); I, J = cat([t[:, (k + 1) % 3] for k in range(3)]), cat([t[:, (k + 2) % 3] for k in range(3)]); W = sp.csr_matrix((np.r_[w.T.ravel(), w.T.ravel()], (np.r_[I, J], np.r_[J, I])), (n, n)); L = sp.diags(np.asarray(W.sum(1)).ravel() + 1e-6) - W; lu = splu(L.tocsc())
    for _ in range(rounds):
        M = np.zeros((len(t), 2, 2))
        for k in range(3): a, b = (k + 1) % 3, (k + 2) % 3; M += w[:, k][:, None, None] * np.einsum("ni,nj->nij", uv[t[:, a]] - uv[t[:, b]], q[:, a] - q[:, b])
        U, S, V = np.linalg.svd(M); D = np.ones((len(t), 2)); D[:, 1] = np.sign(np.linalg.det(U @ V)); R = (U * D[:, None]) @ V; r = np.zeros((n, 2))
        for k in range(3):
            a, b = (k + 1) % 3, (k + 2) % 3; f = w[:, k][:, None] * np.einsum("nij,nj->ni", R, q[:, a] - q[:, b])
            for c in range(2): r[:, c] += np.bincount(t[:, a], f[:, c], n) - np.bincount(t[:, b], f[:, c], n)
        uv = lu.solve(r)
    return uv
class Cap:
    def __init__(self, s, gap=.0078, margin=.0070):          # a see-through margin beyond the hairline, or the corners of its triangles bite into the hair
        r = RNG(3); X = s.X; pool = np.nonzero(s.d > -margin)[0]; pool = pool[r.permutation(len(pool))]; u, m = s.part(X[pool]); g = gap * np.where((s.d[pool] < .010) | (m > .3) & (abs(u) < .016), .68, 1); p = X[pool]; tr = cKDTree(p); gone = np.zeros(len(p), bool); keep = []
        for i in range(len(p)):
            if not gone[i]: keep.append(i); gone[tr.query_ball_point(p[i], g[i])] = True
        p = p[keep]; uv = s.flat(p); t = Delaunay(uv).simplices; c = O + unit(p[t].mean(1) - O) * .1; e = np.max([np.linalg.norm(p[t[:, k]] - p[t[:, k - 1]], axis=1) for k in range(3)], 0); t = t[(s.edge(c) > -margin) & (e < gap * 3.2)]; f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); m = (f * (p[t[:, 0]] - O)).sum(1) < 0; t[m] = t[m][:, [0, 2, 1]]; u, inv = np.unique(t, return_inverse=True); p, uv = p[u], uv[u]; t = inv.reshape(-1, 3)
        uv = arap(p, t, uv * .095); lo, hi = uv.min(0), uv.max(0); self.k = .985 / (hi - lo).max(); self.uv = (uv - (lo + hi) / 2) * self.k + .5; self.X, self.t = p, t.astype(np.int32); self.B = kit.BVH(p, self.t); self.s = s; print("under-layer", len(p), len(t), "%.0f mm across" % (1000 / self.k))
    def to_uv(self, p): i, b, _ = self.B.closest(p); return np.einsum("nk,nkb->nb", b, self.uv[self.t[i]])
    def paint(self):
        """bundles of strands along the flow, those that lie deeper first. Dark ground closes the gaps between them except in the strip where the hair thins out and along the parting, where the scalp shows"""
        s, r = self.s, RNG(11); R = 4096; H = Paper(RES, RES); mm = self.k * R; im, tid = kit.raster(self.uv[self.t], self.X[self.t], 1024, 1024); im, tid = im[::-1], tid[::-1]; on = tid.ravel() >= 0; at = im.reshape(-1, 3).astype(float)[on]; grid = lambda v, miss=0.: (lambda q: (q.__setitem__(on, v), cv2.resize(q.reshape(1024, 1024), (RES, RES), interpolation=cv2.INTER_LINEAR))[1])(np.full(1024 * 1024, miss, np.float32))
        nz = noise3(at * 420, 3) * .5 + noise3(at * 130, 4) * .5; thin = s.thin(at); u, m = s.part(at); wide = .0024 * (1 + .4 * noise3(at * 90, 12)) * m ** .5; scalp = ss((1.45 - abs(u) / np.maximum(wide, 1e-5)) / 1.0) * ss(m / .35); tp = s.top(at); ground = grid(255. * ss((thin + .22 * nz - .58 - .10 * tp) / .44)); H.a[:] = np.clip(ground, 0, 255).astype(np.uint8); H.im[:] = np.dstack([grid(v, .2) * 255 for v in (.16 + .14 * (1 - tp), .14 + .10 * (1 - tp), .8 * s.grey(at) * (1 - tp))]).astype(np.uint8)
        def bundles(q, turn, per, wide, tone, high, w, start, tip=.20, far=1., gather=.5):
            long = s.long(q) * r.uniform(.7, 1.1, len(q)) * far; P = s.trace(q, long, turn, .0025 if np.median(long) > .03 else .0010); k = np.argsort(s.rank(q) + r.normal(0, .004, len(q))); gr = s.grey(q); th = s.thin(q); bright = .05 * noise3(q * 55, 21) + .04 * noise3(q * 140, 22)
            for i in k:
                if len(P[i]) < 3: continue
                p, l = even(P[i], int(np.clip(len(P[i]) // 2 + 3, 6, 24))); u = self.to_uv(p) * R; g = unit(np.gradient(u, axis=0)); side = np.stack([-g[:, 1], g[:, 0]], 1); a = np.linspace(0, l, len(p)); t = a / l; c = 1 - gather * ss(t); n = max(1, int(per * r.uniform(.6, 1.4) * np.clip(th[i] * 1.25 - .1, 0, 1))); W = wide * r.uniform(.5, 1.5); o = np.clip(r.normal(0, .38, n), -1, 1); o = o[np.argsort(-abs(o) + r.uniform(0, .5, n))]; T = r.normal(0, tone) + bright[i]; hh = r.uniform(*high); f, f0, am, gy = r.uniform(18, 60, n), r.uniform(0, 6.3, n), r.uniform(.0001, .0004, n), greys(r, gr[i], n)
                for j in range(n):
                    b = int(len(p) * start * r.random() ** 1.5); e = len(p) if r.random() < .6 else int(np.ceil(len(p) * r.uniform(.6, 1))); x = u + ((o[j] * W * c + am[j] * np.sin(a * f[j] + f0[j])) * mm)[:, None] * side
                    if e - b > 2: H.strand(x[b:e], .46 + T + r.normal(0, .10) - .15 * o[j] ** 2, hh * (1 - .5 * o[j] ** 2) + r.normal(0, .09), gy[j], w if r.random() < .75 else 1, tip, .10)
        wob = lambda m, amp, f, sd: (lambda q, k, z=RNG(sd).uniform(-.5, .5, m): amp * noise3(q * f, sd) + amp * .6 * z); pick = lambda w, n: s.X[r.choice(len(s.X), n, p=w / w.sum())]; area = np.maximum(s.d, 0) > 0; th = s.thin(s.X) * area; fore = ss((s.X[:, 2] - 1.805) / .012) * ss((-.06 - s.X[:, 1]) / .02); tp = s.top(s.X) * area; line = 1 - s.part(s.X)[1] * np.exp(-(s.part(s.X)[0] / .0026) ** 4); sd_ = th ** 1.5 * (1 - tp) * line; rim = (1 - tp) * area * (.05 + th) * ss((1.1 - th) / .4) * (.35 + .65 * ss((s.X[:, 1] + .07) / .02)); tp = tp * np.minimum(th + .06, 1) * line
        n = 3600; bundles(pick(sd_, n), wob(n, .22, 28, 1), 26, .0036, .07, (.35, .65), 2, .2)          # short hair, two coats
        n = 2600; bundles(pick(sd_, n), wob(n, .32, 40, 2), 12, .0022, .09, (.55, .85), 2, .2)
        n = 9000; bundles(pick(rim, n), wob(n, .40, 40, 8), 1, .0008, .09, (.4, .8), 2, .2, .3)          # towards nape and ears only single hairs are left
        n = 700; bundles(pick(tp, n), wob(n, .22, 26, 3), 48, .0060, .07, (.35, .6), 2, .10, .12); n = 620; bundles(pick(tp, n), wob(n, .30, 30, 4), 22, .0036, .09, (.5, .85), 2, .10, .12, gather=.65)
        pu, pm = s.part(s.X); w = np.exp(-(abs(pu) - .0030) ** 2 / .0012 ** 2) * (pm > .1) * area; n = 420; bundles(pick(w, n), wob(n, .20, 26, 5), 9, .0016, .08, (.5, .85), 2, .05, .12, .8)          # from the parting to both sides; only single hairs cross the scalp
        e = np.exp(-(np.maximum(s.d, 0) / .0070) ** 2) * area * (.18 + .82 * fore); n = 1000; bundles(pick(e, n), wob(n, .45, 60, 6), 2, .0010, .08, (.6, .9), 1, .1, .2); n = 2600; bundles(pick(th, n), wob(n, .50, 30, 7), 1, .001, .15, (.7, 1.), 1, .2, .3)          # the edge, and single hairs a little across
        c, a = H.bleed(); t_ = grid(s.top(at)); dk = grid(ss(s.edge(at) / .02), 1.); sc_ = grid(scalp) * (1 - .88 * np.clip(cv2.GaussianBlur(H.a.astype(np.float32) / 255 * (c[..., 1] > .27), (0, 0), .6), 0, 1))
        tone = c[..., 0] * (1 - .10 * t_) * (.88 + .12 * dk); write("Hair_Under", tone[::-1], c[::-1, :, 1], c[::-1, :, 2], a[::-1], skin=np.clip(sc_ * .78, 0, 1)[::-1])

# ---------------------------------------------------------------- the sheet of cards
SLOT = {"P%d" % i: (i * 400, 0, 400, 2048) for i in range(4)}; SLOT.update({"M%d" % i: (1600 + i * 380, 0, 380, 2048) for i in range(4)}); SLOT.update({"S%d" % i: (3120 + i * 320, 0, 320, 2048) for i in range(3)})          # x, y, width, height in pixels, y downwards from the root
SLOT.update({"Q%d" % i: (i * 220, 2048, 220, 2048) for i in range(8)}); SLOT.update({"F%d" % i: (1760 + i * 100, 2048, 100, 2048) for i in range(6)}); SLOT.update({("H%d" % i if i < 12 else "T%d" % (i - 12)): (2360 + (i % 4) * 434, 2048 + (i // 4) * 512, 434, 512) for i in range(16)})
#          tufts, strands in each, how wide, where strands start, where they end, pixels, sway, how far a tuft closes towards its tip
KINDS = dict(P=(9, 52, .30, (.0, .10), (.72, 1.), 2, .012, .55), M=(7, 30, .27, (.0, .16), (.62, 1.), 2, .018, .70), S=(5, 9, .26, (.0, .24), (.50, 1.), 2, .022, .6), Q=(1, 40, .36, (.0, .08), (.66, 1.), 3, .030, .88), F=(1, 2, .35, (.0, .05), (.8, 1.), 3, .07, .2), H=(11, 12, .24, (.0, .45), (.45, 1.), 2, .010, .40), T=(22, 1, .05, (.0, .55), (.45, 1.), 2, .012, 0))
def sheet():
    """long straight hair: P dense, M medium, S sparse, Q greasy strands that run together at the tip, F one to three stray hairs; H short hair of the sides: four brown, four mixed, four grey; T single short hairs for the edges"""
    r = RNG(21); H = Paper(RES, RES); t = np.linspace(0, 1, 60); G = np.zeros((RES, RES), np.float32)
    for name, (X0, Y0, w, h) in SLOT.items():
        k, i = name[0], int(name[1:]); n, per, wide, st, en, px, amp, shut = KINDS[k]; V = H.part(X0, Y0, w, h); q = H.k; G[round(Y0 * q):round((Y0 + h) * q), round(X0 * q):round((X0 + w) * q)] = np.linspace(0, 1, round((Y0 + h) * q) - round(Y0 * q))[:, None]; share = (.05, .28, .58)[i // 4] if k == "H" else (.06, .15, .4, .6)[i] if k == "T" else (.03, .05, .09, .05)[i % 4]
        for lay in range(2 if k in "PMH" else 1):          # two passes of tufts, the upper ones thinner and lighter
            C = (r.permutation(n) + r.uniform(.1, .9, n)) / n * .76 + .12 if n > 1 else np.array([.5])
            for c in C:
                T = r.normal(0, .035 if k == "H" else .07) + .05 * lay; hh = r.uniform(.35, .6) + .22 * lay; W = wide * r.uniform(.6, 1.35) * (1 if n == 1 else 1.6 / n ** .5); f1, f2 = r.uniform(1.2, 3.2), r.uniform(4, 9); sway = amp * (np.sin(t * f1 + r.uniform(0, 6.3)) + .35 * np.sin(t * f2 + r.uniform(0, 6.3))) + r.normal(0, .05) * t ** 2 * (k in "HT"); m = max(1, int(per * r.uniform(.65, 1.35) * (.5 if lay else 1))) if k != "F" else i % 3 + 1; close = r.uniform(.55, 1)
                pull = .55 + .45 * ss(t / .45) - shut * ss((t - .25) / .78) if k == "Q" else 1 - shut * close * ss((t - .15) / .85); o = np.clip(r.normal(0, .42, m), -1, 1); o = o[np.argsort(-abs(o) + r.uniform(0, .6, m))]; gr = greys(r, share, m) * (1 if k in "HT" else .72)
                for u, g_ in zip(o, gr):
                    stray = r.random() < .07; x = np.clip(c + W * u * np.maximum(pull, .05) ** (.45 if stray else r.uniform(.6, 1.5) if k == "Q" else 1) * (r.uniform(1, 1.6) if stray else 1) + sway + r.uniform(.001, .006) * np.sin(t * r.uniform(4, 14) + r.uniform(0, 6.3)) * (2 if stray or k == "Q" else 1), .015, .985)
                    a, b = st[0] + (st[1] - st[0]) * r.random() ** (.8 if k == "H" else 1.5), r.uniform(*en); a += .10 * max(0, abs(c - .5) - .22) * (k in "PM") + (k == "H") * .55 * abs(c - .5); b -= (k == "H") * .5 * abs(c - .5) ** 1.3 * r.uniform(.3, 1.2); g = np.linspace(a, b, 60); V.strand(np.stack([np.interp(g, t, x) * w, g * h], 1), .46 + T + r.normal(0, .11) - .14 * u * u + .06 * (k == "F"), hh * (1 - .5 * u * u) + r.normal(0, .09), g_, px if r.random() < .6 else px - 1, .25, .06)
    c, a = H.bleed(); write("Hair_Cards", c[..., 0] + (G - .45) * .12 - .06 * (1 - ss(G / .15)), c[..., 1], c[..., 2], a)
def rect(name, v0=0., v1=1., flip=False):
    """uv corners of a card: (u left, u right, v at the root, v at the tip)"""
    x, y, w, h = SLOT[name]; a, b = (x + 2) / 4096, (x + w - 2) / 4096; y0, y1 = y + 2 + (h - 4) * v0, y + 2 + (h - 4) * v1; return (b, a, 1 - y0 / 4096, 1 - y1 / 4096) if flip else (a, b, 1 - y0 / 4096, 1 - y1 / 4096)

# ---------------------------------------------------------------- shapes
class Shapes:
    def __init__(self): self.co, self.n, self.uv, self.t, self.k = [], [], [], [], 0
    def grid(self, P, N, UV):
        """P, N (rows, columns, 3), UV (rows, columns, 2)"""
        r, c = P.shape[:2]; i = np.arange(r * c).reshape(r, c) + self.k; a, b, d, e = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; t = cat([np.stack([a, b, e], -1).reshape(-1, 3), np.stack([b, d, e], -1).reshape(-1, 3)]); p, n = P.reshape(-1, 3), N.reshape(-1, 3); f = t - self.k; f = (np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]) * n[f[:, 0]]).sum(); self.t.append(t if f > 0 else t[:, [0, 2, 1]]); [q.append(v.reshape(-1, v.shape[-1])) for q, v in ((self.co, P), (self.n, unit(N)), (self.uv, UV))]; self.k += r * c
    def card(self, P, N, w, uv, cols=3, lean=.45, bow=.10, roll=0., face=None):
        """a strip along P with its face towards N, w wide (one number or one per point), rolled about its length. Its normals (face, else N) lean outwards at the edges and its edges bend down, like a bundle of hair, not a slab"""
        P = np.asarray(P, float); m = len(P); w = np.broadcast_to(w, m); T = unit(np.gradient(P, axis=0)); N = unit(N - (N * T).sum(1, keepdims=True) * T); S = np.cross(T, N); ro = np.broadcast_to(roll, m)[:, None]; S, D = S * np.cos(ro) + N * np.sin(ro), N * np.cos(ro) - S * np.sin(ro); a = np.linspace(-1, 1, cols); Q = P[:, None] + S[:, None] * (a[None, :] * w[:, None] / 2)[..., None] - D[:, None] * (a[None, :] ** 2 * w[:, None] * bow)[..., None]; M = (N if face is None else face)[:, None] + S[:, None] * (a * lean)[None, :, None]
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; l /= l[-1]; u0, u1, v0, v1 = uv; self.grid(Q, M, np.stack([np.broadcast_to(u0 + (u1 - u0) * (a + 1) / 2, Q.shape[:2]), np.broadcast_to((v0 + (v1 - v0) * l)[:, None], Q.shape[:2])], -1))
    def out(self): return dict(co=cat(self.co), nrm=cat(self.n), uv=cat(self.uv), tris=cat(self.t).astype(np.int32))
def save(name, d, **k):
    """the standing pose turns the whole hair with the head bone"""
    import stance; A, B = a_pose(), stance.pose(); i = IX["Head"]; M = B.A[i] @ np.linalg.inv(A.A[i]); d = dict(d, co=own(d["co"])); c = d["co"]; R = M / np.cbrt(np.linalg.det(M)); os.makedirs(OUT, exist_ok=True); d = dict(d, stand=(c - A.t[i]) @ M.T + B.t[i], nrm_stand=d["nrm"] @ R.T); np.savez(OUT + "/%s.npz" % name, **{q: v.astype(np.float32) if v.dtype == float else v for q, v in d.items()}, **k); print("%-11s %5d points %5d triangles" % (name, len(c), len(d["tris"])))

# ---------------------------------------------------------------- hair on the head
def under(c):
    s = c.s; p = c.X; i, b, _ = s.B.closest(p); N = unit(s.at(i, b, s.n)); q = p + N * s.under_height(p)[:, None]; v = unit(q - O); j, _, z = s.HB.rays(O + v * .3, -v); e = np.where(j >= 0, .3 - np.where(j >= 0, z, 0), 0) - np.linalg.norm(q - O, axis=1); ear = (p[:, 1] > -.070) & (p[:, 1] < -.008) & (p[:, 2] < 1.750); q = q + v * np.clip(e + .0006, 0, np.where(ear, .0025, .009))[:, None]          # the skull is bridged where the ear begins: the edge comes up to the skin again there, but not over the ear
    save("hair_under", dict(co=q, nrm=unit(s.at(i, b, s.nv)), uv=c.uv, tris=c.t), kind="hair", tex="Hair_Under", alpha=1)
def spread(s, p, h): i, b, _ = s.B.closest(p); return p + unit(s.at(i, b, s.n)) * np.reshape(h, (-1, 1)), unit(s.at(i, b, s.n)), unit(s.at(i, b, s.nv))
def sides(s, G):
    """short hair: small cards, rooted in the under-layer, tips a little off it, each overlapping the next; where the hair thins out only single hairs"""
    r = RNG(31); d = s.d; th, tp = s.thin(s.X), s.top(s.X); l_ = lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    def coat(q, lift, wide, turn, seed, far=1., kind="H", most=3):
        z = r.normal(0, turn, len(q)); P = s.trace(q, s.long(q) * r.uniform(.85, 1.2, len(q)) * far + .003, lambda p, k: .20 * noise3(p * 34, seed) + z, .0012); gr = s.grey(q); gr = gr + r.normal(0, 1, len(q)) * (.02 + .15 * gr); thick = s.thin(q)
        for j, p in enumerate(P):
            if len(p) < 3: continue
            kd = "T" if kind == "T" or r.random() > ss((thick[j] - .66) / .32) else "H"; p, l = even(p, most if l_(p) < .020 else most + 2); t = np.linspace(0, 1, len(p)); h = np.maximum(s.of(p, s.low), .0003) + .0003 + lift * r.uniform(.5, 1.5) * l * t ** .8 - .0016 * np.maximum(t - .6, 0) * (l > .02); P_, N, M = spread(s, p, h); g = int(np.digitize(gr[j], (.18, .36))); G.card(P_, N, wide * r.uniform(.75, 1.25), rect("H%d" % (4 * g + r.integers(4)) if kd == "H" else "T%d" % min(g + r.integers(2), 3), 0, 1, r.random() < .5), cols=2, lean=.25, bow=0, face=M)
    w = (1 - tp) * ss((th - .40) / .40); coat(s.scatter(w, .0070, 32), .07, .0125, .10, 41); coat(s.scatter(w * (th > .8), .0092, 33), .15, .0110, .18, 42); e = (1 - tp) * (th > .02) * ss((1.05 - th) / .2); coat(s.scatter(e, .0066, 34), .12, .0090, .22, 43, .9, "T"); coat(s.scatter((1 - tp) * (th > .7), .0160, 35), .24, .0095, .30, 44, 1.1, "T")
def top(s, G):
    r = RNG(35); tp = s.top(s.X) * (s.d > .0008); u, m = s.part(s.X); d = s.d; wob = lambda n, a, f, sd: (lambda p, k, z=r.normal(0, .5, n): a * noise3(p * f, sd) + a * z)
    def lay(q, kinds, wide, k, turn, seed, rows, far=(.75, 1.1), cols=3, lift=.003, inner=True, start=.010, roll=.15):
        """kinds: sorts of cards to choose from; k: how high in the hair they lie (1 = on top)"""
        P = s.trace(q, np.maximum(s.long(q), .030) * r.uniform(*far, len(q)), wob(len(q), turn, 22, seed), over=.002)
        for p in P:
            low = p[:, 2] < 1.784 + .012 * ss((p[:, 1] + .02) / .04) + r.normal(0, .006); p = p[:low.argmax()] if low.any() and not low[:6].any() else p          # it ends where the short sides begin
            if len(p) < 7: continue
            p, l = even(p, max(4, min(rows, int(len(p) * .0025 / .0085) + 2))); a = np.linspace(0, l, len(p)); t = a / l; lo, hi = s.of(p, s.low), s.of(p, s.vol); e = s.edge(p[:1])[0]; root = 0 if (not inner or e < .006) else .8; f = root + (1 - root) * (1 - np.exp(-a / start)); h = np.maximum(hi * r.uniform(*k), lo + .0010) * f + lift * r.uniform(-.4, 1.) * t ** 2 + .0012 * np.sin(a * r.uniform(40, 90) + r.uniform(0, 6.3)) * ss(t / .2); h = np.maximum(h, (lo + .0004) * np.minimum(f * 1.3, 1)); P_, N, M = spread(s, p, h); kd = kinds[r.integers(len(kinds))]; n = {"P": 4, "M": 4, "S": 3, "Q": 8, "F": 6}[kd]
            G.card(P_, N, wide * r.uniform(.7, 1.3) * np.interp(t, [0, .2, .55, 1], [.40, 1, .9, .5]), rect(kd + str(r.integers(n)), 0, 1, r.random() < .5), cols=cols, lean=.50, bow=.14, roll=roll * r.normal() * ss(t / .4), face=M)
    near = lambda w, gap, sd: s.scatter(np.clip(w, 0, 1), gap, sd)
    lay(near(tp * (d > .004) * (d < .011), .0072, 51), "PM", .0140, (.75, 1.0), .20, 61, 11, (.85, 1.1), inner=False, start=.011); lay(near(tp * (d < .005), .0062, 58), "SQM", .0095, (.80, 1.08), .30, 68, 11, (.7, 1.1), 2, inner=False, start=.011); lay(near(tp, .0125, 52), "PM", .0155, (.60, .85), .22, 62, 10)
    lay(near((u > .0028) * (u < .0085) * (m > .15) * (d > .007), .0078, 53), "PM", .0140, (.80, 1.0), .18, 63, 10, (.8, 1.05), inner=False, start=.014); lay(near((u < -.0028) * (u > -.0080) * (m > .15) * (d > .003), .0070, 54), "PM", .0120, (.85, 1.05), .18, 64, 6, (.9, 1.2), inner=False, start=.007, lift=.001)
    lay(near(tp, .0120, 55), "MQQ", .0110, (.85, 1.10), .26, 65, 10, cols=2, lift=.005, roll=.3); lay(near(tp, .0150, 56), "QS", .0095, (.95, 1.20), .34, 66, 9, cols=2, lift=.007, roll=.4); lay(near(tp * (d < .007), .0085, 57), "QF", .0060, (.85, 1.15), .40, 67, 9, (.6, 1.1), 2, .005, False, .009)
def loose(s, G):
    """strands that have fallen over the forehead to his right, tufts at the crown, stray hairs"""
    r = RNG(51)
    def off(p, gap):
        for _ in range(3): i, b, _ = s.HB.closest(p); c = np.einsum("nk,nkb->nb", b, s.HX[s.Ht[i]]); n = unit(np.einsum("nk,nkb->nb", b, s.Hn[s.Ht[i]])); e = ((p - c) * n).sum(1); p = p + n * np.maximum(gap - e, 0)[:, None]
        return p, n
    def front(x, z, gap): p = np.array([(x, -.4, z)]); q = p + (0, s.HB.rays(p, np.array([(0., 1, 0)]))[2][0], 0); i, b, _ = s.HB.closest(q); return tuple((q + unit(np.einsum("nk,nkb->nb", b, s.Hn[s.Ht[i]])) * gap)[0])
    for pts, slots, wide in (([(.010, 1.829, .001), (.005, 1.837, .011), (-.007, 1.835, .017), (-.019, 1.822, .015), (-.028, 1.804, .010), (-.0335, 1.785, .0065), (-.0360, 1.769, .0048), (-.0355, 1.7595, .0042)], "Q0 Q3 Q5 F1", .0120), ([(.004, 1.829, .001), (-.002, 1.837, .010), (-.014, 1.834, .015), (-.026, 1.820, .013), (-.036, 1.802, .009), (-.043, 1.786, .006)], "Q5 Q1 F4", .0084),
                             ([(.021, 1.830, .001), (.015, 1.838, .012), (.003, 1.836, .018), (-.006, 1.824, .016), (-.0125, 1.809, .011), (-.0155, 1.796, .0080)], "F2", .0070), ([(-.019, 1.829, .001), (-.027, 1.834, .009), (-.039, 1.826, .011), (-.0490, 1.810, .0085), (-.0580, 1.798, .0068), (-.0640, 1.788, .0055)], "Q6 Q2 F5", .0086), ([(.001, 1.828, .001), (-.004, 1.835, .010), (-.015, 1.831, .015), (-.0235, 1.819, .012), (-.0285, 1.808, .009)], "F0", .0062), ([(.014, 1.829, .001), (.010, 1.836, .010), (.001, 1.833, .016), (-.0045, 1.820, .013), (-.0060, 1.803, .009), (-.0040, 1.788, .007)], "F1", .0050)):
        q = spline(*[front(*p) for p in pts], n=60); q = even(q, 13)[0]; t = np.linspace(0, 1, 13)
        for j, k in enumerate(slots.split()): z = r.uniform(0, 99, 3); d = np.stack([noise3(np.c_[t * 1.6, t * 0, t * 0] + z + c * 7, 60 + c) for c in range(3)], 1) * (.0016 + .0014 * j) * (.3 + 1.3 * t[:, None]); p, N = off(q + d, np.interp(t, [0, .12, .5, 1], [.0004, .004, .0060, .0030]) + .0006 * j); _, _, M = spread(s, p, 0 * t); G.card(p[: 13 - 2 * (j % 2)], N[: 13 - 2 * (j % 2)], wide * (1 if k[0] == "Q" else .8) * np.interp(t, [0, .2, .6, 1], [.8, 1, .8, .45])[: 13 - 2 * (j % 2)], rect(k, 0, .9, j % 2 == 1), cols=2, lean=.5, bow=.05, roll=r.normal(0, .35), face=M[: 13 - 2 * (j % 2)])
    for a, l, h, w, n in ((40, .032, .001, .0070, 3), (105, .032, .008, .0065, 3), (150, .034, .006, .0070, 2), (195, .030, .004, .0065, 3), (350, .030, .0005, .0070, 2)):          # tufts where the whorl pushes the hair up
        g = np.radians(a); q = s.at(*s.near((CROWN + np.array([np.cos(g), np.sin(g), 0]) * r.uniform(.006, .016))[None])[:2]); t = np.linspace(0, 1, 7)
        for j in range(n): p = s.trace(q + r.normal(0, .0016, (1, 3)), np.array([l * r.uniform(.8, 1.1)]), lambda q, k: np.array([.15 + .1 * j]))[0]; p = even(p, 7)[0]; P_, N, _ = spread(s, p, s.of(p, s.low) + h * r.uniform(.7, 1.15) * t ** 1.3); G.card(P_, N, w * np.interp(t, [0, .3, 1], [.9, 1, .4]), rect("QMS"[j] + str(r.integers(3)), 0, 1, r.random() < .5), cols=2, lean=.4, bow=.05, roll=r.normal(0, .4))          # with normals of their own: seen from behind, the shared ones would turn them black
    q = cat([s.scatter(s.top(s.X) * s.thin(s.X), .0210, 71), s.scatter((s.d > .02) * (1 - s.top(s.X)) * (s.X[:, 2] > 1.80), .0300, 72)]); z = r.normal(0, .5, len(q)); P = s.trace(q, np.clip(s.long(q) * r.uniform(.6, 1.1, len(q)), .022, 1), lambda p, k: z + .5 * noise3(p * 20, 73))
    for p in P:          # single hairs that stand off
        if len(p) < 6: continue
        p, l = even(p, 8); t = np.linspace(0, 1, 8); h = r.uniform(.002, .008) * min(1, l / .05); P_, N, M = spread(s, p, s.of(p, s.vol) * .9 + (np.sin(t * np.pi) * h if r.random() < .5 else t ** 1.6 * h * 1.3)); G.card(P_, N, .0045, rect("F%d" % r.integers(6), 0, 1, r.random() < .5), cols=2, lean=.3, bow=0, roll=r.normal(0, .5), face=M)
if __name__ == "__main__":
    todo = sys.argv[1:] or ("tex", "geo"); s = Scalp(); c = Cap(s); y = np.linspace(-.118, .005, 60); np.savez(HERE + "/cache/hairline.npz", line=s.line, soft=s.soft, part=s.at(*s.near(np.c_[parting(y), y, 0 * y + 1.84])[:2]))          # for whoever paints the scalp's shadow on the skin
    if "sheet" in todo or "tex" in todo: sheet()
    if "under" in todo or "tex" in todo: c.paint()
    if "geo" in todo: o = dict(kind="hair", tex="Hair_Cards", alpha=1); under(c); G = Shapes(); top(s, G); loose(s, G); save("hair_top", G.out(), **o); G = Shapes(); sides(s, G); save("hair_sides", G.out(), **o)
