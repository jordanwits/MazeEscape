"""The nurse's hair: put up in a hurry hours ago. A messy bun high on the back of the crown with a ballpoint pen through it, a loose parting, slack hair over the skull and locks that have come out round the face.
Hair takes the shortest way over the skull to where it is tied, so the flow field is the gradient of the geodesic distance to the tie, inside a hairline that runs round the ears; near the forehead it is brushed back and to both sides of the parting.
Everything follows that field: the strands painted into the closed cap (own 4096 map, one strand after the other), the cards above it in three layers, thin cards that grow out of the skin along the hairline.
The bun is a cushion with thick locks wound round it, with cards, loops and ends on them. A lock of several cards hangs before each ear down to the jaw, thin strands fall over the outer forehead, more at ears and nape, all pushed off the skin.
All of it is rigid on the head bone.   python hair.py [tex] [geo]   (both if none is named; HAIR_OUT / HAIR_TEX = other folders for trials)
Writes cache/final/hair_cap.npz, hair_cards.npz, hair_bun.npz, hair_pen.npz and ../textures/nurse/Hair_Cap_*.png, Hair_Cards_*.png; about 19,800 triangles"""
import sys, os
import numpy as np, scipy.sparse as sp, cv2
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree
from body import HERE, IX, a_pose, tris_of, kit
from sculpt import ss, noise3
from tailor import inside, spline
cv2.setNumThreads(3)
OUT = os.environ.get("HAIR_OUT") or HERE + "/cache/final"; TEX = os.environ.get("HAIR_TEX") or HERE + "/../textures/nurse"; RNG = np.random.default_rng
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
O = np.array([0, -.045, 1.765])          # middle of the skull; the scalp is star-shaped seen from here. All in metres in the A-pose
LINE = [(0, -.134, 1.8125), (.018, -.132, 1.8155), (.035, -.127, 1.8150), (.049, -.121, 1.8080), (.060, -.1155, 1.7950), (.067, -.112, 1.780), (.0725, -.108, 1.766), (.076, -.099, 1.751), (.0775, -.088, 1.739), (.0775, -.080, 1.728), (.077, -.0745, 1.7195), (.077, -.0695, 1.7195),
        (.078, -.0660, 1.725), (.079, -.0625, 1.733), (.081, -.055, 1.7425), (.082, -.042, 1.7465), (.081, -.030, 1.741), (.080, -.0225, 1.727), (.077, -.020, 1.708), (.071, -.020, 1.692), (.064, -.012, 1.680), (.054, 0, 1.672), (.040, .010, 1.668), (.022, .016, 1.6655), (0, .019, 1.668)]
TIE = (.008, .019, 1.829)
SRGB = np.array([(24, 15, 11), (56, 37, 27), (96, 66, 47)], float) / 255          # gaps and roots, the hair, its light ends

# ---------------------------------------------------------------- the skull without ears, and which way the hair lies on it
def icosphere(k):
    g = (1 + 5 ** .5) / 2; v = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]; v = unit(np.array(v, float))
    t = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(k):
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, i = np.unique(e, axis=0, return_inverse=True); i = i.ravel() + len(v); v = np.concatenate([v, unit(v[u].sum(1))]); a, b, c = i.reshape(3, -1); t = np.concatenate([np.stack(q, 1) for q in ((t[:, 0], a, c), (t[:, 1], b, a), (t[:, 2], c, b), (a, b, c))])
    return v, t.astype(np.int32)
def head():
    """the bare head in the A-pose, ears and all"""
    d = np.load(HERE + "/cache/base_L2.npz"); P = a_pose(); i = IX["Head"]; X = d["co"].astype(float) @ P.A[i].T + P.t[i]; t = tris_of(d); t = t[X[t][:, :, 2].min(1) > 1.52]; u, inv = np.unique(t, return_inverse=True); return X[u], inv.reshape(-1, 3).astype(np.int32)
def laplace(X, t):
    """cotangent weights and areas of a mesh"""
    n = len(X); I, J, V = [], [], []
    for k in range(3): a, b, c = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]; u, v = X[b] - X[a], X[c] - X[a]; w = .5 * (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12); w = np.maximum(w, 1e-4); I += [b, c]; J += [c, b]; V += [w, w]
    W = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)); A = np.linalg.norm(np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]), axis=1) / 6; return sp.diags(np.asarray(W.sum(1)).ravel()) - W, np.bincount(t.ravel(), np.repeat(A, 3), n)
class Scalp:
    def __init__(self):
        self.HX, self.Ht = head(); self.HB = kit.BVH(self.HX, self.Ht); self.Hn = kit.vertex_normals(self.HX, self.Ht); D, t = icosphere(6); r = self.HB.rays(np.broadcast_to(O, D.shape), D)[2]; r = np.where(np.isfinite(r), np.clip(r, .03, .19), .1); p = O + D * r[:, None]          # from within: from outside a ray to the nape would stop at the shoulders
        q = np.stack([p[:, 1], p[:, 2]], 1); ear = (abs(p[:, 0]) > .066) & (((q - (-.047, 1.706)) / (.029, .042)) ** 2).sum(1).__lt__(1); L, A = laplace(D, t); w = np.where(ear, 0., 1e3); r = splu((L @ sp.diags(1 / A) @ L * 1e-3 + sp.diags(w * A)).tocsc()).solve(w * A * r)          # bridges the ears with the smoothest surface
        self.X = X = O + D * r[:, None]; self.t = t; self.n = kit.vertex_normals(X, t); self.B = kit.BVH(X, t); f = lambda m: [(-x, y, z) for x, y, z in LINE[1:-1]] if m else LINE; c = np.array(f(0) + f(1)[::-1]); c = np.concatenate([c, c[:1]]); c = spline(*c, n=900)[:-1]
        c[:, 2] += .0022 * noise3(c * 70, 5) + .0014 * noise3(c * 190, 6); c[:, 1] += .0020 * noise3(c * 75, 7); self.line = self.at(*self.near(O + unit(c - O) * .1)[:2]); self.poly = self.flat(self.line); self.tree = cKDTree(self.line); self.d = self.edge(X)          # how far inside the hairline
        self.tie = self.at(*self.near(np.array([TIE]))[:2])[0]; self.flow()
    def flat(self, p):
        """azimuthal map of the skull about a point at the top of its back"""
        v = unit(p - O); s = .5 ** .5; a = np.arccos(np.clip(v @ (0, s, s), -1, 1)); q = np.stack([v[:, 0], v @ (0, s, -s)], 1); return q * (a / np.maximum(np.sin(a), 1e-9))[:, None]
    def edge(self, p): d = self.tree.query(p)[0]; return np.where(inside(self.poly, self.flat(p)), d, -d)
    def near(self, p):
        """the surface point on the ray from the middle of the head"""
        v = unit(p - O); return self.B.rays(O + v * .3, -v)
    def part(self, p):
        """the loose parting: how far to her left of it a point lies, and how much it counts there (1 at the forehead, 0 on the crown)"""
        a = ss((-.020 - p[:, 1]) / .075); return p[:, 0] - (.011 + .010 * a + .0022 * np.sin(p[:, 1] * 95)), a * ss((p[:, 2] - 1.785) / .025)
    def at(self, i, b, a=None): return np.einsum("nk,nk...->n...", b, (self.X if a is None else a)[self.t[i]])
    def flow(self):
        """geodesic distance to the tie by the heat method, only through hair"""
        m = (self.d[self.t] > -.004).all(1); t = self.t[m]; u, inv = np.unique(t, return_inverse=True); t = inv.reshape(-1, 3); X = self.X[u]; L, A = laplace(X, t); src = (np.linalg.norm(X - self.tie, axis=1) < .004) * 1.; h = splu((sp.diags(A) + 2.5e-5 * L).tocsc()).solve(src)
        n = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]); a2 = np.linalg.norm(n, axis=1, keepdims=True); n /= a2; lh = np.log(np.maximum(h, 1e-300)); G = sum(lh[t[:, k]][:, None] * np.cross(n, X[t[:, (k + 2) % 3]] - X[t[:, (k + 1) % 3]]) for k in range(3)); g = -unit(G); div = np.zeros(len(X))
        for k in range(3): e = np.cross(n, X[t[:, (k + 2) % 3]] - X[t[:, (k + 1) % 3]]) / a2; div += np.bincount(t[:, k], (e * g).sum(1) * a2[:, 0] / 2, len(X))
        phi = splu((L + sp.diags(np.full(len(X), 1e-9))).tocsc()).solve(div - div.mean()); phi = phi * np.sign(phi[self.d[u] > .05].mean() - phi[src > 0].mean()); phi -= phi[src > 0].min(); G = sum(phi[t[:, k]][:, None] * np.cross(n, X[t[:, (k + 2) % 3]] - X[t[:, (k + 1) % 3]]) for k in range(3)) / a2
        F = np.zeros((len(X), 3)); [np.add.at(F, t[:, k], -G * a2) for k in range(3)]; F = unit(F); near = cKDTree(X).query(self.X)[1]; self.phi = phi[near]; F = F[near]; L_, A_ = laplace(self.X, self.t); D = sp.diags(1 / np.maximum(-(L_ - sp.diags(L_.diagonal())).sum(1).A1, 1e-9)) @ -(L_ - sp.diags(L_.diagonal()))
        n = np.cross(self.X[self.t[:, 1]] - self.X[self.t[:, 0]], self.X[self.t[:, 2]] - self.X[self.t[:, 0]]); g = sum(self.d[self.t[:, k]][:, None] * np.cross(n, self.X[self.t[:, (k + 2) % 3]] - self.X[self.t[:, (k + 1) % 3]]) for k in range(3)); E = np.zeros_like(self.X); [np.add.at(E, self.t[:, k], g) for k in range(3)]
        for _ in range(40): E = .5 * E + .5 * (D @ E)
        w = 1.7 * np.exp(-np.maximum(self.d, 0) / .030) * ss((self.X[:, 2] - 1.755) / .045) * ss((-.045 - self.X[:, 1]) / .03); F = F + unit(E) * w[:, None]          # brushed straight back from the forehead; the shortest way alone would run along the hairline there
        u, m = self.part(self.X); F[:, 0] += np.tanh(u / .005) * 1.5 * m * np.exp(-abs(u) / .05)
        for _ in range(12): F = .5 * F + .5 * (D @ F)
        self.F = unit(F - (F * self.n).sum(1, keepdims=True) * self.n)
    def trace(self, q, turn=None, step=.0025, most=135, stop=.012):
        """walks from the points q with the flow to the tie; turn(q, k) = how far to stray from it, radians. Returns a list of paths"""
        P = [q]; go = np.ones(len(q), bool); n = np.ones(len(q), int)
        for k in range(most):
            i, b, _ = self.B.closest(q); N = unit(self.at(i, b, self.n)); f = self.at(i, b, self.F); go &= self.at(i, b, self.phi) > stop
            if turn is not None: a = turn(q, k)[:, None]; f = f * np.cos(a) + np.cross(N, f) * np.sin(a)
            q = q + unit(f - (f * N).sum(1, keepdims=True) * N) * step * go[:, None]; i, b, _ = self.B.closest(q); q = self.at(i, b); P.append(q); n += go
        P = np.stack(P, 1); return [p[:max(k, 2)] for p, k in zip(P, n)]
    def cover(self, p):
        """thickness of the cap over the skin: nothing at the hairline, then slack hair, 12 to 20 mm, in uneven lumps that run towards the tie; tighter at the nape, sunk in along the parting"""
        i, b, _ = self.B.closest(p); d = self.edge(p); f = self.at(i, b, self.phi); u, m = self.part(p); o = unit(self.tie - O); v = unit(p - O); v = unit(v - (v @ o)[:, None] * o)
        slack = ss(d / .040) * (.25 + .75 * ss((f - .02) / .06)) * (.35 + .65 * ss((p[:, 2] - 1.70) / .05)) * np.maximum(.0072 + .0054 * noise3(p * 17, 10) + .0046 * noise3(v * 3 + f[:, None] * (5, 0, 0), 9) * (1 - .6 * m), .002)
        return (.0006 + .0058 * ss(d / .036) + .0030 * ss((d - .03) / .05) + .0045 * ss((.075 - f) / .06) * ss(d / .03) + .0009 * noise3(p * 42, 8) * ss(d / .02) + slack) * (1 - .6 * m * np.exp(-(u / .0075) ** 2))
def even(P, m):
    """path of any number of points -> m points, evenly spaced; and its length"""
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, l[-1], m); return np.stack([np.interp(t, l, P[:, k]) for k in range(P.shape[1])], 1), l[-1]

# ---------------------------------------------------------------- strands on paper
def ramp(t): t = np.clip(t, 0, 1)[..., None] * 2; return np.where(t < 1, SRGB[0] + (SRGB[1] - SRGB[0]) * t, SRGB[1] + (SRGB[2] - SRGB[1]) * (t - 1)).astype(np.float32)
class Paper:
    """an 8-bit sheet with the channels tone, height and how smooth; a second one for how much is covered. One strand is drawn over the other"""
    def __init__(self, W, H): self.im = np.zeros((H, W, 3), np.uint8); self.a = np.zeros((H, W), np.uint8)
    def strand(self, p, tone, high, slick, w, tip, root):
        """p (n,2) pixels. Towards tip and root (as fractions of the length) it thins out to one pixel"""
        q = np.round(p * 16).astype(np.int32)[:, None]; n = len(q); c = tuple(int(np.clip(v, 0, 1) * 255) for v in (tone, high, slick)); k = [(0, n, 1)] + ([(int(n * root), n - int(n * tip), w)] if w > 1 else [])
        for a, b, w_ in k: 
            if b - a > 1: cv2.polylines(self.im, [q[a:b]], False, c, w_, cv2.LINE_AA, 4); cv2.polylines(self.a, [q[a:b]], False, 255, w_, cv2.LINE_AA, 4)
    def bleed(self):
        """carries the colours on beyond the strands, so no background shows along their edges in the distance"""
        a = self.a.astype(np.float32) / 255; c = self.im.astype(np.float32) / 255; g, w = c * a[..., None], a.copy(); out = np.zeros_like(c); have = np.zeros_like(a)
        for s in (1.2, 4, 16, 64):
            z = min(1, 4 / s); G, Wt = (cv2.GaussianBlur(cv2.resize(q, None, fx=z, fy=z, interpolation=cv2.INTER_AREA), (0, 0), s * z) for q in (g, w)); G, Wt = (cv2.resize(q, a.shape[::-1], interpolation=cv2.INTER_LINEAR) for q in (G, Wt)); m = np.clip(Wt * 12, 0, 1) * (1 - have); out += (G / np.maximum(Wt, 1e-4)[..., None]) * m[..., None]; have += m
        out += (1 - have)[..., None] * (.4, .3, .5); return c * a[..., None] + out * (1 - a[..., None]), a
def slopes(h, soft): h = cv2.GaussianBlur(h, (0, 0), soft); return cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8
def write(name, tone, high, slick, alpha, fine=2.4, broad=(9., 5.)):
    """height -> normal map (green up), gaps between strands -> occlusion. Hardly any smoothness: at .4 the light from behind turned the sides of the head white"""
    gx, gy = slopes(high, .8); bx, by = slopes(high, broad[0]); nx, ny = -(gx * fine + bx * broad[1] * 2), (gy * fine + by * broad[1] * 2); l = np.hypot(nx, ny); k = np.tanh(l * 1.0) / np.maximum(l, 1e-6); nx, ny = nx * k, ny * k; n = np.stack([nx, ny, np.sqrt(np.maximum(1 - nx * nx - ny * ny, .15))], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    low = np.clip((cv2.GaussianBlur(high, (0, 0), 7) - high) * 1.6 + (.42 - high) * .5, 0, 1); occ = 1 - .75 * low; c = ramp(tone * (1 - .35 * low)); u8 = lambda v: np.clip(v * 255 + .5, 0, 255).astype(np.uint8); os.makedirs(TEX, exist_ok=True)
    cv2.imwrite("%s/%s_BaseColor.png" % (TEX, name), np.dstack([u8(c[..., ::-1]), u8(alpha)])); cv2.imwrite("%s/%s_Normal.png" % (TEX, name), u8(n[..., ::-1] * .5 + .5)); s = .05 + .12 * slick - .05 * low; cv2.imwrite("%s/%s_MOS.png" % (TEX, name), np.dstack([u8(s * 0), u8(occ), u8(s * 0), u8(s)]))

# ---------------------------------------------------------------- cap
def arap(X, t, uv, rounds=40):
    """relaxes a flat map until its triangles keep their shape and size as well as they can"""
    e1, e2 = X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]; l = np.linalg.norm(e1, axis=1); x = e1 / l[:, None]; q = np.zeros((len(t), 3, 2)); q[:, 1, 0] = l; q[:, 2, 0] = (e2 * x).sum(1); q[:, 2, 1] = np.linalg.norm(np.cross(x, e2), axis=1); w = np.zeros((len(t), 3))
    for k in range(3): a, b, c = q[:, k], q[:, (k + 1) % 3], q[:, (k + 2) % 3]; u, v = b - a, c - a; w[:, k] = np.maximum(.5 * (u * v).sum(1) / np.maximum(abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-12), .02)          # weight of the edge opposite corner k
    n = len(X); I, J = np.concatenate([t[:, (k + 1) % 3] for k in range(3)]), np.concatenate([t[:, (k + 2) % 3] for k in range(3)]); W = sp.csr_matrix((np.r_[w.T.ravel(), w.T.ravel()], (np.r_[I, J], np.r_[J, I])), (n, n)); L = sp.diags(np.asarray(W.sum(1)).ravel() + 1e-6) - W; lu = splu(L.tocsc())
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
    def __init__(self, s, gap=.0072, margin=.0125):          # the margin beyond the hairline is see-through; too narrow and the corners of its triangles bite into the hair at the ears
        r = RNG(3); X = s.X; pool = np.nonzero(s.d > -margin)[0]; pool = pool[r.permutation(len(pool))]; g = np.where(s.d[pool] < .010, gap * .70, gap); p = X[pool]; tr = cKDTree(p); gone = np.zeros(len(p), bool); keep = []
        for i in range(len(p)):
            if not gone[i]: keep.append(i); gone[tr.query_ball_point(p[i], g[i])] = True
        p = p[keep]; uv = s.flat(p); t = Delaunay(uv).simplices; c = O + unit(p[t].mean(1) - O) * .1; e = np.max([np.linalg.norm(p[t[:, k]] - p[t[:, k - 1]], axis=1) for k in range(3)], 0); t = t[(s.edge(c) > -margin) & (e < gap * 3.2)]; f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); t[(f * (p[t[:, 0]] - O)).sum(1) < 0] = t[(f * (p[t[:, 0]] - O)).sum(1) < 0][:, [0, 2, 1]]; u, inv = np.unique(t, return_inverse=True); p, uv = p[u], uv[u]; t = inv.reshape(-1, 3)
        uv = arap(p, t, uv * .095); lo, hi = uv.min(0), uv.max(0); self.k = .985 / (hi - lo).max(); self.uv = (uv - (lo + hi) / 2) * self.k + .5; self.X, self.t = p, t.astype(np.int32); self.B = kit.BVH(p, self.t); self.s = s; a = lambda q: np.linalg.norm(q, axis=1); T = lambda q: a(np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])); st = T(np.c_[self.uv, 0 * self.uv[:, :1]]) / self.k ** 2 / T(p); print("cap", len(p), len(t), "area in the map / area on the head", np.percentile(st, (2, 50, 98)).round(2), "%.0f mm across" % (1000 / self.k))
    def to_uv(self, p): i, b, _ = self.B.closest(p); return np.einsum("nk,nkb->nb", b, self.uv[self.t[i]])
    def paint(self, R=4096):
        """clumps along the flow, each a bundle of strands; those that start at the front hairline lie on top. Fine single hairs last, a little across"""
        s, r = self.s, RNG(11); H = Paper(R, R); mm = self.k * R / 1000; ph = s.phi
        im, tid = kit.raster(self.uv[self.t], np.concatenate([self.X[self.t], s.edge(self.X)[self.t][..., None]], 2), 1024, 1024); im, tid = im[::-1].copy(), tid[::-1]; at = im[..., :3].reshape(-1, 3).astype(float); d = np.full(len(at), -1.); on = tid.ravel() >= 0; d[on] = s.edge(at[on]); im[..., 3] = d.reshape(1024, 1024); n = noise3(at * 420, 3) * .5 + noise3(at * 130, 4) * .5; under = (tid.ravel() >= 0) & (d + .0050 * n > .0095); H.a = cv2.resize((under * 255).astype(np.uint8).reshape(1024, 1024), (R, R), interpolation=cv2.INTER_LINEAR); H.im[:] = (30, 0, 60)          # dark ground under the strands: no skin shows between them, except along the hairline
        def bundles(q, turn, per, wide, tone, high, w, start, tip=.06):
            P = s.trace(q, turn); order = r.permutation(len(P)); order = order[np.argsort([len(P[i]) + 14 * r.random() for i in order])]
            for i in order:
                p, l = even(P[i], max(6, len(P[i]) // 2))
                if s.edge(p).min() < -.0060: continue          # strayed off round the ear
                u = self.to_uv(p) * R; g = unit(np.gradient(u, axis=0)); side = np.stack([-g[:, 1], g[:, 0]], 1); a = np.linspace(0, l, len(p)); left = l - a; c = np.clip(((left + .012) / .13), .16, 1) ** .7; k = max(1, int(per * r.uniform(.6, 1.4))); W = wide * r.uniform(.5, 1.5); o = np.clip(r.normal(0, .36, k), -1, 1); o = o[np.argsort(-abs(o) + r.uniform(0, .5, k))]; T = r.normal(0, tone); hh = r.uniform(*high)
                f = r.uniform(18, 60, k); f0 = r.uniform(0, 6.3, k); am = r.uniform(.0001, .0005, k)
                for j in range(k):
                    z = (o[j] * W * c + am[j] * np.sin(a * f[j] + f0[j]) * c)[:, None] * mm * 1000 * side; b = int(np.searchsorted(a, start * r.random() ** 1.5)); e = len(p) if r.random() < .8 else int(len(p) * r.uniform(.55, 1)); x = u + z
                    if e - b > 3: H.strand(x[b:e], .46 + T + r.normal(0, .10) - .16 * o[j] ** 2, hh * (1 - .55 * o[j] ** 2) + r.normal(0, .09), r.random(), w if r.random() < .75 else 1, tip, .10)
        wob = lambda m, amp, f, sd: (lambda q, k, z=RNG(sd).uniform(0, 99, (m, 3)): amp * noise3(q * f + z, sd))
        deep = np.nonzero(s.d > .004)[0]; far = deep[s.phi[deep] > np.percentile(s.phi[deep], 62)]; n = 640; inner = s.X[np.r_[r.choice(deep, 400, replace=False), r.choice(far, n - 400, replace=False)]]; bundles(inner, wob(n, .28, 28, 1), 52, .0066, .07, (.35, .6), 2, .055)
        n = 1000; edge = s.line[r.choice(len(s.line), n)]; edge = s.at(*s.near(edge + r.normal(0, .0013, edge.shape))[:2]); bundles(edge, wob(n, .20, 26, 2), 28, .0050, .09, (.45, .85), 2, .022)
        u, m = s.part(s.X); q = s.X[r.choice(np.nonzero((abs(u) < .0035) & (m > .15) & (s.d > .003))[0], 320)]; bundles(q, wob(320, .16, 26, 5), 24, .0046, .08, (.45, .8), 2, .012)          # from the parting to both sides
        n = 1500; q = s.line[r.choice(len(s.line), n)]; q = s.at(*s.near(q + r.normal(0, .0026, q.shape))[:2]); bundles(q, wob(n, .40, 40, 3), 3, .0022, .07, (.6, .9), 1, .010, .3)
        q = s.X[r.choice(np.nonzero(s.d > .003)[0], 1700)]; bundles(q, wob(1700, .45, 22, 4), 1, .001, .16, (.7, 1.), 1, .004, .3)
        c, a = H.bleed(); at = cv2.resize(im, (R, R), interpolation=cv2.INTER_LINEAR); f = s.at(*s.B.closest(im[..., :3].reshape(-1, 3).astype(float))[:2], s.phi).reshape(1024, 1024).astype(np.float32); f = cv2.resize(f, (R, R)); dd = at[..., 3]; a = np.maximum(a, .44 * ss((dd + .0015) / .0110) * (dd > -.006)); u, m = s.part(im[..., :3].reshape(-1, 3).astype(float)); u = cv2.resize((m * np.exp(-(u / .0028) ** 2)).reshape(1024, 1024).astype(np.float32), (R, R)); tone = c[..., 0] * (1 - .5 * u) * (.80 + .20 * ss(dd / .03)) * (.55 + .45 * ss((f - .018) / .035)); write("Hair_Cap", tone[::-1], c[::-1, :, 1], c[::-1, :, 2], a[::-1])          # the faint ground along the hairline stays under one half: gone where alpha is cut, a soft shade of roots where it is blended

# ---------------------------------------------------------------- the sheet of cards
SHEET = 4096; W3 = 341
SLOT = {k + str(i): (x * W3, 0, W3, 2048) for x, (k, i) in enumerate([(k, i) for k in "DMS" for i in range(3)])}; SLOT["L0"] = (9 * W3, 0, 3 * W3, 2048)          # x, y, width, height in pixels, y downwards from the root
SLOT.update({"H%d" % i: ((i % 4) * W3, 2048 + (i // 4) * 1024, W3, 1024) for i in range(5)}); SLOT.update({"E%d" % i: (((i + 5) % 4) * W3, 2048 + ((i + 5) // 4) * 1024, W3, 1024) for i in range(3)}); SLOT.update({"W%d" % i: (4 * W3 + i * 300, 2048, 300, 2048) for i in range(6)}); SLOT.update({"F%d" % i: (4 * W3 + 1800 + i * 150, 2048, 150, 2048) for i in range(6)})
def sheet():
    """D dense, M medium, S sparse, L closed all round for the locks of the bun; short: H grows out of the skin, E frayed ends; narrow: W hanging wisps that run together at the tip, F one to three stray hairs"""
    r = RNG(21); H = Paper(SHEET, SHEET); G = np.zeros((SHEET, SHEET), np.float32); t = np.linspace(0, 1, 60)
    kinds = dict(D=(9, 66, .30, (.0, .26), (.72, 1.), 2), M=(8, 26, .26, (.0, .28), (.66, 1.), 2), S=(7, 7, .24, (.0, .24), (.55, 1.), 2), L=(26, 90, .42, (-.1, -.05), (1.05, 1.1), 2), H=(11, 8, .30, (.0, .45), (.60, 1.), 2), E=(6, 40, .30, (-.02, .03), (.50, 1.), 2), W=(1, 30, .30, (.0, .04), (.62, 1.), 3), F=(1, 2, .35, (.0, .05), (.8, 1.), 3))
    for name, (X0, Y0, w, h) in SLOT.items():
        k = name[0]; n, per, wide, st, en, px = kinds[k]; V = Paper(1, 1); V.im, V.a = H.im[Y0:Y0 + h, X0:X0 + w], H.a[Y0:Y0 + h, X0:X0 + w]; G[Y0:Y0 + h, X0:X0 + w] = np.linspace(0, 1, h)[:, None]
        if k == "L": V.im[:] = (45, 20, 70); V.a[:] = 255
        for lay in range(2 if k in "DLE" else 1):          # two passes of clumps, the upper ones thinner and lighter
            C = (r.permutation(n) + r.uniform(.1, .9, n)) / n * (1 if k == "L" else .74) + (0 if k == "L" else .13); C = C if n > 1 else np.array([.5])
            for c in C:
                T = r.normal(0, .07) + .06 * lay; hh = r.uniform(.35, .6) + .22 * lay; W = wide * r.uniform(.6, 1.35) * (1 if n == 1 else 1.6 / n ** .5); a1, a2, f1, f2 = r.uniform(.008, .03), r.uniform(.003, .010), r.uniform(1.5, 4), r.uniform(6, 12); sway = a1 * np.sin(t * f1 + r.uniform(0, 6.3)) + a2 * np.sin(t * f2 + r.uniform(0, 6.3)); m = max(1, int(per * r.uniform(.65, 1.35) * (.5 if lay else 1))) if k != "F" else int(name[1]) % 3 + 1
                pull = {"W": np.interp(t, [0, .25, .7, 1], [.16, 1, .55, .10]), "E": np.interp(t, [0, .5, 1], [1, .9, .22]), "F": 0 * t + 1}.get(k, 1 - .3 * ss(t))
                o = np.clip(r.normal(0, .42, m), -1, 1); o = o[np.argsort(-abs(o) + r.uniform(0, .6, m))]
                for u in o:
                    stray = r.random() < (.12 if k in "WE" else .05); q = pull ** (.35 if stray else 1); x = c + W * u * q * (1.5 if stray else 1) + sway * (1 if k != "F" else 2.5) + r.uniform(.001, .006) * np.sin(t * r.uniform(5, 22) + r.uniform(0, 6.3)) * (2 if stray else 1)
                    if k != "L": x = np.clip(x, .015, .985)
                    a, b = st[0] + (st[1] - st[0]) * r.random() ** (.5 if k in "DMS" else 1), r.uniform(*en); a += .10 * max(0, abs(c - .5) - .22) * (k in "DMH"); g = np.linspace(max(a, -.02), min(b, 1.02), 60)
                    for sh in ((-1, 0, 1) if k == "L" else (0,)):
                        V.strand(np.stack([(np.interp(g, t, x) + sh) * w, g * h], 1), .46 + T + r.normal(0, .10) - .14 * u * u, hh * (1 - .5 * u * u) + r.normal(0, .09), r.random(), px if r.random() < (.5 if k in "DMLE" else .75) else px - 1, 0 if k == "L" else .25, 0 if k == "L" else .06)
    c, a = H.bleed(); kind = np.zeros((SHEET, SHEET), np.float32); [kind.__setitem__((slice(y, y + h), slice(x, x + w)), .20 if k[0] in "WE" else .12 if k[0] != "L" else 0) for k, (x, y, w, h) in SLOT.items()]; write("Hair_Cards", c[..., 0] + (G - .45) * kind - (.07 * (1 - ss(G / .12))) * (kind > 0), c[..., 1], c[..., 2], a, broad=(7., 5.))
def rect(name, v0=0., v1=1., flip=False):
    """uv corners of a card: (u left, u right, v at the root, v at the tip)"""
    x, y, w, h = SLOT[name]; a, b = (x + 2) / SHEET, (x + w - 2) / SHEET; y0, y1 = y + 2 + (h - 4) * v0, y + 2 + (h - 4) * v1; return (b, a, 1 - y0 / SHEET, 1 - y1 / SHEET) if flip else (a, b, 1 - y0 / SHEET, 1 - y1 / SHEET)

# ---------------------------------------------------------------- shapes
class Shapes:
    def __init__(self): self.co, self.n, self.uv, self.t, self.k = [], [], [], [], 0
    def grid(self, P, N, UV, around=False):
        """P, N (rows, columns, 3), UV (rows, columns, 2)"""
        r, c = P.shape[:2]; i = np.arange(r * c).reshape(r, c) + self.k; a, b, d, e = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; t = np.concatenate([np.stack([a, b, e], -1).reshape(-1, 3), np.stack([b, d, e], -1).reshape(-1, 3)]); p, n = P.reshape(-1, 3), N.reshape(-1, 3); f = t - self.k; f = (np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]) * n[f[:, 0]]).sum(); self.t.append(t if f > 0 else t[:, [0, 2, 1]]); [q.append(v.reshape(-1, v.shape[-1])) for q, v in ((self.co, P), (self.n, unit(N)), (self.uv, UV))]; self.k += r * c
    def card(self, P, N, w, uv, cols=3, round_=.45, bow=.10, fit=None):
        """a strip along P with its face towards N, w wide (one number or one per point). Its normals lean outwards at the edges and its edges bend down, like a bundle of hair, not a slab. fit(points, across) puts the points back on a surface"""
        P = np.asarray(P, float); m = len(P); w = np.broadcast_to(w, m); T = unit(np.gradient(P, axis=0)); N = unit(N - (N * T).sum(1, keepdims=True) * T); S = np.cross(T, N); a = np.linspace(-1, 1, cols); Q = P[:, None] + S[:, None] * (a[None, :] * w[:, None] / 2)[..., None] - N[:, None] * (a[None, :] ** 2 * w[:, None] * bow)[..., None]; M = N[:, None] + S[:, None] * (a * round_)[None, :, None]
        if fit is not None: Q = fit(Q, a)
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; l /= l[-1]; u0, u1, v0, v1 = uv; self.grid(Q, M, np.stack([np.broadcast_to(u0 + (u1 - u0) * (a + 1) / 2, Q.shape[:2]), np.broadcast_to((v0 + (v1 - v0) * l)[:, None], Q.shape[:2])], -1))
    def out(self): return dict(co=np.concatenate(self.co), nrm=np.concatenate(self.n), uv=np.concatenate(self.uv), tris=np.concatenate(self.t).astype(np.int32))
def save(name, d, **k):
    """the standing pose turns the whole hair with the head bone"""
    import stance; A, B = a_pose(), stance.pose(); i = IX["Head"]; M = B.A[i] @ np.linalg.inv(A.A[i]); c = d["co"]; R = M / np.cbrt(np.linalg.det(M)); os.makedirs(OUT, exist_ok=True); d = dict(d, stand=(c - A.t[i]) @ M.T + B.t[i], nrm_stand=d["nrm"] @ R.T); np.savez(OUT + "/%s.npz" % name, **{q: v.astype(np.float32) if v.dtype == float else v for q, v in d.items()}, **k); print("%-11s %5d points %5d triangles" % (name, len(c), len(d["tris"])))

# ---------------------------------------------------------------- hair on the skull and what hangs from it
def cap(c):
    s = c.s; p = c.X; i, b, _ = s.B.closest(p); N = unit(s.at(i, b, s.n)); p = p + N * s.cover(p)[:, None]; v = unit(p - O); j, _, z = s.HB.rays(O + v * .3, -v); e = np.where(j >= 0, .3 - np.where(j >= 0, z, 0), 0) - np.linalg.norm(p - O, axis=1); p = p + v * np.clip(e + .0008, 0, .009)[:, None]          # the smoothed skull lies under the skin where the ear begins: up again, or the edge is cut off in corners there
    save("hair_cap", dict(co=p, nrm=N, uv=c.uv, tris=c.t), kind="hair", tex="Hair_Cap", alpha=1); s.C = kit.BVH(p, c.t)
def skull_cards(s, G):
    r = RNG(31)
    def lay(q, kind, wide, rise, m, seed, stray, cut=(1, 1), root=.0004, inner=False):
        z = r.uniform(0, 99, (len(q), 3)); P = s.trace(q, lambda p, k: stray * noise3(p * 24 + z, seed), stop=.014)
        for j, p in enumerate(P):
            p = p[:max(int(len(p) * r.uniform(*cut)), 6)]; p, l = even(p, max(4, min(m, int(len(p) * .0025 / .012) + 3)))
            if l < .025 or kind in "DMS" and p[0, 2] < 1.742 and p[0, 1] < -.045: continue          # short, or one of the sideburns, where a thick bundle would lie round the ear like a roll
            i, b, _ = s.B.closest(p); N = unit(s.at(i, b, s.n)); f = s.at(i, b, s.phi); a = np.linspace(0, l, len(p)); up = rise * r.uniform(.5, 1.4); h = root + up * ss(a / .030) * (.75 + .35 * np.sin(a * r.uniform(25, 60) + r.uniform(0, 6.3))); w = wide * r.uniform(.7, 1.3) * np.clip((f + .012) / .12, .30, 1) ** .6 * np.interp(a, [0, .035], [.22 if inner else .75, 1])
            def fit(Q, e, h=h, lift=up, low=r.uniform(.0004, .0009)): q = Q.reshape(-1, 3); i, b, _ = s.near(q); v = unit(q - O); j, _, z = s.C.rays(O + v * .3, -v, 0, .29); return (np.where((j >= 0)[:, None], O + v * (.3 - np.where(j >= 0, z, 0))[:, None], s.at(i, b)) + unit(s.at(i, b, s.n)) * np.maximum(h[:, None] - e[None] ** 2 * (.0006 + .35 * lift), low).reshape(-1, 1)).reshape(Q.shape)          # on the cap as it was built, each at a height of its own
            G.card(p, N, w, rect(kind + str(r.integers(3 if kind in "DMSE" else 5 if kind == "H" else 6)), 0, 1, r.random() < .5), fit=fit, cols=3 if kind in "DM" else 2, round_=.40)
    line = lambda n, j=.3: s.line[((np.arange(n) + r.uniform(-j, j, n)) / n * len(s.line)).astype(int) % len(s.line)]; inn = lambda q, a, b: s.at(*s.near(q + unit(s.at(*s.B.closest(q)[:2], s.F)) * r.uniform(a, b, (len(q), 1)))[:2]); crown = np.nonzero(s.d > .02)[0]; high = lambda n: s.X[r.choice(crown, n)]
    lay(inn(line(54), .002, .010), "D", .021, .0011, 20, 41, .13); lay(inn(line(48), .004, .03), "M", .018, .0032, 20, 42, .24); lay(high(26), "M", .018, .0040, 18, 43, .24, inner=True)
    u, m = s.part(s.X); lay(s.X[r.choice(np.nonzero((abs(u) < .003) & (m > .2) & (s.d > .004))[0], 22)], "M", .016, .0020, 18, 48, .16)
    lay(inn(line(34), .003, .04), "S", .016, .0060, 20, 44, .36); lay(high(22), "S", .016, .0075, 17, 45, .38, inner=True)
    lay(inn(line(120, .5), -.0035, .0015), "H", .013, .0010, 6, 46, .45, cut=(.12, .26), root=.0002)
def loose(s, G):
    """strands that have come out: temples, before the ears, nape; stray hairs over the crown"""
    r = RNG(51)
    def off(p, gap):
        """keeps a hanging strand off the skin"""
        for _ in range(3): i, b, d = s.HB.closest(p); c = np.einsum("nk,nkb->nb", b, s.HX[s.Ht[i]]); n = unit(np.einsum("nk,nkb->nb", b, s.Hn[s.Ht[i]])); e = ((p - c) * n).sum(1); p = p + n * np.maximum(gap - e, 0)[:, None]
        return p, n
    def hang(pts, wide, slots, m, n=2, spread=.004, side=1, face=.8):
        q = spline(*[(x * side, y, z) for x, y, z in pts], n=m); t = np.linspace(0, 1, m)
        for j in range(n):
            z = r.uniform(0, 99, 3); d = np.stack([noise3(np.c_[t * 1.6, t * 0, t * 0] + z + k * 7, 60 + k) for k in range(3)], 1) * spread * (.25 + 1.4 * t[:, None]); p, N = off(q + d, np.interp(t, [0, .12, 1], [.0006, .0022, .0030]) + .0007 * j); N = unit(N * face + np.array([0, -1, 0]) * (1 - face) + np.array([r.normal(0, .25), r.normal(0, .25), 0])); G.card(p, N, wide * r.uniform(.8, 1.2) * np.interp(t, [0, .2, .6, 1], [.5, 1, .9, .55]), rect(slots[j % len(slots)], 0, 1, r.random() < .5), cols=2, round_=.5)
    def lock(roots, pts, slots, wide, spread, wave, side):
        """a real lock: cards that leave the hairline one below the other, come together before the ear and hang on in a slack wave; they face every way between front and side, so it is as wide from the front as from the side"""
        for j, x in enumerate(np.linspace(*roots, len(slots))):
            a = np.array([np.interp(x, np.arange(len(LINE)), c) for c in np.array(LINE).T]); m = 15; e = r.uniform(.80, 1); p = np.array(pts); q = spline(tuple(a + (-.002, .005, .003)), tuple(a + (.0050, -.0045, .0005)), tuple(.45 * a + .55 * p[0] + (.0045, -.0035, .002)), *map(tuple, p), n=60); q = even(q[:int(60 * e)], m)[0]; t = np.linspace(0, 1, m); k = ss((t - .2) / .4); fan = np.linspace(-.0035, .0075, len(slots))[(j * 5) % len(slots)] * np.interp(t, [0, .3, .6, 1], [0, 1, 1, .35])
            z = r.uniform(0, 99, 3); d = np.stack([noise3(np.c_[t * 1.8, t * 0, t * 0] + z + 7 * c, 60 + c) for c in range(3)], 1) * spread * (.3 + t)[:, None]; g = np.sin(t * wave[1] + wave[2] + r.normal(0, .25)) * wave[0] * k; q = (q + d + np.stack([g + fan, g * .7, 0 * g], 1)) * (side, 1, 1); q, N = off(q, np.interp(t, [0, .10, .3, 1], [.001, .0040, .0050, .0045]) + .0008 * (j % 4)); f = np.linspace(.15, .9, len(slots))[(j * 3) % len(slots)]
            G.card(q, unit(N * f + np.array([side * .25, -1, 0]) * (1 - f)), wide * r.uniform(.8, 1.2) * np.interp(t, [0, .2, .55, 1], [.55, 1, .95, .45]), rect(slots[j], 0, 1, r.random() < .5), cols=3 if slots[j][0] in "MS" else 2, round_=.35)
    lock((3.6, 6.9), [(.0815, -.1100, 1.738), (.0835, -.1070, 1.712), (.0800, -.1050, 1.686), (.0745, -.1080, 1.660), (.0700, -.1125, 1.637)], ("M0", "W0", "S1", "W1", "M2", "W2", "W4", "S0"), .0165, .0055, (.0036, 7.5, .4), 1)          # her left: the longer one, down to the jaw
    lock((4.0, 7.0), [(.0825, -.1140, 1.744), (.0850, -.1130, 1.722), (.0845, -.1080, 1.700), (.0790, -.1060, 1.678), (.0745, -.1080, 1.658)], ("M1", "W3", "S2", "W5", "M0", "W1", "S0"), .0155, .0060, (.0042, 6.0, 2.6), -1)          # her right: shorter, thinner, bent the other way
    for sd in (1, -1): hang([(.0775, -.084, 1.7400), (.0835, -.069, 1.7460), (.0875, -.052, 1.7490), (.0885, -.036, 1.7485 + .001 * sd), (.0880, -.020, 1.7465), (.0860, -.006, 1.7530), (.0835, .008, 1.7680)], .0140, ("M0", "S1", "S2"), 12, 3, .0080, sd, 1.)          # slack over the tops of the ears
    hang([(.030, -.1275, 1.8165), (.0400, -.1370, 1.8120), (.0540, -.1365, 1.7950), (.0645, -.1280, 1.7710), (.0705, -.1205, 1.7470), (.0720, -.1170, 1.7280)], .0065, ("W2", "F2"), 13, 2, .004); hang([(.047, -.1215, 1.8100), (.0560, -.1290, 1.8010), (.0670, -.1250, 1.7790), (.0745, -.1180, 1.7540), (.0770, -.1130, 1.7330)], .0065, ("W5", "F1"), 12, 2, .004)          # thin ones over the outer forehead
    hang([(.017, -.1320, 1.8160), (.0280, -.1420, 1.8125), (.0440, -.1420, 1.7960), (.0575, -.1345, 1.7710), (.0650, -.1260, 1.7480)], .0065, ("W4", "F5"), 13, 2, .004, -1)
    for sd in (1, -1):
        for j in range(3): y = -.078 + .003 * j + r.normal(0, .001); l = r.uniform(.022, .042); hang([(.0765, y, 1.7325 - .004 * j), (.0785, y - .001, 1.7245 - .004 * j), (.0775, y + r.normal(-.002, .002), 1.7245 - .004 * j - l * .5), (.0755, y + r.normal(-.004, .003), 1.7245 - .004 * j - l)], .006, ("W%d" % r.integers(6),), 7, 1, .003, sd)          # sideburns
    for x, l in ((-.052, .030), (-.043, .055), (-.030, .036), (-.017, .070), (-.004, .040), (.010, .058), (.024, .034), (.035, .078), (.046, .045), (.055, .028)):
        x += r.normal(0, .003); q, _ = s.B.closest(np.array([(x, .02, 1.6735)]))[:2], 0; y = s.at(*q)[0]; b = r.normal(0, .010); hang([tuple(y), (y[0] * 1.02, y[1] + .003, y[2] - .007), (y[0] + b * .4, y[1] + .003, y[2] - .007 - l * .45), (y[0] + b, y[1] + .001 + r.uniform(0, .006), y[2] - .007 - l)], .0046, ("W%d" % r.integers(6), "W%d" % r.integers(6)), 9, 2, .0045)
    f = s.line; f = np.concatenate([q[r.choice(len(q), n)] for q, n in ((f[(f[:, 2] > 1.75) & (f[:, 1] < -.09)], 34), (f[f[:, 1] > -.016], 24))]); P = s.trace(f, lambda p, k, z=r.normal(0, .8, len(f)), g=r.uniform(-.05, .05, len(f)): z + g * k, step=.0022, most=14)
    for p in P:          # short new hair along the front hairline and the nape, every which way
        p, l = even(p[:r.integers(7, 14)], 7); i, b, _ = s.B.closest(p); N = unit(s.at(i, b, s.n)); G.card(p + N * (.0004 + np.linspace(0, 1, 7) ** 1.4 * r.uniform(.002, .008))[:, None], N, r.uniform(.003, .006), rect("F%d" % r.integers(6), .02, r.uniform(.5, 1), r.random() < .5), cols=2, round_=.3)
    q = np.concatenate([s.line[r.choice(len(s.line), 16)], s.X[r.choice(np.nonzero(s.d > .015)[0], 44)]]); z = r.uniform(0, 99, (len(q), 3)); P = s.trace(q, lambda p, k: .55 * noise3(p * 20 + z, 47), stop=.03)
    for p in P:
        if len(p) < 16: continue
        p = p[:int(len(p) * r.uniform(.3, .75))]; p, l = even(p, 14); i, b, _ = s.B.closest(p); N = unit(s.at(i, b, s.n)); t = np.linspace(0, 1, 14); h = r.uniform(.005, .017); up = np.sin(t * np.pi) * h if r.random() < .55 else t ** 1.6 * h * 1.3; G.card(p + N * (s.cover(p) + .001 + up)[:, None], N + r.normal(0, .3, 3), .007, rect("F%d" % r.integers(6), 0, 1, r.random() < .5), cols=2, round_=.3)

# ---------------------------------------------------------------- bun
class Bun:
    """a cushion of hair over the tie with thick locks wound round it, all the same way but each about an axis of its own, so they cross at flat angles and run under each other: along the rim, higher up, and a few right over the top"""
    LOCKS = [(8, 200, 90, 20, 215, 19, 6.5, 0.0), (10, 80, 86, 150, 200, 19, 6.5, .4), (6, 320, 92, 265, 190, 18, 6.5, .2), (14, 30, 76, 330, 185, 18, 6.0, 1.2), (12, 150, 74, 95, 190, 17, 6.0, 1.4), (16, 270, 72, 215, 180, 17, 6.0, 1.6), (18, 100, 56, 40, 205, 17, 6.0, 2.0), (20, 230, 54, 170, 190, 16, 6.0, 2.3), (22, 340, 50, 290, 200, 16, 5.5, 2.2),
        (14, 60, 24, 100, 250, 13, 5.5, 2.0), (58, 10, 40, 108, 145, 17, 5.5, 1.4), (38, 8, 15, 60, 220, 12, 5.0, 1.0), (55, 205, 66, -62, 135, 15, 5.5, 3.6), (48, 75, 60, -75, 140, 14, 5.0, 3.4), (62, 330, 74, -50, 120, 13, 5.0, 4.0)]          # tilt and direction of the axis, angle from it, where it starts, how far round, width, thickness, height above the cushion: degrees and millimetres
    R = np.array([.0420, .0390, .0330])
    def __init__(self, s): self.a = unit(np.array([.10, .62, .78])); self.o = s.tie + self.a * (s.cover(s.tie[None])[0] - .010); self.e1 = unit(np.array([1., 0, 0]) - self.a[0] * self.a); self.e2 = np.cross(self.e1, self.a); self.M = np.stack([self.e1, self.e2, self.a])
    def dome(self, d):
        """point of the cushion in the direction d (x to her left, y up, z away from the head) and which way is out"""
        f = lambda d: d * np.where(d[..., 2:] > 0, 1, (1, 1, .55)) * self.R * (1 + .115 * noise3(d.reshape(-1, 3) * 1.9 + 4.4, 71)).reshape(d.shape[:-1] + (1,)) + (.0005, -.0010, .0165); n = unit(d / self.R); return self.o + f(d) @ self.M, n @ self.M
    def ring(self, tilt, way, ang, start, sweep, m):
        t, w, g = np.radians([tilt, way, ang]); b = np.array([np.sin(t) * np.cos(w), np.sin(t) * np.sin(w), np.cos(t)]); u = unit(np.cross((0, 1, .01), b)); v = np.cross(b, u); f = np.radians(start + sweep * np.linspace(0, 1, m))[:, None]; c = b * np.cos(g) + (u * np.cos(f) + v * np.sin(f)) * np.sin(g); return c, unit(b - (c @ b)[:, None] * c)
    def locks(self, G):
        r = RNG(61); u0, u1, v0, v1 = rect("L0"); g = np.linspace(0, np.pi, 14); h = np.linspace(0, 2 * np.pi, 19); d = np.stack([np.sin(g * .72)[:, None] * np.cos(h), np.sin(g * .72)[:, None] * np.sin(h), np.broadcast_to(np.cos(g * .72)[:, None], (14, 19))], -1); p, n = self.dome(d); G.grid(p, n, np.stack([np.broadcast_to(u0 + (u1 - u0) * h / (2 * np.pi), (14, 19)), np.broadcast_to((v0 + (v1 - v0) * g / np.pi * .3)[:, None], (14, 19))], -1))
        for k, (tilt, way, ang, start, sweep, wide, thick, up) in enumerate(self.LOCKS):
            m = int(sweep / 10); c, side = self.ring(tilt, way, ang, start, sweep, m); t = np.linspace(0, 1, m); q = np.c_[t * 3, 0 * t, 0 * t] + k * 7.7; e = np.sin(np.clip(np.minimum(t, 1 - t) / .22, 0, 1) * np.pi / 2); w = wide / 2000 * (.35 + .65 * e) * (1 + .16 * noise3(q, 82)); th = thick / 870 * (.45 + .55 * e) * (1 + .26 * noise3(q + 3, 83)); x = np.sin(np.linspace(-1, 1, 7) * np.pi / 2); c = unit(c + side * (.12 * noise3(q + 9, 84))[:, None]); D = unit(c[:, None] - side[:, None] * (x * w[:, None])[..., None] / .033); P, N = self.dome(D); z = (up / 1000 - .0062 * (1 - e))[:, None] + th[:, None] * np.sqrt(1 - x * x * .97) - .0012; S = -side @ self.M
            uc, uw = r.uniform(.24, .76), .19 * wide / 16; sh = r.uniform(-.16, .16); l = sweep / 360 * 2 * np.pi * np.sin(np.radians(ang)) * .034 / .25; v = r.uniform(0, 1 - min(l, .95)); G.grid(P + N * z[..., None], N + S[:, None] * (x * 1.25)[None, :, None], np.stack([u0 + (u1 - u0) * np.clip(uc + uw * x[None] + sh * (t[:, None] - .5), 0, 1), np.broadcast_to((v0 + (v1 - v0) * (v + min(l, .95) * t))[:, None], P.shape[:2])], -1))
        d = G.out(); self.B = kit.BVH(d["co"], d["tris"])
    def skin(self, d):
        """the outside of the bun in the direction d"""
        p, n = self.dome(d); o = p + n * .03; i, b, z = self.B.rays(o, -n, 0, .04); return o - n * np.where(i >= 0, z, .03)[:, None], n
    def cards(self, G):
        r = RNG(62)
        for j in range(46):          # flat bundles that lie over the locks and leave them at a small angle
            m = 10; ang = r.uniform(20, 92); c, _ = self.ring(r.uniform(5, 45), r.uniform(0, 360), ang, r.uniform(0, 360), r.uniform(.050, .095) / (.043 * np.sin(np.radians(max(ang, 30)))) * 57.3, m)
            if c[:, 2].min() < -.45: continue
            p, n = self.skin(c); up = np.maximum(((p - self.o) * n).sum(1), 0); p[1:-1] = .3 * p[:-2] + .4 * p[1:-1] + .3 * p[2:]; k = "DMMSS"[j % 5]; e = np.linspace(-1, 1, m); G.card(p + n * (r.uniform(.0006, .0022) - .0030 * abs(e) ** 5)[:, None], n, r.uniform(.007, .013) * np.interp(e, [-1, -.4, .5, 1], [.35, 1, 1, .5]), rect(k + str(r.integers(3)), .0, 1, r.random() < .5), cols=3 if k == "D" else 2)
        for a, l, h, w, k in ((60, 62, .013, .0070, "S1"), (118, 50, .010, .0060, "W1"), (205, 55, .011, .0065, "S0"), (330, 46, .009, .0055, "W4"), (20, 40, .012, .0055, "S2"), (88, 58, .021, .0075, "M1"), (140, 44, .017, .0060, "S1"), (275, 60, .015, .0070, "S0")):          # loops that stand off
            f = np.radians(a + l * np.linspace(-.5, .5, 11)); g = np.radians(80 - 22 * np.cos(np.linspace(-.5, .5, 11) * np.pi)); d = np.stack([np.sin(g) * np.cos(f), np.sin(g) * np.sin(f), np.cos(g)], 1); p, n = self.skin(d); p = p + n * (np.sin(np.linspace(0, 1, 11) * np.pi) ** .8 * h - .003)[:, None]; G.card(p, n + .5 * self.a, w, rect(k, .1, .8), cols=2)
        for j in range(27):          # ends that have slipped out, most of them at the top, where they show over the head
            f = r.uniform(0, 360) if j % 3 else r.uniform(30, 150); g = r.uniform(35, 95); c, _ = self.ring(8, r.uniform(0, 360), g, f, 34, 6); p, n = self.skin(c); T = unit(p[3] - p[1]); l = r.uniform(.020, .052); o = unit(n[3] * r.uniform(.35, .95) + T * r.uniform(.6, 1.1) + r.normal(0, .22, 3)); down = np.array([0, .15, -1]) * r.uniform(.4, 1.3); q = spline(p[0] - n[0] * .003, p[2] - n[2] * .0003, p[3] + o * l * .35 + n[3] * .001, p[3] + o * l * .75 + down * l * .14, p[3] + o * l + down * l * .42, n=10); G.card(q, n[3] + .3 * self.a, r.uniform(.006, .010) * np.interp(np.linspace(0, 1, 10), [0, .3, .7, 1], [.35, 1, .85, .5]), rect(("E%d" % r.integers(3)) if j % 3 else "W%d" % r.integers(6), 0, 1, r.random() < .5), cols=2)
def pen(b):
    """a ballpoint pen: six-sided barrel, slanting through the upper half of the bun: the cap with its clip shows on her left, the other end lower on her right"""
    lin = lambda *c: np.where((c := np.array(c) / 255) <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4); X, N, C, T, k = [], [], [], [], 0; ax = unit(np.array([.94, .06, .26])); o = b.o + b.a * .0165 + (-.006, .004, .0215); u = unit(b.a - (b.a @ ax) * ax); v = np.cross(ax, u); BLUE, DARK, TIP = lin(50, 80, 142), lin(28, 45, 102), lin(150, 146, 136)
    def turned(prof, col, sides, flat):
        nonlocal k; g = np.arange(sides * 2 + 1) * np.pi / sides; g = (np.floor(g / (2 * np.pi / sides) + .5) * 2 * np.pi / sides + np.where(np.arange(len(g)) % 2, -1, 1) * .16 * np.pi / sides * 2) if flat else g; g = np.sort(g); q = np.array(prof, float); dr = np.gradient(q[:, 1], q[:, 0] + np.arange(len(q)) * 1e-7)
        for i in range(len(q) - 1):
            a, e = q[i], q[i + 1]; sl = (a[1] - e[1]) / max(np.hypot(*(e - a)), 1e-9); cl = (1 - min(sl * sl, 1)) ** .5; P = np.stack([o + ax * z + (np.cos(g)[:, None] * u + np.sin(g)[:, None] * v) * rr for z, rr in (a, e)]); M = np.stack([(np.cos(g)[:, None] * u + np.sin(g)[:, None] * v) * cl + ax * (sl if e[0] >= a[0] else -sl)] * 2); n = len(g); j = np.arange(n - 1); T.append(np.concatenate([np.stack([j, j + 1, j + n], 1), np.stack([j + 1, j + 1 + n, j + n], 1)]) + k); X.append(P.reshape(-1, 3)); N.append(M.reshape(-1, 3)); C.append(np.broadcast_to(col, (2 * n, 3))); k += 2 * n
    turned([(-.072, 0), (-.0718, .0030), (-.0705, .0034)], DARK, 8, 0); turned([(-.0705, .0037), (.030, .0037)], BLUE, 6, 1); turned([(.020, .0044), (.0205, .0048), (.062, .0044), (.073, .0040), (.0745, .0030), (.0748, 0)], DARK, 8, 0)
    y = np.array([(z, d) for z, d in ((.071, .0040), (.0715, .0068), (.040, .0066), (.034, .0056))]); w = .0014
    for a, e in zip(y[:-1], y[1:]):          # the clip
        for s1, s2, n in ((-1, 1, u if a[0] != .071 else ax),): P = np.array([o + ax * z + u * d + v * w * q for z, d in (a, e) for q in (-1, 1)]); X.append(P); N.append(np.broadcast_to(n, (4, 3))); C.append(np.broadcast_to(DARK, (4, 3))); T.append(np.array([(0, 1, 2), (1, 3, 2)]) + k); k += 4
        for q in (-1, 1): P = np.array([o + ax * z + u * (d - h) + v * w * q for z, d in (a, e) for h in (0, .0012)]); X.append(P); N.append(np.broadcast_to(v * q, (4, 3))); C.append(np.broadcast_to(DARK, (4, 3))); T.append(np.array([(0, 1, 2), (1, 3, 2)]) + k); k += 4
    X, N, C, T = (np.concatenate(q) for q in (X, N, C, T)); C = C * (1 - .30 * np.clip(noise3(X * 260, 5), 0, 1)[:, None]) + .012 * np.clip(noise3(X * 120, 6), 0, 1)[:, None]; f = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); m = (f * N[T].sum(1)).sum(1) < 0; T[m] = T[m][:, [0, 2, 1]]; save("hair_pen", dict(co=X, nrm=unit(N), uv=np.zeros((len(X), 2)), tris=T.astype(np.int32), col=C), kind="hard", rough=.34)
if __name__ == "__main__":
    todo = sys.argv[1:] or ("tex", "geo"); s = Scalp(); c = Cap(s)
    if "sheet" in todo or "tex" in todo: sheet()
    if "cap" in todo or "tex" in todo: c.paint()
    if "geo" in todo:
        cap(c); G = Shapes(); skull_cards(s, G); loose(s, G); save("hair_cards", G.out(), kind="hair", tex="Hair_Cards", alpha=1); b = Bun(s); G = Shapes(); b.locks(G); b.cards(G); save("hair_bun", G.out(), kind="hair", tex="Hair_Cards", alpha=1); pen(b)
