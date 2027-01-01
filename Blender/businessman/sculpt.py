"""Small sculpting toolkit that works on raw vertex arrays: grab, inflate, crease along a path, smooth, noise."""
import numpy as np
from scipy.spatial import cKDTree
import scipy.sparse as sp

def ss(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def noise3_py(p, seed=0):
    """smooth value noise in [-1, 1], vectorised"""
    p = np.asarray(p, float); i = np.floor(p).astype(np.int64); f = p - i; u = f * f * f * (f * (f * 6 - 15) + 10); r = np.zeros(len(p))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                q = i + (dx, dy, dz); h = (q[:, 0] * 374761393 + q[:, 1] * 668265263 + q[:, 2] * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
                h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF; h = h ^ (h >> 16); v = (h & 0xFFFFFF) / 8388607.5 - 1
                r += v * np.where(dx, u[:, 0], 1 - u[:, 0]) * np.where(dy, u[:, 1], 1 - u[:, 1]) * np.where(dz, u[:, 2], 1 - u[:, 2])
    return r

def noise3(p, seed=0):
    """the same noise from the C++ helper, about fifty times faster"""
    import kit; return kit.noise3(np.asarray(p, float), seed)

def fbm(p, octaves=4, seed=0, gain=0.5):
    r = 0; a = 1; s = 0
    for o in range(octaves): r = r + a * noise3(np.asarray(p) * 2 ** o + 17.3 * o, seed + o); s += a; a *= gain
    return r / s

class Clay:
    def __init__(self, co, tris):
        import kit
        self.co = np.array(co, float); self.tris = tris; self.kit = kit; self.recalc(); n = len(co)
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
        A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A.data[:] = 1; self.L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    def recalc(self): self.n = self.kit.vertex_normals(self.co, self.tris)
    def fall(self, c, r, power=1.0):
        r = np.broadcast_to(np.asarray(r, float), 3); d = np.sqrt((((self.co - c) / r) ** 2).sum(1)); return ss(1 - d) ** power
    def grab(self, c, r, v, sym=True, facing=None, power=1.0):
        """pull the surface near c (radius r, may be per-axis) by vector v; sym mirrors it across x=0"""
        for s in ((1, -1) if sym else (1,)):
            w = self.fall(np.array([c[0] * s, c[1], c[2]]), r, power)
            if facing is not None: w = w * np.clip(self.n @ (np.array(facing) * (s, 1, 1)), 0, 1)
            self.co += w[:, None] * np.array([v[0] * s, v[1], v[2]])
    def inflate(self, c, r, a, sym=True, power=1.0):
        self.recalc()
        for s in ((1, -1) if sym else (1,)): w = self.fall(np.array([c[0] * s, c[1], c[2]]), r, power); self.co += self.n * (w * a)[:, None]
    def path_dist(self, pts, reach=None):
        """distance to a path and how far along it, for every point; with reach only for the points that near, the others get 1e9"""
        pts = np.asarray(pts, float)
        if reach is not None:
            i = np.nonzero(((self.co > pts.min(0) - reach) & (self.co < pts.max(0) + reach)).all(1))[0]; sub = object.__new__(Clay); sub.co, sub.n = self.co[i], self.n[i]; d, t = sub.path_dist(pts); D = np.full(len(self.co), 1e9); T = np.zeros(len(self.co)); D[i], T[i] = d, t; self.side = np.zeros(len(self.co)); self.side[i] = sub.side; return D, T
        self.side = np.zeros(len(self.co)); best = np.full(len(self.co), 1e9); tt = np.zeros(len(self.co)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]; ab = b - a
            if ab @ ab < 1e-14: continue
            q = self.co - a; t = np.clip(q @ ab / (ab @ ab), 0, 1); q = q - t[:, None] * ab; d = np.linalg.norm(q, axis=1); m = d < best; best[m] = d[m]; tt[m] = (L[k] + t[m] * (L[k + 1] - L[k])) / L[-1]
            self.side[m] = np.einsum("ij,ij->i", np.cross(self.n[m], ab), q[m])
        return best, tt
    def snap(self, pts):
        """drop path points onto the surface"""
        return self.co[cKDTree(self.co).query(np.asarray(pts, float))[1]]
    def crease(self, pts, width, depth, lip=0.35, sym=True, taper=(0.25, 0.35), smooth_path=True, side=None, facing=-0.1, even=0):
        """a fold: groove of half-width `width`, `depth` deep, with a soft raised lip either side, tapering at both ends"""
        self.recalc(); pts = np.asarray(pts, float)
        for s in ((1, -1) if sym else (1,)):
            q = pts * (s, 1, 1)
            if smooth_path and len(q) > 2:
                from scipy.interpolate import CubicSpline
                l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; q = CubicSpline(l, q)(np.linspace(0, l[-1], 24))
            q = self.snap(q); q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4; d, t = self.path_dist(q, width * 6); end = ss(t / max(taper[0], 1e-6)) * ss((1 - t) / max(taper[1], 1e-6)); r = d / width
            bank = np.ones(len(r)) if not side else 0.5 + 0.5 * np.tanh(np.sign(self.side) * r * side * s * 2.0)     # raise one bank only
            prof = -np.exp(-(r / 0.75) ** 2) + lip * bank * np.exp(-((r - 1.9) / 0.9) ** 2)
            w = depth * end * prof; w[d > width * 4.5] = 0
            if even:      # beside a bent path the nearest point on it jumps, and the raised bank would end there in a step: level the bank out, leave the groove as it is
                i = np.nonzero((d > width) & (d < width * 5.5))[0]; L = self.L[i]
                for _ in range(even): w[i] += 0.6 * (L @ w - w[i])
            self.co += self.n * w[:, None]
    def lid(self, eye, deg, upper=True, half=0.0165, x0=0.0008, reach=0.0075, r0=0.0121, sym=(1, 1)):
        """swing an eyelid round the eyeball, so it stays on the eye instead of being dragged through it"""
        for s, k in zip((1, -1), sym):
            c = eye * (s, 1, 1); r = self.co - c; el = np.degrees(np.arctan2(r[:, 2], -r[:, 1])); R = np.linalg.norm(r[:, 1:], axis=1)
            w = np.clip(1 - ((r[:, 0] * s - x0) / half) ** 2, 0, 1) ** 0.7 * ss(1 - (np.linalg.norm(r, axis=1) - r0 - 0.002) / reach) * (r[:, 1] < 0.004)
            w *= ss((el - 2) / 14) * ss((80 - el) / 42) if upper else ss((-el - 2) / 12) * ss((78 + el) / 45)
            a = np.radians(deg * k) * w; y, z = r[:, 1].copy(), r[:, 2].copy(); self.co[:, 1] = c[1] + y * np.cos(a) + z * np.sin(a); self.co[:, 2] = c[2] - y * np.sin(a) + z * np.cos(a)
    def smooth(self, mask, it=4, lam=0.6):
        i = np.nonzero(mask > 1e-3)[0]; L = self.L[i]; m = (mask[i] * lam)[:, None]
        for _ in range(it): self.co[i] += m * (L @ self.co - self.co[i])
