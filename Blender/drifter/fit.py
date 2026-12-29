"""Weights that keep every layer of clothing outside the one beneath it while he moves.

The clothes start with weights copied from the body. Here they are put through moments of the game's own clips (cache/clips.npz): wherever a layer sinks
into the one below, it is pushed out again and smoothed like cloth, and the weights that come closest to those corrected shapes are solved for, vertex by
vertex. The shape in the sculpt's own pose never changes, only how it follows the bones."""
from tailor import *
import scipy.sparse as sp
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from surf import adjacency
import poses

USE = ["idle", "walk", "walk2", "walk3", "walk4", "crouch", "sneak", "sneak2", "sneak3", "side", "side2", "swing", "swing2", "swing3", "run", "run2", "run3", "run4", "flash"]
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

class Moves:
    """bone matrices from the T-pose to the sculpt's pose (first) and to each moment"""
    def __init__(self, PA, PT, use=USE):
        G = dict(names=PT.names, parents=[b[1] for b in BONES], heads=PT.heads); M = np.stack([PA.A[b] @ np.linalg.inv(PT.A[b]) for b in range(len(NAMES))]); self.M0, self.t0 = M, np.stack([PA.t[b] - M[b] @ PT.t[b] for b in range(len(NAMES))]); self.names = use; self.M, self.t = [], []
        for p in use: n, h, R, P = poses.joints(G, p); self.M.append(np.array([R[q] for q in n])); self.t.append(np.array([P[q] - R[q] @ h[q] for q in n]))
        self.M, self.t = np.array(self.M), np.array(self.t)
    def rest(self, x, W): A = np.einsum("vb,bij->vij", W, self.M0); return np.linalg.solve(A, (x - W @ self.t0)[..., None])[..., 0]
    def go(self, xT, W, k): return np.einsum("vij,vj->vi", np.einsum("vb,bij->vij", W, self.M[k]), xT) + W @ self.t[k]

def inside(q, x, t):
    """signed distance of points to a surface, and the way out. A point beside an open edge is not inside, whatever side of the surface it is on"""
    n = kit.vertex_normals(x, t); f, b, d = kit.BVH(x, t).closest(q); p = np.einsum("nk,nkj->nj", b, x[t[f]]); m = unit(np.einsum("nk,nkj->nj", b, n[t[f]])); r = q - p; s = (r * m).sum(1); return np.where((s < -.70 * d) & (d < .10), -d, d), m

def report(mv, x, W, inner, tag, sel=None):
    T = mv.rest(x, W); o = [(mv.rest(a, w), t, w) for a, t, w in inner]; res = []
    for k, nm in enumerate(mv.names):
        q = mv.go(T, W, k); s = np.min([inside(q, mv.go(a, w, k), t)[0] for a, t, w in o], 0); s = s if sel is None else s[sel]; res.append(((s < -.002).sum(), -s.min() * 1e3))
    print("  %-22s vertices more than 2 mm inside: %s   deepest %.0f mm in %s" % (tag, " ".join("%d" % r[0] for r in res), max(r[1] for r in res), mv.names[int(np.argmax([r[1] for r in res]))]), flush=True)

def refine(mv, x, t, W, inner, sel, it=5, gap=.004, hold=.026, soft=26):
    """x, t: the layer in the sculpt's pose; inner: [(x, t, W)] what lies beneath; sel: vertices that may change"""
    n = len(x); A, _ = adjacency(t, n); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; o = [(mv.rest(a, w), ti, w) for a, ti, w in inner]; W = W.copy(); W0 = W.copy(); i = np.nonzero(sel)[0]
    g0 = [np.clip(inside(x, a, ti)[0], .0005, gap) for a, ti, w in inner]; wide = W.copy()
    for _ in range(12): wide = .5 * wide + .5 * (L @ wide)
    can = wide > .004; posed_ = [[(mv.go(a, w, k), ti) for a, ti, w in o] for k in range(len(mv.names))]
    for r in range(it):
        T = mv.rest(x, W); Y = []; Pu = []
        for k in range(len(mv.names)):
            y = mv.go(T, W, k); d = np.zeros_like(y); hit = np.zeros(n, bool)
            for (a, ti), g in zip(posed_[k], g0): s, m = inside(y, a, ti); need = np.clip(g - s, 0, .09); f = need > .0002; d[f] += m[f] * need[f, None]; hit |= f
            e = d.copy()
            for _ in range(soft): e = .5 * e + .5 * (L @ e); e[hit] = np.where((np.linalg.norm(e[hit], axis=1) < np.linalg.norm(d[hit], axis=1))[:, None], d[hit], e[hit])
            Y.append(y + e); Pu.append(1 + 2.0 * np.clip(np.linalg.norm(e, axis=1) / .004, 0, 1))
        Y, Pu = np.array(Y), np.array(Pu); N = W.copy()
        for v in i:
            c = np.nonzero(can[v])[0]; C_ = np.einsum("kbij,j->kbi", mv.M[:, c], T[v]) + mv.t[:, c]; q = Pu[:, v]; R = np.concatenate([(C_ * q[:, None, None]).transpose(0, 2, 1).reshape(-1, len(c)), hold * np.sqrt(len(q)) * np.eye(len(c)), np.full((1, len(c)), 50.)]); y = np.concatenate([(Y[:, v] * q[:, None]).ravel(), hold * np.sqrt(len(q)) * W0[v, c], [50.]]); w, _ = nnls(R, y); N[v] = 0; N[v, c] = w / w.sum()
        for _ in range(5): N[i] = (.5 * N + .5 * (L @ N))[i]
        W = N / N.sum(1, keepdims=True)
    return W

def even(x, W, sel, sigma, amount):
    """layers of cloth that touch follow the same bones: weights averaged through space instead of along the cloth"""
    i = np.nonzero(sel)[0]; T = cKDTree(x[i]); nb = T.query_ball_point(x[i], 2.2 * sigma); o = np.empty((len(i), W.shape[1]))
    for k, q in enumerate(nb): q = np.array(q); g = np.exp(-((x[i][q] - x[i][k]) ** 2).sum(1) / (2 * sigma ** 2)); o[k] = g @ W[i[q]] / g.sum()
    W = W.copy(); W[i] += (o - W[i]) * amount[i, None]; return W / W.sum(1, keepdims=True)
