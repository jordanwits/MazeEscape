"""Draped garments as smooth surfaces over their pattern: look up a point by pattern coordinate, or refine into the high-poly sculpt."""
import os, sys, time
import numpy as np
import scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit

def adjacency(t, n):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A = A + A.T; b = A.copy(); b.data = (b.data == 1).astype(float); b.eliminate_zeros(); A.data[:] = 1; return A, b      # all neighbours, neighbours along open edges

def heal(co, t, uv, wid, ptri, it=12, hi=1.32, lo=.70, hold=(), slide=False):
    """relax the few places where the cloth was dragged out of shape by a snag. slide: the points move only within the cloth, so a tight fold keeps its shape"""
    a = np.linalg.norm(co[t[:, [1, 2, 0]]] - co[t], axis=2); b = np.linalg.norm(uv[ptri[:, [1, 2, 0]]] - uv[ptri], axis=2); s = a / np.maximum(b, 1e-9); bad = (s > hi).any(1) | (s < lo).any(1); n = len(co); m = np.zeros(n); m[t[bad].ravel()] = 1; A, B = adjacency(t, n); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(2): m = np.maximum(m, (D @ m) * 1.2).clip(0, 1)
    m[np.asarray(hold, int)] = 0          # sewn to something else, so it stays where it is
    edge = np.asarray(B.sum(1)).ravel() > 0; E = sp.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1)) @ B; x = co.copy()
    for _ in range(it):
        y = np.where(edge[:, None], E @ x, D @ x) - x
        if slide: v = kit.vertex_normals(x, t); y -= (y * v).sum(1)[:, None] * v
        x += .5 * m[:, None] * y
    return x, int(bad.sum())

def loop(co, t, uv, wid, ptri, pid):
    """one step of Loop subdivision on the welded mesh; pattern coordinates are split linearly and seams stay sewn"""
    def split(tri, n): e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1); k = e[:, 0].astype(np.int64) * n + e[:, 1]; u, i, inv = np.unique(k, return_index=True, return_inverse=True); m = len(tri); a, b, c = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]; return e[i], np.concatenate([np.c_[tri[:, 0], a, c], np.c_[a, tri[:, 1], b], np.c_[c, b, tri[:, 2]], np.c_[a, b, c]]).astype(np.int32)
    n, m = len(co), len(uv); eu, T = split(t, n); eq, Q = split(ptri, m); X = np.concatenate([co, (co[eu[:, 0]] + co[eu[:, 1]]) / 2]); U = np.concatenate([uv, (uv[eq[:, 0]] + uv[eq[:, 1]]) / 2]); W = np.empty(len(U), np.int64); W[Q.ravel()] = T.ravel(); I = np.concatenate([pid, pid[eq[:, 0]]])
    A, B = adjacency(T, len(X)); nb = np.asarray(B.sum(1)).ravel(); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; E = sp.diags(1 / np.maximum(nb, 1)) @ B; w = np.where(nb > 0, np.where(np.arange(len(X)) < n, .5, 0), .75)[:, None]; Y = np.where((nb > 0)[:, None], E @ X, D @ X); return X + w * (Y - X), T, U, W, Q, I

class Surf:
    def __init__(self, name, fix=True):
        q = np.load(HERE + "/cache/%s.npz" % name); self.q = q; self.co, self.t, self.uv, self.ptri, self.pid, self.wid = (q[k] for k in ("co", "tris", "uv", "ptri", "pid", "wid")); self.names = [str(n) for n in q["names"]]
        if name == "collar": self.t, self.ptri = self.t[:, [0, 2, 1]], self.ptri[:, [0, 2, 1]]          # cut wrong side up: the face that shows is the one lying outside when it is folded over
        if fix: self.co, self.bad = heal(self.co, self.t, self.uv, self.wid, self.ptri, hold=np.concatenate([self.wid[q[k]] for k in q.files if k.startswith("edge|hood") and k.endswith("|neck")]) if name == "hood" else (), slide=name == "hood")
        self.prep()
    def prep(self):
        self.n = kit.vertex_normals(self.co, self.t); self.B = {}; d = self.co[self.t]; p = self.uv[self.ptri]; e = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], 2); J = np.stack([d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]], 2) @ np.linalg.inv(e); ar = np.abs(np.linalg.det(e)) / 2; n = len(self.uv); w = np.bincount(self.ptri.ravel(), np.repeat(ar, 3), n); self.J = np.stack([np.bincount(self.ptri.ravel(), np.repeat(ar * J[:, i, k], 3), n) / w for i in range(3) for k in range(2)], 1).reshape(-1, 3, 2)         # dP/du, dP/dv at every pattern vertex
    def locate(self, piece, q):
        i = self.names.index(piece)
        if piece not in self.B: f = np.nonzero(self.pid[self.ptri[:, 0]] == i)[0]; self.B[piece] = (f, kit.BVH(np.c_[self.uv, np.zeros(len(self.uv))], self.ptri[f]))
        f, b = self.B[piece]; t, w, d = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w, d
    def at(self, piece, q, jac=False):
        t, w, _ = self.locate(piece, np.asarray(q, float)); g = lambda a, T: np.einsum("nk,nkj->nj", w, a[T[t]]); n = g(self.n, self.t); n /= np.linalg.norm(n, axis=1, keepdims=True); r = (g(self.co, self.t), n); return r + (np.einsum("nk,nkij->nij", w, self.J[self.ptri[t]]),) if jac else r
    def refine(self, k):
        a = (self.co, self.t, self.uv, self.wid, self.ptri, self.pid)
        for _ in range(k): co, t, uv, wid, ptri, pid = a; a = loop(co, t, uv, wid, ptri, pid)
        s = object.__new__(Surf); s.names = self.names; s.co, s.t, s.uv, s.wid, s.ptri, s.pid = a; return s

def heights(name, s, res, keys=("h",)):
    """evaluate the detail function on every pattern vertex of a surface"""
    import detail; f = detail.FN[name]; out = {k: np.zeros(len(s.uv)) for k in keys}
    for i, n in enumerate(s.names):
        m = np.nonzero(s.pid == i)[0]; r = f(n, s.uv[m], res)
        for k in keys: out[k][m] = r[k]
    return out

def turned(x, t, it):
    """triangles that lie the wrong way round compared with the cloth about them"""
    n = len(x); fn = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]); A, _ = adjacency(t, n); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; v = np.zeros((n, 3))
    for k in range(3): np.add.at(v, t[:, k], fn)
    for _ in range(it): v = .5 * v + .5 * (L @ v)
    m = v[t].mean(1); return (fn * m).sum(1) < -.05 * np.linalg.norm(fn, axis=1) * np.linalg.norm(m, axis=1), L
def untangle(x, t, it=30, rounds=40, tag=None, hold=()):
    """a fold drawn too tight for its mesh doubles back through itself; those few corners are eased until every triangle faces out again"""
    x = x.copy(); x0 = x.copy(); first = None
    for r in range(rounds):
        b, L = turned(x, t, it); first = b.sum() if first is None else first
        if not b.any(): break
        w = np.zeros(len(x)); w[t[b].ravel()] = 1; w = np.maximum(w, .5 * (L @ w > 0)); w[np.asarray(hold, int)] = 0; x += (.6 * w)[:, None] * (L @ x - x)
    if tag: print("  %s: %d triangles were turned over, %d are left, moved up to %.1f mm" % (tag, first, b.sum(), 1e3 * np.linalg.norm(x - x0, axis=1).max()), flush=True)
    return x
def sculpted(name, src, k, res):
    """the high-poly mesh: smooth cloth, refined k times, with every seam and pocket pushed out along the normal"""
    s = Surf(src).refine(k); n = kit.vertex_normals(s.co, s.t); h = heights(name, s, res)["h"]; H = np.bincount(s.wid, h, len(s.co)) / np.maximum(np.bincount(s.wid, minlength=len(s.co)), 1); s.co = s.co + n * H[:, None]; return s

if __name__ == "__main__":
    for a in sys.argv[2:]:
        t0 = time.time(); name, src = a.split(":"); k = int(sys.argv[1]); s = sculpted(name, src, k, .0055 / 2 ** k); np.savez(HERE + "/cache/hi_%s.npz" % name, co=s.co.astype(np.float32), tris=s.t); print("%-8s %d tris %.1fs" % (name, len(s.t), time.time() - t0), flush=True)
