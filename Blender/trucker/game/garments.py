"""The trucker's clothes for the game: undershirt, flannel shirt with sleeves, body warmer, jeans. Light meshes over the same pattern pieces as the sculpt, fitted to it by least squares (after ../../nurse/game/garments.py).
python garments.py mesh | parts | tangents | bake [--res=4096] | measure          one step after the other; without a name: mesh, parts, tangents (Blender), bake, measure
mesh   the fitted light meshes, whole                       -> cache/garments_fit.pkl
parts  weights, what can be seen, inner sides, atlas        -> cache/garments.pkl (format: ../GAME.md)
bake   ../../textures/trucker/game/part/garments_Cloth_*.png  (needs cache/tangents_garments_t.npz from the step tangents; run both again after parts)
The pattern pieces are read from cache/<garment>.npz (edge|piece|name), so nothing of the tailor's scripts has to run again. The vest is padded: its points lie in rows along the quilting, in the valleys, on both flanks and on the crest of every roll."""
import os, sys, time, pickle, subprocess
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="2")))
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; sys.path[:0] = [HERE, ROOT, ROOT + "/kit"]
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.spatial import cKDTree, Delaunay
import tailor as TL
from tailor import *
from game_base import *
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; CACHE = HERE + "/cache"; PART = ROOT + "/../textures/trucker/game/part"; TEX = ROOT + "/../textures/trucker"
tri_normals = lambda x, t: unit(kit.vertex_normals(x, t))
SIDE = dict(l="Left", r="Right"); TEXN = dict(undershirt="Undershirt", shirt="Flannel", vest="Vest", jeans="Jeans"); ALLG = ("undershirt", "shirt", "vest", "jeans")
SIZE = dict(undershirt=.0200, shirt=.0170, vest=.0165, jeans=.0178)          # metres between two points
LEGS = ("front_l", "front_r", "back_l", "back_r"); VEST = ("front_l", "front_r", "back", "collar")
def sewn(name):
    """which edges are sewn to which, as the tailor's scripts have it"""
    o = []
    if name == "undershirt": return [("neckband.low", "undershirt.neck")]
    if name == "jeans": o = [("front_%s.%s" % (s, e), "back_%s.%s" % (s, e)) for s in "lr" for e in ("side", "inseam")] + [("front_l.rise", "front_r.rise"), ("back_l.rise", "back_r.rise"), ("band.start", "band.end")] + [(n + ".waist", "band.bottom_" + n) for n in LEGS]
    if name == "shirt":
        o = [("front_l.cf", "front_r.cf"), ("back.top", "yoke.low")]
        for s in "lr": f, n = "front_%s." % s, "sleeve_%s." % s; o += [(f + "side", "back.side_" + s), (f + "sh", "yoke.sh_" + s), (f + "arm", n + "cap_f"), ("back.arm_" + s, n + "cap_b"), ("yoke.arm_" + s, n + "cap_y"), (n + "under_f", n + "under_b"), (n + "hem", "cuff_%s.top" % s), ("cuff_%s.left" % s, "cuff_%s.right" % s)]
    if name == "vest": o = [("front_%s.%s" % (s, e), "back.%s_%s" % (e, s)) for s in "lr" for e in ("side", "sh")] + [("collar.neck_l", "front_l.neck"), ("collar.neck_b", "back.neck"), ("collar.neck_r", "front_r.neck")]
    return o
OPEN = dict(undershirt=[("neckband", "top"), ("undershirt", "low"), ("undershirt", "left"), ("undershirt", "right")], shirt=[("front_l", "cf_open"), ("front_r", "cf_open"), ("front_l", "neck"), ("front_r", "neck"), ("yoke", "neck"), ("front_l", "hem"), ("front_r", "hem"), ("back", "hem"), ("cuff_l", "bottom"), ("cuff_r", "bottom"), ("collar", "neck"), ("collar", "end_r"), ("collar", "fall"), ("collar", "end_l")],
            vest=[("front_l", "front"), ("front_r", "front"), ("front_l", "hem"), ("front_r", "hem"), ("back", "hem"), ("front_l", "arm"), ("front_r", "arm"), ("back", "arm_l"), ("back", "arm_r"), ("collar", "end_l"), ("collar", "top"), ("collar", "end_r")], jeans=[(n, "hem") for n in LEGS] + [("band", "top")])

# ---------------------------------------------------------------- the sculpt, looked up by its pattern
def loop(co, t, uv, wid, ptri, pid):
    """one step of Loop subdivision, as in ../../drifter/surf.py: exactly what cloth_tex.py did to make cache/final"""
    def adj(t, n): e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A = A + A.T; b = A.copy(); b.data = (b.data == 1).astype(float); b.eliminate_zeros(); A.data[:] = 1; return A, b
    def cut(tri, n): e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1); k = e[:, 0].astype(np.int64) * n + e[:, 1]; u, i, inv = np.unique(k, return_index=True, return_inverse=True); m = len(tri); a, b, c = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]; return e[i], np.concatenate([np.c_[tri[:, 0], a, c], np.c_[a, tri[:, 1], b], np.c_[c, b, tri[:, 2]], np.c_[a, b, c]]).astype(np.int32)
    n, m = len(co), len(uv); eu, T = cut(t, n); eq, Q = cut(ptri, m); X = np.concatenate([co, (co[eu[:, 0]] + co[eu[:, 1]]) / 2]); U = np.concatenate([uv, (uv[eq[:, 0]] + uv[eq[:, 1]]) / 2]); W = np.empty(len(U), np.int64); W[Q.ravel()] = T.ravel(); I = np.concatenate([pid, pid[eq[:, 0]]])
    A, B = adj(T, len(X)); nb = np.asarray(B.sum(1)).ravel(); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; E = sp.diags(1 / np.maximum(nb, 1)) @ B; w = np.where(nb > 0, np.where(np.arange(len(X)) < n, .5, 0), .75)[:, None]; Y = np.where((nb > 0)[:, None], E @ X, D @ X); return X + w * (Y - X), T, U, W, Q, I
class Sculpt:
    """the finished part: welded cloth, pattern places (metres) and where each lies on its own texture (own)"""
    def __init__(self, name):
        q = np.load(ROOT + "/cache/%s.npz" % name); self.q = q; self.names = [str(n) for n in q["names"]]; self.co, self.t, self.uv, self.wid, self.pt, self.pid = loop(q["co"].astype(float), q["tris"], q["uv"].astype(float), q["wid"], q["ptri"], q["pid"]); f = np.load(ROOT + "/cache/final/%s_cloth.npz" % name); m = len(self.uv); self.own = f["uv"][:m].astype(float)
        assert len(f["co"]) == (1 if name == "vest" else 2) * m and np.abs(f["co"][:m] - self.co[self.wid]).max() < 1e-4, "cache/%s.npz is not what cache/final was made of" % name
        self.co = np.zeros_like(self.co); self.co[self.wid] = f["co"][:m]; self.n = tri_normals(self.co, self.t); self.B = {}
        a = []          # pattern -> own texture, per piece: q @ M.T + o
        for i in range(len(self.names)): k = self.pid == i; s = np.linalg.lstsq(np.c_[self.uv[k], np.ones(k.sum())], self.own[k], rcond=None)[0].T; assert np.abs(self.uv[k] @ s[:, :2].T + s[:, 2] - self.own[k]).max() < 1e-4; a.append(s)
        self.M = np.array(a)
    def edge(self, piece, e): return self.q["uv"][self.q["edge|%s|%s" % (piece, e)]].astype(float)
    def edges(self, piece): return [k.split("|")[2] for k in self.q.files if k.startswith("edge|%s|" % piece)]
    def locate(self, piece, q):
        i = self.names.index(piece)
        if piece not in self.B: f = np.nonzero(self.pid[self.pt[:, 0]] == i)[0]; self.B[piece] = (f, kit.BVH(np.c_[self.uv, np.zeros(len(self.uv))], self.pt[f]))
        f, b = self.B[piece]; t, w, d = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w
    def at(self, piece, q): t, w = self.locate(piece, np.asarray(q, float)); return np.einsum("nk,nkj->nj", w, self.co[self.t[t]]), unit(np.einsum("nk,nkj->nj", w, self.n[self.t[t]]))
# ---------------------------------------------------------------- light pattern pieces
ROWQ = np.array([0, .0100, .0300, .0550, .0750]) + .034; PITCH = .085          # rows of points between two lines of quilting: the valley, both flanks, the crest
VROWS = np.sort(np.r_[-.0060, .0045, .0140, .0250, (ROWQ[None] + PITCH * np.arange(8)[:, None]).ravel()]); CROWS = np.array([.0080, .0150, .0215, .0270, .0325, .0390, .0460]); LROWS = np.sort(np.r_[.0100, (np.array([0, .0425]) + .034 + PITCH * np.arange(8)[:, None]).ravel()]); LCROWS = np.array([.0150, .0270, .0390])          # the lining needs only valley and crest
class Quilted(Piece):
    """a piece of the vest: points in rows along the quilting. at[edge]: where along the edge the points lie, 0..1. The edges are the same for shell and lining, only the rows between them differ"""
    plain = False
    def cut(self, e, step):
        """places along an edge: where it crosses the rows, filled up where they are far apart"""
        p = self.edge(e); l = arclen(p); s = np.linspace(0, l[-1], 2001); q = np.stack([np.interp(s, l, p[:, k]) for k in (0, 1)], 1); r = CROWS if self.name == "collar" else VROWS; c = [0., l[-1]]
        if np.ptp(q[:, 1]) > .02: c += [s[i] for v in r for i in np.nonzero((q[:-1, 1] - v) * (q[1:, 1] - v) <= 0)[0][:1]]
        c = np.sort(c); k = [c[0]]
        for a in c[1:-1]:
            if a - k[-1] > .0042 and c[-1] - a > .0042: k.append(a)
        k.append(c[-1]); o = [k[0]]
        for a, b in zip(k[:-1], k[1:]): n = int(np.ceil((b - a) / step)); o += list(a + (b - a) * np.arange(1, n + 1) / n)
        return np.array(o) / l[-1]
    def mesh(self, h, count):
        b, self.eidx, k = [], {}, 0; tot = sum(len(self.at[n]) - 1 for n, _ in self.edges)
        for n, p in self.edges: l = arclen(p) / arclen(p)[-1]; r = np.stack([np.interp(self.at[n], l, p[:, j]) for j in (0, 1)], 1); b.append(r[:-1]); self.eidx[n] = np.arange(k, k + len(r)) % tot; k += len(r) - 1
        b = np.concatenate(b); dens = self.outline; g = []
        for j, v in enumerate((LCROWS if self.plain else CROWS) if self.name == "collar" else LROWS if self.plain else VROWS):
            a = dens; c = np.roll(dens, -1, 0); i = np.nonzero((a[:, 1] > v) != (c[:, 1] > v))[0]; x = np.sort(a[i, 0] + (v - a[i, 1]) / (c[i, 1] - a[i, 1]) * (c[i, 0] - a[i, 0]))
            for x0, x1 in zip(x[::2], x[1::2]):
                lo, hi = [], []
                if self.name[:5] == "front":          # the doubled front edge: where the roll begins and where it ends
                    f = abs(x0 if self.name == "front_l" else x1) < .055; lo, hi = ([.0055, .0150], []) if f and self.name == "front_l" else ([], [.0055, .0150]) if f else ([], [])
                a_, b_ = x0 + (lo[-1] if lo else 0), x1 - (hi[-1] if hi else 0); n = max(1, int(round((b_ - a_) / h))); s = (b_ - a_) / n; m = a_ + s * (np.arange(1, n) if j % 2 else np.arange(n) + .5); m = m[(m - a_ > .45 * s) & (b_ - m > .45 * s)]; u = np.r_[x0 + np.array(lo), m, x1 - np.array(hi)]; g.append(np.c_[u, np.full(len(u), v)])
        g = np.concatenate(g); g = g[inside(b, g)]; g = g[cKDTree(b).query(g)[0] > .0046]; q = np.concatenate([b, g]); T = Delaunay(q).simplices; T = T[inside(b, q[T].mean(1))]; a, d = q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]]; det = a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]; T[det < 0] = T[det < 0][:, [0, 2, 1]]; T = T[np.abs(det) > 4e-7]
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1); have = set(map(tuple, e)); m = [i for i in range(tot) if tuple(sorted((i, (i + 1) % tot))) not in have]
        if m: print("  !", self.name, "boundary edges missing", len(m))
        self.uv, self.tri = q, T.astype(np.int32); return q, self.tri
def pattern(name, S, h, plain=False):
    """the garment as a light mesh on the same pattern. plain: the vest's lining"""
    g = Garment(h); flat = lambda q: np.c_[q, 0 * q[:, 0]]; names = VEST if name == "vest" else [n for n in S.names if n != "lip" and not n.startswith("loop")]
    for n in names: g.add((Quilted if name == "vest" else Piece)(n, [(e, S.edge(n, e)) for e in S.edges(n)], {}), flat)
    for a, b in sewn(name): g.sew(a, b)
    if name == "vest":
        for p in g.P.values(): p.plain = plain; p.at = {e: p.cut(e, .0135 if e in ("sh", "sh_l", "sh_r") or e.startswith("neck") else .0200) for e, _ in p.edges}
        for a, b in g.seams: g.P[b[0]].at[b[1]] = 1 - g.P[a[0]].at[a[1]][::-1]
        c = g.P["collar"]; l = np.r_[0, np.cumsum(np.concatenate([np.diff(c.at[e]) * arclen(c.edge(e))[-1] for e in ("neck_l", "neck_b", "neck_r")]))]; c.at["top"] = 1 - l[::-1] / l[-1]          # its upper edge has the points of its lower one
    g.build()
    if name == "shirt": i = g.pid[g.tri[:, 0]] == g.names.index("collar"); g.tri[i] = g.tri[i][:, [0, 2, 1]]          # the collar's outer side is the one that shows once it is folded
    return g
# ---------------------------------------------------------------- light meshes
class Coarse:
    """fits a light pattern to the sculpt. pre: what stands before the piece's name there (the vest's lining)"""
    def __init__(self, g, name, S, pin=(), pre=""):
        self.g, self.name, self.S, self.pre = g, name, S, pre; self.B = {}; R, C, V, F = [], [], [], []
        for p in g.names: m = np.nonzero(S.pid == S.names.index(pre + p))[0]; t, w = self.loc(p, S.uv[m]); k = len(F); R.append(np.repeat(np.arange(len(m)), 3) + k); C.append(g.wid[g.tri[t]].ravel()); V.append(w.ravel()); F.extend(S.co[S.wid[m]])
        A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (len(F), g.nw)); self.t = g.wid[g.tri].astype(np.int32); Adj = adjacency(self.t, g.nw); L = sp.eye(g.nw) - sp.diags(1 / np.maximum(np.asarray(Adj.sum(1)).ravel(), 1)) @ Adj; N = (A.T @ A); s = N.diagonal().mean(); M = (N + .008 * s * (L.T @ L) + 1e-9 * s * sp.eye(g.nw)).tocsc(); b = A.T @ np.array(F); self.x = np.zeros((g.nw, 3)); free = np.ones(g.nw, bool)
        for p, e in pin: i = g.eid(p, e); self.x[g.wid[i]] = S.at(pre + p, g.uv[i])[0]; free[g.wid[i]] = False          # open edges lie exactly on the sculpt's
        f = sl.splu(M[free][:, free].tocsc()); r = (b - M[:, ~free] @ self.x[~free])[free]; self.x[free] = np.stack([f.solve(r[:, k]) for k in range(3)], 1); e = np.linalg.norm(A @ self.x - np.array(F), axis=1); self.n = tri_normals(self.x, self.t); print("  %-10s %5d triangles, off the sculpt by %.1f mm on average, %.1f at the 99th percentile" % (pre + name, len(g.tri), e.mean() * 1e3, np.percentile(e, 99) * 1e3), flush=True)
    def loc(self, piece, q):
        g = self.g
        if piece not in self.B: f = np.nonzero(g.pid[g.tri[:, 0]] == g.names.index(piece))[0]; self.B[piece] = (f, kit.BVH(np.c_[g.uv, np.zeros(len(g.uv))], g.tri[f]))
        f, b = self.B[piece]; t, w, _ = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w
def split(g, X, u, cut, mid):
    """cuts the chosen sides u[cut] of a garment's triangles at their middles, which come to lie at mid"""
    t = g.tri; n = len(g.uv); m = len(t); e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); inv = np.unique(e, axis=0, return_inverse=True)[1].reshape(3, m).T; k = np.full(len(u), -1); k[cut] = np.arange(cut.sum()) + n; q = u[cut]
    g.uv = np.concatenate([g.uv, (g.uv[q[:, 0]] + g.uv[q[:, 1]]) / 2]); g.pid = np.concatenate([g.pid, g.pid[q[:, 0]]]); g.wid = np.concatenate([g.wid, g.nw + np.arange(len(q))]); g.nw += len(q); X = np.concatenate([X, mid]); o = []
    for f, w in zip(t, k[inv]):
        c = (w >= 0).sum()
        if c == 0: o.append(f); continue
        r = int(np.argmax(w >= 0)) if c == 1 else (int(np.argmin(w >= 0)) + 1) % 3 if c == 2 else 0; a, b, d = np.roll(f, -r); p, q_, z = np.roll(w, -r)
        if c == 1: o += [(a, p, d), (p, b, d)]
        elif c == 2: o += [(p, b, q_)] + ([(a, p, q_), (a, q_, d)] if np.linalg.norm(X[a] - X[q_]) < np.linalg.norm(X[p] - X[d]) else [(a, p, d), (p, q_, d)])
        else: o += [(a, p, z), (p, b, q_), (z, q_, d), (p, q_, z)]
    g.tri = np.array(o, np.int32); return X
def bend_finer(g, C, tol, least, rounds=3, where=None):
    """splits the sides of a light mesh that cut a fold short by more than tol, until none is left or they are shorter than least. The two sides of a seam are never split: they stay equal"""
    S = C.S; X = C.x[g.wid]
    for _ in range(rounds):
        t = g.tri; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, cnt = np.unique(e, axis=0, return_counts=True); m = (g.uv[u[:, 0]] + g.uv[u[:, 1]]) / 2; q = np.zeros((len(u), 3))
        for i, n in enumerate(g.names):
            k = g.pid[u[:, 0]] == i
            if k.any(): q[k] = S.at(C.pre + n, m[k])[0]
        off = np.linalg.norm(q - (X[u[:, 0]] + X[u[:, 1]]) / 2, axis=1); cut = (cnt == 2) & (off > tol) & (np.linalg.norm(X[u[:, 0]] - X[u[:, 1]], axis=1) > least)
        if where is not None: cut &= where(np.array(g.names)[g.pid[u[:, 0]]], m, q)
        if not cut.any(): break
        X = split(g, X, u, cut, q[cut])
def along(g, C, rounds=14):
    """turns the side two triangles share the other way where they then lie along a fold instead of across it"""
    S = C.S; X, U = C.x[g.wid], g.uv; pc = g.pid; tot = 0; way = [0]; x2 = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    def cost(T):
        n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); m = U[T].mean(1); q, k = np.zeros((len(T), 3)), np.zeros((len(T), 3)); w = pc[T[:, 0]]
        for i, nm in enumerate(g.names):
            if (w == i).any(): q[w == i], k[w == i] = S.at(C.pre + nm, m[w == i])
        A = x2(U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]) / 2; e = np.max([np.linalg.norm(X[T[:, i]] - X[T[:, i - 1]], axis=1) for i in range(3)], 0); a3 = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1); off = ((X[T].mean(1) - q) * k).sum(1); c = (n * k).sum(1); way[0] = way[0] or np.sign(np.median(c)); return A, 1 - way[0] * c + .25 * (off / .003) ** 2, np.maximum(e ** 2 / np.maximum(a3, 1e-12) / 3.5 - 1, 0) ** 2
    for r in range(rounds):
        t = g.tri; m = len(t); h = np.concatenate([np.c_[t[:, [k, (k + 1) % 3]], t[:, (k + 2) % 3], np.arange(m)] for k in range(3)]).astype(np.int64); n = len(U); lo, hi = h[:, :2].min(1), h[:, :2].max(1); key = lo * n + hi; o = np.argsort(key, kind="stable"); k = key[o]; i = np.nonzero(k[1:] == k[:-1])[0]; f, b = h[o[i]], h[o[i + 1]]; a_, b_, c_, d_ = f[:, 0], f[:, 1], f[:, 2], b[:, 2]
        A, E, H = cost(t); N1, N2 = np.c_[a_, d_, c_], np.c_[d_, b_, c_]; A1, E1, H1 = cost(N1); A2, E2, H2 = cost(N2); s0 = np.sign(A[f[:, 3]]); ok = (A1 * s0 > 1e-9) & (A2 * s0 > 1e-9); A = np.abs(A); q = A[f[:, 3]] + A[b[:, 3]]; old = A[f[:, 3]] * E[f[:, 3]] + A[b[:, 3]] * E[b[:, 3]] + .06 * q * (H[f[:, 3]] + H[b[:, 3]]); new = np.abs(A1) * E1 + np.abs(A2) * E2 + .06 * q * (H1 + H2); gain = np.where(ok, old - new, 0) / q; used = np.zeros(m, bool); t = t.copy(); c = 0
        for j in np.argsort(-gain):
            if gain[j] < .002: break
            u, v = f[j, 3], b[j, 3]
            if used[u] or used[v]: continue
            used[u] = used[v] = True; t[u], t[v] = N1[j], N2[j]; c += 1
        g.tri = t.astype(np.int32); tot += c
        if c == 0: break
    print("  %s: %d sides turned to follow the folds" % (C.name, tot), flush=True)
def seen_shirt(n, m, q):
    """worth finer folds: sleeves, and of the fronts what the open vest shows"""
    s = np.char.startswith(n, "sleeve"); return s | (np.char.startswith(n, "front") & (np.abs(q[:, 0]) < .19))
def mesh(only=None):
    f_ = CACHE + "/garments_fit.pkl"; out = pickle.load(open(f_, "rb")) if only and os.path.exists(f_) else {}
    for nm in only or ALLG:
        S = Sculpt(nm); TL.ROWS.clear(); TL.LINES.clear()
        if nm == "shirt": w = S.edge("collar", "end_r")[0, 0]; TL.LINES["collar"] = [np.c_[np.linspace(.008 + o, w - .008 - o, int(w / .0165)), np.full(int(w / .0165), v)] for v, o in ((.014, .006), (.0300, 0), (.0375, .006), (.058, 0))]          # the fold of the collar lies between the two middle rows
        g = pattern(nm, S, SIZE[nm]); TL.LINES.clear(); pin = OPEN[nm]; C = Coarse(g, nm, S, pin)
        if nm == "jeans": bend_finer(g, C, .0019, .0100, 2, lambda n, m, q: (n != "band") & (q[:, 2] < .97)); C = Coarse(g, nm, S, pin)
        if nm == "shirt": bend_finer(g, C, .0019, .0095, 2, seen_shirt); C = Coarse(g, nm, S, pin)
        if nm == "vest": bend_finer(g, C, .0019, .0100, 1); C = Coarse(g, nm, S, pin)
        for _ in range(2): along(g, C); C = Coarse(g, nm, S, pin)
        f = np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]]); q = np.zeros((len(C.t), 3)); c = g.uv[g.tri].mean(1); pc = g.pid[g.tri[:, 0]]
        for i, n in enumerate(g.names): q[pc == i] = S.at(n, c[pc == i])[1]
        print("  %s: %d faces look the wrong way, smallest %.2f cm2" % (nm, ((f * q).sum(1) < 0).sum(), np.linalg.norm(f, axis=1).min() / 2 * 1e4)); out[nm] = dict(name=nm, names=g.names, uv=g.uv, tri=g.tri, pid=g.pid, wid=g.wid, nw=g.nw, x=C.x, n=C.n, t=C.t, edges={(p, e): g.eid(p, e) for p in g.names for e in g.P[p].eidx})
        if nm == "vest": g = pattern(nm, S, .0290, True); C = Coarse(g, nm, S, pin, "lin_"); along(g, C); C = Coarse(g, nm, S, pin, "lin_"); out["lining"] = dict(name="vest", names=g.names, uv=g.uv, tri=g.tri, pid=g.pid, wid=g.wid, nw=g.nw, x=C.x, n=C.n, t=C.t, edges={(p, e): g.eid(p, e) for p in g.names for e in g.P[p].eidx})
    pickle.dump(out, open(f_, "wb"))

if __name__ == "__main__":
    kw = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a[:2] == "--"); do = [a for a in sys.argv[1:] if a[:2] != "--"] or ["mesh", "parts", "tangents", "bake", "measure"]; t0 = time.time()
    if "mesh" in do: mesh(kw["only"].split("+") if "only" in kw else None); print("mesh %.1fs" % (time.time() - t0), flush=True)
    if {"parts", "tangents", "bake", "measure"} & set(do):
        import garments_parts as GP
        if "parts" in do: GP.parts(); print("parts %.1fs" % (time.time() - t0), flush=True)
        if "tangents" in do: GP.tangents(); print("tangents %.1fs" % (time.time() - t0), flush=True)
        if "bake" in do: GP.bake(int(kw.get("res", 4096))); print("bake %.1fs" % (time.time() - t0), flush=True)
        if "measure" in do: GP.measure()
