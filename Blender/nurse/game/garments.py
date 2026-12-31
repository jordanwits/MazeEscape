"""The nurse's clothes for the game: scrub top, trousers, cardigan, buttons. Light meshes over the same pattern pieces as the sculpt, fitted to it by least squares (after ../../drifter/game.py).
python garments.py mesh | parts | tangents | bake [--res=4096] | measure          one step after the other; without a name: mesh, parts, tangents (Blender), bake, measure
mesh   the fitted light meshes, whole                       -> cache/garments_fit.pkl
parts  weights, what can be seen, inner sides, atlas        -> cache/garments.pkl (format: ../GAME.md)
bake   ../../textures/nurse/game/part/garments_Cloth_*.png  (needs cache/tangents_garments_t.npz from the step tangents; run both again after parts)"""
import os, sys, time, pickle, subprocess
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="2")))
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; sys.path[:0] = [HERE, ROOT, ROOT + "/kit"]
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.spatial import cKDTree
import tailor as TL
from tailor import *
from game_base import *
import top as TP, trousers as TR, cardigan as CD
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; CACHE = HERE + "/cache"; PART = ROOT + "/../textures/nurse/game/part"; TEX = ROOT + "/../textures/nurse"
tri_normals = lambda x, t: unit(kit.vertex_normals(x, t))
SIDE = dict(l="Left", r="Right"); TEXN = dict(top="Scrub_Top", trousers="Scrub_Trousers", cardigan="Cardigan")
SIZE = dict(top=.0140, trousers=.0155, cardigan=.0150)          # metres between two points
OPEN = dict(top=[("front", e) for e in ("hem", "vent_l", "vent_r", "neck_l", "neck_r")] + [("back", e) for e in ("hem", "vent_l", "vent_r", "neck")], trousers=[(n, "hem") for n in ("front_l", "front_r", "back_l", "back_r")],
            cardigan=[("band", "free"), ("band", "end_l"), ("band", "end_r"), ("rib_l", "bottom"), ("rib_r", "bottom"), ("rib_b", "bottom"), ("cuff_l", "bottom"), ("cuff_r", "bottom")])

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
        q = np.load(ROOT + "/cache/%s.npz" % name); self.names = [str(n) for n in q["names"]]; self.co, self.t, self.uv, self.wid, self.pt, self.pid = loop(q["co"].astype(float), q["tris"], q["uv"].astype(float), q["wid"], q["ptri"], q["pid"]); f = np.load(ROOT + "/cache/final/%s_cloth.npz" % name); m = len(self.uv); self.own = f["uv"][:m].astype(float)
        assert len(f["co"]) == 2 * m and np.abs(f["co"][:m] - self.co[self.wid]).max() < 1e-4, "cache/%s.npz is not what cache/final was made of" % name
        self.co = np.zeros_like(self.co); self.co[self.wid] = f["co"][:m]; self.n = tri_normals(self.co, self.t); self.B = {}
        a = []          # pattern -> own texture, per piece: q @ M.T + o
        for i in range(len(self.names)): k = self.pid == i; s = np.linalg.lstsq(np.c_[self.uv[k], np.ones(k.sum())], self.own[k], rcond=None)[0].T; assert np.abs(self.uv[k] @ s[:, :2].T + s[:, 2] - self.own[k]).max() < 1e-4; a.append(s)
        self.M = np.array(a)
    def locate(self, piece, q):
        i = self.names.index(piece)
        if piece not in self.B: f = np.nonzero(self.pid[self.pt[:, 0]] == i)[0]; self.B[piece] = (f, kit.BVH(np.c_[self.uv, np.zeros(len(self.uv))], self.pt[f]))
        f, b = self.B[piece]; t, w, d = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w
    def at(self, piece, q): t, w = self.locate(piece, np.asarray(q, float)); return np.einsum("nk,nkj->nj", w, self.co[self.t[t]]), unit(np.einsum("nk,nkj->nj", w, self.n[self.t[t]]))
# ---------------------------------------------------------------- light meshes
class Coarse:
    def __init__(self, g, name, S, pin=()):
        self.g, self.name, self.S = g, name, S; self.B = {}; R, C, V, F = [], [], [], []
        for i, p in enumerate(S.names): m = np.nonzero(S.pid == i)[0]; t, w = self.loc(p, S.uv[m]); k = len(F); R.append(np.repeat(np.arange(len(m)), 3) + k); C.append(g.wid[g.tri[t]].ravel()); V.append(w.ravel()); F.extend(S.co[S.wid[m]])
        A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (len(F), g.nw)); self.t = g.wid[g.tri].astype(np.int32); Adj = adjacency(self.t, g.nw); L = sp.eye(g.nw) - sp.diags(1 / np.maximum(np.asarray(Adj.sum(1)).ravel(), 1)) @ Adj; N = (A.T @ A); s = N.diagonal().mean(); M = (N + .012 * s * (L.T @ L) + 1e-9 * s * sp.eye(g.nw)).tocsc(); b = A.T @ np.array(F); self.x = np.zeros((g.nw, 3)); free = np.ones(g.nw, bool)
        for p, e in pin: i = g.eid(p, e); self.x[g.wid[i]] = S.at(p, g.uv[i])[0]; free[g.wid[i]] = False          # open edges lie exactly on the sculpt's
        f = sl.splu(M[free][:, free].tocsc()); r = (b - M[:, ~free] @ self.x[~free])[free]; self.x[free] = np.stack([f.solve(r[:, k]) for k in range(3)], 1); e = np.linalg.norm(A @ self.x - np.array(F), axis=1); self.n = tri_normals(self.x, self.t); print("  %-9s %5d triangles, off the sculpt by %.1f mm on average, %.1f at the 99th percentile" % (name, len(g.tri), e.mean() * 1e3, np.percentile(e, 99) * 1e3), flush=True)
    def loc(self, piece, q):
        g = self.g
        if piece not in self.B: f = np.nonzero(g.pid[g.tri[:, 0]] == g.names.index(piece))[0]; self.B[piece] = (f, kit.BVH(np.c_[g.uv, np.zeros(len(g.uv))], g.tri[f]))
        f, b = self.B[piece]; t, w, _ = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w
    def pieces(self, *start): return np.unique(self.g.wid[np.isin(self.g.pid, [i for i, n in enumerate(self.g.names) if n.startswith(start)])])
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
            if k.any(): q[k] = S.at(n, m[k])[0]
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
            if (w == i).any(): q[w == i], k[w == i] = S.at(nm, m[w == i])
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
def mesh():
    P = TL.pose(); out = {}
    for nm, M in (("top", TP), ("trousers", TR), ("cardigan", CD)):
        S = Sculpt(nm); TL.ROWS.clear()
        if nm == "cardigan": TL.ROWS.update({k: v for k, v in dict(front_l=dict(arm=3), front_r=dict(arm=3), back=dict(arm_l=3, arm_r=3), sleeve_l=dict(cap_f=2, cap_b=2), sleeve_r=dict(cap_f=2, cap_b=2)).items()})
        g = M.make(SIZE[nm], P); TL.ROWS.clear(); pin = OPEN[nm]; C = Coarse(g, nm, S, pin)
        if nm == "trousers": bend_finer(g, C, .0016, .0085, 2, lambda n, m, q: q[:, 2] < .97); C = Coarse(g, nm, S, pin)
        if nm == "top": bend_finer(g, C, .0016, .0085, 1, lambda n, m, q: n == "front"); C = Coarse(g, nm, S, pin)
        if nm == "cardigan": bend_finer(g, C, .0022, .0085, 1); C = Coarse(g, nm, S, pin)
        for _ in range(2 if nm != "cardigan" else 1): along(g, C); C = Coarse(g, nm, S, pin)
        f = np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]]); q = np.zeros((len(C.t), 3)); c = g.uv[g.tri].mean(1); pc = g.pid[g.tri[:, 0]]
        for i, n in enumerate(g.names): q[pc == i] = S.at(n, c[pc == i])[1]
        print("  %s: %d faces look the wrong way, smallest %.2f cm2" % (nm, ((f * q).sum(1) < 0).sum(), np.linalg.norm(f, axis=1).min() / 2 * 1e4)); out[nm] = dict(name=nm, names=g.names, uv=g.uv, tri=g.tri, pid=g.pid, wid=g.wid, nw=g.nw, x=C.x, n=C.n, t=C.t, edges={(p, e): g.eid(p, e) for p in g.names for e in g.P[p].eidx})
    pickle.dump(out, open(CACHE + "/garments_fit.pkl", "wb"))

if __name__ == "__main__":
    kw = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a[:2] == "--"); do = [a for a in sys.argv[1:] if a[:2] != "--"] or ["mesh", "parts", "tangents", "bake", "measure"]; t0 = time.time()
    if "mesh" in do: mesh(); print("mesh %.1fs" % (time.time() - t0), flush=True)
    if {"parts", "tangents", "bake", "measure"} & set(do):
        import garments_parts as GP
        if "parts" in do: GP.parts(); print("parts %.1fs" % (time.time() - t0), flush=True)
        if "tangents" in do: GP.tangents(); print("tangents %.1fs" % (time.time() - t0), flush=True)
        if "bake" in do: GP.bake(int(kw.get("res", 4096))); print("bake %.1fs" % (time.time() - t0), flush=True)
        if "measure" in do: GP.measure()
