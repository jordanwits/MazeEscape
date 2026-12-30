"""The game mesh. Every piece is a clean, light mesh laid over the same pattern (or grid) as the high-poly sculpt, fitted to it by
least squares, so each texel knows exactly which spot of the sculpt it shows and nothing has to be guessed by ray casting.

Writes cache/game.npz: parts with A-pose positions, normals, four-bone weights, island coordinates and what the bake needs."""
from tailor import *
import pickle
import scipy.sparse as sp, scipy.sparse.linalg as sl
from surf import Surf, sculpted, adjacency, untangle
import detail as D, jacket as JK, hoodie as HD, jeans as JN, collar as CO, hood as HO, boots as BT, parts as PT, posed, pack, fringe as FG
from hands import frame as palm_frame
import fit

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def tri_normals(x, t): return unit(kit.vertex_normals(x, t))

# ---------------------------------------------------------------- poses
def rmin(a, b):
    """smallest rotation taking direction a to b"""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float)); v = np.cross(a, b); s = np.linalg.norm(v); return np.eye(3) if s < 1e-9 else rot(v / s, np.degrees(np.arctan2(s, a @ b)))
HEAD = eval(os.environ.get("HEAD", "(.00050, .00080, .0013)")); HAND = (.00052, .00070, .0010)          # metres a flat face may sit off the hand's sculpt before it is split, per size
LOOSE = float(os.environ.get("LOOSE", .95))          # how much of the thighs' pull a jacket or hoodie ignores
STRETCH = dict(LeftArm=1.035, RightArm=1.035, LeftForeArm=1.06, RightForeArm=1.06, LeftLeg=1.03, RightLeg=1.03)
def t_pose():
    """arms straight out, palms down, legs straight down, feet forward: what the Humanoid importer expects"""
    R = {n.replace("mixamorig:", ""): (np.array(h), np.array(t)) for n, p, h, t in BONES}; par = {n.replace("mixamorig:", ""): (p or "").replace("mixamorig:", "") for n, p, h, t in BONES}; G = {}; d = lambda n: unit(R[n][1] - R[n][0])
    for s, k in (("Left", 1), ("Right", -1)):
        x = np.array([k, 0, 0.]); a = d(s + "Arm"); G[s + "Shoulder"] = rot((0, 1, 0), -2 * k); th = np.degrees(np.arctan2(-a[2], a[0] * k)); g = rot((0, 1, 0), -th * k); G[s + "Arm"] = rmin(g @ a, x) @ g; f = d(s + "ForeArm"); g = rmin(G[s + "Arm"] @ f, x) @ G[s + "Arm"]
        h = d(s + "Hand"); q = rmin(g @ h, x) @ g; b = palm_frame() * (k, 1, 1); b = b if (q @ b)[2] > 0 else -b; b = q @ b; tw = np.degrees(np.arctan2(b[1], b[2])) * k; G[s + "ForeArm"] = rot(x, .6 * tw) @ g; G[s + "Hand"] = rot(x, tw) @ q
        for i, fn in enumerate(("Index", "Middle", "Ring", "Pinky")):
            for j in (1, 2, 3):
                n = "%sHand%s%d" % (s, fn, j); p = G[par[n]]; v = p @ d(n) if j > 1 else G[s + "Hand"] @ d(n); sp_ = np.clip(np.degrees(np.arctan2(v[1], v[0] * k)), -14, 14) * .55 if j == 1 else np.degrees(np.arctan2(last[1], last[0] * k)); c = (5, 12, 20)[j - 1]; last = np.array([k * np.cos(np.radians(sp_)) * np.cos(np.radians(c)), np.sin(np.radians(sp_)) * np.cos(np.radians(c)), -np.sin(np.radians(c))]); G[n] = rmin(v, last) @ p
        u = d(s + "UpLeg"); z = lambda a: rot((0, 0, 1), -a * k); G[s + "UpLeg"] = z(11) @ rmin(u, (0, -.030, -1)); l = d(s + "Leg"); G[s + "Leg"] = rmin(z(17) @ l, (0, .060, -1)) @ z(17); f = d(s + "Foot"); g = z(np.degrees(np.arctan2(f[0] * k, -f[1]))); G[s + "Foot"] = g; G[s + "ToeBase"] = g
    turns = {n: G.get(par[n], np.eye(3)).T @ g for n, g in G.items()}; return Pose(BONES, turns=turns, stretch=STRETCH, scale=joints.SCALE, lift=joints.LIFT)

def limit(W, n=4, least=.008):
    """at most four bones a point, without a jump: the fifth strongest weight is taken off all of them, so a bone has faded to nothing where it drops out"""
    f = np.maximum(-np.partition(-W, n, axis=1)[:, n:n + 1], np.minimum(least, .2 * W.max(1, keepdims=True))); W = np.maximum(W - f, 0); return W / W.sum(1, keepdims=True)

def blend(W, PA, PT_):
    """per-vertex matrices taking the T-pose to the A-pose"""
    M = np.stack([PA.A[b] @ np.linalg.inv(PT_.A[b]) for b in range(len(NAMES))]); t = np.stack([PA.t[b] - M[b] @ PT_.t[b] for b in range(len(NAMES))]); return np.einsum("vb,bij->vij", W, M), W @ t

class BodyWeights:
    """weights copied from the nearest bare skin, but only from the limbs a piece of clothing may follow"""
    def __init__(self, man, P): self.x = man.at(P); self.t, self.W = man.t, man.W; self.dom = np.argmax(self.W[self.t].sum(1), 1); self.c = {}
    def __call__(self, x, bones):
        k = tuple(sorted(bones))
        if k not in self.c: m = np.isin(self.dom, [IX[b] for b in k]); self.c[k] = (self.t[m], kit.BVH(self.x, self.t[m]))
        t, B = self.c[k]; i, b, _ = B.closest(x); w = np.einsum("nk,nkb->nb", b, self.W[t[i]]); keep = np.zeros(len(NAMES)); keep[[IX[b] for b in k]] = 1; w = w * keep; return w / np.maximum(w.sum(1, keepdims=True), 1e-9)
TORSO = ["Hips", "Spine", "Spine1", "Spine2", "LeftShoulder", "RightShoulder", "Neck", "LeftUpLeg", "RightUpLeg"]
SLEEVE = lambda s: [s + "Shoulder", s + "Arm", s + "ForeArm", s + "Hand"]
def smooth_w(W, t, n, it):
    A, _ = adjacency(t, n); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(it): W = .5 * W + .5 * (L @ W)
    return W

# ---------------------------------------------------------------- cloth
class Coarse:
    """light mesh over a garment's pattern, fitted to the sculpt"""
    def __init__(self, g, name, src, res=.0028, pin=(), bend={}):
        self.g, self.name = g, name; S = sculpted(name, src, 1, res); self.B = {}; R, C, V, F = [], [], [], []
        for i, p in enumerate(S.names):
            m = np.nonzero(S.pid == i)[0]; t, w = self.loc(p, S.uv[m]); k = len(F); R.append(np.repeat(np.arange(len(m)), 3) + k); C.append(g.wid[g.tri[t]].ravel()); V.append(w.ravel()); F.extend(S.co[S.wid[m]])
        A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (len(F), g.nw)); self.t = g.wid[g.tri].astype(np.int32); Adj, _ = adjacency(self.t, g.nw); L = sp.eye(g.nw) - sp.diags(1 / np.maximum(np.asarray(Adj.sum(1)).ravel(), 1)) @ Adj; N = (A.T @ A); s = N.diagonal().mean(); M = (N + .012 * s * (L.T @ L) + 1e-9 * s * sp.eye(g.nw)).tocsc(); b = A.T @ np.array(F); self.x = np.zeros((g.nw, 3)); free = np.ones(g.nw, bool)
        if bend:          # so does the bend of a fold
            S.prep(); on = on_lines(g, bend)
            for p in bend: i = np.nonzero(on & (g.pid == g.names.index(p)))[0]; self.x[g.wid[i]] = S.at(p, g.uv[i])[0]; free[g.wid[i]] = False
        if pin:          # open edges lie exactly on the sculpt's, corners included; left to the fit they would draw in
            S.prep()
            for p, e in pin: i = g.eid(p, e); self.x[g.wid[i]] = S.at(p, g.uv[i])[0]; free[g.wid[i]] = False
        f = sl.splu(M[free][:, free].tocsc()); r = (b - M[:, ~free] @ self.x[~free])[free]; self.x[free] = np.stack([f.solve(r[:, k]) for k in range(3)], 1); self.S = S
        e = np.linalg.norm(A @ self.x - np.array(F), axis=1); self.n = tri_normals(self.x, self.t); print("  %-7s %5d tris, off the sculpt by %.1f mm on average, %.1f at the 99th percentile" % (name, len(g.tri), e.mean() * 1e3, np.percentile(e, 99) * 1e3), flush=True)
    def ease(self, it=30, hold=()): self.x = untangle(self.x, self.t, it, tag=self.name, hold=hold); self.n = tri_normals(self.x, self.t)
    def loc(self, piece, q):
        g = self.g
        if piece not in self.B: f = np.nonzero(g.pid[g.tri[:, 0]] == g.names.index(piece))[0]; self.B[piece] = (f, kit.BVH(np.c_[g.uv, np.zeros(len(g.uv))], g.tri[f]))
        f, b = self.B[piece]; t, w, _ = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w
    def at(self, piece, q, *fields):
        t, w = self.loc(piece, q); return [np.einsum("nk,nkj->nj", w, a[self.t[t]]) for a in fields]

def on_lines(g, lines): return near_lines(g, lines, 1e-6)
def near_lines(g, lines, d):
    """which pattern points of a garment lie closer than d to these lines (piece -> lines of points). With a tiny d: the points of the lines, and those put in between two of them"""
    o = np.zeros(len(g.uv), bool)
    for n, L in lines.items():
        k = np.nonzero(g.pid == g.names.index(n))[0]; q = g.uv[k]
        for l in L: a, e = l[:-1], np.diff(l, axis=0); t = np.clip(((q[:, None] - a) * e).sum(2) / (e ** 2).sum(1), 0, 1); o[k] |= np.linalg.norm(q[:, None] - a - t[..., None] * e, axis=2).min(1) < d
    return o

def split(g, X, u, cut, mid):
    """cuts the chosen sides u[cut] of a garment's triangles at their middles, which come to lie at mid"""
    t = g.tri; n = len(g.uv); m = len(t); e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); inv = np.unique(e, axis=0, return_inverse=True)[1].reshape(3, m).T; k = np.full(len(u), -1); k[cut] = np.arange(cut.sum()) + n; q = u[cut]
    g.uv = np.concatenate([g.uv, (g.uv[q[:, 0]] + g.uv[q[:, 1]]) / 2]); g.pid = np.concatenate([g.pid, g.pid[q[:, 0]]]); g.wid = np.concatenate([g.wid, g.nw + np.arange(len(q))]); g.nw += len(q); X = np.concatenate([X, mid]); o = []
    for f, w in zip(t, k[inv]):
        c = (w >= 0).sum()
        if c == 0: o.append(f); continue
        r = int(np.argmax(w >= 0)) if c == 1 else (int(np.argmin(w >= 0)) + 1) % 3 if c == 2 else 0; a, b, d = np.roll(f, -r); p, q_, z = np.roll(w, -r)          # p on ab, q_ on bd, z on da
        if c == 1: o += [(a, p, d), (p, b, d)]
        elif c == 2: o += [(p, b, q_)] + ([(a, p, q_), (a, q_, d)] if np.linalg.norm(X[a] - X[q_]) < np.linalg.norm(X[p] - X[d]) else [(a, p, d), (p, q_, d)])
        else: o += [(a, p, z), (p, b, q_), (z, q_, d), (p, q_, z)]
    g.tri = np.array(o, np.int32); return X

def finer(g, C, near, reach, size):
    """splits the light mesh near the given points until its sides are shorter than size, so two layers meet in a clean line there. Outlines stay as they are"""
    T = cKDTree(near); X = C.x[g.wid]
    for _ in range(4):
        t = g.tri; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, cnt = np.unique(e, axis=0, return_counts=True); mid = (X[u[:, 0]] + X[u[:, 1]]) / 2; cut = (cnt == 2) & (np.linalg.norm(X[u[:, 0]] - X[u[:, 1]], axis=1) > size) & (T.query(mid)[0] < reach)
        if not cut.any(): break
        X = split(g, X, u, cut, mid[cut])

def bend_finer(g, C, tol, least, rounds=3, clear=0.):
    """splits the sides of a light mesh that cut a fold short by more than tol, until none is left or they are shorter than least. What lies closer than clear to the edge of its piece stays"""
    S = C.S; S.prep(); X = C.x[g.wid]
    for _ in range(rounds):
        t = g.tri; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, cnt = np.unique(e, axis=0, return_counts=True); m = (g.uv[u[:, 0]] + g.uv[u[:, 1]]) / 2; q = np.zeros((len(u), 3))
        for i, n in enumerate(g.names): k = g.pid[u[:, 0]] == i; q[k] = S.at(n, m[k])[0]
        off = np.linalg.norm(q - (X[u[:, 0]] + X[u[:, 1]]) / 2, axis=1); cut = (cnt == 2) & (off > tol) & (np.linalg.norm(X[u[:, 0]] - X[u[:, 1]], axis=1) > least)
        if clear: o = u[cnt == 1]; k = np.linspace(0, 1, 7)[:, None, None]; o = np.c_[(g.uv[o[:, 0]] * (1 - k) + g.uv[o[:, 1]] * k).reshape(-1, 2), np.tile(g.pid[o[:, 0]] * 9., 7)]; cut &= cKDTree(o).query(np.c_[m, g.pid[u[:, 0]] * 9.])[0] > clear
        if not cut.any(): break
        X = split(g, X, u, cut, q[cut])

def along(g, C, rounds=14, bend={}):
    """turns the side two triangles share the other way where they then lie along a fold instead of across it. Costs nothing, and slivers and corners that face into the cloth go away. (not for jacket and hoodie: round a moving shoulder an even mesh folds more quietly)"""
    S = C.S; S.prep(); X, U = C.x[g.wid], g.uv; pc = g.pid; tot = 0; way = [0]; on = on_lines(g, bend); x2 = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    def cost(T):
        n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); m = U[T].mean(1); q, k = np.zeros((len(T), 3)), np.zeros((len(T), 3)); w = pc[T[:, 0]]
        for i, nm in enumerate(g.names):
            if (w == i).any(): q[w == i], k[w == i] = S.at(nm, m[w == i])
        A = x2(U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]) / 2; e = np.max([np.linalg.norm(X[T[:, i]] - X[T[:, i - 1]], axis=1) for i in range(3)], 0); a3 = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1); off = ((X[T].mean(1) - q) * k).sum(1); c = (n * k).sum(1); way[0] = way[0] or np.sign(np.median(c)); return A, 1 - way[0] * c + .25 * (off / .003) ** 2, np.maximum(e ** 2 / np.maximum(a3, 1e-12) / 3.5 - 1, 0) ** 2
    for r in range(rounds):
        t = g.tri; m = len(t); h = np.concatenate([np.c_[t[:, [k, (k + 1) % 3]], t[:, (k + 2) % 3], np.arange(m)] for k in range(3)]).astype(np.int64); n = len(U); lo, hi = h[:, :2].min(1), h[:, :2].max(1); key = lo * n + hi; o = np.argsort(key, kind="stable"); k = key[o]; i = np.nonzero(k[1:] == k[:-1])[0]; f, b = h[o[i]], h[o[i + 1]]; a_, b_, c_, d_ = f[:, 0], f[:, 1], f[:, 2], b[:, 2]          # triangles (a,b,c) and (b,a,d)
        A, E, H = cost(t); N1, N2 = np.c_[a_, d_, c_], np.c_[d_, b_, c_]; A1, E1, H1 = cost(N1); A2, E2, H2 = cost(N2); s0 = np.sign(A[f[:, 3]]); ok = (A1 * s0 > 1e-9) & (A2 * s0 > 1e-9); A = np.abs(A); q = A[f[:, 3]] + A[b[:, 3]]; old = A[f[:, 3]] * E[f[:, 3]] + A[b[:, 3]] * E[b[:, 3]] + .06 * q * (H[f[:, 3]] + H[b[:, 3]]); new = np.abs(A1) * E1 + np.abs(A2) * E2 + .06 * q * (H1 + H2); gain = np.where(ok & ~(on[a_] & on[b_]), old - new, 0) / q; used = np.zeros(m, bool); t = t.copy(); c = 0
        for j in np.argsort(-gain):
            if gain[j] < .002: break
            u, v = f[j, 3], b[j, 3]
            if used[u] or used[v]: continue
            used[u] = used[v] = True; t[u], t[v] = N1[j], N2[j]; c += 1
        g.tri = t.astype(np.int32); tot += c
        if c == 0: break
    print("  %s: %d sides turned to follow the folds" % (C.name, tot), flush=True)

def settled(g, name, src, pin=(), rounds=2, C=None, bend={}):
    """the light mesh with its sides turned along the folds and fitted again"""
    C = C or Coarse(g, name, src, pin=pin, bend=bend)
    for _ in range(rounds): along(g, C, bend=bend); C = Coarse(g, name, src, pin=pin, bend=bend)
    return C

class Bag:
    def __init__(self): self.p = []; self.isl = {}
    def add(self, name, group, mat, x, n, W, t, uv, isl, kind, **meta):
        """uv: per corner, metres. isl: one name or one per triangle. kind says how the bake looks this part up"""
        t = np.asarray(t, np.int32); u, inv = np.unique(t, return_inverse=True)
        self.p.append(dict(name=name, group=group, mat=mat, x=x[u], n=unit(n[u]), W=limit(W[u]), t=inv.reshape(-1, 3).astype(np.int32), uv=np.asarray(uv, float), isl=np.array([isl] * len(t)) if isinstance(isl, str) else np.asarray(isl), kind=kind, **{k: (v[u] if isinstance(v, np.ndarray) and len(v) == len(x) and k[:2] == "v_" else v) for k, v in meta.items()}))
    def tris(self): return sum(len(p["t"]) for p in self.p)

def cloth_part(bag, C, name, group, keep=None, piece_group=None, W=None):
    g = C.g; tp = g.pid[g.tri[:, 0]]; cen = g.uv[g.tri].mean(1); ok = np.ones(len(g.tri), bool) if keep is None else keep if isinstance(keep, np.ndarray) else keep(np.array(g.names)[tp], cen); gr = np.array([(piece_group or {}).get(g.names[i], group) for i in tp]); isl = np.array(["%s/%s" % (name, g.names[i]) for i in tp])
    for q in np.unique(gr): m = ok & (gr == q); bag.add(name, q, "cloth", C.x, C.n, W, C.t[m], g.uv[g.tri[m]], isl[m], "cloth", garment=name)

def tuck(X, q, C, fixed, least=.0011, rounds=40):
    """a lining lies behind the cloth everywhere, not only at its corners: a flat face must not cut through the floor of a fold. The first `fixed` points hold the edge and stay"""
    B = kit.BVH(C.x, C.t); n = np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]]); n = unit(n); b = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6.; X = X.copy()
    for _ in range(rounds):
        p = np.einsum("kj,tjc->tkc", b, X[q]).reshape(-1, 3); f, w, _ = B.closest(p); h = ((p - np.einsum("nk,nkj->nj", w, C.x[C.t[f]])) * n[f]).sum(1) + least; bad = np.nonzero(h > 1e-5)[0]
        if not len(bad): break
        push = np.zeros_like(X); most = np.zeros(len(X)); v = q[bad // len(b)]; k = b[bad % len(b)]
        for j in range(3): a = h[bad] * k[:, j] / np.maximum((k ** 2).sum(1), .3); o = np.argsort(a); s = v[o, j]; a = a[o]; g = a > most[s]; most[s[g]] = a[g]; push[s[g]] = -n[f[bad[o[g]]]] * a[g][:, None]
        push[:fixed] = 0; X += push
    return X
def edge_band(bag, C, name, group, piece, edge, W, t=.0032, depth=.06, rows=2, liner="lining", rng=None, k_uv=1.0, rim=True):
    """gives an open edge its thickness and turns the cloth's inside visible for a hand's width"""
    g = C.g; e = g.eid(piece, edge) if isinstance(edge, str) else np.concatenate([g.eid(piece, q)[min(k, 1):] for k, q in enumerate(edge)])          # several edges in a row make one band, mitred at the corners
    if rng is not None: v = g.uv[e]; m = rng(v); e = e[m]
    p = g.uv[e]; tg = unit(np.gradient(p, axis=0)); inn = np.c_[-tg[:, 1], tg[:, 0]]; w = g.wid[e]; x, n = C.x[w], C.n[w]; T = unit(np.gradient(x, axis=0)); o = unit(np.cross(T, n)); o *= np.sign((o * (x - C.at(piece, p + inn * .004, C.x)[0])).sum()); m = len(e); i = np.arange(m - 1)
    X = np.concatenate([x, x - n * t * .5 + o * t * .35, x - n * t]); N = np.concatenate([n + .9 * o, o, -n + .9 * o]); U = np.concatenate([p, p - inn * t * .6, p - inn * t * 1.2]); q = np.concatenate([np.c_[i + a, i + a + m, i + a + m + 1] for a in (0, m)] + [np.c_[i + a, i + a + m + 1, i + a + 1] for a in (0, m)])
    if (np.cross(X[q[0, 1]] - X[q[0, 0]], X[q[0, 2]] - X[q[0, 0]]) @ (N[q[0, 0]] + N[q[0, 1]])) < 0: q = q[:, [0, 2, 1]]
    if rim: bag.add(name + ".rim", group, "cloth", X, N, np.tile(W[w], (3, 1)), q, U[q], "%s/%s" % (name, piece), "rim", garment=name)
    if not rows: return
    s = arclen(p); L = [];
    for k in range(rows + 1): d = depth * k / rows; y, ny, wy = C.at(piece, p + inn * d, C.x, C.n, W); ny = unit(ny); L.append((y - ny * (t if k == 0 else t * (1.9 if edge == "cf" else 1.25)), -ny, wy, np.c_[s * k_uv, np.full(m, d)]))
    X, N, Wy, U = (np.concatenate([l[j] for l in L]) for j in range(4)); q = np.concatenate([np.c_[np.concatenate([i, i]) + a * m, np.concatenate([i + 1, i + m + 1]) + a * m, np.concatenate([i + m + 1, i + m]) + a * m] for a in range(rows)]); c = np.cross(X[q[:, 1]] - X[q[:, 0]], X[q[:, 2]] - X[q[:, 0]]); q[(c * N[q[:, 0]]).sum(1) < 0] = q[(c * N[q[:, 0]]).sum(1) < 0][:, [0, 2, 1]]
    bag.add(name + ".in", group, "cloth", tuck(X, q, C, m), N, Wy, q, U[q], liner, "lining", liner=liner)

class Frays:
    """loose threads: narrow strips of mesh that hang from an edge or lie over a tear and carry a picture of real threads (fringe.py); what is empty in the picture is cut away by its alpha"""
    def __init__(self, r): self.r, self.L, self.go = r, {}, {}
    def put(self, group, X, n, W, wide, kind=None, U=None, there=None, V=None):
        """X: rows from the cloth to the tips, by columns; n, W per column; wide: metres from each column to the next. The picture runs on from piece to piece and starts anew where it ends"""
        R, K = X.shape[:2]; i = np.arange(R - 1)
        for j in range(K - 1):
            if there is not None and not there[j]: continue
            if U is None:
                x0, y0, w, h = FG.AT[kind]; u = self.go.get(kind, self.r.uniform(0, w * .5)); u = self.r.uniform(0, max(min(w - wide[j], .012), 0)) if u + wide[j] > w else u; self.go[kind] = u + wide[j]; uv = np.stack([np.tile([x0 + u, x0 + min(u + wide[j], w)], (R, 1)), np.tile((y0 + h * np.arange(R) / (R - 1))[:, None], (1, 2)) if V is None else y0 + h * V[:, j:j + 2]], -1)
            else: uv = U[:, j:j + 2]
            x = X[:, j:j + 2].reshape(-1, 3); nn = np.tile(n[j:j + 2], (R, 1)) if n.ndim == 2 else n[:, j:j + 2].reshape(-1, 3); w = np.tile(W[j:j + 2], (R, 1)) if W.ndim == 2 else W[:, j:j + 2].reshape(-1, W.shape[-1]); t = np.concatenate([np.c_[2 * i, 2 * i + 1, 2 * i + 3], np.c_[2 * i, 2 * i + 3, 2 * i + 2]]); c = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]).sum(0)
            self.L.setdefault(group, []).append((x, nn, w, t[:, [0, 2, 1]] if c @ nn.sum(0) < 0 else t, uv.reshape(-1, 2) * FG.DENS))
    def hang(self, group, x, n, o, W, wide, kind, long, fall, stand, solid=(), seed=0., there=None, over=None):
        """a strip from the points x: o the way the threads leave the cloth, n away from the body"""
        s = np.r_[0, np.cumsum(wide)]; f = lambda l, k: noise3(np.c_[s / l, s * 0 + seed + k, s * 0], 5)[:, None]; L = FG.LONG * (long[0] + (long[1] - long[0]) * ss(.5 + 1.1 * f(.034, 1.7))); dn = np.array([0, 0, -1.]); X = [x]; V = None
        if over is not None: x = x + o * over + n * .0005; X.append(x); L = np.maximum(L, over + .0020); V = np.stack([0 * L[:, 0], (over / L)[:, 0], ((over + L) / 2 / L)[:, 0], 0 * L[:, 0] + 1]); L = L - over          # over the edge first, only then may they fall
        for k, a in ((.5, .55), (1., 1.)): d = unit(o * (1 - a * fall) + dn * a * fall + n * a * (stand + .30 * f(.021, 9.1) + .16 * f(.009, 5.3)) + unit(np.cross(n, o)) * a * .30 * f(.027, 3.3)); X.append(x + d * L * k)
        for S, off in solid:          # lie on the boot, never in it
            for q in X[1:]: g, w, dist = S.closest(q); c = S.co[S.tris[g]]; p = np.einsum("nk,nkj->nj", w, c); m = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); h = ((q - p) * m).sum(1); q += m * np.where((h < off) & (dist < .03), off - h, 0)[:, None]
        for q in X[1:]: q[:, 2] = np.maximum(q[:, 2], .0025)
        self.put(group, np.array(X), n, W, wide, kind, there=there, V=V)
    def edge(self, C, W, group, piece, edge, kind, long=(.7, 1.05), up=.0018, inner=0., share=1., fall=.35, stand=.10, solid=(), eaten=None):
        """along an open edge; from the inside of the cloth if inner is its thickness; share: how much of the edge is worn; eaten: from .. to, how far in the threads begin, now here, now there"""
        g = C.g; e = g.eid(piece, edge); p = g.uv[e]; inn = unit(np.c_[-np.gradient(p, axis=0)[:, 1], np.gradient(p, axis=0)[:, 0]]); x1, n, w = C.at(piece, p + inn * .0005, C.x, C.n, W); x0, = C.at(piece, p + inn * .0025, C.x); n = unit(n); o = unit(x1 - x0); wide = np.linalg.norm(np.diff(x1, axis=0), axis=1); x = x1 - o * up + n * .0004 if not inner else x1 - n * inner; k = self.r.uniform(0, 90); m = arclen(p); z = m * 0; deep = eaten and (eaten[0] + (eaten[1] - eaten[0]) * ss(.45 + .9 * noise3(np.c_[m / .021, z + k, z + 3.3], 6) + .5 * noise3(np.c_[m / .008, z + k, z + 7.1], 7)) * ss(m / .012) * ss((m[-1] - m) / .012))[:, None]; m = (m[1:] + m[:-1]) / 2
        if eaten: x = C.at(piece, p + inn * deep, C.x)[0] + n * .0004
        there = None if share >= 1 else (lambda v: v >= np.quantile(v, 1 - share))(noise3(np.c_[m / .075, m * 0 + k + 40, m * 0], 5)); self.hang(group, x, n, o, w, wide, kind, long, fall, stand, solid, k, there, eaten and deep + .0009)
    def line(self, C, W, group, piece, q, way, kind, long=(.5, .9), fall=.15, stand=.10):
        """along a line drawn on the pattern, a worn pocket corner for example; way: where the threads point, on the pattern"""
        q = np.asarray(q, float); w_ = np.asarray(way, float) / np.linalg.norm(way); x, n, w = C.at(piece, q, C.x, C.n, W); x1, = C.at(piece, q + w_ * .003, C.x); n = unit(n); self.hang(group, x + n * .0012, n, unit(x1 - x), w, np.linalg.norm(np.diff(x, axis=0), axis=1), kind, long, fall, stand, (), self.r.uniform(0, 90))
    def web(self, C, W, group, piece, T, nu=10, nv=4, up=.0009, bulge=.0016, mir=None):
        """the threads left in a tear, spanned over the painted hole"""
        a, b, k, m, kind = T; hw, hh = FG.BOX[kind]; A, B = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1)); q = np.c_[(a + k * m * A * hw).ravel(), (b + k * B * hh).ravel()]; q[:, 0] *= mir or (-1 if piece in ("front_l", "back_r") else 1); x, n, w = C.at(piece, q, C.x, C.n, W); n = unit(n); X = (x + n * (up + bulge * k * ((1 - A ** 2) * (1 - B ** 2)).ravel())[:, None]).reshape(nv + 1, nu + 1, 3); x0, y0, *_ = FG.AT[kind]; self.put(group, X, n.reshape(X.shape), w.reshape(nv + 1, nu + 1, -1), np.ones(nu), U=np.stack([x0 + (A + 1) * hw, y0 + (B + 1) * hh], -1))
    def out(self, bag):
        for g, L in self.L.items(): o = np.cumsum([0] + [len(l[0]) for l in L]); t = np.concatenate([l[3] + k for l, k in zip(L, o)]); X, N, W, U = (np.concatenate([l[j] for l in L]) for j in (0, 1, 2, 4)); bag.add("frays", g, "cloth", X, N, W, t, U[t], "fray", "lining", liner="fray"); print("  frays %s: %d strips, %d faces" % (g, len(L), len(t)))
def frays(bag, fitted, J, K, r=None):
    """trouser hems walked to pieces, cuffs and hem of the jacket, the four holes, a pocket worn through at its corner"""
    F = Frays(r or np.random.default_rng(77)); (JC, JW), (CC, CW) = J, K; bo = [p for p in bag.p if p["name"] in ("boot", "sole")]; o = np.cumsum([0] + [len(p["x"]) for p in bo]); co = np.concatenate([p["x"] for p in bo]); tr = np.concatenate([p["t"] + k for p, k in zip(bo, o)]); S = kit.BVH(co, tr); S.co, S.tris = co, tr; S = ((S, .0010),)
    for n in JC.g.names: b = n[0] == "b"; k = "back" if b else "front"; F.edge(JC, JW, "Body", n, "hem", k, (.74, 1.15) if b else (.62, 1.02), solid=S, eaten=(.0012, .0072 if b else .0052)); F.edge(JC, JW, "Body", n, "hem", k, (.50, .90), inner=.0012, solid=S)
    for s in ("l", "r"): F.edge(CC, CW, "Arms", "sleeve_" + s, "hem", "canvas", (.50, 1.0), share=.60, fall=.12, stand=.14); F.edge(CC, CW, "Body", "front_" + s, "hem", "canvas", (.60, 1.1), share=.58 if s == "l" else .42)
    F.edge(CC, CW, "Body", "back", "hem", "canvas", (.50, 1.0), share=.42); F.web(JC, JW, "Body", "front_l", D.RIP); F.web(JC, JW, "Body", "front_r", D.RIP2, 3, 6); F.web(CC, CW, "Body", "front_l", D.JK_SNAG, 5, 5, mir=1); F.web(CC, CW, "Arms", "sleeve_r", D.JK_HOLE, 6, 4, mir=-1)
    F.line(JC, JW, "Body", "back_r", D.WORN * (-1, 1), (.35, -1), "fluff")
    F.line(CC, CW, "Body", "front_r", resample(D.JK_MOUTH[:26], 5) * (-1, 1), (-.62, 1), "canvas", (.35, .80)); F.line(CC, CW, "Body", "front_r", [(-.2100, .1850), (-.2142, .1800), (-.2196, .1738), (-.2246, .1655), (-.2262, .1560)], (-1, .30), "canvas", (.40, .85)); F.out(bag)          # the torn corner of a jacket pocket

def jk_scene(mv, C, W, near):
    """for every pose: all that can hide the lining, and the canvas of the body alone with its normals"""
    g = C.g; body = C.t[np.char.find(np.array(g.names)[g.pid[g.tri[:, 0]]].astype(str), "sleeve") < 0]; lay = [(C.x, C.t, limit(W))] + [(x, t, limit(w)) for x, t, w in near]; R = [mv.rest(x, w) for x, _, w in lay]; o = np.cumsum([0] + [len(x) for x, _, _ in lay]); T = np.concatenate([t + a for (_, t, _), a in zip(lay, o)]).astype(np.int32); out = []
    for q in range(len(mv.M)): A = [mv.go(r, w, q) for r, (_, _, w) in zip(R, lay)]; J = A[0]; out.append((kit.BVH(np.concatenate(A), T), kit.BVH(J, body), np.cross(J[body[:, 1]] - J[body[:, 0]], J[body[:, 2]] - J[body[:, 0]])))
    return out
def jk_seen(mv, scene, X, Wi, F, sel=None, nd=48, only=None):
    """how often somebody standing around him sees each piece of the lining, over all poses: rightly, looking into the open jacket, and wrongly, because it has come through the canvas (he looks at its back, or canvas lies right behind it)"""
    k = np.arange(nd); z = 1 - (2 * k + 1) / nd; D_ = np.c_[np.sqrt(1 - z ** 2) * np.cos(2.39996 * k), np.sqrt(1 - z ** 2) * np.sin(2.39996 * k), z]; w3 = np.array([(i, j, 5 - i - j) for i in range(6) for j in range(6 - i)]) / 5 * .97 + .01; sel = np.arange(len(F)) if sel is None else sel; own = np.repeat(sel, len(w3)); good, bad = np.zeros((2, len(F)), int); Wi = limit(Wi); R = mv.rest(X, Wi); F = F.astype(np.int32)
    for q, (b, bb, n) in enumerate(scene):
        if only is not None and q != only: continue
        Y = mv.go(R, Wi, q); me = kit.BVH(Y, F); m = unit(np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]])); P_ = np.einsum("sk,nkj->nsj", w3, Y[F[sel]]).reshape(-1, 3)
        for d in D_: i = np.nonzero(b.rays(P_, np.tile(d, (len(P_), 1)), 2e-4, 3.)[0] < 0)[0]; i = i[me.rays(P_[i], np.tile(d, (len(i), 1)), 2e-4, 3.)[0] < 0]; f, _, _ = bb.rays(P_[i], np.tile(-d, (len(i), 1)), 0, .012); w = (m[own[i]] @ d < -.34) | ((f >= 0) & (n[np.maximum(f, 0)] @ d > 0)); np.add.at(bad, own[i[w]], 1); np.add.at(good, own[i[~w]], 1)
    return good, bad
def jk_split(Q, B, K, F, U, cut_):
    """halves the marked sides (rows of cut_ belong to F: sides 01, 12, 20), neighbours follow, so no gap opens"""
    n = len(F); e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.reshape(3, n).T; cut = np.zeros(len(u), bool); cut[inv[cut_]] = True; new = np.full(len(u), -1); new[cut] = len(Q) + np.arange(cut.sum()); Q, B, K = np.concatenate([Q, (Q[u[cut, 0]] + Q[u[cut, 1]]) / 2]), np.r_[B, B[u[cut, 0]]], np.r_[K, (K[u[cut, 0]] + K[u[cut, 1]]) / 2]; f2, u2 = [], []
    for f, x, y in zip(F, U, new[inv]):
        c = int((y >= 0).sum()); r = [0, int(np.argmax(y >= 0)), (int(np.argmax(y < 0)) + 1) % 3, 0][c]; f, x, y = np.roll(f, -r), np.roll(x, -r, 0), np.roll(y, -r); P_, V_ = np.r_[f, y], np.r_[x, (x + np.roll(x, -1, 0)) / 2]          # corners 0 1 2, middles of the sides 3 (01) 4 (12) 5 (20)
        for z in ([(0, 1, 2)], [(0, 3, 2), (3, 1, 2)], [(3, 1, 4), (0, 3, 4), (0, 4, 2)], [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)])[c]: f2.append(P_[list(z)]); u2.append(V_[list(z)])
    return Q, B, K, np.array(f2), np.array(u2)
def jk_inside(bag, C, piece, W, mv, fitted, t=.0036, face=.050, strip=.036, low=.036, round_=.044):
    """inside of an open front: facing along the edge, then lining up to the shoulder, down to the turned-up hem and a hand's width round the side seam. The whole lining repeats one strip of texture, so it takes no room from the rest of the clothes"""
    g = C.g; E = lambda q, k: g.uv[g.eid(q, k)]; sg = np.sign(E(piece, "side")[:, 0].mean()); fl = np.array([sg, 1.]); by = lambda q: q[np.argsort(q[:, 1])]; p = by(E(piece, "cf") * fl); L = p[-1, 1]; p = np.r_[p, [(p[-1, 0], y) for y in np.arange(L + .022, .655, .022)]]; m = len(p); real = int((p[:, 1] <= L).sum()); s = 1.07 * np.abs(L - p[:, 1]); x0 = p[:, 0]; o = by(np.concatenate([E(piece, k) for k in ("side", "arm", "sh")]) * fl); far = np.interp(p[:, 1], o[:, 1], o[:, 0]) - x0; o = by(E(piece, "neck") * fl); up_ = np.arange(m) >= real; lo = np.where(up_, np.interp(p[:, 1], o[:, 1], o[:, 0]) - x0 + .020, 0); far = np.where(up_, np.minimum(far, np.maximum(lo, .150)), far) - .034 * ss((p[:, 1] - .44) / .04)          # cloth from lo to far at each height
    Q, B, K, F, U = [], [], [], [], []; tri = lambda a, b: (F.append(a), U.append(b)); al = np.arange(m); num = lambda: sum(len(x) for x in Q)
    def put(i, d, k, back=0): Q.append(np.c_[(np.interp(p[i, 1], bk[:, 1], bk[:, 0]) - d) if back else x0[i] + np.clip(d, lo[i], far[i]), p[i, 1]] * (fl if not back else (sgb, 1))); B.append(np.full(len(i), back)); K.append(np.full(len(i), float(k))); return num() - len(i) + np.arange(len(i))
    q = E("back", "side_l"), E("back", "side_r"); d_ = [np.linalg.norm(C.at("back", k, C.x)[0].mean(0) - C.at(piece, E(piece, "side"), C.x)[0].mean(0)) for k in q]; bk = q[int(np.argmin(d_))]; sgb = np.sign(bk[:, 0].mean()); bk = by(bk * (sgb, 1))          # the edge of the back sewn to this front
    D_ = (0, .016, face); row = [put(al, d, k) for d, k in zip(D_, (1, 1.6, 1.9))]
    for r0, d0, r1, d1 in zip(row, D_, row[1:], D_[1:]):
        for i in range(real - 1): tri((r0[i], r0[i + 1], r1[i + 1]), ((s[i], d0), (s[i + 1], d0), (s[i + 1], d1))); tri((r0[i], r1[i + 1], r1[i]), ((s[i], d0), (s[i + 1], d1), (s[i], d1)))
    c = np.array([i for i in range(0, m, 2) if p[i, 1] > low - .009]); up, d0 = row[2][c], face
    for k in range(int(np.ceil((far.max() - face) / strip))):          # the first row of the lining meets every point of the facing, the others only every second
        dn = put(c, d0 + strip, 1.7); v0 = face + strip * (k > 0); lv = lambda i, d: v0 + float(np.clip(np.clip(d, lo[i], far[i]) - d0, 0, strip))
        for j, (a, b) in enumerate(zip(c[:-1], c[1:])):
            a0, a1, b0, b1 = (s[a], lv(a, d0)), (s[a], lv(a, d0 + strip)), (s[b], lv(b, d0)), (s[b], lv(b, d0 + strip))
            if k == 0: h = row[2][a + 1]; h0 = (s[a + 1], v0); tri((up[j], h, dn[j]), (a0, h0, a1)); tri((h, up[j + 1], dn[j + 1]), (h0, b0, b1)); tri((h, dn[j + 1], dn[j]), (h0, b1, a1))
            else: tri((up[j], up[j + 1], dn[j + 1]), (a0, b0, b1)); tri((up[j], dn[j + 1], dn[j]), (a0, b1, a1))
        up, d0 = dn, d0 + strip
    c = c[p[c, 1] < bk[-1, 1] - .02]; r0, r1 = put(c, 0, 1.7, 1), put(c, round_, 1.7, 1); v0 = face + strip
    for j, (a, b) in enumerate(zip(c[:-1], c[1:])): tri((r0[j], r0[j + 1], r1[j + 1]), ((s[a], v0), (s[b], v0), (s[b], v0 + strip))); tri((r0[j], r1[j + 1], r1[j]), ((s[a], v0), (s[b], v0 + strip), (s[a], v0 + strip)))
    Q, B, K, F, U = np.concatenate(Q), np.concatenate(B), np.concatenate(K), np.array(F), np.array(U, float); scene = jk_scene(mv, C, W, [(q["x"], q["t"], q["W"]) for q in bag.p if q["name"] in ("jacket.rim", "jacket.in")] + [(fitted[k][0].x, fitted[k][0].t, fitted[k][1]) for k in ("hoodie", "jeans")]); nk = cKDTree(resample(np.c_[E(piece, "neck"), np.zeros(len(E(piece, "neck")))], 200)[:, :2]); flat = lambda q, b: np.where(b > 0, 1, np.clip(nk.query(q)[0] / .032, .3, 1))          # along the neckline no strip closes the edge: there it lies close against the canvas
    def lay(K): X, N, Wy = (np.where(B.reshape(-1, 1) > 0, b_, f_) for f_, b_ in zip(C.at(piece, Q, C.x, C.n, W), C.at("back", Q, C.x, C.n, W))); N = -unit(N); return X + N * t * (K * flat(Q, B))[:, None], N, Wy
    def tidy(F, U, X, N): q = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); i = np.linalg.norm(q, axis=1) > 2e-7; F, U = F[i], U[i]; i = (q[i] * N[F].mean(1)).sum(1) < 0; F[i] = F[i][:, [0, 2, 1]]; U[i] = U[i][:, [0, 2, 1]]; return F, U
    def look(X, Wy, sel=None): good, bad = jk_seen(mv, scene, X, Wy, F, sel); return good, np.where((Q[F][..., 1].min(1) > .030) & (Q[F][..., 1].max(1) < L + .02), bad, 0)
    lost = lambda good, bad: np.where(U[..., 1].max(1) > face + .001, bad > .25 * good + 20, bad > good); cost = lambda b: np.bincount(F.ravel(), np.repeat(b, 3), len(Q)); n0 = 0          # the facing is the same canvas as outside, it may show a little
    for again in (0, 1):
        X, N, Wy = lay(K); F, U = tidy(F, U, X, N); n0 = n0 or len(F); good, bad = look(X, Wy); old = len(Q)
        Q, B, K, F, U = jk_split(Q, B, K, F, U, np.repeat(lost(good, bad)[:, None], 3, 1) if again else (np.linalg.norm(X[F] - X[np.roll(F, -1, 1)], axis=2) > .013) & (bad > np.where(U[..., 1].max(1) > face + .001, 0, .25 * good))[:, None])          # flat pieces cut through the folds of the canvas and show outside when he moves: there they are made finer, and the few that still do so once more
        X, N, Wy = lay(K); F, U = tidy(F, U, X, N); good, bad = look(X, Wy); V = np.zeros(len(Q)); V[F] = U[..., 1]; pt = np.unique(F[lost(good, bad) if again else bad > 3]); near_ = np.nonzero(np.isin(F, pt).any(1))[0]; best, K0, cb = K.copy(), K.copy(), cost(bad)
        for k in (.35, .8, 1.25, 2.3, 3.0, 3.8):          # and every point of them looks for the distance from the canvas at which it stays hidden in all poses: in some folds that is closer, in others further in. The facing keeps a nearly even distance, or its edge would run in kinks
            q = K0.copy(); q[pt] = np.where(V[pt] < face + .001, np.clip(k, .8 * K0[pt], 1.25 * K0[pt]), k); X, N, Wy = lay(q); c = cost(look(X, Wy, near_)[1]); i = pt[c[pt] < cb[pt]]; best[i] = q[i]; cb[i] = c[i]
        K = best; X, N, Wy = lay(K); g_, b_ = look(X, Wy, near_); good[near_], bad[near_] = g_[near_], b_[near_]
    g1, b1 = jk_seen(mv, scene, X, Wy, F, None, 128, len(scene) - 1); out = lost(good, bad) | ((U[..., 1].max(1) > face + .001) & (Q[F][..., 1].min(1) > .030) & (b1 > .5 * g1 + 2)); Qo, Bo, dark = Q[F[out]], B[F[out, 0]], U[out][..., 1].max(1) > face + .001; F, U = F[~out], U[~out]
    for b, pc in enumerate((piece, "back")):          # what is left is too crumpled for flat pieces: there the canvas's own triangles, a hair further in, close the gap
        q = Qo[(Bo == b) & dark]; T = g.tri[g.pid[g.tri[:, 0]] == g.names.index(pc)]; w = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6 * .94 + .02; z = np.einsum("sk,tkj->tsj", w, g.uv[T]); hit = np.zeros(len(T), bool); cr = lambda a, b_: a[..., 0] * b_[..., 1] - a[..., 1] * b_[..., 0]
        for a in q: k = np.stack([cr(a[(i + 1) % 3] - a[i], z - a[i]) for i in range(3)], -1); hit |= ((k > 0).all(-1) | (k < 0).all(-1)).any(1)
        if not hit.any(): continue
        T = T[hit]; i, f = np.unique(T, return_inverse=True); f = f.reshape(-1, 3); wi = g.wid[i]; x = np.abs(g.uv[i, 0]); n = -unit(C.n[wi]); F_, U_ = tidy(f, np.stack([1.07 * np.abs(L - g.uv[i, 1]), face + .003 + np.clip(x - x.min(), 0, .068)], -1)[f], C.x[wi] + n * .0012, n); F = np.concatenate([F, F_ + len(X)]); U = np.concatenate([U, U_]); X, N, Wy = np.concatenate([X, C.x[wi] + n * .0012]), np.concatenate([N, n]), np.concatenate([Wy, W[wi]])
    good, _ = jk_seen(mv, scene, X, Wy, F); g1, b1 = jk_seen(mv, scene, X, Wy, F, None, 128, len(scene) - 1); y = L - U[..., 0] / 1.07; gone = (U[..., 1].max(1) > face + .001) & (y.min(1) > .030) & (b1 > .5 * g1 + 2); print("  lining %s: %d pieces lie outside with the arm stretched up, seen from inside at most %d times" % (piece, gone.sum(), good[gone].max() if gone.any() else 0)); gone &= good < 400; F, U = F[~gone], U[~gone]          # in the squeezed fold no distance helps: what nobody can look at from inside is left out there
    print("  lining %s: %d triangles, %d at first, %d came through the canvas in some pose and lie close behind it now" % (piece, len(F), n0, out.sum())); bag.add("jacket.in", "Body", "cloth", X, N, Wy, F, U, "lining", "lining", liner="lining"); bag.p.insert(next(i for i, q in enumerate(bag.p) if q["name"] == "jacket.in"), bag.p.pop())          # the bake reads the size of the swatch off the first part that uses it
def jk_turnup(bag, C, piece, W, t=.0036, deep=.040):
    """what is turned in at a sleeve end, made of the sleeve's own triangles: a strip with points of its own cuts through the canvas where that folds at the wrist"""
    g = C.g; T = g.tri[g.pid[g.tri[:, 0]] == g.names.index(piece)]; T = T[g.uv[T, 1].min(1) < g.uv[g.eid(piece, "hem"), 1].mean() + deep]; i, f = np.unique(T, return_inverse=True); f = f.reshape(-1, 3)[:, [0, 2, 1]]; w = g.wid[i]; n = unit(C.n[w]); u = g.uv[i] - (g.uv[i, 0].min(), g.uv[g.eid(piece, "hem"), 1].mean()); bag.add("jacket.in", "Arms", "cloth", C.x[w] - n * t, -n, W[w], f, u[f], "lining", "lining", liner="lining")

# ---------------------------------------------------------------- flattening for the boots
def flatten(x, t, it=60):
    """as-rigid-as-possible unwrapping of an open sheet, true to size"""
    n = len(x); a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]; e1 = b - a; l = np.linalg.norm(e1, axis=1); ex = e1 / l[:, None]; nn = np.cross(e1, c - a); ar = np.linalg.norm(nn, axis=1); ey = np.cross(nn / ar[:, None], ex); L = np.stack([np.zeros((len(t), 2)), np.c_[l, l * 0], np.c_[((c - a) * ex).sum(1), ((c - a) * ey).sum(1)]], 1)
    cot = np.stack([(lambda u, v: (u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-12))(L[:, (k + 1) % 3] - L[:, k], L[:, (k + 2) % 3] - L[:, k]) for k in range(3)], 1).clip(.05, 20)
    # conformal start
    M = []; R = []; C = []; w = 1 / np.sqrt(ar); m = len(t)
    for k in range(3): d = (L[:, (k + 2) % 3] - L[:, (k + 1) % 3]) * w[:, None]; r = np.arange(m); R += [r, r, r + m, r + m]; C += [t[:, k], t[:, k] + n, t[:, k], t[:, k] + n]; M += [d[:, 0], -d[:, 1], d[:, 1], d[:, 0]]
    A = sp.csr_matrix((np.concatenate(M), (np.concatenate(R), np.concatenate(C))), (2 * m, 2 * n)); far = np.argmax(((x - x[t[0, 0]]) ** 2).sum(1)); i0 = np.argmax(((x - x[far]) ** 2).sum(1)); pins = [i0, far, i0 + n, far + n]; val = np.array([0, np.linalg.norm(x[i0] - x[far]), 0, 0]); fr = np.setdiff1d(np.arange(2 * n), pins); sol = sl.spsolve((A[:, fr].T @ A[:, fr]).tocsc(), -(A[:, fr].T @ (A[:, pins] @ val))); u = np.zeros(2 * n); u[fr] = sol; u[pins] = val; u = u.reshape(2, n).T
    r = []; cc = []; v = []
    for k in range(3): i, j = t[:, (k + 1) % 3], t[:, (k + 2) % 3]; w = cot[:, k]; r += [i, j, i, j]; cc += [i, j, j, i]; v += [w, w, -w, -w]
    K = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(cc))), (n, n)); f = sl.splu((K + 1e-9 * sp.eye(n)).tocsc())
    for _ in range(it):
        S = np.zeros((m, 2, 2));
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; S += cot[:, k, None, None] * (u[t[:, i]] - u[t[:, j]])[:, :, None] * (L[:, i] - L[:, j])[:, None, :]
        U, _, V = np.linalg.svd(S); dt = np.sign(np.linalg.det(U @ V)); U[:, :, 1] *= dt[:, None]; Q = U @ V; B = np.zeros((n, 2))
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; d = cot[:, k, None] * np.einsum("nij,nj->ni", Q, L[:, i] - L[:, j]); np.add.at(B, t[:, i], d); np.add.at(B, t[:, j], -d)
        u = f.solve(B)
    p = u[t]; s = np.sign(np.cross(np.c_[p[:, 1] - p[:, 0], np.zeros(m)], np.c_[p[:, 2] - p[:, 0], np.zeros(m)])[:, 2]); st = np.linalg.norm(p[:, 1] - p[:, 0], axis=1) / l; print("  unwrapped: %d flipped, stretch %.2f..%.2f" % ((s < 0).sum(), *np.percentile(st, [1, 99]))); return u

def cut_grid(U, N, rows, cols, keep):
    """coarse grid over a fine one, cut off along keep = 0. Every point, also on the cut, lies on the fine surface, so the lower edge of the boot follows the sole exactly"""
    ns, m = U.shape[:2]
    def at(rc):
        r, c = np.clip(rc[..., 0], 0, ns - 1), rc[..., 1]; i = np.minimum(r.astype(int), ns - 2); j = np.floor(c).astype(int); a, b = (r - i)[..., None], (c - j)[..., None]; g = lambda A: (A[i, j % m] * (1 - b) + A[i, (j + 1) % m] * b) * (1 - a) + (A[i + 1, j % m] * (1 - b) + A[i + 1, (j + 1) % m] * b) * a; q = g(N); return g(U), q / np.linalg.norm(q, axis=-1, keepdims=True)
    k = len(cols); R, C = np.meshgrid(rows, cols, indexing="ij"); V = np.c_[R.ravel(), C.ravel()].astype(float); g = keep(at(V)[0]); i, j = np.meshgrid(np.arange(len(rows) - 1), np.arange(k - 1), indexing="ij"); v = (i * k + j).ravel(); T = np.concatenate([np.c_[v, v + k, v + k + 1], np.c_[v, v + k + 1, v + 1]])
    def cross(a, b):          # a is kept, b is not: where on the way from a to b does the surface go under?
        w = np.linspace(0, 1, 129)[:, None]; q = V[a] * (1 - w) + V[b] * w; f = keep(at(q)[0]); i = np.argmax(f <= 0); return (i - 1 + f[i - 1] / max(f[i - 1] - f[i], 1e-12)) / 128 if i else 0.
    E = {tuple(sorted(e)) for q in T for e in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0]))}; X = {}
    for a, b in E:
        if (g[a] > 0) != (g[b] > 0): a, b = (a, b) if g[a] > 0 else (b, a); X[a, b] = cross(a, b)
    near = {}; rim = lambda a: a % k in (0, k - 1)          # points close to the cut move onto it, so no slivers are left. Points on the seam only move along the seam, or it would open
    for (a, b), w in X.items():
        for p, d in ((a, w), (b, 1 - w)):
            if d < .30 and d < near.get(p, (9,))[0] and (not rim(p) or (rim(a) and rim(b))): near[p] = (d, V[a] * (1 - w) + V[b] * w)
    for p, (d, q) in near.items(): V[p] = q; g[p] = 0
    P = list(V); new = {}; out = []
    def mid(a, b):
        if (a, b) not in new: w = X.get((a, b)) if a not in near and b not in near else cross(a, b); new[a, b] = len(P); P.append(V[a] * (1 - w) + V[b] * w)
        return new[a, b]
    for q in T:
        if g[q].max() <= 0:
            if (g[q] == 0).all() and keep(at(V[q].mean(0)[None])[0])[0] > 2e-4: out.append(tuple(q))          # all three corners on the cut, but the face itself above it
            continue
        r = []
        for a, b in zip(q, np.roll(q, -1)):
            if g[a] >= 0: r.append(a)
            if g[a] * g[b] < 0: r.append(mid(a, b) if g[a] > 0 else mid(b, a))
        out += [(r[0], r[i], r[i + 1]) for i in range(1, len(r) - 1)]
    t = np.array(out); u, inv = np.unique(t, return_inverse=True); rc = np.array(P)[u]; x, n = at(rc); return x, n, rc, inv.reshape(-1, 3), np.abs(keep(x)) < 2e-4

def boot_parts(bag, cache=HERE + "/cache/boot_hi.npz"):
    if not os.path.exists(cache) or "boots" in sys.argv: U, s, ph, N = BT.upper(700, 520); S, o = BT.sole(900); np.savez(cache, U=U, N=N, S=S, o=o)
    q = np.load(cache); U, N, S, o = q["U"], q["N"], q["S"], q["o"]; ns, m = U.shape[:2]; z = U[..., 2]; top = 0.0
    # rows from just inside the trouser leg to the tip of the toe, closer where the boot bends and at the toe cap; columns closer over the toes and round the heel
    a = np.nonzero(U[:, 0, 2] < .172)[0][0]; row = lambda y: 699 * BT.s_toe(y); fan = lambda d: 699 * BT.s_fan(d)
    rows = np.unique(np.round(np.r_[a, (a + fan(0)) / 2, fan([0, 10, 20, 29, 37, 47, 58, 69, 80]), row([.137, .148, .160, .172, .184, .195, .206, .216, .2235, .2275, .238, .248, .258, .267, .275]), 699, 707]).astype(int)); half = np.array([0, 17, 33, 48, 61, 73, 86, 98, 111, 124, 137, 150, 161, 171]); cols = np.round(np.r_[half, 180, 360 - half[::-1]] / 360 * m).astype(int)
    P, n, rc, t, edge = cut_grid(U, N, rows, cols, lambda p: p[..., 2] - BT.welt(np.clip(p[..., 1], 0, .2825)) + .0050)
    up = P[:, 2] - BT.welt(np.clip(P[:, 1], 0, .2825)) + .0050; k = 1 - ss(up / .014); near = k > 0; w = np.roll(o, -1, 0) - np.roll(o, 1, 0); w = np.c_[w[:, 1], -w[:, 0]] / np.linalg.norm(w, axis=1, keepdims=True); d, i = cKDTree(o).query(P[near, :2]); P[near, :2] -= w[i] * (.0036 * k[near])[:, None]          # turned in at the bottom, so the edge under the welt stays inside the sole
    c = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]);
    if (c * n[t[:, 0]]).sum() < 0: t = t[:, [0, 2, 1]]
    good = np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1) > 1e-7; t = t[good]; u, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); P, n, rc = P[u], n[u], rc[u]; uv = flatten(P, t)
    # the seam up the heel must shade as one surface
    ring = [0, 1, 3, 5, 7, 8, 9]; cu = BT.ring_cols(46, S.shape[1]); nu = len(cu) - 1; Q = S[ring][:, cu % S.shape[1]]; r2, c2 = np.meshgrid(ring, cu, indexing="ij"); so = Q.reshape(-1, 3); i, j = np.meshgrid(np.arange(len(ring) - 1), np.arange(nu), indexing="ij"); v = (i * (nu + 1) + j).ravel(); ts = np.concatenate([np.c_[v, v + nu + 1, v + nu + 2], np.c_[v, v + nu + 2, v + 1]]); lo = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[o, o[:1]], axis=0), axis=1))]; pr = arclen(S[:, S.shape[1] // 4]); us = np.c_[lo[c2.ravel()], -pr[r2.ravel()]]
    full = BT.grid_tris(*S.shape[:2]); sn = kit.vertex_normals(S.reshape(-1, 3), full).reshape(S.shape); ctr = S.mean(1, keepdims=True); sn *= np.sign(((S - ctr) * sn)[2].sum()); w = tri_normals(Q[:, :-1].reshape(-1, 3), BT.grid_tris(len(ring), nu)).reshape(len(ring), nu, 3); w *= np.sign((w * sn[ring][:, cu[:-1]]).sum()); nso = np.concatenate([w, w[:, :1]], 1).reshape(-1, 3)
    if (np.cross(so[ts[:, 1]] - so[ts[:, 0]], so[ts[:, 2]] - so[ts[:, 0]]) * nso[ts[:, 0]]).sum() < 0: ts = ts[:, [0, 2, 1]]
    b0 = S[-1][cu[:-1]]; h, e = b0[:, 1].argmin(), b0[:, 1].argmax(); A = [(h + k) % nu for k in range((e - h) % nu + 1)]; Z = [(h - k) % nu for k in range((h - e) % nu + 1)]; i = j = 0; tb = []
    while i < len(A) - 1 or j < len(Z) - 1:           # straight rungs from heel to toe, so the underside bends across the foot and never opens
        if j == len(Z) - 1 or (i < len(A) - 1 and b0[A[i + 1], 1] <= b0[Z[j + 1], 1]): tb.append((A[i], Z[j], A[i + 1])); i += 1
        else: tb.append((A[i], Z[j], Z[j + 1])); j += 1
    bx = b0; tb = np.array(tb); tb = tb[np.linalg.norm(np.cross(bx[tb[:, 1]] - bx[tb[:, 0]], bx[tb[:, 2]] - bx[tb[:, 0]]), axis=1) > 1e-9]; f = np.cross(bx[tb[:, 1]] - bx[tb[:, 0]], bx[tb[:, 2]] - bx[tb[:, 0]])[:, 2] > 0; tb[f] = tb[f][:, [0, 2, 1]]; nb = np.tile([0, 0, -1.], (len(bx), 1))
    L = PT.laces(U, N, low=True, keep=4) if False else PT.laces(U, N, low=True); lx, lt, luv = L; keep = lx[lt][:, :, 2].max(1) < .120; lt = lt[keep]; lt = lt[whole(lx, lt, 10)]
    Wl = BT.weights
    for sd, nm in ((1, "l"), (-1, "r")):
        mir = np.zeros((len(NAMES), len(NAMES)));
        for b in NAMES: mir[IX[b], IX[b.replace("Left", "Right") if sd < 0 else b]] = 1
        fl = (lambda t: t) if sd < 0 else (lambda t: t[:, [0, 2, 1]]); nrm = lambda n: BT.to_world(n, sd) - BT.to_world(np.zeros_like(n), sd); add = lambda name, x, n, t, uv, isl, kind, **kw: bag.add(name, "Body", "cloth", BT.to_world(x, sd), nrm(n), Wl(x) @ mir, fl(t), (uv * (-sd, 1))[fl(t)], isl, kind, side=sd, **kw)
        _, wi = np.unique(np.round(P * 2e4).astype(int), axis=0, return_inverse=True); wi = wi.reshape(-1); nn = tri_normals(np.stack([np.bincount(wi, P[:, q]) for q in range(3)], 1) / np.bincount(wi)[:, None], wi[t].astype(np.int32))[wi]; add("boot", P, nn, t, uv, "boot_%s/upper" % nm, "boot", v_rc=rc); add("sole", so, nso, ts, us, "boot_%s/sole" % nm, "sole", v_rc=np.c_[r2.ravel(), c2.ravel()].astype(float)); add("under", bx, nb, tb, bx[:, :2], "boot_%s/under" % nm, "under"); add("lace", lx, tri_normals(lx, PT.laces(U, N, low=True)[1]), lt, np.c_[-sd * luv[:, 0], luv[:, 1] * .0132], "lace", "lace")

def hat_parts(bag):
    H = PT.Hat(); nu = 44; th = np.pi / 4 + np.arange(nu + 1) * 2 * np.pi / nu; fr = np.r_[0, .12, .24, .36, .47, .57, .67, .76, .84, .91, .96, 1]; T, F = np.meshgrid(th, fr); Tt = T.ravel(); L = np.interp(np.mod(Tt, 2 * np.pi), np.r_[H.th, 2 * np.pi], np.r_[H.len, H.len[:1]]); v = .044 + F.ravel() * (L - .0456); x, n, _ = H.base(Tt, v); d = L - v; k = nu + 1; W = np.zeros((1, len(NAMES))); W[0, IX["Head"]] = 1
    i, j = np.meshgrid(np.arange(len(fr) - 1), np.arange(nu), indexing="ij"); a = (i * k + j).ravel(); t = np.concatenate([np.c_[a, a + 1, a + k + 1], np.c_[a, a + k + 1, a + k]]); tt = Tt[t]; f = (tt - np.round((tt.mean(1, keepdims=True)) / (np.pi / 2)) * np.pi / 2) / (np.pi / 2); uv = np.stack([f * 2 * H.K.half_width(d[t]), H.H - d[t]], -1); w0 = np.mod(np.arange((len(fr)) * k), k) % nu + (np.arange(len(fr) * k) // k) * nu; un = tri_normals(np.stack([np.bincount(w0, x[:, c]) for c in range(3)], 1) / np.bincount(w0)[:, None], w0[t].astype(np.int32)); nn = un[w0]
    if (nn * n).sum() < 0: t = t[:, [0, 2, 1]]; uv = uv[:, [0, 2, 1]]; nn = -nn
    bag.add("hat", "Head", "cloth", x, nn, np.repeat(W, len(x), 0), t, uv, np.array(["hat/g%d" % q for q in (np.round(tt.mean(1) / (np.pi / 2)).astype(int) % 4)]), "hat", v_tv=np.c_[Tt, v]); top = len(fr) - 1; ring = x[top * k:top * k + nu]; c = np.r_[ring, [ring.mean(0) + (0, 0, .0006)]]; q = np.c_[np.arange(nu), (np.arange(nu) + 1) % nu, np.full(nu, nu)]; q = q[::4] if False else q; bag.add("hat.tip", "Head", "cloth", c, np.tile([0, .1, 1.], (len(c), 1)), np.repeat(W, len(c), 0), q, np.c_[c[:, 0], c[:, 1]][q] * 0 + np.array([0, H.H - .004]), "hat/g0", "none")
    P_, cl, turn = H.prof(); a, b = P_[:, 0].argmin(), P_[:, 0].argmax(); up = lambda v: np.interp(v, P_[a:b + 1, 0], cl[a:b + 1]); cs = np.clip(np.r_[turn + np.array([-.0190, -.0105, -.0056, -.0018, .0022, .0070, .0190]), up(.037), up(.0490), up(.0550), cl[b], np.interp(-.0556, -P_[b:, 0], cl[b:]), cl[-1]], .0004, cl[-1]); T, Cc = np.meshgrid(th, cs); x, n = H.cuff(np.mod(T.ravel(), 2 * np.pi), Cc.ravel()); x[-k:] -= n[-k:] * .0025          # its upper edge ends inside the crown, or one looks into the fold from behind
    i, j = np.meshgrid(np.arange(len(cs) - 1), np.arange(nu), indexing="ij"); a = (i * k + j).ravel(); t = np.concatenate([np.c_[a, a + 1, a + k + 1], np.c_[a, a + k + 1, a + k]]); w0 = np.mod(np.arange(len(cs) * k), k) % nu + (np.arange(len(cs) * k) // k) * nu; nn = tri_normals(np.stack([np.bincount(w0, x[:, c]) for c in range(3)], 1) / np.bincount(w0)[:, None], w0[t].astype(np.int32))[w0]; m = np.abs(Cc.ravel() - turn - .031) < .014; uv = np.c_[T.ravel() * .1, Cc.ravel()]
    if (nn[m] * n[m]).sum() < 0: t = t[:, [0, 2, 1]]; nn = -nn
    bag.add("cuff", "Head", "cloth", x, nn, np.repeat(W, len(x), 0), t, uv[t], "hat/cuff", "cuff", v_tv=np.c_[T.ravel(), Cc.ravel()])

BEND = (.0010, .0072, 3, .011); JEAN = float(os.environ.get("JEAN", .0175)); FOLD = eval(os.environ.get("FOLD", "(.125, .265, .0135)")); LOW = float(os.environ.get("LOW", .16)); HEM = eval(os.environ.get("HEM", "(.15, .23)")); WAIST = eval(os.environ.get("WAIST", "(.00, .19)")); TOPF = float(os.environ.get("TOPF", .23)); CALM = float(os.environ.get("CALM", .03))          # metres over which the torso's weights are evened out, so cloth bends in curves instead of creasing
def calm(C, W, sel):
    """evens the fitted weights out along the cloth; the edges of the opening count as much as its middle"""
    A, _ = adjacency(C.t, C.g.nw); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; e = np.linalg.norm(C.x[C.t[:, 0]] - C.x[C.t[:, 1]], axis=1).mean(); W0 = W; W = W.copy()
    for _ in range(int(round(2 * (CALM / e) ** 2))): W[sel] = (.5 * W + .5 * (L @ W))[sel]
    return W / W.sum(1, keepdims=True)
NECK = eval(os.environ.get("NECK", "(.075, .010)")); RESTS = float(os.environ.get("RESTS", .055)); HANG = float(os.environ.get("HANG", .08)); FADE = eval(os.environ.get("FADE", "(.03, .14)"))
OVER = int(os.environ.get("OVER", 1))
def over(C, W, under, H):
    """the jacket moves like the hoodie right beneath it, which is what keeps one from coming through the other"""
    x, t, Wu = under; t = t[np.array([n[:3] not in ("sle", "cuf") for n in H.g.names])[H.g.pid[H.g.tri[:, 0]]]]; f, b, d = kit.BVH(x, t).closest(C.x); Wn = np.einsum("nk,nkb->nb", b, Wu[t[f]]); g = C.g; slv = np.zeros(g.nw, bool); slv[np.unique(g.wid[np.isin(g.pid, [i for i, n in enumerate(g.names) if n[:3] == "sle"])])] = True; am = ss((.085 - d) / .03) * ~slv; W = W + (Wn - W) * am[:, None]; W = smooth_w(W, C.t, g.nw, 3); return W / W.sum(1, keepdims=True)
def hang(C, W, reach):
    """an open jacket hangs from the chest: how much it follows hips, spine and chest changes slowly over its whole length, so bending
    squeezes all of it a little instead of folding one band. What the arms do is left alone"""
    arm = np.array([any(k in b for k in ("Arm", "Hand")) for b in NAMES]); a = W[:, arm].sum(1, keepdims=True); T = W[:, ~arm]; ok = T.sum(1) > .02; T = T / np.maximum(T.sum(1, keepdims=True), 1e-9); T[~ok] = 0
    A, _ = adjacency(C.t, C.g.nw); e = np.linalg.norm(C.x[C.t[:, 0]] - C.x[C.t[:, 1]], axis=1).mean(); m = ok.astype(float)[:, None]; V = T * m; q = m.copy(); A = A.astype(float); d = np.asarray(A.sum(1))
    for _ in range(int(round(2 * (reach / e) ** 2))): V, q = .5 * V + .5 * (A @ V) / d, .5 * q + .5 * (A @ q) / d
    V = V / np.maximum(V.sum(1, keepdims=True), 1e-9); o = W.copy(); o[:, ~arm] = np.where(ok[:, None], V, T) * (1 - a); o /= o.sum(1, keepdims=True); return o
def armfade(C, W, near, far):
    """on front and back the pull of the arm fades out with the distance from the sleeve seam"""
    g = C.g; sl = np.array([n[:3] in ("sle", "cuf") for n in g.names])[g.pid]; vs, vb = np.unique(g.wid[sl]), np.unique(g.wid[~sl]); seam = np.intersect1d(vs, vb); body = np.setdiff1d(vb, vs); k = ss((far - cKDTree(C.x[seam]).query(C.x[body])[0]) / (far - near)); W = W.copy()
    a = np.ix_(body, [IX[s + b] for s in ("Left", "Right") for b in ("Arm", "ForeArm", "Hand")]); q = np.ix_(body, [IX[b] for b in ("Spine2", "Hips", "Spine", "Spine1", "LeftShoulder", "RightShoulder")]); lost = (W[a] * (1 - k[:, None])).sum(1, keepdims=True); W[a] *= k[:, None]; T = W[q]; t = T.sum(1, keepdims=True); W[q] += np.where(t > 1e-6, T / np.maximum(t, 1e-9), np.eye(6)[0]) * lost; return W
PULL = eval(os.environ.get("PULL", "dict(hoodie=(.000, .055, .50), jacket=(-.006, .050, .60))"))
def chest(C, W):
    """the front with its pocket stays on the ribs when an arm goes up: beside the sleeve seam the arm still takes the cloth along, a hand's width further in it does not"""
    near, far, keep = PULL[C.name]; g = C.g; sl = np.array([n[:3] in ("sle", "cuf") for n in g.names])[g.pid]; fr = np.array([n[:5] == "front" for n in g.names])[g.pid]; vs, vb, vf = np.unique(g.wid[sl]), np.unique(g.wid[~sl]), np.unique(g.wid[fr]); seam = np.intersect1d(vs, vb); body = np.setdiff1d(vf, vs); d = cKDTree(C.x[seam]).query(C.x[body])[0]; k = ss((far - d) / (far - near)); W = W.copy(); u = IX["Spine2"]
    for s in ("Left", "Right"):
        for b, q in (("Arm", k), ("ForeArm", k), ("Hand", k), ("Shoulder", keep + (1 - keep) * k)): j = IX[s + b]; lost = W[body, j] * (1 - q); W[body, j] -= lost; W[body, u] += lost
    A, _ = adjacency(C.t, g.nw); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(6): W[body] = (.5 * W + .5 * (L @ W))[body]
    return W / W.sum(1, keepdims=True)
def simple(W):
    """says the same with as few bones as possible: one leg, two neighbours of the spine, one shoulder, one arm. With more than four in play the
    limit would have to drop some, and the cloth jumps wherever the choice changes"""
    W = W.copy(); H, S0, S1, S2, NK = c = [IX[b] for b in ("Hips", "Spine", "Spine1", "Spine2", "Neck")]; W[:, S2] += W[:, NK]; W[:, NK] = 0
    for a, b, to in (("LeftUpLeg", "RightUpLeg", H), ("LeftShoulder", "RightShoulder", S2), ("LeftArm", "RightArm", S2)): m = np.minimum(W[:, IX[a]], W[:, IX[b]]); W[:, IX[a]] -= m; W[:, IX[b]] -= m; W[:, to] += 2 * m
    c = np.array(c[:4]); T = W[:, c].sum(1); s = (W[:, c] @ np.arange(4.)) / np.maximum(T, 1e-9); f = np.minimum(np.floor(s).astype(int), 2); u = s - f; i = np.arange(len(W)); W[:, c] = 0; W[i, c[f]] = (1 - u) * T; W[i, c[f + 1]] += u * T; return W / W.sum(1, keepdims=True)
PIT = eval(os.environ.get("PIT", "dict(hoodie=.12, jacket=.12)"))
def spread(C, W, near=.13, far=.27):
    """under the arm its pull changes slowly over sleeve and side, else the side of the jacket folds up like roof tiles whenever the arm swings"""
    g = C.g; sl = np.array([n[:3] in ("sle", "cuf") for n in g.names])[g.pid]; seam = np.intersect1d(np.unique(g.wid[sl]), np.unique(g.wid[~sl])); x = C.x[seam]; pits = np.array([x[x[:, 0] * s > 0][np.argmin(x[x[:, 0] * s > 0][:, 2])] for s in (1, -1)])
    V = smooth_w(W, C.t, g.nw, int(round(2 * (PIT[C.name] / np.linalg.norm(C.x[C.t[:, 0]] - C.x[C.t[:, 1]], axis=1).mean()) ** 2))); return W + (V - W) * ss((far - cKDTree(pits).query(C.x)[0]) / (far - near))[:, None]
def boots_of(P):
    """both boots as one solid, with their weights"""
    tmp = Bag(); boot_parts(tmp); B = [p for p in tmp.p if p["name"] in ("boot", "sole")]; k = np.cumsum([0] + [len(p["x"]) for p in B]); return np.concatenate([p["x"] for p in B]), np.concatenate([p["t"] + a for p, a in zip(B, k)]).astype(np.int32), np.concatenate([p["W"] for p in B])
def jeans_mesh(P):
    g = JN.make(JEAN, P); C = Coarse(g, "jeans", "jeans2")
    if FOLD: k = (C.x[:, 2] > FOLD[0]) & (C.x[:, 2] < FOLD[1]); finer(g, C, C.x[k], .012, FOLD[2]); C = Coarse(g, "jeans", "jeans2")          # the folds above the boots need more corners than a straight leg
    bend_finer(g, C, *BEND); C = None
    C = settled(g, "jeans", "jeans2", C=C); C.ease(); return C
def jeans_weights(C, P, boots, mv):
    """Drawn, not copied from the bare body: between two legs that swing apart a body has a sharp border, cloth has not. The fly and the seat seam stay with the hips and take an equal, small share
    of both thighs; the bend at the groin is 12 cm wide in front, 17 cm behind; the knee bends over 16 cm."""
    g = C.g; x = C.x; y, z = x[:, 1], x[:, 2]; ax = np.abs(x[:, 0]); H = {k.replace("mixamorig:", ""): np.array(v) for k, v in P.heads.items()}; W = np.zeros((g.nw, len(NAMES))); L = np.zeros(g.nw); cnt = np.zeros(g.nw)
    for n in g.names: i = np.unique(g.wid[g.pid == g.names.index(n)]); L[i] += n.endswith("_l"); cnt[i] += 1
    L = L / cnt; seam = np.nonzero((L > .01) & (L < .99))[0]; dc = cKDTree(x[seam]).query(x)[0]; low = seam[z[seam] < z[seam].min() + .07]; dl = cKDTree(x[low]).query(x)[0]
    other = .5 * (1 - ss(dc / .085)); left = np.where(L > .5, 1 - other, other); left[seam] = .5
    fr = ss((.045 - y) / .11); out = ss((ax - .125) / .05); zc = fr * (.862 + .42 * ax) + (1 - fr) * (.880 + .26 * ax); hw = fr * .060 + (1 - fr) * .085; zc = zc + (.930 - zc) * out; hw = hw + (.080 - hw) * out; th = ss((zc + hw - z) / (2 * hw)); th *= .40 + .60 * ss(dl / .105)
    for side, sh in (("Left", left), ("Right", 1 - left)):
        k, f = H[side + "Leg"], H[side + "Foot"]; back = ss((y - k[1]) / .05); kn = ss((k[2] + .080 - .010 * back - z) / .160); W[:, IX[side + "UpLeg"]] = th * sh * (1 - kn); W[:, IX[side + "Leg"]] = th * sh * kn
    W[:, IX["Hips"]] = 1 - W.sum(1); W = smooth_w(W, C.t, g.nw, 3); W /= W.sum(1, keepdims=True)
    lo = z < .24; fit.report(mv, x, W, [boots], "jeans over boots", lo); W = fit.refine(mv, x, C.t, W, [boots], lo); fit.report(mv, x, W, [boots], "  fitted", lo)
    if HEM: f, b, d = kit.BVH(boots[0], boots[1]).closest(x); a = ss((HEM[1] - z) / (HEM[1] - HEM[0])) * ss((.075 - d) / .03); W = W + (np.einsum("nk,nkb->nb", b, boots[2][boots[1][f]]) - W) * a[:, None]; fit.report(mv, x, W, [boots], "  hem moves with the boot", lo)          # it rests on the boot; the folds above take up the bend of the ankle
    return W
def torso(C, BW, sl):
    """first guess for hoodie and jacket: sleeves with the arms, the rest with the spine"""
    g = C.g; W = np.zeros((g.nw, len(NAMES))); cnt = np.zeros(g.nw)
    for n in g.names: i = np.unique(g.wid[g.pid == g.names.index(n)]); w = BW(C.x[i], SLEEVE(SIDE[n[-1]]) + ["Spine2"] if n[:3] in sl else [b for b in TORSO if b not in ("Neck", "LeftUpLeg", "RightUpLeg")]); W[i] += w; cnt[i] += 1
    W = smooth_w(W / cnt[:, None], C.t, g.nw, 7); return W, W[:, [IX[s + b] for s in ("Left", "Right") for b in ("Arm", "ForeArm", "Hand")]].sum(1) < .25
def rest_on(C, W, under, lo, hi):
    """below the waist a layer lies on the trousers and goes where they go: with the thigh when it is raised, with the seat behind. Fully below lo, not at all above hi"""
    x, t, Wu = under; f, b, d = kit.BVH(x, t).closest(C.x); a = ss((hi - C.x[:, 2]) / (hi - lo)); g = C.g; a[np.unique(g.wid[np.isin(g.pid, [i for i, n in enumerate(g.names) if n[:3] in ("sle", "cuf")])])] = 0
    V = smooth_w(np.einsum("nk,nkb->nb", b, Wu[t[f]]), C.t, g.nw, 6); return W + (V - W) * a[:, None]
def loose(W):
    """a hem hangs from the hips. Where a raised thigh lifts it or pushes it out is worked out by drape_fix.py: tied to the thigh by weights it bends round it like rubber"""
    W = W.copy()
    for s in ("Left", "Right"): W[:, IX["Hips"]] += W[:, IX[s + "UpLeg"]]; W[:, IX[s + "UpLeg"]] = 0
    return W
FITS = int(os.environ.get("FITS", 0))          # rounds in which the weights themselves are bent until no layer sinks into the next; since the correction shapes do that, none
SIDE = dict(l="Left", r="Right"); LIES = eval(os.environ.get("LIES", "dict(hoodie=(.985, 1.075), jacket=(.985, 1.075))"))
def hoodie_mesh(P):
    LINES.update({n: [np.c_[np.arange(-.29 + .006 * k, .29, .0235), np.full(len(np.arange(-.29 + .006 * k, .29, .0235)), v)] for k, v in enumerate((.012, .026, .042))] for n in ("front", "back")}); g = HD.make(.0235, P, .0112); LINES.clear()          # three rows of points in the roll that hangs over the waistband, or it ends in one sharp corner
    C = Coarse(g, "hoodie", "hoodie2"); C.ease(); return C
BAND, BARE = .34, .025          # share of the hand's movement that skin and knit take on at the knit's edge; metres of bare wrist over which the rest follows
def wrist_share(x, S_):
    """grows with height alone and is the same all the way round, so a band round the wrist stays a round band; second value: metres past the wrist joint"""
    H = pose().heads; a, b = H["mixamorig:" + S_ + "ForeArm"], H["mixamorig:" + S_ + "Hand"]; s = (x - b) @ unit(b - a); return BAND * ss((s + .036) / .046), s
def hoodie_weights(C, BW, jeans, mv):
    W, tr = torso(C, BW, ("sle", "cuf")); W = simple(chest(C, spread(C, simple(hang(C, armfade(C, W, *FADE), HANG))))); W = loose(rest_on(C, W, jeans, *LIES["hoodie"])); fit.report(mv, C.x, W, [jeans], "hoodie over jeans", tr); W = fit.refine(mv, C.x, C.t, W, [jeans], tr, it=FITS); W = calm(C, W, tr); fit.report(mv, C.x, W, [jeans], "  fitted", tr)
    # a knitted cuff sits on the end of the forearm and gives a little with the hand, evenly all round; the skin under it moves the same way (skin()), the sleeve above eases into it
    g = C.g; cu = np.zeros(g.nw, bool)
    for n in ("cuff_l", "cuff_r"): i = np.unique(g.wid[g.pid == g.names.index(n)]); S_ = SIDE[n[-1]]; h = wrist_share(C.x[i], S_)[0]; W[i] = 0; W[i, IX[S_ + "ForeArm"]] = 1 - h; W[i, IX[S_ + "Hand"]] = h; cu[i] = True
    near = (cKDTree(C.x[cu]).query(C.x)[0] < .07) & ~cu; A, _ = adjacency(C.t, g.nw); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(4): W[near] = (.5 * W + .5 * (L @ W))[near]
    return W, cu
def slim(C, JC, jeans, both=("l", "r")):
    """what lies under the jacket is drawn in a little: two light layers a finger apart would keep touching. Not at the opening, the neck and the hem, which are seen"""
    g = C.g; hit = kit.BVH(JC.x, JC.t).rays(C.x - C.n * .006, C.n, 0, .10)[0] >= 0; far = cKDTree(resample_edges(JC, both)).query(C.x)[0]; tor = np.zeros(g.nw, bool); tor[np.unique(g.wid[np.isin(g.pid, [i for i, n in enumerate(g.names) if n in ("front", "back", "rib_f", "rib_b")])])] = True; far_neck = cKDTree(C.x[np.unique(np.concatenate([g.wid[g.eid(n, "neck")] for n in ("front", "back")]))]).query(C.x)[0]; room = np.clip(fit.inside(C.x, jeans.x, jeans.t)[0] - .0045, 0, .0125); hem = np.concatenate([resample(C.x[g.wid[g.eid(n, "bottom")]], 200) for n in ("rib_f", "rib_b")]); room = np.maximum(room, .0125 * ss((cKDTree(hem).query(C.x)[0] - .03) / .03)); am = .0125 * ss((far - .002) / .026) * ss((far_neck - .02) / .03) * tor * hit; am = smooth_w(am[:, None], C.t, g.nw, 6)[:, 0] * tor; return C.x - C.n * np.minimum(room, am)[:, None]          # evened out, so no step shows inside the opening
def hoodie_keep(n, c): return np.where(n == "front", (np.abs(c[:, 0]) < .205) & ~((c[:, 1] > HD.L - .055) & (np.abs(c[:, 0]) > .12)), np.where(n == "back", (c[:, 1] < .05) | (c[:, 1] > HD.L - LOW), ~np.char.startswith(n.astype(str), "sleeve")))          # only what can ever be seen; the lower back shows when he crouches and the jacket rides up
def jacket_mesh(P):
    ROWS.update({k: v for k, v in dict(front_l=dict(arm=4), front_r=dict(arm=4), back=dict(arm_l=3, arm_r=3), sleeve_l=dict(cap_f=2, cap_b=2), sleeve_r=dict(cap_f=2, cap_b=2)).items()}); gj = JK.make(.0165, P); ROWS.clear(); C = Coarse(gj, "jacket", "jacket"); C.ease(); return C          # the front folds along the armhole when the arms hang down
def jacket_weights(C, BW, jeans, H, WH, cu, mv):
    hoodie = (H.x, H.t, WH)
    W, tr = torso(C, BW, ("sle",)); W = simple(chest(C, spread(C, simple(hang(C, armfade(C, W, *FADE), HANG))))); W = loose(rest_on(C, chest(C, over(C, W, hoodie, H)), jeans, *LIES["jacket"])); fit.report(mv, C.x, W, [jeans, hoodie], "jacket over both", tr); W = fit.refine(mv, C.x, C.t, W, [jeans, hoodie], tr, it=FITS); W = calm(C, W, tr); fit.report(mv, C.x, W, [jeans, hoodie], "  fitted", tr)
    i = np.isin(hoodie[1], np.nonzero(cu)[0]).any(1); cuffs = (hoodie[0], hoodie[1][i], hoodie[2]); end = cKDTree(hoodie[0][cu]).query(C.x)[0] < .05; fit.report(mv, C.x, W, [cuffs], "sleeve ends over cuffs", end)
    # the jacket's cuff is a stiff tube standing clear of the wrist: it follows the forearm alone, and the hand turns inside it
    for n in ("sleeve_l", "sleeve_r"): i = np.unique(C.g.wid[C.g.pid == C.g.names.index(n)]); S_ = SIDE[n[-1]]; h = np.ix_(i, [IX[b] for b in NAMES if b.startswith(S_ + "Hand")]); W[i, IX[S_ + "ForeArm"]] += W[h].sum(1); W[h] = 0
    fit.report(mv, C.x, W, [cuffs], "  on the forearm alone", end); return W
def layers(P, man, mv):
    """weights of jeans, hoodie and jacket, each fitted to stay outside what is underneath"""
    BW = BodyWeights(man, P); boots = boots_of(P); J = jeans_mesh(P); WJ = jeans_weights(J, P, boots, mv); jeans = (J.x, J.t, WJ); H = hoodie_mesh(P); WH, cu = hoodie_weights(H, BW, jeans, mv); K = jacket_mesh(P); WK = jacket_weights(K, BW, jeans, H, WH, cu, mv); return dict(jeans=(J, WJ), hoodie=(H, WH), jacket=(K, WK))

def shows(mv, xo, Wo, to, xi, Wi, ti, reach=.012):
    """which triangles of an inside come out through the cloth in any pose: from outside one would meet the inside first and the outside right behind it"""
    k = np.arange(26); z = 1 - (2 * k + 1) / 26.; D_ = np.c_[np.sqrt(1 - z ** 2) * np.cos(2.39996 * k), np.sqrt(1 - z ** 2) * np.sin(2.39996 * k), z]; w3 = np.r_[np.eye(3) * .9 + .1 / 3, .5 * (1 - np.eye(3)), [[1 / 3] * 3]]; bad = np.zeros(len(ti), bool); Wo, Wi = limit(Wo), limit(Wi); Ro, Ri = mv.rest(xo, Wo), mv.rest(xi, Wi)
    for q in range(len(mv.M)):
        X, Y = mv.go(Ro, Wo, q), mv.go(Ri, Wi, q); n = np.cross(X[to[:, 1]] - X[to[:, 0]], X[to[:, 2]] - X[to[:, 0]]); b = kit.BVH(X, to); P_ = np.einsum("sk,nkj->nsj", w3, Y[ti]).reshape(-1, 3); own = np.repeat(np.arange(len(ti)), len(w3))
        for d in D_:
            m = ~bad[own]; p, o = P_[m], own[m]; f, _, _ = b.rays(p, np.tile(d, (len(p), 1)), 0, reach); h = (f >= 0) & (n[np.maximum(f, 0)] @ d < 0); p, o = p[h], o[h]
            if len(p): bad[o[b.rays(p, np.tile(-d, (len(p), 1)), 1e-5, .4)[0] < 0]] = True
    return bad

def resample_edges(C, both):
    """points along the jacket's open edges"""
    g = C.g; o = []
    for p, e in [("front_" + s, e) for s in both for e in ("cf", "hem")] + [("back", "hem")]: x = C.x[g.wid[g.eid(p, e)]]; o.append(resample(x, 120))
    return np.concatenate(o)
def visible(mv, G, solid=(), least=(.002,), cover=None):
    """for each of the sheets G (x, W, t): which faces could somebody see from their front, in any pose, from any side and from below as well. Where a face has come out through the sheet number `cover` it does not count as seen: there it lies straight above that sheet's outside, not beside one of its open edges"""
    k = np.arange(72); z = 1 - (2 * k + 1) / 72.; D_ = np.c_[np.sqrt(1 - z ** 2) * np.cos(2.39996 * k), np.sqrt(1 - z ** 2) * np.sin(2.39996 * k), z]; D_ = D_[z > -.80]; w3 = np.r_[np.eye(3) * .88 + .04, .5 * (1 - np.eye(3)) * .96 + .04 / 3, [[1 / 3] * 3]]; w3 /= w3.sum(1, keepdims=True)
    A = [(x, limit(W), t) for x, W, t in list(G) + list(solid)]; R = [mv.rest(x, W) for x, W, _ in A]; o = np.cumsum([0] + [len(x) for x, _, _ in A]); T = np.concatenate([t + i for (_, _, t), i in zip(A, o)]); m = sum(len(t) for _, _, t in G); seen = np.zeros(m, bool); lim = np.concatenate([np.full(len(t), least[min(k, len(least) - 1)]) for k, (_, _, t) in enumerate(G)])
    for q in range(len(mv.M)):
        X = np.concatenate([mv.go(r, W, q) for r, (_, W, _) in zip(R, A)]); b = kit.BVH(X, T); i = np.nonzero(~seen)[0]; c = X[T[i]]; n = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); P_ = np.einsum("sk,nkj->nsj", w3, c) + n[:, None] * 2e-4; free = np.ones(P_.shape[:2], bool)
        if cover is not None: xc, tc = mv.go(R[cover], A[cover][1], q), A[cover][2]; p = P_.reshape(-1, 3); f_, b_, d_ = kit.BVH(xc, tc).closest(p); m_ = unit(np.einsum("nk,nkj->nj", b_, kit.vertex_normals(xc, tc)[tc[f_]])); free = ~((((p - np.einsum("nk,nkj->nj", b_, xc[tc[f_]])) * m_).sum(1) > .70 * d_) & (d_ < .060)).reshape(free.shape)
        o = np.zeros(len(i))
        for d in D_:
            j = np.nonzero(n @ d > .03)[0]; f = b.rays(P_[j].reshape(-1, 3), np.tile(d, (len(j) * len(w3), 1)), 0, 3.)[0].reshape(len(j), -1); o[j] += ((f < 0) & free[j]).mean(1) * (n[j] @ d)
        seen[i] = o * 4 / 72 > lim[i]          # share of the light that would reach it from all around
    return np.split(seen, np.cumsum([len(t) for _, _, t in G])[:-1])

def tuck_in(x, t, y, u, gap=.0030, it=12):
    """draws in what lies under a hem until no face of the sheet (x, t) comes out through the sheet (y, u) over it; right behind the hem's edge it eases off, so nothing changes where one can see it"""
    e = np.sort(np.concatenate([u[:, [0, 1]], u[:, [1, 2]], u[:, [2, 0]]]), 1); q, n = np.unique(e, axis=0, return_counts=True); q = q[n == 1]; edge = cKDTree(np.concatenate([y[q[:, 0]] * (1 - k) + y[q[:, 1]] * k for k in np.linspace(0, 1, 12)])); w3 = np.r_[np.eye(3), .5 * (1 - np.eye(3)), [[1 / 3] * 3]]
    B, vn, x0 = kit.BVH(y, u), kit.vertex_normals(y, u), x; x = x.copy()
    for _ in range(it):
        p = np.einsum("sk,nkj->nsj", w3, x[t]).reshape(-1, 3); f, c, d = B.closest(p); foot = np.einsum("nk,nkj->nj", c, y[u[f]]); m = unit(np.einsum("nk,nkj->nj", c, vn[u[f]])); r = ((p - foot) * m).sum(1); need = (r + gap * ss((edge.query(foot)[0] - .0015) / .0080)) * ((np.abs(r) > .70 * d) | (d < .0015)) * (d < .030) * (edge.query(foot)[0] > .0015)
        need = np.where(need > .0001, need, 0).reshape(len(t), -1); k = need.argmax(1); a = need.max(1); m = m.reshape(len(t), -1, 3)[np.arange(len(t)), k]
        if a.max() == 0: break
        mv_ = np.zeros(len(x)); np.maximum.at(mv_, t.ravel(), np.repeat(a, 3)); dr = np.zeros_like(x); np.add.at(dr, t.ravel(), np.repeat(m * a[:, None], 3, 0)); x -= unit(dr + 1e-12) * mv_[:, None] * (np.linalg.norm(dr, axis=1) > 0)[:, None]
    d = np.linalg.norm(x - x0, axis=1); print("  jeans tucked in behind the hoodie's hem: %d points, at most %.1f mm" % ((d > 1e-5).sum(), 1e3 * d.max())); return x

def through(mv, A, B, out=.0002):
    """which faces of the sheet A = (x, W, t) come out through the outside of the sheet B in one of the moments: straight above it, not beside one of its open edges"""
    (x, W, t), (y, V, u) = A, B; W, V = limit(W), limit(V); a, b = mv.rest(x, W), mv.rest(y, V); w3 = np.r_[np.eye(3), .5 * (1 - np.eye(3)), [[1 / 3] * 3]]; bad = np.zeros(len(t), bool)
    for q in range(len(mv.M)):
        Y = mv.go(b, V, q); p = np.einsum("sk,nkj->nsj", w3, mv.go(a, W, q)[t]).reshape(-1, 3); f, c, d = kit.BVH(Y, u).closest(p); m = unit(np.einsum("nk,nkj->nj", c, kit.vertex_normals(Y, u)[u[f]])); r = ((p - np.einsum("nk,nkj->nj", c, Y[u[f]])) * m).sum(1); bad |= ((r > out) & (r > .70 * d) & (d < .060)).reshape(len(t), -1).any(1)
    return bad

def grown(t, m, n):
    """those faces and all that touch them"""
    v = np.zeros(n, bool); v[t[m].ravel()] = True; return v[t].any(1)

def crest(S, under, step=.012, near=.030):
    """where a cloth lying on others turns back under itself: along this line its outside stops facing away from them. For each piece the longest such line on the pattern, as points step apart. Without points right there the triangles cut the fold short in dents, and one looks into them from outside"""
    from scipy.ndimage import gaussian_filter1d; from scipy.sparse.csgraph import connected_components; S.prep(); n = np.concatenate([u.n for u in under]); T = np.concatenate([u.t + k for u, k in zip(under, np.cumsum([0] + [len(u.co) for u in under]))]); f, b, d = kit.BVH(np.concatenate([u.co for u in under]), T).closest(S.co); F = (S.n * unit(np.einsum("nk,nkj->nj", b, n[T[f]]))).sum(1); o = {}
    for i, nm in enumerate(S.names):
        t = S.ptri[S.pid[S.ptri[:, 0]] == i]; g = F[S.wid[t]]; m = ((g > 0).any(1) & (g < 0).any(1)) & (d[S.wid[t]] < near).all(1); t, g = t[m], g[m]
        if len(t) == 0: continue          # this piece never turns back
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); h = np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]); k = np.nonzero((h[:, 0] > 0) != (h[:, 1] > 0))[0]; n_ = len(S.uv); lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n_, n_)), directed=False)[1]
        e, h = e[k], h[k]; w = (h[:, 0] / (h[:, 0] - h[:, 1]))[:, None]; q = S.uv[e[:, 0]] * (1 - w) + S.uv[e[:, 1]] * w; l = lab[e[:, 0]]; best = max(np.unique(l), key=lambda c: np.linalg.norm(np.ptp(q[l == c], axis=0))); q = q[l == best]; c = q.mean(0); a = np.linalg.svd(q - c, full_matrices=False)[2]; r = (q - c) @ a.T; j = np.argsort(r[:, 0]); r = r[j]; x = np.arange(r[0, 0], r[-1, 0], .004); y = gaussian_filter1d(np.interp(x, r[:, 0], r[:, 1]), 1.5, mode="nearest"); r = resample(np.c_[x, y], max(2, int(round((x[-1] - x[0]) / step)))); o[nm] = [c + r @ a]
    return o

def fitting(C, i, x, t, n, least=.30):
    """the normals of these points of a cloth that lies on others (x, t, n) are turned until they fit every face about them that one sees from outside. On a bend the sculpt's own normal already looks sideways or down; more than a right angle off a large face it is out of the normal map's reach, and the face goes dark up to a hard line"""
    f = np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]]); a = np.linalg.norm(f, axis=1); f = f / np.maximum(a, 1e-12)[:, None]; k, b, _ = kit.BVH(x, t).closest(C.x[C.t].mean(1)); out = ((f * np.einsum("nk,nkj->nj", b, n[t[k]])).sum(1) > 0) & (a > 1e-8); mean = np.zeros_like(C.n); on = np.isin(C.t, i) & out[:, None]; r, c = np.nonzero(on); np.add.at(mean, C.t[r, c], (f * a[:, None])[r]); mean = unit(mean); fit_ = lambda: (lambda o: (np.minimum.at(o, C.t[r, c], (C.n[C.t[r, c]] * f[r]).sum(1)), o)[1])(np.ones(len(C.n))); first = fit_()
    for _ in range(60):
        d = fit_(); m = d < least
        if not m.any(): break
        C.n[m] = unit(C.n[m] + .10 * mean[m])
    d = fit_(); print("  %s: normals on the bend turned at %d points, they fit the faces outside by %.2f at least, %.2f before" % (C.name, (first < least).sum(), d.min(), first.min()))

def hood_parts(bag, BW, mv, HC, HW, JC, JW, both=("l", "r")):
    """the hood lying on the jacket's collar, with its inside, and the collar. Of all these only the faces somebody could ever see stay in"""
    fr = [("hood_" + s, "front") for s in both]; ph = fr + [("hood_" + s, "neck") for s in both]; pc = [("collar", e) for e in ("neck", "fall", "end_l", "end_r")]
    Garment.dense = {k: .52 for k in fr}; cr = crest(sculpted("hood", "hood", 1, .0028), (Surf("jacket"), Surf("collar"))); LINES.update(cr); g, _, _ = HO.build(.0185); Garment.dense = {}; LINES.clear(); gc = CO.build(.0135); gc.tri = gc.tri[:, [0, 2, 1]]
    C = Coarse(g, "hood", "hood", pin=ph, bend=cr); bend_finer(g, C, .0013, .0080); C = settled(g, "hood", "hood", ph, bend=cr); C.ease(3, np.unique(g.wid[np.r_[np.concatenate([g.eid(*k) for k in ph]), np.nonzero(near_lines(g, cr, .022))[0]]])); K = Coarse(gc, "collar", "collar", pin=pc); bend_finer(gc, K, .0013, .0080); K = settled(gc, "collar", "collar", pc); K.ease()
    nk = np.unique(g.wid[np.concatenate([g.eid("hood_" + s, "neck") for s in both])]); ln_ = [resample(HC.x[HC.g.wid[HC.g.eid(n, "neck")]], 400) for n in ("front", "back")]; i_ = cKDTree(np.concatenate(ln_)).query(C.x[nk])[1]; f_, b_, _ = kit.BVH(HC.x, HC.t).closest(np.concatenate(ln_)[i_]); C.x[nk] = np.concatenate(ln_)[i_] - unit(np.einsum("nk,nkj->nj", b_, HC.n[HC.t[f_]])) * .0012 - (0, 0, .0020); C.n = tri_normals(C.x, C.t); C.S.prep()
    for p_ in cr: i_ = np.nonzero(on_lines(g, cr) & (g.pid == g.names.index(p_)))[0]; n_ = C.S.at(p_, g.uv[i_])[1]; C.n[g.wid[i_]] = n_ * np.sign((n_ * C.n[g.wid[i_]]).sum())          # right on the bend the faces of both sides would each pull the shading their way, now here, now there
    if cr: fitting(C, np.unique(g.wid[on_lines(g, cr)]), np.concatenate([JC.x, K.x]), np.concatenate([JC.t, K.t + len(JC.x)]), np.concatenate([JC.n, K.n]))
    f_, b_, _ = kit.BVH(JC.x, JC.t).closest(K.x); WK = smooth_w(np.einsum("nk,nkb->nb", b_, JW[JC.t[f_]]), K.t, gc.nw, 6)          # the collar is sewn to the jacket and lies on it
    W = BW(C.x, ["Spine2", "LeftShoulder", "RightShoulder", "Neck"]); W = smooth_w(W, C.t, g.nw, 10); W[:, IX["Neck"]] *= .6; W /= W.sum(1, keepdims=True); f_, b_, d_ = kit.BVH(K.x, K.t).closest(C.x); W = W + (np.einsum("nk,nkb->nb", b_, WK[K.t[f_]]) - W) * ss((.050 - d_) / .036)[:, None]; W = smooth_w(W, C.t, g.nw, 4)          # where it rests on the collar it moves with the collar
    f_, b_, d_ = kit.BVH(JC.x, JC.t).closest(C.x); W = W + (np.einsum("nk,nkb->nb", b_, JW[JC.t[f_]]) - W) * ss((RESTS - d_) / (RESTS - .010))[:, None]; W = smooth_w(W, C.t, g.nw, 4)          # the same for shoulders and back, on which its lower half lies
    sm = np.concatenate([resample(HC.x[HC.g.wid[HC.g.eid(n, "neck")]], 200) for n in ("front", "back")]); d_ = cKDTree(sm).query(C.x)[0]; f_, b_, _ = kit.BVH(HC.x, HC.t).closest(C.x); W = W + (np.einsum("nk,nkb->nb", b_, HW[HC.t[f_]]) - W) * ss((.034 - d_) / .030)[:, None]          # and it stays sewn to the neckline
    # the inside: the same faces, a cloth's thickness further in, or half way to the next layer where the hood is folded flat
    rim = np.unique(g.wid[np.concatenate([g.eid(*k) for k in fr])]); hit, _, gap = kit.BVH(C.x, C.t).rays(C.x - C.n * .0006, -C.n, 0, .1); th = np.where(hit >= 0, np.clip(.45 * gap, .0004, .0042), .0042); th = np.minimum(th, smooth_w(th[:, None], C.t, g.nw, 2)[:, 0]); th[rim] = .0046; ti = C.t[:, [0, 2, 1]]; fn = unit(np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]])); vi, fi = C.t.ravel(), np.repeat(np.arange(len(C.t)), 3); xi = C.x - C.n * th[:, None]; free = np.ones(len(xi), bool); free[rim] = False
    for _ in range(60):          # in the bend of a tight fold straight back is not inside: every point moves until it lies behind all the faces around it
        out = np.maximum(((xi[vi] - C.x[C.t[fi, 0]]) * fn[fi]).sum(1) + .0004, 0); c = np.bincount(vi, out > 0, len(xi)); d = np.stack([np.bincount(vi, -out * fn[fi, k], len(xi)) for k in range(3)], 1) / np.maximum(c, 1)[:, None]; xi += d * free[:, None]
        if out.max() < 5e-5: break
    bad = shows(mv, C.x, W, C.t, xi, W, ti)
    print("  hood lining: %d faces still come through at a fold" % bad.sum())
    kx = untangle(K.x + K.n * .0034, K.t, 6, tag="collar's outside"); kn = K.n; ku = K.x.copy(); tu = K.t[:, [0, 2, 1]]; e_ = np.unique(gc.wid[gc.eid("collar", "neck")]); jl = np.concatenate([resample(JC.x[JC.g.wid[JC.g.eid(n, "neck")]], 400) for n in ("front_l", "back", "front_r")]); jn = np.concatenate([resample(JC.n[JC.g.wid[JC.g.eid(n, "neck")]], 400) for n in ("front_l", "back", "front_r")]); top = np.array([JC.x[np.intersect1d(JC.g.wid[JC.g.eid(n, "neck")], JC.g.wid[JC.g.eid(n, "cf")])[0]] for n in ("front_l", "front_r")]); far = cKDTree(top).query(jl)[0]; jl, jn, far = jl[far > .005], jn[far > .005], far[far > .005]; i_ = cKDTree(jl).query(K.x[e_])[1]; ku[e_] = jl[i_]; kx[e_] = jl[i_] - unit(jn[i_]) * (.0036 * ss(far[i_] / .018))[:, None]          # it ends just behind the jacket's front edge, or its tip pokes out there
    v = visible(mv, [(C.x, W, C.t), (xi, W, ti), (kx, WK, K.t), (ku, WK, tu)], [(JC.x, JW, JC.t), (HC.x, HW, HC.t)], (.002, .008, .002, .010)); v = [grown(t, m, len(x)) for m, (t, x) in zip(v, ((C.t, C.x), (ti, xi), (K.t, kx), (tu, ku)))]; print("  seen of the hood: %d of %d faces outside, %d inside; of the collar %d of %d, %d underneath" % (v[0].sum(), len(C.t), v[1].sum(), v[2].sum(), len(K.t), v[3].sum()), flush=True)
    pn = np.array(g.names)[g.pid[g.tri[:, 0]]]; bag.add("hood", "Body", "cloth", C.x, C.n, W, C.t[v[0]], g.uv[g.tri[v[0]]], np.char.add("hood/", pn[v[0]].astype(str)), "cloth", garment="hood")
    for s in both: edge_band(bag, C, "hood", "Body", "hood_" + s, "front", W, .0046, 0, 0)
    bag.add("hood.in", "Body", "cloth", xi, -C.n, W, ti[v[1]], g.uv[g.tri[v[1]][:, [0, 2, 1]]] * np.where(pn[v[1]] == "hood_l", 1, -1)[:, None, None] ** np.array([1, 0]), np.where(pn[v[1]] == "hood_l", "hood_in_l", "hood_in_r"), "hood_in")
    C, g, W = K, gc, WK; C.x = kx; bag.add("collar", "Body", "cloth", C.x, C.n, W, C.t[v[2]], g.uv[g.tri[v[2]]], "collar/collar", "cloth", garment="collar")
    edge_band(bag, C, "collar", "Body", "collar", ("end_r", "fall", "end_l"), W, .0034, 0, 0)
    bag.add("collar.in", "Body", "cloth", ku, -kn, W, tu[v[3]], g.uv[g.tri[v[3]][:, [0, 2, 1]]], "collar/collar", "share"); return [(bag.p[k]["x"], bag.p[k]["W"], bag.p[k]["t"]) for k in range(len(bag.p)) if bag.p[k]["name"].split(".")[0] in ("hood", "collar")]

def cloth(bag, P, man, mv):
    BW = BodyWeights(man, P); both = ("l", "r"); fitted = layers(P, man, mv)
    # jacket
    C, W = fitted["jacket"]
    cloth_part(bag, C, "jacket", "Body", W=W, piece_group=dict(sleeve_l="Arms", sleeve_r="Arms")); JC, JW = C, W
    for s in both: edge_band(bag, C, "jacket", "Body", "front_" + s, ("neck", "cf", "hem")[::1 if s == "l" else -1], W, .0036, 0, 0)          # one edge round neck, front and hem, so no corner gapes
    for s in both: edge_band(bag, C, "jacket", "Body", "front_" + s, "hem", W, .0036, .050, 2, rim=False); edge_band(bag, C, "jacket", "Arms", "sleeve_" + s, "hem", W, .0036, 0, 0); jk_turnup(bag, C, "sleeve_" + s, W); jk_inside(bag, C, "front_" + s, W, fit.Moves(pose(), t_pose(), fit.USE + ["reach"]), fitted)
    edge_band(bag, C, "jacket", "Body", "back", "hem", W, .0036, .050, 2)
    for n in ("front_l", "back", "front_r"): edge_band(bag, C, "jacket", "Body", n, "neck", W, .0036, .040, 1, rim=n == "back")          # under the collar, where one can look in from above
    # hoodie: only what can ever be seen
    C, W = fitted["hoodie"]
    g = C.g; keep = hoodie_keep; C.x = slim(C, JC, fitted["jeans"][0], both)
    # the end of the cuff that the jacket sleeve always hides is drawn in, so it can never touch the sleeve from inside
    for s in both: k = np.nonzero(g.pid == g.names.index("cuff_" + s))[0]; u, j = np.unique(g.wid[k], return_index=True); C.x[u] -= C.n[u] * (.0022 * ss((g.uv[k[j], 1] - .044) / .022))[:, None]
    HC, HW = C, W; over_ = hood_parts(bag, BW, mv, HC, HW, JC, JW); v = visible(mv, [(HC.x, HW, HC.t)], over_ + [(JC.x, JW, JC.t)], cover=-1)[0]; cen = g.uv[g.tri].mean(1); pn = np.array(g.names)[g.pid[g.tri[:, 0]]]; k = keep(pn, cen); m = (k | (grown(HC.t, v, len(HC.x)) & np.isin(pn, ("front", "back")))) & (v | ~through(mv, (HC.x, HW, HC.t), (JC.x, JW, JC.t))); print("  hoodie: %d faces kept, %d of them because one can look in at the neck or the front" % (m.sum(), (m & ~k).sum()))
    cloth_part(bag, C, "hoodie", "Body", m, dict(sleeve_l="Arms", sleeve_r="Arms", cuff_l="Arms", cuff_r="Arms"), W)
    for n in ("rib_f", "rib_b"): edge_band(bag, C, "hoodie", "Body", n, "bottom", W, .0040, .030, 1, "lining_g")
    for s in both: edge_band(bag, C, "hoodie", "Arms", "cuff_" + s, "bottom", W, .0036, .030, 1, "lining_g")
    # jeans
    C, W = fitted["jeans"]; g = C.g; v_ = np.full(g.nw, -9.); np.maximum.at(v_, g.wid, g.uv[:, 1])
    # towards the waist they move with the hoodie lying on them, so the waistband can never push out through hoodie or jacket when he bends
    f, b, _ = kit.BVH(HC.x, HC.t).closest(C.x); W = W + (np.einsum("nk,nkb->nb", b, HW[HC.t[f]]) - W) * ss((v_ - WAIST[0]) / (WAIST[1] - WAIST[0]))[:, None]
    C.x = tuck_in(C.x, C.t, HC.x, HC.t)
    cloth_part(bag, C, "jeans", "Body", lambda n, c: c[:, 1] < np.where(np.char.startswith(n.astype(str), "back"), .30, TOPF), W=W)          # up to the waistband behind, for the same reason
    for n in g.names: edge_band(bag, C, "jeans", "Body", n, "hem", W, .0014, .030, 1, "lining_d")          # worn through at the fold: one thin layer, no roll
    C_, W_ = C, W
    # trims
    J = Surf("jacket"); lie = lambda p, q: JC.at(p, q, JC.x)[0]; x, t, loc = PT.buttons(J, low=True, at=lie); spots = PT.button_spots(J, at=lie); k = len(x) // len(spots); gr = [p for _, _, p, _ in spots]          # each lies in the light mesh itself, not where the sculpt has its cloth
    W = np.concatenate([np.repeat(JC.at(p, np.array([uv]), JW)[0], k, 0) for _, _, p, uv in PT.button_spots(J)]);
    for q, f in (("Body", lambda p: p[0] == "f"), ("Arms", lambda p: p[0] == "s")): m = np.array([f(gr[a // k]) for a in t[:, 0]]); bag.add("buttons", q, "cloth", x, tri_normals(x, t), W, t[m], loc[t[m]], "button", "button")
    hd = next(p for p in bag.p if p["name"] == "hood"); X_, T_, V_ = np.concatenate([HC.x, hd["x"]]), np.concatenate([HC.t, hd["t"] + len(HC.x)]), np.concatenate([HW, hd["W"]]); x, t, uv = PT.drawstrings(Surf("hood"), Surf("hoodie2"), low=True, on=(X_, T_)); i, b, _ = kit.BVH(X_, T_).closest(x); W = np.einsum("nk,nkb->nb", b, V_[T_[i]]); W = limit(smooth_w(W, t, len(x), 10)); bag.add("strings", "Body", "cloth", x, tri_normals(x, t), W, t, np.c_[np.where(uv[:, 0] > .30, uv[:, 0] - .2455, uv[:, 0]) if False else uv[:, 0], uv[:, 1] * .0170][t], "string", "string")
    boot_parts(bag); frays(bag, fitted, (C_, W_), (JC, JW)); hat_parts(bag); return dict(hoodie=(HC, HW), jacket=(JC, JW))

# ---------------------------------------------------------------- skin
def uv_islands(uv, start, total, sel):
    """connected pieces of the base body's own unwrap among the selected faces"""
    key = np.round(uv * 20000).astype(np.int64); k = key[:, 0] * 10 ** 7 + key[:, 1]; u, inv = np.unique(k, return_inverse=True); lab = {}; r = np.arange(len(u))
    def f(i):
        while r[i] != i: r[i] = r[r[i]]; i = r[i]
        return i
    for q in sel:
        c = inv[start[q]:start[q] + total[q]]; a = f(c[0])
        for b in c[1:]: b = f(b); r[b] = a if False else a; a = f(a)
    root = np.array([f(inv[start[q]]) for q in sel]); u2, l = np.unique(root, return_inverse=True); return l

def mend(T, Uv, I):
    """where small faces lie along the edge of a bigger one, the bigger one is cut in two at the point in between: otherwise a slit opens there"""
    T, Uv, I = [list(map(int, t)) for t in T], [np.array(u) for u in Uv], list(I)
    for _ in range(6):
        e = {(t[j], t[(j + 1) % 3]): (k, j) for k, t in enumerate(T) for j in range(3)}; op = {q for q in e if (q[1], q[0]) not in e}; out = {}; [out.setdefault(a, []).append(b) for a, b in op]; done = set(); n = 0
        for a, b in sorted(op):
            for m in out.get(b, []):
                if (m, a) not in op or len({e[(a, b)][0], e[(b, m)][0], e[(m, a)][0]} - done) < 3: continue          # three different faces, none of them touched yet
                q = {}; [q.update({v: Uv[e[x][0]][(e[x][1] + s) % 3]}) for x in ((a, b), (b, m), (m, a)) for s, v in ((0, x[0]), (1, x[1]))]; l = [np.linalg.norm(q[x[1]] - q[x[0]]) for x in ((a, b), (b, m), (m, a))]
                if l[0] < max(l) or len({I[e[x][0]] for x in ((a, b), (b, m), (m, a))}) > 1: continue
                k, j = e[(a, b)]; c = T[k][(j + 2) % 3]; ua, ub, uc = (Uv[k][(j + s) % 3] for s in range(3)); um = Uv[e[(b, m)][0]][(e[(b, m)][1] + 1) % 3]
                T[k], Uv[k] = [a, m, c], np.array([ua, um, uc]); T.append([m, b, c]); Uv.append(np.array([um, ub, uc])); I.append(I[k]); done |= {k, e[(b, m)][0], e[(m, a)][0]}; n += 1
        if not n: break
        print("    mended %d slits" % n)
    return np.array(T), np.array(Uv), np.array(I)
def whole(x, t, least):
    """faces belonging to connected pieces of at least that many faces"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, w = np.unique(np.round(x, 6), axis=0, return_inverse=True); w = w.ravel()[t]; e = np.concatenate([w[:, :2], w[:, 1:]]); n = w.max() + 1; _, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False); l = l[w[:, 0]]; return np.bincount(l)[l] >= least

def eye_corner(v, t, an, az, s):
    """the globe turns away at 12 mm, the lids meet at 13: between them stood a straight black wedge at the outer corner. The globe is turned about its axis until one row of points runs exactly into that corner, and its two outermost points there are drawn out below the lids, so the white narrows to a point and vanishes under them, seen from the side as well: drawn out too little it ends there in a blunt cut. The unwrap follows the angles, so the painting stays where it is"""
    aim, near, tip = ((-8.3, (.0121, -.0031), (.0144, .0016)), (192., (.0119, -.0030), (.0132, .0021)))[s < 0]; off = np.radians(aim) - 2 * np.pi / 22 * round(np.radians(aim) / (2 * np.pi / 22)); c, k = np.cos(off), np.sin(off); v = np.c_[v[:, 0] * c - v[:, 2] * k, v[:, 1], v[:, 0] * k + v[:, 2] * c]; az = az + off
    d = np.degrees(an); on = np.abs((az - np.radians(aim) + np.pi) % (2 * np.pi) - np.pi) < .01; r = np.array([np.cos(np.radians(aim)), 0, np.sin(np.radians(aim))])
    for lo, hi, (out, deep) in ((70, 80, near), (95, 105, tip)): i = np.nonzero(on & (d > lo) & (d < hi))[0]; assert len(i) == 1; v[i] = r * out + (0, deep, 0)
    return v, t, an, az
def eye_normals(c, t, an, mid):
    """normals of the globe: outside the bulge of the cornea they point straight away from its middle. Averaged from the triangles they would turn 14 degrees within one narrow row at 48 degrees, where the fine rows end and the coarse ones begin, and that stands as an upright edge on the white. The two points drawn out in the corner keep their own; mid: middle of the globe"""
    n = tri_normals(c, t); d = c - mid; r = np.linalg.norm(d, axis=1); k = (np.degrees(an) > 38) & (np.abs(r - np.median(r[np.degrees(an) > 38])) < .0001); n[k] = d[k] / r[k][:, None]; return n
def skin(bag, P, man, fitted):
    d = np.load(HERE + "/cache/base_L0.npz"); st, lp, tot, uv = d["start"], d["loops"], d["total"], d["uv"].astype(float); n0 = len(d["co"]); W0 = np.load(HERE + "/cache/base_weights.npz")["W"].astype(float); W0 = W0 / W0.sum(1, keepdims=True)
    import hood; hoodie = Surf("hoodie2"); HB = kit.BVH(hoodie.co, hoodie.t)
    D3 = np.load(HERE + "/cache/base_L3.npz"); D3 = dict(co=D3["co"], loops=D3["loops"].reshape(-1, 4), uv=D3["uv"].astype(float).reshape(-1, 4, 2)); first = np.cumsum(np.r_[0, np.where(tot == 4, 64, 48)])[:-1]; pat = np.load(HERE + "/cache/grid_pattern.npy").ravel()
    def grids(F): i = first[F][:, None] + np.arange(64); G = np.zeros((len(F), 81), np.int64); U = np.zeros((len(F), 81, 2)); G[:, pat] = D3["loops"][i].reshape(len(F), -1); U[:, pat] = D3["uv"][i].reshape(len(F), -1, 2); return G.reshape(-1, 9, 9), U.reshape(-1, 9, 9, 2)          # each coarse quad as its 9 x 9 finest points
    def part(name, group, idx, rest, posed_, tris_hi, keepface, prio, inset=None, mirror=False, cull=True, fine=None, tol=None, follow=None, always=()):
        """L0 faces of a sculpted part: positions straight off the sculpt"""
        g = np.full(max(idx.max() + 1, n0), -1); g[idx] = np.arange(len(idx)); have = g[:n0] >= 0; F = [q for q in range(len(st)) if have[lp[st[q]:st[q] + tot[q]]].all()]; F = np.array(F); v = np.nonzero(have)[0]; X = np.zeros((n0, 3)); X[v] = posed_[g[v]]; nh = kit.vertex_normals(posed_, tris_hi); Nn = np.zeros((n0, 3)); Nn[v] = nh[g[v]]; F = np.array([q for q in F if keepface(X[lp[st[q]:st[q] + tot[q]]])])
        o = np.array([X[lp[st[q]:st[q] + tot[q]]].mean(0) for q in F]); m = np.array([Nn[lp[st[q]:st[q] + tot[q]]].mean(0) for q in F]); m = unit(m); rng = np.random.default_rng(0); d = unit(rng.normal(size=(240, 3))); ec, et, _ = posed.eye(P); cl = [(posed_, tris_hi), (ec, et)] + [(q.co, q.t) for q in map(Surf, ('hoodie2', 'hood', 'collar', 'jacket'))]; cu = np.cumsum([0] + [len(q[0]) for q in cl]); B = kit.BVH(np.concatenate([q[0] for q in cl]), np.concatenate([q[1] + a for q, a in zip(cl, cu)])); see = np.zeros(len(F), int)
        for k in (d if cull else []): f = (m @ k) > .05; see[f] += B.rays(o[f] + m[f] * .0004, np.tile(k, (f.sum(), 1)), 0, .5)[0] < 0
        see = see > 5
        nb = {}; [nb.setdefault(int(c), []).append(i) for i, q in enumerate(F) for c in lp[st[q]:st[q] + tot[q]]]; near = see.copy()
        for _ in range(2): near = np.array([any(near[j] for c in lp[st[q]:st[q] + tot[q]] for j in nb[int(c)]) for q in F])                # keep two rows beyond what can be seen, for when the neck moves
        F = F[near | np.isin(F, always)] if cull else F                # faces nobody can ever see (back of the sockets, under the hat) are left out, the lining of the mouth is not
        inner = np.zeros(len(D3['co']), bool); lin = F[np.isin(F, always) & (tot[F] == 4)]
        if len(lin): inner[grids(lin)[0].ravel()] = True
        lab = uv_islands(uv, st, tot, F); tri = F[tot[F] == 3]; ltri = lab[tot[F] == 3]; lab = lab[tot[F] == 4]; F = F[tot[F] == 4]; gr, gu = grids(F); at = lambda ids: rest[g3[ids]]
        g3 = np.full(len(D3["co"]), -1); g3[idx] = np.arange(len(idx))
        # quadtree: big faces where the skin is smooth, small ones where the finest shapes are; neighbours of different size meet point to point
        cell = np.c_[np.arange(len(F)), np.zeros((len(F), 2), int)]; leaves = []; deep = np.isin(F, always) & (posed_[g3[gr[:, 4, 4]], 1] > -.151)          # the lining of the mouth stays coarse behind the lips
        for s in (8, 4, 2):
            want = fine(at(gr[cell[:, 0], cell[:, 1] + s // 2, cell[:, 2] + s // 2])) if fine else np.full(len(cell), 8)
            if tol:          # also split wherever a flat face would sit further than this from the sculpt
                k = np.arange(s + 1); X_ = posed_[g3[gr[cell[:, 0, None, None], cell[:, 1, None, None] + k[None, :, None], cell[:, 2, None, None] + k[None, None]]]]; a_ = (k / s)[None, :, None, None]; b_ = (k / s)[None, None, :, None]; flat = (1 - a_) * (1 - b_) * X_[:, :1, :1] + (1 - a_) * b_ * X_[:, :1, -1:] + a_ * b_ * X_[:, -1:, -1:] + a_ * (1 - b_) * X_[:, -1:, :1]; want = np.where(np.linalg.norm((X_ - flat).mean((1, 2)), axis=1) > tol[(8, 4, 2).index(s)], np.minimum(want, s // 2), want)
            want = np.where(deep[cell[:, 0]], 8, want); go = want < s; leaves += [(q, r, c, s) for q, r, c in cell[~go]]; h = s // 2; cell = np.concatenate([cell[go] + (0, i, j) for i in (0, h) for j in (0, h)])
            if s == 2: leaves += [(q, r, c, 1) for q, r, c in cell]
        used = np.zeros(len(D3["co"]), bool); T = []; Uv = []; I = []
        for q, r, c, s in leaves: used[gr[q, [r, r, r + s, r + s], [c, c + s, c + s, c]]] = True
        for q, r, c, s in leaves:
            k = np.arange(s); R_ = np.r_[k * 0 + r, r + k, k * 0 + r + s, r + s - k]; C_ = np.r_[c + k, k * 0 + c + s, c + s - k, k * 0 + c]; ids = gr[q, R_, C_]; m = used[ids]; ids, R_, C_ = ids[m], R_[m], C_[m]; u = gu[q, R_, C_]
            if len(ids) == 4:
                x4 = posed_[g3[ids]]
                if np.linalg.norm(x4[0] - x4[2]) > np.linalg.norm(x4[1] - x4[3]): ids = np.roll(ids, -1); u = np.roll(u, -1, 0)          # cut quads along the shorter diagonal
                T += [ids[[0, 1, 2]], ids[[0, 2, 3]]]; Uv += [u[[0, 1, 2]], u[[0, 2, 3]]]; I += [lab[q]] * 2
            else:
                h = s // 2; mid = gr[q, r + h, c + h]; um = gu[q, r + h, c + h]
                for a in range(len(ids)): b = (a + 1) % len(ids); T.append((mid, ids[a], ids[b])); Uv.append((um, u[a], u[b])); I.append(lab[q])
        for q, l in zip(tri, ltri): T.append(lp[st[q]:st[q] + 3]); Uv.append(uv[st[q]:st[q] + 3]); I.append(l)
        T, Uv, I = mend(np.array(T), np.array(Uv, float), np.array(I)); ids, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 3).astype(np.int32); X = posed_[g3[ids]]; Wn = np.zeros((len(ids), len(NAMES))); loc = np.full(len(D3["co"]), -1); loc[ids] = np.arange(len(ids)); u8 = np.arange(9) / 8.
        for q in range(len(F)):          # weights in between are blended from the corners
            c = lp[st[F[q]]:st[F[q]] + 4]; i, j = np.nonzero(loc[gr[q]] >= 0); Wn[loc[gr[q, i, j]]] = ((1 - u8[i]) * (1 - u8[j]))[:, None] * W0[c[0]] + ((1 - u8[i]) * u8[j])[:, None] * W0[c[1]] + (u8[i] * u8[j])[:, None] * W0[c[2]] + (u8[i] * (1 - u8[j]))[:, None] * W0[c[3]]
        for q in tri: c = lp[st[q]:st[q] + 3]; Wn[loc[c]] = W0[c]
        assert (np.abs(Wn.sum(1) - 1) < 1e-6).all(), 'vertex without weights'
        if follow is not None: Wn = follow(X, Wn, T)
        if inset is not None: X = inset(X, np.arange(len(X)))
        if mirror: T = T[:, [0, 2, 1]]; Uv = Uv[:, [0, 2, 1]] * (-1, 1); Wn = Wn[:, [IX[b.replace('Left', 'Right') if b.startswith('Left') else b.replace('Right', 'Left')] for b in NAMES]]
        sc = np.zeros(I.max() + 1); names = []
        for l in range(I.max() + 1):
            m = I == l; a3 = np.linalg.norm(np.cross(X[T[m, 1]] - X[T[m, 0]], X[T[m, 2]] - X[T[m, 0]]), axis=1).sum(); q = Uv[m]; a2 = np.abs(np.cross(np.c_[q[:, 1] - q[:, 0], np.zeros(len(q))], np.c_[q[:, 2] - q[:, 0], np.zeros(len(q))])[:, 2]).sum(); sc[l] = np.sqrt(a3 / a2) * prio(X[T[m]].mean(1), a3 / 2, q); names.append("%s/%d" % (name, l))
        bag.add(name, group, "skin", X, tri_normals(X, T), Wn, T, Uv * sc[I][:, None, None], np.array(names)[I], "skin", scale=sc, mirror=mirror, v_in=inner[ids].astype(float)); print("  %-7s %5d tris, %d islands" % (name, len(T), len(sc)))
    hd = np.load(HERE + "/cache/head_hi.npz"); x, t, W, idx = posed.head(P); import beanie as K
    def kf(c):
        th = np.arctan2(c[:, 0], -(c[:, 1] + .045)); d, i = cKDTree(neck).query(c)
        if ((d > .024) & (c[:, 2] < neck[i, 2])).all(): return False          # nobody looks further into the neckline than this
        return not (c[:, 2] > K.edge_z(th) + .016).all() and c[:, 2].max() > 1.475 and (np.abs(c[:, 0]).max() < .105 or c[:, 2].min() > 1.60)
    def under(X, v):
        X = X.copy(); i = v[(X[v, 2] < 1.600) & (X[v, 2] > 1.40)]; t_, b, dd = HB.closest(X[i]); p = np.einsum("nk,nkj->nj", b, hoodie.co[hoodie.t[t_]]); n = unit(np.einsum("nk,nkj->nj", b, hoodie.n[hoodie.t[t_]])); r = X[i] - p; s = (r * n).sum(1); w = np.clip(-.0060 - s, None, 0) * (dd < .03) * ss(1.15 - np.linalg.norm(r - s[:, None] * n, axis=1) / .017) * ss((1.600 - X[i][:, 2]) / .025); X[i] += n * w[:, None]          # 6 mm below the cloth, and back to its own place over the first 2 cm above the neckline
        t_, b, dd = hb.closest(X[i]); p = np.einsum("nk,nkj->nj", b, HC.x[HC.t[t_]]); n = unit(np.einsum("nk,nkj->nj", b, hn[HC.t[t_]])); r = X[i] - p; s = (r * n).sum(1); deep = ss((cKDTree(neck).query(X[i])[0] - .001) / .010) * ss((.0065 - np.linalg.norm(r - s[:, None] * n, axis=1)) / .005); X[i] += n * (np.clip(-.0045 - s, None, 0) * (dd < .03) * deep)[:, None]; return X          # and below the light mesh as well, which sits a little deeper in places
    HC, HW = fitted["hoodie"]; hb = kit.BVH(HC.x, HC.t); hn = kit.vertex_normals(HC.x, HC.t); neck = np.concatenate([resample(HC.x[HC.g.wid[HC.g.eid(n, "neck")]], 200) for n in ("front", "back")])
    def tucked(X, W, T):
        """towards the hoodie's neckline the skin takes over the hoodie's movement, slowly, over the whole lower neck: it neither comes through the cloth nor creases above it"""
        f, b, d = hb.closest(X); h = neck[cKDTree(neck).query(X)[1], 2] - X[:, 2]; am = ss((h + NECK[0]) / (NECK[0] + NECK[1])) * ss((.075 - d) / .03); W = W + (np.einsum("nk,nkb->nb", b, HW[HC.t[f]]) - W) * am[:, None]; m = ss((h + NECK[0] + .02) / .02) * ss((.075 - d) / .03); V = smooth_w(W, T, len(X), 8); print("  neck: %d points move with the hoodie" % (am > .5).sum()); return W + (V - W) * m[:, None]
    def rigid(X, W):
        """face, jaw and skull follow the head alone, as bone does; only the neck below the jaw line and the nape bends"""
        a = ss((X[:, 2] - (1.600 + .367 * (X[:, 1] + .12)) + .046) / .048)[:, None]; H = np.zeros(len(NAMES)); H[IX["Head"]] = 1; R = W * (1 - H); s = R.sum(1, keepdims=True); N_ = np.zeros(len(NAMES)); N_[IX["Neck"]] = 1; return np.where(s > .02, R / np.maximum(s, .02), N_) * (1 - a) + H * a
    def pr(c, area, q): m = c.mean(0); return .45 if area < .0045 and abs(m[0]) < .05 and m[2] < 1.72 and False else 1.0
    
    import face as Fc, skin as SK
    def fine(c):
        """how small faces have to be, in eighths of the coarse mesh's own"""
        e = c - Fc.EYE * np.where(c[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]); fr = e[:, 1] < .004; r = np.linalg.norm(e, axis=1); dx, dz = e[:, 0] * np.sign(c[:, 0]), e[:, 2]; o = np.full(len(c), 8); ax = np.abs(c[:, 0]); y, z = c[:, 1], c[:, 2]
        o[(ax < .031) & (z > 1.486) & (z < 1.515) & (y < -.122)] = 4; o[(ax < .0215) & (z > 1.5275) & (z < 1.5470) & (y < -.132)] = 4; o[SK.ear_mask(c) > .15] = 4; o[fr & ((dx / .0205) ** 2 + ((dz + .0005) / .0125) ** 2 < 1)] = 4; o[fr & ((dx / .0168) ** 2 + ((dz - .0050) / .0042) ** 2 < 1) & (r > .0118)] = 2; return o
    part("head", "Head", idx, hd["co"], x, t, kf, lambda c, a, q: 1.25, under, fine=fine, tol=HEAD, follow=lambda X, W, T: tucked(X, rigid(X, W), T), always=np.load(HERE + '/cache/bag_faces.npz')['faces'])
    import mouth as MO; w1 = np.zeros(len(NAMES)); w1[IX["Head"]] = 1
    for nm, x, t, uv_, isl, up in MO.parts(): bag.add(nm, "Head", "skin", x, tri_normals(x, t), np.tile(w1, (len(x), 1)), t, uv_, isl, "mouth", up=up); print("  %-7s %5d tris" % (nm, len(t)))
    def cuffed(X, v):
        """skin under the knitted cuff sinks below the cloth and its thickness, so the cuff's edge sits on the hand instead of cutting it"""
        X = X.copy(); t_, b, dd = HB.closest(X[v]); p = np.einsum("nk,nkj->nj", b, hoodie.co[hoodie.t[t_]]); n = unit(np.einsum("nk,nkj->nj", b, hoodie.n[hoodie.t[t_]])); r = X[v] - p; s = (r * n).sum(1); off = np.linalg.norm(r - s[:, None] * n, axis=1); cover = ss((.0050 - off) / .0045) * (dd < .03); X[v] += n * (np.clip(-.0050 - s, None, 0) * cover)[:, None]; return X
    def banded(S_):
        """skin under the knit moves exactly as the knit does. Beyond its edge it goes over into the hand within two inches, by the same curve all round, and the thumb's pull, which
        used to begin far up under the cuff, dies away evenly over the skin between the ball of the thumb and the knit: any quicker or less even and the skin creases when he grips"""
        TH = [IX["LeftHandThumb%d" % j] for j in (1, 2, 3)]; fa, ha = IX["LeftForeArm"], IX["LeftHand"]; at = [P.heads["mixamorig:" + S_ + b] for b in ("Hand", "HandPinky1", "HandPinky2")]          # part() still counts in the left hand's bones here, for either side
        def f(X, Wn, T):
            Wn = HA.own_palm(Wn, X, at); h, s = wrist_share(X, S_); k = ss((s - .009) / BARE); t0 = Wn[:, TH].sum(1); e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); w = 1 / np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 1e-5); A = sp.csr_matrix((w, (e[:, 0], e[:, 1])), (len(X),) * 2); A = A + A.T; L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
            t = np.where(s < .009, 0, t0); i = np.nonzero((s > .009) & (s < .054))[0]; o = np.setdiff1d(np.arange(len(X)), i); t[i] = sl.spsolve(L[i][:, i].tocsc(), -(L[i][:, o] @ t[o])); t = np.minimum(t, np.maximum(t0, t * k)); N = Wn * k[:, None]; N[:, TH] = Wn[:, TH] * (t / np.maximum(t0, 1e-9))[:, None]; N[:, [fa, ha]] = 0; r = 1 - N.sum(1); q = (1 - h) * (1 - ss((s - .009) / .042)); N[:, fa] = r * q; N[:, ha] = r * (1 - q); return N
        return f
    import hands as HA; wb, wx, _, wd = HA.wrist_frame(); knob = np.array(joints.L["Thumb"][1]) + (-.0017, -.0061, .0099)
    def bends(r):
        """half-size faces where the bare wrist bends, where the thumb pulls on it and along the little finger's edge of the palm, quarter-size ones on the thumb's base joint, or the hand's outline breaks in corners"""
        off = lambda d: (r - wb) @ d * joints.SCALE; s, x, _ = HA.across(r); o = np.where((off(wx) > .002) & (off(wx) < np.where(off(wd) > .026, .046, .031)) | (s > 28) & (s < 92) & (x < -21 - .245 * s), 4, 8); o = np.where(np.linalg.norm(r - joints.L["Pinky"][3], axis=1) < .0085, np.minimum(o, 4), o); return np.where(np.linalg.norm(r - knob, axis=1) * joints.SCALE < .008, 2, o)          # the little finger's end in smaller faces too, it looked chopped off
    for s, nm in ((1, "l"), (-1, "r")):
        # the right hand is the left one mirrored, down to its unwrap
        x, t, W, idx = posed.hand(s, P); H = {n[10:]: v for n, v in P.heads.items()}; S_ = "Left" if s > 0 else "Right"; a, b = H[S_ + "ForeArm"], H[S_ + "Hand"]; ax = (b - a) / np.linalg.norm(b - a); L = np.linalg.norm(b - a)
        part("hand_" + nm, "Arms", idx, np.load(HERE + "/cache/hand_hi.npz")["co"], x, t, lambda c: ((c - b) @ ax).max() > -.044 and c[:, 2].min() > .3, lambda c, a, q: 1.15, cuffed, mirror=s < 0, cull=False, fine=bends, tol=HAND, follow=banded(S_))
    # eyes
    for i, s in enumerate((1, -1)):
        v, t, an, az = eye_corner(*Fc.eye_ball(rings=18, segs=22), s); m = np.degrees(an[t]).min(1) < 88; t = t[m]; w = np.zeros((len(v), len(NAMES))); w[:, IX["Head"]] = 1; c = P.skin(v + Fc.EYE * (s, 1, 1), w); r = an / np.radians(95) * .0125; q = np.c_[r * np.cos(az), r * np.sin(az)]; bag.add("eye", "Head", "skin", c, eye_normals(c, t, an, P.skin(np.array([Fc.EYE * (s, 1, 1)]), w[:1])), w, t, q[t] * 1.6, "eye_" + "lr"[i], "eye", v_an=np.c_[an, az], seed=i)

if __name__ == "__main__":
    t0 = time.time(); PA = pose(); PT_ = t_pose(); man = Mannequin(boots=0); bag = Bag(); mv = fit.Moves(PA, PT_); fitted = cloth(bag, PA, man, mv); print("cloth %d tris %.1fs" % (bag.tris(), time.time() - t0), flush=True); skin(bag, PA, man, fitted); print("total %d tris %.1fs" % (bag.tris(), time.time() - t0), flush=True)
    LIN = dict(lining=(.62, .124), lining_g=(.50, .032), lining_d=(.25, .032), fray=FG.FRAY, button=None, string=None, lace=None)
    K = dict(button=2.2, string=1.35, lace=1.6, hood_in_l=.62, hood_in_r=.62)
    atl = {}
    for mat in ("cloth", "skin"):
        ps = [p for p in bag.p if p["mat"] == mat]; names = []; tr = {}
        for p in ps:
            for q in np.unique(p["isl"]): tr.setdefault(str(q), []).append(p["uv"][p["isl"] == q])
        for k_ in tr:
            if k_ in LIN and LIN[k_]: w, h = LIN[k_]; r = np.array([[0, 0], [w, 0], [w, h], [0, h]]); tr[k_] = [r[[[0, 1, 2], [0, 2, 3]]]]
        names = list(tr); I = [np.concatenate(tr[n]) * K.get(n, 1.0) for n in names]; f = HERE + "/cache/pack_%s.pkl" % mat; sig = [(n, len(i), round(float(np.abs(i).sum()), 6)) for n, i in zip(names, I)]; old = pickle.load(open(f, "rb")) if os.path.exists(f) else None
        if old and (old[0] == sig or (os.environ.get("QUICK") and [q[0] for q in old[0]] == names)): s, M = old[1:]          # QUICK: a look at the shape, textures do not fit
        else: s, M, fill = pack.pack(I, G=512 if mat == "cloth" else 384); pickle.dump((sig, s, M), open(f, "wb")); print("  %s atlas: %d islands, fill %.2f, %.2f mm per texel at 4096, %.1fs" % (mat, len(names), fill, 1e3 / s / 4096, time.time() - t0), flush=True)
        M = {n: m @ np.diag([K.get(n, 1.0)] * 2 + [1.0]) for n, m in zip(names, M)}; atl[mat] = (s, M)
        for p in ps: p["auv"] = np.zeros_like(p["uv"]);
        for p in ps:
            for q in np.unique(p["isl"]): m = p["isl"] == q; p["auv"][m] = pack.apply(M[str(q)], p["uv"][m].reshape(-1, 2)).reshape(-1, 3, 2)
    for p in bag.p: A, t = blend(p["W"], PA, PT_); Ai = np.linalg.inv(A); p["xt"] = np.einsum("nij,nj->ni", Ai, p["x"] - t); p["nt"] = unit(np.einsum("nij,nj->ni", Ai, p["n"])); p["M"] = A
    G = dict(parts=bag.p, atlas=atl, heads={n: PT_.heads[n] for n in PT_.names}, tails={n: PT_.tails[n] for n in PT_.names}, names=PT_.names, parents=[b[1] for b in BONES], under={k: (C_.x, C_.t, limit(W_)) for k, (C_, W_) in fitted.items()}); import mouth; mouth.add_shapes(G)          # under: hoodie and jacket whole, as sculpted, for drape_fix.py to drape
    pickle.dump(G, open(HERE + "/cache/game.tmp" + os.environ.get("OUT", ""), "wb")); os.replace(HERE + "/cache/game.tmp" + os.environ.get("OUT", ""), HERE + "/cache/game%s.pkl" % os.environ.get("OUT", ""))
    c = {}; [c.__setitem__(p["name"], c.get(p["name"], 0) + len(p["t"])) for p in bag.p]; print("  " + ", ".join("%s %d" % q for q in c.items()))
    for g in ("Body", "Arms", "Head"): print("  %s: %d tris" % (g, sum(len(p["t"]) for p in bag.p if p["group"] == g)))
    print("done %.1fs" % (time.time() - t0))
