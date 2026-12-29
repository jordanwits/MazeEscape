"""The game mesh. Every piece is a clean, light mesh laid over the same pattern (or grid) as the high-poly sculpt, fitted to it by
least squares, so each texel knows exactly which spot of the sculpt it shows and nothing has to be guessed by ray casting.

Writes cache/game.npz: parts with A-pose positions, normals, four-bone weights, island coordinates and what the bake needs."""
from tailor import *
import pickle
import scipy.sparse as sp, scipy.sparse.linalg as sl
from surf import Surf, sculpted, adjacency, untangle
import detail as D, jacket as JK, hoodie as HD, jeans as JN, collar as CO, hood as HO, boots as BT, parts as PT, posed, pack
from hands import frame as palm_frame
import fit

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def tri_normals(x, t): return unit(kit.vertex_normals(x, t))

# ---------------------------------------------------------------- poses
def rmin(a, b):
    """smallest rotation taking direction a to b"""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float)); v = np.cross(a, b); s = np.linalg.norm(v); return np.eye(3) if s < 1e-9 else rot(v / s, np.degrees(np.arctan2(s, a @ b)))
HEAD = eval(os.environ.get("HEAD", "(.00050, .00080, .0013)")); HAND = (.00042, .00065, .0010)          # metres a flat face may sit off the hand's sculpt before it is split, per size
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
    def __init__(self, g, name, src, res=.0028, pin=()):
        self.g, self.name = g, name; S = sculpted(name, src, 1, res); self.B = {}; R, C, V, F = [], [], [], []
        for i, p in enumerate(S.names):
            m = np.nonzero(S.pid == i)[0]; t, w = self.loc(p, S.uv[m]); k = len(F); R.append(np.repeat(np.arange(len(m)), 3) + k); C.append(g.wid[g.tri[t]].ravel()); V.append(w.ravel()); F.extend(S.co[S.wid[m]])
        A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (len(F), g.nw)); self.t = g.wid[g.tri].astype(np.int32); Adj, _ = adjacency(self.t, g.nw); L = sp.eye(g.nw) - sp.diags(1 / np.maximum(np.asarray(Adj.sum(1)).ravel(), 1)) @ Adj; N = (A.T @ A); s = N.diagonal().mean(); M = (N + .012 * s * (L.T @ L) + 1e-9 * s * sp.eye(g.nw)).tocsc(); b = A.T @ np.array(F); self.x = np.zeros((g.nw, 3)); free = np.ones(g.nw, bool)
        if pin:          # open edges lie exactly on the sculpt's, corners included; left to the fit they would draw in
            S.prep()
            for p, e in pin: i = g.eid(p, e); self.x[g.wid[i]] = S.at(p, g.uv[i])[0]; free[g.wid[i]] = False
        f = sl.splu(M[free][:, free].tocsc()); r = (b - M[:, ~free] @ self.x[~free])[free]; self.x[free] = np.stack([f.solve(r[:, k]) for k in range(3)], 1); self.S = S
        e = np.linalg.norm(A @ self.x - np.array(F), axis=1); self.n = tri_normals(self.x, self.t); print("  %-7s %5d tris, off the sculpt by %.1f mm on average, %.1f at the 99th percentile" % (name, len(g.tri), e.mean() * 1e3, np.percentile(e, 99) * 1e3), flush=True)
    def ease(self, it=30): self.x = untangle(self.x, self.t, it, tag=self.name); self.n = tri_normals(self.x, self.t)
    def loc(self, piece, q):
        g = self.g
        if piece not in self.B: f = np.nonzero(g.pid[g.tri[:, 0]] == g.names.index(piece))[0]; self.B[piece] = (f, kit.BVH(np.c_[g.uv, np.zeros(len(g.uv))], g.tri[f]))
        f, b = self.B[piece]; t, w, _ = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w
    def at(self, piece, q, *fields):
        t, w = self.loc(piece, q); return [np.einsum("nk,nkj->nj", w, a[self.t[t]]) for a in fields]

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

def bend_finer(g, C, tol, least, rounds=3):
    """splits the sides of a light mesh that cut a fold short by more than tol, until none is left or they are shorter than least"""
    S = C.S; S.prep(); X = C.x[g.wid]
    for _ in range(rounds):
        t = g.tri; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, cnt = np.unique(e, axis=0, return_counts=True); m = (g.uv[u[:, 0]] + g.uv[u[:, 1]]) / 2; q = np.zeros((len(u), 3))
        for i, n in enumerate(g.names): k = g.pid[u[:, 0]] == i; q[k] = S.at(n, m[k])[0]
        off = np.linalg.norm(q - (X[u[:, 0]] + X[u[:, 1]]) / 2, axis=1); cut = (cnt == 2) & (off > tol) & (np.linalg.norm(X[u[:, 0]] - X[u[:, 1]], axis=1) > least)
        if not cut.any(): break
        X = split(g, X, u, cut, q[cut])

def along(g, C, rounds=14):
    """turns the side two triangles share the other way where they then lie along a fold instead of across it. Costs nothing, and slivers and corners that face into the cloth go away. (not for jacket and hoodie: round a moving shoulder an even mesh folds more quietly)"""
    S = C.S; S.prep(); X, U = C.x[g.wid], g.uv; pc = g.pid; tot = 0; way = [0]; x2 = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    def cost(T):
        n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); m = U[T].mean(1); q, k = np.zeros((len(T), 3)), np.zeros((len(T), 3)); w = pc[T[:, 0]]
        for i, nm in enumerate(g.names):
            if (w == i).any(): q[w == i], k[w == i] = S.at(nm, m[w == i])
        A = x2(U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]) / 2; e = np.max([np.linalg.norm(X[T[:, i]] - X[T[:, i - 1]], axis=1) for i in range(3)], 0); a3 = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1); off = ((X[T].mean(1) - q) * k).sum(1); c = (n * k).sum(1); way[0] = way[0] or np.sign(np.median(c)); return A, 1 - way[0] * c + .25 * (off / .003) ** 2, np.maximum(e ** 2 / np.maximum(a3, 1e-12) / 3.5 - 1, 0) ** 2
    for r in range(rounds):
        t = g.tri; m = len(t); h = np.concatenate([np.c_[t[:, [k, (k + 1) % 3]], t[:, (k + 2) % 3], np.arange(m)] for k in range(3)]).astype(np.int64); n = len(U); lo, hi = h[:, :2].min(1), h[:, :2].max(1); key = lo * n + hi; o = np.argsort(key, kind="stable"); k = key[o]; i = np.nonzero(k[1:] == k[:-1])[0]; f, b = h[o[i]], h[o[i + 1]]; a_, b_, c_, d_ = f[:, 0], f[:, 1], f[:, 2], b[:, 2]          # triangles (a,b,c) and (b,a,d)
        A, E, H = cost(t); N1, N2 = np.c_[a_, d_, c_], np.c_[d_, b_, c_]; A1, E1, H1 = cost(N1); A2, E2, H2 = cost(N2); s0 = np.sign(A[f[:, 3]]); ok = (A1 * s0 > 1e-9) & (A2 * s0 > 1e-9); A = np.abs(A); q = A[f[:, 3]] + A[b[:, 3]]; old = A[f[:, 3]] * E[f[:, 3]] + A[b[:, 3]] * E[b[:, 3]] + .06 * q * (H[f[:, 3]] + H[b[:, 3]]); new = np.abs(A1) * E1 + np.abs(A2) * E2 + .06 * q * (H1 + H2); gain = np.where(ok, old - new, 0) / q; used = np.zeros(m, bool); t = t.copy(); c = 0
        for j in np.argsort(-gain):
            if gain[j] < .002: break
            u, v = f[j, 3], b[j, 3]
            if used[u] or used[v]: continue
            used[u] = used[v] = True; t[u], t[v] = N1[j], N2[j]; c += 1
        g.tri = t.astype(np.int32); tot += c
        if c == 0: break
    print("  %s: %d sides turned to follow the folds" % (C.name, tot), flush=True)

def settled(g, name, src, pin=(), rounds=2, C=None):
    """the light mesh with its sides turned along the folds and fitted again"""
    C = C or Coarse(g, name, src, pin=pin)
    for _ in range(rounds): along(g, C); C = Coarse(g, name, src, pin=pin)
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
    bag.add(name + ".in", group, "cloth", X, N, Wy, q, U[q], liner, "lining", liner=liner)

FRAY = (.040, .032)          # swatch of loose thread: left half trousers, right half jacket
class Frays:
    """loose thread ends, two triangles for a short one, three for a long one: they hang from an edge, starting a millimetre or two up on the cloth so that they break its line, or stand out of a tear"""
    def __init__(self): self.L = {}
    def add(self, group, x, n, o, W, long, wide, r, half=0, fall=.35, stand=.12, solid=()):
        """x root, n away from the body, o along the thread, one row per thread; long and wide in metres"""
        m = len(x); sd = unit(np.cross(n, o)); d = unit(o * (1 - fall) + np.array([0, 0, -1.]) * fall); a = r.normal(0, .24, (m, 1)); b = r.normal(0, .34, (m, 1)); mid = np.where(long < .0125, .96, .50)[:, None]; q = np.stack([x, x + long[:, None] * (mid * d + mid * a * sd + stand * .6 * n), x + long[:, None] * (d + b * sd + stand * (1 + .6 * r.normal(size=(m, 1))) * n)], 1)
        for S, off in solid:          # lie on the boot, never in it
            for k in (1, 2): f, w, dist = S.closest(q[:, k]); c = S.co[S.tris[f]]; p = np.einsum("nk,nkj->nj", w, c); nn = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); h = ((q[:, k] - p) * nn).sum(1); push = (h < off) & (dist < .03); q[:, k] += nn * np.where(push, off - h, 0)[:, None]
        q[:, 1:, 2] = np.maximum(q[:, 1:, 2], .0025); w2 = wide[:, None] / 2; X = np.stack([q[:, 0] - sd * w2, q[:, 0] + sd * w2, q[:, 1] - sd * w2 * .80, q[:, 1] + sd * w2 * .66, q[:, 2]], 1); u0 = r.uniform(.0015, .0170 - wide) + .020 * half; U = np.stack([np.c_[u0, long * 0], np.c_[u0 + wide, long * 0], np.c_[u0 + wide * .10, long * mid[:, 0]], np.c_[u0 + wide * .83, long * mid[:, 0]], np.c_[u0 + wide * .5, long]], 1); U[..., 1] = np.minimum(U[..., 1] + .001, FRAY[1] - .001)
        t = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]]); few = np.repeat(long < .0125, 3) & np.tile([False, False, True], m); c = np.cross(X[:, 1] - X[:, 0], X[:, 3] - X[:, 0]); T = np.where((((c * n).sum(1) < 0)[:, None, None]), t[:, [0, 2, 1]], t) + 5 * np.arange(m)[:, None, None]; self.L.setdefault(group, []).append((X.reshape(-1, 3), np.repeat(n, 5, 0), np.repeat(W, 5, 0), T.reshape(-1, 3)[~few], U.reshape(-1, 2)))
    def edge(self, C, W, group, piece, edge, n, r, half=0, tuft=.74, short=(.0030, .0095), long=(.009, .024), up=.0016, where=None, **k):
        """n threads along an open edge, or along the part of it where(share of its length) allows"""
        g = C.g; e = g.eid(piece, edge); p = g.uv[e]; s = arclen(p); a = np.linspace(0, 1, 400); dens = np.cumsum(np.maximum(.10, 1 + 2.6 * noise3(np.c_[a * s[-1] / .021, a * 0 + r.uniform(0, 50), a * 0], 5))); a = np.interp((np.arange(n) + r.uniform(.05, .95, n)) / n * dens[-1], np.r_[0, dens], np.r_[0, a]); a = a if where is None else a[where(a)];          # in clumps, with bare stretches between them
        at = lambda f: np.stack([np.interp(a * s[-1], s, f[:, j]) for j in range(f.shape[1])], 1); inn = unit(np.c_[-np.gradient(p, axis=0)[:, 1], np.gradient(p, axis=0)[:, 0]]); P, I = at(p), unit(at(inn)); x1, n1, w1 = C.at(piece, P + I * .0006, C.x, C.n, W); x0, = C.at(piece, P + I * up, C.x); n1 = unit(n1); tu = r.random(len(a)) < tuft
        lg = np.where(tu, r.uniform(*short, len(a)), short[0] + (long[1] - short[0]) * r.random(len(a)) ** 1.7 + long[0] - short[0]); wd = np.where(tu, r.uniform(.0009, .0019, len(a)), r.uniform(.0008, .0012, len(a))); self.add(group, x0 + n1 * .0004, n1, unit(x1 - x0), w1, lg + up, wd, r, half, **k)
    def out(self, bag):
        for g, L in self.L.items(): o = np.cumsum([0] + [len(l[0]) for l in L]); t = np.concatenate([l[3] + k for l, k in zip(L, o)]); X, N, W, U = (np.concatenate([l[j] for l in L]) for j in (0, 1, 2, 4)); bag.add("frays", g, "cloth", X, N, W, t, U[t], "fray", "lining", liner="fray"); print("  frays %s: %d threads, %d faces" % (g, len(t) // 3, len(t)))
def frays(bag, fitted, J, K, r=None):
    """trouser hems walked to pieces, cuffs, hem and pockets of the jacket, the knee"""
    r = r or np.random.default_rng(77); F = Frays(); (JC, JW), (CC, CW) = J, K; bo = [p for p in bag.p if p["name"] in ("boot", "sole")]; o = np.cumsum([0] + [len(p["x"]) for p in bo]); co = np.concatenate([p["x"] for p in bo]); tr = np.concatenate([p["t"] + k for p, k in zip(bo, o)]); S = kit.BVH(co, tr); S.co, S.tris = co, tr
    for n in JC.g.names: F.edge(JC, JW, "Body", n, "hem", 66 if n[0] == "f" else 84, r, 0, up=.0022, solid=((S, .0010),))
    for s in ("l", "r"): F.edge(CC, CW, "Arms", "sleeve_" + s, "hem", 13, r, 1, tuft=.45, short=(.0030, .0070), long=(.007, .018), fall=.15, stand=.18); F.edge(CC, CW, "Body", "front_" + s, "hem", 6, r, 1, tuft=.5, short=(.0030, .0070), long=(.008, .020))
    F.edge(CC, CW, "Body", "back", "hem", 9, r, 1, tuft=.5, short=(.0030, .0070), long=(.008, .020))
    a, b, ru, rv, _ = D.RIP; k = r.uniform(-.80, .80, 9); q = np.c_[-(a + ru * k), b + np.where(np.arange(9) % 3 == 0, -.80, .62) * rv * (1 - np.abs(k) ** 3)]; x, n, w = JC.at("front_l", q, JC.x, JC.n, JW); dn, = JC.at("front_l", q - (0, .004), JC.x); n = unit(n); F.add("Body", x + n * .0002, n, unit(dn - x), w, r.uniform(.007, .020, 9), r.uniform(.0010, .0016, 9), r, 0, fall=.3, stand=.14)          # ends hanging out of the torn knee
    F.out(bag)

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
    _, cl, turn = H.prof(); cs = turn + np.array([-.0190, -.0105, -.0056, -.0018, .0022, .0070, .0190, .0438, .0533, .0573, .0628]); cs = np.clip(cs, .0004, cl[-1]); T, Cc = np.meshgrid(th, cs); x, n = H.cuff(np.mod(T.ravel(), 2 * np.pi), Cc.ravel()); i, j = np.meshgrid(np.arange(len(cs) - 1), np.arange(nu), indexing="ij"); a = (i * k + j).ravel(); t = np.concatenate([np.c_[a, a + 1, a + k + 1], np.c_[a, a + k + 1, a + k]]); w0 = np.mod(np.arange(len(cs) * k), k) % nu + (np.arange(len(cs) * k) // k) * nu; nn = tri_normals(np.stack([np.bincount(w0, x[:, c]) for c in range(3)], 1) / np.bincount(w0)[:, None], w0[t].astype(np.int32))[w0]; m = np.abs(Cc.ravel() - turn - .031) < .014; uv = np.c_[T.ravel() * .1, Cc.ravel()]
    if (nn[m] * n[m]).sum() < 0: t = t[:, [0, 2, 1]]; nn = -nn
    bag.add("cuff", "Head", "cloth", x, nn, np.repeat(W, len(x), 0), t, uv[t], "hat/cuff", "cuff", v_tv=np.c_[T.ravel(), Cc.ravel()])

FOLD = eval(os.environ.get("FOLD", "(.125, .265, .0150)")); LOW = float(os.environ.get("LOW", .16)); HEM = eval(os.environ.get("HEM", "(.15, .23)")); WAIST = eval(os.environ.get("WAIST", "(.00, .19)")); TOPF = float(os.environ.get("TOPF", .155)); CALM = float(os.environ.get("CALM", .03))          # metres over which the torso's weights are evened out, so cloth bends in curves instead of creasing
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
    g = JN.make(.0225, P); C = Coarse(g, "jeans", "jeans2")
    if FOLD: k = (C.x[:, 2] > FOLD[0]) & (C.x[:, 2] < FOLD[1]); finer(g, C, C.x[k], .012, FOLD[2]); C = None          # the folds above the boots need more corners than a straight leg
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
SIDE = dict(l="Left", r="Right"); LIES = eval(os.environ.get("LIES", "dict(hoodie=(.985, 1.075), jacket=(.985, 1.075))"))
def hoodie_mesh(P): C = Coarse(HD.make(.0235, P, .0112), "hoodie", "hoodie2"); C.ease(); return C
def hoodie_weights(C, BW, jeans, mv):
    W, tr = torso(C, BW, ("sle", "cuf")); W = simple(chest(C, spread(C, simple(hang(C, armfade(C, W, *FADE), HANG))))); W = rest_on(C, W, jeans, *LIES["hoodie"]); fit.report(mv, C.x, W, [jeans], "hoodie over jeans", tr); W = fit.refine(mv, C.x, C.t, W, [jeans], tr, it=3); W = calm(C, W, tr); fit.report(mv, C.x, W, [jeans], "  fitted", tr)
    # a knitted cuff sits tight on the wrist, so it follows the bones exactly as the skin under it does; the sleeve above eases into it
    g = C.g; cu = np.zeros(g.nw, bool)
    for n in ("cuff_l", "cuff_r"): i = np.unique(g.wid[g.pid == g.names.index(n)]); S_ = SIDE[n[-1]]; W[i] = BW(C.x[i], SLEEVE(S_) + [S_ + "Hand" + f + "1" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")]); cu[i] = True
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
    W, tr = torso(C, BW, ("sle",)); W = simple(chest(C, spread(C, simple(hang(C, armfade(C, W, *FADE), HANG))))); W = rest_on(C, chest(C, over(C, W, hoodie, H)), jeans, *LIES["jacket"]); fit.report(mv, C.x, W, [jeans, hoodie], "jacket over both", tr); W = fit.refine(mv, C.x, C.t, W, [jeans, hoodie], tr, it=3); W = calm(C, W, tr); fit.report(mv, C.x, W, [jeans, hoodie], "  fitted", tr)
    i = np.isin(hoodie[1], np.nonzero(cu)[0]).any(1); cuffs = (hoodie[0], hoodie[1][i], hoodie[2]); end = cKDTree(hoodie[0][cu]).query(C.x)[0] < .05; fit.report(mv, C.x, W, [cuffs], "sleeve ends over cuffs", end)
    d_, j_ = cKDTree(hoodie[0][cu]).query(C.x); am = .65 * ss((.050 - d_) / .032); W = W + (hoodie[2][np.nonzero(cu)[0][j_]] - W) * am[:, None]; A, _ = adjacency(C.t, C.g.nw); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; near = d_ < .075
    for _ in range(4): W[near] = (.5 * W + .5 * (L @ W))[near]
    fit.report(mv, C.x, W, [cuffs], "  following the cuff", end); return W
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
def visible(mv, G, solid=(), least=(.002,)):
    """for each of the sheets G (x, W, t): which faces could somebody see from their front, in any pose, from any side and from below as well"""
    k = np.arange(72); z = 1 - (2 * k + 1) / 72.; D_ = np.c_[np.sqrt(1 - z ** 2) * np.cos(2.39996 * k), np.sqrt(1 - z ** 2) * np.sin(2.39996 * k), z]; D_ = D_[z > -.80]; w3 = np.r_[np.eye(3) * .88 + .04, .5 * (1 - np.eye(3)) * .96 + .04 / 3, [[1 / 3] * 3]]; w3 /= w3.sum(1, keepdims=True)
    A = [(x, limit(W), t) for x, W, t in list(G) + list(solid)]; R = [mv.rest(x, W) for x, W, _ in A]; o = np.cumsum([0] + [len(x) for x, _, _ in A]); T = np.concatenate([t + i for (_, _, t), i in zip(A, o)]); m = sum(len(t) for _, _, t in G); seen = np.zeros(m, bool); lim = np.concatenate([np.full(len(t), least[min(k, len(least) - 1)]) for k, (_, _, t) in enumerate(G)])
    for q in range(len(mv.M)):
        X = np.concatenate([mv.go(r, W, q) for r, (_, W, _) in zip(R, A)]); b = kit.BVH(X, T); i = np.nonzero(~seen)[0]; c = X[T[i]]; n = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); P_ = np.einsum("sk,nkj->nsj", w3, c) + n[:, None] * 2e-4
        o = np.zeros(len(i))
        for d in D_:
            j = np.nonzero(n @ d > .03)[0]; f = b.rays(P_[j].reshape(-1, 3), np.tile(d, (len(j) * len(w3), 1)), 0, 3.)[0].reshape(len(j), -1); o[j] += (f < 0).mean(1) * (n[j] @ d)
        seen[i] = o * 4 / 72 > lim[i]          # share of the light that would reach it from all around
    return np.split(seen, np.cumsum([len(t) for _, _, t in G])[:-1])

def grown(t, m, n):
    """those faces and all that touch them"""
    v = np.zeros(n, bool); v[t[m].ravel()] = True; return v[t].any(1)

def hood_parts(bag, BW, mv, HC, HW, JC, JW, both=("l", "r")):
    """the hood lying on the jacket's collar, with its inside, and the collar. Of all these only the faces somebody could ever see stay in"""
    fr = [("hood_" + s, "front") for s in both]; ph = fr + [("hood_" + s, "neck") for s in both]; pc = [("collar", e) for e in ("neck", "fall", "end_l", "end_r")]
    Garment.dense = {k: .52 for k in fr}; g, _, _ = HO.build(.0185); Garment.dense = {}; gc = CO.build(.0135); gc.tri = gc.tri[:, [0, 2, 1]]
    C = Coarse(g, "hood", "hood", pin=ph); bend_finer(g, C, .0013, .0080); C = settled(g, "hood", "hood", ph); C.ease(3); K = Coarse(gc, "collar", "collar", pin=pc); bend_finer(gc, K, .0013, .0080); K = settled(gc, "collar", "collar", pc); K.ease()
    nk = np.unique(g.wid[np.concatenate([g.eid("hood_" + s, "neck") for s in both])]); ln_ = [resample(HC.x[HC.g.wid[HC.g.eid(n, "neck")]], 400) for n in ("front", "back")]; i_ = cKDTree(np.concatenate(ln_)).query(C.x[nk])[1]; f_, b_, _ = kit.BVH(HC.x, HC.t).closest(np.concatenate(ln_)[i_]); C.x[nk] = np.concatenate(ln_)[i_] - unit(np.einsum("nk,nkj->nj", b_, HC.n[HC.t[f_]])) * .0012 - (0, 0, .0020); C.n = tri_normals(C.x, C.t)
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
    kx = untangle(K.x + K.n * .0034, K.t, 6, tag="collar's outside"); kn = K.n; ku = K.x.copy(); tu = K.t[:, [0, 2, 1]]; e_ = np.unique(gc.wid[gc.eid("collar", "neck")]); jl = np.concatenate([resample(JC.x[JC.g.wid[JC.g.eid(n, "neck")]], 400) for n in ("front_l", "back", "front_r")]); jn = np.concatenate([resample(JC.n[JC.g.wid[JC.g.eid(n, "neck")]], 400) for n in ("front_l", "back", "front_r")]); i_ = cKDTree(jl).query(K.x[e_])[1]; ku[e_] = jl[i_]; kx[e_] = jl[i_] - unit(jn[i_]) * .0036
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
    for s in both: edge_band(bag, C, "jacket", "Body", "front_" + s, "cf", W, .0036, .085, 3, rim=False); edge_band(bag, C, "jacket", "Body", "front_" + s, "hem", W, .0036, .050, 2, rim=False); edge_band(bag, C, "jacket", "Arms", "sleeve_" + s, "hem", W, .0036, .060, 2)
    edge_band(bag, C, "jacket", "Body", "back", "hem", W, .0036, .050, 2)
    for n in ("front_l", "back", "front_r"): edge_band(bag, C, "jacket", "Body", n, "neck", W, .0036, .040, 1, rim=n == "back")          # under the collar, where one can look in from above
    # hoodie: only what can ever be seen
    C, W = fitted["hoodie"]
    g = C.g; keep = hoodie_keep; C.x = slim(C, JC, fitted["jeans"][0], both)
    # the end of the cuff that the jacket sleeve always hides is drawn in, so it can never touch the sleeve from inside
    for s in both: k = np.nonzero(g.pid == g.names.index("cuff_" + s))[0]; u, j = np.unique(g.wid[k], return_index=True); C.x[u] -= C.n[u] * (.0065 * ss((g.uv[k[j], 1] - .044) / .022))[:, None]
    HC, HW = C, W; over_ = hood_parts(bag, BW, mv, HC, HW, JC, JW); v = visible(mv, [(HC.x, HW, HC.t)], over_ + [(JC.x, JW, JC.t)])[0]; cen = g.uv[g.tri].mean(1); pn = np.array(g.names)[g.pid[g.tri[:, 0]]]; k = keep(pn, cen); m = k | (grown(HC.t, v, len(HC.x)) & np.isin(pn, ("front", "back"))); print("  hoodie: %d faces kept, %d of them because one can look in at the neck or the front" % (m.sum(), (m & ~k).sum()))
    cloth_part(bag, C, "hoodie", "Body", m, dict(sleeve_l="Arms", sleeve_r="Arms", cuff_l="Arms", cuff_r="Arms"), W)
    for n in ("rib_f", "rib_b"): edge_band(bag, C, "hoodie", "Body", n, "bottom", W, .0040, .030, 1, "lining_g")
    for s in both: edge_band(bag, C, "hoodie", "Arms", "cuff_" + s, "bottom", W, .0036, .030, 1, "lining_g")
    # jeans
    C, W = fitted["jeans"]; g = C.g; v_ = np.full(g.nw, -9.); np.maximum.at(v_, g.wid, g.uv[:, 1])
    # towards the waist they move with the hoodie lying on them, so the waistband can never push out through hoodie or jacket when he bends
    f, b, _ = kit.BVH(HC.x, HC.t).closest(C.x); W = W + (np.einsum("nk,nkb->nb", b, HW[HC.t[f]]) - W) * ss((v_ - WAIST[0]) / (WAIST[1] - WAIST[0]))[:, None]
    cloth_part(bag, C, "jeans", "Body", lambda n, c: c[:, 1] < np.where(np.char.startswith(n.astype(str), "back"), .30, TOPF), W=W)          # up to the waistband behind, for the same reason
    for n in g.names: edge_band(bag, C, "jeans", "Body", n, "hem", W, .0030, .030, 1, "lining_d")
    C_, W_ = C, W
    # trims
    J = Surf("jacket"); x, t, loc = PT.buttons(J, low=True); spots = PT.button_spots(J); k = len(x) // len(spots); gr = [p for _, _, p, _ in spots]; x = x.copy(); ring = .0075 * np.r_[[(0, 0)], np.stack([np.cos(np.arange(10) * .2 * np.pi), np.sin(np.arange(10) * .2 * np.pi)], 1)]
    for a, (c, n, p, uv) in enumerate(spots): h = ((JC.at(p, np.asarray(uv) + ring, JC.x)[0] - J.at(p, [uv])[0][0]) @ n).max(); x[a * k:(a + 1) * k] += n * np.clip(h - .0002, 0, .004); print("  button on %s lifted %.1f mm onto the light mesh" % (p, 1e3 * np.clip(h - .0002, 0, .004)))
    W = np.concatenate([np.repeat(JC.at(p, np.array([uv]), JW)[0], k, 0) for _, _, p, uv in PT.button_spots(J)]);
    for q, f in (("Body", lambda p: p[0] == "f"), ("Arms", lambda p: p[0] == "s")): m = np.array([f(gr[a // k]) for a in t[:, 0]]); bag.add("buttons", q, "cloth", x, tri_normals(x, t), W, t[m], loc[t[m]], "button", "button")
    x, t, uv = PT.drawstrings(Surf("hood"), Surf("hoodie2"), low=True); f = np.abs(x[:, :1]) < .19; H = kit.BVH(HC.x, HC.t); i, b, _ = H.closest(x); W = np.einsum("nk,nkb->nb", b, HW[HC.t[i]]); W = limit(smooth_w(W, t, len(x), 10)); bag.add("strings", "Body", "cloth", x, tri_normals(x, t), W, t, np.c_[np.where(uv[:, 0] > .30, uv[:, 0] - .2455, uv[:, 0]) if False else uv[:, 0], uv[:, 1] * .0170][t], "string", "string")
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
    for s, nm in ((1, "l"), (-1, "r")):
        # the right hand is the left one mirrored, down to its unwrap
        x, t, W, idx = posed.hand(s, P); H = {n[10:]: v for n, v in P.heads.items()}; S_ = "Left" if s > 0 else "Right"; a, b = H[S_ + "ForeArm"], H[S_ + "Hand"]; ax = (b - a) / np.linalg.norm(b - a); L = np.linalg.norm(b - a)
        part("hand_" + nm, "Arms", idx, np.load(HERE + "/cache/hand_hi.npz")["co"], x, t, lambda c: ((c - b) @ ax).max() > -.016 and c[:, 2].min() > .3, lambda c, a, q: 1.15, cuffed, mirror=s < 0, cull=False, tol=HAND)
    # eyes
    for i, s in enumerate((1, -1)):
        v, t, an, az = Fc.eye_ball(rings=18, segs=22); m = np.degrees(an[t]).min(1) < 88; t = t[m]; w = np.zeros((len(v), len(NAMES))); w[:, IX["Head"]] = 1; c = P.skin(v + Fc.EYE * (s, 1, 1), w); r = an / np.radians(95) * .0125; q = np.c_[r * np.cos(az), r * np.sin(az)]; bag.add("eye", "Head", "skin", c, tri_normals(c, t), w, t, q[t] * 1.6, "eye_" + "lr"[i], "eye", v_an=np.c_[an, az], seed=i)

if __name__ == "__main__":
    t0 = time.time(); PA = pose(); PT_ = t_pose(); man = Mannequin(boots=0); bag = Bag(); mv = fit.Moves(PA, PT_); fitted = cloth(bag, PA, man, mv); print("cloth %d tris %.1fs" % (bag.tris(), time.time() - t0), flush=True); skin(bag, PA, man, fitted); print("total %d tris %.1fs" % (bag.tris(), time.time() - t0), flush=True)
    LIN = dict(lining=(.62, .090), lining_g=(.50, .032), lining_d=(.25, .032), fray=FRAY, button=None, string=None, lace=None)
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
    G = dict(parts=bag.p, atlas=atl, heads={n: PT_.heads[n] for n in PT_.names}, tails={n: PT_.tails[n] for n in PT_.names}, names=PT_.names, parents=[b[1] for b in BONES]); import mouth; mouth.add_shapes(G)
    pickle.dump(G, open(HERE + "/cache/game.tmp" + os.environ.get("OUT", ""), "wb")); os.replace(HERE + "/cache/game.tmp" + os.environ.get("OUT", ""), HERE + "/cache/game%s.pkl" % os.environ.get("OUT", ""))
    c = {}; [c.__setitem__(p["name"], c.get(p["name"], 0) + len(p["t"])) for p in bag.p]; print("  " + ", ".join("%s %d" % q for q in c.items()))
    for g in ("Body", "Arms", "Head"): print("  %s: %d tris" % (g, sum(len(p["t"]) for p in bag.p if p["group"] == g)))
    print("done %.1fs" % (time.time() - t0))
