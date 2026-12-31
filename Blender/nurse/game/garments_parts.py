"""Second half of garments.py: bone weights, what of the clothes can be seen at all, inner sides and rims, texture layout, bake, measurements. Started by garments.py."""
import os, sys, time, pickle, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; sys.path[:0] = [HERE, ROOT, ROOT + "/kit"]
import cv2
from garments import *
import poses, wrist, shoes, cloth_tex as CT
cv2.setNumThreads(3); IC = {b: i for i, b in enumerate(NAMES)}
FADE, HANG, PIT, CALM = (.03, .14), .08, .12, .03          # metres, see the Drifter's game.py
PULL = dict(top=(.000, .055, .50), cardigan=(-.006, .050, .60))
REST = eval(os.environ.get("REST", "(.97, 1.09, .025)"))          # top and cardigan follow the trousers fully below the first height, not at all above the second; metres over which that is evened out
MOVES = ["idle", "walk", "walk3", "run", "run3", "crouch", "swing", "swing3", "sneak", "stand", "carry", "reach"]
THICK = dict(top=.0011, trousers=.0011, cardigan=.0026)
class Moves:
    """bone matrices from the T-pose to the A-pose (first) and to each moment"""
    def __init__(self, PA, PT, use=MOVES):
        G = skeleton(PT); self.M0 = np.stack([PA.A[b] @ np.linalg.inv(PT.A[b]) for b in range(len(NAMES))]); self.t0 = np.stack([PA.t[b] - self.M0[b] @ PT.t[b] for b in range(len(NAMES))]); self.names = use; self.M, self.t = [], []
        for p in use: n, h, R, Q = poses.joints(G, p); self.M.append(np.array([R[q] for q in n])); self.t.append(np.array([Q[q] - R[q] @ h[q] for q in n]))
        self.M, self.t = np.array(self.M), np.array(self.t)
    def rest(self, x, W): A = np.einsum("vb,bij->vij", W, self.M0); return np.linalg.solve(A, (x - W @ self.t0)[..., None])[..., 0]
    def go(self, xT, W, k): return np.einsum("vij,vj->vi", np.einsum("vb,bij->vij", W, self.M[k]), xT) + W @ self.t[k]
class Cloth:
    def __init__(self, d): self.__dict__.update(d); self.L = None; self.fp = self.pid[self.tri[:, 0]]; self.pn = np.array(self.names); self.e = np.linalg.norm(self.x[self.t[:, 0]] - self.x[self.t[:, 1]], axis=1).mean()
    def ids(self, *start): return np.unique(self.wid[np.isin(self.pid, [i for i, n in enumerate(self.names) if n.startswith(start)])])
    def mask(self, *start): m = np.zeros(self.nw, bool); m[self.ids(*start)] = True; return m
    def lap(self):
        if self.L is None: A = adjacency(self.t, self.nw); self.L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        return self.L
    def smooth(self, W, it, sel=None):
        for _ in range(it): V = .5 * W + .5 * (self.lap() @ W); W = V if sel is None else np.where(sel[:, None], V, W)
        return W
    def steps(self, reach): return int(round(2 * (reach / self.e) ** 2))
    def at(self, piece, q, *f):
        i = np.nonzero(self.fp == self.names.index(piece))[0]; t, b, _ = kit.BVH(np.c_[self.uv, np.zeros(len(self.uv))], self.tri[i]).closest(np.c_[q, np.zeros(len(q))]); return [np.einsum("nk,nkj->nj", b, a[self.t[i[t]]]) for a in f]
norm = lambda W: W / np.maximum(W.sum(1, keepdims=True), 1e-9)
ARMS = ("sleeve", "cuff")
# ---------------------------------------------------------------- weights
def torso(C, BW):
    W = np.zeros((C.nw, len(NAMES))); cnt = np.zeros(C.nw)
    for n in C.names: i = C.ids(n); W[i] += BW(C.x[i], SLEEVE(SIDE[n[-1]]) + ["Spine2"] if n.startswith(ARMS) else [b for b in TORSO if b not in ("Neck", "LeftUpLeg", "RightUpLeg")]); cnt[i] += 1
    return norm(C.smooth(W / cnt[:, None], 7))
def seam_of(C): return np.nonzero(C.mask(*ARMS) & C.mask(*[n for n in C.names if not n.startswith(ARMS)]))[0]
def armfade(C, W, near, far):
    """on front and back the pull of the arm fades out with the distance from the sleeve seam"""
    seam = seam_of(C); body = np.nonzero(~C.mask(*ARMS))[0]; k = ss((far - cKDTree(C.x[seam]).query(C.x[body])[0]) / (far - near)); W = W.copy(); a = np.ix_(body, [IX[s + b] for s in ("Left", "Right") for b in ("Arm", "ForeArm", "Hand")]); q = np.ix_(body, [IX[b] for b in ("Spine2", "Hips", "Spine", "Spine1", "LeftShoulder", "RightShoulder")]); lost = (W[a] * (1 - k[:, None])).sum(1, keepdims=True); W[a] *= k[:, None]; T = W[q]; t = T.sum(1, keepdims=True); W[q] += np.where(t > 1e-6, T / np.maximum(t, 1e-9), np.eye(6)[0]) * lost; return W
def hang(C, W, reach):
    """how much it follows hips, spine and chest changes slowly over the whole length, so bending squeezes all of it a little instead of folding one band. What the arms do is left alone"""
    arm = np.array([any(k in b for k in ("Arm", "Hand")) for b in NAMES]); a = W[:, arm].sum(1, keepdims=True); T = W[:, ~arm]; ok = T.sum(1) > .02; T = np.where(ok[:, None], norm(T), 0); m = ok.astype(float)[:, None]; V, q = T * m, m.copy(); L = C.lap()
    for _ in range(C.steps(reach)): V, q = .5 * V + .5 * (L @ V), .5 * q + .5 * (L @ q)
    o = W.copy(); o[:, ~arm] = np.where(ok[:, None], norm(V), T) * (1 - a); return norm(o)
def simple(W):
    """says the same with as few bones as possible, so that the limit of four never has to drop one that counts"""
    W = W.copy(); c = [IX[b] for b in ("Hips", "Spine", "Spine1", "Spine2")]; H, S2 = c[0], c[3]; W[:, S2] += W[:, IX["Neck"]]; W[:, IX["Neck"]] = 0
    for a, b, to in (("LeftUpLeg", "RightUpLeg", H), ("LeftShoulder", "RightShoulder", S2), ("LeftArm", "RightArm", S2)): m = np.minimum(W[:, IX[a]], W[:, IX[b]]); W[:, IX[a]] -= m; W[:, IX[b]] -= m; W[:, to] += 2 * m
    c = np.array(c); T = W[:, c].sum(1); s = (W[:, c] @ np.arange(4.)) / np.maximum(T, 1e-9); f = np.minimum(np.floor(s).astype(int), 2); u = s - f; i = np.arange(len(W)); W[:, c] = 0; W[i, c[f]] = (1 - u) * T; W[i, c[f + 1]] += u * T; return norm(W)
def spread(C, W, near=.13, far=.27):
    """under the arm its pull changes slowly over sleeve and side"""
    seam = seam_of(C); x = C.x[seam]; pits = np.array([x[x[:, 0] * s > 0][np.argmin(x[x[:, 0] * s > 0][:, 2])] for s in (1, -1)]); return W + (C.smooth(W, C.steps(PIT)) - W) * ss((far - cKDTree(pits).query(C.x)[0]) / (far - near))[:, None]
def chest(C, W):
    """the front stays on the ribs when an arm goes up"""
    near, far, keep = PULL[C.name]; seam = seam_of(C); body = np.nonzero(C.mask("front") & ~C.mask(*ARMS))[0]; k = ss((far - cKDTree(C.x[seam]).query(C.x[body])[0]) / (far - near)); W = W.copy(); u = IX["Spine2"]
    for s in ("Left", "Right"):
        for b, q in (("Arm", k), ("ForeArm", k), ("Hand", k), ("Shoulder", keep + (1 - keep) * k)): j = IX[s + b]; lost = W[body, j] * (1 - q); W[body, j] -= lost; W[body, u] += lost
    m = np.zeros(C.nw, bool); m[body] = True; return norm(C.smooth(W, 6, m))
def take(C, W, x, t, Wu, k):
    """the share k (0..1 per point) of the weights comes from the nearest place of the layer (x, t, Wu)"""
    f, b, _ = kit.BVH(x, t).closest(C.x); V = np.einsum("nk,nkb->nb", b, Wu[t[f]]); return W + (V - W) * k[:, None]
def rest_on(C, W, J, WJ):
    """the hems hang over hips and thighs: down there top and cardigan go where the trousers beneath them go, else a lifted knee comes through. Evened out along the cloth, so it bends in one large curve"""
    z = C.x[:, 2]; f, b, d = kit.BVH(J.x, J.t).closest(C.x); V = np.einsum("nk,nkb->nb", b, WJ[J.t[f]]); body = ~C.mask(*ARMS); V = np.where(body[:, None], V, W); a = ss((REST[1] - z) / (REST[1] - REST[0])) * body; return norm(C.smooth(W + (V - W) * a[:, None], C.steps(REST[2]), body))
def upper(C, BW): return simple(chest(C, spread(C, simple(hang(C, armfade(C, torso(C, BW), *FADE), HANG)))))
def trouser_weights(C, P, shoe):
    """Drawn, not copied: the fly and the seat seam stay with the hips and take an equal, small share of both thighs; the bend at the groin is 12 cm wide in front, 17 cm behind; the knee bends over 16 cm. Taken over from the Drifter, 34 mm higher"""
    x = C.x; y, z = x[:, 1], x[:, 2]; ax = np.abs(x[:, 0]); H = {k.replace("mixamorig:", ""): np.array(v) for k, v in P.heads.items()}; W = np.zeros((C.nw, len(NAMES))); L = (np.zeros(C.nw)); cnt = np.zeros(C.nw); up = H["LeftUpLeg"][2] - .966
    for n in C.names: i = C.ids(n); L[i] += n.endswith("_l"); cnt[i] += 1
    L = L / cnt; seam = np.nonzero((L > .01) & (L < .99))[0]; dc = cKDTree(x[seam]).query(x)[0]; low = seam[z[seam] < z[seam].min() + .07]; dl = cKDTree(x[low]).query(x)[0]; other = .5 * (1 - ss(dc / .085)); left = np.where(L > .5, 1 - other, other); left[seam] = .5
    fr = ss((.045 - y) / .11); out = ss((ax - .125) / .05); zc = fr * (.862 + .42 * ax) + (1 - fr) * (.880 + .26 * ax); hw = fr * .060 + (1 - fr) * .085; zc = zc + (.930 - zc) * out + up; hw = hw + (.080 - hw) * out; th = ss((zc + hw - z) / (2 * hw)); th *= .40 + .60 * ss(dl / .105)
    for s, sh in (("Left", left), ("Right", 1 - left)): k = H[s + "Leg"]; back = ss((y - k[1]) / .05); kn = ss((k[2] + .080 - .010 * back - z) / .160); W[:, IX[s + "UpLeg"]] = th * sh * (1 - kn); W[:, IX[s + "Leg"]] = th * sh * kn
    W[:, IX["Hips"]] = 1 - W.sum(1); W = norm(C.smooth(W, 3))
    sx, st, sW = shoe; f, b, d = kit.BVH(sx, st).closest(x); V = np.einsum("nk,nkb->nb", b, sW[st[f]]); V[:, [IX["LeftFoot"]]] += V[:, [IX["LeftToeBase"]]]; V[:, [IX["RightFoot"]]] += V[:, [IX["RightToeBase"]]]; V[:, [IX["LeftToeBase"], IX["RightToeBase"]]] = 0
    low = np.unique(np.concatenate([C.wid[C.edges[(n, "hem")]] for n in C.names])); a = ss((.215 - z) / .105) * ss((.075 - d) / .03); W = W + (V - W) * a[:, None]; W = np.where((z < .30)[:, None], C.smooth(W, 4), W); return norm(W)
def weights(D, P):
    man = Mannequin(boots=0); BW = BodyWeights(man, P); T, J, K = D["top"], D["trousers"], D["cardigan"]; q = [shoes.collider(s) for s in (1, -1)]; shoe = (np.concatenate([q[0][0], q[1][0]]), np.concatenate([q[0][1], q[1][1] + len(q[0][0])]).astype(np.int32), np.concatenate([q[0][2], q[1][2]])); WJ = trouser_weights(J, P, shoe)
    WT = rest_on(T, upper(T, BW), J, WJ); WT = norm(T.smooth(WT, T.steps(CALM), ~T.mask(*ARMS))); arm = K.mask(*ARMS); tt = T.t[~np.isin(T.fp, [i for i, n in enumerate(T.names) if n.startswith(ARMS)])]; d = kit.BVH(T.x, tt).closest(K.x)[2]
    WK = take(K, upper(K, BW), T.x, tt, WT, ss((.085 - d) / .03) * ~arm); WK = rest_on(K, norm(K.smooth(WK, 3)), J, WJ); WK = norm(K.smooth(WK, K.steps(CALM), ~arm)); cu = K.mask("cuff")
    for s in "lr": i = K.ids("cuff_" + s); WK[i] = wrist.cuff_weights(K.x[i], SIDE[s])
    WK = norm(K.smooth(WK, 4, (cKDTree(K.x[cu]).query(K.x)[0] < .07) & ~cu)); WJ = norm(take(J, WJ, T.x, T.t, WT, ss((J.x[:, 2] - WAIST[0]) / (WAIST[1] - WAIST[0])))); return dict(top=limit(WT), trousers=limit(WJ), cardigan=limit(WK)), shoe, man
WAIST = eval(os.environ.get("WAIST", "(.98, 1.08)"))          # from the first height to the second the trousers go over to the weights of the top that lies on them
# ---------------------------------------------------------------- what can be seen
def grown(t, m, n, times=1):
    for _ in range(times): v = np.zeros(n, bool); v[t[m].ravel()] = True; m = v[t].any(1)
    return m
def tidy(t, m, least=14):
    """crumbs of a few faces that hang together with nothing else are not worth their triangles"""
    from scipy.sparse.csgraph import connected_components
    i = np.nonzero(m)[0]; n = t.max() + 1; e = np.concatenate([t[i][:, [0, 1]], t[i][:, [1, 2]]]); l = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1][t[i][:, 0]]; o = m.copy(); o[i[np.bincount(l)[l] < least]] = False; return o
def visible(mv, G, solid, least, nd=60, cover=(), covered=()):
    """for each of the sheets G (x, W, t): the faces somebody could see from their front, in any pose, from any side and from below as well. solid: what else stands in the way.
    cover: numbers of solids; where a face of one of the sheets `covered` has come out through one of them it does not count as seen: there the weights are to blame, not an opening"""
    k = np.arange(nd); z = 1 - (2 * k + 1) / nd; D_ = np.c_[np.sqrt(1 - z ** 2) * np.cos(2.39996 * k), np.sqrt(1 - z ** 2) * np.sin(2.39996 * k), z]; D_ = D_[z > -.80]; w3 = np.r_[np.eye(3) * .85 + .05, [[1 / 3] * 3]]; A = list(G) + list(solid); R = [mv.rest(x, W) for x, W, _ in A]; o = np.cumsum([0] + [len(x) for x, _, _ in A]); T = np.concatenate([t + i for (_, _, t), i in zip(A, o)]).astype(np.int32); m = sum(len(t) for _, _, t in G); seen = np.zeros(m, bool); lim = np.concatenate([np.full(len(t), l) for l, (_, _, t) in zip(least, G)]); cs = np.concatenate([np.full(len(t), i in covered) for i, (_, _, t) in enumerate(G)])
    for q in range(len(mv.M)):
        X = np.concatenate([mv.go(r, W, q) for r, (_, W, _) in zip(R, A)]); b = kit.BVH(X, T); i = np.nonzero(~seen)[0]; c = X[T[i]]; n = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); Q = np.einsum("sk,nkj->nsj", w3, c) + n[:, None] * 2e-4; o_ = np.zeros(len(i)); free = np.ones(Q.shape[:2], bool)
        for h in cover:
            a = np.nonzero(cs[i])[0]
            if not len(a): break
            xc, tc = X[o[len(G) + h]:o[len(G) + h + 1]], A[len(G) + h][2]; p = Q[a].reshape(-1, 3); f_, b_, d_ = kit.BVH(xc, tc).closest(p); m_ = unit(np.einsum("nk,nkj->nj", b_, kit.vertex_normals(xc, tc)[tc[f_]])); free[a] &= ~((((p - np.einsum("nk,nkj->nj", b_, xc[tc[f_]])) * m_).sum(1) > .70 * d_) & (d_ < .060)).reshape(len(a), -1)
        for d in D_: j = np.nonzero(n @ d > .03)[0]; f = b.rays(Q[j].reshape(-1, 3), np.tile(d, (len(j) * len(w3), 1)), 0, 3.)[0].reshape(len(j), -1); o_[j] += ((f < 0) & free[j]).mean(1) * (n[j] @ d)
        seen[i] = o_ * 4 / nd > lim[i]
    return np.split(seen, np.cumsum([len(t) for _, _, t in G])[:-1])
def holes(mv, S, step=.006):
    """looks at her from 60 sides in every pose. A ray whose first face shows its back (which the game does not draw) and that meets no face from the front within 2 cm behind it looks into a hole. Gives cm2 per pose and where. S: sheets (x, W, t, name)"""
    R = [mv.rest(x, W) for x, W, _, _ in S]; o = np.cumsum([0] + [len(s[0]) for s in S]); T = np.concatenate([s[2] + a for s, a in zip(S, o)]).astype(np.int32); nm = np.repeat(np.arange(len(S)), [len(s[2]) for s in S]); out = {}
    for q, pn in enumerate(mv.names):
        X = np.concatenate([mv.go(r, s[1], q) for r, s in zip(R, S)]); b = kit.BVH(X, T); N = unit(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])); c = (X.min(0) + X.max(0)) / 2; r_ = np.linalg.norm(np.ptp(X, 0)) / 2; g = np.arange(-r_, r_, step); P_ = []
        for e in (.05, .5, -.4, -.8):
            for a in np.arange(14) * 2 * np.pi / 14 + e: d = np.array([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)]); u = np.array([np.cos(a), np.sin(a), 0]); v = np.cross(u, d); U, V = np.meshgrid(g, g); O = c + U.reshape(-1, 1) * u + V.reshape(-1, 1) * v - 3 * d; D_ = np.repeat(d[None], len(O), 0); f, _, s = b.rays(O, D_, 0, 6.); h = (f >= 0) & ((N[np.maximum(f, 0)] @ d) > .05); O, s, D_, f = O[h] + d * (s[h, None] + 1e-5), s[h], D_[h], f[h]; f2, _, s2 = b.rays(O, D_, 0, .02); bad = (f2 < 0) | ((N[np.maximum(f2, 0)] @ d) > 0); P_.append(np.c_[O[bad], f[bad]])
        P_ = np.concatenate(P_); out[pn] = (len(P_) * step ** 2 * 1e4 / 56, P_, nm)
    return out
def through(mv, A, B, out=.0002):
    """which faces of the sheet A = (x, W, t) come out through the outside of the sheet B in one of the moments: straight above it, not beside one of its open edges"""
    (x, W, t), (y, V, u) = A, B; a, b = mv.rest(x, W), mv.rest(y, V); w3 = np.r_[np.eye(3), .5 * (1 - np.eye(3)), [[1 / 3] * 3]]; bad = np.zeros(len(t), bool)
    for q in range(len(mv.M)): Y = mv.go(b, V, q); p = np.einsum("sk,nkj->nsj", w3, mv.go(a, W, q)[t]).reshape(-1, 3); f, c, d = kit.BVH(Y, u).closest(p); m = unit(np.einsum("nk,nkj->nj", c, kit.vertex_normals(Y, u)[u[f]])); r = ((p - np.einsum("nk,nkj->nj", c, Y[u[f]])) * m).sum(1); bad |= ((r > out) & (r > .70 * d) & (d < .060)).reshape(len(t), -1).any(1)
    return bad
# ---------------------------------------------------------------- parts
class Bag:
    def __init__(self, PA, PT): self.p = []; self.PA, self.PT = PA, PT
    def add(self, name, group, x, n, W, t, uv, isl, **kw):
        """uv: per corner, metres on the pattern; isl: island of each triangle"""
        if not len(t): return
        u, inv = np.unique(t, return_inverse=True); W = limit(W[u]); x = x[u].astype(float); n = unit(n[u]); xt, nt = to_t(x, n, W, self.PA, self.PT); self.p.append(dict(name=name, group=group, mat="cloth", x=x, n=n, W=W, t=inv.reshape(-1, 3).astype(np.int32), uv=np.asarray(uv, float), isl=np.asarray(isl), xt=xt, nt=nt, **kw))
def inner(C, th, pin):
    """the inside: the same points, a cloth's thickness further in. pin: at open edges of thin cloth both sides meet"""
    d = np.full(C.nw, th)
    if pin: e = np.unique(np.concatenate([C.wid[C.edges[k]] for k in OPEN[C.name]])); d[e] = 0
    x = C.x - C.n * d[:, None]; ti = C.t[:, [0, 2, 1]]; fn = unit(np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]])); vi, fi = C.t.ravel(), np.repeat(np.arange(len(C.t)), 3); free = d > 0
    for _ in range(40):          # in a tight fold straight back is not inside: every point moves until it lies behind all the faces around it
        out = np.maximum(((x[vi] - C.x[C.t[fi, 0]]) * fn[fi]).sum(1) + .0004, 0) * free[vi]; c = np.bincount(vi, out > 0, C.nw); x += np.stack([np.bincount(vi, -out * fn[fi, k], C.nw) for k in range(3)], 1) / np.maximum(c, 1)[:, None]
        if out.max() < 5e-5: break
    return x, ti
def rim(bag, C, W, xi, edges):
    """closes the thickness of the knit along its open edges with one row of faces"""
    for p, e in edges:
        i = C.edges[(p, e)]; w = C.wid[i]; q = C.uv[i]; tg = unit(np.gradient(q, axis=0)); inn = np.c_[-tg[:, 1], tg[:, 0]]; x, n = C.x[w], C.n[w]; T = unit(np.gradient(x, axis=0)); o = unit(np.cross(T, n)); o *= np.sign((o * (x - C.at(p, q + inn * .004, C.x)[0])).sum()); m = len(i); k = np.arange(m - 1); X = np.r_[x, xi[w]]; N = np.r_[unit(o + .5 * n), unit(o - .5 * n)]; U = np.r_[q, q + inn * .0030]; t = np.r_[np.c_[k, k + m, k + m + 1], np.c_[k, k + m + 1, k + 1]]
        if (np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]) * N[t[:, 0]]).sum() < 0: t = t[:, [0, 2, 1]]
        bag.add("cardigan.rim", "Arms" if p.startswith(ARMS) else "Body", X, N, np.r_[W[w], W[w]], t, U[t], ["cardigan/" + p] * len(t))
PROF = [(0, .0016), (.0062, .0016), (.0074, .0028), (.0090, .0031), (.0101, .0022), (.0103, .0008), (.0098, 0)]          # the horn buttons of cloth_tex.buttons(): radius, height
def button_shape(prof, k):
    """points, faces and pattern places (the profile unrolled, so the rounded edge gets texels too)"""
    r, h = np.array(prof).T; s = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(h)))]; a = np.arange(k) * 2 * np.pi / k; V = [[0, 0, h[0]]] + [[r[j] * np.cos(b), r[j] * np.sin(b), h[j]] for j in range(1, len(r)) for b in a]; U = [[0, 0]] + [[s[j] * np.cos(b), s[j] * np.sin(b)] for j in range(1, len(r)) for b in a]; F = [(0, 1 + b, 1 + (b + 1) % k) for b in range(k)]
    for j in range(len(r) - 2): F += [f for b in range(k) for f in ((1 + j * k + b, 1 + (j + 1) * k + b, 1 + (j + 1) * k + (b + 1) % k), (1 + j * k + b, 1 + (j + 1) * k + (b + 1) % k, 1 + j * k + (b + 1) % k))]
    return np.array(V, float), np.array(F, np.int32), np.array(U, float)
def buttons(bag, C, W, S):
    q = np.load(ROOT + "/cache/final/cardigan_buttons.npz"); m = len(q["co"]) // 5; T = np.linspace(0, 2 * np.pi, 25)[:-1]; full = np.array([(r * np.cos(a), r * np.sin(a), h) for r, h in PROF for a in T]); V, F, U = button_shape([PROF[0], PROF[1], (.0082, .0031), PROF[4], PROF[6]], 14); X, w = [], []
    for j, u in enumerate(CT.BUTTONS):
        y = q["co"][j * m:j * m + len(full)].astype(float); c0, c1 = full.mean(0), y.mean(0); A, _, B = np.linalg.svd((full - c0).T @ (y - c1)); R = (A @ np.diag([1, 1, np.sign(np.linalg.det(A @ B))]) @ B).T; p = np.array([[u, .015]]); d = C.at("band", p, C.x)[0] - S.at("band", p)[0]; X.append((V - c0) @ R.T + c1 + d); w.append(np.repeat(C.at("band", p, W)[0], len(V), 0)); assert np.abs((full - c0) @ R.T + c1 - y).max() < 2e-4
    X, w = np.concatenate(X), np.concatenate(w); t = np.concatenate([F + j * len(V) for j in range(5)]); bag.add("buttons", "Body", X, tri_normals(X, t), w, t, np.tile(U, (5, 1))[t], ["buttons/button"] * len(t))
def stand_ins(man, P, shoe):
    """rough shoes, hands and neck from the bare body and the shoe's collider, for tests while the other builders' parts are not there yet. Never part of the game mesh"""
    x, t = man.at(P), man.t; W = limit(man.W); zf = x[t].mean(1); H = P.heads; o = []; hand = np.zeros(len(t), bool)
    for s in ("Left", "Right"): hand |= (wrist.along(zf, s) > -.10) & (np.sign(zf[:, 0]) == (1 if s == "Left" else -1)) & (zf[:, 2] > .8) & (np.abs(zf[:, 0]) > .35)
    head = (zf[:, 2] > 1.33 + 1.6 * np.abs(zf[:, 0])) & (np.abs(zf[:, 0]) < .13) | (zf[:, 2] > 1.56); o = [("shoe", "Body", shoe[0], shoe[1], limit(shoe[2])), ("hand_l", "Arms", x, t[hand], W), ("head", "Head", x, t[head], W)]; return o
def room(T, K, gap=.005):
    """chest and shoulders: the top keeps this distance below the cardigan, except along the cardigan's open edges. It was cut anew with a higher V after the cardigan had been laid over it, and lay on it from inside"""
    f, b, d = kit.BVH(K.x, K.t).closest(T.x); q = np.einsum("nk,nkj->nj", b, K.x[K.t[f]]); m = unit(np.einsum("nk,nkj->nj", b, kit.vertex_normals(K.x, K.t)[K.t[f]])); r = ((T.x - q) * m).sum(1); side = np.linalg.norm(T.x - q - r[:, None] * m, axis=1)
    e, n = np.unique(np.sort(np.concatenate([K.t[:, [0, 1]], K.t[:, [1, 2]], K.t[:, [2, 0]]]), 1), axis=0, return_counts=True); rim_ = K.x[e[n == 1]].mean(1); far = np.linalg.norm(T.x[:, None] - rim_[None], axis=2).min(1)
    w = np.clip(gap + r, 0, .009) * (side < .002) * (d < .02) * ss((far - .004) / .012) * ss((T.x[:, 2] - 1.28) / .04); T.x = T.x - m * w[:, None]; print("  top given room under the cardigan: %d of %d points, at most %.1f mm" % ((w > 1e-4).sum(), len(w), 1e3 * w.max()), flush=True)

def parts():
    PA, PT = a_pose(), t_pose(); D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; room(D["top"], D["cardigan"]); W, shoe, man = weights(D, PA); T, J, K = D["top"], D["trousers"], D["cardigan"]; mv = Moves(PA, PT); extra = stand_ins(man, PA, shoe); bx = man.at(PA); solid = [(bx - kit.vertex_normals(bx, man.t) * .004, limit(man.W), man.t), (shoe[0], limit(shoe[2]), shoe[1])]; t0 = time.time()          # the bare body fills the clothes here: what lies behind it nobody can look at
    xi, ti = {}, {}
    for n, C in D.items(): xi[n], ti[n] = inner(C, THICK[n], n != "cardigan")
    seen_ = CACHE + "/garments_seen.pkl"; quick = os.environ.get("QUICK") and os.path.exists(seen_)
    if quick: v = pickle.load(open(seen_, "rb"))
    else: v = visible(mv, [(T.x, W["top"], T.t), (xi["top"], W["top"], ti["top"]), (J.x, W["trousers"], J.t), (xi["trousers"], W["trousers"], ti["trousers"]), (xi["cardigan"], W["cardigan"], ti["cardigan"])], [(K.x, W["cardigan"], K.t)] + solid, (.0015, .015, .0015, .012, .012), cover=(0,), covered=(0, 1)); pickle.dump(v, open(seen_, "wb"))
    print("  seen: " + ", ".join("%s %d of %d" % (n, a.sum(), len(a)) for n, a in zip(("top", "its inside", "trousers", "their inside", "cardigan's inside"), v)) + "  %.0fs" % (time.time() - t0), flush=True)
    sl = np.isin(T.fp, [i for i, n in enumerate(T.names) if n.startswith(ARMS)]); poke = through(mv, (T.x, W["top"], T.t), (K.x, W["cardigan"], K.t))          # the margin leaves out what would come through the cardigan
    keep = dict(top=(v[0] | grown(T.t, v[0], T.nw, 2) & ~poke) & ~sl, topi=grown(ti["top"], v[1], T.nw) & ~sl, trousers=grown(J.t, v[2], J.nw, 2), trousersi=grown(ti["trousers"], v[3], J.nw), cardigani=grown(ti["cardigan"], v[4], K.nw))
    for k, C in dict(top=T, topi=T, trousers=J, trousersi=J, cardigani=K).items(): keep[k] = tidy(C.t, keep[k])
    bag = Bag(PA, PT); nm = lambda C: np.array(["%s/%s%s" % (C.name, C.names[i], "#low" if C is T and C.names[i] == "back" and v_ < .30 else "") for i, v_ in zip(C.fp, C.uv[C.tri][:, :, 1].mean(1))])
    for C in (T, J, K):
        w = W[C.name]; k = keep.get(C.name, np.ones(len(C.t), bool)); ki = keep[C.name + "i"]; arm = np.isin(C.fp, [i for i, n in enumerate(C.names) if n.startswith(ARMS)])
        for g, m in (("Body", ~arm), ("Arms", arm)):
            if g == "Arms" and C is T: continue
            bag.add(C.name, g, C.x, C.n, w, C.t[k & m], C.uv[C.tri[k & m]], nm(C)[k & m]); bag.add(C.name + ".in", g, xi[C.name], -C.n, w, ti[C.name][ki & m], C.uv[C.tri[ki & m]][:, [0, 2, 1]], nm(C)[ki & m])
        if C is T: print("  top's sleeves seen, left out all the same: %d outside, %d inside; %d faces of the margin would poke" % ((v[0] & sl).sum(), (v[1] & sl).sum(), (grown(T.t, v[0], T.nw, 2) & poke & ~v[0] & ~sl).sum()))
    rim(bag, K, W["cardigan"], xi["cardigan"], OPEN["cardigan"]); buttons(bag, K, W["cardigan"], Sculpt("cardigan")); atlas(bag)
    pickle.dump(bag.p, open(CACHE + "/garments.pkl", "wb")); ex = []
    for n, g, x, t, w in extra: u, i = np.unique(t, return_inverse=True); y = x[u].astype(float); t_ = i.reshape(-1, 3).astype(np.int32); m = tri_normals(y, t_); a, b = to_t(y, m, w[u], PA, PT); ex.append(dict(name=n, group=g, mat="skin", x=y, n=m, W=w[u], t=t_, auv=np.full((len(t_), 3, 2), .5) + np.array([[0, 0], [1e-4, 0], [0, 1e-4]]), xt=a, nt=b))
    pickle.dump(ex, open(CACHE + "/garments_standin.pkl", "wb")); tot = {}
    for p in bag.p: tot[(p["name"], p["group"])] = tot.get((p["name"], p["group"]), 0) + len(p["t"])
    print("  triangles: " + ", ".join("%s %s %d" % (*k, v) for k, v in tot.items()) + "  all %d" % sum(tot.values())); subprocess.run([sys.executable, HERE + "/assemble.py", *[w for w in ("head", "hands", "garments", "hard") if w == "garments" or os.path.exists(CACHE + "/%s.pkl" % w)], *([] if os.path.exists(CACHE + "/hard.pkl") else ["garments_standin"]), "--out=" + CACHE + "/game_garments.pkl"])
# ---------------------------------------------------------------- texture layout: own rectangle (0, .24, 1, 1) of Cloth
REPACK = float(os.environ.get("REPACK", 0)); SHARP = {"top/front": 1.12, "buttons/button": 2.6}          # texels per metre compared with the rest
def stamp(tris, scale, rot, pad):
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][rot]; q = tris @ np.array([[c, s], [-s, c]]) * scale; lo = q.reshape(-1, 2).min(0) - pad; q = q - lo; w, h = np.ceil(q.reshape(-1, 2).max(0) + pad).astype(int) + 1; m = np.zeros((h, w), np.uint8)
    for t in np.round(q * 256).astype(np.int32): cv2.fillConvexPoly(m, t, 1, cv2.LINE_8, 8)
    k = 2 * int(np.ceil(pad)) + 1; return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32), lo
def attempt(isl, scale, G, H, pad, order=0):
    occ = np.zeros((H, G), np.float32); out = [None] * len(isl); a2 = lambda t: np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])).sum() / 2; area = [a2(t) for t in isl]; size = [np.ptp(t.reshape(-1, 2), axis=0).max() for t in isl]; F = (2 * H, 2 * G)
    rng = np.random.default_rng(order); wob = np.exp(rng.normal(0, .22, len(isl))) if order else np.ones(len(isl))
    for i in sorted(range(len(isl)), key=lambda i: -(area[i] ** .5 + .5 * size[i]) * wob[i]):
        O = np.fft.rfft2(occ, F); best = None
        for r in range(4):
            m, lo = stamp(isl[i], scale, r, pad); h, w = m.shape
            if h > H or w > G: continue
            c = np.fft.irfft2(O * np.conj(np.fft.rfft2(m, F)), F)[:H - h + 1, :G - w + 1] < .5
            if not c.any(): continue
            y, x = np.nonzero(c); cost = (y + h) + .35 * (x + w) + .4 * y; k = np.argmin(cost)
            if best is None or cost[k] < best[0]: best = (cost[k], y[k], x[k], r, m, lo)
        if best is None: return None
        _, y, x, r, m, lo = best; occ[y:y + m.shape[0], x:x + m.shape[1]] = np.maximum(occ[y:y + m.shape[0], x:x + m.shape[1]], m); out[i] = (r, x - lo[0], y - lo[1])
    return out, occ.mean()
def atlas(bag, G=640, pad=2.0):
    isl = {}
    for p in bag.p:
        for n in np.unique(p["isl"]): isl.setdefault(n, []).append(p["uv"][p["isl"] == n])
    names = list(isl); tr = [np.concatenate(isl[n]) * SHARP.get(n, 1.) for n in names]; H = int(np.floor(.76 * G)); f = CACHE + "/garments_order.pkl"; order = pickle.load(open(f, "rb")) if os.path.exists(f) else 0
    if REPACK:          # which order of laying the islands down wastes least, tried on a coarse grid; kept for the next runs
        g = 256; h = int(np.floor(.76 * g)); s = best = 100.; order = 0; t0 = time.time()
        for o in range(400):
            while attempt(tr, s * 1.012, g, h, pad * g / G, o): s *= 1.012; order = o
            if time.time() - t0 > REPACK: break
        pickle.dump(order, open(f, "wb")); print("  order %d of %d, %.0f" % (order, o, s))
    lo, hi, best = 160., 390., None
    for _ in range(9):
        s = (lo + hi) / 2; r = attempt(tr, s, G, H, pad, order)
        if r: best = (s, r); lo = s
        else: hi = s
    s, (pl, fill) = best; M = {}
    for n, (r, x, y) in zip(names, pl): c, q = [(1, 0), (0, 1), (-1, 0), (0, -1)][r]; k = s * SHARP.get(n, 1.); M[n] = np.array([[c * k, -q * k, x], [q * k, c * k, y + .24 * G + .5]]) / G
    for p in bag.p:
        p["auv"] = np.zeros_like(p["uv"])
        for n in np.unique(p["isl"]): m = p["isl"] == n; p["auv"][m] = p["uv"][m] @ M[n][:, :2].T + M[n][:, 2]
        p["M"] = {n: M[n] for n in np.unique(p["isl"])}
    print("  atlas: %.2f mm per texel at 4096, %.0f%% of the rectangle used, %d islands" % (1e3 / (s / G * 4096), 100 * fill, len(names)), flush=True)
def tangents():
    """the tangents Unity will have, from Blender with the shared rig.py; own file names throughout, so the shared cache/game.pkl stays as it is"""
    subprocess.run([sys.executable, HERE + "/assemble.py", "garments", "--out=" + CACHE + "/game_garments_t.pkl"], check=True); r = subprocess.run(["H:/blender/blender.exe", "--background", "--factory-startup", "--threads", "2", "--python", HERE + "/rig.py", "--", "tangents"], env=dict(os.environ, TRIAL="_garments_t"), capture_output=True, text=True); print("  " + " ".join(l for l in r.stdout.splitlines() if "TANGENTS" in l or "Error" in l))
# ---------------------------------------------------------------- bake
def to_ts(Nw, Nl, T, sg):
    """world normal -> tangent space of the light mesh, undoing exactly what the shader does (from ../../drifter/bake.py)"""
    B = np.cross(Nl, T) * sg[..., None]; a, b, c = np.cross(B, Nl), np.cross(Nl, T), np.cross(T, B); det = (T * a).sum(-1); s = np.sign(det); t = np.stack([(Nw * a).sum(-1), (Nw * b).sum(-1), (Nw * c).sum(-1)], -1) * s[..., None]; t = unit(t); l = np.hypot(t[..., 0], t[..., 1]); k = np.where(t[..., 2] < 0, 1., l); k = np.where(k < .62, k, .62 + .26 * np.tanh((k - .62) / .26)); f = k / np.maximum(l, 1e-9); return np.stack([t[..., 0] * f, t[..., 1] * f, np.sqrt(np.maximum(1 - (l * f) ** 2, .05))], -1)
def uv_tangents(x, t, uv, wid=None):
    """direction of growing u and of growing v at each point; uv per corner"""
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; d = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; p, q = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]; T = (p * b[:, 1:] - q * a[:, 1:]) * np.sign(d)[:, None]; B = (q * a[:, :1] - p * b[:, :1]) * np.sign(d)[:, None]; return [np.stack([np.bincount(t.ravel(), np.repeat(v[:, k], 3), len(x)) for k in range(3)], 1) for v in (T, B)]
class Window:
    """the part of the atlas an island covers"""
    def __init__(self, U, R, pad=16): lo, hi = U.reshape(-1, 2).min(0), U.reshape(-1, 2).max(0); self.x0, self.x1 = max(0, int(lo[0] * R) - pad), min(R, int(hi[0] * R) + pad + 1); self.y0, self.y1 = max(0, int((1 - hi[1]) * R) - pad), min(R, int((1 - lo[1]) * R) + pad + 1); self.R, self.w, self.h = R, self.x1 - self.x0, self.y1 - self.y0
    def draw(self, U, A): u = np.stack([(U[..., 0] * self.R - self.x0) / self.w, 1 - ((1 - U[..., 1]) * self.R - self.y0) / self.h], -1); return kit.raster(u, A, self.w, self.h)
    def places(self): X, Y = np.meshgrid(np.arange(self.x0, self.x1) + .5, np.arange(self.y0, self.y1) + .5); return np.stack([X / self.R, 1 - Y / self.R], -1)
def horn(Q):
    """what a button looks like at these places of its unrolled profile: linear colour, smoothness, occlusion, local normal"""
    r, h = np.array(PROF).T; s = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(h)))]; l = np.linalg.norm(Q, axis=-1); a = Q / np.maximum(l, 1e-9)[..., None]; ra, ha = np.interp(l, s, r), np.interp(l, s, h); x, y = (a * ra[..., None])[..., 0], (a * ra[..., None])[..., 1]; e = 3e-4; dr, dh = np.interp(l + e, s, r) - np.interp(l - e, s, r), np.interp(l + e, s, h) - np.interp(l - e, s, h); n = unit(np.stack([-dh * a[..., 0], -dh * a[..., 1], np.maximum(dr, 0 * dr) + 1e-7], -1)); c = CT.lin(58, 44, 33) * (.8 + .5 * noise3(np.c_[x.ravel() * 300, y.ravel() * 90, 0 * x.ravel()], 5)).reshape(l.shape)[..., None]; o = .55 + .45 * ss((ra - .0062) / .002) + .25 * ss((.0055 - ra) / .003)
    hole = np.max([ss((.00115 - np.hypot(x - p, y - q)) / .0003) for p in (-.0019, .0019) for q in (-.0019, .0019)], 0); th = np.max([ss((.00075 - np.abs(x - k * y) / np.sqrt(2)) / .0002) * (np.hypot(x, y) < .0027) for k in (1, -1)], 0); c = c + (CT.lin(8, 7, 6) - c) * hole[..., None]; c = c + (CT.lin(120, 124, 134) - c) * th[..., None]; return c, .58 - .35 * np.maximum(th, hole), np.clip(o - .5 * hole * (1 - th), 0, 1), n
def bake(R=4096):
    P = pickle.load(open(CACHE + "/garments.pkl", "rb")); D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; Tan = np.load(CACHE + "/tangents_garments_t.npz"); PA, PT = a_pose(), t_pose(); top_ = R - int(np.floor(.76 * R)); H = R - top_; H = int(np.ceil(.76 * R)); C_, N_, M_ = np.zeros((H, R, 4), np.uint8), np.zeros((H, R, 3), np.uint8), np.zeros((H, R, 4), np.uint8); own = np.zeros((H, R), bool); C_[..., 3] = 255; N_[:] = (255, 128, 128); M_[..., 1] = 255
    F = {}          # island -> light triangles with their corner frames; the faces only seen from inside fill in where the outside was left out
    for i, p in enumerate(P):
        if p["name"].endswith(".rim"): continue
        q = Tan[str(i)]; Mx = blend(p["W"], PA, PT)[0][p["t"]]; T = unit(np.einsum("tcij,tcj->tci", Mx, q[..., :3])); n = p["n"][p["t"]]; s = q[..., 6:7]; inn = p["name"].endswith(".in")
        if inn: n, s = -n, -s
        for l in np.unique(p["isl"]): m = p["isl"] == l; F.setdefault(l, []).append((inn, p["auv"][m], np.concatenate([n[m], T[m], s[m]], -1), p["M"][l]))
    err = []
    for nm in ("top", "trousers", "cardigan", "buttons"):
        if nm != "buttons": S = Sculpt(nm); src = {k: cv2.imread("%s/%s_%s.png" % (TEX, TEXN[nm], k), cv2.IMREAD_UNCHANGED) for k in ("BaseColor", "Normal", "MOS")}; Rs = src["Normal"].shape[0]; T, B = uv_tangents(S.co, S.t, S.own[S.pt]); own_ = None
        for l in [q for q in F if q.startswith(nm + "/")]:
            f = sorted(F[l], key=lambda q: q[0], reverse=True); U = np.concatenate([q[1] for q in f]); A = np.concatenate([q[2] for q in f]); M = f[0][3]; w = Window(U, R); a, tid = w.draw(U, A); cov = tid >= 0; at = w.places()[cov]; q = (at - M[:, 2]) @ np.linalg.inv(M[:, :2]).T; Nl, Tl, sg = a[cov][:, :3].astype(float), a[cov][:, 3:6].astype(float), np.sign(a[cov][:, 6])
            if nm == "buttons":
                k = SHARP[l]; c, sm, oc, n = horn(q); V, F_, U_ = button_shape([PROF[0], PROF[1], (.0082, .0031), PROF[4], PROF[6]], 14); vn = tri_normals(V, F_); Tv = uv_tangents(V, F_, (U_ @ M[:, :2].T + M[:, 2])[F_])[0]; Tv = unit(Tv - vn * (Tv * vn).sum(1, keepdims=True)); b, _ = w.draw((U_ @ M[:, :2].T + M[:, 2])[F_], np.concatenate([vn, Tv], 1)[F_]); ts = to_ts(n, b[cov][:, :3].astype(float), b[cov][:, 3:].astype(float), sg); col = np.clip(np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055), 0, 1)[:, ::-1] * 255; mos = np.c_[0 * oc, oc, 0 * oc, sm] * 255
            else:
                i = S.names.index(l.split("/")[1].split("#")[0]); k = S.pid[S.pt[:, 0]] == i; Us = (S.uv @ M[:, :2].T + M[:, 2])[S.pt[k]]; lo, hi = U.reshape(-1, 2).min(0) - .006, U.reshape(-1, 2).max(0) + .006; z = ((Us.max(1) > lo) & (Us.min(1) < hi)).all(1); b, bt = w.draw(Us[z], np.concatenate([S.n, T * 1e4, B * 1e4], 1)[S.t[k][z]]); hit = bt[cov] >= 0; b = b[cov].astype(float); Ns = unit(b[:, :3]); Ts = unit(b[:, 3:6] - Ns * (b[:, 3:6] * Ns).sum(1, keepdims=True)); Bs = np.cross(Ns, Ts); Bs *= np.sign((Bs * b[:, 6:]).sum(1, keepdims=True)); mo = S.M[i]; pq = q @ mo[:, :2].T + mo[:, 2]; per = np.sqrt(abs(np.linalg.det(mo[:, :2])) / abs(np.linalg.det(M[:, :2]))) * Rs / R          # sculpt texels per own texel
                J = mo[:, :2] @ np.linalg.inv(M[:, :2]) * Rs / R; off = [(-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)] if per > 1.1 else [(0, 0)]; col, no, mos = 0, 0, 0
                for o_ in off:
                    e = J @ np.array(o_); px = (pq[:, 0] * Rs - .5 + e[0]).astype(np.float32), ((1 - pq[:, 1]) * Rs - .5 - e[1]).astype(np.float32); wd = 8192; m = len(q); h = -(-m // wd); fold = lambda v: np.pad(v, (0, h * wd - m)).reshape(h, wd); g = lambda im: cv2.remap(im, fold(px[0]), fold(px[1]), cv2.INTER_LINEAR).reshape(h * wd, -1)[:m].astype(float); col = col + g(src["BaseColor"][..., :3]) / len(off); no = no + g(src["Normal"][..., :3])[:, ::-1] / len(off); mos = mos + g(src["MOS"]) / len(off)
                no = no / 127.5 - 1; Nw = unit(no[:, :1] * Ts + no[:, 1:2] * Bs + no[:, 2:3] * Ns); Nw = np.where(hit[:, None], Nw, Nl); ts = to_ts(Nw, unit(Nl), unit(Tl), sg); err.append((l, per, 1 - hit.mean(), np.degrees(np.arccos(np.clip((unit(Nl) * Ns).sum(1)[hit], -1, 1)))))
            y, x = np.nonzero(cov); y0 = w.y0; sl_ = (slice(w.y0, w.y1), slice(w.x0, w.x1)); d, lab = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); j = np.zeros(lab.max() + 1, np.int64); j[lab[y, x]] = np.arange(len(y)); near = d <= 13; ij = j[lab[near]]; yy, xx = np.nonzero(near); yy, xx = yy + w.y0, xx + w.x0; ok = (yy < H - 3) & (yy >= 3) & (xx >= 3) & (xx < R - 3); first = d[near] == 0; ok &= first | ~own[np.minimum(yy, H - 1), xx]; yy, xx, ij = yy[ok], xx[ok], ij[ok]; q8 = lambda v: np.clip(v + .5, 0, 255).astype(np.uint8); C_[yy, xx, :3] = q8(col)[ij]; N_[yy, xx] = q8((ts[:, ::-1] * .5 + .5) * 255)[ij]; M_[yy, xx] = q8(mos)[ij]; own[yy, xx] = True
    os.makedirs(PART, exist_ok=True)
    for k, a in (("BaseColor", C_), ("Normal", N_), ("MetallicOcclusionSmoothness", M_), ("mask", own * np.uint8(255))): z = np.zeros((R, R) + a.shape[2:], np.uint8); z[:H] = a; cv2.imwrite(PART + "/garments_Cloth_%s.png" % k, z, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    for l, per, mi, an in err: print("  %-18s %.2f sculpt texels per texel, %.2f%% beside the sculpt, light and sculpted normal %.0f degrees apart at the median, %.0f at 99%%" % (l, per, 100 * mi, *np.percentile(an, [50, 99])))
    print("  %.0f%% of the rectangle filled" % (100 * own.mean()))
# ---------------------------------------------------------------- what the coordinator asked for
def measure():
    """radii round the bones that hold 80 % of the points of the clothes, A-pose, metres"""
    P = pickle.load(open(CACHE + "/garments.pkl", "rb")); A = a_pose().heads; W = np.concatenate([p["W"] for p in P if not p["name"].endswith((".in", ".rim"))]); x = np.concatenate([p["x"] for p in P if not p["name"].endswith((".in", ".rim"))]); out = {}
    for n, a, b in (("upper arm", "Arm", "ForeArm"), ("forearm", "ForeArm", "Hand"), ("thigh", "UpLeg", "Leg"), ("shin", "Leg", "Foot")):
        r = []
        for s in ("Left", "Right"): h, t = A["mixamorig:" + s + a], A["mixamorig:" + s + b]; d = unit(t - h); m = W[:, IX[s + a]] > .5; q = x[m] - h; u = q @ d / np.linalg.norm(t - h); q = q[(u > .1) & (u < .9)]; r.append(np.percentile(np.linalg.norm(q - (q @ d)[:, None] * d, axis=1), 80))
        out[n] = r; print("  %-9s left %.3f right %.3f" % (n, *r))
    return out
