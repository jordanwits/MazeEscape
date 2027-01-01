"""Second half of garments.py: bone weights, what of the clothes can be seen at all, inner sides and rims, flaps, welt, handkerchief, wadding, socks, texture layout, bake, measurements. Started by garments.py (after ../../trucker/game/garments_parts.py)."""
import os, sys, time, pickle, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; sys.path[:0] = [HERE, ROOT, ROOT + "/kit"]
import cv2
from garments import *
import poses, wrist
cv2.setNumThreads(2); IC = {b: i for i, b in enumerate(NAMES)}
FADE, HANG, PIT = (.03, .15), .08, .15                     # metres: how far an arm pulls at front and back; over which length the spine's bones and the arm's pull under the armpit change
PULL = (.030, .120, .80)                                   # the jacket's front: how far from the sleeve seam an arm still pulls at it, and how much of the shoulder's pull stays
BELT = (-.162, 1.015, .082)                                # the middle of the belt: y and z in front, rise towards the back
BELLY = (.000, .125)                                       # height above the belt line up to which everything stays with the hips, and from which on the spine has it all
REST = (.985, 1.030, .025)                                 # the jacket's skirt goes along with the trousers fully below the first height, not at all above the second; metres over which that is evened out
GROIN = (.806, .075, .875, .090)                           # middle and half width of the bend between hips and thigh: in front (at the fly, higher towards the side), at the side
LAP = (.85, 1.020, .850, .05, .09)                         # the front of the skirt: share of the thigh at its hem; height where that begins and where it is reached; how far back; over which width from the middle it grows
NECK = (.50, 1.50, 1.60)                                   # share of the neck's turning that the collars of shirt and jacket and the tie's band take, growing between these heights
MOVES = ["idle", "walk", "walk3", "run", "run3", "crouch", "swing", "swing3", "sneak", "side", "stand", "carry", "reach"]
THICK = dict(shirt=.0012, trousers=.0014)
for _k in ("FADE", "HANG", "PIT", "PULL", "BELLY", "REST", "GROIN", "NECK", "LAP"):
    if os.environ.get(_k): globals()[_k] = eval(os.environ[_k])
class Moves:
    """bone matrices from the T-pose to the A-pose (first) and to each moment"""
    def __init__(self, PA, PT, use=MOVES):
        G = skeleton(PT); self.M0 = np.stack([PA.A[b] @ np.linalg.inv(PT.A[b]) for b in range(len(NAMES))]); self.t0 = np.stack([PA.t[b] - self.M0[b] @ PT.t[b] for b in range(len(NAMES))]); self.names = use; self.M, self.t = [], []
        for p in use: n, h, R, Q = poses.joints(G, p); self.M.append(np.array([R[q] for q in n])); self.t.append(np.array([Q[q] - R[q] @ h[q] for q in n]))
        self.M, self.t = np.array(self.M), np.array(self.t)
    def rest(self, x, W): A = np.einsum("vb,bij->vij", W, self.M0); return np.linalg.solve(A, (x - W @ self.t0)[..., None])[..., 0]
    def go(self, xT, W, k): return np.einsum("vij,vj->vi", np.einsum("vb,bij->vij", W, self.M[k]), xT) + W @ self.t[k]
class Cloth:
    def __init__(self, d): self.__dict__.update(d); self.L = None; self.behind = d.get("behind", np.full(len(d["tri"]), "")); self.fp = self.pid[self.tri[:, 0]]; self.pn = np.array(self.names); self.e = np.linalg.norm(self.x[self.t[:, 0]] - self.x[self.t[:, 1]], axis=1).mean()
    def ids(self, *start): return np.unique(self.wid[np.isin(self.pid, [i for i, n in enumerate(self.names) if n.startswith(start)])])
    def mask(self, *start): m = np.zeros(self.nw, bool); m[self.ids(*start)] = True; return m
    def lap(self):
        if self.L is None: A = adjacency(self.t, self.nw); self.L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        return self.L
    def smooth(self, W, it, sel=None):
        for _ in range(it): V = .5 * W + .5 * (self.lap() @ W); W = V if sel is None else np.where(sel[:, None], V, W)
        return W
    def leaf_points(self):
        """points that belong to the lapels or the collar alone"""
        m = np.zeros(self.nw, bool); m[self.t[self.leaf].ravel()] = True; m[self.t[~self.leaf].ravel()] = False; return m
    def steps(self, reach): return int(round(2 * (reach / self.e) ** 2))
    def at(self, piece, q, *f):
        i = np.nonzero(self.fp == self.names.index(piece))[0]; t, b, _ = kit.BVH(np.c_[self.uv, np.zeros(len(self.uv))], self.tri[i]).closest(np.c_[q, np.zeros(len(q))]); return [np.einsum("nk,nkj->nj", b, a[self.t[i[t]]]) for a in f]
norm = lambda W: W / np.maximum(W.sum(1, keepdims=True), 1e-9)
ARMS = ("sleeve", "cuff"); above = lambda x: x[:, 2] - BELT[1] - BELT[2] * (x[:, 1] - BELT[0])          # metres above the belt line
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
def belted(C, W):
    """at the belt he is one stiff ring that goes with the hips; from there up the belly passes slowly into the spine, front, sides and back alike"""
    k = (1 - ss((above(C.x) - BELLY[0]) / (BELLY[1] - BELLY[0]))) * ~C.mask(*ARMS); W = W * (1 - k[:, None]); W[:, IX["Hips"]] += k; return norm(W)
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
    near, far, keep = PULL; seam = seam_of(C); body = np.nonzero(C.mask("front") & ~C.mask(*ARMS))[0]; k = ss((far - cKDTree(C.x[seam]).query(C.x[body])[0]) / (far - near)); W = W.copy(); u = IX["Spine2"]
    for s in ("Left", "Right"):
        for b, q in (("Arm", k), ("ForeArm", k), ("Hand", k), ("Shoulder", keep + (1 - keep) * k)): j = IX[s + b]; lost = W[body, j] * (1 - q); W[body, j] -= lost; W[body, u] += lost
    m = np.zeros(C.nw, bool); m[body] = True; return norm(C.smooth(W, 6, m))
def near_on(y, x, t, Wu):
    """weights of the nearest places of the layer (x, t, Wu), and how far they are"""
    f, b, d = kit.BVH(x, t).closest(y); return np.einsum("nk,nkb->nb", b, Wu[t[f]]), d
def shoe_shape():
    """the shoes' coarse shape, for the hem"""
    q = np.load(ROOT + "/cache/shoes_a.npz"); return q["co"].astype(float), q["tris"]
def shin_weights(x, BW):
    """of the nearest skin, each leg by itself; toes count as foot"""
    W = np.zeros((len(x), len(NAMES)))
    for s, m in (("Left", x[:, 0] > 0), ("Right", x[:, 0] <= 0)):
        if m.any(): W[m] = BW(x[m], [s + "Leg", s + "Foot", s + "ToeBase"])
        W[:, IX[s + "Foot"]] += W[:, IX[s + "ToeBase"]]; W[:, IX[s + "ToeBase"]] = 0
    return W
def trouser_weights(C, P, BW):
    """Drawn, not copied: band and belt line stay with the hips, fly and seat seam take an equal, small share of both thighs; the bend at the groin is 15 cm wide in front, 17 cm behind, and begins 3 cm below the belt; the knee bends over 16 cm; the hem goes with the shoe"""
    x = C.x; y, z = x[:, 1], x[:, 2]; ax = np.abs(x[:, 0]); H = {k.replace("mixamorig:", ""): np.array(v) for k, v in P.heads.items()}; W = np.zeros((C.nw, len(NAMES))); up = H["LeftUpLeg"][2] - .966; L, cnt = np.zeros(C.nw), np.zeros(C.nw)
    for n in C.names:
        i = C.ids(n); q = (x[i, 0] > 0) * 1. if n == "band" else float(n.endswith("_l")); w = .01 if n == "band" else 1.; L[i] += q * w; cnt[i] += w
    L = L / cnt; legs = C.mask("front", "back"); mid = np.zeros(C.nw, bool); [mid.__setitem__(C.wid[C.edges[(n, "rise")]], True) for n in LEGS]; seam = np.nonzero(mid)[0]; L[mid] = .5; dc = cKDTree(x[seam]).query(x)[0]; low = seam[z[seam] < z[seam].min() + .07]; dl = cKDTree(x[low]).query(x)[0]; other = .5 * (1 - ss(dc / .085)); left = np.where(L > .5, 1 - other, other); left[seam] = .5
    fr = ss((.045 - y) / .11); out = ss((ax - .150) / .05); zc = fr * (GROIN[0] + .42 * ax) + (1 - fr) * (.880 + .26 * ax); hw = fr * GROIN[1] + (1 - fr) * .085; zc = zc + (GROIN[2] - zc) * out + up; hw = hw + (GROIN[3] - hw) * out; th = ss((zc + hw - z) / (2 * hw)); th *= .40 + .60 * ss(dl / .105); th *= ss((-.030 - above(x)) / .085) * legs
    for s, sh in (("Left", left), ("Right", 1 - left)): k = H[s + "Leg"]; back = ss((y - k[1]) / .05); kn = ss((k[2] + .080 - .010 * back - z) / .160); W[:, IX[s + "UpLeg"]] = th * sh * (1 - kn); W[:, IX[s + "Leg"]] = th * sh * kn
    W[:, IX["Hips"]] = 1 - W.sum(1); W = norm(C.smooth(W, 3)); bx, bt = shoe_shape(); f, b, d = kit.BVH(bx, bt).closest(x); V = shin_weights(np.einsum("nk,nkj->nj", b, bx[bt[f]]), BW); a = ss((.215 - z) / .105) * ss((.085 - d) / .03); W = W + (V - W) * a[:, None]; W = np.where((z < .30)[:, None], C.smooth(W, 4), W)
    for sd, m in (("Left", x[:, 0] > 0), ("Right", x[:, 0] <= 0)):          # over the heel the cloth goes with the shoe, or the heel comes through when he pushes off
        g = ss((.215 - z) / .110) * ss((y - .015) / .055) * m; j, l = IX[sd + "Foot"], IX[sd + "Leg"]; more = np.maximum(np.minimum(g - W[:, j], W[:, l]), 0); W[:, j] += more; W[:, l] -= more
    return norm(W)
def necked(x, W):
    """collars and the tie's band give way to the neck a little, all by the same rule, so they keep their distances"""
    k = NECK[0] * ss((x[:, 2] - NECK[1]) / (NECK[2] - NECK[1])) * ss((.155 - np.hypot(x[:, 0], x[:, 1])) / .035); W = W * (1 - k[:, None]); W[:, IX["Neck"]] += k; return norm(W)
def weights(D, P):
    """(n, 52) for every garment. The jacket is the master of the trunk; lapels, shirt front and tie go with its chest, its skirt with the trousers it hangs over"""
    man = Mannequin(boots=0); BW = BodyWeights(man, P); K, S, Q, T, J = (D[n] for n in ("jacket", "shirt", "cuffs", "tie", "trousers")); WJ = trouser_weights(J, P, BW)
    WK = simple(chest(K, spread(K, simple(belted(K, hang(K, armfade(K, torso(K, BW), *FADE), HANG)))))); arm = K.mask(*ARMS); z = K.x[:, 2]; a = ss((REST[1] - z) / (REST[1] - REST[0])) * ~arm; WK = WK + (near_on(K.x, J.x, J.t, WJ)[0] - WK) * a[:, None]; WK = norm(K.smooth(WK, K.steps(REST[2]), ~arm & (z < REST[1] + .05)))
    x, y, z = K.x.T; k = LAP[0] * ss((LAP[1] - z) / (LAP[1] - LAP[2])) * ss((LAP[3] - y) / .12) * ss((np.abs(x) - .015) / LAP[4]) * ~arm          # a lifted thigh carries the front of the skirt: more of it than the trousers below take
    for b, m in (("LeftUpLeg", x > 0), ("RightUpLeg", x <= 0)): j = IX[b]; more = np.maximum(k - WK[:, j], 0) * m; WK *= (1 - more / np.maximum(1 - WK[:, j], 1e-6))[:, None]; WK[:, j] += more
    WK = norm(K.smooth(WK, K.steps(.012), ~arm & (z < REST[1] + .03)))
    lf = K.leaf_points(); tt = K.t[~K.leaf & ~np.isin(K.fp, [i for i, n in enumerate(K.names) if n.startswith(ARMS)])]; V = near_on(K.x, K.x, tt, WK)[0]; WK[lf] = V[lf]; WK = norm(K.smooth(WK, K.steps(.02), lf))          # lapels and collar: the cloth they lie on
    for s in "lr": i = np.unique(np.r_[K.ids("sleeve_top_" + s), K.ids("sleeve_under_" + s)]); k = ss((wrist.along(K.x[i], SIDE[s]) + .12) / .06)[:, None]; WK[i] += (wrist.cuff_weights(K.x[i], SIDE[s]) - WK[i]) * k
    WS = norm(S.smooth(near_on(S.x, K.x, tt, WK)[0], S.steps(.035))); WT = norm(T.smooth(near_on(T.x, S.x, S.t, WS)[0], T.steps(.020))); WQ = np.zeros((Q.nw, len(NAMES)))
    for s in "lr": i = Q.ids("cuff_" + s); WQ[i] = wrist.cuff_weights(Q.x[i], SIDE[s])
    WK[~arm] = necked(K.x[~arm], WK[~arm]); return dict(jacket=limit(WK), shirt=limit(necked(S.x, WS)), cuffs=limit(WQ), tie=limit(necked(T.x, WT)), trousers=limit(WJ)), man, BW

def caps(mid=(.245, .008, 1.500), near=.065, far=.125):
    """In the A-pose the sculpt's sleeve has a dent under the shoulder seam; with the arm down the seam would stick out over it like a spike. The approved pictures show the sculpt's own standing shape, without it. So round the
    shoulders the standing shape counts: turned back into the A-pose with the weights of the light mesh, for sculpt and light mesh alike"""
    import stance
    D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; PA, PT, PS = a_pose(), t_pose(), stance.pose(); layers(D); K = D["jacket"]; W = weights(D, PA)[0]["jacket"]; S = Sculpt("jacket", caps=False); f = np.load(ROOT + "/cache/final/jacket_cloth.npz"); m = len(S.uv); st, co = np.zeros_like(S.co), np.zeros_like(S.co); st[S.wid], co[S.wid] = f["stand"][:m], f["co"][:m]
    a = np.abs(co) * (1, 0, 1) + co * (0, 1, 0); k = ss((far - np.linalg.norm(a - mid, axis=1)) / (far - near)); i = np.nonzero(k > 0)[0]; w = near_on(co[i], K.x, K.t, W)[0]; M, t = blend(w, PA, PT); xt = to_t(st[i], st[i], w, PS, PT)[0]; d = np.zeros_like(co); d[i] = (np.einsum("nij,nj->ni", M, xt) + t - co[i]) * k[i][:, None]; A = adjacency(S.t, len(co)); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(12): d = .5 * d + .5 * (L @ d)
    i = np.nonzero(np.abs(d).max(1) > 1e-6)[0]; np.savez(CAPS, i=i, d=d[i]); print("  shoulders moved by %.1f mm at most, %.1f at the median" % (1e3 * np.linalg.norm(d, axis=1).max(), 1e3 * np.median(np.linalg.norm(d[i], axis=1))))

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
    cover: numbers of sheets; where a face of one of the sheets `covered` has come out through one of them it does not count as seen: there the weights are to blame, not an opening"""
    k = np.arange(nd); z = 1 - (2 * k + 1) / nd; D_ = np.c_[np.sqrt(1 - z ** 2) * np.cos(2.39996 * k), np.sqrt(1 - z ** 2) * np.sin(2.39996 * k), z]; D_ = D_[z > -.80]; w3 = np.r_[np.eye(3) * .85 + .05, [[1 / 3] * 3]]; A = list(G) + list(solid); R = [mv.rest(x, W) for x, W, _ in A]; o = np.cumsum([0] + [len(x) for x, _, _ in A]); T = np.concatenate([t + i for (_, _, t), i in zip(A, o)]).astype(np.int32); m = sum(len(t) for _, _, t in G); seen = np.zeros(m, bool); lim = np.concatenate([np.full(len(t), l) for l, (_, _, t) in zip(least, G)]); cs = np.concatenate([np.full(len(t), i in covered) for i, (_, _, t) in enumerate(G)])
    for q in range(len(mv.M)):
        X = np.concatenate([mv.go(r, W, q) for r, (_, W, _) in zip(R, A)]); b = kit.BVH(X, T); i = np.nonzero(~seen)[0]; c = X[T[i]]; n = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); Q = np.einsum("sk,nkj->nsj", w3, c) + n[:, None] * 2e-4; o_ = np.zeros(len(i)); free = np.ones(Q.shape[:2], bool)
        for h in cover:
            a = np.nonzero(cs[i])[0]
            if not len(a): break
            xc, tc = X[o[h]:o[h + 1]], A[h][2]; p = Q[a].reshape(-1, 3); f_, b_, d_ = kit.BVH(xc, tc).closest(p); m_ = unit(np.einsum("nk,nkj->nj", b_, kit.vertex_normals(xc, tc)[tc[f_]])); free[a] &= ~((((p - np.einsum("nk,nkj->nj", b_, xc[tc[f_]])) * m_).sum(1) > .70 * d_) & (d_ < .060)).reshape(len(a), -1)
        for d in D_: j = np.nonzero(n @ d > .03)[0]; f = b.rays(Q[j].reshape(-1, 3), np.tile(d, (len(j) * len(w3), 1)), 0, 3.)[0].reshape(len(j), -1); o_[j] += ((f < 0) & free[j]).mean(1) * (n[j] @ d)
        seen[i] = o_ * 4 / nd > lim[i]
    return np.split(seen, np.cumsum([len(t) for _, _, t in G])[:-1])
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
    def merge(self):
        """pieces of one name become one part"""
        o = {}
        for p in self.p:
            q = o.get(p["name"])
            if q is None: o[p["name"]] = p; continue
            p["t"] = p["t"] + len(q["x"]); q.update({k: np.concatenate([q[k], p[k]]) for k in ("x", "n", "W", "t", "uv", "isl", "xt", "nt")})
        self.p = list(o.values())
def inner(C, th, pin):
    """the inside: the same points, a cloth's thickness further in. pin: at open edges of thin cloth both sides meet"""
    d = np.full(C.nw, th)
    if pin: e = np.unique(np.concatenate([C.wid[C.edges[k]] for k in OPEN[C.name]])); d[e] = 0
    x = C.x - C.n * d[:, None]; ti = C.t[:, [0, 2, 1]]; fn = unit(np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]])); vi, fi = C.t.ravel(), np.repeat(np.arange(len(C.t)), 3); free = d > 0
    for _ in range(40):          # in a tight fold straight back is not inside: every point moves until it lies behind all the faces around it
        out = np.maximum(((x[vi] - C.x[C.t[fi, 0]]) * fn[fi]).sum(1) + .0004, 0) * free[vi]; c = np.bincount(vi, out > 0, C.nw); x += np.stack([np.bincount(vi, -out * fn[fi, k], C.nw) for k in range(3)], 1) / np.maximum(c, 1)[:, None]
        if out.max() < 5e-5: break
    return x, ti
def behind(x, C, free, gap=.0008):
    """moves the points of a second layer until each lies at least `gap` behind all faces around it"""
    x = x.copy(); fn = unit(np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]])); vi, fi = C.t.ravel(), np.repeat(np.arange(len(C.t)), 3)
    for _ in range(40):
        out = np.maximum(((x[vi] - C.x[C.t[fi, 0]]) * fn[fi]).sum(1) + gap, 0) * free[vi]; c = np.bincount(vi, out > 0, C.nw); x += np.stack([np.bincount(vi, -out * fn[fi, k], C.nw) for k in range(3)], 1) / np.maximum(c, 1)[:, None]
        if out.max() < 5e-5: break
    return x
def layers(D):
    """the inner layer of every garment: xi, its faces ti, normals ni; leaf = the faces whose inner layer is the one that shows (lapels, collar)"""
    for k, C in D.items():
        if k == "jacket":
            m = C.uv[C.tri].mean(1); C.leaf = np.zeros(len(C.t), bool)
            for i, n in enumerate(C.names): C.leaf[C.fp == i] = is_leaf(n, m[C.fp == i])
            lf = C.leaf_points(); C.xi = behind(C.xi, C, ~lf)
        elif C.xi is not None: C.leaf = np.zeros(len(C.t), bool); two = np.unique(C.t[C.behind != ""]); free = np.zeros(C.nw, bool); free[two] = True; C.xi = behind(C.xi, C, free, .0005); one = inner(C, THICK["shirt"], True)[0] if k == "shirt" else C.xi; C.xi = np.where(free[:, None], C.xi, one)
        else: C.leaf = np.zeros(len(C.t), bool); C.xi = inner(C, THICK[C.name], True)[0]
        C.ti = C.t[:, [0, 2, 1]]; C.ni = tri_normals(C.xi, C.ti)
def rim(bag, C, W, name, edges, keep):
    """closes the thickness of the cloth along its open edges with one row of faces, which lies on the texels along the edge. Where the inner layer is the one that shows it uses those"""
    for p, e in edges:
        i = C.edges[(p, e)]; w = C.wid[i]; k = np.array([keep.get(tuple(sorted(q)), False) for q in zip(w[:-1], w[1:])]); fl = bool(C.leaf.any()) and e in ("lapel", "top", "fall", "end_edge_l", "end_edge_r")
        if not k.any(): continue
        q = C.uv[i]; tg = unit(np.gradient(q, axis=0)); inn = np.c_[-tg[:, 1], tg[:, 0]]; x, y = C.x[w], C.xi[w]; n = unit(C.n[w] - C.ni[w]); T = unit(np.gradient(x, axis=0)); o = unit(np.cross(T, n)); o *= np.sign((o * (x - C.at(p, q + inn * .004, C.x)[0])).sum()); m = len(i); j = np.arange(m - 1)[k]; X = np.r_[x, y]; N = np.r_[unit(o + .7 * C.n[w]), unit(o + .7 * C.ni[w])]; U = np.r_[q + inn * .0022, q] if fl else np.r_[q, q + inn * .0022]; t = np.r_[np.c_[j, j + m, j + m + 1], np.c_[j, j + m + 1, j + 1]]
        if (np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]) * N[t[:, 0]]).sum() < 0: t = t[:, [0, 2, 1]]
        b = inner_of(C.key, p); nm = "%s/%s" % (C.name, b[0] if fl else p); bag.add(name(p) + ".rim", "Arms" if p.startswith(ARMS) else "Body", X, N, np.r_[W[w], W[w]], t, (U * ((-1, 1) if fl else (1, 1)))[t], [nm] * len(t), own=True)
def simple_line(p, tol):
    """fewer points on a closed outline, none of the left out ones further away than tol"""
    def go(a, b):
        if b - a < 2: return []
        d = p[b] - p[a]; l = np.linalg.norm(d); q = p[a + 1:b] - p[a]; h = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / l if l > 1e-9 else np.linalg.norm(q, axis=1); k = int(np.argmax(h)); return go(a, a + 1 + k) + [a + 1 + k] + go(a + 1 + k, b) if h[k] > tol else []
    m = int(np.argmax(np.linalg.norm(p - p[0], axis=1))); return p[[0] + go(0, m) + [m] + go(m, len(p) - 1)]
def filled(b, h):
    """triangles that fill a closed outline, with a few points inside"""
    lo, hi = b.min(0), b.max(0); g = np.stack(np.meshgrid(np.arange(lo[0] + h / 2, hi[0], h), np.arange(lo[1] + h / 2, hi[1], h)), -1).reshape(-1, 2); g = g[inside(b, g)]; g = g[cKDTree(resample(np.r_[b, b[:1]], 400)).query(g)[0] > .55 * h] if len(g) else g; q = np.r_[b, g]; t = Delaunay(q).simplices; t = t[inside(b, q[t].mean(1))]; a, c = q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]; d = a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0]; t[d < 0] = t[d < 0][:, [0, 2, 1]]; return q, t[np.abs(d) > 1e-10].astype(np.int32)
def plate(bag, C, W, S, piece, on, h, tol=.0006, sink=.0006):
    """pocket flap, pocket edge, welt: a thin thing on the jacket. Its height over the cloth is the sculpt's, measured from the light mesh; a sloping rim closes it all round"""
    o = S.edge(piece, "rim"); o = simple_line(np.r_[o, o[:1]] if np.linalg.norm(o[0] - o[-1]) > 1e-6 else o, tol); b = []
    for a, c in zip(o, np.roll(o, -1, 0)): n = max(1, int(round(np.linalg.norm(c - a) / h))); b += [a + (c - a) * i / n for i in range(n)]
    b = np.array(b); TL.ROWS.clear(); TL.LINES.clear(); s = np.sum(b[:, 0] * np.roll(b[:, 1], -1) - np.roll(b[:, 0], -1) * b[:, 1]); b = b if s > 0 else b[::-1]; q, t = filled(b, h); x, n, w = C.at(on, q, C.x, C.n, W); n = unit(n); p, pn = S.at(piece, q); g = S.at(on, q)[0]; up = np.maximum(((p - g) * n).sum(1), .0012); m = len(b); y = x + n * up[:, None]; yn = tri_normals(y, t); bag.add("jacket", "Body", y, yn, w, t, q[t], ["jacket/" + piece] * len(t), own=True)
    i = np.arange(m); j = np.roll(i, -1); z = x[:m] - n[:m] * sink; tg = unit(np.roll(y[:m], -1, 0) - np.roll(y[:m], 1, 0)); ou = unit(np.cross(tg, n[:m])); ou *= np.sign((ou * (y[:m] - y.mean(0))).sum()); qt = unit(np.roll(b, -1, 0) - np.roll(b, 1, 0)); iq = b + np.c_[-qt[:, 1], qt[:, 0]] * .0020; X, N, U = np.r_[y[:m], z + ou * .0006], np.r_[unit(ou + .5 * n[:m]), ou], np.r_[b, iq]; t = np.r_[np.c_[i, i + m, j + m], np.c_[i, j + m, j]]
    if (np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]) * N[t[:, 0]]).sum() < 0: t = t[:, [0, 2, 1]]
    bag.add("jacket.rim", "Body", X, N, np.r_[w[:m], w[:m]], t, U[t], ["jacket/" + piece] * len(t), own=True)
def quads(a, b): i = np.arange(a * b).reshape(a, b); p, q, r, s = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); return np.r_[np.c_[p, q, r], np.c_[p, r, s]]
def facing(x, n, t): return t if (np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]) * n[t[:, 0]]).sum() > 0 else t[:, [0, 2, 1]]
def hanky(bag, C, W, S):
    """the two tips of the handkerchief: every fifth point of the sculpt's grids, both sides, closed at the edge"""
    at = C.at("front_l", np.array([[.147, 1.398]]), W)[0]; d = C.at("front_l", np.array([[.147, 1.398]]), C.x)[0] - S.at("front_l", np.array([[.147, 1.398]]))[0]; u, v = np.array([0, 5, 10, 15, 20, 25]), np.array([0, 5, 10, 14, 18, 22, 26, 30, 34, 39])
    for p in ("handkerchief_2", "handkerchief"):
        f = np.nonzero(S.pid == S.names.index(p))[0]; f = f[np.argsort(f)][:2080].reshape(2, 40, 26); g = f[:, v][:, :, u].reshape(2, -1); x = S.co[S.wid[g]]; n = S.n[S.wid[g]]; ed = np.zeros((len(v), len(u)), bool); ed[[0, -1]] = True; ed[:, [0, -1]] = True; ed = ed.ravel(); x[:, ed] = x[:, ed].mean(0)
        for k in (0, 1): t = facing(x[k], n[k], quads(len(v), len(u))); bag.add("hanky", "Body", x[k] + d, n[k], np.repeat(at, len(x[k]), 0), t, S.uv[g[k]][t], ["jacket/" + p] * len(t), own=True)
def wadding(bag, C, W, S):
    """the split seam behind his left shoulder: the seam itself is closed, the pale wadding lies over it and dips into the cloth all round"""
    e = C.edges[("back_l", "arm_e")]; a = C.x[C.wid[e]]; n = C.n[C.wid[e]]; wt = W[C.wid[e]]; v = np.linspace(0, 1, 8); l = arclen(a) / arclen(a)[-1]; g = lambda y: np.stack([np.interp(v, l, y[:, k]) for k in range(y.shape[1])], 1); m, nn, w = g(a), unit(g(n)), g(wt); r = S.uv[S.pid == S.names.index("wadding")]; p = S.at("wadding", np.c_[0 * v, r[:, 1].min() + np.ptp(r[:, 1]) * v])[0]; v_ = v if np.linalg.norm(p[0] - m[0]) < np.linalg.norm(p[-1] - m[0]) else v[::-1]; c = unit(np.cross(unit(np.gradient(m, axis=0)), nn)); X, N, U, Q = [], [], [], []
    for s in (-1, 0, 1): bul = np.sin(np.pi * v) ** .6; X.append(m + c * (s * (.0012 + .0036 * bul))[:, None] + nn * ((.0016 if s == 0 else -.0005) * (.25 + .75 * bul) - (v * (1 - v) < .01) * .0009)[:, None]); N.append(unit(nn + .45 * s * c)); U.append(np.c_[np.full(8, s * .0034), r[:, 1].min() + np.ptp(r[:, 1]) * v_]); Q.append(w)
    X, N, U, Q = (np.concatenate(k) for k in (X, N, U, Q)); t = facing(X, N, quads(3, 8)); pu = U[t]; flip = ((pu[:, 1] - pu[:, 0])[:, 0] * (pu[:, 2] - pu[:, 0])[:, 1] - (pu[:, 1] - pu[:, 0])[:, 1] * (pu[:, 2] - pu[:, 0])[:, 0]).sum() < 0; U = U * ((-1, 1) if flip else (1, 1)); bag.add("jacket", "Body", X, N, Q, t, U[t], ["jacket/wadding"] * len(t), own=True)
def socks(bag, BW, J, WJ):
    """two plain tubes from inside the shoe to the middle of the shin"""
    S = Sculpt("socks"); k = len(S.uv) // 2
    for s in (0, 1):
        q = S.uv[k * s:k * (s + 1)]; o = S.own[k * s:k * (s + 1)]; u = np.linspace(o[:, 0].min(), o[:, 0].max(), 13); v = np.linspace(o[:, 1].min(), o[:, 1].max(), 7); U, V = np.meshgrid(u, v); y = np.c_[U.ravel(), V.ravel()]; i = cKDTree(o).query(y)[1]; x = S.co[k * s + i].reshape(7, 13, 3); n = S.n[k * s + i].reshape(7, 13, 3); x[:, -1] = x[:, 0]; n[:, 0] = n[:, -1] = unit(n[:, 0] + n[:, -1]); x, n = x.reshape(-1, 3), n.reshape(-1, 3); t = facing(x, n, quads(7, 13)); w = shin_weights(x, BW); b = (ss((x[:, 2] - .085) / .03) * ss((x[:, 1] - .0) / .04))[:, None]; w = w + (near_on(x, J.x, J.t, WJ)[0] - w) * b          # behind, above the shoe, it bends with the trousers hanging over it
        bag.add("sock", "Body", x, n, w, t, q[i][t], ["socks/" + S.names[s]] * len(t), own=True)
def stand_ins(man, P, BW, J, WJ):
    """rough shoes, belt, hands and neck from what is there, for tests while the other builders' parts are missing. Never part of the game mesh"""
    x, t = man.at(P), man.t; W = limit(man.W); zf = x[t].mean(1); bx, bt = shoe_shape(); q = np.load(ROOT + "/cache/final/belt_leather.npz"); gx, gt = q["co"].astype(float), q["tris"]; head = (zf[:, 2] > 1.42 + 1.0 * np.abs(zf[:, 0])) & (np.abs(zf[:, 0]) < .12) | (zf[:, 2] > 1.60); o = [("shoe", "Body", bx, bt, limit(shin_weights(bx, BW))), ("belt", "Body", gx, gt, limit(near_on(gx, J.x, J.t, WJ)[0])), ("head", "Head", x, t[head], W)]
    for s, k in (("Left", "l"), ("Right", "r")): o.append(("hand_" + k, "Arms", x, t[(wrist.along(zf, s) > -.06) & (np.sign(zf[:, 0]) == (1 if s == "Left" else -1)) & (np.abs(zf[:, 0]) > .42)], W))
    return o
def doubled(C, near=.0015, far=.020):
    """how much of an outside has to be open to the eye to be worth its faces: more under lapels and collar, where one only looks into a slit"""
    o = np.where(C.leaf, far, near); m = C.uv[C.tri].mean(1)
    for p in ("front_l", "front_r"):
        if C.key == "jacket": k = C.fp == C.names.index(p); s, e = roll(p, m[k]); o[k] = np.where((s > .04) & (e < .075), far, o[k])
    return o
def parts():
    PA, PT = a_pose(), t_pose(); D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; layers(D); W, man, BW = weights(D, PA); K, S, Q, T, J = (D[n] for n in ("jacket", "shirt", "cuffs", "tie", "trousers")); mv = Moves(PA, PT); extra = stand_ins(man, PA, BW, J, W["trousers"]); bx = man.at(PA); hand = np.zeros(len(man.t), bool); zf = bx[man.t].mean(1)
    for s in ("Left", "Right"): hand |= (wrist.along(zf, s) > -.02) & (np.sign(zf[:, 0]) == (1 if s == "Left" else -1)) & (np.abs(zf[:, 0]) > .45)
    solid = [(bx - kit.vertex_normals(bx, man.t) * .005, limit(man.W), man.t[~hand]), (extra[0][2], extra[0][4], extra[0][3]), (extra[1][2], extra[1][4], extra[1][3])]; t0 = time.time()          # the bare body fills the clothes here: what lies behind it nobody can look at
    seen_ = CACHE + "/garments_seen.pkl"; quick = os.environ.get("QUICK") and os.path.exists(seen_); ks = list(D); G = [q for k in ks for q in ((D[k].x, W[k], D[k].t), (D[k].xi, W[k], D[k].ti))]
    if quick: v = pickle.load(open(seen_, "rb"))
    else: v = visible(mv, G, solid, [l for k in ks for l in (doubled(D[k]), .020)], cover=(0,), covered=tuple(range(4, 2 * len(ks)))); pickle.dump(v, open(seen_, "wb"))
    print("  seen: " + ", ".join("%s %d of %d, its inside %d" % (n, v[2 * i].sum(), len(v[2 * i]), v[2 * i + 1].sum()) for i, n in enumerate(ks)) + "  %.0fs" % (time.time() - t0), flush=True); keep, kin = {}, {}
    for i, k in enumerate(ks):
        C = D[k]; a, b = v[2 * i], v[2 * i + 1]; bad = np.zeros(len(a), bool) if k == "jacket" else through(mv, (C.x, W[k], C.t), (K.x, W["jacket"], K.t)); a = a | grown(C.t, a, C.nw, 2) & ~bad & ~C.leaf; b = np.where(C.leaf, grown(C.ti, b, C.nw, 2), grown(C.ti, b, C.nw)) & ((C.behind != "") | (k != "tie"))
        if k == "jacket": c = C.xi[C.ti].mean(1); arm = np.isin(np.array(C.names)[C.fp], [n for n in C.names if n.startswith(ARMS)]); b &= C.leaf | np.where(arm, c[:, 2] < 1.27, (c[:, 2] < 1.20) | (np.abs(c[:, 0]) < .12))          # round the armhole nobody looks inside, and in a raised arm the lining would come through          # the margin leaves out what would come through the jacket
        keep[k], kin[k] = (tidy(C.t, ~tidy(C.t, ~q)) for q in (a, b))          # no crumbs, and no gap of a few faces either
    bag = Bag(PA, PT); SJ = Sculpt("jacket")
    for k, C in D.items():
        w = W[k]; fn = np.array(C.names)[C.fp]; iso = np.array(["%s/%s" % (C.name, n) for n in fn]); sl = np.isin(fn, [n for n in C.names if n.startswith(ARMS)]); two = k != "trousers"; name = {"jacket": lambda p: "sleeve_" + p[-1] if p.startswith("sleeve") else "jacket", "shirt": lambda p: "shirt" if p.startswith("front") else "collar", "cuffs": lambda p: p, "tie": lambda p: "tie", "trousers": lambda p: "trousers"}[k]; to = np.array([name(n) for n in fn])
        for p in dict.fromkeys(to):
            m = to == p; g = "Arms" if sl[m].any() else "Body"; o = keep[k] & m; i = kin[k] & m
            for s, e in ((o & ~C.leaf, ""), (o & C.leaf, ".in")): bag.add(p + e, g, C.x, C.n, w, C.t[s], C.uv[C.tri[s]], iso[s], own=True)
            b2 = C.behind != "" if two else np.zeros(len(C.t), bool)
            for s, e in ((i & b2 & C.leaf, ""), (i & b2 & ~C.leaf, ".in")): bag.add(p + e, g, C.xi, C.ni, w, C.ti[s], (C.uv * (-1, 1))[C.tri[s]][:, [0, 2, 1]], np.array(["%s/%s" % (C.name, n) for n in (C.behind[s] if two else [])]), own=True)
            s = i & ~b2; bag.add(p + ".in", g, C.xi, C.ni, w, C.ti[s], C.uv[C.tri[s]][:, [0, 2, 1]], iso[s])
        if two: e = np.sort(np.concatenate([C.t[keep[k] | kin[k]][:, q] for q in ([0, 1], [1, 2], [2, 0])]), 1); rim(bag, C, w, name, [q for q in OPEN[k] if inner_of(k, q[0])], dict.fromkeys(map(tuple, e.tolist()), True))
    for s in "lr": plate(bag, K, W["jacket"], SJ, "flap_" + s, "front_" + s, .024); plate(bag, K, W["jacket"], SJ, "jet_" + s, "front_" + s, .024)
    plate(bag, K, W["jacket"], SJ, "welt", "front_l", .020); hanky(bag, K, W["jacket"], SJ); wadding(bag, K, W["jacket"], SJ); socks(bag, BW, J, W["trousers"]); bag.merge(); atlas(bag); pickle.dump(bag.p, open(CACHE + "/garments.pkl", "wb")); ex = []
    for n, g, x, t, w in extra: u, i = np.unique(t, return_inverse=True); y = x[u].astype(float); t_ = i.reshape(-1, 3).astype(np.int32); m = tri_normals(y, t_); a, b = to_t(y, m, w[u], PA, PT); ex.append(dict(name=n, group=g, mat="skin" if n[:4] in ("head", "hand") else "cloth", x=y, n=m, W=w[u], t=t_, auv=np.full((len(t_), 3, 2), .5) + np.array([[0, 0], [1e-4, 0], [0, 1e-4]]), xt=a, nt=b))
    pickle.dump(ex, open(CACHE + "/garments_standin.pkl", "wb")); print("  triangles: " + ", ".join("%s %d" % (p["name"], len(p["t"])) for p in bag.p) + "  all %d" % sum(len(p["t"]) for p in bag.p)); join()
def join():
    """my parts with whatever the others have finished -> cache/game_garments.pkl, for looking and testing"""
    have = [w for w in ("head", "hair", "hands", "hard") if os.path.exists(CACHE + "/%s.pkl" % w)]; ex = pickle.load(open(CACHE + "/garments_standin.pkl", "rb")); ex = [p for p in ex if not (p["name"] == "head" and "head" in have) and not (p["name"][:4] == "hand" and "hands" in have) and not (p["name"] in ("shoe", "belt") and "hard" in have)]; pickle.dump(ex, open(CACHE + "/garments_extra.pkl", "wb"))
    subprocess.run([sys.executable, HERE + "/assemble.py", *have, "garments", *(["garments_extra"] if ex else []), "--out=" + CACHE + "/game_garments.pkl"])
# ---------------------------------------------------------------- texture layout: own rectangle (0, .24, 1, 1) of Cloth
REPACK = float(os.environ.get("REPACK", 0)); V0 = .24
def sharp(n):
    """texels per metre compared with the rest"""
    g, p = n.split("/")
    if p.startswith("lin_"): return .55
    if g == "trousers": return .84 if p != "band" else .7
    if g == "socks": return .55
    if g == "tie": return 1.25 if not p.endswith("_in") else .6
    if p.startswith("cuff_") or p == "collar" and g == "shirt" or p in ("stand", "handkerchief", "handkerchief_2", "wadding"): return 1.15
    if g == "shirt": return 1.
    return dict(undercollar=.7).get(p, 1.10 if p.startswith(("lapel", "collar", "flap", "welt", "jet", "front")) else 1.)
class _Sharp(dict):
    def get(self, n, d=1.): return sharp(n)
SHARP = _Sharp()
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
    names = list(isl); tr = [np.concatenate(isl[n]) * SHARP.get(n, 1.) for n in names]; H = int(np.floor((1 - V0) * G)); f = CACHE + "/garments_order.pkl"; order = pickle.load(open(f, "rb")) if os.path.exists(f) else 0
    if REPACK:          # which order of laying the islands down wastes least, tried on a coarse grid; kept for the next runs
        g = 256; h = int(np.floor((1 - V0) * g)); s = best = 80.; order = 0; t0 = time.time()
        for o in range(400):
            while attempt(tr, s * 1.012, g, h, pad * g / G, o): s *= 1.012; order = o
            if time.time() - t0 > REPACK: break
        pickle.dump(order, open(f, "wb")); print("  order %d of %d, %.0f" % (order, o, s))
    lo, hi, best = 120., 390., None
    for _ in range(9):
        s = (lo + hi) / 2; r = attempt(tr, s, G, H, pad, order)
        if r: best = (s, r); lo = s
        else: hi = s
    s, (pl, fill) = best; M = {}
    for n, (r, x, y) in zip(names, pl): c, q = [(1, 0), (0, 1), (-1, 0), (0, -1)][r]; k = s * SHARP.get(n, 1.); M[n] = np.array([[c * k, -q * k, x], [q * k, c * k, y + V0 * G + .5]]) / G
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
RELIEF = dict(jacket=.72, trousers=.72, shirt=.85)          # how much of the painted fine relief stays: it was made strong for the pictures and would sparkle in motion at 2048
def bake(R=4096):
    """colours are copied, normals turned into the light mesh's frame, texel by texel over the shared pattern. An island is baked for its outside; where only the inside is kept that one fills in, with its frame turned round"""
    P = pickle.load(open(CACHE + "/garments.pkl", "rb")); Tan = np.load(CACHE + "/tangents_garments_t.npz"); PA, PT = a_pose(), t_pose(); H = int(np.ceil((1 - V0) * R)); C_, N_, M_ = np.zeros((H, R, 4), np.uint8), np.zeros((H, R, 3), np.uint8), np.zeros((H, R, 4), np.uint8); own = np.zeros((H, R), bool); C_[..., 3] = 255; N_[:] = (255, 128, 128); M_[..., 1] = 255; F = {}
    for i, p in enumerate(P):
        if p["name"].endswith(".rim"): continue          # lies on the texels along the edge
        q = Tan[str(i)]; Mx = blend(p["W"], PA, PT)[0][p["t"]]; T = unit(np.einsum("tcij,tcj->tci", Mx, q[..., :3])); n = p["n"][p["t"]]; s = q[..., 6:7]; inn = p["name"].endswith(".in") and not p.get("own")
        if inn: n, s = -n, -s
        for l in np.unique(p["isl"]): m = p["isl"] == l; F.setdefault(l, []).append((inn, p["auv"][m], np.concatenate([n[m], T[m], s[m]], -1), p["M"][l]))
    err = []
    for nm in ALLG:
        S = Sculpt(nm)
        if nm == "jacket": pits = np.array([max(S.co[S.wid[S.pid == S.names.index("side_" + e)]], key=lambda v: v[2]) for e in "lr"]); S.calm = np.maximum(S.calm, .8 * ss((.13 - cKDTree(pits).query(S.co)[0]) / .08))          # a hanging arm shades its pit by itself, a raised one shall not show a black spot
        src = {k: cv2.imread("%s/%s_%s.png" % (TEX, TEXN[nm], k), cv2.IMREAD_UNCHANGED) for k in ("BaseColor", "Normal", "MOS")}; Rs = src["Normal"].shape[0]; T, B = uv_tangents(S.co, S.t, S.own[S.pt]); fine = RELIEF.get(nm, 1.)
        for l in [q for q in F if q.startswith(nm + "/")]:
            f = sorted(F[l], key=lambda q: q[0], reverse=True); U = np.concatenate([q[1] for q in f]); A = np.concatenate([q[2] for q in f]); M = f[0][3]; w = Window(U, R); a, tid = w.draw(U, A); cov = tid >= 0; at = w.places()[cov]; q = (at - M[:, 2]) @ np.linalg.inv(M[:, :2]).T; Nl, Tl, sg = a[cov][:, :3].astype(float), a[cov][:, 3:6].astype(float), np.sign(a[cov][:, 6])
            i = S.names.index(l.split("/")[1]); k = S.pid[S.pt[:, 0]] == i; Us = (S.uv @ M[:, :2].T + M[:, 2])[S.pt[k]]; lo, hi = U.reshape(-1, 2).min(0) - .006, U.reshape(-1, 2).max(0) + .006; z = ((Us.max(1) > lo) & (Us.min(1) < hi)).all(1); b, bt = w.draw(Us[z], np.concatenate([S.n, T * 1e4, B * 1e4], 1)[S.t[k][z]]); hit = bt[cov] >= 0; b = b[cov].astype(float); Ns = unit(b[:, :3]); Ts = unit(b[:, 3:6] - Ns * (b[:, 3:6] * Ns).sum(1, keepdims=True)); Bs = np.cross(Ns, Ts); Bs *= np.sign((Bs * b[:, 6:]).sum(1, keepdims=True)); mo = S.M[i]; pq = q @ mo[:, :2].T + mo[:, 2]; per = np.sqrt(abs(np.linalg.det(mo[:, :2])) / abs(np.linalg.det(M[:, :2]))) * Rs / R          # sculpt texels per own texel
            J = mo[:, :2] @ np.linalg.inv(M[:, :2]) * Rs / R; off = [(-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)] if per > 1.1 else [(0, 0)]; col, no, mos = 0, 0, 0
            for o_ in off:
                e = J @ np.array(o_); px = (pq[:, 0] * Rs - .5 + e[0]).astype(np.float32), ((1 - pq[:, 1]) * Rs - .5 - e[1]).astype(np.float32); wd = 8192; m = len(q); h = -(-m // wd); fold = lambda v: np.pad(v, (0, h * wd - m)).reshape(h, wd); g = lambda im: cv2.remap(im, fold(px[0]), fold(px[1]), cv2.INTER_LINEAR).reshape(h * wd, -1)[:m].astype(float); col = col + g(src["BaseColor"][..., :3]) / len(off); no = no + g(src["Normal"][..., :3])[:, ::-1] / len(off); mos = mos + g(src["MOS"]) / len(off)
            if "handkerchief" in l:          # so small that the threads only leave spots, and both sides share texels: plain cotton, its shape comes from the mesh
                col = np.repeat(np.median(col, 0)[None], len(col), 0); mos = np.repeat(np.median(mos, 0)[None], len(mos), 0); mos[:, 1] = 235; no = np.tile([127.5, 127.5, 255.], (len(no), 1)); hit = np.zeros(len(no), bool)
            if nm == "jacket":          # where the sculpt was unfolded the shadow of the fold goes as well
                ca = w.draw(Us[z], np.repeat(S.calm[S.t[k][z]][..., None], 3, 2))[0][cov][:, 0].astype(float) * hit; was = np.clip((mos[:, 1] / 255 - .18) / .82, 0, 1); ao = was + (np.maximum(was, .80) - was) * ca; lit = lambda v: .5 + .5 * np.clip(1.12 * v, 0, 1); col = col * (lit(ao) / lit(was))[:, None]; mos[:, 1] = 255 * (.18 + .82 * ao)
            no = no / 127.5 - 1; no[:, :2] *= fine; Nw = unit(no[:, :1] * Ts + no[:, 1:2] * Bs + no[:, 2:3] * Ns); Nw = np.where(hit[:, None], Nw, Nl); ts = to_ts(Nw, unit(Nl), unit(Tl), sg); err.append((l, per, 1 - hit.mean(), np.degrees(np.arccos(np.clip((unit(Nl) * Ns).sum(1)[hit] if hit.any() else np.ones(1), -1, 1)))))
            y, x = np.nonzero(cov); yy, xx = y + w.y0, x + w.x0; ok = (yy < H - 3) & (yy >= 3) & (xx >= 3) & (xx < R - 3); ij = np.nonzero(ok)[0]; yy, xx = yy[ok], xx[ok]; q8 = lambda v: np.clip(v + .5, 0, 255).astype(np.uint8); C_[yy, xx, :3] = q8(col)[ij]; N_[yy, xx] = q8((ts[:, ::-1] * .5 + .5) * 255)[ij]; M_[yy, xx] = q8(mos)[ij]; own[yy, xx] = True
    y, x = np.nonzero(own); d, lab = cv2.distanceTransformWithLabels((~own).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); j = np.zeros(lab.max() + 1, np.int64); j[lab[y, x]] = np.arange(len(y)); near = (d <= 13) & (d > 0); near[:3] = near[-3:] = False; near[:, :3] = near[:, -3:] = False; k = j[lab[near]]          # round every island 13 texels of its own edge; where two are closer they meet half way
    for a in (C_, N_, M_): a[near] = a[y[k], x[k]]
    own |= near; os.makedirs(PART, exist_ok=True)
    for k, a in (("BaseColor", C_), ("Normal", N_), ("MetallicOcclusionSmoothness", M_), ("mask", own * np.uint8(255))): z = np.zeros((R, R) + a.shape[2:], np.uint8); z[:H] = a; cv2.imwrite(PART + "/garments_Cloth_%s.png" % k, z, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    for l, per, mi, an in err: print("  %-22s %.2f sculpt texels per texel, %.2f%% beside the sculpt, light and sculpted normal %.0f degrees apart at the median, %.0f at 99%%" % (l, per, 100 * mi, *np.percentile(an, [50, 99])))
    print("  %.0f%% of the rectangle filled" % (100 * own.mean()))
# ---------------------------------------------------------------- what the grips need to know
def measure():
    """radii round the bones that hold 80 % of the points of the clothes, A-pose, metres"""
    P = pickle.load(open(CACHE + "/garments.pkl", "rb")); A = a_pose().heads; P = [p for p in P if not p["name"].endswith((".in", ".rim"))]; W = np.concatenate([p["W"] for p in P]); x = np.concatenate([p["x"] for p in P]); out = {}
    for n, a, b in (("upper arm", "Arm", "ForeArm"), ("forearm", "ForeArm", "Hand"), ("thigh", "UpLeg", "Leg"), ("shin", "Leg", "Foot")):
        r = []
        for s in ("Left", "Right"): h, t = A["mixamorig:" + s + a], A["mixamorig:" + s + b]; d = unit(t - h); m = W[:, IX[s + a]] > .5; q = x[m] - h; u = q @ d / np.linalg.norm(t - h); q = q[(u > .1) & (u < .9)]; r.append(np.percentile(np.linalg.norm(q - (q @ d)[:, None] * d, axis=1), 80))
        out[n] = r; print("  %-9s left %.3f right %.3f" % (n, *r))
    return out
