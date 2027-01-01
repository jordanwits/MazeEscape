"""Second half of garments.py: bone weights, what of the clothes can be seen at all, inner sides, rims and zip tapes, belt loops, texture layout, bake, measurements. Started by garments.py (after ../../nurse/game/garments_parts.py)."""
import os, sys, time, pickle, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; sys.path[:0] = [HERE, ROOT, ROOT + "/kit"]
import cv2
from garments import *
import poses, wrist
cv2.setNumThreads(2); IC = {b: i for i, b in enumerate(NAMES)}
FADE, HANG, PIT, CALM = (.03, .14), .08, .08, .03          # metres, see the Drifter's game.py
PULL = (.000, .060, .55)                                   # the shirt's front: how far from the sleeve seam an arm still pulls at it, and how much of the shoulder's pull stays
BELT = (-.171, .985, .305)                                 # the belt line: y and z in front, rise towards the back
BELLY = (.000, .125)                                       # height above the belt line up to which everything stays with the hips, and from which on the spine has it all
REST = (.985, 1.060, .025)                                 # the vest's hem goes along with the jeans below the first height, not at all above the second; metres over which that is evened out
HOLE = .60                                                 # share of the arm's pull the vest keeps round its armholes
LAP = (.10, .985, 1.110)                                   # the vest's front corners ride up on a lifted thigh: share of the thigh at the hem, from which height down it is all there, from which up nothing
GROIN = (.806, .075, .875, .090)                           # middle and half width of the bend between hips and thigh: in front (at the fly, higher towards the side), at the side
MOVES = ["idle", "walk", "walk3", "run", "run3", "crouch", "swing", "swing3", "sneak", "side", "stand", "carry", "reach"]
THICK = dict(undershirt=.0012, shirt=.0014, jeans=.0014)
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
def boot():
    """the boots' coarse shape with the weights of the nearest skin of foot and lower leg"""
    q = np.load(ROOT + "/cache/boots_a.npz"); return q["co"].astype(float), q["tris"]
def shin_weights(x, BW):
    """of the nearest skin, each leg by itself; toes count as foot"""
    W = np.zeros((len(x), len(NAMES)))
    for s, m in (("Left", x[:, 0] > 0), ("Right", x[:, 0] <= 0)):
        if m.any(): W[m] = BW(x[m], [s + "Leg", s + "Foot", s + "ToeBase"])
        W[:, IX[s + "Foot"]] += W[:, IX[s + "ToeBase"]]; W[:, IX[s + "ToeBase"]] = 0
    return W
def jeans_weights(C, P, BW):
    """Drawn, not copied: band and belt line stay with the hips, fly and seat seam take an equal, small share of both thighs; the bend at the groin is 12 cm wide in front, 17 cm behind, and begins 3 cm below the belt; the knee bends over 16 cm; the hem goes with the boot"""
    x = C.x; y, z = x[:, 1], x[:, 2]; ax = np.abs(x[:, 0]); H = {k.replace("mixamorig:", ""): np.array(v) for k, v in P.heads.items()}; W = np.zeros((C.nw, len(NAMES))); up = H["LeftUpLeg"][2] - .966; L, cnt = np.zeros(C.nw), np.zeros(C.nw)
    for n in C.names:
        i = C.ids(n); q = (x[i, 0] > 0) * 1. if n == "band" else float(n.endswith("_l")); w = .01 if n == "band" else 1.; L[i] += q * w; cnt[i] += w
    L = L / cnt; legs = C.mask("front", "back"); mid = np.zeros(C.nw, bool); [mid.__setitem__(C.wid[C.edges[(n, "rise")]], True) for n in LEGS]; seam = np.nonzero(mid)[0]; L[mid] = .5; dc = cKDTree(x[seam]).query(x)[0]; low = seam[z[seam] < z[seam].min() + .07]; dl = cKDTree(x[low]).query(x)[0]; other = .5 * (1 - ss(dc / .085)); left = np.where(L > .5, 1 - other, other); left[seam] = .5
    fr = ss((.045 - y) / .11); out = ss((ax - .150) / .05); zc = fr * (GROIN[0] + .42 * ax) + (1 - fr) * (.880 + .26 * ax); hw = fr * GROIN[1] + (1 - fr) * .085; zc = zc + (GROIN[2] - zc) * out + up; hw = hw + (GROIN[3] - hw) * out; th = ss((zc + hw - z) / (2 * hw)); th *= .40 + .60 * ss(dl / .105); th *= ss((-.030 - above(x)) / .085) * legs
    for s, sh in (("Left", left), ("Right", 1 - left)): k = H[s + "Leg"]; back = ss((y - k[1]) / .05); kn = ss((k[2] + .080 - .010 * back - z) / .160); W[:, IX[s + "UpLeg"]] = th * sh * (1 - kn); W[:, IX[s + "Leg"]] = th * sh * kn
    W[:, IX["Hips"]] = 1 - W.sum(1); W = norm(C.smooth(W, 3)); bx, bt = boot(); f, b, d = kit.BVH(bx, bt).closest(x); V = shin_weights(np.einsum("nk,nkj->nj", b, bx[bt[f]]), BW); a = ss((.215 - z) / .105) * ss((.085 - d) / .03); W = W + (V - W) * a[:, None]; W = np.where((z < .30)[:, None], C.smooth(W, 4), W); return norm(W)
def weights(D, P):
    """(n, 52) for every garment. The shirt is the master of the trunk: undershirt, vest and the jeans' waist follow it"""
    man = Mannequin(boots=0); BW = BodyWeights(man, P); U, S, V, J = (D[n] for n in ALLG); tt = S.t[~np.isin(S.fp, [i for i, n in enumerate(S.names) if n.startswith(ARMS + ("collar",))])]
    WS = simple(chest(S, spread(S, simple(belted(S, hang(S, armfade(S, torso(S, BW), *FADE), HANG)))))); cu = S.mask("cuff")
    for s in "lr": i = S.ids("cuff_" + s); WS[i] = wrist.cuff_weights(S.x[i], SIDE[s])
    WS = norm(S.smooth(WS, 4, (cKDTree(S.x[cu]).query(S.x)[0] < .07) & ~cu)); co = S.mask("collar"); q = near_on(S.x, S.x, tt, WS)[0]; WS[co] = q[co]; WS = norm(S.smooth(WS, S.steps(.02), co)); WJ = jeans_weights(J, P, BW)
    WV, _ = near_on(V.x, S.x, tt, WS); WV = norm(V.smooth(WV, V.steps(.025)))          # the vest lies on the shirt; its armholes give way to the arm only a little
    for s in ("Left", "Right"):
        for b in ("Arm", "ForeArm", "Hand"): j = IX[s + b]; lost = WV[:, j] * (1 - HOLE); WV[:, j] -= lost; WV[:, IX[s + "Shoulder"]] += .5 * lost; WV[:, IX["Spine2"]] += .5 * lost
    WV = simple(WV); a = ss((REST[1] - V.x[:, 2]) / (REST[1] - REST[0])); WV = norm(V.smooth(WV + (near_on(V.x, J.x, J.t, WJ)[0] - WV) * a[:, None], V.steps(REST[2]))); x, y, z = V.x.T; k = LAP[0] * ss((LAP[2] - z) / (LAP[2] - LAP[1])) * ss((.04 - y) / .12) * ss((np.abs(x) - .04) / .12); WV *= 1 - k[:, None]; WV[:, IX["LeftUpLeg"]] += k * (x > 0); WV[:, IX["RightUpLeg"]] += k * (x < 0); WU = norm(U.smooth(near_on(U.x, S.x, tt, WS)[0], U.steps(.03)))
    return dict(undershirt=limit(WU), shirt=limit(WS), vest=limit(WV), jeans=limit(WJ), lining=limit(near_on(D["lining"].x, V.x, V.t, limit(WV))[0])), man, BW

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
def rim(bag, C, W, I, WI):
    """closes the thickness of the padding along the open edges with half a roll; the zip tapes stand out of the rolled front edges, seen from both sides"""
    tape = {}
    for p, e in OPEN["vest"]:
        i = C.edges[(p, e)]; w = C.wid[i]; q = C.uv[i]; tg = unit(np.gradient(q, axis=0)); inn = np.c_[-tg[:, 1], tg[:, 0]]; wi = I.wid[I.edges[(p, e)]]; a, b = C.x[w], I.x[wi]; m_, h = (a + b) / 2, (a - b) / 2; r = np.linalg.norm(h, axis=1, keepdims=True); T = unit(np.gradient(a, axis=0)); o = unit(np.cross(T, h)); o *= np.sign((o * (a - C.at(p, q + inn * .006, C.x)[0])).sum()); n = h / np.maximum(r, 1e-6); k = len(i); j = np.arange(k - 1); X = np.r_[a, m_ + o * r * 1.05, b]; N = np.r_[unit(o + 1.2 * n), o, unit(o - 1.2 * n)]; U = np.r_[q, q + inn * .0022, q + inn * .0044]; t = np.concatenate([f for c in (0, k) for f in (np.c_[j + c, j + c + k, j + c + k + 1], np.c_[j + c, j + c + k + 1, j + c + 1])])
        if (np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]) * N[t[:, 0]]).sum() < 0: t = t[:, [0, 2, 1]]
        bag.add("vest.rim", "Body", X, N, np.r_[W[w], (W[w] + WI[wi]) / 2, WI[wi]], t, U[t], ["vest/" + p] * len(t))
        if e == "front" or e.startswith("end"): tape.setdefault(e[-1] if e != "front" else p[-1], []).append((m_, w, C.x[w][:, 2]))
    S = Sculpt("vest")
    for s, v in tape.items():          # along the front edge and up the collar's end
        m_, w = (np.concatenate([q[k] for q in v]) for k in (0, 1)); z = S.edge("zip_" + s, "zip"); l = z[:, 1]; c = S.at("zip_" + s, np.c_[np.full(400, .0108), np.linspace(l.min(), l.max(), 400)])[0]; d, i = cKDTree(c).query(m_); u = np.linspace(l.min(), l.max(), 400)[i]; o = np.argsort(u); u, w = u[o], w[o]; keep = np.r_[True, np.diff(u) > .006]; u, w = u[keep], w[keep]; u = np.r_[l.min(), u[(u > l.min() + .005) & (u < l.max() - .005)], l.max()]; w = w[np.abs(cKDTree(c).query(C.x[w])[1][None] * (l.max() - l.min()) / 399 + l.min() - u[:, None]).argmin(1)]; k = len(u); j = np.arange(k - 1)
        for a, b in ((.0006, .0108), (.0108, .0210)):
            X = np.concatenate([S.at("zip_" + s, np.c_[np.full(k, y), u])[0] for y in (a, b)]); U = np.r_[np.c_[np.full(k, a), u], np.c_[np.full(k, b), u]]; n = np.tile(S.at("zip_" + s, np.c_[np.full(k, (a + b) / 2), u])[1], (2, 1)); t = np.r_[np.c_[j, j + k, j + k + 1], np.c_[j, j + k + 1, j + 1]]
            if (np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]) * n[t[:, 0]]).sum() < 0: t = t[:, [0, 2, 1]]
            bag.add("vest.tape", "Body", X, n, np.r_[W[w], W[w]], t, U[t], ["vest/zip_" + s] * len(t))
def loops(bag, J, WJ):
    """the five belt loops, folded strips over the belt. A rim by name: they lie on the belt although the jeans lie under it"""
    S = Sculpt("jeans")
    for k in range(1, 6):
        p = "loop_%d" % k; q = S.uv[S.pid == S.names.index(p)]; lo, hi = q.min(0), q.max(0); u = np.array([lo[0], lo[0] + .0024, hi[0] - .0024, hi[0]]); v = lo[1] + np.array([0, .005, .0105, .0165, .030, .045, .051, .0555, 99]); v[-1] = hi[1]; v = v[v <= hi[1]]; n, m = len(v), len(u); Q = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2); x, nn = S.at(p, Q); i = np.arange(n * m).reshape(n, m); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); t = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
        if (np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]) * nn[t[:, 0]]).sum() < 0: t = t[:, [0, 2, 1]]
        w = near_on(x, J.x, J.t, WJ)[0].reshape(n, m, -1); w = np.repeat(w.mean(1, keepdims=True), m, 1).reshape(n * m, -1); bag.add("jeans.loops.rim", "Body", x, nn, w, t, Q[t], ["jeans/" + p] * len(t), own=True)
def stand_ins(man, P, BW, J, WJ):
    """rough boots, belt, neck from what is there, for tests while the other builders' parts are missing. Never part of the game mesh"""
    x, t = man.at(P), man.t; W = limit(man.W); zf = x[t].mean(1); bx, bt = boot(); q = np.load(ROOT + "/cache/final/belt_leather.npz"); gx, gt = q["co"].astype(float), q["tris"]; head = (zf[:, 2] > 1.44 + 1.0 * np.abs(zf[:, 0])) & (np.abs(zf[:, 0]) < .13) | (zf[:, 2] > 1.60)
    throat = (zf[:, 2] > 1.30) & (np.abs(zf[:, 0]) < .12) & (zf[:, 1] < -.05); return [("boot", "Body", bx, bt, limit(shin_weights(bx, BW))), ("belt", "Body", gx, gt, limit(near_on(gx, J.x, J.t, WJ)[0])), ("head", "Head", x, t[head | throat], W)]
def parts():
    PA, PT = a_pose(), t_pose(); D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; W, man, BW = weights(D, PA); U, S, V, J = (D[n] for n in ALLG); I = D["lining"]; mv = Moves(PA, PT); extra = stand_ins(man, PA, BW, J, W["jeans"]); bx = man.at(PA); hand = np.zeros(len(man.t), bool); zf = bx[man.t].mean(1)
    for s in ("Left", "Right"): hand |= (wrist.along(zf, s) > -.02) & (np.sign(zf[:, 0]) == (1 if s == "Left" else -1)) & (np.abs(zf[:, 0]) > .45)
    solid = [(bx - kit.vertex_normals(bx, man.t) * .005, limit(man.W), man.t[~hand]), (extra[0][2], extra[0][4], extra[0][3]), (extra[1][2], extra[1][4], extra[1][3])]; t0 = time.time()          # the bare body fills the clothes here: what lies behind it nobody can look at
    xi, ti = {}, dict(vest=I.t[:, [0, 2, 1]])
    for n in ("shirt", "jeans"): xi[n], ti[n] = inner(D[n], THICK[n], True)
    seen_ = CACHE + "/garments_seen.pkl"; quick = os.environ.get("QUICK") and os.path.exists(seen_)
    if quick: v = pickle.load(open(seen_, "rb"))
    else: v = visible(mv, [(S.x, W["shirt"], S.t), (xi["shirt"], W["shirt"], ti["shirt"]), (J.x, W["jeans"], J.t), (xi["jeans"], W["jeans"], ti["jeans"]), (I.x, W["lining"], ti["vest"])], [(V.x, W["vest"], V.t)] + solid, (.0015, .015, .0015, .012, .010), cover=(0,), covered=(0, 1, 2)); pickle.dump(v, open(seen_, "wb"))
    print("  seen: " + ", ".join("%s %d of %d" % (n, a.sum(), len(a)) for n, a in zip(("shirt", "its inside", "jeans", "their inside", "vest's lining"), v)) + "  %.0fs" % (time.time() - t0), flush=True)
    sl = np.isin(S.fp, [i for i, n in enumerate(S.names) if n.startswith(ARMS)]); up = np.isin(S.fp, [i for i, n in enumerate(S.names) if n.startswith("sleeve")]); poke = through(mv, (S.x, W["shirt"], S.t), (V.x, W["vest"], V.t)); pokej = through(mv, (J.x, W["jeans"], J.t), (V.x, W["vest"], V.t))          # the margin leaves out what would come through the vest
    keep = dict(shirt=v[0] | grown(S.t, v[0], S.nw, 2) & ~poke, shirti=grown(ti["shirt"], v[1], S.nw) & ~(up & (S.uv[S.tri][:, :, 1].mean(1) > .05)), jeans=v[2] | grown(J.t, v[2], J.nw, 2) & ~pokej, jeansi=grown(ti["jeans"], v[3], J.nw), vesti=grown(ti["vest"], v[4], I.nw))
    for k, C in dict(shirt=S, shirti=S, jeans=J, jeansi=J, vesti=I).items(): keep[k] = tidy(C.t, ~tidy(C.t, ~keep[k]))          # no crumbs, and no gap of a few faces either
    bag = Bag(PA, PT); nm = lambda C, pre="": np.array(["%s/%s%s" % (C.name, pre, C.names[i]) for i in C.fp]); bag.add("undershirt", "Body", U.x, U.n, W["undershirt"], U.t, U.uv[U.tri], nm(U))
    for C in (S, V, J):
        w = W[C.name]; k = keep.get(C.name, np.ones(len(C.t), bool)); ki = keep.get(C.name + "i"); side = [(C.name, "Body", np.ones(len(C.t), bool))]
        if C is S: l_ = np.isin(C.fp, [i for i, n in enumerate(C.names) if n in ("sleeve_l", "cuff_l")]); side = [("shirt", "Body", ~sl), ("sleeve_l", "Arms", l_), ("sleeve_r", "Arms", sl & ~l_)]
        for name, g, m in side:
            bag.add(name, g, C.x, C.n, w, C.t[k & m], C.uv[C.tri[k & m]], nm(C)[k & m], own=True)
            if C is V: bag.add("vest.in", g, I.x, -I.n, W["lining"], ti["vest"][ki], I.uv[I.tri[ki]][:, [0, 2, 1]], nm(I, "lin_")[ki], own=True)
            else: bag.add(name + ".in", g, xi[C.name], -C.n, w, ti[C.name][ki & m], C.uv[C.tri[ki & m]][:, [0, 2, 1]], nm(C)[ki & m])
    rim(bag, V, W["vest"], I, W["lining"]); loops(bag, J, W["jeans"]); bag.merge(); atlas(bag); pickle.dump(bag.p, open(CACHE + "/garments.pkl", "wb")); ex = []
    for n, g, x, t, w in extra: u, i = np.unique(t, return_inverse=True); y = x[u].astype(float); t_ = i.reshape(-1, 3).astype(np.int32); m = tri_normals(y, t_); a, b = to_t(y, m, w[u], PA, PT); ex.append(dict(name=n, group=g, mat="skin" if n == "head" else "cloth", x=y, n=m, W=w[u], t=t_, auv=np.full((len(t_), 3, 2), .5) + np.array([[0, 0], [1e-4, 0], [0, 1e-4]]), xt=a, nt=b))
    pickle.dump(ex, open(CACHE + "/garments_standin.pkl", "wb")); tot = {}
    for p in bag.p: tot[p["name"]] = tot.get(p["name"], 0) + len(p["t"])
    print("  triangles: " + ", ".join("%s %d" % q for q in tot.items()) + "  all %d" % sum(tot.values())); join()
def join():
    """my parts with whatever the others have finished -> cache/game_garments.pkl, for looking and testing"""
    have = [w for w in ("head", "hair", "hands", "hard") if os.path.exists(CACHE + "/%s.pkl" % w)]; ex = pickle.load(open(CACHE + "/garments_standin.pkl", "rb")); ex = [p for p in ex if not (p["name"] == "head" and "head" in have) and not (p["name"] != "head" and "hard" in have)]; pickle.dump(ex, open(CACHE + "/garments_extra.pkl", "wb"))
    subprocess.run([sys.executable, HERE + "/assemble.py", *have, "garments", *(["garments_extra"] if ex else []), "--out=" + CACHE + "/game_garments.pkl"])
# ---------------------------------------------------------------- texture layout: own rectangle (0, .30, 1, 1) of Cloth
REPACK = float(os.environ.get("REPACK", 0)); V0 = .30; SHARP = {"undershirt/undershirt": .8, "undershirt/neckband": .8, "vest/lin_front_l": .7, "vest/lin_front_r": .7, "vest/lin_back": .6, "vest/lin_collar": .8, "jeans/band": .7}          # texels per metre compared with the rest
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
def bake(R=4096):
    """colours are copied, normals turned into the light mesh's frame, texel by texel over the shared pattern. An island is baked for its outside; where only the inside is kept that one fills in, with its frame turned round"""
    P = pickle.load(open(CACHE + "/garments.pkl", "rb")); Tan = np.load(CACHE + "/tangents_garments_t.npz"); PA, PT = a_pose(), t_pose(); H = int(np.ceil((1 - V0) * R)); C_, N_, M_ = np.zeros((H, R, 4), np.uint8), np.zeros((H, R, 3), np.uint8), np.zeros((H, R, 4), np.uint8); own = np.zeros((H, R), bool); C_[..., 3] = 255; N_[:] = (255, 128, 128); M_[..., 1] = 255; F = {}
    for i, p in enumerate(P):
        if p["name"] == "vest.rim": continue          # lies on the texels along the shell's edge
        q = Tan[str(i)]; Mx = blend(p["W"], PA, PT)[0][p["t"]]; T = unit(np.einsum("tcij,tcj->tci", Mx, q[..., :3])); n = p["n"][p["t"]]; s = q[..., 6:7]; inn = p["name"].endswith(".in") and not p.get("own")
        if inn: n, s = -n, -s
        for l in np.unique(p["isl"]): m = p["isl"] == l; F.setdefault(l, []).append((inn, p["auv"][m], np.concatenate([n[m], T[m], s[m]], -1), p["M"][l]))
    err = []
    for nm in ALLG:
        S = Sculpt(nm); src = {k: cv2.imread("%s/%s_%s.png" % (TEX, TEXN[nm], k), cv2.IMREAD_UNCHANGED) for k in ("BaseColor", "Normal", "MOS")}; Rs = src["Normal"].shape[0]; T, B = uv_tangents(S.co, S.t, S.own[S.pt])
        for l in [q for q in F if q.startswith(nm + "/")]:
            f = sorted(F[l], key=lambda q: q[0], reverse=True); U = np.concatenate([q[1] for q in f]); A = np.concatenate([q[2] for q in f]); M = f[0][3]; w = Window(U, R); a, tid = w.draw(U, A); cov = tid >= 0; at = w.places()[cov]; q = (at - M[:, 2]) @ np.linalg.inv(M[:, :2]).T; Nl, Tl, sg = a[cov][:, :3].astype(float), a[cov][:, 3:6].astype(float), np.sign(a[cov][:, 6])
            i = S.names.index(l.split("/")[1]); k = S.pid[S.pt[:, 0]] == i; Us = (S.uv @ M[:, :2].T + M[:, 2])[S.pt[k]]; lo, hi = U.reshape(-1, 2).min(0) - .006, U.reshape(-1, 2).max(0) + .006; z = ((Us.max(1) > lo) & (Us.min(1) < hi)).all(1); b, bt = w.draw(Us[z], np.concatenate([S.n, T * 1e4, B * 1e4], 1)[S.t[k][z]]); hit = bt[cov] >= 0; b = b[cov].astype(float); Ns = unit(b[:, :3]); Ts = unit(b[:, 3:6] - Ns * (b[:, 3:6] * Ns).sum(1, keepdims=True)); Bs = np.cross(Ns, Ts); Bs *= np.sign((Bs * b[:, 6:]).sum(1, keepdims=True)); mo = S.M[i]; pq = q @ mo[:, :2].T + mo[:, 2]; per = np.sqrt(abs(np.linalg.det(mo[:, :2])) / abs(np.linalg.det(M[:, :2]))) * Rs / R          # sculpt texels per own texel
            J = mo[:, :2] @ np.linalg.inv(M[:, :2]) * Rs / R; off = [(-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)] if per > 1.1 else [(0, 0)]; col, no, mos = 0, 0, 0
            for o_ in off:
                e = J @ np.array(o_); px = (pq[:, 0] * Rs - .5 + e[0]).astype(np.float32), ((1 - pq[:, 1]) * Rs - .5 - e[1]).astype(np.float32); wd = 8192; m = len(q); h = -(-m // wd); fold = lambda v: np.pad(v, (0, h * wd - m)).reshape(h, wd); g = lambda im: cv2.remap(im, fold(px[0]), fold(px[1]), cv2.INTER_LINEAR).reshape(h * wd, -1)[:m].astype(float); col = col + g(src["BaseColor"][..., :3]) / len(off); no = no + g(src["Normal"][..., :3])[:, ::-1] / len(off); mos = mos + g(src["MOS"]) / len(off)
            no = no / 127.5 - 1; Nw = unit(no[:, :1] * Ts + no[:, 1:2] * Bs + no[:, 2:3] * Ns); Nw = np.where(hit[:, None], Nw, Nl); ts = to_ts(Nw, unit(Nl), unit(Tl), sg); err.append((l, per, 1 - hit.mean(), np.degrees(np.arccos(np.clip((unit(Nl) * Ns).sum(1)[hit], -1, 1)))))
            y, x = np.nonzero(cov); d, lab = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); j = np.zeros(lab.max() + 1, np.int64); j[lab[y, x]] = np.arange(len(y)); near = d <= 13; ij = j[lab[near]]; yy, xx = np.nonzero(near); yy, xx = yy + w.y0, xx + w.x0; ok = (yy < H - 3) & (yy >= 3) & (xx >= 3) & (xx < R - 3); first = d[near] == 0; ok &= first | ~own[np.minimum(yy, H - 1), xx]; yy, xx, ij = yy[ok], xx[ok], ij[ok]; q8 = lambda v: np.clip(v + .5, 0, 255).astype(np.uint8); C_[yy, xx, :3] = q8(col)[ij]; N_[yy, xx] = q8((ts[:, ::-1] * .5 + .5) * 255)[ij]; M_[yy, xx] = q8(mos)[ij]; own[yy, xx] = True
    os.makedirs(PART, exist_ok=True)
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
