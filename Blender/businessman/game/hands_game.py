"""His light hands: hand_l and hand_r for the game mesh, from the sculpt (../hands.py, ../hand_skin.py), built like the trucker's (../../trucker/game/hands_game.py), the nurse's and the Drifter's: the base body's own quads, big where the hand is smooth, small
where it bends or has fine shapes, points straight off the sculpt, the unwrap of final/hands_skin.npz moved island by island into the Skin atlas.
   python hands_game.py mesh      cache/hands.pkl, and cache/game_hands_only.pkl with its tangents (through Blender) for the bake
   python hands_game.py bake      ../../textures/businessman/game/part/hands_Skin_*.png (after mesh)
   python hands_game.py measure   numbers for the grips
See ../GAME.md."""
import os, sys, pickle, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
GAME = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [GAME, GAME + "/..", GAME + "/../kit"]
import numpy as np, cv2, scipy.sparse as sp, scipy.sparse.linalg as sl
from game_base import *
import kit, hands as HA, tailor
from wrist import along, wrist_share, THUMB
cv2.setNumThreads(2)
HIM = GAME + "/.."; TEX = HIM + "/../textures/businessman"; PART = TEX + "/game/part"; ONLY = "_hands_only"
RECT = (.70, 0., 1., 1.); R = 4096          # the hands' part of the Skin atlas
START = -.046                               # metres past the wrist joint where the skin begins, inside the cuff: his shirt cuff ends 2 mm BEFORE the joint (the trucker's reaches 39 to 57 mm past it), so the whole wrist is bare
PULL = (THUMB, .025, .054)                  # metres past the wrist joint: where the thumb begins to pull at the skin, over how long its pull grows, and up to where it is evened out. The watch strap ends at 11 mm
TUCK = (.0020, -.018, -.005)                # the skin deep in the cuff lies this much deeper than the sculpt, fading out between these two
HIDDEN = -.012                              # metres past the wrist joint up to which the cuff covers everything: no fine faces there
RING = .0356                                # metres from the ring finger's first joint to the middle of the ring
CLEAR = .0017; FADE = .0075                 # metres the skin keeps below the inner side of cuff, strap and watch (and below the ring's crest); how far round such a place it comes back to the sculpt
TOL = (.00084, .00120, .00170)              # metres a flat face may sit off the sculpt before it is split, per size
SIDES = (("hand_l", 1, "Left"), ("hand_r", -1, "Right"))

# ---------------------------------------------------------------- mesh
def grids():
    """every quad of the coarse base body as its 9 x 9 finest points: point numbers, the base body's uv, and which island of the hands' unwrap it belongs to (-1: not on the hands)"""
    d = np.load(HIM + "/cache/base_L0.npz"); st, lp, tot = d["start"], d["loops"], d["total"]; D = np.load(HIM + "/cache/base_L3.npz"); L = D["loops"].reshape(-1, 4); U = D["uv"].astype(float).reshape(-1, 4, 2); h = HA.rest()
    import hand_skin as HS; g = np.full(len(D["co"]), -1); g[h["idx"]] = np.arange(len(h["idx"])); q3 = (g[L] >= 0).all(1); T = np.concatenate([L[:, [0, 1, 2]], L[:, [0, 2, 3]]]); m = (g[T] >= 0).all(1); at = HA.along(h["co"]); m[m] = at[g[T[m]]].max(1) > HS.CUT; t, isl, UV = HS.unwrap(); assert len(t) == m.sum() and (t == g[T[m]]).all(), "not the unwrap's order of faces"
    lab = np.full(len(L), -1); lab[np.nonzero(m)[0] % len(L)] = isl; first = np.cumsum(np.r_[0, np.where(tot == 4, 64, 48)])[:-1]; pat = np.load(HIM + "/../drifter/cache/grid_pattern.npy").ravel()
    F = np.nonzero(tot == 4)[0]; i = first[F][:, None] + np.arange(64); F = F[(lab[i] >= 0).all(1) & q3[i].all(1)]; i = first[F][:, None] + np.arange(64); assert (lab[i] == lab[i][:, :1]).all(); G = np.zeros((len(F), 81), np.int64); V = np.zeros((len(F), 81, 2)); G[:, pat] = L[i].reshape(len(F), -1); V[:, pat] = U[i].reshape(len(F), -1, 2)
    return g[G].reshape(-1, 9, 9), V.reshape(-1, 9, 9, 2), lab[i[:, 0]], np.load(HIM + "/cache/hand_atlas.npz")["M"], isl.max() + 1
def mend(T, Uv, I):
    """where small faces lie along the edge of a bigger one, the bigger one is cut in two at the point in between: otherwise a slit opens there (his game.py)"""
    T, Uv, I = [list(map(int, t)) for t in T], [np.array(u) for u in Uv], list(I)
    for _ in range(6):
        e = {(t[j], t[(j + 1) % 3]): (k, j) for k, t in enumerate(T) for j in range(3)}; op = {q for q in e if (q[1], q[0]) not in e}; out = {}; [out.setdefault(a, []).append(b) for a, b in op]; done = set(); n = 0
        for a, b in sorted(op):
            for m in out.get(b, []):
                if (m, a) not in op or len({e[(a, b)][0], e[(b, m)][0], e[(m, a)][0]} - done) < 3: continue
                q = {}; [q.update({v: Uv[e[x][0]][(e[x][1] + s) % 3]}) for x in ((a, b), (b, m), (m, a)) for s, v in ((0, x[0]), (1, x[1]))]; l = [np.linalg.norm(q[x[1]] - q[x[0]]) for x in ((a, b), (b, m), (m, a))]
                if l[0] < max(l) or len({I[e[x][0]] for x in ((a, b), (b, m), (m, a))}) > 1: continue
                k, j = e[(a, b)]; c = T[k][(j + 2) % 3]; ua, ub, uc = (Uv[k][(j + s) % 3] for s in range(3)); um = Uv[e[(b, m)][0]][(e[(b, m)][1] + 1) % 3]
                T[k], Uv[k] = [a, m, c], np.array([ua, um, uc]); T.append([m, b, c]); Uv.append(np.array([um, ub, uc])); I.append(I[k]); done |= {k, e[(b, m)][0], e[(m, a)][0]}; n += 1
        if not n: break
        print("    mended %d slits" % n)
    return np.array(T), np.array(Uv), np.array(I)
def bends(r):
    """how large a face may be at most, in eighths of the coarse quad: half over the bare wrist, where hand and thumb bend it, as far as the ball of the thumb on that side, round every joint of the fingers and the thumb, over the knuckles on the back of the hand, at the ends of the
    fingers and where the ring sits; a quarter on the thumb's base joint"""
    b, ax, sd, bk = HA.frame(); s = (r - b) @ ax * joints.SCALE; t = (r - b) @ sd * joints.SCALE; o = np.where((s > -.003) & (s < np.where(t > .006, .056, .036)), 4, 8); J = joints.L
    for f in HA.FINGERS + ("Thumb",):
        q = [np.array(p) for p in J[f]]; o = np.where(np.linalg.norm(r - q[3], axis=1) < .0085, np.minimum(o, 4), o)
        for k, lo, hi in ((0, .0070, .0070), (1, .0066, .0066), (2, .0056, .0056)):
            if f == "Thumb" and k == 0: continue
            a = unit(unit(q[k + 1] - q[k]) + unit(q[k] - q[k - 1])) if k else unit(q[1] - q[0]); d = r - q[k]; u = d @ a * joints.SCALE; near = np.linalg.norm(d - (d @ a)[:, None] * a, axis=1) < (.0135 if k else .0150); near &= (d @ bk > .003) | (k > 0); o = np.where(near & (u > -lo) & (u < hi), np.minimum(o, 4), o)
    q = [np.array(p) for p in J["Ring"]]; a = unit(q[1] - q[0]); d = r - q[0] - a * RING / joints.SCALE; u = d @ a; o = np.where((np.abs(u) * joints.SCALE < .0055) & (np.linalg.norm(d - u[:, None] * a, axis=1) < .0125), np.minimum(o, 4), o)
    return np.where(np.linalg.norm(r - (np.array(J["Thumb"][1]) + (-.0017, -.0061, .0099)), axis=1) * joints.SCALE < .008, 2, o)
def quads(gr, gu, lab, X, rest, tol=TOL):
    """quadtree over the coarse quads: neighbours of different size meet point to point. Gives triangles (point numbers of the sculpt), base uv per corner, island"""
    cell = np.c_[np.arange(len(gr)), np.zeros((len(gr), 2), int)]; leaves = []; k_ = np.load(HIM + "/cache/hand_hi.npz"); lip = np.where((np.abs(k_["sd"] + .0001) < .00055) & (k_["end"] < .0022) & (k_["up"] > -.3), 2, 8); lip[np.linalg.norm(rest - joints.L["Thumb"][3], axis=1) > .02] = 8          # the free end of the thumb's nail stands out from the skin: finer faces along it, or it breaks off in notches
    for s in (8, 4, 2):
        k = np.arange(s + 1); want = bends(rest[gr[cell[:, 0], cell[:, 1] + s // 2, cell[:, 2] + s // 2]]); P = X[gr[cell[:, 0, None, None], cell[:, 1, None, None] + k[None, :, None], cell[:, 2, None, None] + k[None, None]]]; a, b = (k / s)[None, :, None, None], (k / s)[None, None, :, None]
        flat = (1 - a) * (1 - b) * P[:, :1, :1] + (1 - a) * b * P[:, :1, -1:] + a * b * P[:, -1:, -1:] + a * (1 - b) * P[:, -1:, :1]; off = np.linalg.norm((P - flat).mean((1, 2)), axis=1); hid = along(P[:, s // 2, s // 2], "Left") < HIDDEN; want = np.minimum(want, lip[gr[cell[:, 0, None, None], cell[:, 1, None, None] + k[None, :, None], cell[:, 2, None, None] + k[None, None]]].min((1, 2))); want = np.where((off > tol[(8, 4, 2).index(s)]) & ~hid, np.minimum(want, s // 2), want); go = want < s
        leaves += [(q, r, c, s) for q, r, c in cell[~go]]; h = s // 2; cell = np.concatenate([cell[go] + (0, i, j) for i in (0, h) for j in (0, h)])
        if s == 2: leaves += [(q, r, c, 1) for q, r, c in cell]
    used = np.zeros(len(X), bool); T, Uv, I = [], [], []
    for q, r, c, s in leaves: used[gr[q, [r, r, r + s, r + s], [c, c + s, c + s, c]]] = True
    for q, r, c, s in leaves:
        k = np.arange(s); r_ = np.r_[k * 0 + r, r + k, k * 0 + r + s, r + s - k]; c_ = np.r_[c + k, k * 0 + c + s, c + s - k, k * 0 + c]; ids = gr[q, r_, c_]; m = used[ids]; ids, r_, c_ = ids[m], r_[m], c_[m]; u = gu[q, r_, c_]
        if len(ids) == 4:
            x = X[ids]
            if np.linalg.norm(x[0] - x[2]) > np.linalg.norm(x[1] - x[3]): ids = np.roll(ids, -1); u = np.roll(u, -1, 0)
            T += [ids[[0, 1, 2]], ids[[0, 2, 3]]]; Uv += [u[[0, 1, 2]], u[[0, 2, 3]]]; I += [lab[q]] * 2
        else:
            h = s // 2; mid = gr[q, r + h, c + h]; um = gu[q, r + h, c + h]
            for a in range(len(ids)): b = (a + 1) % len(ids); T.append((mid, ids[a], ids[b])); Uv.append((um, u[a], u[b])); I.append(lab[q])
    return mend(np.array(T), np.array(Uv, float), np.array(I))
def banded(X, W, T, S):
    """skin under the cuff moves exactly as the cuff does (wrist.py). Beyond its edge the pull of thumb and fingers sets in, by the same curve all round; the thumb's, which would begin far up under the cuff, dies away evenly over the skin
    between the ball of the thumb and there: any quicker or less even and the skin creases when he grips"""
    TH = [IX[S + "HandThumb%d" % j] for j in (1, 2, 3)]; fa, ha = IX[S + "ForeArm"], IX[S + "Hand"]; h, s = wrist_share(X, S); k = ss((s - PULL[0]) / PULL[1]); t0 = W[:, TH].sum(1); e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); w = 1 / np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 1e-5); A = sp.csr_matrix((w, (e[:, 0], e[:, 1])), (len(X),) * 2); A = A + A.T; L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    t = np.where(s < PULL[0], 0, t0); i = np.nonzero((s > PULL[0]) & (s < PULL[2]))[0]; o = np.setdiff1d(np.arange(len(X)), i); t[i] = sl.spsolve(L[i][:, i].tocsc(), -(L[i][:, o] @ t[o])); t = np.minimum(t, np.maximum(t0, t * k)); N = W * k[:, None]; N[:, TH] = W[:, TH] * (t / np.maximum(t0, 1e-9))[:, None]
    fingers = [IX[S + "Hand%s%d" % (f, j)] for f in HA.FINGERS + ("Thumb",) for j in (1, 2, 3)]; keep = np.zeros(len(NAMES), bool); keep[fingers] = True; N[:, ~keep] = 0; N *= np.minimum(1, h / np.maximum(N.sum(1), 1e-9))[:, None]; N[:, fa] = 1 - h; N[:, ha] = h - N[:, keep].sum(1); return N          # thumb and fingers take from the hand's share only: when the wrist bends, skin and cuff stay together
_cov = {}
def covers(S):
    """what lies on the skin of one hand: [(name, search tree, normals of its faces)]; the cuff's inner layer, and on his left the watch"""
    if S not in _cov:
        d = np.load(HIM + "/cache/shirt.npz", allow_pickle=True); k = list(d["names"]).index("cuff_in_" + S[0].lower()); t = d["tris"][(d["pid"][d["ptri"]] == k).all(1)]; C = [("cuff", d["co"].astype(float), t)]
        if S == "Left": C += [(n, *(lambda q: (q["co"].astype(float), q["tris"]))(np.load(HIM + "/cache/final/%s.npz" % n))) for n in ("watch_strap", "watch_case")]
        _cov[S] = [(n, kit.BVH(x, t)) for n, x, t in C]
    return _cov[S]
def gaps(x, n, S, back=.004, far=.010):
    """metres from the skin out to the lowest thing that covers it, per cover (inf where nothing does); a ray along the skin's normal, begun a little below it"""
    o = {}
    for k, B in covers(S): i, _, d = B.rays(x - n * back, n); o[k] = np.where((i >= 0) & (d < back + far), d - back, np.inf)
    return o
def ring_over(x, S):
    """metres the skin stands above the seat of the ring: a flat band as wide as the ring, 1.55 mm below its crest"""
    if S != "Left": return np.full(len(x), -1.), np.ones(len(x))
    if "ring" not in _cov: q = np.load(HIM + "/cache/final/ring_gold.npz")["co"].astype(float); c = q.mean(0); v = np.linalg.svd(q - c)[2]; r = q - c; w = np.arctan2(r @ v[1], r @ v[0]); k = np.round(w / (2 * np.pi) * 40).astype(int) % 40; R = np.linalg.norm(r - (r @ v[2])[:, None] * v[2], axis=1); _cov["ring"] = (c, v, np.array([R[k == j].max() if (k == j).any() else np.nan for j in range(40)]), np.abs(r @ v[2]).max())
    c, v, R, hw = _cov["ring"]; r = x - c; z = np.abs(r @ v[2]); w = np.arctan2(r @ v[1], r @ v[0]) / (2 * np.pi) * 40; rad = np.linalg.norm(r - (r @ v[2])[:, None] * v[2], axis=1); ok = np.isfinite(R); crest = np.interp(w, np.arange(40)[ok], R[ok], period=40); return np.where(rad < .0145, rad - crest + .00155, -1.), np.maximum(z - hw, 0)
def sink(x, n, t, S, W):
    """how far each point has to go in so that nothing it wears is pierced, corners, middles of edges and faces alike; round each such place it fades out over FADE"""
    b = np.concatenate([np.eye(3), (1 - np.eye(3)) / 2, np.full((1, 3), 1 / 3)]); m = x.copy(); tot = np.zeros(len(x)); near = along(x, S) < .034; on = W[:, [IX[S + "HandRing%d" % j] for j in (1, 2, 3)]].sum(1) > .5; near |= on
    for _ in range(4):
        P = np.einsum("bk,tkj->tbj", b, m[t]).reshape(-1, 3); N = unit(np.einsum("bk,tkj->tbj", b, n[t]).reshape(-1, 3)); q = np.repeat(near[t].any(1), len(b)); need = np.zeros(len(P)); g = gaps(P[q], N[q], S); need[q] = np.max([np.where(np.isfinite(d), CLEAR - d, 0) for d in g.values()], 0); o, z = ring_over(P, S); need = np.maximum(need, np.where((z <= .0006) & np.repeat(on[t].all(1), len(b)), o, 0)); need = np.clip(need, 0, .0045).reshape(-1, len(b))
        if need.max() < 1e-4: break
        v = np.zeros(len(x)); np.maximum.at(v, t.ravel(), np.maximum(need[:, :3], np.repeat(need[:, 3:].max(1, keepdims=True), 3, 1)).ravel()); j = np.nonzero(v > 0)[0]; d = np.linalg.norm(x[:, None] - x[j][None], axis=2); d = np.where((n @ n[j].T) > .2, d, 1.); v = (v[j] * ss(1 - d / FADE)).max(1); tot += v; m = x - n * tot[:, None]
    return tot
def build():
    gr, gu, lab, M, ni = grids(); h = HA.rest(); P0 = tailor.pose(); PA, PT = a_pose(), t_pose(); D = np.load(HIM + "/cache/final/hands_skin.npz"); parts = []; isl = []
    X = HA.posed(P0, 1)[0]; keep = along(X[gr].reshape(-1, 3), "Left").reshape(len(gr), -1).max(1) > START; gr, gu, lab = gr[keep], gu[keep], lab[keep]; T, Uv, I = quads(gr, gu, lab, X, h["co"]); ids, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 3).astype(np.int32)
    for name, s, S in SIDES:
        X, t3 = HA.posed(P0, s); x = X[ids]; W = h["W"][ids].astype(float); W = W if s > 0 else W[:, [IX[n.replace("Left", "@").replace("Right", "Left").replace("@", "Right")] for n in NAMES]]; nn = kit.vertex_normals(X, t3)[ids]; q = (1 - ss((along(x, S) - TUCK[1]) / (TUCK[2] - TUCK[1]))) * TUCK[0]; q = q + sink(x - nn * q[:, None], nn, T if s > 0 else T[:, [0, 2, 1]], S, W); x = x - nn * q[:, None]; t, u = T, Uv
        if s < 0: t, u = T[:, [0, 2, 1]], Uv[:, [0, 2, 1]] * (-1, 1)
        W = limit(banded(x, W, t, S)); n = kit.vertex_normals(x, t); own = I + ni * (s < 0); uv = np.einsum("tij,tcj->tci", M[own][:, :, :2], u) + M[own][:, None, :, 2]          # uv of final/hands_skin.npz
        d = cKDTree(D["co"]).query(x[q < 1e-9])[0]; print("  %s %d triangles, %d points, %.4f mm off the finished sculpt where it wears nothing, pushed in up to %.1f mm; skin from %.0f mm to %.0f mm past the wrist joint" % (name, len(t), len(x), 1e3 * d.max(), 1e3 * q.max(), 1e3 * along(x, S).min(), 1e3 * along(x, S).max())); xt, nt = to_t(x, n, W, PA, PT); f = sorted(set(own)); isl += [(q, uv[own == q]) for q in f]; parts.append(dict(name=name, group="Arms", mat="skin", x=x, n=n, W=W, t=t, xt=xt, nt=nt, uv0=uv, isl=own))
    A = pack_rect([q[1] for q in isl]); A = dict(zip([q[0] for q in isl], A))
    for p in parts:
        a = np.array([A.get(q, np.zeros((2, 3))) for q in range(2 * ni)]); p["auv"] = np.einsum("tij,tcj->tci", a[p["isl"]][:, :, :2], p["uv0"]) + a[p["isl"]][:, None, :, 2]; p["to_atlas"] = a          # uv0, isl, to_atlas: for the bake
        q = p["auv"]; det = np.linalg.det(np.stack([q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]], 1)); a3 = np.linalg.norm(np.cross(p["x"][p["t"][:, 1]] - p["x"][p["t"][:, 0]], p["x"][p["t"][:, 2]] - p["x"][p["t"][:, 0]]), axis=1); print("  %s: uv %s..%s, %d faces turned over in the atlas, %.3f mm a texel" % (p["name"], q.reshape(-1, 2).min(0).round(4), q.reshape(-1, 2).max(0).round(4), min((det > 0).sum(), (det < 0).sum()), 1e3 * np.sqrt(a3.sum() / np.abs(det).sum()) / R))
    return parts
def pack_rect(isl, cell=4, pad=3):
    """shift, quarter turn and one common scale for all islands that fit them into RECT; pad: cells of 4 texels kept free round each. 2 x 3 matrices from the islands' uv to the atlas"""
    gw, gh = int((RECT[2] - RECT[0]) * R / cell), int((RECT[3] - RECT[1]) * R / cell); area = [np.abs(np.linalg.det(np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]], 1))).sum() / 2 for t in isl]; order = sorted(range(len(isl)), key=lambda i: -area[i]); F = (2 * gh, 2 * gw); turn = [np.array([[c, -s], [s, c]]) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    def attempt(k):
        occ = np.zeros((gh, gw), np.float32); out = [None] * len(isl)
        for i in order:
            O = np.fft.rfft2(occ, F); best = None
            for r, Q in enumerate(turn):
                q = isl[i] @ Q.T * k; lo = q.reshape(-1, 2).min(0) - pad; q = q - lo; w, h = np.ceil(q.reshape(-1, 2).max(0) + pad).astype(int) + 1
                if w > gw or h > gh: continue
                m = np.zeros((h, w), np.uint8); [cv2.fillConvexPoly(m, t, 1, cv2.LINE_8, 8) for t in np.round(q * 256).astype(np.int32)]; m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)).astype(np.float32); free = np.fft.irfft2(O * np.conj(np.fft.rfft2(m, F)), F)[:gh - h + 1, :gw - w + 1] < .5
                if not free.any(): continue
                y, x = np.nonzero(free); c = y + h + .35 * (x + w) + .4 * y; j = np.argmin(c)
                if best is None or c[j] < best[0]: best = (c[j], y[j], x[j], r, m, lo)
            if best is None: return None
            _, y, x, r, m, lo = best; h, w = m.shape; occ[y:y + h, x:x + w] = np.maximum(occ[y:y + h, x:x + w], m); out[i] = (r, x - lo[0], y - lo[1])
        return out, occ.mean()
    lo, hi, best = gh * .3, gh * 1.0, None
    for _ in range(9):
        k = (lo + hi) / 2; r = attempt(k)
        if r: best, lo = (k, r), k
        else: hi = k
    k, (out, fill) = best; print("  %d islands at %.3f of their size, %.0f %% of the rectangle" % (len(isl), k / gh, 100 * fill)); g = cell / R; return [np.c_[turn[r] * k, (x, y)] * g + np.array([[0, 0, RECT[0] + .5 / R], [0, 0, RECT[1]]]) for r, x, y in out]

# ---------------------------------------------------------------- textures
def bake():
    import hand_skin as HS, head_skin as HK; t0 = time.time(); say = lambda *a: print("  %5.1fs" % (time.time() - t0), *a, flush=True); P = pickle.load(open(GAME + "/cache/hands.pkl", "rb")); TG = np.load(GAME + "/cache/tangents%s.npz" % ONLY); PA, PT = a_pose(), t_pose(); read = lambda k: cv2.imread("%s/Hands_Skin_%s.png" % (TEX, k), cv2.IMREAD_UNCHANGED)
    # the sculpt with its painted relief as directions in space (A-pose), laid out like its own textures
    D = np.load(HIM + "/cache/final/hands_skin.npz"); co, nn, uv = (D[k].astype(float) for k in ("co", "nrm", "uv")); t = D["tris"]; Tn, sg = HS.tangents(co, t, uv, nn); img, tid = kit.raster(uv[t], np.concatenate([nn, Tn, sg[:, None]], 1)[t], R, R); cov = tid >= 0; del tid
    N = unit(img[cov][:, :3]); Tx = img[cov][:, 3:6]; g = np.sign(img[cov][:, 6:7]); del img; Tx = unit(Tx - (Tx * N).sum(1, keepdims=True) * N); m = read("Normal")[..., 2::-1][cov].astype(np.float32) / 127.5 - 1; w = np.zeros((R, R, 3), np.float32); w[cov] = unit(Tx * m[:, :1] + np.cross(N, Tx) * g * m[:, 1:2] + N * m[:, 2:]); del N, Tx, m; w = HS.spread(cov, w)[0]; say("sculpt laid out")
    lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4); col = lin(np.arange(256) / 255.).astype(np.float32)[read("BaseColor")[..., 2::-1]]; mos = read("MOS")[..., [2, 1, 0, 3]].astype(np.float32) / 255
    # the rectangle of the atlas: every texel's place on the light mesh, and from there on the sculpt's textures
    x0, W_ = int(RECT[0] * R), R - int(RECT[0] * R); Q = {k: np.zeros((R, W_, c), np.float32) for k, c in (("col", 3), ("nrm", 3), ("mos", 4))}; full = np.zeros((R, W_), bool)
    for i, p in enumerate(P):
        T = p["t"]; M = blend(p["W"], PA, PT)[0].reshape(-1, 9); v = p["auv"] * (R / W_, 1) - (x0 / W_, 0); tg = TG[str(i)]; img, tid = kit.raster(v, np.concatenate([p["uv0"], M[T], tg], 2), W_, R); c = (tid >= 0) & ~full; k = img[c].astype(float); own = p["isl"][tid[c]]; inv = np.linalg.pinv(p["to_atlas"][:, :, :2]) / R; s = np.zeros((len(k), 14), np.float32)
        for dx, dy in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)):          # four looks per texel: the sculpt's textures are finer
            u = k[:, :2] + inv[own] @ np.array([dx, dy]); X, Y = (u[:, 0] * R - .5).astype(np.float32), ((1 - u[:, 1]) * R - .5).astype(np.float32); n_ = len(X); pad = -n_ % 4096; X, Y = np.pad(X, (0, pad)).reshape(-1, 4096), np.pad(Y, (0, pad)).reshape(-1, 4096)
            for a, z in ((0, col), (3, w), (6, mos)): r = cv2.remap(z, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); s[:, a:a + z.shape[2]] += r.reshape(-1, z.shape[2])[:n_] / 4
        n = unit(np.einsum("nji,nj->ni", k[:, 2:11].reshape(-1, 3, 3), unit(s[:, 3:6].astype(float)))); Tx, N, g = k[:, 11:14], k[:, 14:17], np.sign(k[:, 17:18]); B = np.cross(N, Tx) * g; f = unit(np.linalg.solve(np.stack([Tx, B, N], 2), n[..., None])[..., 0]); Q["col"][c], Q["nrm"][c], Q["mos"][c] = s[:, :3], f, s[:, 6:10]; full |= c
        say("%s: %d texels, relief leans %.0f degrees on average, 99 %% below %.0f, %.2f %% point inwards" % (p["name"], c.sum(), *np.degrees([np.arccos(np.clip(f[:, 2], -1, 1)).mean(), np.percentile(np.arccos(np.clip(f[:, 2], -1, 1)), 99)]), 100 * (f[:, 2] < .05).mean()))
    C, n, m = HS.spread(full, Q["col"], Q["nrm"], Q["mos"]); full = np.zeros((R, R), bool); full[3:-3, x0 + 4:-3] = True; os.makedirs(PART, exist_ok=True)          # filled right across the rectangle, but for 3 texels at its edge
    def put(kind, a, empty): z = np.empty((R, R, a.shape[2]), np.uint8); z[:] = empty; q = np.zeros_like(z); q[:, x0:] = np.clip(a * 255 + .5, 0, 255).astype(np.uint8); z[full] = q[full]; o = [2, 1, 0] + [3] * (a.shape[2] == 4); cv2.imwrite("%s/hands_Skin_%s.png" % (PART, kind), z[..., o], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    put("BaseColor", np.concatenate([HK.srgb(C), np.ones((R, W_, 1))], 2), (0, 0, 0, 255)); put("Normal", n * .5 + .5, (128, 128, 255)); put("MetallicOcclusionSmoothness", m, (0, 255, 0, 0)); cv2.imwrite(PART + "/hands_Skin_mask.png", full.astype(np.uint8) * 255); say("written")

# ---------------------------------------------------------------- numbers for the grips
def measure():
    P = pickle.load(open(GAME + "/cache/hands.pkl", "rb")); PT = t_pose()
    for p, (_, k, S) in zip(P, SIDES):
        H = lambda n: PT.heads["mixamorig:" + S + n]; x, t = p["xt"], p["t"]; B = kit.BVH(x, t); a, m, i, l = H("Hand"), H("HandMiddle1"), H("HandIndex1"), H("HandPinky1"); ax = unit(m - a); up = np.array([0, 0, 1.]); c = .5 * a + .5 * (m + H("HandRing1")) / 2
        def through(q): d = [B.rays(q[None], np.array([v]))[2][0] for v in (up, -up)]; return q + up * d[0], q - up * d[1], sum(d)
        top, low, th = through(c); q = [H("HandMiddle%d" % j) for j in (1, 2, 3)] + [PT.tails["mixamorig:" + S + "HandMiddle3"]]; tip = x[np.argmax((x - q[2]) @ unit(q[3] - q[2]) - 9 * (np.linalg.norm(x - q[3], axis=1) > .02))]; r = lambda s: (lambda y: (np.ptp(y[:, 1]) / 2, np.ptp(y[:, 2]) / 2, np.linalg.norm(y[:, 1:] - y[:, 1:].mean(0), axis=1).mean()))(x[np.abs((x[:, 0] - a[0]) * k - s) < .006])
        print("%s: wrist joint %s | middle of the palm: inside %s, its skin %s, back of the hand %s | palm %.1f mm thick there, %s mm at the roots of the fingers (index, middle, ring, little) | middle finger: joint to tip %.1f mm, bones %s | wrist half width, half height, mean radius %s mm at the joint, %s 15 mm above it | knuckle row index to little %.1f mm | wrist joint to middle fingertip %.1f mm" % (p["name"], a.round(4).tolist(), c.round(4).tolist(), low.round(4).tolist(), top.round(4).tolist(), 1e3 * th, [round(1e3 * float(through(H("Hand%s1" % f))[2]), 1) for f in HA.FINGERS], 1e3 * sum(np.linalg.norm(e - b) for b, e in zip(q, q[1:3] + [tip])), [round(1e3 * float(np.linalg.norm(e - b)), 1) for b, e in zip(q, q[1:])], (1e3 * np.array(r(0))).round(1).tolist(), (1e3 * np.array(r(-.015))).round(1).tolist(), 1e3 * np.linalg.norm(i - l), 1e3 * np.linalg.norm(tip - a)))
        print("   thickness in mm on the way from the wrist joint to the roots of index, middle, ring and little finger: " + "; ".join("%d %%: %s" % (100 * f, " ".join("%.0f" % (1e3 * through(a + f * (H("Hand%s1" % g) - a))[2]) for g in HA.FINGERS)) for f in (.3, .5, .65, .8)))

if __name__ == "__main__":
    do = sys.argv[1] if len(sys.argv) > 1 else "mesh"
    if do == "mesh":
        P = build(); f = GAME + "/cache/hands.pkl"; pickle.dump(P, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
        r = subprocess.run([sys.executable, GAME + "/assemble.py", "hands", "--out=%s/cache/game%s.pkl" % (GAME, ONLY)], capture_output=True, text=True); print(r.stdout + r.stderr[-1500:])
        r = subprocess.run(["H:/blender/blender.exe", "--background", "--factory-startup", "--threads", "2", "--python", GAME + "/rig.py", "--", "tangents"], capture_output=True, text=True, env=dict(os.environ, TRIAL=ONLY)); print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "TANGENTS" in l or "Error" in l or "Traceback" in l))
    if do == "bake": bake()
    if do == "measure": measure()
