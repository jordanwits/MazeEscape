"""The game mesh: every sculpted part reduced to a few thousand triangles, with weights over all rig bones and packed texture coordinates.

python game.py [--quick]      reads the parts in cache/, writes cache/game.pkl
part = dict(name, mat body|cloth, x, n (BIND space), W (V,NB), t (T,3), uv (T,3,2) metres per corner, isl (T,) island names, auv (T,3,2) atlas 0..1, src: how bake.py finds the sculpt)"""
import os, sys, time, pickle
import numpy as np
import scipy.sparse as sp
import body, kit, pack, motion, rigbones as R
from slim import slim, wedges
from surf import adjacency
HERE = R.HERE; C = R.C_; NB = R.NB; NX = R.NX; P_ = R.P_; unit = R.unit
ss = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0, 1))
BUDGET = dict(flesh=11500, robe=4200, hood=1900, shred=800, loin=1300, belt=1200)
PRIO = dict(face=2.6, hands=1.35, feet=1.0, flesh=.75, eye=3.0)          # texel density against plain cloth and iron

def limit(W, n=4, least=.01):
    """at most four bones a point, without a jump: the fifth strongest weight is taken off all of them"""
    f = np.maximum(-np.partition(-W, n, axis=1)[:, n:n + 1], np.minimum(least, .2 * W.max(1, keepdims=True))); W = np.maximum(W - f, 0); return W / W.sum(1, keepdims=True)
def wide(W): o = np.zeros((len(W), NB)); o[:, :W.shape[1]] = W; return o / o.sum(1, keepdims=True)
def smooth_w(W, t, n, it):
    A, _ = adjacency(t, n); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(it): W = .5 * W + .5 * (L @ W)
    return W

# ---------------------------------------------------------------- weights beyond the body bones
_B = {}
def band(s, k):
    """lower end of the wrist or ankle iron, as a share of the forearm or shin (0 elbow or knee .. 1 wrist or ankle)"""
    if not _B:
        d = np.load(C + "iron_lo.npz", allow_pickle=True); nm = [str(n) for n in d["names"]]; x = d["co"].astype(float)
        for S in ("Left", "Right"):
            for q, a, b in (("wrist", "ForeArm", "Hand"), ("ankle", "Leg", "Foot")): a, b = R.HEADS[NX[P_ + S + a]], R.HEADS[NX[P_ + S + b]]; m = np.isin(d["part"], [i for i, n in enumerate(nm) if n.startswith("shackle_%s_%s_half" % (q, S[0]))]); _B[S, q] = min(float(np.percentile((x[m] - a) @ (b - a) / ((b - a) @ (b - a)), 98)), .99)
    return _B[s, k]

def under_iron(x, W, k):
    """what lies under a shackle moves with the shackle: wrist and ankle only bend below its lower edge, or hand and heel cut through the iron"""
    for s in ("Left", "Right"):
        a, b = (("ForeArm", "Hand") if k == "wrist" else ("Leg", "Foot")); a, b = R.HEADS[NX[P_ + s + a]], R.HEADS[NX[P_ + s + b]]; i = NX[s + "ForeArmTwist"] if k == "wrist" else NX[P_ + s + "Leg"]; j = NX[P_ + s + ("Hand" if k == "wrist" else "Foot")]
        u = (x - a) @ (b - a) / ((b - a) @ (b - a)); e = band(s, k); end = max(e + .09, 1.06); m = ss((u - e) / (end - e)); lim = u < end; more = [NX[P_ + s + "ToeBase"]] if k == "ankle" else [n for n in range(52) if P_ + s + "Hand" in R.NAMES[n] and n != j]; T = W[:, i] + W[:, j]; T = np.where(lim, T + W[:, more].sum(1), T)
        W[:, j] = np.where(lim, T * m, W[:, j]); W[:, i] = np.where(lim, T * (1 - m), W[:, i]); W[np.ix_(lim, more)] = 0
    return W

def twist_arm(x, W):
    """for skin and for the cloth on it alike: where only one of them follows the turn of the arm, the cloth is dragged off the shoulder when he turns it"""
    for s in ("Left", "Right"):
        a, f = (R.HEADS[NX[P_ + s + k]] for k in ("Arm", "ForeArm")); u = np.clip((x - a) @ (f - a) / ((f - a) @ (f - a)), 0, 1); i, j = NX[P_ + s + "Arm"], NX[s + "ArmTwist"]; w = W[:, i].copy(); m = 1 - ss((u - .15) / .5); W[:, j] += w * m; W[:, i] = w * (1 - m)
    return W

def twist(x, W):
    """the turn of a hand spreads over the whole forearm, the turn of an arm over the whole upper arm: Arm / ForeArm hand part of their share to the twist bones"""
    for s in ("Left", "Right"):
        a, f, h = (R.HEADS[NX[P_ + s + k]] for k in ("Arm", "ForeArm", "Hand")); u = np.clip((x - f) @ (h - f) / ((h - f) @ (h - f)), 0, 1); i, j, k = NX[P_ + s + "ForeArm"], NX[s + "ForeArmTwist"], NX[P_ + s + "Hand"]; w = W[:, i].copy(); m = ss((u - .10) / .42); W[:, j] += w * m; W[:, i] = w * (1 - m)
    W = twist_arm(x, W)
    return under_iron(x, under_iron(x, W, "wrist"), "ankle")

def along(z, levels):
    """share of every bone of a hanging chain at a height: half and half at the joints"""
    levels = np.asarray(levels, float); n = len(levels) - 1; mid = (levels[:-1] + levels[1:]) / 2; s = np.interp(-z, -mid, np.arange(n)); k = np.clip(np.floor(s).astype(int), 0, n - 1); f = s - k; o = np.zeros((len(z), n)); o[np.arange(len(z)), k] = 1 - f; o[np.arange(len(z)), np.minimum(k + 1, n - 1)] += f; return o

def robe_weights(x, W, t, top=(1.74, 1.50), inner=0):
    """above the waist the robe belongs to the body, below it to the columns of bones round the hips. Not to the thighs: the game turns them after the clip (JailorFootPlant.cs) and the seat of the robe would kink away from the columns, which hang on the hips"""
    W = W.copy()
    for k in ("LeftUpLeg", "RightUpLeg"): W[:, NX[P_ + "Hips"]] += W[:, NX[P_ + k]]; W[:, NX[P_ + k]] = 0
    a = np.degrees(np.arctan2(x[:, 0] - R.AXIS[0], -(x[:, 1] - R.AXIS[1]))); an = np.array([q[1] for q in R.ROBE], float); o = np.argsort(an); an = an[o]; nm = [R.ROBE[i][0] for i in o]; e = np.r_[an[-1] - 360, an, an[0] + 360]; ix = np.r_[len(an) - 1, np.arange(len(an)), 0]; k = np.clip(np.searchsorted(e, a) - 1, 0, len(e) - 2); f = ss((a - e[k]) / (e[k + 1] - e[k]))
    L = along(x[:, 2], R.ROBE_Z); H = np.zeros_like(W)
    for q in range(len(an)):
        w = (ix[k] == q) * (1 - f) + (ix[k + 1] == q) * f
        for j in range(L.shape[1]): H[:, NX["Robe%s_%d" % (nm[q], j + 1)]] += w * L[:, j]
    m = ss((top[0] - x[:, 2]) / (top[0] - top[1]))[:, None]; return W * (1 - m) + H * m

def loin_weights(x, W, t):
    front = x[:, 1] < .02; L = along(x[:, 2], R.LOIN_Z); H = np.zeros_like(W); at = np.array([a for _, a in R.LOIN]); s_ = np.clip(np.interp(-x[:, 0], -at, np.arange(len(at))), 0, len(at) - 1)
    for q, (n, _) in enumerate(R.LOIN):
        k = ss(1 - np.abs(s_ - q))
        for j in range(L.shape[1]): H[:, NX["Loin%s_%d" % (n, j + 1)]] = k * L[:, j]
    m = ss((1.56 - x[:, 2]) / .14)[:, None]; F = W * (1 - m) + H * m; B = robe_weights(x, W, t, top=(1.60, 1.36)); return np.where(front[:, None], F, B)

def hood_weights(x, W, t):
    a, b = R.HEADS[NX["HoodTip_1"]], R.TAILS[NX["HoodTip_2"]]; d = b - a; u = (x - a) @ d / (d @ d); m = ss((u + .25) / .55); q = ss((u - .30) / .45); H = np.zeros_like(W); H[:, NX["HoodTip_1"]] = 1 - q; H[:, NX["HoodTip_2"]] = q; h = W[:, NX[P_ + "Head"]]; m = (m * ss((h - .5) / .4))[:, None]; return W * (1 - m) + H * m

def belt_weights(x, W, t):
    """sash and knot move as cloth.py weighted them, with the hips and a little with the thighs. The loose tails lie on the loincloth, which gives way to the thighs"""
    d = np.load(C + "cloth_belt.npz"); nm = [str(n) for n in d["names"]]; pid = np.zeros(len(x), int); pid[d["wid"]] = d["pid"]
    q = np.load(C + "cloth_loin.npz"); y = q["co"].astype(float); Y = loin_weights(y, wide(q["W"].astype(float)), q["tris"]); Y = smooth_w(Y, q["tris"], len(y), 6); W = W.copy()
    tl = np.isin(pid, [i for i, n in enumerate(nm) if n.startswith("tail")])
    if tl.any(): f, b, _ = kit.BVH(y, q["tris"]).closest(x[tl]); L = (b[:, :, None] * Y[q["tris"][f]]).sum(1); top = x[tl, 2].max(); m = ss((top - x[tl, 2]) / .10)[:, None]; W[tl] = W[tl] * (1 - m) + L * m
    return W

# ---------------------------------------------------------------- flesh
def flesh_hi():
    d = np.load(C + "base_L3.npz"); q = d["loops"].reshape(-1, 4); u = d["uv"].astype(float).reshape(-1, 4, 2); co, _, W = __import__("assemble").flesh(); x = body.bind().skin(co, W.astype(float)); return dict(x=x, rest=co, W=W.astype(float), quad=q, quv=u)

def covered(h, lay):
    """L0 faces of the body nobody can see: rays from every face against cloth and body, in the bind pose, with a wide margin for movement"""
    b = np.load(C + "base_L0.npz"); st, tot, lp = b["start"], b["total"], b["loops"]; n0 = len(b["co"]); x = h["x"]; t = np.concatenate([h["quad"][:, [0, 1, 2]], h["quad"][:, [0, 2, 3]]]).astype(np.int32); n = kit.vertex_normals(x, t); cen = np.array([x[lp[s:s + k]].mean(0) for s, k in zip(st, tot)]); nn = unit(np.array([n[lp[s:s + k]].mean(0) for s, k in zip(st, tot)]))
    l1, t1 = body.load(1); x1 = x[body.fine_of(1)]; X = [(x1, t1)] + lay; o = np.cumsum([0] + [len(a) for a, _ in X]); B = kit.BVH(np.concatenate([a for a, _ in X]), np.concatenate([q + k for (_, q), k in zip(X, o)])); d = unit(np.random.default_rng(0).normal(size=(160, 3))); see = np.zeros(len(cen))
    for k in d: f = nn @ k > .05; see[f] += B.rays(cen[f] + nn[f] * .012, np.tile(k, (f.sum(), 1)), 0, 4.)[0] < 0
    vis = see > 3; from_ = cen[vis]
    from scipy.spatial import cKDTree
    far = cKDTree(from_).query(cen)[0]; z = cen[:, 2]; m = np.where(z < 1.45, 9., np.where(z < 2.0, .25, .10)); m = np.where(np.abs(cen[:, 0]) > .40, .50, m); keep = far < m; return ~keep, first(tot), tot          # the legs stay whole: the robe swings away from them. Of the arms everything up to the shoulder: one looks up the sleeves

def tucked(x, n, lay, deep=.020, reach=.045):
    """skin that lies under cloth sinks a little, so it does not come through when the two bend differently"""
    d = np.zeros(len(x)); near = np.full(len(x), 9.)
    for a, t in lay:
        B = kit.BVH(a, t); i, b, r = B.rays(x - n * .004, n, 0, reach + .004); near = np.where(i >= 0, np.minimum(near, r), near)
    return ss((reach - near) / (reach * .5)) * deep

def first(tot): return np.cumsum(np.r_[0, np.where(tot == 4, 64, 48)])[:-1]

def flesh(bag, lay, target):
    h = flesh_hi(); hide, fi, tot = covered(h, lay); f3 = np.repeat(~hide, np.where(tot == 4, 64, 48)); q, u = h["quad"][f3], h["quv"][f3]; T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); U = np.concatenate([u[:, [0, 1, 2]], u[:, [0, 2, 3]]]); pts, inv = np.unique(T, return_inverse=True); T = inv.reshape(-1, 3); x = h["x"][pts]; rs = h["rest"][pts]; W = h["W"][pts]
    dom = lambda *k: W[:, [i for i, n in enumerate(motion.NAMES) if any(a in n for a in k)]].sum(1); hd = W[:, body.IX["Head"]]; hand = dom("Hand"); foot = dom("Foot", "Toe"); fingers = dom("Index", "Middle", "Ring", "Pinky", "Thumb"); face = hd * ss((-rs[:, 1] - .02) / .06)
    imp = 1 + 1.9 * face + .75 * hand + .45 * foot; imp = np.where((hd > .5) & (face < .2), .45, imp); joint = np.zeros(len(x))
    for s in ("Left", "Right"):
        for b in ("ForeArm", "Leg", "Arm", "Hand", "Foot"): joint = np.maximum(joint, np.exp(-(np.linalg.norm(x - R.HEADS[NX[P_ + s + b]], axis=1) / .16) ** 2))
    cap = np.where(fingers > .5, .040, np.where(joint > .35, .060, .13)); cap = np.where(hd > .5, .05, cap)
    wed, uv, tri = wedges(T, U); o = slim(x, wed, uv, tri, target, imp=imp, cap=cap, seam=.01); p, inv = np.unique(wed[o], return_inverse=True); t = inv.reshape(-1, 3).astype(np.int32); X, w = x[p], twist(x[p], wide(W[p])); isl = islands(o, uv, wed); dn = tucked(X, kit.vertex_normals(X, t), lay); A, _ = adjacency(t, len(X)); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(2): dn = np.minimum(dn * 1.0, .5 * dn + .5 * (L @ dn))
    X = X - kit.vertex_normals(X, t) * dn[:, None]; names = []; sc = np.ones(isl.max() + 1)
    for l in range(isl.max() + 1):
        m = isl == l; a3 = np.linalg.norm(np.cross(X[t[m, 1]] - X[t[m, 0]], X[t[m, 2]] - X[t[m, 0]]), axis=1).sum(); e = uv[o[m]]; a2 = np.abs((e[:, 1, 0] - e[:, 0, 0]) * (e[:, 2, 1] - e[:, 0, 1]) - (e[:, 1, 1] - e[:, 0, 1]) * (e[:, 2, 0] - e[:, 0, 0])).sum(); v = p[t[m]].ravel(); k = "face" if face[v].mean() > .4 else "hands" if hand[v].mean() > .5 else "feet" if foot[v].mean() > .5 else "flesh"; sc[l] = np.sqrt(a3 / max(a2, 1e-12)) * PRIO[k]; names.append("%s_%d" % (k, l))
    bag.add("flesh", "body", X, kit.vertex_normals(X, t), w, t, uv[o] * sc[isl][:, None, None], np.array(names)[isl], ("flesh",), uv0=uv[o], lab=hi_labels(h, f3, o, uv, wed, pts)); print("  flesh  %5d tris, %d islands, %d of %d faces hidden" % (len(t), len(sc), hide.sum(), len(hide)), flush=True)

def hi_labels(h, f3, o, uv, wed, pts):
    """number of the sculpt's own unwrap island for every light triangle (bake.Flesh numbers them the same way)"""
    q, u = h["quad"], h["quv"]; T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); U = np.concatenate([u[:, [0, 1, 2]], u[:, [0, 2, 3]]]); W, V, tri = wedges(T, U); lab = islands(tri, V, W); key = lambda p, v: p.astype(np.int64) * 4000003 + np.round(v[:, 0] * 1e6).astype(np.int64) * 7 + np.round(v[:, 1] * 1e6).astype(np.int64) * 1000003; wl = np.zeros(len(W), int); wl[tri.ravel()] = np.repeat(lab, 3); a = key(W, V); i = np.argsort(a); k = key(pts[wed[o[:, 0]]], uv[o[:, 0]]); j = np.searchsorted(a[i], k); assert (a[i][j] == k).all(); return wl[i][j]

def islands(o, uv, wed):
    """connected pieces of the unwrap"""
    from scipy.sparse.csgraph import connected_components
    n = len(uv); e = np.concatenate([o[:, :2], o[:, 1:]]); _, l = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False); return np.unique(l[o[:, 0]], return_inverse=True)[1]

def eyes(bag):
    d = np.load(C + "eyes.npz"); P = body.bind(); i = body.IX["Head"]; x = d["co"].astype(float) @ P.A[i].T + P.t[i]; t = d["tris"]; pt = d["part"]; w = np.zeros((1, NB)); w[0, NX[P_ + "Head"]] = 1; n = 0
    for k in np.unique(pt):
        m = np.nonzero(pt == k)[0]; r = np.full(len(x), -1); r[m] = np.arange(len(m)); T = r[t[(r[t] >= 0).all(1)]].astype(np.int32); X = x[m]; c = (X.min(0) + X.max(0)) / 2; f = unit(P.R[i] @ np.array((0, -1., 0))); up = unit(P.R[i] @ np.array((0, 0, 1.))); s = np.cross(up, f); rad = np.ptp(X, axis=0).max() / 2; ball = len(m) > 1500 and np.abs(np.linalg.norm(X - c, axis=1) - rad).mean() < .15 * rad
        q = X - c; a = np.arctan2(np.linalg.norm(np.c_[q @ s, q @ up], axis=1), q @ f); g = np.arctan2(q @ up, q @ s); uv = np.c_[a * rad * np.cos(g), a * rad * np.sin(g)] if ball else np.c_[q @ s, q @ up]
        if ball: keep = np.degrees(a[T]).max(1) < 80; T = T[keep]
        o = slim(X, np.arange(len(X)), uv, T, 150 if ball else min(60, len(T)), cap=None); u, inv = np.unique(o, return_inverse=True); tt = inv.reshape(-1, 3).astype(np.int32); bag.add("eye%d" % k, "body", X[u], kit.vertex_normals(X[u], tt), np.repeat(w, len(u), 0), tt, uv[o] * (PRIO["eye"] if ball else 1.6), "eye%d" % k, ("eyes", int(k))); n += len(o)
    print("  eyes   %5d tris" % n, flush=True)

# ---------------------------------------------------------------- iron and wraps
def iron(bag):
    import iron as I, wraps as Wr
    one = lambda n: (np.arange(NB) == NX[n]).astype(float); cnt = {}
    for f, mod in (("iron", I), ("wraps", Wr)):
        for p in mod.build("lo"):
            x = p["co"].astype(float); n = p["name"]; b = P_ + p["bone"] if p["bone"] else None; c = x.mean(0); mat = "cloth" if f == "wraps" else "body"
            if n.startswith("chain_") or n == "ring": w = np.repeat(one(P_ + "Hips")[None], len(x), 0)          # chain_on_robe() replaces it once the robe is there
            elif n.startswith("strand"):
                s = "L" if c[0] > .065 else "R" if c[0] < -.065 else "C"; z = [R.HEADS[NX["Strand%s_1" % s]][2], R.HEADS[NX["Strand%s_2" % s]][2], R.TAILS[NX["Strand%s_2" % s]][2]]; L = along(x[:, 2], z); m = ss((z[0] - x[:, 2]) / .05)[:, None]; w = one(P_ + "Head")[None] * (1 - m) + m * (L[:, :1] * one("Strand%s_1" % s) + L[:, 1:] * one("Strand%s_2" % s))
            elif "stub" in n or "link" in n: k = "ChainWrist_1" if x[:, 2].mean() > 1 else "ChainAnkle_1"; w = np.repeat(one(k)[None], len(x), 0)
            elif n.startswith(("strap", "buckle")) or ("ForeArm" in (p["bone"] or "")): s = "Left" if c[0] > 0 else "Right"; w = np.repeat(one(s + "ForeArmTwist")[None], len(x), 0)
            elif n.startswith("wrap") and "W" in p: w = under_iron(x, wide(p["W"].astype(float)), "ankle")
            else: w = np.repeat(one(b)[None], len(x), 0)
            bag.add(n, mat, x, p.get("n", kit.vertex_normals(x, p["tris"])), w, p["tris"], p["uv"].astype(float), np.array(["%s:%s" % (f, i) for i in p["isl"]]), (f, n)); k = n.split("_")[0]; cnt[k] = cnt.get(k, 0) + len(p["tris"])
    print("  iron and wraps", cnt, flush=True)

def chain_on_robe(bag):
    """every link moves like the spot of the finished robe it lies on, evened out along the chain: with weights of its own (or cut to other bones than its neighbour's) links drift up to 19 cm apart when he runs"""
    r = next(p for p in bag.p if p["name"] == "robe"); L = [p for p in bag.p if p["name"].startswith("chain_")]; t, w, _ = kit.BVH(r["x"], r["t"]).closest(np.array([p["x"].mean(0) for p in L])); W = (w[:, :, None] * r["W"][r["t"][t]]).sum(1)
    for _ in range(2): q = W.copy(); q[1:-1] = .25 * W[:-2] + .5 * W[1:-1] + .25 * W[2:]; W = q
    # the big ring is part of the chain: with the two links that hold it, it moves as one piece
    nm = [p["name"] for p in L]; k = [nm.index(n) for n in ("chain_ring_link_a", "chain_ring_link_b") if n in nm]; g = W[k].mean(0); W[k] = g; W = limit(W)
    for p, w in zip(L, W): p["W"] = np.repeat(w[None], len(p["x"]), 0)
    for p in bag.p:
        if p["name"] == "ring": p["W"] = np.repeat(W[k[0]][None], len(p["x"]), 0)

# ---------------------------------------------------------------- cloth
def cloth(bag, name, target, weigh):
    d = np.load(C + "cloth_%s.npz" % name); x = d["co"].astype(float); W = twist_arm(x, wide(d["W"].astype(float))); W = weigh(x, W, d["tris"]); W = smooth_w(W, d["tris"], len(x), 6 if name != "belt" else 0); o = slim(x, d["wid"].astype(np.int32), d["uv"], d["ptri"], target, cap=.12, seam=.06, flat=3e-5); wid = d["wid"]; p, inv = np.unique(wid[o], return_inverse=True); t = inv.reshape(-1, 3).astype(np.int32); X = x[p]
    n = kit.vertex_normals(X, t); names = d["names"]; bag.add(name, "cloth", X, n, W[p], t, d["uv"][o], np.array(["%s/%s" % (name, names[i]) for i in d["pid"][o[:, 0]]]), ("cloth", name), lab=d["pid"][o[:, 0]]); print("  %-6s %5d tris" % (name, len(t)), flush=True)

class Bag:
    def __init__(s): s.p = []
    def add(s, name, mat, x, n, W, t, uv, isl, src, **meta):
        t = np.asarray(t, np.int32); u, inv = np.unique(t, return_inverse=True); s.p.append(dict(name=name, mat=mat, x=x[u], n=unit(n[u]), W=limit(W[u]), t=inv.reshape(-1, 3).astype(np.int32), uv=np.asarray(uv, float), isl=np.array([isl] * len(t)) if isinstance(isl, str) else np.asarray(isl), src=src, **{k: (v[u] if k[:2] == 'v_' else v) for k, v in meta.items()}))
    def tris(s, mat=None): return sum(len(p["t"]) for p in s.p if mat in (None, p["mat"]))

def packed(bag, quick):
    for mat in ("body", "cloth"):
        ps = [p for p in bag.p if p["mat"] == mat]; tr = {}
        for p in ps:
            for q in np.unique(p["isl"]): tr.setdefault(str(q), p["uv"][p["isl"] == q])          # the same island in several parts is packed once
        names = sorted(tr); I = [tr[n] for n in names]; sig = [(n, len(i), round(float(np.abs(i).sum()), 5)) for n, i in zip(names, I)]; f = C + "pack_%s.pkl" % mat; old = pickle.load(open(f, "rb")) if os.path.exists(f) else None
        if old and old[0] == sig: s, M = old[1:]
        else: s, M, fill = pack.pack(I, G=256 if quick else 512, steps=4 if quick else 7); pickle.dump((sig, s, M), open(f, "wb")); print("  %s atlas: %d islands, fill %.2f, %.2f mm a texel at 2048" % (mat, len(names), fill, 1e3 / s / 2048), flush=True)
        M = dict(zip(names, M))
        for p in ps:
            p["auv"] = np.zeros_like(p["uv"])
            for q in np.unique(p["isl"]): m = p["isl"] == q; p["auv"][m] = pack.apply(M[str(q)], p["uv"][m].reshape(-1, 2)).reshape(-1, 3, 2)

if __name__ == "__main__":
    t0 = time.time(); bag = Bag(); lay = [(np.load(C + "cloth_%s.npz" % n)["co"].astype(float), np.load(C + "cloth_%s.npz" % n)["tris"]) for n in ("robe", "hood", "shred", "loin", "belt")]
    flesh(bag, lay, BUDGET["flesh"]); eyes(bag); iron(bag)
    for n, w in (("robe", robe_weights), ("hood", hood_weights), ("shred", lambda x, W, t: W), ("loin", loin_weights), ("belt", belt_weights)): cloth(bag, n, BUDGET[n], w)
    chain_on_robe(bag)
    print("total %d tris (%d body, %d cloth), %d points, %.0fs" % (bag.tris(), bag.tris("body"), bag.tris("cloth"), sum(len(p["x"]) for p in bag.p), time.time() - t0), flush=True); packed(bag, "--quick" in sys.argv)
    pickle.dump(dict(parts=bag.p, bones=R.BONES, chains=R.CHAINS), open(C + "game.tmp", "wb")); os.replace(C + "game.tmp", C + "game.pkl"); print("done %.0fs" % (time.time() - t0))
