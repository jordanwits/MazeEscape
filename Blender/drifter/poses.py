"""Puts the finished, rigged mesh into poses with plain linear skinning, four bones a vertex: exactly what Unity will do with it.
Poses come from the game's own clips (cache/clips.npz) or are written by hand as turns on the T-pose."""
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def rot(ax, deg): ax = np.asarray(ax, float) / np.linalg.norm(ax); a = np.radians(deg); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
X, Y, Z = np.eye(3)
def fist(side, k, amount=1.0):
    """curls the fingers; k = +1 left, -1 right"""
    o = {}
    for f, c in (("Index", (62, 88, 48)), ("Middle", (68, 92, 50)), ("Ring", (72, 92, 50)), ("Pinky", (76, 88, 48))):
        for j, a in enumerate(c): o["%sHand%s%d" % (side, f, j + 1)] = rot(Y, k * a * amount)
    o[side + "HandThumb1"] = rot((k * .25, .25, -.94), -k * 6 * amount) @ rot((k * .7, .7, 0), k * 24 * amount); o[side + "HandThumb2"] = rot((k * .5, .75, -.35), k * 26 * amount); o[side + "HandThumb3"] = rot((k * .5, .75, -.35), k * 42 * amount); return o
HAND = {}
HAND["stand"] = dict(LeftArm=rot(Y, 70) , RightArm=rot(Y, -70), LeftForeArm=rot(Z, -14), RightForeArm=rot(Z, 14), LeftShoulder=rot(Y, 4), RightShoulder=rot(Y, -4), Head=rot(X, 6), **{s + "Hand%s%d" % (f, j): rot(Y, k * a) for s, k in (("Left", 1), ("Right", -1)) for f, b in (("Index", 10), ("Middle", 14), ("Ring", 17), ("Pinky", 20)) for j, a in ((1, b), (2, b * 1.5), (3, b))})
HAND["flash"] = dict(HAND["stand"], RightShoulder=rot(Z, 8), RightArm=rot(Z, 68) @ rot(Y, -24), RightForeArm=rot(Z, 34) @ rot(Y, 10), Head=rot(X, 3) @ rot(Z, 8), Spine1=rot(Z, 6), LeftUpLeg=rot(X, -14) @ rot(Y, -3), LeftLeg=rot(X, 21.8), LeftFoot=rot(X, -7.8), RightUpLeg=rot(X, 9) @ rot(Y, 4), RightLeg=rot(X, 7), RightFoot=rot(X, -16) @ rot(Z, 14), RightGrip="swing")
HAND["carry"] = dict(HAND["stand"], LeftArm=rot(Y, 72) @ rot(X, 4), LeftForeArm=rot(Z, -20), RightShoulder=rot(Y, -3), RightArm=rot(X, 12) @ rot(Y, -68), RightForeArm=rot(Z, 52), RightHand=rot(Z, -4) @ rot(Y, -6) @ rot(Z, -26), Head=rot(X, 4) @ rot(Z, -10), Neck=rot(Z, -5), Spine1=rot(Z, 4), Spine2=rot(X, 2), LeftUpLeg=rot(X, -12) @ rot(Y, -3), LeftLeg=rot(X, 22.3), LeftFoot=rot(X, -10.3), RightUpLeg=rot(X, 9) @ rot(Y, 4), RightLeg=rot(X, 7), RightFoot=rot(X, -16) @ rot(Z, 14), RightGrip="swing")
HAND["fists"] = dict(LeftArm=rot(Z, -72) @ rot(Y, 18), RightArm=rot(Z, 72) @ rot(Y, -18), LeftForeArm=rot(Z, -62), RightForeArm=rot(Z, 62), **fist("Left", 1), **fist("Right", -1))
HAND["reach"] = dict(LeftShoulder=rot(Y, -14), LeftArm=rot(Y, -58), LeftForeArm=rot(Z, -20), RightArm=rot(Y, -70), Head=rot(X, -14))
BARS = dict(torch=.0216, bar=.0143); FINGERS = ("Index", "Middle", "Ring", "Pinky"); _W = {}
def wrap(G, r, tilt=15.):
    """closes the right hand round a bar of radius r, worked out on the T-pose: the bar is laid into the palm, every finger joint bends until its skin touches it, and the thumb
    comes round from the other side next to the index finger. Gives ({joint: its own turn}, a point on the bar, its direction, the way the knuckles face)"""
    import pickle
    g_ = os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl"; saved = os.path.dirname(g_) + "/wrap_%d.pkl" % round(r * 1e4)
    if (r, tilt) not in _W and os.path.exists(saved) and os.path.getmtime(saved) > max(os.path.getmtime(g_), os.path.getmtime(os.path.abspath(__file__))): _W[(r, tilt)] = pickle.load(open(saved, "rb"))
    if (r, tilt) in _W: return _W[(r, tilt)]
    from scipy.optimize import least_squares          # only in the system's Python; Blender reads the saved result
    N = [n.replace("mixamorig:", "") for n in G["names"]]; h = {n: np.array(G["heads"][q], float) for n, q in zip(N, G["names"])}; p = next(q for q in G["parts"] if q["name"] == "hand_r"); x = np.asarray(p["xt"], float); W = np.asarray(p["W"], float); lab = W.argmax(1); J = lambda f, j: "RightHand%s%d" % (f, j); own = lambda *b: np.isin(lab, [N.index(q) for q in b])
    t = np.radians(tilt); a = np.array([-np.sin(t), -np.cos(t), 0]); mid = (h[J("Middle", 1)] + h[J("Ring", 1)]) / 2; c = np.array([mid[0] + .013, mid[1], 0]); off = lambda q, o: np.linalg.norm((q - o) - ((q - o) @ a)[:, None] * a, axis=1)
    palm = x[own("RightHand", *(J(f, 1) for f in FINGERS))]; z = 1.36
    while off(palm, c + (0, 0, z)).min() > r + .0002 and z < 1.5: z += .0002
    c = c + (0, 0, z); L = {}
    def chain(bones, turns, V):
        """world turn and head of each bone, and the skinned points V (index array)"""
        R = np.eye(3); q = h["RightHand"]; prev = "RightHand"; A = {"RightHand": (np.eye(3), np.zeros(3))}
        for b in bones: q = q + R @ (h[b] - h[prev]); R = R @ turns.get(b, np.eye(3)); A[b] = (R, q - R @ h[b]); prev = b
        w = np.stack([W[V, N.index(b)] for b in A], 1); w /= np.maximum(w.sum(1, keepdims=True), 1e-9); return sum(w[:, [k]] * (x[V] @ A[b][0].T + A[b][1]) for k, b in enumerate(A)), A
    deep = {}
    for f in FINGERS:          # all three joints close together; once a link touches, it and the ones before it stop and the rest go on
        b = [J(f, j) for j in (1, 2, 3)]; tip = x[own(b[2])]; d = h[b[2]] - h[b[0]]; e = [h[b[0]], h[b[1]], h[b[2]], tip[np.argmax((tip - h[b[2]]) @ d)]]; ax = np.cross(d, (0, 0, -1)); g = np.zeros(3); top = np.array([85., 105., 70.]); speed = np.array([1., 1.12, .72]); go = np.ones(3, bool)
        V = []
        for k in range(3): q = np.nonzero(own(b[k]))[0]; l = e[k + 1] - e[k]; V.append(q[((x[q] - e[k]) @ l) / (l @ l) > (.45 if k == 0 else .15)])
        while go.any():
            n = np.minimum(g + speed * go, top); y = [off(chain(b, {q: rot(ax, w) for q, w in zip(b, n)}, v)[0], c).min() for v in V]; hit = [k for k in range(3) if y[k] < r - (.0012 if k == 0 else .0004)]
            if hit: go[:hit[-1] + 1] = False
            else: g = n
            go &= g < top - 1e-6
        gap = lambda g_: np.array([off(chain(b, {q: rot(ax, w) for q, w in zip(b, g_)}, v)[0], c).min() for v in V]) - r - .0003          # then the finger snuggles up to the bar along its whole length
        g = least_squares(lambda g_: np.r_[np.where(gap(g_) < 0, 4, 1) * gap(g_) * (1, 1, 1.5), 2e-5 * (g_ - (55, 65, 40))], np.clip(g, (5, 5, 13), top - 1), bounds=([4, 4, 12], top), diff_step=.01).x
        T = {q: rot(ax, w) for q, w in zip(b, g)}; L.update(T); deep[f] = [round(float(1e3 * (off(chain(b, T, v)[0], c).min() - r)), 1) for v in V]
    # the thumb comes from the wrist side and goes under the bar, against the fingers, its pad on the bar and its nail outwards. Bending axis and starting pose are those of the game's own swing clip
    b = [J("Thumb", j) for j in (1, 2, 3)]; u = np.array([.421, .008, -.907]); pad = np.array([-.435, .879, -.195]); V = np.nonzero(own(*b))[0]; s2, s3 = own(b[1])[V], own(b[2])[V]; ib = [J("Index", j) for j in (1, 2, 3)]; I = chain(ib, L, np.nonzero(own(*ib))[0])[0]
    from scipy.spatial import cKDTree
    KI = cKDTree(I); si = ((I - c) @ a).max(); e1 = np.cross((0, 0, 1.), -a); e1 *= np.sign(e1[0]) / np.linalg.norm(e1); end = np.array(G["tails"]["mixamorig:" + b[2]], float)
    def turns(v): m = np.linalg.norm(v[:3]) + 1e-12; return {b[0]: rot(v[:3], np.degrees(m)), b[1]: rot(u, np.degrees(v[3])), b[2]: rot(u, np.degrees(v[4]))}
    def side(q): q = q - c; return np.arctan2(-q[2], q @ e1)          # 0 = wrist side, 90 degrees = under the bar, 180 = finger side
    v0 = np.array([.848, .318, .536, .28, .63]); most = lambda q, lo, hi: max(lo - q, 0) + max(q - hi, 0)
    def cost(v):
        y, A = chain(b, turns(v), V); d = off(y, c); t_ = (y - c) @ a; gap = KI.query(y)[0]; q = [A[n][0] @ p_ + A[n][1] for n, p_ in ((b[1], h[b[1]]), (b[2], h[b[2]]), (b[2], end))]; m = q[2] - c; m -= a * (m @ a); face = (A[b[2]][0] @ pad) @ (-m / np.linalg.norm(m))
        return np.r_[(np.maximum(r + .0003 - d, 0) * 4), (d[s3].min() - r - .0004) * 20, (d[s2].min() - r - .0012) * 8, np.maximum(.0030 - gap, 0) * 3, (t_[s3].mean() - si - .005) * 3, .05 * most(side(q[0]), -.5, .6), .05 * most(side(q[1]), .8, 1.9), .05 * most(side(q[2]), 1.6, 2.9), .03 * max(.85 - face, 0), .006 * (v[:3] - v0[:3]), .006 * (v[3:] - v0[3:])]
    best = min((least_squares(cost, v0 + d_, bounds=([-1.8, -1.8, -1.8, -.1, 0], [1.8, 1.8, 1.8, 1.0, 1.3]), diff_step=1e-3) for d_ in np.array([[0, 0, 0, 0, 0], [.3, 0, 0, 0, 0], [-.3, 0, 0, .2, 0], [0, .3, 0, 0, .2], [0, -.3, 0, 0, 0], [0, 0, .3, 0, 0], [0, 0, -.3, .2, .2]])), key=lambda q: q.cost); L.update(turns(best.x)); y, A = chain(b, turns(best.x), V); d = off(y, c); q = [A[n][0] @ p_ + A[n][1] for n, p_ in ((b[1], h[b[1]]), (b[2], h[b[2]]), (b[2], end))]
    _W[(r, tilt)] = (L, c, a, np.array([-1., 0, 0])); pickle.dump(_W[(r, tilt)], open(saved, "wb")); _W["say"] = "bar %.1f mm: thumb pad %.1f mm, middle %.1f mm off the bar, deepest %.1f, %.1f mm from the index finger; goes round at %s degrees; turns %s; fingers %s" % (1e3 * r, 1e3 * (d[s3].min() - r), 1e3 * (d[s2].min() - r), 1e3 * (d.min() - r), 1e3 * KI.query(y)[0].min(), [round(np.degrees(side(p_)).item()) for p_ in q], best.x.round(2), deep); return _W[(r, tilt)]
def ready():
    """works out the grips before Blender needs them"""
    import pickle; G = pickle.load(open(os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl", "rb")); [wrap(G, r) for r in BARS.values()]
def joints(G, pose):
    """pose may end in +torch or +bar: the right hand then closes round that instead of the way the clip has it"""
    hold = None
    if "+" in pose: pose, hold = pose.split("+")
    names = [n.replace("mixamorig:", "") for n in G["names"]]; par = {n: (p or "").replace("mixamorig:", "") for n, p in zip(names, G["parents"])}; h0 = {n: np.array(G["heads"][q]) for n, q in zip(names, G["names"])}; R, P = {}, {}
    if pose in HAND:
        L = dict(HAND[pose]); D = None
        for s in ("Left", "Right"):          # fingers closed around something: taken from the crowbar clip, turn by turn
            if s + "Grip" in L: c = np.load(HERE + "/cache/clips.npz"); q = dict(zip(c[L[s + "Grip"] + "_n"], c[L[s + "Grip"] + "_D"])); L.update({n: q[par[n]].T @ q[n] for n in names if n.startswith(s + "Hand") and n != s + "Hand"})
    else: c = np.load(HERE + "/cache/clips.npz"); D = dict(zip(c[pose + "_n"], c[pose + "_D"]))
    own = wrap(G, BARS[hold])[0] if hold else {}
    for n in names:
        p = par[n]; up = R[p] if p else np.eye(3); R[n] = up @ own[n] if n in own else (D.get(n, up) if D is not None else up @ L.get(n, np.eye(3))); P[n] = P[p] + R[p] @ (h0[n] - h0[p]) if p else h0[n].copy()
    return names, h0, R, P
def skin(G, pose, shift=False):
    """[(positions, normals)] for every part, feet on the ground"""
    names, h0, R, P = joints(G, pose); A = np.array([R[n] for n in names]); t = np.array([P[n] - R[n] @ h0[n] for n in names]); out = []
    for p in G["parts"]: M = np.einsum("vb,bij->vij", p["W"], A); x = np.einsum("vij,vj->vi", M, p["xt"]) + p["W"] @ t; n = np.einsum("vij,vj->vi", M, p["nt"]); out.append((x, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)))
    lo = min(x[:, 2].min() for x, _ in out); c = P["Hips"][:2] - h0["Hips"][:2]; s = np.array([-c[0], -c[1], -lo + .001]); return ([(x + s, n) for x, n in out], s) if shift else [(x + s, n) for x, n in out]
def grip(G, pose, side="Right"):
    """middle of the closed fist, the direction out of its thumb side, and the way the knuckles face"""
    _, h0, R, P = joints(G, pose); s = skin(G, pose, True)[1]
    if "+" in pose: _, c, a, k = wrap(G, BARS[pose.split("+")[1]]); H = R["RightHand"]; return P["RightHand"] + H @ (c - h0["RightHand"]) + s, H @ a, H @ k
    c = {f: np.mean([P["%sHand%s%d" % (side, f, k)] for k in (1, 2, 3)], 0) for f in ("Index", "Middle", "Ring", "Pinky")}; m = np.mean(list(c.values()), 0); a = c["Index"] - c["Pinky"]; a /= np.linalg.norm(a); k = P[side + "HandMiddle2"] - P[side + "Hand"]; k -= a * (k @ a); wr = P[side + "Hand"] - m; return m + s + (P[side + "Hand"] - P[side + "HandMiddle1"]) * .10, a, k / np.linalg.norm(k)
def apply(M, G, pose):
    S = skin(G, pose)
    for g, (ob, ps, o, W) in M.items(): i = [k for k, q in enumerate(G["parts"]) if q["group"] == g]; ob.data.vertices.foreach_set("co", np.concatenate([S[k][0] for k in i]).astype(np.float32).ravel()); ob.data.normals_split_custom_set_from_vertices(np.concatenate([S[k][1] for k in i]).astype(np.float32)); ob.data.update()
