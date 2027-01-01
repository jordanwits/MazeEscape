"""Puts the finished, rigged mesh into poses with plain linear skinning, four bones a vertex: exactly what Unity will do with it.
Poses come from the game's own clips (cache/clips.npz) or are written by hand as turns on the T-pose."""
import os
import numpy as np
import drive
HERE = os.path.dirname(os.path.abspath(__file__))
def rot(ax, deg): ax = np.asarray(ax, float) / np.linalg.norm(ax); a = np.radians(deg); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
X, Y, Z = np.eye(3); SPREAD = float(os.environ.get("SUIT_SPREAD", 0))          # degrees; in Unity the avatar's own resting pose does it (CharacterModelSetup.armSpread)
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
def rest(side, k, bend, close=(2, 0, -3, -7)):
    """a hand that hangs: fingers a little closed and lying side by side, thumb beside the index finger; k = +1 left, -1 right"""
    o = {"%sHand%s%d" % (side, f, j): (rot(Z, k * c) if j == 1 else np.eye(3)) @ rot(Y, k * a) for f, b, c in zip(("Index", "Middle", "Ring", "Pinky"), bend, close) for j, a in ((1, b), (2, b * 1.45), (3, b * .85))}; o[side + "HandThumb1"] = rot((k * .25, .25, -.94), -k * 24) @ rot((k * .7, .7, 0), k * 14); o[side + "HandThumb2"] = rot((k * .5, .75, -.35), k * 8); o[side + "HandThumb3"] = rot((k * .5, .75, -.35), k * 14); return o
# for the first picture: tired and wary. Weight on his left leg (left hip up, left shoulder down), the other leg loose in front, chest turned to his left, head forward; his light and his eyes go to whoever stands there
HAND["hero"] = dict(HAND["stand"], Hips=rot(Y, -4) @ rot(Z, -3), Spine=rot(Y, 4) @ rot(X, 3), Spine1=rot(Y, 3) @ rot(X, 4) @ rot(Z, 4), Spine2=rot(Y, 3) @ rot(X, 3) @ rot(Z, 7), Neck=rot(Y, -2) @ rot(X, 11) @ rot(Z, 4), Head=rot(Y, -1) @ rot(X, -15) @ rot(Z, 7),
                    LeftShoulder=rot(Y, 7), LeftArm=rot(X, -6) @ rot(Y, 73) @ rot(X, 6), LeftForeArm=rot(Z, -17), LeftHand=rot(Y, 5) @ rot(Z, 3), **rest("Left", 1, (13, 18, 23, 28)),
                    RightShoulder=rot(Y, 5) @ rot(Z, 4), RightArm=rot(Z, 28) @ rot(Y, -66) @ rot(X, -54), RightForeArm=rot(Z, 57) @ rot(X, 24), RightHand=rot(X, 24) @ rot(Z, -36) @ rot(Y, -8), RightGrip="swing",
                    LeftUpLeg=rot(Y, 9) @ rot(X, -2), LeftLeg=rot(X, 4), LeftFoot=rot(Z, 10), RightUpLeg=rot(Y, 17) @ rot(X, -23) @ rot(Z, -20), RightLeg=rot(X, 29), RightFoot=np.eye(3))
# walking, his light on the floor ahead and to his right
HAND["light"] = dict(HAND["carry"], RightShoulder=rot(Y, 5) @ rot(Z, 16), RightArm=rot(Z, 1) @ rot(Y, -70) @ rot(X, -10), RightForeArm=rot(Z, 5) @ rot(X, -18), RightHand=rot(X, -18) @ rot(Z, -34) @ rot(Y, -7), Head=rot(X, 6) @ rot(Z, -11))
AIM = dict(hero=(25, -14), carry=(8, -22), light=(-31, -30))          # where his light goes: to his left of straight ahead, up, degrees
BARS = dict(torch=.0216, bar=.0143); FINGERS = ("Index", "Middle", "Ring", "Pinky"); _W = {}
def wrap(G, r, tilt=15.):
    """closes the right hand round a bar of radius r, worked out on the T-pose: the bar is laid into the palm, every finger joint bends until its skin touches it, and the thumb
    comes round from the other side next to the index finger. Gives ({joint: its own turn}, a point on the bar, its direction, the way the knuckles face)"""
    import pickle
    g_ = os.environ.get("SUIT_PKL") or HERE + "/cache/game.pkl"; saved = os.path.dirname(g_) + "/wrap_%d.pkl" % round(r * 1e4)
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
def solved(hold):
    """the game's own grip for +torch or +bar, worked out by holds.py on the real item and prepared by grips.py; None if that has not been run"""
    import pickle; f = HERE + "/cache/grips.pkl"
    if "grips" not in _W: _W["grips"] = pickle.load(open(f, "rb")) if os.path.exists(f) and not os.environ.get("SUIT_WRAP") else {}
    return _W["grips"].get(hold)
def item(G, pose):
    """4x4 matrix that puts the raw points of the item's file into his hand, or None"""
    q = solved(pose.split("+")[1]) if "+" in pose else None
    if q is None: return None
    _, h0, R, P = joints(G, pose); s = skin(G, pose, True)[1]; H = np.eye(4); H[:3, :3] = R["RightHand"]; H[:3, 3] = P["RightHand"] - R["RightHand"] @ h0["RightHand"] + s; return H @ q["item"]
def ready():
    """works out the grips before Blender needs them"""
    if all(solved(k) for k in BARS): return
    import pickle; G = pickle.load(open(os.environ.get("SUIT_PKL") or HERE + "/cache/game.pkl", "rb")); [wrap(G, r) for r in BARS.values()]
def twist(q, a):
    """degrees that the turn q goes round the axis a (the rest of it is swing)"""
    w = np.sqrt(max(1 + np.trace(q), 1e-12)) / 2; return np.degrees(2 * np.arctan2(np.array([q[2, 1] - q[1, 2], q[0, 2] - q[2, 0], q[1, 0] - q[0, 1]]) @ a / (4 * w), w))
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
    if D is not None and SPREAD:          # his arms are held further out than the clips have them, seen from his chest
        for s, k in (("Left", 1), ("Right", -1)): M = rot(D["Spine2"] @ -Y if "Spine2" in D else -Y, SPREAD * k); D = {n: M @ q if n.startswith(s) and ("Arm" in n or "Hand" in n) else q for n, q in D.items()}
    own = {} if not hold else solved(hold)["own"] if solved(hold) else wrap(G, BARS[hold])[0]
    held = (solved(hold) or {}) if hold and pose in AIM else {}
    if "arm" in held: L.update(held["arm"])
    for n in names:
        p = par[n]; up = R[p] if p else np.eye(3); R[n] = rot(Z, AIM[pose][0]) @ rot(X, -AIM[pose][1]) @ held["hand"] if n == "RightHand" and "hand" in held else up @ own[n] if n in own else (D.get(n, up) if D is not None else up @ L.get(n, np.eye(3))); P[n] = P[p] + R[p] @ (h0[n] - h0[p]) if p else h0[n].copy()
    for f, w in (("LeftForeArm", "LeftHand"), ("RightForeArm", "RightHand")): a = (h0[w] - h0[f]) / np.linalg.norm(h0[w] - h0[f]); R[f] = R[f] @ rot(a, .5 * twist(R[f].T @ R[w], a))          # half of the hand's turn goes to the forearm, as Unity's avatar has it: all of it on the wrist wrings the skin thin
    return names, h0, R, P
# The clips were made on other legs. Per clip, scaled to his leg length: hip joint seen from the hips, hip to knee, knee to ankle, ankle to ball, ball to tip of the toes (metres, his left side; the right one mirrors it)
_CW = ((.1137, -.0073, -.1162), (0, -.0216, -.3601), (0, .0497, -.5044), (0, -.1619, -.1012), (0, -.0946, 0)); _SG = ((.0880, -.0011, -.0576), (.0086, .0243, -.4550), (-.0086, .0248, -.4111), (.0180, -.1327, -.0838), (.0068, -.0640, .0022))
LEGS = dict(idle=_SG, run=_SG, sneak=_CW, side=_CW, crouch=((.0801, .0156, -.0659), (0, -.0034, -.4330), (0, .0297, -.4335), (0, -.1045, -.0852), (0, -.0905, 0)), swing=((.0957, .0006, -.0698), (.0026, .0054, -.4259), (-.0026, .0216, -.4411), (.0039, -.1465, -.0756), (-.0015, -.1049, -.0018)), walk=((.0911, .0048, -.0563), (.0336, .0231, -.4267), (.0300, .0419, -.4355), (.0211, -.1633, -.0999), (.0096, -.0733, .0061)))
def feet(G, pose, names, h0, R, P):
    """What Unity's foot IK does in the game, plus the last centimetre: the turns of a clip copied onto other legs leave a carrying boot in the air. So the ankles go where the clip has them as seen from the hip joints, the knees follow,
    and a foot that carries him stands flat on the floor (or on its toes, if the clip has the heel up). Changes the legs in R and P, returns the height of the floor"""
    pose = pose.split("+")[0]; rig = LEGS.get(pose.rstrip("0123456789")) if pose not in HAND else None; unit = lambda v: v / np.linalg.norm(v); yaw = lambda M: rot(Z, np.degrees(np.arctan2(*((M @ -Y)[:2] * (1, -1))))); par = {n: (q or "").replace("mixamorig:", "") for n, q in zip(names, G["parents"])}; leg, low, air, drop = {}, {}, {}, {}
    for s, k in (("Left", 1), ("Right", -1)):
        u, l, f, t = (s + q for q in ("UpLeg", "Leg", "Foot", "ToeBase"))
        if rig: v = [np.array(q) * (k, 1, 1) for q in rig]; g = (np.linalg.norm(h0[l] - h0[u]) + np.linalg.norm(h0[f] - h0[l])) / (np.linalg.norm(v[1]) + np.linalg.norm(v[2])); v = [q * g for q in v]; a = R[u] @ v[1] + R[l] @ v[2]; b = R["Hips"] @ v[0] + a; leg[s] = a; low[s] = min((b + R[f] @ np.array([0, .055, v[3][2]]))[2], (b + R[f] @ v[3])[2], (b + R[f] @ v[3] + R[t] @ v[4])[2])
        else: leg[s] = P[f] - P[u]; low[s] = 0
    for s in leg:
        u, l, f, t = (s + q for q in ("UpLeg", "Leg", "Foot", "ToeBase")); air[s] = low[s] - min(low.values()); air[s] *= air[s] > .017; pitch, roll, toes = (np.degrees(np.arcsin(q)) for q in ((R[f] @ -Y)[2], (R[f] @ X)[2], (R[t] @ -Y)[2]))
        if not air[s]:
            if -12 < pitch < 18 and abs(roll) < 12: R[f] = R[t] = yaw(R[f])
            elif abs(toes) < 30: w = yaw(R[t]); R[f] = w @ rot(X, -pitch); R[t] = w @ rot(X, max(-pitch - 50, 0))          # the boot bends over the ball without twisting, and not further than that
        z = []
        for p in G["parts"]:
            if p["name"] in ("shoe", "sole"): w = p["W"][:, [names.index(f), names.index(t)]]; i = w.sum(1) > .5; w = w[i] / w[i].sum(1, keepdims=True); x = p["xt"][i]; z.append(w[:, 0] * ((x - h0[f]) @ R[f][2]) + w[:, 1] * ((h0[t] - h0[f]) @ R[f][2] + (x - h0[t]) @ R[t][2]))
        if not any(len(q) for q in z): x = h0[f] + np.array([(0, .075, -h0[f][2]), (0, -.10, -h0[f][2])]); z = [(x - h0[f]) @ R[f][2]]          # a look at parts without the shoes: heel and ball of the sole
        drop[s] = -min(q.min() for q in z if len(q))
    size = {s: (np.linalg.norm(h0[s + "Leg"] - h0[s + "UpLeg"]), np.linalg.norm(h0[s + "Foot"] - h0[s + "Leg"])) for s in leg}; hip = lambda s: P[s + "UpLeg"][2]
    lo = np.mean([hip(s) + leg[s][2] - drop[s] for s in leg if not air[s]]); lo = max([lo] + [hip(s) - drop[s] - air[s] - np.sqrt(max((.9995 * sum(size[s])) ** 2 - (leg[s][:2] ** 2).sum(), 0)) for s in leg])          # no leg gets longer than it is: then he sinks instead
    for s in leg:
        u, l, f = (s + q for q in ("UpLeg", "Leg", "Foot")); a, b = R[u] @ (h0[l] - h0[u]), R[l] @ (h0[f] - h0[l]); d = leg[s] * (1, 1, 0) + (0, 0, lo + air[s] + drop[s] - hip(s)); l1, l2 = size[s]; D = np.linalg.norm(d); e = d / D
        n = np.cross(a, b); n = unit(n) if np.linalg.norm(n) > .02 * l1 * l2 else unit(np.cross(np.cross(a + b, R[l] @ X), a + b)); e0 = unit(a + b); c = np.cross(e0, e); m = rot(c, np.degrees(np.arctan2(np.linalg.norm(c), e0 @ e))) @ n if np.linalg.norm(c) > 1e-9 else n; m = unit(m - e * (m @ e)); q = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); t1 = e * q + np.cross(e, m) * np.sqrt(max(1 - q * q, 0)); t2 = unit(e * D - t1 * l1); F = lambda t_, n_: (lambda n2: np.stack([t_, n2, np.cross(t_, n2)], 1))(unit(n_ - t_ * (n_ @ t_)))
        R[u] = F(t1, m) @ F(unit(a), n).T @ R[u]; R[l] = F(t2, m) @ F(unit(b), n).T @ R[l]
    for n in names:
        if par[n]: P[n] = P[par[n]] + R[par[n]] @ (h0[n] - h0[par[n]])
    return lo
def turned(a, b, f):
    """the turn that lies the fraction f of the way from a to b"""
    d = a.T @ b; w = np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1)); return a if w < 1e-7 else a @ rot((d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]), np.degrees(w) * f)
def world(G, pose):
    """names, resting joints, world turns and places of the bones with the feet set down, height of the floor. "stand:crouch:.25" is a quarter of the way from one pose to the other, joint by joint"""
    if ":" not in pose: names, h0, R, P = joints(G, pose); return names, h0, R, P, feet(G, pose, names, h0, R, P)
    a, b, f = pose.split(":"); names, h0, Ra, P, _ = world(G, a); Rb = world(G, b)[2]; R, P = {}, {}; f = float(f)
    for n, q in zip(names, G["parents"]): q = (q or "").replace("mixamorig:", ""); R[n] = R[q] @ turned(Ra[q].T @ Ra[n], Rb[q].T @ Rb[n], f) if q else turned(Ra[n], Rb[n], f); P[n] = P[q] + R[q] @ (h0[n] - h0[q]) if q else h0[n].copy()
    A = np.array([R[n] for n in names]); t = np.array([P[n] - R[n] @ h0[n] for n in names]); return names, h0, R, P, min(((np.einsum("vb,bj,vj->v", p["W"], A[:, 2], p["xt"]) + p["W"] @ t[:, 2]).min() for p in G["parts"] if p["name"] in ("shoe", "sole")), default=min(P[q + "Foot"][2] - h0[q + "Foot"][2] for q in ("Left", "Right")))
def skin(G, pose, shift=False):
    """[(positions, normals)] for every part, feet on the ground; the correction shapes of the clothes are in, as far as the bones call for them (drive.py)"""
    names, h0, R, P, lo = world(G, pose); A = np.array([R[n] for n in names]); t = np.array([P[n] - R[n] @ h0[n] for n in names]); out = []
    for p, (xt, nt) in zip(G["parts"], drive.shaped(G, R)): M = np.einsum("vb,bij->vij", p["W"], A); x = np.einsum("vij,vj->vi", M, xt) + p["W"] @ t; n = np.einsum("vij,vj->vi", M, nt); out.append((x, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)))
    c = P["Hips"][:2] - h0["Hips"][:2]; s = np.array([-c[0], -c[1], -lo + .001]); return ([(x + s, n) for x, n in out], s) if shift else [(x + s, n) for x, n in out]
def grip(G, pose, side="Right"):
    """middle of the closed fist, the direction out of its thumb side, and the way the knuckles face"""
    _, h0, R, P = joints(G, pose); s = skin(G, pose, True)[1]
    if "+" in pose: q = solved(pose.split("+")[1]); _, c, a, k = (0, q["at"], q["ahead"], q["up"]) if q else wrap(G, BARS[pose.split("+")[1]]); H = R["RightHand"]; return P["RightHand"] + H @ (c - h0["RightHand"]) + s, H @ a, H @ k
    c = {f: np.mean([P["%sHand%s%d" % (side, f, k)] for k in (1, 2, 3)], 0) for f in ("Index", "Middle", "Ring", "Pinky")}; m = np.mean(list(c.values()), 0); a = c["Index"] - c["Pinky"]; a /= np.linalg.norm(a); k = P[side + "HandMiddle2"] - P[side + "Hand"]; k -= a * (k @ a); wr = P[side + "Hand"] - m; return m + s + (P[side + "Hand"] - P[side + "HandMiddle1"]) * .10, a, k / np.linalg.norm(k)
def apply(M, G, pose):
    S = skin(G, pose)
    for g, (ob, ps, o, W) in M.items(): i = [k for k, q in enumerate(G["parts"]) if q["group"] == g]; ob.data.vertices.foreach_set("co", np.concatenate([S[k][0] for k in i]).astype(np.float32).ravel()); ob.data.normals_split_custom_set_from_vertices(np.concatenate([S[k][1] for k in i]).astype(np.float32)); ob.data.update()
