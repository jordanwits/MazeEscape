"""The Jailor's skin below the throat, sculpted on the finest level of the base body in unit-scale REST space.
Writes cache/d_detail.npz: d (677442,3) displacement on top of base + d_bulk, and masks for whoever paints him.

Two stages, both worked in "left side" coordinates (the right side is looked at in a mirror, then made different):
  shape_*()   medium forms: muscles, slack skin, knuckles, callus pads, toes. Moves vertices.
  Relief      veins, folds, scars, nails, cracks: one height above the shaped skin, made of lines and spots laid on the
              rest surface as d_bulk leaves it. It is a function of the place, not of the mesh, so the texture bake can ask for the same
              lines again at texel size: fine(tri, bary) gives what the mesh was too coarse to hold.

python detail.py            everything (20 to 60 s, longer on a busy machine); --part=belly|arm|leg remakes only that while working on it
Angles round a limb: 0 = front (-y), 90 = outside, 180 = back, 270 = inside. Along it: 0 shoulder/hip, 1 elbow/knee, 2 wrist/ankle."""
import os, sys, time
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree
import body, joints, kit
from sculpt import Clay, ss, noise3, fbm
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"
L = joints.L; MM = 1e-3
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
SETS = {1: dict(Thumb=(80, 81, 82, 83), Index=(76, 77, 78, 79), Middle=(72, 73, 74, 75), Ring=(68, 69, 70, 71), Pinky=(64, 65, 66, 67), T1=(46, 47), T2=(48, 49, 50, 51), T3=(52, 53, 54, 55), T4=(56, 57, 58, 59), T5=(60, 61, 62, 63)),
        -1: dict(Thumb=(84, 85, 86, 87), Index=(88, 89, 90, 91), Middle=(92, 93, 94, 95), Ring=(96, 97, 98, 99), Pinky=(100, 101, 102, 103), T1=(36, 37), T2=(27, 32, 38, 42), T3=(28, 33, 39, 43), T4=(29, 34, 40, 44), T5=(30, 35, 41, 45))}
TOES = ("T1", "T2", "T3", "T4", "T5")

def unit(v): v = np.asarray(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def bell(x, w): return np.exp(-(np.asarray(x) / w) ** 2)
def wrap(a): return (np.asarray(a) + 180) % 360 - 180

VEINS = {      # back of the hand, rest space; v6-v1 carries on the thumb-side vein of the arm, v7-v3 the other one
    "v6": ((.3778, -.0834, .9041), (.3870, -.0827, .8874), (.3962, -.0759, .8700)), "v1": ((.3962, -.0759, .8700), (.4025, -.0856, .8528), (.4107, -.1056, .8351), (.4178, -.1244, .8228), (.4229, -.1388, .8022)),
    "v7": ((.3903, -.0491, .9093), (.3937, -.0586, .8925), (.3966, -.0605, .8756)), "v3": ((.3966, -.0605, .8756), (.4019, -.0624, .8505), (.4124, -.0769, .8295), (.4181, -.0752, .8061), (.4194, -.0703, .7835)),
    "v2": ((.4025, -.0856, .8528), (.4125, -.0871, .8329), (.4237, -.1062, .8149), (.4304, -.1122, .7956)), "v4": ((.4107, -.1056, .8351), (.3980, -.1129, .8438), (.3880, -.1229, .8464)),
    "v5": ((.4124, -.0769, .8295), (.4210, -.0860, .8120), (.4270, -.0920, .7960)), "v8": ((.3966, -.0605, .8756), (.3975, -.0680, .8720), (.3962, -.0759, .8700))}

class Limb:
    """a chain of joints with round coordinates: s along it (1 per segment), phi degrees round it from `front` towards `side`"""
    def __init__(s, pts, front, side):
        s.J = np.array(pts, float); d = np.diff(s.J, axis=0); s.len = np.linalg.norm(d, axis=1); s.a = d / s.len[:, None]; f = np.array(front, float); s.f = unit(f - (s.a @ f)[:, None] * s.a)
        l = np.cross(s.a, s.f); s.l = l * np.sign(l @ np.array(side, float))[:, None]
    def frame(s, t): k = int(np.clip(np.floor(t), 0, len(s.a) - 1)); return s.J[k] + s.a[k] * s.len[k] * (t - k), s.f[k], s.l[k]
    def coords(s, x):
        """(s, phi, r) of points; r in metres"""
        n = len(s.a); best = np.full(len(x), 1e9); S = np.zeros(len(x)); F = np.zeros((len(x), 2))
        for k in range(n):
            q = x - s.J[k]; t = q @ s.a[k]; u = np.clip(t, None if k == 0 else 0, None if k == n - 1 else s.len[k]); p = q - u[:, None] * s.a[k]; d = np.linalg.norm(p, axis=1); m = d < best - 1e-9
            best[m] = d[m]; S[m] = k + u[m] / s.len[k]; F[m] = np.stack([p[m] @ s.f[k], p[m] @ s.l[k]], 1)
        return S, np.degrees(np.arctan2(F[:, 1], F[:, 0])) % 360, best

class Side:
    """one half of him in left-hand coordinates, on base + d_bulk: where lines are laid and places are measured"""
    def __init__(S, B, s):
        S.s = s; S.B = B; m = np.array((s, 1, 1)); S.m = m; S.arm = Limb([L["Arm"], L["ForeArm"], L["Hand"]], (0, -1, 0), (1, 0, 0)); S.leg = Limb([L["UpLeg"], L["Leg"], L["Foot"]], (0, -1, 0), (1, 0, 0))
        a, i, p = (np.array(q) for q in (L["Hand"], L["Index"][0], L["Pinky"][0])); S.back = unit(np.cross(i - a, p - a)); S.back = S.back * np.sign(S.back[0])
        S.fing = {}
        for f in FINGERS:
            q = [np.array(v) for v in L[f]]; d = S.back if f != "Thumb" else np.array([.35, -.55, .55]); S.fing[f] = Limb(q, d, np.cross(d, q[-1] - q[0]))
        S.nail = {f: S.nail_frame(f) for f in FINGERS + TOES}
        S.toe = {f: S.toe_limb(f) for f in TOES}
    def rays(S, o, d):
        """hit of rays with the base skin"""
        o = np.atleast_2d(o); d = np.broadcast_to(np.asarray(d, float), o.shape); ti, b, t = S.B.bvh.rays(o * S.m, d * S.m); assert (ti >= 0).all(), "a line misses the body"; return o + d * t[:, None]
    def on(S, limb, st):
        """points (s, phi) of a limb on the skin"""
        o = []; d = []
        for t, ph in st: p, f, l = limb.frame(t); r = np.radians(ph); o.append(p); d.append(np.cos(r) * f + np.sin(r) * l)
        return S.rays(np.array(o), np.array(d))
    def snap(S, pts): return S.B.bvh_at(np.asarray(pts, float) * S.m) * S.m
    def top(S, xy, z=.13):
        """points of the foot seen from above"""
        xy = np.asarray(xy, float); return S.rays(np.c_[xy, np.full(len(xy), z)], (0, 0, -1.))
    def nail_frame(S, f):
        q = S.B.quads[S.B.fs == SETS[S.s][f][-1]]; v = np.unique(q); x = S.B.b[v] * S.m; n = unit((S.B.nb[v] * S.m).mean(0)); c = x.mean(0)
        d = S.toe_dir(f) if f in TOES else unit(np.array(L[f][3], float) - L[f][2]); u = unit(d - (d @ n) * n); w = np.cross(n, u); r = x - c; return dict(c=c, n=n, u=u, v=w, a=np.abs(r @ u).max(), b=np.abs(r @ w).max())
    def toe_mid(S, f):
        k = SETS[S.s][f][:-1]; return [(S.B.b[np.unique(S.B.quads[S.B.fs == i])] * S.m).mean(0) for i in k]
    def toe_dir(S, f):
        m = S.toe_mid(f); return unit(m[-1] - (m[0] if len(m) > 1 else np.array((.2150, -.088, .0150))))
    def toe_limb(S, f):
        m = S.toe_mid(f); d = S.toe_dir(f)
        if f == "T1": p = [m[0] - d * .036, m[0] - d * .006, m[0] + d * .016]
        else: p = [m[0] - d * .012, (m[0] + m[1]) / 2, (m[1] + m[2]) / 2, m[2] + d * .007]
        return Limb(p, (0, 0, 1.), (1., 0, 0))

class Body:
    def __init__(B):
        b, B.t = body.load(3); B.W = np.load(C + "W3.npy").astype(float); B.b = B.x = b + np.load(C + "d_bulk.npz")["d"]; d = np.load(C + "base_L3.npz"); B.fs = d["face_set"]; B.quads = d["loops"].reshape(-1, 4)
        B.nb = kit.vertex_normals(B.b, B.t); B.bvh = kit.BVH(B.b, B.t); B.c = Clay(B.x, B.t); B.side = {s: Side(B, s) for s in (1, -1)}; B.own = B.members()
    def bvh_at(B, q): ti, b, d = B.bvh.closest(q); return np.einsum("kj,kjc->kc", b, B.b[B.t[ti]])
    def soften(B, v, it):
        """spread a per-vertex value over the skin"""
        for _ in range(it): v = .5 * v + .5 * (B.c.L @ v)
        return v
    def members(B):
        """how much each vertex belongs to every finger and toe, 0..1, soft at the root: (n, 10), sides share columns"""
        M = np.zeros((len(B.b), 10))
        for s in (1, -1):
            for k, f in enumerate(FINGERS + TOES): M[np.unique(B.quads[np.isin(B.fs, SETS[s][f])]), k] = 1
        i = np.nonzero((np.abs(B.b[:, 0]) > .12) & ((B.b[:, 2] < .12) | ((B.b[:, 2] < .92) & (np.abs(B.b[:, 0]) > .33))))[0]; A = B.c.L[i][:, i]; m = M[i]
        for _ in range(26): m = .5 * m + .5 * (A @ m)
        M[i] = m; return M
    def bones(B, s, *part):
        n = ("Left" if s > 0 else "Right"); return B.W[:, [i for i, k in enumerate(body.NAMES) if k.startswith(n) and any(p in k for p in part)]].sum(1)

def calm_weights(rounds=120):
    """cache/W3.npy with the torso's weights spread out. The heat weights are straight-edged from one cage face to the next, and where he bends
    forward every such edge on the belly pressed a sharp dark tick into the skin. Always made from body.weights_for, and written only when it changes."""
    co, t = body.load(3); W = body.weights_for(co); A = Clay(co, t).L; z = co[:, 2]; arm = W[:, [i for i, n in enumerate(body.NAMES) if "Arm" in n or "Hand" in n]].sum(1); front = ss((-.02 - co[:, 1]) / .05)
    m = ss((z - .90) / .05) * ss((1.235 + .055 * front - z) / .05) * (np.abs(co[:, 0]) < .24) * ss((.25 - arm) / .2); i = np.nonzero(m > 1e-4)[0]; k = np.nonzero(W[i].max(0) > 1e-6)[0]; a = W[:, k]; Li = A[i]; m = m[i][:, None]
    for _ in range(rounds): a[i] += .8 * m * (Li @ a - a[i])
    W[:, k] = a; W = (W / W.sum(1, keepdims=True)).astype(np.float32); f = C + "W3.npy"
    if os.path.exists(f) and np.array_equal(np.load(f), W): return
    np.save(C + "W3_new.npy", W)
    for n in range(60):      # somebody may be reading the old one
        try: os.replace(C + "W3_new.npy", f); print("W3.npy: belly weights evened out"); return
        except PermissionError: time.sleep(1)
    raise SystemExit("W3.npy is held open by another program")

# ------------------------------------------------------------------ medium forms

def push(B, i, s, h):
    """move vertices i along the present normals by h metres"""
    B.c.recalc(); B.c.co[i] += B.c.n[i] * h[:, None]

def shape_belly(B):
    c = B.c; x, y, z = B.b[:, 0], B.b[:, 1], B.b[:, 2]; i = np.nonzero((np.abs(x) < .17) & (z > .86) & (z < 1.2) & (y < .06))[0]; X = B.b[i]; u, w = X[:, 0], X[:, 2]; front = ss((-.02 - X[:, 1]) / .05); h = np.zeros(len(i))
    # the gut hangs a little to his left; fold over the belt, deeper in the middle, running out on the flanks
    h += 1.8 * MM * front * bell(u - .030, .060) * bell(w - 1.000, .030); h -= 1.0 * MM * front * bell(u + .055, .040) * bell(w - 1.035, .040)
    zf = .9560 + .30 * u ** 2 / .1 - .004 * np.sin(u * 40 + 1); r = w - zf; end = ss((.150 - np.abs(u)) / .06)
    h -= end * front * 4.5 * MM * bell(r, .0065); h += end * front * 2.4 * MM * bell(r - .017, .012) + end * front * .6 * MM * bell(r + .015, .010)
    # slack roll above the navel, where he bends; soft hollow under the breastbone, faint midline
    zr = 1.0860 + .13 * (u - .01) ** 2 / .1 + .002 * np.sin(u * 23); r = w - zr; h -= front * ss((.125 - np.abs(u)) / .05) * 2.8 * MM * bell(r, .0085); h += front * ss((.125 - np.abs(u)) / .05) * 1.3 * MM * (bell(r - .017, .011) + .7 * bell(r + .017, .012))
    zr = 1.1280 + .10 * (u + .012) ** 2 / .1; r = w - zr; h -= front * ss((.100 - np.abs(u + .012)) / .05) * 1.6 * MM * bell(r, .0085)
    h -= front * bell(u, .010) * .8 * MM * ss((w - 1.025) / .02) * ss((1.15 - w) / .03)
    push(B, i, 0, h)
    # navel: a soft wide hollow, 25 x 12 mm in the world and 13 deep, under a lip of slack skin. The mesh is drawn together round it first so there is something to sculpt with
    N = B.side[1].rays([[.002, -.4, 1.0130]], (0, 1., 0))[0]; q = B.b[i] - N; rr = np.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2); pull = ss(1 - rr / .052) * front * .64; c.co[i, 0] -= q[:, 0] * pull; c.co[i, 2] -= q[:, 2] * pull
    q = q * (1 - pull)[:, None]; zq = q[:, 2] + .0042 + .06 * np.abs(q[:, 0]); e = np.sqrt((q[:, 0] / .0078) ** 2 + (zq / np.where(zq > 0, .0135, .0088)) ** 2); f = front * (rr < .06)          # the floor lies low: when he stoops the upper half is pressed together and the lower half stretched
    h = -8.8 * MM * np.exp(-e ** 2.7) + .6 * MM * bell(np.hypot(q[:, 0] / 1.7, q[:, 2] - .0165), .0055) + .3 * MM * bell(np.hypot(q[:, 0] / 1.7, q[:, 2] + .0160), .0055) - .8 * MM * bell(np.hypot(q[:, 0] / 2.6, q[:, 2]), .011); c.co[i, 1] -= h * f

ARM = [  # along, spread, angle, spread, mm: what lies under the slack skin of an old strong arm
    (.12, .15, 62, 38, 1.6), (.31, .12, 84, 22, 2.4), (.24, .15, 150, 28, 1.4), (.36, .10, 40, 11, -2.8), (.22, .14, 14, 9, -2.2), (.44, .06, 112, 12, -2.4), (.32, .12, 128, 8, -2.4),      # deltoid, the cut round its lower tip
    (.64, .17, 352, 25, 3.2), (.60, .16, 26, 14, 1.2), (.93, .06, 345, 26, -2.4),                                    # biceps, the drop to its tendon
    (.80, .13, 60, 12, 2.2), (.68, .22, 86, 7.5, -3.6), (.70, .16, 42, 6, -1.6),                                     # brachialis between two cuts
    (.46, .17, 126, 20, 2.8), (.44, .20, 214, 24, 2.8), (.42, .20, 170, 9, -2.6), (.79, .12, 172, 22, -2.8), (.66, .05, 135, 16, -1.2), (.82, .08, 222, 20, 2.4), (.60, .25, 262, 9, -2.6),   # triceps heads, flat tendon, slack skin, inner cut
    (1.10, .16, 36, 15, 3.0), (1.20, .22, 63, 6.5, -3.4), (1.22, .20, 90, 16, 2.8), (1.32, .26, 119, 7, -2.8), (1.22, .20, 146, 14, 2.2),       # brachioradialis, extensors
    (1.35, .40, 175, 6.5, -3.0), (1.20, .22, 222, 24, 2.6), (1.20, .16, 288, 22, 2.6), (1.08, .10, 325, 13, -3.4), (1.36, .20, 318, 8, -2.4), (1.28, .22, 255, 8, -1.8)]  # bone edge, flexors, crook

def roll(limb, S, X, t, ph, pts, over=.0075, w=.0032):
    """a slack roll of skin along pts (along, angle): full above the line, a soft crease on it, nothing below. Height for a crease 1 deep"""
    p = np.array(pts, float); p[:, 1] = np.degrees(np.unwrap(np.radians(p[:, 1]))); d, u, _ = along(X + .0022 * np.stack([noise3(X * 60, 130 + a) for a in range(3)], 1), S.on(limb, pts)); o = np.argsort(p[:, 1]); c = p[:, 1].mean(); up = np.interp(c + wrap(ph - c), p[o, 1], p[o, 0]) > t
    return ss(u / .25) * ss((1 - u) / .28) * (np.where(up, .85 * bell(d - over, .0065), .2 * bell(d - .007, .005)) - bell(d, np.where(up, w, 1.6 * w)))

def shape_arm(B, s):
    S = B.side[s]; i = np.nonzero((B.bones(s, "Arm", "ForeArm", "Shoulder", "Hand") > .5) & (B.b[:, 2] > .84))[0]; X = B.b[i] * S.m; t, ph, r = S.arm.coords(X); k = ss((t - .02) / .12) * ss((2.02 - t) / .10); h = np.zeros(len(i))
    var = 1 if s > 0 else .88; off = 0 if s > 0 else 4
    for q, (a, da, p, dp, mm) in enumerate(ARM): h += mm * MM * var * (1 + .16 * np.sin(q * 2.3 + s)) * bell(t - a - (.012 * np.sin(q * 1.7) if s < 0 else 0), da) * bell(wrap(ph - p - off), dp)
    # long shallow strands inside the muscles, and skin that has let go of them
    st = noise3(np.c_[t * 3.0, np.cos(np.radians(ph)) * 3.4, np.sin(np.radians(ph)) * 3.4], 11 + s); h += .9 * MM * st * k + .5 * MM * fbm(X * 46, 2, 5 + s) * k
    # shoulder: three heads with cuts between them that run together where the muscle ends; the cut against the chest
    for pts, w, mm in ((((.03, 34), (.14, 50), (.26, 64), (.37, 76)), .0075, 2.6), (((.03, 124), (.15, 116), (.27, 106), (.38, 94)), .0070, 2.2), (((.03, 348), (.13, 0), (.24, 12), (.34, 24)), .0095, 1.5), (((.40, 60), (.415, 84), (.40, 112)), .0060, 1.6)):
        d, u, _ = along(X + .003 * np.stack([noise3(X * 34, 150 + a + s) for a in range(3)], 1), S.on(S.arm, [(a, p + off) for a, p in pts])); h -= mm * MM * bell(d, w) * ss(u / .2 + .3) * ss((1 - u) / .25 + .2); h += .5 * MM * bell(d - .018, .009) * ss(u / .2) * ss((1 - u) / .25)
    # the skin hangs from the back of the arm and rolls over the elbow
    for pts, dep in ((((.75, 130), (.80, 162), (.825, 198), (.805, 228), (.76, 252)), 1.4), (((.60, 150), (.665, 184), (.68, 214), (.65, 240)), 1.0), (((.88, 140), (.905, 168), (.91, 204), (.89, 236)), 1.4)) if s > 0 else ((((.70, 128), (.77, 160), (.80, 200), (.77, 240)), 1.8), (((.86, 150), (.895, 178), (.90, 212), (.87, 246)), 1.6)):
        r = roll(S.arm, S, X, t, ph, pts); h += dep * MM * r
    push(B, i, s, h * k)
    # elbow: the point of the bone, its two side knobs, the hollows between
    P = S.on(S.arm, [(.985, 182), (.985, 100), (.965, 270), (.955, 146), (.955, 218), (1.07, 178)]); h = np.zeros(len(i))
    for p, w, mm in zip(P, (.0155, .0120, .0140, .0100, .0100, .0140), (3.6, 1.8, 2.4, -2.4, -2.4, 1.0)): h += mm * MM * bell(np.linalg.norm(X - p, axis=1), w)
    push(B, i, s, h)

def shape_hand(B, s):
    """huge, thick and worn: fingers like rope ends, knuckles swollen, a palm padded with callus"""
    S = B.side[s]; i = np.nonzero(B.bones(s, "Hand", "ForeArm") > .5)[0]; i = i[B.b[i, 2] < .905]; X = B.b[i] * S.m; n = B.nb[i] * S.m; own = B.own[i]; h = np.zeros(len(i)); hand = B.bones(s, "Hand")[i]; bk = n @ S.back; free = 1 - own[:, :5].max(1)
    for k, f in enumerate(FINGERS):
        t, ph, r = S.fing[f].coords(X); cs = np.cos(np.radians(ph)); d1 = (t - 1) * S.fing[f].len[0]; d1 = np.where(t > 1, (t - 1) * S.fing[f].len[1], d1); d2 = np.where(t > 2, (t - 2) * S.fing[f].len[2], (t - 2) * S.fing[f].len[1]); big = dict(Thumb=1.05, Index=1.0, Middle=1.1, Ring=1.0, Pinky=.85)[f]; j1, j2 = (d1, d2) if f != "Thumb" else (d2 * 9 + 9, d1)
        sw = dict(Thumb=1.0, Index=.95, Middle=1.12, Ring=1.22, Pinky=.92)[f] * (1 + .10 * np.sin(k * 2.2 + 3 * s)); w1, w2 = (.0088, .0060) if f != "Thumb" else (.0095, .0060)
        g = .10 + sw * (2.45 * bell((j2 if f == "Thumb" else d1) + .0012 * np.sin(k * 3 + s), w1) * (.76 + .34 * cs) + (0 if f == "Thumb" else 1.75 * bell(d2, w2) * (.84 + .2 * cs))) + 1.15 * ss((t - (2.30 if f != "Thumb" else 2.2)) / .35) + 1.0 * ss((.42 - t) / .30)      # knobs at the joints, bone and skin between them
        g += ss(-cs) * .75 * (bell(t - (2.55 if f != "Thumb" else 2.5), .28) + .65 * bell(t - 1.5, .22) + .7 * bell(t - .55, .20)); g -= .45 * ss(cs) * bell(t - 1.5, .2)      # pads between the creases, flat backs
        h += own[:, k] * g * big * MM
    for f, mm in (("Index", 5.2), ("Middle", 6.0), ("Ring", 5.0), ("Pinky", 4.2)):      # row of big knuckles, dents between
        p = S.rays(np.array(L[f][0]), S.back)[0]; r = X - p; r = r - np.outer(r @ S.back, S.back); d = np.linalg.norm(r, axis=1); h += ss(bk * 1.5) * mm * MM * bell(d, .0086)
    kn = [S.rays(np.array(L[f][0]), S.back)[0] for f in ("Index", "Middle", "Ring", "Pinky")]
    for a, b in zip(kn[:-1], kn[1:]): r = X - (a + b) / 2; h -= ss(bk * 1.5) * 2.8 * MM * bell(np.linalg.norm(r, axis=1), .0066)
    # hollows between the hand bones, thumb web, ball of the thumb, outer edge, callus under the fingers
    w0 = S.rays(np.array(L["Hand"]) - .010 * unit(np.array(L["HandEnd"]) - np.array(L["Hand"])), S.back)[0]
    for a, b in zip(kn[:-1], kn[1:]): d, t, _ = along(X, [w0 * .45 + (a + b) / 2 * .55, (a + b) / 2]); h -= ss(bk * 1.5) * free * 1.25 * MM * bell(d, .0070) * ss((1 - t) / .2)
    palm = ss(-bk * 1.6)
    for p, w, mm in (((.3700, -.1080, .8420), .0170, 2.0), ((.3960, -.0600, .8200), .0190, 1.6), ((.3780, -.0830, .8190), .0150, -1.2)): h += palm * free * mm * MM * bell(np.linalg.norm(X - np.array(p), axis=1), w)
    for f in FINGERS[1:]: p = S.rays(np.array(L[f][0]) + .006 * S.fing[f].a[0], -S.back)[0]; h += palm * 1.4 * MM * bell(np.linalg.norm(X - p, axis=1), .0085)
    h *= ss(hand * 1.4 - .2); push(B, i, s, h)
    if s > 0: broken_finger(B, s, "Ring", 15, -27, 16)
    else: broken_finger(B, s, "Pinky", -9, 17, 6)

def broken_finger(B, s, f, side, back, down):
    """an old break that nobody set: from its middle joint the finger leans `side` degrees towards the little finger, from the last joint `back` again and `down` into the palm"""
    c = B.c; S = B.side[s]; k = FINGERS.index(f); i = np.nonzero((B.own[:, k] > .02) & (B.b[:, 0] * s > .3))[0]; X = B.b[i] * S.m; F = S.fing[f]; t, ph, r = F.coords(X); own = np.clip(B.own[i, k] * 1.6, 0, 1); x = c.co[i] * S.m
    to = np.array(L["Pinky"][1]) - np.array(L["Index"][1]); w1, w2 = own * ss((t - 1) / .36 + .5), own * ss((t - 2) / .40 + .5)
    def turn(x, w, p, ax, deg): q = x - p; return x + w[:, None] * (q @ body.rot(ax, deg).T - q)
    g = np.sign(np.cross(F.f[1], F.a[1]) @ to); x = turn(x, w2, F.J[2], F.f[2], back * g); lx = np.cross(F.f[2], F.a[2]); x = turn(x, w2, F.J[2], lx, down * np.sign(np.cross(lx, F.a[2]) @ -S.back)); x = turn(x, w1, F.J[1], F.f[1], side * g); c.co[i] = x * S.m

THIGH = dict(      # every muscle: rows of (along, angle, half width in degrees, height mm); where two meet a groove is left
    rectus=((.00, 24, 20, .0), (.22, 17, 24, 2.6), (.48, 9, 24, 4.4), (.68, 4, 20, 4.2), (.80, 1, 14, 2.0), (.88, 0, 9, -1.5)), lateral=((.05, 62, 26, .0), (.35, 60, 32, 3.4), (.58, 52, 32, 6.6), (.72, 45, 28, 7.4), (.80, 41, 22, 5.2), (.855, 39, 14, -.5), (.88, 38, 10, -4.)),
    medial=((.44, 336, 9, -3.0), (.58, 331, 21, 2.6), (.73, 327, 28, 6.4), (.84, 326, 29, 8.4), (.905, 329, 24, 6.2), (.955, 334, 15, .0), (.985, 337, 10, -4.)), adductors=((.00, 322, 40, 1.5), (.20, 306, 44, 3.8), (.40, 292, 40, 4.4), (.60, 281, 30, 3.0), (.80, 270, 21, .6), (.95, 264, 14, -2.0)),
    band=((.05, 100, 20, .5), (.50, 99, 16, 1.6), (.90, 98, 12, 1.4), (1.0, 98, 9, .2)), biceps=((.05, 145, 30, 1.0), (.50, 141, 30, 3.8), (.80, 133, 21, 2.8), (.98, 124, 11, 1.8)), hamstrings=((.05, 215, 34, 1.0), (.50, 220, 34, 3.8), (.80, 230, 22, 2.8), (.99, 242, 11, 2.0)))

def shape_thigh(B, s):
    """an old strongman's thigh: big separate muscles that end at different heights over the knee, a strap running from the hip to the inner knee, the skin over all of it gone slack and sliding down"""
    S = B.side[s]; i = np.nonzero((B.bones(s, "UpLeg", "Leg") > .3) & (B.b[:, 2] < .90) & (B.b[:, 2] > .40))[0]; X = B.b[i] * S.m; t, ph, r = S.leg.coords(X); k = ss((t - .04) / .20) * ss((1.04 - t) / .10); H = [np.full(len(i), -3.6)]
    for n, rows in THIGH.items():
        R = np.array(rows, float); R[:, 1] = np.degrees(np.unwrap(np.radians(R[:, 1]))); R[0, 1] += 0; f = lambda j: PchipInterpolator(R[:, 0], R[:, j])(np.clip(t, R[0, 0], R[-1, 0])); a = f(3)
        if s < 0: a = a * dict(lateral=.86, medial=1.06, rectus=1.0).get(n, 1) + (0 if n != "rectus" else 1.6 * bell(t - .43, .10) - 2.6 * bell(t - .63, .055))      # the long muscle tore once and rolled up
        d = wrap(ph - f(1) - (0 if s > 0 else -4) - 3 * noise3(np.c_[t * 5, t * 0 + len(n), t * 0], 60 + s)) / f(2); over = np.maximum(np.maximum(R[0, 0] - t, t - R[-1, 0]), 0); H.append(np.clip(a - (a + 4.6) * d ** 2 - 60 * over, -8, 9))
    H = np.array(H) / 1.0; m = H.max(0); h = 1.0 * (m + np.log(np.exp(H - m).sum(0))) - 1.2                                       # they lie against each other, the fold between them stays soft
    h *= MM
    d, u, _ = along(X + .004 * np.stack([noise3(X * 26, 140 + a + s) for a in range(3)], 1), S.on(S.leg, [(a, p + (0 if s > 0 else -3)) for a, p in ((.06, 40), (.20, 14), (.36, 350), (.52, 332), (.68, 312), (.84, 294), (.97, 283))])); h -= 1.9 * MM * bell(d, .0092) * ss(u / .15) * ss((1 - u) / .2) * (.75 + .5 * noise3(np.c_[u * 7, u * 0, u * 0 + s], 145))      # the strap's edge
    for pts, w, mm in ((((.10, 46), (.26, 41), (.44, 35), (.62, 28), (.78, 22)), .0085, 1.9), (((.14, 92), (.34, 88), (.56, 81), (.76, 72)), .0080, 1.7)) if s > 0 else ((((.12, 48), (.28, 42), (.46, 33), (.64, 27), (.80, 23)), .0090, 2.3), (((.10, 86), (.30, 84), (.52, 79), (.78, 69)), .0080, 2.0)):      # seams before and behind the outer mass, running up to the hip: hollows only
        d, u, _ = along(X + .005 * np.stack([noise3(X * 22, 160 + a + s) for a in range(3)], 1), S.on(S.leg, pts)); h -= mm * MM * bell(d, w) * ss(u / .25) * ss((1 - u) / .2) * (.75 + .6 * noise3(np.c_[u * 6, u * 0, u * 0 + s], 165))
    # skin that has let go: it hangs in soft rolls over the inner side of the knee, one above the other
    for j, (pts, dep) in enumerate(((((.930, 338), (.912, 322), (.904, 304), (.914, 284), (.940, 266)), 2.3), (((.874, 344), (.858, 326), (.850, 306), (.860, 282), (.880, 262)), 2.0), (((.812, 332), (.798, 314), (.796, 294), (.810, 272)), 1.4)) if s > 0 else
                                 ((((.918, 336), (.902, 318), (.898, 298), (.912, 276)), 2.0), (((.868, 346), (.846, 324), (.840, 300), (.856, 274)), 2.4), (((.846, 30), (.860, 48), (.856, 66)), 1.3))):
        h += dep * MM * roll(S.leg, S, X, t, ph, pts)
    # dents and sunken spots, 30 to 50 mm across in the world: kicks, falls, old abscesses
    for a, p, w, mm in ((.46, 26, .0085, -2.2), (.66, 68, .0075, -2.0), (.55, 338, .0070, -1.6), (.34, 78, .0090, -1.8)) if s > 0 else ((.40, 350, .0080, -1.8), (.52, 46, .0095, -2.4), (.72, 20, .0065, -1.7)): h += mm * MM * bell(np.linalg.norm((X - S.on(S.leg, [(a, p)])[0]) * (1, 1, .8), axis=1), w)
    h += (.9 * noise3(np.c_[X[:, 0] * 26, X[:, 1] * 26, X[:, 2] * 13], 24 + s) + .25 * fbm(X * 62, 2, 26 + s)) * MM; push(B, i, s, h * k)

KNEE = [(-.007, .013, .0165, 2.8), (.011, .004, .0150, 2.2), (.002, -.020, .0170, 3.2), (-.014, -.012, .0110, 1.6), (.004, -.050, .0130, 2.4), (-.006, -.046, .0100, 1.4), (.000, .040, .0150, 1.2)]      # left knee, swollen lobes: across, up from the kneecap's middle, size, mm

def shape_leg(B, s):
    shape_thigh(B, s); S = B.side[s]; i = np.nonzero((B.bones(s, "UpLeg", "Leg") > .4) & (B.b[:, 2] < .82) & (B.b[:, 2] > .10))[0]; X = B.b[i] * S.m; t, ph, r = S.leg.coords(X); h = np.zeros(len(i)); k = ss((t - 1.0) / .08) * ss((1.93 - t) / .10)
    for a, da, p, dp, mm in ((1.10, .07, 0, 10, 1.4), (1.16, .10, 45, 14, 1.4), (1.45, .40, 330, 8, 1.2), (1.45, .40, 14, 9, -1.0), (1.35, .30, 40, 14, 1.2), (1.35, .30, 78, 7, -1.4), (1.45, .30, 255, 10, -1.2), (1.72, .14, 180, 12, 1.4), (1.74, .12, 150, 10, -1.4), (1.74, .12, 212, 10, -1.4)):
        h += mm * MM * bell(t - a, da) * bell(wrap(ph - p - (3 if s < 0 else 0)), dp)
    # dents where the shin was kicked and chained
    for a, p, w, mm in (((1.16, 350, .012, -1.8), (1.32, 356, .010, -2.0), (1.50, 2, .013, -1.6)) if s > 0 else ((1.21, 8, .013, -2.2), (1.41, 352, .010, -1.6))): h += mm * MM * bell(np.linalg.norm(X - S.on(S.leg, [(a, p)])[0], axis=1), w)
    h += .7 * MM * fbm(X * 40, 2, 21 + s) * k; push(B, i, s, h * k)
    # knee: two generations of water on it, a thick pad of callus, the bone still showing at the sides
    K = S.on(S.leg, [(.985, 352)])[0]; h = np.zeros(len(i)); fr = ss((B.nb[i] * S.m @ np.array((0, -1., 0)) + .1) / .5); q = X - K; q = q[:, [0, 2]]
    if s > 0:
        for a, b, w, mm in KNEE: h += fr * mm * MM * bell(np.hypot(q[:, 0] - a, (q[:, 1] - b) * .9), w)
        an = np.arctan2(q[:, 1] + .004, q[:, 0]); ring = np.hypot(q[:, 0] / .0315, (q[:, 1] + .004) / .0385) + .10 * np.sin(2 * an + 1.1 + s) + .07 * np.sin(3 * an - s); h -= fr * MM * bell(ring - 1.02, .17) * (2.0 + 1.3 * np.sin(an * 2 + .6 * s) + .8 * np.sin(an * 3 + 2)); h -= fr * 1.6 * MM * bell(q[:, 1] + .036 + .10 * np.abs(q[:, 0]), .0055) * bell(q[:, 0], .022)
    else:      # one hard flat cushion with a swollen rim, sagging to the inside; a slack roll above it, two below
        e, an = kneepad(q); low = ss((.35 - np.sin(an)) / 1.1) * (.7 + .3 * np.cos(an - 4.6)) * (1 - .55 * bell(wrap(np.degrees(an) - 190), 48)); tough = .55 + .45 * np.sin(an * 2 + 1.0) * np.sin(an * 3 - .4)
        h += fr * MM * (5.2 * (1 - ss((e - .55) / .62)) + 1.5 * tough * bell(e - .86, .15) - 2.4 * low * bell(e - 1.20, .18) - .7 * (1 - low) * bell(e - 1.25, .22) + .8 * low * bell(e - 1.58, .22))
        for z0, bow, w, mm in ((-.0415, 9., .0036, 2.4), (-.0540, 7., .0034, 1.7)): r = q[:, 1] - z0 - bow * (q[:, 0] + .003) ** 2; h += fr * bell(q[:, 0] + .002, .021) * mm * MM * (.7 * bell(r - .0065, .0050) - bell(r, w))
        h += fr * 2.0 * MM * bell(np.hypot((q[:, 0] - .004) / 1.5, q[:, 1] - .040), .0125) + 1.6 * MM * bell(np.linalg.norm(X - S.on(S.leg, [(1.00, 62)])[0], axis=1), .012) + 2.0 * MM * bell(np.linalg.norm(X - S.on(S.leg, [(.99, 292)])[0], axis=1), .014)
    push(B, i, s, h)
    soften(B, [((K + (a, 0, b)) * S.m, w) for a, b, w in (((-.004, .029, .010), (.018, .030, .008)) if s > 0 else ((-.030, .019, .012), (-.022, .032, .010)))])
    if s < 0: soften(B, [(S.on(S.leg, [(a, p)])[0] * S.m, w) for a, p, w in ((.855, 298, .014), (.895, 298, .014), (.945, 306, .012), (.985, 308, .013), (1.02, 312, .011))], 70)          # inner side of the right knee: the muscle's end, the strap and the cushion's gutter met in a row of holes

def soften(B, spots, rounds=30):
    """let the shape run together softly round some points (rest space point, radius): for places where a roll, a gutter and a muscle's end would meet in a hole"""
    c = B.c; D = c.co - B.b
    for p, rad in spots:
        i = np.nonzero(np.linalg.norm(B.b - p, axis=1) < rad * 2.6)[0]; w = bell(np.linalg.norm(B.b[i] - p, axis=1), rad)[:, None]; k = cKDTree(B.b[i]).query(B.b[i], k=9)[1]; d = D[i]
        for _ in range(rounds): d = d + w * (d[k].mean(1) - d) * .8
        D[i] = d; c.co[i] = B.b[i] + d

def kneepad(q):
    """right knee: 0 in the middle of the callus cushion, 1 on its uneven rim. q = across (outside +), up from the kneecap's middle"""
    x, z = q[:, 0] + .0020, q[:, 1] + .0040; an = np.arctan2(z, x); return (np.abs(x / .0225) ** 2.15 + np.abs(z / .0262) ** 2.15) ** (1 / 2.15) * (1 + .09 * np.sin(2 * an + .7) + .07 * np.sin(3 * an + 2.0) + .035 * np.sin(5 * an + .5)), an

def along(x, pts, step=.0003):
    """distance of points to a smooth line through pts, how far along it (0..1), and its length"""
    p = np.asarray(pts, float)
    if len(p) > 2: l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; f = CubicSpline(l, p); q = f(np.linspace(0, l[-1], max(int(l[-1] / step), 8)))
    else: q = p[0] + np.linspace(0, 1, max(int(np.linalg.norm(p[1] - p[0]) / step), 8))[:, None] * (p[1] - p[0])
    d, k = cKDTree(q).query(x, distance_upper_bound=.05); far = k == len(q); return np.where(far, 1., d), np.where(far, 0, k) / (len(q) - 1), len(q) * step

def shape_foot(B, s):
    """broad, flat and splayed: nobody ever gave him shoes"""
    S = B.side[s]; i = np.nonzero((B.bones(s, "Foot", "Toe", "Leg") > .5) & (B.b[:, 2] < .135))[0]; X = B.b[i] * S.m; n = B.nb[i] * S.m; own = B.own[i][:, 5:]; h = np.zeros(len(i)); low = ss((.105 - X[:, 2]) / .02); up = ss(n[:, 2] * 1.3 + .1)
    def spot(p, w, mm, m=1): return m * mm * MM * bell(np.linalg.norm((X - np.array(p)) / np.broadcast_to(np.asarray(w, float), 3), axis=1), 1)
    free = 1 - own.max(1)
    h += spot((.1935, -.0790, .0130), (.012, .015, .014), 4.2) + spot((.2735, -.0480, .0100), (.010, .014, .012), 3.4)                    # bunions: ball of the big toe, of the little toe
    h += spot((.1520, .0600, .0880), .0110, 1.8) + spot((.2030, .0560, .0760), .0100, 2.2)                                               # ankle bones
    h += spot((.1660, .0780, .0080), (.030, .026, .012), 2.2) + spot((.1550, .0100, .0160), (.012, .035, .010), 2.8)                     # spread heel, fallen arch
    h += spot((.2050, -.0180, .0500), (.012, .020, .02), 1.6)
    for k in range(4): a, b = (S.toe[TOES[j]].J[0] for j in (k, k + 1)); m = (a + b) / 2; g = np.array((.178, .0, .06)); d, t, _ = along(X, S.top([m[:2] + (g - m)[:2] * .42, m[:2]])); h -= up * free * 1.5 * MM * bell(d, .0050)      # hollows between the foot bones
    push(B, i, s, h * low)
    ax = np.array((.176, .070)); d = unit(np.array((.232, -.090)) - ax); q = X[:, :2] - ax; l = q @ d; side = q @ np.array((-d[1], d[0])); wd = side * .11 * ss((l - .045) / .07) * low; B.c.co[i] += np.c_[-d[1] * wd, d[0] * wd, 0 * wd] * S.m      # the front of the foot spreads under his weight
    # toes: thicker, clawed, splayed; on the left the second rides over the third
    c = B.c; co = c.co[i] * S.m; mv = np.zeros_like(co)
    spec = dict(T1=(-3, 0, 1.0), T2=(-2, 5, .8), T3=(3, 6, .8), T4=(6, 5, .8), T5=(11, 3, .9)) if s < 0 else dict(T1=(7, -2, 1.0), T2=(15, 17, .7), T3=(2, -6, .6), T4=(5, 4, .8), T5=(12, 4, .9))
    for k, f in enumerate(TOES):
        yaw, lift, fat = spec[f]; J = S.toe[f]; t, ph, r = J.coords(X); m = own[:, k]; o = J.J[0]; d = J.a[0]; q = co - o; ly = q @ d; w = m * ss(ly / .012 + .5)
        R = body.rot((0, 0, 1), yaw) @ body.rot(unit(np.cross(d, (0, 0, 1.))), lift); mv += w[:, None] * (q @ R.T - q)
        claw = .0024 if lift < 20 else .0010; mid = J.len[0] + (J.len[1] if f != "T1" else 0) * .3; mv[:, 2] += m * claw * bell(ly - mid, .0075) * (f != "T1")
        g = fat * (1 + .9 * bell(t - 1, .28) * (f != "T1") + .5 * ss(-np.cos(np.radians(ph)))); mv += (m * g * MM)[:, None] * (c.n[i] * S.m)
    c.co[i] = (co + mv) * S.m

def untangle(B, s, gap=.0010, rounds=9):
    """toes that press on each other give way until there is a gap between them (left foot: the second lies on the third)"""
    c = B.c; k = np.nonzero((B.b[:, 0] * s > .12) & (B.b[:, 2] < .06))[0]; own = B.own[:, 5:] * (B.b[:, 0] * s > .12)[:, None]; A = c.L[k][:, k]; T = [B.t[(own[:, j] > .55)[B.t].all(1)] for j in range(5)]
    for _ in range(rounds):
        c.recalc(); mv = np.zeros_like(c.co)
        for i in range(4):
            for a, b in ((i, i + 1), (i + 1, i)):
                q = np.nonzero(own[:, a] > .55)[0]; ti, w, d = kit.BVH(c.co, T[b]).closest(c.co[q]); f = T[b][ti]; p = np.einsum("kj,kjc->kc", w, c.co[f]); m = unit(np.einsum("kj,kjc->kc", w, c.n[f])); g = np.einsum("ij,ij->i", c.co[q] - p, m); hit = (d < .007) & (g < gap) & ((g < 0) | (np.einsum("ij,ij->i", c.n[q], m) < -.2)); mv[q[hit]] += .5 * (gap - g[hit])[:, None] * m[hit]
        v = mv[k]
        for _ in range(3): v = .5 * v + .5 * (A @ v)
        c.co[k] += 1.25 * v

FLOOR = -.0056      # rest height of the soles
def on_floor(B, soft=.0009):
    """flesh that would sink into the floor is pressed flat on it"""
    i = np.nonzero(B.c.co[:, 2] < .02)[0]; z = B.c.co[i, 2] - FLOOR - soft; B.c.co[i, 2] = np.where(z < 0, FLOOR + soft * np.exp(z / soft), B.c.co[i, 2])

# ------------------------------------------------------------------ lines and spots

class Relief:
    """height in metres above the shaped skin at points of the base rest surface of one side. wmin = thinnest thing the
    caller can show; masks (nail, scar, callus, vein, crack, fold; 0..1) are filled on the way for the painter"""
    MASKS = ("nail", "scar", "callus", "vein", "crack", "fold")
    def __init__(R, S, x, n, own, wmin): R.S = S; R.x = x; R.n = n; R.own = own; R.w = np.broadcast_to(np.asarray(wmin, float), len(x)); R.h = np.zeros(len(x)); R.v = np.zeros(len(x)); R.m = {k: np.zeros(len(x)) for k in R.MASKS}; R.seed = 100 if S.s > 0 else 400
    def mark(R, k, i, v):
        if k: R.m[k][i] = np.maximum(R.m[k][i], np.clip(v, 0, 1))
    def near(R, pts, reach):
        p = np.asarray(pts, float); return np.nonzero(((R.x > p.min(0) - reach) & (R.x < p.max(0) + reach)).all(1))[0]
    def wob(R, x, mm, f=130, k=0):
        """the same wandering for every line that passes a place"""
        return mm * MM * np.stack([noise3(x * f, R.seed + k + j) for j in range(3)], 1)
    def vein(R, pts, w=2.2, a=1.0, ends=(.12, .25), wob=2.2, f=62):
        """a raised cord just under the skin: thick and thin by turns, with a faint gutter each side. Crossing veins join, they do not pile up"""
        i = R.near(pts, .012); X = R.x[i]; d, t, l = along(X + R.wob(X, wob, f), pts); W = np.maximum(w * MM * (1 + .28 * noise3(np.c_[t * l * 90, t * 0, t * 0 + w], R.seed)), R.w[i]); k = np.minimum(w * MM / W, 1); e = ss(t / ends[0] if ends[0] else t * 0 + 1) * ss((1 - t) / ends[1] if ends[1] else t * 0 + 1); v = a * MM * k * e * (bell(d, W) * (1 + .22 * noise3(X * 150, R.seed + 9)) - .16 * bell(d - 2.3 * W, .9 * W)); up = v > 0
        R.v[i] = np.where(up, np.maximum(R.v[i], v), np.where(R.v[i] > 0, R.v[i], np.minimum(R.v[i], v))); R.mark("vein", i, e * bell(d, W * 1.2))
    def fold(R, pts, w=1.6, a=.9, lip=.35, ends=(.2, .3), wob=.8, mark="fold"):
        """a crease pressed into the skin (a > 0) or a raised cord (a < 0)"""
        i = R.near(pts, .012); X = R.x[i]; d, t, l = along(X + R.wob(X, wob, 160, 5), pts); W = np.maximum(w * MM, R.w[i]); k = np.minimum(w * MM / W, 1); e = ss(t / ends[0] if ends[0] else t * 0 + 1) * ss((1 - t) / ends[1] if ends[1] else t * 0 + 1)
        R.h[i] += a * MM * k * e * (-bell(d, W) + lip * bell(d - 2.1 * W, W)); R.mark(mark, i, e * bell(d, W * 1.3))
    def scar(R, pts, w=2.4, a=.9, ropy=.5, ends=(.12, .2), sunk=.35):
        """an old raised scar: flat hard ridge with knots, sunken edge"""
        i = R.near(pts, .016); X = R.x[i]; d, t, l = along(X + R.wob(X, 1.2, 120, 11), pts); W = np.maximum(w * MM * (1 + .30 * noise3(np.c_[t * l * 120, t * 0 + a, t * 0], R.seed + 3)), R.w[i]); e = ss(t / ends[0]) * ss((1 - t) / ends[1]); k = np.minimum(w * MM / W, 1)
        R.h[i] += a * MM * k * e * (np.exp(-(d / W) ** 4) * (1 + ropy * noise3(np.c_[t * l * 330, d * 500, t * 0], R.seed + 4)) - sunk * bell(d - 1.75 * W, .7 * W)); R.mark("scar", i, e * np.exp(-(d / W / 1.1) ** 4))
    def collar(R, limb, t0, hw=4.0, a=1.7, groove=.9, thick=(), thin=()):
        """what decades of iron leave just below a shackle: a thick uneven band of callus, steep on the side of the iron with a shallow gutter there, running out into the skin below; heaviest over the bones (thick), worn away over the tendons (thin)"""
        i = R.near([limb.J[2]], .080); X = R.x[i]; t, ph, r = limb.coords(X); n = t * 0; c, si = np.cos(np.radians(ph)), np.sin(np.radians(ph)); ring = lambda f, k: noise3(np.c_[c * f, si * f, n + k], R.seed + 36); y = (t - t0) * limb.len[1] + MM * (3.2 * ring(1.4, 1) + 1.4 * ring(4, 2))
        w = np.maximum(hw * MM * (1 + .40 * ring(1.6, 3)), R.w[i] * 1.2); H = .45 + .55 * ring(1.9, 4) + .30 * ring(6, 5)
        for p, dp, v in thick: H = H + v * bell(wrap(ph - p), dp)
        for p, dp in thin: H = H * (1 - .95 * bell(wrap(ph - p), dp))
        H = np.clip(H, 0, 1.2); e = ss((y + w) / (.75 * w)) * (1 - ss((y - .1 * w) / (2.0 * w))); q = np.maximum(.10, R.w[i] * 70); crk = np.exp(-(noise3(np.c_[c * 15, si * 15, y * 60], R.seed + 37) / q) ** 2) * (.10 / q)
        R.h[i] += MM * (a * e * H * (1 + .45 * noise3(np.c_[c * 5, si * 5, y * 260], R.seed + 38) + .25 * noise3(X * 190, R.seed + 39)) - .5 * a * e * H * crk - groove * np.minimum(H, .9) * bell(y + 1.45 * w, np.maximum(.55 * w, R.w[i]))); R.mark("callus", i, e * np.clip(H * 1.5, 0, 1)); R.mark("crack", i, e * H * crk)
    def callus(R, p, r, a=.7, crack=.6, cell=230, up=None):
        """a plate of dead skin with a hard ragged edge, broken by dry cracks"""
        p = np.asarray(p, float); r = np.broadcast_to(np.asarray(r, float), 3); i = np.nonzero((np.abs(R.x - p) < r * 1.4).all(1))[0]; X = R.x[i]; d = np.linalg.norm((X - p) / r, axis=1) + .42 * fbm(X * 95, 3, R.seed + 21); g = 1 if up is None else ss((R.n[i] @ unit(up) + .1) / .4); e = g * (1 - ss((d - .78) / .22)); R.h[i] += a * MM * e
        k = np.maximum(.05, R.w[i] * cell * .55); c = np.abs(noise3(X * cell + 3 * R.wob(X, 60, 90, 31), R.seed + 22)) / k; c = np.exp(-c ** 2) * (.05 / k) * ss((noise3(X * 60, R.seed + 25) + .45) / .5); R.h[i] -= crack * MM * e * c; R.mark("callus", i, e); R.mark("crack", i, e * c)

    # -------------------------------- arms
    def arms(R):
        S, o, s = R.S, lambda *q: R.S.on(R.S.arm, q), R.S.s; V = R.vein; q = 0 if s > 0 else 6
        V(np.r_[S.snap(VEINS["v6"][:1]), o((1.75, 32 + q), (1.55, 20), (1.35, 24 + q), (1.18, 12), (1.04, 22), (.90, 46), (.72, 44 + q), (.55, 50), (.36, 34), (.24, 22), (.12, 8))], 2.8, 1.25, (0, .15))        # cephalic: thumb side of the wrist to the shoulder
        V(np.r_[S.snap(VEINS["v7"][:1]), o((1.74, 142), (1.55, 170 - q), (1.36, 200), (1.18, 236), (1.03, 280), (.88, 290), (.70, 284), (.52, 280))], 2.6, 1.05, (0, .2))                              # basilic: little-finger side
        V(o((1.18, 12), (1.08, 344), (.99, 318), (.92, 296)), 2.6, 1.10, (.03, .05)); V(o((1.72, 300), (1.50, 318 + q), (1.32, 336), (1.10, 342)), 2.2, .85, (.1, .05))                # across the crook of the elbow
        V(o((1.55, 20), (1.42, 52), (1.30, 78 - q), (1.14, 88), (1.04, 70)), 2.3, .95, (.03, .3)); V(o((1.74, 142), (1.60, 112), (1.42, 104 + q), (1.30, 78 - q)), 2.2, .85, (.03, .05))      # net over the extensors
        V(o((1.36, 200), (1.40, 168), (1.42, 136), (1.42, 104 + q)), 1.9, .6, (.05, .05)); V(o((.90, 46), (.78, 14 + q), (.62, 4), (.44, 352), (.30, 0)), 2.5, 1.10, (.03, .3)); V(o((.62, 4), (.54, 334), (.46, 318)), 2.0, .75, (.04, .35)); V(o((.44, 352), (.33, 22), (.20, 48)), 2.0, .7, (.05, .4))      # over the biceps
        V(o((.72, 44 + q), (.60, 74), (.46, 92), (.33, 90), (.22, 76), (.12, 82)), 2.3, .85, (.05, .3)); V(o((.36, 34), (.29, 52), (.20, 56), (.11, 48)), 2.2, .8, (.05, .4)); V(o((.33, 90), (.25, 104), (.15, 100)), 2.0, .7, (.05, .4))
        # loose skin on the point of the elbow, creases in its crook
        for k, (a, p0, p1, d) in enumerate(((.925, 158, 208, .7), (.950, 150, 214, 1.0), (.975, 152, 212, 1.2), (1.000, 148, 216, 1.1), (1.030, 156, 208, .8))): R.fold(o(*[(a + .012 * np.sin(j * 1.7 + k * 2 + s), p) for j, p in enumerate(np.linspace(p0, p1, 6))]), 1.7, d, .5)
        R.fold(o((.985, 60), (.965, 30), (.960, 0), (.965, 330), (.955, 300)), 2.0, 1.3, .4); R.fold(o((1.03, 40), (1.02, 10), (1.02, 345), (1.00, 318)), 1.7, .8, .4)
        # the lash, long ago; the shackle, every day
        for p, w, a in ((((.14, 40), (.24, 74), (.36, 112), (.47, 150)), 2.6, 1.1), (((.26, 30), (.33, 66), (.40, 104), (.46, 146), (.50, 176)), 2.3, .9), (((.60, 172), (.52, 132), (.47, 98), (.44, 62)), 2.4, 1.0), (((.05, 100), (.13, 68), (.19, 38), (.23, 8)), 2.8, 1.2), (((.52, 28), (.60, 350), (.66, 318)), 2.4, .9), (((1.12, 104), (1.26, 132), (1.38, 164), (1.46, 192)), 2.2, .9)) if s > 0 else \
                       ((((.18, 118), (.30, 92), (.44, 70), (.60, 58)), 2.8, 1.2), (((.36, 150), (.44, 112), (.50, 76), (.53, 40)), 2.3, .9), (((.66, 200), (.70, 164), (.72, 128)), 2.4, .9), (((.03, 72), (.12, 60), (.22, 66), (.34, 88), (.43, 116)), 2.8, 1.2), (((.13, 128), (.17, 96), (.18, 66)), 2.4, .9), (((.50, 10), (.57, 340), (.70, 322)), 2.4, .9), (((1.30, 76), (1.20, 106), (1.13, 140)), 2.4, 1.0), (((1.24, 60), (1.32, 92), (1.44, 118)), 2.0, .8)): R.scar(o(*p), w, a)
        R.collar(S.arm, 1.994, 3.6, 1.7, .7, ((100, 30, .5), (290, 35, .4)), ((180, 18), (20, 14))); R.scar(o((1.930, 60), (1.945, 100), (1.952, 140)), 2.6, .7); R.scar(o((2.018, 210), (2.012, 250), (2.016, 285)), 2.4, .6)

    # -------------------------------- hands
    def hands(R):
        S, s, x = R.S, R.S.s, R.x; i = np.nonzero((x[:, 2] < .91) & (x[:, 0] > .33) & (x[:, 2] > .6))[0]; X = x[i]; bk = R.n[i] @ S.back; h = np.zeros(len(i)); F = np.zeros(len(i)); wm = R.w[i]
        for k, f in enumerate(FINGERS):
            t, ph, r = S.fing[f].coords(X); own = np.clip(R.own[i, k] * 1.5 - .3, 0, 1); cs = np.cos(np.radians(ph)); wob = .55 * MM * noise3(X * 400, R.seed + 40 + k) + 1.0 * MM * noise3(X * 130, R.seed + 50 + k); ln = S.fing[f].len
            for j in (1, 2):
                d = np.where(t > j, (t - j) * ln[j], (t - j) * ln[j - 1]); big = (1.0 if j == 1 else .55) if f != "Thumb" else (.5 if j == 1 else 1.0)
                for o, dp in ((-.0074, .45), (-.0048, .8), (-.0024, 1.0), (.0002, 1.1), (.0028, .95), (.0054, .6)) if big > .6 else ((-.0030, .6), (-.0004, .9), (.0022, .6)):      # skin folds over the knuckle, bent like brackets
                    W = np.maximum(.62 * MM, wm); g = own * ss((cs - .15) / .5) * dp * .85 * MM * big ** .5 * bell(d - o + wob - .0040 * (1 - cs) * np.sign(o + .0004), W) * (.62 * MM / W); h -= g; F = np.maximum(F, g / MM)
                for o, dp in ((-.0054, .7), (-.0012, 1.0), (.0036, .8)) if big > .6 else ((.0002, .8),): W = np.maximum(1.45 * MM, wm); g = own * ss((cs - .05) / .5) * dp * 1.05 * MM * bell(d - o + 1.3 * wob - .0046 * (1 - cs) * np.sign(o + .0004), W) * (1.45 * MM / W); h -= g; F = np.maximum(F, g / MM)
                for o, dp in ((-.0011, 1.0), (.0014, .6)) if j == 1 else ((0, .9),): W = np.maximum(.85 * MM, wm); g = own * ss((-cs + .05) / .45) * dp * 1.25 * MM * bell(d - o + .6 * wob, W) * (.85 * MM / W); h -= g; F = np.maximum(F, g / MM)      # creases on the palm side
            if f != "Thumb": d = np.where(t > 0, t * ln[0], t * ln[0]); W = np.maximum(.9 * MM, wm); g = np.clip(R.own[i, k] * 2, 0, 1) * ss((-cs + .05) / .45) * 1.2 * MM * bell(d - .0205 * (.9 if f == "Pinky" else 1) + .6 * wob, W); h -= g; F = np.maximum(F, g / MM)
        for f in ("Index", "Middle", "Ring", "Pinky"):      # wrinkles lying loose over the big knuckles
            p = S.rays(np.array(L[f][0]), S.back)[0]; q = X - p; a = S.fing[f].a[0]; d = q @ a; e = q @ np.cross(S.back, a); rr = np.hypot(d, e); wob = .8 * MM * noise3(X * 260, R.seed + 61)
            for o in (-.0062, -.0033, -.0006, .0022, .0050): W = np.maximum(.65 * MM, wm); g = ss(bk * 1.6) * bell(rr, .0088) * .62 * MM * ss(.55 + 1.1 * noise3(np.c_[e * 160, e * 0 + o * 900, d * 40], R.seed + 62)) * bell(d - o + 1.3 * wob + (22 + 9 * np.sin(o * 900)) * e ** 2, W); h -= g; F = np.maximum(F, g / MM)
        R.h[i] += h; R.mark("fold", i, F)
        W0 = np.array(L["Hand"])
        # tendons from the wrist to every knuckle, then the veins over them
        for f, a in (("Index", .60), ("Middle", .85), ("Ring", .50), ("Pinky", .35)): p = S.rays(np.array(L[f][0]), S.back)[0]; q = S.rays(W0 + .22 * (np.array(L[f][0]) - W0 - .010), S.back)[0]; m = S.rays(.5 * (W0 + .22 * (np.array(L[f][0]) - W0 - .010)) + .5 * np.array(L[f][0]), S.back)[0]; R.fold([q, m, p], 3.0, -a, .06, (.60, .20), .4, mark=None)
        def V(k, w, a, ends, wob=1.3): R.vein(S.snap([VEINS[k[0]][0]] + [p for q in k for p in VEINS[q][1:]]), w, a, ends, wob)
        V(("v6", "v1"), 2.5, 1.45, (0, .22), 2.0); V(("v7", "v3"), 2.1, 1.25 if s > 0 else 1.05, (0, .25), 2.2); V(("v2",), 1.8, .62, (0, .3)); V(("v4",), 1.6, .45, (0, .7)); V(("v5",), 1.5, .38, (0, .5)); V(("v8",), 1.5, .45, (0, 0))
        P = dict(life=((.3919, -.1295, .8189), (.3806, -.1069, .8228), (.3736, -.0868, .8279), (.3592, -.0734, .8403), (.3566, -.0691, .8515)), head=((.3935, -.1301, .8166), (.3914, -.1091, .8134), (.3947, -.0892, .8083), (.3856, -.0638, .8043)), heart=((.4081, -.1121, .7886), (.4015, -.0941, .7940), (.3946, -.0744, .7950), (.3975, -.0569, .7911)),
                 fate=((.3935, -.0812, .8033), (.3831, -.0797, .8200), (.3631, -.0720, .8363)), w1=((.3555, -.0810, .8632), (.3569, -.0626, .8588), (.3647, -.0451, .8554)), w2=((.3559, -.0822, .8657), (.3563, -.0625, .8622), (.3647, -.0441, .8598)))
        for k, w, a in (("life", 1.5, 1.7), ("head", 1.4, 1.5), ("heart", 1.4, 1.5), ("fate", 1.2, .8), ("w1", 1.6, 1.0), ("w2", 1.5, .7)): R.fold(S.snap(P[k]), w, a, .3, (.12, .25))
        for k, f in enumerate(FINGERS[1:]): R.callus(S.rays(np.array(L[f][0]) + (.007 + .0015 * (k % 2)) * S.fing[f].a[0], -S.back)[0] + .003 * np.array((0, 1 - .6 * k, .3 * k)), (.0115, .0125, .0095), .10, .6, 240)
        R.callus((.3700, -.1080, .8420), (.015, .017, .015), .12, .5, 240)
        for f in FINGERS: R.nail(f)
        # cuts on the knuckles and the back of the hand that closed by themselves
        for p, w, a in ((((.4080, -.0960, .8480), (.4150, -.0930, .8330), (.4190, -.0960, .8180)), 1.5, .6), (((.4215, -.1290, .8120), (.4245, -.1230, .7990)), 1.4, .6)) if s > 0 else ((((.4000, -.0700, .8620), (.4090, -.0830, .8480), (.4140, -.1000, .8400)), 1.7, .75), (((.4250, -.0880, .7900), (.4230, -.0760, .7900)), 1.4, .6)): R.scar(S.snap(p), w, a, .6)

    def nail(R, f):
        """a thick, ridged, broken nail in the bed the base has for it"""
        N = R.S.nail[f]; q = R.x - N["c"]; i = np.nonzero(np.linalg.norm(q, axis=1) < .017)[0]; q = q[i]; toe = f in TOES; gone = f == "Middle" and R.S.s < 0; claw = f == "Index" and R.S.s > 0; k = R.seed + 70 + (FINGERS + TOES).index(f); a, b = N["a"], N["b"] * (1 if toe else 1.30); u, v, d = q @ N["u"], q @ N["v"], q @ N["n"]; W = np.maximum(.3 * MM, R.w[i]); on = ss((R.n[i] @ N["n"] + .05) / .3) * ss((d + .0045) / .0015)
        rag = .24 * b * noise3(np.c_[v / b * 1.9, v * 0, v * 0], k) + .05 * b * noise3(np.c_[v / b * 6, v * 0, v * 0], k + 1); front = (1.62 if claw else 1.30) * a + rag; bb = 1.34 * b; e = ss((bb - np.abs(v)) / (.25 * b) + .5) * ss((u + 1.30 * a - .25 * a * (v / b) ** 2) / (.25 * a) + .5) * ss((front - u) / np.maximum(.10 * b, W) + .5) * on
        if gone:      # torn out, healed over: a sunken bed with a seam and a thick stump of nail at its root
            root = e * ss((-.62 * a - u + .10 * b * noise3(np.c_[v / b * 4, v * 0, v * 0], k)) / (.16 * a)); R.h[i] += MM * (-.85 * e * (1 - root) + 1.0 * root + .45 * e * (1 - root) * bell(v - .25 * b + .3 * u, .9 * MM) + .16 * e * noise3(q * 900, k)); R.mark("nail", i, root); R.mark("scar", i, e * (1 - root)); return
        t = 1.0 if toe else 1.35 if claw else .62; h = e * t * MM * (.75 + .25 * (u / a + 1) * .6)                                                                              # the plate, thicker to the front
        h += e * .13 * MM * t * noise3(np.c_[v / b * (7 if toe else 9), u * 60, v * 0], k + 5) + e * .22 * MM * t * noise3(np.c_[u * 420, v * 60, v * 0], k + 2)          # ridges, growth steps
        h -= on * .75 * MM * bell(np.abs(v) - bb - .2 * MM, np.maximum(.45 * MM, W)) * ss((front - u) / b + .5) * ss((u + 1.5 * a) / (.4 * a))                       # gutter at the sides
        fold = -1.30 * a + .25 * a * (v / b) ** 2 - .6 * MM; h += on * .65 * MM * bell(u - fold + .5 * MM, .9 * MM) * ss((1.3 * b - np.abs(v)) / (.5 * b)); h -= on * .5 * MM * bell(u - fold - .5 * MM, np.maximum(.4 * MM, W)) * ss((1.3 * b - np.abs(v)) / (.4 * b))
        for f_, v0, dep, lean in (("Index", -.35, 1.0, .25), ("Ring", .25, 1.2, -.2), ("Thumb", .30, 1.3, .15), ("T1", -.30, 1.6, .2), ("T3", .2, 1., 0)) if R.S.s > 0 else (("Middle", .3, 1.2, -.25), ("Thumb", -.42, 1.1, .2), ("Pinky", 0, .8, .3), ("T1", .38, 1.4, -.1), ("T2", -.1, 1.0, .1)):      # splits
            if f_ == f: g = ss((u + .9 * a) / (1.6 * a)); h -= e * dep * t * MM * g * bell(v - b * (v0 + lean * u / a), np.maximum(.45 * MM, W)); R.mark("crack", i, e * g * bell(v - b * (v0 + lean * u / a), .4 * MM))
        R.h[i] += h; R.mark("nail", i, e)

    # -------------------------------- belly
    def belly(R):
        S, s = R.S, R.S.s
        def f(*q): return S.rays(np.array([(a, -.45, b) for a, b in q]), (0, 1., 0))
        for x0, z0, z1, lean, a in ((.052, .985, 1.018, .10, .55), (.061, .979, 1.030, .12, .7), (.071, .984, 1.040, .16, .75), (.081, .992, 1.036, .2, .65), (.091, .985, 1.024, .22, .6), (.101, .990, 1.030, .3, .5)) if s > 0 else ((.058, .982, 1.022, .12, .6), (.069, .980, 1.036, .16, .75), (.079, .986, 1.028, .2, .6), (.092, .984, 1.034, .25, .6)):
            R.fold(f(*[(x0 + lean * (z - z0) + .0012 * np.sin(z * 300 + x0 * 900), z) for z in np.linspace(z0, z1, 5)]), 2.4, a, .3, (.35, .35), 1.6)      # stretch marks on the hang of the gut
        if s > 0: R.scar(f((.030, 1.0560), (.052, 1.0470), (.078, 1.0440), (.102, 1.0500)), 3.2, 1.1); R.vein(f((.100, .985), (.088, 1.005), (.090, 1.030), (.078, 1.060), (.084, 1.095)), 2.8, .7)
        else: R.vein(f((.090, .980), (.096, 1.010), (.084, 1.034), (.088, 1.070)), 2.8, .7); R.scar(f((.030, 1.0420), (.052, 1.0350), (.078, 1.0390)), 3.6, 1.1)

    # -------------------------------- legs
    def legs(R):
        S, s = R.S, R.S.s; o = lambda *q: S.on(S.leg, q); V = R.vein; K = o((.985, 352))[0]; m = 1 if s > 0 else -1
        if s > 0: R.callus(K + (.002 * m, 0, -.004), (.027, .03, .031), 1.0, 4.0, 95, up=(0, -1, 0)); R.callus(K + (-.004 * m, .004, -.046), (.017, .03, .014), .8, 5.0, 110, up=(0, -1, 0))
        def kn(*q): return S.rays(np.array([(K[0] + a * m * MM, -.3, K[2] + b * MM) for a, b in q]), (0, 1., 0))
        for q, w, a in ((((-34, 25), (-15, 20), (4, 22), (24, 29)), 4.2, 1.5), (((-8, 32), (12, 34), (31, 41)), 4.0, .9), (((-29, 14), (-13, 7), (1, 9)), 3.6, 1.6), (((4, 14), (17, 8), (30, 13)), 3.6, 1.6), (((-26, -6), (-10, -10), (9, -6), (27, 1)), 3.8, 1.8), (((-20, -16), (-4, -19), (13, -17)), 3.4, 1.3), (((-27, -21), (-8, -29), (10, -30), (27, -22)), 4.4, 2.6),
                        (((-20, -52), (-4, -58), (15, -57)), 4.0, 1.5), (((-13, 19), (-17, 6), (-12, -8)), 3.2, 1.2), (((9, 20), (12, 6), (6, -7), (9, -20)), 3.2, 1.2)) if s > 0 else ((((24, 13), (9, 6), (-5, 8), (-16, 13)), 2.0, 2.1), (((14, -2), (1, -6), (-12, -5), (-26, 2)), 2.2, 2.7), (((21, -11), (6, -17), (-8, -18), (-18, -13)), 2.0, 2.0), (((7, 18), (-3, 16), (-12, 19)), 1.8, .9),
                        (((26, 27), (8, 30), (-12, 29), (-27, 22)), 3.2, 1.4)): R.fold(kn(*[(a, b) for a, b in q]), w, a, .5 if s > 0 else .12, (.25, .25), 3.4 if s > 0 else 1.4)
        if s < 0:      # the cushion's dead skin: thick and cracked along the rim, polished in the middle
            i = R.near([K], .045); X = R.x[i]; e = kneepad((X - K)[:, [0, 2]])[0]; g = ss((-R.n[i, 1] + .1) / .4) * (1 - ss((e - .92) / .16)); rim = g * ss((e - .45) / .35); W = np.maximum(1.1 * MM, R.w[i]); an = np.arctan2(X[:, 2] - K[2] + .004, X[:, 0] - K[0] + .002)
            c = np.exp(-(noise3(np.c_[np.cos(an) * 7, np.sin(an) * 7, e * 1.3], R.seed + 33) / np.maximum(.09, W * 75)) ** 2) * np.minimum(1, 1.1 * MM / W); R.h[i] += .35 * MM * rim * (1 + .8 * noise3(X * 150, R.seed + 34)) - .9 * MM * rim * c; R.mark("callus", i, g); R.mark("crack", i, rim * c)
        # veins: the long one up the inside, knotted below the knee; a net outside the thigh
        V(o((1.92, 306), (1.75, 296), (1.55, 285), (1.35, 292), (1.18, 280), (1.05, 262), (.92, 268), (.75, 286), (.55, 300)), 2.8, 1.1, (.02, .3)); V(o((1.35, 292), (1.27, 318), (1.17, 326), (1.10, 312)), 2.7, 1.1, (.04, .3)); V(o((1.62, 288), (1.50, 262), (1.36, 244), (1.22, 240)), 2.6, .9, (.05, .3))
        V(o((1.18, 52), (1.06, 66), (.94, 74), (.80, 60), (.66, 66), (.52, 58)), 2.8, .95); V(o((.80, 60), (.72, 40), (.60, 34)), 2.5, .8, (.05, .4)); V(o((.94, 74), (.86, 96), (.72, 106)), 2.5, .8, (.05, .4))
        if s > 0: V(o((.95, 306), (.86, 321), (.76, 335), (.66, 345), (.56, 351), (.45, 0), (.33, 6), (.20, 17)), 3.0, 2.9, (.10, .25), 4.5, 26); V(o((.67, 344), (.59, 5), (.50, 13), (.40, 26)), 2.6, 1.8, (.06, .4), 3.0, 30)      # the long bad vein up the front of the thigh and its branch
        else: V(o((.94, 302), (.84, 312), (.73, 322), (.61, 336), (.49, 342), (.37, 352), (.24, 356)), 2.9, 2.7, (.10, .25), 4.5, 26); V(o((.62, 335), (.55, 352), (.46, 2), (.37, 16)), 2.6, 1.6, (.06, .4), 3.0, 30)
        for p, w, a in ((((.50, 24), (.58, 46), (.66, 72), (.72, 102)), 3.2, 1.2), (((.70, 18), (.74, 44), (.76, 70)), 3.0, 1.0), ) if s > 0 else ((((.60, 92), (.68, 62), (.78, 36)), 3.2, 1.2), (((.52, 60), (.55, 84), (.60, 108)), 3.0, .9)): R.scar(o(*p), w, a)
        R.collar(S.leg, 1.969, 4.6, 2.5, 1.0, ((95, 32, .5), (268, 30, .5), (345, 22, .35)), ((182, 24), (15, 12))); R.scar(o((1.932, 20), (1.940, 60), (1.936, 95)), 3.0, .8); R.scar(o((1.990, 230), (1.996, 262), (1.990, 292)), 2.8, .7)

    # -------------------------------- feet
    def feet(R):
        S, s, x = R.S, R.S.s, R.x; i = np.nonzero((x[:, 2] < .13) & (x[:, 0] > .12) & (x[:, 2] > -.02))[0]; X = x[i]; n = R.n[i]; h = np.zeros(len(i)); F = np.zeros(len(i)); wm = R.w[i]; up = n[:, 2]
        A = np.array((.1770, .0060)); J = {f: S.toe[f].J[0] for f in TOES}
        for f, a, ph, off in (("T1", 1.9, 352, -.002), ("T2", 1.2, 6, .001), ("T3", 1.1, 12, .003), ("T4", 1.0, 18, .005), ("T5", .8, 26, .007)):      # tendons fan out from under the ankle's skin
            j = J[f][:2]; p = np.r_[S.on(S.leg, [(1.90, ph), (1.975, ph)]), S.top([.62 * A + .38 * j + (off, 0), .3 * A + .7 * j, j])]; R.fold(p, 3.0 if f == "T1" else 2.6, -a, .10, (.35, .20), .5, mark=None)
        V = R.vein; T = S.top
        V(T(((.2010, -.0660), (.2080, -.0500), (.2240, -.0440), (.2420, -.0360), (.2560, -.0200))), 2.3, 1.2, (.15, .2)); V(np.r_[T(((.2080, -.0500), (.1960, -.0300), (.1860, -.0080))), S.on(S.leg, [(1.97, 318), (1.84, 306)])], 2.4, 1.35, (.03, .1)); V(T(((.2420, -.0400), (.2300, -.0180), (.2160, .0020), (.2020, .0220))), 2.2, 1.15, (.03, .25))
        V(T(((.2240, -.0440), (.2290, -.0620), (.2350, -.0800))), 1.9, .95, (.05, .35)); V(T(((.2420, -.0400), (.2480, -.0560), (.2520, -.0700))), 1.8, .85, (.05, .35)); V(T(((.2300, -.0180), (.2160, -.0230), (.2080, -.0380), (.2080, -.0500))), 1.9, .7, (.06, .1))
        for k, f in enumerate(TOES):      # folds over the toe joints
            t, ph, r = S.toe[f].coords(X); cs = np.cos(np.radians(ph)); own = np.clip(R.own[i, 5 + k] * 1.5 - .3, 0, 1); ln = S.toe[f].len; wob = .6 * MM * noise3(X * 330, R.seed + 80 + k)
            for j in ((1,) if f == "T1" else (1, 2)):
                d = np.where(t > j, (t - j) * ln[min(j, len(ln) - 1)], (t - j) * ln[j - 1])
                for o_, dp in ((-.0034, .7), (-.0012, 1.), (.0010, 1.), (.0032, .6)): W = np.maximum(.6 * MM, wm); g = own * ss((cs - .1) / .5) * dp * (.8 if j == 1 else .45) * MM * bell(d - o_ + wob, W); h -= g; F = np.maximum(F, g / MM)
        R.h[i] += h; R.mark("fold", i, F)
        # dead skin: heel rim, edge of the foot, balls; cracks run up from the sole
        c = np.array((.1690, .0560)); an = np.degrees(np.arctan2(X[:, 0] - c[0], X[:, 1] - c[1])); rr = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1]); side = ss((X[:, 1] - .026) / .034); rim = .0130 + .0065 * noise3(np.c_[an * .035, an * 0, an * 0], R.seed + 90) + .0030 * noise3(np.c_[X[:, :2] * 95, X[:, 2] * 40], R.seed + 91); e = side * ss((rim - X[:, 2]) / .013 + .5) * ss((.6 - n[:, 2]) / .3)      # thick at the sole, gone 25 mm further up
        R.h[i] += MM * e * (1.0 + .30 * noise3(X * 130, R.seed + 93)); R.mark("callus", i, e)
        rng = np.random.default_rng(R.seed + 5); deep = np.zeros(len(i)); at = np.arange(-126, 127, 8.5); at = at + rng.uniform(-3, 3, len(at)); big = {int(j): r for r, j in enumerate(rng.permutation(np.arange(5, len(at) - 5))[:3])}      # three that go deep, the rest are hair lines of every length; where two meet the deeper one counts
        for j, a in enumerate(at):
            H, D, w = (.0195 - .0025 * big[j], 2.7 - .3 * big[j], 1.45 * MM) if j in big else (rng.uniform(.0050, .0175), rng.uniform(.55, 1.45), rng.uniform(.8, 1.15) * MM); lean = rng.uniform(-22, 22)
            q = wrap(an - a - lean * (X[:, 2] - .004) / .02 - 4.5 * noise3(np.c_[X[:, 2] * 190, X[:, 2] * 0 + a, X[:, 2] * 0], R.seed + 92)); d = np.radians(q) * rr; up_ = np.clip((H - X[:, 2]) / (H + .0055), 0, 1); W = np.maximum(w * (.45 + .9 * up_), wm); g = side * ss(up_ / .45) * ss((rr - .014) / .012) * bell(d, W) * np.minimum(w / W, 1); deep = np.maximum(deep, np.minimum(D * MM, 1.25 * W) * g); R.mark("crack", i, g * min(1, D / 1.2))
        R.h[i] -= deep
        R.callus((.1960, -.0800, .0080), (.014, .018, .012), .8, .7, 210); R.callus((.2730, -.0500, .0060), (.011, .016, .010), .8, .7, 210); R.callus((.2300, -.0720, -.004), (.034, .020, .007), .7, .7, 190); R.callus((.2220, -.1240, .0020), (.016, .014, .008), .6, .5, 210)
        for f in TOES: R.nail(f)
        if s > 0: R.scar(T(((.1900, -.0420), (.2060, -.0340), (.2250, -.0300))), 2.0, .75, .4, (.35, .3))
        else: R.scar(T(((.2380, -.0620), (.2300, -.0420), (.2260, -.0200))), 2.0, .9)

    def run(R, part=None):
        for k, fs in dict(arm=(R.arms, R.hands), belly=(R.belly,), leg=(R.legs, R.feet)).items(): [f() for f in fs if part in (None, k)]
        x = R.x; low = ss((1.36 - x[:, 2]) / .05)
        p = .30 * MM * fbm(x * 95, 3, R.seed + 95); return (R.h + R.v + p) * low      # unevenness of old skin, everywhere

def relief(B, s, i, x, n, own, wmin, part=None):
    """heights for points of side s given in world-side rest coordinates (x, n), own = members at these points"""
    S = B.side[s]; R = Relief(S, x * S.m, n * S.m, own, wmin); return R.run(part), R.m

def micro(R):
    """what only a texture can hold: the net of fine lines in old skin, coarser on hands and knees, and its pores"""
    x = R.x; k = ss((1.36 - x[:, 2]) / .05) * (1 - R.m["nail"]) * ss((.0012 - R.w) / .0006); hard = np.maximum(R.m["fold"], .6 * R.m["callus"]); q = x + .0016 * np.stack([noise3(x * 420, 71 + j) for j in range(3)], 1)
    def net(f, w, sd): a, b = noise3(q * f, sd), noise3(q * f * 1.13 + 7.7, sd + 1); return np.maximum(np.exp(-(a / w) ** 2), np.exp(-(b / w) ** 2))
    pore = np.clip(noise3(x * 1500, 77) - .45, 0, 1); return k * MM * (-.050 * net(520, .16, 72) * (1 + 1.4 * hard) - .075 * net(210, .10, 74) * (.35 + hard) - .10 * pore * (1 - hard)) * (1 - .7 * R.m["scar"])

def fine(tri, bary, wmin=2.5e-4, B=None):
    """for the texture bake. tri, bary = places on the L3 body (row of body.load(3)[1], weights of its corners), as a ray
    against the finished flesh returns them. Gives (extra, masks): extra = height in REST metres that the mesh lacks
    there, along its normal, to be turned into a bump (multiply by about 2.3 for world metres), and every mask at full sharpness"""
    B = B or Body(); d = np.load(C + "d_detail.npz"); v = B.t[tri]; g = lambda a: np.einsum("kj,kj...->k...", bary, a[v]); x, own = g(B.b), g(B.own); n = unit(g(B.nb)); out = np.zeros(len(x)); M = {k: np.zeros(len(x), np.float32) for k in Relief.MASKS}; fade = ss((1.40 - x[:, 2]) / .03)
    for s in (1, -1):
        i = np.nonzero((x[:, 0] * s >= 0) & (x[:, 2] < 1.40))[0]
        if not len(i): continue
        R = Relief(B.side[s], x[i] * B.side[s].m, n[i] * B.side[s].m, own[i], wmin); out[i] = R.run() + micro(R)
        for k in M: M[k][i] = R.m[k]
    return (out - g(d["h"].astype(float))) * fade, M

def edge_size(B):
    """what the mesh can hold at every vertex: a bit more than its edge length"""
    e = np.zeros(len(B.b)); k = np.zeros(len(B.b)); q = B.quads; b = B.b
    for a, c in ((0, 1), (1, 2), (2, 3), (3, 0)): l = np.linalg.norm(b[q[:, a]] - b[q[:, c]], axis=1); e += np.bincount(q[:, a], l, len(b)); k += np.bincount(q[:, a], minlength=len(b))
    return B.soften(e / np.maximum(k, 1), 6) * 1.25

def room(B):
    """how far the skin may rise above base + bulk, metres: 3 mm in the open, up to 9 mm for the big forms on the bare front of thighs and knees (sculpt() holds the finished skin under 6), 1 mm under straps, irons, wraps and robe, free on hands and feet"""
    hand = np.maximum.reduce([B.bones(s, "Hand") for s in (1, -1)]); foot = ss((.110 - B.b[:, 2]) / .015); free = np.maximum(ss((hand - .75) / .2), foot); lim = np.full(len(B.b), 3.0)
    for s in (1, -1):
        S = B.side[s]; own = B.b[:, 0] * s > .03; X = B.b * S.m; arm = own & (B.bones(s, "Arm", "ForeArm", "Hand") > .5); leg = own & (B.bones(s, "UpLeg", "Leg", "Foot") > .5)
        t = S.arm.coords(X[arm])[0]; lim[arm] = np.minimum(3.0 - 1.9 * ss((t - 1.44) / .05) * ss((2.01 - t) / .03), 3.0 - 2.0 * ss((.30 - t) / .15)); t = S.leg.coords(X[leg])[0]; ph = wrap(S.leg.coords(X[leg])[1]); more = 6.0 * ss((t - .38) / .17) * ss((1.14 - t) / .06) * (.35 + .65 * ss((85 - ph) / 30) * ss((ph + 150) / 40)); lim[leg] = np.minimum(3.0 + more - 1.9 * ss((t - 1.17) / .05) * ss((1.99 - t) / .04), 3.0 + more - 2.0 * ss((.30 - t) / .15))
    torso = B.bones(1, "Arm") + B.bones(-1, "Arm") + B.bones(1, "Leg") + B.bones(-1, "Leg") < .5; front = ss((-.03 - B.b[:, 1]) / .03) * ss((B.b[:, 2] - .950) / .015) * ss((1.16 - B.b[:, 2]) / .03); lim[torso] = (1.0 + 2.0 * front)[torso]; return (B.soften(lim, 8) * (1 - free) + 200 * free) * MM, free

def capped(B, d, n, lim, soft):
    """the part of d along n is bent under lim, starting at soft * lim; hollows stay as they are"""
    o = np.einsum("ij,ij->i", d, n); k = lim * (1 - soft); new = np.where(o > lim - k, lim - k + k * np.tanh((o - lim + k) / k), o); return d + n * (new - o)[:, None]

def unfold(B, d, rounds=14):
    """where faces were turned over (toe webs, nail edges) the displacement is evened out until they lie right again"""
    A = B.c.L; t = B.t
    for _ in range(rounds):
        x = B.x + d; f = unit(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])); bad = np.einsum("ij,ij->i", f, kit.vertex_normals(x, t)[t].mean(1)) < .15; bad &= B.b[t[:, 0], 2] < 1.40
        if not bad.any(): break
        k = np.zeros(len(d)); k[t[bad]] = 1; k = np.minimum(A @ (k + A @ k) * 3 + k, 1)
        for _ in range(3): d = d + (k * .7)[:, None] * (A @ d - d)
    return d

def sculpt(part=None):
    """part = belly, arm or leg: only that is made, for quick looks while working on it"""
    B = Body(); lim, free = room(B); n0 = kit.vertex_normals(B.x, B.t); do = lambda k: part in (None, k)
    if do("belly"): shape_belly(B)
    for s in (1, -1):
        if do("arm"): shape_arm(B, s); shape_hand(B, s)
        if do("leg"): shape_leg(B, s); shape_foot(B, s); untangle(B, s)
    on_floor(B)
    B.c.co = B.x + capped(B, B.c.co - B.x, n0, lim * .74, .45); B.c.recalc(); w = edge_size(B); h = np.zeros(len(B.b)); M = {k: np.zeros(len(B.b), np.float32) for k in Relief.MASKS}      # the big forms leave some room for veins and folds
    for s in (1, -1):
        i = np.nonzero((B.b[:, 0] * s >= 0) & (B.b[:, 2] < 1.40) & inside(B, part))[0]; H, m = relief(B, s, i, B.b[i], B.nb[i], B.own[i], w[i], part); h[i] = H
        for k in M: M[k][i] = m[k]
    B.c.co += B.c.n * h[:, None]; on_floor(B); d = unfold(B, capped(B, B.c.co - B.x, n0, np.where(free > .01, lim, np.minimum(lim, 6.0 * MM)), .85)); k = ss((1.40 - B.b[:, 2]) / .03); return B, d * k[:, None], M, h, free, n0

def inside(B, part):
    leg = B.bones(1, "UpLeg", "Leg", "Foot", "Toe") + B.bones(-1, "UpLeg", "Leg", "Foot", "Toe") > .5; arm = B.bones(1, "Arm", "Hand") + B.bones(-1, "Arm", "Hand") > .4; return np.ones(len(B.b), bool) if part is None else leg if part == "leg" else arm if part == "arm" else ~(leg | arm)

def save(**a):
    """whole or not at all: other programs read this file while it is made"""
    np.savez(C + "detail_new.npz", **{k: v.astype(np.float32) for k, v in a.items()})
    for n in range(60):
        try: return os.replace(C + "detail_new.npz", C + "d_detail.npz")
        except PermissionError: time.sleep(1)
    raise SystemExit("d_detail.npz is held open by another program")

if __name__ == "__main__":
    T = time.time(); part = next((a[7:] for a in sys.argv[1:] if a.startswith("--part=")), None); calm_weights(); B, d, M, h, free, n0 = sculpt(part)
    if part:      # the rest stays as it was
        with np.load(C + "d_detail.npz") as f: o = {n: f[n] for n in f.files}
        k = inside(B, part); d = np.where(k[:, None], d, o["d"]); h = np.where(k, h, o["h"]); M = {n: np.where(k, v, o["m_" + n]) for n, v in M.items()}
    save(d=d, h=h, **{"m_" + k: v for k, v in M.items()})
    o = np.einsum("ij,ij->i", d, n0) * 1e3; l = np.linalg.norm(d, axis=1) * 1e3; c = free < .01; print("covered and open skin: out %.1f mm, in %.1f mm; hands and feet %.1f mm; %.0f s" % (o[c].max(), -o[c].min(), l[~c].max(), time.time() - T))
