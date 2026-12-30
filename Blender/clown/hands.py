"""His hands, sculpted on the finest level of the base body. One hand is worked on as a LEFT hand in its own frame, the right one is looked at in a mirror and then made different.

HAND FRAME (mm at world size, origin = wrist joint): x towards the thumb, y towards the palm, z towards the finger tips. rest metres = frame * MM / K, turned by F."""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.spatial import cKDTree
import body, joints, kit
from posing import rot
from sculpt import ss, noise3, fbm
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"
L = joints.L; K = joints.SCALE * 1.22; MM = 1e-3; FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
SETS = {1: dict(Thumb=(80, 81, 82, 83), Index=(76, 77, 78, 79), Middle=(72, 73, 74, 75), Ring=(68, 69, 70, 71), Pinky=(64, 65, 66, 67)),
        -1: dict(Thumb=(84, 85, 86, 87), Index=(88, 89, 90, 91), Middle=(92, 93, 94, 95), Ring=(96, 97, 98, 99), Pinky=(100, 101, 102, 103))}          # face sets of the base: root, middle, tip, nail

def unit(v): v = np.asarray(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def bell(x, w): return np.exp(-(np.asarray(x) / w) ** 2)

# ---------------------------------------------------------------- frame and fingers
W0 = np.array(L["Hand"]); _i, _p = np.array(L["Index"][0]), np.array(L["Pinky"][0]); _n = unit(np.cross(_i - W0, _p - W0)); _n *= np.sign(_n[0]); _u = unit(np.array(L["Middle"][0]) - W0); _b = unit(_n - (_n @ _u) * _u)
F = np.stack([np.cross(-_b, _u), -_b, _u])          # rows: the frame's x, y, z in rest axes of the left side
JO = {f: (np.array(L[f]) - W0) @ F.T * K / MM for f in FINGERS}          # joints of the fingers in the frame
def to_frame(x, side): return (x * (side, 1, 1) - W0) @ F.T * K / MM
def to_rest(d, side): return d @ F * MM / K * (side, 1, 1)          # for displacements
BACK = np.array((0, -1., 0))
AX = {f: unit(np.cross(BACK, JO[f][3] - JO[f][0])) for f in FINGERS[1:]}          # hinge of each finger, positive = towards the palm
THUMB_N = unit(np.array((.62, -.10, -.10)) * 0 + F @ np.array([.35, -.55, .55]))          # where the thumb's nail looks
AX["Thumb"] = unit(np.cross(THUMB_N, JO["Thumb"][3] - JO["Thumb"][1]))

def turns(side, G):
    """finger angles -> turns for body.JPose. G[finger] = (spread, knuckle, middle, tip) degrees: spread = turn about the back of the hand, positive towards the little finger, then the bends towards the palm;
    G["Thumb"] = (across, down, roll, middle, tip): the root turns `down` about the thumb's own hinge, `across` the palm about the finger direction z, `roll` about its own length, the two outer joints bend"""
    T = {}; s = "Left" if side > 0 else "Right"; M = np.diag((side, 1., 1.))
    def put(n, R): T[s + "Hand" + n] = M @ F.T @ R @ F @ M
    for f in FINGERS[1:]:
        sp, a, b, c = G[f]; X = unit(np.array((-1., 0, 0)) * .5 + AX[f] * .5) if a > 30 else AX[f]; put(f + "1", rot(X, a) @ rot(BACK, sp)); put(f + "2", rot(AX[f], b)); put(f + "3", rot(AX[f], c))
    ac, dn, ro, b, c = G["Thumb"]; d = unit(JO["Thumb"][1] - JO["Thumb"][0]); put("Thumb1", rot((0, 0, 1), ac) @ rot(AX["Thumb"], dn) @ rot(d, ro)); put("Thumb2", rot(AX["Thumb"], b)); put("Thumb3", rot(AX["Thumb"], c)); return T

class Hand:
    """one hand cut out of the body, from the sleeve's gather down"""
    def __init__(H, side, level=3):
        H.s = side; co, t = body.load(3); W = np.load(C + "W3.npy"); a, b = np.array(L["ForeArm"]), W0; x = co * (side, 1, 1); s = (x - a) @ (b - a) / ((b - a) @ (b - a))
        k = (s > .72) & (x[:, 0] > .3) & (x[:, 2] < 1.0) & (x[:, 2] > .6); tt = t[k[t].all(1)]; H.i, inv = np.unique(tt, return_inverse=True); H.t = inv.reshape(-1, 3).astype(np.int32); H.t = H.t if side > 0 else H.t[:, ::-1]
        H.rest = co[H.i]; H.W = W[H.i].astype(float); H.q0 = to_frame(H.rest, side); H.q = H.q0.copy(); H.arm = s[H.i]; H.n0 = kit.vertex_normals(H.q0, H.t)
        n = len(H.i); e = np.concatenate([H.t[:, [0, 1]], H.t[:, [1, 2]], H.t[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A.data[:] = 1; H.L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        d = np.load(C + "base_L3.npz"); fs, quads = d["face_set"], d["loops"].reshape(-1, 4); M = np.zeros((len(co), 5)); H.nail = {}
        for k, f in enumerate(FINGERS):
            M[np.unique(quads[np.isin(fs, SETS[side][f])]), k] = 1; j = np.isin(H.i, np.unique(quads[fs == SETS[side][f][3]])); c = H.q0[j].mean(0); m = unit(H.n0[j].mean(0)); u = unit(JO[f][3] - JO[f][2]); u = unit(u - (u @ m) * m); H.nail[f] = (c, m, u, np.cross(m, u))
        H.own = H.spread(M[H.i], 22); H.bvh = kit.BVH(H.q0, H.t)
    def spread(H, v, n, w=.5):
        for _ in range(n): v = (1 - w) * v + w * (H.L @ v)
        return v
    def back(H, *xz): p = np.array(xz, float); return H.shoot(np.c_[p[:, 0], np.full(len(p), -150.), p[:, 1]], (0, 1., 0))          # places seen from the back, from the palm
    def palm(H, *xz): p = np.array(xz, float); return H.shoot(np.c_[p[:, 0], np.full(len(p), 150.), p[:, 1]], (0, -1., 0))
    def shoot(H, o, d):
        ti, b, t = H.bvh.rays(o, np.broadcast_to(np.asarray(d, float), o.shape)); assert (ti >= 0).all(), "a line misses the hand: %s" % o[ti < 0].round(1).tolist(); return o + np.asarray(d) * t[:, None]
    def snap(H, p): ti, b, d = H.bvh.closest(np.asarray(p, float)); return np.einsum("kj,kjc->kc", b, H.q0[H.t[ti]])
    def world(H, G=None, q=None):
        """the hand as the rig shows it, in the hand frame in metres"""
        P = body.JPose(turns(H.s, G) if G else {}); q = H.q if q is None else q; r = H.rest + to_rest(q - H.q0, H.s); x = P.skin(r, H.W); return (x - P.heads["mixamorig:%sHand" % ("Left" if H.s > 0 else "Right")]) * (H.s, 1, 1) @ F.T

# ---------------------------------------------------------------- 1. shape: bone, tendon, muscle, slack skin
class Limb:
    """finger with round coordinates: t along it (1 a bone), and the offset from the bone split into towards the nail side, towards the little finger"""
    def __init__(s, f):
        s.J = JO[f]; d = np.diff(s.J, axis=0); s.len = np.linalg.norm(d, axis=1); s.a = d / s.len[:, None]; b = THUMB_N if f == "Thumb" else BACK; s.b = unit(b - (s.a @ b)[:, None] * s.a); s.l = np.cross(s.b, s.a)
    def coords(s, x):
        n = len(s.a); D = np.full(len(x), 1e9); T = np.zeros(len(x)); P = np.zeros((len(x), 2)); k = np.zeros(len(x), int)
        for j in range(n):
            q = x - s.J[j]; t = q @ s.a[j]; u = np.clip(t, None if j == 0 else 0, None if j == n - 1 else s.len[j]); p = q - u[:, None] * s.a[j]; d = np.linalg.norm(p, axis=1); m = d < D - 1e-9; D[m] = d[m]; T[m] = j + u[m] / s.len[j]; P[m] = np.stack([p[m] @ s.b[j], p[m] @ s.l[j]], 1); k[m] = j
        return T, P[:, 0], P[:, 1], k
LIMB = {f: Limb(f) for f in FINGERS}
def curve(*tv): p = np.array(tv, float); f = PchipInterpolator(p[:, 0], p[:, 1]); return lambda t: f(np.clip(t, p[0, 0], p[-1, 0]))
# millimetres added to the half width (to each side), to the back and to the pad side along a finger: thin over the bones, thick at the joints. 1 = middle joint, 2 = last joint, 3 = tip
SIDE = curve((.20, 0), (.46, -.8), (.62, -.9), (.79, .1), (.95, 1.5), (1.09, 1.4), (1.30, .3), (1.52, -1.1), (1.66, -1.3), (1.82, -.5), (1.96, .6), (2.09, .7), (2.32, .1), (2.5, -.2), (2.7, .3), (3.1, 0))
TOPS = curve((.25, 0), (.46, -1.0), (.64, -1.2), (.84, .1), (.98, 1.4), (1.14, .9), (1.36, -.5), (1.55, -1.5), (1.72, -1.2), (1.88, 0), (1.99, .9), (2.12, .6), (2.32, .1), (3.1, 0))
PADS = curve((.35, 0), (.62, .7), (.84, 0), (1.0, -1.5), (1.14, -.7), (1.48, 1.3), (1.80, .2), (2.0, -1.2), (2.18, 0), (2.5, 1.4), (2.8, .9), (3.1, .2))
T_SIDE = curve((.60, 0), (.86, 1.2), (1.02, 1.8), (1.22, .3), (1.45, -1.3), (1.70, -1.2), (1.90, .9), (2.05, 1.2), (2.25, .3), (2.5, .5), (2.8, .6), (3.1, 0))
T_TOPS = curve((.60, 0), (.86, 1.2), (1.0, 2.0), (1.16, .8), (1.45, -1.3), (1.74, -1.0), (1.95, 1.2), (2.10, .7), (2.25, 0), (3.1, 0))
T_PADS = curve((1.1, 0), (1.45, 1.0), (1.75, .2), (1.95, -1.4), (2.15, 0), (2.5, 1.6), (2.8, 1.0), (3.1, .2))
# how swollen the middle and the last joint of each finger are: old men's joints differ
SWELL = {1: dict(Thumb=(1.0, 1.0), Index=(.9, 1.45), Middle=(1.35, .9), Ring=(1.0, .8), Pinky=(.8, 1.3)), -1: dict(Thumb=(1.1, 1.2), Index=(1.25, 1.1), Middle=(1.1, 1.4), Ring=(.85, 1.1), Pinky=(1.0, .8))}
THICK = dict(Thumb=1.05, Index=1.0, Middle=1.08, Ring=1.0, Pinky=.86)

LEAN = {1: dict(Thumb=.5, Index=-.7, Middle=.9, Ring=-.6, Pinky=.6), -1: dict(Thumb=-.5, Index=.9, Middle=-.7, Ring=.8, Pinky=-.8)}          # which side of the joint is the worse one
def bones(f, s, t, c, e, b, l):
    """what shows of the bone under thin skin: flat sides and a flat back with a soft corner between, the tendon down the middle, two knobs at the head of each bone, never the same size (mm, radial)"""
    th = f == "Thumb"; q = .55 * LEAN[s][f]; up = ss((c + .25) / .5); box = -np.cos(4 * np.arctan2(e, c)); sh = ss((t - (1.08 if th else .42)) / .14) * ss((1.88 - t) / .14) * (1 if th else 1 - .85 * bell(t - 1.0, .17)); m = .95 * up * box * sh - .5 * ss((.45 - np.abs(c)) / .4) * sh
    if not th: m = m + 1.15 * ss(c / .4) * bell(l - .8 * LEAN[s][f], 3.0) * ss((t - .40) / .12) * ss((.93 - t) / .12) + .55 * ss(c / .4) * bell(l, 3.2) * ss((t - 1.10) / .1) * ss((1.5 - t) / .3)
    for t0, mm, wt in (((1.97, 1.1, .13),) if th else ((.955, 1.5, .145), (1.965, .95, .13))):
        for o in (-1, 1): a = np.arctan2(e, c) - o * .84; m = m + mm * (1 + o * q) * bell(t - t0 - .02 * o * q, wt) * bell(a, .42)
        m = m - .7 * bell(t - t0, wt * .8) * bell(np.arctan2(e, c), .30)
    return m

def line(x, pts, step=.4):
    """distance of points to a smooth line through pts, how far along it (0..1), its length"""
    p = np.asarray(pts, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(int(l[-1] / step), 8); q = CubicSpline(l, p)(np.linspace(0, l[-1], n)) if len(p) > 2 else p[0] + np.linspace(0, 1, n)[:, None] * (p[1] - p[0])
    d, k = cKDTree(q).query(x); return d, k / (n - 1), l[-1]

KN = dict(Index=(26, 128), Middle=(0, 130), Ring=(-30, 123), Pinky=(-53, 113))          # the big knuckles, seen from the back
def shape(H):
    s = H.s; q0, n0 = H.q0, H.n0; x, z = q0[:, 0], q0[:, 2]; bk = ss(-n0[:, 1] * 1.6); pl = ss(n0[:, 1] * 1.6); free = 1 - np.clip(H.own.max(1) * 1.5, 0, 1); d = np.zeros_like(q0)
    for k, f in enumerate(FINGERS):
        t, b, l, j = LIMB[f].coords(q0); own = np.clip(H.own[:, k] * 1.6 - .1, 0, 1); r = np.maximum(np.hypot(b, l), 1e-6); c, e = b / r, l / r; g = THICK[f] * (1 + .07 * np.sin(k * 2.3 + 2 * s)); A = (T_SIDE, T_TOPS, T_PADS) if f == "Thumb" else (SIDE, TOPS, PADS); as_ = LEAN[s][f]; t_ = t + .02 * np.sin(k * 1.9 + s) + .06 * as_ * e
        m = e * e * A[0](t_) + c * c * np.where(c > 0, A[1](t_), A[2](t_)); w = np.where(t < 1.5, *SWELL[s][f]) * (1 + .5 * as_ * e * np.where(t < 1.5, 1, -1)); m = np.where(m > 0, m * w, m); m = m + bones(f, s, t, c, e, b, l); d += (own * g * m)[:, None] * (LIMB[f].b[j] * c[:, None] + LIMB[f].l[j] * e[:, None])
    h = np.zeros(len(q0)); at = lambda P, w: bell(np.linalg.norm((q0 - P) / np.asarray(w, float), axis=1), 1)
    K_ = {f: H.back(p)[0] for f, p in KN.items()}
    for f, mm in (("Index", 6.0), ("Middle", 6.6), ("Ring", 5.6), ("Pinky", 5.0)): h += bk * mm * at(K_[f], (11, 14, 13.5))
    ks = [K_[f] for f in FINGERS[1:]]
    for i, (a, b) in enumerate(zip(ks[:-1], ks[1:])):          # hollows between the bones of the hand: deep between the knuckles, running out to the wrist
        m = (a + b) / 2; h -= bk * free * (2.0, 3.2, 3.2)[i] * at(m + (0, 0, 3), (7.5, 14, 13)); w = H.back((m[0] * .60 + 1, 46), (m[0] * .82 + 1, 80), (m[0], m[2] - 2))
        dd, u, _ = line(q0, w); h -= bk * free * (-1.2, 1.7, 2.4)[i] * bell(dd, 8.0) * ss(u / .6)
    for f, mm, x0 in (("Index", 1.7, 10), ("Middle", 2.3, 3), ("Ring", 1.9, -6), ("Pinky", 1.3, -16)):          # tendons
        kx, kz = KN[f]; dd, u, _ = line(q0, H.back((x0, 12), (x0 + (kx - x0) * .50, 50), (x0 + (kx - x0) * .84, 92), (kx, kz - 2))); h += bk * free * mm * bell(dd, 4.0) * ss((u - .12) / .55) * (1 - .5 * ss((u - .8) / .2))
    h -= bk * free * 4.0 * at(H.back((42, 78))[0], (17, 22, 20))          # wasted muscle between thumb and index finger
    # thumb: long tendon from the wrist, hollow beside it, bone of its root
    dd, u, _ = line(q0, H.snap([(14, -26, -6), (24, -18, 22), (39, 0, 52), (54, 22, 74), (64, 34, 92)])); h += free * 2.6 * bell(dd, 3.8) * ss(u / .25) * ss((1 - u) / .15)
    h -= free * 3.2 * at(H.snap([(37, 8, 28)])[0], (10, 11, 13))
    # palm: ball of the thumb and outer edge slack and flat, hollow middle, pads under the fingers
    P = H.palm((30, 52), (-40, 50), (0, 78), (26, 141), (0, 146), (-30, 140), (-55, 128), (14, 26)); 
    for p, w, mm in zip(P, (22, 24, 22, 12, 12, 12, 11, 12), (1.5, 1.5, -4.0, 1.6, 2.4, 1.3, 1.9, -1.5)): h += pl * free * mm * at(p, w)
    # wrist: head of the ulna, waist, cords inside
    h += 5.0 * at(H.back((-32, -14))[0], (12, 14, 13)); w = np.exp(-((z + 2) / 17) ** 2) * np.clip(np.abs(n0[:, 0]) * 1.4 - .2, 0, 1); h -= 2.2 * w
    for xx, mm, w_ in ((-1, 2.0, 4.2), (15, 1.4, 4.0)): dd, u, _ = line(q0, H.palm((xx + 1, -44), (xx, -16), (xx - 2, 14))); h += pl * mm * bell(dd, w_) * ss((1 - u) / .45)
    H.fade = ss((z + 41) / 20); d = d + n0 * h[:, None]; H.q = q0 + d * H.fade[:, None]
    # smooth away what the sums left at the borders, not the forms
    m = H.spread(np.clip(1 - np.abs(H.own.max(1) * 2 - 1), 0, 1), 4)[:, None] * .5
    for _ in range(12): H.q += m * (H.L @ (H.q - q0) - (H.q - q0))
    return H

# ---------------------------------------------------------------- 2. relief: one height above the shaped skin, a function of the place on the UNSCULPTED hand, so the bake can ask for it again at texel size
VEINS = [      # seen from the back, (x, z) of each point, half width, height, how far it takes to rise and to sink (share of its length)
    (((31, -34), (30, -8), (25, 22), (19, 50), (15, 74), (12, 98), (12, 122), (14, 146)), 3.0, 2.3, (.38, .16)), (((15, 74), (26, 90), (40, 106), (43, 126), (44, 148)), 2.3, 1.5, (.02, .35)),
    (((-30, 4), (-37, 30), (-33, 56), (-40, 80), (-41, 102), (-42, 122), (-41, 142)), 2.8, 2.1, (.14, .18)), (((-40, 80), (-55, 94), (-64, 112), (-74, 138)), 2.2, 1.3, (.02, .35)),
    (((18, 55), (11, 60), (3, 73), (-8, 77), (-14, 70), (-23, 72), (-34, 60)), 2.6, 1.8, (.02, .02)), (((-8, 78), (-13, 96), (-15, 116), (-15, 140)), 2.4, 1.7, (.02, .25)),
    (((25, 22), (37, 42), (50, 58), (62, 70)), 2.3, 1.4, (.02, .35)), (((-33, 56), (-20, 38), (-11, 16), (-10, -10), (-12, -26)), 2.2, 1.1, (.02, .6)), (((-21, 74), (-26, 92), (-34, 100), (-41, 104)), 1.9, .9, (.03, .03)), (((6, 68), (3, 88), (10, 100)), 1.9, .8, (.03, .03))]
VEINS_R = [    # the other hand has another net: one big Y in the middle
    (((29, -34), (31, -6), (24, 24), (14, 48), (2, 66), (-8, 84), (-13, 104), (-15, 124), (-15, 146)), 3.1, 2.4, (.38, .16)), (((2, 66), (9, 86), (13, 108), (13, 130), (15, 148)), 2.6, 1.8, (.02, .2)),
    (((-34, 0), (-31, 28), (-39, 50), (-35, 74), (-43, 96), (-42, 118), (-40, 142)), 2.7, 2.0, (.14, .18)), (((-35, 74), (-22, 80), (-9, 86)), 2.3, 1.5, (.02, .02)), (((-43, 96), (-57, 106), (-66, 122)), 2.0, 1.1, (.02, .4)),
    (((24, 24), (34, 50), (33, 72), (41, 94), (44, 118), (45, 144)), 2.4, 1.6, (.02, .3)), (((33, 46), (47, 58), (60, 72)), 2.1, 1.2, (.03, .35)), (((-39, 50), (-24, 34), (-16, 8), (-19, -20)), 2.2, 1.1, (.02, .6)), (((13, 108), (24, 100), (38, 90)), 1.9, .8, (.03, .05))]
NAIL = dict(Thumb=(-11.0, 6.6, -10.4, 9.3), Index=(-10.2, 5.9, -8.0, 7.2), Middle=(-10.8, 6.5, -7.5, 8.2), Ring=(-11.0, 6.0, -8.3, 7.0), Pinky=(-8.2, 5.2, -5.3, 5.4))          # the base's nails in their own frames: root, front edge, the two sides

BROAD = dict(Thumb=.14, Index=.17, Middle=.18, Ring=.16, Pinky=.18)

class Relief:
    """x, n, own, W1 = places of the unsculpted hand (hand frame), their normals, finger shares; w = narrowest thing the caller can show, mm"""
    MASKS = ("nail", "vein", "knuckle", "crease")
    def __init__(R, H, x, n, own, w): R.H = H; R.s = H.s; R.x = x; R.n = n; R.own = own; R.w = np.broadcast_to(np.asarray(w, float), len(x)); R.h = np.zeros(len(x)); R.v = np.zeros(len(x)); R.m = {k: np.zeros(len(x)) for k in R.MASKS}; R.push = np.zeros_like(x); R.rim = np.zeros(len(x)); R.seed = 100 if H.s > 0 else 400
    def mark(R, k, i, v): R.m[k][i] = np.maximum(R.m[k][i], np.clip(v, 0, 1))
    def near(R, p, reach): p = np.asarray(p, float); return np.nonzero(((R.x > p.min(0) - reach) & (R.x < p.max(0) + reach)).all(1))[0]
    def wob(R, x, mm, f, k=0): return mm * np.stack([noise3(x * f, R.seed + k + j) for j in range(3)], 1)
    def groove(R, i, d, w, a):
        """a crease of half width w and depth a at distance d; what is too narrow for the caller gets wider and shallower"""
        W = np.maximum(w, R.w[i]); return a * (w / W) * bell(d, W)
    def vein(R, pts, w, a, ends):
        """a cord under thin skin: winding, thick and thin by turns, knotted at its valves, a faint gutter each side; where veins meet they join, they do not pile up"""
        i = R.near(pts, 13); X = R.x[i]; d, t, l = line(X + R.wob(X, 2.6, .030, 3) + R.wob(X, .8, .11, 6), pts); W = np.maximum(w * (1 + .22 * noise3(np.c_[t * l * .055, t * 0, t * 0 + w], R.seed)), R.w[i]); e = ss(t / ends[0]) * ss((1 - t) / ends[1]); kn = 1 + .20 * noise3(np.c_[t * l * .10, t * 0 + 3, t * 0 + w], R.seed + 1)
        v = a * e * kn * (np.exp(-np.abs(d / W) ** 2.3) - .15 * bell(d - 2.3 * W, .9 * W)); R.v[i] = np.where(v > 0, np.maximum(R.v[i], v), np.where(R.v[i] > 0, R.v[i], np.minimum(R.v[i], v))); R.mark("vein", i, e * bell(d, W * 1.25))
    def fold(R, pts, w=1.3, a=1.2, lip=.3, ends=(.2, .3), wob=1.0, mark="crease"):
        i = R.near(pts, 12); X = R.x[i]; d, t, l = line(X + R.wob(X, wob, .10, 12), pts); e = ss(t / ends[0]) * ss((1 - t) / ends[1]); W = np.maximum(w, 1.25 * R.w[i]); R.h[i] += e * (-a * (w / W) * bell(d, W) + lip * a * (w / W) * bell(d - 2.3 * W, 1.2 * W)); R.mark(mark, i, e * bell(d, W * 1.3)) if mark else None

    def fingers(R):
        x = R.x; bk = -R.n[:, 1]
        for k, f in enumerate(FINGERS):
            i = np.nonzero(R.own[:, k] > .15)[0]; X = x[i]; t, b, l, j = LIMB[f].coords(X); own = np.clip(R.own[i, k] * 1.6 - .25, 0, 1); r = np.maximum(np.hypot(b, l), 1e-6); c, e = b / r, l / r; ln = LIMB[f].len; h = np.zeros(len(i)); Fm = np.zeros(len(i)); Km = np.zeros(len(i))
            wo = .8 * noise3(X * .27, R.seed + 40 + k) + 1.3 * noise3(X * .085, R.seed + 50 + k)
            for q in (1, 2):
                d = (X - LIMB[f].J[q]) @ unit(LIMB[f].a[q - 1] + LIMB[f].a[q]); d = np.where(np.abs(d) < 26, d, 99); big = q == (1 if f != "Thumb" else 2); sc = THICK[f]
                # back: loose skin in folds like brackets round the middle of the joint
                for o, a, w in (((-12.6, 1.2, 1.7), (-6.6, 2.0, 1.8), (-.6, 2.4, 1.9), (5.2, 2.1, 1.8), (10.6, 1.2, 1.7), (-9.6, .5, .7), (-3.6, .7, .8), (2.4, .7, .8), (7.8, .5, .7)) if big else ((-5.6, 1.0, 1.6), (0, 1.6, 1.7), (-2.8, .5, .7), (2.8, .6, .7))):
                    o = o * sc; g = own * ss((c - .05) / .5) * R.groove(i, d - o + wo * .8 - np.sign(o + .1) * 5.5 * (1 - c) + 1.3 * e * np.sin(o * 3 + k), w, a * np.clip(.75 + 1.1 * noise3(np.c_[e * 1.7, e * 0 + o, d * .05], R.seed + 60 + k), .1, 1.4)); h -= g; Fm = np.maximum(Fm, g)
                h += own * ss((c - .05) / .5) * (.7 if big else .4) * bell(d + .5, 11 * sc if big else 6)          # the slack that lies in these folds
                Km = np.maximum(Km, own * ss((c + .15) / .6) * np.exp(-(d / (10.5 if big else 7.0)) ** 4))
                # pad side: the hinge creases
                for o, a in ((-1.6, 2.0), (2.6, 1.1)) if big and f != "Thumb" else ((.4, 1.7),): g = own * ss((-c + .10) / .45) * R.groove(i, d - o + .7 * wo + 1.6 * (1 + c) * np.sign(o), 1.25, a); h -= g; Fm = np.maximum(Fm, g)
                g = own * ss((-c + .05) / .5) * R.groove(i, d - (7.5 if big else -5.5) + 1.3 * wo, 1.1, .55); h -= g; Fm = np.maximum(Fm, .6 * g)
            if f != "Thumb":          # crease where the finger leaves the palm
                for o, a in ((dict(Index=.44, Middle=.47, Ring=.47, Pinky=.50)[f], 1.9), (dict(Index=.51, Middle=.54, Ring=.54, Pinky=.57)[f], .8)): g = np.clip(R.own[i, k] * 2, 0, 1) * ss((-c + .05) / .45) * R.groove(i, (t - o) * ln[0] + .8 * wo, 1.3, a); h -= g; Fm = np.maximum(Fm, g)
                # slack skin along the sides of the first bone
            h -= own * .30 * ss((-c + .2) / .5) * np.maximum(0, noise3(np.c_[e * 5, b * 0 + k, t * 3.2], R.seed + 70)) * ss((t - .5) / .1)
            pd = own * ss((-c + .25) / .5); h += pd * .8 * noise3(X * (.095, .095, .075), R.seed + 72 + k)          # the pads of a thin finger: lumpy, crossed by slanting folds
            for q, (t0, sl, a) in enumerate(((.62, .35, .8), (.78, -.30, 1.0), (1.36, .30, 1.1), (1.58, -.35, .9), (1.72, .2, .7), (2.32, -.25, .7))):
                if t0 > (1.2 if f == "Thumb" else 0): g = pd * R.groove(i, (t - t0 - .04 * np.sin(k * 3 + q)) * ln[int(t0)] + sl * (-1) ** k * l + 1.5 * wo, 1.4, a) * np.clip(.35 + 1.5 * noise3(np.c_[l * .10, l * 0 + q * 3, l * 0 + k], R.seed + 74), 0, 1); h -= g; Fm = np.maximum(Fm, .7 * g)
            R.h[i] += h; R.mark("crease", i, Fm); R.mark("knuckle", i, Km)
        for f in FINGERS[1:]:          # over the big knuckles
            p = R.H.back(KN[f])[0]; i = np.nonzero(np.linalg.norm(x - p, axis=1) < 26)[0]; q = x[i] - p; a = LIMB[f].a[0]; d = q @ a; e = q @ LIMB[f].l[0]; rr = np.hypot(d / 1.1, e); wo = 1.1 * noise3(x[i] * .16, R.seed + 61); g = 0
            kk = FINGERS.index(f); sh = 2.2 * np.sin(kk * 2.1 + R.s); an = .20 * np.sin(kk * 1.3 + 2 * R.s)
            for o, wd, a_ in ((-10.5, 1.7, .9), (-5.4, 1.8, 1.6), (.2, 1.8, 1.8), (6.0, 1.7, 1.2), (-8, .8, .5), (-2.6, .8, .7), (3.0, .8, .7)): g = np.maximum(g, ss(bk[i] * 1.6) * bell(d / 1.3, 11) * np.exp(-np.abs((e - 1.5 * np.sin(o + kk)) / (10.5 if abs(o) < 6 else 6.5)) ** 3) * R.groove(i, d - o - sh + an * e + 1.4 * wo + (.022 + .012 * np.sin(o * 9)) * e ** 2 * np.sign(o + .1), wd, a_) * ss(.6 + 1.2 * noise3(np.c_[e * .12, e * 0 + o * 2, d * .03], R.seed + 62)))
            R.h[i] -= g; R.mark("crease", i, g); R.mark("knuckle", i, ss(bk[i] * 1.6) * np.exp(-(rr / 14) ** 4))
        p = JO["Thumb"][1]; i = np.nonzero(np.linalg.norm(x - p, axis=1) < 34)[0]; q = x[i] - p; d = q @ LIMB["Thumb"].a[1]; c = unit(q) @ THUMB_N; R.mark("knuckle", i, ss((c - .3) / .4) * np.exp(-(d / 12) ** 4)); g = 0
        for o, a in ((-9, .6), (-2.6, .9), (4.2, .7)): e = q @ LIMB["Thumb"].l[1]; g = np.maximum(g, ss((c - .25) / .5) * bell(e - 3 * np.sin(o), 8) * R.groove(i, d - o + .02 * e * e * np.sign(o) + 1.6 * noise3(x[i] * .13, R.seed + 63), 1.5, a))
        R.h[i] -= g; R.mark("crease", i, g)

    def palm(R):
        P = lambda *q: R.H.palm(*q); v = 0 if R.s > 0 else 1
        for q, w, a, e in ((((44, 112), (30, 105), (14, 90), (4, 68), (3, 44), (11, 24)), 1.7, 2.6, (.06, .25)), (((44, 113), (24, 107), (2, 94 - 3 * v), (-20, 78 - 4 * v), (-38, 66)), 1.6, 2.2, (.06, .3)), (((-66, 112), (-46, 109), (-22, 113), (0, 124), (11, 142 + 3 * v)), 1.6, 2.3, (.05, .25)),
                           (((-3, 30), (-5, 56), (-4, 84), (-1, 118)), 1.4, 1.0, (.3, .3)), (((-26, 34), (-30, 54), (-28, 72)), 1.3, .7, (.3, .4)), (((-32, 6), (-10, 2), (12, 3), (31, 9)), 1.6, 1.6, (.12, .12)), (((-30, -5), (-6, -9), (14, -8), (31, -2)), 1.5, 1.1, (.15, .15)),
                           (((36, 96), (27, 80), (25, 60), (31, 42)), 1.4, 1.4, (.2, .4)), (((48, 88), (40, 72), (38, 54)), 1.4, 1.2, (.2, .4)), (((22, 92), (30, 78), (44, 66)), 1.4, 1.0, (.2, .4)), (((14, 66), (26, 58), (42, 54)), 1.4, .9, (.2, .4)), (((-14, 98), (-24, 84), (-44, 74)), 1.4, 1.0, (.3, .4)), (((-10, 60), (-24, 44), (-44, 40)), 1.4, .8, (.3, .4)), (((-16, 24), (-30, 22), (-46, 30)), 1.4, .8, (.3, .4)), (((-14, 108), (-12, 124), (-14, 138)), 1.2, .7, (.3, .3)), (((-40, 118), (-41, 130), (-42, 140)), 1.2, .6, (.3, .3)), (((18, 116), (15, 128), (16, 140)), 1.2, .6, (.3, .3)),
                           (((-68, 96), (-56, 92), (-44, 94)), 1.4, 1.5, (.05, .5)), (((-66, 84), (-54, 79), (-38, 82)), 1.4, 1.3, (.05, .5)), (((-60, 66), (-50, 62), (-34, 66)), 1.4, 1.1, (.05, .5)), (((-52, 50), (-43, 46), (-31, 50)), 1.4, .9, (.05, .5))): R.fold(P(*q), w, a, .22, e, 1.8)
        for f, (px, pz), r in (("Index", (27, 141), 11), ("Middle", (0, 146), 12), ("Ring", (-29, 140), 11.5), ("Pinky", (-54, 127), 9.5), ("", (-47, 34), 14)):          # hard pads of forty years of hammering
            p = P((px, pz))[0]; i = np.nonzero(np.linalg.norm(R.x - p, axis=1) < 26)[0]; q = R.x[i] - p; dd = np.hypot(q[:, 0] / 1.15, q[:, 2]) / r + .30 * noise3(R.x[i] * .11, R.seed + 21); e = ss(R.n[i, 1] * 1.6) * (1 - ss((dd - .45) / .65)); c = np.maximum(R.lines(i, 25, 6.0, .5, 210), R.lines(i, 105, 7.5, .5, 214))
            R.h[i] += .9 * e - .45 * e * c; R.mark("crease", i, .7 * e * c)
        if R.s > 0:          # a shrunken cord pulls the ring finger: common in old hands
            c_ = P((-8, 56), (-19, 80), (-22, 104), (-31, 122), (-30, 140)); i = R.near(c_, 14); d, t, l = line(R.x[i] + R.wob(R.x[i], 3.0, .045, 33), c_); R.h[i] += 1.5 * ss(t / .45) * ss((1 - t) / .2) * (bell(d, 2.7) - .3 * bell(d - 5.5, 2.6)) * np.clip(1 + .9 * noise3(np.c_[t * 5, t * 0, t * 0], R.seed + 35), .25, 1.5) * (1 - .8 * bell(t - .60, .07)); p = P((-26, 109))[0]; i = np.nonzero(np.linalg.norm(R.x - p, axis=1) < 14)[0]; R.h[i] -= 1.1 * bell(np.linalg.norm((R.x[i] - p) / (1.7, 1, 1), axis=1), 3.2)
        # web between thumb and index finger: folds that run over its edge
        for q, a in (([(42, 6, 92), (50, 20, 98), (46, 36, 96)], 1.0), ([(34, 2, 100), (45, 18, 106), (44, 36, 106)], .9), ([(50, 8, 84), (56, 24, 90), (54, 38, 86)], .7)): R.fold(R.H.snap(q), 1.4, a, .3, (.25, .25), 1.4)

    def lines(R, i, deg, step, w, k):
        """a family of roughly parallel creases, each of its own strength, broken and winding: how skin really cracks. 0..1, narrower than the caller can show = weaker"""
        X = R.x[i]; u, v = X[:, 0] + .6 * X[:, 1], X[:, 2] - .35 * X[:, 1]; a = np.radians(deg); s = (u * np.cos(a) + v * np.sin(a)) / step + .9 * noise3(X * (.22 / step), R.seed + k) + .35 * noise3(X * (.9 / step), R.seed + k + 1); al = -u * np.sin(a) + v * np.cos(a); n = np.round(s); W = np.maximum(w, R.w[i])
        return np.clip(.25 + 1.5 * noise3(np.c_[n * 3.7, al * (.30 / step), n * 0 + k], R.seed + k + 2), 0, 1) * (w / W) * bell((s - n) * step, W)
    def skin(R):
        """loose old skin: long shallow wrinkles across the back, crossing finer ones, dry cracked palm"""
        x = R.x; bk = ss(-R.n[:, 1] * 1.5) * (1 - R.m["nail"]); pl = ss(R.n[:, 1] * 1.5); q = x + R.wob(x, 5, .03, 80); fr = 1 - np.clip(R.own.max(1) * 1.5, 0, 1)
        def ridged(f, k, wd): a = np.abs(noise3(q * f, R.seed + k)); return np.exp(-(a / wd) ** 2)
        fine_ = ss((1.3 - R.w) / .6); wd = np.maximum(.16, R.w * .10); long_ = ridged((.030, .05, .15), 81, wd) * (.16 / wd); al = slice(None); R.h -= fine_ * bk * (1 + .8 * R.m["knuckle"]) * (.13 * R.lines(al, 38, 1.7, .24, 220) + .12 * R.lines(al, -44, 1.9, .24, 224) + .16 * R.lines(al, 84, 3.6, .3, 228)); R.h -= bk * .50 * long_ * (.5 + .5 * fr) * (1 - .6 * R.m["knuckle"]); R.h += bk * .30 * fbm(x * .055, 2, R.seed + 83) + pl * .75 * fbm(x * .042, 2, R.seed + 87)
        net = np.maximum.reduce([R.lines(al, 14, 8.0, .55, 240), R.lines(al, 112, 9.5, .55, 244), .8 * R.lines(al, 62, 6.5, .45, 248)]); tiny = np.maximum(R.lines(al, -28, 2.7, .26, 252), R.lines(al, 48, 2.3, .26, 256)); R.h -= pl * (.42 * net + .17 * fine_ * tiny); R.mark("crease", al, pl * (.55 * net + .2 * tiny * fine_) + .35 * bk * long_)
        # wrist: rings of slack skin on the back where the hand bends up
        z = x[:, 2]; g = 0
        for o in (-13, -7, -1.5, 5): g = np.maximum(g, bk * bell(x[:, 0] - 2, 26) * R.groove(slice(None), z - o + 2.2 * noise3(x * (.05, .02, .02), R.seed + 85 + o) + .004 * x[:, 0] ** 2, 1.3, .7))
        R.h -= g

    def nail(R, f):
        """broad, thick, yellow nail: a straight stiff plate that stands off the worn finger tip, ribbed along, stepped across; its edge broken; walls of skin beside it"""
        c0, m, u_, v_ = R.H.nail[f]; root, front, v0, v1 = NAIL[f]; mid, b = (v0 + v1) / 2, (v1 - v0) / 2; q = R.x - c0; i = np.nonzero(np.linalg.norm(q, axis=1) < 24)[0]; q = q[i]; u, v, d = q @ u_, q @ v_ - mid, q @ m; k = R.seed + 70 + FINGERS.index(f); W = np.maximum(.3, R.w[i] * .8); kind = DAMAGE[R.s].get(f, "")
        Q0 = R.H.q0 - c0; U, V, D = Q0 @ u_, Q0 @ v_ - mid, Q0 @ m; g = (np.abs(V) < .85 * b) & (U > root + 1.5) & (U < front - 2) & (np.abs(D) < 5); fit = np.linalg.lstsq(np.stack([U[g] * 0 + 1, U[g], V[g], V[g] ** 2, V[g] ** 4], 1), D[g], rcond=None)[0]; plate = lambda a, c: fit[0] + fit[1] * a + fit[2] * c + fit[3] * c * c + fit[4] * c ** 4
        th = 1.55 if "claw" in kind else 1.0; gap = plate(u, v) - d; e = ss((b - np.abs(v)) / .9 + .5) * ss((u - root - 2.0 * (v / b) ** 4) / 1.4 + .5) * np.where(u > front - 3, ss((2.0 - gap) / .5) * ss((front + 1.3 - u) / .5), ss((2.2 - gap) / .8)) * (gap > -2.5)
        out = (4.2 if "claw" in kind else 3.0) + 1.0 * noise3(np.c_[v / b * 1.5, v * 0, v * 0], k) - .7 * (v / b) ** 2
        if "chip" in kind: out = out - 3.4 * bell(v - .42 * b, .26 * b)
        if "split" in kind: out = out - 1.6 * bell(v + .28 * b, .12 * b)
        rise = np.clip((u - root) / (front - root), 0, 1.1); fw = out * ss((u - front + 6.5) / 6.5); up = th * (.35 + 1.0 * rise ** 1.4) + (.5 * th * (v / b) ** 2 * rise if "claw" not in kind else -.8 * (v / b) ** 2 * rise) + (.9 * bell(u - root - 7, 4.) if "black" in kind else 0)          # flat and spreading in front, the claw rolls in
        R.push[i] += e[:, None] * ((plate(u + fw, v) - plate(u, v) + up)[:, None] * m + fw[:, None] * u_)
        wide = BROAD[f] * np.clip(v, -b, b) * np.exp(-(np.maximum(np.abs(v) - b, 0) / 4.5) ** 2) * ss((u - root + 6) / 8) * ss((front + 3 - u) / 5 + .2) * ss((d + 9) / 4); R.push[i] += wide[:, None] * v_; R.rim[i] = np.maximum(R.rim[i], ss((u - front + 2.5) / 1.5) * ss((front + 2.0 - u) / 1.0) * (np.abs(v) < b * 1.25) * (gap < 3.5) * (gap > -2.5))
        h = e * (.15 * noise3(np.c_[v * 1.05, u * .03, v * 0], k + 5) + .16 * noise3(np.c_[v * .42, u * .04, v * 0], k + 6) + .16 * noise3(np.c_[u * .30, v * .05, v * 0], k + 2)) * th
        side = np.abs(v) - b - .5; al = ss((front - .5 - u) / 3 + .5) * ss((u - root) / 3 + .2) * (d > -7); h += al * (-R.groove(i, side, .7, .7) + .7 * bell(side - 2.6, 1.7)); cut = u - root + .6 - 2.0 * (v / b) ** 4; near = ss((1.1 * b - np.abs(v)) / (.35 * b)) * (d > -5); h += near * (.8 * bell(cut + 1.9, 1.5) * (1 + .5 * noise3(np.c_[v * .5, v * 0, v * 0], k + 8)) - R.groove(i, cut, .6, .7))
        if "split" in kind: h -= e * ss((u - root - 5) / 6) * R.groove(i, v + .28 * b - .04 * u + .4 * np.sin(u * .6), .45, 1.3)
        R.h[i] += h; R.mark("nail", i, e)

    def run(R):
        for f in FINGERS: R.nail(f)
        R.fingers(); R.palm(); nl = R.m["nail"]
        for p, w, a, e in (VEINS if R.s > 0 else VEINS_R): R.vein(R.H.back(*p), w, a, e)
        # veins that climb the sides of the fingers
        for f, o in (("Index", -1), ("Middle", 1), ("Ring", -1), ("Middle", -1)):
            Lm = LIMB[f]; q = [Lm.J[0] + Lm.a[0] * Lm.len[0] * t + (Lm.b[0] * np.cos(a) + Lm.l[0] * np.sin(a) * o) * 22 for t, a in ((.50, .75), (.64, .95), (.78, .80), (.92, 1.15))]; R.vein(R.H.snap(q), 1.9, 1.0, (.2, .35))
        R.skin(); return R.h + R.v * (1 - nl)
DAMAGE = {1: dict(Thumb="claw split", Index="", Middle="black", Ring="chip", Pinky=""), -1: dict(Thumb="split", Index="chip", Middle="", Ring="split", Pinky="claw")}

def edge(H):
    """what the mesh can hold at every point, mm"""
    e = np.zeros(len(H.q0)); k = np.zeros(len(e))
    for a, b in ((0, 1), (1, 2), (2, 0)): l = np.linalg.norm(H.q0[H.t[:, a]] - H.q0[H.t[:, b]], axis=1); np.add.at(e, H.t[:, a], l); np.add.at(k, H.t[:, a], 1)
    return H.spread(e / np.maximum(k, 1), 6)

CROOK = {1: dict(Index=((2, -9, 0),), Pinky=((1, -5, 0), (2, 11, 8)), Middle=((2, 6, 4),)), -1: dict(Ring=((1, 6, 0), (2, -10, 6)), Index=((2, -6, 5),), Pinky=((2, 8, 0),))}          # finger: (joint, turn sideways towards the little finger, bend to the palm) degrees
def crook(H):
    """fingers worn crooked by fifty years: the bone beyond a joint stands a little off its line"""
    for f, L_ in CROOK[H.s].items():
        k = FINGERS.index(f); Lm = LIMB[f]; t = Lm.coords(H.q0)[0]; own = np.clip(H.own[:, k] * 1.6 - .1, 0, 1)
        for j, side, down in L_[::-1]: w = own * ss((t - j) / .34 + .5); q = H.q - Lm.J[j]; H.q = H.q + w[:, None] * (q @ (rot(AX[f], down) @ rot(BACK, side)).T - q)

def sculpt(side):
    H = shape(Hand(side)); n = kit.vertex_normals(H.q, H.t); R = Relief(H, H.q0, H.n0, H.own, edge(H) * .85); h = R.run() * H.fade; g = h - H.L @ h; h = h - .30 * (g - H.L @ g); nl = H.spread(R.m["nail"], 1); m = np.maximum(np.clip(H.spread(R.rim, 1) * 1.5, 0, 1), np.clip(H.spread(4 * nl * (1 - nl), 1) * 1.3, 0, 1) * .8)[:, None] * .5
    for _ in range(6): R.push += m * (H.L @ R.push - R.push)          # no crumbs on the broken edges
    H.q = H.q + n * h[:, None] + R.push; crook(H); H.h = h; H.m = R.m; H.R = R; return H

# ---------------------------------------------------------------- 3. the hand closed round the handle
HANDLE_R = 21.0; GRIP_Z = 105.0; HANDLE_DIR = unit(JO["Index"][0] - JO["Pinky"][0])          # the knuckle line, little finger to index finger = towards the mallet's head for the right hand
def off_axis(x, mid, k): q = x - mid; return np.linalg.norm(q - np.outer(q @ k, k), axis=1) - HANDLE_R

class Grip:
    """bends one finger joint after the other until the skin lies on the wood, the way a hand closes; then the thumb is laid over the fingers"""
    def __init__(g, H, sink=.6):
        g.H = H; g.sink = sink; k = np.arange(len(H.i)) % 3 == 0; g.k = np.nonzero(k)[0]; g.rest = H.rest[g.k] + to_rest(H.q[g.k] - H.q0[g.k], H.s); g.W = H.W[g.k]; s = "Left" if H.s > 0 else "Right"; g.s = s; g.B = {f: [g.W[:, body.IX["%sHand%s%d" % (s, f, j)]] for j in (1, 2, 3)] for f in FINGERS}; g.palm = (H.own[g.k].max(1) < .3) & (H.q0[g.k, 2] > 8)
        g.bones = [b for b in body.BONES if b[0].startswith("mixamorig:%sHand" % s) or b[0].replace("mixamorig:", "") in ("Hips", "Spine", "Spine1", "Spine2", s + "Shoulder", s + "Arm", s + "ForeArm")]; g.cols = [body.IX[b[0].replace("mixamorig:", "")] for b in g.bones]          # only the bones this hand hangs on
        g.tt = np.stack([LIMB[f].coords(H.q0[g.k])[0] for f in FINGERS]); g.lay({f: (FIST0[f][0], 65, 0, 0) if f != "Thumb" else (30, 0, 0, 0, 0) for f in FINGERS})
    def lay(g, G):
        """where the handle lies: as deep in the palm and across the roots of the fingers as it goes without sinking in; it may lean a little from the line of the knuckles"""
        x = g.at(G); p = x[g.palm]; soft = g.sink; best = None
        for lean in np.arange(-6, 6.1, 1.0):
            k = unit(HANDLE_DIR + (0, np.sin(np.radians(lean)), 0)); lo, hi = 45., 90.
            for _ in range(9): y = (lo + hi) / 2; lo, hi = (lo, y) if (off_axis(p, np.array((0, y, GRIP_Z)), k) + soft).min() > 0 else (y, hi)
            d = off_axis(p, np.array((0, hi, GRIP_Z)), k); e = hi + 3 * np.sort(np.maximum(d, 0))[:len(d) // 12].mean()
            if best is None or e < best[0]: best = e, k, hi, lean
        _, g.dir, y, g.lean = best; g.mid = np.array((0, y, GRIP_Z))
    def pose(g, G): return body.JPose(turns(g.H.s, G), bones=g.bones)
    def at(g, G, sub=None): P = g.pose(G); r, W = sub or (g.rest, g.W); return (P.skin(r, W[:, g.cols]) - P.heads["mixamorig:%sHand" % g.s]) * (g.H.s, 1, 1) @ F.T / MM
    def close(g, G):
        G = {f: list(v) for f, v in G.items()}
        for f in FINGERS[1:]:
            k = FINGERS.index(f); o = g.H.own[g.k, k]; ow = np.nonzero(o > .3)[0]; o = o[ow]; own = o > .5; t = g.tt[k][ow]; sub = g.rest[ow], g.W[ow]; part = [own & (t > max(j + .05, .52)) & (t < j + 1.05) for j in range(3)]; tip = own & (t > 2.1); root = t < .52          # the flesh at the root of a bent finger gives way a little
            G[f][1:] = [70, 60, 30]; palm = cKDTree(g.at(G)[g.palm]); G[f][1:] = [0, 0, 0]
            def gap(j, a):
                G[f][j] = a; x = g.at(G, sub); d = off_axis(x[part[j - 1]], g.mid, g.dir).min(); d = min(d, off_axis(x[root], g.mid, g.dir).min() + 1.4) if j == 1 else d
                return min(d, palm.query(x[tip])[0].min() - 2.6 - g.sink) if j == 3 or (j == 2 and a > 70) else d          # the tip stops at the palm
            for j, top in ((1, 90), (2, 105), (3, 65)):
                a = 5.; ok = 0.
                while a <= top and gap(j, a) > -g.sink: ok = a; a += 5
                lo, hi = ok, min(ok + 5, top)
                for _ in range(5): m = (lo + hi) / 2; lo, hi = (m, hi) if gap(j, m) > -g.sink else (lo, m)
                G[f][j] = lo
            # then let the three bends share the work until the pads of all three bones lie on the wood
            from scipy.optimize import minimize
            pads = own & (g.H.n0[g.k[ow]] @ BACK < -.6) & (t > .6); al = own & (t > .52); a0 = np.array(G[f][1:]); seg = np.clip(t, 0, 2.99).astype(int); P_ = [pads & (seg == j) for j in range(3)]
            def E(v):
                G[f][1:] = v; x = g.at(G, sub); q = off_axis(x[al], g.mid, g.dir); w = np.maximum(0, -(np.r_[q, off_axis(x[root], g.mid, g.dir) + 1.4] + g.sink)); c = sum(np.maximum(np.sort(off_axis(x[p_], g.mid, g.dir))[:p_.sum() // 3], 0).mean() for p_ in P_); tp = np.maximum(0, 2.6 - palm.query(x[tip])[0].min()); return c + 6 * w.max() + 30 * w.mean() + 3 * tp + .0015 * (v[2] - .55 * v[1]) ** 2 + .1 * np.maximum(0, -v).sum() + .05 * np.maximum(v - (88, 105, 65), 0).sum()
            r = minimize(E, a0, method="Nelder-Mead", options=dict(maxiter=90, xatol=.15, fatol=.005, initial_simplex=a0 + np.array(((0, 0, 0), (-5, 0, 6), (0, -12, 14), (3, -6, 4))))); G[f][1:] = list(r.x)
        return {f: tuple(float(np.round(q, 1)) for q in v) for f, v in G.items()}
    def thumb(g, G):
        """lay the thumb over the first two fingers: its pad on them, nothing inside anything. A search from THUMB0 (fixed seed), then a descent"""
        from scipy.optimize import minimize
        G = dict(G); G["Thumb"] = tuple(THUMB0); H = g.H; name = "mixamorig:%sHand" % g.s; P = body.JPose(turns(H.s, G)); q = (P.skin(H.rest + to_rest(H.q - H.q0, H.s), H.W) - P.heads[name]) * (H.s, 1, 1) @ F.T; fin = H.own[:, 1:].max(1) > .5; t = H.t[fin[H.t].all(1)]; u, inv = np.unique(t, return_inverse=True); S = kit.SDF(q[u], inv.reshape(-1, 3), h=.0025, pad=.012, band=.012, rc=.001); lo = q[u].min(0) - .01; n_ = np.ceil((q[u].max(0) + .01 - lo) / .0018).astype(int); ax = [lo[i] + .0018 * np.arange(n_[i]) for i in range(3)]; V_ = S(np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)).reshape(n_) / MM; V_ = np.where(V_ > 12, 12, V_); from scipy.ndimage import map_coordinates
        k = np.nonzero(H.own[g.k, 0] > .6)[0]; r, W = g.rest[k], g.W[k][:, g.cols]; tt = LIMB["Thumb"].coords(H.q0[g.k[k]])[0]; pad = (np.abs(tt - 2.5) < .3) & (H.n0[g.k[k]] @ THUMB_N < -.7); hd = lambda n: (P.heads[name + n] - P.heads[name]) * (H.s, 1, 1) @ F.T / MM; goal = (hd("Index2") + hd("Index3") + hd("Middle2") + hd("Middle3")) / 4 + (3, 12, 0); out = tt > .9
        def E(v, tell=False):
            G["Thumb"] = tuple(v); Q = g.pose(G); y = (Q.skin(r, W) - Q.heads[name]) * (H.s, 1, 1) @ F.T / MM; ds = map_coordinates(V_, ((y * MM - lo) / .0018).T, order=1, mode="constant", cval=12); d = np.minimum(ds, off_axis(y, g.mid, g.dir)); w = np.maximum(0, -(d[out] + .3)); c = d[pad]; o = v - THUMB0
            if tell: return dict(deepest=round(float(-d[out].min()), 2), pad_gap=round(float(np.sort(c)[:len(c) // 5].mean()), 2), goal_off=(y[pad].mean(0) - goal).round(1).tolist())
            return 2 * w.max() ** 2 + 20 * (w ** 2).mean() + .5 * np.maximum(np.sort(c)[:len(c) // 5].mean() - .3, 0) ** 2 + .012 * ((y[pad].mean(0) - goal) ** 2 * (1, .3, 1)).sum() + .0025 * (o ** 2 * (1, 1, 1, .5, .5)).sum() + .1 * (np.minimum(v[3:], 0) ** 2).sum() + .1 * (np.maximum(v[3:] - (55, 70), 0) ** 2).sum()
        rs = np.random.RandomState(5); V = THUMB0 + rs.normal(0, 1, (320, 5)) * (16, 14, 18, 14, 16); V[0] = THUMB0; e = np.array([E(v) for v in V]); best = min((minimize(E, V[i], method="Nelder-Mead", options=dict(maxiter=180, xatol=.2, fatol=.01)) for i in np.argsort(e)[:2]), key=lambda r: r.fun); info = E(best.x, True); G["Thumb"] = tuple(float(np.round(q, 1)) for q in best.x); g.report = dict(cost=round(float(best.fun), 2), **info); return G
    def beside(g, G):
        """how deep each finger is in its neighbour, mm"""
        x = g.at(G); out = {}
        for a, b in zip(FINGERS[1:-1], FINGERS[2:]):
            A, B_ = (sum(g.B[f]) > .75 for f in (a, b)); d, k = cKDTree(x[B_]).query(x[A]); out[a, b] = d.min()
        return out
THUMB0 = np.array((36., 0, 25, 18, 25))
RELAX = {1: dict(Index=(2, 9, 17, 9), Middle=(-2, 14, 21, 10), Ring=(-5, 19, 25, 13), Pinky=(-12, 22, 28, 14), Thumb=(-6, 4, 0, 7, 11)), -1: dict(Index=(3, 12, 20, 9), Middle=(-1, 18, 24, 12), Ring=(-7, 21, 25, 11), Pinky=(-13, 20, 27, 15), Thumb=(-4, 5, 2, 9, 12))}          # hanging hands: the right one is used to the handle and stays more closed
FIST0 = dict(Index=(2, 0, 0, 0), Middle=(-1, 0, 0, 0), Ring=(-8, 0, 0, 0), Pinky=(-18.5, 0, 0, 0), Thumb=(36, 0, 25, 18, 25))
OPEN = {f: (0, 0, 0, 0) for f in FINGERS[1:]}; OPEN["Thumb"] = (0, 0, 0, 0, 0)

def cylinder(mid, HANDLE_DIR=HANDLE_DIR, half=110):
    a = np.linspace(0, 2 * np.pi, 65)[:-1]; e1 = unit(np.cross(HANDLE_DIR, (0, 1, 0))); e2 = np.cross(HANDLE_DIR, e1); r = HANDLE_R * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2); j = np.arange(64); k = (j + 1) % 64; return np.concatenate([mid - HANDLE_DIR * half + r, mid + HANDLE_DIR * half + r]) * MM, np.concatenate([np.c_[j, k, k + 64], np.c_[j, k + 64, j + 64]])

# ---------------------------------------------------------------- 4. what the painter needs, saving
def paint(H, R):
    """white greasepaint left on the backs of the hands: signed distance to its ragged edge along the skin, rest metres, positive = paint. Worn off knuckles, nails, finger tips, palms and the ridges of the veins; it stays in the hollows"""
    x, n = H.q0, H.n0; m = R.m; nq = kit.vertex_normals(H.q, H.t); proud = ((H.q - H.spread(H.q, 60)) * nq).sum(1); proud = proud - H.spread(proud[:, None], 200)[:, 0] * .5          # how far a place stands out of its surroundings, mm: that is where hands rub
    P = 9 * ss((-n[:, 1] + .25) / .7) - 4.4 + 8.5 * fbm(x * .024, 2, R.seed + 90) + 5.0 * fbm(x * (.085, .085, .05), 3, R.seed + 92) + 1.6 * noise3(x * .24, R.seed + 91) - 5.5 * np.clip(proud / .45, -.5, 1.6) - 2.6 * m["knuckle"] - 14 * m["nail"] + 2.0 * m["crease"] - (0 if H.s > 0 else 1.6)          # the right hand works more
    for k, f in enumerate(FINGERS): t = LIMB[f].coords(x)[0]; P -= np.clip(H.own[:, k] * 1.6 - .2, 0, 1) * (1.0 + 6.0 * ss((t - 1.1) / 1.0))
    P -= 9 * ss((-14 - x[:, 2]) / 16); e = np.concatenate([H.t[:, [0, 1]], H.t[:, [1, 2]], H.t[:, [2, 0]]]); a, b = P[e[:, 0]], P[e[:, 1]]; c = a * b < 0; w = (a[c] / (a[c] - b[c]))[:, None]; edge_ = x[e[c, 0]] * (1 - w) + x[e[c, 1]] * w
    return np.sign(P) * np.minimum(cKDTree(edge_).query(x)[0], 12) * MM / K

_HANDS = {}
def fine(v, b, w=.3):
    """for the texture bake: what the mesh was too coarse for. v (n,3) = points of the L3 body round each texel, b = their weights, w = size of a texel on the hand in mm at world size.
    Gives the height to add along the normal of the finished body (n,), in REST metres (times 1.464 in the world), and the masks at full sharpness {nail, vein, knuckle, crease}; zero away from the hands. First call sculpts both hands again (20 s)"""
    v = np.asarray(v); b = np.asarray(b, float); h = np.zeros(len(v)); M = {k: np.zeros(len(v)) for k in Relief.MASKS}
    for s in (1, -1):
        if s not in _HANDS: _HANDS[s] = sculpt(s)
        H = _HANDS[s]; at = np.full(max(v.max() + 1, H.i.max() + 1), -1); at[H.i] = np.arange(len(H.i)); k = at[v]; j = np.nonzero((k >= 0).all(1))[0]; k = k[j]; mix = lambda a: np.einsum("nk,nk...->n...", b[j], a[k])
        if not len(j): continue
        fd = mix(H.fade); g = fd > 0; j, k, fd = j[g], k[g], fd[g]; n = unit(mix(H.n0)); R = Relief(H, mix(H.q0), n, mix(H.own), w); h[j] = (R.run() * fd - mix(H.h)) * MM / K
        for m in M: M[m][j] = R.m[m] * (fd if m != "nail" else 1)
    return h, M

def as_angles(H, g, G, handle=None):
    s = g.s; T = turns(H.s, G); Q = body.t_pose(); R_ = Q.R[body.IX[s + "Hand"]]; from scipy.spatial.transform import Rotation as Ro; deg = lambda M: np.degrees(Ro.from_matrix(M).as_rotvec()).round(2).tolist()
    o = dict(degrees={f: dict(zip(("across", "down", "roll", "middle", "tip") if f == "Thumb" else ("spread", "knuckle", "middle", "tip"), [round(float(v), 1) for v in G[f]])) for f in FINGERS}, rest_turns={k: deg(v) for k, v in T.items()}, tpose_turns={k: deg(R_ @ v @ R_.T) for k, v in T.items()}); return o

def handle_of(H, g):
    """where the handle lies in the closed hand: middle and direction (towards the index finger = the mallet's head)"""
    o = {}; s = g.s; i = body.IX[s + "Hand"]; f = lambda v: (np.asarray(v, float) @ F) * (H.s, 1, 1)
    for n in ("bind", "t_pose"): Q = getattr(body, n)(); R_ = Q.R[i]; c = Q.heads["mixamorig:%sHand" % s]; o[n] = dict(wrist=c.round(4).tolist(), middle=(c + R_ @ f(g.mid) * MM).round(4).tolist(), direction=(R_ @ f(g.dir)).round(4).tolist(), from_wrist=(R_ @ f(g.mid) * MM).round(4).tolist())
    return o

def save():
    T = time.time(); n = len(np.load(C + "base_L3.npz")["co"]); d = np.zeros((n, 3), np.float32); M = {k: np.zeros(n, np.float32) for k in ("nail", "vein", "knuckle", "crease")}; M["paint"] = np.full(n, -12 * MM / K, np.float32); J = dict(about="Finger angles of the Clown's hands, degrees from the REST pose (hands.py turns()). degrees: spread = turn about the back of the hand, + towards the little finger; knuckle, middle, tip = bend towards the palm. Thumb: across the palm (about the hand's long axis), down (its own hinge), roll (own length), then the two outer joints. rest_turns = rotation vectors in degrees for body.JPose (rest world axes); tpose_turns = the same turns in T-pose world axes, local to the parent, for motion.set_local(). handle = middle and direction of the 42 mm handle in the closed fist, metres; direction points to the index finger = to the mallet's head for both hands.", finger_axes_frame={f: AX[f].round(4).tolist() for f in FINGERS})
    for s in (1, -1):
        H = sculpt(s); d[H.i] = to_rest(H.q - H.q0, s)
        for k, v in H.m.items(): M[k][H.i] = v * H.fade if k != "nail" else v
        M["paint"][H.i] = paint(H, H.R); g = Grip(H); G = g.thumb(g.close(FIST0)); J["left" if s > 0 else "right"] = dict(open=as_angles(H, g, OPEN), relaxed=as_angles(H, g, RELAX[s]), fist=as_angles(H, g, G), handle=handle_of(H, g), thumb_check=g.report); print("%s hand: %d points, largest move %.1f mm (world), fist %s, %.0f s" % (g.s, len(H.i), np.linalg.norm(H.q - H.q0, axis=1).max(), G, time.time() - T), flush=True)
    np.savez(C + "hands_new.npz", d=d, **{"m_" + k: v for k, v in M.items()}); os.replace(C + "hands_new.npz", C + "d_hands.npz"); json.dump(J, open(C + "hands_new.json", "w"), indent=1); os.replace(C + "hands_new.json", C + "hands_grip.json"); print("saved, %.0f s" % (time.time() - T))

if __name__ == "__main__": save()
