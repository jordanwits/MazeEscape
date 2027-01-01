"""His hands: the Drifter's finished sculpt (../nurse/cache/hand_steps.npz holds it taken apart into the steps it was made in, its last step is ../drifter/cache/hand_hi.npz) put together again with fewer veins, tendons and
bones showing, then fattened: every finger thicker about its own bone, the palm deeper, pads of flesh, broad blunt fingertips, a wrist that runs into a thick forearm.
   python hands.py          cache/hand_hi.npz: co (left hand, unit scale rest pose, for the joints in joints.py), tris, idx into base_L3
Everybody who puts these hands on a pose uses posed(P, side); hand_turns() is the relaxed hand, use it as dict(stance.turns(fingers=False), **hands.hand_turns())."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit"); STEPS = HERE + "/../nurse/cache/hand_steps.npz"; HIS = HERE + "/../drifter/cache/hand_hi.npz"
import kit, joints
from posing import rot
from sculpt import Clay, ss
from body import weights_for, IX, NAMES
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); FINGERS = ("Index", "Middle", "Ring", "Pinky"); MM = 1e-3 / joints.SCALE          # a millimetre on the finished man
KEEP = dict(knuckles=.68, veins=.30, lines=1., lumps=.6, wrist=.25, heel=.80, heads=.40, tips=1., little=1.)          # how much of each step of the lean man's sculpt is left
def frame(L=joints.L):
    """wrist joint, direction towards the middle knuckle, side of the thumb, back of the (left) hand"""
    b, m, i, p = (np.array(q, float) for q in (L["Hand"], L["Middle"][0], L["Index"][0], L["Pinky"][0])); ax = unit(m - b); sd = unit((i - p) - ((i - p) @ ax) * ax); bk = np.cross(ax, sd); return b, ax, sd, bk if bk[0] > 0 else -bk
def along(co): b, ax, _, _ = frame(); f = unit(b - np.array(joints.L["ForeArm"])); r = co - b; return np.where(r @ ax > 0, r @ ax, np.minimum(r @ f, 0)) * joints.SCALE          # metres from the wrist joint, towards the fingers +
NAIL = np.array([.35, -.55, .55])          # which way the thumb's nail looks in the rest pose
THICK = dict(Index=1.095, Middle=1.09, Ring=1.095, Pinky=1.12, Thumb=1.10); TIP = 1.05          # fingers about their bones; the last joint is that much broader still, sideways only
def fatten(c, W):
    """in proportion to the bone each spot sits on, blended like the skin itself"""
    b, ax, sd, bk = frame(); x = c.co; at = along(x); D = np.zeros_like(x); w = W[:, IX["LeftHand"]] + W[:, IX["LeftForeArm"]]; r = x - b; k = ss((at + .100) / .100); D += (w * k)[:, None] * (((.045 + .070 * ss((.030 - at) / .04)) * (r @ sd))[:, None] * sd + ((.105 + .025 * ss((.030 - at) / .04)) * (r @ bk))[:, None] * bk)
    for f in FINGERS + ("Thumb",):
        q = [np.array(p) for p in joints.L[f]]; up = bk if f != "Thumb" else NAIL
        for j in range(3): a = unit(q[j + 1] - q[j]); d = unit(up - (up @ a) * a); s = np.cross(a, d); r = x - q[j]; k = THICK[f] - 1; D += W[:, IX["LeftHand%s%d" % (f, j + 1)], None] * (((k + (TIP - 1) * (j == 2)) * (r @ s))[:, None] * s + ((k - .02 * (j == 2)) * (r @ d))[:, None] * d)
    c.co += D; c.recalc()
def pads(c, W):
    """soft flesh: ball of the thumb, heel of the hand, a puffy back between wrist and knuckles, cushions between the joints of the fingers"""
    b, ax, sd, bk = frame(); q = {k: [np.array(p) for p in v] for k, v in joints.L.items() if k in FINGERS + ("Thumb",)}; x = c.co; h = np.zeros(len(x)); front = np.clip(-(c.n @ bk) * 1.3 - .1, 0, 1); back = np.clip(c.n @ bk * 1.4 - .2, 0, 1); G = lambda p, r: np.exp(-(np.linalg.norm(x - p, axis=1) / (r * MM)) ** 2)
    h += 1.5 * front * G((q["Thumb"][0] + q["Thumb"][1]) / 2 - bk * 10 * MM, 20) + 1.4 * front * G(b + ax * 42 * MM - sd * 24 * MM - bk * 12 * MM, 23) + .9 * front * G((q["Index"][0] + q["Ring"][0]) / 2 - ax * 4 * MM - bk * 10 * MM, 22)
    r = (x - b) @ ax / MM, (x - b) @ sd / MM; h += 1.3 * back * np.exp(-((r[0] - 48) / 24) ** 2 - ((r[1] - 2) / 30) ** 2)
    for f in FINGERS:
        for j, a in ((0, .62), (1, .50)): p, e = q[f][j], q[f][j + 1]; m = p * (.42 if j == 0 else .5) + e * (.58 if j == 0 else .5); u = unit(e - p); s = (x - m) @ u / (np.linalg.norm(e - p) * .40); own = np.clip(W[:, [IX["LeftHand%s%d" % (f, k)] for k in (1, 2, 3)]].sum(1) * 1.5 - .3, 0, 1); h += a * own * np.exp(-s ** 2) * (.35 + .65 * front)
    c.co += c.n * (h * MM)[:, None]; c.recalc()
def sculpt():
    s = np.load(STEPS); assert np.abs(np.load(HIS)["co"] - s["little"]).max() < 1e-6, "the Drifter's hand is no longer what the steps give"; b = np.load(HERE + "/cache/base_L3.npz")["co"][s["idx"]].astype(float); W = weights_for(b); co = b.copy(); o = list(s["order"])
    for a, e in zip(o, o[1:]): co += KEEP[e] * (s[e] - s[a])
    c = Clay(co, s["tris"]); q, ax, sd, bk = frame(); r = (co - q) / MM; c.smooth(np.exp(-(((r @ ax - 25) / 17) ** 2 + ((r @ sd - 26) / 13) ** 2) ** 2), 70, .6)          # the narrowed wrist left a pit beside the root of the thumb
    c.recalc(); at = along(co); c.smooth(np.clip(c.n @ bk * 1.4, 0, 1) * ss((at + .02) / .03) * ss((.092 - at) / .03) * .8, 45, .6); c.recalc(); fatten(c, W); pads(c, W); return c.co, s["tris"], s["idx"], b
REACH = .033
def own_palm(W, x, S="Left"):
    """the edge of the palm belongs to the hand, not to the little finger (the Drifter's own_palm, see there); x: rest points of the left hand"""
    h, m, e = (np.array(q) for q in (joints.L["Hand"], *joints.L["Pinky"][:2])); f = ss(1 + (x - m) @ unit(unit(e - m) + unit(m - h)) * joints.SCALE / REACH); W = W.copy(); i, k = IX[S + "HandPinky1"], IX[S + "Hand"]; off = W[:, i] * (1 - f); W[:, i] -= off; W[:, k] += off; return W
_h = {}
def rest():
    if not _h: d = np.load(HERE + "/cache/hand_hi.npz"); _h.update(co=d["co"], t=d["tris"], idx=d["idx"], W=own_palm(weights_for(np.load(HERE + "/cache/base_L3.npz")["co"][d["idx"]].astype(float)), d["co"]))
    return _h
def posed(P, side=1):
    """points and faces of one hand on a pose (tailor.pose, stance.pose): side 1 his left, -1 his right"""
    h = rest(); W = h["W"]
    if side < 0: W = W[:, [IX[n.replace("Left", "@").replace("Right", "Left").replace("@", "Right")] for n in NAMES]]
    return P.skin(h["co"] * (side, 1, 1), W), h["t"] if side > 0 else h["t"][:, [0, 2, 1]]
# relaxed fingers: how far each joint is bent in all (degrees, the bend of the rest pose counted in), and how far the finger lies out of the palm's direction, + towards the thumb
CURL = dict(Index=(20, 30, 16, 5), Middle=(25, 33, 18, 0), Ring=(29, 35, 19, -5), Pinky=(32, 35, 19, -10)); THUMB = dict(close=8, bend=(8, 16)); DROP = 8          # DROP: the whole hand sinks at the wrist, towards the little finger, instead of pointing forward
def axis_angle(R): a = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))); v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); return tuple(unit(v).round(4).tolist()), round(float(a), 2)
def hand_turns():
    """{bone: (axis, degrees)} for both hands in the format of stance.py. Fingers lie side by side and bend about their own hinges, more towards the little finger; the thumb hangs in front of the index finger's side and faces it with its pad"""
    b, ax, sd, bk = frame(); L = {k: [np.array(p, float) for p in v] for k, v in joints.L.items() if k in FINGERS + ("Thumb",)}; o = {}; ang = lambda a, b, n: np.degrees(np.arctan2(np.cross(a, b) @ n, a @ b))
    for f in FINGERS:
        q = L[f]; d = [unit(q[k + 1] - q[k]) for k in range(3)]; flat = lambda v: unit(v - (v @ bk) * bk); hinge = lambda v: unit(np.cross(v, -bk)); a1, a2, a3, out = CURL[f]; to = np.cos(np.radians(out)) * ax + np.sin(np.radians(out)) * sd
        h = hinge(flat(d[0])); up = np.degrees(np.arcsin(-d[0] @ bk)); R = [rot(hinge(to), a1 - up) @ rot(bk, ang(flat(d[0]), to, bk)), rot(h, a2 - ang(d[0], d[1], h)), rot(h, a3 - ang(d[1], d[2], h))]
        for k in range(3): o["LeftHand%s%d" % (f, k + 1)] = axis_angle(R[k])
    q = L["Thumb"]; d = [unit(q[k + 1] - q[k]) for k in range(3)]; h = unit(np.cross(NAIL, d[1])); R = [rot(bk, THUMB["close"] * np.sign(np.cross(d[0], ax) @ bk)), rot(h, THUMB["bend"][0]), rot(h, THUMB["bend"][1])]
    for k in range(3): o["LeftHandThumb%d" % (k + 1)] = axis_angle(R[k])
    o["LeftHand"] = axis_angle(rot(bk, DROP * np.sign(np.cross(sd, ax) @ bk)))
    return dict(o, **{k.replace("Left", "Right"): ((a[0], -a[1], -a[2]), g) for k, (a, g) in o.items()})
def relaxed():
    """stance.pose() with these fingers"""
    import tailor as T, stance; return T.pose(**{k: T.rot(a, d) for k, (a, d) in dict(stance.turns(fingers=False), **hand_turns()).items()})
def check(x, t, x0=None):
    """edges that run through a face, and faces turned over against the bare body's (x0)"""
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); d = x[e[:, 1]] - x[e[:, 0]]; l = np.linalg.norm(d, axis=1); i, b, s = kit.BVH(x, t).rays(x[e[:, 0]], d / l[:, None], 0, 1.); hit = (i >= 0) & (s > l * .02) & (s < l * .98) & ~(t[i] == e[:, :1]).any(1) & ~(t[i] == e[:, 1:]).any(1); fn = lambda y: unit(np.cross(y[t[:, 1]] - y[t[:, 0]], y[t[:, 2]] - y[t[:, 0]]))
    return x[e[hit, 0]], np.nonzero((fn(x) * fn(x0)).sum(1) < .1)[0] if x0 is not None else []
def girth(co, p, a, r=.03):
    """round a finger or the wrist, millimetres on the finished man; p: a point on the axis, a: its direction"""
    from scipy.spatial import ConvexHull
    a = unit(a); d = co - p; m = (np.abs(d @ a) < .0012) & (np.linalg.norm(d, axis=1) < r); u = unit(np.cross(a, (.3, .5, .8))); q = np.c_[d[m] @ u, d[m] @ np.cross(a, u)]; h = q[ConvexHull(q).vertices]; return np.linalg.norm(h - np.roll(h, 1, 0), axis=1).sum() / MM
if __name__ == "__main__":
    co, t, idx, b = sculpt(); t = t[co[t][:, :, 2].min(1) > .5]; u, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3).astype(np.int32); co, idx, b = co[u], idx[u], b[u]          # his piece had some toes in it
    np.savez(HERE + "/cache/hand_hi.npz", co=co, tris=t, idx=idx); h, f = check(co, t, b); print("hand", len(co), "points;", len(h), "edges cut the skin,", len(f), "faces turned over"); L = {k: [np.array(p) for p in v] for k, v in joints.L.items() if k in FINGERS + ("Thumb",)}; his = np.load(HIS)["co"] + (joints.WIDE, 0, 0)
    for q in (h, co[t[f]].mean(1) if len(f) else h[:0]):
        if len(q): print("   at", q.mean(0).round(4), "spread", q.std(0).round(4))
    for k, q in L.items(): print("  %-7s girth %.0f, %.0f mm (the Drifter's %.0f, %.0f)" % (k, *[girth(x, (q[j] + q[j + 1]) / 2, q[j + 1] - q[j], .018) for x in (co, his) for j in (0, 1)]))
    w = np.array(joints.L["Hand"]); print("  wrist %.0f (%.0f), a hand above it %.0f mm" % (girth(co, w, w - np.array(joints.L["ForeArm"]), .05), girth(his, w, w - np.array(joints.L["ForeArm"]), .05), girth(co, w + unit(np.array(joints.L["ForeArm"]) - w) * .08, w - np.array(joints.L["ForeArm"]), .06)))
    P = relaxed(); x, tt = posed(P); h, _ = check(x, tt); print("  standing:", len(h), "edges cut the skin", *([h.mean(0).round(3), h.std(0).round(3)] if len(h) else []))
