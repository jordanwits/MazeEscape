"""How he stands in the approval pictures. turns() goes into tailor.pose() or Wear.to(); every part is delivered in the A-pose (draping) and in this one"""
import numpy as np
import joints
from posing import rot
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); FINGERS = ("Index", "Middle", "Ring", "Pinky"); NAIL = np.array([.35, -.55, .55])          # which way the thumb's nail looks in the rest pose
# relaxed fingers (worked out on the trucker's hands): how far each joint is bent in all, degrees, and how far the finger lies out of the palm's direction, + towards the thumb; DROP: the hand sinks at the wrist towards the little finger
CURL = dict(Index=(20, 30, 16, 5), Middle=(25, 33, 18, 0), Ring=(29, 35, 19, -5), Pinky=(32, 35, 19, -10)); THUMB = dict(close=8, bend=(8, 16)); DROP = 8
def axis_angle(R): a = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))); v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); return tuple(unit(v).round(4).tolist()), round(float(a), 2)
def frame(L=joints.L):
    """wrist joint, direction towards the middle knuckle, side of the thumb, back of the (left) hand"""
    b, m, i, p = (np.array(q, float) for q in (L["Hand"], L["Middle"][0], L["Index"][0], L["Pinky"][0])); ax = unit(m - b); sd = unit((i - p) - ((i - p) @ ax) * ax); bk = np.cross(ax, sd); return b, ax, sd, bk if bk[0] > 0 else -bk
def curl():
    """{bone: (axis, degrees)}: fingers lie side by side and bend about their own hinges, more towards the little finger; the thumb hangs in front of the index finger and faces it with its pad"""
    b, ax, sd, bk = frame(); L = {k: [np.array(p, float) for p in v] for k, v in joints.L.items() if k in FINGERS + ("Thumb",)}; o = {}; ang = lambda a, b, n: np.degrees(np.arctan2(np.cross(a, b) @ n, a @ b))
    for f in FINGERS:
        q = L[f]; d = [unit(q[k + 1] - q[k]) for k in range(3)]; flat = lambda v: unit(v - (v @ bk) * bk); hinge = lambda v: unit(np.cross(v, -bk)); a1, a2, a3, out = CURL[f]; to = np.cos(np.radians(out)) * ax + np.sin(np.radians(out)) * sd
        h = hinge(flat(d[0])); up = np.degrees(np.arcsin(-d[0] @ bk)); R = [rot(hinge(to), a1 - up) @ rot(bk, ang(flat(d[0]), to, bk)), rot(h, a2 - ang(d[0], d[1], h)), rot(h, a3 - ang(d[1], d[2], h))]
        for k in range(3): o["LeftHand%s%d" % (f, k + 1)] = axis_angle(R[k])
    q = L["Thumb"]; d = [unit(q[k + 1] - q[k]) for k in range(3)]; h = unit(np.cross(NAIL, d[1])); R = [rot(bk, THUMB["close"] * np.sign(np.cross(d[0], ax) @ bk)), rot(h, THUMB["bend"][0]), rot(h, THUMB["bend"][1])]
    for k in range(3): o["LeftHandThumb%d" % (k + 1)] = axis_angle(R[k])
    o["LeftHand"] = axis_angle(rot(bk, DROP * np.sign(np.cross(sd, ax) @ bk)))
    return dict(o, **{k.replace("Left", "Right"): ((a[0], -a[1], -a[2]), g) for k, (a, g) in o.items()})
# weight on his right leg, arms hanging, shoulders a little forward, head pushed forward like a man who has looked at a screen for twenty years
BODY = dict(LeftArm=(Y, 25), RightArm=(Y, -24), LeftForeArm=((-.80, .52, -.30), 15), RightForeArm=((-.80, -.52, .30), 19), Spine=(X, -1), Spine2=(X, 2), Neck=(X, 2.5), Head=((.35, 0, -.94), 5), LeftUpLeg=((-.8, .35, .2), 7), LeftLeg=(X, 8), LeftFoot=(X, -3))
def turns(fingers=True): return dict(BODY, **(curl() if fingers else {}))
def pose():
    import tailor as T; return T.pose(**{k: T.rot(a, d) for k, (a, d) in turns().items()})
if __name__ == "__main__":
    import tailor as T, os; m = T.Mannequin(level=1, boots=0); P = pose(); x = m.at(P); np.savez(T.HERE + "/cache/stand_L1.npz", co=x, tris=m.t); h = P.heads; print({k: h["mixamorig:" + k].round(3).tolist() for k in ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head")}, "feet at", x[x[:, 0] > 0][:, 2].min().round(3), x[x[:, 0] < 0][:, 2].min().round(3))
