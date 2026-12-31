"""How she stands in the approval pictures: weight on her right leg, arms hanging, tired shoulders. turns() goes into tailor.pose() or Wear.to(); every part is delivered in the A-pose (draping) and in this one"""
import numpy as np
import joints
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
def curl():
    """relaxed fingers: each bends about its own hinge, more towards the little finger"""
    out = {}; u = lambda v: v / np.linalg.norm(v); L = joints.L; n = u(np.cross(np.array(L["Index"][0]) - L["Hand"], np.array(L["Pinky"][0]) - L["Hand"])); n = n if n[0] > 0 else -n          # back of the left hand
    for f, a, sp in (("Index", (14, 20, 12), 2), ("Middle", (20, 25, 15), 4), ("Ring", (24, 28, 17), -4), ("Pinky", (27, 30, 18), -12), ("Thumb", (4, 10, 12), 0)):
        q = [np.array(p) for p in L[f]]; h = u(np.cross(n, q[1] - q[0])) if f != "Thumb" else u(np.array([-.35, .25, -.9]))
        for k in (0, 1, 2): out["LeftHand%s%d" % (f, k + 1)] = (tuple(h), a[k]); out["RightHand%s%d" % (f, k + 1)] = (tuple(h * (1, -1, -1)), a[k])
    return out
BODY = dict(LeftArm=(Y, 30), RightArm=(Y, -29), LeftForeArm=((-.80, .52, -.30), 15), RightForeArm=((-.80, -.52, .30), 19), LeftShoulder=(Y, 2), RightShoulder=(Y, -2), Spine=(X, 1.5), Spine2=(X, 3), Neck=(X, 2), Head=((.35, 0, -.94), 5), LeftUpLeg=((-.8, .35, .2), 7), LeftLeg=(X, 8), LeftFoot=(X, -3))
import os
if os.environ.get("NURSE_STANCE", "2") == "2": BODY.update(Spine=(X, -1.5), Spine2=(X, -1.0), Neck=(X, -3), Head=((.77, 0, -.64), 7.5), LeftShoulder=(Y, 0), RightShoulder=(Y, 0), LeftArm=(Y, 26), RightArm=(Y, -25.5))          # upright, chest open
def turns(fingers=True): return dict(BODY, **(curl() if fingers else {}))
def pose():
    import tailor as T; return T.pose(**{k: T.rot(a, d) for k, (a, d) in turns().items()})
if __name__ == "__main__":
    import tailor as T, os; m = T.Mannequin(level=1, boots=0); P = pose(); x = m.at(P); np.savez(T.HERE + "/cache/stand_L1.npz", co=x, tris=m.t); h = P.heads; print({k: h["mixamorig:" + k].round(3).tolist() for k in ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head")}, "feet at", x[x[:, 0] > 0][:, 2].min().round(3), x[x[:, 0] < 0][:, 2].min().round(3))
