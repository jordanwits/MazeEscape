"""The Jailor's body: proportions, poses and weights. Everything is sculpted in unit-scale rest space
(1.684 m, the CC0 base body as it comes) and reaches the 2.8 m brute only through JPose.

poses: bind()  = the pose he is modelled, draped and bound in: relaxed A-pose with half of his hunch
       t_pose() = arms level, spine straight: what the motion capture is measured from
       stand()  = about how he stands in the idle, for judging shapes"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import joints, kit
from posing import Pose, rot

BONES = joints.bones(); NAMES = [b[0].replace("mixamorig:", "") for b in BONES]; IX = {n: i for i, n in enumerate(NAMES)}
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)

STRETCH = dict(Spine=1.04, Spine1=1.05, Spine2=1.10, Neck=.80, Head=.97)
GIRTH = dict(Hips=1.17, Spine=1.26, Spine1=1.33, Spine2=1.36, Neck=1.50, Head=.97)
for s_ in ("Left", "Right"):
    STRETCH.update({s_ + "Shoulder": 1.42, s_ + "Arm": 1.09, s_ + "ForeArm": 1.13, s_ + "UpLeg": .95, s_ + "Leg": .95})
    GIRTH.update({s_ + "Shoulder": 1.38, s_ + "Arm": 1.36, s_ + "ForeArm": 1.36, s_ + "UpLeg": 1.21, s_ + "Leg": 1.24})
    for n_ in NAMES:
        if n_.startswith(s_ + "Hand"): STRETCH[n_] = GIRTH[n_] = 1.32
    for n_ in ("Foot", "ToeBase"): STRETCH[s_ + n_] = GIRTH[s_ + n_] = 1.24

class JPose(Pose):
    """Pose plus girth: how much thicker a bone's flesh gets across the bone (the original only stretches along it)."""
    def __init__(s, turns=None, scale=joints.SCALE, lift=joints.LIFT, bones=None):
        turns = turns or {}; bones = bones or BONES; s.names = [b[0] for b in bones]; m = len(bones); s.A = np.zeros((m, 3, 3)); s.t = np.zeros((m, 3)); s.R = np.zeros((m, 3, 3)); Q = {}; s.heads = {}; s.tails = {}
        for i, (n, p, h, tl) in enumerate(bones):
            h = np.array(h, float); tl = np.array(tl, float); k = n.replace("mixamorig:", "")
            Q[n] = (Q[p] if p else np.eye(3)) @ turns.get(k, np.eye(3)); head = s.apply1(s.names.index(p), h) if p else h
            a = tl - h; a /= np.linalg.norm(a); g = GIRTH.get(k, 1.0); S = g * np.eye(3) + (STRETCH.get(k, 1.0) - g) * np.outer(a, a)
            s.A[i] = Q[n] @ S; s.R[i] = Q[n]; s.t[i] = head - s.A[i] @ h
        s.A *= scale; s.t = s.t * scale + np.array([0, 0, lift])
        for i, (n, p, h, tl) in enumerate(bones): s.heads[n] = s.apply1(i, np.array(h, float)); s.tails[n] = s.apply1(i, np.array(tl, float))

def both(bone, axis, deg):
    """the same turn on both sides: given for the left, mirrored for the right"""
    a = np.array(axis, float); return {"Left" + bone: rot(a, deg), "Right" + bone: rot(a * np.array((1, -1, -1)), deg)}

def _down(P):
    """stand on the floor: the soles' lowest joint-relative point is z = 0 (checked against the mesh in ground())"""
    return P

def bind(**more):
    T = dict(Spine=rot(X, 5), Spine1=rot(X, 10), Spine2=rot(X, 11), Neck=rot(X, 6), Head=rot(X, -20)); T.update(both("Arm", Y, -9)); T.update(more); return JPose(T, lift=LIFT)

def stand(**more):
    T = dict(Spine=rot(X, 9), Spine1=rot(X, 17), Spine2=rot(X, 19), Neck=rot(X, 14), Head=rot(X, -42)); T.update(both("Arm", Y, 12)); T.update(both("ForeArm", X, -18))
    T.update(both("UpLeg", X, -11)); T.update(both("Leg", X, 20)); T.update(both("Foot", X, -9)); T.update(more); return JPose(T, lift=LIFT - .035)

def t_pose():
    y = np.array(Y); d = lambda a, b: np.array(joints.L[b] if b in joints.L else 0) - np.array(joints.L[a])
    # level the arm chain: the turn that carries each segment's rest direction onto +X, elbow and wrist straightened
    def onto(u, v):
        u = u / np.linalg.norm(u); v = v / np.linalg.norm(v); c = np.cross(u, v); s = np.linalg.norm(c); return rot(c, np.degrees(np.arctan2(s, u @ v))) if s > 1e-9 else np.eye(3)
    ex = np.array((1., 0, 0)); a = onto(d("Arm", "ForeArm"), ex); f = onto(d("ForeArm", "Hand"), ex); h = onto(np.array(joints.L["HandEnd"]) - np.array(joints.L["Hand"]), ex)
    T = {"LeftArm": a, "LeftForeArm": a.T @ f, "LeftHand": f.T @ h}; M = np.diag((-1., 1, 1))
    for k in list(T): T[k.replace("Left", "Right")] = M @ T[k] @ M
    return JPose(T, lift=LIFT)

LIFT = -0.0206

def tris_of(d):
    st, lp = d["start"], d["loops"]; tot = d["total"]; q = tot == 4
    a = st[q]; t = [np.stack([lp[a], lp[a + 1], lp[a + 2]], 1), np.stack([lp[a], lp[a + 2], lp[a + 3]], 1)]
    for f in np.nonzero(~q)[0]:
        v = lp[st[f]:st[f] + tot[f]]; t.append(np.stack([np.full(len(v) - 2, v[0]), v[1:-1], v[2:]], 1))
    return np.concatenate(t).astype(np.int32)

def _ss(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def weights_for(co):
    """Skin weights (n,52) at any points of the unit-scale rest body, from the nearest spot on it. The heat weights
    leak neck into the jaw and lips; the face has to be rigid on the head or it would move against the iron cage."""
    d = np.load(HERE + "/cache/base_L0.npz"); p0 = np.load(HERE + "/cache/base_L3.npz")["co"][:len(d["co"])].astype(float); t = tris_of(d); W = np.load(HERE + "/cache/base_weights.npz")["W"].astype(float)
    ti, b, _ = kit.BVH(p0, t).closest(co); w = np.einsum("nk,nkb->nb", b, W[t[ti]]); w /= w.sum(1, keepdims=True)
    f = _ss((co[:, 2] - (1.435 + .055 * np.clip((co[:, 1] + .05) / .08, 0, 1))) / .03) * (np.abs(co[:, 0]) < .12) * (co[:, 2] > 1.40)
    H = np.zeros(len(NAMES)); H[IX["Head"]] = 1; return w + (H - w) * f[:, None]

def load(level):
    d = np.load(HERE + "/cache/base_L%d.npz" % level); return d["co"].astype(float), tris_of(d)

def fine_of(level):
    """which point of the finest body every point of a coarser one is (their order differs, except for level 0)"""
    f = HERE + "/cache/fine_of_%d.npy" % level
    if not os.path.exists(f):
        from scipy.spatial import cKDTree
        a, b = (np.load(HERE + "/cache/base_L%d.npz" % k)["co"] for k in (level, 3)); d, i = cKDTree(b).query(a); assert d.max() < 1e-6; np.save(f, i)
    return np.load(f)

def ground():
    """soles on z = 0 in bind and T (straight legs, so one number serves both)"""
    global LIFT
    co, t = load(1); W = weights_for(co); z = {}
    for n, f in (("bind", bind), ("stand", stand), ("t", t_pose)): z[n] = f().skin(co, W)[:, 2]
    return {k: (v.min().round(4), v.max().round(4)) for k, v in z.items()}

if __name__ == "__main__":
    print(ground())
