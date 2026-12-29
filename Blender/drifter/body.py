"""The drifter's posed body: relaxed A-pose, leaner than the base, arms at the game rig's length."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import joints, kit
from posing import Pose, rot

BONES = joints.bones(); NAMES = [b[0].replace("mixamorig:", "") for b in BONES]; IX = {n: i for i, n in enumerate(NAMES)}

def tris_of(d):
    st, lp = d["start"], d["loops"]; tot = d["total"]; q = tot == 4
    a = st[q]; t = [np.stack([lp[a], lp[a + 1], lp[a + 2]], 1), np.stack([lp[a], lp[a + 2], lp[a + 3]], 1)]
    for f in np.nonzero(~q)[0]:
        v = lp[st[f]:st[f] + tot[f]]; t.append(np.stack([np.full(len(v) - 2, v[0]), v[1:-1], v[2:]], 1))
    return np.concatenate(t).astype(np.int32)

def a_pose():
    y = (0, 1, 0)
    return Pose(BONES, turns=dict(LeftShoulder=rot(y, -2), RightShoulder=rot(y, 2), LeftArm=rot(y, -12), RightArm=rot(y, 12)),
                stretch=dict(LeftArm=1.035, RightArm=1.035, LeftForeArm=1.06, RightForeArm=1.06, LeftLeg=1.03, RightLeg=1.03), scale=joints.SCALE, lift=joints.LIFT)

def weights_for(co, lvl0=None):
    """Skin weights at any points, taken from the nearest spot on the bare body (unit-scale rest space)."""
    d = np.load(HERE + "/cache/base_L0.npz"); p0 = np.load(HERE + "/cache/base_L3.npz")["co"][:len(d["co"])].astype(float); t = tris_of(d); W = np.load(HERE + "/cache/base_weights.npz")["W"].astype(float)
    ti, b, _ = kit.BVH(p0, t).closest(co); w = np.einsum("nk,nkb->nb", b, W[t[ti]]); return w / w.sum(1, keepdims=True)

def lean(co, n, W):
    """Take muscle off the torso and limbs; leaves head, hands and feet alone. Amounts in unit-scale metres."""
    amt = dict(Hips=.003, Spine=.0015, Spine1=.004, Spine2=.0075, LeftShoulder=.008, RightShoulder=.008, LeftArm=.0065, RightArm=.0065, LeftForeArm=.0035, RightForeArm=.0035, LeftUpLeg=.006, RightUpLeg=.006, LeftLeg=.0035, RightLeg=.0035)
    a = np.zeros(len(NAMES)); 
    for k, v in amt.items(): a[IX[k]] = v
    s = W @ a
    neck = np.clip((co[:, 2] - 1.36) / 0.05, 0, 1); s *= 1 - neck
    return co - n * s[:, None]

if __name__ == "__main__":
    P = a_pose()
    for lv in (0, 1, 2):
        d = np.load(HERE + "/cache/base_L%d.npz" % lv); co = d["co"].astype(float)
        if lv == 0: co = np.load(HERE + "/cache/base_L3.npz")["co"][:len(co)].astype(float)
        t = tris_of(d); n = kit.vertex_normals(co, t); W = weights_for(co); c = lean(co, n, W)
        for _ in range(2 + 2 * lv):      # keep the thinned surface smooth
            pass
        x = P.skin(c, W); np.savez(HERE + "/cache/body_L%d.npz" % lv, co=x, tris=t, loops=d["loops"], start=d["start"], total=d["total"], W=W)
        print("L%d" % lv, len(x), "z", x[:, 2].min().round(3), x[:, 2].max().round(3))
    np.savez(HERE + "/cache/pose.npz", names=np.array(P.names), heads=np.array([P.heads[n] for n in P.names]), tails=np.array([P.tails[n] for n in P.names]), A=P.A, t=P.t)
    for n in ("LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "Neck", "Head"): print(n, P.heads["mixamorig:" + n].round(3))
    h = P.heads; g = lambda a, b: np.linalg.norm(h["mixamorig:" + a] - h["mixamorig:" + b]).round(3)
    print("upper arm", g("LeftArm", "LeftForeArm"), "(game .289) forearm", g("LeftForeArm", "LeftHand"), "(.268) thigh", g("LeftUpLeg", "LeftLeg"), "(.462) shin", g("LeftLeg", "LeftFoot"), "(.428)")
