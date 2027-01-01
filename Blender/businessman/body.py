"""The businessman's posed body: relaxed A-pose, limbs at the game rig's length. soft.py has to have run before."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import joints, kit
from posing import Pose, rot
BASE = os.environ.get("SUIT_BASE", HERE + "/cache")          # another folder for trying out a changed body
BONES = joints.bones(); NAMES = [b[0].replace("mixamorig:", "") for b in BONES]; IX = {n: i for i, n in enumerate(NAMES)}
def tris_of(d):
    st, lp = d["start"], d["loops"]; tot = d["total"]; q = tot == 4
    a = st[q]; t = [np.stack([lp[a], lp[a + 1], lp[a + 2]], 1), np.stack([lp[a], lp[a + 2], lp[a + 3]], 1)]
    for f in np.nonzero(~q)[0]:
        v = lp[st[f]:st[f] + tot[f]]; t.append(np.stack([np.full(len(v) - 2, v[0]), v[1:-1], v[2:]], 1))
    return np.concatenate(t).astype(np.int32)

def a_pose():
    y = (0, 1, 0); s, a = joints.SHOULDER, joints.ARM
    return Pose(BONES, turns=dict(LeftShoulder=rot(y, -s), RightShoulder=rot(y, s), LeftArm=rot(y, -a), RightArm=rot(y, a)), stretch=joints.STRETCH, scale=joints.SCALE, lift=joints.LIFT)

def weights_for(co, lvl0=None):
    """Skin weights at any points, taken from the nearest spot on the bare body (unit-scale rest space)."""
    d = np.load(BASE + "/base_L0.npz"); p0 = np.load(BASE + "/base_L3.npz")["co"][:len(d["co"])].astype(float); t = tris_of(d); W = np.load(HERE + "/cache/base_weights.npz")["W"].astype(float)
    ti, b, _ = kit.BVH(p0, t).closest(co); w = np.einsum("nk,nkb->nb", b, W[t[ti]]); return w / w.sum(1, keepdims=True)

def lean(co, n, W): return co          # soft.py has shaped the base levels already; tailor.py asks for it
if __name__ == "__main__":
    P = a_pose()
    for lv in (0, 1, 2):
        d = np.load(BASE + "/base_L%d.npz" % lv); co = (np.load(BASE + "/base_L3.npz")["co"][:len(d["co"])] if lv == 0 else d["co"]).astype(float)
        t = tris_of(d); W = weights_for(co); x = P.skin(co, W); np.savez(BASE + "/body_L%d.npz" % lv, co=x, tris=t, loops=d["loops"], start=d["start"], total=d["total"], W=W); print("L%d" % lv, len(x), "z", x[:, 2].min().round(3), x[:, 2].max().round(3))
        if lv == 1: np.savez(BASE + "/rest_L1.npz", co=co, tris=t, W=W)
    np.savez(BASE + "/pose.npz", names=np.array(P.names), heads=np.array([P.heads[n] for n in P.names]), tails=np.array([P.tails[n] for n in P.names]), A=P.A, t=P.t)
    h = P.heads; g = lambda a, b: np.linalg.norm(h["mixamorig:" + a] - h["mixamorig:" + b]).round(3)
    print("upper arm", g("LeftArm", "LeftForeArm"), "(game .289) forearm", g("LeftForeArm", "LeftHand"), "(.268) thigh", g("LeftUpLeg", "LeftLeg"), "(.462) shin", g("LeftLeg", "LeftFoot"), "(.428)")
