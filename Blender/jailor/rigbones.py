"""All bones of the game rig in BIND world space (metres, he faces -y): the 52 body bones first and unchanged, then what makes him heavy:
twist bones for the big bare arms, hanging chains for robe, loincloth, strands, hood tip, broken chain ends and the chest ring, and the carry point.

BONES  list of dict(name, parent, head, tail)        CHAINS  dict(chain name -> [bone names])
Robe and loincloth are keyed in the clips from a cloth simulation (robesim.py); the other chains hang free. JailorClothMotion.cs swings all of them in the game."""
import os
import numpy as np
import body, motion, kit
HERE = body.HERE.replace("\\", "/"); C_ = HERE + "/cache/"; P_ = "mixamorig:"; IX = body.IX; BH, BT = motion.BH, motion.BT
unit = lambda v: np.asarray(v, float) / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

ROBE = [("%02d" % i, a if a <= 180 else a - 360) for i, a in enumerate(np.linspace(36, 324, 13))]          # columns round the hips from his left front round the back to his right front: degrees, 0 = straight ahead, + = his left
ROBE_Z = (1.60, 1.38, 1.15, .92, .69, .46); LOIN = [("L", .14), ("C", 0.), ("R", -.14)]; LOIN_Z = (1.52, 1.31, 1.10, .90); AXIS = np.array([0., .02])

def around(ang, z, P=None):
    """how far from the hips' axis the cloth hangs in a direction at a height: the robe itself when it exists, else the body's hull"""
    d = np.array([np.sin(np.radians(ang)), -np.cos(np.radians(ang))]); x = P[np.abs(P[:, 2] - z) < .05][:, :2] - AXIS; a = np.degrees(np.arctan2(x @ np.array([-d[1], d[0]]), x @ d)); m = (np.abs(a) < 14) & (x @ d > 0)
    return float(np.median((x @ d)[m])) if m.sum() > 6 else None

def build():
    B = []; CH = {}
    for i, n in enumerate(motion.NAMES): B.append(dict(name=P_ + n, parent=P_ + motion.NAMES[motion.PAR[i]] if motion.PAR[i] >= 0 else None, head=BH[i], tail=BT[i]))
    add = lambda n, p, h, t: B.append(dict(name=n, parent=p, head=np.asarray(h, float), tail=np.asarray(t, float)))
    for s in ("Left", "Right"):
        a, f, h = BH[IX[s + "Arm"]], BH[IX[s + "ForeArm"]], BH[IX[s + "Hand"]]; add(s + "ArmTwist", P_ + s + "Shoulder", a, a + (f - a) * .45); add(s + "ForeArmTwist", P_ + s + "ForeArm", f + (h - f) * .5, h)
    def chain(name, parent, pts, tag=None):
        q = parent; CH[name] = []
        for k in range(len(pts) - 1): n = "%s_%d" % (name, k + 1); add(n, q, pts[k], pts[k + 1]); CH[name].append(n); q = n
        add(name + "_end", q, pts[-1], pts[-1] + (pts[-1] - pts[-2]) * .2)          # marks the tip for the game: Unity keeps no bone lengths
    # robe: sampled from the draped cloth if it is there
    f = C_ + "cloth_robe.npz"; X = np.load(f)["co"].astype(float) if os.path.exists(f) else None; g, W = np.load(C_ + "rig_flesh.npz")["co"].astype(float)[::7], None
    for n, a in ROBE:
        d = np.array([np.sin(np.radians(a)), -np.cos(np.radians(a))]); r = [None if X is None else around(a, z, X) for z in ROBE_Z]; o = [around(a, z, g) for z in ROBE_Z]; last = None
        for k in range(len(r)):
            if r[k] is None: r[k] = last if last is not None else (o[k] or .28) + .05
            last = r[k]
        r = np.array(r); r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4; chain("Robe" + n, P_ + "Hips", [np.r_[AXIS + d * r[k], z] for k, z in enumerate(ROBE_Z)])
    f = C_ + "cloth_loin.npz"; X = np.load(f)["co"].astype(float) if os.path.exists(f) else None
    for n, x in LOIN:
        P = X if X is not None else g; y = []
        for z in LOIN_Z: m = (np.abs(P[:, 2] - z) < .04) & (np.abs(P[:, 0] - x) < .05) & (P[:, 1] < 0); y.append(np.percentile(P[m, 1], 20) if m.sum() > 4 else (y[-1] if y else -.30))
        chain("Loin" + n, P_ + "Hips", [np.array([x, y_, z]) for y_, z in zip(y, LOIN_Z)])
    hd = lambda p: np.asarray(p, float) @ body.bind().A[IX["Head"]].T + body.bind().t[IX["Head"]]
    import design as Dg
    for n, a in (("L", 34), ("C", 0), ("R", -34)): p = hd(Dg.cage(np.radians(a), Dg.CAGE_BANDS[2] - .012)); chain("Strand" + n, P_ + "Head", [p, p + (0, .008, -.20), p + (0, .012, -.42)])
    f = C_ + "cloth_hood.npz"; tip = None
    if os.path.exists(f): x = np.load(f)["co"].astype(float); m = x[:, 1] > BH[IX["Head"]][1] - .15; q = x[m]; up = q[np.argsort(-(q[:, 2] + .6 * q[:, 1]))[:30]].mean(0); tip = up
    tip = np.array([0., .22, 2.93]) if tip is None else tip; b = BH[IX["Head"]] * .35 + tip * .65; chain("HoodTip", P_ + "Head", [b * .55 + (BH[IX["Head"]] * .5 + tip * .5) * .45, (b + tip) / 2, tip])
    f, h = BH[IX["RightForeArm"]], BH[IX["RightHand"]]; p = f + (h - f) * .90; chain("ChainWrist", P_ + "RightForeArm", [p + (-.05, 0, -.03), p + (-.05, 0, -.20)])
    f, h = BH[IX["LeftLeg"]], BH[IX["LeftFoot"]]; p = f + (h - f) * .88; chain("ChainAnkle", P_ + "LeftLeg", [p + (.07, 0, 0), p + (.07, 0, -.15)])
    p = np.array([.20, -.40, 2.02]); chain("ChainRing", P_ + "Spine2", [p, p + (0, -.01, -.14)])
    # where the prisoner hangs: the middle of the closed right fist
    g_ = motion.IX["RightHand"]; x = BH[g_] + motion.BD[g_] @ (motion.GRIP - motion.TH[g_]); add("CarryAttach", P_ + "RightHand", x, x + (0, 0, .08))
    return B, CH

BONES, CHAINS = build(); NAMES = [b["name"] for b in BONES]; NX = {n: i for i, n in enumerate(NAMES)}; NB = len(NAMES); PARENT = np.array([NX[b["parent"]] if b["parent"] else -1 for b in BONES]); HEADS = np.array([b["head"] for b in BONES]); TAILS = np.array([b["tail"] for b in BONES])

def twist_part(R, axis):
    """angle in radians a rotation turns about an axis (swing removed)"""
    w = np.trace(R, axis1=-2, axis2=-1); s = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1); q0 = np.sqrt(np.maximum(1 + w, 1e-9)) / 2; v = s / (4 * q0[..., None]); return 2 * np.arctan2(v @ axis, q0)
def about(axis, a):
    a = np.asarray(a, float); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]); return np.eye(3) + np.sin(a)[..., None, None] * K + (1 - np.cos(a))[..., None, None] * (K @ K)

def world(m, hang=None):
    """turns from the bind pose and head positions of every bone in every frame: M (F,B,3,3), H (F,B,3). hang(M, H, m) fills in the hanging chains; without it they ride stiffly on their parents"""
    Mb = m.D @ motion.BD.transpose(0, 2, 1); F = m.F; M = np.zeros((F, NB, 3, 3)); H = np.zeros((F, NB, 3)); M[:, :52] = Mb; H[:, :52] = m.heads()
    for i in range(52, NB): p = PARENT[i]; M[:, i] = M[:, p]; H[:, i] = H[:, p] + np.einsum("fij,j->fi", M[:, p], HEADS[i] - HEADS[p])
    for s in ("Left", "Right"):
        ax = unit(BH[IX[s + "ForeArm"]] - BH[IX[s + "Arm"]]); p, b = NX[P_ + s + "Shoulder"], NX[P_ + s + "Arm"]; L = np.einsum("fji,fjk->fik", M[:, p], M[:, b]); a = twist_part(L, ax); M[:, NX[s + "ArmTwist"]] = M[:, b] @ about(ax, -.75 * a)
        ax = unit(BH[IX[s + "Hand"]] - BH[IX[s + "ForeArm"]]); p, b = NX[P_ + s + "ForeArm"], NX[P_ + s + "Hand"]; L = np.einsum("fji,fjk->fik", M[:, p], M[:, b]); a = twist_part(L, ax); M[:, NX[s + "ForeArmTwist"]] = M[:, p] @ about(ax, .65 * a)
    if hang is not None: hang(M, H, m)
    return M, H

def skin(x, W, M, H, f):
    """points (BIND space) with weights over all bones, in frame f"""
    t = H[f] - np.einsum("bij,bj->bi", M[f], HEADS); return np.einsum("vb,bij,vj->vi", W, M[f], x, optimize=True) + W @ t

if __name__ == "__main__":
    print(NB, "bones", {k: len(v) for k, v in CHAINS.items()})
    for k, v in CHAINS.items(): print("  %-11s %s" % (k, " ".join("(%.2f %.2f %.2f)" % tuple(HEADS[NX[n]]) for n in v)), "-> (%.2f %.2f %.2f)" % tuple(TAILS[NX[v[-1]]]))
