"""All 116 bones of the game rig (RIG.md) in BIND world space (metres, he faces -y): the 52 body bones first and unchanged, then twist bones, jaw and eyes,
mallet and left grip, and the chains of ruffle, pompoms, hair and trouser hems. Every chain is laid on the finished part (cache/ruffle, poms, hair, suit .npz) when this file is imported: a new part moves its bones.

BONES list of dict(name, parent, head, tail)   CHAINS {chain: [bones without _end]}   NAMES (also B), NX {full name: number}, IX the same and also without "mixamorig:", PARENT, HEADS, TAILS, NB = 116
world(m) -> M (F,NB,3,3) turns from BIND, H (F,NB,3) heads of the bones; skin(x, W, M, H, f) -> points of frame f, W (n,NB)
column_weights(ang, out) -> (n,NB): the ruffle's weights, 4 bones a point. They carry the whole collar, neck band and shoulders included: nothing else belongs on it
swap(W52, {parent: chain bone}) -> (n,NB): a rigid thing on cloth (pompom, hem) keeps the cloth's weights, only the share of the chain's parent goes to the chain

The ruffle's columns are keyed in every clip: they follow the neck edge and the shoulders as the collar was made to, and give way to the mallet's handle, the chin and the back of the head (ruff.py)."""
import os, sys
import numpy as np
import body, design, motion, hold, kit
from makeup import JAW
HERE = body.HERE.replace("\\", "/"); C_ = HERE + "/cache/"; P_ = "mixamorig:"; BIX = body.IX; BH, BT, BD = motion.BH, motion.BT, motion.BD
unit = lambda v: np.asarray(v, float) / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def _eye():
    try: import head; return np.array(head.EYE, float)
    except Exception as e: print("rigbones: head.py cannot be read (%r), eye centre taken from Dec 29" % e); return np.array((.029503, -.1198, 1.5735))
EYE = _eye(); CHIN = np.array((0, -.118, 1.4420))          # head space: his left eyeball's centre; the underside of the chin
COLUMNS = 22.5 + 45 * np.arange(8)                         # degrees round the neck, 0 = straight ahead, + = towards his left
POMS_ON = (("PomA", "pom_0", "Spine1"), ("PomB", "pom_1", "Spine"), ("PomC", "pom_2", "Hips"))
wrap = lambda a: (np.asarray(a) + 180) % 360 - 180

def ring(ang, x):
    """ang (RADIANS) as ruffle.npz has it, put right with the points themselves (BIND): where the ring is sewn shut an average of 22 and 382 degrees may stand in the file"""
    ang = np.asarray(ang, float); return np.radians(wrap(np.degrees(ang) + 180. * (np.abs(wrap(np.degrees(ang - np.arctan2(x[:, 0], -(x[:, 1] + .105))))) > 100)))

def lie(d, x=None):
    """where the collar's cloth LIES: angle round the neck (radians, seam put right) and 0 at the neck .. 1 at the edge. By where it was cut from (ang, out) the three layers go through each other as soon as a column turns"""
    return ring(d["ang_lie"], d["co"].astype(float) if x is None else x), d["out_lie"].astype(float)

def columns():
    """neck band, middle and edge of the ruffle in the 8 directions, off the real cloth (8,3,3): the mean of its folds and layers there"""
    d = np.load(C_ + "ruffle.npz"); x = d["co"].astype(float); a, o = lie(d, x); a = np.degrees(a); o_ = []
    for c in COLUMNS:
        near = np.abs(wrap(a - c)) < 14; o_.append([x[near & (o < .06)].mean(0), x[near & (np.abs(o - .5) < .05)].mean(0), x[near & (o > .95)].mean(0)])
    return np.array(o_)

def build():
    B = []; CH = {}
    for i, n in enumerate(motion.NAMES): B.append(dict(name=P_ + n, parent=P_ + motion.NAMES[motion.PAR[i]] if motion.PAR[i] >= 0 else None, head=BH[i], tail=BT[i]))
    add = lambda n, p, h, t: B.append(dict(name=n, parent=p, head=np.asarray(h, float), tail=np.asarray(t, float)))
    for s in ("Left", "Right"): a, f = BH[BIX[s + "Arm"]], BH[BIX[s + "ForeArm"]]; add(s + "ArmTwist", P_ + s + "Shoulder", a, a + (f - a) * .45)
    for s in ("Left", "Right"): f, h = BH[BIX[s + "ForeArm"]], BH[BIX[s + "Hand"]]; add(s + "ForeArmTwist", P_ + s + "ForeArm", f + (h - f) * .5, h)
    P = body.bind(); hs = lambda p: design.head_to(P, np.asarray(p, float)); add("Jaw", P_ + "Head", hs(JAW["point"]), hs(CHIN))
    for n, g in (("EyeL", 1), ("EyeR", -1)): e = EYE * (g, 1, 1); add(n, P_ + "Head", hs(e), hs(e + (0, -.022, 0)))
    z = hold.BIND_R[:, 2]; h = BIX["LeftHand"]; add("Mallet", P_ + "RightHand", hold.BIND_FIST, hold.BIND_FIST + z * (hold.HEAD_Z - hold.UR)); g = hold.BIND_FIST + z * (hold.UL - hold.UR); add("LeftGrip", "Mallet", g, g + BT[h] - BH[h])          # LeftGrip lies like the left hand: in the game its turn is the hand's turn
    def chain(name, parent, pts):
        q = parent; CH[name] = []
        for k in range(len(pts) - 1): n = "%s_%d" % (name, k + 1); add(n, q, pts[k], pts[k + 1]); CH[name].append(n); q = n
        add(name + "_end", q, pts[-1], pts[-1] + (pts[-1] - pts[-2]) * .2)          # marks the tip for the game: Unity keeps no bone lengths
    for i, p in enumerate(columns()): chain("Ruffle%d" % i, P_ + "Spine2", list(p))
    d = np.load(C_ + "poms.npz"); names = d["names"].tolist()
    for n, part, par in POMS_ON:
        x = d["co"][d["part"] == names.index(part)].astype(float); c = (x.min(0) + x.max(0)) / 2; r = (x.max(0) - x.min(0)).mean() / 2; i = BIX[par]; a = BT[i] - BH[i]; k = BH[i] + a * np.clip((c - BH[i]) @ a / (a @ a), -.5, 1.5); o = unit((c - k) * (0, 1, 1)); chain(n, P_ + par, [c - o * r * .85, c + o * r * .1])          # from where it is sewn on to its middle
    d = np.load(C_ + "hair_lo.npz"); tuft = d["tuft"]; pt = d["part"]; x = d["co"].astype(float)
    for n, t in (("HairTop", "T"), ("HairL", "L"), ("HairR", "R")):
        ids = np.nonzero(tuft == t)[0]; ids = ids[np.linalg.norm(d["root"][ids], axis=1) > .5]; q = x[np.isin(pt, ids)]; r = d["root"][ids].mean(0).astype(float); out = unit(q.mean(0) - r) if t != "T" else np.array((0, .12, .99)); far = (q - r) @ out; tip = q[far > np.quantile(far, .93)].mean(0); chain(n, P_ + "Head", [r, r * .45 + tip * .55, tip])
    d = np.load(C_ + "suit.npz"); x = d["co"].astype(float)
    for s, side in (("L", "Left"), ("R", "Right")):
        e = lambda k: x[d["wid"][d["edge|frill_%s|%s" % (s.lower(), k)].ravel()]]; top, bot = e("top"), e("bottom"); c = top.mean(0); az = lambda q: np.degrees(np.arctan2((q - c)[:, 0], -(q - c)[:, 1]))
        for k, a in enumerate((45, 135, 225, 315)): f = lambda q, w: q[np.abs(wrap(az(q) - a)) < w].mean(0); chain("Hem%s%d" % (s, k), P_ + side + "Leg", [f(top, 25), f(bot, 32)])
    return B, CH

BONES, CHAINS = build(); NAMES = [b["name"] for b in BONES]; B = NAMES; NX = {n: i for i, n in enumerate(NAMES)}; IX = {**NX, **BIX}; NB = len(NAMES); PARENT = np.array([NX[b["parent"]] if b["parent"] else -1 for b in BONES]); HEADS = np.array([b["head"] for b in BONES]); TAILS = np.array([b["tail"] for b in BONES])
assert NB == 116 and np.linalg.norm(TAILS - HEADS, axis=1).min() > .002

def column_weights(ang, out, x=None):
    """ang (n,) RADIANS round the neck and out (n,) 0..1 as lie() gives them -> weights over all bones: the two columns beside a point, inner and outer joint. Give x (n,3), the points in BIND, as well: ring() then corrects angles spoiled at the seam"""
    ang = ang if x is None else ring(ang, x)
    k = (np.degrees(np.asarray(ang, float)) - 22.5) / 45 % 8; i = np.floor(k).astype(int) % 8; w = k - np.floor(k); w = w * w * (3 - 2 * w); s = np.clip((np.asarray(out, float) - .32) / .36, 0, 1); s = s * s * (3 - 2 * s); W = np.zeros((len(k), NB)); r = np.arange(len(k))
    for j, u in ((i, 1 - w), ((i + 1) % 8, w)):
        for q, v in ((1, 1 - s), (2, s)): W[r, np.array([NX["Ruffle%d_%d" % (c, q)] for c in range(8)])[j]] += u * v
    return W
def swap(W52, to):
    """weights over the 52 body bones -> over all bones, with the share of some bones handed to a chain: swap(W, {"Spine1": "PomA_1"})"""
    W = np.zeros((len(W52), NB)); W[:, :52] = W52
    for a, b in to.items(): W[:, NX[b]] += W[:, BIX[a]]; W[:, BIX[a]] = 0
    return W

def mallet_to_bind(x):
    """points in the mallet's own space (z along the handle, x along the head) -> where it lies in his right fist in the bind pose"""
    return hold.BIND_C + np.asarray(x, float) @ hold.BIND_R.T

def twist_part(R, axis):
    """angle in radians a rotation turns about an axis (swing removed)"""
    w = np.trace(R, axis1=-2, axis2=-1); s = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1); q0 = np.sqrt(np.maximum(1 + w, 1e-9)) / 2; v = s / (4 * q0[..., None]); return 2 * np.arctan2(v @ axis, q0)
def twist(R_, axis):
    """what the twist bones take their share of: the twist, but beyond 150 degrees it runs back to nothing at 180, so a hand that goes all the way round never makes the sleeve jump (controls.py has the same in its drivers)"""
    a = twist_part(R_, axis); return np.sign(a) * np.minimum(np.abs(a), 5 * (np.pi - np.abs(a)))
def about(axis, a):
    a = np.asarray(a, float); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]); return np.eye(3) + np.sin(a)[..., None, None] * K + (1 - np.cos(a))[..., None, None] * (K @ K)
ARM_BACK, FOREARM_WITH = .75, .65          # RIG.md; controls.py reads them from here

def left_grip(m, clear=.30):
    """hold.left_grip, but never within `clear` metres of a left hand that is free: the game takes anything nearer than .12 for a hold and anything beyond .25 for "let go". Position (F,3), turn of the left hand there"""
    p, D = hold.left_grip(m); w = np.clip(m.lh, 0, 1); f = hold.fist_at(m, "Left"); h = hold.head_of(m); a = m.Rm[:, :, 2]; free = 1 - motion.ss(w / .5)
    v = p - f; r = np.linalg.norm(v, axis=1); need = free * np.maximum(clear - r, 0)          # pushed on along the handle, away from the hand, as far as it takes
    if need.max() > 1e-4: b = (v * a).sum(1); q = -b + np.sqrt(np.maximum(b * b - r * r + clear ** 2, 0)); p = p + a * (free * np.where(r < clear, q, 0))[:, None]
    return p, D

def world(m, hang=None, ruffle_=True):
    """turns from the bind pose and head positions of every bone in every frame: M (F,NB,3,3), H (F,NB,3). hang(M, H, m) may swing hair, pompoms and hems for a preview; in the clips they ride stiffly on their parents. ruffle_=False leaves the collar at rest on the chest (quick)"""
    Mb = m.D @ BD.transpose(0, 2, 1); F = m.F; M = np.zeros((F, NB, 3, 3)); H = np.zeros((F, NB, 3)); M[:, :52] = Mb; H[:, :52] = m.heads()
    def ride(i, turn=None): p = PARENT[i]; M[:, i] = M[:, p] if turn is None else M[:, p] @ turn; H[:, i] = H[:, p] + np.einsum("fij,j->fi", M[:, p], HEADS[i] - HEADS[p])
    for i in range(52, NB): ride(i)
    for s in ("Left", "Right"):
        ax = unit(BH[BIX[s + "ForeArm"]] - BH[BIX[s + "Arm"]]); p, b = NX[P_ + s + "Shoulder"], NX[P_ + s + "Arm"]; a = twist(np.einsum("fji,fjk->fik", M[:, p], M[:, b]), ax); M[:, NX[s + "ArmTwist"]] = M[:, b] @ about(ax, -ARM_BACK * a)
        ax = unit(BH[BIX[s + "Hand"]] - BH[BIX[s + "ForeArm"]]); p, b = NX[P_ + s + "ForeArm"], NX[P_ + s + "Hand"]; a = twist(np.einsum("fji,fjk->fik", M[:, p], M[:, b]), ax); M[:, NX[s + "ForeArmTwist"]] = M[:, p] @ about(ax, FOREARM_WITH * a)
    h = BIX["Head"]; Q = BD[h]; j = NX["Jaw"]; ride(j, about(np.array((1., 0, 0)), np.radians(m.jaw))); H[:, j] += np.einsum("fij,fj->fi", M[:, h], (np.outer(m.jaw, (0, -1, -.35)) * JAW["slide"] * design.HEAD_K) @ Q.T)          # the jaw's joint slides forward a little as it opens
    E = motion.R(motion.Z, m.eyes[:, 0]) @ motion.R(motion.X, m.eyes[:, 1])
    for n in ("EyeL", "EyeR"): ride(NX[n], Q @ E @ Q.T)
    if m.armed:
        b = hold.bones(m); p, D = left_grip(m); M[:, NX["Mallet"]], H[:, NX["Mallet"]] = b["Mallet"]; M[:, NX["LeftGrip"]], H[:, NX["LeftGrip"]] = b["LeftGrip"][0], p
    if ruffle_: ruffle(M, H, m)
    if hang is not None: hang(M, H, m)
    return M, H

def ruffle(M, H, m):
    """the 8 columns, solved on the real cloth (ruff.py): they move against the chest as well as turn"""
    import ruff
    Mr, Hr = ruff.solved(m, M, H)
    for i in range(8):
        a, b, e = (NX["Ruffle%d_%s" % (i, k)] for k in ("1", "2", "end")); M[:, a], M[:, b], M[:, e] = Mr[:, i, 0], Mr[:, i, 1], Mr[:, i, 1]; H[:, a], H[:, b] = Hr[:, i, 0], Hr[:, i, 1]; H[:, e] = H[:, b] + np.einsum("fij,j->fi", M[:, b], HEADS[e] - HEADS[b])

def skin(x, W, M, H, f):
    """points (BIND space) with weights over all bones, in frame f"""
    t = H[f] - np.einsum("bij,bj->bi", M[f], HEADS); return np.einsum("vb,bij,vj->vi", W, M[f], x, optimize=True) + W @ t

if __name__ == "__main__":
    print(NB, "bones", {k: len(v) for k, v in CHAINS.items()})
    for i in range(52, NB): print("  %3d %-18s on %-24s (%.3f %.3f %.3f) -> (%.3f %.3f %.3f) %.3f m" % (i, NAMES[i], BONES[i]["parent"], *HEADS[i], *TAILS[i], np.linalg.norm(TAILS[i] - HEADS[i])))
