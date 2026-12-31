"""Her hands. The Drifter's finished sculpt is taken apart into the steps it was made in (his own functions, run on his own body), every step is carried over to her hand in the directions and
proportions of the bone it sits on, and put together again softer: hardly any veins, half the tendons and knuckles, all of the corrected wrist, palm edge and fingertips.
   python hands.py --his    his steps -> cache/hand_steps.npz (once; only reads in ../drifter)
   python hands.py          cache/hand_hi.npz: co (left hand, unit scale rest pose, for the joints in joints.py), tris, idx into base_L3, size
Everybody who puts these hands on a pose uses posed(P, side): it also makes the hand SIZE times as big about the wrist joint. rig_joints() gives the joints of the hand that results, for the game rig."""
import os, sys
if "--his" in sys.argv: sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); HIS = HERE + "/../drifter"; STEPS = HERE + "/cache/hand_steps.npz"
def his():
    """his base body's hand and what it looks like after every step of his sculpt"""
    sys.path[:0] = [HIS, HIS + "/kit"]; import hands as H, pick
    from sculpt import Clay, noise3
    view = {"hand0_b": ((1.025, -.518, 1.02), (.405, -.098, .8)), "hand0_p": ((-.215, .102, .85), (.405, -.098, .8))}          # the two pictures he was pointed at in; the file they were in is gone
    def picker(_, cam, co, t):
        import json, tempfile; f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(dict(cams=[dict(name=k, loc=a, at=b, lens=110, res=[620, 800]) for k, (a, b) in view.items()]), f); f.close(); g = real(f.name, cam, co, t); os.remove(f.name); return g
    real, pick.picker = pick.picker, picker; co, t, u = H.hand_part(3); m = H.marks(co, t); c = Clay(co, t); st = dict(base=co.copy()); c.recalc(); c.co += c.n * H.knuckles(c.co, H.weights_for(c.co), wmin=.00095)[:, None]; st["knuckles"] = c.co.copy()
    for n, wd, dp, lip in m["order"]: c.crease(m[n], wd, dp, lip=lip, sym=False, taper=(.15, .3)); st["veins" if n[0] == "v" else "lines"] = c.co.copy()
    p = c.co * 60; c.recalc(); arm = 1 - np.clip((c.co[:, 2] - .93) / .03, 0, 1); c.co += c.n * (arm * (.00022 * noise3(p, 5) + .00010 * noise3(p * 2.7, 6)))[:, None]; c.recalc(); st["lumps"] = c.co.copy()
    for f in (H.wrist, H.heel, H.heads, H.tips, H.little): f(c); st[f.__name__] = c.co.copy()
    e = np.abs(np.load(HIS + "/cache/hand_hi.npz")["co"] - c.co).max(); assert e < 1e-7, "his sculpt is no longer what these steps give: %g" % e
    np.savez(STEPS, order=np.array(list(st)), tris=t, idx=u, W=H.weights_for(co), **st)
if __name__ == "__main__" and "--his" in sys.argv: his(); sys.exit()

sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit, joints
from posing import rot
from sculpt import Clay, ss
from body import weights_for, IX, NAMES
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); FINGERS = ("Index", "Middle", "Ring", "Pinky")
# how much of each of his steps she gets
KEEP = dict(knuckles=.60, veins=.22, lines=.52, lumps=.45, wrist=.80, heel=1., heads=.42, tips=1., little=0.)          # her own little finger has a nail that fits it
SIZE = .90          # the base body's hand is as long as the Drifter's (22 cm) on a smaller person; this makes it 20 cm, with a woman's slim fingers (13 to 16 mm)
def frame(L=joints.L):
    """wrist joint, direction towards the middle knuckle, side of the thumb, back of the (left) hand"""
    b, m, i, p = (np.array(q, float) for q in (L["Hand"], L["Middle"][0], L["Index"][0], L["Pinky"][0])); ax = unit(m - b); sd = unit((i - p) - ((i - p) @ ax) * ax); bk = np.cross(ax, sd); return b, ax, sd, bk if bk[0] > 0 else -bk
def carry():
    """per vertex the linear map that turns a small arrow on his hand into the same arrow on hers: fitted bone by bone to the bare skin of both, blended like the skin itself"""
    s = np.load(STEPS); a = s["base"]; b = np.load(HERE + "/cache/base_L3.npz")["co"][s["idx"]].astype(float); W = weights_for(b); M = np.zeros((len(a), 3, 3)); tot = np.zeros(len(a))
    for k in np.nonzero(W.max(0) > .5)[0]:
        w = W[:, k] ** 2; i = w > .05; w = w[i] / w[i].sum(); x, y = a[i] - w @ a[i], b[i] - w @ b[i]; A = (y * w[:, None]).T @ x @ np.linalg.inv((x * w[:, None]).T @ x + 1e-9 * np.eye(3)); M += W[:, k, None, None] * A; tot += W[:, k]
    return s, b, W, M / tot[:, None, None]
def sculpt():
    s, co, W, M = carry(); o = list(s["order"]); t = s["tris"]
    for a, b in zip(o, o[1:]): co = co + KEEP[b] * np.einsum("nij,nj->ni", M, s[b] - s[a])
    c = Clay(co, t); b, ax, sd, _ = frame(); r = (co - b) * joints.SCALE * SIZE; m = np.exp(-(((r @ ax - .029) / .016) ** 2 + ((r @ sd - .026) / .012) ** 2) ** 2)[:, None]          # the narrowed wrist left a pit beside the root of the thumb
    for _ in range(60): c.co += m * .6 * (c.L @ c.co - c.co)
    return c.co, t, s["idx"], W
REACH = .033
def own_palm(W, x, S="Left"):
    """the edge of the palm belongs to the hand, not to the little finger (his own_palm, see there); x: rest points of the left hand"""
    h, m, e = (np.array(q) for q in (joints.L["Hand"], *joints.L["Pinky"][:2])); f = ss(1 + (x - m) @ unit(unit(e - m) + unit(m - h)) * joints.SCALE / REACH); W = W.copy(); i, k = IX[S + "HandPinky1"], IX[S + "Hand"]; off = W[:, i] * (1 - f); W[:, i] -= off; W[:, k] += off; return W
_h = {}
def rest():
    if not _h: d = np.load(HERE + "/cache/hand_hi.npz"); _h.update(co=d["co"], t=d["tris"], idx=d["idx"], W=own_palm(weights_for(np.load(HERE + "/cache/base_L3.npz")["co"][d["idx"]].astype(float)), d["co"]))
    return _h
def smaller(x, at, P, side):
    """the hand SIZE times as big about its wrist joint; the forearm goes over into it within a hand's breadth. at: metres along the arm from the wrist joint in the rest pose, towards the fingers +"""
    S = "mixamorig:Left" if side > 0 else "mixamorig:Right"; w = P.heads[S + "Hand"]; ax = unit(w - P.heads[S + "ForeArm"]); r = x - w; l = (r @ ax)[:, None] * ax; k = 1 - (1 - SIZE) * ss((at + .085) / .085)[:, None]; return w + np.where(at[:, None] > 0, r * SIZE, l + (r - l) * k)
def along(co): b, ax, _, _ = frame(); f = unit(b - np.array(joints.L["ForeArm"])); r = co - b; return np.where(r @ ax > 0, r @ ax, np.minimum(r @ f, 0)) * joints.SCALE
def posed(P, side=1):
    """points and faces of one hand on a pose (tailor.pose, stance.pose): side 1 her left, -1 her right"""
    h = rest(); W = h["W"]; at = along(h["co"])
    if side < 0: j = [IX[n.replace("Left", "@").replace("Right", "Left").replace("@", "Right")] for n in NAMES]; W = W[:, j]
    return smaller(P.skin(h["co"] * (side, 1, 1), W), at, P, side), h["t"] if side > 0 else h["t"][:, [0, 2, 1]]
# relaxed fingers: how far each joint is bent in all (degrees, the bend of the rest pose counted in), and how far the finger lies out of the palm's direction, + towards the thumb
CURL = dict(Index=(16, 27, 14, 3), Middle=(23, 32, 17, 0), Ring=(27, 34, 18, -3), Pinky=(29, 33, 18, -7)); THUMB = dict(close=10, bend=(6, 14)); DROP = 10          # DROP: the whole hand sinks at the wrist, towards the little finger, instead of pointing forward
def axis_angle(R): a = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))); v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); return tuple(unit(v).round(4).tolist()), round(float(a), 2)
def hand_turns():
    """{bone: (axis, degrees)} for both hands in the format of stance.py: use it as dict(stance.turns(fingers=False), **hands.hand_turns()). Fingers lie side by side and bend about their own hinges, more
    towards the little finger; the thumb hangs in front of the index finger's side and faces it with its pad"""
    b, ax, sd, bk = frame(); L = {k: [np.array(p, float) for p in v] for k, v in joints.L.items() if k in FINGERS + ("Thumb",)}; o = {}; ang = lambda a, b, n: np.degrees(np.arctan2(np.cross(a, b) @ n, a @ b))
    for f in FINGERS:
        q = L[f]; d = [unit(q[k + 1] - q[k]) for k in range(3)]; flat = lambda v: unit(v - (v @ bk) * bk); hinge = lambda v: unit(np.cross(v, -bk)); a1, a2, a3, out = CURL[f]; to = np.cos(np.radians(out)) * ax + np.sin(np.radians(out)) * sd
        h = hinge(flat(d[0])); up = np.degrees(np.arcsin(-d[0] @ bk)); R = [rot(hinge(to), a1 - up) @ rot(bk, ang(flat(d[0]), to, bk)), rot(h, a2 - ang(d[0], d[1], h)), rot(h, a3 - ang(d[1], d[2], h))]
        for k in range(3): o["LeftHand%s%d" % (f, k + 1)] = axis_angle(R[k])
    q = L["Thumb"]; d = [unit(q[k + 1] - q[k]) for k in range(3)]; nail = np.array([.35, -.55, .55]); h = unit(np.cross(nail, d[1])); T = THUMB; R = [rot(bk, T["close"] * np.sign(np.cross(d[0], ax) @ bk)), rot(h, T["bend"][0]), rot(h, T["bend"][1])]
    for k in range(3): o["LeftHandThumb%d" % (k + 1)] = axis_angle(R[k])
    o["LeftHand"] = axis_angle(rot(bk, DROP * np.sign(np.cross(sd, ax) @ bk)))
    return dict(o, **{k.replace("Left", "Right"): ((a[0], -a[1], -a[2]), g) for k, (a, g) in o.items()})
def rig_joints():
    """joints.L with the hand's joints where this smaller hand has them (unit scale rest pose)"""
    b = np.array(joints.L["Hand"]); f = lambda p: tuple((b + SIZE * (np.array(p) - b)).round(4)); return dict(joints.L, HandEnd=f(joints.L["HandEnd"]), **{k: [f(p) for p in joints.L[k]] for k in FINGERS + ("Thumb",)})
def check(x, t, x0=None):
    """edges that run through a face, and faces turned over against the bare body's (x0)"""
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); d = x[e[:, 1]] - x[e[:, 0]]; l = np.linalg.norm(d, axis=1); i, b, s = kit.BVH(x, t).rays(x[e[:, 0]], d / l[:, None], 0, 1.); hit = (i >= 0) & (s > l * .02) & (s < l * .98) & ~(t[i] == e[:, :1]).any(1) & ~(t[i] == e[:, 1:]).any(1); fn = lambda y: unit(np.cross(y[t[:, 1]] - y[t[:, 0]], y[t[:, 2]] - y[t[:, 0]]))
    return x[e[hit, 0]], np.nonzero((fn(x) * fn(x0)).sum(1) < .1)[0] if x0 is not None else []
if __name__ == "__main__":
    if not os.path.exists(STEPS): import subprocess; subprocess.run([sys.executable, HERE + "/hands.py", "--his"], check=True)
    co, t, idx, W = sculpt(); t = t[co[t][:, :, 2].min(1) > .5]; u, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3).astype(np.int32); co, idx = co[u], idx[u]; np.savez(HERE + "/cache/hand_hi.npz", co=co, tris=t, idx=idx, size=SIZE); b = np.load(HERE + "/cache/base_L3.npz")["co"][idx].astype(float); h, f = check(co, t, b); print("hand", len(co), "moved up to %.1f mm;" % (np.linalg.norm(co - b, axis=1).max() * 1e3), len(h), "edges cut the skin,", len(f), "faces turned over")
    for q in (h, b[t[f]].mean(1) if len(f) else h[:0]): 
        if len(q): print("   at", q.mean(0).round(4), "spread", q.std(0).round(4))
