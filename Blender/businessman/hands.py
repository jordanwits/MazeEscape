"""His hands: the Drifter's finished sculpt (../nurse/cache/hand_steps.npz holds it taken apart into the steps it was made in, its last step is ../drifter/cache/hand_hi.npz) put together again as an office worker's:
half the veins and tendons, softer knuckles, slightly slimmer fingers, soft flesh over the bones, and nails that stand out a little beyond the fingertip.
   python hands.py          cache/hand_hi.npz: co (left hand, unit scale rest pose, for the joints in joints.py), tris, idx into base_L3, sd / end / up (distance from the nearest nail's edge, + inside; metres to its free end; how far the skin faces as the nail does)
Everybody who puts these hands on a pose uses posed(P, side). The relaxed fingers are those of stance.py."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit"); STEPS = HERE + "/../nurse/cache/hand_steps.npz"; HIS = HERE + "/../drifter/cache/hand_hi.npz"
import kit, joints
from sculpt import Clay, ss
from body import weights_for, IX, NAMES
from stance import frame, NAIL, FINGERS
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); MM = 1e-3 / joints.SCALE; FIVE = FINGERS + ("Thumb",)          # a millimetre on the finished man
KEEP = dict(knuckles=.80, veins=.58, lines=.9, lumps=.6, wrist=.42, heel=1., heads=.62, tips=1., little=1.)          # how much of each step of the lean man's sculpt is left
THICK = .97; LONG = 1.9          # fingers about their bones; how far the nails are drawn out, millimetres
def along(co): b, ax, _, _ = frame(); f = unit(b - np.array(joints.L["ForeArm"])); r = co - b; return np.where(r @ ax > 0, r @ ax, np.minimum(r @ f, 0)) * joints.SCALE          # metres from the wrist joint, towards the fingers +
def slim(c, W):
    """every finger about its own bone, blended like the skin itself"""
    bk = frame()[3]; x = c.co; D = np.zeros_like(x)
    for f in FIVE:
        q = [np.array(p) for p in joints.L[f]]
        for j in range(3): a = unit(q[j + 1] - q[j]); r = x - q[j]; D += W[:, IX["LeftHand%s%d" % (f, j + 1)], None] * (THICK - 1) * (r - (r @ a)[:, None] * a)
    c.co += D; c.recalc()
def soft(c, W):
    """a little flesh: ball of the thumb, heel of the hand, the back between wrist and knuckles"""
    b, ax, sd, bk = frame(); q = [np.array(p) for p in joints.L["Thumb"]]; x = c.co; front = np.clip(-(c.n @ bk) * 1.3 - .1, 0, 1); back = np.clip(c.n @ bk * 1.4 - .2, 0, 1); G = lambda p, r: np.exp(-(np.linalg.norm(x - p, axis=1) / (r * MM)) ** 2)
    h = .7 * front * G((q[0] + q[1]) / 2 - bk * 10 * MM, 20) + .6 * front * G(b + ax * 42 * MM - sd * 24 * MM - bk * 12 * MM, 23); u, v = (x - b) @ ax / MM, (x - b) @ sd / MM; h += .6 * back * np.exp(-((u - 48) / 24) ** 2 - ((v - 2) / 30) ** 2); c.co += c.n * (h * MM)[:, None]; c.recalc()
def outline(q, m=120):
    """rounded nail shape: centre, half width, half length, squareness, tilt, how much it narrows towards the root"""
    x0, y0, a, b, e, r, k = q; t = np.linspace(0, 2 * np.pi, m, endpoint=False); c, s = np.cos(t), np.sin(t); x = a * np.sign(c) * np.abs(c) ** (2 / e); y = b * np.sign(s) * np.abs(s) ** (2 / e); x = x * (1 + k * y / b); return np.c_[x0 + x * np.cos(r) - y * np.sin(r), y0 + x * np.sin(r) + y * np.cos(r)]
def bend(co, t, n):
    """mean curvature per point, 1/m, + outwards"""
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); c = ((n[e[:, 1]] - n[e[:, 0]]) * (co[e[:, 1]] - co[e[:, 0]])).sum(1) / ((co[e[:, 0]] - co[e[:, 1]]) ** 2).sum(1); return np.bincount(e.ravel(), np.repeat(c, 2), len(co)) / np.maximum(np.bincount(e.ravel(), minlength=len(co)), 1)
def nails(co, t, n):
    """finds each nail by fitting a nail-shaped outline to the crease that surrounds it: distance from its edge (+ inside), metres to its free end, and how far the skin there faces the way the nail does"""
    from scipy.optimize import minimize
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree
    from tailor import inside
    H = bend(co, t, n); bk = frame()[3]; B = kit.BVH(co, t); sd = np.full(len(co), -.02); end = np.full(len(co), .02); up = np.full(len(co), -1.)
    for nm in FIVE:
        q = [np.array(p) for p in joints.L[nm]]; ax = unit(q[-1] - q[-2]); dd = bk if nm != "Thumb" else NAIL; dd = unit(dd - (dd @ ax) * ax); o = q[-1] - ax * .0045; _, _, s = B.rays([o + dd * .03], [-dd]); c = o + dd * (.03 - s[0]); side = np.cross(ax, dd); by = np.linalg.norm(co - c, axis=1) < .013; up[by] = n[by] @ dd; near = by & (up > -.10); P = np.c_[(co - c) @ side, (co - c) @ ax]; F = LinearNDInterpolator(P[near], np.clip(H[near], -350, 60), 60.); big = dict(Thumb=1.22, Pinky=.86).get(nm, 1.); x0 = np.array([0, 0, .0054 * big, .0060 * big, 2.7, 0, .06]); w = np.array([.004, .004, .0018, .0022, 1.2, .30, .15]); best = None; cost = lambda z: F(outline(z)).mean() + 25 * (((z - x0) / w) ** 2).sum()
        for dx in (-.0015, 0, .0015):
            for dy in (-.002, 0, .002): z = x0 + (dx, dy, 0, 0, 0, 0, 0); r = minimize(cost, z, method="Nelder-Mead", options=dict(maxiter=500, initial_simplex=np.vstack([z] + [z + np.eye(7)[k] * w[k] * .4 for k in range(7)]))); best = r if best is None or r.fun < best.fun else best
        O = outline(best.x, 400); i = np.nonzero(near)[0]; d = cKDTree(O).query(P[i])[0]; d = np.where(inside(O, P[i]), d, -d); k = d > sd[i]; i, d = i[k], d[k]; sd[i] = d; end[i] = O[:, 1].max() - P[i, 1]; print("  nail %-6s crease %4.0f, %.1f x %.1f mm" % (nm, F(outline(best.x)).mean(), 1086 * np.ptp(O[:, 1]), 1086 * np.ptp(O[:, 0])))
    return sd, end, up
def longer(c, t):
    """draws the nails out beyond the fingertips: the plate slides forward, more the nearer to its free end; the skin in front of and beside it stays"""
    sd, end, up = nails(c.co, t, c.n); top = ss((up + .02) / .25)
    for f in FIVE: q = [np.array(p) for p in joints.L[f]]; a = unit(q[3] - q[2]); near = np.linalg.norm(c.co - q[3], axis=1) < .0125; k = near * top * ss((sd + .55 * MM) / (.75 * MM)) * ss((6.5 * MM - end) / (6.5 * MM)); c.co += (k * LONG * MM)[:, None] * a
    c.recalc(); return sd, end, up
def sculpt():
    s = np.load(STEPS); assert np.abs(np.load(HIS)["co"] - s["little"]).max() < 1e-6, "the Drifter's hand is no longer what the steps give"; b = np.load(HERE + "/cache/base_L3.npz")["co"][s["idx"]].astype(float); W = weights_for(b); co = b.copy(); o = list(s["order"]); t = s["tris"]
    for a, e in zip(o, o[1:]): co += KEEP[e] * (s[e] - s[a])
    c = Clay(co, t); q, ax, sd, bk = frame(); r = (co - q) / MM; c.smooth(np.exp(-(((r @ ax - 27) / 15) ** 2 + ((r @ sd - 25) / 11) ** 2) ** 2), 50, .6); c.recalc(); at = along(c.co)          # the narrowed wrist left a pit beside the root of the thumb
    c.smooth(np.clip(c.n @ bk * 1.4, 0, 1) * ss((at + .02) / .03) * ss((.092 - at) / .03) * .6, 25, .6); c.recalc(); slim(c, W); soft(c, W); k = longer(c, t); return c.co, t, s["idx"], b, k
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
def check(x, t, x0=None):
    """edges that run through a face, and faces turned over against the bare body's (x0)"""
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); d = x[e[:, 1]] - x[e[:, 0]]; l = np.linalg.norm(d, axis=1); i, b, s = kit.BVH(x, t).rays(x[e[:, 0]], d / l[:, None], 0, 1.); hit = (i >= 0) & (s > l * .02) & (s < l * .98) & ~(t[i] == e[:, :1]).any(1) & ~(t[i] == e[:, 1:]).any(1); fn = lambda y: unit(np.cross(y[t[:, 1]] - y[t[:, 0]], y[t[:, 2]] - y[t[:, 0]]))
    return x[e[hit, 0]], np.nonzero((fn(x) * fn(x0)).sum(1) < .1)[0] if x0 is not None else []
def girth(co, p, a, r=.03):
    """round a finger or the wrist, millimetres on the finished man; p: a point on the axis, a: its direction"""
    from scipy.spatial import ConvexHull
    a = unit(a); d = co - p; m = (np.abs(d @ a) < .0012) & (np.linalg.norm(d, axis=1) < r); u = unit(np.cross(a, (.3, .5, .8))); q = np.c_[d[m] @ u, d[m] @ np.cross(a, u)]; h = q[ConvexHull(q).vertices]; return np.linalg.norm(h - np.roll(h, 1, 0), axis=1).sum() / MM
if __name__ == "__main__":
    import stance
    co, t, idx, b, k = sculpt(); t = t[co[t][:, :, 2].min(1) > .5]; u, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3).astype(np.int32); co, idx, b = co[u], idx[u], b[u]          # his piece had some toes in it
    np.savez(HERE + "/cache/hand_hi.npz", co=co, tris=t, idx=idx, sd=k[0][u], end=k[1][u], up=k[2][u]); h, f = check(co, t, b); print("hand", len(co), "points;", len(h), "edges cut the skin,", len(f), "faces turned over"); L = {k: [np.array(p) for p in v] for k, v in joints.L.items() if k in FIVE}; his = np.load(HIS)["co"]
    for q in (h, co[t[f]].mean(1) if len(f) else h[:0]):
        if len(q): print("   at", q.mean(0).round(4), "spread", q.std(0).round(4))
    for k, q in L.items(): print("  %-7s girth %.0f, %.0f mm (the Drifter's %.0f, %.0f)" % (k, *[girth(x, (q[j] + q[j + 1]) / 2, q[j + 1] - q[j], .018) for x in (co, his) for j in (0, 1)]))
    w = np.array(joints.L["Hand"]); e = np.array(joints.L["ForeArm"]); print("  round the arm, mm above the wrist joint:", {d: [round(girth(x, w + unit(e - w) * d * MM, w - e, .06)) for x in (co, his)] for d in (-5, 0, 5, 10, 15, 20, 25, 40, 80)})
    x, tt = posed(stance.pose()); h, _ = check(x, tt); print("  standing:", len(h), "edges cut the skin", *([h.mean(0).round(3), h.std(0).round(3)] if len(h) else []))
