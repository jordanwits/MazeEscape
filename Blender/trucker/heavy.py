"""Turns the lean male base body into the trucker: 125 kg, a big hard belly over the belt, thick neck, arms and thighs, wide shoulders. Done once on the base levels, so clothes, skin and weights all agree.
Every amount is in unit-scale metres and named for the place it sits; hands, feet, face and ears stay as they are.   python heavy.py      cache/male_L*.npz -> cache/base_L*.npz (TRUCKER_BASE: into another folder)"""
import os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, H + "/kit")
import scipy.sparse as sp, kit, joints; from sculpt import Clay, ss; from body import tris_of, NAMES, BASE
A = dict(belly=.180, flank=.057, back=.034, chest=.052, upback=.036, seat=.046, shoulder=.026, arm=.0200, forearm=.0135, thigh=.036, calf=.0150, neck=.0210, chin=.0160)
g = lambda v, at, w: np.exp(-((v - at) / w) ** 2)
d = [dict(np.load(H + "/cache/male_L%d.npz" % i)) for i in range(4)]; c = Clay(d[1]["co"], tris_of(d[1])); x0 = c.co.copy()
q = d[1]["loops"].reshape(-1, 4); e = np.concatenate([np.c_[q[:, k], q[:, (k + 1) % 4]] for k in range(4)]); e = np.concatenate([e, e[:, ::-1]]); M = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(x0),) * 2); M.data[:] = 1; c.L = sp.diags(1 / np.asarray(M.sum(1)).ravel()) @ M          # neighbours along the quads' edges only: with the triangles' diagonals one arm came out jagged
W0 = np.load(H + "/cache/base_weights.npz")["W"].astype(float); L0 = d[3]["co"][:len(d[0]["co"])].astype(float); ti, bc, _ = kit.BVH(L0, tris_of(d[0])).closest(x0); W = np.einsum("nk,nkb->nb", bc, W0[tris_of(d[0])[ti]]); W /= W.sum(1, keepdims=True)
def blur(v, n):
    for _ in range(n): v = .5 * v + .5 * (c.L @ v)
    return v
of = lambda *n: sum(W[:, [i for i, q in enumerate(NAMES) if q == k or q in ("Left" + k, "Right" + k)]].sum(1) for k in n)
hand = np.clip(sum(W[:, i] for i, q in enumerate(NAMES) if "Hand" in q), 0, 1); foot = np.clip(of("Foot", "ToeBase"), 0, 1); headw = np.clip(of("Head"), 0, 1)
arms = blur(np.clip(of("Arm", "ForeArm") + hand, 0, 1), 40); legs = np.clip(of("UpLeg", "Leg") + foot, 0, 1); trunk = np.clip(1 - arms - legs * ss((.86 - x0[:, 2]) / .10) - headw, 0, 1)
# 1. no muscles under the fat
x, y, z = x0.T; soft = blur(np.clip(trunk * ss((z - .80) / .06) * ss((1.40 - z) / .05), 0, 1), 20); c.smooth(soft, 150, .6); c.smooth(np.clip(arms * (1 - hand) + legs * (1 - foot), 0, 1) * ss((z - .12) / .1), 25, .6)
# smoothing shrinks: give back what the fat below does not cover anyway
s = c.co.copy(); c.recalc(); N = np.stack([blur(c.n[:, k], 60) for k in range(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); x, y, z = s.T; r = np.abs(x); front = ss((-N[:, 1] + .25) / 1.1); rear = ss((N[:, 1] + .1) / .9); side = ss((np.abs(N[:, 0]) - .15) / .75)
T = blur(trunk, 25); D = np.zeros_like(s)
# 2. the belly: hard and round, highest a hand above the belt, falling back quickly below it; it stands forward, not down
up = np.where(z > 1.020, g(z, 1.020, .150), g(z, 1.020, .098)); b = A["belly"] * up * front * np.exp(-(r / .170) ** 4) * T
D += np.c_[.34 * N[:, 0] * b + .10 * x * up * front * T, -b * .92, -.012 * up * front * T * np.exp(-(r / .12) ** 2)]
# 3. the rest of the trunk
fl = A["flank"] * np.where(z > .985, g(z, .985, .230), g(z, .985, .110)) * side + A["back"] * g(z, 1.02, .14) * rear + A["chest"] * g(z, 1.235, .095) * front + A["upback"] * g(z, 1.29, .11) * rear + A["seat"] * g(z, .875, .085) * np.maximum(rear, .55 * side); D += N * (fl * T)[:, None]
D[:, 2] -= .012 * g(z, 1.215, .045) * front * T * ss((.15 - r) / .05)          # his chest hangs a little
D += N * (A["shoulder"] * g(z, 1.36, .055) * ss((r - .04) / .06) * (1 - headw) * ss((1.43 - z) / .05))[:, None]
# 4. limbs
la = np.array(joints.L["ForeArm"]) - (joints.WIDE, 0, 0); t_arm = z; D += N * (A["arm"] * arms * ss((z - la[2] + .02) / .06) * (1 - hand) * ss((1.40 - z) / .06))[:, None]; D += N * (A["forearm"] * arms * ss((la[2] + .05 - z) / .06) * ss((z - .905) / .10) * (1 - hand))[:, None]
D += N * (A["thigh"] * legs * ss((z - .47) / .22) * ss((.93 - z) / .08) + A["calf"] * legs * g(z, .34, .13) * ss((z - .12) / .08))[:, None]
# 5. neck and the first of his chins (the face itself is sculpted in face.py)
nk = ss((1.505 - z) / .05) * ss((z - 1.335) / .06) * ss((.12 - r) / .03); D += N * (A["neck"] * nk)[:, None]; D += np.c_[0 * r, -.35 * A["chin"] * np.ones(len(r)), -.9 * A["chin"] * np.ones(len(r))] * (g(z, 1.448, .026) * ss((-.045 - y) / .03) * ss((.050 - r) / .02))[:, None]
D = np.stack([blur(D[:, k], 14) for k in range(3)], 1) * (1 - np.clip(hand * 1.6, 0, 1))[:, None] * (1 - np.clip(foot * 1.6, 0, 1))[:, None]; c.co = s + D; c.smooth(soft * .8, 30, .5)
# 6. the belly as a ball: everything in front that lies inside this egg is pushed out onto it, and the chest above steps back a little, or chest and belly run into one straight slope (the user saw that at once)
BALL = dict(at=(0, -.040, 1.165), wide=.207, deep=.268, up=.225, down=.193, full=2.4)          # middle and half axes, world metres; "down" ends it at the belt, "full" above 2 is fuller than an egg
w = lambda v: (np.asarray(v, float) - (0, 0, joints.LIFT)) / joints.SCALE
p = c.co; x, y, z = p.T; zw = z * joints.SCALE + joints.LIFT; T2 = blur(trunk * ss((.200 - np.abs(x)) / .03), 10); p[:, 1] += .018 * g(zw, 1.375, .045) * ss((-.06 - y) / .05) * T2 * ss((1.43 - zw) / .03)
m0 = w(BALL["at"]); q = (p - m0) / (np.array([BALL["wide"], BALL["deep"], 1]) / joints.SCALE); q[:, 2] /= np.where(q[:, 2] > 0, BALL["up"], BALL["down"]) / joints.SCALE; f = np.maximum((np.abs(q) ** BALL["full"]).sum(1) ** (1 / BALL["full"]), 1e-6); k_ = .025; f2 = f + k_ * np.logaddexp(0, (1 - f) / k_)          # soft maximum of where the skin is and the egg
c.co = p + (p - m0) * ((f2 / f - 1) * ss((m0[1] + .035 - y) / .075) * T2 * (f > .3) * ss((f2 / f - 1.004) / .01))[:, None]; c.smooth(T2 * ss((m0[1] + .06 - y) / .06) * ss((zw - .99) / .03) * ss((1.45 - zw) / .03), 24, .5)
# 7. shoulders and hips further apart
c.co[:, 0] += np.sign(x0[:, 0]) * ss(np.abs(x0[:, 0]) / .012) * (joints.WIDE * blur(np.clip(of("Arm", "ForeArm") + hand + .55 * of("Shoulder"), 0, 1), 60) + joints.HIPS * blur(np.clip(legs, 0, 1), 60)); E = c.co - x0
for i in (1, -1):                    # the two halves of the body grow into each other at the thighs: keep a gap of 3 mm on each side of the middle
    m = (np.sign(c.co[:, 0]) == i) & (legs > .5) & (c.co[:, 2] < .80)
    E[m & (np.abs(c.co[:, 0]) < .003), 0] += i * .003
B = kit.BVH(x0, c.tris); os.makedirs(BASE, exist_ok=True)
for i in range(4): t, w, _ = B.closest(d[i]["co"]); v = np.einsum("nk,nkj->nj", w, E[c.tris[t]]); d[i]["co"] = (d[i]["co"] + v).astype(np.float32); np.savez(BASE + "/base_L%d.npz" % i, **d[i])
def girth(z, xm=9.):
    from scipy.spatial import ConvexHull
    q = c.co[(np.abs(c.co[:, 2] - z / joints.SCALE + joints.LIFT / joints.SCALE) < .006) & (arms < .3) & (np.abs(c.co[:, 0]) < xm)][:, :2] * joints.SCALE; h = q[ConvexHull(q).vertices]; return np.linalg.norm(h - np.roll(h, 1, 0), axis=1).sum(), np.ptp(q[:, 0]), np.ptp(q[:, 1])
for n, z_ in (("chest", 1.38), ("belly", 1.13), ("belt", 1.02), ("hips", .96)): print("%-6s z %.2f girth %.2f wide %.2f deep %.2f" % (n, z_, *girth(z_)))
print("moved by at most %.0f mm" % (1e3 * np.linalg.norm(E, axis=1).max()))
