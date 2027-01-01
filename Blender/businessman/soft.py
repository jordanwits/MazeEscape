"""Turns the muscular male base body into the businessman: narrow shoulders, thin arms, no visible muscles, a small soft stomach over the belt. Done once on the base levels, so clothes, skin and weights all agree.
Every amount is in unit-scale metres; head, neck, hands and feet stay exactly the Drifter's.   python soft.py      cache/male_L*.npz -> cache/base_L*.npz (SUIT_BASE: into another folder)"""
import os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, H + "/kit")
import scipy.sparse as sp, kit, joints; from sculpt import Clay, ss; from body import tris_of, NAMES, BASE
A = dict(stomach=.034, flank=.010, chest=-.006, upback=-.003, seat=-.004, shoulder=-.0085, arm=-.0060, forearm=-.0035, thigh=-.0060, calf=-.0035)
g = lambda v, at, w: np.exp(-((v - at) / w) ** 2)
d = [dict(np.load(H + "/cache/male_L%d.npz" % i)) for i in range(4)]; c = Clay(d[1]["co"], tris_of(d[1])); x0 = c.co.copy()
q = d[1]["loops"].reshape(-1, 4); e = np.concatenate([np.c_[q[:, k], q[:, (k + 1) % 4]] for k in range(4)]); e = np.concatenate([e, e[:, ::-1]]); M = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(x0),) * 2); M.data[:] = 1; c.L = sp.diags(1 / np.asarray(M.sum(1)).ravel()) @ M          # neighbours along the quads' edges only
W0 = np.load(H + "/cache/base_weights.npz")["W"].astype(float); L0 = d[3]["co"][:len(d[0]["co"])].astype(float); ti, bc, _ = kit.BVH(L0, tris_of(d[0])).closest(x0); W = np.einsum("nk,nkb->nb", bc, W0[tris_of(d[0])[ti]]); W /= W.sum(1, keepdims=True)
def blur(v, n):
    for _ in range(n): v = .5 * v + .5 * (c.L @ v)
    return v
of = lambda *n: sum(W[:, [i for i, q in enumerate(NAMES) if q == k or q in ("Left" + k, "Right" + k)]].sum(1) for k in n)
hand = np.clip(sum(W[:, i] for i, q in enumerate(NAMES) if "Hand" in q), 0, 1); foot = np.clip(of("Foot", "ToeBase"), 0, 1); headw = np.clip(of("Head") + ss((x0[:, 2] - 1.385) / .03), 0, 1)
arms = blur(np.clip(of("Arm", "ForeArm") + hand, 0, 1), 40); legs = np.clip(of("UpLeg", "Leg") + foot, 0, 1); trunk = np.clip(1 - arms - legs * ss((.86 - x0[:, 2]) / .10) - headw, 0, 1)
# 1. muscles away, and the volume that smoothing eats given back
x, y, z = x0.T; soft = blur(np.clip(trunk * ss((z - .80) / .06) * ss((1.36 - z) / .05), 0, 1), 20); limb = np.clip(arms * (1 - hand) + legs * (1 - foot), 0, 1) * ss((z - .12) / .1); c.smooth(soft, 60, .6); c.smooth(limb, 20, .6); c.recalc()
lost = blur(np.einsum("nj,nj->n", x0 - c.co, c.n), 30); c.co = c.co + c.n * (lost * np.clip(soft + limb, 0, 1))[:, None]
s = c.co.copy(); c.recalc(); N = np.stack([blur(c.n[:, k], 40) for k in range(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); x, y, z = s.T; r = np.abs(x); front = ss((-N[:, 1] + .25) / 1.1); rear = ss((N[:, 1] + .1) / .9); side = ss((np.abs(N[:, 0]) - .15) / .75); T = blur(trunk, 25); D = np.zeros_like(s)
# 2. a small round stomach, fullest at the navel, gone at the belt
b = A["stomach"] * np.where(z > .985, g(z, .985, .125), g(z, .985, .075)) * front * np.exp(-(r / .125) ** 4) * T; D += np.c_[.25 * N[:, 0] * b, -b, -.10 * b]
# 3. trunk and limbs
D += N * ((A["flank"] * np.where(z > .96, g(z, .96, .12), g(z, .96, .07)) * side + A["chest"] * g(z, 1.25, .08) * front + A["upback"] * g(z, 1.28, .10) * rear + A["seat"] * g(z, .86, .08) * rear) * T)[:, None]
D += N * (A["shoulder"] * g(z, 1.345, .060) * ss((r - .07) / .06) * (1 - headw))[:, None]
la = np.array(joints.L["ForeArm"]); D += N * (A["arm"] * arms * ss((z - la[2] + .02) / .06) * (1 - hand) * ss((1.40 - z) / .06) + A["forearm"] * arms * ss((la[2] + .05 - z) / .06) * ss((z - .915) / .08) * (1 - hand))[:, None]
D += N * (A["thigh"] * legs * ss((z - .47) / .22) * ss((.93 - z) / .08) + A["calf"] * legs * g(z, .34, .13) * ss((z - .14) / .08))[:, None]
D = np.stack([blur(D[:, k], 10) for k in range(3)], 1) * (1 - np.clip(hand * 1.6, 0, 1))[:, None] * (1 - np.clip(foot * 1.6, 0, 1))[:, None] * (1 - headw)[:, None]; c.co = s + D
E = (c.co - x0) * (1 - headw)[:, None]
B = kit.BVH(x0, c.tris); os.makedirs(BASE, exist_ok=True)
for i in range(4): t, w, _ = B.closest(d[i]["co"]); v = np.einsum("nk,nkj->nj", w, E[c.tris[t]]); d[i]["co"] = (d[i]["co"] + v).astype(np.float32); np.savez(BASE + "/base_L%d.npz" % i, **d[i])
print("moved by at most %.0f mm, head and hands by %.2f" % (1e3 * np.linalg.norm(E, axis=1).max(), 1e3 * np.linalg.norm(E[(hand > .9) | (headw > .99)], axis=1).max()))
