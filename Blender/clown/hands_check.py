"""Checks of the saved hands (cache/d_hands.npz, cache/hands_grip.json): turned-over triangles, crossings between fingers in every pose, how the fists lie on the real mallet, sizes. python hands_check.py [--pic]"""
import sys, json, numpy as np, hands as HH, mallet
from hands import *
J = json.load(open(C + "hands_grip.json")); z = np.load(C + "d_hands.npz"); d = z["d"]; print("d", d.shape, d.dtype, "moved points", int((np.abs(d).max(1) > 1e-6).sum()), "finite", bool(np.isfinite(d).all())); mm = np.load(C + "mallet_hi.npz"); mt = mm["tris"]; keep = np.abs(mm["co"][mt][:, :, 2].mean(1) - (-.05)) < .30; pole = kit.BVH(mm["co"], mt[keep]); PIC = []
def on_mallet(f, side, grip, roll=0):
    """hand frame metres -> mallet space"""
    M = np.array((side, 1, 1)); h = J["left" if side > 0 else "right"]["handle"]["t_pose"]; R_ = body.t_pose().R[body.IX[("Left" if side > 0 else "Right") + "Hand"]]; mid = (R_.T @ np.array(h["from_wrist"]) * M) @ F.T; k = (R_.T @ np.array(h["direction"]) * M) @ F.T * M; x = np.array((0, 0, 1.)); x = unit(x - (x @ k) * k); B = np.stack([x, np.cross(k, x), k]); a = np.radians(roll); Z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); return ((f - mid) * M) @ B.T @ Z.T + (0, 0, grip)
HS = {}
for s, nm in ((1, "left"), (-1, "right")):
    H = Hand(s); H.q = H.q0 + (d[H.i].astype(float) * (s, 1, 1)) @ F.T * K / MM; HS[s] = H; t = H.t
    def flips(a, b): na, nb = (np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]) for x in (a, b)); return int(((unit(na) * unit(nb)).sum(1) < 0).sum())
    print("\n%s hand: %d points, %d triangles, turned over by the sculpt %d; wrist to middle finger %.0f mm; widths %s" % (nm, len(H.i), len(t), flips(H.q0, H.q), np.ptp(H.q[H.own[:, 2] > .5][:, 2]) * 0 + H.q[:, 2].max(), {f: [round(float(np.ptp(H.q[(H.own[:, k] > .6) & (np.abs(LIMB[f].coords(H.q0)[0] - tt) < .06)] @ LIMB[f].l[min(int(tt), 2)])), 1) for tt in (.6, 1.0, 1.5, 2.0, 2.5)] for k, f in enumerate(FINGERS)}))
    for pose in ("open", "relaxed", "fist"):
        G = {f: tuple(v.values()) for f, v in J[nm][pose]["degrees"].items()}; f = H.world(G); r = []
        for a in range(5):
            ka = H.own[:, a] > .6; ta = t[ka[t].all(1)]; u, inv = np.unique(ta, return_inverse=True); S = kit.SDF(f[u], inv.reshape(-1, 3), h=.0015, pad=.01, band=.01, rc=.001)
            for b in range(5):
                if a != b: kb = (H.own[:, b] > .6); v = S(f[kb]) / MM; v = v[np.abs(v) < 500]; r.append((round(float(v.min()), 2) if len(v) else 9.0, FINGERS[b] + " in " + FINGERS[a]))
        worst = min(r); print("  %-8s nearest pair of fingers %s mm (%s)" % (pose, worst[0], worst[1]))
        if pose == "fist":
            p = on_mallet(f, s, mallet.GRIP_L if s > 0 else mallet.GRIP_R); PIC.append((p, t if s > 0 else t[:, ::-1])); near = np.hypot(p[:, 0], p[:, 1]) < .035; q = p[near]; ti, bc, dist = pole.closest(q); tr = mm["co"][mt[keep][ti]]; c = np.einsum("kj,kjc->kc", bc, tr); n = unit(np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])); sd = ((q - c) * n).sum(1) / MM; own = H.own[near]
            print("  fist on the real mallet: deepest %.2f mm, %d of %d near points deeper than 1 mm; by finger %s, palm %.2f; skin within 1 mm of the wood: %.0f mm2 of contact points" % (sd.min(), int((sd < -1).sum()), len(sd), {f_: round(float(sd[own[:, k] > .5].min()), 2) for k, f_ in enumerate(FINGERS)}, sd[own.max(1) < .3].min(), 0 if False else (np.abs(sd) < 1).sum() * 1.8))
            tip = {f_: round(float(cKDTree(f[(H.own.max(1) < .3)]).query(f[(H.own[:, k] > .6) & (LIMB[f_].coords(H.q0)[0] > 2.2)])[0].min() / MM), 1) for k, f_ in enumerate(FINGERS) if k}; print("  finger tips to the palm, mm:", tip, " the fist covers the handle from %.0f to %+.0f mm of its middle" % tuple((q_ - (mallet.GRIP_L if s > 0 else mallet.GRIP_R)) / MM for q_ in (p[np.hypot(p[:, 0], p[:, 1]) < .030][:, 2].min(), p[np.hypot(p[:, 0], p[:, 1]) < .030][:, 2].max())))
A, B_ = HS[1], HS[-1]; dd, k = cKDTree(A.q0).query(B_.q0); print("\nleft against right: base differs %.2f mm at most, sculpted %.2f mm at most, %.2f in the middle of all points" % (dd.max(), np.linalg.norm(A.q[k] - B_.q, axis=1).max(), np.median(np.linalg.norm(A.q[k] - B_.q, axis=1))))
for k in z.files:
    if k != "d": print(k, z[k].dtype, round(float(z[k].min()), 4), round(float(z[k].max()), 4), "share > 0 of the hands %.2f" % (z[k][np.r_[A.i, B_.i]] > (0 if k == "m_paint" else .5)).mean())
if "--pic" in sys.argv:
    import look
    ms = [];
    for n, (p, t) in enumerate(PIC): np.savez(C + "hands_on_%d.npz" % n, co=p.astype(np.float32), tris=t); ms.append(dict(npz=C + "hands_on_%d.npz" % n, color=[.5, .43, .37], rough=.5))
    np.savez(C + "hands_on_m.npz", co=mm["co"].astype(np.float32), tris=mt, col=mm["col"]); ms.append(dict(npz=C + "hands_on_m.npz", attr="col", rough=.6)); look.run("hands_mallet", ms, at=(0, 0, -.04), h=.55, views="0,90,180,-90", res=[620, 900])
import assemble, os
for pose in ("bind", "stand"):
    P = {n: (x, t) for n, x, t, *_ in assemble.parts(pose, ["flesh", "suit", "cuffs"], True)}; x, t = P["flesh"]
    for s, nm in ((1, "left"), (-1, "right")):
        H = HS[s]; me = H.i[H.q0[:, 2] > -41]; W = np.load(C + "W3.npy"); arm = W[:, [i for n, i in body.IX.items() if n.startswith(("Left" if s > 0 else "Right")) and ("Arm" in n or "Hand" in n)]].sum(1) > .01; o = "%s, %s hand: %.0f mm to the rest of the body" % (pose, nm, cKDTree(x[~arm]).query(x[me])[0].min() / MM)
        for c in ("suit", "cuffs"):
            if c in P: y = P[c][0]; dd, k = cKDTree(y).query(x[me]); n = kit.vertex_normals(*P[c]); a = np.argsort(dd)[:3]; z_ = H.q0[np.isin(H.i, me)][:, 2]; o += "; nearest %s %.1f mm at frame z %.0f, below the wrist %.0f mm" % (c, dd.min() / MM, z_[dd.argmin()], dd[z_ > 10].min() / MM)
        print(o)
