"""How the watch sits on his wrist, pose by pose, against the light hand (cache/hands.pkl): how far the skin stands above the case's lower rim towards the hand, towards the elbow and at the crown (the case is 9 thick), and how deep the strap sinks in (millimetres).
up, down: the hand bent from the straight wrist, side: towards the little finger, degrees.
    python hard_watch.py [share:tip_elbow:tip_hand ...]          several settings side by side, without any the one of hard.py"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
from game_base import *
import hard as H, poses
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); PA, PT = a_pose(), t_pose(); hand = next(p for p in pickle.load(open(HERE + "/cache/hands.pkl", "rb")) if p["name"] == "hand_l"); near = hand["x"][:, 2] > .96
poses.HAND.update({k + str(a): dict(poses.HAND["stand"], LeftHand=poses.rot(ax, g * a)) for k, ax, g in (("up", (0, 1, 0), -1), ("down", (0, 1, 0), 1), ("side", (0, 0, 1), 1)) for a in (15, 30, 45)})
def rigid(a, b): ca, cb = a.mean(0), b.mean(0); u, s, v = np.linalg.svd((a - ca).T @ (b - cb)); return (u * (1, 1, np.sign(np.linalg.det(u @ v)))) @ v, ca, cb          # b = (a - ca) @ R + cb
for a in sys.argv[1:] or [""]:
    if a: q = [float(v) for v in a.split(":")]; H.CASE_SHARE, H.TIP = q[0], q[1:]
    p = H.watch(); W = H.watch_weights(p); xt, nt = to_t(p.x, p.n, W, PA, PT); P = [hand, dict(name="watch", group="Arms", mat="cloth", x=p.x, n=p.n, W=W, t=p.t, auv=p.u, xt=xt, nt=nt)]; G = dict(parts=P, **skeleton(PT)); C = p.g == 0; d = p.t[(C[p.t]).all(1)]
    g = np.load(H.FIN + "watch_case.npz")["co"].astype(float)[539:882].reshape(7, 49, 3); x, y = unit(g[2, 12] - g[2, 36]), unit(g[2, 24] - g[2, 0]); F = np.stack([x, y, np.cross(x, y)]); s = p.g < 0; print("share %.2f, lifted %.1f and %.1f mm" % (W[C][0, IX["LeftHand"]], *(1e3 * v for v in H.TIP)))
    for k in ["A", "idle", "run", "crouch", "swing", "carry", "up15", "up30", "up45", "down30", "side15"]:
        X = [q["x"] for q in P] if k == "A" else [q[0].astype(float) for q in poses.skin(G, k)]; R, ca, cb = rigid(p.x[C], X[1][C]); B = kit.BVH(X[0], hand["t"].astype(np.int32))
        def skin(x, y):
            """height of the skin under points of the case's own plane, seen from above"""
            l = np.stack([x, y, np.full_like(x, 25.)], 1) * 1e-3 @ F + p.mid; i, _, d = B.rays((l - ca) @ R + cb, np.tile(-F[2] @ R, (len(x), 1)), 0, .06); return np.where(i >= 0, 25 - 1e3 * d, np.nan)
        up = lambda x: 1e3 * (H.TIP[0] + (H.TIP[1] - H.TIP[0]) * (x + 20) / 40); w = np.radians(np.linspace(-50, 50, 21)); e = [np.nanmax(skin(k_ * 19.8 * np.cos(w), 19.8 * np.sin(w)) - up(k_ * 19.8 * np.cos(w)) - 1.5) for k_ in (1, -1)]; v = np.linspace(-3, 3, 7); e.append(np.nanmax(skin(0 * v + 22, v) - up(22) - .2))
        i, b, dd = B.closest(X[1][s]); N = kit.vertex_normals(X[0], hand["t"].astype(np.int32)); c = np.einsum("nk,nkb->nb", b, X[0][hand["t"][i]]); h = 1e3 * dd * np.sign(((X[1][s] - c) * np.einsum("nk,nkb->nb", b, N[hand["t"][i]])).sum(1))
        print("   %-7s skin above the case's lower rim: to the hand %5.1f  to the elbow %5.1f  above the crown's lowest point %5.1f | strap deepest %5.1f, highest %4.1f" % (k, *e, h.min(), h.max()))
