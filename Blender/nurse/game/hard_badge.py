"""What comes through the badge, pose by pose: rays from in front of its card, straight at it. Millimetres the cloth stands out in front of the card"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
from game_base import *
import poses
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); G = pickle.load(open(HERE + "/cache/game_hard2.pkl", "rb")); P = G["parts"]; b = next(p for p in P if p["name"] == "badge"); ib = [p["name"] for p in P].index("badge"); isl = np.array(pickle.load(open(HERE + "/cache/hard_src.pkl", "rb"))["parts"]["badge"]["isl"]); T = b["t"][isl == "card"]; nm = b["n"][np.unique(T)]; m = nm.mean(0)
for k in ["A"] + (sys.argv[1:] or ["idle", "walk", "run", "crouch", "swing", "carry", "reach"]):
    X = [(p["x"], p["n"]) for p in P] if k == "A" else poses.skin(G, k); x = X[ib][0].astype(float); f = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]); c = x[T].mean(1); n = f[-12:].sum(0); n /= np.linalg.norm(n); q = np.concatenate([c, x[T].reshape(-1, 3) * .9 + .1 * x[T[-12:]].mean((0, 1))]); lo, r = x[T[-12:]].mean((0, 1)), []; u = unit(np.cross(n, (0, 0, 1))); v = np.cross(u, n); g = np.stack(np.meshgrid(np.linspace(-.027, .027, 28), np.linspace(-.046, .046, 47)), -1).reshape(-1, 2); q = lo + g[:, :1] * u + g[:, 1:] * v
    for name in ("top", "cardigan", "buttons", "steth"):
        for p, w in zip(P, X):
            if p["name"] != name or p["group"] == "Arms": continue
            B = kit.BVH(w[0].astype(float), p["t"].astype(np.int32)); i, _, s = B.rays(q + n * .05, np.repeat(-n[None], len(q), 0), 0, .12); h = .05 - s[i >= 0]; j = h > 0; r.append("%s %.1f mm, %d%%" % (name, 1e3 * h.max() if len(h) else -99, 100 * j.sum() / len(q)))
    print("%-7s" % k, " | ".join(r))
