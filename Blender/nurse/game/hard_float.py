"""How high stethoscope and badge lie above the cloth, pose by pose (millimetres; negative = sunk in), and how close the headset comes to the badge.   python hard_float.py [poses] """
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
from game_base import *
import poses
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
def height(q, x, t):
    B = kit.BVH(x, t.astype(np.int32)); i, b, d = B.closest(q); c = np.einsum("nk,nkb->nb", b, x[t[i]]); n = kit.vertex_normals(x, t.astype(np.int32)); m = np.einsum("nk,nkb->nb", b, n[t[i]]); return 1e3 * d * np.sign(((q - c) * m).sum(1))
if __name__ == "__main__":
    G = pickle.load(open(HERE + "/cache/game_hard2.pkl", "rb")); P = G["parts"]; T_ = next(p for p in P if p["name"] == "top"); it = next(i for i, p in enumerate(P) if p["name"] == "top"); clip = None; S = pickle.load(open(HERE + "/cache/hard_src.pkl", "rb"))["parts"]["steth"]; st = next(i for i, p in enumerate(P) if p["name"] == "steth"); bd = next(i for i, p in enumerate(P) if p["name"] == "badge"); isl = np.array(S["isl"]); on = lambda *k: np.unique(P[st]["t"][np.array([any(i.startswith(q) for q in k) for i in isl])]); sets = dict(tube=on("tube"), fork=on("fork", "leg"), pipes=on("pipe"), tips=on("tip"), disc=on("disc", "stem"))
    for k in ["A"] + (sys.argv[1:] or ["idle", "walk", "run", "crouch", "swing"]):
        X = [(p["x"], None) for p in P] if k == "A" else poses.skin(G, k); o, x, t = 0, [], []
        for p, q in zip(P, X):
            if p["name"] in ("cardigan", "top"): x.append(q[0]); t.append(p["t"] + o); o += len(q[0])
        x, t = np.concatenate(x).astype(float), np.concatenate(t); print("%-7s" % k, end=""); s = X[st][0].astype(float)
        for z, i in sets.items(): h = height(s[i], x, t); w = s[i][h.argmin()]; print(" %s %5.1f..%4.1f (%2.0f%% in)" % (z, h.min(), h.max(), 100 * (h < -.5).mean()) + (" at (%.2f %.2f %.2f)" % tuple(w) if h.min() < -3 else ""), end="")
        h = height(X[bd][0].astype(float), x, t); b = height(s[np.r_[sets["pipes"], sets["fork"]]], X[bd][0].astype(float), P[bd]["t"]); c = X[bd][0][P[bd]["x"][:, 2] > 1.42].mean(0); clip = clip if clip is not None else np.linalg.norm(T_["x"] - c, axis=1).argsort()[:6]; e = np.linalg.norm(X[it][0][clip].mean(0) - c) * 1e3; print(" clip to the pocket %.1f" % e, end=""); print(" badge %5.1f..%4.1f | headset to badge %.1f, %d points behind it" % (h.min(), h.max(), np.abs(b).min(), (b < 0).sum()))
