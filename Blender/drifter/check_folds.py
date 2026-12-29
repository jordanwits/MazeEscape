"""Counts cloth that folds over itself or comes through the layer above, per pose, on the finished mesh.  check_folds.py [quiet]"""
import pickle, sys, os, numpy as np
from tailor import *
import poses, fit
ALL = fit.USE + ["stand", "carry", "reach"]
def folds(G, S, names, sel=None):
    """square centimetres of cloth whose skinned face looks the opposite way from its skinned normal"""
    a = 0.; hits = []
    for p, (x, n) in zip(G["parts"], S):
        if p["name"] not in names or p["group"] != "Body": continue
        t = p["t"]; c = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]); c0 = np.cross(p["xt"][t[:, 1]] - p["xt"][t[:, 0]], p["xt"][t[:, 2]] - p["xt"][t[:, 0]]); m = n[t].mean(1); s = np.sign((c0 * p["nt"][t].mean(1)).sum(1)); bad = (c * m).sum(1) * s < 0; a += np.linalg.norm(c0, axis=1)[bad].sum() / 2; hits.append(p["xt"][t[bad]].mean(1))
    return a * 1e4, hits
def through(G, S, outer, inner):
    """how many points of the inner layer lie outside the outer one where they were inside it at rest"""
    o = next(i for i, p in enumerate(G["parts"]) if p["name"] == outer and p["group"] == "Body"); P = G["parts"]; n = 0
    for i, p in enumerate(P):
        if p["name"] != inner or p["group"] != "Body": continue
        t = P[o]["t"]; r = fit.inside(p["xt"], P[o]["xt"], t)[0]; q, w = S[i][0], S[o][0]; b = kit.BVH(w, t); f, bc, d = b.closest(q); nn = kit.vertex_normals(w, t); a = np.einsum("nk,nkj->nj", bc, w[t[f]]); m = np.einsum("nk,nkj->nj", bc, nn[t[f]]); m /= np.linalg.norm(m, axis=1, keepdims=True); g = ((q - a) * m).sum(1); n += int(((r < -.001) & (g > .001) & (g > .7 * d) & (d < .06)).sum())
    return n
def table(show=True):
    G = pickle.load(open(os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl", "rb")); R = {}
    for k in ALL: S = poses.skin(G, k); R[k] = (folds(G, S, ("jacket",))[0], folds(G, S, ("hoodie",))[0], through(G, S, "jacket", "hoodie"))
    if show:
        for j, nm in enumerate(("jacket folded over, cm2", "hoodie folded over, cm2", "hoodie points outside jacket")): print("%-30s" % nm + " ".join("%s %.0f" % (k, v[j]) for k, v in R.items()))
    key = [k for k in ALL if k not in ("crouch", "sneak", "sneak2", "sneak3", "side", "side2")]; print("SUM upright: jacket %.0f  hoodie %.0f  through %d   | crouched: jacket %.0f  hoodie %.0f  through %d" % (*[sum(R[k][j] for k in key) for j in range(3)], *[sum(R[k][j] for k in ALL if k not in key) for j in range(3)])); return R
if __name__ == "__main__": table("quiet" not in sys.argv)
