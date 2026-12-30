"""How well the knitted cuffs keep the wrists covered while he moves: skin that is under the cuff in the sculpt's pose must stay under it in every pose."""
import pickle, sys, numpy as np
from tailor import *
import poses, fit
G = pickle.load(open(__import__("os").environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl", "rb")); P = G["parts"]; ALL = fit.USE + ["carry", "stand", "reach"]
def run(show=True):
    tot = {}
    for sd in ("l", "r"):
        h = next(i for i, p in enumerate(P) if p["name"] == "hand_" + sd); cu = [i for i, p in enumerate(P) if p["name"] == "hoodie" and p["group"] == "Arms"][0]; p = P[cu]; m = np.array(["cuff_" + sd in str(q) or "sleeve_" + sd in str(q) for q in p["isl"]]); t = p["t"][m]
        s0, _ = fit.inside(P[h]["x"], p["x"], t); n = kit.vertex_normals(p["x"], t); f, b, d = kit.BVH(p["x"], t).closest(P[h]["x"]); q = np.einsum("nk,nkj->nj", b, p["x"][t[f]]); mm = np.einsum("nk,nkj->nj", b, n[t[f]]); mm /= np.linalg.norm(mm, axis=1, keepdims=True); r = P[h]["x"] - q; s = (r * mm).sum(1); off = np.linalg.norm(r - s[:, None] * mm, axis=1); cov = (s < -.003) & (off < .001) & (d < .03); out = []
        for k in ALL:
            S = poses.skin(G, k); y, c = S[h][0], S[cu][0]; n2 = kit.vertex_normals(c, t); a = np.einsum("nk,nkj->nj", b, c[t[f]]); e = np.einsum("nk,nkj->nj", b, n2[t[f]]); e /= np.linalg.norm(e, axis=1, keepdims=True); f2, b2, d2 = kit.BVH(c, t).closest(y[cov]); a2 = np.einsum("nk,nkj->nj", b2, c[t[f2]]); e2 = np.einsum("nk,nkj->nj", b2, n2[t[f2]]); g = ((y[cov] - a2) * e2).sum(1) / np.linalg.norm(e2, axis=1); out.append((k, int((g > .0002).sum()), 1e3 * max(g.max(), 0)))
        # the visible end of the cuff itself has to lie on top of the skin, in the sculpt's pose and in every other
        vis = np.unique(p["t"][np.array(["cuff_" + sd in str(q) for q in p["isl"]])]); st = P[h]["t"]; low = []
        for x_, c_ in [(P[h]["x"], p["x"][vis])] + [(lambda S: (S[h][0], S[cu][0][vis]))(poses.skin(G, k)) for k in ALL]: low.append(int((fit.inside(c_, x_, st)[0] < 0).sum()))
        assert cov.sum() > 150, "the cuff no longer covers the wrist"; print("cuff_%s: %d cuff points, under the skin per pose: %s" % (sd, len(vis), low)); tot[sd] = out
        if show: print("cuff_%s: %d skin points covered; outside per pose: %s" % (sd, cov.sum(), "  ".join("%s %d/%.1fmm" % o for o in out)))
    return tot
if __name__ == "__main__": run()
