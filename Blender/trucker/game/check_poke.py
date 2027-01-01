"""Finds every place where something that belongs underneath shows through what covers it: per pose, from 36 directions, on a 4 mm grid.
A ray that meets the lower layer first and the covering one, facing the same way, less than 12 mm behind it has found one.   check_poke.py [poses] [--least=0.3 cm2]"""
import pickle, sys, numpy as np
import os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)) + q for q in ('', '/..', '/../kit')]
from tailor import *
import poses; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/')
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ALL = ["idle", "walk", "run", "crouch", "swing", "stand", "carry", "reach"] + ["stand:%s:%s" % (k, f) for k in ("crouch", "swing") for f in (.25, .5, .75)]          # and half way between two poses, where the shapes are only partly on
RANK = {"eye_l": 0, "eye_r": 0, "teeth_u": 0, "teeth_l": 0, "gums_u": 0, "gums_l": 0, "tongue": 0, "head": 1, "hand_l": 1, "hand_r": 1, "undershirt": 2, "boot": 2, "sole": 2, "jeans": 4, "shirt": 3, "sleeve_l": 5, "sleeve_r": 5, "belt": 5, "buttons": 6, "cuffbuttons": 6, "buckle": 7, "chain": 7, "vest": 8, "zip": 8.5, "hair_under": 9, "hair_beard": 9.5, "hair_head": 9.5, "lashes": 9, "shades": 9.7, "cap": 10}
SKIP = {("head", "hair_under"), ("head", "hair_beard"), ("head", "hair_head"), ("hair_under", "hair_beard"), ("hair_under", "hair_head"), ("hair_beard", "hair_head"), ("eye_l", "head"), ("eye_r", "head"), ("eye_l", "lashes"), ("eye_r", "lashes"), ("head", "lashes"), ("boot", "sole"), ("sole", "boot"), ("vest", "zip"), ("shirt", "buttons"), ("sleeve_l", "cuffbuttons"), ("sleeve_r", "cuffbuttons"), ("belt", "buckle"), ("head", "shades"),
        ("hair_head", "shades"), ("shirt", "hair_beard"), ("shirt", "hair_under"), ("vest", "hair_beard"), ("vest", "hair_under"), ("zip", "hair_beard"), ("zip", "hair_under"), ("undershirt", "hair_beard"), ("undershirt", "hair_under")}          # a beard lies where it likes
def rays(X, T, N, nm, step=.004):
    b = kit.BVH(X, T); lo, hi = X.min(0) - .01, X.max(0) + .01; c = (lo + hi) / 2; R = np.linalg.norm(hi - lo) / 2; g = np.arange(-R, R, step)
    for e in (.05, -.35, .55):
        for a in np.arange(12) * 2 * np.pi / 12 + (.13 if e > 0 else 0):
            d = np.array([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)]); r = np.array([np.cos(a), np.sin(a), 0]); u = np.cross(r, d); U, V = np.meshgrid(g, g); O = c + U.reshape(-1, 1) * r + V.reshape(-1, 1) * u - 3 * d; p = (X - c) @ np.stack([r, u], 1); keep = cKDTree(p).query(O @ np.stack([r, u], 1) - c @ np.stack([r, u], 1), distance_upper_bound=.02)[0] < .02; O = O[keep]
            f, _, s = b.rays(O, np.repeat(d[None], len(O), 0), 0, 6.); h = f >= 0; O, f, s = O[h], f[h], s[h]; f2, _, s2 = b.rays(O + d * (s[:, None] + 2e-5), np.repeat(d[None], len(O), 0), 0, .012); m = (f2 >= 0) & ((N[f] @ d) < 0) & ((N[np.maximum(f2, 0)] @ d) < 0); yield f[m], f2[m], (O + d * s[:, None])[m]
def pose(G, k, least=.3):
    S = poses.skin(G, k); P = G["parts"]; X, T, nm, o = [], [], [], 0
    for i, (p, (x, _)) in enumerate(zip(P, S)): X.append(x); T.append(p["t"] + o); o += len(x); nm += [i] * len(p["t"])
    X = np.concatenate(X).astype(float); T = np.concatenate(T); nm = np.array(nm); N = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); name = [p["name"] for p in P]; Q = {}
    for f, f2, x in rays(X, T, N, nm):
        a, b = nm[f], nm[f2]
        for i, j in set(zip(a.tolist(), b.tolist())):
            na, nb = name[i], name[j]; ba, bb = na.split(".")[0], nb.split(".")[0]
            if na.endswith(".rim") or nb.endswith(".rim"): continue
            if ba == bb: bad = na.endswith(".in") and not nb.endswith(".in")
            elif na.endswith(".in") or nb.endswith(".in"): bad = na.endswith(".in") and RANK.get(ba, 0) <= RANK.get(bb, 0) and (ba, bb) not in SKIP
            elif "frays" in (ba, bb): bad = False          # loose threads hang where they like
            else: bad = RANK[na if na in RANK else ba] < RANK[nb if nb in RANK else bb] and (ba, bb) not in SKIP
            if bad: Q.setdefault((na, nb), []).append(x[(a == i) & (b == j)])
    out = []
    for q, v in Q.items():          # the same spot is seen from several sides: count what a 4 mm lattice in space says
        v = np.concatenate(v); c = np.unique(np.round(v / .004).astype(int), axis=0) * .004; e = cKDTree(c).query_pairs(.013 - 1e-9, output_type="ndarray"); k = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(c), len(c))), directed=False)[1]          # the same groups as growing them one by one, in a moment instead of minutes
        for g in range(k.max() + 1):
            ar = (k == g).sum() * .16
            if ar >= least: out.append((ar, q, c[k == g].mean(0)))
    return sorted(out, key=lambda r: -r[0])
if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if q[:2] != "--"]; kw = dict(q[2:].split("=") for q in sys.argv[1:] if q[:2] == "--"); G = pickle.load(open(kw.get("pkl") or __import__("os").environ.get("TRUCKER_PKL") or HERE + "/cache/game.pkl", "rb")); tot = 0; n = 0
    for k in a or ALL:
        r = pose(G, k, float(kw.get("least", .3))); tot += sum(q[0] for q in r); n += len(r); print("%-7s %5.1f cm2 " % (k, sum(q[0] for q in r)) + "  ".join("%s>%s %.1f (%.2f %.2f %.2f)" % (q[1][0], q[1][1], q[0], *q[2]) for q in r[:7]), flush=True)
    print("ALL %.1f cm2 in %d places" % (tot, n))
