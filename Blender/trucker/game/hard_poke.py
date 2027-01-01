"""check_poke.py for the hard parts only, and how far zip, buttons, belt, buckle and chain stand off the cloth, pose by pose (millimetres, negative = sunk in).   python hard_poke.py poses ... --pkl="""
import sys, pickle, numpy as np, check_poke as C
from game_base import *
import poses
kw = dict(q[2:].split("=", 1) for q in sys.argv[1:] if q[:2] == "--"); G = pickle.load(open(kw["pkl"], "rb")); P = G["parts"]; mine = {"boot", "sole", "belt", "buckle", "chain", "zip", "buttons", "cuffbuttons", "cap", "shades"}
def height(q, x, t): B = kit.BVH(x, t.astype(np.int32)); i, b, d = B.closest(q); c = np.einsum("nk,nkb->nb", b, x[t[i]]); n = kit.vertex_normals(x, t.astype(np.int32)); m = np.einsum("nk,nkb->nb", b, n[t[i]]); return 1e3 * d * np.sign(((q - c) * m).sum(1))
for k in [a for a in sys.argv[1:] if a[:2] != "--"]:
    if k != "A": r = [q for q in C.pose(G, k, .3) if set(q[1]) & mine]; print("%-7s %5.1f cm2 " % (k, sum(q[0] for q in r)) + "  ".join("%s>%s %.1f (%.2f %.2f %.2f)" % (q[1][0], q[1][1], q[0], *q[2]) for q in r[:9]), flush=True)
    X = [(p["x"], None) for p in P] if k == "A" else poses.skin(G, k); D = {p["name"]: (np.asarray(x[0], float), p["t"]) for p, x in zip(P, X)}; o = []
    for a, bs in (("zip", ("vest",)), ("buttons", ("shirt",)), ("belt", ("jeans",)), ("buckle", ("belt", "shirt")), ("chain", ("jeans",)), ("boot", ("jeans",))):
        for b in bs:
            if a in D and b in D: h = height(D[a][0], *D[b]); o.append("%s/%s %.1f %.1f %.1f" % (a, b, *np.percentile(h, (2, 50, 98))))
    print("        " + " | ".join(o), flush=True)
