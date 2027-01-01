"""Joins the parts that the workers wrote (cache/head.pkl, hair.pkl, hands.pkl, garments.pkl, hard.pkl, whatever is there) to cache/game.pkl, the file rig.py, view.py and the grip tools read.
python assemble.py [names ...] [--out=file]          with names only those, for a look at one's own part. See ../GAME.md"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import numpy as np
from game_base import *
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
WHO = ("head", "hair", "hands", "garments", "hard"); GROUPS = ("Body", "Arms", "Head"); MATS = ("cloth", "skin", "hair")
def check(p, who):
    n, t = len(p["x"]), p["t"]; w = p["W"]; bad = []
    for k, s in dict(x=(n, 3), n=(n, 3), xt=(n, 3), nt=(n, 3), W=(n, len(NAMES)), t=(len(t), 3), auv=(len(t), 3, 2)).items():
        if p[k].shape != s: bad.append("%s is %s, not %s" % (k, p[k].shape, s))
        if not np.isfinite(p[k]).all(): bad.append(k + " has holes in it")
    if p["group"] not in GROUPS or p["mat"] not in MATS: bad.append("group or mat")
    if t.min() < 0 or t.max() >= n or len(np.unique(t)) != n: bad.append("triangles point outside, or points without a triangle")
    if np.abs(w.sum(1) - 1).max() > 1e-6 or (w > 1e-6).sum(1).max() > 4: bad.append("weights")
    if p["auv"].min() < 0 or p["auv"].max() > 1: bad.append("uv outside the map")
    M, tr = blend(w, PA, PT); e = np.abs(np.einsum("vij,vj->vi", M, p["xt"]) + tr - p["x"]).max()
    if e > 1e-6: bad.append("xt does not lead back to x: %.4f mm" % (e * 1e3))
    f = np.cross(p["x"][t[:, 1]] - p["x"][t[:, 0]], p["x"][t[:, 2]] - p["x"][t[:, 0]]); L = np.linalg.norm(f, axis=1); a = (f * p["n"][t].sum(1)).sum(1) < 0
    if (L < 1e-13).any(): bad.append("%d triangles without area" % (L < 1e-13).sum())
    if a.mean() > .02 and p["mat"] != "hair": bad.append("%d of %d triangles face away from their normals" % (a.sum(), len(t)))
    for b in bad: print("  WRONG %s/%s: %s" % (who, p["name"], b))
    return not bad
if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if q[:2] != "--"]; out = next((q[6:] for q in sys.argv if q.startswith("--out=")), HERE + "/cache/game.pkl"); PA, PT = a_pose(), t_pose(); parts = []; ok = True
    for w in a or WHO:
        f = HERE + "/cache/%s.pkl" % w
        if not os.path.exists(f): print("  missing: " + w); continue
        P = pickle.load(open(f, "rb")); ok &= all([check(p, w) for p in P]); parts += P; print("  %-9s %6d triangles in %s" % (w, sum(len(p["t"]) for p in P), ", ".join("%s %d" % (p["name"], len(p["t"])) for p in P)))
    pickle.dump(dict(parts=parts, **skeleton(PT)), open(out + ".tmp", "wb")); os.replace(out + ".tmp", out); print("%s: %d triangles, %s" % (out, sum(len(p["t"]) for p in parts), "all fine" if ok else "SEE ABOVE"))
