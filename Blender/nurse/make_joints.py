"""Finds the nurse's joints: every joint of the Drifter is carried over by the skin around it (same vertex numbers, see s0b_match.py). Prints the numbers for joints.py"""
import sys, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/../drifter"); import joints as J
a = np.load(H + "/../drifter/cache/base_L2.npz")["co"].astype(float); b = np.load(H + "/cache/base_L2.npz")["co"].astype(float)
def carry(p, k=None):
    """a local affine map fitted to the skin round the joint, all the way round, so a slimmer limb does not drag the joint to one side"""
    p = np.array(p, float); d = np.linalg.norm(a - p, axis=1); r = max(np.sort(d)[60] * 1.7, .010); w = np.exp(-(d / r) ** 2); i = w > 1e-3; w = np.sqrt(w[i])[:, None]; X = np.c_[a[i] - p, np.ones(i.sum())]; lam = .02 * w.sum(); X2 = np.r_[X * w, np.c_[np.eye(3) * lam * r, np.zeros((3, 1))]]; Y2 = np.r_[b[i] * w, np.eye(3) * lam * r]; return np.linalg.lstsq(X2, Y2, rcond=None)[0][3]
L = {k: ([tuple(carry(q).round(4)) for q in v] if isinstance(v, (list,)) or isinstance(v[0], tuple) else tuple(carry(v).round(4))) for k, v in J.L.items()}; C = {k: tuple((carry(v) * (0, 1, 1)).round(4)) for k, v in J.C.items()}
for n, q in (("L", L), ("C", C)):
    print(n); [print("   ", k, "=", v) for k, v in q.items()]
e = [np.load(H + "/%s/cache/base_eye_L.npz" % w)["loc"] for w in ("../drifter", ".")]; print("eye objects", e)
import pprint; open(H + "/cache/joints_raw.py", "w").write("L = dict(%s)\nC = dict(%s)\n" % (", ".join("%s=%r" % (k, [tuple(map(float, q)) for q in v] if isinstance(v, list) else tuple(map(float, v))) for k, v in L.items()), ", ".join("%s=%r" % (k, tuple(map(float, v))) for k, v in C.items())))
