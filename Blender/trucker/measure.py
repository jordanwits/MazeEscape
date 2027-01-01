"""His measurements in the A-pose and the standing pose, for the pattern pieces.   python measure.py"""
from tailor import *
import stance
from scipy.spatial import ConvexHull
man = Mannequin(boots=0); W = man.W; arm = W[:, [i for i, n in enumerate(NAMES) if "Arm" in n or "Hand" in n]].sum(1)
def ring(x, p, n, sel):
    """girth of the slice through p with normal n, points sel only"""
    n = np.array(n, float) / np.linalg.norm(n); t = man.t[sel[man.t].all(1)]; d = (x - p) @ n; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); a, b = d[e[:, 0]], d[e[:, 1]]; k = a * b < 0; q = x[e[k, 0]] + (x[e[k, 1]] - x[e[k, 0]]) * (a[k] / (a[k] - b[k]))[:, None]
    u = np.cross(n, (0, 1, 0) if abs(n[1]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(n, u); h = np.c_[(q - p) @ u, (q - p) @ v]; h = h[ConvexHull(h).vertices]; return np.linalg.norm(h - np.roll(h, 1, 0), axis=1).sum(), q
P = pose(); x = man.at(P); H = {k[10:]: v for k, v in P.heads.items()}; tr = arm < .5
for n, z in (("neck base", 1.545), ("neck", 1.59), ("chest under the arms", 1.38), ("ribs", 1.28), ("belly", 1.13), ("under the belly", 1.02), ("hips", .96), ("seat", .92)): g, q = ring(x, np.array([0, 0, z]), (0, 0, 1), tr); print("%-22s z %.2f girth %.3f  x %.3f..%.3f  y %.3f..%.3f" % (n, z, g, q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()))
for zf, zb in ((.985, 1.075), (.97, 1.06), (1.0, 1.07)):          # the belt runs under the belly in front and over the hips behind
    yf, yb = -.19, .15; n = np.cross((1, 0, 0), np.array([0, yb - yf, zb - zf])); g, q = ring(x, np.array([0, yf, zf]), n, tr); print("belt line front z %.3f back z %.3f girth %.3f  y %.3f..%.3f, half width %.3f" % (zf, zb, g, q[:, 1].min(), q[:, 1].max(), q[:, 0].max()))
for s in ("Left",):
    leg = W[:, [IX[s + "UpLeg"], IX[s + "Leg"], IX[s + "Foot"]]].sum(1) > .5; leg &= x[:, 0] > 0
    for n, z in (("thigh top", .84), ("thigh", .75), ("knee", .52), ("calf", .38), ("ankle", .14)): g, q = ring(x, np.array([H[s + "Leg"][0], 0, z]), (0, 0, 1), leg); print("%-22s z %.2f girth %.3f  x %.3f..%.3f  y %.3f..%.3f" % (n, z, g, q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()))
    a = H[s + "ForeArm"] - H[s + "Arm"]; f = H[s + "Hand"] - H[s + "ForeArm"]; am = (arm > .5) & (x[:, 0] > 0)
    for n, p, d in (("upper arm", H[s + "Arm"] + .45 * a, a), ("elbow", H[s + "ForeArm"], a + f), ("forearm", H[s + "ForeArm"] + .3 * f, f), ("wrist", H[s + "Hand"] - .06 * f, f)): g, q = ring(x, p, d, am); print("%-22s at %s girth %.3f" % (n, p.round(3), g))
b = x[tr & (np.abs(x[:, 0]) < .01) & (x[:, 1] < 0)]; print("profile in front, y at z:", {z: round(float(b[np.abs(b[:, 2] - z) < .012][:, 1].min()), 3) for z in (.90, .95, 1.0, 1.05, 1.10, 1.15, 1.2, 1.3, 1.4, 1.5)}); b = x[tr & (np.abs(x[:, 0]) < .01) & (x[:, 1] > 0)]; print("behind:", {z: round(float(b[np.abs(b[:, 2] - z) < .012][:, 1].max()), 3) for z in (.90, .95, 1.0, 1.05, 1.10, 1.2, 1.3, 1.4, 1.5)})
print("joints A-pose", {k: H[k].round(3).tolist() for k in ("LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "Neck", "Head")}); cr = x[(np.abs(x[:, 0]) < .012) & (np.abs(x[:, 1]) < .05) & (x[:, 2] < 1.0) & tr]; print("crotch z %.3f" % cr[:, 2].min()); Q = stance.pose().heads; print("standing", {k: Q["mixamorig:" + k].round(3).tolist() for k in ("LeftArm", "LeftForeArm", "LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head")})
