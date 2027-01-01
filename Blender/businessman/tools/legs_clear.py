"""does any cloth of the trousers lie under shoes, laces or socks?   python tools/legs_clear.py"""
import os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/.."; sys.path.insert(0, H); sys.path.insert(0, H + "/kit"); import kit
t = np.load(H + "/cache/trousers.npz")
for part in ("shoes_upper", "shoes_laces", "socks_cloth"):
    q = np.load(H + "/cache/final/%s.npz" % part)
    for pose in ("co", "stand"):
        x = t[pose].astype(float); y = x[x[:, 2] < .42]; p = q[pose].astype(float); f, b, _ = kit.BVH(p, q["tris"]).closest(y); tr = q["tris"][f]; on = (p[tr] * b[..., None]).sum(1); n = np.cross(p[tr[:, 1]] - p[tr[:, 0]], p[tr[:, 2]] - p[tr[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); dd = y - on; l = np.linalg.norm(dd, axis=1); e = (dd * n).sum(1); bad = (e < -.0002) & (l < .01) & (np.abs(e) > .85 * l)
        print(part, pose, "cloth points under it: %d, deepest %.1f mm" % (bad.sum(), -1e3 * e[bad].min() if bad.any() else 0), np.round(y[bad].mean(0), 3) if bad.any() else "")
