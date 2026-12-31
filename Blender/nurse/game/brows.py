"""A tense brow for a picture. The rig has mouth shapes only, so this moves the skin of the finished mesh by a few millimetres and changes nothing in the character itself. Needs numpy only, Blender uses it too."""
import numpy as np
from mixing import normals
def tense(G, a):
    """copy of G with the brows drawn down and together by a (0..1); everything is measured from the eyeballs, so it fits whatever head comes later"""
    if not a: return G
    P = []; E = [p["xt"].mean(0) + (0, .012, 0) for p in G["parts"] if p["name"] == "eye"]; E = {np.sign(e[0]): e for e in E}
    for p in G["parts"]:
        if p["name"] == "head":
            q = dict(p)
            for k, n in (("x", "n"), ("xt", "nt")):
                x = p[k].astype(float); d = np.zeros_like(x)
                for s, e in E.items():
                    u, v = (x[:, 0] - e[0]) * s * 1e3, (x[:, 2] - e[2]) * 1e3; on = 1 / (1 + np.exp((x[:, 1] - e[1]) / .004)); g = lambda u0, v0, ru, rl, rh: np.exp(-((u - u0) / ru) ** 2 - ((v - v0) / np.where(v < v0, rl, rh)) ** 2) * on          # rl reaches down to the lid, rh up the forehead
                    inn, mid, out, lid = g(-17, 19, 11, 7, 15), g(-3, 21, 12, 7, 15), g(20, 21, 10, 7, 14), g(0, 9, 16, 4, 5); d[:, 2] += -2.9 * inn - 2.0 * mid + .5 * out - .5 * lid; d[:, 0] += s * (-1.7 * inn - .7 * mid); d[:, 1] += -.9 * inn - .4 * mid
                y = x + d * a * 1e-3; m = p[n] + normals(y, p["t"]) - normals(x, p["t"]); q[k] = y; q[n] = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
            p = q
        P.append(p)
    return dict(G, parts=P)
