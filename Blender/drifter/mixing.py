"""Mixes the mouth shapes into the game mesh, the way a game engine blends them. Needs numpy only, so Blender can use it too."""
import numpy as np
SHAPES = ("Mouth_Open", "Mouth_Wide", "Mouth_Round", "Mouth_Press", "Mouth_Teeth")          # aah, ee, oo, m-b-p, s-f
def normals(x, t):
    f = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]); n = np.zeros_like(x)
    for k in range(3):
        for a in range(3): n[:, a] += np.bincount(t[:, k], f[:, a], len(x))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
def mixed(G, mix):
    """copy of G with the given mix in it, e.g. dict(Open=.5, Round=1); normals turn along"""
    mix = {k if k[:6] == "Mouth_" else "Mouth_" + k: v for k, v in (mix or {}).items() if v}
    if not mix: return G
    P = []
    for p in G["parts"]:
        if "sh" in p:
            q = dict(p)
            for a, b, n in (("x", "sh", "n"), ("xt", "sht", "nt")): y = p[a] + sum(v * p[b][k] for k, v in mix.items()); m = p[n] + normals(y, p["t"]) - normals(p[a], p["t"]); q[a] = y; q[n] = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
            p = q
        P.append(p)
    return dict(G, parts=P)
def parse(s): return {q.split("=")[0]: float(q.split("=")[1]) for q in (s or "").replace(":", "=").split(",") if "=" in q}
