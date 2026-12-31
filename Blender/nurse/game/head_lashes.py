"""Her eyelashes as cards: six curved ribbons (upper lid long and short row, lower lid; both eyes) laid through the single hairs of the finished head, and those same hairs painted on them.
Rectangle (.88,0,1,.12) of the Hair atlas."""
import os, numpy as np, cv2
from game_base import *
R = 4096; X0, Y0, SIDE = int(np.ceil(.88 * R)) + 3, 3, int(.12 * R) - 7; SETS = [("l", "up", 78), ("l", "up2", 46), ("l", "low", 44), ("r", "up", 78), ("r", "up2", 46), ("r", "low", 44)]
SHAPE = dict(up=(26, 3), up2=(20, 2), low=(20, 2)); COL = np.array([.0165, .0108, .0078]); WIDE, ROOT = dict(up=.000125, up2=.00011, low=.000062), .00045; _s = {}
def strands():
    """the lashes' middle lines out of the finished hair geometry: they are its last tubes, three points round, seven along"""
    d = np.load(HERE + "/cache/final/head_lashes.npz"); n = sum(k for _, _, k in SETS); q = d["co"][-n * 21:].astype(float).reshape(n, 7, 3, 3).mean(2); return dict(zip([a + b for a, b, _ in SETS], np.split(q, np.cumsum([k for _, _, k in SETS])[:-1])))
def ribbon(P, cols, rows):
    """surface through a row of hairs: places along the lid (metres) and points, (cols + 1, rows + 1)"""
    o = np.argsort(P[:, 0, 0]); P = P[o]; r = P[:, 0]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; g = np.linspace(-.0004, s[-1] + .0004, cols + 1); w = np.exp(-((g[:, None] - s) / .0022) ** 2); w /= w.sum(1, keepdims=True); v = P - P[:, :1]; L = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1); d = np.einsum("gk,kjc->gjc", w, v / L[:, None, None]); lm = np.array([np.max(L * np.exp(-((a - s) / .0035) ** 2)) for a in g]) * 1.04; lm = np.convolve(np.pad(lm, 2, mode="edge"), np.ones(5) / 5, "valid")
    w0 = np.exp(-((g[:, None] - s) / .0009) ** 2) + 1e-9 * np.exp(-np.abs(g[:, None] - s) / .001); c = s.copy(); W = w0; k = np.stack([(lambda b: b[0] + b[1] * a)(np.linalg.lstsq(np.c_[np.ones(len(s)), s] * np.sqrt(q)[:, None], r * np.sqrt(q)[:, None], rcond=None)[0]) for a, q in zip(g, W)])          # the lid's edge, a straight fit round every place
    t = np.linspace(0, 6, rows + 1); j = np.minimum(t.astype(int), 5); f = (t - j)[None, :, None]; return g - g[0], k[:, None] + (d[:, j] * (1 - f) + d[:, j + 1] * f) * lm[:, None, None], lm
def plan():
    """per row of lashes: its ribbon, coarse and fine, and its strip on the texture"""
    if _s: return _s
    H = strands(); y = 0; q = {}
    for k, P in H.items(): c, r = SHAPE[k[1:]]; q[k] = (ribbon(P, c, r), ribbon(P, 160, 48), P)
    wide = max(v[0][0][-1] for v in q.values()); high = sum(v[0][2].max() for v in q.values()); mm = max(wide / SIDE, high / (SIDE - 14 * 5))
    for k, v in q.items(): h = v[0][2].max() / mm; _s[k] = dict(thin=v[0], fine=v[1], P=v[2], y=y, h=h, mm=mm); y += h + 14
    return _s
def parts(head, PA, PT):
    x, t, U, n = [], [], [], 0
    for k, s in plan().items():
        g, X, lm = s["thin"]; c, r = X.shape[0], X.shape[1]; i = np.arange(c * r).reshape(c, r); a, b, d, e = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); T = np.concatenate([np.c_[a, b, d], np.c_[a, d, e]]); px = np.stack([np.tile((X0 + g / s["mm"])[:, None], (1, r)), np.tile(Y0 + s["y"] + np.linspace(0, 1, r) * s["h"], (c, 1))], -1).reshape(-1, 2) / R; x.append(X.reshape(-1, 3)); t.append(T + n); U.append(px[T]); n += c * r
    x, t, U = np.concatenate(x), np.concatenate(t).astype(np.int32), np.concatenate(U); m = np.array(__import__("face").EYE) * np.c_[np.sign(x[:, :1]), np.ones((len(x), 2))] * joints.SCALE + (0, 0, joints.LIFT); nn = unit(unit(x - m) + (0, -.6, .2)); f = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]); w = (f * nn[t].sum(1)).sum(1) < 0; t[w] = t[w][:, [0, 2, 1]]; U[w] = U[w][:, [0, 2, 1]]; W = np.zeros((len(x), len(NAMES))); W[:, IX["Head"]] = 1; return [dict(name="lashes", group="Head", mat="hair", x=x, n=nn, W=W, t=t, auv=U, uv=U, isl=np.array(["lashes"] * len(t)), kind="lashes")]
def paint(out):
    """the hairs drawn where they lie on their ribbon"""
    K = 4; n = R; A = np.zeros(((SIDE + 6) * K, (SIDE + 6) * K), np.uint8)
    for k, s in plan().items():
        g, X, lm = s["fine"]; q = X.reshape(-1, 3); uv = np.stack([np.tile((g / s["mm"])[:, None], (1, X.shape[1])), np.tile(s["y"] + np.linspace(0, 1, X.shape[1]) * s["h"], (len(g), 1))], -1).reshape(-1, 2); tr = cKDTree(q)
        for P in s["P"]:
            z = np.linspace(0, 6, 25); j = np.minimum(z.astype(int), 5); p = P[j] + (P[j + 1] - P[j]) * (z - j)[:, None]; at = uv[tr.query(p)[1]]; at[0, 1] = s["y"]; at = np.stack([np.convolve(np.pad(at[:, c], 2, mode="edge"), np.ones(5) / 5, "valid") for c in (0, 1)], 1); w = np.clip(2 * WIDE[k[1:]] / s["mm"] * (1 - .6 * (z / 6) ** 1.6), .9 if k[1:] == "low" else 1.7, None) * K          # thicker than the real hairs: the game cuts at half cover, and thinner ones are gone a step away
            for a in range(24): cv2.line(A, tuple(np.round((at[a] + 3) * K * 16).astype(int).tolist()), tuple(np.round((at[a + 1] + 3) * K * 16).astype(int).tolist()), 255, int(round(w[a])), cv2.LINE_AA, 4)
        if k[1:] == "up": g = s["fine"][0] / s["mm"]; cv2.rectangle(A, (int((g[4] + 3) * K), int((s["y"] + 3) * K)), (int((g[-5] + 3) * K), int((s["y"] + 3 + ROOT / s["mm"]) * K)), 255, -1)          # the dense dark line the upper lashes make at their roots
    a = cv2.resize(A, (SIDE + 6, SIDE + 6), interpolation=cv2.INTER_AREA)[::-1].astype(np.float32) / 255; a = np.clip(a * 1.1, 0, 1); C = np.zeros((n, n, 4), np.uint8); N = np.zeros((n, n, 3), np.uint8); M = np.zeros((n, n, 4), np.uint8); mk = np.zeros((n, n), np.uint8); x0, y1 = X0 - 3, n - (Y0 - 3); s = (slice(y1 - SIDE - 6, y1), slice(x0, x0 + SIDE + 6)); c = np.where(COL <= .0031308, 12.92 * COL, 1.055 * COL ** (1 / 2.4) - .055) * 255
    C[s] = np.dstack([np.full(a.shape, c[2]), np.full(a.shape, c[1]), np.full(a.shape, c[0]), a * 255]).round().astype(np.uint8); N[s] = (255, 128, 128); M[s] = (0, 255, 0, 115); mk[s] = 255
    for k, v in (("BaseColor", C), ("Normal", N), ("MetallicOcclusionSmoothness", M), ("mask", mk)): cv2.imwrite("%s/head_Hair_%s.png" % (out, k), v, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print("  lashes painted, %.3f mm a texel" % (1e3 * plan()["lup"]["mm"]))
