"""Places the head's texture islands in its rectangle of the Skin atlas, (0,0)-(.70,1) at 4096. Islands are only shifted, scaled as a whole and turned by quarter turns."""
import os, pickle, numpy as np, cv2
R = 4096; CELL = 8; X0 = Y0 = 4; GW, GH = int((.70 * R - 2 * X0) // CELL), int((R - 2 * Y0) // CELL)
QUARTER = [(1, 0), (0, 1), (-1, 0), (0, -1)]
def want(name, uv, x3):
    """texels at full size per unit of the island's own coordinates, over 4096; the face keeps the finished texture's own scale"""
    if name[:4] == "eye_": return .060
    if name[:4] != "head": return 1.15
    a3 = np.linalg.norm(np.cross(x3[:, 1] - x3[:, 0], x3[:, 2] - x3[:, 0]), axis=1).sum(); d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; a2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum(); mm = 1e3 * np.sqrt(a3 / a2) / R; c = x3.mean((0, 1))
    if mm > .9: return mm / (.27 if c[1] < -.13 and c[2] < 1.70 else .33)          # lining of the mouth and the sockets' rims: tiny in the finished texture, painted anew here
    return 1. if mm < .3 else mm / .33
def stamp(q, r, pad):
    c, s = QUARTER[r]; q = q @ np.array([[c, s], [-s, c]]); lo = q.reshape(-1, 2).min(0) - pad; q = q - lo; w, h = np.ceil(q.reshape(-1, 2).max(0) + pad).astype(int) + 1; m = np.zeros((h, w), np.uint8)
    for t in np.round(q * 256).astype(np.int32): cv2.fillConvexPoly(m, t, 1, cv2.LINE_8, 8)
    k = 2 * int(np.ceil(pad)) + 1; return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32), lo
def attempt(I, S, pad=1.0):
    f = R * S / CELL; Q = [q * f for q in I]; F = (GH * 2, GW * 2); occ = np.zeros((GH, GW), np.float32); out = [None] * len(I); area = [np.abs(np.cross(np.c_[t[:, 1] - t[:, 0], t[:, 0, 0] * 0], np.c_[t[:, 2] - t[:, 0], t[:, 0, 0] * 0])[:, 2]).sum() / 2 for t in Q]; size = [np.ptp(t.reshape(-1, 2), axis=0).max() for t in Q]
    for i in sorted(range(len(I)), key=lambda i: -(area[i] ** .5 + .5 * size[i])):
        O = np.fft.rfft2(occ, F); best = None
        for r in range(4):
            m, lo = stamp(Q[i], r, pad); h, w = m.shape
            if h > GH or w > GW: continue
            c = np.fft.irfft2(O * np.conj(np.fft.rfft2(m, F)), F)[:GH - h + 1, :GW - w + 1] < .5; y, x = np.nonzero(c)
            if not len(y): continue
            v = np.maximum(y + h, 0) + .3 * (x + w) + .4 * y; k = v.argmin()
            if best is None or v[k] < best[0]: best = (v[k], y[k], x[k], r, m, lo)
        if best is None: return None
        _, y, x, r, m, lo = best; s = occ[y:y + m.shape[0], x:x + m.shape[1]]; np.maximum(s, m, out=s); c, q = QUARTER[r]; A = np.array([[c * f, -q * f, x - lo[0]], [q * f, c * f, y - lo[1]]]) * CELL; A[:, 2] += (X0, Y0); out[i] = A / R
    return np.array(out), occ.mean()
def layout(P, cache):
    tr, wt = {}, {}
    for p in P:
        for k in np.unique(p["isl"]):
            m = p["isl"] == k
            if str(k) not in tr: tr[str(k)] = p["uv"][m]; wt[str(k)] = want(str(k), p["uv"][m], p["x"][p["t"][m]])
    names = list(tr); I = [tr[k] * wt[k] for k in names]; sig = [(n, len(i), round(float(np.abs(i).sum()), 5)) for n, i in zip(names, I)]; old = pickle.load(open(cache, "rb")) if os.path.exists(cache) else None
    if old and old[0] == sig: S, M, fill = old[1:]
    else:
        a = sum(np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])).sum() / 2 for t in I); hi = np.sqrt(.92 * .7 / a); lo = hi * .55; best = None
        for _ in range(8):
            s = (lo + hi) / 2 if best else lo; r = attempt(I, s)
            if r: best = (s,) + r; lo = s
            elif best is None: hi = lo; lo *= .8
            else: hi = s
        S, M, fill = best; pickle.dump((sig, S, M, fill), open(cache, "wb"))
    print("  atlas: %d islands, rectangle %.0f %% used, the face at %.2f of the finished texture's scale" % (len(names), 100 * fill, S)); M = {n: m @ np.diag([wt[n], wt[n], 1.]) for n, m in zip(names, M)}
    for p in P:
        p["auv"] = np.zeros_like(p["uv"], float)
        for k in np.unique(p["isl"]): m = p["isl"] == k; p["auv"][m] = p["uv"][m] @ M[str(k)][:, :2].T + M[str(k)][:, 2]
    return M
