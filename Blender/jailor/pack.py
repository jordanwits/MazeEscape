"""Packs texture islands of any shape into a square. Islands are triangles in metres, so every one gets the same texel density."""
import numpy as np, cv2, time

def stamp(tris, scale, rot, pad):
    """occupancy mask of one island on the grid, and the offset that takes its rotated coordinates into that mask"""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][rot]; q = tris @ np.array([[c, s], [-s, c]]) * scale; lo = q.reshape(-1, 2).min(0) - pad; q = q - lo; w, h = np.ceil(q.reshape(-1, 2).max(0) + pad).astype(int) + 1; m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [], 1) if False else None
    p = np.round(q * 256).astype(np.int32)
    for t in p: cv2.fillConvexPoly(m, t, 1, cv2.LINE_8, 8)
    k = 2 * int(np.ceil(pad)) + 1; m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))); return m.astype(np.float32), lo

def attempt(isl, scale, G, pad):
    occ = np.zeros((G, G), np.float32); out = [None] * len(isl); area = [np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() / 2 for t in isl]; size = [np.ptp(t.reshape(-1, 2), axis=0).max() for t in isl]; F = 2 * G
    for i in sorted(range(len(isl)), key=lambda i: -(area[i] ** .5 + .5 * size[i])):
        O = np.fft.rfft2(occ, (F, F)); best = None
        for r in range(4):
            m, lo = stamp(isl[i], scale, r, pad); h, w = m.shape
            if h > G or w > G: continue
            c = np.fft.irfft2(O * np.conj(np.fft.rfft2(m, (F, F))), (F, F))[:G - h + 1, :G - w + 1] < .5
            if not c.any(): continue
            y, x = np.nonzero(c); k = np.argmin(np.maximum(y + h, 0) * 1.0 + .35 * (x + w) + .4 * y); cost = (y[k] + h) + .35 * (x[k] + w) + .4 * y[k]
            if best is None or cost < best[0]: best = (cost, y[k], x[k], r, m, lo)
        if best is None: return None
        _, y, x, r, m, lo = best; occ[y:y + m.shape[0], x:x + m.shape[1]] = np.maximum(occ[y:y + m.shape[0], x:x + m.shape[1]], m); out[i] = (r, x - lo[0], y - lo[1])
    return out, occ.mean()

def pack(isl, G=512, pad=1.2, steps=7):
    """returns scale (atlas width per metre) and per island a 2x3 matrix taking metres to 0..1 atlas coordinates"""
    a = sum(np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() / 2 for t in isl); hi = G * np.sqrt(.90 / a); lo = hi * .60; best = None
    for _ in range(steps):
        s = (lo + hi) / 2 if best else lo; r = attempt(isl, s, G, pad)
        if r: best = (s, r); lo = s
        elif best is None: lo *= .85; hi = lo * 1.3
        else: hi = s
    s, (pl, fill) = best; M = []
    for r, x, y in pl: c, q = [(1, 0), (0, 1), (-1, 0), (0, -1)][r]; M.append(np.array([[c * s, -q * s, x], [q * s, c * s, y]]) / G)
    return s / G, np.array(M), fill

def apply(M, uv): return uv @ M[:, :2].T + M[:, 2]
