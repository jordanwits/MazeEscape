"""The loose threads as real yarn for the high-poly sculpt: exactly the threads of the picture in fringe.py, laid through the strips the game mesh carries.
from fray_hi import build; build(game mesh) -> points, triangles"""
import numpy as np
import fringe as FG
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

def tubes(P, U, R, sides=6):
    """a tube round each path; P, U, R: lists of points, of 'up' directions and of radii"""
    V, F, o = [], [], 0; a = np.arange(sides) * 2 * np.pi / sides; ca, sa = np.cos(a)[None, :, None], np.sin(a)[None, :, None]; s = np.arange(sides); s1 = (s + 1) % sides
    for p, u, r in zip(P, U, R):
        n = len(p); t = unit(np.gradient(p, axis=0)); b = unit(np.cross(t, u)); w = np.cross(b, t); v = (p[:, None] + r[:, None, None] * (ca * w[:, None] + sa * b[:, None])).reshape(-1, 3); k = (np.arange(n - 1) * sides)[:, None]
        F.append(np.concatenate([np.stack([k + s, k + s1, k + s1 + sides], -1).reshape(-1, 3), np.stack([k + s, k + s1 + sides, k + s + sides], -1).reshape(-1, 3), np.c_[np.full(sides, n * sides), s1, s], np.c_[np.full(sides, n * sides + 1), (n - 1) * sides + s, (n - 1) * sides + s1]]) + o); V += [v, p[:1] - t[:1] * r[0] * .5, p[-1:] + t[-1:] * r[-1] * .8]; o += n * sides + 2
    return np.concatenate(V), np.concatenate(F)

def fine(p, r, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / step)) + 1, 2)); return np.stack([np.interp(q, s, p[:, k]) for k in (0, 1)], 1), np.interp(q, s, r)

def build(G, key="x", sides=6):
    D = {}
    for k, T in FG.drawings().items():
        z = np.random.default_rng(3).permutation(len(T)) / max(len(T), 1) * .0006; D[k] = [(p + FG.AT[k][:2], r, z_) for (p, r, _, _), z_ in ((t, z_) for t, z_ in zip(T, z))]          # the same order in which the picture lays one over the other
    P, U, R = [], [], []
    for part in G["parts"]:
        if part["name"] != "frays": continue
        x, n, t, uv = np.asarray(part[key], float), np.asarray(part["n" if key == "x" else "nt"], float), part["t"], part["uv"] / FG.DENS; q = uv.reshape(-1, 6); u0, u1 = uv[..., 0].min(1), uv[..., 0].max(1); run = np.zeros(len(t), int); run[1:] = np.cumsum((np.abs(u0[1:] - u0[:-1]) > 1e-7) | (np.abs(u1[1:] - u1[:-1]) > 1e-7) | (uv[1:, :, 1].min(1) < uv[:-1, :, 1].min(1) - 1e-6))
        for g in np.unique(run):
            f = np.nonzero(run == g)[0]; lo, hi = uv[f].reshape(-1, 2).min(0), uv[f].reshape(-1, 2).max(0); mid = (lo + hi) / 2; k = next(k for k, (a, b, w, h) in FG.AT.items() if a - 1e-4 <= mid[0] <= a + w + 1e-4 and b - 1e-4 <= mid[1] <= b + h + 1e-4); a = uv[f, 0]; e1, e2 = uv[f, 1] - a, uv[f, 2] - a; det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; up = unit(n[t[f]].mean(1)); face = np.cross(x[t[f, 1]] - x[t[f, 0]], x[t[f, 2]] - x[t[f, 0]]); up = np.where(((unit(face) * up).sum(1) < 0)[:, None], -unit(face), unit(face)); up = np.where((np.linalg.norm(face, axis=1) < 1e-12)[:, None], (0, 0, 1.), up)
            for p, r, z in D[k]:
                if p[:, 0].max() < lo[0] or p[:, 0].min() > hi[0] or p[:, 1].max() < lo[1] or p[:, 1].min() > hi[1]: continue
                p, r = fine(p, r, .00022); d = p[:, None] - a; w1 = (d[..., 0] * e2[:, 1] - d[..., 1] * e2[:, 0]) / det; w2 = (d[..., 1] * e1[:, 0] - d[..., 0] * e1[:, 1]) / det; m = np.minimum(np.minimum(w1, w2), 1 - w1 - w2); m[:, np.abs(det) < 1e-14] = -9; j = m.argmax(1); i = np.arange(len(p)); below = (p[:, 1] < lo[1]) & (p[:, 1] > lo[1] - .0008) & (p[:, 0] >= lo[0]) & (p[:, 0] <= hi[0]); ok = (m[i, j] > -1e-3) | below          # the root sits a little way inside the cloth
                w1, w2, j = w1[i, j], w2[i, j], j; X = x[t[f[j], 0]] * (1 - w1 - w2)[:, None] + x[t[f[j], 1]] * w1[:, None] + x[t[f[j], 2]] * w2[:, None] + up[j] * (z - .0002)
                for a_, b_ in zip(*(np.nonzero(np.diff(np.r_[False, ok, False].astype(int)) == s)[0] for s in (1, -1))):
                    if b_ - a_ < 4: continue
                    c = np.unique(np.r_[np.arange(a_, b_, 2), b_ - 1]); P.append(X[c]); U.append(up[j[c]]); R.append(np.maximum(r[c], 5e-5))
    return tubes(P, U, R, sides)

if __name__ == "__main__":
    import pickle, sys, time; t0 = time.time(); V, F = build(pickle.load(open(sys.argv[1], "rb"))); np.savez(sys.argv[2], co=V.astype(np.float32), tris=F.astype(np.int32)); print(len(V), "points", len(F), "triangles", V.min(0).round(3), V.max(0).round(3), "%.1fs" % (time.time() - t0))
