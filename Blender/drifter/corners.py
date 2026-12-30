"""Makes the groove between the closed lips run out softly at both corners of the mouth, and lays the lining of the cheeks close to teeth and gums.

    python corners.py          changes cache/head_hi.npz (the first time the old file is kept as head_hi_before.npz); needs the sculpted teeth of mouth.py
    python corners.py undo     takes the change back

On the sculpt the groove stayed 3 mm deep right up to its end and stopped there like a cut, so that every light drew a black dash. Here it gets shallower over
its last centimetre and ends in a dimple. What was moved is stored in the file (key 'corners'), so the script can run again, also after others changed the head.
Afterwards: game.py, tangents, skin textures."""
import shutil
from tailor import *
from sculpt import ss
import scipy.ndimage as nd
F = HERE + "/cache/head_hi.npz"

def groove(co, t, e, sg, keep=.40, reach=.0095):
    """how far each point near the corner e moves: outwards, by a share of how deep it lies in the groove"""
    n = np.array([sg * .66, -.75, 0]); n /= np.linalg.norm(n); tg = np.array([sg * .75, .66, 0]); tg /= np.linalg.norm(tg); B = kit.BVH(co, t); u, z = np.arange(-.0150, .0101, .0005), np.arange(-.0100, .01001, .0004); U, Z = np.meshgrid(u, z, indexing="ij"); o = e + U[..., None] * tg + Z[..., None] * np.array([0, 0, 1.]) + n * .03; d = B.rays(o.reshape(-1, 3), np.tile(-n, (U.size, 1)), 0, .08)[2].reshape(U.shape) - .03          # depth of the skin as seen from outside
    up, lo = d[:, (z > .0062) & (z < .0080)].mean(1), d[:, (z < -.0062) & (z > -.0080)].mean(1); up, lo = (nd.gaussian_filter1d(q, 3, mode="nearest") for q in (up, lo)); ref = lambda a, b: np.interp(a, u, lo) + (np.interp(a, u, up) - np.interp(a, u, lo)) * np.clip((b + .0071) / .0142, 0, 1)          # the skin as it would run without a groove
    deep = np.maximum(d - ref(U, Z), 0)[:, np.abs(z) < .0045].max(1); deep = nd.gaussian_filter1d(deep, 1.5, mode="nearest"); q = co - e; a, b, c = q @ tg, q[:, 2], -(q @ n); m = (np.abs(b) < .0095) & (a > u[0]) & (a < u[-1]) & (c < .030); h = c - ref(a, b); D = np.interp(a, u, deep)
    s = np.where(h > D, D * (1 - ss((h - D) / .013)), np.maximum(h, 0)) * (1 - keep) * ss((a + reach) / reach) * (1 - ss((a - .004) / .005)) * (1 - ss((np.abs(b) - .0050) / .0040)); w = np.exp(-(np.maximum(-a - .0002, 0) / .0009) ** 2 - (np.maximum(a - .0010, 0) / .0022) ** 2 - (b / .0024) ** 2) * (h < D + .0012) * m; return np.outer(np.where(m, s, 0), n), w, dict(depth=deep[np.searchsorted(u, [-.0105, -.007, -.004, -.0015, 0, .0015, .003]) - 0] * 1e3)

def soften(co, t, w, times=14):
    """rounds the bottom of the dimple where the lips no longer meet"""
    import scipy.sparse as sp
    k = np.nonzero((w[t] > .01).any(1))[0]; e = np.concatenate([t[k][:, [0, 1]], t[k][:, [1, 2]], t[k][:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(co),) * 2).tocsr(); A.data[:] = 1; g = np.asarray(A.sum(1)).ravel(); i = np.nonzero((w > .01) & (g > 2))[0]; x = co.copy()
    for _ in range(times): x[i] += (A[i] @ x / g[i, None] - x[i]) * (.6 * w[i])[:, None]
    return x

def untangle(co, t, e, sg, inside):
    """near the corner e the lips ran through each other, on his left by a whole millimetre, and the fold behind it was sharp as a cut: opened, that became a small black pit. Both lips
    go back to where they just press together, then the fold is rounded off; it lies inside, on the closed face nothing of it can be seen"""
    q = (co - e) * (sg, 1, 1); m = (np.abs(q[:, 2]) < .0065) & (q[:, 0] > -.0120) & (q[:, 0] < .0040) & (q[:, 1] > -.0070) & (q[:, 1] < .0120); T = t[m[t].any(1)]; B = kit.BVH(co, T); n = kit.vertex_normals(co, t); nn = np.cross(co[T[:, 1]] - co[T[:, 0]], co[T[:, 2]] - co[T[:, 0]]); nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-15); x = co.copy(); deep = 0
    for way in (1, -1):
        i = np.nonzero(m & (n[:, 2] * way < -.12))[0]; k, _, r = B.rays(co[i] + (0, 0, way * 1e-5), np.tile([0, 0, float(way)], (len(i), 1)), 0, .0025); h = np.where((k >= 0) & (nn[np.maximum(k, 0), 2] * way > .1), r, 0); deep = max(deep, h.max()); x[i, 2] += way * np.maximum(h / 2 - 1e-4, 0) * ss((q[i, 0] + .0120) / .0030)
    w = np.zeros(len(co)); w[inside] = 1.; w *= ss((q[:, 0] + .0105) / .0030) * ss((-q[:, 0] - .0012) / .0014) * ss((q[:, 1] + .0016) / .0014) * (1 - ss((np.abs(q[:, 2] - .0008) - .0030) / .0030)) * (1 - ss((q[:, 1] - .0065) / .0035)); return soften(x, t, w, 500), deep

def snug(X, off=.0016):
    """where a point of the mouth's lining (A-pose) belongs: the cheeks lie close along teeth and gums. The bag the head came with is a centimetre too wide: beside the side teeth
    one looked into a deep black slot, and hardly any light reached its walls. Behind the last teeth it narrows to the width of the throat. Roof and floor, hidden by palate and tongue, stay"""
    from scipy.spatial import ConvexHull
    te, gu, to = (np.load(HERE + "/cache/hi_%s.npz" % k)["co"] for k in ("teeth", "gums", "tongue")); a = np.abs(gu[:, 0]); gu = gu[(gu[:, 2] > 1.6455) & (gu[:, 2] < 1.6705) & (a < np.where(gu[:, 2] > 1.6585, .0350, .0325))]; B = np.concatenate([te, gu, to[to[:, 2] > 1.6475]]); ys, zs = np.arange(-.152, -.0549, .001), np.arange(1.6460, 1.67051, .0005); w = np.zeros((len(ys), len(zs)))          # half the width between the cheeks, by depth and height
    for i, y in enumerate(ys):
        q = np.abs(B[np.abs(B[:, 1] - min(y, -.1000)) < .0012][:, [0, 2]]); q = np.concatenate([q, [(0, 1.640), (0, 1.676)]]); q = q[ConvexHull(q).vertices]; o = np.argsort(q[:, 1]); q = q[o]; e = [ConvexHull(q).equations][0]; e = e[e[:, 0] > 1e-6]; w[i] = np.min((-e[:, 2] - e[:, 1] * zs[:, None]) / e[:, 0], axis=1) * (1 - .15 * ss((y + .098) / .009))
    w = nd.gaussian_filter(w, (2.2, 2), mode="nearest") + off; x, y, z = X.T; t = nd.map_coordinates(w, [(y - ys[0]) / .001, (np.clip(z, zs[0], zs[-1]) - zs[0]) / .0005], order=1, mode="nearest") + 1.1 * (np.maximum(z - 1.6710, 0) + np.maximum(1.6460 - z, 0)); k = .0007; a = np.abs(x); r = a - k * np.logaddexp(0, (a - t) / k); o = X.copy(); o[:, 0] = np.sign(x) * (a + (r - a) * ss((y + .1465) / .0105)); return o

if __name__ == "__main__":
    d = dict(np.load(F)); co = d["co"].astype(float); t = d["tris"]
    if "corners" in d: co = co - d.pop("corners")
    elif not os.path.exists(F[:-4] + "_before.npz"): shutil.copy(F, F[:-4] + "_before.npz")
    if sys.argv[1:] != ["undo"]:
        import skin as SK
        SL = SK.traces()["slit"] if "corners" not in np.load(F).files else None
        P = np.load(HERE + "/cache/lips_at.npz")["slit"] if SL is None else SL; np.savez(HERE + "/cache/lips_at.npz", slit=P); S = P[np.argsort(P[:, 0])]; x = co.copy()
        for e, sg in ((S[0], -1), (S[-1], 1)):
            v, w, info = groove(co, t, e, sg); y = soften(x + v, t, w); print("%s corner: groove 10, 7, 4, 1.5, 0 mm before its end and 1.5, 3 mm behind it was %s mm deep, now %s" % ("left" if sg > 0 else "right", info["depth"].round(1), groove(y, t, e, sg)[2]["depth"].round(1))); x = y
        n0 = np.load(HERE + "/cache/base_L0.npz")["total"]; b = np.load(HERE + "/cache/bag_faces.npz")["faces"]; q3 = np.load(HERE + "/cache/base_L3.npz")["loops"].reshape(-1, 4); n0 = np.where(n0 == 4, 64, 48); first = np.r_[0, np.cumsum(n0)]; g = np.full(q3.max() + 1, -1); g[d["idx"]] = np.arange(len(d["idx"])); i = g[np.unique(np.concatenate([q3[first[k]:first[k] + n0[k]].ravel() for k in b]))]; i = i[i >= 0]          # the finest points of the mouth's lining
        for e, sg in ((S[0], -1), (S[-1], 1)): x, h = untangle(x, t, e, sg, i); print("%s corner: the lips ran %.2f mm through each other" % ("left" if sg > 0 else "right", h * 1e3))
        P = pose(); W = weights_for(x[i]); X = P.skin(x[i], W); v = snug(X) - X; x[i] += np.linalg.solve(np.einsum("vb,bij->vij", W, P.A), v[..., None])[..., 0]; print("lining: %d of %d points moved towards teeth and gums, at most %.1f mm" % ((np.linalg.norm(v, axis=1) > 1e-4).sum(), len(i), 1e3 * np.linalg.norm(v, axis=1).max()))
        d["corners"] = (x - co).astype(np.float32); co = co + d["corners"]; print("moved %d points, at most %.2f mm" % ((np.linalg.norm(d["corners"], axis=1) > 1e-6).sum(), 1e3 * np.linalg.norm(d["corners"], axis=1).max()))
    d["co"] = co; np.savez(F + ".tmp.npz", **d); os.replace(F + ".tmp.npz", F)
    for k in ("ao_head", "ao_head_key"):          # the occlusion of the old shape: its key does not see this change, bake.py would go on using it
        if os.path.exists(HERE + "/cache/%s.npy" % k): os.remove(HERE + "/cache/%s.npy" % k)
