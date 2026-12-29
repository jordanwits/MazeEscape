"""Frees the back of the left trouser hem. While draping it had got caught inside the boot heel; here it is put outside again and settles over the heel. Everything further away stays exactly as it was."""
from tailor import *
import boots as BT, fit
import scipy.sparse as sp

if __name__ == "__main__":
    q = dict(np.load(HERE + "/cache/jeans2_caught.npz")); x = q["co"].astype(float); x0 = x.copy(); t = q["tris"]; uv = q["uv"]; pt = q["ptri"]; bx, bt, _ = BT.collider(1); B = kit.BVH(bx, bt); n = len(x)
    s, _ = fit.inside(x, bx, bt); left = (x[:, 0] > 0) & (x[:, 2] < .30); bad = left & (s < 0); print("caught: %d points, deepest %.1f mm" % (bad.sum(), -1e3 * s[bad].min()))
    # straight out from the middle of the ankle, to just outside the leather
    c = np.array([bx[(bx[:, 2] > .10) & (bx[:, 2] < .16)][:, k].mean() for k in (0, 1)]); near = cKDTree(x[bad]).query(x)[0]; k = np.nonzero(bad)[0]; d = np.c_[x[k, :2] - c, 0 * k]; d /= np.linalg.norm(d, axis=1, keepdims=True); f, b, h = B.rays(x[k] + d * .20, -d, 0, .20); x[k] += d * np.where(f >= 0, .20 - h + .0035, 0)[:, None]
    # true lengths of all threads, from the pattern
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); L = np.concatenate([np.linalg.norm(uv[pt[:, a]] - uv[pt[:, c_]], axis=1) for a, c_ in ((0, 1), (1, 2), (2, 0))]); e = np.sort(e, 1); key = e[:, 0].astype(np.int64) * n + e[:, 1]; u, i, inv = np.unique(key, return_index=True, return_inverse=True); L = np.bincount(inv, L) / np.bincount(inv); e = e[i]
    v = np.full(n, 9.); np.minimum.at(v, q["wid"], uv[:, 1]); up = v - v[left].min(); w = ss((.115 - up) / .045) * ss((.10 - near) / .05) * left; act = w > 0; m = act[e].any(1); e = e[m]; L = L[m]; ids = np.unique(e); g = np.full(n, -1); g[ids] = np.arange(len(ids)); E = g[e]; X = x[ids]; W = w[ids][:, None]; N = len(ids); cnt = np.maximum(np.bincount(E.ravel(), minlength=N), 1)[:, None]
    A = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N, N)); D = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A; edge = np.isin(ids, np.unique(q["wid"][np.nonzero(np.abs(uv[:, 1] - uv[:, 1].min()) < .004)[0]])); print("settling %d points" % N)
    for it in range(1500):
        r = X[E[:, 1]] - X[E[:, 0]]; l = np.linalg.norm(r, axis=1); c_ = (l - L) / np.maximum(l, 1e-9); c_ = np.where(c_ > 0, c_, c_ * .35)[:, None] * r * .5; o = np.stack([np.bincount(E[:, 0], c_[:, a], N) - np.bincount(E[:, 1], c_[:, a], N) for a in range(3)], 1) / cnt; X += W * o * 1.5
        soft = .22 if it < 250 else .06; y = D @ X; X += W * soft * np.where(edge[:, None], 0, y - X); X[:, 2] -= W[:, 0] * (4e-5 if it < 700 else 0)
        if it % 2 == 0: j = np.nonzero(W[:, 0] > 0)[0]; s, m_ = fit.inside(X[j], bx, bt); X[j] += m_ * np.clip(.0032 - s, 0, .004)[:, None]; X[j, 2] = np.maximum(X[j, 2], .030)          # the other leg hangs at the same height
    # what had been caught leaves no trace: check lengths, gaps and that nothing else moved
    x[ids] = X; s, _ = fit.inside(x, bx, bt); r = np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1) / L; print("now inside the boot: %d; closest %.1f mm; stretch 1%%..99%%: %.2f..%.2f, before %.2f..%.2f" % ((left & (s < 0)).sum(), 1e3 * s[left].min(), *np.percentile(r, [1, 99]), *np.percentile(np.linalg.norm(x0[e[:, 1]] - x0[e[:, 0]], axis=1) / L, [1, 99]))); mv = np.linalg.norm(x - x0, axis=1); print("moved %d points, at most %.0f mm; hem bottom at the heel %.3f (before %.3f)" % ((mv > 1e-6).sum(), 1e3 * mv.max(), x[left & (x[:, 1] > .08)][:, 2].min(), x0[left & (x0[:, 1] > .08)][:, 2].min()))
    q["co"] = x.astype(q["co"].dtype); np.savez(HERE + "/cache/jeans2.npz", **q)
