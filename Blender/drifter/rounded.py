"""Small corrections by hand to cloth that has already fallen: bends that came out as sharp as a paper crease, so in the light mesh they stood out as spikes and corners.
python rounded.py [hoodie2] [hood] [jeans2]: reads cache/<name>_before2.npz (made from cache/<name>.npz the first time) and writes cache/<name>.npz, so it can be run again and again."""
from tailor import *
from surf import adjacency, untangle
import scipy.sparse as sp

def points(q, *pieces):
    """for each welded point of the cloth its place on the pattern and its piece; -1 where none of these pieces is"""
    n = len(q["co"]); uv, p = np.zeros((n, 2)), np.full(n, -1); names = [str(s) for s in q["names"]]
    for s in pieces: k = np.nonzero(q["pid"] == names.index(s))[0]; uv[q["wid"][k]] = q["uv"][k]; p[q["wid"][k]] = names.index(s)
    return uv, p
def even(x, t, w, it):
    """every point goes a share w of the way to the middle of its neighbours, it times: a crease of a few millimetres becomes a round bend, folds much wider than that stay"""
    A, B = adjacency(t, len(x)); n = np.asarray(A.sum(1)).ravel(); D = sp.diags(1 / np.maximum(n, 1)) @ A; w = np.where(np.asarray(B.sum(1)).ravel() > 0, 0, w)[:, None]; x = x.copy()
    for _ in range(it): x += w * (D @ x - x)
    return x

def hoodie2(q, x, t):
    """where the hoodie hangs over its waistband it was folded flat, 18 mm deep with a bend 3 mm round, and stood out at his sides like a fin"""
    uv, p = points(q, "front", "back"); return even(x, t, .6 * (p >= 0) * ss((.080 - uv[:, 1]) / .036) * ss((uv[:, 1] + .001) / .006), 60)
def lip(q, x, uv, p, turn=20, deep=.027):
    """his left half of the opening stood out like the lip of a funnel and met the back in a beak. For a hand's width beside the back seam the rim turns up and inwards about a line `deep` below it, and its own line runs round there without a corner"""
    from scipy.ndimage import gaussian_filter1d
    e = [q["edge|hood_%s|front" % s] for s in "lr"]; o = np.intersect1d(q["edge|hood_l|front"], q["edge|hood_l|seam"])[0]; e = [k if np.linalg.norm(q["uv"][k[0]] - q["uv"][o] * (g, 1)) < 1e-6 else k[::-1] for k, g in zip(e, (1, -1))]; P = [q["uv"][k] for k in e]; X = [x[q["wid"][k]] for k in e]; l = [arclen(k) for k in P]; g = np.arange(-.16, .16, .001); line_ = np.stack([np.where(g > 0, np.interp(g, l[0], X[0][:, j]), np.interp(-g, l[1], X[1][:, j])) for j in range(3)], 1)          # the rim from his right (-) over the seam (0) to his left (+)
    d, m = np.full(len(x), 1.), np.zeros(len(x))
    for i, s in enumerate(("hood_l", "hood_r")): k = np.nonzero(p == [str(n) for n in q["names"]].index(s))[0]; r = resample(P[i], 600); a, b = cKDTree(r).query(uv[k]); d[k] = a; m[k] = arclen(r)[b] * (1 - 2 * i)
    T = np.stack([gaussian_filter1d(np.gradient(line_[:, j]), 12) for j in range(3)], 1); T /= np.linalg.norm(T, axis=1, keepdims=True); at = lambda a: np.stack([np.interp(m, g, a[:, j]) for j in range(3)], 1)
    soft = np.stack([gaussian_filter1d(line_[:, j], 10, mode="nearest") for j in range(3)], 1) - line_; w = ss((m + .055) / .040) * ss((.105 - m) / .045); x = x + at(soft) * (w * (1 - ss(d / .034)))[:, None]
    n = np.zeros_like(line_); c = np.zeros(len(g)); k = np.nonzero((np.abs(d - deep) < .003) & (np.abs(m) < .15))[0]; j = np.clip(np.round((m[k] - g[0]) / .001).astype(int), 0, len(g) - 1); np.add.at(n, j, x[k]); np.add.at(c, j, 1); n = np.stack([np.interp(g, g[c > 0], n[c > 0, i] / c[c > 0]) for i in range(3)], 1); n = np.stack([gaussian_filter1d(n[:, i], 5) for i in range(3)], 1)          # the line it turns about
    a = np.radians(turn) * ss((m + .012) / .030) * ss((.100 - m) / .040) * ss((deep - d) / deep); r = x - at(n); ax = at(T); ax /= np.linalg.norm(ax, axis=1, keepdims=True); co, si = np.cos(a)[:, None], np.sin(a)[:, None]; r = r * co + np.cross(ax, r) * si + ax * (ax * r).sum(1)[:, None] * (1 - co); return np.where((a > 0)[:, None], at(n) + r, x)

def hood(q, x, t):
    """seen from the side the top edge met the back of the hood in a square corner, like cardboard. The edge leans inwards there and sinks a little.
    In front, where both ends are sewn to the neckline, the cloth rolled over its own seam with a step in it and a dark slit below: it lies down flat there"""
    uv, p = points(q, "hood_l", "hood_r"); o = q["uv"][np.intersect1d(q["edge|hood_l|front"], q["edge|hood_l|seam"])[0]]; d = np.minimum(np.linalg.norm(uv - o, axis=1), np.linalg.norm(uv * (-1, 1) - o, axis=1)); x = x + np.exp(-(d / .024) ** 2)[:, None] * (0, -.0085, -.0065); x = lip(q, x, uv, p)
    w = ss((.056 - uv[:, 1]) / .030) * ss((.105 - np.abs(uv[:, 0])) / .035); y = even(x, t, .6 * w, 45); h = np.load(HERE + "/cache/hoodie2.npz"); f, b, _ = kit.BVH(h["co"].astype(float), h["tris"]).closest(y); n = kit.vertex_normals(h["co"].astype(float), h["tris"]); g = lambda a: np.einsum("nk,nkj->nj", b, a[h["tris"][f]]); m = g(n); m /= np.linalg.norm(m, axis=1, keepdims=True); up = ((y - g(h["co"].astype(float))) * m).sum(1); return y + m * (np.maximum(.0022 * ss(uv[:, 1] / .006) - up, 0) * (w > 0) * (up > -.02))[:, None]
def sharp(x, t):
    """how sharply the cloth bends outwards at each point, in 1 / metres; hollows count as 0"""
    n = kit.vertex_normals(x, t); e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); d = x[e[:, 1]] - x[e[:, 0]]; k = ((n[e[:, 1]] - n[e[:, 0]]) * d).sum(1) / (d ** 2).sum(1); o = np.full(len(x), 0.)
    for i in (0, 1): np.maximum.at(o, e[:, i], k)
    return o
def jeans2(q, x, t):
    """the ends of the folds at knees and calves stuck out of the outline of the legs as little points. Denim bends no tighter than round a finger: only the crests are rounded, the folds stay about as deep and wide as they are"""
    on = ss((x[:, 2] - .20) / .05) * ss((.72 - x[:, 2]) / .08); A, _ = adjacency(t, len(x)); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; side = np.abs(kit.vertex_normals(x, t)[:, 0])
    for _ in range(60): side = D @ side
    side = ss((side - .55) / .25)
    for i in range(100):
        w = ss((sharp(x, t) - np.where(side > 0, 34 - 12 * side, 34)) / 25) * on * (side if i > 39 else 1)          # longer and more on the outer and inner side of the legs, where the outline is; in front the folds keep their edges
        for _ in range(3): w = np.maximum(w, .85 * (D @ w))
        x = even(x, t, .5 * w, 1)
    return x

if __name__ == "__main__":
    import shutil
    for n in [a for a in sys.argv[1:] if a in ("hoodie2", "hood", "jeans2")] or ["hoodie2", "hood", "jeans2"]:
        f, b = HERE + "/cache/%s.npz" % n, HERE + "/cache/%s_before2.npz" % n
        if not os.path.exists(b): shutil.copy(f, b)
        q = dict(np.load(b)); x0 = q["co"].astype(float); x = globals()[n](q, x0, q["tris"]); q["co"] = x.astype(q["co"].dtype); np.savez(f, **q); d = np.linalg.norm(x - x0, axis=1); print("%s: %d points moved, up to %.1f mm" % (n, (d > 1e-4).sum(), 1e3 * d.max()))
