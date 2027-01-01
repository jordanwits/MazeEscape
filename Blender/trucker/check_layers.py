"""Finds places where one layer of clothing (or the body) goes through another, in both poses.   python check_layers.py [garment ...]      default: trousers top cardigan
1. every edge of one mesh against every triangle of the other (both ways): a clean pair has no crossing at all.  2. how much of a lower layer is seen in front of the one that should cover it, from 36 directions on a 4 mm grid (idea: ../drifter/check_poke.py)."""
from tailor import *
import stance
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def edges_of(t): e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1); return np.unique(e, axis=0)
def cross(A, B):
    """points where edges of A pierce B"""
    x, t = A; e = edges_of(t); lo, hi = B[0][np.unique(B[1])].min(0) - .01, B[0][np.unique(B[1])].max(0) + .01; k = ((x[e] > lo) & (x[e] < hi)).all(2).any(1); e = e[k]
    if not len(e): return np.zeros((0, 3))
    o = x[e[:, 0]]; d = x[e[:, 1]] - o; l = np.linalg.norm(d, axis=1); f, _, s = kit.BVH(*B).rays(o, d / l[:, None], 0, 1.); h = (f >= 0) & (s < l); return o[h] + d[h] / l[h, None] * s[h, None]
def spots(p, r=.02):
    if not len(p): return []
    e = cKDTree(p).query_pairs(r, output_type="ndarray"); k = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(p), len(p))), directed=False)[1]; return sorted([((k == g).sum(), p[k == g].mean(0)) for g in range(k.max() + 1)], key=lambda q: -q[0])
def poke(L, step=.004):
    """area (cm2, one direction) of a lower layer standing less than 12 mm in front of a higher one that faces the same way"""
    X = np.concatenate([l[1] for l in L]); o = np.cumsum([0] + [len(l[1]) for l in L]); T = np.concatenate([l[2] + k for l, k in zip(L, o)]); R = np.concatenate([np.full(len(l[2]), i) for i, l in enumerate(L)]); N = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); b = kit.BVH(X, T); c = (X.min(0) + X.max(0)) / 2; r = np.linalg.norm(X.max(0) - X.min(0)) / 2; g = np.arange(-r, r, step); Q = {}
    for e in (.05, -.35, .55):
        for a in np.arange(12) * 2 * np.pi / 12:
            d = np.array([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)]); u = np.array([np.cos(a), np.sin(a), 0]); v = np.cross(u, d); U, V = np.meshgrid(g, g); O = c + U.reshape(-1, 1) * u + V.reshape(-1, 1) * v - 3 * d; D = np.repeat(d[None], len(O), 0); f, _, s = b.rays(O, D, 0, 6.); h = f >= 0; O, f, s, D = O[h], f[h], s[h], D[h]; f2, _, s2 = b.rays(O + d * (s[:, None] + 2e-5), D, 0, .012); q = (f2 >= 0) & ((N[f] @ d) < 0) & ((N[np.maximum(f2, 0)] @ d) < 0) & (R[f] < R[np.maximum(f2, 0)])
            for i, j in set(zip(R[f[q]].tolist(), R[f2[q]].tolist())): Q.setdefault((L[i][0], L[j][0]), []).append((O + d * s[:, None])[q][(R[f[q]] == i) & (R[f2[q]] == j)])
    return {k: np.unique(np.round(np.concatenate(v) / step).astype(int), axis=0) * step for k, v in Q.items()}
if __name__ == "__main__":
    man = Mannequin(boots=0); names = sys.argv[1:] or ["trousers", "top", "cardigan"]; hand = man.W[:, [i for i, n in enumerate(NAMES) if "Hand" in n]].sum(1) > .5
    for pose_, key, P in (("A", "co", pose()), ("stand", "stand", stance.pose())):
        x = man.at(P); hd = hand[man.t].any(1); L = [("body", x, man.t[~hd])]; H = (x, man.t[hd])
        for n in names:
            q = np.load(HERE + "/cache/%s.npz" % n) if os.path.exists(HERE + "/cache/%s.npz" % n) else np.load(HERE + "/cache/%s_a.npz" % n)
            if key not in q: print("  %s has no %s" % (n, key)); continue
            y, t = q[key].astype(float), q["tris"]; pc = np.array([str(s) for s in q["names"]])[q["pid"][q["ptri"][:, 0]]] if len(q["names"]) else np.array([""] * len(t)); sl = np.char.startswith(pc, "sleeve") | np.char.startswith(pc, "cuff"); L.append((n, y, t[~sl])); sl.any() and L.append((n + ".sleeves", y, t[sl]))
        print("%s pose" % pose_, flush=True)
        for i, a in enumerate(L):
            for b in L[i + 1:]:
                if a[0].split(".")[0] == b[0].split(".")[0]:          # one garment: leave out the seam they share
                    s = cKDTree(a[1][np.intersect1d(a[2], b[2])]); p = np.concatenate([cross(a[1:], b[1:]), cross(b[1:], a[1:])]); p = p[s.query(p)[0] > .004] if len(p) else p
                else: p = np.concatenate([cross(a[1:], b[1:]), cross(b[1:], a[1:])])
                if len(p): print("  %-16s x %-16s %5d crossings  " % (a[0], b[0], len(p)) + "  ".join("%d at (%.2f %.2f %.2f)" % (k, *c) for k, c in spots(p)[:5]), flush=True)
        for a in L[1:]:
            p = np.concatenate([cross(H, a[1:]), cross(a[1:], H)])
            if len(p): print("  %-16s x %-16s %5d crossings  " % ("hands", a[0], len(p)) + "  ".join("%d at (%.2f %.2f %.2f)" % (k, *c) for k, c in spots(p)[:5]), flush=True)
        for (a, b), p in poke(L).items():
            if a.split(".")[0] != b.split(".")[0] and len(p) > 2: print("  seen: %s through %s %.1f cm2  " % (a, b, len(p) * .16) + "  ".join("%.1f at (%.2f %.2f %.2f)" % (k * .16, *c) for k, c in spots(p, .013)[:5]), flush=True)
