"""how much of the jacket folds over round the armpits, per pose, for settings of the weights: cm2 of faces turned against their own smooth normal by more than 90 degrees, left + right.
python garments_fold.py "" "FADE=(.03,.20)" "PULL=(0,.1,.55);PIT=.16" """
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import garments_parts as GP; from garments_parts import *
USE = ["stand", "idle", "walk", "walk3", "run", "run3", "crouch", "sneak", "side", "carry", "swing", "swing3", "reach", "flash"]
def fold(K, W, mv, near, n0):
    """faces near the armholes: area turned over"""
    R = mv.rest(K.x, W); o = []; t = K.t[near]
    for k in range(len(mv.names)):
        X = mv.go(R, W, k); n = unit(np.einsum("vij,vj->vi", np.einsum("vb,bij->vij", W, mv.M[k] @ mv.Mi), n0)); g = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]); a = np.linalg.norm(g, axis=1); c = (g * n[t].mean(1)).sum(1) / np.maximum(a * np.linalg.norm(n[t].mean(1), axis=1), 1e-12); s = np.sign(K.x[t].mean(1)[:, 0]); o.append([(a / 2 * 1e4)[(c < .1) & (s == q)].sum() for q in (1, -1)])
    return np.array(o)
def start(use=USE):
    PA, PT = a_pose(), t_pose(); D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; layers(D); mv = Moves(PA, PT, use); mv.Mi = np.linalg.inv(mv.M0); K = D["jacket"]; seam = K.x[seam_of(K)]
    near = (cKDTree(seam).query(K.x[K.t].mean(1))[0] < .12) & ~K.leaf; return PA, D, mv, K, near, kit.vertex_normals(K.x, K.t[~K.leaf])
if __name__ == "__main__":
    PA, D, mv, K, near, n0 = start()
    print(" " * 40, " ".join("%9s" % u for u in USE))
    for s in sys.argv[1:] or [""]:
        old = {k: getattr(GP, k) for k in (q.split("=", 1)[0] for q in s.split(";") if q)}
        for q in s.split(";"):
            if q: k, v = q.split("=", 1); setattr(GP, k, eval(v))
        r = fold(K, weights(D, PA)[0]["jacket"], mv, near, n0); print("%-40s" % (s or "as it is"), " ".join("%4.1f/%4.1f" % tuple(q) for q in r), " all %.1f" % r.sum(), flush=True); [setattr(GP, k, v) for k, v in old.items()]
