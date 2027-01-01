"""tries settings of the weights: cm2 of a lower layer that stand outside the one above it, per pose, and how far the cloth is stretched (99th percentile).  python garments_scan.py "LAP=(.85,1.02,.85,.05,.09);PIT=.08" "..." """
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import garments_parts as GP; from garments_parts import *
USE = ["idle", "walk3", "run", "run3", "crouch", "sneak", "side", "swing", "swing3", "reach"]
def out(X, t, Y, u, near=.06, deep=.0005):
    c = X[t].mean(1); f, b, d = kit.BVH(Y, u).closest(c); vn = kit.vertex_normals(Y, u); m = unit(np.einsum("nk,nkj->nj", b, vn[u[f]])); r = ((c - np.einsum("nk,nkj->nj", b, Y[u[f]])) * m).sum(1); a = np.linalg.norm(np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]), axis=1) / 2 * 1e4; return a[(r > deep) & (r > .70 * d) & (d < near)].sum()
if __name__ == "__main__":
    PA, PT = a_pose(), t_pose(); D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; layers(D); mv = Moves(PA, PT, USE); K, S, T, J = (D[n] for n in ("jacket", "shirt", "tie", "trousers")); E = {n: np.linalg.norm(C.x[C.t] - C.x[C.t[:, [1, 2, 0]]], axis=2) for n, C in D.items()}; P = next(p for p in pickle.load(open(CACHE + "/garments.pkl", "rb")) if p["name"] == "trousers"); hips = J.t[cKDTree(P["x"][P["t"]].mean(1)).query(J.x[J.t].mean(1))[0] < 1e-6]; shell = K.t[~K.leaf]
    print("trousers out of jacket, shirt out of jacket, stretch of jacket / trousers")
    for s in sys.argv[1:] or [""]:
        old = {k: getattr(GP, k) for k in (q.split("=", 1)[0] for q in s.split(";") if q)}
        for q in s.split(";"):
            if q: k, v = q.split("=", 1); setattr(GP, k, eval(v))
        W = weights(D, PA)[0]; R = {n: mv.rest(D[n].x, W[n]) for n in W}; o = []; tot = np.zeros(2)
        for k, p in enumerate(USE): X = {n: mv.go(R[n], W[n], k) for n in W}; a = np.array([out(X["trousers"], hips, X["jacket"], shell), out(X["shirt"], S.t, X["jacket"], shell)]); tot += a; e = [np.percentile(np.linalg.norm(X[n][D[n].t] - X[n][D[n].t[:, [1, 2, 0]]], axis=2) / E[n], 99) for n in ("jacket", "trousers")]; o.append("%s %.0f %.0f x%.1f/%.1f" % (p, *a, *e))
        print(s or "as it is", "| all %.0f %.0f |" % tuple(tot), "  ".join(o), flush=True); [setattr(GP, k, v) for k, v in old.items()]
