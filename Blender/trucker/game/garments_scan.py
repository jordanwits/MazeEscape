"""tries settings of the weights: cm2 of a lower layer that stand outside the one above it, per pose, and how far the cloth is stretched (99th percentile).  python garments_scan.py "HOLE=.5;PIT=.08" "..." """
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import garments_parts as GP; from garments_parts import *
USE = ["idle", "walk3", "run", "run3", "crouch", "sneak", "side", "swing", "swing3", "reach"]
def out(X, t, Y, u, near=.06, deep=.0005):
    c = X[t].mean(1); f, b, d = kit.BVH(Y, u).closest(c); vn = kit.vertex_normals(Y, u); m = unit(np.einsum("nk,nkj->nj", b, vn[u[f]])); r = ((c - np.einsum("nk,nkj->nj", b, Y[u[f]])) * m).sum(1); a = np.linalg.norm(np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]), axis=1) / 2 * 1e4; return a[(r > deep) & (r > .70 * d) & (d < near)].sum()
if __name__ == "__main__":
    PA, PT = a_pose(), t_pose(); D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; mv = Moves(PA, PT, USE); S, V, J = D["shirt"], D["vest"], D["jeans"]; body = S.t[~np.isin(S.fp, [i for i, n in enumerate(S.names) if n.startswith(ARMS + ("collar",))])]; E = {n: np.linalg.norm(C.x[C.t] - C.x[C.t[:, [1, 2, 0]]], axis=2) for n, C in D.items()}; q = np.load(ROOT + "/cache/final/belt_leather.npz"); gx, gt = q["co"].astype(float), q["tris"]; hips = J.t[J.x[J.t][:, :, 2].mean(1) < 1.05]
    print("jeans out of vest/shirt/belt, shirt out of vest, stretch of shirt/vest/jeans")
    for s in sys.argv[1:] or [""]:
        old = {k: getattr(GP, k) for k in (q.split("=", 1)[0] for q in s.split(";") if q)}
        for q in s.split(";"):
            if q: k, v = q.split("=", 1); setattr(GP, k, eval(v))
        W = weights(D, PA)[0]; W["belt"] = limit(near_on(gx, J.x, J.t, W["jeans"])[0]); R = {n: mv.rest(D[n].x if n != "belt" else gx, W[n]) for n in W}; o = []; tot = np.zeros(4)
        for k, p in enumerate(USE): X = {n: mv.go(R[n], W[n], k) for n in W}; a = np.array([out(X["jeans"], hips, X["vest"], V.t), out(X["jeans"], hips, X["shirt"], body), out(X["jeans"], hips, X["belt"], gt), out(X["shirt"], body, X["vest"], V.t)]); tot += a; e = [np.percentile(np.linalg.norm(X[n][D[n].t] - X[n][D[n].t[:, [1, 2, 0]]], axis=2) / E[n], 99) for n in ("shirt", "vest", "jeans")]; o.append("%s %.0f/%.0f/%.0f %.0f x%.1f/%.1f/%.1f" % (p, *a, *e))
        print(s or "as it is", "| all %.0f/%.0f/%.0f %.0f |" % tuple(tot), "  ".join(o), flush=True); [setattr(GP, k, v) for k, v in old.items()]
