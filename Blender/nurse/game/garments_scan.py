"""tries settings of the weights: how much of the lower layers stands outside the cardigan (cm2 per pose) and how far its hem is stretched.  python garments_scan.py "REST=(.93,1.05,.025)" ... """
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import garments_parts as GP; from garments_parts import *
USE = ["idle", "walk", "walk3", "run", "run3", "crouch", "sneak", "swing", "swing3", "reach"]
def out(X, t, Y, u, near=.06):
    c = X[t].mean(1); f, b, d = kit.BVH(Y, u).closest(c); vn = kit.vertex_normals(Y, u); m = unit(np.einsum("nk,nkj->nj", b, vn[u[f]])); r = ((c - np.einsum("nk,nkj->nj", b, Y[u[f]])) * m).sum(1); a = np.linalg.norm(np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]), axis=1) / 2 * 1e4; return a[(r > .0005) & (r > .70 * d) & (d < near)].sum()
if __name__ == "__main__":
    PA, PT = a_pose(), t_pose(); D = {k: Cloth(v) for k, v in pickle.load(open(CACHE + "/garments_fit.pkl", "rb")).items()}; mv = Moves(PA, PT, USE); T, J, K = D["top"], D["trousers"], D["cardigan"]; body = K.t[~np.isin(K.fp, [i for i, n in enumerate(K.names) if n.startswith(ARMS)])]; tb = T.t[np.isin(T.fp, [0, 1])]; e0 = np.linalg.norm(K.x[body[:, [0, 1, 2]]] - K.x[body[:, [1, 2, 0]]], axis=2); low = K.x[body][:, :, 2].mean(1) < 1.02
    for s in sys.argv[1:] or [""]:
        for q in s.split(";"):
            if q: k, v = q.split("=", 1); setattr(GP, k, eval(v))
        W = weights(D, PA)[0]; R = {n: mv.rest(D[n].x, W[n]) for n in D}; o = []
        for k, p in enumerate(USE): X = {n: mv.go(R[n], W[n], k) for n in D}; e = np.linalg.norm(X["cardigan"][body[:, [0, 1, 2]]] - X["cardigan"][body[:, [1, 2, 0]]], axis=2) / e0; o.append("%s %.0f/%.0f/%.0f x%.2f" % (p, out(X["trousers"], J.t[J.x[J.t][:, :, 2].mean(1) < 1.0], X["cardigan"], body), out(X["trousers"], J.t[J.x[J.t][:, :, 2].mean(1) < 1.0], X["top"], tb), out(X["top"], tb, X["cardigan"], body), np.percentile(e[low], 99)))
        print(s, "|", "  ".join(o), flush=True)
