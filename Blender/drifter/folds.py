"""Folds that hang in an old, loose work jacket, put into the draped cloth: pulls from the armholes, long shallow ones below the shoulder blades,
bunching above the hem. They are drawn on the pattern, then the cloth hangs for a moment under its own weight, so they lie the way canvas falls.
Before that the deep fold along his left armhole, which swallowed the edge of the chest pocket, is let out.

    python folds.py [in] [out]          after jacket.py and wrists.py, before surf.py and game.py. Starts from cache/jacket_before2.npz if that is there, so it can run again"""
import jacket as JK
from tailor import *
from detail import Line, n2
from surf import untangle
import scipy.sparse as sp, shutil

# (points, height, half width) in metres on the back piece as one sees it from behind: u to his right, v up from the hem. A fold starts narrow where the cloth is held and grows wider and flatter on its way
BACK = [([(-.256, .432), (-.206, .352), (-.148, .262), (-.098, .172)], .0165, .0170), ([(-.300, .352), (-.258, .272), (-.222, .186), (-.206, .108)], .0125, .0150), ([(-.246, .486), (-.196, .440), (-.134, .412)], .0085, .0130), ([(-.236, .318), (-.186, .292), (-.128, .282)], .0040, .0130),
        ([(.248, .452), (.196, .384), (.150, .292), (.132, .180)], .0155, .0175), ([(.304, .346), (.254, .304), (.190, .256), (.112, .226)], .0118, .0150), ([(.296, .262), (.262, .200), (.238, .120)], .0100, .0150), ([(.246, .504), (.206, .462), (.150, .428)], .0078, .0130),
        ([(-.092, .462), (-.066, .362), (-.036, .248), (-.044, .118)], .0105, .0230), ([(.040, .446), (.062, .352), (.056, .236)], .0092, .0220),
        ([(-.236, .092), (-.138, .062), (-.036, .066), (.036, .086)], .0095, .0130), ([(.226, .112), (.140, .078), (.052, .060), (-.018, .058)], .0090, .0135), ([(-.162, .140), (-.060, .116), (.050, .122), (.106, .142)], .0068, .0140), ([(.262, .062), (.196, .046), (.128, .050)], .0046, .0100), ([(-.276, .052), (-.218, .042), (-.160, .046)], .0044, .0100)]
# on the fronts below the chest pocket, u from the front edge to the side seam
FRONT = dict(front_l=[([(.302, .352), (.252, .322), (.182, .306), (.112, .312)], .0062, .0140), ([(.304, .300), (.262, .262), (.214, .240)], .0058, .0130)], front_r=[([(.300, .346), (.256, .300), (.200, .268), (.140, .256)], .0066, .0145), ([(.262, .372), (.224, .344), (.176, .334)], .0044, .0120)])
DEEP = 1.3           # the back's folds by so much higher: seen straight from behind, with the light over one's shoulder, they still have to read
ARM = 1.0            # but not those from the armholes, the first eight: when he reaches forward they stand in his outline
FULL = .022          # so much wider than cut the back is taken while it hangs: what is too much finds its own small folds between the drawn ones
HEM = .040           # the hem itself stays where it was and what slides down bunches above it. Free to fall it hung 2 cm lower in the middle of the back than at the sides, and in the crouch walk one looked in under it at the corner, into black
HOLD = .020          # over the last two centimetres before a seam to the sleeve or the yoke's stitching folds run out

def welded(q, e): n = len(q["co"]); return np.bincount(q["wid"], e, n) / np.maximum(np.bincount(q["wid"], minlength=n), 1)
def laplace(t, n): E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)); A.data[:] = 1; return sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A

def let_out(q, x, share=.35, near=.040, far=.105):
    """his left armhole comes closer to the shape of the right one in front, where the cloth goes round the arm in one shallow bend. The patterns mirror each other, so every thread knows its partner.
    Only by `share` of the way: with more the pocket lies fully open, but when he lifts the arm (crouch walk) the wall of the fold is pulled flat while its normals still point sideways, and the armpit turns black"""
    from surf import Surf
    S = object.__new__(Surf); S.names = [str(n) for n in q["names"]]; S.co, S.t, S.uv, S.ptri, S.pid, S.wid = x, q["tris"], q["uv"], q["ptri"], q["pid"], q["wid"]; S.prep(); uv = q["uv"]; a = q["edge|front_l|arm"]; a = a[(uv[a, 1] > .372) & (uv[a, 1] < .572)]; y = x.copy(); to = np.zeros_like(x); c = np.zeros(len(x))
    for n in ("front", "sleeve", "back"):
        k = np.nonzero(q["pid"] == S.names.index(n if n == "back" else n + "_l"))[0]; r = S.at(n if n == "back" else n + "_r", uv[k] * (-1, 1))[0] * (-1, 1, 1); np.add.at(to, q["wid"][k], r); np.add.at(c, q["wid"][k], 1)
    m = c > 0; d = cKDTree(np.r_[x[q["wid"][a]], (to[q["wid"][a]].T / c[q["wid"][a]]).T]).query(x)[0]; w = share * ss((far - d) / (far - near)) * (x[:, 0] > .02) * m; y += (to / np.maximum(c, 1)[:, None] - x) * w[:, None]; print("  left armhole let out: %d points, up to %.1f mm" % ((w > .01).sum(), 1e3 * np.linalg.norm(y - x, axis=1).max())); return y

def drawn(p, L, seed):
    """height of the drawn folds at the points p of a piece"""
    r = np.random.default_rng(seed); f = np.zeros(len(p))
    for pts, A, w in L:
        ln = Line(spline(*pts), .002); d, s, out = ln(p, .09); u = np.clip(s / ln.L, 0, 1); sg = r.choice([-1, 1]); d = d * sg + .0034 * n2(p, 16, 3) + .0014 * n2(p, 48, 8); wd = w * (.72 + .62 * u) * (1 + .16 * n2(p, 21, 12)); env = ss(u / .26 + .10) * ss((1 - u) / .42) * (1 + .22 * n2(p, 14, 21)); g = np.exp(-np.abs(d / wd) ** np.where(d > 0, 1.7, 2.3)) - .52 * np.exp(-((d + 1.55 * wd) / (1.0 * wd)) ** 2) - .22 * np.exp(-((d - 1.9 * wd) / (1.3 * wd)) ** 2); f += A * env * g * (np.abs(d) < .085)
    return f

def hang(q, x, w, P, man, frames=22):
    """a moment under its own weight, with the drawn folds as the cloth's memory. Only where w > 0 may anything move"""
    g = JK.make(.0110, P); g.subdivide(np.load(HERE + "/cache/jacket_a.npz")["co"]); JK.patch_stiff(g); assert len(g.tri) == len(q["ptri"]) and (g.tri == q["ptri"]).all(), "jacket: mesh changed"
    X = x[g.wid[g.tri]]; F = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]], 2) @ np.linalg.inv(g.e); C = np.einsum("nki,nkj->nij", F, F); l, V = np.linalg.eigh(C); U = np.einsum("nij,nj,nkj->nik", V, np.sqrt(np.maximum(l, 1e-6)), V); wt = w[g.wid[g.tri]].mean(1); U[:, :, 0] *= (1 + FULL * wt)[:, None]; U[:, :, 1] *= (1 + .4 * FULL * wt)[:, None]; g.e = U @ g.e; g.area = .5 * np.abs(np.linalg.det(g.e)); g.dminv = np.linalg.inv(g.e).reshape(-1, 4)
    d = Drape(g, True, x); d.rest = kit.bend_angles(d.B, x); pin = np.nonzero(w <= 1e-3)[0]; load = lambda n: (lambda k: (k["co"], k["tris"]))(np.load(HERE + "/cache/%s.npz" % n)); co, t = man.at(P), man.t
    for a, b in (load("jeans2"), load("hoodie2")): t = np.concatenate([t, b + len(co)]); co = np.concatenate([co, a])
    sdf = kit.SDF(co, t, h=.0060, rc=.006, lo=[-.40, -.30, .84], hi=[.40, .32, 1.66]); y = d.x.copy(); dd, nn = sdf(y, True); k = (dd < .0045) & (w > 1e-3) & (dd > -.03); y[k] += nn[k] * (.0045 - dd[k])[:, None]; d.x[:] = y; d.run(frames, sdf, pin, x[pin], x[pin], np.zeros(len(pin)), gravity=9.81, damping=5, thickness=.0040, friction=.5, self_dist=.0036, max_push=.002, max_speed=1.2); d.report("hangs", sdf); return x + (d.x - x) * ss(w / .5)[:, None]

if __name__ == "__main__":
    t0 = time.time(); a = [k for k in sys.argv[1:] if k[:2] != "--"] or ["jacket", "jacket"]; f = HERE + "/cache/%s_before2.npz" % a[0]
    if a[0] == a[1] and not os.path.exists(f): shutil.copy(HERE + "/cache/%s.npz" % a[0], f)
    q = dict(np.load(f if os.path.exists(f) else HERE + "/cache/%s.npz" % a[0])); names = [str(k) for k in q["names"]]; x = q["co"].astype(float); t, uv, n = q["tris"], q["uv"], len(x); L = laplace(t, n); P = pose(); man = Mannequin(boots=0)
    x = let_out(q, x); F, B = JK.patterns(); e, w = np.zeros(len(uv)), np.zeros(len(uv)); dist = lambda p, *c: np.min([cKDTree(resample(k, 400)).query(p)[0] for k in c], 0)
    i = q["pid"] == names.index("back"); p = uv[i]; yo = .508 + .010 * np.cos(p[:, 0] / .24 * np.pi / 2 * 1.2); arm = dist(p, B.edge("arm_l"), B.edge("arm_r")); e[i] = drawn(p, [(c, h * (ARM if j < 8 else DEEP), b) for j, (c, h, b) in enumerate(BACK)], 5) * ss((yo - .004 - p[:, 1]) / .035) * ss(arm / HOLD) * ss((p[:, 1] - .004) / .018); w[i] = ss((yo - p[:, 1]) / .05) * ss(arm / .014) * ss((p[:, 1] - .002) / HEM)
    for s, sg in (("front_l", 1), ("front_r", -1)): i = q["pid"] == names.index(s); p = uv[i] * (sg, 1); arm = dist(p, F.edge("arm")); pk = np.maximum(ss((np.abs(p[:, 0] - .133) - .063) / .02), np.maximum(ss((p[:, 1] - .490) / .02), ss((.392 - p[:, 1]) / .025))) * np.maximum(ss((p[:, 1] - .222) / .02), ss((p[:, 0] - .222) / .02)); e[i] = drawn(p, FRONT[s], 7) * ss(arm / HOLD) * pk; w[i] = ss((p[:, 0] - .255) / .040) * ss(arm / .014)
    m = welded(q, e); w = welded(q, w)
    for k in names:
        if k[:3] == "sle": w[np.unique(q["wid"][q["pid"] == names.index(k)])] = 0
    for _ in range(3): m = .5 * m + .5 * (L @ m)
    N = kit.vertex_normals(x, t)
    for _ in range(12): N = .5 * N + .5 * (L @ N)
    N /= np.linalg.norm(N, axis=1, keepdims=True); y = x + N * m[:, None]; print("  drawn: %.1f..%.1f mm" % (1e3 * m.min(), 1e3 * m.max()))
    if "--drawn" not in sys.argv: y = hang(q, y, w, P, man)
    y = untangle(y, t, 60, tag="jacket"); q["co"] = y; np.savez(HERE + "/cache/%s.npz" % a[1], **q); print("folds done %.1fs, moved up to %.1f mm" % (time.time() - t0, 1e3 * np.linalg.norm(y - x, axis=1).max()))
