"""Folds that wearing presses into jeans, put into the draped cloth by hand: whiskers from the fly, pull lines under the seat, a bagged knee with
drag lines round it and soft creases behind it. What the drape had folded too sharply at the knee is smoothed first, so nothing crosses when the leg bends.
creases.py [in] [out]"""
import jeans as J
from tailor import *
from detail import Line, n2
import scipy.sparse as sp
from surf import untangle

# lines on the front and back pattern (his left leg; x runs from the side seam to the crotch), height and half width in metres. The right leg gets the same family, shifted
FRONT = [([(.268, .040), (.200, .058), (.118, .092)], -.0040, .0085), ([(.276, .012), (.190, .014), (.082, .036)], .0052, .0095), ([(.284, -.016), (.200, -.022), (.092, -.026)], -.0046, .0090), ([(.284, -.046), (.210, -.066), (.118, -.090)], .0044, .0100),
         ([(.262, -.085), (.190, -.150), (.112, -.232)], .0036, .0140), ([(.036, -.110), (.100, -.190), (.178, -.290)], -.0030, .0150),
         ([(.262, -.296), (.226, -.330), (.186, -.352)], .0056, .0100), ([(.052, -.306), (.090, -.342), (.128, -.360)], .0052, .0105), ([(.258, -.350), (.226, -.372), (.204, -.384)], .0038, .0080), ([(.258, -.482), (.220, -.452), (.176, -.434)], .0058, .0100), ([(.056, -.492), (.096, -.462), (.136, -.442)], .0054, .0110), ([(.250, -.530), (.200, -.500), (.150, -.486)], .0040, .0120)]
BACK = [([(.372, -.040), (.260, -.048), (.140, -.034)], .0060, .0120), ([(.350, -.078), (.250, -.096), (.130, -.092)], .0052, .0120), ([(.322, -.122), (.240, -.150), (.160, -.158)], .0040, .0130),
        ([(.292, -.332), (.200, -.350), (.105, -.340)], .0056, .0105), ([(.262, -.366), (.170, -.380), (.070, -.364)], .0066, .0105), ([(.292, -.396), (.205, -.410), (.120, -.402)], .0062, .0105), ([(.250, -.430), (.160, -.446), (.072, -.430)], .0052, .0110), ([(.285, -.468), (.215, -.482), (.140, -.480)], .0038, .0120)]

def lines(piece):
    r = np.random.default_rng(4 if piece.endswith("_l") else 11); o = []
    for k, (p, A, w) in enumerate(FRONT if piece.startswith("front") else BACK): p = np.array(p) + r.normal(size=(1, 2)) * (.007, .008) + r.normal(size=(3, 2)) * .0035; o.append((spline(*p), A * r.uniform(.75, 1.2), w * r.uniform(.9, 1.2), r.choice([-1, 1]) if k % 3 else 1))
    return o

if __name__ == "__main__":
    a = sys.argv[1:] or ["jeans2", "jeans2"]; q = dict(np.load(HERE + "/cache/%s.npz" % a[0])); x = q["co"].astype(float); t = q["tris"]; uv = q["uv"]; n = len(x); names = [str(k) for k in q["names"]]; F, B = J.panels(); e = np.zeros(len(uv)); v = np.full(n, 9.); np.minimum.at(v, q["wid"], uv[:, 1])
    E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)); A.data[:] = 1; L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    w = (ss((v + .585) / .06) * ss((-.225 - v) / .07))[:, None]; y = x.copy()
    for _ in range(60): y += .5 * w * (L @ y - y); y -= .52 * w * (L @ y - y) * .96          # smooth without shrinking
    print("knee smoothed: up to %.1f mm" % (1e3 * np.linalg.norm(y - x, axis=1).max())); x = y
    for k, nm in enumerate(names):
        i = q["pid"] == k; flip = nm in ("front_l", "back_r"); p = uv[i] * (-1 if flip else 1, 1); f = np.zeros(i.sum())
        for ln, amp, wd, sg in lines(nm):
            amp *= 1.45 if nm.startswith("front") else 1.2
            D = Line(ln, .002); d, s, out = D(p, .08); d = d * sg + .0022 * n2(p, 55, 3); r = np.abs(d); env = ss(s / (.30 * D.L) + .10) * ss((D.L - s) / (.30 * D.L) + .10); f += amp * env * (np.exp(-(d / wd) ** 2) - .60 * np.exp(-((d - 1.65 * wd) / (1.15 * wd)) ** 2)) * (r < .079)
        if nm.startswith("front"): f += .0050 * np.exp(-((p[:, 0] - .156) / .055) ** 2 - ((p[:, 1] + .398) / .058) ** 2)          # the bagged knee
        e[i] = f
    m = np.bincount(q["wid"], e, n) / np.bincount(q["wid"], minlength=n); m = np.where(v > -.02, np.minimum(m, .0012), m)          # under the jacket cloth can only go inwards
    for _ in range(3): m = .5 * m + .5 * (L @ m)
    N = kit.vertex_normals(x, t); c = x[:, :2] - np.c_[np.sign(x[:, 0]) * .10, np.full(n, -.01)]; N *= np.sign((N[:, :2] * c).sum()); x = untangle(x + N * m[:, None], t, 120, tag="jeans"); q["co"] = x; np.savez(HERE + "/cache/%s.npz" % a[1], **q); print("folds %.1f..%.1f mm" % (1e3 * m.min(), 1e3 * m.max()))
