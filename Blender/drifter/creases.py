"""Folds that wearing presses into jeans, put into the draped cloth by hand: whiskers from the fly, pull lines under the seat, a bagged knee with
drag lines round it and soft creases behind it. What the drape had folded too sharply at the knee is smoothed first, so nothing crosses when the leg bends.
Before that the thigh is made round: draped over a flat seat it had a corner running straight down where the back of the leg turns into its side.
creases.py [in] [out]"""
import jeans as J
from tailor import *
from detail import Line, n2
import scipy.sparse as sp
from surf import untangle

# lines on the front and back pattern (his left leg; x runs from the side seam to the crotch), height and half width in metres. The right leg gets the same family, shifted
FRONT = [([(.268, .040), (.200, .058), (.118, .092)], -.0040, .0085), ([(.276, .012), (.190, .014), (.082, .036)], .0052, .0095), ([(.284, -.016), (.200, -.022), (.092, -.026)], -.0046, .0090), ([(.284, -.046), (.210, -.066), (.118, -.090)], .0044, .0100),
         ([(.286, -.056), (.210, -.128), (.118, -.226)], .0056, .0098), ([(.286, -.104), (.246, -.160), (.196, -.236)], .0046, .0092), ([(.262, -.150), (.206, -.226), (.160, -.302)], .0036, .0120),          # pulled from the crotch down and outwards: what gives a raised thigh its creases
         ([(.022, -.014), (.072, -.062), (.142, -.094)], .0050, .0098), ([(.020, -.066), (.062, -.118), (.128, -.156)], .0042, .0105), ([(.030, -.170), (.088, -.232), (.152, -.262)], .0040, .0110),
         ([(.262, -.296), (.226, -.330), (.186, -.352)], .0056, .0100), ([(.052, -.306), (.090, -.342), (.128, -.360)], .0052, .0105), ([(.258, -.350), (.226, -.372), (.204, -.384)], .0038, .0080), ([(.258, -.482), (.220, -.452), (.176, -.434)], .0058, .0100), ([(.056, -.492), (.096, -.462), (.136, -.442)], .0054, .0110), ([(.250, -.530), (.200, -.500), (.150, -.486)], .0040, .0120)]
# behind, lines fan out from the inner side and fork; no two end at the same distance from the side seam. (points, height, half width)
BACK = [([(.374, -.018), (.292, -.046), (.150, -.108)], .0058, .0110), ([(.292, -.046), (.228, -.050), (.128, -.034)], .0036, .0100), ([(.352, -.070), (.262, -.120), (.196, -.176)], .0046, .0130), ([(.060, -.066), (.128, -.112), (.214, -.138)], .0034, .0135),
        ([(.316, -.176), (.250, -.236), (.150, -.318)], .0038, .0170), ([(.050, -.196), (.092, -.262), (.150, -.318)], .0032, .0150),
        ([(.290, -.338), (.214, -.366), (.098, -.358)], .0058, .0105), ([(.214, -.366), (.150, -.398), (.052, -.412)], .0050, .0100), ([(.296, -.420), (.232, -.404), (.150, -.398)], .0056, .0100), ([(.268, -.452), (.190, -.432), (.120, -.446)], .0044, .0105), ([(.060, -.452), (.120, -.470), (.206, -.512)], .0040, .0125), ([(.272, -.500), (.222, -.546), (.180, -.612)], .0032, .0140)]

def lines(piece):
    r = np.random.default_rng(4 if piece.endswith("_l") else 11); o = []
    for k, (p, A, w) in enumerate(FRONT if piece.startswith("front") else BACK): p = np.array(p) + r.normal(size=(1, 2)) * (.007, .008) + r.normal(size=(3, 2)) * .0035; o.append((spline(*p), A * r.uniform(.75, 1.2), w * r.uniform(.9, 1.2), r.choice([-1, 1]) if k % 3 else 1))
    return o

def round_thigh(x, t, lo=.43, hi=.87):
    """takes out what runs straight down the leg as a corner and leaves what runs across it: the leg's radius over angle and height, minus the part that is sharp in angle but the same over a hand's breadth of height"""
    from scipy.ndimage import gaussian_filter1d as gf; T = kit.BVH(x, t); y = x.copy(); Z = np.arange(.34, .92, .004); A_ = np.arange(256) * 2 * np.pi / 256
    for s in (1, -1):
        cx = []
        for z in Z: k = (np.abs(x[:, 2] - z) < .006) & (x[:, 0] * s > .004); cx.append([(x[k, 0].min() + x[k, 0].max()) / 2, (x[k, 1].min() + x[k, 1].max()) / 2])
        cx = gf(np.array(cx), 9, axis=0, mode="nearest"); o = np.repeat(np.c_[cx, Z], 256, 0); d = np.tile(np.c_[np.cos(A_), np.sin(A_), 0 * A_], (len(Z), 1)); f, _, r = T.rays(o, d, 1e-4, .30); r = np.where((f >= 0) & (r < .16), r, np.nan).reshape(len(Z), 256)
        for j in range(len(Z)): g = np.isfinite(r[j]); r[j] = np.interp(np.arange(256), np.nonzero(g)[0], r[j][g], period=256) if g.sum() > 40 else np.nanmedian(r)
        up = gf(r, 7, axis=0, mode="nearest"); h_ = np.fft.rfft(up, axis=1); h_[:, 3] *= .55; h_[:, 4:] = 0; broad = np.fft.irfft(h_, 256, axis=1); fine = gf(up, 2.5, axis=1, mode="wrap") - broad; dr = -.86 * fine; k = np.nonzero((x[:, 0] * s > 0) & (x[:, 2] > lo - .05) & (x[:, 2] < hi))[0]; z = x[k, 2]; c = np.c_[np.interp(z, Z, cx[:, 0]), np.interp(z, Z, cx[:, 1])]; v = x[k, :2] - c; h = np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi) / (2 * np.pi) * 256
        i = np.clip(((z - Z[0]) / .004).astype(int), 0, len(Z) - 2); u = (z - Z[i]) / .004; j = h.astype(int) % 256; q = h - np.floor(h); D_ = (1 - u) * ((1 - q) * dr[i, j] + q * dr[i, (j + 1) % 256]) + u * ((1 - q) * dr[i + 1, j] + q * dr[i + 1, (j + 1) % 256]); inner = np.exp(-(np.abs(x[k, 0]) / .030) ** 2) * ss((z - .72) / .06)
        y[k, :2] += (v / np.linalg.norm(v, axis=1, keepdims=True)) * (D_ * ss((z - lo + .04) / .06) * ss((hi - z) / .07) * (1 - inner))[:, None]; print("  thigh %+d rounded: %.1f..%.1f mm" % (s, 1e3 * dr.min(), 1e3 * dr.max()))
    return y
def close_crotch(x, by=.0112, z0=.774, h=.026):
    """worn trousers sag a little at the crotch: the inner sides of the thighs lean towards each other just below it, so no hole shows between them when he stands"""
    y = x.copy(); a = np.abs(x[:, 0]); k = np.exp(-((x[:, 2] - z0) / h) ** 2) * ss((.070 - a) / .045) * (a > .0015); y[:, 0] -= np.sign(x[:, 0]) * np.minimum(by * k, .85 * a); return y

if __name__ == "__main__":
    a = sys.argv[1:] or ["jeans2", "jeans2"]; q = dict(np.load(HERE + "/cache/%s.npz" % a[0])); x = q["co"].astype(float); t = q["tris"]; uv = q["uv"]; n = len(x); names = [str(k) for k in q["names"]]; F, B = J.panels(); e = np.zeros(len(uv)); v = np.full(n, 9.); np.minimum.at(v, q["wid"], uv[:, 1])
    E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)); A.data[:] = 1; L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    x = close_crotch(round_thigh(x, t)); w = (ss((v + .585) / .06) * ss((-.225 - v) / .07))[:, None]; y = x.copy()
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
