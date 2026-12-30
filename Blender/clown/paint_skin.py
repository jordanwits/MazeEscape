"""The Clown's skin and the make-up on it: face, ears, neck, scalp, both hands, the bit of shin behind the tear in his trousers.

Everything is laid on in the order in which it got there:
    old skin       a pale ground from which blood, veins, bile and age take light away (absorb), stubble, pores
    film           yesterday's greasepaint, yellow, sunk into every pore, never washed off
    white          today's coat: strokes() of a wide brush, only dabbed on towards its edge under the jaw and before the ears and here and there drawn out with a dry finger; solid, thin or gone by what rubs, sweats and moves there
    teal, red      over it with a smaller brush: covering, with one dry end; a dark ring of grease round the eyes
    creases        ground() finds the bottom line of every sculpted fold: a dark crack, beside it a torn edge of paint with chips and cross cracks, beyond it a faint stain
    wear           sweat that ran over the bone, flakes beside the folds, what his own hands have smeared
    dirt           rubbed into the tooth of the paint, in the ears, at the hairline, on the neck under the ruff
    dark           what no lamp of the level can shade: sockets, mouth, the gap round the neck
Lengths are world metres unless a name says rest. Places on the head: x y z = head space (rest metres, as in head.py), U V = the face unrolled (makeup.unroll), V going on round the chin and down the throat.
Every texel is painted from its own data only; whatever is random is hashed from the place, whatever needs a neighbourhood (folds, curvature) comes from the sculpt, not from the map."""
from paint import *
import body, makeup as MU
K = MU.K; EYE = np.array([.029503, -.1198, 1.5735]); BALL = .0107          # his left eyeball, head space (head.py)
bell = lambda x, w=1.: np.exp(-(np.asarray(x) / w) ** 2)
step = lambda x, a, b: ss((np.asarray(x) - a) / (b - a))                      # 0 at a, 1 at b
to = lambda a, b, t: a + (b - a) * np.clip(t, 0, 1)                           # mix() for single numbers
# what takes the light away, per channel, at strength 1
BLOOD = np.array([.30, .82, .66]); VENOUS = np.array([.62, .74, .40]); BLUE = np.array([.62, .34, .16]); BILE = np.array([.10, .16, .80]); AGE = np.array([.46, .78, 1.05])
PALE = np.array([.430, .335, .250]); FILM = np.array([.400, .305, .190]); WHITE = np.array([.565, .508, .418]); THIN = np.array([.490, .395, .300])
TEAL = np.array([.012, .062, .067]); RED = np.array([.190, .017, .013]); LIP = np.array([.170, .014, .012]); WAX = np.array([.290, .024, .018])
GRIME = np.array([.100, .073, .052]); SOOT = np.array([.034, .026, .019]); CRACK = np.array([.040, .028, .020])
def absorb(c, k, a): return c * np.exp(-np.maximum(np.atleast_1d(k), 0)[:, None] * a)

# ------------------------------------------------------------------ the sculpt itself: curvature and creases that know nothing of the map
def bulge(x, t, n, sig):
    """how far every point stands out of its surroundings (width sig, along the skin), 1/m"""
    import scipy.sparse as sp; from scipy.sparse.linalg import splu
    N = len(x); a, b, c = (x[t[:, i]] for i in range(3)); M = np.maximum(np.bincount(t.ravel(), np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6, 3), N), 1e-12); I, J, W = [], [], []
    for i, j, o in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): p, q = x[t[:, i]] - x[t[:, o]], x[t[:, j]] - x[t[:, o]]; w = np.clip(.5 * (p * q).sum(1) / np.maximum(np.linalg.norm(np.cross(p, q), axis=1), 1e-12), .02, 5); I += [t[:, i], t[:, j]]; J += [t[:, j], t[:, i]]; W += [w, w]
    A = sp.csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (N, N)); L = sp.diags(np.asarray(A.sum(1)).ravel()) - A; s = splu((sp.diags(M) + sig ** 2 / 2 * L).tocsc(), diag_pivot_thresh=0., options=dict(SymmetricMode=True)); return ((x - s.solve(M[:, None] * x)) * n).sum(1) * 2 / sig ** 2
def valleys(x, t, n, f, least=20., bend=-4., long=.006, mean=70.):
    """bottom lines of the folds: where f (hollowness, 1/m) is highest across its own direction. Gives pieces (a, b), depth, metres to the nearer end of the line, metres along it"""
    import scipy.sparse as sp; from scipy.spatial import cKDTree
    N = len(x); e1 = unit(np.cross(np.where(np.abs(n[:, 2:]) < .8, [[0, 0, 1.]], [[1., 0, 0]]), n)); e2 = np.cross(n, e1); D, I = cKDTree(x).query(x, k=26, workers=2); G = np.zeros((N, 2)); H = np.zeros((N, 3))
    for c in range(0, N, 40000):          # a paraboloid through the neighbourhood of every point (millimetres)
        q = slice(c, c + 40000); v = (x[I[q]] - x[q][:, None]) * 1e3; w = ((n[I[q]] * n[q][:, None]).sum(2) > .3) * np.exp(-(D[q] / .0016) ** 2) + 1e-6; p, r = (v * e1[q][:, None]).sum(2), (v * e2[q][:, None]).sum(2); A = np.stack([p * 0 + 1, p, r, .5 * p * p, p * r, .5 * r * r], 2); s = np.linalg.solve(np.einsum("nki,nk,nkj->nij", A, w, A) + 1e-6 * np.eye(6), np.einsum("nki,nk,nk->ni", A, w, f[I[q]])[..., None])[..., 0]; G[q] = s[:, 1:3]; H[q] = s[:, 3:6]
    m, d, o = (H[:, 0] + H[:, 2]) / 2, (H[:, 0] - H[:, 2]) / 2, H[:, 1]; lam = m - np.hypot(d, o); th = .5 * np.arctan2(2 * o, H[:, 0] - H[:, 2]) + np.pi / 2; c, s = np.cos(th), np.sin(th); dr = c[:, None] * e1 + s[:, None] * e2; g = G[:, 0] * c + G[:, 1] * s
    E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64); g0, g1 = g[E[:, 0]], g[E[:, 1]] * np.sign((dr[E[:, 0]] * dr[E[:, 1]]).sum(1)); ok = (g0 * g1 < 0) & (lam[E].max(1) < bend) & (f[E].min(1) > least); w = g0 / np.where(ok, g0 - g1, 1); P = x[E[:, 0]] * (1 - w[:, None]) + x[E[:, 1]] * w[:, None]; F = f[E[:, 0]] * (1 - w) + f[E[:, 1]] * w
    key = np.sort(E, 1); u, ki = np.unique(key[:, 0] * N + key[:, 1], return_inverse=True); on = ok.reshape(3, -1); ti = np.nonzero(on.sum(0) >= 2)[0]; two = np.argsort(~on[:, ti], axis=0, kind="stable")[:2]; n0, n1 = (ki[two[k] * len(t) + ti] for k in (0, 1)); m = len(u); Q = np.zeros((m, 3)); Q[ki[ok]] = P[ok]; V = np.zeros(m); V[ki[ok]] = F[ok]
    A = sp.coo_matrix((np.ones(len(n0)), (n0, n1)), (m, m)).tocsr(); A = ((A + A.T) > 0) * 1.; deg = np.asarray(A.sum(1)).ravel(); S = sp.diags(1 / np.maximum(deg, 1)) @ A
    for _ in range(4): mid = (deg > 1)[:, None]; Q = np.where(mid, .5 * Q + .5 * (S @ Q), Q); V = np.where(mid[:, 0], .5 * V + .5 * (S @ V), V)          # the jumps from triangle to triangle
    ln = np.linalg.norm(Q[n0] - Q[n1], axis=1) + 1e-9; nc, lab = sp.csgraph.connected_components(A, directed=False); L = np.bincount(lab[n0], ln, nc); keep = (L > long) & (np.bincount(lab[n0], ln * .5 * (V[n0] + V[n1]), nc) / np.maximum(L, 1e-9) > mean); W = sp.coo_matrix((ln, (n0, n1)), (m, m)).tocsr(); ends = np.nonzero((deg == 1) & keep[lab])[0]; first = ends[np.unique(lab[ends], return_index=True)[1]]
    far = lambda i: np.nan_to_num(sp.csgraph.dijkstra(W, directed=False, indices=i, min_only=True), posinf=.05); e, s = far(ends), far(first); k = keep[lab[n0]]; a, b = n0[k], n1[k]; return dict(a=Q[a], b=Q[b], f=.5 * (V[a] + V[b]), e=.5 * (e[a] + e[b]), s=.5 * (s[a] + s[b]) + lab[a] * 1.7)
_g = {}
def ground():
    """the finished head as the sculptor left it, once: rest mesh, place, bulge at 2.5 and 12 mm, creases. Kept in cache/skin_ground.npz, made again when the head is newer"""
    if not _g:
        import kit; from scipy.spatial import cKDTree
        f = bake.C + "skin_ground.npz"; src = [bake.C + "d_%s.npz" % k for k in ("bulk", "head")]
        if not os.path.exists(f) or os.path.getmtime(f) < max(map(os.path.getmtime, src)):
            co, t = body.load(3); co = co.astype(float); D = [np.load(s) for s in src]; t = t[((co[:, 2] > 1.36) & (np.abs(co[:, 0]) < .20))[t].all(1)]; u, inv = np.unique(t, return_inverse=True); t = inv.reshape(-1, 3).astype(np.int32); x = (co + sum(d["d"].astype(float) for d in D))[u] * K; n = kit.vertex_normals(x, t); k0, k1, k2 = (bulge(x, t, n, s) for s in (.0009, .0025, .012))
            v = valleys(x, t, n, -.5 * (k0 + k1)); near = cKDTree(x).query(.5 * (v["a"] + v["b"]))[1]; M = {k: D[1]["m_" + k][u][near] for k in ("mouth", "lip", "nose")}; e = np.minimum(*(np.linalg.norm(.5 * (v["a"] + v["b"]) / K - EYE * (s, 1, 1), axis=1) for s in (1, -1))); ok = (M["mouth"] < .3) & (M["lip"] < .0025) & (M["nose"] < 0) & (e > BALL + .0022)          # not inside mouth and sockets; lips and wax crack in their own way
            np.savez(f[:-4] + ".tmp.npz", rest=co[u], t=t, x=x, k1=k1, k2=k2, **{"c_" + k: q[ok] for k, q in v.items()}); os.replace(f[:-4] + ".tmp.npz", f)
        z = np.load(f); g = {k: z[k] for k in z.files}; g["bvh"] = kit.BVH(g["rest"], g["t"]); g["tree"] = cKDTree(.5 * (g["c_a"] + g["c_b"])); _g.update(g)
    return _g
def crease(P, g):
    """metres to the nearest crease, its depth 0..1 (fading out at its ends), metres along it"""
    i = g["tree"].query(P, distance_upper_bound=.012)[1]; m = i < len(g["c_f"]); d = np.full(len(P), .012); f = np.zeros(len(P)); s = np.zeros(len(P)); j = i[m]; a, b = g["c_a"][j], g["c_b"][j] - g["c_a"][j]; t = np.clip(((P[m] - a) * b).sum(1) / np.maximum((b * b).sum(1), 1e-14), 0, 1); d[m] = np.linalg.norm(P[m] - a - t[:, None] * b, axis=1); f[m] = step(g["c_f"][j], 40, 420) * step(g["c_e"][j], 0, .008); s[m] = g["c_s"][j] + (t - .5) * np.linalg.norm(b, axis=1); return d, f, s

# ------------------------------------------------------------------ tools
DICE = np.random.default_rng(5).random((65536, 8))
def dice(i, j, seed):
    """8 random numbers 0..1 for the square (i, j)"""
    h = (i * 374761393 + j * 668265263 + seed * 1274126177) & 0xFFFFFFFF; h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF; return DICE[(h ^ (h >> 16)) & 0xFFFF]
def n2(a, b, seed, c=0.): return noise3(np.stack(np.broadcast_arrays(a, b, np.asarray(c, float)), 1), seed)          # noise in two stretched directions
def n1(a, seed):
    """smooth noise -1..1 along one line; without threads, for the many small calls"""
    i = np.floor(a).astype(np.int64); f = a - i; f = f * f * (3 - 2 * f); D = DICE[:, seed & 7]; h = seed * 40503; return 2 * (D[(i * 7919 + h) & 0xFFFF] * (1 - f) + D[(i * 7919 + 7919 + h) & 0xFFFF] * f) - 1
def strokes(q, seed, L, W, ang, cell=None, spread=.45, bristle=430., keep=None, fray=.0035):
    """overlapping brush strokes about L long and W wide on the flat place q; ang(cu, cv) = main direction there (radians, 0 = across the face); keep(cu, cv, random) = is there a stroke with this middle.
    Gives: fine bristle streaks and coarse ones (-1..1), distance to the rim of the uppermost stroke (m), its own random number, place along it -1..1, 1 where any stroke is"""
    cell = cell or .85 * W; g = np.floor(q / cell).astype(np.int64); n = len(q); best = np.full(n, -1.); x_, y_, e_, r_, t_ = (np.zeros(n) for _ in range(5)); R = int(np.ceil(.62 * L / cell))
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            i, j = g[:, 0] + di, g[:, 1] + dj; D = dice(i, j, seed); c0, c1 = (i + D[:, 0]) * cell, (j + D[:, 1]) * cell; k = np.nonzero((D[:, 2] > best) & ((q[:, 0] - c0) ** 2 + (q[:, 1] - c1) ** 2 < (.62 * L) ** 2))[0]
            if len(k) and keep: k = k[keep(c0[k], c1[k], D[k, 7])]
            if not len(k): continue
            p, s, w, l, f = D[k, 2:7].T; d0, d1 = q[k, 0] - c0[k], q[k, 1] - c1[k]; an = ang(c0[k], c1[k]) + spread * 2 * (s - .5); cs, sn = np.cos(an), np.sin(an); x = d0 * cs + d1 * sn; hl = L * (.32 + .18 * l); y = -d0 * sn + d1 * cs + (f - .5) * x * x / L; e = np.minimum(W * (.36 + .16 * w) - np.abs(y), hl - np.abs(x) + fray * .8 * n1(y * bristle * .6 + 999 * p, seed + 3)); m = e > 0; k = k[m]
            best[k] = p[m]; x_[k] = x[m]; y_[k] = y[m]; e_[k] = e[m]; r_[k] = (.5 * (f + l))[m]; t_[k] = (x / hl)[m]
    z = best * 97.; return n2(y_ * bristle, x_ * 16, seed + 1, z) * .65 + n2(y_ * bristle * 2.3, x_ * 30, seed + 2, z) * .35, n2(y_ * bristle * .32, x_ * 9, seed + 4, z), e_, r_, t_, (best >= 0) * 1.
def plates(q, size, seed):
    """dried paint: distance to the crack between plates (m), a random number per plate"""
    q = q + .22 * size * np.stack([n2(q[:, 0] / size * 1.6, q[:, 1] / size * 1.6, seed + k) for k in (1, 2)], 1); g = np.floor(q / size).astype(np.int64); a = np.full(len(q), 9.); b = np.full(len(q), 9.); r = np.zeros(len(q))
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1): i, j = g[:, 0] + di, g[:, 1] + dj; u, v, w = dice(i, j, seed)[:, :3].T; d = np.hypot(q[:, 0] - (i + u) * size, q[:, 1] - (j + v) * size); k = d < a; b = np.where(k, a, np.minimum(b, d)); r = np.where(k, w, r); a = np.where(k, d, a)
    return (b - a) * .5, r
def hairs(q, cell, prob, ln, wd, down, seed, wild=.5):
    """short hairs: cover 0..1 and the pore they stand in 0..1; down = their main direction (radians), prob and down one number per texel"""
    g = np.floor(q / cell).astype(np.int64); a = np.zeros(len(q)); p = np.zeros(len(q))
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = g[:, 0] + di, g[:, 1] + dj; u, v, r, s, l = dice(i, j, seed)[:, :5].T; o = down + wild * 2 * (s - .5); d0, d1 = q[:, 0] - (i + u) * cell, q[:, 1] - (j + v) * cell; t = np.clip((d0 * np.cos(o) + d1 * np.sin(o)) / (ln * (.5 + l)), 0, 1); d = np.hypot(d0 - t * ln * (.5 + l) * np.cos(o), d1 - t * ln * (.5 + l) * np.sin(o)); on = r < prob; a = np.maximum(a, on * step(d, wd * (1.5 - .8 * t), .3 * wd)); p = np.maximum(p, on * step(np.hypot(d0, d1), 2.4 * wd, .8 * wd))
    return a, p
def splits(s, t, depth, cell, prob, wd, seed):
    """dry lips crack across: few upright splits, widest in the middle, running out to both ends. s along the lip, t from its edge inwards"""
    g = np.floor(s / cell).astype(np.int64); a = np.zeros(len(s))
    for di in (-1, 0, 1):
        i = g + di; u, r, c, l, w = dice(i, i * 0 + 7, seed)[:, :5].T; x = s - (i + .15 + .7 * u) * cell - .0010 * n1(t * 330 + i * 31.7, seed + 1); y = (t - depth * (.25 + .5 * c)) / (depth * (.20 + .38 * l)); a = np.maximum(a, (r < prob) * step(np.abs(x) - wd * (.55 + .9 * w) * np.sqrt(np.clip(1 - y * y, 0, 1)), .00016, -.00016) * (np.abs(y) < 1))
    return a
def way(P, n=48):
    """a smooth line through the points P"""
    from scipy.interpolate import PchipInterpolator
    P = np.array(P, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return PchipInterpolator(t, P)(np.linspace(0, t[-1], n))
def runs(q, ways, seed, stop=0.):
    """sweat finds its way over the bone: ways = (points, half width), stop = where a fold catches it (0..1). Inside 0..1 (sharp), the paint it pushed aside 0..1, the drop it stopped in 0..1"""
    n = len(q); a, e, z = np.zeros(n), np.zeros(n), np.zeros(n); stop = np.broadcast_to(stop, n)
    for k, (P, w) in enumerate(ways):
        P = way(np.array(P) * K); i = np.nonzero(((q > P.min(0) - 6 * w - .003) & (q < P.max(0) + 6 * w + .003)).all(1))[0]
        if not len(i): continue
        s = seed + 7 * k; Q = q[i] + np.stack([.0019 * n2(q[i, 1] * 60, q[i, 0] * 25, s) + .0006 * n2(q[i, 1] * 210, q[i, 0] * 70, s + 1), 0 * i], 1); d = np.full(len(i), 9.); t = np.zeros(len(i)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        for j in range(len(P) - 1): v = P[j + 1] - P[j]; h = np.clip((Q - P[j]) @ v / (v @ v), 0, 1); r = np.linalg.norm(Q - P[j] - h[:, None] * v, axis=1); m = r < d; d[m] = r[m]; t[m] = (L[j] + h * (L[j + 1] - L[j]))[m]
        W = w * np.clip(.80 + .62 * n1(t * 80, s + 2) + .30 * n1(t * 210, s + 3), .22, 1.8) * (.45 + .55 * step(t, 0, .012)) * (1 + .9 * stop[i]); W = np.maximum(W, w * 1.45 * bell(t - L[-1] + 1.3 * w, 1.5 * w)); on = step(.8 * n1(t * 62, s + 4) + .50 + bell(t - L[-1], .006), 0, .10); c = d - W * on
        a[i] = np.maximum(a[i], step(c, .00022, -.00022) * (on > .3)); e[i] = np.maximum(e[i], bell(c - .00065, .00050) * on); z[i] = np.maximum(z[i], bell(t - L[-1] + 1.3 * w, 1.6 * w) * step(c, 0, -.0005))
    return a, e * (1 - a), z
def smear(q, c, ang, L, w, seed):
    """a finger was drawn over him: streaky 0..1, strongest where it was put down"""
    a = np.radians(ang); d = q - np.asarray(c, float); x = d[:, 0] * np.cos(a) + d[:, 1] * np.sin(a); y = -d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a) + .06 * x * x / L; t = x / L
    return step(np.abs(y) - w, .12 * w, -.30 * w) * step(t, -.06, .02) * step(t, 1.05, .35) * np.clip(.80 + 1.1 * n2(y * 900, x * 14, seed) - .55 * t, 0, 1)
def bare(G, seed, blood, ven, bile, age, blue=0.):
    """living old skin: blood stands in clouds, broken small veins, brown spots, open pores"""
    big, mid, sml, gr = fbm(G * 11, 3, seed), fbm(G * 36, 4, seed + 1), fbm(G * 130, 3, seed + 2), fbm(G * 620, 2, seed + 3)
    sp, r = kit_drops(G, .016, .62, .0009, .0052, 2.4, .35, seed + 4); net = bell(noise3(G * 105 + .9 * np.stack([noise3(G * 120 + 9 * k, seed + 5 + k) for k in range(3)], 1), seed + 9), .075) * step(mid, -.05, .30)
    c = PALE * (1 + .10 * big + .10 * mid + .09 * sml + .10 * gr)[:, None]; c = absorb(c, blood * np.clip(.75 + 1.1 * mid + .5 * sml, .15, 2) + .28 * net * (blood > .15), BLOOD); c = absorb(c, ven * np.clip(.8 + 1.0 * big + .5 * sml, .1, 2), VENOUS)
    c = absorb(c, bile * np.clip(.7 + 1.2 * fbm(G * 19, 3, seed + 12), .1, 2), BILE); c = absorb(c, blue, BLUE); return absorb(c, age * sp * (.5 + .7 * r), AGE)
def kit_drops(P, *a):
    import kit; Q = P + .0022 * np.stack([noise3(P @ TURN[k] * 210, 30 + k) for k in (1, 2, 3)], 1); return kit.drops(Q, *a)
def pores(G, seed, cell=.0021, r=(.00022, .00052)):
    """open pores 0..1, a random number for each"""
    import kit; return kit.drops(G + .0004 * noise3(G * 700, seed)[:, None], cell, .85, *r, 1.6, .55, seed)
def torn(x, w=.10): return step(x, -w, w)          # a paint edge: hard, but never harder than a texel or two

# ------------------------------------------------------------------ the head
def bow(x, z, w, h, lean):
    """red brow over the spire: one bent stroke, thick in the middle, both ends drawn out to a point"""
    P = MU.bend((-.50 * w, -.44 * h), [(-.44 * w, .22 * h), (-.20 * w, .50 * h)], (.02 * w, .50 * h), [(.24 * w, .50 * h), (.45 * w, .16 * h)], (.50 * w, -.50 * h), [(.34 * w, -.16 * h), (.20 * w, -.08 * h)], (.02 * w, -.08 * h), [(-.18 * w, -.08 * h), (-.34 * w, -.12 * h)]); a = np.radians(lean); return P @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, z)
MU.SHAPES.update(bow=[bow(.0350, 1.6378, .0240, .0145, -10), MU.flip(bow(.0326, 1.6352, .0226, .0150, -5))],          # larger and plainer than the sculptor's sketch of them: they have to be read at 6 m
                 tear=[MU.drop(.0632, 1.5560, .0150, .0262, -16), MU.drop(.0800, 1.5490, .0116, .0212, -26), MU.flip(MU.drop(.0624, 1.5540, .0152, .0250, -12)), MU.flip(MU.drop(.0788, 1.5482, .0114, .0222, -22))])
SWEAT = [([(.057, 1.668), (.0605, 1.648), (.0580, 1.630), (.0615, 1.612), (.0672, 1.594), (.0660, 1.579)], .0017), ([(.0215, 1.670), (.0238, 1.657), (.0208, 1.6425)], .0011), ([(.0200, 1.6340), (.0186, 1.6225)], .0009), ([(-.0135, 1.674), (-.0172, 1.655), (-.0150, 1.640), (-.0182, 1.627), (-.0170, 1.6165)], .0014),
         ([(-.0450, 1.664), (-.0490, 1.644), (-.0540, 1.626), (-.0572, 1.608), (-.0640, 1.590), (-.0672, 1.571), (-.0655, 1.553), (-.0672, 1.541)], .0020), ([(-.0620, 1.654), (-.0600, 1.638), (-.0555, 1.620)], .0011), ([(.0790, 1.640), (.0808, 1.620), (.0786, 1.600), (.0835, 1.577), (.0850, 1.556), (.0835, 1.545)], .0015)]          # U, Z rest: from the hairline over brow and temple
TEARS = [([(.0398, 1.5615), (.0412, 1.5500), (.0392, 1.5370), (.0404, 1.5210), (.0394, 1.5060)], .0018), ([(.0285, 1.5600), (.0278, 1.5480), (.0290, 1.5330)], .0011), ([(-.0372, 1.5625), (-.0388, 1.5480), (-.0368, 1.5330), (-.0380, 1.5170)], .0016), ([(-.0466, 1.5640), (-.0480, 1.5520), (-.0472, 1.5400)], .0010)]          # from the lower lids: they carry the teal down
NECK = [([(a, 1.462 - .10 * abs(a)), (a * .985, 1.440), (a * .95, 1.4215), (a * .955, 1.4060)], w) for a, w in ((-.098, .0022), (-.052, .0016), (-.014, .0024), (.031, .0017), (.076, .0023), (.112, .0018))]
def reg(u, v):
    """how far inside the painted part of the head a place is (rest metres, unrolled): down to a hand's breadth under the jaw, back to the ears, over the skull"""
    a = np.abs(u); return np.minimum(v - np.interp(a, (0, .030, .055, .080, .100, .120), (1.4310, 1.4330, 1.4460, 1.4600, 1.4740, 1.4960)), np.interp(v, (1.46, 1.50, 1.54, 1.575, 1.590, 1.600), (.104, .109, .115, .118, .135, .400)) - a)
def brush_way(u, v):
    """how he draws the brush: across the forehead, down and outwards over the cheeks, down chin, nose and neck"""
    z = v / K; s = np.where(u < 0, -1., 1.); a = np.abs(u) / K; up = step(z, 1.585, 1.605); mid = step(a, .012, .030); return up * s * .10 + (1 - up) * s * (-1.45 + .75 * mid * step(z, 1.500, 1.535))
def finger_way(u, v): a = to(-1.15, -.12, step(v / K, 1.485, 1.520)); return np.where(u > 0, a, np.pi - a)          # and how he spreads the edge with his fingers: down the neck, back to the ear
def eye_way(u, v): return np.where(np.abs(u) > MU.EYE_U * K, 1., -1.) * np.sign(u) * np.where(v > EYE[2] * K, -1.25, 1.25)          # teal: from the eye to the points of the diamond
def head(X, mm):
    from hair import hairline
    n = len(X["P"]); rest = X["rest"]; g = ground(); i, b, _ = g["bvh"].closest(rest); i = g["t"][i]; on = lambda a: np.einsum("nk,nk...->n...", b, a[i]); p = on(g["x"]) / K; k1, k2 = np.clip(on(g["k1"]), -300, 300), np.clip(on(g["k2"]), -120, 120)
    m = MU.makeup(rest, p); x, y, z = p.T; u = MU.unroll(p)[:, 0]; v = z - .75 * np.clip(y + .142, 0, .042) * step(z, 1.476, 1.456) * step(np.abs(u), .090, .045); q = np.c_[u, v] * K; U, V = q.T; G = p * K; ax, au = np.abs(x), np.abs(u); sd = np.where(u > 0, 1., -1.); fr = step(-y, .050, .085); ear, inside, rim = (np.clip(X["m_" + k], 0, 1) for k in ("ear", "mouth", "rim")); hl = (hairline(rest) - 1.8 * np.maximum(-.116 - y, 0) * step(z, 1.60, 1.62)) * K; ao = X["ao"]; tile = lambda c: np.tile(np.asarray(c, float), (n, 1))
    fray = (.00030 * noise3(p * 620, 7) + .00020 * noise3(p * 1300, 8)) * K; lip, wax, teal = m["lip"] - fray * (y < -.030), m["nose"].astype(float), m["diamond"] - fray * (y < -.030)          # makeup's saw-tooth taken off again: the brushes here fray in their own way
    hand_ = np.stack([.0007 * n2(u * 55, z * 55, 3) + .00022 * n2(u * 260, z * 260, 5), .0007 * n2(u * 55, z * 55, 4, 9.) + .00022 * n2(u * 260, z * 260, 6, 9.)], 1); bow_, tear = (np.where(y < -.02, MU.distance(k, np.c_[u, z] + hand_) * K, -.05) for k in ("bow", "tear"))
    big, mid, sml, grain, tooth = fbm(G * 9, 3, 101), fbm(G * 30, 4, 102), fbm(G * 110, 3, 103), fbm(G * 620, 2, 104), noise3(G * 1450, 107); cloud, blot = org(G, 13, 105, 5), org(G, 27, 106, 5)
    ev = np.c_[ax - EYE[0], z - EYE[2]] * K; e = (np.linalg.norm(np.c_[ax, y, z] - EYE, axis=1) - BALL) * K; er = np.hypot(*ev.T); sock = bell(np.hypot((ev[:, 0] + .001) / .031, ev[:, 1] / .0185)) * fr
    val = np.clip(-k1 / 150, 0, 1); dip = step(-k2, 6, 60); hill = step(k2, 12, 60); spot = lambda a, b_, ra, rb: bell(np.hypot((au - a) / ra, (z - b_) / rb)) * fr; out = inside < .5
    dc, cs, cl = crease(G, g); cs = cs * out * (1 - .9 * rim); jag = .75 * noise3(G * 270, 108) + .22 * noise3(G * 800, 109) + .10 * tooth; run_ = .8 * n1(cl * 240, 110) + .5 * n1(cl * 620, 111)          # the real folds of the sculpt

    # ---- old skin
    jaw = step(z, 1.532, 1.505) * step(z, 1.385, 1.420) * step(-y, .000, .045) * (1 - ear); nostril = bell(np.hypot(ax - .012, z - 1.531) / .012) * step(-y, .120, .135); scalp = step(z, 1.640, 1.668); cut = reg(u, v) + .0030 * mid + .0016 * sml; raw = step(-cut, -.001, .007) * (1 - .6 * ear)
    c = bare(G, 130, .14 + .16 * scalp + .62 * ear + .50 * bell(er / .032) * fr + .45 * spot(.046, 1.548, .020, .016) + .35 * spot(0, 1.560, .020, .020) + .60 * nostril + .42 * raw, .10 + .26 * jaw * (1 - .6 * raw) + .35 * sock + .06 * raw, .42 + .55 * raw - .20 * scalp, .55 * step(z, 1.585, 1.62) + .40 + .5 * scalp + .3 * ear + .5 * raw, .10 * jaw)
    stub, pore = hairs(q, .0021, .62, .0019, .00021, np.where(u < 0, -1.9, -1.24), 133); beard = jaw * step(-lip, .003, .008) * step(mid, -.75, .1); c = mix(c, c * .50, .60 * pore * beard); mc, _ = plates(q * (1., 1.12), .00150, 261); mc = step(mc, .00030, .00004) * out; po, pn = pores(G, 150, .0022, (.00030, .00066)); po = po * out * (.45 + .55 * np.clip(spot(.030, 1.548, .026, .022) + spot(0, 1.462, .030, .016) + .7 * bell(u / .022) * step(z, 1.52, 1.53) + .5 * step(z, 1.60, 1.61) + .4 * raw, 0, 1)); c = mix(c, c * (.52, .44, .38), .60 * po)

    # ---- how thick today's white lies
    sw, push, drop = runs(q, SWEAT, 140, stop=cs * step(dc, .0030, .0008)); tw, tpush, _ = runs(q, TEARS, 180); nw, npush, _ = runs(q, NECK, 210); sw, push = sw * fr, push * fr; tw, tpush = tw * fr * step(e, .002, .005), tpush * fr
    b1, c1, d1, r1, t1, h1 = strokes(q, 220, .055, .022, brush_way, cell=.0145, keep=lambda a, b_, r: reg(a / K, b_ / K) > .0060 + .010 * r); topw = step(z, 1.640, 1.660); i = np.nonzero(topw > 0)[0]
    if len(i):
        o = strokes(np.c_[x[i], -y[i]] * K, 230, .062, .024, lambda a, b_: 1.45 + 0 * a)          # over the skull from front to back
        for a, w in zip((b1, c1, d1, r1, t1, h1), o): a[i] = a[i] * (1 - topw[i]) + w * topw[i]
    fb, fc, fd, _, ft, fh = strokes(q, 240, .058, .0165, finger_way, cell=.0125, spread=.34, bristle=620., keep=lambda a, b_, r: (np.abs(reg(a / K, b_ / K) - .002) < .0095) & (r < .17), fray=.003); ed = step(cut + .0055 * mid + .0030 * sml + .0022 * c1, -.006, .013)          # towards the edge he only dabbed it on, and a few times drew it out with a dry finger
    ridge = bell(d1 - .0009, .0007) * h1; swipe = np.maximum.reduce([smear(q, (-.062 - .004 * k, 2.055 + .012 * k), 140, .055, .0050, 250 + k) for k in range(3)]); wipe = np.maximum.reduce([smear(q, (a * K, b_ * K), w, l, .0052, 254 + k) for k, (a, b_, w, l) in enumerate(((.079, 1.474, -74, .046), (.0885, 1.480, -76, .054), (.0985, 1.486, -78, .050), (.108, 1.495, -80, .038), (-.058, 1.449, -100, .034), (-.067, 1.456, -98, .042), (-.076, 1.461, -96, .036)))])          # fingers wiped on the neck
    ft = np.clip(.5 + .5 * ft, 0, 1); cover = np.maximum(ed, fh * torn(.75 * fb + .65 * fc + .85 - 1.45 * ft ** 1.3, .16) * step(fd + .0010 * fb, .0002, .0014) * (.46 - .22 * ft)); cover = np.maximum(cover, .62 * wipe * (cut < .004)) * (1 - ear * step(sml + .6 * mid + .5 * fb - .55 * step(k2, 20, 70), -.35, -.10)); white = cover * out
    zone = np.maximum.reduce([.34 * step(au, .044, .064) * step(z, 1.560, 1.585), .40 * step(hl, -.026, -.006), .34 * hill * step(z, 1.598, 1.606) * fr, .30 * spot(0, 1.563, .013, .018), .42 * spot(.050, 1.552, .018, .012), .40 * spot(0, 1.458, .024, .012), .30 * step(cut, .020, .004), .30 * step(z, 1.648, 1.668), .30 * spot(0, 1.527, .020, .006), .22 * spot(.062, 1.50, .020, .030), .50 * nostril])
    loss = step(.62 * blot + .30 * mid + .26 * sml + .40 * b1 + .07 * tooth + zone, .54, .66)          # worn through: hard edges, along the bristles
    near = cs * step(dc, .0062, .0014) * (1 - .8 * np.maximum(sw, .7 * push)); pd, pr = plates(q * (1., .8), .0027, 260); crack = step(pd, .00026, .00006) * step(near + .30 * sml, .20, .50); flake = step(pr, 1 - .40 * near * (1 + mid), 1.01 - .40 * near * (1 + mid)) * (near > .10); gap = torn(cs * (.00062 + .00100 * cs) * (1 + 1.25 * jag) - dc, .00016); core = torn((.00016 + .00036 * cs) * (.9 + .75 * run_ + .4 * jag) - dc, .00014) * step(1.7 * cs + .5 * run_, .30, .55)
    T = white * (1 + .30 * (r1 - .5) * step(d1, 0, .0030) + .15 * c1 + .18 * mid + .10 * big + .05 * ridge + .14 * push) + 2.5 * ed * (1 - ed) * (sml + .7 * b1 + .35 * tooth + .4 * grain) - .55 * loss - .50 * flake - 1.1 * gap - .50 * step(lip, .0015, .0050) - .16 * scalp - .40 * step(hl, -.010, .004) - .30 * swipe - .70 * rim - .28 * po * (1 - .5 * white)
    T = np.where(sw > 0, T + sw * (np.clip(.40 + .60 * sml + .35 * mid + .24 * n2(U * 900, V * 60, 141), .04, .80) - T), T); T = T - .5 * tw; k = T + .12 * grain + .07 * tooth + .17 * b1 + .10 * val - .09 * mc; aw = (.52 * step(k, .08, .26) + .45 * step(k, .40, .58)) * (white > .02)          # a thin wash first, the solid coat in torn islands on it
    film = step(cut, -.006, .006) * np.clip(.70 + .9 * sml + .5 * val + .3 * tooth - .45 * loss, 0, 1) * (1 - .6 * rim) * out * (1 - .6 * ear)
    c = mix(c, FILM * (1 + .12 * mid + .12 * sml + .08 * grain)[:, None], .62 * film); wc = mix(tile(THIN), WHITE, step(k + .25 * sml, .50, 1.25)) * (1 + .085 * b1 + .04 * c1 + .045 * grain + .03 * tooth + .05 * big - .07 * mc)[:, None]; wc = mix(wc, wc * (.94, .88, .73), .55 * step(cloud + .3 * sml, .0, .16)); c = mix(c, wc * np.where((beard > 0)[:, None], 1 - (.26 * beard * step(mid, -.5, .3))[:, None] * np.array([1, .93, .86]), 1), aw); c = mix(c, c * (.52, .43, .33), .62 * po * aw * (.3 + .7 * pn)); c = mix(c, c * (.50, .41, .33), .62 * crack); c = mix(c, c * (.70, .70, .72), .50 * pore * beard); c = mix(c, (.50, .465, .40), .50 * stub * beard)
    bed = sw * step(n2(U * 1100, V * 45, 142) + .7 * sml, -.35, .45); c = mix(c, THIN * (.88, .85, .79), .66 * bed); c = mix(c, c * (.60, .50, .40), .30 * (sw - bed) + .50 * drop + .85 * 4 * sw * (1 - sw) * step(sml + .4 * mid, -.35, .15)); c = mix(c, WHITE * .97, .35 * push * (aw > .3) * step(sml, -.3, .2))          # what the sweat carried down dries in the drop; the paint it pushed aside stands as a wall

    # ---- teal: an 8 mm brush, drawn away from the eye; the ghost of yesterday's shape beside it, rubbed outwards at his right eye
    tb, tc_, td, tr, _, _ = strokes(q, 270, .034, .0095, eye_way, spread=.22, bristle=900); tm = fbm(np.c_[U * 60, V * 34, 0 * U], 3, 272); gh = teal + .0044 + .0016 * n2(U * 45, V * 45, 273); ghost = (.26 * bell(gh, .0009) * step(tooth + sml, -.5, 0) + .12 * step(gh, -.0004, .0004)) * step(sml + mid, -.3, .4) * (teal < 0) * fr
    soft = .0004 + .0016 * step(n2(U * 34, V * 34, 274), -.1, .5); t = teal + .0008 * tb + .0006 * tc_; te = step(t, -.6 * soft, soft) * (.72 + .22 * step(teal, .0008, .0055) + .20 * (tr - .5) + .20 * tb + .12 * tc_ + .18 * tm + .12 * bell(td - .0008, .0006)); te -= .62 * gap + .62 * tw + .16 * hill * step(tm, -.1, .3) + .30 * loss; te *= step(t, -.7 * soft, 0 * soft); at = .96 * step(te + .10 * grain + .08 * tooth, .12, .52) * (1 - .8 * rim)
    rub = np.maximum.reduce([smear(q, (-.060 - .002 * k_, 2.203 - .010 * k_), 196 + 9 * k_, .036, .0048, 276 + k_) for k_ in range(2)]) * fr * (1 - at); below = tw * step(-teal, -.003, .001)
    tc = mix(tile(TEAL), (.024, .090, .092), .80 * step(.6 * tm + .6 * tb, .0, .45)); tc = mix(tc, (.007, .030, .034), .65 * step(-tm - .3 * tb, .05, .40)); c = mix(c, (.105, .165, .150), np.maximum(ghost, .42 * rub)); c = mix(c, tc * (1 + .10 * grain + .08 * tooth)[:, None], at); c = mix(c, (.070, .125, .117), .72 * below * np.clip(.8 + .6 * sml, 0, 1))
    # black grease round the eyes, thumbed on under the hood and into the inner corner: it makes them jump out
    ring = np.clip(step(e + .0012 * sml + .0005 * tb, .0125, .0050) * (.78 + .22 * step(ev[:, 1], -.002, .005)) + .85 * bell(np.hypot((ev[:, 0] + .0200) / .0085, (ev[:, 1] - .001) / .0085)), 0, 1) * fr * (1 - .85 * rim) * step(sml * .5 + tb * .3 + tooth * .2, -.55, -.15) * out; c = mix(c, mix(tile((.013, .026, .028)), (.0065, .0100, .0105), step(e, .0085, .0030)) * (1 + .25 * sml + .12 * grain)[:, None], .95 * ring)
    # ---- red bows and tears: one full brush each, set down and drawn out: covering, clean outline, only the end of the stroke runs dry
    d = np.maximum(bow_, tear); al_ = np.where(bow_ > tear, step(au, .036, .046), step((V / K - 1.5560) + .28 * (au - .0635), .004, .013)); rb = np.where(bow_ > tear, n2(V * 900 + U * 200 * sd, U * 60, 280), n2(U * 900 + V * 250 * sd, V * 60, 281)); r_ = 1.05 + .10 * tm - .95 * al_ * step(rb - .30 * step(d, .0030, .0006), .22, .50) - .9 * torn(cs * (.00030 + .00045 * cs) * (1 + jag) - dc, .00014) - .35 * sw - .8 * flake * step(pr, .93, .94)
    ar = .97 * step(d, -.00022, .00022) * step(r_ + .10 * grain, .30, .55); c = mix(c, (.33, .150, .115), .20 * bell(d + .0030 + .0012 * n2(U * 50, V * 50, 283), .0008) * (d < 0) * step(tooth + sml, -.4, .1)); c = mix(c, mix(mix(tile(RED), (.245, .032, .023), .8 * step(.5 * rb + tm, .15, .6)), (.115, .013, .012), .7 * step(-tm - .3 * sml, .05, .4)) * (1 + .08 * grain + .06 * tooth)[:, None], ar)

    # ---- lips: thick, dry; one sweep of the brush each, thin where he licks and talks, split across in a few places
    th = np.arctan2(u, 1.575 - z); upper = rest[:, 2] > 1.5015; s = th * .078 * K + .37 * upper; lb = n2(th * 26, lip * 300, 290, 5. * upper); rag = step(n2(th * 8, 5. * upper, 294), -.05, .40); ld = lip + .00032 * n2(th * 60, 5. * upper, 293) + rag * (.0011 * lb + .0006 * tooth); creep = splits(s, -lip, .0034, .0041, .42, .00020, 296) * (lip < .0004) * step(-lip, .0036, .0022)
    sp = splits(s + .0016 * n2(th * 9, 5. * upper, 298), lip, .0115, .0088, .50, .00058, 292) * out; ld = np.where(out, ld, -.05); _, lr = plates(np.c_[s, lip], .0042, 297); bald = step(lr + .16 * step(lip, .006, .011) + .25 * blot, 1.05, 1.06) * step(lip, .0045, .0065); a_ = step(ld, -.0002, .0004 + .0014 * rag) * (.74 + .26 * step(lip, .0002, .0045)) + .14 * lb + .16 * tm + .10 * sml - 1.1 * bald - .55 * torn(cs * .0005 * (1 + jag) - dc, .00014); al = .97 * step(a_ + .10 * grain + .08 * tooth, .22, .58) * step(ld, -.0003, .0001)
    c = mix(c, (.42, .235, .185), .30 * bell(np.minimum(lip, 0), .0040) * step(sml + .5 * mid + .5 * tooth, .0, .3) * fr * step(wax, 0, -.004) * out); c = mix(c, (.30, .085, .065), .40 * creep * fr); c = mix(c, np.array([.285, .150, .112]) * (1 + .15 * sml)[:, None], .85 * bald * out); lc = mix(tile(LIP), (.225, .030, .022), .7 * step(sml + .5 * lb, .0, .45)); lc = mix(lc, (.082, .013, .012), .70 * step(-tm - .4 * lb, .0, .40)); c = mix(c, lc * (1 + .10 * grain + .08 * tooth)[:, None], al); c = mix(c, (.034, .013, .012), .88 * sp * step(lip, .0004, .0012))

    # ---- nose: wax on a real nose, pressed on with the thumb, painted red over yesterday's red, rubbed through beside the tip, dirt in its dents
    wn = fbm(G * 55, 3, 300); a_ = step(wax + .0004 * sml, -.0003, .0005); wc = mix(tile(WAX), (.150, .016, .013), .8 * step(-wn - .3 * sml, -.05, .35)); worn = step(.8 * bell(np.linalg.norm((p - (.0100, -.180, 1.5445)) / (.0085, .014, .0065), axis=1)) + .5 * bell(np.linalg.norm((p - (-.0135, -.168, 1.5300)) / (.005, .012, .004), axis=1)) + .34 * blot + .22 * sml + .10 * tooth, .50, .58); under_ = step(.5 * blot + .3 * sml + .10 * tooth + .9 * worn, .62, .72); wc = mix(wc, np.array([.235, .062, .042]) * (1 + .15 * sml + .1 * tooth)[:, None], .85 * worn); wc = mix(wc, np.array([.330, .165, .105]) * (1 + .12 * grain)[:, None], .75 * under_ * worn)
    wp, _ = plates(np.c_[np.arctan2(x, .135 + y) * .020, z * K], .0085, 303); wcr = step(wp, .00050, .00014) * a_ * step(wn + .5 * mid, .02, .16); wc = mix(wc, (.045, .015, .012), .80 * wcr); c = mix(c, (.38, .185, .140), .26 * bell(np.minimum(wax, 0), .0030) * (1 - a_) * step(sml + .5 * tooth, -.1, .3) * fr); c = mix(c, wc * (1 + .07 * grain)[:, None], a_)
    seam = bell(wax - .0001, .00055) * fr; c = mix(c, (.045, .020, .015), .82 * seam * step(mid + .3 * tooth, -.5, -.1)); c = mix(c, (.095, .018, .014), .50 * bell(wax - .0018, .0014) * a_)

    # ---- lids: red and wet at the edge; crust in the corners of eyes and mouth; grey brows matted with paint; blackheads
    c = mix(c, (.235, .078, .058), .80 * rim)
    i = np.nonzero(bell((z - 1.5878 + .20 * np.maximum(au - .040, 0)) / .0075) * step(au, .014, .019) * step(au, .056, .050) * fr > .05)[0]; bh = np.zeros(n)
    if len(i): s_ = np.sign(u[i]); a = np.interp(au[i], (.014, .026, .040, .054), (1.25, .60, .12, -.45)); a = np.where(s_ > 0, a, np.pi - a); bh[i] = np.maximum.reduce([hairs(q[i], .0068, .72, .0046, .00029, a, 341 + k_, .38)[0] for k_ in range(4)]) * bell((z[i] - 1.5878 + .20 * np.maximum(au[i] - .040, 0)) / .0058) * step(au[i], .014, .020) * step(au[i], .056, .048)
    c = mix(c, mix(tile((.225, .200, .160)), (.075, .110, .108), at * .8), .72 * bh); plug, _ = kit_drops(G + .7, .0042, .55, .00025, .00060, 1.5, .4, 345); c = mix(c, (.070, .052, .038), .62 * plug * (spot(.021, 1.545, .012, .016) + .6 * spot(0, 1.462, .020, .012) + .35 * step(z, 1.598, 1.606) * fr + .5 * raw) * (1 - al) * (1 - a_ * .5) * step(mid, -.4, .2) * out)
    crust = np.maximum(bell(np.hypot(ax - .0435, z - 1.5232) / .0032), .8 * bell(np.hypot((ev[:, 0] + .0185) / .0026, (ev[:, 1] + .0030) / .0020))) * fr; crust = step(crust + .45 * sml + .30 * grain + .15 * tooth, .62, .78) * step(crust, .12, .3) * out; c = mix(c, (.345, .270, .165), .70 * crust)

    # ---- creases: the crack itself, black with what has run into it for years
    deep = step(1.6 * cs, .2, 1.) * (1 - .7 * rim); c = mix(c, c * (.62, .52, .43), .50 * cs * bell(dc, .0011 + .0016 * cs) * np.clip(.7 + .9 * jag, 0, 1.2) * (1 - .6 * al) * (1 - .7 * ring)); c = mix(c, CRACK * np.where((al > .5)[:, None], (1.1, .5, .6), 1.), .90 * core * deep * (1 - .6 * ring))

    # ---- hairline: cropped stubble of dyed hair between which grease and dust sit; dense where the locks begin
    dn = step(hl + .0045 * mid + .0020 * sml, -.026, .002) * (1 - ear) * out; i = np.nonzero(dn > .01)[0]; hr = np.zeros(n); hp = np.zeros(n)
    if len(i):
        lean = np.interp(z[i], (1.54, 1.58, 1.64), (-.9, -.15, .55))
        for w, Q, a in ((1 - topw[i], q[i], np.where(u[i] > 0, lean, np.pi - lean)), (topw[i], np.c_[x[i], -y[i]] * K, np.where(x[i] > 0, -1.25, -1.89))):
            j = np.nonzero(w > .02)[0]
            if not len(j): continue
            for s_ in range(6): r = hairs(Q[j], .0060, .04 + .92 * dn[i[j]], .0038 + .0004 * s_, .00031, a[j], 351 + s_, .42); hr[i[j]] = np.maximum(hr[i[j]], w[j] * r[0] * (.55 + .45 * ((s_ * 37) % 5) / 4)); hp[i[j]] = np.maximum(hp[i[j]], w[j] * r[1])
    c = mix(c, c * (.55, .36, .30), .80 * dn ** 1.3 * np.clip(.75 + .8 * sml + .4 * tooth, 0, 1)); c = mix(c, (.060, .036, .026), .55 * dn ** 2 * step(mid + .5 * sml, -.3, .2)); hc = mix(tile((.090, .020, .013)), (.170, .090, .062), step(noise3(G * 260, 361), .25, .6)); hc = mix(hc, (.035, .012, .009), .7 * step(dn, .5, 1.)); c = mix(c, c * .55, .5 * hp); c = mix(c, hc, .88 * hr)

    # ---- dirt
    b_ = fbm(G * 48, 4, 320); streak = .55 * b1 + .45 * c1 + .16 * tooth + .16 * grain; soot = np.maximum.reduce([smear(q, (.066 + .009 * k_, 2.128 - .012 * k_), -128 + 5 * k_, .058, .0062, 321 + k_) for k_ in range(3)] + [smear(q, (-.020 - .014 * k_, 2.322 + .004 * k_), 160 + 6 * k_, .044, .0064, 325 + k_) for k_ in range(2)] + [.85 * smear(q, (-.050 + .006 * k_, 2.272 + .0135 * k_), 9 - 4 * k_, .082 - .010 * k_, .0072, 327 + k_) for k_ in range(3)]) * (1 - at) * (1 - al) * step(b_ + .5 * mid + .3 * tooth, -.25, .05); rand = 1 - step(au, .078, .050) * step(z, 1.455, 1.480) * step(z, 1.665, 1.640)
    smut = step(1.0 * cloud + .40 * b_ + .45 * streak, .02, .46) * (.34 + .22 * rand) + .20 * step(blot + .5 * b_ + .35 * streak, .10, .34); D = smut + .24 * dip * fr * step(b_ + streak, -.3, .2) + .10 + .10 * rand + .34 * topw * step(blot + .5 * b_ + .4 * streak, -.06, .22) + .30 * swipe * step(b_ + streak, -.3, .1) + .10 * loss + .34 * dn * step(b_ + .4 * tooth, -.3, .2) + ear * (.30 + .30 * step(cloud + .5 * b_, -.1, .2) + .75 * step(-k2, -10, 26) + 1.1 * step(ao, .66, .20)) + .45 * cs * bell(dc, .0016) * step(jag, -.5, .2)
    D += .30 * bell(np.minimum(wax, 0) + .0015, .0032) * (1 - a_) * fr * step(b_ + .5 * tooth, -.2, .2) + a_ * (.14 + .50 * step(-wn - .2 * tooth, .02, .24) + .25 * step(z, 1.538, 1.528)); D *= 1 - .5 * np.maximum(sw, tw); D = np.clip(D + .55 * soot, 0, 1.4); D = np.where(out, D, 0) * (1 - .45 * al) * (1 - .6 * rim) * (1 - .55 * ar) * (1 - .7 * raw)
    dd = np.clip(D * (1 + .55 * grain + .40 * sml + .35 * tooth), 0, 1.3); fm = 1 - np.exp(-1.15 * dd ** 1.3); c = c * (1 - .16 * np.clip(dd, 0, 1))[:, None]; c = mix(c, mix(tile(GRIME), SOOT, .30 * step(D, .5, 1.1)) * (1 + .2 * sml)[:, None], .86 * fm * (1 - .45 * a_ * (1 - seam)))
    # the neck: never painted, never washed: ruddy and yellow, pale on the cords, brown in every fold, and what ran down from above
    nk = raw * (1 - ear) * out; flesh = c * mix(tile((.66, .57, .50)), (.86, .80, .74), step(k2 + 25 * sml, 4, 46)); flesh = absorb(flesh, .30 * step(blot + .3 * sml, .0, .3), BLOOD); lay = step(.8 * org(G, 19, 330, 5) + .25 * b_ + .45 * (.6 * grain + .5 * tooth), -.02, .20) * .46 + .50 * step(-k2, 2, 40) + .35 * npush + .40 * step(v, 1.432, 1.405) + .16; lay = np.clip(lay * (1 - .6 * nw), 0, 1.2)
    flesh = mix(flesh, (flesh @ np.array([.3, .55, .15]))[:, None] * np.array([1.12, .98, .84]), .45); flesh = mix(flesh, np.array([.072, .050, .034]) * (1 + .25 * sml + .15 * tooth)[:, None], .80 * (1 - np.exp(-1.2 * lay ** 1.2))); c = mix(c, flesh, nk * (1 - .55 * aw)); c = mix(c, CRACK, .80 * core * nk)

    c = mix(c, c * np.array([.74, .70, .64]) * (1 + .12 * mid)[:, None], ear * out)          # ears as dirty as the neck they belong to

    # ---- the dark that belongs to him
    c = c * (1 - .50 * sock ** 1.5 * (1 - .5 * rim))[:, None]; low = step(v, 1.425, 1.385); c = c * (1 - .45 * low)[:, None]
    wet = step(rest[:, 1], -.128, -.138) * step(sml, -.1, .3); c = np.where(out[:, None], c, np.array([.0115, .0066, .0062]) * (1 + .45 * sml + .25 * mid)[:, None] * mix(tile((1., 1., 1.)), (1.9, 1.15, 1.05), step(b_, .0, .4)))
    # ---- shine and relief
    ro = .56 + .05 * mid + .07 * nk * step(b_ + .4 * tooth, -.4, .1); ro = to(ro, .52 + .10 * step(k, .5, 1.1) + .06 * b1 - .07 * step(cloud, -.1, -.4), aw); ro = to(ro, .34, .92 * np.maximum(sw, .8 * tw)); ro = ro - .14 * nw * nk; ro = to(ro, .60 - .04 * tm, at); ro = to(ro, .82, ring); ro = to(ro, .55 - .05 * tm, ar); ro = to(ro, .43 + .07 * lb, al); ro = to(ro, .75, sp); ro = to(ro, .42 + .10 * wn + .06 * sml + .14 * worn, a_); ro = to(ro, .34, rim); ro = to(ro, .78, .72 * fm * (1 - nk)); ro = to(ro, .70, .8 * core); ro = to(ro, .62, dn * .8); ro = np.where(out, ro, np.where(wet > .5, .55, .94)) + .03 * grain
    h = aw * (.000080 * b1 + .000040 * c1 + .000070 * ridge) + .00010 * step(k, .30, .56) * (white > .02) - .00009 * crack - .00022 * core - .00007 * gap - .00011 * po * (1 - .3 * aw) - .00004 * mc + .000028 * grain + .000018 * tooth + .00006 * stub * beard + .00006 * push * aw - .00003 * sw + at * (.00004 * tb + .00006 * step(teal, .0002, .0010)) + ar * .00009 + al * (.00010 + .00004 * lb) - .00026 * sp + a_ * (.00030 * wn + .00012 * sml - .00010 * worn) - .00025 * seam - .00016 * wcr + .00004 * fm * b_ + .00010 * bh + .00010 * crust * (1 + sml) + .00012 * hr - .00006 * plug
    occ = np.where(out, .35 + .65 * ao, .45 * ao * step(-rest[:, 1], .105, .135)); return dict(col=np.clip(c, .006, .72), rough=np.clip(ro, .28, .95), metal=np.where(out | (wet > .5), 0., 1.), h=np.where(out, h, 0), shade=np.full(n, .50), occ=occ)

# ------------------------------------------------------------------ hands
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky"); _hand = {}
def fingers(side):
    """the sculptor's unsculpted hand (frame, finger shares, nail frames), the bulge of the finished hand at 3.5 and 12 mm; once"""
    if side not in _hand:
        import hands as HA, kit; H = HA.shape(HA.Hand(side)); co, _ = body.load(3); x = (co[H.i].astype(float) + np.load(bake.C + "d_hands.npz")["d"][H.i]) * HA.K; t = H.t if side > 0 else H.t[:, ::-1]; n = kit.vertex_normals(x, np.ascontiguousarray(t)); H.k1, H.k2 = (bulge(x, t, n, s) for s in (.0035, .012)); _hand[side] = H
    return _hand[side]
def cracks(H, x, n, own, nail):
    """the sculptor's own creases (hands.Relief) drawn again a third as wide: where the dirt really sits. 0..1.3"""
    import hands as HA
    class Thin(HA.Relief):
        def mark(R, k, i, v): R.m[k][i] = np.maximum(R.m[k][i], np.clip(v, 0, 1.3))
        def groove(R, i, d, w, a): return np.minimum(a, 1.3) * bell(d, .14 * w + .16)
        def fold(R, pts, w=1.3, a=1.2, lip=.3, ends=(.2, .3), wob=1.0, mark="crease"): HA.Relief.fold(R, pts, .26 * w, min(a, 1.2), lip, ends, wob, mark)
        def lines(R, i, deg, stp, w, k): return HA.Relief.lines(R, i, deg, stp, .62 * w, k)
    R = Thin(H, x, n, own, .16); R.m["nail"] = nail.copy(); R.fingers(); R.palm(); R.skin(); return R.m["crease"]
def hand(X, mm, side):
    """the paint he puts on with the brush only reaches the backs, and by noon it is worn off everything that touches something: beneath it old brown-grey skin, veins, spots, black in every crease.
    Everything lies in the hand's own frame (thumb side A, along L), so nothing changes where two islands of the map meet"""
    import hands as HA
    H = fingers(side); P = X["P"]; n = len(P); G = P + (0, 0, 3.1 * side); xm = HA.to_frame(X["rest"], side); v = xm * .001; A, L = v[:, 0], v[:, 2]; i, b, _ = H.bvh.closest(xm); i = H.t[i]; on = lambda a: np.einsum("nk,nk...->n...", b, a[i]); n0 = unit(on(H.n0)); own = on(H.own); k1, k2 = np.clip(on(H.k1), -300, 300), np.clip(on(H.k2), -150, 150)
    back = step(-n0[:, 1], -.35, .45); palm = 1 - back; ao = X["ao"]; tile = lambda c: np.tile(np.asarray(c, float), (n, 1)); nail, vein, kn, cre = (np.clip(X["m_" + k], 0, 1) for k in ("nail", "vein", "knuckle", "crease")); d = X["m_paint"] * HA.K; ck = np.clip(cracks(H, xm, n0, own, nail), 0, 1.3)
    # which finger, how far along it (0 root joint .. 3 tip); place on its nail: nu root 0 .. 1 where it leaves the skin, nv -1..1 across
    t_ = np.zeros(n); best = np.full(n, 99.); f_ = np.zeros(n, int); nu = np.full(n, -9.); nv = np.full(n, 9.); nd = np.full(n, 99.)
    for k, f in enumerate(FINGERS):
        J = HA.JO[f]
        for s in range(3): ab = J[s + 1] - J[s]; t = np.clip((xm - J[s]) @ ab / (ab @ ab), 0 if s else -.5, 1 if s < 2 else 1.3); D_ = np.linalg.norm(xm - J[s] - t[:, None] * ab, axis=1); m = D_ < best; best[m] = D_[m]; t_[m] = s + t[m]; f_[m] = k
        c0, m0, u_, v_ = H.nail[f]; r0, r1, a0, a1 = HA.NAIL[f]; w = xm - c0; m = np.linalg.norm(w, axis=1) < 22; m &= f_ == k; nu[m] = ((w @ u_ - r0) / (r1 - r0))[m]; nv[m] = ((w @ v_ - (a0 + a1) / 2) / ((a1 - a0) / 2))[m]; nd[m] = np.abs(w @ m0)[m]
    tip = step(t_, 2.15, 2.75); mid, sml, grain, tooth = fbm(G * 42, 4, 402), fbm(G * 130, 3, 403), fbm(G * 620, 2, 404), noise3(G * 1100, 407); blot = org(G, 34, 405, 4); q = np.c_[A, L] * HA.K; b_ = fbm(G * 65, 4, 430); e = step(nail, .50, .85)

    # ---- old skin
    c = bare(G, 410, .13 + .04 * kn + .08 * tip + .06 * palm, .10 + .02 * kn + .03 * tip, .62 + .30 * palm, (1.05 + .4 * step(sml, 0, .3)) * back * (1 - .75 * kn), .62 * vein * back) * .70; c = mix(c, np.array([.215, .145, .090]) * (1 + .12 * sml)[:, None], .55 * palm * step(mid, -.5, .2)); po, _ = pores(G, 408, .0026, (.00030, .00060)); mc, _ = plates(np.c_[A * (1 + .25 * back), L] * K, .0026, 409); mc = step(mc, .00042, .00006) * (1 - e) * (.45 + .55 * step(mid, -.4, .3)); c = mix(c, c * (.62, .54, .46), .42 * po * (1 - e) + .42 * mc)
    c = c * (1 - .10 * step(-k2, 5, 80) + .10 * step(k2 + 20 * sml, 15, 90))[:, None]; hr, _ = hairs(q, .0068, .55, .0050, .00022, np.full(n, 1.35), 415, .45); fur = back * (1 - e) * np.maximum(step(L, .118, .100) * step(A, -.075, -.045), .8 * bell(t_ - .55, .30) * (t_ > .05)); c = mix(c, (.085, .070, .058), .60 * hr * fur)
    # ---- the white, thin and yellow: solid where nothing touches it, dry streaks towards its edge, broken by every line of the skin, rubbed off knuckles and veins
    b1, c1, _, r1, _, _ = strokes(q, 420, .046, .015, lambda a, b: 1.57 + 0 * a, spread=.35, bristle=520.); edge = d + .0026 * c1 + .0034 * b1 + .0030 * mid + .0012 * tooth
    T = (.70 + .34 * (r1 - .5) + .22 * c1 + .26 * mid) * step(edge, -.0014, .0010) * back - .62 * step(.55 * kn + .55 * step(k1, 60, 190) + .40 * step(k2, 20, 90) + .30 * b1 + .26 * mid + .16 * sml + .05 * tooth, .46, .60) - .60 * step(.75 * blot + .35 * b1 + .2 * sml + .05 * tooth, .12, .28) - 1.2 * step(ck + .25 * tooth + .2 * sml, .28, .46) - 1.0 * nail
    k = T + .07 * grain + .05 * tooth + .34 * b1 - .16 * mc + .08 * step(-k1, 20, 120); aw = .34 * step(k, .04, .30) + .54 * step(k, .44, .66); film = back * step(d + .009 + .004 * mid + .002 * tooth, 0, .006) * np.clip(.40 + .9 * sml + .5 * tooth + .4 * b1, 0, 1) * (1 - nail)
    c = mix(c, FILM * .80, .45 * film); c = mix(c, mix(tile((.300, .232, .158)), (.415, .352, .270), step(k, .45, 1.1)) * (1 + .06 * b1 + .04 * grain + .03 * tooth)[:, None], aw); c = mix(c, c * (.62, .52, .42), .35 * po * aw)
    # ---- dirt: tools, floors, his own suit: a film on the palms and tips that the pads rub clean, a stain along the folds, black in the cracks themselves
    keep = np.clip(.62 + 1.0 * n2(A * 95 + 3.7 * f_, L * 60, 431) + .45 * b_, .10, 1); grip = step(.8 * blot + .5 * b_ + .30 * grain + .30 * tooth, -.10, .20)
    D = .26 * cre * (.4 + .6 * keep) + .40 * tip * step(b_ + .3 * tooth, -.35, .05) + palm * (.24 + .46 * grip) + .16 * kn * step(b_ + .3 * tooth, -.1, .2) + .28 * step(blot + .3 * b_ + .25 * tooth, .14, .30) * (1 - .5 * aw) + .50 * step(L + .006 * mid, .040, .012) + .26 * step(-k2, 20, 110) + .45 * step(ao + .10 * sml, .62, .25) + .17
    D = np.clip(D - .34 * palm * step(k1 + 30 * sml, 25, 130) - .22 * aw, 0, 1.4) * (1 - .8 * e); dd = np.clip(D * (1 + .50 * grain + .40 * sml + .35 * tooth), 0, 1.3); fm = 1 - np.exp(-1.25 * dd ** 1.25); c = c * (1 - .16 * np.clip(dd, 0, 1))[:, None]; c = mix(c, mix(tile(GRIME * .80), SOOT, .30 * step(D, .45, 1.1) + .25 * tip) * (1 + .2 * sml)[:, None], .88 * fm)
    line = step(ck + .14 * grain + .12 * tooth + .14 * sml, .34, .72) * (1 - e) * keep; c = mix(c, CRACK, .84 * line)
    if side < 0: c = mix(c, (.060, .105, .100), .55 * tip * np.isin(f_, (0, 1)) * step(b_ + .5 * sml + .3 * tooth, -.05, .15) * (1 - e))          # the fingers that hold the teal brush
    # ---- nails: thick, yellow, ribbed along; a pale half moon, a paler band where they leave the skin, black packed under the broken edge and into the fold round them; one died long ago
    rib = .6 * n2(nv * 9 + 7 * f_, nu * 1.2, 440) + .4 * n2(nv * 21 + 7 * f_, nu * 2.2, 441); ring_ = n2(nu * 9 + 3 * f_, nv * 1.1, 442); moon = step(.24 - .16 * nv ** 2 - nu + .02 * sml, -.02, .02) * (f_ != 4); band = step(nu + .05 * n2(nv * 3 + 5 * f_, 0., 443) + .03 * b_, .80, .86); dead = (side > 0) & (f_ == 2)
    nc = mix(tile((.255, .185, .105)), (.150, .098, .054), step(b_ + .5 * rib + .3 * step(np.abs(nv), .5, 1), -.1, .45)); nc = mix(nc, (.330, .262, .180), .55 * moon); nc = mix(nc, (.345, .275, .170), .60 * band); nc = nc * (1 + .16 * rib + .07 * ring_ + .06 * grain)[:, None]; nc = mix(nc, SOOT, .62 * bell(nu - .815 - .02 * b_ - .03 * rib, .035) * step(b_ + .3 * tooth, -.5, -.1) + .55 * step(rib + .5 * tooth, .28, .5) * step(nu, .3, .9)); nc = mix(nc, SOOT * .8, .80 * step(nu + .04 * rib + .03 * tooth, 1.10, 1.20))
    if side > 0: nc = np.where(dead[:, None], np.array([.034, .028, .025]) * (1 + .5 * b_ + .5 * rib + .3 * ring_)[:, None], nc); nc = mix(nc, (.115, .085, .055), .8 * dead * step(.16 - .10 * nv ** 2 - nu + .03 * rib, -.02, .02))
    c = mix(c, nc, e); fold = bell(nail - .38 + .10 * tooth, .20) * (nail > .03) * step(b_ + .4 * tooth, -.75, -.25); c = mix(c, (.020, .015, .011), .88 * fold); skinny = step(nu, -.16, -.03) * step(np.abs(nv), 1.05, .9) * (nd < 5) * (1 - step(nail, .1, .3)); c = mix(c, (.300, .215, .150), .40 * skinny * step(sml + .5 * tooth, -.2, .2))          # the cuticle: dry, pale, torn
    c = c * (.80 if side < 0 else .93)          # the hand on the mallet is always nearer to the lamp than the face, and it does the dirty work
    ro = to(.55 + .05 * mid, .60 + .06 * b1, aw); ro = to(ro, .80, .7 * fm); ro = to(ro, .72, .8 * line); ro = to(ro, np.where(dead, .36, .40) + .06 * rib + .08 * b_, e); ro = to(ro, .8, fold * .8) + .03 * grain
    h = aw * .000045 * b1 + .00007 * step(k, .32, .60) + .000028 * grain + .000018 * tooth - .00006 * po * (1 - e) + .00005 * hr * fur + .00005 * fm * b_ * (1 - e) - .00010 * line + e * (.00010 * rib + .00005 * ring_) - .00012 * fold + .00006 * skinny * sml; occ = .35 + .65 * ao
    return dict(col=np.clip(c, .008, .62), rough=np.clip(ro, .34, .9), metal=np.zeros(n), h=h, shade=np.full(n, .55), occ=occ)

def shin(X, mm):
    """what the tear in his left trouser leg shows: a pale old man's shin, dry, hairy, not washed this year"""
    P = X["P"]; n = len(P); a = np.arctan2(P[:, 0] - .185, -(P[:, 1] - .03)) * .055; q = np.c_[a, P[:, 2]]; mid, sml, grain, tooth = fbm(P * 38, 4, 501), fbm(P * 120, 3, 502), fbm(P * 480, 2, 503), noise3(P * 800, 505); blot = org(P, 24, 504, 4); one = np.ones(n)
    c = bare(P, 510, .20 * one, .34 * one, .35 * one, .6, .18 * bell(noise3(P * 30, 516), .10)) * .88; hr, hp = hairs(q, .0085, .75, .0070, .00032, np.full(n, -1.5), 517, .5); D = .30 + .50 * step(blot + .4 * mid + .3 * tooth, .0, .25) + .35 * step(P[:, 2] + .02 * mid, .52, .44) + .25 * step(-X["k2"], 5, 60); dd = np.clip(D * (.85 + .6 * sml + .4 * grain + .25 * tooth), 0, 1.3); fm = 1 - np.exp(-1.2 * dd ** 1.25)
    c = mix(c * (1 - .15 * np.clip(dd, 0, 1))[:, None], GRIME * .85 * (1 + .2 * sml)[:, None], .88 * fm); c = mix(c, (.040, .032, .026), .75 * np.maximum(hr, .6 * hp)); return dict(col=np.clip(c, .01, .6), rough=.64 + .14 * fm + .03 * grain, metal=np.zeros(n), h=.00004 * grain + .00006 * hr + .00006 * sml, shade=np.full(n, .5), occ=.35 + .65 * X["ao"])

def skin(X, mm):
    n = len(X["P"]); o = {}; nm = list(X["name"])
    for k, f in (("head", head), ("hand_l", lambda x, m: hand(x, m, 1)), ("hand_r", lambda x, m: hand(x, m, -1)), ("shin_l", shin)):
        i = np.nonzero(X["pi"] == nm.index(k))[0]
        if not len(i): continue
        r = f({a: v if a in ("name", "isl") else v[i] for a, v in X.items()}, mm)
        for a, v in r.items():
            if a not in o: o[a] = np.zeros((n,) + v.shape[1:])
            o[a][i] = v
    return o
