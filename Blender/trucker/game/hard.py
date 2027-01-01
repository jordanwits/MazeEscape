"""Light meshes of everything hard on him: boots and soles, belt, buckle, wallet chain, zip, buttons, cap and aviators. See ../GAME.md; taken over from ../nurse/game/hard.py

    python hard.py          writes cache/hard.pkl (the contract) and cache/hard_src.pkl (for hard_bake.py: where every triangle lies on the sculpts' own maps)

The sculpts are regular grids (boots_tex.py, belt.py, cap.py, shades.py), so a light part is a choice of their rows and columns and keeps their unwrap: only whole islands are shifted, scaled and turned into the atlas.
Belt, buckle, chain, zip and buttons get the weights of the cloth they lie on: from cache/garments.pkl once the garments are there, until then from the nearest skin."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
from game_base import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
import boots as BT
from sculpt import ss
import wrist
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); FIN = HERE + "/../cache/final/"
RES = 4096; RECT = (0, 1228); GAP = 24          # own strip of the cloth atlas: its lowest 1228 rows
COLS = 54          # segments round a boot
SHAFT = 118          # the boot ends at this row of the sculpt: 3 to 4 cm inside the trouser leg
WIRE = 1.24          # the glasses' wire is this much thicker than in the sculpt, or it breaks up at three metres
TILE, PITCH = 24, .0042          # teeth in one tile of the zip's map, distance tooth to tooth
PROF = np.array([(-.0029, .0010), (-.0004, .0019), (.0027, .0011), (.0025, -.0011), (-.0029, -.0014)])          # the ribbon that carries the teeth: across the zip, out of the vest
BTN = np.array([(0, .0021), (.0021, .0021), (.0030, .0024), (.0036, .0030), (.0045, .0031), (.0052, .0025), (.0053, .0016), (.0048, .0006), (.0030, .0002)])          # a button's profile (shirt.py): distance from the middle, height
BTN_S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(BTN, axis=0), axis=1))]

# ---------------------------------------------------------------- grids
class Grid:
    """points, normals and own uv of one sculpted grid"""
    def __init__(s, P, N, U): s.P, s.N, s.U = (np.array(q, float) for q in (P, N, U))
    def take(s, r, c=None): c = range(s.P.shape[1]) if c is None else c; return Grid(*(q[np.ix_(r, c)] for q in (s.P, s.N, s.U)))
    def sides(s, n):
        """another number of sides, on the same roundness; the last column repeats the first"""
        x = np.arange(s.P.shape[1]); f = lambda q: CubicSpline(x, q, axis=1)(np.linspace(0, x[-1], n + 1)); return Grid(f(s.P), unit(f(s.N)), f(s.U))
    def along(s, n):
        """another number of rows"""
        x = np.arange(len(s.P)); f = lambda q: CubicSpline(x, q, axis=0)(np.linspace(0, x[-1], n + 1)); return Grid(f(s.P), unit(f(s.N)), f(s.U))
    def thick(s, k): c = s.P[:, :-1].mean(1, keepdims=True); return Grid(c + (s.P - c) * k, s.N, s.U)
class Source:
    """reads the grids of one finished part one after the other"""
    def __init__(s, name): d = np.load(FIN + name + ".npz"); s.d, s.k = d, 0; s.co, s.n, s.uv = (d[k].astype(float) for k in ("co", "nrm", "uv"))
    def next(s, r, c): i = slice(s.k, s.k + r * c); s.k += r * c; return Grid(s.co[i].reshape(r, c, 3), s.n[i].reshape(r, c, 3), s.uv[i].reshape(r, c, 2))
    def end(s): assert s.k == len(s.co), "the grids do not add up"
def spread(P, n, axis, even_=.6, soft=6):
    """n + 1 rows or columns, closer together where the surface bends"""
    q = gaussian_filter1d(P, soft, axis=axis, mode="wrap" if axis == 1 else "nearest"); k = np.linalg.norm(np.gradient(np.gradient(q, axis=axis), axis=axis), axis=-1).mean(1 - axis) ** .5; k = gaussian_filter1d(k, soft); l = np.linalg.norm(np.gradient(P, axis=axis), axis=-1).mean(1 - axis); w = k / k.mean() + even_ * l / l.mean(); w = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2)]; return np.unique(np.interp(np.linspace(0, w[-1], n + 1), w, np.arange(len(w))).round().astype(int))
def rows(P, tol, most=99, keep=()):
    """as few rows as possible, none of the dropped ones further than tol from the straight line between those kept"""
    n = len(P); got = sorted({0, n - 1, *keep})
    while len(got) - 1 < most:
        w, at = 0, None
        for a, b in zip(got[:-1], got[1:]):
            if b - a < 2: continue
            i = np.arange(a + 1, b); ab = P[b] - P[a]; t = np.clip(((P[i] - P[a]) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1); e = np.linalg.norm(P[i] - P[a] - t[..., None] * ab, axis=-1).max(1)
            if e.max() > w: w, at = e.max(), i[e.argmax()]
        if w <= tol: break
        got = sorted(got + [at])
    return np.array(got)
class Part:
    """collects light grids. isl: which island of the atlas a triangle belongs to; first: the one of several copies that is baked; tag: for the weights"""
    def __init__(s, name, group="Body", mat="cloth"): s.name, s.group, s.mat = name, group, mat; s.x, s.n, s.t, s.u, s.i, s.b, s.g = [], [], [], [], [], [], []; s.k = 0
    def tris(s, x, n, t, u, isl, smooth=False, tag=0, first=True):
        """x points, n normals, t triangles, u uv per corner"""
        f = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]); ok = np.linalg.norm(f, axis=1) > 2e-10; t, u, f = t[ok], u[ok], f[ok]
        if (f * n[t].sum(1)).sum() < 0: t, u = t[:, [0, 2, 1]], u[:, [0, 2, 1]]
        key = np.round(x * 1e6).astype(np.int64) if smooth else np.c_[np.round(x * 1e6), np.round(n * 40)].astype(np.int64); _, a, b = np.unique(key, axis=0, return_index=True, return_inverse=True); t = b.reshape(-1)[t]; x, n = x[a], n[a]; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0]); t, u = t[ok], u[ok]
        if smooth: n = kit.vertex_normals(x, t.astype(np.int32))
        a, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); x, n = x[a], n[a]; s.x.append(x); s.n.append(n); s.t.append(t + s.k); s.u.append(u); s.i += [isl] * len(t); s.b += [first] * len(t); s.g.append(np.full(len(x), tag)); s.k += len(x)
    def grid(s, G, isl, smooth=False, tag=0, first=True):
        r, c = G.P.shape[:2]; i = np.arange(r * c).reshape(r, c); a, b, d, e = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; P = G.P.reshape(-1, 3); w = np.linalg.norm(P[a] - P[d], axis=-1) <= np.linalg.norm(P[b] - P[e], axis=-1); w = w.ravel()          # the shorter diagonal
        q = lambda *k: np.stack([z.ravel() for z in k], 1); t = np.concatenate([q(a, b, d)[w], q(a, d, e)[w], q(a, b, e)[~w], q(b, d, e)[~w]]); s.tris(P, G.N.reshape(-1, 3), t, G.U.reshape(-1, 2)[t], isl, smooth, tag, first)
    def done(s): s.x, s.n, s.t, s.u, s.g = (np.concatenate(q) for q in (s.x, s.n, s.t, s.u, s.g)); s.n = unit(s.n); s.b = np.array(s.b); return s

# ---------------------------------------------------------------- boots
def to_local(w, side): q = w * np.array([side, 1, 1.]); d = q[..., :2] - BT.ORG; return np.stack([d @ BT.RT, d @ BT.FW, q[..., 2]], -1)
def strip_between(P, ly):
    """a closed outline filled with one strip of triangles from edge to edge: exact where the face bends along the foot only"""
    n = len(P); i, j = ly.argmin(), ly.argmax(); a = [k % n for k in range(i, j + 1 if j > i else j + n + 1)]; b = [k % n for k in range(i, (j if j < i else j - n) - 1, -1)]; t = []; p = m = 0
    while p < len(a) - 1 or m < len(b) - 1:
        if m == len(b) - 1 or (p < len(a) - 1 and ly[a[p + 1]] <= ly[b[m + 1]]): t.append((a[p], a[p + 1], b[m])); p += 1
        else: t.append((a[p], b[m + 1], b[m])); m += 1
    t = np.array([k for k in t if len(set(k)) == 3]); f = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]); t[f[:, 2] > 0] = t[f[:, 2] > 0][:, [0, 2, 1]]; return t
def feet():
    boot, sole = Part("boot"), Part("sole"); U, S = Source("boots_upper"), Source("boots_sole")
    for side, z in ((1, "l"), (-1, "r")):
        G = U.next(232, 761); c = spread(G.P[:SHAFT], COLS, 1, .9, 8); r = np.r_[spread(G.P[:SHAFT + 1], 12, 0, .9, 4)]; boot.grid(G.take(r, c), "upper_" + z, True)
        G = S.next(29, 761); c = spread(G.P, COLS, 1, .9, 8); sole.grid(G.take([2, 8, 12, 22, 28], c), "sole_" + z, True)
        G = S.next(7, 761); q = G.take([0], c[:-1]); P = q.P[0].copy(); t = strip_between(P, to_local(P, side)[:, 1]); sole.tris(P, np.tile([0, 0, -1.], (len(P), 1)), t, q.U[0][t], "under_" + z, True)
        G = S.next(34, 391); c = np.unique(np.r_[spread(G.P[:, :301], 17, 1, .9, 5), np.linspace(300, 390, 5).round().astype(int)]); sole.grid(G.take([0, 16, 31, 33], c), "heel_" + z, True)
        G = S.next(5, 391); q = G.take([0], c[:-1]); P = q.P[0].copy(); t = strip_between(P, to_local(P, side)[:, 1]); sole.tris(P, np.tile([0, 0, -1.], (len(P), 1)), t, q.U[0][t], "tip_" + z, True)
    U.end(); S.end(); return boot.done(), sole.done()
def foot_weights(x):
    """toes bend over 4 cm at the ball, the shaft goes over from the foot to the shin round the ankle joint. Trousers' hem: the same function (GAME.md)"""
    W = np.zeros((len(x), len(NAMES)))
    for side, s in ((1, "Left"), (-1, "Right")): m = x[:, 0] * side > 0; l = to_local(x[m], side); t = ss((l[:, 1] - BALL + .022) / .044) * ss((.090 - l[:, 2]) / .03); k = ss((l[:, 2] - .070) / .095) * (1 - t); W[m, IX[s + "ToeBase"]] = t; W[m, IX[s + "Leg"]] = k; W[m, IX[s + "Foot"]] = 1 - t - k
    return W

# ---------------------------------------------------------------- belt, buckle, chain
def belt():
    """the face of the strap with its two rounded edges; its back only where the loose end stands off. tag: number of the ring, so that a ring keeps its shape"""
    p, S = Part("belt"), Source("belt_leather"); c = [5, 8, 15, 22, 25]; tag = 0
    for k, n in enumerate((143, 144, 143)):
        G = S.next(n, 31); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G.P[:, 15], axis=0), axis=1))]; a = np.searchsorted(l, .066) if k == 0 else 0; H = G.take(range(a, n)); r = a + rows(H.P[:, c], .0011, keep=[n - a - 9, n - a - 5, n - a - 2] if k == 2 else ()); p.grid(G.take(r, c), "strap%d" % k)          # its beginning lies under the loose end
        if k == 2: r = r[l[r] > l[-1] - .062]; [p.grid(G.take(r, q), "strap2") for q in ([25, 30], [0, 5])]
    G = S.next(16, 7); p.grid(G.take([0, 5, 10, 13, 15], [0, 2, 4, 6]), "tab", tag=1); S.end(); return p.done()
def buckle():
    """rings and spokes of the plate; the mesh carries rope, rim and the round of the lorry, the normal map the rest"""
    p, S = Part("buckle"), Source("belt_buckle"); A, B = S.next(84, 288), S.next(7, 288); S.end(); up = unit(np.mean(A.N[20:60], (0, 1))); rel = np.linspace(.004, 1, 84) ** .82; rel /= rel[-1]; pick = lambda *q: [int(np.abs(rel - k).argmin()) for k in q]; r = pick(.004, .17, .32, .47, .62, .755, .815, .868, .922, .972, 1); w = lambda G: Grid(*(np.concatenate([q, q[:, :1]], 1) for q in (G.P, G.N, G.U))); c = np.linspace(0, 288, 49).round().astype(int)
    T = cKDTree(A.P.reshape(-1, 3)); F = A.P.reshape(-1, 3); G = w(A).take(r, c)
    for i, k in enumerate(r):          # a vertex stands at the mean height of its surroundings, not on whatever bar or bolt it happens to hit
        R = .0032 if i < 6 else .0011
        for j in range(len(c)): q = G.P[i, j]; n = T.query_ball_point(q, R); G.P[i, j] = q + up * ((F[n] - q) @ up).mean() * (1 if i < 9 else 0)
    p.grid(G, "buckle", True); E = w(B).take([0, 3, 4], c); p.grid(E, "buckleback", True); return p.done()
def bay(G, b):
    """the eight strips of steel on the sculpt's map are alike: use the b-th"""
    k = int(((1 - G.U[..., 1].min()) * 4096 - 1852) // 88); G.U[..., 1] += (k - b) * 88 / 4096; return G
def chain():
    """every link stays a link of its own: six corners, three sides to its wire. tag: number of the link; -3 the ring at the belt loop, -2 and -1 those at the leather tab"""
    p, S = Part("chain"), Source("belt_chain")
    for k, (n, m) in enumerate(((12, 4), (7, 3), (10, 4))): p.grid(bay(S.next(41, 9), 0).along(n).sides(m).thick(1.2), "steel0", tag=k - 3, first=k == 0)
    N = (len(S.co) - S.k) // 243; q = np.arange(7) / 6 * 26 % 26; i = q.astype(int); a = (q - i)[:, None, None]; f = lambda v: v[i] * (1 - a) + v[i + 1] * a
    for k in range(N):
        G = bay(S.next(27, 9), k % 3); L = Grid(f(G.P), f(G.N), G.U[[0] * 7]).sides(3); c = L.P[:, :-1].mean(1, keepdims=True); m = c[:6].mean(0, keepdims=True); L.P = m + (c - m) * 1.10 + (L.P - c) * 1.28; lo, hi = G.U.min((0, 1)), G.U.max((0, 1)); L.U = np.stack(np.broadcast_arrays(np.linspace(lo[0], hi[0], 7)[:, None], np.linspace(lo[1], hi[1], 4)[None]), -1); p.grid(L, "steel%d" % (1 + k % 3), tag=k, first=k < 3)
    S.end(); p.links = N; return p.done()

# ---------------------------------------------------------------- zip and buttons
def zip_():
    """one folded ribbon along each row of teeth; the teeth themselves are in the map, a tile of 24 that repeats. tag: 0 left row, 1 right row, 2 slider. Also returns the middle of every tooth and where the right row begins"""
    P = np.load(FIN + "vest_zip.npz")["co"].astype(float).reshape(-1, 36, 3); p = Part("zip"); Q = np.array([(0, 1, 3), (0, 3, 2), (4, 7, 5), (4, 6, 7), (0, 5, 1), (0, 4, 5), (2, 3, 7), (2, 7, 6), (1, 5, 7), (1, 7, 3), (0, 2, 6), (0, 6, 4)]); C = np.zeros((len(P), 8, 3))
    for T in (Q, Q[:, ::-1]):          # vest.py turns the corners' order if the boxes came out inside out
        C[:, T.ravel()] = P
        if np.abs(C[:, T.ravel()] - P).max() < 1e-6: break
    else: raise RuntimeError("the teeth are not the boxes of vest.py any more")
    at = C.mean(1); X = unit(C[:, 4:].mean(1) - C[:, :4].mean(1)); Z = unit(C[:, 1::2].mean(1) - C[:, ::2].mean(1)); n = len(P) - 2; cut = int(np.argmax(np.linalg.norm(np.diff(at[:n], axis=0), axis=1))) + 1
    prof = PROF; arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; arc /= arc[-1]; w = len(prof)
    for k, (a, b) in enumerate(((0, cut), (cut, n))):
        m = b - a; e = np.r_[np.arange(0, m - 2, 4), m].astype(float); c = at[a:b]; x, z = (gaussian_filter1d(q[a:b], 1.5, axis=0, mode="nearest") for q in (X, Z)); tg = unit(np.gradient(c, axis=0)); f = lambda q: np.stack([np.interp(e - .5, np.arange(m), q[:, j]) for j in range(3)], 1); g = f(c); g[0] = c[0] - tg[0] * PITCH / 2; g[-1] = c[-1] + tg[-1] * PITCH / 2
        D = prof[None, :, :1] * unit(f(x))[:, None] + prof[None, :, 1:] * unit(f(z))[:, None]; G = g[:, None] + D; T, U = [], []
        for j in range(len(e) - 1):
            v0 = e[j] % TILE / TILE; v = (v0, v0 + (e[j + 1] - e[j]) / TILE)
            for s in range(w - 1): q = [(0, s), (0, s + 1), (1, s + 1), (1, s)]; T += [[(j + q[o][0]) * w + q[o][1] for o in h] for h in ((0, 1, 2), (0, 2, 3))]; U += [[(arc[q[o][1]], v[q[o][0]]) for o in h] for h in ((0, 1, 2), (0, 2, 3))]
        p.tris(G.reshape(-1, 3), D.reshape(-1, 3), np.array(T), np.array(U, float), "zip", True, tag=k)
    for k in (n, n + 1):          # slider and its pull, boxes
        c = C[k]; N = np.repeat(unit(np.cross(c[Q[:, 1]] - c[Q[:, 0]], c[Q[:, 2]] - c[Q[:, 0]])), 3, 0); N = N * np.sign(((c[Q].reshape(-1, 3) - c.mean(0)) * N).sum(1))[:, None]; u = np.tile(np.array([(0, 0), (1, 0), (1, 1.)]), (12, 1)).reshape(12, 3, 2); p.tris(c[Q].reshape(-1, 3), N, np.arange(36).reshape(12, 3), u, "slider", tag=2, first=k == n)
    return p.done(), at, cut
def buttons():
    """turned discs of twelve sides; holes, thread and dish are in the map. tag: number of the button"""
    P = np.load(FIN + "shirt_buttons.npz")["co"].astype(float).reshape(-1, 209, 3)[:, :193]; A, B = Part("buttons"), Part("cuffbuttons", "Arms"); mid = []
    for k, q in enumerate(P):
        if k in (6, 7): mid.append(q[0]); continue          # those on the chest pockets never come out from under the vest
        R = q[1:].reshape(8, 24, 3); c = R[0].mean(0); z = unit(np.cross(R[3, 0] - c, R[3, 6] - c)); base = R[7].mean(0) - z * .0002; z = z * np.sign((R[3].mean(0) - base) @ z); cuff = abs(c[0]) > .5; p = B if cuff else A; j = np.arange(0, 25, 2) % 24; g = np.stack([np.repeat((base + z * .0027)[None], 13, 0), R[3][j], R[5][j], R[6][j]]); s = BTN_S[[0, 4, 6, 7]] / BTN_S[7]; a = np.arange(13) / 12 * 2 * np.pi; U = .5 + .5 * s[:, None, None] * np.stack([np.cos(a), np.sin(a)], -1)[None]; p.grid(Grid(g, g - (base - z * .002), U), "button", True, tag=k, first=k == 0); mid.append(base)
    return A.done(), B.done(), np.array(mid)

# ---------------------------------------------------------------- cap
def cap():
    """the closed shell of front, net and button, the sweatband with the turned edge, a plain ceiling inside, brim, strap"""
    p = Part("cap", "Head"); M, B = Source("cap_mesh"), Source("cap_body"); H = np.r_[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]; c0 = np.r_[0, 2, 4, 5, 6, 7, 8, 10, 12]; C = [c0, np.r_[0, 2, 4, 6, 8, 10], np.r_[0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 18, 19, 20, 21, 22], np.r_[0, 2, 4, 6, 8, 10], 12 - c0[::-1]]; n = [13, 11, 23, 11, 13]; o = np.cumsum([0] + [k - 1 for k in n]); j = 0
    for k in range(5):
        if k == 2: p.grid(B.next(16, 23).take(H, C[2]), "front"); continue
        p.grid(M.next(16, n[k]).take(H, C[k]), "m%d" % j); j += 1; B.next(9, len(np.unique(np.r_[np.arange(0, n[k], 2), n[k] - 1])))
    M.end(); c = np.unique(np.concatenate([C[k] + o[k] for k in range(5)])); p.grid(B.next(4, 67).take([0, 1, 2, 3], c), "band"); G = B.next(5, 33).take(range(5), range(0, 33, 2)); G.P[0, [0, 1, -2, -1]] += .30 * (G.P[0] - G.P[1])[[0, 1, -2, -1]]; p.grid(G, "ceiling", True)
    w = np.linspace(0, 26, 21).round().astype(int); p.grid(B.next(6, 27).take([0, 1, 2, 3, 4, 5], w), "brim"); p.grid(B.next(6, 27).take([0, 2, 4, 5], w), "under"); p.grid(B.next(5, 27).take([0, 1, 2, 3, 4], w), "edge"); p.grid(B.next(4, 11), "top"); [p.grid(B.next(5, 13).take([0, 1, 2, 3], [0, 1, 2, 3, 4, 6, 8, 9, 10, 11, 12]), "snap%d" % k, True) for k in range(2)]; B.end(); return p.done()

# ---------------------------------------------------------------- aviators
def lens_normals(P):
    """a lens is a shallow bowl: the normals of the bowl itself, without the facets of its points"""
    q = P.reshape(-1, 3); m = q.mean(0); _, _, V = np.linalg.svd(q - m, full_matrices=False); a = (q - m) @ V.T; A = np.c_[a[:, 0] ** 2, a[:, 0] * a[:, 1], a[:, 1] ** 2, a[:, 0], a[:, 1], np.ones(len(a))]; k = np.linalg.lstsq(A, a[:, 2], rcond=None)[0]; n = np.stack([-(2 * k[0] * a[:, 0] + k[1] * a[:, 1] + k[3]), -(2 * k[2] * a[:, 1] + k[1] * a[:, 0] + k[4]), np.ones(len(a))], 1) @ V; return unit(n * -np.sign(n[:, 1].mean())).reshape(P.shape)
def shades():
    """gold wire, slightly thicker than sculpted, seen as gold from a few metres away; lenses with the bowl's exact normals. All strips of gold share one island"""
    p = Part("shades", "Head"); F, L = Source("shades_frame"), Source("shades_lens"); RIM = 40; g = lambda G, isl, **k: p.grid(G, isl, **k)
    for s, z in ((1, "l"), (-1, "r")):
        a = s > 0; g(F.next(45, 8).along(RIM).sides(5).thick(WIRE), "gold_rim" + z); g(F.next(7, 11).sides(8).take([1, 3, 5, 6]), "pad", first=a); g(F.next(10, 6).sides(4).take([1, 3, 5, 7, 9]).thick(1.15), "gold_arm", first=a); g(F.next(8, 7).sides(5).take([0, 1, 3, 5, 6, 7]).thick(1.15), "gold_piece" + z); g(F.next(4, 8).sides(6).thick(1.12), "gold_hinge", first=a)
        G = F.next(22, 7).sides(5).thick(WIRE * .95); r = rows(G.P, .0004, 7); g(G.take(r), "gold_temple" + z); G = F.next(21, 8).sides(6).thick(1.08); g(G.take(rows(G.P, .0005, 11)), "ear", first=a)
        G = L.next(5, 45); G = Grid(G.P, lens_normals(G.P), G.U).sides(RIM).take([0, 2, 3, 4]); G.N = lens_normals(G.P); g(G, "lens_" + z); G = L.next(3, 45); G = Grid(G.P, -lens_normals(G.P), G.U).sides(RIM // 2).take([0, 2]); g(G, "lensback", first=a)
    for k in range(2): G = F.next(15, 8).sides(5).thick(WIRE if k == 0 else WIRE * .92); g(G.take(rows(G.P, .00025, 12)), "gold_bar%d" % k)
    F.end(); L.end(); return p.done()

# ---------------------------------------------------------------- weights
class Cloth:
    """the weights of what lies underneath, at any point"""
    def __init__(s):
        b = np.load(HERE + "/../cache/body_L1.npz"); s.bx, t = b["co"].astype(float), b["tris"]; W = b["W"].astype(float); k = [IX[q] for q in TORSO]; keep = np.zeros(len(NAMES)); keep[k] = 1; s.bt = t[np.isin(np.argmax(W[t].sum(1), 1), k)]; W = W * keep; W /= np.maximum(W.sum(1, keepdims=True), 1e-9); s.bW = smooth_w(W, t, len(W), 60); s.bB = kit.BVH(s.bx, s.bt.astype(np.int32)); f = HERE + "/cache/garments.pkl"; s.G = {p["name"]: p for p in pickle.load(open(f, "rb"))} if os.path.exists(f) and "--skin" not in sys.argv else {}; s.B = {}; print("weights of", "the garments" if s.G else "the nearest skin (no garments.pkl yet)")
    def skin(s, x): i, b, _ = s.bB.closest(x); w = np.einsum("nk,nkb->nb", b, s.bW[s.bt[i]]); u = [IX["LeftUpLeg"], IX["RightUpLeg"]]; z = x[:, 2] - belt_line(x); k = .10 + .90 * ss(-(z + .01) / .16); d = w[:, u] * (1 - k)[:, None]; w[:, u] -= d; w[:, IX["Hips"]] += d.sum(1); return w          # above the belt the belly and the hips carry the cloth, not the thighs
    def __call__(s, x, *names):
        """from the light mesh of the named garment, if it is there"""
        x = np.asarray(x, float); names = [n for n in names if n in s.G]
        if not names: return s.skin(x)
        k = tuple(names)
        if k not in s.B: o = np.cumsum([0] + [len(s.G[n]["x"]) for n in names]); t = np.concatenate([s.G[n]["t"] + a for n, a in zip(names, o)]); X = np.concatenate([s.G[n]["x"] for n in names]); s.B[k] = (kit.BVH(X, t.astype(np.int32)), t, np.concatenate([s.G[n]["W"] for n in names]))
        B, t, W = s.B[k]; i, b, _ = B.closest(x); return np.einsum("nk,nkb->nb", b, W[t[i]])
_belt = []
def belt_line(x):
    """height of the belt's middle at the same place round the waist"""
    if not _belt: P = np.load(FIN + "belt_leather.npz")["co"].astype(float)[:13330].reshape(430, 31, 3)[20:400, 15]; a = np.arctan2(P[:, 0], -P[:, 1]); o = np.argsort(a); _belt.append((np.r_[a[o] - 2 * np.pi, a[o], a[o] + 2 * np.pi], np.tile(P[o, 2], 3)))
    return np.interp(np.arctan2(x[:, 0], -x[:, 1]), *_belt[0])
def belt_field(C):
    """weights round the waist, smooth over 8 cm, as a function of the direction seen from the middle of the body: belt, buckle, chain end and belt loops move as one"""
    P = np.load(FIN + "belt_leather.npz")["co"].astype(float)[:13330].reshape(430, 31, 3)[20:400, 5]; a = np.arctan2(P[:, 0], -P[:, 1]); o = np.argsort(a); g = np.linspace(-np.pi, np.pi, 361)[:-1]; q = np.stack([np.interp(g, a[o], P[o, k], period=2 * np.pi) for k in range(3)], 1); w = C(q - (0, 0, .004), "jeans"); w = gaussian_filter1d(w, .030 / (1.25 / 360), axis=0, mode="wrap"); w = .5 * w + .5 * np.stack([w[:, IX[NAMES[k].replace("Left", "#").replace("Right", "Left").replace("#", "Right")]] for k in range(len(NAMES))], 1)[(-np.arange(360)) % 360]
    def f(x): t = np.arctan2(x[:, 0], -x[:, 1]); return np.stack([np.interp(t, g, w[:, k], period=2 * np.pi) for k in range(len(NAMES))], 1)
    return f
def weights(P, zl, cut, mid):
    C = Cloth(); w = {}; head = lambda p: np.eye(len(NAMES))[np.full(len(p.x), IX["Head"])]; w["boot"], w["sole"], w["cap"], w["shades"] = foot_weights(P["boot"].x), foot_weights(P["sole"].x), head(P["cap"]), head(P["shades"]); B = belt_field(C); w["belt"] = B(P["belt"].x); b = P["belt"]; w["buckle"] = np.repeat(B(np.array([[0, -.19, .96]])), len(P["buckle"].x), 0)
    # chain: hangs from the belt loop, then goes along with the trouser leg it lies on; every link stays stiff
    c = P["chain"]; m = np.array([c.x[c.g == k].mean(0) for k in range(c.links)]); J = C(m, "jeans"); J = gaussian_filter1d(J, .012 / .0068, axis=0, mode="nearest"); s = np.arange(c.links) * .0068; f = ss(s / .03)[:, None]; J = J * f + B(m) * (1 - f); end = J[-1]; w["chain"] = np.stack([J[k] if k >= 0 else (B(m[:1])[0] if k == -3 else end) for k in c.g]); t = b.g == 1; w["belt"][t] = end          # the leather tab and its two rings are one stiff piece with the chain's end
    # zip: like the vest's edge beside it, smooth along the row; slider with the lowest teeth
    z = P["zip"]; n = len(zl) - 2; w["zip"] = np.zeros((len(z.x), len(NAMES)))
    for k, (i, j) in enumerate(((0, cut), (cut, n))): q = gaussian_filter1d(C(zl[i:j], "vest"), .025 / PITCH, axis=0, mode="nearest"); m = (z.g == k) | (z.g == 2) * (k == 0); d = cKDTree(zl[i:j]).query(z.x[m], k=2); e = 1 / np.maximum(d[0], 1e-5); w["zip"][m] = (q[d[1]] * (e / e.sum(1, keepdims=True))[..., None]).sum(1)
    s = z.g == 2; w["zip"][s] = w["zip"][s].mean(0)
    # buttons: each one stiff, like the cloth in its middle
    for name in ("buttons", "cuffbuttons"):
        p = P[name]; w[name] = np.zeros((len(p.x), len(NAMES)))
        for k in np.unique(p.g): q = mid[[k]]; side = "Left" if q[0, 0] > 0 else "Right"; w[name][p.g == k] = (C(q, "sleeve_l" if q[0, 0] > 0 else "sleeve_r") if C.G else wrist.cuff_weights(q, side)) if name[0] == "c" else C(q, "shirt")
    return w

# ---------------------------------------------------------------- atlas
# texels to the millimetre, before everything is scaled to fit; SIZE: islands of a given size in texels (long strips whose own map is stretched)
TX = dict(front=4.4, m=3.6, brim=2.5, under=1.5, band=1.1, ceiling=.35, top=2.2, snap=1.8, lens_=5.6, lensback=.9, buckle=7.0, buckleback=2., strap0=2.5, strap2=2.7, strap1=1.3, tab=2.4, pad=3.)
SIZE = dict(upper_l=(1330, 350), upper_r=(1330, 350), sole_l=(1330, 52), sole_r=(1330, 52), under_l=(420, 170), under_r=(420, 170), heel_l=(440, 62), heel_r=(440, 62), tip_l=(110, 110), tip_r=(110, 110), edge=(520, 26), steel0=(150, 26), steel1=(150, 26), steel2=(150, 26), steel3=(150, 26), zip=(84, 620), slider=(24, 24), button=(150, 150), gold=(560, 20), ear=(180, 20))
FIX = ("slider",)
def pack(box, W, H):
    """places boxes (w, h, incl. gap) in a strip: biggest first, each where it fits best, turned if it fits better so"""
    free = [(0, 0, W, H)]; out = {}
    for k in sorted(box, key=lambda k: -max(box[k])):
        w, h = box[k]; c = [(min(fw - a, fh - b), fx, fy, r) for fx, fy, fw, fh in free for r, a, b in ((0, w, h), (1, h, w)) if fw >= a and fh >= b]
        if not c: return None
        _, x, y, r = min(c); w, h = (h, w) if r else (w, h); out[k] = (x, y, r); n = []
        for fx, fy, fw, fh in free:
            if x >= fx + fw or x + w <= fx or y >= fy + fh or y + h <= fy: n.append((fx, fy, fw, fh)); continue
            n += [q for q in ((fx, fy, x - fx, fh), (x + w, fy, fx + fw - x - w, fh), (fx, fy, fw, y - fy), (fx, y + h, fw, fy + fh - y - h)) if q[2] > 0 and q[3] > 0]
        n = list(dict.fromkeys(n)); free = [a for i, a in enumerate(n) if not any(j != i and a[0] >= b[0] and a[1] >= b[1] and a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3] for j, b in enumerate(n))]
    return out
def atlas_of(k): return "gold" if k.startswith("gold_") else k          # all gold wire: one strip
def layout(parts):
    """every island -> its window on the sculpt's map and on the atlas (x0, y0 from the top, w, h in texels, turned). Returns {island: (source uv box, window)} and sets auv"""
    box, src = {}, {}
    for p in parts:
        n = np.array(p.i)
        for k in dict.fromkeys(p.i):
            m = n == k; u = p.u[m]; lo, hi = u.reshape(-1, 2).min(0), u.reshape(-1, 2).max(0); a = src.get(k, (lo, hi)); src[k] = (np.minimum(lo, a[0]), np.maximum(hi, a[1]))
            if atlas_of(k) in SIZE: box[atlas_of(k)] = SIZE[atlas_of(k)]; continue
            x = p.x[p.t[m]]; q = np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 1, 1] - u[:, 0, 1]) * (u[:, 2, 0] - u[:, 0, 0])).sum(); s = np.sqrt(np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum() / max(q, 1e-12)) * 1e3 * (TX[k] if k in TX else next(v for z, v in TX.items() if k.startswith(z))); box[k] = tuple(np.maximum(np.ceil((hi - lo) * s), 6))
    W, H = RES - 6, RECT[1] - 7; top = RES - RECT[1] + 4; lo, hi, best = .5, 1.6, None
    for _ in range(12):
        f = (lo + hi) / 2; b = {k: tuple(int(round(max(q * f, min(q, 20)))) if k not in FIX else q for q in v) for k, v in box.items()}; at = pack({k: (v[0] + GAP, v[1] + GAP) for k, v in b.items()}, W + GAP, H + GAP)
        if at: best, lo = (f, b, at), f
        else: hi = f
    f, b, at = best; print("  islands at %.2f of the wanted size: cap front %.1f, net %.1f, lenses %.1f, buckle %.1f texels to the millimetre" % (f, TX["front"] * f, TX["m"] * f, TX["lens_"] * f, TX["buckle"] * f)); win = {k: (3 + at[k][0], top + at[k][1], *(b[k][::-1] if at[k][2] else b[k]), at[k][2]) for k in b}; I = {k: (*src[k], tuple(float(q) for q in win[atlas_of(k)])) for k in src}
    for p in parts:
        n = np.array(p.i); p.auv = np.empty(p.u.shape)
        for k in dict.fromkeys(p.i): lo, hi, (x, y, w, h, r) = I[k]; m = n == k; q = (p.u[m] - lo) / np.maximum(hi - lo, 1e-9); q = np.stack([q[..., 1], 1 - q[..., 0]], -1) if r else q; p.auv[m] = np.stack([(x + .5 + q[..., 0] * (w - 1)) / RES, 1 - (y + .5 + (1 - q[..., 1]) * (h - 1)) / RES], -1)
    return I

BALL = float(to_local(a_pose().heads["mixamorig:LeftToeBase"][None], 1)[0, 1])
if __name__ == "__main__":
    PA, PT = a_pose(), t_pose(); boot, sole = feet(); zp, zl, cut = zip_(); bt, cb, mid = buttons(); P = [boot, sole, belt(), buckle(), chain(), zp, bt, cb, cap(), shades()]; I = layout(P); W = weights({p.name: p for p in P}, zl, cut, mid); out = []
    for p in P: w = limit(W[p.name]); w = np.where(w < 1e-5, 0, w); w /= w.sum(1, keepdims=True); xt, nt = to_t(p.x, p.n, w, PA, PT); out.append(dict(name=p.name, group=p.group, mat=p.mat, x=p.x, n=p.n, W=w, t=p.t, auv=p.auv, xt=xt, nt=nt))
    pickle.dump(dict(islands=I, parts={p.name: dict(suv=p.u, isl=p.i, first=p.b) for p in P}), open(HERE + "/cache/hard_src.pkl", "wb")); pickle.dump(out, open(HERE + "/cache/hard.pkl.tmp", "wb")); os.replace(HERE + "/cache/hard.pkl.tmp", HERE + "/cache/hard.pkl")
    for p in out: print("  %-11s %5d triangles %5d points" % (p["name"], len(p["t"]), len(p["x"])))
    print("  together %d" % sum(len(p["t"]) for p in out)); s = out[1]; z = s["xt"][:, 2].min(); print("  T-pose: sole at %.4f, ball of the foot %.3f from the heel; cap top %.4f above the sole" % (z, BALL, out[8]["xt"][:, 2].max() - z))
    b = out[2]; x = b["x"]; [print("  belt at %s: %s" % (q, {NAMES[k]: round(float(b["W"][i, k]), 2) for k in np.argsort(-b["W"][i])[:4] if b["W"][i, k] > .01})) for q in ((0, -.18, .96), (.2, -.11, .98), (.22, 0, 1.02), (0, .14, 1.06)) for i in [np.linalg.norm(x - q, axis=1).argmin()]]
