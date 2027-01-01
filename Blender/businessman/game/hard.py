"""Light meshes of everything hard on him: Oxfords with soles and laces, belt, buckle, buttons, watch, ring and earpiece. See ../GAME.md; taken over from ../trucker/game/hard.py and ../nurse/game/hard.py

    python hard.py          writes cache/hard.pkl (the contract) and cache/hard_src.pkl (for hard_bake.py: where every triangle lies on the sculpts' own maps)

The sculpts are regular grids (shoes_tex.py, belt.py, gadgets.py), so a light part is a choice of their rows and columns and keeps their unwrap: only whole islands are shifted, scaled and turned into the atlas.
Belt, buckle and buttons get the weights of the cloth they lie on: from cache/garments.pkl once the garments are there, until then from the nearest skin. Watch: one stiff case, see watch_weights()."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
from game_base import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
import shoes as SH
from sculpt import ss
import wrist
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); FIN = HERE + "/../cache/final/"
RES = 4096; RECT = (0, 983); GAP = 24          # own strip of the cloth atlas: its lowest 983 rows
COLS = 50          # segments round a shoe
TONGUE = .1165          # the tongue ends here: its upper end, always hidden, came through the trousers when the ankle bends
TIP = [float(q) for q in os.environ.get("SUIT_TIP", ".0003,.0010").split(",")]; CASE_SHARE = None          # how far the watch case is lifted at its edge towards the elbow and at the one towards the hand, metres; its share of the hand's movement (None: the skin's own share under its middle)
HORN_R = np.array([0, 5.2, 7.1, 8.6, 9.9, 10.0, 8.0]); HORN_Z = np.array([2.0, 1.9, 2.6, 2.9, 2.1, .8, 0]); PEARL_R = np.array([0, 2.1, 3.0, 3.6, 4.5, 5.2, 5.3, 4.8, 3.0]); PEARL_Z = np.array([2.1, 2.1, 2.4, 3.0, 3.1, 2.5, 1.6, .6, .2])          # the turned profiles of jacket.py and shirt.py, millimetres
arc = lambda r, z: np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(z)))] / np.hypot(np.diff(r), np.diff(z)).sum()          # way from the button's middle to its edge, 0..1: the radius on its map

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
    def __init__(s, name): d = np.load(FIN + name + ".npz"); s.k = 0; s.co, s.n, s.uv = (d[k].astype(float) for k in ("co", "nrm", "uv"))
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

# ---------------------------------------------------------------- shoes
def strip_between(P, ly):
    """a closed outline filled with one strip of triangles from edge to edge: exact where the face bends along the foot only"""
    n = len(P); i, j = ly.argmin(), ly.argmax(); a = [k % n for k in range(i, j + 1 if j > i else j + n + 1)]; b = [k % n for k in range(i, (j if j < i else j - n) - 1, -1)]; t = []; p = m = 0
    while p < len(a) - 1 or m < len(b) - 1:
        if m == len(b) - 1 or (p < len(a) - 1 and ly[a[p + 1]] <= ly[b[m + 1]]): t.append((a[p], a[p + 1], b[m])); p += 1
        else: t.append((a[p], b[m + 1], b[m])); m += 1
    t = np.array([k for k in t if len(set(k)) == 3]); f = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]); t[f[:, 2] > 0] = t[f[:, 2] > 0][:, [0, 2, 1]]; return t
def feet():
    """upper with the rolled topline and a centimetre of its lining, the front of the tongue, eyelets, welt and sole, heel; laces with a bow"""
    shoe, sole, lace = (Part(k) for k in ("shoe", "sole", "lace")); U, S, L = (Source("shoes_" + k) for k in ("upper", "sole", "laces"))
    for side, z in ((1, "l"), (-1, "r")):
        G = U.next(152, 761); c = spread(G.P[:130], COLS, 1, .8, 8); r = np.r_[spread(G.P[:130], 11, 0, .8, 5), 133, 137, 144]; shoe.grid(G.take(r, c), "upper_" + z, True)
        G = U.next(90, 121); r = spread(G.P[:int(np.nonzero(G.P[:, 30, 2] < TONGUE)[0].max()) + 1], 6, 0, .8, 3); shoe.grid(G.take(r, [0, 12, 24, 36, 48, 60, 90, 120]), "tongue_" + z, True)
        for _ in range(10): shoe.grid(U.next(6, 21).take([3, 5], [0, 3, 7, 10, 13, 17, 20]), "eyelet")
        G = S.next(29, 761); c = spread(G.P, COLS, 1, .8, 8); sole.grid(G.take([2, 8, 12, 22, 28], c), "sole_" + z, True)
        G = S.next(7, 761); q = G.take([0], c[:-1]); P = q.P[0].copy(); t = strip_between(P, SH.to_local(P, side)[:, 1]); sole.tris(P, np.tile([0, 0, -1.], (len(P), 1)), t, q.U[0][t], "under_" + z, True)
        G = S.next(34, 391); c = np.unique(np.r_[spread(G.P[:, :301], 16, 1, .9, 5), np.linspace(300, 390, 5).round().astype(int)]); sole.grid(G.take([0, 16, 31, 33], c), "heel_" + z, True)
        G = S.next(5, 391); q = G.take([0], c[:-1]); P = q.P[0].copy(); t = strip_between(P, SH.to_local(P, side)[:, 1]); sole.tris(P, np.tile([0, 0, -1.], (len(P), 1)), t, q.U[0][t], "tip_" + z, True)
        def closed(g, r, top, low): lace.grid(g.take(r, top), "lace"); q = g.take(r, [top[-1], g.P.shape[1] - 1]); q.N[:] = g.N[r][:, [low]]; lace.grid(q, "lace")          # its flat underside is a face of its own
        for k in range(11): n = 38 if k < 9 else 24; g = L.next(n, 13); r = 1 + rows(g.P[1:n - 1][:, [0, 3, 6]], .00025, 4); lace.grid(g.take(r, [0, 2, 4, 6]), "lace")
        for k in range(4): g = L.next(82, 11); r = rows(g.P[:, [0, 3, 5]], .0002, 13 if k % 2 == 0 else 7, (80,)); closed(g, r[r > 0], [0, 2, 3, 5], 7)
        g = L.next(22, 13); r = 1 + rows(g.P[1:21][:, [0, 3, 6]], .0002, 4); closed(g, r, [0, 2, 4, 6], 9)
    [q.end() for q in (U, S, L)]; return [q.done() for q in (shoe, sole, lace)]
def foot_weights(x):
    """toes bend over 4 cm at the ball, everything behind and above is the foot. Trousers' hem: the foot too (GAME.md)"""
    W = np.zeros((len(x), len(NAMES)))
    for side, s in ((1, "Left"), (-1, "Right")): m = x[:, 0] * side > 0; l = SH.to_local(x[m], side); t = ss((l[:, 1] - BALL + .020) / .040); W[m, IX[s + "ToeBase"]] = t; W[m, IX[s + "Foot"]] = 1 - t
    return W

# ---------------------------------------------------------------- belt, buckle
def belt():
    """its front: the last quarter of the strap, which lies over the beginning and ends as a tongue, and the keeper. Everything else is under the closed jacket. Buckle without the faces that lie on the leather"""
    p, b, S, B = Part("belt"), Part("buckle"), Source("belt_leather"), Source("belt_buckle"); S.next(54, 8); G = S.next(33, 8); c = [0, 2, 3, 4, 5, 6]; p.grid(G.take(rows(G.P[:, c], .0005, keep=(28, 30)), c), "strap"); [p.grid(S.next(7, 2), "keeper") for _ in range(3)]
    for j in range(6): g = B.next(17, 2); b.grid(g, "frame") if j else 0
    for j in range(6): g = B.next(7, 2); b.grid(g, "prong") if j < 5 else 0
    q = B.next(1, 6); b.tris(q.P[0], q.N[0], np.array([(0, i, i + 1) for i in range(1, 5)]), q.U[0][[(0, i, i + 1) for i in range(1, 5)]], "prong"); S.end(); B.end(); return p.done(), b.done()

# ---------------------------------------------------------------- buttons
def buttons():
    """turned discs; holes, thread and dish are in the map. tag: number of the button. The shirt's other buttons lie under tie, jacket and sleeves"""
    A, B = Part("buttons"), Part("sleevebuttons", "Arms"); mid = []
    def disc(p, q, n, sides, take, s, isl, tag, first):
        R = q[1:1 + n * (len(s) - 1)].reshape(-1, n, 3); base = R[-1].mean(0); z = unit(R[len(s) // 2 - 1].mean(0) - base); g = np.concatenate([np.repeat(q[:1], n, 0)[None], R]); g = np.concatenate([g, g[:, :1]], 1); a = np.arange(sides + 1) / sides * 2 * np.pi; f = CubicSpline(np.arange(-n, 2 * n + 1), np.concatenate([g[:, :-1], g[:, :-1], g], 1), axis=1)(np.linspace(0, n, sides + 1)); U = .5 + .5 * s[:, None, None] * np.stack([np.cos(a), np.sin(a)], -1)[None]; f[0] = q[0]; f = f[take]; p.grid(Grid(f, f - (base - z * .002), U[take]), isl, True, tag=tag, first=first); mid.append(base)
    H, P = np.load(FIN + "jacket_buttons.npz")["co"].astype(float).reshape(-1, 121, 3), np.load(FIN + "shirt_buttons.npz")["co"].astype(float).reshape(-1, 245, 3); h, s = arc(HORN_R, HORN_Z), arc(PEARL_R, PEARL_Z)
    for k, q in enumerate(H): disc(*((A, q, 14, 20, [0, 2, 3, 4, 5, 6]) if k < 2 else (B, q, 14, 12, [0, 2, 3, 5, 6])), h, "horn", k, k == 0)
    disc(A, P[5], 24, 14, [0, 2, 4, 5, 6, 8], s, "pearl", 10, True); return A.done(), B.done(), np.array(mid)

# ---------------------------------------------------------------- watch, ring, earpiece
def watch():
    """case with bezel, domed glass, lugs and crown, strap with its rounded edges, loose end, buckle and keeper; no back and no inner side: they lie on the skin. tag: 0 the case, -1 what goes round the wrist"""
    p, C, S = Part("watch", "Arms"), Source("watch_case"), Source("watch_strap"); G = [C.next(k, 49) for k in (6, 5, 7, 2)]; g = G[2].P; x, y = unit(g[2, 12] - g[2, 36]), unit(g[2, 24] - g[2, 0]); z = np.cross(x, y); o = G[3].P[0, :-1].mean(0); assert (g[6, 0] - o) @ z > 0
    def lift(q, f=1.): d = (q - o) @ x; return q + np.asarray(f)[..., None] * (TIP[0] + (TIP[1] - TIP[0]) * np.clip((d + .020) / .040, -.2, 1.2))[..., None] * z
    def case(H, isl): p.grid(Grid(lift(H.P), H.N, H.U), isl)
    for H, isl, r in zip(G, ("flank", "flank", "dial"), ([0, 1, 3, 4, 5], [0, 2, 4], [0, 1, 2, 3, 4, 6])): case(H.sides(32).take(r), isl)
    for k in range(4): case(C.next(5, 7).take([0, 2, 3, 4], [0, 1, 2, 3, 4, 5]), "lug%d" % k); case(C.next(2, 7), "lug%d" % k)
    case(C.next(7, 15).take([1, 2, 4, 5, 6], range(0, 15, 2)), "crown"); H = C.next(11, 7); K = C.next(10, 7); C.end()          # buckle and tongue sit on the strap, far from the case
    for n, isl, most in ((26, "strap12", 12), (39, "strap6", 18)):          # near the pins the strap is lifted with the case
        H_ = S.next(n, 8); S.next(n, 4); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(H_.P.mean(1), axis=0), axis=1))]; H_.P = lift(H_.P, np.repeat((1 - ss(l / .028))[:, None], 8, 1)); p.grid(H_.take(rows(H_.P, .00018, most, (1, n - 2))), isl, tag=-1)
    p.grid(S.next(4, 7).take([0, 1, 2, 3], [0, 1, 2, 3, 4, 5]), "wkeeper", tag=-1); S.end(); p.grid(H.sides(4), "wbuckle", tag=-1); p.grid(K.sides(4).take([1, 3, 4, 5, 6, 8]), "wpin", tag=-1); p = p.done(); p.pins = np.stack([lift(o + y * s * .0226 + z * .0009) for s in (1, -1)]); p.mid = o; return p
def ring(): p, S = Part("ring", "Arms"), Source("ring_gold"); G = S.next(9, 41); S.end(); G = G.sides(24).take([0, 2, 4, 6, 8]); p.grid(Grid(G.P + .0003 * G.N, G.N, G.U), "ring"); return p.done()          # a third of a millimetre wider: the light finger has corners
def ear():
    """body with its rounded edges, the bud that goes into the ear, the hook"""
    p, S = Part("ear", "Head"), Source("ear_piece"); G = S.next(16, 25); p.grid(G.take([0, 1, 2, 3, 4, 6, 8, 10, 11, 12, 13, 15], [0, 2, 3, 4, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 22, 24]), "body", True); p.grid(S.next(8, 15).take([0, 3, 4, 5, 6, 7], range(0, 15, 2)), "bud"); G = S.next(38, 9).sides(6); p.grid(G.take(rows(G.P, .00015, 24)), "loop"); S.end(); return p.done()

# ---------------------------------------------------------------- weights
class Cloth:
    """the weights of what lies underneath, at any point"""
    def __init__(s):
        b = np.load(HERE + "/../cache/body_L1.npz"); s.bx, t = b["co"].astype(float), b["tris"]; W = b["W"].astype(float); k = [IX[q] for q in TORSO]; keep = np.zeros(len(NAMES)); keep[k] = 1; s.bt = t[np.isin(np.argmax(W[t].sum(1), 1), k)]; W = W * keep; W /= np.maximum(W.sum(1, keepdims=True), 1e-9); s.bW = smooth_w(W, t, len(W), 60); s.bB = kit.BVH(s.bx, s.bt.astype(np.int32)); f = HERE + "/cache/garments.pkl"; s.G = {p["name"]: p for p in pickle.load(open(f, "rb"))} if os.path.exists(f) and "--skin" not in sys.argv else {}; s.B = {}; print("weights of", "the garments" if s.G else "the nearest skin (no garments.pkl yet)")
    def skin(s, x): i, b, _ = s.bB.closest(x); w = np.einsum("nk,nkb->nb", b, s.bW[s.bt[i]]); u = [IX["LeftUpLeg"], IX["RightUpLeg"]]; k = .10 + .90 * ss(-(x[:, 2] - 1.025 + .01) / .16); d = w[:, u] * (1 - k)[:, None]; w[:, u] -= d; w[:, IX["Hips"]] += d.sum(1); return w          # above the belt the belly and the hips carry the cloth, not the thighs
    def __call__(s, x, *names):
        """from the light mesh of the named garment, if it is there"""
        x = np.asarray(x, float); names = tuple(n for n in names if n in s.G)
        if not names: return s.skin(x)
        if names not in s.B: o = np.cumsum([0] + [len(s.G[n]["x"]) for n in names]); t = np.concatenate([s.G[n]["t"] + a for n, a in zip(names, o)]); X = np.concatenate([s.G[n]["x"] for n in names]); s.B[names] = (kit.BVH(X, t.astype(np.int32)), t, np.concatenate([s.G[n]["W"] for n in names]))
        B, t, W = s.B[names]; i, b, _ = B.closest(x); return np.einsum("nk,nkb->nb", b, W[t[i]])
def belt_field(C):
    """weights along the front of the belt, smooth over 8 cm and the same on both sides, as a function of x: belt and buckle move as one"""
    P = np.load(FIN + "belt_leather.npz")["co"].astype(float)[432:696].reshape(33, 8, 3)[:, 3]; o = np.argsort(P[:, 0]); g = np.linspace(-.15, .15, 121); q = np.stack([g] + [np.interp(g, P[o, 0], P[o, k]) for k in (1, 2)], 1); w = C(q + (0, .006, 0), "trousers"); w = gaussian_filter1d(w, .030 / .0025, axis=0, mode="nearest"); M = [IX[n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")] for n in NAMES]; w = .5 * w + .5 * w[::-1][:, M]; return lambda x: np.stack([np.interp(x[:, 0], g, w[:, k]) for k in range(len(NAMES))], 1)
def watch_weights(p):
    """the case is one stiff piece: the skin's own share of the hand under its middle (.32). Measured with hard_watch.py: less than that lets the back of the hand come up through it from 30 degrees on, and its edge towards the hand is lifted by a millimetre besides. Away from the pins the strap goes over to the skin's share at its own place within 3 cm"""
    h = wrist.wrist_share(p.x, "Left")[0]; d = np.linalg.norm(p.x[:, None] - p.pins[None], axis=2).min(1); f = ss(d / .030) * (p.g < 0); c = wrist.wrist_share(p.mid[None], "Left")[0][0] if CASE_SHARE is None else CASE_SHARE; h = c * (1 - f) + h * f; W = np.zeros((len(h), len(NAMES))); W[:, IX["LeftForeArm"]], W[:, IX["LeftHand"]] = 1 - h, h; return W
def tuck(p, G, under=.0009, deep=.008):
    """what lies under the light cuff stays under it: the cuff's few flat faces cut off the corners that the sculpted one went round. Points are pushed in where a face of p comes within `under` of the cuff from below or stands out of it"""
    c = G["cuff_l"]; t = c["t"].astype(np.int32); B = kit.BVH(c["x"], t); N = kit.vertex_normals(c["x"], t); g = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]) / 4.; x0 = p.x.copy(); ends = np.unique(np.round(c["x"][np.unique(t)], 6), axis=0)
    def height(q): i, b, d = B.closest(q); y = np.einsum("nk,nkb->nb", b, c["x"][t[i]]); m = unit(np.einsum("nk,nkb->nb", b, N[t[i]])); h = ((q - y) * m).sum(1); return np.where(np.linalg.norm(q - y - h[:, None] * m, axis=1) < .0004, h, -1.), m          # beside the cuff's edge there is no height over it
    for _ in range(12):
        h, m = height(np.einsum("gk,tkj->tgj", g, p.x[p.t]).reshape(-1, 3)); h = h.reshape(len(p.t), -1); m = m.reshape(len(p.t), -1, 3); j = h.argmax(1); r = np.arange(len(j)); over = np.where((h[r, j] > -under) & (h[r, j] < deep), h[r, j] + under + .0002, 0); push = np.zeros(len(p.x)); dirs = np.zeros_like(p.x)
        if not over.any(): break
        for v in range(3): w = over * np.minimum(1.5 * g[j, v] + .1, 1); k = w > push[p.t[:, v]]; np.maximum.at(push, p.t[:, v], w); dirs[p.t[k, v]] = m[r, j][k]
        key = np.unique(np.round(x0 * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); mp = np.zeros(key.max() + 1); np.maximum.at(mp, key, push); md = np.zeros((len(mp), 3)); o = np.argsort(push); md[key[o]] = dirs[o]; p.x = p.x - md[key] * mp[key][:, None]          # points at the same place stay together
    d = np.linalg.norm(p.x - x0, axis=1); print("  %s: %d points pushed under the cuff, %.1f mm at most" % (p.name, (d > 1e-5).sum(), 1e3 * d.max()))
def weights(P, mid):
    C = Cloth(); "cuff_l" in C.G and tuck(P["watch"], C.G); one = lambda p, b: np.eye(len(NAMES))[np.full(len(p.x), IX[b])]; B = belt_field(C); w = {k: foot_weights(P[k].x) for k in ("shoe", "sole", "lace")}; w["belt"] = B(P["belt"].x); w["buckle"] = np.repeat(B(np.zeros((1, 3))), len(P["buckle"].x), 0); w["watch"], w["ring"], w["ear"] = watch_weights(P["watch"]), one(P["ring"], "LeftHandRing1"), one(P["ear"], "Head")
    for name in ("buttons", "sleevebuttons"):          # each one stiff, like the cloth in its middle
        p = P[name]; w[name] = np.zeros((len(p.x), len(NAMES)))
        for k in np.unique(p.g): k = int(k); q = mid[[k]]; l = q[0, 0] > 0; w[name][p.g == k] = (C(q, "sleeve_l" if l else "sleeve_r") if C.G else wrist.cuff_weights(q, "Left" if l else "Right")) if name[0] == "s" else C(q, "jacket") if k < 2 else C(q, "collar", "shirt")
    return w

# ---------------------------------------------------------------- atlas
# texels to the millimetre, before everything is scaled to fit; SIZE: islands of a given size in texels (long strips whose own map is stretched); FIX: rows across the whole strip, not scaled
TX = dict(dial=12.5, flank=5.5, lug=5., crown=5., strap12=6.5, strap6=6.5, wbuckle=5., wpin=5., wkeeper=6., ring=7., body=8.5, bud=3., loop=5., strap=2.6, keeper=3.)
SIZE = dict(under_l=(440, 176), under_r=(440, 176), heel_l=(480, 64), heel_r=(480, 64), tip_l=(110, 110), tip_r=(110, 110), tongue_l=(190, 130), tongue_r=(190, 130), lace=(1130, 44), eyelet=(30, 20), frame=(620, 62), prong=(150, 40), horn=(190, 190), pearl=(110, 110))
FIX = dict(upper=350, sole=62)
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
def layout(parts):
    """every island -> its window on the sculpt's map and on the atlas (x0, y0 from the top, w, h in texels, turned). Returns {island: (source uv box, window)} and sets auv"""
    box, src = {}, {}
    for p in parts:
        n = np.array(p.i)
        for k in dict.fromkeys(p.i):
            m = n == k; u = p.u[m]; lo, hi = u.reshape(-1, 2).min(0), u.reshape(-1, 2).max(0); a = src.get(k, (lo, hi)); src[k] = (np.minimum(lo, a[0]), np.maximum(hi, a[1]))
            if k in SIZE: box[k] = SIZE[k]; continue
            if k[:-2] in FIX: continue
            x = p.x[p.t[m]]; q = np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 1, 1] - u[:, 0, 1]) * (u[:, 2, 0] - u[:, 0, 0])).sum(); s = np.sqrt(np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum() / max(q, 1e-12)) * 1e3 * (TX[k] if k in TX else next(v for z, v in TX.items() if k.startswith(z))); box[k] = s          # texels per unit of the sculpt's map
    box = {k: tuple(np.maximum(np.ceil((src[k][1] - src[k][0]) * v), 6)) if np.isscalar(v) else v for k, v in box.items()}; top = RES - RECT[1] + 4; half = (RES - 6 - GAP) // 2; win = {}; y = top
    for z, h in FIX.items(): win.update({z + "_" + s: (3 + i * (half + GAP), y, half, h, False) for i, s in enumerate("lr")}); y += h + GAP
    W, H = RES - 6, RES - 4 - y; lo, hi, best = .5, 1.6, None
    for _ in range(12):
        f = (lo + hi) / 2; b = {k: tuple(int(round(max(q * f, min(q, 20)))) for q in v) for k, v in box.items()}; at = pack({k: (v[0] + GAP, v[1] + GAP) for k, v in b.items()}, W + GAP, H + GAP)
        if at: best, lo = (f, b, at), f
        else: hi = f
    f, b, at = best; print("  islands at %.2f of the wanted size: dial %.1f, strap %.1f, earpiece %.1f, ring %.1f, belt %.1f texels to the millimetre" % (f, *(TX[k] * f for k in ("dial", "strap12", "body", "ring", "strap")))); win.update({k: (3 + at[k][0], y + at[k][1], *(b[k][::-1] if at[k][2] else b[k]), at[k][2]) for k in b}); I = {k: (*src[k], tuple(float(q) for q in win[k])) for k in src}
    for p in parts:
        n = np.array(p.i); p.auv = np.empty(p.u.shape)
        for k in dict.fromkeys(p.i): lo, hi, (x, y, w, h, r) = I[k]; m = n == k; q = (p.u[m] - lo) / np.maximum(hi - lo, 1e-9); q = np.stack([q[..., 1], 1 - q[..., 0]], -1) if r else q; p.auv[m] = np.stack([(x + .5 + q[..., 0] * (w - 1)) / RES, 1 - (y + .5 + (1 - q[..., 1]) * (h - 1)) / RES], -1)
    return I

BALL = float(SH.to_local(a_pose().heads["mixamorig:LeftToeBase"][None], 1)[0, 1])
def build():
    shoe, sole, lace = feet(); bt, bu = belt(); b1, b2, mid = buttons(); return [shoe, sole, lace, bt, bu, b1, b2, watch(), ring(), ear()], mid
if __name__ == "__main__":
    PA, PT = a_pose(), t_pose(); P, mid = build(); I = layout(P); W = weights({p.name: p for p in P}, mid); out = []
    for p in P: w = limit(W[p.name]); w = np.where(w < 1e-5, 0, w); w /= w.sum(1, keepdims=True); xt, nt = to_t(p.x, p.n, w, PA, PT); out.append(dict(name=p.name, group=p.group, mat=p.mat, x=p.x, n=p.n, W=w, t=p.t, auv=p.auv, xt=xt, nt=nt))
    pickle.dump(dict(islands=I, parts={p.name: dict(suv=p.u, isl=p.i, first=p.b) for p in P}), open(HERE + "/cache/hard_src.pkl", "wb")); pickle.dump(out, open(HERE + "/cache/hard.pkl.tmp", "wb")); os.replace(HERE + "/cache/hard.pkl.tmp", HERE + "/cache/hard.pkl")
    for p in out: print("  %-13s %5d triangles %5d points  %s" % (p["name"], len(p["t"]), len(p["x"]), p["group"]))
    print("  together %d" % sum(len(p["t"]) for p in out)); s = out[1]["xt"][:, 2].min(); print("  T-pose: sole at %.4f, ball of the foot %.3f from the heel" % (s, BALL))
    for k, i in ((3, 0), (4, 0), (5, 0), (5, -1), (6, 0), (7, 0)): w = out[k]["W"][i]; print("  %-13s %s" % (out[k]["name"], {NAMES[j]: round(float(w[j]), 2) for j in np.argsort(-w)[:4] if w[j] > .005}))
