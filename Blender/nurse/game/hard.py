"""Light meshes of everything hard on her: trainers, soles, laces, socks, stethoscope, badge and pen; the hair comes from hair_game.py. See ../GAME.md

    python hard.py          writes cache/hard.pkl (the contract) and cache/hard_src.pkl (for hard_bake.py: where every triangle lies on the sculpts' own maps)

The sculpts are regular grids (shoes.py, props.py), so a light part is a choice of their rows and columns and keeps their unwrap: only whole islands are shifted and scaled into the atlas.
Stethoscope and badge get the weights of the cloth they lie on: from cache/garments.pkl once the garments are there, until then from the nearest skin."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
from game_base import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
import shoes as SH
from sculpt import ss
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); FIN = HERE + "/../cache/final/"
HANG = .8; RES = 4096; RECT = (0, 983); GAP = 16          # own strip of the cloth atlas: its lowest 983 rows
COLS = 62          # segments round a shoe
TONGUE = .124          # the tongue ends here, 7 mm above the front of the trouser hem: its upper end, always hidden, came through the trousers when the ankle bends

# ---------------------------------------------------------------- grids
class Grid:
    """points, normals and own uv of one sculpted grid; the last column repeats the first"""
    def __init__(s, P, N, U): s.P, s.N, s.U = (np.asarray(q, float) for q in (P, N, U))
    def take(s, r, c): return Grid(*(q[np.ix_(r, c)] for q in (s.P, s.N, s.U)))
    def sides(s, n):
        """another number of sides, on the same roundness"""
        x = np.arange(s.P.shape[1]); f = lambda q: CubicSpline(x, q, axis=1)(np.linspace(0, x[-1], n + 1)); return Grid(f(s.P), unit(f(s.N)), f(s.U))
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
            l = np.linalg.norm(P[b] - P[a], axis=-1).mean(); i = np.arange(a + 1, b); ab = P[b] - P[a]; t = np.clip(((P[i] - P[a]) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1); e = np.linalg.norm(P[i] - P[a] - t[..., None] * ab, axis=-1).max(1)
            if e.max() > w: w, at = e.max(), i[e.argmax()]
        if w <= tol: break
        got = sorted(got + [at])
    return np.array(got)
class Part:
    """collects light grids. isl: which island of the atlas a triangle belongs to"""
    def __init__(s, name, group="Body", mat="cloth"): s.name, s.group, s.mat = name, group, mat; s.x, s.n, s.t, s.u, s.i, s.g = [], [], [], [], [], []; s.k = 0
    def tris(s, x, n, t, u, isl, smooth=False, tag=0):
        """x points, n normals, t triangles, u uv per corner"""
        f = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]); ok = np.linalg.norm(f, axis=1) > 2e-10; t, u, f = t[ok], u[ok], f[ok]
        if (f * n[t].sum(1)).sum() < 0: t, u = t[:, [0, 2, 1]], u[:, [0, 2, 1]]
        key = np.round(x * 1e6).astype(np.int64) if smooth else np.c_[np.round(x * 1e6), np.round(n * 40)].astype(np.int64); _, a, b = np.unique(key, axis=0, return_index=True, return_inverse=True); t = b.reshape(-1)[t]; x, n = x[a], n[a]; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0]); t, u = t[ok], u[ok]
        if smooth: n = kit.vertex_normals(x, t.astype(np.int32))
        a, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); x, n = x[a], n[a]; s.x.append(x); s.n.append(n); s.t.append(t + s.k); s.u.append(u); s.i += [isl] * len(t); s.g.append(np.full(len(x), tag)); s.k += len(x)
    def grid(s, G, isl, smooth=False, tag=0):
        r, c = G.P.shape[:2]; i = np.arange(r * c).reshape(r, c); a, b, d, e = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; P = G.P.reshape(-1, 3); w = np.linalg.norm(P[a] - P[d], axis=-1) <= np.linalg.norm(P[b] - P[e], axis=-1); w = w.ravel()          # the shorter diagonal
        q = lambda *k: np.stack([z.ravel() for z in k], 1); t = np.concatenate([q(a, b, d)[w], q(a, d, e)[w], q(a, b, e)[~w], q(b, d, e)[~w]]); s.tris(P, G.N.reshape(-1, 3), t, G.U.reshape(-1, 2)[t], isl, smooth, tag)
    def done(s): s.x, s.n, s.t, s.u, s.g = (np.concatenate(q) for q in (s.x, s.n, s.t, s.u, s.g)); s.n = unit(s.n); return s

# ---------------------------------------------------------------- trainers
def feet():
    shoe, sole, lace, sock = (Part(k) for k in ("shoe", "sole", "lace", "sock")); U, S, L, K = (Source("shoes_" + k) for k in ("upper", "sole", "laces", "socks")); isl = {}
    for side in (1, -1):
        z = "l" if side > 0 else "r"
        G = U.next(138, 761); c = spread(G.P[:112], COLS, 1, .75, 8); r = np.r_[spread(G.P[:112], 12, 0, .8, 5), 114, 117, 121, 137]; shoe.grid(G.take(r, c), "upper_" + z, True)
        G = U.next(90, 121); r = spread(G.P[:int(np.nonzero(G.P[:, 30, 2] < TONGUE)[0].max()) + 1], 7, 0, .8, 3); c = np.r_[np.linspace(0, 60, 6).round().astype(int), 80, 100, 120]; shoe.grid(G.take(r, c), "tongue_" + z, True)
        for _ in range(10): shoe.grid(U.next(6, 21).take([1, 3, 5], [0, 2, 5, 7, 10, 12, 15, 17, 20]), "eyelet")
        G = S.next(43, 761); c = spread(G.P, COLS, 1, .75, 8); g = G.take([2, 5, 10, 14, 18, 22, 26, 32, 38, 42], c); sole.grid(g, "sole_" + z, True)
        G = S.next(6, 761); q = G.take([0], c[:-1]); P, n = q.P[0], len(c) - 1; ly = SH.to_local(P, side)[:, 1]; i, j = ly.argmin(), ly.argmax(); a = [k % n for k in range(i, j + 1 if j > i else j + n + 1)]; b = [k % n for k in range(i, (j if j < i else j - n) - 1, -1)]; t = []; p = m = 0          # the tread bends along the foot only: one strip of triangles from edge to edge is exact
        while p < len(a) - 1 or m < len(b) - 1:
            if m == len(b) - 1 or (p < len(a) - 1 and ly[a[p + 1]] <= ly[b[m + 1]]): t.append((a[p], a[p + 1], b[m])); p += 1
            else: t.append((a[p], b[m + 1], b[m])); m += 1
        t = np.array([k for k in t if len(set(k)) == 3]); f = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]); t[f[:, 2] > 0] = t[f[:, 2] > 0][:, [0, 2, 1]]; sole.tris(P, np.tile([0, 0, -1.], (n, 1)), t, q.U[0][t], "under_" + z, True)
        top = [0, 2, 4, 6]
        def closed(g, r): lace.grid(g.take(r, top), "lace"); q = g.take(r, [6, 12]); q.N[:] = g.N[r][:, [9]]; lace.grid(q, "lace")          # its flat underside is a face of its own
        for k in range(9): g = L.next(42, 13); r = 1 + rows(g.P[1:41][:, [0, 3, 6]], .00025, 6); lace.grid(g.take(r, top), "lace")
        for k in range(2): g = L.next(28, 13); r = 1 + rows(g.P[1:27][:, [0, 3, 6]], .00025, 5); lace.grid(g.take(r, top), "lace")
        for k in range(4): g = L.next(92, 13); r = rows(g.P[:, [0, 3, 6]], .0002, 15 if k % 2 == 0 else 8, (90,)); closed(g, r[r > 0])
        g = L.next(32, 13); r = 1 + rows(g.P[1:31][:, [0, 3, 6]], .0002, 5); closed(g, r)
        G = K.next(153, 301); g = G.take([12, 30, 46, 58, 66, 74, 82], np.linspace(0, 300, 19).round().astype(int)); m = g.P[4, :-1].mean(0)          # only what closes the shoe round the ankle, with a lid 13 cm above the floor: higher up it came through the folds of the trousers when the ankle bends
        g.P[5], g.P[6] = m + (g.P[4] - m) * (.80, .80, 1) + (0, 0, .003), m + (g.P[4] - m) * (.02, .02, .02) + (0, 0, .004); sock.grid(g, "sock_" + z, True)
    [q.end() for q in (U, S, L, K)]; out = [q.done() for q in (shoe, sole, lace, sock)]; z = lace.x[:, 2]; lace.x[:, 2] = np.where(z > .120, .120 + .3 * (z - .120), z); return out          # the knot lies under the trouser hem (front edge at 117 mm): pressed flat, or it comes through when the ankle bends
def foot_weights(x):
    """toes bend over 3 cm at the ball, everything behind and above is the foot"""
    W = np.zeros((len(x), len(NAMES)))
    for side, s in ((1, "Left"), (-1, "Right")): m = x[:, 0] * side > 0; y = SH.to_local(x[m], side)[:, 1]; t = ss((y - BALL + .015) / .030); W[m, IX[s + "ToeBase"]] = t; W[m, IX[s + "Foot"]] = 1 - t
    return W
def sock_weights(x):
    """in the shoe it moves with the shoe, above it goes over to the shin"""
    W = np.zeros((len(x), len(NAMES)))
    for side, s in ((1, "Left"), (-1, "Right")): m = x[:, 0] * side > 0; t = ss((x[m, 2] - .105) / .085); W[m, IX[s + "Leg"]] = t; W[m, IX[s + "Foot"]] = 1 - t
    return W

# ---------------------------------------------------------------- stethoscope, badge, pen
def props():
    """tags: 0 tube (soft), 1 headset, 2 chest piece, for the weights"""
    st, bd = Part("steth"), Part("badge"); R, M, B = Source("props_stethoscope"), Source("props_metal"), Source("props_badge"); add = lambda p, G, isl, r, n, tag: p.grid(G.take(r, range(G.P.shape[1])).sides(n), isl, tag=tag)
    for i, r in enumerate((19, 19, 18, 19, 19)): G = R.next(r, 11); add(st, G, "tube%d" % i, rows(G.P, .00025, 9), 8, 0)
    G = R.next(2, 11); add(st, G, "tube_end", [0, 1], 8, 0); G = R.next(8, 13); add(st, G, "fork", [0, 2, 4, 5, 6, 7], 8, 0)
    for s in "lr":
        G = R.next(7, 9); add(st, G, "leg_" + s, [0, 1, 2, 3, 5, 6], 7, 1); G = R.next(5, 11); add(st, G, "tipa_" + s, [1, 2, 3, 4], 8, 1); G = R.next(5, 11); add(st, G, "tipb_" + s, [0, 1, 2, 3], 8, 1)
    R.end()
    for s in "lr": G = M.next(21, 9); add(st, G, "pipe_" + s, rows(G.P, .0003, 11), 7, 1)
    for k in range(4): st.grid(M.next(8, 2).take([0, 2, 3, 4, 5, 7], [0, 1]), "spring%d" % k, tag=1)
    M.next(4, 2)
    G = M.next(18, 27); cut = next(i for i in range(17) if np.abs(G.P[i] - G.P[i + 1]).max() < 1e-7)          # two halves, seen from either side
    for z, a, b in (("disc_a", 0, cut + 1), ("disc_b", cut + 1, 18)): H = G.take(range(a, b), range(27)); add(st, H, z, rows(H.P, .00012, 8), 20, 2)
    G = M.next(6, 11); add(st, G, "stem", [0, 1, 2, 3, 4, 5], 8, 2)
    for z, n in (("jaw", 7), ("back", 3)):
        for k in range(4): G = M.next(n, 2); bd.grid(G.take([0, 2, 4, 6] if n == 7 else [0, 2], [0, 1]), z + str(k)) if not (z == "back" and k in (1, 3)) else 0
        for k in range(2): G = M.next(2, 2); q = G.P.reshape(-1, 3); bd.tris(q, G.N.reshape(-1, 3), np.array([(0, 1, 2), (0, 2, 3)]), G.U.reshape(-1, 2)[[(0, 1, 2), (0, 2, 3)]], z + "e%d" % k) if z == "jaw" else 0
    G = M.next(4, 8); add(bd, G, "pin", [0, 1, 2, 3], 6, 0); G = M.next(4, 10); add(bd, G, "stud", [1, 2, 3], 7, 0); M.end()
    c = [0, 2, 4, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20]
    for k in range(4): bd.grid(B.next(2, 21).take([0, 1], c), "card")          # all rings of the plate are one island
    G = B.next(1, 21); q = G.P[0]; k = c[:-1]; t = np.array([(a, b, 20) for a, b in zip(k, k[1:] + k[:1])]); bd.tris(q, G.N[0], t, G.U[0][t], "card"); B.next(1, 21)          # its back lies on her chest
    for k in range(4): bd.grid(B.next(6, 2), "strap%d" % k)
    B.next(4, 2); B.end(); return st.done(), lift(bd.done())
def lift(b):
    """the light top is a little fuller than the sculpted one where the card lies: 2 mm off it, along the card's own normal"""
    b.x = b.x + unit(b.n[np.unique(b.t[np.array(b.i) == "card"])].mean(0)) * .002; return b
def pen():
    """colours come as points, not as a map: one small patch each for the blue barrel and the dark ends"""
    d = np.load(FIN + "hair_pen.npz"); p = Part("pen"); co, n, col = (d[k].astype(float) for k in ("co", "nrm", "col")); k = 0
    def band(m, take, name): nonlocal k; i = slice(k, k + 2 * m); k += 2 * m; U = np.stack(np.broadcast_arrays(np.linspace(0, 1, m)[None], np.array([[0.], [1.]])), -1); p.grid(Grid(co[i].reshape(2, m, 3), n[i].reshape(2, m, 3), U).take([0, 1], take), name)
    e = list(range(0, 17, 2)); [band(17, e, "dark") for _ in range(2)]; band(13, list(range(13)), "blue"); [band(17, e, "dark") for _ in range(5)]
    while k < len(co): i = slice(k, k + 4); k += 4; t = np.array([(0, 1, 2), (1, 3, 2)]); u = np.array([(0, 0), (1, 0), (0, 1), (1, 1.)]); p.tris(co[i], n[i], t, u[t], "dark")
    b = np.abs(col[:, 2] - col[:, 0]) > .15; return p.done(), dict(blue=col[b].mean(0), dark=col[~b].mean(0))

class Cloth:
    """the weights of what lies underneath, at any point"""
    def __init__(s):
        f = HERE + "/cache/garments.pkl"; s.own = not os.path.exists(f)
        if not s.own:
            G = [p for p in pickle.load(open(f, "rb")) if p["name"].split(".")[0] in ("top", "cardigan") and not p["name"].endswith((".in", ".rim"))]; o = np.cumsum([0] + [len(p["x"]) for p in G]); s.x = np.concatenate([p["x"] for p in G]); s.t = np.concatenate([p["t"] + k for p, k in zip(G, o)]); s.W = np.concatenate([p["W"] for p in G]); print("weights of", [p["name"] for p in G])
        else:
            b = np.load(HERE + "/../cache/body_L1.npz"); s.x, t = b["co"].astype(float), b["tris"]; W = b["W"].astype(float); keep = np.zeros(len(NAMES)); keep[[IX[k] for k in TORSO]] = 1; s.t = t[np.isin(np.argmax(W[t].sum(1), 1), [IX[k] for k in TORSO])]; W = W * keep; W /= np.maximum(W.sum(1, keepdims=True), 1e-9); s.W = smooth_w(W, t, len(W), 40); print("weights of the nearest skin (no garments.pkl yet)")
        s.B = kit.BVH(s.x, s.t.astype(np.int32))
    def __call__(s, x): i, b, d = s.B.closest(x); return np.einsum("nk,nkb->nb", b, s.W[s.t[i]]), d
def prop_weights(st, bd):
    """each stiff piece follows the mean of the cloth under it; along the tube a ring keeps its shape and the weights run smoothly.
    The headset hangs from the fork behind the badge, hardly a millimetre from it: both move alike, like the cloth at fork and clip, or they would cut through each other. Below the badge the two pipes give way a little (under 1 cm on 10 cm), or the ear tips would sink in when she stands"""
    C = Cloth(); d = np.load(FIN + "props_stethoscope.npz")["co"].astype(float)[:94 * 11].reshape(94, 11, 3); line = d[np.r_[0:19, 20:38, 39:56, 57:75, 76:94]][:, :-1].mean(1); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; s = np.linspace(0, l[-1], 400); P = np.stack([np.interp(s, l, line[:, k]) for k in range(3)], 1); w, dist = C(P); print("tube to the cloth under it %.1f..%.1f mm" % (dist.min() * 1e3, dist.max() * 1e3)); w = gaussian_filter1d(w, .020 / s[1], axis=0, mode="nearest"); tr = cKDTree(P); W = np.zeros((len(st.x), len(NAMES))); i = tr.query(st.x)[1]; W[:] = w[i]
    # rings: every point of one ring reads the same place on the line, so take the ring's middle
    mean = lambda x: C(x)[0].mean(0); lead = np.r_[st.x[(st.g == 1) & (st.x[:, 2] > 1.395)], bd.x[bd.x[:, 2] > 1.40]]
    for tag, end in ((1, -1), (2, 0)):
        m = st.g == tag; low = mean(st.x[m]); q = mean(lead) if tag == 1 else low; head = q if tag == 1 else head; g = (HANG * ss((1.345 - st.x[m][:, 2]) / .085))[:, None] * (tag == 1); W[m] = q * (1 - g) + low * g; k = l[-1] - s if end == -1 else s; f = ss((.09 - k) / .09)[:, None]; W[st.g == 0] = (w * (1 - f) + q * f)[i][st.g == 0]; w = w * (1 - f) + q * f          # over the last 9 cm the tube takes over the movement of the stiff piece on its end
    return W, np.repeat(head[None], len(bd.x), 0)

# ---------------------------------------------------------------- atlas
SIZE = dict(lace=(1130, 46), eyelet=(26, 26), dark=(30, 30), blue=(60, 30), sock_l=(400, 184), sock_r=(400, 184), under_l=(500, 196), under_r=(500, 196), tongue_l=(300, 400), tongue_r=(300, 400))          # texels; everything not named here by its size in millimetres
MM = dict(tube=.42, fork=.36, leg=.36, tip=.30, pipe=.36, spring=.36, disc=.20, stem=.28, jaw=.24, back=.40, pin=.36, stud=.28, card=.228, strap=.36)
def pack(box, W, H):
    """places boxes (w, h, incl. gap) in a strip: biggest first, each where it fits best"""
    free = [(0, 0, W, H)]; out = {}
    for k in sorted(box, key=lambda k: -max(box[k])):
        w, h = box[k]; c = [(min(fw - w, fh - h), fx, fy) for fx, fy, fw, fh in free if fw >= w and fh >= h]
        if not c: raise RuntimeError("no room for " + k)
        _, x, y = min(c); out[k] = (x, y); n = []
        for fx, fy, fw, fh in free:
            if x >= fx + fw or x + w <= fx or y >= fy + fh or y + h <= fy: n.append((fx, fy, fw, fh)); continue
            n += [r for r in ((fx, fy, x - fx, fh), (x + w, fy, fx + fw - x - w, fh), (fx, fy, fw, y - fy), (fx, y + h, fw, fy + fh - y - h)) if r[2] > 0 and r[3] > 0]
        free = [a for i, a in enumerate(n) if not any(j != i and a[0] >= b[0] and a[1] >= b[1] and a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3] and (a != b or j < i) for j, b in enumerate(n))]
    return out
def layout(parts):
    """every island -> its window on the sculpt's map and on the atlas (x0, y0 from the top, w, h in texels). Returns {island: (source uv box, window)} and sets auv"""
    box, src = {}, {}
    for p in parts:
        n = np.array(p.i)
        for k in dict.fromkeys(p.i):
            m = n == k; u = p.u[m]; lo, hi = u.reshape(-1, 2).min(0), u.reshape(-1, 2).max(0); a = src.get(k, (lo, hi)); src[k] = (np.minimum(lo, a[0]), np.maximum(hi, a[1]))
            if k in SIZE or k[:4] in ("uppe", "sole"): continue
            x = p.x[p.t[m]]; q = np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 1, 1] - u[:, 0, 1]) * (u[:, 2, 0] - u[:, 0, 0])).sum(); s = np.sqrt(np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum() / max(q, 1e-12)) * 1e3 / next(v for z, v in MM.items() if k.startswith(z)); box[k] = tuple(np.maximum(np.ceil((hi - lo) * s), 4))          # texels per unit of the sculpt's map
    box.update({k: v for k, v in SIZE.items() if k in src}); H = RECT[1]; top = RES - H; w = (RES - 6 - GAP) // 2; win = {}; hu, hs = 384, 146
    for i, z in enumerate("lr"): win["upper_" + z] = (3 + i * (w + GAP), top + 3, w, hu); win["sole_" + z] = (3 + i * (w + GAP), top + 3 + hu + GAP, w, hs)
    y = top + 3 + hu + hs + 2 * GAP; at = pack({k: (v[0] + GAP, v[1] + GAP) for k, v in box.items()}, RES - 6 + GAP, RES - 3 - y + GAP); win.update({k: (3 + at[k][0], y + at[k][1], *box[k]) for k in box}); I = {k: (src[k][0], src[k][1], tuple(float(q) for q in win[k])) for k in win}
    for p in parts:
        n = np.array(p.i); p.auv = np.empty(p.u.shape)
        for k in dict.fromkeys(p.i): lo, hi, (x, y, w, h) = I[k]; m = n == k; q = (p.u[m] - lo) / np.maximum(hi - lo, 1e-9); p.auv[m] = np.stack([(x + .5 + q[..., 0] * (w - 1)) / RES, 1 - (y + .5 + (1 - q[..., 1]) * (h - 1)) / RES], -1)
    return I

BALL = float(SH.to_local(a_pose().heads["mixamorig:LeftToeBase"][None], 1)[0, 1])
if __name__ == "__main__":
    PA, PT = a_pose(), t_pose(); shoe, sole, lace, sock = feet(); st, bd = props(); pn, cols = pen(); P = [shoe, sole, lace, sock, st, bd, pn]; I = layout(P); W = {}
    for p in (shoe, sole, lace): W[p.name] = foot_weights(p.x)
    W["sock"] = sock_weights(sock.x); W["steth"], W["badge"] = prop_weights(st, bd); w = np.zeros((len(pn.x), len(NAMES))); w[:, IX["Head"]] = 1; W["pen"] = w; pn.group = "Head"; out = []
    for p in P: w = limit(W[p.name]); w = np.where(w < 1e-5, 0, w); w /= w.sum(1, keepdims=True); xt, nt = to_t(p.x, p.n, w, PA, PT); out.append(dict(name=p.name, group=p.group, mat=p.mat, x=p.x, n=p.n, W=w, t=p.t, auv=p.auv, xt=xt, nt=nt))
    pickle.dump(dict(islands=I, colours=cols, parts={p.name: dict(suv=p.u, isl=p.i) for p in P}), open(HERE + "/cache/hard_src.pkl", "wb"))
    import hair_game; out += hair_game.parts(PA, PT); pickle.dump(out, open(HERE + "/cache/hard.pkl.tmp", "wb")); os.replace(HERE + "/cache/hard.pkl.tmp", HERE + "/cache/hard.pkl")
    for p in out: print("  %-9s %5d triangles %5d points" % (p["name"], len(p["t"]), len(p["x"])))
    print("  together %d, of these hair %d" % (sum(len(p["t"]) for p in out), sum(len(p["t"]) for p in out if p["mat"] == "hair")))
    s = next(p for p in out if p["name"] == "sole"); z = s["xt"][:, 2].min(); l = s["xt"][s["xt"][:, 0] > 0]; h = max(p["xt"][:, 2].max() for p in out if p["mat"] == "hair"); print("  T-pose: sole at %.4f, ankle joint %.4f above it, shoe %.4f long, %.4f wide; hair top %.4f, pen top %.4f, both above the sole" % (z, PT.heads["mixamorig:LeftFoot"][2] - z, np.ptp(l[:, 1]), np.ptp(l[:, 0]), h - z, next(p for p in out if p["name"] == "pen")["xt"][:, 2].max() - z))
