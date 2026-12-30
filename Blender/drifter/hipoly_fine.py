"""The finest layer of the sculpt: the same pores, wrinkles, seams and threads that the texture bake draws, cut into real geometry.
Run after posed.py, parts.py and hipoly_skin.py:  python hipoly_fine.py [head hands eyes hair cloth strings boots laces frays]   writes cache/f_*.npz, which hipoly.py collects."""
from tailor import *
import sys, time
import kit
from scipy.spatial import cKDTree
from surf import Surf
C_ = HERE + "/cache/"; unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

def split(tri, n, flag):
    """cuts the flagged edges in half (0-1, 1-2, 2-0 of every triangle) without leaving a gap anywhere; ends of the cut edges, new triangles, who made which"""
    e = np.sort(np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1), -1); key = e[..., 0].astype(np.int64) * n + e[..., 1]; u, i, inv = np.unique(key[flag], return_index=True, return_inverse=True); mid = np.full(flag.shape, -1, np.int64); mid[flag] = n + inv; c = flag.sum(1); s = c == 3; q = tri[s]; a, b, d = mid[s].T; o = [tri[c == 0], np.c_[q[:, 0], a, d], np.c_[a, q[:, 1], b], np.c_[d, b, q[:, 2]], np.c_[a, b, d]]
    for r in range(3):
        s = (c == 1) & flag[:, r]; q = np.roll(tri[s], -r, 1); m = mid[s, r]; o += [np.c_[q[:, 0], m, q[:, 2]], np.c_[m, q[:, 1], q[:, 2]]]; k = (r + 1) % 3; s = (c == 2) & ~flag[:, r]; q = np.roll(tri[s], -k, 1); a, b = mid[s, k], mid[s, (k + 1) % 3]; o += [np.c_[a, q[:, 1], b], np.c_[q[:, 0], a, b], np.c_[q[:, 0], b, q[:, 2]]]
    return e[flag][i], np.concatenate(o).astype(np.int32), inv
def finer(x, t, where, q=None, qt=None):
    """one step of Loop subdivision for the triangles in where; the rest stays as it is. q, qt: coordinates that are only halved, with their own triangles (a pattern, a rest pose)"""
    n = len(x); e = np.sort(np.stack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1), -1); key = e[..., 0].astype(np.int64) * n + e[..., 1]; flag = np.isin(key, np.unique(key[where])); ends, T, inv = split(t, n, flag); m = len(ends); opp = np.stack([t[:, 2], t[:, 0], t[:, 1]], 1)[flag]; k = np.bincount(inv, minlength=m); s = np.stack([np.bincount(inv, x[opp, j], m) for j in range(x.shape[1])], 1); a, b = x[ends[:, 0]], x[ends[:, 1]]; new = np.where((k == 2)[:, None], .375 * (a + b) + .125 * s, .5 * (a + b))
    u, first = np.unique(key, return_index=True); E = e.reshape(-1, 2)[first]; cut = flag.ravel()[first]; free = np.bincount(E.ravel(), np.repeat(~cut, 2), n) == 0; val = np.bincount(E.ravel(), minlength=n); nb = np.stack([np.bincount(np.r_[E[:, 0], E[:, 1]], np.r_[x[E[:, 1], j], x[E[:, 0], j]], n) for j in range(x.shape[1])], 1); num = np.unique(key, return_counts=True)[1]; op = E[num == 1]; ob = np.bincount(op.ravel(), minlength=n); os_ = np.stack([np.bincount(np.r_[op[:, 0], op[:, 1]], np.r_[x[op[:, 1], j], x[op[:, 0], j]], n) for j in range(x.shape[1])], 1); be = np.where(val == 3, 3 / 16, 3 / (8 * np.maximum(val, 1)))[:, None]; y = np.where((ob == 0)[:, None], (1 - val[:, None] * be) * x + be * nb, np.where((ob == 2)[:, None], .75 * x + .125 * os_, x)); X = np.concatenate([np.where((free & (val > 0))[:, None], y, x), new])
    if q is None: return X, T
    en, Q, _ = split(qt, len(q), flag); return X, T, np.concatenate([q, .5 * (q[en[:, 0]] + q[en[:, 1]])]), Q
def save(name, x, t, **k): np.savez(C_ + "f_%s.npz" % name, co=x.astype(np.float32), tris=t.astype(np.int32), **k); print("  %-9s %9d triangles" % (name, len(t)), flush=True)
def weave_map(nm):
    """the scan's relief as a tiling grey picture, for the cloth whose mesh is too coarse to carry single threads; 0..1 stands for 8 times its usual height"""
    import cv2, paint; s = paint.Scan(nm, 1., 1e-5); f = "f_weave_%s.png" % nm; cv2.imwrite(C_ + f, (np.clip(s.h / 8 + .5, 0, 1) * 65535).astype(np.uint16)); return f, s.n / s.m
def chunks(f, p, n, w=400000): return np.concatenate([f(p[i:i + w], n[i:i + w]) for i in range(0, len(p), w)])

# ---------------------------------------------------------------- skin
def rest_of(x, posed_, rest):
    """rest place of every point of a cut and tucked copy of the posed sculpt"""
    d, i = cKDTree(posed_).query(x, workers=4); return rest[i]
def smooth(x, t, it):
    import scipy.sparse as sp; from surf import adjacency; A, _ = adjacency(t, len(x)); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; y = x.copy()
    for _ in range(it): y = .5 * y + .5 * (L @ y)
    return y
DEEP = 2.0          # clay has no colour to help it: what the skin's normal map draws is cut twice as deep here
def lip_folds(p):
    """how deep the upright folds across the red of both lips are, metres: a few deep ones among many fine, wandering a little, some only half as long. skin.py breaks its lines up, so that painted lips do not get a pattern; clay needs them whole"""
    import skin as SK; from detail import hash1
    o, _ = SK.lip_field(p); m = np.nonzero(o > -.001)[0]; q, o = p[m], o[m]; T = SK.traces()["slit"]; T = T[np.argsort(T[:, 0])]; up = q[:, 2] > np.interp(q[:, 0], T[:, 0], T[:, 2]); x = q[:, 0] * (1 - 9 * np.abs(q[:, 2] - 1.5005)); z = 0 * x; g = z; h = np.zeros(len(p))
    for w, k, s in ((.00180, 1., 61), (.00095, .50, 62)): u = x / w + 1.1 * noise3(np.c_[x * 190, z + 5 * up, z], s) + .42 * noise3(q * (260, 260, 330), s + 2); j = np.round(u); g = np.maximum(g, k * (.15 + .85 * hash1(j + 100 * up, s) ** 1.4) * np.exp(-((u - j) / (.10 + .10 * hash1(j + 100 * up, s + 4))) ** 2) * ss((noise3(np.c_[j * 3.1, q[:, 2] * 330, z + 9 * up], s + 6) + .55) / .45))
    h[m] = np.maximum(.00025 * g - .00019 * DEEP * SK.lip_lines(q), 0) * ss((o + .0002) / .0012); return h
def head():
    """pores, wrinkles, lip lines from skin.py; the sculpted folds a little sharper; lids with a real edge"""
    import skin as SK, face as FC
    d = np.load(C_ + "p_head_cut.npz"); x, t = d["co"].astype(float), d["tris"]; p = rest_of(x, np.load(C_ + "p_head.npz")["co"], np.load(C_ + "head_hi.npz")["co"].astype(float)); n = kit.vertex_normals(x, t); vis = SK.theta(p) < 125
    k = ((x - smooth(x, t, 14)) * n).sum(1); k = np.clip(k, -.0007, .0005) * (1 - .7 * SK.ear_mask(p)) * vis; T = SK.traces(); E = FC.EYE * np.where(p[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]); r = np.linalg.norm(p - E, axis=1); near = r < .024; push = np.zeros(len(x))          # k: how far a point stands out of or lies below what is around it
    for nm, up in (("lid_l", .00080), ("lid_r", .00080), ("low_l", .00055), ("low_r", .00055)): a = resample(T[nm], 600); dl = cKDTree(a).query(p[near])[0]; push[near] = np.maximum(push[near], up * np.exp(-(dl / .0021) ** 2) * ss((r[near] - .0122) / .0007))
    x = x + n * ((.85 + .75 * ss((p[:, 2] - 1.598) / .006)) * k)[:, None] * (1 - .6 * np.exp(-(r / .017) ** 6))[:, None] + unit(x - (E * 1.086 + (0, 0, .026))) * push[:, None]
    for q in range(2):
        c = p[t].mean(1); f = (SK.theta(c) < (125, 88)[q]) & (c[:, 2] > (1.395, 1.452)[q]) & (c[:, 2] < SK.hat_edge(c) + .006); x, t, p, _ = finer(x, t, f, p, t)
    n = kit.vertex_normals(x, t); h = chunks(lambda a, b: SK.relief("head", a, .0002, b), p, kit.vertex_normals(p, t)); x = x + n * ((h * DEEP - lip_folds(p)) * 1.086)[:, None]; save("head", x, t)
def hands():
    """the skin of the hands from skin.py: knuckle creases, veins, nails, fine lines"""
    import skin as SK
    d = np.load(C_ + "p_hands_cut.npz"); x, t = d["co"].astype(float), d["tris"]; r = np.load(C_ + "hand_hi.npz")["co"].astype(float); a = np.load(C_ + "p_hands.npz")["co"]; p = rest_of(x, a, np.tile(r, (len(a) // len(r), 1))); x, t, p, _ = finer(x, t, np.ones(len(t), bool), p, t); x = x + kit.vertex_normals(x, t) * (chunks(lambda a, b: SK.relief("hand", a, .0005, b), p, p) * 1.086 * DEEP * .8)[:, None]; save("hands", x, t)
def eyes():
    """eyeballs with the iris hollowed out and the pupil drilled, the way a sculptor gives a stone face a look"""
    import face as FC
    e, q = np.load(C_ + "eyes_tmp.npz")["co"], np.load(C_ + "p_eyes.npz")["co"]; M = np.linalg.lstsq(np.c_[e, np.ones(len(e))], q, rcond=None)[0]; th = np.radians(np.r_[0, np.linspace(.4, 36, 150), np.linspace(38, 178, 50)]); m = 420; az = np.linspace(0, 2 * np.pi, m, endpoint=False); X, T = [], []
    for i, s in enumerate((1, -1)):
        A, Z = np.meshgrid(th[1:], az, indexing="ij"); d = np.degrees(A); fib = noise3(np.stack([np.cos(Z) * 15, np.sin(Z) * 15, d * .10], -1).reshape(-1, 3), 5 + i).reshape(d.shape); iris = ss((29.0 - d) / 1.3); pu = ss((12.6 - d) / 1.0); r = FC.eye_ball.__defaults__[2] + .00008 * np.exp(-((d - 30.2) / 1.3) ** 2) - iris * (.00042 + .00022 * ss((24 - d) / 10) - .000075 * fib * (1 - pu) + .00008 * np.exp(-((d - 17.5) / 1.2) ** 2)) - .0040 * pu
        v = np.stack([r * np.sin(A) * np.cos(Z), -r * np.cos(A), r * np.sin(A) * np.sin(Z)], -1).reshape(-1, 3); v = np.r_[[(0, -r[0].mean(), 0)], v]; k = np.arange(m); k1 = (k + 1) % m; t = [np.c_[0 * k, 1 + k, 1 + k1]]
        for j in range(len(th) - 2): a, b = 1 + j * m, 1 + (j + 1) * m; t += [np.c_[a + k, b + k, b + k1], np.c_[a + k, b + k1, a + k1]]
        X.append(np.c_[v + FC.EYE * (s, 1, 1), np.ones(len(v))] @ M); T.append(np.concatenate(t) + i * len(v))
    save("eyes", np.concatenate(X), np.concatenate(T))
def tubes(P, N, r, sides=3):
    """thin tapered tubes along the paths P (hair, step, 3); N: which way is up on the skin"""
    k, s, _ = P.shape; T = unit(np.gradient(P, axis=1)); B = unit(np.cross(T, N)); N = np.cross(B, T); a = np.arange(sides) * 2 * np.pi / sides; w = r[:, None] * np.linspace(1, .45, s) ** .8; ring = P[:, :, None] + w[:, :, None, None] * (np.cos(a)[None, None, :, None] * N[:, :, None] + np.sin(a)[None, None, :, None] * B[:, :, None]); tip = P[:, -1] + T[:, -1] * (r * 1.5)[:, None]; V = np.concatenate([ring.reshape(k, -1, 3), tip[:, None]], 1); m = s * sides + 1; f = []
    for j in range(s - 1):
        for q in range(sides): a_, b_ = j * sides + q, j * sides + (q + 1) % sides; f += [(a_, b_, b_ + sides), (a_, b_ + sides, a_ + sides)]
    for q in range(sides): f.append(((s - 1) * sides + q, (s - 1) * sides + (q + 1) % sides, s * sides))
    return V.reshape(-1, 3), (np.array(f)[None] + np.arange(k)[:, None, None] * m).reshape(-1, 3)
def hair():
    """brows, stubble and cropped hair as single strands, rooted and combed exactly like the painted ones"""
    import skin as SK
    d = np.load(C_ + "p_head_cut.npz"); X, t = d["co"].astype(float), d["tris"]; p = rest_of(X, np.load(C_ + "p_head.npz")["co"], np.load(C_ + "head_hi.npz")["co"].astype(float)); H = SK.Hairs(p, t, None, 1); nX = kit.vertex_normals(X, t); V, F = [], []; at = lambda b, i, a: np.einsum("nk,nkj->nj", b, a[t[i]])
    def grow(dens, fn, seed, flow, length, steps, wild, lift, rad, sides=3):
        q, r = H.roots(dens, fn, seed); k = len(q); w = r.normal(size=(k, 3)) * wild; L = (length(q) if callable(length) else length) * r.uniform(.55, 1.15, k); st = (L / steps)[:, None]; cur = q; P, N = [], []; lf = lift * r.uniform(.6, 1.4, k)
        for s in range(steps + 1):
            i, b, _ = H.B.closest(cur); cur = at(b, i, p); n = unit(at(b, i, nX)); P.append(at(b, i, X) + n * (-.00016 + 1.086 * L * lf * (s / steps) ** .85)[:, None]); N.append(n); m = unit(at(b, i, H.n)); v = flow(cur) + w; v = unit(v - (v * m).sum(1, keepdims=True) * m); cur = cur + v * st
        a, f = tubes(np.stack(P, 1), np.stack(N, 1), rad * r.uniform(.75, 1.2, k), sides); F.append(f + sum(map(len, V))); V.append(a); print("  %6d hairs" % k, flush=True)
    grow(70e4, SK.beard, 1, SK.flow_beard, lambda q: .0034 - .0017 * ss((1.462 - q[:, 2]) / .022), 3, .46, .32, .000075); grow(45e4, lambda q: SK.scalp(q) ** 1.5, 2, SK.flow_scalp, .0085, 4, .24, .10, .000088); T = SK.traces()
    for i, nm in enumerate(("brow_l", "brow_r")): grow(230e4, (lambda f: lambda q: np.maximum(f(q) - .06, 0))(SK.brow_density(T[nm])), 3 + i, SK.flow_brow(T[nm], 1), .0080, 6, .30, .13, .000105, 4)
    save("hair", np.concatenate(V), np.concatenate(F))
# ---------------------------------------------------------------- cloth
WEAVE = dict(jacket=("rough_linen", .50, .00008), hoodie=("jogging_melange", .74, .00016), hood=("jogging_melange", .74, .00016), jeans=("denim_fabric_04", 1.15, .00013))          # scan, its size on the cloth, relief: the numbers of paint.py
CLOTH = dict(jacket=("jacket", .0036, ("hem", "cf"), .030, 0, .9), hoodie=("hoodie2", .0040, ("bottom",), .030, 0, .6), hood=("hood", .0050, ("front",), 9, .030, 0), collar=("collar", .0036, ("fall", "end_l", "end_r"), 9, 0, 0), jeans=("jeans2", .0030, ("hem", "waist"), .022, 0, .9))          # garment: draped file, thickness, free edges, how far the cloth is turned in there, how far the round edge runs on past a corner, how much sharper its folds get
CUT = dict(jacket=1.4, hoodie=1.4, hood=1.4, jeans=.8)          # as with DEEP: threads a little prouder than in the normal map; denim is smoother than its scan
SHOWN = ("front_l", (.098, .455), .125)          # the spot on the jacket that the close-up shows, and how far around it the weave is cut
def rims(x, t, A, B, keep):
    """round edge between the outside A and the inside B of a sheet, along the kept part of its border: new points, triangles, the border points used and where their inner ends start"""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64); s = np.sort(e, 1); _, i, c = np.unique(s[:, 0] * len(x) + s[:, 1], return_index=True, return_counts=True); e = e[i[c == 1]]; n = len(x); nx, pv = np.full(n, -1), np.full(n, -1); nx[e[:, 0]] = e[:, 1]; pv[e[:, 1]] = e[:, 0]; v = np.nonzero((nx >= 0) & (pv >= 0))[0]
    def even(a, k):          # along the border, or every little pucker would show as a nick in the edge
        for _ in range(k): b = a.copy(); b[v] = .5 * a[v] + .25 * a[nx[v]] + .25 * a[pv[v]]; a = b
        return a
    k = int(np.clip((.004 / np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1).mean()) ** 2, 4, 200)); N = np.zeros((n, 3)); N[v] = unit(A[v] - B[v]); T = np.zeros((n, 3)); T[v] = unit(x[nx[v]] - x[pv[v]]); O = unit(np.cross(unit(even(T, k)), unit(even(N, k)))); f = e[keep[e].all(1)]; u, q = np.unique(f, return_inverse=True); q = q.reshape(-1, 2); m = len(u); mid, h = (A[u] + B[u]) / 2, (A[u] - B[u]) / 2; r = np.linalg.norm(h, axis=1)[:, None]
    a = np.linspace(0, np.pi, 12)[1:-1]; R = np.concatenate([mid + h * np.cos(w) + O[u] * r * np.sin(w) for w in a] + [B[u]]); ring = [u] + [n + i * m + np.arange(m) for i in range(len(a) + 1)]; F = np.concatenate([np.r_[np.c_[a_[q[:, 1]], a_[q[:, 0]], b_[q[:, 0]]], np.c_[a_[q[:, 1]], b_[q[:, 0]], b_[q[:, 1]]]] for a_, b_ in zip(ring[:-1], ring[1:])]); return R, F, u, n + len(R)
def field(g, names, q, res, *keys):
    """the tailor's relief at pattern points q (u, v, piece), each point with the detail its own mesh can carry"""
    import detail; o = {k: np.zeros(len(q)) for k in keys}; pc = np.round(q[:, 2]).astype(int)
    for r in np.unique(res):
        for i, nm in enumerate(names):
            m = np.nonzero((pc == i) & (res == r))[0]; f = detail.FN[g](nm, q[m, :2], r) if len(m) else {}
            for k in keys if len(m) else (): o[k][m] = f[k]
    return o
def sew(s, o):
    """closes a neck seam: a garment draped over another one ends 3-5 mm in front of it, and one could look in between. Draws its edge onto the other's edge, a hair past it, and lets the pull run out within 22 mm"""
    E = lambda g: [g.wid[g.q[k]] for k in g.q.files if k.endswith("|neck")]
    if not E(s) or not E(o): return
    a = np.unique(np.concatenate(E(s))); L = np.concatenate([resample(o.co[i], 800) for i in E(o)]); d, i = cKDTree(L).query(s.co[a]); D = (L[i] - s.co[a]) * ((d + .0008) / np.maximum(d, 1e-5) * (d < .012))[:, None]; d, j = cKDTree(s.co[a]).query(s.co, k=6); w = 1 / (d + .0004) ** 2; s.co = s.co + (D[j] * (w / w.sum(1, keepdims=True))[..., None]).sum(1) * (1 - ss(d[:, :1] / .022)); s.n = kit.vertex_normals(s.co, s.t)
def ease(s, free, wide=.012, reach=.035):
    """takes the small kinks out of a loose edge, the draped mesh is coarse there and a rolled edge shows every dent twice. The pull runs out inside the cloth"""
    e = np.concatenate([np.stack([s.wid[s.q[k]][:-1], s.wid[s.q[k]][1:]], 1) for k in s.q.files if k.startswith("edge|") and k.split("|")[2] in free]); a, i = np.unique(e, return_inverse=True); i = i.reshape(-1, 2); x = s.co[a]; two = (np.bincount(i.ravel(), minlength=len(a)) == 2)[:, None]; y = x.copy(); add = lambda v: np.stack([np.bincount(np.r_[i[:, 0], i[:, 1]], np.r_[v[i[:, 1], j], v[i[:, 0], j]], len(a)) for j in range(3)], 1)
    for _ in range(int(np.ceil(2 * (wide / np.linalg.norm(x[i[:, 0]] - x[i[:, 1]], axis=1).mean()) ** 2))): y = np.where(two, .5 * y + .25 * add(y), y)
    d, j = cKDTree(x).query(s.co, k=6); w = 1 / (d + .0004) ** 2; s.co = s.co + ((y - x)[j] * (w / w.sum(1, keepdims=True))[..., None]).sum(1) * (1 - ss(d[:, :1] / reach)); s.n = kit.vertex_normals(s.co, s.t)
def seen(names):
    """the draped garments, their folds made crisper as far as there is room towards the next layer, and for each the points that can be seen from anywhere outside; the rest lies under other clothes and stays coarse"""
    S_ = {g: Surf(CLOTH[g][0]) for g in names}; M = [(s.co, s.t) for s in S_.values()] + [(d["co"], d["tris"]) for d in (np.load(C_ + "p_%s_cut.npz" % k) for k in ("head", "hands"))]; o = np.cumsum([0] + [len(m[0]) for m in M]); B = kit.BVH(np.concatenate([m[0] for m in M]).astype(float), np.concatenate([m[1] + i for m, i in zip(M, o)]).astype(np.int32)); r = {}
    room = lambda x, n: (lambda f, _, d: np.where(f >= 0, d, .02))(*B.rays(x + n * .0004, n, 0, .02))
    for g, s in S_.items():
        v = np.maximum(B.ao(s.co + s.n * .001, s.n, 96, .0004, .6), B.ao(s.co - s.n * .001, -s.n, 96, .0004, .6) if CLOTH[g][3] > 1 else 0) > .012
        for _ in range(2): f = v[s.t].any(1); v = v.copy(); v[s.t[f].ravel()] = True
        a = ((s.co - smooth(s.co, s.t, 20)) * s.n).sum(1); a = np.clip(CLOTH[g][5] * (a - np.median(a)), -.4 * room(s.co, -s.n), .4 * room(s.co, s.n)); r[g] = (s, v, s.co + s.n * smooth(a[:, None], s.t, 1))
    for s, _, x in r.values(): s.co = x; s.n = kit.vertex_normals(x, s.t)
    for a, b in (("hood", "hoodie"), ("collar", "jacket")): sew(r[a][0], r[b][0])
    ease(r["hood"][0], CLOTH["hood"][2]); return r
def cloth(only=None):
    """every garment as a sheet with a thickness: fine along its seams, finest where the close-up looks, with a round edge wherever the cloth ends"""
    import paint
    OUT = seen(CLOTH); spot = OUT["jacket"][0].at(SHOWN[0], [SHOWN[1]])[0][0]; far = lambda x: np.linalg.norm(x[:, :3] - spot, axis=1)
    for g, (src, thick, free, turn, corner, _k) in CLOTH.items():
        torn = lambda o: (g == "jeans") * np.where(o["mat"] == 5, 1 - .45 * np.clip(o["thread"], 0, 1), .5 * (o["mat"] == 4))          # 1 where a tear lets the skin be seen, half of it on the threads that still hang across
        if only and g not in only: continue
        s, v, _x = OUT[g]; names = s.names; hit, _, gap = kit.BVH(s.co, s.t).rays(s.co - s.n * .0015, -s.n, 0, .02); th = np.where(hit >= 0, np.minimum(thick, .45 * (gap + .0015)), thick); e = np.concatenate([s.t[:, [0, 1]], s.t[:, [1, 2]], s.t[:, [2, 0]]]); e = np.r_[e, e[:, ::-1]]
        for _ in range(3): np.minimum.at(th, e[:, 0], th[e[:, 1]])          # where the sheet lies double there is no room for its full thickness, or its inside would come out on the other side
        x, t, q, pt = np.c_[s.co, np.zeros(len(s.co)), v, smooth(th[:, None], s.t, 6)], s.t, np.c_[s.uv, s.pid], s.ptri; L = [(k.split("|")[2] in free, resample(s.co[s.wid[s.q[k]]], 800)) for k in s.q.files if k.startswith("edge|")]; tree = cKDTree(np.concatenate([l for _, l in L])); loose = np.repeat([f for f, _ in L], [len(l) for _, l in L]); open_ = cKDTree(np.concatenate([l for f, l in L if f] or [np.full((1, 3), 9.)]))
        for _ in range(2): x, t, q, pt = finer(x, t, x[t][:, :, 4].min(1) > .5, q, pt)
        o = field(g, names, q, np.full(len(q), .0008), "thread", "mat"); f = ((o["thread"] > .2) | (torn(o) > 0))[pt].any(1)
        for _ in range(2): x[:, 3] = 0; x[t[f].ravel(), 3] = 1; f = x[t][:, :, 3].any(1)          # a stitched row and a little on both sides of it
        x, t, q, pt = finer(x, t, (far(x[t].mean(1)) < SHOWN[2]) | (x[t][:, :, 3:5].mean(1).min(1) > .6), q, pt)
        wid = np.zeros(len(q), np.int64); wid[pt.ravel()] = t.ravel(); m = np.nonzero(x[wid, 3] > .3)[0]; th = np.zeros(len(q)); o = field(g, names, q[m], np.full(len(m), .0005), "thread", "mat"); th[m] = np.maximum(o["thread"], torn(o)); x, t, q, pt = finer(x, t, (far(x[t].mean(1)) < SHOWN[2] - .010) | (th[pt].max(1) > .05), q, pt)          # and now only the threads themselves
        th = x[:, 5:]; x = x[:, :3]; wid = np.zeros(len(q), np.int64); wid[pt.ravel()] = t.ravel(); l = np.repeat(np.linalg.norm(x[t[:, [1, 2, 0]]] - x[t], axis=2).mean(1), 3); l = np.bincount(pt.ravel(), l, len(q)) / np.maximum(np.bincount(pt.ravel(), minlength=len(q)), 1); res = np.where(l < .0005, .00034, np.where(l < .0010, .00069, .00138)); n = kit.vertex_normals(x, t); o = field(g, names, q, res, "h", "thread", "mat"); h = o["h"] - .0042 * torn(o)          # the texture only has to look deep, here it is
        if g == "hood": h = field(g, names, q, np.full(len(q), .0028), "h")["h"] + .00042 * np.clip(o["thread"], 0, 1)          # its rim is seen against the light: the sharp end of the doubled hem would be a nick in the outline
        if g in WEAVE: nm, size, amp = WEAVE[g]; w = ss((SHOWN[2] - far(x[wid])) / .030) * (l < .0005); m = np.nonzero(w > 0)[0]; h[m] += 0 if not len(m) else amp * CUT[g] * w[m] * paint.Scan(nm, size, .00034)(q[m, 0], q[m, 1])[1] * (1 - np.clip(o["thread"][m], 0, 1)) * (o["mat"][m] < 3)
        h = np.bincount(wid, h, len(x)) / np.maximum(np.bincount(wid, minlength=len(x)), 1); A, B = x + n * h[:, None], x - n * th; d, i = tree.query(x, workers=4); R, F, u, end = rims(x, t, A, B, (d < .0025) & (loose[i] | (open_.query(x, workers=4)[0] < corner))); near = cKDTree(np.r_[x[u], [(9., 9, 9)]]).query(x, distance_upper_bound=turn, workers=4)[0] < turn; ti = t[near[t].all(1)][:, [0, 2, 1]]; to = np.full(len(x), -1); to[u] = end - len(u) + np.arange(len(u)); z = np.unique(ti); z = z[to[z] < 0]; to[z] = end + np.arange(len(z)); X = np.concatenate([A, R, B[z]]); more = {}
        if g in WEAVE: f, k = weave_map(nm); c = np.zeros((len(X), 2)); c[wid] = q[:, :2]; b = c[u]; j = cKDTree(x).query(x[u], k=24, workers=4)[1]; d = b[:, None] - c[j]; off = unit((d * (np.linalg.norm(d, axis=2) < .006)[..., None]).sum(1)); r = np.linalg.norm(A[u] - B[u], axis=1)[:, None] / 2; c[len(x):end] = np.concatenate([b + off * r * w_ for w_ in np.linspace(0, np.pi, len(R) // len(u) + 1)[1:]]); d, j = cKDTree(x[u]).query(x[z], workers=4); c[end:] = c[z] + off[j] * np.pi * r[j] * np.clip(1 - d / .020, 0, 1)[:, None]; done = np.zeros(len(X)); done[wid] = np.maximum(w, torn(o) > 0); more = dict(uv=(c / size * (1, k)).astype(np.float32), cut=done.astype(np.float32), weave=f, high=amp * CUT[g] * 8)
        save(g, X, np.concatenate([t, F, to[ti]]), **more)
def strings():
    """the drawstrings: out of the eyelet, over the hood's lower edge and down, braided. parts.py lets them run behind that edge, nobody sees it in the game"""
    import parts; from scipy.ndimage import gaussian_filter1d as gauss; H = Surf("hood"); d = np.load(C_ + "hi_strings.npz"); B = kit.BVH(H.co, H.t); W = parts.drawstring_paths(H, Surf("hoodie2")); X, T, o, k = [], [], 0, 0; st = .0004; ex = 20
    if len(d["co"]) != sum(14 * len(p) + 2 for p in W): print("  strings are built differently now, taken as they are"); return save("strings", d["co"], d["tris"])          # expects parts.drawstrings: rings of 14 points and two ends
    front = lambda q: (lambda h, _, f: np.where(h >= 0, f - .35 - .0038, 9))(*B.rays(q * (1, 0, 1) - (0, .35, 0), np.tile([0., 1, 0], (len(q), 1))))
    for p in W:
        n = len(p); r = np.linalg.norm(d["co"][o:o + 14 * n].reshape(n, 14, 3) - p[:, None], axis=2).mean(1); o += 14 * n + 2; y = np.minimum(p[:, 1], front(p)); y[:2] = p[:2, 1]
        for _ in range(14): y[2:-1] = np.minimum((y[1:-2] + 2 * y[2:-1] + y[3:]) / 4, y[2:-1])          # a cord bridges hollows
        print("  string brought forward by up to %.1f mm" % (1e3 * (p[:, 1] - y).max())); q = np.c_[p[:, 0], y, p[:, 2]]; q = np.r_[[q[0] - (q[1] - q[0]) / np.linalg.norm(q[1] - q[0]) * ex * st], q]; l = parts.arclen(q); s = np.arange(0, l[-1], st); q = gauss(np.stack([np.interp(s, l, q[:, j]) for j in range(3)], 1), 5.5, axis=0, mode="nearest"); m = s > .0050 + ex * st
        q[m, 1] = np.minimum(q[m, 1], front(q[m])); q = gauss(q, 3, axis=0, mode="nearest")[ex:]; s = parts.arclen(q); l = parts.arclen(p); c, t, uv = parts.tube(q, np.interp(s[-1] - s, (l[-1] - l)[::-1], r[::-1]), 60); a = uv[:-2, 1] * 10 * np.pi; z = uv[:-2, 0] * 2000; i = np.repeat(np.arange(len(q)), 60); v = c[:-2] - q[i]; c[:-2] += v / np.linalg.norm(v, axis=1, keepdims=True) * .00022 * np.maximum(np.cos(a + z) + .8 * np.cos(a), np.cos(a - z) - .8 * np.cos(a))[:, None]; X.append(c); T.append(t + k); k += len(c)
    save("strings", np.concatenate(X), np.concatenate(T))
def laces():
    """the laces without the part that lies hidden high up in the trouser leg: tied over the shaft they would come out through the cloth"""
    d = np.load(C_ + "hi_laces.npz"); x, t = d["co"].astype(float), d["tris"]; J = Surf("jeans2"); B = kit.BVH(J.co, J.t); hem = [J.co[J.wid[J.q[k]]] for k in J.q.files if k.endswith("|hem")]; hide = np.zeros(len(x), bool)
    for s in (1, -1):
        i = np.nonzero(x[:, 0] * s > 0)[0]; j = J.co[(J.co[:, 0] * s > 0) & (J.co[:, 2] < x[:, 2].max() + .03)]; k = cKDTree(j[:, 2:]).query(x[i, 2:], k=60)[1]; o = unit((x[i] - j[k].mean(1)) * (1, 1, 0)); hide[i] = (B.rays(x[i], o, 0, .030)[0] >= 0) | (B.rays(x[i], -o, 0, .007)[0] >= 0)
    if hem: hide &= cKDTree(np.concatenate([resample(h, 600) for h in hem])).query(x)[0] > .015
    save("laces", x, t[~hide[t].all(1)])
def boots():
    """the boots with what bake.py and paint.py draw on them: seams with two rows of stitches, grain, folds over the toes, mud on the welt, the lugs of the tread. Scuffs are only colour there, here they are dug into the leather"""
    import paint as PA, boots as BT; from collections import defaultdict; from inspect import signature; from types import SimpleNamespace; from scipy.ndimage import gaussian_filter1d as gauss
    d = np.load(C_ + "boot_hi.npz"); U, N, S, o = (d[k].astype(float) for k in "UNSo"); SC = dict(leather=PA.Scan("brown_leather", .26, .0004)); own = "sd" in signature(PA.boot_detail).parameters; holes = cKDTree(PA.eyelet_spots()); V, F, off = [], [], 0; n, m = U.shape[:2]; turn = lambda v, sd: BT.to_world(v, sd) - BT.to_world(0 * v, sd)
    def drawn(part, p, nr, rc, u, sd):          # heights in metres: what the bake draws, what the paint adds
        f = PA.boot_detail(p, rc, part, SimpleNamespace(mm=.0002, q=np.c_[u, u]), *((sd,) if own else ())); X = defaultdict(lambda: np.zeros(len(p)), {k: f[k] for k in ("h", "thread", "gap", "rub", "tone", "mat")}, P=BT.to_world(p, sd), N=turn(nr, sd), ao=np.ones(len(p))); return f, (PA.leather if part == "upper" else PA.rubber)(X, SC, None, .0004)[3]
    def points(x, t, Q, qt): i = np.zeros(len(Q), int); i[qt.ravel()] = t.ravel(); rc = np.zeros((len(x), 2)); rc[i] = Q; k = kit.vertex_normals(x, t); return rc, k * np.sign((k[:n * m] * N.reshape(-1, 3)).sum())
    def scuffs(p, k, seed):          # toe, heel and ball: scraped patches and single gouges with a raised lip
        x, y, z = p.T; r = np.random.default_rng(seed); bump = lambda f, s: noise3(p * f + seed, s); hit = np.clip(ss((y - .232) / .030) * ss((.066 - z) / .022) + .9 * ss((.020 - y) / .018) * ss((.080 - z) / .030) + .8 * np.exp(-((y - .190) / .036) ** 2) * ss((np.abs(x) - .036) / .012) * ss((.056 - z) / .020), 0, 1); s = ss((bump(62, 1) + .55 * bump(170, 2) + .18) / .30) * hit; h = -.00022 * s + .00016 * s * bump(900, 3) - .00010 * s * ss((noise3(np.c_[x * 240, y * 1500, z * 1500], 4) - .1) / .3)
        c = r.choice(len(p), 70, p=(hit + .03) / (hit + .03).sum()); T = cKDTree(p); P, D, R = [], [], []
        for i in c: a = r.normal(size=3) * (1, 1.6, .6); a = unit(a - (a @ k[i]) * k[i]); b = np.cross(k[i], a); l = r.uniform(.004, .022); s_ = np.linspace(-1, 1, 41); j = T.query(p[i] + a * (s_ * l)[:, None] + b * (r.uniform(-.25, .25) * l * s_ ** 2)[:, None])[1]; P.append(p[j]); D.append(r.uniform(.00012, .00042) * (1 - s_ ** 4)); R.append(np.full(41, r.uniform(.0004, .0009)))
        d, i = cKDTree(np.concatenate(P)).query(p, distance_upper_bound=.004); q = np.nonzero(np.isfinite(d))[0]; e = d[q] / np.concatenate(R)[i[q]]; h[q] += np.concatenate(D)[i[q]] * (.35 * np.exp(-((e - 1.7) / .6) ** 2) - np.exp(-e ** 2)); return h
    for sd in (1, -1):
        x, t, Q, qt = U.reshape(-1, 3), BT.grid_tris(n, m), np.stack(np.meshgrid(np.arange(n), np.arange(m + 1), indexing="ij"), -1).reshape(-1, 2).astype(float), BT.grid_tris(n, m + 1, False); low = lambda x: (x[:, 2] < .125) & (x[:, 2] > BT.welt(np.clip(x[:, 1], 0, .2825)) - .002)          # higher up the trousers hide it
        for q in range(2):
            rc, k = points(x, t, Q, qt); g = PA.boot_detail(x, rc, "upper", SimpleNamespace(mm=.0006 * .5 ** q, q=rc), *((sd,) if own else ())); w = ((np.maximum(g["gap"], g["rub"]) > .25) | (g["thread"] > .05) if q == 0 else g["thread"] > .05) & low(x); f = w[t].any(1); w[t[f].ravel()] |= q == 0; x, t, Q, qt = finer(x, t, w[t].any(1), Q, qt)
        rc, k = points(x, t, Q, qt); f, h = drawn("upper", x, k, rc, rc[:, 1], sd); y = x + k * ((1.2 * f["h"] + .9 * h + (1.7 * scuffs(x, k, 11 + sd) - .0004 * f["gap"]) * (1 - np.clip(f["thread"], 0, 1))) * ss((holes.query(x)[0] - .0045) / .0010))[:, None]; V.append(BT.to_world(y, sd)); F.append((t[:, [0, 2, 1]] if sd > 0 else t) + off); off += len(y)          # not under the eyelets, they are parts of their own
        # ten rings are enough for the shape of the sole, not for what is cut into it
        e = np.linalg.norm(np.diff(S, axis=0), axis=2).mean(1); a = np.concatenate([i + np.arange(c) / c for i, c in enumerate(np.ceil(e / np.where(np.arange(len(e)) < 3, .00035, .00055)).astype(int))] + [[len(S) - 1]]); i = np.minimum(a.astype(int), len(S) - 2); z = (a - i)[:, None, None]; g = gauss(S[i] * (1 - z) + S[i + 1] * z, 1., axis=0, mode="nearest"); c = np.arange(2 * len(o)) / 2; j = c.astype(int); z = (c - j)[:, None]; wrap = lambda b: np.concatenate([b, b[:1]]); mid = lambda b: wrap(b)[j] * (1 - z) + wrap(b)[j + 1] * z; g = np.stack([mid(r) for r in g])
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(wrap(o), axis=0), axis=1))]; T = np.roll(o, -1, 0) - np.roll(o, 1, 0); out = unit(mid(np.c_[T[:, 1], -T[:, 0]])); s = g.shape[:2]; p = g.reshape(-1, 3); k = kit.vertex_normals(p, BT.grid_tris(*s)); k *= np.sign(((g - g.mean(1, keepdims=True)) * k.reshape(g.shape))[s[0] // 2].sum()); A = np.repeat(a, s[1]); f, h = drawn("sole", p, k, np.c_[A, np.tile(c, s[0])], np.tile(np.interp(c, np.arange(len(l)), l), s[0]), sd)
        lug = np.clip(f["gap"] / .85, 0, 1) * (A > 6.9); y = p + k * (f["h"] + DEEP * h)[:, None] - np.c_[np.tile(out, (s[0], 1)), 0 * A] * (.0014 * lug)[:, None]; y = np.concatenate([y, BT.under(y[-s[1]:]).reshape(-1, 3)]); t = BT.grid_tris(len(y) // s[1], s[1]); V.append(BT.to_world(y, sd)); F.append((t[:, [0, 2, 1]] if sd > 0 else t) + off); off += len(y)          # the notches go right through the lower edge
    save("boots", np.concatenate(V), np.concatenate(F))
def frays():
    """the loose threads that the game mesh carries as little strips on hems and tears, as real yarn. A mesh without any leaves an empty file"""
    import pickle, os; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; V, F, r = [np.zeros((0, 3))], [np.zeros((0, 3), int)], np.random.default_rng(5); G = pickle.load(open(C_ + "game.pkl", "rb")) if os.path.exists(C_ + "game.pkl") else dict(parts=[])
    if os.path.exists(HERE + "/fray_hi.py") and any(p["name"] == "frays" and (p["isl"] == "fray").any() for p in G["parts"]): import fray_hi; return save("frays", *fray_hi.build(G))          # wide strips with a picture of the threads on them: then exactly those threads
    for p in G["parts"]:
        if p["name"] != "frays": continue
        t, x = p["t"], p["x"]; n = len(x); l = np.zeros(n); l[t.ravel()] = p["uv"][..., 1].ravel(); c = connected_components(coo_matrix((np.ones(t.size), (t.ravel(), np.roll(t, 1, 1).ravel())), (n, n)), directed=False)[1]; size = np.bincount(c)[c]
        for k in (4, 5):          # root left and right, middle left and right, tip; the short ones end in the middle
            i = np.nonzero(size == k)[0]; i = i[np.lexsort((l[i], c[i]))].reshape(-1, k); a, b, m = x[i[:, 0]], x[i[:, 1]], (x[i[:, 2]] + x[i[:, 3]]) / 2; R = (a + b) / 2; T = x[i[:, 4]] if k == 5 else m; m = m if k == 5 else (R + T) / 2; w = np.linalg.norm(b - a, axis=1); sd = unit(b - a); up = unit(np.cross(sd, T - R)); num = 1 + (w > .0010) + (w > .0014)
            for j in range(3):
                q = np.nonzero(num > j)[0]
                if not len(q): continue
                s = -.12 + (r.uniform(.70, 1.15, (len(q), 1)) + .12) * np.linspace(0, 1, 11); P = sum(f[..., None] * v[q][:, None] for f, v in ((2 * (s - .5) * (s - 1), R), (-4 * s * (s - 1), m), (2 * s * (s - .5), T))); L = np.linalg.norm(T - R, axis=1)[q, None]; e = ((j - (num[q] - 1) / 2) * .00060)[:, None] + .05 * L * np.sin(s * r.uniform(2, 7, (len(q), 1)) + r.uniform(0, 6, (len(q), 1))) * s; P = P + sd[q][:, None] * e[..., None] + up[q][:, None] * (.04 * L * np.sin(s * r.uniform(2, 7, (len(q), 1))) * s)[..., None]; v, f = tubes(P, np.repeat(up[q][:, None], 11, 1), r.uniform(.00018, .00027, len(q)), 6); F.append(f + sum(map(len, V))); V.append(v)
    save("frays", np.concatenate(V), np.concatenate(F))
if __name__ == "__main__":
    for a in sys.argv[1:] or ("head", "hands", "eyes", "hair", "cloth", "strings", "boots", "laces", "frays"):
        t0 = time.time(); globals()[a](); print("%s %.1fs" % (a, time.time() - t0), flush=True)
