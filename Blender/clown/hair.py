"""The Clown's hair: dyed, greasy, back-combed. Writes cache/hair.npz (fine) and cache/hair_lo.npz (game), BIND world space.

How it is built, big to small:
1. MASSES: every tuft is a few big swept horns of hair ("masses"), each with its own direction, bend, thickness and droop. All of them are melted together into one
   volume; its skin is the dark core (parts core_side, core_top) seen between the locks.
2. LOCKS lie along the surface of a mass like shingles, from the scalp or from half way up, and leave it only at their tips. They come in clumps of three that cling
   together and part again (leader and two followers). All follow one slow wind field, so neighbours agree; each has its own kinks.
3. strays, limp locks and thin wisps along the hairline.
Roots sit on the SCULPTED head: every place is given on the unsculpted base head (REST) and looked up through its triangle, so a new d_head.npz only needs a new run.

build("hi" | "lo") -> parts dict(name, bone, mat, co, tris, uv (t,3,2) metres, isl (t,), col, along (n,) 0 root .. 1 tip, tuft). "hi" and "lo" share part names, islands and (u, v):
u runs round the lock (0 = one edge, middle of the outer face at u = width / 2), v along it from the root 0. Six lock islands lock_a .. lock_f, two core islands core_side, core_top.
hairline(rest) -> metres inside the hair (positive) for a point of the unsculpted rest head: where the scalp has to be painted dark / may be deleted.
python hair.py [coarse]"""
import os, sys, time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import map_coordinates, gaussian_filter, spline_filter
import body, design as D, kit
from sculpt import ss, noise3 as noise3_c, noise3_py
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"
noise3 = lambda p, seed=0: noise3_py(p, seed) if len(p) < 6000 else noise3_c(p, seed)          # the C++ one starts its threads anew on every call: slow for a handful of points
unit = lambda v: np.asarray(v, float) / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
fb = lambda p, f, seed, o=3: sum(noise3(np.asarray(p, float) * f * 2 ** k + 11.7 * k + seed * .37, seed + k) * .55 ** k for k in range(o)) / 1.4

# ------------------------------------------------------------------ the head it grows on
class Head:
    def __init__(s):
        import assemble
        base, t = body.load(3); co, _, W = assemble.flesh(); P = body.bind(); i = body.IX["Head"]; s.R = P.A[i] / D.HEAD_K; m = base[:, 2] > 1.44; m = m & (np.linalg.norm(co - base, axis=1) < .2)
        f = t[m[t].all(1)]; u, inv = np.unique(f, return_inverse=True); s.t = inv.reshape(-1, 3).astype(np.int32); s.base = base[u]; s.x = P.skin(co[u], W[u]); s.n = unit(kit.vertex_normals(s.x, s.t)); s.B0 = kit.BVH(s.base, s.t); s.B = kit.BVH(s.x, s.t)
        e = (np.abs(s.base[:, 0]) > .0795) & (s.base[:, 2] < 1.592) & (s.base[:, 2] > 1.515); s.ear = [s.x[e & (s.base[:, 0] * g > 0)] for g in (1, -1)]
    def at(s, p):
        """place and normal on the sculpted head for a point given on the unsculpted rest head"""
        t, b, _ = s.B0.closest(np.atleast_2d(np.asarray(p, float))); return np.einsum("nk,nkj->nj", b, s.x[s.t[t]])[0], unit(np.einsum("nk,nkj->nj", b, s.n[s.t[t]]))[0]
    def bake(s, lo, hi, h=.006):
        """the same distance on a grid: thousands of small questions are asked while the locks grow"""
        n = np.ceil((hi - lo) / h).astype(int) + 1; g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3) * h + lo; d, nn, _ = s.dist(g); s.g = (lo, h, np.concatenate([d[:, None], nn], 1).reshape(*n, 4).astype(np.float32))
    def dist(s, x):
        """signed distance to the head and the normal there"""
        if len(x) < 1000 and hasattr(s, "g"): lo, h, A = s.g; q = ((x - lo) / h).T; r = [map_coordinates(A[..., k], q, order=1, mode="nearest") for k in range(4)]; return r[0], unit(np.stack(r[1:], 1)), None
        t, b, d = s.B.closest(x); q = np.einsum("nk,nkj->nj", b, s.x[s.t[t]]); n = unit(np.einsum("nk,nkj->nj", b, s.n[s.t[t]])); return ((x - q) * n).sum(1), n, q
    def turn(s, v): return np.asarray(v, float) @ s.R.T

# ------------------------------------------------------------------ masses: the volume
# name: (root on the rest head, way in mm from the root in head axes (x outwards, y back, z up), radius across mm, radius thick mm, droop)
# x is given for his left; "R" masses are mirrored
MASSES = dict(
    L_front=((.080, -.066, 1.620), ((16, 12, 8), (48, 28, 30), (84, 44, 72)), 33, 25, 0),
    L_main =((.080, -.028, 1.610), ((32, 12, 4), (74, 30, 16), (112, 54, 42)), 46, 40, 0),
    L_back =((.074, .016, 1.628), ((24, 26, 8), (50, 56, 26), (72, 84, 58)), 44, 36, 0),
    L_ear  =((.072, .012, 1.588), ((28, 22, -6), (64, 48, -18), (98, 74, -12)), 44, 38, .1),
    L_low  =((.064, .016, 1.562), ((20, 20, -4), (46, 40, -16), (74, 56, -24)), 36, 29, .15),
    R_main =((.080, -.018, 1.606), ((28, 14, -2), (62, 34, -6), (92, 54, -4)), 40, 35, .2),
    R_back =((.074, .020, 1.624), ((24, 28, 4), (50, 56, 18), (74, 84, 48)), 42, 34, 0),
    R_ear  =((.072, .014, 1.590), ((26, 24, -6), (56, 52, -22), (86, 80, -24)), 40, 34, .2),
    R_low  =((.064, .018, 1.562), ((18, 20, -6), (40, 40, -20), (60, 54, -32)), 34, 27, .3),
    B_mid  =((0, .058, 1.622), ((4, 28, 2), (2, 54, 0), (-8, 78, 8)), 46, 34, 0),
    B_left =((.036, .048, 1.604), ((10, 28, 0), (22, 58, -4), (38, 82, 0)), 44, 33, 0),
    B_right=((-.036, .048, 1.602), ((-8, 28, -2), (-20, 56, -10), (-32, 78, -12)), 44, 33, .1),
    N_left =((.032, .046, 1.578), ((6, 18, -6), (12, 34, -18), (22, 44, -32)), 34, 24, .3),
    N_right=((-.030, .046, 1.578), ((-4, 18, -6), (-8, 32, -20), (-10, 40, -34)), 34, 24, .3),
    T_flame=((0, -.094, 1.670), ((2, -6, 28), (-4, -2, 60), (9, 20, 94)), 28, 20, 0),
    T_two  =((0, -.070, 1.680), ((-2, 8, 20), (-5, 24, 38), (-3, 48, 50)), 30, 18, 0),
    T_three=((0, -.038, 1.686), ((3, 10, 18), (6, 28, 34), (2, 56, 42)), 30, 18, 0),
    T_four =((0, -.004, 1.680), ((-2, 14, 15), (-6, 36, 26), (-10, 62, 28)), 30, 18, 0),
    T_five =((0, .028, 1.662), ((2, 20, 12), (6, 44, 18), (12, 70, 14)), 32, 21, .1))
TUFTS = ("L", "R", "B", "N", "T")
def prof(s): return np.interp(s, (-.2, 0, .18, .42, .68, .88, 1.0, 1.2, 1.6), (1.0, 1.02, 1.03, .95, .74, .48, .30, .16, .10))
smax = lambda a, b, k: k * np.logaddexp(a / k, b / k)

class Mass:
    def __init__(s, name, H, spec):
        root, way, ra, rb, s.droop = spec; s.name, s.tuft = name, name[0]; root = np.array(root, float)
        if s.tuft in "LR": way = [np.array(w) * ((.81, .90, .93) if s.tuft == "L" else (.88, .92, .95)) for w in way]
        if s.tuft == "R": root = root * (-1, 1, 1); way = [np.array(w) * (-1, 1, 1) for w in way]
        o, n = H.at(root); w = H.turn(np.array(way, float) * .001); q = np.vstack([o - n * .020, o + n * .002, o + w]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; l = l - l[1]; s.L = l[-1]; f = CubicSpline(l / s.L, q, bc_type="natural"); s.s = np.linspace(-.15, 1.3, 59); s.P = f(np.minimum(s.s, 1)) + np.maximum(s.s - 1, 0)[:, None] * f(1.0, 1)
        T = unit(np.gradient(s.P, axis=0)); v = H.turn((1., 0, 0)) if s.tuft == "T" else H.turn((0, 0, 1.)) if abs(T[30] @ H.turn((0, 0, 1.))) < .85 else H.turn((0, -1., 0)); N = np.zeros_like(T)
        for i in range(len(T)): v = v - (v @ T[i]) * T[i]; v = unit(v); N[i] = v
        s.T, s.N, s.Bn = T, N, np.cross(T, N); s.ra, s.rb = ra * .001 * prof(s.s), rb * .001 * prof(s.s)          # ra along B, rb along N
    def field(s, x):
        """distance to the mass's surface (negative inside, roughly metres) and the direction its hair runs"""
        I = cKDTree(s.P).query(x, workers=3)[1]
        e = x - s.P[I]; h = (e * s.T[I]).sum(1); st = s.L * (s.s[1] - s.s[0]); past = np.where(I == len(s.P) - 1, np.maximum(h, 0), np.where(I == 0, np.minimum(h, 0), 0)); a, b = (e * s.Bn[I]).sum(1), (e * s.N[I]).sum(1); ra, rb = s.ra[I], s.rb[I]; r = np.sqrt((a / ra) ** 2 + (b / rb) ** 2 + (past / .012) ** 2); return (r - 1) * np.minimum(ra, rb), s.T[I]

class Volume:
    """all masses melted together with a thin layer over the hairy scalp; distance and hair direction on a grid"""
    def __init__(s, H, M, h=.008, melt=.007):
        s.H, s.M, s.h = H, M, h; P = np.vstack([m.P[(m.s > 0) & (m.s < 1.05)] for m in M.values()]); s.lo = P.min(0) - .075; H.bake(s.lo, P.max(0) + .075); s.dim = np.ceil((P.max(0) + .075 - s.lo) / h).astype(int) + 1; g = np.stack(np.meshgrid(*[np.arange(k) for k in s.dim], indexing="ij"), -1).reshape(-1, 3) * h + s.lo
        Fs = dict(side=np.full(len(g), -9.), top=np.full(len(g), -9.)); w_ = np.full(len(g), 1e-9); fl = np.zeros((len(g), 3)); dr = np.zeros(len(g))
        for m in M.values(): f, T = m.field(g); k = "top" if m.tuft == "T" else "side"; Fs[k] = smax(Fs[k], -f, melt); w = np.exp(-np.clip(f + .02, -.05, .2) / .012); w_ += w; fl += w[:, None] * T; dr += w * m.droop
        d, n, _ = H.dist(g); t, b, _ = H.B.closest(g); rp = np.einsum("nk,nkj->nj", b, H.base[H.t[t]]); hl = hairline(rp) - .0045; shell = .026 * ss(hl / .024) - .008 - np.abs(d); shell[np.abs(d) > .05] = -9; mid = np.abs(rp[:, 0]) < .022; hi_ = (rp[:, 2] > 1.655) | (rp[:, 1] < -.09); Fs = {k: smax(f, np.where((mid & hi_) == (k == "top"), shell, -9), .004) for k, f in Fs.items()}; F = np.maximum(Fs["side"], Fs["top"])          # hair all over the hairy scalp, thinning to nothing at its edge
        sh = tuple(s.dim); s.Fs = {k: (-f).reshape(sh).astype(np.float32) for k, f in Fs.items()}; s.F = (-F).reshape(sh).astype(np.float32); s.flow = (unit(fl / w_[:, None]) + .30 * wind(g)).reshape(*sh, 3).astype(np.float32); s.droop = (dr / w_).reshape(sh).astype(np.float32); s.G = np.stack([gaussian_filter(g_, .7) for g_ in np.gradient(np.clip(s.F, -.07, .07), h)], -1); s.C2 = {k: spline_filter(np.clip(f, -.07, .07), 2) for k, f in s.Fs.items()}
    def smooth_f(s, grp, x): return map_coordinates(s.C2[grp], ((x - s.lo) / s.h).T, order=2, mode="nearest", prefilter=False)
    def _at(s, A, x): q = ((x - s.lo) / s.h).T; return map_coordinates(A, q, order=1, mode="nearest") if A.ndim == 3 else np.stack([map_coordinates(A[..., k], q, order=1, mode="nearest") for k in range(A.shape[3])], -1)
    def f(s, x): return s._at(s.F, x)
    def n(s, x): return unit(s._at(s.G, x))
    def skin(s, grp, h, nu=None, nv=None):
        """the volume's surface as a grid of rays; under the scalp where there is no hair"""
        nu, nv = nu or (int(.5 / h) if grp == "side" else int(.3 / h)), nv or (int(.26 / h) if grp == "side" else int(.13 / h)); u, v = [a.ravel() for a in np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")]; o, d = fan(s.H, grp, u, v); t, _, r = s.H.B.rays(o, d, 0, .3); r = np.where(t >= 0, r, .08) - .004; hit = r.copy(); prev = np.full(len(u), .05); todo = np.arange(len(u))
        for k in np.arange(.19, .02, -.0025):
            todo = todo[r[todo] < k]; f = s.smooth_f(grp, o[todo] + d[todo] * k); m = f <= 0; j = todo[m]; hit[j] = np.maximum(r[j], k + .0025 * -f[m] / np.maximum(prev[j] - f[m], 1e-6)); prev[todo] = f; todo = todo[~m]
        x = o + d * hit[:, None]
        for e in s.H.ear: l = np.linalg.norm((x - (e.max(0) + e.min(0)) / 2) / ((e.max(0) - e.min(0)) / 2 + .003), axis=1); hit = hit + (r - hit) * (1 - ss((l - 1.0) / .3))          # never inside the shell of an ear
        hit = hit.reshape(nu + 1, nv + 1); big = gaussian_filter(hit, [.011 * nu / (.5 if grp == "side" else .3), .011 * nv / (.26 if grp == "side" else .13)]); g = np.minimum(gaussian_filter(hit, .8), np.maximum(big + .007, r.reshape(hit.shape))) if grp == "side" else gaussian_filter(hit, .8); g = np.where(hit <= r.reshape(hit.shape) + 1e-6, np.minimum(g, hit), g); x = o + d * g.ravel()[:, None]; i, j = [a.ravel() for a in np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")]; A = i * (nv + 1) + j; q = np.concatenate([np.stack([A, A + nv + 1, A + nv + 2], 1), np.stack([A, A + nv + 2, A + 1], 1)]).astype(np.int32); e = np.einsum("ij,ij->i", np.cross(x[q[:, 1]] - x[q[:, 0]], x[q[:, 2]] - x[q[:, 0]]), d[q[:, 0]]).sum(); q = q if e > 0 else q[:, ::-1].copy(); return dict(co=x, n=unit(kit.vertex_normals(x, q)), tris=q, u=u, v=v, d=d)
    def along(s, x): v = s.run(x); n = s.n(x); return unit(v - n * (v * n).sum(-1, keepdims=True) * .96)          # the hair's direction pressed flat on to the surface
    def run(s, x): return unit(s._at(s.flow, x))

# ------------------------------------------------------------------ the six lock shapes (islands)
# width mm (at its widest), thickness mm, length mm, grooves on the outer face, width profile over v (0 .15 .35 .6 .8 .93 1)
SHAPES = dict(
    lock_a=(21, 8.0, 120, 7, (1.0, 1.0, .94, .76, .50, .32, .20)), lock_b=(18, 7.5, 100, 6, (.95, 1.0, .90, .70, .47, .31, .22)), lock_c=(24, 8.5, 110, 8, (.90, 1.0, 1.0, .84, .55, .30, .18)),
    lock_d=(17, 7.5, 135, 6, (1.0, .98, .90, .78, .60, .42, .25)), lock_e=(19, 7.5, 85, 6, (1.0, 1.0, .88, .66, .45, .30, .22)), lock_f=(13, 7.5, 125, 5, (1.0, .97, .92, .82, .68, .50, .34)))
KN = (0, .15, .35, .6, .8, .93, 1)
seed_of = {k: 11 + 17 * i for i, k in enumerate(SHAPES)}

def strands(isl, q, v, n, deep):
    """relief of a lock: q 0..2 round it (0 edge, .5 middle of the outer face, 1 other edge, 1..2 underside), v 0..1 along -> metres. Round strands of unequal width and height with sharp valleys;
    they wander, run together, and some end before the lock does"""
    sd = seed_of.get(isl, 5); nz = lambda a, b, c, k: noise3(np.stack([a, b, a * 0 + c + sd * 3.1], -1).reshape(-1, 3), sd + k).reshape(q.shape); qq = np.where(q < 1, q, 1 + (q - 1) * .8); h = np.zeros(q.shape); qq = qq + nz(qq * 2.1, v * 1.3, 0, 1) * .10 + nz(qq * 0 + .5, v * 2.4, 7.7, 2) * .05
    for k, (m, a) in enumerate(((n, 1.0), (n * 2.6, .42), (n * 6.1, .16))):
        x = qq * m + nz(qq * 3 + k, v * (2.6 + k), 3.3 * k, 3 + k) * .35; i = np.floor(x); f = x - i; r = np.sin(np.pi * f) ** .6; u = np.sin(i * 2.399 * (k + 1) + sd); h = h + a * (r - 1) * (.75 + .25 * u) + a * .30 * u * r
        if k < 2: h = h - a * .9 * ss((v - (.90 + .13 * np.sin(i * 4.1 + sd + k))) / .06) * (u < .5)
    return h * deep

def tube(name, isl, P, N, w, t, level, par, col, res, under=.22, lo_rows=None, lo_q=None, n_groove=6, deep=.0016, tuft="L", core=False):
    """a lock along P (k,3), outer face towards N, widths w and thickness t over the length. par = (perimeter, length) of its island in metres"""
    k = len(P); x0 = np.linspace(0, 1, k); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); T = unit(np.gradient(P, axis=0)); N = unit(N - (N * T).sum(1, keepdims=True) * T); B = np.cross(T, N)
    if level == "hi": v = np.linspace(0, 1, max(int(L / (res * 4)), 10) + 1); m = max(int((w.max() * 2.3) / res), 12); q = np.arange(m) / m * 2
    else: v = np.asarray(lo_rows, float); q = np.asarray(lo_q, float); m = len(q); w = w * 1.06
    f = lambda A: np.stack([np.interp(v, x0, A[:, j]) for j in range(A.shape[1])], 1) if A.ndim > 1 else np.interp(v, x0, A)
    p, n, b, wv, tv = f(P), unit(f(N)), unit(f(B)), f(w), f(t); Q, V = np.meshgrid(q, v)
    if core: a, c = np.cos(Q * np.pi) * wv[:, None] / 2, np.sin(Q * np.pi) * tv[:, None] / 2; a = -a
    else:
        a = np.where(Q < 1, 2 * Q - 1, 3 - 2 * Q); c = np.where(Q < 1, np.abs(1 - a * a) ** .72 * (1 - under), -np.abs(1 - a * a) ** .8 * under) * tv[:, None]; a = a * wv[:, None] / 2
    co = p[:, None] + b[:, None] * a[..., None] + n[:, None] * c[..., None]
    end = P[-1] + T[-1] * w[-1] * .8; n_ = len(v); co = np.vstack([co.reshape(-1, 3), end]); i, j = [z.ravel() for z in np.meshgrid(np.arange(n_ - 1), np.arange(m), indexing="ij")]; jj = (j + 1) % m; A, B_, C_, D_ = i * m + j, i * m + jj, (i + 1) * m + jj, (i + 1) * m + j
    qe = np.r_[q, 2.0]; U = lambda j: qe[j] * par[0] / 2; vv = np.r_[v] * par[1] * .97; e = len(co) - 1; r = (n_ - 1) * m
    tr = np.vstack([np.stack([A, B_, C_], 1), np.stack([A, C_, D_], 1), np.stack([r + np.arange(m), r + (np.arange(m) + 1) % m, np.full(m, e)], 1)]); jn = np.arange(m)
    uv = np.concatenate([np.stack([np.stack([U(j), vv[i]], 1), np.stack([U(j + 1), vv[i]], 1), np.stack([U(j + 1), vv[i + 1]], 1)], 1), np.stack([np.stack([U(j), vv[i]], 1), np.stack([U(j + 1), vv[i + 1]], 1), np.stack([U(j), vv[i + 1]], 1)], 1),
                         np.stack([np.stack([U(jn), np.full(m, vv[-1])], 1), np.stack([U(jn + 1), np.full(m, vv[-1])], 1), np.stack([(U(jn) + U(jn + 1)) / 2, np.full(m, par[1])], 1)], 1)])
    g = co[tr]; ctr = np.repeat(p, m, 0).mean(0); s_ = np.einsum("ij,ij->i", np.cross(g[:, 1] - g[:, 0], g[:, 2] - g[:, 0]), g.mean(1) - np.vstack([p[i], p[i], np.repeat(p[-1:], m, 0)])).sum()
    if level == "lo" and not core: k_ = ~((i == 0) & (j == 2)); k_ = np.r_[k_, k_, np.ones(m, bool)]; tr, uv = tr[k_], uv[k_]          # the underside of the buried root is never seen
    if s_ < 0: tr = tr[:, ::-1].copy(); uv = uv[:, ::-1].copy()
    h = strands(isl, Q, V, n_groove, 1.0); al = np.r_[V.ravel(), 1.0]
    if level == "hi": fade = np.minimum(1, wv / max(w.max(), 1e-6) * 1.4)[:, None]; d = np.r_[(h * fade * deep).ravel(), 0]; co = co + kit.vertex_normals(co, tr) * d[:, None]
    c = col(al, np.r_[np.clip(h, -1.4, .4).ravel(), 0], np.r_[Q.ravel(), .5])
    return dict(name=name, bone="Head", mat="hair", co=co, tris=tr.astype(np.int32), uv=uv, isl=np.full(len(tr), isl), col=c.astype(np.float32), along=al.astype(np.float32), tuft=tuft)

ROOT, MID, TIP = np.array((.050, .006, .004)), np.array((.215, .021, .012)), np.array((.31, .062, .024))
def paint(sd, dark=1.0, grey=0.0):
    rs = np.random.RandomState(sd % 99991); k = rs.uniform(.78, 1.18); bleach = rs.uniform(.1, 1)
    def f(v, h, q):
        c = ROOT + (MID - ROOT) * ss((v - .02) / .42)[:, None]; c = c + (TIP - c) * (ss((v - .62) / .4) * bleach)[:, None]; c = c + (np.array((.20, .15, .10)) - c) * grey * .7
        return c * (k * dark * np.clip(1 + .75 * h, .22, 1.2) * np.where(q > 1, .75, 1))[:, None]
    return f

# ------------------------------------------------------------------ locks on the masses
def wind(p, seed=71):
    """slow wind all hair obeys: neighbours bend the same way"""
    return np.stack([noise3(p * 13 + o, seed + i) for i, o in enumerate((0, 31.7, 77.1))], -1)

class Lock:
    def __init__(s, name, isl, P, N, k, roll, tuft, seed, grey=0., thick=1., thin_root=.5): s.name, s.isl, s.P, s.N, s.k, s.roll, s.tuft, s.seed, s.grey, s.thick, s.thin_root = name, isl, P, N, k, roll, tuft, seed, grey, thick, thin_root
    def mesh(s, level, res):
        w0, t0, L0, n, pr = SHAPES[s.isl]; x = np.linspace(0, 1, len(s.P)); w = np.interp(x, KN, pr) * w0 * .001 * s.k; w = np.convolve(np.pad(w, 3, mode="edge"), np.ones(7) / 7, "valid") * (1 - s.thin_root * (1 - ss(x / (.16 if s.thin_root < .6 else .30 if s.thin_root < .8 else .58)))); t = np.minimum(t0 * .001 * s.k * s.thick * np.interp(x, KN, (.8, 1, 1, .95, .8, .6, .45)), w * .8); T = unit(np.gradient(s.P, axis=0)); N = unit(s.N - (s.N * T).sum(1, keepdims=True) * T); B = np.cross(T, N); a = s.roll[:, None]; N = N * np.cos(a) + B * np.sin(a)
        return dict(tube(s.name, s.isl, s.P, N, w, t, level, (w0 * .001 * 2.35, L0 * .001), paint(s.seed, 1, s.grey), res, lo_rows=lo_rows(s.P, 4 if np.linalg.norm(np.diff(s.P, axis=0), axis=1).sum() > .072 else 3), lo_q=(0, .5, 1), n_groove=n, tuft=s.tuft), root=s.P[0], tip=s.P[-1])

def lo_rows(P, n=4):
    """n rings where the lock bends most; the tip point follows at the end"""
    x = np.linspace(0, 1, len(P)); T = unit(np.gradient(P, axis=0)); k = np.linalg.norm(np.gradient(T, axis=0), axis=1) * len(P); g = .8 + np.sqrt(np.convolve(np.pad(k, 4, mode="edge"), np.ones(9) / 9, "valid")); G = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2)]; r = np.interp(np.linspace(0, 1, n) * .90, G / G[-1], x); r[0] = 0; return r

def settle(P, H, half, root=.10, keep=1.0):
    """push a centre line out of the head and off the ears, smoothly"""
    x = np.linspace(0, 1, len(P))
    for it in range(3):
        d, n, _ = H.dist(P); need = half * ss((x - root * .3) / (root * 1.6)) - .012 * (1 - ss(x / root)) * keep; push = np.maximum(need - d, 0) * (d > -.05); push = np.convolve(np.pad(push, 3, mode="edge"), np.ones(7) / 7, "valid"); P = P + n * push[:, None]
        for e in H.ear:
            c = (e.max(0) + e.min(0)) / 2; r = (e.max(0) - e.min(0)) / 2 + .010 + half; q = (P - c) / r; l = np.linalg.norm(q, axis=1); o = np.maximum(1 - l, 0) * ss((x - .02) / .1); u = q * (.35, 1, 1); u = unit(u) * r; P = P + u * (o * .9)[:, None]
    return P

def bury(P, V, H, reach=.17, deep=.0085):
    """no root may be seen: the first part of every lock lies under the surface of the volume or of the scalp"""
    x = np.linspace(0, 1, len(P)); need = deep * (1 - ss(x / reach)) ** .7
    sk = H.dist(P)[0]
    for _ in range(8): f = np.minimum(V.f(P), sk); n = V.n(P); push = np.clip(f + need, 0, .004) * (x < reach); P = P - n * push[:, None]
    k = np.ones(5) / 5; Q = np.stack([np.convolve(np.pad(P[:, a], 2, mode="reflect", reflect_type="odd"), k, "valid") for a in range(3)], 1); return Q

def build_locks(H, V, seed=5):
    """clumps spread evenly over the volume's surface, every lock a line that follows the flow of the hair and lets go of it near its end"""
    rs = np.random.RandomState(seed); out = []
    for grp, n, crest in (("side", N_CLUMPS, 0), ("top", N_TOP, 0), ("top", N_CREST, 1)):
        c = V.skin(grp, .004); x = c["co"]; dh = H.dist(x)[0]; ok = (dh > .006) if grp == "side" else (dh > .008) & (dh < .034) if not crest else dh > .042; tr = c["tris"][ok[c["tris"]].all(1)]; ar = np.linalg.norm(np.cross(x[tr[:, 1]] - x[tr[:, 0]], x[tr[:, 2]] - x[tr[:, 0]]), axis=1); far = H.dist(x[tr].mean(1))[0]; ar = ar * np.interp(far, (0, .02, .09), (.8, .9, 1.35)); k = rs.choice(len(tr), 1500, p=ar / ar.sum()); X = x[tr[k]].mean(1); w = np.interp(far[k], (0, .02, .09), (.88, .95, 1.15)); d = np.full(len(X), .3); got = 0; steep = np.abs((V.run(X) * V.n(X)).sum(1)); w[steep > (.70 if crest else .88)] = 0          # where the hair points straight at you there is no way along the surface
        ends = [int(np.argmin(np.linalg.norm(X - (m.P[int(np.searchsorted(m.s, .78))] + V.n(m.P[int(np.searchsorted(m.s, .78))][None])[0] * .01), axis=1))) for m in V.M.values() if m.tuft in "LRB"] if grp == "side" else []
        for _ in range(n * 3):
            if got >= n: break
            j = ends.pop(0) if ends else int(np.argmax(d * w * rs.uniform(.85, 1, len(d)))); c = clump(V, H, X[j], rs, "%s%02d" % ("crest" if crest else grp, got), grp, crest); w[j] = 0; far = max(np.minimum(V.f(l.P[:3]), H.dist(l.P[:3])[0]).max() for l in c)
            if far > -.0012: continue                                                  # a root would show: try the next place
            out += c; got += 1; d = np.minimum(d, np.linalg.norm(X - X[j], axis=1))
    return out + [l for l in by_hand(H, np.random.RandomState(seed + 1)) if not l.name.startswith("T_brow")] + wisps(V, H, np.random.RandomState(seed + 2))          # the two locks over the forehead read as a gash in the player's view

STEP = .003
def trace(V, x, L, at, lift, flick, droop, let, rs, layer=0.0):
    """hair line through x: L metres long, x at share `at` of it. Buried at the root, on the surface in the middle, free from share `let` on"""
    nb, nf = max(int(L * at / STEP), 2), max(int(L * (1 - at) / STEP), 2); depth = lambda t: np.interp(t, (0, .14, .36, .6, 1), (-.016, -.005, .0005, .0025, .004)) + layer * ss(t / .4); out = []
    for sg, n in ((-1, nb), (1, nf)):
        p = x.copy(); q = [p.copy()]; v = V.run(p[None])[0]; v = v - (v @ V.n(p[None])[0]) * V.n(p[None])[0] * .6; v = unit(v); N = V.n(p[None])[0]; Ns = [N]
        for i in range(n):
            t = at + sg * (i + 1) * STEP / L; r = V.run(p[None])[0]; m = V.n(p[None])[0]
            if t < let: err = V.f(p[None])[0] - depth(t); r = r - m * (r @ m) * .72 - sg * m * np.clip(err / .012, -.8, .8); v = unit(v * .55 + r * .45); N = m
            else: u = (t - let) / (1 - let); v = unit(v * .90 + r * .10 + m * lift * .10 + flick * (.10 + .10 * u) + np.array((0, 0, -1.)) * droop * .10)
            p = p + sg * v * STEP; q.append(p.copy()); Ns.append(N)
        out.append((q, Ns))
    if V.H.dist(np.array(out[0][0]))[0].min() < -.006 and at * L > .02: out[0] = tuple(o[:max(int(np.argmax(V.H.dist(np.array(out[0][0]))[0] < -.006)), 2) + 1] for o in out[0])          # the root goes 6 mm into the scalp, not through the head
    P = np.array(out[0][0][::-1] + out[1][0][1:]); N = np.array(out[0][1][::-1] + out[1][1][1:]); l = np.linspace(0, 1, len(P)); t = np.linspace(0, 1, 41); f = lambda A: np.stack([np.interp(t, l, A[:, k]) for k in range(3)], 1); sm = lambda A: np.stack([np.convolve(np.pad(A[:, k], 3, mode="reflect", reflect_type="odd"), np.ones(7) / 7, "valid") for k in range(3)], 1); return sm(f(P)), unit(sm(f(N)))

def flame(V, x): return min((m for m in V.M.values() if m.tuft == "T"), key=lambda m: np.linalg.norm(m.P[8:30] - x, axis=1).min())
def gather(m, P, k=.62):
    """the mohawk's locks lean together into the point of their flame"""
    I = cKDTree(m.P).query(P)[1]; e = P - m.P[I]; e = e - m.T[I] * (e * m.T[I]).sum(1, keepdims=True); return P - e * (k * ss((np.linspace(0, 1, len(P)) - .30) / .60))[:, None]

def clump(V, H, x, rs, name, grp, crest=0):
    """a leader and two followers that cling to it and part again"""
    top = grp == "top" and not crest; out = []; fm = flame(V, x) if top else None; L = (fm.L + .030) * rs.uniform(.85, 1.35) if top else rs.uniform(.095, .135) if not crest else rs.uniform(.060, .085); n = V.n(x[None])[0]; r = V.run(x[None])[0]; S = unit(np.cross(r, n)); droop = float(V._at(V.droop, x[None])[0]) * 1.2 + (rs.uniform(.5, 1.1) if rs.rand() < .13 else 0) * (1 if abs(x[0]) > .085 else .35); lift = rs.uniform(-.1, .9); fl = (S * rs.uniform(-.9, .9) + n * rs.uniform(-.5, .5)) * (1 if not top else .45); let = rs.uniform(.52, .72) if not top else rs.uniform(.60, .82); layer = rs.uniform(0, .005) if not top else rs.uniform(0, .003); at = rs.uniform(.34, .46)
    edge = H.dist(x[None])[0][0]; ks = np.interp(edge, (.004, .02, .045), (.66, .82, 1.0)); L = L * np.interp(edge, (.004, .02, .045), (.72, .88, 1.0)) if not top else L; at = at if not top else (edge + .012) / L; ks = ks if not top else rs.uniform(.80, .98); t = np.linspace(0, 1, 41); lead, Nl = trace(V, x, L, at, lift, fl, droop, let, rs, layer); lead = lead + kink(t, rs, .0035); side = rs.permutation([1, -1]); tuft = "T" if grp == "top" else "L" if x[0] > .085 else "R" if x[0] < -.085 else "B"
    for f in range(3):
        if f == 0: P, N, k, isl = lead, Nl, rs.uniform(1.0, 1.2), rs.choice(["lock_a", "lock_c", "lock_d"])
        else:
            g = side[f - 1]; l2 = L * rs.uniform(.66, .97); y = x + S * g * rs.uniform(.013, .020) + r * rs.uniform(-.012, .012); P, N = trace(V, y, l2, at + rs.uniform(-.05, .05), lift + rs.uniform(-.4, .4), fl + S * g * rs.uniform(0, .5), droop, let + rs.uniform(-.08, .05), rs, layer - rs.uniform(0, .003)); P = P + kink(t, rs, .003)
            d = np.linalg.norm(lead[None] - P[:, None], axis=2).argmin(1); j = np.maximum.accumulate(d); cl = rs.uniform(.35, .8) * ss((t - .1) / .5) * (1 - .6 * ss((t - .70) / .30)); T_e = unit(lead[-1] - lead[-4]); tgt = lead[j] + np.outer(np.maximum((P - lead[-1]) @ T_e, 0) * (j >= 40), T_e) + S * (g * .0085 * (1 - .3 * t))[:, None] - Nl[j] * rs.uniform(0, .004); P = P + (tgt - P) * cl[:, None]; P = np.stack([np.convolve(np.pad(P[:, a], 2, mode="reflect", reflect_type="odd"), np.ones(5) / 5, "valid") for a in range(3)], 1); k = rs.uniform(.78, 1.05); isl = rs.choice(["lock_b", "lock_e", "lock_a", "lock_c"])
        P = bury(settle(gather(fm, P, rs.uniform(.20, .60)) if top else P, H, .0055), V, H); roll = np.interp(t, (0, .5, 1), np.cumsum(rs.uniform(-.3, .3, 3))); sd = rs.randint(1 << 30); out.append(Lock("%s_%s%s" % (tuft, name, "abc"[f]), str(isl), P, N, k * ks, roll, tuft, sd, grey=rs.uniform(.3, .8) if rs.rand() < .07 else 0.))
    return out

def wisps(V, H, rs):
    """thin short locks along the front and upper edge of the side hair, combed back flat over the scalp and up on to the volume: the hairline is thin, not a wall"""
    out = []; t = np.linspace(0, 1, 41)
    for sg, n in ((1, 12), (-1, 10), (0, 7), (2, 8)):          # his left, his right, forehead point of the mohawk, nape
        for i in range(n):
            u = (i + rs.uniform(.2, .8)) / n; e = np.interp(u, (0, .10, .42, 1), np.arange(4)); r = np.array([np.interp(e, np.arange(4), a) for a in ((.071, .070, .066, .050), (-.080, -.099, -.093, .030), (1.592, 1.602, 1.638, 1.657))]) + rs.uniform(-.0025, .0025, 3); r = r * (sg, 1, 1)
            if sg == 0: a = (i - 3) / 3 + rs.uniform(-.15, .15); r = np.array((a * .012, -.121 + .018 * abs(a) ** .7 + rs.uniform(-.002, .002), 1.652 + .012 * abs(a)))
            if sg == 2: a = (i - 3.5) / 3.5 + rs.uniform(-.16, .16); r = np.array((a * .052, .047 - .024 * a * a, 1.574 + rs.uniform(-.005, .003)))
            p, m = H.at(r); L = rs.uniform(.050, .090) if sg != 2 else rs.uniform(.050, .105); back = H.turn(unit(np.array((0, 1., .18 - .5 * (u < .15))) if sg % 2 else np.array((-r[0] * 20, 1., .6)) if sg == 0 else np.array((r[0] * 12 + rs.uniform(-.75, .75), .1, -1.)))); q = [p - m * .007]; Ns = [m]; v = None
            for k in range(int(L / STEP)):
                d, nd, _ = H.dist(p[None]); f = V.f(p[None])[0] if sg != 2 else 9.; g = V.n(p[None])[0] if f < d[0] - .003 else nd[0]; h = min(f, d[0] - .0035) - .0015; dr = V.run(p[None])[0] * (.6 if sg != 2 else 0) + back * (.9 - .6 * k * STEP / L) + H.turn((rs.uniform(-.1, .1), 0, rs.uniform(-.12, .12))); dr = dr - g * (dr @ g); v = unit(dr) if v is None else unit(.7 * v + .3 * unit(dr)); p = p + v * STEP - g * np.clip(h, -.003, .003) + g * .0022 * ss((k * STEP / L - .72) / .28); q.append(p); Ns.append(g)
            q, Ns = np.array(q), np.array(Ns); l = np.linspace(0, 1, len(q)); f_ = lambda A: np.stack([np.interp(t, l, np.convolve(np.pad(A[:, k], 2, mode="reflect", reflect_type="odd"), np.ones(5) / 5, "valid")) for k in range(3)], 1); out.append(Lock("%s_wisp%02d" % ("TLBR"[sg], i), "lock_f", settle(f_(q) + kink(t, rs, .002 if sg != 2 else .006), H, .0012, .22), unit(f_(Ns)), rs.uniform(.80, 1.08), np.interp(t, (0, .5, 1), rs.uniform(-.25, .25, 3)), "TLBR"[sg], rs.randint(1 << 30), thick=.62, thin_root=.85))
    return out

# locks put down by hand: name: (root on the rest head, way in mm in head axes (x to his left), shape, size)
HAND = dict(
    T_brow_a=((-.003, -.112, 1.655), ((-7, -10, -6), (-19, -17, -26), (-22, -16, -50)), "lock_e", .72), T_brow_b=((.006, -.113, 1.655), ((5, -13, 8), (12, -20, 26), (26, -18, 40)), "lock_f", .8), T_tip_a=((.003, -.098, 1.672), ((5, -8, 36), (0, 2, 80), (12, 26, 126)), "lock_a", .95), T_tip_b=((-.004, -.092, 1.675), ((-6, -2, 38), (-6, 10, 76), (1, 36, 112)), "lock_d", 1.0), T_tip_c=((.004, -.074, 1.682), ((6, 4, 34), (10, 18, 66), (4, 46, 92)), "lock_a", .9), T_tip_d=((-.005, -.046, 1.687), ((-7, 8, 30), (-12, 28, 56), (-6, 60, 78)), "lock_d", .95),
    T_tip_e=((.004, -.016, 1.684), ((8, 12, 26), (10, 36, 48), (18, 68, 58)), "lock_b", 1.0), T_tip_f=((-.002, -.104, 1.666), ((-7, -12, 32), (-16, -10, 66), (-10, 8, 100)), "lock_b", .9),
    L_side_a=((.072, -.090, 1.606), ((8, 6, -8), (10, 20, -26), (8, 32, -40)), "lock_f", .85), L_side_b=((.072, -.088, 1.618), ((8, 12, -2), (14, 34, -6), (24, 58, -4)), "lock_e", .8),
    R_side_a=((-.072, -.088, 1.606), ((-8, 6, -8), (-10, 18, -30), (-8, 26, -54)), "lock_f", .9), R_torn_a=((-.074, -.070, 1.622), ((-10, 6, -4), (-26, 14, -22), (-34, 18, -58)), "lock_f", 1.0), R_torn_b=((-.074, -.058, 1.632), ((-14, 6, 6), (-40, 14, 10), (-66, 20, -14)), "lock_f", .95), R_torn_c=((-.072, -.045, 1.640), ((-10, 8, 10), (-24, 22, 30), (-48, 36, 38)), "lock_b", .8),
    R_stub_a=((-.076, -.062, 1.614), ((-8, 8, 4), (-20, 16, 4), (-30, 22, -2)), "lock_e", .7), R_stub_b=((-.075, -.052, 1.624), ((-10, 4, 6), (-22, 8, 16), (-34, 14, 20)), "lock_e", .72),
    B_stray_a=((.012, .052, 1.632), ((6, 24, 24), (8, 50, 50), (22, 78, 62)), "lock_f", .95), L_stray_a=((.074, .000, 1.634), ((20, 14, 26), (44, 28, 64), (78, 40, 92)), "lock_f", .95), R_spike_a=((-.076, .000, 1.632), ((-18, 14, 24), (-44, 26, 60), (-64, 34, 102)), "lock_d", .95), L_spike_a=((.078, -.026, 1.626), ((22, 10, 22), (54, 22, 58), (76, 32, 106)), "lock_a", .95), L_limp_a=((.070, .004, 1.592), ((22, 14, -8), (36, 26, -44), (34, 30, -88)), "lock_d", .85))
def by_hand(H, rs):
    out = []; t = np.linspace(0, 1, 41)
    for n, (r, way, isl, k) in HAND.items():
        o, nn = H.at(r); q = np.vstack([o - nn * .010, o + nn * .002, o + H.turn(np.array(way, float) * .001)]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; P = CubicSpline(l / l[-1], q, bc_type="natural")(t) + kink(t, rs, .003); P = settle(P, H, .0035, .14); d, N, _ = H.dist(P); T = unit(np.gradient(P, axis=0)); N = unit(N + .02 * unit(P - o)); out.append(Lock(n, isl, P, N, k, np.interp(t, (0, .5, 1), rs.uniform(-.4, .4, 3)), n[0], rs.randint(1 << 30), thick=.85, thin_root=.7))
    return out

def kink(t, rs, a):
    """one or two soft bends out of line"""
    r = np.zeros((len(t), 3))
    for _ in range(2): c = rs.uniform(.3, .85); w = rs.uniform(.10, .20); v = unit(rs.normal(size=3)); r += np.outer(np.exp(-((t - c) / w) ** 2), v * a * rs.uniform(.4, 1.3))
    return r * ss(t / .2)[:, None]

# ------------------------------------------------------------------ cores: the melted volume's own skin, seen dark between the locks
N_CLUMPS, N_TOP, N_CREST = 47, 11, 3
FAN = dict(az=(-62, -20, 12, 45, 90), x=(.036, .044, .046, .038, 0), y=(-.080, -.058, -.028, .004, .016), z=(1.618, 1.616, 1.608, 1.596, 1.590))
def fan(H, grp, u, v):
    """origin and direction of the ray for place (u, v) of a core, both 0..1: u along the band from his left temple round the back to the right one (side) or from the forehead over the crown (top); v from the lower edge to the upper one, or from right to left"""
    if grp == "side":
        az = -62 + 304 * u; m = az > 90; a = np.where(m, 180 - az, az); c = np.stack([np.interp(a, FAN["az"], FAN["x"]) * np.where(m, -1, 1), np.interp(a, FAN["az"], FAN["y"]), np.interp(a, FAN["az"], FAN["z"])], -1); a, e = np.radians(az), np.radians(-72 + 182 * v); d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], -1)
    else: w = np.radians(-72 + 150 * u); e = np.radians(-74 + 148 * v); r = np.stack([w * 0, np.sin(w), np.cos(w)], -1); c = np.array((0, -.045, 1.608)) + r * .042 * np.array((1, 1.15, 1)); d = r * np.cos(e)[..., None] + np.array((1., 0, 0)) * np.sin(e)[..., None]
    P = body.bind(); i = body.IX["Head"]; return c @ P.A[i].T + P.t[i], unit(H.turn(d))

def biggest(t, n):
    """only the one connected skin: scraps that peep through the bald scalp are dropped"""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]]); l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1][t[:, 0]]; return t[l == np.bincount(l).argmax()]

def core(V, H, grp, level, res):
    """fine: the whole surface with strands combed along the flow. light: the same surface thinned by slim to CORE_TRIS triangles, so it keeps its big shapes and its (u, v)"""
    r_ = res * .8 if level == "hi" else .0042; par = (.52, .26) if grp == "side" else (.32, .14); fu, fv = ((1, 1.3) if grp == "side" else (1.25, 2.2)) if level == "hi" else (1, 1); c = V.skin(grp, None, int(par[0] / r_ * fu), int(par[1] / r_ * fv)); x, n, tr, u, v = c["co"], c["n"], c["tris"], c["u"], c["v"]; dh = H.dist(x)[0]; x = x - c["d"] * (.016 * ss((dh - .066) / .045) * (grp == "side"))[:, None]; dh = H.dist(x)[0]; ear = np.min([np.linalg.norm((x - (e.max(0) + e.min(0)) / 2) / ((e.max(0) - e.min(0)) / 2), axis=1) for e in H.ear], axis=0) < 1.15; tr = biggest(tr[(dh > -.0025)[tr].any(1) & ~ear[tr].any(1)], len(x))
    lic = [np.zeros(len(x)), np.zeros(len(x))]; m_ = 16
    for sg in (-1, 1):
        q = x.copy(); vel = V.along(q)
        for i in range(m_):
            g = 1 - (i / m_) ** 2; lic[1] += g * noise3(q * 120, 9)
            for j in range(4 if level == "hi" else 0): lic[0] += g * noise3((q + sg * STEP * vel * j / 4) * 330, 5)
            q = q + sg * STEP * vel; vel = V.along(q)
    lic = [gaussian_filter(z.reshape(-1, len(np.unique(v))), .9).ravel() for z in lic]; a, b = [np.clip(z / max(z.std(), 1e-9), -2.2, 2.2) for z in lic]; soft = lambda z: np.sqrt(z * z + .12); b = .75 * b - .5 * soft(b) + .4; on = ss((dh + .001) / .010); s = x - n * .0030 + n * ((b * (.0026 if grp == "side" else .0016) + (.0011 * a - .0011 * soft(a)) ) * on)[:, None]; k = .5 * b + .55 * a - .3 * soft(a)
    uv = np.stack([u * par[0], v * par[1]], 1)[tr]
    if level == "lo":
        import slim; w, uw, tw = slim.wedges(tr, uv); t2 = slim.slim(s, w, uw, tw, CORE_TRIS[grp], imp=.6 + 1.0 * ss(dh / .05)); tr = w[t2]; uv = uw[t2]
    i, inv = np.unique(tr, return_inverse=True); tr = inv.reshape(-1, 3).astype(np.int32); s, dh, k = s[i], dh[i], k[i]; far = np.clip(dh / .09, 0, 1)
    col = (np.array((.036, .0045, .003)) + (np.array((.150, .015, .008)) - (.036, .0045, .003)) * ss(far * 1.2)[:, None]) * np.clip(1 + .40 * k, .25, 1.7)[:, None]
    return dict(name="core_" + grp, bone="Head", mat="hair", co=s, tris=tr, uv=uv, isl=np.full(len(tr), "core_" + grp), col=col.astype(np.float32), along=(far * .5).astype(np.float32), tuft="C" if grp == "side" else "T")
CORE_TRIS = dict(side=610, top=165)

def hairline(rest):
    """metres inside the hair on the unsculpted rest head (side band round the back, and the strip under the mohawk)"""
    r = np.asarray(rest, float); x, y, z = np.abs(r[:, 0]), r[:, 1], r[:, 2]; top = np.interp(y, (-.105, -.09, -.05, 0, .06), (1.618, 1.632, 1.645, 1.655, 1.660)); bot = np.interp(y, (-.105, -.075, -.045, -.004, .01, .05), (1.610, 1.590, 1.584, 1.586, 1.556, 1.554)); band = np.minimum(np.minimum(top - z, z - bot), (y + .100) * .8)
    strip = np.where((z > 1.62) & (y < .06), np.interp(y, (-.130, -.122, -.105, -.08, 0, .06), (0, .003, .011, .016, .017, .022)) - x, -.02); return np.maximum(band, strip)

def sink(H, V, L, more=.0015):
    """last word on the roots: whatever part of a root ring still stands out of both cores and the scalp is pushed under"""
    S = []
    for lev in ("hi", "lo"): c = [core(V, H, g, lev, .0030) for g in ("side", "top")]; S.append([(kit.BVH(k["co"], k["tris"]), k["co"], kit.vertex_normals(k["co"], k["tris"]), k["tris"]) for k in c])
    def out(p):
        h, hn, _ = H.dist(p); best = np.full(len(p), -9.); bn = hn.copy()
        for lev in S:
            d, n = h.copy(), hn.copy()
            for b, x, nn, t in lev: f, w, _ = b.closest(p); m = unit(np.einsum("nk,nkj->nj", w, nn[t[f]])); e = ((p - np.einsum("nk,nkj->nj", w, x[t[f]])) * m).sum(1); k = e < d; d[k] = e[k]; n[k] = m[k]
            k = d > best; best[k] = d[k]; bn[k] = n[k]
        return best, bn
    for _ in range(4):
        R = np.stack([l.mesh("lo", None)["co"][:3] for l in L]); d, n = out(R.reshape(-1, 3)); d = d.reshape(-1, 3) + more; n = n.reshape(-1, 3, 3)
        for l, a, b in zip(L, d, n):
            if a.max() > 0: l.P = l.P - np.outer(1 - ss(np.linspace(0, 1, len(l.P)) / .26), b[a.argmax()] * a.max() * 1.1)
    return L

_c = {}
def shapes():
    if "s" not in _c: H = Head(); M = {k: Mass(k, H, v) for k, v in MASSES.items()}; V = Volume(H, M); _c["s"] = (H, V, sink(H, V, build_locks(H, V)))
    return _c["s"]

def build(level="hi", res=None):
    H, V, L = shapes(); res = res or .0008; return [core(V, H, g, level, res) for g in ("side", "top")] + [l.mesh(level, res) for l in L]

def join(parts):
    n = np.cumsum([0] + [len(p["co"]) for p in parts]); W = np.zeros((n[-1], len(body.NAMES)), np.float32); W[:, body.IX["Head"]] = 1; isl = np.concatenate([p["isl"] for p in parts]); names, ids = np.unique(isl, return_inverse=True)
    return dict(co=np.concatenate([p["co"] for p in parts]).astype(np.float32), tris=np.concatenate([p["tris"] + a for p, a in zip(parts, n)]).astype(np.int32), W=W, part=np.repeat(np.arange(len(parts)), np.diff(n)).astype(np.int16), names=np.array([p["name"] for p in parts]),
                uv=np.concatenate([p["uv"] for p in parts]).astype(np.float32), isl=ids.astype(np.int16), islands=names, col=np.concatenate([p["col"] for p in parts]), along=np.concatenate([p["along"] for p in parts]), tuft=np.array([p["tuft"] for p in parts]), root=np.array([p.get("root", (0, 0, 0)) for p in parts], np.float32), tip=np.array([p.get("tip", (0, 0, 0)) for p in parts], np.float32))

def save(path, parts): j = join(parts); tmp = path[:-4] + ".tmp.npz"; np.savez_compressed(tmp, **j); os.replace(tmp, path); return j

if __name__ == "__main__":
    t0 = time.time(); a = save(C + "hair.npz", build("hi", .0016 if "coarse" in sys.argv else None)); b = save(C + "hair_lo.npz", build("lo")); nl = sum(not n.startswith("core") for n in b["names"])
    print("fine %d tris, light %d tris (%d locks, core %d)" % (len(a["tris"]), len(b["tris"]), nl, (b["part"][b["tris"][:, 0]] < 2).sum()), "%.1f s" % (time.time() - t0))
    print("box", a["co"].min(0).round(3), a["co"].max(0).round(3))
