"""The Clown's collar and wrist ruffles.

python ruffle.py [ruffle] [cuffs] [--rough] [--out=name_prefix] [--keep] [--reuse]          (no names = both, about 4 minutes; --rough = coarse and quick, for finding the shape; --keep / --reuse = put the draped
layers aside / take them up again, when only the neck band, the weights or the last settling changed)
writes cache/ruffle.npz and cache/cuffs.npz in the tailor's layout (co tris uv ptri pid wid names W edge|piece|edge col) plus
  ang   direction round the neck, radians, 0 = straight ahead, + towards his left, +-pi behind       (for the 8 bone columns)
  out   share of the way from the neck band (0) to the edge (1)                                      lay   0 lower, 1 middle, 2 top layer, 3 neck band and its lining
  ang_lie, out_lie   the same two by the place where the cloth LIES instead of where it was cut from (a fold that has slipped, layers of different length): bone weights made of these keep the layers out of each other
  hem   metres to the uncut edge (the red trim lies between TRIM[0] and TRIM[1])                     lining   1 = the strip that hangs from the band inside the suit's neck edge
Edges: neck (gathered, under the band), rim, a / b (seams between the panels), tear_a / tear_b (a seam ripped open), low (lower end of the lining); the cord of a cuff has a b c d.
The collar is a real one: three circular flounces, each cut with much more circle than the neck needs, gathered into a neck band, starched in soft standing folds and then laid on the shoulders by the cloth solver,
layer on layer. The band is a drawstring round the neck itself (Ring), over the suit's neck edge and 12 to 20 mm off the skin, low across the throat. It goes partly with the neck (hug). It is built on the suit and the
head: run again when either is new. The log gives the clearances of chin, neck and hair and every edge that cuts, as he is built, as he stands and as he stands and laughs."""
import os, sys, time, glob, zlib
for k_, v_ in dict(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", OMP_WAIT_POLICY="passive").items(): os.environ.setdefault(k_, v_)
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit, body, assemble
from sculpt import ss, noise3
from body import IX, NAMES
C_ = HERE + "/cache/"; OPT = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--")); ROUGH = "rough" in OPT; PI = np.pi; THREADS = 1
if os.path.exists(HERE + "/ruffle_cloth.dll"):
    import ctypes; kit._dll.cloth_run = ctypes.CDLL(HERE + "/ruffle_cloth.dll").cloth_run; THREADS = 3          # ruffle_cloth.bat builds it: the same cloth every run, on any number of threads; without it kit.dll on one thread gives the same
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def n1(t, seed, z=0.): t = np.asarray(t, float).ravel(); return noise3(np.c_[t, np.full(len(t), seed * 1.7 + .5), np.full(len(t), z)], int(seed))
def nring(th, k, seed): th = np.asarray(th, float); s = th.ravel(); return noise3(np.c_[np.cos(s) * k, np.sin(s) * k, np.full(len(s), seed + .5)], int(seed)).reshape(th.shape)          # noise that closes round the neck
rad = np.radians
def wrap(a): return (np.asarray(a) + PI) % (2 * PI) - PI

def put(f, write):
    t = f[:-4] + ".tmp.npz"; write(t)
    for k in range(40):
        try: os.replace(t, f); return
        except PermissionError: time.sleep(.25)
    raise SystemExit("cannot write " + f)

# ------------------------------------------------------------------------------------------------ meshes
def adjacency(t, n):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A = A + A.T; b = A.copy(); b.data = (b.data == 1).astype(float); b.eliminate_zeros(); A.data[:] = 1; return A, b
def smoother(t, n): A = adjacency(t, n)[0]; return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def edges_of(t): return np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
def grid_tris(r, c):
    """triangles of a grid of r x c points, diagonals in turns; row = outwards, column = round the ring counter-clockwise seen from above -> faces look up"""
    i, j = np.meshgrid(np.arange(r - 1), np.arange(c - 1), indexing="ij"); i, j = i.ravel(), j.ravel(); q = lambda a, b: a * c + b; k = (i + j) % 2 == 0; a, b, d, e = q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)
    return np.concatenate([np.c_[a, b, d][k], np.c_[a, d, e][k], np.c_[a, b, e][~k], np.c_[b, d, e][~k]]).astype(np.int32)
def thick(x, t, depth=.025):
    """an open sheet gets an inner copy and walls, so that the distance field knows its inside"""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64); n = len(x); key = np.sort(e, 1) @ (n, 1); u, i, c = np.unique(key, return_index=True, return_counts=True); a, b = e[i[c == 1]].T; nr = kit.vertex_normals(x, t); L = smoother(t, n)
    for _ in range(12): nr = L @ nr
    return np.concatenate([x, x - nrm(nr) * depth]), np.concatenate([t, t[:, ::-1] + n, np.c_[b, a, a + n], np.c_[b, a + n, b + n]]).astype(np.int32)
def solid(co, t): return t[np.linalg.norm(np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]), axis=1) > 1e-12]
def outside(sdf, x, gap, it=60):
    x = np.array(x, float); s = x.shape; x = x.reshape(-1, 3); gap = np.broadcast_to(np.ravel(gap), len(x))
    for _ in range(it):
        d, n = sdf(x, True); m = d < gap
        if not m.any(): break
        x[m] += n[m] * np.minimum(gap[m] - d[m], .008)[:, None]
    return x.reshape(s)

class Cloth:
    """pattern pieces with their mesh and start shape, sewn where the lists say so; kept in the tailor's layout"""
    def __init__(s): s.uv, s.t, s.x, s.names, s.pid, s.B, s.rho, s.ed, s.pairs, s.extra, s.n = [], [], [], [], [], [], [], {}, [], {}, 0
    def add(s, name, uv, t, x, B, rho, ed, **extra):
        o = s.n; s.uv.append(uv); s.t.append(t + o); s.x.append(x); s.pid.append(np.full(len(uv), len(s.names))); s.names.append(name); s.B.append(np.full(len(t), B) if np.isscalar(B) else B); s.rho.append(np.full(len(t), rho)); s.ed.update({"edge|%s|%s" % (name, k): np.asarray(v) + o for k, v in ed.items()}); s.n += len(uv)
        for k, v in extra.items(): s.extra.setdefault(k, []).append(np.broadcast_to(v, len(uv)).astype(float))
        return o
    def sew(s, a, b): s.pairs.append(np.c_[s.ed["edge|" + a.replace(".", "|")], s.ed["edge|" + b.replace(".", "|")]])
    def build(s):
        s.uv, s.ptri, s.pid, X, s.B, s.rho = np.concatenate(s.uv), np.concatenate(s.t).astype(np.int32), np.concatenate(s.pid), np.concatenate(s.x), np.concatenate(s.B), np.concatenate(s.rho); s.extra = {k: np.concatenate(v) for k, v in s.extra.items()}
        n = len(s.uv); p = np.concatenate(s.pairs) if s.pairs else np.zeros((0, 2), int); from scipy.sparse.csgraph import connected_components
        _, w = connected_components(sp.csr_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), (n, n)), directed=False); _, first, inv = np.unique(w, return_index=True, return_inverse=True); s.wid = inv.reshape(-1); s.nw = len(first); s.x = s.weld(X); s._prep(); return s
    def weld(s, a): c = np.bincount(s.wid, minlength=s.nw); a = np.asarray(a, float); return np.bincount(s.wid, a, s.nw) / c if a.ndim == 1 else np.stack([np.bincount(s.wid, a[:, k], s.nw) for k in range(a.shape[1])], 1) / c[:, None]
    def _prep(s, ku=3200., ks=260.):
        s.x = kit.f64(s.x).copy(); s.v = np.zeros_like(s.x); s.T = kit.i32(s.wid[s.ptri]); a, b, c = (s.uv[s.ptri[:, k]] for k in range(3)); e = np.stack([b - a, c - a], 2); s.area = .5 * np.abs(np.linalg.det(e)); s.dm = kit.f64(np.linalg.inv(e).reshape(-1, 4)); m = len(s.T)
        s.w = 1 / np.maximum(np.bincount(s.T.ravel(), np.repeat(s.area * s.rho, 3), s.nw) / 3, 1e-7); s.K = kit.f64(np.c_[s.area, np.full(m, ku), np.full(m, ku), np.full(m, ks), np.ones(m)]); s.sv = np.ones(m); s.Q = kit.bend_quads(s.T)
        e = np.sort(np.concatenate([s.T[:, [0, 1]], s.T[:, [1, 2]], s.T[:, [2, 0]]]), 1).astype(np.int64); k = e @ (s.nw + 1, 1); o = np.argsort(k, kind="stable"); k = k[o]; b = np.tile(s.B, 3)[o]; q = np.sort(s.Q[:, :2], 1).astype(np.int64) @ (s.nw + 1, 1); i = np.searchsorted(k, q); s.kb = kit.f64(6.9 * .5 * (b[i] + b[np.minimum(i + 1, len(b) - 1)])); s.rest = np.zeros(len(s.Q)); s.gap = np.zeros(s.nw)
    def angles(s, x=None): return kit.bend_angles(s.Q, s.x if x is None else x)
    def run(s, frames, sdf, pins=None, a=None, b=None, k=None, **kw):
        kw.setdefault("threads", THREADS); t = time.time(); z = np.zeros((0, 2), np.int32); s.st = kit.cloth_run(s.x, s.v, s.w, s.T, s.dm, s.K, s.sv, s.Q, s.rest, s.kb, z, np.zeros(0), np.zeros(0), pins, a, b, k, sdf, s.gap, frames=frames, **kw); s.time = time.time() - t; return s
    def stretch(s): l = np.linalg.norm(s.x[s.T[:, 1]] - s.x[s.T[:, 0]], axis=1) / np.linalg.norm(s.uv[s.ptri[:, 1]] - s.uv[s.ptri[:, 0]], axis=1); return np.percentile(l, [1, 50, 99]).round(3)
    def report(s, tag, sdf=None): print("  %-12s %.1fs points %d speed %.3f stretch %s%s" % (tag, getattr(s, "time", 0), s.nw, s.st[0] if hasattr(s, "st") else 0, s.stretch(), "" if sdf is None else " deepest %.1f mm" % (sdf(s.x).min() * 1e3)), flush=True)
    def finer(s):
        """one step of Loop subdivision on the sewn cloth; the pattern is halved, seams, edge names and everything per point go along"""
        def split(tri, n): e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1); k = e[:, 0].astype(np.int64) * n + e[:, 1]; u, i, inv = np.unique(k, return_index=True, return_inverse=True); inv = inv.reshape(-1); m = len(tri); a, b, c = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]; return e[i], np.concatenate([np.c_[tri[:, 0], a, c], np.c_[a, tri[:, 1], b], np.c_[c, b, tri[:, 2]], np.c_[a, b, c]]).astype(np.int32)
        n, m = s.nw, len(s.uv); eu, T = split(s.T, n); eq, Q = split(s.ptri, m); half = lambda a: np.concatenate([a, (a[eq[:, 0]] + a[eq[:, 1]]) / 2]); lut = {tuple(p): m + i for i, p in enumerate(eq.tolist())}
        for k, g in list(s.ed.items()): g = np.asarray(g); z = np.empty(2 * len(g) - 1, int); z[::2] = g; z[1::2] = [lut[(min(p), max(p))] for p in zip(g[:-1].tolist(), g[1:].tolist())]; s.ed[k] = z
        X = np.concatenate([s.x, (s.x[eu[:, 0]] + s.x[eu[:, 1]]) / 2]); s.uv = half(s.uv); s.extra = {k: half(v) for k, v in s.extra.items()}; s.pid = np.concatenate([s.pid, s.pid[eq[:, 0]]]); w = np.empty(len(s.uv), np.int64); w[Q.ravel()] = T.ravel(); s.wid = w; s.ptri = Q; s.nw = len(X); s.B, s.rho = np.tile(s.B, 4), np.tile(s.rho, 4)
        A, E = adjacency(T, len(X)); nb = np.asarray(E.sum(1)).ravel(); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; E = sp.diags(1 / np.maximum(nb, 1)) @ E; k = np.where(nb > 0, np.where(np.arange(len(X)) < n, .5, 0), .75)[:, None]; Y = np.where((nb > 0)[:, None], E @ X, D @ X); s.x = X + k * (Y - X); s._prep(); return s
    def join(s, o):
        """another finished cloth joins the file"""
        s.ed.update({k: np.asarray(v) + len(s.uv) for k, v in o.ed.items()}); s.ptri = np.concatenate([s.ptri, o.ptri + len(s.uv)]).astype(np.int32); s.pid = np.concatenate([s.pid, o.pid + len(s.names)]); s.wid = np.concatenate([s.wid, o.wid + s.nw]); s.T = np.concatenate([s.T, o.T + s.nw]).astype(np.int32); s.uv = np.concatenate([s.uv, o.uv]); s.x = np.concatenate([s.x, o.x]); s.names = s.names + o.names; s.nw += o.nw; s.extra = {k: np.concatenate([v, o.extra[k]]) for k, v in s.extra.items()}; return s
    def world(s, k): """a per-pattern-point value on the welded points (an angle as a direction: at the seam 22 and 382 degrees meet)"""; return np.arctan2(s.weld(np.sin(s.extra[k])), s.weld(np.cos(s.extra[k]))) if k == "ang" else s.weld(s.extra[k])

# ------------------------------------------------------------------------------------------------ what it is worn on
def suit():
    """the suit in the bind pose: co, tris, W, points of its neck edge, points of its cuffs' lower edges. Until there is a real one: the prototype, with the weights of the skin under it"""
    f = C_ + "suit.npz"; proto = not os.path.exists(f); q = np.load(C_ + "proto_suit.npz" if proto else f); co, t = q["co"].astype(float), q["tris"]; E = [k for k in q.files if k.startswith("edge|")]
    pick = lambda ks: np.unique(np.concatenate([q["wid"][q[k]] for k in ks] or [np.zeros(0, int)])); rim = [k for k in E if k.startswith("edge|neck_") and k.endswith("|rim")]; nk = pick(rim or [k for k in E if k.endswith("|neck")]); cf = {sd: pick([k for k in E if k.startswith("edge|cuff_" + sd) and k.endswith("|bottom")]) for sd in "lr"}
    if "W" in q.files: W = q["W"].astype(float)
    else: c, tt = body.load(1); w = body.weights_for(c); i, b, _ = kit.BVH(body.bind().skin(c + np.load(C_ + "d_bulk.npz")["d"][body.fine_of(1)], w), tt).closest(co); W = np.einsum("nk,nkb->nb", b, w[tt[i]])
    print("suit:", "PROTOTYPE" if proto else "cache/suit.npz", len(co), "points, neck edge", len(nk), "cuff edges", len(cf["l"]), len(cf["r"])); return co, t, W, nk, cf

class Wearer:
    def __init__(s):
        s.B = body.bind(); co, t, W = assemble.flesh(); s.rest, s.W, s.t = co, W, t; s.x = s.B.skin(co, W); s.sx, s.st, s.sW, s.nk, s.cf = suit(); s.depth = .008 + .012 * ss((cKDTree(s.sx[s.nk]).query(s.sx)[0][:, None] - .015) / .03); s.head = co[:, 2] > 1.40
    def posed(s, P=None):
        """skin and suit in another pose"""
        return (s.x, s.sx) if P is None else (P.skin(s.rest, s.W), assemble.repose(s.sx, s.sW, s.B, P))
    def field(s, lo, hi, h=.006, rc=.006, P=None, at=None):
        """distance to skin and suit together, inside the box"""
        lo, hi = np.array(lo, float), np.array(hi, float); X, T = [], []; n = 0; bx, sx = s.posed(P) if at is None else at; sl = thick(sx, s.st, s.depth)          # thin at the neck edge, the band goes down behind it
        for x, t in ((bx, s.t), sl): m = ((x > lo - .06) & (x < hi + .06)).all(1); k = t[m[t].any(1)]; X.append(x); T.append(k + n); n += len(x)
        X = np.concatenate(X); T = np.concatenate(T); u, i = np.unique(T, return_inverse=True); X = X[u]; T = i.reshape(-1, 3).astype(np.int32); f = kit.SDF(X, solid(X, T), h=h, rc=rc, lo=lo, hi=hi); assert np.isfinite(f.d).all(); return f

    def ghost(s, share, lo, hi, P):
        """skin and suit of the pose P, carried back into the bind pose with the weights share(points) of what lies on them. Cloth that stays clear of this ghost stays clear of him in the pose P"""
        out = []
        for x0, x1 in zip(s.posed(), s.posed(P)):
            i = np.nonzero(((x0 > lo - .10) & (x0 < hi + .10)).all(1))[0]; y = x0[i].copy()
            for _ in range(5): y = assemble.repose(x1[i], share(y), P, s.B)
            z = x0.copy(); z[i] = y; out.append(z)
        return out

def hug(a):
    """how much of the band goes with the neck, by direction. Chosen from all ten clips (least room between band, skin and suit): less and the nape runs into it when he throws his head back, more and the shoulders do when he turns"""
    return np.interp(np.abs(wrap(a)), rad((0, 45, 90, 135, 180)), (.45, .50, .57, .70, .75))
def loose_after(a):
    """metres of cloth from the band to where nothing follows the neck any more: in front it ends at the suit's edge, or the neck would push the folds into the chest when he nods"""
    return np.interp(np.abs(wrap(a)), rad((0, 35, 90, 180)), (.040, .050, .120, .100))
class Ring:
    """the line of the drawstring: a closed line round the neck itself, inside and above the suit's neck edge, AIR away from the skin (as he is built and as he stands), behind and at the sides over the slope of the shoulders, in front
    low across the throat, below the edge of the suit: the folds roll over that edge. Angles: a = 0 straight ahead, + to his left. c, up = middle and axis of the suit's neck edge, R, h = distance and height of the line, more = metres of cloth from it to the suit's edge"""
    AIR = .015; FACE = .0062          # the inner face of the band stands this far inside the line
    def __init__(s, w):
        N = w.sx[w.nk]; s.c = N.mean(0); s.c[0] = 0; V = np.linalg.svd(N - N.mean(0))[2][2]; V[0] = 0; s.up = nrm(V * np.sign(V[2])); s.ex = np.array([1., 0, 0]); s.ey = nrm(np.cross(s.up, s.ex))          # ey points backwards
        a = np.linspace(-PI, PI, 361); lo = lambda f, n: np.convolve(np.r_[f[-n - 1:-1], f, f[1:n + 1]], np.hanning(2 * n + 3)[1:-1] / np.hanning(2 * n + 3)[1:-1].sum(), "valid"); s.a = a; s.h = np.interp(np.abs(a), rad((0, 22, 48, 70, 90, 130, 180)), (-.028, -.026, -.016, -.001, .008, .012, .012)); s.h = lo(s.h, 20); box = lambda x: x[np.linalg.norm(x - s.c, axis=1) < .20]
        def share(y): k = hug(s.polar(y - s.c)[0]); W = np.zeros((len(y), len(NAMES))); W[:, NK] = k; W[:, S2] = 1 - k; return W
        neck = np.zeros(361)
        for x in (box(w.x), box(w.ghost(share, s.c - .2, s.c + .2, body.stand())[0])):
            q = x - s.c; an, r = s.polar(q); h = q @ s.up - np.interp(an, a, s.h); m = (h > -.004) & (h < .010) & (r < .13)
            for i, v in enumerate(a): k = m & (np.abs(wrap(an - v)) < .07); neck[i] = max(neck[i], r[k].max() if k.any() else 0)
        an, r = s.polar(N - s.c); o = np.argsort(an); per = lambda y: np.interp(a, np.r_[an[o] - 2 * PI, an[o], an[o] + 2 * PI], np.tile(y[o], 3)); s.edge, s.eh = per(r), per((N - s.c) @ s.up); s.neck = neck; R = neck + s.AIR + s.FACE - .008 * np.exp(-(a / .5) ** 2) - .006 * np.exp(-((np.abs(a) - 1.55) / .7) ** 2); R = np.maximum(lo(R, 20), R - .002); s.R = lo(R, 12); s.more = lo(np.hypot(s.edge + .006 - s.R, s.eh - s.h), 12)
        f = lambda y: tuple(np.interp((0, PI / 2, PI), a, y) * 1e3); print("ring: centre", s.c.round(3), "tipped %.0f deg," % np.degrees(np.arccos(s.up[2])), "front, side, back mm: radius %.0f %.0f %.0f" % f(s.R), "height %.0f %.0f %.0f" % f(s.h), "neck %.0f %.0f %.0f" % f(neck), "suit's edge %.0f %.0f %.0f" % f(s.edge), "cloth to it %.0f %.0f %.0f" % f(s.more))
    def polar(s, q): return np.arctan2(q @ s.ex, -(q @ s.ey)), np.hypot(q @ s.ex, q @ s.ey)
    def dir(s, a): a = np.asarray(a); return np.sin(a)[..., None] * s.ex - np.cos(a)[..., None] * s.ey
    def rad(s, a): return np.interp(wrap(a), s.a, s.R)
    def line(s, a, up=0.): return s.c + s.dir(a) * s.rad(a)[..., None] + s.up * (np.interp(wrap(a), s.a, s.h) + up)[..., None]
    def length(s, a, width=.187): """metres of cloth from the line to the edge of a layer that shows `width` in front of the suit's edge"""; return width * reach(a) + np.interp(wrap(a), s.a, s.more) - .012 * np.sin(a) ** 2

# ------------------------------------------------------------------------------------------------ the collar
def base_surface(w, ring, sdf, width=.325, na=180, nr=24):
    """a plain ring of felt laid round the neck: where the middle of the collar would lie. -> function (a, s) -> points, s = metres of cloth from the neck"""
    e = 1e-6; a = np.linspace(-PI, PI, na + 1); s_ = np.linspace(0, width, nr); R0 = ring.R.mean(); A, S = np.meshgrid(a, s_); uv = np.stack([(R0 + S) * np.sin(A), -(R0 + S) * np.cos(A)], -1).reshape(-1, 2); p0 = outside(sdf, ring.line(a, .002), .0065 - .0030 * chin(a)); p0[-1] = p0[0]
    for _ in range(30): p0[:-1] = .5 * p0[:-1] + .25 * (np.roll(p0[:-1], 1, 0) + np.roll(p0[:-1], -1, 0))          # the band is a smooth line
    p0[-1] = p0[0]
    D = nrm(ring.dir(A) * (1, 1, .45) + np.array([0, 0, .15])); E = ring.c + ring.dir(a) * (np.interp(a, ring.a, ring.edge) + .006)[:, None] + ring.up * (np.interp(a, ring.a, ring.eh) + .012)[:, None]; m_ = np.linalg.norm(E - p0, axis=1); X = p0 + (E - p0) * np.minimum(S / m_, 1)[..., None] + D * np.maximum(S - m_, 0)[..., None]; c = Cloth(); c.add("felt", uv, grid_tris(nr, na + 1), np.concatenate([p0[None], outside(sdf, X[1:], (.004 + (.012 - .011 * chin(A) * (1 - ss(S / .10))) * ss(S / .04))[1:])]).reshape(-1, 3), 2.5e-4, .30, dict(l=np.arange(nr) * (na + 1), r=np.arange(nr) * (na + 1) + na)); c.sew("felt.l", "felt.r"); c.build(); front = lambda a, s, to: chin(a) * (1 - ss((s - .5 * to) / (.5 * to))); c.gap = kit.f64(np.maximum(c.weld((.0095 * (1 - front(A, S, .10))).ravel()), 0))          # under the chin it lies as low as it can
    pin = c.wid[np.arange(na)]; p = c.x[pin].copy(); z = np.zeros(na); kw = dict(damping=5, thickness=.0045, friction=.3, max_push=.003, max_speed=2); c.run(20, sdf, pin, p, p, z, gravity=3, **kw); c.run(90, sdf, pin, p, p, z, gravity=9.81, **kw); c.report("felt", sdf); G = c.x[c.wid].reshape(nr, na + 1, 3)
    soft = .5 * ss(np.linspace(0, 1, nr) / .35)[:, None, None]          # felt has folds of its own where it hangs free: out with them
    for _ in range(130): G[:, :-1] = (1 - soft) * G[:, :-1] + .5 * soft * (np.roll(G[:, :-1], 1, 1) + np.roll(G[:, :-1], -1, 1))
    G[1:] = outside(sdf, G[1:], (.004 + (.009 - .0085 * front(A, S, .10)) * ss(S / .05))[1:]); G[:, -1] = G[:, 0]
    for _ in range(6): G[1:, :-1] = .5 * G[1:, :-1] + .25 * (np.roll(G[1:, :-1], 1, 1) + np.roll(G[1:, :-1], -1, 1))
    G[:, -1] = G[:, 0]
    from scipy.interpolate import RectBivariateSpline as RB
    k = 12; ae = np.r_[a[-1 - k:-1] - 2 * PI, a, a[1:k + 1] + 2 * PI]; Ge = np.concatenate([G[:, -1 - k:-1], G, G[:, 1:k + 1]], 1); f = [RB(s_, ae, Ge[..., i]) for i in range(3)]
    M = np.cross(np.roll(G[:, :-1], -1, 1) - np.roll(G[:, :-1], 1, 1), np.gradient(G[:, :-1], axis=0)); M = nrm(M) * np.sign(nrm(M)[..., 2].mean())          # which way the layers are stacked: much smoother than the felt itself
    for _ in range(60): M = nrm(.4 * M + .3 * (np.roll(M, 1, 1) + np.roll(M, -1, 1))); M[1:-1] = nrm(.5 * M[1:-1] + .25 * (M[2:] + M[:-2])); M[0], M[-1] = M[1], M[-2]
    for j, u in enumerate((1., .8, .4, .15)): u = u * (1 - chin(a[:-1]))[:, None]; M[j] = nrm(u * ring.up + (1 - u) * M[j])          # at the band they lie on each other along the axis of the ring
    M = np.concatenate([M[:, -k:], M, M[:, :k + 1]], 1); m = [RB(s_, ae, M[..., i]) for i in range(3)]
    def at(a, s): a = wrap(a); s = np.clip(s, 0, width); P = np.stack([g.ev(s, a) for g in f], -1); Ta = np.stack([g.ev(s, a, dy=1) for g in f], -1); Ts = np.stack([g.ev(s, a, dx=1) for g in f], -1); N = nrm(np.stack([g.ev(s, a) for g in m], -1)); Ta = nrm(Ta - (Ta * N).sum(-1, keepdims=True) * N); return P, Ta, nrm(Ts), N
    ga = np.linspace(-PI, PI, 721)
    def girth(s): P = at(ga, np.full(721, s))[0]; return np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    return at, girth

def _table():
    """length of one soft fold  x = L (f / 2 pi - b sin 2f), y = L a sin f  for a (depth) and b (how far the flanks lean over)"""
    f = np.linspace(0, 2 * PI, 721); A = np.linspace(0, 1.2, 121); Bb = np.linspace(0, .16, 17); T = np.array([[np.hypot(np.diff(f / (2 * PI) - b * np.sin(2 * f)), np.diff(a * np.sin(f))).sum() for a in A] for b in Bb]); return A, Bb, T
TAB = _table()
def depth_for(full, b):
    """depth a / L that uses up `full` metres of cloth on every metre of ring"""
    A, Bb, T = TAB; full = np.asarray(full, float); b = np.broadcast_to(b, full.shape); o = np.empty(full.shape); k = np.clip(b / .01, 0, 15.999); i = k.astype(int); w = k - i; lo = np.stack([np.interp(full, T[j], A) for j in range(17)]); return np.take_along_axis(lo, i[None], 0)[0] * (1 - w) + np.take_along_axis(lo, i[None] + 1, 0)[0] * w

# Three flounces. n = folds round the neck, width = metres from band to edge in front, neck / edge = metres of cloth per metre of ring, lean = how far the flanks of a fold lean over (from .08 on they curl in
# figures of eight), off = height of the middle of the layer over the felt at the band and further out, B = starch, cut = where its first seam lies (degrees), tear = that seam is ripped open from the edge (metres),
# bites = pieces gone from the edge (degrees, width mm, depth mm), loose = come out of the band (degrees, metres, how far it slipped)
SD, NECK, SINK = (float(OPT.get(k, v)) for k, v in dict(sd=.66, neck=1.30, sink=6.).items())
LAYERS = [dict(name="low", n=30, width=.205, neck=NECK, edge=2.15, lean=(.03, .120), off=(.0015, .020), B=3.0e-4, seed=3, cut=21., tear=.045, bites=[(-68, 30, 22), (14, 22, 14), (92, 44, 34), (150, 26, 18)]),
          dict(name="mid", n=28, width=.187, neck=NECK, edge=1.95, lean=(.02, .090), off=(.0055, .066), B=3.2e-4, seed=11, cut=-78., bites=[(-112, 30, 24), (-50, 24, 16), (38, 40, 31), (140, 26, 18)]),
          dict(name="top", n=27, width=.168, neck=NECK, edge=1.78, lean=(.02, .055), off=(.0095, .108), B=3.6e-4, seed=23, cut=38., tear=.066, bites=[(-100, 30, 20), (-34, 34, 26), (6, 18, 11), (114, 46, 36), (-150, 24, 14)], loose=(-72., .100, .040))]
PIECES = 8; TRIM = (.0085, .0290)                                    # the red band lies between these distances from the uncut edge
DROOP = (97., 30.)                                                   # over his left shoulder the starch is gone and the folds are pulled out: middle and half width in degrees
CRUSHED = [(-26., 10., .5), (-128., 12., .6), (17., 7., .5), (158., 10., .6)]          # folds that somebody sat on: degrees, half width, how flat
def bump(a, deg, half): return np.exp(-(wrap(np.asarray(a) - rad(deg)) / rad(half)) ** 2)
def reach(a):
    """the collar is cut shorter over the shoulders, so that the arms keep room, and longer where it droops"""
    c, s2 = np.cos(a), np.sin(a) ** 2; return (1 - .33 * s2 ** 1.1 - .05 * (c < 0) * c * c) * (1 + .04 * nring(a, 2.2, 77)) + .17 * bump(a, *DROOP)
def collar_cut(a, ring, width, W0): return dict(reach=ring.length(a, width) / W0, less=.20 * np.exp(-(wrap(a) / .85) ** 2) - .12 * bump(a, *DROOP), limp=np.maximum(.58 * bump(a, *DROOP), .30 * chin(a)))

def chin(a): """1 under the chin: there the stack must be low"""; return np.exp(-(np.asarray(wrap(a)) / .82) ** 4)
class Layer:
    """one flounce: th = direction of every column, r (rows, columns) = place on the flat circle, X = where it starts. at(a, s) = the surface it lies on, girth(s) = its length round, R = radius of the ring, cut(a) = what changes round the ring"""
    def __init__(s, L, at, girth, h, R, cut, pieces=PIECES):
        s.L = L; s.pieces = pieces; sd = L["seed"]; W0 = L["width"]; A0, A1 = L["neck"] * girth(0), L["edge"] * girth(W0 * .9); R0 = W0 * .9 / (A1 / A0 - 1); tot = A0 / R0; nc = int(round(A1 / h / pieces)) * pieces; nr = int(round(W0 / h)) + 1; bites = L.get("bites", []); Re = girth(W0) / (2 * PI)
        fine = np.linspace(0, 2 * PI, 7201) + rad(L["cut"]); q = 1 + sum(1.6 * bump(fine, d, np.degrees(w_ * .5e-3 / Re)) for d, w_, _ in bites) + (1.2 * bump(fine, L["cut"], 4) if "tear" in L else 0); cum = lambda y: np.r_[0, np.cumsum(.5 * (y[1:] + y[:-1]) * np.diff(fine))]          # finer columns where the edge is torn
        k = cum(q); th = np.interp(np.linspace(0, k[-1], nc + 1), k, fine); on = lambda y: np.interp(th, fine, y); C = cut(fine); rip = bump(fine, L["cut"], 8) if "tear" in L else 0 * fine          # round a tear the cloth lies flat in one wide fold, or nobody would see it
        sl = np.exp(-(np.abs(wrap(fine - rad(L["loose"][0]))) / (L["loose"][1] * .45 / R)) ** 4) if "loose" in L else 0 * fine
        d = 1 + .55 * sl + .20 * nring(fine, 1.1, sd) + .15 * nring(fine, 2.7, sd + 1) - C["less"] - rip * .32; ph = cum(d); full = d / ph[-1] * 2 * PI; ph *= tot / ph[-1]          # where how much of the cloth is gathered
        dn = 1 + .30 * nring(fine, 2.4, sd + 5) + .24 * nring(fine, 5.5, sd + 6); dn = dn * (1 - .55 * rip) + .10 * rip; f = cum(dn); per = dn / f[-1] * L["n"]; f *= 2 * PI * L["n"] / f[-1]; f += PI / 2          # phase of the folds, folds per radian; the first seam lies on top of a fold
        s.th, s.S = np.meshgrid(th, np.linspace(0, 1, nr)); s.nr, s.nc = nr, nc; W_ = on(W0 * C["reach"]); bite = np.zeros_like(fine)
        for i, (d_, w_, dp) in enumerate(bites): x = wrap(fine - rad(d_)) / (w_ * .5e-3 / Re); bite = np.maximum(bite, dp * 1e-3 * np.clip(1.15 * (1 - np.abs(x + .25 * (i % 3 - 1) * (1 - x * x)) ** 1.5), 0, 1) * (1 + .3 * n1(x * 2.6, sd + 20 + i)))
        bite = np.maximum(on(bite) + .0016 * n1(th * 23, sd + 2) + .0009 * n1(th * 61, sd + 3), -.002); s.dist = s.S * W_ - bite * ss((s.S - .60) / .40); s.hem = W_ - s.dist; s.phi = np.repeat(on(ph)[None], nr, 0); s.r = R0 + s.dist; s.tot, s.R0 = tot, R0
        slip = 0 * th
        if "loose" in L: slip = on(sl) * L["loose"][2]
        s.slack = np.repeat((slip / max(slip.max(), 1e-9))[None], nr, 0); P, Ta, Ts, N = at(s.th, s.dist + slip * (1 - .25 * s.S)); g = np.linalg.norm(np.diff(P, axis=1), axis=2) / np.diff(s.th, axis=1); g = np.c_[g, g[:, :1]]; g = .5 * (g + np.c_[g[:, -2:-1], g[:, :-1]])          # metres of surface per radian
        s.limp = np.repeat(np.maximum(on(C["limp"]), .25 * s.slack[0])[None], nr, 0); F = np.maximum(s.r * (on(full) * tot / (2 * PI)) / g, 1.02); lean = L["lean"][0] + (L["lean"][1] - L["lean"][0]) * s.S ** 1.3; lean = np.clip(lean * (1 + .5 * nring(s.th, 3.3, sd + 9)), 0, .15); LL = g / on(per); a = depth_for(F, lean) * LL; way = (s.dist + slip * (1 - .25 * s.S)) / W0; a = np.minimum(a, L.get("tight", .0026) + .028 * way + .14 * np.maximum(way - .25, 0)); low = 1 - s.L.get("low", .70) * chin(s.th) * (1 - ss(way / .5)); a = a * low
        off = (L["off"][0] + (L["off"][1] - L["off"][0]) * ss(way / .55)) * low; s.X = P + N * (off + a * np.sin(on(f)))[..., None] - Ta * (lean * LL * np.sin(2 * on(f)))[..., None]; s.XR = s.X - N * (off - np.minimum(off, L["off"][0] + .012 * way))[..., None]          # XR = what the starch remembers: the same folds, but lying on the shoulders and not standing over them
        s.roll = np.zeros_like(s.X)
        if "tear" in L:          # both sides of the tear lose a ragged sliver of cloth, 0 at its end, and what is left hangs limp
            t = np.clip(1 - s.hem / L["tear"], 0, 1); s.torn = int((t[:, 0] <= 0).sum()) - 1; m = 12
            for side, col in ((1, np.arange(0, m)), (-1, nc - np.arange(0, m))): w_ = (.006 + .036 * t[:, 0] + .006 * n1(s.dist[:, 0] * 130, sd + side)) * ss(t[:, 0] / .3); w_ = w_[:, None] * (1 - np.arange(m) / m); s.phi[:, col] += side * w_ / s.r[:, col]; s.X[:, col] += Ta[:, col] * (side * .8 * w_)[..., None]; s.limp[:, col] = np.maximum(s.limp[:, col], .25 * ss(t[:, :1] / .5) * (1 - np.arange(m) / m)); v = s.r[:, col] * np.abs(s.phi[:, col] - s.phi[:, col[:1]]); s.roll[:, col] = N[:, col] * (.5 * np.maximum(.046 * t[:, :1] ** .8 - v, 0) ** 2 * L.get("roll", (60., 34.))[side < 0])[..., None]          # and they curl back: a dog's ear with a slanting fold
    def put(s, c, li):
        k = s.nc // s.pieces; name = s.L["name"]; tris = grid_tris(s.nr, k + 1); r = np.arange(s.nr) * (k + 1)
        for p in range(s.pieces):
            J = np.arange(p * k, (p + 1) * k + 1); m = s.phi[0, J].mean(); uv = np.stack([s.r[:, J] * np.sin(s.phi[:, J] - m), -s.r[:, J] * np.cos(s.phi[:, J] - m)], -1).reshape(-1, 2); lm = s.limp[:, J].ravel()[tris].mean(1); ed = dict(neck=np.arange(k + 1), rim=r[-1] + np.arange(k + 1), a=r, b=r + k); t = getattr(s, "torn", None)
            if t is not None and p == 0: ed.update(a=r[:t + 1], tear_a=r[t:])
            if t is not None and p == s.pieces - 1: ed.update(b=r[:t + 1] + k, tear_b=r[t:] + k)
            c.add("%s%d" % (name, p), uv, tris, s.X[:, J].reshape(-1, 3), s.L["B"] * (1 - .85 * lm), .22, ed, ang=s.th[:, J].ravel(), out=s.S[:, J].ravel(), lay=li, hem=s.hem[:, J].ravel(), limp=s.limp[:, J].ravel(), slack=s.slack[:, J].ravel(), lining=0., **{"roll" + k: s.roll[:, J, i].ravel() for i, k in enumerate("xyz")}, **{"rest" + k: s.XR[:, J, i].ravel() for i, k in enumerate("xyz")})
        for p in range(s.pieces): c.sew("%s%d.b" % (name, p), "%s%d.a" % (name, (p + 1) % s.pieces))

def held(c): i = np.unique(c.wid[np.concatenate([c.ed[k] for k in c.ed if k.endswith("|neck")])]); return i[c.world("slack")[i] < .5]          # what the band still holds
def memory(c):
    """starch: how much of its folds the cloth keeps, and how much the lips of a tear roll back"""
    roll, x = (np.stack([c.world(n + k) for k in "xyz"], -1) for n in ("roll", "rest")); a = c.angles(kit.f64(x)); e = .02; c.rest[:] = a * (.94 - .58 * c.world("limp"))[c.Q[:, :2]].mean(1) + np.clip((c.angles(kit.f64(x + e * roll)) - a) / e, -.9, .9)

def collar(w):
    t0 = time.time(); ring = Ring(w); h = .0115 if ROUGH else .0104; lo, hi = ring.c + np.array([-.40, -.38, -.34]), ring.c + np.array([.40, .34, .24]); sdf = w.field(lo, hi, .007); at, girth = base_surface(w, ring, sdf); share, near = shares(w, at, ring); gh = w.ghost(near, lo, hi, body.stand()); w.near = [(x, w.t[(np.linalg.norm(x[w.t[:, 0]] - ring.c, axis=1) < .17)]) for x in (w.x, gh[0])]; g = w.field(lo, hi, .007, at=gh); sdf.d[:] = np.minimum(sdf.d, g.d); at, girth = base_surface(w, ring, sdf); c = Cloth()          # it lies on him as he is built and as he stands
    if "reuse" in OPT: import pickle; c = pickle.load(open(C_ + "ruffle_keep.pkl", "rb")); c.join(band(c, ring, at, w)); return c, ring, near, sdf
    for li, L in enumerate(LAYERS): w0 = L["width"]; L = dict(L, width=w0 + ring.more.mean()); y = Layer(L, at, girth, h, ring.R.mean(), lambda a: collar_cut(a, ring, w0, L["width"])); y.put(c, li); print("  %s: %.0f degrees of circle, inner radius %.3f, outer edge %.2f m of cloth on %.2f, grid %d x %d" % (L["name"], np.degrees(y.tot), y.R0, y.tot * y.r[-1].mean(), girth(L["width"] * .9), y.nr, y.nc))
    c.build(); c.x = kit.f64(outside(sdf, c.x, .004)); A, O, LY = (c.world(k) for k in ("ang", "out", "lay")); memory(c); c.report("start", sdf); tangled(c); pin = held(c); p = c.x[pin].copy(); z = np.zeros(len(pin))
    kw = dict(damping=6, thickness=.004, friction=.35, self_dist=SD * h, self_friction=.15, self_every=2, max_push=.0015, max_speed=.8); c.run(12, sdf, pin, p, p, z, gravity=0., **kw); kw.update(max_speed=1.2); c.run(24, sdf, pin, p, p, z, gravity=SINK, **kw); c.report("sink", sdf); tangled(c)
    cr = np.zeros(c.nw)          # some folds are pressed down onto the felt and keep the crease
    for d_, hw, k in CRUSHED: cr = np.maximum(cr, k * bump(A, d_, hw) * ss((O - .15) / .35))
    i = np.nonzero((cr > .12) & (LY == 2))[0]; P_, _, _, N_ = at(A[i], O[i] * .18); q = c.x[i]; hgt = np.sum((q - P_) * N_, 1); goal = q - N_ * ((hgt - .022) * cr[i])[:, None]; pi, pa, pb, pk = np.r_[pin, i], np.r_[p, q], np.r_[p, goal], np.r_[z, np.full(len(i), 2.5)]
    c.run(14, sdf, pi, pa, pb, pk, gravity=9.81, plastic=14., yield_angle=.12, **kw); c.report("crush", sdf); tangled(c); kw.update(damping=4); c.run(30 if ROUGH else 50, sdf, pin, p, p, z, gravity=9.81, plastic=3., yield_angle=.25, **kw); c.report("lie", sdf); tangled(c); d = sdf(c.x); print("  WARNING: the collar is jammed, %d points, round" % (d < 0).sum(), np.degrees(np.median(A[d < 0])).round(), "degrees,", np.median(O[d < 0]).round(2), "outwards") if d.min() < 0 else None
    if not ROUGH: smooth(c, sdf, kw, h)
    untangle(c, ss((O - .08) / .05) if ROUGH else ss((c.world("out") - .08) / .05), 60, .0012, " the layers")
    import pickle; pickle.dump(c, open(C_ + "ruffle_keep.pkl", "wb")) if "keep" in OPT else None
    tangled(c); c.join(band(c, ring, at, w)); print("  collar %.1fs" % (time.time() - t0)); return c, ring, near, sdf

def smooth(c, sdf, kw, h, frames=18):
    """twice as fine, with old creases, and a moment to settle"""
    c.finer(); c.rest[:] = c.angles() + crumpled(c); pin = held(c); p = c.x[pin].copy(); kw = dict(kw, self_dist=.38 * h, self_every=1, max_speed=.7, thickness=.0035, max_push=.0008); c.run(frames, sdf, pin, p, p, np.zeros(len(pin)), gravity=9.81, **kw); c.report("fine", sdf)

def crumpled(c, amp=.0016, scale=.040):
    """old creases that no iron takes out, as extra bend of the rest shape"""
    k = c.pid[:, None] * 7.3; u = c.uv; g = noise3(np.c_[u / scale * .6, k], 5) * .9; q = np.c_[u[:, 0] / scale + g, u[:, 1] / scale + .7 * noise3(np.c_[u / scale * .7 + 9, k], 6), k]; e = amp * ((1 - np.abs(noise3(q, 1))) ** 2 + .45 * (1 - np.abs(noise3(q * 1.9 + 4, 2))) ** 2)
    B = kit.bend_quads(c.ptri); a = kit.bend_angles(B, np.c_[u, e]); key = np.sort(c.wid[B[:, :2]], 1).astype(np.int64) @ (c.nw + 1, 1); o = np.argsort(key); key, a = key[o], a[o]; f = np.sort(c.Q[:, :2], 1).astype(np.int64) @ (c.nw + 1, 1); i = np.minimum(np.searchsorted(key, f), len(key) - 1); return np.where(key[i] == f, a[i], 0)

def band(c, ring, at, w, n=480, parts=4):
    """the neck band: a tape folded over the gathered edges and stitched down through all of them, so it is flat, puckered and wavy; and its lining, which hangs down round the neck so that nobody looks into the suit"""
    a = np.linspace(-PI, PI, n + 1)[:-1]; p0 = at(a, 0 * a)[0]; T2 = at(a, 0 * a + .012)[0] - p0; ch = np.exp(-(a / 1.30) ** 4); D = nrm(ring.dir(a) * (1 - ch)[:, None] + nrm(T2) * ch[:, None])          # in front the cloth climbs out of the suit's neck: there the tape lies along it
    for _ in range(40): D = nrm(D + .5 * (np.roll(D, 1, 0) + np.roll(D, -1, 0)))
    tg = np.cross(ring.up, ring.dir(a)); D = nrm(D - tg * np.sum(D * tg, 1)[:, None]); U = np.cross(D, tg); U = U * np.sign(np.sum(U @ ring.up)); q = c.x - ring.c; ai, _ = ring.polar(q); ji = np.round((ai + PI) / (2 * PI) * n).astype(int) % n; v = c.x - p0[ji]; ro = np.sum(v * D[ji], 1); et = np.sum(v * U[ji], 1)
    tied = c.world("out") < .12
    def cl(f, k): h = np.hanning(2 * k + 3)[1:-1]; return sum(wt * np.roll(f, j) for j, wt in zip(range(-k, k + 1), h / h.sum()))
    def top(r0):
        """how high the gathers stand at the distance r0 from the seam: the tape bridges from fold to fold"""
        m = tied & (np.abs(ro - r0) < .0032) & (np.abs(et) < .07); o = np.full(n, -.01); k = np.round((ai[m] + PI) / (2 * PI) * n).astype(int) % n; np.maximum.at(o, k, et[m]); return cl(np.maximum.reduce([np.roll(o, j) for j in range(-6, 7)]), 9)
    thin = 1 - .7 * ch; inn = 1 - .45 * ch; slow = nring(a, 3.1, 41); some = ss(.5 + 1.3 * nring(a, 9., 49)); pk = ((1 - np.abs(n1(a * 22, 43))) ** 3 * 1.5 - .5) * (.55 + .45 * some) + .35 * n1(a * 55, 44); wid = .0145 - .0065 * ch + .0018 * nring(a, 6., 45) + .0006 * pk; fold = .0012 * n1(a * 17, 46); share = (1., .82, .62, .42, .22, .04); H = [top(.0145 * k) for k in share]; room = np.full(n, .05)          # room = from the seam to the neck, in front, where the tape stands between cloth and throat
    for v, t_ in w.near:
        for q in (0, .007): f, _, d = kit.BVH(v, t_).rays(p0 + D * q, U, 0, .05); room = np.where(f >= 0, np.minimum(room, d), room)
    room = cl(np.minimum.reduce([np.roll(room, j) for j in range(-6, 7)]), 6); H = [np.where(ch > .1, np.minimum(h_, np.maximum(room - .0085, .001)), h_) for h_ in H]
    for j in range(4, -1, -1): H[j] = np.clip(H[j], H[j + 1] - .006, H[j + 1] + .005)          # no steps in it
    th_ = (.0010, .0016, .0021, .0026, .0030, .0036); E = [H[j] + th_[j] * thin + .0010 * pk * (.3, 1., 1.1, .8, .5, .3)[j] for j in range(6)]; H0 = E[5]; lift = (.0040 + .0014 * slow) * thin
    prof = [(wid - .0006, E[0] - .0014)] + [(wid * k, e) for k, e in zip(share, E)] + [(-.0012 * inn + fold, H0 + .6 * lift), (-.0032 * inn + fold, H0 + .45 * lift), (-.0046 * inn + .8 * fold, H0 - .0030 + .0008 * n1(a * 31, 47)), (-.0062 * inn + .6 * fold, .45 * H0)]
    X = [p0 + D * r[:, None] + U * e[:, None] for r, e in prof]; st = X[-1]; ln = .034 - .018 * ch
    for v, t_ in w.near: f, _, d = kit.BVH(v, t_).rays(st, -ring.up * np.ones((n, 1)), 0, .05); ln = np.where(f >= 0, np.minimum(ln, np.maximum(d - .0045, .0005)), ln)          # its lining hangs down inside the suit's neck edge and ends over the skin, as he is built and as he stands
    ln = np.minimum.reduce([np.roll(ln, j) for j in range(-3, 4)]); X += [st - ring.up * (ln * k)[:, None] + D * ((.0016 * n1(a * 13, 48 + int(k * 3))) * np.sin(PI * k))[:, None] for k in (.33, .66, 1.)]
    X = np.stack(X); r = len(X); al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=2).mean(1))]; b = Cloth(); k = n // parts; t = grid_tris(r, k + 1)[:, ::-1]; R = np.linalg.norm(p0 - ring.c, axis=1).mean()
    for p in range(parts): J = np.arange(p * k, (p + 1) * k + 1); uu, vv = np.meshgrid(np.arange(k + 1) * 2 * PI / n * R, al); b.add("band%d" % p, np.stack([-uu, -vv], -1).reshape(-1, 2), t, X[:, J % n].reshape(-1, 3), 1e-4, .3, dict(rim=np.arange(k + 1), low=(r - 1) * (k + 1) + np.arange(k + 1), a=np.arange(r) * (k + 1), b=np.arange(r) * (k + 1) + k), ang=np.repeat(a[J % n][None], r, 0).ravel(), out=0., lay=3, hem=1., limp=0., slack=0., rollx=0., rolly=0., rollz=0., restx=0., resty=0., restz=0., lining=np.repeat(np.clip((np.arange(r) - (r - 5)) / 3., 0, 1), k + 1))
    for p in range(parts): b.sew("band%d.b" % p, "band%d.a" % ((p + 1) % parts))
    return b.build()

# ------------------------------------------------------------------------------------------------ how it moves with him, and the last word on clearance
NK, S2, LSH, RSH, LA, RA = (IX[k] for k in ("Neck", "Spine2", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm"))
def blur(W, t, reach_, h): L = smoother(t, len(W)); return _it(W, L, int((reach_ / h) ** 2))
def _it(W, L, n):
    for _ in range(n): W = .4 * W + .6 * (L @ W)
    return W
def shares(w, at, ring):
    """chest and shoulders from the suit the collar lies on, at most .3 of an arm; the band goes with the neck as hug() and loose_after() say. (The game gives it bones of its own, 8 columns of 2: ang and out are for them.) -> function (angle, out) -> weights, and the same for points in space"""
    g = np.linspace(-PI, PI, 121)[:-1]; r = np.linspace(0, .28, 20); GA, GR = np.meshgrid(g, r); P = at(GA, GR)[0]; f, b, _ = kit.BVH(w.sx, w.st).closest(P.reshape(-1, 3)); V = np.einsum("nk,nkb->nb", b, w.sW[w.st[f]]).reshape(20, 120, -1); keep = np.zeros(len(NAMES), bool); keep[[S2, LSH, RSH, LA, RA]] = True; V[..., S2] += V[..., ~keep].sum(-1); V[..., ~keep] = 0
    for _ in range(26): V = .5 * V + .25 * (np.roll(V, 1, 1) + np.roll(V, -1, 1)); V[1:-1] = .5 * V[1:-1] + .25 * (V[2:] + V[:-2]); V[0], V[-1] = .5 * (V[0] + V[1]), .5 * (V[-1] + V[-2])
    for i in (LA, RA): k = np.maximum(V[..., i] - .30, 0); V[..., i] -= k; V[..., S2] += k
    k = (hug(GA) * (1 - ss(GR / loose_after(GA))))[..., None]; V = V * (1 - k); V[..., NK] += k[..., 0]; tree = cKDTree(P.reshape(-1, 3)); U = V.reshape(-1, V.shape[-1])
    def share(A, O): x = np.mod(A + PI, 2 * PI) / (2 * PI) * 120; i = x.astype(int) % 120; u = (x - np.floor(x))[:, None]; y = np.clip(O * ring.length(A) / .28 * 19, 0, 18.999); j = y.astype(int); v = (y - j)[:, None]; i1 = (i + 1) % 120; return (1 - v) * ((1 - u) * V[j, i] + u * V[j, i1]) + v * ((1 - u) * V[j + 1, i] + u * V[j + 1, i1])
    def near(x): d, i = tree.query(x, k=20, workers=THREADS); q = d / d[:, -1:]; q = (1 - q) ** 4 * (4 * q + 1); return np.einsum("nk,nkb->nb", q / q.sum(1, keepdims=True), U[i])
    V3 = np.stack([np.sin(GA), np.cos(GA), GR / ring.length(GA)], -1).reshape(-1, 3)
    def place(x): d, i = tree.query(x, k=20, workers=THREADS); q = d / d[:, -1:]; q = (1 - q) ** 4 * (4 * q + 1); v = np.einsum("nk,nkb->nb", q / q.sum(1, keepdims=True), V3[i]); return np.arctan2(v[:, 0], v[:, 1]), np.clip(v[:, 2], 0, 1)
    near.place = place; return share, near
def collar_weights(w, c, near):
    """by the place where the cloth lies, not by where it was cut from: what lies on each other moves together, or the layers go through each other as soon as he bends"""
    W = near(c.x); W[W < 1e-3] = 0; return W / W.sum(1, keepdims=True)

def crossings(x, t, S):
    """how many edges of x go through the surfaces S, and which points they belong to"""
    e = edges_of(t); v = x[e[:, 1]] - x[e[:, 0]]; ln = np.linalg.norm(v, axis=1); bad = np.zeros(len(x), bool); n = []
    for a, k in S: f, _, d = kit.BVH(a, k).rays(x[e[:, 0]], v / ln[:, None], 0, ln.max()); m = (f >= 0) & (d <= ln); bad[e[m].ravel()] = True; n.append(int(m.sum()))
    return n, bad
def selfcut(x, t, e):
    """which edges e go through which triangles t of the same cloth: pairs (edge, triangle) and where the edge is cut (0..1)"""
    p, v = x[e[:, 0]], x[e[:, 1]] - x[e[:, 0]]; C = x[t].mean(1); r = np.linalg.norm(x[t] - C[:, None], axis=2).max(1); hl = .5 * np.linalg.norm(v, axis=1); q = cKDTree(p + .5 * v).sparse_distance_matrix(cKDTree(C), np.percentile(hl, 99.9) + np.percentile(r, 99.9), output_type="ndarray"); ei, ti = q["i"].astype(int), q["j"].astype(int); k = q["v"] <= hl[ei] + r[ti]; ei, ti = ei[k], ti[k]; o = np.lexsort((ti, ei)); ei, ti = ei[o], ti[o]
    k = (t[ti] != e[ei, 0][:, None]).all(1) & (t[ti] != e[ei, 1][:, None]).all(1); ei, ti = ei[k], ti[k]; A = x[t[ti, 0]]; E1, E2 = x[t[ti, 1]] - A, x[t[ti, 2]] - A; d = v[ei]; h = np.cross(d, E2); det = np.sum(E1 * h, 1); z = np.abs(det) < 1e-18; f = 1 / np.where(z, 1, det); s = p[ei] - A; u = f * np.sum(s * h, 1); g = np.cross(s, E1); w = f * np.sum(d * g, 1); l = f * np.sum(E2 * g, 1); k = ~z & (u >= 0) & (w >= 0) & (u + w <= 1) & (l >= 0) & (l <= 1); return ei[k], ti[k], l[k]
def untangle(c, free, rounds=60, step=.0006, tag=""):
    """pulls folds out of each other: every edge that goes through a triangle is moved so that the line in which the two sheets cut gets shorter (Volino and Magnenat-Thalmann 2006), and the cloth round it goes along. free: 0..1 per point, how far it may move"""
    e = edges_of(c.T); t = c.T; L = smoother(t, c.nw); free = np.asarray(free, float); live = free[e].min(1) > .02; n0 = n = -1; x0 = c.x.copy()
    ea = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1).astype(np.int64) @ (c.nw + 1, 1); o = np.argsort(ea, kind="stable"); ek = e.astype(np.int64) @ (c.nw + 1, 1); lo = np.searchsorted(ea[o], ek); hi = np.searchsorted(ea[o], ek, side="right"); F = np.stack([o[lo] % len(t), np.where(hi - lo > 1, o[np.minimum(lo + 1, len(o) - 1)] % len(t), -1)], 1); region = np.ones(c.nw, bool)
    for r in range(rounds):
        es = np.nonzero(live & region[e].any(1))[0]; ts = np.nonzero(region[t].any(1) & (free[t].max(1) > .02))[0]; i, j, l = selfcut(c.x, t[ts], e[es]) if len(es) and len(ts) else (np.zeros(0, int),) * 3; n = len(i); n0 = n if r == 0 else n0
        if not n: break
        i, j = es[i], ts[j]; X = c.x; hit = np.unique(np.concatenate([e[i].ravel(), t[j].ravel()])); region[:] = False; region[cKDTree(X[hit]).query(X, distance_upper_bound=.012, workers=THREADS)[0] < .012] = True
        N = nrm(np.cross(X[t[j, 1]] - X[t[j, 0]], X[t[j, 2]] - X[t[j, 0]])); E = nrm(X[e[i, 1]] - X[e[i, 0]]); G = np.zeros((n, 3))
        for f in F[i].T:
            k = f >= 0; T = t[f]; M = nrm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])); R = nrm(np.cross(N, M)); inn = X[T].mean(1) - .5 * (X[e[i, 0]] + X[e[i, 1]]); inn -= E * np.sum(inn * E, 1)[:, None]; R *= np.sign(np.sum(R * inn, 1))[:, None]; en = np.sum(E * N, 1); en = np.where(np.abs(en) < .15, np.where(en < 0, -.15, .15), en); G += (R - (np.sum(E * R, 1) / en)[:, None] * N) * k[:, None]
        G = G / np.sqrt(np.sum(G * G, 1) + .25)[:, None] * step * (1 - .8 * r / rounds); m = np.zeros_like(X); w = np.zeros(c.nw)
        for a, sg in ((e[i, 0], 1), (e[i, 1], 1), (t[j, 0], -1), (t[j, 1], -1), (t[j, 2], -1)): np.add.at(m, a, sg * G); np.add.at(w, a, 1)
        own = w > 0; m[own] /= w[own][:, None]; f0 = m[own].copy()
        for _ in range(6): m = .9 * (L @ m); m[own] = f0
        c.x = X + m * free[:, None]
    print("  untangle%s: %d cuts, after %d rounds %d, moved at most %.1f mm" % (tag, n0, r + 1, n, np.linalg.norm(c.x - x0, axis=1).max() * 1e3), flush=True); return n
def tangled(c):
    """edges of one layer that go through another, outside the first 15 % that the band covers"""
    l = np.round(c.world("lay")); o = c.world("out"); T = [c.T[(l[c.T] == k).all(1) & (o[c.T] > .15).all(1)] for k in range(3)]; print("  layers through each other: %s edges" % ", ".join("%s-%s %d" % (a, b, crossings(c.x, T[i], [(c.x, T[j])])[0][0]) for i, j, a, b in ((0, 1, "low", "mid"), (1, 2, "mid", "top"), (0, 2, "low", "top"))), flush=True)
def settle(w, c, W, gap=.0030, h=.006, skip=None, ring=None):
    """nothing goes through skin or suit, neither in the bind pose nor when he stands: what does is pushed out there and carried back. First with a distance field (deep places), then against the real surfaces. ring: what lies inside the suit's neck edge belongs there and is kept off the suit's inner side"""
    ST = body.stand(); L = smoother(c.T, c.nw); gap = np.full(c.nw, gap)
    if skip is not None: gap[skip] = .0006
    ed = edges_of(c.T); rimp = np.zeros(len(w.sx)); rimp[w.nk] = 1; inner = np.zeros(c.nw, bool)
    if ring is not None: an, rr = ring.polar(c.x - ring.c); inner = rr < np.interp(an, ring.a, ring.edge) - .002
    poses = (("stand", ST), ("bind", None)); S = {n: w.posed(P) for n, P in poses}; there = lambda P: c.x if P is None else assemble.repose(c.x, W, w.B, P); back = lambda y, P: kit.f64(y if P is None else assemble.repose(y, W, P, w.B)); BV = {n: [(kit.BVH(q, t), q, t, kit.vertex_normals(q, t)) for q, t in ((bx, w.t), (sx, w.st))] for n, (bx, sx) in S.items()}
    def spread(y, m):
        """moves y by m, and the cloth round it with it"""
        own = np.linalg.norm(m, axis=1, keepdims=True) > 1e-5; y = y + m
        for _ in range(3): m = np.where(own, m, .85 * (L @ m))
        i = np.nonzero(own)[0]
        if len(i): d, j = cKDTree(y[i]).query(y, k=6, distance_upper_bound=.046, workers=THREADS); ok = np.isfinite(d); near = np.where(ok[..., None], (m[i])[np.where(ok, j, 0)], 0).sum(1) / np.maximum(ok.sum(1), 1)[:, None] * (1 - ss((d[:, :1].clip(0, .046) - .018) / .028)); m = np.where(np.linalg.norm(near, axis=1, keepdims=True) > np.linalg.norm(m, axis=1, keepdims=True), near, m)
        return y + np.where(own, 0, m)
    for n, P in poses:
        x = there(P); f = w.field(x.min(0) - .05, x.max(0) + .05, h, P=P); y = x.copy()
        for _ in range(12):
            d, g = f(y, True); m = g * (np.clip(gap - d, 0, .010) * (d < gap - 2e-4) * (gap > .001))[:, None]
            if not m.any(): break
            y = spread(y, m)
        c.x = back(y, P); print("  settle %-5s moved at most %.1f mm" % (n, np.linalg.norm(y - x, axis=1).max() * 1e3), flush=True)
    for r in range(16):
        if r and not any(crossings(there(P), c.T, [(S[n][0], w.t), (S[n][1], w.st)])[1].any() for n, P in poses): break          # clean in both poses: hands off
        for n, P in poses:
            x = there(P); y = x.copy(); _, bad = crossings(x, c.T, [(S[n][0], w.t), (S[n][1], w.st)])
            for bv, q, t, nr in BV[n]:
                f, b, d = bv.closest(y); p = np.einsum("nk,nkj->nj", b, q[t[f]]); g = nrm(np.einsum("nk,nkj->nj", b, nr[t[f]])); sd = ((y - p) * g).sum(1)
                if t is w.st: k = (b * rimp[t[f]]).sum(1) > .98; g[k] = nrm((y - p)[k]); sd[k] = d[k]; k = inner & ~k & (sd < 0); g[k] *= -1; sd[k] *= -1          # past the open edge there is no inside
                near = (d < .012) & ((np.abs(sd) > .5 * d) | (d < .001)); m = np.where(near, np.clip(gap * (1 + .5 * bad) - sd, 0, .006), 0); m[m < 1e-4] = 0; y = spread(y, g * m[:, None])
            if ring is not None and bad.any():          # an edge that reaches over the open neck edge of the suit but cuts under it is lifted over it
                q, t = S[n][1], w.st; e = ed[bad[ed].all(1)]; v = y[e[:, 1]] - y[e[:, 0]]; ln = np.linalg.norm(v, axis=1); f, _, d = BV[n][1][0].rays(y[e[:, 0]], v / ln[:, None], 0, ln.max()); k = (f >= 0) & (d <= ln); e = e[k]; p = y[e[:, 0]] + v[k] * (d[k] / ln[k])[:, None]
                if len(e): u = q[w.nk][cKDTree(q[w.nk]).query(p)[1]] - p; l = np.linalg.norm(u, axis=1); k = l < .012; m = np.zeros_like(y); u = u * np.minimum(1 + .0015 / np.maximum(l, 1e-6), 8)[:, None]; [np.put_along_axis(m, np.repeat(e[k, i][:, None], 3, 1), u[k], 0) for i in (0, 1)]; y = spread(y, m)
            c.x = back(y, P)
    for n, P in poses: x = there(P); k, bad = crossings(x, c.T, [(S[n][0], w.t), (S[n][1], w.st)]); print("  %-5s edges through skin %d, through the suit %d%s" % (n, k[0], k[1], "" if not bad.any() else "  round %s" % np.median(x[bad], 0).round(3)), flush=True)

def clear(w, c, W, ring):
    """the last word: millimetres between the collar and chin, neck, hair, and edges that cut, as he is built, as he stands, and as he stands and laughs"""
    import makeup; jw = np.load(C_ + "d_head.npz")["jaw"]; hr = np.load(C_ + "hair.npz"); hx, hW, ht = hr["co"].astype(float), hr["W"].astype(float), hr["tris"]; deg = np.degrees(wrap(c.world("ang"))); dg = (c.world("lay") > 2.5) & (c.world("lining") < .01); near = np.linalg.norm(w.x - ring.c, axis=1) < .33; t = w.t[near[w.t].all(1)]; jm = jw[t].mean(1) > .3; out = {}
    for tag, P, op in (("bind", None, 0), ("stand", body.stand(), 0), ("stand jaw 14", body.stand(), 14)):
        x = c.x if P is None else assemble.repose(c.x, W, w.B, P); Q = P or w.B; hd = Q.skin(w.rest + (makeup.jaw(w.rest, op) - w.rest) * jw[:, None] if op else w.rest, w.W); sx = w.posed(P)[1]; h = hx if P is None else assemble.repose(hx, hW, w.B, P); d = {}
        for n, q, k in (("chin", hd, t[jm]), ("neck", hd, t[~jm & (w.rest[t, 2].mean(1) > 1.40)]), ("hair", h, ht)): d[n] = kit.BVH(q, solid(q, k)).closest(x)[2] * 1e3
        air = [round(float(np.median([d["neck"][dg & (np.abs(deg - u) < 1.5)].min() for u in range(v - 6, v + 7, 3)])), 1) for v in (-135, -90, -45, 0, 45, 90, 135, 174)]; n, bad = crossings(x, c.T, [(hd, t), (sx, w.st), (h, ht)]); out[tag] = dict(chin=d["chin"].min(), hair=d["hair"].min(), neck=d["neck"].min()); print("  %-12s chin free by %.1f mm, hair %.1f, neck %.1f (face of the band at -135 -90 -45 0 45 90 135 174 deg: %s); edges through skin %d, suit %d, hair %d" % (tag, d["chin"].min(), d["hair"].min(), d["neck"].min(), air, *n) + ("" if not bad.any() else "  round %s" % np.median(x[bad], 0).round(3)), flush=True)
    return out

# ------------------------------------------------------------------------------------------------ the wrist ruffles
CUFF_TRIM = (.0060, .0185)
class Wrist:
    """the line where the sleeve's gather band ends. a = 0 on the back of the hand, "up" points back to the elbow"""
    def __init__(s, w, side):
        S = dict(l="Left", r="Right")[side]; J = {k: np.asarray(w.B.heads["mixamorig:" + S + k], float) for k in ("ForeArm", "Hand", "HandMiddle1", "HandIndex1", "HandPinky1")}; s.J, s.S = J, S; s.u = nrm(J["Hand"] - J["ForeArm"]); p = w.sx[w.cf[side]]; s.c = J["ForeArm"] + s.u * ((p - J["ForeArm"]) @ s.u).mean()
        s.up = -s.u; k = nrm(np.cross(J["HandIndex1"] - J["Hand"], J["HandPinky1"] - J["Hand"])) * (1 if side == "l" else -1); s.e0 = nrm(k - (k @ s.u) * s.u); s.e1 = np.cross(s.up, s.e0); q = p - s.c; an = np.arctan2(q @ s.e1, q @ s.e0); r = np.hypot(q @ s.e1, q @ s.e0); o = np.argsort(an); a = np.linspace(-PI, PI, 181); R = np.interp(a, np.r_[an[o] - 2 * PI, an[o], an[o] + 2 * PI], np.tile(r[o], 3)); h = np.hanning(19)[1:-1]; R = np.convolve(np.r_[R[-9:-1], R, R[1:9]], h / h.sum(), "valid"); s.a, s.R = a, R; hz = np.interp(a, np.r_[an[o] - 2 * PI, an[o], an[o] + 2 * PI], np.tile((q @ s.u)[o], 3)); s.hz = np.convolve(np.r_[hz[-9:-1], hz, hz[1:9]], h / h.sum(), "valid")
    def dir(s, a): return np.cos(a)[..., None] * s.e0 + np.sin(a)[..., None] * s.e1
    def at(s, a, d):
        """a trumpet: leaves the band along the arm and opens towards the hand"""
        a = wrap(a); d = np.asarray(d, float)
        def P(a, d): op = rad(26) + rad(30) * np.clip(d / .085, 0, 1.2); mid = rad(26) + rad(15) * np.clip(d / .085, 0, 1.2); return s.c + s.dir(a) * (np.interp(wrap(a), s.a, s.R) + .0010 + d * np.sin(mid))[..., None] + s.u * (np.interp(wrap(a), s.a, s.hz) + .0025 + d * np.cos(mid))[..., None]
        p = P(a, d); Ta = nrm(P(a + 1e-3, d) - P(a - 1e-3, d)); Ts = nrm(P(a, d + 1e-4) - P(a, d)); N = nrm(np.cross(Ta, Ts)); return p, Ta, Ts, N * np.sign((N * s.dir(a)).sum(-1).mean())
    def girth(s, d): a = np.linspace(-PI, PI, 361); return np.linalg.norm(np.diff(s.at(a, np.full(361, d))[0], axis=0), axis=1).sum()

CUFFS = dict(l=dict(tight=.0038, name="cuff_l", n=12, width=.086, neck=1.35, edge=1.95, lean=(.03, .085), off=(0., 0.), B=2.0e-4, seed=31, cut=70., tear=.050, bites=[(-20, 24, 20), (150, 18, 12)], loose=(118., .088, .006)),
             r=dict(tight=.0038, name="cuff_r", n=13, width=.084, neck=1.35, edge=2.00, lean=(.03, .080), off=(0., 0.), B=2.4e-4, seed=37, cut=200., bites=[(35, 20, 15), (-75, 14, 9)]))
def cuff_cut(side):
    def f(a): k = bump(a, 118., 48.) if side == "l" else .5 * bump(a, -60., 30.); return dict(reach=1 + .05 * nring(a, 1.7, 5 + (side == "l")) - .19 * k * (side == "l"), less=.15 * k, limp=np.clip(.85 * k, 0, 1))
    return f
def cuffs(w):
    t0 = time.time(); R = []
    for li, side in enumerate("lr"):
        s = Wrist(w, side); h = .0080 if ROUGH else .0068; E = s.J["Hand"] + s.u * .06; sdf = w.field(np.minimum(s.c, E) - .15, np.maximum(s.c, E) + .15, .0045, rc=.0045); c = Cloth(); y = Layer(CUFFS[side], s.at, s.girth, h, s.R.mean(), cuff_cut(side), 4); y.put(c, li); c.build(); c.x = kit.f64(outside(sdf, c.x, .0028)); memory(c); pin = held(c); p = c.x[pin].copy(); z = np.zeros(len(pin)); c.report("cuff " + side, sdf)
        kw = dict(damping=6, thickness=.003, friction=.3, self_dist=.60 * h, self_friction=.15, max_push=.0010, max_speed=1.5); c.run(12, sdf, pin, p, p, z, gravity=0., **kw); kw.update(damping=4); c.run(50 if ROUGH else 70, sdf, pin, p, p, z, gravity=9.81, plastic=3., yield_angle=.25, **kw); c.report("hangs", sdf)
        if not ROUGH: smooth(c, sdf, dict(kw, thickness=.0025), h, 14)
        c.join(piping(s, side)); W = np.zeros((c.nw, len(NAMES))); O = c.world("out"); k = .90 * ss(O / .6); W[:, IX[s.S + "ForeArm"]] = 1 - k; W[:, IX[s.S + "Hand"]] = k; R.append((c, W, s))
    print("  cuffs %.1fs" % (time.time() - t0)); return R
def piping(s, side, n=120, m=6):
    """the cord sewn over the seam between the sleeve's band and the ruffle"""
    a = np.linspace(-PI, PI, n + 1)[:-1]; b = np.linspace(0, 2 * PI, m + 1)[:-1]; A, B_ = np.meshgrid(a, b); p, _, _, _ = s.at(A, 0 * A); wob = .0006 * n1(A * 9, 51) .reshape(A.shape); X = p + s.dir(A) * (.0022 + (.0026 + wob) * np.cos(B_))[..., None] + s.u * (-.0010 + (.0034 + wob) * np.sin(B_))[..., None]; c = Cloth(); R = s.R.mean(); uu, vv = np.meshgrid(np.arange(n + 1) * 2 * PI / n * R, np.arange(m + 1) * .0034); I = np.arange(m + 1)[:, None] % m; Jx = np.arange(n + 1)[None] % n
    t = grid_tris(m + 1, n + 1); c.add("cord_" + side, np.stack([uu, -vv], -1).reshape(-1, 2), t, X[I, Jx].reshape(-1, 3), 1e-4, .3, dict(a=np.arange(m + 1) * (n + 1), b=np.arange(m + 1) * (n + 1) + n, c=np.arange(n + 1), d=m * (n + 1) + np.arange(n + 1)), ang=A[I, Jx].ravel(), out=0., lay=3, hem=1., limp=0., slack=0., rollx=0., rolly=0., rollz=0., restx=0., resty=0., restz=0., lining=0.); c.sew("cord_%s.a" % side, "cord_%s.b" % side); c.sew("cord_%s.c" % side, "cord_%s.d" % side); return c.build()

def save(c, name, W, **kw):
    e = {k: v for k, v in c.ed.items()}; put(C_ + OPT.get("out", "") + name + ".npz", lambda f: np.savez(f, co=c.x, tris=c.T, uv=c.uv, ptri=c.ptri, pid=c.pid, wid=c.wid, names=np.array(c.names), rest=np.zeros(0), quads=np.zeros((0, 4), np.int32), W=W.astype(np.float32), **e, **kw)); print("saved", name, len(c.x), "points", len(c.T), "triangles")
CREAM, RED = np.array((.48, .40, .28)), np.array((.20, .024, .014))
def tint(c, trim=TRIM):
    d = c.world("hem"); l = c.world("lay"); return np.where(((d > trim[0]) & (d < trim[1]))[:, None], RED, CREAM * np.where(l > 2.5, .55, 1 - .18 * (l < .5) * (trim is TRIM))[:, None]).astype(np.float32)

if __name__ == "__main__":
    what = [a for a in sys.argv[1:] if not a.startswith("--")] or ["ruffle", "cuffs"]; w = Wearer(); more = lambda c: {k: v.astype(np.float32) for k, v in dict(ang=wrap(c.world("ang")), out=c.world("out"), lay=c.world("lay"), hem=c.world("hem"), lining=c.world("lining")).items()}
    if "ruffle" in what:
        c, ring, near, sdf = collar(w); W = collar_weights(w, c, near); b = c.world("lay") > 2.5; settle(w, c, W, skip=b, ring=ring); untangle(c, ss((c.world("out") - .08) / .05) * ~b, 30, .0008, " after that"); settle(w, c, W, skip=b, ring=ring); clear(w, c, W, ring); e = edges_of(c.T); i, j, _ = selfcut(c.x, c.T, e); o = np.minimum(c.world("out")[e[i, 0]], c.world("out")[c.T[j, 0]]); print("  the cloth through itself: %d edges of %d, %d of them in the gathers under the band, %d in the open" % (len(i), len(e), (o < .15).sum(), (o >= .15).sum())); la, lo = near.place(c.x); save(c, "ruffle", W, col=tint(c), ang_lie=la.astype(np.float32), out_lie=(lo * ~b).astype(np.float32), **more(c))
        x = c.x - ring.c; e = c.world("lay") < 2.5; print("  across %.0f mm, front to back %.0f mm" % (np.ptp(c.x[e, 0]) * 1e3, np.ptp(c.x[e, 1]) * 1e3))
    if "cuffs" in what:
        (c, W, s), (c2, W2, s2) = cuffs(w)
        for k, V, y in ((c, W, s), (c2, W2, s2)): settle(w, k, V, gap=.0030, h=.0045, skip=k.world("lay") > 2.5); q = k.x[k.world("out") > .9]; print("  %s: edge ends %.0f mm before the knuckles, %.0f mm across" % (y.S, ((y.J["HandMiddle1"] - q) @ y.u).min() * 1e3, 2e3 * np.linalg.norm((q - y.c) - np.outer((q - y.c) @ y.u, y.u), axis=1).max()))
        c.join(c2); save(c, "cuffs", np.concatenate([W, W2]), col=tint(c, CUFF_TRIM), **more(c))
