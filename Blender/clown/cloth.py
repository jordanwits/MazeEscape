"""Helpers for the Clown's cloth: torn outlines, folds the cloth remembers, folds pushed out by hand, clearance, files.

Taken from the Jailor's cloth.py (ref/jailor/cloth.py) without his body, hood and layers. Everything here works on plain arrays or on tailor.Garment / tailor.Drape."""
import os, sys, time
for k_, v_ in dict(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", OMP_WAIT_POLICY="passive").items(): os.environ.setdefault(k_, v_)          # before numpy and kit.dll load: spinning threads starve when others use the machine
from cut import *
import body
from body import IX, NAMES
import scipy.sparse as sp
C_ = HERE + "/cache/"; COTTON = dict(rho=.24, ku=3200, kv=3200, ks=170, B=1.5e-4); ELASTIC = dict(rho=.35, ku=5000, kv=5000, ks=400, B=2e-4)

# ------------------------------------------------------------------------------------------------ files
def put(f, write):
    """write next to the target, then swap: other builders read these files at any moment"""
    t = f[:-4] + ".tmp.npz"; write(t)
    for k in range(40):
        try: os.replace(t, f); return
        except PermissionError: time.sleep(.25)
    import shutil
    shutil.copyfile(t, f); os.remove(t)

# ------------------------------------------------------------------------------------------------ outlines
def notch(p, spots):
    """tears bites out of a line of an anticlockwise outline: spots = [(where 0..1, width, depth, slant -1..1)]; the bottom of a bite stays 26 mm wide"""
    p = np.asarray(p, float); q = resample(p, max(40, int(arclen(p)[-1] / .004))); s = arclen(q); L = s[-1]; out = []; k = 0
    for w0, wd, dp, sl in sorted(spots):
        c = w0 * L; a, b = np.searchsorted(s, [c - wd / 2, c + wd / 2]); T = q[b] - q[a]; T /= np.linalg.norm(T); m = (q[a] + q[b]) / 2 + np.array([-T[1], T[0]]) * dp + T * sl * max(0, wd / 2 - .016); out += [q[k:a + 1], m[None] - T * .013, m[None] + T * .013]; k = b
    return np.concatenate(out + [q[k:]])

def fray(p, amp, wave_, seed): p = np.asarray(p, float); return warp(resample(p, int(arclen(p)[-1] / .004)), amp, wave_, seed)

def rip(c, w, h, seed, lean=0.):
    """a hole worn and torn open: long, crooked, with teeth, both ends 14 mm wide. w, h = half width and half height (w >= .017: a hole must stay 34 mm wide in the middle)"""
    r = np.random.default_rng(seed); n = max(4, int(round(2 * h / .024))); t = (np.arange(1, n) + r.uniform(-.25, .25, n - 1)) / n; f = lambda: w * np.clip(np.sin(np.pi * t) ** .7 * r.uniform(.75, 1.45, n - 1), .45, 1.4); m = .35 * w * r.uniform(-1, 1, n - 1); a, b = f(), f(); y = -h + 2 * h * t
    P = np.concatenate([[(-.007, -h), (.007, -h)], np.c_[m + a, y + r.uniform(-.005, .005, n - 1)], [(.007, h), (-.007, h)], np.c_[m - b, y + r.uniform(-.005, .005, n - 1)][::-1]]); P[:, 0] += lean * P[:, 1]; return P + np.asarray(c)

def rags(u0, u1, tops, ends, gaps, seed=0, fray=.007, widths=None, tip=.028, warp_=(.014, .15)):
    """a hem torn to rags, left to right. Each strip narrows to a slanting tip; tops = where the tears between them stop, gaps = how much cloth is missing in each tear"""
    r = np.random.default_rng(seed); ends = np.asarray(ends, float); n = len(ends); w = np.asarray(widths if widths is not None else r.uniform(.6, 1.5, n), float); c = u0 + (u1 - u0) * np.r_[0, np.cumsum(w)] / w.sum(); g = np.r_[0, np.broadcast_to(gaps, n - 1), 0]; P = []
    tops = np.broadcast_to(tops, n - 1)
    for i in range(n):
        a, b = c[i] + g[i] / 2, c[i + 1] - g[i + 1] / 2; wd = b - a; e = ends[i]; l, k = (tops[i - 1] if i else tops[0]) - e, (tops[i] if i < n - 1 else tops[-1]) - e; h = min(tip, wd * .5) / 2; x = np.clip(a + wd * r.choice([.25, .5, .75]) + wd * r.uniform(-.06, .06), a + h * 1.1, b - h * 1.1)
        P += [(a, e + l), (a + (x - h - a) * .34, e + l * .42)] if i else [(a, e + l)]
        P += [(x - h, e + min(l * .3, r.uniform(.006, .02))), (x + h * r.uniform(-.4, .4), e), (x + h, e + min(k * .3, r.uniform(.006, .02)))]; P += [(b + (x + h - b) * .34, e + k * .42), (b, e + k)] if i < n - 1 else [(b, e + k)]
    P = np.array(P); q = resample(P, int(arclen(P)[-1] / .003)); return warp(warp(q, *warp_, seed + 3), fray, .035, seed + 7)

def torn(name, edges, mat, sewn, holes=()):
    edges = [[n, np.array(q, float)] for n, q in edges]
    for i, (n, q) in enumerate(edges): o = edges[(i + 1) % len(edges)][1]; assert np.linalg.norm(q[-1] - o[0]) < 2e-3, "%s: gap after %s" % (name, n); q[-1] = o[0]
    p = TornPiece(name, edges, mat, holes); p.sewn = set(sewn); c = crossings(p.outline)
    if c: print("  !", name, "outline crosses itself", c)
    for q in p.holes:
        a = cKDTree(resample(np.r_[p.outline, p.outline[:1]], 4000)).query(q)[0].min()
        if a < .03 or not inside(p.outline, q).all(): print("  !", name, "hole at", q.mean(0).round(2), "only %.0f mm from the outline" % (a * 1e3))
    return p

# ------------------------------------------------------------------------------------------------ rest shapes
def add_rest(g, d, q, a):
    """adds bend angles measured on the pattern's edges q to the rest shape of the sewn cloth"""
    e = np.sort(g.wid[q[:, :2]], 1); key = e[:, 0].astype(np.int64) * (g.nw + 1) + e[:, 1]; o = np.argsort(key, kind="stable"); key, a = key[o], a[o]; f = np.sort(d.B[:, :2], 1); fk = f[:, 0].astype(np.int64) * (g.nw + 1) + f[:, 1]; i = np.minimum(np.searchsorted(key, fk), len(key) - 1); m = key[i] == fk; d.rest[m] += a[i[m]]

def lips(g, d, amp=.007, width=.016, seed=0, skip=()):
    """torn edges do not lie flat: they roll up or under, a few millimetres, in turns"""
    X = np.zeros((len(g.uv), 3)); X[:, :2] = g.uv
    for i, (n, p) in enumerate(g.P.items()):
        if not hasattr(p, "sewn"): continue
        e = [g.eid(n, k) for k in p.eidx if k not in p.sewn and (n, k) not in skip]
        if not e: continue
        e = np.unique(np.concatenate(e)); m = np.nonzero(g.pid == i)[0]; q, j = cKDTree(g.uv[e]).query(g.uv[m]); s_ = noise3(np.c_[g.uv[m] / .11, 0 * m + 5. * i], seed); X[m, 2] = amp * np.clip(s_ * 2.2 + .35, -1, 1) * np.clip(1 - q / width, 0, 1) ** 2
    q = kit.bend_quads(g.tri); add_rest(g, d, q, kit.bend_angles(q, X))

def wave(s, L, seed, jit=.25):
    """pleats: a sine whose wavelength wanders, -1..1"""
    z = np.zeros(len(s)); return np.sin(2 * np.pi * (s / L + jit * noise3(np.c_[s / L * .37, z + seed, z], seed)) + seed) * (1 + .35 * noise3(np.c_[s / L * .5, z + 9 + seed, z], seed + 3))

def remember(g, d, fn, k=1.0):
    """the cloth's rest shape gets the folds of fn(piece name, uv) -> height of a folded sheet (creases set by years of wear)"""
    X = np.zeros((len(g.uv), 3)); X[:, :2] = g.uv
    for i, n in enumerate(g.names): m = g.pid == i; X[m, 2] = fn(n, g.uv[m])
    q = kit.bend_quads(g.tri); add_rest(g, d, q, kit.bend_angles(q, X) * k)

# ------------------------------------------------------------------------------------------------ folds drawn by hand
def drawn(q, lines, tip=.35):
    """folds drawn on the pattern: lines = [(points, half width, height, seed)], rounded ridges that fade out at both ends"""
    F = np.zeros(len(q))
    for pts, w, h, sd in lines:
        p = spline(*pts, n=60) if len(pts) > 2 else resample(np.array(pts, float), 60); d, k = cKDTree(resample(p, 240)).query(q); t = k / 240.; wd = w * (.7 + .6 * np.sin(np.pi * np.clip(t, .05, .95))) * (1 + .3 * noise3(np.c_[q / .09, 0 * t + sd], sd)); F = np.maximum(F, h * np.exp(-(d / wd) ** 2) * ss(t / tip) * ss((1 - t) / tip))
    return F

def modelled(g, d, name, F, height, rounds=24):
    """pushes drawn folds out along the smoothed normal of the hanging cloth (height in metres at F = 1)"""
    H = np.zeros(g.nw); m = g.pid == g.names.index(name); H[g.wid[m]] = F(g.uv[m]); nr = kit.vertex_normals(d.x, d.T); L = smoother(d.T, len(d.x))
    for _ in range(rounds): nr = L @ nr
    d.x += nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9) * (height * H)[:, None]

def finer(g, d, W=None, rest=None):
    """halves the triangles; creases (rest) and weights are split along"""
    if W is None: return Drape(g, True, g.subdivide(d.x, d.rest if rest is None else rest, d.B)), None
    X = g.subdivide(np.c_[d.x, W], d.rest if rest is None else rest, d.B); return Drape(g, True, X[:, :3].copy()), X[:, 3:]

# ------------------------------------------------------------------------------------------------ surfaces
def solid(co, t):
    """triangles that have an area: a single collapsed one puts NaN into the distance field and cloth falls straight through there"""
    return t[np.linalg.norm(np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]), axis=1) > 1e-12]

def edges_of(t): return np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)

def soften_edges(x, tri, it=4):
    """torn edges come out of the mesher with little steps: evens the border lines (not their tips)"""
    from surf import adjacency
    A, E = adjacency(tri, len(x)); nb = np.asarray(E.sum(1)).ravel(); m = (nb == 2); D = sp.diags(1 / np.maximum(nb, 1)) @ E; y = x.copy()
    for _ in range(it):
        for l in (.55, -.35): d = D @ y - y; sharp = np.linalg.norm(d, axis=1) > .0045; y[m] += (l * np.where(sharp[:, None], .35, 1) * d)[m]
    return y

def lift(x, tri, solids, gap, it=30, most=.030):
    """last word on clearance, measured on the real surfaces: every point at least `gap` outside the closed shells, no edge through them. gap: one number or one for every point"""
    gap = np.broadcast_to(np.asarray(gap, float), len(x)); S = [(kit.BVH(a, t), a, t, kit.vertex_normals(a, t)) for a, t in solids]; L = smoother(tri, len(x)); x0 = x.copy(); x = x.copy()
    for k in range(it):
        m = np.zeros_like(x); lo = 9
        for bv, a, t, n in S:
            f, w, d = bv.closest(x); p = np.einsum("nk,nkj->nj", w, a[t[f]]); nr = np.einsum("nk,nkj->nj", w, n[t[f]]); nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12); i = np.einsum("ij,ij->i", x - p, nr) < 0; s = np.where(i, -d, d); lo = min(lo, (s - gap).min()); q = s < gap; m[q] += (nr * (gap * 1.02 - s)[:, None])[q]
        if lo > -3e-4: break
        n0 = np.linalg.norm(m, axis=1); e = L @ m; m = np.where((n0 > 0)[:, None], m, .7 * e); x = x + m; dx = x - x0; n_ = np.linalg.norm(dx, axis=1); x = x0 + dx * np.minimum(1, most / np.maximum(n_, 1e-9))[:, None]
    return x, float(lo)

def clearance(x, tri, solids, tag, names=None):
    """measured on the real surfaces: nearest distance to each closed shell below, and how many cloth edges go through it"""
    e = edges_of(tri); r = []; v = x[e[:, 1]] - x[e[:, 0]]; ln = np.linalg.norm(v, axis=1); bad = np.zeros(len(x), bool)
    for k, (a, t) in enumerate(solids):
        bv = kit.BVH(a, t); _, _, d = bv.closest(x); f, _, hit = bv.rays(x[e[:, 0]], v / ln[:, None], 0, ln.max()); c = (f >= 0) & (hit <= ln); bad[e[c].ravel()] = True; r.append("%s: nearest %.1f mm, %d edges through" % ((names or ["solid %d" % i for i in range(len(solids))])[k], d.min() * 1e3, c.sum()))
    print("  clearance %-6s" % tag, " | ".join(r), flush=True); return bad

def self_cuts(x, tri, seam=None):
    """edges of the cloth that pass through another of its triangles -> their middle points"""
    e = edges_of(tri); v = x[e[:, 1]] - x[e[:, 0]]; ln = np.linalg.norm(v, axis=1); u = v / ln[:, None]; bv = kit.BVH(x, tri); eps = 2e-5; f, b, hit = bv.rays(x[e[:, 0]] + u * eps, u, 0, ln.max()); c = (f >= 0) & (hit < ln - 2 * eps); T = tri[np.maximum(f, 0)]; own = (T == e[:, :1]).any(1) | (T == e[:, 1:]).any(1); c &= ~own; return (x[e[c, 0]] + x[e[c, 1]]) / 2

class Grid:
    """procedural cloth as parametric grids, kept in the tailor's file layout"""
    def __init__(s): s.co, s.t, s.uv, s.pt, s.pid, s.wid, s.names, s.ed = [], [], [], [], [], [], [], {}; s.n = s.m = 0
    def add(s, name, P, U, wrap_u=False, wrap_v=False):
        """P (r,c,3) points, U (r+wrap_u, c+wrap_v, 2) pattern coordinates in metres"""
        r, c = P.shape[:2]; R, C = U.shape[:2]; a, b = np.meshgrid(np.arange(R), np.arange(C), indexing="ij"); w = (a % r) * c + b % c; q = lambda i, j: i * C + j; i, j = np.meshgrid(np.arange(R - 1), np.arange(C - 1), indexing="ij"); i, j = i.ravel(), j.ravel()
        t = np.concatenate([np.c_[q(i, j), q(i + 1, j), q(i + 1, j + 1)], np.c_[q(i, j), q(i + 1, j + 1), q(i, j + 1)]]); s.co.append(P.reshape(-1, 3)); s.uv.append(U.reshape(-1, 2)); s.pt.append(t + s.m); s.t.append(w.ravel()[t] + s.n); s.wid.append(w.ravel() + s.n); s.pid.append(np.full(R * C, len(s.names))); s.names.append(name); s.n += r * c; s.m += R * C; return s
    def mesh(s, name, co, t, uv, pt, wid, **ed):
        """any mesh as one more piece; ed: edge name -> texture points"""
        s.co.append(co); s.uv.append(uv); s.pt.append(pt + s.m); s.t.append(t + s.n); s.wid.append(wid + s.n); s.pid.append(np.full(len(uv), len(s.names))); s.ed.update({"edge|%s|%s" % (name, k): np.asarray(v) + s.m for k, v in ed.items()}); s.names.append(name); s.n += len(co); s.m += len(uv); return s
    def arrays(s): return dict(co=np.concatenate(s.co), tris=np.concatenate(s.t).astype(np.int32), uv=np.concatenate(s.uv), ptri=np.concatenate(s.pt).astype(np.int32), pid=np.concatenate(s.pid), wid=np.concatenate(s.wid), names=np.array(s.names), rest=np.zeros(0), quads=np.zeros((0, 4), np.int32), **s.ed)

def deepen(x, tri, k, reach=.055, wide=.11, most=.030, fine=.014, room=None):
    """makes the folds that are there deeper: what stands out over the course of the cloth (averaged over `reach`) or lies behind it is pushed further the same way, k times. k: one number or one a point. The course itself, measured over `wide`, stays. room: how far each point may go inwards"""
    L = smoother(tri, len(x)); e = np.linalg.norm(x[tri[:, 0]] - x[tri[:, 1]], axis=1).mean(); n1, n2 = int(2 * (reach / e) ** 2), int(2 * (wide / e) ** 2)
    def sm(a, n):
        for _ in range(n): a = .5 * a + .5 * (L @ a)
        return a
    s = sm(x, n1); n = kit.vertex_normals(s, tri); n = sm(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), max(4, n1 // 6)); n /= np.linalg.norm(n, axis=1, keepdims=True); h = np.einsum("ij,ij->i", x - s, n); h = sm(h - sm(h, n2), int(2 * (fine / e) ** 2)); d = most * np.tanh((np.asarray(k) - 1) * h / most)
    if room is not None: r = np.maximum(room, 1e-5); d = np.where(d < 0, -r * np.tanh(-d / r), d)
    return x + n * d[:, None], h

def metric(d, lo=.85, hi=1.30):
    """the cloth takes the size it has now for its natural one: rest scale of every triangle = its present stretch along u and v"""
    t = d.x[d.T]; F = np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]], 2) @ d.dm.reshape(-1, 2, 2); s = np.linalg.norm(F, axis=1); s = np.clip(s, lo, hi); L = smoother(d.T, len(d.x)); n = len(d.x)
    for k in range(2):          # evened out a little over the neighbours
        v = np.bincount(d.T.ravel(), np.repeat(s[:, k], 3), n) / np.maximum(np.bincount(d.T.ravel(), minlength=n), 1)
        for _ in range(3): v = L @ v
        s[:, k] = v[d.T].mean(1)
    d.K[:, 4] = s[:, 0]; d.sv[:] = s[:, 1]; return s
def bent(d):
    """the folds it hangs in now become the ones it remembers"""
    d.rest[:] = kit.bend_angles(d.B, d.x)

class Doubled(Garment):
    """a garment with places where two layers of cloth lie on each other: areas = [(piece, closed outline (n,2), times stiffer)]"""
    areas = ()
    def _cloth(s):
        super()._cloth(); c = s.uv[s.tri].mean(1); p = s.pid[s.tri[:, 0]]
        for n, P, k in s.areas: s.mat["B"][(p == s.names.index(n)) & inside(np.asarray(P, float), c)] *= k

def push_apart(x, tri, A, B, gap=.004, reach=.030, rounds=12, keep=None):
    """two hanging parts of the cloth that have slipped into each other (sleeve and flank, leg and leg) come apart again. A, B: triangles whose outsides should face each other; keep: points that may not move"""
    a, b = np.unique(A), np.unique(B); L = smoother(tri, len(x)); x = x.copy(); free = np.ones(len(x)) if keep is None else 1 - np.asarray(keep, float); n0 = None
    for r in range(rounds):
        m = np.zeros_like(x); hit = 0
        for i, T in ((a, B), (b, A)):
            nT = kit.vertex_normals(x, T); f, w, d = kit.BVH(x, T).closest(x[i]); p = np.einsum("nk,nkj->nj", w, x[T[f]]); n = np.einsum("nk,nkj->nj", w, nT[T[f]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); s = np.einsum("ij,ij->i", x[i] - p, n); q = (d < reach) & (s < gap) & (free[i] > .5); hit += q.sum(); m[i[q]] += (n * (gap - s)[:, None] * .55)[q]
        n0 = hit if n0 is None else n0
        if hit == 0: break
        l = np.linalg.norm(m, axis=1) > 0; e = m.copy()
        for _ in range(3): e = L @ e; e[l] = np.maximum(np.abs(e[l]), np.abs(m[l]) * .9) * np.sign(m[l] + 1e-15)
        x = x + e * free[:, None]
    return x, int(n0), int(hit)

def crossing_points(x, tri):
    """points of all edges and triangles where the cloth passes through itself"""
    e = edges_of(tri); v = x[e[:, 1]] - x[e[:, 0]]; ln = np.linalg.norm(v, axis=1); u = v / np.maximum(ln, 1e-12)[:, None]; eps = 2e-5; f, _, hit = kit.BVH(x, tri).rays(x[e[:, 0]] + u * eps, u, 0, float(ln.max())); c = (f >= 0) & (hit < ln - 2 * eps); q = tri[np.maximum(f, 0)]; c &= ~((q == e[:, :1]).any(1) | (q == e[:, 1:]).any(1)); return np.unique(np.concatenate([e[c].ravel(), q[c].ravel()])), int(c.sum())

def untangle(x, tri, rounds=30, rings=3, k=.6, keep=None):
    """where a fold has gone through its neighbour it is opened: only those places are drawn smooth, a little more each round, until nothing crosses. -> (points, crossings before, after)"""
    L = smoother(tri, len(x)); x = np.asarray(x, float).copy(); first = None; heat = np.zeros(len(x)); free = np.ones(len(x)) if keep is None else 1 - np.asarray(keep, float)
    for r in range(rounds):
        p, n = crossing_points(x, tri); first = n if first is None else first
        if n == 0: break
        m = np.zeros(len(x)); m[p] = 1
        for _ in range(rings): m = np.maximum(m, .8 * np.minimum(1, 2.2 * (L @ m)))
        heat = np.maximum(heat * .85, m); w = (k * heat * free)[:, None]
        for _ in range(3): x = x + w * (L @ x - x)
    return x, first, n

def creases(p, seed=0, size=.055, width=.16):
    """0..1: short sharp creases of thin cotton, in patches, none elsewhere. p = points in space (runs over seams without a break)"""
    q = p + .035 * np.stack([noise3(p / .10 + 7.1 * k, seed + k) for k in range(3)], 1); n = noise3(q / size * (1, 1, .62), seed + 5); m = noise3(q / size / 1.35 * (.70, 1, 1) + 3.3, seed + 6); a, b = (np.clip(1 - np.abs(k) / width, 0, 1) ** 1.4 for k in (n, m)); f, g = ss((noise3(p / .17, seed + 8) + .02) / .30), ss((noise3(p / .14 + 5., seed + 9) - .02) / .30); return np.maximum(a * f, .8 * b * g)

def unpierce(x, tri, solids, step=.0015, it=14):
    """edges that pass through a thin rim although both their ends are outside: both ends move away from it, until none is left"""
    e = edges_of(tri); L = smoother(tri, len(x)); S = [(kit.BVH(a, t), kit.vertex_normals(a, t), t) for a, t in solids]; x = np.asarray(x, float).copy()
    for k in range(it):
        m = np.zeros_like(x); n_ = 0; v = x[e[:, 1]] - x[e[:, 0]]; l = np.linalg.norm(v, axis=1); u = v / np.maximum(l, 1e-12)[:, None]
        for bv, nr, t in S:
            f, _, h = bv.rays(x[e[:, 0]], u, 0, float(l.max())); c = (f >= 0) & (h < l); n_ += int(c.sum()); d = nr[t[f[c]]].mean(1)
            for i in (0, 1): np.add.at(m, e[c, i], d)
        if n_ == 0: break
        q = np.linalg.norm(m, axis=1); m[q > 0] /= q[q > 0][:, None]; s = m.copy()
        for _ in range(2): s = L @ s
        x = x + step * np.where((q > 0)[:, None], m, s)
    return x, n_
def edges_through(x, tri, solid):
    """how many edges of the cloth pass through a closed shell (points, triangles)"""
    e = edges_of(tri); v = x[e[:, 1]] - x[e[:, 0]]; l = np.linalg.norm(v, axis=1); f, _, h = kit.BVH(*solid).rays(x[e[:, 0]], v / np.maximum(l, 1e-12)[:, None], 0, float(l.max())); return int(((f >= 0) & (h < l)).sum())
