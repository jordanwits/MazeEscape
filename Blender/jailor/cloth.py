"""The Jailor's rags, cut from flat pattern and draped over his bind pose.

python cloth.py [loin belt robe shred hood] [--h=.014] [--rough] [--out=folder]        (no names = all, in this order: each layer lies on the ones before it)
--rough = coarse and quick; --out = write (and look for the layers below) somewhere else than in cache/.
writes cache/cloth_<name>.npz: co (bind world), tris, uv (pattern metres), ptri, pid, wid, names, rest, quads, edge|piece|edge, W (n,52)

He is dressed in the bind pose and then hunches: robe, shred and hood are walked in steps to the STAND pose with the cloth simulated all the way (wear), settle there,
and are carried back to the bind pose by their own weights. So what assemble.py shows as `stand` is exactly what gravity made there, folds behind the neck included.

Pattern axes: pieces are drawn as seen from outside; v = roughly the world height a point hangs at, u = metres of cloth."""
import os, sys, time
for k_, v_ in dict(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", OMP_WAIT_POLICY="passive").items(): os.environ.setdefault(k_, v_)          # before numpy and kit.dll load: spinning threads starve when others use the machine
from cut import *
import body, design, tailor
from body import IX, NAMES
C_ = HERE + "/cache/"; B = body.bind(); ST = body.stand(); Y0 = -.09                     # vertical axis through the trunk, front is phi = 0, his left +90 deg
OPT = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--")); ROUGH = "rough" in OPT; OUT = OPT.get("out", C_).rstrip("/") + "/"
WOOL = dict(rho=.50, ku=3500, kv=3500, ks=180, B=1.0e-4)

# ------------------------------------------------------------------------------------------------ the body to dress
from assemble import repose
def between(k):
    """the pose k of the way from bind to stand: body.bind() and body.stand() with their angles mixed"""
    from posing import rot
    m = lambda a, b: a + (b - a) * k; X_, Y_ = (1, 0, 0), (0, 1, 0); T = dict(Spine=rot(X_, m(5, 9)), Spine1=rot(X_, m(10, 17)), Spine2=rot(X_, m(11, 19)), Neck=rot(X_, m(6, 14)), Head=rot(X_, m(-20, -42))); T.update(body.both("Arm", Y_, m(-9, 12)))
    for b_, a in (("ForeArm", -18), ("UpLeg", -11), ("Leg", 20), ("Foot", -9)): T.update(body.both(b_, X_, a * k))
    return body.JPose(T, lift=body.LIFT - .035 * k)
assert np.abs(between(1).t - ST.t).max() < 1e-9 and np.abs(between(0).A - B.A).max() < 1e-9, "body.bind() or body.stand() has changed: change between() too"

def padding(co, W):
    """how far leg wraps and forearm straps stand off the skin (metres, by place in the bind pose): to the cloth they are part of the limb"""
    x = B.skin(co, W); r = np.zeros(len(x)); h = lambda n: np.asarray(B.heads["mixamorig:" + n], float); g = lambda n: W[:, [i for i, k in enumerate(NAMES) if k.startswith(n)]].sum(1)
    for sd in ("Left", "Right"):
        for a, b, u0, u1, th in (("Leg", "Foot", design.WRAPS[1] - .03, design.WRAPS[2] + .05, .022), ("ForeArm", "Hand", design.STRAPS[1] - .03, 1.0, .017)):
            p, q = h(sd + a), h(sd + b); u = (x - p) @ (q - p) / ((q - p) @ (q - p)); r = np.maximum(r, th * ss((u - u0) / .05) * ss((u1 - u) / .05) * (g(sd + a) + g(sd + b) > .6))
    return r

class Body:
    def __init__(s, P=B):
        co, s.t, s.W = flesh(2); s.P = P; s.x = P.skin(co, s.W); c1, s.t1, W1 = flesh(1); s.x1 = P.skin(c1, W1)
        s.x += kit.vertex_normals(s.x, s.t) * padding(co, s.W)[:, None]; s.x1 += kit.vertex_normals(s.x1, s.t1) * padding(c1, W1)[:, None]; s.t1n = s.t1[(W1[:, IX["Head"]][s.t1] < .5).all(1)]; a = [i for i, n in enumerate(NAMES) if n.endswith("Arm") or "ForeArm" in n or "Hand" in n]; s.arm = s.W[:, a].sum(1); s.head = s.W[:, IX["Head"]]
        s.torso = s.t[((s.arm[s.t] < .5) & (s.head[s.t] < .5)).all(1)]; s.nohead = s.t[(s.head[s.t] < .5).all(1)]; s.bv = kit.BVH(s.x, s.t); s.bt = kit.BVH(s.x, s.torso); s.bn = kit.BVH(s.x, s.nohead); s.lay = (); s.f = None
    def __getattr__(s, k):
        """the outline of the trunk is only measured when somebody asks for it"""
        if k in ("R", "H", "PH", "Z", "arc"): s._env(s.lay); return s.__dict__[k]
        raise AttributeError(k)
    def _env(s, lay=()):
        """radius of the trunk's convex outline (with the layers already on it) by angle and height: what hanging cloth touches"""
        X, T, n = [s.x], [s.torso], len(s.x)
        for x, t in lay: X.append(x); T.append(t + n); n += len(x)
        bt = kit.BVH(np.concatenate(X), np.concatenate(T)); s.f = None
        s.PH = np.radians(np.arange(-180, 181, 3.)); s.Z = np.arange(.30, 2.46, .02); D = np.c_[np.sin(s.PH), -np.cos(s.PH), 0 * s.PH]; R = np.zeros((len(s.Z), len(s.PH)))
        for i, z in enumerate(s.Z):
            f, _, d = bt.rays(np.array([0, Y0, z]) + D * 1.2, -D, 0, 1.2); r = np.where(f >= 0, 1.2 - d, 0); p = D[:, :2] * r[:, None]; p = np.concatenate([p[r > 0]] + [np.asarray(x, float)[np.abs(x[:, 2] - z) < .013][:, :2] - (0, Y0) for x, t in lay])
            from scipy.spatial import ConvexHull
            h = ConvexHull(p); n, o = h.equations[:, :2], -h.equations[:, 2]; k = D[:, :2] @ n.T; R[i] = np.where(k > 1e-6, o / np.maximum(k, 1e-6), 1e9).min(1)
        s.R = R; s.H = R.copy(); top = np.searchsorted(s.Z, 2.27)
        for i in range(top - 1, -1, -1): s.H[i] = np.maximum(s.H[i], s.H[i + 1])
        ref = np.searchsorted(s.Z, 2.05); q = D[:, :2] * s.H[ref][:, None]; a = arclen(q); s.arc = a - a[len(a) // 2]            # metres round the chest from the front centre, his left +
    def radius(s, ph, z, hang=True):
        from scipy.interpolate import RegularGridInterpolator as RG
        if s.f is None: s.f = [RG((s.Z, s.PH), k, bounds_error=False, fill_value=None) for k in (s.R, s.H)]
        p = (ph + np.pi) % (2 * np.pi) - np.pi; return s.f[int(hang)](np.c_[np.clip(z, s.Z[0], s.Z[-1]), p])
    def phi(s, a): h = s.arc[-1]; return np.interp((np.asarray(a) + h) % (2 * h) - h, s.arc, s.PH)
    def front(s, xz):
        """where a ray from straight ahead meets the trunk: y at (x, z)"""
        xz = np.asarray(xz, float); f, _, d = s.bt.rays(np.c_[xz[:, 0], np.full(len(xz), -1.2), xz[:, 1]], np.tile((0, 1., 0), (len(xz), 1)), 0, 2); return np.where(f >= 0, d - 1.2, np.nan)
    def ground(s, xy):
        """highest point of the headless body over (x, y)"""
        xy = np.asarray(xy, float); f, _, d = s.bn.rays(np.c_[xy, np.full(len(xy), 3.2)], np.tile((0, 0, -1.), (len(xy), 1)), 0, 3); return np.where(f >= 0, 3.2 - d, np.nan)

BODY = None
def bod():
    global BODY
    if BODY is None: BODY = Body()
    return BODY
def pose(P):
    """from now on body, layers and head stand like this"""
    global BODY
    BODY = Body(P); return BODY

def layers(names):
    """earlier garments as extra collider: co, tris"""
    r = []
    for n in names:
        f = next((q for q in (OUT + "cloth_%s.npz" % n, C_ + "cloth_%s.npz" % n) if os.path.exists(q)), None)
        if f: d = np.load(f); x = d["co"].astype(float); r.append((x if bod().P is B else repose(x, d["W"].astype(float), B, bod().P), d["tris"]))
    return r

def solid(co, t):
    """triangles that have an area: a single collapsed one puts NaN into the distance field and cloth falls straight through there"""
    return t[np.linalg.norm(np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]), axis=1) > 1e-12]

def thick(x, t, depth=.025):
    """an open sheet has no inside, so the next layer can creep through it. Every open piece gets an inner copy `depth` closer to the body and walls along its edges, which makes it a solid slab for the collider"""
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import connected_components
    x = np.asarray(x, float); t = np.asarray(t); e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64); n = len(x); key = np.sort(e, 1) @ (n, 1); u, i, c = np.unique(key, return_index=True, return_counts=True); rim = e[i[c == 1]]
    _, lab = connected_components(csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False); op = np.zeros(lab.max() + 1, bool); op[lab[rim[:, 0]]] = True; k = t[op[lab[t[:, 0]]]]
    if not len(k): return x, t
    nr = kit.vertex_normals(x, t); L = smoother(t, n)
    for _ in range(12): nr = L @ nr
    nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9); a, b = rim.T; return np.concatenate([x, x - nr * depth]), np.concatenate([t, k[:, ::-1] + n, np.c_[b, a, a + n], np.c_[b, a + n, b + n]]).astype(np.int32)

def outside(sdf, x, gap, it=40):
    """moves places (pin targets, starts) out of the collider"""
    x = np.array(x, float)
    for _ in range(it):
        d, n = sdf(x, True); m = d < gap
        if not m.any(): break
        x[m] += n[m] * np.minimum(gap - d[m], .01)[:, None]
    return x

def above(x, lay, up):
    """raises points that start under the shoulders (or under a layer lying there) to `up` over them"""
    b = bod(); X, T, n = [b.x], [b.nohead], len(b.x)
    for q, t in lay: X.append(q); T.append(t + n); n += len(q)
    f, _, d = kit.BVH(np.concatenate(X), np.concatenate(T)).rays(np.c_[x[:, :2], np.full(len(x), 3.2)], np.tile((0, 0, -1.), (len(x), 1)), 0, 3); y = x.copy(); y[:, 2] = np.where(f >= 0, np.maximum(x[:, 2], 3.2 - d + up), x[:, 2]); return y

def head_form():
    """skull and cage as one closed shell (design.hood_form in the bind pose). Its cap ends in 192 collapsed triangles, left out here"""
    d = np.load(C_ + "hood_form.npz"); co = d["co"].astype(float); i = IX["Head"]; P = bod().P; co = co if P is B else np.linalg.solve(B.A[i], (co - B.t[i]).T).T @ P.A[i].T + P.t[i]; return co, solid(co, d["tris"])

def field(lay=(), head=False, **kw):
    b = bod(); X, T = [b.x1], [b.t1n if head else b.t1]; n = len(b.x1)
    for x, t in [thick(*l) for l in lay] + []: X.append(x); T.append(t + n); n += len(x)
    X = np.concatenate(X); s = kit.SDF(X, solid(X, np.concatenate(T)), **kw); assert np.isfinite(s.d).all(), "holes in the distance field"; return s

# ------------------------------------------------------------------------------------------------ helpers
PIT = np.array([.39, .10, 2.22])          # behind the arm pit, over the edge of the shoulder blade (bind pose, his left; mirrored on the right)
def pit(x, full=.15, fade=.09):
    """0..1: how much a spot (bind pose) lies on the back edge of the arm pits, where skin and cloth fold most"""
    return 1 - ss((np.linalg.norm(np.c_[np.abs(x[:, 0]), x[:, 1:]] - PIT, axis=1) - full) / fade)

def with_skin(x, tri, W, h, under=None, reach=.030):
    """behind the arm pits the cloth takes the weights of the skin right under it (or of the garment `under` it: co, tris, W in the bind pose) instead of an average, so that no skin comes through when the arm swings. x stands like bod()"""
    b = bod(); y = repose(x, W, b.P, B); k = pit(y)[:, None]
    if under is None: f, w, _ = b.bn.closest(x); V = np.einsum("nk,nkb->nb", w, b.W[b.nohead[f]])
    else: f, w, _ = kit.BVH(np.asarray(under[0], float), under[1]).closest(y); V = np.einsum("nk,nkb->nb", w, np.asarray(under[2], float)[under[1][f]])
    W = W * (1 - k) + V * k; L = smoother(tri, len(x)); m = pit(y, .20, .10)[:, None]
    for _ in range(int((reach / h) ** 2)): W = W + .6 * m * (L @ W - W)
    W[W < 1e-3] = 0; return W / W.sum(1, keepdims=True)

def to_hip(d, W, lay, h, most=.110, mean=.026):
    """his right arm hangs straight down here: the robe's flank, held out by the wide chest, comes in to the hip beside it (bind z 1.35 to 1.85) and keeps its folds"""
    b = bod(); x = d.x; y = repose(x, W, b.P, B); M = ss((y[:, 2] - 1.20) / .15) * ss((2.09 - y[:, 2]) / .22) * ss((-.22 - y[:, 0]) / .10) * ss((y[:, 1] + .46) / .12) * ss((.30 - y[:, 1]) / .15)
    room = np.minimum(b.bt.closest(x)[2] - .017, np.min([kit.BVH(a, t).closest(x)[2] for a, t in lay], 0) - .010); L = smoother(d.T, len(x)); s = room.copy()
    for _ in range(int((.05 / h) ** 2)): s = .4 * s + .6 * (L @ s)
    go = M * np.clip(s - mean, 0, most); k = .012; a = room - k * np.logaddexp(0, (room - go) / k); a = np.clip(np.where(M > 0, a, 0), 0, go)          # where the hip or the belt is in the way it comes to rest on them, softly
    for _ in range(int((.014 / h) ** 2)): a = np.minimum(.4 * a + .6 * (L @ a), np.maximum(room, 0))
    n = np.c_[-.10 - x[:, 0], -.03 - x[:, 1], 0 * a]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); x += n * a[:, None]; k = M > .95; print("  flank: %d points moved in, on average %.0f mm where it counts, at most %.0f mm" % ((a > .003).sum(), a[k].mean() * 1e3, a.max() * 1e3))

def put(f, write):
    """write next to the target, then swap: other builders read these files at any moment"""
    t = f[:-4] + ".tmp.npz"; write(t)
    for k in range(40):
        try: os.replace(t, f); return
        except PermissionError: time.sleep(.25)
    import shutil
    shutil.copyfile(t, f); os.remove(t)                      # someone keeps it open: Windows then allows writing into it, but not swapping it

def notch(p, spots):
    """tears bites out of a line of an anticlockwise outline: spots = [(where 0..1, width, depth, slant -1..1)]; the bottom of a bite stays 26 mm wide"""
    p = np.asarray(p, float); q = resample(p, max(40, int(arclen(p)[-1] / .004))); s = arclen(q); L = s[-1]; t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); n = np.c_[-t[:, 1], t[:, 0]]; out = []; k = 0
    for w0, wd, dp, sl in sorted(spots):
        c = w0 * L; a, b = np.searchsorted(s, [c - wd / 2, c + wd / 2]); j = np.searchsorted(s, c); T = q[b] - q[a]; T /= np.linalg.norm(T); m = (q[a] + q[b]) / 2 + np.array([-T[1], T[0]]) * dp + T * sl * max(0, wd / 2 - .016); out += [q[k:a + 1], m[None] - T * .013, m[None] + T * .013]; k = b
    return np.concatenate(out + [q[k:]])

def fray(p, amp, wave_, seed): p = np.asarray(p, float); return warp(resample(p, int(arclen(p)[-1] / .004)), amp, wave_, seed)

def rip(c, w, h, seed, lean=0.):
    """a hole worn and torn open: long, crooked, with teeth, both ends 14 mm wide. w, h = half width and half height (w >= .017: a hole must stay 34 mm wide in the middle)"""
    r = np.random.default_rng(seed); n = max(4, int(round(2 * h / .024))); t = (np.arange(1, n) + r.uniform(-.25, .25, n - 1)) / n; f = lambda: w * np.clip(np.sin(np.pi * t) ** .7 * r.uniform(.75, 1.45, n - 1), .45, 1.4); m = .35 * w * r.uniform(-1, 1, n - 1); a, b = f(), f(); y = -h + 2 * h * t
    P = np.concatenate([[(-.007, -h), (.007, -h)], np.c_[m + a, y + r.uniform(-.005, .005, n - 1)], [(.007, h), (-.007, h)], np.c_[m - b, y + r.uniform(-.005, .005, n - 1)][::-1]]); P[:, 0] += lean * P[:, 1]; return P + np.asarray(c)

def rags(u0, u1, tops, ends, gaps, seed=0, fray=.007, widths=None, tip=.028):
    """a hem torn to rags, left to right. Each strip narrows to a slanting tip; tops = where the tears between them stop, gaps = how much cloth is missing in each tear (>= .034)"""
    r = np.random.default_rng(seed); ends = np.asarray(ends, float); n = len(ends); w = np.asarray(widths if widths is not None else r.uniform(.6, 1.5, n), float); c = u0 + (u1 - u0) * np.r_[0, np.cumsum(w)] / w.sum(); g = np.r_[0, np.broadcast_to(gaps, n - 1), 0]; P = []
    tops = np.maximum(np.broadcast_to(tops, n - 1), np.maximum(ends[1:], ends[:-1]) + .08)
    for i in range(n):
        a, b = c[i] + g[i] / 2, c[i + 1] - g[i + 1] / 2; wd = b - a; e = ends[i]; l, k = (tops[i - 1] if i else e + .10) - e, (tops[i] if i < n - 1 else e + .10) - e; h = min(tip, wd * .5) / 2; x = np.clip(a + wd * r.choice([.25, .5, .75]) + wd * r.uniform(-.06, .06), a + h * 1.1, b - h * 1.1)
        P += [(a, e + l), (a + (x - h - a) * .34, e + l * .42)] if i else [(a, e + l)]
        P += [(x - h, e + min(l * .3, r.uniform(.012, .05))), (x + h * r.uniform(-.4, .4), e), (x + h, e + min(k * .3, r.uniform(.012, .06)))]; P += [(b + (x + h - b) * .34, e + k * .42), (b, e + k)] if i < n - 1 else [(b, e + k)]
        if i < n - 1: P += [(c[i + 1] + g[i + 1] * r.uniform(-.2, .2), tops[i] + .022 + .4 * g[i + 1])]          # a tear runs out in a point
    P = np.array(P); q = resample(P, int(arclen(P)[-1] / .004)); return warp(warp(q, .014, .15, seed + 3), fray, .035, seed + 7)

def lips(g, d, amp=.007, width=.016, seed=0, skip=()):
    """torn edges do not lie flat: they roll up or under, a few millimetres, in turns"""
    X = np.zeros((len(g.uv), 3)); X[:, :2] = g.uv
    for i, (n, p) in enumerate(g.P.items()):
        e = [g.eid(n, k) for k in p.eidx if k not in getattr(p, "sewn", ()) and (n, k) not in skip]
        if not e: continue
        e = np.unique(np.concatenate(e)); m = np.nonzero(g.pid == i)[0]; q, j = cKDTree(g.uv[e]).query(g.uv[m]); s_ = noise3(np.c_[g.uv[m] / .11, 0 * m + 5. * i], seed); X[m, 2] = amp * np.clip(s_ * 2.2 + .35, -1, 1) * np.clip(1 - q / width, 0, 1) ** 2
    q = kit.bend_quads(g.tri); a = kit.bend_angles(q, X); add_rest(g, d, q, a)

def add_rest(g, d, q, a):
    """adds bend angles measured on the pattern's edges q to the rest shape of the sewn cloth"""
    e = np.sort(g.wid[q[:, :2]], 1); key = e[:, 0].astype(np.int64) * (g.nw + 1) + e[:, 1]; o = np.argsort(key); key, a = key[o], a[o]; f = np.sort(d.B[:, :2], 1); fk = f[:, 0].astype(np.int64) * (g.nw + 1) + f[:, 1]; i = np.minimum(np.searchsorted(key, fk), len(key) - 1); m = key[i] == fk; d.rest[m] += a[i[m]]

def drawn(q, lines, tip=.35):
    """folds drawn by hand on the pattern: lines = [(points, half width, height, seed)], rounded ridges that fade out at both ends. 0..1"""
    F = np.zeros(len(q))
    for pts, w, h, sd in lines:
        p = spline(*pts, n=60) if len(pts) > 2 else resample(np.array(pts, float), 60); l = arclen(p); d, k = cKDTree(resample(p, 240)).query(q); t = k / 240.; wd = w * (.7 + .6 * np.sin(np.pi * np.clip(t, .05, .95))) * (1 + .3 * noise3(np.c_[q / .09, 0 * t + sd], sd)); F = np.maximum(F, h * np.exp(-(d / wd) ** 2) * ss(t / tip) * ss((1 - t) / tip))
    return F

def modelled(g, d, name, F, height, rounds=24, hold=None):
    """pushes drawn folds out along the smoothed normal of the hanging cloth (height in metres at F = 1)"""
    H = np.zeros(g.nw); m = g.pid == g.names.index(name); H[g.wid[m]] = F(g.uv[m]); nr = kit.vertex_normals(d.x, d.T); L = smoother(d.T, len(d.x))
    for _ in range(rounds): nr = L @ nr
    d.x += nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9) * (height * H)[:, None]

def slit(c, h, seed, lean=0., w=.012, bridges=1):
    """a worn slit along a pleat: h = half height; one or two narrow bridges of cloth still hold it together. -> list of holes"""
    r = np.random.default_rng(seed); k = bridges + 1; cut = np.r_[-h, np.sort(np.linspace(-h, h, k + 1)[1:-1] + r.uniform(-.25, .25, bridges) * 2 * h / k), h]; out = []
    for a, b in zip(cut[:-1], cut[1:]): a, b = a + .010 * (a > -h), b - .010 * (b < h); m = (a + b) / 2; out.append(rip((c[0] + lean * m, c[1] + m), w * r.uniform(.85, 1.15), (b - a) / 2, seed * 7 + len(out), lean))
    return out

def lerp(x, *kv):
    """piecewise linear: lerp(u, (u0, a), (u1, b), ...)"""
    k = np.array(kv, float); return np.interp(x, k[:, 0], k[:, 1])
def at(path, s): l = arclen(path); return np.stack([np.interp(s, l, path[:, k]) for k in range(path.shape[1])], -1)
def wave(s, L, seed, jit=.25):
    """pleats: a sine whose wavelength wanders, -1..1"""
    z = np.zeros(len(s)); return np.sin(2 * np.pi * (s / L + jit * noise3(np.c_[s / L * .37, z + seed, z], seed)) + seed) * (1 + .35 * noise3(np.c_[s / L * .5, z + 9 + seed, z], seed + 3))
def remember(g, d, fn, k=1.0):
    """the cloth's rest shape gets the folds of fn(piece name, uv) -> points of a folded sheet (creases set by years of wear)"""
    X = np.zeros((len(g.uv), 3))
    for i, n in enumerate(g.names): m = g.pid == i; X[m] = fn(n, g.uv[m])
    q = kit.bend_quads(g.tri); a = kit.bend_angles(q, X) * k; e = np.sort(g.wid[q[:, :2]], 1); key = e[:, 0].astype(np.int64) * (g.nw + 1) + e[:, 1]; o = np.argsort(key); key, a = key[o], a[o]; f = np.sort(d.B[:, :2], 1); fk = f[:, 0].astype(np.int64) * (g.nw + 1) + f[:, 1]; i = np.minimum(np.searchsorted(key, fk), len(key) - 1); m = key[i] == fk; d.rest[m] += a[i[m]]
def ids(g, *edges): return np.concatenate([g.wid[g.eid(*e.split("."))] for e in edges])

def skin_weights(x, tri, h, reach=.06, legs=None, head=None):
    """weights of the body under the cloth, blurred over about `reach` metres. legs = (z_top, share): how much of the thighs hanging cloth follows"""
    b = bod(); f, w, _ = b.bn.closest(x); W = np.einsum("nk,nkb->nb", w, b.W[b.nohead[f]])
    # only what lies round the shoulder goes with the arm: a flank that happens to hang against the forearm must not swing out with it
    arm = W[:, [i for i, n in enumerate(NAMES) if n.endswith("Arm") or "Hand" in n]].sum(1); m = np.nonzero(arm > 0)[0]
    if len(m): sh = np.minimum(*[np.linalg.norm(x[m] - np.asarray(b.P.heads["mixamorig:%sArm" % s_], float), axis=1) for s_ in ("Left", "Right")]); a = ss((.40 - sh) / .16)[:, None]; f, w, _ = b.bt.closest(x[m]); W[m] = a * W[m] + (1 - a) * np.einsum("nk,nkb->nb", w, b.W[b.torso[f]])
    fing = [i for i, n in enumerate(NAMES) if "Hand" in n]
    for i in fing: W[:, IX["LeftForeArm" if NAMES[i].startswith("Left") else "RightForeArm"]] += W[:, i]; W[:, i] = 0
    if legs:
        zt, sh = legs; k = ss((zt - x[:, 2]) / .30) * (1 - sh); lo = [i for i, n in enumerate(NAMES) if n.endswith(("UpLeg", "Leg", "Foot", "ToeBase"))]
        for i in lo:
            s_ = "Left" if NAMES[i].startswith("Left") else "Right"
            if not NAMES[i].endswith("UpLeg"): W[:, IX[s_ + "UpLeg"]] += W[:, i]; W[:, i] = 0
        for s_ in ("Left", "Right"): j = IX[s_ + "UpLeg"]; W[:, IX["Hips"]] += k * W[:, j]; W[:, j] *= 1 - k
    if head: k = head(np.linalg.solve(b.P.A[IX["Head"]], (x - b.P.t[IX["Head"]]).T).T)[:, None]; W = W * (1 - k); W[:, IX["Head"]] += k[:, 0]           # the hood goes with the skull: head(points in head space) -> 0..1
    L = smoother(tri, len(x))
    for _ in range(int((reach / h) ** 2)): W = .4 * W + .6 * (L @ W)
    W[W < 1e-3] = 0; return W / W.sum(1, keepdims=True)

def lift(x, tri, lay, gap, it=60, most=.030):
    """last word on clearance, measured on the real surfaces: every point at least `gap` from the body and the layers below, no edge through them.
    An open sheet has no inside, so only real crossings count as 'gone through'; those come back along the way out of the body. No point moves more than `most`, and the best state seen is what is returned. gap: one number or one for every point"""
    b = bod(); gap = np.broadcast_to(np.asarray(gap, float), len(x)); S = [(b.x, b.nohead if len(lay) and lay[-1][0].shape == head_form()[0].shape else b.t)] + list(lay); E_ = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0); L = smoother(tri, len(x)); BV = [(kit.BVH(a, t), a, t, kit.vertex_normals(a, t)) for a, t in S]
    shut = [BV[0]] + ([BV[-1]] if S[0][1] is b.nohead else []); x0 = x.copy(); x = x.copy(); best = None
    def away(x):
        D = np.full(len(x), 9.); W = np.zeros((len(x), 3)); IN = np.zeros(len(x))
        for bv, a, t, n in shut: f, w, d = bv.closest(x); p = np.einsum("nk,nkj->nj", w, a[t[f]]); nr = np.einsum("nk,nkj->nj", w, n[t[f]]); i = np.einsum("ij,ij->i", x - p, nr) < 0; k = d < D; D[k] = d[k]; o = np.where(i[:, None], p - x, x - p) / np.maximum(d, 1e-9)[:, None]; W[k] = np.where((d < .004)[:, None], nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12), o)[k]; IN = np.where(k, np.where(i, d, 0), IN)
        for _ in range(8): W = .5 * W + .5 * (L @ W)
        return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-9), IN
    v0 = None
    for k in range(it):
        if k % 5 == 0: out, deep = away(x)
        m = np.zeros((len(x), 3)); w_ = np.minimum(np.where(deep > 0, gap + deep, 0), .006) if k % 5 == 0 else np.zeros(len(x)); lo = 0; v = x[E_[:, 1]] - x[E_[:, 0]]; ln = np.linalg.norm(v, axis=1); cut = 0
        for bv, a, t, n in BV:
            f, w, d = bv.closest(x); p = np.einsum("nk,nkj->nj", w, a[t[f]]); lo = min(lo, (d - gap).min()); q = d < gap; m[q] += ((x - p) / np.maximum(d, 1e-9)[:, None] * (gap * 1.02 - d)[:, None])[q]
            f, _, hit = bv.rays(x[E_[:, 0]], v / ln[:, None], 0, ln.max()); c = np.nonzero((f >= 0) & (hit <= ln))[0]; cut += len(c); w_[E_[c].ravel()] = np.maximum(w_[E_[c].ravel()], .003)
        sc = (cut, -min(lo, -3e-4)); v0 = v0 or sc          # lo = by how much the closest point misses its gap
        if best is None or sc < best[0]: best = (sc, x.copy())
        if cut == 0 and lo > -3e-4: break
        hot = w_ > 0; w_ = np.maximum(w_, .8 * (L @ w_)); m[hot] = 0; x = x + m + out * w_[:, None]; dx = x - x0; n_ = np.linalg.norm(dx, axis=1); x = x0 + dx * np.minimum(1, most / np.maximum(n_, 1e-9))[:, None]
    return best[1], v0, best[0]

def clearance(x, tri, lay, tag, names=None):
    """measured on the real surfaces: nearest distance to each layer below, and how many cloth edges go through it (the honest test: open sheets have no inside)"""
    b = bod(); e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0); r = []; v = x[e[:, 1]] - x[e[:, 0]]; ln = np.linalg.norm(v, axis=1); bad = np.zeros(len(x), bool)
    for k, (a, t) in enumerate([(b.x, b.t)] + list(lay)):
        bv = kit.BVH(a, t); _, _, d = bv.closest(x); f, _, hit = bv.rays(x[e[:, 0]], v / ln[:, None], 0, ln.max()); c = (f >= 0) & (hit <= ln); bad[e[c].ravel()] = True; r.append("%s min %.1f mm, %.2f%% under 4, %d edges through" % ((["body"] + (list(names or []) + ["layer %d" % i if not names else "head" for i in range(len(lay))])[:len(lay)])[k], d.min() * 1e3, (d < .004).mean() * 100, c.sum()))
    print("  clearance %-6s" % tag, " | ".join(r), flush=True); return bad

def soften_edges(x, tri, it=4):
    """torn edges come out of the mesher with little steps: evens the border lines (not their tips)"""
    from surf import adjacency
    A, E = adjacency(tri, len(x)); nb = np.asarray(E.sum(1)).ravel(); m = (nb == 2); D = _sp.diags(1 / np.maximum(nb, 1)) @ E; y = x.copy()
    for _ in range(it):
        for l in (.55, -.35): d = D @ y - y; sharp = np.linalg.norm(d, axis=1) > .0045; y[m] += (l * np.where(sharp[:, None], .35, 1) * d)[m]
    return y
import scipy.sparse as _sp

def finer(g, d, W, rest=None):
    """halves the triangles; creases (rest) and weights are split along"""
    X = g.subdivide(np.c_[d.x, W], d.rest if rest is None else rest, d.B); return Drape(g, True, X[:, :3].copy()), X[:, 3:]

def wear(d, W, i, T, K, names, kw, more=None, steps=6, frames=14, rest=40, head=False, free=None, **fk):
    """he hunches from the bind pose into the stand pose with the cloth on him: d, pins and layers go with the limbs in steps, the cloth finds its folds in between. Leaves the module in the stand pose"""
    P0 = bod().P; Wi = W[i]
    for k in range(1, steps + 1):
        P1 = between(k / steps) if k < steps else ST; pose(P1); d.x = kit.f64(repose(d.x, W, P0, P1)); T = repose(T, Wi, P0, P1); P0 = P1; lay = layers(names); sdf = field(lay + (more() if more else []), head, **fk); T = T if free is None else outside(sdf, T, free); d.v[:] = 0; d.run(frames if k < steps else rest, sdf, i, T, T, K, **kw)
        if k in (1, steps): d.report("hunch %d" % k, sdf)
    return T, sdf

def blunt(d, reach=.045, keep=.014, h=.007, where=None):
    """no spikes: points that stand out further than `keep` from the cloth around them (averaged over `reach`) are drawn in. Torn edges stay as they are"""
    from surf import adjacency
    A, E = adjacency(d.T, len(d.x)); rim = np.asarray(E.sum(1)).ravel() == 2; L = smoother(d.T, len(d.x)); k = rim.astype(float); y = d.x.copy(); n = int((reach / h) ** 2 * .7)
    for _ in range(n): y = y + .6 * (L @ y - y); k = np.maximum(k, .97 * (L @ k))
    v = y - d.x; l = np.linalg.norm(v, axis=1); m = np.clip((l - keep) / np.maximum(l, 1e-9), 0, 1) * (1 - np.clip(k * 1.5, 0, 1)) * (1 if where is None else where(d.x)); print("  blunted: %d points, at most %.0f mm" % ((l * m > .003).sum(), (l * m).max() * 1e3)); d.x[:] = d.x + v * m[:, None]

def finish(d, W, name, names, gap=.0045, extra=None, most=.030, heads=()):
    """clearance in the stand pose, then the way back to the bind pose, clearance there, and the file. `heads`: closed forms that count as a layer (the skull with its cage); gap may be a function of the place in the bind pose"""
    W = np.where(W < 1e-3, 0, W); W = W / W.sum(1, keepdims=True); W = W.astype(np.float32).astype(float); T = d.T; gap = gap(repose(d.x, W, ST, B)) if callable(gap) else gap; tag = lambda p: "%s %s" % (name, p); x = soften_edges(d.x, T); best = None
    for r in range(3):
        if r: x = soften_edges(x, T, 2)          # what the lifting did to the torn edges
        pose(ST); lay = layers(names) + [h() for h in heads]; x1, a, z = lift(x, T, lay, gap, most=most); mv = np.linalg.norm(x1 - x, axis=1); print("    stand, lifted: crossings %d -> %d, %d points moved more than 5 mm, at most %.1f mm" % (a[0], z[0], (mv > .005).sum(), mv.max() * 1e3), flush=True); x = x1
        pose(B); lay = layers(names) + [h() for h in heads]; y = repose(x, W, ST, B); y1, a, z = lift(y, T, lay, gap, it=30, most=.012); mv = np.linalg.norm(y1 - y, axis=1); print("    bind,  lifted: crossings %d -> %d, %d points moved more than 5 mm, at most %.1f mm" % (a[0], z[0], (mv > .005).sum(), mv.max() * 1e3), flush=True); x = repose(y1, W, B, ST)
        if mv.max() < 1e-3: break
    bad = clearance(y1, T, lay, tag("bind"), names); pose(ST)
    if bad.any(): print("    in bind the crossings lie in %s .. %s, median %s" % (y1[bad].min(0).round(2), y1[bad].max(0).round(2), np.median(y1[bad], 0).round(2)))
    bad = clearance(x, T, layers(names) + [h() for h in heads], tag("stand"), names)
    if bad.any(): print("    in stand the crossings lie in %s .. %s, median %s" % (x[bad].min(0).round(2), x[bad].max(0).round(2), np.median(x[bad], 0).round(2)))
    pose(B); d.x = y1; put(OUT + "cloth_%s.npz" % name, lambda f: d.save(f, W=W.astype(np.float32), **(extra or {}))); print("  %s: %d verts %d tris, stand lo %s hi %s" % (name, len(x), len(T), x.min(0).round(3), x.max(0).round(3)), flush=True); return x

def sew_up(g, sdf, pins=None, target=None, frames=10, memory=None, **kw):
    d = Drape(g, welded=False)
    if memory: q = kit.bend_quads(g.tri); X = np.concatenate([memory(n, g.uv[g.pid == i]) for i, n in enumerate(g.names)]); d.rest[:] = kit.bend_angles(d.B, X)
    d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); o = dict(gravity=0, damping=6, thickness=.008, friction=.05, max_speed=2.5, max_push=.003); o.update(kw); p = {}
    if pins is not None: p = dict(pins=pins, a=d.x[pins].copy(), b=target, k=np.zeros(len(pins)))
    d.clear(sdf, .010)
    for k in (20, 100, 600, 3000):
        d.pk = np.full(len(g.pairs), float(k)); d.run(frames, sdf, **p, **o)
        if p: p["a"] = target
    gp = np.linalg.norm(d.x[g.pairs[:, 0]] - d.x[g.pairs[:, 1]], axis=1) if len(g.pairs) else np.zeros(1); d.report("sewn", sdf); print("    seam gap max %.1f mm" % (gp.max() * 1e3)); return d.weld()

def torn(name, edges, mat, sewn, holes=()):
    edges = [[n, np.array(q, float)] for n, q in edges]
    for i, (n, q) in enumerate(edges): o = edges[(i + 1) % len(edges)][1]; assert np.linalg.norm(q[-1] - o[0]) < 2e-3, "%s: gap after %s" % (name, n); q[-1] = o[0]
    p = TornPiece(name, edges, mat, holes); p.sewn = set(sewn); c = crossings(p.outline)
    if c: print("  !", name, "outline crosses itself", c)
    for q in p.holes:
        a = cKDTree(resample(np.r_[p.outline, p.outline[:1]], 4000)).query(q)[0].min()
        if a < .03 or not inside(p.outline, q).all(): print("  !", name, "hole at", q.mean(0).round(2), "only %.0f mm from the outline" % (a * 1e3))
    return p

# ------------------------------------------------------------------------------------------------ robe
def yoke():
    """the line the robe hangs from: along both shoulder ridges and behind the neck. His right to his left, resampled, with arc length 0 behind the neck"""
    x = np.linspace(0, .70, 71); y = lerp(x, (0, -.052), (.10, -.066), (.17, -.115), (.24, -.150), (.34, -.160), (.46, -.150), (.58, -.120), (.70, -.085)); z = bod().ground(np.c_[x, y]); z = np.interp(x, x[~np.isnan(z)], z[~np.isnan(z)])
    from scipy.ndimage import gaussian_filter1d as gf
    z = gf(z, 2.5, mode="nearest") + .016; p = np.c_[x, y, z]; p = np.concatenate([p[::-1][:-1] * (-1, 1, 1), p]); q = resample(p, 400); return q, arclen(q)[-1] / 2

class Shoulder:
    """sheets lying over the shoulder caps: for a plane x = const through the arm, the taut line from the ridge forwards (or backwards) and down"""
    def __init__(s):
        b = bod(); Y, half = yoke(); s.xs = np.arange(.40, .765, .02); s.n = 60; s.D = np.linspace(0, .62, s.n); s.P = np.zeros((2, len(s.xs), s.n, 2)); ps = np.radians(np.arange(-170, 171, 2.5)); from scipy.spatial import ConvexHull
        for i, x in enumerate(s.xs):
            c = np.array([x, np.interp(x, Y[:, 0], Y[:, 1]), np.interp(x, Y[:, 0], Y[:, 2]) - .17]); d = np.c_[0 * ps, -np.sin(ps), np.cos(ps)]; f, _, t = b.bv.rays(c + d * .7, -d, 0, .7); q = (c + d * (.7 - t)[:, None])[f >= 0][:, 1:]; h = q[ConvexHull(q).vertices]; k = h[:, 1].argmax(); h = np.roll(h, -k, 0)          # counter-clockwise in (y, z): from the top towards -y (forwards)
            for j, z in enumerate((h, np.r_[h[:1], h[1:][::-1]])): s.P[j, i] = at(z, np.minimum(s.D, arclen(z)[-1]))
    def __call__(s, front, x, D, lift):
        from scipy.interpolate import RegularGridInterpolator as RG
        P = s.P[0 if front else 1]; q = np.c_[np.clip(np.abs(x), s.xs[0], s.xs[-1]), np.clip(D, 0, s.D[-1])]; y, z = (RG((s.xs, s.D), P[..., k])(q) for k in (0, 1)); e = np.c_[q[:, 0], np.maximum(q[:, 1] - .01, 0)]; e2 = np.c_[q[:, 0], np.minimum(q[:, 1] + .01, s.D[-1])]
        t = np.c_[RG((s.xs, s.D), P[..., 0])(e2) - RG((s.xs, s.D), P[..., 0])(e), RG((s.xs, s.D), P[..., 1])(e2) - RG((s.xs, s.D), P[..., 1])(e)]; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); n = np.c_[t[:, 1], -t[:, 0]] * (1 if front else -1); return np.c_[x, y + n[:, 0] * lift, z + n[:, 1] * lift]

def chain_back(u, v):
    """how far (metres on the body, + = above) a spot of the back's pattern is from the chain that runs from his left shoulder down to the right waist"""
    a, b = np.array([-.25, 2.50]), np.array([.47, 1.73]); t = (b - a) / np.linalg.norm(b - a); q = np.stack([np.asarray(u) / 1.65, v], -1) - a; return t[0] * q[..., 1] - t[1] * q[..., 0]

class Loft:
    """start position of a hanging piece: from the yoke over the shoulder and down round the trunk, already laid in pleats.
    top, low: u -> metres along the yoke, u -> metres round the chest. arm: (v, half width of the piece) up the armhole; pleat: wavelength in the cloth, depth at the yoke, depth below"""
    def __init__(s, top, low, vtop, zb, front, pleat, arm, seed=0, off=.022, sh=None, fan=None, back=False):
        s.top, s.low, s.vt, s.zb, s.front, s.pl, s.arm, s.seed, s.off, s.sh = top, low, vtop, zb, front, pleat, arm, seed, off, sh; s.fan = fan; s.back = back; s.Y, s.half = yoke()
    def depth(s, u, v):
        lam, A0, A1 = s.pl; q = np.c_[u / .31, v / .85, 0 * u + s.seed]; m = np.clip(1.05 + 1.0 * noise3(q, 31), .65, 1.7); t = u + .045 * noise3(np.c_[u / .42, v / .55, 0 * u + 4 + s.seed], 32); w = wave(t, lam, s.seed)
        if s.back:          # behind: pleats bend towards the chain and lie flat under it; from the shoulder blades to the seat some run together, some fork
            c = chain_back(u, v); t = t - .085 * np.tanh(c / .10) * np.exp(-(c / .20) ** 2) + .10 * (v - 1.9) * noise3(np.c_[u / .50, 0 * u, 0 * u + 2.], 36); w = wave(t, lam, s.seed); k = ss((1.80 + .30 * noise3(np.c_[u / .33, 0 * u, 0 * u + 7.], 34) - v) / .34) * ss(.55 + 1.5 * noise3(np.c_[u / .40, 0 * u + 3., 0 * u], 35)); w = w * (1 - k) + k * 1.25 * wave(t * .97 + .02, lam * 1.75, s.seed + 2); m = m * (1 - .55 * np.exp(-(c / .045) ** 2))
        W = m * (A0 + (A1 - A0) * ss((s.vt - v) / .40)) * (1 + w)
        if s.fan is None: return W
        cu, cv, n, amp = s.fan; r = np.hypot(cu - u, v - cv); a = np.arctan2(v - cv, cu - u); k = 1 - ss((r - .78) / .30); f = ss((r - .40) / .16); p = a * n + 1.6 * np.sin(2.1 * a + 1) + 1.5 * r + 1.2 * noise3(np.c_[u / .3, v / .3, 0 * u], 33); return W * (1 - k) + k * amp * (.35 + .65 * ss(r / .30)) * ((1 - f) * (1 + np.sin(p)) + f * .85 * (1 + np.sin(1.75 * p + .6)))
    def flat(s, q):
        """the pleats alone, on a flat sheet: the shape the wool remembers"""
        u, v = q[:, 0], q[:, 1]; g = .62; return np.c_[u * g, -s.depth(u, v), v]
    def __call__(s, q):
        b = bod(); u, v = q[:, 0], q[:, 1]; D = np.clip(s.vt - v, 0, None); sp = lerp(u, *s.top); T = at(s.Y, s.half + sp); a = lerp(u, *s.low); A = b.arc[-1]; ar = np.array(s.arm); U = np.interp(v, ar[:, 0], ar[:, 1])
        # in the armhole the cloth stays in front of (behind) the arm
        lim = np.interp(np.interp(v, [1.88, 2.06, 2.30], [97, 68, 56] if s.front else [97, 110, 118]) * np.pi / 180, b.PH, b.arc); e = a if s.front else A - a; lim = lim if s.front else A - lim; full = np.abs(np.interp(U, [min(k[0] for k in s.low), max(k[0] for k in s.low)], [0, 1]) * 0 + np.interp(U, *np.array(sorted((abs(k[0]), abs(k[1] if s.front else A - k[1])) for k in s.low if s.front is False or abs(k[0]) > .5 or k[0] == 0)).T)); f = np.minimum(1, lim / np.maximum(full, .05)); w = ss((np.abs(u) / U - .15) / .5); e = e * (1 - w * (1 - f)); a = e if s.front else A - e
        ph = b.phi(a); d2 = np.c_[np.sin(ph), -np.cos(ph)]; W = s.depth(u, v)
        r = b.radius(ph, np.full(len(u), s.zb)) + s.off + W; C = np.c_[d2 * r[:, None] + (0, Y0), np.full(len(u), s.zb)]
        h = np.linalg.norm(C[:, :2] - T[:, :2], axis=1); g = np.abs(T[:, 2] - C[:, 2]); l = np.pi / 2 * np.sqrt((h * h + g * g) / 2); th = np.clip(D / l, 0, 1) * np.pi / 2; X = np.empty((len(u), 3)); X[:, :2] = T[:, :2] + (C[:, :2] - T[:, :2]) * np.sin(th)[:, None]; X[:, 2] = C[:, 2] + (T[:, 2] - C[:, 2]) * np.cos(th)
        X[:, 2] += W * np.cos(th) * .6; m = D > l; z = C[:, 2] - (D - l); r = b.radius(ph, z) + s.off + W; X[m] = np.c_[d2 * r[:, None] + (0, Y0), z][m]
        k = (ss((np.abs(sp) - .40) / .16) * (1 - ss((D - .24) / .20)))[:, None]; return X * (1 - k) + s.sh(s.front, T[:, 0], D, .020 + W * .7) * k if s.sh else X

def cap_edge(pts, teeth, seed):
    """armhole and shoulder cap: `pts` = up the armhole from the side seam; `teeth` = corners of the torn cap from there to the end of the shoulder seam, tip and notch in turns"""
    p = np.concatenate([spline(*pts, n=60), resample(np.array([pts[-1]] + teeth, float), 90)[1:]]); return fray(p, .006, .05, seed)

def robe_pattern():
    m = lambda p: p[::-1] * (-1, 1)
    # ---- back: cut 1.65 times too wide. Shorter in the middle, longest at the sides
    W0, W1 = .92, 1.10; TB = .30 + (CAP - NB) * 1.52; N = .30                                                      # N = neck stretch of the top edge
    hb = rags(-W1, W1, [.96, .98, 1.22, .98, 1.12, 1.24, 1.02, 1.06, .94], [.60, .80, .62, .90, .80, .93, .82, .66, .86, .56], [.036, .06, .040, .08, .036, .05, .07, .036, .05], 11, widths=[1.2, .8, 1.1, 1.3, .7, 1.4, .9, 1.2, .8, 1.2], tip=.022)
    side = line((W1, .9), (W0, 1.93)); sr = side.copy(); sr[0] = hb[-1]; sl = m(side); sl[-1] = hb[0]
    ab_r = cap_edge([(W0, 1.93), (.855, 1.99), (.800, 2.10), (.775, 2.24), (.790, 2.34)], [(.880, 2.31), (.850, 2.40), (.975, 2.40), (.930, 2.50), (TB + .055, 2.53), (TB - .02, 2.61), (TB, 2.71)], 4)
    ab_l = m(cap_edge([(W0, 1.93), (.860, 1.99), (.805, 2.09), (.780, 2.22), (.800, 2.33)], [(.905, 2.345), (.870, 2.44), (1.00, 2.45), (.945, 2.56), (TB + .035, 2.62), (TB, 2.71)], 14))
    BK = torn("back", [("hem", hb), ("side_r", sr), ("arm_r", ab_r), ("sh_r", line((TB, 2.71), (N, 2.71))), ("neck", line((N, 2.71), (-N, 2.71))), ("sh_l", line((-N, 2.71), (-TB, 2.71))), ("arm_l", ab_l), ("side_l", sl)], WOOL, {"side_r", "side_l", "sh_r", "sh_l", "neck"},
              holes=())
    # ---- his right front: broad, wraps over the chest to his left side, torn open over the navel
    TF = -.22 - (CAP - NB) * 1.355; hf = rags(-1.05, -.46, [1.10, .92], [.64, .52, .80], [.045, .036], 21, tip=.022); w = .86
    armf = m(cap_edge([(w, 1.90), (.775, 1.97), (.700, 2.07), (.665, 2.19), (.670, 2.30)], [(.760, 2.295), (.720, 2.39), (.835, 2.41), (.775, 2.50), (-TF + .045, 2.54), (-TF, 2.67)], 24)); s2 = line((-w, 1.90), hf[0])
    cf = np.concatenate([spline(hf[-1], (-.49, 1.20), (-.50, 1.48), (-.47, 1.68), n=40), spline((-.47, 1.68), (-.27, 1.815), (.02, 1.875), (.30, 1.835), n=40)[1:]]); cf = fray(notch(cf, [(.22, .05, .04, .4), (.47, .06, .05, -.5), (.655, .115, .095, .15), (.80, .05, .03, .3)]), .008, .06, 6); nk = spline((.30, 1.835), (.335, 1.99), (.325, 2.12), (.22, 2.23), (.08, 2.34), (-.10, 2.53), (-.22, 2.67), n=90)
    FR = torn("front_r", [("hem", hf), ("cf", cf), ("neck", ragged(nk, .006, .10, 9)), ("sh", line((-.22, 2.67), (TF, 2.67))), ("arm", armf), ("side", s2)], WOOL, {"side", "sh"})
    # ---- his left front: gathered, straight down, torn open at the waist
    w = 1.12; TL = .24 + (CAP - NB) * 1.72; hl = rags(.70, 1.30, [1.12, .90], [.82, .54, .68], [.04, .06], 31, tip=.022)
    arml = cap_edge([(w, 1.90), (1.00, 1.96), (.875, 2.06), (.815, 2.19), (.815, 2.30)], [(.925, 2.29), (.885, 2.39), (1.03, 2.41), (.965, 2.51), (TL + .055, 2.56), (TL, 2.67)], 34); s3 = line(hl[-1], (w, 1.90))
    nl = spline((.24, 2.67), (.12, 2.50), (.0, 2.30), (-.06, 2.12), n=40); cl = np.concatenate([spline((-.06, 2.12), (-.04, 2.00), (.16, 1.93), (.48, 1.79), n=40), spline((.48, 1.79), (.62, 1.64), (.71, 1.42), (.73, 1.24), hl[0], n=40)[1:]]); cl = fray(notch(cl, [(.24, .08, .05, .5), (.48, .06, .030, -.4), (.80, .08, .035, .5)]), .008, .06, 36)
    FL = torn("front_l", [("hem", hl), ("side", s3), ("arm", arml), ("sh", line((TL, 2.67), (.24, 2.67))), ("neck", nl), ("cf", cl)], WOOL, {"side", "sh"})
    return BK, FR, FL

PIN, CAP, NB = .52, .690, .235           # metres of yoke from behind the neck: held up to PIN, cloth cut to CAP (his arms stay bare), neck ends at NB
def chain_front(n=40):
    """the chain's way over the chest, from his left shoulder by the neck to the right waist, on the bare trunk"""
    a = np.linspace(0, 1, n)[:, None]; q = np.array([.25, 2.50]) * (1 - a) + np.array([-.35, 1.79]) * a; y = bod().front(q); y = np.interp(np.arange(n), np.nonzero(~np.isnan(y))[0], y[~np.isnan(y)]); return np.c_[q[:, 0], y, q[:, 1]]

def drum(z0=.84, z1=2.20, zb=1.56):
    """taut outline of the trunk with belt and loincloth on: from the hump straight down over the belt, as heavy wool spans it. Used as collider only, so the small relief below never prints through.
    In front it stops at the belly, where the cloth is pressed on by the chain"""
    from scipy.ndimage import gaussian_filter1d as gf; from scipy.spatial import ConvexHull
    b = bod(); k = (b.Z >= z0) & (b.Z <= z1); Z = b.Z[k]; H = b.H[k][:, :-1]; P = b.PH[:-1]; m = len(P); R = H.copy(); up = Z >= zb
    for j in range(m):
        p = np.c_[Z[up], H[up, j]]; h = ConvexHull(np.concatenate([p, [[Z[up][0], -1], [Z[-1], -1]]])); e = h.equations; e = e[e[:, 1] > 1e-6]; R[up, j] = ((-e[:, 2] - np.outer(Z[up], e[:, 0])) / e[:, 1]).min(1)
    R = np.maximum(gf(gf(R, 1.2, axis=0, mode="nearest"), 1.0, axis=1, mode="wrap"), H) + .003; f = 1 - ss((np.abs(np.degrees(P)) - 58) / 26); f = f[None] * ss((Z - zb - .04) / .10)[:, None]; R = R * (1 - f) + (b.R[k][:, :-1] - .05) * f; R -= .035 * (1 - ss((Z - z0) / .08) * ss((z1 - Z) / .10))[:, None]
    b.H[k] = np.maximum(b.H[k], np.c_[R, R[:, :1]]); b.f = None                                                        # hanging cloth starts outside of it
    X = np.stack([np.sin(P) * R, -np.cos(P) * R + Y0, np.repeat(Z[:, None], m, 1)], -1).reshape(-1, 3); i, j = np.meshgrid(np.arange(len(Z) - 1), np.arange(m), indexing="ij"); a, c = i * m + j, i * m + (j + 1) % m; n = len(X); e = np.arange(m); t = (len(Z) - 1) * m
    return np.concatenate([X, [[0, Y0, z0], [0, Y0, z1]]]), np.concatenate([np.stack([a, c, c + m], -1).reshape(-1, 3), np.stack([a, c + m, a + m], -1).reshape(-1, 3), np.c_[0 * e + n, (e + 1) % m, e], np.c_[0 * e + n + 1, t + e, t + (e + 1) % m]])

def sweep_folds(q):
    """folds drawn by hand on his right front: they start under the right shoulder and run together where the cloth is tucked in on his left. Height 0..1"""
    u, v = q[:, 0], q[:, 1]; cu, cv = .44, 1.93; r = np.hypot(cu - u, v - cv); a = np.arctan2(v - cv, cu - u) + .16 * noise3(np.c_[u / .45, v / .45, 0 * u], 41); F = 0 * u
    #  angle, width, from, to, height
    for a0, w, r0, r1, h in ((-.20, .045, .10, .62, .75), (-.06, .050, .08, .92, 1.0), (.10, .040, .16, .60, .70), (.20, .050, .08, 1.10, .95), (.34, .040, .30, 1.20, .85), (.44, .050, .08, .85, 1.0), (.58, .045, .22, 1.15, .75), (.70, .055, .08, .95, .95), (.86, .050, .12, .70, .7), (1.02, .060, .08, .55, .8)):
        wd = w * (.75 + .5 * np.clip(.45 / np.maximum(r, .12), .4, 1.6)); x = (a - a0) / wd; F = np.maximum(F, h * np.exp(-np.abs(x) ** 1.7) * ss((r - r0) / .12) * (1 - ss((r - r1 + .22) / .22)))
    return F

# the heavy folds that carry the back: they start between the shoulder blades and at the yoke, some run together, one forks; no two are alike in width, depth or length
BACK_FOLDS = [([(-.83, 1.95), (-.80, 1.45), (-.90, .80)], .050, .90, 1), ([(-.60, 2.25), (-.58, 1.75), (-.64, 1.25), (-.62, .72)], .042, .75, 2), ([(-.42, 2.20), (-.35, 1.80), (-.29, 1.42), (-.31, .95)], .050, 1.0, 3), ([(-.13, 2.30), (-.19, 1.85), (-.27, 1.48)], .036, .80, 4), ([(.02, 2.35), (-.01, 1.90), (-.06, 1.40), (-.04, .80)], .046, .85, 5),
              ([(.06, 1.78), (.15, 1.45), (.20, .78)], .040, .95, 6), ([(.33, 1.80), (.35, 1.40), (.45, .82)], .052, 1.0, 7), ([(.62, 1.70), (.57, 1.32), (.63, .85)], .036, .70, 8), ([(.84, 1.90), (.80, 1.35), (.90, .72)], .050, .95, 9)]
FRONT_FOLDS = dict(front_l=[([(.79, 1.78), (.83, 1.30), (.80, .80)], .044, .9, 21), ([(1.02, 1.85), (1.00, 1.35), (1.10, .72)], .050, 1.0, 22), ([(.52, 2.42), (.47, 2.12), (.56, 1.84)], .036, .6, 23)], front_r=[([(-.62, 1.66), (-.63, 1.20), (-.58, .72)], .042, .9, 24), ([(-.80, 1.70), (-.80, 1.25), (-.90, .72)], .048, 1.0, 25)])
SWAG = [([(-.36, 2.02), (-.26, 1.90), (-.06, 1.83), (.12, 1.88), (.24, 2.00)], .034, 1.0, 1), ([(-.30, 1.86), (-.12, 1.735), (.08, 1.745), (.20, 1.86)], .030, .75, 2), ([(-.62, 2.10), (-.50, 1.96), (-.34, 1.80)], .028, .7, 3), ([(.10, 2.12), (.30, 1.98), (.55, 1.74)], .026, .7, 4), ([(.28, 2.20), (.50, 2.06), (.74, 1.86)], .026, .8, 5), ([(-.12, 1.66), (-.16, 1.50), (-.30, 1.36)], .028, .6, 6)]          # one sagging swag under the hump, and pull folds that slant towards the chain
def robe(h):
    t0 = time.time(); pose(B); g = Garment(h); BK, FR, FL = robe_pattern(); Y, half = yoke(); b = bod(); b._env(layers(("loin", "belt"))); DR = drum(); A = b.arc[-1]; side = np.interp(np.radians(97), b.PH, b.arc); TB, TF, TL = .30 + (CAP - NB) * 1.52, .22 + (CAP - NB) * 1.355, .24 + (CAP - NB) * 1.72
    sh = Shoulder(); LF = dict(back=Loft([(-TB, CAP), (-.30, NB), (.30, -NB), (TB, -CAP)], [(-.92, side), (0, A), (.92, 2 * A - side)], 2.71, 2.18, False, (.124, .012, .031), [(1.93, .92), (2.10, .80), (2.24, .775), (2.34, .82), (2.50, .97)], 5, sh=sh, back=True),
        front_r=Loft([(-TF, -CAP), (-.22, -NB)], [(-.86, -side), (0, 0), (.33, .24)], 2.67, 2.24, True, (.128, .010, .020), [(1.90, .86), (2.07, .70), (2.19, .665), (2.30, .69), (2.50, .80)], 7, off=.034, sh=sh, fan=(.42, 1.95, 21., .0135)),
        front_l=Loft([(.24, NB), (TL, CAP)], [(-.06, -.05), (0, 0), (1.12, side)], 2.67, 2.24, True, (.118, .010, .024), [(1.90, 1.12), (2.06, .875), (2.19, .815), (2.30, .85), (2.50, 1.0)], 3, off=.016, sh=sh)); mem = lambda n, q: LF[n].flat(q)
    g.add(BK, LF["back"]); TU = np.array([.300 + .10 * (np.arange(10) * .032 + .012), 1.852 + .0257 * np.arange(10)]).T; TZ = 1.925 + .019 * np.arange(10)
    def gathered(q): k = ss((q[:, 0] + .12) / .42) * (1 - ss((q[:, 1] - 2.12) / .25)); return LF["front_r"](np.c_[q[:, 0], q[:, 1] * (1 - k) + (np.interp(q[:, 1], TU[:, 1], TZ)) * k])
    g.add(FR, gathered); g.add(FL, LF["front_l"])
    for s in "lr": g.sew("front_%s.side" % s, "back.side_" + s); g.sew("front_%s.sh" % s, "back.sh_" + s)
    for e in ("sh", "side"):
        for s in "lr": g.stiffen("front_%s.%s" % (s, e), 2.5, .02); g.stiffen("back.%s_%s" % (e, s), 2.5, .02)
    for e in ("back.arm_l", "back.arm_r", "front_l.arm", "front_r.arm"): g.stiffen(e, 3, .05)
    g.build(); print("robe", {p.name: len(p.uv) for p in g.P.values()}, "area %.2f m2" % sum(p.area for p in g.P.values()), "%.1fs" % (time.time() - t0), flush=True); m = (g.pid > 0) & (g.uv[:, 1] > 2.2) & (np.abs(g.x[:, 0]) < .34); g.x[m] = above(g.x[m], [], .014)                                 # the fronts start over the root of the neck, not in it
    # what holds it: the yoke, ruffled, and the chain pressing on the chest
    def yoke_pins():
        I, X = [], []
        for e, a, c, sg in (("back.sh_r", -CAP, -NB, 1), ("back.neck", -NB, NB, 1), ("back.sh_l", NB, CAP, 1), ("front_r.sh", -NB, -CAP, 1), ("front_l.sh", CAP, NB, 1)):
            i = g.eid(*e.split(".")); s = np.linspace(a, c, len(i)); k = np.abs(s) < PIN; T = at(Y, half + s); w = wave(s * 1.5, .115, 5); T[:, 2] += .010 * (1 + w) * ss((PIN - np.abs(s)) / .08); I.append(i[k]); X.append(T[k])
        return np.concatenate(I), np.concatenate(X)
    ch = chain_front(); n0 = {n: (g.off[n], len(p.uv)) for n, p in g.P.items()}
    def press(name, gap, sel, step=.045):
        o, n = n0[name]; x = g.x[o:o + n]; q = resample(ch, int(arclen(ch)[-1] / step)); q = q[sel(q)]; k = cKDTree(x[:, [0, 2]]).query(q[:, [0, 2]]); ok = k[0] < 1.5 * h; return o + k[1][ok], q[ok] + (0, -gap, 0)
    i1, x1 = press("front_r", .020, lambda q: q[:, 0] < .06); i2, x2 = press("front_l", .010, lambda q: q[:, 0] > .02)
    o, n = n0["front_r"]; i3 = o + cKDTree(g.uv[o:o + n]).query(TU - (.012, 0))[1]; X3 = np.c_[np.linspace(.215, .245, 10), np.zeros(10), TZ]; X3[:, 1] = b.front(X3[:, [0, 2]]) - .024 - .022 * (np.arange(10) % 2)
    iy, xy = yoke_pins(); pi = np.concatenate([iy, i1, i2, i3]); px = np.concatenate([xy, x1, x2, X3]); pk = np.concatenate([np.zeros(len(iy)), np.full(len(i1) + len(i2), 60.), np.full(len(i3), 0.)])
    fk = dict(h=.010, rc=.010, lo=[-1.0, -.75, .20], hi=[1.0, .65, 2.75]); names = ("loin", "belt"); sdf = field(layers(names) + [DR], **fk); d = sew_up(g, sdf, pi, px, memory=mem); remember(g, d, mem)
    w = g.wid[pi]; P, j = np.unique(w, return_index=True); T, K = px[j], pk[j]; kw = dict(gravity=9.81, damping=3, thickness=.010, friction=.35, self_dist=.63 * h, max_push=.003, max_speed=4)
    for i in range(1 if ROUGH else 2): d.run(30, sdf, P, T, T, K, **kw); d.report("hang %d" % i, sdf)
    W = skin_weights(d.x, d.T, h, .06, (1.62, .45)); crumple(g, d, .006, .13, 11)
    def taut(): b = bod(); b._env(layers(names)); return [drum(.80, 2.12, 1.52)]
    T, sdf = wear(d, W, P, T, K, names, kw, more=taut, rest=40, **fk); d.run(40, sdf, P, T, T, K, plastic=6, yield_angle=.08, **kw); d.report("creased", sdf)
    modelled(g, d, "back", lambda q: drawn(q, SWAG), .034, 8)
    if not ROUGH: d, W = finer(g, d, W); crumple(g, d, .0016, .045, 21); lips(g, d, seed=3); kw.update(self_dist=.63 * g.h, damping=4); d.run(30, sdf, P, T, T, K, **kw); d.report("fine", sdf)
    k_ = 10 if ROUGH else 36; modelled(g, d, "back", lambda q: drawn(q, BACK_FOLDS, .22), .042, k_)
    for n in ("front_l", "front_r"): modelled(g, d, n, lambda q, n=n: drawn(q, FRONT_FOLDS[n], .22), .036, k_)
    modelled(g, d, "front_r", sweep_folds, .030, 6 if ROUGH else 24)                  # modelled on, not simulated: the few cm of cloth they need are not there
    W = with_skin(d.x, d.T, W, g.h); to_hip(d, W, layers(names), g.h); finish(d, W, "robe", names, gap=lambda y: .007 + .016 * pit(y)); print("robe total %.1fs" % (time.time() - t0), flush=True)

# ------------------------------------------------------------------------------------------------ loincloth and belt
def waist(n=361, off=0.0, zf=1.600, zb=1.675, hull=True):
    """closed line round the hips where the belt sits, low in front under the gut. angle 0 = front, runs to his left"""
    b = bod(); ph = np.linspace(-np.pi, np.pi, n); z = zb + (zf - zb) * np.exp(-(ph / 1.05) ** 2); D = np.c_[np.sin(ph), -np.cos(ph), 0 * ph]; f, _, d = b.bt.rays(np.c_[0 * ph, Y0 + 0 * ph, z] + D * 1.2, -D, 0, 1.2); r = 1.2 - d
    from scipy.ndimage import gaussian_filter1d as gf
    r = np.r_[gf(r[:-1], 5, mode="wrap"), 0]; r[-1] = r[0]; return ph, np.c_[0 * ph, Y0 + 0 * ph, z] + D * (r + off)[:, None], D

# the few deep folds that carry the picture, each its own width and height; two run together towards the long point. They leave the belt at the top and fade out below
LOIN_FOLDS = [([(-.385, 1.64), (-.40, 1.36), (-.425, 1.05)], .036, .80, 1), ([(-.235, 1.65), (-.205, 1.32), (-.125, .90)], .050, 1.0, 2), ([(-.055, 1.63), (-.060, 1.40), (-.030, .82)], .034, .62, 3), ([(.115, 1.65), (.085, 1.36), (.045, .98)], .042, .95, 4), ([(.255, 1.62), (.285, 1.42), (.275, 1.16)], .030, .60, 5), ([(.385, 1.65), (.375, 1.34), (.40, 1.02)], .040, .90, 6)]
LOIN_FOLDS_B = [([(-.50, 1.68), (-.47, 1.38), (-.50, 1.05)], .036, .9, 11), ([(-.30, 1.66), (-.27, 1.40), (-.20, 1.10)], .044, .7, 12), ([(.12, 1.68), (.16, 1.35), (.12, 1.00)], .040, 1.0, 13), ([(.33, 1.66), (.36, 1.40), (.42, 1.10)], .036, .8, 14)]
def loin(h):
    """one broad dark mass in front with a few deep folds and one long torn point, a plainer panel behind"""
    t0 = time.time(); pose(B); ph, path, D = waist(off=.012); g = Garment(h); MAT = dict(rho=.45, ku=3000, kv=3000, ks=160, B=6e-4); L0 = arclen(path); mid = L0[-1] / 2; H = {}
    ruff = lambda n, u: .5 * (1 + wave(u, .215 if n == "loin_f" else .13, 5 if n == "loin_f" else 12, .42)); dep = lambda n, q: (.003 + (.040 if n == "loin_f" else .024) * ss((H[n][2] - .07 - q[:, 1]) / .24) * (.62 + .38 * np.clip(noise3(np.c_[q[:, 0] / .19, 0 * q[:, 0], 0 * q[:, 0] + 4], 8) * 1.6, -1, 1))) * 2 * ruff(n, q[:, 0] + .03 * noise3(np.c_[q / .3, 0 * q[:, 0]], 6))
    def panel(name, front, w3, full, hem, widths, bot, bites, seed, holes=()):
        w = w3 * full / 2; vt = 1.62 if front else 1.69; e = rags(-w * bot, w * bot, *hem, seed, widths=widths, tip=.022); sr = fray(notch(np.concatenate([line(e[-1], (w * .97, vt - .14)), line((w * .97, vt - .14), (w, vt))[1:]]), bites[0]), .009, .06, seed + 1); sl = fray(notch(np.concatenate([line((-w, vt), (-w * .97, vt - .14)), line((-w * .97, vt - .14), e[0])[1:]]), bites[1]), .009, .06, seed + 2)
        p = torn(name, [("hem", e), ("side_r", sr), ("top", line((w, vt), (-w, vt))), ("side_l", sl)], MAT, {"top"}, holes); H[name] = (w, w3, vt, front)
        def place(q):
            a = q[:, 0] / w * w3 / 2; s = mid + a if front else (-a) % L0[-1]; c = at(path, s); n = c - (0, Y0, 0); n[:, 2] = 0; n /= np.linalg.norm(n, axis=1, keepdims=True); dv = vt - q[:, 1]
            return c + n * (.004 + dep(name, q) + .05 * ss(dv / .3))[:, None] - np.c_[0 * s, 0 * s, dv]
        g.add(p, place); g.stiffen(name + ".top", 2, .02)
    panel("loin_f", True, .455, 2.15, ([1.09, 1.03, 1.04, 1.11], [.985, .93, .835, .945, 1.01], [.036, .05, .044, .036]), [.8, .85, 1.7, .8, .75], .74, ([(.40, .11, .030, .4), (.72, .08, .022, 0)], [(.30, .09, .024, -.4), (.58, .15, .038, .5)]), 5)
    panel("loin_b", False, .78, 1.6, ([1.16, 1.12, 1.17], [1.04, .94, 1.08, .97], [.036, .05, .036]), None, .90, ([(.5, .07, .05, .3)], [(.45, .07, .05, -.3)]), 15)
    g.build(); mem = lambda n, q: np.c_[q[:, 0] / 1.8, -dep(n, q), q[:, 1]]; print("loin", {p.name: len(p.uv) for p in g.P.values()}, flush=True); fk = dict(h=.008, rc=.008, lo=[-.65, -.70, .40], hi=[.65, .55, 1.95]); sdf = field(**fk); d = Drape(g); remember(g, d, mem, 1.5); r0 = d.rest.copy(); d.clear(sdf, .008)
    I, X = [], []
    for n, (w, w3, vt, fr) in H.items(): i = g.wid[g.eid(n, "top")]; a = np.linspace(w3 / 2, -w3 / 2, len(i)); c = at(path, mid + a if fr else (-a) % L0[-1]); q = c - (0, Y0, 0); q[:, 2] = 0; q /= np.linalg.norm(q, axis=1, keepdims=True); I.append(i); X.append(c + q * (.002 + dep(n, np.c_[a * w / w3 * 2, 0 * a + vt]))[:, None])
    i, T = np.concatenate(I), np.concatenate(X); a = d.x[i].copy(); K = np.zeros(len(i)); kw = dict(gravity=9.81, damping=3, thickness=.010, friction=.35, self_dist=.63 * h, max_push=.003, max_speed=4); d.run(20, sdf, i, a, T, K, **kw); d.run(40, sdf, i, T, T, K, **kw); d.report("loin", sdf)
    W = skin_weights(d.x, d.T, h, .06, (1.60, .92)); T, sdf = wear(d, W, i, T, K, (), kw, steps=4, frames=10, rest=60, **fk)
    crumple(g, d, .005, .10, 9); d.run(30, sdf, i, T, T, K, plastic=6, yield_angle=.08, **kw)
    if not ROUGH: d, W = finer(g, d, W, d.rest - r0); remember(g, d, mem, 1.7); crumple(g, d, .0014, .045, 3); lips(g, d, seed=1); kw.update(self_dist=.63 * g.h); d.run(30, sdf, i, T, T, K, **kw); d.report("fine", sdf)
    modelled(g, d, "loin_f", lambda q: drawn(q, LOIN_FOLDS, .16), .048, 8 if ROUGH else 30); modelled(g, d, "loin_b", lambda q: drawn(q, LOIN_FOLDS_B, .16), .030, 8 if ROUGH else 30)
    W = ride(repose(d.x, W, ST, B), W, d.T); finish(d, W, "loin", (), gap=lambda y: .0045 + .0125 * ss((-.02 - y[:, 1]) / .10) * ss((1.60 - y[:, 2]) / .09)); print("loin total %.1fs" % (time.time() - t0), flush=True)

class Grid:
    """procedural cloth strips as parametric grids, kept in the tailor's file layout"""
    def __init__(s): s.co, s.t, s.uv, s.pt, s.pid, s.wid, s.names, s.ed = [], [], [], [], [], [], [], {}; s.n = s.m = 0
    def add(s, name, P, U, wrap_u=False, wrap_v=False):
        """P (r,c,3) points, U (r+wrap_u, c+wrap_v, 2) pattern coordinates in metres"""
        r, c = P.shape[:2]; R, C = U.shape[:2]; a, b = np.meshgrid(np.arange(R), np.arange(C), indexing="ij"); w = (a % r) * c + b % c; q = lambda i, j: i * C + j; i, j = np.meshgrid(np.arange(R - 1), np.arange(C - 1), indexing="ij"); i, j = i.ravel(), j.ravel()
        t = np.concatenate([np.c_[q(i, j), q(i + 1, j), q(i + 1, j + 1)], np.c_[q(i, j), q(i + 1, j + 1), q(i, j + 1)]]); s.co.append(P.reshape(-1, 3)); s.uv.append(U.reshape(-1, 2)); s.pt.append(t + s.m); s.t.append(w.ravel()[t] + s.n); s.wid.append(w.ravel() + s.n); s.pid.append(np.full(R * C, len(s.names))); s.names.append(name); s.n += r * c; s.m += R * C; return s
    def garment(s, d):
        """draped pieces join the grids"""
        g = d.g; k = len(s.names); s.co.append(d.x); s.uv.append(g.uv); s.pt.append(g.tri + s.m); s.t.append(d.T + s.n); s.wid.append(g.wid + s.n); s.pid.append(g.pid + k); s.names += g.names; s.ed.update({"edge|%s|%s" % (n, e): g.eid(n, e) + s.m for n, p in g.P.items() for e in p.eidx}); s.n += len(d.x); s.m += len(g.uv)
    def write(s, name, legs=None, h=.012, reach=.05):
        co, t = np.concatenate(s.co), np.concatenate(s.t).astype(np.int32); lay = layers(("loin",)); co = lift(co, t, lay, .0046)[0]; clearance(co, t, lay, name); W = ride(co, skin_weights(co, t, h, reach, legs), t)
        put(OUT + "cloth_%s.npz" % name, lambda f: np.savez(f, co=co, tris=t, uv=np.concatenate(s.uv), ptri=np.concatenate(s.pt).astype(np.int32), pid=np.concatenate(s.pid), wid=np.concatenate(s.wid), names=np.array(s.names), rest=np.zeros(0), quads=np.zeros((0, 4), np.int32), W=W.astype(np.float32), **s.ed)); print("  %s: %d verts %d tris" % (name, len(co), len(t)), flush=True); return co, t

def strand(c, out, up, ry, rz, seed, m=40, closed=False, folds=5., amp=.35, run=1.6, twist=0.):
    """one bunched length of cloth along the points c (n,3): flattened section (ry thick, rz high, metres), long folds running nearly along it"""
    n = len(c); q = np.r_[c, c[:1]] if closed else c; s = arclen(q)[:n]; L = arclen(q)[-1]; th = np.linspace(0, 2 * np.pi, m, endpoint=False); S, TH = np.meshgrid(s, th, indexing="ij"); ps = TH + 2 * np.pi * twist * S / L; ry, rz = (np.broadcast_to(k, n)[:, None] for k in (ry, rz)); R = folds / (2 * np.pi)
    def f(k, r_, sd):
        if closed: a = 2 * np.pi * S / L; q_ = np.c_[(np.cos(ps) * R * k + 20 + r_ * L / (2 * np.pi) * np.cos(a)).ravel(), (np.sin(ps) * R * k + r_ * L / (2 * np.pi) * np.sin(a)).ravel(), (0 * a + sd).ravel()]
        else: q_ = np.c_[(np.cos(ps) * R * k).ravel(), (np.sin(ps) * R * k).ravel(), (S * r_).ravel()]
        return noise3(q_, sd).reshape(ps.shape)
    r = 1 + amp * (1 - 2 * np.abs(f(1, run, seed)) ** .8 + .45 * (1 - 2 * np.abs(f(2.1, run * 1.7, seed + 1)))) * .5 - amp * .25; se = lambda x, p: np.sign(x) * np.abs(x) ** p
    P = c[:, None] + out[:, None] * (ry * r * se(np.cos(TH), .85))[..., None] + up[:, None] * (rz * r * se(np.sin(TH), .85))[..., None]; w = 2 * np.pi * np.sqrt((np.mean(ry) ** 2 + np.mean(rz) ** 2) / 2) * 1.25
    return P, np.stack(np.meshgrid(np.linspace(0, L, n + closed), np.linspace(0, w, m + 1), indexing="ij"), -1)

# how much of the thigh below it a spot of the belt goes along with, by angle from the front and height. Tried out in chase, patrol and carry_run: less and the raised thigh comes up through the belt, more and the belt goes into the belly
RIDE_A, RIDE_Z = (0, 15, 30, 45, 60, 75, 90), (1.40, 1.50, 1.57, 1.64, 1.70, 1.76); RIDE = np.array([(.32, .40, .46, .60, .75, .85, .90), (.16, .28, .34, .50, .66, .78, .80), (.08, .10, .22, .37, .54, .65, .65), (.00, .00, .05, .10, .22, .32, .45), (.00, .00, .00, .03, .06, .14, .35), (.00, .00, .00, .00, .03, .08, .25)])
def ride(x, W, t, it=8):
    """the front of the belt with its knot rides up with the thighs instead of being swallowed by them"""
    from scipy.interpolate import RegularGridInterpolator as RG
    a = np.degrees(np.arctan2(x[:, 0], Y0 - x[:, 1])); s = RG((RIDE_Z, RIDE_A), RIDE)(np.c_[np.clip(x[:, 2], RIDE_Z[0], RIDE_Z[-1]), np.minimum(np.abs(a), 90)]); lr = ss((x[:, 0] + .07) / .14)
    q = .5 * np.clip((x[:, 2] - 1.60) / .20, 0, 1); V = np.zeros_like(W); V[:, IX["Hips"]] = (1 - s) * (1 - q); V[:, IX["Spine"]] = (1 - s) * q; V[:, IX["LeftUpLeg"]] = s * lr; V[:, IX["RightUpLeg"]] = s * (1 - lr); k = ss((112 - np.abs(a)) / 25)[:, None]; W = W * (1 - k) + V * k; L = smoother(t, len(x))          # behind, under the robe, it stays as the skin has it
    for _ in range(it): W = .4 * W + .6 * (L @ W)
    W[W < 1e-3] = 0; return W / W.sum(1, keepdims=True)

def belt(h):
    t0 = time.time(); pose(B); q = dict(zip(("co", "tris"), layers(("loin",))[0])); b = bod(); bv = kit.BVH(np.concatenate([b.x, q["co"]]), np.concatenate([b.torso, q["tris"] + len(b.x)])); N = 640; ph, path, D = waist(N + 1); ph, D, z = ph[:-1], D[:-1], path[:-1, 2]; R = 0
    for dz in np.linspace(-.085, .060, 11): f, _, d = bv.rays(np.c_[0 * ph, Y0 + 0 * ph, z + dz] + D * 1.2, -D, 0, 1.2); R = np.maximum(R, 1.2 - d)
    from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d as mf
    r = gf(mf(R, 23, mode="wrap"), 7, mode="wrap"); right = ss((-np.degrees(ph) - 42) / 26); fr = ss((np.radians(120) - np.abs(ph)) / 1.0) * (1 - .9 * right); G = Grid(); s = ph / (2 * np.pi)          # fuller in front, thin under the robe behind and on his right, where the arm needs the room
    up = np.tile((0, 0, 1.), (N, 1)); ring = lambda rr, zz: np.c_[0 * ph, Y0 + 0 * ph, zz] + D * rr[:, None]; tg = np.c_[np.cos(ph), np.sin(ph), 0 * ph]
    # a broad bunched sash, and two lengths of it slung over the outside that cross in front and behind
    T = .016 * (.45 + .55 * fr); P, U = strand(ring(r + .018 + .008 * fr - .007 * right + T, z - .012 + .004 * np.sin(ph * 3 + 1)), D, up, T, .066 * (.88 + .12 * fr), 5, 72, True, 8., .75, 1.3, 0); G.add("belt", P, U, True, True); base = r + .018 + .008 * fr - .007 * right + 2 * T
    for i, sg in enumerate((1, -1)):
        a = ph - np.radians(-14); sw = np.sin(a) * sg; zz = z - .010 + .040 * np.tanh(2.2 * sw) / np.tanh(2.2) + .005 * np.sin(ph * 5 + i); top = .5 + .5 * np.cos(a) * sg; dz = np.gradient(zz, ph) / r; T = .013 * (.65 + .35 * fr); near = np.exp(-(sw / .35) ** 2); u = up - tg * dz[:, None]; u /= np.linalg.norm(u, axis=1, keepdims=True); P, U = strand(ring(base + T * .55 + near * top * .022 * (.35 + .65 * fr), zz), D, u, T, .034, 15 + 9 * i, 44, True, 6., .95, 1.9, 0); G.add("belt%d" % (i + 1), P, U, True, True)
    # knot, a hand's breadth left of the middle, between the thighs: two bands slung round all of it
    k = np.argmin(np.abs(ph - np.radians(12.5))); o = np.array([0, Y0, z[k] - .010]) + D[k] * (r[k] + .050); n = D[k]; up = np.array([0, 0, 1.]); t = np.cross(up, n)
    for i, (w, lean, off, big, tall) in enumerate(((.040, .22, -.012, .0, .074), (.036, -.52, .014, .013, .062))):
        a = np.linspace(-.5, 2 * np.pi - .5, 100); ax = up * np.cos(lean) + t * np.sin(lean); sd = np.cross(n, ax); c = o + t * off + n * np.maximum(np.cos(a) * (.044 + big) + .004, -.010)[:, None] + ax * (np.sin(a) * tall)[:, None] + sd * np.linspace(-.014, .014, 100)[:, None]; out = n * np.cos(a)[:, None] + ax * np.sin(a)[:, None]; P, U = strand(c, out, np.tile(sd, (100, 1)), .013, w, 60 + i, 40, False, 6, .7, 2.2); G.add("knot%d" % i, P, U, False, True)
    # its two torn ends hang down over the loincloth
    g = Garment(.007); M = dict(rho=.40, ku=2500, kv=2500, ks=120, B=9e-5); st = o + n * .030 - up * .018; TL = [(-.030, .36, .075, -.10, 71), (.028, .25, .090, .14, 81)]
    for i, (off, ln, wd, le, sd) in enumerate(TL):
        e = np.array([(-wd / 2, -ln + .05), (-wd * .1, -ln), (wd * .3, -ln + .02), (wd / 2, -ln + .09)]); L_ = ragged(line((-wd * .42, 0), e[0]), .004, .09, sd); R_ = ragged(line(e[-1], (wd * .42, 0)), .004, .09, sd + 1); p = torn("tail%d" % i, [("side_l", L_), ("hem", resample(e, 30)), ("side_r", R_), ("top", line((wd * .42, 0), (-wd * .42, 0)))], M, {"top"}); fold = lambda q, wd=wd, sd=sd: .010 * (1 + np.cos(q[:, 0] / wd * 4 * np.pi + 3 * q[:, 1] + sd)); g.add(p, lambda q, off=off, le=le, fold=fold: st + t * (off + q[:, 0] * .62 - q[:, 1] * le)[:, None] + n * (fold(q) + .012 - q[:, 1] * .05)[:, None] + up * q[:, 1:2])
    g.build(); co, tr = np.concatenate(G.co[:3]), np.concatenate(G.t[:3]); sdf = kit.SDF(          # not the knot: the tails come out of it
        np.concatenate([b.x1, q["co"], co]), np.concatenate([b.t1, q["tris"] + len(b.x1), tr + len(b.x1) + len(q["co"])]), h=.006, rc=.006, lo=[-.25, -.65, .9], hi=[.45, -.05, 1.85]); d = Drape(g); mm = lambda nm, q: np.c_[q[:, 0] * .62, -.010 * (1 + np.cos(q[:, 0] / TL[int(nm[-1])][2] * 4 * np.pi + 3 * q[:, 1] + TL[int(nm[-1])][4])), q[:, 1]]; remember(g, d, mm); d.clear(sdf, .006); i = ids(g, "tail0.top", "tail1.top"); A = d.x[i].copy(); d.run(90, sdf, i, A, A, np.zeros(len(i)), damping=3, thickness=.006, friction=.4, self_dist=.0045, max_push=.002, max_speed=3); d.report("tails", sdf); G.garment(d)
    G.write("belt", h=.010); print("belt total %.1fs" % (time.time() - t0), flush=True)

# ------------------------------------------------------------------------------------------------ the second layer over shoulders and upper back
def drop_to(k, lay, smooth=5, up=.012):
    """lays a line drawn from above, (n,2), on the body and the layers already on it"""
    from scipy.ndimage import gaussian_filter1d as gf
    b = bod(); X, T, n = [b.x], [b.nohead], len(b.x)
    for q, t in lay: X.append(q); T.append(t + n); n += len(q)
    f, _, d = kit.BVH(np.concatenate(X), np.concatenate(T)).rays(np.c_[k, np.full(len(k), 3.2)], np.tile((0, 0, -1.), (len(k), 1)), 0, 3); assert (f >= 0).all(); return np.c_[k, gf(3.2 - d, smooth, mode="nearest") + up]

class Bend:
    """cuts a strip along a circle, so a cape gets wider the further it falls: (u, v <= 0) on the straight strip <-> pattern"""
    def __init__(s, r): s.r = r
    def to(s, q): q = np.asarray(q, float); a = q[:, 0] / s.r; r = s.r - q[:, 1]; return np.c_[r * np.sin(a), s.r - r * np.cos(a)]
    def back(s, q): return np.c_[np.arctan2(q[:, 0], s.r - q[:, 1]) * s.r, s.r - np.hypot(q[:, 0], s.r - q[:, 1])]

def shred(h):
    t0 = time.time(); pose(B); b = bod(); lay = layers(("robe",)); g = Garment(h); WS = dict(WOOL, rho=.50, B=4.5e-5)
    # collar line: from his left collar bone over the shoulder, behind the neck and to the right shoulder
    x = np.array([.25, .265, .25, .18, .09, 0, -.09, -.18, -.25, -.265]); y = np.array([-.330, -.250, -.150, -.075, -.045, -.035, -.045, -.075, -.150, -.230]); p = drop_to(spline(*np.c_[x, y], n=200), lay, 6); l = arclen(p)[-1]; full = 1.25; w = l * full / 2; bd = Bend(w * 2 / 2.7)
    # u: + = his right (seen from behind). Lengths: short in front, longest on the shoulder blades
    k_ = np.linspace(-1, 1, 15); ends = -(.35 + .44 * np.exp(-(k_ / .50) ** 2)) + np.array([0, -.03, .03, -.05, -.10, .05, -.29, .06, -.10, .08, -.17, .04, .03, -.03, .01]); tops = np.maximum(ends[1:], ends[:-1]) + np.array([.09, .07, .10, .12, .14, .09, .10, .16, .12, .20, .12, .12, .08, .07])   # one long tongue left of the spine, as he always had
    e = rags(-w, w, tops, ends, np.array([.022, .036, .024, .03, .024, .04, .022, .03, .045, .022, .026, .03, .036, .024]), 41, fray=.007, tip=.020)
    p_ = torn("shred", [("hem", bd.to(e)), ("side_r", bd.to(ragged(line(e[-1], (w, 0)), .008, .05, 42))), ("top", bd.to(resample(line((w, 0), (-w, 0)), 300))), ("side_l", bd.to(ragged(line((-w, 0), e[0]), .008, .05, 43)))], WS, {"top"})
    tg = np.gradient(p, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); out = np.cross(tg, (0, 0, 1.)); out *= np.sign((out[:, :2] * (p[:, :2] - (0, -.30))).sum(1))[:, None]; out /= np.linalg.norm(out, axis=1, keepdims=True); la = arclen(p)
    def place(q): k = bd.back(q); a = np.clip((k[:, 0] / w + 1) / 2, 0, 1) * l; c = at(p, a); n = np.stack([np.interp(a, la, out[:, j]) for j in range(3)], 1); r = -k[:, 1]; return above(c + n * (r * .90)[:, None] + np.c_[0 * r, 0 * r, .03 + .015 * (1 + wave(k[:, 0], .085, 6)) * (1 + 1.2 * ss(r / .4)) - r * .25], lay, .02)
    mem = lambda n, q: (lambda k: np.c_[k[:, 0] * .8, -.015 * (1 + wave(k[:, 0], .085, 6)) * (1 + 1.2 * ss(-k[:, 1] / .4)), k[:, 1]])(bd.back(q)); g.add(p_, place); g.build(); print("shred collar %.2f m, %d points" % (l, len(g.uv))); fk = dict(h=.009, rc=.007, lo=[-1.0, -.80, 1.10], hi=[1.0, .60, 2.85]); sdf = field(lay, **fk); d = Drape(g); i = g.wid[g.eid("shred", "top")]; s = np.linspace(l, 0, len(i)); T_ = at(p, s) + np.c_[0 * s, 0 * s, .006 * (1 + wave(s, .08, 6))]; T_ = outside(sdf, T_, .009); a = d.x[i].copy(); K = np.zeros(len(i))
    kw = dict(gravity=9.81, damping=3, thickness=.009, friction=.40, self_dist=.63 * h, max_push=.003, max_speed=4); remember(g, d, mem); r0 = d.rest.copy(); d.clear(sdf, .009); d.run(10, sdf, i, a, T_, K, **kw)
    d.run(40, sdf, i, T_, T_, K, **kw); d.report("shred", sdf); W = skin_weights(d.x, d.T, h, .06); names = ("robe",); T_, sdf = wear(d, W, i, T_, K, names, kw, rest=60, **fk)
    if not ROUGH: crumple(g, d, .005, .11, 9)
    d.run(40, sdf, i, T_, T_, K, plastic=6, yield_angle=.08, **kw)
    if not ROUGH: d, W = finer(g, d, W, d.rest - r0); remember(g, d, mem); crumple(g, d, .0014, .045, 3); lips(g, d, .010, .022, seed=2); kw.update(self_dist=.63 * g.h); d.run(30, sdf, i, T_, T_, K, **kw); d.report("fine", sdf)
    r = np.load(next(q for q in (OUT + "cloth_robe.npz", C_ + "cloth_robe.npz") if os.path.exists(q))); W = with_skin(d.x, d.T, W, g.h, (r["co"], r["tris"], r["W"])); finish(d, W, "shred", names); print("shred total %.1fs" % (time.time() - t0), flush=True)

# ------------------------------------------------------------------------------------------------ hood
def on_head(x, P0, P1):
    """places that ride on the skull, from one pose to another"""
    i = IX["Head"]; return np.linalg.solve(P0.A[i], (np.asarray(x, float) - P0.t[i]).T).T @ P1.A[i].T + P1.t[i]

def in_head(x, P): i = IX["Head"]; return np.linalg.solve(P.A[i], (np.asarray(x, float) - P.t[i]).T).T

def head_share(q):
    """how much of the hood turns with the skull, by place in head space: all of it from the ears up, nothing on shoulders and hump; behind, the change-over lies low on the slope and is spread over the folds there"""
    y, z = q[:, 1], q[:, 2]; z = z - .85 * np.clip(y - .03, 0, None); return ss((z - lerp(y, (-.15, 1.400), (-.02, 1.440), (.03, 1.455))) / lerp(y, (-.15, .075), (-.02, .100), (.03, .125)))

def full_head():
    """what the hood is draped over: skull and cage, wider at the ears, with a round dome above that is highest a hand's breadth behind the rim, so that the cloth does not cling"""
    x, t = head_form(); P = bod().P; q = in_head(x, P); q[:, 0] *= 1 + .13 * np.exp(-((q[:, 2] - 1.575) / .060) ** 2); m, n = 24, 48; a, b = np.meshgrid(np.linspace(0, np.pi, m), np.linspace(0, 2 * np.pi, n, endpoint=False), indexing="ij")
    e = np.stack([np.sin(a) ** .8 * np.cos(b) * .100, np.sin(a) ** .9 * np.sin(b) * .114, np.cos(a) * .137], -1).reshape(-1, 3) + (0, -.108, 1.592); i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij"); u, v = (i * n + j).ravel(), (i * n + (j + 1) % n).ravel(); T = np.concatenate([np.c_[u, v + n, v], np.c_[u, u + n, v + n]])
    i = IX["Head"]; y = np.concatenate([q, e]) @ P.A[i].T + P.t[i]; T = np.concatenate([t, solid(y, T + len(q))]).astype(np.int32); return y, T

BACK = np.array([(-.600, 2.742), (-.500, 2.705), (-.400, 2.630), (-.300, 2.555), (-.200, 2.480), (-.110, 2.400)])          # profile of the slope from the crown down to the hump, (y, z) in the stand pose
def filler():
    """a pad between the back of the skull and the hump. The cloth of the hood lies on it instead of falling into the notch behind the neck; low rolls on it start the heavy cross folds. Only a collider"""
    n, m = 60, 33; p = spline(*BACK, n=n); t = np.linspace(0, 1, n); th = np.linspace(0, np.pi, m); X = np.zeros((n, m + 1, 3)); w = lerp(t, (0, .150), (.35, .185), (.75, .225), (1, .20)) ; c = np.cos(th)
    for i in range(n):
        s = t[i] + .15 * c ** 2; roll = .017 * np.sin(2 * np.pi * (3.4 * s + .12 * np.sin(3 * c + 1)) + .6) * ss((t[i] - .10) / .15) * (1 - ss((t[i] - .85) / .15)) * (1 - .5 * c ** 2); X[i, :m] = np.c_[w[i] * np.sign(c) * np.abs(c) ** .8, 0 * c + p[i, 0], p[i, 1] - .30 * (1 - np.sin(th) ** .85) + roll]; X[i, m] = (0, p[i, 0], p[i, 1] - .32)
    x = X.reshape(-1, 3); r = m + 1; i, j = np.meshgrid(np.arange(n - 1), np.arange(r), indexing="ij"); a, b = (i * r + j).ravel(), (i * r + (j + 1) % r).ravel(); T = np.concatenate([np.c_[a, b + r, b], np.c_[a, a + r, b + r]]); e = np.arange(1, r - 1); T = np.concatenate([T, np.c_[0 * e, e, e + 1], (n - 1) * r + np.c_[0 * e, e + 1, e]])
    P = bod().P; k = head_share(in_head(x, ST)); W = np.zeros((len(x), len(NAMES))); W[:, IX["Head"]] = k; W[:, IX["Spine2"]] = 1 - k; return (x if P is ST else repose(x, W, ST, P)), T.astype(np.int32)

NAPE = [(-.385, -.045, .055, .165, .020, .026), (-.312, .050, .040, .185, .021, .024), (-.246, -.035, .045, .150, .019, .018)]          # cross folds behind the neck: y of the crest in the middle (stand pose), how far it runs askew, how far it sags, half length, half width, height
SLOPE = np.array([(-.540, 2.742), (-.440, 2.690), (-.360, 2.632), (-.280, 2.566), (-.215, 2.515)])          # line from the crown to the hump that the slope keeps, (y, z)
CREST = (-.668, .150, .015, .016)          # the one fold across the crown, falling forward: y (stand pose), half length, half width, height
def unfold(d, W, e, R, along, across):
    """draws the patch e < 1 smooth (points R; weights with it), only in the pattern direction `along`, so that spare length standing on itself in creases goes and the shape across stays. From e = .72 outwards the points hold their places"""
    from scipy.sparse.linalg import splu
    x, T, n = d.x, d.T, len(d.x); a, b = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0).T; dr, dv = across[a] - across[b], along[a] - along[b]
    c = (dv ** 2 + .03 * dr ** 2) / np.maximum(dv ** 2 + dr ** 2, 1e-12); K = _sp.coo_matrix((np.r_[c, c], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr(); G = _sp.diags(np.asarray(K.sum(1)).ravel()) - K; D = _sp.diags(1 / np.asarray(K.sum(1)).ravel()) @ G; D = D[np.unique(D[:, R].nonzero()[0])]; fix = np.setdiff1d(np.unique(D.nonzero()[1]), R)
    m = 10. ** (-8 + 9 * ss((e[R] - .72) / .50)); t = 2e-4; Y = np.c_[x, W]; Z = splu((D[:, R].T @ D[:, R] + t * G[R][:, R] + _sp.diags(m)).tocsc()).solve(np.asarray(m[:, None] * Y[R] - D[:, R].T @ (D[:, fix] @ Y[fix]) - t * (G[R][:, fix] @ Y[fix]))); y = x.copy(); y[R] = Z[:, :3]; W = W.copy(); W[R] = np.clip(Z[:, 3:], 0, None); W[W < 1e-3] = 0; return y, W / W.sum(1, keepdims=True)

def nape(g, d, W, spine):
    """behind the neck a good foot of spare length stood on itself in creases. It is drawn smooth from the crown to the collar and laid in three broad cross folds instead"""
    T, n = d.T, len(d.x); q = np.zeros((n, 2)); q[g.wid] = g.uv; k_ = spine[:, 1].argmax(); s_ = spine[k_:][::-1]; v = q[:, 1]; r = np.interp(v, s_[:, 1], s_[:, 0]) - np.abs(q[:, 0])          # r = metres of cloth across to the back seam
    e = np.maximum(r / .42, np.abs(v - 2.515) / .34); R = np.nonzero((e < 1.3) & (v > 2.1))[0]; y, W = unfold(d, W, e, R, v, r * np.sign(q[:, 0] + 1e-9))
    L = smoother(T, n); c = 1 - ss((e - .65) / .35); up = np.clip(np.interp(y[:, 1], *SLOPE.T) - y[:, 2], 0, .08) * (1 - ss((np.abs(y[:, 0]) - .05) / .14)) * c * (y[:, 1] > SLOPE[0, 0]) * (y[:, 1] < SLOPE[-1, 0])
    for _ in range(int((.022 / g.h) ** 2)): up = .4 * up + .6 * (L @ up)
    y[:, 2] += up; nr = broad(y, T, .035 / g.h); H = np.zeros(n)
    for y0, sk, sg, ln, wd, hg in NAPE: q = y[:, 0] / ln; u = (y[:, 1] - (y0 + sk * q - sg * (q * q - .25) + .008 * noise3(np.c_[y[:, 0] / .07, 0 * q + y0 * 50, 0 * q], 3))) * 1.15; H = np.maximum(H, hg * np.exp(-(np.abs(u) / (wd * (1.1 - .25 * np.clip(q, -1, 1) ** 2))) ** 2.2) * ss((1 - np.abs(q)) / .45))
    y += nr * (H * c)[:, None]; print("  nape: %d points drawn smooth, moved at most %.0f mm" % (len(R), np.linalg.norm(y - d.x, axis=1).max() * 1e3)); d.x[:] = y; return W

def broad(x, T, r):
    """normals averaged over r edges"""
    n = kit.vertex_normals(x, T); L = smoother(T, len(x))
    for _ in range(int(r ** 2)): n = L @ n
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

def crest(g, d, W, spine):
    """a hand's breadth of spare length over the skull fell forward in one drape and rolled up backwards in the next. It is drawn smooth and laid in one low fold that falls forward"""
    n = len(d.x); q = np.zeros((n, 2)); q[g.wid] = g.uv; q[:, 0] = np.abs(q[:, 0]); r, i = cKDTree(spine).query(q); s = arclen(spine)[i]; e = np.maximum(r / .27, np.abs(s - .35) / .24); R = np.nonzero(e < 1.3)[0]; y, W = unfold(d, W, e, R, s, r * np.where(d.x[:, 0] < 0, -1, 1)); nr = broad(y, d.T, .03 / g.h)
    y0, ln, wd, hg = CREST; p = y[:, 0] / ln; u = y[:, 1] - (y0 + .035 * p * p + .012 * p + .006 * noise3(np.c_[y[:, 0] / .06, 0 * p + 7, 0 * p], 3)); H = hg * np.where(u < 0, np.exp(-(np.abs(u) / (.55 * wd)) ** 2.2), np.exp(-(np.abs(u) / (2.6 * wd)) ** 1.6)) * ss((1 - np.abs(p)) / .6) * (1 - ss((e - .65) / .35))
    y += nr * H[:, None]; print("  crown: %d points drawn smooth, moved at most %.0f mm" % (len(R), np.linalg.norm(y - d.x, axis=1).max() * 1e3)); d.x[:] = y; return W

PULL = {1: [([(.50, 2.93), (.38, 2.68), (.26, 2.33)], .030, 1.0, 1), ([(.66, 2.80), (.50, 2.55), (.33, 2.25)], .034, .9, 2), ([(.36, 2.97), (.27, 2.78), (.19, 2.50)], .024, .6, 3)],          # folds drawn on both sides of the hood: from under the crown they pull forwards and down to the throat
       -1: [([(.53, 2.91), (.36, 2.64), (.24, 2.36)], .034, 1.0, 5), ([(.70, 2.74), (.53, 2.47), (.37, 2.22)], .030, .8, 6), ([(.40, 2.97), (.30, 2.84), (.20, 2.66)], .024, .7, 7)]}
def hood(h):
    t0 = time.time(); pose(B); b = bod(); lay = layers(("robe", "shred")); g = Garment(h); MH = dict(rho=.62, ku=2600, kv=2600, ks=200, B=2.0e-4); V0, V1 = 2.52, 1.83          # below V0 the cloth is slack and piles up; V1 = lower edge, tucked in on the shoulders
    # one side panel seen from his left: u = towards the back, v = world height above V0. Rim, throat (closed under the cage), lower edge, back, crown. The crown is round: no spike, the spare length lies in folds behind
    rim = spline((.10, 2.905), (.094, 2.80), (.095, 2.62), (.125, 2.42), (.20, 2.26), (.24, 2.17), n=60); thr = line((.24, 2.17), (.225, 2.085)); hem = spline((.225, 2.085), (.52, 1.975), (.95, 1.875), (1.30, 1.850), (1.47, 1.895), (1.525, 1.945), n=60); low = spline((.225, 2.085), (.52, 1.925), (.95, V1 - .01), (1.30, V1 - .030), (1.47, 1.868), (1.545, 1.918), n=60); spine = spline((.10, 2.905), (.150, 2.934), (.210, 2.957), (.280, 2.972), (.36, 2.973), (.455, 2.948), (.555, 2.895), (.655, 2.815), (.765, 2.70), (.90, 2.54), (1.08, 2.36), (1.375, 2.12), (1.545, 1.918), n=240)
    for q in (rim, spine): q[:, 1] += .070 * ss((q[:, 1] - 2.45) / .35)
    ls = arclen(spine); kc = np.searchsorted(ls, .455); crown = spine[:kc + 1][::-1]; back = spine[kc:][::-1]
    rough = lambda bites, seed: fray(notch(low, bites), .008, .06, seed)
    worn = lambda bites, seed: fray(notch(rim, bites), .006, .055, seed)          # the rim is greasy and nibbled, not hemmed
    p = torn("hood_l", [("hem", rough([(.16, .09, .035, .4), (.33, .06, .045, -.5), (.52, .13, .040, .3), (.74, .07, .050, .5), (.90, .05, .030, 0)], 61)), ("back", back), ("crown", crown), ("rim", worn([(.36, .05, .016, .4), (.71, .07, .022, -.3)], 51)), ("thr", thr)], MH, {"back", "crown", "thr"})
    q = torn("hood_l", [("hem", rough([(.22, .07, .045, -.4), (.40, .12, .035, .4), (.62, .06, .050, -.2), (.81, .10, .040, .4)], 67)), ("back", back), ("crown", crown), ("rim", worn([(.27, .06, .014, -.4), (.55, .05, .020, .3), (.84, .05, .015, .2)], 57)), ("thr", thr)], MH, p.sewn).mirror("hood_r"); q.sewn = set(p.sewn)
    # lower edge on the shoulders: throat, collar bone, shoulder, hump
    x = np.array([.0, .10, .22, .34, .42, .38, .21, 0]); y = np.array([-.455, -.440, -.365, -.250, -.110, .035, .100, .095]); R = drop_to(spline(*np.c_[x, y], n=200), lay, 6, .022); lR = arclen(R)[-1]; print("hood: lower edge %.2f on a line of %.2f, spine %.2f" % (arclen(hem)[-1], lR, ls[-1]))          # hem = where it is held, a hand above the torn edge
    k_ = spine[:, 1].argmax(); ub = lambda v: np.interp(v, spine[k_:][::-1][:, 1], spine[k_:][::-1][:, 0]); uf = lambda v: np.interp(v, np.r_[thr[::-1][:, 1], rim[::-1][1:, 1], spine[1:k_, 1]], np.r_[thr[::-1][:, 0], rim[::-1][1:, 0], spine[1:k_, 0]])
    vh = lambda u: np.interp(u, hem[:, 0], hem[:, 1])
    # where it sits: the crown seam over the skull, highest a hand's breadth behind the rim; the rim round the cage's shoulders, so that the bars stand out in front of it
    F = kit.BVH(*full_head()); C3 = np.array([(-.872, 2.684), (-.856, 2.718), (-.818, 2.747), (-.760, 2.769), (-.690, 2.780), (-.605, 2.774), (-.525, 2.742), (-.470, 2.706)]); C3 = on_head(np.c_[np.zeros(160), spline(*C3, n=160)], ST, B)
    ap = C3[0]; zr = np.linspace(ap[2], 2.36, 60); yr = np.interp(zr, [2.36, 2.50, 2.70, ap[2]], [-.570, -.612, -.642, ap[1]]); f_, _, d_ = F.rays(np.c_[np.ones(60), yr, zr], np.tile((-1., 0, 0), (60, 1)), 0, 2); arch = .172 * np.sqrt(np.clip(1 - (np.clip(zr - 2.66, 0, None) / (ap[2] - 2.66)) ** 2, 0, 1)) ** .9; R3 = np.c_[np.maximum(np.where(f_ >= 0, 1 - d_ + .016, 0), arch * (zr > 2.66)), yr, zr]; R3[0, 0] = 0; R3 = np.concatenate([R3, spline((R3[-1, 0], -2.36), (.14, -2.30), (.055, -2.275), (0, -2.27), n=20)[1:] @ np.array([[1, 0, 0], [0, 0, -1.]]) + np.c_[np.zeros(19), np.linspace(-.565, -.52, 19), np.zeros(19)]])
    def shell(f, v):
        top = ss((v - 2.68) / .36); a = f * np.pi * .95 + (1 - f) * np.radians(20); hw = .235 * (1 - .82 * top); yf = -.690; yb = -.060 - .20 * top; return np.c_[hw * np.sin(a) ** .8, (yf + yb) / 2 - (yb - yf) / 2 * np.cos(a), v - .085 * top]
    pile = lambda f, t: .034 * np.sin(np.pi * t) ** .5 * (np.sin(2 * np.pi * (2.6 * t + .35 * np.sin(5 * f + 1)) - .6) + .35)
    def place(q):
        u, v = q[:, 0], q[:, 1]; a, c = uf(v), ub(v); f = np.clip((u - a) / np.maximum(c - a, .05), 0, 1); t = np.clip((V0 - v) / (V0 - vh(u)), 0, 1); S = shell(f, np.maximum(v, V0)); E = at(R, f * lR); P = S * (1 - t[:, None]) + E * t[:, None]; o = P - (0, -.36, 0); o[:, 2] = 0; o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), .02); o = o * .8 + (0, 0, .6); m = v < V0; P = P + o * (1.25 * np.clip(vh(u) - v, 0, None))[:, None]; P = P + o * (pile(f, t) * m)[:, None] + np.array([0, 0, .035]) * (np.sin(np.pi * t) * m)[:, None]; P[m] = above(P[m], lay, .016 + .03 * np.sin(np.pi * t[m])); return P
    def folds(u, v):
        """what the wool remembers: rings round the neck, deeper behind; heavy cross folds on the slope that sag in the middle and die out towards the ears. metres"""
        a, c = uf(v), ub(v); f = np.clip((u - a) / np.maximum(c - a, .05), 0, 1); t = np.clip((V0 - .02 - v) / (V0 - vh(u)), 0, 1); k = noise3(np.c_[u / .33, v / .33, 0 * u], 5); ring = .020 * ss(t / .2) * ss((1.05 - t) / .15) * np.sin(2 * np.pi * (4.2 * t + .30 * np.sin(5 * f + 1) + .5 * k))
        r = c - u; s_ = v - .55 * np.clip(r, 0, .4) - .10 * np.sin(4 * r); cross = .024 * np.sin(2 * np.pi * (s_ / .150 + .25 * k)) * (1 - ss((r - .10) / .30)) * ss((2.93 - v) / .10) * ss((v - V0 + .10) / .12); return ring + cross
    mem = lambda n, q: np.c_[q[:, 0], -folds(q[:, 0] * (1 if n == "hood_l" else -1), q[:, 1]), q[:, 1] * .8]
    g.add(p, place); g.add(q, lambda q: place(q * (-1, 1)) * (-1, 1, 1))
    for e in ("back", "crown", "thr"): g.sew("hood_l." + e, "hood_r." + e)
    for s in "lr": g.stiffen("hood_%s.rim" % s, 4, .030); g.pucker("hood_%s.rim" % s, .94, .03, .06); g.stiffen("hood_%s.crown" % s, 2, .012)
    g.build(); print("hood", len(g.uv), flush=True); fk = dict(h=.009, rc=.007, lo=[-.80, -1.10, 1.70], hi=[.80, .55, 3.25]); sdf = field(lay + [full_head(), filler()], True, **fk); hl = resample(hem, int(arclen(hem)[-1] / h)); nk, TT, KK = [], [], []
    for k, sg in enumerate((1, -1)): m = np.nonzero(g.pid == k)[0]; j, f = np.unique(cKDTree(g.uv[m]).query(hl * (sg, 1))[1], return_index=True); nk.append(m[j]); TT.append(at(R, f / (len(hl) - 1) * lR) * (sg, 1, 1)); KK.append(np.where(f / (len(hl) - 1) < .34, 6., 0.))          # in front it only rests on the cowl: held hard there, it would crumple when the chest folds
    nk = np.concatenate(nk); TT = outside(sdf, np.concatenate(TT), .024); seat, SX, SK = [], [], []
    for n, sg in (("hood_l", 1), ("hood_r", -1)):
        for e, X, w, k in (("crown", C3, np.linspace(0, .70, 22), 12.), ("rim", R3, np.linspace(.02, .62, 26), 12.)):
            q = g.uv[g.eid(n, e)]; t = arclen(q) / arclen(q)[-1]; hi = e == "crown"; t = 1 - t if (abs(q[0, 0]) > abs(q[-1, 0]) if hi else q[0, 1] < q[-1, 1]) else t; m = np.abs(t[:, None] - w).argmin(0); seat.append(g.eid(n, e)[m]); SX.append(at(X, w * arclen(X)[-1]) * (sg, 1, 1)); SK.append(k * (1 - .97 * ss((w - .30) / .40)) if hi else np.full(len(w), k))
    seat, SX, SK = np.concatenate(seat), np.concatenate(SX), np.concatenate(SK); print("hood: crown %.2f on %.2f, rim %.2f on %.2f" % (arclen(crown)[-1], arclen(C3)[-1], arclen(rim)[-1], arclen(R3)[-1])); d = sew_up(g, sdf, np.r_[nk, seat], np.concatenate([TT, SX]), 12, memory=mem, thickness=.010); remember(g, d, mem); r0 = d.rest.copy()
    i, j = np.unique(g.wid[nk], return_index=True); T = TT[j]; K = np.concatenate(KK)[j]; pw = g.wid[seat]; pw, j = np.unique(pw, return_index=True); m = ~np.isin(pw, i); i, T, K = np.r_[i, pw[m]], np.concatenate([T, SX[j][m]]), np.r_[K, SK[j][m]]; kw = dict(gravity=9.81, damping=3, thickness=.010, friction=.45, self_dist=.63 * h, max_push=.003, max_speed=4)
    for q_ in range(1 if ROUGH else 2): d.run(30, sdf, i, T, T, K, **kw); d.report("hood %d" % q_, sdf)
    W = skin_weights(d.x, d.T, h, .06, head=head_share); names = ("robe", "shred"); more = lambda: [full_head(), filler()]
    T, sdf = wear(d, W, i, T, K, names, kw, more=more, rest=60, head=True, free=.013, **fk)
    if not ROUGH: crumple(g, d, .005, .12, 6)
    d.run(40, sdf, i, T, T, K, plastic=6, yield_angle=.08, **kw); d.report("creased", sdf)
    if not ROUGH: d, W = finer(g, d, W, d.rest - r0); remember(g, d, mem); crumple(g, d, .0014, .045, 3); kw.update(self_dist=.63 * g.h); d.run(30, sdf, i, T, T, K, **kw); d.report("fine", sdf)
    W = nape(g, d, crest(g, d, W, spine), spine)
    for n, sg in (("hood_l", 1), ("hood_r", -1)): modelled(g, d, n, lambda q, sg=sg: drawn(q * (sg, 1), PULL[sg]), .026, 6 if ROUGH else 20)
    blunt(d, h=g.h); blunt(d, .055, .006, g.h, lambda x: ss((in_head(x, ST)[:, 2] - 1.645) / .025))          # the fold over the crown is a fold, not a comb
    side = lambda x: ss((np.abs(x[:, 0]) - .06) / .04) * ss((.27 - np.abs(x[:, 0])) / .05) * ss((x[:, 1] + .56) / .05) * ss((-.33 - x[:, 1]) / .05) * ss((x[:, 2] - 2.44) / .03) * ss((2.68 - x[:, 2]) / .05)
    blunt(d, .045, .005, g.h, side)          # beside the neck the foot of the pulled folds closed to a slit that turned into a black nick in the reduced mesh
    x = finish(d, W, "hood", names, heads=(head_form,), most=.045); k = x[:, 2].argmax(); print("  standing: hood top z %.3f at y %.3f (at most 2.83)" % (x[k, 2], x[k, 1])); print("hood total %.1fs" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    todo = [a for a in sys.argv[1:] if not a.startswith("--")] or ["loin", "belt", "robe", "shred", "hood"]
    for n in todo: globals()[n](float(OPT.get("h", .022 if ROUGH else .014)))
