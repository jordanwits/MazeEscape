"""Robe, hood, shred, loincloth, belt, leg wraps, leather.

Every mark has a cause and a place: grease where he touches himself and where the chain and the cage hang, salt where he sweats, lime where he scrapes along
walls and ceilings, mud from the floor up, pale worn ridges and frayed edges where the cloth rubs.
The torn edges, seams and big folds are read from the draped cloth itself (cache/cloth_*.npz), the chain and cage from cache/iron_lo.npz.
Heights that belong to a garment are measured on that garment (`level`), rags look for a place clear of tears, a mend whose two ends no longer lie on one sound piece is
left out. Only mud (the floor) and places on his body in the bind pose (chest under the cage, hips, shoulders, hump) are world coordinates."""
from paint import *
from scipy.spatial import cKDTree
import kit
from surf import adjacency
g3 = lambda x, s: np.exp(-(np.asarray(x) / s) ** 2)
lum = lambda c: c @ np.array([.2126, .7152, .0722])
_C = {}

# ---------------------------------------------------------------- what the draped cloth knows about itself
def _spin(D, v, sig, h):
    for _ in range(max(1, int(round(4 * (sig / h) ** 2)))): v = .5 * v + .5 * (D @ v)
    return v

class Cloth:
    """one draped garment: big folds, open edges and seams, looked up for any point on it"""
    def __init__(s, name):
        q = np.load(HERE + "/cache/cloth_%s.npz" % name); s.co, s.t, s.uv, s.pt, s.pid, s.wid = (q[k] for k in ("co", "tris", "uv", "ptri", "pid", "wid")); s.names = [str(n) for n in q["names"]]; n = len(s.co)
        A, _ = adjacency(s.t, n); import scipy.sparse as sp; s.D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; s.A = A.tocsr(); s.h = float(np.median(np.linalg.norm(s.co[s.t[:, 0]] - s.co[s.t[:, 1]], axis=1))); s.B = kit.BVH(s.co, s.t); s.m = {k: _spin(s.D, s.co, k * 1e-3, s.h) for k in (14, 38)}
        e = np.concatenate([s.t[:, [0, 1]], s.t[:, [1, 2]], s.t[:, [2, 0]]]); p = np.concatenate([s.pt[:, [0, 1]], s.pt[:, [1, 2]], s.pt[:, [2, 0]]])
        def once(a, m): b = np.sort(a, 1); k = b[:, 0].astype(np.int64) * m + b[:, 1]; _, i, c = np.unique(k, return_inverse=True, return_counts=True); return c[i] == 1
        open_, cut = once(e, n), once(p, len(s.uv)); s.torn = p[open_]; s.seam = p[cut & ~open_]; s.tag = {k: q[k] for k in q.files if k.startswith("edge|")}
        s.p3 = np.zeros((len(s.uv), 3)); s.p3[s.pt.ravel()] = s.co[s.t.ravel()]; s.lo, s.hi = np.percentile(s.co[:, 2], [2, 98])
    def level(s, z, lo, hi):
        """height on this garment, written for one that reached from lo to hi: follows when it is cut shorter or longer"""
        return lo + (z - s.lo) / max(s.hi - s.lo, .05) * (hi - lo)
    def near(s, E, pid, uv, reach=.3, names=None):
        """distance in the pattern to a set of pattern edges, and the place along them"""
        d = np.full(len(uv), reach); a = np.zeros(len(uv));
        for i in range(len(s.names)):
            m = pid == i; k = E[s.pid[E[:, 0]] == i]
            if not m.any() or not len(k): continue
            f = np.linspace(0, 1, 6)[None, :, None]; ar = s.arc(k); A_ = (ar[:, :1] * (1 - f[..., 0]) + ar[:, 1:] * f[..., 0]).ravel(); Q = (s.uv[k[:, 0]][:, None] * (1 - f) + s.uv[k[:, 1]][:, None] * f).reshape(-1, 2); r, j = cKDTree(Q).query(uv[m], distance_upper_bound=reach, workers=3); d[m] = np.minimum(r, reach); a[m] = np.where(np.isfinite(r), A_[np.minimum(j, len(Q) - 1)], 0)
        return d, a
    def arc(s, k):
        """place along a set of joined edges, metres from one end, for both ends of every edge"""
        import scipy.sparse as sp; from scipy.sparse.csgraph import dijkstra, connected_components
        u, i = np.unique(k, return_inverse=True); i = i.reshape(-1, 2); l = np.linalg.norm(s.uv[k[:, 0]] - s.uv[k[:, 1]], axis=1) + 1e-9; M = sp.csr_matrix((l, (i[:, 0], i[:, 1])), (len(u), len(u))); M = M.maximum(M.T); n, c = connected_components(M, False); deg = np.diff(M.indptr); a = np.zeros(len(u))
        for q in range(n): v = np.nonzero(c == q)[0]; o = v[np.argmin(deg[v])]; d = dijkstra(M, False, o); a[v] = d[v] + 3.7 * q
        return a[i]
    def tagged(s, *w):
        k = np.zeros(len(s.uv), bool)
        for n, i in s.tag.items():
            e = n.split("|")[-1]
            if any(e == x or e.startswith(x + "_") or (x == "hole" and e.startswith(x)) for x in w): k[i] = True
        E = np.concatenate([s.torn, s.seam]); return E[k[E].all(1)]
    def look(s, X, m):
        """fields for the texels m: pid, r1 r2 = height over the cloth's mean course (m, + = ridge), f1 f2 = the same against this garment's usual fold, ao without the bake's specks, de / ds = distance to the nearest torn edge / seam"""
        P, N = X["P"][m], X["N"][m]; t, b, _ = s.B.closest(P); T = s.t[t]; g = lambda v: np.einsum("nk,nk...->n...", b, v[T]); o = dict(pid=s.pid[s.pt[t, 0]]); j = b.argmax(1); vi = T[np.arange(len(T)), j]; w = np.bincount(vi, minlength=len(s.co)); a = np.bincount(vi, X["ao"][m], len(s.co)) / np.maximum(w, 1); a[w == 0] = np.nan
        for _ in range(30):
            z = np.isnan(a)
            if not z.any(): break
            y = np.where(z, 0, a); c = s.A @ (~z).astype(float); a = np.where(z & (c > 0), (s.A @ y) / np.maximum(c, 1), a)
        a = np.nan_to_num(a, nan=1.0); ip, ix = s.A.indptr, s.A.indices; ok = np.diff(ip) > 0
        def ext(v, f): r = v.copy(); r[ok] = f(v[ok], f.reduceat(v[ix], ip[:-1][ok])); return r
        for _ in range(5): a = ext(a, np.maximum)          # close specks smaller than about 6 cm
        for _ in range(5): a = ext(a, np.minimum)
        o["ao"] = g(_spin(s.D, a, .010, s.h)); o["r1"] = ((P - g(s.m[14])) * N).sum(1); o["r2"] = ((P - g(s.m[38])) * N).sum(1); q8 = lambda v: np.percentile(np.abs(v), 80); o["f2"] = o["r2"] / (.011 * max(1, q8(o["r2"]) / .0140)); o["f1"] = o["r1"] / (.004 * max(1, q8(o["r1"]) / .0050))          # deeper folds must not paint harder stripes
        uv = X["uv"][m]; on = np.einsum("nk,nkj->nj", b, s.uv[s.pt[t]]); o["off"] = np.linalg.norm(uv - on, axis=1); o["de"], o["ae"] = s.near(s.torn, o["pid"], on); o["de"] = np.maximum(o["de"] - 4 * np.maximum(o["off"] - .0004, 0), 0); o["ds"], o["as"] = s.near(s.seam, o["pid"], uv); return o

def cloth(name):
    if name not in _C: _C[name] = Cloth(name)
    return _C[name]
def iron_dist(P, pre, reach=.12):
    """distance to the iron whose name starts with pre"""
    if pre not in _C:
        d = np.load(HERE + "/cache/iron_lo.npz"); i = [k for k, n in enumerate(d["names"]) if str(n).startswith(pre)]; t = d["tris"][np.isin(d["part"][d["tris"][:, 0]], i)]; x = d["co"].astype(float); q = x[t]; w = np.random.default_rng(1).dirichlet((1, 1, 1), 5); _C[pre] = None if not len(t) else (kit.BVH(x, t), x, t, cKDTree(np.concatenate([q.reshape(-1, 3), np.einsum("kj,tjc->tkc", w, q).reshape(-1, 3)])))
    if _C[pre] is None: return np.full(len(P), reach)
    B, x, t, K = _C[pre]; r, _ = K.query(P, distance_upper_bound=reach + .01, workers=3); m = np.isfinite(r); o = np.full(len(P), reach)
    if m.any(): i, b, _ = B.closest(P[m]); o[m] = np.minimum(np.linalg.norm(P[m] - np.einsum("nk,nkj->nj", b, x[t[i]]), axis=1), reach)
    return o

def bend(P, N, r=(.0045, .012), cap=90):
    """curvature like k1 / k2 (1/m, + = bulge), but from the neighbours in space: no step where two islands of the map meet"""
    T = cKDTree(P); d = T.query(P[:: max(1, len(P) // 4000)], 9, workers=3)[0][:, 1:]; h = np.median(d.mean(1)); o = []
    for q in r:
        k = int(np.clip(3.6 * (q * 1.6 / h) ** 2 / 2, 9, cap)); a = np.empty(len(P))
        for i in range(0, len(P), 60000): e, j = T.query(P[i:i + 60000], k, workers=3); w = np.exp(-(e / q) ** 2 / 2); w /= w.sum(1, keepdims=True); a[i:i + 60000] = ((P[i:i + 60000] - np.einsum("nk,nkj->nj", w, P[j])) * N[i:i + 60000]).sum(1) * 2 / q ** 2
        o.append(a)
    return o
def rim_fade(uv, pi, w=.03):
    """0 at the first and last thread of a wound strip or tube, where the pattern starts again"""
    o = np.ones(len(uv))
    for i in np.unique(pi): m = pi == i; u = uv[m]; lo, hi = u.min(0), u.max(0); o[m] = ss(np.minimum(u[:, 0] - lo[0], hi[0] - u[:, 0]) / w)
    return o

# ---------------------------------------------------------------- cloth as a material
def ridged(p, oct=3, seed=0): return 1 - 2 * np.abs(fbm(p, oct, seed) * 1.6)          # -..1, sharp crests: creases of crumpled cloth
def weave(uv, mm, per=.0066, twill=False, seed=0):
    """woven threads: relief -1..1 (fades out where the map is too coarse to hold it) and slubs, the uneven thickness of hand-spun yarn"""
    q = uv + .0016 * np.stack([fbm(np.c_[uv * 22, uv[:, :1] * 0 + k], 2, seed + k) for k in (0, 1)], 1); a, b = q[:, 0] * 2 * np.pi / per, q[:, 1] * 2 * np.pi / per; k = np.clip((per / mm - 1.9) / 1.1, 0, 1)
    w = np.sin(a + b) * .8 + .2 * np.sin(a - b) if twill else np.sin(a) * np.sin(b); z = uv[:, :1] * 0 + seed * 3.1; s = noise3(np.c_[q[:, :1] * 130, q[:, 1:] * 36, z], seed + 3) + noise3(np.c_[q[:, :1] * 36, q[:, 1:] * 130, z + 7], seed + 4); return w * k, s * .7

def stitches(sd, al, pitch, length, width, seed, lean=.35):
    """a row of crude stitches across a line: sd = distance across it (signed), al = place along it. Returns cover 0..1 and height"""
    i = np.floor(al / pitch); r = np.random.default_rng(seed).random((997, 3)); j = r[(i.astype(int) % 997)]; x = (al / pitch - i - .5 + .22 * (j[:, 0] - .5)) * pitch; x = x - (lean + .7 * (j[:, 1] - .5)) * sd; L = length * (.75 + .5 * j[:, 2]) / 2; k = ss((width - np.abs(x)) / (width * .7) + .3) * ss((L - np.abs(sd)) / .0015); return k * (j[:, 2] > .07), k

class Patch:
    """a rag sewn on: centre given as a place on the body, size in metres, turned by deg"""
    def __init__(s, P0, size, deg, col, seed, per=.0075): s.P0, s.size, s.deg, s.col, s.seed, s.per = np.array(P0, float), size, deg, np.asarray(col), seed, per
    def place(s, G):
        """where on the pattern it goes: the wished place, or one close by where no tear or rim runs through the rag. None = the cloth is too ragged there"""
        if getattr(s, "at", (None,))[0] is not G:
            t, b, _ = G.B.closest(s.P0[None]); i = G.pt[t[0]]; c = [b[0] @ G.uv[i]]; k = [G.pid[i[0]]]; o = [0.]; need = min(s.size) / 2 + .01; d = np.linalg.norm(G.p3 - s.P0, axis=1); v = np.nonzero(d < d.min() + .16)[0]; v = v[:: max(1, len(v) // 1500)]
            c = np.concatenate([c, G.uv[v]]); k = np.r_[k, G.pid[v]]; o = np.r_[o, d[v] - d.min()]; e, _ = G.near(G.torn, k, c, .4); j = np.argmin(o + 1.6 * np.maximum(need - e, 0)); s.at = (G, None if e[j] < .45 * need or d.min() > .25 else (c[j], k[j]))
        return s.at[1]
    def frame(s, G, uv, pid):
        w = s.place(G)
        if w is None: return np.full((len(uv), 2), 9.)
        c, k = w; a = np.radians(s.deg); q = (uv - c) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); q[pid != k] = 9; return q
    def sew(s, G, uv, pid):
        """signed distance (+ inside), place along the rim, local coordinates"""
        q = s.frame(G, uv, pid); w = .006 * np.stack([fbm(np.c_[q * 9, q[:, :1] * 0 + s.seed + k], 3, s.seed + k) for k in (0, 1)], 1) * 2; p = q + w; h = np.array(s.size) / 2; h = h * (1 + .10 * np.sign(p[:, ::-1]) * np.array([1, -.7]) * np.clip(np.abs(p[:, ::-1]) / h[::-1], 0, 1)); d = np.abs(p) - h; sd = -(np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)); al = np.where(d[:, 0] > d[:, 1], p[:, 1] + 1.0 + (p[:, 0] > 0) * 2, p[:, 0] + 5.0 + (p[:, 1] > 0) * 2); return sd, al, q

def crumple(P, seed, big=1.0):
    """creases the drape is too coarse to have: pressed in by years of sleeping in it. Metres, and the crests 0..1"""
    Q = P + .010 * np.stack([fbm(P * 14, 2, seed + k) for k in range(3)], 1); a = ridged(Q * np.array([13, 13, 8]), 2, seed + 3); b = fbm(Q * np.array([38, 38, 24]), 2, seed + 4); m = ss(org(P, 3.1, seed + 8, 3) * 2.2 + .55); return big * (.0016 * a * m + .0007 * b) , ss((a - .45) / .5) * m

def tide(t, up=.004, down=.030): return ss(t / up + .5) * np.exp(-np.maximum(t, 0) / down)          # t = metres below the line
def mud(P, z, seed):
    """mud soaked up from the floor: cover 0..1 of dried clay, damp band above it, spray above that; z = height that counts"""
    f = .12 * fbm(P * np.array([5, 5, 2.]), 3, seed) + .030 * noise3(P * np.array([26, 26, 5.]), seed + 1) + .018 * noise3(P * np.array([80, 80, 12.]), seed + 2); a = ss((.67 + f - z) / .17); b = ss((.72 + 1.2 * f - z) / .05); r = tide(.72 + 1.2 * f - z, .007, .026) + .55 * tide(.87 + 1.4 * f - z, .008, .020); return a, b, r

# ---------------------------------------------------------------- the robe, the hood and the shred
WOOL = lin(47, 45, 44); RUSTY = lin(54, 47, 42); FADED = lin(76, 69, 63); GREASE = lin(32, 30, 29); BLACK = lin(27, 26, 25.5); DUST = lin(84, 77, 70); LIME = lin(104, 99, 93); CLAY = lin(107, 96, 83); RUST = lin(84, 58, 42); SALT = lin(98, 94, 88); YARN = lin(118, 107, 92); WORN = lin(79, 75.5, 69)
PATCH_ROBE = [Patch((.17, .33, 1.52), (.26, .33), 6, lin(84, 79, 71), 11), Patch((-.27, .30, 1.22), (.19, .22), -9, lin(56, 55, 54), 12), Patch((-.24, -.45, 2.02), (.17, .15), 14, lin(68, 63, 56), 13), Patch((.42, -.28, 1.35), (.14, .24), -5, lin(62, 59, 56), 14)]
PATCH_HOOD = [Patch((-.27, -.35, 2.72), (.15, .19), 24, lin(64, 61, 56), 21)]
grey = lambda c, k: c + (lum(c)[:, None] - c) * np.reshape(k, (-1, 1) if np.ndim(k) else ())

def knee(c, a, k):
    """what is brighter than a goes on growing only k times as fast"""
    l = np.maximum(lum(c), 1e-5); return c * (np.where(l > a, a + k * (l - a), l) / l)[:, None]

def quiet(P, seed, mm, amp):
    """brightness factor with soft large shapes: about 40 cm, 15 cm and 4 cm"""
    Q = P * np.array([1, 1, .75]); return np.exp(amp * (1.5 * np.clip(org(Q, 1.9, seed, 4), -.4, .4) + .8 * np.clip(org(Q, 6.0, seed + 3, 5), -.5, .5) + .25 * fbm(P * 26, 3, seed + 6)))

def wool(X, m, name, base, faded, seed, old=0., per=.0066, twill=True, brown=.45, calm=0., lively=1.):
    """calm(P, F) 0..1: where grease, wear or damp have evened out the folds"""
    G = cloth(name); F = G.look(X, m); P, N, uv, mm = X["P"][m], X["N"][m], X["uv"][m], X["mm"]; n = len(P); pid = F["pid"]; ao = F["ao"]; r2, r1 = F["f2"], F["f1"]; ridge = ss(.5 + .5 * r2) * .6 + .4 * ss(.5 + .5 * r1); up = ss((N[:, 2] - .15) / .6); z = P[:, 2]
    # the dye: black, uneven after decades, every panel from another length of cloth, rusty in a few large places
    c = np.tile(base, (n, 1)) * np.array([1., .88, 1.10, .95])[pid % 4][:, None]; c = mix(c, RUSTY, brown * ss((org(P * np.array([1, 1, .55]), 2.6, seed, 5) - .06) / .30)); c = c * quiet(P, seed + 15, mm, lively)[:, None]; r = np.full(n, .90); h = np.zeros(n); hc, crest = crumple(P, seed + 40); h += hc
    # folds: a pleat rubs pale and gathers dirt only here and there along its length, many never do. Brightness alone, no other hue; at most 1.5 : 1
    k = calm(P, F) if callable(calm) else np.full(n, calm); live = ss((noise3(P * np.array([8.5, 8.5, 3.8]), seed + 31) + .10) / .34) * (1 - k); c = c * np.exp(live * (.20 * np.clip(r2, -1, 1) + .05 * np.clip(r1, -1, 1)))[:, None]; valley = live * np.clip(ss(-.2 - r2) * .5 + .5 * ss((.62 - ao) / .5), 0, 1)
    # places where the nap is gone and only threads are left; crests of small creases
    bare = ss((org(P, 4.2, seed + 9, 5) - .16 + .22 * old) / .22) * (1 - k); w = np.clip(.12 * crest * ss(fbm(P * 9, 2, seed + 5) * 2 + .2) + .30 * bare, 0, 1); c = mix(c, faded, w)
    S = dict(P=P, N=N, uv=uv, ridge=ridge, valley=valley, up=up, z=z, crest=crest, bare=bare, w=w, n=n, mm=mm, live=live); S["wv"], S["sl"] = weave(uv, mm, per, twill, seed); return G, F, c, r, h, S

def finish(G, F, c, r, h, S, seed, fray=lin(90, 81, 70), pull=1.0, contrast=1.0, wide=.030, fuzz=1.):
    """threads, torn edges, seams: what every piece of cloth has. wide = how far a torn edge has bleached"""
    uv, mm, n = S["uv"], S["mm"], S["n"]; de, ds = F["de"], F["ds"]; w, sl = S["wv"], S["sl"]; j = fbm(np.c_[uv * 30, uv[:, :1] * 0 + seed], 3, seed + 1); e = ss((wide + wide * j - de) / (.87 * wide)) * pull; e2 = ss((.007 + .006 * j - de) / .006) * pull
    # at a tear the cross threads fall out and the long ones hang loose and bleach
    loose = noise3(np.c_[uv[:, 0] * 150, uv[:, 1] * 34, uv[:, 0] * 0 + 3], seed + 2) + .7 * noise3(np.c_[uv[:, 0] * 34, uv[:, 1] * 150, uv[:, 0] * 0 + 9], seed + 3) + .8 * fbm(np.c_[uv * 55, uv[:, :1] * 0 + 5], 3, seed + 4); c = mix(c, fray, np.clip(e * (.40 + .75 * loose) + .60 * e2, 0, .90)); h += e * .0003 * loose
    # seams: a groove, puckers, crude overcast thread
    if len(G.seam): al = F["as"]; pk = np.sin(al * 2 * np.pi / .021 + 3 * fbm(np.c_[al * 6, al * 0, al * 0 + seed], 2, seed)); q = g3(ds, .0032); c = c * (1 - .55 * q)[:, None]; h += -.0016 * q + .0008 * pk * g3(ds, .016); k, hh = stitches(np.where(uv[:, 0] > 0, ds, -ds), al, .019, .017, .0017, seed + 5); k = k * (fbm(np.c_[al * 3, al * 0, al * 0 + 5], 2, seed) > -.12); c = mix(c, YARN * .55, .8 * k); h += .0009 * k
    # lint, hair and straw caught in the felt; pills
    li = np.maximum.reduce([ss((scratch(S["P"], d, seed + 50 + 7 * i, 330., 30.) - .74) / .22) for i, d in enumerate(((.2, .3, 1), (1, .2, .4), (.8, -.3, -.7)))]) * ss(org(S["P"], 4, seed + 60) * 2.4 + .15); c = c + fuzz * .012 * (li * np.clip(1 - e, 0, 1))[:, None] * np.array([1.08, 1., .88])
    felt = np.clip(.95 + 1.3 * org(S["P"], 5, seed + 61, 3), .5, 1.4); t = S.get("bare", 0) * .5 + e * .5 + .5; c = c * np.clip(1 + contrast * (.26 * w * t + .13 * sl * t + felt * (.36 * fbm(S["P"] * 130, 3, seed + 7) + .22 * fbm(S["P"] * 46, 3, seed + 12))), .5, 1.6)[:, None]; h += (.00034 * w * t + .00022 * sl) * (1 - .5 * S.get("caked", 0)); pill, _ = splat(S["P"], seed + 8, .017, .45, .0012, .0035, 2.5, .6); c = c * (1 + .50 * pill * (1 - e))[:, None]; h += .0008 * pill + felt * .00042 * fbm(S["P"] * 170, 3, seed + 9)
    return c, np.clip(r + .03 * w, .3, .98), h * ss((de - .0012) / .006)

def put_patches(G, F, c, r, h, S, L):
    A = (c, r, h, S); S["rag"] = np.zeros(len(c))
    for p in L:
        q = p.frame(G, A[3]["uv"], F["pid"]); at = np.nonzero((np.abs(q) < np.array(p.size) * .62 + .03).all(1))[0]          # only what lies under and beside the rag
        if not len(at): continue
        c, r, h = (a[at] for a in A[:3]); S = {k: (v[at] if isinstance(v, np.ndarray) else v) for k, v in A[3].items()}; S["n"] = len(at); sd, al, q = p.sew(G, S["uv"], F["pid"][at]); i = ss(sd / .002 + .5); A[3]["rag"][at] = np.maximum(A[3]["rag"][at], i)
        w, sl = weave(q, S["mm"], p.per, False, p.seed); d = p.col * np.ones((S["n"], 1)) * (1 + .7 * np.clip(org(S["P"], 11, p.seed), -.5, .6) + .22 * w + .15 * sl)[:, None]; d = mix(d, GREASE, .35 * S["valley"] + .35 * ss(org(S["P"], 5, p.seed + 1) * 2)); d = mix(d, FADED, .15 * S["ridge"] * i); rim = ss((.012 - sd) / .006) * i; d = mix(d, YARN * .6, .35 * rim)
        out = ss((.010 + sd) / .010) * (1 - i); c = c * (1 - .55 * out)[:, None]; c = c + (d - c) * i[:, None]; r = r + (.93 - r) * i; h += i * .0014 + rim * .0007 + i * (.0004 * w) + .0006 * np.sin(al * 2 * np.pi / .024) * g3(sd, .012); k, hh = stitches(sd - .004, al, .024, .022, .0021, p.seed + 3, .3); c = c * (1 - .5 * g3(sd - .004, .010) * (hh > .02) * (1 - k))[:, None]; c = mix(c, YARN * .85, .85 * k); h = h + .0011 * k; A[0][at], A[1][at], A[2][at] = c, r, h
    return A[:3]

def mend(G, F, c, r, h, S, L):
    """tears somebody pulled together with string: two places on the body for the ends"""
    for i, (a, b) in enumerate(L):
        f = [(G.uv[G.pt[t[0]]].T @ w[0], G.pid[G.pt[t[0], 0]], np.linalg.norm(w[0] @ G.co[G.t[t[0]]] - p)) for p, (t, w, _) in ((p, G.B.closest(np.array([p], float))) for p in (a, b))]; e = [q[0] for q in f]; k = f[0][1]; d = e[1] - e[0]; L_ = np.linalg.norm(d); far = np.linalg.norm(np.subtract(a, b))
        if f[1][1] != k or max(f[0][2], f[1][2]) > .10 or not .55 * far < L_ < 1.6 * far: continue          # no sound piece of cloth there any more
        d = d / L_; q = S["uv"] - e[0]; x = q @ d; y = q @ np.array([-d[1], d[0]]); at = np.nonzero((F["pid"] == k) & (x > -.02) & (x < L_ + .02) & (np.abs(y) < .05))[0]
        if not len(at): continue
        x, y = x[at], y[at]; y = y + .006 * noise3(np.c_[x * 22, x * 0, x * 0 + i], 70 + i) + .003 * noise3(np.c_[x * 70, x * 0, x * 0 + i], 71 + i); w = .0045 * np.clip(np.sin(np.pi * np.clip(x / L_, 0, 1)), 0, 1) ** .5; sl = ss((w - np.abs(y)) / .0018 + .5) * (w > .0008); C = c[at]; C = mix(C, FADED, .45 * g3(y, .011) * (w > .0008)); C = mix(C, GREASE * .45, .92 * sl); k_, hh = stitches(y, x, .017, .030, .0020, 90 + i, .55); k_ = k_ * (x > .004) * (x < L_ - .004); C = mix(C, YARN * .75, .88 * k_); c[at] = C; h[at] += -.0016 * sl + .0009 * np.sin(x * 2 * np.pi / .017) * g3(y, .014) + .0012 * k_
    return c, r, h

def chain_print(X, m, c, r, h, S, seed, much=1.0, wide=.085):
    """years of greasy iron on the same place: dark band, rust in the shape of the links, runs below them"""
    P = S["P"]; d = iron_dist(P, "chain"); d = np.minimum(d, iron_dist(P, "ring")); o = org(P, 9, seed); k = ss((wide + .06 * o - d) / .075) * much; c = mix(c, GREASE, .80 * k); r = r - .16 * k; t = 1.15 * ss((.015 + .006 * o - d) / .008); g = iron_dist(P + np.array([0, 0, .034]), "chain"); t = np.maximum(t * (.72 + o), .7 * ss((.013 + .008 * o - g) / .008)) * much; run = 0
    for i, dz in enumerate((.05, .09, .14, .20)): run = np.maximum(run, (1 - .2 * i) * ss((.026 - iron_dist(P + np.array([0, 0, dz]), "chain")) / .022))
    run = run * ss((noise3(P * np.array([75, 75, 4.]), seed + 2) + .6 * noise3(P * np.array([30, 30, 3.]), seed + 3) - .15) / .4) * much; c = mix(c, RUST, np.clip(.62 * t + .34 * run, 0, .75) * (.6 + .4 * ss(fbm(P * 40, 3, seed + 5) + .4))); return c, r + .10 * t, h, k

def robe(X, mm):
    n = len(X["P"]); X["mm"] = mm; O = dict(col=np.zeros((n, 3)), rough=np.zeros(n), h=np.zeros(n)); nm = X["name"][X["pi"]]
    for p, f in (("robe", _robe), ("hood", _hood), ("shred", _shred)):
        m = nm == p
        if m.any(): c, r, h = f(X, m); O["col"][m] = np.clip(c, .0062, .115); O["rough"][m] = r; O["h"][m] = h
    return dict(metal=0., shade=0., **O)

def blot(P, at, size, seed, edge=.6):
    """one worn or stained place on the back or a side: at = (x, z), size = half width and height. 1 in the middle, 0 at the lobed border"""
    q = 1 - np.sqrt(((P[:, 0] - at[0]) / size[0]) ** 2 + ((P[:, 2] - at[1]) / size[1]) ** 2); return q + edge * org(P * np.array([1, 1, .85]), 5.0, seed, 5) * 1.6

WET = ((0., 2.04), (.36, .34))                      # sweat between the shoulder blades: middle (x, z), half size
BALD = [((-.12, 1.58), (.23, .25), 71), ((.33, 1.74), (.085, .13), 72), ((-.36, 1.90), (.07, .10), 73), ((.36, 1.22), (.08, .11), 74)]
def _robe_zones(P):
    back = ss((P[:, 1] - .02) / .12); x, z = P[:, 0], cloth("robe").level(P[:, 2], .626, 2.532)
    wet = 1 - np.sqrt(((x - WET[0][0]) / WET[1][0]) ** 2 + ((z - WET[0][1]) / WET[1][1]) ** 2) * back - 3 * (1 - back) + .60 * org(P * np.array([1, 1, .7]), 3.6, 23, 4); pits = 1 - np.sqrt(((np.abs(x) - .50) / .16) ** 2 + ((z - 2.02) / .22) ** 2) + .5 * org(P, 7, 24); wet = np.maximum(wet, pits)
    bald = np.max([blot(P, a, s, k) * back - 2 * (1 - back) for a, s, k in BALD], axis=0); damp = ss((1.24 - z + .34 * org(P * np.array([1, 1, .5]), 4, 37)) / .16); return back, wet, bald, damp
def _robe_calm(P, F):
    _, wet, bald, damp = _robe_zones(P); return np.clip(np.maximum.reduce([ss((wet + .10) / .3), ss((bald + .25) / .4), damp]), 0, 1)

def _robe(X, m):
    s = 21; G, F, c, r, h, S = wool(X, m, "robe", WOOL, FADED, s, brown=.42, calm=_robe_calm); P, N, z = S["P"], S["N"], S["z"]; x = P[:, 0]; back, wet, bald, damp = _robe_zones(P); front = 1 - back; valley = S["valley"]
    late = [((.27, -.42, 2.12), (.35, -.36, 1.84)), ((-.13, .33, 1.86), (-.20, .33, 1.64)), ((.33, .28, 1.30), (.36, .27, 1.10)), ((-.50, -.22, 2.20), (-.60, -.14, 2.02))]
    c = mix(c, GREASE, .30 * valley)
    # sweat: dark and stiff inside, broken rims of salt where it dried
    k = ss(wet / .18); c = mix(c, GREASE * .95, .74 * k); r = r - .05 * k; rim = .8 * g3(wet - .02, .085) + .5 * g3(wet - .36, .07) + .4 * g3(wet - .66, .06); c = mix(c, SALT, np.clip(.26 * rim * ss(fbm(P * 9, 4, s + 4) * 2.4 + .20), 0, .3))
    # the lower third never dries: black with damp down to the mud
    c = mix(c, GREASE * 1.05, .66 * damp); r = r - .05 * damp
    # the bulge of the back rubs along the walls all day: one big bald place and a few small ones, moth-eaten at the border
    k = ss((bald + .22) / .85); e = .52 + .95 * fbm(P * 30, 4, s + 5) + .45 * fbm(P * 90, 3, s + 26) - .12 * S["wv"]; k = .34 * k + .66 * ss((1.05 * k - e) / .42) * ss(k / .15); c = mix(c, WORN * np.clip(1 + 1.1 * org(P, 8, s + 25), .60, 1.25)[:, None], .88 * k); S["bare"] = np.maximum(S["bare"], k); r = r + .03 * k
    c, r, h = put_patches(G, F, c, r, h, S, PATCH_ROBE)
    # food, spit and breath under the cage
    q = 1 - np.sqrt((x / .19) ** 2 + ((z - 2.12) / .36) ** 2) - 3 * back + .6 * org(P * np.array([1, 1, .45]), 8, s + 6); k = ss(q / .25); c = mix(c, GREASE, .7 * k); r = r - .20 * k; c = mix(c, SALT * .7, .4 * k * ss((noise3(P * np.array([60, 60, 14.]), s + 7) + .5 * fbm(P * 20, 2, s) - .30) / .22))
    # hands wiped on the hips and thighs
    q = g3((np.abs(x) - .44) / .20, 1) * g3((z - 1.32) / .24, 1) * 1.5 - .75 + .9 * org(P * np.array([1, 1, .35]), 7, s + 8); k = ss(q / .25); c = mix(c, GREASE, .7 * k); r = r - .18 * k
    # shoulders: grease of the yoke, then a little lime from the low vaults on what sticks out
    k = np.clip(ss((z - 2.36) / .16) * (.7 + .8 * org(P, 6, s + 9)), 0, 1); c = mix(c, GREASE, .55 * k); r = r - .14 * k; c = lime(c, P, S, .95 * ss((np.abs(x) - .50) / .14) * ss((z - 1.9) / .3), s + 10, much=.50)
    c, r, h, _ = chain_print(X, m, c, r, h, S, s + 12)
    # mould in the damp lower back
    k = ss((org(P, 7, s + 13) - .18) / .16) * g3((z - 1.05) / .25, 1) * ss(fbm(P * 70, 2, s) + .5); c = mix(c, lin(74, 76, 69), .24 * k)
    c, r, h = floor_dirt(G, F, c, r, h, S, s + 14); c, r, h = mend(G, F, c, r, h, S, late); c, r, h = finish(G, F, c, r, h, S, s)
    # away from hems and tears the big areas stay black: what wear and dust lift out of it is held down. Nothing in the bald places is as pale as the sewn-on rag
    l = lum(c); k = (1 - S["rag"]) * ss((F["de"] - .04) / .06) * ss((z - .80) / .2) * (1 - ss((bald + .3) / .2)); c = c * (1 - k + k * np.where(l > .034, .034 + .55 * (l - .034), l) / l)[:, None]; l = lum(c); k = ss((bald + .3) / .2) * (1 - S["rag"]) * ss((F["de"] - .03) / .03); c = c * (1 - k + k * np.where(l > .052, .052 + .42 * (l - .052), l) / l)[:, None]; return shadow(c, F, .45), r, h

def scratch(P, along, seed, fine=190., long_=26.):
    """thin scrapes, all roughly one way, a few centimetres long"""
    d = np.asarray(along, float); d = d / np.linalg.norm(d); u = np.cross(d, (.3, .5, .8)); u /= np.linalg.norm(u); v = np.cross(d, u); Q = P + .012 * np.stack([noise3(P * 7, seed + k) for k in (1, 2, 3)], 1); return noise3(np.stack([Q @ u * fine, Q @ v * fine, Q @ d * long_], 1), seed) + .6 * noise3(np.stack([Q @ u * fine * .45, Q @ v * fine * .45, Q @ d * long_ * .7], 1), seed + 5)

def lime(c, P, S, where, seed, ways=((1, .2, .35), (.25, .3, 1)), much=.9):
    """plaster and mortar off the vaults and walls: powdery patches where he leans and scrapes, with the scratches that made them"""
    o = org(P * np.array([1, 1, .8]), 2.9, seed, 5); a = ss((o - .10 + .20 * (where - 1) + .15 * fbm(P * 22, 3, seed + 2)) / .26) * np.clip(where, 0, 1); powder = ss(fbm(P * 24, 3, seed + 1) * 1.6 + .40 + .15 * S["sl"] + .22 * S["wv"]); k = a * (.14 + .46 * powder)
    for i, w in enumerate(ways): k = np.maximum(k, .46 * (.75 + .5 * S["wv"] + .2 * S["sl"]) * ss((scratch(P, w, seed + 20 + 9 * i, 230.) - .30) / .60) * ss((o - .04 + .55 * fbm(P * 5, 2, seed + 4 + i)) / .22) * np.clip(where, 0, 1))
    return mix(c, LIME, much * k)

def floor_dirt(G, F, c, r, h, S, seed, zh=None):
    P, z = S["P"], S["z"]; dh, _ = G.near(G.tagged("hem"), F["pid"], S["uv"], .5); zz = np.minimum(z, .52 + 1.9 * dh + .30 * ss((z - 1.0) / .3)); a, b, rim = mud(P, zz, seed); dry = ss(fbm(P * 26, 4, seed + 4) * 1.5 + .45); c = mix(c, GREASE * .85, .80 * b); r = r - .03 * b; c = mix(c, CLAY * .7, .38 * rim * (.25 + .75 * dry)); c = mix(c, CLAY, a * (.18 + .62 * dry * ss(org(P, 6, seed + 9) * 1.6 + .70))); S["caked"] = a * dry; h += .0011 * a * dry * (1 + fbm(P * 90, 2, seed + 5)); r = r + .06 * a
    s1, q = splat(P * np.array([1, 1, .6]), seed + 6, .040, .8, .0014, .012, 3.0, .3); k = s1 * ss((1.24 - zz + .25 * fbm(P * 3, 2, seed + 7)) / .55) * (q > .25); c = mix(c, CLAY * .62, .55 * k); h += .0007 * k; return c, r, h

def shadow(c, F, k): return c * (1 - k * (1 - np.clip(F["ao"] * 1.12, 0, 1)) ** 1.1)[:, None]

def rim_of(G):
    """the edge round the face; without its tag: the open edge in the front half of the hood, above the throat"""
    E = G.tagged("rim")
    if len(E): return E
    p = G.p3[G.torn].mean(1); return G.torn[(p[:, 1] < np.median(G.co[:, 1])) & (p[:, 2] > np.median(G.co[:, 2]) - .10)]

def _hood(X, m):
    s = 61; G = cloth("hood"); calm = lambda P, F: np.full(len(P), .35)
    G, F, c, r, h, S = wool(X, m, "hood", lin(50, 46.5, 43.5), lin(66, 61, 56), s, brown=.35, calm=calm, lively=1.0); P, N, z = S["P"], S["N"], S["z"]; c, r, h = put_patches(G, F, c, r, h, S, PATCH_HOOD); c = mix(c, GREASE, .45 * S["valley"]); dr, _ = G.near(rim_of(G), F["pid"], S["uv"], .4); dc, ac = G.near(G.tagged("crown"), F["pid"], S["uv"], .3); o = org(P, 8, s + 1)
    # the crease over the crown, folded and unfolded for decades: here the black has gone brown
    k = ss((.030 + .035 * fbm(np.c_[ac * 9, ac * 0, ac * 0 + 3], 3, s + 20) - dc) / .028) * ss((dr - .16) / .10); c = mix(c, lin(76, 62, 49) * np.clip(1 + .5 * fbm(P * 45, 3, s + 21), .7, 1.3)[:, None], .55 * k)
    # the back of the neck and what lies on the shoulders: soaked and never dry
    k = ss((org(P * np.array([1, 1, 1.5]), 5, s + 9) + .10 + .5 * g3((z - 2.52) / .12, 1) * ss((P[:, 1] + .12) / .1)) / .22) * ss((2.72 - z) / .1); c = mix(c, GREASE * 1.05, .55 * k); r = r - .06 * k
    # sweat of the skull
    q = .55 - np.abs(P[:, 0]) / .30 - np.abs(z - 2.80) / .17 + .55 * org(P, 4.5, s + 4, 4); c = mix(c, GREASE, .45 * ss(q / .2)); c = mix(c, SALT, .16 * (g3(q, .12) + .4 * g3(q - .34, .09)) * ss(fbm(P * 17, 3, s + 5) * 1.6 + .4))
    # the point scrapes along the vaults; dust settles on the folds lying on the shoulders
    top = ss((z - G.hi + .077) / .10); c = lime(c, P, S, 1.0 * top + .55 * ss((P[:, 1] - .02) / .12) * ss((2.62 - z) / .1), s + 6, ((.2, 1, .3), (1, .3, .1)), much=.24); k = S["up"] * ss((2.62 - z) / .1) * ss(fbm(P * 11, 3, s + 7) * 1.4 + .4); c = mix(c, DUST, .26 * k)
    c, r, h, _ = chain_print(X, m, c, r, h, S, s + 8, ss((2.62 - z) / .08))
    # the rim: decades of hands, breath and the iron behind it. Black, not shiny: the grease has taken up soot and dust. It frames the face, from inside as well
    k = ss((.180 + .07 * o - dr) / .09); c = mix(c, BLACK * np.clip(1 + .7 * o + .25 * fbm(P * 30, 3, s + 2), .72, 1.35)[:, None], .96 * k); r = r + (.85 - r) * k
    c, r, h = mend(G, F, c, r, h, S, [((.24, -.36, 2.58), (.25, -.20, 2.72))]); far = ss((dr - .02) / .03); c, r, h = finish(G, F, c, r, h, S, s, pull=far); c = shadow(c, F, .45)
    ar = noise3(np.c_[P * 42], s + 30) + .6 * noise3(P * 120, s + 31); k = ss((.0042 + .0030 * ar - dr) / .0016) * ss(ar * 1.6 + .75); c = mix(c, lin(80, 73, 64), .62 * k); return c, r, h

def _shred(X, m):
    s = 81; G, F, c, r, h, S = wool(X, m, "shred", lin(61, 59, 57.5), lin(76, 73, 68.5), s, old=.4, per=.0075, twill=False, brown=.15, calm=.2, lively=.6); P, z = S["P"], S["z"]; o = org(P, 8, s + 7, 4); c = mix(c, GREASE, .40 * S["valley"]); k = S["up"] * ss(fbm(P * 10, 3, s + 1) * 1.4 + .35); c = mix(c, DUST, .22 * k)
    # under the hood and beside it: what drips and rubs off there
    H = cloth("hood"); d, _ = cKDTree(H.co[::3]).query(P, distance_upper_bound=.3, workers=3); d = np.minimum(d, .3); k = ss((.070 + .06 * o - d) / .050); c = mix(c, GREASE * 1.2, .78 * k); r = r - .06 * k
    c, r, h, k = chain_print(X, m, c, r, h, S, s + 4, wide=.075); k = ss((org(P, 6.5, s + 12) - .08) / .2); c = mix(c, GREASE * 1.6, .40 * k); c, r, h = finish(G, F, c, r, h, S, s, fray=lin(86, 82, 75), wide=.013); return shadow(c, F, .5), r, h

# ---------------------------------------------------------------- loincloth and belt
LINEN = lin(122, 110, 97); OLD = lin(84, 73, 63); URINE = lin(92, 80, 64); BROWN = lin(65, 52, 41); SOOT = lin(41, 36, 32)
def loin(X, mm):
    n = len(X["P"]); X["mm"] = mm; O = dict(col=np.zeros((n, 3)), rough=np.zeros(n), h=np.zeros(n)); nm = X["name"][X["pi"]]
    for p, f in (("loin", _loin), ("belt", _belt)):
        m = nm == p
        if m.any(): c, r, h = f(X, m); O["col"][m] = np.clip(c, .0062, .20); O["rough"][m] = r; O["h"][m] = h
    return dict(metal=0., shade=0., **O)

def rings(q, P, seed, w=.022):
    """a stain that dried several times: soft fill, sharp darker rims"""
    return ss(q / .30), np.clip(g3(q, w) + .7 * g3(q - .22, w * .9) + .5 * g3(q - .42, w * .8), 0, 1) * ss(fbm(P * 15, 3, seed) * 1.5 + .6)

def _loin(X, m):
    s = 31; G, F, c, r, h, S = wool(X, m, "loin", LINEN, LINEN, s, per=.0068, twill=False, brown=0.); P, z = S["P"], G.level(S["z"], .976, 1.657); x = P[:, 0]; r2 = np.clip(F["f2"], -1, 1); k = org(P, 5, s + 1); c = np.tile(LINEN, (S["n"], 1)) * (1 + .7 * np.clip(org(P * np.array([1, 1, .6]), 4, s), -.5, .5))[:, None]; c = mix(c, OLD, .8 * ss((k - .02) / .2)); c = c * np.exp(.24 * r2 * (.4 + .6 * S["live"]) + .5 * ss(r2 * 1.5 - .5) * ss(org(P, 6, s + 13) * 2 + .4))[:, None]
    q = 1 - np.sqrt((x / .15) ** 2 + ((z - 1.26) / .27) ** 2) + .75 * org(P * np.array([1, 1, .6]), 7, s + 2); f, e = rings(q, P, s + 3); c = mix(c, c * (URINE / LINEN), .9 * f); c = mix(c, BROWN * 1.1, .60 * e); q = org(P, 5.5, s + 4) - .10; f, e = rings(q * 2, P, s + 5); c = mix(c, BROWN, .55 * f); c = mix(c, BROWN * .7, .65 * e)
    # greasy shadow under the belt, soot and mud in the lower hand's breadth
    c = mix(c, SOOT * .9, .50 * ss((-r2 - .1) / .8) * (1 - .4 * (1 - S["live"]))); c = mix(c, SOOT * .75, .82 * ss((z - 1.38 + .22 * org(P, 6, s + 12)) / .16)); dh, _ = G.near(G.tagged("hem"), F["pid"], S["uv"], .4); d = dh + .07 * fbm(P * 9, 3, s + 6) + .03 * noise3(P * np.array([60, 60, 20.]), s + 7); c = mix(c, SOOT, .78 * ss((.20 - d) / .17)); c = mix(c, CLAY * .8, .30 * ss((.05 - d) / .05) * ss(fbm(P * 24, 3, s + 8) + .4)); r = np.full(S["n"], .92); s1, q = splat(P, s + 9, .034, .6, .0012, .008, 3.2, .3); c = mix(c, SOOT, .6 * s1 * (q > .4))
    c, r, h = finish(G, F, c, r, h * .8, S, s, fray=lin(116, 105, 92), wide=.020); return knee(grey(shadow(c, F, .55), .08), .095, .45), r, h

def _belt(X, m):
    s = 35; P, uv = X["P"][m], X["uv"][m]; n = m.sum(); k1, k2 = bend(P, X["N"][m]); G = cloth("belt"); t, _, _ = G.B.closest(P); pid = G.pid[G.pt[t, 0]]; hang = np.array([k.startswith("tail") for k in G.names]); tail = hang[pid]; V = np.ones(n); far = np.ones(n)
    for i in np.nonzero(~hang)[0]:
        q = pid == i
        if q.any(): V[q] = max(np.ptp(uv[q, 1]), .02); far[q] = ss(np.minimum(uv[q, 1] - uv[q, 1].min(), uv[q, 1].max() - uv[q, 1]) / .02)
    ph = 2 * np.pi * uv[:, 1] / V; along = lambda fu, fv, k: np.where(tail[:, None], np.c_[uv[:, 0] * fu, uv[:, 1] * fv, ph * 0 + k], np.c_[uv[:, 0] * fu + k, V * fv / (2 * np.pi) * np.cos(ph), V * fv / (2 * np.pi) * np.sin(ph)])          # streaks that close round the rope
    c = np.tile(lin(99, 88, 77), (n, 1)) * (1 + 1.1 * np.clip(fbm(along(4, 22, 1), 4, s), -.5, .6))[:, None]; c = mix(c, OLD * .55, .85 * ss(org(P, 6, s + 1) / .3)); w = np.clip(ss((k2 - 6) / 45) * .8 + .4 * ss((k1 - 25) / 170), 0, 1); c = mix(c, lin(118, 106, 92), .52 * w * ss(fbm(P * 12, 3, s + 2) * 2 + .4)); v = np.clip(.8 * ss((-k2 - 3) / 36) + .5 * ss((-k1 - 25) / 170), 0, 1) * np.where(tail, .4, 1); c = mix(c, SOOT * .7, .85 * v)
    # sweat and belly grease along its upper edge; round the knot, where his hands go every day, almost black
    kn = np.isin(G.pid, [i for i, k in enumerate(G.names) if k.startswith("knot")]); q = G.p3[kn] if kn.any() else G.p3[hang[G.pid]] if hang.any() else np.full((1, 3), 9.); kd = np.linalg.norm((P - (q.min(0) + q.max(0)) / 2) / np.array([.17, .2, .15]), axis=1); knot = ss((1.12 + .5 * org(P, 9, s + 7) - kd) / .55); g = np.clip(.8 * ss((org(P, 7, s + 3) - .02) / .22) + .5 * ss((G.level(P[:, 2], 1.52, 1.73) - 1.655) / .03), 0, 1); c = mix(c, SOOT * .8, .60 * g); c = mix(c, GREASE * .95, .80 * knot * (1 - .35 * w)); r = .91 - .16 * g - .16 * knot; q = org(P, 9, s + 8) - .12; c = mix(c, BROWN * .9, .40 * tide(q, .02, .12) * (1 - knot))
    # the strands of the twist and their loose fibres
    a = fbm(along(16, 95, 0), 3, s + 4); b = fbm(along(30, 210, 3), 2, s + 9); wv, sl = weave(uv, X["mm"], .0062, False, s); wv, sl = wv * far, sl * far; c = c * np.clip(1 + .30 * wv + .20 * sl + .38 * a * np.where(tail, .45, 1) + .26 * b + .2 * fbm(P * 120, 2, s + 6), .45, 1.7)[:, None]; h = .0016 * a + .0005 * b + .0005 * fbm(P * 60, 3, s + 5) + .00042 * wv + .0003 * sl; pl, _ = splat(P, s + 10, .016, .5, .0011, .0032, 2.5, .6); c = c * (1 + .35 * pl)[:, None]; h += .0008 * pl
    # loose ends fray
    if tail.any(): d, _ = G.near(G.torn, pid, uv); e = ss((.014 + .010 * a - d) / .009) * tail; c = mix(c, lin(104, 94, 81), .70 * e * (.6 + .8 * b)); h = h * ss(d / .005)
    ao = X["ao"][m]; return knee(c * (1 - .5 * (1 - np.clip(ao * 1.6, 0, 1)))[:, None], .066, .40), r, h

# ---------------------------------------------------------------- leg wraps
def turns(P, N, pi, name):
    """wound strips: distance to the nearest edge of a turn, 1 = on the turn that lies on top, distance below the upper end of the bandage"""
    if "wraps" not in _C: _C["wraps"] = np.load(HERE + "/cache/wraps.npz", allow_pickle=True)
    q = _C["wraps"]; co, tr, uv, isl, part = (q[k] for k in ("co", "tris", "uv", "isl", "part")); nm = [str(k) for k in q["names"]]; de = np.full(len(P), .1); on = np.ones(len(P)); top = np.full(len(P), .5)
    for i in np.unique(pi):
        m = np.nonzero(pi == i)[0]; w = str(name[i])
        if "tail" in w or w not in nm: continue
        T = tr[part[tr[:, 0]] == nm.index(w)]; K = np.isin(part[tr[:, 0]], [nm.index(w)]); U = uv[K]; I = isl[K]; B = kit.BVH(co.astype(float), T); t, b, _ = B.closest(P[m]); u = np.einsum("nk,nk->n", b, U[t][:, :, 0]); s_ = I[t]
        wide = np.bincount(I); thread = np.isin(s_, np.nonzero(wide < wide.max() * .04)[0])          # loose threads are no turns
        p = P[m]; Q = cKDTree(p); h = np.median(Q.query(p[::97], 2)[0][:, 1]); pr = Q.query_pairs(h * 2.3, output_type="ndarray"); a, c = pr[:, 0], pr[:, 1]; j = ((np.abs(u[a] - u[c]) > .02) | (s_[a] != s_[c])) & ~thread[a] & ~thread[c]; a, c = a[j], c[j]; up = ((p[a] - p[c]) * (N[m][a] + N[m][c])).sum(1); step = np.abs(up) > .0006; a, c, up = a[step], c[step], up[step]; o, un = np.where(up > 0, a, c), np.where(up > 0, c, a)
        if len(o):
            E = (p[o] + p[un]) / 2; L = cKDTree(E).query_pairs(h * 5, output_type="ndarray"); import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components; _, g = connected_components(sp.coo_matrix((np.ones(len(L)), (L[:, 0], L[:, 1])), (len(E), len(E))), False); long_ = np.zeros(g.max() + 1); np.maximum.at(long_, g, np.linalg.norm(E - np.stack([np.bincount(g, E[:, i]) / np.bincount(g) for i in range(3)], 1)[g], axis=1)); keep = long_[g] > .030; E, o, un = E[keep], o[keep], un[keep]          # dimples and single threads are no edges
        if len(o):
            d, k = cKDTree(E).query(p, distance_upper_bound=.09); ok = np.isfinite(d); k = np.where(ok, k, 0); de[m] = np.where(ok, d, .1); on[m] = np.where(ok, (np.abs(u - u[o[k]]) + 9 * (s_ != s_[o[k]])) <= (np.abs(u - u[un[k]]) + 9 * (s_ != s_[un[k]])), 1)
        z = p[:, 2]; an = np.arctan2(p[:, 1] - np.median(p[:, 1]), p[:, 0] - np.median(p[:, 0])); bi = np.floor((an + np.pi) / (2 * np.pi) * 90).astype(int) % 90; hi = np.array([np.percentile(z[bi == e], 99.5) if (bi == e).any() else 0 for e in range(90)]); top[m] = np.interp((an + np.pi) / (2 * np.pi) * 90 - .5, np.arange(-1, 91), np.r_[hi[-1], hi, hi[0]]) - z
    return de, on, top

def wraps(X, mm):
    s = 41; P, N, uv = X["P"], X["N"], X["uv"]; n = len(P); z = P[:, 2]; k1, k2 = bend(P, N); far = rim_fade(uv, X["pi"]); de, on, top = turns(P, N, X["pi"], X["name"]); tone = lum(X["col"].astype(float)); tone = tone / np.median(tone); c = np.tile(lin(94, 87, 79), (n, 1)) * np.clip(tone, .5, 1.5)[:, None] ** .9; c = c * (1 + .8 * np.clip(org(P, 7, s), -.5, .5))[:, None]; c = mix(c, lin(82, 71, 61), .7 * ss((org(P, 9, s + 1) - .02) / .25)); w = np.clip(.6 * ss((k1 - 25) / 170) + .5 * ss((k2 - 8) / 40), 0, 1); c = mix(c, lin(112, 104, 94), .35 * w); v = np.clip(.60 * ss((-k1 - 22) / 190) + .5 * ss((-k2 - 6) / 55), 0, 1); c = mix(c, SOOT * .7, .70 * v); c = mix(c, OLD * .5, .50 * ss((org(P * np.array([1, 1, 1.8]), 8, s + 9) - .10) / .16))
    # greyer and wetter downwards, black round the ankle iron
    lo, hi = np.percentile(z, [1, 99]); wt = .30 + (z - lo) / max(hi - lo, .05) * .42 + .07 * fbm(P * 10, 3, s + 2) + .03 * noise3(P * np.array([50, 50, 20.]), s + 3); c = c * (1 - .26 * ss((.64 - wt) / .14))[:, None]; d = ss((.46 - wt) / .12); c = mix(c, SOOT * 1.05, .62 * d); c = mix(c, CLAY * .8, .30 * g3(wt - .48, .014)); c = mix(c, CLAY * .75, .42 * ss((.36 - wt) / .06) * ss(fbm(P * 30, 3, s + 4) + .4)); r = .92 - .08 * d; wv, sl = weave(uv, mm, .0066, False, s); wv, sl = wv * far, sl * far; c = c * np.clip(1 + .30 * wv + .18 * sl + .14 * fbm(P * 130, 2, s + 5), .5, 1.6)[:, None]
    # skin grease and dust stop at the edges of the turns: a dark line on what lies below, a rubbed pale thread on the edge itself
    j = fbm(P * 40, 3, s + 7); k = ss((.0105 + .006 * j - de) / .005) * (1 - on) + .35 * ss((.004 - de) / .003) * (1 - on); c = mix(c, SOOT * .55, np.clip(.85 * k, 0, .92)); e = ss((.0036 + .002 * j - de) / .0022) * on * ss(fbm(P * 13, 3, s + 8) * 2 + .5); c = mix(c, lin(112, 104, 94), .75 * e); k = ss((.0110 + .006 * j - top) / .005); c = mix(c, SOOT * .55, .88 * k)
    return dict(col=np.clip(knee(grey(c, .22), .088, .45), .0075, .17), rough=r, metal=0., h=.00042 * wv + .0002 * sl + .0005 * fbm(P * 70, 3, s + 6), shade=.50)

# ---------------------------------------------------------------- leather straps, cords and the two rag strips under the cage
def cord_lines(P, uv, pi, k):
    """for one cord: how far down it (0 knot .. 1 tip), metres from the tip, height of its twist over its mean thickness, 0 axis .. 1 widest, and how flat it is (1 round, above 1.8 a thong)"""
    m = pi == k; p, v = P[m], uv[m, 1]; b = np.clip(((v - v.min()) / (np.ptp(v) + 1e-9) * 60).astype(int), 0, 59); C = np.stack([np.bincount(b, p[:, i], 60) / np.maximum(np.bincount(b, minlength=60), 1) for i in range(3)], 1); from scipy.ndimage import gaussian_filter1d as gf; C = gf(C, 1.0, axis=0, mode="nearest"); t = (v - v.min()) / (np.ptp(v) + 1e-9) * 60 - .5; ax = np.stack([np.interp(t, np.arange(60), C[:, i]) for i in range(3)], 1); rd = np.linalg.norm(p - ax, axis=1); mean = np.array([rd[b == i].mean() if (b == i).any() else np.nan for i in range(60)]); mean = gf(np.where(np.isnan(mean), np.nanmean(mean), mean), 1.5, mode="nearest"); down = p[:, 2]; hi, lo = down.max(), down.min(); s = np.gradient(C, axis=0); s = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9); e = p - ax; e = e - (e * s[b]).sum(1, keepdims=True) * s[b]; w = [np.linalg.eigvalsh(np.cov(e[b == i].T))[1:] for i in range(4, 56) if (b == i).sum() > 8]; slab = float(np.median([np.sqrt(k[1] / max(k[0], 1e-12)) for k in w])) if w else 1.
    return m, (hi - down) / (hi - lo + 1e-9), down - lo, np.clip(rd - np.interp(t, np.arange(60), mean), -.0025, .0025), rd / max(np.percentile(rd, 95), 1e-6), slab

def leather(X, mm):
    s = 51; P, uv = X["P"], X["uv"]; n = len(P); nm = X["name"][X["pi"]].astype(str); k1, k2 = X["k1"], X["k2"]; strand = np.char.startswith(nm, "strand"); root = np.array(["_".join(k.split("_")[:2]) for k in X["name"].astype(str)])[X["pi"]]; hue = {k: np.median(X["col"][root == k], 0) for k in np.unique(root[strand])}; cloth_ = [k for k, v in hue.items() if v[0] < 2.05 * v[2]] if any(v[2] > 1e-4 for v in hue.values()) else ["strand_2", "strand_5"]; rag = np.isin(root, cloth_)          # the sculptor tints leather redder than rag
    zt = np.percentile(P[strand, 2], 99) if strand.any() else 2.46; cord = strand & ~rag; rs = np.random.default_rng(4).uniform(.72, 1.35, len(X["name"])); one = rs[X["pi"]]
    c = np.tile(lin(50, 38, 31), (n, 1)) * one[:, None]; c = c * (1 + 1.1 * np.clip(org(P, 11, s), -.5, .6))[:, None]; c = mix(c, lin(70, 50, 37), .6 * ss(org(P, 7, s + 8) / .25)); c = mix(c, lin(30, 25, 22), .7 * ss(org(P, 8, s + 1) / .25))
    # creases across the strap where it bends, fine cracks along them
    q = np.c_[uv[:, 1] * 150, uv[:, 0] * 26, X["pi"] * 7.3]; cr = ss((1 - np.abs(fbm(q, 3, s + 2)) * 5.5 - .30) / .6) * ss(fbm(P * 26, 2, s + 6) * 2 + .4) * ~strand; w = np.clip(.65 * ss((k1 - 40) / 200) + .4 * ss((k2 - 14) / 70), 0, 1); edge = np.ones(n) * .15
    for i in np.unique(X["pi"][~strand]): m = X["pi"] == i; u = uv[m, 0]; e = np.minimum(u - u.min(), u.max() - u); edge[m] = ss((.0045 + .0022 * fbm(P[m] * 60, 2, s + 7) - e) / .003)
    c = mix(c, lin(108, 85, 65), np.where(strand, 0, .30 * w + .55 * edge * ss(fbm(P * 30, 2, s + 9) * 2 + .6))); v = np.clip(.7 * ss((-k1 - 20) / 140) + .4 * ss((-k2 - 5) / 40), 0, 1); c = mix(c, lin(26, 21, 18), .8 * v); c = mix(c, lin(28, 22, 19), .65 * cr); r = .66 + .16 * w - .16 * ss(org(P, 11, s + 3) / .2) + .12 * cr; h = -.0005 * cr + .0002 * fbm(P * 150, 2, s + 4); sh = np.full(n, .6)
    # cords: black greasy leather. The twist is half worn away, in places pressed flat; knots black and slick; the last hand's breadth dry and frayed
    if cord.any():
        k = cord; d = np.tile(lin(43, 38, 35), (n, 1)) * (one ** .6)[:, None] * (1 + 1.0 * np.clip(org(P, 13, s + 21), -.5, .6))[:, None]; tip = np.full(n, 1.); tw = np.zeros(n); thong = np.zeros(n); flat = ss(noise3(np.c_[P[:, 2] * 22, X["pi"] * 3.7, 0 * uv[:, 0]], s + 22) * 1.6 + .5)
        for i in np.unique(X["pi"][cord]):
            if "loop" in str(X["name"][i]) or "knot" in str(X["name"][i]): continue
            m, a, up, t, wd, slab = cord_lines(P, uv, X["pi"], i); tip[m] = up
            if slab > 1.8: thong[m] = ss((wd - .80) / .14)          # a flat thong has edges instead of a twist
            else: tw[m] = t; h[m] = h[m] - (.60 + .40 * flat[m]) * t
        groove = np.clip(-tw / .0009, 0, 1) * (1 - .7 * flat); d = d * (1 - .38 * groove)[:, None]; d = d * (1 + .5 * ss((k1 - 60) / 220) * (1 - flat))[:, None]; d = mix(d, lin(76, 69, 61), .45 * thong * ss(fbm(P * 34, 2, s + 27) * 2 + .5)); knot = np.char.endswith(nm, "knot") | np.char.endswith(nm, "loop"); d = mix(d, lin(27, 24, 22), .80 * knot); ends = ss((.055 + .02 * fbm(P * 30, 2, s + 23) - tip) / .022); fib = noise3(np.c_[P[:, :2] * 420, P[:, 2] * 40], s + 24); d = mix(d, lin(84, 77, 68) * np.clip(1 + .7 * fib, .5, 1.5)[:, None], .92 * ends); rr = .76 + .12 * fbm(P * 24, 3, s + 25) - .08 * (1 - flat) * ss(k1 / 200); rr = np.where(knot, .50 + .05 * fbm(P * 60, 2, s + 26), rr); rr = rr + (.90 - rr) * ends; h = h + np.where(cord, .0003 * ends * fib, 0); c = np.where(k[:, None], d, c); r = np.where(k, rr, r); sh = np.where(k, .45, sh)
    l = np.tile(lin(78, 72, 65), (n, 1)) * (1 + .8 * np.clip(org(P, 12, s + 5), -.5, .6))[:, None]; l = mix(l, lin(98, 91, 82), .5 * w); l = mix(l, SOOT * .8, .7 * v); l = mix(l, SOOT, .70 * ss((zt - .16 - P[:, 2] + .12 * fbm(P * 20, 2, s)) / .24)); wv, sl = weave(uv, mm, .0066, False, s); l = l * (1 + .28 * wv + .2 * sl)[:, None]; l = grey(l, .15); l = mix(l, GREASE, .75 * ss((P[:, 2] - zt + .11) / .05)); c = np.where(rag[:, None], l, c); r = np.where(rag, .9, r); h = np.where(rag, .0003 * wv, h)
    return dict(col=np.clip(c, .0065, .25), rough=np.clip(r, .3, .95), metal=0., h=h, shade=sh)
