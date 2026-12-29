"""The Jailor's iron: head cage, shackles with broken chain stubs, chest chain and its ring. Writes cache/iron.npz.

build("hi" | "lo", res=None) -> list of parts dict(name, bone, mat, co (n,3) BIND world, tris (t,3), uv (t,3,2) world metres per
corner, isl (t,) island names, optional W (n,52) or (52,)). "hi" and "lo" hold the same part names in the same order and share one
(u, v) layout per part, so a texel of the low mesh finds its place on the high one without searching.

Everything is a swept bar (Bar), a turned head (Dome) or a chain link (copies of four forged links that share four islands).
The big shape (path, width, thickness, bends) is common to both levels; hammer marks, scale and pits exist only in "hi"."""
import os, sys, zlib
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
import body, design, kit
from sculpt import ss, noise3
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"
HI = .0014                                                        # default spacing of the high mesh, world metres
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
seed_of = lambda s: zlib.crc32(s.encode()) % 99991

# ------------------------------------------------------------------ surface of old iron, leather, cloth (metres along the normal)
def worley(p, cell, seed):
    """distances to the two nearest of points scattered on a jittered lattice, in cells"""
    q = p / cell; lo = np.floor(q.min(0)).astype(int) - 1; hi = np.ceil(q.max(0)).astype(int) + 2; k = np.unique(np.floor(q).astype(np.int64), axis=0)
    o = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3); k = np.unique((k[:, None] + o).reshape(-1, 3), axis=0)
    h = lambda c: ((((k[:, 0] * 374761393 + k[:, 1] * 668265263 + k[:, 2] * 2147483647 + (seed + 71 * c) * 1274126177) & 0xFFFFFFFF) * 1103515245 + 12345 >> 7) & 0xFFFF) / 65535.0
    d, _ = cKDTree(k + np.stack([h(1), h(2), h(3)], 1)).query(q, k=2, workers=4); return d[:, 0], d[:, 1]

def fb(p, f, seed, oct=3, gain=.5):
    r = 0; a = 1; s = 0
    for o in range(oct): r = r + a * noise3(p * f * 2 ** o + 11.7 * o + seed * .37, seed + o); s += a; a *= gain
    return r / s * 1.6

def relief(p, mat, seed, amp=1.0, cell=.013):
    """-> height (m), rust 0..1 (pitted places), worn 0..1 (raised, rubbed places)"""
    seed = seed % 9973
    if mat == "iron":
        v = p + cell * .55 * np.stack([noise3(p * .55 / cell + o, seed + 40 + i) for i, o in enumerate((0, 31.7, 77.1))], 1); a, b = worley(v, cell, seed); k = .5 * (a + b) - .5 * np.sqrt((a - b) ** 2 + .012)          # soft minimum: ridges between hammer blows stay blunt
        ham = (k * k - .20) * .0027 * (.12 + .88 * ss(fb(p, 12, seed + 31, 2) * 1.3 + .5)); big = fb(p, 26, seed + 5, 2) * .0005; bad = ss(fb(p, 17, seed + 9, 3) * 1.7 + .42)       # bad = where rust has eaten
        z = p + .0022 * np.stack([noise3(p * 230 + o, seed + 51 + i) for i, o in enumerate((0, 13.1, 57.9))], 1); c1, _ = kit.drops(z, .0115, .55, .0016, .0058, 2.2, .34, seed + 1); c2, _ = kit.drops(z, .0050, .6, .0008, .0024, 2.0, .4, seed + 2)
        flake = ss((fb(p, 70, seed + 13, 4, .6) - .08) / .045); pit = c1 * .00095 * (.2 + .8 * bad) + c2 * .00050 * (.12 + .88 * bad)
        h = ham + big - pit + (flake - .4) * .00050 * bad + fb(p, 260, seed + 21, 3) * .00020 * (.3 + bad)
        rust = np.clip(.75 * bad * (.5 + .5 * flake) + .8 * np.maximum(c1, c2) * bad, 0, 1); return h * amp, rust, np.clip(k * 1.5 - .42, 0, 1) * (1 - .7 * bad)
    if mat == "leather":
        a, b = worley(p * (1, 1, 1), cell, seed); crack = np.exp(-((b - a) / .075) ** 2) * ss(fb(p, 24, seed + 3, 2) * 1.4 + .55); h = fb(p, 30, seed, 3) * .0006 - crack * .00095 + fb(p, 420, seed + 7, 2) * .00008
        return h * amp, crack, ss(fb(p, 40, seed + 11, 2) + .3)
    h = fb(p, 55, seed, 3) * .0006 + fb(p, 300, seed + 5, 2) * .00016; return h * amp, ss(fb(p, 22, seed + 3, 3) + .3), ss(fb(p, 70, seed + 9, 2) + .2)

def forged(s, co, X, Q):
    """a bar beaten out on an anvil: flat planes 15-25 mm long on each of its four faces that meet in blunt ridges, long quiet stretches, nicked edges;
    rust pits only in patches, the outer face rubbed smooth. X = way along the bar, Q = way round it (see rrect) -> height, rust 0..1, worn 0..1"""
    rs = np.random.RandomState(s.seed + 7); L = s.L[-1]; k = np.minimum(Q.astype(int), 8); f = Q - k; Z = np.zeros(len(X)); C_ = np.zeros((4, len(X))); G = np.zeros((4, len(X)))       # C_ = share of back, side, front, side; G = place across that face, -1..1
    for i in range(4):
        a, b, c = (8, 0, 7) if i == 0 else (2 * i, None, 2 * i - 1); m = k == a; C_[i][m] = 1; G[i][m] = f[m] - 1 if i == 0 else 2 * f[m] - 1
        if b is not None: m = k == b; C_[i][m] = 1; G[i][m] = f[m]
        m = k == c; C_[i][m] = f[m]; G[i][m] = -1; m = k == (1 if i == 0 else 2 * i + 1); C_[i][m] = 1 - f[m]; G[i][m] = 1
    for i in range(4):
        n = max(int(round(L / .0195)), 2); d = rs.uniform(.74, 1.30, n); kn = np.r_[0, np.cumsum(d)] / d.sum() * L; z = rs.uniform(-1, 1, n + 1); z[1:-1] -= .45 * (z[:-2] + z[2:]) / 2; tl = rs.uniform(-1, 1, n)
        if s.closed: z[-1] = z[0]
        e = .0018; Z += C_[i] * (np.interp(X, kn, z) + .75 * G[i] * np.interp(X, np.stack([kn[:-1] + e, kn[1:] - e], 1).ravel(), np.repeat(tl, 2)))
    sd = s.seed % 9973; quiet = .35 + .65 * ss(fb(co, 9, sd + 31, 2) * 1.4 + .55); bad = ss((fb(co, 15, sd + 9, 3) - .10) / .26); cor = np.where(k % 2 == 1, 4 * f * (1 - f), 0); front = C_[2]
    pol = front * ss(fb(co, 11, sd + 77, 2) * 1.5 + .62) * (1 - .85 * bad); z = co + .0022 * np.stack([noise3(co * 230 + o, sd + 51 + i) for i, o in enumerate((0, 13.1, 57.9))], 1)
    c1, _ = kit.drops(z, .0115, .55, .0016, .0055, 2.2, .34, sd + 1); c2, _ = kit.drops(z, .0050, .6, .0008, .0024, 2.0, .4, sd + 2); flake = ss((fb(co, 70, sd + 13, 4, .6) - .08) / .045)
    nick = cor * ss((fb(co, 70, sd + 60, 2) - .40) / .18); h = Z * s.hit * quiet + fb(co, 13, sd + 5, 2) * .00022 - nick * .0007 - c1 * .00085 * bad - c2 * .00045 * bad + (flake - .4) * .00042 * bad + fb(co, 260, sd + 21, 3) * (.00006 + .00016 * bad) * (1 - .6 * pol)
    rust = np.clip(.75 * bad * (.5 + .5 * flake) + .8 * np.maximum(c1, c2) * bad, 0, 1); return h, rust, np.clip(np.maximum(.95 * cor * (1 - .8 * nick) * (.35 + .65 * front), .55 * pol), 0, 1) * (1 - .7 * bad)

def beaten(d, co, l):
    """a rivet head or boss: smooth, with a few flat hammer strokes across the top, rubbed bright. d = Dome, l = way from the rim to the middle, 0..1"""
    rs = np.random.RandomState(d.seed + 3); q = co - d.c; r = d.prof[:, 0].max(); t = d.prof[:, 1].max(); cut = np.zeros(len(co))
    for i in range(6): a = rs.uniform(0, 6.28); e = rs.uniform(.15, .85) if i else .1; v = unit(d.N + e * (np.cos(a) * d.X + np.sin(a) * d.Y)); p = q @ v; cut = np.maximum(cut, (p - (p.max() - rs.uniform(.05, .11) * (r + t) / 2)))
    sd = d.seed % 9973; bad = ss((fb(co, 22, sd + 9, 2) - .20) / .25); c2, _ = kit.drops(co, .0050, .6, .0008, .0022, 2.0, .4, sd + 2); return -np.maximum(cut, 0) * .85 - c2 * .0004 * bad + fb(co, 240, sd + 21, 2) * .00006, .7 * bad, np.clip(ss((l - .30) / .4) * .8 * (1 - .7 * bad), 0, 1)

PAL = dict(iron=((.150, .143, .136), (.155, .078, .040), (.330, .315, .295)), leather=((.052, .032, .022), (.014, .010, .008), (.115, .074, .048)), rag=((.094, .074, .054), (.042, .031, .022), (.150, .121, .092)))
def tint(mat, rust, worn): b, r, w = [np.array(c) for c in PAL[mat]]; c = b + (r - b) * (rust * .8)[:, None]; return c + (w - c) * (worn * .55)[:, None]

# ------------------------------------------------------------------ shape tools
def curve(pts, n=300, closed=False):
    """smooth line through points, evenly spaced; closed ones do not repeat the first point"""
    p = np.asarray(pts, float); q = np.vstack([p, p[:1]]) if closed else p; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; f = CubicSpline(l, q, bc_type="periodic" if closed else "natural")
    x = f(np.linspace(0, l[-1], n * 4 + 1)); m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; s = np.linspace(0, m[-1], n + 1)[:-1] if closed else np.linspace(0, m[-1], n); return np.stack([np.interp(s, m, x[:, k]) for k in range(x.shape[1])], 1)

def rrect(w, t, r, q):
    """rounded rectangle, q runs round it from the middle of the back: 0-1 half back, odd = the four corners, 2 / 4 / 6 = side, front, side; (n,) or broadcast"""
    w, t, r, q = np.broadcast_arrays(w, t, r, q); r = np.minimum(r, np.minimum(w, t) / 2 - 1e-7); a = np.zeros(q.shape); b = np.zeros(q.shape); k = np.minimum(q.astype(int), 8); f = q - k; cw, ct = w / 2 - r, t / 2 - r
    for i, (sa, sb, a0) in {1: (1, -1, -90), 3: (1, 1, 0), 5: (-1, 1, 90), 7: (-1, -1, 180)}.items(): m = k == i; g = np.radians(a0 + 90 * f[m]); a[m] = sa * cw[m] + r[m] * np.cos(g); b[m] = sb * ct[m] + r[m] * np.sin(g)
    for i, (a0, b0, a1, b1) in {0: (0, -1, 1, -1), 8: (-1, -1, 0, -1)}.items(): m = k == i; a[m] = (a0 + (a1 - a0) * f[m]) * cw[m]; b[m] = -t[m] / 2
    m = k == 2; a[m] = w[m] / 2; b[m] = ct[m] * (2 * f[m] - 1); m = k == 6; a[m] = -w[m] / 2; b[m] = ct[m] * (1 - 2 * f[m]); m = k == 4; a[m] = cw[m] * (1 - 2 * f[m]); b[m] = t[m] / 2; return a, b

RIM = dict(four=[1.5, 3.5, 5.5, 7.5], quad=[1.5, 3.5, 5.5, 7.5], six=[1.4, 3.05, 3.95, 5.05, 5.95, 7.6], eight=[1.1, 1.9, 3.1, 3.9, 5.1, 5.9, 7.1, 7.9], oct=[1.25, 1.75, 3.25, 3.75, 5.25, 5.75, 7.25, 7.75], hex=[1.333, 2.5, 3.667, 5.333, 6.5, 7.667], pent=[1.6, 3.0, 4.5, 6.0, 7.4], rag=[0.0, 1.5, 3.2, 4.5, 5.8, 7.5], shackle=[1.5, 3.0, 4.03, 4.17, 4.83, 4.97, 6.0, 7.5])
FULL = dict(four=1.0, six=1.0, eight=1.0, oct=1.025, hex=1.055, pent=1.12, shackle=1.0, rag=1.0, quad=1.17)      # an inscribed polygon is too thin: this much fatter

class Bar:
    """a bar along a line. P (k,3) centre line, N (k,3) which way its front face looks, w width across the front, t thickness, r corner radius: numbers or (k,)"""
    def __init__(s, name, P, N, w, t, r=None, closed=False, bone="Head", mat="iron", lo=12, rim="six", bev=None, amp=1.0, cell=.013, isl=None, crown=0.0, twist=None, W=None, shape=None, ends=(True, True), uneven=None, plain=False, hit=.00042):
        s.plain = plain; s.hit = hit; uneven = (.00032 if mat == "iron" else .0006) if uneven is None else uneven; s.P = np.asarray(P, float); k = len(s.P); f = lambda v: np.broadcast_to(np.asarray(v, float), k).copy(); s.name, s.bone, s.mat, s.closed, s.rim, s.lo, s.amp, s.cell, s.W, s.shape, s.crown, s.ends = name, bone, mat, closed, rim, lo, amp, cell, W, shape, crown, ends; s.isl = isl or name
        s.w, s.t = f(w), f(t); s.r = np.minimum(f(r) if r is not None else 9., np.minimum(s.w, s.t) * .455); s.bev = bev
        s.seed = seed_of(isl or name); s._uneven(uneven)
        d = np.roll(s.P, -1, 0) - np.roll(s.P, 1, 0) if closed else np.gradient(s.P, axis=0); s.T = unit(d); N = np.broadcast_to(np.asarray(N, float), (k, 3)); s.N = unit(N - (N * s.T).sum(1, keepdims=True) * s.T); s.B = np.cross(s.T, s.N)
        if twist is not None: a = f(twist)[:, None]; s.N, s.B = s.N * np.cos(a) + s.B * np.sin(a), s.B * np.cos(a) - s.N * np.sin(a)
        e = np.linalg.norm(np.diff(np.vstack([s.P, s.P[:1]]) if closed else s.P, axis=0), axis=1); s.L = np.r_[0, np.cumsum(e)]
        q = np.linspace(0, 9, 901); a, b = rrect(s.w.mean(), s.t.mean(), s.r.mean(), q); s.uq = np.r_[0, np.cumsum(np.hypot(np.diff(a), np.diff(b)))]; s.q = q
    def _uneven(s, a):
        if not a: return
        o = np.arange(3) * 7.7 + s.seed % 977; q = s.P + o; s.w = s.w + a * 1.3 * fb(q, 21, 3, 2) + a * .7 * fb(q, 62, 4, 2); s.t = s.t + a * .8 * fb(q + 5, 24, 5, 2); s.r = np.minimum(s.r * (1 + (1.5 * ss((fb(q + 9, 13, 6, 2) - .16) / .22) if s.mat == "iron" else .3 * fb(q + 9, 40, 6, 1))), np.minimum(s.w, s.t) * .455)
    def at(s, x, A): X = np.vstack([A, A[:1]]) if A.ndim > 1 and s.closed else (np.r_[A, A[:1]] if s.closed else A); return np.stack([np.interp(x, s.L, X[:, k]) for k in range(3)], 1) if A.ndim > 1 else np.interp(x, s.L, X)
    def rows(s, level, res):
        """stations along the bar: position along it, inset of the section and how far past the end (rounded ends)"""
        Lt = s.L[-1]
        if level == "hi": x = np.linspace(0, Lt, max(int(np.ceil(Lt / res)), 6) + 1)
        elif np.ndim(s.lo): x = np.asarray(s.lo, float) * Lt
        else:                                                                      # put the stations where the bar bends or changes
            k = np.linalg.norm(np.gradient(s.T, axis=0), axis=1) / np.maximum(np.gradient(s.L[:len(s.P)]), 1e-9); c = np.abs(np.gradient(s.w)) + np.abs(np.gradient(s.t)); c = c / np.maximum(np.gradient(s.L[:len(s.P)]), 1e-9)
            g = .35 / Lt + np.sqrt(k) * .12 + c * 2.0; g = np.convolve(np.pad(g, 6, mode="edge"), np.ones(13) / 13, "valid"); g = np.r_[g, g[:1]] if s.closed else g; G = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(s.L))]; x = np.interp(np.linspace(0, G[-1], s.lo + 1), G, s.L)
        if s.closed: return x[:-1], np.zeros(len(x) - 1), np.zeros(len(x) - 1)
        lim = min(s.w.min(), s.t.min()) / 2; bv = min(s.bev if s.bev is not None else s.r.mean() * .8, lim * .95); X = [x]; I = [np.zeros(len(x))]; O = [np.zeros(len(x))]
        n = max(int(np.ceil(bv * 1.57 / res)), 2) if level == "hi" else 1; g = np.radians(np.linspace(0, 90, n + 1)[1:] if level == "hi" else [55.]); i1 = bv * (1 - np.cos(g)); o1 = bv * np.sin(g)
        if level == "hi": m = max(int(np.ceil((lim - bv) / res)), 1); i1 = np.r_[i1, np.linspace(bv, lim * .985, m + 1)[1:]]; o1 = np.r_[o1, np.full(m, bv)]
        for e in (1, 0):
            if not s.ends[1 - e] or (level == "lo" and s.plain): continue
            if e: X.insert(0, np.zeros(len(i1))); I.insert(0, i1[::-1]); O.insert(0, -o1[::-1])
            else: X.append(np.full(len(i1), Lt)); I.append(i1); O.append(o1)
        return np.concatenate(X), np.concatenate(I), np.concatenate(O)
    def ring(s, level, res):
        if level == "lo": return np.array(RIM[s.rim]), FULL[s.rim]
        seg = np.diff(np.interp(np.arange(10), s.q, s.uq)); return np.concatenate([k + np.arange(n) / n for k, l in enumerate(seg) for n in [max(int(np.ceil(l / res)), 3 if k % 2 and s.mat == "iron" else 0) if l > .3 * res else 0] if n]), 1.0
    def mesh(s, level, res=HI):
        x, ins, out = s.rows(level, res); q, fat = s.ring(level, res); n, m = len(x), len(q); P, N, B, T = (s.at(x, A) for A in (s.P, s.N, s.B, s.T)); N, B, T = unit(N), unit(B), unit(T); w, t, r = (s.at(x, A) for A in (s.w, s.t, s.r))
        w = w * fat - 2 * ins; t = t * fat - 2 * ins; a, b = rrect(w[:, None], t[:, None], np.maximum(r - ins, 1e-5)[:, None], q[None])
        if s.crown: b = b + s.crown * np.clip(b / (t[:, None] / 2), 0, 1) * (1 - (2 * a / w[:, None]) ** 2)
        if s.shape is not None: a, b = s.shape(x[:, None] / s.L[-1], a, b)
        co = (P + T * out[:, None])[:, None] + B[:, None] * a[..., None] + N[:, None] * b[..., None]; co = co.reshape(-1, 3); R = n if s.closed else n - 1; i = np.arange(R)[:, None]; j = np.arange(m)[None]; ii, jj = (i + 1) % n, (j + 1) % m
        v = lambda i, j: (i * m + j).ravel(); A, B_, C_, D = v(i, j), v(i, jj), v(ii, jj), v(ii, j); tr = np.concatenate([np.stack([A, B_, C_], 1), np.stack([A, C_, D], 1)])
        uq = np.interp(q, s.q, s.uq); per = s.uq[-1]; U = np.r_[uq, uq[0] + per]; V = x + out + np.where(out > 0, ins, -ins); V = np.r_[V, s.L[-1]] if s.closed else V
        iv = np.broadcast_to(i, (R, m)).ravel(); jv = np.broadcast_to(j, (R, m)).ravel(); p = lambda a, b: np.stack([U[jv + b], V[iv + a]], 1); uv = np.concatenate([np.stack([p(0, 0), p(0, 1), p(1, 1)], 1), np.stack([p(0, 0), p(1, 1), p(1, 0)], 1)])
        par = [np.repeat(x + out, m), np.tile(q, n)]
        if not s.closed:                                                          # shut the ends
            for e, row in ((0, 0), (1, n - 1)):
                if not s.ends[e]: continue
                par = [np.r_[par[0], x[row]], np.r_[par[1], 4.5]]; c = len(co); co = np.vstack([co, co[row * m:(row + 1) * m].mean(0)]); k = np.arange(m); f = np.stack([row * m + k, row * m + (k + 1) % m, np.full(m, c)], 1); f = f[:, [1, 0, 2]] if e == 0 else f; pv = V[row]; dv = -.002 if e == 0 else .002
                g = np.stack([np.stack([U[k], np.full(m, pv)], 1), np.stack([U[k + 1], np.full(m, pv)], 1), np.stack([(U[k] + U[k + 1]) / 2, np.full(m, pv + dv)], 1)], 1); g = g[:, [1, 0, 2]] if e == 0 else g; tr = np.vstack([tr, f]); uv = np.concatenate([uv, g])
        return s.finish(co, tr, uv, level, same=np.nonzero(np.r_[np.repeat(ins > 0, m), np.ones(len(co) - n * m, bool)])[0] if level == "hi" and not s.closed else None, par=par)
    def finish(s, co, tr, uv, level, flip=None, same=None, par=None):
        nn = kit.vertex_normals(co, tr)
        if same is not None and len(same): _, i = np.unique(np.round(co[same] * 2e5).astype(np.int64), axis=0, return_inverse=True); i = i.ravel(); a = np.stack([np.bincount(i, nn[same, k]) for k in range(3)], 1); nn[same] = unit(a)[i]
        if flip is None: c = co.mean(0); flip = np.einsum("ij,ij->i", co[tr[:, 0]] - c, np.cross(co[tr[:, 1]] - c, co[tr[:, 2]] - c)).sum() < 0
        if flip: tr = tr[:, ::-1].copy(); uv = uv[:, ::-1].copy(); nn = -nn
        d = dict(name=s.name, bone=s.bone, mat=s.mat, co=co, tris=tr.astype(np.int32), uv=uv, isl=np.full(len(tr), s.isl))
        if level == "hi": h, a, b = relief(co, s.mat, s.seed, s.amp, s.cell) if s.mat != "iron" or s.hit is None else beaten(s, co, par) if isinstance(s, Dome) else forged(s, co, *par); d["co"] = co + nn * h[:, None]; d["col"] = tint(s.mat, a, b)
        if s.W is not None: d["W"] = s.W(d["co"]) if callable(s.W) else s.W
        return d

class Dome(Bar):
    """a head turned round an axis: c foot, N axis, prof [(radius, height), ...] from rim to centre, stretched a little so it is never round"""
    def __init__(s, name, c, N, prof, bone="Head", mat="iron", lo=8, lo_rows=None, amp=.8, cell=.009, isl=None, out=(1.0, 1.0), W=None, turn=0.0, hit=1):
        s.hit = hit; s.name, s.bone, s.mat, s.amp, s.cell, s.W, s.lo, s.lo_rows = name, bone, mat, amp, cell, W, lo, lo_rows; s.isl = isl or name; s.seed = seed_of(isl or name); s.c = np.asarray(c, float); s.N = unit(np.asarray(N, float)); s.prof = np.asarray(prof, float); s.out = out; s.turn = turn
        a = np.array((0, 0, 1.)) if abs(s.N[2]) < .9 else np.array((1., 0, 0)); s.X = unit(np.cross(a, s.N)); s.Y = np.cross(s.N, s.X)
    def mesh(s, level, res=HI):
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.prof, axis=0), axis=1))]
        if level == "hi": x = np.linspace(0, l[-1], max(int(np.ceil(l[-1] / res)), 5) + 1); m = max(int(np.ceil(2 * np.pi * s.prof[:, 0].max() / res)), 12)
        else: x = l[np.array(s.lo_rows)] if s.lo_rows is not None else l; m = s.lo
        r, z = np.interp(x, l, s.prof[:, 0]), np.interp(x, l, s.prof[:, 1]); x, r, z = x[:-1], r[:-1], z[:-1]; n = len(x); g = np.arange(m) / m * 2 * np.pi + s.turn; fat = 1 + (.03 if level == "lo" else 0); cs = np.stack([np.cos(g), np.sin(g)], 1)
        p = r[:, None, None] * cs[None] * np.array(s.out) * fat; co = s.c + p[..., :1] * s.X + p[..., 1:] * s.Y + z[:, None, None] * s.N; co = np.vstack([co.reshape(-1, 3), s.c + s.prof[-1, 1] * s.N]); i = np.arange(n - 1)[:, None]; j = np.arange(m)[None]; jj = (j + 1) % m; v = lambda i, j: (i * m + j).ravel()
        tr = np.concatenate([np.stack([v(i, j), v(i, jj), v(i + 1, jj)], 1), np.stack([v(i, j), v(i + 1, jj), v(i + 1, j)], 1), np.stack([v(np.array([n - 1]), j[0]), v(np.array([n - 1]), jj[0]), np.full(m, len(co) - 1)], 1)])
        uvp = np.vstack([((l[-1] - x)[:, None, None] * cs[None]).reshape(-1, 2), [[0, 0]]]); return s.finish(co, tr, uvp[tr], level, flip=False, par=np.r_[np.repeat(x / l[-1], m), 1.])

RIVET = lambda r, h: [(r * 1.0, -.0010), (r * .99, h * .30), (r * .90, h * .62), (r * .68, h * .88), (r * .36, h * .985), (0, h)]
BOSS = lambda r, h: [(r * 1.42, -.0012), (r * 1.40, h * .26), (r * 1.26, h * .33), (r * 1.05, h * .34), (r * .97, h * .58), (r * .78, h * .84), (r * .42, h * .97), (0, h)]

# ------------------------------------------------------------------ the body he wears it on
_c = {}
def flesh():
    """sculpted body in the bind pose (everything that exists of it), its weights and a ray caster"""
    if "f" not in _c:
        import assemble; co, t, W = assemble.flesh(); W = W.astype(float); x = body.bind().skin(co, W); _c["f"] = (x, t, W, kit.BVH(x, t))
    return _c["f"]
def head():
    """the bare and the sculpted head in head space, one ray caster for both"""
    if "h" not in _c:
        co, t = body.load(2); k = (co[:, 2] > 1.38) & (np.abs(co[:, 0]) < .16); t = t[k[t].all(1)]; X, T = [co], [t]
        if os.path.exists(C + "d_head.npz"): c3, t3 = body.load(3); c3 = c3 + np.load(C + "d_head.npz")["d"]; k = (c3[:, 2] > 1.38) & (np.abs(c3[:, 0]) < .16); X.append(c3); T.append(t3[k[t3].all(1)] + len(co))
        _c["h"] = kit.BVH(np.vstack(X), np.vstack(T))
    return _c["h"]
def skull(o, d, far=.4):
    """outermost hit of the head along rays from inside it, in head space"""
    o = np.broadcast_to(np.asarray(o, float), np.shape(d)); d = unit(np.asarray(d, float)); t, _, s = head().rays(o + d * far, -d); return np.where(t >= 0, far - s, 0)

# ------------------------------------------------------------------ the cage (head space -> bind)
UPRIGHTS = (32.5, 52.0, 72.0); STAY = 93.0        # degrees from straight ahead
def cage_frame(th, z):
    e = 1e-3; p = design.cage(th, z); n = unit(np.cross(design.cage(th + e, z) - design.cage(th - e, z), design.cage(th, z + e) - design.cage(th, z - e))); return p, n

def band_line(z0, back, ends, n=500, wob=0.0, seed=1):
    """a band round the head: on the cage surface in front, hugging the skull behind. back = (height at the back, gap to the skull) or None for one that stops at +-ends degrees"""
    th = np.radians(np.linspace(-ends, ends, n, endpoint=back is None)); k = ss((np.abs(th) - np.radians(88)) / np.radians(80)); z = z0 + (0 if back is None else (back[0] - z0) * k); z = z + wob * np.sin(th * 2.3 + seed) * .0016 + wob * np.sin(th * 5.1 + 2 * seed) * .0007
    p, nn = cage_frame(np.clip(th, -np.pi, np.pi), z)
    if back is not None:                                                              # behind the ears: skull plus a gap, smoothed round
        g = ss((np.abs(th) - np.radians(84)) / np.radians(34)); o = np.stack([0 * z, 0 * z - .045, z], 1); d = unit(np.stack([p[:, 0], p[:, 1] + .045, 0 * z], 1)); r = skull(o, d) + back[1]; rc = np.linalg.norm((p - o)[:, :2], axis=1); r = np.minimum(r, rc)
        R = gaussian_filter1d(rc + (gaussian_filter1d(r, 14, mode="wrap") - rc) * g, 5, mode="wrap"); p = o + d * R[:, None]; q = np.gradient(p, axis=0); nn = unit(np.stack([-q[:, 1], q[:, 0], 0 * z], 1)); nn = nn * np.sign((nn * d).sum(1, keepdims=True)); q = cage_frame(th, z)[1]; nn = unit(nn * g[:, None] + q * (1 - g[:, None]))
    return th, p, nn

def kinks(u, rs, n=1):
    """straight stretches that meet in n clear bends: offsets along 0..1, zero at both ends, largest about +-1"""
    k = np.sort(rs.uniform(.22, .78, n)) if n == 1 else np.array([rs.uniform(.20, .36), rs.uniform(.60, .80)]); v = rs.uniform(.7, 1, n) * rs.choice([-1, 1]) * np.array([1, -.6][:n]); x = np.linspace(0, 1, 400); y = gaussian_filter1d(np.interp(x, np.r_[0, k, 1], np.r_[0, v, 0]), 9, mode="nearest"); return np.interp(u, x, y)

def cage_parts():
    H = body.bind(); K = design.HEAD_K; W = lambda x: design.head_to(H, x); D = lambda n: unit(np.asarray(n) @ H.A[body.IX["Head"]].T); rs = np.random.RandomState(5); out = []; mm = 1e-3
    def bar(name, p, n, w, t, r, **k): out.append(Bar(name, W(p), D(n), np.asarray(w) * K, np.asarray(t) * K, np.asarray(r) * K, **k))
    def rivet(name, c, n, r, h, prof=RIVET, **k): i = seed_of(name) % 3; out.append(Dome(name, W(c), D(n), np.array(prof(r, h)) * K, isl="%s_%d" % (prof is BOSS and "boss" or "rivet", i), out=(1 + rs.uniform(-.06, .06), 1 + rs.uniform(-.06, .06)), turn=rs.uniform(0, 6), **k))
    zb, zn, zc = design.CAGE_BANDS; TB = 5.4 * mm                                       # band thickness
    # --- bands: brow and nose go all the way round and meet at the back plate; the chin band stops at the stays
    BK = {}
    for nm, z, hh, back, ends, lo in (("brow", zb, 13.4, (1.6180, .0085), 180, 34), ("nose", zn, 13.8, (1.5800, .0085), 180, 34), ("chin", zc, 14.2, None, 98, 20)):
        th, p, n = band_line(z, back, ends, wob=.7, seed=len(nm) + ord(nm[0])); k = np.linspace(0, 1, len(th)); w = hh * mm * (1 + .022 * np.sin(th * 3 + z * 900)); BK[nm] = (th, p, n)
        for a in (0,) + tuple(np.radians(s * a) for s in (1, -1) for a in UPRIGHTS + (STAY,)): w = w + 1.5 * mm * np.exp(-((th - a) / .055) ** 2)            # the iron spreads where it was punched
        t = TB * (1 + .03 * np.sin(th * 4 + 2)); bar("cage_band_" + nm, p - n * (t / 2)[:, None], n, w, t, .85 * mm, closed=back is not None, lo=lo, rim="six", crown=.0003, hit=.00072)
    def band_at(nm, a): th, p, n = BK[nm]; i = np.argmin(np.abs(th - a)); return p[i], n[i]
    # --- the broad middle strap: up the front outside the bands, over the skull, down to the back plate
    z = np.linspace(zc - .0125, 1.634, 30); p, n = cage_frame(np.zeros(30), z); t = 6.2 * mm; q = p + n * (t / 2); cr = np.exp(-((z[:, None] - np.array(design.CAGE_BANDS)) / .010) ** 2).max(1); q = q - n * (1.6 * mm * (1 - cr))[:, None]
    g = np.radians(np.linspace(62, 172, 24)); o = np.array((0, -.045, 1.600)); d = np.stack([0 * g, -np.cos(g), np.sin(g)], 1); r = skull(np.tile(o, (24, 1)), d) + .0030 + t / 2; sk = o + d * r[:, None]; sk = sk[(sk[:, 2] > 1.602)]
    j = np.array([[0, -.1985, 1.6480], [0, -.1790, 1.6620], [0, -.1500, 1.6730]]); L = curve(np.vstack([q[::3], j, sk[(sk[:, 1] > -.112)][::3], sk[-1:]]), 420); y = np.gradient(L, axis=0); nn = unit(np.stack([0 * y[:, 0], -y[:, 2], y[:, 1]], 1))
    zz = L[:, 2]; front = L[:, 1] < -.19; dz = np.abs(zz[:, None] - np.array(design.CAGE_BANDS)).min(1); neck = np.where(zz > zb, 13.6, np.where(zz > zn, 10.8, 13.0)) * mm; w = np.where(front, 17.0 * mm + (neck - 17.0 * mm) * ss((dz - .0062) / .0105), 13.6 * mm); L[:, 0] += .0022 * kinks(np.clip((zz - zn) / (zb - zn), 0, 1), np.random.RandomState(4)) * front
    bar("cage_middle", L, nn, w, t, .95 * mm, lo=30, rim="six", crown=.0003, hit=.00066)
    for nm in ("brow", "nose", "chin"): c, n = band_at(nm, 0); rivet("cage_boss_" + nm, c + n * (6.2 * mm), n, 6.0 * mm, 5.2 * mm, BOSS, lo=10, lo_rows=[1, 2, 4, 5, 7])
    # --- brow plate on the forehead
    a = np.radians(np.linspace(-74, 74, 60)); o = np.array((0, -.045, 1.6555)); d = np.stack([np.sin(a), -np.cos(a), .12 + 0 * a], 1); up = np.array((0, 0, .0072)); r3 = np.array([skull(np.tile(o + up * k, (60, 1)), d) for k in (-1, 0, 1)]); r = np.maximum(np.maximum(r3[1], (r3[0] + r3[2]) / 2), .05)
    for _ in range(12): r[1:-1] = (r[:-2] + r[1:-1] + r[2:]) / 3
    pl = o + unit(d) * (r + .0030 + 2.0 * mm)[:, None]; pl = curve(pl[::6], 200); q = np.gradient(pl, axis=0); pn = unit(np.cross(q, (0, .0, 1.))); pn = pn * np.sign((pn * (pl - o)).sum(1, keepdims=True)); v3 = up * 2 + unit(d) * gaussian_filter1d(r3[2] - r3[0], 5, mode='nearest')[:, None]; v3 = np.stack([np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, 60), v3[:, k]) for k in range(3)], 1); pm = unit(np.cross(q, v3)); pn = pm * np.sign((pm * pn).sum(1, keepdims=True)); bar("cage_plate", pl, pn, 15 * mm * (1 - .25 * np.linspace(-1, 1, 200) ** 4), 3.8 * mm, .8 * mm, lo=10, rim="four")
    # --- round uprights inside the bands, hammered flat where they are riveted, bent in over the top to the plate
    for sd in (1, -1):
        S = "L" if sd > 0 else "R"
        for i, a0 in enumerate(UPRIGHTS):
            a0 = a0 + rs.uniform(-1.1, 1.1); z = np.linspace(zc - .0110 - rs.uniform(0, .003), 1.638, 40); cr = np.exp(-((z[:, None] - np.array(design.CAGE_BANDS)) / .0088) ** 2).max(1); u = (z - z[0]) / (z[-1] - z[0])
            nk = 1 if i != 1 else 2; th = np.radians(sd * (a0 + 1.35 * kinks(u, rs, nk) + rs.uniform(-1.3, 1.3) * (u - .5))); p, n = cage_frame(th, z); wd = 10.8 * mm; tt = wd * (1 - cr) + 5.4 * mm * cr; ww = wd * (1 - cr) + 13.6 * mm * cr
            q = p - n * (TB + tt / 2 - .0004 - 1.1 * mm * (1 - cr))[:, None]
            q = q - n * (1.8 * mm * np.maximum(kinks(u, rs), 0) * (1 - cr))[:, None]
            if (sd, i) == (-1, 1): q = q - n * (6.5 * mm * np.exp(-((z - 1.500) / .022) ** 2))[:, None]                                                                                # a blow bent this one in
            k = np.argmin(np.abs(np.degrees(a[0] + (a[-1] - a[0]) * np.linspace(0, 1, 200)) - sd * a0 * .92)); e, en = pl[k], pn[k]; e = e + en * (2.0 + 2.6) * mm; top = q[-1]; h = e - top
            L = curve(np.vstack([q[::4], q[-1:], [top + h * .10 + (0, 0, .0085), top + h * .34 + (0, 0, .0150 - .15 * h[2])], [e - (h * (1, 1, 0)) * .18 + (0, 0, .0040)], [e + (h * (1, 1, 0)) * .05]]), 360)
            lz = np.linspace(0, 1, 360); zz = L[:, 2]; up = np.arange(360) >= np.argmax(zz > 1.636); cr = np.where(up, 0, np.exp(-((zz[:, None] - np.array(design.CAGE_BANDS)) / .0088) ** 2).max(1)); cr = np.maximum(cr, ss((lz - .90) / .07)); w = wd * (1 - cr) + 13.4 * mm * cr; t = wd * (1 - cr) + 5.2 * mm * cr
            N = np.array([cage_frame(np.radians(sd * a0), min(max(v, zc), 1.63))[1] for v in zz]); k = ss((lz - .62) / .3)[:, None]; N = N * (1 - k) + (en + (0, 0, .8)) * k; w = w * (1 + .025 * np.sin(lz * 13 + a0)); bar("cage_bar_%s%d" % (S, i), L, N, w, t, np.minimum(w, t) * (.30 - .10 * cr), lo=15, rim="oct" if i == 0 else "hex")
            for nm in ("brow", "nose", "chin"): c, n = band_at(nm, np.radians(sd * a0)); rivet("cage_rivet_%s%d_%s" % (S, i, nm), c, n, rs.uniform(3.9, 4.5) * mm, 3.0 * mm, lo=7, lo_rows=[1, 3, 5])
            rivet("cage_rivet_%s%d_plate" % (S, i), e + en * 2.4 * mm, en, 3.6 * mm, 2.6 * mm, lo=6, lo_rows=[1, 3, 5])
        # flat stay in front of the ear, ties the chin band to the two others
        z = np.linspace(zc - .0085, zb + .0085, 40); p, n = cage_frame(np.radians(np.full(40, sd * STAY)), z); q = p - n * (TB + 2.1 * mm)[..., None] if np.ndim(TB) else p - n * (TB + 2.1 * mm); bar("cage_stay_" + S, curve(q[::3], 120), n[20], 11.5 * mm, 4.0 * mm, .8 * mm, lo=8, rim="four")
        for nm in ("brow", "nose", "chin"): c, n = band_at(nm, np.radians(sd * STAY)); rivet("cage_rivet_%s_stay_%s" % (S, nm), c, n, 4.2 * mm, 3.0 * mm, lo=7, lo_rows=[1, 3, 5])
    # --- behind: hinge on his left, lock box on his right, plate between
    c0, n0 = band_at("brow", np.pi * .999); c1, n1 = band_at("nose", np.pi * .999); m = (c0 + c1) / 2; q = np.stack([c1 + (0, 0, -.009), c1, m, c0, c0 + (0, 0, .010)]); bn = np.array((0, 1., 0)); bar("cage_backplate", curve(q + bn * 2.3 * mm, 100), bn, 20 * mm * (1 + .05 * np.sin(np.linspace(0, 9, 100))), 3.6 * mm, .8 * mm, lo=4, rim="four", plain=True)
    for v, (cc, x) in enumerate(((c0, 6.0), (c0, -6.2), (c1, 5.6), (c1, -6.0))): rivet("cage_backplate_rivet_%d" % v, cc + bn * 4.0 * mm + np.array((x * mm, 0, 0)), bn, 3.2 * mm, 2.4 * mm, lo=6, lo_rows=[1, 4])
    for sd, nm in ((1, "hinge"), (-1, "lock")):
        a = np.radians(sd * (152 if sd > 0 else 153)); (c0, n0), (c1, n1) = band_at("brow", a), band_at("nose", a); n = unit(n0 + n1); m = (c0 + c1) / 2; ax = unit(c0 - c1)
        if sd > 0:
            for k in range(3): f0, f1 = (-.36, -.12) if k == 0 else (-.105, .115) if k == 1 else (.13, .37); s = np.linspace(f0, f1, 12)[:, None]; h = .062; bar("cage_hinge_%d" % k, m + n * 3.6 * mm + ax * s * h, n, 7.6 * mm + (k == 1) * .5 * mm, 7.6 * mm + (k == 1) * .5 * mm, 3.8 * mm, lo=1, rim="quad", bev=.0012)
            s = np.linspace(-.46, .46, 20)[:, None]; bar("cage_hinge_pin", m + n * 3.6 * mm + ax * s * .062 + n * (.0016 * (np.abs(s) > .42)), n, 3.6 * mm, 3.6 * mm, 1.8 * mm, lo=1, rim="quad", bev=.0012)
        else:
            s = np.linspace(-.5, .5, 30)[:, None]; bar("cage_lock", m + n * 6.0 * mm + ax * s * .046, n, 30 * mm * (1 + .03 * np.sin(s[:, 0] * 9)), 11.5 * mm, 2.4 * mm, lo=2, rim="eight", bev=.0036, crown=.0008)
            B = np.cross(ax, n)
            for x, y in ((-1, -1), (1, -1), (-1, 1), (1, 1)): rivet("cage_lock_rivet_%d%d" % (x, y), m + n * 11.6 * mm + B * x * 11 * mm + ax * y * 17.5 * mm, n, 2.7 * mm, 2.0 * mm, lo=6, lo_rows=[1, 3, 5])
            rivet("cage_lock_key", m + n * 11.2 * mm + B * 1.5 * mm - ax * 2 * mm, n, 5.2 * mm, 2.2 * mm, lambda r, h: [(r, -.001), (r, h), (r * .72, h), (r * .60, h * .2), (r * .5, -h * .6), (0, -h * .8)], lo=8, lo_rows=[1, 2, 5])
            bar("cage_lock_hasp", m + n * 13.4 * mm + ax * 4 * mm + B * (np.linspace(-1.05, .25, 30) * 17 * mm)[:, None] - n * (3.4 * mm * ss((-.62 - np.linspace(-1.05, .25, 30)) / .4))[:, None], n, 9.5 * mm, 3.2 * mm, 1.2 * mm, lo=3, rim="four")
    return out

class Copy:
    """a part that is another part moved, turned and scaled: shares its islands"""
    def __init__(s, name, base, o, R, k=1.0, bone="Spine2", W=None): s.name, s.base, s.o, s.R, s.k, s.bone, s.W = name, base, np.asarray(o, float), np.asarray(R, float), k, bone, W
    def mesh(s, level, res=HI):
        key = (level, res); s.base.__dict__.setdefault("_m", {}); m = s.base._m.get(key)
        if m is None: m = s.base._m[key] = s.base.mesh(level, res * 1.25)
        d = dict(m); d.update(name=s.name, bone=s.bone, co=s.o + s.k * m["co"] @ s.R.T)
        if s.W is not None: d["W"] = s.W
        return d

# ------------------------------------------------------------------ chain links (local space: long axis x, flat side z)
LINK_L, LINK_W, WIRE = .085, .057, .0170          # outer length, outer width, wire; the inside is LINK_L - 2 WIRE long
def link_shapes(near=False):
    """four closed links and a broken open one; near = the finer low mesh for the ones in plain sight"""
    key = "links%d" % near
    if key in _c: return _c[key]
    out = []
    for v in range(5):
        rs = np.random.RandomState(40 + v); g = np.linspace(0, 2 * np.pi, 240, endpoint=False); a, b = (LINK_L - WIRE) / 2, (LINK_W - WIRE) / 2; p = .80; x = a * np.sign(np.cos(g)) * np.abs(np.cos(g)) ** .93; y = b * np.sign(np.sin(g)) * np.abs(np.sin(g)) ** p
        y = y * (1 + rs.uniform(-.09, .09) * np.cos(g) + rs.uniform(-.05, .05)) + rs.uniform(-.0012, .0012) * np.sin(2 * g); x = x + rs.uniform(-.0010, .0010) * np.sin(3 * g + v); z = rs.uniform(-.0016, .0016) * np.cos(g) + rs.uniform(-.0014, .0014) * np.sin(2 * g + v); P = np.stack([x, y, z], 1)
        w = WIRE * (1 - .10 * np.abs(np.cos(g)) ** 6) * (1 + rs.uniform(-.03, .03)); weld = (.35 + .5 * v) % 6.28; d = np.abs((g - weld + np.pi) % (2 * np.pi) - np.pi); w = w + .0022 * np.exp(-(d / .20) ** 2) - .0011 * np.exp(-(d / .055) ** 2)        # worn thin at the ends, lumpy where it was welded shut
        if v == 4: P = curve(P[14:190], 260); P[-70:] += (np.linspace(0, 1, 70) ** 2)[:, None] * (.004, -.013, .011); w = np.full(260, WIRE); out.append(Bar("link_open", P, (0, 0, 1), w, w, None, lo=8, rim="pent", isl="link_open", amp=.8, cell=.011, bev=.004, plain=True)); continue
        out.append(Bar("link_%d" % v, P, (0, 0, 1), w, w * .97, None, closed=True, lo=8, rim=("pent", "hex", "quad")[near], isl="link_%d" % v, amp=.8, cell=.011))
    _c[key] = out; return out

def link_at(name, a, b, n, roll, v, k=1.0, near=False, **kw):
    """link v with its long axis along a -> b (the points where it hangs in its neighbours), turned by roll degrees from lying flat on normal n"""
    x = unit(np.asarray(b, float) - a); n = unit(np.asarray(n, float) - (np.asarray(n, float) @ x) * x); y = np.cross(n, x); r = np.radians(roll); z = n * np.cos(r) + y * np.sin(r); return Copy(name, link_shapes(near)[v], (np.asarray(a) + b) / 2, np.stack([x, np.cross(z, x), z], 1), k, **kw)

def chain(path, normals, name="chain", roll=45.0, seed=3, slack=.965, **kw):
    """real interlocking links along a line: path (k,3) for the links' middle line, normals (k,3) away from what it lies on.
    Neighbours are turned by about 90 degrees to each other, both leaning on the surface. kw: bone, or W = function of points -> (n,52)"""
    path = np.asarray(path, float); pitch = (LINK_L - 2 * WIRE) * slack; n = int(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / pitch) + 1; r = None
    while r is None and n > 1: n -= 1; r = _joints(path, np.asarray(normals, float), pitch, n)
    return _links(name, *r, roll, seed, kw.pop("W", None), **kw)

# ------------------------------------------------------------------ shackles
def limb(bone, f, half, bvh, n=96, tilt=(0, 0), down=0.0):
    """section of a limb round its bone at share f (+ down metres): centre, axis, front and side directions, and its radius at nine places within +-half metres along it, per angle (0 = front, 90 = side).
    tilt = (degrees, angle round the limb): the section leans, that side of it is lowest"""
    P = body.bind(); a, b = P.heads["mixamorig:" + bone], P.tails["mixamorig:" + bone]; ax = unit(b - a); c = a + (b - a) * f + ax * down; g = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for th in (0, np.radians(tilt[0])):
        if th: q = np.radians(tilt[1]); ax = unit(np.cos(th) * ax - np.sin(th) * (np.cos(q) * X + np.sin(q) * Y))
        X = unit(np.array((0, -1., 0)) - ax * -ax[1]); Y = np.cross(ax, X); Y = Y * np.sign(Y[0] * (1 if c[0] > 0 else -1)); d = np.cos(g)[:, None] * X + np.sin(g)[:, None] * Y
        for _ in range(3): _, _, r = bvh.rays(np.tile(c, (n, 1)), d, 0, .3); c = c + (d * np.minimum(r, .2)[:, None]).mean(0)
    R = []
    for h in np.linspace(-half, half, 9): _, _, r = bvh.rays(np.tile(c + ax * h, (n, 1)), d, 0, .3); R.append(np.where(r < .3, r, 0))
    return c, ax, X, Y, g, np.array(R)

def forged_ring(g, R, gap, order=2):
    """near-round ring outside a section: smooth radius that clears it by at least gap"""
    A = np.stack([np.ones_like(g)] + [f(k * g) for k in range(1, order + 1) for f in (np.cos, np.sin)], 1); q = A @ np.linalg.lstsq(A, R, rcond=None)[0]; return q + max((R + gap - q).max(), 0)

def shackle(name, bone, sd, lock, eye, gap=.0045, stub=0, bvh=None, seed=1, tilt=(0, 0), down=0.0, rest=.0012, mended=False):
    """two forged half rings, hinge at one side, flanges with a pin at the other. lock, eye = degrees round the limb (0 front, 90 outside)
    tilt = (degrees, which side hangs lowest), down = metres further towards hand or foot, rest = how much nearer it lies to the limb on its low side.
    mended: half b broke long ago; its stump still sits on the hinge and a plainer, thinner band from another smith is lapped over it with two rivets"""
    kind = "wrist" if "Arm" in bone else "ankle"; f, H = design.SHACKLES[kind][1:]; T = .0092; od = 2 if kind == "wrist" else 4; rs = np.random.RandomState(seed); c, ax, X, Y, g, R = limb(bone, f, H / 2 + .002, bvh or flesh()[3], tilt=tilt, down=down); u9 = np.linspace(-1, 1, 9); taper = .75 * (forged_ring(g, R[6:].max(0), gap, od) - forged_ring(g, R[:3].max(0), gap, od)); rad = forged_ring(g, (R - u9[:, None] * taper / 2).max(0), gap, od); out = []; gp = np.r_[g, g[0] + 2 * np.pi]; rp = np.r_[rad, rad[0]]; sl = np.r_[taper, taper[0]] / (H + .004)         # sl: how much it widens per metre towards the hand or foot
    ring = lambda a, e: np.interp(a % (2 * np.pi), gp, rp) + e; pt = lambda a, e, h=0.0: c + (np.cos(a) * ring(a, e))[..., None] * X + (np.sin(a) * ring(a, e))[..., None] * Y + np.asarray(h)[..., None] * ax if np.ndim(a) else c + np.cos(a) * ring(a, e) * X + np.sin(a) * ring(a, e) * Y + h * ax
    lock = np.radians(lock); hinge = lock + np.pi * 1.0; rs.uniform(-.035, .035, 2); q = np.radians(tilt[1]); c = c - (np.cos(q) * X + np.sin(q) * Y) * rest
    def lip(x, a, b): e = np.abs(a) / np.maximum(np.abs(a).max(1, keepdims=True), 1e-9); return a, b + np.where(b > 0, .0030 * np.exp(-((1 - e) / .13) ** 2), 0)          # thickened, rolled rims
    for side in (1, -1):
        new = mended and side < 0; T_b = T * (.78 if new else 1); far = np.pi - .115; rb = .0088; u_ = np.linspace((rb + T / 2 + .0016) / rad.mean(), far - .20 * new, 200); a = lock + side * u_; q = pt(a, T_b / 2 + (T + .0006) * ss((u_ - far + .66) / .14) * new); t0 = unit(q[0] - q[3]); u = unit((q[0] - c) - ((q[0] - c) @ ax) * ax); u = unit(u - (u @ t0) * t0); ph = np.linspace(np.pi / 2, 0, 10)[:-1, None]                      # flange: the end turns outward, away from the limb
        bend = q[0] + t0 * rb * np.sin(ph) + u * rb * (1 - np.cos(ph)); st = bend[0] + u * np.linspace(.020, .003, 7)[:, None]; L = curve(np.vstack([st, bend[::2], q[2::10], q[-1:]]), 460); s_ = np.linspace(0, 1, 460); dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; k = ss((dist - .032) / .018)
        w = H * (.60 + .40 * k) * (1 + .012 * np.sin(s_ * 17 + seed)) * (1 if not new else .84 - .10 * ss((s_ - .93) / .07)); N = L - c; N = N - (N @ ax)[:, None] * ax; T_ = np.gradient(L, axis=0); N = np.cross(T_, ax) * side; N = N * np.sign((N[-1] @ (L[-1] - c))); an = np.arctan2((L - c) @ Y, (L - c) @ X) % (2 * np.pi); N = unit(N) - (np.interp(an, gp, sl) * k)[:, None] * ax; L = L + ax * (rs.uniform(-.0015, .0015) + .0010 * np.sin(s_ * 6 + side))[:, None]
        out.append(Bar("%s_half_%s" % (name, "a" if side > 0 else "b"), L, N, w, T_b, .0024 if not new else .0016, bone=bone, lo=8 if not new else [0, .045, .10, .28, .46, .62, .72, .80, 1], rim="shackle" if not new else "six", shape=lip if not new else None, uneven=.0010, amp=1.0, cell=.020, plain=True, hit=None if not new else .0011))
        if new:
            u_ = np.linspace(far - .52, far, 80); a = lock - u_; L = pt(a, T / 2); N = np.gradient(L, axis=0); N = np.cross(N, ax); N = N * np.sign((N * (L - c)).sum(1, keepdims=True)); an = a % (2 * np.pi); N = unit(N) - np.interp(an, gp, sl)[:, None] * ax; jag = .0040 * np.sin(np.linspace(0, 1, 80) * 60) * (np.arange(80) < 6); out.append(Bar(name + "_half_c", L, N, H * (1 - .10 * (np.arange(80) < 10)) + jag, T, .0024, bone=bone, lo=2, rim="shackle", shape=lip, uneven=.0014, amp=1.0, cell=.020, plain=True, hit=None))
            for j, h_ in enumerate((-.0165, .0150)): a_ = lock - (far - .34 - .035 * j); o = pt(a_, T + T_b + .0002, h_); n_ = unit(unit(pt(a_, 0) - c) - np.interp(a_ % (2 * np.pi), gp, sl) * ax); out.append(Dome("%s_mend_%d" % (name, j), o, n_, RIVET(.0098, .0058), bone=bone, lo=6, lo_rows=[1, 3, 5], isl="mend_%d" % j))
    # hinge: three knuckles and the pin that sticks out of them
    h = pt(hinge, .0098); u = unit(h - c); ax_ = ax; ax = unit(ax + u * np.interp(hinge % (2 * np.pi), gp, sl)); s_ = np.linspace(-.5, .5, 160); kn = 1 - .16 * np.exp(-((np.abs(s_) - .17) / .012) ** 2); out.append(Bar(name + "_hinge", h + ax * (s_ * (H + .003))[:, None], u, .0215 * kn, .0205 * kn, None, bone=bone, lo=1, rim="hex", bev=.003, uneven=.0004, plain=True)); out.append(Bar(name + "_hinge_pin", h + ax * (s_ * (H + .019))[:, None], u, .0088, .0088, None, bone=bone, lo=1, rim="four", bev=.003, uneven=.0004, plain=True)); ax = ax_
    # lock pin through both flanges, hammered over at one end, a bent tail at the other
    u = unit(pt(lock, 0) - c); tn = np.cross(ax, u); m = pt(lock, T / 2) + u * .0185; x = np.linspace(-.0190, .0165, 60); L = m + tn * x[:, None]; tail = m + tn * .0165; L = curve(np.vstack([L[::8], tail + tn * .006 - ax * .002, tail + tn * .0085 - ax * .012, tail + tn * .0070 - ax * .024]), 160); out.append(Bar(name + "_pin", L, u, .0112, .0112, None, bone=bone, lo=4, rim="pent", bev=.003, uneven=.0004, plain=True)); out.append(Dome(name + "_pin_head", m - tn * .0135, -tn, RIVET(.0125, .0085), bone=bone, lo=7, lo_rows=[0, 2, 3, 5], isl="pin_head_%d" % (seed % 2)))
    # eye: a staple driven through the band and riveted over
    if eye is not None:
        a = np.radians(eye); o = pt(a, T - .002); u = unit(pt(a, 0) - c); tn = np.cross(ax, u); g_ = np.linspace(-.10, np.pi + .10, 90); L = o + tn * (np.cos(g_) * .0165)[:, None] + u * (np.sin(g_) * .0225 - .001)[:, None]; w = .0118 * (1 + .35 * np.exp(-((np.abs(g_ - np.pi / 2) - np.pi / 2) / .22) ** 2)); out.append(Bar(name + "_eye", L, ax, w, w, None, bone=bone, lo=6, rim="pent", uneven=.0005, ends=(False, False)))
        if stub:                                                                      # what is left of his chain; hangs straight down when he stands
            B, S = body.bind(), body.stand(); i = body.IX[bone]; dn = unit(B.A[i] @ np.linalg.solve(S.A[i], np.array((0, 0, -1.)))); k = .84; p = o + u * (.0225 - .0118 / 2 - .001) ; sl = (LINK_L - 2 * WIRE) * k * .97; a0 = p - u * .0; J = [a0]; rs2 = np.random.RandomState(seed + 7)
            for j in range(stub): d = unit(dn + u * (.20 if j == 0 else .03) + rs2.uniform(-.07, .07, 3)); J.append(J[-1] + d * sl)
            for j in range(stub): out.append(link_at("%s_stub_%d" % (name, j), J[j], J[j + 1], tn if j % 2 == 0 else ax * .0 + np.cross(tn, dn), 90 + rs2.uniform(-14, 14) if j == 0 else 90 + rs2.uniform(-14, 14), 4 if j == stub - 1 else j % 4, k, bone=bone))
    return out

WRIST_R = ("RightForeArm", -1, 200, 70); LEAN_R = (6.0, 80)
def shackle_parts():
    import wraps; leg = {s: wraps.leg_support(s) for s in ("Left", "Right")}
    return (shackle("shackle_wrist_L", "LeftForeArm", 1, 205, 108, seed=11, tilt=(6.5, 300), mended=True) + shackle("shackle_wrist_R", *WRIST_R, stub=3, seed=12, tilt=LEAN_R)
          + shackle("shackle_ankle_L", "LeftLeg", 1, 190, 78, stub=3, bvh=leg["Left"], seed=13, tilt=(7.5, 94), down=-.007, gap=.0075) + shackle("shackle_ankle_R", "RightLeg", -1, 160, 40, bvh=leg["Right"], seed=14, tilt=(9.0, 100), down=.010, gap=.0075, rest=.0062))

# ------------------------------------------------------------------ the chain across his chest
ROBE = .035                                                                            # room for cloth while there is no robe yet
ARMS = [i for i, n in enumerate(body.NAMES) if "Arm" in n or "Hand" in n]
def torso():
    """what the chain lies on, in the STAND pose (that is how he is seen; the cloth and the arms are elsewhere in the bind pose): trunk without
    arms, legs and head, and all cloth that does not hang on the arms. -> ray caster, spare distance; its _W = weights for whatever lies there"""
    if "t" not in _c:
        import assemble; B0, S = body.bind(), body.stand(); x, t, W, _ = flesh(); x = assemble.repose(x, W, B0, S); no = [i for i, n in enumerate(body.NAMES) if n in ("Head",) or "Arm" in n or "Hand" in n or "Leg" in n or "Foot" in n or "Toe" in n]; X, T, off = [x], [t[~(W[:, no].sum(1) > .55)[t].any(1)]], ROBE; ww = (x, t, W); import wraps
        G = join([s.mesh("lo") for s in shackle("shackle_wrist_R", *WRIST_R, seed=12, tilt=LEAN_R)] + [p for p in wraps.arm_parts("lo", None) if p["name"].startswith(("strap_R", "buckle_R"))]); arm = kit.BVH(np.vstack([x, assemble.repose(G["co"].astype(float), G["W"].astype(float), B0, S)]), np.vstack([t[(W[:, [i for i in ARMS if body.NAMES[i].startswith("Right")]].sum(1) > .5)[t].all(1)], G["tris"] + len(x)]).astype(np.int32))      # the arm with everything on it
        for n in ("cloth_robe", "cloth_shred", "cloth_hood", "cloth_belt"):
            if os.path.exists(C + n + ".npz"):
                d = np.load(C + n + ".npz"); dw = d["W"].astype(float); dx = assemble.repose(d["co"].astype(float), dw, B0, S); T.append(d["tris"][~(dw[:, ARMS].sum(1) > .5)[d["tris"]].any(1)] + sum(len(a) for a in X)); X.append(dx)
                if n == "cloth_robe": off = 0; ww = (dx, d["tris"], dw)
        B = kit.BVH(np.vstack(X), np.vstack(T)); wb = kit.BVH(ww[0], ww[1])
        def weights(p):
            """a chain on the hood's hem must not nod with the head, nor swing with an arm: it always goes with the robe under it"""
            t, b, _ = wb.closest(p); w = np.einsum("nk,nkb->nb", b, ww[2][ww[1][t]]); w[:, ARMS + [body.IX["Head"], body.IX["Neck"]]] = 0; return w / np.maximum(w.sum(1, keepdims=True), 1e-9)
        B.weights, B.arm, B.nskin = weights, arm, len(T[0]); _c["t"] = (B, off)
    return _c["t"]

def outside(P, I, lat, off=(-.016, -.008, 0, .008, .016)):
    """how far from the inner points the outermost cloth (or skin) reaches, over a few parallel rays: (n, len(off)); nothing hit = 0. lat = sideways direction"""
    B, _ = torso(); o = unit(P - I); d = np.linalg.norm(P - I, axis=1); return np.stack([(lambda h: np.where(h[0] >= 0, d + .6 - h[2], 0))(B.rays(P + o * .6 + lat * k, -o, 0, .6 + d.max())) for k in off], 1)

def lie(outer, inner, lift, n=340):
    """the line a heavy chain takes over the trunk. outer = places it passes, somewhere outside; inner = a point inside the body for each. Only the outermost
    layer counts, so it never slips under the edge of an open cloth. -> points inside, directions outwards, distance at which it lies on what is there, distance the right arm leaves"""
    B, off = torso(); outer, inner = np.asarray(outer, float), np.asarray(inner, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(outer, axis=0), axis=1))]; f = CubicSpline(l, np.hstack([outer, inner]), bc_type="natural"); x = f(np.linspace(0, l[-1], 4000)); m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1))]; x = np.stack([np.interp(np.linspace(0, m[-1], n), m, x[:, k]) for k in range(6)], 1)
    P, I = x[:, :3], x[:, 3:]; o = unit(P - I); T = unit(np.gradient(P, axis=0)); lat = unit(np.cross(T, o)); H = outside(P, I, lat); cap = np.full(n, 9.)
    for k in (-.026, 0, .026): t, _, d = B.arm.rays(I + lat * k, o, 0, 1.); cap = np.minimum(cap, np.where((t >= 0) & (o[:, 0] < 0), d - .030, 9.))
    cap = gaussian_filter1d(np.minimum(minimum_filter1d(cap, 5, mode="nearest"), .70), 2.0, mode="nearest"); h = np.sort(H, 1)[:, -2]; h = np.where(h > 0, h, np.interp(np.arange(n), np.nonzero(h > 0)[0], h[h > 0]))
    return I, o, gaussian_filter1d(maximum_filter1d(h, 3, mode="nearest"), 1.0, mode="nearest") + lift + off, cap

def taut(I, o, h, hi):
    """a string pulled tight over a landscape: as straight as it can be without going below h or above hi; solved coarse to fine"""
    n = len(h); r = None; hi = np.maximum(h, hi)
    for k, it in ((8, 500), (4, 400), (2, 300), (1, 200)):
        i = np.unique(np.r_[np.arange(0, n, k), n - 1]); w = k + 1; lo_, hi_ = maximum_filter1d(h, w, mode="nearest")[i], np.maximum(maximum_filter1d(h, w, mode="nearest"), hi)[i]; r = np.clip(np.interp(i, *r) if r is not None else hi_, lo_, hi_); I_, o_ = I[i], o[i]
        for _ in range(it): q = I_ + o_ * r[:, None]; q = (q[:-2] + q[2:]) / 2; r[1:-1] = np.clip(((q - I_[1:-1]) * o_[1:-1]).sum(1), lo_[1:-1], hi_[1:-1])
        r = (i, r)
    return r[1]

class Carried:
    """a rigid part made in the stand pose, handed out where it is in the bind pose (exact: one weight row for the whole part)"""
    def __init__(s, p): s.p, s.name = p, p.name
    def mesh(s, level, res=HI):
        import assemble; d = dict(s.p.mesh(level, res)); d["co"] = assemble.repose(d["co"], np.repeat(np.asarray(d["W"], float)[None], len(d["co"]), 0), body.stand(), body.bind()); return d

RING_R, RING_W = .053, .024                        # the forged ring: radius of its middle line, wire
def big_link():
    if "big" not in _c:
        g = np.linspace(0, 2 * np.pi, 240, endpoint=False); a, b = (.100 - .0185) / 2, (.074 - .0185) / 2; P = np.stack([a * np.sign(np.cos(g)) * np.abs(np.cos(g)) ** .95 + .001 * np.sin(2 * g), b * np.sign(np.sin(g)) * np.abs(np.sin(g)) ** .85 * (1 - .07 * np.cos(g)), .0016 * np.sin(2 * g + 1)], 1); w = .0185 * (1 - .08 * np.abs(np.cos(g)) ** 6) + .0026 * np.exp(-((g - 1.9) / .22) ** 2); _c["big"] = Bar("link_big", P, (0, 0, 1), w, w, None, closed=True, lo=9, rim="hex", isl="link_big", amp=.8, cell=.012)
    return _c["big"]

# where the chain runs, in the STAND pose (x, y, z): from the ring across to the right hip, low round the side where the arm leaves room, up the back, over the left shoulder. In front it stays outside the hood's side (x >= .30 above z 2.25): that part of the hood turns with the head, the chain must not
WAY = ((.182, -.62, 1.950), (.080, -.62, 1.882), (-.045, -.60, 1.815), (-.170, -.56, 1.757), (-.290, -.52, 1.715), (-.410, -.42, 1.680), (-.520, -.25, 1.625), (-.565, -.05, 1.565), (-.545, .13, 1.550), (-.455, .30, 1.605), (-.320, .42, 1.735), (-.185, .44, 1.905), (-.060, .42, 2.095), (.055, .36, 2.290), (.155, .24, 2.460), (.250, .09, 2.580), (.335, -.10, 2.630), (.392, -.28, 2.620), (.432, -.45, 2.550), (.430, -.60, 2.420), (.368, -.69, 2.265), (.268, -.68, 2.100), (.182, -.62, 1.950))
def inner(p):
    """the point inside him a place on the chain's way is seen from"""
    x, y, z = p; u = ss((z - 1.85) / .45); return np.array([x * .42, -.06 - .10 * u, min(z - .02 * (1 - u), 2.24)])

def chest_parts():
    """ring on the left chest; chain from it across to the right hip, up the back, over the left shoulder and down to the ring again"""
    bv, off = torso(); hit = lambda o, d: (lambda t, b, s: np.where(t >= 0, s, 1.5))(*bv.rays(np.atleast_2d(o), np.atleast_2d(d), 0, 3)); way = [(np.array(p, float), inner(p)) for p in WAY]
    o0 = unit(way[0][0] - way[0][1]); q0 = way[0][0]; X = unit(np.cross((0, 0, 1.), o0)); Y = np.cross(o0, X); g = np.linspace(0, 2 * np.pi, 16, endpoint=False); D2 = [np.array([[0, 0]]), RING_R * np.stack([np.cos(g), np.sin(g)], 1)]
    for k in (1, -2): v = way[k][0] - q0; v = unit(np.array([v @ X, v @ Y])); D2.append(np.array([.075, .090, .105, .120])[:, None] * v)                                                  # the two big links lie in the ring's plane too
    D2 = np.vstack(D2); h = .3 - np.minimum.reduce([hit(q0 + o0 * .3 + (D2[:, :1] + a) * X + (D2[:, 1:] + b) * Y, np.tile(-o0, (len(D2), 1))) for a, b in ((0, 0), (.008, 0), (-.008, 0), (0, .008), (0, -.008))]); A = np.stack([D2[:, 0], D2[:, 1], np.ones(len(D2))], 1); wt = np.r_[np.full(17, 1.), np.full(8, 1.)]
    from scipy.optimize import linprog
    k = linprog(wt @ A, A_ub=-A, b_ub=-(h - .004), bounds=[(-.55, .55), (-.55, .55), (-1, 1)]).x; lift = k[2] + off + RING_W / 2 - .001; C0 = q0 + o0 * lift; cn = unit(o0 - X * k[0] - Y * k[1])                                   # the lowest plane that keeps clear of the cloth
    dip = np.array([0] * 5 + [.25, .7, 1, 1, .8, .35] + [0] * (len(way) - 11)); best = None
    for z in np.arange(0, -.235, -.02):                                             # beside the right arm it hangs as low as it must to find room between arm and robe
        w_ = [(p + (0, 0, z * d), q + (0, 0, z * d)) for (p, q), d in zip(way, dip)]; L_ = lie([w[0] for w in w_], [w[1] for w in w_], .0170); m = L_[3] < 8.; room = (L_[3] - L_[2])[m].min() if m.any() else 1.
        if best is None or room > best[0] + .002: best = (room, z, L_)
        if room > .010: break
    IN, N, h, cap = best[2]; n_ = len(h); at = lambda r: IN + N * r[:, None]; u = np.linspace(0, 1, n_); uu = np.linspace(0, 1, 2400); fine = lambda A: np.stack([np.interp(uu, u, A[:, i]) for i in range(A.shape[1])], 1)
    ri = RING_R - RING_W / 2; big = .100 - 2 * .0185 - .002; r_end = ri + big; pitch = LINK_L - 2 * WIRE; NN = unit(fine(N)); n = 0
    def toward(q): d = q - C0; return unit(d - (d @ cn) * cn)
    I_ = at(np.zeros(n_)); flat = ((C0 + cn * .004 - I_) @ cn) / np.maximum(N @ cn, .3); far = np.linalg.norm(at(flat) - C0, axis=1); own = np.where(np.minimum(np.arange(n_), np.arange(n_)[::-1]) > n_ // 5, 1, ss((far - .095) / .075))       # own: 0 beside the ring, where the chain stays level with it
    def cut(r, n):
        """joints of the links along the line at distances r"""
        r = flat + (r - flat) * own; p = curve(at(r), 2400); dist = np.linalg.norm(p - C0, axis=1); i0 = np.nonzero(dist[:800] > r_end)[0][0]; i1 = len(p) - 800 + np.nonzero(dist[-800:] > r_end)[0][-1]; q, Nq = p[i0:i1 + 1], NN[i0:i1 + 1]; L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); n = n or int(round(L / (pitch * .962))); lo, hi = .80, 1.0
        for _ in range(26):                                                        # as many whole links as fit, the slack shared out evenly
            s_ = (lo + hi) / 2; lo, hi = (lo, s_) if _joints(q, Nq, pitch * s_, n) is None else (s_, hi)
        return p, i0, i1, n, *_joints(q, Nq, pitch * lo, n)
    # settle every link: let it down until it touches, press it a little into the cloth, lift it out where it lies too deep, roll it out of the way of a fold
    tube = np.vstack([link_shapes()[0].P[::10] + d for d in (np.array((0, 0, WIRE / 2)), np.array((0, 0, -WIRE / 2)), np.array((0, WIRE / 2, 0)), np.array((0, -WIRE / 2, 0)))]); turn = None; k_ = len(tube)
    def under(M, o_):
        """how deep every link lies under the outermost cloth, seen from outside: (links, points), negative = above it"""
        V = np.concatenate([m.o + tube @ m.R.T for m in M]); O = np.repeat(o_, k_, 0); t, _, d = bv.rays(V + O * .5, -O, 0, .75); under.bare = (t < bv.nskin).reshape(len(M), k_); return np.where(t >= 0, .5 - d, -.25).reshape(len(M), k_)
    st = np.arange(n_); q_ = at(h); f_, _, _ = bv.rays(q_ + N * .5, -N, 0, 1.5); bare = gaussian_filter1d(maximum_filter1d(((f_ < bv.nskin) & (N[:, 1] < -.3)).astype(float), 5), 2.0); free = .003 + .035 * bare                 # how far it may stand off: it bridges the open belly, nothing else
    bite = lambda z: .0005 + .0045 * ss((z - 2.28) / .10)                              # how far its weight presses it into the cloth: most where it hangs over the shoulder
    for it in range(30):
        top = gaussian_filter1d(maximum_filter1d(h, 5, mode="nearest"), 1.6, mode="nearest"); r = taut(IN, N, np.minimum(h, cap), np.minimum(np.maximum(h, top) + free, cap))
        p, i0, i1, n, J, NJ = cut(r, n); o_ = unit(NJ[1:] + NJ[:-1]); c = (J[1:] + J[:-1]) / 2; press = bite(c[:, 2]); ki = np.array([np.argmin(((at(r) - x) ** 2).sum(1)) for x in c])
        if it in (8, 15, 22): turn = rolls(np.stack([np.sort(under(_links("x", J, NJ, 45.0, 3, turn=np.full(n, x)), o_), 1)[:, -4:].mean(1) + .00012 * abs(x) for x in ROLLS]))
        u_ = np.sort(under(_links("x", J, NJ, 45.0, 3, turn=turn), o_), 1); e = .5 * (u_[:, -1] + u_[:, -4]) - press; up = np.zeros(n_); dn = np.full(n_, -.02)
        for i in range(n):                                                         # contact lifts the whole stretch under a link; a stretch sinks only as far as every link on it allows
            m = np.abs(st - ki[i]) <= 3; wedged = own[m].min() < .6 or (h[m] > cap[m] - .001).any(); dn[m] = np.maximum(dn[m], 0 if wedged else e[i])
            if not wedged: up[m] = np.maximum(up[m], e[i])
        rest = r < h + .004; h = h + np.where(up > 0, np.minimum(up, .03), np.where(rest, .8 * np.minimum(dn, 0), 0)); h[:3] = h[3]; h[-3:] = h[-4]
    p, i0, i1, n, J, NJ = cut(r, n); J, turn = settle(J, NJ, turn, under, bite, tube, pitch); print("  chain: %d links, hangs %.0f mm lower at the hip, room beside the arm %.0f mm" % (n, -best[1] * 1e3, best[0] * 1e3 + 47))
    p = curve(np.vstack([J[:1] + (J[0] - J[1]), J, J[-1:] + (J[-1] - J[-2])]), 2400); Wp = gaussian_filter1d(bv.weights(p[::7]), 7., axis=0, mode="nearest"); Wp /= Wp.sum(1, keepdims=True); kt = cKDTree(p[::7]); wf = lambda q: Wp[kt.query(q)[1]]; a0, a1 = C0 + toward(J[0]) * ri + cn * .002, C0 + toward(J[-1]) * ri + cn * .006
    links = _links("chain", J, NJ, 45.0, 3, wf, turn=turn); w = lambda c_: wf(np.atleast_2d(c_))[0]; mk = lambda nm, a, b, nn, roll: Copy(nm, big_link(), *(lambda l: (l.o, l.R))(link_at(nm, a, b, nn, roll, 0)), 1.0, bone="Spine2", W=w((a + b) / 2))
    out = [mk("chain_ring_link_a", a0, J[0], cn, -47), *links, mk("chain_ring_link_b", J[-1], a1, cn, 47 if n % 2 else -47)]
    g = np.linspace(0, 2 * np.pi, 400, endpoint=False); X = unit(np.cross((0, 0, 1.), cn)); Y = np.cross(cn, X); t1 = toward(J[-1]); tilt = .010                              # its upper edge is lifted by the link it hangs in
    rr = RING_R * (1 + .018 * np.cos(2 * g + .7) + .010 * np.cos(3 * g)); d = np.cos(g)[:, None] * X + np.sin(g)[:, None] * Y; P = C0 + d * rr[:, None] + cn * (.002 + tilt * (d @ t1) + .0012 * np.sin(2 * g))[:, None]; wt = np.exp(-((g - 4.4) / .10) ** 2); w_ = RING_W * (1 + .03 * np.sin(3 * g)) + .0030 * np.exp(-((g - 4.4) / .26) ** 2) - .0022 * wt
    for e in (t1, toward(J[0])): a = np.arccos(np.clip(d @ e, -1, 1)); w_ = w_ - .0028 * np.exp(-(a / .16) ** 2)                                                                         # worn where the links ride
    out.append(Bar("ring", P, cn, w_, w_, None, closed=True, bone="Spine2", W=w(C0), lo=15, rim="oct", hit=.0007)); return [Carried(p) for p in out]

ROLLS = np.arange(-36, 37, 6.)
def rolls(D):
    """best roll of every link out of ROLLS, D (roll, link) = what each costs (m); neighbours have to stay near a right angle to each other or their wires would run through one another"""
    P = .000016 * (ROLLS[:, None] - ROLLS[None]) ** 2; c = D[:, 0]; back = []
    for j in range(1, D.shape[1]): q = c[:, None] + P; k = q.argmin(0); back.append(k); c = q[k, np.arange(len(ROLLS))] + D[:, j]
    i = [int(c.argmin())]
    for k in back[::-1]: i.append(int(k[i[-1]]))
    return ROLLS[i[::-1]]

def settle(J, NJ, turn, under, bite, tube, pitch, steps=90):
    """the last centimetre, joint by joint: every joint sinks along its normal until one of the two links it holds bites into the cloth as deep as it should, and is
    lifted where one lies too deep; the links keep their length (they may close up by 8 per cent), both ends stay. Over the open belly it stays taut, 14 mm or more off the skin,
    which moves under it when he breathes and bends.
    -> joints, roll of every link in degrees"""
    n = len(J) - 1; J = J.copy(); o = unit(NJ); fro, bac = tube[:, 0] < .006, tube[:, 0] > -.006; top = lambda u: np.sort(u, 1)[:, -3:].mean(1)
    for it in range(steps):
        oL = unit(o[1:] + o[:-1])
        if it % 15 == 5 and it < steps - 12: turn = rolls(np.stack([top(under(_links("x", J, NJ, 45.0, 3, turn=np.full(n, x)), oL)) + .00010 * abs(x) + .0004 * (x != turn) for x in ROLLS]))
        u = under(_links("x", J, NJ, 45.0, 3, turn=turn), oL); u = u + .014 * under.bare; a, b = top(u[:, fro]), top(u[:, bac]); e = np.maximum(np.r_[a, -.25], np.r_[-.25, b]) - bite(J[:, 2]); q = under.bare.mean(1) > .5; air = (e < 0) & np.r_[q, False] & np.r_[False, q] | (e < -.055); mv = np.where(air, 0, np.clip(e * .5, -.004, .008)) * (1 - .5 * it / steps); mv[[0, -1]] = 0; J = J + o * mv[:, None]
        g = .5 * (J[2:] + J[:-2]) - J[1:-1]; J[1:-1] += np.where(air[1:-1, None], .5, .06) * g
        for _ in range(30):
            for k in (0, 1):
                i = np.arange(k, n, 2); d = J[i + 1] - J[i]; l = np.linalg.norm(d, axis=1); w = np.clip(l, .92 * pitch, 1.0 * pitch); c = d * ((l - w) / l)[:, None]; wa, wb = np.where(i == 0, 0, np.where(i + 1 == n, 1, .5)), np.where(i + 1 == n, 0, np.where(i == 0, 1, .5)); J[i] += c * wa[:, None]; J[i + 1] -= c * wb[:, None]
    return J, turn

def _joints(path, normals, pitch, n):
    """n + 1 points at equal straight distances along a line, None when the line is too short"""
    J, N, i = [path[0]], [normals[0]], 0
    for _ in range(n):
        d = np.linalg.norm(path[i:] - J[-1], axis=1); k = np.nonzero(d >= pitch)[0]
        if not len(k): return None
        k = i + k[0]; a, b = path[k - 1], path[k]; da, db = np.linalg.norm(a - J[-1]), np.linalg.norm(b - J[-1]); J.append(a + (b - a) * np.clip((pitch - da) / max(db - da, 1e-9), 0, 1)); N.append(normals[k]); i = k - 1
    return np.array(J), np.array(N)

def _links(name, J, N, roll, seed, W=None, turn=None, **kw):
    rs = np.random.RandomState(seed); out = []; sway = 0.0; wa = W((J[1:] + J[:-1]) / 2) if W else None
    for i in range(len(J) - 1):
        sway = .75 * sway + rs.uniform(-8, 8); m = dict(kw)
        if W: m["W"] = wa[i]; m["bone"] = body.NAMES[int(np.argmax(wa[i]))]
        c_ = (J[i] + J[i + 1]) / 2; m["near"] = 0 if not W else 1 if min(i, len(J) - 2 - i) < 1 else 2 if c_[2] > 2.28 or c_[0] < -.30 or c_[1] > -.1 else 0; out.append(link_at("%s_%02d" % (name, i), J[i], J[i + 1], N[i] + N[i + 1], (roll if i % 2 == 0 else roll - 90) + (sway + rs.uniform(-6, 6)) * (1 if turn is None else .4) + (0 if turn is None else turn[i]), rs.randint(4), **m))
    return out

# ------------------------------------------------------------------ everything
def shapes():
    """all bars and domes, before meshing"""
    return cage_parts() + shackle_parts() + chest_parts()

def build(level="hi", res=None): return [s.mesh(level, res or HI) for s in shapes()]

def join(parts):
    """one mesh of many parts: co, tris, W, part (per vertex), names, uv, isl (ids per triangle), islands, col"""
    n = np.cumsum([0] + [len(p["co"]) for p in parts]); W = np.zeros((n[-1], len(body.NAMES)), np.float32)
    for p, a, b in zip(parts, n, n[1:]):
        if "W" in p: W[a:b] = p["W"]
        else: W[a:b, body.IX[p["bone"]]] = 1
    isl = np.concatenate([p["isl"] for p in parts]); names, ids = np.unique(isl, return_inverse=True)
    return dict(co=np.concatenate([p["co"] for p in parts]).astype(np.float32), tris=np.concatenate([p["tris"] + a for p, a in zip(parts, n)]).astype(np.int32), W=W, part=np.repeat(np.arange(len(parts)), np.diff(n)).astype(np.int16), names=np.array([p["name"] for p in parts]), uv=np.concatenate([p["uv"] for p in parts]).astype(np.float32), isl=ids.astype(np.int16), islands=names, **(dict(col=np.concatenate([p["col"] for p in parts]).astype(np.float32)) if "col" in parts[0] else {}))

def save(path, parts, **more): j = join(parts); np.savez(path, **j, **more); return j

if __name__ == "__main__":
    import time; t = time.time(); S = shapes(); print("shapes", len(S), "%.1f s" % (time.time() - t))
    hi = [s.mesh("hi", HI) for s in S]; j = save(C + "iron.npz", hi); print("hi", len(j["co"]), "vertices", len(j["tris"]), "triangles", "%.1f s" % (time.time() - t))
    lo = [s.mesh("lo") for s in S]; k = save(C + "iron_lo.npz", lo); g = {}
    for p in lo: q = p["name"].split("_")[0]; g[q] = g.get(q, 0) + len(p["tris"])
    print("lo", len(k["tris"]), g, "%.1f s" % (time.time() - t))
