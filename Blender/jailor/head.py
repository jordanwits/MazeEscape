"""The Jailor's head, sculpted on the finest level of the base body in head space (unit-scale rest, face towards -y, z up).
An old prisoner of 55 to 60: heavy bone under slack skin, a nose broken flat, his LEFT side (+x) burnt long ago, his right side cut
and stitched badly. Every line is one named change, so a note such as 'the nose is too crooked' maps to one place.

    python head.py pictures draws the portraits from what is in the cache: renders/hd_portrait_bare.png and hd_portrait_cage.png
    python head.py          writes cache/d_head.npz (d: rest displacement of the L3 body on top of d_bulk, plus paint masks) and
                            cache/eyes.npz (both eyeballs, the teeth and the gum behind the pulled lip: co, tris, col, part)"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit, body, design
import scipy.ndimage as nd, scipy.sparse as sp
from sculpt import Clay, ss, fbm
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
noise = kit.noise3
C = HERE + "/cache/"; EYE0 = design.EYE.copy()
SINK = .0022                                               # the eyeballs sit this much deeper than in the base head
EYE = EYE0 + (0, SINK, -.0002); BALL = .0121; M_ = np.array([-1., 1, 1])
gauss = lambda x: np.exp(-x * x)

def head_part():
    co, t = body.load(3); f = C + "d_bulk.npz"; b = np.load(f)["d"] if os.path.exists(f) else np.zeros_like(co)
    keep = (co[t][:, :, 2].min(1) > 1.36) & (np.abs(co[t][:, :, 0]).max(1) < .17); t = t[keep]; u, inv = np.unique(t, return_inverse=True)
    return (co + b)[u], inv.reshape(-1, 3).astype(np.int32), u, len(co), co[u, 2]

class Face(Clay):
    """Clay with paths drawn from the front or the side and work limited to the points near them"""
    def __init__(s, co, t): s.age, s.bvh = 9, None; super().__init__(co, t); s.r0 = s.co.copy()
    def recalc(s): super().recalc(); s.age += 1
    def tree(s):
        """search tree of the surface; may lag a few changes behind, hits are always evaluated on the present shape"""
        if s.age > 4: s.bvh = kit.BVH(s.co, s.tris); s.age = 0
        return s.bvh
    def broad(s, it=12):
        """normals of the larger form, so a mark laid over a bumpy place rises evenly"""
        s.recalc(); n = s.n
        for _ in range(it): n = s.L @ n
        return n / np.linalg.norm(n, axis=1, keepdims=True)
    # ---- paths
    def front(s, q):
        """points (x, z) as seen from the front -> on the surface"""
        q = np.asarray(q, float); o = np.c_[q[:, 0], np.full(len(q), -.30), q[:, 1]]; i, b, _ = s.tree().rays(o, np.tile((0., 1, 0), (len(q), 1))); assert (i >= 0).all(), "path leaves the face"; return np.einsum("nk,nkj->nj", b, s.co[s.tris[i]])
    def turned(s, q):
        """points (degrees round the head, z): 0 = straight ahead, 90 = his left ear"""
        q = np.asarray(q, float); a = np.radians(q[:, 0]); d = np.c_[np.sin(a), -np.cos(a), 0 * a]; c = np.array([0, -.055, 0]) + np.c_[0 * a, 0 * a, q[:, 1]]; i, b, _ = s.tree().rays(c + d * .3, -d); assert (i >= 0).all(); return np.einsum("nk,nkj->nj", b, s.co[s.tris[i]])
    def line(s, P, step=.0004):
        """smooth curve through the points, laid on the surface: positions and share of the length"""
        P = np.asarray(P, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(int(l[-1] / step), 4); u = np.linspace(0, l[-1], n)
        q = CubicSpline(l, P)(u) if len(P) > 2 else P[0] + (P[-1] - P[0]) * (u / l[-1])[:, None]; i, b, _ = s.tree().closest(q); return np.einsum("nk,nkj->nj", b, s.co[s.tris[i]]), u / l[-1], l[-1]
    def at(s, F, q):
        """a per-point field at places on the surface"""
        i, b, _ = s.tree().closest(q); return np.einsum("nk,nkj->nj", b, F[s.tris[i]])
    def near(s, q, reach):
        """indices of the points within reach of the curve q, their distance, which curve point is nearest"""
        i = np.nonzero(((s.co > q.min(0) - reach) & (s.co < q.max(0) + reach)).all(1))[0]; d, k = cKDTree(q).query(s.co[i], distance_upper_bound=reach); m = np.isfinite(d); return i[m], d[m], k[m]
    # ---- marks
    def fold(s, P, w, dep, lip=.35, taper=(.25, .35), bank=0, wob=.12, seed=1):
        """a skin fold: groove of half width w, dep deep; bank = +1/-1 raises only the outer or the inner side (outer = away from x = 0)"""
        s.recalc(); q, u, L = s.line(P); i, d, k = s.near(q, w * 4.2); t = u[k]; end = ss(t / max(taper[0], 1e-6)) * ss((1 - t) / max(taper[1], 1e-6)); W = w * (1 + wob * noise(np.c_[t * L * 160, 0 * t, 0 * t], seed)); r = d / W
        b = 1.
        if bank: sd = np.sign((np.abs(s.co[i, 0]) - np.abs(q[k, 0]))); b = .5 + .5 * np.tanh(sd * r * bank * 2.)
        s.co[i] += s.n[i] * (dep * end * (-gauss(r / .72) + lip * b * gauss((r - 1.75) / .85)))[:, None]
    def pair(s, P, w, dep, L=1., R=1., **k):
        """the same fold on both sides with its own strength left (burnt) and right"""
        P = np.asarray(P, float)
        if L: s.fold(P, w, dep * L, **k)
        if R: s.fold(P * M_, w, dep * R, **{**k, "seed": k.get("seed", 1) + 50})
    def band(s, P, w, h, seed=0, taper=(.12, .12), flare=1.0, moat=.35):
        """a ropy strand of scar tissue: a rounded ridge that flares and sinks into the skin at both ends, with a hollow beside it"""
        nb = s.broad(); q, u, L = s.line(P); W = w * (1 + flare * np.abs(2 * u - 1) ** 3 + .22 * noise(np.c_[u * L * 90, 0 * u, 0 * u], seed)); i, d, k = s.near(q, W.max() * 3.6); t = u[k]; r = d / W[k]
        end = ss(t / taper[0]) * ss((1 - t) / taper[1]); H = h * (1 + .30 * noise(np.c_[t * L * 120, 0 * t + 5, 0 * t], seed + 9)); s.co[i] += nb[i] * (end * H * (np.exp(-np.abs(r / .85) ** 2.6) - moat * gauss((r - 1.9) / .8)))[:, None]; s.mark("rope", i, end * gauss(r))
    def scar(s, P, w=.0017, h=.0008, sew=(.06, .94), arm=.0052, seed=0, taper=(.08, .14), step=.0005, stitches=True):
        """an old cut that was sewn badly: a flat pale strip, here slightly proud, there sunk, one edge healed higher than the other. Of the stitches some left a line,
        some half a line, some only the two holes, and a third nothing; they sit where a shaking hand put them (4 to 13 mm apart, 7 to 22 in the world)"""
        rng = np.random.default_rng(seed); nb = s.broad(6); q, u, L = s.line(P); T = np.gradient(q, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); i, d, k = s.near(q, w * 6); t = u[k]; W = w * (1 + .38 * noise(np.c_[t * L * 160, 0 * t, 0 * t], seed)); r = d / W; end = ss(t / taper[0]) * ss((1 - t) / taper[1])
        side = np.sign((np.cross(T[k], nb[i]) * (s.co[i] - q[k])).sum(1)); lie = np.clip(.30 + 1.15 * noise(np.c_[t * L * 95, 0 * t + 3, 0 * t], seed + 4), -.55, 1.)          # along its length: proud 1 .. sunk -.55
        s.co[i] += nb[i] * (end * (h * lie * np.exp(-np.abs(r) ** 3.2) - .38 * h * gauss((r - 1.35) / .40) + step * np.tanh(side * r * 1.6) * np.exp(-(r / 2.6) ** 2) + .16 * h * noise(s.co[i] * 700, seed + 5) * gauss(r / .9)))[:, None]; s.mark("scar", i, end * gauss(r / 1.10))
        if not stitches: return
        N = s.n; a = L * sew[0] + rng.uniform(.001, .004)
        while a < L * sew[1]:
            j = int(a / L * (len(q) - 1)); a += rng.uniform(.0042, .0128); kind = rng.uniform()
            if kind < .33: continue
            n = N[i[((s.co[i] - q[j]) ** 2).sum(1).argmin()]]; c = np.cross(T[j], n); c /= np.linalg.norm(c); c = c + T[j] * rng.uniform(-.75, .75); A, B = arm * rng.uniform(.45, 1.25, 2)
            if .60 < kind < .80: A *= .12
            z = s.line(np.array([q[j] - c * A, q[j], q[j] + c * B]), .0003); uu, z = z[1], z[0]; ends = (z[0], z[-1]) if A > .3 * B else (z[-1],)
            if kind < .80: ii, dd, kk = s.near(z, w * 1.6); x = uu[kk]; g = gauss(dd / (w * .40)) * ss(x / .2 if A > .3 * B else 1) * ss((1 - x) / .2); s.co[ii] -= nb[ii] * (h * .55 * g)[:, None]; s.mark("scar", ii, .55 * g)          # the thread has cut in: a fine groove, not a bar
            for p in ends: ii, dd, _ = s.near(p[None], w * 1.8); s.co[ii] -= nb[ii] * (h * (1.0 * gauss(dd / (w * .42)) - .30 * gauss((dd / w - .95) / .35)))[:, None]; s.mark("stitch", ii, gauss(dd / (w * .5)))
    def web(s, P, h, S, core=.0010, taper=(.14, .24), seed=0, cord=.38, wander=.0011, forks=(5, .45), step=.0):
        """a fold of the burn: the tight skin stands up like cloth over a string, steep at the crest and long at the foot, and it frays into smaller ones.
        step: how much higher the skin lies on the left of the path. Collected in s.webs, laid on by stretch()"""
        rng = np.random.default_rng(900 + seed); q, u, L = s.line(P); T = np.gradient(q, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12); c = np.cross(T, s.at(s.n, q)); w = ss(u / .15) * ss((1 - u) / .15) * wander * (1.5 * noise(np.c_[u * L * 48, 0 * u, 0 * u], seed + 70) + .6 * noise(np.c_[u * L * 130, 0 * u, 0 * u], seed + 71))
        q, u, L = s.line((q + c * w[:, None])[:: 6])
        for j in range(forks[0] if forks else 0):
            a = rng.uniform(.10, .92); n = int(a * (len(q) - 1)); e = rng.choice((-1, 1)); far = min(rng.uniform(.0070, .0170), .45 * L); sp = rng.uniform(.28, .62); go = 1 if rng.uniform() < .75 else -1; t0, c0 = T[min(n, len(T) - 1)], c[min(n, len(c) - 1)]
            m = np.linspace(0, 1, 5)[:, None]; s.web(q[n] + far * (m * go * t0 + sp * e * (m ** 1.35) * c0), h * forks[1] * rng.uniform(.55, 1.15), S * .50, core * .72, (.03, .75), seed * 31 + j + 7, cord, wander * .5, None)
        i, d, k = s.near(q, S * 4.5); t = u[k]; end = ss(t / taper[0]) * ss((1 - t) / taper[1]); H = h * (1.16 + .42 * noise(np.c_[t * L * 62, 0 * t + 5, 0 * t], seed + 9)); core = core * (.80 + 1.5 * ss(.30 + 1.25 * noise(np.c_[t * L * 44, 0 * t + 11, 0 * t], seed + 15)))          # here a wire, there a flat ribbon
        T = np.gradient(q, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12); side = np.sign((np.cross(T[k], s.n[i]) * (s.co[i] - q[k])).sum(1)); W = S * (1 + .25 * noise(np.c_[t * L * 55, 0 * t, 0 * t], seed) + side * np.clip(1.3 * noise(np.c_[t * L * 38, 0 * t + 9, 0 * t], seed + 1), -.6, .6)); v = H * end * ((1 - cord) * np.exp(-(np.sqrt(d * d + core * core) - core) / W) + cord * np.exp(-np.abs(d / (1.75 * core)) ** 2.4))
        a = t * L + (.35 + .5 * noise(np.c_[t * L * 60, side * 2, 0 * t], seed + 2)) * d; crowd = ss((noise(np.c_[t * L * 62, side * 3 + 7, 0 * t], seed + 3) + .30) / .45); p = end * crowd * np.exp(-(d / (1.05 * S)) ** 2) * (1 - .8 * gauss(d / (1.1 * core))) * ss(h / .0012) * (.35 - gauss(noise(np.c_[a * 235 + .8 * noise(np.c_[a * 90, 0 * t, side], seed + 8), d * 34, side], seed + 6) / .17)) * np.clip(.55 + 1.3 * noise(np.c_[a * 120, 0 * t + 4, side], seed + 12), .1, 1.4)          # fine puckers run into it from both sides
        if forks is None: p = p * .3
        F, Q, Z = s.__dict__.setdefault("webs", tuple(np.zeros(len(s.co)) for _ in range(3))); Z[i] += step * end * np.tanh(side * d / (1.2 * core)) * np.exp(-(d / (2.2 * S)) ** 2); m = v > F[i]; F[i[m]] = v[m]; b = np.abs(p) > np.abs(Q[i]); Q[i[b]] = p[b]; s.mark("rope", i, end * gauss(d / (1.9 * core)) * ss(h / .0012))
    def stretch(s, pucker=.00042):
        nb = s.broad(14); F, Q, Z = s.__dict__.pop("webs"); s.co += nb * (F + pucker * Q + Z)[:, None]
    def press(s, P, w, dep, seed=0, taper=(.10, .10), rim=.5, callus=1.):
        """where iron has lain for decades: a shallow flat-bottomed track, polished, with thickened skin along both edges"""
        nb = s.broad(16); q, u, L = s.line(P, .0008); i, d, k = s.near(q, w * 2.6); t = u[k]; end = ss(t / taper[0]) * ss((1 - t) / taper[1]); r = d / (w * (1 + .10 * noise(np.c_[t * L * 60, 0 * t, 0 * t], seed))); z = np.zeros(len(s.co)); z[i] = end * np.exp(-np.abs(r) ** 6); s.melt(z, 12, .6)
        s.co[i] += nb[i] * (end * dep * (-np.exp(-np.abs(r / .95) ** 6) * (1 + .35 * noise(s.co[i] * 90, seed + 1)) + rim * (1 + .8 * noise(s.co[i] * 120, seed + 2)) * gauss((r - 1.28) / .26)))[:, None]; s.mark("callus", i, callus * end * np.clip(np.exp(-np.abs(r / 1.05) ** 6) * .8 + gauss((r - 1.28) / .3), 0, 1))
    def mark(s, name, i, v):
        m = s.__dict__.setdefault("masks", {}); a = m.setdefault(name, np.zeros(len(s.co))); np.maximum.at(a, i, v)
    def melt(s, m, it, lam=.7, even=False):
        """relaxes the surface itself under the mask; angle weights by default (no drift along the skin), even=True untangles crumpled parts"""
        if even: s.smooth(m, it, lam); return
        i = np.nonzero(m > 1e-3)[0]; on = np.zeros(len(s.co), bool); on[i] = True; t = s.tris[on[s.tris].any(1)]; I, J, V = [], [], []
        for k in range(3): a, b, o = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]; u, v = s.co[a] - s.co[o], s.co[b] - s.co[o]; w = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-14), .03, 8); I += [a, b]; J += [b, a]; V += [w, w]
        L = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (len(s.co),) * 2)[i]; L = sp.diags(1 / np.asarray(L.sum(1)).ravel()) @ L; w = (m[i] * lam)[:, None]
        for _ in range(it): s.co[i] += w * (L @ s.co - s.co[i])
    def soften(s, ref, sig, m=None, h=.0016):
        """let the last changes flow into each other: blurs the displacement since ref in space (sig metres), so the anatomy of the base stays crisp"""
        D = s.co - ref; lo = ref.min(0) - 4 * h; dim = np.ceil((ref.max(0) - lo) / h).astype(int) + 5; q = (ref - lo) / h; i = np.floor(q).astype(int); f = q - i; F = np.zeros((4,) + tuple(dim)); K = []
        if not hasattr(s, "area"): p = s.co[s.tris]; a = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1); s.area = np.bincount(s.tris.ravel(), np.repeat(a, 3), len(s.co)); s.area /= s.area.mean()
        for c in np.ndindex(2, 2, 2): w = np.prod(np.where(c, f, 1 - f), 1); j = tuple((i + c).T); K.append((j, w)); np.add.at(F[3], j, w * s.area); [np.add.at(F[k], j, w * s.area * D[:, k]) for k in range(3)]
        for k in range(4): F[k] = nd.gaussian_filter(F[k], sig / h, mode="constant", truncate=3.)
        S = sum(w[:, None] * F[(slice(None),) + j].T for j, w in K); E = S[:, :3] / np.maximum(S[:, 3:], 1e-12); s.co = ref + (E if m is None else D + m[:, None] * (E - D))
    def drape(s, P, up, Lu, dn, Ld, w=.0012, taper=(.25, .30), sharp=0., reach=None):
        """skin hanging over a line: LEFT of the way the path runs (seen from outside) it swells by up and thins out over Lu, on the right it sinks by dn over Ld;
        w = how sudden the step is, sharp = depth of the crease in the corner"""
        nb = s.broad(6); q, u, L = s.line(P); T = np.gradient(q, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); nq = s.at(nb, q); left = np.cross(nq, T); left /= np.linalg.norm(left, axis=1, keepdims=True)
        i, d, k = s.near(q, reach or 3.2 * max(Lu, Ld)); v = s.co[i] - q[k]; sd = (v * left[k]).sum(1); t = u[k] + 0.; end = ss(t / max(taper[0], 1e-6)) * ss((1 - t) / max(taper[1], 1e-6)); past = np.abs((v * T[k]).sum(1)) / np.maximum(d, 1e-9); end = end * (1 - ss((past - .55) / .4) * (d > .001))
        st = .5 + .5 * np.tanh(sd / w); h = up * st * np.exp(-(np.maximum(sd, 0) / Lu) ** 1.6) - dn * (1 - st) * np.exp(-(np.maximum(-sd, 0) / Ld) ** 1.6) - sharp * gauss(sd / w * .8); h *= np.exp(-(np.maximum(d - np.abs(sd), 0) / max(Lu, Ld)) ** 2)
        s.co[i] += nb[i] * (h * end)[:, None]
    def drapes(s, P, up, Lu, dn, Ld, L=1., R=1., **k):
        """both sides; the path is given for his left"""
        P = np.asarray(P, float); sh = k.pop("sharp", 0.)
        if L: s.drape(P, up * L, Lu, dn * L, Ld, sharp=sh * L, **k)
        if R: tp = k.pop("taper", (.25, .30)); s.drape((P * M_)[::-1], up * R, Lu, dn * R, Ld, sharp=sh * R, taper=tp[::-1], **k)
    def ball(s, c, r): return np.linalg.norm((s.co - c) / r, axis=1)


# ---------------------------------------------------------------- the skull, the slack flesh on it, the nose
def bones(c):
    g, inf = c.grab, c.inflate; r0 = c.co.copy(); x, y, z = r0.T; front = ss((-.045 - y) / .05)
    # the lower face is long: nose stays, mouth and chin go down
    c.co[:, 2] -= (.0034 * ss((1.531 - z) / .026) + .0022 * ss((1.494 - z) / .022)) * front * ss((z - 1.418) / .036)
    # few teeth left: the mouth has sunk in, the chin comes up and out in front of it
    g((0, -.150, 1.4995), (.044, .036, .0250), (0, .0052, 0), sym=False)
    g((0, -.147, 1.4660), (.036, .034, .0220), (0, -.0080, .0006), sym=False); g((.019, -.140, 1.4640), (.020, .026, .0180), (.0036, -.0030, -.0004))
    # heavy jaw: broad corners, a bony lower edge
    inf((.063, -.055, 1.492), (.034, .055, .036), .0072); inf((.050, -.092, 1.468), (.032, .044, .022), .0034)
    # skull: narrow above, ridged temples, flat hard forehead
    inf((.074, -.094, 1.604), (.036, .040, .048), -.0085)
    g((.034, -.128, 1.632), (.036, .036, .030), (0, -.0030, 0))
    # brow: one heavy bar of bone over both eyes
    g((.022, -.143, 1.5945), (.032, .030, .0165), (0, -.0105, -.0014)); g((.046, -.129, 1.5930), (.024, .030, .0165), (.0030, -.0090, -.0036))
    g((0, -.144, 1.5930), (.020, .028, .0180), (0, -.0070, -.0010), sym=False); inf((0, -.140, 1.6120), (.060, .026, .0100), -.0026, sym=False)
    # eyes deep in their sockets
    for s in (1, -1): c.co[:, 1] += SINK * ss(c.fall(EYE0 * (s, 1, 1), (.032, .032, .0230), .9) * 1.8)
    inf((.0185, -.128, 1.5815), (.0130, .018, .0100), -.0050); inf((.0480, -.120, 1.5820), (.0130, .018, .0085), -.0024)      # hollow between brow and lid
    inf((.0300, -.130, 1.5585), (.0260, .022, .0100), -.0040)                                   # and below the eye
    # cheekbones stand out, everything under them has fallen in
    g((.0560, -.112, 1.5545), (.0260, .034, .0165), (.0046, -.0072, .0004)); inf((.072, -.080, 1.5580), (.020, .044, .0140), .0050)
    inf((.0560, -.103, 1.5180), (.0300, .052, .0280), -.0118); inf((.0660, -.075, 1.5290), (.024, .040, .0230), -.0055)
    c.soften(r0, .0055); return c

def nose(c):
    g, inf = c.grab, c.inflate; r0 = c.co.copy(); x, y, z = r0.T; on = ss((-.124 - y) / .012)
    # bridge knocked flat and wide: the bones healed towards his right, the tip hangs back to the left
    w = np.exp(-((z - 1.5630) / .0120) ** 2) * np.exp(-(x / .022) ** 4) * on; c.co[:, 0] += .42 * x * w; c.co[:, 1] += .0110 * np.exp(-((z - 1.5595) / .0095) ** 2) * np.exp(-(np.abs(x) / .0170) ** 3) * on
    b = np.exp(-(x / .021) ** 4) * on; c.co[:, 0] += b * (-.0044 * np.exp(-((z - 1.5640) / .0095) ** 2) + .0030 * np.exp(-((z - 1.5400) / .0115) ** 2))
    g((0, -.165, 1.5400), (.026, .030, .0190), (0, .0012, -.0040), sym=False); inf((0, -.162, 1.5405), (.0210, .024, .0165), .0036, sym=False)          # broad drooping tip
    inf((.0160, -.149, 1.5370), (.0125, .020, .0135), .0036); g((.0165, -.148, 1.5370), (.012, .016, .013), (.0036, .0006, .0008))                   # thick wings
    c.soften(r0, .0026); r0 = c.co.copy(); g((-.0050, -.147, 1.5700), (.0085, .012, .0075), (-.0008, -.0034, 0), sym=False); g((.0030, -.150, 1.5525), (.0070, .012, .0060), (.0004, -.0016, 0), sym=False); c.soften(r0, .0013); return c          # callus where the bone knitted

def flesh(c):
    """what age does to it: weight that has slid down and the folds between"""
    g, inf = c.grab, c.inflate; r0 = c.co.copy(); F = c.front
    inf((.0420, -.124, 1.5340), (.0220, .030, .0250), .0052); g((.0400, -.126, 1.5260), (.022, .028, .024), (0, -.0006, -.0038))          # cheek pads hang beside the mouth
    inf((.0480, -.098, 1.4800), (.0230, .042, .0210), .0062); g((.0490, -.096, 1.4720), (.026, .042, .022), (.0008, -.0004, -.0062))       # jowls
    g((0, -.105, 1.4560), (.040, .048, .022), (0, 0, -.0060), sym=False)                                                                    # slack under the chin
    c.soften(r0, .0045)
    # the line from the nose round the mouth, and on down to the jaw
    c.drapes(F([(.0225, 1.5470), (.0262, 1.5400), (.0318, 1.5290), (.0372, 1.5170), (.0398, 1.5040), (.0392, 1.4920)]), .0032, .0105, .0020, .0075, w=.0027, taper=(.28, .50), sharp=.0006)
    c.drapes(F([(.0335, 1.4965), (.0362, 1.4900), (.0378, 1.4800), (.0378, 1.4690)]), .0018, .0090, .0012, .0060, w=.0019, taper=(.35, .45), sharp=.0005)
    c.fold(F([(-.0190, 1.4775), (-.0100, 1.4808), (0, 1.4815), (.0100, 1.4808), (.0190, 1.4775)]), .0042, .0018, lip=.15, taper=(.3, .3))            # under the lower lip
    return c

LIP = 1.49895                                              # height of the closed lips after bones()
def mouth(c):
    g, inf = c.grab, c.inflate; x, y, z = c.co.T; on = np.exp(-(x / .036) ** 6) * ss((-.112 - y) / .012); z0 = LIP - .0016 * (x / .030) ** 2
    # the red of the lips has thinned out and rolled in
    b = on * np.exp(-((z - z0) / .0105) ** 4); c.co[:, 2] = z - (z - z0) * .46 * b; c.co[:, 1] += (.0022 - .0010 * ss((z0 - z) / .004)) * b
    w = on * np.exp(-((z - 1.5140) / .0095) ** 2) * np.exp(-(x / .012) ** 2); c.melt(w, 60, .6)          # the channel under the nose is almost gone
    g((.0300, -.132, 1.4985), (.0130, .018, .0110), (.0004, .0010, -.0026)); return c               # corners drop

def lids(c):
    g, inf = c.grab, c.inflate; F = c.front
    for s in (1, -1): e = EYE * (s, 1, 1); w = c.fall(e, (.0255, .026, .0185)); c.co[:, 0] -= (c.co[:, 0] - e[0] - s * .0010) * .20 * w          # small eyes
    c.recalc(); c.lid(EYE, -11., True, sym=(.80, 1.0), r0=BALL); c.lid(EYE, 4., False, sym=(-4.4, 1.), r0=BALL)          # weary: the right lid hangs to the pupil, the left is stretched and hangs less; the lower left one is dragged down by the burn
    c.drapes(F([(.0195, 1.5790), (.0245, 1.5825), (.0320, 1.5838), (.0400, 1.5818), (.0465, 1.5765), (.0505, 1.5700)]), .0024, .0058, .0004, .0022, w=.0009, taper=(.30, .30), sharp=.0006, R=1.25, L=.8)       # skin of the brow lies on the lid
    c.drapes(F([(.0205, 1.5650), (.0255, 1.5592), (.0335, 1.5560), (.0425, 1.5570), (.0490, 1.5625)]), .0021, .0052, .0013, .0062, w=.0010, taper=(.22, .45), sharp=.0006, L=.7)                              # bag and trough below
    c.pair(F([(.0220, 1.5668), (.0290, 1.5612), (.0370, 1.5600), (.0440, 1.5628)]), .0008, .0005, L=.4, taper=(.3, .4)); return c

def lines(c):
    """wrinkles: deep ones first; on the burnt side (L) the skin has none left"""
    F = c.front
    for k, (zz, w0, w1, dp) in enumerate(((1.6075, -.036, .016, .0006), (1.6160, -.050, .024, .0011), (1.6255, -.048, .027, .0010), (1.6350, -.040, .020, .0007))):
        xs = np.linspace(w0, w1, 10); q = zz - .0045 * (np.abs(xs) / .045) ** 2 + .0013 * np.sin(xs * 95 + 1.7 * k) + .0007 * np.sin(xs * 230 + 2.6 * k); c.fold(F(np.c_[xs, q]), .0017, dp, lip=.55, taper=(.30, .30), seed=k)
    c.fold(F([(-.0062, 1.5800), (-.0076, 1.5905), (-.0088, 1.6035)]), .0024, .0019, lip=.40, taper=(.4, .5), seed=3)
    c.fold(F([(-.0130, 1.5830), (-.0150, 1.5900), (-.0155, 1.5970)]), .0016, .0007, lip=.4, taper=(.4, .5), seed=4)
    c.fold(F([(-.0110, 1.5780), (-.0010, 1.5795), (.0080, 1.5785)]), .0016, .0011, lip=.4, taper=(.35, .35), seed=5)                        # across the root of the nose
    return c

# ---------------------------------------------------------------- the burn, his left side
EDGE = np.array([(1.700, .050), (1.660, .029), (1.635, .0175), (1.615, .0060), (1.597, .0000), (1.580, -.0020), (1.562, .0002), (1.545, .0022), (1.530, .0015), (1.515, -.0040), (1.500, -.0005), (1.484, .0052), (1.468, .0040), (1.452, .0125), (1.430, .0210), (1.40, .029)])[::-1]
def burnt(r0, soft=.0055, inset=0.):
    """how burnt each point of the untouched head is, 0..1: a ragged border down the middle of the face, over the ear and into the scalp"""
    x, y, z = r0.T; e = np.interp(z, EDGE[:, 0], EDGE[:, 1]); p = r0 * 1.; w = .0042 * noise(p * 75, 21) + .0020 * noise(p * 190, 22); d = x - e + w
    back = .040 - y + .012 * noise(p * 45, 23) - .55 * np.clip(z - 1.60, 0, None); return ss((d - inset) / soft + .5) * ss(back / .012 + .5)

CORNER = .0248                                             # where the lips really join on the base head
def lips(c):
    """+1 for points of the upper lip and roof of the mouth, -1 for the lower: followed along the skin, because the closed lips touch"""
    X = np.linspace(-.031, .031, 63); Z = np.linspace(1.4965, 1.5075, 111); G = np.stack(np.meshgrid(X, [-.3], Z, indexing="ij"), -1).reshape(-1, 3); r = c.r0; d = kit.BVH(r, c.tris).rays(G, np.tile((0., 1, 0), (len(G), 1)))[2]
    z = nd.gaussian_filter1d(nd.median_filter(Z[d.reshape(len(X), len(Z)).argmax(1)], 5), 1.5); dz = r[:, 2] - np.interp(r[:, 0], X, z); L = np.where(np.abs(dz) > .0022, np.sign(dz), 0.)
    for _ in range(80):
        o = L == 0
        if not o.any(): break
        v = c.L @ L; L[o] = np.sign(v[o]) * (np.abs(v[o]) > 1e-9)
    return np.where(L == 0, np.sign(dz), L), np.abs(dz)

def burn(c):
    g, inf = c.grab, c.inflate; F, T = c.front, c.turned; r = c.r0; x, y, z = r.T; m = burnt(r); c.mark("burn", np.arange(len(m)), m)
    lipz = np.exp(-(((x - .014) / .022) ** 4)) * np.exp(-((z - 1.5025) / .008) ** 4) * (y < -.10); eye = gauss(np.linalg.norm(r - EYE0, axis=1) / .0165); keep = np.clip(1 - .85 * lipz - 1.0 * eye, 0, 1)
    # the brow has gone: no bar of bone in relief, no frown, one tight sheet from the scalp to the lid
    r1 = c.co.copy(); g((.0290, -.143, 1.5955), (.0340, .036, .0200), (.0004, .0062, .0010), sym=False); g((.0480, -.128, 1.5930), (.0220, .030, .0170), (-.0016, .0036, 0), sym=False); inf((.0320, -.132, 1.5835), (.0220, .018, .0080), .0026, sym=False); c.soften(r1, .0030)
    c.melt(m * keep, 160, .8); c.melt(m * keep * ss((z - 1.578) / .008) * ss((1.622 - z) / .012) * (y < -.07), 160, .8)          # every small form and every wrinkle is gone
    # what it pulls: the wing of the nose is shrunk and notched, the lower lid and the corner of the mouth are drawn towards each other and outwards
    r1 = c.co.copy(); g((.0190, -.147, 1.5370), (.0125, .018, .0125), (-.0034, .0026, .0030), sym=False); g((.0155, -.151, 1.5325), (.0080, .012, .0075), (-.0006, .0010, .0046), sym=False); g((.0330, -.131, 1.4965), (.0250, .030, .0215), (.0066, .0014, .0112), sym=False)
    g((.0370, -.131, 1.5610), (.0180, .016, .0110), (.0012, .0006, -.0052), sym=False); g((.0480, -.124, 1.5880), (.0140, .018, .0120), (.0004, .0006, -.0020), sym=False); c.soften(r1, .0022)
    # the lip is lifted off the teeth
    side, dz = lips(c); f = ss((x + .001) / .013) * np.clip((CORNER - x) / .0075, 0, 1) ** .75 * (y < -.095); up = side > 0
    c.co[:, 2] += np.where(up, .0092 * np.exp(-(dz / .0125) ** 2), -.0030 * np.exp(-(dz / .0095) ** 2)) * f; c.co[:, 1] += np.where(up, .0004, .0010) * np.exp(-(dz / .010) ** 2) * f
    # large slick fields, hardly uneven, sagging between the webs
    nb = c.broad(30); c.co += nb * (m * keep * (.0009 * noise(r * 24, 43) + .00022 * noise(r * 70, 48)))[:, None]
    a = np.arctan2(z - 1.530 + .012 * noise(r * 20, 61), .030 - y); q = np.c_[a * 26, np.hypot(y - .030, z - 1.530) * 22, 0 * z] + .35 * noise(r * 50, 62)[:, None]; c.co += nb * (m * keep * ss((noise(r * 27, 63) + .02) / .40) * ss((y + .125) / .03) * (.00060 * (gauss(noise(q, 64) / .22) - .3) + .00016 * noise(q * (3.2, 2.4, 1), 65)))[:, None]
    # where it meets sound skin: a swollen seam, broken off here and there, with short puckers running into the burn
    seam = keep * ss((1.660 - z) / .02) * np.clip(.35 + 1.2 * noise(r * 48, 44), 0, 1); c.co += nb * (.0013 * gauss((m - .42) / .28) * seam)[:, None]; inn = burnt(r, .004) - burnt(r, .010, .0075); a = np.where(y < -.02, z, z * .7 + x * .7)
    c.co += nb * (keep * np.clip(inn, 0, 1) * ss((noise(r * 42, 45) + .15) / .4) * .00055 * noise(np.c_[(a + .25 * x) * 330, x * 50, y * 50], 46))[:, None]
    # the webs: few and long, towards ear, eye and mouth corner
    c.recalc(); W = c.web
    W(T([(26, 1.5125), (37, 1.5195), (52, 1.5300), (69, 1.5400), (87, 1.5480)]), .0038, .0070, seed=30, step=.0006, taper=(.20, .24)); W(T([(26, 1.5030), (34, 1.4920), (45, 1.4770), (57, 1.4580), (66, 1.4330)]), .0038, .0072, seed=31, step=-.0007, taper=(.20, .24))
    W(F([(.0435, 1.5605), (.0472, 1.5515), (.0478, 1.5400), (.0442, 1.5275), (.0388, 1.5165), (.0340, 1.5085)]), .0036, .0048, core=.0013, seed=32, taper=(.22, .10), step=-.0006); W(F([(.0330, 1.5590), (.0342, 1.5490), (.0372, 1.5375), (.0412, 1.5270), (.0400, 1.5190)]), .0033, .0040, seed=33, taper=(.30, .12))
    W(F([(.0170, 1.5440), (.0205, 1.5480), (.0255, 1.5525), (.0310, 1.5570)]), .0019, .0040, seed=34, taper=(.2, .2)); W(T([(43, 1.5680), (56, 1.5700), (71, 1.5660), (88, 1.5600)]), .0031, .0066, seed=35, step=.0005)
    W(T([(36, 1.5885), (48, 1.5930), (62, 1.5915), (76, 1.5830), (88, 1.5730)]), .0032, .0078, seed=36, step=.0007); W(F([(.0040, 1.6120), (.0140, 1.6085), (.0260, 1.6020), (.0400, 1.5915)]), .0018, .0056, seed=37, taper=(.25, .15), step=.0004); W(T([(19, 1.6300), (36, 1.6390), (56, 1.6370), (76, 1.6220), (92, 1.5990)]), .0025, .0085, seed=38, taper=(.30, .30), wander=.0020, forks=(8, .55)); W(T([(103, 1.5640), (119, 1.5740), (137, 1.5760), (152, 1.5700)]), .0020, .0080, seed=41, taper=(.05, .60))
    W(T([(98, 1.5500), (107, 1.5280), (107, 1.4980), (100, 1.4650), (92, 1.4320)]), .0027, .0080, seed=40, step=.0006)
    c.stretch(.00095); c.melt(m * keep, 2, .7); return c

def seat(c):
    """the lids lie against the eyeballs: their edge is drawn onto the ball, the burnt one turned outwards so its wet lining shows"""
    P = np.array([(.0205, 1.5695), (.0245, 1.5645), (.0310, 1.5612), (.0380, 1.5608), (.0435, 1.5645), (.0462, 1.5700)]); c.band(c.front(P - (0, .0011)), .0012, .0012, seed=61, taper=(.25, .20), flare=.2, moat=.15); q = c.line(c.front(P - (0, .0004)))[0]; i, d, _ = c.near(q, .004); c.mark("rim", i, gauss(d / .0017))
    c.fold(c.front([(-.0318, 1.5855), (-.0328, 1.5815), (-.0333, 1.5775)]), .0010, .0009, lip=.7, taper=(.3, .1), seed=62)
    for s in (1, -1):
        v = c.co - EYE * (s, 1, 1); d = np.linalg.norm(v, axis=1); q = d - BALL; m = (v[:, 1] < .003) & (q < .0036) & (q > -.0030); k = q[m]; new = np.where(k > 0, k * (.25 + .75 * ss(k / .0036)), k * .3) + .00012 * ss((.0036 - k) / .003); c.co[m] = EYE * (s, 1, 1) + v[m] * ((BALL + new) / d[m])[:, None]
    return c

# ---------------------------------------------------------------- ears
def ears(c):
    """iron has pressed on them for decades: the right one is crushed flat and lumpy, the left one burnt down to a stub"""
    x, y, z = c.r0.T; plate = np.interp(y, [-.075, -.05, -.02, .01], [.0755, .0765, .0750, .0725]); w = ss((y + .068) / .012) * ss((.012 - y) / .012) * ss((z - 1.508) / .010) * ss((1.596 - z) / .010); out = np.abs(x) - plate; e = w * ss((out + .003) / .004)
    R, L = e * (x < 0), e * (x > 0); ax = np.abs(c.co[:, 0]); c.mark("ear", np.arange(len(x)), e)
    c.co[:, 0] -= np.sign(x) * (np.maximum(ax - plate, 0) * (.62 * R + .90 * L))
    mid = np.array([0, -.040, 1.552]); c.co[:, 1:] += (mid[1:] - c.co[:, 1:]) * (L * .42)[:, None]
    c.melt(L, 500, .8, even=True); c.melt((x > 0) * gauss(np.linalg.norm((c.co - (.0785, -.0460, 1.5310)) / (.016, .013, .011), axis=1) ** 1.6) , 700, .8, even=True); c.melt(R, 40, .7, even=True); c.recalc()
    c.inflate((-.0835, -.030, 1.5690), (.012, .012, .0100), .0040, sym=False); c.inflate((-.0835, -.036, 1.5500), (.012, .010, .0120), .0034, sym=False); c.inflate((-.0835, -.026, 1.5400), (.012, .009, .0090), .0022, sym=False)
    c.melt(R, 60, .7, even=True); k = R * ss((np.abs(c.co[:, 0]) - .0775) / .003); c.recalc(); c.co += c.n * (k * (.0022 + .0030 * noise(c.r0 * 88, 72) + .0012 * noise(c.r0 * 190, 73)))[:, None]; c.recalc()
    for p, q, a in (((-.0835, -.0270, 1.5720), (.012, .0105, .0105), .0031), ((-.0835, -.0245, 1.5610), (.011, .0065, .0095), .0034), ((-.0835, -.0360, 1.5755), (.012, .0100, .0080), .0022), ((-.0820, -.0335, 1.5660), (.009, .0070, .0075), .0030), ((-.0830, -.0330, 1.5400), (.010, .0080, .0070), .0024)): c.inflate(p, q, a, sym=False)          # a cauliflower: the rim swollen, the hollows filled
    c.melt(R, 10, .6, even=True); s = lambda q: c.line(np.c_[np.full(len(q), .0835), np.array(q)])[0]          # stub: what is left of the rim, and the hole
    c.band(s([(-.0330, 1.5700), (-.0275, 1.5660), (-.0255, 1.5590), (-.0268, 1.5520)])[::12], .0026, .0027, seed=71, taper=(.35, .35), flare=.9); c.band(s([(-.0300, 1.5420), (-.0365, 1.5365), (-.0440, 1.5385)])[::12], .0028, .0024, seed=72, taper=(.3, .4), flare=.8); c.recalc()
    p = c.line(np.array([(.080, -.0445, 1.5530), (.080, -.0430, 1.5520)]))[0].mean(0); d = c.ball(p, (.0060, .0034, .0044)); c.co[:, 0] -= .0055 * np.exp(-d ** 2.4) * (x > 0); return c

# ---------------------------------------------------------------- cuts, his right side
def cuts(c):
    F, T = c.front, c.turned
    # over the brow and the lid: it healed crooked and the lid hangs from it
    c.scar(F([(-.0150, 1.6330), (-.0205, 1.6180), (-.0265, 1.6040), (-.0305, 1.5920)]), .0020, .0009, seed=1, sew=(.05, .92), taper=(.12, .04))
    c.scar(F([(-.0308, 1.5918), (-.0325, 1.5855), (-.0335, 1.5800)]), .0014, .0006, stitches=False, seed=2, taper=(.05, .25)); c.scar(F([(-.0375, 1.5650), (-.0405, 1.5560), (-.0445, 1.5450), (-.0470, 1.5360)]), .0017, .0008, arm=.0044, seed=13, sew=(.10, .80), taper=(.15, .14))
    # from the cheekbone to the corner of the mouth
    c.scar(T([(-58, 1.5460), (-50, 1.5330), (-41, 1.5220), (-33, 1.5120), (-27.5, 1.5030)]), .0021, .0010, arm=.0058, seed=4, sew=(.03, .95), taper=(.10, .10), step=.0007)
    # chin and jaw
    c.scar(F([(-.0060, 1.4905), (-.0090, 1.4800), (-.0100, 1.4690), (-.0150, 1.4590)]), .0016, .0008, arm=.0044, seed=5, taper=(.12, .18))
    # scalp
    c.scar(T([(-24, 1.6480), (-38, 1.6600), (-56, 1.6640), (-80, 1.6580)]), .0019, .0008, arm=.0056, seed=6); c.scar(T([(-96, 1.6200), (-112, 1.6340), (-125, 1.6300)]), .0018, .0008, arm=.0052, seed=7); c.scar(T([(8, 1.6550), (4, 1.6660), (-8, 1.6740)]), .0018, .0008, stitches=False, seed=8)
    return c

def iron_marks(c):
    """decades under the cage: the brow plate and the strap over the skull have worn their beds, and where it knocks against him the skin has gone hard"""
    T = c.turned; o = np.array((0, -.045, 1.600)); a = np.radians(np.linspace(52, 165, 12)); q = o + np.c_[0 * a, -np.cos(a), np.sin(a)] * .12
    c.press(T(np.c_[np.linspace(-78, 72, 16), 1.6600 + .0012 * np.sin(np.linspace(0, 7, 16))]), .0070, .0009, seed=91); c.press(q, .0088, .0008, seed=92)
    c.press(T([(-34, 1.6475), (-18, 1.6462), (0, 1.6458), (16, 1.6466)]), .0016, .0008, seed=93, taper=(.3, .3), rim=.9, callus=.7)          # the lower edge of the plate when the cage slumps forward
    x, y, z = c.co.T; zb = 1.5457 + .47 * (y + .028); w = np.exp(-((z - zb) / .0098) ** 6) * (c.r0[:, 0] < -.05) * ss((y + .062) / .014) * ss((.014 - y) / .014); lim = .0788 - .0006 * noise(c.r0 * 140, 96); over = np.maximum(-x - lim, 0); c.co[:, 0] += over * .92 * w; c.melt(w * ss(over / .0008), 3, .4); c.mark("callus", np.arange(len(x)), .8 * w * ss(over / .0012))          # the nose band runs over the right ear: it has bedded itself in
    c.press(c.front([(-.0105, 1.5378), (-.0050, 1.5392), (.0010, 1.5394), (.0070, 1.5380)]), .0019, .0006, seed=97, taper=(.3, .3), rim=.7, callus=.9)          # the nose band (z 1.531) on the tip of the nose and low on the cheekbone
    for p, k in (((-.0615, -.1050, 1.5405), 1.), ((-.0510, -.1220, 1.5365), .55)): d = c.ball(c.snap([p])[0], (.0085, .0085, .0052)); d = d * (1 + .35 * noise(c.r0 * 130, 94)); c.co += c.broad(16) * (k * (-.0005 * np.exp(-d ** 4) + .0006 * gauss((d - 1.15) / .22) * (.4 + noise(c.r0 * 150, 95))))[:, None]; c.mark("callus", np.arange(len(d)), k * np.exp(-d ** 4))
    return c

# ---------------------------------------------------------------- old skin on the sound half
def skin(c):
    F = c.front; r = c.r0; x, y, z = r.T; sound = 1 - burnt(r); side, dz = lips(c); th = np.arctan2(x, -y - .055); u = th * .082; line = lambda n, w: gauss(n / w)
    eye = np.minimum(np.linalg.norm(r - EYE0, axis=1), np.linalg.norm(r - EYE0 * M_, axis=1)); cheek = ss((np.abs(x) - .030) / .012) * ss((1.556 - z) / .018) * ss((z - 1.440) / .02) * ss((.02 - y) / .03)
    # the hollow cheek and the jaw have gone to long soft pleats that run down and forward
    q = np.c_[(np.abs(u) + .42 * (z - 1.52)) * 105, (z - .3 * np.abs(u)) * 24, 0 * z] + .30 * noise(r * 45, 71)[:, None]; g1 = line(noise(q, 72), .16); g2 = line(noise(q * (2.3, 2.6, 1) + 31, 73), .17); nb = c.broad(10)
    c.co -= nb * (sound * cheek * (.00085 * (g1 - .3) + .00038 * g2) * (.35 + .9 * ss((noise(r * 30, 74) + .3) / .6)))[:, None]
    # crow's feet and the skin beside the eye
    for k, (dq, L, dp) in enumerate(((.0075, .012, .0004), (.0042, .019, .0008), (.0008, .015, .0005), (-.0030, .021, .0009), (-.0065, .016, .0005), (-.0100, .014, .0004))):
        P = np.array([(.0500, 1.5725 + dq * .55), (.0500 + L * .4, 1.5725 + dq * 1.05), (.0500 + L * .75, 1.5718 + dq * 1.55)]); c.fold(F(P * (-1, 1)), .0011, dp, lip=.5, taper=(.30, .65), seed=80 + k)
    # lips: cracked, and drawn together in short upright lines
    rng = np.random.default_rng(5)
    for k, px in enumerate((-.0215, -.0175, -.0135, -.0098, -.0055, -.0010, .0040)):
        j = rng.uniform(-1, 1, 3) * .0011; c.fold(F([(px * .98 + j[0] * .3, 1.5035), (px + j[1], 1.5090 + j[2]), (px * 1.03 + j[2], 1.5150 + 2 * j[1])]), .0010, .00055 + .00025 * (k % 3 == 1), lip=.45, taper=(.25, .65), seed=90 + k)
        if k % 2 == 0: c.fold(F([(px * .97, 1.4915), (px * 1.02 + j[0], 1.4860), (px * 1.05 + j[1], 1.4815)]), .0010, .0005, lip=.4, taper=(.25, .65), seed=100 + k)
    c.recalc(); red = np.exp(-(dz / .0068) ** 4) * (np.abs(x) < CORNER + .002) * (y < -.128); c.mark("lip", np.arange(len(x)), red * ss((CORNER + .002 - np.abs(x)) / .004)); n = line(noise(np.c_[x * 430, z * 90, y * 90] + .25 * noise(r * 160, 76)[:, None], 75), .15); c.co -= c.n * (red * (.00065 * n + .0002 * noise(r * 500, 77)))[:, None]
    # leather: fine crossing lines everywhere, pits on nose, chin and cheeks
    lid = ss((eye - .0125) / .004); g3 = line(noise(np.c_[u * 300, z * 230, 0 * z] + .4 * noise(r * 110, 78)[:, None], 79), .14); c.co -= c.n * (sound * lid * .00016 * g3 * ss((.03 - y) / .04))[:, None]
    oily = gauss(np.linalg.norm((r - (0, -.155, 1.545)) / (.026, .03, .022), axis=1)) + gauss(np.linalg.norm((r - (0, -.145, 1.470)) / (.026, .03, .016), axis=1)) + .5 * cheek * ss((z - 1.51) / .02); hole = ss((noise(r * 420, 81) - .30) / .35); c.co -= c.n * (sound * lid * np.clip(oily, 0, 1) * (1 - red) * .00026 * hole)[:, None]
    chin = gauss(np.linalg.norm((r - (0, -.147, 1.472)) / (.020, .03, .012), axis=1)); c.co += c.n * (sound * chin * .0006 * noise(r * 150, 82))[:, None]
    c.co += c.n * ((1 - red) * lid * sound * (.0007 * noise(r * 42, 83) + .00035 * noise(r * 95, 84)))[:, None]; return c

def sculpt(c):
    for f in (bones, nose, flesh, mouth, lids, lines, burn, ears, skin, iron_marks, cuts, seat): t0 = time.time(); f(c); print("  %-6s %.1f s" % (f.__name__, time.time() - t0))
    # places the painter needs: the inside of the mouth, the wet rims of the lids
    c.recalc(); p = c.co; into = ((np.array([0, -.100, 1.505]) - p) * c.n).sum(1) > 0; r = c.r0; c.mark("mouth", np.arange(len(p)), 1. * (into & (np.abs(r[:, 0]) < .055) & (r[:, 1] > -.1465) & (r[:, 1] < -.040) & (np.abs(r[:, 2] - 1.508) < .036)))
    for s in (1, -1): d = np.linalg.norm(p - EYE * (s, 1, 1), axis=1) - BALL; c.mark("rim", np.arange(len(p)), ss((.0022 - d) / .0012) * (p[:, 1] < EYE[1] + .004))
    return c

def tint(c):
    """rough skin colours by the masks, only to judge the head with (the real paint comes later)"""
    M = c.masks; n = len(c.co); z = np.zeros(n); g = lambda k: np.clip(M.get(k, z), 0, 1)[:, None]; f = noise(c.r0 * 40, 60)[:, None]; col = np.array([.36, .235, .165]) * (1 + .12 * f); b = g("burn"); col = col + (np.array([.40, .235, .185]) * (1 + .18 * noise(c.r0 * 90, 61)[:, None]) - col) * b * .8
    col = col + (np.array([.50, .34, .28]) - col) * np.maximum(g("rope") * .6 * b, g("scar") * .7); col = col + (np.array([.24, .10, .08]) - col) * g("stitch") * .7; col = col + (np.array([.27, .12, .10]) - col) * g("rim") * .7; col = col + (np.array([.30, .15, .12]) - col) * g("lip") * .55; col = col + (np.array([.10, .030, .026]) - col) * g("mouth") * .9; return col.astype(np.float32)

# ---------------------------------------------------------------- eyes
def eye_ball(rings=105, segs=144, R=BALL):
    th = np.r_[0, np.radians(np.linspace(1.2, 80, rings * 4 // 5)), np.radians(np.linspace(84, 178, rings // 5))]; r = R + .00085 * np.clip(1 - (np.degrees(th) / 31) ** 2, 0, None) ** .9
    ph = np.linspace(0, 2 * np.pi, segs, endpoint=False); v = [(0, -r[0], 0)]; an = [0.]; az = [0.]
    for a, q in zip(th[1:], r[1:]): v += [(q * np.sin(a) * np.cos(p), -q * np.cos(a), q * np.sin(a) * np.sin(p)) for p in ph]; an += [a] * segs; az += list(ph)
    t = [(0, 1 + k, 1 + (k + 1) % segs) for k in range(segs)]
    for i in range(len(th) - 2):
        for k in range(segs): a, b = 1 + i * segs + k, 1 + i * segs + (k + 1) % segs; t += [(a, a + segs, b + segs), (a, b + segs, b)]
    return np.array(v), np.array(t, np.int32), np.array(an), np.array(az)

def eye_colour(an, az, seed=0, milk=0., sore=0., lid=0.):
    """washed-out grey iris, small pupil, yellowed veined white (linear rgb); milk: a cataract, soft-edged, that swallows pupil and rim"""
    d = np.degrees(an); ca, sa = np.cos(az), np.sin(az); n = noise(np.c_[ca * 9, sa * 9, d * .12], 5 + seed); f = noise(np.c_[ca * 26, sa * 26, d * .05], 8 + seed)
    white = np.array([.66, .585, .48]) * (1 - .45 * ss((d - 34) / 42))[:, None] * (1 + .10 * noise(np.c_[ca * 3, sa * 3, d * .05], 4 + seed))[:, None]; q = np.c_[ca * 12, sa * 12, d * .040] + .42 * noise(np.c_[ca * 16, sa * 16, d * .16], 11 + seed)[:, None]
    v = np.maximum(gauss(noise(q, 3 + seed) / .060), .75 * gauss(noise(q * (1.9, 1.9, 1.5) + 5, 17 + seed) / .075)) * ss((d - 31) / 20) * np.clip(.25 + .45 * sore + .75 * ss((noise(np.c_[ca * 4, sa * 4, d * .02], 13 + seed) + .15) / .4), 0, 1); white = white * (1 - v[:, None] * np.array([.18, .62, .62])) * (1 - np.clip(.8 * ss((d - 42) / 26) + .6 * sore * ss((d - 32) / 18), 0, 1)[:, None] * np.array([.10, .36, .38]))
    iris = np.array([.47, .495, .475]) * (1 + .26 * f + .16 * n)[:, None]; iris = iris * (1 + np.array([.10, .02, -.12]) * (ss((16 - d) / 7) * (.6 + .5 * n))[:, None]); rim = 26.6 + (.9 + 3. * milk) * noise(np.c_[ca * 3, sa * 3, 0 * d], 21 + seed) - 1.5 * milk; iris = iris * (1 - .62 * (1 - .6 * milk) * ss((d - rim + 4.0) / 5.0) * (1 + .25 * n))[:, None]
    c = iris + (white - iris) * ss((d - rim - .4) / (2.6 + 5. * milk))[:, None]; c = c * (1 - .985 * ss((7.6 + 2.4 * milk + 1.2 * milk * n - d) / (1.3 + 7.5 * milk)))[:, None]
    cloud = np.clip(ss((30 + 3 * noise(np.c_[ca * 2.4, sa * 2.4, d * .06], 31 + seed) - d) / 15) * (.80 + .35 * noise(np.c_[ca * d * .12, sa * d * .12, 0 * d], 33 + seed)), 0, 1); c = c + (np.array([.56, .58, .545]) - c) * (milk * cloud)[:, None]; return c * (1 - .50 * ss((d * sa - lid + 9) / 12))[:, None]          # lid: how many degrees above the pupil the upper lid ends

def eyes(look=(0., 3.)):
    from posing import rot
    out = []
    for i, s in enumerate((1, -1)):
        v, t, an, az = eye_ball(); M = rot((0, 0, 1), look[0]) @ rot((1, 0, 0), -look[1]); out.append((v @ M.T + EYE * (s, 1, 1), t, eye_colour(an, az, i, .64 if s > 0 else 0., .45 if s > 0 else 0., 11. if s > 0 else 7.), np.full(len(v), i)))
    return out

# ---------------------------------------------------------------- what is left of his teeth
arch = lambda x: -.1393 + 14 * x * x                       # front of the tooth row, just behind the lips
def tooth(x, top, end, wide, thick, roll=0., turn=0., lean=0., slope=0., rough=0., seed=0, rings=30, segs=40):
    """one worn front tooth from the gum (top) to its edge (end), heights in head space: a flat spade with a square edge; roll and turn in degrees make it crooked,
    slope = the edge runs off at an angle (height lost per width), rough = that edge is a break, not wear"""
    from posing import rot
    s = np.linspace(0, 1, rings); s = s + .5 * (s ** 2 - s) * (s - 1) * -2; a = np.linspace(0, 2 * np.pi, segs, endpoint=False); H = end - top; ca, sa = np.cos(a), np.sin(a); V = []
    for i in range(rings):
        k = np.clip((s[i] - .93) / .07, 0, 1); w = wide / 2 * (.80 + .20 * ss(s[i] / .6)) * (1 - .10 * k ** 2); d = thick / 2 * (1 - .62 * s[i]) * (1 - .45 * k ** 2); px = w * np.sign(ca) * np.abs(ca) ** .64; py = d * np.sign(sa) * np.abs(sa) ** .80
        cut = np.abs(H) * np.clip(slope * (px / wide + .5) + rough * noise(np.c_[px * 700, py * 300, 0 * px], seed + 2), 0, .9); V.append(np.c_[px, py - .10 * thick * s[i], np.sign(H) * (s[i] * (np.abs(H) - cut))])
    V = np.concatenate(V + [V[-1].mean(0)[None]]); n = noise(V * 300 + seed * 7.7, seed); V[:, :2] *= 1 + .05 * n[:, None]; V[:, 1] += .00016 * noise(V * (800, 800, 60) + seed, seed + 3); t = []
    for i in range(rings - 1):
        for j in range(segs): p, q = i * segs + j, i * segs + (j + 1) % segs; t += [(p, q, q + segs), (p, q + segs, p + segs)]
    m = (rings - 1) * segs; t += [(m + j, m + (j + 1) % segs, len(V) - 1) for j in range(segs)]; t = np.array(t, np.int32); t = t[:, ::-1] if H < 0 else t
    S = np.r_[np.repeat(s, segs), 1.]; M = rot((0, 0, 1), np.degrees(np.arctan(28 * x)) + turn) @ rot((0, 1, 0), roll) @ rot((1, 0, 0), lean); P = V @ M.T + (x, arch(x) + thick / 2, top)
    c = np.array([.52, .43, .29]) * (1 + .16 * noise(V * (420, 420, 60) + seed, seed + 6))[:, None]; c = c + (np.array([.115, .082, .055]) - c) * np.clip(ss((.52 - S + .20 * noise(V * (330, 330, 120), seed + 7)) / .50), 0, 1)[:, None] * .92
    c = c + (np.array([.085, .058, .038]) - c) * (ss((noise(V * (900, 900, 90) + 9 * seed, seed + 8) - .30) / .35) * .60)[:, None]; c = c * (1 - .35 * ss((S - .93) / .07) * (1 if not rough else -.2))[:, None]; return P, t, c

def gum(z, r, seed, x0=-.020, x1=.0285, n=70, segs=20, knobs=()):
    x = np.linspace(x0, x1, n); a = np.linspace(0, 2 * np.pi, segs, endpoint=False); k = sum(np.exp(-((x - q) / .0030) ** 2) for q in knobs); V = np.stack([np.c_[np.full(segs, u), arch(u) + .0040 + r * (.80 + .16 * b) * np.cos(a), z + r * (1 - .20 * b) * np.sin(a)] for u, b in zip(x, k)]).reshape(-1, 3)
    V += .0005 * np.stack([noise(V * 260, seed + j) for j in range(3)], 1); t = []
    for i in range(n - 1):
        for j in range(segs): p, q = i * segs + j, i * segs + (j + 1) % segs; t += [(p, q + segs, q), (p, p + segs, q + segs)]
    t += [(j, (j + 1) % segs, 0) for j in range(1, segs - 1)] + [((n - 1) * segs, (n - 1) * segs + (j + 1) % segs, (n - 1) * segs + j) for j in range(1, segs - 1)]
    c = np.array([.150, .055, .045]) * (1 + .35 * noise(V * 300, seed + 5))[:, None]; return V, np.array(t, np.int32), c

# x, gum, edge, wide, thick, roll, turn, lean, slope, rough: a broken one next to the middle, a long one, a gap, a stump; the lower row hides behind the lip
UP = [(-.0046, 1.5130, 1.4985, .0088, .0066, 2, 0, 0, .06, 0.), (.0054, 1.5130, 1.4952, .0090, .0066, -3, 9, 2, .34, .10), (.0143, 1.5140, 1.4940, .0082, .0064, 3, -7, 3, .05, .01), (.0278, 1.5150, 1.5000, .0066, .0066, -6, 10, 0, .30, .06)]
LOW = [(-.0010, 1.4880, 1.4968, .0056, .0056, 3, 0, 0, .10, .02), (.0056, 1.4880, 1.4972, .0058, .0056, -6, -12, -4, .05, .02), (.0122, 1.4882, 1.4952, .0060, .0058, 4, 10, 0, .25, .04), (.0206, 1.4890, 1.4985, .0066, .0062, 9, -8, -3, .15, .03)]
def teeth():
    o = [tooth(*a, seed=20 + i) for i, a in enumerate(UP + LOW)] + [gum(1.5135, .0046, 50, knobs=[a[0] for a in UP]), gum(1.4868, .0046, 60, knobs=[a[0] for a in LOW])]
    return [(*q, np.full(len(q[0]), 2 if i < len(UP + LOW) else 3)) for i, q in enumerate(o)]

def join(parts):
    n = np.cumsum([0] + [len(p[0]) for p in parts]); return dict(co=np.concatenate([p[0] for p in parts]), tris=np.concatenate([p[1] + k for p, k in zip(parts, n)]).astype(np.int32), col=np.concatenate([p[2] for p in parts]), part=np.concatenate([p[3] for p in parts]).astype(np.int8))

def pictures():
    """the bare head from five sides, then the same through the iron"""
    import look
    H = dict(npz=C + "hd_head.npz", attr="col", rough=.50, sss=.10); E = dict(npz=C + "eyes.npz", attr="col", rough=.12); k = dict(h=.285, res=(760, 940), lights="face", samples=64)
    look.run("hd_portrait_bare", [H, E], at=(0, -.062, 1.552), views="r,p,f,q,s", **k); look.run("hd_portrait_eyes", [H, E], at=(0, -.12, 1.568), views="f,30,-30", **{**k, "h": .13, "res": (900, 560)})
    f = C + "iron.npz"
    if not os.path.exists(f): return
    d = np.load(f); P = body.bind(); i = body.IX["Head"]; t = d["tris"]; t = t[(d["W"][:, i] > .5)[t].all(1)]; o = dict(co=np.linalg.solve(P.A[i], (d["co"] - P.t[i]).T).T.astype(np.float32), tris=t); o.update(dict(col=d["col"]) if "col" in d.files else {}); np.savez(C + "hd_cage.npz", **o)
    look.run("hd_portrait_cage", [H, E, dict(npz=C + "hd_cage.npz", rough=.42, **(dict(attr="col") if "col" in o else dict(color=[.20, .19, .18])))], at=(0, -.075, 1.555), views="p,-18,f,18,q", **k)

if __name__ == "__main__":
    if sys.argv[1:] == ["pictures"]: pictures(); sys.exit()
    t0 = time.time(); co, t, u, N, z = head_part(); c = sculpt(Face(co, t)); k = ss((z - 1.40) / .035); d = np.zeros((N, 3), np.float32); d[u] = (c.co - co) * k[:, None]
    M = {}
    for n, v in getattr(c, "masks", {}).items(): M["m_" + n] = np.zeros(N, np.float32); M["m_" + n][u] = np.clip(v, 0, 1) * k
    def save(f, **k): np.savez(C + "hd_tmp.npz", **k); os.replace(C + "hd_tmp.npz", C + f)          # others read these files at any moment
    e = join(eyes() + teeth()); save("hd_eyes.npz", **e)
    if sys.argv[1:] != ["try"]: save("d_head.npz", d=d, **M); save("eyes.npz", **e)
    save("hd_head.npz", co=(co + d[u]).astype(np.float32), tris=t, col=tint(c))
    print("head %.1f s, largest move %.1f mm" % (time.time() - t0, np.linalg.norm(d, axis=1).max() * 1e3))
