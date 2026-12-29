"""Everything soft that is tied to the Jailor: leather straps on the forearms, wound rags on the calves, cords hanging from the cage.
Writes cache/wraps.npz (and cache/wraps_lo.npz). build("hi" | "lo") as in iron.py.

Straps and cords share (u, v) between hi and lo. The leg wraps do not: hi is the wound strip itself (uv = metres along and across the
strip, good for the weave), lo is one sleeve round the outside of it (uv = metres round and down the calf) and needs a ray cast."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
import body, design, kit, iron
from iron import Bar, Dome, Copy, curve, unit, fb, relief, tint, seed_of, flesh, HI, HERE, C, RIVET
from sculpt import ss
_c = {}

# ------------------------------------------------------------------ winding a strip round a limb
class Limb:
    """outer radius of a limb as a grid over (angle, distance along the bone); every strip laid on it makes it thicker"""
    def __init__(s, bone, f0, f1, gap=.0012, nt=360, dh=.0015):
        P = body.bind(); a, b = P.heads["mixamorig:" + bone], P.tails["mixamorig:" + bone]; s.bone, s.L = bone, np.linalg.norm(b - a); s.ax = unit(b - a); s.o = a; s.X = unit(np.array((0, -1., 0)) + s.ax * s.ax[1]); s.Y = np.cross(s.ax, s.X); s.Y = s.Y * np.sign(s.Y[0] * (1 if "Left" in bone else -1))
        s.h0, s.h1, s.dh, s.nt = f0 * s.L, f1 * s.L, dh, nt; s.h = np.arange(s.h0, s.h1 + dh, dh); s.g = np.arange(nt) / nt * 2 * np.pi; s.B = flesh()[3]; G, Z = np.meshgrid(s.g, s.h, indexing="ij"); c = s.centre(s.h); s.cx = c
        d = np.cos(G)[..., None] * s.X + np.sin(G)[..., None] * s.Y; o = s.o + s.ax * Z[..., None] + c[None, :, 0, None] * s.X + c[None, :, 1, None] * s.Y; _, _, r = s.B.rays(o.reshape(-1, 3), d.reshape(-1, 3), 0, .4); s.R = r.reshape(G.shape) + gap; s.skin = s.R - gap; s.cover = np.zeros(G.shape, bool)
    def centre(s, h):
        """the calf bulges backwards: the winding axis follows the middle of the flesh"""
        g = np.linspace(0, 2 * np.pi, 48, endpoint=False); k = np.linspace(s.h0, s.h1, 9); O = np.zeros((9, 2)); d = np.cos(g)[:, None] * s.X + np.sin(g)[:, None] * s.Y
        for _ in range(3): o = s.o + s.ax * k[:, None] + O[:, :1] * s.X + O[:, 1:] * s.Y; r = s.B.rays(np.repeat(o, 48, 0), np.tile(d, (9, 1)), 0, .4)[2].reshape(9, 48); O[:, 0] += (r * np.cos(g)).mean(1); O[:, 1] += (r * np.sin(g)).mean(1)
        return np.stack([np.interp(h, k, gaussian_filter1d(O[:, i], 1.2, mode="nearest")) for i in (0, 1)], -1)
    def point(s, g, h, r): c = np.stack([np.interp(h, s.h, s.cx[:, i]) for i in (0, 1)], -1); return s.o + s.ax * h[..., None] + (c[..., 0] + r * np.cos(g))[..., None] * s.X + (c[..., 1] + r * np.sin(g))[..., None] * s.Y
    def look(s, A, g, h): return map_coordinates(A, [(g / (2 * np.pi) * s.nt) % s.nt, np.clip((h - s.h0) / s.dh, 0, len(s.h) - 1)], order=1, mode="grid-wrap")
    top, slack = None, None
    def rim(s, g):
        """where the winding ends at the top, per angle"""
        if "_rim" not in s.__dict__: t = np.array([s.h[np.argmax(c)] if c.any() else s.top for c in s.cover]); s._rim = gaussian_filter1d(np.minimum(t, gaussian_filter1d(t, 6, mode="wrap")), 4, mode="wrap")
        return np.interp(np.mod(g, 2 * np.pi), np.r_[s.g, 2 * np.pi], np.r_[s._rim, s._rim[0]])
    def pinch(s, g, h, r):
        """the last turn is pulled tight: over the topmost 45 mm the cloth comes in to the skin, gathered in small puckers; looser only where the fold has slipped"""
        if s.top is None: return r
        k = ss((s.rim(g) + .046 - h) / .040); d = np.abs(np.mod(g - s.slack[0] + np.pi, 2 * np.pi) - np.pi); k = k * (1 - .30 * ss(1.25 - d / s.slack[1])); a = s.look(s.skin, g, h) + .0008; q = g * 7.0; puck = .0016 * k * (np.abs(np.sin(q * 2.1 + 1.7 * np.sin(q * .43))) - .5) * ss((h - s.rim(g)) / .010 + .35)
        return a + (r - a) * (1 - .94 * k) + np.where(r - a > .001, puck, 0)
    def lay(s, g, hc, w, t, soft=(6, 5), step=60, nu=41):
        """lay a strip along angles g (radians, one step = one grid column), middle at hc, width w, thickness t. -> height field under it (len(g), nu)"""
        u = np.linspace(-.5, .5, nu); n = len(g); r = np.zeros((n, nu)); H = hc[:, None] + w[:, None] * u
        for a in range(0, n, step):
            b = min(a + step, n); base = s.look(s.R, np.repeat(g[a:b, None], nu, 1), H[a:b]); p = max(0, a - 30); x = np.vstack([r[p:a], base])
            for _ in range(25): x = np.maximum(gaussian_filter(x, soft, mode="nearest"), np.vstack([r[p:a], base])); x[:a - p] = r[p:a]
            r[a:b] = x[a - p:]; j = np.round(g[a:b] / (2 * np.pi) * s.nt).astype(int) % s.nt
            for k, i in zip(range(a, b), j): m = np.abs(s.h - hc[k]) < w[k] / 2; s.R[i, m] = np.maximum(s.R[i, m], np.interp(s.h[m], H[k], r[k]) + t); s.cover[i, m] = True
        return gaussian_filter1d(r, 5, axis=0, mode="nearest")

class Strip:
    """a strip lying on a limb: g, hc, w along it, r (n, nu) what it lies on"""
    def __init__(s, name, limb, g, hc, w, t, r, mat, bone, lo=14, wr=.0012, amp=1.0, ends=.012, seed=1, edge=.0022, isl=None):
        s.__dict__.update(name=name, limb=limb, g=g, hc=hc, w=w, t=t, r=r, mat=mat, bone=bone, lo=lo, wr=wr, amp=amp, ends=ends, seed=seed, edge=edge, isl=isl or name); rm = r.mean(1) + t; p = limb.point(g, hc, rm); s.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    def fold(s, x, u):
        """creases that run along a pulled strip, deeper in some places; also the slow swelling that the low mesh keeps"""
        q = np.stack([x * 6.5, u * s.w.mean() * 75 + 1.6 * kit.noise3(np.stack([x.ravel() * 9, u.ravel() * .8, 0 * x.ravel() + s.seed], 1), s.seed + 5).reshape(x.shape), 0 * x + s.seed * 3.1], -1).reshape(-1, 3); a = 1 - np.abs(kit.noise3(q, s.seed)) * 2.2; b = kit.noise3(q * (.8, .45, 1) + 9, s.seed + 1); return (np.clip(a, 0, 1) ** 2 * (.45 + .55 * ss(b * 1.6 + .5)) * s.wr * 2.0 - s.wr * .5).reshape(x.shape)
    def mesh(s, level, res=HI):
        Lt = s.s[-1]; k = len(s.g)
        if level == "hi": x = np.linspace(0, Lt, int(np.ceil(Lt / res)) + 1); n = max(int(np.ceil(s.w.mean() / res)), 6); u = np.linspace(-1, 1, n + 1); lip = np.array([.0, .35, .7]); U = np.r_[-1 - lip[::-1][:-1] * 0, u, 1 + lip[1:] * 0]; under = np.r_[1, .55, np.zeros(len(u)), .55, 1]
        else: x = np.linspace(0, Lt, s.lo + 1); U = np.array([-1, -.90, .90, 1.]); under = np.array([1., 0, 0, 1.])
        if level == "hi": U = np.r_[-.97, -1, u[1:-1] if False else u, 1, .97]; under = np.r_[1.15, .6, np.zeros(len(u)), .6, 1.15]
        i = np.interp(x, s.s, np.arange(k)); g = np.interp(i, np.arange(k), s.g); hc = np.interp(i, np.arange(k), s.hc); w = np.interp(i, np.arange(k), s.w); X, V = np.meshgrid(x, U, indexing="ij")
        ew = lambda sg: 1 + s.edge * 2 / s.w.mean() * (fb(np.stack([x, 0 * x + sg * 3.3, 0 * x + s.seed], 1), 14, s.seed, 2) + (.6 * fb(np.stack([x, 0 * x + sg * 3.3, 0 * x + s.seed], 1), 90, s.seed + 1, 2) if level == "hi" else 0))
        H = hc[:, None] + V * (w / 2)[:, None] * np.where(V < 0, ew(-1)[:, None], ew(1)[:, None]); nu = s.r.shape[1]; R = map_coordinates(s.r, [np.repeat(i[:, None], len(U), 1), np.clip((V + 1) / 2, 0, 1) * (nu - 1)], order=1, mode="nearest")
        th = s.t * np.sqrt(np.clip(1 - np.clip(np.abs(V), 0, 1) ** 10, .12, 1)) if level == "hi" else s.t * .93 + s.r.mean() * (1 - np.cos((s.g[-1] - s.g[0]) / s.lo / 2)) * .62; R = R + th * (1 - under) + (s.fold(X, V) * (1 - under) if level == "hi" else 0)
        G = np.repeat(g[:, None], len(U), 1); R = s.limb.pinch(G, H, R)
        if s.ends:                                                                   # both ends turn down into what they lie on
            e = np.minimum(x, Lt - x); R = R - (s.t * 1.1 * (1 - ss(e / s.ends)))[:, None]
        co = s.limb.point(G, H, R).reshape(-1, 3); n, m = X.shape; a = np.arange(n - 1)[:, None]; b = np.arange(m - 1)[None]; v = lambda a, b: (a * m + b).ravel(); A, B, C_, D = v(a, b), v(a, b + 1), v(a + 1, b + 1), v(a + 1, b); tr = np.concatenate([np.stack([A, B, C_], 1), np.stack([A, C_, D], 1)])
        pu = np.cumsum(np.r_[0, np.maximum(np.abs(np.diff(U)) * s.w.mean() / 2, np.abs(np.diff(under)) * s.t)]); uv = np.stack([np.broadcast_to(pu, X.shape), X], -1).reshape(-1, 2)[tr]
        nn = kit.vertex_normals(co, tr); out = co - (s.limb.o + ((co - s.limb.o) @ s.limb.ax)[:, None] * s.limb.ax)
        if (nn * out).sum() < 0: tr = tr[:, ::-1].copy(); uv = uv[:, ::-1].copy(); nn = -nn
        d = dict(name=s.name, bone=s.bone, mat=s.mat, co=co, tris=tr.astype(np.int32), uv=uv, isl=np.full(len(tr), s.isl))
        if level == "hi": h, p, q = relief(co, s.mat, s.seed, s.amp, .010 if s.mat == "leather" else .013); d["co"] = co + nn * h[:, None]; d["col"] = tint(s.mat, p, q)
        d["W"] = skin_weights(d["co"]); return d

def skin_weights(x):
    _, t, W, B = flesh(); ti, b, _ = B.closest(x); w = np.einsum("nk,nkb->nb", b, W[t[ti]]); return (w / w.sum(1, keepdims=True)).astype(np.float32)

# ------------------------------------------------------------------ calves
def leg_shapes(side):
    """[strip, strip, ...] wound round one calf and the limb grid after winding. The right shackle has slid down onto the ankle bone, so the winding goes on 26 mm further there"""
    if side in _c: return _c[side]
    sg = 1 if side == "Left" else 0; rs = np.random.RandomState(70 + sg); f0, f1 = design.WRAPS[1:]; b = side + "Leg"; L = Limb(b, f0 - .10, min(f1 + .06, .99)); T0, T1 = f0 * L.L, f1 * L.L + (.026, 0)[sg]; L.top = T0; L.slack = (np.radians((52, 38)[sg]), np.radians((34, 40)[sg])); S = "L" if sg else "R"; out = []; d = 2 * np.pi / L.nt
    def wind(nm, turns, start, h0, h1, w, t, tilt, seed, wr=.0016, torn=(.05, .10), slant=1):
        n = int(turns * L.nt); g = start + np.arange(n) * d; k = np.linspace(0, 1, n); ph = np.interp(k * turns, np.arange(int(turns) + 3), rs.uniform(0, 6.28, int(turns) + 3)); am = np.interp(k * turns, np.arange(int(turns) + 3), rs.uniform(.5, 1.3, int(turns) + 3))
        hc = h0 + (h1 - h0) * (k + .012 * np.sin(k * turns * 2.1)) + tilt * am * np.sin(g + ph * .35) + .0025 * gaussian_filter1d(rs.randn(n), 25) * 5; ww = w * (1 + .14 * gaussian_filter1d(rs.randn(n), 45) * 9); ww = np.clip(ww, w * .72, w * 1.2)
        hc = np.minimum(np.maximum(hc + .012 * ss((k - .80) / .15) * np.sin(g + 1 + sg), T0 + ww / 2 - .020), T1 - ww / 2 + .004)
        m = np.arange(n) * d * .10; e0, e1 = ss(m / torn[0]), ss((m[-1] - m) / torn[1]); jr = np.random.RandomState(seed + 500); jag = 1 + .15 * np.interp(m, np.cumsum(jr.uniform(.0022, .0090, n)), jr.uniform(-1, 1, n)) * (1 - ss((e1 - .85) / .14)); q = (.35 + .65 * e0) * (.22 + .78 * e1) * jag; hc = hc + slant * ww * (1 - q) * .42; ww = ww * q                       # torn off at a slant, not cut
        r = L.lay(g, hc, ww, t); out.append(Strip("wrap_%s_%s" % (S, nm), L, g, hc, ww, t, r, "rag", b, wr=wr, seed=seed, edge=.0030)); L.__dict__.setdefault("tip", {})[nm] = (g[-1], hc[-1], g[0], hc[0])
    wind("a", 9.6 + .5 * sg, 2.1 + sg, T1 - .030, T0 + .036, .072, .0032, .0085, 81 + sg)                       # from the ankle up, each turn over the one below
    wind("b", 2.6, .6 + 2.2 * sg, T0 + .075, T1 - .095, .050, .0030, .030, 91 + sg)                               # a second rag tied across it, steeper
    _c[side] = (out, L); return _c[side]

def slipped(side, res=None):
    """a loop of the last turn that has slid over the edge and hangs down outside. -> (high mesh, its outer radius as a grid like Limb.R, nan where it is not)"""
    k = "slip" + side
    if (k, res) in _c: return _c[k, res]
    st, L = leg_shapes(side); sg = 1 if side == "Left" else 0; g0, hw = L.slack; sag = (.034, .046)[sg]; n = max(int(2 * hw * .09 / res), 30) if res else 200; m = max(int((sag + .055) / res), 24) if res else 160; x = np.linspace(-1, 1, n); g = g0 + hw * x; E = ss((1 - np.abs(x)) / .62); E = E * (1 + .16 * np.sin(x * 4 + sg)); T = L.rim(g); nz = lambda y, f, sd, a: a * fb(np.stack([x * f, 0 * x + y, 0 * x + sd], 1), 1., 700 + sd + sg, 2)
    sk = lambda h: L.look(L.skin, g, h); ou = lambda h: L.pinch(g, h, L.look(L.R, g, h)); low = T + .004 + sag * E * (1 + nz(0, 2.6, 1, .30)) + nz(0, 14, 2, .0022)
    H = np.stack([T + .010, T + .001, T - .009 * E, T - .0125 * E, T - .008 * E, T + .002 + .20 * (low - T), T + .55 * (low - T), low - .002, low, low - .003], 1); off = np.stack([0 * x + .0010, .0012 + .0008 * E, .0016 + .0020 * E, .0022 + .0060 * E, .0032 + .0100 * E, .0028 + .0105 * E, .0026 + .0088 * E, .0026 + .0055 * E, .0016 + .0042 * E, .0004 + .0016 * E], 1)
    R = np.stack([(sk if j < 4 else ou)(np.maximum(H[:, j], T - .02)) + off[:, j] for j in range(10)], 1); R[:, 4] = np.maximum(R[:, 4], R[:, 3]); v = np.r_[0, np.cumsum(np.hypot(np.diff(H.mean(0)), np.diff(R.mean(0))) + 1e-4)]; v /= v[-1]; q = np.linspace(0, 1, m); from scipy.interpolate import PchipInterpolator as Pc; H, R = Pc(v, H, axis=1)(q), Pc(v, R, axis=1)(q); out_ = ss((q - .30) / .15) * ss((1.0 - q) / .06)
    dr = .0024 * np.sin(q[None] * 15 + 2.2 * x[:, None] ** 2 * 3 + 1.3 * np.sin(x[:, None] * 3 + sg)) + .0016 * np.sin(x[:, None] * 13 + q[None] * 5 + 2 * np.sin(x[:, None] * 4)); R = R + dr * out_ * E[:, None]; G = np.repeat(g[:, None], m, 1); co = L.point(G, H, R).reshape(-1, 3); a = np.arange(n - 1)[:, None]; b = np.arange(m - 1)[None]; w = lambda a, b: (a * m + b).ravel(); A, B, C_, D = w(a, b), w(a, b + 1), w(a + 1, b + 1), w(a + 1, b); t = np.concatenate([np.stack([A, B, C_], 1), np.stack([A, C_, D], 1)])
    if not res:
        Z = np.full(L.R.shape, np.nan); i = np.round(np.mod(G, 2 * np.pi) / (2 * np.pi) * L.nt).astype(int).ravel() % L.nt; j = np.clip(np.round((H - L.h0) / L.dh).astype(int).ravel(), 0, len(L.h) - 1); F = np.full(L.R.shape, -1.); np.maximum.at(F, (i, j), R.ravel()); Z[F > 0] = F[F > 0]; _c[k, res] = Z; return Z
    nn = kit.vertex_normals(co, t); o_ = co - (L.o + ((co - L.o) @ L.ax)[:, None] * L.ax); o_ = o_.reshape(n, m, 3)[:, int(m * .6)]; flip = (nn.reshape(n, m, 3)[:, int(m * .6)] * o_).sum() < 0
    if flip: t = t[:, ::-1].copy(); nn = -nn
    h, p, c2 = relief(co, "rag", 740 + sg, 1.0, .013); nm = "wrap_%s_slip" % side[0]; pu = np.stack([(G * .09).ravel(), np.tile(q * v.size * .01, n)], 1); co = co + nn * h[:, None]; d = dict(name=nm, bone=side + "Leg", mat="rag", co=co, tris=t.astype(np.int32), uv=pu[t], isl=np.full(len(t), nm), col=tint("rag", p, c2), W=skin_weights(co)); return d

def leg_support(side):
    """what the ankle shackle has to clear: the wound calf, as a ray caster (skin where nothing is wound)"""
    k = "sup" + side
    if k not in _c:
        L = leg_shapes(side)[1]; R = np.where(L.cover, L.R + .0015, L.skin); n, m = R.shape; G, Z = np.meshgrid(L.g, L.h, indexing="ij"); co = L.point(G, Z, R).reshape(-1, 3); a = np.arange(n)[:, None]; b = np.arange(m - 1)[None]; a1 = (a + 1) % n; v = lambda a, b: (a * m + b).ravel(); t = np.concatenate([np.stack([v(a, b), v(a, b + 1), v(a1, b + 1)], 1), np.stack([v(a, b), v(a1, b + 1), v(a1, b)], 1)])
        x, ft, _, _ = flesh(); s = 1 if side == "Left" else -1; q = (x[:, 2] < L.o[2]) & (x[:, 0] * s > 0); ft = ft[q[ft].all(1)]; _c[k] = kit.BVH(np.vstack([co, x]), np.vstack([t, ft + len(co)]))
    return _c[k]

def threads(st, L, n, seed, res=.0011):
    """pulled threads along the edges of the strips; high mesh only"""
    rs = np.random.RandomState(seed); out = []
    for i in range(n):
        s = st[rs.randint(len(st))]; k = rs.randint(40, len(s.g) - 40); e = rs.choice([-1, 1]); ln = rs.uniform(.012, .042); m = 7; u = np.linspace(0, 1, m); h = s.hc[k] + e * s.w[k] / 2 * .97 + np.cumsum(rs.uniform(-.2, 1.0, m)) * ln / m * rs.uniform(.2, 1.1) - .001; g = s.g[k] + np.cumsum(rs.uniform(-.3, 1.0, m)) * rs.choice([-1, 1]) * ln / m / .09
        if h.max() > L.h[-1] - .055: continue
        r = L.pinch(g, h, L.look(L.R, g, h)) + .0012 + .006 * rs.rand() * np.sin(u * rs.uniform(1.5, 3.1)); p = curve(L.point(g, h, r), 30); b = Bar("thread", p, unit(p - L.o), .0014, .0013, .0005, mat="rag", uneven=0, bev=.0004, amp=.12, isl="thread", W=skin_weights); out.append(b.mesh("hi", res))
    return out

class Sleeve:
    """low mesh of a wound calf: one tube round the outside of the strips, its upper edge following the uppermost turn"""
    def __init__(s, name, L, bone, na=20, nh=17): s.name, s.L, s.bone, s.na, s.nh = name, L, bone, na, nh
    def mesh(s, level, res=HI):
        L = s.L; R = np.where(L.cover, L.R, np.nan); top = np.array([L.h[np.argmax(c)] for c in L.cover]); bot = np.array([L.h[len(L.h) - 1 - np.argmax(c[::-1])] for c in L.cover]); Z = slipped(s.bone[:-3]); zt = np.array([L.h[np.argmax(c)] if c.any() else 9. for c in ~np.isnan(Z)]); top = np.minimum(gaussian_filter1d(top, 5, mode="wrap") + .001, gaussian_filter1d(np.minimum(zt, top), 3, mode="wrap") + .001); Zf = np.where(np.isnan(Z), 0, Z); bot = gaussian_filter1d(bot, 5, mode="wrap") - .001
        F = np.where(L.cover, L.R, L.skin); F = gaussian_filter(F, (4, 2.5), mode=("wrap", "nearest")); g = np.arange(s.na) / s.na * 2 * np.pi; j = np.round(g / (2 * np.pi) * L.nt).astype(int) % L.nt; k = np.linspace(0, 1, s.nh + 1); k = .75 * k + .25 * k ** 2; H = top[j][:, None] + (bot - top)[j][:, None] * k; G = np.repeat(g[:, None], s.nh + 1, 1); r = np.maximum(L.pinch(G, H, L.look(F, G, H)) + .0008, L.look(gaussian_filter(np.where(Zf > 0, Zf, np.where(L.cover, 0, 0)), 0), G, H))
        for _ in range(3):                                                          # the flat faces between the points must not dip under the skin
            for f in (.25, .5, .75): r1, H1 = np.roll(r, -1, 0), np.roll(H, -1, 0); d = 2 * np.pi / s.na; g_ = f * d; m_ = r * r1 * np.sin(d) / (r * np.sin(g_) + r1 * np.sin(d - g_)); lack = np.maximum(L.look(L.skin, (G + g_) % (2 * np.pi), H * (1 - f) + H1 * f) + .0008 - m_, 0); r = r + np.maximum(lack, np.roll(lack, 1, 0))
        r = np.hstack([L.look(L.skin, G[:, :1], H[:, :1]) + .0005, r]); H = np.hstack([H[:, :1] + .0005, H]); G = np.hstack([G[:, :1], G])
        co = L.point(G, H, r).reshape(-1, 3); n, m = G.shape; a = np.arange(n)[:, None]; b = np.arange(m - 1)[None]; a1 = (a + 1) % n; v = lambda a, b: (a * m + b).ravel(); t = np.concatenate([np.stack([v(a, b), v(a, b + 1), v(a1, b + 1)], 1), np.stack([v(a, b), v(a1, b + 1), v(a1, b)], 1)]); rm = L.R[L.cover].mean(); A = np.broadcast_to(a, (n, m - 1)).ravel(); B = np.broadcast_to(b, (n, m - 1)).ravel(); y = np.hstack([H[:, :1] - .006, H[:, 1:]])
        p = lambda i, j: np.stack([(A + i) / n * 2 * np.pi * rm, y[(A + i) % n, B + j]], 1); uv = np.concatenate([np.stack([p(0, 0), p(0, 1), p(1, 1)], 1), np.stack([p(0, 0), p(1, 1), p(1, 0)], 1)]); nn = kit.vertex_normals(co, t); out = co - (L.o + ((co - L.o) @ L.ax)[:, None] * L.ax)
        if (nn * out).sum() < 0: t = t[:, ::-1].copy(); uv = uv[:, ::-1].copy()
        return dict(name=s.name, bone=s.bone, mat="rag", co=co, tris=t.astype(np.int32), uv=uv, isl=np.full(len(t), s.name), W=skin_weights(co))

def leg_parts(level, res):
    out = []
    for side in ("Left", "Right"):
        st, L = leg_shapes(side); S = side[0]; b = side + "Leg"; rs = np.random.RandomState(33 + (S == "L"))
        if level == "hi": m = [x.mesh("hi", res) for x in st] + [slipped(side, res)] + threads(st, L, 70, 900 + (S == "L")); o = np.cumsum([0] + [len(x["co"]) for x in m]); out.append(dict(name="wrap_" + S, bone=b, mat="rag", co=np.concatenate([x["co"] for x in m]), tris=np.concatenate([x["tris"] + a for x, a in zip(m, o)]), uv=np.concatenate([x["uv"] for x in m]), isl=np.concatenate([x["isl"] for x in m]), W=np.concatenate([x["W"] for x in m]), col=np.concatenate([x["col"] for x in m])))
        else: out.append(Sleeve("wrap_" + S, L, b).mesh("lo"))
        # loose ends: the strip comes out from under a turn, hangs down the outside and frays
        for i, (f, ln, w) in enumerate((("a", .155, .030), ("b", .110, .024))):
            g, h = L.tip[f][:2]; end = design.SHACKLES['ankle'][1] * L.L - design.SHACKLES['ankle'][2] / 2 - .010; h = min(h, end - .085); ln = min(ln, end - h); g0 = np.array([g] * 9) + np.linspace(-.10, .02, 9) ** 1; hh = h + np.r_[-.002, .001, np.linspace(.010, ln, 7)]; rr = np.array([L.look(L.R, g0[k:k + 1], hh[k:k + 1])[0] for k in range(9)]); lift = .0045 + .010 * np.sin(np.linspace(0, 2.6, 9)); lift[:3] = -.0075, -.0045, .0015; P = curve(L.point(g0 + np.linspace(0, .16, 9) * rs.choice([-1, 1]), hh, np.maximum.accumulate(rr[::-1])[::-1] * .4 + rr * .6 + lift), 160); u = np.linspace(0, 1, 160); N = P - (L.o + ((P - L.o) @ L.ax)[:, None] * L.ax)
            out.append(Bar("wrap_%s_tail%d" % (S, i), P, N, w * (1.12 - .30 * u - .55 * ss((u - .80) / .20) * (1 + .5 * np.sin(u * 140))) * (.70 + .30 * ss(u / .15)) * (1 + .07 * np.sin(u * 17 + i) + .06 * np.sin(u * 43 + 2 * i)), .0040, .0016, bone=b, mat="rag", lo=5, rim="four", shape=lambda x, a, b, i=i: (a + .0045 * np.sin(x * 7 + i), b + (np.abs(a) * .55 - .18 * np.abs(a).max(1, keepdims=True)) * np.sin(x * 4.2 + 1.1 * i + .7) + .0011 * np.sin(a * 520 + x * 7) * ss(x / .2)), twist=np.radians(52 * u ** 1.5 * (1 if i else -1)), uneven=.0030, bev=.0015, W=skin_weights, plain=True).mesh(level, res))
    return out

# ------------------------------------------------------------------ forearms
def arm_parts(level, res):
    if "arm" not in _c:
        _c["arm"] = []
        for side in ("Left", "Right"):
            S = side[0]; b = side + "ForeArm"; rs = np.random.RandomState(20 + (S == "L")); L = Limb(b, .40, .84, gap=.0010); d = 2 * np.pi / L.nt; mir = 1 if S == "L" else -1; out = _c["arm"]
            # name, middle (share of the forearm), width, thickness, tilt (m), turns, where it starts
            T = (("a", .535, .042, .0046, .0065, 1.10, 2.6), ("b", .612, .024, .0042, -.0085, 1.12, 3.4), ("c", .725, .038, .0048, .0040, 1.13, 4.1), ("d", .668, .018, .0040, .0110, 1.10, 3.0)) if S == "L" else (("a", .540, .030, .0044, -.0060, 1.12, 3.2), ("b", .640, .046, .0048, .0050, 1.12, 2.5), ("c", .752, .026, .0042, -.0050, 1.10, 3.8), ("d", .590, .017, .0040, .0120, 1.10, 2.9))
            for i, (nm, f, w, t, tilt, turns, g0) in enumerate(T):
                n = int(turns * L.nt); g = g0 + np.arange(n) * d; k = np.arange(n) / n; hc = f * L.L + tilt * np.sin(g + rs.uniform(0, 6)) + .0012 * np.sin(2 * g + rs.uniform(0, 6)) + (k - .5) * .004; ww = w * (1 + .05 * np.sin(3 * g + i) + .03 * np.sin(7 * g)); r = L.lay(g, hc, ww, t, soft=(9, 5), step=60)
                out.append(Strip("strap_%s_%s" % (S, nm), L, g, hc, ww, t, r, "leather", b, lo=11, wr=.0007, seed=int(300 + 10 * i + (S == "L")), edge=.0014, ends=.004, amp=1.15)); s = out[-1]
                e = n - 14; p = L.point(g[e:e + 1], hc[e:e + 1], r[e, 20:21] + t)[0]; q = L.point(g[e:e + 1], hc[e:e + 1], r[e, 20:21] + t + .01)[0]; N = unit(q - p)
                if (S, nm) == ("L", "c") or (S, nm) == ("R", "b"):                             # buckle: a bent square of wire with a prong, the end of the strap hangs out of it
                    e = n - 58; p = L.point(g[e:e + 1], hc[e:e + 1], r[e, 20:21] + t)[0]; q = L.point(g[e:e + 1], hc[e:e + 1], r[e, 20:21] + t + .01)[0]; N = unit(q - p); T_ = unit(L.point(g[e + 5:e + 6], hc[e:e + 1], r[e, 20:21] + t)[0] - p); A = np.cross(N, T_); hw, hl = w / 2 + .0075, .0165; c = p + N * .0036
                    sq = np.array([(-hl, -hw), (0, -hw * 1.03), (hl, -hw), (hl * 1.05, 0), (hl, hw), (0, hw * 1.03), (-hl, hw), (-hl * 1.02, 0)]); ang = np.linspace(0, 2 * np.pi, 160, endpoint=False); ex = .30; sq = np.stack([hl * np.sign(np.cos(ang)) * np.abs(np.cos(ang)) ** ex, hw * np.sign(np.sin(ang)) * np.abs(np.sin(ang)) ** ex], 1); P = c + sq[:, :1] * T_ + sq[:, 1:] * A - N * (.10 * sq[:, :1] ** 2 / .0165 + (sq[:, 1:] / hw) ** 2 * hw * .05)
                    P = curve(P[::4], 200, closed=True); out.append(Bar("buckle_" + S, P, N, .0072, .0066, None, closed=True, bone=b, mat="iron", lo=[0, .055, .195, .305, .445, .555, .695, .805, .945, 1.0], rim="four", uneven=.0003, amp=.7, cell=.009))
                    u = np.linspace(-1, 1.12, 40); out.append(Bar("buckle_%s_prong" % S, c + T_ * (u * hl)[:, None] + N * (.0040 + .0022 * (1 - u ** 2))[:, None], N, .0056 * (1 - .25 * ss(u)), .0050, None, bone=b, mat="iron", lo=1, rim="four", uneven=.0002, amp=.5, cell=.009, plain=True))
                    # its loose end, standing off
                    u = np.linspace(0, 1, 8); P = c + T_ * (hl + u * .085)[:, None] + N * (-.0020 + .016 * u ** 1.4 + .006 * np.sin(u * 4))[:, None] + A * (mir * .010 * u ** 2)[:, None]; P = P - N * ((hl + u * .085) ** 2 / (2 * .088))[:, None]; out.append(Bar("buckle_%s_end" % S, curve(P, 90), N, w * .92 * (1 - .55 * np.linspace(0, 1, 90) ** 7), .0044, .0016, bone=b, mat="leather", lo=4, rim="four", uneven=.0006, bev=.0016, amp=1.0, plain=True))
                else: out.append(Dome("strap_%s_%s_rivet" % (S, nm), p + N * -.0004, N, RIVET(.0062, .0036), bone=b, lo=6, lo_rows=[1, 4], isl="strap_rivet"))
    out = []
    for s in _c["arm"]: m = s.mesh(level, res); out.append(m)
    return out

# ------------------------------------------------------------------ cords, thongs and rags on the cage
# middle line of a tightly pulled overhand knot in a cord one unit thick, pulled along z (found by relaxing a string with thickness)
KNOT = np.array([[0.0,0.0,-1.7],[-0.01,0.03,-1.24],[0.03,0.12,-0.79],[0.24,0.23,-0.4],[0.52,0.47,-0.13],[0.58,0.81,0.19],[0.43,1.07,0.54],[0.13,1.17,0.87],[-0.24,1.09,1.13],[-0.61,0.85,1.27],[-0.89,0.47,1.25],[-0.98,0.04,1.11],[-0.9,-0.34,0.87],[-0.67,-0.59,0.56],[-0.32,-0.68,0.27],[0.05,-0.72,-0.01],[0.42,-0.74,-0.3],[0.74,-0.61,-0.61],[0.94,-0.3,-0.88],[0.99,0.13,-1.05],[0.86,0.57,-1.12],[0.58,0.93,-1.04],[0.24,1.14,-0.82],[-0.1,1.17,-0.5],[-0.34,1.0,-0.15],[-0.43,0.69,0.18],[-0.28,0.35,0.46],[-0.04,0.17,0.8],[0.02,0.05,1.25],[0.0,0.0,1.7]])
# degrees along the chin band, length (m), width at the top, kind, heights of the overhand knots (share of the length), torn to threads at the end
STRANDS = ((-61, .245, .0135, "thong", (.70,), 0), (-40, .450, .0150, "cord", (.36,), 1), (-17, .345, .0340, "rag", (), 0), (11, .400, .0140, "thong", (), 0), (34, .310, .0155, "cord", (.22, .80), 1), (58, .205, .0310, "rag", (), 0))
def along(P, N0):
    """front directions carried along a line without turning round it"""
    T = unit(np.gradient(P, axis=0)); N = np.zeros_like(P); n = unit(N0 - (N0 @ T[0]) * T[0])
    for i in range(len(P)): n = unit(n - (n @ T[i]) * T[i]); N[i] = n
    return N

class Pair:
    """one part made in two ways: hi is the real thing, lo the plain shape round it"""
    def __init__(s, hi, lo): s.h, s.l, s.name = hi, lo, lo.name
    def mesh(s, level, res=HI):
        if level == "lo": return s.l.mesh("lo")
        m = [x.mesh("hi", res) for x in s.h]; o = np.cumsum([0] + [len(x["co"]) for x in m]); d = dict(m[0], name=s.name, isl=np.full(sum(len(x["tris"]) for x in m), s.l.isl)); d.update(co=np.concatenate([x["co"] for x in m]), tris=np.concatenate([x["tris"] + a for x, a in zip(m, o)]).astype(np.int32), uv=np.concatenate([x["uv"] for x in m]), col=np.concatenate([x["col"] for x in m])); return d

def strand_shapes():
    if "str" in _c: return _c["str"]
    B, S = body.bind(), body.stand(); i = body.IX["Head"]; dn = unit(B.A[i] @ np.linalg.solve(S.A[i], np.array((0, 0, -1.)))); K = design.HEAD_K; th, p, n = iron.band_line(design.CAGE_BANDS[2], None, 98, wob=.7, seed=len("chin") + ord("c")); D = lambda v: unit(v @ B.A[i].T); out = []
    for k, (a, ln, w, kind, knots, torn) in enumerate(STRANDS):
        rs = np.random.RandomState(620 + k); j = np.argmin(np.abs(np.degrees(th) - a)); c = design.head_to(B, p[j] - n[j] * .0027); N = D(n[j]); A = D(p[j + 1] - p[j - 1]); V = np.cross(N, A); V = V * np.sign(V[2]); mat = "rag" if kind == "rag" else "leather"; hh = .0145 * K / 2 + .0040; ht = .0054 * K / 2 + .0036
        # a turn round the band, pulled tight, and the hitch under it
        g = np.linspace(0, 2 * np.pi, 120, endpoint=False); e = .42; sp = lambda x: np.sign(x) * np.abs(x) ** e; lean = rs.uniform(-.0035, .0035); loop = c + (hh * sp(np.cos(g)))[:, None] * V + (ht * sp(np.sin(g)))[:, None] * N + A * (.0025 * np.sin(g + k) + lean * np.cos(g))[:, None]; loop = curve(loop[::3], 160, closed=True); rad = unit(loop - c)
        out.append((k, Bar("strand_%d_loop" % k, loop, rad, dict(cord=.0125, thong=.0140, rag=.0230)[kind], dict(cord=.0070, thong=.0040, rag=.0062)[kind], .0030 if kind == "cord" else .0016, closed=True, bone="Head", mat=mat, lo=[0, .25, .5, .75, 1], rim="four", uneven=.0005)))
        top = c - V * (hh + .001) + N * .002; kn = np.linspace(-1, 1, 60); kw, kl = dict(cord=(.0185, .0170), thong=(.0170, .0150), rag=(.0275, .0240))[kind]; kw *= rs.uniform(.92, 1.10)
        out.append((k, Bar("strand_%d_knot" % k, top + V * .006 - (V * (kl + .002)) * ((kn + 1) / 2)[:, None] + A * (.0022 * np.sin(kn * 2.2 + k * 1.9))[:, None], N, kw * np.sqrt(1 - .58 * kn ** 2), kw * .82 * np.sqrt(1 - .58 * kn ** 2), None, bone="Head", mat=mat, lo=2, rim="pent", uneven=.0012, bev=.003, cell=.008, plain=True, shape=lambda x, a, b, k=k: (lambda f: (a * f, b * f))(1 + .16 * np.cos(2 * np.arctan2(b, a) + x * 7.5 + k) + .07 * np.cos(5 * np.arctan2(b, a) - x * 5)))))
        # how it hangs: down, with one slow bow of 10-20 mm, never dead straight
        m = 15; u = np.linspace(0, 1, m); bow = rs.uniform(.6, 1.) * .017 * rs.choice([-1, 1]); f = rs.uniform(1.05, 1.5); lat = bow * (np.sin(np.pi * f * u + .25) - np.sin(.25)) * (.35 + .65 * u) + rs.uniform(-.008, .008) * u; dep = -.006 * np.sin(np.pi * u) + rs.uniform(-.006, .008) * u ** 2 + .003 * np.sin(np.pi * 2.3 * u + k)
        P = top - V * (kl - .006) + dn * (u * ln)[:, None] + A * lat[:, None] + N * dep[:, None]; L = curve(P, 500); u = np.linspace(0, 1, 500); nm = "strand_%d" % k
        if kind == "rag":                                                          # a torn strip folded along its length, gathered at the hitch, its end torn at a slant
            ww = w * (.50 + .62 * np.sin(np.pi * np.clip(u * 1.02 + .06, 0, 1)) ** .8 - .22 * u ** 2) * (1 + .10 * np.sin(u * 19 + k) + .07 * np.sin(u * 47 + 2 * k)); vee = lambda x, a, b, k=k: (a + (np.abs(a).max(1, keepdims=True) * .5) * ss((x - .90) / .10) * (1 if k % 2 else -1), b + (np.abs(a) * .62 - .20 * np.abs(a).max(1, keepdims=True)) * np.sin(x * 4.4 + .9 * k + .6) + .0012 * np.sin(a * 420 + x * 9))
            tw = np.radians(rs.choice([-1, 1]) * (110 * u + 35 * np.sin(u * 7))); q, ql = [Bar(nm, L, N, ww * (1 - .55 * ss((u - .88) / .12)), t_, t_ * .4, bone="Head", mat=mat, lo=7, rim="rag", uneven=.0034 * (t_ < .005), bev=.0016, plain=True, shape=vee, twist=tw) for t_ in (.0042, .0085)]; fr = []; F = along(L, N)
            rim_ = q.mesh("hi", .003)["co"]; h_ = (rim_ - L[0]) @ dn
            for _ in range(18): z = rs.uniform(.30, .985) * h_.max(); m_ = np.nonzero(np.abs(h_ - z) < .004)[0]; v = rim_[m_] - rim_[m_].mean(0); q0 = rim_[m_[np.argmax(v @ unit(np.cross(rs.randn(3), dn)))]]; W_ = unit(q0 - rim_[m_].mean(0)); W_ = unit(W_ - (W_ @ dn) * dn); x = np.linspace(0, 1, 6)[:, None]; fr.append(Bar("t", curve(q0 - W_ * .002 + (dn + W_ * rs.uniform(.1, .7) + np.cross(W_, dn) * rs.uniform(-.4, .4)) * x * rs.uniform(.012, .032) + np.cumsum(rs.uniform(-.0009, .0009, (6, 3)), 0), 30), np.cross(W_, dn), .0015, .0013, None, bone="Head", mat="rag", uneven=0, bev=.0004, amp=.1))
            out.append((k, Pair([q] + fr, ql))); continue
        flat = kind == "thong"; dk = (.0066 if flat else w * .74); rk = 1.62 * dk; cen = []; X = [L]; H_ = [np.full(500, -1.)]; way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        for q in sorted(knots, reverse=True):                                       # tie the knots into the line, from the lowest up
            i0, i1, im = [np.searchsorted(way, q * way[-1] + x * dk * 1.75) for x in (-1, 1, 0)]; i1 = min(i1, 497); z = unit(L[i1] - L[i0]); x_ = unit(np.cross(z, unit(rs.randn(3)))); y_ = np.cross(z, x_); mid = (L[i0] + L[i1]) / 2; tie = curve(mid + (KNOT * np.linalg.norm(L[i1] - L[i0]) / (KNOT[-1, 2] - KNOT[0, 2])) @ np.stack([x_, y_, z]), 260); t0, h0 = X.pop(0), H_.pop(0); X = [t0[:i0], tie[1:-1], t0[i1 + 1:]] + X; H_ = [h0[:i0], np.full(258, q), h0[i1 + 1:]] + H_; cen.append((im / 499, mid))
        R = np.vstack(X); inside = np.concatenate(H_); l_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))]; M = max(int(l_[-1] / .0008), 500); z = np.linspace(0, l_[-1], M); R = np.stack([np.interp(z, l_, R[:, i_]) for i_ in range(3)], 1); R = gaussian_filter1d(R, 2.0, axis=0, mode="nearest"); tied = gaussian_filter1d(np.interp(z, l_, (inside >= 0).astype(float)), 6., mode="nearest"); drop = np.interp(((R - L[0]) @ dn), np.linspace(0, (L[-1] - L[0]) @ dn, 9), np.linspace(0, 1, 9)); F = along(R, N)
        if flat:                                                                    # a cut thong: flat, turned over once or twice, cracked, curling at the edges
            turn = rs.choice([-1, 1]) * np.pi * (1.0 if k % 2 else 1.7) * ss((drop - .12) / .7); wf = w * (1 - .28 * drop) * (1 + .05 * np.sin(drop * 17 + k)) * (1 - .75 * ss((drop - .93) / .07)); q = Bar(nm, R, F, wf * (1 - tied) + dk * 1.15 * tied, .0036 * (1 - tied) + dk * .82 * tied, .0012 + .0014 * tied, bone="Head", mat=mat, uneven=.0007, bev=.0010, cell=.0075, amp=1.1, twist=turn, plain=True, shape=lambda x, a, b: (a, b + .9 * a ** 2 / .012 * .30)); fr = []
            wl, tl = wf, .0052
        else:                                                                      # three thongs laid together, greasy: the lay is clogged and flattened in places and opens towards the end
            rate = 80 + 14 * k + 45 * fb(np.stack([z * 9, 0 * z + k, 0 * z], 1), 1., 31, 2); ph = np.cumsum(rate) * (z[1] - z[0]); clog = .05 + .13 * ss(fb(np.stack([z * 14, 0 * z + k + 5, 0 * z], 1), 1., 32, 2) * 1.6 + .55); wf = w * (1 - .42 * drop ** 1.3) * (1 + .07 * fb(np.stack([z * 22, 0 * z + k, 0 * z + 3], 1), 1., 33, 2)); z1 = z[-1]
            lay = lambda x, a, b, z=z / z1, ph=ph, cl=clog: (lambda f: (a * f, b * f))(1 + np.interp(x, z, cl) * (np.abs(np.cos(1.5 * (np.arctan2(b, a) - np.interp(x, z, ph)))) - .64) * 1.6); q = Bar(nm, R, F, wf * (1 - tied) + dk * tied, (wf * (1 - tied) + dk * tied) * .90, None, bone="Head", mat=mat, uneven=.0006, bev=.0022, plain=True, shape=lay); fr = []; wl, tl = wf, wf * .9
        # low mesh: one tube along the hanging line, thick where a knot sits
        x9 = np.linspace(0, 1, 500); g_ = sum((np.exp(-(np.abs((L - m_) @ dn) / (dk * 1.42)) ** 4) for _, m_ in cen), 0 * x9); wo = np.interp(x9, drop, wf); to = np.full(500, tl) if np.isscalar(tl) else np.interp(x9, drop, wf) * .92; sh = 0
        for _, m_ in cen: im = np.argmin(((L - m_) ** 2).sum(1)); dl = dk * 1.75 / ln; sh = sh or []; sh += [im / 499 - dl, im / 499 - dl * .45, im / 499 + dl * .45, im / 499 + dl]
        at = np.unique(np.r_[0, 1, np.round(np.clip(sh, 0, 1), 4)] if sh else np.array([0, 1.])); at = np.unique(np.r_[at, [x for x in ((.17, .33, .5, .67, .84) if flat else (.5,) if len(cen) > 1 else (.18, .60, .80)) if np.abs(at - x).min() > .07]])
        lo_ = Bar(nm, L, along(L, N), wo * (1 - g_) + rk * 1.72 * g_, to * (1 - g_) + rk * 1.60 * g_, None if not flat else .002, bone="Head", mat=mat, lo=list(at), rim="four" if flat and not cen else "pent", uneven=0, plain=True, twist=turn[np.searchsorted(drop, x9).clip(0, M - 1)] if flat and not cen else None)
        out.append((k, Pair([q] + fr, lo_)))
        if torn:                                                                   # the end has come apart into threads
            e = R[-1]; d0 = unit(R[-1] - R[-25]); fn = []
            for m_ in range(9): az = m_ * 2.4 + rs.uniform(-.3, .3); s_ = unit(np.cross(d0, F[-1]) * np.cos(az) + F[-1] * np.sin(az)); x = np.linspace(0, 1, 7)[:, None]; l9 = rs.uniform(.022, .056); fn.append(Bar("t", curve(e - d0 * .006 + s_ * wf[-1] * .22 + (d0 * (1 - x * .25) + dn * x * .3 + s_ * (rs.uniform(.10, .42) * x)) * x * l9 + np.cumsum(rs.uniform(-.0009, .0009, (7, 3)), 0), 40), F[-1], .0030 * np.linspace(1, .5, 40), .0026 * np.linspace(1, .5, 40), None, bone="Head", mat=mat, uneven=0, bev=.0006, amp=.15))
            x = np.linspace(0, 1, 20); lq = e - d0 * .006 + (d0 * .55 + dn * .45) * (x * .046)[:, None]; tuft = wf[-1] * np.interp(x, [0, .13, .5, 1], [.92, .98, 1.12, .42]); out.append((k, Pair(fn, Bar(nm + "_fray", lq, F[-1], tuft, tuft * .85, None, bone="Head", mat=mat, lo=[0, .5, 1], rim="pent", uneven=0, plain=True))))
    _c["str"] = out; return out

def strand_parts(level, res):
    out = []
    for k, s in strand_shapes(): m = s.mesh(level, res); m["strand"] = k; out.append(m)
    return out

def build(level="hi", res=None): r = res or .0016; return leg_parts(level, r) + arm_parts(level, r) + strand_parts(level, r)

if __name__ == "__main__":
    import time; t = time.time(); hi = build("hi"); sid = lambda P: np.concatenate([np.full(len(p["co"]), p.get("strand", -1), np.int8) for p in P]); j = iron.save(C + "wraps.npz", hi, strand=sid(hi)); print("hi", len(j["co"]), "vertices", len(j["tris"]), "triangles", "%.1f s" % (time.time() - t))
    lo = build("lo"); k = iron.save(C + "wraps_lo.npz", lo, strand=sid(lo)); g = {}
    for p in lo: q = p["name"].split("_")[0]; g[q] = g.get(q, 0) + len(p["tris"])
    print("lo", len(k["tris"]), g, "%.1f s" % (time.time() - t))
