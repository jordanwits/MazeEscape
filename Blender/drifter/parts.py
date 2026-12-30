"""The small hard parts and the pieces that are not cut from a flat pattern: buttons, drawstrings, laces, eyelets, the hat's cuff, the boots."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit, joints
from sculpt import ss, noise3
from tailor import spline, arclen, resample
from surf import Surf

def join(ms):
    """[(co, tris)] -> one mesh"""
    o = 0; C = []; T = []
    for c, t in ms: C.append(c); T.append(np.asarray(t) + o); o += len(c)
    return np.concatenate(C), np.concatenate(T).astype(np.int32)

def tube(path, r, sides=8, flat=1.0, up=None, caps=True):
    """swept tube with a twist-free frame. r may vary along it; flat < 1 squashes it along `up`. Returns co, tris, uv (arc length, angle 0..1)"""
    p = np.asarray(path, float); n = len(p); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); r = np.broadcast_to(np.asarray(r, float), n); a = np.zeros((n, 3))
    if up is None:
        a[0] = np.cross(t[0], (0, 0, 1) if abs(t[0][2]) < .9 else (1, 0, 0)); a[0] /= np.linalg.norm(a[0])
        for i in range(1, n): v = a[i - 1] - t[i] * (a[i - 1] @ t[i]); a[i] = v / np.linalg.norm(v)
    else: a = np.asarray(up, float); a = a - t * (a * t).sum(1, keepdims=True); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(t, a); ph = np.linspace(0, 2 * np.pi, sides, endpoint=False); co = p[:, None] + r[:, None, None] * (np.cos(ph)[None, :, None] * a[:, None] * flat + np.sin(ph)[None, :, None] * b[:, None]); i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij"); q = i * sides + j; w = i * sides + (j + 1) % sides
    T = np.concatenate([np.stack([q, w, w + sides], -1).reshape(-1, 3), np.stack([q, w + sides, q + sides], -1).reshape(-1, 3)]); co = co.reshape(-1, 3); uv = np.stack(np.broadcast_arrays(arclen(p)[:, None], ph[None] / (2 * np.pi)), -1).reshape(-1, 2)
    if caps: m = len(co); co = np.r_[co, p[:1] , p[-1:]]; uv = np.r_[uv, [[0, .5]], [[arclen(p)[-1], .5]]]; k = np.arange(sides); T = np.concatenate([T, np.c_[(k + 1) % sides, k, np.full(sides, m)], np.c_[(n - 1) * sides + k, (n - 1) * sides + (k + 1) % sides, np.full(sides, m + 1)]])
    w = T[:2 * (n - 1) * sides]; f = np.cross(co[w[:, 1]] - co[w[:, 0]], co[w[:, 2]] - co[w[:, 0]])
    if (f * (co[w].mean(1) - (p[w[:, 0] // sides] + p[np.minimum(w[:, 2] // sides, n - 1)]) / 2)).sum() < 0: T = T[:, [0, 2, 1]]
    return co, T.astype(np.int32), uv

def lathe(prof, pos, axis, sides, up=(0, 0, 1)):
    """revolve (radius, height) about `axis` at `pos`; the first point must be the centre"""
    z = np.asarray(axis, float); z /= np.linalg.norm(z); x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x); ph = np.linspace(0, 2 * np.pi, sides, endpoint=False); co = [pos + z * prof[0][1]]; loc = [(0, 0)]
    for r, h in prof[1:]: co += list(pos + z * h + r * (np.cos(ph)[:, None] * x + np.sin(ph)[:, None] * y)); loc += list(np.c_[r * np.cos(ph), r * np.sin(ph)])
    T = [(0, 1 + k, 1 + (k + 1) % sides) for k in range(sides)]
    for i in range(len(prof) - 2):
        for k in range(sides): a, b = 1 + i * sides + k, 1 + i * sides + (k + 1) % sides; T += [(a, a + sides, b + sides), (a, b + sides, b)]
    return np.array(co), np.array(T, np.int32), np.array(loc)

BTN = [(0, .0030), (.0030, .0031), (.0044, .0036), (.0058, .0046), (.0072, .0050), (.0083, .0044), (.0086, .0032), (.0078, .0016), (.0050, .0008), (.0046, -.0010)]
BTN_LOW = [(0, .0032), (.0046, .0036), (.0072, .0050), (.0086, .0030), (.0060, .0002)]
SUNK = .0010          # so deep a button sits in the cloth
def seat(at, p, uv):
    """the flat disc that fits the cloth under a button best: its middle and the way it faces. at(piece, pattern points) gives the places of the cloth"""
    a = np.arange(16) * np.pi / 8; q = at(p, np.asarray(uv) + .0070 * np.stack([np.cos(a), np.sin(a)], 1)); c = q.mean(0); n = np.cross(q - c, np.roll(q, -1, 0) - c).sum(0); return c, n / np.linalg.norm(n)
def button_spots(J, at=None):
    """position, outward direction and pattern spot of every jacket button; at: the mesh it is to lie on, else the sculpt with all that is sewn to it"""
    import detail as D; o = []
    for v in D.BUTTON_V: o.append(("front_r", (-.0005 * 0 - 0.0, v)))
    for s in ("front_l", "front_r"): o.append((s, (.133 * (1 if s[-1] == "l" else -1), .4660)))
    for s in ("sleeve_l", "sleeve_r"): o.append((s, (.0705 * (1 if s[-1] == "l" else -1), .026)))
    def cloth(p, q): x, n = J.at(p, q); return x + n * D.FN["jacket"](p, q, .0014)["h"][:, None]
    r = []
    for p, uv in o: x, n = seat(at or cloth, p, uv); r.append((x - n * SUNK, n, p, uv))
    return r
def capped(m, sides):
    """closes the back of a lathed part"""
    c, t, l = m; r = np.arange(len(c) - sides, len(c)); return np.r_[c, c[r].mean(0)[None]], np.r_[t, np.c_[r, np.full(sides, len(c)), np.roll(r, -1)].astype(np.int32)], np.r_[l, [(0, 0)]]
def buttons(J, low=False, at=None):
    rng = np.random.default_rng(4); ms = []; k = 12 if low else 48
    for x, n, p, uv in button_spots(J, at): a = n + rng.normal(0, .02, 3); ms.append(capped(lathe(BTN_LOW if low else BTN, x, a, k), k))
    c, t = join([(m[0], m[1]) for m in ms]); return c, t, np.concatenate([m[2] for m in ms])

def drawstring_paths(hood, hoodie, step=.0022, on=None):
    """out of the eyelets in the hood's rim, over the hood's lower edge and down the chest; ends knotted. on: (points, triangles) they have to lie on, else the two sculpts"""
    co, t = on or (np.concatenate([hoodie.co, hood.co]), np.concatenate([hoodie.t, hood.t + len(hoodie.co)])); B = kit.BVH(co, t); out = []
    for s, sg, ln, dx in (("hood_l", 1, .235, .012), ("hood_r", -1, .272, -.006)):
        e, n = hood.at(s, [(.0145 * sg, .030)]); e, n = e[0], n[0]; z = np.arange(0, ln, step); f = z / ln; x = e[0] + sg * dx * f + .004 * np.sin(f * 7 + sg) * f; q = np.c_[x, np.full(len(z), -.35), e[2] - z * .985]; y = np.full(len(z), 9.)
        for d in (-.0022, 0, .0022): h, _, r = B.rays(q + (d, 0, 0), np.tile([0., 1, 0], (len(q), 1))); y = np.minimum(y, np.where(h >= 0, q[:, 1] + r, 9.))          # as wide as the cord itself
        k = np.nonzero(y < 8)[0]; y = np.interp(np.arange(len(y)), k, y[k]) - .0034; lie = y.copy()
        for i in range(1, len(y)): y[i] = min(y[i], y[i - 1] + .11 * step)          # over the edge it hangs down almost straight until the chest meets it again
        for _ in range(14): y[1:-1] = np.minimum((y[:-2] + 2 * y[1:-1] + y[2:]) / 4, lie[1:-1])          # the cord bridges hollows
        p = np.c_[x, y, q[:, 2]]; w = ss(z / .0085)[:, None]; st = e + n * (.0034 * np.sin(np.pi * np.clip(z / .017, 0, .5)) + .0004)[:, None] + np.c_[z * 0, z * 0, -z]; p = st * (1 - w) + p * w; p[0] = e - n * .004; out.append(p)
    return out
def thinned(p, tol):
    """the points of a path that are needed to follow it within tol"""
    keep = {0, len(p) - 1}; todo = [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2: continue
        d = p[b] - p[a]; d = d / np.linalg.norm(d); v = p[a + 1:b] - p[a]; h = np.linalg.norm(v - (v @ d)[:, None] * d, axis=1); i = h.argmax()
        if h[i] > tol: keep.add(a + 1 + i); todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return np.array(sorted(keep))
def drawstrings(hood, hoodie, low=False, on=None):
    ms = []; L_ = drawstring_paths(hood, hoodie, on=on)
    for p in L_:
        l = arclen(p); L = l[-1]; r = np.full(len(p), .0025); k = np.exp(-((l - (L - .030)) / .0042) ** 2); r = r + .0030 * k + .0009 * ss((l - (L - .022)) / .02)          # knot, then a frayed tuft
        if low: m = np.nonzero((l > .003) & (l < L - .040))[0]; q = np.r_[0, l[m[thinned(p[m], .0008)]], L - .034, L - .030, L - .026, L - .018, L]; r = np.interp(q, l, r); p = np.stack([np.interp(q, l, p[:, j]) for j in range(3)], 1)
        ms.append(tube(p, r, 5 if low else 14))
    c, t = join([m[:2] for m in ms]); o = np.cumsum([0] + [arclen(p)[-1] + .01 for p in L_]); return c, t, np.concatenate([m[2] + (o[i], 0) for i, m in enumerate(ms)])

# ---------------------------------------------------------------- hat
RIBS = 132
class Hat:
    def __init__(self):
        import beanie as K; self.K = K; self.s = Surf("beanie"); q = self.s.q; self.H = float(q["H"]); self.len = q["length"]; self.th = q["th"]
    def base(self, th, v):
        """point on the hat at angle th, v metres above its edge measured along the knit"""
        th = np.mod(th, 2 * np.pi); i = np.round(th / (np.pi / 2)).astype(int); f = th / (np.pi / 2) - i; L = np.interp(th, np.r_[self.th, 2 * np.pi], np.r_[self.len, self.len[:1]]); w = np.clip(v, 0, L - .0016); d = L - w; uv = np.c_[f * 2 * self.K.half_width(d), self.H - d]; x = np.zeros((len(th), 3)); n = np.zeros((len(th), 3)); i = i % 4
        for k in range(4):
            m = i == k
            if m.any(): x[m], n[m] = self.s.at("g%d" % k, uv[m])
        return x, n, L
    # the turned-up cuff in cross-section, (height above the hat's edge, offset outwards): up the inside against the skin, round the lower edge, up the
    # outside and over. On the inside -.005 stands for "touches the skin", however far away that is there
    PROF = np.array([(.0190, -.0050), (.0120, -.0050), (.0055, -.0049), (.0005, -.0041), (-.0030, -.0022), (-.0044, .0006), (-.0040, .0034), (-.0012, .0053), (.0060, .0060), (.0200, .0063), (.0360, .0067), (.0470, .0076), (.0528, .0081), (.0566, .0068), (.0576, .0042), (.0558, .0017), (.0525, .0004), (.0480, -.0004)])          # two layers folded over: thick, and standing off the crown a little at the top
    def wob(self, th): return .0030 * np.sin(th + .8) + .0018 * noise3(np.c_[np.cos(th) * 2.2, np.sin(th) * 2.2, th * 0], 3)
    def rim(self, th): return self.PROF[:, 0].max() + self.wob(th)          # height of the cuff's upper fold along the hat
    def press(self, th, v):
        """the crown is squeezed in where it comes out of the cuff and puffs up right above it"""
        d = v - self.rim(th); return -.0020 * np.exp(-((d + .001) / .0050) ** 2) + .0015 * np.exp(-((d - .0135) / .0070) ** 2)
    def prof(self):
        """the cross-section finely divided, its arc length, and the arc length at which it turns round the lower edge"""
        P = spline(*self.PROF, n=300); l = arclen(P); return P, l, l[P[:, 0].argmin()]
    def room(self, th, v):
        """distance from the hat to the skin beneath it"""
        if not hasattr(self, "gap"):
            q = np.load(HERE + "/cache/head_posed.npz"); B = kit.BVH(q["co"], q["tris"]); n = 180; self.gv = np.linspace(0, .021, 5); a = np.arange(n) * 2 * np.pi / n; self.gap = []
            for z in self.gv: x, m, _ = self.base(a, np.full(n, z)); f, _, d = B.rays(x, -m, 0, .03); d = np.where(f >= 0, d, B.closest(x)[2]); self.gap.append(self.K.periodic_smooth(np.minimum(d, .012), 24))
            self.gap = np.array(self.gap)
        g = np.stack([np.interp(np.mod(th, 2 * np.pi), np.arange(181) * np.pi / 90, np.r_[r, r[:1]]) for r in self.gap]); i = np.clip(v / self.gv[1], 0, len(self.gv) - 1.001); j = i.astype(int); k = np.arange(len(th)); return g[j, k] * (1 - i + j) + g[j + 1, k] * (i - j)
    def cuff(self, th, c):
        """th round the head, c in metres along the folded cuff's cross-section"""
        P, l, turn = self.prof(); v = np.interp(c, l, P[:, 0]); o = np.interp(c, l, P[:, 1]); v = np.where(v > .02, v + self.wob(th) * ss((v - .02) / .03), v); x, n, L = self.base(th, np.maximum(v, 0)); x2, _, _ = self.base(th, np.full(len(th), .008)); x0, _, _ = self.base(th, np.zeros(len(th))); dn = x0 - x2; dn /= np.linalg.norm(dn, axis=1, keepdims=True)
        o = o * (1 + .16 * noise3(np.c_[np.cos(th) * 3, np.sin(th) * 3, v * 20], 7) * (c > turn)); o = np.where((c < turn) & (o < 0), o / .0050 * (self.room(th, np.maximum(v, 0)) + .0004), o); return x + n * o[:, None] + dn * np.maximum(-v, 0)[:, None], n
    def cuff_len(self): return self.prof()[1][-1]
def knit(th, v, d, res):
    """ribs up the hat, thinning out towards the crown; v-shaped stitches when there is resolution for them"""
    k = ss((d - .030) / .030); a = np.abs(np.cos(th * RIBS / 2 + .30 * noise3(np.c_[th * 9, v * 60, v * 0], 5))); b = np.abs(np.cos(th * RIBS / 4)); h = .0011 * (a ** .75 * k + b ** .75 * (1 - k)) - .0006
    if res < .0009: h = h + .00026 * np.abs(np.sin(np.pi * (v / .0030 + .8 * a))) * a
    return h * ss(d / .006)

def hat(nu=1056, nv=180, nc=90):
    """high-poly hat: dome and cuff"""
    from boots import grid_tris
    H = Hat(); th = np.arange(nu) * 2 * np.pi / nu; f = np.linspace(0, 1, nv); T, F = np.meshgrid(th, f); L = np.interp(T.ravel(), np.r_[H.th, 2 * np.pi], np.r_[H.len, H.len[:1]]); v = .040 + F.ravel() * (L - .0416 - .0); x, n, _ = H.base(T.ravel(), v); d = L - v; res = 2 * np.pi * .1 / nu; dome = x + n * (knit(T.ravel(), v, d, res) + H.press(T.ravel(), v))[:, None]; c = np.linspace(0, H.cuff_len(), nc); T2, C2 = np.meshgrid(th, c); y, m = H.cuff(T2.ravel(), C2.ravel()); g = y.reshape(nc, nu, 3)
    t2 = grid_tris(nc, nu); nn = kit.vertex_normals(y, t2); s = np.sign(((y - y.reshape(nc, nu, 3).mean(1, keepdims=True).repeat(nu, 1).reshape(-1, 3)) * nn).sum()); nn *= s; y = y + nn * knit(T2.ravel() + np.pi / RIBS, C2.ravel(), np.full(len(y), .2), res)[:, None]; t1 = grid_tris(nv, nu); t1 = t1 if (kit.vertex_normals(dome, t1) * n).sum() > 0 else t1[:, ::-1]; return join([(dome, t1), (y, t2 if s > 0 else t2[:, ::-1])])          # faces look outwards

# ---------------------------------------------------------------- boots
LACED = 10          # pairs of eyelets from the shaft to the toe cap
def eyelets(U, n=LACED):
    """grid spots of the lace holes: rows down the front of the shaft, both sides. U = upper grid in local boot space"""
    from boots import mid_x, gap_half; ns, m = U.shape[:2]; mid = U[:, m // 2]; rows = np.nonzero((mid[:, 1] > .075) & (mid[:, 1] < .1890))[0]; l = arclen(mid[rows]); L = l[-1]; out = []; fr = np.arange(m // 4, 3 * m // 4)
    for q in np.linspace(.012, L - .001, n):
        i = rows[np.argmin(np.abs(l - q))]; z = mid[i, 2]; off = gap_half(z) + .0056; x = U[i, :, 0]; xm = float(mid_x(mid[i, 1])); a, b = (int(fr[np.argmin(np.abs(x[fr] - (xm + k * off)))]) for k in (1, -1)); a, b = (a, b) if x[m // 4] > xm else (b, a); out.append((i, a, b))
    return out
def laces(U, N, low=False, count=LACED, keep=99):
    """criss-cross laces, one short tube per crossing, both ends sunk into their eyelets"""
    E = eyelets(U, count); ms = []; P = lambda i, j: (U[i, j], N[i, j]); mid = U[:, U.shape[1] // 2]
    def seg(a, b, lift, seed):
        (x0, n0), (x1, n1) = a, b; t = (np.array([0, .16, .39, .61, .84, 1.]) if low else np.linspace(0, 1, 26))[:, None]; n = n0 * (1 - t) + n1 * t; n /= np.linalg.norm(n, axis=1, keepdims=True); h = np.interp(t[:, 0], [0, .10, .25, .5, .75, .90, 1], [-.0016, .0010, .0015, .0015 + lift, .0015, .0010, -.0016])[:, None]; p = x0 * (1 - t) + x1 * t; k = np.exp(-((t - .5) / .30) ** 2); p = p + n * h; c = (p[len(p) // 2 - 1] + p[len(p) // 2]) / 2; d = mid - c; m = mid[np.argmin((d ** 2).sum(1))]; nm = N[np.argmin((d ** 2).sum(1)), U.shape[1] // 2]; g = (m + nm * (.0014 + lift) - c) @ nm; p = p + k * nm * max(g, 0); r = .0021 * (1 + .06 * np.sin(np.arange(len(p)) * 1.9 + seed)); return tube(p, r, 5 if low else 14, flat=.72, up=n)
    k0 = len(E) - 1; i, a, b = E[k0]; ms.append(seg(P(i, a), P(i, b), .0004, 0))
    for k in range(k0, max(0, k0 - keep), -1): i, a, b = E[k]; j, c, d = E[k - 1]; ms.append(seg(P(i, a), P(j, d), .0004, k)); ms.append(seg(P(i, b), P(j, c), .0026, k + 9))
    c, t = join([q[:2] for q in ms]); o = 0; uv = []
    for q in ms: o = 0 if o + q[2][:, 0].max() > .30 else o; uv.append(q[2] + (o, 0)); o += q[2][:, 0].max() + .004          # all strands share one short strip of texture
    return c, t, np.concatenate(uv)
def rings(U, N, count=LACED):
    ms = []
    for i, a, b in eyelets(U, count):
        for j in (a, b): ms.append(lathe([(0, -.0014), (.0017, -.0012), (.0020, .0004), (.0026, .0012), (.0034, .0009), (.0037, -.0002)], U[i, j], N[i, j], 28, up=(1, .2, .1))[:2])
    return join(ms)

if __name__ == "__main__":
    t0 = time.time(); w = sys.argv[1:]; sv = lambda n, c, t: (np.savez(HERE + "/cache/hi_%s.npz" % n, co=c.astype(np.float32), tris=t), print("%-8s %d tris %.1fs" % (n, len(t), time.time() - t0), flush=True))
    if "trim" in w: J = Surf("jacket"); sv("buttons", *buttons(J)[:2]); sv("strings", *drawstrings(Surf("hood"), Surf("hoodie2"))[:2])
    if "hat" in w: sv("hat", *hat())
    if "boots" in w:
        import boots as Bt
        U, s, ph, n = Bt.upper(700, 520); S, o = Bt.sole(900); B = Bt.under(S[-1]); m = U.shape[1]; SB = np.concatenate([S, B]); L = []; N = Bt.normals(U); N = N if (N * n).sum() > 0 else -N; lc = laces(U, N); rg = rings(U, N)
        fl = ((1, lambda t: t[:, [0, 2, 1]]), (-1, lambda t: t))
        for sd, f in fl: L.append((Bt.to_world(U.reshape(-1, 3), sd), f(Bt.grid_tris(*U.shape[:2])))); L.append((Bt.to_world(SB.reshape(-1, 3), sd), f(Bt.grid_tris(*SB.shape[:2]))))
        sv("boots", *join(L)); sv("laces", *join([(Bt.to_world(lc[0], sd), f(lc[1])) for sd, f in fl])); sv("eyelets", *join([(Bt.to_world(rg[0], sd), f(rg[1])) for sd, f in fl]))
