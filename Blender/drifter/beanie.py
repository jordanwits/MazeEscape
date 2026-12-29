"""Ribbed knit watch cap with a turned-up cuff, pulled down onto the ears, a little slack falling to the back.
Four wedges; every wedge is cut to the real distance from the crown over the skull to the edge, so nothing bunches into horns."""
from tailor import *

KNIT = dict(rho=.45, ku=420, kv=900, ks=60, B=1.6e-4, su=.86)
GW, CUFF, FULL = .150, .056, .118       # wedge width, height of the turned-up cuff, distance from the crown where the wedges reach full width
CROWN = np.array([0, -.030]); MID = np.array([0, -.045])

def posed_head():
    d = np.load(HERE + "/cache/head_hi.npz"); co = d["co"] * joints.SCALE; co[:, 2] += joints.LIFT; return co, d["tris"]

def edge_z(th):
    """height of the hat's lower edge round the head (0 = face, pi = nape), slightly crooked"""
    c = np.cos(th); return joints.LIFT + joints.SCALE * (np.interp(-c, [-1, -.35, .10, .45, 1], [1.6205, 1.5985, 1.5760, 1.5620, 1.5460]) + .0030 * np.sin(th))

def head_field():
    co, t = posed_head(); ey = np.load(HERE + '/cache/eyes_tmp.npz'); ec = ey['co'] * joints.SCALE + (0, 0, joints.LIFT); keep = co[t][:, :, 2].min(1) > 1.60
    return kit.SDF(np.concatenate([co, ec]), np.concatenate([t[keep], ey['tris'] + len(co)]), h=.0036, band=.030, rc=.0065, lo=[-.17, -.24, 1.635], hi=[.17, .13, 2.02])

def periodic_smooth(r, k):
    f = np.fft.rfft(r); f *= np.exp(-.5 * (np.arange(len(f)) / k) ** 2); return np.fft.irfft(f, len(r))

class Shape:
    """the skull as the hat feels it: edge ring, and the taut path from the crown to every point of the ring"""
    def __init__(self, sdf, n=360, gap=.0052):
        self.th = th = np.arange(n) * 2 * np.pi / n; z = edge_z(th); lo = np.full(n, .03); hi = np.full(n, .20); e = np.c_[np.sin(th), -np.cos(th)]
        for _ in range(30): m = (lo + hi) / 2; o = sdf(np.c_[MID + e * m[:, None], z]) > gap; hi = np.where(o, m, hi); lo = np.where(o, lo, m)
        r = np.maximum(periodic_smooth(hi, 7), hi - .0035); r = periodic_smooth(np.minimum(periodic_smooth(r, 12), hi + .0014), 22); self.ring = np.c_[MID + e * r[:, None], z]; self.path = []; self.geo = np.zeros(n)          # knit is elastic: it follows the temples and bridges only a little of the hollow in front of and behind the ears
        for i in range(n):
            s = np.linspace(0, 1, 60); xy = CROWN + (self.ring[i, :2] - CROWN) * s[:, None]; a = np.full(60, 1.60); b = np.full(60, 1.98)
            for _ in range(24): m = (a + b) / 2; o = sdf(np.c_[xy, m]) > gap; b = np.where(o, m, b); a = np.where(o, a, m)
            q = np.c_[s * np.linalg.norm(self.ring[i, :2] - CROWN), np.maximum(b, z[i])]; q[-1, 1] = z[i]; h = [q[0]]
            for p in q[1:]:
                while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= 0: h.pop()
                h.append(p)
            h = np.array(h); l = arclen(h); self.geo[i] = l[-1]; t = np.linspace(0, 1, 80); self.path.append(np.c_[CROWN + (self.ring[i, :2] - CROWN) * (np.interp(t, l / l[-1], h[:, 0]) / q[-1, 0])[:, None], np.interp(t, l / l[-1], h[:, 1])])
        self.path = np.array(self.path); self.slack = .003 + .027 * ((1 - np.cos(th)) / 2) ** 1.5; self.len = periodic_smooth(self.geo + self.slack, 9); self.H = self.len.max()
    def at(self, a, th): return np.interp(np.mod(th, 2 * np.pi), np.r_[self.th, 2 * np.pi], np.r_[a, a[:1]])
    def hull(self, th, f):
        """point at fraction f of the way from the crown to the edge"""
        n = len(self.th); i = np.mod(th, 2 * np.pi) / (2 * np.pi) * n; i0 = np.floor(i).astype(int) % n; w = (i - np.floor(i))[:, None]; j = np.clip(f, 0, 1) * 79; j0 = np.minimum(j.astype(int), 78); v = (j - j0)[:, None]; P = self.path; g = lambda k: P[k, j0] * (1 - v) + P[k, j0 + 1] * v; return g(i0) * (1 - w) + g((i0 + 1) % n) * w

def half_width(d): return np.maximum(GW / 2 * np.sin(np.clip(d / FULL, 0, 1) * np.pi / 2) ** .92, .0012)

def theta(i, q, S):
    d = S.H - q[:, 1]; return (i + np.clip(q[:, 0] / (2 * half_width(d)), -.5, .5)) * np.pi / 2

def gore(i, S):
    u = np.linspace(-GW / 2, GW / 2, 40); e = np.c_[u, S.H - S.at(S.len, (i + u / GW) * np.pi / 2)]; r = np.linspace(e[-1, 1], S.H - .0015, 60); l = np.linspace(S.H - .0015, e[0, 1], 60); R = np.c_[half_width(S.H - r), r]; L = np.c_[-half_width(S.H - l), l]
    return Piece("g%d" % i, [("edge", e), ("right", R), ("tip", line(R[-1], L[0])), ("left", L)], KNIT)

def make(h, S):
    g = Garment(h)
    for i in range(4): g.add(gore(i, S), lambda q, i=i: (lambda th: S.hull(th, (S.H - q[:, 1]) / S.at(S.len, th)))(theta(i, q, S)))         # +u runs to the viewer's right: face -> his left -> nape
    for i in range(4): g.sew("g%d.right" % i, "g%d.left" % ((i + 1) % 4)); g.pucker("g%d.right" % i, .975, .006); g.pucker("g%d.left" % i, .975, .006)
    return g.build()

def edge_ids(g): return np.concatenate([g.eid("g%d" % i, "edge") for i in range(4)])

if __name__ == "__main__":
    t0 = time.time(); sdf = head_field(); S = Shape(sdf); print("  crown to edge front %.0f side %.0f back %.0f mm, ring %.0f mm" % (S.geo[0] * 1e3, S.geo[90] * 1e3, S.geo[180] * 1e3, arclen(S.ring)[-1] * 1e3)); g = make(.0072, S); d = Drape(g); np.savez(HERE + "/cache/b0.npz", co=d.x, tris=d.T)
    kw = dict(thickness=.0045, max_push=.0015, damping=5, max_speed=1.2, self_dist=.0052); e = np.unique(g.wid[edge_ids(g)]); X = d.x[e].copy(); tip = np.unique(g.wid[np.concatenate([g.eid("g%d" % i, "tip") for i in range(4)])]); d.clear(sdf, .0045, 20)
    crumple(g, d, .0016, .060, 5); a = d.x[tip].copy(); pi = np.r_[e, tip]; d.run(30, sdf, pi, np.r_[X, a], np.r_[X, a + (0, .022, -.004)], np.r_[np.full(len(e), 300.), np.full(len(tip), 40.)], gravity=5, friction=.35, **kw); d.run(60, sdf, e, X, X, np.full(len(e), 300.), gravity=9.8, friction=.5, plastic=4, yield_angle=.12, **kw); d.report("beanie", sdf)
    x = g.subdivide(d.x, d.rest, d.B); f = Drape(g, True, x); e = np.unique(g.wid[edge_ids(g)]); X = f.x[e].copy(); crumple(g, f, .0008, .034, 3); kw.update(self_dist=.0034); f.run(24, sdf, e, X, X, np.full(len(e), 300.), gravity=9.8, friction=.5, **kw); f.report("fine", sdf)
    f.save(HERE + "/cache/beanie.npz", H=S.H, length=S.len, th=S.th); co, t = posed_head(); np.savez(HERE + "/cache/head_posed.npz", co=co, tris=t); print("total %.1fs" % (time.time() - t0))
