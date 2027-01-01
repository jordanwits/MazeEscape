"""The trucker cap: tall foam front with the print, four mesh panels over a dark lining, curved brim, sweatband, button, snap strap in the opening at the back.
Writes cache/final/cap_mesh.npz (cut-out holes), cap_body.npz (everything else) and ../textures/trucker/Cap_*.png.   python cap.py [texture size, 4096; 0: shapes only]
The lower edge is a taut ring round his real skull, 2 cm above the brows in front, falling to the nape; every panel's texture is its own flat pattern piece in millimetres."""
from gear import *
from scipy.interpolate import RegularGridInterpolator
A = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
FRONT, BACK, TOP, MID = 1.797, 1.746, 1.8965, np.array([0, -.047])          # height of the edge over the face and at the nape, of the button, and the button's place
ARCH, HALF, GAP = .050, .043, .0024          # height and half width of the opening at the back; distance from the mesh to its dark lining
pol = lambda th: np.stack([np.sin(th), -np.cos(th)], -1)          # th = 0 over the face, + towards his left
def front(th): return np.clip((np.cos(th) - .20) / .80, 0, 1) ** .8

class Crown:
    """surface point for an angle round the head and a fraction of the way from the edge up to the button"""
    def __init__(s, H, n=720, m=240):
        th = s.th = np.linspace(-np.pi, np.pi, n + 1); e = pol(th); z = np.full(n + 1, .5 * (FRONT + BACK)); hull = None
        for _ in range(4):
            r = .25 - H.ray(np.c_[MID + e * .25, z], np.c_[-e, 0 * th]); from scipy.spatial import ConvexHull; p = e * r[:, None]; q = p[ConvexHull(p[:-1]).vertices]; a = np.arctan2(q[:, 0], -q[:, 1]); o = np.argsort(a); a, q = a[o], q[o]; a, q = np.r_[a[-1] - 2 * np.pi, a, a[0] + 2 * np.pi], np.r_[q[-1:], q, q[:1]]; w = np.array([np.interp(th, a, q[:, k]) for k in (0, 1)]).T; r = np.linalg.norm(w, axis=1); k = np.fft.rfft(r[:-1]); r = np.fft.irfft(k * np.exp(-.5 * (np.arange(len(k)) / 7) ** 2), n); r = np.r_[r, r[0]]          # taut: bridges the hollows
            r += .0036 + .0030 * ss((np.abs(th) - .55) / .5); y = MID[1] + r * e[:, 1]; s.r = r; x = r * e[:, 0]; z = BACK + (FRONT - BACK) * ss((.075 - y) / .29) ** .8; z = np.where(np.abs(th) < 1.6, np.minimum(z, FRONT) - 1.1 * x * x * ss((1.5 - np.abs(th)) / .8), z)
        s.z = z; a = np.linspace(0, np.pi / 2, 900); f = front(th)[:, None]; n_ = 2.35 + 1.15 * f + .45 * np.exp(-((np.abs(th) - 1.45) / .55) ** 2)[:, None]; rho, zeta = np.cos(a)[None].clip(0) ** (2 / n_), np.sin(a)[None] ** (2 / n_); ring = e * r[:, None]; lean = .010 * f * zeta          # the front leans back a little, the rest is round
        P = np.stack([MID[0] + rho * ring[:, None, 0], MID[1] + rho * ring[:, None, 1] + lean * rho, z[:, None] + (TOP - z[:, None]) * zeta + .0065 * f * rho ** 2 * (1 - rho) * 6.75], -1); g = np.linspace(0, 1, m); Q = np.zeros((n + 1, m, 3)); s.L = np.zeros(n + 1)
        for i in range(n + 1): l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[i], axis=0), axis=1))]; s.L[i] = l[-1]; Q[i] = np.stack([np.interp(g * l[-1], l, P[i, :, k]) for k in range(3)], -1)
        s.g = g; arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:, 0], axis=0), axis=1))]; s.arc = arc - np.interp(0, th, arc); s.length = arc[-1]; s.seams = [np.interp(v, s.arc, th) for v in (-.203, -.094, .094, .203)]; s.open = np.interp(s.arc[-1] - HALF, s.arc, th)
        # wear: mesh sags between its seams, the foam has a dent and is a little out of true
        t, h = np.meshgrid(th, g, indexing="ij"); b = np.r_[-np.pi, s.seams, np.pi]; sag = np.zeros_like(t)
        for k in (0, 1, 3, 4): x = (t - b[k]) / (b[k + 1] - b[k]); sag += np.where((x > 0) & (x < 1), np.sin(np.pi * np.clip(x, 0, 1)) ** .8, 0)
        N = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1)); N[:, -1] = (0, 0, 1); N = unit(N); N *= np.sign((N * (Q - (0, MID[1], 1.80))).sum(2, keepdims=True)); u = np.sin(np.pi * h) ** .7
        d = -.0022 * sag * u + .0016 * fb(Q, 14, 2, 3) * u * (1 - front(t)) + .0010 * fb(Q, 22, 2, 8) * u; bump = lambda t0, h0, a_, b_: np.exp(-((t - t0) / a_) ** 2 - ((h - h0) / b_) ** 2); d -= .0042 * bump(.50, .60, .20, .13) + .0028 * bump(-.62, .42, .16, .16) + .0035 * bump(-2.0, .45, .35, .14) + .0030 * bump(2.2, .55, .30, .12); d += .0016 * ss((np.abs(t) - .1) / .5) * front(t) * u          # dents from being thrown on the dashboard
        Q = Q + N * d[..., None]; need = .0030 + .0040 * ss((np.abs(t) - .60) / .45); room = H.off(Q[::4, ::4].reshape(-1, 3))[0].reshape(Q[::4, ::4].shape[:2]); lack = np.maximum(need[::4, ::4] - room, 0); lack = cv2.GaussianBlur(cv2.dilate(lack, np.ones((9, 9))), (0, 0), 3); Q = Q + N * cv2.resize(lack, (m, n + 1), interpolation=cv2.INTER_LINEAR)[..., None]; Q[0] = Q[-1] = (Q[0] + Q[-1]) / 2          # 4 mm for the hair under the lining
        s.Q = Q; s.N = N; s.f = RegularGridInterpolator((th, g), s.Q, bounds_error=False, fill_value=None); s.fn = RegularGridInterpolator((th, g), N, bounds_error=False, fill_value=None)
        s.U = np.concatenate([np.zeros((1, m)), np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=2), axis=0)]); s.fu = RegularGridInterpolator((th, g), s.U, bounds_error=False, fill_value=None)
    def at(s, th, h, d=0.): q = np.stack(np.broadcast_arrays(th, h), -1); return s.f(q) + s.fn(q) * d
    def flat(s, th, h, a, b): c = (a + b) / 2; q = np.stack(np.broadcast_arrays(th, h), -1); return np.stack([(s.fu(q) - s.fu(np.stack(np.broadcast_arrays(c, h), -1))) * 1e3, q[..., 1] * s.L[(s.th >= a) & (s.th <= b)].mean() * 1e3], -1)          # its place on the panel's pattern
    def low(s, th): x = np.clip((np.pi - np.abs(th)) / (np.pi - s.open), 0, 1); return ARCH / s.L[0] * (1 - x ** 2.6) ** .62          # where the crown begins: at the edge, over the opening higher
    def ring(s, th, d=0., dz=0.): i = lambda v: np.interp(th, s.th, v); return np.concatenate([MID + pol(th) * (i(s.r) + d)[..., None], (i(s.z) + dz)[..., None]], -1)

# ---------- pattern pieces on the atlas, texels per millimetre at 4096
K = A / 4096 if A else 1.; I_ = lambda x, y, box, d: Isle(A or 4096, (x * K, y * K), box, d * K)
ISLE = dict(front=I_(6, 6, (-99, -4, 99, 186), 8.2), brim=I_(1640, 6, (-114, -8, 114, 146), 9.6), band=I_(6, 3168, (0, 0, 646, 34), 6.3), lining=I_(6, 3392, (0, 0, 200, 100), 4.8), under=I_(976, 3392, (-114, -8, 114, 146), 4.5), edge=I_(2012, 3392, (0, 0, 330, 8), 6.), strap=I_(2012, 3452, (0, 0, 110, 44), 9.0), button=I_(3012, 3452, (-11, -11, 11, 11), 9.0),
    m0=I_(6, 1576, (-65, -4, 61, 210), 7.4), m1=I_(948, 1576, (-58, -4, 56, 189), 7.4), m2=I_(1802, 1576, (-56, -4, 58, 189), 7.4), m3=I_(2656, 1576, (-61, -4, 65, 210), 7.4))

def build(H):
    C = Crown(H); M, B = Part(), Part(); s = C.seams; rows = np.r_[0, .035, .10, .19, .28, .37, .46, .545, .62, .685, .745, .80, .855, .91, .96, 1]; far = lambda q: q - np.array([0, MID[1], 1.80]); a_ = [-np.pi, *s, np.pi]; op = [np.linspace(-np.pi, -C.open, 9), np.linspace(C.open, np.pi, 9)]; ease = lambda a, b, n: np.pi * np.sign(a + b) - (np.pi - abs(C.open)) * np.sign(a + b) * np.sin(np.linspace(*((0, np.pi / 2) if a < 0 else (np.pi / 2, 0)), n))
    cols = [np.r_[ease(-1, -1, 8), np.linspace(-C.open, s[0], 6)[1:]], np.linspace(s[0], s[1], 11), np.linspace(s[1], s[2], 23), np.linspace(s[2], s[3], 11), np.r_[np.linspace(s[3], C.open, 6), ease(1, 1, 8)[1:]]]
    line = {}
    for k, th in enumerate(cols):
        a, b = a_[k], a_[k + 1]; lo = C.low(th); h = lo[None] + (1 - lo[None]) * rows[:, None]; t = np.broadcast_to(th, h.shape); name = "front" if k == 2 else "m%d" % (k - (k > 2)); (B if k == 2 else M).grid(C.at(t, h), ISLE[name].uv(C.flat(t, h, a, b)), 1, far)
        x = np.linspace(a, b, 160); line[name] = dict(low=C.flat(x, C.low(x), a, b), left=C.flat(np.full(80, a), np.linspace(C.low(np.array([a]))[0], 1, 80), a, b), right=C.flat(np.full(80, b), np.linspace(C.low(np.array([b]))[0], 1, 80), a, b))
        if k != 2: f = np.r_[h[::2], h[-1:]]; q = np.unique(np.r_[np.arange(0, len(th), 2), len(th) - 1]); g = C.at(t[:len(f), q], f[:, q], -GAP); B.grid(g, ISLE["lining"].uv(np.stack(np.broadcast_arrays(np.linspace(2, 96, len(q))[None], f[:, q] * 96 + 2), -1)), 2, far)          # the dark cloth behind the holes
    # sweatband: round the edge and up inside; ceiling above it, so nobody looks into a hollow cap from below
    th = np.concatenate([c[:-1] for c in cols] + [[np.pi]]); lo = C.low(th); L = np.interp(th, C.th, C.L); up = np.where(lo > 1e-6, .007, .028); down = C.at(th, lo, -.0008) - (0, 0, .0011); w = C.at(th, lo) - C.at(th, lo, -.0018); G = np.array([C.at(th, lo), down, C.at(th, lo + .0015 / L, -.0018), C.at(th, lo + up / L, -.0021)]); u = np.interp(th, C.th, C.arc + C.length / 2) * 1e3; I = ISLE["band"]
    B.grid(G, I.uv(np.stack(np.broadcast_arrays(u[None], np.array([1., 2.4, 4., 32.])[:, None]), -1)), 3, lambda q: np.c_[(MID[0] - q[:, 0]) * .3, (MID[1] - q[:, 1]) * .3, np.full(len(q), -.05)]); th = np.linspace(-np.pi, np.pi, 33); h = np.maximum(C.low(th), .012)[None] + (1 - C.low(th)[None]) * np.array([.12, .35, .6, .82, .99])[:, None]; t = np.broadcast_to(th, h.shape); B.grid(C.at(t, h, -GAP - .0006), ISLE["lining"].uv(np.stack(np.broadcast_arrays(np.linspace(102, 198, 33)[None], h * 96 + 2), -1)), 4, lambda q: -far(q))
    # brim: from the front edge outwards, an arch across, 8 degrees down
    nb = 27; w = np.linspace(-1, 1, nb); w = np.sign(w) * np.abs(w) ** .92; tb = np.interp(w * .103, C.arc, C.th); root = C.at(tb, 0 * tb + .012, -.0006); ye = root[0, 1] + .001; fi = w * np.pi / 2; xm = np.abs(root[:, 0]).max() + .0022; tip = root[nb // 2, 1] - .0715; out = np.stack([xm * np.sign(fi) * np.abs(np.sin(fi)) ** (2 / 2.35), ye - (ye - tip) * np.cos(fi).clip(0) ** (2 / 2.35)], -1); arch, pitch = 3.1, np.tan(np.radians(8))
    reach = np.linalg.norm(out - root[:, :2], axis=1)
    def surf(q): p = root[:, :2] * (1 - q) + out * q; d = np.linalg.norm(p - root[:, :2], axis=1); return np.c_[p, root[:, 2] - arch * (1 + .10 * q) * (p[:, 0] ** 2 - root[:, 0] ** 2) * ss(reach / .02) - pitch * d - .8 * p[:, 0] ** 2 * ss(q * 1.6) * ss(reach / .035) + .0012 * q * np.sin(p[:, 0] * 38 + 1)]
    qs = np.array([0, .12, .35, .6, .83, .975]); G = np.array([surf(q) for q in qs]); n = unit(np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1))); n *= np.sign(n[..., 2:]); k = lambda p: np.stack([(p[..., 0] * np.sqrt(1 + (3.2 * p[..., 0]) ** 2)) * 1e3, (root[nb // 2, 1] - p[..., 1]) * 1e3 / np.cos(np.radians(8))], -1); TH = .0034; taper = np.minimum(1, .25 + reach / .02)[None, :, None]; flat_ = k(G) * (1, -1) + (0, 72)
    B.grid(G, ISLE["brim"].uv(flat_), 5, lambda q: np.tile((0, 0, 1.), (len(q), 1))); under = G - n * TH * taper; B.grid(under, ISLE["under"].uv(flat_), 5, lambda q: np.tile((0, 0, -1.), (len(q), 1))); o = unit(np.c_[out - root[:, :2], 0 * w]) * .0016; m = (G[-1] + under[-1]) / 2; lip = np.array([G[-1], m + o * .8 + n[-1] * TH * .27 * taper[0], m + o, m + o * .8 - n[-1] * TH * .27 * taper[0], under[-1]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))] * 1e3
    B.grid(lip, ISLE["edge"].uv(np.stack(np.broadcast_arrays(l[None] + 2, np.linspace(7.6, .4, 5)[:, None]), -1)), 5, lambda q: q - (0, ye, m[:, 2].mean())); rim = k(surf(np.float64(1.))) * (1, -1) + (0, 72); line["brim"] = dict(rim=rim, root=flat_[0])
    # button
    t = np.linspace(0, 2 * np.pi, 11); c = C.at(np.zeros(1), np.ones(1))[0]; G = np.array([c + np.stack([r * np.cos(t), r * np.sin(t), 0 * t + z], -1) for r, z in ((.0086, -.0022), (.0082, .0016), (.0056, .0040), (.00001, .0049))]); B.grid(G, ISLE["button"].uv(np.array([np.stack([r * np.cos(t), r * np.sin(t)], -1) for r in (10.4, 8.4, 5.4, 0)])), 6, c - (0, 0, .003))
    # snap strap: two plastic tongues across the opening, the right one over the left
    end = np.pi - C.open; TW = .0170
    for k, (a, b, d) in enumerate(((-end - .14, end * .62, .0008), (-end * .55, end + .14, .0030))):
        t = np.linspace(a, b, 13); f = 1 - .72 * np.exp(-((np.minimum(np.abs(t - a), np.abs(t - b)) / .03)) ** 2) * ((np.abs(t) < end) * 1.); th = np.pi + t; th = (th + np.pi) % (2 * np.pi) - np.pi; dd = d - .0030 * ss((np.abs(t) - end * .92) / .10) - .0034 * np.cos(np.clip(t / end, -1, 1) * np.pi / 2); r = lambda z, dd: C.ring(th, dd, z); zc = .0104; hw = TW / 2 * np.where(f < .9, .82, 1); G = np.array([r(zc + hw, dd), r(zc + hw * .92, dd + .0013), r(zc - hw * .92, dd + .0013), r(zc - hw, dd), r(zc + hw, dd)]); u = (t - a) * .108 * 1e3 + 3; I = ISLE["strap"]; v = 23 * k + np.array([20.5, 19., 2.5, 1., .2])
        B.grid(G, I.uv(np.stack(np.broadcast_arrays(u[None], v[:, None]), -1)), 7 + k, lambda q: q - C.ring(np.arctan2(q[:, 0], -(q[:, 1] - MID[1])), -.0002, zc)); line["strap%d" % k] = (float(u[0]), float(u[-1]))
    for q in (M, B): q.done()
    # how much room is left over the skin
    d = {}; t, h = np.meshgrid(np.linspace(-np.pi, np.pi, 90), np.linspace(.0, .95, 20)); d["shell"] = H.off(C.at(t, h).reshape(-1, 3))[0].reshape(t.shape); x = np.abs(t) > .9; print("  ring %.0f mm, edge front %.3f side %.3f back %.3f; over the skin: front edge %.1f, hair side at least %.1f mm (lining %.1f), top %.1f" % (C.length * 1e3, C.z[360], np.interp(np.pi / 2, C.th, C.z), C.z[0], d["shell"][0][~x[0]].min() * 1e3, d["shell"][x].min() * 1e3, d["shell"][x].min() * 1e3 - 2.4, d["shell"][-1].min() * 1e3)); ear = H.co[(np.abs(H.co[:, 0]) > .089) & (H.co[:, 2] > 1.70)]; ear = ear[ear[:, 2] > ear[:, 2].max() - .004]; th = np.arctan2(ear[:, 0], -(ear[:, 1] - MID[1])); print("  edge above the ears %.1f mm; brim over the glasses: middle %.3f, over the outer lens %.3f" % ((np.interp(th, C.th, C.z) - ear[:, 2]).min() * 1e3, lip[..., 2][:, nb // 2].min(), np.interp(.060, lip[-1, nb // 2:, 0], lip[-1, nb // 2:, 2])))
    return M, B, C, line

if __name__ == "__main__":
    H = Head(); M, B, C, line = build(H); M.save("cap_mesh", "Cap", alpha=1); B.save("cap_body", "Cap", alpha=1)          # one material for the whole cap
    if A: import cap_paint; cap_paint.paint(M, B, C, line, ISLE, A)
