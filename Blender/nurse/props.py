"""Her extras: the stethoscope round the neck and the ID badge clipped to the chest pocket.

    python props.py [--out=folder] [--steps=2000] [--res=1024]     half a minute; needs cache/top.npz, cache/cardigan.npz, cache/final/head_skin.npz

The stethoscope is a heavy rubber rod with two rigid ends (chest piece, headset) that really falls onto the finished clothes and comes to rest there, once in the A-pose and, carried over by the cloth it lies
on, once more in the standing pose. The badge is a flat plate that lies on the pocket like a plate on a cushion: the lowest plane that no thread pokes through.
Writes cache/final/props_stethoscope.npz, props_metal.npz, props_badge.npz and ../textures/nurse/Props_Rubber|Metal|Badge_*.png"""
import os, sys, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import map_coordinates
from scipy.optimize import linprog
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import noise3, ss
from cloth_tex import Garment, pack, fbm, org, mix, lin, unit, MUD, MUD_DRY, DUST, GREASE, FILM
OUT = HERE + "/../textures/nurse"; TUBE_R, TUBE_L, CELL, FORK = .0045, .795, .0068, .030          # 9 mm tube, its length with the soft fork, the length of one link, the length of the fork
# ---------------------------------------------------------------- what everything lies on
class Clothes:
    """top, cardigan and neck as one closed surface, in one pose"""
    def __init__(self, parts, pose):
        c, t, o = [], [], 0
        for G, th in parts[:2]:
            x, n = (G.stand, G.ns) if pose == "stand" else (G.co, G.n); m = len(x); e = np.concatenate([G.t[:, [0, 1]], G.t[:, [1, 2]], G.t[:, [2, 0]]]); k = np.sort(e, 1); _, inv, cnt = np.unique(k[:, 0].astype(np.int64) * m + k[:, 1], return_inverse=True, return_counts=True); r = e[cnt[inv.reshape(-1)] == 1]
            c += [x, x - n * th]; t += [q + o for q in (G.t, G.t[:, [0, 2, 1]] + m, np.c_[r[:, 1], r[:, 0], r[:, 0] + m], np.c_[r[:, 1], r[:, 0] + m, r[:, 1] + m])]; o += 2 * m
        x, q = parts[2]; c.append(x[pose]); t.append(q + o); self.c, self.t = np.concatenate(c), np.concatenate(t).astype(np.int32); self.B = kit.BVH(self.c, self.t); p = self.c[self.t]; self.fn = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    def near(self, p):
        """closest point, direction out of the cloth, signed distance"""
        i, b, d = self.B.closest(p); q = np.einsum("nk,nkj->nj", b, self.c[self.t[i]]); v = p - q; d = np.linalg.norm(v, axis=1); s = np.where((v * self.fn[i]).sum(1) < -.7 * d, -1., 1.); return q, np.where((d > 1e-7)[:, None], v * (s / np.maximum(d, 1e-9))[:, None], self.fn[i]), d * s
    def carry(self, X, ends, other, reach=.05):
        """take every tube link along with the cloth around it, each hard end in one piece"""
        c, d = self.c[::5], other.c[::5]; K = cKDTree(c); Y = X.copy(); hard = np.concatenate(ends); jobs = [np.array([i]) for i in np.setdiff1d(np.arange(len(X)), hard)] + list(ends)
        for i in jobs: o = X[i].mean(0); k = K.query_ball_point(o, reach); a, b = c[k].mean(0), d[k].mean(0); U, _, V = np.linalg.svd((d[k] - b).T @ (c[k] - a)); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V; Y[i] = (X[i] - a) @ R.T + b
        return Y
# ---------------------------------------------------------------- shapes of the two hard ends, local axes: a sideways, b along the tube (down for the headset, up for the chest piece), c away from her
DISC = [(.0000, .0080, 4), (.0176, .0080, 4), (.0180, .0080, 3), (.0192, .0094, 3), (.0210, .0095, 3), (.0223, .0084, 3), (.0223, .0064, 3), (.0215, .0062, 2), (.0212, .0042, 2), (.0150, .0018, 2), (.0100, -.0008, 2), (.0125, -.0042, 2), (.0158, -.0072, 3), (.0165, -.0088, 3), (.0150, -.0097, 3), (.0138, -.0088, 4), (.0000, -.0082, 4)]          # radius, c, material: membrane, rubber ring, steel waist, small bell
STEM = .030          # the tube is pushed over the stem up to here
EAR = PchipInterpolator([0, .030, .060, .100, .135, .158, .174], np.array([[.0050, 0], [.0074, 0], [.0130, 0], [.0245, 0], [.0300, .0010], [.0275, .0032], [.0205, .0060]]))          # b -> a, c of one metal ear tube
def ear(b, s): q = EAR(b); return np.c_[s * q[:, 0] * (1. if s > 0 else .93) + .0016 * (s < 0) * ss((b - .08) / .08), b, q[:, 1] + .002 * (s > 0) * ss((b - .07) / .1)]          # one side has been bent a little
class Rod:
    """tube links first, then the points of the chest piece, then those of the headset"""
    def __init__(self):
        self.n = n = int(round(TUBE_L / CELL)) + 1; self.l = TUBE_L / (n - 1); g = np.arange(12) * np.pi / 6; b = np.linspace(FORK + .006, .174, 13)
        disc = np.concatenate([np.c_[r * np.cos(g), r * np.sin(g), 0 * g + c] for r, c in ((.0212, .0094), (.0152, -.0096))]); self.chest = np.concatenate([np.c_[[0, 0, 0], STEM + self.l * np.arange(3), [0, 0, 0]], disc]); ears = np.concatenate([ear(b, 1), ear(b, -1)]); self.head = np.concatenate([np.c_[[0, 0], FORK + self.l * np.arange(-1, 1), [0, 0]], ears])
        k = n + len(disc); self.ic = np.r_[0:3, n:k]; self.ih = np.r_[n - 2:n, k:k + len(ears)]; m = k + len(ears); self.r = np.full(m, .0004); self.r[:n] = TUBE_R - .0005; tip = np.tile(np.where(b > .165, .0055, .0022), 2); self.r[n - 5:n] = .0048; self.r[k:] = tip; self.m = np.full(m, .080 * self.l); self.m[n:k] = .055 / len(disc); self.m[k:] = .055 / len(ears); self.m[[0, 1, 2, n - 2, n - 1]] *= 4
    def fit(self, X, local, i):
        """rigid placement of an end: rotation, origin"""
        w = self.m[i] / self.m[i].sum(); a, b = w @ local, w @ X[i]; U, _, V = np.linalg.svd(((X[i] - b) * w[:, None]).T @ (local - a)); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V; return R, b - R @ a
    def start(self, path, cl):
        """lay the tube along a hand-drawn line just above the cloth"""
        for _ in range(3): q, v, d = cl.near(path); path = q + v * (TUBE_R + .004); path = CubicSpline(np.arange(len(path)), path)(np.linspace(0, len(path) - 1, 240)); path = np.array([np.convolve(np.pad(path[:, k], 8, "edge"), np.ones(17) / 17, "valid") for k in range(3)]).T
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; print("  drawn line %.3f m, tube %.3f m" % (s[-1], TUBE_L)); T = np.stack([np.interp(np.linspace(0, 1, self.n) * s[-1], s, path[:, k]) for k in range(3)], 1); X = np.zeros((len(self.r), 3)); X[:self.n] = T
        for loc, i, b, o in ((self.chest, self.ic, unit(T[4] - T[0]), T[0]), (self.head, self.ih, unit(T[-1] - T[-5]), T[-1])): c = cl.near(o[None])[1][0]; c = unit(c - (c @ b) * b); a = np.cross(b, c); R = np.stack([a, b, c], 1); X[i] = (loc - (loc[0] if i is self.ic else loc[1])) @ R.T + o + c * .006
        return X
    def settle(self, X, cl, steps, dt=1 / 480., it=10, EI=4e-4, mu=.55, drag=5.):
        """gravity, stretch, bending, two rigid ends, rubbing on the cloth"""
        n, l, w = self.n, self.l, 1 / self.m; X = X.copy(); V = np.zeros_like(X); S = [np.arange(k, n - 1, 2) for k in (0, 1)]; Bn = [np.arange(1 + k, n - 1, 3) for k in range(3)]; al = l ** 3 / EI / dt ** 2; ends = ((self.chest, self.ic), (self.head, self.ih))
        for s in range(steps):
            V[:, 2] -= 9.81 * dt; V *= 1 - drag * dt; X0 = X.copy(); X = X + V * dt; q, v, _ = cl.near(X); push = np.zeros(len(X)); lam = np.zeros((n, 3))
            for _ in range(it):
                for i in S: e = X[i + 1] - X[i]; d = np.linalg.norm(e, axis=1); c = ((d - l) / np.maximum(d, 1e-9) / (w[i] + w[i + 1]))[:, None] * e; X[i] += w[i, None] * c; X[i + 1] -= w[i + 1, None] * c
                for i in Bn: c = X[i - 1] - 2 * X[i] + X[i + 1]; g = (-c - al * lam[i]) / (w[i - 1] + 4 * w[i] + w[i + 1] + al)[:, None]; lam[i] += g; X[i - 1] += w[i - 1, None] * g; X[i] -= 2 * w[i, None] * g; X[i + 1] += w[i + 1, None] * g
                for loc, i in ends: R, o = self.fit(X, loc, i); X[i] = loc @ R.T + o
                c = np.maximum(self.r - ((X - q) * v).sum(1), 0); X += c[:, None] * v; push += c; D = X - X0; D -= (D * v).sum(1)[:, None] * v; k = np.linalg.norm(D, axis=1); X -= D * np.where(push > 0, np.minimum(1, mu * push / np.maximum(k, 1e-12)), 0)[:, None]
            V = (X - X0) / dt; sp = np.linalg.norm(V, axis=1, keepdims=True); V *= np.minimum(1, 1.2 / np.maximum(sp, 1e-9))
        for loc, i in ends: R, o = self.fit(X, loc, i); X[i] = loc @ R.T + o
        d = cl.near(X)[2] - self.r; print("  at rest: speed %.4f m/s, deepest %.2f mm, stretch %.3f, %d of %d tube links touch the cloth" % (sp.max(), 1e3 * d.min(), np.linalg.norm(np.diff(X[:n], axis=0), axis=1).sum() / TUBE_L, (d[:n] < .0008).sum(), n)); return X
# ---------------------------------------------------------------- the badge: frames on the pocket
BADGE = dict(w=.054, h=.086, t=.0028, q=(.0415, .410), drop=.020, tilt=3.5, clip=-4.); CORNER = .0042
def plate(cl, o, down, n, x0, x1, y0, y1, k=15, hold=0):
    """the lowest plane above everything between x0..x1, y0..y1 (y down), hold: pulled in at the top by its strap. Origin and axes sideways, down, out"""
    a = np.cross(n, down); g = np.stack(np.meshgrid(np.linspace(x0, x1, k), np.linspace(y0, y1, k)), -1).reshape(-1, 2); p = o + g[:, :1] * a + g[:, 1:] * down + n * .08; s = cl.B.rays(p, np.broadcast_to(-n, p.shape).copy())[2]; h = .08 - s; ok = np.isfinite(h) & (np.abs(h) < .05); g, h = g[ok], h[ok]
    A = np.c_[np.ones(len(g)), g]; r = linprog((A * (1 + 3 * hold * (g[:, 1:] < y0 + .02))).sum(0), -A, -h, bounds=[(None, None)] * 3).x; d = unit(down + r[2] * n); a = unit(a + r[1] * n - ((a + r[1] * n) @ d) * d); m = np.cross(d, a); m = m if m @ n > 0 else -m; gap = A @ r - h; return o + r[0] * n, a, d, m, gap
def turn(v, n, deg): t = np.radians(deg); return v * np.cos(t) + np.cross(n, v) * np.sin(t)
def on_pocket(G, cl, pose):
    x, N = (G.stand, G.ns) if pose == "stand" else (G.co, G.n); f = G.pid == G.names.index("front"); d = np.linalg.norm(G.uv[f] - BADGE["q"], axis=1); i = np.argsort(d)[:1]; o = x[G.wid[f][i[0]]]; n = unit(N[G.wid[f][d < .03]].mean(0)); down = unit(np.array([0, 0, -1.]) - n * -n[2]); w, h, y = BADGE["w"] / 2, BADGE["h"], BADGE["drop"]; b = plate(cl, o, turn(down, n, BADGE["tilt"]), n, -w, w, y, y + h, hold=1); c = plate(cl, o, turn(down, n, BADGE["clip"]), n, -.0055, .0055, -.012, .013)
    print("  badge %s: resting on %d spots, largest gap %.1f mm, tilted %.0f degrees back, inner edge x %.3f, outer x %.3f, z %.3f to %.3f" % (pose, (b[4] < .0006).sum(), 1e3 * b[4].max(), np.degrees(np.arcsin(-b[2] @ (0, 1, 0))), (b[0] - w * b[1])[0], (b[0] + w * b[1])[0], (b[0] + y * b[2])[2], (b[0] + (y + h) * b[2])[2])); return b[:4], c[:4]
# ---------------------------------------------------------------- building
class Shapes:
    """patches of quads. every patch: points, metric map coordinates, material, a second pair of coordinates for the painters, smoothing group"""
    def __init__(self): self.x, self.uv, self.t, self.mat, self.loc, self.g, self.isl = [], [], [], [], [], [], []; self.k = self.grp = 0
    def new(self): self.grp += 1
    def add(self, P, uv, t, mat, loc=None, isl=None): n = len(P); self.x.append(P); self.uv.append(np.asarray(uv, float)); self.t.append(np.asarray(t) + self.k); self.mat.append(np.full(n, float(mat)) if np.isscalar(mat) else mat); self.loc.append(np.zeros((n, 2)) if loc is None else np.asarray(loc, float)); self.g.append(np.full(n, self.grp)); self.isl.append(np.full(n, len(self.x) if isl is None else isl)); self.k += n
    def grid(self, P, uv, mat, loc=None, isl=None, flip=False):
        r, c = P.shape[:2]; i = np.arange(r * c).reshape(r, c); a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); self.add(P.reshape(-1, 3), uv.reshape(-1, 2), np.concatenate([np.c_[a, b, d], np.c_[a, d, e]])[:, ::-1 if flip else 1], mat if np.isscalar(mat) else np.repeat(mat, c), None if loc is None else loc.reshape(-1, 2), isl)
    def tube(self, C, r, u, v, sides, mat, cut=None):
        """a pipe along C with u, v, C right-handed; r one radius or two (along u, along v) per ring; cut: length of the strips it is laid out in on the map"""
        m = len(C); r = np.broadcast_to(np.asarray(r, float).reshape(-1, 1) if np.ndim(r) < 2 else r, (m, 2)); g = np.linspace(0, 2 * np.pi, sides + 1); P = C[:, None] + (np.cos(g)[None] * r[:, :1])[..., None] * u[:, None] + (np.sin(g)[None] * r[:, 1:])[..., None] * v[:, None]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; ring = np.maximum(r.mean(1), .0012) * 2 * np.pi; ring = np.full(m, ring.max()); k = 1 if cut is None else int(np.ceil(s[-1] / cut)); e = np.linspace(0, m - 1, k + 1).round().astype(int)
        for a, b in zip(e[:-1], e[1:]): j = slice(a, b + 1); self.grid(P[j], np.stack([np.broadcast_to(s[j, None], P[j].shape[:2]), g[None] / (2 * np.pi) * ring[j, None]], -1), mat, np.stack([np.broadcast_to(s[j, None], P[j].shape[:2]), np.broadcast_to(g[None], P[j].shape[:2])], -1))
    def lathe(self, prof, o, ax, u, sides, mats):
        """turned part: discs where the profile runs flat, strips where it runs along the axis"""
        v = np.cross(ax, u); g = np.linspace(0, 2 * np.pi, sides + 1); d = np.cos(g)[:, None] * u + np.sin(g)[:, None] * v; prof = np.asarray(prof, float); P = o + prof[:, None, :1] * d[None] + prof[:, None, 1:2] * ax; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof[:, :2], axis=0), axis=1))]; top = int(prof[:, 0].argmax()); flip = prof[0, 1] >= prof[-1, 1]
        for a, b, f in ((0, top, 1), (top, len(prof) - 1, -1)):          # seen from either side, unrolled so the middle keeps its size
            if b <= a: continue
            j = np.arange(a, b + 1); q = s[j] - s[0] if f > 0 else s[-1] - s[j]; self.grid(P[j], np.stack([q[:, None] * np.cos(g) * f, q[:, None] * np.sin(g)], -1), mats if np.isscalar(mats) else np.asarray(mats, float)[j], np.stack([np.broadcast_to(prof[j, :1], (len(j), sides + 1)), np.broadcast_to(g, (len(j), sides + 1))], -1), flip=flip)
    def strip(self, C, side, up, w, t, mat):
        """a flat band along C: four long faces and two ends"""
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; w = np.broadcast_to(w, len(C))[:, None] / 2; T = unit(np.gradient(C, axis=0)); flip = (np.cross(side[0], T[0]) @ up[0]) > 0; c = [C - side * w - up * t / 2, C + side * w - up * t / 2, C + side * w + up * t / 2, C - side * w + up * t / 2]
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)): self.new(); d = np.linalg.norm(c[b] - c[a], axis=1); self.grid(np.stack([c[a], c[b]], 1), np.stack([np.c_[s, s], np.c_[0 * d, d]], -1), mat, np.stack([np.c_[s, s], np.c_[-w, w]], -1), flip=flip)
        for i in (0, -1): self.new(); q = np.array([k[i] for k in c]); self.add(q, [(0, 0), (2 * w[i, 0], 0), (2 * w[i, 0], t), (0, t)], np.array([(0, 1, 2), (0, 2, 3)])[:, ::1 if (np.cross(side[i], up[i]) @ T[i] > 0) == (i == -1) else -1], mat)
    def done(self):
        for k in ("x", "uv", "t", "mat", "loc", "g", "isl"): setattr(self, k, np.concatenate(getattr(self, k)))
        self.t = self.t.astype(np.int32); q = self.x[self.t]; f = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-12; self.keep = f; return self
def frames(C, u0):
    """a frame carried along a line without twist"""
    T = unit(np.gradient(C, axis=0)); u = [unit(u0 - (u0 @ T[0]) * T[0])]
    for t in T[1:]: u.append(unit(u[-1] - (u[-1] @ t) * t))
    u = np.array(u); return u, np.cross(T, u), T
def build(rod, X, badge, clip):
    """all meshes for one pose; the order of the points never depends on the pose"""
    n = rod.n; Rc, oc = rod.fit(X, rod.chest, rod.ic); Rh, oh = rod.fit(X, rod.head, rod.ih); W = lambda p, R=Rh, o=oh: np.asarray(p, float) @ R.T + o; rub, met, bad = Shapes(), Shapes(), Shapes(); line = CubicSpline(np.arange(n) * rod.l, X[:n]); C = line(np.linspace(0, TUBE_L - FORK - .004, 90)); u, v, T = frames(C, Rc[:, 0])
    r = np.full(len(C), TUBE_R); r[0] = .0046; rub.new(); rub.tube(C, r, u, v, 10, 0, .19); rub.new(); rub.lathe([(.0034, 0), (.0046, 0)], C[0], -T[0], u[0], 10, 0)
    # moulded Y, two rubber legs, ear tips; the rubber bends with the line of the tube, the metal is straight
    def soft(p): p = np.asarray(p, float); s = TUBE_L - FORK + p[:, 1]; k = np.minimum(s, TUBE_L); T = unit(line(k, 1)); a = unit(Rh[:, 0] - (T @ Rh[:, 0])[:, None] * T); return line(k) + (s - k)[:, None] * Rh[:, 1] + p[:, :1] * a + p[:, 2:] * np.cross(a, T)
    b = np.array([-.022, -.0215, -.014, -.004, .004, .010, .0135, .0150]); w = np.array([[.0045, .0045], [.0052, .0052], [.0054, .0052], [.0070, .0054], [.0094, .0052], [.0112, .0050], [.0106, .0044], [.0010, .0008]]); one = np.ones(len(b))[:, None]; rub.new(); rub.tube(soft(np.c_[0 * b, b, 0 * b]), w, one * Rh[:, 0], one * -Rh[:, 2], 12, 0)
    for s in (1, -1):
        b = np.array([.006, .014, .022, .030, .0335, .0342, .0344]); c = soft(ear(b, s)); fu, fv, ft = frames(c, Rh[:, 2]); rub.new(); rub.tube(c, [.0042, .0042, .0039, .0038, .0039, .0034, .0024], fu, fv, 8, 0)
        b = np.r_[np.linspace(.031, .125, 13), np.linspace(.133, .170, 8)]; c = W(ear(b, s)); fu, fv, ft = frames(c, Rh[:, 2]); met.new(); met.tube(c, .00235, fu, fv, 8, 2); e, ax = c[-1], ft[-1]; rub.new(); rub.lathe([(.0024, -.0035), (.0034, -.0034), (.0043, .0000), (.0058, .0030), (.0060, .0062), (.0050, .0095), (.0030, .0118), (.0014, .0124), (.0010, .0110)], e, ax, fu[-1], 10, 1)
    q = np.array([[-.0112, .056], [-.0100, .047], [-.0066, .0400], [-.0022, .0374], [.0022, .0374], [.0066, .0400], [.0100, .047], [.0112, .056]]); c = W(np.c_[q, 0 * q[:, 0]]); tg = unit(np.gradient(c, axis=0)); side = np.broadcast_to(Rh[:, 2], c.shape); met.strip(c, side, np.cross(tg, side), .0052, .0008, 2)
    # chest piece and its stem
    met.new(); D = np.array(DISC); W2 = lambda p: W(p, Rc, oc); met.lathe(D[:, :2], oc, Rc[:, 2], Rc[:, 0], 26, D[:, 2]); b = np.array([.0075, .0190, .0195, .0232, .0238, .0330]); c = W2(np.c_[0 * b, b, 0 * b + .0004]); one = np.ones(len(b))[:, None]; met.new(); met.tube(c, [.0038, .0036, .0047, .0047, .0034, .0033], one * Rc[:, 0], one * -Rc[:, 2], 10, 2)
    # clip: two jaws, a pin and the bent lever, seen from the side as a line of y (down) and height above the cloth
    o, a, d, m = clip; Q = lambda p: o + np.asarray(p)[:, :1] * a + np.asarray(p)[:, 1:2] * d + np.asarray(p)[:, 2:] * m
    for y, w in (([(-.0125, .0082), (-.0085, .0064), (-.0035, .0046), (.0030, .0040), (.0095, .0031), (.0118, .0020), (.0126, .0004)], (.0088, .0098, .0100, .0100, .0092, .0086, .0084)), ([(-.0120, .0016), (-.0060, .0012), (.0010, .0007)], (.0088, .0098, .0098))): y = np.array(y); c = Q(np.c_[0 * y[:, 0], y]); tg = unit(np.gradient(c, axis=0)); met.strip(c, np.broadcast_to(a, c.shape), np.cross(a, tg) * np.sign(np.cross(a, tg)[0] @ m), np.array(w), .0007, 5)
    c = Q(np.array([[-.0062, -.0015, .0026], [-.0060, -.0015, .0026], [.0060, -.0015, .0026], [.0062, -.0015, .0026]])); one = np.ones(4)[:, None]; met.new(); met.tube(c, [.0004, .0016, .0016, .0004], one * d, one * -m, 7, 5)
    # badge: rounded plate with a raised frame round the window
    B0, a, d, m = badge; w, h, y0, t = BADGE["w"], BADGE["h"], BADGE["drop"], BADGE["t"]; g = np.linspace(0, np.pi / 2, 5); arc = np.concatenate([np.c_[sx * (w / 2 - CORNER) + CORNER * np.cos(g + p), sy * (h / 2 - CORNER) + CORNER * np.sin(g + p)] for sx, sy, p in ((1, 1, 0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 1.5 * np.pi))]); nr = np.concatenate([np.c_[np.cos(g + p), np.sin(g + p)] for p in np.arange(4) * np.pi / 2]); close = lambda q: np.r_[q, q[:1]]; arc, nr = close(arc), close(nr); wi, top, hh = w / 2 - .0030, .0125, h / 2 - .0030
    P3 = lambda q, z: B0 + q[:, :1] * a - (q[:, 1:2] - h / 2 - y0) * d + np.reshape(z, (-1, 1)) * m
    win = np.stack([np.clip(arc[:, 0] - nr[:, 0] * .0030, -wi, wi), np.where(arc[:, 1] > 0, arc[:, 1] - top - .0002 * nr[:, 1], arc[:, 1] - nr[:, 1] * .0030)], 1); rings = [(arc, 0., .0028), (arc, t - .0006, .0005), (arc - nr * .0006, t, 0), (win, t, 0), (win - nr * .0005, t - .0007, 0)]; f = lambda q, e: q + nr * e
    grp = [(0, 1), (1, 2), (2, 3), (3, 4)]
    for i, j in grp: bad.new(); bad.grid(np.stack([P3(rings[k][0], rings[k][1]) for k in (i, j)]), np.stack([f(rings[k][0], rings[k][2]) for k in (i, j)]), 6, np.stack([rings[k][0] for k in (i, j)]), isl=1)
    q = win - nr * .0005; e = np.r_[q[:-1], q[:-1].mean(0)[None]]; j = np.arange(len(q) - 1); bad.new(); bad.add(P3(e, t - .0007), e, np.c_[j, np.roll(j, -1), 0 * j + len(j)], 7, e, isl=1); e = np.r_[arc[:-1], [[0, 0]]]; bad.new(); bad.add(P3(e, 0.), e * (-1, 1), np.c_[np.roll(j, -1), j, 0 * j + len(j)], 9, e)
    # the soft strap from the clip through the slot, with its press stud
    p = np.r_[Q([[0, -.0015, .0050], [0, .0040, .0056], [0, .0120, .0050]]), P3(np.array([[0, h / 2 + .0015], [0, h / 2 - .0030], [0, h / 2 - .0058]]), [.0046, .0044, .0026])]; tg = unit(np.gradient(p, axis=0)); side = np.repeat(a[None], len(p), 0); bad.strip(p, side, np.cross(side, tg) * np.sign(np.cross(side, tg)[1] @ m), .0076, .0009, 8); q = Q([[0, .0085, .0056]])[0]; met.new(); met.lathe([(0, .0011), (.0018, .0009), (.0030, .0002), (.0032, -.0005)], q, m, a, 9, 5)
    return [s.done() for s in (rub, met, bad)]
def normals(s, x):
    k = np.c_[np.round(s.x * 2e5).astype(np.int64), s.g]; _, i, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1); t = inv[s.t]; return kit.vertex_normals(x[i], t.astype(np.int32))[inv]
# ---------------------------------------------------------------- painting
def scratches(R, n, lo, hi, seed, wide=1, dirn=None):
    """thin hairlines of every length, most of them faint"""
    g = np.random.default_rng(seed); im = np.zeros((R, R), np.float32)
    for _ in range(n):
        p = g.uniform(0, R, 2); a = g.uniform(0, 2 * np.pi) if dirn is None else dirn + g.normal(0, .25); l = lo * (hi / lo) ** g.random() ** 2; b = g.normal(0, .25); s = np.linspace(0, 1, 9)[:, None]; q = p + l * s * [np.cos(a), np.sin(a)] + l * b * (s * (1 - s)) * [-np.sin(a), np.cos(a)]; cv2.polylines(im, [np.round(q * 16).astype(np.int32).reshape(-1, 1, 2)], False, float(g.uniform(.15, 1) ** 1.5), wide, cv2.LINE_AA, 4)
    return im
def card():
    """what is printed on the card, 24 pixels per millimetre"""
    k = 24; W, H = int(48 * k), int(71 * k); g = np.random.default_rng(3); im = Image.new("RGB", (W, H), (222, 218, 204)); d = ImageDraw.Draw(im); mm = lambda *q: [int(v * k) for v in q]
    ph = Image.new("RGB", (24 * k, 29 * k), (150, 160, 164)); e = ImageDraw.Draw(ph); e.ellipse(mm(1.5, 21, 22.5, 48), fill=(70, 92, 94)); e.ellipse(mm(7.0, 4.0, 17.0, 15.5), fill=(58, 44, 38)); e.rectangle(mm(9.9, 14, 14.1, 22.5), fill=(158, 124, 104)); e.ellipse(mm(8.2, 6.4, 15.8, 18.2), fill=(172, 138, 118)); e.ellipse(mm(7.8, 4.4, 16.2, 8.6), fill=(56, 42, 36)); ph = ph.filter(ImageFilter.GaussianBlur(1.15 * k)); im.paste(ph, mm(3.5, 4)); d.rectangle(mm(3.5, 4, 27.5, 33), outline=(170, 168, 160), width=k // 4)
    def words(x, y, w, h, col):
        while w > 1: l = min(w, g.uniform(1.6, 5.5)); [d.rectangle(mm(x + q, y + h * (.0 if g.random() < .25 else .22), x + q + .42, y + h), fill=tuple(int(c + g.uniform(-14, 40)) for c in col)) for q in np.arange(0, l, .72)]; x += l + 1.1; w -= l + 1.1
    for y, w, h in ((6, 15, 1.7), (10, 12, 1.3), (13.2, 14.5, 1.3), (16.4, 9, 1.3), (22, 14, 1.3), (25.2, 11, 1.3)): words(30.2, y, w, h, (92, 94, 98))
    d.rectangle(mm(0, 36.5, 48, 47.5), fill=(36, 58, 78)); ft = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", int(6.3 * k)); s = "NIGHT STAFF"; b = d.textbbox((0, 0), s, font=ft); d.text(((W - b[2] + b[0]) / 2 - b[0], 42 * k - (b[3] + b[1]) / 2), s, font=ft, fill=(232, 230, 220))
    for y, w in ((50.2, 34), (53.2, 27)): words(6, y, w, 1.2, (104, 104, 106))
    x = 6.
    while x < 42: w = g.choice([.26, .26, .52, .78]); d.rectangle(mm(x, 57, x + w, 65.5), fill=(40, 40, 42)); x += w + g.choice([.26, .39, .65])
    words(11, 66.6, 26, 1.1, (90, 90, 92)); return np.asarray(im.filter(ImageFilter.GaussianBlur(.10 * k)), np.float32) / 255
def paint(name, s, ao, R, out):
    """colour, roughness, metal and relief for one atlas"""
    ids = np.unique(s.isl); lo = np.array([s.uv[s.isl == i].min(0) for i in ids]); box = [tuple(s.uv[s.isl == i].max(0) - l) for i, l in zip(ids, lo)]; sc, o = pack(box, 6 / R); mm = 1 / sc / R; uv = np.zeros_like(s.uv)
    for i, l, b, (x, y, t) in zip(ids, lo, box, o): m = s.isl == i; q = (s.uv[m] - l) * sc; uv[m] = (np.c_[b[1] * sc - q[:, 1], q[:, 0]] if t else q) + (x, y)
    at = np.concatenate([s.x, s.n, ao[:, None], s.mat[:, None], s.loc], 1).astype(np.float32); T = s.t[s.keep]; img, tid = kit.raster(uv[T], at[T], R, R); cov = tid >= 0; yy, xx = np.nonzero(cov); a = img[yy, xx].astype(float); P, N, o_, mat, loc = a[:, :3], unit(a[:, 3:6]), np.clip(a[:, 6], 0, 1), np.round(a[:, 7]), a[:, 8:]; n = len(P); f1, f2, f3 = fbm(P * 24, 4, 3), fbm(P * 90, 3, 5), fbm(P * 420, 2, 7); sr = scratches(R, {"Rubber": 260, "Metal": 700, "Badge": 420}[name], 8, {"Rubber": 60, "Metal": 90, "Badge": 260}[name], 11)[yy, xx]; c = np.zeros((n, 3)); r = np.full(n, .6); me = np.zeros(n); h = np.zeros(n); up = ss((N[:, 2] + .1) / .8); pat = org(P, 17., 71); dirt = np.clip(.75 * ss((.75 - o_) / .5) + .45 * ss((f1 + .5 * f2) / .5) + .60 * ss((pat + .02) / .34), 0, 1)
    k = mat == 0; c[k] = mix(lin(88, 91, 93), lin(112, 114, 114), .5 + .8 * f1[k]); r[k] = .50 + .10 * f2[k]; sh = np.where(k, ss((org(P, 9., 41) - .05) / .3), 0); c = np.where(k[:, None], mix(c, lin(72, 71, 68), .45 * sh), c); r = r - .10 * sh          # sticky old rubber: greasy where it lies in the hand and on the neck
    k = mat == 1; c[k] = lin(52, 52, 53); r[k] = .62
    k = mat == 2; c[k] = lin(152, 149, 141); me[k] = 1; r[k] = .30 + .10 * f1[k] + .12 * ss(f2[k] / .4)
    k = mat == 5; c[k] = lin(116, 113, 106); me[k] = 1; r[k] = .36 + .12 * f2[k]; ru = k * ss((org(P, 60., 47) + .05) / .55); c = mix(c, lin(92, 70, 50), .50 * ru); me = me * (1 - .6 * ru); r = r + .25 * ru
    k = mat == 3; c[k] = lin(60, 61, 63); r[k] = .55
    k = mat == 4; c[k] = lin(150, 144, 126) * (1 + .10 * f1[k])[:, None]; r[k] = .42; k = k & (loc[:, 0] < .0176); c = np.where(k[:, None], c * (1 - .28 * np.exp(-((loc[:, 0] - .0168) / .0012) ** 2))[:, None], c)
    k = (mat == 6) | (mat == 9); c[k] = lin(188, 183, 168); r[k] = .40 + .06 * f2[k]
    if name == "Badge":
        w_, h_ = BADGE["w"], BADGE["h"]; x, y = loc.T; k = mat == 7; cd = card(); u = (x + .024) / .048; v = (h_ / 2 - .0125 - y) / .071; cd = cv2.GaussianBlur(cd, (0, 0), .35 * mm * 24e3); smp = np.stack([map_coordinates(cd[..., i], (v * cd.shape[0], u * cd.shape[1]), order=1, mode="nearest") for i in range(3)], 1); q = np.where(smp <= .04045, smp / 12.92, ((smp + .055) / 1.055) ** 2.4); fade = np.clip(.10 + .12 * f1 + .10 * ss((v - .5) / .5), 0, .5); q = mix(q * np.array([.90, .87, .78]), lin(182, 174, 152), fade); damp = ss((org(np.c_[x, y, 0 * x], 34., 53) - .12) / .12); q = q * (1 - .22 * damp * (y < -.005))[:, None]; c = np.where(k[:, None], q, c); r = np.where(k, .26 + .10 * ss(f1 + .3), r)
        sl = np.maximum(np.abs(x) - .0070, 0) ** 2 + np.maximum(np.abs(y - h_ / 2 + .0060), 0) ** 2; slot = (mat == 6) * ss((.0019 - np.sqrt(sl)) / .0003); c = c * (1 - .93 * slot)[:, None]; r = r + .4 * slot; h -= .0008 * slot; edge = (mat == 6) * np.exp(-np.minimum(np.minimum(np.abs(np.abs(x) - .0242), np.where(y < 0, np.abs(y + h_ / 2 - .0030), 1)), np.abs(y - h_ / 2 + .0125)) / .0009); dirt = np.maximum(dirt, .9 * edge * ss(.7 + f2)); smear = ss((org(np.c_[x * 1.6, y, 0 * x], 42., 61) + .10) / .40); dirt = np.maximum(dirt, .95 * smear * ss(.80 + f2)); k = mat == 8; c[k] = lin(170, 168, 158); r[k] = .30
    bad = name == "Badge"; g = np.clip(.42 * dirt * (.55 + .6 * ss((f2 + .2) / .5)), 0, 1); c = mix(c, mix(np.tile(GREASE, (n, 1)), MUD, .5 + f1), np.where(mat == 4, .50, .66 if not bad else .62) * g); r = r + (.80 - r) * .7 * g; me = me * (1 - .75 * g); dst = .45 * np.clip(.10 + .42 * up * ss((f1 + .6 * f2 + .25) / .7), 0, 1); c = mix(c, DUST, dst * np.where(me > .5, .45, .6)); r = r + (.85 - r) * .6 * dst; me = me * (1 - .4 * dst)
    c = np.where((mat < 2)[:, None], mix(c, c * 1.5 + .02, .35 * sr), np.where((me > .4)[:, None], mix(c, lin(214, 212, 206), .35 * sr), mix(c, np.where((sr * (f1 + .5) > .28)[:, None], MUD, c * 1.25 + .03), .65 * sr))); r = r + .22 * sr; h = h - .00004 * sr + .000012 * f3; c = c * (1 - .55 + .55 * np.clip(1.15 * o_, 0, 1))[:, None]
    fill = lambda v, z: (lambda q: (q.__setitem__((yy, xx), v), q)[1])(np.full((R, R) + np.shape(v)[1:], z, np.float32)); hi = fill(h, 0); gy, gx = np.gradient(hi, mm); same = cv2.erode(cov.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; ts = unit(np.dstack([np.where(same, -gx, 0), np.where(same, gy, 0), np.ones((R, R))])); _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); j = np.zeros(l.max() + 1, np.int64); j[l[yy, xx]] = np.arange(n); j = j[l[~cov]]
    def save(q, kind): q = np.clip(q * 255 + .5, 0, 255).astype(np.uint8); q[~cov] = q[yy[j], xx[j]]; cv2.imwrite("%s/Props_%s_%s.png" % (out, name, kind), q[..., [2, 1, 0] + [3] * (q.shape[2] == 4)], [cv2.IMWRITE_PNG_COMPRESSION, 4])
    c = np.clip(c, .002, .85); save(fill(np.where(c <= .0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - .055), 0), "BaseColor"); save(ts * .5 + .5, "Normal"); save(np.dstack([fill(np.clip(me, 0, 1), 0), fill(np.clip(.2 + .8 * o_, 0, 1), 1), np.zeros((R, R)), fill(1 - np.clip(r, .12, .97), 0)]), "MOS"); print("  Props_%s: %.2f mm per texel, %.0f%% of the map used" % (name, 1e3 * mm, 100 * cov.mean())); return uv
# ---------------------------------------------------------------- the work
PATH = np.array([(-.040, -.21, 1.272), (-.046, -.20, 1.34), (-.060, -.17, 1.42), (-.080, -.12, 1.49), (-.094, -.07, 1.55), (-.090, -.005, 1.60), (-.055, .055, 1.605), (0, .075, 1.600), (.055, .055, 1.605), (.092, -.005, 1.60), (.108, -.07, 1.55), (.118, -.12, 1.49), (.123, -.17, 1.43), (.123, -.18, 1.40)])          # where the tube is laid down: up from the chest piece, round behind the neck, down on her left
if __name__ == "__main__":
    t0 = time.time(); kw = dict(a[2:].split("=", 1) for a in sys.argv[1:]); fin = kw.get("out", HERE + "/cache/final"); tex = kw.get("out", OUT); steps = int(kw.get("steps", 2000)); os.makedirs(fin, exist_ok=True)
    top, cardi = (Garment(HERE + "/cache/%s.npz" % k) for k in ("top", "cardigan")); q = np.load(HERE + "/cache/final/head_skin.npz"); x = q["co"]; f = q["tris"]; f = f[(x[f][:, :, 2].min(1) > 1.40) & (x[f][:, :, 2].max(1) < 1.66)]; i, j = np.unique(f, return_inverse=True); neck = (dict(co=x[i].astype(float), stand=q["stand"][i].astype(float)), j.reshape(-1, 3)); parts = ((top, .0011), (cardi, .0030), neck); A, S = Clothes(parts, "co"), Clothes(parts, "stand"); print("clothes ready %.1fs" % (time.time() - t0), flush=True)
    rod = Rod(); XA = rod.settle(rod.start(PATH, A), A, steps); print("A-pose %.1fs" % (time.time() - t0), flush=True); XS = rod.settle(A.carry(XA, (rod.ic, rod.ih), S), S, steps // 2); print("standing %.1fs" % (time.time() - t0), flush=True)
    MA, MS = (build(rod, X, *on_pocket(top, c, p)) for X, c, p in ((XA, A, "co"), (XS, S, "stand"))); al = np.concatenate([s.x for s in MA]); o = np.cumsum([0] + [len(s.x) for s in MA]); tt = np.concatenate([s.t[s.keep] + k for s, k in zip(MA, o)]); B = kit.BVH(np.concatenate([A.c, al]), np.concatenate([A.t, tt + len(A.c)])); total = 0
    for s, z, name, part, info in zip(MA, MS, ("Rubber", "Metal", "Badge"), ("props_stethoscope", "props_metal", "props_badge"), (dict(color=lin(110, 112, 114), rough=.55), dict(color=lin(180, 178, 172), rough=.35, metal=1.), dict(color=lin(206, 202, 190), rough=.4))):
        s.n, ns = normals(s, s.x), normals(s, z.x); ao = B.ao(s.x + s.n * .0004, s.n, 64, tmax=.05); uv = paint(name, s, ao, int(kw.get("res", 1024)), tex); t = s.t[s.keep]; total += len(t); np.savez(fin + "/%s.npz" % part, co=s.x.astype(np.float32), stand=z.x.astype(np.float32), tris=t, uv=uv.astype(np.float32), nrm=s.n.astype(np.float32), nrm_stand=ns.astype(np.float32), kind="hard", tex="Props_" + name, **info); print("  %s: %d triangles" % (part, len(t)))
    print("%d triangles together, %.1fs" % (total, time.time() - t0))
