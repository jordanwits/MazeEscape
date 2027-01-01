"""The dark red tie, pulled loose: knot 5 cm below the collar button and 12 mm to his right, front blade down to the belt, the narrow blade looking out beside it, and the band round the neck under the folded collar.
python tie.py [--coarse]      after shirt.py (collar step): it lies on that shirt. --coarse writes cache/tie_a.npz on the coarse shirt, otherwise cache/tie.npz (format of tailor.Drape.save + stand).
Pieces: knot, blade, blade_back, band and their undersides blade_in, blade_back_in, band_in; everything is closed. Pattern coordinates in metres run along the cloth: v up the blade (u = 0 its middle, v = 0 its point), v along the band,
and on the knot turned by TURN degrees, so that one and the same rule for the diagonal stripes gives steeper stripes there. The knot is a wound tube with rolled ends, its folds run with the winding (folds()); the blades are
stiff cloth hung from the knot onto the shirt, gathered where they leave it, with the dimple below. The band was laid by shirt.collar(), because the collar folds over it."""
import sys, os
import shirt as H
from shirt import *

SILK = dict(rho=.45, ku=4500, kv=4500, ks=350, B=4.5e-4); THIN = dict(SILK, rho=.35, B=3.0e-4)
W0, T0, T1, T2 = .0355, .0028, .0020, .0024                       # width of the blade at the knot; thickness: front blade, narrow blade, band
LB, LN, HID = .428, .300, .013                                    # lengths below the knot, and what is hidden inside it
TURN = -18
def smooth_by(tri, n, v, it):
    """values of a mesh averaged over the neighbours"""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); dg = np.maximum(np.bincount(e.ravel(), minlength=n), 1)[:, None]
    for _ in range(it): v = .5 * v + .5 * np.stack([np.bincount(e[:, 0], v[e[:, 1], k], n) + np.bincount(e[:, 1], v[e[:, 0], k], n) for k in range(v.shape[1])], 1) / dg
    return v

# ---------------------------------------------------------------- the knot
def pleat(d, steep, flat): return np.where(d < 0, np.exp(-np.abs(d / steep) ** 1.4), np.exp(-np.abs(d / flat) ** 1.2))          # a fold lying over: one side falls off steeply
FOLDS = ((.30, .50, .0021, 1.3, 6.0), (.52, .68, .0017, 1.2, 5.5), (.76, .84, .0013, 1.3, 5.0))          # where a fold starts on his left edge and ends on his right one (0 top, 1 bottom), height, steep and flat side in mm
def folds(c, s, t, L):
    """relief of the wound cloth, metres. c, s: across and outwards on the unit section, t: 0 upper end, 1 lower end"""
    f = (1 - c) / 2; h = 0
    for k, (a, b, am, st, fl) in enumerate(FOLDS): d = (t - a - (b - a) * f ** (1.1 + .2 * k) + .07 * np.sin(np.pi * f) * (1 if k % 2 else -.3)) * L * 1e3; h = h + am * pleat(d, st, fl) * (.30 + .70 * np.abs(c + .15 * (k - 1)) ** 1.5)
    over = (t - .20 - .075 * c + .05 * (1 - c * c)) * L * 1e3          # the cloth that came over the neck band and goes down behind the last winding: a deep line between the two
    return h - .0030 * np.exp(-(over / 1.5) ** 2) * ss((s + .25) / .5) - .0012 * ss(-over / 3) + .0006 * noise3(np.c_[c * 2.5, t * 4, s * 2], 2)
def knot(frame, lift, n=150):
    """tube with rolled ends, closed inside: points, triangles, pattern"""
    a0, x, d, o, L = frame; r = .0023; R_ = .0052; al = np.linspace(np.pi, .25, 7); outer = np.linspace(0, 1, 84); ax, ins = [], []
    for q in np.linspace(.50, .09, 14) * np.pi: ax.append(-R_ * np.sin(q)); ins.append(R_ * (1 - np.cos(q)))
    for t in outer: ax.append(t * L); ins.append(0.)
    for q in al[::-1]: ax.append(L + r * np.sin(q)); ins.append(r * (1 - np.cos(q)))
    for k in np.linspace(.03, .20, 5): ax.append(L - k * L); ins.append(2 * r + .0012)
    ax, ins = np.array(ax), np.array(ins); t = np.clip(ax / L, 0, 1); m_ = len(ax); th = np.linspace(0, 2 * np.pi, n, endpoint=False); pw = lambda c, e: np.sign(c) * np.abs(c) ** e
    W = np.interp(t, [0, .12, .35, .62, .85, 1], [.0196, .0208, .0206, .0182, .0156, .0144]); F = np.interp(t, [0, .15, .40, .75, 1], [.0088, .0108, .0120, .0098, .0074]); K = np.interp(t, [0, .3, 1], [.0050, .0060, .0050]); T_, A = np.meshgrid(t, th, indexing="ij"); c, s = np.cos(A), np.sin(A); w = W[:, None] * pw(c, .86); z = np.where(s > 0, F[:, None] * pw(s, .92), K[:, None] * pw(s, .62)); w = w + .0016 * np.where(c < 0, -1, 1) * ss(np.abs(c) * 1.4 - .4) * np.sin(T_ * 2.6 + (c > 0) * .9)          # not the same on both sides
    nn = np.stack([w / W[:, None] ** 2 * W[:, None], z / np.where(s > 0, F[:, None], K[:, None]) ** 2 * F[:, None]], 2); nn = unit(nn); inn = ins[:, None]; h = folds(c.ravel(), s.ravel(), T_.ravel(), L).reshape(c.shape) * ss((s + .55) / .7) * np.clip(1 - inn / np.where(ax[:, None] < 0, R_, r), 0, 1); q = np.stack([w, z], 2) + nn * (h - inn)[:, :, None]
    sk = .0016 * (T_ - .5); dip = (.0030 * (1 - c * c) - .0015 * c) * (1 - ss(T_ / .35)); P = a0 + x * (q[:, :, :1] + sk[:, :, None]) + d * (ax[:, None] + dip)[:, :, None] + o * (q[:, :, 1:] + lift); P = P.reshape(-1, 3); i = np.arange(m_ * n).reshape(m_, n); j = np.roll(i, -1, 1); a, b, c_, e = i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel(), i[1:].ravel(); P = np.concatenate([P, [P[i[0]].mean(0), P[i[-1]].mean(0)]])
    per = np.linalg.norm(np.diff(np.concatenate([q[40], q[40][:1]]), axis=0), axis=1); u = np.r_[0, np.cumsum(per)]; sl = np.r_[0, np.cumsum(np.hypot(np.diff(ax), np.diff(ins)))]; return P, u, sl, i
def knot_sheet(S, frame, frame_s, lift, lift_s):
    """the knot as one pattern piece, cut open along its back"""
    P, u, sl, i = knot(frame, lift); Q = knot(frame_s, lift_s)[0]; w = S.points(P, Q); m_, n = i.shape; od = (3 * n // 4 - np.arange(n + 1)) % n; g = i[:, od]; U, V = np.meshgrid(np.r_[0, np.cumsum(np.diff(u)[od[1:]])], sl[-1] - sl); r = np.radians(TURN); uv = np.c_[U.ravel() - U.mean(), V.ravel()]; uv = np.c_[uv[:, 0] * np.cos(r) - uv[:, 1] * np.sin(r), uv[:, 0] * np.sin(r) + uv[:, 1] * np.cos(r)]
    k = np.arange(m_ * (n + 1)).reshape(m_, n + 1); a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel(); z = len(uv); tri = np.concatenate([np.c_[a, d, c], np.c_[a, c, b], np.c_[np.full(n, z), k[0, :-1], k[0, 1:]], np.c_[np.full(n, z + 1), k[-1, 1:], k[-1, :-1]]]); W = np.r_[w[g].ravel(), w[-2:]]; v = np.einsum("ij,ij->i", P[W[tri[:, 0]] - w[0]], np.cross(P[W[tri[:, 1]] - w[0]], P[W[tri[:, 2]] - w[0]])).sum(); assert v > 0, "the knot is inside out"
    S.piece("knot", np.concatenate([uv, [uv[k[0]].mean(0), uv[k[-1]].mean(0)]]), tri, W, dict(top=k[14], bottom=k[-13]))

# ---------------------------------------------------------------- the blades
WIDE = ([0, .015, .10, .325, .375], [.0355, .0365, .0480, .0800, .0820]); NARROW = ([0, .05, .30], [.0290, .0300, .0380])
def blade_piece(name, L, wide, h, mat):
    tip = np.interp(L, *wide) / 2; v = np.linspace(-HID, L - tip, 50); w = np.interp(v, *wide) / 2 * np.where(v < 0, .94, 1); right = np.c_[w, L - v]; g = Garment(h); p = Piece(name, [("tip_r", line((0, 0), (w[-1], tip))), ("right", right[::-1]), ("top", line((w[0], L + HID), (-w[0], L + HID))), ("left", right * (-1, 1)), ("tip_l", line((-w[-1], tip), (0, 0)))], mat); return g, p
def gathered(u, v, L, wide, deep):
    """relief of a blade where it leaves the knot: a dimple in the middle, cloth rolled up beside it, edges turned back; it runs out below. Returns squeeze of the width and height"""
    s = L - v; w = np.interp(s, *wide) / 2; f = u / w; k = np.where(s < 0, 1, np.exp(-np.maximum(s, 0) / .030)); k2 = np.where(s < 0, 1, np.exp(-np.maximum(s, 0) / .070)); eta = deep * (-np.exp(-((f - .10) / .26) ** 2) * k2 + .42 * (np.exp(-((f - .58) / .26) ** 2) + .8 * np.exp(-((f + .50) / .28) ** 2)) * k) - deep * .55 * ss((np.abs(f) - .68) / .32) * k; return 1 - .20 * k, np.where(eta > 0, eta * (.3 + .7 * ss((s - .002) / .020)), eta)          # the rolls swell only below the knot, in it they are squeezed flat
def hang(man, name, L, wide, h, mat, t, frame, lift, mid, under, P, x=None, rest=None, g=None, deep=.0045, crease=.0010, seed=3, frames=46):
    """a blade hung from the knot on the surface under = (points, triangles). mid(s): how far to the side its middle lies, s below the knot"""
    a0, X, D, O, Lk = frame; B = kit.BVH(*under)
    if g is None: g, p = blade_piece(name, L, wide, h, mat); g.add(p, lambda q: np.c_[q, 0 * q[:, 0]]); g.build()
    u, v = g.uv.T; s = L - v; sq, eta = gathered(u, v, L, wide, deep)
    if x is None:          # start: straight down in front of him, as far out as the furthest point across the blade
        zs = np.linspace(-.02, L + .01, 90); e = a0 + D * Lk; out = []
        for q in zs: c = np.array([e[0] + mid(q), 0, e[2] - q * .955]); w = np.interp(q, *wide) / 2; r = B.rays(np.c_[c[0] + np.linspace(-w, w, 7), np.full(7, -.5), np.full(7, c[2])], np.tile([0, 1., 0], (7, 1)), 0, 1.)[2] - .5; out.append((c[0], r.min() - .004, c[2]))
        out = soft(np.array(out), 8); c = np.stack([np.interp(s, zs, out[:, k]) for k in range(3)], 1); x = c + np.c_[u * sq, -eta - .001, 0 * u]; inn = a0 + D * (Lk + s * .955)[:, None] + X * (mid(0) * 0 + u * sq)[:, None] + O * (lift + .0012 + eta)[:, None]; k = (1 - ss((s - .002) / .022))[:, None]; x = x * (1 - k) + inn * k
    d = Drape(g, True, x); sdf = sheet_sdf([under], h=.0040, rc=.0036, lo=(-.09, -.24, .99), hi=(.10, -.05, 1.54))
    if rest is None: rest = kit.bend_angles(d.B, np.c_[u, v, eta + .0016 * (u / .03) ** 2]); d.rest = rest.copy(); crumple(g, d, crease, .034, seed); rest = d.rest.copy()
    d.rest = rest; pin = np.nonzero(s < .001)[0]; a = d.x[pin].copy(); d.clear(sdf, t / 2 + .0003, 20); d.x[pin] = a; kw = dict(thickness=t / 2 + .0002, friction=.35, max_push=.0015, max_speed=1.2); hi = t / 2 + .0022 + (lift + .002) * np.exp(-np.maximum(s, 0) / .030); z = np.zeros(len(pin)); side = np.nonzero((np.abs(u) < .006) & (s > .05))[0] if name == "blade_back" else pin[:0]; tx = a0[0] + D[0] * Lk + np.array([mid(q) for q in s[side]])
    def near():
        """how far the blade stands off further than it should, evened out: the jacket over it holds it down"""
        r = B.rays(d.x + (0, -.02, 0), np.tile([0, 1., 0], (len(d.x), 1)), 0, .2); g_ = np.where((r[0] >= 0) & (s > .001), np.maximum(r[2] - .02 - hi, 0), 0)[:, None]; return smooth_by(g.tri, len(d.x), g_, 25)
    for r in range(7):
        e = d.x[side].copy(); e[:, 0] = tx; q = np.concatenate([a, e]); d.run(frames // 7 + 1, sdf, np.r_[pin, side], q, q, np.r_[z, np.full(len(side), 4.)], gravity=9.81, damping=3 if r < 5 else 9, **kw); d.x[:, 1:2] += .7 * near() if r < 6 else 0
    d.report(name, sdf); return g, d.x.copy(), rest
def pressed(x, tri, B, s, t, it=5):
    """the closed jacket holds the blade down: it sinks onto what lies under it, as a stiff sheet does, no point further than its surroundings (35 mm) allow. Near the knot it keeps its fall"""
    b = kit.BVH(*B); x = x.copy()
    for _ in range(it): f, _, r = b.rays(x + (0, -.01, 0), np.tile([0, 1., 0], (len(x), 1)), 0, .2); g = np.where(f >= 0, np.maximum(r - .01 - t / 2 - .0004, 0), .05); g = rings(tri, len(x), -rings(tri, len(x), -g, 7, True), 12); x[:, 1] += np.minimum(g, .03) * ss((s - .012) / .06)
    return x
def both(S): n = len(S[0]); return np.concatenate([S[0], S[2]]), np.concatenate([S[1], S[3] + n])
def skin_shift(man, x, tri, it=60):
    """where a thing lying on his chest goes when he stands: with the skin under it, evened out"""
    B = Bind(man, pose(), x, 0.); return smooth_by(tri, len(x), B(stance.pose()) - B(pose()), it)
def build(man, q):
    """everything in both poses -> Sheet"""
    C = q["S"]; gb, ba, bs = q["band"]; keep_ = np.isin(C.pid[C.pt[:, 0]], [C.names.index(n) for n in ("front_l", "front_r", "lip")]); st = C.wid[C.pt[keep_]]; S = Sheet(); PA, PS = pose(), stance.pose(); skin = [man.at(p) for p in (PA, PS)]; F = [knot_frame(man, p) for p in (PA, PS)]; lifts = []
    for f, x in zip(F, (C.co, C.stand)):          # the knot's back rests on the shirt
        a0, X, D, O, L = f; c = np.array([a0 + D * L * k + X * w + O * .05 for k in np.linspace(.05, .95, 7) for w in np.linspace(-.013, .013, 7)]); r = kit.BVH(x, st).rays(c, np.tile(-O, (len(c), 1)), 0, .1); lifts.append(np.percentile(.05 - r[2][r[0] >= 0], 95) + .0066)
    print("    knot off his skin mm", np.round(np.array(lifts) * 1e3, 1)); kn = knot_sheet(S, *F, *lifts); b = np.load(TRY + "buttons_a.npz" if "--coarse" in sys.argv else HERE + "/cache/final/shirt_buttons.npz"); nb = len(b["co"]) // 8 * 5; bt = b["tris"][(b["tris"] < nb).all(1)]; under = [(np.concatenate([x, b[k][:nb].astype(float)]), np.concatenate([st, bt + len(x)])) for x, k in ((C.co, "co"), (C.stand, "stand"))]          # it lies on the placket buttons too
    mb = lambda s: np.interp(s, [0, .04, .10, .20, .30], [.001, .005, .0145, .0225, .0250]); mf = lambda s: np.interp(s, [0, .1, .3, .45], [0, .0030, .0075, .0095]); rs = {}; res = {}
    for name, L, wide, mat, t, mid, lf, kw in (("blade_back", LN, NARROW, THIN, T1, mb, -.0050, dict(deep=.0016, crease=.0006, seed=8)), ("blade", LB, WIDE, SILK, T0, mf, .0016, dict(deep=.0062, crease=.0011, seed=3))):
        g, a, rest = hang(man, name, L, wide, .0052, mat, t, F[0], lifts[0] + lf, mid, under[0], PA, **kw); f1 = F[1]; top = L - g.uv[:, 1]; sh = skin_shift(man, a, g.tri); rig = F[1][0] + np.stack([(a - F[0][0]) @ F[0][k] for k in (1, 2, 3)], 1) @ np.stack(F[1][1:4]) + F[1][3] * (lifts[1] - lifts[0]); k = (1 - ss((top - .004) / .05))[:, None]; b0 = (a + sh) * (1 - k) + rig * k
        _, b, _ = hang(man, name, L, wide, .0052, mat, t, F[1], lifts[1] + lf, mid, under[1], PS, x=b0, rest=rest, g=g, frames=20, **kw)
        if name == "blade": a, b = (pressed(x, g.tri, under[z], top, t) for z, x in enumerate((a, b)))
        if name == "blade":          # a little twisted: the left edge stands off a touch higher up, the right one further down
            u, w = g.uv[:, 0], np.interp(top, *wide) / 2
            for x in (a, b): x += kit.vertex_normals(x, g.tri) * -np.sign(kit.vertex_normals(x, g.tri)[:, 1].mean()) * (.0026 * np.exp(-((top - .10) / .05) ** 2) * ss(u / w) + .0024 * np.exp(-((top - .235) / .06) ** 2) * ss(-u / w))[:, None]
        sg = 1 if kit.vertex_normals(a, g.tri)[:, 1].mean() < 0 else -1; T = g.tri[:, ::sg]; free = top > .002; a, b = (off(x, T, under[z], t / 2 + .0003, it=8, move=free, spread=2) for z, x in enumerate((a, b)))
        n0 = len(S.co); S.shell(name, name + "_in", g.uv, g.tri, a, b, t, None, {e: g.eid(name, e) for e in ("left", "right", "tip_l", "tip_r", "top")}); res[name] = (n0, len(S.co)); own = S.wid[S.pt[np.isin(S.pid[S.pt[:, 0]], [S.names.index(name), S.names.index(name + "_in")])]]
        for z, x in enumerate((S.co, S.stand)): n = len(under[z][0]); under[z] = (np.concatenate([under[z][0], x]), np.concatenate([under[z][1], own + n]))
    S.shell("band", "band_in", gb.uv[:, ::-1] * (1, 1), gb.tri[:, [0, 2, 1]], ba, bs, T2, None, {e: gb.eid("band", e) for e in ("low", "top")}, band_flip(ba, gb)); return S
def band_flip(x, g):
    """does the band's pattern side look at the neck?"""
    n = kit.vertex_normals(x, g.tri[:, [0, 2, 1]]); i = np.abs(g.uv[:, 0] - g.uv[:, 0].max() / 2) < .03; return bool((n[i, 1]).mean() < 0)
if __name__ == "__main__":
    t0 = time.time(); CO = "--coarse" in sys.argv; man = Mannequin(boots=0); q = pickle.load(open(STATE % ("collar_a" if CO else "collar"), "rb")); S = build(man, q); S.save(HERE + "/cache/tie%s.npz" % ("_a" if CO else ""), **{"mid|blade": 0., "mid|blade_back": 0.}); np.savez(TRY + "tie_c.npz", co=S.co, stand=S.stand, tris=S.wid[S.pt]); print("tie: %d points, %d triangles, %.1fs" % (len(S.co), len(S.pt), time.time() - t0))
