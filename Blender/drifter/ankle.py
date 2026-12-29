"""Shortens the trouser legs between ankle and knee and gives them real folds. They used to be so long that everything collected in one ring round each ankle. Now the
lower leg starts as a clean tube, gets a few slanting creases that differ from leg to leg, and settles on the boots under gravity. Above the knee nothing moves.
The pattern (uv) is shortened by the same amount, so the weave keeps its size; jeans.IN is the new inseam, jeans.IN0 the one it was sewn with."""
import jeans as J, boots, fit
from tailor import *
from age import reload

CUT, OUT, UT, FR = float(os.environ.get("CUT", J.IN0 - J.IN)), os.environ.get("AOUT", "jeans2"), .400, int(os.environ.get("FR", 60))
# folds: place round the leg (0 outside, .25 front, .5 inside, .75 back), height above the ground, slant in degrees, half length, height, half width, droop
FOLDS = dict(l=[(.29, .152, 13, .105, .0090, .0130, 1.3), (.08, .208, -21, .085, .0072, .0130, .8), (.72, .178, 9, .080, .0066, .0150, 1.), (.46, .252, -26, .060, .0046, .0120, 0), (.86, .112, -18, .055, .0046, .0115, 0), (.24, .300, 17, .060, .0032, .0130, 1.)],
             r=[(.21, .183, -15, .110, .0092, .0135, 1.2), (.47, .134, 23, .070, .0062, .0120, 0), (.76, .218, -11, .085, .0066, .0150, 1.), (.03, .247, 25, .055, .0046, .0120, 0), (.82, .124, 16, .060, .0050, .0120, 0), (.30, .312, -20, .055, .0032, .0130, .8)])

def around(g):
    """for every pattern point: side of the body and place round the leg"""
    ph = np.zeros(len(g.uv)); sd = np.zeros(len(g.uv))
    for k, n in enumerate(g.names): i = g.pid == k; p = g.P[n]; q = g.uv[i]; lo, hi = J.width_at(p.flat, np.clip(q[:, 1], -J.IN0 + 1e-6, -1e-6)); t = np.clip((q[:, 0] * p.dirx - lo) / np.maximum(hi - lo, 1e-6), 0, 1); ph[i] = t * .5 if n.startswith("front") else 1 - t * .5; sd[i] = 1 if n.endswith("_l") else -1
    return ph % 1., sd
def series(ph, X, order=6):
    """closed smooth curve through scattered points"""
    B = lambda p: np.concatenate([np.ones((len(p), 1))] + [np.stack([np.cos(2 * np.pi * k * p), np.sin(2 * np.pi * k * p)], 1) for k in range(1, order + 1)], 1); c = np.linalg.lstsq(B(ph), X, rcond=None)[0]; return lambda p: B(p) @ c
def creases(ph, z, L, F):
    """height of the designed folds at places round the leg: a roll with a valley under it, running out softly at both ends"""
    e = np.zeros(len(ph))
    for p0, z0, al, ln, A, w, dr in F: s = ((ph - p0 + .5) % 1 - .5) * L; a = np.radians(al); x = s * np.cos(a) + (z - z0) * np.sin(a); y = -s * np.sin(a) + (z - z0) * np.cos(a) + dr * x * x; y = y + .004 * noise3(np.c_[x * 28, y * 28, np.full(len(x), p0 * 9)], 3); e += A * np.exp(-(x / ln) ** 4) * (np.exp(-(y / w) ** 2) - .62 * np.exp(-((y + 1.55 * w) / (1.2 * w)) ** 2))
    return e

if __name__ == "__main__":
    t0 = time.time(); new, J.IN = J.IN, J.IN0; q = np.load(HERE + "/cache/jeans2_long.npz"); P = pose(); man = Mannequin(boots=0); g, d = reload(J.make, .0100, "jeans", P); x0 = q["co"].astype(float); up = g.uv[:, 1] + J.IN; ph, sd = around(g)
    # shorter rest shape: s = length left over at each height
    fine = np.linspace(0, .5, 2001); zone = lambda u: ss((u - .010) / .05) * ss((.375 - u) / .10); s = lambda u: 1 - CUT / np.trapezoid(zone(fine), fine) * zone(u); upn = np.interp(up, fine, np.r_[0, np.cumsum((s(fine)[1:] + s(fine)[:-1]) / 2 * np.diff(fine))]); upn = np.where(up > .5, up - CUT, upn); ut = up[g.tri].mean(1); e = g.e.copy(); e[:, 1, :] *= s(ut)[:, None]; d.dm = kit.f64(np.linalg.inv(e).reshape(-1, 4)); d.K[:, 0] = .5 * np.abs(np.linalg.det(e)); print("shorter by %.0f mm, tightest place %.2f" % (1e3 * CUT, s(fine).min()))
    n = g.nw; first = np.full(n, -1); first[g.wid[::-1]] = np.arange(len(g.wid))[::-1]; U, H, F, Sd = up[first], upn[first], ph[first], sd[first]; hu = UT - CUT; x = x0.copy(); eta = np.zeros(len(g.uv))
    for nm, a in (("l", 1), ("r", -1)):
        m = Sd == a; top = m & (np.abs(U - UT) < .008); hem = m & (U < .0015); C1, C0 = series(F[top], x0[top]), series(F[hem], x0[hem], 4); i = np.nonzero(m & (U < UT + .03))[0]; f = np.clip(H[i] / hu, 0, 1.2)[:, None]; a0 = C0(F[i]); a0[:, 2] += .012 * np.exp(-(((F[i] - .25 + .5) % 1 - .5) / .16) ** 2); tube = a0 * (1 - f) + C1(F[i]) * f
        L = 2 * np.pi * .066; ring = C1(np.linspace(0, 1, 200)); L = np.linalg.norm(np.diff(ring, axis=0), axis=1).sum(); k = np.isin(g.wid, i); zz = np.zeros(n); zz[i] = tube[:, 2]; eta[k] = creases(ph[k], zz[g.wid[k]], L, FOLDS[nm]); ew = np.zeros(n); ew[g.wid[k]] = eta[k]; c = tube.mean(0); mid = (C0(np.linspace(0, 1, 60)).mean(0) * (1 - f) + C1(np.linspace(0, 1, 60)).mean(0) * f); o = tube - mid; o[:, 2] = 0; o /= np.linalg.norm(o, axis=1, keepdims=True); w = ss((UT + .02 - U[i]) / .05)[:, None]; x[i] = x0[i] * (1 - w) + (tube + o * ew[i][:, None]) * w; print("  leg", nm, "circumference at the calf %.0f mm" % (1e3 * L))
    d.x[:] = x; d.v[:] = 0; ub = U[d.B[:, :2]].mean(1); m = ss((UT - ub) / .06); d.rest[:] = q["rest"] * (1 - m)
    B = kit.bend_quads(g.tri); an = kit.bend_angles(B, np.c_[g.uv[:, 0], upn, eta]); key = np.sort(g.wid[B[:, :2]], 1); key = key[:, 0].astype(np.int64) * (n + 1) + key[:, 1]; o = np.argsort(key); f = np.sort(d.B[:, :2], 1); fk = f[:, 0].astype(np.int64) * (n + 1) + f[:, 1]; j = np.minimum(np.searchsorted(key[o], fk), len(key) - 1); ok = key[o][j] == fk; d.rest[ok] += an[o][j[ok]]          # the cloth remembers its folds
    crumple(g, d, .0020, .070, 21, zone(up))
    wr = Wear(d, man, P, dict(h=.006, rc=.004, lo=[-.42, -.50, -.05], hi=[.42, .45, 1.25]), [boots.collider(s_) + (P,) for s_ in (1, -1)]); sdf = wr.field(P); lace = np.load(HERE + "/cache/hi_laces.npz")["co"].astype(float); d.gap[:] = .0060 * ss((.034 - cKDTree(lace).query(d.x)[0]) / .022); wr.hold = np.nonzero(U > UT + .025)[0]; d.clear(sdf, .002, 25)
    kw = dict(thickness=.0035, friction=.35, self_dist=.0034, max_push=.003); d.run(FR // 2, sdf, gravity=5, damping=4, **wr.pins(), **kw); d.report("first", sdf); d.run(FR, sdf, gravity=9.81, damping=3, **wr.pins(), **kw); d.report("settled", sdf); w = ss((UT + .025 - U) / .05)[:, None]; d.x[:] = x0 + (d.x - x0) * w
    for side, a in (("left", 1), ("right", -1)):
        h = d.x[(U < .0015) & (Sd == a)]; bx, bt, _ = boots.collider(a); s_, _ = fit.inside(d.x[(Sd == a) & (d.x[:, 2] < .3)], bx, bt); l = np.c_[(h[:, :2] * (a, 1) - boots.ORG) @ boots.FW, h[:, 2]]; print("%s hem: front %.3f high at %.3f from the heel, back %.3f; inside the boot %d points" % (side, *l[l[:, 0] > np.percentile(l[:, 0], 92)].mean(0)[::-1], l[l[:, 0] < np.percentile(l[:, 0], 10)][:, 1].mean(), (s_ < 0).sum()))
    print("closest to the laces %.1f mm" % (1e3 * cKDTree(d.x).query(lace)[0].min())); g.uv[:, 1] = upn - new; d.save(HERE + "/cache/%s.npz" % OUT); print("total %.1fs" % (time.time() - t0))
