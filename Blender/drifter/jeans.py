"""Worn straight-leg jeans. Each leg is a front and a back panel; pattern x runs from the side seam (0) to the crotch."""
import sys
from tailor import *

DENIM = dict(rho=.43, ku=5000, kv=5000, ks=420, B=1.7e-4)
HF, HB, RISE = .268, .290, .225          # quarter hips front/back, crotch to waist
IN0 = .842                               # inseam as sewn and draped: a few cm long
IN = .760                                # inseam after ankle.py has shortened the legs; everything later goes by this
KN = .40                                 # knee below the crotch

def panels():
    cf, cb = .052, .112; xf, xb = (HF + cf) / 2, (HB + cb) / 2 - .008; kf, kb, hf, hb = .1100, .1250, .1000, .1150
    side_f = spline((.018, RISE), (.003, .10), (0, .02), (.012, -.12), (xf - kf, -KN), (xf - hf, -IN)); in_f = spline((xf + hf, -IN), (xf + kf, -KN), (HF + cf - .014, -.12), (HF + cf, 0))
    fly = np.concatenate([spline((HF + cf, 0), (HF + .013, .018), (HF - .001, .062), n=24), line((HF - .012, RISE - .004))]); waist_f = spline((HF - .012, RISE - .004), (.13, RISE - .008), (.018, RISE))
    F = Piece("front_l", [("side", side_f), ("hem", line(side_f[-1], in_f[0])), ("inseam", in_f), ("rise", fly), ("waist", waist_f)], DENIM)
    # back panel seen from behind: side seam on the wearer's left is on the viewer's left as well, so it is drawn with x growing towards the crotch and then mirrored
    side_b = spline((.012, RISE), (.002, .10), (0, .02), (.014, -.12), (xb - kb, -KN), (xb - hb, -IN)); in_b = spline((xb + hb, -IN), (xb + kb, -KN), (HB + cb - .034, -.11), (HB + cb, -.012))
    seat = np.concatenate([spline((HB + cb, -.012), (HB + .045, .010), (HB + .004, .070), n=24), line((HB - .040, RISE + .030))]); waist_b = spline((HB - .040, RISE + .030), (.13, RISE + .012), (.012, RISE))
    B = Piece("back_r", [("side", side_b), ("hem", line(side_b[-1], in_b[0])), ("inseam", in_b), ("rise", seat), ("waist", waist_b)], DENIM)
    return F, B

def width_at(p, v):
    """left and right pattern edge at height v"""
    o = p.outline; b = np.roll(o, -1, 0); lo = np.full(len(v), 1e9); hi = np.full(len(v), -1e9)
    for a, c in zip(o, b):
        if abs(a[1] - c[1]) < 1e-9: continue
        t = (v - a[1]) / (c[1] - a[1]); m = (t >= -1e-6) & (t <= 1 + 1e-6); x = a[0] + t * (c[0] - a[0]); lo[m] = np.minimum(lo[m], x[m]); hi[m] = np.maximum(hi[m], x[m])
    return lo, hi

def place(p, side, front, P):
    """wrap a panel round its leg, opening out to the pelvis above the crotch. side: +1 = his left"""
    H = {n[10:]: v for n, v in P.heads.items()}; s = "Left" if side > 0 else "Right"; zc = .848
    def go(q):
        u, v = q[:, 0] * p.dirx, q[:, 1]; lo, hi = width_at(p.flat, v); t = np.clip((u - lo) / np.maximum(hi - lo, 1e-6), 0, 1); z = np.where(v < 0, zc + v * (zc - .105) / IN, zc + v)
        hip, kn, an = H[s + "UpLeg"], H[s + "Leg"], H[s + "Foot"]; f = np.clip((hip[2] - z) / (hip[2] - kn[2]), 0, 1); g = np.clip((kn[2] - z) / (kn[2] - an[2]), 0, 1.25)[:, None]; c = hip + (kn - hip) * f[:, None] + (an - kn) * g
        c[:, 0] += side * 0.012 * ss((z - .6) / .25); toe = ss((.24 - z) / .10); c[:, 0] += side * .010 * toe; c[:, 1] -= .026 * toe; R = np.interp(z, [0, .10, .25, .52, .80, 1.1], [.105, .100, .086, .083, .105, .11]); ph = np.pi * (.01 + .98 * t); y = -1 if front else 1
        leg = np.c_[c[:, 0] + side * R * np.cos(ph), c[:, 1] + y * R * np.sin(ph), z]
        a, b = .200, .150; ph = np.pi / 2 * np.clip(.01 + .985 * (u - lo) / (np.where(front, HF, HB) - lo), 0, 1.12); pel = np.c_[side * a * np.cos(ph), -.018 + y * b * np.sin(ph) ** .8 * 1.0 if False else -.018 + y * b * np.sin(np.minimum(ph, np.pi - ph)), z]
        k = ss((v + .01) / .10)[:, None]; return leg * (1 - k) + pel * k
    return go

def make(h, P):
    F, B = panels(); g = Garment(h)
    for nm, base, side, front in (("front_l", F, 1, True), ("front_r", F, -1, True), ("back_l", B, 1, False), ("back_r", B, -1, False)):
        # as seen from outside: his left front has the side seam on the viewer's right; his right back likewise
        flip = nm in ("front_l", "back_r"); p = base.mirror(nm) if flip else Piece(nm, base.edges, base.mat); p.flat = base; p.dirx = -1 if flip else 1; g.add(p, place(p, side, front, P))
    for s in "lr":
        g.sew("front_%s.side" % s, "back_%s.side" % s); g.sew("front_%s.inseam" % s, "back_%s.inseam" % s)
    g.sew("front_l.rise", "front_r.rise"); g.sew("back_l.rise", "back_r.rise")
    for n in g.P:
        g.pucker(n + ".side", .975, .010); g.pucker(n + ".inseam", .965, .012); g.pucker(n + ".hem", .955, .016, .03); g.stiffen(n + ".hem", 5, .016); g.stiffen(n + ".side", 2.5, .008); g.stiffen(n + ".inseam", 3.5, .009); g.stiffen(n + ".rise", 3.5, .009); g.stiffen(n + ".waist", 12, .035); g.pucker(n + ".waist", .945, .035)
    return g.build()

TOP = lambda g: np.unique(np.concatenate([g.wid[g.eid(n, "waist")] for n in g.P]))

if __name__ == "__main__":
    IN = IN0
    import boots
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); lay = [boots.collider(s) + (P,) for s in (1, -1)]; lay = [(x, t, W, p) for x, t, W, p in lay]; g = make(.0100, P); X = (1, 0, 0); Y = (0, 1, 0); Z = (0, 0, 1)
    d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = Wear(d, man, P, dict(h=.006, rc=.004, lo=[-.42, -.75, -.05], hi=[.42, .50, 1.25]), lay); sdf = wr.field(P); d.clear(sdf)
    for k in (30, 200, 2000): d.pk = np.full(len(g.pairs), float(k)); d.run(8, sdf, gravity=0, damping=6, thickness=.004, friction=.1, max_speed=1.5, max_push=.002)
    w = d.weld(); wr.d = w; wr.hold = TOP(g); w.run(20, sdf, gravity=4, damping=4, thickness=.004, friction=.3, max_push=.002, **wr.pins()); w.run(24, sdf, damping=3, thickness=.004, friction=.4, self_dist=.0065, max_push=.003, **wr.pins()); w.report("sewn", sdf)
    wr.W = man.cloth_weights(w.x, P, w.T, 20); kw = dict(gravity=6, damping=4, thickness=.004, friction=.5, self_dist=.0065, max_push=.003, plastic=14, yield_angle=.10)
    kw.update(plastic=22, yield_angle=.06)
    wr.to(dict(LeftUpLeg=(X, -78), LeftLeg=(X, 112), RightUpLeg=(X, -64), RightLeg=(X, 96)), 8, 5, **kw); w.report("squat", wr.sdf)
    wr.to(dict(LeftUpLeg=(X, 18), LeftLeg=(X, 34), RightUpLeg=(X, -38), RightLeg=(X, 26)), 7, 5, **kw); w.report("stride", wr.sdf)
    wr.to({}, 5, 5, **kw); w.report("stand", wr.sdf); kw.update(plastic=0, gravity=9.81, damping=2.5); p = wr.pins(); p["b"] = p["a"] - (0, 0, .013); w.run(20, sdf, **p, **kw); w.run(24, sdf, **wr.pins(), **kw); w.report("sag", sdf); w.save(HERE + "/cache/jeans_a.npz")
    x = g.subdivide(w.x, w.rest, w.B); f = Drape(g, True, x); wr.d = f; wr.hold = TOP(g); wr.W = man.cloth_weights(f.x, P, f.T, 20); kw.update(self_dist=.0034, plastic=10, yield_angle=.05, thickness=.0035, damping=4); f.run(8, sdf, **wr.pins(), **kw)
    wr.to(dict(LeftUpLeg=(X, -34), LeftLeg=(X, 52), RightUpLeg=(X, -22), RightLeg=(X, 40)), 4, 4, **kw); wr.to({}, 4, 4, **kw); f.report("fine wear", wr.sdf)
    kw.update(plastic=0); f.run(16, sdf, **wr.pins(), **kw); f.report("fine", sdf); f.save(HERE + "/cache/jeans.npz"); print("total %.1fs" % (time.time() - t0))
    b = [boots.collider(s) for s in (1, -1)]; np.savez(HERE + "/cache/boots_tmp.npz", co=np.concatenate([q[0] for q in b]), tris=np.concatenate([b[0][1], b[1][1] + len(b[0][0])]))
