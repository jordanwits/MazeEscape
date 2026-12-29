"""Corduroy jacket collar: a folded strip sewn to the settled neckline, held folded by its own set and laid onto the jacket."""
from jacket import *

HS, HF = .031, .056               # stand, fall

def neck_path(q, parts):
    """one ordered run of points along neckline edges given as (piece.edge, reversed)"""
    out = []
    for n, r in parts: i = q["wid"][q["edge|%s|%s" % tuple(n.split("."))]]; p = q["co"][i[::-1] if r else i]; out.append(p if not out else p[1:])
    return np.concatenate(out)

def smooth_path(p, it=6):
    for _ in range(it): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return p

def build(h=.0062):
    q = np.load(HERE + "/cache/jacket.npz"); N = smooth_path(neck_path(q, [("front_l.neck", True), ("back.neck", True), ("front_r.neck", True)])); l = arclen(N); Ln = l[-1]; H0 = HS + HF
    out = spline((Ln + .004, H0 + .014), (Ln * .80, H0 + .004), (Ln / 2, H0), (Ln * .20, H0 + .004), (-.004, H0 + .014)); right = spline((Ln, 0), (Ln - .001, HS), (Ln + .004, H0 + .014)); g = Garment(h)
    p = Piece("collar", [("neck", line((0, 0), (Ln, 0))), ("end_r", right), ("fall", out), ("end_l", right[::-1] * (-1, 1) + (Ln, 0))], CORD); ctr = np.array([0, .005, 0])
    def place(uv):
        s = np.clip(uv[:, 0], 0, Ln); b = np.stack([np.interp(s, l, N[:, k]) for k in range(3)], 1); e = .012; t = np.stack([np.interp(np.clip(s + e, 0, Ln), l, N[:, k]) - np.interp(np.clip(s - e, 0, Ln), l, N[:, k]) for k in range(3)], 1); t /= np.linalg.norm(t, axis=1, keepdims=True); b += t * (uv[:, 0] - s)[:, None]
        o = b - ctr; o[:, 2] = 0; o -= t * (o * t).sum(1, keepdims=True); o /= np.linalg.norm(o, axis=1, keepdims=True); up = np.cross(t, o); up *= np.sign(up[:, 2:3]); a = np.radians(np.interp(s / Ln, [0, .14, .30, .5, .70, .86, 1], [34, 42, 52, 16, 52, 42, 34])); r = .0065; v = uv[:, 1]; arc = np.pi - a; w = np.clip((v - HS) / (r * arc), 0, 1); f = np.maximum(v - HS - r * arc, 0); th = w * arc
        ln = np.interp(s / Ln, [0, .10, .22, .5, .78, .90, 1], [.16, .22, .78, .90, .78, .22, .16]); q = np.minimum(v, HS); k = np.sqrt(1 - ln ** 2)          # from the shoulders round the back the hood's weight has pushed the stand over
        x = ln * q + r * (1 - np.cos(th)) + f * np.sin(a); y = k * q + r * np.sin(th) * (.45 + .55 * k) - f * np.cos(a) * (.55 + .45 * k); return b + o * x[:, None] + up * y[:, None]
    g.add(p, place); g.stiffen("collar.fall", 2, .008); g.stiffen("collar.end_l", 2, .008); g.stiffen("collar.end_r", 2, .008); g.pucker("collar.fall", .975, .010); return g.build()

if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); L_ = [(q["co"], q["tris"]) for q in (np.load(HERE + "/cache/%s.npz" % n) for n in ("hoodie2", "jacket"))]; co, t = man.at(P), man.t
    for x, tt in L_: t = np.concatenate([t, tt + len(co)]); co = np.concatenate([co, x])
    sdf = kit.SDF(co, t, h=.0045, rc=.006, lo=[-.30, -.26, 1.28], hi=[.30, .24, 1.78]); g = build(); d = Drape(g); d.rest = .92 * kit.bend_angles(d.B, d.x); e = g.wid[g.eid("collar", "neck")]; a = d.x[e].copy(); np.savez(HERE + "/cache/c0.npz", co=d.x, tris=d.T)
    x = d.x.copy(); m = np.ones(len(x), bool); m[g.uv[:, 1] < HS * .9] = False; 
    for _ in range(30):
        dd, n = sdf(x, True); k = m & (dd < .005); x[k] += n[k] * np.minimum(.005 - dd[k], .004)[:, None]
    d.x[:] = x; kw = dict(thickness=.0042, friction=.4, max_push=.0015, damping=5, self_dist=.0052, max_speed=1.2); d.run(24, sdf, e, a, a, np.zeros(len(e)), gravity=3, **kw); d.run(40, sdf, e, a, a, np.zeros(len(e)), gravity=9.8, **kw); d.report("collar", sdf)
    x = g.subdivide(d.x, d.rest, d.B); f = Drape(g, True, x); e = g.wid[g.eid("collar", "neck")]; a = f.x[e].copy(); kw.update(self_dist=.003); f.run(20, sdf, e, a, a, np.zeros(len(e)), gravity=9.8, **kw); f.report("fine", sdf); f.save(HERE + "/cache/collar.npz"); print("total %.1fs" % (time.time() - t0))
