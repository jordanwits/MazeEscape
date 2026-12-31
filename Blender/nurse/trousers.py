"""Loose scrub trousers: straight legs, elastic waist gathered a little, hems resting on the trainers. Each leg is a front and a back panel; pattern x runs from the side seam (0) to the crotch,
v = 0 at the crotch line. The hem is cut slanting (higher in front, lower behind) so no spare length collects at the ankle.   python trousers.py a | fine | stand | all
a: coarse cache/trousers_a.npz (co, stand).  fine: cache/trousers.npz, twice as dense (its first vertices are those of the coarse one).  stand: the finished cloth worn into the standing pose."""
import os, sys, subprocess
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
from tailor import *
import shoes, stance

SCRUB = dict(rho=.21, ku=2600, kv=2600, ks=170, B=4.2e-5)
HF, HB, RISE, ZC = .247, .267, .292, .858          # quarter hips front/back, crotch line to waist, height of the crotch line
IN, KN, SL = .831, .36, .029          # inseam, knee below the crotch, how far the hem rises in front and drops behind
WAIST = .800          # the elastic pulls the waist in to this part of its cut width
POCKET = [(.030, -.150), (.168, -.150), (.170, -.312), (.152, -.330), (.052, -.330), (.032, -.312)]          # patch pocket on the right thigh, front_r before mirroring (x from the side seam)
# soft folds the cloth remembers, drawn on the unmirrored panels: middle (from the side seam, above the crotch line), slant in degrees, half length, height, half width. Each leg has its own
FOLDS = dict(front_l=[(.105, -.25, 60, .13, .0085, .014), (.215, -.30, -48, .09, .0070, .013), (.165, -.52, 34, .08, .0050, .013), (.080, -.10, 80, .12, .0065, .016)], front_r=[(.200, -.20, -66, .15, .0090, .015), (.110, -.32, 36, .08, .0070, .013), (.190, -.58, -28, .07, .0050, .013), (.250, -.40, 52, .06, .0050, .012)],
             back_l=[(.180, -.21, 74, .16, .0085, .017), (.250, -.41, -33, .09, .0075, .014), (.110, -.44, 26, .08, .0060, .014), (.170, -.60, -18, .09, .0055, .014)], back_r=[(.225, -.17, -78, .15, .0085, .017), (.140, -.33, 30, .11, .0075, .014), (.270, -.47, -24, .07, .0060, .013), (.150, -.63, 21, .08, .0050, .014)])
SDF = dict(h=.005, rc=.004, lo=[-.45, -.34, -.03], hi=[.45, .30, 1.24]); X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)

def panels():
    cf, cb = .044, .106; xf, xb = (HF + cf) / 2 - .002, (HB + cb) / 2 - .010; kf, kb, hf, hb = .0950, .1090, .0850, .0985
    side_f = spline((.010, RISE), (.002, .12), (0, .02), (.010, -.12), (xf - kf, -KN), (xf - hf, -IN)); in_f = spline((xf + hf, -IN), (xf + kf, -KN), (HF + cf - .016, -.11), (HF + cf, 0))
    fly = np.concatenate([spline((HF + cf, 0), (HF + .014, .020), (HF - .001, .070), n=24), line((HF - .008, RISE - .008))]); waist_f = spline((HF - .008, RISE - .008), (.13, RISE - .006), (.010, RISE)); hem = lambda a, b, s: spline(a, (a + b) / 2 + (0, s), b, n=32)
    F = Piece("front_l", [("side", side_f), ("hem", hem(side_f[-1], in_f[0], SL)), ("inseam", in_f), ("rise", fly), ("waist", waist_f)], SCRUB)
    side_b = spline((.010, RISE), (.002, .12), (0, .02), (.012, -.12), (xb - kb, -KN), (xb - hb, -IN)); in_b = spline((xb + hb, -IN), (xb + kb, -KN), (HB + cb - .036, -.105), (HB + cb, -.010))
    seat = np.concatenate([spline((HB + cb, -.010), (HB + .046, .012), (HB + .004, .078), n=24), line((HB - .022, RISE + .028))]); waist_b = spline((HB - .022, RISE + .028), (.13, RISE + .012), (.010, RISE))
    B = Piece("back_r", [("side", side_b), ("hem", hem(side_b[-1], in_b[0], -SL)), ("inseam", in_b), ("rise", seat), ("waist", waist_b)], SCRUB)
    return F, B
def width_at(p, v):
    """left and right pattern edge at height v"""
    o = p.outline; b = np.roll(o, -1, 0); lo = np.full(len(v), 1e9); hi = np.full(len(v), -1e9)
    for a, c in zip(o, b):
        if abs(a[1] - c[1]) < 1e-9: continue
        t = (v - a[1]) / (c[1] - a[1]); m = (t >= -1e-6) & (t <= 1 + 1e-6); x = a[0] + t * (c[0] - a[0]); lo[m] = np.minimum(lo[m], x[m]); hi[m] = np.maximum(hi[m], x[m])
    return lo, hi
def place(p, side, front, P):
    """wrap a panel round its leg, opening out to the pelvis above the crotch. side: +1 = her left"""
    H = {n[10:]: v for n, v in P.heads.items()}; s = "Left" if side > 0 else "Right"
    def go(q):
        u, v = q[:, 0] * p.dirx, q[:, 1]; lo, hi = width_at(p.flat, np.clip(v, -IN + 1e-4, 9)); t = np.clip((u - lo) / np.maximum(hi - lo, 1e-6), 0, 1); z = ZC + v
        hip, kn, an = H[s + "UpLeg"], H[s + "Leg"], H[s + "Foot"]; f = np.clip((hip[2] - z) / (hip[2] - kn[2]), 0, 1); g = np.clip((kn[2] - z) / (kn[2] - an[2]), 0, 1.15)[:, None]; c = hip + (kn - hip) * f[:, None] + (an - kn) * g; c[:, 0] += side * .014 * ss((z - .6) / .25); toe = ss((.24 - z) / .12); c[:, 1] -= .016 * toe
        R = np.interp(z, [0, .10, .25, .50, .80, 1.1], [.082, .080, .071, .070, .100, .104]); ph = np.pi * (.01 + .98 * t); y = -1 if front else 1; leg = np.c_[c[:, 0] + side * R * np.cos(ph), c[:, 1] + y * R * (1 + .30 * toe) * np.sin(ph), z]
        a, b = .212, .146; cy = np.interp(z, [.90, 1.0, 1.15], [.004, .004, -.045]); ph = np.pi / 2 * np.clip(.01 + .985 * (u - lo) / ((HF if front else HB) - lo), 0, 1.12); pel = np.c_[side * a * np.cos(ph), cy + y * b * np.sin(np.minimum(ph, np.pi - ph)), z]; k = ss((v + .01) / .10)[:, None]; return leg * (1 - k) + pel * k
    return go
def pocket(): return np.array(POCKET) * (-1, 1) if NAMES_FLIP["front_r"] else np.array(POCKET)
NAMES_FLIP = dict(front_l=True, front_r=False, back_l=False, back_r=True)          # as seen from outside her left front has the side seam on the viewer's right, so it is drawn mirrored
def make(h, P):
    F, B = panels(); g = Garment(h)
    for nm, base, side, front in (("front_l", F, 1, True), ("front_r", F, -1, True), ("back_l", B, 1, False), ("back_r", B, -1, False)):
        flip = NAMES_FLIP[nm]; p = base.mirror(nm) if flip else Piece(nm, base.edges, base.mat); p.flat = base; p.dirx = -1 if flip else 1; g.add(p, place(p, side, front, P))
    for s in "lr": g.sew("front_%s.side" % s, "back_%s.side" % s); g.sew("front_%s.inseam" % s, "back_%s.inseam" % s)
    g.sew("front_l.rise", "front_r.rise"); g.sew("back_l.rise", "back_r.rise")
    for n in g.P: g.pucker(n + ".side", .982, .008); g.pucker(n + ".inseam", .978, .009); g.pucker(n + ".hem", .975, .016, .03); g.stiffen(n + ".hem", 5, .018); g.stiffen(n + ".side", 3, .007); g.stiffen(n + ".inseam", 3, .008); g.stiffen(n + ".rise", 3, .008); g.stiffen(n + ".waist", 5, .030); g.pucker(n + ".waist", WAIST, .032, .02)
    c = g._cloth
    def cloth():          # the pocket is a second layer of cloth
        c(); cen = g.uv[g.tri].mean(1); m = (g.pid[g.tri[:, 0]] == g.names.index("front_r")) & inside(pocket(), cen); g.mat["B"][m] *= 3; g.mat["rho"][m] *= 1.8
    g._cloth = cloth; return g.build()
TOP = lambda g: np.unique(np.concatenate([g.wid[g.eid(n, "waist")] for n in g.P]))
class On(Wear):
    """Wear, but at the end of the way into the standing pose the shoes stand flat on the floor"""
    flat = 0.
    def field(self, P):
        co, t = self.man.at(P), self.man.t
        for lx, lt, lW, P0, flat in self.layers: t = np.concatenate([t, lt + len(co)]); y = self.man.carry(lx, lW, P0, P); co = np.concatenate([co, y * (1 - self.flat) + flat * self.flat])
        return kit.SDF(co, t, **self.kw)
def layers(P): return [shoes.collider(s) + (P, shoes.collider(s, True)[0]) for s in (1, -1)]
def extra(g): return {"patch_front_r": pocket(), "patch_names": np.array(["front_r"])}
def reload(P):
    """the fine garment as saved"""
    g = make(.0100, P); a = np.load(HERE + "/cache/trousers_a.npz"); g.subdivide(a["co"]); q = np.load(HERE + "/cache/trousers.npz"); d = Drape(g, True, q["co"]); d.rest = kit.f64(q["rest"]).copy(); assert (d.T == q["tris"]).all(), "mesh changed"; return g, d
def height(g): f = np.full(g.nw, -1); f[g.wid[::-1]] = np.arange(len(g.wid))[::-1]; return g.uv[f, 1] + IN          # of every welded point above the hem, in the pattern
def ankles(d, g, x0, r0):
    """bending wears in hips and knees; below the calf the legs go back to how they hung before, or the hems would stay caught on the heels. Little stays in front of the knees, where the kneecap left its outline like a pad, and not the same behind both"""
    h = height(g); w = ss((h - .13) / .14)[:, None]; d.x[:] = x0 * (1 - w) + d.x * w; k = d.B[:, 0]; cut = np.zeros(g.nw)
    for n, c in (("back_l", .35), ("back_r", .65), ("front_l", .9), ("front_r", .9)): cut[g.wid[g.pid == g.names.index(n)]] = c
    w = ss((h[k] - .13) / .14) * (1 - cut[k] * np.exp(-((h[k] - IN + KN) / .15) ** 4)); d.rest[:] = r0 * (1 - w) + d.rest * w; d.v[:] = 0
def remember(g, d):
    """the folds above go into the rest shape"""
    eta = np.zeros(len(g.uv))
    for i, n in enumerate(g.names):
        k = g.pid == i; u = g.uv[k, 0] * g.P[n].dirx; v = g.uv[k, 1]
        for x0, v0, al, ln, h, w in FOLDS[n]: a = np.radians(al); s, q = u - x0, v - v0; x = s * np.cos(a) + q * np.sin(a); y = -s * np.sin(a) + q * np.cos(a) + .9 * x * x + .005 * noise3(np.c_[x * 22, q * 22, np.full(len(x), x0 * 90 + i)], 3); eta[k] += h * np.exp(-(x / ln) ** 4) * (np.exp(-(y / w) ** 2) - .5 * np.exp(-((y + 1.6 * w) / (1.3 * w)) ** 2))
    B = kit.bend_quads(g.tri); a = kit.bend_angles(B, np.c_[g.uv, eta]); e = np.sort(g.wid[B[:, :2]], 1); key = e[:, 0].astype(np.int64) * (g.nw + 1) + e[:, 1]; o = np.argsort(key); f = np.sort(d.B[:, :2], 1); fk = f[:, 0].astype(np.int64) * (g.nw + 1) + f[:, 1]; j = np.minimum(np.searchsorted(key[o], fk), len(key) - 1); m = key[o][j] == fk; d.rest[m] += a[o][j[m]]
def near(d, g): return .0036 * ss((.20 - height(g)) / .05)          # room for what the light collider leaves out: padding, seams, creases of the shoe, and the sock
def hems(x, g, tag):
    for s in (1, -1):
        e = np.concatenate([g.wid[g.eid(n + ("_l" if s > 0 else "_r"), "hem")] for n in ("front", "back")]); l = shoes.to_local(x[e], s); l = l[np.argsort(l[:, 1])]; k = len(l) // 8; print("  %s hem %s: behind z %.3f at y %.3f, front z %.3f at y %.3f, lowest %.3f" % (tag, "L" if s > 0 else "R", l[:k, 2].mean(), l[:k, 1].mean(), l[-k:, 2].mean(), l[-k:, 1].mean(), l[:, 2].min()))
def standing(d, wr, kw, steps, frames, settle):
    """from the A-pose into stance.py's pose, then hang"""
    n = stance.turns()          # fingers too: the left ones rest against the thigh
    for s in range(1, steps + 1): wr.flat = s / steps; wr.to({k: (a, v * s / steps) for k, (a, v) in n.items()}, 1, frames, **kw)
    d.run(settle, wr.sdf, **wr.pins(), **dict(kw, damping=2.5, gravity=9.81)); d.report("stand", wr.sdf); return d.x.copy()

if __name__ == "__main__":
    do = sys.argv[1:] or ["all"]; t0 = time.time(); P = pose(); man = Mannequin(boots=0); lay = layers(P); kw = dict(gravity=9.81, damping=4, thickness=.0035, friction=.35, self_dist=.0065, max_push=.003)
    if "a" in do or "all" in do:
        g = make(.0100, P); d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = On(d, man, P, SDF, lay); sdf = wr.field(P); d.clear(sdf)
        for k in (30, 200, 2000): d.pk = np.full(len(g.pairs), float(k)); d.run(8, sdf, gravity=0, damping=6, thickness=.004, friction=.1, max_speed=1.5, max_push=.002)
        w = d.weld(); wr.d = w; w.run(20, sdf, gravity=1, damping=5, thickness=.004, friction=.5, max_push=.002); wr.hold = TOP(g); print("  waist z %.3f girth %.3f" % (w.x[wr.hold, 2].mean(), sum(arclen(w.x[g.wid[g.eid(n, "waist")]])[-1] for n in g.P))); w.report("sewn", sdf)
        w.run(24, sdf, **wr.pins(), **kw); hems(w.x, g, "sewn"); wr.W = man.cloth_weights(w.x, P, w.T, 20)
        if "quick" not in do:
            w.run(10, sdf, **wr.pins(), **kw); x0, r0 = w.x.copy(), w.rest.copy(); soft = dict(kw, plastic=8, yield_angle=.12, friction=.45, gravity=7)
            wr.to(dict(LeftUpLeg=((1, .12, 0), -74), LeftLeg=(X, 104), RightUpLeg=((1, -.05, 0), -58), RightLeg=(X, 84)), 8, 4, **soft); w.report("squat", wr.sdf); wr.to(dict(LeftUpLeg=(X, 18), LeftLeg=(X, 34), RightUpLeg=(X, -38), RightLeg=(X, 26)), 7, 4, **soft); w.report("stride", wr.sdf); wr.to({}, 5, 4, **soft); ankles(w, g, x0, r0)
        w.run(40, sdf, **wr.pins(), **dict(kw, damping=2.5)); w.report("A-pose", sdf); hems(w.x, g, "A"); A = w.x.copy(); rest = w.rest.copy(); wr.W = man.cloth_weights(w.x, P, w.T, 20); st = standing(w, wr, kw, 4, 5, 24); hems(st, g, "stand"); w.x[:] = A; w.rest = rest; w.save(HERE + "/cache/trousers_a.npz", stand=st, **extra(g)); print("coarse %.1fs" % (time.time() - t0), flush=True)
    if "fine" in do or "all" in do:
        g = make(.0100, P); q = np.load(HERE + "/cache/trousers_a.npz"); x = g.subdivide(q["co"], kit.f64(q["rest"]), q["quads"]); f = Drape(g, True, x); wr = On(f, man, P, SDF, lay); wr.hold = TOP(g); sdf = wr.field(P); kw.update(self_dist=.0034, thickness=.0033, substeps=50); f.gap = near(f, g); f.run(14, sdf, **wr.pins(), **kw); x0 = f.x.copy(); f.report("fine", sdf)
        v = g.uv[:, 1]; crumple(g, f, .0013, .072, 3, .30 + .55 * np.exp(-((v + KN) / .20) ** 2) + .6 * np.exp(-((v - .03) / .09) ** 2)); remember(g, f); r0 = f.rest.copy(); soft = dict(kw, plastic=5, yield_angle=.08, gravity=7, substeps=30)
        wr.to(dict(LeftUpLeg=(X, -34), LeftLeg=(X, 52), RightUpLeg=(X, -24), RightLeg=(X, 42)), 3, 4, **soft); wr.to({}, 3, 4, **soft); ankles(f, g, x0, r0); f.report("fine wear", wr.sdf); f.run(24, wr.sdf, **wr.pins(), **dict(kw, damping=2.5)); f.report("A-pose", wr.sdf); hems(f.x, g, "A"); f.save(HERE + "/cache/trousers.npz", **extra(g)); print("fine %.1fs" % (time.time() - t0), flush=True)
    if "stand" in do or "all" in do:
        g, f = reload(P); A = f.x.copy(); rest = f.rest.copy(); wr = On(f, man, P, SDF, lay); wr.hold = TOP(g); kw.update(self_dist=.0034, thickness=.0033, substeps=50); f.gap = near(f, g); st = standing(f, wr, kw, 4, 5, 26); hems(st, g, "stand"); f.x[:] = A; f.rest = rest; f.save(HERE + "/cache/trousers.npz", stand=st, **extra(g)); print("standing %.1fs" % (time.time() - t0))
