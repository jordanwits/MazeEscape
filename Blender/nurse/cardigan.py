"""Old knitted cardigan, worn open over the scrub top: dropped shoulders, sleeves a little too long, ribbed cuffs, hem and front band as pieces of their own, sagging patch pockets and bagged-out elbows.
python cardigan.py [sew] [wear] [fine] [stand]   one step after the other; without a name: all four. The state between two steps lies in cache/cardigan_state_*.pkl. Needs cache/top.npz and the trousers.
Result: cache/cardigan.npz = tailor.Drape.save + stand + the outlines of the patch pockets (patch_pocket_l in the coordinates of "front_l", patch_pocket_r in those of "front_r", metres).
Pieces: front_l, front_r, back, sleeve_l, sleeve_r in plain knit; ribbed: rib_l, rib_r, rib_b (hem), cuff_l, cuff_r (ribs run along v), band (one 3 cm strip from the left hem round the neck to the right hem, u along it; edge "free" is the open edge)."""
import os, sys, subprocess
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
from top import *

KNIT = dict(rho=.42, ku=420, kv=600, ks=60, B=8.5e-5)
RIB = dict(rho=.46, ku=260, kv=900, ks=70, B=9.0e-5)
BAND = dict(rho=.60, ku=900, kv=500, ks=110, B=2.2e-4)
L, W, VA, TIP, NK, CF, VN = .634, .270, .353, (.243, .574), .098, .050, .363         # length to the neck point (without the hem rib), half back, underarm height, shoulder tip, half neck, front edge, where the V starts
SL, SA, SW, SH, CW, CH = .500, .412, .177, .120, .086, .066                      # sleeve without cuff, underarm height, half bicep, half width above the cuff, half cuff, cuff height
DIP = .016                                                                       # the front corners have stretched under the weight of the pockets
SPARE = .032                                                                     # so much of the sleeve is longer than her arm
RH, RW, BW = .060, .950, .030                                                    # hem rib height and take-up, band width
OPEN, OPEN_NECK = .128, .104                                                     # how far the front edges are from the middle, at the hem and near the neck; the band covers 3 cm of it
POCKET = [(.082, .030), (.092, .022), (.215, .020), (.227, .029), (.226, .110), (.224, .192), (.190, .186), (.150, .183), (.112, .186), (.080, .191), (.081, .110)]
BOX = dict(h=.0068, rc=.007, lo=[-.68, -.44, .76], hi=[.68, .34, 1.72])

def patterns():
    side = line((W, 0), (W, VA)); arm = spline((W, VA), (.254, VA + .026), (.241, VA + .080), (.2375, VA + .150), TIP); sh = line(TIP, (NK, L))
    nf = spline((NK, L), (.092, L - .060), (.070, L - .165), (CF, VN)); nb = spline((NK, L), (.066, L - .016), (0, L - .023), (-.066, L - .016), (-NK, L))
    F = Piece("front_l", [("hem", spline((CF, -DIP), (.12, -DIP * .8), (.21, -DIP * .15), (W, 0))), ("side", side), ("arm", arm), ("sh", sh), ("neck", nf), ("cf", line((CF, VN), (CF, -DIP)))], KNIT)
    B = Piece("back", [("hem", line((-W, 0), (W, 0))), ("side_r", side), ("arm_r", arm), ("sh_r", sh), ("neck", nb), ("sh_l", m(sh)), ("arm_l", m(arm)), ("side_l", m(side))], KNIT); return F, B
def spare(place):
    """the spare length of the sleeve starts out in soft uneven folds above the cuff and leaves the elbow smooth; place(q, more) puts the points of a sleeve down, more: metres further out from the arm"""
    def go(q): v = q[:, 1]; k = np.clip(v / .17, 0, 1); d = SPARE * (1 - k) ** 1.3 * (v < .17); return place(np.c_[q[:, 0], np.where(v < 0, v + SPARE, v + d)], .009 * ss((.17 - v) / .06) * ss((v + .01) / .03) * np.sin(v * 118 + q[:, 0] * 5))
    return go
def rib(name, a, b, h): return Piece(name, [("bottom", line((a, 0), (b, 0))), ("right", line((b, 0), (b, h))), ("top", line((b, h), (a, h))), ("left", line((a, h), (a, 0)))], RIB)

def opened(place, w=W, cf=CF):
    """her left front, pulled open: its edge starts well away from the middle"""
    def go(q, dv=0.):
        v = q[:, 1] + dv; f = ss((v - VN + .04) / (L - VN + .04)); o = OPEN * (1 - f) + cf * f; return place(np.c_[o + (q[:, 0] - cf) * (w - o) / (w - cf), q[:, 1]])
    return go
def flip(place): return lambda q: place(q * (-1, 1)) * (-1, 1, 1)

def band(g):
    """the strip along both front edges and round the neck, placed standing on the seam it is sewn to"""
    run = [("rib_l", "rib_l", "left", 1.), ("cf_l", "front_l", "cf", 1.012), ("neck_l", "front_l", "neck", .985), ("neck_b", "back", "neck", .93), ("neck_r", "front_r", "neck", .985), ("cf_r", "front_r", "cf", 1.012), ("rib_r", "rib_r", "left", 1.)]
    pts, us, ed, u = [], [], [], 0.
    for n, p, e, k in run: c = resample(g.P[p].edge(e)[::-1], 60); x = g.place[p](c); l = arclen(c) * k; pts.append(x); us.append(u + l); ed.append((n, line((u, 0), (u + l[-1], 0)))); u += l[-1]
    N, U = np.concatenate(pts), np.concatenate(us); U = U + np.arange(len(U)) * 1e-9
    for _ in range(12): N[1:-1] = (N[:-2] + 2 * N[1:-1] + N[2:]) / 4
    p = Piece("band", ed + [("end_r", line((u, 0), (u, BW))), ("free", line((u, BW), (0, BW))), ("end_l", line((0, BW), (0, 0)))], BAND)
    def place(q):
        at = lambda s: np.stack([np.interp(np.clip(s, 0, u), U, N[:, k]) for k in range(3)], 1); s = q[:, 0]; b = at(s); t = at(s + .012) - at(s - .012); t /= np.linalg.norm(t, axis=1, keepdims=True); o = b - (0, -.02, 0); o[:, 2] = 0; o -= t * (o * t).sum(1, keepdims=True); o /= np.linalg.norm(o, axis=1, keepdims=True); return b + np.cross(o, t) * q[:, 1:2] + o * .002
    g.add(p, place); [g.sew("band." + n, "%s.%s" % (q, e)) for n, q, e, _ in run]

def bags(g):
    """the pockets are double cloth that has been pulled out by keys and scissors, the elbows are worn into a bulge"""
    c = g.uv[g.tri].mean(1); tp = g.pid[g.tri[:, 0]]
    for n, sg in (("front_l", 1), ("front_r", -1)):
        i = (tp == g.names.index(n)) & inside(np.array(POCKET), c * (sg, 1)); q = c[i] * (sg, 1); f = ss((.205 - q[:, 1]) / .10) * ss((q[:, 0] - .078) / .035) * ss((.230 - q[:, 0]) / .035); g.mat["rho"][i] *= 2.1; g.mat["B"][i] *= 2.0; g.mat["su"][i] = 1 + .055 * f; g.mat["sv"][i] = 1 + .045 * f
    for n, sg in (("sleeve_l", 1), ("sleeve_r", -1)): i = tp == g.names.index(n); q = c[i] * (sg, 1); f = np.exp(-((q[:, 1] - .262) / .055) ** 2 - ((q[:, 0] - .06) / .080) ** 2); g.mat["su"][i] = 1 + .045 * f; g.mat["sv"][i] = 1 + .055 * f
    return g

def make(h, P):
    g = Garment(h); F, B = patterns(); K = dict(L=L, W=W, z0=1.612, a=.224, b=.166, yc=-.026, bend=.40); fr = lambda sd: opened(torso_place(True, fold=.012, seed=sd, **K)); g.add(F, fr(9)); g.add(F.mirror("front_r"), flip(fr(23))); g.add(B, torso_place(False, fold=.022, seed=9, **K))
    S = sleeve_pattern(SL, SA, SW, SH, KNIT); hw = lambda v: np.interp(v, [0, .05, SA * .45, SA], [SH * .85, SH, SH + (SW - SH) * .45, SW]); st = (.234, .013, 1.463); hc = lambda v: np.full(len(v), CW * 1.12)
    for nm, sd in (("sleeve_l", 1), ("sleeve_r", -1)): g.add(S if sd > 0 else S.mirror(nm), spare(sleeve_place(P, sd, SL, SA, hw, .006, start=st)))
    R = rib("rib_l", CF, CF + (W - CF) * RW, RH); lo = opened(torso_place(True, v0=-RH, **{**K, "W": W}), CF + (W - CF) * RW); g.add(R, lambda q: lo(q, -RH)); g.add(R.mirror("rib_r"), flip(lambda q: lo(q, -RH))); g.add(rib("rib_b", -W * RW, W * RW, RH), torso_place(False, v0=-RH, **{**K, "W": W * RW}))
    c = rib("cuff_l", -CW, CW, CH); g.add(c, sleeve_place(P, 1, SL, SA, hc, v0=SPARE - CH, start=st)); g.add(c.mirror("cuff_r"), sleeve_place(P, -1, SL, SA, hc, v0=SPARE - CH, start=st)); band(g)
    for s in "lr":
        f, n = "front_%s." % s, "sleeve_%s." % s; g.sew(f + "side", "back.side_" + s); g.sew(f + "sh", "back.sh_" + s); g.sew(f + "arm", n + "cap_f"); g.sew("back.arm_" + s, n + "cap_b"); g.sew(n + "under_f", n + "under_b"); g.sew(f + "hem", "rib_%s.top" % s); g.sew(n + "hem", "cuff_%s.top" % s); g.sew("cuff_%s.left" % s, "cuff_%s.right" % s)
        for e in (f + "arm", "back.arm_" + s, f + "sh", "back.sh_" + s, f + "side", "back.side_" + s): g.stiffen(e, 2.5, .009); g.pucker(e, .985, .010)
    g.sew("back.hem", "rib_b.top"); g.sew("rib_l.right", "rib_b.left"); g.sew("rib_r.right", "rib_b.right"); return bags(g.build())

def edges(g):
    """welded ids of both front edges (seam between panel and band), their height on the pattern, and the side"""
    o = []
    for s, sd in (("l", 1), ("r", -1)): e = np.r_[g.eid("front_" + s, "cf"), g.eid("rib_" + s, "left")]; v = np.r_[g.uv[g.eid("front_" + s, "cf"), 1], g.uv[g.eid("rib_" + s, "left"), 1] - RH]; o.append(np.c_[g.wid[e], v, np.full(len(e), sd)])
    o = np.concatenate(o); return o[np.unique(o[:, 0], return_index=True)[1]]
def held(g, x, sdf, k=1.):
    """where the front edges should hang: nearly straight down, the left one a little further out"""
    e = edges(g); i = e[:, 0].astype(int); t = x[i].copy(); f = np.clip((e[:, 1] + RH) / (VN + RH), 0, 1); c = t[:, 0].copy(); t[:, 0] = e[:, 2] * (OPEN + (OPEN_NECK - OPEN) * f + .006 * np.sin(e[:, 1] * 10 + e[:, 2]) + .006 * (e[:, 2] > 0)); t[:, 0] = c + (t[:, 0] - c) * k
    for _ in range(12): d, n = sdf(t, True); t += n * np.maximum(.007 - d, 0)[:, None]
    return i, t

GAP = (.012, .006)          # body panels and sleeves on their own side of the arm
# little friction for a moment: the spare length of the sleeves slides down and gathers above the cuffs instead of standing on the elbow
KW = dict(damping=4, thickness=.0045, friction=.45, self_dist=.0066, max_push=.003, gravity=8)
def sew(h, P, man, lay):
    g = make(h, P); print("pieces", {p.name: len(p.uv) for p in g.P.values()}); d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = Dress(d, man, P, BOX, lay); sdf = wr.field(P); d.clear(sdf); ce = np.concatenate([g.eid("front_" + s, "cf") for s in "lr"]); tg = d.x[ce].copy()
    for k in (20, 100, 600, 3000): d.pk = np.full(len(g.pairs), float(k)); d.run(12, sdf, ce, tg, tg, np.full(len(ce), 40.), gravity=0, damping=6, thickness=.0045, friction=.05, max_speed=1.5, max_push=.002)
    print("    seam gap max %.1f mm" % (np.linalg.norm(d.x[g.pairs[:, 0]] - d.x[g.pairs[:, 1]], axis=1).max() * 1e3)); w = d.weld(); i, t = held(g, w.x, sdf); k0 = dict(KW, gravity=4, self_dist=0.); w.run(36, sdf, i, w.x[i].copy(), t, np.full(len(i), 60.), **k0); [unsnag(w, sdf) and w.run(16, sdf, i, t, t, np.full(len(i), 40.), **k0) for _ in range(4)]; w.run(70, sdf, i, t, t, np.full(len(i), 40.), **dict(KW, friction=.12, gravity=9.81)); w.run(30, sdf, i, t, t, np.full(len(i), 25.), **KW); w.report("sewn", sdf); return g, w

if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); todo = [a for a in sys.argv[1:] if a in ("sew", "wear", "fine", "stand")] or ["sew", "wear", "fine", "stand"]; lay = trousers(man) + [layer(man, "top")]; C = HERE + "/cache/cardigan_state_%s.pkl"
    if "sew" in todo: g, w = sew(.0105, P, man, lay); keep(C % "sew", g, w)
    if "wear" in todo:
        q = back(C % "sew"); g, w = q["g"], q["d"]; wr = Dress(w, man, P, BOX, lay); wr.hold = edges(g)[:, 0].astype(int); wr.hold_k = 15.; kw = dict(KW, plastic=3, yield_angle=.20, friction=.15); T = {}; [T.update(arm_turn(s, flex=34 if s > 0 else 26, fwd=12 if s > 0 else 17)) for s in (1, -1)]; T["Spine1"] = ((0, 0, 1), -8); wr.to(T, 8, 5, **kw); w.report("arms bent", wr.sdf)
        T = {}; [T.update(arm_turn(s, flex=16, raise_=-19)) for s in (1, -1)]; wr.to(T, 8, 5, **kw); w.report("arms down", wr.sdf); wr.to({}, 6, 5, **kw); i, t = held(g, w.x, wr.sdf); w.run(50, wr.sdf, i, t, t, np.full(len(i), 30.), **dict(kw, plastic=0, gravity=9.81, friction=.12)); w.run(30, wr.sdf, i, t, t, np.full(len(i), 12.), **dict(KW, gravity=9.81, damping=2.5)); w.report("worn", wr.sdf); keep(C % "wear", g, w)
    if "fine" in todo:
        q = back(C % "wear"); g, w = q["g"], q["d"]; crumple(g, w, .0026, .110, 7); x = g.subdivide(w.x, w.rest, w.B); f = Drape(bags(g), True, x); wr = Dress(f, man, P, BOX, lay); sdf = wr.field(P); i, t = held(g, f.x, sdf); kw = dict(KW, self_dist=.0036, thickness=.0045, gravity=9.81); f.run(26, sdf, i, t, t, np.full(len(i), 6.), **kw); kw["damping"] = 2.5; f.run(20, sdf, i, t, t, np.full(len(i), 3.), **kw); f.report("fine", sdf); keep(C % "fine", g, f)
    if "stand" in todo:
        q = back(C % "wear"); g, w = q["g"], q["d"]; crumple(g, w, .0026, .110, 7); wr = Dress(w, man, P, BOX, lay); wr.arm_gap = GAP; wr.hold = edges(g)[:, 0].astype(int); wr.hold_k = 6.; kw = dict(KW, plastic=2, yield_angle=.20, gravity=9.81, friction=.25); wr.stand(26, 2, **kw); i, t = held(g, w.x, wr.sdf); wr.settle(12, 4, i, t, t, np.full(len(i), 6.), **dict(kw, plastic=0, damping=2.5)); w.report("stand coarse", wr.sdf); x = g.subdivide(w.x, w.rest, w.B)
        r = back(C % "fine"); gf, a = r["g"], r["d"]; f = Drape(gf, True, x); f.rest = a.rest.copy(); wr.d = f; i, t = held(gf, f.x, wr.sdf); kw = dict(KW, self_dist=.0036, gravity=9.81); wr.settle(8, 4, i, t, t, np.full(len(i), 3.), **kw); wr.settle(8, 4, i, t, t, np.full(len(i), 3.), **dict(kw, damping=3)); f.report("stand", wr.sdf)
        a.save(HERE + "/cache/cardigan.npz", stand=f.x, patch_pocket_l=np.array(POCKET), patch_pocket_r=np.array(POCKET) * (-1, 1))
    print("%s: %.1fs" % (" ".join(todo), time.time() - t0))
