"""Duck-canvas work jacket, worn open over the hoodie. The corduroy collar is a second garment sewn to the settled neckline."""
from tailor import *
import hoodie as H

DUCK = dict(rho=.50, ku=7000, kv=7000, ks=650, B=3.0e-4)
CORD = dict(rho=.55, ku=5000, kv=5000, ks=600, B=4.5e-4)
L, W, VA, TIP, NK = .668, .312, .362, (.248, .614), .098
CF = .020                                                  # front edge sits this far past the centre line
SL, SA, SW, SH = .562, .446, .236, .128
HX = .304

def patterns():
    side = spline((HX, 0), (.307, .15), (W, VA)); arm = np.concatenate([spline((W, VA), (.276, .378), (.251, .428), (.2425, .500), (.2440, .565), TIP)]); sh = line(TIP, (NK, L)); m = lambda p: p[::-1] * (-1, 1)
    nf = spline((NK, L), (.088, L - .045), (.052, L - .084), (.010, L - .096), (-CF, L - .097)); nb = spline((NK, L), (.065, L - .017), (0, L - .023), (-.065, L - .017), (-NK, L))
    F = Piece("front_l", [("hem", line((-CF, 0), (HX, 0))), ("side", side), ("arm", arm), ("sh", sh), ("neck", nf), ("cf", line((-CF, L - .097), (-CF, 0)))], DUCK)
    B = Piece("back", [("hem", line((-HX, 0), (HX, 0))), ("side_r", side), ("arm_r", arm), ("sh_r", sh), ("neck", nb), ("sh_l", m(sh)), ("arm_l", m(arm)), ("side_l", m(side))], DUCK); return F, B

# pockets and flaps in the front panel's own coordinates (u from the centre line towards the side seam)
POCKETS = dict(chest=[(.070, .392), (.196, .392), (.196, .505), (.070, .505)], hand=[(.044, .040), (.226, .040), (.226, .225), (.044, .225)])

def front_place(side):
    base = H.torso_place(True, L=L, W=W, z0=1.612, a=.245, b=.190, yc=-.016, bend=.42)
    def go(q):
        u = q[:, 0]; f = np.clip((q[:, 1] - .42) / (L - .42), 0, 1); open_ = .120 * (1 - f) + .035 * f; v = np.c_[(open_ + (u + CF) * (W - open_) / (W + CF) - CF * f * 0) * side, q[:, 1]]; return base(v)
    return go

def make(h, P):
    g = Garment(h); F, B = patterns(); g.add(F, front_place(1)); m = F.mirror("front_r"); fl = front_place(-1); g.add(m, lambda q: fl(q * (-1, 1))); g.add(B, H.torso_place(False, L=L, W=W, z0=1.612, a=.245, b=.185, yc=-.012, bend=.42))
    S = H.sleeve_pattern(SL, SA, SW, SH, DUCK); hw = lambda v: np.interp(v, [0, SA * .45, SA], [SH, SH + (SW - SH) * .42, SW]); st = (.222, .008, 1.515); g.add(S, H.sleeve_place(P, 1, SL, SA, hw, .004, start=st)); g.add(S.mirror("sleeve_r"), H.sleeve_place(P, -1, SL, SA, hw, .004, start=st))
    for s in "lr":
        f = "front_%s." % s; g.sew(f + "side", "back.side_" + s); g.sew(f + "sh", "back.sh_" + s); g.sew(f + "arm", "sleeve_%s.cap_f" % s); g.sew("back.arm_" + s, "sleeve_%s.cap_b" % s); g.sew("sleeve_%s.under_f" % s, "sleeve_%s.under_b" % s)
        for e, k, w, pk in (("side", 3, .010, .965), ("arm", 3, .010, .965), ("sh", 3, .010, .975), ("hem", 5, .024, .962), ("cf", 4, .040, .985), ("neck", 14, .022, .985)): g.stiffen(f + e, k, w); g.pucker(f + e, pk, min(w, .014), .045)
        for e, k, w, pk in (("side_" + s, 3, .010, .965), ("arm_" + s, 3, .010, .965), ("sh_" + s, 3, .010, .975)): g.stiffen("back." + e, k, w); g.pucker("back." + e, pk, w, .045)
        n = "sleeve_%s." % s; g.stiffen(n + "hem", 5, .045); g.pucker(n + "hem", .955, .030, .04)
        for e in ("under_f", "under_b"): g.stiffen(n + e, 3, .010); g.pucker(n + e, .955, .012, .04)
        for e in ("cap_f", "cap_b"): g.stiffen(n + e, 2.5, .010); g.pucker(n + e, .97, .012, .04)
    g.stiffen("back.hem", 5, .024); g.pucker("back.hem", .962, .014, .045); g.stiffen("back.neck", 14, .022); g.build(); patch_stiff(g); return g

def patch_stiff(g):
    """cloth under the patch pockets is doubled"""
    c = g.uv[g.tri].mean(1); tp = g.pid[g.tri[:, 0]]
    for s, sg in (("front_l", 1), ("front_r", -1)):
        i = tp == g.names.index(s); q = c * (sg, 1)
        for p in POCKETS.values(): p = np.array(p); m = i & (q > p.min(0)).all(1) & (q < p.max(0)).all(1); g.mat["B"][m] *= 2.2; g.mat["ks"][m] *= 1.6

def front_edges(g):
    """welded ids and pattern height of both front edges, with the side they are on"""
    out = []
    for n, sd in (("front_l", 1), ("front_r", -1)): e = g.eid(n, "cf"); out.append(np.c_[g.wid[e], g.uv[e, 1], np.full(len(e), sd)])
    return np.concatenate(out)

def hold_open(g, d, sdf, top=.052, low=.108):
    e = front_edges(g); i = e[:, 0].astype(int); t = d.x[i].copy(); f = np.clip(e[:, 1] / (L - .1), 0, 1); wav = .006 * np.sin(e[:, 1] * 11 + e[:, 2]); t[:, 0] = e[:, 2] * (low + (top - low) * f ** 1.4 + wav + .006 * (e[:, 2] < 0)); 
    for _ in range(12): dd, n = sdf(t, True); t += n * np.maximum(.007 - dd, 0)[:, None]
    return i, t

def press(g, d, width=.075):
    """iron the front edges flat again: forget creases set near them"""
    for n in ("front_l", "front_r"):
        m = np.zeros(g.nw, bool); i = np.nonzero(g.pid == g.names.index(n))[0]; dd = cKDTree(resample(g.P[n].edge("cf"), 300)).query(g.uv[i])[0]; m[g.wid[i[dd < width]]] = True; h = m[d.B].all(1); d.rest[h] = 0

def iron(g, d, i, t, width=.10):
    """replace a strip along each front edge by the smoothest sheet between the edge's new place and the rest of the panel"""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    n = g.nw; e = np.concatenate([d.T[:, [0, 1]], d.T[:, [1, 2]], d.T[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A.data[:] = 1; Lp = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    free = np.zeros(n, bool)
    for q in ("front_l", "front_r"): k = np.nonzero(g.pid == g.names.index(q))[0]; dd = cKDTree(resample(g.P[q].edge("cf"), 300)).query(g.uv[k])[0]; free[g.wid[k[dd < width]]] = True
    for q in ("front_l", "front_r"): free[g.wid[g.eid(q, "neck")]] = False
    d.x[i] = t; free[i] = False; f = np.nonzero(free)[0]; c = np.nonzero(~free)[0]; d.x[f] = np.stack([sl.spsolve(Lp[f][:, f].tocsc(), -(Lp[f][:, c] @ d.x[c, k])) for k in range(3)], 1)

def finish(g, w, wr, man, P, lay, fine, kw, t0):
    kw = dict(kw, plastic=0, gravity=9.81, damping=2.5); wr.layers = fine; sdf = wr.field(P); crumple(g, w, .0044, .085, 11); crumple(g, w, .0020, .046, 4); press(g, w); w.clear(sdf, .002, 20); i, t = hold_open(g, w, sdf, .058, .112); iron(g, w, i, t); w.clear(sdf, .004, 30); w.run(24, sdf, i, w.x[i].copy(), t, np.full(len(i), 120.), **dict(kw, gravity=0, self_dist=0.0)); w.run(40, sdf, i, t, t, np.full(len(i), 30.), **kw); w.report("rest", sdf); w.save(HERE + "/cache/jacket_a.npz"); print("coarse %.1fs" % (time.time() - t0), flush=True)
    x = g.subdivide(w.x, w.rest, w.B); patch_stiff(g); f = Drape(g, True, x); crumple(g, f, .0012, .034, 21); wr.d = f; wr.W = man.cloth_weights(f.x, P, f.T, 24); kw.update(self_dist=.0037, plastic=8, yield_angle=.05, thickness=.0045, damping=4); i, t = hold_open(g, f, sdf, .058, .112); wr.hold = i; wr.hold_k = 15.; f.run(8, sdf, i, t, t, np.full(len(i), 15.), **kw)
    T = {}; [T.update(H.arm_turn(q, flex=34 if q > 0 else 44, fwd=10)) for q in (1, -1)]; wr.layers = lay; wr.to(T, 4, 4, **kw); wr.to({}, 4, 4, **kw); f.report("fine wear", wr.sdf); kw.update(plastic=0); f.clear(sdf, .002, 20); press(g, f); i, t = hold_open(g, f, sdf, .058, .112); f.run(24, sdf, i, t, t, np.full(len(i), 12.), **kw); f.report("fine", sdf); f.save(HERE + "/cache/jacket.npz"); print("total %.1fs" % (time.time() - t0))

if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); load = lambda n: (lambda q: (q["co"], q["tris"], man.cloth_weights(q["co"], P, q["tris"], 10), P))(np.load(HERE + "/cache/%s.npz" % n)); lay = [load("jeans_a"), load("hoodie_a")]; fine = [load("jeans2"), load("hoodie2")]
    g = make(.0110, P)
    if "finish" in sys.argv:
        q = np.load(HERE + "/cache/jacket_w.npz"); w = Drape(g, True, q["co"]); w.rest = kit.f64(q["rest"]).copy(); wr = Wear(w, man, P, dict(h=.0068, rc=.008, lo=[-.66, -.44, .82], hi=[.66, .36, 1.72]), lay); finish(g, w, wr, man, P, lay, fine, dict(thickness=.0045, friction=.45, self_dist=.0070, max_push=.003, plastic=0, yield_angle=.07), t0); sys.exit()
    print("pieces", {p.name: len(p.uv) for p in g.P.values()}); d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = Wear(d, man, P, dict(h=.0068, rc=.008, lo=[-.66, -.44, .82], hi=[.66, .36, 1.72]), lay); sdf = wr.field(P); print("  field %.1fs" % (time.time() - t0)); np.savez(HERE + "/cache/k0.npz", co=d.x, tris=g.tri); d.clear(sdf)
    ce = np.concatenate([g.eid("front_l", "cf"), g.eid("front_r", "cf")]); tg = d.x[ce].copy()
    for k in (20, 100, 600, 3000): d.pk = np.full(len(g.pairs), float(k)); d.run(10, sdf, ce, tg, tg, np.full(len(ce), 40.), gravity=0, damping=6, thickness=.0045, friction=.05, max_speed=1.5, max_push=.002)
    gp = np.linalg.norm(d.x[g.pairs[:, 0]] - d.x[g.pairs[:, 1]], axis=1); d.report("sewn", sdf); print("    seam gap max %.1f mm" % (gp.max() * 1e3)); w = d.weld(); wr.d = w; kw = dict(gravity=6, damping=4, thickness=.0045, friction=.40, self_dist=.0070, max_push=.003); i, t = hold_open(g, w, sdf); a = w.x[i].copy(); w.run(24, sdf, i, a, t, np.full(len(i), 80.), **kw); w.run(24, sdf, i, t, t, np.full(len(i), 40.), **kw); w.report("welded", sdf); w.save(HERE + "/cache/jacket_a.npz")
    if "quick" in sys.argv: sys.exit()
    wr.hold = i; wr.hold_k = 25.; wr.layers = lay; wr.W = man.cloth_weights(w.x, P, w.T, 24); kw.update(plastic=16, yield_angle=.07, friction=.45); T = {}; [T.update(H.arm_turn(q, flex=84 if q > 0 else 92, fwd=30 if q > 0 else 22)) for q in (1, -1)]; T["Spine"] = ((1, 0, 0), 16); T["Spine1"] = ((0, 0, 1), -13)
    wr.to(T, 7, 5, **kw); w.report("arms bent", wr.sdf); T = {}; [T.update(H.arm_turn(q, flex=36, raise_=-19 if q > 0 else -22)) for q in (1, -1)]; T["Spine1"] = ((0, 1, 0), 10); T["Spine2"] = ((0, 0, 1), 10); wr.to(T, 7, 5, **kw); w.report("arms down", wr.sdf)
    wr.to({}, 5, 5, **kw); w.report("stand", wr.sdf); w.save(HERE + "/cache/jacket_w.npz"); finish(g, w, wr, man, P, lay, fine, kw, t0); sys.exit()

