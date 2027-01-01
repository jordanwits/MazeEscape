"""Old padded body warmer, worn open over the flannel shirt; its front edges follow the round of the belly. One layer is cut, sewn and draped first; then wadding pushes a larger shell up between the rows of quilting, and it gets a lining, a rolled rim and zip tapes.
python vest.py [sew] [fine] [stand] [puff] [join]   one step after the other; without a name: all. The state between two steps lies in cache/vest_state_*.pkl. Needs cache/shirt.npz (or shirt_a.npz) and cache/jeans.npz.
Result: cache/vest.npz = the format of tailor.Drape.save + stand, a closed thick thing, and cache/final/vest_zip.npz = metal teeth and slider. Pieces: front_l, front_r, back, collar = the shell; lin_* = the lining, same pattern coordinates;
rim_0.. = the rolled edge all round in pieces of half a metre (u along, v from shell to lining); zip_l, zip_r = the zip tapes, folded round their edge (u across, v along). front_r is front_l mirrored (u < 0).
quilt|piece|n: the rows of quilting as lines on the pattern; patch_hand_l/r: welts of the hand pockets; tear|front_l|0: middle of the tear. Edges for the painter: front_l.front, front_r.front, *.hem, *.arm, collar.top, rim_*.hem_a/b; front_zip_l, front_zip_r = zip_l.zip, zip_r.zip: pattern points along the teeth."""
import os, sys, subprocess
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
from shirt import *

PAD = dict(rho=.45, ku=4500, kv=4500, ks=420, B=5.5e-4)
VA, L, NK, TIP = .292, .660, .122, (.206, .616)                  # underarm height, neck point, half neck, shoulder tip (ends at the joint, the green sleeve starts there)
WF, WB, CF, NDROP = .304, .300, .052, .098                        # half widths (front from the middle), front edge, front neck drop
HF, HB = .296, .292                                              # at the hem
CH = .052                                                        # collar
ZB = 1.268                                                       # height of the underarm line on him
OPEN = ([-.02, .10, .24, .40, .562], [.158, .160, .152, .122, .100])          # how far the front edges hang from the middle, by height on the pattern
ROW0, ROW = .034, .0850                                          # hem tunnel, distance of the rows
POCKET_V = np.array([(.140, .070), (.164, .062), (.214, .206), (.190, .214)])          # slanted welt
TEAR = (.135, .332)
BOX = dict(h=.0068, rc=.006, lo=[-.46, -.42, .86], hi=[.46, .28, 1.74])
def rows(top): return np.arange(ROW0, top, ROW)
def patterns(h):
    sd = lambda w, b: spline((b, 0), ((w + b) / 2, VA * .5), (w, VA)); arm = lambda w, x: spline((w, VA), (w - .045, VA + .010), (x + .026, VA + .050), (x, VA + .125), (x - .002, VA + .215), TIP); sh = line(TIP, (NK, L))
    nf = spline((NK, L), (NK - .006, L - .040), (.092, L - .078), (CF, L - NDROP)); nb = spline((NK, L), (.082, L - .018), (0, L - .027), (-.082, L - .018), (-NK, L)); hem = spline((CF, -.012), (.16, -.012), (.235, -.004), (HF, 0))
    F = Piece("front_l", [("hem", hem), ("side", sd(WF, HF)), ("arm", arm(WF, .186)), ("sh", sh), ("neck", nf), ("front", line((CF, L - NDROP), (CF, -.012)))], PAD)
    B = Piece("back", [("hem", line((-HB, 0), (HB, 0))), ("side_r", sd(WB, HB)), ("arm_r", arm(WB, .196)), ("sh_r", sh), ("neck", nb), ("sh_l", m(sh)), ("arm_l", m(arm(WB, .196))), ("side_l", m(sd(WB, HB)))], PAD)
    LINES.clear(); n = lambda a, b: int(abs(b - a) / h) + 1; LINES["front_l"] = [np.c_[np.linspace(CF, .36, n(CF, .36)), np.full(n(CF, .36), v)] for v in rows(L - .02)]; LINES["front_r"] = [q * (-1, 1) for q in LINES["front_l"]]; LINES["back"] = [np.c_[np.linspace(-.35, .35, n(-.35, .35)), np.full(n(-.35, .35), v)] for v in rows(L - .04)]; return F, B

def place(T, front, grow=.030):
    """flat piece -> round the trunk outside the shirt. The fronts start already open and hang straight down from the belly"""
    def go(q):
        u, v = q.T; x = u if front else -u; o = np.interp(v, *OPEN)
        if front: a = np.clip((u - CF) / (WF - CF), 0, 1); zz = np.interp(ZB - (VA - v), T.Z, T.a[:, 0]); f = np.clip(o / zz, 0, .6); f = f + (1 - f) * a; z = ZB - (VA - v) * .97; zr = np.maximum(z, 1.10 - .10 * ss((f - .6) / .4))
        else: f = -np.where(u < 0, -1, 1) * (2 - np.clip(np.abs(u) / WB, 0, 1)); z = ZB - (VA - v) * .97; zr = np.maximum(z, .985)
        j = v < VA; g = np.interp(np.abs(f), [0, .7, 1, 1.4, 2], [grow, grow, grow, grow + .006, grow]); p = T.at(f, zr); p = p + T.out(f, zr) * g[:, None]; p[:, 2] = z
        k = np.clip((v - VA) / (L - VA), 0, 1); th = k * np.pi / 2; zb = np.full(len(q), ZB); e = T.at(f, zb) + T.out(f, zb) * g[:, None]; xo = np.where(front, np.maximum(x, 0) * .55 + .45 * np.interp(np.abs(x), [CF, WF], [.100, .30]), x) if front else x; yt = .018; up = np.c_[e[:, 0] * (1 - k) + (xo * (1 - k) + x * k) * k, yt + (e[:, 1] - yt) * np.cos(th) ** .75, ZB + (ZS(x) + .020 - ZB) * np.sin(th) ** .9]; p[~j] = up[~j]; return p
    return go
def flip(f): return lambda q: f(q * (-1, 1)) * (-1, 1, 1)
def collar(g):
    """the stand-up collar, a strip on the neckline; it leans outward, more towards the open ends"""
    run = [("neck_l", "front_l", .985), ("neck_b", "back", .965), ("neck_r", "front_r", .985)]; pts, us, ed, u = [], [], [], 0.
    for n, p, k in run: c = resample(g.P[p].edge("neck")[::-1], 60); x = g.place[p](c); l = arclen(c) * k; pts.append(x); us.append(u + l); ed.append((n, line((u, 0), (u + l[-1], 0)))); u += l[-1]
    N, U = np.concatenate(pts), np.concatenate(us); U = U + np.arange(len(U)) * 1e-9
    for _ in range(10): N[1:-1] = (N[:-2] + 2 * N[1:-1] + N[2:]) / 4
    a = spline((u, 0), (u - .002, CH * .6), (u - .010, CH)); p = Piece("collar", ed + [("end_r", a), ("top", line((u - .010, CH), (.010, CH))), ("end_l", a[::-1] * (-1, 1) + (u, 0))], dict(PAD, B=9e-4)); lean = ([0, .16, .34, .5, .66, .84, 1], [.88, .74, .46, .26, .46, .74, .88])
    N_ = np.stack([np.interp(np.linspace(0, u, 241), U, N[:, k]) for k in range(3)], 1); f = strip_place(N_, u, 1., ([0, 1], [0, 0]), lean); g.add(p, lambda q: f(q)); [g.sew("collar." + n, p_ + ".neck") for n, p_, _ in run]
def elastic(g):
    """the hem at the back is gathered on a rubber band, the front edges are doubled"""
    c = g.uv[g.tri].mean(1); tp = g.pid[g.tri[:, 0]]; i = tp == g.names.index("back"); g.mat["su"][i] = 1 - .17 * ss((ROW0 + .010 - c[i, 1]) / .012) * ss((HB - .03 - np.abs(c[i, 0])) / .05); return g
def make(h, P, T):
    g = Garment(h); F, B = patterns(h); g.add(F, place(T, True)); g.add(F.mirror("front_r"), flip(place(T, True))); g.add(B, place(T, False)); collar(g)
    for s in "lr":
        f = "front_%s." % s; g.sew(f + "side", "back.side_" + s); g.sew(f + "sh", "back.sh_" + s)
        for e in (f + "side", "back.side_" + s, f + "sh", "back.sh_" + s): g.pucker(e, .985, .012)
        for e in (f + "arm", "back.arm_" + s): g.stiffen(e, 2, .012); g.pucker(e, .975, .012)
        g.stiffen(f + "front", 3.5, .022); g.stiffen(f + "hem", 2, .02)
    return elastic(g.build())

class Over(Dress):
    """the vest over shirt and jeans"""
    def part(self): return np.ones(self.d.g.nw, int)
def edges(g):
    o = []
    for n, s in (("front_l", 1), ("front_r", -1)): e = g.eid(n, "front"); o.append(np.c_[g.wid[e], g.uv[e, 1], np.full(len(e), s)])
    return np.concatenate(o)
def hung(g, man, x, k, sdf):
    """where the open front edges hang: apart as in OPEN, resting on the belly and following its round, a little freer at the hem"""
    e = edges(g); i = e[:, 0].astype(int); t = x[i].copy(); t[:, 0] = e[:, 2] * (np.interp(e[:, 1], *OPEN) + .005 * np.sin(e[:, 1] * 11 + 1.5 * e[:, 2]) + .005 * (e[:, 2] > 0)); far = np.interp(e[:, 1], [0, .06, .14, .30, .45, .56], [.024, .017, .010, .008, .009, .012])
    for _ in range(25): d, n = sdf(t, True); t[:, 1:] += n[:, 1:] * np.where(d < .0075, .0075 - d, np.maximum(far - d, -.006))[:, None]
    return i, Bind(man, pose(), t), k
def arms_free(T):
    """at the flanks, where his arms swing, the vest stays close: 22 mm at most for this layer, the padding comes on top; it does not stand off his back either"""
    def lim(g):
        o = np.full(len(g.uv), 9.)
        for i, n in enumerate(g.names[:3]): k = g.pid == i; u, v = g.uv[k].T; back_ = n == "back"; a = (np.abs(u) - .17) / .09 if back_ else (np.abs(u) - .15) / .09; o[k] = np.where((v < VA + .01) & ((a > 0) | back_), .033 - .011 * ss(a), 9.)
        return o
    return lim
def under(man):
    n = "shirt" if os.path.exists(HERE + "/cache/shirt.npz") else "shirt_a"; j = [q for q in ("jeans", "jeans_a") if os.path.exists(HERE + "/cache/%s.npz" % q)][:1]; print("  over", n, *j); return [layer(man, q) for q in [n] + j]
KV = dict(damping=4, thickness=.0046, friction=.40, self_dist=.0066, max_push=.003, gravity=8)
def over(d, man, P, T, lay): wr = Over(d, man, P, BOX, lay); wr.bound = [belt_proxy(man, T)]; wr.limit = arms_free(T); return wr
def sew(h, P, man, T, lay):
    g = make(h, P, T); print("pieces", {p.name: len(p.uv) for p in g.P.values()}); d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = over(d, man, P, T, lay); sdf = wr.sdf = wr.field(P); d.clear(sdf); np.savez(TRY + "v0.npz", co=d.x, tris=g.tri); ce = np.concatenate([g.eid("front_" + s, "front") for s in "lr"]); tg = d.x[ce].copy()
    for k in (20, 100, 600, 3000): d.pk = np.full(len(g.pairs), float(k)); d.run(10, sdf, ce, tg, tg, np.full(len(ce), 40.), gravity=0, damping=6, thickness=.0045, friction=.05, max_speed=1.5, max_push=.002)
    print("    seam gap max %.1f mm" % (np.linalg.norm(d.x[g.pairs[:, 0]] - d.x[g.pairs[:, 1]], axis=1).max() * 1e3)); w = d.weld(); wr = over(w, man, P, T, lay); wr.sdf = sdf; wr.held = hung(g, man, w.x, 50., sdf); kw = dict(KV, gravity=4, friction=.05); wr.settle(8, 4, **kw); [unsnag(w, sdf) and w.run(12, sdf, **wr.pins(), **kw) for _ in range(3)]; wr.settle(16, 4, **dict(KV, friction=.15, gravity=9.81)); wr.held = (*wr.held[:2], 20.); wr.settle(6, 4, **dict(KV, gravity=9.81, damping=2.5)); w.report("vest sewn", sdf); return g, w


# ---------------------------------------------------------------- padding, lining, rim, zip
def lines(g):
    """the rows of quilting per piece, as they are stitched"""
    r = {}
    for n in ("front_l", "front_r", "back"): sg = -1 if n == "front_r" else 1; r[n] = [np.array([((CF if n != "back" else -.36) * sg, v), (.36 * sg, v)]) for v in rows(L - (.02 if n != "back" else .04))]
    w = g.uv[g.pid == g.names.index("collar"), 0].max(); r["collar"] = [np.array([(0, CH * .52), (w, CH * .52)])]; return r
def near(q, l):
    """distance of pattern points to a polyline"""
    return cKDTree(resample(np.asarray(l, float), max(8, int(arclen(np.asarray(l, float))[-1] / .001)))).query(q)[0]
def welt(n, q):
    """distance to the edge of the hand pocket on a front, and what lies inside it"""
    if n[:5] != "front": return np.full(len(q), 9.), np.zeros(len(q), bool)
    p = POCKET_V * (1 if n[-1] == "l" else -1, 1); return near(q, np.r_[p, p[:1]]), inside(p, q)
def loft(g):
    """per welded point: how high the wadding lifts the shell, and how hard it is held there. Zero along the quilting and the seams, full in between, uneven like wadding that has shifted; thin at the flanks where the arms swing"""
    H, K, D = np.full(g.nw, 9.), np.zeros(g.nw), np.full(g.nw, 9.); ln = lines(g)
    for i, n in enumerate(g.names):
        k = np.nonzero(g.pid == i)[0]; q = g.uv[k]; u, v = q.T; free = ("front", "hem", "arm", "arm_r", "arm_l", "top", "end_r", "end_l"); ed = [e for e in g.P[n].eidx if not e.startswith("neck") or n != "collar"]; seam = np.min([near(q, l) for l in ln[n]] + [near(q, g.uv[g.eid(n, e)]) for e in g.P[n].eidx if e not in free], 0); edge = np.min([near(q, g.uv[g.eid(n, e)]) for e in ed if e in free], 0)
        w_, in_ = welt(n, q)
        if n[:5] == "front": seam = np.where(w_ < .005, np.maximum(seam, .006), seam)          # no row of quilting runs over the pocket
        half = .013 if n == "collar" else ROW / 2; t = np.clip(np.minimum(seam, edge + .001) / half, 0, 1); lump = noise3(np.c_[u / .085, v / .070, np.full(len(u), 3.7 * i)], 31) + .5 * noise3(np.c_[u / .035, v / .035, np.full(len(u), 3.7 * i)], 32)
        top = .0068 if n == "collar" else .0142 * (1 - .50 * ss((np.abs(u) - .165) / .065) * ss((VA + .05 - v) / .06)) * (1 - .30 * ss((v - .52) / .08)); h = top * (1 - (1 - t) ** 2.8) * np.clip(1 + .30 * lump, .6, 1.25); roll = .0024 * (1 - ss((edge - .002) / .0055)); h = np.maximum(h, roll); st = (seam < .0012) | (edge < .0006)
        h = np.where(in_, .0078, np.where(w_ < .0045, .0032, np.where(w_ < .016, np.minimum(h, .0032 + (w_ - .0045) * .8), h))); k_ = np.where(st, 900., np.where(in_ | (w_ < .0045), 4., .40))          # the hand pocket: a flat strip on top, sewn down round its edge
        w = g.wid[k]; np.minimum.at(H, w, h + .0006); np.maximum.at(K, w, k_); np.minimum.at(D, w, np.minimum(seam, edge))
    return H, K, D
def shell_cloth(g, X):
    """the shell is cut larger than the lining: as large as the padded shape, plus 2 % along the rise and 6 % along the stitching, which gathers into small wrinkles"""
    d = g.dminv; p = X[g.wid[g.tri]]; a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; lu = np.linalg.norm(a * d[:, :1] + b * d[:, 2:3], axis=1); lv = np.linalg.norm(a * d[:, 1:2] + b * d[:, 3:4], axis=1); n = g.nw; T_ = g.wid[g.tri]; c = np.maximum(np.bincount(T_.ravel(), minlength=n), 1)
    for _ in range(2): lu, lv = [(np.bincount(T_.ravel(), np.repeat(l, 3), n) / c)[T_].mean(1) for l in (lu, lv)]
    c = g.uv[g.tri].mean(1); tp = g.pid[g.tri[:, 0]]; ex = np.ones(len(c))
    for i, n_ in enumerate(g.names): i = tp == i; w_, in_ = welt(n_, c[i]); ex[i] = np.where(in_, 0, ss((w_ - .006) / .025))
    g.mat["su"], g.mat["sv"] = lu * (1 + .065 * ex), lv * (1 + .020 * ex); g.mat["B"] = np.full(len(T_), 2.0e-6); g.mat["rho"] = np.full(len(T_), .20); g.mat["ku"] = g.mat["kv"] = np.full(len(T_), 1500.); g.mat["ks"] = np.full(len(T_), 40.); return g
def soft_normals(x, t, it=6):
    import scipy.sparse as sp
    n = kit.vertex_normals(x, t); e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(x), len(x))); A.data[:] = 1; A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    for _ in range(it): n = .4 * n + .6 * (A @ n)
    return n / np.linalg.norm(n, axis=1, keepdims=True)
def puff(g, base, sdf, H, K, first=None):
    """the wadding pushes the shell off the lining until it is as thick as loft() says; the stitching holds it down"""
    t = g.wid[g.tri]; n = soft_normals(base, t); room = np.clip(sdf(base + n * H[:, None]) - .0030, -.010, 0); up = np.maximum(H + room, .0008); X = base + n * up[:, None]          # a sleeve that lies on the vest presses it flat
    if first is None: shell_cloth(g, X)
    d = Drape(g, True, base + n * (up * .8)[:, None] if first is None else base + np.einsum("nij,nj->ni", first[0], first[1])); d.rest[:] = 0; i = np.arange(len(X)); own = np.zeros((g.nw, 2)); own[g.wid] = g.uv; d.x += n * (.0012 * noise3(np.c_[own / .009, 0 * own[:, 0]], 77) * (K < 100) * (first is None))[:, None]; kw = dict(damping=6, thickness=.0020, friction=.2, self_dist=.0030, max_push=.002, max_speed=1.2)
    for f, gr in ((14, 2.), (22, 6.), (10, 6.)): d.run(f, sdf, i, X, X, K, gravity=gr, **kw)
    h = ((d.x - base) * n).sum(1); low = np.maximum(.0010 - h, 0); d.x += n * low[:, None]; d.report("puffed", sdf); print("    padding mm", np.percentile(h * 1e3, [1, 25, 50, 75, 99]).round(1)); return d.x, n
def frames_of(g, x, n):
    """a small coordinate system on every point (across the pattern, along it, away), to carry the first pose's wrinkles into the second"""
    t = g.wid[g.tri]; d = g.dminv; e = (x[t[:, 1]] - x[t[:, 0]]) * d[:, :1] + (x[t[:, 2]] - x[t[:, 0]]) * d[:, 2:3]; own = np.full(g.nw, 99); np.minimum.at(own, g.wid, g.pid); o = np.zeros_like(x); tp = g.pid[g.tri[:, 0]]
    for k in range(3): i = own[t[:, k]] == tp; np.add.at(o, t[i, k], e[i])
    o -= n * (o * n).sum(1, keepdims=True); o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9); return np.stack([o, np.cross(n, o), n], 2)
def loops(t):
    """the free edges of a mesh as closed rings of points, in the direction of the triangles"""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); k = np.sort(e, 1); _, inv, c = np.unique(k[:, 0].astype(np.int64) * (t.max() + 1) + k[:, 1], return_inverse=True, return_counts=True); nx = dict(e[c[inv.reshape(-1)] == 1].tolist()); r = []
    while nx:
        a = next(iter(nx)); q = [a]
        while (b := nx.pop(q[-1])) != a: q.append(b)
        r.append(np.array(q))
    return r
def join(g, base, shell, sdf):
    """shell, lining, rolled rim and zip tapes become one closed thing in both poses. base, shell, sdf: (A-pose, standing)"""
    t = g.wid[g.tri]; H, _, D = loft(g); lin = []
    for b, s, f in zip(base, shell, sdf): n = soft_normals(b, t); o = np.minimum(.0010 + .0022 * ss(D / .035), f(b) - .0016); l = b - n * np.maximum(o, -.0010)[:, None]; gap = ((s - l) * n).sum(1); s += n * np.maximum(.0022 - gap, 0)[:, None]; lin.append(l)
    S = Sheet(g, *shell); I = Sheet(g, *lin); I.pt = I.pt[:, [0, 2, 1]]; I.names = ["lin_" + n for n in I.names]; I.edge = {("lin_" + a, b): v for (a, b), v in I.edge.items()}; nw = g.nw; S.add(I); k = 0; zone = {}
    for q in loops(t):
        o = np.r_[q, q[0]]; row = [o]; P2 = []
        for c in (S.co, S.stand):          # half a circle from the shell round to the lining
            a, b = c[o], c[o + nw]; m_ = (a + b) / 2; h = (a - b) / 2; r = np.linalg.norm(h, axis=1, keepdims=True); tg = np.roll(a[:-1], -1, 0) - np.roll(a[:-1], 1, 0); tg = np.concatenate([tg, tg[:1]]); w = np.cross(tg, h); w /= np.linalg.norm(w, axis=1, keepdims=True); P2.append([m_ + h * np.cos(p) + w * r * 1.15 * np.sin(p) for p in (np.pi / 4, np.pi / 2, np.pi * 3 / 4)])
        for a, b in zip(*P2): i = S.points(a[:-1], b[:-1]); row.append(np.r_[i, i[0]])
        R = np.stack(row + [o + nw]); l = arclen(S.co[o]); v = np.r_[0, np.cumsum([.0018] * 4)]; zone.update({int(a): R[2, j] for j, a in enumerate(q)})
        cut = np.linspace(0, len(o) - 1, int(np.ceil(l[-1] / .55)) + 1).round().astype(int)
        for a, b in zip(cut[:-1], cut[1:]):
            s = slice(a, b + 1); uv = np.stack([np.c_[l[s] - l[a], np.full(b + 1 - a, y)] for y in v]); m0 = len(S.pt); S.strip("rim_%d" % k, R[:, s], uv); n_ = "rim_%d" % k; S.edge[(n_, "hem_a")], S.edge[(n_, "hem_b")] = S.edge.pop((n_, "a")), S.edge.pop((n_, "b")); S.pt[m0:] = S.pt[m0:][:, [0, 2, 1]]; k += 1
    Z = {}
    for s in "lr":          # the zip tape sits in the rolled front edge and stands 9 mm out of it, folded round its own edge
        e = g.wid[g.eid("front_" + s, "front")]; c = g.wid[g.eid("collar", "end_" + s)]; e = e if g.uv[g.eid("front_" + s, "front")][0, 1] < .1 else e[::-1]; c = c if np.linalg.norm(base[0][c[0]] - base[0][e[-1]]) < .004 else c[::-1]; e = np.r_[e, c[1:-1]]; r = []
        for x, l, nn in ((S.co, lin[0], 0), (S.stand, lin[1], 1)):
            m_ = x[[zone[int(i)] for i in e]]; o = m_ - (x[e] + x[e + nw]) / 2; m_, o = soft(m_, 3), soft(o, 6); o /= np.linalg.norm(o, axis=1, keepdims=True); tg = np.gradient(m_, axis=0); n = np.cross(tg, o); n /= np.linalg.norm(n, axis=1, keepdims=True); n *= np.sign((n * (x[e] - x[e + nw])).sum(1))[:, None]; r.append([m_ + o * a + n * b for a, b in ((-.0012, .0005), (.0045, .0006), (.0092, .0004), (.0092, -.0004), (.0045, -.0006), (-.0012, -.0005))]); Z[s, nn] = (m_ + o * .0092, tg / np.linalg.norm(tg, axis=1, keepdims=True), o, n)
        R = np.stack([S.points(a, b) for a, b in zip(*r)]); l = arclen(S.co[R[2]]); uv = np.stack([np.c_[np.full(len(e), y), l] for y in (0, .0057, .0104, .0112, .0159, .0216)]); a, b, c_ = (S.co[R[0, 5]], S.co[R[0, 6]], S.co[R[1, 5]]); f = np.cross(b - a, c_ - a) @ Z[s, 0][3][5] < 0; m0 = len(S.pt); S.strip("zip_" + s, R, uv); S.pt[m0:] = S.pt[m0:][:, [0, 2, 1]] if f else S.pt[m0:]; n_ = "zip_" + s; S.edge[(n_, "zip")] = S.edge[(n_, "a")] + 2 * len(e); S.edge[(n_, "side_a")], S.edge[(n_, "side_b")] = S.edge.pop((n_, "a")), S.edge.pop((n_, "b"))
    return S, Z
def teeth(Z):
    """metal teeth along both tapes, the slider hangs at the bottom of his left side"""
    C, W, T_, K = [], [], [], []; o = 0; B = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float); Q = np.array([(0, 1, 3), (0, 3, 2), (4, 7, 5), (4, 6, 7), (0, 5, 1), (0, 4, 5), (2, 3, 7), (2, 7, 6), (1, 5, 7), (1, 7, 3), (0, 2, 6), (0, 6, 4)])
    def put(s, at, size, shift, col):
        nonlocal o
        for nn, out in ((0, C), (1, W)):
            p, tg, ox, n = Z[s, nn]; l = arclen(p); f = lambda a: np.array([np.interp(at, l, a[:, k]) for k in range(3)]); u = lambda v: v / np.linalg.norm(v); x = u(f(ox)); y = u(np.cross(u(f(n)), x)); z = np.cross(x, y); b = (B * np.array(size) * np.where(B[:, :1] > 0, (1, .72, .72), 1.) + shift); out.append(f(p) + b[:, :1] * x + b[:, 1:2] * y + b[:, 2:] * z)
        T_.append(Q + o); o += 8; K.append(np.tile(col, (8, 1)))
    rng = np.random.default_rng(3)
    for s in "lr":
        for a in np.arange(.006 + (.0021 if s == "l" else 0), arclen(Z[s, 0][0])[-1] - .003, .0042): put(s, a, (.0026, .0012, .0012), (0, 0, 0), np.array((.30, .27, .21)) * rng.uniform(.7, 1.1))
    put("l", .020, (.0044, .0070, .0034), (.0006, 0, 0), (.20, .18, .14)); put("l", .010, (.0024, .0120, .0007), (.0006, -.006, .0046), (.24, .21, .16)); co, t = np.concatenate(C), np.concatenate(T_).astype(np.int32); c = co[t[:12]]; v = np.einsum("ij,ij->i", c[:, 0] - co[:8].mean(0), np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])).sum(); t = t if v > 0 else t[:, ::-1]
    v = t.ravel(); f = lambda q: q[v].astype(np.float32); nr = lambda q: np.repeat(unit(np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])), 3, 0).astype(np.float32); st = np.concatenate(W); np.savez(HERE + "/cache/final/vest_zip.npz", co=f(co), stand=f(st), nrm=nr(co), nrm_stand=nr(st), tris=np.arange(len(v), dtype=np.int32).reshape(-1, 3), col=f(np.concatenate(K)), kind="hard", rough=.38, metal=.9); print("  zip: %d triangles" % len(t))
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

STEPS_V = ("sew", "fine", "stand", "puff", "join"); CR = [(.0030, .120, 5), (.0007, .045, 2)]
if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); T = Trunk(man); todo = [a for a in sys.argv[1:] if a in STEPS_V] or STEPS_V; C = HERE + "/cache/vest_state_%s.pkl"; lay = under(man)
    if "sew" in todo: g, w = sew(.0108, P, man, T, lay); keep(C % "sew", g, w); w.save(TRY + "vsewn.npz")
    fine = dict(KV, self_dist=.0036, gravity=9.81)
    if "fine" in todo:
        q = back(C % "sew"); g, w = q["g"], q["d"]; crumple(g, w, *CR[0]); x = g.subdivide(w.x, w.rest, w.B); elastic(g); f = Drape(g, True, x); crumple(g, f, *CR[1]); wr = over(f, man, P, T, lay); wr.sdf = wr.field(P); wr.held = hung(g, man, f.x, 6., wr.sdf); wr.settle(6, 4, **fine); wr.settle(4, 4, **dict(fine, damping=2.5)); wr.squeeze(.35, VA + .04); f.clear(wr.sdf, .0036, 8); f.report("vest fine", wr.sdf); keep(C % "fine", g, f); f.save(TRY + "vfine.npz")
    if "stand" in todo:
        q = back(C % "sew"); g, w = q["g"], q["d"]; crumple(g, w, *CR[0]); wr = over(w, man, P, T, lay); wr.sdf = wr.field(P); wr.held = hung(g, man, w.x, 20., wr.sdf); wr.arm_gap = (.018, .006); kw = dict(KV, gravity=9.81); wr.stand(20, 3, **kw); wr.settle(12, 4, **kw); w.report("stand coarse", wr.sdf); w.save(TRY + "vstand_c.npz"); x = g.subdivide(w.x, w.rest, w.B)
        r = back(C % "fine"); gf, a = r["g"], r["d"]; f = Drape(gf, True, x); f.rest = a.rest.copy(); wr.d = f; wr.far = None; wr.held = hung(gf, man, a.x, 6., over(a, man, P, T, lay).field(P)); wr.settle(6, 4, **fine); wr.settle(5, 4, **dict(fine, damping=3)); wr.squeeze(.35, VA + .04); f.clear(wr.sdf, .0036, 8); f.report("vest stand", wr.sdf); keep(C % "stand", gf, a, stand=f.x); np.savez(TRY + "vstand.npz", co=f.x, tris=f.T)
    if set(todo) & {"puff", "join"}: q = back(C % "stand"); g, a, b = q["g"], q["d"].x, q["stand"]; wr = over(q["d"], man, P, T, lay); kw = dict(BOX, h=.0050, rc=.004); wr.kw = kw; fa = wr.field(P); wr.aim, wr.f = True, 1.; fs = wr.field(stance.pose())
    if "puff" in todo: H, K, _ = loft(g); xa, na = puff(g, a, fa, H, K); t = g.wid[g.tri]; fr = frames_of(g, a, na); d = np.einsum("nji,nj->ni", fr, xa - a); ns = soft_normals(b, t); xs, _ = puff(g, b, fs, H, K, (frames_of(g, b, ns), d)); pickle.dump((xa, xs), open(C % "puff", "wb")); np.savez(TRY + "vpuff.npz", co=xa, stand=xs, tris=t); np.savez(TRY + "vpuff_s.npz", co=xs, tris=t)
    if "join" in todo:
        xa, xs = back(C % "puff"); S, Z = join(g, (a, b), [xa.copy(), xs.copy()], (fa, fs)); teeth(Z); ln = lines(g); kw = {"quilt|%s%s|%d" % (p, n, k): l for n, r in ln.items() for k, l in enumerate(r) for p in ("", "lin_")}; pk = {"patch_hand_" + s: POCKET_V * ((1, 1) if s == "l" else (-1, 1)) for s in "lr"}
        S.save(HERE + "/cache/vest.npz", **kw, **pk, on_hand_l="front_l", on_hand_r="front_r", **{"tear|front_l|0": np.array([TEAR]), "front_zip_l": S.edge[("zip_l", "zip")], "front_zip_r": S.edge[("zip_r", "zip")]}); np.savez(TRY + "vest_s.npz", co=S.stand, tris=S.wid[S.pt]); print("  vest.npz: %d points, %d triangles, pieces %s" % (len(S.co), len(S.pt), S.names))
    print("%s: %.1fs" % (" ".join(todo), time.time() - t0))
