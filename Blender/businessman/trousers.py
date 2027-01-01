"""Suit trousers, slept in: flat front, straight leg, one soft break over the shoe. Each leg is a front and a back panel; pattern x runs from the side seam (0) to the crotch, v = 0 at the crotch line. The waistband is a strip
of its own (u from the front middle round his left side, v 0 at its upper edge) lying on the slanted belt line; five belt loops are laid over it and over the belt.
    python trousers.py sew | wear | a | fine | finewear | stand | loops | all          every step takes half a minute to two minutes and leaves its state in $SUIT_SCRATCH/trousers for the next one
sew, wear, a: coarse cache/trousers_a.npz (co, stand).  fine, finewear: cache/trousers.npz, twice as dense (its first vertices are those of the coarse one).  stand: the finished cloth worn into the standing pose.  loops: adds the belt loops.
The pressed crease down the middle of every panel is a bend in the rest shape (pressed()), the baggy knees are cloth that has grown there (BAG). The shoes are taken from cache/shoes_a.npz; as long as that is missing the mannequin gets thick feet."""
import os, sys, subprocess
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
from tailor import *
from scipy.spatial import ConvexHull
import stance

WOOL = dict(rho=.27, ku=3600, kv=3600, ks=240, B=5.5e-5)
ZC = .826          # height of the crotch line: the seat hangs a little
HF, HB, RF, RS, RB = .254, .271, .176, .183, .214          # quarter hips front/back; crotch line to the lower edge of the waistband in front, at the side, behind
IN, KN, SF, SB, OUT = .785, .303, .025, .025, .104          # inseam, knee below the crotch, how far the hem rises in front, how far it drops behind, how far the leg is cut slanting outwards (he stands with his feet apart)
CF, CB, KF, KB, FF, FB = .048, .120, .1090, .1210, .0965, .1085          # crotch points; half widths of front and back at the knee (46 cm round) and at the hem (41 cm round)
XF, XB = (HF + CF) / 2 - .004, (HB + CB) / 2 - .012          # the grain line, where the crease is pressed
BAND, OFF = .038, .0050          # waistband: height, distance from the skin (the shirt lies in between)
FRONT, BACK = (-.162, 1.035), (.083, 1.055)          # the belt line (y, z)
SDF = dict(h=.0055, rc=.004, lo=[-.40, -.34, -.03], hi=[.40, .28, 1.12]); X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1); S_ = os.environ.get("SUIT_SCRATCH", HERE + "/cache/steps") + "/trousers"
# what the texture shows, drawn on the unmirrored panels (x from the side seam); where a line lies outside the panel there is a seam instead
FLY = [(HF - .040, .066), (HF - .036, .044), (HF - .024, .031), (HF - .004, .027), (HF + .030, .027), (HF + .030, RF + .030), (HF - .040, RF + .030)]
SLANT = [(.050, RF + .030), (.047, RF), (.003, RF - .160), (-.030, RF - .166), (-.030, RS + .030)]          # front pocket: the slanted opening from the waistband to the side seam
WELT = [(.072, .1400), (.206, .1585), (.2075, .1475), (.0735, .1290)]          # back pocket: a narrow welt
BAG, DOME = .060, .021          # how much the cloth has grown over the knees, and how far it bulges there
# folds the cloth remembers, on the unmirrored panels: middle (x from the side seam, v), slant in degrees, half length, height, half width. Each leg has its own
FOLDS = dict(front_l=[(.212, .030, 30, .080, .0060, .012), (.196, -.016, 14, .090, .0060, .013), (.205, -.064, -10, .060, .0040, .012), (.090, -.215, -26, .060, .0040, .013), (.190, -.400, 16, .060, .0055, .014), (.105, -.450, -20, .055, .0040, .013), (.165, -.125, -34, .065, .0042, .010), (.110, -.165, 20, .050, .0032, .009)],
             front_r=[(.206, .036, 34, .085, .0065, .013), (.200, -.012, 18, .075, .0050, .012), (.190, -.060, -6, .065, .0045, .013), (.170, -.205, 30, .055, .0040, .013), (.120, -.385, -14, .065, .0060, .015), (.175, -.455, 20, .050, .0035, .013), (.095, -.110, 36, .060, .0040, .010), (.185, -.155, -18, .055, .0036, .009)],
             back_l=[(.215, -.018, -36, .095, .0070, .016), (.150, -.120, 22, .070, .0045, .014), (.200, -.262, 15, .070, .0075, .011), (.130, -.300, -17, .065, .0075, .010), (.190, -.338, -8, .060, .0060, .011), (.110, -.380, 20, .050, .0040, .012)],
             back_r=[(.228, -.026, -42, .100, .0070, .016), (.175, -.135, -18, .065, .0045, .014), (.145, -.258, -12, .075, .0075, .011), (.205, -.292, 20, .060, .0070, .010), (.140, -.330, 9, .065, .0065, .011), (.195, -.392, -22, .050, .0040, .012)])

# ---------------------------------------------------------------- the waistband on its line
def band(man, P, n=600):
    """(k, n, 3): rings from the upper to the lower edge, from the front middle round his left side; length of the upper ring"""
    x = man.at(P); arm = man.W[:, [i for i, b in enumerate(NAMES) if "Arm" in b or "Hand" in b]].sum(1); t = man.t[(arm < .5)[man.t].all(1)]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); s = (BACK[1] - FRONT[1]) / (BACK[0] - FRONT[0]); p0 = np.array([0, *FRONT]); up = np.array([0, -s, 1]) / np.hypot(1, s); v = np.array([0, 1, s]) / np.hypot(1, s); R = []
    for off in np.linspace(0, BAND * 1.005, 9):
        d = (x - p0) @ up + off; a, b = d[e[:, 0]], d[e[:, 1]]; k = a * b < 0; q = x[e[k, 0]] + (x[e[k, 1]] - x[e[k, 0]]) * (a[k] / (a[k] - b[k]))[:, None]; h = np.c_[q[:, 0], (q - p0) @ v]; h = np.concatenate([h, h * (-1, 1)]); h = h[ConvexHull(h).vertices]; c = (h.min(0) + h.max(0)) / 2; a = np.arctan2(h[:, 0] - c[0], -(h[:, 1] - c[1])) % (2 * np.pi); o = np.argsort(a); h = resample(np.concatenate([h[o], h[o[:1]]]), 720)[:-1]
        for _ in range(60): h = .5 * h + .25 * (np.roll(h, 1, 0) + np.roll(h, -1, 0))
        t = np.roll(h, -1, 0) - np.roll(h, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); h = h + np.c_[t[:, 1], -t[:, 0]] * OFF; i = np.argmin(np.abs(h[:, 0]) + 9 * (h[:, 1] > c[1])); h = resample(np.concatenate([h[i:], h[:i + 1]]), n)[:-1]; f = off / BAND; w = np.exp(-(np.minimum(np.arange(n), n - np.arange(n)) / n / .13) ** 2); h[:, 1] -= .0045 * f * w          # in front the lower edge stands away: the stomach pushes only at the top
        R.append(p0 - up * off + h[:, :1] * (1, 0, 0) + h[:, 1:] * v)
    R = np.array(R); return R, np.linalg.norm(R[0] - np.roll(R[0], 1, 0), axis=1).sum()
def on_band(R, L):
    """pattern of the band -> space"""
    k, n = R.shape[:2]; Q = np.concatenate([R, R[:, :1]], 1)
    def go(q): a = np.clip(q[:, 0] / L, 0, 1) * n; b = np.clip(-q[:, 1] / BAND, 0, 1) * (k - 1); i = np.minimum(a.astype(int), n - 1); j = np.minimum(b.astype(int), k - 2); a, b = (a - i)[:, None], (b - j)[:, None]; return (Q[j, i] * (1 - a) + Q[j, i + 1] * a) * (1 - b) + (Q[j + 1, i] * (1 - a) + Q[j + 1, i + 1] * a) * b
    return go

# ---------------------------------------------------------------- panels
def panels(wf, wb):
    """wf, wb: lengths of the waistband over a front and a back panel; the top edges are cut a little longer"""
    KM = -.5 * (KN + IN); at = lambda x, v: (x + OUT * v, v); hem = lambda a, b, s: spline(a, (a + b) / 2 + (0, s), b, n=32)
    tf, tb = HF - .008 - np.sqrt((wf * 1.010) ** 2 - (RS - RF) ** 2), HB - .024 - np.sqrt((wb * 1.018) ** 2 - (RB - RS) ** 2)
    side_f = spline((tf, RS), (.001, .09), (0, .01), at(.012, -.11), at(XF - KF, -KN), at(XF - (KF + FF) / 2 - .002, KM), at(XF - FF, -IN)); in_f = spline(at(XF + FF, -IN), at(XF + (KF + FF) / 2 + .002, KM), at(XF + KF, -KN), at(HF + CF - .020, -.100), (HF + CF, 0))
    fly = np.concatenate([spline((HF + CF, 0), (HF + .014, .017), (HF - .001, .060), n=24), line((HF - .008, RF))]); waist_f = spline((HF - .008, RF), ((HF + tf) / 2, (RF + RS) / 2 - .002), (tf, RS))
    F = Piece("front_l", [("side", side_f), ("hem", hem(side_f[-1], in_f[0], SF)), ("inseam", in_f), ("rise", fly), ("waist", waist_f)], WOOL)
    side_b = spline((tb, RS), (.001, .09), (0, .01), at(.014, -.11), at(XB - KB, -KN), at(XB - (KB + FB) / 2 - .002, KM), at(XB - FB, -IN)); in_b = spline(at(XB + FB, -IN), at(XB + (KB + FB) / 2 + .002, KM), at(XB + KB, -KN), at(HB + CB - .040, -.100), (HB + CB, -.010))
    seat = np.concatenate([spline((HB + CB, -.010), (HB + .048, .012), (HB + .003, .080), n=24), line((HB - .024, RB))]); waist_b = spline((HB - .024, RB), ((HB + tb) / 2, (RS + RB) / 2 - .001), (tb, RS))
    B = Piece("back_r", [("side", side_b), ("hem", hem(side_b[-1], in_b[0], -SB)), ("inseam", in_b), ("rise", seat), ("waist", waist_b)], WOOL); return F, B
def grain(front, v): """x of the pressed crease at height v of an unmirrored panel"""; return (XF if front else XB) + OUT * np.minimum(v, 0)
def width_at(p, v):
    """left and right pattern edge at height v"""
    o = p.outline; b = np.roll(o, -1, 0); lo = np.full(len(v), 1e9); hi = np.full(len(v), -1e9)
    for a, c in zip(o, b):
        if abs(a[1] - c[1]) < 1e-9: continue
        t = (v - a[1]) / (c[1] - a[1]); m = (t >= -1e-6) & (t <= 1 + 1e-6); x = a[0] + t * (c[0] - a[0]); lo[m] = np.minimum(lo[m], x[m]); hi[m] = np.maximum(hi[m], x[m])
    return lo, hi
def place(p, side, front, P):
    """wrap a panel round its leg, opening out to the pelvis above the crotch. side: +1 = his left"""
    H = {n[10:]: v for n, v in P.heads.items()}; s = "Left" if side > 0 else "Right"
    def go(q):
        u, v = q[:, 0] * p.dirx, q[:, 1]; lo, hi = width_at(p.flat, np.clip(v, -IN + 1e-4, 9)); t = np.clip((u - lo) / np.maximum(hi - lo, 1e-6), 0, 1); z = ZC + v
        hip, kn, an = H[s + "UpLeg"], H[s + "Leg"], H[s + "Foot"]; f = np.clip((hip[2] - z) / (hip[2] - kn[2]), 0, 1); g = np.clip((kn[2] - z) / (kn[2] - an[2]), 0, 1.15)[:, None]; c = hip + (kn - hip) * f[:, None] + (an - kn) * g; c[:, 1] += .020 * ss((.46 - z) / .1) - .012 * ss((z - .58) / .2); toe = ss((.24 - z) / .12); c[:, 1] -= .022 * toe
        R = np.interp(z, [0, .10, .25, .50, .76, 1.1], [.076, .078, .078, .080, .110, .114]); ph = np.pi * (.01 + .98 * t); y = -1 if front else 1; leg = np.c_[c[:, 0] + side * R * np.cos(ph), c[:, 1] + y * R * (1 + .35 * toe) * np.sin(ph), z]
        a, b = .197, .140; cy = np.interp(z, [.84, .92, 1.03], [-.014, -.015, -.036]); ph = np.pi / 2 * np.clip(.01 + .985 * (u - lo) / ((HF if front else HB) - lo), 0, 1.12); pel = np.c_[side * a * np.cos(ph), cy + y * b * np.sin(np.minimum(ph, np.pi - ph)), z]; k = ss((v + .01) / .10)[:, None]; return leg * (1 - k) + pel * k
    return go
FLIP = dict(front_l=True, front_r=False, back_l=False, back_r=True)          # as seen from outside his left front has the side seam on the viewer's right, so it is drawn mirrored
def drawn(name, poly): return np.array(poly, float) * ((-1, 1) if FLIP[name] else (1, 1))
def knee(n, u, v): """0..1 over the kneecap of panel n, each leg a little different"""; l = n[-1] == "l"; r = ((u - grain(True, v) + (.008 if l else -.006)) / .058) ** 2 + ((v + KN + (.004 if l else -.010)) / .070) ** 2; return np.exp(-r ** 1.25)
def make(h, P, man):
    R, L = band(man, P); go = on_band(R, L); g = Garment(h); xs = R[-1]; i = int(np.argmax(xs[:, 0])); q = L * i / len(xs); q = .5 * q + .125 * L; cut = [0, q, L / 2, L - q, L]; F, B = panels(q, L / 2 - q)          # the side seams sit between "widest point" and "a quarter of the way"
    for nm, base, side, front in (("front_l", F, 1, True), ("front_r", F, -1, True), ("back_l", B, 1, False), ("back_r", B, -1, False)):
        p = base.mirror(nm) if FLIP[nm] else Piece(nm, base.edges, base.mat); p.flat = base; p.dirx = -1 if FLIP[nm] else 1; g.add(p, place(p, side, front, P)); y = np.r_[np.arange(-IN + (SF + .002 if front else -SB + .002), 0, h * .92), np.arange(0, .14 if front else .07, h * .92)]; LINES[nm] = [np.c_[(grain(front, y + j % 2 * h * .46) + j * h * .87) * p.dirx, y + j % 2 * h * .46] for j in (0, -1, 1, -2, 2)]          # even rows of points beside the crease, or it folds in teeth
    low = [("bottom_" + n, line((a, -BAND), (b, -BAND))) for n, a, b in zip(("front_l", "back_l", "back_r", "front_r"), cut[:-1], cut[1:])]; g.add(Piece("band", low + [("end", line((L, -BAND), (L, 0))), ("top", line((L, 0), (0, 0))), ("start", line((0, 0), (0, -BAND)))], dict(WOOL, B=8e-4)), go); g.go, g.L, g.cut = go, L, cut
    for s in "lr": g.sew("front_%s.side" % s, "back_%s.side" % s); g.sew("front_%s.inseam" % s, "back_%s.inseam" % s)
    g.sew("front_l.rise", "front_r.rise"); g.sew("back_l.rise", "back_r.rise"); g.sew("band.start", "band.end"); [g.sew(n + ".waist", "band.bottom_" + n) for n in FLIP]
    for n in FLIP: g.pucker(n + ".side", .988, .008); g.pucker(n + ".inseam", .982, .010); g.pucker(n + ".hem", .985, .012, .05); g.stiffen(n + ".hem", 3.5, .032); g.stiffen(n + ".side", 2.5, .008); g.stiffen(n + ".inseam", 3, .009); g.stiffen(n + ".rise", 3.5, .009)
    c = g._cloth
    def cloth():          # the pockets are more layers of cloth; over the knees (and a little in the seat) it has grown
        c(); cen = g.uv[g.tri].mean(1); pid = g.pid[g.tri[:, 0]]; grow = np.ones(len(cen))
        for n in FLIP:
            k = pid == g.names.index(n); u, v = cen[k, 0] * g.P[n].dirx, cen[k, 1]; fr = n[0] == "f"; kn = knee(n, u, v); grow[k] += BAG * kn if fr else .016 * np.exp(-((u - .15) / .09) ** 2 - ((v - .03) / .07) ** 2); m = k & inside(drawn(n, SLANT if fr else WELT), cen); g.mat["B"][m] *= 2.5; g.mat["rho"][m] *= 1.6
            g.mat["B"][k] *= 1 + 2.5 * kn * fr
        g.e = g.e * grow[:, None, None]; g.area = g.area * grow ** 2; g.dminv = np.linalg.inv(g.e).reshape(-1, 4)
    g._cloth = cloth; return g.build()

# ---------------------------------------------------------------- what the cloth remembers
def flat_bends(g, d, eta):
    """bend angles of the pattern when it is given the heights eta, in the order of the sewn cloth's hinges; which hinges have one"""
    B = kit.bend_quads(g.tri); a = kit.bend_angles(B, np.c_[g.uv, eta]); e = np.sort(g.wid[B[:, :2]], 1); key = e[:, 0].astype(np.int64) * (g.nw + 1) + e[:, 1]; o = np.argsort(key); f = np.sort(d.B[:, :2], 1); fk = f[:, 0].astype(np.int64) * (g.nw + 1) + f[:, 1]; j = np.minimum(np.searchsorted(key[o], fk), len(key) - 1); return a[o][j], key[o][j] == fk
def crease(g):
    """how strong the pressed crease still is (0..1) for every point of the pattern, and its distance from the grain line"""
    k, r = np.zeros(len(g.uv)), np.full(len(g.uv), 1.)
    for i, n in enumerate(g.names):
        if n not in FLIP: continue
        m = g.pid == i; u, v = g.uv[m, 0] * g.P[n].dirx, g.uv[m, 1]; fr = n[0] == "f"; r[m] = np.abs(u - grain(fr, v)); w = ss(((.14 if fr else .05) - v) / (.13 if fr else .17)) * (1 - (.97 if fr else .90) * np.exp(-((v + KN + (.005 if fr else .0)) / (.088 if fr else .070)) ** 4)) * (1 - .35 * ss((.05 - v - IN) / .04)); k[m] = w * np.clip(.84 + .30 * noise3(np.c_[v / .085, np.full(len(v), 3.1 * i), 0 * v], 8), .45, 1)
    return k, r
def pressed(g, d, angle=88, hard=4., r0=None):
    """the crease as a bend of the rest shape along the grain line, in place of whatever was there; r0: the cloth right beside it goes back to this"""
    k, r = crease(g); a, m = flat_bends(g, d, -r * np.tan(np.radians(angle * k) / 2)); on = np.zeros(g.nw, bool); on[g.wid[r < 2e-4]] = True; m &= on[d.B[:, :2]].all(1)
    if r0 is not None: i = on[d.B].any(1); d.rest[i] = r0[i]
    d.rest[m] = a[m]
    if not getattr(d, "hard", False): d.kb[m] *= hard; d.hard = True
    return m
def bags(g, d):
    """the knees stay pushed forward"""
    eta = np.zeros(len(g.uv))
    for n in ("front_l", "front_r"): m = g.pid == g.names.index(n); eta[m] = DOME * knee(n, g.uv[m, 0] * g.P[n].dirx, g.uv[m, 1])
    a, m = flat_bends(g, d, eta); d.rest[m] += a[m]
def calm(g, d, r0, most=.55, it=3):
    """sitting leaves a few sharp points where folds meet: no crease deeper than `most`, and the spikes smoothed out"""
    import scipy.sparse as sp
    d.rest[:] = r0 + np.clip(d.rest - r0, -most, most); e = np.concatenate([d.T[:, [0, 1]], d.T[:, [1, 2]], d.T[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (g.nw, g.nw)); A.data[:] = 1; A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    for _ in range(it): d.x[:] = .5 * d.x + .5 * (A @ d.x)
def remember(g, d, k=1.):
    """the folds above go into the rest shape"""
    eta = np.zeros(len(g.uv))
    for i, n in enumerate(g.names):
        if n not in FOLDS: continue
        m = g.pid == i; v = g.uv[m, 1]; u = g.uv[m, 0] * g.P[n].dirx - OUT * np.minimum(v, 0)
        for x0, v0, al, ln, h, w in FOLDS[n]: a = np.radians(al); s, q = u - x0, v - v0; x = s * np.cos(a) + q * np.sin(a); y = -s * np.sin(a) + q * np.cos(a) + .9 * x * x + .005 * noise3(np.c_[x * 22, q * 22, np.full(len(x), x0 * 90 + i)], 3); eta[m] += k * h * np.exp(-(x / ln) ** 4) * (np.exp(-(y / w) ** 2) - .5 * np.exp(-((y + 1.6 * w) / (1.3 * w)) ** 2))
    a, m = flat_bends(g, d, eta); d.rest[m] += a[m]

# ---------------------------------------------------------------- what he wears under and below them
def shoe_layers(P):
    f = HERE + "/cache/shoes_a.npz"
    if not os.path.exists(f): return []
    d = np.load(f); co = d["co"].astype(float); return [(co, d["tris"].astype(np.int32), None, P, d["stand"].astype(float) if "stand" in d else co)]
PADS = dict(Left=((-.003, -.038, -.018), (.056, .051, .088)), Right=((.002, -.037, -.008), (.053, .049, .082)))          # seen from the knee joint: what keeps the cloth out in front of a straight knee where it has been worn into a bag
def ball(c, r, n=20):
    """a closed egg round c with the radii r: rings between two poles"""
    a, b = np.meshgrid(np.linspace(0, np.pi, n)[1:-1], np.arange(2 * n) * np.pi / n, indexing="ij"); x = np.r_[np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3), [(0, 0, 1), (0, 0, -1)]]; m = 2 * n; j = np.arange(m); k = (j + 1) % m; i = np.arange(n - 3)[:, None] * m; f = lambda q: np.broadcast_to(q, (n - 3, m)).ravel(); e = (n - 3) * m
    return np.array(c) + np.array(r) * x, np.concatenate([np.c_[f(i + j), f(i + m + j), f(i + k)], np.c_[f(i + k), f(i + m + j), f(i + m + k)], np.c_[np.full(m, len(x) - 2), j, k], np.c_[np.full(m, len(x) - 1), e + k, e + j]]).astype(np.int32)
class On(Wear):
    """Wear, but the waistband stays on its line on the pelvis, and at the end of the way into the standing pose the shoes stand as their maker put them"""
    def bag(self, P):
        """the pads in front of both knees; push 0 = inside the knee, as while he moves; they also go in when the knee bends"""
        for s, (o, r) in PADS.items():
            h = lambda q, b: q.heads["mixamorig:" + s + b]; u, v = h(P, "UpLeg") - h(P, "Leg"), h(P, "Leg") - h(P, "Foot"); a = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))); W = np.zeros((40 * 18 + 2, len(P.names))); W[:, [IX[s + "UpLeg"], IX[s + "Leg"]]] = .5; x, t = ball(h(self.PA, "Leg") + np.array(o) * (1, self.push * (1 - .7 * ss((a - 12) / 25)), 1), np.array(r) * (.6 + .4 * self.push)); yield self.man.carry(x, W, self.PA, P), t
    flat = 0.; line = None; lW = None
    def field(self, P):
        co, t = self.man.at(P), self.man.shod if self.layers else self.man.t
        for lx, lt, lW, P0, st in self.layers or []:
            if self.lW is None: self.lW = self.man.cloth_weights(lx, P0)
            y = self.man.carry(lx, self.lW, P0, P); t = np.concatenate([t, lt + len(co)]); co = np.concatenate([co, y * (1 - self.flat) + st * self.flat])
        for y, lt in self.bag(P): t = np.concatenate([t, lt + len(co)]); co = np.concatenate([co, y])
        return kit.SDF(co, t, **self.kw)
    push = 0.
    def __init__(self, d, man, P, *a): self.PA = P; super().__init__(d, man, P, *a)
    def bulge(self, kw):
        """the pads come out little by little and take the cloth along"""
        for k in (.25, .45, .60, .72, .82, .91, 1.): self.push = k; self.sdf = self.field(self.P); self.d.clear(self.sdf, .0012, 12); self.d.v[:] = 0; self.d.run(4, self.sdf, **self.pins(), **kw)
    def keep(self, g, P0): self.line = (g.wid[g.pid == g.names.index("band")], g.go(g.uv[g.pid == g.names.index("band")]), P0); self.hold, i = np.unique(self.line[0], return_index=True); self.x0 = self.line[1][i]; self.hW = self.man.cloth_weights(self.x0, P0); self.P0 = P0; self.hW = self.hW.mean(0)[None] * .5 + .5 * self.hW
    def pins(self): y = self.man.carry(self.x0, self.hW, self.P0, self.P); self.d.x[self.hold] = y; self.d.v[self.hold] = 0; return dict(pins=self.hold, a=y, b=y, k=np.zeros(len(y)))
def height(g): f = np.full(g.nw, -1); f[g.wid[::-1]] = np.arange(len(g.wid))[::-1]; h = g.uv[f, 1] + IN; h[g.wid[g.pid == g.names.index("band")]] = IN + .3; return h          # of every welded point above the hem, in the pattern
def near(d, g):
    """room for the shirt tails under the waistband and for what the shoes' collider leaves out"""
    h = height(g); return .0022 * ss((d.x[:, 2] - .955) / .03) * ss((h - .8) / .05) + .0015 * ss((.20 - h) / .05)
def ankles(d, g, x0, r0):
    """bending wears in hips and knees; below the calf the legs go back to how they hung before, or the hems would stay caught on the heels. Not the same behind both knees"""
    h = height(g); w = ss((h - .13) / .14)[:, None]; d.x[:] = x0 * (1 - w) + d.x * w; k = d.B[:, 0]; cut = np.zeros(g.nw)
    for n, c in (("back_l", .25), ("back_r", .42), ("front_l", .45), ("front_r", .35)): cut[g.wid[g.pid == g.names.index(n)]] = c
    w = ss((h[k] - .13) / .14) * (1 - cut[k] * np.exp(-((h[k] - IN + KN) / .12) ** 4)); d.rest[:] = r0 * (1 - w) + d.rest * w; d.v[:] = 0
def hems(x, g, tag):
    for s in "lr": e = np.concatenate([g.wid[g.eid(n + "_" + s, "hem")] for n in ("front", "back")]); l = x[e]; l = l[np.argsort(l[:, 1])]; k = len(l) // 8; print("  %s hem %s: front z %.3f at y %.3f, behind z %.3f at y %.3f, lowest %.3f" % (tag, s, l[:k, 2].mean(), l[:k, 1].mean(), l[-k:, 2].mean(), l[-k:, 1].mean(), l[:, 2].min()))
def extra():
    """outlines of what the texture shows, in the pattern coordinates of the piece named in patch_names (same order as patch_keys)"""
    o = {}; w = []
    for n in FLIP: s = n[-1]; q = dict(front=[("pocket_front", SLANT)] + ([("fly", FLY)] if s == "l" else []), back=[("back_welt", WELT)])[n[:-2]]; [(o.__setitem__("patch_%s_%s" % (k, s), drawn(n, p)), w.append(("patch_%s_%s" % (k, s), n))) for k, p in q]
    for n in FLIP: fr = n[0] == "f"; v = np.linspace(-IN, .13 if fr else .06, 60); o["crease|%s|0" % n] = np.c_[grain(fr, v) * (-1 if FLIP[n] else 1), v]          # the pressed line, for wear and dirt in the paint
    return dict(o, patch_keys=np.array([a for a, _ in w]), patch_names=np.array([b for _, b in w]))
def standing(d, wr, kw, steps, frames, settle):
    """from the A-pose into stance.py's pose, then hang"""
    n = stance.turns(False)
    for s in range(1, steps + 1): wr.flat = s / steps; wr.to({k: (a, v * s / steps) for k, (a, v) in n.items()}, 1, frames, **kw)
    d.run(settle, wr.sdf, **wr.pins(), **dict(kw, damping=2.5, gravity=9.81)); d.report("stand", wr.sdf); return d.x.copy()
def reload(P, man):
    """the fine garment as saved, without the loops"""
    g = make(.0100, P, man); a = np.load(HERE + "/cache/trousers_a.npz"); g.subdivide(a["co"]); q = np.load(HERE + "/cache/trousers.npz"); n, m = g.nw, len(g.tri); d = Drape(g, True, q["co"][:n]); assert (d.T == q["tris"][:m]).all(), "mesh changed"; d.rest = kit.f64(q["rest"]).copy(); pressed(g, d); return g, d
def put(name, **k): os.makedirs(S_, exist_ok=True); np.savez(S_ + "/%s.npz" % name, **k)
def got(name): return np.load(S_ + "/%s.npz" % name)

if __name__ == "__main__":
    do = sys.argv[1:] or ["all"]; t0 = time.time(); P = pose(); lay = shoe_layers(P); man = Mannequin(boots=0 if lay else .011); A_ = HERE + "/cache/trousers_a.npz"; F_ = HERE + "/cache/trousers.npz"; on = lambda k: k in do or "all" in do; done = lambda s: print("%s %.0f s" % (s, time.time() - t0), flush=True)
    kw = dict(gravity=9.81, damping=4, thickness=.0035, friction=.35, self_dist=.0065, max_push=.003); fine_kw = dict(kw, self_dist=.0034, thickness=.0033, substeps=50)
    def coarse(x=None, rest=None):
        g = make(.0100, P, man); w = Drape(g, True, x); m = pressed(g, w)
        if rest is not None: w.rest = kit.f64(rest).copy()
        wr = On(w, man, P, SDF, lay); wr.keep(g, P); w.gap = near(w, g); return g, w, wr, m
    if on("sew"):
        g = make(.0100, P, man); d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = On(d, man, P, SDF, lay); sdf = wr.field(P); b = np.nonzero(g.pid == g.names.index("band"))[0]; d.clear(sdf); y = g.go(g.uv[b]); pin = dict(pins=b, a=y, b=y, k=np.zeros(len(b))); d.x[b] = y
        for k in (30, 200, 2000): d.pk = np.full(len(g.pairs), float(k)); d.run(8, sdf, gravity=0, damping=6, thickness=.004, friction=.1, max_speed=1.5, max_push=.002, **pin)
        w = d.weld(); bags(g, w); pressed(g, w); wr.d = w; wr.keep(g, P); w.gap = near(w, g); w.run(20, sdf, **wr.pins(), gravity=1, damping=5, thickness=.004, friction=.5, max_push=.002); w.report("sewn", sdf); print("  band %.3f, seams at %s" % (g.L, np.round(g.cut, 3))); w.run(30, sdf, **wr.pins(), **kw); w.report("hangs", sdf); hems(w.x, g, "sewn"); put("sew", x=w.x, rest=w.rest); done("sew")
    if on("wear"):          # sits down, takes a step, stands again
        q = got("sew"); g, w, wr, m = coarse(q["x"], q["rest"]); x0, r0 = w.x.copy(), w.rest.copy(); soft = dict(kw, plastic=9, yield_angle=.10, friction=.45, gravity=7); pressed(g, w, 40)
        wr.to(dict(LeftUpLeg=((1, .12, 0), -66), LeftLeg=(X, 94), RightUpLeg=((1, -.05, 0), -52), RightLeg=(X, 76)), 6, 4, **soft); w.report("sits", wr.sdf); wr.to(dict(LeftUpLeg=(X, 16), LeftLeg=(X, 30), RightUpLeg=(X, -32), RightLeg=(X, 24)), 5, 4, **soft); w.report("stride", wr.sdf); wr.to({}, 3, 4, **soft); ankles(w, g, x0, r0); calm(g, w, r0); pressed(g, w, r0=r0); put("wear", x=w.x, rest=w.rest); done("wear")
    if on("a"):
        q = got("wear"); g, w, wr, m = coarse(q["x"], q["rest"]); wr.bulge(kw); sdf = wr.sdf; w.run(36, sdf, **wr.pins(), **dict(kw, damping=2.5)); w.report("A-pose", sdf); hems(w.x, g, "A"); A = w.x.copy(); rest = w.rest.copy(); wr.W = man.cloth_weights(w.x, P, w.T, 20); st = standing(w, wr, kw, 4, 5, 24); hems(st, g, "stand"); w.x[:] = A; w.rest = rest; w.save(A_, stand=st, **extra()); done("coarse")
    if on("fine"):
        g = make(.0100, P, man); q = np.load(A_); x = g.subdivide(q["co"], kit.f64(q["rest"]), q["quads"]); f = Drape(g, True, x); pressed(g, f); wr = On(f, man, P, SDF, lay); wr.keep(g, P); wr.push = 1.; sdf = wr.field(P); f.gap = near(f, g); f.run(12, sdf, **wr.pins(), **fine_kw); f.report("fine", sdf); put("fine", x=f.x, rest=f.rest, x0=x); done("fine")
    if on("finewear"):
        g = make(.0100, P, man); q = np.load(A_); s = got("fine"); g.subdivide(q["co"]); f = Drape(g, True, s["x"]); f.rest = kit.f64(s["rest"]).copy(); pressed(g, f); wr = On(f, man, P, SDF, lay); wr.keep(g, P); f.gap = near(f, g); x0 = f.x.copy()
        v = g.uv[:, 1]; crumple(g, f, .0015, .075, 3, (g.pid != g.names.index("band")) * (.25 + .60 * np.exp(-((v + KN) / .15) ** 2) + .65 * np.exp(-((v - .02) / .08) ** 2) + .35 * np.exp(-((v + IN - .06) / .07) ** 2))); remember(g, f, 1.15); pressed(g, f); r0 = f.rest.copy(); soft = dict(fine_kw, plastic=5, yield_angle=.08, gravity=7, substeps=30)
        wr.to(dict(LeftUpLeg=(X, -30), LeftLeg=(X, 48), RightUpLeg=(X, -22), RightLeg=(X, 38)), 3, 4, **soft); wr.to({}, 3, 4, **soft); ankles(f, g, x0, r0); calm(g, f, r0, .5, 1); pressed(g, f, r0=r0); f.report("fine wear", wr.sdf); wr.bulge(fine_kw); f.run(22, wr.sdf, **wr.pins(), **dict(fine_kw, damping=2.5)); f.report("A-pose", wr.sdf); hems(f.x, g, "A"); f.save(F_, **extra()); done("fine wear")
    if on("stand"):
        g, f = reload(P, man); A = f.x.copy(); rest = f.rest.copy(); wr = On(f, man, P, SDF, lay); wr.keep(g, P); wr.push = 1.; f.gap = near(f, g); st = standing(f, wr, fine_kw, 4, 5, 26); hems(st, g, "stand"); f.x[:] = A; f.rest = rest; f.save(F_, stand=st, **extra()); done("standing")
    if on("loops"):          # pieces loop_1 .. loop_5, laid over the belt (belt.py knows where that runs); base = points and triangles without them
        import belt
        q = dict(np.load(F_)); nw, nt = q["base"] if "base" in q else (len(q["co"]), len(q["tris"])); nu = int((q["pid"] < 5).sum()); q = {k: v for k, v in q.items() if not k.startswith(("edge|loop", "patch_loop"))}; q.update(extra())
        for k, n in (("co", nw), ("stand", nw), ("tris", nt), ("ptri", nt), ("uv", nu), ("pid", nu), ("wid", nu), ("names", 5)): q[k] = q[k][:n]
        q["base"] = np.array([nw, nt]); co, M, n, m = belt.loops(q); t = belt.grid_tris(n, m); i = np.arange(n * m).reshape(n, m)
        for k in range(5):
            a, b = len(q["co"]), len(q["uv"]); q.update(co=np.concatenate([q["co"], co["co"][k]]), stand=np.concatenate([q["stand"], co["stand"][k]]), tris=np.concatenate([q["tris"], (t + a).astype(np.int32)]), ptri=np.concatenate([q["ptri"], (t + b).astype(np.int32)]), uv=np.concatenate([q["uv"], M[k]]), pid=np.concatenate([q["pid"], np.full(n * m, 5 + k)]), wid=np.concatenate([q["wid"], a + np.arange(n * m)]), names=np.append(q["names"], "loop_%d" % (k + 1)), patch_keys=np.append(q["patch_keys"], "patch_loop_%d" % (k + 1)), patch_names=np.append(q["patch_names"], "loop_%d" % (k + 1))); h = M[k][:, 1].max(); q["patch_loop_%d" % (k + 1)] = np.array([(-.0048, .001), (.0048, .001), (.0048, h - .001), (-.0048, h - .001)])          # the face between the turned-in sides
            q.update({"edge|loop_%d|%s" % (k + 1, e): b + j for e, j in (("top", i[0]), ("bottom", i[-1]), ("fold_a", i[:, 0]), ("fold_b", i[:, -1]))})
        np.savez(F_, **q); print("loops: %d points, %d triangles" % (len(q["co"]), len(q["tris"])))
