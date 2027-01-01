"""Old wide straight-leg jeans, worn under the belly. Each leg is a front and a back panel; pattern x runs from the side seam (0) to the crotch, v = 0 at the crotch line. The waistband is a strip of its own (u from the
front middle round his left side, v 0 at its upper edge) lying on the slanted belt line; five belt loops are laid over it and over the belt.   python jeans.py a | fine | stand | loops | all
a: coarse cache/jeans_a.npz (co, stand).  fine: cache/jeans.npz, twice as dense (its first vertices are those of the coarse one).  stand: the finished cloth worn into the standing pose.  loops: adds the belt loops.
The boots are taken from cache/boots_a.npz; as long as that is missing the mannequin gets thick feet."""
import os, sys, subprocess
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
from tailor import *
from scipy.spatial import ConvexHull
import stance

DENIM = dict(rho=.45, ku=6000, kv=6000, ks=520, B=2.4e-4)
ZC = .748          # height of the crotch line: the seat hangs a little
HF, HB, RF, RS, RB = .316, .338, .204, .243, .312          # quarter hips front/back; crotch line to the lower edge of the waistband in front, at the side, behind
IN, KN, SL, OUT = .704, .235, .022, .110          # inseam, knee below the crotch, how far the hem rises in front and drops behind, how far the leg is cut slanting outwards (he stands with his feet apart)
BAND, OFF = .040, .0066          # waistband: height, distance from the skin (the shirt lies in between)
FRONT, BACK = (-.171, .985), (.124, 1.075)          # the belt line (y, z)
SDF = dict(h=.0055, rc=.004, lo=[-.42, -.34, -.03], hi=[.42, .28, 1.13]); X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
# what the texture shows, drawn on the unmirrored panels (x from the side seam); where a line lies outside the panel there is a seam instead
FLY = [(HF - .046, .070), (HF - .040, .046), (HF - .026, .032), (HF - .004, .028), (HF + .030, .028), (HF + .030, RF + .030), (HF - .046, RF + .030)]
SCOOP = [(.112, RF + .030), (.108, RF - .004), (.092, RF - .032), (.062, RF - .054), (.026, RF - .064), (0, RF - .066), (-.030, RF - .066), (-.030, RS + .030), (.112, RS + .030)]          # front pocket: the curved opening from the waistband to the side seam
COIN = [(.012, RF - .004), (.074, RF - .004), (.070, RF - .042), (.014, RF - .046)]          # right side only, inside the scoop
SEATP = [(.108, .165), (.264, .182), (.268, .064), (.194, .016), (.116, .046)]          # back pocket
YOKE = [(-.030, RS - .032), (.004, RS - .036), (HB - .010, RB - .092), (HB + .030, RB - .098), (HB + .030, RB + .040), (-.030, RB + .040)]
# folds the cloth remembers, on the unmirrored panels: middle (x from the side seam, v), slant in degrees, half length, height, half width. Each leg has its own
FOLDS = dict(front_l=[(.268, .036, 24, .090, .0075, .013), (.250, -.012, 8, .105, .0085, .014), (.258, -.062, -12, .085, .0060, .013), (.120, -.300, -24, .075, .0060, .015), (.215, -.565, 12, .085, .0085, .020), (.140, -.630, -14, .070, .0060, .016)],
             front_r=[(.262, .042, 28, .100, .0080, .014), (.245, -.008, 12, .095, .0075, .013), (.262, -.055, -8, .080, .0065, .014), (.230, -.290, 28, .070, .0055, .015), (.150, -.560, -10, .090, .0090, .020), (.225, -.635, 16, .060, .0055, .015)],
             back_l=[(.270, -.020, -34, .110, .0080, .018), (.200, -.200, 16, .110, .0095, .017), (.240, -.262, -14, .090, .0085, .016), (.150, -.330, 22, .075, .0060, .016), (.210, -.590, -9, .090, .0070, .018)],
             back_r=[(.285, -.030, -40, .120, .0085, .018), (.230, -.195, -14, .115, .0090, .017), (.170, -.258, 18, .085, .0085, .016), (.260, -.320, -20, .070, .0060, .016), (.190, -.580, 12, .085, .0075, .018)])

# ---------------------------------------------------------------- the waistband on its line
def band(man, P, n=600):
    """(k, n, 3): rings from the upper to the lower edge, from the front middle round his left side; length of the upper ring"""
    x = man.at(P); arm = man.W[:, [i for i, b in enumerate(NAMES) if "Arm" in b or "Hand" in b]].sum(1); t = man.t[(arm < .5)[man.t].all(1)]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); s = (BACK[1] - FRONT[1]) / (BACK[0] - FRONT[0]); p0 = np.array([0, *FRONT]); up = np.array([0, -s, 1]) / np.hypot(1, s); v = np.array([0, 1, s]) / np.hypot(1, s); R = []
    for off in np.linspace(0, BAND * 1.005, 9):
        d = (x - p0) @ up + off; a, b = d[e[:, 0]], d[e[:, 1]]; k = a * b < 0; q = x[e[k, 0]] + (x[e[k, 1]] - x[e[k, 0]]) * (a[k] / (a[k] - b[k]))[:, None]; h = np.c_[q[:, 0], (q - p0) @ v]; h = np.concatenate([h, h * (-1, 1)]); h = h[ConvexHull(h).vertices]; c = (h.min(0) + h.max(0)) / 2; a = np.arctan2(h[:, 0] - c[0], -(h[:, 1] - c[1])) % (2 * np.pi); o = np.argsort(a); h = resample(np.concatenate([h[o], h[o[:1]]]), 720)[:-1]
        for _ in range(60): h = .5 * h + .25 * (np.roll(h, 1, 0) + np.roll(h, -1, 0))
        t = np.roll(h, -1, 0) - np.roll(h, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); h = h + np.c_[t[:, 1], -t[:, 0]] * OFF; i = np.argmin(np.abs(h[:, 0]) + 9 * (h[:, 1] > c[1])); h = resample(np.concatenate([h[i:], h[:i + 1]]), n)[:-1]; f = off / BAND; w = np.exp(-(np.minimum(np.arange(n), n - np.arange(n)) / n / .13) ** 2); h[:, 1] -= .0075 * f * w          # in front the lower edge stands away: the belly pushes only at the top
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
    cf, cb = .056, .128; xf, xb = (HF + cf) / 2 - .004, (HB + cb) / 2 - .012; kf, kb, hf, hb = .1250, .1390, .1065, .1190; KM = -.5 * (KN + IN); at = lambda x, v: (x + OUT * v, v)
    tf, tb = HF - .008 - np.sqrt((wf * 1.012) ** 2 - (RS - RF) ** 2), HB - .026 - np.sqrt((wb * 1.018) ** 2 - (RB - RS) ** 2)
    side_f = spline((tf, RS), (.001, .12), (0, .02), at(.030, -.10), at(xf - kf, -KN), at(xf - (kf + hf) / 2 - .001, KM), at(xf - hf, -IN)); in_f = spline(at(xf + hf, -IN), at(xf + (kf + hf) / 2 + .001, KM), at(xf + kf, -KN), at(HF + cf - .022, -.085), (HF + cf, 0))
    fly = np.concatenate([spline((HF + cf, 0), (HF + .016, .018), (HF - .001, .066), n=24), line((HF - .008, RF))]); waist_f = spline((HF - .008, RF), ((HF + tf) / 2, (RF + RS) / 2 - .002), (tf, RS)); hem = lambda a, b, s: spline(a, (a + b) / 2 + (0, s), b, n=32)
    F = Piece("front_l", [("side", side_f), ("hem", hem(side_f[-1], in_f[0], SL)), ("inseam", in_f), ("rise", fly), ("waist", waist_f)], DENIM)
    side_b = spline((tb, RS), (.001, .12), (0, .02), at(.030, -.10), at(xb - kb, -KN), at(xb - (kb + hb) / 2 - .001, KM), at(xb - hb, -IN)); in_b = spline(at(xb + hb, -IN), at(xb + (kb + hb) / 2 + .001, KM), at(xb + kb, -KN), at(HB + cb - .046, -.090), (HB + cb, -.010))
    seat = np.concatenate([spline((HB + cb, -.010), (HB + .050, .012), (HB + .004, .084), n=24), line((HB - .026, RB))]); waist_b = spline((HB - .026, RB), ((HB + tb) / 2, (RS + RB) / 2 - .001), (tb, RS))
    B = Piece("back_r", [("side", side_b), ("hem", hem(side_b[-1], in_b[0], -SL)), ("inseam", in_b), ("rise", seat), ("waist", waist_b)], DENIM); return F, B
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
        hip, kn, an = H[s + "UpLeg"], H[s + "Leg"], H[s + "Foot"]; f = np.clip((hip[2] - z) / (hip[2] - kn[2]), 0, 1); g = np.clip((kn[2] - z) / (kn[2] - an[2]), 0, 1.15)[:, None]; c = hip + (kn - hip) * f[:, None] + (an - kn) * g; c[:, 1] += .014 * ss((.46 - z) / .1) - .026 * ss((z - .58) / .2); toe = ss((.24 - z) / .12); c[:, 1] -= .016 * toe
        R = np.interp(z, [0, .10, .25, .50, .76, 1.1], [.092, .098, .100, .094, .132, .136]); ph = np.pi * (.01 + .98 * t); y = -1 if front else 1; leg = np.c_[c[:, 0] + side * R * np.cos(ph), c[:, 1] + y * R * (1 + .30 * toe) * np.sin(ph), z]
        a, b = .236, .158; cy = np.interp(z, [.80, .92, 1.03], [-.014, -.010, -.020]); ph = np.pi / 2 * np.clip(.01 + .985 * (u - lo) / ((HF if front else HB) - lo), 0, 1.12); pel = np.c_[side * a * np.cos(ph), cy + y * b * np.sin(np.minimum(ph, np.pi - ph)), z]; k = ss((v + .01) / .10)[:, None]; return leg * (1 - k) + pel * k
    return go
FLIP = dict(front_l=True, front_r=False, back_l=False, back_r=True)          # as seen from outside his left front has the side seam on the viewer's right, so it is drawn mirrored
def drawn(name, poly): return np.array(poly, float) * ((-1, 1) if FLIP[name] else (1, 1))
def make(h, P, man):
    R, L = band(man, P); go = on_band(R, L); g = Garment(h); xs = R[-1]; i = int(np.argmax(xs[:, 0])); q = L * i / len(xs); q = .5 * q + .125 * L; cut = [0, q, L / 2, L - q, L]; F, B = panels(q, L / 2 - q)          # the side seams sit between "widest point" and "a quarter of the way"
    for nm, base, side, front in (("front_l", F, 1, True), ("front_r", F, -1, True), ("back_l", B, 1, False), ("back_r", B, -1, False)):
        p = base.mirror(nm) if FLIP[nm] else Piece(nm, base.edges, base.mat); p.flat = base; p.dirx = -1 if FLIP[nm] else 1; g.add(p, place(p, side, front, P))
    low = [("bottom_" + n, line((a, -BAND), (b, -BAND))) for n, a, b in zip(("front_l", "back_l", "back_r", "front_r"), cut[:-1], cut[1:])]; g.add(Piece("band", low + [("end", line((L, -BAND), (L, 0))), ("top", line((L, 0), (0, 0))), ("start", line((0, 0), (0, -BAND)))], dict(DENIM, B=1e-3)), go); g.go, g.L, g.cut = go, L, cut
    for s in "lr": g.sew("front_%s.side" % s, "back_%s.side" % s); g.sew("front_%s.inseam" % s, "back_%s.inseam" % s)
    g.sew("front_l.rise", "front_r.rise"); g.sew("back_l.rise", "back_r.rise"); g.sew("band.start", "band.end"); [g.sew(n + ".waist", "band.bottom_" + n) for n in FLIP]
    for n in FLIP: g.pucker(n + ".side", .980, .009); g.pucker(n + ".inseam", .970, .011); g.pucker(n + ".hem", .970, .016, .03); g.stiffen(n + ".hem", 5, .018); g.stiffen(n + ".side", 2.5, .008); g.stiffen(n + ".inseam", 3.5, .009); g.stiffen(n + ".rise", 3.5, .009)
    c = g._cloth
    def cloth():          # pockets are a second layer of cloth
        c(); cen = g.uv[g.tri].mean(1); pid = g.pid[g.tri[:, 0]]
        for n in FLIP: m = (pid == g.names.index(n)) & inside(drawn(n, SCOOP if n[0] == "f" else SEATP), cen); g.mat["B"][m] *= 2.5; g.mat["rho"][m] *= 1.6
    g._cloth = cloth; return g.build()

# ---------------------------------------------------------------- what he wears under and below them
def boot_layers(P):
    f = HERE + "/cache/boots_a.npz"
    if not os.path.exists(f): return []
    d = np.load(f); co = d["co"].astype(float); return [(co, d["tris"].astype(np.int32), None, P, d["stand"].astype(float) if "stand" in d else co)]
class On(Wear):
    """Wear, but the waistband stays on its line on the pelvis, and at the end of the way into the standing pose the boots stand as their maker put them"""
    flat = 0.; line = None
    def field(self, P):
        co, t = self.man.at(P), self.man.t
        for lx, lt, lW, P0, st in self.layers or []:
            if lW is None: lW = self.lW = getattr(self, "lW", None) if getattr(self, "lW", None) is not None else self.man.cloth_weights(lx, P0)
            y = self.man.carry(lx, lW, P0, P); t = np.concatenate([t, lt + len(co)]); co = np.concatenate([co, y * (1 - self.flat) + st * self.flat])
        return kit.SDF(co, t, **self.kw)
    def keep(self, g, P0): self.line = (g.wid[g.pid == g.names.index("band")], g.go(g.uv[g.pid == g.names.index("band")]), P0); self.hold, i = np.unique(self.line[0], return_index=True); self.x0 = self.line[1][i]; self.hW = self.man.cloth_weights(self.x0, P0); self.P0 = P0; self.hW = self.hW.mean(0)[None] * .5 + .5 * self.hW
    def pins(self): y = self.man.carry(self.x0, self.hW, self.P0, self.P); self.d.x[self.hold] = y; self.d.v[self.hold] = 0; return dict(pins=self.hold, a=y, b=y, k=np.zeros(len(y)))
def height(g): f = np.full(g.nw, -1); f[g.wid[::-1]] = np.arange(len(g.wid))[::-1]; h = g.uv[f, 1] + IN; h[g.wid[g.pid == g.names.index("band")]] = IN + .3; return h          # of every welded point above the hem, in the pattern
def near(d, g):
    """room for the shirt tails under the waistband and for what the boots' collider leaves out"""
    h = height(g); return .0028 * ss((d.x[:, 2] - .90) / .05) * ss((h - .8) / .05) + .0015 * ss((.20 - h) / .05)
def ankles(d, g, x0, r0):
    """bending wears in hips and knees; below the calf the legs go back to how they hung before, or the hems would stay caught on the heels. Not the same behind both knees"""
    h = height(g); w = ss((h - .13) / .14)[:, None]; d.x[:] = x0 * (1 - w) + d.x * w; k = d.B[:, 0]; cut = np.zeros(g.nw)
    for n, c in (("back_l", .30), ("back_r", .50), ("front_l", .85), ("front_r", .80)): cut[g.wid[g.pid == g.names.index(n)]] = c
    w = ss((h[k] - .13) / .14) * (1 - cut[k] * np.exp(-((h[k] - IN + KN) / .13) ** 4)); d.rest[:] = r0 * (1 - w) + d.rest * w; d.v[:] = 0
def remember(g, d, k=1.):
    """the folds above go into the rest shape"""
    eta = np.zeros(len(g.uv))
    for i, n in enumerate(g.names):
        if n not in FOLDS: continue
        m = g.pid == i; v = g.uv[m, 1]; u = g.uv[m, 0] * g.P[n].dirx - OUT * np.minimum(v, 0)
        for x0, v0, al, ln, h, w in FOLDS[n]: a = np.radians(al); s, q = u - x0, v - v0; x = s * np.cos(a) + q * np.sin(a); y = -s * np.sin(a) + q * np.cos(a) + .9 * x * x + .005 * noise3(np.c_[x * 22, q * 22, np.full(len(x), x0 * 90 + i)], 3); eta[m] += k * h * np.exp(-(x / ln) ** 4) * (np.exp(-(y / w) ** 2) - .5 * np.exp(-((y + 1.6 * w) / (1.3 * w)) ** 2))
    B = kit.bend_quads(g.tri); a = kit.bend_angles(B, np.c_[g.uv, eta]); e = np.sort(g.wid[B[:, :2]], 1); key = e[:, 0].astype(np.int64) * (g.nw + 1) + e[:, 1]; o = np.argsort(key); f = np.sort(d.B[:, :2], 1); fk = f[:, 0].astype(np.int64) * (g.nw + 1) + f[:, 1]; j = np.minimum(np.searchsorted(key[o], fk), len(key) - 1); m = key[o][j] == fk; d.rest[m] += a[o][j[m]]
def hems(x, g, tag):
    for s in "lr": e = np.concatenate([g.wid[g.eid(n + "_" + s, "hem")] for n in ("front", "back")]); l = x[e]; l = l[np.argsort(l[:, 1])]; k = len(l) // 8; print("  %s hem %s: front z %.3f at y %.3f, behind z %.3f at y %.3f, lowest %.3f" % (tag, s, l[:k, 2].mean(), l[:k, 1].mean(), l[-k:, 2].mean(), l[-k:, 1].mean(), l[:, 2].min()))
def extra():
    """outlines of what the texture shows, in the pattern coordinates of the piece named in patch_names (same order as patch_keys)"""
    o = {}; w = []
    for n in FLIP: s = n[-1]; q = dict(front=[("pocket_front", SCOOP)] + ([("fly", FLY)] if s == "l" else [("coin", COIN)]), back=[("back", SEATP), ("yoke", YOKE)])[n[:-2]]; [(o.__setitem__("patch_%s_%s" % (k, s), drawn(n, p)), w.append(("patch_%s_%s" % (k, s), n))) for k, p in q]
    return dict(o, patch_keys=np.array([a for a, _ in w]), patch_names=np.array([b for _, b in w]))
def standing(d, wr, kw, steps, frames, settle):
    """from the A-pose into stance.py's pose, then hang"""
    n = stance.turns(False)
    for s in range(1, steps + 1): wr.flat = s / steps; wr.to({k: (a, v * s / steps) for k, (a, v) in n.items()}, 1, frames, **kw)
    d.run(settle, wr.sdf, **wr.pins(), **dict(kw, damping=2.5, gravity=9.81)); d.report("stand", wr.sdf); return d.x.copy()
def reload(P, man):
    """the fine garment as saved, without the loops"""
    g = make(.0100, P, man); a = np.load(HERE + "/cache/jeans_a.npz"); g.subdivide(a["co"]); q = np.load(HERE + "/cache/jeans.npz"); n, m = g.nw, len(g.tri); d = Drape(g, True, q["co"][:n]); assert (d.T == q["tris"][:m]).all(), "mesh changed"; d.rest = kit.f64(q["rest"]).copy(); return g, d

if __name__ == "__main__":
    do = sys.argv[1:] or ["all"]; t0 = time.time(); P = pose(); lay = boot_layers(P); man = Mannequin(boots=0 if lay else .011); kw = dict(gravity=9.81, damping=4, thickness=.0035, friction=.35, self_dist=.0065, max_push=.003); A_ = HERE + "/cache/jeans_a.npz"
    if "a" in do or "all" in do:
        g = make(.0100, P, man); d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = On(d, man, P, SDF, lay); sdf = wr.field(P); b = np.nonzero(g.pid == g.names.index("band"))[0]; d.clear(sdf); y = g.go(g.uv[b]); pin = dict(pins=b, a=y, b=y, k=np.zeros(len(b))); d.x[b] = y
        for k in (30, 200, 2000): d.pk = np.full(len(g.pairs), float(k)); d.run(8, sdf, gravity=0, damping=6, thickness=.004, friction=.1, max_speed=1.5, max_push=.002, **pin)
        w = d.weld(); wr.d = w; wr.keep(g, P); w.gap = near(w, g); w.run(20, sdf, **wr.pins(), gravity=1, damping=5, thickness=.004, friction=.5, max_push=.002); w.report("sewn", sdf); print("  band %.3f, seams at %s, %.0f s" % (g.L, np.round(g.cut, 3), time.time() - t0), flush=True); w.run(30, sdf, **wr.pins(), **kw); hems(w.x, g, "sewn"); wr.W = man.cloth_weights(w.x, P, w.T, 20)
        if "quick" not in do:
            x0, r0 = w.x.copy(), w.rest.copy(); soft = dict(kw, plastic=9, yield_angle=.10, friction=.45, gravity=7)
            wr.to(dict(LeftUpLeg=((1, .12, 0), -62), LeftLeg=(X, 94), RightUpLeg=((1, -.05, 0), -48), RightLeg=(X, 76)), 7, 4, **soft); w.report("squat", wr.sdf); wr.to(dict(LeftUpLeg=(X, 16), LeftLeg=(X, 30), RightUpLeg=(X, -34), RightLeg=(X, 24)), 6, 4, **soft); w.report("stride", wr.sdf); wr.to({}, 4, 4, **soft); ankles(w, g, x0, r0)
        w.run(40, sdf, **wr.pins(), **dict(kw, damping=2.5)); w.report("A-pose", sdf); hems(w.x, g, "A"); A = w.x.copy(); rest = w.rest.copy(); wr.W = man.cloth_weights(w.x, P, w.T, 20); st = standing(w, wr, kw, 4, 5, 24); hems(st, g, "stand"); w.x[:] = A; w.rest = rest; w.save(A_, stand=st, **extra()); print("coarse %.1fs" % (time.time() - t0), flush=True)
    if "fine" in do or "all" in do:
        g = make(.0100, P, man); q = np.load(A_); x = g.subdivide(q["co"], kit.f64(q["rest"]), q["quads"]); f = Drape(g, True, x); wr = On(f, man, P, SDF, lay); wr.keep(g, P); sdf = wr.field(P); kw.update(self_dist=.0034, thickness=.0033, substeps=50); f.gap = near(f, g); f.run(12, sdf, **wr.pins(), **kw); x0 = f.x.copy(); f.report("fine", sdf)
        v = g.uv[:, 1]; crumple(g, f, .0012, .085, 3, (g.pid != g.names.index("band")) * (.25 + .55 * np.exp(-((v + KN) / .16) ** 2) + .6 * np.exp(-((v - .02) / .08) ** 2) + .5 * np.exp(-((v + IN - .06) / .08) ** 2))); remember(g, f); r0 = f.rest.copy(); soft = dict(kw, plastic=5, yield_angle=.08, gravity=7, substeps=30)
        wr.to(dict(LeftUpLeg=(X, -30), LeftLeg=(X, 48), RightUpLeg=(X, -22), RightLeg=(X, 38)), 3, 4, **soft); wr.to({}, 3, 4, **soft); ankles(f, g, x0, r0); f.report("fine wear", wr.sdf); f.run(24, wr.sdf, **wr.pins(), **dict(kw, damping=2.5)); f.report("A-pose", wr.sdf); hems(f.x, g, "A"); f.save(HERE + "/cache/jeans.npz", **extra()); print("fine %.1fs" % (time.time() - t0), flush=True)
    if "stand" in do or "all" in do:
        g, f = reload(P, man); A = f.x.copy(); rest = f.rest.copy(); wr = On(f, man, P, SDF, lay); wr.keep(g, P); kw.update(self_dist=.0034, thickness=.0033, substeps=50); f.gap = near(f, g); st = standing(f, wr, kw, 4, 5, 26); hems(st, g, "stand"); f.x[:] = A; f.rest = rest; f.save(HERE + "/cache/jeans.npz", stand=st, **extra()); print("standing %.1fs" % (time.time() - t0))
    if "loops" in do or "all" in do:          # pieces loop_1 .. loop_5, laid over the belt (belt.py knows where that runs); base = points and triangles without them
        import belt
        f = HERE + "/cache/jeans.npz"; q = dict(np.load(f)); nw, nt = q["base"] if "base" in q else (len(q["co"]), len(q["tris"])); nu = int((q["pid"] < 5).sum()); q = {k: v for k, v in q.items() if not k.startswith(("edge|loop", "patch_loop"))}; q.update(extra())
        for k, n in (("co", nw), ("stand", nw), ("tris", nt), ("ptri", nt), ("uv", nu), ("pid", nu), ("wid", nu), ("names", 5)): q[k] = q[k][:n]
        q["base"] = np.array([nw, nt]); co, M, n, m = belt.loops(q); t = belt.grid_tris(n, m); i = np.arange(n * m).reshape(n, m)
        for k in range(5):
            a, b = len(q["co"]), len(q["uv"]); q.update(co=np.concatenate([q["co"], co["co"][k]]), stand=np.concatenate([q["stand"], co["stand"][k]]), tris=np.concatenate([q["tris"], (t + a).astype(np.int32)]), ptri=np.concatenate([q["ptri"], (t + b).astype(np.int32)]), uv=np.concatenate([q["uv"], M[k]]), pid=np.concatenate([q["pid"], np.full(n * m, 5 + k)]), wid=np.concatenate([q["wid"], a + np.arange(n * m)]), names=np.append(q["names"], "loop_%d" % (k + 1)), patch_keys=np.append(q["patch_keys"], "patch_loop_%d" % (k + 1)), patch_names=np.append(q["patch_names"], "loop_%d" % (k + 1))); h = M[k][:, 1].max(); q["patch_loop_%d" % (k + 1)] = np.array([(-.0056, .001), (.0056, .001), (.0056, h - .001), (-.0056, h - .001)])          # the face between the turned-in sides
            q.update({"edge|loop_%d|%s" % (k + 1, e): b + j for e, j in (("top", i[0]), ("bottom", i[-1]), ("fold_a", i[:, 0]), ("fold_b", i[:, -1]))})
        np.savez(f, **q); print("loops: %d points, %d triangles" % (len(q["co"]), len(q["tris"])))
