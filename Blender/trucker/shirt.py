"""Heavy flannel shirt cut for a belly, tucked in at the slanted belt line, two top buttons open; collar and undershirt. Sewn and worn in in the A-pose, then brought into his standing pose by simulation.
python shirt.py [sew] [wear] [fine] [stand] [under] [collar] [parts]   one step after the other; without a name: all. The state between two steps lies in cache/shirt_state_*.pkl.
Result: cache/shirt_a.npz (coarse, A-pose + stand), cache/shirt.npz, cache/undershirt.npz = the format of tailor.Drape.save + stand, cache/final/shirt_buttons.npz.
Pieces: front_l, front_r (one pattern coordinate system: u = 0 is the middle of the placket, front_r lies at u < 0, so the check runs through; they meet at u = -PL, the edge of the placket strip, which stands 1.8 mm proud),
back, yoke (u = 0 middle back, v goes on from the back), sleeve_l/r (v along the arm, u = 0 outside), cuff_l/r, collar (v = 0 neck seam, fold at v = HS), lip (the turned-in edge of the placket).
patch_pocket_l/r, patch_flap_l/r: outlines in the coordinates of front_l and front_r. button_*: places (piece name, u, v). Edges for the painter: front_l.cf + cf_open (placket edge), hems, seams.
It follows the round belly: the front is as long as the way down his skin plus EXTRA, under_vest() says how far it may stand off him, press() and squeeze() see to it. The step parts also tucks the undershirt under the finished shirt."""
import os, pickle, subprocess, sys
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
from tailor import *
import stance
from scipy.spatial import ConvexHull

FLANNEL = dict(rho=.26, ku=3000, kv=3000, ks=110, B=5.0e-5)
CUFF = dict(rho=.45, ku=5000, kv=5000, ks=400, B=4.0e-4)
COLL = dict(rho=.42, ku=5000, kv=5000, ks=450, B=3.2e-4)
VA, L, NK, TIP = .365, .690, .096, (.238, .635)                 # underarm height, neck point, half neck, shoulder tip; v = 0 is the hem at the side seams
WF, WB, BF, BB, HF, HB = .370, .312, .428, .262, .370, .304      # half widths front and back: chest, belly, belt
PL, NDROP, OPEN_V, BACKCUT = .016, .108, .150, .010               # half placket, front neck drop, how far down it is unbuttoned; the open edges are cut back to here at the top, or the spread fronts would bulge
YK = .100                                                        # yoke depth from the neck point
SL, SA, SW, SE, SH, CW, CH = .578, .445, .266, .212, .146, .120, .064          # sleeve length without cuff, underarm height, half bicep, elbow, above the cuff; half cuff, cuff height
SPARE = .047                                                     # so much of the sleeve is longer than his arm
TUCK, ZB = .040, 1.310                                           # what hangs inside the jeans; height of the chest line on him
HS, HC = .031, .049                                              # collar stand and fall
SPREAD = .045                                                    # half the gap at the top of the open fronts
BOX = dict(h=.0066, rc=.006, lo=[-.70, -.38, .88], hi=[.70, .24, 1.70])
m = lambda p: p[::-1] * (-1, 1)

# ---------------------------------------------------------------- where things are on him
def body_ring(man, x, p, n, k=241):
    """hull of the trunk cut by a plane: points from the middle of the front round his left side to the middle of the back, parameter 0..1 to the side (y = 0), 1..2 to the back"""
    arm = man.W[:, [i for i, q in enumerate(NAMES) if "Arm" in q or "Hand" in q]].sum(1) < .5; n = np.array(n, float) / np.linalg.norm(n); t = man.t[arm[man.t].all(1)]; d = (x - p) @ n; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); a, b = d[e[:, 0]], d[e[:, 1]]; c = a * b < 0
    q = x[e[c, 0]] + (x[e[c, 1]] - x[e[c, 0]]) * (a[c] / (a[c] - b[c]))[:, None]; q = np.concatenate([q, q * (-1, 1, 1)]); q = q[ConvexHull(q[:, :2]).vertices]; q = q[np.argsort(np.arctan2(q[:, 0], -(q[:, 1] + .06)))]; q = q[q[:, 0] >= -1e-6]; q = np.concatenate([[q[0] * (0, 1, 1)], q[q[:, 0] > 1e-4], [q[-1] * (0, 1, 1)]]); l = arclen(q); i = np.interp(0, q[:, 1], l) if (np.diff(q[:, 1]) > 0).all() else l[np.argmin(np.abs(q[:, 1]) + (q[:, 0] < .1))]
    s = np.r_[np.linspace(0, i, k // 2 + 1), np.linspace(i, l[-1], k // 2 + 1)[1:]]; return np.stack([np.interp(s, l, q[:, j]) for j in range(3)], 1), i, l[-1] - i
class Trunk:
    """his trunk in the A-pose as a table of rings: at(f, z) and belt(f, depth), f from -2 (middle back, his right side) over 0 (middle front) to 2"""
    F = np.r_[np.linspace(0, 1, 121), np.linspace(1, 2, 121)[1:]]
    def __init__(self, man):
        x = man.at(pose()); self.Z = np.arange(.98, 1.47, .01); r = [body_ring(man, x, np.array([0, 0, z]), (0, 0, 1)) for z in self.Z]; self.R = np.stack([q[0] for q in r]); self.R[:, :, :2] = self._soft(self.R[:, :, :2]); self.a = np.array([q[1:] for q in r])
        n = np.cross((1, 0, 0), (0, .295, .09)); self.D = np.arange(0, .0601, .005); r = [body_ring(man, x, np.array([0, -.171, .985 - d]), n) for d in self.D]; self.Q = np.stack([q[0] for q in r]); self.q = np.array([q[1:] for q in r])
    def _soft(self, r):
        for _ in range(3): r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
        return r
    def _look(self, T, ax, f, s):
        i = np.clip((np.broadcast_to(np.asarray(s, float), len(f)) - ax[0]) / (ax[1] - ax[0]), 0, len(ax) - 1.001); j = np.clip(np.abs(f) * 120, 0, 239.999); a, b = i.astype(int), j.astype(int); u, v = (i - a)[:, None], (j - b)[:, None]; g = lambda a, b: T[a, b]; p = (g(a, b) * (1 - v) + g(a, b + 1) * v) * (1 - u) + (g(a + 1, b) * (1 - v) + g(a + 1, b + 1) * v) * u; return p * np.c_[np.where(f < 0, -1, 1), np.ones((len(f), 2))]
    def at(self, f, z): return self._look(self.R, self.Z, f, z)
    def belt(self, f, d): return self._look(self.Q, self.D, f, d)
    def out(self, f, z):
        """level direction away from the trunk"""
        e = .03; t = self.at(np.clip(f + e, -2, 2), z) - self.at(np.clip(f - e, -2, 2), z); n = np.c_[-t[:, 1], t[:, 0], 0 * t[:, 0]] * -1; return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    def path(self, f):
        """the way down his skin from the chest line to the belt line at one f: heights and lengths"""
        zb = self.belt(np.array([f]), 0.)[0, 2]; z = np.linspace(zb, ZB, 60); p = self.at(np.full(60, float(f)), z); return z, arclen(p)
class Bind:
    """points that move with the skin underneath them: nearest spot plus a distance"""
    def __init__(self, man, P, x, gap=None): y = man.at(P); t, b, _ = kit.BVH(y, man.t).closest(x); self.t, self.b, self.man = man.t[t], b, man; q, n = self._at(P); self.d = ((x - q) * n).sum(1) if gap is None else np.broadcast_to(np.asarray(gap, float), len(x)).copy()
    def _at(self, P): y = self.man.at(P); n = kit.vertex_normals(y, self.man.t); q = np.einsum("nk,nkc->nc", self.b, y[self.t]); n = np.einsum("nk,nkc->nc", self.b, n[self.t]); return q, n / np.linalg.norm(n, axis=1, keepdims=True)
    def __call__(self, P): q, n = self._at(P); return q + n * self.d[:, None]
def belt_proxy(man, T):
    """jeans waistband and belt as the cloth above them feels it: a closed ring 13 mm thick"""
    f = np.linspace(-2, 2, 161)[:-1]; o = np.concatenate([T.belt(f, np.full(160, d)) for d in (.0008, .012, .025, .038, .038, .025, .012, .0008)]); gap = np.repeat([.0115, .013, .013, .012, -.004, -.004, -.004, -.004], 160); i = np.arange(160); j = (i + 1) % 160; t = []
    for a in range(8): b = (a + 1) % 8; t += [np.c_[a * 160 + i, a * 160 + j, b * 160 + i], np.c_[a * 160 + j, b * 160 + j, b * 160 + i]]
    B = Bind(man, pose(), o, gap); t = np.concatenate(t).astype(np.int32); x = B(pose()); c = x[t]; v = np.einsum("ij,ij->i", c[:, 0], np.cross(c[:, 1], c[:, 2])).sum(); return B, t if v > 0 else t[:, ::-1]

# ---------------------------------------------------------------- pattern
EXTRA = ([0, .35, .7, 1, 1.3, 2], [.004, .006, .014, .022, .028, .030])          # cloth above the belt that is longer than the way down his skin: it lies close over the belly and blouses at the sides and the back
def belt_curve(T, front):
    """height of the belt line on the pattern: (u, v)"""
    f = np.linspace(0, 1, 13) if front else np.linspace(2, 1, 13); w = HF if front else HB; v = np.array([VA - T.path(q)[1][-1] - np.interp(q, *EXTRA) for q in f]); return np.c_[np.linspace(0, w, 13), v]
def hang(T, h):
    """pattern pieces of the trunk. The hem follows the belt line, 4 cm lower"""
    bf, bb = belt_curve(T, True), belt_curve(T, False); side = (bf[-1, 1] + bb[-1, 1]) / 2; bf[:, 1] += (side - bf[-1, 1]) * (bf[:, 0] / HF) ** 2; bb[:, 1] += (side - bb[-1, 1]) * (bb[:, 0] / HB) ** 2
    sh = line(TIP, (NK, L)); low = lambda c: c - (0, TUCK)
    def sd(w, b, c): return spline((c, side - TUCK), (c + .002, side), ((b + c) / 2 + .008, side + .06), (b, side + .125), ((b + w) / 2 + .004, side + .22), (w, VA))
    arm = lambda w, x: spline((w, VA), (w - .055, VA + .010), (x + .022, VA + .052), (x, VA + .115), (x + .002, VA + .190), TIP)
    nf = spline((NK, L), (NK - .010, L - .048), (.058, L - .092), (BACKCUT, L - NDROP)); tc = L - NDROP; vo = tc - OPEN_V; mid = low(bf)[0, 1]; hem = spline(*(low(bf)[1:]), n=40); hem = np.concatenate([[(-PL, mid)], [(0, mid)], hem[hem[:, 0] > .012]])
    F = Piece("front_l", [("hem", hem), ("side", sd(WF, BF, HF)), ("arm", arm(WF, .226)), ("sh", sh), ("neck", nf), ("cf_open", spline((BACKCUT, tc), (BACKCUT * .42 - PL * .5, vo + .070), (-PL, vo))), ("cf", line((-PL, vo), (-PL, mid)))], FLANNEL)
    c = lambda p, lo=PL: np.concatenate([[(lo, np.interp(lo, *p[np.argsort(p[:, 0])].T))], p[p[:, 0] > lo + .006]]); hm = c(hem); nr = spline((NK, L), (NK - .010, L - .048), (.062, L - .092), (BACKCUT + .012, L - NDROP))
    R = Piece("q", [("hem", hm), ("side", sd(WF, BF, HF)), ("arm", arm(WF, .226)), ("sh", sh), ("neck", nr), ("cf_open", spline((BACKCUT + .012, tc), (PL + .005, vo + .070), (PL, vo))), ("cf", line((PL, vo), (PL, hm[0, 1])))], FLANNEL).mirror("front_r")
    hb = spline(*np.concatenate([m(low(bb))[:-1], low(bb)]), n=80); a = arm(WB, .230); vy = L - YK; i = np.searchsorted(a[:, 1], vy); xy = np.interp(vy, a[:, 1], a[:, 0]); a1, a2 = np.concatenate([a[:i], [(xy, vy)]]), np.concatenate([[(xy, vy)], a[i:]]); cut = line((xy, vy), (-xy, vy)); nb = spline((NK, L), (.066, L - .017), (0, L - .025), (-.066, L - .017), (-NK, L)); s = sd(WB, BB, HB)
    B = Piece("back", [("hem", hb), ("side_r", s), ("arm_r", a1), ("top", cut), ("arm_l", m(a1)), ("side_l", m(s))], FLANNEL); Y = Piece("yoke", [("low", cut[::-1]), ("arm_r", a2), ("sh_r", sh), ("neck", nb), ("sh_l", m(sh)), ("arm_l", m(a2))], dict(FLANNEL, B=1.6e-4, rho=.45))          # seen from outside: +u is his right
    lay = {"front_l": resample(bf, 60), "front_r": resample(bf, 60) * (-1, 1), "back": np.concatenate([resample(bb, 60) * (-1, 1), resample(bb, 60)])}; T.bf, T.bb = bf, bb
    LINES.clear(); LINES.update({k: [resample(q[np.argsort(q[:, 0])], int(arclen(q[np.argsort(q[:, 0])])[-1] / h))] for k, q in lay.items()}); return F, R, B, Y
def depth(T, names, uv, pid):
    """how far below the belt line a pattern point lies (metres, above it negative); sleeves and yoke: -1"""
    d = np.full(len(uv), -1.)
    for i, n in enumerate(names):
        if n in ("front_l", "front_r", "back"): k = pid == i; c = T.bb if n == "back" else T.bf; d[k] = np.interp(np.abs(uv[k, 0]), *c.T) - uv[k, 1]
    return d
def fraction(n, u, v, T):
    """place round the trunk of a pattern point: -2..2. The back piece is seen from outside: +u is his right"""
    b = n in ("back", "yoke"); side = (T.bf[-1, 1], T.bf[-1, 1] + .125, VA); w = np.interp(v, side, (HB, BB, WB) if b else (HF, BF, WF)); q = np.clip(np.abs(u) / w, 0, 1); s = np.where(u < 0, -1, 1); return -s * (2 - q) if b else s * q

ZS = lambda x: np.interp(np.abs(x), [0, .08, .10, .12, .14, .16, .18, .20, .22, .24, .27], [1.612, 1.610, 1.604, 1.593, 1.579, 1.570, 1.564, 1.558, 1.551, 1.542, 1.525])
def trunk_place(T, n, grow=0., v_low=None, wide=None, seed=0, fold=.010):
    """flat front or back -> round his trunk: below the belt line on his skin, above it standing off by what he does not fill, over the shoulders at the top"""
    fr = n.startswith("front"); XF = np.arange(-2, 2.001, .05); PT = [T.path(abs(f)) for f in XF]
    def go(q):
        u, v = q.T; f = fraction(n, u, v, T) if wide is None else wide(u, v); c = T.bf if fr else T.bb; vb = np.interp(np.abs(u), *c.T) if v_low is None else np.full(len(u), v_low); out = np.zeros((len(q), 3)); x = u if fr else -u
        i = v <= vb; out[i] = T.belt(f[i], (vb - v)[i]); j = ~i & (v < VA); r = np.clip((v - vb) / (VA - vb), 0, 1); k = np.clip(np.round((f + 2) / .05).astype(int), 0, len(XF) - 1); z = np.array([np.interp(a * PT[b][1][-1], PT[b][1], PT[b][0]) for a, b in zip(r, k)])
        g = np.interp(np.abs(f), [0, .7, 1, 1.4, 2], [.010, .012, .020, .034, .036]) * ss(r / .22) + np.interp(np.abs(f), [0, .7, 1, 2], [0, .004, .016, .022]) * np.exp(-((r - .12) / .10) ** 2) + grow + fold * noise3(np.c_[f * 4.2 + 3 * r, r * 1.4, 0 * f], seed + fr) * ss(r / .3); p = T.at(f, z) + T.out(f, z) * g[:, None]; out[j] = p[j]
        k = np.clip((v - VA) / (L - VA), 0, 1); th = k * np.pi / 2; zb = np.full(len(q), ZB); e = T.at(f, zb) + T.out(f, zb) * (np.interp(np.abs(f), [0, .7, 1, 1.4, 2], [.010, .012, .020, .034, .036]) + grow)[:, None]; e[:, 0] = np.where(np.abs(f) > .7, np.sign(e[:, 0]) * np.maximum(np.abs(e[:, 0]), .8 * np.abs(e[:, 0]) + .2 * .24), e[:, 0]); yt = np.where(np.abs(x) < .1, .02, .016); up = np.c_[e[:, 0] * (1 - k) + x * k, yt + (e[:, 1] - yt) * np.cos(th) ** .75, ZB + (ZS(x) + .012 + .5 * grow - ZB) * np.sin(th) ** .9]; o = v >= VA; out[o] = up[o]; return out
    return go

YAT = .87                                                        # so far up the sleeve head the yoke begins
def sleeve_pattern(name="sleeve_l"):
    c = spline(*[(x * SW, SA + (SL - SA) * y) for x, y in ((1, 0), (.83, .15), (.60, .50), (.36, .835), (.16, .965), (0, .995))], n=97); up = spline((SH, 0), (SH + .035, .10), (SE, .215), (SW - .012, .36), (SW, SA)); i = np.argmin(np.abs(arclen(c) / arclen(c)[-1] - YAT))
    return Piece(name, [("hem", line((-SH, 0), (SH, 0))), ("under_b", up), ("cap_b", c[:i + 1]), ("cap_y", c[i:]), ("cap_f", m(c)), ("under_f", m(up))], FLANNEL)          # his left sleeve seen from outside: +u is the back
def sleeve_place(P, side, sl, sa, hw, grow=0., v0=0., start=(.232, .012, 1.505), spare=0.):
    """sleeve -> a tube along his arm, open at the underside. spare: length that starts out in soft uneven folds above the cuff"""
    s = "Left" if side > 0 else "Right"; H = {n[10:]: v for n, v in P.heads.items()}; pts = np.array([np.array(start) * (side, 1, 1), H[s + "ForeArm"], H[s + "Hand"], H[s + "Hand"] + (H[s + "Hand"] - H[s + "ForeArm"]) * .8]); l = arclen(pts)
    def go(q):
        u, v = q[:, 0] * side, q[:, 1] + v0; more = 0.
        if spare: k = np.clip(v / .20, 0, 1); more = .010 * ss((.20 - v) / .07) * ss((v + .01) / .03) * np.sin(v * 105 + u * 6 + side); v = np.where(v < 0, v + spare, v + spare * (1 - k) ** 1.3)
        d = np.clip(sl - v, 0, None); at = lambda d: np.stack([np.interp(np.clip(d, 0, l[-1]), l, pts[:, k]) for k in range(3)], 1); t = at(d + .05) - at(d - .05); t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = np.c_[-t[:, 2] * side, np.zeros(len(t)), t[:, 0] * side]; n /= np.linalg.norm(n, axis=1, keepdims=True); bk = np.cross(t, n) * side; bk *= np.sign(bk[:, 1:2]); w = hw(np.minimum(v, sa)); R = w / np.pi * 1.06 + grow + more; ph = np.clip(u / w, -1, 1) * np.pi * .985
        return at(d) + R[:, None] * (np.cos(ph)[:, None] * n + np.sin(ph)[:, None] * bk)
    return go
def cuff(name): return Piece(name, [("bottom", line((-CW, 0), (CW, 0))), ("right", line((CW, 0), (CW, CH))), ("top", line((CW, CH), (-CW, CH))), ("left", line((-CW, CH), (-CW, 0)))], CUFF)

TOP_V = L - NDROP
BUTTONS = [TOP_V - .062, TOP_V - .150, TOP_V - .240, TOP_V - .330, TOP_V - .420, TOP_V - .505]          # on the placket; the collar has one more. The first is open
POCKET = dict(pocket=[(.092, .325), (.150, .311), (.208, .325), (.208, .455), (.092, .455)], flap=[(.088, .420), (.150, .404), (.212, .420), (.212, .468), (.088, .468)])

def tight(g, T):
    """the belt gathers the shirt: below its line the cloth is as wide as he is, above it as wide as it was cut. Pull at the buttons"""
    c = g.uv[g.tri].mean(1); tp = g.pid[g.tri[:, 0]]; d = depth(T, g.names, c, tp)
    for n in ("front_l", "front_r", "back"): i = tp == g.names.index(n); k = (T.q[0, 1] + .004) / HB if n == "back" else (T.q[0, 0] + .004) / HF; g.mat["su"][i] = 1 - (1 - k) * ss((d[i] + .012) / .014)
    for v in BUTTONS[1:]:
        for n in ("front_l", "front_r"): i = tp == g.names.index(n); r = np.hypot(c[i, 0] / 1.7, c[i, 1] - v); g.mat["su"][i] *= 1 - (.075 if v < VA - .08 else .035) * np.exp(-(r / .022) ** 2)
    return g
def make(h, P, T):
    g = Garment(h); F, R, B, Y = hang(T, h); g.add(F, trunk_place(T, "front_l", seed=4)); g.add(R, trunk_place(T, "front_r", seed=4)); g.add(B, trunk_place(T, "back", seed=9)); g.add(Y, trunk_place(T, "yoke", seed=9))
    S = sleeve_pattern(); hw = lambda v: np.interp(v, [0, .10, .215, SA], [SH, SH + .035, SE, SW]); hc = lambda v: np.full(len(v), CW * 1.06)
    for nm, sd in (("sleeve_l", 1), ("sleeve_r", -1)): g.add(S if sd > 0 else S.mirror(nm), sleeve_place(P, sd, SL, SA, hw, .004, spare=SPARE))
    c = cuff("cuff_l"); g.add(c, sleeve_place(P, 1, SL, SA, hc, v0=SPARE - CH)); g.add(c.mirror("cuff_r"), sleeve_place(P, -1, SL, SA, hc, v0=SPARE - CH))
    g.sew("front_l.cf", "front_r.cf"); g.sew("back.top", "yoke.low"); g.stiffen("front_l.cf", 4, .030); g.stiffen("front_r.cf", 3, .012); g.stiffen("front_l.cf_open", 6, .034); g.stiffen("front_r.cf_open", 6, .034)
    for s in "lr":
        f, n, b = "front_%s." % s, "sleeve_%s." % s, "_" + s; g.sew(f + "side", "back.side" + b); g.sew(f + "sh", "yoke.sh" + b); g.sew(f + "arm", n + "cap_f"); g.sew("back.arm" + b, n + "cap_b"); g.sew("yoke.arm" + b, n + "cap_y"); g.sew(n + "under_f", n + "under_b"); g.sew(n + "hem", "cuff_%s.top" % s); g.sew("cuff_%s.left" % s, "cuff_%s.right" % s)
        for e in (f + "side", "back.side" + b, f + "arm", "back.arm" + b, "yoke.arm" + b, f + "sh", "yoke.sh" + b): g.stiffen(e, 2.5, .010); g.pucker(e, .982, .010)
        g.stiffen(f + "neck", 8, .020); g.pucker(f + "neck", .985, .014); g.pucker("cuff_%s.bottom" % s, .985, .010)
    g.stiffen("yoke.neck", 8, .020); g.pucker("yoke.neck", .97, .014); return tight(g.build(), T)

# ---------------------------------------------------------------- simulation
def arm_turn(side, flex=0, raise_=0, fwd=0):
    """elbow bent, arm lifted sideways, arm swung forward (degrees)"""
    s = "Left" if side > 0 else "Right"; fl = np.array([-.80, 0, -.60 * side]); return {s + "ForeArm": (tuple(fl), flex), s + "Arm": ((0, 1, 0), -raise_ * side) if not fwd else (tuple(fl), fwd)}
class Dress(Wear):
    """Wear, with (1) layers underneath that already know both poses: (A-pose shape, standing shape or None, tris, weights in A, weights standing); (2) colliders bound to the skin (the belt); (3) points that are set on his skin and never simulated (the tucked part).
    When the arms come down they press the body panels against him instead of passing through them: arm_gap = (how far panels stay off the arm's skin, how far the sleeve may stand off it on the side towards the body)"""
    aim = None; f = 0.; arm_gap = None; bound = (); still = None; limbs = None
    def field(self, P):
        co, t = self.man.at(P), self.man.t; A, Z = pose(), stance.pose()
        for a, z, lt, Wa, Wz in self.layers or []:
            y = self.man.carry(a, Wa, A, P)
            if self.aim and z is not None: y = y * (1 - self.f) + self.man.carry(z, Wz, Z, P) * self.f
            t = np.concatenate([t, lt + len(co)]); co = np.concatenate([co, y])
        for B, bt in self.bound: t = np.concatenate([t, bt + len(co)]); co = np.concatenate([co, B(P)])
        return kit.SDF(co, t, **self.kw)
    def fix(self, P):
        if self.still is not None: self.d.x[self.still[0]] = self.still[1](P); self.d.w[self.still[0]] = 0
        return self
    held = None          # (points, Bind, strength): springs to places that move with the skin
    def pins(self):
        if self.held is None: return {}
        i, B, k = self.held; t = B(self.P); return dict(pins=i, a=t, b=t, k=np.full(len(i), float(k)))
    def to(self, turns, steps, frames, **kw):
        keys = set(turns) | set(self.turn); a0 = {k: self.turn.get(k, (turns.get(k, (None, 0))[0], 0)) for k in keys}; a1 = {k: turns.get(k, (a0[k][0], 0)) for k in keys}; t = time.time()
        for s in range(1, steps + 1):
            f = s / steps; P1 = pose(**{k: rot(a0[k][0] if a0[k][1] else a1[k][0], a0[k][1] * (1 - f) + a1[k][1] * f) for k in keys}); self.d.x[:] = self.man.carry(self.d.x, self.W, self.P, P1); self.d.v[:] = 0; self.P = P1; self.sdf = self.field(P1); self.d.clear(self.sdf, .0012, 12); self.fix(P1); self.d.run(frames, self.sdf, **self.pins(), **kw)
        self.turn = {k: v for k, v in a1.items() if v[1]}; self.d.t = time.time() - t; return self
    def part(self):
        """1 = body panel, 2 = sleeve, 0 = on the seam between them"""
        g = self.d.g; s = np.array([n.startswith(("sleeve", "cuff")) for n in g.names])[g.pid]; a = np.zeros(g.nw, bool); b = a.copy(); a[g.wid[~s]] = True; b[g.wid[s]] = True; return np.where(a & b, 0, np.where(b, 2, 1))
    def arms(self):
        """keep panels and sleeves on their own side of each arm"""
        if self.limbs is None or self.limbs[0] is not self.P:
            y = self.man.at(self.P); n = kit.vertex_normals(y, self.man.t); L_ = []
            for s in ("Left", "Right"): w = self.man.W[:, [i for i, q in enumerate(NAMES) if q.startswith((s + "Arm", s + "ForeArm", s + "Hand"))]].sum(1) > .6; L_.append(kit.BVH(y, self.man.t[w[self.man.t].all(1)]))
            self.limbs = (self.P, y, n, L_)
        _, y, vn, L_ = self.limbs; x = self.d.x; k = self.part(); pn, sl = self.arm_gap
        for s, sd, bv in (("Left", 1, L_[0]), ("Right", -1, L_[1])):
            h = self.P.heads["mixamorig:%sArm" % s]; e = self.P.heads["mixamorig:%sForeArm" % s] - h; w = ss(((x - h) @ e / (e @ e) - .30) / .35); j = np.nonzero((k > 0) & (w > 0) & (x[:, 0] * sd > .03))[0]; t, b, d = bv.closest(x[j]); t = bv.tris[t]; c = np.einsum("nk,nkc->nc", b, y[t]); n = np.einsum("nk,nkc->nc", b, vn[t]); n /= np.linalg.norm(n, axis=1, keepdims=True); d = np.where(((x[j] - c) * n).sum(1) < 0, -d, d); w = w[j]
            a = (k[j] == 1) & (d < pn); x[j[a]] += n[a] * (np.minimum(pn - d[a], .010) * w[a])[:, None]; inn = -n[:, 0] * sd; a = (k[j] == 2) & (inn > 0) & (d > sl) & (d < .12); x[j[a]] -= n[a] * (np.minimum(d[a] - sl, .010) * w[a] * ss(inn[a] / .5))[:, None]
        self.d.clear(self.sdf, .003, 6); self.fix(self.P)          # where there is no room for both, the cloth lies on him
    limit = None; far = None          # limit(piece names, uv, pid) -> how far a point may stand off his skin: the vest worn over it presses it flat
    def press(self, most=.007):
        if self.limit is None: return
        if self.far is None: g = self.d.g; l = np.full(g.nw, 9.); np.minimum.at(l, g.wid, self.limit(g)); self.far = (np.nonzero((l < 1) & (self.d.w > 0))[0], l); a = self.man.W[:, [i for i, q in enumerate(NAMES) if "Arm" in q or "Hand" in q]].sum(1) < .5; self.trunk = self.man.t[a[self.man.t].all(1)]
        i, l = self.far; y = self.man.at(self.P); B = kit.BVH(y, self.trunk); x = self.d.x[i]; t, b, d = B.closest(x); c = np.einsum("nk,nkc->nc", b, y[self.trunk[t]]); o = d - l[i]; self.d.x[i] = x + (c - x) * (np.clip(o, 0, most) / np.maximum(d, 1e-6))[:, None]
    def squeeze(self, c, top):
        """worn flat under the arms: what still stands off him further than limit() keeps only the share c of the rest. Everything moves straight towards his skin, so layers keep their order. top: height on the pattern where this has faded out"""
        self.far = None; self.press(0.); i, l = self.far; g, x, T_ = self.d.g, self.d.x, self.d.T; y = self.man.at(self.P); t, b, d = kit.BVH(y, self.trunk).closest(x[i]); q = np.einsum("nk,nkc->nc", b, y[self.trunk[t]]); v = np.zeros(g.nw); v[g.wid] = g.uv[:, 1]; w = (1 - c) * (1 - ss((v[i] - top + .05) / .05)); m_ = np.zeros_like(x); m_[i] = (q - x[i]) * (w * np.maximum(d - l[i], 0) / np.maximum(d, 1e-6))[:, None]
        e = np.concatenate([T_[:, [0, 1]], T_[:, [1, 2]], T_[:, [2, 0]]]); n = np.maximum(np.bincount(e.ravel(), minlength=len(x)), 1)[:, None]; fix = self.d.w <= 0
        for _ in range(4): m_ = .5 * m_ + .5 * np.stack([np.bincount(e[:, 0], m_[e[:, 1], k], len(x)) + np.bincount(e[:, 1], m_[e[:, 0], k], len(x)) for k in range(3)], 1) / n; m_[fix] = 0
        x += m_; return self
    def settle(self, turns, frames, **kw):
        for _ in range(turns): self.arm_gap and self.arms(); self.press(); self.d.run(frames, self.sdf, **self.pins(), **kw)
        return self
    def stand(self, steps, frames, **kw):
        """into the stance in small steps, so a sleeve never jumps through the body panel beside it"""
        T = stance.turns(fingers=False); self.aim = True
        for s in range(1, steps + 1):
            self.f = s / steps; self.to({k: (a, d * self.f) for k, (a, d) in T.items()}, 1, frames, **kw)
            if self.arm_gap: [(self.arms(), self.press(), self.d.run(1, self.sdf, **self.pins(), **kw)) for _ in range(2)]
        return self
def under_vest(T):
    """how far the shirt may stand off him. Under the vest 13 mm at the flanks and 20 mm at the back; in front it is worn in: it settles below the chest and turns back in under the belly instead of spanning the hollows"""
    def lim(g):
        o = np.full(len(g.uv), 9.)
        for i, n in enumerate(g.names):
            if n not in ("front_l", "front_r", "back"): continue
            k = g.pid == i; u, v = g.uv[k].T; f = np.abs(fraction(n, u, v, T)); l = np.where((v < VA - .01) & (f > .42), np.interp(f, [.42, .60, .80, 1.25, 1.6, 2], [.030, .017, .0125, .0125, .019, .021]), 9.)
            if n != "back": h = v - np.interp(np.abs(u), *T.bf.T); a = np.abs(u); l = np.minimum(l, np.where((np.abs(v - VA - .035) < .085) & (a < .20), .0075 + .012 * ss((a - .13) / .07) + .010 * ss((np.abs(v - VA - .035) - .055) / .03), 9.)); l = np.minimum(l, np.where((h > .012) & (h < .115) & (f < .75), .0115 + .012 * ss((f - .45) / .3) + .008 * ss((.032 - h) / .02), 9.))
            o[k] = l
        return o
    return lim
def layer(man, path):
    """a finished garment as a collider in both poses"""
    q = np.load(path if path.endswith(".npz") else HERE + "/cache/%s.npz" % path); a = q["co"].astype(float); t = q["tris"]; z = q["stand"].astype(float) if "stand" in q else None; return a, z, t, man.cloth_weights(a, pose(), t, 10), None if z is None else man.cloth_weights(z, stance.pose(), t, 10)
def keep(path, g, d, **kw): g.place = {}; pickle.dump(dict(g=g, d=d, **kw), open(path, "wb"))
def back(path): return pickle.load(open(path, "rb"))
def unsnag(d, sdf, near=.034, lim=1.7):
    """irons out a tuck that turned over while the seams closed: the cloth round it becomes the smoothest sheet between its neighbours"""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    b = d.B[(np.abs(kit.bend_angles(d.B, d.x)) > lim) & (d.w[d.B].min(1) > 0)]
    if not len(b): return False
    n = len(d.x); f = (cKDTree(d.x[np.unique(b[:, :2])]).query(d.x)[0] < near) & (d.w > 0); e = np.concatenate([d.T[:, [0, 1]], d.T[:, [1, 2]], d.T[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A.data[:] = 1; Lp = sp.diags(np.asarray(A.sum(1)).ravel()) - A; i, c = np.nonzero(f)[0], np.nonzero(~f)[0]
    d.x[i] = np.stack([sl.spsolve(Lp[i][:, i].tocsc(), -(Lp[i][:, c] @ d.x[c, k])) for k in range(3)], 1); d.v[:] = 0; d.rest[f[d.B].all(1)] = 0; d.clear(sdf, .004, 20); print("    ironed out a tuck at", d.x[np.unique(b[:, :2])].mean(0).round(2)); return True

def tucked(g, T, man, welded=True):
    """the points at and below the belt line, bound to his skin 2.6 mm off it"""
    d = depth(T, g.names, g.uv, g.pid); k = np.nonzero(d > -.0012)[0]; f = np.zeros(len(k));
    for i, n in enumerate(g.names[:3]): j = g.pid[k] == i; f[j] = fraction(n, *g.uv[k[j]].T, T)
    x = T.belt(f, np.maximum(d[k], 0));
    if welded: ids, i = np.unique(g.wid[k], return_index=True); x = x[i]
    else: ids = k
    return ids, Bind(man, pose(), x, .0026)
def opening(g, man, T, k, welded=True):
    """the open fronts: from the third button up their edges lie apart on his chest"""
    I, X = [], []
    for n, s in (("front_l", 1), ("front_r", -1)): e = g.eid(n, "cf_open"); v = g.uv[e, 1]; f = np.clip((v - (TOP_V - OPEN_V)) / OPEN_V, 0, 1); I.append(g.wid[e] if welded else e); x = SPREAD * (.15 * f + .85 * f ** .8) * s; z = 1.500 - (1 - f) * OPEN_V * .93; X.append(np.c_[x, np.full(len(x), -.35), z])
    I, i = np.unique(np.concatenate(I), return_index=True); X = np.concatenate(X)[i]; y = man.at(pose()); fi, b, s = kit.BVH(y, man.t).rays(X, np.tile([0, 1., 0], (len(X), 1)), 0, 1.); X[:, 1] += s; return I, Bind(man, pose(), X, .007), k

KW = dict(damping=4, thickness=.0042, friction=.35, self_dist=.0064, max_push=.003, gravity=8)
GAP = (.016, .006)
def dress(d, man, P, T, g, k=60., welded=True): wr = Dress(d, man, P, BOX); wr.bound = [belt_proxy(man, T)]; wr.still = tucked(g, T, man, welded); wr.held = opening(g, man, T, k, welded); wr.limit = under_vest(T); return wr
def sew(h, P, man, T):
    g = make(h, P, T); print("pieces", {p.name: len(p.uv) for p in g.P.values()}); d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = dress(d, man, P, T, g, 40., False); sdf = wr.sdf = wr.field(P); d.clear(sdf); wr.fix(P); np.savez(TRY + "s0.npz", co=d.x, tris=g.tri)
    for k in (20, 100, 600, 3000): d.pk = np.full(len(g.pairs), float(k)); d.run(10, sdf, **wr.pins(), gravity=0, damping=6, thickness=.004, friction=.05, max_speed=1.5, max_push=.002)
    print("    seam gap max %.1f mm" % (np.linalg.norm(d.x[g.pairs[:, 0]] - d.x[g.pairs[:, 1]], axis=1).max() * 1e3)); w = d.weld(); wr = dress(w, man, P, T, g, 60.); wr.sdf = sdf; wr.fix(P); w.run(40, sdf, **wr.pins(), **dict(KW, gravity=4, friction=.05)); [unsnag(w, sdf) and wr.fix(P) and w.run(12, sdf, **wr.pins(), **dict(KW, gravity=5, friction=.05)) for _ in range(3)]; wr.settle(22, 4, **dict(KW, gravity=9.81, friction=.22)); w.report("sewn", sdf); return g, w

# ---------------------------------------------------------------- collar: a folded strip on the settled neckline, laid down once in each pose (idea: ../drifter/collar.py)
def soft(p, it=4):
    p = p.copy()
    for _ in range(it): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return p
def neckline(g, x): return soft(np.concatenate([x[g.wid[g.eid(n, "neck")[::-1]]][1 if k else 0:] for k, n in enumerate(("front_l", "yoke", "front_r"))]))
def strip_place(N, Ln, hs, ang, lean, r=.0050, ctr=(0, .010)):
    """flat strip -> standing on the neckline N, leaning away from the neck, folded over at height hs. ang: how far the fall stands off, lean: how far the stand leans, both along the neck"""
    l = arclen(N); l = l / l[-1] * Ln
    def place(uv):
        s = np.clip(uv[:, 0], 0, Ln); at = lambda s: np.stack([np.interp(np.clip(s, 0, Ln), l, N[:, k]) for k in range(3)], 1); b = at(s); t = at(s + .012) - at(s - .012); t /= np.linalg.norm(t, axis=1, keepdims=True); b += t * (uv[:, 0] - s)[:, None]; o = b - (*ctr, 0); o[:, 2] = 0; o -= t * (o * t).sum(1, keepdims=True); o /= np.linalg.norm(o, axis=1, keepdims=True); up = np.cross(t, o); up *= np.sign(up[:, 2:3]); f = s / Ln
        a = np.radians(np.interp(f, *ang)); v = uv[:, 1]; arc = np.pi - a; w = np.clip((v - hs) / (r * arc), 0, 1); d = np.maximum(v - hs - r * arc, 0); th = w * arc; ln = np.interp(f, *lean); k = np.sqrt(1 - ln ** 2); q = np.minimum(v, hs); return b + o * (ln * q + r * (1 - np.cos(th)) + d * np.sin(a))[:, None] + up * (k * q + r * np.sin(th) - d * np.cos(a))[:, None]
    return place
def collar(gf, xa, xs, man, lay):
    """collar on the fine shirt: garment, A-pose shape, standing shape"""
    N = neckline(gf, xa); Ln = arclen(N)[-1]; H0 = HS + HC; out = spline((Ln + .012, H0 + .026), (Ln * .86, H0 + .010), (Ln * .70, H0 + .001), (Ln / 2, H0), (Ln * .30, H0 + .001), (Ln * .14, H0 + .010), (-.012, H0 + .026)); end = spline((Ln, 0), (Ln - .002, HS), (Ln + .012, H0 + .026)); g = Garment(.0056); LINES["collar"] = [np.c_[np.linspace(.004, Ln - .004, int(Ln / .0056)), np.full(int(Ln / .0056), HS + j)] for j in (0, .006)]
    p = Piece("collar", [("neck", line((0, 0), (Ln, 0))), ("end_r", end), ("fall", out), ("end_l", end[::-1] * (-1, 1) + (Ln, 0))], COLL); pl = lambda N: strip_place(N, Ln, HS, ([0, .14, .30, .5, .70, .86, 1], [34, 36, 40, 30, 40, 36, 34]), ([0, .12, .25, .5, .75, .88, 1], [.62, .50, .30, .12, .30, .50, .62])); g.add(p, pl(N)); g.stiffen("collar.fall", 2, .008); g.pucker("collar.fall", .985, .010); g.build(); LINES.pop("collar"); r = []; rest = None
    for x, z, P in ((xa, 0, pose()), (xs, 1, stance.pose())):
        co, t = man.at(P), man.t; co, t = np.concatenate([co, x]), np.concatenate([t, gf.wid[gf.tri] + len(co)])
        for q in lay: co, t = np.concatenate([co, q[z]]), np.concatenate([t, q[2] + len(co)])
        sdf = kit.SDF(co, t, h=.0045, rc=.003, lo=[-.26, -.26, 1.30], hi=[.26, .22, 1.74]); d = Drape(g, True, pl(neckline(gf, x))(g.uv)); rest = .95 * kit.bend_angles(d.B, d.x) if rest is None else rest; d.rest = rest.copy(); e = g.wid[g.eid("collar", "neck")]; a = d.x[e].copy(); free = g.uv[:, 1] > HS * .6
        for _ in range(40):
            dd, n = sdf(d.x, True); k = free & (dd < .0045); d.x[k] += n[k] * np.minimum(.0045 - dd[k], .003)[:, None]
        kw = dict(thickness=.0034, friction=.4, max_push=.0015, damping=5, self_dist=.0036, max_speed=1.2); d.run(24, sdf, e, a, a, np.zeros(len(e)), gravity=3, **kw); d.run(44, sdf, e, a, a, np.zeros(len(e)), gravity=9.81, **kw); d.report("collar", sdf); x_ = d.x
        E = np.concatenate([d.T[:, [0, 1]], d.T[:, [1, 2]], d.T[:, [2, 0]]]); dg = np.bincount(E.ravel(), minlength=len(x_))[:, None]; ends = np.concatenate([g.uv[g.eid("collar", q)] for q in ("end_l", "end_r")]); m_ = (1 - ss((cKDTree(ends).query(g.uv)[0] - .010) / .010))[:, None] * .7; rim = np.unique(np.concatenate([g.wid[g.eid("collar", q)] for q in ("end_l", "fall", "end_r", "neck")])); m_[rim] = 0
        for _ in range(12):          # clean cut ends: the cloth beside them is smoothed out and no point of the edge sits out of line
            for q in ("end_l", "fall", "end_r"): i = g.wid[g.eid("collar", q)]; x_[i] = soft(x_[i], 1)
            a = np.stack([np.bincount(E[:, 0], x_[E[:, 1], k], len(x_)) + np.bincount(E[:, 1], x_[E[:, 0], k], len(x_)) for k in range(3)], 1) / dg; x_ += m_ * (a - x_)
        r.append(x_.copy())
    return g, r[0], r[1]

# ---------------------------------------------------------------- what is seen of the undershirt at the throat
RIBS = dict(rho=.20, ku=700, kv=1600, ks=50, B=2.0e-5)
def undershirt(man):
    y0, y1, x1 = 1.325, 1.478, .118; b = kit.BVH(man.at(pose()), man.t)
    nl = spline((.092, .245), (.086, .218), (.055, .175), (0, .160)); nl = np.concatenate([nl, m(nl)[1:]]); g = Garment(.0060); p = Piece("undershirt", [("low", line((-x1, 0), (x1, 0))), ("right", line((x1, 0), (x1, .245))), ("sh_r", line((x1, .245), (.092, .245))), ("neck", nl), ("sh_l", line((-.092, .245), (-x1, .245))), ("left", line((-x1, .245), (-x1, 0)))], RIBS)
    def on(q, d=.0022):
        x = np.c_[q[:, 0], np.full(len(q), -.6), y0 + q[:, 1] * .93]; f, _, s = b.rays(x, np.tile([0, 1., 0], (len(x), 1)), 0, 1.); x[:, 1] += np.where(f >= 0, s, np.nanmedian(s)) - d; return x
    g.add(p, on); Ln = arclen(nl)[-1] * .97; g.add(Piece("neckband", [("low", line((0, 0), (Ln, 0))), ("end_a", line((Ln, 0), (Ln, .019))), ("top", line((Ln, .019), (0, .019))), ("end_b", line((0, .019), (0, 0)))], dict(RIBS, rho=.35, B=8e-5)), lambda q: on(np.c_[resample(nl[::-1], 400)[np.clip((q[:, 0] / Ln * 400).astype(int), 0, 400)] + 0]) + np.c_[0 * q[:, 1], -.35 * q[:, 1], .95 * q[:, 1]]); g.sew("neckband.low", "undershirt.neck"); g.build()
    d = Drape(g); crumple(g, d, .0012, .050, 3); wr = Dress(d, man, pose(), dict(h=.0036, rc=.003, lo=[-.16, -.26, 1.28], hi=[.16, .10, 1.66])); hold = np.unique(np.concatenate([g.wid[g.eid("undershirt", e)] for e in ("low", "right", "sh_r", "sh_l", "left")] + [g.wid[g.eid("neckband", e)] for e in ("end_a", "end_b")])); wr.held = (hold, Bind(man, pose(), d.x[hold], .0020), 200.); kw = dict(thickness=.0018, friction=.3, damping=4, max_push=.002, self_dist=.0032)
    wr.sdf = wr.field(pose()); d.clear(wr.sdf, .0016, 20); d.run(40, wr.sdf, **wr.pins(), gravity=6, **kw); d.report("undershirt", wr.sdf); a = d.x.copy(); wr.stand(8, 3, gravity=6, **kw); d.run(20, wr.sdf, **wr.pins(), gravity=6, **kw); d.report("  standing", wr.sdf); s = d.x.copy(); d.x = a; d.save(HERE + "/cache/undershirt.npz", stand=s)
def tuck_under(man, S):
    """the undershirt stays between his skin and the finished shirt, in both poses"""
    f = HERE + "/cache/undershirt.npz"; q = dict(np.load(f)); t = q["tris"]
    for key, P, top in (("co", pose(), S.co), ("stand", stance.pose(), S.stand)):
        x = q[key].astype(float); y = man.at(P); yn = kit.vertex_normals(y, man.t); B = kit.BVH(y, man.t); st = S.wid[S.pt][np.isin(S.pid[S.pt[:, 0]], [S.names.index(n) for n in ("front_l", "front_r", "yoke")])]; U = kit.BVH(top, st)
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); deg = np.maximum(np.bincount(e.ravel(), minlength=len(x)), 1); avg = lambda a: (np.bincount(e[:, 0], a[e[:, 1]], len(x)) + np.bincount(e[:, 1], a[e[:, 0]], len(x))) / deg
        for _ in range(4):          # only in and out, never along the skin: the neckband keeps its line
            k, b, d = B.closest(x); n = np.einsum("nk,nkc->nc", b, yn[man.t[k]]); n /= np.linalg.norm(n, axis=1, keepdims=True); c = np.einsum("nk,nkc->nc", b, y[man.t[k]]); h = ((x - c) * n).sum(1); g_, _, s = U.rays(c - n * .001, n, 0, .05); room = np.where(g_ >= 0, s - .001 - .0022, .05); dn = np.minimum(room - h, 0); near_ = lambda a: [np.minimum.at(a, e[:, i], a[e[:, 1 - i]].copy()) for i in (0, 1)]; near_(dn); near_(dn); w = dn.copy()
            for _ in range(8): w = np.minimum(dn, avg(w))
            w = np.maximum(w, np.minimum(.0008 - h, 0)); x = x + n * w[:, None]
        q[key] = x; print("  undershirt off his skin mm", np.percentile((h + w) * 1e3, [0, 50, 100]).round(1))
    np.savez(f, **q)


# ---------------------------------------------------------------- putting it together
class Sheet:
    """a finished piece of clothing in both poses: welded points co, stand; pattern points uv with piece numbers"""
    def __init__(self, g, a, s): self.co, self.stand, self.uv, self.pt, self.pid, self.wid, self.names = a.copy(), s.copy(), g.uv.copy(), g.tri.copy(), g.pid.copy(), g.wid.copy(), list(g.names); self.edge = {(n, e): g.eid(n, e) for n, p in g.P.items() for e in p.eidx}
    def add(self, o):
        n, m_, k = len(self.co), len(self.uv), len(self.names); self.co, self.stand, self.uv = (np.concatenate(p) for p in ((self.co, o.co), (self.stand, o.stand), (self.uv, o.uv))); self.pt, self.pid, self.wid = np.concatenate([self.pt, o.pt + m_]), np.concatenate([self.pid, o.pid + k]), np.concatenate([self.wid, o.wid + n]); self.names += o.names; self.edge.update({q: e + m_ for q, e in o.edge.items()}); return self
    def strip(self, name, rows, uv):
        """a new narrow piece between rows of existing welded points: rows (r, n) of welded ids, uv (r, n, 2)"""
        r, n = rows.shape; m_ = len(self.uv); i = np.arange(r * n).reshape(r, n) + m_; a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); self.pt = np.concatenate([self.pt, np.c_[a, b, c], np.c_[a, c, d]]).astype(np.int32); self.uv = np.concatenate([self.uv, uv.reshape(-1, 2)]); self.wid = np.concatenate([self.wid, rows.ravel()]); self.pid = np.concatenate([self.pid, np.full(r * n, len(self.names))]); self.names.append(name); self.edge[(name, "a")], self.edge[(name, "b")] = i[0], i[-1]
    def points(self, a, s): n = len(self.co); self.co, self.stand = np.concatenate([self.co, a]), np.concatenate([self.stand, s]); return np.arange(n, n + len(a))
    def normals(self): t = self.wid[self.pt]; return kit.vertex_normals(self.co, t), kit.vertex_normals(self.stand, t)
    def save(self, path, **kw):
        use = np.unique(self.wid); new = np.full(len(self.co), -1); new[use] = np.arange(len(use)); self.co, self.stand, self.wid = self.co[use], self.stand[use], new[self.wid]          # points nothing hangs on any more
        np.savez(path, co=self.co, stand=self.stand, tris=self.wid[self.pt].astype(np.int32), uv=self.uv, ptri=self.pt, pid=self.pid, wid=self.wid, names=np.array(self.names), **{"edge|%s|%s" % k: v for k, v in self.edge.items()}, **kw)
    def at(self, piece, q):
        """places and directions of pattern points in both poses"""
        f = np.nonzero(self.pid[self.pt[:, 0]] == self.names.index(piece))[0]; q = np.asarray(q, float); t, w, _ = kit.BVH(np.c_[self.uv, 0 * self.uv[:, 0]], self.pt[f]).closest(np.c_[q, 0 * q[:, 0]]); i = self.wid[self.pt[f[t]]]; n, k = self.normals(); return [np.einsum("nk,nkc->nc", w, a[i]) for a in (self.co, self.stand, n, k)]
def placket(S, T):
    """the button strip of the left front is doubled and lies on top: it stands 1.8 mm proud, with a turned-in edge (piece lip) down to the right front"""
    w = np.nonzero(S.pid == S.names.index("front_l"))[0]; cf, op = S.edge[("front_l", "cf")], S.edge[("front_l", "cf_open")]; e = np.r_[op, cf[1:]]; old = S.wid[e].copy(); new = S.points(S.co[old], S.stand[old]); m_ = np.isin(S.wid, old) & (S.pid == S.names.index("front_l")); lut = dict(zip(old, new)); S.wid[m_] = [lut[i] for i in S.wid[m_]]
    u, v = S.uv[w].T; d = cKDTree(S.uv[e]).query(S.uv[w])[0]; vb = np.interp(np.abs(u), *T.bf.T); h = .0018 * ss((.0375 - d) / .0085) * ss((v - vb) / .02); ids = S.wid[w]; H = np.zeros(len(S.co)); H[ids] = h; na, ns = S.normals(); S.co += na * H[:, None]; S.stand += ns * H[:, None]
    low = S.wid[S.edge[("front_r", "cf")]]; pos = cKDTree(S.co[np.unique(low)]); d, j = pos.query(S.co[new] - na[new] * H[new][:, None]); low = np.where(d < 1e-6, np.unique(low)[j], -1); f = low < 0; low[f] = S.points(S.co[new[f]] - na[new[f]] * H[new[f]][:, None], S.stand[new[f]] - ns[new[f]] * H[new[f]][:, None])          # the open part has no right front under it
    t = [np.gradient(x[new], axis=0) for x in (S.co, S.stand)]; side = []
    for k, n in zip(t, (na, ns)): b = np.cross(k, n[new]); b /= np.linalg.norm(b, axis=1, keepdims=True); side.append(b)
    q = S.at("front_l", S.uv[e] + (.004, 0)); sg = -np.sign(((q[0] - S.co[new]) * side[0]).sum()); mid = S.points(S.co[new] - na[new] * H[new][:, None] * .5 + side[0] * sg * .0006, S.stand[new] - ns[new] * H[new][:, None] * .5 + side[1] * sg * .0006); y = S.uv[e, 1]; rows = np.stack([new, mid, low]); uv = np.stack([np.c_[np.full(len(y), -PL - k * .001), y] for k in range(3)])
    a, b, c = S.co[rows[0, 0]], S.co[rows[0, 1]], S.co[rows[1, 0]]
    if np.cross(b - a, c - a) @ (side[0][0] * sg) < 0: rows, uv = rows[:, ::-1], uv[:, ::-1]
    S.strip("lip", rows, uv); return S
SPOTS = [("front_l", (0., v)) for v in BUTTONS[1:]] + [("front_r", (-PL - .013, BUTTONS[0]))] + [("front_" + s, ((.150 if s == "l" else -.150), .4135)) for s in "lr"] + [("cuff_" + s, ((1 if s == "l" else -1) * (CW - .020), v)) for s in "lr" for v in (.020, .044)]
BTN = [(0, .0021), (.0021, .0021), (.0030, .0024), (.0036, .0030), (.0045, .0031), (.0052, .0025), (.0053, .0016), (.0048, .0006), (.0030, .0002)]          # 10.6 mm across, rim and dish
def buttons(S):
    """every button in both poses: a turned disc with four holes and a cross of thread, lying flat on the cloth. One more sits on the collar"""
    C, Z, K, N1, N2, U = [], [], [], [], [], []; o = 0; rng = np.random.default_rng(6); sp = SPOTS + [("collar", (S.uv[S.pid == S.names.index("collar"), 0].max() - .014, .015))]; T = []
    n = 24; ph = np.linspace(0, 2 * np.pi, n, endpoint=False); loc = [(0, 0, BTN[0][1])] + [(r * np.cos(a), r * np.sin(a), h) for r, h in BTN[1:] for a in ph]; loc = np.array(loc); t = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)] + [q for i in range(len(BTN) - 2) for k in range(n) for a, b in [(1 + i * n + k, 1 + i * n + (k + 1) % n)] for q in ((a, a + n, b + n), (a, b + n, b))]
    col = np.tile((.30, .27, .20), (len(loc), 1)); r = np.hypot(*loc[:, :2].T); col[r < .0025] *= .42; box = lambda c, d: (np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * (.0014, .00028, .00028) @ np.array([[np.cos(d), np.sin(d), 0], [-np.sin(d), np.cos(d), 0], [0, 0, 1]]) + c, [(0, 1, 3), (0, 3, 2), (4, 7, 5), (4, 6, 7), (0, 5, 1), (0, 4, 5), (2, 3, 7), (2, 7, 6), (1, 5, 7), (1, 7, 3), (0, 2, 6), (0, 6, 4)])
    L_, T_, C_ = [loc], [np.array(t)], [col]
    for d in (.78, -.78): p, q = box((0, 0, .00235), d); T_.append(np.array(q) + sum(len(x) for x in L_)); L_.append(p); C_.append(np.tile((.10, .11, .08), (8, 1)))
    L_, T_, C_ = np.concatenate(L_), np.concatenate(T_), np.concatenate(C_); a16 = np.arange(12) * np.pi / 6
    for piece, uv in sp:
        q = S.at(piece, np.asarray(uv) + .0045 * np.c_[np.cos(a16), np.sin(a16)]); c = S.at(piece, [uv]); tilt = rng.normal(0, .03, 3); turn = rng.uniform(0, 6.28)
        for k, out, nn in ((0, C, N1), (1, Z, N2)):
            z = np.cross(q[k] - q[k].mean(0), np.roll(q[k], -1, 0) - q[k].mean(0)).sum(0); z /= np.linalg.norm(z); m_ = c[2 + k][0]; z = z * np.sign(z @ m_) + tilt; z /= np.linalg.norm(z); x = np.cross((0, 0, 1), z); x /= np.linalg.norm(x); y = np.cross(z, x); x, y = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn); g = max(0., ((q[k] - c[k][0]) @ z).mean()); out.append(c[k][0] + z * (g + (.0014 if piece == "collar" else .0004)) + L_[:, :1] * x + L_[:, 1:2] * y + L_[:, 2:] * z)
        T.append(T_ + o); o += len(L_); K.append(C_ * rng.uniform(.8, 1.1))
    co, st, t = np.concatenate(C), np.concatenate(Z), np.concatenate(T).astype(np.int32); os.makedirs(HERE + "/cache/final", exist_ok=True); np.savez(HERE + "/cache/final/shirt_buttons.npz", co=co.astype(np.float32), stand=st.astype(np.float32), tris=t, col=np.concatenate(K).astype(np.float32), kind="hard", rough=.42, metal=0.); print("  %d buttons" % len(sp)); return sp


TRY = os.environ.get("TRUCKER_SCRATCH", "C:/Users/jorda/AppData/Local/Temp/claude/s/285626338292/scratchpad") + "/shirt/"
STEPS = ("sew", "wear", "fine", "stand", "under", "collar", "parts")
if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); T = Trunk(man); todo = [a for a in sys.argv[1:] if a in STEPS] or STEPS; C = HERE + "/cache/shirt_state_%s.pkl"; os.makedirs(TRY, exist_ok=True)
    if "sew" in todo: g, w = sew(.0110, P, man, T); keep(C % "sew", g, w, T=T); w.save(TRY + "sewn.npz")
    if "wear" in todo:          # days at the wheel: arms forward and bent, arms down, and straight again
        q = back(C % "sew"); g, w, T = q["g"], q["d"], q["T"]; wr = dress(w, man, P, T, g, 40.); kw = dict(KW, plastic=7, yield_angle=.12); S = {}; [S.update(arm_turn(s, flex=62 if s > 0 else 46, fwd=24 if s > 0 else 34)) for s in (1, -1)]; S["Spine1"] = ((1, 0, 0), 7); wr.to(S, 7, 5, **kw); w.report("arms forward", wr.sdf)
        S = {}; [S.update(arm_turn(s, flex=18, raise_=-22 if s > 0 else -19)) for s in (1, -1)]; S["Spine1"] = ((0, 0, 1), 6); wr.to(S, 6, 5, **kw); w.report("arms down", wr.sdf); wr.to({}, 5, 5, **kw); [unsnag(w, wr.sdf, .020, 1.45) and wr.fix(P) and w.run(8, wr.sdf, **wr.pins(), **KW) for _ in range(4)]; wr.settle(10, 4, **dict(kw, plastic=0, gravity=9.81, damping=2.5)); w.report("worn", wr.sdf); keep(C % "wear", g, w, T=T); w.save(TRY + "worn.npz")
    CR = [(.0048, .125, 5), (.0010, .042, 2)]          # flannel that has dried on a chair: large soft creases, few small ones
    if "fine" in todo:
        q = back(C % "wear"); g, w, T = q["g"], q["d"], q["T"]; crumple(g, w, *CR[0]); x = g.subdivide(w.x, w.rest, w.B); tight(g, T); f = Drape(g, True, x); crumple(g, f, *CR[1]); wr = dress(f, man, P, T, g, 12.); sdf = wr.field(P); wr.fix(P); kw = dict(KW, self_dist=.0036, thickness=.0042, gravity=9.81); wr.sdf = sdf; wr.settle(7, 4, **kw); wr.settle(5, 4, **dict(kw, damping=2.5)); wr.squeeze(.35, 9.); f.report("fine", sdf); keep(C % "fine", g, f, T=T); f.save(TRY + "fine.npz")
    if "stand" in todo:
        q = back(C % "wear"); g, w, T = q["g"], q["d"], q["T"]; crumple(g, w, *CR[0]); wr = dress(w, man, P, T, g, 40.); wr.arm_gap = GAP; kw = dict(KW, plastic=3, yield_angle=.15, gravity=9.81); wr.stand(24, 3, **kw); [unsnag(w, wr.sdf, .018, 1.5) and wr.fix(wr.P) and w.run(8, wr.sdf, **wr.pins(), **KW) for _ in range(4)]; wr.settle(14, 4, **dict(kw, plastic=0)); w.report("stand coarse", wr.sdf)
        back(C % "wear")["d"].save(HERE + "/cache/shirt_a.npz", stand=w.x); x = g.subdivide(w.x, w.rest, w.B)
        r = back(C % "fine"); gf, a = r["g"], r["d"]; f = Drape(gf, True, x); f.rest = a.rest.copy(); d1 = dress(f, man, P, T, gf, 12.); wr.d = f; wr.still, wr.held, wr.far = d1.still, d1.held, None; wr.fix(wr.P); kw = dict(KW, self_dist=.0036, thickness=.0042, gravity=9.81); wr.settle(8, 4, **kw); wr.settle(8, 4, **dict(kw, damping=3)); wr.squeeze(.35, 9.); f.report("stand", wr.sdf); keep(C % "stand", gf, a, T=T, stand=f.x); a.save(TRY + "stand.npz", stand=f.x); np.savez(TRY + "stand_s.npz", co=f.x, tris=f.T)
    if "under" in todo: undershirt(man)
    if "collar" in todo: q = back(C % "stand"); u = np.load(HERE + "/cache/undershirt.npz"); c = collar(q["g"], q["d"].x, q["stand"], man, [(u["co"], u["stand"], u["tris"])]); c[0].place = {}; pickle.dump(c, open(C % "collar", "wb"))
    if "parts" in todo:
        q = back(C % "stand"); T = q["T"]; c = back(C % "collar"); S = placket(Sheet(q["g"], q["d"].x, q["stand"]), T); o = Sheet(*c); o.pt = o.pt[:, [0, 2, 1]]; S.add(o); tuck_under(man, S); sp = buttons(S)          # the collar's outer side is the one that shows once it is folded
        P_ = {"patch_%s_%s" % (k, s): np.array(p) * ((1, 1) if s == "l" else (-1, 1)) for k, p in POCKET.items() for s in "lr"}; S.save(HERE + "/cache/shirt.npz", **P_, **{"on_" + k[6:]: np.array("front_" + k[-1]) for k in P_}, **{"mid|front_l": 0., "mid|front_r": 0.}, button_piece=np.array([p for p, _ in sp]), button_uv=np.array([u for _, u in sp])); print("  shirt.npz: %d points, %d triangles" % (len(S.co), len(S.pt)))
    print("%s: %.1fs" % (" ".join(todo), time.time() - t0))
