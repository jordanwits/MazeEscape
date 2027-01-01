"""The solver behind holds.py: closes his hand round a real item mesh. The item is a distance field, the hand its skinned mesh; what is looked for is the item's place and turn in the hand, three bends and a spread per finger
and wrap()'s five numbers for the thumb. Everything in B axes (T-pose, seen from the wrist, metres); costs are millimetres"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import holds_items as HI
from holds_hand import *
D2R = np.pi / 180
PALM = .018          # metres past the wrist joint where his palm begins; the shirt cuff ends at the joint, the watch 8 mm past it on this side
class Grip:
    """one item in one hand. rot0 = the item's turn in the hand to start from (B2U-free: item axes U -> hand axes B), line = (point, direction) of the bar in item axes or None, at = place along it (m) where the middle of the fist goes"""
    def __init__(s, H, F, line=None, solid=None): s.H, s.F, s.line, s.solid = H, F, line, solid; s.prepare()
    def prepare(s):
        H = s.H; s.look = s.look1 = np.array([0, 0, -1.]); s.skinv = np.nonzero(H.lab < 16)[0]; n = H.n; x = H.x; down = -n[:, 2]; s.link = {}; s.pads = {}
        for i, f in enumerate(FINGERS):
            for j in range(3):
                b = 4 + 3 * i + j; q = np.nonzero(H.lab == b)[0]; e = (H.h[b + 1] if j < 2 else H.tail[b]) - H.h[b]; u = ((x[q] - H.h[b]) @ e) / (e @ e); s.link[(f, j)] = q; s.pads[(f, j)] = q[(down[q] > .35) & (u > (.45 if j == 0 else .12)) & (u < (.95 if j < 2 else 2))]
        for j in range(3): q = np.nonzero(H.lab == 1 + j)[0]; s.link[("Thumb", j)] = q; s.pads[("Thumb", j)] = q[(n[q] @ H.pad > (.45 if j == 2 else .2))]
        mid = (H.h[7] + H.h[10]) / 2; s.mid = mid; q = np.nonzero(np.isin(H.lab, (0, 4, 7, 10, 13)))[0]; o = H.k; s.palm = q[(down[q] > .3) & (o * x[q, 0] < o * mid[0] + .012) & (o * x[q, 0] > PALM)]; s.core = s.palm[H.lab[s.palm] == 0]          # core = the palm without the roots of the fingers: these fold down with the fingers, so a bar can touch them and still hang in front of a hollow hand
        s.radius = {}          # a finger link as a capsule: half its breadth
        for f in DIGITS:
            for j in range(3):
                b = 1 + 3 * DIGITS.index(f) + j; q = np.nonzero(H.lab == b)[0]; e = (H.h[b + 1] if j < 2 else H.tail[b]) - H.h[b]; u = ((x[q] - H.h[b]) @ e) / (e @ e); k = (u > .25) & (u < .85); r = np.linalg.norm((x[q] - H.h[b]) - u[:, None] * e, axis=1); s.radius[b] = float(np.median(r[k]))
        T = H.turns(np.zeros(21)); _, _, J = H.chain(T); s.gap0 = {}
        for a, b in zip(FINGERS[:-1], FINGERS[1:]):
            for i in range(3):
                for j in range(3): A, B = 4 + 3 * FINGERS.index(a) + i, 4 + 3 * FINGERS.index(b) + j; s.gap0[(A, B)] = min(s.radius[A] + s.radius[B] + (.0008 if i + j > 2 else -.0012), s.between(J, np.tile(np.eye(3), (17, 1, 1)), A, B) - .0004)
        s.kin = {f: np.concatenate([s.link[(f, 1)], s.link[(f, 2)]]) for f in DIGITS}; s.tips = np.concatenate([s.link[(f, 2)] for f in FINGERS]); s.base = np.nonzero(np.isin(H.lab, (0, 1, 4, 7, 10, 13)) & (down > .1))[0]
    def thin(s, I, mid, box):
        """points on the item near the hand. A ring, a lever or a sharp edge slips in between the corners of the hand, where the distance field alone does not see it: so the item's own points must stay out of the hand as well"""
        p = HI.Surface(I["x"], I["t"], .0016).p; p = p[(abs(p - mid) < box).all(1)]; _, i = np.unique(np.floor(p / .0022).astype(int), axis=0, return_index=True); s.own = p[i]; t = s.H.t; k = (s.H.lab[t] < 16).all(1); s.face = t[k]; n = s.H.n[s.face].sum(1); s.fn = n / np.linalg.norm(n, axis=1, keepdims=True); s.fw = s.H.W[s.face].mean(1); s.fl = s.H.lab[s.face[:, 0]]
    def inhand(s, y, A, Rb, pb):
        """how deep the item's points are in every link of the hand, mm: the deepest and the mean of the three deepest"""
        q = s.k * s.own @ Rb.T + pb; f = y[s.face].mean(1); q = q[((q > f.min(0) - .002) & (q < f.max(0) + .002)).all(1)]; o = np.zeros((16, 2))
        if not len(q): return o
        e, i = cKDTree(f).query(q, distance_upper_bound=.014); k = e < .014; q, i = q[k], i[k]; n = np.einsum("vij,vj->vi", (s.fw[i] @ A.reshape(17, 9)).reshape(-1, 3, 3), s.fn[i]); h = -1e3 * ((q - f[i]) * n).sum(1) - 1e3 * s.slack; k = h > .3
        for b in np.unique(s.fl[i[k]]): v = np.sort(h[k & (s.fl[i] == b)])[::-1]; o[b] = v[0], v[:3].sum() / 3
        return o
    def sideways(s, twist):
        """the index finger presses not with its pad but with the edge that looks towards the thumb: 0 = pad, 1 = half way, large = the side"""
        H = s.H; s.look1 = unit(np.array([0, -twist, -1.])); q = s.link[("Index", 2)]; b = 6; e = H.tail[b] - H.h[b]; u = ((H.x[q] - H.h[b]) @ e) / (e @ e); s.pads[("Index", 2)] = q[(H.n[q] @ s.look1 > .55) & (u > .15)]
    def ends(s, J, A, b): return J[b], J[b + 1] if b % 3 else J[b] + A[b] @ (s.H.tail[b] - s.H.h[b])
    def between(s, J, A, a, b):
        """distance of two link axes"""
        p1, q1 = s.ends(J, A, a); p2, q2 = s.ends(J, A, b); d1, d2, r = q1 - p1, q2 - p2, p1 - p2; a_, e, f = d1 @ d1, d2 @ d2, d2 @ r; c, b_ = d1 @ r, d1 @ d2; dn = a_ * e - b_ * b_; u = np.clip((b_ * f - c * e) / dn, 0, 1) if dn > 1e-14 else 0.; v = (b_ * u + f) / e
        if v < 0: v = 0.; u = np.clip(-c / a_, 0, 1)
        elif v > 1: v = 1.; u = np.clip((b_ - c) / a_, 0, 1)
        w = r + u * d1 - v * d2; return float(np.sqrt(w @ w))
    # ---------- distances to the item
    k = 1.
    slack = 0.          # metres the item is thinner all round while a start is being worked in: his bones are the Drifter's and the flesh on them differs by a few tenths of a millimetre (fingers .25 thinner, tips up to 1 thicker), so the Drifter's grip nearly fits (see ramp)
    held = None          # the field without loose parts, when there are any: that is what the fingers look for
    def d(s, y, Rb, pb, held=False): return s.slack + s.k * HI.sample(s.held if held and s.held is not None else s.F, ((y - pb) @ Rb) / s.k)          # Rb: item axes (U) -> hand axes (B); improper, because the hands of the two worlds differ
    def slope(s, y, Rb, pb):
        q = (y - pb) @ Rb / s.k; e = 6e-4; g = np.stack([HI.sample(s.F, q + e * k) - HI.sample(s.F, q - e * k) for k in np.eye(3)], 1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9); return g @ Rb.T
    def seat(s, Rb, pb, up=np.array([0, 0, 1.]), sink=.0003):
        """moves the item along 'up' until the palm just touches it"""
        y = s.H.x[s.palm]; lo = -.12; hi = .05; f = lambda a: s.d(y, Rb, pb + a * up).min()
        a = lo
        while a < hi and f(a) > .001: a += max(.0004, .5 * f(a))
        lo, hi = a - .004, a + .003
        for _ in range(18):
            m = (lo + hi) / 2
            if f(m) > -sink: lo = m
            else: hi = m
        return pb + lo * up
    def approach(s, Rb, pb, p, way, sink=.0002):
        """brings the open hand (numbers p) and the item together along 'way' until they touch anywhere, palm or fingers"""
        y, _ = s.H.skin(s.H.turns(p), s.skinv); lo, hi = -.16, .10; a = lo
        while a < hi and s.d(y, Rb, pb + a * way).min() > .0006: a += max(.0004, .6 * s.d(y, Rb, pb + a * way).min())
        return pb + (a - .0004) * way
    def close(s, Rb, pb, p, fingers=FINGERS, top=(88., 105., 72.), speed=(1., 1.12, .72)):
        """all three joints of a finger close together; once a link touches, it and the ones before it stop and the rest go on"""
        H = s.H; p = p.copy()
        for f in fingers:
            i = FINGERS.index(f); V = [np.concatenate([s.link[(f, j)]]) for j in range(3)]; g = np.array([-6., 0, 0]); go = np.ones(3, bool); q = p.copy(); al = np.concatenate(V); cut = np.cumsum([0] + [len(v) for v in V])
            while go.any():
                n = np.minimum(g + np.array(speed) * go * 1.5, top); q[4 * i:4 * i + 3] = n; y, _ = H.skin(H.turns(q), al); dd = s.d(y, Rb, pb); hit = [k for k in range(go.argmax(), 3) if dd[cut[k]:cut[k + 1]].min() < (-.0012 if k == 0 else -.0004)]
                if hit: go[:hit[-1] + 1] = False
                else: g = n
                go &= g < np.array(top) - 1e-6
            p[4 * i:4 * i + 3] = g
        return p
    def facing(s, f, y, A, d, Rb, pb):
        """how squarely the pad of a fingertip looks at the surface it touches: 1 = square on"""
        q = s.pads[(f, 2)]; b = 3 + 3 * DIGITS.index(f); w = np.exp(-np.maximum(d[q] - d[q].min(), 0) / 1.5); w /= w.sum(); g = w @ s.slope(y[q], Rb, pb); n = s.H.pad if f == "Thumb" else s.look if f != "Index" else s.look1; return -float((A[b] @ n) @ g / max(np.linalg.norm(g), 1e-9))
    # ---------- the cost
    def three(s, d): return d.min() * .5 + np.partition(d, 2)[:3].mean() * .5 if len(d) > 3 else d.min()
    log = None          # a list: gets the share of every term in the cost
    def cost(s, v, o, full=False):
        """v = item turn (3, radians), item place (3, dm), then the 21 numbers of the hand. o = what this grip asks for, see holds.py"""
        H = s.H; Rb = rotvec(v[:3]) @ o["rot0"]; pb = v[3:6] * .1; p = v[6:].copy(); p[:16] *= 10.; T = H.turns(p); y, (A, t, J) = H.skin(T); r = []; add = r.append; d = np.full(len(y), 9.); d[s.skinv] = s.d(y[s.skinv], Rb, pb) * 1e3; soft = o.get("soft", .3)
        deep = np.maximum(-soft - d[s.skinv], 0); d0 = d; deep = deep if o.get("skip") is None else np.where(np.isin(H.lab[s.skinv], o["skip"]), 0, deep); add(o.get("pen", 3.) * deep); g = {}
        if s.held is not None: d = np.full(len(y), 9.); d[s.skinv] = s.d(y[s.skinv], Rb, pb, True) * 1e3
        for f in FINGERS:
            w = o["touch"].get(f, (0, 0, 0))
            for j in range(3): g[(f, j)] = s.three(d[s.pads[(f, j)]]); add(w[j] * max(min(g[(f, j)], 25), -1))
        g["palm"] = s.three(d[s.palm]); add(o.get("palm", 0) * max(g["palm"], -.5)); g["core"] = s.three(d[s.core]); add(o.get("core", 0) * max(g["core"] - o.get("hollow", 0.), 0)); g[("Thumb", 2)], g[("Thumb", 1)] = s.three(d[s.pads[("Thumb", 2)]]), s.three(d[s.pads[("Thumb", 1)]]); w = o["touch"].get("Thumb", (0, 0, 0)); add(w[2] * max(min(g[("Thumb", 2)], 25), -1)); add(w[1] * (g[("Thumb", 1)] - o.get("thumb2", 1.2)))
        if hasattr(s, "own"): z = s.inhand(y, A, Rb, pb); z = np.maximum(z - .5, 0) * (~np.isin(np.arange(16), o.get("skip") or ()))[:, None]; add(o.get("thinw", 1.6) * z)
        # the hand itself: nothing through anything
        for (a, b), q in s.gap0.items(): e = q - s.between(J, A, a, b); add(2e3 * max(e, 0))
        clear = o.get("clear", .0032)
        for a in (2, 3):
            for b in range(4, 16): e = s.radius[a] * (.92 if a == 3 else 1) + s.radius[b] + clear - s.between(J, A, a, b); add(2.5e3 * max(e, 0))
        P, N = y[s.base], None
        if o.get("fist"):          # finger ends against the palm
            M = (H.W[s.base] @ A.reshape(17, 9)).reshape(-1, 3, 3); N = np.einsum("vij,vj->vi", M, H.n[s.base]); q = y[s.tips]; e, i = cKDTree(P).query(q); h = ((q - P[i]) * N[i]).sum(1); k = (h < .0006) & (e < .014); add(2.5e3 * k * (.0006 - h))
        # natural joints
        b = p[:16].reshape(4, 4); fan = o.get("fan", (0, 0, 0, 0))
        for i, f in enumerate(FINGERS):
            z = o.get("rest", {}).get(f)
            if z is not None: add(.12 * (b[i, :3] - z)); add([.15 * b[i, 3]]); continue
            add([o.get("outer", .07) * (b[i, 2] - (.6 * b[i, 1] + 4)), .10 * (b[i, 3] - fan[i]), .3 * max(b[i, 3] - 8, 0), .3 * max(-b[i, 3] - 8, 0)]); add(o.get("bendw", .004) * (b[i, :3] - o.get("bend", (55, 60, 38))))
            for j, (lo, hi) in enumerate(o.get("limits", ((-5, 88), (2, 104), (2, 70)))): add([.3 * max(lo - b[i, j], 0), .3 * max(b[i, j] - hi, 0)])
        for i in range(3):
            if o.get("rest", {}).get(FINGERS[i]) is None and o.get("rest", {}).get(FINGERS[i + 1]) is None: add(o.get("even", .02) * (b[i, :2] - b[i + 1, :2]))
        th = p[16:]; v0 = o.get("thumb0", V0); add(o.get("thumbw", 5.) * (th[:3] - v0[:3])); add(3. * (th[3:] - v0[3:])); add([40 * max(th[3] - 1.0, 0), 40 * max(-.1 - th[3], 0), 40 * max(-th[4] - .05, 0), 40 * max(th[4] - 1.25, 0)])
        # the item in the hand
        add(o.get("turn", .1) * v[:3] / D2R)
        if s.line is not None:
            c0, ax = s.line; a = Rb @ ax; c = s.k * Rb @ c0 + pb; m = c + a * ((s.mid - c) @ a); along = (s.mid - c) @ a; add([o.get("slide", .3) * 1e3 * (along - s.k * o["at"])])
            if o.get("wrap", 1):          # thumb round the bar from the wrist side, against the fingers, next to the index finger
                e1 = np.cross(np.cross(a, (H.k * -1, 0, 0)), a); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1); e2 *= -np.sign(e2[2]); side = lambda q: np.arctan2((q - m) @ e2, (q - m) @ e1); end = J[3] + A[3] @ (H.tail[3] - H.h[3]); most = lambda q, lo, hi: max(lo - q, 0) + max(q - hi, 0); win = o.get("window", ((-.5, .6), (.8, 1.9), (1.6, 2.9))); add([50 * most(side(J[2]), *win[0]), 50 * most(side(J[3]), *win[1]), 50 * most(side(end), *win[2])])
                si = ((y[s.kin["Index"]] - m) @ a).max(); add([o.get("beside", 2.) * 1e3 * (((y[s.link[("Thumb", 2)]] - m) @ a).mean() - si - o.get("past", .005))])
        for f, w in o.get("face", {"Thumb": .85}).items(): add([30 * max(w - s.facing(f, y, A, d, Rb, pb), 0)])
        for f_ in o.get("extra", ()): add(f_(s, dict(v=v, p=p, y=y, A=A, t=t, J=J, d=d, Rb=Rb, pb=pb, g=g)))
        if s.log is not None: s.log[:] = [float((np.asarray(q, float) ** 2).sum()) for q in r]
        r = np.concatenate([np.atleast_1d(np.asarray(q, float)).ravel() for q in r]); return (r, dict(p=p, y=y, A=A, t=t, J=J, d=d0, Rb=Rb, pb=pb, g=g, T=T)) if full else r
    def solve(s, o, v, free=None, n=40, say=""):
        """least squares over the numbers named in free (all of them if None)"""
        free = np.arange(27) if free is None else np.asarray(free)
        def fun(w): u = v.copy(); u[free] = w; return s.cost(u, o)
        lo = np.r_[[-1.6] * 3, [-3.] * 3, np.tile([-2.5, -.5, -.5, -1.6], 4), [-1.9] * 3, -.25, -.2]; hi = np.r_[[1.6] * 3, [3.] * 3, np.tile([9.2, 10.8, 8., 1.6], 4), [1.9] * 3, 1.15, 1.4]; w0 = np.clip(v[free], lo[free] + 1e-3, hi[free] - 1e-3); q = least_squares(fun, w0, bounds=(lo[free], hi[free]), diff_step=2e-4, max_nfev=n, x_scale=np.r_[[.1] * 3, [.05] * 3, [1.] * 16, [.3] * 5][free], ftol=1e-4, xtol=1e-5); u = v.copy(); u[free] = q.x; return u, 2 * q.cost
    def ramp(s, o, v, free=None, thinner=(.0005, .00025), n=8):
        """works the Drifter's grip in: the item thinner at first, then growing to its real surface while the fingers give way. Small steps: after big ones he gets stuck inside it"""
        for q in thinner: s.slack = q; v = s.solve(o, v, free, n)[0]
        s.slack = 0.; return s.solve(o, v, free, 24)
    def polish(s, o, v, c, free=None, tries=3, seed=1):
        """a few knocks out of the hole the solver sits in; the best one is finished"""
        rnd = np.random.default_rng(seed); free = np.arange(27) if free is None else np.asarray(free); size = np.r_[[.05] * 3, [.03] * 3, np.tile([.7, .8, .8, .2], 4), [.15] * 3, .15, .2]
        for _ in range(tries):
            w = v.copy(); w[free] += (rnd.normal(size=27) * size)[free]; w, e = s.solve(o, w, free, 22)
            if e < c: v, c = w, e
        w, e = s.solve(o, v, free, 40); return (w, e) if e < c else (v, c)
V0 = np.array([.848, .318, .536, .28, .63])
