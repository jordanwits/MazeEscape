"""The Clown's one-piece carnival suit: cut from flat pattern for a heavier man, sewn on him, worn, and saved in the bind pose.

python suit.py [sew wear hang fine patches] [--h=.0155] [--out=suit]        no stage = all of them in this order (about 7 minutes; sew .5, wear 2, hang .5, fine 4 with three threads); every stage leaves its state in cache/suit_<stage>.pkl
python suit.py --rough                                                       the same with coarse cloth and few poses (40 s), for trying a cut; writes cache/suit_rough.npz
writes cache/suit.npz (tailor's layout + W, col, edge|<piece>|rim = open edges, line|front, line|back = the whole centre seams from neck to crotch, line|neck) and cache/patches.npz

Pattern: seen from outside, metres, v up, v = 0 at the suit's crotch, u = 0 on the centre seams, which are the colour change. His left pieces end in _l (dots), the right ones in _r (stripes).
Trunk and legs are cut apart at the waist (v = VW), with the print running through."""
import cloth as CL
from cloth import *
import design, pickle, prints
from posing import rot
OPT = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--")); ROUGH = "rough" in OPT; H = float(OPT.get("h", .022 if ROUGH else .0155)); OUT = OPT.get("out", "suit_rough" if ROUGH else "suit")
P = body.bind(); J = design.J; X_, Y_, Z_ = (1, 0, 0), (0, 1, 0), (0, 0, 1); BOX = dict(h=.009, rc=.009, lo=[-.85, -1.0, .05], hi=[.85, .80, 2.35])

# ------------------------------------------------------------------------------------------------ sizes
ZC = .965                                                  # height of the suit's crotch (his own: 1.031)
W, HW, CF, CB = .395, .410, .065, .125                     # quarter chest, quarter hip, crotch extensions front and back
VW, EX = .400, .060                                        # waist seam; spare length of the trunk above it (it bags over the waist)
E = .065                                                   # spare width gathered into the neck, a quarter
VA, TIP, NK = .585 + EX, (.272 + E, .862 + EX), .130 + E   # underarm, shoulder tip, half neck
VNP, VNF, VNB = .935 + EX, .835 + EX, .945 + EX            # neck: shoulder point, front centre, back centre
INL = .625                                                 # crotch to gather along the cloth (straight: .510)
KW, GW = (.450, .475), (.365, .385)                        # width of the leg panels (front, back) at the knee and at the gather
GZ = design.SHIN_GATHER_Z + .020                          # the elastic sits 2 cm higher than planned: the balloon hangs 7 cm over it, and the ragged frill has to show below that
BAND, BH, FR, FH = .410, .026, .350, .128                  # shin elastic; frill: half its top edge, length
SL, SA, SW, SH = .672, .537, .295, .175                    # sleeve: length, underarm height, half bicep, half hem
CUFF, CH = .245, .028
NECK, NH = .600, .016                                      # neck band: length, height
TWIST = dict(band_l=22., band_r=-15., cuff_l=-26., cuff_r=18.)          # degrees: how far each gather is turned round the limb, so that leg and sleeve hang twisted

# ------------------------------------------------------------------------------------------------ pattern
def split_v(p, v):
    """cuts an outline line where it passes height v -> (first part, second part)"""
    k = np.nonzero((p[:-1, 1] - v) * (p[1:, 1] - v) <= 0)[0][0]; a, b = p[k], p[k + 1]; m = a + (b - a) * ((v - a[1]) / (b[1] - a[1])); return np.concatenate([p[:k + 1], m[None]]), np.concatenate([m[None], p[k + 1:]])

def panels(front):
    c = CF if front else CB; k, g = (KW[0], GW[0]) if front else (KW[1], GW[1]); m = (HW - c) / 2; nb = VNF if front else VNB; d = 0 if front else -.018
    side = spline((m + g / 2, -INL), (m + k / 2, -.45), (m + k / 2 + .004, -.25), (HW + .010, -.05), (HW, .10), (W + .004, .34), (W, VA)); lo, up = split_v(side, VW); a0 = np.array([W, VA]); t = np.array(TIP)
    arm = spline((W, VA), (W - .030, VA + .022), (W - .052, VA + .075), (t[0] - .006, VA + .16), (t[0] - .008, t[1] - .055), TIP); sh = line(TIP, (NK, VNP))
    neck = spline((NK, VNP), (NK - .022, VNP - .042), (NK * .5, nb + .008), (0, nb)) if front else spline((NK, VNP), (NK * .72, VNP + .004), (NK * .4, nb - .001), (0, nb))
    U = [("waist", line((0, VW), up[0])), ("side", up), ("arm", arm), ("sh", sh), ("neck", neck), ("rise", line((0, nb), (0, VW)))]
    rise = np.concatenate([line((0, VW), (0, .13)), spline((0, .13), (-.004, .072), (-.022, .026), (-c * .62, .004 + d * .5), (-c, d))[1:]]); ins = spline((-c, d), (-c + .028, -.10), (m - k / 2, -.36), (m - g / 2, -INL))
    D = [("hem", line((m - g / 2, -INL), (m + g / 2, -INL))), ("side", lo), ("waist", line(lo[-1], (0, VW))), ("rise", rise), ("inseam", ins)]
    return Piece("front_l" if front else "back_r", U, COTTON), Piece("leg_f_l" if front else "leg_b_r", D, COTTON)

def sleeve():
    cap = spline(*[(x * SW, SA + (SL - SA) * y) for x, y in [(1, 0), (.83, .16), (.60, .52), (.33, .86), (0, 1)]]); up = spline((SH, 0), (SH + (SW - SH) * .62, SA * .30), (SW, SA))
    return Piece("sleeve_l", [("hem", line((-SH, 0), (SH, 0))), ("under_b", up), ("cap_b", cap), ("cap_f", cap[::-1] * (-1, 1)), ("under_f", up[::-1] * (-1, 1))], COTTON)

def frill(name, seed, gone=None):
    """the ragged hem below the shin elastic: tongues 45 to 75 mm long. gone = (from, to) share of the round where the hem is nearly torn off"""
    r = np.random.default_rng(seed); n = 10; w = r.uniform(.75, 1.3, n); c = np.cumsum(w) / w.sum(); c = c - .5 * w / w.sum(); top = r.uniform(.062, .086, n - 1); top[0] = top[-1] = .072; end = r.uniform(-.004, .022, n)
    if gone: k = (c > gone[0]) & (c < gone[1]); end[k] = r.uniform(.050, .066, k.sum()); top = np.maximum(top, np.maximum(end[1:], end[:-1]) + .012)
    e = rags(-FR * 1.18, FR * 1.18, top, end, r.uniform(.022, .034, n - 1), seed, fray=.004, widths=w, tip=.018, warp_=(.006, .10)); y = FH + .012
    return torn(name, [("bottom", e), ("right", line(e[-1], (FR, y))), ("top", line((FR, y), (-FR, y))), ("left", line((-FR, y), e[0]))], COTTON, {"top", "left", "right"})

PATCH_AT = {}                                              # patch -> (piece it is sewn on, outline on that piece)
def _quad(c, w, h, turn, seed):
    """four sides of a patch cut by eye: no right angle, no straight line"""
    r = np.random.default_rng(seed); q = np.array([(-w, -h), (w, -h), (w, h), (-w, h)]) / 2 * (1 + r.uniform(-.05, .05, (4, 2))); a = np.radians(turn); q = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + c; return resample(np.r_[q, q[:1]], 200)[:-1]
PATCH_AT["patch_grey"] = ("leg_f_r", _quad((-.150, -.225), .120, .200, 3., 4)); PATCH_AT["patch_yellow"] = ("leg_f_l", _quad((.222, .178), .098, .096, -6., 9))

# ------------------------------------------------------------------------------------------------ the body to dress
_F = {}
def flesh1():
    if not _F: _F["f"] = flesh(1)
    return _F["f"]
def boots_solid():
    """co, tris, W of both boots in the bind pose"""
    if "b" in _F: return _F["b"]
    f = C_ + "boot_solid.npz"
    if os.path.exists(f): d = np.load(f); _F["b"] = (d["co"].astype(float), d["tris"].astype(np.int32), d["W"].astype(float)); print("boots: boot_solid.npz"); return _F["b"]
    d = np.load(C_ + "proto_boot.npz"); X, T, V, o = [], [], [], 0
    for sd, n in ((1, "Left"), (-1, "Right")): w = np.zeros((len(d["co"]), len(NAMES))); w[:, IX[n + "Leg"]] = d["shin"]; w[:, IX[n + "Foot"]] = 1 - d["shin"]; X.append(d["co"] * (sd, 1, 1)); T.append((d["tris"] if sd > 0 else d["tris"][:, [0, 2, 1]]) + o); V.append(w); o += len(w)
    _F["b"] = (np.concatenate(X), np.concatenate(T).astype(np.int32), np.concatenate(V)); print("boots: proto_boot.npz"); return _F["b"]
def carry(x, W, P0, P1): A = np.einsum("vb,bij->vij", W, P0.A); r = np.linalg.solve(A, (x - W @ P0.t)[..., None])[..., 0]; return P1.skin(r, W)
def collider(Q):
    """body without feet, and the boots, in pose Q"""
    c, t, w = flesh1(); x = Q.skin(c, w); keep = ~np.isin(w.argmax(1), [IX[n] for n in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")]); co, tr, bw = boots_solid(); return np.concatenate([x, carry(co, bw, P, Q)]), np.concatenate([t[keep[t].all(1)], tr + len(x)]).astype(np.int32)
def shells(Q):
    """the same as separate closed shells: whole body, boots"""
    c, t, w = flesh1(); co, tr, bw = boots_solid(); return [(Q.skin(c, w), t), (carry(co, bw, P, Q), tr)]
_R = {}
def limb_ring(bone, f, ph, off, Q=P, convex=True):
    """points round a limb at share f of the bone, `off` outside the skin. ph in radians: 0 = outside (away from the middle), pi/2 = behind on both sides"""
    s = "Left" if bone.startswith("Left") else "Right"; nx = dict(ForeArm="Hand", Leg="Foot")[bone[len(s):]]; a, b = J[bone], J[s + nx]; c = a + (b - a) * f; t = (b - a) / np.linalg.norm(b - a); sd = 1 if s == "Left" else -1
    n = np.array([-t[2] * sd, 0, t[0] * sd]); n /= np.linalg.norm(n); n *= np.sign(n[0] * sd); k = np.cross(t, n); k *= np.sign(k[1])
    key = (bone, round(f, 3))
    if key not in _R:
        C, T, V = flesh1(); x = P.skin(C, V); own = np.isin(V.argmax(1), [IX[q] for q in (bone, s + nx, s + "Arm" if "Arm" in bone else s + "UpLeg")]); bv = kit.BVH(x, T[own[T].all(1)]); q = np.linspace(0, 2 * np.pi, 72, endpoint=False); D = np.cos(q)[:, None] * n + np.sin(q)[:, None] * k; i, _, l = bv.rays(c + D * .25, -D, 0, .25); r = np.where(i >= 0, .25 - l, .04)
        from scipy.ndimage import gaussian_filter1d as gf
        _R[key] = gf(r, 1.5, mode="wrap")
    r = np.interp(np.mod(ph, 2 * np.pi), np.linspace(0, 2 * np.pi, 73), np.r_[_R[key], _R[key][:1]]) + off; return c + (np.cos(ph) * r)[:, None] * n + (np.sin(ph) * r)[:, None] * k

NC, NN = np.array([0, -.106, 1.862]), np.array([0, -.586, .81]) / np.hypot(.586, .81); NB_ = np.cross(NN, (1, 0, 0))
def neck_ring(a, h=0.):
    """the neck opening: an oval tipped forwards, about 28 mm of air round the neck. a = 0 in front, pi behind, + = his left; h = height over it"""
    c, s = np.cos(a), np.sin(a); b = np.where(c > 0, .110, .084); return NC + np.outer(np.broadcast_to(h, len(a)), NN) + s[:, None] * np.array([.122, 0, 0]) - (c * b)[:, None] * NB_ + (.006 * np.abs(s) ** 3)[:, None] * np.array([0, 0, 1.])

# ------------------------------------------------------------------------------------------------ start shape
def width_at(p, v):
    o = p.outline; b = np.roll(o, -1, 0); lo = np.full(len(v), 1e9); hi = np.full(len(v), -1e9)
    for a, c in zip(o, b):
        if abs(a[1] - c[1]) < 1e-9: continue
        t = (v - a[1]) / (c[1] - a[1]); m = (t >= -1e-6) & (t <= 1 + 1e-6); x = a[0] + t * (c[0] - a[0]); lo[m] = np.minimum(lo[m], x[m]); hi[m] = np.maximum(hi[m], x[m])
    return lo, hi
ZS = lambda x: np.interp(np.abs(x), [0, .06, .09, .12, .15, .18, .21, .26, .30], [1.90, 1.895, 1.885, 1.873, 1.860, 1.838, 1.820, 1.785, 1.750]); YC = lambda z: np.interp(z, [.9, 1.2, 1.45, 1.6, 1.75, 1.85], [-.015, .0, .0, -.015, -.050, -.080])
def leg_c(z, side):
    s = "Left" if side > 0 else "Right"; h, k, a = J[s + "UpLeg"], J[s + "Leg"], J[s + "Foot"]; f = np.clip((h[2] - z) / (h[2] - k[2]), 0, 1)[:, None]; g = np.clip((k[2] - z) / (k[2] - a[2]), 0, 1.3)[:, None]; return h + (k - h) * f + (a - k) * g
def trunk(u, v, z, front, side, w):
    y = -1 if front else 1; a = np.pi / 2 * np.clip(u / w, -.35, 1.); A, B = np.interp(z, [.95, 1.2, 1.56], [.245, .235, .240]), np.interp(z, [.95, 1.25, 1.56], [.190, .180, .185]); return np.c_[side * A * np.sin(a), YC(z) + y * B * np.abs(np.cos(a)) ** .62 * np.sign(np.cos(a)), z], a, B
def place_leg(base, front, side, dx):
    def go(q):
        u, v = q[:, 0] * dx, q[:, 1]; o = base.outline; lo, hi = width_at(base, np.clip(v, o[:, 1].min() + 1e-5, o[:, 1].max() - 1e-5)); y = -1 if front else 1; z = np.where(v < 0, ZC + v * (ZC - GZ) / INL, ZC + v * .985); t = 1 - np.clip((u - lo) / np.maximum(hi - lo, 1e-6), 0, 1); c = leg_c(z, side)
        R = np.interp(z, [.3, .44, .55, .68, .9, 1.05], [.110, .125, .150, .150, .145, .140]); ph = np.pi * (.01 + .98 * t); c[:, 0] += side * .012 * ss((z - .6) / .3); leg = np.c_[c[:, 0] + side * R * np.cos(ph), c[:, 1] + y * R * np.sin(ph), z]; pel, _, _ = trunk(u, v, z, front, side, np.interp(v, [0, .1, .4], [HW, HW, W])); b = ss((v + .02) / .13)[:, None]; return leg * (1 - b) + pel * b
    return go
def place_top(front, side, dx):
    bend = .70; top = .935; y = -1 if front else 1
    def go(q):
        u, v = q[:, 0] * dx, VW + (q[:, 1] - VW) * (top - VW) / (VNP - VW); z = ZC + np.minimum(v, bend) * .985; k = np.clip((v - bend) / (top - bend), 0, 1); th = k * np.pi / 2; pel, a, B = trunk(u, v, z, front, side, W); s = u * (TIP[0] - E) / TIP[0]; zb = ZC + bend * .985
        Z = np.where(v <= bend, z, zb + (ZS(s) + .020 - zb) * np.sin(th) ** .9); Y = YC(Z) + y * B * np.abs(np.cos(a)) ** .62 * np.sign(np.cos(a)) * np.cos(th) ** .8; return np.c_[pel[:, 0] * (1 - k) + side * s * k, Y, Z]
    return go
def place_sleeve(side, turn):
    n = "Left" if side > 0 else "Right"; a, e, w = J[n + "Arm"], J[n + "ForeArm"], J[n + "Hand"]; ax = np.array([a + (side * .035, 0, .012), e, w]); l = arclen(ax); far = l[1] + design.WRIST * (l[2] - l[1]) - .015
    def go(q):
        u, v = q[:, 0] * side, q[:, 1]; d = np.clip((SL - v) / SL * (far + .03) - .03, 0, l[-1]); f = lambda d: np.stack([np.interp(np.clip(d, 0, l[-1]), l, ax[:, k]) for k in range(3)], 1); c = f(d); t = f(d + .05) - f(d - .05); t /= np.linalg.norm(t, axis=1, keepdims=True)
        n_ = np.c_[-t[:, 2] * side, np.zeros(len(t)), t[:, 0] * side]; n_ /= np.linalg.norm(n_, axis=1, keepdims=True); bk = np.cross(t, n_) * side; bk *= np.sign(bk[:, 1:2]); w_ = np.interp(v, [0, SA * .30, SA, SL], [SH, SH + (SW - SH) * .62, SW, SW]); R = w_ / np.pi * 1.0; ph = np.clip(u / w_, -1, 1) * np.pi * .985 + np.radians(turn) * (1 - np.clip(v / SA, 0, 1)); return c + R[:, None] * (np.cos(ph)[:, None] * n_ + np.sin(ph)[:, None] * bk)
    return go
def place_ring(bone, f0, f1, half, h0, h1, off, turn, pleat=None):
    """a strip laid round a limb: v from h0 (share f0 of the bone) to h1 (share f1). u = 0 outside, + = behind on his left"""
    sd = 1 if bone.startswith("Left") else -1
    def go(q):
        ph = q[:, 0] * sd / half(q[:, 1]) * np.pi * .985 + np.radians(turn); t = (q[:, 1] - h0) / (h1 - h0); a, b = limb_ring(bone, f0, ph, 0), limb_ring(bone, f1, ph, 0); c0, c1 = (J[bone] + (J[bone.replace("ForeArm", "Hand") if "Arm" in bone else bone.replace("Leg", "Foot")] - J[bone]) * f for f in (f0, f1)); x = a + (b - a) * t[:, None]; c = c0 + (c1 - c0) * t[:, None]; n = x - c; n /= np.linalg.norm(n, axis=1, keepdims=True); return x + n * (off(q) if callable(off) else off + 0 * t)[:, None]
    return go
SHARE = lambda z: float((J["LeftLeg"][2] - z) / (J["LeftLeg"][2] - J["LeftFoot"][2]))
PLEAT = lambda q: .5 * (1 + wave(q[:, 0], .058, 5)) * (1 - ss((q[:, 1] - .045) / (FH - .02)) * .55)
def split_edge(p, name, f, a, b):
    """one edge becomes two: the first share f of it is called a, the rest b"""
    E_ = []
    for n, q in p.edges:
        if n == name: r = resample(q, 400); k = int(round(400 * f)); E_ += [(a, r[:k + 1]), (b, r[k:])]
        else: E_.append((n, q))
    r = Piece(p.name, E_, p.mat); r.h = getattr(p, "h", None); return r

def make(h):
    g = Doubled(h); g.areas = [(n, P_, 5.) for n, P_ in PATCH_AT.values()]; FU, FL = panels(True); BU, BL = panels(False)
    for s, side in (("l", 1), ("r", -1)):
        n = "Left" if side > 0 else "Right"
        for up, lo, front in ((FU, FL, True), (BU, BL, False)):
            flip = (s == "r") == front; nu, nl = ("front_" if front else "back_") + s, ("leg_f_" if front else "leg_b_") + s; cp = lambda p, nm: p.mirror(nm) if flip else Piece(nm, p.edges, p.mat); g.add(cp(up, nu), place_top(front, side, -1 if flip else 1)); q = cp(lo, nl)
            if nl == "leg_f_l": q = torn(nl, q.edges, q.mat, {e for e, _ in q.edges}, holes=[rip((.282, -.425), .036, .040, 12, .18)])
            if nu == "front_r": p_ = g.P[nu]; r_ = torn(nu, p_.edges, p_.mat, {e for e, _ in p_.edges}, holes=[rip((-.333, VA - .085), .018, .052, 31, .12)]); g.P[nu] = r_
            g.add(q, place_leg(lo, front, side, -1 if flip else 1))
        S = sleeve(); g.add(S if side > 0 else S.mirror("sleeve_r"), place_sleeve(side, TWIST["cuff_" + s]))
        R = lambda nm, w, h_, mat, k: (lambda p: (setattr(p, "h", h * k), p)[1])((lambda p: p if side > 0 else p.mirror(nm + "_r"))(Piece(nm + "_l", [("bottom", line((-w, 0), (w, 0))), ("right", line((w, 0), (w, h_))), ("top", line((w, h_), (-w, h_))), ("left", line((-w, h_), (-w, 0)))], mat)))
        half = lambda w: lambda v: np.full(len(v), w); g.add(R("cuff", CUFF / 2, CH, ELASTIC, .55), place_ring(n + "ForeArm", design.WRIST + .05, design.WRIST - .04, half(CUFF / 2), 0, CH, .005, TWIST["cuff_" + s])); zt = GZ
        b = R("band", BAND / 2, BH, ELASTIC, .55); g.add(split_edge(b, "top", .5, "top_a", "top_b"), place_ring(n + "Leg", SHARE(zt - BH), SHARE(zt), half(BAND / 2), 0, BH, .011, TWIST["band_" + s]))
        f = frill("frill_l", 7, None) if side > 0 else frill("frill_l", 23, (.30, .68)).mirror("frill_r"); f.sewn = {"top", "left", "right"}; f.h = h * .62; hb = lambda v: np.interp(v, [0, FH + .012], [FR * 1.18, FR]); g.add(f, place_ring(n + "Leg", SHARE(zt - BH - .095), SHARE(zt - BH), hb, .02, FH + .012, lambda q: .014 + .026 * PLEAT(q) + .040 * ss((FH - q[:, 1]) / .10), TWIST["band_" + s]))
        w = NECK / 4; N = Piece("neck_l", [("bottom", line((0, 0), (NECK / 2, 0))), ("back", line((NECK / 2, 0), (NECK / 2, NH))), ("rim", line((NECK / 2, NH), (0, NH))), ("front", line((0, NH), (0, 0)))], COTTON); N = N if side > 0 else N.mirror("neck_r"); N.h = h * .55; N = split_edge(N, "bottom", .53 if side > 0 else .47, "bot_a", "bot_b")
        g.add(N, lambda q: neck_ring(q[:, 0] / (NECK / 2) * np.pi, (q[:, 1] - NH)))
    for s in "lr":
        a, b = ("a", "b") if s == "l" else ("b", "a")
        for u, v in (("front_%s.side", "back_%s.side"), ("front_%s.sh", "back_%s.sh"), ("leg_f_%s.side", "leg_b_%s.side"), ("leg_f_%s.inseam", "leg_b_%s.inseam"), ("front_%s.waist", "leg_f_%s.waist"), ("back_%s.waist", "leg_b_%s.waist"), ("front_%s.arm", "sleeve_%s.cap_f"), ("back_%s.arm", "sleeve_%s.cap_b"), ("sleeve_%s.under_f", "sleeve_%s.under_b"), ("sleeve_%s.hem", "cuff_%s.top"), ("cuff_%s.left", "cuff_%s.right"),
                     ("band_%s.left", "band_%s.right"), ("frill_%s.left", "frill_%s.right"), ("frill_%s.top", "band_%s.bottom"), ("leg_b_%s.hem", "band_%s.top_" + a), ("leg_f_%s.hem", "band_%s.top_" + b), ("front_%s.neck", "neck_%s.bot_" + a), ("back_%s.neck", "neck_%s.bot_" + b)): g.sew(u % s, v % s)
    g.sew("front_l.rise", "front_r.rise"); g.sew("back_l.rise", "back_r.rise"); g.sew("leg_f_l.rise", "leg_f_r.rise"); g.sew("leg_b_l.rise", "leg_b_r.rise"); g.sew("neck_l.front", "neck_r.front"); g.sew("neck_l.back", "neck_r.back")
    for s in "lr":
        for n in ("front_", "back_", "leg_f_", "leg_b_"): g.pucker(n + s + ".rise", .97, .012); g.stiffen(n + s + ".rise", 3, .010); g.pucker(n + s + ".side", .97, .012)
        g.stiffen("front_%s.arm" % s, 2.5, .010); g.stiffen("back_%s.arm" % s, 2.5, .010)
        for n, f in (("back_", .84), ("leg_b_", .84), ("front_", 1.0), ("leg_f_", 1.0)): g.pucker(n + s + ".waist", f, .016); g.stiffen(n + s + ".waist", 2.5, .012)
        g.stiffen("neck_%s.rim" % s, 6, .03)
    return g

# ------------------------------------------------------------------------------------------------ weights
ALLOW = {}
for s, n in (("l", "Left"), ("r", "Right")):
    tor = ["Hips", "Spine", "Spine1", "Spine2", n + "Shoulder", n + "Arm", n + "UpLeg"]
    for k in ("front_", "back_"): ALLOW[k + s] = tor
    for k in ("leg_f_", "leg_b_"): ALLOW[k + s] = ["Hips", "Spine", n + "UpLeg", n + "Leg"]
    ALLOW["sleeve_" + s] = [n + "Shoulder", n + "Arm", n + "ForeArm", "Spine2"]; ALLOW["cuff_" + s] = [n + "ForeArm"]; ALLOW["band_" + s] = ALLOW["frill_" + s] = [n + "Leg"]; ALLOW["neck_" + s] = ["Spine2", n + "Shoulder"]
def smooth_w(W, L, it):
    for _ in range(it): W = .5 * W + .5 * (L @ W)
    return W
def cloth_w(g, x, T, reach=.05):
    """each piece listens only to its own bones; then smoothed over `reach` metres"""
    CF_, CT_, CW_ = flesh1(); b = P.skin(CF_, CW_); dom = CW_.argmax(1); V = np.zeros((g.nw, CW_.shape[1])); cnt = np.zeros(g.nw)
    for i, n in enumerate(g.names):
        ok = np.isin(dom, [IX[k] for k in ALLOW[n]]); t = CT_[ok[CT_].all(1)]; v = np.unique(g.wid[g.pid == i]); ti, bb, _ = kit.BVH(b, t.astype(np.int32)).closest(x[v]); w = np.einsum("nk,nkb->nb", bb, CW_[t[ti]]); m = np.zeros(CW_.shape[1]); m[[IX[k] for k in ALLOW[n]]] = 1; w = w * m; V[v] += w / w.sum(1, keepdims=True); cnt[v] += 1
    V /= cnt[:, None]; L = smoother(T, g.nw); e = np.linalg.norm(x[T[:, 0]] - x[T[:, 1]], axis=1).mean(); V = smooth_w(V, L, int(2 * (reach / e) ** 2)); return V / V.sum(1, keepdims=True)

def weights(g, x, T):
    """Drawn, not copied: a bare body has sharp borders between two legs or arm and flank, hanging cloth has not. x in the bind pose.
    Trunk: spine bones linear in height. Both thighs 50/50 on the seams of the crotch, the groin bend 14 cm wide in front, 20 behind, the knee over 20 cm, the elbow over 15.
    At most one leg, two neighbours of the spine, one shoulder and one arm have a say at any point"""
    W_ = cloth_w(g, x, T); L = smoother(T, g.nw); e = np.linalg.norm(x[T[:, 0]] - x[T[:, 1]], axis=1).mean(); rounds = lambda reach: int(2 * (reach / e) ** 2); z, y, ax = x[:, 2], x[:, 1], np.abs(x[:, 0]); pt = lambda *n: np.isin(np.arange(g.nw), of(g, *n)); sl = pt("sleeve", "cuff"); trunk_ = pt("front", "back", "neck"); leg = pt("leg_", "band", "frill"); H, S0, S1, S2 = (IX[n] for n in ("Hips", "Spine", "Spine1", "Spine2"))
    # arms: everything that is not arm or shoulder goes to the spine by height
    seam = np.nonzero(sl & trunk_)[0]; pits = np.array([seam[x[seam, 0] * s > 0][np.argmin(z[seam[x[seam, 0] * s > 0]])] for s in (1, -1)]); k = ss((.26 - cKDTree(x[pits]).query(x)[0]) / .13)[:, None]; W_ = W_ + (smooth_w(W_, L, rounds(.11)) - W_) * k
    A = np.zeros_like(W_)
    for s in ("Left", "Right"):
        a, f, h = J[s + "Arm"], J[s + "ForeArm"], J[s + "Hand"]; u = (x - f) @ (f - a) / np.linalg.norm(f - a); v = (x - f) @ (h - f) / np.linalg.norm(h - f); d = np.where(u + v > 0, v, u); el = ss((d + .075) / .15); tot = W_[:, IX[s + "Arm"]] + W_[:, IX[s + "ForeArm"]]; A[:, IX[s + "Arm"]] = tot * (1 - el); A[:, IX[s + "ForeArm"]] = tot * el; A[:, IX[s + "Shoulder"]] = W_[:, IX[s + "Shoulder"]]
    m = np.minimum(A[:, IX["LeftShoulder"]], A[:, IX["RightShoulder"]]); A[:, IX["LeftShoulder"]] -= m; A[:, IX["RightShoulder"]] -= m; rest = 1 - A.sum(1)
    nodes = np.array([1.25, 1.38, 1.52, 1.69]); q = np.interp(z + .10 * np.clip(-y - .10, 0, .1), nodes, np.arange(4.)); i = np.minimum(q.astype(int), 2); fr = q - i; n_ = np.arange(g.nw); sp_ = np.zeros((g.nw, 4)); sp_[n_, i] = 1 - fr; sp_[n_, i + 1] = fr; A[:, [H, S0, S1, S2]] += sp_ * rest[:, None]
    # legs
    V = np.zeros_like(W_); left = np.zeros(g.nw); cnt = np.zeros(g.nw)
    for k_, n in enumerate(g.names): i = np.unique(g.wid[g.pid == k_]); left[i] += n.endswith("_l"); cnt[i] += 1
    left /= cnt; low = trunk_ | leg; mid = np.nonzero((left > .01) & (left < .99) & (z < 1.30))[0]; dc = cKDTree(x[mid]).query(x)[0]; bot = mid[z[mid] < z[mid].min() + .085]; dl = cKDTree(x[bot]).query(x)[0]; other = .5 * (1 - ss(dc / .10)); lf = np.where(left > .5, 1 - other, other); lf[mid] = .5
    f = ss((.05 - y) / .13); out = ss((ax - .15) / .06); hz = J["LeftUpLeg"][2]; zc = f * (hz - .095 + .42 * ax) + (1 - f) * (hz - .070 + .26 * ax); hw = f * .072 + (1 - f) * .102; zc = zc + (hz - .006 - zc) * out; hw = hw + (.096 - hw) * out; th = ss((zc + hw - z) / (2 * hw)) * (.40 + .60 * ss(dl / .126)) * (leg | (trunk_ & ~sl)); th = np.where(z < 1.02, np.maximum(th, 0), th)
    for s, sh in (("Left", lf), ("Right", 1 - lf)): kz = J[s + "Leg"]; bk = ss((y - kz[1]) / .06); kn = ss((kz[2] + .100 - .012 * bk - z) / .200); V[:, IX[s + "UpLeg"]] = th * sh * (1 - kn); V[:, IX[s + "Leg"]] = th * sh * kn
    r = 1 - V.sum(1); W_ = V + A * r[:, None]; W_ = smooth_w(W_, L, rounds(.022)); hard = np.isin(n_, of(g, "band", "frill"))
    for s, k_ in (("Left", "l"), ("Right", "r")): i = of(g, "band_" + k_, "frill_" + k_); W_[i] = 0; W_[i, IX[s + "Leg"]] = 1; i = of(g, "cuff_" + k_); W_[i] = 0; W_[i, IX[s + "ForeArm"]] = 1
    S_ = smooth_w(W_, L, rounds(.018)); W_[~hard & ~pt("cuff")] = S_[~hard & ~pt("cuff")]; W_[W_ < 2e-3] = 0; return W_ / W_.sum(1, keepdims=True)

# ------------------------------------------------------------------------------------------------ poses he wears the suit in
def arms(fwd, flex, inn=0, side=(1, -1), up=0):
    T = {}
    for s in side: n = "Left" if s > 0 else "Right"; T[n + "Arm"] = rot(Z_, -inn * s) @ rot(X_, -fwd) @ rot(Y_, (8 + up) * s); T[n + "ForeArm"] = rot((-.8, 0, -.6 * s), flex)
    return T
def legs(l, lk, r, rk): return dict(LeftUpLeg=rot(X_, -l), LeftLeg=rot(X_, lk), RightUpLeg=rot(X_, -r), RightLeg=rot(X_, rk))
def spine(bow=0, twist=0, lean=0): return {n: rot(Z_, twist / 3) @ rot(Y_, lean / 3) @ rot(X_, b + bow / 3) for n, b in (("Spine", 3), ("Spine1", 5), ("Spine2", 5))}
def full(**k):
    T = dict(Spine=rot(X_, 3), Spine1=rot(X_, 5), Spine2=rot(X_, 5), Neck=rot(X_, 5), Head=rot(X_, -14)); T.update({"LeftArm": rot(Y_, -16), "RightArm": rot(Y_, 16)}); T.update(k); return T
def stand_t(): return dict(Spine=rot(X_, 6), Spine1=rot(X_, 11), Spine2=rot(X_, 13), Neck=rot(X_, 14), Head=rot(X_, -26), **body.both("Arm", Y_, 8), **body.both("ForeArm", X_, -22), **body.both("UpLeg", X_, -10), **body.both("Leg", X_, 18), **body.both("Foot", X_, -8))
import scipy.spatial.transform as st_
def mixT(A, B, f):
    o = {}
    for k in sorted(set(A) | set(B)): a = st_.Rotation.from_matrix(A.get(k, np.eye(3))); b = st_.Rotation.from_matrix(B.get(k, np.eye(3))); o[k] = (st_.Rotation.from_rotvec((b * a.inv()).as_rotvec() * f) * a).as_matrix()
    return o

class Go:
    """walks the dressed body from pose to pose with the cloth simulated on it"""
    def __init__(s, g, d, W, hold, k): s.g, s.d, s.W, s.T, s.P, s.i, s.k, s.lift = g, d, W, full(), P, hold, k, body.LIFT; s.sdf = None
    def field(s): cx, ct = collider(s.P); s.body = (cx, ct); s.sdf = kit.SDF(cx, ct, **BOX); return s.sdf
    def to(s, T, steps, frames, lift=body.LIFT, **kw):
        T0, l0 = s.T, s.lift; t = time.time()
        for i in range(1, steps + 1):
            Q = body.JPose(mixT(T0, T, i / steps), lift=l0 + (lift - l0) * i / steps); s.d.x[:] = carry(s.d.x, s.W, s.P, Q); s.d.v[:] = 0; s.P = Q; s.field(); s.d.clear(s.sdf, .002, 12); s.run(frames, **kw)
        s.T, s.lift = T, lift; s.d.t = time.time() - t
    def run(s, frames, to=None, **kw): a = s.d.x[s.i].copy(); s.d.run(frames, s.sdf, s.i, a, a if to is None else to, s.k, **kw)

# ------------------------------------------------------------------------------------------------ stages
if "B" in OPT: COTTON["B"] = float(OPT["B"])
F_ = C_ + "suit_%s" + ("_rough" if ROUGH else "") + ".pkl"
def keep(stage, g, d, **more): pl = g.place; g.place = {}; pickle.dump(dict(g=g, x=d.x, rest=d.rest, **more), open(F_ % stage, "wb")); g.place = pl
def back(stage):
    q = pickle.load(open(F_ % stage, "rb")); d = Drape(q["g"], True, q["x"]); d.rest[:] = q["rest"]; return q["g"], d, q
def of(g, *names): return np.unique(g.wid[np.isin(g.pid, [i for i, n in enumerate(g.names) if n.startswith(names)])])
def holds(g):
    """what sits still on him: elastics at shin and wrist, the rim of the neck, and the places where the waist catches on him. -> points, stiffness, which of them are waist tacks"""
    a = of(g, "band", "cuff"); n = np.unique(np.concatenate([g.wid[g.eid("neck_" + s, "rim")] for s in "lr"])); r = []
    for s in "lr":
        for p, f in (("front_", (.10, .42, .80)), ("back_", (.08, .45, .90))): e = g.wid[g.eid(p + s, "waist")]; r += [e[int(round((k + (.05 if s == "r" else 0)) * (len(e) - 1)))] for k in f]
    r = np.setdiff1d(np.array(r), np.r_[a, n]); return np.r_[a, n, r], np.r_[np.full(len(a), 300.), np.full(len(n), 300.), np.full(len(r), 90.)], np.r_[np.zeros(len(a) + len(n), bool), np.ones(len(r), bool)]
SOLVE = dict(damping=4, thickness=.006, friction=.40, max_push=.003, max_speed=3)

def sew(h):
    g = make(h); g.build(); print("suit: %d points, %.2f m2, %.2f kg" % (len(g.uv), g.area.sum(), (g.area * g.mat["rho"]).sum()), {p.name: len(p.uv) for p in g.P.values()}, flush=True); cx, ct = collider(P); sdf = kit.SDF(cx, ct, **BOX); assert np.isfinite(sdf.d).all()
    g.x = g.x + kit.vertex_normals(g.x, g.tri) * (heights(g) * [n[:5] != "frill" for n in g.names][0])[:, None]; d = Drape(g, welded=False); d.rest[:] = kit.bend_angles(d.B, np.c_[g.uv, heights(g)]) * MEM; d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); hold = np.nonzero(np.isin(g.pid, [i for i, n in enumerate(g.names) if n[:4] in ("band", "cuff")]))[0]; rim = np.concatenate([g.eid("neck_" + s, "rim") for s in "lr"]); I = np.unique(np.r_[hold, rim]); d.clear(sdf, .006); a = d.x[I].copy()
    for k in (20, 100, 600, 3000): d.pk = np.full(len(g.pairs), float(k)); d.run(10, sdf, I, a, a, np.full(len(I), 200.), gravity=0, damping=6, thickness=.006, friction=.05, max_speed=1.5, max_push=.002)
    gp = np.linalg.norm(d.x[g.pairs[:, 0]] - d.x[g.pairs[:, 1]], axis=1); d.report("sewn", sdf); print("    seam gap max %.1f mm" % (gp.max() * 1e3)); w = d.weld(); crumple(g, w, .0040, .12, 3); remember(g, w, memory, MEM)
    i, k, tk = holds(g); kw = dict(SOLVE, self_dist=.62 * h); a = w.x[i].copy(); b = a.copy(); r = np.random.default_rng(4); b[tk, 2] = 1.345 + r.uniform(-.018, .018, tk.sum()); w.run(20, sdf, i, a, b, k, gravity=4, **kw); w.run(40, sdf, i, b, b, k, gravity=9.81, **kw); w.report("settled", sdf); keep("sew", g, w)

# folds set by years of wear, drawn on the flat cloth: (points, half width, height, seed); right pieces that are mirrored count u from the centre seam as negative. No two alike
FOLDS = dict(
    front_r=[([(-.375, .70), (-.22, .56), (-.03, .43)], .034, 1.0, 1), ([(-.30, .84), (-.20, .72), (-.04, .60)], .030, .75, 2), ([(-.38, .50), (-.24, .435), (-.10, .455)], .030, .9, 3), ([(-.13, .90), (-.15, .74), (-.11, .58)], .026, .55, 4)],
    front_l=[([(.02, .60), (.18, .52), (.37, .455)], .036, .95, 5), ([(.36, .72), (.24, .66), (.10, .69)], .028, .7, 6), ([(.05, .455), (.17, .425), (.30, .43)], .028, .8, 7), ([(.17, .92), (.21, .78), (.19, .60)], .032, .8, 8)],
    back_r=[([(.07, .86), (.10, .66), (.06, .44)], .034, 1.0, 9), ([(.23, .80), (.20, .62), (.23, .43)], .030, .8, 10), ([(.38, .70), (.31, .56), (.34, .43)], .030, .8, 11), ([(.36, .50), (.22, .445), (.08, .47)], .026, .6, 12)],
    back_l=[([(-.05, .92), (-.14, .70), (-.13, .44)], .036, 1.0, 13), ([(-.36, .72), (-.27, .58), (-.29, .43)], .030, .85, 14), ([(-.22, .84), (-.10, .60), (.0, .48)], .028, .6, 15)],
    leg_f_r=[([(-.01, .08), (-.17, .14), (-.36, .24)], .032, .9, 16), ([(.02, -.02), (-.15, .015), (-.33, .07)], .032, .9, 17), ([(-.02, -.10), (-.16, -.20), (-.33, -.24)], .034, .8, 18), ([(-.38, -.33), (-.20, -.38), (.0, -.35)], .032, 1.0, 19), ([(-.02, -.44), (-.18, -.47), (-.37, -.43)], .030, .9, 20), ([(-.34, -.56), (-.18, -.585), (.02, -.55)], .032, 1.0, 21), ([(-.24, .36), (-.28, .22), (-.25, .06)], .030, .6, 22)],
    leg_f_l=[([(.0, .16), (.16, .20), (.35, .33)], .034, .9, 23), ([(-.01, .03), (.15, .07), (.34, .12)], .030, .9, 24), ([(.02, -.07), (.10, -.22), (.27, -.31)], .036, 1.0, 25), ([(-.03, -.34), (.14, -.41), (.33, -.44)], .034, 1.0, 26), ([(.36, -.53), (.20, -.57), (.0, -.53)], .032, 1.0, 27), ([(.06, .38), (.12, .26), (.09, .10)], .028, .55, 28)],
    leg_b_r=[([(.02, .06), (.17, .02), (.36, .09)], .036, 1.0, 29), ([(-.06, -.04), (.12, -.10), (.34, -.07)], .036, .95, 30), ([(-.04, -.30), (.14, -.34), (.37, -.29)], .032, 1.0, 31), ([(.36, -.40), (.18, -.43), (-.02, -.39)], .032, 1.0, 32), ([(-.04, -.55), (.14, -.59), (.36, -.54)], .032, .9, 33), ([(.14, .38), (.17, .24), (.15, .10)], .032, .8, 34), ([(.30, .38), (.32, .22), (.36, .12)], .030, .7, 35)],
    leg_b_l=[([(-.03, .03), (-.18, -.02), (-.37, .05)], .036, 1.0, 36), ([(.06, -.09), (-.14, -.15), (-.34, -.12)], .034, .9, 37), ([(.04, -.33), (-.15, -.38), (-.37, -.33)], .034, 1.0, 38), ([(-.34, -.46), (-.16, -.48), (.02, -.44)], .030, .9, 39), ([(-.09, .38), (-.11, .22), (-.07, .09)], .032, .8, 40), ([(-.25, .39), (-.23, .26), (-.27, .13)], .030, .7, 41)],
    sleeve_r=[([(-.20, .46), (.0, .39), (.20, .45)], .030, .9, 42), ([(-.22, .33), (.0, .29), (.22, .34)], .028, 1.0, 43), ([(-.20, .22), (.02, .20), (.22, .24)], .026, .9, 44), ([(.22, .10), (.0, .085), (-.22, .11)], .026, .9, 45)],
    sleeve_l=[([(-.22, .44), (.0, .43), (.22, .37)], .032, .9, 46), ([(-.22, .30), (.0, .33), (.22, .27)], .028, 1.0, 47), ([(-.20, .19), (.0, .175), (.20, .21)], .028, .9, 48), ([(-.22, .10), (.05, .08), (.22, .10)], .024, .8, 49)])
DEEP = float(OPT.get("deep", .028)); MEM = float(OPT.get("mem", .8))
def memory(n, uv):
    """height of the cloth's rest shape over the flat sheet, metres, + = outwards"""
    if n[:5] == "frill": return .014 * wave(uv[:, 0], .062, 5) * (1 - .55 * ss((uv[:, 1] - .055) / .07))
    return DEEP * drawn(uv, FOLDS[n], .22) if n in FOLDS else np.zeros(len(uv))
def heights(g): return np.concatenate([memory(n, g.uv[g.pid == i]) for i, n in enumerate(g.names)])

def wear(h):
    """he lives in it: four poses with the cloth creasing, ending in the pose he stands in"""
    g, w, _ = back("sew"); W_ = weights(g, w.x, w.T); i, k, tk = holds(g); go = Go(g, w, W_, i, k); kw = dict(SOLVE, self_dist=.62 * h, plastic=14, yield_angle=.07, gravity=8); n, m = (4, 4) if ROUGH else (7, 5)
    go.to(full(**arms(48, 90, 20), **legs(48, 80, 30, 62), **spine(38, 20)), n, m, **kw); w.report("mallet", go.sdf); look_at(g, w, go, "mallet")
    go.to(full(**arms(-15, 30, 0, (1,)), **arms(100, 40, 0, (-1,)), **legs(-18, 34, 48, 40), **spine(4, -30, 7)), n, m, **kw); w.report("stride", go.sdf); look_at(g, w, go, "stride")
    go.to(full(**arms(60, 70, 0, (1,)), **arms(-10, 45, 0, (-1,)), **legs(34, 52, -14, 40), **spine(16, 24, -8)), n, m, **kw); w.report("other", go.sdf); look_at(g, w, go, "other")
    go.to(stand_t(), n - 1, m, LIFT_ST, **kw); w.report("stand", go.sdf); keep("wear", g, w, W=W_)
LIFT_ST = body.LIFT - .018; ST = body.stand()

def look_at(g, w, go, tag): np.savez(C_ + "suit_pose_%s.npz" % tag, co=w.x, tris=w.T, bx=go.body[0], bt=go.body[1], col=prints.paint(g.names, g.pid, g.uv, g.wid, g.nw))

def standing(g, d, W_):
    i, k, tk = holds(g); go = Go(g, d, W_, i, k); go.T, go.lift, go.P = stand_t(), LIFT_ST, ST; go.field(); return go

DEPTH, PUSH = float(OPT.get("depth", 2.5)), float(OPT.get("push", .011))
def hang(h):
    """the folds are made deeper (they came out of the wearing, only too shallow to be seen from 5 m), and hang again until they lie like cloth"""
    g, w, q = back("wear"); go = standing(g, w, q["W"]); kw = dict(SOLVE, self_dist=.62 * h, gravity=9.81, damping=2.5); go.run(24, **kw); w.report("hang", go.sdf)
    m = np.isin(np.arange(g.nw), of(g, "band", "cuff", "neck", "frill")).astype(float); L = smoother(w.T, g.nw)
    for _ in range(int(.06 / h * 4)): m = np.maximum(m, .90 * (L @ m))
    p95 = lambda f: np.subtract(*np.percentile(f, [95, 5])) * 1e3; first = None
    n = kit.vertex_normals(w.x, w.T); hv = np.bincount(g.wid, heights(g), g.nw) / np.maximum(np.bincount(g.wid, minlength=g.nw), 1) / DEEP; hv[of(g, "frill")] = 0
    for _ in range(12): n = L @ n
    big = np.ones(g.nw); big[of(g, "leg_f")] = 1.9; big[of(g, "back", "leg_b")] = 1.5; big[of(g, "sleeve")] = .6
    for _ in range(8): big = L @ big
    for _ in range(int(.0008 / h ** 2)): hv = .5 * hv + .5 * (L @ hv)
    w.x = w.x + n / np.linalg.norm(n, axis=1, keepdims=True) * (PUSH * big * hv * (1 - np.clip(m * 1.4, 0, 1)))[:, None]          # the large pulls, drawn by hand on the flat pieces
    for r in range(3):          # in three steps, so that the folds can get out of each other's way
        w.x, f = deepen(w.x, w.T, 1 + (DEPTH ** (1 / 3) - 1) * (1 - np.clip(m * 1.4, 0, 1))); first = first or p95(f); w.x, lo = lift(w.x, w.T, shells(ST), .005); w.x = kit.f64(w.x); w.v[:] = 0; metric(w); bent(w); w.clear(go.sdf, .004); go.run(8 if r < 2 else 24, **dict(kw, damping=4))
    print("  folds, valley to ridge (5..95%%): %.0f mm -> %.0f" % (first, p95(deepen(w.x, w.T, 1)[1]))); w.report("deep", go.sdf); keep("hang", g, w, W=q["W"]); return

def fine(h):
    g, w, q = back("hang"); W_ = q["W"]; metric(w); su, sv = w.K[:, 4].copy(), w.sv.copy()
    if not ROUGH: w, W_ = finer(g, w, W_); w.K[:, 4] = np.tile(su, 4); w.sv[:] = np.tile(sv, 4); crumple(g, w, .0012, .045, 5); lips(g, w, seed=2); go = standing(g, w, W_); kw = dict(SOLVE, self_dist=.31 * h, thickness=.004, gravity=9.81); go.run(12, plastic=6, yield_angle=.06, **kw); go.run(16, **kw); w.report("fine", go.sdf)
    save(g, w, W_)

AGAIN, CREASE = float(OPT.get("again", 1.7)), float(OPT.get("crease", .0035))          # the fine cloth gives back some of the depth: once more; height of the small creases
def save(g, w, W_):
    """from the pose he stands in back to the bind pose by the weights that are saved, clear of the body in both"""
    T = w.T; x = soften_edges(w.x, T); tidy = lambda V: (lambda V: (V / V.sum(1, keepdims=True)).astype(np.float32).astype(float))(np.where(V < 2e-3, 0, V)); W_ = tidy(weights(g, carry(x, W_, ST, P), T))
    plain = np.isin(np.arange(g.nw), of(g, "band", "cuff", "neck", "frill")).astype(float); L = smoother(T, g.nw)
    for _ in range(4): plain = np.maximum(plain, .8 * (L @ plain))
    away = lambda x: np.min([kit.BVH(a, t).closest(x)[2] for a, t in shells(ST)], 0) - .0045
    x, h_ = deepen(x, T, 1 + (AGAIN - 1) * (1 - plain), room=away(x)); n = kit.vertex_normals(x, T); x = x + n * (CREASE * (creases(x) - .15) * (1 - plain))[:, None]; h1 = deepen(x, T, 1)[1]; print("  folds, valley to ridge (5..95%%): %.0f mm -> %.0f; small creases on %.0f%% of the cloth" % (np.subtract(*np.percentile(h_, [95, 5])) * 1e3, np.subtract(*np.percentile(h1, [95, 5])) * 1e3, 100 * (creases(x) > .3).mean()))
    grp = lambda *n: T[np.isin(g.pid[g.tri[:, 0]], [i for i, k in enumerate(g.names) if k.startswith(n)])]; arm = [np.unique(g.wid[np.concatenate([g.eid(p + s_, "arm") for p in ("front_", "back_")])]) for s_ in "lr"]; mids = np.unique(g.wid[np.concatenate([g.eid(p + s_, "rise") for p in ("leg_f_", "leg_b_") for s_ in "lr"])])
    kp = cKDTree(x[np.concatenate(arm)]).query(x)[0] < .045; kc = cKDTree(x[mids]).query(x)[0] < .040
    for s_ in "lr": x, a, b = push_apart(x, T, grp("sleeve_" + s_, "cuff_" + s_), grp("front_", "back_", "leg_"), keep=kp); print("    sleeve_%s and trunk: %d points in each other -> %d" % (s_, a, b))
    x, a, b = push_apart(x, T, grp("leg_f_l", "leg_b_l"), grp("leg_f_r", "leg_b_r"), keep=kc); print("    leg and leg: %d -> %d" % (a, b))
    for r in range(3): x, a = lift(x, T, shells(ST), .004); y, b = lift(carry(x, W_, ST, P), T, shells(P), .004); x = carry(y, W_, P, ST)
    for r in range(9):          # fold through fold: opened, in both poses, a little wider each time, without going back into the body
        q = dict(rounds=20, rings=3 + r // 2, k=min(.6 + .05 * r, .9)); x, a, b = untangle(x, T, **q); x, _ = lift(x, T, shells(ST), .004); x, f = unpierce(x, T, shells(ST)); y, c, e = untangle(carry(x, W_, ST, P), T, **q); y, _ = lift(y, T, shells(P), .004); y, h = unpierce(y, T, shells(P)); x = carry(y, W_, P, ST); a, f = crossing_points(x, T)[1], sum(edges_through(x, T, k) for k in shells(ST)); print("    folds in each other: stand -> %d, bind -> %d; edges through body or boots: %d, %d" % (a, crossing_points(y, T)[1], f, h), flush=True)
        if a + f + h + crossing_points(y, T)[1] == 0: break
    y = y.astype(np.float32).astype(float); x = carry(y, W_, P, ST)
    clearance(y, T, shells(P), "bind", ["body", "boots"]); clearance(x, T, shells(ST), "stand", ["body", "boots"]); print("  cloth through cloth: bind %d edges, stand %d" % (len(self_cuts(y, T)), len(self_cuts(x, T)))); w.x = y.astype(np.float32)
    fl = lambda a, e: g.wid[g.eid(a, e)]
    def line_(a, b): p, q = fl(a + "_l", "rise"), fl(b + "_l", "rise"); return np.concatenate([p, q[1:] if p[-1] == q[0] else q])
    rims = {"edge|%s|rim" % n: np.concatenate([g.eid(n, k) for k in p.eidx if k not in p.sewn]) for n, p in g.P.items() if hasattr(p, "sewn") and set(p.eidx) - p.sewn}; rims.update({"edge|cuff_%s|rim" % s_: g.eid("cuff_" + s_, "bottom") for s_ in "lr"})
    put(C_ + OUT + ".npz", lambda f: w.save(f, **rims, W=W_.astype(np.float32), col=prints.paint(g.names, g.pid, g.uv, g.wid, g.nw).astype(np.float32), **{"line|front": line_("front", "leg_f"), "line|back": line_("back", "leg_b"), "line|neck": np.concatenate([fl("neck_l", "rim"), fl("neck_r", "rim")])})); print("  %s: %d points, %d triangles" % (OUT, len(y), len(T)), flush=True)

# ------------------------------------------------------------------------------------------------ patches, big stitches, rags
class OnSuit:
    """places on the finished suit by the flat coordinates of a piece: point, outward normal, weights; holes are bridged"""
    def __init__(s, f):
        from scipy.interpolate import LinearNDInterpolator as LI
        s.d = np.load(f); s.x = s.d["co"].astype(float); s.T = s.d["tris"]; s.W = s.d["W"].astype(float); L = smoother(s.T, len(s.x)); n = kit.vertex_normals(s.x, s.T)
        for _ in range(4): n = L @ n
        s.n, s.LI, s.f, s.names = n, LI, {}, [str(k) for k in s.d["names"]]
    def __call__(s, piece, uv):
        if piece not in s.f: m = s.d["pid"] == s.names.index(piece); w = s.d["wid"][m]; s.f[piece] = s.LI(s.d["uv"][m], np.c_[s.x[w], s.n[w], s.W[w]]), cKDTree(s.d["uv"][m]), np.c_[s.x[w], s.n[w], s.W[w]]
        F, tr, V = s.f[piece]; q = np.asarray(uv, float); r = F(q.reshape(-1, 2)); bad = np.isnan(r[:, 0]); r[bad] = V[tr.query(q.reshape(-1, 2)[bad])[1]]; n = r[:, 3:6] / np.linalg.norm(r[:, 3:6], axis=1, keepdims=True); W_ = r[:, 6:]; return r[:, :3].reshape(q.shape[:-1] + (3,)), n.reshape(q.shape[:-1] + (3,)), (W_ / W_.sum(1, keepdims=True)).reshape(q.shape[:-1] + (-1,))

def patches(h):
    """what is sewn on the finished suit: two patches, stitches as thick as string, rags at the torn knee. Follows the suit exactly (same weights at the same place); run again whenever the suit is new"""
    S = OnSuit(C_ + OUT + ".npz"); G = Grid(); Wt = []; r = np.random.default_rng(77)
    def put_on(name, piece, UV, off, tag=None):
        x, n, w = S(piece, UV); G.add(name, x + n * off[..., None], UV if tag is None else tag); Wt.append(w.reshape(-1, w.shape[-1]))
    def stitch(name, piece, c, d, ln, th, k):
        """one stitch of string: comes up out of the cloth, lies over it, goes down again. c = middle, d = direction on the flat cloth"""
        d = np.asarray(d, float) / np.linalg.norm(d); e = np.array([-d[1], d[0]]); t = np.linspace(-1, 1, 11); a = np.linspace(0, 2 * np.pi, 9)[:-1]; b = r.uniform(-.0012, .0012); mid = np.asarray(c) + np.outer(t * ln / 2, d) + np.outer(b * (1 - t * t), e); fat = th / 2 * np.sqrt(np.clip(1.02 - t ** 6, .02, 1)) * (1 + .07 * np.sin(t * 9 + k)); up = th * .34 - th * .85 * np.abs(t) ** 5
        x, n, w = S(piece, mid); tg = np.gradient(x, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); sd = np.cross(tg, n); sd /= np.linalg.norm(sd, axis=1, keepdims=True); n = np.cross(sd, tg); base = x + n * (up + LAY)[:, None]
        X = base[:, None] + fat[:, None, None] * (np.cos(a)[None, :, None] * sd[:, None] + .82 * np.sin(a)[None, :, None] * n[:, None]); U = np.stack(np.broadcast_arrays(t[:, None] * ln / 2, np.linspace(0, np.pi * th, 9)[None]), -1); G.add(name, X, U, wrap_v=True); Wt.append(np.repeat(w, len(a), 0))
    def border(Q, step=.004): q = resample(np.r_[Q, Q[:1]], int(arclen(np.r_[Q, Q[:1]])[-1] / step) + 1)[:-1]; return q
    for name, (piece, Q), nm, seed, fr, loose, miss in (("patch_grey", PATCH_AT["patch_grey"], "", 5, .0022, 2, (3, 11, 12)), ("patch_yellow", PATCH_AT["patch_yellow"], "", 9, .0050, 1, (5,))):
        C = Q[[0, 50, 100, 150]]; wd, ht = np.linalg.norm(C[1] - C[0]), np.linalg.norm(C[3] - C[0]); nu, nv = int(wd / .0036) + 1, int(ht / .0036) + 1; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv)); a, b = u[..., None], v[..., None]
        UV = (1 - a) * (1 - b) * C[0] + a * (1 - b) * C[1] + a * b * C[2] + (1 - a) * b * C[3]; din = np.minimum(np.minimum(u, 1 - u) * wd, np.minimum(v, 1 - v) * ht); mid = C.mean(0)
        nz = noise3(np.c_[UV.reshape(-1, 2) / .011, np.full(nu * nv, seed + .5)], seed).reshape(u.shape) + .7 * noise3(np.c_[UV.reshape(-1, 2) / .032, np.full(nu * nv, seed + 7.5)], seed + 1).reshape(u.shape); UV = UV + (UV - mid) / np.linalg.norm(UV - mid, axis=-1, keepdims=True).clip(1e-6) * (fr * nz * np.clip(1 - din / .012, 0, 1))[..., None]
        w3 = noise3(np.c_[UV.reshape(-1, 2) / .045, np.full(nu * nv, seed + 2.5)], seed + 2).reshape(u.shape); off = .0036 + .0030 * np.clip(w3 + .25, 0, 1) * np.clip(din / .02, 0, 1) - .0012 * np.clip(1 - din / .0045, 0, 1)
        lc = np.linalg.norm(UV - C[loose], axis=-1); off = off + .0105 * np.clip(1 - lc / .040, 0, 1) ** 1.4; put_on(name, piece, UV, off); loop = np.concatenate([C, C[:1]]); k = 0; LAY = .0032
        for i in range(4):
            p, q = loop[i], loop[i + 1]; L = np.linalg.norm(q - p); m = int(round(L / .026)); dr = (q - p) / L; inn = np.array([-dr[1], dr[0]])
            for j in range(m):
                k += 1; c = p + dr * L * ((j + .5) / m + r.uniform(-.10, .10) / m) + inn * r.uniform(.001, .005)
                if k in miss or np.linalg.norm(c - C[loose]) < .024: continue
                an = r.uniform(-.38, .38); stitch("thread_%s_%02d" % (name[6:], k), piece, c, np.cos(an) * inn + np.sin(an) * dr, r.uniform(.019, .024), r.uniform(.0050, .0060), k)
    LAY = .0004
    for k, y in enumerate((-.034, -.012, .012, .034)): stitch("thread_slit_%02d" % k, "front_r", (-.333 + .12 * y, VA - .085 + y), (1, r.uniform(-.35, .35)), .040, .0055, k)          # the tear under his right arm, half sewn up again
    # rags: strips that are left hanging where the knee is torn through, and at an old tear lower down on the outside
    xs = S.xs = carry(S.x, S.W, P, ST); bv = kit.BVH(xs, S.T); ns = kit.vertex_normals(xs, S.T)
    def outside(p, gap):
        f, b, d_ = bv.closest(p); q = np.einsum("nk,nkj->nj", b, xs[S.T[f]]); m = np.einsum("nk,nkj->nj", b, ns[S.T[f]]); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12); c = np.einsum("ij,ij->i", p - q, m); go_ = np.where(c < gap, gap - c, 0) * (d_ < .03); return p + m * go_[:, None], m
    def rag(name, piece, top, ln, wd, lean, curl, seed):
        """a strip that hangs by its upper end: a chain that falls onto the suit in the pose he stands in"""
        q = np.random.default_rng(seed); nl, nw = int(ln / .004) + 1, 5; t = np.linspace(0, 1, nl); s_ = np.linspace(-1, 1, nw); half = wd / 2 * np.clip(1.05 - .25 * t - .55 * np.clip((t - .62) / .38, 0, 1) ** 1.5, .36, 2) * (1 + .13 * np.interp(t * 6, np.arange(8), q.uniform(-1, 1, 8)))
        x, n, w = S(piece, np.array([top + (0, .012), top + (0, .004), top + (.004, .012)])); w = np.repeat(w[1:2], nl * nw, 0); a = carry(x, w[:3], P, ST); d0 = (a[1] - a[0]) / np.linalg.norm(a[1] - a[0]); sd = (a[2] - a[0]) / np.linalg.norm(a[2] - a[0]); st = ln / (nl - 1); p = outside(a[0] + np.outer(t * ln, d0), .004)[0]; o = p.copy(); fall = np.array([lean * .4, 0, -1.])
        for it in range(260):
            v = (p - o) * .90; o = p.copy(); p = p + v + fall * .00025; p[:3] = o[:3]
            for _ in range(8):
                for gap_, lo, hi, k_ in ((1, st, st, .5), (2, 1.86 * st, 2 * st, .35)):          # length, and it does not like to be bent
                    for odd in range(gap_ + 1): i = np.arange(odd, nl - gap_, gap_ + 1); e_ = p[i + gap_] - p[i]; l_ = np.linalg.norm(e_, axis=1); c = (l_ - np.clip(l_, lo, hi)) / np.maximum(l_, 1e-9) * k_; fr_ = (i > 2)[:, None]; p[i] += e_ * c[:, None] * fr_; p[i + gap_] -= e_ * c[:, None] * np.where(fr_, 1, 2) * (i + gap_ > 2)[:, None]
                z_ = outside(p, .0042)[0]; p[3:] = z_[3:]
        tg = np.gradient(p, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); m = outside(p, 0)[1]; S_ = sd - tg * (tg @ sd)[:, None]; S_ /= np.linalg.norm(S_, axis=1, keepdims=True); N_ = np.cross(S_, tg); N_ *= np.sign((N_ * m).sum(1).mean()); tw = .5 * np.sin(t * 3 + seed) * t; S_ = S_ * np.cos(tw)[:, None] + N_ * np.sin(tw)[:, None]
        X = p[:, None] + S_[:, None] * (half[:, None] * s_)[..., None] + N_[:, None] * ((.0030 * np.sin(t * 7 + seed) * t)[:, None] * (1 - s_[None] ** 2))[..., None]; X = outside(X.reshape(-1, 3), .0025)[0]; G.add(name, carry(X, w, ST, P).reshape(nl, nw, 3), np.stack([top[0] + half[:, None] * s_, np.repeat((top[1] + .012 - t * ln)[:, None], nw, 1)], -1)); Wt.append(w)
    HC = np.array((.282, -.425))
    for i, (du, dv, ln, wd, le, cu) in enumerate(((-.026, .030, .066, .016, .10, .010), (-.006, .040, .088, .019, -.14, .016), (.014, .042, .060, .015, .20, .012), (.030, .028, .078, .017, .05, .018), (-.036, -.004, .052, .013, -.2, .010))): rag("rag_l_%d" % i, "leg_f_l", HC + (du, dv), ln, wd, le, cu, 20 + i)
    for i, (du, dv, ln, wd, le, cu) in enumerate(((-.018, .0, .058, .015, -.12, .014), (.0, .006, .074, .018, .10, .019), (.018, -.002, .050, .014, .22, .012))): rag("rag_b_%d" % i, "leg_b_l", np.array((-.300, -.455)) + (du, dv), ln, wd, le, cu, 40 + i)
    LAY = .0032
    for k, (u_, v_) in enumerate(((-.318, -.449), (-.296, -.442), (-.281, -.452))): stitch("thread_rag_%02d" % k, "leg_b_l", (u_, v_), (.25, 1), .021, .0055, k)
    A = G.arrays(); W_ = np.concatenate(Wt); x, T = A["co"].astype(float), A["tris"]
    near = S.n[cKDTree(S.x).query(x)[1]]; pt = A["pid"][A["ptri"][:, 0]]
    for i, k in enumerate(A["names"]):          # every piece looks outwards
        m = pt == i; q = x[T[m]]; c = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); o = (c * (q.mean(1) - q.mean((0, 1)))).sum() if k[:6] == "thread" else (c * near[T[m, 0]]).sum()
        if o < 0: A["tris"][m] = A["tris"][m][:, ::-1]; A["ptri"][m] = A["ptri"][m][:, ::-1]
    W_ = np.where(W_ < 2e-3, 0, W_); W_ = (W_ / W_.sum(1, keepdims=True)).astype(np.float32); A["co"] = x.astype(np.float32); A["col"] = prints.paint(A["names"], A["pid"], A["uv"], A["wid"], len(x)).astype(np.float32)
    put(C_ + ("patches" if OUT == "suit" else OUT + "_patches") + ".npz", lambda f: np.savez(f, W=W_, **A)); print("  patches: %d pieces, %d points, %d triangles" % (len(A["names"]), len(x), len(T)))


if __name__ == "__main__":
    t0 = time.time(); do = [a for a in sys.argv[1:] if not a.startswith("--")] or ["sew", "wear", "hang", "fine", "patches"]
    for s in do: t = time.time(); globals()[s](H); print("== %s %.0fs" % (s, time.time() - t), flush=True)
    print("total %.0fs" % (time.time() - t0))
