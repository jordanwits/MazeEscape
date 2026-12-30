"""Everything about bare skin that is finer than the sculpt: pores, creases, nails, colour, dirt, stubble, brows and cropped hair.
All of it is placed by position on the unit-scale rest head and hand, so it never repeats and never breaks at a texture seam."""
from tailor import *
import cv2, json
import scipy.sparse as sp
from sculpt import ss
import sculpt as _sc
_ROT = np.linalg.qr(np.array([[.61, .47, -.64], [-.33, .88, .34], [.72, -.02, .69]]))[0]          # the noise lattice is turned out of the body's axes, so no grid lines up with the skin
def noise3(p, seed=0): return _sc.noise3(np.asarray(p, float) @ _ROT, seed)
def fbm(p, *a, **k): return _sc.fbm(np.asarray(p, float) @ _ROT, *a, **k)
import hands as HA, face as FC
from joints import SCALE as HA_SCALE
from joints import L as J

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
mix = lambda a, b, t: a + (np.asarray(b) - a) * np.clip(t, 0, 1)[:, None]
G_ = lambda p, c, r, sym=True: np.exp(-((np.c_[np.abs(p[:, 0]) if sym else p[:, 0], p[:, 1:]] - c) ** 2 / np.broadcast_to(np.asarray(r, float), 3) ** 2).sum(1))
CACHE = HERE + "/cache/"

# ---------------------------------------------------------------- landmarks, traced on front views of the sculpt
CAM = dict(mouth=dict(loc=[0, -1.5, 1.508], at=[0, 0, 1.508], lens=36 * 1.36 / .085, res=[900, 560]), eyes=dict(loc=[0, -1.5, 1.583], at=[0, 0, 1.583], lens=36 * 1.36 / .140, res=[1100, 520]))
UPPER = [(168, 384), (215, 347), (270, 303), (330, 264), (380, 247), (412, 254), (438, 263), (464, 260), (492, 257), (560, 262), (635, 282), (700, 322), (752, 371)]
LOWER = [(752, 372), (706, 398), (655, 432), (595, 460), (525, 477), (450, 482), (378, 475), (300, 455), (230, 422), (168, 386)]
SLIT = [(168, 385), (215, 373), (270, 360), (330, 352), (400, 350), (470, 348), (540, 344), (600, 345), (650, 349), (700, 362), (752, 371)]
_s = lambda x: float(np.interp(x, *np.array(SLIT, float).T))
UPPER = [(x, _s(x) + (y - _s(x)) * .87) for x, y in UPPER]; LOWER = [(x, _s(x) + (y - _s(x)) * (.87 - .24 * min(1, abs(x - 460) / 290) ** 3)) for x, y in LOWER]          # the lips were sculpted thinner after they had been traced
BROW_R = [(462, 241), (398, 225), (325, 211), (249, 206), (192, 219), (142, 246)]; BROW_L = [(624, 240), (694, 224), (772, 205), (850, 197), (918, 210), (970, 242)]
EAR = np.array([(485, 245), (435, 257), (400, 280), (370, 327), (360, 377), (366, 432), (342, 492), (331, 582), (340, 655), (316, 712), (316, 764), (343, 797), (400, 803), (470, 770), (532, 720), (592, 645), (634, 555), (653, 462), (650, 382), (627, 315), (582, 270), (535, 249)], float); EAR = np.c_[-.035 + (EAR[:, 0] - 500) * 1e-4, 1.555 - (EAR[:, 1] - 500) * 1e-4]          # outline of the ear seen from the side, (y, z)
TIP = dict(l=(.0142, -.0021), r=(.0129, -.0026))          # where the lids meet outside, from the centre of the eye: outwards, up
_t = {}
def traces():
    if _t: return _t
    d = np.load(CACHE + "head_hi.npz"); co, t = d["co"], d["tris"]; e = np.load(CACHE + "eyes_tmp.npz"); co2 = np.concatenate([co, e["co"]]); t2 = np.concatenate([t, e["tris"] + len(co)]); B = kit.BVH(co2, t2)
    def pick(cam, px):
        c = CAM[cam]; W, H = c["res"]; loc = np.array(c["loc"], float); k = 36.0 / c["lens"] / max(W, H); p = np.asarray(px, float); v = unit(np.c_[(p[:, 0] - W / 2) * k, np.ones(len(p)), -(p[:, 1] - H / 2) * k]); i, b, s = B.rays(np.repeat(loc[None], len(p), 0), v); assert (i >= 0).all(), cam; return loc + v * s[:, None]
    for n, cam, p in (("upper", "mouth", UPPER), ("lower", "mouth", LOWER), ("slit", "mouth", SLIT), ("brow_l", "eyes", BROW_L), ("brow_r", "eyes", BROW_R)): _t[n] = resample(pick(cam, p), 60)
    for sd, i in ((1, "l"), (-1, "r")):          # edges of the eyelids: where, seen from the front, skin gives way to the eyeball
        X = np.linspace(-.0098, .0108, 42); Z = np.arange(-.0125, .0125, .00005); C = FC.EYE * (sd, 1, 1); o = np.stack(np.broadcast_arrays(C[0] + sd * X[:, None], -.30, C[2] + Z[None]), -1).reshape(-1, 3); f, _, u = B.rays(o, np.tile([0, 1., 0], (len(o), 1))); eye = (f >= len(t)).reshape(len(X), -1); u = u.reshape(eye.shape); k = np.nonzero(eye.sum(1) > 4)[0]
        for nm, e in (("lid_", len(Z) - 1 - eye[k, ::-1].argmax(1) + 2), ("low_", eye[k].argmax(1) - 2)): q = np.c_[C[0] + sd * X[k], -.30 + u[k, e], C[2] + Z[e]]; q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4; _t[nm + i] = resample(q, 60)
    for sd, i in ((1, "l"), (-1, "r")):          # and on from there to the point where the lids meet
        q = np.array([_t["low_" + i][-1], FC.EYE * (sd, 1, 1) + np.array(TIP[i])[[0, 0, 1]] * (sd, 0, 1)]); q = q[0] + np.linspace(0, 1, 12)[:, None] * (q[1] - q[0]); f, _, u = B.rays(np.c_[q[:, 0], np.full(12, -.30), q[:, 2] - .0002], np.tile([0, 1., 0], (12, 1))); _t["tip_" + i] = np.c_[q[:, 0], np.where(f >= 0, u - .30, q[:, 1]), q[:, 2]]
    _t["lips"] = np.concatenate([_t["upper"], _t["lower"]]); return _t

def lip_field(p):
    """signed distance to the edge of the red of the lips (+ inside), and distance to the slit; over the last 9 mm before a corner that distance is stretched, so that everything drawn along the slit gets thin and faint there instead of ending in a dash"""
    T = traces(); o = np.full(len(p), -.05); s = np.full(len(p), .05); m = (p[:, 1] < -.10) & (np.abs(p[:, 0]) < .045) & (np.abs(p[:, 2] - 1.503) < .03); q = p[m][:, [0, 2]]; P = T["lips"][:, [0, 2]]; d = cKDTree(resample(P, 600)).query(q, workers=4)[0]; o[m] = np.where(inside(P, q), d, -d); s[m] = cKDTree(resample(T["slit"][:, [0, 2]], 300)).query(q, workers=4)[0]; e = T["slit"][:, 0]; c = ss((np.abs(q[:, 0]) - np.where(q[:, 0] > 0, e.max(), -e.min()) + .0085) / .0085); s[m] = s[m] / (1 - .62 * c) + .0016 * c ** 2; return o, s

def theta(p): return np.degrees(np.arctan2(np.abs(p[:, 0]), -(p[:, 1] + .045)))
def beard(p, stray=True):
    """how thickly the stubble grows, 0..1"""
    th = theta(p); z = p[:, 2]; hi = np.interp(th, [0, 9, 16, 24, 34, 48, 62, 71, 77, 92, 98], [1.5275, 1.5265, 1.5215, 1.5160, 1.5150, 1.5190, 1.5295, 1.5440, 1.5700, 1.6000, 1.52]) + .0050 * noise3(p * 34, 48) * ss((th - 20) / 8); lo = np.interp(th, [0, 25, 45, 65, 80, 98], [1.4040, 1.4080, 1.4220, 1.4420, 1.4680, 1.500]); w = .0085 * fbm(p * 75, 3, 5); d, _ = lip_field(p)
    bare = 1 - hairless(p); b = ss((hi - z + .0020 + w) / (.0190 + .0060 * ss((th - 20) / 8))) * ss((z - lo + w) / .0140) * ss((np.interp(z, [1.455, 1.490, 1.530, 1.560], [83, 89, 96, 97]) + 900 * w - th) / 11) * ss((.0010 - d + .0007 * noise3(p * 900, 44)) / .0019) * bare;          # none on the ear itself
    patchy = .80 + .20 * ss((fbm(p * 75, 2, 9) + .35) / .5); full = np.maximum(G_(p, (0, -.140, 1.475), (.024, .03, .017)), G_(p, (.014, -.145, 1.5165), (.018, .03, .008))); below = G_(p, (.020, -.140, 1.4905), (.0095, .03, .0050)); neck = ss((1.452 - z) / .012); o = b * (1 - .42 * neck) * np.maximum(patchy * .78, full) * (1 - .55 * below) * (.55 + .45 * ss((np.abs(p[:, 0]) - .0015) / .003) ** (z > 1.512)); return np.maximum(o, .010 * ss((hi + .015 - z) / .012) * (z > lo) * (th < 80) * (th > 14) * (d < -.0004) * bare) if stray else o
def scalp(p):
    """cropped hair that shows under the hat: sideburns, round the ears, nape"""
    th = theta(p); z = p[:, 2]; w = .0045 * noise3(p * 140, 4) + .0070 * noise3(p * 45, 6); nape = ss((z - np.interp(th, [100, 116, 140, 165, 180], [1.548, 1.520, 1.508, 1.502, 1.500]) + w) / .013) * ss((th - 94) / 5); front = ss((th - np.interp(z, [1.550, 1.574, 1.588, 1.602, 1.620], [73, 71, 67, 59, 50]) + w * 420) / 7) * ss((z - 1.553 + w) / .012) * (th < 100); return np.clip(np.maximum(nape, front), 0, 1) * (1 - hairless(p))
_e = {}
def hairless(p):
    """1 inside the outline of the ear seen from the side, however deep, bowl and front edge included, and on the skull right behind it: nothing grows there"""
    ear_mask(p[:1]); o = np.zeros(len(p)); q = p[:, 1:]; i = np.nonzero(((q > EAR.min(0) - .003) & (q < EAR.max(0) + .003)).all(1) & (np.abs(p[:, 0]) > .050))[0]
    if len(i): d = _e["T"].query(q[i], workers=4)[0]; o[i] = ss((np.where(inside(EAR, q[i]), d, -d) + .0021) / .0014)
    return o
def ear_mask(p):
    """1 on the ear itself, on the front and the back of its flap: inside the outline seen from the side, and no deeper than the flap is thick"""
    if not _e: d = np.load(CACHE + "head_hi.npz"); _e.update(B=kit.BVH(d["co"], d["tris"]), T=cKDTree(resample(np.r_[EAR, EAR[:1]], 400)))
    o = np.zeros(len(p)); q = p[:, 1:]; i = np.nonzero(((q > EAR.min(0) - .002) & (q < EAR.max(0) + .002)).all(1) & (np.abs(p[:, 0]) > .056))[0]
    if len(i): s = np.where(p[i, 0] > 0, 1., -1.); q = q[i]; d = _e["T"].query(q, workers=4)[0]; d = np.where(inside(EAR, q), d, -d); f, _, t = _e["B"].rays(np.c_[s * .2, q], np.c_[-s, 0 * s, 0 * s], 0, .2); o[i] = ss((d + .0007) / .0016) * ss((.0066 - (.2 - t - np.abs(p[i, 0]))) / .0016) * (f >= 0)
    return o

# ---------------------------------------------------------------- nails
_n = {}
def curvature(co, t):
    n = kit.vertex_normals(co, t); e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); l2 = ((co[e[:, 0]] - co[e[:, 1]]) ** 2).sum(1); k = ((n[e[:, 1]] - n[e[:, 0]]) * (co[e[:, 1]] - co[e[:, 0]])).sum(1) / l2; H = np.bincount(e.ravel(), np.repeat(k, 2), len(co)) / np.maximum(np.bincount(e.ravel(), minlength=len(co)), 1); return H, e
def outline(q, m=120):
    """rounded nail shape: centre, half width, half length, squareness, tilt, how much it narrows towards the root"""
    x0, y0, a, b, e, r, k = q; t = np.linspace(0, 2 * np.pi, m, endpoint=False); c, s = np.cos(t), np.sin(t); x = a * np.sign(c) * np.abs(c) ** (2 / e); y = b * np.sign(s) * np.abs(s) ** (2 / e); x = x * (1 + k * y / b); return np.c_[x0 + x * np.cos(r) - y * np.sin(r), y0 + x * np.sin(r) + y * np.cos(r)]
def nails():
    """finds each nail by fitting a nail-shaped outline to the crease that surrounds it"""
    if _n: return _n
    from scipy.optimize import minimize
    from scipy.interpolate import LinearNDInterpolator
    d = np.load(CACHE + "hand_hi.npz"); co, t = d["co"], d["tris"]; H, e = curvature(co, t); nn = kit.vertex_normals(co, t); back = HA.frame(); back = back if back[0] > 0 else -back; B = kit.BVH(co, t); sd = np.full(len(co), -.02); ax_ = np.zeros(len(co)); tip = np.zeros(len(co))
    for nm in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        q = [np.array(p) for p in J[nm]]; ax = unit(q[-1] - q[-2]); dd = back if nm != "Thumb" else np.array([.35, -.55, .55]); dd = unit(dd - (dd @ ax) * ax); o = q[-1] - ax * .0065; i, b, s = B.rays([o + dd * .03], [-dd]); c = o + dd * (.03 - s[0]); side = np.cross(ax, dd); near = (np.linalg.norm(co - c, axis=1) < .014) & (nn @ dd > -.15); P = np.c_[(co - c) @ side, (co - c) @ ax]; F = LinearNDInterpolator(P[near], np.clip(H[near], -350, 60), 60.0); big = 1.25 if nm == "Thumb" else (.86 if nm == "Pinky" else 1.0); x0 = np.array([0, 0, .0048 * big, .0060 * big, 2.8, 0, .08]); w = np.array([.004, .004, .0022, .0022, 1.2, .30, .15]); best = None
        cost = lambda z: F(outline(z)).mean() + 25 * (((z - x0) / w) ** 2).sum()
        for dx in (-.0015, 0, .0015):
            for dy in (-.002, 0, .002): r = minimize(cost, x0 + np.array([dx, dy, 0, 0, 0, 0, 0]), method="Nelder-Mead", options=dict(maxiter=500, initial_simplex=np.vstack([x0 + (dx, dy, 0, 0, 0, 0, 0)] + [x0 + (dx, dy, 0, 0, 0, 0, 0) + np.eye(7)[k] * w[k] * .4 for k in range(7)]))); best = r if best is None or r.fun < best.fun else best
        O = outline(best.x, 400); i = np.nonzero(near)[0]; dist = cKDTree(O).query(P[i])[0]; dist = np.where(inside(O, P[i]), dist, -dist); k = dist > sd[i]; i, dist = i[k], dist[k]; sd[i] = dist; ax_[i] = P[i, 1]; tip[i] = O[:, 1].max(); print("  nail %-6s crease strength %4.0f, %.1f x %.1f mm" % (nm, F(outline(best.x)).mean(), 1e3 * np.ptp(O[:, 1]), 1e3 * np.ptp(O[:, 0])))
    _n.update(sd=sd, ax=ax_, tip=tip, B=B, t=t, W=weights_for(co), H=H, co=co); return _n
def on_hand(p, *names):
    N = nails(); i, b, _ = N["B"].closest(p); return [np.einsum("nk,nk...->n...", b, N[k][N["t"][i]]) for k in names]

# ---------------------------------------------------------------- relief
def pores(p, k):
    """how deep in a pore each point lies, 0..1; k: how open the pores are here"""
    q = p + .00022 * np.c_[noise3(p * 1500, 81), noise3(p * 1500, 82), noise3(p * 1500, 83)]; a = kit.drops(q, .00100, .92, .00020, .00046, 1.6, .9, 84)[0]; b = kit.drops(q + .5, .00068, .80, .00013, .00027, 1.6, .9, 85)[0]; return np.clip(np.maximum(a * k, .55 * b * (.35 + .65 * k)), 0, 1)
ASKEW = np.array([[.7893, -.4423, .4260], [.5534, .8088, -.1984], [-.2568, .3917, .8835]])          # turned, or the grain of the noise lies along the axes and shows as little bricks
def skin_net(p):
    """the fine net of lines all skin is crossed by, cells about half a millimetre wide, 0..1: relief() cuts it in, grime() lets dirt settle in it"""
    p = p @ ASKEW; p = p + .00016 * np.c_[noise3(p * 800, 411), noise3(p * 800, 412), noise3(p * 800, 413)]; return np.clip(.62 * (1 - np.abs(noise3(p * 1150, 14))) ** 5 + .55 * (1 - np.abs(noise3(p * 1950, 87))) ** 5, 0, 1)
def oily(p):
    """where the face's pores are wide: nose, cheeks beside it, chin, between the brows; hardly less on the side of the face, or it looks like wax there"""
    return np.clip(np.maximum.reduce([G_(p, (0, -.158, 1.541), (.021, .03, .020)), .95 * G_(p, (.036, -.122, 1.543), (.022, .04, .020)), .70 * G_(p, (0, -.145, 1.478), (.03, .03, .018)), .60 * G_(p, (0, -.140, 1.597), (.026, .04, .016)), .46 * ss((theta(p) - 24) / 14) * ss((p[:, 2] - 1.470) / .02)]) + .22, 0, 1)
def relief(kind, p, mm, n=None):
    """height in metres on top of the sculpt"""
    f = lambda k, s: noise3(p * k, s); h = np.zeros(len(p)); fine = .0002 / max(mm, .0002)
    if kind == "head":
        nose = G_(p, (0, -.158, 1.541), (.020, .03, .020)); cheek = G_(p, (.045, -.118, 1.546), (.026, .04, .020)); ch = G_(p, (0, -.145, 1.478), (.03, .03, .018)); lip, slit = lip_field(p); L = ss((lip + .0006) / .0016); eye = np.exp(-(np.linalg.norm(p - FC.EYE * np.where(p[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]), axis=1) / .019) ** 4)
        m = (.70 + .30 * np.maximum(np.maximum(nose, cheek), ch)) * (1 - L) * (1 - .8 * eye) * (1 - ear_mask(p) * .6); po = pores(p, oily(p)); h -= .000105 * po * (1 - L) * (1 - .8 * eye) * (1 - ear_mask(p) * .5) * fine; h -= .000024 * m * ss((f(1330, 12) - .30) / .40) * fine; h += .000016 * f(2300, 13) * (1 - L) * fine
        h -= (.000030 + .000018 * ss((fbm(p * 60, 2, 86) + .2) / .5)) * skin_net(p) * (1 - L) * fine; h += .00005 * f(210, 15) * (1 - L); fore = ss((p[:, 2] - 1.598) / .008) * ss((62 - theta(p)) / 14); q = np.c_[p[:, 0] * 95 + 2 * noise3(p * 60, 3), p[:, 1] * 40, p[:, 2] * 640 + 3.0 * noise3(p * 70, 4)]; h -= .000038 * fore * (1 - np.abs(noise3(q, 17))) ** 4
        g, k = crow(p); h += .000060 * k - .000190 * g
        h += flank(p) * leather(p, po, fine) * (1 - L)
        x = p[:, 0]; r = lip_lines(p); h -= .000190 * L * r * ss(lip / .0016 + .4); fl = lip_flakes(p) * L * (1 - np.exp(-(slit / .0016) ** 2)); h += .000055 * fl + (.000030 * f(1300, 19) + .000050 * np.maximum(f(620, 45), 0) * ss((f(150, 46) + .1) / .4)) * L; h -= .00016 * np.exp(-(slit / .0007) ** 2) * L                    # dry lips split in little upright creases
        nk = ss((1.470 - p[:, 2]) / .02) * ss((theta(p) * -1 + 110) / 20); q = np.c_[p[:, 0] * 70, p[:, 1] * 70, p[:, 2] * 330 + 2.2 * noise3(p * 45, 6)]; h -= .00006 * nk * (1 - np.abs(noise3(q, 21))) ** 5
    else:
        N = nails(); W, sd, ax, tip = on_hand(p, "W", "sd", "ax", "tip"); nail = ss((sd + .0002) / .0005); h += .34 * HA.knuckles(p, W, broad=0, folds=1, wmin=.0003) * (1 - nail) * (.25 + .75 * ss((fbm(p * 260, 2, 28) + .30) / .55)); bk = HA.frame(); bk = bk if bk[0] > 0 else -bk; h -= knuckle_lines(p, mm)
        h -= .000040 * (1 - np.abs(f(430, 23))) ** 3 * (1 - nail); h -= .000030 * (1 - np.abs(f(820, 24))) ** 3 * (1 - nail) * fine; h -= .000026 * ss((f(1250, 25) - .3) / .4) * (1 - nail) * fine; h += .00004 * f(260, 26) * (1 - nail)
        h -= .00030 * np.exp(-((sd + .0003) / .00035) ** 2); q = np.c_[p[:, 0] * 1500, p[:, 1] * 1500, p[:, 2] * 60]; h += .000014 * nail * noise3(q, 27)
    return h

def knuckle_tops(p):
    """the four knuckles at the root of the fingers: how near a point is to the nearest one's top (0..1), and where it lies from there, along the finger and across it"""
    N = nails(); bk = HA.frame(); bk = bk if bk[0] > 0 else -bk; own, s, x = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p))
    for f, a, b in (("Index", .0078, .0088), ("Middle", .0080, .0092), ("Ring", .0072, .0084), ("Pinky", .0066, .0078)):
        m, e = np.array(J[f][0]), np.array(J[f][1]); r = p - (m + bk * N["B"].rays([m], [bk])[2][0]); u = unit(e - m - ((e - m) @ bk) * bk); s_, x_ = r @ u - .0005, r @ np.cross(u, bk); k = np.exp(-((s_ / b) ** 2 + (x_ / a) ** 2) ** 1.5 - np.maximum(np.abs(r @ bk) - .006, 0) / .003); i = k > own; own[i], s[i], x[i] = k[i], s_[i], x_[i]
    return own, s, x
def knuckle_lines(p, mm):
    """loose skin over a knuckle lies in fine wrinkles that run across it and close into flat ovals, broken up and never evenly deep"""
    own, s, x = knuckle_tops(p); i = np.nonzero(own > .02)[0]; h = np.zeros(len(p)); p, s, x, o = p[i], s[i], x[i], own[i]; wd = max(.00030, .5 * mm); fine = .0002 / max(mm, .0002)          # never narrower than the texture can hold
    if len(i): w = np.sign(s) * np.sqrt(s ** 2 + .10 * x ** 2) + .0011 * noise3(p * 170, 131) + .00045 * noise3(p * 520, 132); a = np.abs((w / .00180 + .5) % 1 - .5) * .00180; big = np.exp(-(a / wd) ** 2) * ss((noise3(p * 230, 133) + .35) / .6) * min(1., .0007 / mm); q = np.c_[s * 1150 + 1.7 * noise3(p * 260, 134), x * 260, 0 * s]; small = (1 - np.abs(noise3(q, 135))) ** 5 * ss((noise3(p * 400, 136) + .25) / .5) * fine; h[i] = o * (.000125 * big + .000060 * small)
    return h
def worn(p, c, r, side, h, ao, gap, rub):
    """last touches on the painted hand: chapped knuckles, a little redder and darker than the skin around them with grime rubbed into them, and the grey line and smudges that sweat and dust leave where the cuff ends"""
    own, _, _ = knuckle_tops(p); b, ax, bk, sd = HA.wrist_frame(); k = 1e3 * HA_SCALE; at = ((p - b) @ ax) * k + 3.2 * fbm(p * 70, 2, 151 + side) + 1.0 * noise3(p * 420, 152); c, r = c.copy(), r.copy()
    # the cuff slides over the wrist and rubs the dirt thin there, unevenly: a large blotch of it would look like the edge of a glove
    bare = ss((64 - at) / 22); i = np.nonzero(bare > .01)[0]
    if len(i): q = p[i]; thin = bare[i] * (.30 + .70 * ss((fbm(q * 62, 4, 171 + side) + .12) / .36)); c[i], r[i] = colour("hand", q, h[i], ao[i], gap[i], rub[i] + (1.60 - rub[i]) * thin, side)
    # smudges and the line itself are drawn out along the arm, the way the knit rubs, and broken up by the grain of the skin
    q = p - .44 * ((p - b) @ ax)[:, None] * ax; line = np.maximum(np.exp(-((at - 13) / np.where(at < 13, 7.0, 4.6)) ** 2) * (.40 + .60 * ss((fbm(q * 56, 3, 153 + side) + .28) / .5)), .90 * np.exp(-((at - 27) / 12) ** 2) * ss((fbm(q * 90, 5, 162 if side > 0 else 185, .58) + .05) / .34)); line = line * np.clip(.82 + 1.5 * fbm(q * 560, 3, 163 + side), .15, 1.25); i = np.nonzero((own > .01) | (line > .02))[0]
    if not len(i): return c, r
    p, o, line = p[i], own[i], line[i]; red = o ** 1.3 * (.35 + .65 * ss((fbm(p * 170, 3, 143 + side) + .35) / .9)); g = np.clip(o ** .7 * (.22 + .85 * ss((fbm(p * 190, 3, 141 + side) + .12) / .42) + .20 * noise3(p * 900, 142)) + .95 * line, 0, 1)
    c[i] = c[i] * np.array([.99, .82, .79]) ** red[:, None]; c[i] = c[i] * (1 - .34 * g[:, None] * (1 - np.array([.55, .505, .47]))); c[i] += (DIRT * 1.25 - c[i]) * (.36 * g + .22 * line)[:, None]; r[i] = np.minimum(r[i] + .07 * g, .95); return c, r

def flank(p, start=38):
    """the side of the face from the corner of the eye to the ear and from under the hat down to the jaw, at the temple a little further forward, 0..1; start: where it begins, in degrees from the middle of the face"""
    th = theta(p); z = p[:, 2]; return ss((th - start + 7 * ss((z - 1.580) / .012)) / 14) * ss((98 - th) / 8) * ss((z - 1.468) / .030) * (1 - ear_mask(p))
def lean(p):
    """what the bake adds to the normals of the head: the side of the face is shaded as if it looked some fifteen degrees further forward than it does. It stands almost edge-on to anybody in front of him, and so a lamp behind him would light all of it at once, one bluish stripe beside a dark cheek"""
    return .29 * flank(p, 33)[:, None] * np.array([0, -1., 0])
def leather(p, po, fine):
    """weather-beaten skin, metres: open pores, a deeper net of lines, and lumps and short creases a few millimetres wide. A lamp from behind grazes along the side of the face; on smooth skin it draws one waxy stripe from the temple to the jaw, on this it breaks up into grain"""
    q = p @ ASKEW + .0009 * np.c_[noise3(p * 170, 421), noise3(p * 170, 422), noise3(p * 170, 423)]; lump = .60 * noise3(q * 310, 425) + .40 * noise3(q * 640, 426); u = np.c_[(p[:, 1] * .94 + p[:, 2] * .34) * 190, p[:, 0] * 90, (p[:, 2] * .94 - p[:, 1] * .34) * 520 + 1.6 * noise3(p * 120, 424)]; line = (1 - np.abs(noise3(u, 427))) ** 5 * ss((noise3(p * 150, 428) + .20) / .6)
    return .000210 * noise3(q * 140, 430) + .000165 * lump - .000075 * line - (.000115 * po + .000070 * skin_net(p) + .000050 * np.maximum(noise3(q * 1250, 429), 0)) * fine
def soiled(p, c, r, side, h, gap, rub):
    """the same weeks on the hands as on the face, in the same colours: a film that is thick in one place and rubbed off in the next, fat and dirt on the fingertips and in the palm, and one broad smear: on the back of the right hand from the soot it wiped across the cheek, on the left along thumb and index finger"""
    o = 60 * (side < 0); f = lambda k, s: noise3(p * k, s + o); b, ax, bk, sx = HA.wrist_frame(); k = 1e3 * HA_SCALE; q = p - b; at, x = q @ ax * k, q @ sx * k; sd = on_hand(p, "sd")[0]; nail = ss((sd + .0001) / .0005); pal = palm(p); tips = np.zeros(len(p))
    for fn in ("Index", "Middle", "Ring", "Pinky", "Thumb"): tips = np.maximum(tips, np.exp(-(((p - np.array(J[fn][-1])) ** 2).sum(1)) / .0150 ** 2))
    broad = org(p, 26, 501 + o, 4); mid = org(p, 84, 503 + o, 4, .8); grain = .30 * f(900, 506) + .45 * f(1900, 507) + .45 * f(3100, 508); tex = np.clip(.75 * ss((-h + .00001) / .00007) + .9 * gap + .42 * grain - .30 * ss((h - .00001) / .00006) - .20, -1, 1)
    film = .36 + .20 * pal + 1.05 * broad + .62 * mid + .34 * tips + .14 * fbm(p * 300, 3, 505 + o); d = .05 + .78 * ss((film - .10) / .80); lay = lambda d, a: d + (1 - d) * np.clip(a, 0, 1)
    fat = np.clip(tips * (.50 + .9 * mid) + .85 * pal * ss((org(p, 36, 509 + o, 4) + .02) / .24), 0, 1); m = ((74, -3, 31, 27, .35) if side < 0 else (88, 24, 40, 13, .15)); u, v = at - m[0], x - m[1]; u, v = u + m[4] * v, v - m[4] * u; st = .62 * noise3(np.c_[u * .034, v * .20, 0 * u], 511 + o) + .38 * noise3(np.c_[u * .07, v * .55, 0 * u], 512 + o)
    on = np.exp(-(u / m[2]) ** 4 - (v / m[3]) ** 4) * (1 - pal); w = on * ss((.62 + .85 * st + .55 * mid + .35 * tex - .22) / .62); d = lay(d, .34 * on * (.6 + .4 * ss((mid + .3) / .5))); d = lay(d, .62 * fat); d = lay(d, .40 * np.clip(gap, 0, 1)); d = np.clip(d + .26 * tex * np.clip(d * 1.7, 0, 1), 0, 1) * (1 - .35 * np.clip(rub, 0, 1)) * (1 - .60 * nail); w = w * (1 - .6 * nail)
    dc = FILM + (GREY - FILM) * (.75 * ss((org(p, 34, 517 + o, 3) + .10) / .4))[:, None]; dc = (dc + (FAT - dc) * np.clip(fat + .34 * ss((mid + .1) / .5) + .5 * np.maximum(tex, 0), 0, 1)[:, None]) * (1 + .10 * grain)[:, None]
    k = np.clip(d, 0, .92)[:, None] * .74; c = c * (1 - .42 * k * (1 - GLAZE)); c = c + (dc - c) * k; k = np.clip(w, 0, 1)[:, None] * .78; c = c * (1 - .25 * k); c = c + (SOOT * (1 + .3 * grain)[:, None] - c) * k; return c, np.clip(r + .06 * d - .12 * fat * (1 - nail) + .08 * w, .2, .95)
def crow(p):
    """the sharp creases at the bottom of the crow's feet, from the corner of the eye outwards: how deep in one, 0..1, and how far up on its banks. Thin, a little crooked, never equally deep, with finer ones branching off"""
    g = np.zeros(len(p)); k = np.zeros(len(p)); m = np.nonzero((np.abs(np.abs(p[:, 0]) - .0585) < .0125) & (np.abs(p[:, 2] - 1.5725) < .0190) & (p[:, 1] > -.126))[0]
    if not len(m): return g, k
    q = p[m]; G = np.zeros(len(m)); K = np.zeros(len(m)); one = np.zeros(len(m)); n = noise3(q * 900, 401)
    for i, (c, wd, dpt) in enumerate(FC.crow_feet()):
        c = c + np.c_[0 * c[:, 0], 0 * c[:, 0], .85 * .014 * c[:, 0] * ss((c[:, 2] - 1.565) / .02)]; r = c[0] - (c[1] - c[0]) * (.42 if i % 7 in (1, 2, 3, 4) else .10); lines = [(np.r_[[r], c], 1., .00030), (np.r_[[c[0] * .4 + c[1] * .6], [c[2] + (0, .001, .0013 * (1 if i % 2 else -1))]], .50, .00021)]          # sculpt() has tilted the finished face a little; so are these
        for (pts, a, w) in lines:
            u, v, t = along(q, pts, .0032); s = v < 8
            if not s.any(): continue
            e = v + .00022 * noise3(np.c_[u * 420, one + i, one], 402) + .00012 * noise3(np.c_[u * 1300, one + i, one], 403); x = np.abs(e) / (w * (1 + .35 * noise3(np.c_[u * 500, one + i, one], 404))); a = a * (.62 + 1.9e3 * dpt) * ss(t / .10) * ss((1 - t) / .55) * ss((noise3(np.c_[u * 260, one + i, one], 405) + .85) / .7); G = np.maximum(G, np.where(s, a * np.exp(-x ** 2), 0)); K = np.maximum(K, np.where(s, a * np.exp(-((x - 2.1) / 1.0) ** 2), 0))
    g[m] = np.clip(G * (1 + .25 * n), 0, 1); k[m] = np.clip(K, 0, 1); return g, k
def lip_lines(p):
    """dry lips crease upright, a little fanned out, unevenly deep: many fine lines and now and then a split"""
    x = p[:, 0] * (1 - 9 * np.abs(p[:, 2] - 1.5005)); q = np.c_[x * 1150 + 1.5 * noise3(p * 240, 5), p[:, 1] * 50, p[:, 2] * 90]; fine = (1 - np.abs(noise3(q, 18))) ** 4 * (.30 + .70 * ss((noise3(p * 330, 88) + .25) / .5)) * (.25 + .75 * ss((noise3(p * 760, 91) + .35) / .5)); q = np.c_[x * 430 + .9 * noise3(p * 200, 6), p[:, 1] * 30, p[:, 2] * 60]; return np.clip(.80 * fine + .75 * (1 - np.abs(noise3(q, 19))) ** 9 * ss((noise3(p * 260, 92) + .15) / .4), 0, 1)
def lip_flakes(p):
    """a few tiny ragged scales of dead skin, half a millimetre at most, along the creases"""
    return ss((noise3(np.c_[p[:, 0] * 2300, p[:, 1] * 900, p[:, 2] * 1500], 38) - .22) / .20) * ss((noise3(p * 380, 39) - .08) / .26) * (.25 + .75 * ss((lip_lines(p) - .30) / .30))
# ---------------------------------------------------------------- colour
DIRT = np.array([.062, .048, .036]); GLAZE = np.array([.55, .505, .47])          # greasy grey-brown: with more red in it a smear looks like a graze
def org(P, freq, seed, octaves=5, warp=1.1):
    Q = P * freq; w = np.stack([fbm(Q * .7 + 9.1 * k, 3, seed + 3 * k) for k in range(3)], 1); return fbm(Q + warp * w, octaves, seed + 11, .56)
def colour(kind, p, h, ao, gap, rub, side=1):
    """linear base colour and roughness"""
    n = len(p); f = lambda k, s: noise3(p * k, s); c = np.tile([.318, .180, .113], (n, 1)); b3 = fbm(p * 62, 3, 31 + (side < 0)); b4 = fbm(p * 190, 2, 35); sm = ss((org(p * (1, 1, .8), 30, 41 + 70 * (side < 0)) + .06) / .42); sm2 = ss((org(p, 95, 47 + 70 * (side < 0)) - .02) / .36); ro = np.full(n, .62)
    if kind == "head":
        th = theta(p); z = p[:, 2]; nose = G_(p, (0, -.165, 1.538), (.017, .02, .0125)); wing = G_(p, (.017, -.146, 1.536), (.007, .014, .008)); cheek = G_(p, (.046, -.116, 1.548), (.021, .035, .014)); ear = ear_mask(p); lip, slit = lip_field(p); L = ss((lip + .0008) / .0018); br = beard(p, False); T = traces(); E = p - FC.EYE * np.where(p[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]); r = np.linalg.norm(E, axis=1); fr = ss((.007 - E[:, 1]) / .010)
        red = np.clip(.50 * nose + .60 * wing + .36 * cheek * (1 + .8 * b3) + .55 * ear * (1 + .4 * b4) + .14 * G_(p, (0, -.145, 1.478), (.02, .02, .010)) + .20 * ss((1.462 - z) / .02), 0, 1); c = mix(c, (.405, .165, .112), red); c = mix(c, (.440, .295, .190), .45 * ss((z - 1.596) / .012) * (1 - red))
        c = c * (1 - ss(br * 1.3)[:, None] * np.array([.37, .335, .295])); c *= 1 + (.13 * b3 + .09 * b4 + .06 * f(430, 91) + .05 * f(950, 92))[:, None]; c += np.array([.032, -.010, -.013]) * fbm(p * 105, 2, 33)[:, None]; c += np.array([.022, -.004, -.006]) * f(330, 93)[:, None]; po = pores(p, oily(p)) * (1 - L); c = c * (1 - po[:, None] * np.array([.17, .23, .26]))
        bag = np.exp(-((E[:, 0] * np.sign(p[:, 0]) + .001) / .0145) ** 4) * np.exp(-((E[:, 2] + .0130) / .0062) ** 2) * fr; inner = np.exp(-((E[:, 0] * np.sign(p[:, 0]) + .0165) / .0050) ** 2 - ((E[:, 2] + .003) / .0085) ** 2) * fr; lidz = np.exp(-(E[:, 0] / .0165) ** 4) * np.exp(-((E[:, 2] - .0070) / .0052) ** 2) * fr; c = mix(c, (.140, .072, .062), .78 * bag + .50 * inner * ss((np.abs(p[:, 0]) - .009) / .006)); c = mix(c, (.265, .130, .098), .42 * lidz)
        dl = np.full(n, 1.); m_ = np.nonzero((r < .021) & (E[:, 1] < 0))[0]; du = dl.copy()
        if len(m_): du[m_], dl[m_] = (cKDTree(np.concatenate([resample(T[q_], 400) for q_ in k_])).query(p[m_])[0] for k_ in (("lid_l", "lid_r"), ("low_l", "low_r", "tip_l", "tip_r")))
        up_ = np.exp(-(du / .00075) ** 2); dl = np.minimum(dl, du); rim = np.exp(-(dl / .00075) ** 2); car = np.exp(-((E[:, 0] * np.sign(p[:, 0]) + .0131) / .0029) ** 2 - ((E[:, 2] + .0028) / .0019) ** 2) * fr; c = mix(c, (.290, .108, .083), .36 * np.exp(-(dl / .0030) ** 2)); c = mix(c, (.275, .088, .068), .66 * rim * (1 - .60 * up_)); c = mix(c, (.050, .032, .025), .50 * np.exp(-((du - .00025) / .00050) ** 2) * ss((E[:, 0] * np.sign(p[:, 0]) + .0095) / .0080)); c = mix(c, (.360, .125, .105), .80 * car); c = mix(c, (.12, .060, .040), kit.drops(p + .0004 * np.c_[f(900, 74), f(900, 75), f(900, 76)], .011, .50, .0004, .0019, 3.0, .8, 51)[0] * .34)          # raw lid rims; a few freckles and sun spots
        cor = .30 * np.exp(-(((np.abs(p[:, 0]) - .0275) / .0042) ** 2 + ((z - 1.4985) / .0034) ** 2)) * (p[:, 1] < -.10); part = np.exp(-(slit / .0017) ** 2); ll = lip_lines(p); lc = mix(np.tile([.176, .078, .060], (n, 1)), (.152, .049, .042), np.exp(-(slit / .0038) ** 2)); lc = mix(lc, (.060, .022, .020), .85 * part); lc = lc * (1 + .20 * b3 + .14 * f(520, 37) - .26 * ll)[:, None]; lc = mix(lc, DIRT * .75, .42 * ll + .20 * ss((f(260, 46) - .05) / .4))          # dull, bitten lips, darkest where they meet
        flake = lip_flakes(p) * (1 - part); lc = mix(lc, (.275, .185, .145), .40 * flake); lc = mix(lc, DIRT * .8, .55 * cor); La = .88 * ss((lip + .0018 + .0008 * f(420, 40)) / .0032); c = c * (1 - np.exp(-((lip + .0010) / .0019) ** 2)[:, None] * np.array([.19, .28, .30])); c = c * (1 - La[:, None]) + lc * La[:, None]; c = mix(c, DIRT, .38 * cor * (1 - La))
        c, ro = grime(p, c, h, ao, po, th, lip, br, E, fr, rim, car, ear); k_ = np.maximum(ss((rim - .45) / .4), ss((car - .3) / .5)); ro = ro * (1 - k_) + .20 * k_
        root = G_(p, (0, -.150, 1.572), (.0125, .04, .0120)); ao = ao + (np.maximum(ao, .60) - ao) * .55 * ear; ao = ao + (1 - ao) * .70 * root; c = c * (.62 + .38 * np.clip(ao * 1.15, 0, 1))[:, None]; return np.clip(c, .004, .9), np.clip(ro, .2, .95)          # the hollow above the nose lies in shadow anyway: painted dark as well it joins the brows
    else:
        W, sd, ax, tip, H = on_hand(p, "W", "sd", "ax", "tip", "H"); bk = HA.frame(); bk = bk if bk[0] > 0 else -bk; from_palm = palm(p); nail = ss((sd + .0001) / .0005); kn = np.zeros(n); tips = np.zeros(n); fing = np.zeros(n)
        for fn in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
            q = [np.array(a) for a in J[fn]]
            for k, rr in ((0, .013), (1, .0085), (2, .0070)): kn = np.maximum(kn, np.exp(-(((p - q[k]) ** 2).sum(1)) / rr ** 2 / 1.6) * (.9 if k else .7))
            kn = np.maximum(kn, .7 * np.exp(-(((p - q[3]) ** 2).sum(1)) / .009 ** 2)); tips = np.maximum(tips, np.exp(-(((p - q[-1]) ** 2).sum(1)) / .0135 ** 2)); fing = np.maximum(fing, ss(((p - q[0]) @ unit(q[-1] - q[0]) + .002) / .012) * (np.linalg.norm(p - q[0] - np.outer(np.clip((p - q[0]) @ unit(q[-1] - q[0]), 0, 1), unit(q[-1] - q[0])), axis=1) < .02))
        c = mix(c, (.375, .160, .108), .50 * kn * (1 + .5 * b3)); c = mix(c, (.405, .215, .148), .45 * from_palm); c *= 1 + (.12 * b3 + .09 * b4 + .06 * f(430, 91) + .05 * f(950, 92))[:, None]; c += np.array([.022, -.008, -.010]) * fbm(p * 105, 2, 33)[:, None]; c = mix(c, (.12, .060, .040), kit.drops(p + .0004 * np.c_[f(900, 74), f(900, 75), f(900, 76)], .011, .55, .0004, .0020, 3.0, .8, 51 + side)[0] * .34 * (1 - from_palm))
        end = tip - ax; free = nail * ss((.0016 - end) / .0007); nc = np.tile([.262, .168, .118], (n, 1)); nc = mix(nc, (.300, .222, .168), .32 * ss((end - .0082) / .0012)); nc = mix(nc, (.255, .200, .130), free); nc *= (1 + .10 * noise3(np.c_[p[:, 0] * 900, p[:, 1] * 900, p[:, 2] * 40], 53))[:, None]; c = c * (1 - nail[:, None]) + nc * nail[:, None]; ro = np.where(nail > .5, .56 + .06 * f(300, 101), ro)
        w = .56 + .26 * kn + .20 * from_palm + .34 * tips + .16 * fing * ss((fbm(p * 70, 3, 102) + .15) / .45); edge = np.exp(-((sd + .0004) / .00070) ** 2) * (.10 + .90 * ss((f(260, 58) + .10) / .45)); under = np.exp(-((end + .0002) / .0009) ** 2) * ss((sd + .0022) / .001) * (.45 + .55 * ss((f(330, 59) + .3) / .5)); fold = np.exp(-(np.maximum(-sd, 0) / .0016) ** 2) * (1 - nail) * ss((f(240, 103) + .35) / .6); streak = np.clip(.42 * edge + 1.15 * under + .34 * fold, 0, 1.2) + .42 * nail * ss((f(500, 57) + .3) / .6)
        w = w + .30 * ss((-H - 40) / 160) * (1 - nail)
    cav = np.clip(.75 * gap + ss((-h - .00003) / .00016) * .8, 0, 1); d = np.clip(w * (.34 + .85 * sm + .55 * sm2 * (.3 + .7 * sm)) + cav * (.30 + .60 * w) * (1. if kind == "head" else .62) + streak * .95, 0, 1.1); d = d * (1 - .45 * rub)
    if kind == "head": d = d * (1 - .70 * sweaty) + .10 * band
    grain = .50 * f(620, 94) + .34 * f(1450, 95) + .30 * f(240, 96); g_ = ss((1.10 * d + .58 * grain + .22 * cav - .30) / .85); k = (.55 if kind == "head" else .70) * np.clip(d, 0, 1) ** 1.12 + .42 * g_ * (.35 + .65 * ss((fbm(p * 48, 3, 99) + .22) / .5)); speck = kit.drops(p + .00030 * np.c_[f(2100, 71), f(2100, 72), f(2100, 73)], .0034, .60, .00012, .00070, 3.0, .7, 71)[0] * ss(d * 2.4) * .60; k = np.clip(k + speck * .8, 0, .90) * (1 - .60 * gl if kind == "head" else 1); dc = (DIRT + (np.array([.120, .083, .053]) - DIRT) * .55 * ss((fbm(p * 26, 3, 97) + .05) / .4)[:, None]) * (1 + .4 * fbm(p * 120, 2, 73))[:, None]
    # dirt sits on skin like a glaze: it darkens and dulls before it covers
    c = c * (1 - .60 * k[:, None] * (1 - GLAZE)); c = c + (dc - c) * (k ** 1.15 * .84)[:, None]; ro = ro + (.10 if kind == "head" else .20) * k + .05 * f(700, 98) + (0 if kind == "head" else .06); c *= (.62 + .38 * np.clip(ao * 1.15, 0, 1))[:, None]; c = c * (1 + .20 * root)[:, None] if kind == "head" else c; return np.clip(c, .004, .9), np.clip(ro, .2, .95)

# ---------------------------------------------------------------- inside of the mouth
def wet_relief(kind, p):
    f = lambda k, s: noise3(p * k, s)
    if kind == "tooth": return .000016 * noise3(np.c_[p[:, 0] * 1500, p[:, 1] * 1500, p[:, 2] * 210], 61) + .000010 * f(1900, 62) - .00002 * ss((noise3(np.c_[p[:, 0] * 900, p[:, 1] * 900, p[:, 2] * 60], 63) - .55) / .1)          # fine upright ribs, a few cracks
    if kind == "tongue": return .00008 * f(880, 64) + .00005 * f(1700, 65) - .00006 * (1 - np.abs(f(210, 66))) ** 6
    if kind == "gum": return .00003 * f(1100, 67) + .00005 * f(330, 68)
    return (.00007 * f(260, 69) + .00003 * f(700, 70)) * (1 - ss((p[:, 1] + .0850) / .0070))          # smooth at the back of the throat (here y is measured on the head's own scale), or a lamp from the front draws a grey patch there
def wet(kind, p, ao, gap, rub):
    """colour and roughness of teeth, gums, tongue and the lining. Hardly any light gets past the lips, and what does lives on from wall to wall: only flesh with much red in it stays dark red instead of
    black. Five centimetres behind the front teeth it sinks into a dark, dull throat, because most lamps in the game cast no shadow and do not know that it is dark in there. The gum's points and its edge are paler and patchy, with a dark red line where they meet a tooth"""
    n = len(p); f = lambda k, s: noise3(p * k, s); b = fbm(p * 110, 3, 71); far = ss((p[:, 1] + .118) / .042); back = ss((p[:, 1] + .0860) / .0080); lit = lambda least, full, deep: (least + (1 - least) * ss(ao / full)) * (1 - deep * far)
    if kind == "tooth":
        c = np.tile([.560, .440, .300], (n, 1)); c = mix(c, (.440, .370, .270), .55 * ss((.22 - rub) / .18)); c = mix(c, (.430, .285, .150), .70 * ss((rub - .42) / .5) * (.6 + .5 * b)); c *= (1 + .10 * b + .06 * f(520, 72))[:, None]; pl = gap * (.45 + .55 * ss((f(420, 73) + .4) / .6)); c = mix(c, (.250, .165, .090), .40 * pl); st = ss((noise3(np.c_[p[:, 0] * 420, p[:, 1] * 420, p[:, 2] * 90], 74) - .25) / .4) * ss((fbm(p * 150, 2, 75) + .1) / .3); c = mix(c, (.240, .135, .062), .42 * st); c = mix(c, (.620, .350, .235), .65 * ss((p[:, 1] + .143) / .020)); r = .27 + .10 * pl + .08 * st + .04 * f(600, 76); k = lit(.92, .30, .25); away = ss((p[:, 1] + .1430) / .0220); c = mix(c, (.290, .125, .092), .80 * away); r = r + .40 * away; k = k * (1 - .30 * away)          # the side teeth take on the red of the cheeks round them, the back ones sink into the dark
    elif kind == "gum":
        pal = ss((p[:, 2] - 1.6620) / .0060) * ss((.0225 - np.abs(p[:, 0])) / .0060) * ss((p[:, 1] + .1480) / .0040); pal = np.maximum(pal, ss((p[:, 1] + .1060) / .0030)); c = np.tile([.450, .115, .092], (n, 1)); c = mix(c, (.350, .072, .060), .5 * ss((b + .1) / .4)); c = mix(c, (.500, .170, .135), .35 * ss((f(300, 77) - .1) / .4)); c = mix(c, (.530, .105, .098), .90 * pal * (.9 + .2 * b)); e = (1 - pal) * rub; c = mix(c, (.500, .225, .180), .55 * e * ss((f(260, 86) + .55) / .8)); c = mix(c, (.330, .070, .055), .60 * (1 - pal) * gap ** 2 * (.7 + .5 * f(340, 87))); r = .36 + .08 * e + .10 * pal + .05 * f(500, 78); k = lit(.90, .34, .35)
    elif kind == "tongue":
        c = np.tile([.500, .138, .108], (n, 1)); mid = np.exp(-(p[:, 0] / .0130) ** 2) * ss((p[:, 1] + .139) / .022); c = mix(c, (.440, .245, .170), np.clip(.62 * mid * (.75 + .6 * b), 0, .8)); c *= (1 + .16 * f(900, 79))[:, None]; r = .54 + .06 * f(700, 80) + .06 * mid + .10 * far; k = lit(.80, .32, .70)
    else: c = np.tile([.560, .095, .090], (n, 1)); c = mix(c, (.470, .064, .060), .5 * ss((b + .1) / .4)); c = mix(c, (.390, .100, .092), .75 * np.maximum(ss((-.1440 - p[:, 1]) / .0060), ss((np.abs(p[:, 0]) - .0190) / .0050) * ss((-.1380 - p[:, 1]) / .0070))); c = mix(c, (.300, .046, .040), .85 * back); r = .52 + .05 * f(500, 78) + .29 * back; k = lit(.95, .40, .40)
    return np.clip(c * k[:, None], .0025, .9), np.clip(r, .18, .9)

def palm(p):
    """1 on the inside of the hand"""
    N = nails()
    if "pal" not in N: n = kit.vertex_normals(N["co"], N["t"]); bk = HA.frame(); bk = bk if bk[0] > 0 else -bk; N["pal"] = ss((.10 - n @ bk) / .5) * ss((.905 - N["co"][:, 2]) / .02)
    return on_hand(p, "pal")[0]

def hat_edge(p):
    """height of the hat's lower edge above each point, in the head's own unit-scale place"""
    import beanie as K; return (K.edge_z(np.arctan2(p[:, 0], -(p[:, 1] + .045))) - joints.LIFT) / joints.SCALE

# ---------------------------------------------------------------- weeks without a wash
_g = {}
def _head():
    """the sculpted head, and how deep every point of it lies in a fold, in millimetres, at three sizes: lines, creases, hollows"""
    if not _g:
        d = np.load(CACHE + "head_hi.npz"); co, t = d["co"].astype(float), d["tris"]; n = kit.vertex_normals(co, t); e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(co),) * 2); A.data[:] = 1; A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; q = co.copy(); o = []; k = 0
        for m in (8, 45, 220):
            for _ in range(m - k): q += .6 * (A @ q - q)
            k = m; o.append(((q - co) * n).sum(1) * 1e3)
        _g.update(B=kit.BVH(co, t), co=co, t=t, n=n, C=np.stack(o, 1), path={})
    return _g
def folds(p): g = _head(); i, b, _ = g["B"].closest(p); return np.einsum("nk,nkj->nj", b, g["C"][g["t"][i]]).T
def along(p, pts, reach):
    """places relative to a line over the skin: metres along it, metres to its side (+ = to the left of somebody walking along it), 0..1 along it. Points further off than reach get 9 metres"""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d
    g = _head(); key = tuple(np.ravel(pts))
    if key not in g["path"]:
        q = np.asarray(pts, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; q = CubicSpline(l, q)(np.linspace(0, l[-1], 80)); on = lambda q, v: (lambda i, b, _: np.einsum("nk,nkj->nj", b, v[g["t"][i]]))(*g["B"].closest(q)); q = gaussian_filter1d(resample(on(q, g["co"]), 300), 10, axis=0, mode="nearest"); d = unit(np.gradient(q, axis=0)); g["path"][key] = (q, unit(np.cross(unit(on(q, g["n"])), d)), np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))], cKDTree(q))
    q, s, l, T = g["path"][key]; u = np.full(len(p), 9.); v = np.full(len(p), 9.); t = np.zeros(len(p)); m = np.nonzero(((p > q.min(0) - reach) & (p < q.max(0) + reach)).all(1))[0]
    if len(m): d, i = T.query(p[m], workers=4); near = d < reach; w = ((p[m] - q[i]) * s[i]).sum(1); m, i, d, w = m[near], i[near], d[near], w[near]; u[m] = l[i]; v[m] = np.where(w < 0, -d, d); t[m] = l[i] / l[-1]
    return u, v, t
ends = lambda t, a, b: ss(t / a) * ss((1 - t) / b)
def wipe(p, tex):
    """one wipe with the back of a dirty hand, from his right cheekbone down to the jaw: a clean cut edge towards the face, where the knuckles pressed, thinning out towards the ear, and dragged into streaks that part as the hand runs dry. tex: how much the skin holds back, -1..1. Second: where the hand has taken the old dirt along"""
    u, v, t = along(p, ((-.0425, -.1205, 1.5590), (-.0482, -.1132, 1.5450), (-.0514, -.1058, 1.5290), (-.0520, -.0985, 1.5110), (-.0494, -.0935, 1.4900)), .032); o = np.zeros(len(p)); c = np.zeros(len(p)); m = np.nonzero(v < 8)[0]
    if not len(m): return o, c
    q = p[m]; u, v, t, x = u[m], -v[m], t[m], tex[m]; one = np.zeros(len(m)); wob = noise3(q * 48, 301); e = .0022 * noise3(np.c_[u * 62, one, one], 302) + .0008 * noise3(np.c_[u * 260, one, one + 3], 303) + .0010 * noise3(q * 330, 310)          # v: + = towards the ear
    front = ss((v + .0120 - .0030 * t + e + .0004 * x) / .0034); back = 1 - ss((v + .0010 + 3 * e) / (.0230 + .004 * t)); long = ends(t + .04, .26, .36); s = .60 * noise3(np.c_[u * 16, v * 150 + .7 * wob, one], 305) + .42 * noise3(np.c_[u * 24, v * 330 + 1.3 * wob, one + 7], 306) + .20 * noise3(np.c_[u * 45, v * 800 + 2.6 * wob, one + 11], 307)
    dry = -.80 + .52 * ss((t - .35) / .65) + .30 * ss((v - .003) / .016) + .18 * noise3(q * 110, 308); o[m] = front * back * (.34 + .66 * ss((s + .20 * x - dry) / 1.10)) * (.94 + .24 * noise3(q * 85, 309)) * long; c[m] = ss((v + .0145 + e) / .0045) * (1 - ss((v + .004) / .010)) * long; return np.clip(o, 0, 1), c          # a third stays on the skin even between the streaks: clean pink skin next to them looks like a graze
def soot(p, tex):
    """sooty fingers have been at his left temple and slid down over the cheekbone: a cloud of fine grains, dense where they pressed, a few streaks where they slid"""
    u, v, t = along(p, ((.0665, -.0850, 1.5930), (.0635, -.0925, 1.5800), (.0585, -.1015, 1.5660), (.0530, -.1095, 1.5530), (.0485, -.1140, 1.5400)), .032); o = np.zeros(len(p)); m = np.nonzero(v < 8)[0]
    if not len(m): return o
    q = p[m]; u, v, t, x = u[m], v[m], t[m], tex[m]; one = np.zeros(len(m)); w = np.interp(t, [0, .2, .45, .7, 1], [.0140, .0170, .0160, .0120, .0080]); r = np.abs(v + .0040 * noise3(q * 55, 322)) / w + .50 * fbm(q * 80, 4, 323); body = ss((1.24 - r) / 1.00) * ends(t + .08, .22, .50)
    slid = ss((t - .28) / .30); st = .6 * noise3(np.c_[u * 30, v * 500 + noise3(q * 60, 325), one], 341) + .4 * noise3(np.c_[u * 50, v * 1200, one + 2], 342); o[m] = body * np.clip(.62 + .55 * x + .70 * st * slid + .35 * noise3(q * 230, 326), 0, 1.25) * (1 - .30 * slid); return np.clip(o, 0, 1)
TRACKS = (((.0236, -.1350, 1.6190), (.0239, -.1358, 1.6142), (.0243, -.1370, 1.6110), (.0251, -.1391, 1.6044), (.0264, -.1421, 1.5976)), .0015, .75), (((-.0607, -.0996, 1.6140), (-.0613, -.0997, 1.5981), (-.0623, -.1000, 1.5841), (-.0619, -.0998, 1.5702), (-.0640, -.1007, 1.5564), (-.0615, -.1003, 1.5427)), .0022, .70), (((.0585, -.1051, 1.6143), (.0593, -.1054, 1.6003), (.0602, -.1057, 1.5863), (.0591, -.1053, 1.5724), (.0619, -.1068, 1.5588), (.0608, -.1067, 1.5450), (.0568, -.1054, 1.5311)), .0024, .90), (((.0538, -.0595, 1.4816), (.0493, -.0584, 1.4733), (.0469, -.0577, 1.4637), (.0469, -.0585, 1.4538), (.0473, -.0598, 1.4439), (.0457, -.0588, 1.4341)), .0022, .80)          # the ways a drop finds down the sculpt from under the hat and from behind the jaw
def tracks(p, tex):
    """sweat has run down from under the hat, by its weight and round the forms, and washed the dirt out of its way: how clean, and the dirt it left along its banks. Never even in width and nowhere quite clean, or it looks like a scar"""
    o = np.zeros(len(p)); e = np.zeros(len(p))
    for k, (pts, wd, a) in enumerate(TRACKS):
        u, v, t = along(p, pts, .013); m = np.nonzero(v < 8)[0]
        if not len(m): continue
        q = p[m]; u, v, t, x = u[m], v[m], t[m], tex[m]; one = np.zeros(len(m)); v = np.abs(v + .0022 * noise3(np.c_[u * 60, one + k, one], 351) + .0008 * noise3(np.c_[u * 240, one + k, one], 352) + .0009 * noise3(q * 420, 357)); w = wd * (1 + .55 * noise3(np.c_[u * 90, one + k, one], 353) + .35 * noise3(np.c_[u * 330, one + k, one], 354)) * (1 - .45 * t); run = a * ss((noise3(np.c_[u * 60, one + k, one], 355) + .75) / .60) * ends(t, .06, .30) * (.45 + .55 * ss((t - .04) / .16)); o[m] = np.maximum(o[m], run * (.62 * np.exp(-(v / w) ** 2) + .38 * np.exp(-(v / (2.6 * w)) ** 2)) * np.clip(.78 - .55 * x + .40 * noise3(q * 300, 358), 0, 1)); e[m] = np.maximum(e[m], run * np.exp(-((v / w - 1.9) / .70) ** 2) * ss((noise3(q * 200, 356) + .10) / .6) * ss((t - .35) / .4))
    return np.clip(o, 0, 1), e
FILM = np.array([.062, .0462, .0332]); FAT = np.array([.031, .0236, .0170]); SOOT = np.array([.033, .0258, .0200]); DUST = np.array([.205, .163, .120]); GREY = np.array([.086, .068, .051])
def grime(p, c, h, ao, po, th, lip, br, E, fr, rim, car, ear):
    """weeks without a wash, laid on in the order it came: a thin film over everything, rubbed thin on what sticks out and thick in what does not; sweat and fat that carried dirt down from under the hat; dirt worked into every fold, pore and line of the skin; one wipe with the back of a hand; soot from the fingers; sweat that has run through all of it; dust in the stubble. Round the eyes and the mouth it stays thinnest. No red in any of it, or it looks like a graze"""
    n = len(p); p_ = p @ ASKEW; f = lambda k, s: noise3(p_ * k, s); x, y, z = p.T; ex = E[:, 0] * np.sign(x); ez = E[:, 2]; C1, C2, C3 = folds(p); L = ss((lip + .0008) / .0018); one = np.zeros(n)
    # what the skin holds: the net of fine lines and the pores of relief(), and grain finer than either
    net = skin_net(p); grain = .30 * f(900, 206) + .45 * f(1900, 207) + .45 * f(3100, 208); high = ss((h - .00001) / .00006); tex = np.clip(.95 * net + 1.1 * po + .42 * grain - .25 * high - .32, -1, 1)
    broad = org(p, 24, 201, 4); mid = org(p, 80, 203, 4, .8); small = fbm(p * 300, 3, 205); s_ = np.sign(x)[:, None]; cheek = ss((1.594 - z) / .012); A = unit(np.array([.60, .62, -.50]) * np.c_[s_, s_ * 0 + 1, s_ * 0 + 1]); A = unit(A * cheek[:, None] + np.array([.95, .30, .05]) * np.c_[s_, s_ * 0 + 1, s_ * 0 + 1] * (1 - cheek[:, None])); r_ = unit(p - np.array([0, -.045, 0]) * 1. - np.c_[one, one, z]); B_ = np.cross(A, r_); wob = noise3(p * 45, 218); rub_ = .60 * noise3(np.c_[(p * A).sum(1) * 48, (p * B_).sum(1) * 250 + 2.2 * wob, one], 219) + .30 * noise3(np.c_[(p * A).sum(1) * 80, (p * B_).sum(1) * 640 + 5 * wob, one], 220)          # and rubbed again and again: streaks out over the cheeks and across the forehead
    eye = np.exp(-((ex - .001) / .0190) ** 4 - ((ez - .0005) / .0090) ** 4) * fr; mouth = np.exp(-(np.maximum(-lip, 0) / .0040) ** 2); root = np.exp(-(x / .0150) ** 4 - ((z - 1.5800) / .0180) ** 4) * (y < -.115); clear = (1 - .70 * eye) * (1 - .50 * mouth) * (1 - .62 * root); nk = ss((1.466 - z) / .020); up = ss((z - 1.590) / .012)
    uneven = .22 + .66 * ss((org(p, 21, 264, 3) + .06) / .22); under = G_(np.c_[np.abs(x), y, z], (.0135, -.146, 1.5290), (.0085, .02, .0045))          # hollows of the cheeks: not the same on both sides; below the nostrils no smudges
    flank = ss((th - 47) / 9) * ss((90 - th) / 8) * ss((z - 1.500) / .02)          # in front of the ears: skin left bare there catches the side lamp and stands out as a pale waxy band
    zone = .54 + .27 * ss((th - 36) / 34) * ss((z - 1.540) / .020) + .20 * ss((1.522 - z) / .030) + .26 * nk + .44 * ss((th - 74) / 12) + .42 * ear + .15 * up * ss((x + .012) / .032) - .10 * G_(p, (-.040, -.116, 1.535), (.020, .04, .034), False) + .42 * flank * (1 - .55 * (x < 0)) - .27 * np.exp(-((ex - .003) / .0250) ** 4 - ((ez + .0045) / .0150) ** 4) * fr - .15 * G_(p, (0, -.150, 1.562), (.0080, .03, .020)) - .16 * G_(p, (.041, -.117, 1.5545), (.017, .03, .0095)) * (x > 0) + .30 * G_(p, (-.0115, -.158, 1.5440), (.0085, .02, .0110), False) + .16 * G_(p, (.020, -.135, 1.480), (.018, .03, .016), False)          # hands and sleeves rub the middle of the face, tears the eyes; it stays at the edges, on the jaw, the neck and where his nose has run
    film = zone + 1.00 * broad + .60 * mid + .14 * small + .40 * rub_ * ss((org(p, 30, 223, 3) + .10) / .34) * ss((78 - th) / 10) * ss((z - 1.492) / .014) * (1 - ss((30 - th) / 10) * ss((1.556 - z) / .012)) + (.15 * np.clip(C3 / 2, -1, 1.2) * uneven + .10 * np.clip(C2 / .5, -1, 1) * uneven) * (1 - .6 * nk) * (1 - .85 * under); stain = ss((org(p, 52, 215, 5) - .02) / .16)
    b = np.maximum(hat_edge(p) - .0045 - z, 0); a_ = np.arctan2(x, -(y + .045)) * np.hypot(x, y + .045); fing = .60 * noise3(np.c_[a_ * 80, b * 14, one], 211) + .42 * noise3(np.c_[a_ * 230, b * 30, one], 212) + .26 * noise3(np.c_[a_ * 600, b * 75, one], 213); reach = .0100 + .0190 * ss((fing + .42) / .92) + .0090 * ss((th - 36) / 25)          # the rolled edge of the hat hangs 4.5 mm below its line
    fat = np.clip(1.10 * ss((1.24 - b / reach) / 1.10) * (.80 + .20 * ss((mid + .30) / .5)) + .45 * np.exp(-(b / (.0034 + .0014 * mid)) ** 2) + .16 * tex * np.exp(-((b / reach - .6) / .35) ** 2), 0, 1)
    crease = np.clip(.26 * ss(C1 / .11) + .62 * np.clip(C1 / .27, 0, 1.15) ** 2 * (.45 + .55 * ss((f(380, 231) + .30) / .5)) + .50 * np.clip(C2 / .60, 0, 1.2) * (1 - .7 * nk) * (1 - (1 - uneven) * ss((th - 24) / 10) * (1 - ear)) + .22 * np.clip(C3 / 2.5, 0, 1) * (1 - .7 * nk) * uneven + ear * (.50 * ss(C2 / .55) + .45 * ss(C3 / 1.8)), 0, 1.1) * (.72 + .45 * ss((small + .35) / .6)) * (1 - L) * (1 - .15 * ear) * (1 - .85 * under) * (1 - .75 * np.exp(-((ex - .0245) / .0085) ** 4 - ((ez + .001) / .0120) ** 4)) * (1 - .55 * np.exp(-((ex + .0060) / .0105) ** 4 - ((ez + .0130) / .0060) ** 4) * fr) * (1 - .50 * G_(p, (.0190, -.142, 1.5440), (.0070, .014, .0065)))          # thinner right under the eyes and where the wings of the nose begin: thick it looks like a bruise there, and like a plug
    w, swept = wipe(p, tex); s = soot(p, tex); q = np.c_[p[:, 0] * 30, p[:, 1] * 30, z * 230 + 2.2 * noise3(p * 40, 221)]; ring = nk * (.30 + .45 * ss((broad + .30) / .6) + .45 * ss((noise3(q, 222) - .02) / .45))
    clean, bank = tracks(p, tex); lay = lambda d, a: d + (1 - d) * np.clip(a, 0, 1); d = lay(.12 + .78 * ss((film - .08) / .92), .20 * stain) * clear * (1 - .28 * swept)          # thick or rubbed off, seldom in between: an even coat looks like a tan
    d = lay(d, .94 * fat * (1 - .45 * root)); d = lay(d, .88 * crease * (1 - .35 * eye) * (1 - .3 * mouth) * (1 - .6 * root)); d = lay(d, .68 * crow(p)[0]); d = lay(d, .80 * ring); d = lay(d, .90 * w); d = lay(d * (1 - .74 * clean), .24 * bank)
    d = np.clip(d + .26 * tex * np.clip(d * 1.7, 0, 1) * (1 - .8 * L), 0, 1) * (1 - .75 * rim) * (1 - .75 * car) * (1 - .45 * L); s = s * (1 - .45 * clean)
    tone = np.clip(1.0 * fat + .55 * flank * (x > 0) * (.35 + .65 * ss((mid + .25) / .45)) + .85 * crease + 1.0 * w + .75 * ring + .40 * bank + .34 * ss((mid + .1) / .5) + .5 * np.maximum(tex, 0), 0, 1); dc = FILM + (GREY - FILM) * (.75 * ss((org(p, 34, 217, 3) + .10) / .4))[:, None]; dc = (dc + (FAT - dc) * tone[:, None]) * (1 + .20 * small + .10 * grain)[:, None]
    k = np.clip(d, 0, .95)[:, None]; c = c * (1 - .42 * k * (1 - GLAZE)); c = c + (dc - c) * k * .90; k = np.clip(s, 0, 1)[:, None]; c = c * (1 - .25 * k); c = c + (SOOT * (1 + .3 * grain)[:, None] - c) * .92 * k
    dust = br * ss((org(p, 38, 224, 4) + .02) / .22) * np.clip(.62 + .40 * mid + .30 * grain, 0, 1) * (1 - .8 * L); c = c + (DUST * (1 + .25 * grain)[:, None] - c) * (.40 * dust)[:, None]
    sp_ = kit.drops(p + .00030 * np.c_[f(2100, 71), f(2100, 72), f(2100, 73)], .0040, .55, .00012, .00062, 3.0, .7, 71)[0] * (1 - .8 * eye); c = c + (FAT * .8 - c) * (.55 * sp_ * ss(d * 2))[:, None]
    ro = .74 - .15 * fat - .10 * np.exp(-(x / .012) ** 2 - ((z - 1.552) / .022) ** 2) * (y < -.13) + .10 * film + .16 * ss((th - 36) / 26) * (1 - .4 * ear) + .12 * s + .10 * dust - .06 * w - .04 * clean + .05 * grain - .05 * L; return c, ro

# ---------------------------------------------------------------- eyes
def lid_gap(X, Z, sd):
    """how far below the edge of the upper lid and above that of the lower one a point of the eyeball lies, seen from the front; X outwards, Z up, from the eye's centre"""
    T = traces(); C = FC.EYE * (sd, 1, 1); i = "lr"[sd < 0]; tip = TIP[i]; o = []
    for nm in ("lid_", "low_"): q = (T[nm + i] - C)[:, [0, 2]] * (sd, 1); q = q[np.argsort(q[:, 0])]; q = np.r_[[(-.0140, -.0030)], q, [tip]]; o.append(np.interp(X, q[:, 0], q[:, 1]))
    return o[0] - Z, Z - o[1]
def eye(q, sd):
    """colour and roughness of the eyeball; q: angle from the pole, angle round it. Whites that have not slept for days, yellowish grey, red and veined towards the corners; the lids' shadow lies on it, because nothing in the game casts one there"""
    an, az = q[:, 0], q[:, 1]; d = np.degrees(an); seed = int(sd < 0); X = .0121 * np.sin(an) * np.cos(az) * sd; Z = .0121 * np.sin(an) * np.sin(az); up, low = lid_gap(X, Z, sd); w = np.c_[X, Z, .4 * an * .0121]; n = noise3(w * 420, 5 + seed); side = np.abs(X) / .0121; ragged = noise3(w * 300, 35 + seed)
    c = np.tile([.232, .190, .138], (len(q), 1)) * (1 + .09 * n + .05 * noise3(w * 1500, 6 + seed))[:, None]; red = np.clip(ss((side - .40 + .09 * ragged) / .56) + .60 * ss((.0018 - low) / .0018), 0, 1); c = mix(c, (.215, .078, .055), .72 * red)
    c = mix(c, (.262, .118, .082), .80 * ss((d - 46 + 9 * ragged) / 38) * (X > 0) * (.85 + .15 * n))          # raw, moist skin where the white ends
    b = Z + .0011 * noise3(w * 330, 15 + seed) + .0005 * noise3(w * 1100, 16 + seed); v = lambda f, k, wd: ss(1 - np.abs(noise3(np.c_[b * f, X * f * .09, 0 * X + k], 23 + seed)) / wd); veins = (1.0 * v(520, 0, .085) * ss((noise3(w * 260, 25 + seed) + .34) / .3) + .75 * v(1150, 3, .14) * ss((noise3(w * 420, 26 + seed) + .16) / .3)) * ss((side - .44) / .30); c = mix(c, (.150, .026, .019), .80 * np.clip(veins, 0, 1))          # they come from the corners and thin out before the iris
    f = noise3(np.c_[np.cos(az) * 26, np.sin(az) * 26, d * .05], 8 + seed); f2 = noise3(np.c_[np.cos(az) * 60, np.sin(az) * 60, d * .10], 9 + seed); m = noise3(np.c_[np.cos(az) * 9, np.sin(az) * 9, d * .12], 5 + seed); iris = np.array([.0400, .0475, .0495]) * (1 + .60 * f + .35 * f2 + .25 * m)[:, None]; iris = iris + np.array([.026, .018, .007]) * (.75 * ss((19 - d) / 7) * (.7 + .5 * m))[:, None]; iris = iris * (1 - .84 * ss((d - 24.2) / 4.0))[:, None]; iris = iris * (1 - .985 * ss((12.1 - d) / 2.0))[:, None]
    k = ss((d - 27.4) / 2.2)[:, None]; c = iris * (1 - k) + c * k; o_ = ss((X - .0048 + .0007 * ragged) / .0058); dark = np.clip(.90 * np.exp(-(np.maximum(up, 0) / .0032) ** 1.3) + .34 * np.exp(-(np.maximum(low, 0) / .0008) ** 1.5) + (.42 - .28 * o_) * ss((side - .76) / .24), 0, .86); dark = dark + (np.minimum(dark, .26 + .34 * np.exp(-np.maximum(np.minimum(up, low + .0002), 0) / .00045)) - dark) * o_; c = c * (1 - dark)[:, None]          # towards the outer corner the lids close in from both sides: shaded like the middle it would be a black hole there, seen from the side
    ro = .11 + (.55 + .05 * n) * ss((d - 24.4) / 2.4); ro = ro + (.16 - ro) * .8 * np.exp(-((low - .0003) / .0004) ** 2) * ss((np.abs(d - 27) - 1) / 1.5); return np.clip(c, .0015, .9), ro
def eye_relief(r):
    """height over the unwrapped eyeball, r in metres from the pole as the unwrap stretches it: the light globe is nearly a ball, a real cornea is a smaller one set into it with a groove round it. Lamps then mirror smaller and stay on the iris"""
    a = np.linspace(0, 95, 1500); g = np.radians(a); have = g + np.arctan(.85e-3 * .9 * 2 * a / 31 ** 2 * np.degrees(1) / .0121 * np.clip(1 - (a / 31) ** 2, 1e-3, None) ** -.1 * (a < 31)); want = np.arcsin(np.clip(.0121 * np.sin(g) / .0062, 0, .80)); t = np.where(a < 28, np.clip(want - have, 0, .30), 0); t = t * ss((28.5 - a) / 3) - .20 * np.exp(-((a - 30) / 1.6) ** 2); x = a / 95 * .0125 * 1.6; h = -np.r_[0, np.cumsum((np.tan(t[1:]) + np.tan(t[:-1])) / 2 * np.diff(x))]; return np.interp(r, x, h)

# ---------------------------------------------------------------- hairs
class Hairs:
    """grows strands along the skin and draws them into the atlas. x: rest positions, t: triangles, U: atlas uv per corner"""
    def __init__(self, x, t, U, R): self.x, self.t, self.U, self.R = x, t, U, R; self.B = kit.BVH(x, t); self.n = kit.vertex_normals(x, t); self.tr = {k: np.ones((R, R), np.float32) for k in ("dark", "mid", "grey")}; self.fine = 1.0
    def roots(self, dens, fn, seed):
        """random follicles, dens per square metre where fn is 1"""
        r = np.random.default_rng(seed); a = self.x[self.t]; ar = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2; w = fn(a.mean(1)); m = ar * w; k = int(dens * m.sum()); i = r.choice(len(a), k, p=m / m.sum()); u = np.sqrt(r.random(k)); v = r.random(k); b = np.c_[1 - u, u * (1 - v), u * v]; return np.einsum("nk,nkj->nj", b, a[i]), r
    def grow(self, p, flow, length, r, steps=5, wild=.25, bend=.0, pick=(.72, .20, .08), width=1, vary=(.55, 1.15), halt=None):
        """bend: how far a strand turns to one side from root to tip, in radians, each by its own share; vary: shortest and longest, as a share of length; halt: where this is above one half a strand ends"""
        k = len(p); w = r.normal(size=(k, 3)) * wild; turn = r.normal(size=k) * bend / steps; L = (length(p) if callable(length) else length) * r.uniform(*vary, k); st = (L / steps)[:, None]; i, b, _ = self.B.closest(p); uv = [np.einsum("nk,nkj->nj", b, self.U[i])]; cut = []; once = np.zeros(k, bool); stop = np.zeros(k, bool); cur = p.copy()
        for s in range(steps):
            n = unit(np.einsum("nk,nkj->nj", b, self.n[self.t[i]])); d = flow(cur) + w; d = unit(d - (d * n).sum(1, keepdims=True) * n); d = d + np.cross(n, d) * (turn * (s + .5))[:, None]; q = cur + d * st; stop |= halt(q) > .5 if halt else False; i, b, _ = self.B.closest(q); cur = np.einsum("nk,nkj->nj", b, self.x[self.t[i]]); u = np.einsum("nk,nkj->nj", b, self.U[i]); jump = np.linalg.norm(u - uv[-1], axis=1) * self.R; far = ~(jump < 6 * np.median(jump) + 2); stop |= far & once; new = far & ~once; once |= far; uv.append(np.where(stop[:, None], uv[-1], u)); cut.append(new)
        P = np.stack(uv, 1); J = np.stack(cut, 1); g = r.choice(3, k, p=pick); at = np.where(J.any(1), J.argmax(1), -1); A = P.copy(); B2 = P.copy()          # where the unwrap jumps to another island, the hair is drawn up to the seam and past it on both sides
        for s in range(steps):
            m = at == s
            if m.any(): v = P[m, s] - P[m, max(s - 1, 0)]; w = P[m, min(s + 2, steps)] - P[m, s + 1]; A[m, s + 1:] = (P[m, s] + v)[:, None]; B2[m, :s + 1] = (P[m, s + 1] - w)[:, None]
        px = lambda Q: np.round(np.stack([Q[..., 0] * self.R - .5, (1 - Q[..., 1]) * self.R - .5], -1) * 16).astype(np.int32); XA, XB = px(A), px(B2); XY = np.concatenate([XA, XB[at >= 0]]); g2 = np.r_[g, g[at >= 0]]; y0, y1 = max(0, int(XY[..., 1].min() / 16) - 3), int(XY[..., 1].max() / 16) + 4
        for j, nm in enumerate(("dark", "mid", "grey")):
            m = np.nonzero(g2 == j)[0]
            for q in range(8):          # drawn in eight layers, so crossing hairs darken each other
                for z, a in ((steps, .40), (max(1, round(steps * .70)), .35), (max(1, round(steps * .40)), .35)):          # whole, without its tip, only the root: a hair thins out towards its tip
                    im = np.zeros((self.R, self.R), np.uint8); cv2.polylines(im, list(XY[m[q::8], :z + 1]), False, 255, width, cv2.LINE_AA, 4); self.tr[nm][y0:y1] *= 1 - im[y0:y1].astype(np.float32) * (self.fine * a / 255)
        return k

def flow_beard(p):
    """neighbours point the same way, and the way turns slowly from place to place: on the upper lip down and outwards, on chin and jaw down, on the cheeks down and a little forwards, on the throat sideways and up"""
    s = np.sign(p[:, 0]); th = theta(p); z = p[:, 2]; o = 0 * s; d = np.stack([s * .22 * ss(th / 25) - s * .30 * ss((th - 34) / 22), -.34 * ss((th - 34) / 26), -1 + o], -1); lip = ss((z - 1.508) / .004) * ss((29 - th) / 7) * ss((1.531 - z) / .006); nk = ss((1.450 - z) / .016)
    d = d + (np.stack([s * (.40 + 15 * np.abs(p[:, 0])), .15 + o, -1 + o], -1) - d) * lip[:, None]; d = unit(d) + (np.stack([s * .80, .32 + o, .22 + o], -1) - unit(d)) * nk[:, None]; return unit(d) + .30 * np.stack([noise3(p * 95, 71), noise3(p * 95, 72), noise3(p * 95, 73)], -1) + .16 * np.stack([noise3(p * 300, 74), noise3(p * 300, 75), noise3(p * 300, 76)], -1)
def flow_scalp(p): s = np.sign(p[:, 0]); th = theta(p); k = ss((th - 105) / 40); return np.stack([k * (.34 + .30 * noise3(p * 60, 47)), .30 + .15 * ss((th - 70) / 30), -1 + 0 * s], -1)          # at the nape all of it leans to one side: no parting
def flow_brow(B, sgn):
    """upwards at the inner end, then outwards, at the tail outwards and down; hairs of the upper edge lean down and those of the lower edge up, so they close towards the middle"""
    T = cKDTree(B); t = unit(np.gradient(B, axis=0)); u = np.linspace(0, 1, len(B))
    def f(p): d, i = T.query(p); a = u[i]; up = np.array([0, -.15, 1.0]); above = (p[:, 2] - B[i][:, 2]) / .0036; return t[i] * (.30 + .95 * ss(a / .30))[:, None] + up * (1.05 * (1 - ss(a / .42)) + .14 - .46 * ss((a - .50) / .35) - .42 * np.clip(above, -1, 1) * ss((a - .08) / .25))[:, None] + .13 * np.stack([noise3(p * 260, 77), 0 * a, noise3(p * 260, 78)], -1)
    return f
def brow_density(B):
    """thinning out to both ends and towards the edges; a few strays keep close to it. A good 20 mm stay bare between the two"""
    T = cKDTree(B); u = np.linspace(0, 1, len(B)); hw = np.interp(u, [0, .10, .35, .6, .82, 1], [.0030, .0042, .0044, .0036, .0022, .0009])
    return lambda p: (lambda d, i: np.maximum(ss((1.12 + .30 * noise3(p * 170, 89) + .16 * noise3(p * 520, 88) - d / hw[i]) / .66), .035 * ss((1.42 - d / hw[i]) / .3)) * (p[:, 1] < -.08) * ss((np.abs(p[:, 0]) - .0092 + .0016 * noise3(p * 420, 90)) / .0085) * np.interp(u[i], [0, .07, .22, .9, 1], [.25, .62, 1, .9, .4]))(*T.query(p, workers=4))
def brow_length(B):
    """shorter at the inner end, at the tail and along the edges, where a long hair would stick out"""
    T = cKDTree(B); u = np.linspace(0, 1, len(B)); hw = np.interp(u, [0, .10, .35, .6, .82, 1], [.0030, .0042, .0044, .0036, .0022, .0009]); return lambda p: (lambda d, i: np.interp(u[i], [0, .12, .35, .75, 1], [.0044, .0058, .0074, .0066, .0045]) * (1 - .45 * ss((d / hw[i] - .55) / .7)))(*T.query(p, workers=4))
def lashes(H, T, r):
    """single curved hairs from the edges of the lids, one beside the other with a little play, fanned out, longer towards the outer corner; between the long ones of the upper lid stand short ones. The roots are looked up from the front: the nearest point of the mesh is half the time the underside of the lid, where nobody sees them"""
    for sd, i in ((1, "l"), (-1, "r")):
        for nm, up, L, k, m in (("lid_", 1, .0023, 62, .00020), ("lid_", 1, .0012, 50, .00012), ("low_", -1, .0013, 34, .00020)):
            e = resample(T[nm + i], 400); at = (.035 + .945 * (np.arange(k) + .5 + r.uniform(-.30, .30, k)) / k) * (len(e) - 1); q = np.stack([np.interp(at, np.arange(len(e)), e[:, j]) for j in range(3)], 1); f, b, _ = H.B.rays(np.c_[q[:, 0], np.full(k, -.30), q[:, 2] + up * (m + .00008 * r.random(k))], np.tile([0, 1., 0], (k, 1))); ok = f >= 0
            if not ok.any(): continue
            q = np.einsum("nk,nkj->nj", b[ok], H.x[H.t[f[ok]]]); out = lambda a: (a[:, 0] * sd - FC.EYE[0]) / .0125          # -1 inner corner .. 1 outer corner
            H.grow(q, lambda a: np.stack([sd * np.interp(out(a), [-1, -.3, .4, 1], [-.55, -.10, .45, 1.15]), np.full(len(a), -.2), np.full(len(a), float(up))], -1), lambda a: L * np.interp(out(a), [-1, -.5, .5, 1], [.45, .85, 1.12, .90]), r, 4, .09, .30, pick=(1, 0, 0), vary=(.70, 1.12))

def head_hair(x, t, U, R, mm):
    """all the hair on the head; returns how much of the skin each kind of hair hides. A hair is thinner than a texel, so one alone only tints it"""
    H = Hairs(x, t, U, R); w = lambda d: float(np.clip(d / mm, .05, .95)); c = {}; T = traces(); H.fine = w(.00018); p, r = H.roots(112e4, beard, 1); c["stubble"] = H.grow(p, flow_beard, lambda q: .0034 - .0017 * ss((1.462 - q[:, 2]) / .022), r, 4, .15, .45, pick=(.66, .19, .15), vary=(.35, 1.2), halt=hairless); H.fine = w(.00013); p, r = H.roots(150e4, beard, 11); c["dots"] = H.grow(p, flow_beard, .0011, r, 2, .22, pick=(.80, .14, .06), halt=hairless); H.fine = w(.00014); p, r = H.roots(170e4, lambda q: scalp(q) ** 1.5, 2); c["cropped"] = H.grow(p, flow_scalp, .0085, r, 5, .20, .25, pick=(.74, .18, .08), halt=hairless); H.fine = w(.00016)
    for i, nm in enumerate(("brow_l", "brow_r")): B = T[nm]; p, r = H.roots(330e4, brow_density(B), 3 + i); c[nm] = H.grow(p, flow_brow(B, 1), brow_length(B), r, 5, .11, .22, pick=(.80, .15, .05), vary=(.6, 1.15))
    H.fine = w(.00020); lashes(H, T, np.random.default_rng(9)); print("  hairs:", c); return {k: 1 - v for k, v in H.tr.items()}
HAIR = dict(dark=(.020, .0135, .0095), mid=(.046, .029, .018), grey=(.165, .140, .113))
