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
    _t["lips"] = np.concatenate([_t["upper"], _t["lower"]]); return _t

def lip_field(p):
    """signed distance to the edge of the red of the lips (+ inside), and distance to the slit"""
    T = traces(); o = np.full(len(p), -.05); s = np.full(len(p), .05); m = (p[:, 1] < -.10) & (np.abs(p[:, 0]) < .045) & (np.abs(p[:, 2] - 1.503) < .03); q = p[m][:, [0, 2]]; P = T["lips"][:, [0, 2]]; d = cKDTree(resample(P, 600)).query(q, workers=4)[0]; o[m] = np.where(inside(P, q), d, -d); s[m] = cKDTree(resample(T["slit"][:, [0, 2]], 300)).query(q, workers=4)[0]; return o, s

def theta(p): return np.degrees(np.arctan2(np.abs(p[:, 0]), -(p[:, 1] + .045)))
def beard(p, stray=True):
    """how thickly the stubble grows, 0..1"""
    th = theta(p); z = p[:, 2]; hi = np.interp(th, [0, 9, 16, 24, 34, 48, 62, 71, 77, 92, 98], [1.5275, 1.5265, 1.5215, 1.5150, 1.5120, 1.5140, 1.5240, 1.5400, 1.5700, 1.6000, 1.52]); lo = np.interp(th, [0, 25, 45, 65, 80, 98], [1.4040, 1.4080, 1.4220, 1.4420, 1.4680, 1.500]); w = .0085 * fbm(p * 75, 3, 5); d, _ = lip_field(p)
    b = ss((hi - z + .0020 + w) / .0190) * ss((z - lo + w) / .0140) * ss((97 - th) / 9) * ss((.0004 - d + .0005 * noise3(p * 900, 44)) / .0019) * (1 - ear_mask(p));          # none on the ear itself
    patchy = .80 + .20 * ss((fbm(p * 75, 2, 9) + .35) / .5); full = np.maximum(G_(p, (0, -.140, 1.475), (.024, .03, .017)), G_(p, (.014, -.145, 1.5165), (.018, .03, .008))); below = G_(p, (.020, -.140, 1.4905), (.0095, .03, .0050)); neck = ss((1.452 - z) / .012); o = b * (1 - .42 * neck) * np.maximum(patchy * .78, full) * (1 - .55 * below) * (.55 + .45 * ss((np.abs(p[:, 0]) - .0015) / .003) ** (z > 1.512)); return np.maximum(o, .010 * ss((hi + .015 - z) / .012) * (z > lo) * (th < 80) * (th > 14) * (d < -.0004) * (1 - ear_mask(p))) if stray else o
def scalp(p):
    """cropped hair that shows under the hat: sideburns, round the ears, nape"""
    th = theta(p); z = p[:, 2]; w = .0045 * noise3(p * 140, 4) + .0070 * noise3(p * 45, 6); nape = ss((z - np.interp(th, [100, 116, 140, 165, 180], [1.548, 1.520, 1.508, 1.502, 1.500]) + w) / .013) * ss((th - 94) / 5); front = ss((th - np.interp(z, [1.550, 1.574, 1.588, 1.602, 1.620], [73, 71, 67, 59, 50]) + w * 420) / 7) * ss((z - 1.553 + w) / .012) * (th < 100); top = 0; d = np.abs(np.abs(p[:, 0]) - .080) ; ear = ear_mask(p); return np.clip(np.maximum(np.maximum(nape, front), top), 0, 1) * (1 - ear)
_e = {}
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
def oily(p):
    """where the face's pores are wide: nose, cheeks beside it, chin, between the brows"""
    return np.clip(np.maximum.reduce([G_(p, (0, -.158, 1.541), (.021, .03, .020)), .95 * G_(p, (.036, -.122, 1.543), (.022, .04, .020)), .70 * G_(p, (0, -.145, 1.478), (.03, .03, .018)), .60 * G_(p, (0, -.140, 1.597), (.026, .04, .016))]) + .22, 0, 1)
def relief(kind, p, mm, n=None):
    """height in metres on top of the sculpt"""
    f = lambda k, s: noise3(p * k, s); h = np.zeros(len(p)); fine = .0002 / max(mm, .0002)
    if kind == "head":
        nose = G_(p, (0, -.158, 1.541), (.020, .03, .020)); cheek = G_(p, (.045, -.118, 1.546), (.026, .04, .020)); ch = G_(p, (0, -.145, 1.478), (.03, .03, .018)); lip, slit = lip_field(p); L = ss((lip + .0006) / .0016); eye = np.exp(-(np.linalg.norm(p - FC.EYE * np.where(p[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]), axis=1) / .019) ** 4)
        m = (.35 + .65 * np.maximum(np.maximum(nose, cheek), ch)) * (1 - L) * (1 - .8 * eye) * (1 - ear_mask(p) * .6); po = pores(p, oily(p)); h -= .000105 * po * (1 - L) * (1 - .8 * eye) * (1 - ear_mask(p) * .5) * fine; h -= .000024 * m * ss((f(1330, 12) - .30) / .40) * fine; h += .000016 * f(2300, 13) * (1 - L) * fine
        h -= (.000022 + .000016 * ss((fbm(p * 60, 2, 86) + .2) / .5)) * (1 - np.abs(f(560, 14))) ** 3 * (1 - L); h -= .000014 * (1 - np.abs(f(900, 87))) ** 3 * (1 - L) * fine; h += .00005 * f(210, 15) * (1 - L); fore = ss((p[:, 2] - 1.598) / .008) * ss((62 - theta(p)) / 14); q = np.c_[p[:, 0] * 95 + 2 * noise3(p * 60, 3), p[:, 1] * 40, p[:, 2] * 640 + 3.0 * noise3(p * 70, 4)]; h -= .000038 * fore * (1 - np.abs(noise3(q, 17))) ** 4
        x = p[:, 0]; r = lip_lines(p); h -= .000120 * L * r * ss(lip / .0016 + .3); h += (.000030 * f(1300, 19) + .000050 * np.maximum(f(620, 45), 0) * ss((f(150, 46) + .1) / .4)) * L; h -= .00016 * np.exp(-(slit / .0007) ** 2) * L                    # dry lips split in little upright creases
        nk = ss((1.470 - p[:, 2]) / .02) * ss((theta(p) * -1 + 110) / 20); q = np.c_[p[:, 0] * 70, p[:, 1] * 70, p[:, 2] * 330 + 2.2 * noise3(p * 45, 6)]; h -= .00006 * nk * (1 - np.abs(noise3(q, 21))) ** 5
    else:
        N = nails(); W, sd, ax, tip = on_hand(p, "W", "sd", "ax", "tip"); nail = ss((sd + .0002) / .0005); h += .34 * HA.knuckles(p, W, broad=0, folds=1, wmin=.0003) * (1 - nail) * (.25 + .75 * ss((fbm(p * 260, 2, 28) + .30) / .55)); bk = HA.frame(); bk = bk if bk[0] > 0 else -bk
        h -= .000040 * (1 - np.abs(f(430, 23))) ** 3 * (1 - nail); h -= .000030 * (1 - np.abs(f(820, 24))) ** 3 * (1 - nail) * fine; h -= .000026 * ss((f(1250, 25) - .3) / .4) * (1 - nail) * fine; h += .00004 * f(260, 26) * (1 - nail)
        h -= .00030 * np.exp(-((sd + .0003) / .00035) ** 2); q = np.c_[p[:, 0] * 1500, p[:, 1] * 1500, p[:, 2] * 60]; h += .000014 * nail * noise3(q, 27)
    return h

def lip_lines(p):
    """dry lips crease upright, unevenly deep"""
    q = np.c_[p[:, 0] * 1250 + 1.6 * noise3(p * 240, 5), p[:, 1] * 50, p[:, 2] * 80]; return (1 - np.abs(noise3(q, 18))) ** 4 * ss((noise3(p * 330, 88) + .10) / .5) * ss((noise3(p * 760, 91) + .20) / .5)          # broken up, so they never run together into a pattern
# ---------------------------------------------------------------- colour
DIRT = np.array([.062, .048, .036]); GLAZE = np.array([.55, .505, .47])          # greasy grey-brown: with more red in it a smear looks like a graze
def org(P, freq, seed, octaves=5, warp=1.1):
    Q = P * freq; w = np.stack([fbm(Q * .7 + 9.1 * k, 3, seed + 3 * k) for k in range(3)], 1); return fbm(Q + warp * w, octaves, seed + 11, .56)
def colour(kind, p, h, ao, gap, rub, side=1):
    """linear base colour and roughness"""
    n = len(p); f = lambda k, s: noise3(p * k, s); c = np.tile([.318, .180, .113], (n, 1)); b3 = fbm(p * 62, 3, 31 + (side < 0)); b4 = fbm(p * 190, 2, 35); sm = ss((org(p * (1, 1, .8), 30, 41 + 70 * (side < 0)) + .06) / .42); sm2 = ss((org(p, 95, 47 + 70 * (side < 0)) - .02) / .36); ro = np.full(n, .62)
    if kind == "head":
        th = theta(p); z = p[:, 2]; nose = G_(p, (0, -.165, 1.538), (.017, .02, .0125)); wing = G_(p, (.017, -.146, 1.536), (.007, .014, .008)); cheek = G_(p, (.046, -.116, 1.548), (.021, .035, .014)); ear = ear_mask(p); lip, slit = lip_field(p); L = ss((lip + .0008) / .0018); br = beard(p, False); T = traces(); E = p - FC.EYE * np.where(p[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]); r = np.linalg.norm(E, axis=1); fr = E[:, 1] < 0
        red = np.clip(.50 * nose + .60 * wing + .46 * cheek * (1 + .8 * b3) + .55 * ear * (1 + .4 * b4) + .14 * G_(p, (0, -.145, 1.478), (.02, .02, .010)) + .20 * ss((1.462 - z) / .02), 0, 1); c = mix(c, (.405, .165, .112), red); c = mix(c, (.440, .295, .190), .45 * ss((z - 1.596) / .012) * (1 - red))
        c = c * (1 - ss(br * 1.3)[:, None] * np.array([.37, .335, .295])); c *= 1 + (.13 * b3 + .09 * b4 + .06 * f(430, 91) + .05 * f(950, 92))[:, None]; c += np.array([.032, -.010, -.013]) * fbm(p * 105, 2, 33)[:, None]; c += np.array([.022, -.004, -.006]) * f(330, 93)[:, None]; po = pores(p, oily(p)) * (1 - L); c = c * (1 - po[:, None] * np.array([.17, .23, .26]))
        bag = np.exp(-((E[:, 0] * np.sign(p[:, 0]) + .001) / .0145) ** 4) * np.exp(-((E[:, 2] + .0130) / .0062) ** 2) * fr; inner = np.exp(-((E[:, 0] * np.sign(p[:, 0]) + .0165) / .0050) ** 2 - ((E[:, 2] + .003) / .0085) ** 2) * fr; lidz = np.exp(-(E[:, 0] / .0165) ** 4) * np.exp(-((E[:, 2] - .0070) / .0052) ** 2) * fr; c = mix(c, (.165, .080, .072), .62 * bag + .55 * inner); c = mix(c, (.265, .130, .098), .42 * lidz)
        dl = np.full(n, 1.); m_ = np.nonzero((r < .021) & fr)[0]; dl[m_] = cKDTree(np.concatenate([resample(T[q_], 400) for q_ in ("lid_l", "lid_r", "low_l", "low_r")])).query(p[m_])[0] if len(m_) else 1.; rim = np.exp(-(dl / .00075) ** 2); car = np.exp(-((E[:, 0] * np.sign(p[:, 0]) + .0131) / .0029) ** 2 - ((E[:, 2] + .0028) / .0019) ** 2) * fr; c = mix(c, (.330, .125, .095), .26 * np.exp(-(dl / .0030) ** 2)); c = mix(c, (.330, .105, .080), .62 * rim); c = mix(c, (.360, .125, .105), .80 * car); c = mix(c, (.12, .060, .040), kit.drops(p + .0004 * np.c_[f(900, 74), f(900, 75), f(900, 76)], .011, .50, .0004, .0019, 3.0, .8, 51)[0] * .34)          # raw lid rims; a few freckles and sun spots
        cor = np.exp(-(((np.abs(p[:, 0]) - .0275) / .0042) ** 2 + ((z - 1.4985) / .0034) ** 2)) * (p[:, 1] < -.10); part = np.exp(-(slit / .0017) ** 2); lc = mix(np.tile([.186, .076, .061], (n, 1)), (.152, .049, .042), np.exp(-(slit / .0038) ** 2)); lc = mix(lc, (.060, .022, .020), .85 * part); lc = lc * (1 + .16 * b3 + .12 * f(520, 37) - .22 * lip_lines(p))[:, None]          # dull, bitten lips, darkest where they meet
        flake = ss((noise3(np.c_[p[:, 0] * 1500, p[:, 1] * 400, p[:, 2] * 520], 38) - .25) / .35) * ss((f(170, 39) + .05) / .35) * (1 - part); lc = mix(lc, (.262, .150, .118), .20 * flake); lc = mix(lc, DIRT * .8, .55 * cor); La = .88 * ss((lip + .0011 + .0008 * f(420, 40)) / .0032); c = c * (1 - np.exp(-((lip + .0014) / .0018) ** 2)[:, None] * np.array([.13, .18, .19])); c = c * (1 - La[:, None]) + lc * La[:, None]; c = mix(c, DIRT, .38 * cor * (1 - La))
        w = .34 + .30 * ss((z - 1.600) / .010) + .14 * G_(p, (0, -.150, 1.566), (.014, .04, .026)) + .30 * cheek * np.where(p[:, 0] > 0, 1., -.55) + .26 * ss((1.468 - z) / .018) + .22 * ear + .16 * ss((th - 95) / 15) + .20 * wing + .14 * G_(p, (.020, -.140, 1.480), (.02, .03, .02)); streak = sum(a * ss((1 - np.hypot(u_ / la, v_ / lb)) / .7) * (.45 + .55 * ss((noise3(np.c_[u_ * 40, v_ * 420, u_ * 0], 60 + i) + .35) / .7)) for i, (a, u_, v_, la, lb) in enumerate(_smears(p)))
        # weeks without a wash: a grey-brown film over everything, thicker in every fold and along the edge of the hat, thinner where sweat has run
        run, line_ = sweat(p); below = hat_edge(p) - z; band = np.exp(-(np.maximum(below - .001, 0) / .0052) ** 2) * (below > -.02) * (.70 + .45 * fbm(p * 90, 2, 111)); fold = ss(gap * 2.6 - .10) * (1 - L); crow = np.exp(-((E[:, 0] * np.sign(p[:, 0]) - .0225) / .0075) ** 2 - ((E[:, 2] + .001) / .0095) ** 2) * fr; naso = np.exp(-(((np.abs(p[:, 0]) - .0200) / .0035) ** 2 + ((z - 1.5330) / .0090) ** 2)) * (p[:, 1] < -.115)
        film = np.clip(.235 + .095 * fbm(p * 34, 3, 112) + .055 * fbm(p * 150, 2, 113) + .30 * band + .30 * fold + .13 * crow + .20 * naso + .10 * bag + .12 * inner + .10 * ear + .05 * line_, 0, .62) * (1 - .72 * run) * (1 - .75 * L) * (1 - .8 * rim); gl = G_(p, (0, -.150, 1.580), (.0085, .04, .0100)); film *= 1 - .55 * gl; c = c + (np.array([.108, .076, .053]) - c) * film[:, None];          # clean between the brows, or they look grown together
        ao = ao + (np.maximum(ao, .60) - ao) * .55 * ear; sweaty = run
        oil = np.clip(.75 * nose + .75 * G_(p, (0, -.13, 1.612), (.032, .05, .013)), 0, 1); ro = np.full(n, .775) - .145 * oil - .05 * L + .045 * b4 + .030 * f(620, 114) + .025 * f(1500, 115) - .05 * run; k_ = ss((rim - .45) / .4); k_ = np.maximum(k_, ss((car - .3) / .5)); ro = ro * (1 - k_) + .20 * k_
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
    c = c * (1 - .60 * k[:, None] * (1 - GLAZE)); c = c + (dc - c) * (k ** 1.15 * .84)[:, None]; ro = ro + (.10 if kind == "head" else .20) * k + .05 * f(700, 98) + (0 if kind == "head" else .06); c *= (.62 + .38 * np.clip(ao * 1.15, 0, 1))[:, None]; return np.clip(c, .004, .9), np.clip(ro, .2, .95)

# ---------------------------------------------------------------- inside of the mouth
def wet_relief(kind, p):
    f = lambda k, s: noise3(p * k, s)
    if kind == "tooth": return .000016 * noise3(np.c_[p[:, 0] * 1500, p[:, 1] * 1500, p[:, 2] * 210], 61) + .000010 * f(1900, 62) - .00002 * ss((noise3(np.c_[p[:, 0] * 900, p[:, 1] * 900, p[:, 2] * 60], 63) - .55) / .1)          # fine upright ribs, a few cracks
    if kind == "tongue": return .00007 * f(900, 64) + .00005 * f(1700, 65) - .00016 * (1 - np.abs(f(210, 66))) ** 6
    if kind == "gum": return .00003 * f(1100, 67) + .00005 * f(330, 68)
    return .00007 * f(260, 69) + .00003 * f(700, 70)
def wet(kind, p, ao, gap, rub):
    """colour and roughness of teeth, gums, tongue and the lining. No light in the game knows that it is dark in there, so the depth of the mouth is painted in"""
    n = len(p); f = lambda k, s: noise3(p * k, s); b = fbm(p * 110, 3, 71); lit = lambda least, full: least + (1 - least) * ss(ao / full)
    if kind == "tooth":
        c = np.tile([.560, .440, .300], (n, 1)); c = mix(c, (.440, .370, .270), .55 * ss((.22 - rub) / .18)); c = mix(c, (.430, .285, .150), .70 * ss((rub - .42) / .5) * (.6 + .5 * b)); c *= (1 + .10 * b + .06 * f(520, 72))[:, None]; pl = gap * (.45 + .55 * ss((f(420, 73) + .4) / .6)); c = mix(c, (.185, .112, .058), .55 * pl); st = ss((noise3(np.c_[p[:, 0] * 420, p[:, 1] * 420, p[:, 2] * 90], 74) - .25) / .4) * ss((fbm(p * 150, 2, 75) + .1) / .3); c = mix(c, (.240, .135, .062), .42 * st); r = .27 + .10 * pl + .08 * st + .04 * f(600, 76); k = lit(.16, .30)
    elif kind == "gum":
        c = np.tile([.400, .140, .120], (n, 1)); c = mix(c, (.300, .080, .070), .5 * ss((b + .1) / .4)); c = mix(c, (.460, .205, .175), .35 * ss((f(300, 77) - .1) / .4)); r = .26 + .05 * f(500, 78); k = lit(.34, .34)
    elif kind == "tongue":
        c = np.tile([.430, .155, .135], (n, 1)); mid = np.exp(-(p[:, 0] / .0095) ** 2) * ss((p[:, 1] + .134) / .02); c = mix(c, (.430, .265, .200), .45 * mid * (.6 + .5 * b)); c *= (1 + .16 * f(900, 79))[:, None]; r = .33 + .07 * f(700, 80); k = lit(.36, .32)
    else: c = np.tile([.360, .112, .096], (n, 1)); c = mix(c, (.240, .060, .054), .5 * ss((b + .1) / .4)); r = .30 + .05 * f(500, 78); k = lit(.13, .46)
    return np.clip(c * k[:, None], .0025, .9), np.clip(r, .18, .9)

def palm(p):
    """1 on the inside of the hand"""
    N = nails()
    if "pal" not in N: n = kit.vertex_normals(N["co"], N["t"]); bk = HA.frame(); bk = bk if bk[0] > 0 else -bk; N["pal"] = ss((.10 - n @ bk) / .5) * ss((.905 - N["co"][:, 2]) / .02)
    return on_hand(p, "pal")[0]

def hat_edge(p):
    """height of the hat's lower edge above each point, in the head's own unit-scale place"""
    import beanie as K; return (K.edge_z(np.arctan2(p[:, 0], -(p[:, 1] + .045))) - joints.LIFT) / joints.SCALE
def sweat(p):
    """sweat has run down from under the hat and washed a little of the dirt away: how clean, and the dirt pushed to the sides of each track"""
    a = np.degrees(np.arctan2(p[:, 0], -(p[:, 1] + .045))); z = p[:, 2]; o = np.zeros(len(p)); e = np.zeros(len(p)); m = (np.abs(a) < 80) & (z > 1.49)
    for i, (at, wd, end, k) in enumerate(((-60, .0008, 1.545, .55), (-48, .0006, 1.566, .42), (-25, .0006, 1.592, .48), (13, .0006, 1.597, .42), (45, .0007, 1.573, .45), (63, .0009, 1.534, .58))):          # thin, nearly straight and broken; wide winding ones look like veins
        q = p[m]; path = at + 2.4 * noise3(np.c_[q[:, 2] * 24, q[:, 2] * 0 + 3.1 * i, q[:, 2] * 0], 120) + .8 * noise3(np.c_[q[:, 2] * 110, q[:, 2] * 0 + 3.1 * i, q[:, 2] * 0], 121); dx = np.abs(a[m] - path) * np.pi / 180 * np.hypot(q[:, 0], q[:, 1] + .045); w = wd * (1 + .5 * noise3(np.c_[q[:, 2] * 210, q[:, 2] * 0 + 1.7 * i, q[:, 2] * 0], 122)); f = ss((q[:, 2] - end) / .030) * k * ss((noise3(np.c_[q[:, 2] * 105, q[:, 2] * 0 + 2.3 * i, q[:, 2] * 0], 123) + .42) / .55); o[m] = np.maximum(o[m], f * np.exp(-(dx / w) ** 2)); e[m] = np.maximum(e[m], f * np.exp(-((dx - 2.0 * w) / (.8 * w)) ** 2))
    return o, e

def _smears(p):
    """greasy finger wipes: strength, along, across, half length, half width"""
    x, y, z = p.T; o = []
    for a, cx, cy, cz, ang, la, lb in ((.50, .050, -.112, 1.547, 24, .030, .0120), (.55, -.022, -.135, 1.612, -14, .034, .0090), (.50, -.050, -.105, 1.532, 52, .026, .0085), (.40, .012, -.145, 1.472, 8, .018, .0070), (.40, .004, -.160, 1.556, 78, .016, .0050)):
        u = np.where(np.sign(cx) * x > -.02, (x - cx) * 1.15, 9) - 0; v = z - cz; c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang)); o.append((a * (y < -.05), u * c + v * s, -u * s + v * c, la, lb))
    return o

# ---------------------------------------------------------------- hairs
class Hairs:
    """grows strands along the skin and draws them into the atlas. x: rest positions, t: triangles, U: atlas uv per corner"""
    def __init__(self, x, t, U, R): self.x, self.t, self.U, self.R = x, t, U, R; self.B = kit.BVH(x, t); self.n = kit.vertex_normals(x, t); self.tr = {k: np.ones((R, R), np.float32) for k in ("dark", "mid", "grey")}; self.fine = 1.0
    def roots(self, dens, fn, seed):
        """random follicles, dens per square metre where fn is 1"""
        r = np.random.default_rng(seed); a = self.x[self.t]; ar = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2; w = fn(a.mean(1)); m = ar * w; k = int(dens * m.sum()); i = r.choice(len(a), k, p=m / m.sum()); u = np.sqrt(r.random(k)); v = r.random(k); b = np.c_[1 - u, u * (1 - v), u * v]; return np.einsum("nk,nkj->nj", b, a[i]), r
    def grow(self, p, flow, length, r, steps=5, wild=.25, bend=.0, pick=(.72, .20, .08), width=1):
        k = len(p); w = r.normal(size=(k, 3)) * wild; L = (length(p) if callable(length) else length) * r.uniform(.55, 1.15, k); st = (L / steps)[:, None]; i, b, _ = self.B.closest(p); uv = [np.einsum("nk,nkj->nj", b, self.U[i])]; cut = []; once = np.zeros(k, bool); stop = np.zeros(k, bool); cur = p.copy()
        for s in range(steps):
            n = unit(np.einsum("nk,nkj->nj", b, self.n[self.t[i]])); d = flow(cur) + w; d = unit(d - (d * n).sum(1, keepdims=True) * n); q = cur + d * st; i, b, _ = self.B.closest(q); cur = np.einsum("nk,nkj->nj", b, self.x[self.t[i]]); u = np.einsum("nk,nkj->nj", b, self.U[i]); jump = np.linalg.norm(u - uv[-1], axis=1) * self.R; far = ~(jump < 6 * np.median(jump) + 2); stop |= far & once; new = far & ~once; once |= far; uv.append(np.where(stop[:, None], uv[-1], u)); cut.append(new)
        P = np.stack(uv, 1); J = np.stack(cut, 1); g = r.choice(3, k, p=pick); at = np.where(J.any(1), J.argmax(1), -1); A = P.copy(); B2 = P.copy()          # where the unwrap jumps to another island, the hair is drawn up to the seam and past it on both sides
        for s in range(steps):
            m = at == s
            if m.any(): v = P[m, s] - P[m, max(s - 1, 0)]; w = P[m, min(s + 2, steps)] - P[m, s + 1]; A[m, s + 1:] = (P[m, s] + v)[:, None]; B2[m, :s + 1] = (P[m, s + 1] - w)[:, None]
        px = lambda Q: np.round(np.stack([Q[..., 0] * self.R - .5, (1 - Q[..., 1]) * self.R - .5], -1) * 16).astype(np.int32); XA, XB = px(A), px(B2); XY = np.concatenate([XA, XB[at >= 0]]); g2 = np.r_[g, g[at >= 0]]; y0, y1 = max(0, int(XY[..., 1].min() / 16) - 3), int(XY[..., 1].max() / 16) + 4
        for j, nm in enumerate(("dark", "mid", "grey")):
            m = np.nonzero(g2 == j)[0]
            for q in range(8):          # drawn in eight layers, so crossing hairs darken each other
                im = np.zeros((self.R, self.R), np.uint8); cv2.polylines(im, list(XY[m[q::8]]), False, 255, width, cv2.LINE_AA, 4); self.tr[nm][y0:y1] *= 1 - im[y0:y1].astype(np.float32) * (self.fine / 255)
        return k

def flow_beard(p):
    s = np.sign(p[:, 0]); th = theta(p); nk = ss((1.448 - p[:, 2]) / .012); d = np.stack([s * .22 * ss(th / 25), .25 * ss((th - 30) / 40), -1 + 0 * s], -1); up = np.stack([s * .75, .3 + 0 * s, .15 + 0 * s], -1); m = ss((p[:, 2] - 1.508) / .004) * (th < 26); d = d * (1 - m[:, None]) + np.stack([s * (.35 + 14 * np.abs(p[:, 0])), 0 * s, -1 + 0 * s], -1) * m[:, None]; return d * (1 - nk[:, None]) + up * nk[:, None]
def flow_scalp(p): s = np.sign(p[:, 0]); th = theta(p); k = ss((th - 105) / 40); return np.stack([k * (.34 + .30 * noise3(p * 60, 47)), .30 + .15 * ss((th - 70) / 30), -1 + 0 * s], -1)          # at the nape all of it leans to one side: no parting
def flow_brow(B, sgn):
    T = cKDTree(B); t = unit(np.gradient(B, axis=0)); u = np.linspace(0, 1, len(B))
    def f(p): d, i = T.query(p); a = u[i]; up = np.array([0, -.15, 1.0]); above = (p[:, 2] - B[i][:, 2]) / .004; return t[i] * (.25 + 1.0 * ss(a / .35))[:, None] + up * (1.05 * (1 - ss(a / .45)) - .55 * ss((a - .55) / .3) - .28 * np.clip(above, -1, 1))[:, None]
    return f
def brow_density(B):
    T = cKDTree(B); u = np.linspace(0, 1, len(B)); hw = np.interp(u, [0, .10, .35, .6, .82, 1], [.0030, .0042, .0044, .0036, .0022, .0009])
    return lambda p: (lambda d, i: np.maximum(ss((1.18 + .34 * noise3(p * 170, 89) - d / hw[i]) / .62), .030 * (d < 2.3 * hw[i])) * (p[:, 1] < -.08) * np.interp(u[i], [0, .06, .2, .9, 1], [.35, .75, 1, .9, .4]))(*T.query(p, workers=4))

def head_hair(x, t, U, R, mm):
    """all the hair on the head; returns how much of the skin each kind of hair hides. A hair is thinner than a texel, so one alone only tints it"""
    H = Hairs(x, t, U, R); w = lambda d: float(np.clip(d / mm, .05, .95)); c = {}; T = traces(); H.fine = w(.00012); p, r = H.roots(112e4, beard, 1); c["stubble"] = H.grow(p, flow_beard, lambda q: .0032 - .0017 * ss((1.462 - q[:, 2]) / .022), r, 3, .46, pick=(.70, .20, .10)); H.fine = w(.00009); p, r = H.roots(150e4, beard, 11); c["dots"] = H.grow(p, flow_beard, .0011, r, 2, .60, pick=(.80, .16, .04)); H.fine = w(.00010); p, r = H.roots(170e4, lambda q: scalp(q) ** 1.5, 2); c["cropped"] = H.grow(p, flow_scalp, .0085, r, 5, .24, pick=(.74, .20, .06)); H.fine = w(.00011)
    for i, nm in enumerate(("brow_l", "brow_r")): B = T[nm]; p, r = H.roots(330e4, brow_density(B), 3 + i); c[nm] = H.grow(p, flow_brow(B, 1), .0074, r, 5, .34, pick=(.80, .16, .04))
    # lashes: rooted on the edge of the lid, lying on it
    for nm, up, L, k in (("lid_l", 1, .0026, 300), ("lid_r", 1, .0026, 300), ("low_l", -1, .0017, 110), ("low_r", -1, .0017, 110)): r = np.random.default_rng(9); q = resample(T[nm], 400)[r.integers(12, 388, k)] + r.normal(size=(k, 3)) * .00012 + (0, 0, .0002 * up); H.grow(q, lambda a: np.tile([0, -.2, 1.0 * up], (len(a), 1)), L, r, 2, .30, pick=(1, 0, 0))
    print("  hairs:", c); return {k: 1 - v for k, v in H.tr.items()}
HAIR = dict(dark=(.020, .0135, .0095), mid=(.046, .029, .018), grey=(.165, .145, .125))
