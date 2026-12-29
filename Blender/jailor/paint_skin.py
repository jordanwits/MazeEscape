"""His skin and eyes. Skin colour is made the way skin makes it: a pale ground through which blood, veins, old bruises and pigment take away
light (absorb), then what lies on top of it: scars, dirt, rust, the tracks that sweat and tears have washed. Places on the face are given in head space
as seen from the front (x to his left, z up, same numbers as in head.py), places on the limbs as (along, round) like in detail.py."""
from paint import *
import body, design
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
import joints
J_ = joints.L; bell = lambda x, w=1.: np.exp(-(np.asarray(x) / w) ** 2)
lum = lambda c: c @ np.array([.2126, .7152, .0722])
# what takes the light away, per channel, at strength 1
BLOOD = np.array([.30, .82, .62]); VENOUS = np.array([.62, .78, .42]); BLUE = np.array([.60, .34, .16]); BILE = np.array([.10, .14, .80]); BRUISE = np.array([.95, 1.18, .72]); PIGMENT = np.array([.42, .74, 1.05])
PALE = np.array([.470, .398, .318])
GRIME = np.array([.066, .050, .037]); SOOT = np.array([.044, .036, .030]); MUD = np.array([.150, .118, .083]); RUST = np.array([.175, .074, .030])
def absorb(c, k, a): return c * np.exp(-np.maximum(k, 0)[:, None] * a)
def tame(c, lim, soft=.10):
    """keeps the brightness but lets red stand at most lim times above green (reached softly): nothing on him may look like fresh blood"""
    t = c[:, 0] / np.maximum(c[:, 1], 1e-5); lo = lim - soft * 1.5; u = np.where(t > lo, lo + (lim - lo) * (1 - np.exp(-(t - lo) / np.maximum(lim - lo, 1e-6))), t); L = lum(c); g = (L - .0722 * c[:, 2]) / (.2126 * u + .7152); o = c.copy(); o[:, 1] = np.where(t > lo, g, c[:, 1]); o[:, 0] = np.where(t > lo, u * g, c[:, 0]); return o
def cells(P, size, seed):
    """dried mud: distance to the nearest crack between irregular plates (share of the plate size) and a random number per plate"""
    g = np.floor(P / size).astype(int); lo = g.min(0) - 1; r = np.random.default_rng(seed); u = np.unique(np.concatenate([g + d for d in np.array(np.meshgrid((-1, 0, 1), (-1, 0, 1), (-1, 0, 1))).reshape(3, -1).T]), axis=0); C = (u + r.random(u.shape)) * size; d, j = cKDTree(C).query(P, 2, workers=3); return (d[:, 1] - d[:, 0]) / size, r.random(len(u))[j[:, 0]]

# ------------------------------------------------------------------ where am I
class Place:
    """the texels of one group with everything the painter asks about them"""
    def __init__(s, X, mm, pre):
        s.X, s.P, s.n = X, X["P"], len(X["P"]); s.mm = np.full(s.n, mm); s.edge = np.full(s.n, 99.); s.res = 1024; s.rim = 5.; s.B = None; s.quiet = np.full(s.n, 99.)
        for res in (1024, 2048, 4096, 512):          # find the picture the rows came from: gives the true texel size and the distance to the island's rim
            d = bake.C + "bk_body_%d/" % res
            if not os.path.exists(d + "part.npy"): continue
            part = np.load(d + "part.npy", mmap_mode="r"); names = json.load(open(d + "names.json")); m = np.isin(part, [i + 1 for i, q in enumerate(names) if q.startswith(pre)])
            if m.sum() != s.n: continue
            B = Buffers("body", res); s.res = res; s.rim = max(3, res // 512) + 1.5; s.mm = np.clip(bake.texel(B, np.asarray(part) > 0)[m], 2e-4, 6e-3); s.edge = distance_transform_edt(m)[m]; s.B, s.m = B, m
            Px, Py = dpix(np.asarray(B.P, float), m); a = np.abs((np.cross(Px, Py) * unit(np.asarray(B.Nw, float))).sum(-1)); flat = distance_transform_edt(m & (a > .04 * float(np.median(a[m]))))[m]          # beside the rims many texels are the same place: a relief there would tip the normal over
            s.quiet = np.minimum(s.edge - s.rim, flat - 2.5); break
        b = body.bind(); i = body.IX["Head"]; s.H = (s.P - b.t[i]) @ np.linalg.inv(b.A[i]).T
    def mend(s, k, sig):
        """the curvature is false right beside an island's rim: take it from the skin next to it instead"""
        bad = s.edge < 4.5 * s.res / 2048 + 2 + 2.3 * sig / np.median(s.mm); good = np.nonzero(~bad)[0][::3]
        if not bad.any() or not len(good): return k
        d, j = cKDTree(s.P[good]).query(s.P[bad], 4, workers=3); w = 1 / (d + 5e-4); k = k.copy(); k[bad] = (k[good][j] * w).sum(1) / w.sum(1); return k
    def lumps(s, sig):
        """height of the sculpt above its own form smoothed over sig (m)"""
        if s.B is None: return np.zeros(s.n)
        w = s.m.astype(np.float32); q = sig / float(np.median(s.mm)); g = lambda a: gaussian_filter(np.asarray(a, np.float32) * w, q, truncate=3)[s.m]; W = np.maximum(g(np.ones_like(w)), 1e-3); D = np.stack([g(s.B.P[..., k]) / W for k in range(3)], 1); N = unit(np.stack([g(s.B.Nw[..., k]) for k in range(3)], 1).astype(float)); return ((s.P - D) * N).sum(1)
    def cover(s, names=("robe", "shred", "hood"), reach=.30, blur=.030):
        """share of the outside world that this cloth hides from the skin, 0..1, smoothed over a few centimetres; read from the finished cloth, so it follows every new cut"""
        import pickle, kit, rigbones as RB
        try: G = [p for p in pickle.load(open(RB.C_ + "game.pkl", "rb"))["parts"] if p["name"].startswith(names)]
        except Exception as e: print("    skin: no game mesh (%s), nothing painted dark under the robe" % e); G = []
        if not G: return np.zeros(s.n)
        o = np.cumsum([0] + [len(p["x"]) for p in G]); B = kit.BVH(np.concatenate([p["x"] for p in G]).astype(float), np.concatenate([p["t"] + a for p, a in zip(G, o)]).astype(np.int32))
        i = np.arange(0, s.n, max(1, s.n // 60000)); N, P = s.X["N"][i], s.P[i]; t = np.cross(N, (.03, .05, 1.)); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6); b = np.cross(t, N); c = np.zeros(len(i))
        for u, v in ((0, 0), (.8, 0), (-.8, 0), (0, .8), (0, -.8)): d = N + u * t + v * b; c += (B.rays(P + N * .002, d / np.linalg.norm(d, axis=1, keepdims=True), 0, reach)[0] >= 0) / 5
        T = cKDTree(P); d, j = T.query(P, 48, workers=3); w = np.exp(-(d / blur) ** 2); c = (c[j] * w).sum(1) / w.sum(1); d, j = T.query(s.P, 4, workers=3); w = 1 / (d + 1e-3); return (c[j] * w).sum(1) / w.sum(1)
    def near(s, names, reach=.10):
        """distance (m) to the nearest of these finished pieces, 9 where none is within reach"""
        import pickle, kit, rigbones as RB
        o_ = np.full(s.n, 9.)
        try: G = [p for p in pickle.load(open(RB.C_ + "game.pkl", "rb"))["parts"] if p["name"].startswith(names)]
        except Exception: G = []
        if not G: return o_
        o = np.cumsum([0] + [len(p["x"]) for p in G]); x = np.concatenate([p["x"] for p in G]).astype(float); t = np.concatenate([p["t"] + a for p, a in zip(G, o)]).astype(np.int32); i = np.nonzero(((s.P > x.min(0) - reach) & (s.P < x.max(0) + reach)).all(1))[0]
        if not len(i): return o_
        k = i[:: max(1, len(i) // 60000)]; q, b, _ = kit.BVH(x, t).closest(s.P[k]); d = np.linalg.norm(np.einsum("nk,nkj->nj", b, x[t[q]]) - s.P[k], axis=1); e, j = cKDTree(s.P[k]).query(s.P[i], 3, workers=3); w = 1 / (e + 5e-4); d = (d[j] * w).sum(1) / w.sum(1); o_[i] = np.where(d < reach, d, 9.); return o_
    def cracks(s, sel):
        """height (m) of the lines that the bake added to the normals below the size of the sculpt's mesh, at some of the texels"""
        if not len(sel): return np.zeros(0)
        try: import assemble, detail, kit; co, t, W = assemble.flesh(); t = body.load(3)[1]; T, b, _ = kit.BVH(body.bind().skin(co, W.astype(float)), t).closest(s.P[sel]); return detail.fine(T, b)[0] * 1.77
        except Exception as e: print("    skin: fine lines not found (%s)" % e); return np.zeros(len(sel))
    def eyes(s):
        """middle of both eyeballs in head space, his left first, fitted to the balls themselves"""
        o = np.array([(.0326, -.1196, 1.5735), (-.0326, -.1196, 1.5735)])
        if s.B is None: return o
        part = np.asarray(s.B.part); names = json.load(open(s.B.d + "names.json")); b = body.bind(); i = body.IX["Head"]
        for k in (0, 1):
            if "eye%d" % k not in names: continue
            H = (np.asarray(s.B.P)[part == names.index("eye%d" % k) + 1].astype(float) - b.t[i]) @ np.linalg.inv(b.A[i]).T; q = H
            if len(H) < 200: continue
            for _ in range(4): a = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q ** 2).sum(1), rcond=None)[0]; e = np.abs(np.linalg.norm(H - a[:3], axis=1) - np.sqrt(max(a[3] + a[:3] @ a[:3], 0))); q = H[e <= np.percentile(e, 80)]          # the bulge of the cornea drops out
            if np.linalg.norm(a[:3] - o[k]) < .012: o[k] = a[:3]
        return o
    def fine(s, lam):
        """1 where the texels can hold a detail of this wave length (m), fading to 0"""
        return ss(lam / s.mm / 1.6 - .9)

class Limb:
    def __init__(s, pts, front, side): import detail; s.L = detail.Limb(pts, front, side)
    def __call__(s, x): return s.L.coords(x)

def curve(q, pts, w, taper=(.1, .2), step=.0004):
    """distance to a smooth line through pts (same coordinates as q, m), as a share of its half width w; 9 = far away; and how far along (0..1)"""
    from scipy.interpolate import CubicSpline
    p = np.asarray(pts, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; u = np.linspace(0, 1, max(int(l[-1] / step), 8)); c = CubicSpline(l / l[-1], p)(u) if len(p) > 2 else p[0] + (p[-1] - p[0]) * u[:, None]
    r = np.full(len(q), 9.); t = np.zeros(len(q)); w_ = w * 5; i = np.nonzero(((q > c.min(0) - w_) & (q < c.max(0) + w_)).all(1))[0]
    if len(i): d, j = cKDTree(c).query(q[i]); e = np.maximum(ss(u[j] / max(taper[0], 1e-6)) * ss((1 - u[j]) / max(taper[1], 1e-6)), .03) if taper else 1; r[i] = np.minimum(d / (w * np.sqrt(e)), 9); t[i] = u[j]
    return r, t

def runs(u, v, starts, seed, wob=.0022, freq=60):
    """liquid that ran down (falling v) from the starts (u0, v0, length, half width): inside 0..1, the dirty line it leaves at its sides, 0..1"""
    a = np.zeros(len(u)); e = np.zeros(len(u))
    for k, (u0, v0, L, w) in enumerate(starts):
        i = np.nonzero((np.abs(u - u0) < .016 + 4 * w) & (v < v0 + 3 * w) & (v > v0 - L - 4 * w))[0]
        if not len(i): continue
        t = (v0 - v[i]) / L; z = np.zeros(len(i)); c = u0 + wob * (noise3(np.c_[v[i] * freq, z, z], seed + 7 * k) + .5 * noise3(np.c_[v[i] * freq * 2.7, z, z + 5], seed + 7 * k)) - wob * noise3(np.array([[v0 * freq, 0, 0]]), seed + 7 * k)
        W = w * (.75 + .35 * noise3(np.c_[v[i] * freq * 1.7, z + 3, z], seed + 7 * k + 1) + .25 * bell(t - .96, .08)); d = np.abs(u[i] - c); over = np.maximum(-t, 0) * L + np.maximum(t - 1, 0) * L; d = np.hypot(d, over); f = 1 - .45 * ss((t - .3) / .7)
        br = np.clip(.62 + 1.1 * noise3(np.c_[v[i] * freq * 3.1, u[i] * 700, z + k], seed + 7 * k + 2) + .5 * noise3(np.c_[v[i] * freq * .8, z, z + 2 * k], seed + 7 * k + 3), 0, 1); a[i] = np.maximum(a[i], ss((W - d) / (1.1 * w) + .5) * f * br); e[i] = np.maximum(e[i], bell(d - 1.35 * W, .55 * w) * (.25 + .75 * ss(t)) * br)
    return a, e * (1 - a)

def bruise(P, c, r, seed, age=.5):
    """strength of violet and of green-yellow round c (m); old ones have a wide yellow rim and a broken middle"""
    v = np.zeros(len(P)); y = np.zeros(len(P)); i = np.nonzero((np.abs(P - c) < r * 1.9).all(1))[0]
    if len(i): Q = P[i]; d = np.linalg.norm(Q - c, axis=1) / r + .42 * fbm(Q / r * 1.3, 3, seed) + .16 * fbm(Q / r * 5, 3, seed + 5); v[i] = (1 - ss((d - .35) / .55)) * np.clip(.80 - .35 * age + (.5 + .5 * age) * fbm(Q / r * 2.6, 3, seed + 9), .1, 1.2); y[i] = ss((d - .25) / .45) * (1 - ss((d - .75) / .60)) * (.35 + .65 * age) * np.clip(.65 + 1.5 * fbm(Q / r * 1.7, 3, seed + 13), .1, 1.2)
    return v, y

def blow(a, b, ra, rb, seed, age=.5):
    """one large bruise in the flat coordinates a (round the limb) and b (along it, + = up), m from its middle, made of several knocks that ran together:
    core, dusky ring and yellow-green rim, each 0..1, and a slow noise for the core's colour"""
    n = len(a); o = np.zeros((4, n)); i = np.nonzero((np.abs(a) < ra * 1.9) & (np.abs(b) < rb * 1.9))[0]
    if len(i):
        r = np.random.default_rng(seed); q = np.c_[a[i], b[i], 0 * i + seed * .013] @ TURN[3]; w = np.stack([fbm(q * 17 + 5 * k, 3, seed + k) + .45 * fbm(q * 55 + 5 * k, 3, seed + 3 + k) for k in range(2)], 1) * .022; x, y = a[i] + w[:, 0], b[i] + w[:, 1]; g = np.ones(len(i))
        for k in range(7): t = r.uniform(0, 6.3); d = r.uniform(.12, .50) * (k > 0); z = r.uniform(.36, .56); g *= 1 - r.uniform(.72, .95) * np.exp(-(((x - d * np.cos(t) * ra) / (z * ra)) ** 2 + ((y - d * np.sin(t) * rb) / (z * rb * r.uniform(.8, 1.2))) ** 2))
        m = fbm(q * 34 + 7, 4, seed + 8); sp = fbm(q * 240, 3, seed + 9); f = 1 - g + .10 * m + .055 * sp; f_ = f + .05 * m + .06 * sp; o[0, i] = ss((f_ - .38) / .43) * np.clip(1.02 + .85 * m + .40 * sp - .35 * age * ss((fbm(q * 14 + 3, 2, seed + 10)) / .3), .28, 1); o[1, i] = ss((f_ - .28) / .28) * (1 - .55 * ss((f - .66) / .2)) * np.clip(.85 + .9 * m, .25, 1); o[2, i] = ss((f - .10) / .16) * (1 - ss((f - .40) / .20)) * np.clip(.78 + 1.2 * fbm(q * 13 + 9, 3, seed + 11), .25, 1); o[3, i] = .7 * m + fbm(q * 9, 2, seed + 12)
    return o

def veins(Q, seed, w=.10, warp=.35):
    """a branching net of lines in stretched coordinates Q"""
    q = Q + warp * np.stack([noise3(Q * 1.7 + 9 * k, seed + k) for k in range(3)], 1); a = np.abs(noise3(q, seed + 5)); b = np.abs(noise3(q * 1.9 + 4.4, seed + 6)); return np.maximum(bell(a, w), .6 * bell(b, w * 1.2) * ss((.5 - a) / .3))

# ------------------------------------------------------------------ the skin
def skin(X, mm):
    S = Place(X, mm, ("flesh",)); P, R_, H, N = X["P"], X["rest"], S.H, X["N"]; n = S.n; Z = np.zeros; M = lambda k: np.clip(X["m_" + k], 0, 1); ax = np.abs(R_[:, 0]); left = P[:, 0] > 0; z = P[:, 2]
    k1, k2 = S.mend(X["k1"], .0025), S.mend(X["k2"], .012); K = dict(k1=k1, k2=k2); cro = crook(K); wea = wear(K); ao = X["ao"]
    head = (R_[:, 2] > 1.40) & (ax < .16); ed = ax - np.interp(R_[:, 2], (.60, .90, 1.10, 1.25, 1.33, 1.40), (.30, .28, .215, .185, .172, .172)); arm = (ed > 0) & ~head; leg = (R_[:, 2] < .92) & ~arm
    aw = ss(ed / .05 + .5) * ~head; lw = ss((.97 - R_[:, 2]) / .10) * ~head * (1 - aw); bw = np.clip(1 - aw - lw, 0, 1) * ~head          # the same with soft borders: arm, leg, trunk
    Rm = R_ * np.where(R_[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]); at = Z(n) - 9; ap = Z(n); lt = Z(n) - 9; lp = Z(n)
    at[arm], ap[arm], _ = Limb([J_["Arm"], J_["ForeArm"], J_["Hand"], J_["HandEnd"]], (0, -1, 0), (1, 0, 0))(Rm[arm]); lt[leg], lp[leg], _ = Limb([J_["UpLeg"], J_["Leg"], J_["Foot"]], (0, -1, 0), (1, 0, 0))(Rm[leg])
    side = np.where(left | ~(arm | leg), 0., 7.3); G = P + np.c_[side, side, side]                                             # the two sides never show the same patch
    hand = arm * ss((at - 1.93) / .12); foot = leg * ss((.30 - z) / .05)
    big = fbm(G * 3.2, 3, 40); mid = fbm(G * 11, 4, 41); sml = fbm(G * 42, 4, 42); grain = fbm(G * 330, 3, 43) * S.fine(.003); blot = org(G, 7, 44, 5, .9)
    blood = .05 + .17 * ss((mid + .25) / .5) + .16 * ss((blot - .05) / .25) + .07 * sml; ven = .02 + .16 * ss((big + .2) / .5); pig = .02 + .12 * ss((-big + .1) / .5) + .05 * sml; blue = Z(n); bil = .02 + .17 * ss((org(G, 4, 45, 4) + .1) / .4); bru = Z(n); D = Z(n); mud = Z(n); rust = Z(n); wash = Z(n); rough = .64 + .05 * mid; h = Z(n); shade = .55 - .20 * lw * ss((R_[:, 2] - .47) / .06)
    # ---- the net of cold blood under thin skin
    q = G * 26 + 1.1 * np.stack([noise3(G * 31 + 9 * k, 50 + k) for k in range(3)], 1); net = bell(np.abs(noise3(q, 53)), .20) * ss((fbm(G * 6, 2, 54) + .25) / .5); limb = np.maximum(leg * ss((lt - .02) / .2), arm * ss((at - .25) / .2)); ven += .34 * net * limb * (1 - .10 * leg)
    # ---- veins: the raised ones, and more of them that only shine through
    s = np.c_[lt * 5.5, np.cos(np.radians(lp)) * 2.2, np.sin(np.radians(lp)) * 2.2] * leg[:, None] + np.c_[at * 4.6, np.cos(np.radians(ap)) * 1.9, np.sin(np.radians(ap)) * 1.9] * arm[:, None] + G * 14 * (~leg & ~arm)[:, None] + side[:, None]
    blue += .75 * M("vein") + .40 * veins(s, 60, .055) * ss((fbm(G * 7, 2, 66) + .20) / .45) * (1 - .6 * hand)
    # ---- joints and ends: blood stands in them
    def spot(c, r): return bell(np.linalg.norm(Rm - np.asarray(c, float), axis=1), r)
    elbow = arm * bell(at - 1.0, .11) * ss((-np.cos(np.radians(ap)) + .25) / .7); fing = [k for f in ("Index", "Middle", "Ring", "Pinky", "Thumb") for k in J_[f][:3]]; knuck = Z(n)
    i = np.nonzero(hand > .01)[0]; knuck[i] = np.max([bell(np.linalg.norm(Rm[i] - np.array(k), axis=1), .0125) for k in fing], 0)
    Kc = [P[np.nonzero(leg & (left == l))[0][np.argmin(np.where((np.abs((lp[leg & (left == l)] - 352 + 180) % 360 - 180) < 12), np.abs(lt[leg & (left == l)] - .985), 9))]] for l in (True, False)]
    v = P - np.array(Kc)[np.where(left, 0, 1)]; ku = v[:, 0] * np.where(left, 1, -1); kz = v[:, 2] + .004; q = np.c_[ku * 23, kz * 5, np.where(left, 0, 5.3)] + .5 * np.stack([noise3(G * 30 + 9 * k, 168 + k) for k in range(3)], 1); ton = ss((fbm(q @ TURN[5], 3, 171) + .16) / .46); up_ = np.where(kz > 0, .055 + .080 * ton, .052 + .088 * ton)
    kd = np.sqrt((ku / .058) ** 2 + (v[:, 1] / .075) ** 2 + (kz / .058) ** 2) * .058; ke = np.sqrt((ku / np.maximum(.052 + .030 * fbm(G * 11, 2, 170), .030)) ** 2 + (v[:, 1] / .080) ** 2 + (kz / up_) ** 2) + .34 * fbm(G * 34, 4, 70) + .30 * fbm(G * 16, 2, 213) + .16 * fbm(G * 120, 3, 169); knee = leg * (1 - ss((ke - .80) / .34)) * (1 - .30 * ss((np.abs(kz) - .060) / .06))          # dirt runs out up the thigh and down the shin in tongues
    pad = leg * (1 - ss((kd - .050) / .055)); tg = leg * (1 - knee) * ss((.064 - np.abs(ku) + .020 * fbm(G * 15, 3, 190)) / .024) * ss((ton - .22) / .40) * (1 - ss((np.abs(kz) - .070 - .035 * fbm(G * 11, 2, 191)) / .060)) * (N[:, 1] < .2) * np.clip(.80 + .9 * fbm(G * 60, 3, 192), .2, 1)
    halo = leg * np.where(left, .62, 1.) * bell(np.maximum(kd - .082, 0) + .4 * np.maximum(.050 - kd, 0) + .022 * fbm(G * 13, 3, 172), .042)
    toes = foot * ss((-R_[:, 1] - .062) / .035)
    blood += .50 * elbow + .50 * knuck * hand + .45 * toes; ven += .40 * elbow + .35 * knuck * hand + .20 * toes + .22 * hand + .10 * foot
    # ---- bruises: where he runs into things, and under every iron
    def on(limb, t, ph, l):
        a, b = (at, ap) if limb == "arm" else (lt, lp); m = np.nonzero((arm if limb == "arm" else leg) & (left == l))[0]; return P[m[np.argmin((a[m] - t) ** 2 + (((b[m] - ph + 180) % 360 - 180) / 90) ** 2)]]
    for k, (limb, t, ph, l, r, age) in enumerate((("arm", 1.28, 70, True, .050, .4), ("arm", 1.22, 200, False, .055, .7), ("arm", .70, 180, True, .060, .5), ("leg", .70, 200, False, .070, .6))):          # small old ones
        v, y = bruise(P, on(limb, t, ph, l), r, 80 + 3 * k, age); bru = np.maximum(bru, .85 * v); bil += .52 * y; pig += .16 * y; ven += .15 * y
    CORE = Z(n); RING = Z(n); RIM = Z(n); HUE = Z(n)          # and six large ones that can be read from across a room
    for k, (limb, t, ph, l, ra, rb, age) in enumerate((("leg", .52, 42, True, .100, .125, .35), ("leg", .68, 356, False, .082, .100, .20), ("arm", .84, 74, True, .078, .105, .25), ("arm", .78, 58, False, .074, .098, .45), ("leg", 1.10, 14, True, .055, .055, .6), ("belly", 0, 0, False, .095, .070, .4))):
        if limb == "belly": c_ = P[np.argmin(np.linalg.norm(R_ - (-.082, -.13, 1.055), axis=1))]; a_ = np.hypot(P[:, 0] - c_[0], P[:, 1] - c_[1]) * np.sign(P[:, 0] - c_[0]); b_ = P[:, 2] - c_[2]; w = (~arm & ~leg & ~head & (N[:, 1] < .3)).astype(float)
        else: tt, pp, sel = (at, ap, arm) if limb == "arm" else (lt, lp, leg); w = (sel & (left == l)).astype(float); a_ = np.radians((pp - ph + 180) % 360 - 180) * (.086 if limb == "arm" else np.interp(tt, (0, .9, 1.1), (.150, .105, .085))) * (1 if l else -1); b_ = -(tt - t) * (.46 if limb == "arm" else .73)
        o_ = blow(np.where(w > 0, a_, 9.), b_, ra, rb, 600 + 11 * k, age); CORE = np.maximum(CORE, o_[0]); RING = np.maximum(RING, o_[1]); RIM = np.maximum(RIM, o_[2]); HUE = np.where(o_[0] + o_[1] > 0, o_[3], HUE)
    iron_ = lambda t, a, b, soft: ss((t - a) / soft + .5) * ss((b - t) / soft + .5); wob = .020 * fbm(G * 24, 3, 71)
    wr = arm * iron_(at + wob, 1.80, 2.06, .07); wr2 = arm * iron_(at + wob, 1.84, 2.02, .03); an = leg * iron_(lt + wob, 1.78, 2.02, .08); an2 = leg * iron_(lt + wob, 1.80, 1.985, .03); st = arm * iron_(at + wob, 1.44, 1.84, .05); rub = np.maximum(wr2, an2)
    bru = np.maximum(bru, np.maximum(wr, an) * (.45 + .45 * ss((fbm(G * 20, 3, 72) + .2) / .5))); bil += .32 * arm * (bell(at + 1.5 * wob - 2.075, .05) + bell(at + 1.5 * wob - 1.42, .05)) + .5 * leg * bell(lt + wob - 2.05, .05); ven += .35 * st
    neck = head * ss((1.452 - R_[:, 2]) / .02); bru = np.maximum(bru, .45 * neck * ss((fbm(G * 15, 3, 73) + .3) / .5)); bil += .4 * neck
    # ---- pigment: spots of age on hands, forearms, scalp
    spots = Z(n); q = G + .003 * np.stack([noise3(G * 160 + 5 * k, 74 + k) for k in range(3)], 1)
    import kit; a, r_ = kit.drops(q, .030, .75, .0012, .0070, 2.6, .35, 77); spots = a * np.clip(hand * .9 + arm * ss((at - 1.0) / .5) * .7 + head * 1. * ss((H[:, 2] - 1.585) / .02) + .22, 0, 1) * (1 - foot); pig += .75 * spots * (.6 + .8 * r_ / np.maximum(r_.max(), 1e-6))
    # ---- dirt, by its causes
    fold = np.maximum(M("fold"), M("crack")); D += .62 * cro * (1 - knee) + .55 * fold
    calm = (1 - .55 * lw) * (1 - .75 * np.clip(CORE + .8 * RING + .7 * RIM, 0, 1)); D += (.55 * ss((org(G, 5.5, 90, 5, 1.2) - .03) / .14) + .26 * ss((org(G, 17, 91, 4) - .05) / .12)) * calm + .03             # never washed: a film with shape
    D += arm * (.55 * elbow + .28 * ss((at - 1.38) / .12) * (at < 1.95) + .30 * bell(at - 1.42, .030) + st * (.42 + .40 * ss((fbm(G * 55, 3, 118) + .2) / .4)))                                               # below straps
    D += hand * (.10 + .40 * ss((at - 2.0) / .5) * ss((org(G, 26, 113, 4) + .10) / .2) + .30 * ss((at - 2.1) / .5) + .35 * knuck + .38 * ss((-np.einsum("ij,j->i", N * np.where(left, 1, -1)[:, None] ** np.array([1, 0, 0]), np.array([.85, -.35, .30])) + .1) / .8))       # palms and fingers: keys, chains, floors
    D += 1.30 * knee + 1.15 * tg + .85 * leg * (1 - foot) * splat(G, 193, .045, .75, .0008, .0055)[0] * ss((lt - .25) / .6) + leg * (1 - knee) * .40 * ss((lt - .62) / .35) * ss((fbm(G * np.array([14, 14, 3.5]), 4, 93) + .10) / .3) * (1 - .8 * np.clip(CORE + RING, 0, 1))
    tide = .118 + .042 * fbm(np.c_[G[:, :2] * 8, 0 * z], 3, 94) + .018 * fbm(G * 34, 4, 95); below = foot * ss((tide - z) / (.004 + .022 * ss((fbm(G * 13, 2, 214) + .05) / .3)) + .5); D += 1.0 * below + foot * (.04 + .45 * bell(z - tide, .0045) + .42 * bell(z - tide - .040 - .02 * fbm(G * 9, 2, 111), .0045) * ss((fbm(G * 12, 2, 96) + .1) / .3) + .62 * ss((tide + .050 + .03 * fbm(G * 14, 3, 187) - z) / .055) * (1 - below) + .22) + .45 * foot * ss((.030 - z) / .02) + .85 * toes * ss((fbm(G * 30, 3, 97) + .45) / .5)
    mud += foot * .35 * ss((org(G, 15, 98, 5) + .40 * fbm(G * 150, 3, 116) + .25 * ss((-k2 - 3) / 15) - .10) / .30) * ss(N[:, 2] + .3)  + .30 * leg * (1 - foot) * ss((lt - .6) / .4) * ss((fbm(G * 13, 3, 112) + .1) / .3)
    D += bw * (.30 * ss((-k2 - 2) / 14) + .12)
    wrap_, belt_ = S.near(("wrap",)), S.near(("belt",)); D += 1.30 * bell(np.maximum(wrap_ - .012, 0), .022) * ss((fbm(G * 30, 3, 222) + .45) / .45) + .62 * bell(wrap_, .080) * ss((fbm(G * 12, 3, 223) + .25) / .4) + .85 * bell(np.maximum(belt_ - .006, 0), .018) * ss((fbm(G * 34, 3, 224) + .35) / .5)          # sweat and dust stop at the edge of cloth that is never taken off
    # ---- sweat and water have run through it
    q = np.radians(lp) * .15 + .010 * fbm(G * 9, 3, 188) + .0025 * fbm(G * 45, 2, 194); st = fbm(np.c_[q * 160, lt * .73 * 5 + 1.5 * fbm(G * 30, 2, 195), 3. * left], 4, 183, .7) * (.7 + .8 * fbm(G * 60, 3, 196)); D += leg * (1 - knee) * (1 - foot) * .44 * ss((lt - .10) / .8) * (.35 + .65 * ss((fbm(G * 6, 3, 184) + .05) / .25)) * ss((st + .02) / .40) * (1 - .6 * np.clip(CORE + RING, 0, 1))          # what ran down with the sweat
    rng = np.random.default_rng(12); u = np.where(leg, np.radians(np.where(lp > 180, lp - 360, lp)) * .15, np.radians(np.where(ap > 180, ap - 360, ap)) * .085) * 1.
    for l in (True, False):
        m = np.nonzero(leg & (left == l) & (lt < 1.25))[0]; w0 = [(rng.uniform(-.40, .40), rng.uniform(1.02, 1.42), rng.uniform(.06, .36), .0014 + .0075 * rng.random() ** 2.2) for _ in range(30)]; a, e = runs(u[m], z[m], w0, 130 + l, .005, 22); wash[m] = np.maximum(wash[m], a); D[m] += .45 * e * np.clip(D[m] * 1.6, 0, 1)
        m = np.nonzero(leg & (left == l) & (lt < 1.25))[0]; w0 = [(rng.uniform(-.13, .13), rng.uniform(.70, .84), rng.uniform(.05, .16), rng.uniform(.003, .006)) for _ in range(9)]; a, e = runs(u[m], z[m], w0, 330 + l, .004, 22); D[m] += .55 * a * (1 - knee[m]) + .25 * e
        m = np.nonzero(arm & (left == l) & (at < 1.95))[0]; w0 = [(rng.uniform(-.26, .26), -rng.uniform(.25, 1.35) * .46, rng.uniform(.05, .30), .0013 + .0060 * rng.random() ** 2.2) for _ in range(30)]; a, e = runs(u[m], -at[m] * .46, w0, 230 + l, .005, 22); wash[m] = np.maximum(wash[m], a); D[m] += .45 * e * np.clip(D[m] * 1.6, 0, 1)
        m = np.nonzero(arm & (left == l) & (at > 1.9))[0]; w0 = [(rng.uniform(-.26, .26), -1.96 * .46, rng.uniform(.03, .10), rng.uniform(.0020, .0045)) for _ in range(20)]; a, e = runs(u[m], -at[m] * .46, w0, 430 + l, .003, 40); rust[m] = np.maximum(rust[m], .8 * a + .3 * e)
        m = np.nonzero(foot * (left == l) > 0)[0]; w0 = [(np.radians(rng.uniform(-180, 180)) * .15, rng.uniform(.205, .235), rng.uniform(.03, .10), rng.uniform(.0022, .0050)) for _ in range(20)]; a, e = runs(u[m], z[m], w0, 530 + l, .003, 40); rust[m] = np.maximum(rust[m], .75 * a + .3 * e)
    rust = np.maximum(rust, .55 * rub * ss((fbm(G * 38, 4, 100) + .02) / .3))
    # ---- colour of clean skin
    burn = M("burn"); scar = M("scar"); rope = M("rope"); stitch = M("stitch"); F = dict(S=S, X=X, head=head, burn=burn, scar=scar, M=M, G=G, k1=k1, k2=k2, cro=cro, wea=wea)
    c0 = np.tile(PALE, (n, 1)) * (1 + .09 * big + .07 * mid + .05 * sml + .05 * grain)[:, None]
    f = face(F, blood, ven, pig, blue, bil, bru, D, mud, rust, wash, rough, h, shade)
    c = absorb(absorb(absorb(absorb(absorb(absorb(c0, blood, BLOOD), ven, VENOUS), blue * .62, BLUE), bil, BILE), bru, BRUISE), pig, PIGMENT)
    b = burn_colour(G, S); c = mix(c, b * np.exp(-np.maximum(.55 * f["dark"], 0)[:, None] * BRUISE), burn); c = absorb(c, .55 * bell(burn - .38, .22) * head * ss((fbm(G * 60, 3, 101) + .5) / .6), PIGMENT)
    c = mix(c, np.array([.42, .325, .280]) * (1 + .10 * sml)[:, None], np.maximum(.50 * scar * (1 - .8 * np.maximum(wr, an)), .55 * rope * burn)); c = absorb(c, .55 * bell(scar - .22, .16) * (1 - burn), VENOUS); c = mix(c, (.10, .058, .050), .80 * ss((stitch - .25) / .4))
    call = M("callus") * (1 - knee); c = mix(c, np.array([.30, .235, .150]) * (1 + .15 * sml)[:, None], .55 * call)
    c = f["paint"](c); c *= (1.08 - .53 * lw * (1 - foot) - .28 * bw - .05 * aw)[:, None]          # the face and the arms stay the palest of him
    # ---- the large bruises: violet to blue-grey, a dusky ring, a yellow-green rim. No red in them
    old = 1 - ss((HUE + .22) / .30); core = mix(np.tile([.074, .048, .069], (n, 1)), (.049, .050, .064), old) * (1 + .10 * sml + .06 * grain - .22 * ss((org(G, 26, 198, 4) - .02) / .14) + .20 * ss((-org(G, 26, 198, 4) - .10) / .14))[:, None]; kl_ = np.clip(lum(c) / .125, .85, 1.40)[:, None]
    c = mix(c, c * (.93, 1.01, .66), .95 * RIM * np.clip(.80 + 1.1 * fbm(G * 21, 3, 197), .2, 1)); c = mix(c, c * (.66, .56, .72), .85 * RING); c = mix(c, core * kl_ ** .7, .94 * CORE)
    c = mix(c, np.array([.098, .070, .092]) * (1 + .15 * sml + .1 * grain)[:, None], .90 * halo * (.45 + .55 * ss((fbm(G * 17, 4, 173) + .28) / .4)))          # round the knees
    c *= (1 + .16 * wea * (1 - knee))[:, None]
    # ---- lay the dirt on: it holds in the grain of the skin and breaks off at the edges
    D = D * (1 - .80 * wash) * (1 - .40 * wea * (1 - knee)); D = np.clip(D * np.where(below > .5, 1, .80 + .55 * fbm(G * 34, 4, 115)), 0, 1.5); g2 = .5 + .5 * np.clip(1.6 * grain + 1.3 * fbm(G * 120, 3, 102), -1, 1); d = np.clip(D + (g2 - .5) * .85 * np.clip(D * 2, 0, 1) * np.clip(2.2 - 1.6 * D, .15, 1), 0, 1.25)
    tone = mix(np.tile(GRIME, (n, 1)), SOOT, .55 * ss((fbm(G * 8, 3, 103) + .1) / .4) + .3 * hand); tone = mix(tone, SOOT * .8, .8 * np.maximum(below, .7 * toes)); tone = mix(tone, MUD, np.clip(mud, 0, .85)); film = 1 - np.exp(-1.45 * d ** 1.35); c = c * (1 - .22 * np.clip(d, 0, 1))[:, None]; c = mix(c, tone * (1 + .18 * sml + .12 * grain)[:, None], film * .93)
    c = mix(c, np.array([.048, .038, .031]) * (1 + .7 * sml + .35 * fbm(G * 130, 3, 117))[:, None], .72 * below * np.clip(.5 + .8 * g2, 0, 1))
    i = np.nonzero(knee > .01)[0]; kq = Z(n); kq[i] = S.cracks(i); fo = np.clip(.45 * ss((-kq - .00015) / .0005) + .75 * cro + .55 * bell(noise3(np.c_[ku * 9, kz * 62, 2. * left] + .5 * fbm(G * 25, 2, 185)[:, None], 186), .16) * ss((.05 - np.abs(kz)) / .02), 0, 1); c = mix(c, np.array([.040, .032, .026]) * (1 + .8 * sml + .35 * fbm(G * 130, 3, 114) + .5 * mid)[:, None], .82 * knee * np.clip(.55 + .8 * g2 * knee, 0, 1))
    cal = knee * ss((.034 + .016 * fbm(G * 30, 3, 174) - kd) / .020 + .5) * np.clip(.86 + 1.2 * fbm(G * 75, 4, 175), .25, 1); c = mix(c, np.array([.142, .107, .078]) * (1 + .12 * grain)[:, None], .80 * cal * (1 - .8 * fo)); c = mix(c, (.021, .017, .014), .85 * knee * fo)          # rubbed callus in the middle, black in the cross folds
    # dried pale mud, cracked into plates, where the foot has stood in it
    zone = foot * np.clip(bell(np.maximum(-R_[:, 1] - .10, 0), .05) * ss((-R_[:, 1] - .055) / .02) * ss(N[:, 2] + .55) + ss((R_[:, 1] - .055) / .03) * ss((.085 - z) / .03) + .8 * ss((.055 - z) / .02) * ss((-R_[:, 1] - .02) / .03) * ss(N[:, 2] + .75), 0, 1); m_ = np.nonzero(zone > .02)[0]; cake = Z(n)
    bv = org(G, 12, 211, 4); up_ = ss((N[:, 2] + .15) / .6); c *= (1 + below * (.38 * ss(bv / .2) - .22 * ss(-bv / .2)))[:, None]; c = mix(c, MUD * (.74 + .12 * sml)[:, None], .55 * below * up_ * ss((org(G, 9, 212, 4) + .02) / .22)); c = mix(c, np.array([.118, .088, .066]) * (1 + .12 * grain)[:, None], .55 * below * up_ * ss((k2 - 4) / 14) * np.clip(.55 + 1.3 * fbm(G * 70, 4, 215), 0, 1))          # dust on top, rubbed where the bones stand up
    if len(m_):
        g_ = G[m_] + .0042 * np.stack([noise3(G[m_] * 75, 176 + k) for k in range(3)], 1) + .0018 * np.stack([noise3(G[m_] * 210, 216 + k) for k in range(3)], 1); e1, r1 = cells(g_, .0115, 177); e2, r2 = cells(g_, .0240, 219); w = fbm(G[m_] * 24, 2, 220) > .02; e_, rn = np.where(w, e2 * 1.6, e1), np.where(w, r2, r1)          # small crumbs and larger plates
        q = fbm(G[m_] * 15, 2, 178) + .16 * (rn - .5) + .07 * fbm(G[m_] * 130, 3, 189) + .55 * (zone[m_] - .62); pl = ss(q / .09); cr = (1 - ss((e_ - .02) / .11)) * np.clip(.72 + 1.5 * fbm(G[m_] * 42, 3, 221), .05, 1); du = ss((q + .22) / .26) * (1 - pl); cake[m_] = pl * (1 - cr)
        c[m_] = mix(c[m_], MUD * (.66 + .14 * sml[m_])[:, None], .45 * du); c[m_] = mix(c[m_], np.array([.150, .121, .089]) * ((.82 + .34 * rn + .26 * sml[m_] + .12 * grain[m_]) * (1 - .62 * cr))[:, None], .88 * pl)
    gap = foot * toes * ss((.62 - ao) / .30); c = mix(c, (.021, .017, .014), .92 * gap)
    for q, l in [(q, l) for q in ((.2031, .0721, .0658), (.1460, .0600, .0659)) for l in (True, False)]:          # ankle bones, found on his anatomy
        i = np.nonzero(leg & (left == l))[0]
        if not len(i): continue
        c_ = P[i[np.argmin(np.linalg.norm(Rm[i] - q, axis=1))]]; r_ = np.linalg.norm((P - c_) / (1, 1.25, 1), axis=1); a = foot * ss((.017 + .007 * fbm(G * 50, 3, 179) - r_) / .010 + .5) * np.clip(.7 + 1.1 * fbm(G * 90, 3, 180), .1, 1); c = mix(c, np.array([.205, .142, .112]) * (1 + .1 * grain)[:, None], .75 * a)          # where the iron and the floor rub
    rust = np.clip(rust, 0, 1) * (.6 + .5 * g2); c = mix(c, RUST * (1 + .25 * sml)[:, None], .62 * rust)
    # ---- nails: thick, yellow, split, black underneath
    nail = M("nail"); e = ss((nail - .55) / .3); c = mix(c, np.array([.165, .124, .078]) * (1 + .40 * fbm(G * 90, 3, 104) + .12 * grain)[:, None], .85 * e); c = mix(c, SOOT * np.where(foot > .5, .45, .8)[:, None], np.clip(1.1 * bell(nail - .35, .24) + .8 * M("crack") * e + .75 * e * ss((org(G, 60, 105, 3) + .02) / .22), 0, .92))
    # ---- what is never in the light: under the robe, throat, the head behind the face
    hid = ss((S.cover(blur=.045) - .30 + .10 * fbm(G * 14, 3, 181)) / .50) * (~head) * (1 - ss((at - .16) / .20) * arm) * (1 - lw * (1 - .55 * ss((z - 1.05) / .30))) * np.interp(z, (1.35, 1.62), (.55, 1.)) * (1 - ss((z - 2.18) / .10) * ss((.21 - np.abs(P[:, 0])) / .10) * ss((-N[:, 1] + .2) / .4)); thr = ss((2.445 + .055 * ss((P[:, 1] + .535) / .06) + .012 * fbm(G * 20, 3, 182) - z) / .05) * (R_[:, 2] > 1.25) * (~arm); deep = np.maximum(hid, 0)
    tn = (1 + .20 * mid + .16 * sml + .06 * grain)[:, None]; c = mix(c, c * .05 + np.array([.0215, .0190, .0165]) * tn, .97 * deep); th_ = thr * (1 - deep); c = mix(c, c * .20 + np.array([.034, .0265, .0215]) * tn, .94 * th_); shade = shade * (1 - np.maximum(deep, thr))
    c = f["finish"](c, film); 
    # ---- shine
    greasy = hand * .5 + rub + .4 * st; rough = rough + .16 * film - .16 * np.clip(greasy, 0, 1) - .06 * wash - .10 * scar * (1 - .5 * film) + .06 * foot; rough = rough + (.545 + .05 * mid + .03 * sml - rough) * .92 * burn * (1 - .4 * film); rough = np.where(e > .5, .46, rough); rough = rough + .10 * cake; rough = f["rough"](rough) + .05 * grain; rough = rough + (.80 - rough) * np.maximum(deep, .8 * thr)
    # ---- relief
    fl = S.fine(.0022); cross = np.maximum(bell(noise3(G * np.array([420, 420, 300]) + .5 * noise3(G * 150, 106)[:, None], 107), .16), bell(noise3(G @ TURN[2] * 380, 108), .16)); dry = np.clip(elbow + hand * .8 + .6 * foot + .5 * knee + .25, 0, 1) * (1 - burn) * (1 - e)
    h += -.00010 * cross * fl * dry + .00006 * grain * (1 - .7 * burn) + .00016 * film * (1 - knee) * fbm(G * 170, 3, 109) * S.fine(.006)
    peel = np.maximum(foot * ss((R_[:, 1] - .03) / .03) * ss((.055 - z) / .02), .6 * call * foot); q = fbm(G * 95, 4, 110); h += .00022 * peel * (ss((q - .05) / .05) + ss((q + .15) / .05)); c = mix(c, c * 1.25 + .012, .5 * peel * bell(q - .06, .05))
    i = np.nonzero(pad > .01)[0]; q = Z(n); q[i] = S.cracks(i); h -= np.clip(pad * 1.5, 0, 1) * (.70 * np.clip(S.lumps(.012), -.02, .02) + .85 * q) * ss((S.edge - 6) / 14)          # the knee pads are lumpier than they should be: take most of it back
    i = np.nonzero(burn * head > .02)[0]; q = Z(n); q[i] = np.clip(S.lumps(.011)[i], -.004, .004); h -= .42 * burn * head * (1 - M("rim")) * (1 - M("mouth")) * q * ss((S.edge - 6) / 14)          # the burn is softer than it was sculpted: its colour carries it
    h += .00045 * cake * (1 + .5 * grain)
    return dict(col=np.clip(c, .012, .60), rough=np.clip(rough, .28, .92), metal=0., h=h * ss(S.quiet / 5), shade=shade)

def burn_colour(G, S):
    """healed burn: marbled, waxy yellow-white where no blood runs any more, pink and violet between"""
    a = org(G, 24, 200, 5, 1.3); b = org(G, 52, 201, 4, 1.1); t = fbm(G * 14, 3, 202); a2 = org(G, 70, 206, 4, 1.3); c = np.tile([.430, .305, .250], (len(G), 1)); c = mix(c, (.335, .185, .165), ss((a + .35 * a2 - .02) / .10)); c = mix(c, (.235, .148, .160), .85 * ss((b - .05) / .08) * ss((t + .25) / .4)); c = mix(c, (.535, .455, .320), .92 * ss((-a - .4 * a2 - .05) / .08) * ss((.40 - t) / .4)); c = mix(c, (.510, .400, .325), .75 * bell(a2, .05) * ss((fbm(G * 45, 2, 207) + .15) / .3))
    v = veins(G * 95, 203, .10) * ss((fbm(G * 30, 2, 204) + .1) / .3) * S.fine(.004); return absorb(c, .55 * v, BLOOD * (1.2, 1, .9)) * (1 + .06 * fbm(G * 120, 3, 205))[:, None]

# ------------------------------------------------------------------ the face
TIP = np.array([.0023, 1.5366])          # where the tip of the nose is on the sculpt these places were measured on
def face(F, blood, ven, pig, blue, bil, bru, D, mud, rust, wash, rough, h, shade):
    """adds the head's own causes to the fields (in place); returns what has to happen after the colour is mixed"""
    S, X, M, G = F["S"], F["X"], F["M"], F["G"]; n = S.n; i = np.nonzero(F["head"])[0]; H = S.H[i]; R_ = X["rest"][i]; g = G[i]; x, y, z = H.T; N = X["N"][i]; b = F["burn"][i]; snd = 1 - b; k1, k2, cro = F["k1"][i], F["k2"][i], F["cro"][i]; fr = ss((-y - .055) / .03); q = np.c_[x, z]
    u = np.arctan2(x, -y - .055) * .082; E_ = S.eyes(); el = np.stack([x - E_[0, 0], z - E_[0, 2]], 1); er = np.stack([x - E_[1, 0], z - E_[1, 2]], 1); m = np.nonzero((np.abs(x) < .016) & (np.abs(z - 1.538) < .022))[0]; nt = np.clip(np.array([x[m], z[m]])[:, np.argsort(y[m])[:max(len(m) // 100, 1)]].mean(1) - TIP, -.010, .010) if len(m) else np.zeros(2); far = lambda e, a, b_: np.sqrt((e[:, 0] / a) ** 2 + (e[:, 1] / b_) ** 2)
    sock = np.maximum(bell(far(el + (0, -.001), .0205, .0135)), bell(far(er + (0, -.001), .0205, .0135))) * fr; bag = np.maximum(bell(far(el + (.001, .0125), .0150, .0050)), bell(far(er + (-.001, .0125), .0150, .0050))) * fr; lid = np.maximum(bell(far(el, .0165, .0105)) ** 1.5, bell(far(er, .0165, .0105)) ** 1.5) * fr
    nose = bell(far(np.stack([x - .001 - nt[0], z - 1.5380 - nt[1]], 1), .0170, .0145)) * ss((-y - .135) / .012); bridge = bell(far(np.stack([x, z - 1.562], 1), .010, .016)) * fr; chk = bell(far(np.stack([np.abs(x) - .046, z - 1.548], 1), .020, .016)) * fr; ear = M("ear")[i]; brow = bell(z - 1.606, .011) * ss((.062 - np.abs(x)) / .015) * fr; hollow = bell(far(np.stack([np.abs(x) - .060, z - 1.520], 1), .018, .022)) * ss((-y - .02) / .03)
    jaw = ss((1.492 - z) / .02) * fr; peri = 1 - ss((.072 - np.abs(u)) / .032) * ss((1.640 - z) / .03) * ss((z - 1.450) / .02)          # the rim of the face: under hood and iron
    r_ = np.sqrt((x / .054) ** 2 + ((z - 1.552) / .088) ** 2) + .10 * fbm(g * 26, 3, 314); cen = fr * (1 - ss((r_ - .82) / .38)); back = np.maximum(ss((np.abs(x) + .0035 * fbm(g * 40, 3, 315) - .0475) / .0125), 1 - ss((-y - .020) / .03)); top = ss((z + .004 * fbm(g * 30, 3, 316) - 1.622) / .026)          # the light sits round his eyes: middle of the face, its sides, the scalp
    # ---- blood
    cap = veins(g * 125, 300, .11) * S.fine(.004)[i]; blood[i] += snd * (.24 * nose + .30 * chk * (.4 + .9 * ss((fbm(g * 55, 3, 301) + .1) / .4)) + .80 * cap * np.clip(nose + .9 * chk, 0, 1)) + .50 * ear + .18 * bag; ven[i] += .40 * nose + .55 * sock + .42 * bag + .30 * ear + .20 * hollow + .18 * jaw * snd; pig[i] += .34 * sock + .08 * brow - .04; bil[i] += .12 * ss((z - 1.60) / .02) * snd + .15 * bag
    blue[i] += .16 * jaw * snd + .55 * veins(np.c_[u * 38, z * 22, 0 * z] + 3, 302, .07) * ss((np.abs(u) - .030) / .015) * ss((z - 1.585) / .015) * snd
    v, y_ = bruise(H, np.array([-.052, -.10, 1.560]), .020, 303, .8); bru[i] = np.maximum(bru[i], .60 * v * snd); bil[i] += .8 * y_ * snd; v, y_ = bruise(H, np.array([.014, -.15, 1.612]), .015, 304, .6); bru[i] = np.maximum(bru[i], .45 * v * snd); bil[i] += .6 * y_ * snd
    dark = np.zeros(n); dark[i] = .70 * sock + .40 * bag + .35 * hollow + .25 * jaw + .3 * ear
    # ---- dirt: from the rims inwards, in every crease, under the brow, round the nostrils and the mouth
    nostril = np.maximum(bell(far(np.stack([x - .008 - nt[0], z - 1.5270 - nt[1]], 1), .0055, .0040)), bell(far(np.stack([x + .0075 - nt[0], z - 1.5265 - nt[1]], 1), .0055, .0040))) * ss((-N[:, 2] + .1) / .4) * fr
    # grime he cannot reach through the bars to wipe: beside the nose, round the mouth, between the brows
    smut = fr * np.clip(bell(far(np.stack([np.abs(x) - .027, z - 1.524], 1), .010, .016)) + .9 * bell(far(np.stack([np.abs(x) - .030, z - 1.488], 1), .012, .013)) + .8 * bell(far(np.stack([x, z - 1.594], 1), .011, .011)) + .6 * bell(z - 1.4865, .006) * (np.abs(x) < .03) + .5 * bell(far(np.stack([x + .030, z - 1.625], 1), .022, .010)), 0, 1)
    stain = org(g, 13, 305, 5, 1.2); D[i] = .95 * cro * (1 - .4 * b) + .80 * peri * (.30 + .9 * ss((stain + .15) / .30)) + .42 * ss((stain - .13) / .10) * (.55 + .45 * ss((np.abs(u) - .012) / .03)) * (1 - .55 * cen) + .50 * smut * ss((fbm(g * 48, 4, 313) + .12) / .30) + .20 * sock + .16 * bag + .75 * nostril + .20 * hollow + .16 * jaw + .6 * M("stitch")[i] + .25 * bell(F["scar"][i] - .25, .18); mud[i] = .12
    # forehead: iron over the skull lets rust down with the sweat
    rng = np.random.default_rng(31); a, e = runs(u, z, [(p, 1.668 + rng.uniform(-.004, .004), L, w) for p, L, w in ((-.031, .030, .0011), (-.019, .046, .0015), (-.006, .062, .0013), (.004, .036, .0018), (.013, .052, .0012), (.024, .040, .0015), (.036, .058, .0011), (.047, .030, .0014), (-.044, .050, .0012))], 306, .0011, 120); rust[i] = np.maximum(.75 * a + .35 * e, .55 * ss((z - 1.650) / .010) * ss((fbm(g * 30, 3, 307) + .3) / .5))
    # sweat has washed tracks
    a, e = runs(u, z, [(rng.uniform(-.062, .062), rng.uniform(1.585, 1.645), rng.uniform(.014, .055), rng.uniform(.0008, .0017)) for _ in range(26)] + [(rng.choice((-1, 1)) * rng.uniform(.034, .070), rng.uniform(1.505, 1.560), rng.uniform(.018, .055), rng.uniform(.0009, .0019)) for _ in range(24)], 308, .0012, 110); wash[i] = .85 * a * (1 - sock); D[i] += .40 * e * np.clip(D[i] * 1.6, 0, 1)
    # tears: the left eye cannot close and never stops running
    wet = np.zeros(len(i)); red = np.zeros(len(i))
    for p, w, k in (([(.0290, 1.5628), (.0268, 1.5560), (.0292, 1.5455), (.0305, 1.5330), (.0318, 1.5190), (.0322, 1.5060), (.0350, 1.4900), (.0352, 1.4720)], .0021, 1.), ([(.0400, 1.5632), (.0425, 1.5560), (.0430, 1.5440), (.0418, 1.5320)], .0014, .8), ([(-.0215, 1.5672), (-.0208, 1.5585), (-.0235, 1.5470), (-.0262, 1.5350), (-.0282, 1.5210)], .0014, .75), ([(.0262, 1.4985), (.0272, 1.4900), (.0258, 1.4800), (.0238, 1.4660)], .0019, .9)):
        r, t = curve(q, p, w, (.04, .45)); a = ss(1.45 - r) * (r < 2) * fr; wet = np.maximum(wet, k * a); D[i] += .34 * k * bell(r - 1.75, .45) * fr * (.4 + .6 * t); red = np.maximum(red, k * bell(r, 2.2) * fr)
    wash[i] = np.maximum(wash[i], .95 * wet); blood[i] += .35 * red; dark[i] += .12 * red
    # ---- shine and pores
    oil = np.clip(brow + nose + bridge + .6 * chk + .5 * bell(z - 1.635, .02) * fr, 0, 1); hole = ss((noise3(g * 640, 310) - .30) / .30) * S.fine(.0016)[i]; amt = 1.25 * snd * np.clip(.35 + .9 * nose + .5 * chk + .4 * brow, 0, 1) * (1 - lid); h[i] -= .00012 * hole * amt; pig[i] += .55 * hole * amt
    rough[i] = .60 - .07 * oil * snd - .10 * wet; shade[i] = .20 * (1 - .8 * cen) * (1 - np.maximum(back, top))
    rim = M("rim")[i]; mouth = M("mouth")[i]; lh = .0074 * np.sqrt(np.clip(1 - (R_[:, 0] / .0275) ** 2, 0, 1)); lip = ss((lh - np.abs(R_[:, 2] - 1.5022)) / .0022 + .3) * (R_[:, 1] < -.122) * (np.abs(R_[:, 0]) < .0275) * (1 - mouth)
    # ---- what is left of the right eyebrow: thin grey bristles, broken by the scar
    hair = np.zeros(len(i)); r2 = np.random.default_rng(77); c1 = np.array([(-.0135, 1.5885), (-.0225, 1.5925), (-.0340, 1.5945), (-.0445, 1.5925), (-.0520, 1.5870)]); m = np.nonzero((x < -.006) & (x > -.062) & (np.abs(z - 1.590) < .016) & (fr > .5))[0]; qq = q[m]
    for k in range(230):
        t = r2.beta(1.1, 1.3) * 3.999; j = int(t); p = c1[j] + (c1[j + 1] - c1[j]) * (t - j) + r2.normal(0, 1, 2) * (.0006, .0015); dr = np.radians(180 + np.interp(p[0], (-.050, -.012), (24, -40)) + r2.normal(0, 8)); L = r2.uniform(.0035, .0068); d = np.array([np.cos(dr), np.sin(dr)]); v = qq - p; s = np.clip(v @ d, 0, L); dd = np.linalg.norm(v - s[:, None] * d, axis=1); w = .00034 * (1.1 - .7 * s / L); hair[m] = np.maximum(hair[m], ss((w + .00018 - dd) / .00030) * r2.uniform(.45, .9))
    hair *= (1 - .85 * ss(F["scar"][i] * 1.5)) * snd
    nz = N[:, 2] + .10; form = (1 + .16 * fr * (1 - peri)) * (1 - .42 * fr * ss((-nz - .02) / .55)) * (1 - .50 * sock) * (1 - .30 * lid * ss((el[:, 1] - .001) / .006)) * (1 - .16 * hollow) * (1 - .45 * nostril)
    def paint_(c):
        a = c[i] * form[:, None]; f1 = fbm(g * 95, 3, 311); a = mix(a, np.array([.205, .128, .122]) * (1 + .22 * f1)[:, None], .72 * lip); a = mix(a, (.32, .255, .205), .55 * lip * ss((fbm(np.c_[x * 700, z * 260, 0 * z], 3, 312) - .12) / .2)); a = mix(a, (.052, .030, .027), .85 * lip * ss((-k1 - 30) / 120))
        a = mix(a, np.array([.215, .135, .118]), .62 * rim * (1 - lid * .2)); a = mix(a, (.036, .022, .020), .93 * mouth); a = mix(a, (.052, .045, .041), .80 * hair); c[i] = a; return c
    def finish(c, film):
        a = c[i]; clean = (1 - np.clip(film[i], 0, 1)) * (1 - .9 * sock) * (1 - .6 * bag) * (1 - .8 * cro) * (1 - mouth) * (1 - .8 * nostril) * (1 - .9 * hair) * (1 - .7 * ss((M("stitch")[i] - .2) / .3)); L = lum(a); up = L * (1 + cen * clean * (.46 + .20 * b) * np.clip((L / .21) ** .8, .25, 1.15)); hi = .245; up = np.where(up > hi, hi + (up - hi) * .60, up); a = a * np.where(cen * clean > .02, np.maximum(up, np.minimum(L, up)) / np.maximum(L, 1e-4), 1)[:, None]
        a = mix(a, tame(a, 1.45), snd); a = mix(a, tame(a, 1.72), b); a = mix(a, tame(a, 1.42) * (.985, 1., 1.03), .8 * nose * snd)
        t_ = (1 + .22 * fbm(g * 24, 3, 317) + .12 * fbm(g * 90, 3, 318))[:, None]; dk = back * (1 - .6 * M("rim")[i]); a = mix(a, a * .15 + np.array([.030, .0245, .0200]) * t_, .95 * dk); a = mix(a, a * .42 + np.array([.034, .027, .0215]) * t_, .95 * top * (1 - dk)); c[i] = a; return c
    def rough_(r):
        broken = ss((fbm(g * np.array([70, 70, 30.]), 3, 319) + .05) / .15); r = r.copy(); q = r[i] - .05 * oil * snd; q = q + (.50 - q) * .8 * nose * snd; tops = b * np.maximum(ss((k1 - 50) / 90) * np.clip(F["M"]("rope")[i] * 1.5, 0, 1), 0) * broken; q = q - (q - .42) * .9 * np.maximum(tops, ss((wet - .45) / .3) * broken); q = q + (.70 - q) * np.maximum(back, .6 * top); r[i] = np.clip(q, .3, 1); r[i] = np.where(rim > .5, .28, r[i]); r[i] = r[i] + (.40 - r[i]) * np.maximum(.7 * lip, mouth); return r
    return dict(paint=paint_, rough=rough_, finish=finish, dark=dark)

# ------------------------------------------------------------------ eyes and teeth
def eye(X, mm):
    nm = X["name"][X["pi"]]; S = Place(X, mm, ("eye",)); H = S.H; c = X["col"].astype(float).copy(); ro = np.full(len(c), .10); sh = np.full(len(c), .12); E_ = S.eyes()
    from posing import rot
    for k, (e, sgn) in enumerate((("eye0", 1), ("eye1", -1))):
        m = nm == e; 
        if not m.any(): continue
        v = H[m] - E_[k]; v = (v / np.linalg.norm(v, axis=1, keepdims=True)) @ rot((1, 0, 0), 3.)          # undo the look 3 degrees up
        d = np.degrees(np.arccos(np.clip(-v[:, 1], -1, 1))); a = np.arctan2(v[:, 2], v[:, 0]); C_ = lambda f: np.c_[np.cos(a) * f, np.sin(a) * f, 0 * a]; n1 = noise3(np.c_[np.cos(a) * 11, np.sin(a) * 11, d * .10], 400 + k); n2 = noise3(np.c_[np.cos(a) * 24, np.sin(a) * 24, d * .05], 402 + k)
        w = np.tile([.72, .655, .545], (len(d), 1)) * (1 + .08 * fbm(v * 9, 3, 404 + k))[:, None]; w = mix(w, (.62, .52, .33), .55 * ss((fbm(v * 3.5 + 2, 3, 405 + k) + .05) / .3)); q = np.c_[np.cos(a) * 7, np.sin(a) * 7, d * .05]; q = q + .45 * np.stack([noise3(q * 2.3 + 9 * j, 406 + j + k) for j in range(3)], 1); ve = np.maximum(bell(noise3(q, 409 + k), .075), .7 * bell(noise3(q * 1.9 + 3, 410 + k), .085)) * ss((d - 31) / 14) * ss((fbm(q * .6, 2, 411 + k) + .35) / .4)
        cr = ss((np.abs(v[:, 0]) - .50) / .28); L0 = lum(absorb(w, .55 * ve + .55 * ss((d - 42) / 26) * (1 + (k == 0)) + .12 * (k == 0), np.array([.18, 1.0, .85]))); w = tame(absorb(w, .10 + .10 * (k == 0) + .30 * ss((d - 42) / 26), np.array([.30, .80, .85])), 1.33); w = absorb(w, .55 * ve, np.array([.22, .95, .70])); w = absorb(w, .75 * cr, np.array([.55, .70, .82]))          # veins thin, corners a dirty brown-pink, never red
        w = tame(w * (np.clip(L0 / np.maximum(lum(w), 1e-4), .6, 1.05))[:, None], 1.68)
        ir = np.tile([.322, .352, .338], (len(d), 1)) * (1 + .38 * n2 + .22 * n1)[:, None]; ir = mix(ir, (.42, .40, .27), .55 * ss((15.5 - d) / 5) * (.6 + .5 * n1)); ir *= (1 - .86 * ss((d - 22.0) / 5.5))[:, None]; t = ss((d - 26.6) / 3.2); o = mix(ir, w, t); o *= (1 - .97 * ss((8.6 - d + .35 * n1) / 1.6))[:, None]
        if k == 0: mk = (.72 + .22 * fbm(v * 6, 3, 412)) * ss((33. + 5 * fbm(v * 9, 3, 415) - d) / 17); o = mix(o, np.array([.455, .462, .425]) * (1 + .10 * fbm(v * 14, 3, 413))[:, None], mk)
        up = ss((v[:, 2] - .06) / .30); o *= (1 - .42 * up)[:, None] * (1 - .25 * ss((-v[:, 2] - .30) / .15))[:, None] * (1 - .40 * ss((np.abs(v[:, 0]) - .55) / .25))[:, None]; c[m] = o; ro[m] = .07 + .04 * (k == 0)
    m = nm == "eye2"; g = H[m]; f = fbm(g * 260, 3, 420); dn = ss((fbm(g * np.array([420, 420, 130]), 3, 421) + .1) / .4); t = np.tile([.335, .268, .168], (m.sum(), 1)) * (1 + .20 * f)[:, None]; t = mix(t, (.085, .062, .042), .75 * dn); t = mix(t, (.070, .054, .043), .85 * ss((.42 - X["ao"][m] + .25 * f) / .34) * (.55 + .45 * ss((fbm(g * 90, 2, 423) + .1) / .3))); c[m] = t; ro[m] = .30; sh[m] = .55
    m = nm == "eye3"; c[m] = np.array([.088, .052, .048]) * (1 + .25 * fbm(H[m] * 200, 3, 422))[:, None]; ro[m] = .30; sh[m] = .7
    return dict(col=c, rough=ro, metal=0., h=0., shade=sh)
