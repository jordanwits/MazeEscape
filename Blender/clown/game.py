"""The game mesh: every sculpted part reduced to a few thousand triangles, with weights over all rig bones and packed texture coordinates.

python game.py [--quick] [--only=head,hands,shin,eyes,teeth,hair,suit,patches,ruffle,cuffs,socks,boots,laces,poms,mallet] [--out=game] [--geo]
reads the parts in cache/ (always their newest files), writes cache/game.pkl. --only and --geo (no atlas) are for trials, with --out=game_try.
python game.py table [game_try]      figures per part: triangles, points, texels, distance to the sculpt; changes nothing
part = dict(name, mat skin|cloth|props, x, n (BIND space), W (V,NB), t (T,3), uv (T,3,2) metres per corner, isl (T,) island names, auv (T,3,2) atlas 0..1, prio (T,) texel density against 1,
            src: how bake.py finds the sculpt: ("flesh",) | ("cloth", file) | (file, part name) with file in eyes, teeth, hair, boots, laces, poms, mallet; lab: number of the unwrap island or pattern piece)
skin parts (head, hand_l, hand_r, shin_l) also carry uv0 (the base body's own unwrap), x0 (shape before settle.py) and rest (unsculpted place); the mallet carries loc (its own space). col = rough colours for gview.py only.

What is not there: all skin under the suit, except the left shin behind the tear in the trouser leg; the scalp under the hair's cores; the backs of the eyeballs."""
import os, sys, time, pickle
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k_, "3")
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
import body, kit, pack, makeup, design as D, rigbones as R
from slim import slim, wedges
from surf import adjacency
HERE = R.HERE; C = R.C_; NB = R.NB; NX = R.NX; P_ = "mixamorig:"; IX = body.IX; SIDES = (("Left", 1), ("Right", -1))
unit = lambda v: np.asarray(v, float) / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
ss = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0, 1))
BUDGET = dict(head=6500, hand=2000, shin=70, suit=7500, patches=560, ruffle=5200, cuffs=900, socks=240)
MATS = ("skin", "cloth", "props")
PRIO = dict(head=1.6, ear=1.3, mouth=1.0, hand=1.0, shin=.6, eye=3.0, teeth=2.2, hair=.8, suit=1.0, patches=1.1, ruffle=.8, cuffs=.9, socks=.7, boots=1.2, under=.6, laces=1.2, poms=1.0, mallet=.9)          # texel density: linear, inside one material
BP = body.bind(); J = {k.replace(P_, ""): v for k, v in BP.heads.items()}

# ---------------------------------------------------------------- small tools
def limit(W, n=4, least=.01):
    """at most four bones a point, without a jump: the fifth strongest weight is taken off all of them"""
    f = np.maximum(-np.partition(-W, n, axis=1)[:, n:n + 1], np.minimum(least, .2 * W.max(1, keepdims=True))); W = np.maximum(W - f, 0); return W / W.sum(1, keepdims=True)
def wide(W): o = np.zeros((len(W), NB)); o[:, :W.shape[1]] = W; return o / o.sum(1, keepdims=True)
def mean_of(t, n): A, _ = adjacency(t, n); return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def spread(x, t, W, reach, sewn=None):
    """weights blend over the surface as heat does, solved in one step; reach (n,) = how far, metres. The further cloth stands off a joint, the wider the blend has to be: 2 x radius x bend is the way the stretch needs. sewn = pairs of points that threads hold together across a slit"""
    n = len(x); a = [x[t[:, (k + 1) % 3]] - x[t[:, k]] for k in range(3)]; A = np.maximum(area3(x, t), 1e-9); K = sp.csr_matrix((n, n)); tau = .5 * reach[t].mean(1) ** 2
    for k in range(3): i, j = t[:, k], t[:, (k + 1) % 3]; c = np.clip(-(a[(k + 1) % 3] * a[(k + 2) % 3]).sum(1) / (4 * A), .02, 3) * tau; K = K + sp.coo_matrix((np.r_[-c, -c, c, c], (np.r_[i, j, i, j], np.r_[j, i, i, j])), (n, n)).tocsr()
    if sewn is not None and len(sewn): i, j = sewn.T; c = np.full(len(i), .02 ** 2 / 2); K = K + sp.coo_matrix((np.r_[-c, -c, c, c], (np.r_[i, j, i, j], np.r_[j, i, i, j])), (n, n)).tocsr()
    m = np.bincount(t.ravel(), np.repeat(A / 3, 3), n) + 1e-9; from scipy.sparse.linalg import splu; u = np.nonzero(W.any(0))[0]; o = np.zeros_like(W); o[:, u] = np.maximum(splu((K + sp.diags(m)).tocsc()).solve(m[:, None] * W[:, u]), 0); return o / o.sum(1, keepdims=True)
def islands(o, uv):
    """connected pieces of the unwrap"""
    from scipy.sparse.csgraph import connected_components
    n = len(uv); e = np.concatenate([o[:, :2], o[:, 1:]]); _, l = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False); return np.unique(l[o[:, 0]], return_inverse=True)[1]
def mend(X, N, o, wed, least=.15, rounds=6):
    """collapsing leaves a few slivers that look the wrong way (a pinhole in one-sided skin, a black spot in cloth): their long edge is turned over to the other diagonal where that helps. N = the sculpt's own normals"""
    o = o.copy(); p = wed; score = lambda a: (lambda n: np.where(np.linalg.norm(n, axis=1) < 1e-10, -1., (unit(n) * unit(N[p[a]].sum(1))).sum(1)))(np.cross(X[p[a[:, 1]]] - X[p[a[:, 0]]], X[p[a[:, 2]]] - X[p[a[:, 0]]])); first = int((score(o) < least).sum())
    for _ in range(rounds):
        sc = score(o); bad = np.nonzero(sc < least)[0]
        if not len(bad): break
        E = {(int(o[t, k]), int(o[t, (k + 1) % 3])): (t, int(o[t, (k + 2) % 3])) for t in range(len(o)) for k in range(3)}; V = {tuple(sorted((int(p[a]), int(p[b])))) for a, b in E}; done = set(); n = 0
        for t in bad[np.argsort(sc[bad])]:
            if t in done: continue
            best = None
            for k in range(3):
                a, b, c = (int(o[t, (k + j) % 3]) for j in range(3)); q = E.get((b, a))
                if q is None or q[0] in done or tuple(sorted((int(p[c]), int(p[q[1]])))) in V: continue
                new = np.array([[a, q[1], c], [q[1], b, c]]); v = score(new).min()
                if v > min(sc[t], sc[q[0]]) + .05 and (best is None or v > best[0]): best = (v, q[0], new)
            if best: o[t], o[best[1]] = best[2]; done |= {t, best[1]}; n += 1
        if not n: break
    return o, first, int((score(o) < least).sum())
def area3(x, t): return .5 * np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)
def area2(u): return .5 * np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 1, 1] - u[:, 0, 1]) * (u[:, 2, 0] - u[:, 0, 0]))
def around(x, a, b): return np.clip((x - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
def seg(x, a, b): u = around(x, a, b); return np.linalg.norm(x - a - u[:, None] * (b - a), axis=1)
def near_joint(x, names, r): return np.max([np.exp(-(np.linalg.norm(x - J[n], axis=1) / r) ** 2) for n in names], 0)

# ---------------------------------------------------------------- weights beyond the body bones
def twist(x, W):
    """the turn of an arm spreads over the whole upper arm, the turn of a hand over the whole forearm. One function for skin, sleeve and cuff: where only one of them follows the turn, one cuts through the other"""
    W = W.copy()
    for s, _ in SIDES:
        a, f, h = J[s + "Arm"], J[s + "ForeArm"], J[s + "Hand"]
        i, j = NX[P_ + s + "Arm"], NX[s + "ArmTwist"]; w = W[:, i].copy(); m = 1 - ss((around(x, a, f) - .15) / .5); W[:, j] += w * m; W[:, i] = w * (1 - m)
        i, j = NX[P_ + s + "ForeArm"], NX[s + "ForeArmTwist"]; w = W[:, i].copy(); m = ss((around(x, f, h) - .10) / .42); W[:, j] += w * m; W[:, i] = w * (1 - m)
    return W

def jawed(W, jaw):
    """what hangs on the lower jaw leaves the head by its share"""
    W = W.copy(); h, j = NX[P_ + "Head"], NX["Jaw"]; W[:, j] = W[:, h] * jaw; W[:, h] *= 1 - jaw; return W

def hem_w(x, W):
    """below the elastic the ragged frill, and the bag of cloth that hangs over it, go over to four short bones round the shin"""
    W = W.copy()
    for s, _ in SIDES:
        c = "Hem" + s[0]; i = NX[P_ + s + "Leg"]; h = np.array([R.HEADS[NX["%s%d_1" % (c, k)]] for k in range(4)]); e = np.array([R.TAILS[NX["%s%d_1" % (c, k)]] for k in range(4)]); mid = h.mean(0); dg = lambda v: np.degrees(np.arctan2(v[:, 0], -v[:, 1])); at = dg(h - mid)
        o = np.argsort(at % 360); a = dg(x - mid) % 360; g = np.r_[at[o] % 360, at[o][0] % 360 + 360]; a = np.where(a < g[0], a + 360, a); k = np.clip(np.searchsorted(g, a, side="right") - 1, 0, 3); f = ss((a - g[k]) / (g[k + 1] - g[k])); S = np.zeros((len(x), 4)); r = np.arange(len(x)); S[r, o[k]] = 1 - f; S[r, o[(k + 1) % 4]] += f
        top, low = h[:, 2].mean(), e[:, 2].mean(); m = ss((top + .01 - x[:, 2]) / (top - low + .01)); w = W[:, i].copy()
        for k in range(4): W[:, NX["%s%d_1" % (c, k)]] += w * m * S[:, k]
        W[:, i] = w * (1 - m)
    return W

# ---------------------------------------------------------------- skin
class Skin:
    def __init__(s):
        import assemble
        d = np.load(C + "base_L3.npz"); s.q = d["loops"].reshape(-1, 4); s.u = d["uv"].astype(float).reshape(-1, 4, 2); s.rest = d["co"].astype(float); co, _, W = assemble.flesh(); s.head_co = co; s.W = W.astype(float); s.x = BP.skin(co, s.W); s.n = kit.vertex_normals(s.x, s.tri(np.ones(len(s.q), bool)))
        s.h = np.load(C + "d_head.npz"); s.c = s.x[s.q].mean(1); s.nn = unit(s.n[s.q].mean(1)); s.lab = None
    def tri(s, f): q = s.q[f]; return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int32)
    def share(s, *k): return s.W[:, [i for i, n in enumerate(body.NAMES) if any(a in n for a in k)]].sum(1)
    def labels(s):
        """every triangle's own unwrap island, numbered the way bake.Flesh does it, and a way to find a corner again"""
        if s.lab is None: a = np.ones(len(s.q), bool); T = s.tri(a); U = np.concatenate([s.u[:, [0, 1, 2]], s.u[:, [0, 2, 3]]]); wed, uv, tri = wedges(T, U); l = islands(tri, uv); w = np.zeros(len(wed), int); w[tri.ravel()] = np.repeat(l, 3); k = s.key(wed, uv); o = np.argsort(k); s.lab = (k[o], w[o])
        return s.lab
    @staticmethod
    def key(p, v): return np.asarray(p, np.int64) * 4000003 + np.round(v[:, 0] * 1e6).astype(np.int64) * 7 + np.round(v[:, 1] * 1e6).astype(np.int64) * 1000003

def jaw_open(x_rest, w, deg):
    """head space points with the jaw opened"""
    p, a = makeup.JAW["point"], makeup.JAW["axis"]; M = body.rot(a, deg); return x_rest + w[:, None] * ((x_rest - p) @ M.T + p - x_rest + np.array([0, -makeup.JAW["slide"] * deg, 0]))

def seen_head(s, sel, rays=128):
    """which faces of the head anybody can ever see: looked out from every fourth one past skin, eyeballs and hair cores, with the mouth as modelled and with the jaw wide open. Margins: the hair swings, eyes and jaw turn"""
    i4 = np.nonzero(sel)[0]; i4 = i4[i4 % 4 == 0]; B2H = lambda x: D.head_to(BP, x); hd = s.W[:, IX["Head"]]; jaw = s.h["jaw"].astype(float); see = np.zeros(len(i4)); d = unit(np.random.default_rng(0).normal(size=(rays, 3)))
    ey = np.load(C + "eyes.npz"); ex, et = B2H(ey["co"].astype(float)), ey["tris"]; hr = np.load(C + "hair_lo.npz"); hn = [str(n) for n in hr["names"]]; core = np.isin(hr["part"], [hn.index(n) for n in hn if n.startswith("core")]); ht = hr["tris"][core[hr["tris"]].all(1)]; Tq = s.tri(sel)
    for deg in (0, 14):
        x = np.where((hd > .5)[:, None], B2H(jaw_open(D.head_from(BP, s.x), jaw * hd, deg)), s.x) if deg else s.x
        X = [(x, Tq), (ex, et), (hr["co"].astype(float), ht)]; o = np.cumsum([0] + [len(a) for a, _ in X]); B = kit.BVH(np.concatenate([a for a, _ in X]), np.concatenate([t + k for (_, t), k in zip(X, o)])); c = x[s.q[i4]].mean(1); q = x[s.q[i4]]; nn = unit(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]))
        for v in d: f = nn @ v > .05; see[f] += B.rays(c[f] + nn[f] * .0006, np.tile(v, (f.sum(), 1)), 0, .6)[0] < 0
    from_ = s.c[i4][see > 0]; out = np.zeros(len(s.q), bool); f = np.nonzero(sel)[0]; far = cKDTree(from_).query(s.c[f])[0]; rf = s.rest[s.q[f]].mean(1); scalp = (rf[:, 2] > 1.55) & (rf[:, 1] > -.12) | (rf[:, 1] > -.02); out[f] = (far < np.where(scalp, .016, .0035)) | (s.h["m_mouth"][s.q[f]].mean(1) > .5)
    # single faces deep in a crease look out nowhere either: only whole areas go, or the skin gets pinholes
    from scipy.sparse.csgraph import connected_components
    h = np.nonzero(sel & ~out)[0]; e = np.concatenate([s.q[h][:, [a, (a + 1) % 4]] for a in range(4)]); w = np.tile(np.arange(len(h)), 4); k = np.sort(e, 1); k = k[:, 0].astype(np.int64) * len(s.x) + k[:, 1]; o = np.argsort(k); m = np.nonzero(k[o][1:] == k[o][:-1])[0]; a, b = w[o][m], w[o][m + 1]; _, l = connected_components(sp.coo_matrix((np.ones(len(a)), (a, b)), (len(h), len(h))), directed=False); out[h[np.bincount(l)[l] < 1500]] = True; return out

def skin_piece(s, f, target, imp, cap, seam=.01):
    """slim a chosen set of the finest faces -> points (numbers in the finest body), triangles, base unwrap per corner"""
    T = s.tri(f); u = s.u[f]; U = np.concatenate([u[:, [0, 1, 2]], u[:, [0, 2, 3]]]); pts, inv = np.unique(T, return_inverse=True); wed, uv, tri = wedges(inv.reshape(-1, 3), U); o = slim(s.x[pts], wed, uv, tri, target, imp=imp[pts], cap=cap[pts], seam=seam); o, a, b = mend(s.x[pts], s.n[pts], o, wed); print("    %d slivers looked the wrong way, %d still do" % (a, b)); p, inv = np.unique(wed[o], return_inverse=True); return pts[p], inv.reshape(-1, 3).astype(np.int32), uv[o]

def skin_colour(s, p):
    """rough colours by the masks, for looking at the light mesh only"""
    m = lambda k: ss(s.h["m_" + k][p] / .0015 + .5)[:, None]; w = np.load(C + "d_hands.npz")["m_paint"][p]; k = np.maximum(m("white"), ss(w / .0015 + .5)[:, None]); c = np.array((.32, .21, .15)) * (1 - k) + np.array((.56, .50, .41)) * k
    for n, q in (("diamond", (.014, .064, .068)), ("brow", (.20, .02, .012)), ("cheek", (.20, .02, .012)), ("lip", (.17, .012, .008)), ("nose", (.30, .02, .015))): k = m(n); c = c * (1 - k) + np.array(q) * k
    k = (s.h["m_mouth"][p] > .5)[:, None] * .9; return c * (1 - k) + np.array((.03, .008, .008)) * k

def add_skin(bag, s, name, p, t, uv0, W, prio):
    l = islands(*(lambda w: (w[2], w[1]))(wedges(t, uv0))); X = s.x[p]; sc = np.ones(l.max() + 1); pr = np.zeros(len(t)); k, w = s.labels(); q = s.key(p[t[:, 0]], uv0[:, 0]); j = np.searchsorted(k, q); assert (k[j] == q).all(); nm = []
    for i in range(l.max() + 1): m = l == i; sc[i] = np.sqrt(area3(X, t[m]).sum() / max(area2(uv0[m]).sum(), 1e-12)); g = prio(p[t[m]].ravel()); pr[m] = PRIO[g]; nm.append("%s_%s_%d" % (name, g, i))
    bag.add(name, "skin", X, kit.vertex_normals(X, t), W, t, uv0 * sc[l][:, None, None], np.array(nm)[l], ("flesh",), prio=pr, uv0=uv0, lab=w[j], v_x0=X.copy(), v_rest=s.rest[p], v_col=skin_colour(s, p))

def head(bag, s):
    """face and neck. Points go first to lids, lips, nostrils, nose and brow. The neck ends 9 cm below the ring of the collar, inside the suit"""
    r = s.rest[s.q].mean(1); up = np.array([0, -np.sin(np.radians(36)), np.cos(np.radians(36))]); rg = np.load(C + "ruffle.npz"); mid = rg["co"][rg["lay"] > 2.5].mean(0); hgt = (s.c - mid) @ up; sel = (r[:, 2] > 1.30) & (np.abs(r[:, 0]) < .125) & (hgt > -.095) & (np.linalg.norm((s.c - mid) - hgt[:, None] * up, axis=1) < .150) | (r[:, 2] > 1.435); sel = seen_head(s, sel); h = s.h; hd = s.W[:, IX["Head"]]; o = s.rest
    e = np.min([np.linalg.norm((o - R.EYE * (g, 1, 1)) * (1, .6, 1.25), axis=1) for g in (1, -1)], 0); eye = 1 - ss((e - .016) / .016); mouth = np.maximum(np.clip(h["m_lip"] / .006 + .6, 0, 1) * (h["m_mouth"] < .5), 1 - ss((np.abs(o[:, 2] - 1.500) * 1.3 + np.maximum(np.abs(o[:, 0]) - .036, 0) - .016) / .014)) * (o[:, 1] < -.10); nose = (1 - ss((np.linalg.norm((o - (0, -.150, 1.535)) * (1, .8, .9), axis=1) - .020) / .012)); face = hd * ss((-o[:, 1] - .055) / .05) * (o[:, 2] > 1.44); brow = face * np.exp(-((o[:, 2] - 1.612) / .030) ** 2); ear = h["m_ear"] > .5; bag_ = h["m_mouth"] > .5
    b = bag_[s.q]; k_ = np.unique(s.q[b.any(1) & ~b.all(1)]); k_ = k_[~bag_[k_]]; ends = [s.x[k_[np.argsort(-o[k_, 0] * g)[:12]]].mean(0) for g in (1, -1)]; corner = 1 - ss((np.min([np.linalg.norm(s.x - e_, axis=1) for e_ in ends], 0) - .009) / .010)          # where the lips meet: a thin web that has to stretch when he laughs
    imp = .55 + 1.05 * face + 1.5 * eye + 1.3 * mouth + 1.0 * nose + .5 * brow; imp = np.where(ear, .9, imp); imp = np.where(bag_ & (mouth < .9), .35, imp); imp = np.where(hd < .5, .45, imp); cap = np.where(face > .5, .019, .045); cap = np.where(eye > .4, .008, np.where(mouth > .4, .010, cap)); cap = np.where(bag_, .03, cap); cap = np.where(hd < .5, .045, cap); imp = np.maximum(imp, 4.2 * corner); cap = np.where(corner > .3, .0055, cap)
    # the inner side of the lids and the cavity of the mouth are hardly ever seen: they only have to be there; their rims are what counts
    v = np.stack([o - R.EYE * (g, 1, 1) for g in (1, -1)]); r_ = np.linalg.norm(v, axis=2); k = r_.argmin(0); i_ = np.arange(len(o)); hn = s.n @ BP.R[IX["Head"]]; ball = np.linalg.norm(np.load(C + "eyes.npz")["co"][:, :] * (1, 1, 1) - R.EYE * (np.where(np.load(C + "eyes.npz")["part"] == 0, 1, -1)[:, None] * (1, 0, 0) + (0, 1, 1)), axis=1).max(); inner = (r_[k, i_] < ball * 1.35) & ((unit(v[k, i_]) * hn).sum(1) < -.15); rim = h["m_rim"] > .35
    imp = np.where(inner, .30, imp); cap = np.where(inner, .015, cap); imp = np.where(rim, 3.4, imp); cap = np.where(rim, .0052, cap); deep = bag_ & (cKDTree(o[k_]).query(o)[0] > .004) & (corner < .1); imp = np.where(deep, .15, imp); cap = np.where(deep, .035, cap); behind = inner & (cKDTree(o[rim]).query(o)[0] > .0025); imp = np.where(behind, .15, imp); cap = np.where(behind, .022, cap)
    p, t, u = skin_piece(s, sel, BUDGET["head"], imp, cap, seam=.006); W = jawed(wide(s.W[p]), h["jaw"][p].astype(float)); add_skin(bag, s, "head", p, t, u, W, lambda v: "mouth" if bag_[v].mean() > .5 else "ear" if ear[v].mean() > .5 else "head"); print("  head   %5d tris" % len(t), flush=True)

def hands(bag, s):
    """from the finger tips to a hand's breadth up the sleeve"""
    for sd, g in SIDES:
        a, b = J[sd + "ForeArm"], J[sd + "Hand"]; hn = s.share(sd + "Hand"); arm = hn + s.share(sd + "ForeArm"); u = (s.x - a) @ (b - a) / ((b - a) @ (b - a)); f = (np.where(arm > .9, u, 0)[s.q] > .70).all(1); fin = s.share(*[sd + "Hand" + k for k in ("Index", "Middle", "Ring", "Pinky", "Thumb")]); d = np.load(C + "d_hands.npz"); nail = d["m_nail"]; kn = d["m_knuckle"]
        imp = 1 + .35 * fin + .5 * nail + .25 * kn; imp = np.where(u < .92, .55, imp); cap = np.where(fin > .5, .018, .030); cap = np.where(u < .92, .045, cap); p, t, uv = skin_piece(s, f, BUDGET["hand"], imp, cap, seam=.006); add_skin(bag, s, "hand_" + sd[0].lower(), p, t, uv, twist(s.x[p], wide(s.W[p])), lambda v: "hand"); print("  hand_%s %5d tris" % (sd[0].lower(), len(t)), flush=True)

def shin(bag, s):
    """the skin behind the tear at his left knee: what can be seen through the hole, and 5 cm round it"""
    d = np.load(C + "suit.npz"); X, T = d["co"].astype(float), d["tris"]; b = np.load(C + "boots_lo.npz"); L = s.share("LeftLeg", "LeftUpLeg"); f = (L[s.q].min(1) > .8) & (s.c[:, 2] > .40) & (s.c[:, 2] < .84); i = np.nonzero(f)[0][::16]; B = kit.BVH(np.concatenate([X, b["co"].astype(float)]), np.concatenate([T, b["tris"] + len(X)])); see = np.zeros(len(i))
    for v in unit(np.random.default_rng(1).normal(size=(120, 3)) * (1, 1, .7)): k = s.nn[i] @ v > .05; see[k] += B.rays(s.c[i][k] + s.nn[i][k] * .001, np.tile(v, (k.sum(), 1)), 0, 1.)[0] < 0
    if not (see > 0).any(): print("  shin: nothing to be seen"); return
    g = np.zeros(len(s.q), bool); k = np.nonzero(f)[0]; g[k] = cKDTree(s.c[i][see > 0]).query(s.c[k])[0] < .05; g = np.repeat(g.reshape(-1, 64).mean(1) > .3, 64) if len(g) % 64 == 0 else g; p, t, uv = skin_piece(s, g, BUDGET["shin"], np.ones(len(s.x)), np.full(len(s.x), .06)); add_skin(bag, s, "shin_l", p, t, uv, wide(s.W[p]), lambda v: "shin"); print("  shin_l %5d tris, z %.2f to %.2f" % (len(t), s.x[p, 2].min(), s.x[p, 2].max()), flush=True)

# ---------------------------------------------------------------- hard parts: the light version of their makers, as it is
def hard(bag, name, mat, weigh, prio=None, isl_prio=None):
    d = np.load(C + name + "_lo.npz", allow_pickle=True); x = d["co"].astype(float); x = D.head_to(BP, x) if name == "eyes" else x; nm = [str(q) for q in d["names"]]; il = [str(q) for q in d["islands"]]; pt = d["part"][d["tris"][:, 0]]; W0 = wide(d["W"].astype(float)); n = 0
    for i, q in enumerate(nm):
        f = pt == i; t = d["tris"][f]; v = np.unique(t); W = W0.copy(); W[v] = weigh(q, x[v], W0[v], {k: d[k][v] for k in ("jaw", "along") if k in d.files}, d); pr = np.array([(isl_prio or (lambda k: prio))(il[k]) for k in d["isl"][f]]); m = kit.vertex_normals(x, t); bag.add(q, mat, x, m, W, t, d["uv"][f].astype(float), np.array(["%s:%s" % (name, il[k]) for k in d["isl"][f]]), (name, q), prio=pr, v_col=flat_col(q, d["col"].astype(float))); n += len(t)
    n += sum(lid(p) for p in bag.p if name == "boots" and p["name"].endswith("upper"))
    print("  %-6s %5d tris in %d parts" % (name, n, len(nm)), flush=True)
def lid(p, sink=.035):
    """the inner wall of a boot ends a hand below its mouth and one looked through the empty shaft: a flat cone closes it round the sock. It has no texture of its own: its corners lie inside the wall triangles beside it, so it is as dark as they are. p["lid"] marks it, the painter leaves it out"""
    x, t = p["x"], p["t"]; w = np.unique(x.round(6), axis=0, return_inverse=True)[1].ravel(); E = {(w[a[k]], w[a[(k + 1) % 3]]): (i, k) for i, a in enumerate(t) for k in range(3)}; op = [(i, k) for (a, b), (i, k) in E.items() if (b, a) not in E]; z = np.array([x[t[i]].mean(0)[2] for i, _ in op]); op = [o for o, q in zip(op, z) if .20 < q < .34]; k_ = [t[i, k] for i, k in op]; c = x[k_].mean(0) - (0, 0, sink); n = len(x)
    p["x"] = np.r_[x, c[None]]; p["n"] = np.r_[p["n"], [[0, 0, 1.]]]; W = p["W"][k_].mean(0, keepdims=True); p["W"] = np.r_[p["W"], limit(W)]; p["col"] = np.r_[p["col"], p["col"][k_].mean(0, keepdims=True)]; T = []; U = []
    for i, k in op: a, b = t[i, k], t[i, (k + 1) % 3]; u = p["uv"][i]; m = (u[k] + u[(k + 1) % 3]) / 2; T.append((b, a, n)); U.append((u[(k + 1) % 3], u[k], m + .2 * (u[(k + 2) % 3] - m)))
    i = np.array([i for i, _ in op]); p["lid"] = np.r_[np.zeros(len(t), bool), np.ones(len(T), bool)]; p["t"] = np.r_[t, np.array(T, np.int32)]; p["uv"] = np.r_[p["uv"], U]; p["isl"] = np.r_[p["isl"], p["isl"][i]]; p["prio"] = np.r_[p["prio"], p["prio"][i]]; return len(T)
def untextured(p):
    """triangles that only close a hole and borrow the texture of their neighbours: no place in the atlas, no texels in the bake"""
    m = np.zeros(len(p["t"]), bool)
    for k in ("lid", "cap"): m |= p.get(k, m)
    return m
def filled(x):
    """triangles over a closed rim of points with the least area"""
    n = len(x); A = np.zeros((n, n)); B = np.zeros((n, n), int)
    for w in range(2, n):
        for i in range(n - w): j = i + w; k = np.arange(i + 1, j); a = A[i, k] + A[k, j] + .5 * np.linalg.norm(np.cross(x[k] - x[i], x[j] - x[i]), axis=1); B[i, j] = k[a.argmin()]; A[i, j] = a.min()
    T = []; q = [(0, n - 1)]
    while q:
        i, j = q.pop()
        if j - i > 1: k = B[i, j]; T.append((i, k, j)); q += [(i, k), (k, j)]
    return T
def caps(ps, of=("hair", "laces", "poms"), least=.01):
    """locks of hair, laces, bows and pompoms are tubes and half tubes, open where they lie on something. Where one can look into such an opening it is closed. Only corners that exist already, so nothing in the atlas changes. p["cap"] marks them"""
    o = np.cumsum([0] + [len(p["x"]) for p in ps]); see = kit.BVH(np.concatenate([p["x"] for p in ps]), np.concatenate([p["t"] + a for p, a in zip(ps, o)]).astype(np.int32)); g = np.random.default_rng(1).normal(size=(96, 3)); g = unit(g); made = {}
    for p in ps:
        if p["src"][0] not in of or "core" in p["name"]: continue
        x, t = p["x"], p["t"]; w = np.unique(x.round(6), axis=0, return_inverse=True)[1].ravel(); E = {(w[a[k]], w[a[(k + 1) % 3]]): (i, k) for i, a in enumerate(t) for k in range(3)}; nx = {b: (a, o_) for (a, b), o_ in E.items() if (b, a) not in E}; T = []; I = []; K = []
        while nx:
            a0 = next(iter(nx)); L = []; a = a0
            while a in nx: b, o_ = nx.pop(a); L.append((o_[0], (o_[1] + 1) % 3)); a = b          # backwards round the rim, so that the new triangles look outwards
            if a != a0 or len(L) < 3: continue
            v = np.array([t[i, k] for i, k in L]); f = np.array(filled(x[v])); n = np.cross(x[v[f[:, 1]]] - x[v[f[:, 0]]], x[v[f[:, 2]]] - x[v[f[:, 0]]]); s = np.linalg.norm(n, axis=1) > 1e-9; n = unit(n[s].sum(0)); c = x[v[f[s]]].mean(1); d = g[g @ n > .05]; r = see.rays(np.repeat(c + n * 4e-4, len(d), 0), np.tile(d, (len(c), 1)), 0, 3.)[0]
            if (r < 0).mean() < least: continue
            T += v[f].tolist(); I += [[L[q] for q in a] for a in f]; s = p["src"][0]; made[s] = made.get(s, 0) + len(f)
        old = {tuple(sorted(a)) for a in t.tolist()}; k = [j for j, a in enumerate(T) if tuple(sorted(a)) not in old]; made[p["src"][0]] = made.get(p["src"][0], 0) - len(T) + len(k); T, I = [T[j] for j in k], [I[j] for j in k]          # a lid on the back of a triangle that is there already: the FBX reader throws such twins out
        if not T: continue
        i = np.array([a[0][0] for a in I]); at = np.array([[q for q in a] for a in I]); p["cap"] = np.r_[np.zeros(len(t), bool), np.ones(len(T), bool)]; p["t"] = np.r_[t, np.array(T, np.int32)]
        for k in ("uv", "auv"):
            if k in p: p[k] = np.r_[p[k], p[k][at[..., 0], at[..., 1]]]
        for k in ("isl", "prio"): p[k] = np.r_[p[k], p[k][i]]
        if "lid" in p: p["lid"] = np.r_[p["lid"], np.zeros(len(T), bool)]
    print("  caps   %5d tris %s" % (sum(made.values()), made), flush=True)
def tufted(ps, share=.60):
    """locks that take the light as single sticks look like wood splinters and flicker. They take it as the tuft they grow from: most of every normal is that of the melted volume under them"""
    import hair as Hr; H = Hr.Head(); V = Hr.Volume(H, {k: Hr.Mass(k, H, v) for k, v in Hr.MASSES.items()})
    for p in ps:
        if p["src"][0] == "hair" and "core" not in p["name"]: p["n"] = unit((1 - share) * p["n"] + share * V.n(p["x"]))
def flat_col(n, c):
    """boots, laces and pompoms carry no colours in their light version"""
    q = {"boot_l": (.034, .066, .100), "boot_r": (.17, .028, .018), "lace_": (.40, .225, .030), "pom_": (.24, .022, .014)}; k = next((k for k in q if n.startswith(k)), None); return c if k is None or n.endswith("sole") else np.tile(np.array(q[k]), (len(c), 1))
def one(n): return (np.arange(NB) == NX[n]).astype(float)
def even(W): return np.repeat(limit(W.mean(0, keepdims=True)), len(W), 0)

def eye_w(q, x, W, a, d): return np.repeat(one("Eye" + q[-1])[None], len(x), 0)
def teeth_w(q, x, W, a, d): return jawed(np.repeat(one(P_ + "Head")[None], len(x), 0), a["jaw"].astype(float))
def tuft_chain(c):
    b = ["%s_%d" % (c, k) for k in (1, 2)]; return b, np.array([R.HEADS[NX[b[0]]], R.HEADS[NX[b[1]]], R.TAILS[NX[b[1]]]])
def tuft_w(c, x):
    """how far a place in a tuft follows the head, the first and the second bone of its chain: by the way along the chain"""
    b, p = tuft_chain(c); d = p[2] - p[0]; u = (x - p[0]) @ d / (d @ d); v = (p[1] - p[0]) @ d / (d @ d); m = ss((u + .10) / .45); q = ss((u - v + .22) / .44); return one(P_ + "Head")[None] * (1 - m)[:, None] + m[:, None] * ((1 - q)[:, None] * one(b[0]) + q[:, None] * one(b[1]))
def hair_w(q, x, W, a, d):
    """every lock is stiff: one set of weights, taken where most of it lies. The dark cores bend"""
    i = [str(n) for n in d["names"]].index(q); k = str(d["tuft"][i])
    if k == "C": g = [tuft_w("HairL", x), tuft_w("HairR", x)]; s = ss((x[:, 0] + .05) / .10)[:, None]; return g[0] * s + g[1] * (1 - s)
    if k == "T": return tuft_w("HairTop", x)
    c = (d["root"][i] * .45 + d["tip"][i] * .55)[None].astype(float); t = {"L": "HairL", "R": "HairR"}.get(k); t = t or ("HairTop" if abs(c[0, 0]) < .05 and c[0, 2] > J["Head"][2] + .20 else None)
    if t: return np.repeat(tuft_w(t, c), len(x), 0)
    s = float(ss((c[0, 0] + .05) / .10)); return np.repeat(tuft_w("HairL", c) * s + tuft_w("HairR", c) * (1 - s), len(x), 0)
def boots_w(q, x, W, a, d): return W
def pom_w(q, x, W, a, d):
    """one set a pompom, from the suit under it; the share of the bone that carries most of it goes over to the pompom's own bone, which hangs on that one"""
    b = "Pom" + "ABC"[int(q[4])] + "_1"; W = even(W); j = R.PARENT[NX[b]]; w = W[0].copy(); w[NX[b]] = w[j]; w[j] = 0; return np.repeat(w[None], len(x), 0)

def mallet(bag):
    """in his right fist, where the bone Mallet holds it in the bind pose"""
    import hold
    d = np.load(C + "mallet_lo.npz"); import mallet as Ma; n = n0 = 0
    for p in Ma.build("lo"): l = p["co"].astype(float); x = hold.BIND_C + l @ hold.BIND_R.T; t = p["tris"]; m = p["n"] @ hold.BIND_R.T if "n" in p else kit.vertex_normals(x, t); bag.add(p["name"], "props", x, m, np.repeat(one("Mallet")[None], len(x), 0), t, p["uv"].astype(float), np.array(["mallet:%s" % i for i in p["isl"]]), ("mallet", p["name"]), prio=np.full(len(t), PRIO["mallet"]), v_loc=l, v_col=d["col"][n0:n0 + len(l)].astype(float)); n0 += len(l); n += len(t)
    assert n == len(d["tris"]); print("  mallet %5d tris" % n, flush=True)

# ---------------------------------------------------------------- cloth
def cloth(bag, name, target, weigh, imp=None, cap=None, smooth=None, seam=.06, after=None, keep=None):
    d = np.load(C + name + ".npz"); x = d["co"].astype(float); W = weigh(x, twist(x, wide(d["W"].astype(float))), d); W = W if smooth is None else spread(x, d["tris"], W, smooth(x, d), slit(x, d) if name == "suit" else None); bag.fine = {**getattr(bag, "fine", {}), name: (x, d["tris"], W)}; wid = d["wid"]; g = lambda f, z: None if f is None else f(x, d) if callable(f) else np.full(len(x), z if f is None else f)
    o = slim(x, wid.astype(np.int32), d["uv"], d["ptri"], target, imp=g(imp, 1.), cap=g(cap, .12), seam=seam, flat=3e-5, keep=None if keep is None else keep(x, d)); o, a, b = mend(x, kit.vertex_normals(x, d["tris"]), o, wid); p, inv = np.unique(wid[o], return_inverse=True); t = inv.reshape(-1, 3).astype(np.int32); X = x[p]; X = X if after is None else after(X, t, d); nm = [str(n) for n in d["names"]]
    bag.add(name, "cloth", X, kit.vertex_normals(X, t), W[p], t, d["uv"][o], np.array(["%s/%s" % (name, nm[i]) for i in d["pid"][o[:, 0]]]), ("cloth", name), lab=d["pid"][o[:, 0]], prio=np.full(len(t), PRIO[name]), v_col=d["col"][p].astype(float)); print("  %-7s%5d tris, wrong way %d -> %d" % (name, len(t), a, b), flush=True)
def of(d, *k): nm = [str(n) for n in d["names"]]; m = np.zeros(len(d["co"]), bool); m[d["wid"][np.isin(d["pid"], [i for i, n in enumerate(nm) if n.startswith(k)])]] = True; return m
def rim_of(d, tag="rim"):
    m = np.zeros(len(d["co"]), bool)
    for k in d.files:
        if k.startswith("edge|") and k.endswith("|" + tag): m[d["wid"][d[k]]] = True
    return m

def suit_imp(x, d):
    """points go to the hems, the bag above them, elbows, knees and shoulders; under the collar nobody looks"""
    j = np.maximum(near_joint(x, ("LeftForeArm", "RightForeArm"), .13), near_joint(x, ("LeftLeg", "RightLeg"), .17)); fr = of(d, "frill", "band"); i = 1 + .25 * j + .35 * ss((.62 - x[:, 2]) / .12); i = np.where(fr, 1.6, i); r = np.load(C + "ruffle.npz"); e = cKDTree(r["co"][r["lay"] < .5][::5]).query(x)[0]; return np.where((e < .035) & (x[:, 2] > 1.60) & (np.hypot(x[:, 0], x[:, 1] + .127) < .22) | of(d, "neck"), .5, i)
def suit_cap(x, d): j = np.maximum(near_joint(x, ("LeftForeArm", "RightForeArm", "LeftArm", "RightArm"), .13), near_joint(x, ("LeftLeg", "RightLeg"), .17)); gr = np.exp(-(np.linalg.norm((x - (0, 0, 1.10)) * (1, .8, 1), axis=1) / .15) ** 2); return np.where(of(d, "frill"), .05, .115 - .05 * np.maximum(j, gr))
def slit(x, d):
    """the two lips of the slit at the armpit: pairs of rim points of one short open edge that lie face to face, not side by side"""
    t = d["tris"]; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); e, k = np.unique(e, axis=0, return_counts=True); e = e[k == 1]; from scipy.sparse.csgraph import connected_components, shortest_path; v, i = np.unique(e, return_inverse=True); i = i.reshape(-1, 2); A = sp.coo_matrix((np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1), (i[:, 0], i[:, 1])), (len(v), len(v))).tocsr(); l = connected_components(A, directed=False)[1]; out = []
    for q in range(l.max() + 1):
        c = np.nonzero(l == q)[0]; p = x[v[c]]
        if len(c) < 6 or np.ptp(p, axis=0).max() > .14 or p[:, 2].min() < 1.2: continue
        P = shortest_path(A[c][:, c], directed=False); g = np.linalg.norm(p[:, None] - p[None], axis=2); g = np.where(P > 2.5 * g + .012, g, 9.); j = g.argmin(1); m = g[np.arange(len(c)), j] < .045; out.append(np.c_[v[c[m]], v[c[j[m]]]])
    print("  suit: %d slits, %d pairs sewn" % (len(out), sum(map(len, out)))); return np.concatenate(out) if out else None
def under_collar(X, t, d, deep=.026):
    """the suit lies lower where only the collar is seen: chin, fists and handle press the collar down in the clips, and the chest came up through it. There is no skin below to mind"""
    r = np.load(C + "ruffle.npz"); B = kit.BVH(r["co"].astype(float), r["tris"].astype(np.int32)); n = kit.vertex_normals(X, t); up = np.array((0, -.30, .954)); hit = np.zeros(len(X)); out = np.zeros(len(X)); near = (X[:, 2] > 1.45) & (np.hypot(X[:, 0], X[:, 1] + .1) < .34)
    for v in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)): h = B.rays(X - n * .002, np.repeat(unit(up + .35 * np.array((*v, 0)))[None], len(X), 0), 0, .12); k = (h[0] >= 0) & near; hit += k; out[k] = np.maximum(out[k], r["out"][r["tris"][h[0][k]]].min(1))
    c = (hit >= 3) * ss((1.02 - out) / .28); L = mean_of(t, len(X))
    for _ in range(2): c = np.minimum(c, .5 * c + .5 * (L @ c))
    print("  suit: %d points sunk under the collar" % (c > .3).sum()); return X - (.5 * n + .5 * up) * (c * deep)[:, None]
def suit_reach(x, d):
    """how far the weights of the suit blend, metres"""
    k = near_joint(x, ("LeftLeg", "RightLeg"), .24); e = near_joint(x, ("LeftForeArm", "RightForeArm", "LeftArm", "RightArm"), .17); g = np.exp(-(np.linalg.norm((x - (0, 0, .98)) * (.8, .7, .8), axis=1) / .30) ** 2); f = np.exp(-(np.linalg.norm((np.c_[np.abs(x[:, 0]), 0 * x[:, 1], x[:, 2]] - (.22, 0, 1.48)) * (1, 1, .7), axis=1) / .13) ** 2); return np.where(of(d, "frill", "band"), .010, .015 + np.maximum.reduce([.065 * k, .060 * e, .160 * g, .090 * f]) * ss((x[:, 2] - .40) / .12))
def on_suit(bag, x, W):
    """a patch and its threads move as the cloth they are sewn to: weights of the suit at the nearest place"""
    if "suit" not in getattr(bag, "fine", {}): return hem_w(x, W)
    X, T, V = bag.fine["suit"]; i, q = nearest(X, T, x); return (V[T[i]] * q[:, :, None]).sum(1)
def nearest(X, T, x):
    """triangle and corner shares of the nearest place on a mesh"""
    i, p = kit.BVH(X, T).closest(x)[:2]; a, b, c = (X[T[i, k]] for k in range(3)); 
    if p.shape[1] == 2: return i, np.c_[1 - p.sum(1), p]
    n = np.cross(b - a, c - a); d = np.maximum((n * n).sum(1), 1e-20); u = (np.cross(b - p, c - p) * n).sum(1) / d; v = (np.cross(c - p, a - p) * n).sum(1) / d; q = np.clip(np.c_[u, v, 1 - u - v], 0, 1); return i, q / q.sum(1, keepdims=True)
def cuff_w(x, W):
    """the band of a cuff goes half with the forearm and half with the hand, the frill below the wrist all with the hand: held by the forearm, the back of the hand came through it at every bend, and with a narrower blend the cuff wrung like a sweet wrapper"""
    o = np.zeros_like(W)
    for g, (s, _) in zip((1, -1), SIDES): h, f = J[s + "Hand"], J[s + "ForeArm"]; q = x[:, 0] * J[s + "Hand"][0] > 0; k = .5 + .5 * ss(((x - h) @ unit(h - f) + .05) / .10); o[q, NX[P_ + s + "Hand"]] = k[q]; o[q, NX[s + "ForeArmTwist"]] = 1 - k[q]
    return o
def ruffle_imp(x, d): return .75 + .55 * ss((d["out"] - .3) / .5) + .10 * (d["lay"] == 2)
def cuff_imp(x, d): return .8 + .5 * ss((d["out"] - .3) / .5)

def tuck(X, t, d):
    """the socks go in a little, so that they stay clear of trouser band and boot now that all three have few points: the band's inner side is the limit"""
    s = np.load(C + "suit.npz"); a = s["co"].astype(float); m = a[:, 2] < .60; f = s["tris"][m[s["tris"]].all(1)]; b = np.load(C + "boots_lo.npz"); X = X.copy()
    for g, sd in ((1, "Left"), (-1, "Right")):
        i = np.nonzero(X[:, 0] * g > 0)[0]; k, q = J[sd + "Leg"], J[sd + "Foot"]; u = (X[i] - k) @ (q - k) / ((q - k) @ (q - k)); c = k + u[:, None] * (q - k); v = X[i] - c; r = np.linalg.norm(v, axis=1); v = v / r[:, None]; lim = np.full(len(i), 9.)
        for B in (kit.BVH(a, f), kit.BVH(b["co"].astype(float), b["tris"])):
            for w in (-.018, 0, .018): h = B.rays(c + np.array((0, 0, w)), v, .02, .20); lim = np.where(h[0] >= 0, np.minimum(lim, h[2]), lim)
        X[i] = c + v * np.minimum(r - .004, np.maximum(lim - .006, .030))[:, None]
    return X

class Bag:
    def __init__(s): s.p = []
    def add(s, name, mat, x, n, W, t, uv, isl, src, **meta):
        t = np.asarray(t, np.int32); u, inv = np.unique(t, return_inverse=True); s.p.append(dict(name=name, mat=mat, x=np.asarray(x, float)[u], n=unit(np.asarray(n, float)[u]), W=limit(W[u]), t=inv.reshape(-1, 3).astype(np.int32), uv=np.asarray(uv, float), isl=np.asarray(isl), src=src, **{k.replace("v_", "", 1) if k[:2] == "v_" else k: (v[u] if k[:2] == "v_" else v) for k, v in meta.items()}))
    def tris(s, mat=None): return sum(len(p["t"]) for p in s.p if mat in (None, p["mat"]))

def split_count(p):
    """points after cuts in the texture: what Unity counts"""
    k = np.c_[p["t"].ravel(), np.round(p["auv"].reshape(-1, 2) * 1e6).astype(np.int64)]; return len(np.unique(k, axis=0))

def packed(bag, quick, tag=""):
    for mat in MATS:
        ps = [p for p in bag.p if p["mat"] == mat]; tr = {}
        if not ps: continue
        for p in ps:
            for q in np.unique(p["isl"]):
                m = (p["isl"] == q) & ~p.get("cap", np.zeros(len(p["t"]), bool)); v = p["uv"][m] * p["prio"][m][:, None, None]
                tr[str(q)] = np.concatenate([tr[str(q)], v]) if str(q) in tr else v          # an island that several parts share is packed once, in the shape of all of them together
        names = sorted(tr); I = [tr[n] for n in names]; sig = [(n, len(i), round(float(np.abs(i).sum()), 5)) for n, i in zip(names, I)]; f = C + "pack_%s%s.pkl" % (mat, tag); old = pickle.load(open(f, "rb")) if os.path.exists(f) else None
        if old and old[0] == [sig, quick]: s, M, fill = old[1:]
        else: s, M, fill = pack.pack(I, G=256 if quick else 512, steps=4 if quick else 7); pickle.dump(([sig, quick], s, M, fill), open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
        print("  %s atlas: %d islands, fill %.2f, %.2f mm a texel at density 1 and 2048" % (mat, len(names), fill, 1e3 / s / 2048), flush=True); M = dict(zip(names, M)); bag.scale = getattr(bag, "scale", {}); bag.scale[mat] = 1e3 / s / 2048
        for p in ps:
            p["auv"] = np.zeros_like(p["uv"])
            for q in np.unique(p["isl"]): m = p["isl"] == q; p["auv"][m] = pack.apply(M[str(q)], (p["uv"][m] * p["prio"][m][:, None, None]).reshape(-1, 2)).reshape(-1, 3, 2)

def build(only=None, say=True):
    bag = Bag(); want = lambda n: only is None or n in only
    if want("head") or want("hands") or want("shin"): s = Skin(); [f(bag, s) for n, f in (("head", head), ("hands", hands), ("shin", shin)) if want(n)]
    if want("eyes"): hard(bag, "eyes", "skin", eye_w, PRIO["eye"])
    if want("teeth"): hard(bag, "teeth", "skin", teeth_w, PRIO["teeth"])
    if want("hair"): hard(bag, "hair", "skin", hair_w, PRIO["hair"])
    if want("suit"): cloth(bag, "suit", BUDGET["suit"], lambda x, W, d: hem_w(x, W), suit_imp, suit_cap, suit_reach, after=under_collar)
    if want("patches"): cloth(bag, "patches", BUDGET["patches"], lambda x, W, d: on_suit(bag, x, W), cap=.06, seam=.03)
    if want("ruffle"): cloth(bag, "ruffle", BUDGET["ruffle"], lambda x, W, d: R.column_weights(*R.lie(d, x)), ruffle_imp, .07, lambda x, d: np.full(len(x), .006))
    if want("cuffs"): cloth(bag, "cuffs", BUDGET["cuffs"], lambda x, W, d: cuff_w(x, W), cuff_imp, .05)
    if want("socks"): cloth(bag, "socks", BUDGET["socks"], lambda x, W, d: W, cap=.07, after=tuck)
    if want("boots"): hard(bag, "boots", "props", boots_w, isl_prio=lambda k: PRIO["under"] if k.endswith("under") else PRIO["boots"])
    if want("laces"): hard(bag, "laces", "props", boots_w, PRIO["laces"])
    if want("poms"): hard(bag, "poms", "props", pom_w, PRIO["poms"])
    if want("mallet"): mallet(bag)
    if only is None: caps(bag.p)
    if want("hair"): tufted(bag.p)
    return bag

def table(name="game", per=4):
    """what each part costs and how far it is from the sculpt: triangles, points after cuts, mm per texel at 2048 (median, on the body), distance of the light surface (per samples a triangle) to the fine one, mm"""
    G = pickle.load(open(C + name + ".pkl", "rb")); g = np.random.default_rng(0); grp = {}; F = {}
    for p in G["parts"]: grp.setdefault(p["src"][0] if p["src"][0] not in ("cloth", "flesh") else p["name"], []).append(p)
    def fine(k, p):
        if p["src"][0] == "flesh":
            if "flesh" not in F: s = Skin(); F["flesh"] = kit.BVH(s.x, s.tri(np.ones(len(s.q), bool)))
            return F["flesh"]
        if k not in F:
            F.clear() if len(F) > 3 else None
            if k == "mallet": import mallet as Ma; h = Ma.build("hi"); n = np.cumsum([0] + [len(q["co"]) for q in h]); F[k] = kit.BVH(np.concatenate([q["co"] for q in h]).astype(float), np.concatenate([q["tris"] + o for q, o in zip(h, n)]).astype(np.int32))
            else: d = np.load(C + k + ".npz", allow_pickle=True); x = d["co"].astype(float); F[k] = kit.BVH(D.head_to(BP, x) if k == "eyes" else x, d["tris"].astype(np.int32))
        return F[k]
    tot = np.zeros(3, int); print("%-8s %6s %7s %6s %9s %7s %7s" % ("part", "tris", "points", "split", "mm/texel", "95%", "max"))
    for k, ps in grp.items():
        dd = []; tx = []
        for p in ps:
            x = p.get("loc", p.get("x0", p["x"])); t = p["t"][~untextured(p)]; u = g.random((len(t), per, 2)); f = u.sum(2) > 1; u[f] = 1 - u[f]; a, b, c = (x[t[:, i]] for i in range(3)); q = (a[:, None] + u[..., :1] * (b - a)[:, None] + u[..., 1:] * (c - a)[:, None]).reshape(-1, 3); dd.append(fine(k, p).closest(q)[2])
            if "auv" in p: A, B = area3(p["x"], p["t"]), area2(p["auv"]) * 2048 ** 2; q = B > .5; tx.append(np.sqrt(A[q] / B[q]))
        dd = np.concatenate(dd) * 1e3; n = np.array([sum(len(p["t"]) for p in ps), sum(len(p["x"]) for p in ps), sum(split_count(p) for p in ps) if tx else 0]); tot += n; print("%-8s %6d %7d %6d %9.2f %7.2f %7.2f" % (k, *n, 1e3 * np.median(np.concatenate(tx)) if tx else 0, np.percentile(dd, 95), dd.max()), flush=True)
    print("%-8s %6d %7d %6d" % ("all", *tot))
if __name__ == "__main__" and "table" in sys.argv: table(*[a for a in sys.argv[2:] if a[:2] != "--"])
elif __name__ == "__main__":
    t0 = time.time(); o = dict((a[2:].split("=", 1) + ["1"])[:2] for a in sys.argv[1:] if a.startswith("--")); bag = build(o["only"].split(",") if "only" in o else None); out = C + o.get("out", "game") + ".pkl"
    print("total %d tris (%s), %d points, %.0fs" % (bag.tris(), ", ".join("%d %s" % (bag.tris(m), m) for m in MATS), sum(len(p["x"]) for p in bag.p), time.time() - t0), flush=True)
    if "geo" not in o: packed(bag, "quick" in o, "" if out.endswith("/game.pkl") else "_try"); print("  %d vertices after splits" % sum(split_count(p) for p in bag.p))
    pickle.dump(dict(parts=bag.p, bones=R.BONES, chains=R.CHAINS, texel=getattr(bag, "scale", None)), open(out + ".tmp", "wb")); os.replace(out + ".tmp", out); print("done %.0fs" % (time.time() - t0))
