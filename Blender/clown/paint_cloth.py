"""The Clown's suit, patches, ruff with cuffs, and socks: an old hand-sewn cotton costume, worn for years and never washed.

Every mark has a cause and a place. Two kinds of place are used: the flat cloth (print, dye, weave, seams, creases: bent, gathered and cut like the cloth itself) and the bind pose
(what happened to him while he wore it: mud from the floor up, sweat, grease from his hands, dust from above). Folds, seams, hems and tears are read from the sewn cloth (cache/<garment>.npz, class Cloth).
Dirt is gathered first, as two fields that know nothing of the print: S = how much has soaked in, E = the dried edges of wet places. foul() then stains every dye in its own way, so that one stain runs across
red, yellow and blue with one shape: yellow goes brown, red goes deep, blue goes slate. The dirt is gathered in few large places with clean print between them. What lies ON the cloth (mud, dust, face paint) covers it afterwards.
under() lays the contact darkness into the colour and keeps everything but the deepest places over the brightness where the level's picture turns black.
Every stain is dry yellow-brown, grey-brown or grey. Nothing here is red but the dye."""
from paint import *
from scipy.spatial import cKDTree
import scipy.sparse as sp
import kit, prints, design
from surf import adjacency
J = design.J; g3 = lambda x, s: np.exp(-(np.asarray(x) / s) ** 2); cov = lambda d, mm: np.clip(d / mm + .5, 0, 1); A3 = lambda *a: np.array(a, float); LUM = A3(.2126, .7152, .0722)
RAW = A3(.36, .285, .185); THREAD = A3(.31, .245, .15); DUST = A3(.25, .22, .175); SLATE, RUST = A3(.064, .061, .054), A3(.098, .0305, .0145)          # bare cotton, sewing thread, dust, and what dirt makes of blue and of red
CLAY, CAKE = A3(.142, .116, .074), A3(.084, .066, .041)          # mud dried thin and pale / thick
DYE = {0: (.205, .0245, .0150), 1: (.430, .247, .046), 2: (.031, .067, .116), 3: (.425, .244, .046)}; FADE = {0: (.262, .050, .033), 1: (.47, .300, .085), 2: (.063, .112, .162), 3: (.46, .295, .085)}

# ---------------------------------------------------------------- what the sewn cloth knows about itself
class Edges:
    """distance on the flat cloth to a set of its edges, the place along them, and which one it is"""
    def __init__(s, uv, pid, sets):
        Q, T, L, I = [], [], [], []
        for j, k in enumerate(sets):
            p = uv[k]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; a = np.arange(0, l[-1], .001) + .0005; i = np.clip(np.searchsorted(l, a) - 1, 0, len(l) - 2); d = p[i + 1] - p[i]; n = np.maximum(l[i + 1] - l[i], 1e-9); Q.append(np.c_[p[i] + d * ((a - l[i]) / n)[:, None], np.full(len(a), pid[k[0]] * 10.)]); T.append(d / n[:, None]); L.append(a + 7.31 * j); I.append(np.full(len(a), j))
        s.Q, s.T, s.L, s.I = (np.concatenate(v) for v in (Q, T, L, I)); s.K = cKDTree(s.Q)
    def __call__(s, uv, pid, reach=.09):
        r, i = s.K.query(np.c_[uv, pid * 10.], distance_upper_bound=reach); ok = np.isfinite(r); i = np.where(ok, i, 0); e = uv - s.Q[i, :2]; al = (e * s.T[i]).sum(1); d = np.where(np.abs(al) > .0008, r, np.abs(e[:, 0] * s.T[i, 1] - e[:, 1] * s.T[i, 0])); return np.where(ok, d, reach), np.where(ok, s.L[i] + al, 0.), np.where(ok, s.I[i], -1)

class Cloth:
    """one garment: relief over its own mean course at three widths (metres, + = ridge; whole over the seams, unlike the baked k2), its extra fields, its seams and open edges"""
    def __init__(s, name, widths=(.016, .045, .11), extra=()):
        f = np.load(bake.C + name + ".npz"); s.names = [str(n) for n in f["names"]]; s.co, s.t, s.uv, s.pt, s.pid = f["co"].astype(float), f["tris"], f["uv"].astype(float), f["ptri"], f["pid"].astype(int); s.B = kit.BVH(np.c_[s.uv, s.pid * 10.], s.pt); s.edge = {k[5:]: f[k] for k in f.files if k.startswith("edge|")}; n = unit(kit.vertex_normals(s.co, s.t))
        A, _ = adjacency(s.t, len(s.co)); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; h = np.median(np.linalg.norm(s.co[s.t[:, 0]] - s.co[s.t[:, 1]], axis=1)); x = s.co.copy(); done = 0; V = []
        for w in widths:
            k = max(int(round(3 * (w / h) ** 2)), 1)
            for _ in range(k - done): x = .5 * x + .5 * (D @ x)
            done = k; V.append(((s.co - x) * n).sum(1) / w)
        y = np.stack(V, 1)
        for _ in range(int(round(2 * (.006 / h) ** 2)) + 1): y = .5 * y + .5 * (D @ y)
        s.V = np.c_[y, np.stack([f[k].astype(float) for k in extra], 1)] if extra else y; s.E = {}
    def near(s, key, pick, X, reach=.09):
        """pick(piece, edge) -> bool: which edges"""
        if key not in s.E: s.E[key] = Edges(s.uv, s.pid, [v for k, v in sorted(s.edge.items()) if pick(*k.split("|"))])
        return s.E[key](X["uv"], X["pid"], reach)
    def rim(s, pre, X, reach=.09):
        """distance to the outline of the small pieces whose name starts with pre: of the GAME mesh, which cuts their corners"""
        if ("rim", pre) not in s.E:
            import pickle; p = next(p for p in pickle.load(open(bake.C + "game.pkl", "rb"))["parts"] if p["name"] == "patches"); U, S, I = [], [], []
            for i in np.unique(p["lab"]):
                if not s.names[int(i)].startswith(pre): continue
                k = p["lab"] == i; t = p["t"][k]; w = p["uv"][k]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); v = np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]); _, j, c = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True); e, v = e[j[c == 1]], v[j[c == 1]]; nx = {int(a): (int(b), x) for (a, b), x in zip(e, v)}
                while nx:
                    a, (b, x) = nx.popitem(); q = [x[0], x[1]]
                    while b in nx: b, x = nx.pop(b); q.append(x[1])
                    S.append(np.arange(len(q)) + sum(len(u) for u in U)); U.append(np.array(q, float)); I.append(np.full(len(q), int(i)))
            s.E["rim", pre] = Edges(np.concatenate(U), np.concatenate(I), S); s.E["rim", pre].poly = U[0]
        return s.E["rim", pre](X["uv"], X["pid"], reach)
    def look(s, X): t, b, _ = s.B.closest(np.c_[X["uv"], X["pid"] * 10.]); return np.einsum("nk,nkj->nj", b, s.V[s.t[t]]).T
_C = {}
def cloth(name, **k):
    if name not in _C: _C[name] = Cloth(name, **k)
    return _C[name]

# ---------------------------------------------------------------- cloth as a material
def lay(X, k=.61): return np.c_[X["uv"], X["pid"] * k]          # the flat cloth as a space for noise: every piece is another length of cloth
def filt(c, T, k): return c * np.exp(np.log(T) * np.clip(k, 0, 3)[:, None])          # soaked in: takes light away, keeps the print
def ridged(p, oct=2, seed=0): return 1 - np.abs(fbm(p, oct, seed)) * 3.2          # 1 on thin wandering lines, below 0 between them
def nap(P): return .6 * noise3(P @ TURN[1] * 430, 75) + .4 * noise3(P @ TURN[2] * 210, 76)          # the hairs of the cloth: dirt sits between them, never as a smooth mist
def weave(q, mm, per=.0056, seed=0):
    """coarse cotton. The threads themselves are finer than a texel can say, so the grid is only a breath of it, coming and going (first value); what one sees of such cloth are slubs, long uneven yarns, more of them along than across (second). -1..1"""
    w = q[:, :2] + .0011 * np.stack([noise3(np.c_[q[:, :2] * 26, q[:, 2] + 3 * k], seed + k) for k in (0, 1)], 1); a, b = w.T * 2 * np.pi / per; n = lambda f, g, s: noise3(np.c_[w[:, 0] * f, w[:, 1] * g, q[:, 2] * 3 + s], seed + s)
    k = np.clip((per / mm - 2.4) / 1.4, 0, 1) * ss(.45 + 1.3 * fbm(q * A3(13, 13, 1), 2, seed + 9)); return np.sin(a) * np.sin(b) * k, .38 * n(330, 46, 3) + .26 * n(52, 330, 4) + .34 * n(600, 150, 5) + .22 * n(170, 600, 6)
def creases(q, seed, f=17.):
    """pressed in by years of sleeping in it: 0..1 on the crest of a crease, and the relief in metres. They come in fields and die out"""
    w = q * A3(f, f, 1) + .45 * np.stack([fbm(q * A3(f * .8, f * .8, 1) + 5 * k, 2, seed + k) for k in range(3)], 1); a, b = ridged(w * A3(1, .62, 1), 2, seed + 5), ridged(w * A3(2.3, 2.0, 1), 2, seed + 6); m = ss(fbm(q * A3(5.5, 5.5, 1), 2, seed + 7) * 1.6 + .55); return np.clip(ss((a - .55) / .45) + .55 * ss((b - .60) / .4), 0, 1) * m, m * (.0019 * np.clip(a, -.6, 1) + .0008 * np.clip(b, -.6, 1))
def sewn(d, al, at, pitch, length, thick, seed, mm):
    """a row of stitches, `at` metres from an edge: thread cover 0..1 and how the row pulls the cloth down"""
    i = np.floor(al / pitch); r = np.random.default_rng(seed).random((997, 3))[i.astype(np.int64) % 997]; x = (al / pitch - i - .5 + .14 * (r[:, 0] - .5)) * pitch; y = d - at - .0009 * (r[:, 1] - .5) - .0016 * noise3(np.c_[al * 31, al * 0 + seed, al * 0], seed); k = cov(length / 2 * (.8 + .4 * r[:, 2]) - np.abs(x), mm) * cov(thick / 2 - np.abs(y), mm) * (r[:, 2] > .045); return k, g3(y, .0030)
def loose(d, al, seed, mm, cell=.21):
    """ends of thread hanging out of a seam, one every hand's breadth or so: cover 0..1"""
    i = np.floor(al / cell); r = np.random.default_rng(seed).random((997, 4))[i.astype(np.int64) % 997]; t = al - (i + .25 + .5 * r[:, 0]) * cell - .012 * noise3(np.c_[d * 42, i * 3.3, al * 0], seed) - (r[:, 2] - .5) * 1.1 * d; return cov(.0008 - np.abs(t), mm) * (d < .016 + .045 * r[:, 1]) * (r[:, 3] > .40), g3(t - .0014, .0014) * (d < .016 + .045 * r[:, 1]) * (r[:, 3] > .40)
def fray(d, al, reach, seed):
    """cloth that has no hem comes apart: loose ends lying across the edge. 0..1"""
    L = reach * (.35 + .9 * ss(.5 + .8 * noise3(np.c_[al * 55, al * 0 + seed, al * 0], seed))); s = noise3(np.c_[al * 520, d * 45, al * 0 + seed], seed + 1); return ss(1.15 - d / L) * ss(.55 + .9 * s), ss((s + .1) / -.35) * ss(1.3 - d / L)

# ---------------------------------------------------------------- how dirt sits on the dyes
def foul(c, S, E, yel, blue):
    """S = 1: soaked once. E = 1: the dark rim where it dried. The same stain in brown on yellow, in deep red on red, in slate on blue"""
    S, E = np.clip(S, 0, 2.6), np.clip(E, 0, 1.6); k = 1 - np.exp(-1.25 * S - .5 * E); y = filt(filt(c, A3(.50, .475, .50), S), A3(.44, .405, .38), E); r = mix(filt(filt(c, A3(.66, .76, .84), S), A3(.55, .66, .74), E), RUST, .66 * ss((S - .66) / 1.15)); b = mix(c, SLATE, .92 * k) * (1 - .06 * np.minimum(S, 1.5) - .36 * np.minimum(E, 1))[:, None]; return mix(mix(r, b, blue), y, yel)
def under(c, ao, k=.44, low=.053, hole=.015):
    """contact darkness in the colour (no lamp of the level throws shadows). Under the brightness `low` the level's picture turns black: only places that hardly see the light may go there"""
    c = c * (1 - k * (1 - np.clip(ao * 1.1, 0, 1)))[:, None]; y = np.maximum(c @ LUM, 1e-4); f = low + (hole - low) * ss((.32 - ao) / .26); z = np.where(y < f, f - (f - y) * .30, y); return np.maximum(c * (z / y)[:, None], A3(.012, .011, .009))
def rim(t, w=.0035, near=.006, far=.030): u = np.maximum(t, 0); return ss(t / w + .5) * (.62 * np.exp(-u / near) + .38 * np.exp(-u / far))          # t = metres inside a wet place: sharp outside, fading inwards

# what got wet on him, one by one: place, half size (bind pose, metres), how dark, how strong its dried edge, how far it ran down (1 = not), seed
STAINS = (((-.050, -.25, 1.44), (.075, .17, .15), 1.45, 1.1, .40, 501),          # what he spills, from under the collar over the belly
          ((.105, -.22, 1.23), (.080, .16, .065), 1.50, 1.0, .8, 507), ((-.20, -.15, 1.17), (.055, .12, .050), 1.35, 1.0, .8, 511),
          ((-.075, .17, 1.50), (.165, .15, .135), 1.25, 1.2, .7, 517), ((.15, .20, 1.255), (.095, .14, .085), 1.60, 1.1, .7, 523),          # back: slept in something, twice
          ((.285, -.03, .955), (.095, .16, .130), 1.45, 1.1, .7, 531), ((-.235, .15, .79), (.090, .10, .080), 1.70, 1.1, .6, 537), ((.13, -.15, .80), (.055, .09, .050), 1.35, 1.0, .7, 541), ((-.13, -.17, .80), (.050, .09, .070), 1.60, 1.1, .6, 543), ((-.27, .0, 1.02), (.05, .09, .075), 1.5, 1.1, .6, 545),
          ((.345, -.03, 1.615), (.060, .11, .055), 1.35, 1.0, 1., 547), ((-.545, -.03, 1.375), (.060, .10, .060), 1.65, 1.0, 1., 553), ((-.33, .03, 1.60), (.070, .09, .045), 1.15, 1.0, 1., 557), ((.52, .03, 1.42), (.050, .09, .045), 1.45, 1.0, 1., 563))
def stains(P, wick):
    S, E = np.zeros(len(P)), np.zeros(len(P))
    for c, r, k, l, run, sd in STAINS:
        e = np.linalg.norm((P - A3(*c)) / A3(*r), axis=1); m = np.nonzero(e < 1.75)[0]
        if not len(m): continue
        Q = P[m]; R = (r[0] + r[2]) / 2; a = A3(1, 1, run); t = R * (1 - e[m] + .85 * fbm(Q * a * (.9 / R), 3, sd) + .42 * fbm(Q * a * (3.6 / R), 3, sd + 1)) + .0045 * fbm(Q * 95, 2, sd + 2) + wick[m]
        gone = ss(.42 + 1.5 * fbm(Q * 13, 2, sd + 3)); t2 = t - R * (.34 + .55 * fbm(Q * (1.5 / R), 2, sd + 4)); S[m] += k * ss(t / (.30 * R)) * (.62 + .85 * fbm(Q * 21, 4, sd + 5)) + .22 * k * ss(t2 / .02); E[m] = np.maximum(E[m], l * np.maximum(rim(t) * (.12 + .95 * gone), .55 * rim(t2) * (1 - gone)))
    return S, E

# ---------------------------------------------------------------- where he wears it out and where he fouls it (bind pose, metres)
def ball(P, c, r): return ss(1.15 - np.linalg.norm((P - A3(*c)) / r, axis=1))
def both(P, c, r): return np.maximum(ball(P, c, r), ball(P, (-c[0],) + tuple(c[1:]), r))
KNEE = (J["LeftLeg"][0] + .01, J["LeftLeg"][1] - .16, J["LeftLeg"][2] - .01)
def rubbed(P):
    """knees, elbows, seat, shoulders, forearms: 0..1"""
    e = J["LeftForeArm"]; o = both(P, KNEE, A3(.11, .13, .15)); o = np.maximum(o, .95 * both(P, (e[0] + .05, e[1] + .09, e[2] + .01), A3(.10, .10, .13))); o = np.maximum(o, .75 * both(P, (.13, .24, 1.08), A3(.12, .13, .16))); o = np.maximum(o, .70 * both(P, (.25, -.0, 1.80), A3(.12, .15, .09))); return np.maximum(o, .45 * both(P, (.55, .06, 1.36), A3(.10, .10, .12)))
def rot_(a): c, s = np.cos(a), np.sin(a); return A3((1, 0, 0), (0, c, -s), (0, s, c))

def soiled(X, c, r, h, yel, blue, F, yarn=0.):
    """everything that happened to the suit while he wore it, over print, patches and seams alike"""
    P, N, ao = X["P"], X["N"], X["ao"]; x, y, z = P.T; r1, r2, r3 = F[:3]; pit, ridge = ss(-r2 * 4.5), ss(r2 * 4.5); up = ss((N[:, 2] + .10) / .7); fine, mid, big = fbm(P * 150, 3, 71), fbm(P * 26, 4, 72), fbm(P * 4.2, 3, 131); gr = np.clip(nap(P) - .18 * yarn, -.9, 1.1); q = lay(X); wick = .0014 * (noise3(q * A3(420, 55, 1), 77) + noise3(q * A3(55, 420, 1), 78)); zone = ss(.34 + 1.7 * big)
    # worn a thousand times: a little everywhere, more in every fold, soft clouds the size of a hand in the dirtier lengths of him
    S = .02 + .06 * zone + .60 * pit * (.12 + .95 * zone) + .16 * np.clip(-r1 * 5, 0, 1) - .06 * ridge + 1.55 * zone * zone * ss((fbm(P * 11, 4, 74) - .12) / .20) + .68 * zone * (.08 + zone) * ss((fbm(P * 34, 4, 79) - .11) / .18); s, E = stains(P, wick); S += s
    # from the thighs down he is never dry: puddles, wet grass, floors he knelt on; it dried in ragged tongues, one over the other
    low = ss((.92 - z) / .36); o = fbm(P * A3(8, 8, 4.2), 5, 97) + .26 * (low - .70); S += low * (.62 * ss(o / .11) + .45 * ss((o - .16) / .05)) * (.75 + .6 * mid); E = np.maximum(E, low * .75 * np.maximum(rim(o / 11., .003, .005, .016), rim((o - .16) / 11., .003, .005, .016)) * ss(.45 + 1.4 * fbm(P * 15, 2, 98)))
    # damp spots as large as a palm or a thumb, old and brown, in families; rain ran down from the collar and the belly and took dirt along: narrow, long, broken off
    o = org(P, 8.5, 87, 5, .9); fam = ss(.35 + 1.7 * fbm(P * 4.6, 2, 88)); k = ss((o - .24 + .10 * (1 - fam)) / .13) * fam; S += .55 * k * ss(.2 + 1.6 * fbm(P * 41, 3, 89))
    # measured round the axis of the trunk or the leg, not in space: else every fold cuts a run into spots; not on the sleeves, they never hang like this
    for cx, R, on in ((0 * x, .22, ss((z - 1.32) / .16) * ss((1.80 - z) / .10) * ss((.275 - np.abs(x)) / .05)), (np.sign(x) * KNEE[0], .14, .7 * ss((z - .72) / .12) * ss((1.22 - z) / .15))):
        t = np.arctan2(y, x - cx); t = R * np.c_[np.cos(t), np.sin(t)] + .006 * fbm(P * 6, 2, 94)[:, None]; s = noise3(np.c_[t * 74, z * 3.4], 91) + .35 * noise3(np.c_[t * 190, z * 9], 92); S += 1.15 * ss((s - .30) / .32) * on * ss(.35 + 1.6 * fbm(P * 5.2, 2, 93))
    # the front: what he ate and wiped away, from under the collar to the belly; shiny with grease
    w = g3(x + .015, .12) * ss((-y + .02) / .08) * ss((z - 1.12) / .20) * ss((1.80 - z) / .15); g = w * ss((fbm(P * A3(1, 1, .5) * 9, 4, 141) + .75 * w - .30) / .35); S += .45 * g; r = r - .20 * g * (.7 + .3 * fine); S += .80 * ss((.235 - np.linalg.norm((P - A3(0, -.09, 1.86)) * A3(1, 1, .7), axis=1) + .05 * mid) / .06)
    # both thighs, the right one more: four fingers and a palm, every day the same way, down and back
    a = np.maximum(ball(P, (-.225, -.17, .99), A3(.12, .17, .20)), .62 * ball(P, (.235, -.17, 1.00), A3(.11, .17, .17))); s = noise3(P @ rot_(-.35) * A3(52, 52, 5.5), 151) + .6 * noise3(P @ rot_(-.2) * A3(115, 115, 9), 152); g = np.clip(a * (.75 + .85 * s) + .5 * a * fbm(P * 12, 3, 153), 0, 1); S += 2.0 * g; r = r - .22 * g
    # sleeves above the wrist; the middle of the knees and elbows, where he kneels and leans; the seat: boxes, floors, sawdust
    a = np.linalg.norm(P * A3(0, 1, 1) + np.c_[np.abs(x), 0 * x, 0 * x] - J["LeftHand"], axis=1); S += 1.05 * ss((.185 - a + .10 * fbm(P * 12, 3, 157)) / .10); e_ = J["LeftForeArm"]; a = np.maximum(both(P, KNEE, A3(.075, .11, .10)), both(P, (e_[0] + .06, e_[1] + .10, e_[2]), A3(.06, .07, .08))); S += 1.15 * a * ss(.45 + 1.4 * fbm(P * 17, 4, 159)); seat = both(P, (.11, .21, 1.04), A3(.16, .13, .15)); S += 1.6 * seat * ss(.45 + 1.3 * fbm(P * 10, 4, 171))
    # armpits, down the flanks: sweat, dark in the middle, dried edge outside edge, white salt where it ended
    a = np.linalg.norm((P - A3(0, .01, 0)) * A3(1, .8, .62) - np.c_[np.sign(x) * .262, 0 * x, 0 * x + 1.535 * .62], axis=1); t = .128 - a + .050 * fbm(P * 12, 3, 161) + .003 * fine + wick; S += 1.15 * ss(t / .06); E = np.maximum(E, .9 * rim(t, .004, .010, .02)); E = np.maximum(E, .5 * rim(t - .045 + .03 * fbm(P * 18, 2, 163))); salt = g3(t + .006, .0050) * ss(.4 + 1.2 * fbm(P * 21, 2, 162))
    # drops of whatever it was: coffee, oil, gravy, dirty water; in groups, near the large ones
    for cell, rm, sd, k, pr in ((.075, .020, 175, .7, .28), (.032, .0050, 177, .8, .34)): d, n = splat(P, sd, cell, pr, .0011, rm, 3.3, .40); d = d * ss((fbm(P * 6.5, 3, sd + 1) + .30 * w + .25 * seat - .12) / .10); S += k * .75 * (.5 + .9 * n) * d; E = np.maximum(E, k * 1.4 * d * (1 - d))
    c, r, h, S, E, laid = mud(P, c, r, h, S, E, mid, fine, pit, wick, yel, blue, gr, yarn)
    # dust: shoulders, upper back, everything that looks up
    d = up * ss((z - 1.45) / .22) * (.60 + .9 * fbm(P * 8, 4, 201)) + .22 * up * ss(.25 + 1.4 * fbm(P * 6, 4, 203)); d = np.clip(d * (1 - .7 * pit), 0, 1) * (.8 + .5 * fine) * (.55 + .45 * np.maximum(yel, blue)); c = mix(c, DUST, .20 * d + .16 * salt * (1 - .6 * yel)); r = r + .05 * d
    return c * (1 + .06 * gr)[:, None], r, h

def mud(P, c, r, h, S, E, mid, fine, pit, wick, yel, blue, gr, yarn):
    """the hanging hem, soaked and stiff; an older, higher tide mark; dried cakes with cracked thickness, and splashes thrown up from his own boots, smaller and fewer towards the knee, higher at the back of the legs. Clean cloth between them"""
    x, y, z = P.T; back = ss((y - .02) / .10); f = .085 * fbm(P * A3(7, 7, 3.2), 3, 181) + .040 * fbm(P * A3(24, 24, 8), 3, 182) + .004 * fbm(P * A3(110, 110, 60), 2, 183) + wick; wet = .455 + .035 * back + f - z; old = .570 + .05 * back + 1.5 * f - z
    S = S + 1.7 * ss(wet / .055) * (.80 + .5 * mid) + .55 * ss(old / .06); E = np.maximum(E, np.maximum(.95 * rim(wet, .004, .009, .025), .65 * rim(old) * ss(.4 + 1.5 * fbm(P * 12, 2, 184)))); D = np.zeros(len(P)); H = 0
    for cell, rm, sd, top, k in ((.055, .021, 191, .78, .95), (.030, .0095, 195, .94, 1.)): d, n = splat(P * A3(1, 1, .58), sd, cell, .75, .0014, rm, 2.2, .45); lim = ss((top + .12 * back - z) / .36); d = d * (n < 1.15 * lim); D = np.maximum(D, k * d); S = S + .5 * d
    c = foul(c, S * (1 + .30 * gr), E * (1 + .3 * gr), yel, blue) * (1 + .04 * yarn)[:, None]
    crumb = .30 * fbm(P * 58, 4, 186) + .16 * noise3(P @ TURN[3] * 330, 190); K = org(P * A3(1, 1, .75), 11., 185, 4, .8) + (.480 - z) * 3.0 + .10 * back - .12 + crumb; k = ss(K / .10); th = ss((K - .05) / .45); col = mix(np.tile(CLAY, (len(P), 1)), CAKE, .15 + .95 * th * ss(.5 + 1.2 * fbm(P * 22, 3, 187))) * (1 + .45 * fbm(P * 90, 3, 188) + .16 * gr)[:, None]
    k = np.maximum(k * np.clip(.90 - .22 * ss(-gr * 2.4) + .10 * th, 0, .97), .88 * D); c = mix(c, col, k); return c, r + .06 * k, h + k * (.0002 + .0014 * th * (1 + 1.1 * fbm(P * 120, 3, 189))), S, E, k

# ---------------------------------------------------------------- the suit
def printed(X, mm, names):
    """the two-colour print: yellow first, the second colour a little out of register, so a thin pale gap stands on one side of every shape and a thin dark overlap on the other; dye ran over the border.
    -> colour, faded colour, 1 = blue half, 1 = yellow, distance to the border"""
    n = len(X["uv"]); c, f = np.zeros((n, 3)), np.zeros((n, 3)); blue, yel, dist = np.zeros(n), np.zeros(n), np.zeros(n); q = lay(X)
    for i in np.unique(X["pid"]):
        m = X["pid"] == i; nm = names[i]; a = 2.4 * i + .7; off = .0017 * A3(np.cos(a), np.sin(a)); u = X["uv"][m]; c0, k, d = prints.colour(nm, u)
        if k.max() > 3: c[m] = c0; f[m] = c0 * 1.3 + .02; dist[m] = 9; continue
        _, _, d2 = prints.colour(nm, u + off); b = 2 if k.min() == 2 or nm.endswith("_l") or nm[:4] == "rag_" else 0; ink, base = cov(d, mm), 1 - cov(d2, mm); w = q[m]
        run = np.exp(-np.maximum(d, 0) / (.0014 + .0045 * ss(.4 + 1.3 * fbm(w * A3(16, 16, 1), 2, 61)))) * .55          # the other dye that ran into the yellow
        y, g = np.tile(A3(DYE[1]), (m.sum(), 1)), np.tile(A3(DYE[b]), (m.sum(), 1)); y = filt(y, A3(.74, .52, .52) if b == 0 else A3(.55, .60, .85), run * ss(d / .001 + .5)); g = g * (1 - .16 * g3(d, .0024))[:, None]; both = np.minimum(g * A3(.80, .9, .9), y); gap = mix(RAW * .80, y, .35)
        for out, yy, gg in ((c, y, g), (f, A3(FADE[1]), A3(FADE[b]))): z = mix(np.broadcast_to(yy, (m.sum(), 3)), gg, base * (1 - ink)); z = mix(z, both if out is c else gg, .8 * base * ink); out[m] = mix(z, gap, .55 * (1 - base) * (1 - ink))
        blue[m] = 1. if b == 2 else 0.; yel[m] = ink; dist[m] = d
    return c, f, blue, yel, dist
def part(X, m): n = len(X["uv"]); return {k: v[m] if isinstance(v, np.ndarray) and len(v) == n else v for k, v in X.items()}
# places in the open air that the bake shades black, because a fold of the fine mesh lies just over them: they looked like cigarette burns
AIRED = A3((.482, .028, 1.329), (.486, -.014, 1.53), (.573, -.015, 1.406), (.372, -.139, 1.554), (-.161, .088, 1.330), (-.537, .058, 1.416), (-.478, .05, 1.487), (-.410, .032, 1.428), (.135, -.198, .971), (.165, -.174, .990), (.21, -.138, .989), (-.195, -.054, .554))
def aired(X): d = np.linalg.norm(X["P"][:, None] - AIRED[None], axis=2).min(1); return dict(X, ao=np.maximum(X["ao"], .66 * ss((.040 - d) / .022)))
SEAM = lambda p, e: e in ("rise", "side", "inseam", "arm", "cap_f", "cap_b", "sh", "waist", "neck", "under_f", "under_b") and p[:4] not in ("neck", "cuff", "band") or (p[:5] == "frill" and e in ("left", "right"))
GATHER = lambda p, e: e in ("hem", "top") and p[:4] not in ("cuff",) and p[:4] != "band"
OPEN = lambda p, e: e == "rim" and p[:4] != "neck"
def suit(X, mm):
    X = aired(X); G = cloth("suit"); P, N = X["P"], X["N"]; q = lay(X); n = len(P); F = G.look(X); r1, r2, r3 = F[:3]; el = np.isin(X["pid"], [i for i, s in enumerate(G.names) if s[:4] in ("cuff", "band", "neck")])
    c, fd, blue, yel, dist = printed(X, mm, G.names); ridge = np.clip(ss(r2 * 4.2) * .7 + .5 * ss(r1 * 5), 0, 1); rub = rubbed(P); r = np.full(n, .88); h = np.zeros(n)
    # the dye: every length of cloth took it differently, then sun and rain washed it out in clouds, most where the light falls and, soft as breath, where he wears it thin
    tone = np.random.default_rng(3).uniform(.93, 1.08, 64)[X["pid"]]; sun = ss((N[:, 2] + .2) / .9) * ss((P[:, 2] - 1.3) / .5); a = rub * (.72 + .8 * fbm(q * A3(11, 11, 1), 3, 51)); k = .15 + 1.05 * fbm(q * A3(3.6, 3.6, 1), 4, 11) + .38 * fbm(q * A3(17, 17, 1), 3, 14) + .16 * sun + .95 * ss((a - .06) / .70) + .26 * ridge * (.4 + rub); c = mix(c, fd, np.clip(k, 0, .95)); c = c * (tone * (1 + .09 * fbm(q * A3(48, 48, 1), 4, 17)))[:, None]
    # slubs, creases, and the fluff that rubbing pulls out of cotton
    w, sl = weave(q, mm, seed=21); cr, hc = creases(q, 31); fz = noise3(q * A3(230, 230, 1), 33); fluff = ss((fz - .42) / .16) * ss(.25 + .8 * rub + 1.2 * fbm(q * A3(8, 8, 1), 2, 35)); yarn = .12 * w + 1.0 * sl; c = c * (1 + .050 * w + .14 * sl - .13 * ss(-hc / .0010) + .07 * cr + .10 * fluff)[:, None]; h += .00005 * w + .00012 * sl + .00020 * fluff + hc * (1 - .5 * el) + .00035 * fbm(q * A3(75, 48, 1), 3, 37)
    # seams: a shadow in the ditch, a rounded pale ridge, the turned-in edge 11 mm away, a row of stitches; small puckers run out from it
    ds, al, _ = G.near("seam", SEAM, X); on = ds < .06; pk = noise3(np.c_[al * 68, ds * 9, al * 0], 41) * np.exp(-ds / .017) * on; st, pull = sewn(ds, al, .0078, .0085, .0056, .0019, 43, mm); h += .0010 * g3(ds - .0045, .0034) - .0009 * g3(ds, .0019) + .0005 * pk + .0005 * ss((.0125 - ds) / .002) - .0004 * pull * on
    seam = g3(ds - .0040, .0030) * ss(.45 + 1.3 * fbm(np.c_[al * 22, al * 0, al * 0 + .3], 2, 45)); c = c * (1 - .48 * g3(ds, .0021) - .12 * g3(ds - .013, .0022) + .10 * np.clip(pk, -1, 1))[:, None]
    # gathers at wrist and shin: tight little pleats, dark between
    dg, ag, _ = G.near("gather", GATHER, X); pl = noise3(np.c_[ag * 95, dg * 6, ag * 0], 47) * np.exp(-dg / .022) * (dg < .085); h += .0012 * pl; c = c * (1 - .26 * np.clip(-pl * 1.6, 0, 1) - .36 * g3(dg, .003))[:, None]
    # worn to the bare thread: only the very middle of knees, elbows and seat, and short lines along seams and crease crests. Threads as fine as a texel allows, more along than across
    t1, t2 = noise3(q * A3(640, 130, 1), 57), noise3(q * A3(130, 640, 1), 58); th = .68 * t1 + .36 * t2 + .30 * fz; core = np.maximum(ss((rub * (.80 + .75 * fbm(q * A3(24, 24, 1), 3, 53)) - .52) / .50), np.maximum(.72 * seam, .40 * cr * ss((ridge + rub - .6) / .5))); bare = ss((th + 1.05 * core - .62) / .50) * ss(core * 4); c = mix(c, np.minimum(RAW * .80, mix(RAW, A3(.175, .195, .200), blue * (1 - yel))), (.36 - .10 * blue) * bare); r = r + .04 * bare
    # the yellow is a thick print: it thins out grain by grain, and where the cloth bends sharply it breaks in short, open lines side by side; raw cotton shows
    bend_ = ss((np.maximum(.95 * ridge * (r2 > 0), .9 * rub) + .35 * fbm(q * A3(14, 14, 1), 2, 55) - .62) / .3); lines = ss((noise3(q * A3(46, 620, 1), 56) - .34) / .16); thin = ss((.75 * fbm(q * A3(9, 9, 1), 3, 59) + .45 * rub + .34 * fz + .22 * t1 - .42) / .35); c = mix(c, RAW * .92, yel * (dist < 1) * np.clip(.34 * thin + .42 * lines * bend_, 0, .6)); h -= .00012 * lines * bend_ * yel
    S = .55 * on * np.exp(-ds / .014) * ss(.30 + 1.3 * fbm(P * 24, 3, 49)) + .60 * np.exp(-dg / .028) * (dg < .085); c = foul(c, S, 0 * S, yel, blue); c = mix(c, mix(THREAD * .85, c, .25), .85 * st * on); r = r - .05 * st; k, a = loose(ds, al, 65, mm); c = mix(c * (1 - .25 * a * on)[:, None], THREAD * .95, .70 * k * on); h += .0005 * k * on
    # open edges: hole at the knee, slit under the arm, the ragged frill
    de, ae, _ = G.near("open", OPEN, X); fr, gap = fray(de, ae, .012, 61); c = c * (1 - .40 * gap)[:, None]; c = mix(c, RAW * .75, .62 * fr * (de < .08)); h += .0005 * fr
    d, a, on_ = under_patches(X, G.names); c = c * (1 - .50 * g3(d, .0042) - .25 * g3(d, .013) * (.6 + .7 * noise3(np.c_[a * 45, a * 0, a * 0], 63)))[:, None]
    c = np.where(el[:, None], A3(.058, .046, .034) * (1 + .3 * sl + .3 * w)[:, None], c)
    c, r, h = soiled(X, c, r, h, yel, blue * ~el, F, yarn); r = np.clip(r, .52, .97); m = on_ >= 0; ao = np.array(X["ao"], float); c = under(c, ao, low=.051 + .003 * np.maximum(blue, yel) - .012 * (1 - np.maximum(blue, yel)) * ss((.52 - P[:, 2]) / .07)) * (1 + .07 * nap(P) + .17 * fbm(P * 42, 5, 95) + .05 * sl)[:, None]
    if m.any(): p = patches(dict(part(X, m), pid=on_[m]), mm); c[m], r[m], h[m], ao[m] = p["col"], p["rough"], p["h"], .85
    return dict(col=c, rough=r, h=h, shade=0., occ=ao)

def inside(poly, p):
    a, b = poly[:-1], poly[1:]; o = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1: o ^= ((y0 > p[:, 1]) != (y1 > p[:, 1])) & (p[:, 0] < x0 + (p[:, 1] - y0) * (x1 - x0) / (y1 - y0))
    return o
def under_patches(X, names):
    """distance on the suit to the outlines of the two patches sewn on it (they keep the flat coordinates of the leg they sit on), the place along them, and which patch covers a place (its piece number, -1 = none)"""
    G = cloth("patches", widths=(.010, .030, .06)); d, a, w = np.full(len(X["uv"]), .09), np.zeros(len(X["uv"])), np.full(len(X["uv"]), -1)
    for p, on in (("patch_grey", "leg_f_r"), ("patch_yellow", "leg_f_l")):
        m = X["pid"] == names.index(on)
        if m.any(): d[m], a[m], _ = G.rim(p, dict(uv=X["uv"][m], pid=np.full(m.sum(), G.names.index(p)))); w[np.nonzero(m)[0][inside(G.E["rim", p].poly, X["uv"][m])]] = G.names.index(p)
    return d, a, w

def patches(X, mm):
    """two mends of other cloth: a washed-out blue-grey canvas on the right leg, coarse straw-coloured sacking on the left hip; string; the rags at the torn knee"""
    X = aired(X); G = cloth("patches", widths=(.010, .030, .06)); pid = X["pid"]; n = len(pid); q = lay(X, .37); F = G.look(X); nm = np.array([s.split("_")[0] for s in G.names])[pid]; first = np.array([s[:7] for s in G.names])[pid]; gry, straw, rag, thr = first == "patch_g", first == "patch_y", nm == "rag", nm == "thread"
    c, fd, blue, yel, dist = printed(X, mm, G.names); blue = np.where(gry, .75, blue); yel = np.where(straw | thr, 1., np.where(gry, .12, yel)); r = np.full(n, .90); h = np.zeros(n); ridge = np.clip(F[1] * 5, 0, 1); co, si = np.cos(.09), np.sin(.09); Q = q @ A3((co, -si, 0), (si, co, 0), (0, 0, 1))
    c = np.where(gry[:, None], A3(.070, .096, .114), np.where(straw[:, None], A3(.37, .245, .085), c)); fd = np.where(gry[:, None], A3(.130, .152, .162), np.where(straw[:, None], A3(.42, .31, .14), fd))
    w, sl = weave(Q, mm, .0068, 221); a, b = Q[:, :2].T * 2 * np.pi / .0068; w = np.where(gry | straw, .45 * np.sin(a) * np.sin(b) + .4 * w, w); cr, hc = creases(q, 223, 20.); d, al, _ = G.rim(("patch", "rag"), X); lip = g3(d - .0035, .0030) * ~thr
    k = .30 + .8 * fbm(q * A3(9, 9, 1), 4, 225) + .4 * fbm(q * A3(34, 34, 1), 3, 226) + .30 * ridge + .45 * lip; c = mix(c, fd, np.clip(k, 0, 1)); c = c * (1 + np.where(straw, .20, .12) * w + .20 * sl - .13 * ss(-hc / .001))[:, None]; bare = ss((.55 * lip + .40 * cr * ridge + .30 * fbm(q * A3(13, 13, 1), 3, 227) + .35 * sl - .30) / .45); c = mix(c, RAW * .80, .42 * bare * ~thr); h += (.00014 * w + .00016 * sl + hc * .7 + .0007 * lip) * ~thr
    fr, gap = fray(d, al, .008, 229); f = np.where(straw | rag, 1., .35) * ~thr * (d < .08); c = c * (1 - .45 * gap * f)[:, None]; c = mix(c, RAW * .75, .60 * fr * f); c = c * (1 - .35 * g3(d, .0016) * ~thr)[:, None]
    u, v = X["uv"].T; tw = np.sin((u * 1.0 + v * .55) * 2 * np.pi / .0046); c = np.where(thr[:, None], THREAD * (.72 + .22 * tw + .25 * fbm(X["P"] * 60, 3, 231))[:, None] * (1 - .45 * ss((np.abs(u) - .0070) / .004))[:, None], c); h = np.where(thr, .00022 * tw, h)
    c, r, h = soiled(X, c, r, h, yel, blue, np.where(thr, 0, F), np.where(thr, 0, .5 * w + sl)); return dict(col=under(c, X["ao"], .55), rough=np.clip(r, .52, .97), h=h, shade=0., occ=X["ao"])

# ---------------------------------------------------------------- ruff and cuffs
CREAM = A3(.388, .318, .213); AGED = A3(.338, .260, .150); TEA = A3(.70, .605, .445); PAINT = A3(.41, .37, .305); TRIM = dict(ruffle=(.0085, .0300), cuffs=(.0065, .0220))
def ruff(X, mm):
    """collar and cuffs: starched cream cotton gone yellow, a red tape sewn along the edge"""
    cf = X["name"][X["pi"]] == "cuffs"; o = dict(col=np.zeros((len(cf), 3)), rough=np.zeros(len(cf)), h=np.zeros(len(cf)), occ=np.zeros(len(cf)))
    for m, name in ((~cf, "ruffle"), (cf, "cuffs")):
        if m.any():
            for k, v in frill(part(X, m), mm, name).items(): o[k][m] = v
    return dict(o, shade=.34)
def frill(X, mm, name):
    """all dirt of the collar comes from his neck and creeps outwards, far in the valleys of the pleats, hardly over their backs. L = metres from the gathers. His left side is the dirty one"""
    G = cloth(name, widths=(.008, .018, .045), extra=("hem", "out", "ang", "lay", "lining")); r1, r2, r3, hem, out, ang, lay_, lining = G.look(X); P, N = X["P"], X["N"]; n = len(P); q = lay(X, .83); collar = name == "ruffle"; band = lay_ > 2.5; up = ss((N[:, 2] + .05) / .7); t0, t1 = TRIM[name]; L = np.where(band, 0, out) * (.21 if collar else .10); u, v = X["uv"].T
    dip, top = np.clip(-r2 * 4, 0, 1), np.clip(r2 * 4, 0, 1); pit, ridge = np.clip(-r1 * 4.0, 0, 1), np.clip(r1 * 4.0, 0, 1); big, mid, fine = fbm(P * 7, 4, 301), fbm(P * 30, 4, 302), fbm(P * 160, 3, 303); gr = np.clip(nap(P), -.9, 1.1); R = np.c_[np.cos(ang), np.sin(ang), lay_ * .35]; side = ss(P[:, 0] / .15 + .42) if collar else np.where(P[:, 0] > 0, 1., .55); across = np.c_[u, v, X["pid"] * .83]
    # the cloth: bleached once, yellow by now, cleanest on the backs of the pleats; fine wrinkles run out from the gathers
    c = mix(np.tile(CREAM, (n, 1)), AGED, np.clip(.34 + .9 * big + .35 * mid + .25 * side - .25 * top, 0, 1)); w, sl = weave(q, mm, .0050, 305); cr, hc = creases(q, 307, 24.); wr = (.6 * noise3(across * A3(190, 13, 1), 308) + .5 * noise3(across * A3(420, 30, 1), 309)) * (.35 + .65 * np.exp(-L / (.09 if collar else .04))); c = c * (1 + .04 * w + .13 * sl + .06 * gr + .05 * cr - .10 * ss(-hc / .001) + .16 * wr)[:, None]; h = .00004 * w + .00010 * sl + .7 * hc + .00045 * wr; r = np.full(n, .86)
    # sweat, grease and rain from the neck: a brown ring that never dries out, and beyond it few large tide marks of very different reach
    hair = .0035 * fbm(P * 110, 2, 334); pleat = ss(.5 + 1.4 * noise3(np.c_[ang * (7 if collar else 4), lay_ * 2.7, 0 * ang], 331)); tong = dip * (.018 + .075 * pleat) * (1 if collar else .45); k_ = 1 if collar else .48; S = np.zeros(n); E = np.zeros(n)
    for a_, wide, sd, k, l, soft in ((.058, .050, 335, 1.80, .90, .045), (.070, .120, 337, .46, 1.60, .06), (.088, .150, 339, .30, 1.45, .05)):
        t = k_ * (a_ + wide * fbm(R * 1.15, 3, sd) + (.055 * (side - .35) if sd > 335 else .012 * side)) + tong * (.5 if sd == 335 else 1) + .010 * fbm(R * 9, 2, sd + 1) + hair - L; S += k * ss(t / (soft * k_)); E = np.maximum(E, l * rim(t, .003, .005, .022) * ss(.42 + 1.3 * fbm(P * 13, 3, sd + 2)))
    # what ran down between the pleats and stayed there: dark lines, each as long as it likes; thin ones beside them
    long_ = k_ * (.05 + .19 * ss(.5 + 1.5 * noise3(np.c_[ang * (11 if collar else 6), lay_ * 3.1 + 7, 0 * ang], 343))); S += (1.00 + .6 * side) * dip * ss((long_ - L) / (.07 * k_)) + .55 * ss((noise3(across * A3(120, 5, 1), 345) - .22) / .3) * ss((long_ * .8 - L) / (.05 * k_)) * (1 - top); S += (.35 + .35 * side) * pit * ss(.6 + 1.2 * fbm(P * 13, 3, 361)); S *= 1 if collar else .72
    # spilled once: coffee over his left front, one splash behind the right shoulder; small drops
    for at, rad, sd in (((.105, -.275, 1.74), .055, 351), ((-.17, .01, 1.86), .040, 353)) if collar else (((.62, -.05, 1.20), .032, 355),): t = rad * (1 + .9 * fbm(P * 15, 3, sd)) - np.linalg.norm((P - A3(*at)) * A3(1, .75, .75), axis=1) + .35 * tong + hair; S += .85 * ss(t / .02) * (.8 + .5 * mid); E = np.maximum(E, 1.3 * rim(t, .003))
    d, k = splat(P, 357, .042, .32, .0014, .0065, 2.4, .22); S += .55 * (.5 + .7 * k) * d; E = np.maximum(E, 2.2 * d * (1 - d) * (.4 + .6 * side))
    # the red tape: one sewn band all round, whole; washed out in two or three long stretches; what soaks in later hardly darkens it: a dark wet red on cream would look like blood
    jig = .0009 * noise3(np.c_[R[:, :2] * 14, lay_], 311) + .0003 * noise3(P * 180, 312); d = np.where(band, -9, np.minimum(hem - t0 + jig, t1 - hem + jig)); tape = cov(d, mm); red = mix(np.tile(A3(.190, .026, .018), (n, 1)), A3(.265, .072, .048), .85 * ss((fbm(R * 1.5, 2, 313) - .12) / .16) + .22 * top + .15 * ridge) * (1 + .16 * sl + .10 * mid + .06 * gr)[:, None]
    e = np.where(band, 1, hem); foot = ss((t0 + .0075 - e) / .008); S = np.maximum(S * (1 - .5 * tape), .0) + foot * (.55 + .55 * side) * (.75 + .9 * mid + .3 * gr) * (1 - .45 * tape) + .5 * g3(e - .0092, .002) * (1 - tape); E = E * (1 - .85 * tape)
    c = mix(c, red, tape); h = h + .0005 * tape; g_ = 1 + .30 * gr; c = filt(c, TEA, S * g_ + 1.35 * E * g_); r = r - .05 * np.clip(S, 0, 1) * (L < .06)
    for at in (t0 + .0022, t1 - .0022): k, pull = sewn(hem, ang * (.27 if collar else .07) + 3.1 * lay_, at, .0080, .0050, .0015, 319 + int(at * 1e4), mm); c = mix(c, THREAD * .85, .50 * k * ~band); h = h - .0003 * pull * ~band
    c = c * (1 - .28 * g3(d, .0014) * ~band)[:, None]; h = h + .0010 * g3(e - .0045, .0028) - .0006 * g3(e - .0085, .0015); fr = ss((.0045 - e + .003 * noise3(P * 210, 321)) / .003); c = c * (1 - .30 * fr * ss(noise3(P * 300, 322)))[:, None]          # the rolled hem, its fold worn through
    c = mix(c, A3(.100, .078, .052), np.clip(.45 * pit * ss(dip * 2.2) * (1 + .5 * gr), 0, .7) * (1 - .75 * tape)); c = np.where(band[:, None], mix(np.tile(A3(.200, .142, .078), (n, 1)), A3(.105, .070, .038), np.clip(.45 + 1.5 * mid + .8 * big + .6 * pit, 0, 1)) * (1 + .15 * sl + .10 * gr + .2 * wr)[:, None], c)
    # face paint: he pulls the collar round, chin and neck rub on its inner edge and smear outwards over the pleats' backs
    if collar: s = noise3(across * A3(60, 22, 1), 371) + .6 * noise3(across * A3(170, 34, 1), 372); k = np.where(band, .25 * ss((.1 + fbm(P * 34, 3, 375)) / .25), ss((.050 + .030 * fbm(R * 3, 2, 373) * 2 - L) / .035) * (lay_ > 1.5) * ss(.25 + .9 * s + .4 * top)) * (1 - .9 * dip) * ss((-P[:, 1] + .12) / .10); c = mix(c, PAINT * (1 - .1 * gr)[:, None], .42 * k); r = r - .20 * k
    else: c = filt(c, A3(.62, .57, .49), .10 + .40 * ss((L - .062 + .03 * mid) / .03))          # hands and mallet: grey at the edge that lies on them
    # dust lies on what looks up
    k = up * (1 - pit) * ss(.35 + 1.3 * fbm(P * 10, 4, 381)); c = mix(c, DUST, .20 * k * (.8 + .5 * fine)); r = r + .05 * k
    # torn edges: loose threads, the raw cotton shows
    dt, at_, _ = G.near("tear", lambda p, e: e.startswith("tear"), X); fr, gap = fray(dt, at_, .010, 383); f = dt < .06; c = c * (1 - .45 * gap * f)[:, None]; c = mix(c, RAW * .8, .5 * fr * f)
    c = np.where((lining > .5)[:, None], c * .55, c); return dict(col=np.maximum(c, A3(.020, .017, .012)), rough=np.clip(r, .5, .96), h=h, occ=.35 + .65 * X["ao"])

def socks(X, mm):
    """knitted once, dark and stiff with dirt: ribs, small dull dots, mud creeping up out of the boot"""
    q = lay(X); u, v = X["uv"].T; P = X["P"]; d = prints.dots(X["uv"], .058, .0145, 12); y = cov(d, mm); rib = np.sin(u * 2 * np.pi / .0085); k = .5 + 1.1 * fbm(P * 18, 4, 401); c = mix(mix(np.tile(A3(.020, .036, .055), (len(u), 1)), A3(.040, .064, .084), k), mix(np.tile(A3(.24, .145, .036), (len(u), 1)), A3(.30, .21, .085), k), y); c = c * (1 + .22 * rib + .12 * noise3(np.c_[u * 300, v * 120, u * 0], 403))[:, None]
    G = cloth("socks", widths=(.008, .02, .04)); r1, r2, _ = G.look(X); c = filt(c, A3(.60, .55, .47), .45 + .7 * np.clip(-r2 * 6, 0, 1) + .8 * fbm(P * 30, 3, 405) + .9 * ss((.40 - P[:, 2]) / .09)); c = mix(c, CAKE, .45 * ss(.2 + 1.2 * fbm(P * 40, 3, 407) + (.37 - P[:, 2]) * 6)); return dict(col=np.maximum(c, A3(.012, .011, .009)), rough=np.full(len(u), .93), h=.0005 * rib, shade=.5, occ=.25 + .75 * X["ao"])
