"""Forged iron: cage, chain, ring, shackles, buckles.

One black iron in five states, always put on in this order: forge scale, brown rust, crust with fresh orange, iron rubbed bare, grease and mud on top.
WHERE each state lies is decided per piece in _place(): front of the cage, breath, rivets, ends of the links, rims of the shackles. The noises only fray the borders.
Texture islands are shared by many links (4 forgings), rivets (3) and bosses (1): their paint may not depend on where the first copy hangs, only on the shape of the piece itself."""
import os, pickle
from paint import *
import design, body
from sculpt import ss

SCALE_D, SCALE_L = np.array((.0290, .0285, .0300)), np.array((.0600, .0575, .0560))          # forge scale, blue-black to dull grey
RUST_D, RUST_L = np.array((.0700, .0390, .0225)), np.array((.1460, .0850, .0470))            # old rust: chocolate to dry brown
FRESH = np.array((.2300, .0850, .0260)); BARE = np.array((.5900, .5700, .5350)); BURN = np.array((.1400, .1190, .1000))   # thin fresh rust, polished iron, handled iron
LUM = np.array((.2126, .7152, .0722)); RUST_G = np.array((1.38, .93, .60)); REAR = np.array((1.16, .97, .84))          # dull rust of the chain, sooty iron behind the face
GREASE = np.array((.0170, .0125, .0095)); MUD = np.array((.1700, .1400, .1050))
to = lambda a, b, t: a + (b - a) * np.clip(t, 0, 1)
unit3 = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

def _game():
    """middle of every game part in the bind pose"""
    G = pickle.load(open(os.path.join(HERE, "cache", "game.pkl"), "rb")); return {p["name"]: (p["x"].mean(0), unit3(p["n"].mean(0)), p["x"], np.asarray(p["uv"], float)) for p in G["parts"]}

def runs(P, N, src, down, seed, w=.0040, L=(.030, .085), r=.009, deep=.016, tails=(1, 4)):
    """rust washed down from points src [(place, facing)]: a crust round each and one to three thin tails below it; returns crust, tails (0..1)"""
    rs = np.random.RandomState(seed); crust = np.zeros(len(P)); tail = np.zeros(len(P)); wob = .0022 * fbm(P * 60, 2, seed)
    for c, n in src:
        d = P - c; k = np.nonzero((np.abs(d) < .10).all(1))[0]
        if not len(k): continue
        d = d[k]; g = unit3(down - (down @ n) * n); s = np.cross(g, n); a, b, h = d @ g, d @ s, np.abs(d @ n); face = ss((N[k] @ n + .1) / .5) * (h < deep)
        q = np.hypot(a, b); crust[k] = np.maximum(crust[k], np.clip(1.95 - q / r + 110 * wob[k], 0, 1) ** 1.3 * face)
        for _ in range(rs.randint(*tails)):
            o, l, m = rs.uniform(-.75, .75) * r, rs.uniform(*L), rs.uniform(.55, 1); ww = w * rs.uniform(.6, 1.3)
            tail[k] = np.maximum(tail[k], m * np.exp(-((b - o + wob[k]) / (ww * (1 - .4 * np.clip(a / l, 0, 1)))) ** 2) * ss(a / (.7 * r)) * np.clip(1.25 - a / l, 0, 1) ** .7 * face)
    return crust, tail

def scratches(P, N, w, n, seed, L=(.006, .035), width=.0007, along=None):
    """n thin scratches on places picked by the weight w; along = preferred direction"""
    from scipy.spatial import cKDTree
    o = np.zeros(len(P))
    if w.sum() < 1e-6 or n < 1: return o
    rs = np.random.RandomState(seed); T = cKDTree(P); c = np.searchsorted(np.cumsum(w) / w.sum(), rs.rand(n))
    for i in np.minimum(c, len(P) - 1):
        d = rs.normal(size=3) if along is None else np.asarray(along) + .45 * rs.normal(size=3); d = unit3(d - (d @ N[i]) * N[i]); l = rs.uniform(*L); k = np.array(T.query_ball_point(P[i], l))
        if not len(k): continue
        q = P[k] - P[i]; a = q @ d; e = np.linalg.norm(q - a[:, None] * d, axis=1); b = np.cross(d, N[i]); e = np.abs(q @ b + .12 * a * a / l * rs.uniform(-1, 1)); o[k] = np.maximum(o[k], rs.uniform(.4, 1) * np.exp(-(e / width) ** 2) * ss((1 - np.abs(a) / l) * 2.5) * (N[k] @ N[i] > .5))
    return o

def along(uv, g):
    """every bar, link and band is unrolled in metres round its own section: d = way round from the middle of its outward side (0 = outward ridge, +-per/2 = back), v = way along it, per = girth"""
    per = np.ptp(g[..., 0]); return uv[:, 0] % per - per / 2, uv[:, 1], per

def streaks(v, d, spans, seed, w=(.0020, .0032), gap=(.010, .020), short=.046, soft=.010, fray=0.):
    """broken lines worn along a ridge: in every span one long piece or two with a gap, none under 40 mm, wandering a little, thinning out at both ends. Returns the line and a broad halo round it (0..1)"""
    rs = np.random.RandomState(seed); o = np.zeros(len(v)); halo = np.zeros(len(v))
    for a, b, m in spans:
        l = b - a; g = rs.uniform(*gap); two = l > 2 * short + g and rs.rand() < .5
        if two: c = rs.uniform(a + short, b - g - short); ps = [(a + rs.uniform(0, .01), c), (c + g, b - rs.uniform(0, .01))]
        else: k = min(l, max(short, l * rs.uniform(.80, .97))); c = a + rs.uniform(0, l - k); ps = [(c, c + k)]
        for x0, x1 in ps:
            e = ss(np.minimum(v - x0, x1 - v) / soft); f = rs.uniform(0, 6.28, 3); ww = rs.uniform(*w) * (.55 + .45 * e) * (1 + .22 * np.sin(v * 165 + f[0])); q = np.abs(d - .0013 * np.sin(v * 71 + f[1]) - .0005 * np.sin(v * 210 + f[2])) + fray; a_ = m * rs.uniform(.85, 1)
            o = np.maximum(o, a_ * e * ss((1.55 - q / ww) / .9)); halo = np.maximum(halo, a_ * ss((np.minimum(v - x0, x1 - v) + .012) / .03) * np.exp(-(q / .0075) ** 2))
    return o, halo

def soften(P, pi, v, r=.0021):
    """spreads a mask over the neighbouring texels of the same piece, so that worn edges fade over two or three of them"""
    from scipy.spatial import cKDTree
    P = np.c_[P, pi * .5]; d, j = cKDTree(P).query(P, k=9, distance_upper_bound=.006); w = np.where(np.isfinite(d), np.exp(-(np.where(np.isfinite(d), d, 0) / r) ** 2), 0); return (np.append(v, 0)[j] * w).sum(1) / w.sum(1)

def heal(X, keys, reach=.006):
    """the baked shadowing and curvature jump where two texture islands meet (they are measured inside each island only): blends them across the seam. A seam = near in space, far apart in the unwrap"""
    from scipy.spatial import cKDTree
    P, N, uv, pi = X["P"], X["N"], X["uv"], X["pi"]; o = {k: np.array(X[k], float) for k in keys}; hit = 0
    for i in np.unique(pi):
        k = np.nonzero(pi == i)[0]; p, m, u = P[k], N[k], uv[k]
        if len(k) < 60: continue
        d, j = cKDTree(p).query(p, k=min(28, len(k)), distance_upper_bound=reach); ok = np.isfinite(d); j = np.where(ok, j, 0); far = ok & (np.linalg.norm(u[j] - u[:, None], axis=2) > 2.5 * d + .004); near = np.where(far, d, np.inf).min(1); t = ss(1.15 - near / (reach * .75)); t[~np.isfinite(near)] = 0; w = np.where(ok, np.exp(-(np.where(ok, d, 0) / (reach * .5)) ** 2) * ss((np.einsum("abc,ac->ab", m[j], m) - .2) / .6), 0); w /= np.maximum(w.sum(1, keepdims=True), 1e-9); hit += (t > .5).sum()
        for q in keys: v = o[q][k]; o[q][k] = v + ((v[j] * w).sum(1) - v) * t
    return o

def _link(P, N):
    """own axes of a forged link: a along, b across; how much a texel lies on the inside of the bends, where the next link pulls"""
    c = (P.max(0) + P.min(0)) / 2; c = P.mean(0) * .5 + c * .5; Q = P - P.mean(0); _, _, V = np.linalg.svd(Q[::max(1, len(Q) // 4000)], full_matrices=False); a, b, h = (Q @ V.T).T; A, B = np.percentile(np.abs(a), 99.5), np.percentile(np.abs(b), 99.5); s = max(A - B, .002)
    q = np.clip(a, -s, s); r = unit3(np.stack([a - q, b], 1)); nr = (N @ V.T)[:, :2]; inn = -(nr * r).sum(1); end = ss((np.abs(a) - s * .55) / (s * .45 + .006)); return dict(a=a, b=b, h=h, A=A, inner=ss((inn - .15) / .7) * end, outer=ss((-inn - .2) / .7), flat=np.abs(N @ V[2]))

def _place(X, G):
    """per texel: how rusty, how rubbed, how greasy, muddy, and the washed-down rust"""
    P, N, pi, name = X["P"], X["N"], X["pi"], X["name"]; n = len(P); o = {k: np.zeros(n) for k in ("rust", "rub", "edge", "grease", "mud", "crust", "tail", "contact", "line", "rear", "calm", "grey", "gain", "soft", "warm", "scale")}; o["edge"] += 1.0; o["gain"] += 1.0; o["scale"] += 1.0; uv = X["uv"].astype(float); o["Q"] = P.copy(); H = body.bind(); W = lambda x: design.head_to(H, np.asarray(x, float)); eye, mouth = W(design.EYE * (0, 1, 1)), W((0, -.205, 1.497)); down = np.array((0, 0, -1.))
    cage = np.isin(pi, [i for i, s in enumerate(name) if s.startswith("cage")])
    if cage.any():
        p, m = P[cage], N[cage]; front = ss((-.545 - p[:, 1]) / .13); knob = ss((p[:, 2] - 2.50) / .05) * ss((-m[:, 1] - .45) / .5); out = np.where(p[:, 1] < -.45, -m[:, 1] * .8 + np.abs(m[:, 0]) * .5, .6); low = ss((2.515 - p[:, 2]) / .05)
        rv = [(c, k) for s, (c, k, _, _) in G.items() if s.startswith(("cage_rivet", "cage_boss", "cage_lock_rivet", "cage_backplate_rivet"))]; cr, tl = runs(p, m, rv, down, 31); breath = np.exp(-(((p - mouth) / (.075, .10, .060)) ** 2).sum(1))
        o["rust"][cage] = .55 * (1 - front) + .50 * breath - .24 * front; o["rub"][cage] = front * (.35 * ss(out / .6) + .65 * knob); o["edge"][cage] = .30 + .70 * front; o["grease"][cage] = np.maximum(.95 * low, .75 * breath); o["crust"][cage] = cr; o["tail"][cage] = tl
    for i in np.unique(pi):
        s = name[i]; k = pi == i; p, m = P[k], N[k]; r = np.random.RandomState(sum(ord(c) * (j + 7) for j, c in enumerate(s)))
        if s.startswith("cage"): o["rust"][k] += r.uniform(-.30, .30)
        if s.startswith("cage") and not s.startswith(("cage_rivet", "cage_boss")):
            d, v, per = along(uv[k], G[s][3]); back = ss((np.abs(d) / per - .27) / .14)
            if s.startswith("cage_bar"):          # the round uprights: worn along the outward ridge only, between the bands; the further back the duller
                j = int(s[-1]); at = [np.median(v[np.linalg.norm(p - G["cage_rivet_%s_%s" % (s[-2:], b)][0], axis=1) < .016]) for b in ("chin", "nose", "brow")]; m = (.78, .62, 0.)[j]
                ln, ha = streaks(v, d, [(at[0] + .017, at[1] - .016, m), (at[1] + .016, at[2] - .017, m), (at[2] + .017, at[2] + .075, .75 * m)], 60 + i, w=(.0019, .0027), fray=.0012 * fbm(p * (150, 150, 75), 2, 12)); o["line"][k] = ln; o["edge"][k] = 0; o["rub"][k] = .62 * ha; o["rust"][k] = (-.20, -.16, -.20)[j] + r.uniform(-.06, .06); o["calm"][k] = o["soft"][k] = o["warm"][k] = 1; o["rear"][k] = np.maximum((0., .12, .80)[j], ss((v - at[2] - .055) / .05) * .9)
            if s == "cage_middle":          # black like the nose band; rust only round the three bosses and one thin run under the brow boss
                b = [G["cage_boss_" + q] for q in ("brow", "nose", "chin")]; cr, _ = runs(p, m, [(q[0], q[1]) for q in b], down, 33, r=.010, deep=.03); _, tl = runs(p, m, [(b[0][0], b[0][1])], down, 4, w=.0030, L=(.070, .071), r=.010, deep=.03, tails=(1, 2)); o["crust"][k] = cr; o["tail"][k] = .8 * tl; o["rust"][k] = -.24; o["rub"][k] = .10; o["edge"][k] = 1; o["calm"][k] = .8; o["warm"][k] = 1; o["rear"][k] = np.maximum(ss((p[:, 1] + .60) / .08), ss((p[:, 2] - 2.80) / .04))
            if s.startswith("cage_band"): o["rear"][k] = ss((p[:, 1] + .54) / .12)
            if s.startswith(("cage_stay", "cage_plate", "cage_backplate", "cage_hinge", "cage_lock")): o["rear"][k] = 1; o["edge"][k] = 0; o["rub"][k] = 0
            o["gain"][k] *= 1 - .35 * back; o["rear"][k] = np.maximum(o["rear"][k], .75 * back)          # the sides turned to the face belong to the dark hole too
        if s.startswith(("cage_rivet", "cage_boss")): t = ss((m @ unit3(m.mean(0)) - .86) / .13); o["rub"][k] = t; o["edge"][k] = .15; o["contact"][k] = .60 * t; o["rust"][k] = .10 - .5 * t; o["grease"][k] = .55 * (1 - t); o["crust"][k] = o["tail"][k] = 0
        if s.startswith("chain") or "_stub_" in s:          # rust sits on the side that lies on the cloth, along the weld and round the worn hollow of the bends; the outward crest is rubbed. The forgings differ in brightness, only one is clearly rusty
            l = _link(p, m); v_ = {"shackle_wrist_R_stub_0": 0, "shackle_wrist_R_stub_1": 1, "chain_02": 2, "chain_01": 3}.get(s, 4); d, v, per = along(uv[k], G[s][3]); u = np.abs(d) / per; back = ss((u - .17) / .24); T = np.ptp(G[s][3][..., 1]); w = (.35 + .5 * v_) % 6.28 / 6.283 * T; w = np.abs((v - w + T / 2) % T - T / 2); weld = np.exp(-(w / .0065) ** 2); sg = np.sign((np.sin(6.283 * d / per) * l["inner"]).sum()); arc = np.minimum(np.minimum(v, T - v), np.abs(v - T / 2)); l["inner"] = l["inner"] if s.endswith("stub_2") else ss((sg * np.sin(6.283 * d / per) - .05) / .75) * (1 - ss((arc - .009) / .017))          # from the unrolled link: smoother than the baked places in the tight bends
            fr = .16 * fbm(p * 150, 2, 18) + .10 * fbm(p * 60, 2, 19); con = ss((l["inner"] + fr - .34) / .46); hal = ss((l["inner"] + fr + .06) / .25) * (1 - con)
            o["contact"][k] = con; o["Q"][k] = np.stack([l["a"], l["b"], l["h"]], 1) * 1.6 + v_ * 7.7; o["rust"][k] = (-.16, -.29, -.24, .14, -.19)[v_] + .46 * back + .50 * weld + .40 * hal - .55 * con; o["calm"][k] = .7; o["grey"][k] = o["soft"][k] = 1; o["edge"][k] = .10; o["scale"][k] = (.68, .55, .80, .70, .70)[v_]; o["gain"][k] = (1., .84, 1.18, .98, 1.)[v_]
            o["rub"][k] = (.80, .62, 1., .60, .85)[v_] * np.clip(np.exp(-(d / .0085) ** 2) + .45 * l["outer"], 0, 1); o["line"][k] = (.88, .72, 1., .72, .92)[v_] * ss((.0062 - np.abs(d) + .0016 * fbm(p * 130, 2, 14)) / .0036) * ss((fbm(np.stack([np.cos(v / T * 6.283), np.sin(v / T * 6.283), 0 * v], 1) * 2.1 + v_ * 5, 2, 9) + .30) / .22) * (1 - .8 * weld)
        if s == "ring":          # one worn band all the way round the outward side, brightest where the two big links hang; pitted black scale inside
            c = (p.max(0) + p.min(0)) / 2; q = p - c; _, _, V = np.linalg.svd(q - q.mean(0), full_matrices=False); ax = V[2]; q = q - (q @ ax)[:, None] * ax; e = unit3(q); inn = ss((-(e * m).sum(1) - .1) / .7); con = np.zeros(k.sum()); d, v, per = along(uv[k], G[s][3])
            for f in ("chain_ring_link_a", "chain_ring_link_b"): g = G[f][0] - c; g = unit3(g - (g @ ax) * ax); con = np.maximum(con, ss((e @ g - .72) / .24))
            cn = ax * np.sign(ax @ (0, -1., 0)); f = unit3(cn + (.12, 0, .36)); sg = np.sign(np.corrcoef(np.sin(6.283 * d / per), (e * m).sum(1))[0, 1]); d = d - sg * np.arctan2(e @ f, cn @ f) * per / 6.283          # the band leans a little towards whoever stands in front of him
            o["contact"][k] = con * inn; o["line"][k] = (.80 + .20 * con) * ss((.0072 - np.abs(d) + .0010 * fbm(p * 90, 2, 21)) / .0034); o["rub"][k] = .8 * np.exp(-(d / .010) ** 2); o["rust"][k] = -.22 + .30 * ss((np.abs(d) / per - .30) / .15) - .3 * con; o["edge"][k] = .10; o["calm"][k] = .8; o["grey"][k] = .7; o["soft"][k] = 1; o["gain"][k] = 1 - .35 * ss((np.abs(d) / per - .20) / .15)
        if s.startswith("shackle") and "_stub_" not in s:
            key = "_".join(s.split("_")[:3]); hv = np.concatenate([G[key + "_half_a"][2], G[key + "_half_b"][2]]); c = (hv.max(0) + hv.min(0)) / 2; _, _, V = np.linalg.svd(hv - hv.mean(0), full_matrices=False); ax = V[2] * -np.sign(V[2][2]); q = p - c; t = q @ ax; e = unit3(q - t[:, None] * ax); face = (e * m).sum(1); T = np.percentile(np.abs(t), 98); ank = "ankle" in s
            src = [(G[key + "_" + f][0], unit3(G[key + "_" + f][0] - c - ((G[key + "_" + f][0] - c) @ ax) * ax)) for f in ("hinge", "pin", "eye")]; cr, tl = runs(p, m, src, ax, 40 + i, w=.0045, L=(.03, .07), r=.017, deep=.03)
            o["crust"][k] = cr; o["tail"][k] = tl; o["rust"][k] = .02 + .30 * ank + .7 * ss(-face * 1.5) + r.uniform(-.2, .15); o["rub"][k] = .35 * ss(face * 1.5) + .65 * ss((np.abs(t) / T - .60) / .3) * (1. if not ank else .45); o["edge"][k] = 1. if not ank else .65; o["grease"][k] = .7 * ss(-face * 1.5) + .35 * ss((t / T - .5) / .5) * (not ank)
            if not s.endswith(("half_a", "half_b", "half_c")): o["rust"][k] += .1; o["rub"][k] = .5; o["crust"][k] = 0; o["tail"][k] = 0
            if ank:          # black scale, a bare upper rim, mud only on the lowest 2.5 cm and in the gap of the hinge
                d, v, per = along(uv[k], G[s][3]); T = np.ptp(G[s][3][..., 1]); br = ss((fbm(np.stack([v * 17, 0 * v + i * 3.3, 0 * v], 1), 2, 5) + .28) / .16); low = c + ax * .0425; bot = (low - p) @ ax
                if s.endswith(("half_a", "half_b", "half_c")):
                    sg = np.sign(np.corrcoef(d, -t)[0, 1]); hw = (per + .0041) / 4 - .0046; top = hw - sg * d; und = hw + sg * d; _, tl = runs(p, m, src[::2], ax, 40 + i, w=.0045, L=(.03, .07), r=.017, deep=.03); o["tail"][k] = tl; o["rust"][k] = -.15 + .55 * ss(-face * 1.5) + r.uniform(-.05, .05); o["edge"][k] = .35; o["rub"][k] = .30 * ss(face * 1.5); o["line"][k] = np.maximum(br * ss((top + .0050) / .003) * ss((.0084 - top + .0012 * fbm(p * 120, 2, 15)) / .0026), .55 * ss((br - .4) / .3) * ss((und + .003) / .003) * ss((.0040 - und) / .0030)); o["calm"][k] = .45; o["soft"][k] = .7; o["warm"][k] = .4
                    o["mud"][k] = np.maximum(ss((.027 - und) / .013) * ss((.05 - np.abs(face - 1) * .02) / .05), ss((v - T + .012) / .006)) * (face > -.5)
                elif s.endswith("_hinge"):
                    o["rust"][k] = -.05; o["edge"][k] = .1; o["rub"][k] = .3; o["line"][k] = ss((.33 - np.abs(d) / per) / .10) * np.maximum(ss((fbm(p * 95, 2, 16) + .30) / .3) * np.max([np.exp(-((v - q) / .0021) ** 2) for q in (.0015, .0262, .0318, .0562, .0618, .0865)], 0), .9 * br * ss((.0035 - np.abs(d)) / .003)); o["mud"][k] = .8 * ss((.024 - bot) / .012); o["crust"][k] = .5 * np.max([np.exp(-((v - q) / .0016) ** 2) for q in (.029, .059)], 0)
                elif s.endswith(("_pin", "_hinge_pin")): o["rust"][k] = -.10; o["rub"][k] = .5; o["edge"][k] = .2; o["line"][k] = ss((.30 - np.abs(d) / per) / .16) * ss((br + .35) / .6)
        if s.startswith("buckle"): o["rust"][k] = .1; o["rub"][k] = .55; o["edge"][k] = .9; o["grease"][k] = .3
    return o

def iron(X, mm):
    P, N = X["P"], X["N"]; S = heal(X, ("k1", "ao")); k1 = S["k1"]; G = _game(); L = _place(X, G); Q = L["Q"]; big = org(Q, 9, 5, 5, 1.3); mid = org(P, 34, 6, 4, .9); fine = fbm(P * 240, 3, 7); grain = fbm(P * 620, 2, 8); slow = fbm(P * 6, 2, 41)
    valley = ss((-k1 - 12) / 90); ridge = ss((k1 - 22) / 60); edge = ss((k1 - 130) / 170)
    # scale: broad blue-black plates, a little lighter where it is thin
    c = mix(np.tile(SCALE_D, (len(P), 1)), SCALE_L, ss((mid + .10) / .5) * .8 + .25 * ridge); ro = .68 + .07 * mid + .06 * grain; me = np.full(len(P), .20); h = .00010 * mid
    c = c * L["scale"][:, None]
    # brown rust in sheets with a frayed border, thick in the middle of the sheets
    calm, grey = L["calm"], L["grey"]; q = .7 * L["tail"] + 1.15 * (1 - .65 * calm) * big + .40 * (1 - .3 * grey) * mid + (.20 + .10 * grey) * fine + L["rust"] + .35 * valley + .9 * L["crust"] - .20 * L["rub"] - .07; film = ss((q + .34) / .40); c = mix(c, RUST_D * .80, film * .38); ro = to(ro, .76, film); me = to(me, .16, film); rust = ss((q + .10 * grey) / (.22 + .34 * grey)); thick = ss((q - .25) / .45); cr = mix(np.tile(RUST_D, (len(P), 1)), RUST_L, np.clip(.25 + .7 * thick * ss((mid + .25) / .5) + .55 * fine, 0, 1)); cr = to(cr, (cr @ LUM)[:, None] * RUST_G, .8 * grey[:, None]); c = mix(c, cr, rust * .96); ro = to(ro, .84 + .08 * fine, rust); me = to(me, .06, rust); h = h + rust * (.00014 + thick * (.00022 * fine + .00012 * grain))
    # fresh orange: only thin rims of the crust, tails, a few freckles
    fr = (1 - grey) * np.clip(.60 * L["crust"] * ss((mid + .10) / .4) + 1.0 * L["tail"] * ss((fine + .60) / .5) + .6 * ss((org(P, 48, 17, 3) - .30) / .16) * thick, 0, 1); c = mix(c, FRESH * (.8 + .5 * fine)[:, None], fr * .62); ro = to(ro, .88, fr); me = to(me, .04, fr)
    # pits: in clusters, where the rust has eaten longest
    pit = ss((fbm(P * 170, 2, 23) - .22) / .16) * ss((q - .35 + .5 * slow) / .4); c = c * (1 - .50 * pit)[:, None]; h = h - .00035 * pit; ro = ro + .05 * pit
    # iron rubbed by handling, then the bare edges
    hand = np.clip(L["rub"] * (.55 + .45 * ridge) * ss((.7 * mid - .8 * big + .04 + .25 * (L["rub"] - .5) + .35 * slow) / .40), 0, 1); c = mix(c, BURN, hand * .72); ro = to(ro, .50, hand); me = to(me, .48, hand)
    sw = L["rub"] ** 2 * (1 - .8 * thick); sc = scratches(P, N, sw * (calm == 0), int(170 * (sw * (calm == 0)).sum() / max(sw.sum(), 1e-9)), 3, (.003, .013), .0006); hole = ss((fbm(P * 85, 2, 29) - .20) / .22); wr = np.clip(edge * L["edge"] * ss((.8 * mid - .55 * big + .45 * fine + .10 + .16 * L["rub"] - .15 * thick) / .42) + L["contact"] * ss((fine + mid + .60) / .5) + .38 * sc, 0, 1); wr = np.maximum(wr, L["line"] * (1 - (.75 - .50 * L["warm"]) * hole) * (1 - .5 * thick)); wr = to(wr, np.clip(1.08 * soften(P, X["pi"], wr), 0, 1), L["soft"]); c = c * L["gain"][:, None] * to(np.ones(3), np.array((1.13, .985, .86)), L["warm"][:, None]); c = mix(c, BARE * (.85 + .4 * fine)[:, None], wr * .88); ro = to(ro, .42 + .06 * mid, wr); me = to(me, .72, wr); h = h - .00008 * wr - .00006 * sc
    # grease and mud lie on top of everything
    gr = np.clip(L["grease"] * ss((.5 * big + .5 * mid + .70) / .6), 0, 1); c = mix(c * (1 - .30 * gr)[:, None], GREASE, .74 * gr * (1 - .75 * wr)); ro = to(ro, .46, gr * .8); me = me * (1 - .55 * gr)
    md = np.clip(L["mud"] * (ss((.5 * big + .8 * mid + .5 * fine + .22) / .40) + .7 * valley), 0, 1) * (1 - .6 * wr); c = mix(c, MUD * (.8 + .5 * fine)[:, None], md * .8); ro = to(ro, .93, md); me = me * (1 - .9 * md); h = h + .00015 * md
    leather = np.isin(X["pi"], [i for i, s in enumerate(X["name"]) if s.startswith("buckle") and s.endswith("_end")])          # the loose strap ends count as buckles by their name but are leather
    c = c * (1 - .42 * (1 - .6 * wr) * (1 - np.clip(S["ao"] * 1.1, 0, 1)))[:, None]          # contact shadow, as paint.py would lay it on, but healed at the seams
    re = L["rear"]; l = c @ LUM; c = mix(c, (.0225 * np.clip(l / .030, .3, 3) ** .40)[:, None] * REAR, re * .92); me = to(me, np.minimum(me, .08), re); ro = to(ro, np.maximum(ro, .74), re)          # behind the face everything is soot and shadow
    r = dict(col=c, rough=np.clip(ro, .3, .97), metal=np.clip(me, 0, .82), h=h, shade=np.zeros(len(P)))
    if leather.any():
        from paint_cloth import leather as f; Y = {k: v[leather] if k != "name" else v for k, v in X.items()}; t = f(Y, mm)
        for k in r: r[k][leather] = t.get(k, dict(rough=.8, metal=0., h=0., shade=.5).get(k, 0))
    return r
