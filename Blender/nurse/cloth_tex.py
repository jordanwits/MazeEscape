"""Turns a draped garment (cache/<name>.npz) into a finished part: textures in ../textures/nurse and cache/final/<name>_cloth.npz.

    python cloth_tex.py top|trousers|cardigan [--res=4096] [--src=other.npz] [--out=folder]     about 40 s each at 4096

The atlas is the pattern itself, so threads never stretch. Every texel knows its place on the pattern (q, metres), on her body (P, A-pose), how far it is from each seam and how open
it lies (ao); fabric() functions below turn that into colour, roughness and thread height. Dirt goes where hands, floors and walls leave it, broken up by noise in space so it runs across seams."""
import os, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import noise3, ss
SRC = HERE + "/../source_cc0/polyhaven/"; OUT = HERE + "/../textures/nurse"
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def lin(r, g, b): c = np.array([r, g, b]) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def mix(a, b, t): t = np.clip(t, 0, 1); t = t[:, None] if np.ndim(t) else t; return a + (np.asarray(b) - a) * t
_r = np.random.default_rng(5); TURN = [np.linalg.qr(_r.normal(size=(3, 3)))[0] for _ in range(8)]
def fbm(p, octaves=4, seed=0, gain=.5):
    """layered noise, every layer turned another way: no stain gets straight edges"""
    p = np.asarray(p, float); r = 0; a = 1; s = 0
    for o in range(octaves): r = r + a * noise3(p @ TURN[(o + seed) % 8] * 2 ** o + 17.3 * o, seed + o); s += a; a *= gain
    return r / s
def org(P, freq, seed, octaves=4, warp=1.1):
    """stain shapes: noise bent by more noise"""
    Q = P * freq; w = np.stack([fbm(Q * .7 + 9.1 * k, 2, seed + 3 * k) for k in range(3)], 1); return fbm(Q + warp * w, octaves, seed + 11, .56)
def hash1(i, seed=0): x = np.sin(np.asarray(i, float) * 127.1 + seed * 311.7) * 43758.5453; return x - np.floor(x)
def ground(k, P, seed):
    """dirt rubbed into cloth: where there is little it clings to fewer threads, so a patch has neither an outline nor an airbrushed edge"""
    n = .34 * noise3(P @ TURN[1] * 34, seed) + .32 * noise3(P @ TURN[2] * 92, seed + 1) + .27 * noise3(P @ TURN[3] * 250, seed + 2) + .20 * noise3(P @ TURN[4] * 640, seed + 3); k = np.clip(k, 0, 1); return ss((1.30 * k - .62 + 1.05 * n * (.40 + 2.4 * k * (1 - k))) / .95 + .5) * ss(k / .16)
class Scan:
    """a scanned fabric as pure detail, brightness ratio and height, shrunk to the texel size"""
    def __init__(self, name, size, mm):
        d = cv2.imread(SRC + "%s/%s_diff_2k.jpg" % (name, name)).astype(np.float32)[..., ::-1] / 255; h = cv2.imread(SRC + "%s/%s_disp_2k.jpg" % (name, name), 0); h = cv2.resize(h.astype(np.float32), (d.shape[1], d.shape[0])); l = (d ** 2.2) @ np.array([.2126, .7152, .0722], np.float32); wide = lambda a: cv2.GaussianBlur(np.tile(a, (3, 3))[::8, ::8], (0, 0), 8)
        def flat(a): b = wide(a); n = b.shape[0] // 3; return cv2.resize(b[n:2 * n, n:2 * n], (a.shape[1], a.shape[0]))
        r, h = l / np.maximum(flat(l), 1e-3), h - flat(h); n = int(np.clip(round(size / mm), 16, d.shape[1])); self.r, self.h = (cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA) for a in (r, h / max(h.std(), 1e-6))); self.size, self.n = size, n
    def __call__(self, u, v):
        n = len(u); w = 4096; k = -(-n // w); f = lambda a, m: np.pad(np.mod(a / self.size * self.n, m), (0, k * w - n)).reshape(k, w).astype(np.float32); x, y = f(u, self.n), f(-v, self.n); wrap = lambda a: np.pad(a, ((0, 1), (0, 1)), "wrap"); return [cv2.remap(wrap(a), x, y, cv2.INTER_LINEAR).ravel()[:n] for a in (self.r, self.h)]
# ---------------------------------------------------------------- the garment and its atlas
def pack(boxes, pad):
    """shelves: (w, h) in metres -> scale, offsets, turned; the largest scale that fits a square"""
    def go(s):
        o = [None] * len(boxes); q = [(max(b) * s, min(b) * s, b[0] > b[1]) for b in boxes]; x = y = pad; row = 0          # stand every piece upright
        for i in sorted(range(len(q)), key=lambda i: -q[i][0]):
            h, w, t = q[i]
            if x + w + pad > 1: x = pad; y += row + pad; row = 0
            if x + w + pad > 1 or y + h + pad > 1: return None
            o[i] = (x, y, t); x += w + pad; row = max(row, h)
        return o
    a, b = .05, 5.
    for _ in range(40): m = (a + b) / 2; a, b = (m, b) if go(m) else (a, m)
    return a, go(a)
class Garment:
    def __init__(self, path, refine=1):
        q = np.load(path); self.q = q; self.names = [str(n) for n in q["names"]]; a = (q["co"].astype(float), q["tris"], q["uv"].astype(float), q["wid"], q["ptri"], q["pid"]); st = q["stand"].astype(float) if "stand" in q else a[0]
        for _ in range(refine):
            sys.path.append(HERE + "/../drifter")
            from surf import loop
            b = loop(*a); st = loop(st, *a[1:])[0]; a = b
        self.co, self.t, self.uv, self.wid, self.pt, self.pid = a; self.stand = st; self.n = kit.vertex_normals(self.co, self.t); self.ns = kit.vertex_normals(self.stand, self.t)
        self.boxes = []; self.lo = []
        for i in range(len(self.names)): u = self.uv[self.pid == i]; self.lo.append(u.min(0)); self.boxes.append(tuple(u.max(0) - u.min(0)))
        self.edges = {i: {k.split("|")[2]: q["uv"][q[k]].astype(float) for k in q.files if k.startswith("edge|%s|" % n)} for i, n in enumerate(self.names)}; self.patch = {k[6:]: q[k] for k in q.files if k.startswith("patch_") and q[k].dtype.kind == "f"}
    def atlas(self, R):
        self.s, self.o = pack(self.boxes, 10 / R); self.mm = 1 / self.s / R; w = np.zeros_like(self.uv)
        for i, (x, y, t) in enumerate(self.o): m = self.pid == i; u = (self.uv[m] - self.lo[i]) * self.s; u = np.c_[self.boxes[i][1] * self.s - u[:, 1], u[:, 0]] if t else u; w[m] = u + (x, y)
        self.auv = w; return self
def dist_edge(p, e):
    """distance to a polyline and the length along it"""
    e = np.asarray(e, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]; n = max(8, int(l[-1] / .0008)); s = np.linspace(0, l[-1], n); c = np.stack([np.interp(s, l, e[:, k]) for k in (0, 1)], 1); d, i = cKDTree(c).query(p, workers=3, distance_upper_bound=.06); return np.where(np.isfinite(d), d, .06), s[np.minimum(i, n - 1)]
def inside(poly, q):
    a = np.asarray(poly, float); b = np.roll(a, -1, 0); r = np.zeros(len(q), bool)
    for p0, p1 in zip(a, b):
        c = (p0[1] > q[:, 1]) != (p1[1] > q[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"): r ^= c & (q[:, 0] < p0[0] + (q[:, 1] - p0[1]) * (p1[0] - p0[0]) / (p1[1] - p0[1]))
    return r
def stitch(d, s, at, mm, step=.0036, wide=.00055):
    """a row of machine stitches parallel to an edge: how much thread covers the point"""
    w = max(wide, .75 * mm); return np.exp(-((d - at) / w) ** 2) * ss((.40 - np.abs(np.mod(s / step, 1) - .5)) / .12)
# ---------------------------------------------------------------- her fabrics. X: q pattern place, P place on the body, N normal, ao, piece name, seam distances. They return colour, roughness, height (metres)
TEAL, TEAL_PALE, TEAL_DEEP = lin(76, 103, 105), lin(134, 154, 151), lin(36, 55, 58); NAVY, NAVY_PALE, NAVY_DEEP = lin(60, 66, 83), lin(112, 117, 131), lin(27, 31, 41); COFFEE = lin(84, 62, 42)
MUD, MUD_DRY, DUST, GREASE, SOOT, FILM = lin(62, 55, 45), lin(106, 97, 83), lin(132, 123, 109), lin(34, 31, 27), lin(44, 42, 39), lin(80, 77, 68)
def noises(P, seed): return fbm(P * 3.3, 3, seed), fbm(P * 11, 4, seed + 3), fbm(P * 42, 3, seed + 7), fbm(P * 150, 2, seed + 11)
def pressed(k, P, seed): return np.clip(.62 * ground(k, P, seed) + .46 * ss(k / .9) * (.75 + .5 * fbm(P * 40, 3, seed + 9)), 0, 1)
GRIME = .42          # how much of the dirt is really laid on, 1 = as filthy as the Drifter. The user wanted her cleaner
def soil(c, r, col, k, cover=.80, rough=.93): k = np.clip(k, 0, 1) * GRIME; c = c * (1 - .34 * k)[:, None]; return c + (np.asarray(col) - c) * (cover * k ** 1.2)[:, None], r + (rough - r) * k
def spot(P, at, r): return np.exp(-(((P - np.array(at)) / np.array(r)) ** 2).sum(1))
def spill(P, u, v, u0, v0, r, seed):
    """a drink that ran down: a blot with a darker rim and two runs"""
    n = noise3(np.c_[u * 60, v * 60, 0 * u], seed) + .5 * noise3(np.c_[u * 170, v * 170, 0 * u], seed + 1); d = 1 - np.hypot((u - u0) / r, (v - v0) / (1.25 * r)) + .22 * n
    for k, (x, l, w) in enumerate(((.42, 2.3, .10), (-.20, 1.7, .07))): cx = u0 + x * r + .14 * r * np.sin((v - v0) * 90 + 2 * k); d = np.maximum(d, np.minimum((w * r - np.hypot(u - cx, np.maximum(v0 - (l - w) * r - v, 0))) / (w * r) * .6 + .10 * n, (v0 - v) / (.3 * r)))
    for x, y, z in ((1.5, .5, .16), (1.75, -.3, .09), (-1.35, .75, .12), (-1.5, -.6, .2), (.2, -2.9, .13), (1.2, -1.6, .08)): d = np.maximum(d, (1 - np.hypot(u - u0 - x * r, v - v0 - y * r) / (z * r) + .2 * n) * .5)
    return ss(d / .16), np.exp(-((d - .08) / .08) ** 2) * (d > -.1)
def creases(P, z, seed):
    """colour washed out along the sharp creases of cloth that dried in a heap: long broken lines, mostly slanting"""
    o = np.zeros(len(P))
    for k, (f, lean) in enumerate(((13, .5), (17, -.7), (24, .15))):          # three bundles of nearly straight lines, each broken up into short pieces
        a = np.arctan2(P[:, 1] + .02, P[:, 0]) * .15; t = (z * np.cos(lean) + a * np.sin(lean)) * f + .55 * noise3(P * 5, seed + k) + .12 * noise3(P * 26, seed + 3 + k); d = np.abs(t - np.round(t)) / f; o = np.maximum(o, np.exp(-(d / .0011) ** 2) * ss(-.25 + 1.9 * noise3(np.c_[a * 14, P[:, 1] * 3, np.round(t) * 3.7], seed + 6 + k)) * hash1(np.round(t), seed + k))
    return o
def scrub(X, G, mm, top):
    P, q, N, ao = X["P"], X["q"], X["N"], X["ao"]; n = len(q); b, m, s, f = noises(P, 21 if top else 51); u, v = q.T; w, h = X["scan"](u, v); z = P[:, 2]; back = N[:, 1] > .1
    weft = noise3(np.c_[u * 1500, v * 60, 0 * u], 3) * .5 + noise3(np.c_[u * 70, v * 1400, 0 * u], 4) * .5          # single thicker threads, running along and across
    seam = X["seam"]; fade = np.clip((.34 if top else .26) + .14 * b + .12 * m + .05 * s + .42 * np.exp(-(seam / .0030) ** 2) + .34 * X["crest"] + .30 * X["fold"] + (.12 if top else 0) * ss((z - 1.25) / .25), 0, 1); c = mix(np.tile(TEAL, (n, 1)), TEAL_PALE, fade); c = mix(c, TEAL_DEEP, np.clip(.62 * X["valley"] - .42 * X["fold"] + .42 * np.exp(-((seam - .0006) / .0011) ** 2), 0, .85)); c = c * np.clip(1 + .42 * (w - 1) + .09 * weft, .5, 1.5)[:, None]; r = np.full(n, .88)
    t = X["thread"]; crease = creases(P, z, 501); c = mix(c, TEAL_PALE, .34 * crease); c = mix(c, TEAL_PALE * 1.12, .80 * t); film = org(P * (1, 1, .7), 3.0, 401); c = mix(c, FILM * np.clip(1 + .3 * s + .3 * (w - 1), .5, 1.5)[:, None], GRIME * (.20 + .40 * ss((film + .22) / .55) + .10 * ss((s + .5 * f) / .7)))
    if top:
        neck = ss((.050 - X["neck"] + .010 * m) / .045); c = c * (1 - .30 * neck[:, None] * (1 - np.array([.80, .62, .42]))); arm = spot(P * (1, 0, 1) * np.sign(P[:, :1]) ** np.array([1, 0, 0]) if False else np.c_[np.abs(P[:, 0]), 0 * z, z], (.185, 0, 1.40), (.045, 1, .070)); sweat = np.clip(.8 * arm + .55 * spot(P, (0, .10, 1.42), (.07, .08, .10)) * back, 0, 1) * ss((.7 + m) / .8); e = np.exp(-((sweat - .42) / .10) ** 2); c = c * (1 - .15 * sweat)[:, None]; c = mix(c, c * 1.22 + .012, .40 * e)
        d, rim = spill(P, u, v, X["spill"][0], X["spill"][1], .026, 71); d, rim = d * (X["piece"] == X["spill"][2]), rim * (X["piece"] == X["spill"][2]); c = mix(c, COFFEE * np.clip(1 + .4 * (w - 1) + .5 * m, .5, 1.6)[:, None], .36 * d); c = mix(c, COFFEE * .55, .32 * rim)          # coffee, hours old
        k = .42 * ss((1.14 - z + .06 * m) / .16) + .75 * X["pocket"] * ss((s + .5) / .8) + .34 * ss((org(P, 6.5, 81) - .04) / .32) + .46 * spot(P, (-.03, -.12, 1.12), (.09, .10, .07)) + .28 * spot(P, (.10, .10, 1.36), (.09, .08, .12)); g = pressed(k, P, 91); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), GREASE, .35 + .3 * m), g, .50)
    else:
        side = np.sign(P[:, 0]); e = z - .020; up = .095 + .070 * ss((N[:, 1] + .2) / 1.) + .080 * fbm(P * 8, 3, 61) + .028 * s; k = np.exp(-(np.maximum(e, 0) / np.maximum(up, .016)) ** 1.2); wet = pressed(1.1 * k, P, 131); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), MUD_DRY, ss(.4 + .8 * m)), wet, .74)
        front = ss((.25 - N[:, 1]) / .6); knee = (1.0 * spot(P, (-.150, -.05, .545), (.060, .10, .075)) + .72 * spot(P, (.150, -.05, .520), (.055, .10, .060))) * front; seat = (.70 * spot(P, (-.09, .12, .93), (.085, .10, .090)) + .55 * spot(P, (.10, .12, .90), (.075, .10, .080))) * (1 - front)
        wipe = np.exp(-(np.abs(z - .78) / .15) ** 3) * ss((np.abs(P[:, 0]) - .07) / .06) * front * (.55 + .65 * noise3(np.c_[P[:, 0] * 60, P[:, 1] * 60, z * 7], 141)); k = np.clip(1.12 * knee + 1.1 * seat + .66 * wipe + .30 * ss((org(P * (1, 1, .55), 4.4, 151) + .04) / .4) + .24 * ss((.46 - z + .08 * m) / .30) + .34 * X["pocket"], 0, 1); g = pressed(k, P, 161); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), mix(np.tile(GREASE, (n, 1)), MUD_DRY, .35), ss(.5 + m)), g, .60); c = mix(c, MUD_DRY * 1.02, .26 * GRIME * g * ss((s + f) / .7))
        dr = kit.drops(P + .003 * np.stack([noise3(P * 170, 170 + j) for j in range(3)], 1), .017, .55, .0005, .0042, 4., .35, 17)[0] * ss((.42 - z) / .30) * (.35 + .65 * ss((N[:, 1] + .3) / .8)); c, r = soil(c, r, MUD_DRY * .82, .8 * dr, .75)
    c = mix(c, DUST, .03 + .05 * ss((b + .5 * s) / .6)); cr = 1 - np.abs(fbm(P * 26 + .8 * np.stack([noise3(P * 14, 200 + j) for j in range(3)], 1), 2, 211)); cr2 = 1 - np.abs(fbm(P * 58, 2, 221)); wrinkle = .00042 * ss((cr - .72) / .28) * ss(.5 + 1.2 * m) + .00012 * ss((cr2 - .70) / .3)          # cloth that was never ironed
    H = wrinkle + .000035 * h + .00002 * weft - .00055 * np.exp(-(seam / .0011) ** 2) + .00016 * t + X["lift"]; return c * (1 - .46 + .46 * np.clip(ao * 1.12, 0, 1))[:, None], np.clip(r - .05 * X["pocket"], .6, .97), H
def knit(X, G, mm):
    P, q, N, ao = X["P"], X["q"], X["N"], X["ao"]; n = len(q); b, m, s, f = noises(P, 301); u, v = q.T; z = P[:, 2]; rib = X["rib"]; along = X["along"]; W, H_ = .0042, .0033          # width of a column of stitches, height of a row
    wob = .0011 * noise3(np.c_[u * 26, v * 26, 0 * u], 311) + .00035 * noise3(np.c_[u * 160, v * 160, 0 * u], 312); a, c_ = np.where(rib, along[:, 0], u) + wob, np.where(rib, along[:, 1], v) + .7 * wob; col = np.floor(a / W); x = a / W - col - .5; leg = np.abs(x); y = c_ / H_ + 1.15 * leg + .10 * hash1(col, 3); row = np.floor(y); fy = y - row - .5
    st = np.exp(-((leg - .245) / .155) ** 2) * (.35 + .65 * np.cos(np.pi * np.clip(fy, -.5, .5)) ** .8); tone = hash1(col * 37 + row * 91, 5); rb = .5 + .5 * np.cos(2 * np.pi * a / (2 * W * 1.5)); sunk = np.where(rib, 0, np.exp(-((np.mod(a / (6 * W) + .5, 1) - .5) * 6 / .62) ** 2)); hgt = np.where(rib, .00045 * st + .00125 * rb, .00062 * st - .00095 * sunk); melange = noise3(np.c_[a * 240, c_ * 700, 0 * u], 321)
    seam = X["seam"]; fade = np.clip(.30 + .14 * b + .12 * m + .38 * X["crest"] + .32 * X["fold"] + .28 * ss((N[:, 2] - .2) / .6) + .14 * st + .20 * np.exp(-(seam / .004) ** 2), 0, 1); c = mix(np.tile(NAVY, (n, 1)), NAVY_PALE, fade); c = c * ((.50 + .62 * st) * np.where(rib, .55 + .58 * rb, 1 - .40 * sunk) * (.90 + .20 * tone) * (1 + .13 * melange))[:, None]; c = mix(c, NAVY_DEEP, np.clip(.60 * X["valley"] - .40 * X["fold"], 0, .85)); r = np.full(n, .95)
    film = org(P * (1, 1, .7), 3.2, 411); c = mix(c, FILM * .8 * (.6 + .5 * st)[:, None], GRIME * (.10 + .26 * ss((film + .22) / .55))); pill = kit.drops(P + .0012 * np.stack([noise3(P * 500, 330 + j) for j in range(3)], 1), .0085, .55, .0005, .0016, 3., .5, 33)[0] * ss((fbm(P * 7, 2, 341) + .25) / .5) * np.where(rib, .25, 1); c = mix(c, NAVY_PALE * 1.08, .55 * pill); fuzz = noise3(P * 900, 351)
    cuff = np.clip(X["cuff"], 0, 1); front = X["band"]; elbow = spot(np.c_[np.abs(P[:, 0]), P[:, 1:]], (0.387, 0.066, 1.274), (.055, .055, .075)); k = np.clip(.46 * cuff * ss((m + .5) / 1.) + .42 * front * ss((.8 * m + s + .5) / .9) + .62 * elbow + .62 * X["pocket"] * ss((m + .5 * s + .75) / 1.1) + .40 * ss((1.04 - z + .06 * m) / .18) + .30 * spot(P, (-.12, .11, 1.42), (.09, .08, .13)) + .34 * ss((org(P, 6., 361) - .02) / .34), 0, 1)
    g = pressed(k, P, 371); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), GREASE, ss(.55 + .7 * m)), g * (1.12 - .42 * st), .62); du = ss((N[:, 2] - .15) / .6) * ss(.55 + .7 * b + .4 * s); c = mix(c, DUST, .05 + .14 * du * (.45 + .55 * st)); hole = np.maximum(X["hole"], X["slit"]); c = c * (1 - .93 * hole)[:, None]; loose = X["loose"]; c = mix(c, NAVY_PALE, .7 * loose * (1 - hole))
    return c * (1 - .44 + .44 * np.clip(ao * 1.12, 0, 1))[:, None], r, hgt * (1 - hole) + .00022 * pill + .00005 * fuzz - .0016 * hole - .0008 * np.exp(-(seam / .0014) ** 2) + X["lift"] + .0004 * loose
# ---------------------------------------------------------------- what every texel needs to know
def features(name, G, piece_id, q, P, mm):
    """distances to seams, hems and pockets on one pattern piece"""
    nm = G.names[piece_id]; E = G.edges[piece_id]; n = len(q); X = {k: np.zeros(n) for k in ("thread", "lift", "pocket", "cuff", "band", "hole", "loose")}; X["seam"] = np.full(n, .06); X["neck"] = np.full(n, .06); hem = lambda e: any(k in e for k in ("hem", "bottom", "vent", "open", "outer", "front", "cf", "neck", "face"))
    for e, l in E.items():
        d, s = dist_edge(q, l)
        if "neck" in e: X["neck"] = np.minimum(X["neck"], d)
        if name == "cardigan": X["seam"] = np.minimum(X["seam"], d)
        elif hem(e): w = .022 if "neck" in e or "face" in e else .020; X["thread"] = np.maximum(X["thread"], stitch(d, s, w, mm)); X["lift"] = np.maximum(X["lift"], .00055 * ss((w + .0012 - d) / .0016)); X["seam"] = np.minimum(X["seam"], np.maximum(d - .0008, 0) + .004)
        else: X["seam"] = np.minimum(X["seam"], d); X["thread"] = np.max([X["thread"], stitch(d, s, .0052, mm), stitch(d, s, .0098, mm)], 0) if not e.startswith(("under", "inseam")) else X["thread"]
    for k, poly in G.patch.items():
        own = str(G.q["on_" + k]) if "on_" + k in G.q.files else k if k in G.names else k.replace("pocket", "front") if name == "cardigan" else ("front" if name == "top" else None)
        if own is not None and own != nm: continue
        poly = np.asarray(poly, float); top = poly[:, 1].max(); d, s = dist_edge(q, np.r_[poly, poly[:1]]); i = inside(poly, q); lid = i & (q[:, 1] > top - .030); X["lift"] = X["lift"] + np.where(i, .00085 * ss(d / .0014), 0) + np.where(lid, .0005 * ss((q[:, 1] - top + .024) / .0014), 0); mouth = np.exp(-((q[:, 1] - top) / .030) ** 2) * ss((.022 + i * .06 - d) / .02); X["pocket"] = np.maximum(X["pocket"], mouth); X["seam"] = np.minimum(X["seam"], np.where(i, d + .0012, np.where(q[:, 1] < top + .002, d, .06)))
        if name != "cardigan": X["thread"] = np.maximum(X["thread"], i * np.maximum(stitch(d, s, .0022, mm), stitch(np.abs(q[:, 1] - top), q[:, 0], .024, mm))); X["thread"] = np.maximum(X["thread"], i * (d > .001) * stitch(d, s, .0072, mm) * (q[:, 1] < top - .001) * .8)
    X["piece"] = np.full(n, piece_id); return X
def rows(name, G, i, q):
    """ribbed pieces of the cardigan: across the ribs, along them"""
    nm = G.names[i]; b = np.ptp(G.uv[G.pid == i], axis=0); r = any(k in nm for k in ("rib", "cuff", "band", "hem")); return r, (np.c_[q[:, 1], q[:, 0]] if r and "band" in nm and b[0] > b[1] else q)
def build(name, src=None, R=4096, out=OUT, refine=1):
    t0 = time.time(); G = Garment(src or HERE + "/cache/%s.npz" % name, refine).atlas(R); mm = G.mm; print("%s: %d triangles, %.2f mm per texel, pieces %s" % (name, len(G.t), mm * 1e3, G.names), flush=True)
    elbow = elbow_of(G) if name == "cardigan" else None
    # light and shape at the vertices
    L = [(G.co, G.t)] + [(q["co"].astype(float), q["tris"]) for q in (np.load(HERE + "/cache/%s.npz" % k) for k in ("top", "trousers", "cardigan") if k != name and k not in os.environ.get("WITHOUT", "") and os.path.exists(HERE + "/cache/%s.npz" % k)) if "co" in q]; b = np.load(HERE + "/cache/body_L1.npz"); L.append((b["co"], b["tris"])); o = np.cumsum([0] + [len(c) for c, _ in L]); B = kit.BVH(np.concatenate([c for c, _ in L]), np.concatenate([t + a for (_, t), a in zip(L, o)])); ao = B.ao(G.co + G.n * .0010, G.n, 48, tmax=.16)
    from surf import adjacency; import scipy.sparse as sp
    A, _ = adjacency(G.t, len(G.co)); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; x = G.co.copy()
    for _ in range(30): x = .5 * x + .5 * (D @ x)
    bend = ((G.co - x) * G.n).sum(1); w_ = x.copy()
    for _ in range(170): w_ = .3 * w_ + .7 * (D @ w_)
    wide = ((x - w_) * G.n).sum(1)
    for _ in range(3): bend, ao = .5 * bend + .5 * (D @ bend), .5 * ao + .5 * (D @ ao)
    at = np.concatenate([G.co[G.wid], G.n[G.wid], G.uv, ao[G.wid][:, None], bend[G.wid][:, None], wide[G.wid][:, None]], 1).astype(np.float32); img, tid = kit.raster(G.auv[G.pt] * (1, 1), at[G.pt], R, R); cov = tid >= 0; own = np.where(cov, G.pid[G.pt[np.maximum(tid, 0), 0]], -1); print("  measured %.1fs, %.0f%% of the map used" % (time.time() - t0, 100 * cov.mean()), flush=True)
    col, ro, hi, occ = np.zeros((R, R, 3), np.float32), np.ones((R, R), np.float32), np.zeros((R, R), np.float32), np.ones((R, R), np.float32); scan = Scan("rough_linen", .42, mm) if name != "cardigan" else None; ex = dict(np.load(HERE + "/cache/%s_marks.npz" % name, allow_pickle=True)) if os.path.exists(HERE + "/cache/%s_marks.npz" % name) else {}
    for i in range(len(G.names)):
        ys, xs = np.nonzero(own == i)
        for k in range(0, len(ys), 1 << 20):
            y, x_ = ys[k:k + (1 << 20)], xs[k:k + (1 << 20)]; a = img[y, x_].astype(float); P, N, q = a[:, :3], unit(a[:, 3:6]), a[:, 6:8]; X = features(name, G, i, q, P, mm); X.update(P=P, N=N, q=q, ao=np.clip(a[:, 8], 0, 1), crest=ss(a[:, 9] / .0045), valley=ss(-a[:, 9] / .0045), fold=np.clip(a[:, 10] / .0060, -1, 1), scan=scan)
            if name == "cardigan": r, al = rows(name, G, i, q); X["rib"] = np.full(len(q), r); X["along"] = al; X["cuff"] = np.full(len(q), float("cuff" in G.names[i])) + ss((1.115 - P[:, 2]) / .04) * ("sleeve" in G.names[i]) * .5; X["band"] = np.full(len(q), float("band" in G.names[i])); X["slit"] = np.max([ss((.0105 - np.abs(q[:, 0] - (1.621 - b_))) / .0008) * ss((.0011 - np.abs(q[:, 1] - .015)) / .0006) for b_ in BUTTONS], 0) * X["band"]; h = P - elbow; d = np.linalg.norm(h * (1, 1, .8), axis=1) + .0035 * noise3(P * 260, 401); X["hole"] = ss((.0085 - d) / .0025); X["loose"] = np.exp(-((d - .0105) / .0030) ** 2) * ss(.6 + noise3(P * 700, 402)); c, r_, h_ = knit(X, G, mm)
            else: X["spill"] = (-.020, .262, G.names.index("front") if "front" in G.names else -1); c, r_, h_ = scrub(X, G, mm, name == "top")
            col[y, x_], ro[y, x_], hi[y, x_], occ[y, x_] = np.clip(c, .002, .85), np.clip(r_, .1, .98), h_, np.clip(.18 + .82 * X["ao"], 0, 1)
    print("  painted %.1fs" % (time.time() - t0), flush=True)
    # maps: relief as a normal map (green up), empty space filled from the nearest thread
    gy, gx = np.gradient(hi, mm); same = np.ones((R, R), bool)
    for ax in (0, 1): d = own != np.roll(own, 1, ax); same &= ~d & ~np.roll(d, -1, ax)
    ts = unit(np.dstack([np.where(same, -gx, 0), np.where(same, gy, 0), np.ones((R, R))])); _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x_ = np.nonzero(cov); j = np.zeros(l.max() + 1, np.int64); j[l[y, x_]] = np.arange(len(y)); j = j[l[~cov]]; os.makedirs(out, exist_ok=True); tx = "Scrub_" + name.capitalize() if name != "cardigan" else "Cardigan"
    def save(a, kind): a = np.clip(a * 255 + .5, 0, 255).astype(np.uint8); a[~cov] = a[y[j], x_[j]]; cv2.imwrite("%s/%s_%s.png" % (out, tx, kind), a[..., [2, 1, 0]] if a.shape[2] == 3 else a[..., [2, 1, 0, 3]], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    save(np.where(col <= .0031308, 12.92 * col, 1.055 * np.power(np.maximum(col, 1e-9), 1 / 2.4) - .055), "BaseColor"); save(ts * .5 + .5, "Normal"); save(np.dstack([0 * ro, occ, 0 * ro, 1 - ro]), "MOS")
    # the part: pattern vertices with shared normals, an inner side and a rim, so open edges have a thickness
    th = .0030 if name == "cardigan" else .0011; v, nv = G.wid, len(G.uv); e = np.concatenate([G.pt[:, [0, 1]], G.pt[:, [1, 2]], G.pt[:, [2, 0]]]); w = np.sort(G.wid[e], 1); key = w[:, 0].astype(np.int64) * len(G.co) + w[:, 1]; _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); rim = e[cnt[inv.reshape(-1)] == 1]; t = np.concatenate([G.pt, G.pt[:, [0, 2, 1]] + nv, np.c_[rim[:, 1], rim[:, 0], rim[:, 0] + nv], np.c_[rim[:, 1], rim[:, 0] + nv, rim[:, 1] + nv]])
    two = lambda c, n: np.r_[c[v], (c - n * th)[v]].astype(np.float32); nn = lambda n: np.r_[n[v], -n[v]].astype(np.float32); os.makedirs(HERE + "/cache/final", exist_ok=True); np.savez((HERE + "/cache/final" if out == OUT else out) + "/%s_cloth.npz" % name, co=two(G.co, G.n), stand=two(G.stand, G.ns), nrm=nn(G.n), nrm_stand=nn(G.ns), tris=t.astype(np.int32), uv=np.r_[G.auv, G.auv].astype(np.float32), kind="cloth", tex=tx); print("  done %.1fs" % (time.time() - t0), flush=True)
BUTTONS = (.030, .130, .230, .330, .430)          # metres up her left front band; the holes lie at the same heights on the right one
def elbow_of(G):
    """where the back of her left elbow lies on the sleeve, A-pose"""
    p = np.load(HERE + "/cache/pose.npz"); n = [str(x) for x in p["names"]]; e, h = (p["heads"][n.index("mixamorig:Left" + k)] for k in ("ForeArm", "Hand")); ax = unit(h - e); c = G.co[G.wid[G.pid == G.names.index("sleeve_l")]]; s = (c - e) @ ax; j = np.nonzero(np.abs(s) < .012)[0]; return c[j[np.argmax((c[j] - e - s[j, None] * ax) @ np.array([.25, .95, .1]))]]
ELBOW_OLD = (0.387, 0.066, 1.274)          # the hole in the left elbow, A-pose
def buttons():
    """five dark horn buttons sewn to her left band, one hangs loose and turned"""
    q = np.load(HERE + "/cache/cardigan.npz"); i = [str(n) for n in q["names"]].index("band"); pt = q["ptri"]; pt = pt[q["pid"][pt[:, 0]] == i]; T = np.linspace(0, 2 * np.pi, 25)[:-1]; prof = [(0, .0016), (.0062, .0016), (.0074, .0028), (.0090, .0031), (.0101, .0022), (.0103, .0008), (.0098, 0)]          # radius, height
    V = np.array([(r * np.cos(a), r * np.sin(a), h) for r, h in prof for a in T]); k = len(T); F = np.array([f for j in range(len(prof) - 1) for a in range(k) for f in ((j * k + a, (j + 1) * k + a, (j + 1) * k + (a + 1) % k), (j * k + a, (j + 1) * k + (a + 1) % k, j * k + (a + 1) % k))]); th = [(x, y) for x in (-.0019, .0019) for y in (-.0019, .0019)]
    S = np.array([(x + .0010 * np.cos(a), y + .0010 * np.sin(a), .00175) for x, y in th for a in T[::4]] ); SF = np.array([(6 * j, 6 * j + a, 6 * j + a + 1) for j in range(4) for a in range(1, 5)]) + len(V); X = np.array([(-.0024, -.0013, .0021), (-.0013, -.0024, .0021), (.0024, .0013, .0021), (.0013, .0024, .0021), (-.0024, .0013, .0022), (-.0013, .0024, .0022), (.0024, -.0013, .0022), (.0013, -.0024, .0022)]); XF = np.array([(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]) + len(V) + len(S); L = np.r_[V, S, X]; LF = np.r_[F, SF, XF]; col = np.r_[np.tile(lin(58, 44, 33), (len(V), 1)), np.tile(lin(8, 7, 6), (len(S), 1)), np.tile(lin(120, 124, 134), (len(X), 1))]; col[:len(V)] *= (.8 + .5 * noise3(V * (300, 90, 0), 5))[:, None]; out = {}
    for key in ("co", "stand"):
        c = q[key].astype(float); n = kit.vertex_normals(c, q["tris"]); O = []
        for j, u in enumerate(BUTTONS):
            p = np.array([u, .015]); a, b_, d = (q["uv"][pt[:, m]] for m in range(3)); w = np.linalg.solve(np.stack([np.r_["1,2,0", a, np.ones(len(a))], np.r_["1,2,0", b_, np.ones(len(a))], np.r_["1,2,0", d, np.ones(len(a))]], 2), np.r_[p, 1][None, :, None])[..., 0]; f = np.argmax(w.min(1)); W = q["wid"][pt[f]]; at, nn = w[f] @ c[W], unit(w[f] @ n[W]); e = c[W]; tu = unit(np.cross(nn, unit(np.cross(e[1] - e[0], nn)))); nn = unit(nn + (np.array([0, 0, -.45]) if j == 1 else 0) + .06 * np.sin([3. * j, 5. * j, 7. * j])); tu = unit(tu - (tu @ nn) * nn); tv = np.cross(nn, tu); O.append(at + nn * .0024 + L[:, :1] * tu + L[:, 1:2] * tv + L[:, 2:] * nn)
        out[key] = np.concatenate(O).astype(np.float32)
    m = len(BUTTONS); np.savez(HERE + "/cache/final/cardigan_buttons.npz", tris=np.concatenate([LF + j * len(L) for j in range(m)]).astype(np.int32), uv=np.zeros((m * len(L), 2), np.float32), col=np.tile(col, (m, 1)).astype(np.float32), rough=.42, metal=0., kind="hard", **out); print("buttons", m * len(LF), "triangles")
if __name__ == "__main__":
    kw = dict(a[2:].split("=", 1) for a in sys.argv[2:]); buttons() if sys.argv[1] == "buttons" else build(sys.argv[1], kw.get("src"), int(kw.get("res", 4096)), kw.get("out", OUT))
