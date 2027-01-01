"""Turns a draped garment (cache/<name>.npz) into a finished part: textures in ../textures/trucker and cache/final/<name>_cloth.npz.

    python cloth_tex.py shirt|undershirt|vest|jeans [--res=4096] [--src=other.npz] [--out=folder]     about 40 s each at 4096

The atlas is the pattern itself, so threads never stretch and the check of the flannel runs along the grain as on a real shirt. Every texel knows its place on the pattern (q, metres), on his body (P, A-pose), how far it is
from each seam and how open it lies (ao); the fabric functions turn that into colour, roughness and thread height. Dirt goes where hands, floors and engines leave it, broken up by noise in space so it runs across seams."""
import os, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import noise3, ss
SRC = HERE + "/../source_cc0/polyhaven/"; OUT = HERE + "/../textures/trucker"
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
    e = np.asarray(e, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]; n = max(8, int(l[-1] / .0008)); s = np.linspace(0, l[-1], n); c = np.stack([np.interp(s, l, e[:, k]) for k in (0, 1)], 1); d, i = cKDTree(c).query(p, workers=2, distance_upper_bound=.06); return np.where(np.isfinite(d), d, .06), s[np.minimum(i, n - 1)]
def inside(poly, q):
    a = np.asarray(poly, float); b = np.roll(a, -1, 0); r = np.zeros(len(q), bool)
    for p0, p1 in zip(a, b):
        c = (p0[1] > q[:, 1]) != (p1[1] > q[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"): r ^= c & (q[:, 0] < p0[0] + (q[:, 1] - p0[1]) * (p1[0] - p0[0]) / (p1[1] - p0[1]))
    return r
def stitch(d, s, at, mm, step=.0036, wide=.00055):
    """a row of machine stitches parallel to an edge: how much thread covers the point"""
    w = max(wide, .75 * mm); return np.exp(-((d - at) / w) ** 2) * ss((.40 - np.abs(np.mod(s / step, 1) - .5)) / .12)# ---------------------------------------------------------------- his fabrics. X: q pattern place, P place on the body, N normal, ao, seam distances. They return colour, roughness, height (metres)
GREEN, BAND, CREAM = lin(51, 70, 47), lin(24, 30, 26), lin(172, 162, 132); OLIVE, OLIVE_PALE, OLIVE_DEEP = lin(66, 64, 43), lin(99, 95, 70), lin(33, 33, 24); LINING, WADDING = lin(62, 60, 50), lin(150, 146, 136)
DENIM, DENIM_PALE, DENIM_DEEP, GOLD = lin(50, 59, 75), lin(116, 126, 138), lin(26, 31, 42), lin(150, 112, 62); COTTON = lin(178, 172, 156)
MUD, MUD_DRY, DUST, GREASE, SOOT, FILM = lin(66, 56, 44), lin(110, 98, 80), lin(134, 123, 104), lin(30, 27, 23), lin(42, 39, 35), lin(82, 76, 63)
GRIME = .62          # how much of the dirt is really laid on, 1 = as filthy as the Drifter
def noises(P, seed): return fbm(P * 3.3, 3, seed), fbm(P * 11, 4, seed + 3), fbm(P * 42, 3, seed + 7), fbm(P * 150, 2, seed + 11)
def pressed(k, P, seed): return np.clip(.62 * ground(k, P, seed) + .46 * ss(k / .9) * (.75 + .5 * fbm(P * 40, 3, seed + 9)), 0, 1)
def soil(c, r, col, k, cover=.80, rough=.93): k = np.clip(k, 0, 1) * GRIME; c = c * (1 - .34 * k)[:, None]; return c + (np.asarray(col) - c) * (cover * k ** 1.2)[:, None], r + (rough - r) * k
def spot(P, at, r): return np.exp(-(((P - np.array(at)) / np.array(r)) ** 2).sum(1))
def two(P, at, r): return spot(np.c_[np.abs(P[:, 0]), P[:, 1:]], at, r)
def light(c, ao, a=.46): return c * (1 - a + a * np.clip(ao * 1.12, 0, 1))[:, None]
SETT = [(3.0, 2), (26., 0), (3.5, 1), (5.0, 0), (25., 1), (5.0, 0), (3.5, 1), (26., 0)]; PERIOD = sum(w for w, _ in SETT) / 1000          # one repeat of the check in millimetres: cream line, green, thin dark, green, dark band and back
def yarn(t, seed):
    """colour of the thread at place t across the check, metres; edges as sharp as the weave"""
    m = np.mod(t, PERIOD) * 1000; w = np.cumsum([0] + [a for a, _ in SETT]); k = np.clip(np.searchsorted(w, m, "right") - 1, 0, len(SETT) - 1); return np.array([GREEN, BAND, CREAM])[np.array([c for _, c in SETT])[k]] * (.93 + .14 * hash1(np.floor(t / .0009), seed))[:, None]
def flannel(X, mm):
    P, q, N, ao = X["P"], X["q"], X["N"], X["ao"]; n = len(q); b, m, s, f = noises(P, 21); u, v = q.T; w, h = X["scan"](u, v); z = P[:, 2]; seam = X["seam"]
    wob = .0008 * noise3(np.c_[u * 22, v * 22, 0 * u], 6); lam = .0024; tw = .5 + .5 * np.sin(2 * np.pi * (u + v) / lam) if mm < .0009 else np.full(n, .5); a = np.clip(.5 + (tw - .5) * .75, 0, 1); c = yarn(u + wob - X["shift"][0], 3) * (1 - a)[:, None] + yarn(v + wob * .7 - X["shift"][1], 4) * a[:, None]
    nap = noise3(np.c_[u * 700, v * 260, 0 * u], 7) * .5 + noise3(np.c_[u * 240, v * 90, 0 * u], 8) * .5; fade = np.clip(.16 + .12 * b + .10 * m + .05 * s + .30 * X["crest"] + .22 * X["fold"] + .30 * np.exp(-(seam / .003) ** 2) + .22 * X["rub"], 0, 1); g = (c @ np.array([.3, .59, .11]))[:, None]; c = mix(c, (g * .55 + c * .45) * 1.30 + .030, .62 * fade); c = c * np.clip(1 + .30 * (w - 1) + .11 * nap, .5, 1.5)[:, None]; c = c * (1 - .42 * np.clip(.7 * X["valley"] - .4 * X["fold"], 0, 1))[:, None]; r = np.full(n, .95)
    t = X["thread"]; c = mix(c, lin(116, 122, 98), .55 * t)
    arm = two(P, (.255, .01, 1.36), (.060, .10, .075)); sweat = np.clip(.75 * arm + .40 * spot(P, (0, -.24, 1.30), (.075, .06, .10)) + .45 * spot(P, (0, .10, 1.42), (.09, .08, .12)), 0, 1) * ss((.7 + m) / .8); e = np.exp(-((sweat - .42) / .10) ** 2); c = c * (1 - .20 * sweat)[:, None]; c = mix(c, c * 1.18 + .012, .35 * e)
    belly = spot(P, (0, -.27, 1.13), (.17, .12, .085)); k = np.clip(.62 * belly * ss((m + .5) / .9) + .62 * X["cuff"] * ss((m + .55) / 1.) + .48 * X["pocket"] * ss((s + .6) / .9) + .40 * two(P, (.455, .05, 1.27), (.06, .06, .07)) + .30 * ss((org(P, 6.0, 81) - .02) / .34) + .22 * X["placket"], 0, 1)
    k2 = pressed(k, P, 91); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), GREASE, ss(.5 + .8 * m)), k2, .66); film = org(P * (1, 1, .7), 3.0, 401); c = mix(c, FILM * np.clip(1 + .3 * s, .5, 1.5)[:, None], GRIME * (.08 + .22 * ss((film + .22) / .55))); c = mix(c, DUST, .03 + .10 * ss((N[:, 2] - .3) / .6) * ss(.5 + b))
    pill = kit.drops(P + .0012 * np.stack([noise3(P * 500, 330 + j) for j in range(3)], 1), .0095, .5, .0004, .0012, 3., .5, 33)[0] * ss((fbm(P * 7, 2, 341) + .2) / .5); c = mix(c, c * 1.25 + .01, .5 * pill)
    H = .00004 * h + .00006 * nap + .00005 * (tw - .5) - .0006 * np.exp(-(seam / .0012) ** 2) + .00016 * t + .00014 * pill + X["lift"]; return light(c, ao), np.clip(r, .6, .98), H
def cotton(X, mm):
    P, q, N, ao = X["P"], X["q"], X["N"], X["ao"]; n = len(q); b, m, s, f = noises(P, 61); u = q[:, 0]; rib = .5 + .5 * np.cos(2 * np.pi * u / .0034); c = np.tile(COTTON, (n, 1)) * (.78 + .24 * rib)[:, None] * (1 + .08 * m + .06 * f)[:, None]; k = np.clip(.35 + .5 * ss((.03 - X["seam"]) / .03) + .3 * m, 0, 1); c = mix(c, lin(140, 118, 84), .30 * k); c, r = soil(c, np.full(n, .95), FILM, .55 * k * ss(.5 + s), .6); return light(c, ao), r, .00032 * rib + .00006 * f + X["lift"]
def quilt(X, mm):
    """the vest's shell: thin tight cloth over wadding, rubbed pale on the bulges, small puckers running into the quilting"""
    P, q, N, ao = X["P"], X["q"], X["N"], X["ao"]; n = len(q); b, m, s, f = noises(P, 121); u, v = q.T; w, h = X["scan"](u, v); z = P[:, 2]; d, al = X["quilt"], X["along"]; side = N[:, 1]; back = ss((side + .1) / .6)
    near = np.exp(-(d / .013) ** 2); puck = noise3(np.c_[al * 150, d * 30, 0 * u + 3.1 * X["row"]], 131) * near + .5 * noise3(np.c_[al * 330, d * 50, 0 * u + 7.7 * X["row"]], 132) * near ** 1.5; cr = 1 - np.abs(fbm(P * 30 + .8 * np.stack([noise3(P * 14, 200 + j) for j in range(3)], 1), 2, 211)); crease = ss((cr - .72) / .28) * ss(.4 + 1.1 * m) * (1 - near)
    fade = np.clip(.26 + .14 * b + .12 * m + .05 * s + .40 * ss((d - .010) / .03) * ss(.4 + .8 * m) + .26 * X["crest"] + .45 * np.exp(-(X["edge"] / .0045) ** 2) + .22 * back * ss((z - 1.3) / .15) + .18 * puck + .16 * crease, 0, 1); c = mix(np.tile(OLIVE, (n, 1)), OLIVE_PALE, fade); c = mix(c, OLIVE_DEEP, np.clip(.72 * np.exp(-(d / .0032) ** 2) + .40 * near * ss(-puck + .1) + .45 * X["valley"], 0, .9)); c = c * np.clip(1 + .22 * (w - 1), .6, 1.4)[:, None]; r = .88 - .06 * ss((d - .012) / .03) + .05 * m
    st = np.exp(-(d / max(.0006, .75 * mm)) ** 2) * ss((.42 - np.abs(np.mod(al / .0034, 1) - .5)) / .12); t = np.maximum(st, X["thread"]); c = mix(c, OLIVE_PALE * .92, .60 * t)
    k = np.clip(.85 * X["pocket"] * ss((s + .7) / .9) + .55 * np.exp(-(X["edge"] / .022) ** 2) * ss((m + .55) / 1.) + .50 * ss((1.10 - z + .05 * m) / .14) + .45 * spot(P, (.10, .12, 1.36), (.12, .08, .12)) + .40 * ss((org(P, 5.5, 141) - .02) / .34) + .30 * near * ss(m + .5), 0, 1); g = pressed(k, P, 161); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), GREASE, ss(.45 + .8 * m)), g, .66)
    film = org(P * (1, 1, .7), 3.1, 411); c = mix(c, FILM * np.clip(1 + .3 * s, .5, 1.5)[:, None], GRIME * (.08 + .26 * ss((film + .22) / .55))); c = mix(c, DUST, .04 + .22 * ss((N[:, 2] - .25) / .6) * ss(.5 + b + .3 * s)); hole = X["hole"]; c = mix(c, WADDING * (.75 + .5 * noise3(P * 420, 171))[:, None], hole); c = mix(c, OLIVE_PALE * 1.1, .7 * X["loose"] * (1 - hole))
    H = .00003 * h + .00075 * puck + .00030 * crease - .0011 * np.exp(-(d / .0016) ** 2) + .00015 * t + X["lift"] - .0012 * hole + .0007 * hole * noise3(P * 500, 172) - .0006 * np.exp(-(X["seam"] / .0012) ** 2); return light(c, ao, .5), np.clip(r + .2 * hole, .45, .97), H
def lining(X, mm):
    P, q, ao = X["P"], X["q"], X["ao"]; n = len(q); b, m, s, f = noises(P, 181); w, h = X["scan"](*q.T); c = np.tile(LINING, (n, 1)) * np.clip(1 + .3 * (w - 1) + .12 * m + .08 * b, .5, 1.5)[:, None]; c, r = soil(c, np.full(n, .80), GREASE, pressed(.35 + .3 * m, P, 191), .5); d = X["quilt"]; c = c * (1 - .35 * np.exp(-(d / .003) ** 2))[:, None]; return light(c, ao, .55), r, .00004 * h - .0008 * np.exp(-(d / .002) ** 2) + X["lift"]
def denim(X, mm):
    P, q, N, ao = X["P"], X["q"], X["N"], X["ao"]; n = len(q); b, m, s, f = noises(P, 51); u, v = q.T; w, h = X["scan"](u, v); z = P[:, 2]; front = ss((.25 - N[:, 1]) / .6); seam = X["seam"]; slub = noise3(np.c_[u * 1500, v * 40, 0 * u], 3); lam = .0026; tw = np.sin(2 * np.pi * (u + .55 * v) / lam) * min(1, .0009 / mm)
    x = np.abs(P[:, 0]); th = np.exp(-((x - .135) / .062) ** 2) * ss((z - .52) / .14) * ss((.90 - z) / .08) * front; kn = two(P, (.160, -.05, .52), (.06, .10, .085)) * front; se = two(P, (.10, .12, .90), (.085, .10, .085)) * (1 - front); sh = np.exp(-((x - .19) / .05) ** 2) * ss((.46 - z) / .1) * ss((z - .12) / .1) * front
    wh = 0.
    for k, (a0, z0) in enumerate(((.18, .905), (.30, .880), (.42, .852), (.12, .925))): t_ = (z - z0) + (x - .03) * -a0 + .007 * noise3(np.c_[x * 26, 0 * x + k, np.sign(P[:, 0])], 63 + k); wh = np.maximum(wh, np.exp(-(t_ / .0052) ** 2) * ss((x - .02) / .03) * ss((.20 - x) / .06) * front * (.55 + .5 * hash1(k, 5)))
    fade = np.clip(.12 + .34 * th + .38 * kn + .30 * se + .14 * sh + .10 * b + .09 * m + .05 * s + .42 * wh + .34 * X["crest"] + .25 * X["fold"] + .45 * np.exp(-(seam / .0032) ** 2) * ss(s + .75), 0, 1); c = mix(np.tile(DENIM, (n, 1)), DENIM_PALE, fade); c = mix(c, DENIM_DEEP, np.clip(.70 * X["valley"] - .3 * fade + .55 * np.exp(-((seam - .0008) / .0014) ** 2) - .25 * X["fold"], 0, .9)); c = c * np.clip(1 + .44 * (w - 1) + .10 * slub + .16 * tw, .5, 1.6)[:, None]; r = np.full(n, .92)
    t = X["thread"]; c = mix(c, GOLD * (.85 + .3 * hash1(np.floor(u * 400) + np.floor(v * 400), 9))[:, None], .80 * t)
    e = z - .025; up = .085 + .060 * ss((N[:, 1] + .2) / 1.) + .075 * fbm(P * 8, 3, 61) + .028 * s; k = np.exp(-(np.maximum(e, 0) / np.maximum(up, .016)) ** 1.2); wet = pressed(1.1 * k, P, 131); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), MUD_DRY, ss(.4 + .8 * m)), wet, .78)
    wipe = np.exp(-(np.abs(z - .80) / .12) ** 3) * ss((x - .09) / .06) * front * (.5 + .7 * noise3(np.c_[P[:, 0] * 60, P[:, 1] * 60, z * 7], 141)); g = np.clip(.85 * two(P, (.160, -.05, .53), (.065, .10, .08)) * front + .80 * se + .95 * wipe + .55 * X["pocket"] + .30 * ss((org(P * (1, 1, .55), 4.4, 151) + .04) / .4) + .22 * ss((.46 - z + .08 * m) / .30), 0, 1); g = pressed(g, P, 161); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), GREASE, ss(.35 + .9 * m + .6 * (wipe > .3))), g, .68)
    dr = kit.drops(P + .003 * np.stack([noise3(P * 170, 170 + j) for j in range(3)], 1), .017, .5, .0005, .0040, 4., .35, 17)[0]; c, r = soil(c, r, MUD_DRY * .82, .8 * dr * ss((.42 - z) / .30), .75); c, r = soil(c, r, GREASE, .7 * dr * ss((z - .60) / .1) * front * ss(m + .1), .8); film = org(P * (1, 1, .7), 3.2, 421); c = mix(c, FILM * np.clip(1 + .3 * s, .5, 1.5)[:, None], GRIME * (.08 + .22 * ss((film + .22) / .55))); c = mix(c, DUST, .03 + .05 * ss((b + .5 * s) / .6))
    H = .00005 * h + .00004 * tw + .00003 * slub - .0008 * np.exp(-(seam / .0014) ** 2) + .0002 * t + X["lift"] + .0004 * ss(np.sin(2 * np.pi * X["along"] / .012) * .5 + .3) * np.exp(-(seam / .009) ** 2) * (seam < .05); return light(c, ao), np.clip(r - .06 * X["pocket"], .6, .98), H
# ---------------------------------------------------------------- what every texel needs to know
FREE = ("hem", "bottom", "open", "outer", "front", "cf", "zip", "top", "neck", "tip", "arm") 
def lines_of(G, nm, key):
    """polylines the pattern script wrote down for one piece: keys <key>|<piece>|<number>"""
    return [np.asarray(G.q[k], float) for k in G.q.files if k.startswith("%s|%s|" % (key, nm))]
def owner(G, k):
    """the piece a drawn-on pocket belongs to"""
    if "on_" + k in G.q.files: return str(G.q["on_" + k])
    if "patch_keys" in G.q.files: m = dict(zip((str(a).replace("patch_", "") for a in G.q["patch_keys"]), (str(a) for a in G.q["patch_names"]))); return m.get(k)
    side = k[-2:] if k[-2:] in ("_l", "_r") else ""; w = "back" if "back" in k else "front"; c = [n for n in G.names if w in n and n.endswith(side) and "lin" not in n]; return c[0] if c else None
def features(name, G, i, q, P, mm):
    """distances to seams, hems, pockets and quilting on one pattern piece"""
    nm = G.names[i]; E = G.edges[i]; n = len(q); X = {k: np.zeros(n) for k in ("thread", "lift", "pocket", "cuff", "placket", "rub", "hole", "loose", "row", "along")}; X["seam"], X["edge"], X["quilt"] = np.full(n, .06), np.full(n, .06), np.full(n, .06); X["shift"] = (0., 0.)
    for e, l in E.items():
        d, s = dist_edge(q, l); near = d < X["seam"]; X["along"] = np.where(near, s, X["along"])
        if name == "vest": X["edge" if any(k in e for k in ("hem", "zip", "front", "arm", "neck", "top")) else "seam"] = np.minimum(X["edge" if any(k in e for k in ("hem", "zip", "front", "arm", "neck", "top")) else "seam"], d); continue
        if name == "undershirt": X["seam"] = np.minimum(X["seam"], d); continue
        X["seam"] = np.minimum(X["seam"], d)
        if name == "jeans": rows_ = (.0022, .0085) if e.startswith(("side", "yoke", "seat", "rise", "crotch", "waist", "top", "bottom", "hem")) else ()
        else: rows_ = (.0045,) if any(k in nm for k in ("collar", "cuff", "stand")) else (.0024, .0080) if e.startswith(("arm", "cap", "sh", "low", "top", "side")) else (.0024,)
        if name == "jeans" and e.startswith(("hem", "bottom")) and "band" not in nm: rows_ = (.013,); X["lift"] = np.maximum(X["lift"], .0007 * ss((.0145 - d) / .0016))
        for at in rows_: X["thread"] = np.maximum(X["thread"], stitch(d, s, at, mm, .0032 if name == "jeans" else .0026, .0007 if name == "jeans" else .00045))
    if name == "shirt":
        X["cuff"] = np.full(n, float("cuff" in nm)) + .5 * ss((.03 - X["seam"]) / .03) * ("sleeve" in nm); X["rub"] = np.where(any(k in nm for k in ("collar", "cuff")), ss((.012 - X["seam"]) / .012), 0)
        if "front" in nm or "placket" in nm:          # the button band: its own strip of the check, two rows of stitches
            mid = np.abs(q[:, 0] - X_MID.get(nm, 0.)); X["placket"] = ss((.020 - mid) / .004); X["lift"] = X["lift"] + .0007 * ss((.0175 - mid) / .0012)
            for at in (.0045, .0145): X["thread"] = np.maximum(X["thread"], stitch(np.abs(mid - at), q[:, 1], 0, mm, .0026, .00045) * (mid < .0165))
    for k, poly in G.patch.items():
        if owner(G, k) != nm: continue
        poly = np.asarray(poly, float); closed = np.r_[poly, poly[:1]]; d, s = dist_edge(q, closed); i_ = inside(poly, q); top = poly[:, 1].max()
        if name == "vest" or "hand" in k: X["lift"] = X["lift"] + np.where(i_, .0010 * ss(d / .003), 0); X["pocket"] = np.maximum(X["pocket"], ss((.05 - d) / .05)); X["seam"] = np.minimum(X["seam"], np.where(i_, .06, d)); X["thread"] = np.maximum(X["thread"], np.maximum(stitch(d, s, .003, mm) * ~i_, 0)); continue
        if len(poly) < 4 or "fly" in k or "front" in k: X["thread"] = np.max([X["thread"], stitch(d, s, .0015, mm, .0032, .0007), stitch(d, s, .0075, mm, .0032, .0007) * i_], 0); X["pocket"] = np.maximum(X["pocket"], ss((.035 - d) / .035)); X["seam"] = np.minimum(X["seam"], d + .0004); continue
        lid = "flap" in k; X["lift"] = X["lift"] + np.where(i_, (.0012 if lid else .0009) * ss(d / .0014), 0); X["seam"] = np.minimum(X["seam"], np.where(i_, d + .0012, d)); mouth = np.exp(-((q[:, 1] - top) / .030) ** 2) * ss((.022 + i_ * .06 - d) / .02); X["pocket"] = np.maximum(X["pocket"], mouth)
        X["thread"] = np.maximum(X["thread"], i_ * np.maximum(stitch(d, s, .0022, mm, .003), stitch(d, s, .0082, mm, .003) * (name == "jeans" or lid)))
    if name == "vest":
        for r, l in enumerate(lines_of(G, nm, "quilt")): d, s = dist_edge(q, l); k = d < X["quilt"]; X["quilt"], X["row"], X["along"] = np.where(k, d, X["quilt"]), np.where(k, r, X["row"]), np.where(k, s, X["along"])
        for l in lines_of(G, nm, "tear"): d = np.linalg.norm((q - l[0]) @ np.array([[.85, .5], [-.5, .85]]) / (1., .34), axis=1) + .004 * noise3(np.c_[q * 160, 0 * q[:, 0]], 181); X["hole"] = ss((.013 - d) / .003); X["loose"] = np.exp(-((d - .0155) / .004) ** 2) * ss(.6 + noise3(np.c_[q * 500, 0 * q[:, 0]], 182))
    return X
X_MID = {}
NEIGHBOURS = ("undershirt", "shirt", "vest", "jeans")
def build(name, src=None, R=4096, out=OUT, refine=1):
    t0 = time.time(); G = Garment(src or HERE + "/cache/%s.npz" % name, refine).atlas(R); mm = G.mm; print("%s: %d triangles, %.2f mm per texel, pieces %s" % (name, len(G.t), mm * 1e3, G.names), flush=True)
    if name == "shirt": X_MID.update({nm: float(G.q["mid|" + nm]) if "mid|" + nm in G.q.files else 0. for nm in G.names})
    L = [(G.co, G.t)] + [(q["co"].astype(float), q["tris"]) for q in (np.load(HERE + "/cache/%s.npz" % k) for k in NEIGHBOURS if k != name and k not in os.environ.get("WITHOUT", "").split("+") and os.path.exists(HERE + "/cache/%s.npz" % k)) if "co" in q]; b = np.load(HERE + "/cache/body_L1.npz"); L.append((b["co"], b["tris"])); o = np.cumsum([0] + [len(c) for c, _ in L]); B = kit.BVH(np.concatenate([c for c, _ in L]), np.concatenate([t + a for (_, t), a in zip(L, o)])); ao = B.ao(G.co + G.n * .0012, G.n, 48, tmax=.16)
    from surf import adjacency; import scipy.sparse as sp
    A, _ = adjacency(G.t, len(G.co)); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; x = G.co.copy()
    for _ in range(30): x = .5 * x + .5 * (D @ x)
    bend = ((G.co - x) * G.n).sum(1); w_ = x.copy()
    for _ in range(170): w_ = .3 * w_ + .7 * (D @ w_)
    wide = ((x - w_) * G.n).sum(1)
    for _ in range(3): bend, ao = .5 * bend + .5 * (D @ bend), .5 * ao + .5 * (D @ ao)
    at = np.concatenate([G.co[G.wid], G.n[G.wid], G.uv, ao[G.wid][:, None], bend[G.wid][:, None], wide[G.wid][:, None]], 1).astype(np.float32); img, tid = kit.raster(G.auv[G.pt] * (1, 1), at[G.pt], R, R); cov = tid >= 0; own = np.where(cov, G.pid[G.pt[np.maximum(tid, 0), 0]], -1); print("  measured %.1fs, %.0f%% of the map used" % (time.time() - t0, 100 * cov.mean()), flush=True)
    col, ro, hi, occ = np.zeros((R, R, 3), np.float32), np.ones((R, R), np.float32), np.zeros((R, R), np.float32), np.ones((R, R), np.float32); scan = Scan(*dict(jeans=("denim_fabric_04", 1.15), vest=("rough_linen", .20)).get(name, ("rough_linen", .42)), mm)
    for i, nm in enumerate(G.names):
        ys, xs = np.nonzero(own == i); inner = any(k in nm for k in ("lin", "_in", "inside")); paint = dict(shirt=flannel, undershirt=cotton, jeans=denim, vest=lining if inner else quilt)[name]; paint = cotton if name == "shirt" and "under" in nm else paint
        for k in range(0, len(ys), 1 << 20):
            y, x_ = ys[k:k + (1 << 20)], xs[k:k + (1 << 20)]; a = img[y, x_].astype(float); P, N, q = a[:, :3], unit(a[:, 3:6]), a[:, 6:8]; X = features(name, G, i, q, P, mm); X.update(P=P, N=N, q=q, ao=np.clip(a[:, 8], 0, 1), crest=ss(a[:, 9] / .0045), valley=ss(-a[:, 9] / .0045), fold=np.clip(a[:, 10] / .0060, -1, 1), scan=scan)
            c, r_, h_ = paint(X, mm); c = c * .30 if nm.startswith("zip") else c          # the zip's tape is nearly black
            col[y, x_], ro[y, x_], hi[y, x_], occ[y, x_] = np.clip(c, .002, .85), np.clip(r_, .1, .98), h_, np.clip(.18 + .82 * X["ao"], 0, 1)
    print("  painted %.1fs" % (time.time() - t0), flush=True)
    # maps: relief as a normal map (green up), empty space filled from the nearest thread
    gy, gx = np.gradient(hi, mm); same = np.ones((R, R), bool)
    for ax in (0, 1): d = own != np.roll(own, 1, ax); same &= ~d & ~np.roll(d, -1, ax)
    ts = unit(np.dstack([np.where(same, -gx, 0), np.where(same, gy, 0), np.ones((R, R))])); _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x_ = np.nonzero(cov); j = np.zeros(l.max() + 1, np.int64); j[l[y, x_]] = np.arange(len(y)); j = j[l[~cov]]; os.makedirs(out, exist_ok=True); tx = dict(shirt="Flannel", undershirt="Undershirt", vest="Vest", jeans="Jeans")[name]
    def save(a, kind): a = np.clip(a * 255 + .5, 0, 255).astype(np.uint8); a[~cov] = a[y[j], x_[j]]; cv2.imwrite("%s/%s_%s.png" % (out, tx, kind), a[..., [2, 1, 0]] if a.shape[2] == 3 else a[..., [2, 1, 0, 3]], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    save(np.where(col <= .0031308, 12.92 * col, 1.055 * np.power(np.maximum(col, 1e-9), 1 / 2.4) - .055), "BaseColor"); save(ts * .5 + .5, "Normal"); save(np.dstack([0 * ro, occ, 0 * ro, 1 - ro]), "MOS")
    # the part: pattern vertices with shared normals; a single layer of cloth gets an inner side and a rim, the vest is thick and closed already
    v, nv = G.wid, len(G.uv); fin = (HERE + "/cache/final" if out == OUT else out); os.makedirs(fin, exist_ok=True); f4 = lambda a: a.astype(np.float32)
    if name == "vest": np.savez(fin + "/vest_cloth.npz", co=f4(G.co[v]), stand=f4(G.stand[v]), nrm=f4(G.n[v]), nrm_stand=f4(G.ns[v]), tris=G.pt.astype(np.int32), uv=f4(G.auv), kind="cloth", tex=tx)
    else:
        th = .0014; e = np.concatenate([G.pt[:, [0, 1]], G.pt[:, [1, 2]], G.pt[:, [2, 0]]]); w = np.sort(G.wid[e], 1); key = w[:, 0].astype(np.int64) * len(G.co) + w[:, 1]; _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); rim = e[cnt[inv.reshape(-1)] == 1]; t = np.concatenate([G.pt, G.pt[:, [0, 2, 1]] + nv, np.c_[rim[:, 1], rim[:, 0], rim[:, 0] + nv], np.c_[rim[:, 1], rim[:, 0] + nv, rim[:, 1] + nv]])
        both = lambda c, n: f4(np.r_[c[v], (c - n * th)[v]]); nn = lambda n: f4(np.r_[n[v], -n[v]]); np.savez(fin + "/%s_cloth.npz" % name, co=both(G.co, G.n), stand=both(G.stand, G.ns), nrm=nn(G.n), nrm_stand=nn(G.ns), tris=t.astype(np.int32), uv=f4(np.r_[G.auv, G.auv]), kind="cloth", tex=tx)
    print("  done %.1fs" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    kw = dict(a[2:].split("=", 1) for a in sys.argv[2:]); build(sys.argv[1], kw.get("src"), int(kw.get("res", 4096)), kw.get("out", OUT))
