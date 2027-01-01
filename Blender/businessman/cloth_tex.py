"""Turns a draped garment (cache/<name>.npz) into a finished part: textures in ../textures/businessman and cache/final/<name>_cloth.npz.

    python cloth_tex.py jacket|trousers|shirt|tie [--res=4096] [--src=other.npz] [--out=folder]     about 40 s each at 4096

The atlas is the pattern itself, so threads never stretch and the stripes of the tie run as on a real one. Every texel knows its place on the pattern (q, metres), on his body (P, A-pose), how far it is
from each seam and how open it lies (ao); the fabric functions turn that into colour, roughness and thread height. Dirt goes where hands, floors and two nights on the ground leave it, broken up by noise in space so it runs across seams."""
import os, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import noise3, ss
SRC = HERE + "/../source_cc0/polyhaven/"; OUT = HERE + "/../textures/businessman"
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
        self.boxes = []; self.lo = []; w = [(q["wid"][q[k]], tuple(k.split("|")[1:])) for k in q.files if k.startswith("edge|")]; n = np.zeros(q["wid"].max() + 1, int)          # an edge whose points belong to two pieces is sewn
        for a_, k in w: n[np.unique(a_)] += 1
        self.sewn = [k for a_, k in w if np.median(n[a_[1:-1] if len(a_) > 2 else a_]) > 1]
        for i in range(len(self.names)): u = self.uv[self.pid == i]; self.lo.append(u.min(0)); self.boxes.append(tuple(u.max(0) - u.min(0)))
        self.edges = {i: {k.split("|")[2]: q["uv"][q[k]].astype(float) for k in q.files if k.startswith("edge|%s|" % n)} for i, n in enumerate(self.names)}; self.patch = {k[6:]: q[k] for k in q.files if k.startswith("patch_") and q[k].dtype.kind == "f"}
    def atlas(self, R):
        f = [.42 if nm.startswith("lin") or nm.endswith(("_under", "_2")) else .6 if "_in" in nm or nm == "wadding" or nm == "undercollar" else 1. for nm in self.names]; self.s, self.o = pack([(a * k, b * k) for (a, b), k in zip(self.boxes, f)], 10 / R); self.mm = 1 / self.s / R; w = np.zeros_like(self.uv)          # lining and undersides get less of the map
        for i, (x, y, t) in enumerate(self.o): m = self.pid == i; g = self.s * f[i]; u = (self.uv[m] - self.lo[i]) * g; u = np.c_[self.boxes[i][1] * g - u[:, 1], u[:, 0]] if t else u; w[m] = u + (x, y)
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
    w = max(wide, .75 * mm); return np.exp(-((d - at) / w) ** 2) * ss((.40 - np.abs(np.mod(s / step, 1) - .5)) / .12)
# ---------------------------------------------------------------- his fabrics. X: q pattern place, P place on the body, N normal, ao, seam distances. They return colour, roughness, height (metres)
WOOL, WOOL_PALE, WOOL_DEEP = lin(99, 101, 102), lin(131, 132, 131), lin(54, 55, 57); SATIN, WADDING = lin(54, 21, 26), lin(168, 162, 148); COTTON, SWEAT = lin(197, 192, 178), lin(166, 146, 106); RED, RED_DEEP, GOLD = lin(76, 17, 24), lin(36, 8, 13), lin(134, 114, 76)
MUD, MUD_DRY, DUST, GREASE, FILM = lin(66, 56, 44), lin(112, 99, 80), lin(138, 127, 108), lin(36, 33, 29), lin(86, 79, 66)
GRIME = .50          # how much of the dirt is really laid on, 1 = as filthy as the Drifter
def noises(P, seed): return fbm(P * 3.3, 3, seed), fbm(P * 11, 4, seed + 3), fbm(P * 42, 3, seed + 7), fbm(P * 150, 2, seed + 11)
def pressed(k, P, seed): return np.clip(.62 * ground(k, P, seed) + .46 * ss(k / .9) * (.75 + .5 * fbm(P * 40, 3, seed + 9)), 0, 1)
def soil(c, r, col, k, cover=.80, rough=.93): k = np.clip(k, 0, 1) * GRIME; c = c * (1 - .34 * k)[:, None]; return c + (np.asarray(col) - c) * (cover * k ** 1.2)[:, None], r + (rough - r) * k
def spot(P, at, r): return np.exp(-(((P - np.array(at)) / np.array(r)) ** 2).sum(1))
def two(P, at, r): return spot(np.c_[np.abs(P[:, 0]), P[:, 1:]], at, r)
def light(c, ao, a=.46): return c * (1 - a + a * np.clip(ao * 1.12, 0, 1))[:, None]
def ring(k, at=.42, w=.07): return np.exp(-((k - at) / w) ** 2)          # the edge a dried stain leaves
def weave(q, mm, seed):
    """two threads, one a shade darker than the other: seen close it is alive, from two metres plain grey"""
    u, v = q.T; f = min(1, .00045 / mm); a = noise3(np.c_[u * 1700, v * 60, 0 * u], seed); b = noise3(np.c_[u * 60, v * 1700, 0 * u], seed + 1); return (.55 * a + .45 * b) * (.55 + .45 * f), .5 * noise3(np.c_[u * 900, v * 900, 0 * u], seed + 2)
def wool(X, mm, c, r, P, N, sh):
    """what jacket and trousers share: cloth, pressed seams, creases that lie in it, wear"""
    q, n = X["q"], len(P); b, m, s, f = noises(P, 21); press = X["press"] * (.55 + .45 * ss((np.abs(P[:, 2] - .52) - .05) / .09)) * (.55 + .6 * m); w, h = X["scan"](*q.T); th, fl = weave(q, mm, 31); cr = 1 - np.abs(fbm(P * 21 + .9 * np.stack([noise3(P * 9, 200 + j) for j in range(3)], 1), 2, 211)); crease = ss((cr - .76) / .24) * ss(.25 + 1.2 * m) * (1 - .7 * X["stiff"])
    fade = np.clip(.26 + .13 * b + .10 * m + .05 * s + .26 * X["crest"] + .18 * X["fold"] + .36 * np.exp(-(X["edge"] / .0035) ** 2) + .24 * crease + .18 * press, 0, 1); c = mix(c, WOOL_PALE, .70 * fade); c = mix(c, WOOL_DEEP, np.clip(.50 * X["valley"] + .25 * np.exp(-(X["seam"] / .0011) ** 2) - .2 * X["fold"], 0, .85)); c = c * np.clip(1 + .09 * (w - 1) + .12 * th + .05 * fl, .6, 1.45)[:, None]; r = r + .04 * m - .10 * sh
    H = .000014 * h + .00003 * th + .00045 * crease - .0004 * np.exp(-(X["seam"] / .0012) ** 2) + .00015 * ss((.010 - X["seam"]) / .004) + .00012 * X["thread"] + .0004 * press + X["lift"]; return mix(c, WOOL_DEEP * 1.25, .45 * X["thread"]), r, H, (b, m, s, f)
def suit(X, mm):
    P, N, ao = X["P"], X["N"], X["ao"]; n = len(P); z = P[:, 2]; ax = np.abs(P[:, 0]); arm = ss((ax - .215) / .05); elbow = two(P, (.395, .045, 1.25), (.055, .05, .075)); c, r, H, (b, m, s, f) = wool(X, mm, np.tile(WOOL, (n, 1)), np.full(n, .90), P, N, elbow + .6 * X["cuff"])
    wet = np.clip(.95 * two(P, (.215, .01, 1.36), (.065, .11, .075)) + .50 * spot(P, (0, .12, 1.34), (.07, .07, .15)) + .35 * ss((.90 - z + .02 * m) / .035) * (1 - arm), 0, 1) * ss((.75 + m) / .8); c = c * (1 - .26 * wet)[:, None]; c = mix(c, c * 1.16 + .012, .45 * ring(wet))          # sweat under the arms and down the back, a damp hem
    face = N[:, 1] < .1; Q = P + .012 * np.stack([fbm(P * 55 + 7 * j, 3, 71 + j) for j in range(3)], 1); blob = lambda at, r: np.linalg.norm((Q - np.array((at[0], -.15, at[1]))) / (r[0], .3, r[1]), axis=1); e = np.minimum.reduce([blob((.092, 1.305), (.021, .030)), blob((.083, 1.270), (.012, .034)), blob((.100, 1.262), (.007, .040))]) + .16 * s; cup = ss((1.15 - e) / .60) * face; c = mix(c, c * (.72, .62, .50), cup * (.66 + .22 * m) + .34 * ring(e, .99, .13) * face * ss(.55 + .9 * m))          # the coffee of two days ago
    wall = .85 * spot(P, (-.13, .11, 1.42), (.10, .07, .11)) + .60 * spot(P, (.05, .11, 1.10), (.12, .06, .14)); k = np.clip(.40 * X["pocket"] * ss((b + .2) / .6) + .85 * X["cuff"] * ss((m + .65) / 1.) + .75 * elbow * ss((m + .8) / 1.) + .55 * np.exp(-(X["edge"] / .016) ** 2) * ss((m + .45) / 1.) + .55 * ss((.94 - z + .05 * m) / .10) * (1 - arm) + .34 * ss((org(P, 5.2, 81) - .03) / .34), 0, 1); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), GREASE, ss(.35 + .8 * m)), pressed(k, P, 91), .68)
    c, r = soil(c, r, MUD_DRY * .95, pressed(wall * ss((s + .9) / 1.), P, 111), .85); film = org(P * (1, 1, .7), 3.0, 401); c = mix(c, FILM * np.clip(1 + .3 * s, .5, 1.5)[:, None], GRIME * (.10 + .26 * ss((film + .22) / .55))); c = mix(c, DUST, .03 + .17 * ss((N[:, 2] - .35) / .5) * ss(.5 + b + .3 * s)); c = mix(c, WOOL_DEEP * .8, .8 * X["hole"]); return light(c, ao, .5), np.clip(r, .55, .97), H - .0006 * X["hole"]
def slacks(X, mm):
    P, N, ao = X["P"], X["N"], X["ao"]; n = len(P); z = P[:, 2]; x = np.abs(P[:, 0]); front = ss((.25 - N[:, 1]) / .6); kn = two(P, (.145, -.05, .52), (.06, .10, .08)) * front; se = two(P, (.09, .10, .90), (.085, .10, .085)) * (1 - front); c, r, H, (b, m, s, f) = wool(X, mm, np.tile(WOOL, (n, 1)), np.full(n, .90), P, N, .8 * kn + se); left = P[:, 0] > 0
    up = .050 + .045 * ss((N[:, 1] + .2) / 1.) + .055 * fbm(P * 8, 3, 61) + .02 * s; wet = np.exp(-(np.maximum(z - .03, 0) / np.maximum(1.9 * up, .03)) ** 2); c = c * (1 - .34 * wet)[:, None]; c = mix(c, c * 1.15 + .01, .35 * ring(wet, .35, .09)); k = np.exp(-(np.maximum(z - .025, 0) / np.maximum(up, .014)) ** 1.2); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), MUD_DRY, ss(.4 + .8 * m)), pressed(1.15 * k, P, 131), .82)
    smear = np.where(left, 0, .62) * kn * ss((m + .85) / .9) + np.where(left, .55, 0) * spot(P, (.150, -.06, .42), (.035, .09, .10)) * ss((s + .5) / .9); wipe = np.exp(-(np.abs(z - .74) / .09) ** 3) * ss((x - .09) / .05) * front * (.45 + .7 * noise3(np.c_[P[:, 0] * 60, P[:, 1] * 60, z * 7], 141)); g = np.clip(smear + .75 * se * ss((m + .7) / 1.) + .55 * wipe + .55 * X["pocket"] + .26 * ss((org(P * (1, 1, .55), 4.4, 151) + .02) / .4) + .20 * ss((.44 - z + .08 * m) / .30), 0, 1); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), MUD_DRY, ss(.45 + .9 * m)), pressed(g, P, 161), .84)
    Q = P + .030 * np.stack([fbm(P * 9 + 7 * j, 3, 171 + j) for j in range(3)], 1); kl = two(Q, (.145, -.05, .50), (.055, .10, .10)) * front * left * ss((m + .85) / .9); c, r = soil(c, r, mix(np.tile(MUD, (n, 1)), MUD_DRY, .35 * ss(.45 + .9 * m)), ground(.95 * kl, P, 161), .84)          # he has knelt on this knee
    dr = kit.drops(P + .003 * np.stack([noise3(P * 170, 170 + j) for j in range(3)], 1), .019, .45, .0005, .0036, 4., .35, 17)[0]; c, r = soil(c, r, MUD_DRY * .82, .8 * dr * ss((.40 - z) / .28), .8); film = org(P * (1, 1, .7), 3.2, 421); c = mix(c, FILM * np.clip(1 + .3 * s, .5, 1.5)[:, None], GRIME * (.10 + .24 * ss((film + .22) / .55))); c = mix(c, DUST, .03 + .05 * ss((b + .5 * s) / .6)); return light(c, ao), np.clip(r, .55, .97), H
def satin(X, mm):
    P, q, ao = X["P"], X["q"], X["ao"]; n = len(q); b, m, s, f = noises(P, 181); w, h = X["scan"](*q.T); c = np.tile(SATIN, (n, 1)) * np.clip(1 + .14 * (w - 1) + .14 * m + .10 * b, .5, 1.5)[:, None]; r = .58 + .08 * m; c, r = soil(c, r, GREASE, pressed(.30 + .3 * m, P, 191), .5); return light(c, ao, .55), r, .00002 * h - .0005 * np.exp(-(X["seam"] / .0015) ** 2) + X["lift"]
def wad(X, mm): P = X["P"]; f = noise3(P * 420, 171) * .5 + .5 * noise3(P * 160, 172); return light(WADDING * (.80 + .35 * f)[:, None], X["ao"], .6), np.full(len(P), .97), .0008 * f
def cotton(X, mm):
    P, q, N, ao = X["P"], X["q"], X["N"], X["ao"]; n = len(q); b, m, s, f = noises(P, 61); w, h = X["scan"](*q.T); z = P[:, 2]; seam = X["seam"]; th, fl = weave(q, mm, 33); cr = 1 - np.abs(fbm(P * 26 + .9 * np.stack([noise3(P * 11, 220 + j) for j in range(3)], 1), 2, 213)); crease = ss((cr - .74) / .26) * ss(.35 + 1.2 * m)
    c = np.tile(COTTON, (n, 1)) * np.clip(1 + .12 * (w - 1) + .05 * th + .04 * m + .05 * b, .7, 1.3)[:, None]; r = np.full(n, .92); neck = np.exp(-(np.maximum(1.60 - z, 0) / .055) ** 2) * ss((z - 1.44) / .03); y = np.clip(.12 + .25 * b + .20 * m + .55 * neck * ss((m + .8) / 1.) + .70 * X["rub"] + .55 * spot(P, (0, -.15, 1.36), (.05, .09, .10)) * ss((m + .6) / .9), 0, 1); c = mix(c, SWEAT, .40 * y); c = mix(c, c * (.90, .84, .70), .35 * ring(y, .55, .08))
    k = np.clip(.60 * X["cuff"] * ss((m + .75) / 1.) + .85 * X["rub"] * ss((s + .7) / 1.) + .30 * X["placket"] * ss((m + .3) / .9) + .36 * ss((org(P, 6.0, 83) + .02) / .34), 0, 1); c, r = soil(c, r, mix(np.tile(FILM, (n, 1)), MUD, ss(.4 + .8 * m)), pressed(k, P, 93), .62); c = mix(c, c * (.86, .84, .80), np.clip(.55 * np.exp(-(seam / .0014) ** 2) + .30 * X["valley"] + .25 * X["thread"], 0, .8)); return light(c, ao, .42), r, .00002 * h + .00022 * crease - .0006 * np.exp(-(seam / .0011) ** 2) + .00012 * X["thread"] + X["lift"]
def silk(X, mm):
    """woven stripes: q runs along the cloth; the ribs of the weave catch the light the other way in the gold"""
    P, q, ao = X["P"], X["q"], X["ao"]; n = len(q); b, m, s, f = noises(P, 241); u, v = q.T; t = (v - .84 * u) * .766 + .0004 * noise3(np.c_[u * 90, v * 90, 0 * u], 5); p = np.mod(t, .027); d = np.abs(p - .0135); a = ss((.0010 - d) / max(.0005, .7 * mm) + .5)
    rib = np.sin(2 * np.pi * (v + .25 * u) / .0011) * min(1, .00035 / mm); c = mix(np.tile(RED, (n, 1)), RED_DEEP, np.clip(.45 - .25 * b - .3 * X["crest"] + .55 * X["valley"] + .35 * np.exp(-(X["seam"] / .0015) ** 2), 0, .9)); c = mix(c, GOLD, .82 * a); c = c * np.clip(1 + .10 * rib + .07 * m + .05 * f, .6, 1.4)[:, None]; r = .58 + .07 * m + .04 * a
    stain = ss((.55 - np.linalg.norm((P - (.01, -.2, 1.22)) / (.022, .2, .03), axis=1) + .35 * s) / .3); c = mix(c, c * .55, .55 * stain); r = r + .22 * stain; c, r = soil(c, r, FILM, pressed(.34 * ss((org(P, 7.0, 251) + .05) / .35) + .30 * np.exp(-(X["edge"] / .006) ** 2), P, 253), .55); return light(c, ao, .5), np.clip(r, .45, .95), .00003 * rib + .00005 * a + .00010 * s * 0 + X["lift"]
# ---------------------------------------------------------------- what every texel needs to know
def lines_of(G, nm, key):
    """polylines the pattern script wrote down for one piece: keys <key>|<piece>|<number>"""
    return [np.asarray(G.q[k], float) for k in G.q.files if k.startswith("%s|%s|" % (key, nm))]
def owner(G, k):
    """the piece a drawn-on pocket belongs to"""
    if "on_" + k in G.q.files: return str(G.q["on_" + k])
    if "patch_keys" in G.q.files:
        m = dict(zip((str(a).replace("patch_", "") for a in G.q["patch_keys"]), (str(a) for a in G.q["patch_names"])))
        if k in m: return m[k]
    side = k[-2:] if k[-2:] in ("_l", "_r") else ""; w = "back" if "back" in k else "front"; c = [n for n in G.names if w in n and n.endswith(side) and "lin" not in n]; return c[0] if c else None
OPEN = ("hem", "zip", "front", "neck", "top", "outer", "lapel", "notch", "vent", "tip", "free", "open", "edge", "round", "fall", "rim")          # edges nothing is sewn to: they wear pale and take the dirt of hands
def features(name, G, i, q, P, mm):
    """distances to seams, open edges and pockets on one pattern piece"""
    nm = G.names[i]; E = G.edges[i]; n = len(q); X = {k: np.zeros(n) for k in ("thread", "lift", "pocket", "cuff", "placket", "rub", "hole", "stiff")}; X["seam"], X["edge"] = np.full(n, .06), np.full(n, .06); sewn = {(a, b) for a, b in G.sewn}
    for e, l in E.items():
        d, s = dist_edge(q, l); free = (nm.startswith("rim") or any(k in e for k in ("hem", "front_edge", "lapel", "fall", "end_edge", "vent", "top", "rim"))) and "lin" not in nm if name == "jacket" else name == "tie" or (nm, e) not in sewn and any(k in e for k in OPEN); k = "edge" if free and name != "shirt" else "seam"; X[k] = np.minimum(X[k], d)
        if name in ("jacket", "trousers"):
            if free and name == "jacket" and "lin" not in nm: X["thread"] = np.maximum(X["thread"], .55 * stitch(d, s, .0035, mm, .0060, .0004))          # the pick stitch of a good suit
            continue
        if name == "shirt": X["thread"] = np.maximum(X["thread"], stitch(d, s, .0045 if any(k in nm for k in ("collar", "cuff", "stand")) else .0016, mm, .0022, .0004))
    if name == "jacket": X["cuff"] = ss((.055 - X["edge"]) / .05) * ("sleeve" in nm); X["stiff"] = np.full(n, float(any(k in nm for k in ("lapel", "collar", "flap", "welt"))))
    if name == "shirt":
        X["cuff"] = np.full(n, float("cuff" in nm)); X["rub"] = np.where(any(k in nm for k in ("collar", "cuff", "stand")), ss((.007 - X["seam"]) / .007), 0)
        if "front" in nm or "placket" in nm:          # the button band
            mid = np.abs(q[:, 0] - X_MID.get(nm, 0.)); X["placket"] = ss((.020 - mid) / .004); X["lift"] = X["lift"] + .0006 * ss((.0170 - mid) / .0012); X["thread"] = np.maximum(X["thread"], stitch(np.abs(mid - .0135), q[:, 1], 0, mm, .0022, .0004) * (mid < .0165))
    X["press"] = np.zeros(n)
    for l in lines_of(G, nm, "crease"): d, s = dist_edge(q, l); X["press"] = np.maximum(X["press"], np.exp(-(d / .0016) ** 2) + .35 * np.exp(-(d / .006) ** 2))
    for l in lines_of(G, nm, "hole"): d, s = dist_edge(q, l); X["thread"] = np.maximum(X["thread"], 1.3 * ss((.0019 - d) / .0006) * (.7 + .3 * np.sin(2 * np.pi * s / .0011))); X["hole"] = np.maximum(X["hole"], ss((.0006 - d) / .0003)); X["lift"] = X["lift"] + .0004 * ss((.0019 - d) / .0006)
    for k, poly in G.patch.items():
        if owner(G, k) != nm: continue
        poly = np.asarray(poly, float); closed = np.r_[poly, poly[:1]]; d, s = dist_edge(q, closed if len(poly) > 3 and "fly" not in k else poly); i_ = inside(poly, q) if len(poly) > 2 else np.zeros(n, bool); X["pocket"] = np.maximum(X["pocket"], ss((.016 - d) / .016))
        if "back_welt" in k:          # two narrow lips and a slit between them
            a = np.linalg.norm(poly[1] - poly[0]) > np.linalg.norm(poly[2] - poly[1]); m0, m1 = ((poly[0] + poly[3]) / 2, (poly[1] + poly[2]) / 2) if a else ((poly[0] + poly[1]) / 2, (poly[2] + poly[3]) / 2); e, _ = dist_edge(q, np.array([m0, m1])); X["hole"] = np.maximum(X["hole"], .8 * ss((.0011 - e) / .0005)); X["lift"] = X["lift"] + i_ * .0012 * ss(e / .002) * ss(d / .0012); X["seam"] = np.minimum(X["seam"], d); continue
        if "pocket_front" in k: X["lift"] = X["lift"] - i_ * .0009 * ss(d / .0015); X["seam"] = np.minimum(X["seam"], d); X["thread"] = np.maximum(X["thread"], .6 * ~i_ * stitch(d, s, .0055, mm, .0030, .0004)); X["edge"] = np.minimum(X["edge"], np.where(i_, .06, d)); continue
        if "loop" in k: continue
        if "fly" in k: X["thread"] = np.maximum(X["thread"], .7 * stitch(d, s, .0, mm, .0030, .0005)); continue
        X["lift"] = X["lift"] + np.where(i_, .0009 * ss(d / .0012), 0); X["seam"] = np.minimum(X["seam"], np.where(i_, d + .0010, d)); X["thread"] = np.maximum(X["thread"], .6 * i_ * stitch(d, s, .0018, mm, .0028, .0004))
    return X
X_MID = {}; SETS = dict(jacket="Jacket", trousers="Trousers", shirt="Shirt", tie="Tie"); NEIGHBOURS = tuple(SETS)
def paint_of(name, nm):
    if "wadding" in nm: return wad
    if "handkerchief" in nm: return cotton
    if name == "jacket": return satin if nm.startswith("lin") else suit
    return dict(trousers=slacks, shirt=cotton, tie=silk)[name]
def build(name, src=None, R=4096, out=OUT, refine=1):
    t0 = time.time(); G = Garment(src or HERE + "/cache/%s.npz" % name, refine).atlas(R); mm = G.mm; print("%s: %d triangles, %.2f mm per texel, pieces %s" % (name, len(G.t), mm * 1e3, G.names), flush=True)
    if name == "shirt": X_MID.update({nm: float(G.q["mid|" + nm]) if "mid|" + nm in G.q.files else 0. for nm in G.names})
    skip = os.environ.get("WITHOUT", "").split("+"); near_ = [np.load(HERE + "/cache/%s.npz" % k) for k in NEIGHBOURS if k != name and k not in skip and os.path.exists(HERE + "/cache/%s.npz" % k)]; near_ = [(q["co"], q["stand"], q["tris"]) for q in near_ if "co" in q and "stand" in q]; b, b2 = np.load(HERE + "/cache/body_L1.npz"), np.load(HERE + "/cache/stand_L1.npz"); near_ += [(b["co"], b2["co"], b["tris"])] * ("body" not in skip)
    def shade(x, n, k):
        L = [(x, G.t)] + [(q[k].astype(float), q[2]) for q in near_]; o = np.cumsum([0] + [len(c) for c, _ in L]); return kit.BVH(np.concatenate([c for c, _ in L]), np.concatenate([t + a for (_, t), a in zip(L, o)])).ao(x + n * .0012, n, 48, tmax=.16)
    ao = np.maximum(shade(G.co, G.n, 0), shade(G.stand, G.ns, 1))          # only what is dark in both poses is a real shadow
    from surf import adjacency; import scipy.sparse as sp
    A, _ = adjacency(G.t, len(G.co)); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; x = G.co.copy()
    for _ in range(30): x = .5 * x + .5 * (D @ x)
    bend = ((G.co - x) * G.n).sum(1); w_ = x.copy()
    for _ in range(170): w_ = .3 * w_ + .7 * (D @ w_)
    wide = ((x - w_) * G.n).sum(1)
    for _ in range(3): bend, ao = .5 * bend + .5 * (D @ bend), .5 * ao + .5 * (D @ ao)
    at = np.concatenate([G.co[G.wid], G.n[G.wid], G.uv, ao[G.wid][:, None], bend[G.wid][:, None], wide[G.wid][:, None]], 1).astype(np.float32); img, tid = kit.raster(G.auv[G.pt] * (1, 1), at[G.pt], R, R); cov = tid >= 0; own = np.where(cov, G.pid[G.pt[np.maximum(tid, 0), 0]], -1); print("  measured %.1fs, %.0f%% of the map used" % (time.time() - t0, 100 * cov.mean()), flush=True)
    col, ro, hi, occ = np.zeros((R, R, 3), np.float32), np.ones((R, R), np.float32), np.zeros((R, R), np.float32), np.ones((R, R), np.float32); scan = Scan("rough_linen", .17 if name in ("shirt", "tie") else .24, mm)
    for i, nm in enumerate(G.names):
        ys, xs = np.nonzero(own == i); paint = paint_of(name, nm)
        for k in range(0, len(ys), 1 << 20):
            y, x_ = ys[k:k + (1 << 20)], xs[k:k + (1 << 20)]; a = img[y, x_].astype(float); P, N, q = a[:, :3], unit(a[:, 3:6]), a[:, 6:8]; X = features(name, G, i, q, P, mm); X.update(P=P, N=N, q=q, ao=np.clip(a[:, 8], 0, 1), crest=ss(a[:, 9] / .0045), valley=ss(-a[:, 9] / .0045), fold=np.clip(a[:, 10] / .0060, -1, 1), scan=scan)
            c, r_, h_ = paint(X, mm)
            col[y, x_], ro[y, x_], hi[y, x_], occ[y, x_] = np.clip(c, .002, .85), np.clip(r_, .1, .98), h_, np.clip(.18 + .82 * X["ao"], 0, 1)
    print("  painted %.1fs" % (time.time() - t0), flush=True)
    # maps: relief as a normal map (green up), empty space filled from the nearest thread
    gy, gx = np.gradient(hi, mm); same = np.ones((R, R), bool)
    for ax in (0, 1): d = own != np.roll(own, 1, ax); same &= ~d & ~np.roll(d, -1, ax)
    ts = unit(np.dstack([np.where(same, -gx, 0), np.where(same, gy, 0), np.ones((R, R))])); _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x_ = np.nonzero(cov); j = np.zeros(l.max() + 1, np.int64); j[l[y, x_]] = np.arange(len(y)); j = j[l[~cov]]; os.makedirs(out, exist_ok=True); tx = SETS[name]
    def save(a, kind): a = np.clip(a * 255 + .5, 0, 255).astype(np.uint8); a[~cov] = a[y[j], x_[j]]; cv2.imwrite("%s/%s_%s.png" % (out, tx, kind), a[..., [2, 1, 0]] if a.shape[2] == 3 else a[..., [2, 1, 0, 3]], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    save(np.where(col <= .0031308, 12.92 * col, 1.055 * np.power(np.maximum(col, 1e-9), 1 / 2.4) - .055), "BaseColor"); save(ts * .5 + .5, "Normal"); save(np.dstack([0 * ro, occ, 0 * ro, 1 - ro]), "MOS")
    # the part: pattern vertices with shared normals; a single layer of cloth gets an inner side and a rim, jacket and tie are thick and closed already
    v, nv = G.wid, len(G.uv); fin = (HERE + "/cache/final" if out == OUT else out); os.makedirs(fin, exist_ok=True); f4 = lambda a: a.astype(np.float32)
    if name in ("jacket", "tie"): np.savez(fin + "/%s_cloth.npz" % name, co=f4(G.co[v]), stand=f4(G.stand[v]), nrm=f4(G.n[v]), nrm_stand=f4(G.ns[v]), tris=G.pt.astype(np.int32), uv=f4(G.auv), kind="cloth", tex=tx)
    else:
        th = .0014; one = np.isin(G.pid[G.pt[:, 0]], [i for i, a in enumerate(G.names) if name != "shirt" or a in ("front_l", "front_r", "back", "yoke", "lip", "sleeve_l", "sleeve_r")]); pt1 = G.pt[one]; e = np.concatenate([G.pt[:, [0, 1]], G.pt[:, [1, 2]], G.pt[:, [2, 0]]]); w = np.sort(G.wid[e], 1); key = w[:, 0].astype(np.int64) * len(G.co) + w[:, 1]; _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); rim = e[(cnt[inv.reshape(-1)] == 1) & np.tile(one, 3)]; t = np.concatenate([G.pt, pt1[:, [0, 2, 1]] + nv, np.c_[rim[:, 1], rim[:, 0], rim[:, 0] + nv], np.c_[rim[:, 1], rim[:, 0] + nv, rim[:, 1] + nv]])
        both = lambda c, n: f4(np.r_[c[v], (c - n * th)[v]]); nn = lambda n: f4(np.r_[n[v], -n[v]]); np.savez(fin + "/%s_cloth.npz" % name, co=both(G.co, G.n), stand=both(G.stand, G.ns), nrm=nn(G.n), nrm_stand=nn(G.ns), tris=t.astype(np.int32), uv=f4(np.r_[G.auv, G.auv]), kind="cloth", tex=tx)
    print("  done %.1fs" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    kw = dict(a[2:].split("=", 1) for a in sys.argv[2:]); build(sys.argv[1], kw.get("src"), int(kw.get("res", 4096)), kw.get("out", OUT))
