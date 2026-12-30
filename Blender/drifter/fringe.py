"""Loose threads, drawn once as a picture: worn hems, the edge of the jacket, fluff, and the webs of threads left in the four holes in his clothes.
The game mesh hangs little strips with this picture on hems, cuffs and tears; the empty part between the threads is cut away by its alpha.
Everything here is in real metres. On the texture the picture is DENS times finer than the cloth around it, a thread is only half a millimetre thick."""
import os, hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from tailor import noise3, ss, inside, HERE

DENS = 2.8; LONG = .0145; STRIP = .064          # length of the longest thread, width of a strip
BOX = dict(knee=(.052, .021), slit=(.0128, .0205), elbow=(.022, .015), snag=(.015, .015))          # half size of the webs: blown-out knee, slit in the thigh, worn-through elbow, three-cornered tear in the jacket
AT = dict(back=(.0015, .0010, STRIP, LONG), front=(.0685, .0010, STRIP, LONG), canvas=(.0015, .0180, STRIP, LONG), fluff=(.0685, .0180, STRIP, LONG), **{k: (x, y, 2 * BOX[k][0], 2 * BOX[k][1]) for k, x, y in (("knee", .0015, .0350), ("slit", .1075, .0350), ("elbow", .0015, .0785), ("snag", .0475, .0785))})          # left, bottom, width, height
SIZE = (.1345, .1095); FRAY = tuple(DENS * s for s in SIZE); RES = .00004
WHITE, BLUE, TAN = 0, 1, 2

# ---------------------------------------------------------------- the holes: their outlines, metres from the middle
RING = dict(
    knee=[(-41, 3.5), (-35, 8.0), (-24, 8.8), (-15, 13.2), (-3, 12.4), (8, 16.2), (20, 14.2), (30, 15.6), (37, 10), (35.5, 2.5), (39.5, -4.5), (32, -9.5), (22, -8.4), (12, -14.2), (0, -15.4), (-9, -11.4), (-19, -12.6), (-26, -6.6), (-35, -2.4)],
    slit=[(-4.6, 17.6), (-1.4, 14.8), (2.2, 9.6), (4.9, 3), (5.2, -4.4), (3.9, -10.5), (2.6, -18.4), (-.2, -12.2), (-3.4, -6.4), (-4.3, .4), (-4.0, 7.2), (-5.4, 12.8)],
    elbow=[(-19, 1.0), (-13, 5.6), (-4, 8.0), (6, 9.6), (12.5, 8.4), (16.2, 3.6), (18.6, -3.0), (13.6, -8.8), (7, -10.6), (1, -7.4), (-6, -5.8), (-13, -3.2)],
    snag=[(-13.2, 7.6), (-6, 9.6), (3, 10.6), (9.2, 9.8), (10.6, 3), (10.0, -5.6), (8.2, -13.2), (6.6, -6.4), (3.4, -2.0), (-1.4, 1.2), (-6, 3.8), (-10, 5.6)])          # the lower left side of the last one is the corner of cloth that hangs down
WILD = dict(knee=1.5, slit=.75, elbow=1.1, snag=.45)          # how far the edge strays, mm
_R = {}
def _n(x, y, f, k): return noise3(np.c_[x * f, y * f, x * 0 + k * 3.7 + .5], 40 + k)
def hole(kind, x, y):
    """how far inside the hole (negative: outside)"""
    if kind not in _R: p = np.array(RING[kind], float) / 1000; _R[kind] = np.concatenate([p[[i]] * (1 - k) + p[[(i + 1) % len(p)]] * k for i in range(len(p)) for k in np.linspace(0, 1, 5)[:-1]])
    w = WILD[kind] * .001; x, y = np.asarray(x, float), np.asarray(y, float); X = x + w * (.60 * _n(x, y, 110, 1) + .40 * _n(x, y, 330, 2) + .20 * _n(x, y, 900, 3)); Y = y + w * (.60 * _n(x, y, 110, 4) + .40 * _n(x, y, 330, 5) + .20 * _n(x, y, 900, 6)); P = _R[kind]; B = np.roll(P, -1, 0); d = np.full(len(x), 9.); q = np.c_[X, Y]; far = (np.abs(x) > BOX[kind][0] * 1.7) | (np.abs(y) > BOX[kind][1] * 1.9)
    for a, b in zip(P, B): e = b - a; u = np.clip((q - a) @ e / (e @ e), 0, 1); d = np.minimum(d, np.hypot(X - a[0] - u * e[0], Y - a[1] - u * e[1]))
    o = np.where(inside(P, q), d, -d)
    if kind == "knee": o = np.maximum(o, .0021 - np.hypot((X + .0405) / 2.6, Y + .0125))          # a small one beside it, that will be part of it next week
    return np.where(far, -.03, o)

# ---------------------------------------------------------------- threads: (points, radius along them, colour kind, tone)
def _walk(r, x, y, a, long, bend, n=14, pull=0., to=0.):
    """a loose end: starts at x, y in direction a, wanders, and is drawn towards a tuft's middle"""
    n = int(n * 1.6) + 2; p = [(x, y)]; st = long / n; w = r.normal(0, bend); wl = r.uniform(.0020, .0052); am = r.uniform(.10, .55) * min(1, long / .006); ph = r.uniform(0, 6.3); kink = r.integers(2, n) if r.random() < .45 else -1
    for i in range(n):
        w = .72 * w + r.normal(0, bend); a += w * st + pull * (to - p[-1][0]) * st
        if i == kink: a += r.choice((-1, 1)) * r.uniform(.4, 1.0)          # yarn keeps the bends it had in the cloth
        b = a + am * np.sin(6.283 * i * st / wl + ph); p.append((p[-1][0] + np.sin(b) * st, p[-1][1] + np.cos(b) * st))
    return np.array(p)
def _rad(n, k, thin=.66): t = np.linspace(0, 1, n); return k * (1 - (1 - thin) * ss((t - .86) / .14)) * (1 - .15 * ss((.12 - t) / .12))
def strip(kind, seed):
    """threads along an edge that lies at y = 0 and frays towards +y"""
    r = np.random.default_rng(seed); T = []; W = STRIP
    n, short, long, share, thick, bend, kinds = dict(back=(150, (.0022, .0074), (.0068, .0138), .26, (.00021, .00033), 70., (.42, .58, 0)), front=(150, (.0022, .0062), (.0050, .0118), .20, (.00021, .00032), 75., (.40, .60, 0)), canvas=(62, (.0008, .0036), (.0045, .0120), .16, (.00020, .00030), 65., (.25, 0, .75)), fluff=(120, (.0008, .0034), (.0035, .0085), .16, (.00015, .00023), 110., (.80, .20, 0)))[kind]
    tufts = np.sort(r.uniform(0, W, 15)); f = lambda x, k: noise3(np.c_[np.atleast_1d(x) / .0085, np.zeros((1, 2)) + k], seed)[0]; root = lambda x: -.0009 if kind in ("canvas", "fluff") else -.0009 + .0021 * min(1, max(0, .45 + 1.6 * f(1.7 * x, 9.1))) + .0009 * r.random()          # where a yarn leaves the cloth: not one like its neighbour, or the strip would show its cut edge
    for i in range(n):
        x = W * (i + r.uniform(0, 1)) / n; d = .5 + 1.1 * f(x, 1.3)
        if r.random() > .62 + .55 * d: continue          # bare stretches
        far = r.random() < share * (.55 + .9 * d); l = r.uniform(*(long if far else short)) * (1 if far else .75 + .45 * d); c = tufts[np.abs(tufts - x).argmin()]; k = r.choice(3, p=kinds); T.append((_walk(r, x, root(x), r.normal(0, .20), l + .0009, bend * (.7 if far else 1.1), 18 if far else 10, r.uniform(0, 2.6e4) * (abs(c - x) < .0035), c), r.uniform(*thick) * (1. if k == WHITE else .94), k, r.random()))
    if kind in ("back", "front"):          # what the mud holds together at the root: short yarns side by side, and the last cross threads of the cloth still in between
        for i in range(int(W / .00044)): x = (i + r.random()) * .00044; T.append((_walk(r, x, root(x), r.normal(0, .16), .0009 + r.uniform(.0014, .0042) * (.8 + .5 * f(x, 5.1)), 60., 7), r.uniform(.00022, .00034), r.choice(3, p=kinds), .45 * r.random()))
        for i in range(26): a = r.uniform(0, W - .012); l = r.uniform(.004, .012); t = np.linspace(0, 1, 16); T.append((np.c_[a + l * t, r.uniform(.0004, .0026) + .0005 * np.sin(6.3 * t * r.uniform(.6, 1.8) + r.uniform(0, 6))], r.uniform(.00018, .00028), WHITE, .5 * r.random()))
    for i in range(int(W / .0016)): x = r.uniform(0, W); T.append((_walk(r, x, root(x), r.normal(0, .5), r.uniform(.0012, .0026), 200., 5), r.uniform(*thick) * .95, r.choice(3, p=kinds), r.random()))          # stubble hides the straight edge
    for i in range(dict(back=5, front=3, canvas=1, fluff=2)[kind]):          # loops: a cross thread that has come out of the cloth but still holds at both ends
        a = r.uniform(.002, W - .016); b = a + r.uniform(.005, .013); t = np.linspace(0, 1, 22); dp = r.uniform(.0022, .0062); T.append((np.c_[a + (b - a) * t + .0009 * np.sin(6.3 * t + r.uniform(0, 6)), -.0006 + dp * np.clip(4 * t * (1 - t), 0, 1) ** .7 * (1 + .25 * np.sin(5 * t + r.uniform(0, 6)))], r.uniform(*thick), WHITE if kind != "canvas" else TAN, r.random()))
    o = []
    for p, k, c, t in T:          # whatever wanders out of the strip ends at its border
        out = np.nonzero((p[:, 0] < .0003) | (p[:, 0] > W - .0003) | (p[:, 1] > LONG - .0003) | ((p[:, 1] < -.001) & (np.arange(len(p)) > 1)))[0]; p = p[:out[0]] if len(out) else p
        if len(p) > 3: o.append((p, _rad(len(p), k), c, t))
    return o
STYLE = dict(knee=dict(step=.00086, mid=.40, torn=(.24, .66), rad=(.00016, .00026), stub=.0011, kinds=(.45, .55, 0), sag=.0030), slit=dict(step=.00110, mid=.46, torn=(.66, .60), rad=(.00015, .00023), stub=.0030, kinds=(.6, .4, 0), sag=.0009),
             elbow=dict(step=.00100, mid=.16, torn=(.44, .70), rad=(.00017, .00026), stub=.0011, kinds=(.35, 0, .65), sag=.0018), snag=dict(step=.00115, mid=.10, torn=(.80, .85), rad=(.00015, .00022), stub=.00085, kinds=(.40, 0, .60), sag=.0010))          # step from thread to thread, share left in the middle, share torn at the edge and in the middle
def web(kind, seed):
    """what still hangs in a hole: the cross threads, nearly all along its borders and few in the middle, in bundles, many torn and hanging; and the broken ends of the threads that ran down"""
    r = np.random.default_rng(seed); st = STYLE[kind]; hw, hh = BOX[kind]; nx, ny = 520, 300; X = np.linspace(-hw, hw, nx); Y = np.linspace(-hh, hh, ny); D = hole(kind, np.repeat(X, ny), np.tile(Y, nx)).reshape(nx, ny); T = []; y = -hh + .0008; cross = WHITE if st["kinds"][2] == 0 else TAN; bunch = noise3(np.c_[np.linspace(0, hh / .0022, ny), np.zeros((ny, 2)) + 3.1], seed)
    col = lambda: r.choice(3, p=st["kinds"])
    while y < hh - .0008:
        j = int((y + hh) / (2 * hh) * (ny - 1)); y += st["step"] * r.uniform(.45, 1.55); m = D[:, j] > 0; e = np.nonzero(np.diff(np.r_[False, m, False].astype(int)))[0].reshape(-1, 2)
        for a, b in e:
            if b - a < .0022 / (2 * hw) * nx: continue
            deep = D[a:b, j].max(); edge = np.exp(-(deep / (.22 * min(hw, hh) + .0010)) ** 2); share = edge + (1 - edge) * st["mid"] * (1 + 1.1 * bunch[j])
            if r.random() > share: continue
            xa, xb = X[a] - r.uniform(.0008, .0028), X[min(b, nx - 1)] + r.uniform(.0008, .0028); n = 60; t = np.linspace(0, 1, n); wv = sum(q * np.sin(6.283 * t * (xb - xa) / l + r.uniform(0, 6.3)) for q, l in ((r.uniform(.0001, .0006), r.uniform(.018, .050)), (r.uniform(.00005, .0003), r.uniform(.006, .014)), (r.uniform(.00003, .00012), r.uniform(.002, .005)))); tilt = r.normal(0, .0007); sag = r.uniform(.05, 1) ** 1.6 * st["sag"] * (1 - .75 * edge)
            P = np.c_[xa + (xb - xa) * t, Y[j] + tilt * (t - .5) * 2 + wv * (.35 + 2.6 * t * (1 - t)) - sag * np.clip(4 * t * (1 - t), 0, 1) ** .8]; k_ = r.uniform(*st["rad"])
            if r.random() < st["torn"][0] * edge + st["torn"][1] * (1 - edge):
                c = r.uniform(.12, .88)
                for side, keep in ((0, t < c - r.uniform(.03, .20)), (1, t > c + r.uniform(.03, .20))):
                    if keep.sum() < 5 or r.random() < .16: continue
                    q = P[keep]; q = q if side == 0 else q[::-1]; d = q[-1] - q[-4]; o = np.arctan2(d[0], d[1]); end = _walk(r, *q[-1], o + (np.pi - o if o > 0 else -np.pi - o) * r.uniform(.30, .85), r.uniform(.0020, .0075) * min(1, hh / .015), 130., 12); T.append((np.concatenate([q, end[1:]]), k_, cross, r.random()))
            else:
                T.append((P, k_, cross, r.random()))
                if r.random() < .30: T.append((P + np.c_[0 * t, r.uniform(.00025, .00050) * np.sin(6.283 * (t * r.uniform(1.0, 3.0) + r.random()))], k_ * .9, cross, r.random()))          # a second one stuck to it with dirt
    x = -hw + .001
    while x < hw - .001:          # broken ends of the yarns that ran the other way
        i = int((x + hw) / (2 * hw) * (nx - 1)); x += st["stub"] * r.uniform(.3, 1.7); m = D[i] > 0
        if not m.any(): continue
        e = np.nonzero(np.diff(np.r_[False, m, False].astype(int)))[0].reshape(-1, 2)
        for a, b in e:
            for up in (0, 1):
                if r.random() < .22: continue
                far = r.random() < .20; l = r.uniform(.0034, .0080) if far else r.uniform(.0009, .0032); l = min(l, .62 * (Y[min(b, ny - 1)] - Y[a]) + .001); y0 = Y[min(b, ny - 1)] + .0012 if up else Y[a] - .0012; T.append((_walk(r, X[i], y0, (np.pi if up else 0) + r.normal(0, .30), l + .0012, 90., 12), r.uniform(*st["rad"]) * .96, col(), r.random()))
    return [(np.clip(p + (hw, hh), .0003, (2 * hw - .0003, 2 * hh - .0003)), _rad(len(p), k), c, t) for p, k, c, t in T if len(p) > 3]
def drawings(): return {**{k: strip(k, 11 + i) for i, k in enumerate(("back", "front", "canvas", "fluff"))}, **{k: web(k, 31 + i) for i, k in enumerate(BOX)}}

# ---------------------------------------------------------------- as a picture
def _draw(F, T, x0, y0, clip):
    """threads into the fields: sd distance to the nearest thread's edge (positive inside), h height, and which colour, tone and how far along"""
    r = np.random.default_rng(3); z = r.permutation(len(T)) / max(len(T), 1) * .0006; H_, W_ = F["sd"].shape
    for (P, R, c, t), z_ in zip(T, z):
        P = P + (x0, y0); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]; m = max(R[i], R[i + 1]) + .0006; lo = np.floor((np.minimum(a, b) - m) / RES).astype(int); hi = np.ceil((np.maximum(a, b) + m) / RES).astype(int) + 1; lo = np.maximum(lo, (clip[0], clip[1])); hi = np.minimum(hi, (clip[2], clip[3]))
            if (hi <= lo).any(): continue
            y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]; q = np.stack([(x + .5) * RES, (y + .5) * RES], -1) - a; e = b - a; l2 = max(e @ e, 1e-18); u = np.clip(q @ e / l2, 0, 1); d = np.sqrt(((q - u[..., None] * e) ** 2).sum(-1)); rr = R[i] + (R[i + 1] - R[i]) * u; v = rr - d; w = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); top = np.where(v > 0, z_ + np.sqrt(np.maximum(rr * rr - d * d, 0)), -1.); better = np.where(v > 0, top > F["h"][w], (v > F["sd"][w]) & (F["sd"][w] <= 0))
            for k, n in (("kind", c), ("tone", t), ("along", s[i] + u * (s[i + 1] - s[i])), ("side", (q[..., 0] * e[1] - q[..., 1] * e[0]) / np.sqrt(l2) / np.maximum(rr, 1e-6))): F[k][w] = np.where(better, n, F[k][w])
            F["h"][w] = np.maximum(F["h"][w], top); F["sd"][w] = np.maximum(F["sd"][w], v)
_F = None
def fields():
    """the whole swatch, fine enough for the biggest texture; made once"""
    global _F
    if _F is None:
        key = hashlib.md5(open(__file__, "rb").read()).hexdigest(); f = HERE + "/cache/fringe.npz"
        if os.path.exists(f):
            with np.load(f) as d:          # closed again, or the file could not be replaced
                if str(d["key"]) == key: _F = {k: d[k] for k in d.files if k != "key"}; return _F
        W_, H_ = (int(round(s / RES)) for s in SIZE); F = {k: np.full((H_, W_), v, np.float32) for k, v in dict(sd=-.01, h=-1., kind=0, tone=.5, along=0, side=0).items()}
        for k, T in drawings().items(): x, y, w, h = AT[k]; m = .0006; _draw(F, T, x, y, [int(q / RES) for q in (x - m, y - m, x + w + m, y + h + m)])
        F["h"] = np.maximum(F["h"], 0); _F = {k: v.astype(np.float16) if k not in ("sd", "h") else v for k, v in F.items()}; t = f + ".%d.npz" % os.getpid(); np.savez(t, key=key, **_F); os.replace(t, f)
    return _F
def look(q, soft=0.):
    """the picture at points q (real metres in the swatch): dict of fields. soft: size of a texel, everything is averaged over it"""
    F = fields(); H_, W_ = F["sd"].shape; o = {}; x, y = q[:, 0] / RES - .5, q[:, 1] / RES - .5; i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - i, y - j; c = lambda a, n: np.clip(a, 0, n - 1)
    for k in ("sd", "h"): a = F[k].astype(np.float32); o[k] = (a[c(j, H_), c(i, W_)] * (1 - fx) + a[c(j, H_), c(i + 1, W_)] * fx) * (1 - fy) + (a[c(j + 1, H_), c(i, W_)] * (1 - fx) + a[c(j + 1, H_), c(i + 1, W_)] * fx) * fy
    for k in ("kind", "tone", "along", "side"): o[k] = F[k][c(np.round(y).astype(int), H_), c(np.round(x).astype(int), W_)].astype(np.float32)
    out = (q[:, 0] < 0) | (q[:, 1] < 0) | (q[:, 0] > SIZE[0]) | (q[:, 1] > SIZE[1]); o["sd"] = np.where(out, -.01, o["sd"]); o["alpha"] = np.clip(.5 + o["sd"] / max(soft, RES) / 1.25, 0, 1); return o
def covered(q, texel):
    """share of a texel of ordinary cloth that these threads would cover, for painting them blurred underneath the strip"""
    n = max(2, int(np.ceil(texel / .00016))); g = (np.arange(n) + .5) / n - .5; F = fields()["sd"]; H_, W_ = F.shape; a = np.zeros(len(q))
    for dx in g:
        for dy in g: i = ((q[:, 0] + dx * texel) / RES).astype(int); j = ((q[:, 1] + dy * texel) / RES).astype(int); ok = (i >= 0) & (j >= 0) & (i < W_) & (j < H_); a[ok] += F[j[ok], i[ok]] > 0
    return a / n ** 2

if __name__ == "__main__":
    import sys, time; from PIL import Image; t0 = time.time(); F = fields(); a = np.clip(.5 + F["sd"] / RES / 3, 0, 1)[..., None]; C = np.array([[214, 206, 190], [112, 128, 150], [186, 160, 118]])[F["kind"].astype(int)] * (.55 + .45 * np.clip(F["h"] / .0008, 0, 1) + .12 * (F["tone"] - .5))[..., None]; o = np.clip(C * a + np.array([40, 44, 50]) * (1 - a), 0, 255).astype(np.uint8)[::-1]; Image.fromarray(o).save(sys.argv[1]); print(o.shape, "%.1fs" % (time.time() - t0))
