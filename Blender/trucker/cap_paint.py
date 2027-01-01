"""Paints the trucker cap; called by cap.py with the finished mesh. All pattern coordinates are millimetres, relief too."""
from gear import *
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
CREAM, RED, FADED, BRICK, BROWN, GRIME, SWEAT, DUST, PALE = lin(186, 173, 144), lin(108, 42, 36), lin(134, 78, 65), lin(134, 44, 34), lin(48, 34, 27), lin(66, 57, 46), lin(136, 106, 64), lin(142, 127, 103), lin(160, 138, 120)

class Look:
    """what every piece needs: place on the head, direction, how closed in, noise that runs on across the seams"""
    def __init__(s, I, part, solid):
        s.I = I; s.u, s.v = I.mm(); f, s.on = I.fill(part, np.c_[part.co, part.nrm], 4); s.P = f[..., :3]; s.N = f[..., 3:]; k = 8; g, _ = I.fill(part, np.c_[part.co, part.nrm], k); q = g.reshape(-1, 6).astype(float); n = unit(q[:, 3:]); s.ao = cv2.resize(cv2.GaussianBlur(solid.ao(q[:, :3] + n * .0006, n, 40, .0004, .09).reshape(g.shape[:2]), (0, 0), 1.0), (I.w, I.h), interpolation=cv2.INTER_LINEAR)
        s.n1, s.n2, s.n3, s.n4 = s.fb(16, 4, 1), s.fb(55, 4, 11), s.fb(190, 3, 21), s.fb(700, 2, 31)
    def fb(s, k, o=3, seed=0):
        return cv2.resize(fb(s.P[::2, ::2], k, o, seed).astype(np.float32), (s.I.w, s.I.h), interpolation=cv2.INTER_LINEAR)
def weave(u, v, p=.52, twill=True):
    a = (u + (v if twill else 0)) / p; b = (v if not twill else v * .5) / p; return .5 + .5 * np.sin(2 * np.pi * a) * (1 if twill else np.sin(2 * np.pi * b))
def thread(H, c, t, d, col):
    """sews a row of stitches into relief and colour"""
    return H - .16 * d + .34 * t, mix(mix(c, c * .62, .55 * d * (1 - t)), np.broadcast_to(col, c.shape), .85 * ss(t * 1.6))
def dirty(L, c, amount=1.):
    """road dust from above, grey in the hollows, a film that is thin and uneven"""
    top = ss((L.N[..., 2] - .35) / .55); c = mix(c, GRIME, amount * np.clip(.22 + .36 * L.n1 + .26 * L.n2, 0, .6)); c = mix(c, GRIME * .7, amount * .55 * (1 - ss(L.ao / .75))); return mix(c, DUST, amount * .40 * top * ss((L.n1 + .6 * L.n2 + .55) / 1.3))

# ---------- the print
def lorry(d, X, col, cut):
    """an old long-nosed tractor with its trailer, from the side, 100 x 36 units, driving to the left"""
    P = lambda *q: d.polygon([X(a, b) for a, b in q], fill=col); C = lambda x, y, r, f: d.ellipse([*X(x - r, y + r), *X(x + r, y - r)], fill=f); R = lambda a, b, e, g, f=col: d.rectangle([*X(a, g), *X(e, b)], fill=f)
    R(39, 9, 99.5, 35); R(36, 6.4, 98, 9); P((.5, 5), (.5, 9), (2.2, 9.6), (2.2, 18.2), (3.5, 19.4), (17.6, 20.8), (21.2, 28.6), (24, 29.6), (36, 30.6), (36, 5)); R(23.6, 29, 25.2, 37.5); R(26.4, 29, 28., 37.5); R(0, 4.6, 4, 7.4)
    P2 = [(19.8, 21), (22.6, 27.2), (26, 27.6), (26, 21)]; d.polygon([X(a, b) for a, b in P2], fill=cut); R(28.4, 9, 29.0, 27.5, cut); R(37.0, 11, 38.0, 31, cut); R(4.2, 11, 5.0, 17, cut); [R(39 + 1.2, b, 98.3, b + .55, cut) for b in (13.5, 31.6)]
    for x in (9.5, 28.5, 36.5, 82.5, 91.): C(x, 4.6, 5.7, cut); C(x, 4.3, 4.6, col); C(x, 4.3, 1.7, cut)
def print_(I):
    """how much of either ink lies on each texel: red, brown"""
    k = 3; W, H = I.w * k, I.h * k; o = []; X = lambda x, y: tuple(I.px((x, y)) * k); f = ImageFont.truetype("C:/Windows/Fonts/ariblk.ttf", 400)
    def words(d, x0, x1, y0, y1, grow):
        b = f.getbbox("LONG HAUL"); m = Image.new("L", (b[2] - b[0] + 80, b[3] - b[1] + 80)); ImageDraw.Draw(m).text((40 - b[0], 40 - b[1]), "LONG HAUL", font=f, fill=255, stroke_width=grow); p, q = X(x0, y1), X(x1, y0); s = ((q[0] - p[0]) / (b[2] - b[0]), (q[1] - p[1]) / (b[3] - b[1])); m = m.resize((int(m.width * s[0]), int(m.height * s[1])), Image.BILINEAR); return m, (int(p[0] - 40 * s[0]), int(p[1] - 40 * s[1]))
    L = lambda x, y: X(-52 + 1.04 * x, 50.5 + 1.0 * y); red, brown = Image.new("L", (W, H)), Image.new("L", (W, H)); dr, db = ImageDraw.Draw(red), ImageDraw.Draw(brown); lorry(db, L, 255, 0)
    for a, b in ((47.0, 48.6), (45.2, 45.9)): dr.rectangle([*X(-59, b), *X(59, a)], fill=255)
    m, p = words(dr, -58, 58, 20, 42, 0); s, q = words(dr, -57.1, 58.9, 19.0, 41.0, 2); brown.paste(255, q, s); g = words(dr, -58, 58, 20, 42, 9)[0]; brown.paste(0, p, g); red.paste(255, p, m)
    return [cv2.resize(np.asarray(x), (I.w, I.h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 for x in (red, brown)]
def cracks(I, on, cell=2.0, seed=3):
    """distance from the cracks of dried ink, millimetres"""
    r = np.random.default_rng(seed); y, x = np.nonzero(on); q = np.stack([x, y], -1) / I.s; n = np.array([I.w, I.h]) / I.s / cell; g = np.stack(np.meshgrid(np.arange(int(n[0]) + 2), np.arange(int(n[1]) + 2)), -1).reshape(-1, 2) + r.uniform(-.45, .45, ((int(n[0]) + 2) * (int(n[1]) + 2), 2)); d = cKDTree(g * cell * (1, 1.25)).query(q, k=2)[0]; o = np.full(on.shape, 9., np.float32); o[y, x] = d[:, 1] - d[:, 0]; return o

def paint_front(T, L, ln):
    I, u, v = L.I, L.u, L.v; e = np.minimum(I.dist(ln["left"]), I.dist(ln["right"])); n1, n2, n3, n4 = L.n1, L.n2, L.n3, L.n4; w = weave(u, v, .5, False); cr = fb(L.P[::2, ::2] * (1, 1, 2.2), 26, 2, 51); cr = cv2.resize(cr.astype(np.float32), (I.w, I.h)); fold = np.exp(-(cr / .035) ** 2) * ss((n2 + .15) / .4)
    H = .020 * w + .45 * n2 + .10 * n3 - .22 * fold - 1.1 * np.exp(-(e / 1.3) ** 2); c = np.broadcast_to(CREAM, u.shape + (3,)) * (.95 + .07 * w + .10 * n1)[..., None]; rough = .84 + .05 * n2
    red, brown = print_(I); ink = np.clip(red + brown, 0, 1); k = cracks(I, ink > .02); k2 = cracks(I, ink > .02, 5.5, 8); hard = ss((n1 + .55 * n2 + .52) / .75) * .8 + .2 + .8 * fold; crack = np.maximum(ss((.13 * hard - k) / .11), ss((.24 * hard - k2) / .15)); lost = ss((n3 + .55 * n2 + .35 * n1 + .25 * fold - .36) / .10); thin = ss((n4 + .5 * n3 + .5 * n2 - .12) / .25)          # ink breaks where the foam was bent, flakes off beside the cracks, and lets the weave through where hands rub it
    keep = np.clip(1 - .90 * crack - .92 * lost * (1 - .55 * ss(red * 2)), 0, 1) * (1 - .22 * thin) * (.88 + .12 * w); c = mix(c, mix(np.broadcast_to(BROWN, c.shape), GRIME, .10 + .2 * n1), brown * keep * .97); c = mix(c, mix(np.broadcast_to(BRICK, c.shape), CREAM, .06 + .15 * n1), red * keep * .97); H += .05 * ink * keep; rough -= .16 * ink * keep
    for o, s in ((3.2, 5), (6.6, 6)):          # seam to the mesh
        for a, x in (("left", o), ("right", -o)): p = ln[a] + (x, 0); H, c = thread(H, c, *stitches(I, p[p[:, 1] < 168], 3.0, 2.3, .5, s, .04), CREAM * .86)
    b = np.interp(u[0], ln["low"][:, 0], ln["low"][:, 1])[None]; t, d = stitches(I, np.c_[np.linspace(-90, 90, 200), np.full(200, 5.2)], 3.2, 2.4, .5, 9, .05); H, c = thread(H, c, t, d, CREAM * .8)
    for h0, a, s, k in ((14, .74, 61, 1.), (27, .40, 67, .8)):          # sweat climbs from the band, dries, climbs again: darker towards a soft uneven edge
        m = h0 + 17 * cv2.resize(fb(L.P[::4, ::4] * (1, 1, .35), 17, 2, s).astype(np.float32), (I.w, I.h)) + 5 * n2 + 2 * n3 - 9 * ss((np.abs(u) - 45) / 40) - v; c = mix(c, c * (SWEAT / CREAM), a * ss(m / 11 + .5) * (.70 + .30 * ss(-m / 9 + 1))); c = mix(c, SWEAT * .45, .40 * a * np.exp(-((m + .5) / (1.3 + n2)) ** 2) * ss((n1 + n3 + .55) / .6)); c = mix(c, PALE * 1.15, .18 * a * np.exp(-((m + 3.0) / 1.4) ** 2) * ss((n2 + .1) / .4))
    c = mix(c, GRIME * .75, .60 * np.exp(-(e / 1.6) ** 2) + .35 * np.exp(-(v - b) / 2.6)); c = mix(c, GRIME, .20 * fold)
    for x, y, r, a, s in ((38, 96, 9, .5, 1), (52, 88, 8, .35, 2), (-60, 60, 10, .35, 3), (-47, 104, 11, .4, 4)): q = np.hypot((u - x) / r, (v - y) / (r * 1.35)) + .5 * n2 + .3 * n3; c = mix(c, GRIME * .75, a * .75 * ss((1.05 - q) / .7)); rough -= .10 * a * ss((1 - q) / .6)          # where he takes it off
    T.put(I, dirty(L, c, 1.25), H, rough, L.ao)
def mesh_field(u, v, p=3.35):
    """hexagon net: distance from the middle of the nearest hole, 0 in the middle, 1 on the thread"""
    r = p * np.sqrt(3) / 2; d = np.full(u.shape, 9., np.float32); a = np.array([0, np.pi / 3, 2 * np.pi / 3])
    for o in (0, 1): y = v - r * (2 * np.round((v - o * r) / (2 * r)) + o); x = u - p * (np.round(u / p - .5 * o) + .5 * o); h = np.max([np.abs(x * np.cos(k) + y * np.sin(k)) for k in a], 0); d = np.where(np.hypot(x, y) < 1.18 * p / np.sqrt(3) * 1.02, np.minimum(d, .75 * h + .25 * np.hypot(x, y)), d)
    return d / (p / 2)
def paint_mesh(T, L, ln, k):
    I, u, v = L.I, L.u, L.v; n1, n2, n3 = L.n1, L.n2, L.n3; e = np.minimum(I.dist(ln["left"]), I.dist(ln["right"])); lo = I.dist(ln["low"]); d = mesh_field(u + .25 * n2, v + .25 * n1); w = weave(u, v, .5); band = np.maximum(ss((6.2 - e) / .25), ss((9.0 - lo) / .25)); d = np.where(d > 1.05, 1., d); hole = ss((.755 - d) / .07); rib = np.sqrt(np.clip(1 - ((1 - d) / .30) ** 2, 0, 1))
    if k == 0: q = np.hypot((u - 14) / 4.6, (v - 74) / 3.4) + .5 * n3 + .3 * L.n4; tear = ss((1 - q) / .06) * (1 - .9 * (np.abs(np.sin(u * 1.9 + v * .8 + n2)) < .10)); hole = np.maximum(hole, tear)          # caught on the bunk's coat hook
    alpha = 1 - hole * (1 - band); sun = ss((L.N[..., 2] - .1) / .8); c = mix(np.broadcast_to(RED, u.shape + (3,)), FADED, .42 * sun + .3 * n1) * (.80 + .28 * rib + .10 * n2)[..., None]; H = .42 * rib * (1 - band) + band * (.50 + .02 * w + .10 * n3); tape = mix(np.broadcast_to(RED * .82, c.shape), FADED, .30 * sun + .25 * n2) * (.88 + .16 * w)[..., None]; c = mix(c, tape, band); rough = .62 + .06 * n2 + .22 * band
    H -= .9 * np.exp(-(e / .9) ** 2); th = lin(142, 86, 72)
    for a, x in (("left", 2.4), ("left", 4.9), ("right", -2.4), ("right", -4.9)): p = ln[a] + (x, 0); p = p[p[:, 1] < p[:, 1].max() - 16]; H, c = thread(H, c, *stitches(I, p, 3.0, 2.2, .48, int(9 * abs(x)) + k, .06), th)
    q = ln["low"]; m = unit(np.gradient(q, axis=0)); q = q + np.c_[-m[:, 1], m[:, 0]] * 6.0; q = q[I_edge(q, ln["low"], 5.8)]; H, c = thread(H, c, *stitches(I, q, 3.1, 2.3, .48, 40 + k, .05), th)
    fray = ss((n3 + .8 * L.n4 - .10) / .3) * np.exp(-(lo / .8) ** 2); c = mix(c, PALE, .55 * fray); c = mix(c, GRIME * (.75, .62, .52), .50 * ss((11 + 14 * n1 + 5 * n2 - lo) / 9)); c = mix(c, GRIME * .7, .45 * np.exp(-(e / 1.2) ** 2)); T.put(I, dirty(L, c, .8), H, rough, L.ao, alpha=np.where(L.on | (band > .5), alpha, 1))
def I_edge(q, line, d): return cKDTree(np.asarray(line)).query(q)[0] > d - .15
def rows(I, rim, off):
    """a line running parallel to the brim's edge, `off` millimetres inside it"""
    m = unit(np.gradient(rim, axis=0)); q = rim + np.c_[-m[:, 1], m[:, 0]] * off * np.sign(m[len(m) // 2, 0]); return q[I_edge(q, rim, off)]
def paint_brim(T, L, ln, under=False):
    I, u, v = L.I, L.u, L.v; n1, n2, n3, n4 = L.n1, L.n2, L.n3, L.n4; x = np.linspace(0, 1, 600); rim = ln["rim"]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rim, axis=0), axis=1))]; rim = np.stack([np.interp(x * l[-1], l, rim[:, k]) for k in (0, 1)], -1); dr = I.dist(rim); root = ln["root"]; ro = I.dist(root); w = weave(u, v, .48)
    H = .025 * w + .16 * n2 + .05 * n3; c = np.broadcast_to(RED, u.shape + (3,)) * (.90 + .14 * w + .16 * n1)[..., None]; c = mix(c, FADED, (.10 if under else .44) * ss((n1 + .5 * n2 + .75) / 1.1)); rough = .86 + .04 * n2; ridge = np.zeros_like(H)
    for k in range(6):
        q = rows(I, rim, 4.5 + 9.4 * k); m = cKDTree(root).query(q)[0] > 5; t, d = stitches(I, q[m], 3.0, 2.25, .5, 70 + k + 10 * under, .03 + .10 * (k == 0)); H, c = thread(H, c, t, d, lin(146, 92, 78) if not under else lin(120, 64, 54)); ridge += np.exp(-((dr - 4.5 - 9.4 * k - 4.7) / 2.6) ** 2)
    H += .14 * ridge * ss(ro / 6); rub = ss((.55 * n3 + .8 * n4 + .5 * n2 + .55 * np.exp(-(dr / 2.6) ** 2) + .16 * ridge - .22) / .70); c = mix(c, lin(152, 106, 90), .42 * rub)          # nap worn off the ridges and the edge
    edge = np.exp(-(dr / (1.0 + .8 * n2)) ** 2); hole = ss((n2 + .55 * n3 + .9 * np.exp(-(dr / 1.7) ** 2) - .92) / .12); c = mix(c, PALE, .55 * edge * ss((n3 + n4 + .4) / .5)); c = mix(c, lin(122, 98, 72), .9 * hole); H -= .25 * hole          # cloth worn through to the board
    r = np.random.default_rng(4 + under); fz = np.zeros((I.h, I.w), np.float32)
    for k in range(150):          # loose threads along the edge
        i = int(np.clip(r.normal(300, 170), 4, 595)); q = rim[i] + (r.normal(0, .4), abs(r.normal(0, 1.1))); a = r.uniform(0, np.pi); t = np.linspace(0, 1, 7)[:, None]; g = q + t * np.array([np.cos(a), np.sin(a) * .5]) * r.uniform(1, 4) + np.c_[np.zeros(7), r.normal(0, .5) * t[:, 0] ** 2]; cv2.polylines(fz, [np.round(I.px(g) * 16).astype(np.int32)], False, float(r.uniform(.4, .9)), max(1, int(.16 * I.s)), cv2.LINE_AA, 4)
    c = mix(c, PALE * 1.05, .7 * fz); H += .10 * fz
    for x, y, a, b, t, g in ((-27, 13, 9.5, 14, .15, .95), (-12, 10, 8, 12, -.1, .55), (30, 12, 9.5, 14, -.25, .85), (45, 19, 8, 12, -.4, .5), (3, 17, 10, 9, .2, .35)):          # thumbs, always in the same places
        q = np.hypot(((u - x) * np.cos(t) + (v - y) * np.sin(t)) / a, (-(u - x) * np.sin(t) + (v - y) * np.cos(t)) / b) + .55 * n2 + .30 * n3; s = ss((1.10 - q) / .75) * g * (.8 if under else 1); c = mix(c, lin(44, 30, 25), .72 * s); rough -= .14 * s
    c = mix(c, GRIME * .6, .5 * np.exp(-(ro / 2.2) ** 2)); c = mix(c, GRIME * (.75, .62, .52), .50 * ss((9 + 16 * n1 + 6 * n2 - ro) / 9)); T.put(I, dirty(L, c, .45 if under else .8), H, np.clip(rough, .62, .95), L.ao)
def paint_rest(T, look, strap):
    L = look("edge"); I, u, v = L.I, L.u, L.v; q = np.stack([u * .001, v * .001, 0 * u], -1); n1, n2, n3 = fb(q, 60, 3, 3), fb(q, 260, 3, 5), fb(q * (1, 3, 1), 900, 2, 7); w = weave(u, v, .5); c = mix(np.broadcast_to(RED, u.shape + (3,)), FADED, .45 + .5 * n2) * (.85 + .2 * w)[..., None]; bare = ss((n1 + .8 * n2 + .5 * np.exp(-((v - 4) / 1.8) ** 2) - .34) / .16); c = mix(c, PALE, .7 * ss((n3 + n2 + .1) / .4)); c = mix(c, lin(118, 92, 66) * (1 + .5 * n3)[..., None], .9 * bare); T.put(I, mix(c, GRIME * .7, .3 + .4 * n1), .10 * n3 + .03 * w - .25 * bare, .9)
    L = look("band"); I, u, v = L.I, L.u, L.v; w = weave(u, v, .7, False); c = mix(np.broadcast_to(lin(92, 80, 64), u.shape + (3,)), RED * .75, 1. * (v < 3.6)) * (.85 + .2 * w)[..., None]; c = mix(c, SWEAT * .42, .7 * ss((L.n1 + .5) / .6)); T.put(I, c, .05 * w, .9, .55 + .4 * (v < 4))
    L = look("lining"); I, u, v = L.I, L.u, L.v; T.put(I, np.broadcast_to(lin(30, 25, 23), u.shape + (3,)) * (1 + .2 * L.n2)[..., None], .04 * weave(u, v, .8, False), .95, .8)
    L = look("button"); I, u, v = L.I, L.u, L.v; r = np.hypot(u, v); a = np.arctan2(v, u); c = mix(np.broadcast_to(RED, u.shape + (3,)), FADED, .5 + .5 * L.n2) * (.85 + .2 * weave(u, v, .5))[..., None]; T.put(I, dirty(L, mix(c, GRIME * .6, .6 * ss((r - 8.2) / 1.5))), .10 * np.sin(a * 9 + 2 * L.n2) * ss((r - 3) / 5) + .02 * weave(u, v, .5), .85, L.ao)
    L = look("strap"); I, u, v = L.I, L.u, L.v; q = np.stack([u, v, 0 * u], -1) * .001; n1, n2, n3 = fb(q, 40, 3, 3), fb(q, 200, 3, 5), fb(q * (1, 5, 1), 700, 2, 7); c = np.broadcast_to(lin(74, 28, 24), u.shape + (3,)) * (1 + .12 * n1)[..., None]; H = .03 * n2; k = v > 22; y = v - 10.75 - 23 * k; x = (u - 4.5) % 9. - 4.5; r = np.hypot(x, y); on = (r < 9) * np.where(k, (u > strap["strap1"][0] + 5) & (u < strap["strap1"][1] - 18), (u > 18) & (u < strap["strap0"][1] - 5)); e = np.minimum(np.abs(np.abs(y) - 7.4), 9)
    H = H + on * (.7 * ss((3.0 - r) / .5) - k * 1.1 * ss((2.1 - r) / .35) + k * .8 * ss((1.7 - r) / .8) * (u < 62)) - .22 * np.exp(-(e / .5) ** 2); c = mix(c, GRIME * .5, on * .6 * (np.exp(-((r - 3.1) / .5) ** 2) + k * np.exp(-((r - 1.95) / .3) ** 2)) + .5 * np.exp(-(e / .6) ** 2)); c = mix(c, lin(24, 18, 17), k * on * ss((1.9 - r) / .3) * (u >= 62)); c = mix(c, GRIME, .40 * ss((n1 + n2 + .2) / .6)); c = mix(c, lin(120, 74, 64), .22 * ss((n3 - .22) / .2)); T.put(I, c, H, .52 + .15 * n1 + .1 * n2, 1.)

def paint(M, B, C, line, ISLE, A):
    co = np.concatenate([M.co, B.co]); solid = kit.BVH(co, np.concatenate([M.tris, B.tris + len(M.co)])); T = Atlas(A); T.c[:] = RED; look = lambda k, p=B: Look(ISLE[k], p, solid)
    paint_front(T, look("front"), line["front"]); [paint_mesh(T, look("m%d" % k, M), line["m%d" % k], k) for k in range(4)]; paint_brim(T, look("brim"), line["brim"]); paint_brim(T, look("under"), line["brim"], True); paint_rest(T, look, line); T.save("Cap", True)
