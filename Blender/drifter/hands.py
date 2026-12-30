"""Sculpts the hands on the base body's finest level (left side; the right is its mirror until painting). Unit scale rest pose."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import Clay, ss, noise3, fbm
from body import tris_of, weights_for, IX, NAMES

def hand_part(level):
    """left hand and lower forearm"""
    d = np.load(HERE + "/cache/base_L%d.npz" % level); t = tris_of(d); co = d["co"].astype(float)
    if level == 0: co = np.load(HERE + "/cache/base_L3.npz")["co"][:len(co)].astype(float)
    a = np.array([0.2941, 0.002, 1.0905]); b = np.array([0.3758, -0.0635, 0.8816]); s = (co - a) @ (b - a) / ((b - a) @ (b - a)); keep = (s[t].min(1) > 0.45) & (co[t][:, :, 0].min(1) > 0.24)
    t = t[keep]; u, inv = np.unique(t, return_inverse=True); return co[u], inv.reshape(-1, 3).astype(np.int32), u

S = "C:/Users/jorda/AppData/Local/Temp/claude/s/993413141030/scratchpad/"

def frame():
    """back-of-hand direction in the rest pose"""
    from joints import L
    a = np.array(L["Hand"]); i = np.array(L["Index"][0]); p = np.array(L["Pinky"][0]); n = np.cross(i - a, p - a); return n / np.linalg.norm(n)

def knuckles(co, W, broad=1.0, folds=1.0, wmin=0.0):
    """displacement for the finger joints at any points: broad knobs, plus skin folds no narrower than wmin.
    The sculpt uses it at mesh resolution, the texture bake again at texel resolution."""
    from joints import L
    back = frame(); back = back if back[0] > 0 else -back; w = np.zeros(len(co))
    for f, big in (("Index", 1.0), ("Middle", 1.05), ("Ring", 0.95), ("Pinky", 0.85), ("Thumb", 1.1)):
        q = [np.array(p) for p in L[f]]; own = np.clip(W[:, [IX["LeftHand%s%d" % (f, k)] for k in (1, 2, 3)]].sum(1) * 1.6 - 0.3, 0, 1)
        for j in (1, 2):
            ax = q[j + 1] - q[j - 1]; ax /= np.linalg.norm(ax); r = co - q[j]; s = r @ ax; side = r - s[:, None] * ax; sn = side / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
            d = back if f != "Thumb" else np.array([0.35, -0.55, 0.55]); d = d - (d @ ax) * ax; d /= np.linalg.norm(d); cs = sn @ d; near = np.exp(-(s / 0.012) ** 4) * own
            wob = 0.00045 * noise3(co * 420, 3 + j) + 0.0009 * noise3(co * 130, 7 + j)
            w += broad * near * ss((cs - 0.1) / 0.6) * np.exp(-(s / 0.0058) ** 2) * (0.00095 if j == 1 else 0.00035) * big
            wd = max(0.00050, wmin)
            for o, dp in ((-0.0052, .5), (-0.0029, .9), (-0.0004, 1.0), (0.0021, .8), (0.0045, .45)) if j == 1 else ((-0.0018, .7), (0.0006, .8), (0.0028, .35)):
                w -= folds * near * ss((cs - 0.35) / 0.5) * dp * 0.00048 * big * np.exp(-((s - o + wob - 0.0035 * (1 - cs)) / wd) ** 2)
            wd = max(0.00080, wmin)
            for o, dp in ((-0.0010, 1.0), (0.0012, .55)) if j == 1 else ((0.0, .8),):
                w -= folds * near * ss((-cs - 0.05) / 0.5) * dp * 0.00065 * np.exp(-((s - o + wob * 0.6) / wd) ** 2)
    return w

# how far each side of the wrist moves inwards, millimetres at his own size, along the wrist (0 = joint, + = towards the fingers): little finger's edge, thumb's edge, palm, back.
# The base body's wrist is as thick as a forearm; a man's is about 60 by 44
WRIST = np.array([(-95, 0, 0, 0, 0), (-70, 0, .9, 1.0, 2.5), (-45, .3, 1.6, 2.2, 4.2), (-25, .3, 1.5, 3.0, 4.2), (-10, .2, .9, 4.0, 3.6), (0, 1.0, .4, 4.9, 3.0), (8, 2.5, 0, 5.3, 2.2), (14, 3.1, 0, 4.7, 1.2), (20, 2.8, .7, 3.2, .4), (26, 1.9, 1.6, 1.4, 0), (32, 1.0, 2.1, .3, 0), (40, .3, 1.5, 0, 0), (50, 0, 0, 0, 0)])
FOUR = ("Index", "Middle", "Ring", "Pinky")
def wrist_frame():
    """wrist joint, direction towards the fingers, back of the hand, side of the thumb"""
    from joints import L
    u = lambda v: v / np.linalg.norm(v); a, b, e = (np.array(L[k]) for k in ("ForeArm", "Hand", "HandEnd")); ax = u(u(b - a) + u(e - b)); bk = frame(); bk = bk if bk[0] > 0 else -bk; bk = u(bk - (bk @ ax) * ax); return b, ax, bk, np.cross(ax, bk)
def wrist(c):
    """narrows the wrist between forearm and hand, easing into the ball of the thumb and the little finger's edge, with the head of the ulna showing on the back"""
    from joints import SCALE
    from scipy.interpolate import PchipInterpolator
    k = 1e3 * SCALE; b, ax, bk, sd = wrist_frame(); r = (c.co - b) * k; s, x, y = r @ ax, r @ sd, r @ bk; g = np.arange(-104, 60, 4.0); lim = np.array([[f(v[(np.abs(s - z) < 2.2) & (np.abs(x) < 75)]) for v, f in ((x, np.min), (x, np.max), (y, np.min), (y, np.max))] for z in g])
    for _ in range(2): lim[1:-1] = (lim[:-2] + 2 * lim[1:-1] + lim[2:]) / 4
    lo, hi, pa, ba = (np.interp(s, g, lim[:, i]) for i in range(4)); dl, dt, dp, db = PchipInterpolator(WRIST[:, 0], WRIST[:, 1:], extrapolate=False)(np.clip(s, -95, 50)).T; t, q = np.clip((x - lo) / (hi - lo), 0, 1), np.clip((y - pa) / (ba - pa), 0, 1)
    c.co += (((1 - t) * dl - t * dt)[:, None] * sd + ((1 - q) * dp - q * db)[:, None] * bk) / k; c.recalc()
    p = b + (ax * 6. + unit_(bk * .74 - sd * .68) * 60) / k; i, _, d = c.kit.BVH(c.co, c.tris).rays([p], [unit_(sd * .68 - bk * .74)]); p = p + unit_(sd * .68 - bk * .74) * d[0]; e = np.linalg.norm(c.co - p, axis=1) * k; c.co += c.n * (2.2 * np.exp(-(e / 9.5) ** 2) / k)[:, None]; c.recalc()
def unit_(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)
# how far the little finger's edge of the palm moves inwards, millimetres at his own size, along the line from the wrist joint to the middle knuckle. The base body is widest in mid-palm there;
# worked out for the finished light mesh as he stands, fingers side by side: one evenly bent line from the wrist to the little finger's knuckle, and nowhere farther out than there
HEEL = np.array([(14, 0), (18, .1), (22, 1.1), (26, 1.5), (30, 1.9), (35, 2.4), (40, 3.0), (45, 3.5), (50, 4.5), (55, 5.5), (60, 6.4), (65, 6.4), (70, 5.3), (75, 3.6), (80, 2.1), (85, 1.1), (90, .6), (95, .1), (101, 0)])
def across(co):
    """millimetres past the wrist joint towards the middle knuckle, and across the palm towards the thumb"""
    from joints import L, SCALE
    b, m, i, p = (np.array(q) for q in (L["Hand"], L["Middle"][0], L["Index"][0], L["Pinky"][0])); ax = unit_(m - b); r = (co - b) * 1e3 * SCALE; return r @ ax, r @ unit_(i - p - ((i - p) @ ax) * ax), unit_(i - p - ((i - p) @ ax) * ax)
def heel(c):
    """the little finger's edge of the hand: one gentle line from the wrist to that finger's knuckle, where the hand is widest"""
    from joints import SCALE
    from scipy.interpolate import PchipInterpolator
    k = 1e3 * SCALE; s, x, sd = across(c.co); g = np.arange(0, 109, 4.); lo = np.array([x[np.abs(s - z) < 2.2].min() for z in g])
    for _ in range(2): lo[1:-1] = (lo[:-2] + 2 * lo[1:-1] + lo[2:]) / 4
    c.co += (PchipInterpolator(*HEEL.T)(np.clip(s, HEEL[0, 0], HEEL[-1, 0])) * (1 - ss((x - np.interp(s, g, lo)) / 36)) / k)[:, None] * sd; c.recalc()
REACH = .033          # metres behind the little finger's knuckle over which its pull on the palm dies away; any shorter and the skin in the bend folds over itself when he grips
def own_palm(W, x, at, S="Left"):
    """the edge of the palm belongs to the hand. The weights spread from the bones gave the little finger up to nine tenths of it, so laying that finger, spread 33 degrees in the sculpt, beside the
    others pushed the whole edge out by 6 mm. x: points; at: wrist, knuckle and next joint of that finger in the same place and size; S: whose columns of W are meant"""
    h, m, e = at; f = ss(1 + (x - m) @ unit_(unit_(e - m) + unit_(m - h)) / REACH); W = W.copy(); i, k = IX[S + "HandPinky1"], IX[S + "Hand"]; off = W[:, i] * (1 - f); W[:, i] -= off; W[:, k] += off; return W
def heads(c):
    """the knuckle row: four heads of bone under the skin, the middle one highest, hollows between them, and the tendons that run up to them from the wrist"""
    from joints import L, SCALE
    k = 1e3 * SCALE; b, ax, bk, sd = wrist_frame(); B = c.kit.BVH(c.co, c.tris); q = [(np.array(L[f][0]), np.array(L[f][1])) for f in FOUR]; up = np.clip(c.n @ bk * 1.6 - .1, 0, 1); h = np.zeros(len(c.co)); top = []; root = []
    for (m, _), x0 in zip(q, (6., 2., -3., -8.)): top.append(m + bk * B.rays([m], [bk])[2][0]); o = b + (ax * 20 + sd * x0 + bk * 60) / k; root.append(o - bk * B.rays([o], [-bk])[2][0])
    def along(p, f): f = unit_(f - (f @ bk) * bk); r = (c.co - p) * k; return r @ f, r @ np.cross(f, bk)          # millimetres along a direction on the back of the hand, and across it
    for (m, e), p, a, wd in zip(q, top, (2.6, 3.3, 2.7, 2.2), (6.2, 6.4, 5.7, 5.3)): s, x = along(p, e - m); h += a * np.exp(-np.where(s < 0, np.abs(s / 8.0) ** 2.4, np.abs(s / 9.5) ** 1.8) - np.abs(x / wd) ** 2.4)
    for i in range(3): s, x = along((top[i] + top[i + 1]) / 2, unit_(q[i][1] - q[i][0]) + unit_(q[i + 1][1] - q[i + 1][0])); h -= 1.3 * np.exp(-((s - 2) / 10.) ** 2 - (x / 3.8) ** 2)
    for r, p, a in zip(root, top, (.75, .90, .80, .60)): s, x = along(r, p - r); l = np.linalg.norm(p - r) * k; h += a * np.exp(-(x / 2.5) ** 2) * ss((s / l - .10) / .45) * ss((1.02 - s / l) / .10)
    for i in range(3): r, p = (root[i] + root[i + 1]) / 2, (top[i] + top[i + 1]) / 2; s, x = along(r, p - r); l = np.linalg.norm(p - r) * k; h -= .75 * np.exp(-(x / (1.6 + 2.6 * np.clip(s / l, 0, 1))) ** 2) * ss((s / l - .25) / .4) * ss((1.0 - s / l) / .25)
    c.co += c.n * (h * up / k)[:, None]; c.recalc()
TURN = dict(Index=20, Middle=25, Ring=13)          # degrees
def tips(c):
    """nail and fingertip turned about the finger's own axis, away from the thumb, so the nail lies in line with the creases behind it"""
    from joints import L
    W = weights_for(c.co); bk = frame(); bk = bk if bk[0] > 0 else -bk
    for f, deg in TURN.items():
        q = [np.array(p) for p in L[f]]; ax = unit_(q[3] - q[2]); own = np.clip(W[:, [IX["LeftHand%s%d" % (f, j)] for j in (2, 3)]].sum(1) * 1.6 - .3, 0, 1); s = (c.co - q[2]) @ ax; i = np.nonzero((own > 0) & (s > -.0025))[0]; m = i[(s[i] > .003) & (s[i] < .014)]; o = c.co[m].mean(0); d = unit_(bk - (bk @ ax) * ax); th = np.cross(ax, d); th = th if th @ (np.array(L["Thumb"][2]) - q[2]) > 0 else -th
        a = -np.radians(deg) * ss((s[i] + .0025) / .0115) * own[i]; r = c.co[i] - o; u, v = r @ d, r @ th; c.co[i] += (u * (np.cos(a) - 1) - v * np.sin(a))[:, None] * d + (v * (np.cos(a) - 1) + u * np.sin(a))[:, None] * th
    c.recalc()

PINKY = (np.array([-180, -140, -57, -3, 53, 132, 180.]), np.array([-180, -146, -66, -3, 70, 138, 180.]))          # degrees round the finger, 0 = back, + = towards the thumb: where the skin and the nail's edges lie, and where they go
def little(c):
    """the little finger's nail was not half as wide as the finger and stood out beyond it like a claw. It spreads round the finger, the walls of skin beside it move along, and the pad in front of and under it becomes fuller and round"""
    from joints import L, SCALE
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    W = weights_for(c.co); bk = frame(); bk = bk if bk[0] > 0 else -bk; q = [np.array(p) for p in L["Pinky"]]; ax = unit_(q[3] - q[2]); own = np.clip(W[:, [IX["LeftHandPinky%d" % j] for j in (2, 3)]].sum(1) * 1.6 - .3, 0, 1); s = (c.co - q[2]) @ ax; i = np.nonzero((own > 0) & (s > .0015))[0]; m = i[(s[i] > .003) & (s[i] < .012)]; o = c.co[m].mean(0); o = o - ((o - q[2]) @ ax) * ax; d = unit_(bk - (bk @ ax) * ax); th = np.cross(ax, d); th = th if th @ (np.array(L["Thumb"][2]) - q[2]) > 0 else -th
    B = c.kit.BVH(c.co, c.tris); Z = np.arange(.001, s[i].max(), .0008); A = np.radians(np.arange(0, 360, 5.)); R = np.array([B.rays(np.repeat((o + ax * z)[None], 72, 0), np.cos(A)[:, None] * d + np.sin(A)[:, None] * th, 0, .02)[2] for z in Z]); h = np.fft.rfft(R, axis=1); h[:, 4:] = 0; R = gaussian_filter1d(np.fft.irfft(h, 72, axis=1), 1.5, axis=0, mode="nearest")          # the finger without its nail
    def at(z, a): z = np.clip((z - Z[0]) / .0008, 0, len(Z) - 1.001); j = z.astype(int); z = z - j; a = np.degrees(a) % 360 / 5; k = a.astype(int) % 72; a = a - np.floor(a); e = lambda j: R[j, k] * (1 - a) + R[j, (k + 1) % 72] * a; return e(j) * (1 - z) + e(j + 1) * z
    r = c.co[i] - o; u, v, z = r @ d, r @ th, r @ ax; p, l = np.arctan2(v, u), np.hypot(u, v); e = ss((z - .0035) / .0045) * ss(l / .0030) * own[i]; g = p + (np.radians(PchipInterpolator(*PINKY)(np.degrees(p))) - p) * e; pad = ss((.0014 - u) / .0050) * own[i]; end = s[i].max(); f = l * at(z, g) / at(z, p) * (1 + .07 * pad * ss((z - .009) / .005)) * (1 - .05 * np.exp(-((z - .0145) / .003) ** 2) * np.exp(-((np.abs(np.degrees(g)) - 88) / 22) ** 2)); z0 = z; z = z + .0011 * pad * ss((z - .010) / (end - .010)) - .0004 * (1 - pad) * ss((z - .0145) / .003) * own[i]; m = np.clip(end - z, 0, None); z = z + (m - m * np.clip(m / .0090, 1e-6, 1) ** .28) * own[i]          # blunt like the ring finger's end, it ran to a point
    a, h1 = np.abs(np.degrees(g)), at(z0, .5 * np.pi + 0 * g); wall = .97 * np.where(g > 0, h1, np.maximum(at(z0, -.5 * np.pi + 0 * g), .93 * h1) * (1 - .10 * ss((z0 - end + .0080) / .0050))); f = f + .00062 / SCALE * ss((-np.degrees(g) - 6) / 36) * ss((78 - a) / 12) * (1 - .7 * ss((z0 - end + .0050) / .0040)) * e; f = f + np.maximum(wall - f, 0) * ss((a - np.where(g > 0, 70, 64)) / 12) * ss((np.where(g > 0, 112, 140) - a) / np.where(g > 0, 18, 40)) * e          # the skin beside the nail stands as high as the nail and runs down to the tip with it, as on the ring finger
    c.co[i] = o + ax * z[:, None] + d * (f * np.cos(g))[:, None] + th * (f * np.sin(g))[:, None]; c.recalc()
    B = c.kit.BVH(c.co, c.tris); a0, a1 = end - .0148 / SCALE, end - .0100 / SCALE; ray = lambda z, g: B.rays(o + ax * z[:, None], np.cos(g)[:, None] * d + np.sin(g)[:, None] * th, 0, .02)[2]; j = np.nonzero((z > a0) & (z < a1) & (np.abs(np.degrees(g)) < 70))[0]; v = np.repeat(1., len(j)); r0, r1 = ray(a0 * v, g[j]), ray(a1 * v, g[j]); u = (z[j] - a0) / (a1 - a0); up = np.maximum(r0 + (r1 - r0) * u - .00012 - .00010 * np.exp(-((u - .62) / .10) ** 2) - f[j], 0) * ss((70 - np.abs(np.degrees(g[j]))) / 14); c.co[i[j]] += (np.cos(g[j])[:, None] * d + np.sin(g[j])[:, None] * th) * (up * own[i[j]])[:, None]; c.recalc()          # the skin above the nail lay over it like a shelf with a groove below: it runs out flat onto it

def sculpt(c, lines):
    c.recalc(); c.co += c.n * knuckles(c.co, weights_for(c.co), wmin=0.00095)[:, None]
    for name, wd, dp, lip in lines["order"]: c.crease(lines[name], wd, dp, lip=lip, sym=False, taper=(0.15, 0.3))
    p = c.co * 60; c.recalc(); arm = 1 - np.clip((c.co[:, 2] - 0.93) / 0.03, 0, 1); c.co += c.n * (arm * (0.00022 * noise3(p, 5) + 0.00010 * noise3(p * 2.7, 6)))[:, None]; c.recalc()
    wrist(c); heel(c); heads(c); tips(c); little(c); return c

def marks(co, t):
    """veins and palm lines, placed by pointing at the preview renders"""
    from pick import picker
    V = os.path.dirname(os.path.abspath(__file__)) + "/hand_view.json"; B = picker(V, "hand0_b", co, t); P = picker(V, "hand0_p", co, t); m = {}
    m["v1"] = B([(352, 172), (338, 232), (300, 300), (262, 352), (232, 428)]); m["v2"] = B([(338, 232), (352, 300), (322, 372), (318, 440)]); m["v3"] = B([(392, 150), (396, 230), (378, 306), (392, 380), (406, 446)])
    m["v4"] = B([(300, 300), (258, 268), (214, 258)]); m["v5"] = B([(378, 306), (352, 300)]); m["v6"] = B([(300, 60), (318, 116), (352, 172)]); m["v7"] = B([(410, 40), (392, 96), (392, 150)])
    m["life"] = P([(438, 330), (372, 318), (306, 300), (272, 252), (258, 206)]); m["head"] = P([(438, 338), (366, 352), (290, 372), (206, 392)]); m["heart"] = P([(356, 440), (300, 424), (236, 424), (168, 440)]); m["fate"] = P([(262, 392), (268, 330), (262, 268)])
    m["w1"] = P([(306, 158), (232, 176), (154, 190)]); m["w2"] = P([(310, 148), (232, 162), (150, 172)])
    for k, v in m.items():
        assert not np.isnan(v).any(), "missed the hand: " + k
    m["order"] = [("v1", .0016, -.00062, 0), ("v2", .0014, -.00050, 0), ("v3", .0015, -.00055, 0), ("v4", .0013, -.00045, 0), ("v5", .0012, -.0004, 0), ("v6", .0017, -.0006, 0), ("v7", .0016, -.0005, 0),
                  ("life", .0015, .00095, .3), ("head", .0014, .00080, .3), ("heart", .0014, .00085, .3), ("fate", .0014, .0003, .2), ("w1", .0024, .0006, .3), ("w2", .0022, .0004, .3)]
    return m

if __name__ == "__main__":
    co, t, u = hand_part(3); c = sculpt(Clay(co, t), marks(co, t)); np.savez(HERE + "/cache/hand_hi.npz", co=c.co, tris=t, idx=u); print("hand", len(co), "max move mm", (np.linalg.norm(c.co - co, axis=1).max() * 1e3).round(1))
