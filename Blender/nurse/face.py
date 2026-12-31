"""Sculpts the nurse's head, neck and upper chest on the base body's finest level. Unit scale, rest pose, face looks along -y, her left is +x.
Everything here is a named anatomical change, so a note like 'nose is too long' maps to one line. The scalp, the hairline, the ears and the back of the head stay where the base body has them (keep()).
    python face.py        writes cache/head_hi.npz (co, tris, idx into base_L3) and cache/head_ball.npz (the two eyeballs)"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import Clay, ss, noise3
from body import tris_of
import joints

EYE = np.array(joints.EYE); R_EYE = .0121
UPPER_LID, LOWER_LID = (-7.4, -6.9), (.2, 0)        # degrees the lids are swung (her left, her right): round, open eyes, the upper lid just touches the iris
ZLOW, VLOW = 1.205, 1.150                                # the chest is taken down to here, 1.37 m in world metres, and to 1.31 in the middle, below the point of the V-neck

def head_part():
    """points, triangles and their numbers in base_L3 of head, neck and upper chest"""
    d = np.load(HERE + "/cache/base_L3.npz"); t = tris_of(d); co = d["co"].astype(float); c = co[t]; keep = (c[:, :, 2].min(1) > np.where((np.abs(c[:, :, 0]).max(1) < .075) & (c[:, :, 1].max(1) < -.03), VLOW, ZLOW)) & (np.abs(c[:, :, 0]).max(1) < .172) & ~((c[:, :, 2].min(1) < 1.30) & (c[:, :, 1].max(1) > .035)); t = t[keep]; u, inv = np.unique(t, return_inverse=True); return co[u], inv.reshape(-1, 3).astype(np.int32), u

def keep(p):
    """how much of the sculpt a point takes, 0..1: nothing on the scalp, along the hairline, on the ears and behind them"""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; front = ss((-.062 - y) / .022); neck = ss((1.462 - z) / .020) * ss((-.018 - y) / .02); return np.maximum(front, neck) * ss((1.600 - z) / .022) * ss((.0745 - x + .10 * np.maximum(1.45 - z, 0)) / .006)

def sculpt(c):
    g, inf, cr = c.grab, c.inflate, c.crease; x0 = c.co.copy()
    # --- proportions: a slightly longer, narrower lower face
    f = ss((1.525 - c.co[:, 2]) / .05) * ss((c.co[:, 2] - 1.405) / .03) * ss((-.050 - c.co[:, 1]) / .04); c.co[:, 0] *= 1 - .088 * f
    f = ss((1.548 - c.co[:, 2]) / .028) * ss((c.co[:, 2] - 1.470) / .030) * ss((-.060 - c.co[:, 1]) / .045); c.co[:, 0] *= 1 - .030 * f          # the middle of the face narrower too
    low = ss((1.474 - c.co[:, 2]) / .035) * ss((c.co[:, 2] - 1.395) / .02) * ss((-.055 - c.co[:, 1]) / .05); c.co[:, 2] -= .0020 * low
    g((0, -.1455, 1.4370), (.022, .03, .015), (0, -.0040, -.0008), sym=False)                     # chin forward
    g((.0150, -.1400, 1.4350), (.0130, .020, .0140), (-.0026, 0, .0002))                          # and narrower
    inf((.0560, -.0680, 1.4560), (.024, .034, .024), -.0013)                                       # jaw corner, leaner
    inf((.0690, -.0960, 1.5620), (.018, .026, .022), -.0008)                                       # temple
    # --- brow and sockets
    g((.0190, -.1400, 1.5545), (.022, .020, .0110), (-.0002, -.0002, .0004))                      # brows a little up, no heavy brow bone
    inf((.0190, -.1330, 1.5455), (.0110, .013, .0066), -.0021)                                     # deep-set: a hollow above the inner half of the lid
    inf((.0430, -.1250, 1.5470), (.0140, .014, .0070), -.0008)                                     # and none of the skin resting on its outer half, so the lid's own fold is seen
        # --- nose: high from between the eyes on, straight and narrow, a slim tip
    g((0, -.1530, 1.5250), (.0100, .020, .0140), (.0002, -.0004, 0), sym=False); g((0, -.1430, 1.5400), (.0100, .020, .0150), (0, -.0034, 0), sym=False); g((.0085, -.1420, 1.5310), (.0085, .014, .0180), (-.0013, -.0005, 0))
    inf((.0085, -.1470, 1.5230), (.0065, .012, .0125), -.0004)
    g((0, -.1660, 1.5010), (.0120, .018, .0110), (-.0003, -.0010, .0008), sym=False); g((.0070, -.1630, 1.5010), (.0070, .013, .0100), (-.0012, 0, 0))
    g((.0150, -.1500, 1.5015), (.0095, .015, .0100), (-.0034, -.0004, 0))
    # --- cheeks
    inf((.0520, -.1130, 1.5170), (.022, .030, .0140), .0021)                                       # cheekbone
    inf((.0580, -.0880, 1.4880), (.030, .040, .025), -.0014); inf((.0450, -.1190, 1.4780), (.022, .026, .021), -.0007)          # hollow under it
    # --- mouth: set, a little down at the corners
    inf((0, -.1520, 1.4600), (.0170, .014, .0065), .0002, sym=False); inf((.0050, -.1540, 1.4710), (.0130, .014, .0055), -.0005)          # lips, not full
    g((.0245, -.1370, 1.4648), (.0095, .015, .0070), (-.0014, .0004, -.0004))
    # --- a deep socket all the way out between the brow and the lid's fold, under a firm outer brow
    cr([(.0170, -.1370, 1.5445), (.0235, -.1400, 1.5490), (.0325, -.1390, 1.5508), (.0415, -.1340, 1.5495), (.0485, -.1260, 1.5445)], .0052, .0021, lip=.06, taper=(.25, .35), even=60)
    inf((.0400, -.1360, 1.5585), (.0200, .018, .0085), .0010)
    # --- eyelids round the eyeball
    c.recalc(); c.lid(EYE, 1.0, True, sym=UPPER_LID); c.lid(EYE, 1.0, False, sym=LOWER_LID)
    g((.0465, -.1235, 1.5345), (.0095, .013, .0075), (.0007, 0, -.0013)); g((.0205, -.1320, 1.5325), (.0065, .010, .0055), (-.0003, -.0002, .0001))          # outer corners level with the inner ones, not above them; both a little further apart
    cr([(.0205, -.1335, 1.5396), (.0265, -.1360, 1.5432), (.0335, -.1355, 1.5442), (.0405, -.1310, 1.5424), (.0458, -.1255, 1.5380)], .0015, .00085, lip=.22, taper=(.25, .45), even=60)          # the fold of the upper lid, seen all along
    # --- a long night and thirty-five years
    inf((.0400, -.1290, 1.4920), (.0150, .020, .0170), .0005)                                      # cheek weight above the fold
    cr([(.0190, -.1465, 1.5060), (.0258, -.1405, 1.4960), (.0310, -.1350, 1.4835), (.0335, -.1315, 1.4700)], .0054, .00130, lip=.36, taper=(.20, .70), side=1, even=45)          # nasolabial
    inf((.0325, -.1370, 1.5262), (.0145, .012, .0044), .0014, power=.8)                            # bag
    cr([(.0195, -.1330, 1.5285), (.0258, -.1370, 1.5222), (.0345, -.1365, 1.5190), (.0435, -.1300, 1.5205)], .0022, .00115, lip=.25, taper=(.10, .5))          # tear trough
    cr([(.0185, -.1410, 1.5250), (.0250, -.1400, 1.5150), (.0340, -.1350, 1.5085), (.0430, -.1275, 1.5055)], .0050, .00085, lip=.2, taper=(.25, .6))          # and its run-out over the cheek
    cr([(.0225, -.1350, 1.5302), (.0300, -.1380, 1.5262), (.0390, -.1350, 1.5258), (.0460, -.1280, 1.5290)], .0008, .00030, lip=.4, taper=(.3, .4))
    cr([(.0052, -.1420, 1.5450), (.0063, -.1435, 1.5515), (.0078, -.1420, 1.5600)], .0021, .00018, lip=.35, sym=False, taper=(.5, .6))          # a faint frown, uneven
    cr([(-.0050, -.1420, 1.5465), (-.0059, -.1435, 1.5520), (-.0066, -.1420, 1.5570)], .0019, .00012, lip=.35, sym=False, taper=(.5, .6))
    for k, (z, w0, w1, dpt) in enumerate(((1.5660, -.024, .032, .00010), (1.5745, -.036, .034, .00018), (1.5835, -.030, .036, .00014))):          # shallow lines across the forehead, no two alike
        xs = np.linspace(w0, w1, 9); cr(np.c_[xs, np.full(9, -.137), z - .0030 * (xs / .045) ** 2 + .0010 * np.sin(xs * 95 + 1.9 * k) + .0005 * np.sin(xs * 210 + 2.6 * k)], .0015, dpt, lip=.5, sym=False, taper=(.4, .4))
    cr([(.0252, -.1360, 1.4625), (.0276, -.1345, 1.4555), (.0284, -.1330, 1.4475)], .0030, .00035, lip=.3, taper=(.2, .75), side=1)          # from the corner of the mouth down
    inf((.0380, -.1180, 1.4480), (.0130, .018, .0110), .0003)                                      # the first weight along the jaw
    for s in (1, -1): d, _ = c.path_dist(c.snap(np.array([(.0260, -.1395, 1.4950), (.0310, -.1345, 1.4830), (.0335, -.1310, 1.4700), (.0330, -.1295, 1.4580)]) * (s, 1, 1))); c.smooth(np.exp(-(d / .0085) ** 2), 16, .6)          # the big folds melt into the cheek
    # --- neck: a little slimmer in front of the nape, its two cords
    x, y, z = c.co.T; c.co[:, 0] = x * (1 - .050 * ss((1.445 - z) / .03) * ss((z - 1.325) / .05) * ss((.012 - y) / .035))
    cr([(.0490, -.0300, 1.4500), (.0350, -.0555, 1.4060), (.0145, -.0655, 1.3560)], .0065, -.0012, lip=.45, taper=(.25, .15))
    # --- nobody is symmetrical
    z, x = c.co[:, 2], c.co[:, 0]; face = ss((-.072 - c.co[:, 1]) / .05); c.co[:, 2] += face * (.018 * x * ss((1.495 - z) / .03) + .010 * x * ss((z - 1.526) / .02)); c.co[:, 0] += face * .0006 * ss((1.482 - z) / .04)
    p = c.co * 24; c.recalc(); away = 1 - np.exp(-(np.linalg.norm(c.co - EYE * np.where(x > 0, 1, -1)[:, None] ** np.array([1, 0, 0]), axis=1) / .016) ** 2); c.co += c.n * ((.00030 * noise3(p, 3) + .00015 * noise3(p * 2.3, 9)) * face * away)[:, None]
    c.co = x0 + (c.co - x0) * keep(x0)[:, None]; c.recalc(); return c

def eye_ball(rings=60, segs=96, R=R_EYE):
    """eyeball with a corneal bulge, pole towards -y; also the angle from the pole and round it for painting"""
    th = np.r_[0, np.radians(np.linspace(1.5, 45, rings * 2 // 3)), np.radians(np.linspace(48, 178, rings // 3))]; r = R + .00085 * np.clip(1 - (np.degrees(th) / 31) ** 2, 0, None) ** .9; ph = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    v = np.concatenate([[(0, -r[0], 0)]] + [np.c_[q * np.sin(a) * np.cos(ph), np.full(segs, -q * np.cos(a)), q * np.sin(a) * np.sin(ph)] for a, q in zip(th[1:], r[1:])]); an = np.r_[0, np.repeat(th[1:], segs)]; az = np.r_[0, np.tile(ph, len(th) - 1)]; k = np.arange(segs); n = (k + 1) % segs; t = [np.c_[0 * k, 1 + n, 1 + k]]
    for i in range(len(th) - 2): a, b = 1 + i * segs + k, 1 + i * segs + n; t += [np.c_[a, b + segs, a + segs], np.c_[a, b, b + segs]]
    return v, np.concatenate(t).astype(np.int32), an, az
def eyes():
    """both eyeballs in place, looking straight ahead: points, triangles, angle from the pole, angle round it, side"""
    v, t, an, az = eye_ball(); return np.concatenate([v + EYE, v + EYE * (-1, 1, 1)]), np.concatenate([t, t + len(v)]), np.r_[an, an], np.r_[az, az], np.r_[np.ones(len(v)), -np.ones(len(v))]

if __name__ == "__main__":
    co, t, u = head_part(); c = sculpt(Clay(co, t)); m = np.linalg.norm(c.co - co, axis=1) * 1e3; k = keep(co) < .02; np.savez(HERE + "/cache/head_hi.npz", co=c.co, tris=t, idx=u); e, et, an, az, sd = eyes(); d = np.degrees(an); col = np.where((d < 12)[:, None], .01, np.where((d < 28.5)[:, None], (.045, .022, .010), (.5, .44, .38))); np.savez(HERE + "/cache/head_ball.npz", co=e, tris=et, col=col, an=an, az=az, sd=sd); print("head", len(co), "points; moved at most %.1f mm, on scalp and ears %.2f" % (m.max(), m[k].max()))
