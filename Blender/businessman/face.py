"""Sculpts the businessman's head, neck and the top of his chest on the base body's finest level. Unit scale, rest pose, face looks along -y, his left is +x.
Everything here is a named anatomical change, so a note like 'nose is too long' maps to one line. sculpt() works on the Drifter's skull (keep() leaves its back and ears alone); shape() then turns that into a skull of his own, and hair.py, head_skin.py and gadgets.py send their parts through the same shape().
    python face.py [out folder] [--shape]       --shape: only shape() again, on the sculpt as it was saved last. Writes cache/head_hi.npz (co, mark, plain, tris, idx into base_L3) and cache/head_ball.npz (the two eyeballs; real = where they end up). plain = the points before shape(), mark = before longer() and shape():
                                      all places on the face (here, and everything head_skin.py paints) are given on that one, so they stay the Drifter's and the trucker's"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import Clay, ss, noise3
from body import tris_of
import joints

EYE = np.array(joints.EYE); R_EYE = .0121
UPPER_LID, LOWER_LID = (-.6, .2), (.8, .2)           # degrees the lids are swung (his left, his right; minus is down): tired, the upper lid touches the iris and stays clear of the pupil
LIPS = .36                                              # how much flatter than the base body's his lips are
LONG = .0056                                            # how far his chin sits below the base body's: nose, upper lip and chin all share it
ZLOW, VLOW = 1.302, 1.262                               # the chest is taken down to here, 1.44 m in world metres, and to 1.40 in the middle of the open collar

def head_part():
    """points, triangles, their numbers in base_L3: head, neck and the top of the chest"""
    d = np.load(HERE + "/cache/base_L3.npz"); co = d["co"].astype(float); fixed = HERE + "/cache/head_part.npz"
    if os.path.exists(fixed): q = np.load(fixed); return co[q["idx"]], q["tris"], q["idx"]          # the choice of points stays the same when the body changes: skin, hair and textures count on it
    t = tris_of(d); c = co[t]; low = np.where((np.abs(c[:, :, 0]).max(1) < .085) & (c[:, :, 1].max(1) < -.03), VLOW, ZLOW); t = t[(c[:, :, 2].min(1) > low) & (np.abs(c[:, :, 0]).max(1) < .172)]; u, inv = np.unique(t, return_inverse=True); t = inv.reshape(-1, 3).astype(np.int32); np.savez(fixed, idx=u, tris=t); return co[u], t, u

def keep(p):
    """how much of the sculpt a point takes, 0..1: nothing on the skull, on the ears and behind them; the forehead is free up to the hairline, below the ears the whole front half of the neck"""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; face = ss((-.054 - y) / .036) * ss((1.662 - .25 * np.maximum(x - .030, 0) - z) / .022) * ss((.0790 - x + .30 * np.maximum(1.55 - z, 0)) / .010); low = ss((1.520 - z) / .036) * ss((.004 - y) / .046); return np.maximum(face, low) * ss((z - 1.300) / .040)

def crow_feet():
    """crow's feet of a man who has frowned at screens: many shallow lines, no two alike and different on each side: path, half width, depth"""
    rng = np.random.default_rng(47); o = []
    for sd in (1, -1):
        for k, (dz, Lk, dpt) in enumerate(((.0062, .009, .00009), (.0036, .014, .00017), (.0010, .010, .00012), (-.0018, .016, .00020), (-.0046, .012, .00014), (-.0076, .010, .00010))):
            j = rng.uniform(-1, 1, 6); dz += .0008 * j[0]; Lk *= 1 + .22 * j[1]; a = .0008 * j[2]; q = np.array([(.0523 + .0012 * j[3], -.1185, 1.5733 + dz * .45 + a), (.0561, -.1130, 1.5733 + dz * .95 + a * .5), (.0523 + Lk * .5, -.1085, 1.5732 + dz * 1.35 + .0006 * j[4]), (.0523 + Lk * .85, -.1035, 1.5727 + dz * 1.8 + .0009 * j[5])]); o.append((q * (sd, 1, 1), .00072 + .00025 * (k % 3 == 0), dpt * (1 + .25 * j[4])))
    return o

def sculpt(c):
    g, inf, cr = c.grab, c.inflate, c.crease; x0 = c.co.copy()
    # --- a long, narrow face on the same skull
    z = c.co[:, 2]; f = ss((1.588 - z) / .055) * ss((z - 1.440) / .03) * ss((-.040 - c.co[:, 1]) / .05); c.co[:, 0] *= 1 - .078 * f
    g((0, -.146, 1.474), (.0200, .030, .0160), (0, -.0024, 0), sym=False)                          # a clear chin, narrow
    inf((.0230, -.132, 1.4680), (.0130, .022, .0130), -.0016)                                      # its sides taken away
    inf((.0690, -.096, 1.6060), (.0160, .022, .0200), -.0013)                                      # temples a little hollow, in front of the hair
    g((0, -.135, 1.6300), (.0480, .030, .0300), (0, .0010, 0), sym=False)                          # a high forehead, without the round bump
    # --- brow and eyes: a light brow, drawn up at its inner ends by worry, over deep sockets
    g((.0220, -.142, 1.5915), (.0240, .022, .0110), (0, -.0018, .0002)); g((.0450, -.128, 1.5925), (.0180, .024, .0120), (.0003, -.0016, -.0010))
    g((.0110, -.144, 1.5925), (.0100, .020, .0095), (-.0006, -.0008, .0016))
    inf((.0190, -.1330, 1.5825), (.0080, .014, .0065), -.0013)                                     # the hollow between lid and nose
    inf((.0330, -.1300, 1.5862), (.0160, .014, .0042), -.0007)                                     # and under the brow
    # --- nose: straight, strong, a little too long, with a narrow bridge
    g((0, -.150, 1.5660), (.0095, .020, .0150), (0, -.0036, 0), sym=False)
    g((0, -.158, 1.5530), (.0100, .020, .0130), (0, -.0030, 0), sym=False)
    g((0, -.165, 1.5400), (.0110, .016, .0110), (.0003, -.0022, -.0012), sym=False)
    x, y, z = c.co.T; w = np.exp(-(x / .0175) ** 4) * ss((z - 1.5440) / .0100) * ss((1.5830 - z) / .0120) * ss((-.126 - y) / .012); c.co[:, 0] -= .17 * x * w          # narrow bridge
    x, y, z = c.co.T; w = np.exp(-(x / .0200) ** 6) * ss((1.5500 - z) / .0080) * ss((z - 1.5270) / .0060) * ss((-.136 - y) / .010); c.co[:, 0] -= .075 * x * w          # narrow wings
    g((0, -.166, 1.5350), (.0100, .014, .0080), (0, 0, -.0016), sym=False)                         # the tip hangs a little
    cr([(.0120, -.1560, 1.5470), (.0142, -.1525, 1.5480), (.0180, -.1460, 1.5460), (.0198, -.1420, 1.5410)], .0022, .00040, lip=.2, taper=(.35, .30))          # the groove round the wing
    g((0, -.137, 1.5768), (.0120, .022, .0125), (0, -.0028, 0), sym=False); g((0, -.143, 1.5915), (.0150, .020, .0080), (0, .0008, 0), sym=False); x, y, z = c.co.T; c.smooth(np.exp(-(x / .0100) ** 4 - ((z - 1.5845) / .0115) ** 4) * (y < -.12), 50, .6)          # root of the nose: one soft S, or it lies in shadow from socket to socket
    x, y, z = c.co.T; c.smooth(np.exp(-((np.abs(x) - .0055) / .0045) ** 2) * ss((z - 1.5400) / .0060) * ss((1.5830 - z) / .0080) * (y < -.13), 90, .6)          # the two edges of its ridge rounded, or it looks like a blade
    # --- cheeks: clear bones, hollow below them
    inf((.0530, -.112, 1.5560), (.0230, .030, .0140), .0026)
    cr([(.0690, -.058, 1.5340), (.0600, -.088, 1.5280), (.0490, -.109, 1.5180), (.0390, -.123, 1.5060)], .0170, .0040, lip=0, taper=(.40, .45))          # one long shallow slope from the ear to the corner of the mouth
    inf((.0330, -.128, 1.5420), (.0180, .020, .0150), -.0009)
    # --- the first softness of his age: under the jaw and where the jowl begins
    inf((0, -.1040, 1.4500), (.0360, .034, .0170), .0030, sym=False); inf((.0280, -.0960, 1.4560), (.0220, .034, .0150), .0018)
    inf((.0440, -.100, 1.4830), (.0170, .028, .0140), .0017); g((.0440, -.100, 1.4800), (.0190, .030, .0140), (0, 0, -.0014))
    # --- mouth: closed, thin lips pressed together
    m = np.exp(-((c.co[:, 0] / .034) ** 4)) * ss((-.118 - c.co[:, 1]) / .012); z0 = 1.5016; band = m * np.exp(-((c.co[:, 2] - z0) / .0095) ** 4); c.co[:, 2] += -(c.co[:, 2] - z0) * LIPS * band; c.co[:, 1] += .0020 * band; c.co[:, 0] *= 1 - .055 * np.exp(-((c.co[:, 2] - z0) / .0130) ** 4) * np.exp(-((c.co[:, 0] / .038) ** 6)) * ss((-.110 - c.co[:, 1]) / .012)          # and narrow
    g((.0280, -.134, 1.5010), (.0110, .016, .0080), (-.0004, .0008, -.0008)); inf((0, -.150, 1.4945), (.0260, .018, .0075), -.0010, sym=False)
    g((.0268, -.137, 1.4985), (.0062, .010, .0050), (-.0002, .0018, 0))                            # its ends tucked into the corners
    g((.0430, -.1270, 1.5862), (.0150, .018, .0075), (.0003, -.0014, -.0019))                      # the skin under the brow sags over the outer half of the lid
    c.recalc(); c.lid(EYE, 1., True, sym=UPPER_LID); c.lid(EYE, 1., False, sym=LOWER_LID)
    # --- what two days without sleep and twenty years of meetings have drawn
    inf((.0400, -.1270, 1.5290), (.0160, .022, .0190), .0013)                                      # cheek above the fold
    cr([(.0205, -.1420, 1.5440), (.0268, -.1360, 1.5330), (.0322, -.1300, 1.5190), (.0350, -.1265, 1.5060)], .0050, .00165, lip=.45, taper=(.15, .70), side=1, even=45)          # nasolabial
    cr([(.0222, -.1410, 1.5415), (.0282, -.1350, 1.5300), (.0330, -.1300, 1.5190)], .0014, .00028, lip=.2, taper=(.3, .6), side=1)
    cr([(.0290, -.1330, 1.4985), (.0315, -.1310, 1.4910), (.0322, -.1290, 1.4820)], .0028, .00070, lip=.3, taper=(.2, .70), side=1)          # from the corner of the mouth down
    inf((.0325, -.1350, 1.5648), (.0155, .012, .0044), .0024, power=.8)                            # bags
    cr([(.0190, -.1310, 1.5666), (.0255, -.1345, 1.5594), (.0345, -.1345, 1.5562), (.0445, -.1280, 1.5584)], .0020, .00155, lip=.25, taper=(.10, .5))          # tear trough
    cr([(.0215, -.1330, 1.5690), (.0300, -.1365, 1.5642), (.0390, -.1335, 1.5636), (.0470, -.1260, 1.5670)], .0008, .00042, lip=.4, taper=(.25, .4))
    cr([(.0240, -.1330, 1.5662), (.0320, -.1360, 1.5614), (.0400, -.1325, 1.5612)], .0006, .00026, lip=.4, taper=(.3, .5))
    cr([(.0044, -.1430, 1.5835), (.0056, -.1450, 1.5905), (.0076, -.1430, 1.6000)], .0021, .00066, lip=.4, sym=False, taper=(.5, .6)); cr([(-.0046, -.1430, 1.5830), (-.0058, -.1450, 1.5895), (-.0068, -.1430, 1.5975)], .0019, .00050, lip=.4, sym=False, taper=(.5, .6))          # the two worry lines, uneven
    for k, (zz, w0, w1, dpt) in enumerate(((1.6085, -.036, .030, .00014), (1.6175, -.047, .044, .00026), (1.6280, -.040, .050, .00022), (1.6385, -.030, .028, .00013))):          # soft lines across the forehead, lifted in the middle
        xs = np.linspace(w0, w1, 9); cr(np.c_[xs, np.full(9, -.138), zz - .0042 * (xs / .045) ** 2 + .0012 * np.sin(xs * 88 + 2.3 * k) + .0006 * np.sin(xs * 205 + 1.1 * k)], .0021, dpt, lip=.45, sym=False, taper=(.35, .35))
    for q, wd, dpt in crow_feet(): cr(q, wd, dpt, lip=.5, sym=False, taper=(.35, .75))
    for s in (1, -1): d, _ = c.path_dist(c.snap(np.array([(.0278, -.1350, 1.5310), (.0330, -.1300, 1.5190), (.0355, -.1265, 1.5060), (.0352, -.1250, 1.4930)]) * (s, 1, 1))); c.smooth(np.exp(-(d / .0085) ** 2), 10, .6)          # the big folds melt into the cheek
    cr([(-.0175, -.1400, 1.4862), (0, -.1450, 1.4882), (.0175, -.1400, 1.4862)], .0044, .00060, lip=.15, sym=False, taper=(.45, .45))          # under the lip
    # --- neck: thin, his Adam's apple shows over the open collar
    inf((0, -.084, 1.4230), (.0110, .020, .0165), .0046, sym=False)
    cr([(.052, -.030, 1.490), (.040, -.055, 1.440), (.017, -.068, 1.385)], .0060, -.0019, lip=.45, taper=(.2, .15))          # neck cords (negative crease = ridge)
    # --- nobody is symmetrical
    z, x = c.co[:, 2], c.co[:, 0]; face = ss((-.070 - c.co[:, 1]) / .05); c.co[:, 2] += face * (-.022 * x * ss((1.530 - z) / .03) + .009 * x * ss((z - 1.565) / .02)); c.co[:, 0] += face * .0006 * ss((1.540 - z) / .04)
    p = c.co * 24; c.recalc(); away = 1 - np.exp(-(np.linalg.norm(c.co - EYE * np.where(x > 0, 1, -1)[:, None] ** np.array([1, 0, 0]), axis=1) / .016) ** 2); c.co += c.n * ((.00055 * noise3(p, 63) + .00028 * noise3(p * 2.3, 69)) * face * away)[:, None]
    c.co = x0 + (c.co - x0) * keep(x0)[:, None]; c.recalc(); return c

def longer(p):
    """draws the face out between the eyes and the chin; the stretch fades out under the jaw and towards the ears"""
    z = p[:, 2]; s = np.clip((1.5625 - z) / .0875, 0, 1); s = np.where(s < .2, s * s / .4, s - .1) / .9; w = s * ss((z - 1.404) / .050) * ss((-.046 - p[:, 1]) / .052); return p - np.c_[0 * z, 0 * z, LONG * w]

NARROW, CHEEKS, JAW = .070, .034, .085                  # how much narrower than the Drifter's: the whole skull with its ears, the front of the face on top of that, and the jaw once more
EYES = .93                                              # size of his eyes: eyeball and lids together
def shape(p):
    """his own skull, the last step: a place on the head as sculpted so far -> the same place on his. Nothing but smooth movements of space, so hair, brows, lashes, eyes and earpiece go through it too and stay where they belong.
    A long narrow head, smaller eyes set close and deep under a low straight brow, a sloping forehead, a long hooked nose, hollow cheeks, a narrow chin that falls back. Round each eye it only moves and shrinks, so the lids stay on the ball"""
    def field(p):
        x, y, z = p.T; a = np.abs(x); D = np.zeros_like(p); G = lambda c, r: np.exp(-((a - c[0]) / r[0]) ** 2 - ((y - c[1]) / r[1]) ** 2 - ((z - c[2]) / r[2]) ** 2); front = ss((-.035 - y) / .060)
        head = ss((z - 1.418 - .012 * ss((y + .075) / .060)) / .062)                               # the neck keeps its width where the collar was sewn round it
        D[:, 0] -= x * (NARROW * head + CHEEKS * front * ss((z - 1.470) / .050) * ss((1.640 - z) / .050) + JAW * front * ss((1.535 - z) / .045) * ss((z - 1.425) / .030))
        D[:, 0] -= np.sign(x) * .22 * np.maximum(a - .0775, 0) * ss((y + .062) / .010) * ss((z - 1.505) / .015)          # ears closer to the head
        D[:, 1] += .0070 * ss((z - 1.594) / .085) * ss((-.045 - y) / .070)                         # the forehead slopes back
        D[:, 1] -= .0030 * G((.026, -.137, 1.5940), (.028, .030, .0095)) + .0012 * G((0, -.143, 1.5930), (.014, .030, .010)); D[:, 2] -= .0030 * np.exp(-((z - 1.5945) / .0120) ** 2) * front          # brow: further out and lower
        n = np.exp(-(a / .0165) ** 4) * ss((-.118 - y) / .020)                                     # the nose
        D[:, 1] -= n * (.0052 * np.exp(-((z - 1.5630) / .0105) ** 2) + .0030 * np.exp(-((z - 1.5780) / .0100) ** 2)); t = G((0, -.160, 1.5370), (.0210, .0260, .0125)); D[:, 1] -= .0035 * t; D[:, 2] -= .0052 * t; t = G((0, -.168, 1.5305), (.0110, .0100, .0055)); D[:, 1] += .0011 * t; D[:, 2] += .0010 * t          # its lower front corner rounded
        D[:, 0] -= x * (.17 - .11 * ss((z - 1.542) / .010)) * np.exp(-(a / .0230) ** 6) * ss((z - 1.518) / .008) * ss((1.585 - z) / .014) * ss((-.130 - y) / .012)
        D[:, 1] -= .0016 * G((.056, -.100, 1.5610), (.018, .030, .0110)); h = G((.050, -.103, 1.5230), (.0190, .030, .0170)); D[:, 0] -= np.sign(x) * .0024 * h; D[:, 1] += .0024 * h          # cheekbone and the hollow under it
        m = np.exp(-(a / .036) ** 4) * ss((-.112 - y) / .016) * np.exp(-((z - 1.4990) / .0150) ** 4); D[:, 1] += .0022 * m; D[:, 2] -= .0018 * m + .0012 * G((.0280, -.135, 1.5000), (.0090, .020, .0080))          # mouth: a little further back and lower, its corners down; the narrow jaw narrows it enough
        c = G((0, -.146, 1.4650), (.030, .034, .0200)); D[:, 1] += .0034 * c; D[:, 2] -= .0022 * front * ss((1.505 - z) / .040) * ss((z - 1.400) / .050)          # the chin falls back
        return D
    p = np.asarray(p, float); D = field(p); e = EYE * np.where(p[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]); w = 1 - ss((np.linalg.norm(p - e, axis=1) - .0150) / .0120); k = np.nonzero(w > 0)[0]
    if len(k): D[k] += w[k, None] * (field(e[k]) + (0, DEEP, 0) + (EYES - 1) * (p[k] - e[k]) - D[k])
    return p + D
DEEP = .0012                                            # how much further back the eyes lie in their sockets

def eye_ball(rings=60, segs=96, R=R_EYE):
    """eyeball with a corneal bulge, pole towards -y; also the angle from the pole and round it for painting"""
    th = np.r_[0, np.radians(np.linspace(1.5, 45, rings * 2 // 3)), np.radians(np.linspace(48, 178, rings // 3))]; r = R + .00085 * np.clip(1 - (np.degrees(th) / 31) ** 2, 0, None) ** .9; ph = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    v = np.concatenate([[(0, -r[0], 0)]] + [np.c_[q * np.sin(a) * np.cos(ph), np.full(segs, -q * np.cos(a)), q * np.sin(a) * np.sin(ph)] for a, q in zip(th[1:], r[1:])]); an = np.r_[0, np.repeat(th[1:], segs)]; az = np.r_[0, np.tile(ph, len(th) - 1)]; k = np.arange(segs); n = (k + 1) % segs; t = [np.c_[0 * k, 1 + n, 1 + k]]
    for i in range(len(th) - 2): a, b = 1 + i * segs + k, 1 + i * segs + n; t += [np.c_[a, b + segs, a + segs], np.c_[a, b, b + segs]]
    return v, np.concatenate(t).astype(np.int32), an, az
def eyes():
    """both eyeballs in place, looking straight ahead: points, triangles, angle from the pole, angle round it, side"""
    v, t, an, az = eye_ball(); return np.concatenate([v + EYE, v + EYE * (-1, 1, 1)]), np.concatenate([t, t + len(v)]), np.r_[an, an], np.r_[az, az], np.r_[np.ones(len(v)), -np.ones(len(v))]

def lid_gap(co, t):
    """how far the edges of the lids are above and below the middle of each pupil, millimetres at his real size (his left, his right)"""
    B = kit.BVH(co, t); o = []; z = np.arange(-.0115, .0115, .00005); ball = EYE[1] - np.sqrt(R_EYE ** 2 - z ** 2); k = len(z) // 2
    for s in (1, -1): f, _, u = B.rays(np.c_[np.full(len(z), EYE[0] * s), np.full(len(z), -.3), EYE[2] + z], np.tile([0, 1., 0], (len(z), 1))); skin = (f >= 0) & (u - .3 < ball); o.append((round(float(1086 * z[k + skin[k:].argmax()]), 1), round(float(-1086 * z[k - skin[k::-1].argmax()]), 1)))
    return o

if __name__ == "__main__":
    quick = "--shape" in sys.argv; a = [v for v in sys.argv[1:] if v != "--shape"]; out = a[0] if a else HERE + "/cache"; co, t, u = head_part(); c = Clay(np.load(HERE + "/cache/head_hi.npz")["mark"], t) if quick else sculpt(Clay(co, t)); q = longer(c.co); x = shape(q); np.savez(out + "/head_hi.npz", co=x, mark=c.co, plain=q, tris=t, idx=u)
    e, et, an, az, sd = eyes(); d = np.degrees(an); col = np.where((d < 12)[:, None], .01, np.where((d < 28.5)[:, None], (.060, .030, .015), (.5, .44, .38))); np.savez(out + "/head_ball.npz", co=e, real=shape(e), tris=et, col=col, an=an, az=az, sd=sd); k = lambda P: shape(np.array([P], float))[0]; print("head", len(co), "points; moved at most %.1f mm; eyes %.1f mm apart; head %.0f mm wide, jaw %.0f; lids above and below the pupil %s" % (1086 * np.linalg.norm(x - co, axis=1).max(), 2172 * k(EYE)[0], 2172 * np.abs(x[np.abs(q[:, 2] - 1.61) < .002, 0]).max(), 2172 * np.abs(x[(np.abs(q[:, 2] - 1.495) < .001) & (q[:, 1] < -.05), 0]).max(), lid_gap(c.co, t)))
