"""Sculpts the drifter's head on the base body's finest level. Unit scale, face looks along -y.
Everything here is a named anatomical change, so a note like 'nose is too crooked' maps to one line."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import Clay, ss, noise3, fbm
from body import tris_of

EYE = np.array([0.0326, -0.1218, 1.5737])
UPPER_LID, LIPS = (-4.5, -0.3), .32          # degrees the upper lids are swung (his left, his right; minus is down); how much flatter than the base body's his lips are

def head_part(level):
    d = np.load(HERE + "/cache/base_L%d.npz" % level); t = tris_of(d); co = d["co"].astype(float)
    if level == 0: co = np.load(HERE + "/cache/base_L3.npz")["co"][:len(co)].astype(float)
    keep = (co[t][:, :, 2].min(1) > 1.33) & (np.abs(co[t][:, :, 0]).max(1) < 0.16); t = t[keep]; u, inv = np.unique(t, return_inverse=True)
    return co[u], inv.reshape(-1, 3).astype(np.int32), u

def crow_feet():
    """crow's feet: many shallow lines, no two alike and different on each side: path, half width, depth. sculpt() lays soft folds along them, skin.relief() the sharp creases at their bottom"""
    rng = np.random.default_rng(12); o = []
    for sd in (1, -1):
        for k, (dz, Lk, dpt) in enumerate(((.0068, .008, .00010), (.0040, .013, .00019), (.0016, .010, .00013), (-.0006, .015, .00022), (-.0030, .011, .00015), (-.0056, .013, .00018), (-.0085, .009, .00010))):
            j = rng.uniform(-1, 1, 6); dz += .0007 * j[0]; Lk *= 1 + .22 * j[1]; a = .0008 * j[2]; q = np.array([(.0522 + .0012 * j[3], -.1185, 1.5735 + dz * .45 + a), (.0560, -.1130, 1.5735 + dz * .95 + a * .5), (.0522 + Lk * .5, -.1085, 1.5735 + dz * 1.35 + .0006 * j[4]), (.0522 + Lk * .85, -.1040, 1.5732 + dz * 1.8 + .0009 * j[5])]); o.append((q * (sd, 1, 1), .00065 + .0002 * (k % 3 == 0), dpt * (1 + .25 * j[4])))
    return o
def nose_root(c):
    """the step under the forehead at the root of the nose, eased into one long S: with the head bowed it lay in shadow from socket to socket and the brows grew together into one dark bar. Ends 5 mm before the inner corners of the eyes; the sockets and the lids stay as they are"""
    g = c.grab
    g((0.0, -0.137, 1.5768), (0.0135, 0.022, 0.0125), (0, -0.0034, 0.0), sym=False)               # the hollow half filled
    g((0.0, -0.143, 1.5915), (0.0150, 0.020, 0.0080), (0, 0.0010, 0.0), sym=False)                # the bulge above it set back
    x, y, z = c.co.T; c.smooth(np.exp(-(x / 0.0115) ** 4 - ((z - 1.5845) / 0.0115) ** 4) * (y < -0.12), 50, 0.6)
def ear_groove(c):
    """pressing the ears flat leaves of the rolled rim a sliver half a millimetre high lying over a slit, which reads as a pen line. Melt the slit and sink the groove inside the rim, front and back of the ear together so it keeps its thickness; everything moves towards the head, so nothing can meet the hat"""
    from scipy.interpolate import CubicSpline
    P = np.array([(-.0400, 1.5588), (-.0428, 1.5650), (-.0434, 1.5698), (-.0424, 1.5732), (-.0403, 1.5752), (-.0366, 1.5762), (-.0322, 1.5750), (-.0282, 1.5710), (-.0258, 1.5658), (-.0249, 1.5602), (-.0254, 1.5538), (-.0270, 1.5482), (-.0296, 1.5436)])      # y, z along the inner edge of the rim
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; P = CubicSpline(l, P)(np.linspace(0, l[-1], 40)); m = np.array([-.0350, 1.5600]); Q = P + (m - P) / np.linalg.norm(m - P, axis=1, keepdims=True) * .0007
    ear = ss((np.abs(c.co[:, 0]) - .0700) / .0015)
    def near(P):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; r = np.full(len(c.co), 1e9); t = np.zeros(len(c.co)); q = c.co[:, 1:]
        for k in range(len(P) - 1):
            ab = P[k + 1] - P[k]; u = np.clip((q - P[k]) @ ab / (ab @ ab), 0, 1); d = np.linalg.norm(q - P[k] - u[:, None] * ab, axis=1); i = d < r; r[i] = d[i]; t[i] = (s[k] + u[i] * (s[k + 1] - s[k])) / s[-1]
        return r, ear * ss(t / .06) * ss((1 - t) / .22)
    r, w = near(P); c.smooth(w * np.exp(-(r / .0021) ** 2), 140, .6)          # with fewer rounds a hook is left hanging over the groove, and draws a hairline
    r, w = near(Q); c.co[:, 0] -= np.sign(c.co[:, 0]) * w * .0014 * np.exp(-(r / .0018) ** 2); c.smooth(w * np.exp(-(r / .0023) ** 2), 10, .5)
def sculpt(c):
    g, inf, cr = c.grab, c.inflate, c.crease
    # --- skull and proportions
    f = ss((1.60 - c.co[:, 2]) / 0.05) * ss((c.co[:, 2] - 1.44) / 0.03) * ss((-0.045 - c.co[:, 1]) / 0.04)      # narrower lower face
    c.co[:, 0] *= 1 - 0.055 * f
    low = ss((1.512 - c.co[:, 2]) / 0.04) * ss((c.co[:, 2] - 1.43) / 0.02) * ss((-0.05 - c.co[:, 1]) / 0.05); c.co[:, 2] -= 0.0042 * low     # longer jaw
    g((0.0, -0.146, 1.474), (0.026, 0.03, 0.017), (0, -0.0034, -0.0010), sym=False)               # chin forward
    g((0.017, -0.140, 1.470), (0.015, 0.02, 0.014), (0.0028, -0.0010, -0.0004))                   # and squarer
    inf((0.062, -0.063, 1.497), (0.022, 0.032, 0.024), 0.0030)                                    # jaw corner
    inf((0.071, -0.095, 1.604), (0.022, 0.028, 0.024), -0.0032)                                   # temple hollow
    # --- brow and eyes
    g((0.022, -0.142, 1.5915), (0.027, 0.022, 0.0125), (0, -0.0036, -0.0012))                     # heavy brow ridge
    g((0.046, -0.128, 1.5925), (0.019, 0.024, 0.0130), (0.0008, -0.0022, -0.0026))
    g((0.0, -0.143, 1.590), (0.013, 0.02, 0.012), (0, -0.0016, -0.0004), sym=False)
    g((0.0150, -0.146, 1.5890), (0.0150, 0.022, 0.0110), (-0.0008, -0.0008, -0.0014))             # drawn together a little: worn out and on his guard
    # --- nose: long, humped, broken once
    g((0.0, -0.150, 1.5640), (0.0105, 0.02, 0.0135), (0.0017, -0.0036, 0.0), sym=False)
    g((0.0, -0.158, 1.5520), (0.0120, 0.02, 0.0110), (0.0012, -0.0014, 0.0), sym=False)
    g((0.0, -0.165, 1.5380), (0.0130, 0.016, 0.0110), (-0.0007, -0.0012, -0.0020), sym=False)
    g((0.0165, -0.147, 1.5385), (0.0085, 0.012, 0.0090), (0.0012, 0.0002, 0.0002))
    inf((0.0085, -0.146, 1.5600), (0.0060, 0.012, 0.0120), 0.0008)                                # bony sidewall
    # --- cheeks
    inf((0.0550, -0.110, 1.5560), (0.026, 0.034, 0.0180), 0.0030)                                 # cheekbone
    cr([(0.0700, -0.058, 1.5330), (0.0610, -0.088, 1.5270), (0.0510, -0.109, 1.5180), (0.0410, -0.123, 1.5080)], 0.0190, 0.0032, lip=0, taper=(0.40, 0.45))          # hollow under it: one long shallow slope from the ear to the corner of the mouth
    inf((0.0330, -0.128, 1.5420), (0.0180, 0.020, 0.0150), -0.0006)
    # --- mouth: thinner, set, slightly down at the corners
    m = np.exp(-((c.co[:, 0] / 0.034) ** 4)) * ss((-0.118 - c.co[:, 1]) / 0.012); z0 = 1.5012
    band = m * np.exp(-((c.co[:, 2] - z0) / 0.0095) ** 4); c.co[:, 2] += -(c.co[:, 2] - z0) * LIPS * band; c.co[:, 1] += 0.0016 * band
    g((0.0285, -0.134, 1.5010), (0.0110, 0.016, 0.0080), (0.0006, 0.0008, -0.0018))
    inf((0.0, -0.150, 1.4945), (0.0260, 0.018, 0.0075), -0.0012, sym=False)                        # the lower lip less of a cushion
    g((0.0268, -0.137, 1.4985), (0.0062, 0.010, 0.0050), (-0.0002, 0.0016, 0.0))                  # its ends tucked into the corners
    c.recalc(); c.lid(EYE, 1.0, True, sym=UPPER_LID); c.lid(EYE, 1.0, False, sym=(1.0, 0.1))          # tired but awake: the upper lid covers a good fifth of the iris and stays clear of the pupil, the same on both sides (the tilt of the face below would leave his right one lower)
    # --- folds of age and bad sleep
    inf((0.0410, -0.1260, 1.5290), (0.0170, 0.022, 0.0200), 0.0016)                                 # cheek weight above the fold
    cr([(0.0208, -0.1420, 1.5440), (0.0275, -0.1360, 1.5330), (0.0335, -0.1300, 1.5190), (0.0365, -0.1265, 1.5060)], 0.0050, 0.00125, lip=0.45, taper=(0.15, 0.75), side=1, even=45)   # nasolabial
    cr([(0.0225, -0.1410, 1.5415), (0.0290, -0.1350, 1.5300), (0.0340, -0.1300, 1.5190)], 0.0014, 0.00022, lip=0.2, taper=(0.3, 0.6), side=1)
    inf((0.0325, -0.1350, 1.5650), (0.0150, 0.012, 0.0042), 0.00190, power=0.8)                     # bag
    cr([(0.0195, -0.1310, 1.5668), (0.0260, -0.1345, 1.5602), (0.0345, -0.1345, 1.5572), (0.0440, -0.1280, 1.5590)], 0.0019, 0.00125, lip=0.25, taper=(0.10, 0.5))            # tear trough
    cr([(0.0215, -0.1330, 1.5690), (0.0300, -0.1365, 1.5643), (0.0390, -0.1335, 1.5638), (0.0470, -0.1260, 1.5672)], 0.0007, 0.00040, lip=0.4, taper=(0.25, 0.4))
    cr([(0.0240, -0.1330, 1.5660), (0.0320, -0.1360, 1.5617), (0.0400, -0.1325, 1.5615)], 0.0006, 0.00025, lip=0.4, taper=(0.3, 0.5))
    nose_root(c)
    cr([(0.0050, -0.1430, 1.5820), (0.0062, -0.1450, 1.5890), (0.0080, -0.1430, 1.5985)], 0.0020, 0.00058, lip=0.35, sym=False, taper=(0.5, 0.6))         # frown lines, uneven
    cr([(-0.0048, -0.1430, 1.5835), (-0.0058, -0.1450, 1.5895), (-0.0066, -0.1430, 1.5955)], 0.0018, 0.00034, lip=0.35, sym=False, taper=(0.5, 0.6))
    for k, (z, w0, w1, dpt) in enumerate(((1.6070, -0.030, 0.038, 0.00030), (1.6150, -0.044, 0.041, 0.00055), (1.6245, -0.040, 0.046, 0.00050), (1.6340, -0.026, 0.034, 0.00030))):       # forehead
        xs = np.linspace(w0, w1, 9); zz = z - 0.0040 * (xs / 0.045) ** 2 + 0.0011 * np.sin(xs * 95 + 1.7 * k) + 0.0006 * np.sin(xs * 210 + 2.6 * k)
        cr(np.c_[xs, np.full(9, -0.138), zz], 0.0013, dpt, lip=0.5, sym=False, taper=(0.4, 0.4))
    for q, wd, dpt in crow_feet(): cr(q, wd, dpt, lip=.5, sym=False, taper=(.35, .75))
    cr([(0.0296, -0.1330, 1.4985), (0.0322, -0.1310, 1.4915), (0.0330, -0.1290, 1.4830)], 0.0028, 0.00050, lip=0.3, taper=(0.2, 0.75), side=1)             # mouth corner
    for s in (1, -1):                                                                               # melt the big folds into the cheek
        d, _ = c.path_dist(c.snap(np.array([(0.0285, -0.1350, 1.5310), (0.0340, -0.1300, 1.5190), (0.0365, -0.1265, 1.5060), (0.0360, -0.1250, 1.4930)]) * (s, 1, 1))); c.smooth(np.exp(-(d / 0.0085) ** 2), 14, 0.6)
    cr([(-0.0140, -0.1420, 1.4870), (0.0, -0.1450, 1.4885), (0.0140, -0.1420, 1.4870)], 0.0030, 0.00090, lip=0.2, sym=False, taper=(0.3, 0.3))             # under the lip
    # --- ears: the hat presses their tops against the skull
    x, y, z = c.co.T; hem = 1.5748 - .58 * (y + .0263); up = ss((1.60 - z) / .006) * ss((z - 1.500) / .012); w = 1 - (1 - (.20 + .22 * ss((z - 1.526) / .042)) * up) * (1 - .80 * ss((z - hem + .0360) / .0350) * up); d = np.abs(x) - .0755; c.co[:, 0] = x - np.sign(x) * w * .0012 * np.logaddexp(0, d / .0012)          # hem = lower edge of the hat; the ear lies closer the higher up, in one long bend from the lobe to the hat
    ear_groove(c)
    # --- neck: thin, corded
    inf((0.0, -0.088, 1.4340), (0.0110, 0.02, 0.0135), 0.0048, sym=False)                         # Adam's apple
    for a, b in (((0.052, -0.030, 1.490), (0.017, -0.068, 1.385)),):
        cr([a, (0.040, -0.055, 1.440), b], 0.0060, -0.0024, lip=0.45, taper=(0.2, 0.15))          # neck cords (negative crease = ridge)
    # --- nobody is symmetrical
    z, x = c.co[:, 2], c.co[:, 0]; face = ss((-0.07 - c.co[:, 1]) / 0.05)
    c.co[:, 2] += face * (0.030 * x * ss((1.53 - z) / 0.03) + 0.014 * x * ss((z - 1.565) / 0.02))
    c.co[:, 0] += face * 0.0009 * ss((1.52 - z) / 0.04)
    p = c.co * 24.0; c.recalc(); c.co += c.n * (0.00075 * noise3(p, 3) + 0.00035 * noise3(p * 2.3, 9))[:, None] * face[:, None] * (1 - np.exp(-(np.linalg.norm((c.co - EYE * np.where(x > 0, 1, -1)[:, None] ** np.array([1, 0, 0])) , axis=1) / 0.016) ** 2))[:, None]
    c.recalc(); return c

def eye_ball(rings=40, segs=48, R=0.0121):
    """eyeball with a corneal bulge, pole towards -y; also returns the angle from the pole for painting"""
    th = np.r_[0, np.radians(np.linspace(1.5, 45, rings * 2 // 3)), np.radians(np.linspace(48, 178, rings // 3))]; r = R + 0.00085 * np.clip(1 - (np.degrees(th) / 31) ** 2, 0, None) ** 0.9
    ph = np.linspace(0, 2 * np.pi, segs, endpoint=False); v = [(0, -r[0], 0)]; an = [0.0]; az = [0.0]
    for a, q in zip(th[1:], r[1:]): v += [(q * np.sin(a) * np.cos(p), -q * np.cos(a), q * np.sin(a) * np.sin(p)) for p in ph]; an += [a] * segs; az += list(ph)
    t = [(0, 1 + k, 1 + (k + 1) % segs) for k in range(segs)]
    for i in range(len(th) - 2):
        for k in range(segs): a, b = 1 + i * segs + k, 1 + i * segs + (k + 1) % segs; t += [(a, a + segs, b + segs), (a, b + segs, b)]
    return np.array(v), np.array(t, np.int32), np.array(an), np.array(az)

def eye_colour(an, az, seed=0):
    """grey-blue iris, dark limbal ring, bloodshot tired whites (linear rgb)"""
    d = np.degrees(an); n = noise3(np.c_[np.cos(az) * 9, np.sin(az) * 9, d * 0.12], 5 + seed); f = noise3(np.c_[np.cos(az) * 26, np.sin(az) * 26, d * 0.05], 8 + seed)
    white = np.array([.45, .37, .305]) * (1 - 0.35 * ss((d - 32) / 45))[:, None] * (1 + .10 * n)[:, None]; white = white + (np.array([.44, .235, .165]) - white) * (.62 * ss((d - 35) / 24))[:, None]          # pinker towards the corners
    a = az + .55 * noise3(np.c_[np.cos(az) * 3.1, np.sin(az) * 3.1, d * .085], 31 + seed) + .16 * noise3(np.c_[np.cos(az) * 9, np.sin(az) * 9, d * .22], 41 + seed); vein = lambda k, s, w: ss(1 - np.abs(noise3(np.c_[np.cos(a) * k, np.sin(a) * k, d * .020], s + seed)) / w); out = ss((d - 33) / 24) * (.30 + .70 * np.cos(az) ** 2)          # thin crooked veins, running from the corners towards the iris
    white = white + (np.array([.30, .055, .040]) - white) * (out * np.clip(.95 * vein(5.2, 3, .085) + .60 * vein(12, 23, .13), 0, .85))[:, None]
    iris = np.array([.080, .112, .122]) * (1 + 0.55 * f + 0.25 * n)[:, None]; iris = iris + np.array([.10, .065, .02]) * (.75 * ss((19 - d) / 7) * (0.7 + 0.5 * n))[:, None]; iris = iris * (1 - 0.80 * ss((d - 24) / 4.5))[:, None]
    c = np.where((d < 28.5)[:, None], iris, white); k = ss((d - 27.2) / 2.6)[:, None]; c = np.where((np.abs(d - 28.5) < 1.4)[:, None], iris * (1 - k) + white * k, c); return c * (1 - 0.985 * ss((11.9 - d) / 1.2))[:, None]

def eyes(look=(0.0, 0.0), R=0.0121):
    from posing import rot
    out = []
    for i, s in enumerate((1, -1)):
        v, t, an, az = eye_ball(R=R); M = rot((0, 0, 1), look[0]) @ rot((1, 0, 0), look[1]); out.append((v @ M.T + EYE * (s, 1, 1), t + i * len(v), eye_colour(an, az, i)))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]).astype(np.int32), np.concatenate([o[2] for o in out])

if __name__ == "__main__":
    co, t, u = head_part(3); c = sculpt(Clay(co, t)); np.savez(HERE + "/cache/head_hi.npz", co=c.co, tris=t, idx=u); print("head", len(co), "max move mm", (np.linalg.norm(c.co - co, axis=1).max() * 1e3).round(1))
    e, et, ec = eyes(); np.savez(HERE + "/cache/eyes_tmp.npz", co=e, tris=et, col=ec)
