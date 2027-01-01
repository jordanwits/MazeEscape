"""Sculpts the trucker's head, neck and the top of his chest on the base body's finest level. Unit scale, rest pose, face looks along -y, his left is +x.
Everything here is a named anatomical change, so a note like 'nose is too broad' maps to one line. Skull, ears and the back of the head stay where the base body has them (keep()): cap, temples of the sunglasses and hair are built on them.
    python face.py [out folder]       writes cache/head_hi.npz (co, tris, idx into base_L3) and cache/head_ball.npz (the two eyeballs)"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import Clay, ss, noise3
from body import tris_of
import joints

EYE = np.array(joints.EYE); R_EYE = .0121
UPPER_LID, LOWER_LID = (-3.4, -2.6), (.8, .6)          # degrees the lids are swung (his left, his right; minus is down): calm, heavy lids, the pupil well clear
LIPS = .30                                              # how much flatter than the base body's his lips are
ZLOW, VLOW = 1.302, 1.262                               # the chest is taken down to here, 1.44 m in world metres, and to 1.40 in the middle of the open collar

def head_part():
    """points, triangles, their numbers in base_L3 and where they lie on the lean male: head, neck and the top of the chest"""
    d = np.load(HERE + "/cache/base_L3.npz"); co = d["co"].astype(float); male = np.load(HERE + "/cache/male_L3.npz")["co"]; fixed = HERE + "/cache/head_part.npz"
    if os.path.exists(fixed): q = np.load(fixed); u = q["idx"]; return co[u], q["tris"], u, male[u].astype(float)          # the choice of points stays the same when the body changes: skin, beard and textures count on it
    t = tris_of(d); c = co[t]; low = np.where((np.abs(c[:, :, 0]).max(1) < .085) & (c[:, :, 1].max(1) < -.03), VLOW, ZLOW); t = t[(c[:, :, 2].min(1) > low) & (np.abs(c[:, :, 0]).max(1) < .172)]; u, inv = np.unique(t, return_inverse=True); return co[u], inv.reshape(-1, 3).astype(np.int32), u, male[u].astype(float)

def keep(p):
    """how much of the sculpt a point takes, 0..1: nothing on the skull under the cap, on the ears and behind them; below the ears the whole front half of the neck is free"""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; face = ss((-.054 - y) / .036) * ss((1.640 - z) / .020) * ss((.0790 - x + .30 * np.maximum(1.55 - z, 0)) / .010); low = ss((1.520 - z) / .036) * ss((.004 - y) / .046); return np.maximum(face, low) * ss((z - 1.300) / .040)

def crow_feet():
    """crow's feet of a man who has squinted into the sun for thirty years: shallow lines, no two alike and different on each side: path, half width, depth"""
    rng = np.random.default_rng(31); o = []
    for sd in (1, -1):
        for k, (dz, Lk, dpt) in enumerate(((.0066, .011, .00012), (.0036, .017, .00021), (.0008, .013, .00014), (-.0024, .019, .00024), (-.0058, .015, .00017), (-.0090, .012, .00010))):
            j = rng.uniform(-1, 1, 6); dz += .0008 * j[0]; Lk *= 1 + .22 * j[1]; a = .0008 * j[2]; q = np.array([(.0525 + .0012 * j[3], -.1185, 1.5730 + dz * .45 + a), (.0562, -.1130, 1.5730 + dz * .95 + a * .5), (.0525 + Lk * .5, -.1085, 1.5728 + dz * 1.35 + .0006 * j[4]), (.0525 + Lk * .85, -.1030, 1.5720 + dz * 1.8 + .0009 * j[5])]); o.append((q * (sd, 1, 1), .00085 + .0003 * (k % 3 == 0), dpt * (1 + .25 * j[4])))
    return o

def sculpt(c, lean):
    g, inf, cr = c.grab, c.inflate, c.crease; x0 = c.co.copy()
    # --- a real chin: heavy.py has let its bone sink into the fat with the rest; back to where the lean man has it, the fat stays behind and under it
    y, z = lean[:, 1], lean[:, 2]; w = ss((z - 1.436) / .016) * (.55 * ss((-.070 - y) / .025) + .45 * ss((-.100 - y) / .026)) * ss((.074 - np.abs(lean[:, 0])) / .030); c.co += (lean - c.co) * w[:, None]; c.smooth(np.exp(-((z - 1.450) / .012) ** 2) * ss((-.050 - y) / .02) * ss((.070 - np.abs(lean[:, 0])) / .02), 25, .5)
    # --- proportions: a wide, heavy lower face on the same skull
    f = ss((1.558 - c.co[:, 2]) / .045) * ss((c.co[:, 2] - 1.440) / .03) * ss((-.040 - c.co[:, 1]) / .05); c.co[:, 0] *= 1 + .040 * f
    g((0, -.146, 1.474), (.026, .03, .017), (0, -.0030, -.0006), sym=False)                        # chin forward under the fat
    g((.0170, -.140, 1.471), (.015, .02, .014), (.0030, -.0006, 0))                                # and broad
    # --- brow and eyes
    g((.022, -.142, 1.5915), (.027, .022, .0130), (0, -.0040, -.0012))                             # heavy brow ridge
    g((.046, -.128, 1.5925), (.019, .024, .0130), (.0004, -.0022, -.0014))
    g((0, -.143, 1.5900), (.014, .02, .012), (0, -.0030, -.0004), sym=False)
    inf((.0420, -.1310, 1.5850), (.0150, .015, .0060), .0011)                                      # skin resting on the outer half of the socket, clear of the lid's edge
    # --- nose: broad, fleshy, high bridge with a hump, a bulbous tip
    g((0, -.150, 1.5660), (.0120, .02, .0140), (.0004, -.0034, 0), sym=False)
    g((0, -.158, 1.5520), (.0140, .02, .0120), (.0004, -.0026, 0), sym=False)
    inf((.0095, -.147, 1.5570), (.0080, .014, .0150), .0017)                                       # broad sidewalls
    inf((0, -.1650, 1.5385), (.0190, .020, .0150), .0044, sym=False)                               # the tip a round knob
    g((0, -.166, 1.5370), (.0150, .018, .0120), (0, -.0010, -.0014), sym=False)
    inf((.0090, -.1590, 1.5390), (.0110, .015, .0110), .0020)
    g((.0170, -.147, 1.5385), (.0105, .015, .0110), (.0026, -.0008, 0)); inf((.0165, -.1480, 1.5420), (.0120, .016, .0110), .0009)          # wide, thick wings
    cr([(.0125, -.1570, 1.5475), (.0150, -.1530, 1.5490), (.0195, -.1460, 1.5475), (.0215, -.1420, 1.5420)], .0026, .00050, lip=.2, taper=(.35, .30))          # the groove round the wing
    # --- cheeks with weight, pulled down over thirty years at the wheel
    inf((.0540, -.112, 1.5570), (.026, .034, .0180), .0022)                                        # cheekbone, padded
    inf((.0440, -.124, 1.5380), (.024, .030, .0220), .0042)                                        # the apple
    inf((.0610, -.084, 1.5180), (.036, .048, .0360), .0082)                                        # full side of the cheek
    inf((.0500, -.104, 1.4860), (.030, .042, .0260), .0050); g((.0500, -.104, 1.4840), (.030, .044, .0240), (.0012, .0006, -.0050))          # jowl, hanging over the jaw
    inf((.0600, -.062, 1.4950), (.026, .036, .0280), .0040)                                        # no jaw corner to be seen
    # --- double chin, running into the thick neck
    inf((0, -.1000, 1.4400), (.046, .036, .0240), .0050, sym=False)
    inf((.0330, -.0900, 1.4500), (.026, .036, .0220), .0036)
    cr([(-.0420, -.0980, 1.4640), (-.0220, -.1200, 1.4540), (0, -.1260, 1.4510), (.0220, -.1200, 1.4540), (.0420, -.0980, 1.4640)], .0062, .0021, lip=.25, sym=False, taper=(.45, .45), even=40)          # the fold between the two
    cr([(-.0560, -.0560, 1.4380), (-.0300, -.0930, 1.4180), (0, -.1050, 1.4120), (.0300, -.0930, 1.4180), (.0560, -.0560, 1.4380)], .0075, .0014, lip=.25, sym=False, taper=(.45, .45), even=30)          # and where it meets the throat
    # --- mouth: closed, calm, thin lips
    m = np.exp(-((c.co[:, 0] / .034) ** 4)) * ss((-.118 - c.co[:, 1]) / .012); z0 = 1.5012; band = m * np.exp(-((c.co[:, 2] - z0) / .0095) ** 4); c.co[:, 2] += -(c.co[:, 2] - z0) * LIPS * band; c.co[:, 1] += .0012 * band
    g((.0285, -.134, 1.5010), (.0110, .016, .0080), (.0008, .0006, -.0010)); inf((0, -.150, 1.4945), (.0260, .018, .0075), -.0010, sym=False)
    g((.0268, -.137, 1.4985), (.0062, .010, .0050), (-.0002, .0016, 0))                            # its ends tucked into the corners
    c.recalc(); c.lid(EYE, 1.0, True, sym=UPPER_LID); c.lid(EYE, 1.0, False, sym=LOWER_LID)
    # --- folds of fifty-five years
    inf((.0400, -.1290, 1.5290), (.0170, .022, .0200), .0022)                                      # cheek weight above the fold
    cr([(.0225, -.1430, 1.5460), (.0285, -.1375, 1.5340), (.0345, -.1315, 1.5200), (.0385, -.1270, 1.5070), (.0395, -.1240, 1.4950)], .0056, .00290, lip=.55, taper=(.28, .38), side=1, even=45)          # nasolabial
    cr([(.0245, -.1420, 1.5420), (.0305, -.1360, 1.5300), (.0365, -.1300, 1.5150), (.0388, -.1265, 1.5040)], .0017, .00055, lip=.2, taper=(.3, .6), side=1)
    cr([(.0310, -.1330, 1.4985), (.0345, -.1300, 1.4900), (.0360, -.1270, 1.4800)], .0036, .00120, lip=.35, taper=(.20, .60), side=1)          # from the corner of the mouth down, in front of the jowl
    inf((.0325, -.1350, 1.5640), (.0160, .012, .0050), .0028, power=.8)                            # bags
    cr([(.0195, -.1310, 1.5665), (.0255, -.1350, 1.5590), (.0345, -.1350, 1.5555), (.0445, -.1280, 1.5575)], .0021, .00165, lip=.25, taper=(.10, .45))          # tear trough
    cr([(.0215, -.1330, 1.5688), (.0300, -.1370, 1.5640), (.0390, -.1340, 1.5634), (.0470, -.1260, 1.5668)], .0008, .00045, lip=.4, taper=(.25, .4))
    cr([(.0230, -.1330, 1.5664), (.0320, -.1370, 1.5614), (.0410, -.1330, 1.5610)], .0007, .00030, lip=.4, taper=(.3, .5))
    x, y, z = c.co.T; c.smooth(np.exp(-(x / .0115) ** 4 - ((z - 1.5845) / .0115) ** 4) * (y < -.12), 40, .6)          # root of the nose: one soft S, or it lies in shadow from socket to socket
    cr([(.0052, -.1430, 1.5825), (.0066, -.1450, 1.5895), (.0084, -.1430, 1.5985)], .0022, .00042, lip=.35, sym=False, taper=(.5, .6))          # frown lines, uneven
    cr([(-.0050, -.1430, 1.5835), (-.0060, -.1450, 1.5895), (-.0070, -.1430, 1.5965)], .0020, .00028, lip=.35, sym=False, taper=(.5, .6))
    for k, (zz, w0, w1, dpt) in enumerate(((1.6080, -.044, .050, .00040), (1.6180, -.056, .053, .00065), (1.6290, -.050, .056, .00050))):          # soft lines across the forehead
        xs = np.linspace(w0, w1, 9); cr(np.c_[xs, np.full(9, -.138), zz - .0040 * (xs / .045) ** 2 + .0012 * np.sin(xs * 95 + 1.7 * k) + .0006 * np.sin(xs * 210 + 2.6 * k)], .0022, dpt, lip=.4, sym=False, taper=(.3, .3))
    for q, wd, dpt in crow_feet(): cr(q, wd, dpt, lip=.5, sym=False, taper=(.35, .75))
    for s in (1, -1): d, _ = c.path_dist(c.snap(np.array([(.0300, -.1360, 1.5310), (.0355, -.1310, 1.5190), (.0385, -.1270, 1.5060), (.0380, -.1250, 1.4930)]) * (s, 1, 1))); c.smooth(np.exp(-(d / .0080) ** 2), 5, .6)          # the big folds melt into the cheek
    cr([(-.0140, -.1420, 1.4870), (0, -.1450, 1.4885), (.0140, -.1420, 1.4870)], .0032, .00090, lip=.2, sym=False, taper=(.3, .3))          # under the lip
    # --- nobody is symmetrical
    z, x = c.co[:, 2], c.co[:, 0]; face = ss((-.070 - c.co[:, 1]) / .05); c.co[:, 2] += face * (.020 * x * ss((1.530 - z) / .03) + .010 * x * ss((z - 1.565) / .02)); c.co[:, 0] -= face * .0007 * ss((1.520 - z) / .04)
    p = c.co * 24; c.recalc(); away = 1 - np.exp(-(np.linalg.norm(c.co - EYE * np.where(x > 0, 1, -1)[:, None] ** np.array([1, 0, 0]), axis=1) / .016) ** 2); c.co += c.n * ((.00060 * noise3(p, 3) + .00030 * noise3(p * 2.3, 9)) * face * away)[:, None]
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
    out = sys.argv[1] if len(sys.argv) > 1 else HERE + "/cache"; co, t, u, lean = head_part(); c = sculpt(Clay(co, t), lean); m = np.linalg.norm(c.co - co, axis=1) * 1e3; x, y, z = np.abs(co[:, 0]), co[:, 1], co[:, 2]; still = (z > 1.640) | (y > .004) | ((x > .0745) & (z > 1.522)) | ((z > 1.522) & (y > -.060)); np.savez(out + "/head_hi.npz", co=c.co, tris=t, idx=u)
    e, et, an, az, sd = eyes(); d = np.degrees(an); col = np.where((d < 12)[:, None], .01, np.where((d < 28.5)[:, None], (.045, .050, .055), (.5, .44, .38))); np.savez(out + "/head_ball.npz", co=e, tris=et, col=col, an=an, az=az, sd=sd); print("head", len(co), "points; moved at most %.1f mm, on skull, ears and back of the head %.2f" % (m.max(), m[still].max()))
