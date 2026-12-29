"""The big masses, in unit-scale rest space: an old strongman gone heavy. Writes cache/d_bulk.npz.
Everything that is draped or fitted later sits on this, so detail passes may not move the surface more than 3 mm (rest)."""
import os, numpy as np
import body, kit
from sculpt import Clay, ss
HERE = os.path.dirname(os.path.abspath(__file__))

def sculpt(c):
    g, inf = c.grab, c.inflate; co = c.co
    x, y, z = np.abs(co[:, 0]), co[:, 1], co[:, 2]
    # the base's gym abs and sharp chest edge go soft first
    belly = np.exp(-(x / .105) ** 4) * ss((z - .905) / .05) * ss((1.235 - z) / .06) * ss((-.02 - y) / .03); c.smooth(belly, 220, .8)
    peck = np.exp(-(((x - .075) / .085) ** 4)) * np.exp(-(((z - 1.215) / .045) ** 4)) * ss((-.04 - y) / .03); c.smooth(peck, 90, .7)
    ribs = np.exp(-(((x - .125) / .05) ** 4)) * np.exp(-(((z - 1.13) / .09) ** 4)); c.smooth(ribs, 90, .7)
    # gut: hangs, heaviest just below the navel
    inf((0, -.105, 1.035), (.150, .13, .125), .0300, sym=False); inf((0, -.110, .985), (.125, .11, .070), .0150, sym=False)
    inf((0, -.095, 1.130), (.130, .12, .085), .0100, sym=False)
    inf((.135, -.010, 1.000), (.075, .110, .085), .0140)                      # flanks over the belt
    inf((.115, .060, .985), (.085, .080, .075), .0080)
    g((0, -.135, .955), (.13, .08, .045), (0, -.002, -.008), sym=False)       # its fold over the belt
    # chest: thick, sagging, ribcage like a barrel
    inf((.085, -.085, 1.225), (.085, .085, .070), .0120); g((.080, -.105, 1.190), (.070, .060, .040), (.002, -.004, -.010))
    inf((.150, .000, 1.200), (.070, .110, .110), .0110)                       # lats
    inf((.090, .085, 1.235), (.110, .080, .120), .0100)                       # shoulder blades
    # hump and traps: head sits in front of them, not on top
    inf((0, .055, 1.350), (.115, .080, .085), .0190, sym=False); inf((.075, .030, 1.385), (.080, .070, .055), .0135)
    inf((.040, .040, 1.430), (.055, .055, .055), .0070)
    # shoulders and arms
    inf((.190, .010, 1.315), (.062, .075, .080), .0085); inf((.245, .000, 1.205), (.055, .062, .095), .0050)
    inf((.300, -.005, 1.040), (.050, .055, .080), .0065); inf((.325, -.030, .980), (.045, .050, .070), .0040)    # popeye forearms
    # hips and legs: thick, a bit knock-kneed, bony knees kept
    inf((.120, -.020, .800), (.095, .110, .140), .0080); inf((.080, .070, .880), (.100, .080, .090), .0050)
    inf((.150, .050, .350), (.055, .065, .100), .0060)                        # calves
    # nothing above the throat moves (the face belongs to head.py); hands and feet belong to detail.py
    return c

if __name__ == "__main__":
    co, t = body.load(3); W = np.load(HERE + "/cache/W3.npy"); c = sculpt(Clay(co, t)); d = c.co - co
    k = 1 - ss((co[:, 2] - 1.435) / .035) * (np.abs(co[:, 0]) < .13); hands = W[:, [i for i, n in enumerate(body.NAMES) if "Hand" in n or "Foot" in n or "Toe" in n]].sum(1); k = k * (1 - ss(hands * 1.6 - .3)); d *= k[:, None]
    np.savez(HERE + "/cache/d_bulk.npz", d=d.astype(np.float32)); x = co + d
    for n in ("bind", "stand"): q = getattr(body, n)().skin(x, W); print(n, "lo", q.min(0).round(3), "hi", q.max(0).round(3))
    print("largest move mm", (np.linalg.norm(d, axis=1).max() * 1e3).round(1))
