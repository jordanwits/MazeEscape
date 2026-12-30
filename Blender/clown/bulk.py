"""The big masses, in unit-scale rest space: a lanky, stooped man past sixty with a small slack paunch. Writes cache/d_bulk.npz and cache/W3.npy.
The suit is draped over this, so later passes may not move the surface below the collar at all; the head belongs to head.py, the hands to hands.py."""
import os, numpy as np
import body, kit
from sculpt import Clay, ss
HERE = os.path.dirname(os.path.abspath(__file__))

def sculpt(c):
    g, inf = c.grab, c.inflate; co = c.co; x, y, z = np.abs(co[:, 0]), co[:, 1], co[:, 2]
    # gym body goes: abs, chest edge, ribs, shoulder caps, thigh muscles melt
    belly = np.exp(-(x / .105) ** 4) * ss((z - .905) / .05) * ss((1.235 - z) / .06) * ss((-.02 - y) / .03); c.smooth(belly, 220, .8)
    chest = np.exp(-(((x - .07) / .10) ** 4)) * np.exp(-(((z - 1.23) / .075) ** 4)) * ss((-.03 - y) / .03); c.smooth(chest, 200, .7)
    ribs = np.exp(-(((x - .125) / .05) ** 4)) * np.exp(-(((z - 1.13) / .09) ** 4)); c.smooth(ribs, 90, .7)
    back = np.exp(-(x / .16) ** 4) * np.exp(-(((z - 1.18) / .20) ** 4)) * ss((y - .02) / .03); c.smooth(back, 120, .6)
    inf((.085, -.085, 1.235), (.085, .075, .065), -.0100)                    # sunken chest
    inf((.205, .005, 1.300), (.060, .070, .070), -.0065); inf((.245, .000, 1.205), (.055, .060, .095), -.0045)          # shoulder caps, upper arms
    inf((0, -.100, 1.030), (.120, .12, .105), .0200, sym=False); g((0, -.125, .965), (.12, .08, .045), (0, -.002, -.006), sym=False)          # paunch that hangs a little
    inf((0, .060, 1.340), (.110, .080, .085), .0120, sym=False); inf((.040, .040, 1.420), (.050, .055, .055), .0030)          # stoop between the shoulder blades
    inf((.080, .085, .890), (.090, .080, .085), -.0100)                      # flat seat
    inf((.115, -.020, .770), (.080, .095, .140), -.0050); inf((.150, .050, .350), (.050, .060, .100), -.0045)          # thin thighs and calves
    return c

if __name__ == "__main__":
    co, t = body.load(3); f = HERE + "/cache/W3.npy"
    if not os.path.exists(f): np.save(f, body.weights_for(co).astype(np.float32))
    W = np.load(f); c = sculpt(Clay(co, t)); d = c.co - co
    k = 1 - ss((co[:, 2] - 1.405) / .035) * (np.abs(co[:, 0]) < .13); ends = W[:, [i for i, n in enumerate(body.NAMES) if "Hand" in n or "Foot" in n or "Toe" in n]].sum(1); k = k * (1 - ss(ends * 1.6 - .3)); d *= k[:, None]
    np.savez(HERE + "/cache/d_bulk.npz", d=d.astype(np.float32)); x = co + d
    for n in ("bind", "stand"):
        q = getattr(body, n)().skin(x, W); print(n, "lo", q.min(0).round(3), "hi", q.max(0).round(3)); np.savez(HERE + "/cache/b_%s.npz" % n, co=q.astype(np.float32), tris=t)
    print("largest move mm", (np.linalg.norm(d, axis=1).max() * 1e3).round(1))
