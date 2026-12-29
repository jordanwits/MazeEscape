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

def sculpt(c, lines):
    c.recalc(); c.co += c.n * knuckles(c.co, weights_for(c.co), wmin=0.00095)[:, None]
    for name, wd, dp, lip in lines["order"]: c.crease(lines[name], wd, dp, lip=lip, sym=False, taper=(0.15, 0.3))
    p = c.co * 60; c.recalc(); arm = 1 - np.clip((c.co[:, 2] - 0.93) / 0.03, 0, 1); c.co += c.n * (arm * (0.00022 * noise3(p, 5) + 0.00010 * noise3(p * 2.7, 6)))[:, None]; c.recalc(); return c

def marks(co, t):
    """veins and palm lines, placed by pointing at the preview renders"""
    from pick import picker
    B = picker(S + "hand0.json", "hand0_b", co, t); P = picker(S + "hand0.json", "hand0_p", co, t); m = {}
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
