"""pictures of the saved hands: python hands_pics.py <tag> <side> [--col] [back rake palm nails all grip mallet]; --new sculpts afresh instead of reading d_hands.npz"""
import sys, os, json, numpy as np, hands_view as V, hands as HH
from hands import *
a = [x for x in sys.argv[1:] if not x.startswith("--")]; tag, side = a[0], int(a[1]); sets = a[2:] or ["all"]; side_ = "left" if side > 0 else "right"
if "--new" in sys.argv: H = HH.sculpt(side); m = {k: v for k, v in H.m.items()}; m["paint"] = HH.paint(H, H.R) if "--col" in sys.argv else None
else: H = Hand(side); z = np.load(C + "d_hands.npz"); H.q = H.q0 + (z["d"][H.i].astype(float) * (side, 1, 1)) @ F.T * K / MM; m = {k[2:]: z[k][H.i].astype(float) for k in z.files if k != "d"}
def colour():
    mix = lambda c, k, w: c * (1 - np.clip(w, 0, 1)[:, None]) + np.array(k) * np.clip(w, 0, 1)[:, None]
    c = np.tile((.30, .19, .13), (len(H.i), 1)); c = mix(c, (.30, .13, .09), m["knuckle"] * .7); c = mix(c, (.20, .15, .14), m["vein"] * .5); c = mix(c, (.54, .48, .39), ss(m["paint"] * K / MM / 1.6 + .5) * .92); c = mix(c, (.10, .065, .045), m["crease"] * .75); c = mix(c, (.33, .23, .09), m["nail"])
    j = [f for f, k in HH.DAMAGE[side].items() if "black" in k]
    for f in j: c = mix(c, (.035, .018, .02), m["nail"] * (np.linalg.norm(H.q0 - H.nail[f][0], axis=1) < 16) * .9)
    return c
c = colour() if "--col" in sys.argv else (.5, .43, .37); o = H.world(); mk = [(o, H.t, c, .5)]
def nf(f):
    c0, m_, u, v = H.nail[f]; k = np.argmin(np.linalg.norm(H.q0 - c0, axis=1)); p = o[k]; j = np.linalg.norm(H.q0 - c0, axis=1) < 6; n = unit(kit.vertex_normals(o, H.t)[j].mean(0)); u = unit(u - (u @ n) * n); return p, np.stack([np.cross(-n, u), -n, u])
def grip():
    J = json.load(open(C + "hands_grip.json")); G = {f: tuple(v.values()) for f, v in J[side_]["fist"]["degrees"].items()}; h = J[side_]["handle"]["t_pose"]; i = body.IX[side_.capitalize() + "Hand"]; R_ = body.t_pose().R[i]; mid = (R_.T @ np.array(h["from_wrist"]) * (side, 1, 1)) @ F.T / MM; return G, (mid, ((R_.T @ np.array(h["direction"])) * (side, 1, 1)) @ F.T)
if "back" in sets: V.sheet(tag + "_back", [(mk, "b", (.0, 0, .20), .15), (mk, "b", (.0, 0, .10), .15), (mk, "bt", (.01, .02, .19), .15), (mk, "bl", (-.02, 0, .12), .15)], res=(760, 760), cols=2)
if "rake" in sets: V.sheet(tag + "_rake", [(mk, "b", (.0, 0, .10), .30), (mk, "p", (.0, 0, .12), .30)], res=(900, 900), cols=2, lights="rake")
if "palm" in sets: V.sheet(tag + "_palm", [(mk, "p", (.0, 0, .20), .15), (mk, "p", (.0, 0, .09), .15), (mk, "pt", (.02, .02, .10), .18), (mk, "t", (.01, .03, .06), .20)], res=(760, 760), cols=2)
if "col" in sets: r = H.world(RELAX[side]); V.sheet(tag + "_col", [(mk, "b", (0, .02, .11), .32), (mk, "bt", (0, .02, .11), .32), (mk, "p", (0, .02, .11), .32), ([(r, H.t, c, .5)], "bl", (0, .02, .10), .32)], res=(620, 800), cols=4)
if "nails" in sets:
    it = []
    for f in FINGERS:
        p, M = nf(f); y = (o - p) @ M.T
        for v in ("b", (-50, 20), (180, 30)): it.append(([(y, H.t, c, .35)], v, (0, .004, -.004), .05))
    V.sheet(tag + "_nails", it, res=(400, 400), cols=6)
if "all" in sets:
    r = H.world(RELAX[side]); V.sheet(tag + "_all", [(mk, v, (0, .02, .11)) for v in ("b", "p", "bt", "bl")] + [([(r, H.t, c, .5)], v, (0, .02, .10)) for v in ("b", "t", "p", "bl")], h=.36, res=(620, 800), cols=4)
if "grip" in sets:
    G, mid = grip(); cy, ct = HH.cylinder(*mid); f = H.world(G); V.sheet(tag + "_grip", [([(f, H.t, c, .5), (cy, ct, (.35, .2, .08), .6)], v, (0, .03, .08)) for v in ("b", "p", "t", "l", "bt", "i", "pt", "j")], h=.27, res=(520, 560), cols=4)
