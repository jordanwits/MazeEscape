"""What is printed on the suit, as a function of the flat cloth: colour(piece_name, uv) -> (linear colour (n,3), kind (n,), signed distance to the nearest border (n,), metres).

Pieces ending in _r (his right half) are striped red and yellow along the grain, pieces ending in _l (his left half) blue with yellow dots. The centre seams are the colour change.
kind: 0 red, 1 yellow of a stripe, 2 blue, 3 yellow dot, 4 blue-grey patch, 5 yellow patch, 6 elastic (dark), 7 string of the stitches.   distance: positive inside the yellow, negative outside, 0 on the border."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
from sculpt import noise3, fbm

STRIPE, DOT, PITCH = .077, .045, .165          # one stripe; radius of a dot; distance of the dots
RED, YELLOW, BLUE, GREY, STRAW, BAND = (np.array(c) for c in ((.20, .024, .014), (.40, .225, .030), (.030, .064, .110), (.075, .105, .125), (.45, .30, .095), (.040, .026, .018)))
STRING = np.array((.30, .235, .15)); KINDS = ("red", "yellow stripe", "blue", "yellow dot", "patch grey", "patch yellow", "elastic", "string")
MIRRORED = ("front_r", "leg_f_r", "back_l", "leg_b_l", "neck_r")          # drawn with u running to the left of the centre seam
PRINT = {}                                     # piece -> (kind of print, origin on the flat cloth, seed)
for s_, k_ in (("l", "dots"), ("r", "stripes")):
    a_, b_ = ((PITCH * .25, 0.), (PITCH * .75, .07)) if s_ == "l" else ((0., 0.), (STRIPE, 0.))          # front and back do not start alike, so at the sides red meets yellow
    for n_, o_, d_ in (("front", a_, 1), ("back", b_, 2), ("leg_f", a_, 1), ("leg_b", b_, 2), ("sleeve", (STRIPE / 2, .02), 3), ("frill", (0., .03), 4), ("neck", (0., 0.), 5), ("tuft", (.01, .0), 6)): PRINT[n_ + "_" + s_] = (k_, o_, d_)
    for n_ in ("cuff", "band"): PRINT[n_ + "_" + s_] = ("elastic", (0., 0.), 7)
PRINT["thread"] = ("string", (0., 0.), 10)
PRINT["patch_grey"] = ("grey", (0., 0.), 8); PRINT["patch_yellow"] = ("straw", (0., 0.), 9)

def bend(q, a, seed):
    """the printer's hand: every border wanders by a millimetre or two"""
    p = np.c_[q * 28, np.full(len(q), seed * 3.7)]; return q + np.c_[fbm(p, 2, seed), fbm(p, 2, seed + 5)] * a

def stripes(q, w, seed=0):
    """signed distance: + inside the yellow stripes. The stripe that begins at the centre seam is red"""
    x = bend(q, .0016, seed)[:, 0]; k = np.floor(x / w); d = np.minimum(x - k * w, (k + 1) * w - x); return np.where((k.astype(np.int64) & 1) == 1, d, -d)

_G = np.random.default_rng(5).normal(size=(65536, 4))
def dots(q, pitch, r, seed=0):
    """staggered rows; every dot a little off its place, with its own size and roundness"""
    h = pitch * .866; best = np.full(len(q), -9.); b = bend(q, .0022, seed); j0 = np.floor(q[:, 1] / h).astype(np.int64)
    for dj in (-1, 0, 1, 2):
        j = j0 + dj; i0 = np.round(q[:, 0] / pitch - .5 * (j & 1)).astype(np.int64)
        for di in (-1, 0, 1):
            i = i0 + di; g = _G[(i * 7919 + j * 104729 + seed * 31) & 0xFFFF]; e = b - np.c_[(i + .5 * (j & 1)) * pitch, j * h] - np.clip(g[:, :2], -2, 2) * .0025; a = g[:, 3] * 1.6
            e = np.c_[np.cos(a) * e[:, 0] + np.sin(a) * e[:, 1], (np.cos(a) * e[:, 1] - np.sin(a) * e[:, 0]) * (1 + .05 * np.clip(g[:, 2], -2, 2))]; best = np.maximum(best, r * (1 + .03 * np.clip(g[:, 2], -2, 2)) - np.linalg.norm(e, axis=1))
    return best

def colour(name, uv):
    name = "thread" if name[:6] == "thread" else "leg_f_l" if name[:5] == "rag_l" else "leg_b_l" if name[:5] == "rag_b" else name          # every stitch and every rag is a piece of its own; rags keep the flat coordinates of the leg they are torn from
    kind, o, seed = PRINT[name]; q = np.array(uv, float); n = len(q)
    if name in MIRRORED: q[:, 0] = -q[:, 0]
    q = q - o
    if kind == "stripes": d = stripes(q, STRIPE, seed); k = np.where(d > 0, 1, 0); c = np.where((d > 0)[:, None], YELLOW, RED)
    elif kind == "dots": d = dots(q, PITCH, DOT, seed); k = np.where(d > 0, 3, 2); c = np.where((d > 0)[:, None], YELLOW, BLUE)
    else: d = np.full(n, 9.); j = dict(grey=4, straw=5, elastic=6, string=7)[kind]; k = np.full(n, j); c = np.tile({4: GREY, 5: STRAW, 6: BAND, 7: STRING}[j], (n, 1))
    return c.astype(float), k, d

def paint(names, pid, uv, wid=None, nw=None):
    """preview colour for every texture point, or (with wid, nw) for every point of the sewn cloth"""
    c = np.zeros((len(uv), 3))
    for i, n in enumerate(names):
        m = pid == i
        if m.any(): c[m] = colour(str(n), uv[m])[0]
    if wid is None: return c
    out = np.zeros((nw, 3)); out[wid] = c; return out
