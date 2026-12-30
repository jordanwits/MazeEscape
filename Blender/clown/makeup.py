"""The Clown's make-up and his jaw hinge.

    makeup(rest)   rest (n,3): points of the UNSCULPTED base head (unit-scale rest space, base_L3's own coordinates; anywhere on its surface, so per texel too)
                   -> {name: signed distance to the edge of that paint, in WORLD metres (rest x 1.404), positive inside}, names: diamond brow cheek lip nose white
    jaw(x, a)      where points of the lower jaw go when it opens by a more degrees (head space); JAW holds the hinge

The shapes are drawn on the finished face, unrolled round the head: u = way round it from the middle of the face, positive on his left, z = height (rest metres). A rest point is first
carried to its place on the sculpted head (cache/d_head.npz), so the painted mouth stays on the real lips whatever happens to the sculpt. Put on every evening for forty years by a tired hand:
the two sides differ, edges wander, corners are still sharp."""
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); K = 1.404
AXIS, RAD = -.055, .085                                             # the face is unrolled about the upright line y = AXIS, scaled to be true at this radius

# ---------------------------------------------------------------- jaw
JAW = dict(point=np.array([0, -.0530, 1.5560]), axis=np.array([1., 0, 0]), slide=.00025)          # joint just in front of the ear hole, head space; a positive turn about axis opens; it slides forward a little (metres per degree)
def jaw(x, a):
    a = np.broadcast_to(np.asarray(a, float), x.shape[:-1]); c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); q = x - JAW["point"]; k = JAW["slide"]
    return np.stack([q[..., 0], c * q[..., 1] - s * q[..., 2] - k * a, s * q[..., 1] + c * q[..., 2] - .35 * k * a], -1) + JAW["point"]

# ---------------------------------------------------------------- drawing tools
def unroll(p): return np.stack([np.arctan2(p[:, 0], -(p[:, 1] - AXIS)) * RAD, p[:, 2]], 1)
def bend(*pts, n=24):
    """outline from corner to corner; between two corners an optional pair of control points: (corner, [c1, c2], corner, ...). Closed"""
    P = list(pts) + [pts[0]]; out = []; i = 0
    while i < len(P) - 1:
        a = np.array(P[i], float)
        if isinstance(P[i + 1], list): c1, c2 = np.array(P[i + 1], float) if len(P[i + 1]) == 2 else np.array(P[i + 1] * 2, float); b = np.array(P[i + 2], float); i += 2
        else: b = np.array(P[i + 1], float); c1, c2 = a + (b - a) / 3, a + (b - a) * 2 / 3; i += 1
        t = np.linspace(0, 1, n, endpoint=False)[:, None]; out.append((1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * c1 + 3 * t * t * (1 - t) * c2 + t ** 3 * b)
    return np.concatenate(out)
CELL = .00010; LO = np.array([-.115, 1.480]); DIM = (2300, 1800)          # the drawing board: 0.1 mm squares
_maps = {}
def board(name):
    """signed distance image of all outlines of one paint, metres, + inside"""
    if name not in _maps:
        import cv2
        im = np.zeros((DIM[1], DIM[0]), np.uint8); S = 4
        for P in SHAPES[name]: cv2.fillPoly(im, [np.round((P - LO) / CELL * 2 ** S).astype(np.int32)], 1, shift=S)
        _maps[name] = ((cv2.distanceTransform(im, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - im, cv2.DIST_L2, 5)) * CELL).astype(np.float32)
    return _maps[name]
def distance(name, q):
    from scipy.ndimage import map_coordinates
    g = (q - LO) / CELL; o = np.clip(g, 1, np.array(DIM) - 2); return map_coordinates(board(name), (o[:, 1], o[:, 0]), order=1) - np.linalg.norm(g - o, axis=1) * CELL

# ---------------------------------------------------------------- the shapes (u, z), his left side first
flip = lambda P: np.asarray(P) * (-1, 1)
def diamond(cx, cz, top, low, out, inn, tx=.0015, bx=.0045):
    """tall spire above the eye, short point below it, hollow sides, sharp corners"""
    return bend((cx + tx, cz + top), [(cx + .30 * inn, cz + .45 * top), (cx + .55 * inn, cz + .14 * top)], (cx + inn, cz + .0005), [(cx + .50 * inn, cz - .16 * low), (cx + .24 * inn + bx * .4, cz - .50 * low)], (cx + bx, cz - low), [(cx + .24 * out + bx * .5, cz - .50 * low), (cx + .60 * out, cz - .20 * low)], (cx + out, cz + .0010), [(cx + .55 * out, cz + .14 * top), (cx + .28 * out, cz + .45 * top)])
def comma(x, z, w, h, lean):
    """small red arc over the spire"""
    P = bend((-.50 * w, -.42 * h), [(-.42 * w, .28 * h), (-.16 * w, .58 * h)], (.04 * w, .58 * h), [(.24 * w, .58 * h), (.44 * w, .22 * h)], (.50 * w, -.50 * h), [(.32 * w, -.02 * h), (.18 * w, .10 * h)], (.02 * w, .10 * h), [(-.16 * w, .10 * h), (-.32 * w, .02 * h)]); a = np.radians(lean); return P @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, z)
def drop(x, z, w, h, lean):
    """a tear: round below, drawn out to a point above"""
    P = bend((0, .58 * h), [(.10 * w, .22 * h), (.50 * w, .10 * h)], (.50 * w, -.16 * h), [(.50 * w, -.52 * h), (-.50 * w, -.52 * h)], (-.50 * w, -.16 * h), [(-.50 * w, .10 * h), (-.10 * w, .22 * h)]); a = np.radians(lean); return P @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, z)
def mouth():
    """round the real lips, thick at the corners, ends curled up onto the cheeks. From his left tip along the top to his right tip and back below"""
    return [bend((.0650, 1.5415), [(.0560, 1.5345), (.0480, 1.5290)], (.0400, 1.5262), [(.0290, 1.5222), (.0150, 1.5196)], (.0060, 1.5204), [(.0040, 1.5206), (.0025, 1.5186)], (.0005, 1.5184), [(-.0025, 1.5184), (-.0045, 1.5202)], (-.0070, 1.5200), [(-.0160, 1.5192), (-.0290, 1.5208)], (-.0395, 1.5232), [(-.0480, 1.5254), (-.0555, 1.5305)], (-.0625, 1.5365),
                 [(-.0615, 1.5270), (-.0560, 1.5130)], (-.0450, 1.5035), [(-.0330, 1.4930), (-.0170, 1.4838)], (-.0010, 1.4832), [(.0180, 1.4826), (.0350, 1.4925)], (.0470, 1.5045), [(.0585, 1.5160), (.0640, 1.5300)])]
EYE_U, EYE_Z = .0322, 1.5737
SHAPES = dict(
    diamond=[diamond(EYE_U + .0006, EYE_Z - .0005, .0535, .0385, .0225, -.0212), flip(diamond(EYE_U - .0004, EYE_Z + .0008, .0500, .0365, .0218, -.0218, tx=.0005, bx=.0060))],
    brow=[comma(.0345, 1.6335, .0205, .0125, -10), flip(comma(.0322, 1.6312, .0190, .0135, -4))],
    cheek=[drop(.0640, 1.5570, .0125, .0215, -16), drop(.0775, 1.5505, .0105, .0190, -26), flip(drop(.0628, 1.5545, .0130, .0200, -12)), flip(drop(.0768, 1.5495, .0100, .0205, -22))],
    lip=mouth())

_place = {}
def sculpted(rest):
    """rest point -> its place on the finished head, by the nearest spot of the base body's surface"""
    if not _place:
        import body, kit
        co, t = body.load(3); keep = co[t][:, :, 2].min(1) > 1.30; keep &= np.abs(co[t][:, :, 0]).max(1) < .20; t = t[keep]; u, inv = np.unique(t, return_inverse=True); _place.update(bvh=kit.BVH(co[u], inv.reshape(-1, 3).astype(np.int32)), t=inv.reshape(-1, 3), d=sum(np.load(HERE + "/cache/d_%s.npz" % f)["d"][u].astype(float) for f in ("bulk", "head")))
    i, b, _ = _place["bvh"].closest(rest); return rest + np.einsum("nk,nkj->nj", b, _place["d"][_place["t"][i]])

WAX = np.array([.0004, -.1540, 1.5378]), np.array([.0210, .0330, .0166])          # middle and half sizes of the red wax on his nose
def makeup(rest, place=None):
    """place: the same points on the sculpted head, when the caller knows them already (head.py)"""
    from kit import noise3 as noise
    rest = np.asarray(rest, float); p = sculpted(rest) if place is None else np.asarray(place, float); z0 = np.zeros(len(p)); q = unroll(p); front = p[:, 1] < -.030
    # a hand that shakes a little, a brush that frays
    q = q + np.stack([.0010 * noise(np.c_[q * 55, z0], 3) + .00035 * noise(np.c_[q * 190, z0], 5), .0010 * noise(np.c_[q * 55, z0 + 9], 4) + .00035 * noise(np.c_[q * 190, z0 + 9], 6)], 1); fray = .00030 * noise(p * 620, 7) + .00020 * noise(p * 1300, 8)
    out = {n: np.where(front, distance(n, q) + fray, -.05) for n in ("diamond", "brow", "cheek", "lip")}
    # the real lips are always painted, however they are stretched: measured from the closed slit of the base head
    lx = np.maximum(np.abs(rest[:, 0]) - .0256, 0); real = np.where((rest[:, 1] < -.112) & (np.abs(rest[:, 0]) < .033), .0062 + .0050 * np.clip((rest[:, 1] + .1265) / .003, 0, 1) - np.hypot(lx * 1.6, rest[:, 2] - 1.5015), -.05); out["lip"] = np.maximum(out["lip"], real)
    c, r = WAX; v = (p - c) / r; k = np.linalg.norm(v, axis=1); out["nose"] = np.where(p[:, 1] < -.128, (1 - k) * np.linalg.norm(p - c, axis=1) / np.maximum(k, .2) + .0011 * noise(p * 130, 9) + .0005 * noise(p * 420, 10), -.05)
    # white: face, ears, skull, down to a ragged line on the neck with a few runs of sweat below it
    a = np.degrees(np.arctan2(p[:, 0], -(p[:, 1] + .030))); line = np.interp(np.abs(a), [0, 40, 75, 110, 150, 180], [1.4300, 1.4330, 1.4460, 1.4620, 1.4730, 1.4760]) + .0060 * noise(np.c_[a * .035, z0, z0], 11) + .0022 * noise(np.c_[a * .16, z0, z0], 12); run = np.clip(noise(np.c_[a * .21, z0 + 4, z0], 13) - .28, 0, 1) * .035
    out["white"] = p[:, 2] - line + run + .0009 * noise(p * 260, 14); return {n: (v * K).astype(np.float32) for n, v in out.items()}
