"""The carnival mallet: turned wood, painted long ago, used hard. Same size and look as the old one (1.165 m, head 0.63 m long).
LOCAL SPACE: z along the handle (head up), x along the head, origin in the middle of the whole length, metres. Everything is turned on a lathe:
build("hi"|"lo") -> parts dict(name, bone, mat, co, tris, uv (t,3,2) metres, isl (t,), zone (n,) paint zone of ZONES); "hi" and "lo" share part names, islands and (u, v),
"lo" follows "hi" within 2 mm. place(R, t) puts it somewhere. python mallet.py writes cache/mallet_hi.npz, cache/mallet_lo.npz (local) and prints the triangle counts."""
import os, sys
import numpy as np
import design as D, kit
from sculpt import ss, noise3
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"
TOP = D.MALLET["length"] / 2; HEAD_Z = .4175; HI = .0020
ZONES = ("cream", "gold", "red", "blue", "pole", "face")          # face = the red striking ends, pole = cream and red barber stripes
GRIP_R, GRIP_L = .115, -.195                                      # where the two fists close round the handle (local z): his right above, his left below, as in the captured swing

# profiles: (way along the axis, radius, zone of the piece that starts here, corner?) - corner points get their own ring in the low mesh
HEAD = [(0, .1510, "cream"), (.060, .1505, "cream"), (.120, .1485, "cream"), (.1700, .1455, "cream"), (.1735, .1470, "gold"), (.1770, .1590, "gold"), (.1830, .1610, "gold"), (.1890, .1590, "gold"), (.1925, .1525, "gold"), (.1955, .1525, "gold"),
        (.1985, .1610, "gold"), (.2050, .1635, "gold"), (.2115, .1610, "gold"), (.2150, .1545, "red"), (.2190, .1545, "red"), (.2240, .1630, "red"), (.2330, .1665, "red"), (.2700, .1675, "red"), (.2880, .1640, "red"), (.3010, .1540, "red"), (.3090, .1370, "face")]
FACE = [(.3090, .1370), (.3125, .100), (.3140, .050), (.3145, .0)]
POLE = [(-.5825, .0, "red"), (-.5805, .0110, "red"), (-.5735, .0220, "red"), (-.5620, .0290, "red"), (-.5510, .0305, "red"), (-.5390, .0275, "red"), (-.5300, .0205, "gold"), (-.5270, .0265, "gold"), (-.5215, .0300, "gold"), (-.5160, .0265, "gold"), (-.5130, .0215, "blue"),
        (-.5020, .0265, "blue"), (-.4880, .0250, "blue"), (-.4720, .0215, "blue"), (-.4680, .0215, "gold"), (-.4650, .0255, "gold"), (-.4600, .0275, "gold"), (-.4550, .0250, "gold"), (-.4520, .0205, "pole"), (-.30, .0208, "pole"), (-.10, .0214, "pole"), (.08, .0210, "pole"), (.1720, .0200, "pole"),
        (.1750, .0245, "gold"), (.1800, .0270, "gold"), (.1850, .0245, "gold"), (.1880, .0225, "blue"), (.2050, .0250, "blue"), (.2330, .0330, "blue"), (.2480, .0385, "blue"), (.2510, .0400, "gold"), (.2560, .0445, "gold"), (.2610, .0450, "gold"), (.2800, .0420, "gold")]

def smooth_profile(P, step):
    """way and radius sampled every `step`, corners rounded by about a millimetre; returns way, radius, arc length, zone"""
    p = np.array([q[:2] for q in P], float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(int(l[-1] / step), 4); s = np.linspace(0, l[-1], n + 1); a, r = np.interp(s, l, p[:, 0]), np.interp(s, l, p[:, 1])
    from scipy.ndimage import gaussian_filter1d
    k = .0016 / (l[-1] / n); a[1:-1], r[1:-1] = gaussian_filter1d(a, k, mode="nearest")[1:-1], gaussian_filter1d(r, k, mode="nearest")[1:-1]; z = np.clip(np.searchsorted(l, s, side="right") - 1, 0, len(P) - 1); return a, r, s, np.array([ZONES.index(P[i][2]) if len(P[i]) > 2 else 5 for i in z])

def turn(a, r, s, zone, n, axis, name, isl, rmean, flip=False, disc=False):
    """surface of revolution. rings run along the profile, the seam sits at angle 0 (underside of the head, back of the handle)"""
    th = np.linspace(0, 2 * np.pi, n + 1); A, T = np.meshgrid(np.arange(len(a)), th, indexing="ij"); R = r[A]; c, d = R * np.cos(T), R * np.sin(T)
    co = np.stack([a[A], d, -c], -1) if axis == "x" else np.stack([d, c, a[A]], -1); m, k = len(a), n + 1; co = co.reshape(-1, 3); uv = np.stack([c, d], -1).reshape(-1, 2) if disc else np.stack([T * rmean, s[A]], -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij"); p = (i * k + j).ravel(); q = np.concatenate([np.stack([p, p + 1, p + k + 1], 1), np.stack([p, p + k + 1, p + k], 1)])
    e = np.cross(co[q[:, 1]] - co[q[:, 0]], co[q[:, 2]] - co[q[:, 0]]); q = q[np.linalg.norm(e, axis=1) > 1e-12]; tuv = uv[q]          # tips: drop the empty triangles
    ax = np.array([1., 0, 0]) if axis == "x" else np.array([0, 0, 1.]); f = q[len(q) // 2]; mid = co[f].mean(0); nn = np.cross(co[f[1]] - co[f[0]], co[f[2]] - co[f[0]]); out = mid - ax * (mid @ ax) if not disc else ax * np.sign(mid @ ax)
    if nn @ out < 0: q = q[:, ::-1]; tuv = tuv[:, ::-1]
    # weld the seam and the tips so that normals are smooth; uv stays per corner
    key = np.round(co * 2e6).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    return dict(name=name, bone="Mallet", mat="body", co=co[first], tris=inv[q].astype(np.int32), uv=tuv, isl=np.full(len(q), isl), zone=zone[A].ravel()[first])

def fb(p, f, seed, oct=3, gain=.55):
    r = 0; a = 1; s = 0
    for o in range(oct): r = r + a * noise3(p * f * 2 ** o + 11.7 * o + seed * .37, seed + o); s += a; a *= gain
    return r / s * 1.6

def splits(p, along, seed, n, zone_ok, size=(.05, .16), deep=.0045):
    """drying cracks that follow the grain: thin wedges, wandering a little, deepest in the middle"""
    rs = np.random.RandomState(seed); ax = np.argmax(along); o = [i for i in range(3) if i != ax]; h = np.zeros(len(p)); th = np.arctan2(p[:, o[1]], p[:, o[0]]); r = np.linalg.norm(p[:, o], axis=1); lo, hi = p[:, ax].min(), p[:, ax].max()
    for i in range(n):
        c = rs.uniform(lo, hi); a = rs.uniform(-np.pi, np.pi); L = rs.uniform(*size); w = rs.uniform(.0007, .0017); t = (p[:, ax] - c) / L; way = np.sin(t * 7 + i) * .0022 + np.sin(t * 19 + 2 * i) * .0008; d = np.abs(((th - a + np.pi) % (2 * np.pi) - np.pi) * r - way); k = np.clip(1 - np.abs(t), 0, 1) ** .6
        h = np.maximum(h, deep * rs.uniform(.5, 1) * k * np.clip(1 - d / (w * (.4 + k)), 0, 1))
    return h * zone_ok

def wear(q):
    """height in metres along the normal of the high mesh: grain, splits, dents, bruised rims"""
    p, z = q["co"], q["zone"]; n = q["name"]
    if n == "pole":
        g = fb(p * (1, 1, .06), 420, 3) * .00022 + fb(p * (1, 1, .25), 60, 5, 2) * .0004; bare = np.exp(-((p[:, 2] - GRIP_R) / .085) ** 2) + np.exp(-((p[:, 2] - GRIP_L) / .075) ** 2); g = g * (1 - .7 * np.clip(bare, 0, 1)) - .0007 * np.clip(bare, 0, 1) * (z == 4)          # thinner and polished where the hands sit
        d, _ = kit.drops(p, .030, .5, .003, .010, 2.0, .6, 9); return g - splits(p, (0, 0, 1), 21, 16, (z == 4) * 1., (.05, .22), .0028) - d * .0009
    yz = np.linalg.norm(p[:, 1:], axis=1)
    if n.startswith("face"):
        d, _ = kit.drops(p * (0, 1, 1) + (7 * np.sign(p[:, 0].mean()), 0, 0), .060, .62, .009, .028, 1.6, .75, 31); e, _ = kit.drops(p + 3.3, .022, .5, .002, .007, 2.0, .5, 33); mid = np.exp(-(yz / .085) ** 2); ro = np.hypot(p[:, 1] - .021, p[:, 2] + .014) * (1 + .10 * noise3(p * 9, 8)); ring = np.sin(ro * 700 + 5 * noise3(np.c_[ro * 40, ro * 0, ro * 0 + .3], 6)) * .00016 * ss(fb(p, 14, 17, 2) + .35)          # year rings: off centre, uneven, worn away in places
        a = np.arctan2(p[:, 2], p[:, 1]); chk = 0
        for i, (t, l) in enumerate(((.7, .10), (2.5, .075), (3.9, .12), (5.4, .06))): dd = np.abs(((a - t + np.pi) % (2 * np.pi) - np.pi) * yz - .003 * np.sin(yz * 90 + i)); chk = np.maximum(chk, np.clip(1 - dd / (.0008 + .012 * np.clip(yz - (.137 - l), 0, .1) * .25), 0, 1) * ss((yz - (.137 - l)) / .02))          # end grain opens up from the rim
        return -d * .0030 * (.35 + mid) - e * .0009 - .0030 * mid + ring - .0040 * chk
    x = np.abs(p[:, 0]); g = fb(p * (.05, 1, 1), 170, 13) * .00035 + fb(p * (.2, 1, 1), 30, 15, 2) * .0007; rim = np.exp(-((x - .300) / .016) ** 2) + .6 * np.exp(-((x - .226) / .008) ** 2) + .6 * np.exp(-(((x - .1935) / .014) ** 4)); d, _ = kit.drops(p, .045, .62, .005, .017, 1.9, .55, 41); e, _ = kit.drops(p + 5, .020, .55, .002, .007, 2.0, .5, 43)
    return g - d * (.0008 + .0045 * np.clip(rim, 0, 1)) - e * (.0004 + .0016 * np.clip(rim, 0, 1)) - splits(p, (1, 0, 0), 51, 30, 1. * (x < .172) + .9 * (x > .217), (.05, .17), .0052)

def build(level="hi", res=None):
    out = []; h = HEAD; full = [(-a, r, z) for a, r, z in h[::-1][:-1]]; full = [(full[i][0], full[i][1], (full[i + 1][2] if i + 1 < len(full) and False else full[i][2])) for i in range(len(full))] + h
    if level == "hi": st = res or HI; nh, np_ = int(2 * np.pi * .16 / st), int(2 * np.pi * .024 / (st * .8))
    else: nh, np_ = 26, 10
    def prof(P, keep):
        if level == "hi": return smooth_profile(P, st)
        p = np.array([q[:2] for q in P], float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; z = np.array([ZONES.index(q[2]) if len(q) > 2 else 5 for q in P]); return p[keep, 0], p[keep, 1], s[keep], z[keep]
    m = len(h); k = [0, 3, 5, 7, 8, 9, 10, 12, 13, 14, 16, 17, 19, 20]; keep = sorted({m - 1 - i for i in k} | {m - 1 + i for i in k}); a, r, s, z = prof(full, keep); out.append(turn(a, r, s, z, nh, "x", "barrel", "barrel", .155))
    for sg, nm in ((1, "faceL"), (-1, "faceR")): a, r, s, z = prof([(sg * q[0], q[1]) for q in FACE], [0, 1, 3]); out.append(turn(a, r, s, z, nh, "x", nm, nm, .1, disc=True))
    k = [0, 2, 4, 5, 6, 8, 10, 11, 13, 14, 16, 18, 19, 20, 21, 22, 23, 24, 26, 28, 29, 31, 33]; a, r, s, z = prof(POLE, k); out.append(turn(a, r, s, z, np_, "z", "pole", "pole", .024))
    for q in out:
        if level == "hi": q["co"] = q["co"] + kit.vertex_normals(q["co"], q["tris"]) * wear(q)[:, None]
        if not q["name"] == "pole": q["co"] = q["co"] + (0, 0, HEAD_Z)
    return out

def join(parts):
    n = np.cumsum([0] + [len(p["co"]) for p in parts]); return dict(co=np.concatenate([p["co"] for p in parts]), tris=np.concatenate([p["tris"] + n[i] for i, p in enumerate(parts)]).astype(np.int32), zone=np.concatenate([p["zone"] for p in parts]), part=np.concatenate([np.full(len(p["co"]), i) for i, p in enumerate(parts)]))

RGB = dict(cream=(.42, .34, .22), gold=(.36, .20, .035), red=(.30, .016, .012), blue=(.040, .065, .105), pole=(.42, .34, .22), face=(.27, .014, .011))
def star(u, v, R=.112, ri=.044):
    """five-pointed star, one point up: how far inside its edge a point is, metres, negative outside (measured along the ray, near enough for paint)"""
    r = np.hypot(u, v); al = np.pi / 5; k = np.abs((np.arctan2(u, v) + al) % (2 * al) - al); return R * ri * np.sin(al) / (ri * np.sin(al - k) + R * np.sin(k)) - r

def preview_colour(j):
    """rough colours for judging shapes; the real paint is paint_mallet.py's"""
    p, z = j["co"], j["zone"]; c = np.array([RGB[k] for k in ZONES])[z]; q = p - (0, 0, HEAD_Z); pole = z == 4; st = ((np.arctan2(p[:, 0], p[:, 1]) / (2 * np.pi) + p[:, 2] / .082) % 1) < .42; c[pole & st] = RGB["red"]
    a = np.arctan2(q[:, 1], q[:, 2]); cr = z == 0; edge = .172 - np.abs(q[:, 0]) - .030 * np.abs(np.cos(a * 5)); c[cr & (edge < .012)] = RGB["blue"]
    for sg in (1, -1): c[cr & (q[:, 1] * sg > 0) & (star(q[:, 0], q[:, 2]) > 0)] = RGB["red"]
    return c.astype(np.float32)

if __name__ == "__main__":
    for l in ("hi", "lo"):
        P = build(l); j = join(P); np.savez(C + "mallet_%s.npz" % l, **j, col=preview_colour(j)); print(l, {p["name"]: len(p["tris"]) for p in P}, "total", len(j["tris"]), "size", (j["co"].max(0) - j["co"].min(0)).round(3), "z", j["co"][:, 2].min().round(4), j["co"][:, 2].max().round(4))
    from scipy.spatial import cKDTree
    a, b = np.load(C + "mallet_hi.npz"), np.load(C + "mallet_lo.npz"); _, _, d = kit.BVH(a["co"], a["tris"]).closest(b["co"]); print("low points off the high mesh, mm: mean %.2f max %.2f" % (d.mean() * 1e3, d.max() * 1e3))
