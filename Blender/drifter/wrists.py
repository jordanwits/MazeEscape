"""Moves the ends of both sleeves up to the wrist and fits them to it: the knitted band close to the skin, the jacket's cuff a round tube over it.

    python wrists.py [undo]          after hands.py and posed.py, before surf.py, hipoly_skin.py and game.py

Changes cache/hoodie2.npz and cache/jacket.npz, nothing above the elbow. Pattern, seams and points stay as they are. The old places of
the moved points are kept inside the file, so a second run takes the first one back before it starts and gives the same result again."""
from tailor import *
import shutil, posed
from hands import frame as palm_frame
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

UP = .0365          # so far up the arm go both ends. The knit used to end 46 mm past the wrist joint, over the root of the thumb, which begins 20 mm past it
KEEP, FREE = -.050, -.238          # metres along the forearm from the wrist joint: below the first everything moves by all of UP, above the second nothing
EDGE, HIGH, WEAR = .0085, .0660, .0010          # the knit's edge past the wrist joint, the height of the band on the arm, how uneven an edge is
OFF = PchipInterpolator([0, .003, .010, .022, .045, .075], [.0043, .0050, .0056, .0054, .0052, .0058])          # knit's outer face above the skin: 1 mm of air under the edge of a band 3.6 mm thick
HEM, LOOSE, STIFF = -.0130, .0020, .55          # the jacket's edge past the wrist joint; so far it hangs off centre; 0 = shaped like the wrist, 1 = a pipe
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

class Wrist:
    """the forearm's axis in the pose the clothes were draped in, and the outline of the sculpted skin round it"""
    def __init__(self, s, P):
        S = "Left" if s > 0 else "Right"; H = {n[10:]: v for n, v in P.heads.items()}; self.a, self.b = H[S + "ForeArm"], H[S + "Hand"]; self.ax = unit(self.b - self.a); k = palm_frame(); k = (k if k[0] > 0 else -k) * (s, 1, 1); k = P.A[IX[S + "Hand"]] @ k; self.bk = unit(k - (k @ self.ax) * self.ax); self.sd = np.cross(self.ax, self.bk) * s          # back of the hand, side of the thumb
        x, t, _, _ = posed.hand(s, P); B = kit.BVH(x, t); q = self.local(x); self.g = np.arange(-.084, .0165, .002); self.ph = np.linspace(-np.pi, np.pi, 180, endpoint=False); c = []
        for z in self.g: m = np.abs(q[:, 2] - z) < .0022; c.append([(q[m, k].min() + q[m, k].max()) / 2 for k in (0, 1)])
        c = np.array(c); self.cp = [np.polyfit(self.g, c[:, k], 2) for k in (0, 1)]; R = []
        for z in self.g: o = self.world(np.r_[self.c(z), z][None]); d = np.cos(self.ph)[:, None] * self.sd + np.sin(self.ph)[:, None] * self.bk; r = B.rays(np.repeat(o, len(d), 0), d, 0, .08)[2]; R.append(r)
        # a knitted band bridges hollows and rounds off cords and veins, but never cuts into the skin
        R = np.array(R); r = maximum_filter1d(R, 9, axis=1, mode="wrap"); r = gaussian_filter1d(r, 6, axis=1, mode="wrap"); r = gaussian_filter1d(r, 2, axis=0, mode="nearest"); self.R = np.maximum(r, gaussian_filter1d(R, 2, axis=1, mode="wrap")); self.R = gaussian_filter1d(self.R, 1.5, axis=1, mode="wrap")
    def local(self, x): r = x - self.b; return np.stack([r @ self.sd, r @ self.bk, r @ self.ax], -1)
    def world(self, q): return self.b + q[..., :1] * self.sd + q[..., 1:2] * self.bk + q[..., 2:] * self.ax
    def c(self, z): z = np.clip(z, self.g[0], self.g[-1]); return np.stack([np.polyval(p, z) for p in self.cp], -1)          # middle of the arm
    def r(self, i, z):
        """distance from the middle to the skin in the i-th direction, height z"""
        f = np.clip((np.clip(z, self.g[0], self.g[-1]) - self.g[0]) / .002, 0, len(self.g) - 1.001); j = f.astype(int); f = f - j; return self.R[j, i] * (1 - f) + self.R[j + 1, i] * f
def ring(W, z, off):
    """closed curves round the arm, one per row: points and how far round each one lies, 0 to 1. z, off: (rows, directions)"""
    i = np.arange(len(W.ph)); r = np.stack([W.r(i, q) for q in z]) + off; p = np.concatenate([W.c(z) + r[..., None] * np.stack([np.cos(W.ph), np.sin(W.ph)], -1), z[..., None]], 2); p = np.concatenate([p, p[:, :1]], 1); l = np.linalg.norm(np.diff(p, axis=1), axis=2); return p, np.c_[np.zeros(len(p)), np.cumsum(l, 1)]
def place(p, l, row, t):
    """points of the rings at row (fractional) and at the share t of the way round"""
    j = np.clip(row, 0, len(p) - 1.001).astype(int); f = np.clip(row, 0, len(p) - 1.001) - j; o = 0
    for k, w in ((j, 1 - f), (j + 1, f)):
        q = np.empty((len(t), 3))
        for n in np.unique(k): m = k == n; q[m] = np.stack([np.interp(np.mod(t[m], 1) * l[n, -1], l[n], p[n, :, c]) for c in range(3)], 1)
        o = o + w[:, None] * q
    return o
def turned(W, q, t, p, l, row):
    """direction and starting point of the way round that keep every thread where it was: compares old angles with those of the new rings"""
    a = np.arctan2(*(q[:, :2] - W.c(q[:, 2]))[:, ::-1].T); best = None
    for sg in (1, -1):
        s0 = 0.
        for _ in range(12): n = place(p, l, row, sg * t + s0); b = np.arctan2(*(n[:, :2] - W.c(n[:, 2]))[:, ::-1].T); e = np.angle(np.exp(1j * (a - b))); s0 += np.angle(np.exp(1j * e).mean()) / (2 * np.pi)
        if best is None or np.abs(e).mean() < best[0]: best = (np.abs(e).mean(), sg, s0)
    return best[1:]
def uneven(ph, seed, k=1.4): return noise3(np.c_[np.cos(ph) * k + seed, np.sin(ph) * k, ph * 0 + seed * .7], 90 + seed)

def undo(d):
    """takes an earlier run back; whatever somebody else moved since then stays"""
    co = d["co"].astype(float).copy()
    if "wrist_idx" in d: i = d["wrist_idx"]; co[i] = d["wrist_old"] + (co[i] - d["wrist_new"])
    return co
def tube(w, q, u, v, half, start, girth, off0, hang, seed, clean):
    """the last hand's breadth of a sleeve as a clean, loose tube of the pattern's own girth, going over into the draped shape above"""
    vs = np.linspace(0, .150, 31); h = np.array([q[np.abs(v - x) < .0045, 2].mean() for x in vs]); zs = start + (h - h[0])[:, None] + (WEAR * uneven(w.ph, seed))[None] * np.exp(-vs / .03)[:, None] * (off0 is None); R = np.stack([w.r(np.arange(len(w.ph)), z) for z in zs]); off = STIFF * (R.mean(1, keepdims=True) - R)          # doubled cloth stands rounder than the wrist in it
    for _ in range(8): p, l = ring(w, zs, off); off += ((np.interp(vs, *girth) - l[:, -1]) / (2 * np.pi))[:, None]
    if off0 is not None: off += (off0 - off) * (1 - ss(vs / .030))[:, None]          # begins as wide as the band it is sewn to
    else: off += .0011 * np.stack([uneven(w.ph, seed + 8, 1.1) * np.cos(x * 40) + uneven(w.ph, seed + 10, 1.8) * np.sin(x * 40 + .6) for x in vs])          # cloth, not a pipe
    p, l = ring(w, zs, off); g = -np.array([0, 0, 1.]); p[..., :2] += unit(np.array([g @ w.sd, g @ w.bk])) * hang * (ss(vs / .03) if off0 is not None else np.ones(31))[:, None, None]
    m = v < .150; t = u[m] / (2 * half[m]) + .5; sg, s0 = turned(w, q[m], t, p, l, v[m] / .005); n = place(p, l, v[m] / .005, sg * t + s0); q[m] += (n - q[m]) * (clean * (1 - ss((v[m] - .040) / .100)))[:, None]
def move(name, d, W):
    old = undo(d); co = old.copy(); uv, pid, wid = d["uv"], d["pid"], d["wid"]; names = [str(n) for n in d["names"]]; piece = lambda n: np.nonzero(pid == names.index(n))[0]; knit = name == "hoodie2"
    for s, k in ((1, "l"), (-1, "r")):
        w = W[s]; i = piece("sleeve_" + k); j = wid[i]; q = w.local(old[j]); z = q[:, 2]; u, v = uv[i, 0], uv[i, 1]; end = wid[d["edge|cuff_%s|bottom" % k if knit else "edge|sleeve_%s|hem" % k]]; e = w.local(old[end])[:, 2].mean(); seed = 3 + (s < 0)
        assert e > (.030 if knit else .010), "%s: the sleeve already ends %.0f mm past the wrist joint, and nothing in the file says who moved it" % (name, 1e3 * e)
        # everything below the elbow slides up, evenly pushed together over the middle of the forearm
        f = np.clip((z - FREE) / (KEEP - FREE), 0, 1); f = np.where(f < .15, f * f / .3, np.where(f > .85, .85 - (1 - f) ** 2 / .3, f - .075)) / .85; z1 = z - UP * f; q1 = np.c_[q[:, :2] + w.c(z1) - w.c(z), z1]
        r = np.arange(200) * .003 + .0015; hw = np.zeros(200); np.maximum.at(hw, np.clip((v / .003).astype(int), 0, 199), np.abs(u)); hw = np.maximum.accumulate(hw); half = np.interp(v, r, hw); girth = (r, hw * 2 * .985)
        if knit:          # the band is laid round the skin, and the sleeve begins at its upper edge
            c = piece("cuff_" + k); uc, vc = uv[c, 0], uv[c, 1]; vs = np.linspace(0, .075, 26); lean = EDGE + .0012 * np.cos(w.ph + .6) + WEAR * .7 * uneven(w.ph, seed + 2); zs = lean[None] - (vs / .075)[:, None] * (HIGH + lean - EDGE)[None]; p, l = ring(w, zs, OFF(vs)[:, None] + .0003 * np.stack([uneven(w.ph, seed + 4, 2.2) * np.sin(x * 160) for x in vs])); qc = w.local(old[wid[c]]); qc[:, 2] -= UP; t = uc / (2 * uc.max()) + .5; sg, s0 = turned(w, qc, t, p, l, vc / .003); n = place(p, l, vc / .003, sg * t + s0)
            tube(w, q1, u, v, half, EDGE - HIGH, girth, OFF(.075), LOOSE / 2, seed, 1.); co[j] = w.world(q1); co[wid[c]] = w.world(n); print("  knit cuff_%s: %.0f mm round at the edge, %.0f at the seam" % (k, 1e3 * l[0, -1], 1e3 * l[-1, -1]))
        else: tube(w, q1, u, v, half, HEM, girth, None, LOOSE, seed, .90); co[j] = w.world(q1)
        print("  %s sleeve_%s: ends %.0f mm past the wrist joint, was %.0f" % (name, k, 1e3 * w.local(co[end])[:, 2].mean(), 1e3 * e))
    return old, co
def stretch(d, co):
    """edge lengths against the flat pattern"""
    t, p, uv = d["tris"], d["ptri"], d["uv"]; n = [str(x) for x in d["names"]]; m = np.isin(d["pid"][p[:, 0]], [i for i, x in enumerate(n) if x[:3] in ("sle", "cuf")]); t, p = t[m], p[m]; return (np.linalg.norm(co[t[:, [1, 2, 0]]] - co[t], axis=2) / np.maximum(np.linalg.norm(uv[p[:, [1, 2, 0]]] - uv[p], axis=2), 1e-9)).ravel()

if __name__ == "__main__":
    P = pose(); W = {s: Wrist(s, P) for s in (1, -1)}
    for name in ("hoodie2", "jacket"):
        f = HERE + "/cache/%s.npz" % name; d = dict(np.load(f))
        if "undo" in sys.argv: d["co"] = undo(d).astype(d["co"].dtype); [d.pop(k, None) for k in ("wrist_idx", "wrist_old", "wrist_new")]; np.savez(f, **d); print(name, "back as it was"); continue
        b = f[:-4] + "_before.npz"
        if "wrist_idx" not in d and not os.path.exists(b): shutil.copy(f, b)
        old, co = move(name, d, W); i = np.nonzero(np.linalg.norm(co - old, axis=1) > 1e-7)[0]; a, c = stretch(d, old), stretch(d, co); print("  %s: %d of %d points moved, up to %.0f mm; threads %.2f to %.2f of their length (1st and 99th percentile), were %.2f to %.2f" % (name, len(i), len(co), 1e3 * np.linalg.norm(co - old, axis=1).max(), *np.percentile(c, (1, 99)), *np.percentile(a, (1, 99))))
        d["co"] = co.astype(d["co"].dtype); d.update(wrist_idx=i, wrist_old=old[i], wrist_new=d["co"][i].astype(float)); np.savez(f, **d)
