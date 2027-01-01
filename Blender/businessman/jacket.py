"""His suit jacket. It is built the way a tailor builds one: first the shape (a form like a tailor's dummy, made from his own body in the standing pose: clearance for shirt and tie, canvas over chest and shoulders, pads, waist),
then the seams are drawn on that form and every piece is flattened into a pattern, then the pattern becomes cloth that remembers the shape (canvas = it bends badly) and is worn in by simulation.
python jacket.py [cut] [sew] [wear] [turn] [fine] [join]   one step after the other; without a name: all (about five minutes, 2 threads). The state between two steps lies in cache/jacket_state_*.pkl.
  cut   form and pattern     sew   coarse cloth on the form     wear   arms bent, turned, back into the stance     turn   arms out into the A-pose; writes the coarse cache/jacket_a.npz
  fine  half the mesh size, creases pressed into the shape (CROOK, BODYF, wrinkle), settled in both poses     join   shell + lining + rolled edges, flaps, welt, handkerchief, wadding, buttons
Run it after shirt.py, tie.py and trousers.py: the skirt hangs over the trousers (Worn.over), and the last step lifts the jacket off the shirt's collar, the cuffs and the tie (lift_off). It takes the newest file there is of each.
Result: cache/jacket.npz, the format of tailor.Drape.save + stand (same vertices, his standing pose), cache/final/jacket_buttons.npz (co, stand, normals, col, color, rough).
Pieces, suiting: front_ side_ back_ sleeve_top_ sleeve_under_ + l/r, undercollar (outside of the collar stand and underside of the fall), collar (the face that shows), lapel_l/r (the lapel's face and the facing down the inside of the front), rim_* (rolled edges), flap_ jet_ welt (+ _under, _rim).
lining: lin_*. cotton: handkerchief, handkerchief_2. wadding: wadding. Inner pieces are drawn as seen from inside: u is mirrored against the piece outside. His left front: u = 0 in the middle, v = height in metres; the right one is its mirror image.
Keys for the painter, all in pattern coordinates: edge|piece|name = vertex numbers along a seam or edge (hem, front_edge, lapel, top, gorge, neck, sh, arm_*, cap_*, side, cb, vent, fore, hind ...; rim_*: a = outer, b = inner side), patch_<what>_l/r = outline (pocket, flap, welt) with on_<what>_l/r = its piece,
roll|piece|0 = the lapel's roll line, hole|piece|n = a buttonhole as a line, button_piece + button_uv = where the buttons sit. arm_e / cap_e on his left is the torn seam."""
import os, pickle, subprocess, sys
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
from functools import partial
import tailor
from tailor import *
from sculpt import Clay
import stance
import scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, spline_filter
from scipy.spatial import ConvexHull, cKDTree

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
m = lambda p: p[::-1] * (-1, 1)
TRY = os.environ.get("SUIT_SCRATCH", HERE + "/cache/steps") + "/jacket/"
# ---------------------------------------------------------------- measures, metres, standing pose
EASE = dict(front=.016, side=.013, back=.015)                     # clearance of the form below the chest
TIPX, TIPZ, NKX, NKZ = .233, 1.531, .086, 1.594                   # shoulder line: from the side of the neck to the sleeve head
BREAK, BUTTON, EDGE = 1.138, 1.130, .016                          # height where the lapel starts to turn, height of the upper button, how far the fronts pass the middle
HEMF, HEMB = .842, .862
ROLLX = lambda z: -EDGE + .2 * (z - BREAK)                        # the roll line seen from the front
G0Z, NOTCH, TIP_L, COL = 1.508, (.100, 1.473), (.131, 1.457), (.119, 1.502)          # gorge seam meets the roll line; notch; lapel point; collar point (seen from the front: x, z)
VENT, VENT_W = .200, .040
ARMHOLE = [(.233, .010, 1.531), (.215, -.050, 1.490), (.201, -.078, 1.440), (.187, -.082, 1.392), (.178, -.054, 1.352), (.177, .010, 1.334), (.184, .066, 1.349), (.197, .096, 1.395), (.210, .093, 1.446), (.224, .058, 1.500)]

# ---------------------------------------------------------------- the form
class Field:
    """a smooth function on a grid, zero on the form"""
    def __init__(self, f, org, h): self.c, self.org, self.h = spline_filter(f, 3), np.array(org), h
    def __call__(self, p): return map_coordinates(self.c, ((np.asarray(p, float) - self.org) / self.h).T, order=3, prefilter=False, mode="nearest")
    def grad(self, p, e=.002): return np.stack([self(p + np.eye(3)[k] * e) - self(p - np.eye(3)[k] * e) for k in range(3)], 1) / (2 * e)
    def snap(self, p, it=6):
        p = np.array(p, float)
        for _ in range(it): g = self.grad(p); p -= g * np.clip(self(p) / np.maximum((g * g).sum(1), 1e-6), -.01, .01)[:, None]
        return p
def nets(f, org, h):
    """surface of f = 0 as a triangle mesh (surface nets)"""
    s = f < 0; n = np.array(f.shape); c = np.zeros(n - 1, int)
    for a in (0, 1):
        for b in (0, 1):
            for d in (0, 1): c += s[a:n[0] - 1 + a, b:n[1] - 1 + b, d:n[2] - 1 + d]
    k = (c > 0) & (c < 8); ix = np.full(n - 1, -1); ix[k] = np.arange(k.sum()); I = np.argwhere(k); P = np.zeros((len(I), 3)); W = np.zeros(len(I)); O = np.array([[a, b, d] for a in (0, 1) for b in (0, 1) for d in (0, 1)])
    for a in O:
        for ax in range(3):
            if a[ax]: continue
            b = a.copy(); b[ax] = 1; fa, fb = f[tuple((I + a).T)], f[tuple((I + b).T)]; j = (fa < 0) != (fb < 0); t = fa[j] / (fa[j] - fb[j]); P[j] += I[j] + a + (b - a) * t[:, None]; W[j] += 1
    P = P / W[:, None] * h + org; T = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3; lo = [slice(None)] * 3; hi = lo.copy(); lo[ax], hi[ax] = slice(0, -1), slice(1, None); e = s[tuple(lo)] != s[tuple(hi)]; E = np.argwhere(e); E = E[(E[:, u] > 0) & (E[:, v] > 0) & (E[:, u] < n[u] - 1) & (E[:, v] < n[v] - 1)]; du, dv = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[v]
        q = np.stack([ix[tuple((E - du - dv).T)], ix[tuple((E - dv).T)], ix[tuple(E.T)], ix[tuple((E - du).T)]], 1); w = s[tuple(E.T)]; q[~w] = q[~w][:, ::-1]; T += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return P, np.concatenate(T).astype(np.int32)
def push_out(man, P, x):
    """how far the collider stands off his bare skin: room for the shirt, more for the tie; little under the arms and on the arms"""
    A = man.at(pose()); arm = man.W[:, [i for i, n in enumerate(NAMES) if "Arm" in n or "Hand" in n]].sum(1); hand = man.W[:, [i for i, n in enumerate(NAMES) if "Hand" in n]].sum(1); ax, y, z = np.abs(A[:, 0]), A[:, 1], A[:, 2]
    o = .0062 + .0030 * np.exp(-((z - 1.045) / .035) ** 2); o += .0055 * (1 - ss((ax - .035) / .035)) * ss((-.02 - y) / .03) * ss((z - 1.00) / .05) * (1 - ss((z - 1.50) / .05)); neck = np.hypot(ax, (y - .0) * .9); o += .0035 * (1 - ss((neck - .085) / .05)) * ss((z - 1.50) / .03) * (1 - ss((z - 1.60) / .015))
    o = np.where(arm > .5, .0035, o); pit = np.exp(-(((A - np.c_[np.sign(A[:, 0]) * .185, np.zeros(len(A)) + .01, np.full(len(A), 1.36)]) / (.045, .09, .055)) ** 2).sum(1)); o *= 1 - .92 * pit; o *= 1 - ss((hand - .3) / .4); return o * (z > .5)
class Man(Mannequin):
    """his body as the jacket feels it"""
    thick = None
    def bare(self, P): return Mannequin.at(self, P)
    def at(self, P):
        x = Mannequin.at(self, P)
        if self.thick is None: self.thick = 0.; self.thick = push_out(self, P, x)
        if np.isscalar(self.thick): return x
        return x + kit.vertex_normals(x, self.t) * self.thick[:, None]
def form(man, h=.005):
    """volume of the jacket on him: level rings below the arms, the hull of chest, back and padded shoulders above, the neck with room for the shirt collar"""
    x = man.bare(stance.pose()); W = man.W; arm = W[:, [i for i, n in enumerate(NAMES) if "Arm" in n or "Hand" in n]].sum(1); x = np.concatenate([x, x * (-1, 1, 1)]); arm = np.tile(arm, 2); head = np.tile(W[:, IX["Head"]], 2); th = np.radians(np.arange(0, 360, 5)); N = np.c_[np.sin(th), -np.cos(th)]; fr, sd, bk = np.clip(-N[:, 1], 0, 1) ** 2, N[:, 0] ** 2, np.clip(N[:, 1], 0, 1) ** 2
    Z = np.arange(.78, 1.375, h); H = np.zeros((len(Z), len(th))); tr = x[arm < .4]
    for i, z in enumerate(Z): q = tr[np.abs(tr[:, 2] - z) < .008][:, :2]; H[i] = (q @ N.T).max(0)
    H += EASE["front"] * fr + (EASE["side"] - .005 * ss((.93 - Z) / .08))[:, None] * sd + EASE["back"] * bk - (np.exp(-((Z - 1.315) / .050) ** 2) * .0075 + np.exp(-((Z - 1.205) / .055) ** 2) * .0030)[:, None] * np.clip(np.abs(N[:, 0]), 0, 1) ** 8; c = np.array([0, -.035]); off = N @ c; at = lambda z: H[np.argmin(np.abs(Z - z))] - off
    for i, z in enumerate(Z):          # below the stomach and the seat the cloth hangs instead of following him inwards
        if z < 1.09: H[i] = np.maximum(H[i], off + at(1.09) * (1 - .125 * (1.09 - z) / .24) * np.where(fr > .0, 1, 0))
        if z < .95: H[i] = np.maximum(H[i], off + at(.95) * (1 - .05 * (.95 - z) / .1))
    H = gaussian_filter1d(H, .018 / h, axis=0, mode="nearest"); gx, gy, gz = np.arange(-.30, .3001, h), np.arange(-.27, .2001, h), np.arange(.78, 1.6801, h); XY = np.stack(np.meshgrid(gx, gy, indexing="ij"), 2); R = np.full((len(gx), len(gy), len(gz)), .1)
    D = np.einsum("ijk,nk->ijn", XY, N)
    for i, z in enumerate(Z): R[:, :, i] = (D - H[i]).max(2)
    R[:, :, len(Z):] = R[:, :, len(Z) - 1:len(Z)]
    k = (x[:, 2] > 1.27) & (x[:, 2] < 1.60) & (np.abs(x[:, 0]) < .206) & ((arm < .5) | (x[:, 2] > 1.385)) & (head < .3) & (np.hypot(x[:, 0], x[:, 1] * .9) > .088 - .05 * (x[:, 2] < 1.5)); line_ = lambda a: NKZ + (TIPZ - NKZ) * (np.abs(a) - NKX) / (TIPX - NKX); q = x[k]; g = .0125; q = q[q[:, 2] < line_(q[:, 0]) - g - .001]; pad = np.array([(s * a, y, line_(a) - g) for s in (1, -1) for a, y in ((NKX, -.012), (NKX, .034), (TIPX - .012, -.020), (TIPX - .012, .036))]); hull = ConvexHull(np.concatenate([q, pad])); eq = np.unique(hull.equations.round(5), axis=0); eq = eq[eq[:, 2] > -.45]; n = eq[:, :3]; eq[:, 3] -= g + .003 * np.clip(-n[:, 1], 0, 1) + .002 * np.clip(n[:, 1], 0, 1)
    iz = gz > 1.22; G = np.stack(np.meshgrid(gx, gy, gz[iz], indexing="ij"), 3).reshape(-1, 3); U = np.full(len(G), -9.)
    for e in eq: np.maximum(U, G @ e[:3] + e[3], out=U)
    U = U.reshape(len(gx), len(gy), -1); nk = np.full_like(U, .1); zz = gz[iz]
    for i, z in enumerate(zz):
        if z > 1.50: s_ = (np.abs(x[:, 2] - np.clip(z, 1.552, 1.60)) < .006) & (np.hypot(x[:, 0], x[:, 1]) < .098) & (x[:, 1] > -.088); nk[:, :, i] = (D - ((x[s_][:, :2] @ N.T).max(0) + .0125)).max(2)
    nk = gaussian_filter1d(nk, 3, axis=2); f = R.copy(); um = lambda a, b, k: np.minimum(a, b) - k * .25 * np.maximum(1 - np.abs(a - b) / k, 0) ** 2; z0 = 1.24 + .075 * ss((np.abs(gx) - .135) / .035)[:, None] * ss((.085 - np.abs(gy - .005)) / .03); w = ss((zz - z0[:, :, None]) / .13); f[:, :, iz] = um(f[:, :, iz] * (1 - w) + U * w, nk, .016); f = gaussian_filter(np.clip(f, -.05, .08), .0075 / h); org = np.array([gx[0], gy[0], gz[0]]); F = Field(f, org, h); p, t = nets(f, org, h); p = F.snap(p, 3); k = (p[:, 2] > .80) & (p[:, 2] < 1.655); F.co, F.t = p, t[k[t].all(1)]; return F

# ---------------------------------------------------------------- flattening
def compact(co, t): u, i = np.unique(t, return_inverse=True); return co[u], i.reshape(-1, 3).astype(np.int32), u
def biggest(t):
    from scipy.sparse.csgraph import connected_components
    n = t.max() + 1; e = np.concatenate([t[:, :2], t[:, 1:]]); c = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1]; return t[c[t[:, 0]] == np.bincount(c[t[:, 0]]).argmax()]
def flatten(co, t, it=30):
    """a piece of surface -> flat, as true to size as it can be (least squares conformal map, then as rigid as possible)"""
    a, b, c = co[t[:, 0]], co[t[:, 1]], co[t[:, 2]]; e1 = unit(b - a); nn = np.cross(b - a, c - a); ar = np.linalg.norm(nn, axis=1); nn = nn / np.maximum(ar, 1e-15)[:, None]; e2 = np.cross(nn, e1); q = np.zeros((len(t), 3, 2)); q[:, 1, 0] = ((b - a) * e1).sum(1); q[:, 2, 0] = ((c - a) * e1).sum(1); q[:, 2, 1] = ((c - a) * e2).sum(1); n = len(co); s = 1 / np.sqrt(np.maximum(ar, 1e-12)); W = np.stack([q[:, 2] - q[:, 1], q[:, 0] - q[:, 2], q[:, 1] - q[:, 0]], 1) * s[:, None, None]; r = np.repeat(np.arange(len(t)), 3); j = t.ravel(); R_, I_ = W[:, :, 0].ravel(), W[:, :, 1].ravel(); M = sp.csr_matrix((np.r_[R_, -I_, I_, R_], (np.r_[r, r, r + len(t), r + len(t)], np.r_[j, j + n, j, j + n])), (2 * len(t), 2 * n))
    i0, i1 = co[:, 2].argmin(), co[:, 2].argmax(); pin = np.array([i0, i1, i0 + n, i1 + n]); val = np.array([0, 0, 0, np.linalg.norm(co[i1] - co[i0])]); free = np.setdiff1d(np.arange(2 * n), pin); A = M[:, free]; x = np.zeros(2 * n); x[pin] = val; x[free] = sl.spsolve((A.T @ A + 1e-12 * sp.eye(len(free))).tocsc(), -A.T @ (M[:, pin] @ val)); u = np.c_[x[:n], x[n:]]; u *= np.sqrt(ar.sum() / max(np.abs(np.linalg.det(np.stack([u[t[:, 1]] - u[t[:, 0]], u[t[:, 2]] - u[t[:, 0]]], 1))).sum(), 1e-12))
    cot = np.stack([((q[:, (k + 1) % 3] - q[:, k]) * (q[:, (k + 2) % 3] - q[:, k])).sum(1) / np.maximum(ar, 1e-12) for k in range(3)], 1); cot = np.clip(cot, .02, 20); L = sp.lil_matrix((n, n)).tocsr()
    for k in range(3): i, j, w = t[:, (k + 1) % 3], t[:, (k + 2) % 3], cot[:, k]; L = L + sp.csr_matrix((np.r_[-w, -w, w, w], (np.r_[i, j, i, j], np.r_[j, i, i, j])), (n, n))
    lu = sl.splu((L[1:, 1:]).tocsc())
    for _ in range(it):
        S = np.zeros((len(t), 2, 2))
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; S += cot[:, k][:, None, None] * np.einsum("ni,nj->nij", u[t[:, i]] - u[t[:, j]], q[:, i] - q[:, j])
        an = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1]); R = np.stack([np.stack([np.cos(an), -np.sin(an)], 1), np.stack([np.sin(an), np.cos(an)], 1)], 1); rhs = np.zeros((n, 2))
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; d = cot[:, k][:, None] * np.einsum("nij,nj->ni", R, q[:, i] - q[:, j]); np.add.at(rhs, t[:, i], d); np.add.at(rhs, t[:, j], -d)
        u = np.zeros((n, 2)); u[1:] = lu.solve(rhs[1:] )
    return u
class Chart:
    """a flattened piece of surface: to and fro between pattern and space"""
    def __init__(self, co, t, up=None, zero=None, uv=None):
        self.co, self.t = co, t; self.uv = flatten(co, t) if uv is None else uv
        if up is not None:          # up: two points in space whose direction is the grain; zero: this point gets (0, its height)
            a, b = self.to(np.array(up)); d = unit(b - a); self.uv = self.uv @ np.array([[d[1], d[0]], [-d[0], d[1]]]); self.uv -= self.to(np.array([zero]))[0] if zero is not None else 0; self.uv += (0, zero[2] if zero is not None else 0); self.__dict__.pop("b3", 0)
        self.n = kit.vertex_normals(co, t); self.b2 = None
    def to(self, p): b = kit.BVH(self.co, self.t); f, w, d = b.closest(p); self.miss = d; return np.einsum("nk,nkc->nc", w, self.uv[self.t[f]])
    def at(self, q, normal=False):
        self.b2 = self.b2 or kit.BVH(np.c_[self.uv, 0 * self.uv[:, 0]], self.t); f, w, d = self.b2.closest(np.c_[q, 0 * q[:, 0]]); self.miss = d; p = np.einsum("nk,nkc->nc", w, self.co[self.t[f]]); return (p, unit(np.einsum("nk,nkc->nc", w, self.n[self.t[f]]))) if normal else p
    def __getstate__(self): d = dict(self.__dict__); d["b2"] = None; return d
    def strain(self): a = self.co[self.t]; b = self.uv[self.t]; l = np.linalg.norm(b[:, 1] - b[:, 0], axis=1) / np.linalg.norm(a[:, 1] - a[:, 0], axis=1); return np.percentile(l, [1, 50, 99]).round(3)
def smooth_line(p, n=160): p = np.array(p, float); l = arclen(p); return CubicSpline(l, p)(np.linspace(0, l[-1], n))

# ---------------------------------------------------------------- seams on the form (left half, x > 0)
def front_ray(F, xz):
    """points seen from the front (x, z) -> on the form"""
    xz = np.asarray(xz, float); b = kit.BVH(F.co, F.t); f, _, s = b.rays(np.c_[xz[:, 0], np.full(len(xz), -.6), xz[:, 1]], np.tile([0, 1., 0], (len(xz), 1)), 0, 2); return np.c_[xz[:, 0], s - .6, xz[:, 1]]
def side_ray(F, yz): b = kit.BVH(F.co, F.t); f, _, s = b.rays(np.c_[np.full(len(yz), .6), yz], np.tile([-1., 0, 0], (len(yz), 1)), 0, 2); return np.c_[.6 - s, yz]
def hem_z(y): return HEMF + (HEMB - HEMF) * ss((y + .17) / .28)
def seams(F):
    C = {}; a = F.snap(smooth_line(ARMHOLE + ARMHOLE[:1], 400)); a = np.concatenate([a[:-1]] * 3)
    for _ in range(12): a = (np.roll(a, 1, 0) + 2 * a + np.roll(a, -1, 0)) / 4
    a = F.snap(a[399:799]); C["arm"] = a; n = len(a); near = lambda p: int(np.argmin(np.linalg.norm(a[:-1] - np.array(p), axis=1)))
    C["i_fs"], C["i_bs"] = near(ARMHOLE[4]), near((.189, .080, 1.366)); A, B = a[C["i_fs"]], a[C["i_bs"]]
    def down(top, pts): y, z = zip(*([(top[1], top[2])] + pts)); zz = np.linspace(hem_z(y[-1]), top[2], 120)[::-1]; o = np.argsort(z); q = side_ray(F, np.c_[CubicSpline(np.array(z)[o], np.array(y)[o])(zz), zz]); q[0] = top; return q
    C["fs"] = down(A, [(-.052, 1.26), (-.050, 1.13), (-.052, .98), (-.055, .84)]); C["bs"] = down(B, [(.066, 1.27), (.046, 1.14), (.052, 1.00), (.062, .84)])
    t = np.linspace(0, 1, 60); tip = a[0]; nk = F.snap(np.array([[NKX, .016, NKZ]]))[0]; s_ = tip + (nk - tip) * t[:, None]; s_[:, 1] += .010 * np.sin(np.pi * t); C["sh"] = F.snap(s_); C["sh"][0] = tip; C["nk"] = C["sh"][-1]
    cb = F.snap(np.array([[0, .075, 1.556]]))[0]; C["cb_n"] = cb; C["g0"] = front_ray(F, [(ROLLX(G0Z), G0Z)])[0]; C["nb"] = F.snap(smooth_line([cb * (1, 1, 1), (.045, .070, 1.566), C["nk"]])); C["nf"] = F.snap(smooth_line([C["nk"], (.083, -.032, 1.566), (.070, -.058, 1.536), C["g0"]]))
    C["fold"] = F.snap(smooth_line([C["g0"], (.064, -.064, 1.548), (.076, -.034, 1.580), (.0795, -.004, 1.594), (.066, .030, 1.598), (.036, .050, 1.597), (0, .055, 1.596)])); z = np.linspace(.79, 1.556, 200); k = kit.BVH(F.co, F.t).rays(np.c_[0 * z, 0 * z + .6, z], np.tile([0, -1., 0], (200, 1)), 0, 2)[2]; C["cb"] = np.c_[0 * z, .6 - k, z]; return C

# ---------------------------------------------------------------- sleeves: a tube round the hanging arm and a head that rolls over from the armhole
NP, IF, IB = 96, 33, 65                                           # steps round the sleeve; its two seams: in front and behind, both turned towards the body
def sleeve(man, P, side, A):
    """grid [level, step round] of his sleeve in the left half's coordinates, cuff first (it slides 5 mm down in wear, to 10 mm above the wrist), armhole last. Step 0 looks outwards, a quarter later forwards"""
    flip_ = np.array([side, 1, 1]); s_ = "Left" if side > 0 else "Right"; h = {k: P.heads["mixamorig:%s%s" % (s_, k)] * flip_ for k in ("Arm", "ForeArm", "Hand")}; x = man.bare(P) * flip_; w = man.W[:, [i for i, n in enumerate(NAMES) if n.startswith((s_ + "Arm", s_ + "ForeArm", s_ + "Hand"))]].sum(1); hd = man.W[:, [i for i, n in enumerate(NAMES) if n.startswith(s_ + "Hand")]].sum(1); q = x[(w > .55) & (hd < .85)]
    cu = h["Hand"] + unit(h["ForeArm"] - h["Hand"]) * .0190; c = resample(np.array([cu + (cu - h["ForeArm"]) * .5, cu, h["ForeArm"], h["Arm"], h["Arm"] + (h["Arm"] - h["ForeArm"]) * .3]), 160); c = gaussian_filter1d(c, 7, axis=0, mode="nearest"); i0 = np.argmin(np.linalg.norm(c - cu, axis=1)); c = c[i0:]; l = arclen(c); n = len(c); T = unit(np.gradient(c, axis=0)); O = unit(np.array([1., 0, 0]) - T[:, :1] * T); Fr = np.cross(T, O); Fr *= np.sign(-Fr[:, 1:2]); ps = np.arange(NP) * 2 * np.pi / NP; cs = np.c_[np.cos(ps), np.sin(ps)]
    d = np.einsum("nk,kj->nj", q, T.T) - (c * T).sum(1); H = np.zeros((n, NP)); M = np.zeros((n, 2)); zc = c[:, 2]
    for i in range(n):
        k = np.abs(d[:, i]) < .009; r = q[k] - c[i]; r = np.c_[r @ O[i], r @ Fr[i]]; r = r[np.hypot(*r.T) < .11] if k.any() else np.zeros((1, 2)); u = r @ cs.T; H[i] = u.max(0) if len(r) > 3 else H[i - 1]; M[i] = [(H[i][0] - H[i][NP // 2]) / 2, (H[i][NP // 4] - H[i][3 * NP // 4]) / 2]
    top = l[-1] - arclen(np.array([h["Arm"], h["Arm"] + (h["Arm"] - h["ForeArm"]) * .3]))[-1]; f = l / top; inn = np.clip(-cs[:, 0], 0, 1) ** 2; H = H + .0100 + .0010 * cs[:, 0] - np.clip(ss((zc - 1.20) / .07), 0, 1)[:, None] * .0045 * inn; a = np.interp(f, [0, .22, .47, .70, .85, 1], [.0375, .0430, .0500, .0555, .0590, .060]); b = np.interp(f, [0, .22, .47, .70, .85, 1], [.0475, .0530, .0600, .0690, .0760, .080])
    M = gaussian_filter1d(M, 6, axis=0, mode="nearest"); M = np.c_[M[:, 0] + .002 * ss(f / .3), M[:, 1] - .003 * np.exp(-((f - .47) / .2) ** 2)]; inn_ = np.interp(zc, [1.20, 1.28], [1., .45]); H = np.maximum(H, np.sqrt((a[:, None] * cs[:, 0]) ** 2 + (b[:, None] * cs[:, 1]) ** 2) * np.where(cs[:, 0] < 0, 1 - (1 - inn_[:, None]) * .28 * inn, 1) + M @ cs.T); H = gaussian_filter1d(gaussian_filter1d(H, 5, axis=0, mode="nearest"), 2.0, axis=1, mode="wrap")
    co = np.cos(ps[:, None] - ps[None]); co = np.where(co > .05, co, np.nan); R = np.nanmin(H[:, :, None] / co[None], axis=1); X = c[:, None] + R[:, :, None] * (np.cos(ps)[None, :, None] * O[:, None] + np.sin(ps)[None, :, None] * Fr[:, None])
    ce = A[:-1].mean(0); an = np.arctan2(-(A[:, 1] - ce[1]), A[:, 2] - ce[2]); an = np.unwrap(an); an = an - an[0]; an = an if an[-1] > 0 else -an; an = an / an[-1] * 2 * np.pi; Ap = np.stack([np.interp(ps, an, A[:, k]) for k in range(3)], 1); zb = 1.374 + .080 * np.cos(ps) + .006 * np.sin(ps); B, TB, lv = np.zeros((NP, 3)), np.zeros((NP, 3)), np.zeros(NP)
    for j in range(NP): z = np.maximum.accumulate(X[:, j, 2]); lv[j] = np.interp(zb[j], z + np.arange(n) * 1e-9, np.arange(n)); B[j] = [np.interp(lv[j], np.arange(n), X[:, j, k]) for k in range(3)]; i = int(lv[j]); TB[j] = unit(X[min(i + 2, n - 1), j] - X[i - 3, j])
    TB = unit(gaussian_filter1d(TB, 2, axis=0, mode="wrap")); w = ss((1 + np.cos(ps)) / 2)[:, None]; out = np.array([1., 0, 0]); side_ = unit((Ap - ce) * (0, 1, 1)); lead = unit(w * (out * .96 + side_ * .16) + (1 - w) * (out * .42 + side_ * .10 - TB)); G = np.linalg.norm(Ap - B, axis=1)[:, None]; u = np.linspace(0, 1, 25)[1:, None, None]; h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2; cap = h00 * B + h10 * TB * G * 1.0 - h11 * lead * G * (.85 + .35 * w) + h01 * Ap
    nl = 84; tube = np.stack([np.stack([np.interp(np.linspace(0, lv[j], nl), np.arange(n), X[:, j, k]) for k in range(3)], 1) for j in range(NP)], 1); g = np.concatenate([tube, cap]); y = kit.BVH(x, man.t[(w_ := (man.W[:, [i for i, q_ in enumerate(NAMES) if q_.startswith(s_)]].sum(1) > .3))[man.t].all(1)][:, ::1 if side > 0 else -1]); vn = kit.vertex_normals(x, man.t[:, ::1 if side > 0 else -1])
    for _ in range(6):          # nowhere closer to his arm than the shirt needs
        t, b_, d_ = y.closest(g[nl - 20:].reshape(-1, 3)); nn = unit(np.einsum("nk,nkc->nc", b_, vn[y.tris[t]])); p = np.einsum("nk,nkc->nc", b_, x[y.tris[t]]); dd = ((g[nl - 20:].reshape(-1, 3) - p) * nn).sum(1); lift = np.maximum(np.where(nn[:, 0] > -.2, .0095, .0050) - dd, 0).reshape(-1, NP); lift[-1] = 0; lift = gaussian_filter1d(gaussian_filter1d(lift, 1.5, axis=0), 1.5, axis=1, mode="wrap"); lift[-1] = 0; g[nl - 20:] += nn.reshape(-1, NP, 3) * lift[:, :, None]
    return g, an
def grid_mesh(g, j0, j1):
    """columns j0..j1 of a sleeve grid as a mesh whose outside faces outwards"""
    j = np.arange(j0, j1 + 1) % NP; q = g[:, j]; r, c = q.shape[:2]; i = np.arange(r * c).reshape(r, c); a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); return q.reshape(-1, 3), np.concatenate([np.c_[a, d, b], np.c_[a, e, d]]).astype(np.int32), i

# ---------------------------------------------------------------- pattern pieces (left half; the right half is cut mirrored)
CANVAS = dict(rho=.42, ku=9000, kv=9000, ks=900, B=2.6e-3); WOOL = dict(rho=.36, ku=6000, kv=6000, ks=420, B=2.2e-4); COLLAR = dict(rho=.45, ku=9000, kv=9000, ks=1200, B=3.0e-3)
R_SOFT, R_SHARP = .0062, .0025                                    # bend of the lapel's roll near the button and at the top
LEAF = ([0, .05, .10, .15, .20, .25, .30, .345], [0, .0118, .0255, .0405, .0550, .0675, .0775, .0845])          # width of the lapel along the roll line
def patch(F, keep_): t = biggest(F.t[keep_(F.co)[F.t].all(1)]); return compact(F.co, t)[:2]
def cut_front(F, C):
    """the front: chest, and beyond the roll line the lapel, drawn unfolded. Returns edges, chart and the roll line on the pattern"""
    fs, sh, nf = C["fs"], C["sh"], C["nf"]; o = np.argsort(fs[:, 2])
    def keep_(p): x, y, z = p.T; return (x > np.maximum(-.06, ROLLX(z) - .035)) & np.where(z < 1.42, y < np.interp(z, fs[o, 2], fs[o, 1]) + .018, y < np.interp(x, [.06, .24], [.030, .030])) & (z < 1.625) & ~((z > 1.545) & (x < .05))
    c = Chart(*patch(F, keep_), up=front_ray(F, [(.06, .90), (.06, 1.16)]), zero=front_ray(F, [(0, BUTTON)])[0]); L = lambda p: c.to(np.asarray(p, float)); fe = smooth_line([(-EDGE, BREAK), (-EDGE + .0006, 1.112), (-.0105, 1.070), (-.0022, 1.025), (.0095, .972), (.0240, .925), (.0440, .885), (.0730, .856), (.112, HEMF + .001)], 200); cf = L(front_ray(F, fe)); hm = np.linspace(0, 1, 90)[:, None]; a, b = front_ray(F, fe[-1:])[0], fs[-1]
    xs = np.linspace(a[0], .172, 60); q = front_ray(F, np.c_[xs, np.interp(xs, [a[0], .172], [a[2], hem_z(-.10)])]); q2 = np.linspace(q[-1], b, 30); q2[:, 2] = hem_z(q2[:, 1]); q2 = F.snap(q2); hem = smooth_line(resample(L(np.concatenate([q, q2[1:]])), 14), 120); hem[0] = cf[-1]
    B0, G0 = cf[0], L([C["g0"]])[0]; t = unit(G0 - B0); n_ = np.array([t[1], -t[0]]); fold = lambda q: np.c_[(q - B0) @ t, (q - B0) @ n_]; un = lambda sd: B0 + sd[:, :1] * t - sd[:, 1:2] * n_; Lr = np.linalg.norm(G0 - B0); N, T_ = fold(L(front_ray(F, [NOTCH, TIP_L]))); s_ = np.linspace(0, 1, 120); d = CubicSpline(np.array(LEAF[0]) / LEAF[0][-1], LEAF[1])(s_) * T_[1] / LEAF[1][-1]; edge = un(np.c_[s_ * T_[0], d])[::-1]; top = un(np.stack([N, N * .5 + T_ * .5 + (.0012, 0), T_])); gorge = un(np.stack([[Lr, 0], [Lr * .4 + N[0] * .6 + .002, N[1] * .5], N]))
    top = spline(*top); edge[0] = top[-1]; edge[-1] = B0; neck = L(nf); neck[-1] = G0; gorge = spline(*gorge); gorge[0], gorge[-1] = G0, top[0]; A = L(C["arm"][:C["i_fs"] + 1]); i = C["i_f"]; S_ = L(fs); S_[-1] = hem[-1]; S_[0] = A[-1]; sh_ = L(sh); sh_[0] = A[0]; neck[0] = sh_[-1]
    ed = [("hem", hem), ("side", S_[::-1]), ("arm_b", A[i:][::-1]), ("arm_a", A[:i + 1][::-1]), ("sh", sh_), ("neck", neck), ("gorge", gorge), ("top", top), ("lapel", edge), ("cf", cf)]; return ed, c, (B0, t, n_, Lr, T_[0])
def bend(e, r, al):
    """a sheet bent round a line: e = distance from the line, + towards the chest. Returns where it lies across the line and how high above the chest"""
    w = al * r / 2 - e; w1 = np.clip(w, 0, al * r); rr = np.maximum(r, 1e-9); X = np.where(w > 0, -rr * np.sin(w1 / rr), -w); H = np.where(w > 0, rr * (1 - np.cos(w1 / rr)), 0); o = np.maximum(w - al * r, 0); return al * r / 2 + X - o * np.cos(al), H + o * np.sin(al)
def front_at(chart, roll, top_side, q):
    """pattern of the front -> in space: chest on the form, lapel folded over along the roll line, his left front lying on the right one"""
    B0, t, n_, Lr, st = roll; s, e = (q - B0) @ t, (q - B0) @ n_; u = np.clip(s / Lr, 0, 1); r = R_SOFT + (R_SHARP - R_SOFT) * ss(u / .75); a0, a1 = (.004, .085) if top_side else (.045, .125); al = np.pi * ss((s - a0) / (a1 - a0)) * .995; X, H = bend(e, r, al); p, n = chart.at(B0 + t * s[:, None] + n_ * X[:, None], True); x, z = p[:, 0], p[:, 2]
    if top_side: H = H + .0052 * ss((.060 - x) / .034) * (1 - ss((z - 1.225) / .045)) + .0042 * np.exp(-((z - 1.20) / .030) ** 2) * ss((.045 - x) / .03)
    return p + n * H[:, None]
def cut_side(F, C):
    fs, bs = C["fs"], C["bs"]; o, k = np.argsort(fs[:, 2]), np.argsort(bs[:, 2]); keep_ = lambda p: (p[:, 0] > .08) & (p[:, 2] < 1.41) & (p[:, 1] > np.interp(p[:, 2], fs[o, 2], fs[o, 1]) - .016) & (p[:, 1] < np.interp(p[:, 2], bs[k, 2], bs[k, 1]) + .016); mid = side_ray(F, [(.005, .9), (.005, 1.2)]); c = Chart(*patch(F, keep_), up=mid, zero=side_ray(F, [(.005, BUTTON)])[0]); f, b = c.to(fs), c.to(bs); y = np.linspace(fs[-1, 1], bs[-1, 1], 50); hem = c.to(side_ray(F, np.c_[y, hem_z(y)])); a = c.to(C["arm"][C["i_fs"]:C["i_bs"] + 1]); f[0], b[0] = a[0], a[-1]; hem[0], hem[-1] = f[-1], b[-1]; return [("hem", hem), ("back", b[::-1]), ("arm_s", a[::-1]), ("front", f)], c
def cut_back(F, C, under):
    """under: this half goes on under the other one at the vent"""
    bs = C["bs"]; k = np.argsort(bs[:, 2]); keep_ = lambda p: (p[:, 0] > -.055) & np.where(p[:, 2] < 1.43, p[:, 1] > np.interp(p[:, 2], bs[k, 2], bs[k, 1]) - .018, p[:, 1] > .002) & (p[:, 2] < 1.61); cb = C["cb"]; at = lambda z: np.array([[0, np.interp(z, cb[:, 2], cb[:, 1]), z]]); c = Chart(*patch(F, keep_), up=np.concatenate([at(1.0), at(1.35)]), zero=at(BUTTON)[0]); L = c.to; A = L(C["arm"][C["i_bs"]:]); i = C["i_b"] - C["i_bs"]; j0, j1 = C["i_s0"] - C["i_bs"], C["i_s1"] - C["i_bs"]; sh = L(C["sh"])[::-1]; sh[-1] = A[-1]; nb = L(C["nb"]); nb[-1] = sh[0]; S_ = L(bs); S_[0] = A[0]
    w = VENT_W if under else 0.; x1 = -w; K = bs[-1]; y0 = np.interp(HEMB, cb[:, 2], cb[:, 1]); xs = np.linspace(.135, x1, 70); ry = kit.BVH(F.co, F.t).rays(np.c_[xs, 0 * xs + .6, 0 * xs + HEMB], np.tile([0, -1., 0], (70, 1)), 0, 2)[2]; q = np.c_[xs, .6 - ry, 0 * xs + HEMB]; q2 = np.linspace(K, q[0], 30); q2[:, 2] = hem_z(q2[:, 1]); q2 = F.snap(q2); hem = smooth_line(resample(L(np.concatenate([q2, q[1:]])), 16), 120); hem[0] = S_[-1]; zv = HEMB + VENT; cv = L(np.concatenate([at(z) for z in np.linspace(zv, 1.5555, 120)])); cv = np.concatenate([cv, nb[:1]]) if np.linalg.norm(cv[-1] - nb[0]) > 1e-4 else cv; cv[-1] = nb[0]; lo = np.array([hem[-1], [hem[-1, 0], cv[0, 1] - (.012 if under else 0)]])
    ed = [("hem", hem)] + ([("vent", np.array([lo[0], lo[1]])), ("vent_top", np.array([lo[1], cv[0]]))] if under else [("vent", spline(hem[-1], (hem[-1] + cv[0]) / 2, cv[0]))]) + [("cb", cv), ("neck", nb), ("sh", sh), ("arm_f", A[j1:][::-1]), ("arm_e", A[j0:j1 + 1][::-1]), ("arm_d", A[i:j0 + 1][::-1]), ("arm_c", A[:i + 1][::-1]), ("side", S_)]; return ed, c
def back_at(chart, top_side, q):
    p, n = chart.at(q, True); x, z = p[:, 0], p[:, 2]; H = .0052 * ss((.050 - x) / .035) * ss((HEMB + VENT + .030 - z) / .05) if top_side else 0 * x; p = p + n * H[:, None]; p[:, 0] += (.0035 if top_side else 0) * ss((HEMB + VENT - z) / VENT) * ss((.03 - x) / .03); return p
def flip_at(f, q): return f(q * (-1, 1)) * (-1, 1, 1)
def cut_sleeve(g, C):
    """upper and under sleeve; their heads are divided exactly like the armhole"""
    o = {}; A = C["arm"]
    for n, j0, j1, parts in (("top", IB - NP, IF, [("cap_d", C["i_b"], C["i_s0"]), ("cap_e", C["i_s0"], C["i_s1"]), ("cap_f", C["i_s1"], len(A) - 1), ("cap_a", 0, C["i_f"])]), ("under", IF, IB, [("cap_b", C["i_f"], C["i_fs"]), ("cap_s", C["i_fs"], C["i_bs"]), ("cap_c", C["i_bs"], C["i_b"])])):
        co, t, i = grid_mesh(g, j0, j1); c = Chart(co, t); k = (j1 - j0) // 2; d = unit(c.uv[i[46, k]] - c.uv[i[8, k]]); c.uv = (c.uv - c.uv[i[0, k]]) @ np.array([[d[1], d[0]], [-d[0], d[1]]]); v = c.uv[i]; cap = [c.to(A[a:b + 1]) for _, a, b in parts]; cap[0][0], cap[-1][-1] = v[-1, 0], v[-1, -1]
        for a, b in zip(cap[:-1], cap[1:]): b[0] = a[-1]
        r, l = ("hind", "fore") if n == "top" else ("fore", "hind"); o[n] = ([("hem", v[0][::-1]), (r, v[:, 0])] + [(q[0], k_) for q, k_ in zip(parts, cap)] + [(l, v[::-1, -1])], c)
    return o
def cut_collar(F, C, gorge):
    """the collar in one piece: stand against the neck, sharply folded, fall on the shoulders. Built folded up on the form, then flattened"""
    def keep_(p): x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; return (z > 1.40) & (z < 1.64) & (np.hypot(x, y) < .185) & ~((x < ROLLX(z) - .028) & (y < -.01)) & ~((z > 1.60) & (x < .05) & (y < -.03))
    c = Chart(*patch(F, keep_)); L = lambda p: c.to(np.asarray(p, float)); M = lambda p: p * (-1, 1, 1); both = lambda p: np.concatenate([p, M(p[::-1])[1:]]); fo = both(C["fold"]); fo = smooth_line(resample(L(fo), 40), 400); nl = C["nf"][::-1], C["nb"][::-1]; l = arclen(fo) / arclen(fo)[-1]; tg = unit(np.gradient(fo, axis=0)); nr = np.c_[tg[:, 1], -tg[:, 0]]; nr *= np.sign(((L([C["cb_n"]])[0] - fo[200]) * nr[200]).sum()); fr = np.array([.115, .20, .30, .40, .5, .60, .70, .80, .885]); wd = np.array([.0535, .0500, .0475, .0460, .0455, .0460, .0475, .0500, .0535]); off = np.stack([np.interp(fr, l, fo[:, k]) for k in (0, 1)], 1) + np.stack([np.interp(fr, l, nr[:, k]) for k in (0, 1)], 1) * wd[:, None]
    fp = front_ray(F, [NOTCH, COL]); N_l, C_l = L(fp); N_r, C_r = L(M(fp)); fall = spline(C_l, *off, C_r, n=300); go_l, go_r = L(gorge), L(M(gorge)); go_l[0], go_r[0] = fo[0], fo[-1]; go_l[-1], go_r[-1] = N_l, N_r; h = .0042; ends = [spline(C_l, (C_l + N_l) / 2 + .0006 * unit(C_l - C_r), N_l, n=12), spline(N_r, (C_r + N_r) / 2, C_r, n=12)]
    leaf = [("fold", fo), ("gorge_r", go_r), ("end_r", ends[1]), ("fall", fall[::-1]), ("end_l", ends[0]), ("gorge_l", go_l[::-1])]; st = [("fold", fo), ("neck_r", L(M(C["nf"]))[::-1]), ("neck_br", L(M(C["nb"]))[::-1]), ("neck_bl", L(C["nb"])), ("neck_l", L(C["nf"]))]
    def fix(e):
        for (a, p), (b, q) in zip(e, e[1:] + e[:1]): p[-1] = q[0]
        o = np.concatenate([p[:-1] for _, p in e]); s = np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]); return (e, False) if s > 0 else ([(a, p[::-1].copy()) for a, p in e[::-1]], True)
    def put(q, lf):
        d, k = cKDTree(resample(fo, 3000)).query(q); f = resample(fo, 3000)[k]; n = np.stack([np.interp(k / 3000, np.linspace(0, 1, 400), nr[:, j]) for j in (0, 1)], 1); dr = np.where(d[:, None] > .002, (q - f) / np.maximum(d, 1e-9)[:, None], n); X, H = bend(-d if lf else d, np.full(len(q), R_SHARP), np.full(len(q), np.pi * .995)); p, nn = c.at(f + dr * X[:, None], True); return p + nn * H[:, None]
    co, T, ids, o = [], [], {}, 0
    for nm, e in (("s", st), ("l", leaf)):
        e, rev = fix(e); pc = Piece(nm, e, {}); q, t = pc.mesh(h, {n: max(1, int(arclen(p)[-1] / h)) for n, p in e}); [ids.__setitem__((nm, n), (i[::-1] if rev else i) + o) for n, i in pc.eidx.items()]; co.append(put(q, nm == "l")); T.append((t if nm == "s" else t[:, ::-1]) + o); o += len(q)
    co, T = np.concatenate(co), np.concatenate(T); w = np.arange(o); w[ids[("l", "fold")]] = ids[("s", "fold")]; co, T, u = compact(co, w[T]); new = np.full(o, -1); new[u] = np.arange(len(u)); ids = {k: new[w[v]] for k, v in ids.items()}; cc = Chart(co, T); i0 = ids[("s", "fold")]; d = unit(cc.uv[i0[len(i0) * 6 // 10]] - cc.uv[i0[len(i0) * 4 // 10]]); d = d * np.sign(1 if True else 0); cc.uv = cc.uv @ np.array([[d[0], -d[1]], [d[1], d[0]]]); nk = ids[("s", "neck_bl")]; cc.uv -= cc.uv[nk[0]]; E = lambda k, r=False: cc.uv[ids[k][::-1] if r else ids[k]]
    ed = [("gorge_l", E(("l", "gorge_l"))), ("neck_l", E(("s", "neck_l"), True)), ("neck_bl", E(("s", "neck_bl"), True)), ("neck_br", E(("s", "neck_br"), True)), ("neck_r", E(("s", "neck_r"), True)), ("gorge_r", E(("l", "gorge_r"))), ("end_r", E(("l", "end_r"))), ("fall", E(("l", "fall"))), ("end_l", E(("l", "end_l")))]; return [(n, p.copy()) for n, p in ed], cc, cc.uv[i0]

def evenly(p, n): return np.stack([np.interp(np.linspace(0, len(p) - 1, n + 1), np.arange(len(p)), p[:, k]) for k in range(p.shape[1])], 1)
class Cut(Piece):
    """a piece whose edges carry their points evenly spaced on the finished jacket, so the two sides of a seam meet point for point"""
    def mesh(self, h, count):
        was, tailor.resample = tailor.resample, evenly
        try: return Piece.mesh(self, h, count)
        finally: tailor.resample = was
class Suit(Garment):
    """a garment that remembers its built shape: cloth measured on the target instead of the flat pattern, so chest, shoulders and lapels stand by themselves"""
    shape = {}
    def target(self, uv=None, pid=None):
        uv, pid = (self.uv, self.pid) if uv is None else (uv, pid); x = np.zeros((len(uv), 3))
        for i, n in enumerate(self.names): k = pid == i; x[k] = self.shape[n](uv[k])
        return x
    def _cloth(self): Garment._cloth(self); self.goal = self.target(); self.measure(); dress_up(self)
    def measure(self):
        """the cloth is as large as the built shape"""
        X = self.goal; a, b, c = (X[self.tri[:, k]] for k in range(3)); u = self.uv[self.tri]; D = np.stack([u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]], 2); F_ = np.stack([b - a, c - a], 2) @ np.linalg.inv(D); G = np.swapaxes(F_, 1, 2) @ F_; w, V = np.linalg.eigh(G); S = V @ (np.sqrt(np.clip(w, .80, 1.25))[:, :, None] * np.swapaxes(V, 1, 2)); self.sheared = np.sqrt(w); e = S @ D; self.e = e; self.area = .5 * np.abs(np.linalg.det(e)); self.dminv = np.linalg.inv(e).reshape(-1, 4)
    def welded(self, X): c = np.bincount(self.wid, minlength=self.nw)[:, None]; return np.stack([np.bincount(self.wid, X[:, k], self.nw) for k in range(3)], 1) / c
def askew_at(f, q): p = f(q); w = ss((.17 - np.linalg.norm((p - (-.075, -.005, 1.585)) * (1, 1, .9), axis=1)) / .11); return p + w[:, None] * np.array([-.0008, -.0005, .0042])          # his collar sits a little askew: 4 mm higher on his right
def dress_up(g):
    """canvas, tapes and wear: where the cloth is doubled, and where it has given way"""
    c = g.uv[g.tri].mean(1); tp = g.pid[g.tri[:, 0]]; B, su, sv = g.mat["B"], g.mat["su"], g.mat["sv"]; z = g.goal[g.tri].mean(1)[:, 2]
    near = lambda n, e, i: cKDTree(tailor.resample(g.P[n].edge(e), 300)).query(c[i])[0]
    for i, n in enumerate(g.names):
        k = np.nonzero(tp == i)[0]; u, v = np.abs(c[k, 0]), c[k, 1]
        if n[:5] == "front": low = ss((1.02 - v) / .10); B[k] *= 1 - .80 * low * ss((u - .03) / .05) - .55 * (1 - low) * ss((u - .15) / .05) * ss((1.30 - v) / .1); r = np.hypot(c[k, 0] * (1 if n[-1] == "l" else -1) / 1.5, v - BUTTON); su[k] *= 1 - .020 * np.exp(-(r / .035) ** 2); B[k] *= 1 - .55 * np.exp(-(r / .055) ** 2)
        if n[:4] == "back": B[k] *= 1 + 5 * ss((z[k] - 1.44) / .05); sv[k] *= 1 + .014 * np.exp(-((v - 1.15) / .07) ** 2)
        if n[:4] == "side": sv[k] *= 1 + .012 * np.exp(-((v - 1.18) / .08) ** 2)
        if n[:6] == "sleeve":
            d = np.min([near(n, e, k) for e in g.P[n].eidx if e[:3] == "cap"], 0); B[k] *= 1 + 9 * ss((.050 - d) / .035); h = ss((.045 - v) / .02); B[k] *= 1 + 3 * h
        for e in g.P[n].eidx:
            if e in ("hem", "vent", "cf", "lapel", "top", "fall", "end_l", "end_r"): B[k] *= 1 + 2.0 * ss((.030 - near(n, e, k)) / .015) * (n[:6] != "sleeve")
def cut(man):
    """form, seams, pieces"""
    P = stance.pose(); F = form(man); C = seams(F); G = {1: sleeve(man, P, 1, C["arm"]), -1: sleeve(man, P, -1, C["arm"])}; an = G[1][1]; l = arclen(C["arm"]); C["i_f"], C["i_b"] = (int(np.argmin(np.abs(an - j * 2 * np.pi / NP))) for j in (IF, IB)); C["i_s0"] = int(np.searchsorted(l, l[C["i_b"]] + .030)); C["i_s1"] = int(np.searchsorted(l, l[C["i_s0"]] + .050)); K = {}
    ed, c, roll = cut_front(F, C); ga = dict(ed)["gorge"]; B0, t, n_, Lr, st = roll; s_, e_ = (ga - B0) @ t, (ga - B0) @ n_; gorge = c.at(B0 + t * s_[:, None] - n_ * e_[:, None])
    for s, sg in (("l", 1), ("r", -1)): K["front_" + s] = (ed, partial(front_at, c, roll, sg > 0), CANVAS, sg); e2, c2 = cut_side(F, C); K["side_" + s] = (e2, c2.at, WOOL, sg); e3, c3 = cut_back(F, C, sg < 0); K["back_" + s] = (e3, partial(back_at, c3, sg > 0), WOOL, sg); [K.__setitem__("sleeve_%s_%s" % (n, s), (q[0], q[1].at, WOOL, sg)) for n, q in cut_sleeve(G[sg][0], C).items()]; print("  strain of the flattening", s, {n: q.strain().tolist() for n, q in (("front", c), ("side", c2), ("back", c3))})
    e4, c4, fo = cut_collar(F, C, gorge); print("  collar", c4.strain()); K["collar"] = (e4, c4.at, COLLAR, 1); return dict(F=F, C=C, K=K, roll=roll, chart=c, fold=fo)
def even(pl, p, n=400): q = tailor.resample(p, 1200); x = pl(q); l = arclen(x); l = l + np.arange(len(l)) * 1e-10; t = np.linspace(0, l[-1], n + 1); r = np.stack([np.interp(t, l, q[:, k]) for k in (0, 1)], 1); r[0], r[-1] = p[0], p[-1]; return r
def fold_lines(Q, h):
    """two rows of points beside every fold"""
    B0, t, n_, Lr, st = Q["roll"]; s = np.arange(.012, Lr, h * .8)[:, None]; f = [B0 + t * s + n_ * e for e in (-.004, .004)]; fo = tailor.resample(Q["fold"], int(arclen(Q["fold"])[-1] / (h * .8))); d = unit(np.gradient(fo, axis=0)); nr = np.c_[-d[:, 1], d[:, 0]]; LINES.clear(); LINES.update(front_l=f, front_r=[q * (-1, 1) for q in f], collar=[fo[2:-2] + nr[2:-2] * e for e in (-.004, .004)])
def make(h, Q):
    g = Suit(h); g.shape = {}; fold_lines(Q, h)
    for n, (ed, pl, mat, sg) in Q["K"].items(): ed = [(e, even(pl, p)) for e, p in ed]; f = partial(askew_at, pl if sg > 0 else partial(flip_at, pl)); pc = Cut(n, ed if sg > 0 else [(e, m(p)) for e, p in reversed(ed)], mat); g.add(pc, f); g.shape[n] = f
    for s in "lr":
        f, b, d, u, v = ("%s_%s." % (k, s) for k in ("front", "back", "side", "sleeve_top", "sleeve_under")); [g.sew(a, b_) for a, b_ in ((f + "side", d + "front"), (d + "back", b + "side"), (f + "sh", b + "sh"), (f + "arm_a", u + "cap_a"), (f + "arm_b", v + "cap_b"), (d + "arm_s", v + "cap_s"), (b + "arm_c", v + "cap_c"), (b + "arm_d", u + "cap_d"), (b + "arm_f", u + "cap_f"), (u + "fore", v + "fore"), (u + "hind", v + "hind"), ("collar.neck_" + s, f + "neck"), ("collar.gorge_" + s, f + "gorge"), ("collar.neck_b" + s, b + "neck"))]
    g.sew("back_r.arm_e", "sleeve_top_r.cap_e"); g.sew("back_l.cb", "back_r.cb"); return g.build()

# ---------------------------------------------------------------- two days of wear, pressed into the shape before it is simulated
# creases by hand: where, how wide, how deep (mm); places in the standing pose, his left = +x. "a" = both arms (mirrored, a little different), "b" = the body panels
CROOK = [([(.240, -.030, 1.196), (.272, -.062, 1.186), (.312, -.034, 1.200), (.322, .004, 1.222)], 6.5, 4.6), ([(.240, -.050, 1.170), (.275, -.078, 1.158), (.312, -.062, 1.150), (.326, -.028, 1.160)], 7.0, 4.2), ([(.238, -.020, 1.232), (.272, -.052, 1.226), (.308, -.024, 1.244)], 7.5, 3.4), ([(.256, -.074, 1.162), (.292, -.084, 1.122), (.318, -.066, 1.088)], 8.0, 3.0), ([(.250, -.045, 1.262), (.282, -.050, 1.272), (.308, -.010, 1.300)], 9.0, 2.6),
         ([(.296, -.055, 1.405), (.300, .000, 1.352), (.300, .060, 1.318)], 12., 2.8), ([(.262, -.072, 1.372), (.290, -.046, 1.330), (.306, .015, 1.290)], 11., 2.4), ([(.262, .070, 1.262), (.300, .060, 1.222), (.322, .030, 1.196)], 10., 2.4), ([(.256, -.118, 1.050), (.290, -.124, 1.034), (.322, -.092, 1.036)], 8.0, 2.2), ([(.262, -.088, 1.090), (.300, -.060, 1.066), (.318, -.040, 1.040)], 9.0, 2.0)]
BODYF = [([(.016, -.20, 1.140), (.062, -.20, 1.166), (.124, -.17, 1.214)], 8.0, 2.3), ([(.020, -.20, 1.126), (.066, -.19, 1.122), (.142, -.14, 1.134)], 7.0, 2.5), ([(.014, -.20, 1.112), (.040, -.19, 1.078), (.072, -.18, 1.038)], 9.0, 1.7), ([(-.024, -.20, 1.136), (-.070, -.20, 1.152), (-.150, -.13, 1.190)], 7.5, 2.5), ([(-.020, -.20, 1.118), (-.052, -.19, 1.100), (-.096, -.18, 1.070), (-.128, -.16, 1.036)], 8.0, 2.2),
         ([(.050, -.18, .960), (.110, -.17, .968), (.170, -.10, .990)], 5.0, 2.0), ([(-.060, -.18, .972), (-.120, -.16, .966), (-.176, -.09, .982)], 5.5, 2.2), ([(-.070, -.17, .922), (-.125, -.14, .930), (-.176, -.06, .940)], 7.0, 1.8),
         ([(.176, -.060, 1.335), (.150, -.110, 1.290), (.128, -.135, 1.235)], 11., 2.8), ([(-.176, -.060, 1.335), (-.148, -.112, 1.284), (-.120, -.140, 1.225)], 11., 3.0), ([(.178, .078, 1.335), (.140, .105, 1.290), (.090, .11, 1.265)], 12., 3.4), ([(-.178, .078, 1.335), (-.138, .105, 1.300), (-.095, .11, 1.262)], 12., 3.2),
         ([(.010, .09, 1.205), (.080, .09, 1.172), (.150, .05, 1.160)], 12., 4.0), ([(-.030, .09, 1.190), (-.090, .09, 1.160), (-.155, .05, 1.152)], 12., 3.8), ([(.060, .09, 1.225), (.120, .08, 1.208), (.168, .03, 1.205)], 11., 3.0), ([(-.070, .09, 1.240), (-.125, .08, 1.216), (-.168, .03, 1.210)], 11., 3.0), ([(-.050, .09, 1.122), (.030, .09, 1.138), (.110, .08, 1.116), (.160, .04, 1.110)], 11., 2.8),
         ([(.045, .11, .985), (.100, .10, .972), (.160, .06, .985)], 5.0, 2.0), ([(-.040, .11, .962), (-.100, .10, .975), (-.165, .05, .965)], 5.5, 2.2), ([(-.050, .11, .925), (-.110, .10, .915), (-.160, .06, .925)], 6.5, 1.6), ([(.100, -.16, .842), (.108, -.16, .900)], 13., 2.6), ([(-.125, -.13, .846), (-.120, -.13, .905)], 13., 2.8), ([(.155, .07, .858), (.150, .07, .925)], 14., 3.0), ([(-.095, .10, .862), (-.100, .10, .930)], 15., 3.0), ([(.060, .10, .862), (.064, .10, .915)], 13., 2.2)]
def wrinkle(g, X):
    """presses creases and the memory of a slept-in cloth into the built shape X (welded)"""
    t = g.wid[g.tri]; cl = Clay(X, t); n0 = cl.n.copy(); nm = np.array(g.names)[g.pid]; sl = np.zeros(g.nw, bool); bd = sl.copy(); sl[g.wid[np.char.startswith(nm, "sleeve")]] = True; bd[g.wid[~np.char.startswith(nm, "sleeve")]] = True; leaf = np.zeros(g.nw); k = nm == "collar"; leaf[g.wid[k]] = 1; B0, tt, n_, Lr, st = g.roll
    for n, s in (("front_l", 1), ("front_r", -1)): k = nm == n; q = g.uv[k] * (s, 1); e = (q - B0) @ n_; a = (q - B0) @ tt; leaf[g.wid[k]] = np.maximum(leaf[g.wid[k]], (1 - ss((e - .004) / .012)) * (a > -.004))
    eta = np.zeros(g.nw)
    def stroke(pts, w, d, on):
        i = np.nonzero(on)[0]; tr = cKDTree(X[i]); p = np.array(pts, float); p = smooth_line(X[i[tr.query(p)[1]]], 40) if len(p) > 2 else tailor.resample(p, 39); p = X[i[tr.query(p)[1]]]
        for _ in range(4): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        dd, tt_ = cl.path_dist(p); r = dd[i] / (w / 1e3); u = tt_[i]; end = ss(u / .22) * ss((1 - u) / .42); eta[i] += d / 1e3 * end * (-np.exp(-(r / .8) ** 2) + .55 * np.exp(-((r - 1.9) / .9) ** 2)) * (r < 5)
    rng = np.random.default_rng(4)
    for s in (1, -1):
        for p, w, d in CROOK: stroke((np.array(p) + rng.normal(0, .0035, (len(p), 3)) + (0, 0, .004 * (s < 0))) * (s, 1, 1), w, d * rng.uniform(.8, 1.15), sl & (X[:, 0] * s > 0))
    for p, w, d in BODYF: stroke(p, w, d * 1.0, bd & (leaf < .3))
    x, y, z = X.T; warp = np.stack([noise3(X * 7 + 3 * j, 40 + j) for j in range(3)], 1); q = X * (9., 9., 14.) + .9 * warp; r1 = 1 - np.abs(noise3(q, 51)); q = X * (21., 21., 30.) + 1.2 * warp; r2 = 1 - np.abs(noise3(q, 52)); soft = noise3(X * (11., 11., 8.) + .5 * warp, 53); amp = np.where(sl, .85, np.where(y > .02, .35 + .55 * ss((1.36 - z) / .1), .22 + .55 * ss((1.10 - z) / .08))); amp *= 1 - .9 * ss((z - 1.44) / .05); arm_ = g.wid[np.concatenate([g.eid(n, e) for n in g.names if n[:6] == "sleeve" for e in g.P[n].eidx if e[:3] == "cap"])]; amp *= ss((cKDTree(X[arm_]).query(X)[0] - .012) / .05) * .9 + .1
    eta += amp * (.0030 * (r1 ** 3 - .25) + .0011 * (r2 ** 3 - .25) + .0016 * soft); ed = np.unique(g.wid[np.concatenate([g.eid(n, "cf") for n in ("front_l", "front_r")])]); eta *= .35 + .65 * ss(cKDTree(X[ed]).query(X)[0] / .03); eta = eta * (1 - .93 * np.clip(leaf, 0, 1)) + .0007 * soft * leaf
    for _ in range(2): eta = .5 * eta + .5 * (cl.L @ eta)
    return n0, eta
# ---------------------------------------------------------------- lining, facing, rolled edges, flaps, buttons
HALF = .00125                                                     # half the thickness of cloth and lining together
FACE = .062                                                       # the facing inside the fronts: so far from the front edge
OPEN = dict(cf="front_edge", end_l="end_edge_l", end_r="end_edge_r")          # cloth_tex.py knows edges nothing is sewn to by their names
class Sheet:
    """a finished piece of clothing in both poses: welded points co, stand; pattern points uv with piece numbers (from ../trucker/shirt.py)"""
    def __init__(self, g=None, a=None, s=None):
        if g is None: self.co = self.stand = np.zeros((0, 3)); self.uv = np.zeros((0, 2)); self.pt = np.zeros((0, 3), np.int32); self.pid = self.wid = np.zeros(0, int); self.names = []; self.edge = {}; return
        self.co, self.stand, self.uv, self.pt, self.pid, self.wid, self.names = a.copy(), s.copy(), g.uv.copy(), g.tri.copy(), g.pid.copy(), g.wid.copy(), list(g.names); self.edge = {(n, e): g.eid(n, e) for n, p in g.P.items() for e in p.eidx}
    def add(self, o):
        n, m_, k = len(self.co), len(self.uv), len(self.names); self.co, self.stand, self.uv = (np.concatenate(p) for p in ((self.co, o.co), (self.stand, o.stand), (self.uv, o.uv))); self.pt, self.pid, self.wid = np.concatenate([self.pt, o.pt + m_]), np.concatenate([self.pid, o.pid + k]), np.concatenate([self.wid, o.wid + n]); self.names += o.names; self.edge.update({q: e + m_ for q, e in o.edge.items()}); return self
    def strip(self, name, rows, uv):
        """a new narrow piece between rows of existing welded points: rows (r, n) of welded ids, uv (r, n, 2)"""
        r, n = rows.shape; m_ = len(self.uv); i = np.arange(r * n).reshape(r, n) + m_; a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); self.pt = np.concatenate([self.pt, np.c_[a, b, c], np.c_[a, c, d]]).astype(np.int32); self.uv = np.concatenate([self.uv, uv.reshape(-1, 2)]); self.wid = np.concatenate([self.wid, rows.ravel()]); self.pid = np.concatenate([self.pid, np.full(r * n, len(self.names))]); self.names.append(name); self.edge[(name, "a")], self.edge[(name, "b")] = i[0], i[-1]
    def points(self, a, s): n = len(self.co); self.co, self.stand = np.concatenate([self.co, a]), np.concatenate([self.stand, s]); return np.arange(n, n + len(a))
    def normals(self): t = self.wid[self.pt]; return kit.vertex_normals(self.co, t), kit.vertex_normals(self.stand, t)
    def save(self, path, **kw):
        use = np.unique(self.wid[self.pt]); new = np.full(len(self.co), -1); new[use] = np.arange(len(use)); self.co, self.stand, self.wid = self.co[use], self.stand[use], new[self.wid]
        np.savez(path, co=self.co, stand=self.stand, tris=self.wid[self.pt].astype(np.int32), uv=self.uv, ptri=self.pt, pid=self.pid, wid=self.wid, names=np.array(self.names), **{"edge|%s|%s" % (n, OPEN.get(e, e)): v for (n, e), v in self.edge.items()}, **kw)
    def at(self, piece, q):
        """places and directions of pattern points in both poses"""
        f = np.nonzero(self.pid[self.pt[:, 0]] == self.names.index(piece))[0]; q = np.asarray(q, float); t, w, _ = kit.BVH(np.c_[self.uv, 0 * self.uv[:, 0]], self.pt[f]).closest(np.c_[q, 0 * q[:, 0]]); i = self.wid[self.pt[f[t]]]; n, k = self.normals(); return [np.einsum("nk,nkc->nc", w, a[i]) for a in (self.co, self.stand, n, k)]
def soft_normals(x, t, it=3):
    n = kit.vertex_normals(x, t); e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(x), len(x))); A.data[:] = 1; A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(it): n = .4 * n + .6 * (A @ n)
    return unit(n)
def loops(t):
    """the free edges of a mesh as closed rings of points, in the direction of the triangles"""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); k = np.sort(e, 1); _, inv, c = np.unique(k[:, 0].astype(np.int64) * (t.max() + 1) + k[:, 1], return_inverse=True, return_counts=True); nx = dict(e[c[inv.reshape(-1)] == 1].tolist()); r = []
    while nx:
        a = next(iter(nx)); q = [a]
        while (b := nx.pop(q[-1])) != a: q.append(b)
        r.append(np.array(q))
    return r
def is_facing(roll, n, uv):
    """the inside of the fronts next to their edge, the whole lapel included, is made of suiting"""
    B0, t, n_, Lr, st = roll; q = uv * ((1, 1) if n[-1] == "l" else (-1, 1)); s, e = (q - B0) @ t, (q - B0) @ n_; cut_ = np.array([(.052, 9.), (.052, BREAK + .06), (.050, BUTTON), (.056, 1.0), (.080, .93), (.118, .80)]); o = np.argsort(cut_[:, 1]); return np.where(s > .06, e < FACE * .80, q[:, 0] < np.interp(q[:, 1], cut_[o, 1], cut_[o, 0]))
def inside_out(g, roll, a, s):
    """the inner side as pieces of its own, drawn as seen from inside: lapel_* (facing with the lapel's visible face), collar (the face of the collar that shows), lin_* (burgundy lining)"""
    I = Sheet(g, a, s); tp = I.pid[I.pt[:, 0]]; c = I.uv[I.pt].mean(1); nm = []; lab = np.zeros(len(I.pt), int)
    for i, n in enumerate(g.names):
        k = tp == i
        if n[:5] == "front": f = is_facing(roll, n, c[k]); w = np.nonzero(k)[0]; lab[w[f]] = len(nm); nm.append("lapel_" + n[-1]); lab[w[~f]] = len(nm); nm.append("lin_" + n)
        else: lab[k] = len(nm); nm.append("collar" if n == "collar" else "lin_" + n)
    key = lab[:, None] * 10 ** 7 + I.pt; u, inv = np.unique(key.ravel(), return_inverse=True); old, pid = u % 10 ** 7, u // 10 ** 7; pt = inv.reshape(-1, 3).astype(np.int32)[:, [0, 2, 1]]; look = {(int(p), int(o)): k for k, (p, o) in enumerate(zip(pid, old))}; ed = {}
    for (n, e), ix in I.edge.items():
        for j, nn in enumerate(nm):
            if nn in (n, "lin_" + n) or (n[:5] == "front" and nn == "lapel_" + n[-1]): q = [look[(j, int(v))] for v in ix if (j, int(v)) in look]; (len(q) > 1) and ed.__setitem__((nn, e), np.array(q))
    I.uv, I.pid, I.wid, I.pt, I.names, I.edge = I.uv[old] * (-1, 1), pid, I.wid[old], pt, nm, ed; return I
def split_open(g, a, s, wide=.0040):
    """the torn seam at the back of his left armhole gapes"""
    r = []; e1, e2 = g.wid[g.eid("back_l", "arm_e")], g.wid[g.eid("sleeve_top_l", "cap_e")]; t = g.wid[g.tri]; nm = np.array(g.names)[g.pid]; sl = np.zeros(g.nw, bool); sl[g.wid[np.char.startswith(nm, "sleeve")]] = True
    for x in (a, s):
        x = x.copy(); n = kit.vertex_normals(x, t); L_ = tailor.resample(np.concatenate([(x[e1] + evenly(x[e2][::-1], len(e1) - 1)) / 2]), 60); d, k = cKDTree(L_).query(x); u = k / 60.; tg = unit(np.gradient(L_, axis=0))[k]; o = unit(np.cross(tg, n)); mid = x[sl & (d < .012)].mean(0) - x[~sl & (d < .012)].mean(0); o *= np.sign(o @ mid)[:, None]; o = np.where(sl[:, None], o, -o); w = wide * np.sin(np.pi * np.clip(u, 0, 1)) ** .7 * np.exp(-(d / .011) ** 2) * (d < .04); x += o * w[:, None] + n * (.0012 * np.sin(np.pi * np.clip(u, 0, 1)) * np.exp(-(d / .006) ** 2))[:, None]; r.append(x)
    return r
def tidy(g, x):
    """the seams of sleeve heads and shoulders run evenly"""
    x = x.copy(); L = Clay(x, g.wid[g.tri]).L
    for n in g.names:
        for e in g.P[n].eidx:
            if (n[:6] == "sleeve" and e[:3] == "cap") or e == "sh": i = g.wid[g.eid(n, e)]; D = np.zeros_like(x); D[i[1:-1]] = (gaussian_filter1d(x[i], 2., axis=0, mode="nearest") - x[i])[1:-1]; f = np.zeros(g.nw); f[i[1:-1]] = 1; w = L @ f; x += np.where((f > 0)[:, None], D, L @ D / np.maximum(w, 1e-9)[:, None] * np.minimum(w, .6)[:, None])
    i = g.wid[np.concatenate([g.eid(n, e) for n in g.names if n[:6] == "sleeve" for e in g.P[n].eidx if e[:3] == "cap"])]; d, j = cKDTree(x[i]).query(x); f = .6 * ss((x[i][j][:, 2] - 1.485) / .030) * ss((.030 - d) / .021)          # no step between shoulder and sleeve head
    for _ in range(40): x = x + f[:, None] * (L @ x - x)
    return x
def lap(g, x):
    """his left front lies on the right one all the way down the overlap, and the left side of the vent on the right one, without touching"""
    x = x.copy(); t = g.wid[g.tri]; L = Clay(x, t).L; nm = np.array(g.names)[g.pid]
    for top, low, dr, z0, z1, half in (("front_l", "front_r", (0, -1., 0), .98, 1.26, .045), ("back_l", "back_r", (0, 1., 0), .80, 1.045, .050)):
        A = np.zeros(g.nw, bool); A[g.wid[nm == top]] = True; A[g.wid[nm == low]] = False; B = t[nm[g.tri[:, 0]] == low]; dr = np.array(dr); i = np.nonzero(A & (np.abs(x[:, 0]) < half) & (x[:, 2] > z0) & (x[:, 2] < z1) & (x @ dr > .03))[0]
        for _ in range(6):
            h, _, s_ = kit.BVH(x, B).rays(x[i] + dr * .012, np.repeat(-dr[None], len(i), 0), 0, .024); gap = np.where(h >= 0, s_ - .012, 1.); o = np.zeros(g.nw); o[i] = np.clip(2 * HALF + .0009 - gap, 0, .004)
            for _ in range(6): o = np.maximum(o, .97 * (L @ o))
            x += dr * (o * A)[:, None]
    return x
def lift_off(g, x, key):
    """what lies under the jacket raises it, all sheets of cloth at that place together: the points of the shirt collar, the cuffs, the blade of the tie"""
    L_ = [q for q in (layer(f, key) for f in (("shirt", "shirt_a"), ("tie", "tie_a"), ("trousers", "trousers_a"))) if q is not None]
    if not L_: return x
    o = np.cumsum([0] + [len(q[0]) for q in L_]); B = kit.BVH(np.concatenate([q[0] for q in L_]), np.concatenate([q[1] + k for q, k in zip(L_, o)]).astype(np.int32)); x = x.copy(); t = g.wid[g.tri]; nm = np.array(g.names)[g.pid]; sl = np.zeros(g.nw, bool); bd = sl.copy(); sl[g.wid[np.char.startswith(nm, "sleeve")]] = True; bd[g.wid[~np.char.startswith(nm, "sleeve")]] = True; co = np.zeros(g.nw, bool); co[g.wid[nm == "collar"]] = True; leaf = np.zeros(g.nw, bool); B0, tt, n_ = g.roll[:3]; most = 0.
    for n, s in (("front_l", 1), ("front_r", -1)): k = nm == n; q = g.uv[k] * (s, 1); leaf[g.wid[k]] |= ((q - B0) @ n_ < .004) & ((q - B0) @ tt > 0)
    for _ in range(12):
        d = soft_normals(x, t); d[co] = unit(x[co] * (1, 1, 0)); pit = (np.abs(x[:, 0]) > .13) & (x[:, 2] > 1.27) & (x[:, 2] < 1.37); mv = np.zeros_like(x)
        for side in (sl, bd):
            i = np.nonzero(side & ~leaf & ~pit)[0]; h, _, s_ = B.rays(x[i] + d[i] * .013, -d[i], 0, .013 + HALF + .0008); need = np.where(h >= 0, .013 + HALF + .0008 - s_, 0); k = need > 1e-4; i, need = i[k], need[k]
            if len(i) < 8: continue
            j = np.nonzero(side)[0]; r, q = cKDTree(x[i]).query(x[j], k=8); w = np.exp(-(r / (np.where(x[j, 2] < 1.3, .036, .018)[:, None] if side is bd else .018)) ** 2) * need[q]; f = np.minimum(w.max(1), .0035); mv[j] = unit((w[:, :, None] * d[i][q]).sum(1)) * f[:, None]; most = max(most, need.max())
        x += mv
    print("  %s: raised by what lies under it, at most %.1f mm too close at first" % (key, most * 1e3)); return x
def join(g, roll, a, s, half=HALF):
    """shell, inner side and rolled edges become one closed thing in both poses"""
    t = g.wid[g.tri]; out, inn = [], []
    for x in (a, s): n = soft_normals(x, t); out.append(x + n * half); inn.append(x - n * half)
    S = Sheet(g, *out); S.names = ["undercollar" if n == "collar" else n for n in S.names]; S.edge = {("undercollar" if k[0] == "collar" else k[0], k[1]): v for k, v in S.edge.items()}; S.add(inside_out(g, roll, *inn)); nw = g.nw; k = 0
    for q in loops(t):
        o = np.r_[q, q[0]]; row = [o]; P2 = []
        for c in (S.co, S.stand):
            p, b = c[o], c[o + nw]; m_ = (p + b) / 2; h = (p - b) / 2; r = np.linalg.norm(h, axis=1, keepdims=True); tg = np.roll(p[:-1], -1, 0) - np.roll(p[:-1], 1, 0); tg = np.concatenate([tg, tg[:1]]); w = unit(np.cross(tg, h)); P2.append([m_ + h * np.cos(f) + w * r * 1.1 * np.sin(f) for f in (np.pi / 4, np.pi / 2, np.pi * 3 / 4)])
        for x, y in zip(*P2): i = S.points(x[:-1], y[:-1]); row.append(np.r_[i, i[0]])
        R = np.stack(row + [o + nw]); l = arclen(S.co[o]); v = np.arange(5) * .001; cut_ = np.linspace(0, len(o) - 1, int(np.ceil(l[-1] / .60)) + 1).round().astype(int)
        for x, y in zip(cut_[:-1], cut_[1:]): z = slice(x, y + 1); uv = np.stack([np.c_[l[z] - l[x], np.full(y + 1 - x, j)] for j in v]); m0 = len(S.pt); S.strip("rim_%d" % k, R[:, z], uv * (-1, 1)); S.pt[m0:] = S.pt[m0:][:, [0, 2, 1]]; k += 1
    return S
# ---------------- things sewn on: plates follow the cloth under them
POCKET = [(.072, 1.030), (.222, 1.039)]                           # slit of the hip pocket on the front's pattern, from the middle to the side
WELT = np.array([(.104, 1.372), (.186, 1.388), (.190, 1.411), (.108, 1.395)])
def round_rect(a, b, depth, r=.011, n=7):
    """flap hanging from the line a-b"""
    a, b = np.array(a), np.array(b); u = unit(b - a); d = np.array([u[1], -u[0]]); A, B = a + d * depth, b + d * depth; f = np.linspace(0, np.pi / 2, n); return np.concatenate([[a], A - d * r + u * r - u * r * np.cos(f)[:, None] + d * r * np.sin(f)[:, None], B - d * r - u * r + u * r * np.sin(f)[:, None] + d * r * np.cos(f)[:, None], [b]])
def plate(S, name, on, poly, lift, thick=.0020, h=.0045, smooth=10, move=None):
    """a thin closed piece lying on the outside of piece `on`; lift(q) = how far its underside stands off"""
    poly = np.asarray(poly, float); s = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]); poly = poly if s > 0 else poly[::-1]; p = Piece(name, [("rim", np.r_[poly, poly[:1]])], {}); q, t = p.mesh(h, {"rim": int(arclen(np.r_[poly, poly[:1]])[-1] / h)}); b = len(p.eidx["rim"]) - 1; co, st, n, k = S.at(on, q); n, k = unit(n), unit(k); e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(q), len(q))); A.data[:] = 1; A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A; o = Sheet(); up = lift(q); low, top = [], []
    for c, nn in ((co, n), (st, k)):
        y = c + nn * up[:, None]; z = y.copy()
        for _ in range(smooth): z = .5 * z + .5 * (A @ z); z[:b] = y[:b]; nn = unit(.5 * nn + .5 * (A @ nn))
        z += nn * np.maximum(((c - z) * nn).sum(1) + np.minimum(up, .0006), 0)[:, None]; z = z if move is None else z + move(q, nn, c); low.append(z); top.append(z + nn * thick)
    w = o.points(*low); w2 = o.points(*top); o.uv = np.concatenate([q * (-1, 1), q]); o.pt = np.concatenate([t[:, [0, 2, 1]], t + len(q)]).astype(np.int32); o.wid = np.r_[w, w2]; o.pid = np.r_[np.zeros(len(q), int), np.ones(len(q), int)]; o.names = [name + "_under", name]; i = np.r_[np.arange(b), 0]; rows = [w2[i]]
    for f in (.3, .7): mid = []; [mid.append(a_[:b] * f + c_[:b] * (1 - f) + unit(np.cross(np.roll(a_[:b], -1, 0) - np.roll(a_[:b], 1, 0), a_[:b] - c_[:b])) * -thick * .35) for a_, c_ in zip(low, top)]; j = o.points(*mid); rows.append(np.r_[j, j[0]])
    R = np.stack(rows + [w[i]]); l = arclen(o.co[R[0]]); m0 = len(o.pt); o.strip(name + "_rim", R, np.stack([np.c_[l, np.full(len(l), v * .0009)] for v in range(4)])); c = o.co[o.wid[o.pt[m0:]]]; out = c.mean(1) - o.co[w2].mean(0); f = (np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) * out).sum() > 0; o.pt[m0:] = o.pt[m0:] if f else o.pt[m0:][:, [0, 2, 1]]; o.edge = {(name, "rim"): np.arange(b) + len(q)}; return o
def trimmings(S):
    """flaps, pocket edges, breast welt with the handkerchief, wadding in the torn seam"""
    O = []; P_ = {}; wave = lambda q, s: noise3(np.c_[q / .045, np.full(len(q), 3.3 * s)], 61)
    for s, sg in (("l", 1), ("r", -1)):
        on = "front_" + s; a, b = (np.array(p) * (sg, 1) for p in POCKET); u = unit(b - a); d = np.array([u[1], -u[0]]) * (1 if sg > 0 else -1); dep = lambda q: (q - a) @ d; P_["patch_pocket_" + s] = np.array([a - d * .007, b - d * .007, b + d * .007, a + d * .007])
        jet = lambda o0, o1: np.array([a + d * o0, b + d * o0, b + d * o1, a + d * o1]); O.append(plate(S, "jet_" + s, on, jet(-.0062, -.0006), lambda q: 0 * q[:, 0] - .0004, .0016, .0030, 2))
        fl = round_rect(*POCKET, .055) * (sg, 1); k_ = 1 if sg > 0 else 2; lift = lambda q: .0002 + .0022 * ss(dep(q) / .045) + .0016 * wave(q, k_) * ss(dep(q) / .03)
        P_["patch_flap_" + s] = fl; O.append(plate(S, "flap_" + s, on, fl, lift, .0023))
    O.append(plate(S, "welt", "front_l", WELT, lambda q: -.0004 + .0007 * ss((q[:, 1] - 1.372) / .03), .0018, .0040, 4)); P_["patch_welt_l"] = WELT
    return O, P_
def cloth_thing(name, co, st, uv, t, thick):
    """a small loose sheet made thick"""
    o = Sheet(); k = len(co); a, b = (kit.vertex_normals(x, t) for x in (co, st)); o.points(co + a * thick / 2, st + b * thick / 2); o.points(co - a * thick / 2, st - b * thick / 2); e = loops(t)[0]; e2 = np.roll(e, -1); o.uv = np.concatenate([uv, uv * (-1, 1)]); o.wid = np.arange(2 * k); o.pid = np.zeros(2 * k, int); o.names = [name]; o.pt = np.concatenate([t, t[:, [0, 2, 1]] + k, np.c_[e, e + k, e2], np.c_[e2, e + k, e2 + k]]).astype(np.int32); return o
def grid(nu, nv): i = np.arange(nu * nv).reshape(nv, nu); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); return np.concatenate([np.c_[a, b, c], np.c_[a, c, d]]).astype(np.int32)
def handkerchief(S):
    """the corner of a crumpled white handkerchief: one tip has flopped over the edge of the breast pocket, another stands behind it"""
    a, b = WELT[3], WELT[2]; u = unit(b - a); d = np.array([-u[1], u[0]]); nu, nv = 26, 40; U, V = (k.ravel() for k in np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv))); O = []
    for j, (at, wd, hg, lean_, s0, r, tm, base, seed) in enumerate(((.62, .0185, .036, -.30, .060, .01, 0., .0008, 91), (.47, .0230, .050, .22, .0155, .0045, 3.0, .0030, 95))):
        l = V * hg; th = np.clip((l - s0) / r, 0, tm); far = np.maximum(l - s0 - r * tm, 0) if tm else 0 * l; y = np.minimum(l, s0) + r * np.sin(th) + far * np.cos(th); h = r * (1 - np.cos(th)) + far * np.sin(th); hw = wd * (1 - V) ** .62 * (1 + .18 * np.sin(2.3 * V + seed)) + .0015; x = hw * U + lean_ * l + .0022 * np.sin(V * 5 + seed); up = ss(l / .013); fold = .0026 * np.sin(2.7 * U + 1.4 * V + seed) * (1 - V) ** .3 + .0013 * noise3(np.c_[x * 95, l * 80, 0 * x + seed], 71) + .0006 * noise3(np.c_[x * 260, l * 220, 0 * x + seed], 72)
        q = a + u * (np.linalg.norm(b - a) * at + x)[:, None] + d * (y - .009)[:, None]; lift = base + h + (fold + .0024) * up; r_ = []
        for c, nn in zip(*(lambda z: (z[:2], z[2:]))(S.at("front_l", q))): sm = lambda g, k: gaussian_filter1d(gaussian_filter1d(g.reshape(nv, nu, 3), k, axis=0, mode="nearest"), k, axis=1, mode="nearest").reshape(-1, 3); r_.append(c + unit(sm(nn, 8)) * lift[:, None])
        o = cloth_thing("handkerchief" if j else "handkerchief_2", *r_, np.c_[x + .06 * j, l], grid(nu, nv), .0009); O.append(o)
    return O
def wadding(g, S, a, s):
    """pale wadding pressing out of the split seam"""
    e1, e2 = g.wid[g.eid("back_l", "arm_e")], g.wid[g.eid("sleeve_top_l", "cap_e")]; nu, nv = 15, 40; U, V = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv)); U, V = U.ravel(), V.ravel(); t = g.wid[g.tri]; r = []
    for x in (a, s): n = soft_normals(x, t); A = evenly(x[e1], nv - 1); B = evenly(x[e2][::-1], nv - 1); N = unit(evenly(n[e1], nv - 1) + evenly(n[e2][::-1], nv - 1)); i = np.repeat(np.arange(nv), nu); m_ = (A + B) / 2; c = unit(np.cross(unit(np.gradient(m_, axis=0)), N)); c *= np.sign((c * (B - A)).sum(1).mean()); w = np.maximum(np.linalg.norm(B - A, axis=1), .001)[i] / 2 + .0035; bul = np.sin(np.pi * np.clip(V, .02, .98)) ** .5; h = -.0028 + bul * (.0040 * (1 - U ** 2) + .0011 * noise3(np.c_[U * 2.2, V * 9, 0 * U], 81) + .0006 * noise3(np.c_[U * 5, V * 24, 0 * U], 82)); r.append(m_[i] + c[i] * (U * w)[:, None] + N[i] * h[:, None])
    q = grid(nu, nv); f = np.cross(r[0][q[:, 1]] - r[0][q[:, 0]], r[0][q[:, 2]] - r[0][q[:, 0]]); q = q if (f * soft_normals(a, t)[e1].mean(0)).sum() > 0 else q[:, [0, 2, 1]]; o = Sheet(); o.points(*r); o.uv = np.c_[U * .006, V * .05]; o.wid = np.arange(len(U)); o.pid = np.zeros(len(U), int); o.names = ["wadding"]; o.pt = q.astype(np.int32); return o
HORN = [(.0, .0020), (.0052, .0019), (.0071, .0026), (.0086, .0029), (.0099, .0021), (.0100, .0008), (.0080, .0000)]          # profile of a 20 mm button: dish, rim, edge
def spots(g):
    """(piece, place on its pattern, diameter)"""
    o = [("front_l", (-EDGE + .016, BUTTON), .020), ("front_r", (-.0140, 1.025), .020)]
    for s, sg in (("l", 1), ("r", -1)): h = g.uv[g.eid("sleeve_top_" + s, "hind")]; h = h[np.argsort(h[:, 1])]; o += [("sleeve_top_" + s, (np.interp(v, h[:, 1], h[:, 0]) - .0125 * sg, v), .015) for v in (.032, .0495, .067, .0845)]
    return o
def buttons(S, sp_):
    n = 14; ph = np.arange(n) * 2 * np.pi / n; loc = np.array([(0, 0, HORN[0][1])] + [(r * np.cos(a), r * np.sin(a), h) for r, h in HORN[1:] for a in ph]); t = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)] + [q for i in range(len(HORN) - 2) for k in range(n) for a, b in [(1 + i * n + k, 1 + i * n + (k + 1) % n)] for q in ((a, a + n, b + n), (a, b + n, b))]; r = np.hypot(*loc[:, :2].T); col = np.where((r > .006)[:, None], (.050, .036, .026), (.030, .021, .015)); L_, T_, C_ = [loc], [np.array(t)], [col]; o = len(loc)
    for cx, cy in ((1, 1), (1, -1), (-1, 1), (-1, -1)): a = np.arange(6) * np.pi / 3; L_.append(np.c_[cx * .0016 + .00085 * np.cos(a), cy * .0016 + .00085 * np.sin(a), np.full(6, .00212)]); T_.append(np.array([(0, k, k + 1) for k in range(1, 5)]) + o); C_.append(np.tile((.004, .003, .003), (6, 1))); o += 6
    for a in (np.pi / 4, -np.pi / 4): c, s = np.cos(a), np.sin(a); b = np.array([(-.0019, -.0003, .0021), (.0019, -.0003, .0021), (.0019, .0003, .0021), (-.0019, .0003, .0021), (-.0011, 0, .0026), (.0011, 0, .0026)]); L_.append(np.c_[b[:, 0] * c - b[:, 1] * s, b[:, 0] * s + b[:, 1] * c, b[:, 2]]); T_.append(np.array([(0, 1, 5), (0, 5, 4), (2, 3, 4), (2, 4, 5), (1, 2, 5), (3, 0, 4)]) + o); C_.append(np.tile((.17, .165, .15), (6, 1))); o += 6
    L_, T_, C_ = np.concatenate(L_), np.concatenate(T_), np.concatenate(C_); out, st, nr, ns, tri, K = [], [], [], [], [], []; rng = np.random.default_rng(6); k = 0; ring = np.arange(12) * np.pi / 6
    for piece, uv, dm in sp_:
        q = S.at(piece, np.asarray(uv) + .42 * dm * np.c_[np.cos(ring), np.sin(ring)]); c = S.at(piece, [uv]); tilt = rng.normal(0, .035, 3); turn = rng.uniform(0, 6.28); f = dm / .020; loose = .0016 if dm > .018 else .0004
        for j, (a, b) in enumerate(((out, nr), (st, ns))):
            z = unit(np.cross(q[j] - q[j].mean(0), np.roll(q[j], -1, 0) - q[j].mean(0)).sum(0)); z = unit(z * np.sign(z @ c[2 + j][0]) + tilt); x = unit(np.cross((0, 0, 1), z)); y = np.cross(z, x); x, y = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn); g_ = np.maximum(((q[j] - c[j][0]) @ z), 0).mean(); v = c[j][0] + z * (g_ + loose) + f * (L_[:, :1] * x + L_[:, 1:2] * y) + L_[:, 2:] * z * (.6 + .4 * f); a.append(v); b.append(kit.vertex_normals(v, T_))
        tri.append(T_ + k); k += len(L_); K.append(C_ * rng.uniform(.8, 1.15))
    os.makedirs(HERE + "/cache/final", exist_ok=True); f = lambda a: np.concatenate(a).astype(np.float32); np.savez(HERE + "/cache/final/jacket_buttons.npz", co=f(out), stand=f(st), nrm=f(nr), nrm_stand=f(ns), tris=np.concatenate(tri).astype(np.int32), col=f(K), color=np.array((.040, .029, .021)), rough=.38, metal=0., kind="hard"); print("  %d buttons, %d triangles" % (len(sp_), sum(len(x) for x in tri)))
# ---------------------------------------------------------------- simulation
BOX = dict(h=.0060, rc=.003, lo=[-.66, -.40, .74], hi=[.66, .26, 1.70]); KW = dict(damping=4, thickness=.0045, friction=.30, self_dist=.0052, max_push=.003, gravity=9.81)
def layer(files, key):
    """points and triangles of the newest state of another garment that has this pose"""
    for f in files:
        if os.path.exists(HERE + "/cache/%s.npz" % f):
            q = np.load(HERE + "/cache/%s.npz" % f)
            if key in q: return q[key].astype(float), q["tris"]
    print("  no %s in the pose %s yet" % (files[0], key))
class Worn(Wear):
    """the jacket on him, starting in the standing pose. Body panels follow the trunk, sleeves the arms; the upper button holds the fronts together"""
    def __init__(self, d, man, P, turn=None): Wear.__init__(self, d, man, P, BOX); self.turn = dict(turn or {}); self.W = self.follow(d.x, P)
    def follow(self, x, P):
        g, man = self.d.g, self.man; arm = man.W[:, [i for i, n in enumerate(NAMES) if ("Arm" in n or "Hand" in n)]].sum(1) > .5; y = man.at(P); W = np.zeros((g.nw, man.W.shape[1])); k = np.zeros(g.nw); sl_ = np.array([n[:6] == "sleeve" for n in g.names])[g.pid]
        for a in (False, True):
            i = np.unique(g.wid[sl_ == a]); t = man.t[(arm[man.t] == a).all(1)]; f, b, _ = kit.BVH(y, t).closest(x[i]); w = np.einsum("nk,nkb->nb", b, man.W[t[f]]); W[i] += w; k[i] += 1
        W /= k[:, None]; e = np.concatenate([self.d.T[:, [0, 1]], self.d.T[:, [1, 2]], self.d.T[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (g.nw, g.nw)); A.data[:] = 1; A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(int(20 * (.011 / g.h) ** 1.5)): W = .5 * W + .5 * (A @ W)
        return W / W.sum(1, keepdims=True)
    def over(self, key):
        """from here on the trousers lie under the skirt (key = co or stand, the pose he is in): a solid hoop round them at every height, for the stiff skirt spans the hollows behind and between the legs"""
        man, P = self.man, self.P; co, t = man.at(P), man.t; q = layer(("trousers", "trousers_a"), key)
        if q is not None:
            x, zs, th, R = q[0], np.linspace(.77, 1.05, 29), np.linspace(0, 2 * np.pi, 121)[:-1], []
            for z in zs: h = x[np.abs(x[:, 2] - z) < .006][:, :2] - (0, -.03); e = ConvexHull(h).equations; R.append(1 / np.maximum(np.c_[np.cos(th), np.sin(th)] @ (e[:, :2] / -e[:, 2:]).T, 1e-9).max(1))
            R = gaussian_filter1d(gaussian_filter1d(np.array(R), 1.5, axis=1, mode="wrap"), 1.2, axis=0, mode="nearest"); R[-3:] -= np.array([.003, .007, .012])[:, None]; n = len(th); v = np.concatenate([np.c_[(R[i] * np.cos(th)), R[i] * np.sin(th) - .03, np.full(n, z)] for i, z in enumerate(zs)] + [[(0, -.03, zs[0]), (0, -.03, zs[-1])]]); k = np.arange(n); k1 = np.roll(k, -1); f = [np.c_[k1, k, 0 * k + n * len(zs)], np.c_[k, k1, 0 * k + n * len(zs) + 1] + (n * (len(zs) - 1), n * (len(zs) - 1), 0)] + [w for i in range(len(zs) - 1) for w in (np.c_[k, k1, k1 + n] + i * n, np.c_[k, k1 + n, k + n] + i * n)]; t = np.concatenate([t, np.concatenate(f) + len(co)]).astype(np.int32); co = np.concatenate([co, v])
        self.sdf = kit.SDF(co, t, **self.kw); self.d.clear(self.sdf, .0042, 14); return self
    hung = None
    def hang(self, x, k=260.):
        """the pads, the canvas and the collar carry it: shoulders, upper back and the back of the neck keep the built shape x (points in the pose P0 it was built in)"""
        g = self.d.g; z = g.welded(g.goal0 if hasattr(g, "goal0") else g.goal)[:, 2]; bd = np.zeros(g.nw, bool); bd[g.wid[~np.char.startswith(np.array(g.names)[g.pid], "sleeve")]] = True; i = np.nonzero(bd & (z > 1.425))[0]; self.hung = (i, x[i].copy(), self.W[i], self.P, k * ss((z[i] - 1.425) / .09)); return self
    def pins(self):
        if self.hung is None: return {}
        i, x, W, P0, k = self.hung; t = self.man.carry(x, W, P0, self.P); return dict(pins=i, a=t, b=t, k=k)
    limbs = None
    def apart(self, last=False):
        """under the arms the panel stays on the side of the trunk and the sleeve on the side of the arm; last = only in the narrow gap itself, both clear of his skin, every push spread over its neighbours"""
        g, d, man = self.d.g, self.d, self.man
        if self.limbs is None or self.limbs[0] is not self.P:
            y = man.bare(self.P); arm = man.W[:, [i for i, n in enumerate(NAMES) if ("Arm" in n or "Hand" in n)]].sum(1) > .5; self.limbs = (self.P, y, [kit.BVH(y, man.t[(arm[man.t] == a).all(1)]) for a in (False, True)])
        if not hasattr(self, "sort"): sl_ = np.array([n[:6] == "sleeve" for n in g.names])[g.pid]; a = np.zeros(g.nw, bool); b = a.copy(); a[g.wid[sl_]] = True; b[g.wid[~sl_]] = True; x0 = self.d.x; e = np.nonzero(a & b)[0]; self.sort = (np.nonzero(a & ~b)[0], np.nonzero(b & ~a)[0], e)
        _, y, (T_, A_) = self.limbs; x = d.x; sm = cKDTree(x[self.sort[2]]); D = np.zeros_like(x)
        for i, sg in zip(self.sort[:2], (1, -1)):
            i = i[(x[i, 2] < 1.42) & (x[i, 2] > .9)]; f, b, dt = T_.closest(x[i]); ct = np.einsum("nk,nkc->nc", b, y[T_.tris[f]]); f, b, da = A_.closest(x[i]); ca = np.einsum("nk,nkc->nc", b, y[A_.tris[f]]); gap = np.linalg.norm(ca - ct, axis=1); k = (gap < .075) & (dt + da < gap * 1.25 + .004) & ((gap < .040) & (x[i, 2] < 1.345) & (x[i, 2] > 1.20) if last else True); i, ct, ca, gap = i[k], ct[k], ca[k], gap[k]
            if not len(i): continue
            ax = (ca - ct) / np.maximum(gap, 1e-6)[:, None]; t = ((x[i] - ct) * ax).sum(1); want = np.clip(gap * .5 + sg * np.minimum(gap * .17, .0042), 0, None); o = np.maximum((want - t) * sg, 0) - (np.maximum((t - gap + .0045) if sg > 0 else (.0055 - t), 0) if last else 0); D[i] += ax * (np.clip(o, -.006, .006) * sg * ss(sm.query(x[i])[0] / (.008 if last else .018)))[:, None]
        if last:
            if not hasattr(self, "L"): self.L = Clay(x, d.T).L
            D = .4 * D + .6 * (self.L @ D)
        x += D
        return self
    def settle(self, n, frames=6, **kw):
        for _ in range(n): self.apart(); self.d.run(frames, self.sdf, **self.pins(), **kw)
        for _ in range(8): self.apart(True)
        return self
    def to(self, turns, steps, frames, **kw):
        """as in tailor.Wear, with the panels and sleeves sorted at every step"""
        keys = set(turns) | set(self.turn); a0 = {k: self.turn.get(k, (turns.get(k, (None, 0))[0], 0)) for k in keys}; a1 = {k: turns.get(k, (a0[k][0], 0)) for k in keys}; t = time.time()
        for s in range(1, steps + 1):
            f = s / steps; P1 = pose(**{k: rot(a0[k][0] if a0[k][1] else a1[k][0], a0[k][1] * (1 - f) + a1[k][1] * f) for k in keys}); self.d.x[:] = self.man.carry(self.d.x, self.W, self.P, P1); self.d.v[:] = 0; self.P = P1; self.sdf = self.field(P1); self.d.clear(self.sdf, .0012, 12); self.apart(); self.d.run(frames - 1, self.sdf, **self.pins(), **kw); self.apart(); self.d.run(1, self.sdf, **self.pins(), **kw)
        self.turn = {k: v for k, v in a1.items() if v[1]}; self.d.t = time.time() - t; return self
def find(g, piece, q): k = np.nonzero(g.pid == g.names.index(piece))[0]; return int(g.wid[k[np.argmin(np.linalg.norm(g.uv[k] - q, axis=1))]])
def buttoned(d): g = d.g; q = [(a * .0052 / np.hypot(a, b) * r if a or b else 0., BUTTON + (b * .0052 / np.hypot(a, b) * r if a or b else 0.)) for a in (-1, 0, 1) for b in (-1, 0, 1) for r in (1., 1.8)]; d.pairs = np.unique([[find(g, "front_l", p), find(g, "front_r", p)] for p in q], axis=0).astype(np.int32); d.pr = np.full(len(d.pairs), .0052); d.pk = np.full(len(d.pairs), 900.); return d
def built(g, d, more=0.): d.rest = kit.bend_angles(d.B, g.welded(g.goal)) + more; return d
def keep(path, **kw): kw["g"].place = {}; pickle.dump(kw, open(path, "wb"))
def back(path): return pickle.load(open(path, "rb"))
STEPS = ("cut", "sew", "wear", "turn", "fine", "join")
if __name__ == "__main__":
    t0 = time.time(); man = Man(boots=0); todo = [a for a in sys.argv[1:] if a in STEPS] or STEPS; ST = HERE + "/cache/jacket_state_%s.pkl"; PS = stance.pose(); TS = stance.turns(); os.makedirs(TRY, exist_ok=True)
    if "cut" in todo: Q = cut(man); pickle.dump(Q, open(ST % "cut", "wb"))
    if "sew" in todo:
        Q = back(ST % "cut"); g = make(.0104, Q); g.roll = Q["roll"]; gap = np.linalg.norm(g.goal[g.pairs[:, 0]] - g.goal[g.pairs[:, 1]], axis=1); print("  %d points, seams meet within %.1f mm, %d triangles out of square" % (g.nw, gap.max() * 1e3, (np.abs(g.sheared - 1).max(1) > .15).sum())); x = g.welded(g.goal); np.savez(TRY + "goal.npz", co=x, tris=g.wid[g.tri]); d = buttoned(built(g, Drape(g, True, x))); wr = Worn(d, man, PS, TS).hang(x); wr.over("stand").settle(3, 6, **dict(KW, gravity=3)); wr.settle(8, 6, **KW); d.report("sewn", wr.sdf); keep(ST % "sew", g=g, d=d); np.savez(TRY + "sewn.npz", co=d.x, tris=d.T)
    if "wear" in todo:          # two days in it: arms bent and turned, slept in, and back into the stance
        q = back(ST % "sew"); g, d = q["g"], q["d"]; wr = Worn(d, man, PS, TS).hang(g.welded(g.goal)); kw = dict(KW, plastic=5, yield_angle=.16); fx = lambda a, b, tw, sp_: dict(TS, LeftForeArm=(TS["LeftForeArm"][0], a), RightForeArm=(TS["RightForeArm"][0], b), Spine1=((0, 0, 1), tw), Spine=((1, 0, 0), sp_)); wr.to(fx(84, 72, 7, 5), 8, 5, **kw); d.report("arms bent", wr.sdf); np.savez(TRY + "bent.npz", co=d.x, tris=d.T); wr.to(fx(40, 44, -7, 9), 5, 5, **kw); wr.to(TS, 5, 5, **dict(kw, plastic=1.5)); wr.over("stand").settle(8, 6, **KW); d.report("worn", wr.sdf); keep(ST % "wear", g=g, d=d); np.savez(TRY + "worn.npz", co=d.x, tris=d.T)
    if "turn" in todo:          # arms out into the A-pose
        q = back(ST % "wear"); g, d = q["g"], q["d"]; x = d.x.copy(); wr = Worn(d, man, PS, TS).hang(g.welded(g.goal)); wr.to({}, 9, 4, **KW); wr.over("co").settle(8, 6, **KW); d.report("A-pose", wr.sdf); keep(ST % "turn", g=g, d=d, stand=x); d.save(HERE + "/cache/jacket_a.npz", stand=x); np.savez(TRY + "turned.npz", co=d.x, tris=d.T); np.savez(TRY + "bodyA.npz", co=man.bare(pose()), tris=man.t)
    if "fine" in todo:          # half the mesh size, creases pressed in, then it hangs in both poses
        q = back(ST % "turn"); g, d, xs = q["g"], q["d"], q["stand"]; more = d.rest - kit.bend_angles(d.B, g.welded(g.goal)); g2 = pickle.loads(pickle.dumps(g)); xs = g2.subdivide(xs); xa = g.subdivide(d.x, more, d.B); more = g.fine_rest; g.fine_rest = None; X = g.welded(g.goal); n, eta = wrinkle(g, X); g.goal = (X + n * eta[:, None])[g.wid]; g.measure(); g.goal0 = X[g.wid]; X1 = g.welded(g.goal); print("  fine: %d points, creases mm %s" % (g.nw, np.percentile(eta * 1e3, [1, 25, 75, 99]).round(1))); kw = dict(KW, self_dist=.0036, stretch_iters=4, substeps=32); t = g.wid[g.tri]
        xs = xs + kit.vertex_normals(xs, t) * eta[:, None]; s_ = buttoned(built(g, Drape(g, True, xs), more)); wr = Worn(s_, man, PS, TS).hang(X1, 60.); wr.over("stand").settle(3, 5, **dict(kw, damping=8)); wr.settle(4, 5, **kw); s_.report("fine, standing", wr.sdf); np.savez(TRY + "fine_s.npz", co=s_.x, tris=t); keep(ST % "fine_s", g=g, d=s_, eta=eta, more=more, xa=xa)
        xa = xa + kit.vertex_normals(xa, t) * eta[:, None]; a = buttoned(built(g, Drape(g, True, xa), more)); wr = Worn(a, man, pose()); hs = wr.man.carry(X1, Worn(s_, man, PS, TS).W, PS, pose()); wr.hang(hs, 60.); wr.over("co").settle(3, 5, **dict(kw, damping=8)); wr.settle(3, 5, **kw); a.report("fine, A-pose", wr.sdf); np.savez(TRY + "fine_a.npz", co=a.x, tris=t); keep(ST % "fine", g=g, d=a, stand=s_.x)
    if "join" in todo:
        q = back(ST % "fine"); g, roll = q["g"], q["g"].roll; a, s = split_open(g, *(lap(g, lift_off(g, tidy(g, x), k)) for x, k in ((q["d"].x, "co"), (q["stand"], "stand")))); S = join(g, roll, a, s); more, kw = trimmings(S); hk, wd = handkerchief(S), wadding(g, S, a, s); sp_ = spots(g); buttons(S, sp_); [S.add(o) for o in more + hk + [wd]]; B0, t, n_, Lr, st = roll; rl = np.array([B0, B0 + t * Lr])
        for sd, sg in (("l", 1), ("r", -1)):
            kw.update({"roll|front_%s|0" % sd: rl * (sg, 1), "roll|lapel_%s|0" % sd: rl * (-sg, 1), "on_pocket_" + sd: "front_" + sd, "on_flap_" + sd: "front_" + sd}); bt = [u for p, u, dm in sp_ if p == "sleeve_top_" + sd]; kw.update({"hole|sleeve_top_%s|%d" % (sd, k): np.array([(u - .003 * sg, v), (u + .012 * sg, v)]) for k, (u, v) in enumerate(bt)})
        x = B0 + t * (st - .034); w_ = .0845 * .84; kw.update({"on_welt_l": "front_l", "hole|front_l|0": np.array([(-EDGE + .012, BUTTON), (-EDGE + .035, BUTTON)]), "hole|front_l|1": np.array([(.010, 1.025), (.033, 1.025)]), "hole|lapel_l|0": np.array([x - n_ * (w_ - .016) - t * .004, x - n_ * (w_ - .038) + t * .004]) * (-1, 1)})
        S.save(HERE + "/cache/jacket.npz", button_piece=np.array([p for p, _, _ in sp_]), button_uv=np.array([u for _, u, _ in sp_]), **kw); print("  jacket.npz: %d points, %d triangles, pieces %s" % (len(S.co), len(S.pt), S.names)); np.savez(TRY + "jacket_s.npz", co=S.stand, tris=S.wid[S.pt]); np.savez(TRY + "jacket_c.npz", co=S.co, tris=S.wid[S.pt])
    print("%s: %.1fs" % (" ".join(todo), time.time() - t0))
