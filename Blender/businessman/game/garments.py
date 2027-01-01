"""The businessman's clothes for the game: jacket with sleeves, handkerchief, shirt front, shirt collar, cuffs, tie, trousers, socks. Light meshes over the same pattern pieces as the sculpt, fitted to it by least squares (after ../../trucker/game/garments.py).
python garments.py mesh | caps | parts | tangents | bake [--res=4096] | measure          one step after the other; without a name: mesh, caps, parts, tangents (Blender), bake, measure
mesh   the fitted light meshes, whole                       -> cache/garments_fit.pkl
caps   (only together with mesh; fits the jacket again)   the sculpt's shoulders as they look with hanging arms, turned back into the A-pose -> cache/garments_caps.npz
parts  weights, what can be seen, inner sides, atlas        -> cache/garments.pkl (format: ../GAME.md)
bake   ../../textures/businessman/game/part/garments_Cloth_*.png  (needs cache/tangents_garments_t.npz from the step tangents; run both again after parts)
The pattern pieces are read from cache/<garment>.npz (edge|piece|name, or the outline itself between given corners), so nothing of the tailor's scripts has to run again.
Jacket, shirt collar, cuffs and tie are two layers in the sculpt: the inner one (lapel's face, facing, lining, collar's face ...) is fitted on the same light points as the outer one, drawn as seen from inside (u mirrored)."""
import os, sys, time, pickle, subprocess
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="2")))
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; sys.path[:0] = [HERE, ROOT, ROOT + "/kit"]
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.spatial import cKDTree
import tailor as TL
from tailor import *
from game_base import *
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = HERE + "/.."; CACHE = HERE + "/cache"; PART = ROOT + "/../textures/businessman/game/part"; TEX = ROOT + "/../textures/businessman"
tri_normals = lambda x, t: unit(kit.vertex_normals(x, t))
SIDE = dict(l="Left", r="Right"); TEXN = dict(jacket="Jacket", shirt="Shirt", tie="Tie", trousers="Trousers", socks="Socks"); ALLG = tuple(TEXN)
SIZE = dict(jacket=.0158, shirt=.0150, cuffs=.0110, tie=.0125, trousers=.0180)          # metres between two points
CAPS = CACHE + "/garments_caps.npz"
LEGS = ("front_l", "front_r", "back_l", "back_r"); JACKET = [n + s for s in ("_l", "_r") for n in ("front", "side", "back", "sleeve_top", "sleeve_under")] + ["undercollar"]
ROLL = (np.array([-.015675, 1.138544]), np.array([.092401, 1.528374]))          # the lapel's roll line on his left front
FACING = [(.0500, 1.135), (.0500, 1.130), (.0560, 1.000), (.0800, .930), (.1110, .822)]          # where the facing inside the front goes over into lining
_t = ROLL[1] - ROLL[0]; ROLL_L = np.linalg.norm(_t); ROLL_T = _t / ROLL_L; ROLL_N = np.array([ROLL_T[1], -ROLL_T[0]])
def roll(piece, q):
    """metres along the roll line from the button up, and across it: - is the lapel"""
    p = (np.asarray(q, float) * ((1, 1) if piece[-1] == "l" else (-1, 1))) - ROLL[0]; return p @ ROLL_T, p @ ROLL_N
def is_leaf(piece, q):
    """the lapel: what is turned over, so that its inner layer is the one that shows"""
    if not piece.startswith("front"): return np.full(len(q), piece == "undercollar")
    s, e = roll(piece, q); return (e < 0) & (s > .004)
CORNERS = dict(stand=[(-.4696, -.0007), (.0007, -.0007), (-.0070, .0358), (-.4619, .0358)], collar=[(-.4614, .0351), (-.0076, .0351), (-.0074, .1087), (-.4615, .1087)], band=[(.0081, -.0010), (.0081, .5790), (-.0081, .5790), (-.0081, -.0010)])          # pieces whose outline is known by its corners
BOXES = dict(cuff_l=[(-.1303, -.0011), (.1103, -.0011), (.1101, .0420), (-.1301, .0420)], cuff_r=[(-.1023, -.0011), (.1223, -.0011), (.1221, .0420), (-.1021, .0420)], blade=[(-.0462, .0760), (.0462, .0760), (.0179, .4421), (-.0179, .4421)], blade_back=[(-.0206, .0500), (.0206, .0500), (.0145, .3138), (-.0145, .3138)],
             knot=[(.0519, -.0169), (.0764, .0585), (-.0253, .0915), (-.0498, .0161)])          # pieces of which only a part, with straight edges, is made
EDGES = dict(stand=("neck", "end_l", "fold", "end_r"), collar=("fold", "end_l", "fall", "end_r"), band=("right", "top", "left", "low"), cuff_l=("bottom", "end", "top", "start"), cuff_r=("bottom", "end", "top", "start"), blade=("low", "right", "top", "left"), blade_back=("low", "right", "top", "left"), knot=("back_a", "top", "back_b", "bottom"))
def sewn(name):
    """which edges are sewn to which, as the tailor's scripts have it. The torn seam behind his left shoulder is closed here: the wadding lies over it"""
    if name == "trousers": return [("front_%s.%s" % (s, e), "back_%s.%s" % (s, e)) for s in "lr" for e in ("side", "inseam")] + [("front_l.rise", "front_r.rise"), ("back_l.rise", "back_r.rise"), ("band.start", "band.end")] + [(n + ".waist", "band.bottom_" + n) for n in LEGS]
    if name == "shirt": return [("front_l.cf", "front_r.cf"), ("stand.fold", "collar.fold")]
    o = []
    if name == "jacket":
        for s in "lr": f, b, d, u, v = ("%s_%s." % (k, s) for k in ("front", "back", "side", "sleeve_top", "sleeve_under")); o += [(f + "side", d + "front"), (d + "back", b + "side"), (f + "sh", b + "sh"), (f + "arm_a", u + "cap_a"), (f + "arm_b", v + "cap_b"), (d + "arm_s", v + "cap_s"), (b + "arm_c", v + "cap_c"), (b + "arm_d", u + "cap_d"), (b + "arm_e", u + "cap_e"), (b + "arm_f", u + "cap_f"), (u + "fore", v + "fore"), (u + "hind", v + "hind"), ("undercollar.neck_" + s, f + "neck"), ("undercollar.gorge_" + s, f + "gorge"), ("undercollar.neck_b" + s, b + "neck")]
        o.append(("back_l.cb", "back_r.cb"))
    return o
OPEN = dict(jacket=[(n, "hem") for n in JACKET[:-1]] + [("front_" + s, e) for s in "lr" for e in ("front_edge", "lapel", "top")] + [("back_l", "vent"), ("back_r", "vent_top"), ("back_r", "vent"), ("undercollar", "end_edge_l"), ("undercollar", "fall"), ("undercollar", "end_edge_r")],
            shirt=[("front_l", "cf_open"), ("front_r", "cf_open"), ("front_l", "neck"), ("front_r", "neck"), ("stand", "neck"), ("stand", "end_l"), ("stand", "end_r"), ("collar", "end_l"), ("collar", "fall"), ("collar", "end_r")], cuffs=[("cuff_" + s, e) for s in "lr" for e in ("bottom", "end", "start")],
            tie=[("blade", "right"), ("blade", "left"), ("blade_back", "right"), ("blade_back", "left"), ("band", "left"), ("band", "right")], trousers=[(n, "hem") for n in LEGS] + [("band", "top")])
CLOSE = dict(jacket=dict(lapel=.62, top=.62, front_edge=.62, fall=.72, end_edge_l=.6, end_edge_r=.6, vent=.8, gorge=.72, gorge_l=.72, gorge_r=.72), shirt=dict(cf_open=.7), cuffs=dict(bottom=.95))          # edges with more points than the rest
def inner_of(name, p):
    """names of the pieces that lie behind this one in the sculpt"""
    if name == "jacket": return ("lapel" + p[-2:], "lin_" + p) if p.startswith("front") else ("collar",) if p == "undercollar" else ("lin_" + p,)
    return dict(stand=("stand_out",), collar=("collar_in",), cuff_l=("cuff_in_l",), cuff_r=("cuff_in_r",), blade=("blade_in",), blade_back=("blade_back_in",), band=("band_in",)).get(p)

# ---------------------------------------------------------------- the sculpt, looked up by its pattern
def loop(co, t, uv, wid, ptri, pid):
    """one step of Loop subdivision, as in ../../drifter/surf.py: exactly what cloth_tex.py did to make cache/final"""
    def adj(t, n): e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A = A + A.T; b = A.copy(); b.data = (b.data == 1).astype(float); b.eliminate_zeros(); A.data[:] = 1; return A, b
    def cut(tri, n): e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1); k = e[:, 0].astype(np.int64) * n + e[:, 1]; u, i, inv = np.unique(k, return_index=True, return_inverse=True); m = len(tri); a, b, c = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]; return e[i], np.concatenate([np.c_[tri[:, 0], a, c], np.c_[a, tri[:, 1], b], np.c_[c, b, tri[:, 2]], np.c_[a, b, c]]).astype(np.int32)
    n, m = len(co), len(uv); eu, T = cut(t, n); eq, Q = cut(ptri, m); X = np.concatenate([co, (co[eu[:, 0]] + co[eu[:, 1]]) / 2]); U = np.concatenate([uv, (uv[eq[:, 0]] + uv[eq[:, 1]]) / 2]); W = np.empty(len(U), np.int64); W[Q.ravel()] = T.ravel(); I = np.concatenate([pid, pid[eq[:, 0]]])
    A, B = adj(T, len(X)); nb = np.asarray(B.sum(1)).ravel(); D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; E = sp.diags(1 / np.maximum(nb, 1)) @ B; w = np.where(nb > 0, np.where(np.arange(len(X)) < n, .5, 0), .75)[:, None]; Y = np.where((nb > 0)[:, None], E @ X, D @ X); return X + w * (Y - X), T, U, W, Q, I
class Sculpt:
    """the finished part: welded cloth, pattern places (metres) and where each lies on its own texture (own)"""
    def __init__(self, name, caps=True):
        self.name = name
        if name == "socks": self.socks(); return
        q = np.load(ROOT + "/cache/%s.npz" % name); self.q = q; self.names = [str(n) for n in q["names"]]; self.co, self.t, self.uv, self.wid, self.pt, self.pid = loop(q["co"].astype(float), q["tris"], q["uv"].astype(float), q["wid"], q["ptri"], q["pid"]); f = np.load(ROOT + "/cache/final/%s_cloth.npz" % name); m = len(self.uv); self.own = f["uv"][:m].astype(float)
        assert len(f["co"]) == (1 if name in ("jacket", "tie") else 2) * m and np.abs(f["co"][:m] - self.co[self.wid]).max() < 1e-4, "cache/%s.npz is not what cache/final was made of" % name
        self.co = np.zeros_like(self.co); self.co[self.wid] = f["co"][:m]
        if name == "jacket":
            if caps and os.path.exists(CAPS): q = np.load(CAPS); self.co[q["i"]] += q["d"]
            self.unfold()
        self.ready()
    def unfold(self, wide=.036, soft=.020, rounds=420):
        """at both back armpits the sculpt's cloth lies folded over in the A-pose and would tear open when an arm moves: smoothed flat there, in all layers. calm: how much, per point, for the bake"""
        m = np.isin(self.pid[self.pt[:, 0]], [self.names.index(n) for n in JACKET]); t = self.t[m]; n = len(self.co); L = lambda t: (lambda A: sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A)(adjacency(t, n)); D = L(t); fn = unit(np.cross(self.co[t[:, 1]] - self.co[t[:, 0]], self.co[t[:, 2]] - self.co[t[:, 0]])); k = tri_normals(self.co, self.t)
        for _ in range(60): k = .5 * k + .5 * (D @ k)
        bad = ((fn * unit(k)[t[:, 0]]).sum(1) < -.05) & np.isin(self.pid[self.pt[m][:, 0]], [self.names.index(a + b) for a in ("back", "side") for b in ("_l", "_r")]); self.calm = ss((wide - cKDTree(self.co[t[bad]].mean(1)).query(self.co)[0]) / soft); i = np.nonzero(self.calm > 0)[0]; A = L(self.t)[i]; w = .5 * self.calm[i][:, None]
        for _ in range(rounds): self.co[i] += w * (A @ self.co - self.co[i])
    def socks(self):
        """each leg is a grid, 130 round and 241 up; its pattern is its own texture in metres"""
        f = np.load(ROOT + "/cache/final/socks_cloth.npz"); self.names = ["sock_l", "sock_r"]; self.own = f["uv"].astype(float); m = len(self.own) // 2; self.pid = np.repeat([0, 1], m); self.pt = self.t = f["tris"].astype(np.int32); self.co = f["co"].astype(float); self.wid = np.arange(2 * m); self.uv = self.own * (.33, .47) - (0, .24) * (self.pid[:, None] == 0); self.ready(); self.n = unit(f["nrm"].astype(float))
    def ready(self):
        self.n = tri_normals(self.co, self.t); self.B = {}; a = []          # pattern -> own texture, per piece: q @ M.T + o
        for i in range(len(self.names)): k = self.pid == i; s = np.linalg.lstsq(np.c_[self.uv[k], np.ones(k.sum())], self.own[k], rcond=None)[0].T; assert np.abs(self.uv[k] @ s[:, :2].T + s[:, 2] - self.own[k]).max() < 1e-4; a.append(s)
        self.M = np.array(a)
    def edge(self, piece, e): return self.q["uv"][self.q["edge|%s|%s" % (piece, e)]].astype(float)
    def edges(self, piece): return [k.split("|")[2] for k in self.q.files if k.startswith("edge|%s|" % piece)]
    def outline(self, piece):
        """[(name, points)] counter-clockwise"""
        if piece in BOXES: c = [np.array(p) for p in BOXES[piece]]; return [(n, np.stack([a, b])) for n, a, b in zip(EDGES[piece], c, c[1:] + c[:1])]
        if piece not in CORNERS or self.name == "trousers": return [(e, self.edge(piece, e)) for e in self.edges(piece)]
        q = self.q; t = q["ptri"][q["pid"][q["ptri"][:, 0]] == self.names.index(piece)]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); _, inv, c = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); nx = dict(e[c[inv.reshape(-1)] == 1].tolist()); l = [next(iter(nx))]
        while nx[l[-1]] != l[0]: l.append(nx[l[-1]])
        u = q["uv"][l].astype(float); i = [int(np.argmin(np.linalg.norm(u - p, axis=1))) for p in CORNERS[piece]]; return [(n, np.take(u, range(a, b + 1 if b > a else b + 1 + len(u)), 0, mode="wrap")) for n, a, b in zip(EDGES[piece], i, i[1:] + i[:1])]
    def locate(self, piece, q):
        i = self.names.index(piece)
        if piece not in self.B: f = np.nonzero(self.pid[self.pt[:, 0]] == i)[0]; self.B[piece] = (f, kit.BVH(np.c_[self.uv, np.zeros(len(self.uv))], self.pt[f]))
        f, b = self.B[piece]; t, w, d = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w, d
    def near(self, pieces, q):
        """of several pieces that share a pattern the one that has this place: (triangle, weights, which piece)"""
        L = [self.locate(p, q) for p in pieces]; k = np.argmin(np.stack([l[2] - (1e-5 if i == 0 else 0) for i, l in enumerate(L)]), 0); i = np.arange(len(q)); return np.stack([l[0] for l in L])[k, i], np.stack([l[1] for l in L])[k, i], k
    def at(self, piece, q): t, w, _ = self.near((piece,) if isinstance(piece, str) else piece, np.asarray(q, float)); return np.einsum("nk,nkj->nj", w, self.co[self.t[t]]), unit(np.einsum("nk,nkj->nj", w, self.n[self.t[t]]))
# ---------------------------------------------------------------- light pattern pieces
def collar_fold(S, piece="undercollar"):
    """the line on the pattern along which the jacket's collar is folded: there half of the turn from stand to fall is done"""
    nk = np.concatenate([S.edge(piece, e) for e in ("neck_l", "neck_bl", "neck_br", "neck_r")]); nk = nk[np.argsort(nk[:, 0])]; fa = S.edge(piece, "fall"); fa = fa[np.argsort(fa[:, 0])]; o = []
    for s in np.linspace(.03, .97, 48):
        a, b = (np.array([np.interp(s, np.linspace(0, 1, len(p)), p[:, k]) for k in (0, 1)]) for p in (nk, fa)); q = a + (b - a) * np.linspace(.06, .9, 120)[:, None]; n = S.at(piece, q)[1]; c = np.r_[0, np.cumsum(np.arccos(np.clip((n[1:] * n[:-1]).sum(1), -1, 1)))]; w = np.abs(np.interp(np.arange(120) + 8, np.arange(120), c) - np.interp(np.arange(120) - 8, np.arange(120), c)); o.append(q[np.argmax(w)])
    o = np.array(o); f = np.polynomial.Polynomial.fit(o[:, 0], o[:, 1], 6); return np.c_[o[:, 0], f(o[:, 0])]
def lines(name, S, h):
    """rows of points along everything that folds: lapels, collar, pressed creases; and where the facing ends"""
    L = {}; bes = lambda p, e: p + np.c_[-np.gradient(p[:, 1]), np.gradient(p[:, 0])] / np.linalg.norm(np.gradient(p, axis=0), axis=1, keepdims=True) * e
    if name == "jacket":
        s = np.arange(.030, ROLL_L - .006, h * .62); r = .0062 + (.0025 - .0062) * ss(s / ROLL_L / .75); w = np.pi * r / 2 + .0016; f = [ROLL[0] + ROLL_T * s[:, None] + ROLL_N * (k * w)[:, None] for k in (-1, 0, 1)]; f.append(resample(np.array(FACING), 20)[1:-1]); L = dict(front_l=f, front_r=[p * (-1, 1) for p in f]); c = collar_fold(S); c = resample(c, int(arclen(c)[-1] / (h * .62))); L["undercollar"] = [c, bes(c, .0062), bes(c, -.0062)]
    if name == "trousers": L = {n: [resample(S.q["crease|%s|0" % n].astype(float), 66)[1:-1]] for n in LEGS}
    if name == "shirt": L = {n: [np.c_[np.arange(-.460, -.010, .0098), np.full(46, v)] for v in vs] for n, vs in dict(stand=(.0305,), collar=(.0405, .0480)).items()}
    return L
def pattern(name, S, h, names):
    """the garment as a light mesh on the same pattern"""
    g = Garment(h); flat = lambda q: np.c_[q, 0 * q[:, 0]]; g.dense = {(n, e): k for n in names for e, k in CLOSE.get(name, {}).items()}
    for n in names: p = g.add(Piece(n, S.outline(n), {}), flat); p.h = FINE.get(n, h)
    for a, b in sewn(name): g.sew(a, b)
    TL.ROWS.clear(); TL.LINES.clear(); TL.LINES.update(lines(name, S, h)); g.build(); TL.LINES.clear(); return g
FINE = dict(stand=.0118, collar=.0118, undercollar=.0125, knot=.0088, band=.0120, blade_back=.0140)
# ---------------------------------------------------------------- light meshes
class Coarse:
    """fits a light pattern to the sculpt: x the outer layer, xi the inner one on the same points"""
    def __init__(self, g, name, S, pin=(), inside=False, quiet=False):
        self.g, self.name, self.S = g, name, S; self.B = {}; self.t = g.wid[g.tri].astype(np.int32); Adj = adjacency(self.t, g.nw); L = sp.eye(g.nw) - sp.diags(1 / np.maximum(np.asarray(Adj.sum(1)).ravel(), 1)) @ Adj; self.LL = L.T @ L; kind = "jacket" if name == "jacket" else name
        self.x, e = self.fit([(p, (p,), 1) for p in g.names], pin); self.n = tri_normals(self.x, self.t); self.xi = None
        if inside:
            m = [(p, inner_of(kind, p), -1) for p in g.names if inner_of(kind, p)]; y, ei = self.fit(m, [q for q in pin if inner_of(kind, q[0])]); self.xi = self.x.copy(); k = np.unique(g.wid[np.isin(g.pid, [g.names.index(p) for p, _, _ in m])]); self.xi[k] = y[k]
        if not quiet: print("  %-10s %5d triangles, off the sculpt by %.1f mm on average, %.1f at the 99th percentile" % (name, len(g.tri), e.mean() * 1e3, np.percentile(e, 99) * 1e3), flush=True)
    def fit(self, what, pin):
        g, S = self.g, self.S; R, C, V, F = [], [], [], []; k = 0
        for p, src, sg in what:
            m = np.nonzero(np.isin(S.pid, [S.names.index(s) for s in src]))[0]; u = S.uv[m] * (sg, 1); t, w, d = self.loc(p, u); ok = d < .0005; m, t, w = m[ok], t[ok], w[ok]; R.append(np.repeat(np.arange(len(m)), 3) + k); C.append(g.wid[g.tri[t]].ravel()); V.append(w.ravel()); F.append(S.co[S.wid[m]]); k += len(m)          # of the sculpt only what the light piece covers
        F = np.concatenate(F); A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (len(F), g.nw)); N = A.T @ A; s = N.diagonal()[N.diagonal() > 0].mean(); M = (N + .008 * s * self.LL + 1e-7 * s * sp.eye(g.nw)).tocsc(); b = A.T @ F; x = np.zeros((g.nw, 3)); free = np.ones(g.nw, bool); src = {p: (q, sg) for p, q, sg in what}
        for p, e in pin: i = g.eid(p, e); q, sg = src[p]; x[g.wid[i]] = S.at(q, g.uv[i] * (sg, 1))[0]; free[g.wid[i]] = False          # open edges lie exactly on the sculpt's
        f = sl.splu(M[free][:, free].tocsc()); r = (b - M[:, ~free] @ x[~free])[free]; x[free] = np.stack([f.solve(r[:, k]) for k in range(3)], 1); return x, np.linalg.norm(A @ x - F, axis=1)
    def loc(self, piece, q):
        g = self.g
        if piece not in self.B: f = np.nonzero(g.pid[g.tri[:, 0]] == g.names.index(piece))[0]; self.B[piece] = (f, kit.BVH(np.c_[g.uv, np.zeros(len(g.uv))], g.tri[f]))
        f, b = self.B[piece]; t, w, d = b.closest(np.c_[q, np.zeros(len(q))]); return f[t], w, d
def split(g, X, u, cut, mid):
    """cuts the chosen sides u[cut] of a garment's triangles at their middles, which come to lie at mid"""
    t = g.tri; n = len(g.uv); m = len(t); e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); inv = np.unique(e, axis=0, return_inverse=True)[1].reshape(3, m).T; k = np.full(len(u), -1); k[cut] = np.arange(cut.sum()) + n; q = u[cut]
    g.uv = np.concatenate([g.uv, (g.uv[q[:, 0]] + g.uv[q[:, 1]]) / 2]); g.pid = np.concatenate([g.pid, g.pid[q[:, 0]]]); g.wid = np.concatenate([g.wid, g.nw + np.arange(len(q))]); g.nw += len(q); X = np.concatenate([X, mid]); o = []
    for f, w in zip(t, k[inv]):
        c = (w >= 0).sum()
        if c == 0: o.append(f); continue
        r = int(np.argmax(w >= 0)) if c == 1 else (int(np.argmin(w >= 0)) + 1) % 3 if c == 2 else 0; a, b, d = np.roll(f, -r); p, q_, z = np.roll(w, -r)
        if c == 1: o += [(a, p, d), (p, b, d)]
        elif c == 2: o += [(p, b, q_)] + ([(a, p, q_), (a, q_, d)] if np.linalg.norm(X[a] - X[q_]) < np.linalg.norm(X[p] - X[d]) else [(a, p, d), (p, q_, d)])
        else: o += [(a, p, z), (p, b, q_), (z, q_, d), (p, q_, z)]
    g.tri = np.array(o, np.int32); return X
def bend_finer(g, C, tol, least, rounds=3, where=None):
    """splits the sides of a light mesh that cut a fold short by more than tol, until none is left or they are shorter than least. The two sides of a seam are never split: they stay equal"""
    S = C.S; X = C.x[g.wid]
    for _ in range(rounds):
        t = g.tri; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, cnt = np.unique(e, axis=0, return_counts=True); m = (g.uv[u[:, 0]] + g.uv[u[:, 1]]) / 2; q = np.zeros((len(u), 3))
        for i, n in enumerate(g.names):
            k = g.pid[u[:, 0]] == i
            if k.any(): q[k] = S.at(n, m[k])[0]
        off = np.linalg.norm(q - (X[u[:, 0]] + X[u[:, 1]]) / 2, axis=1); cut = (cnt == 2) & (off > tol) & (np.linalg.norm(X[u[:, 0]] - X[u[:, 1]], axis=1) > least)
        if where is not None: cut &= where(np.array(g.names)[g.pid[u[:, 0]]], m, q)
        if not cut.any(): break
        X = split(g, X, u, cut, q[cut])
def along(g, C, rounds=14):
    """turns the side two triangles share the other way where they then lie along a fold instead of across it"""
    S = C.S; X, U = C.x[g.wid], g.uv; pc = g.pid; tot = 0; way = [0]; x2 = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    def cost(T):
        n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); m = U[T].mean(1); q, k = np.zeros((len(T), 3)), np.zeros((len(T), 3)); w = pc[T[:, 0]]
        for i, nm in enumerate(g.names):
            if (w == i).any(): q[w == i], k[w == i] = S.at(nm, m[w == i])
        A = x2(U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]) / 2; e = np.max([np.linalg.norm(X[T[:, i]] - X[T[:, i - 1]], axis=1) for i in range(3)], 0); a3 = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1); off = ((X[T].mean(1) - q) * k).sum(1); c = (n * k).sum(1); way[0] = way[0] or np.sign(np.median(c)); return A, 1 - way[0] * c + .25 * (off / .003) ** 2, np.maximum(e ** 2 / np.maximum(a3, 1e-12) / 3.5 - 1, 0) ** 2
    for r in range(rounds):
        t = g.tri; m = len(t); h = np.concatenate([np.c_[t[:, [k, (k + 1) % 3]], t[:, (k + 2) % 3], np.arange(m)] for k in range(3)]).astype(np.int64); n = len(U); lo, hi = h[:, :2].min(1), h[:, :2].max(1); key = lo * n + hi; o = np.argsort(key, kind="stable"); k = key[o]; i = np.nonzero(k[1:] == k[:-1])[0]; f, b = h[o[i]], h[o[i + 1]]; a_, b_, c_, d_ = f[:, 0], f[:, 1], f[:, 2], b[:, 2]
        A, E, H = cost(t); N1, N2 = np.c_[a_, d_, c_], np.c_[d_, b_, c_]; A1, E1, H1 = cost(N1); A2, E2, H2 = cost(N2); s0 = np.sign(A[f[:, 3]]); ok = (A1 * s0 > 1e-9) & (A2 * s0 > 1e-9); A = np.abs(A); q = A[f[:, 3]] + A[b[:, 3]]; old = A[f[:, 3]] * E[f[:, 3]] + A[b[:, 3]] * E[b[:, 3]] + .06 * q * (H[f[:, 3]] + H[b[:, 3]]); new = np.abs(A1) * E1 + np.abs(A2) * E2 + .06 * q * (H1 + H2); gain = np.where(ok, old - new, 0) / q; used = np.zeros(m, bool); t = t.copy(); c = 0
        for j in np.argsort(-gain):
            if gain[j] < .002: break
            u, v = f[j, 3], b[j, 3]
            if used[u] or used[v]: continue
            used[u] = used[v] = True; t[u], t[v] = N1[j], N2[j]; c += 1
        g.tri = t.astype(np.int32); tot += c
        if c == 0: break
    print("  %s: %d sides turned to follow the folds" % (C.name, tot), flush=True)
def finer_jacket(n, m, q):
    """folds that are worth splitting for: everywhere but under the lapel and the collar"""
    o = np.ones(len(n), bool)
    for p in ("front_l", "front_r"): k = n == p; s, e = roll(p, m[k]); o[k] = ~((s > .05) & (e > .022) & (e < .070))
    return o
PIECES = dict(jacket=JACKET, shirt=["front_l", "front_r", "stand", "collar"], cuffs=["cuff_l", "cuff_r"], tie=["blade", "blade_back", "knot", "band"], trousers=list(LEGS) + ["band"])
def mesh(only=None):
    f_ = CACHE + "/garments_fit.pkl"; out = pickle.load(open(f_, "rb")) if only and os.path.exists(f_) else {}; os.makedirs(CACHE, exist_ok=True)
    for nm in only or PIECES:
        S = Sculpt("shirt" if nm == "cuffs" else nm); g = pattern(nm, S, SIZE[nm], PIECES[nm]); pin = OPEN[nm]; fit = lambda **k: Coarse(g, nm, S, pin, **k); C = fit(quiet=True)
        if nm == "trousers": bend_finer(g, C, .0019, .0100, 2, lambda n, m, q: (n != "band") & (q[:, 2] < .95)); C = fit(quiet=True)
        if nm == "jacket": bend_finer(g, C, .0018, .0095, 2, finer_jacket); C = fit(quiet=True)
        if nm in ("tie", "shirt"): bend_finer(g, C, .0012, .0070, 1, lambda n, m, q: np.isin(n, ("knot", "blade", "front_l", "front_r")) & (np.abs(q[:, 0]) < .09)); C = fit(quiet=True)
        for k in range(2): along(g, C); C = fit(inside=k == 1 and nm not in ("trousers",))
        f = np.cross(C.x[C.t[:, 1]] - C.x[C.t[:, 0]], C.x[C.t[:, 2]] - C.x[C.t[:, 0]]); q = np.zeros((len(C.t), 3)); c = g.uv[g.tri].mean(1); pc = g.pid[g.tri[:, 0]]
        for i, n in enumerate(g.names): q[pc == i] = S.at(n, c[pc == i])[1]
        print("  %s: %d faces look the wrong way, smallest %.2f cm2; per piece %s" % (nm, ((f * q).sum(1) < 0).sum(), np.linalg.norm(f, axis=1).min() / 2 * 1e4, " ".join("%s %d" % (n, (pc == i).sum()) for i, n in enumerate(g.names)))); d = dict(name=S_NAME.get(nm, nm), names=g.names, uv=g.uv, tri=g.tri, pid=g.pid, wid=g.wid, nw=g.nw, x=C.x, n=C.n, t=C.t, xi=C.xi, key=nm, edges={(p, e): g.eid(p, e) for p in g.names for e in g.P[p].eidx})
        if C.xi is not None:          # which piece of the sculpt lies behind each triangle
            b = np.array([""] * len(g.tri), dtype="<U24")
            for i, n in enumerate(g.names):
                s = inner_of(nm, n)
                if s: k = pc == i; b[k] = np.array(s)[S.near(s, c[k] * (-1, 1))[2]]
            d["behind"] = b
        out[nm] = d
    pickle.dump(out, open(f_, "wb"))
S_NAME = dict(cuffs="shirt")

if __name__ == "__main__":
    kw = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a[:2] == "--"); do = [a for a in sys.argv[1:] if a[:2] != "--"] or ["mesh", "caps", "parts", "tangents", "bake", "measure"]; t0 = time.time()
    if "caps" in do and os.path.exists(CAPS): os.remove(CAPS)          # they are worked out from the plain fit
    if "mesh" in do: mesh(kw["only"].split("+") if "only" in kw else None); print("mesh %.1fs" % (time.time() - t0), flush=True)
    if "caps" in do:
        import garments_parts as GP
        GP.caps(); print("caps %.1fs" % (time.time() - t0), flush=True); mesh(["jacket"])
    if {"parts", "tangents", "bake", "measure"} & set(do):
        import garments_parts as GP
        if "parts" in do: GP.parts(); print("parts %.1fs" % (time.time() - t0), flush=True)
        if "tangents" in do: GP.tangents(); print("tangents %.1fs" % (time.time() - t0), flush=True)
        if "bake" in do: GP.bake(int(kw.get("res", 4096))); print("bake %.1fs" % (time.time() - t0), flush=True)
        if "measure" in do: GP.measure()
