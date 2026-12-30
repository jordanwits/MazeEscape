"""A small tailor's shop: flat pattern pieces (metres), seams, sewing, draping and wearing-in.

Pieces are drawn as seen from OUTSIDE the garment, outline counter-clockwise, v up. With that rule two edges that are
sewn together always run in opposite directions. Pattern coordinates later become the UVs, so cloth texture never stretches."""
import os, sys, time
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit
from sculpt import ss, noise3

THREADS = 5

def line(*p): return np.array(p, float)
def spline(*p, n=48):
    p = np.array(p, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return CubicSpline(l, p)(np.linspace(0, l[-1], n))
def arclen(p): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
def resample(p, n):
    l = arclen(p); t = np.linspace(0, l[-1], n + 1); return np.stack([np.interp(t, l, p[:, k]) for k in range(p.shape[1])], 1)
def inside(poly, q):
    a = poly; b = np.roll(poly, -1, 0); r = np.zeros(len(q), bool)
    for i in range(0, len(q), 4096):
        x, y = q[i:i + 4096, 0][:, None], q[i:i + 4096, 1][:, None]; c = (a[:, 1] > y) != (b[:, 1] > y)
        xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1]); r[i:i + 4096] = ((x < xi) & c).sum(1) % 2 == 1
    return r

def apart(q, d):
    """points closer together than d become one"""
    q = q.copy(); gone = np.zeros(len(q), bool)
    for i, j in sorted(cKDTree(q).query_pairs(d)):
        if not gone[i] and not gone[j]: q[i] = (q[i] + q[j]) / 2; gone[j] = True
    return q[~gone]

ROWS = {}          # piece -> {edge: how many rows of points run parallel to it}, so a fold along a seam finds edges to fold on
LINES = {}         # piece -> lines of points right on the bend of a fold, drawn on the pattern: triangles then end there and do not cut across it
class Piece:
    def __init__(self, name, edges, mat):
        self.name, self.mat = name, dict(mat); self.edges = [(n, np.asarray(p, float)) for n, p in edges]
        for k, (n, p) in enumerate(self.edges):
            q = self.edges[(k + 1) % len(self.edges)][1]; assert np.linalg.norm(p[-1] - q[0]) < 1e-6, "%s: gap after edge %s %s %s" % (name, n, p[-1], q[0])
        o = np.concatenate([p[:-1] for _, p in self.edges]); s = 0.5 * np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]); assert s > 0, name + " runs clockwise"; self.area = s; self.outline = o
    def edge(self, n): return dict(self.edges)[n]
    def mirror(self, name): return Piece(name, [(n, p[::-1] * (-1, 1)) for n, p in reversed(self.edges)], self.mat)
    def mesh(self, h, count):
        b = []; self.eidx = {}; k = 0; tot = sum(count[n] for n, _ in self.edges)
        for n, p in self.edges: r = resample(p, count[n]); b.append(r[:-1]); self.eidx[n] = np.arange(k, k + count[n] + 1) % tot; k += count[n]
        b = np.concatenate(b); lo, hi = b.min(0), b.max(0); dy = h * 0.8660254; rows = np.arange(lo[1] + dy * .5, hi[1], dy); g = []
        for j, y in enumerate(rows): x = np.arange(lo[0] + h * .25 + (j % 2) * h * .5, hi[0], h); g.append(np.c_[x, np.full(len(x), y)])
        g = np.concatenate(g); g = g[inside(b, g)]; dens = np.concatenate([resample(p, count[n] * 4)[:-1] for n, p in self.edges]); g = g[cKDTree(dens).query(g)[0] > 0.62 * h]; par = []
        for n, m_ in ROWS.get(self.name, {}).items():
            r = resample(self.edge(n), count[n] * 2); t = np.gradient(r, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
            for j in range(1, m_ + 1): par.append((r + np.c_[-t[:, 1], t[:, 0]] * h * .87 * j)[j % 2::2])
        if par: r = np.concatenate(par); r = r[inside(b, r)]; r = r[cKDTree(dens).query(r)[0] > .62 * h]; r = apart(r, .4 * h); g = np.concatenate([r, g[cKDTree(r).query(g)[0] > .72 * h]])
        if LINES.get(self.name): r = np.concatenate(LINES[self.name]); r = r[inside(b, r)]; r = r[cKDTree(dens).query(r)[0] > .35 * h]; g = np.concatenate([r, g[cKDTree(r).query(g)[0] > .62 * h]])
        q = np.concatenate([b, g]); T = Delaunay(q).simplices; c = q[T].mean(1); T = T[inside(b, c)]
        a = q[T[:, 1]] - q[T[:, 0]]; d = q[T[:, 2]] - q[T[:, 0]]; det = a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]; T[det < 0] = T[det < 0][:, [0, 2, 1]]; T = T[np.abs(det) > 1e-9 * 0 + h * h * 0.02]
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1); have = set(map(tuple, e)); m = [i for i in range(tot) if tuple(sorted((i, (i + 1) % tot))) not in have]
        if m: print("  !", self.name, "boundary edges missing", len(m))
        self.uv, self.tri = q, T.astype(np.int32); return q, self.tri

class Garment:
    dense = {}          # {(piece, edge): .5} puts twice as many points on that edge
    def __init__(self, h): self.h, self.P, self.seams, self.place, self.puckers, self.stiff = h, {}, [], {}, [], []
    def add(self, p, place): self.P[p.name] = p; self.place[p.name] = place; return p
    def sew(self, a, b): self.seams.append((tuple(a.split(".")), tuple(b.split("."))))
    def pucker(self, edge, f, width=0.012, wave=0.05): self.puckers.append((tuple(edge.split(".")), f, width, wave))      # stitched edges draw in a little
    def stiffen(self, edge, k, width=0.012): self.stiff.append((tuple(edge.split(".")), k, width))                         # doubled cloth
    def build(self):
        hp = lambda p: getattr(p, "h", None) or self.h; cnt = {(p.name, n): max(1, int(np.ceil(arclen(q)[-1] / hp(p) / self.dense.get((p.name, n), 1)))) for p in self.P.values() for n, q in p.edges}
        for _ in range(4):
            for a, b in self.seams: cnt[a] = cnt[b] = max(cnt[a], cnt[b])
        U, T, I, X, off = [], [], [], [], 0; self.off = {}
        for i, p in enumerate(self.P.values()):
            q, t = p.mesh(hp(p), {n: cnt[(p.name, n)] for n, _ in p.edges}); U.append(q); T.append(t + off); I.append(np.full(len(q), i)); X.append(np.asarray(self.place[p.name](q), float)); self.off[p.name] = off; off += len(q)
        self.uv, self.tri, self.pid, self.x = np.concatenate(U), np.concatenate(T).astype(np.int32), np.concatenate(I), np.concatenate(X)
        self.names = [p.name for p in self.P.values()]; pr = []
        for a, b in self.seams: pr.append(np.c_[self.eid(*a), self.eid(*b)[::-1]])
        self.pairs = np.concatenate(pr).astype(np.int32) if pr else np.zeros((0, 2), np.int32); self._weld(); self._cloth(); return self
    def eid(self, piece, edge): return self.P[piece].eidx[edge] + self.off[piece]
    def _weld(self):
        n = len(self.uv); r = np.arange(n)
        def f(i):
            while r[i] != i: r[i] = r[r[i]]; i = r[i]
            return i
        for a, b in self.pairs:
            a, b = f(a), f(b)
            if a != b: r[max(a, b)] = min(a, b)
        root = np.array([f(i) for i in range(n)]); u, self.wid = np.unique(root, return_inverse=True); self.nw = len(u)
    def _cloth(self):
        """per-triangle rest shape and material"""
        m = [self.P[self.names[i]].mat for i in self.pid[self.tri[:, 0]]]; self.mat = {k: np.array([q.get(k, d) for q in m], float) for k, d in dict(rho=.4, ku=4000, kv=4000, ks=300, B=1e-4, su=1, sv=1).items()}
        a, b, c = (self.uv[self.tri[:, k]] for k in range(3)); e = np.stack([b - a, c - a], 2); cen = (a + b + c) / 3; tp = self.pid[self.tri[:, 0]]
        for (pn, en), f, w, wave in self.puckers:
            i = np.nonzero(tp == self.names.index(pn))[0]; q = resample(self.P[pn].edge(en), 400); d, k = cKDTree(q).query(cen[i]); tg = np.gradient(q, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); tg = tg[k]; l = arclen(q)[k]
            s = 1 - (1 - f) * ss(1.6 - d / w) * (1 + 0.8 * noise3(np.c_[l / wave, np.full(len(l), hash(en) % 97), np.zeros(len(l))], 4)); S = np.eye(2) + (s - 1)[:, None, None] * tg[:, :, None] * tg[:, None, :]; e[i] = S @ e[i]
        for (pn, en), kf, w in self.stiff:
            i = np.nonzero(tp == self.names.index(pn))[0]; d = cKDTree(resample(self.P[pn].edge(en), 400)).query(cen[i])[0]; self.mat["B"][i] *= 1 + (kf - 1) * ss(1.6 - d / w)
        self.e = e; self.area = 0.5 * np.abs(np.linalg.det(e)); self.dminv = np.linalg.inv(e).reshape(-1, 4)
    def subdivide(self, x, rest=None, quads=None):
        """split every triangle in four; keeps seams welded, creases creased and edge names valid"""
        t = self.tri; n = len(self.uv); e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1); u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.reshape(-1); m = len(t); ab, bc, ca = inv[:m] + n, inv[m:2 * m] + n, inv[2 * m:] + n
        T = np.concatenate([np.c_[t[:, 0], ab, ca], np.c_[ab, t[:, 1], bc], np.c_[ca, bc, t[:, 2]], np.c_[ab, bc, ca]]).astype(np.int32); mid = {tuple(p): n + i for i, p in enumerate(u)}
        we = np.sort(self.wid[u], axis=1); wu, winv = np.unique(we, axis=0, return_inverse=True); X = np.concatenate([x, (x[wu[:, 0]] + x[wu[:, 1]]) / 2]); new = {}
        for nm, p in self.P.items():
            for en in list(p.eidx): g = self.eid(nm, en); z = np.empty(2 * len(g) - 1, int); z[::2] = g; z[1::2] = [mid[tuple(sorted(q))] for q in zip(g[:-1], g[1:])]; new[(nm, en)] = z
        old = None
        if rest is not None: k = np.sort(quads[:, :2], axis=1); old = {tuple(p): r for p, r in zip(k, rest)}; wmid = {tuple(p): self.nw + i for i, p in enumerate(wu)}
        self.uv = np.concatenate([self.uv, (self.uv[u[:, 0]] + self.uv[u[:, 1]]) / 2]); self.pid = np.concatenate([self.pid, self.pid[u[:, 0]]]); self.wid = np.concatenate([self.wid, self.nw + winv.reshape(-1)]); self.nw = len(X); self.tri = T; self.h /= 2
        for (nm, en), z in new.items(): self.P[nm].eidx[en] = z; self.off[nm] = 0
        self._cloth(); self.fine_rest = None
        if old:
            q = kit.bend_quads(self.wid[self.tri]); r = np.zeros(len(q)); lut = {}
            for (a, b), v in old.items(): c = wmid.get((a, b)); lut[(min(a, c), max(a, c))] = v; lut[(min(b, c), max(b, c))] = v
            for i, (a, b) in enumerate(np.sort(q[:, :2], axis=1)): r[i] = lut.get((a, b), 0.0)
            self.fine_rest = r
        return X

class Drape:
    """holds the state of one garment while it is simulated"""
    def __init__(self, g, welded=True, x=None):
        self.g, self.welded = g, welded; self.T = kit.i32(g.wid[g.tri] if welded else g.tri); n = g.nw if welded else len(g.uv)
        if x is None:
            x = g.x
            if welded: c = np.bincount(g.wid, minlength=n)[:, None]; x = np.stack([np.bincount(g.wid, g.x[:, k], n) for k in range(3)], 1) / c
        self.x = kit.f64(x).copy(); self.v = np.zeros_like(self.x); M = g.mat; ms = np.bincount(self.T.ravel(), np.repeat(g.area * M["rho"], 3), n) / 3; self.w = 1 / np.maximum(ms, 1e-7)
        self.K = kit.f64(np.c_[g.area, M["ku"], M["kv"], M["ks"], M["su"]]); self.sv = kit.f64(M["sv"]); self.dm = kit.f64(g.dminv); self.B = kit.bend_quads(self.T)
        key = {}; 
        e = np.concatenate([self.T[:, [0, 1]], self.T[:, [1, 2]], self.T[:, [2, 0]]]); k = np.sort(e, 1); k = k[:, 0].astype(np.int64) * (n + 1) + k[:, 1]; o = np.argsort(k, kind="stable"); b = np.tile(M["B"], 3)[o]; k = k[o]; q = np.sort(self.B[:, :2], 1); i = np.searchsorted(k, q[:, 0].astype(np.int64) * (n + 1) + q[:, 1]); self.kb = 6.9 * 0.5 * (b[i] + b[np.minimum(i + 1, len(b) - 1)])
        self.rest = np.zeros(len(self.B)) if getattr(g, "fine_rest", None) is None or not welded else g.fine_rest.copy(); self.pairs = np.zeros((0, 2), np.int32); self.pr = np.zeros(0); self.pk = np.zeros(0); self.gap = np.zeros(n)
    def run(self, frames, sdf, pins=None, a=None, b=None, k=None, **kw):
        kw.setdefault("threads", THREADS); t = time.time(); st = kit.cloth_run(self.x, self.v, self.w, self.T, self.dm, self.K, self.sv, self.B, self.rest, kit.f64(self.kb), kit.i32(self.pairs), kit.f64(self.pr), kit.f64(self.pk), pins, a, b, k, sdf, kit.f64(self.gap), frames=frames, **kw); self.t = time.time() - t; self.st = st; return self
    def clear(self, sdf, gap=.006, it=40):
        """before anything moves, lift every point that starts inside the body out of it"""
        for _ in range(it):
            d, n = sdf(self.x, True); m = d < gap
            if not m.any(): break
            self.x[m] += n[m] * np.minimum(gap - d[m], .012)[:, None]
        return self
    def stretch(self):
        e = self.g.e; d = self.x[self.T]; l = np.linalg.norm(d[:, 1] - d[:, 0], axis=1) / np.linalg.norm(e[:, :, 0], axis=1); return np.percentile(l, [1, 50, 99]).round(3)
    def report(self, tag, sdf=None): print("  %-14s %.1fs verts %d speed %.3f stretch %s%s" % (tag, getattr(self, "t", 0), len(self.x), self.st[0], self.stretch(), "" if sdf is None else " deepest %.1f mm" % (sdf(self.x).min() * 1e3)), flush=True)
    def weld(self):
        d = Drape(self.g, True, np.stack([np.bincount(self.g.wid, self.x[:, k], self.g.nw) for k in range(3)], 1) / np.bincount(self.g.wid, minlength=self.g.nw)[:, None]); return d
    def save(self, path, **kw):
        g = self.g; ed = {"edge|%s|%s" % (n, e): g.eid(n, e) for n, p in g.P.items() for e in p.eidx}
        np.savez(path, co=self.x, tris=self.T, uv=g.uv, ptri=g.tri, pid=g.pid, wid=g.wid, names=np.array(g.names), rest=self.rest, quads=self.B, **ed, **kw)

# ---------------------------------------------------------------- the body underneath, in any pose
import joints
from posing import Pose, rot
from body import BONES, NAMES, IX, tris_of, weights_for, lean

BASE = dict(LeftShoulder=rot((0, 1, 0), -2), RightShoulder=rot((0, 1, 0), 2), LeftArm=rot((0, 1, 0), -12), RightArm=rot((0, 1, 0), 12))
def pose(**turn):
    t = dict(BASE)
    for k, m in turn.items(): t[k] = m @ t[k] if k in t else m
    return Pose(BONES, turns=t, stretch=dict(LeftArm=1.035, RightArm=1.035, LeftForeArm=1.06, RightForeArm=1.06, LeftLeg=1.03, RightLeg=1.03), scale=joints.SCALE, lift=joints.LIFT)

class Mannequin:
    def __init__(self, level=1, boots=0.011):
        f = HERE + "/cache/rest_L%d.npz" % level
        if not os.path.exists(f):
            d = np.load(HERE + "/cache/base_L%d.npz" % level); co = d["co"].astype(float); t = tris_of(d); W = weights_for(co); np.savez(f, co=lean(co, kit.vertex_normals(co, t), W), tris=t, W=W)
        d = np.load(f); self.co, self.t, self.W = d["co"], d["tris"], d["W"]; self.boots = boots; z = self.co[:, 2] * joints.SCALE + joints.LIFT; self.shod = self.t[z[self.t].max(1) > .160]        # collider without the bare feet, for when boots are on
    def at(self, P):
        x = P.skin(self.co, self.W)
        if self.boots: n = kit.vertex_normals(x, self.t); z = self.co[:, 2] * joints.SCALE + joints.LIFT; x = x + n * (self.boots * ss((0.215 - z) / 0.03))[:, None]
        return x
    def carry(self, x, W, P0, P1):
        """move cloth along with the limbs it hangs on"""
        r = 0
        for b in range(len(P0.names)):
            w = W[:, b]; i = w > 1e-4
            if not i.any(): continue
            M = P1.A[b] @ np.linalg.inv(P0.A[b]); y = (x[i] - P0.t[b]) @ M.T + P1.t[b]; r = r if not np.isscalar(r) else np.zeros_like(x); r[i] += w[i, None] * y
        return r
    def cloth_weights(self, x, P, tri=None, smooth=12):
        c = self.at(P); ti, b, _ = kit.BVH(c, self.t).closest(x); W = np.einsum("nk,nkb->nb", b, self.W[self.t[ti]])
        if tri is not None:
            import scipy.sparse as sp
            n = len(x); e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A.data[:] = 1; L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
            for _ in range(smooth): W = 0.5 * W + 0.5 * (L @ W)
        return W / W.sum(1, keepdims=True)

def deg(v, a): return rot(v, a)
def mix(turns, f): 
    """fraction f of a set of turns given as {bone: (axis, degrees)}"""
    return pose(**{k: rot(ax, a * f) for k, (ax, a) in turns.items()})

class Wear:
    """moves the mannequin through poses with the garment on, so elbows, knees and hips crease where a person bends"""
    def __init__(self, d, man, P, sdf_kw, layers=None): self.d, self.man, self.P, self.kw, self.layers = d, man, P, sdf_kw, layers; self.turn = {}; self.W = man.cloth_weights(d.x, P, d.T, 20)
    def field(self, P):
        co, t = self.man.at(P), (self.man.t if self.man.boots or not self.layers else self.man.shod)
        for lx, lt, lW, P0 in self.layers or []: t = np.concatenate([t, lt + len(co)]); co = np.concatenate([co, self.man.carry(lx, lW, P0, P)])
        return kit.SDF(co, t, **self.kw)
    hold = None; hold_k = 300.0
    def pins(self): return {} if self.hold is None else dict(pins=self.hold, a=self.d.x[self.hold].copy(), b=self.d.x[self.hold].copy(), k=np.full(len(self.hold), self.hold_k))
    def to(self, turns, steps, frames, **kw):
        keys = set(turns) | set(self.turn); a0 = {k: self.turn.get(k, (turns.get(k, (None, 0))[0], 0)) for k in keys}; a1 = {k: turns.get(k, (a0[k][0], 0)) for k in keys}; t = time.time()
        for s in range(1, steps + 1):
            f = s / steps; P1 = pose(**{k: rot(a0[k][0] if a0[k][1] else a1[k][0], a0[k][1] * (1 - f) + a1[k][1] * f) for k in keys}); self.d.x[:] = self.man.carry(self.d.x, self.W, self.P, P1); self.d.v[:] = 0
            self.P = P1; self.sdf = self.field(P1); pin = self.pins(); self.d.clear(self.sdf, .0012, 12); self.d.run(frames, self.sdf, **pin, **kw)
        self.turn = {k: v for k, v in a1.items() if v[1]}; self.d.t = time.time() - t; return self

def crumple(g, d, amp, scale, seed=0, mask=None):
    """give old cloth a memory: the rest shape becomes a crumpled sheet instead of a flat one. amp in metres, scale = crease spacing"""
    uv = g.uv; k = g.pid[:, None] * 7.3; p = np.c_[uv / scale, k]; w = noise3(p * .6, seed + 5) * .9; q = np.c_[uv[:, 0] / scale + w, uv[:, 1] / scale + .7 * noise3(p * .7 + 9, seed + 6), k]; r = 1 - np.abs(noise3(q, seed)); r2 = 1 - np.abs(noise3(q * 1.9 + 4, seed + 1)); eta = amp * (r ** 2 + .45 * r2 ** 2)
    if mask is not None: eta = eta * mask
    B = kit.bend_quads(g.tri); a = kit.bend_angles(B, np.c_[uv, eta]); lut = {}; e = np.sort(g.wid[B[:, :2]], axis=1)
    key = e[:, 0].astype(np.int64) * (g.nw + 1) + e[:, 1]; o = np.argsort(key); key = key[o]; a = a[o]; f = np.sort(d.B[:, :2], axis=1); fk = f[:, 0].astype(np.int64) * (g.nw + 1) + f[:, 1]; i = np.minimum(np.searchsorted(key, fk), len(key) - 1); m = key[i] == fk; d.rest[m] += a[i[m]]; return m.mean()
