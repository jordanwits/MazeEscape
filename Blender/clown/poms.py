"""The three wool pompoms on the front seam of the suit -> cache/poms.npz (every yarn end) and cache/poms_lo.npz (what the game gets)

python poms.py            about 10 s. Run it again whenever cache/suit.npz changed: places, slopes and weights come from the suit (cache/proto_suit.npz as long as there is no suit)

Parts pom_0 (top), pom_1 (middle, flattened), pom_2 (lowest, shedding) and pom_2_lock0 (yarns that came loose and hang down). One weight set a pompom, locks included.
Islands pom_K/wool: a disc, distance from its middle = angle from the outward axis * RADIUS, up on the disc = up on the clown. pom_2/lock: along the lock.
poms.npz also holds, per point, yarn (number of the yarn, -1 = core) and deep (0 = tip of the yarn, 1 = in the core) for the painter."""
import os, sys, time
import numpy as np
from scipy.spatial import cKDTree, Delaunay
import boots as B, body, kit, design as D
from boots import fb, mix, unit, put, C, DIRT, arclen
ss = B.ss; EDGE = np.radians(141.)          # how far round the back the light mesh goes: its rim is inside the suit
RADIUS = (.0505, .0555, .0525); SINK = (.70, .56, .68)          # sizes; height of the middle over the cloth, in radii
WOOL = np.array((.300, .030, .019))

def cloth():
    f = C + ("suit.npz" if os.path.exists(C + "suit.npz") else "proto_suit.npz"); s = np.load(f); co = s["co"].astype(float); t = s["tris"].astype(np.int32); k = [k for k in ("line|front", "edge|front_l|rise") if k in s.files][0]; line = co[s[k]] if k.startswith("line") else co[s["wid"][s[k]]]
    if "W" in s.files: W = s["W"].astype(float)
    else: b, bt = body.load(3); W = np.load(C + "W3.npy")[cKDTree(b).query(co)[1]].astype(float)
    return co, t, line, W, os.path.basename(f)
def place(k, S):
    """middle, axes (side, up, out) as columns, weights"""
    co, t, line, W, _ = S; h = D.POMS[k][0]; l = line[line[:, 2] > 1.0]; l = l[np.argsort(l[:, 2])]; a = np.array([np.interp(h, l[:, 2], l[:, i]) for i in (0, 1)] + [h]); N = kit.vertex_normals(co, t); d = np.linalg.norm(co - a, axis=1); w = np.exp(-(d / .030) ** 2) * (N[:, 1] < 0) * (d < .09); n = unit(unit((N * w[:, None]).sum(0)) * (.55, 1, .8) + np.array([0, -.35, 0])); a = a + n * np.average(((co - a) * n).sum(1), weights=w * (d < .06)); up = unit(np.array([0, 0, 1.]) - n[2] * n); ax = np.stack([np.cross(up, n), up, n], 1); m = W * (w * (d < .035))[:, None]; m = m.sum(0); m[np.argsort(m)[:-4]] = 0; m = np.where(m < .02 * m.sum(), 0, m); return a + n * RADIUS[k] * SINK[k], ax, (m / m.sum()).astype(np.float32)
def rad(k, d):
    """how far the wool reaches in direction d (own axes: side, up, out), metres. Clumps, one squashed, one with a bald place"""
    r = RADIUS[k] * (1 + .085 * fb(d * .05 + k, 26, 300 + k, 2) + .035 * fb(d * .05 + k, 62, 310 + k, 1))
    if k == 0: e = np.abs(d @ unit(np.array([.80, .52, -.10])) + .22 + .10 * fb(d * .05, 34, 325, 2)); r = r * (1 - .26 * np.exp(-(e / .075) ** 2) * ss((d[..., 2] + .1) / .4)) * (1 + .05 * np.exp(-((e - .22) / .12) ** 2))          # parted, as if somebody had pulled at it
    if k == 1: m = unit(np.array([-.35, .45, .82])); r = 1 / (1 / r ** 8 + np.maximum(d @ m, 0) ** 8 / (.0305 + .0022 * fb(d * .05, 40, 320, 1)) ** 8) ** .125; r = r * (1 + .10 * np.exp(-((d @ m - .45) / .20) ** 2))          # sat on
    if k == 2: r = r * (1 - .34 * bald(d)) * (1 - .12 * np.minimum(d[..., 1], .3))
    return r
BALD = unit(np.array([.50, .30, .80]))
def bald(d): a = np.arccos(np.clip(d @ BALD, -1, 1)) + .10 * fb(d * .05, 50, 330, 2); return ss((.62 - a) / .36)
def chart(k, d): a = np.arccos(np.clip(d[..., 2], -1, 1)); q = d[..., :2] / np.maximum(np.linalg.norm(d[..., :2], axis=-1, keepdims=True), 1e-9); return q * (a * RADIUS[k])[..., None]
def fib(n, seed, jit=.35):
    i = np.arange(n) + .5; z = 1 - 2 * i / n; a = np.pi * (1 + 5 ** .5) * i; d = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1); r = np.random.RandomState(seed); return unit(d + r.normal(size=d.shape) * jit * np.sqrt(4 * np.pi / n) * .5)
def outward(x, t, ref):
    q = x[t]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); s = ((q.mean(1) - ref) * n).sum(1) < 0; t = t.copy(); t[s] = t[s][:, [0, 2, 1]]; return t, s
def yarns(P, r0, twist, flare, sides=8):
    """(n,k,3) middle lines -> points (n,k*sides+1,3), triangles of one. Two plies laid round each other, the cut end a little open"""
    n, k = P.shape[:2]; t = unit(np.gradient(P, axis=1)); h = np.where(np.abs(t[:, :1, 2:]) < .8, [[[0, 0, 1.]]], [[[1., 0, 0]]]); u = unit(np.cross(t, np.broadcast_to(h, t.shape))); v = np.cross(t, u); a = np.arange(sides) * 2 * np.pi / sides; l = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1); e = l[:, -1:] - l; ph = a[None, None] - (l[..., None] * 2 * np.pi / .011 + twist[:, None, None]); ro = r0[:, None, None] * (.86 + .26 * np.cos(2 * ph)) * (1 + (flare[:, None] * ss((.006 - e) / .006))[..., None]) * (1 - .30 * ss((.0012 - e) / .0012))[..., None]
    X = P[:, :, None] + u[:, :, None] * (ro * np.cos(a))[..., None] + v[:, :, None] * (ro * np.sin(a))[..., None]; tip = P[:, -1] - t[:, -1] * .0006; g = np.arange(k - 1)[:, None] * sides + np.arange(sides)[None]; g1 = np.arange(k - 1)[:, None] * sides + (np.arange(sides)[None] + 1) % sides; T = np.concatenate([np.stack([g, g1, g1 + sides], -1).reshape(-1, 3), np.stack([g, g1 + sides, g + sides], -1).reshape(-1, 3), np.stack([(k - 1) * sides + np.arange(sides), (k - 1) * sides + (np.arange(sides) + 1) % sides, np.full(sides, k * sides)], 1)]); return np.concatenate([X.reshape(n, -1, 3), tip[:, None]], 1), T
def off_cloth(x, S, gap, far=.05):
    """points closer to the suit than gap (or behind it) are laid on it"""
    co, t = S[0], S[1]; i, b, _ = _bvh(S).closest(x.reshape(-1, 3)); y = np.einsum("nk,nkj->nj", b, co[t[i]]); n = unit(np.einsum("nk,nkj->nj", b, _vn(S)[t[i]])); h = ((x.reshape(-1, 3) - y) * n).sum(1); return (x.reshape(-1, 3) + n * np.clip(gap - h, 0, far)[:, None]).reshape(x.shape)
_m = {}
def _bvh(S): return _m.setdefault("b", kit.BVH(S[0], S[1]))
def _vn(S):
    if "n" not in _m: _m["n"] = kit.vertex_normals(S[0], S[1])
    return _m["n"]
def wool(k, S, count=1500, rows=8):
    """one pompom, every yarn"""
    c, ax, W = place(k, S); rs = np.random.RandomState(40 + k); d = fib(count, 50 + k); d = d[np.arccos(np.clip(d[:, 2], -1, 1)) < EDGE + .05]; bl = bald(d) if k == 2 else np.zeros(len(d)); d = d[rs.rand(len(d)) > .72 * bl]; n = len(d); bl = bald(d) if k == 2 else np.zeros(n)
    lump = np.stack([fb(d * .05 + k, 58, 340 + 10 * k + i, 2) for i in range(3)], 1); lump = lump - (lump * d).sum(1, keepdims=True) * d; own = rs.normal(size=(n, 3)); own -= (own * d).sum(1, keepdims=True) * d; comb = [np.zeros(3), np.array([.55, -.35, 0]) * ss((d @ unit(np.array([-.35, .45, .82])) - .45) / .3)[:, None], np.zeros(3)][k]; e = unit(d + (.42, .30, .36)[k] * lump + .06 * own + np.array([0, -.06 - .06 * (k == 2), 0]) + comb); R = rad(k, e) * (1 + np.clip(rs.normal(size=n) * .030 - .012, -.10, .045)); R = np.where(rs.rand(n) < .05, R * rs.uniform(.82, .92, n), R)
    s = np.linspace(0, 1, rows) ** .85; r = .36 * RADIUS[k] + (R - .36 * RADIUS[k])[:, None] * s; di = unit(d[:, None] * (1 - s[:, None] ** 2.2) + e[:, None] * s[:, None] ** 2.2 + .05 * (own * np.sin(rs.uniform(0, 6, n))[:, None])[:, None] * np.sin(np.pi * s)[:, None]); P = di * r[..., None]; P = c + P @ ax.T; P = off_cloth(P, S, .0024, .03) if True else P
    r0 = rs.uniform(.00185, .00245, n); X, T = yarns(P, r0, rs.uniform(0, 6.3, n), rs.uniform(.05, .45, n)); m = X.shape[1]; t = (T[None] + np.arange(n)[:, None, None] * m).reshape(-1, 3); x = X.reshape(-1, 3); yid = np.repeat(np.arange(n), m); mid = np.concatenate([np.repeat(P, 8, 1), P[:, -1:]], 1).reshape(-1, 3); q = x[t]; nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); sgn = np.sign(((q.mean(1) - mid[t[:, 0]]) * nn).sum()); t = t if sgn > 0 else t[:, [0, 2, 1]]; deep = 1 - np.concatenate([np.repeat(np.tile(s, (n, 1)), 8, 1), np.ones((n, 1))], 1).ravel()
    f = fib(5000, 1, 0); f = f[f[:, 2] > np.cos(EDGE + .1)]; tri = Delaunay(chart(k, f)).simplices; core = c + (f * (rad(k, f) * .66 * (1 + .03 * fb(f * .05, 260, 5, 2)))[:, None]) @ ax.T; tri = tri[np.linalg.norm(core[tri] - core[np.roll(tri, 1, 1)], axis=2).max(1) < .012]; tri, _ = outward(core, tri, c)
    return dict(x=np.vstack([x, core]), t=np.vstack([t, tri + len(x)]).astype(np.int32), yarn=np.r_[yid, np.full(len(core), -1)], deep=np.r_[deep, np.ones(len(core))], c=c, ax=ax, W=W, rs=rs)
def tint(x, yarn, deep, k, c, ax):
    """faded red wool: every yarn its own shade, dust on top, soot between, matted brown where hands and food got at it"""
    r = np.random.RandomState(70 + k); n = yarn.max() + 1; sh = r.normal(size=n + 1) * .20; gr = r.rand(n + 1) ** 3; d = (x - c) @ ax / RADIUS[k]; blot = fb(d * .05 + k, 24, 350 + k, 3); col = np.broadcast_to(WOOL, x.shape) * (1 + sh[yarn] + .30 * fb(x, 45, 360, 2))[:, None]; col = mix(col, np.array((.20, .085, .055)), .40 * gr[yarn] + .28 * ss((d[:, 1] - .1) / .9)); col = mix(col, DIRT * 1.1, .48 * ss((blot - .05) / .45) * (1 - .3 * deep) + .28 * ss((-.25 - d[:, 1]) / .7)); col = mix(col, DIRT * .5, .80 * ss((deep - .20) / .50)); return np.clip(col, 0, 1).astype(np.float32)
def part(name, x, t, uv, W, isl, col, **k): p = uv; s = np.sign((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])).sum(); return dict(name=name, co=np.asarray(x, np.float32), tris=t.astype(np.int32), uv=uv * (1 if s >= 0 or True else -1, 1), W=np.repeat(W[None], len(x), 0), isl=np.full(len(t), isl), col=np.asarray(col, np.float32), **k)
def lock_line(j, S, c, ax, n=40):
    """middle line of a loose lock: out of the lower side of the last pompom and down over the belly"""
    R = RADIUS[2]; a, L, sw = -.80, .080, .012; s = np.linspace(0, 1, n); d = unit(np.array([np.sin(a), -np.cos(a), .10])); p0 = c + ax @ (d * R * .62); p1 = c + ax @ (d * R * .98); g = np.array([0, -.10, -1.]); P = np.where(s[:, None] < .3, p0 + (p1 - p0) * s[:, None] / .3, p1 + (g * np.clip(s - .3, 0, 1)[:, None] / .7 + np.outer(np.sin(np.clip(s - .3, 0, 1) / .7 * 3.6), ax[:, 0]) * sw / L) * L)
    for _ in range(12): P = off_cloth(P, S, .0060, .02); P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
    return off_cloth(P, S, .0056, .02)
def locks(level, S, c, ax, W):
    out = []
    for j in (0,):
        P = lock_line(j, S, c, ax); l = arclen(P); L = l[-1]; t = unit(np.gradient(P, axis=0)); u = unit(np.cross(t, ax[:, 2])); v = np.cross(u, t); rs = np.random.RandomState(80 + j); nm = "pom_2_lock%d" % j
        if level == "lo":
            s = np.linspace(0, L, 6); i = np.interp(s, l, np.arange(len(l))); f = lambda a: np.stack([np.interp(i, np.arange(len(l)), a[:, q]) for q in range(3)], 1); p, uu, vv = f(P), unit(f(u)), unit(f(v)); w = .0060 * np.interp(s / L, [0, .3, .8, 1], [.9, 1, 1.15, .75]); a = np.array([-1.9, -.7, .7, 1.9]); x = p[:, None] + uu[:, None] * (np.sin(a)[None] * w[:, None])[..., None] + vv[:, None] * (np.cos(a)[None] * w[:, None] * .80)[..., None]; T = B.grid_tris(6, 4, False); uvp = np.stack([np.broadcast_to(-a * .0060, (6, 4)), np.repeat(-s[:, None], 4, 1)], -1).reshape(-1, 2); x = x.reshape(-1, 3); T, sw = outward(x, T, np.repeat(p, 4, 0)[T].mean(1)); out.append(part(nm, x, T, uvp[T], W, "pom_2/lock%d" % j, np.zeros((len(x), 3)))); continue
        P_ = []
        for q in range(4): o = q * np.pi / 2 + 4.2 * l / L + rs.uniform(-.3, .3); w = .0034 * (1 + .5 * ss((l / L - .7) / .3)) + .0010 * np.sin(l * 160 + q * 2); e = np.clip(l * rs.uniform(.86, 1.0) + 0, 0, L); X = P + u * (np.sin(o) * w)[:, None] + v * (np.cos(o) * w * .8)[:, None]; P_.append(np.stack([np.interp(e, l, X[:, i]) for i in range(3)], 1))
        P_ = off_cloth(np.array(P_), S, .0022, .01); X, T = yarns(P_, rs.uniform(.0021, .0026, 4), rs.uniform(0, 6, 4), rs.uniform(.2, .5, 4)); m = X.shape[1]; T = (T[None] + np.arange(4)[:, None, None] * m).reshape(-1, 3); x = X.reshape(-1, 3); mid = np.concatenate([np.repeat(P_, 8, 1), P_[:, -1:]], 1).reshape(-1, 3); q = x[T]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); T = T if ((q.mean(1) - mid[T[:, 0]]) * n).sum() > 0 else T[:, [0, 2, 1]]
        i = cKDTree(P).query(x)[1]; e = x - P[i]; ang = np.arctan2((e * u[i]).sum(1), (e * v[i]).sum(1)); at = ang[T]; at = at - 2 * np.pi * np.round((at - at[:, :1]) / 2 / np.pi); uv = np.stack([-at * .0060, -l[i][T]], -1); y = np.repeat(np.arange(4), m); out.append(part(nm, x, T, uv, W, "pom_2/lock%d" % j, tint(x, y, 0 * y + .05, 2, c, ax), yarn=y, deep=0. * y))
    return out
def build(level="hi"):
    S = cloth(); out = []
    for k in range(3):
        if level == "hi": w = wool(k, S); d = unit((w["x"] - w["c"]) @ w["ax"]); out.append(part("pom_%d" % k, w["x"], w["t"], chart(k, d)[w["t"]], w["W"], "pom_%d/wool" % k, tint(w["x"], w["yarn"], w["deep"], k, w["c"], w["ax"]), yarn=w["yarn"], deep=w["deep"])); c, ax, W = w["c"], w["ax"], w["W"]
        else:
            c, ax, W = place(k, S); n = 168; f = fib(n, 9 + k, .10); a = np.arccos(np.clip(f[:, 2], -1, 1)); f = f[a < EDGE - .20]; g = np.arange(18) * 2 * np.pi / 18; f = np.vstack([f, np.stack([np.sin(EDGE) * np.cos(g), np.sin(EDGE) * np.sin(g), np.full(18, np.cos(EDGE))], 1)]); T = Delaunay(chart(k, f)).simplices; x = f * (rad(k, f) * np.where(np.arange(len(f)) < len(f) - 18, .985, .90))[:, None]; x = c + x @ ax.T; q = off_cloth(x, S, .0015, .012); q[-18:] = x[-18:]; T, _ = outward(q, T, c); out.append(part("pom_%d" % k, q, T, chart(k, f)[T], W, "pom_%d/wool" % k, np.zeros((len(q), 3))))
    return out + locks(level, S, c, ax, W)
def save(name, parts):
    j = B.join(parts)
    if "yarn" in parts[0]: j.update(yarn=np.concatenate([p["yarn"] for p in parts]).astype(np.int16), deep=np.concatenate([p["deep"] for p in parts]).astype(np.float32))
    put(C + name + ".npz", **j); return j
if __name__ == "__main__":
    t0 = time.time(); a = save("poms", build("hi")); b = save("poms_lo", build("lo")); print("poms on", cloth()[4], len(a["tris"]), "triangles, light", len(b["tris"]), {str(n): int((b["part"][b["tris"][:, 0]] == i).sum()) for i, n in enumerate(b["names"])}, "%.1fs" % (time.time() - t0))
    for k in range(3): c, ax, W = place(k, cloth()); print(" pom_%d middle" % k, c.round(4), "out", ax[:, 2].round(3), {body.NAMES[i].split(":")[-1]: round(float(W[i]), 3) for i in np.nonzero(W)[0]})
