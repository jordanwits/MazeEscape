"""The collar in the clips: turns of the 8 ruffle columns (2 joints each) in every frame. Called by rigbones.world(); grew out of hold.ruffle_press, which knows one joint and the prototype's shape.

1. follow: a column is laid onto the collar as the collar's own weights (neck, chest, shoulders) would move it, so it comes up with a raised shoulder and forward with the neck.
2. give way: some 820 points of the real cloth are carried along by the columns exactly as the game's mesh is (rigbones.column_weights). Where one is inside or above something that lies on the collar
   (handle, fists, forearms, the mallet's head, chin and skull) its columns are turned down until it is under it; where one is deeper in the suit than it was made, they come up again if nothing holds them down.
3. in time: every press is spread over the frames around it, so the cloth is down when the handle arrives and comes up slowly. No springs.

Heights are measured along UP (seen from the chest in BIND), which is about square to the collar all round."""
import os
import numpy as np
from scipy.spatial.transform import Rotation as Ro
from scipy.ndimage import maximum_filter1d, minimum_filter
import body, design, motion, hold
from motion import gsmooth, unit, ss, T_
C_ = motion.HERE + "/cache/"; BIX = body.IX; UP = unit(np.array((0, -.30, .954))); FRONT = np.cross(UP, (1., 0, 0)); LAT = np.stack([(1., 0, 0), -FRONT if FRONT[1] < 0 else FRONT])          # LAT: his left, and backwards along the collar
CELL, N_ = .010, 76; MID = np.array((0, -.105, 1.80)); CLEAR = .004; IN = .30; GIVE = .002; MOST = np.radians((46., 34.)); LEAST = np.radians((-26., -36.)); APART = np.radians(30.); _S = {}
TOTAL, NEXT = np.radians((44., 58.)), np.radians((22., 30.))          # inner and outer joint: most turn against the chest, most difference to the column beside it

def _thin(k, n, seed=0):
    k = np.nonzero(k)[0]; return k if len(k) <= n else np.sort(np.random.RandomState(seed).choice(k, n, False))
def _set():
    """what is needed of the parts: sampled cloth, suit under it, head over it (BIND)"""
    if _S: return _S
    import rigbones as R
    d = np.load(C_ + "ruffle.npz"); x = d["co"].astype(float); (a, o), l = R.lie(d, x), d["lay"]; W = d["W"].astype(float); i = np.concatenate([_thin((l == q) & (o > .12), n, int(q)) for q, n in ((2, 420), (1, 200), (0, 200))])
    w = R.column_weights(a[i], o[i]); c1 = np.array([R.NX["Ruffle%d_1" % k] for k in range(8)]); w = np.stack([w[:, c1], w[:, c1 + 1]], -1); _S.update(x=x[i], w=w, top=l[i] == 2, out=o[i])          # (n,8,2)
    deg = np.degrees(a); fit = []
    for k in range(8): near = np.abs(R.wrap(deg - R.COLUMNS[k])) < 24; fit.append([(lambda j: (x[j], W[j]))(_thin(near & q, 160, k)) for q in (o < .55, o > .45)])
    _S["fit"] = fit; s = np.load(C_ + "suit.npz"); q = s["co"].astype(float); arm = s["W"][:, [BIX[a + b] for a in ("Left", "Right") for b in ("Arm", "ForeArm")]].sum(1); k = _thin((np.hypot(*((q - MID) @ LAT.T).T) < .36) & (q[:, 2] > 1.50) & (arm < .45), 6000); _S["suit"] = (q[k], s["W"][k].astype(float))          # without the sleeves: a raised arm is over the collar, not under it
    f = C_ + "ruff_head.npz"; src = [C_ + "d_head.npz", C_ + "base_L3.npz"]          # lower half of the head, kept small; made again when the head is newer
    if not os.path.exists(f) or os.path.getmtime(f) < max(os.path.getmtime(p) for p in src):
        co = np.load(src[1])["co"].astype(float); h = np.load(src[0]); y = co + h["d"]; k = (y[:, 2] > 1.425) & (y[:, 2] < 1.60) & (np.abs(y[:, 0]) < .075); k = _thin(k, 9000); Wh = body.weights_for(co[k]); ok = Wh[:, BIX["Head"]] > .85; k = k[ok]; np.savez(f[:-4] + ".tmp.npz", x=design.head_to(body.bind(), y[k]), jaw=h["jaw"][k]); os.replace(f[:-4] + ".tmp.npz", f)
    h = np.load(f); _S["head"] = (h["x"].astype(float), h["jaw"].astype(float)); return _S

def _map(P, low):
    """height map (F,N_,N_) of points (F,n,3) seen along UP: the lowest (low) or highest height over every cell; empty = +-9"""
    F, n = P.shape[:2]; q = P - MID; u = q @ UP; ij = np.floor((q @ LAT.T) / CELL).astype(int) + N_ // 2; ok = ((ij >= 0) & (ij < N_)).all(-1); f = np.broadcast_to(np.arange(F)[:, None], (F, n))[ok]; k = (f * N_ + ij[ok][:, 0]) * N_ + ij[ok][:, 1]; G = np.full(F * N_ * N_, 9.0); np.minimum.at(G, k, u[ok] if low else -u[ok]); return minimum_filter(G.reshape(F, N_, N_), (1, 3, 3)) * (1 if low else -1)
def _look(G, X):
    q = X - MID; ij = np.clip(np.floor((q @ LAT.T) / CELL).astype(int) + N_ // 2, 0, N_ - 1); return G[np.arange(len(G))[:, None], ij[..., 0], ij[..., 1]]
def _bars(m):
    """round bars that can lie on the collar: [(from, to, radius)] in the world: handle, fists on it, forearms"""
    o = []
    if m.armed:
        o.append((hold.on_handle(m, hold.BUTT), hold.on_handle(m, .25), .0215))
        for u, w in ((m.ur, m.rh), (m.ul, m.lh)): r = np.where(w > .5, .046, -1.0); o.append((hold.on_handle(m, u - .045), hold.on_handle(m, u + .045), r))
    for n, b, a, c, r in hold.CAPS:
        if n.startswith(("forearm", "hand")): o.append((m.point(b, a), m.point(b, c), r * .85))
    return o
def _far(v, a=.07, b=.12):
    """what is only a little on the wrong side has to go back; what is far over there lies on top of the thing or behind it and is left alone"""
    return np.maximum(v, 0) * (1 - ss((v - a) / (b - a)))
def _under(X, bars):
    """how far points (F,n,3) stick up over bars (metres, 0 = free). Cloth may go into the lower part of the wood, there it is hidden and seems to hug the handle"""
    e = np.zeros(X.shape[:2]); q = X - MID; l, u = q @ LAT.T, q @ UP
    for a, b, r in bars:
        r = np.broadcast_to(r, len(X)).astype(float); A, B = (a - MID), (b - MID); d = B - A; L = np.maximum(np.linalg.norm(d, axis=1), 1e-6); al, dl = A @ LAT.T, d @ LAT.T; fl = np.maximum((dl * dl).sum(1), 1e-9); t = np.clip(((l - al[:, None]) * dl[:, None]).sum(-1) / fl[:, None], 0, 1); off = np.linalg.norm(l - al[:, None] - dl[:, None] * t[..., None], axis=-1); flat = np.sqrt(fl) / L
        h = (A @ UP)[:, None] + (d @ UP)[:, None] * t; R_ = (r + CLEAR)[:, None]; low = h - IN * np.sqrt(np.maximum(R_ ** 2 - off ** 2, 0)) / np.maximum(flat, .35)[:, None]; k = (off < R_) & (r > 0)[:, None] & (flat > .30)[:, None]; v = u - low; e = np.maximum(e, np.where(k, _far(v), 0))
    return e

def one_cloth(Q):
    """(F,16,3,3) turns against the chest, inner and outer joint of each column in turn. Following the shoulders and giving way add up; past these angles the pleats between two columns tear into strips, so there the cloth stays whole and rather touches"""
    v = Ro.from_matrix(Q.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 8, 2, 3)
    for k in (0, 1):
        n = np.linalg.norm(v[:, :, k], axis=-1, keepdims=True); L = TOTAL[k]; v[:, :, k] *= np.where(n > .6 * L, (.6 + .4 * np.tanh((n / L - .6) / .4)) * L / np.maximum(n, 1e-9), 1)
        for _ in range(8): d = np.roll(v[:, :, k], -1, 1) - v[:, :, k]; n = np.linalg.norm(d, axis=-1, keepdims=True); d = d * np.maximum(n - NEXT[k], 0) / np.maximum(n, 1e-9) * .4; v[:, :, k] += d - np.roll(d, 1, 1)
    return Ro.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(Q.shape)
def solve(m, M, H, report=False):
    """M (F,8,2,3,3) turns from BIND and H (F,8,2,3) heads of the 16 joints in the world. M, H (F,NB,..) = the rest of the rig, already placed"""
    import rigbones as R
    S = _set(); F = m.F; s2 = BIX["Spine2"]; Ms, hs = M[:, s2], H[:, s2]; h0 = R.HEADS[s2]; to = lambda X: np.einsum("fji,fnj->fni", Ms, X - hs[:, None]) + h0          # world -> chest as in BIND
    A = np.einsum("fji,fbjk->fbik", Ms, M[:, :52]); t = to(H[:, :52]) - np.einsum("fbij,bj->fbi", A, R.HEADS[:52]); carry = lambda x, W: np.einsum("fvij,vj->fvi", np.einsum("vb,fbij->fvij", W, A), x) + np.einsum("vb,fbi->fvi", W, t)
    P0 = np.array([[R.HEADS[R.NX["Ruffle%d_%d" % (i, k)]] for k in (1, 2)] for i in range(8)]); R0 = np.empty((F, 8, 2, 3, 3)); T0 = np.empty((F, 8, 3)); dr = P0[:, 1] - P0[:, 0]; ed = np.array([R.TAILS[R.NX["Ruffle%d_2" % i]] for i in range(8)]) - P0[:, 0]; dr = unit(ed - (ed @ UP)[:, None] * UP); ax = np.cross(UP, dr)          # outwards, and the hinge: + turns down
    def turn(X, Y):
        U, _, V = np.linalg.svd(np.einsum("ni,fnj->fij", X, Y)); D = np.tile(np.eye(3), (len(U), 1, 1)); D[:, 2, 2] = np.sign(np.linalg.det(U @ V)); return T_(V) @ D @ T_(U)
    for i in range(8):
        (x1, w1), (x2, w2) = S["fit"][i]; y1, y2 = carry(x1, w1), carry(x2, w2); c = x1.mean(0); R0[:, i, 0] = turn(x1 - c, y1 - y1.mean(1, keepdims=True)); T0[:, i] = y1.mean(1) + np.einsum("fij,j->fi", R0[:, i, 0], P0[i, 0] - c); e = T0[:, i] + np.einsum("fij,j->fi", R0[:, i, 0], P0[i, 1] - P0[i, 0]); R0[:, i, 1] = turn(x2 - P0[i, 1], y2 - e[:, None])
    w = S["w"]; x = S["x"]; n = len(x); V = [x - P0[i, k] for i in range(8) for k in (0, 1)]; idx = np.argsort(-w.reshape(n, 16), 1, kind="stable")[:, :4]; ww = np.take_along_axis(w.reshape(n, 16), idx, 1); vv = np.stack([x[r] - P0.reshape(16, 3)[idx[r]] for r in range(n)])
    def pose(a):
        Q = np.empty((F, 16, 3, 3)); E = np.empty((F, 16, 3))
        for i in range(8): Q[:, 2 * i] = R.about(ax[i], a[:, i, 0]) @ R0[:, i, 0]; Q[:, 2 * i + 1] = R.about(ax[i], a[:, i, 0] + a[:, i, 1]) @ R0[:, i, 1]
        Q = one_cloth(Q)
        for i in range(8): E[:, 2 * i] = T0[:, i]; E[:, 2 * i + 1] = T0[:, i] + np.einsum("fij,j->fi", Q[:, 2 * i], P0[i, 1] - P0[i, 0])
        return Q, E, np.einsum("nk,fnki->fni", ww, np.einsum("fnkij,nkj->fnki", Q[:, idx], vv) + E[:, idx])
    # obstacles
    hx, jaw = S["head"]; i = R.NX["Head"] if "Head" in R.NX else R.NX[R.P_ + "Head"]; j = R.NX["Jaw"]; on = lambda b: np.einsum("fij,vj->fvi", M[:, b], hx - R.HEADS[b]) + H[:, None, b]; skull = to(on(i) + (on(j) - on(i)) * jaw[None, :, None]); bars = [(to(a[:, None])[:, 0], to(b[:, None])[:, 0], r) for a, b, r in _bars(m)]
    lid = _map(skull, True)
    if m.armed: mh = _head_pts(); lid = np.minimum(lid, _map(to(np.einsum("fij,vj->fvi", m.Rm, mh) + m.c[:, None]), True))
    sx, sw = S["suit"]; floor = _map(carry(sx, sw), False); rest = np.clip((x - MID) @ UP - _look(_map(sx[None], False), x[None])[0], -.05, .0) - np.where(S["top"], .002, .020)          # no point needs to lie higher over the suit than it was made; the lower layers may be squeezed into it
    near = S["out"] > .16; lev = lambda X, E: np.einsum("fnki,nki->fnk", X[:, :, None] - E[:, idx], dr[idx // 2]) * ww
    def press(X): h = (X - MID) @ UP; e = _under(X, bars); v = h - _look(lid, X) + .006; return np.minimum(np.maximum(e, _far(v)), np.maximum(h - _look(floor, X) + GIVE, 0)) * near          # never pressed further than the suit under it gives way
    def sunk(X): v = _look(floor, X) + rest - (X - MID) @ UP; return _far(v, .035, .07) * near
    def step(a, X, E, e, up, joints=(0, 1)):
        g = np.maximum(lev(X, E), 0); d = e[..., None] * g / ((g ** 2).sum(-1, keepdims=True) + .02 ** 2); o = np.zeros((F, 16)); f = np.broadcast_to(np.arange(F)[:, None, None], d.shape); np.maximum.at(o, (f, np.broadcast_to(idx, d.shape)), d); o = o.reshape(F, 8, 2)
        for k in (0, 1):
            if k not in joints: o[:, :, k] = 0
        return a - .7 * o if up else a + .8 * o
    a = np.zeros((F, 8, 2)); lim = lambda a: np.stack([np.clip(a[..., k], LEAST[k], MOST[k]) for k in (0, 1)], -1)
    def even(a):
        """columns side by side share one cloth: none stands more than APART from the next"""
        for _ in range(2): q = np.stack([np.roll(a, 1, 1), np.roll(a, -1, 1)]); a = np.maximum(a, np.where(q.max(0) > 0, q.max(0) - APART, -9)); a = np.minimum(a, np.where(q.min(0) < 0, np.maximum(q.min(0), 0) + APART * 1.6, 9))
        return lim(a)
    for _ in range(8): Q, E, X = pose(a); a = lim(step(a, X, E, sunk(X), True))          # onto the shoulders
    up = a.copy() if not m.loop else a
    for r in range(18):
        Q, E, X = pose(a); a = lim(step(a, X, E, press(X), False))
        if r % 2 and r < 14: Q, E, X = pose(a); a = lim(step(a, X, E, sunk(X), True, (1,) if r % 4 == 1 else (0, 1)))          # beyond the handle the cloth lies on the shoulder again
    a = even(a); raw = a; hold_ = maximum_filter1d(a, 3, axis=0, mode="wrap" if m.loop else "nearest"); a = gsmooth(hold_, 1.6, m.loop)
    for _ in range(3): Q, E, X = pose(a); b = lim(step(a, X, E, press(X), False)) - a; a = lim(a + gsmooth(maximum_filter1d(b, 5, axis=0, mode="wrap" if m.loop else "nearest"), 1.2, m.loop))
    a = even(a); Q, E, X = pose(a); info = dict(press=np.degrees(a), cut=press(X), sunk=sunk(X), raw=np.degrees(raw))
    M_ = np.einsum("fij,fbjk->fbik", Ms, Q).reshape(F, 8, 2, 3, 3); H_ = (np.einsum("fij,fbj->fbi", Ms, E - h0) + hs[:, None]).reshape(F, 8, 2, 3); return (M_, H_, info) if report else (M_, H_)
def solved(m, M, H):
    """solve(), remembered in cache/ruff/ for the same movement and the same parts: exporter, mesh tests and pictures ask for the same clips again and again"""
    import hashlib
    h = hashlib.sha1(open(__file__, "rb").read()); [h.update(np.round(np.asarray(a, float), 6).tobytes()) for a in (M[:, :57], H[:, :57], *((m.c, m.Rm, m.ur, m.ul, m.lh, m.rh) if m.armed else ()))]; h.update(repr((m.loop, [os.path.getmtime(C_ + f) for f in ("ruffle.npz", "suit.npz", "d_head.npz")])).encode()); d = C_ + "ruff/"; f = d + h.hexdigest()[:16] + ".npz"; os.makedirs(d, exist_ok=True)
    if os.path.exists(f):
        try: q = np.load(f); os.utime(f); return q["M"], q["H"]
        except Exception: pass
    A, B = solve(m, M, H); t = f[:-4] + ".%d.tmp.npz" % os.getpid(); np.savez(t, M=A, H=B); os.replace(t, f); old = sorted((d + q for q in os.listdir(d) if q.endswith(".npz") and ".tmp" not in q), key=os.path.getmtime)
    for q in old[:-60]:
        try: os.remove(q)
        except OSError: pass
    return A, B
_HP = []
def _head_pts():
    """points on the round of the mallet's head"""
    if not _HP: a = np.linspace(0, 2 * np.pi, 40, endpoint=False); y = np.linspace(-hold.HEAD_L, hold.HEAD_L, 60); _HP.append(np.array([(q, (hold.HEAD_R + .004) * np.cos(b), hold.HEAD_Z + (hold.HEAD_R + .004) * np.sin(b)) for q in y for b in a]))
    return _HP[0]

if __name__ == "__main__":
    import sys, glob, time, rigbones as R
    for n in sys.argv[1:] or ["idle", "patrol", "chase", "swing", "flash", "stagger", "search", "laugh", "flinch", "death"]:
        t0 = time.time(); m = motion.load(n); M, H = R.world(m, ruffle_=False); _, _, i = solve(m, M, H, True); p = i["press"]; c = i["cut"].max(1) * 1e3; d = np.abs(np.diff(p, 2, axis=0)).max((0, 2)) if m.F > 2 else p[0] * 0
        print("%-8s %3d frames %.1fs  inner joint down to %s  outer %s..%s  cloth over an edge: worst %.0f mm at %d, %d%% of frames over 8 mm; in the suit %.0f mm  biggest change of speed %.1f deg" % (n, m.F, time.time() - t0, p[..., 0].max(0).round().astype(int), p[..., 1].min(0).round().astype(int), p[..., 1].max(0).round().astype(int), c.max(), c.argmax(), 100 * (c > 8).mean(), i["sunk"].max() * 1e3, d.max()))
