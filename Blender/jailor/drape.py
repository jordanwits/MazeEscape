"""Swinging strands, hood tip and chains, the same small solver as Assets/Scripts/Enemy/JailorClothMotion.cs, to try the numbers on his clips.
The robe and the loincloth come from the cloth simulation (robesim.py) and are only put in place here.

Every chain is a row of points hung on a body bone. Per step: gravity, air drag, damping against its own bone, a pull towards the shape it was
modelled in, then lengths, neighbours, legs and floor are put right again. Bones just point from one point to the next."""
import numpy as np
import rigbones as R, motion, robesim
P_ = R.P_; unit = R.unit
STEP = 1 / 90.
# air: drag against still air (1/s), damp: against the bone it hangs on (1/s), pull: how strongly it wants its modelled shape (share per step, top and bottom), r: thickness
SET = dict(Strand=dict(air=.35, damp=4.0, pull=(.050, .012), r=.015), HoodTip=dict(air=.3, damp=56.0, pull=(.28, .18), r=.02), Chain=dict(air=.1, damp=4.5, pull=(.02, .02), r=.02))
CHAINS = {c: b for c, b in R.CHAINS.items() if not c.startswith(("Robe", "Loin"))}
kind = lambda n: next(k for k in SET if n.startswith(k))

class Hang:
    def __init__(s, **over):
        s.set = {k: dict(v, **over.get(k, {})) for k, v in SET.items()}; s.pts = []; s.of = {}
        for c, bs in CHAINS.items():
            q = s.set[kind(c)]; ids = []; n = len(bs)
            for k in range(n + 1): x = R.HEADS[R.NX[bs[k]]] if k < n else R.TAILS[R.NX[bs[-1]]]; ids.append(len(s.pts)); s.pts.append(dict(x=x, root=R.PARENT[R.NX[bs[0]]], up=ids[-2] if k else -1, k=k, pull=0 if k == 0 else q["pull"][0] + (q["pull"][1] - q["pull"][0]) * (k - 1) / max(n - 1, 1), air=q["air"], damp=q["damp"], r=q["r"]))
            s.of[c] = ids
        g = lambda k: np.array([p[k] for p in s.pts]); s.x0, s.root, s.up, s.pull, s.air, s.damp, s.r = (g(k) for k in ("x", "root", "up", "pull", "air", "damp", "r")); s.free = s.up >= 0; s.len = np.where(s.free, np.linalg.norm(s.x0 - s.x0[np.maximum(s.up, 0)], axis=1), 0); s.depth = g("k")
    def aim(s, M, H, go):          # where every point would be if the cloth were stiff
        r = s.root; return H[r] + np.einsum("nij,nj->ni", M[r], s.x0 - R.HEADS[r]) + go
    def step(s, p, v, a0, a1, dt):
        va = (a1 - a0) / dt; v = v + dt * (np.array([0, 0, -9.81]) - s.air[:, None] * v - s.damp[:, None] * (v - va)); q = p + v * dt; q = q + (a1 - q) * s.pull[:, None]; q[~s.free] = a1[~s.free]
        for k in range(1, s.depth.max() + 1): m = np.nonzero(s.depth == k)[0]; o = q[s.up[m]]; d = q[m] - o; q[m] = o + d * (s.len[m] / np.maximum(np.linalg.norm(d, axis=1), 1e-9))[:, None]
        q[:, 2] = np.maximum(q[:, 2], s.r)
        w = (q - p) / dt; sp = np.linalg.norm(w, axis=1, keepdims=True); return q, w * np.minimum(1, 14 / np.maximum(sp, 1e-9))
    def __call__(s, M, H, m, warm=3):
        """loops are run until they repeat; the world moves back under him at the clip's speed, exactly as if he walked"""
        F = m.F; order = list(range(F)) * (warm if m.loop else 0) + list(range(F)); order = order or list(range(F)); go = np.zeros(3); v_ = np.array([0, -m.speed / motion.FPS, 0]); p = None; n = int(round(1 / motion.FPS / STEP)); res = [None] * F; prev = None
        if not m.loop: order = [0] * 30 + order
        for i, f in enumerate(order):
            a1 = s.aim(M[f], H[f], go)
            if p is None: p, v = a1.copy(), np.tile(v_ * motion.FPS, (len(a1), 1))
            else:
                for k in range(n): t0, t1 = k / n, (k + 1) / n; p, v = s.step(p, v, a0 + (a1 - a0) * t0, a0 + (a1 - a0) * t1, 1 / motion.FPS / n)
            a0 = a1; res[f] = p - go; go = go + v_
        s.res = np.array(res); robesim.Baked()(M, H, m)
        for c, bs in CHAINS.items():
            ids = s.of[c]
            for k, b in enumerate(bs):
                i = R.NX[b]; r = s.root[ids[0]]; H[:, i] = s.res[:, ids[k]]; d = unit(s.res[:, ids[k + 1]] - s.res[:, ids[k]]); e = np.einsum("fij,j->fi", M[:, r], unit(R.TAILS[i] - R.HEADS[i])); c_ = np.cross(e, d); w = (e * d).sum(1); K = np.zeros((F, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -c_[:, 2], c_[:, 1], c_[:, 2], -c_[:, 0], -c_[:, 1], c_[:, 0]
                M[:, i] = (np.eye(3) + K + K @ K / np.maximum(1 + w, 1e-3)[:, None, None]) @ M[:, r]

if __name__ == "__main__":
    import sys, time
    for n in sys.argv[1:]:
        t = time.time(); m = motion.load(n); h = Hang(); M, H = R.world(m, h); x = h.res; ang = {}
        for c, ids in h.of.items(): d = unit(x[:, ids[-1]] - x[:, ids[0]]); d0 = unit(h.x0[ids[-1]] - h.x0[ids[0]]); a = np.degrees(np.arccos(np.clip(d[:, 2] * -1, -1, 1))); ang[c] = "%.0f-%.0f" % (a.min(), a.max())
        j = 0 if m.F < 4 else np.abs(np.diff(x[np.r_[-1, range(m.F)]] if m.loop else x, 2, axis=0)).max() * 900; print("%-10s %.1fs  hang angle %s  biggest acc %.0f m/s2" % (n, time.time() - t, ang, j))
