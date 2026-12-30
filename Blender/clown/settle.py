"""Skin that comes through collar, cuffs or trousers in the clips sinks under them; and the figures of the deformation test.

python settle.py [--file=game]              after game.py, before the tangents: moves skin of neck, wrists and shin inwards where it ever stands outside the cloth that lies on it, evened out over its neighbours. Face, hands and fingers stay.
                                            The first shape is kept in the part (x0), so it can run again. Changes cache/game.pkl
python settle.py check [clip ...] [--step=3]   changes nothing, prints per clip: skin through cloth, cloth edges stretched over 1.8 times and where, mallet handle against the hands"""
import os, sys, pickle
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k_, "3")
import numpy as np
import scipy.sparse as sp
import body, motion, hold, kit, gview, rigbones as R
from surf import adjacency
CLIPS = ("idle", "patrol", "chase", "swing", "flash", "stagger", "search", "laugh", "flinch", "death"); MOST, SPARE = .012, .0025; CLOTH = ("suit", "ruffle", "cuffs", "patches"); SKIN = ("head", "hand_l", "hand_r", "shin_l"); P_ = R.P_; NX = R.NX

class Dressed:
    """the skin and the cloth over it; which skin is covered when he stands in the bind pose"""
    def __init__(s, f="game"):
        s.f = R.C_ + f + ".pkl"; s.G = pickle.load(open(s.f, "rb")); P = {p["name"]: p for p in s.G["parts"]}; s.skin = [P[k] for k in SKIN if k in P]; s.cl = [P[k] for k in CLOTH if k in P]; j = lambda ps, k: np.concatenate([p[k] for p in ps]); t = lambda ps: np.concatenate([p["t"] + o for p, o in zip(ps, np.cumsum([0] + [len(p["x"]) for p in ps]))]).astype(np.int32)
        s.X, s.W, s.T = j(s.cl, "x"), j(s.cl, "W"), t(s.cl); s.xs, s.ws, s.ts = j(s.skin, "x"), j(s.skin, "W"), t(s.skin); s.x0 = np.concatenate([p.get("x0", p["x"]) for p in s.skin]); s.part = np.repeat(np.arange(len(s.skin)), [len(p["x"]) for p in s.skin]); s.P = P
        n = kit.vertex_normals(s.x0, s.ts); B = kit.BVH(s.X, s.T); h = B.rays(s.x0 - n * .003, n, 0, .06); s.cov = h[0] >= 0; hd = s.ws[:, [NX[P_ + "Head"], NX["Jaw"]]].sum(1); s.cov &= hd < .5; s.c0 = s.X[s.T].mean(1); s.n0 = n; s.free = motion.ss((hd - .25) / .4)
        fing = s.ws[:, [i for i, k in enumerate(R.NAMES) if "Hand" in k and k not in (P_ + "LeftHand", P_ + "RightHand")]].sum(1); s.free = np.maximum(s.free, motion.ss(fing / .3))
        for sd in ("Left", "Right"): h, f_ = (np.array(R.HEADS[NX[P_ + sd + q]]) for q in ("Hand", "ForeArm")); q = s.x0[:, 0] * h[0] > 0; hand = np.isin(s.part, [k for k, p in enumerate(s.skin) if p["name"].startswith("hand")]); s.free = np.where(q & hand, np.maximum(s.free, motion.ss(((s.x0 - h) @ (h - f_) / np.linalg.norm(h - f_) - .0) / .035)), s.free)          # the hand itself keeps its shape, only the wrist gives way
        s.e = np.unique(np.sort(np.concatenate([s.T[:, [0, 1]], s.T[:, [1, 2]], s.T[:, [2, 0]]]), 1), axis=0); s.l0 = np.linalg.norm(s.X[s.e[:, 0]] - s.X[s.e[:, 1]], axis=1); s.cp = np.repeat(np.arange(len(s.cl)), [len(p["x"]) for p in s.cl])
    def outside(s, M, H, f, xs=None):
        """how far covered skin stands outside its cloth in a frame, metres, 0 = inside"""
        C = np.nonzero(s.cov)[0]; x = R.skin(s.xs if xs is None else xs, s.ws, M, H, f); n = kit.vertex_normals(x, s.ts)[C]; x = x[C]; B = kit.BVH(R.skin(s.X, s.W, M, H, f), s.T); free = B.rays(x - n * .0005, n, 0, .08)[0] < 0; i, _, d = B.rays(x + n * .0005, -n, 0, .05); bad = free & (i >= 0); bad[bad] = np.linalg.norm(s.c0[i[bad]] - s.x0[C[bad]], axis=1) < .07; bad[bad] = ((s.c0[i[bad]] - s.x0[C[bad]]) * s.n0[C[bad]]).sum(1) > -.004; o = np.zeros(len(s.x0)); o[C[bad]] = d[bad]; return o

def fists(g, m, M, H):
    """mallet handle against the hands: deepest point of the skin inside the wood and the share of the frames deeper than 3 mm, per hand while it holds; mm"""
    out = {}; pole = lambda z: np.interp(z, (-.45, -.30, -.10, .08, .17), (.0205, .0208, .0214, .0210, .0200))
    for h, side, w in (("hand_r", "Right", m.rh), ("hand_l", "Left", m.lh)):
        p = g[h]; on = np.nonzero(w > .999)[0]; best = []; gap = []
        for f in on: q = np.einsum("ij,vi->vj", m.Rm[f], R.skin(p["x"], p["W"], M, H, f) - m.c[f]); k = (q[:, 2] > -.45) & (q[:, 2] < .17); r = np.hypot(q[k, 0], q[k, 1]); d = pole(q[k, 2]) - r; best.append((d.max(), int((d > .002).sum()), f)); gap.append(np.sort(-d)[:25].mean())
        if best: b = max(best); out[side] = dict(deep=float(round(b[0] * 1e3, 1)), frame=int(m.frame[b[2]]), points=max(k for _, k, _ in best), over3=round(100 * np.mean([k[0] > .003 for k in best])), loose=float(round(max(gap) * 1e3, 1)))
    return out

def region(D, i):
    """a word for where a cloth point is"""
    b = R.NAMES[int(D.W[i].argmax())].replace(P_, ""); return "%s:%s z%.2f" % (D.cl[D.cp[i]]["name"], b, D.X[i, 2])

def measure(D, clip, step=3):
    m0 = motion.load(clip); fr = np.arange(0, m0.F, step); m = gview.pick(m0, fr); m.frame = fr; M, H = R.world(m); r = dict(clip=clip, frames=len(fr)); far = np.zeros(len(D.x0)); n = 0; worst = np.zeros(len(D.e))
    for f in range(len(fr)):
        o = D.outside(M, H, f); n = max(n, int((o > .001).sum())); far = np.maximum(far, o); Y = R.skin(D.X, D.W, M, H, f); q = np.linalg.norm(Y[D.e[:, 0]] - Y[D.e[:, 1]], axis=1) / np.maximum(D.l0, .006); worst = np.maximum(worst, q)
    k = far.argmax(); r["skin"] = "%d pts, %.0f mm%s" % (n, far.max() * 1e3, " at %s (%.2f %.2f %.2f)" % (D.skin[D.part[k]]["name"], *D.x0[k]) if far.max() > .001 else ""); bad = worst > 1.8; r["stretched"] = int(bad.sum()); r["most"] = round(float(worst.max()), 2); r["where"] = {}
    for i in np.nonzero(bad)[0]: w = region(D, D.e[i, 0]).split(" z")[0]; r["where"][w] = r["where"].get(w, 0) + 1
    r["top"] = "%s" % region(D, D.e[worst.argmax(), 0]); r["fist"] = fists(D.P, m, M, H); return r, far, worst

if __name__ == "__main__":
    o = dict((a[2:].split("=", 1) + ["1"])[:2] for a in sys.argv[1:] if a.startswith("--")); a = [q for q in sys.argv[1:] if not q.startswith("--")]; D = Dressed(o.get("file", "game")); step = int(o.get("step", 3))
    if a and a[0] == "check":
        for c in a[1:] or CLIPS: r = measure(D, c, step)[0]; print("%-8s %3d frames | skin through: %s | stretched > 1.8: %d of %d edges, most %.2f (%s) %s | handle %s" % (r["clip"], r["frames"], r["skin"], r["stretched"], len(D.e), r["most"], r["top"], dict(sorted(r["where"].items(), key=lambda q: -q[1])[:6]), r["fist"]), flush=True)
        sys.exit()
    A, _ = adjacency(D.ts, len(D.x0)); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; sink = np.zeros(len(D.x0)); lim = MOST * (1 - D.free); W = []
    for c in CLIPS: m0 = motion.load(c); m = gview.pick(m0, np.arange(0, m0.F, step)); W.append((c, m.F) + R.world(m))
    for rnd in range(4):
        far = np.zeros(len(D.x0)); rep = []; x = D.x0 - D.n0 * sink[:, None]
        for c, F, M, H in W:
            z = np.zeros(len(far))
            for f in range(F): z = np.maximum(z, D.outside(M, H, f, x))
            far = np.maximum(far, z); rep.append("%s %d/%.0f" % (c, (z > .001).sum(), z.max() * 1e3)) if z.max() > .001 else None
        print("  round %d, points through / mm: %s" % (rnd, ", ".join(rep) or "none"), flush=True)
        if rnd == 3 or not rep: break
        sink = np.minimum(sink + np.where(far > 0, far + SPARE, 0), lim)
        for _ in range(4): sink = np.minimum(np.maximum(sink, .9 * (L @ sink)), lim)
    x = D.x0 - D.n0 * sink[:, None]; o_ = np.cumsum([0] + [len(p["x"]) for p in D.skin])
    for p, a_, b_ in zip(D.skin, o_[:-1], o_[1:]): p.setdefault("x0", p["x"].copy()); p["x"] = x[a_:b_]; p["n"] = kit.vertex_normals(p["x"], p["t"])
    print("  sunk: %d of %d points, most %.1f mm" % ((sink > .0005).sum(), len(sink), sink.max() * 1e3)); pickle.dump(D.G, open(D.f + ".tmp", "wb")); os.replace(D.f + ".tmp", D.f)
