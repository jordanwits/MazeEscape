"""Skin that comes through the cloth in the clips sinks under it. python settle.py      (after game.py and the robe simulation, before the tangents)
Goes through all clips, finds for every covered point of the skin how far it ever stands outside the cloth that lies on it when he is dressed, and moves it inwards by that much, evened out
over its neighbours. Where legs and belly show between the cloth only a little. The first shape is kept in the part, so it can run again. Changes cache/game.pkl"""
import os, pickle, sys
import numpy as np
import scipy.sparse as sp
import motion, robesim, kit, rigbones as R
from surf import adjacency
MOST, PIT, LOW, SPARE = .050, .090, .018, .006; F_ = R.C_ + "game.pkl"

def outside(fl, x0, n0, cloth, clips, step=3, face=None):
    """-> per point: the furthest it ever stands outside its cloth, metres; list of (clip, frames with skin outside, points, worst mm)"""
    o = np.cumsum([0] + [len(p["x"]) for p in cloth]); X0 = np.concatenate([p["x"] for p in cloth]); W = np.concatenate([p["W"] for p in cloth]); T = np.concatenate([p["t"] + k for p, k in zip(cloth, o)]).astype(np.int32); c0 = X0[T].mean(1)
    cov = kit.BVH(X0, T).rays(x0 - n0 * .004, n0, 0, .12)[0] >= 0; cov = cov if face is None else cov & ~face; far = np.zeros(len(x0)); rep = []; hang = robesim.Baked(); C = np.nonzero(cov)[0]
    for c in clips:
        m = motion.load(c); M, H = R.world(m, hang); hit = 0; pts = 0; worst = 0.
        for f in range(0, m.F, step):
            x = R.skin(fl["x"], fl["W"], M, H, f); n = kit.vertex_normals(x, fl["t"])[C]; x = x[C]; bv = kit.BVH(R.skin(X0, W, M, H, f), T); free = bv.rays(x - n * .001, n, 0, .15)[0] < 0; i, _, s = bv.rays(x + n * .001, -n, 0, .10); bad = free & (i >= 0); k = np.nonzero(bad)[0]
            k = k[np.linalg.norm(c0[i[k]] - x0[C[k]], axis=1) < .13]          # only the cloth that lies on this spot when he is dressed: behind an arm hangs the robe of his side
            if len(k): far[C[k]] = np.maximum(far[C[k]], s[k]); hit += 1; pts = max(pts, len(k)); worst = max(worst, s[k].max())
        rep.append((c, hit, len(range(0, m.F, step)), pts, round(worst * 1e3)))
    return far, cov, rep

def show(t, rep): print("  %-7s" % t, " | ".join("%s %d/%d fr, %d pts, %d mm" % r for r in rep if r[1]), flush=True)

if __name__ == "__main__":
    G = pickle.load(open(F_, "rb")); P = {p["name"]: p for p in G["parts"]}; fl = P["flesh"]; x0 = fl.setdefault("x0", fl["x"].copy()); fl["x"] = x0.copy(); n0 = kit.vertex_normals(x0, fl["t"]); cloth = [P[k] for k in ("robe", "shred", "hood", "loin", "belt")]
    clips = ("idle", "patrol", "chase", "jump", "grab", "carry_idle", "carry_run", "carry_jump", "put_down", "flash_hit", "stagger", "search"); A, _ = adjacency(fl["t"], len(x0)); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; sink = np.zeros(len(x0))
    lim = np.where(x0[:, 2] > 1.62, MOST, LOW)          # above the belt / below it
    lim = np.maximum(lim, PIT * np.minimum(motion.ss((x0[:, 2] - 1.85) / .1), motion.ss((2.28 - x0[:, 2]) / .1)) * motion.ss((np.abs(x0[:, 0]) - .28) / .06) * motion.ss((x0[:, 1] + .16) / .08))          # rear armpit and side of the back
    face = motion.ss((fl["W"][:, [R.NX[R.P_ + "Head"], R.NX[R.P_ + "Neck"]]].sum(1) - .2) / .3); lim = lim * (1 - face)          # face and throat stay as they were made
    for r in range(3):
        far, cov, rep = outside(fl, x0, n0, cloth, clips, face=face > .5); show("round %d" % r, rep); add = np.where(far > 0, far + SPARE, 0.); sink = np.minimum(sink + add, lim)
        for _ in range(3): sink = np.minimum(np.where(cov, np.maximum(sink, .92 * (L @ sink)), .6 * (L @ sink) * (x0[:, 2] > 1.62)), lim)
        fl["x"] = x0 - n0 * np.minimum(sink, lim)[:, None]
    far, cov, rep = outside(fl, x0, n0, cloth, clips, face=face > .5); show("left", rep); fl["n"] = kit.vertex_normals(fl["x"], fl["t"]); print("  sunk: %d of %d points, median %.0f mm, most %.0f mm" % ((sink > .001).sum(), len(sink), np.median(sink[sink > .001]) * 1e3, sink.max() * 1e3))
    pickle.dump(G, open(F_ + ".tmp", "wb")); os.replace(F_ + ".tmp", F_)
