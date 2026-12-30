"""Room for the arms: the clips were made before he wore the robe and the chain, and in some of them the forearm runs straight through both.
python elbowroom.py      finds for every clip and frame the smallest outward turn of the upper arm that keeps the forearm clear of the chain and nearly clear of the robe (needs cache/game.pkl and the simulated robe),
evens it out over time and writes cache/clips/arm_out.npz. motion.load() adds it to a clip; the files of the clips themselves stay as they are. After it simulate the robe again.
The fist that holds a prisoner stays where it is."""
import sys, pickle
import numpy as np
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
import motion as M, rigbones as R, robesim, kit
STEPS = np.array([0, 2.5, 5, 7.5, 10., 12.5, 15., 17.5, 20.]); MOST = 17.0; CLEAR = .010; GIVE = .040; IX = M.IX
LOOPS = ("idle", "patrol", "chase", "stagger", "search", "carry_idle", "carry_run"); HOLDS = ("carry_idle", "carry_run", "carry_jump")

def depth(q, x, t, H, f, s):
    """how deep points lie in the forearm, elbow to iron, metres; below 0 = clear of it by so much"""
    e, w = H[f, IX[s + "ForeArm"]], H[f, IX[s + "Hand"]]; ax = w - e; L = np.linalg.norm(ax); ax = ax / L; z = (q - e) @ ax; p = e + np.outer(z, ax); r = q - p; d = np.linalg.norm(r, axis=1); j = np.nonzero((z > .02) & (z < L * .97) & (d < .25))[0]
    if not len(j): return -.25
    i, _, k = kit.BVH(x, t).rays(p[j], r[j] / np.maximum(d[j], 1e-9)[:, None], 0, .25); return float(np.where(i >= 0, k - d[j], -.25).max())

def needed():
    G = pickle.load(open(R.C_ + "game.pkl", "rb")); P = {p["name"]: p for p in G["parts"]}; fl = P["flesh"]; hang = robesim.Baked(); out = {}
    cl = [P["robe"]] + [p for n, p in P.items() if n.startswith("chain_") or n == "ring"]; nr = len(P["robe"]["x"])          # the chain must be clear; the robe gives way by GIVE, the simulation pushes it aside
    cx = np.concatenate([p["x"] for p in cl]); cw = np.concatenate([p["W"] for p in cl])
    for s in ("Right", "Left"):
        a = [i for i, n in enumerate(R.NAMES) if n.startswith(("mixamorig:" + s + "Arm", "mixamorig:" + s + "ForeArm", "mixamorig:" + s + "Hand", s + "ArmTwist", s + "ForeArmTwist"))]; v = fl["W"][:, a].sum(1) > .5; t = fl["t"][v[fl["t"]].all(1)]
        k = [p for n, p in P.items() if n.startswith(("strap_" + s[0], "shackle_wrist_%s_half" % s[0]))]; o = np.cumsum([len(fl["x"])] + [len(p["x"]) for p in k]); T = np.concatenate([t] + [p["t"] + b for p, b in zip(k, o)]).astype(np.int32); X = np.concatenate([fl["x"]] + [p["x"] for p in k]); W = np.concatenate([fl["W"]] + [p["W"] for p in k])
        for c in LOOPS:
            m = M.load(c); fr = np.arange(0, m.F, 3); A = np.zeros((len(fr), len(STEPS))); M0, H0 = R.world(m, hang); cloth = [R.skin(cx, cw, M0, H0, f) for f in fr]
            for j, g in enumerate(STEPS):
                q = m.copy(); M.arm_out(q, s, np.full(m.F, g)); M1, H1 = R.world(q, hang)
                for i, f in enumerate(fr): B = R.skin(X, W, M1, H1, f); A[i, j] = max(depth(cloth[i][nr:], B, T, H1, f, s), depth(cloth[i][:nr], B, T, H1, f, s) - GIVE)
            ok = A <= -CLEAR; need = np.array([STEPS[np.argmax(r)] if r.any() else STEPS[np.argmin(A[i] + .0001 * STEPS)] for i, r in enumerate(ok)]); out[c, s] = np.interp(np.arange(m.F), fr, need); print("  %-10s %-5s deepest %4.0f mm median %4.0f | needs median %4.1f p90 %4.1f max %4.1f degrees, still inside in %d of %d frames" % (c, s, A[:, 0].max() * 1e3, np.median(A[:, 0]) * 1e3, np.median(need), np.percentile(need, 90), need.max(), (~ok.any(1)).sum(), len(fr)), flush=True)
    return out

def even(a, loop): m = "wrap" if loop else "nearest"; return gaussian_filter1d(maximum_filter1d(np.minimum(a, MOST), 13, mode=m), 6, mode=m)

if __name__ == "__main__":
    M.AS_MADE = True; N = needed(); L = {c: M.load(c) for c in ("idle", "patrol", "chase", "jump", "grab", "carry_idle", "carry_run", "carry_jump", "put_down", "flash_hit", "stagger", "search")}; o = {}
    for s in ("Right", "Left"):
        a = {c: even(N[c, s], True) for c in LOOPS}
        if s == "Right": a["carry_idle"][:] = 0; a["carry_run"][:] = 0
        i0 = a["idle"][0]; f = lambda c: np.arange(L[c].F, dtype=float); w = lambda u: M.ss(u); j = L["jump"].notes; u = f("jump") / (L["jump"].F - 1); ends = lambda c, x, y, z: x * (1 - w(z)) + y * w(z)
        a["jump"] = ends("jump", a["chase"][j["start_chase_frame"]], a["chase"][j["end_chase_frame"]], u); a["carry_jump"] = ends("carry_jump", a["carry_run"][L["carry_jump"].notes["start_carry_run_frame"]], a["carry_run"][L["carry_jump"].notes["end_carry_run_frame"]], u)
        a["grab"] = i0 * (1 - w(f("grab") / 9)); a["put_down"] = ends("put_down", a["carry_idle"][0], i0, (f("put_down") - (L["put_down"].F - 17)) / 16); a["flash_hit"] = ends("flash_hit", i0, a["stagger"][0], f("flash_hit") / (L["flash_hit"].F - 1))
        if s == "Left": a["grab"] = i0 * (1 - w(f("grab") / 9)) + a["carry_idle"][0] * w((f("grab") - L["grab"].F + 17) / 16)
        a["stance"] = np.full(2, i0)
        for c, v in a.items(): o[c + "_" + s] = np.round(v, 3)
    np.savez(M.HERE + "/cache/clips/arm_out.npz", **o); print({k: "%.1f..%.1f" % (v.min(), v.max()) for k, v in o.items()})
