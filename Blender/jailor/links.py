"""What Unity has to know about the clips besides their curves.  python links.py [out.json]   (default cache/JailorClips.json)
steps: when feet come down, 0..1 of the loop, measured on the soles. enter: the moment of a loop that looks most like how he stands before it (feet count most, moving feet count against it).
jumpLandsInMove / jumpLandsInCarryRun: where in the running loops the jumps come out. JailorModelSetup.cs reads the file."""
import sys, json, numpy as np
import motion as M, rigbones as R, export
from motion import IX, FPS
def steps(m, near=.012, least=3):
    out = []
    for s in ("Left", "Right"):
        idx, foot, toe = None, IX[s + "Foot"], IX[s + "ToeBase"]; H = m.heads(); f0 = M.TH[foot]; t0 = M.TH[toe]; a = t0 - f0; a = np.array((a[0], a[1], 0)); a /= np.linalg.norm(a); P = []
        for bone, x in ((foot, f0 - a * .09), (foot, t0), (toe, t0 + a * .11)): x = np.array((x[0], x[1], 0.)); P.append(H[:, bone] + np.einsum("fij,j->fi", m.D[:, bone], x - M.TH[bone]))
        z = np.min([p[:, 2] for p in P], 0); on = z < near; F = m.F
        if on.all() or not on.any(): continue
        for f in range(F):
            if on[f] and not on[f - 1] and all(on[(f + k) % F] for k in range(least)): out.append(round(f / F, 3))
    return sorted(out)
def nearest(a, fa, b, still=True):
    """frame of b that looks most like frame fa of a"""
    w = np.ones(52); w[[i for i, n in enumerate(M.J.names if hasattr(M, "J") and hasattr(M.J, "names") else list(IX)) if "Hand" in n and n not in ("LeftHand", "RightHand")]] = .05
    for n in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"): w[IX[n]] = 6
    A, B = a.heads()[fa], b.heads(); v = (np.roll(B, -1, 0) - np.roll(B, 1, 0)) * FPS / 2 + np.array((0, -b.speed, 0)) if still else 0 * B; c = (((B - A) ** 2).sum(2) * w).sum(1) + (((.10 * v) ** 2).sum(2) * w).sum(1); return int(c.argmin()), float(np.sqrt(c.min() / w.sum()))
if __name__ == "__main__":
    L = {u: M.load(f) for u, f in export.CLIPS.items()}; idle, ci, run, cr = L["Idle"], L["CarryIdle"], L["Chase"], L["CarryRun"]; clips = []; enter = {}
    # patrol and chase share one phase in the game, so they share the moment he sets off in
    n = 60; t = np.arange(n) / n; cost = []
    for m in (L["Patrol"], run): q = m.copy(); q.D, q.hips = m.sample(t * m.F); q.speed = 0; cost.append(q)
    best = [nearest(idle, 0, q, False) for q in cost]; enter["Patrol"] = enter["Chase"] = best[0][0] / n
    enter["CarryRun"] = nearest(ci, 0, cr, False)[0] / cr.F
    for u, m in L.items(): clips.append(dict(name=u, seconds=round((m.F if m.loop else m.F - 1) / FPS, 4), speed=m.speed, steps=steps(m) if m.loop else [], enter=round(enter.get(u, 0.), 3)))
    j = L["Jump"].notes; k, e = nearest(L["CarryJump"], -1, cr, False); d = dict(clips=clips, jumpLandsInMove=j["end_chase_phase"], jumpLandsInCarryRun=round(k / cr.F, 4), jumpLandingSeconds=j["lands"])
    # a jump starts just after the left foot has come down, which happens twice in a loop: the other time is as long after that step. The left foot has steps 0 and 2
    for u, a in (("Move", j["start_chase_phase"]), ("CarryRun", L["CarryJump"].notes["start_carry_run_frame"] / cr.F)): st = next(c for c in clips if c["name"] == ("Chase" if u == "Move" else u))["steps"]; d["takeOffIn" + u] = [round(st[0] + a - st[2], 4), round(a, 4)]
    out = sys.argv[1] if len(sys.argv) > 1 else R.C_ + "JailorClips.json"; json.dump(d, open(out, "w"), indent=1)
    for c in clips: print("  %-10s %.2fs %.1f m/s  steps %s  enter %.2f" % (c["name"], c["seconds"], c["speed"], c["steps"], c["enter"]))
    print("  best start: patrol %s, chase %s; carry jump comes out %.0f cm off carry run frame %d; %s" % (best[0], best[1], e * 100, k, {a: b for a, b in d.items() if a != "clips"}))
