"""What Unity has to know about the clips besides their curves (RIG.md).  python links.py [out.json]     default export/ClownClips.json; ClownModelSetup.cs reads it
seconds  length as Unity sees it (a loop's first frame comes again at its end)          speed  m/s of the floor at root scale 1
steps    when a boot comes down, 0..1 of the loop, measured on the points of the finished soles, between frames          (Patrol, Chase, Stagger)
enter    the moment of Patrol that looks most like how he stands (boots count most, moving boots count against it)          hit  1.30 s, Swing only"""
import sys, json, os
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k_, "3")
import numpy as np
import motion as M, feet, hold, export
from motion import IX, FPS
HIT = 1.30; WALKS = ("Patrol", "Chase", "Stagger")
def soles(m):
    """height of the lowest point of each boot (F,)"""
    H = m.heads(); return {s: feet.lowest(s, m.D[:, IX[s + "Foot"]], m.D[:, IX[s + "ToeBase"]]) + H[:, IX[s + "Foot"], 2] for s, _ in M.SIDES}
def steps(m, near=.012, least=3, apart=4):
    """[(frame, side)]: the sole comes under `near` and stays there `least` frames, after it was clear of the floor"""
    o = []; F = m.F
    for s, z in soles(m).items():
        on = z < near; last = -99
        if on.all() or not on.any(): continue
        for f in range(F):
            if on[f] and not on[f - 1] and all(on[(f + k) % F] for k in range(least)) and f - last >= apart: a, b = z[f - 1], z[f]; o.append((round(f - 1 + float((a - near) / max(a - b, 1e-6)), 2) % F, s[0])); last = f
    return sorted(o)
def enter(a, b, n=60):
    """phase of loop b that looks most like the first frame of a"""
    q = b.sample(np.arange(n) / n * b.F); w = np.ones(52); w[[i for k, i in IX.items() if "Hand" in k and k[-1].isdigit()]] = .05
    for k in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"): w[IX[k]] = 6
    A, B = a.heads()[0], q.heads(); v = (np.roll(B, -1, 0) - np.roll(B, 1, 0)) * n / b.T / 2; c = (((B - A) ** 2).sum(2) * w).sum(1) + (((.05 * v) ** 2).sum(2) * w).sum(1); return int(c.argmin()) / n, float(np.sqrt(c.min() / w.sum()))
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else M.HERE + "/export/ClownClips.json"; L = {}; rows = []
    for u, f in export.CLIPS.items():
        if os.path.exists(M.CLIPS + f + ".npz"): L[u] = M.load(f)
        else: print("  MISSING", u)
    for u, m in L.items():
        c = dict(name=u, seconds=round(m.T, 4), speed=round(float(m.speed), 3) if u in WALKS else 0.0, steps=[], enter=0.0); note = ""
        if u in WALKS:
            s = steps(m); c["steps"] = [round(f / m.F, 3) for f, _ in s]; note = " ".join("%s%.1f" % (k, f) for f, k in s); d = m.down
            if d is not None: want = sum(int((v & ~np.roll(v, 1)).sum()) for v in d.values()); note += "   (the clip's own contact track has %d)" % want
            assert c["speed"] > 0 and c["steps"], u + " needs a speed and steps"
        if u == "Patrol" and "Idle" in L: c["enter"], e = enter(L["Idle"], m); note += "   enter %.2f, joints %.0f cm off how he stands" % (c["enter"], e * 100)
        if u == "Swing": c["hit"] = HIT; k = int(round(HIT * FPS)); h = hold.head_of(m); v = np.linalg.norm(np.gradient(h, axis=0), axis=1) * FPS; z = hold.low_of(m); note = "at %.2f s the mallet's head is %.2f m ahead, its middle %.2f m high, %.1f m/s; fastest at %.2f s; lies on the floor from %s" % (HIT, -h[k, 1], h[k, 2], v[k], v[:60].argmax() / FPS, next(("%.2f s" % (f / FPS) for f in range(20, m.F) if z[f] < .01), "never"))
        rows.append(c); print("  %-8s %.3f s  %.1f m/s  steps %s  %s" % (u, c["seconds"], c["speed"], c["steps"], note))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); json.dump(dict(clips=rows), open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out); print("SAVED", out, len(rows), "clips")
