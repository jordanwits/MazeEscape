"""The Clown's boots on the floor: half a metre long, stiff, turned out. LIBRARY.md has an example for every function.

A foot on the floor is nailed to it with the real sole (cut out of cache/boots.npz, the finished boot): he rolls over the back edge of the heel, stands flat, rolls over the ball and, once the toe joint has bent 25 degrees, over the tip.
No point that touches ever slides, whatever the angle. In the air the foot follows the captured path, bent so that it leaves and meets the floor in place and in speed, and the long tip is kept off the floor by lifting the toes first.

  kn = feet.knees_out(m)                          where the captured knees look (before anything is changed)
  feet.lay(m, plan, speed)                        plan = {side: [step, ...]}; fills m.feet and m.down
  feet.settle(m, kn)                              hips under the legs' ceiling, then both legs with true knee hinges
  feet.walk(m, plan, speed) does the three.       feet.stand(m) for feet that stay where they are
A step: n0 = frame the boot touches, nd = frames it stays, x, y = the ankle there (as if flat), yaw = degrees added to the 24.7 he is turned out anyway, and what is in STEP below."""
import os
import numpy as np
from scipy.ndimage import maximum_filter1d
import motion as M
from motion import R, X, Y, Z, IX, TH, ss, unit, SIDES, FPS, Ro, gsmooth
TOE_MAX = 25.0                     # the boot bends no more than this over the ball
STEP = dict(strike=None,           # degrees the toes are up when he touches down (minus: ball first). None = as captured, 6 to 32
            slap=.10,              # seconds until the sole is flat
            heel_off=None,         # share of the stance after which the heel comes up. None = as captured
            toe_off=-38.0,         # angle of the boot when it leaves the floor
            push=1.6,              # 1 = the heel comes up evenly, 2 = late and fast
            pitch=None,            # {frame: degrees} or (F,): the angle while it stands, instead of all of the above (+ = toes up)
            lift=0.0,              # metres the ankle is carried higher on the way TO this step (his high knees)
            arc=1.0,               # share of the captured lift that is kept on that way
            clear=.022,            # least height of the sole on that way
            toes=0.0,              # degrees the toes are held up in the second half of that way
            wide=0.0,              # metres the foot swings outwards on that way
            ease=.7,               # frames the captured path in the air is evened out over (a fast swing of a half metre boot rattles otherwise)
            land=(0, .35, -1.0))   # speed at touch-down: sideways, share of the floor's speed, downwards (m/s)

# ---------------------------------------------------------------- the boot
def boot_mesh(real=False):
    """his left boot in BIND space (the T-pose has the same feet): the light finished one (cache/boots_lo.npz, for the previews), or real=True the fine one (cache/boots.npz); the prototype while they do not exist"""
    f = M.HERE + "/cache/" + ("boots.npz" if real else "boots_lo.npz"); ok = os.path.exists(f); d = np.load(f if ok else M.HERE + "/cache/proto_boot.npz"); co, t = d["co"].astype(float), d["tris"].astype(np.int32)
    if ok: k = co[:, 0] > 0; t = t[k[t].all(1)]; u, t = np.unique(t, return_inverse=True); co = co[u]; t = t.reshape(-1, 3).astype(np.int32)
    return co, t
def _sole_cut():
    """the points of the finished left boot that can meet the floor: co (n,3), toe (n,) = share of the toe bone as in its skin. Cut once out of boots.npz into cache/feet_sole.npz (again when the boot is newer): the hulls of the stiff and of the bending half, and the lowest point of every 7 mm"""
    f, o = M.HERE + "/cache/boots.npz", M.HERE + "/cache/feet_sole.npz"
    if not os.path.exists(f): co = boot_mesh(True)[0]; co = co[co[:, 2] < .13]; return co, boot_weights(co, "Left")[:, IX["LeftToeBase"]]
    if not os.path.exists(o) or os.path.getmtime(o) < os.path.getmtime(f):
        from scipy.spatial import ConvexHull
        d = np.load(f); co = d["co"].astype(float); k = (co[:, 0] > 0) & (co[:, 2] < .13); toe = d["W"][k][:, IX["LeftToeBase"]].astype(float); co = co[k]; S = M.sole("Left"); y = (co - S["back"]) @ S["dir"]; q = np.arange(len(co)); keep = [q[h][ConvexHull(co[h]).vertices] for h in (toe < .5, toe >= .5, (toe > .05) & (toe < .95))]
        c = np.floor(co[:, :2] / .007).astype(int); c = (c[:, 0] - c[:, 0].min()) * 4096 + c[:, 1] - c[:, 1].min(); i = np.lexsort((co[:, 2], c)); i = i[np.r_[True, np.diff(c[i]) != 0]]; keep.append(i[co[i, 2] < .045]); i = np.unique(np.concatenate(keep)); np.savez(o[:-4] + ".tmp.npz", co=co[i], toe=toe[i]); os.replace(o[:-4] + ".tmp.npz", o)
    d = np.load(o); return d["co"], d["toe"]
def boot_weights(co, side):
    """clown-garments.md 2e: everything in front of the ball bends with the toes, the shaft gives a little with the shin"""
    S = M.sole(side); y = (co - S["back"]) @ S["dir"]; toe = ss((y - .285) / .115); shin = .75 * ss((co[:, 2] - .20) / .12) * ss((.24 - y) / .04); W = np.zeros((len(co), M.N)); W[:, IX[side + "ToeBase"]] = toe; W[:, IX[side + "Leg"]] = shin; W[:, IX[side + "Foot"]] = 1 - toe - shin; return W
_FT = {}
def _sole_mesh(sd, real=False):
    """points of the boot that can touch the floor, as offsets from the ankle and from the toe joint, with their shares. real=True: every point of the fine boot instead of the few thousand that matter"""
    if (sd, real) not in _FT:
        if real: d = np.load(M.HERE + "/cache/boots.npz"); co = d["co"].astype(float); k = (co[:, 0] * (1 if sd == "Left" else -1) > 0) & (co[:, 2] < .13); co, wt = co[k], d["W"][k][:, IX[sd + "ToeBase"]].astype(float)
        else: co, wt = _sole_cut(); co = co * (1 if sd == "Left" else -1, 1, 1)
        _FT[sd, real] = (co - TH[IX[sd + "Foot"]], co - TH[IX[sd + "ToeBase"]], (1 - wt)[:, None], wt[:, None])
    return _FT[sd, real]
def sole_points(sd, DF, DT, real=False):
    """those points relative to the ankle for one turn of foot and toes"""
    a, b, wf, wt = _sole_mesh(sd, real); return wf * (a @ DF.T) + wt * (b @ DT.T + DF @ M.OFF[IX[sd + "ToeBase"]])
def lowest(sd, DF, DT, real=False): return np.array([sole_points(sd, a, b, real)[:, 2].min() for a, b in zip(DF, DT)])
def foot_turn(sd, yaw, pitch, roll=0.0):
    """turn of a foot: heading yaw (0 = as in the T-pose; + = to his left), then toes up by pitch about the boot's own width, then rolled onto its outer edge"""
    d = M.sole(sd)["dir"]; g = 1 if sd == "Left" else -1; yaw, pitch, roll = np.broadcast_arrays(*[np.atleast_1d(np.asarray(q, float)) for q in (yaw, pitch, roll)]); Y_ = R(Z, yaw); f = Y_ @ d; n = Y_ @ np.cross(d, Z); return M.about(n, pitch) @ M.about(-f, roll * g) @ Y_
def toe_rule(P):
    """angle of the toes on the floor for the boot's angle P: flat until the boot has bent TOE_MAX over the ball, then they roll with it"""
    P = np.asarray(P, float); q = -P - TOE_MAX; return np.where(P >= 0, P, -4.0 * np.logaddexp(0, q / 4.0) * ss(-P / 12))
_RL = {}
def _roll():
    """the rolling boot, worked out once on the mesh: for every angle how far the ankle has travelled along the boot (against flat) and how high it stands, while the point that touches never slides"""
    if not _RL:
        a, b, wf, wt = _sole_mesh("Left"); d = M.sole("Left")["dir"]; h = .25; g = {}
        def pose(p): return sole_points("Left", foot_turn("Left", 0, p)[0], foot_turn("Left", 0, toe_rule(p))[0])
        q0 = pose(0.0); g[0.0] = (0.0, -q0[:, 2].min())
        for sg, top in ((1, 50), (-1, 75)):
            q, s = q0, 0.0; w = wf[:, 0] if sg > 0 else wt[:, 0]
            for i in range(1, int(top / h) + 1): p = sg * i * h; n = pose(p); z = q[:, 2] + n[:, 2]; k = np.nonzero(z < z.min() + .0006)[0]; j = k[np.argmax(w[k])]; s -= (n[j] - q[j]) @ d; g[p] = (s, -n[:, 2].min()); q = n
        k = np.array(sorted(g)); _RL.update(p=k, s=np.array([g[a][0] for a in k]), z=np.array([g[a][1] for a in k]))
    return _RL["p"], _RL["s"], _RL["z"]
def planted(sd, x, y, yaw, P, run=0.0):
    """ankle (n,3), turn of foot and of toes for a boot that stands: x, y = where the ankle is when the sole is flat, P (n,) = its angle (+ = toes up), run (n,) = how far the floor has run back since"""
    P = np.atleast_1d(np.asarray(P, float)); p, s, z = _roll(); DF, DT = foot_turn(sd, yaw, P), foot_turn(sd, yaw, toe_rule(P)); d = foot_turn(sd, yaw, 0.0)[0] @ M.sole(sd)["dir"]; A = np.array([x, y, 0.]) + np.outer(np.interp(P, p, s), d) + np.outer(np.broadcast_to(run, len(P)), Y); A[:, 2] = np.interp(P, p, z); return A, DF, DT

# ---------------------------------------------------------------- laying the feet
def _captured(m, sd):
    """angle of the sole (+ = toes up) and heading in the capture"""
    D = m.D[:, IX[sd + "Foot"]]; return np.degrees(np.arcsin(np.clip((D @ M.sole(sd)["dir"])[:, 2], -1, 1))), np.degrees(np.unwrap(np.radians(M.foot_yaw(D))))
def _stance(m, sd, s, cap, first, last):
    """angle of the boot for frames n0 .. n0 + nd of one step (nd + 1 values, plus one a millisecond before the end)"""
    n = s["nd"]; t = np.r_[np.arange(n + 1), n - .03] / FPS; dur = n / FPS; ff = s["n0"] + t * FPS; at = lambda v, f: np.interp(f, np.arange(-m.F, 2 * m.F), np.tile(v, 3)) if m.loop else np.interp(f, np.arange(m.F), v)
    if s["pitch"] is not None: return M.curve(s["pitch"], ff, m.F if m.loop else None) if isinstance(s["pitch"], dict) else at(np.asarray(s["pitch"], float), ff)
    mid = np.median(at(cap, s["n0"] + np.linspace(.3, .5, 9) * n)); c = at(cap, ff) - mid; P = np.zeros(len(t))
    if not first: k = np.clip(c[0], 6, 32) if s["strike"] is None else s["strike"]; P += k * (1 - np.clip(t / max(s["slap"], 1e-3), 0, 1)) ** 1.5
    if not last:
        h = s["heel_off"]
        if h is None: up = np.nonzero((c < -4) & (t > .3 * dur))[0]; h = np.clip(t[up[0]] / dur if len(up) else .6, .35, .75)
        P += s["toe_off"] * np.clip((t / dur - h) / (1 - h), 0, 1) ** s["push"]
    return P
def lay(m, plan, speed=None):
    """the feet of a whole clip, loop or not. A one-shot may begin and end with a foot in the air: there it goes over into the captured path. m.feet[side] = dict(ankle, foot, toe, down, pitch), m.down"""
    speed = m.speed if speed is None else speed; H = m.heads(); F = m.F; out = {}
    for sd, g in SIDES:
        i = IX[sd + "Foot"]; cap, head = _captured(m, sd); C = H[:, i]; A = C.copy(); P = cap.copy(); PT = cap.copy(); YW = head.copy(); dn = np.zeros(F, bool); st = [{**STEP, **s} for s in plan.get(sd, [])]; B = []; W = (lambda k: k % F) if m.loop else (lambda k: k)
        for j, s in enumerate(st):
            first = not m.loop and s["n0"] <= 0; last = not m.loop and s["n0"] + s["nd"] >= F - 1; whole = s["nd"] >= F; p = _stance(m, sd, s, cap, first or whole, last or whole); t = np.r_[np.arange(s["nd"] + 1), s["nd"] - .03] / FPS
            a, _, _ = planted(sd, s["x"], s["y"], s["yaw"], p, t * speed); q = toe_rule(p); k = s["n0"] + np.arange(s["nd"] + (0 if whole else 1)); ok = np.ones(len(k), bool) if m.loop else (k >= 0) & (k < F); k_ = W(k[ok]); n = len(k); A[k_], P[k_], PT[k_], YW[k_], dn[k_] = a[:n][ok], p[:n][ok], q[:n][ok], s["yaw"], True
            B.append(dict(a0=a[0], a1=a[-2], v1=(a[-2] - a[-1]) / .001, p0=p[0], p1=p[-2], q1=q[-2], dp1=(p[-2] - p[-1]) / .001, dp0=(p[1] - p[0]) * FPS if len(p) > 2 else 0, whole=whole))
        gaps = [(j, (j + 1) % len(st)) for j in range(len(st))] if m.loop else [(-1, 0)] * bool(st) + [(j, j + 1) for j in range(len(st) - 1)] + [(len(st) - 1, None)] * bool(st)
        for a, b in gaps:
            if m.loop and B[a]["whole"]: continue
            if a == -1: k0, k1 = 0, st[b]["n0"]                              # in the air at the start
            elif b is None: k0, k1 = st[a]["n0"] + st[a]["nd"], F - 1        # in the air at the end
            else: k0, k1 = st[a]["n0"] + st[a]["nd"], st[b]["n0"]; k1 += F * int(np.ceil((k0 + 1 - k1) / F)) if m.loop else 0
            if k1 <= k0: continue
            k = np.arange(k0, k1 + 1); kw = W(k); n = k1 - k0; w = (k - k0) / n; Ts = n / FPS; e = st[b] if b is not None else STEP; h00 = 2 * w ** 3 - 3 * w ** 2 + 1; h10 = w ** 3 - 2 * w ** 2 + w; h01 = 1 - h00; h11 = w ** 3 - w ** 2; c = C[kw].copy(); vs, ve = (c[1] - c[0]) * FPS, (c[-1] - c[-2]) * FPS; q = cap[kw]; yc = head[kw]
            c[:, 2] -= (1 - e["arc"]) * np.maximum(c[:, 2] - np.interp(w, [0, 1], [c[0, 2], c[-1, 2]]), 0); p, pp, yw, tq = c.copy(), q.copy(), yc.copy(), np.zeros(n + 1)
            if a >= 0: o = B[a]; p += np.outer(h00, o["a1"] - c[0]) + np.outer(h10, (o["v1"] - vs) * Ts); pp += h00 * (o["p1"] - q[0]) + h10 * np.clip(.6 * o["dp1"] - (q[1] - q[0]) * FPS, -400, 400) * Ts; tq += (o["q1"] - o["p1"]) * (1 - ss(w / .45)); yw += h00 * (st[a]["yaw"] - yc[0])
            if b is not None: z = B[b]; p += np.outer(h01, z["a0"] - c[-1]) + np.outer(h11, (np.asarray(e["land"], float) * (1, speed, 1) - ve) * Ts); pp += h01 * (z["p0"] - q[-1]) + h11 * np.clip(.5 * z["dp0"] - (q[-1] - q[-2]) * FPS, -400, 400) * Ts; yw += h01 * (e["yaw"] - yc[-1])
            if a >= 0 and b is not None: ref = np.interp(w, [0, 1], [yc[0], yc[-1]]); yw = st[a]["yaw"] * h00 + e["yaw"] * h01 + np.clip(yc - ref, -14, 14)
            bell = np.sin(np.pi * np.clip(w, 0, 1)) ** 2; p[:, 2] += e["lift"] * bell; p[:, 0] += g * e["wide"] * bell; pp += e["toes"] * np.sin(np.pi * np.clip((w - .35) / .65, 0, 1)) ** 2; pp = np.clip(pp, -68, 48); inside = slice(1 if a >= 0 else 0, -1 if b is not None else None); ramp = np.clip(np.minimum(w / .3 if a >= 0 else 1, (1 - w) / .15 if b is not None else 1), 0, 1)
            if e["ease"] and n > 3: odd = lambda v: np.concatenate([2 * v[:1] - v[4:0:-1], v, 2 * v[-1:] - v[-2:-6:-1]]); p = gsmooth(odd(p), e["ease"], False)[4:-4]; pp = gsmooth(odd(pp), e["ease"], False)[4:-4]
            for r in range(4):          # the tip first by lifting the toes, the rest by lifting the foot
                fd, td = foot_turn(sd, yw, pp), foot_turn(sd, yw, pp + tq); lo = lowest(sd, fd, td) + p[:, 2]; miss = np.maximum(e["clear"] * ramp - lo, 0)
                if miss[inside].max(initial=0) < 5e-4: break
                s_ = np.maximum(miss, gsmooth(miss, 1.0, False)); tip = pp < 3; pp[inside] += (np.degrees(s_ * .55 / .38) * tip * (r < 3))[inside]; p[inside, 2] += (s_ * np.where(tip & (r < 3), .45, 1.0))[inside]
            A[kw[inside]], P[kw[inside]], PT[kw[inside]], YW[kw[inside]] = p[inside], pp[inside], (pp + tq)[inside], yw[inside]
        out[sd] = dict(ankle=A, foot=foot_turn(sd, YW, P), toe=foot_turn(sd, YW, PT), down=dn, pitch=P, toe_pitch=PT, yaw=YW)
    m.speed = speed; m.feet = out; m.down = {sd: out[sd]["down"].copy() for sd, _ in SIDES}; ph = lambda k: round(float(k) / F % 1, 4) if m.loop else round(float(k) / FPS, 3)
    m.notes["contact"] = {sd: [[ph(s["n0"]), ph(s["n0"] + s["nd"])] for s in plan.get(sd, [])] for sd, _ in SIDES}; return m                 # phases of a loop, seconds of a one-shot: links.py and the footstep sounds read them

# ---------------------------------------------------------------- knees and hips
def knees_out(m, k=1.0, lo=-8, hi=40):
    """where the captured kneecaps look, degrees outwards (F,). Ask before the legs are touched"""
    o = {}
    for sd, g in SIDES: v = (m.D[:, IX[sd + "UpLeg"]] + m.D[:, IX[sd + "Leg"]]) @ -Y; a = g * np.degrees(np.unwrap(np.arctan2(v[:, 0], -v[:, 1]))); o[sd] = np.clip(gsmooth(a, 1.0, m.loop) * k, lo, hi)
    return o
KNEE_T = {sd: unit(np.array((.20 * g, -1, 0.))) for sd, g in SIDES}
def solve_legs(m, knee=None, soft=.985):
    """both legs onto m.feet. knee = {side: degrees outwards the kneecap looks}, number or per frame. Thigh and shin share one hinge, so the knee never twists and never bends backwards. m.knees = its bend, m.leg_short = metres that are missing"""
    knee = knees_out(m) if knee is None else knee; m.knees, m.leg_short = {}, {}
    for sd, g in SIDES:
        f = m.feet[sd]; H = m.heads(); a = H[:, IX[sd + "UpLeg"]]; la, lb = M.THIGH[sd], M.SHIN[sd]; far = la + lb; v = f["ankle"] - a; d = np.linalg.norm(v, axis=1); u = v / d[:, None]; lim = far * soft; d2 = np.where(d > lim, lim + (far * .9995 - lim) * (1 - np.exp(-(d - lim) / (far * .9995 - lim))), d); d2 = np.maximum(d2, .32); k = np.radians(np.broadcast_to(knee[sd], m.F)); pole = np.stack([g * np.sin(k), -np.cos(k), 0 * k], 1)
        # a thigh that points where the kneecap looks leaves the pole without a side: then the knee goes up
        up = np.clip(((pole * u).sum(1) - .80) / .2, 0, 1)[:, None]; pole = pole * (1 - up) + Z * up
        p = unit(pole - (pole * u).sum(1, keepdims=True) * u); x = (la ** 2 - lb ** 2 + d2 ** 2) / (2 * d2); y = np.sqrt(np.maximum(la ** 2 - x ** 2, 0)); K = a + u * x[:, None] + p * y[:, None]; E = a + u * d2[:, None]; hinge = np.cross(u, p)
        for bone, frm, to, nxt in (("UpLeg", a, K, "Leg"), ("Leg", K, E, "Foot")):
            i = IX[sd + bone]; ax = unit(TH[IX[sd + nxt]] - TH[i]); fw = unit(KNEE_T[sd] - (KNEE_T[sd] @ ax) * ax); B = np.stack([ax, fw, np.cross(ax, fw)], 1); n = unit(to - frm); fw2 = np.cross(-hinge, n); fw2 = unit(fw2 * np.sign((fw2 * p).sum(1, keepdims=True))); m.D[:, i] = np.stack([n, fw2, np.cross(n, fw2)], 2) @ B.T
        m.D[:, IX[sd + "Foot"]] = f["foot"]; m.D[:, IX[sd + "ToeBase"]] = f["toe"]; m.leg_short[sd] = np.linalg.norm(E - f["ankle"], axis=1); m.knees[sd] = np.degrees(np.arccos(np.clip((la ** 2 + lb ** 2 - d2 ** 2) / (2 * la * lb), -1, 1)))
    return m
def ceiling(m, reach=.985, stance_only=False):
    """how high the hips may be (F,) so that the legs reach their feet without straightening further than reach"""
    H = m.heads(); c = np.full(m.F, 9.0)
    for sd, _ in SIDES: f = m.feet[sd]; a = H[:, IX[sd + "UpLeg"]]; far = reach * (M.THIGH[sd] + M.SHIN[sd]); hz = np.hypot(*(f["ankle"] - a)[:, :2].T); z = f["ankle"][:, 2] + np.sqrt(np.maximum(far ** 2 - hz ** 2, .01)) + (m.hips[:, 2] - a[:, 2]); c = np.minimum(c, np.where(f["down"] | (not stance_only), z, 9))
    return c
def softmin(a, b, k=.02):
    """the smaller of the two without a corner: k = metres over which it rounds"""
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def lowered(h, c, s=2.0, loop=True):
    """hips that stay below the ceiling c without a jolt: what has to go is taken off over some frames before and after as well"""
    return h - gsmooth(maximum_filter1d(np.maximum(h - c, 0), 2 * int(2 * s) + 1, mode="wrap" if loop else "nearest"), s, loop)
def settle(m, knee=None, reach=.985, soft=2.0, tall=0.0):
    """hips below the ceiling of both legs, then the legs. tall 0..1 = how far the hips are pulled UP towards the ceiling (a light man walks on straight legs; captures of heavier ones sit too low)"""
    knee = knees_out(m) if knee is None else knee; c = ceiling(m, reach)
    if tall: lift = np.maximum(gsmooth(c, 2.5, m.loop) - m.hips[:, 2], 0); m.hips[:, 2] += tall * lift.mean() + .5 * tall * (lift - lift.mean())
    want = m.hips[:, 2].copy(); m.hips[:, 2] = lowered(want, c, soft, m.loop); m.notes["hips_lowered_mm"] = round(float((want - m.hips[:, 2]).max() * 1e3)); return solve_legs(m, knee)
def walk(m, plan, speed, knee=None, reach=.985, tall=0.0):
    """lay, settle and legs in one go. knee = degrees added outwards {side: ...}"""
    kn = knees_out(m); kn = {s: kn[s] + (knee or {}).get(s, 0) for s in kn}; lay(m, plan, speed); return settle(m, kn, reach, tall=tall)
def stand(m, xy=None, yaw=None, pitch=None, knee=None, reach=.985):
    """both boots stay where they are: xy = {side: (x, y)} of the ankles, yaw = {side: degrees}, pitch = {side: {frame: degrees} or (F,)}: + rocks him back on the heel, - lifts the heel, the point on the floor stays put. knee = {side: degrees outwards}"""
    xy, yaw, pitch = {**M.STAND_XY, **(xy or {})}, {**M.STAND_YAW, **(yaw or {})}, pitch or {}; kn = knees_out(m) if knee is None else knee; n = m.F
    lay(m, {sd: [dict(n0=0, nd=n if m.loop else n - 1, x=xy[sd][0], y=xy[sd][1], yaw=yaw[sd], pitch=pitch.get(sd, np.zeros(n)))] for sd, _ in SIDES}, 0.0) if n > 1 else _still(m, xy, yaw, pitch); return settle(m, kn, reach)
def _still(m, xy, yaw, pitch):
    m.feet = {}
    for sd, _ in SIDES: P = np.broadcast_to(np.asarray(pitch.get(sd, 0.0), float), (1,)); a, f, t = planted(sd, *xy[sd], yaw[sd], P); m.feet[sd] = dict(ankle=a, foot=f, toe=t, down=np.ones(1, bool), pitch=P, toe_pitch=toe_rule(P), yaw=np.full(1, float(yaw[sd])))
    m.down = {sd: np.ones(1, bool) for sd, _ in SIDES}

# ---------------------------------------------------------------- measuring
def seg_dist(a0, a1, b0, b1):
    """distance between two line pieces, any number of them at once (...,3), and where on each (0..1)"""
    u, v, w = a1 - a0, b1 - b0, a0 - b0; a, b, c, d, e = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1), (u * w).sum(-1), (v * w).sum(-1); D = a * c - b * b; s = np.where(D > 1e-9, np.clip((b * e - c * d) / np.where(D > 1e-9, D, 1), 0, 1), 0.0)
    t = np.where(c > 1e-12, (b * s + e) / np.where(c > 1e-12, c, 1), 0.0); t2 = np.clip(t, 0, 1); s = np.where(a > 1e-12, np.clip((b * t2 - d) / np.where(a > 1e-12, a, 1), 0, 1), 0.0); return np.linalg.norm(a0 + u * s[..., None] - b0 - v * t2[..., None], axis=-1), s, t2
def boot_caps(sd):
    """the boot as round-ended bars in the T-pose: [(name, bone, a, b, radius)]"""
    S = M.sole(sd); o = TH[IX[sd + "Foot"]] * (1, 1, 0); q = lambda y, z: o + S["dir"] * y + Z * z; return [("boot", sd + "Foot", q(-.043, .062), q(.20, .062), .062), ("bulb", sd + "ToeBase", q(.295, .100), q(.312, .100), .101), ("shaft", sd + "Foot", q(.0, .12), q(.0, .30), .073)]
def apart(m):
    """room between the two boots (and the boots and the other shin), metres per frame; below 0 they cut each other"""
    P = {sd: [(m.point(b, x0), m.point(b, x1), r) for _, b, x0, x1, r in boot_caps(sd)] for sd, _ in SIDES}; H = m.heads(); best = np.full(m.F, 9.0)
    for a0, a1, r in P["Left"]:
        for b0, b1, q in P["Right"]: best = np.minimum(best, seg_dist(a0, a1, b0, b1)[0] - r - q)
    for s, o in (("Left", "Right"), ("Right", "Left")):
        for a0, a1, r in P[s]: best = np.minimum(best, seg_dist(a0, a1, H[:, IX[o + "Leg"]], H[:, IX[o + "Foot"]])[0] - r - .055)
    return best
def check(m, real=False):
    """the boots measured on their mesh, in mm and degrees: worst slide of a standing boot per frame, lowest point ever, height while down, room under the sole in mid-air, bend of the toes, room between the boots, knee angles, missing leg length. Works on loaded clips (m.down)"""
    r = {}; H = m.heads(); F = m.F; dn = m.down or {sd: np.ones(F, bool) for sd, _ in SIDES}
    for sd, _ in SIDES:
        i, j = IX[sd + "Foot"], IX[sd + "ToeBase"]; p = np.array([sole_points(sd, m.D[f, i], m.D[f, j], real) + H[f, i] for f in range(F)]); lo = p[..., 2].min(1); d = dn[sd]; sl = [0.0]
        for a in range(F if m.loop else F - 1):
            b = (a + 1) % F
            if d[a] and d[b]: z = np.maximum(p[a, :, 2], p[b, :, 2]); k = z < max(z.min() + .0015, .0015); v = (p[b, k] - p[a, k])[:, :2] - (0, m.speed / FPS); sl.append(float(np.median(np.linalg.norm(v, axis=1))) * 1e3)
        air = ~d & ~np.roll(d, 1) & ~np.roll(d, -1) & ~np.roll(d, 2) & ~np.roll(d, -2); toe = np.degrees((Ro.from_matrix(m.D[:, i]).inv() * Ro.from_matrix(m.D[:, j])).magnitude()); K = H[:, IX[sd + "Leg"]]; u, v = unit(H[:, IX[sd + "UpLeg"]] - K), unit(H[:, i] - K); kn = np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1)))
        back = ((H[:, IX[sd + "Leg"]] - (H[:, IX[sd + "UpLeg"]] + H[:, i]) / 2) * (m.D[:, IX[sd + "UpLeg"]] @ KNEE_T[sd])).sum(1)
        r[sd] = dict(slide=round(max(sl), 1), lowest=round(lo.min() * 1e3, 1), down_height=round(lo[d].max() * 1e3, 1) if d.any() else None, air_least=round(lo[air].min() * 1e3) if air.any() else None, toe_bend=round(toe.max(), 1), knee=(round(kn.min()), round(kn.max())), knee_backwards=bool(back.min() < -.003))
        if getattr(m, "leg_short", None) and len(m.leg_short[sd]) == F: r[sd]["leg_short"] = round(float(m.leg_short[sd].max()) * 1e3, 1)
    a = apart(m); r["boots_apart"] = (round(a.min() * 1e3), int(a.argmin())); return r
