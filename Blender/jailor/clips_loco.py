"""The Jailor's locomotion: patrol (2.2 m/s), chase (4.0 m/s) and the running jump.

python clips_loco.py [names...] [--novideo] writes cache/clips/<name>.npz, renders/anim_<name>.png and .mp4 and prints the checks.

The motion is the capture. Every joint keeps its captured curve; his hunch, his crouch, the way he carries arms and head are constant turns laid under it (offs()).
Both loops hold two different strides: the second one takes part of its curves from another capture of the same gait (borrow()), lands on other frames, drags a foot, and he carries himself differently in it (the _SECOND tables).
The arms swing as captured; lay_arms() only turns the line they swing along, so that they pass beside the thighs and stay inside the corridor.
Only the feet are laid by hand: a foot on the ground is nailed (heel, sole, ball, toe tip, on the real mesh of his sole) to a floor that runs back at the code's speed,
in the air it follows the captured path, and the hips ride as captured unless a leg cannot reach."""
import sys, json
import numpy as np
import motion as M
from motion import R, X, Y, Z, IX, TH, ss, curve, mix, unit
MUT, RUN, WALK, JUMP, ZRUN, BOMB, ZWALK = "X_Animations_Mutant_MutantWalk", "C_run", "C_walk", "C_jump", "A_Assets_Prefabs_Enemies_Dungeon_Zombie_ZombieRun", "A_Assets_Prefabs_Enemies_Carnival_Bomber_Animations_Running", "X_Animations_Mutant_ZombieWalk"
FPS = 30.0; SIDES = (("Left", 1), ("Right", -1)); TRUNK = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"); ARM = ("Shoulder", "Arm", "ForeArm", "Hand")

# ---- small tools
def clean(m):
    """true turns again. The captured turns are only exact to 4e-6 (float32) and every turn()/set_local() of motion.py doubles or triples that error, so without this the fingers grow within a dozen edits"""
    m.D = M.Ro.from_matrix(m.D.reshape(-1, 3, 3)).as_matrix().reshape(m.D.shape); return m
def take(key, loop=False): return clean(M.take(key, loop))
def softmin(a, b, k):
    """the smaller of the two, without a corner: k = metres over which it rounds"""
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def lean(D):
    """how far a bone's own up axis tips forward, degrees"""
    u = D @ Z; return np.degrees(np.arctan2(-u[..., 1], u[..., 2]))
def resample(m, at):
    """poses at fractional frames through a spline, so that a slowed capture has no kinks at its own frames"""
    from scipy.interpolate import CubicSpline
    q = M.Ro.from_matrix(m.D.reshape(-1, 3, 3)).as_quat().reshape(m.F, M.N, 4)
    for f in range(1, m.F): q[f] *= np.where((q[f] * q[f - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    h = m.hips; at = np.asarray(at, float)
    if m.loop: n = m.F; e = np.where((q[0] * q[-1]).sum(-1, keepdims=True) < 0, -1, 1); p = 6; q = np.concatenate([q[-p:] * e, q, q[:p] * e]); h = np.concatenate([h[-p:], h, h[:p]]); k = np.arange(-p, n + p); at = at % n
    else: k = np.arange(m.F); at = np.clip(at, 0, m.F - 1)
    D = M.Ro.from_quat(unit(CubicSpline(k, q, axis=0)(at)).reshape(-1, 4)).as_matrix().reshape(len(at), M.N, 3, 3); r = M.Motion(D, CubicSpline(k, h, axis=0)(at), m.loop, m.speed, m.name); r.notes = dict(m.notes); return r
def local(m, b): return m.D[:, 0].copy() if b == "Hips" else m.local(b)
def set_local(m, b, L):
    if b == "Hips": return m.turn("Hips", L @ m.D[:, 0].transpose(0, 2, 1))
    return m.set_local(b, L)
def swing(L):
    """a joint's curve: its mean and how far it is turned from it, as a vector in its own axes"""
    a = M.Ro.from_matrix(L).mean().as_matrix(); return a, M.Ro.from_matrix(a.T @ L).as_rotvec()
def offs(m, b, axis, deg):
    """a constant (or very slow) turn laid under a joint's captured movement, in the joint's own T-pose axes. The arm lies along x there: Z = forward and back, Y = up and down, X = twist"""
    return set_local(m, b, local(m, b) @ R(axis, np.broadcast_to(np.asarray(deg, float), m.F)))
def borrow(m, b, bones, w):
    """in these joints a share w (F,) of the movement comes from another capture of the same gait; the mean pose stays"""
    for j in bones:
        a, v = swing(local(m, j)); _, u = swing(local(b, j)); set_local(m, j, a @ M.Ro.from_rotvec(v + (u - v) * np.broadcast_to(w, m.F)[:, None]).as_matrix())
    return m
def amp(m, bones, k):
    """larger or smaller captured movement about its own mean; k a number or per frame"""
    for j in bones: a, v = swing(local(m, j)); set_local(m, j, a @ M.Ro.from_rotvec(v * np.broadcast_to(k, m.F)[:, None]).as_matrix())
    return m
def lag(m, b, frames):
    """overlap: this joint's own movement comes later by so many frames (loops)"""
    L = local(m, b); q = M.Motion(np.repeat(L[:, None], M.N, 1), m.hips, True); return set_local(m, b, resample(q, np.arange(m.F) - frames).D[:, 0])
def strides(key, lands, F, down):
    """a loop of len(down) strides out of a one-stride capture. lands = captured frames where the left and the right heel meet the floor, down = [(left, right), ...] frames of the clip where they shall. Time runs a little unevenly in between"""
    m = take(key, True); n = m.F; o, c = [], []
    for s, (a, b) in enumerate(down): o += [a, b]; c += [lands[0] + s * n, lands[1] + s * n + (n if lands[1] < lands[0] else 0)]
    rate = len(down) * n / F; f = np.arange(F); d = curve({a: b - a * rate for a, b in zip(o, c)}, f, loop=F); r = resample(m, f * rate + d); r.at = (f * rate + d) % n; return r
def slow(F, *k):
    """slow periodic envelope through (frame, value) pairs"""
    return curve({a: v for a, v in k}, np.arange(F), loop=F)
def live_fingers(m, sd, open_=0.0, k=1.0, late=2.0):
    """fingers are thrown by the hand: they trail when the hand is pulled away and close when it slows down in front. The signal is the hand's own acceleration in the clip, so nothing repeats that does not repeat in the arm.
    open_ = degrees every joint is opened (+) or closed (-) against the capture, k = degrees of movement, late = frames until the knuckles answer, middle joints and tips and the little finger come later still"""
    g = 1 if sd == "Left" else -1; i = IX[sd + "Hand"]; H = m.heads(); c = H[:, IX["Spine2"]]; p = H[:, IX[sd + "HandMiddle1"]] - c; md = "wrap" if m.loop else "nearest"; n = lambda a: M.gsmooth(a, 1.2, m.loop)
    v = np.gradient(np.concatenate([p[-3:], p, p[:3]]) if m.loop else p, axis=0) * FPS; v = v[3:-3] if m.loop else v; palm = m.D[:, i] @ np.array((0, 0, -1.0)); s = n((v * palm).sum(1)); s = s / max(np.abs(s).max(), 1e-6)          # + = the palm leads: the air and their own weight open the fingers
    f = np.arange(m.F, dtype=float); at = lambda d: np.interp((f - d) % m.F, np.r_[f, m.F], np.r_[s, s[0]]) if m.loop else np.interp(f - d, f, s)
    for a, (fi, more) in enumerate((("Index", 0), ("Middle", .4), ("Ring", .9), ("Pinky", 1.5))):
        for j, w in ((1, .8), (2, 1.0), (3, .7)): offs(m, "%sHand%s%d" % (sd, fi, j), Y, -g * (open_ * w + k * w * (.8 + .15 * a) * at(late + more + .8 * (j - 1))))
    for j, w in ((2, .5), (3, .6)): offs(m, "%sHandThumb%d" % (sd, j), np.array((.10, .55 * g, .83 * g)), -(open_ + k * at(late + .5 * j)) * w)
    return m

# ---- the foot on the floor
_FT = {}
def _foot_mesh(sd):
    """sole points of the real foot, as offsets from ankle and toe joint in the T-pose"""
    if sd not in _FT:
        co, _ = M.body.load(1); W = M.body.weights_for(co); q = M.body.t_pose().skin(co, W); wf, wt = W[:, IX[sd + "Foot"]], W[:, IX[sd + "ToeBase"]]; k = (wf + wt > .8) & (q[:, 2] < .10); s = wf[k] + wt[k]
        x = M.BD[IX[sd + "Foot"]].T; _FT[sd] = (q[k] - TH[IX[sd + "Foot"]], q[k] - TH[IX[sd + "ToeBase"]], (wf[k] / s)[:, None], (wt[k] / s)[:, None])
    return _FT[sd]
def _sole_pts(sd, DF, DT):
    a, b, wf, wt = _foot_mesh(sd); off = M.OFF[IX[sd + "ToeBase"]]; return wf * (a @ DF.T) + wt * (b @ DT.T + DF @ off)
def foot_turn(sd, yaw, pitch, roll=0.0):
    """turn of a foot: heading yaw (0 = as in the T-pose, 25 degrees out), then toes up by pitch about the foot's own width, then rolled onto its outer edge"""
    d = M.sole(sd)["dir"]; g = 1 if sd == "Left" else -1; Y_ = M.Ro.from_euler("z", np.atleast_1d(yaw)[:, None], degrees=True).as_matrix(); n = np.cross(d, Z); f = Y_ @ d; n = Y_ @ n; r = np.broadcast_to(roll, len(Y_)) * g
    return M.Ro.from_rotvec(np.radians(np.broadcast_to(pitch, len(Y_)))[:, None] * n).as_matrix() @ M.Ro.from_rotvec(np.radians(r)[:, None] * -f).as_matrix() @ Y_

_RL = {}
def _heel_roll(sd):
    """how far the ankle travels (metres, against the way he looks) while the heel rolls up from flat to n degrees without slipping: the lowest point of the real sole never moves"""
    if sd not in _RL:
        a, b, wf, wt = _foot_mesh(sd); d = M.sole(sd)["dir"]; dp = .5; s = [0.0]; pts = _sole_pts(sd, *[foot_turn(sd, 0, 0.0)[0]] * 2)
        for p in np.arange(dp, 50, dp): D = foot_turn(sd, 0, p)[0]; q = _sole_pts(sd, D, D); i = np.argmin(q[:, 2] + pts[:, 2]); s.append(s[-1] - (q[i] - pts[i]) @ d); pts = q
        _RL[sd] = (np.arange(len(s)) * dp, np.array(s))
    return _RL[sd]
def nailed(sd, t, dur, speed, y, x, yaw, pitch, toe_roll=.07, toe_end=-22.0):
    """ankle, foot and toe turns at times t (s, 0 = heel touches, dur = toe tip leaves) for a foot nailed to the running floor, with the captured pitch of the sole (degrees at the times t, + = toes up).
    y, x = where the ankle is at touch-down. Toes up: he rolls over the heel, heel up: over the toe tip. The height comes from the mesh, so whatever part of the sole is lowest rests exactly on the floor"""
    P = np.asarray(pitch, float); tr = np.clip((t - (dur - toe_roll)) / toe_roll, 0, 1); PT = np.where(P > 0, P, np.maximum(toe_end * tr ** 1.5, P)); yw = np.full(len(t), float(yaw)); DF = foot_turn(sd, yw, P); DT = foot_turn(sd, yw, PT); j = IX[sd + "ToeBase"]
    flat = foot_turn(sd, yw[:1], 0.0)[0]; tip = M.sole(sd)["toe"] - TH[j]; d = flat @ M.sole(sd)["dir"]; g, r = _heel_roll(sd); k = int(np.argmin(np.abs(t))); base = np.array([x, y, 0]) - d * np.interp(max(P[k], 0), g, r) + np.outer(t, (0, speed, 0))
    A = np.where((P > 0)[:, None], base + np.outer(np.interp(np.maximum(P, 0), g, r), d), base + flat @ M.OFF[j] + flat @ tip - DT @ tip - DF @ M.OFF[j]); A[:, 2] = -np.array([_sole_pts(sd, a, b)[:, 2].min() for a, b in zip(DF, DT)]); return A, DF, DT, P, PT
def lay_feet(m, plan, speed):
    """feet of a loop with any number of steps. plan = {side: [step, ...]}, step = dict(n0 = frame of touch-down, nd = frames on the floor, x, y = where the ankle comes down, yaw, strike, push = shares of the captured angle of the sole when the heel comes down and when it leaves,
    low = share of the captured lift that is lost on the way to this step, clear = least height of the sole, land = speed at touch-down (x, share of the floor's speed, z)).
    In the air the foot follows the captured path relative to the hips, bent so that it leaves and meets the floor in place and in speed."""
    H = m.heads(); F = m.F; out = {}; eps = 1e-3
    for sd, g in SIDES:
        A = np.empty((F, 3)); DF = np.empty((F, 3, 3)); DT = DF.copy(); P = np.zeros(F); down = np.zeros(F, bool); st = plan[sd]; S = []; i = IX[sd + "Foot"]
        cap = np.degrees(np.arcsin(np.clip((m.D[:, i] @ M.sole(sd)["dir"])[:, 2], -1, 1))); hd = M.foot_yaw(m.D[:, i]); ff = np.arange(-F, 2 * F)
        for s in st:
            n = s["nd"]; t = np.r_[np.arange(n + 1) / FPS, n / FPS - eps]; c = np.interp(s["n0"] + t * FPS, ff, np.tile(cap, 3)); off = np.median(c[(t > .3 * n / FPS) & (t < .5 * n / FPS)]); c = c - off; u0 = np.interp(s["n0"] + t * FPS * .55, ff, np.tile(cap, 3)); up = np.maximum(u0 - off, 0) * (1 - ss((t - .03) / .14)) * s.get("strike", 1.0); c = np.where(t > .3 * n / FPS, np.minimum(c, 0), 0); c = np.interp(t - s.get("late", 0), t[:-1], c[:-1]) * s.get("push", 1.0) + up
            a, d, u, p, q = nailed(sd, t, n / FPS, speed, s["y"], s["x"], s["yaw"], c); k = (s["n0"] + np.arange(n + 1)) % F
            A[k], DF[k], DT[k], P[k] = a[:-1], d[:-1], u[:-1], p[:-1]; down[k] = True; S.append(dict(a=a[:-1], p=p[:-1], q=q[:-1], v=(a[-2] - a[-1]) / eps, pv=(p[-2] - p[-1]) / eps, qv=(q[-2] - q[-1]) / eps, p0=(p[1] - p[0]) * FPS))
        for j, s in enumerate(st):
            e = st[(j + 1) % len(st)]; k0 = s["n0"] + s["nd"]; k1 = e["n0"]; k1 += F * int(np.ceil((k0 + 1 - k1) / F)); k = np.arange(k0, k1 + 1); w = (k - k0) / (k1 - k0); Ts = (k1 - k0) / FPS; o, z = S[j], S[(j + 1) % len(st)]
            h00 = 2 * w ** 3 - 3 * w ** 2 + 1; h10 = w ** 3 - 2 * w ** 2 + w; h01 = 1 - h00; h11 = w ** 3 - w ** 2
            c = H[k % F, i].copy(); c[:, 2] = c[:, 2] - e.get("low", 0) * np.maximum(c[:, 2] - np.interp(w, [0, 1], [c[0, 2], c[-1, 2]]), 0); vs = (c[1] - c[0]) * FPS; ve = (c[-1] - c[-2]) * FPS; v1 = np.asarray(e.get("land", (0, .35, -1.0))) * (1, speed, 1)
            p = c + np.outer(h00, o["a"][-1] - c[0]) + np.outer(h10, (o["v"] - vs) * Ts) + np.outer(h01, z["a"][0] - c[-1]) + np.outer(h11, (v1 - ve) * Ts)
            q = cap[k % F]; pp = q + h00 * (o["p"][-1] - q[0]) + h10 * (.6 * o["pv"] - (q[1] - q[0]) * FPS) * Ts + h01 * (z["p"][0] - q[-1]) + h11 * (.5 * z["p0"] - (q[-1] - q[-2]) * FPS) * Ts; pp = np.maximum(pp, e.get("droop", -66)); pt = pp + (o["q"][-1] - o["p"][-1]) * (1 - ss(w / .45))
            yc = hd[k % F]; yw = s["yaw"] * h00 + e["yaw"] * h01 + np.clip(yc - np.interp(w, [0, 1], [yc[0], yc[-1]]), -14, 14)
            fd, td = foot_turn(sd, yw, pp), foot_turn(sd, yw, pt); lo = np.array([_sole_pts(sd, a, b)[:, 2].min() for a, b in zip(fd, td)]) + p[:, 2]; need = e.get("clear", .02) * np.clip(np.minimum(w / .3, (1 - w) / .15), 0, 1); push = np.maximum(need - lo, 0); push[1:-1] = np.maximum(push, M.gsmooth(push, 1.0, False))[1:-1]; p[:, 2] += push
            r = k[1:-1] % F; A[r], DF[r], DT[r], P[r] = p[1:-1], fd[1:-1], td[1:-1], pp[1:-1]
        out[sd] = dict(ankle=A, foot=DF, toe=DT, down=down, pitch=P)
    m.speed = speed; m.feet = out; m.notes["contact"] = {sd: [[round(s["n0"] / F % 1, 4), round((s["n0"] + s["nd"]) / F % 1, 4)] for s in plan[sd]] for sd, _ in SIDES}; m.notes["foot_down_phases"] = {sd: [round(s["n0"] / F % 1, 4) for s in plan[sd]] for sd, _ in SIDES}; return m
def knees_out(m, k=1.0, lo=-5, hi=35):
    """where the captured kneecaps look, degrees outwards"""
    o = {}
    for sd, g in SIDES: f = m.D[:, IX[sd + "UpLeg"]] @ np.array((0, -1., 0)); f2 = m.D[:, IX[sd + "Leg"]] @ np.array((0, -1., 0)); v = f + f2; a = g * np.degrees(np.arctan2(v[:, 0], -v[:, 1])); o[sd] = np.clip(M.gsmooth(a, 1.0, m.loop) * k, lo, hi)
    return o

KNEE_T = {sd: unit(np.array((.20 * g, -1, 0.))) for sd, g in SIDES}
def solve_legs(m, knee, soft=.985):
    """both legs onto m.feet. knee = {side: degrees outwards the kneecap looks}, number or per frame. Thigh and shin share one hinge, so the knee never twists."""
    err = {}; ang = {}
    for sd, g in SIDES:
        f = m.feet[sd]; H = m.heads(); a = H[:, IX[sd + "UpLeg"]]; la, lb = M.THIGH[sd], M.SHIN[sd]; far = (la + lb); v = f["ankle"] - a; d = np.linalg.norm(v, axis=1); u = v / d[:, None]; lim = far * soft; d2 = np.where(d > lim, lim + (far * .9995 - lim) * (1 - np.exp(-(d - lim) / (far * .9995 - lim))), d); k = np.radians(np.broadcast_to(knee[sd], m.F)); pole = np.stack([g * np.sin(k), -np.cos(k), 0 * k], 1)
        p = unit(pole - (pole * u).sum(1, keepdims=True) * u); x = (la ** 2 - lb ** 2 + d2 ** 2) / (2 * d2); y = np.sqrt(np.maximum(la ** 2 - x ** 2, 0)); K = a + u * x[:, None] + p * y[:, None]; E = a + u * d2[:, None]; hinge = np.cross(u, p)
        for bone, frm, to, nxt in (("UpLeg", a, K, "Leg"), ("Leg", K, E, "Foot")):
            i = IX[sd + bone]; ax = unit(TH[IX[sd + nxt]] - TH[i]); fw = KNEE_T[sd] - (KNEE_T[sd] @ ax) * ax; fw /= np.linalg.norm(fw); B = np.stack([ax, fw, np.cross(ax, fw)], 1); n = unit(to - frm); h = -hinge; fw2 = np.cross(h, n) * 1.0; s = np.sign((fw2 * p).sum(1, keepdims=True)); fw2 = unit(fw2 * s); C = np.stack([n, fw2, np.cross(n, fw2)], 2); m.D[:, i] = C @ B.T
        m.D[:, IX[sd + "Foot"]] = f["foot"]; m.D[:, IX[sd + "ToeBase"]] = f["toe"]; err[sd] = float(np.linalg.norm(E - f["ankle"], axis=1).max() * 1e3); ang[sd] = np.degrees(np.arccos(np.clip((la ** 2 + lb ** 2 - d2 ** 2) / (2 * la * lb), -1, 1)))
    m.notes["leg_reach_error_mm"] = {k: round(v, 2) for k, v in err.items()}; m.knees = ang; return m
def ceiling(m, reach=.985, stance_only=True):
    """how high the hips may be (F,) so that the legs reach their feet without straightening further than reach"""
    H = m.heads(); c = np.full(m.F, 9.0)
    for sd, _ in SIDES:
        f = m.feet[sd]; a = H[:, IX[sd + "UpLeg"]]; far = reach * (M.THIGH[sd] + M.SHIN[sd]); hz = np.hypot(*(f["ankle"] - a)[:, :2].T); z = f["ankle"][:, 2] + np.sqrt(np.maximum(far ** 2 - hz ** 2, .01)) + (m.hips[:, 2] - a[:, 2]); c = np.minimum(c, np.where(f["down"] | (not stance_only), z, 9))
    return c

# ---- checks on the real mesh
def check(m):
    """what the brief asks for, measured on the skinned dummy (body with the big masses plus hood). m.floor (F,), if there, = how far the floor has run back when the speed is not constant"""
    import strip
    floor = getattr(m, "floor", None); x, t, W, _ = strip.dummy(); q = m.skin(x, W); F = m.F; pairs = [(k, (k + 1) % F) for k in range(F if m.loop else F - 1)]; r = dict(name=m.name, frames=F, seconds=round(m.T, 3), x=(q[..., 0].min().round(3), q[..., 0].max().round(3)), top=q[..., 2].max().round(3), hips=(m.hips[:, 2].min().round(3), m.hips[:, 2].max().round(3)), hips_bob_cm=round(float(np.ptp(m.hips[:, 2])) * 100, 1), y=(q[..., 1].min().round(2), q[..., 1].max().round(2)))
    for sd, _ in SIDES:
        fw = W[:, [IX[sd + "Foot"], IX[sd + "ToeBase"]]].sum(1) > .8; p = q[:, fw]; r[sd + "_lowest_mm"] = round(p[..., 2].min() * 1e3, 1); d = m.feet[sd]["down"] if hasattr(m, "feet") else np.ones(F, bool); s = []; hgt = []
        for a, b in pairs:
            if d[a] and d[b]:
                dy = m.speed / FPS if floor is None else floor[b] - floor[a]; lo = np.maximum(p[a, :, 2], p[b, :, 2]); c = lo < lo.min() + .006; v = np.linalg.norm((p[b] - p[a])[c][:, :2] - (0, dy), axis=1); s.append((round(float(np.median(v)) * 1e3, 1), a)); hgt.append(p[a, :, 2].min() * 1e3)
        r[sd + "_slide_mm"] = max(s) if s else None; r[sd + "_height_down_mm"] = (round(min(hgt), 1), round(max(hgt), 1)) if hgt else None
        if hasattr(m, "knees"): r[sd + "_knee"] = (m.knees[sd].min().round(0), m.knees[sd].max().round(0))
    H = m.heads(); a = np.diff(np.concatenate([H, H[:2]]) if m.loop else H, 2, axis=0) * FPS ** 2; an = np.linalg.norm(a, axis=2); o = np.argsort(-an.max(0)); r["acc"] = [(M.NAMES[j], int(an[:, j].max()), int(an[:, j].argmax() + 1) % F) for j in o if not any(w in M.NAMES[j] for w in ("Toe", "Thumb", "Index", "Middle", "Ring", "Pinky"))][:8]
    if m.loop: v = np.diff(np.concatenate([H, H[:2]]), axis=0) * FPS; r["seam_dv"] = float(np.linalg.norm(v[F - 1] - v[F - 2], axis=1).max().round(2)); r["median_dv"] = float(np.median(np.linalg.norm(np.diff(v, axis=0), axis=2).max(1)).round(2))
    return r

# ---- clips
def swing_of(m, sd):
    """where the arm is in its captured swing: S = -1 behind .. +1 in front of him (wrist against the hips), Q = the same a quarter of a swing earlier: + while the hand travels forwards"""
    y = -m.heads()[:, IX[sd + "Hand"], 1] + m.hips[:, 1]; y = M.gsmooth(y, 1.0, m.loop); S = y - (y.max() + y.min()) / 2; S = S / np.abs(S).max(); q = np.gradient(np.r_[S[-3:], S, S[:3]])[3:-3]; q = M.gsmooth(q, 1.0, m.loop); return S, q / np.abs(q).max()
def lay_arms(m, table, second):
    """how he carries his arms: per joint and axis a constant turn (1), one that grows from the back to the front end of the swing (S: turns the line the arm swings along), one with the direction it travels (Q: out on one line, back on another) and one for the second stride (E)"""
    sig = {sd: (np.ones(m.F), *swing_of(m, sd), second) for sd, _ in SIDES}
    for b, a, *c in table: offs(m, b, a, sum(k * v for k, v in zip(c, sig["Left" if b.startswith("Left") else "Right"])))
    return m

def lowered(h, c, s=2.0):
    """hips that stay below the leg ceiling c without a jolt: what has to go is taken off over some frames before and after as well"""
    from scipy.ndimage import maximum_filter1d
    return h - M.gsmooth(maximum_filter1d(np.maximum(h - c, 0), 2 * int(2 * s) + 1, mode="wrap"), s, True)

def patrol(F=78):
    """2.2 m/s, two strides. The big Mixamo creature's walk, a little slower than captured: he falls onto each foot and has to push himself up again, the shoulders throw the arms about.
    The second stride costs him: he looks to his right, sags onto the left leg, drags the ironed right foot after him, and his left arm swings later and shorter"""
    down = [(12, 30), (51, 70)]; m = strides(MUT, (10.3, 30.0), F, down); w = strides(WALK, (8.3, 29.2), F, down); m.name = "patrol"
    second = slow(F, (0, .55), (12, .10), (28, .0), (42, .35), (54, 1), (70, 1)); m.second = second; v = second - second.mean()             # how much of the other walk is in it
    borrow(m, w, TRUNK[:4], .38 * second); borrow(m, w, ("LeftShoulder", "LeftArm", "LeftForeArm"), .40 * second); borrow(m, w, ("RightShoulder", "RightArm", "RightForeArm"), .30 * second)
    m.hips = m.hips - m.hips.mean(0); m.hips += (w.hips - w.hips.mean(0) - m.hips) * (.35 * second)[:, None]; m.hips = m.hips * (1, .8, .78) + (0, -.01, 1.435)
    look = slow(F, (0, 0), (30, 0), (43, 1), (57, .92), (72, .12)); sag = slow(F, (0, .45), (14, 0), (40, .0), (52, .45), (64, 1), (71, .95))
    m.turn("Hips", R(Y, 4.5 * v) @ R(X, 3.0 * sag) @ R(Z, -3.0 * v), keep=("Spine",)); m.hips += np.outer(sag, (.012, 0, -.025))
    offs(m, "Spine1", X, 2.0 + 1.5 * sag); offs(m, "Spine2", X, 2.0 + 2.0 * sag); offs(m, "Spine2", Z, -4.0 * look); offs(m, "Neck", Z, -11.0 * look); offs(m, "Head", Z, -4.0 * look); offs(m, "Head", X, -1.0 + 2 * sag)
    for b, a, k in PATROL_SECOND: offs(m, b, a, k * v)
    amp(m, ("LeftArm",), 1.09 - .27 * second); lag(m, "LeftArm", 2.0 * second); lag(m, "LeftForeArm", 3.0 * second); lag(m, "LeftHand", 3.0 * second)
    m.raw = m.copy(); lay_arms(m, PATROL_ARMS, second)
    plan = dict(Left=[dict(n0=12, nd=21, x=.285, y=-.62, yaw=-2), dict(n0=51, nd=21, x=.275, y=-.60, yaw=0)],
                Right=[dict(n0=30, nd=21, x=-.285, y=-.67, yaw=6), dict(n0=70, nd=21, x=-.30, y=-.66, yaw=10, strike=.45, late=.02, low=.45, clear=.006)])
    kn = knees_out(m); kn["Left"] += 5; kn["Right"] -= 5; lay_feet(m, plan, 2.2); m.ceil = ceiling(m, .98, stance_only=False); m.hips[:, 2] = lowered(m.hips[:, 2], m.ceil); solve_legs(m, kn)
    live_fingers(m, "Left", 0, 9); live_fingers(m, "Right", 0, 9); return clean(m)
PATROL_SECOND = [("Spine", X, 3.0), ("Spine", Y, 3.0), ("Spine1", X, 4.0), ("Spine1", Y, 3.0), ("Spine2", X, 2.5), ("Head", Y, 4.0), ("Head", X, 3.0), ("LeftShoulder", Y, -4.0), ("RightShoulder", Y, -4.0), ("RightShoulder", Z, 3.0)]     # degrees the second stride has more than the first
PATROL_ARMS = [("LeftShoulder", Y, 5.4, 0.0, 0.0, 0.0), ("LeftShoulder", Z, -1.4, 0.0, 0.0, 0.0), ("LeftArm", X, 1.0, -9.4, 0.0, 0.0), ("LeftArm", Y, -0.6, -1.9, 1.7, 5.4), ("LeftArm", Z, 7.7, 4.0, -1.5, -5.2), ("LeftForeArm", Z, -4.8, -1.0, 0.0, -0.5), ("LeftForeArm", Y, 1.2, 0.0, 0.0, 0.0), ("LeftHand", X, 2.9, 0.0, 0.0, 0.0), ("LeftHand", Z, -1.6, 0.0, 0.0, -4.0),
              ("RightShoulder", Y, -10.7, 0.0, 0.0, 0.0), ("RightShoulder", Z, 2.3, 0.0, 0.0, 0.0), ("RightArm", X, -15.0, 1.2, 0.0, 0.0), ("RightArm", Y, -11.1, 0.8, -0.4, 0.4), ("RightArm", Z, 3.4, 0.4, -0.0, -2.1), ("RightForeArm", Z, 2.6, -0.5, 0.0, 2.0), ("RightForeArm", Y, 4.9, 0.0, 0.0, 0.0), ("RightHand", X, 0.8, 0.0, 0.0, 0.0), ("RightHand", Z, 0.0, 0.0, 0.0, 6.0)]          # his arms hang closer than the creature's: corridor and thighs

def chase(F=52):
    """4.0 m/s, two strides. The zombie's charge, on 350 kg: bent double, the arms thrown from beside the thighs to far ahead of him, the trunk thrown from side to side by every step.
    In the second stride he throws himself further into it: the chest goes down and over to his left, the head comes up against it, a share of trunk, arms and legs comes from another heavy runner.
    The game lays the grab on his hips, so they keep a mean pitch of 6 degrees and nod little; what they lose the lower back does. Yaw, roll and sway are as captured"""
    down = [(8, 20), (34, 47)]; m = strides(ZRUN, (8.2, 19.2), F, down); w = strides(BOMB, (7.6, 18.3), F, down); m.name = "chase"
    second = slow(F, (0, .7), (10, .12), (20, .0), (31, .75), (41, 1)); m.second = second
    borrow(m, w, TRUNK[1:4], .36 * second); borrow(m, w, ("LeftForeArm",), .15 * second); borrow(m, w, ("LeftArm",), .30 * second); borrow(m, w, ("RightArm",), .12 * second); borrow(m, w, ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"), .45 * second)
    p = lean(m.D[:, 0]); m.turn("Hips", R(X, 6.0 + (p - p.mean()) * .49 - p), keep=("Spine",)); v = second - second.mean()
    m.turn("Hips", R(Z, 2.5 * v) @ R(Y, 7.5 * v), keep=("Spine",))
    h = m.hips - m.hips.mean(0); m.hips = h * (.85, .9, 1.22) + (0, .03, 1.42) + np.outer(v, (.03, 0, -.02))
    offs(m, "Spine1", X, 2.0 - 1.5 * v); offs(m, "Spine2", X, 2.0); offs(m, "Head", X, 1.0)
    for b, a, k in CHASE_SECOND: offs(m, b, a, k * v)
    m.raw = m.copy(); lay_arms(m, CHASE_ARMS, second)
    plan = dict(Left=[dict(n0=8, nd=9, x=.245, y=-.485, yaw=-6), dict(n0=34, nd=9, x=.23, y=-.46, yaw=-3)],
                Right=[dict(n0=20, nd=9, x=-.26, y=-.47, yaw=8), dict(n0=47, nd=9, x=-.27, y=-.51, yaw=14)])
    m.plan = plan; m.knee_more = dict(Left=0, Right=0); kn = m.kn = knees_out(m); lay_feet(m, plan, 4.0); m.ceil = ceiling(m, stance_only=False); m.want = m.hips[:, 2].copy(); m.hips[:, 2] = softmin(m.hips[:, 2], m.ceil, .02); solve_legs(m, kn)
    live_fingers(m, "Left", 0, 11); live_fingers(m, "Right", 0, 11); return clean(m)
CHASE_SECOND = [("Spine", X, 10.5), ("Spine", Y, 8.0), ("Spine", Z, 6.0), ("Spine1", X, 4.0), ("Spine1", Y, 2.5), ("Spine2", X, 2.5), ("Spine2", Z, 3.5), ("Neck", X, -3.5), ("Neck", Y, -3.5), ("Head", X, -10.0), ("Head", Y, 9.0), ("Head", Z, -5.0), ("LeftShoulder", Y, -4.0), ("LeftShoulder", Z, -3.0), ("RightShoulder", Y, -2.5), ("RightShoulder", Z, 1.5)]     # degrees the second stride has more than the first: mostly in the joints that move most anyway
CHASE_ARMS = [("LeftShoulder", Y, 6.2, 0.0, 0.0, 0.0), ("LeftShoulder", Z, 12.6, 0.0, 0.0, 0.0), ("LeftArm", X, -9.3, -3.5, 5.4, 6.3), ("LeftArm", Y, 10.2, -8.0, 7.7, 1.9), ("LeftArm", Z, 0.4, 3.2, 1.8, -9.1), ("LeftForeArm", Z, -36.0, 2.2, 0.6, -2.3), ("LeftForeArm", X, 0.8, 0.0, 0.0, 0.0), ("LeftHand", X, 5.3, 0.0, 0.0, 8.0), ("LeftHand", Z, 0.0, 0.0, 0.0, -7.0),
              ("RightShoulder", Y, -0.9, 0.0, 0.0, 0.0), ("RightShoulder", Z, -15.2, 0.0, 0.0, 0.0), ("RightArm", X, 12.7, -8.8, 0.2, -4.2), ("RightArm", Y, -18.2, -0.1, -6.4, 7.2), ("RightArm", Z, 4.3, 6.1, -2.2, -2.5), ("RightForeArm", Z, 26.5, 1.7, 0.4, -1.2), ("RightForeArm", X, 10.3, 0.0, 0.0, 0.0), ("RightHand", X, 21.0, 0.0, 0.0, -4.7), ("RightHand", Z, 0.0, 0.0, 0.0, -5.9)]

def _air(c, a0, v0, a1, v1):
    """the captured path c (n, k), bent by a cubic so that it leaves and arrives in place and in speed (per frame)"""
    n = len(c) - 1; w = np.arange(n + 1) / n; h00 = 2 * w ** 3 - 3 * w ** 2 + 1; h10 = w ** 3 - 2 * w ** 2 + w; h11 = w ** 3 - w ** 2; return c + np.multiply.outer(h00, a0 - c[0]) + np.multiply.outer(h10, (v0 - (c[1] - c[0])) * n) + np.multiply.outer(1 - h00, a1 - c[-1]) + np.multiply.outer(h11, (v1 - (c[-1] - c[-2])) * n)
def jump_signals(f, d_left):
    """what the arm table of the jump is multiplied with: 1 all the time, the arms opening through the flight (furthest shortly before the left foot lands), and catching him after the landing"""
    return np.ones(len(f)), curve({3: 0, d_left - 2.5: 1, d_left + 3: .15, d_left + 6: 0}, f), curve({d_left - 1: 0, d_left + 5: 1, d_left + 10: 0}, f)
def jump(F=31, start=18, end=9, d_left=15, n_left=4):
    """over a pit at a run: the code lifts and carries him, he throws himself. The captured running jump from the moment the left toes leave the floor: right knee up, left leg trailing, tuck, left foot down at 0.50 s, right one at 0.53 s, folds up over them and is running again.
    Frame 0 = chase frame `start` (the left foot has just pushed off), last frame = chase frame `end` (it has just come down again). From 0.53 s on the right foot is exactly the one of the chase"""
    ch = chase(); n = ch.F; f = np.arange(F, dtype=float); src = take(JUMP); fc = (f - (F - 1) + end); run0, run1 = resample(ch, start + f), resample(ch, fc)
    at = curve({0: 11.2, 4: 16, 8: 21.6, 12: 27.3, d_left: 31.2, 18: 34.6, 21: 37.6, 25: 40.6, F - 1: 42}, f); m = resample(src, at); m.name = "jump"; fall = curve({0: 0, 8: 6, 14: 10, 17: 20, 20: 26, 24: 12, F - 1: 0}, f)
    # his body under it
    offs(m, "Hips", X, 6 + .10 * fall); offs(m, "Spine", X, 8 + .18 * fall); offs(m, "Spine1", X, 7 + .18 * fall); offs(m, "Spine2", X, 7 + .18 * fall); offs(m, "Head", X, curve({0: 0, 6: -30, 14: -34, 18: -30, 24: -12, F - 1: 0}, f))
    sig = jump_signals(f, d_left)
    for b, a, *c in JUMP_ARMS: offs(m, b, a, sum(k * v for k, v in zip(c, sig)))                                                                      # on the capture itself, before it is mixed: the corridor is too narrow for the runner's flying arms, he carries them ahead
    # in and out of the run: hips first, hands last
    late = dict(Hips=0, Spine=.5, Spine1=1, Spine2=1.5, Neck=2, Head=2.5, Shoulder=2, Arm=2.5, ForeArm=3, Hand=3.5)
    bones = list(TRUNK) + [sd + b for b in ARM for sd, _ in SIDES] + [q for q in M.NAMES if any(w in q for w in M.FING)]; L0 = {b: local(run0, b) for b in bones}; L1 = {b: local(run1, b) for b in bones}; Lm = {b: local(m, b) for b in bones}; m.parts = {}
    for b in bones:
        k = late.get(b.replace("Left", "").replace("Right", ""), 3.5); w0 = 1 - ss(f / (6.0 + k)); w1 = ss((f - 17.5 - k * .8) / (F - 2 - 17.5 - k * .8)); m.parts[b] = (Lm[b], L0[b], w0, L1[b], w1); set_local(m, b, mix(mix(Lm[b], L0[b], w0), L1[b], w1))
    h0, h1 = run0.hips, run1.hips; hc = m.hips - m.hips.mean(0); w0 = 1 - ss(f / 5.0); w1 = ss((f - 19) / (F - 2 - 19)); z = curve({0: h0[0, 2], 2: h0[0, 2] + .035, 6: 1.475, 10: 1.47, 13: 1.435, 15: 1.385, 17: 1.315, 19.5: 1.275, 22: 1.295, 25.5: 1.365, F - 1: h1[-1, 2]}, f); z = z + (h1[:, 2] - z) * ss((f - 22) / (F - 3 - 22))
    xy = np.stack([.5 * hc[:, 0] - curve({3.4: 0, 9: .085, 13: .085, 20.5: 0}, f), .05 + .22 * hc[:, 1], z], 1); m.hips = xy + (h0 - xy) * w0[:, None] + (h1 - xy) * w1[:, None]
    for b in ("LeftShoulder", "LeftArm", "LeftForeArm"): lag(m, b, curve({3: 0, 7: 1.6, 10: 2.2, 14: 0}, f))          # the left arm is still opening while he flies, not finished before the top
    # legs: captured while he is in the air, nailed where he lands
    for sd, _ in SIDES:
        for b in ("UpLeg", "Leg", "Foot", "ToeBase"): b = sd + b; w0 = 1 - ss(f / 8.0); set_local(m, b, mix(local(m, b), local(run0, b), w0))
    H = m.heads(); feet = {}
    for sd, g in SIDES:
        i = IX[sd + "Foot"]; rf = ch.feet[sd]; q = (np.round(fc).astype(int)) % n; A = np.empty((F, 3)); DF = np.empty((F, 3, 3)); DT = DF.copy(); P = np.zeros(F); dn = np.zeros(F, bool); cap = np.degrees(np.arcsin(np.clip((m.D[:, i] @ M.sole(sd)["dir"])[:, 2], -1, 1))); hd = M.foot_yaw(m.D[:, i]); yaw = M.foot_yaw(rf["foot"])[(ch.plan[sd][0]["n0"] + 5) % n]
        k = start; a0, v0 = rf["ankle"][k], rf["ankle"][k + 1] - rf["ankle"][k]; p0, pv0 = rf["pitch"][k], rf["pitch"][k + 1] - rf["pitch"][k]
        def fly(k0, k1, a0, v0, a1, v1, p0, pv0, p1, pv1, y0, y1, clear=.02, fold=.66, even=(6, 8)):                       # fold: his thick leg does not fold tighter than about 60 degrees. even: rounds of evening out on the first frames, so that the leg is gathered up and not snatched
            k = np.arange(k0, k1 + 1); p = _air(H[k, i], a0, v0, a1, v1); hj = H[k, IX[sd + "UpLeg"]]; r = np.linalg.norm(p - hj, axis=1); p[1:-1] = (hj + (p - hj) * (np.logaddexp(r / .10, fold / .10) * .10 / r)[:, None])[1:-1]
            for _ in range(even[0]): p[1:-1] += ((p[:-2] + p[2:]) / 2 - p[1:-1]) * (.5 * (1 - ss((k[1:-1] - k0 - even[1]) / 4.0)) * ss((k[1:-1] - k0) / 3.0))[:, None]
            pp = np.maximum(_air(cap[k], p0, pv0, p1, pv1), -68); w = (k - k0) / (k1 - k0); yw = y0 + (y1 - y0) * ss(w) + np.clip(hd[k] - np.interp(w, [0, 1], [hd[k0], hd[k1]]), -12, 12); pt = pp + 16 * (1 - ss(w / .4)) * (pp < -10); fd, td = foot_turn(sd, yw, pp), foot_turn(sd, yw, pt); lo = np.array([_sole_pts(sd, a, b)[:, 2].min() for a, b in zip(fd, td)]) + p[:, 2]; p[1:-1, 2] += np.maximum(clear * np.minimum(1, 4 * np.minimum(w, 1 - w)) - lo, 0)[1:-1]
            A[k], DF[k], DT[k], P[k] = p, fd, td, pp
        def run_on(k):
            A[k], DF[k], DT[k], P[k] = rf["ankle"][q[k]], rf["foot"][q[k]], rf["toe"][q[k]], rf["pitch"][q[k]]; dn[k] = rf["down"][q[k]]
        yb = M.foot_yaw(rf["foot"])[k]
        if g > 0:
            t = np.r_[np.arange(n_left + 1), n_left - .02] / FPS; pit = np.interp(t * FPS, [0, 1, 2, 3, 4], [5, 0, 0, -9, -30]); a, d, u, p, pq = nailed(sd, t, n_left / FPS, 4.0, -.25, .30, yaw - 4, pit); k = d_left + np.arange(n_left + 1); up = d_left + n_left; td = F - 1 - end + ch.plan[sd][0]["n0"]
            fly(0, d_left, a0, v0, a[0], np.array((0, 1.6, -2.0)) / FPS, p0, pv0, 5.0, -3.0, yb, yaw - 4); fly(up, td, a[-2], (a[-2] - a[-1]) / .02, rf["ankle"][q[td]], np.array((0, 1.4, -1.0)) / FPS, p[-2], -8.0, rf["pitch"][q[td]], -4.0, yaw - 4, yaw, even=(3, 2)); A[k], DF[k], DT[k], P[k] = a[:-1], d[:-1], u[:-1], p[:-1]; dn[k] = True; run_on(np.arange(td, F))
        else:
            d_right = d_left + 1; run_on(np.arange(d_right, F)); fly(0, d_right, a0, v0, A[d_right].copy(), np.array((0, 1.4, -2.2)) / FPS, p0, pv0, P[d_right], -4.0, yb, yaw); run_on(np.arange(d_right, F))
        feet[sd] = dict(ankle=A, foot=DF, toe=DT, down=dn, pitch=P)
    m.feet = feet; m.speed = 4.0; kn0, kn1 = [{sd: ch.kn[sd][np.round(q).astype(int) % n] for sd, _ in SIDES} for q in (start + f, fc)]; kn = knees_out(m); kn = {sd: kn0[sd] * (1 - ss(f / 6)) + (kn[sd] + 6) * ss(f / 6) * (1 - ss((f - 18) / 11)) + kn1[sd] * ss((f - 18) / 11) + ch.knee_more[sd] * ((1 - ss(f / 6)) + ss((f - 18) / 11)) for sd, _ in SIDES}
    m.ceil = ceiling(m, .985, False); m.hips[1:-1, 2] = softmin(m.hips[:, 2], m.ceil, .02)[1:-1]; solve_legs(m, kn)
    live = 1 - np.maximum(1 - ss(f / 4), ss((f - 24) / 5)); q = m.copy(); q.feet = None
    live_fingers(q, "Left", curve({3: 0, 8: 4, 13.5: 24, 17: 8, 21: 0}, f), 14); live_fingers(q, "Right", curve({3: 0, 8.5: 18, 13: 10, 18: 0}, f), 14)          # the claws spread at the end of each reach, the right one first
    for b in M.NAMES:
        if any(w in b for w in M.FING): m.set_local(b, mix(m.local(b), q.local(b), live))
    for k, e in ((0, start), (F - 1, end)): m.D[k], m.hips[k] = ch.D[e], ch.hips[e]
    m.notes = dict(source=JUMP, start_chase_frame=start, end_chase_frame=end, start_chase_phase=round(start / n, 4), end_chase_phase=round(end / n, 4), left_down=[round(d_left / FPS, 3), round((d_left + n_left) / FPS, 3)], right_down=[round((d_left + 1) / FPS, 3), round((d_left + 1 + ch.plan["Right"][1]["nd"]) / FPS, 3)], landing_floor_speed=4.0, takeoff_floor_speed=7.0, leg_reach_error_mm=m.notes["leg_reach_error_mm"]); m.floor = np.r_[0, np.cumsum(np.where(f[1:] <= d_left, 7.0, 4.0))] / FPS; return clean(m)
JUMP_ARMS = [("LeftShoulder", Y, 12.9, 0.0, 0.0, 0.0), ("LeftShoulder", Z, -3.5, -7.4, 0.0, 0.0), ("LeftArm", X, -1.7, -8.6, -4.1, 0.0), ("LeftArm", Y, 14.7, 10.4, 5.2, 0.0), ("LeftArm", Z, -97.6, -5.0, 3.4, 0.0), ("LeftForeArm", Z, 28.7, 31.2, -2.1, 0.0), ("LeftHand", X, -1.4, 0.0, 0.0, 0.0), ("LeftHand", Z, 2.0, 14.0, 0.0, 0.0), ("LeftHand", Y, 0.3, 0.0, 0.0, 0.0),
              ("RightShoulder", Y, -5.3, 0.0, 0.0, 0.0), ("RightShoulder", Z, 3.1, 0.0, 0.0, 0.0), ("RightArm", X, -0.5, -5.1, -5.2, 0.0), ("RightArm", Y, -4.5, 6.1, 1.3, 0.0), ("RightArm", Z, 38.2, -8.7, -9.0, 0.0), ("RightForeArm", Z, 25.9, -22.2, 1.7, 0.0), ("RightHand", X, -0.2, 0.0, 0.0, 0.0), ("RightHand", Z, 0.0, 0.0, 0.0, 0.0), ("RightHand", Y, 0.0, 0.0, 0.0, 0.0)]

ALL = dict(patrol=patrol, chase=chase, jump=jump)

if __name__ == "__main__":
    M.RAW = True
    import strip
    a = [q for q in sys.argv[1:] if not q.startswith("--")]
    for n in (a or ALL):
        m = ALL[n](); m.save(); print(json.dumps(check(m), default=str)); print(json.dumps(m.notes, default=str)); print(strip.sheet(m, "s,f", 12, size=300)[0])
        if "--novideo" not in sys.argv: print(strip.video(m, loops=2 if m.F > 40 else 3))
