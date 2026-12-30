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
MUT, RUN, WALK, JUMP, ZRUN, BOMB, ZWALK = "X_Animations_Mutant_MutantWalk", "C_run", "C_walk", "J_jump", "A_Assets_Prefabs_Enemies_Dungeon_Zombie_ZombieRun", "A_Assets_Prefabs_Enemies_Carnival_Bomber_Animations_Running", "X_Animations_Mutant_ZombieWalk"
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

FLIGHT, SPAN, ARC = .864, 6.0, 1.26          # JailorAI carries him over a pit (3.5 m, 6 m from edge to landing) in this many seconds, up and down on a sine squared, this high: it starts and ends level, so that a frame of delay between the two does not show. The ceiling is at 4.95 m, the walls 2 m to either side
def arc(f): return ARC * np.sin(np.pi * np.clip(np.asarray(f, float) / FPS / FLIGHT, 0, 1)) ** 2
def jump(F=38, start=35, end=28, d_left=26, n_left=4.5, d_right=28.4, off=3.6):
    """over a pit at a run. The captured running jump (J_jump: the one he has always had) at its own speed and nearly its full height: the left foot pushes off from the edge, the right knee is thrown up, arms wide, the left foot comes down,
    the right one far ahead of it, he sinks into the lunge and runs on out of it. JailorAI moves him over the pit on an arc; the path of the hips is written down as the world sees it (up) and the arc is taken out again, so that the two together are one leap.
    Frame 0 = chase frame `start` (left foot just planted), last frame = chase frame `end` (right foot about to leave). off = when the left toes leave the edge"""
    ch = chase(); n = ch.F; f = np.arange(F, dtype=float); fc = f - (F - 1) + end; run0, run1 = resample(ch, start + f), resample(ch, fc); m = resample(take(JUMP), curve({0: 0, 4: 3.8, 13: 12.6, d_left: 25, d_right + 2: 29, F - 1: 35}, f)); m.name = "jump"; air = ss(f / 5) * (1 - ss((f - 24) / 8)); fall = curve({0: 0, 13: 0, 22: .3, 29: 1, 33: .6, F - 1: 0}, f); sink = curve({0: 0, 14: 0, 24: .15, 28: .75, 31: 1.15, 34: .7, F - 1: 0}, f)          # sink: chest and head go on down when the hips have stopped
    crouch = curve({0: 0, 5: -.35, 10: .55, 14: 1, 18: .45, 22: -.2, 26: 0}, f)          # drawn together over the middle of the pit, opened again to reach the far side
    # he is bent and heavy, the runner was neither: chest over the knees in the lunge, eyes on the far side, arms wide but not straight out
    offs(m, "Hips", X, 1 * air + 6 * fall + 4 * crouch); offs(m, "Spine", X, 3 * air + 7 * fall + 6 * crouch); offs(m, "Spine1", X, 3 * air + 7 * sink + 5 * crouch); offs(m, "Spine2", X, 3 * air + 8 * sink + 4 * crouch); offs(m, "Neck", X, -2 * air - 3 * sink - 9 * crouch); offs(m, "Head", X, -5 * air - 9 * sink - 17 * crouch)
    for sd, g in SIDES: offs(m, sd + "Arm", Y, g * 13 * air); offs(m, sd + "ForeArm", Z, g * -12 * air)
    late = dict(Hips=0, Spine=.3, Spine1=.6, Spine2=.9, Neck=1.2, Head=1.5, Shoulder=1, Arm=1.2, ForeArm=1.6, Hand=2)          # out of the run and into it again: hips first, hands last
    for b in list(TRUNK) + [sd + b for b in ARM for sd, _ in SIDES] + [q for q in M.NAMES if any(w in q for w in M.FING)]:
        k = late.get(b.replace("Left", "").replace("Right", ""), 2); w1 = ss((f - 29.5 - .7 * k) / (F - 1 - 29.5 - .7 * k)); set_local(m, b, mix(mix(local(m, b), local(run0, b), 1 - ss(f / ((7 if b in TRUNK else 4.5) + k))), local(run1, b), w1))
    for b, n_ in (("Neck", 10), ("Head", 11)):          # the chest straightens within a few frames; his eyes stay where he is going
        D = m.D[:, IX[b]].copy(); D[:n_] = mix(np.repeat(D[:1], n_, 0), np.repeat(D[n_:n_ + 1], n_, 0), ss(np.arange(n_) / float(n_))); m.turn(b, D @ m.D[:, IX[b]].transpose(0, 2, 1))
    h0, h1 = run0.hips, run1.hips; hc = m.hips - m.hips.mean(0); w0, w1 = 1 - ss(f / 4), ss((f - 30) / (F - 1 - 30))
    up = curve({0: h0[0, 2], 1: h0[0, 2] + .01, 2: 1.45, 3: 1.67, 4: 1.94, 5: 2.21, 6: 2.46, 8: 2.88, 10: 3.18, 12: 3.35, 13.7: 3.40, 16: 3.32, 18: 3.12, 20: 2.80, 22: 2.36, 24: 1.86, 25: 1.61, 26: 1.40, 27: 1.245, 28: 1.14, 29: 1.08, 30: 1.06, 31.5: 1.085, 34: 1.27, F - 1: h1[-1, 2]}, f)
    xy = np.stack([.6 * hc[:, 0], curve({0: h0[0, 1], 2: h0[0, 1] + .10, 4: h0[0, 1] + .15, 13: .14, 22: .15, 25.9: .17, 28: .05, 30: -.01, 33: -.01, F - 1: h1[-1, 1]}, f), up - arc(f)], 1); m.hips = xy; m.hips[:, 0] += (h0[:, 0] - xy[:, 0]) * w0 + (h1[:, 0] - xy[:, 0]) * w1
    for sd, _ in SIDES:
        for b in ("UpLeg", "Leg", "Foot", "ToeBase"): b = sd + b; set_local(m, b, mix(mix(local(m, b), local(run0, b), 1 - ss(f / 4)), local(run1, b), ss((f - 31) / (F - 1 - 31))))
    m.turn("LeftArm", R(Z, curve({4: 0, 12: -27, 20: -24, 28: 0}, f)))          # the corridors are 4 m wide: this hand reaches ahead instead of into the wall
    H = m.heads(); feet = {}; q = np.round(fc).astype(int) % n; down_ = np.array((0, 0, 1.)); v_edge = SPAN / FLIGHT; rise = lambda k: (arc(k + .02) - arc(k - .02)) / .04
    apart = dict(Left=np.stack([0 * f, curve({4: 0, 9: .34, 13: .30, 17: .10, 21: -.06, d_left: 0}, f), curve({4: 0, 8: -.06, 12: .10, 16: .16, 20: -.02, d_left: 0}, f)], 1), Right=np.stack([0 * f, curve({3: 0, 8: -.08, 13: -.12, 18: -.30, 23: -.16, 28: 0}, f), curve({3: 0, 8: .10, 13: .16, 18: .02, 23: -.10, 28: 0}, f)], 1))          # the left leg trails, folds under him and reaches for the floor; the right knee goes up and its foot kicks ahead
    def path(sd, g):
        i = IX[sd + "Foot"]; A = np.empty((F, 3)); DF = np.empty((F, 3, 3)); DT = DF.copy(); P = np.zeros(F); dn = np.zeros(F, bool); rf = ch.feet[sd]; cap = np.degrees(np.arcsin(np.clip((m.D[:, i] @ M.sole(sd)["dir"])[:, 2], -1, 1))); hd = M.foot_yaw(m.D[:, i]); run_yaw = M.foot_yaw(rf["foot"])
        def fly(k0, k1, a0, v0, a1, v1, p0, pv0, p1, pv1, y0, y1, first, last, ease=(6, 7), clear=.02, fold=.64, droop=-66):
            """from (k0, a0) to (k1, a1), times need not be frames; the captured path about the hips in between"""
            t = np.r_[k0, np.arange(int(np.floor(k0)) + 1, int(np.ceil(k1))), k1]; at = lambda c: np.stack([np.interp(t, f, c[:, j]) for j in range(c.shape[1])], 1); w = (t - k0) / (k1 - k0); T = k1 - k0
            e0, e1 = min(ease[0], T), min(ease[1], T); u = np.clip((t - k0) / e0, 0, 1); z = np.clip((k1 - t) / e1, 0, 1); hold = lambda x: 2 * x ** 3 - 3 * x ** 2 + 1; push = lambda x: x ** 3 - 2 * x ** 2 + x          # only the first and the last frames are bent to where the foot leaves and lands
            bend = lambda c, x0, u0, x1, u1: c + np.multiply.outer(hold(u), x0 - c[0]) + np.multiply.outer(push(u), (u0 - (c[1] - c[0]) / (t[1] - t[0])) * e0) + np.multiply.outer(hold(z), x1 - c[-1]) - np.multiply.outer(push(z), (u1 - (c[-1] - c[-2]) / (t[-1] - t[-2])) * e1)
            p = bend(at(H[:, i]) + at(apart[sd]), a0, v0, a1, v1); hj = at(H[:, IX[sd + "UpLeg"]]); r = np.linalg.norm(p - hj, axis=1); p[1:-1] = (hj + (p - hj) * (np.logaddexp(r / .10, fold / .10) * .10 / r)[:, None])[1:-1]
            pp = np.clip(bend(np.interp(t, f, cap), p0, pv0, p1, pv1), droop, 34); yw = y0 + (y1 - y0) * ss(w) + np.clip(np.interp(t, f, hd) - np.interp(w, [0, 1], np.interp([k0, k1], f, hd)), -12, 12); pt = pp + 14 * (1 - ss(w / .4)) * (pp < -10); fd, td = foot_turn(sd, yw, pp), foot_turn(sd, yw, pt)
            lo = np.array([_sole_pts(sd, a, b)[:, 2].min() for a, b in zip(fd, td)]) + p[:, 2] + arc(t); p[1:-1, 2] += np.maximum(clear * np.minimum(1, np.minimum(w / .15, (1 - w) / .1)) - lo, 0)[1:-1]
            for j in range(len(t)):
                if first <= t[j] <= last and abs(t[j] - round(t[j])) < 1e-6: k = int(round(t[j])); A[k], DF[k], DT[k], P[k] = p[j], fd[j], td[j], pp[j]
        def nail(k0, k1, speed, a, yaw, pitch, up_):
            """on the floor from k0 to k1; up_ = 1 while the arc is already lifting him"""
            k = np.arange(int(np.ceil(k0)), int(np.floor(k1)) + 1); t = np.r_[k, k1, k1 - .02, k0, k0 + .02]; ad, d, u, p, _ = nailed(sd, np.maximum(t - k0, 0) / FPS, (k1 - k0) / FPS, speed, a[1], a[0], yaw, np.interp(t, *zip(*pitch.items()))); ad[:, 2] -= up_ * arc(t); m_ = len(k); A[k], DF[k], DT[k], P[k] = ad[:m_], d[:m_], u[:m_], p[:m_]; dn[k] = True
            return dict(a1=ad[m_], v1=(ad[m_] - ad[m_ + 1]) / .02, p1=p[m_], pv1=(p[m_] - p[m_ + 1]) / .02, a0=ad[m_ + 2], v0=(ad[m_ + 3] - ad[m_ + 2]) / .02, p0=p[m_ + 2])
        s = start; e = end; ve = rf["ankle"][e] - rf["ankle"][e - 1]
        if g > 0:
            y0, y1 = run_yaw[s], run_yaw[e]; a = nail(0, off, v_edge, rf["ankle"][s] * (1, 1, 0), y0, {0: rf["pitch"][s], 1: -1, 2: -10, 3: -31, off: -48}, 1); dn[:int(off) + 1] = True
            b = nail(d_left, d_left + n_left, 4.0, np.array((.20, .25, 0)), y0 - 2, {d_left: -16, d_left + 1: -9, d_left + 2: -14, d_left + 3: -26, d_left + n_left: -48}, 0)
            lift = np.array((0, .5, 0)) * a["v1"] + np.array((0, 0, 1.18)) * (np.interp(off + .5, f, m.hips[:, 2]) - np.interp(off - .5, f, m.hips[:, 2])); fly(off, d_left, a["a1"], lift, b["a0"], np.array((0, 2.6, -1.2)) / FPS, a["p1"], -6.0, b["p0"], 2.0, y0, y0 - 2, off, d_left - 1, ease=(7, 7)); fly(d_left + n_left, F - 1, b["a1"], b["v1"], rf["ankle"][e], ve, b["p1"], -7.0, rf["pitch"][e], rf["pitch"][e] - rf["pitch"][e - 1], y0 - 2, y1, d_left + n_left, F - 1, ease=(9, 9))
        else:
            y0, y1 = run_yaw[s], run_yaw[ch.plan[sd][0]["n0"].__int__() + 5]; age = F - 1 - d_right; b = nail(d_right, F - 1, 4.0, np.array((ch.plan[sd][0]["x"], rf["ankle"][e][1] - 4.0 / FPS * age + .035, 0)), y1, {d_right: 22, d_right + 1: 9, d_right + 2: 1, d_right + 2.6: 0, F - 5: 0, F - 4: -3, F - 3: -9, F - 2: -17, F - 1: rf["pitch"][e]}, 0)
            fly(0, d_right, rf["ankle"][s], rf["ankle"][s + 1] - rf["ankle"][s] - down_ * rise(0) * .5, b["a0"], np.array((0, 3.0, -1.6)) / FPS, rf["pitch"][s], rf["pitch"][s + 1] - rf["pitch"][s], b["p0"], 1.0, y0, y1, 0, d_right, ease=(6, 7))
            for k in range(F - 7, F):          # the last frames on the floor turn into the chase's own
                w = float(ss((k - (F - 8)) / 6.0)); A[k] = A[k] * (1 - w) + rf["ankle"][q[k]] * w; DF[k], DT[k] = (mix(a[k:k + 1], rf[b][q[k]][None], w)[0] for a, b in ((DF, "foot"), (DT, "toe"))); P[k] += (rf["pitch"][q[k]] - P[k]) * w; A[k, 2] = -_sole_pts(sd, DF[k], DT[k])[:, 2].min() + w * (rf["ankle"][q[k], 2] + _sole_pts(sd, rf["foot"][q[k]], rf["toe"][q[k]])[:, 2].min())
        feet[sd] = dict(ankle=A, foot=DF, toe=DT, down=dn, pitch=P)
    for sd, g in SIDES: path(sd, g)
    m.feet = feet; m.speed = 4.0; kn0, kn1 = [{sd: ch.kn[sd][np.round(z).astype(int) % n] + ch.knee_more[sd] for sd, _ in SIDES} for z in (start + f, fc)]; kn = knees_out(m); kn = {sd: kn0[sd] * (1 - ss(f / 5)) + ((kn[sd] + 5) * ss(f / 5)) * (1 - ss((f - 29) / 8)) + kn1[sd] * ss((f - 29) / 8) for sd, _ in SIDES}
    m.want = m.hips[:, 2].copy(); m.ceil = ceiling(m, .985, False); m.hips[1:-1, 2] = softmin(m.hips[:, 2], m.ceil, .015)[1:-1]; solve_legs(m, kn)
    live = ss(f / 4) * (1 - ss((f - 29) / 7)); z = m.copy(); z.feet = None
    live_fingers(z, "Left", curve({3: 0, 9: 16, 20: 22, 28: 10, 33: 0}, f), 14); live_fingers(z, "Right", curve({3: 0, 8: 18, 20: 20, 28: 12, 33: 0}, f), 14)          # the claws spread in the air
    for b in M.NAMES:
        if any(w in b for w in M.FING): m.set_local(b, mix(m.local(b), z.local(b), live))
    for k, e in ((0, start), (F - 1, end)): m.D[k], m.hips[k] = ch.D[e], ch.hips[e]
    m.notes = dict(source=JUMP, start_chase_frame=start, end_chase_frame=end, start_chase_phase=round(start / n, 4), end_chase_phase=round(end / n, 4), left_off=round(off / FPS, 3), left_down=[round(d_left / FPS, 3), round((d_left + n_left) / FPS, 3)], right_down=[round(d_right / FPS, 3), round((F - 1) / FPS, 3)], lands=FLIGHT, landing_floor_speed=4.0, takeoff_floor_speed=round(v_edge, 3), leg_reach_error_mm=m.notes["leg_reach_error_mm"], hips_lowered_mm=round(float((m.want - m.hips[:, 2])[1:-1].max() * 1e3), 1)); return m

ALL = dict(patrol=patrol, chase=chase, jump=jump)

if __name__ == "__main__":
    M.AS_MADE = True
    import strip
    a = [q for q in sys.argv[1:] if not q.startswith("--")]
    for n in (a or ALL):
        m = ALL[n](); m.save(); print(json.dumps(check(m), default=str)); print(json.dumps(m.notes, default=str)); print(strip.sheet(m, "s,f", 12, size=300)[0])
        if "--novideo" not in sys.argv: print(strip.video(m, loops=2 if m.F > 40 else 3))
