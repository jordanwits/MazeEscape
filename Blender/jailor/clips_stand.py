"""The Jailor standing, searching, blinded and reeling: idle, search, flash_hit, stagger.

python clips_stand.py [names...] [--fast]   writes cache/clips/<name>.npz, prints the checks, draws renders/anim_<name>.png and .mp4

How the clips are made: the captured take IS the motion. wear() lays the captured turns of every joint, in the axes of its parent, on a pose of the Jailor
(stance() or a slowly changing pose), so the hunch and the carriage of the arms are constant offsets and the captured curves run on top at full size.
Several takes can be worn at once: breath from one, weight shift from another. Only what no take has (where the head looks in the search, the forearm on the cage) is keyed.
All values are world turns in degrees and metres: pitch + = forward, yaw + = to his left, roll + = leaning to his left."""
import sys, json
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
import motion as M
from motion import R, X, Y, Z, IX, TH, FPS, Ro, ss, unit, take, stance, curve, mix, onto, gsmooth, curl_mix
SIDES = (("Left", 1), ("Right", -1)); ARM = ("Arm", "ForeArm", "Hand"); tau = 2 * np.pi; TRUNK = ("Spine", "Spine1", "Spine2")
ORC, SAD, TWITCH, FLINCH, STUMBLE, REEL, WALK, LURCH, SCREAM = "X_Mutant_Whiteclown_N_Hallin_Orc_Idle", "X_Bomber_Bomber_Sad_Idle", "X_Animations_Mutant_TwitchIdle", "X_Animations_Mutant_HitFlinch", "X_Animations_Mutant_HitStumble", "X_SecurityGuard_SecurityGaurd_Stagger", "C_walk", "X_Animations_Mutant_ZombieWalk", "X_Animations_Mutant_Scream"
Z_ANK = TH[IX["LeftFoot"]][2]

# ---------------------------------------------------------------- wearing a capture
def share(hips=0, trunk=0, neck=0, head=0, shoulders=0, arms=0, fore=None, hands=None, fingers=0, **one):
    """how much of a take each joint gets: 1 = the captured turn, 0 = nothing; names of single bones overrule the groups"""
    fore = arms if fore is None else fore; hands = arms if hands is None else hands; k = dict(Hips=hips, Neck=neck, Head=head); k.update({b: trunk for b in TRUNK})
    for sd, _ in SIDES: k.update({sd + "Shoulder": shoulders, sd + "Arm": arms, sd + "ForeArm": fore, sd + "Hand": hands}); k.update({"%sHand%s%d" % (sd, f, j): fingers for f in M.FING for j in (1, 2, 3)})
    k.update(one); return {b: v for b, v in k.items() if np.any(v)}
def turns(src, b, at=0):
    """how a captured joint moves, in its parent's axes, away from its own frame `at` (None: from its average): rotation vectors"""
    r = Ro.from_matrix(src.D[:, 0] if b == "Hips" else src.local(b)); return (r * (r.mean() if at is None else r[at]).inv()).as_rotvec()
def later(v, frames, loop):
    """the same curve some frames later"""
    if not frames: return v
    k = np.arange(len(v)) - frames; a = np.concatenate([v, v, v]) if loop else v; k = k + len(v) if loop else k; return np.stack([np.interp(k, np.arange(len(a)), q) for q in a.T], 1)
def wear(m, src, k, at=0, late=None, travel=0.0):
    """lay a take's movement on top of m: k = share(...), late = {bone: frames}, travel = share of the hips' way (number or x, y, z)"""
    for b in M.NAMES:
        if b in k:
            v = later(turns(src, b, at), (late or {}).get(b, 0), m.loop) * np.broadcast_to(k[b], m.F)[:, None]; r = Ro.from_rotvec(v).as_matrix()
            if b == "Hips": m.turn("Hips", r)
            else: m.set_local(b, r @ m.local(b))
    m.hips = m.hips + (src.hips - (src.hips.mean(0) if at is None else src.hips[at])) * travel; return m
def play(key, at, loop=False, flip=False):
    """a take sampled at the given (fractional) frames of the capture"""
    s = take(key, loop=loop); D, h = s.sample(np.asarray(at, float)); q = M.Motion(D, h, loop, 0, key); return q.mirror() if flip else q
def warp(keys, t, loop=None, turn=None):
    """clock of a take: {second of the clip: frame of the capture}; smooth, never backwards. loop = seconds, turn = frames of one capture round"""
    k = sorted(keys); v = [float(keys[a]) for a in k]
    if loop: k, v = [a - loop for a in k] + k + [a + loop for a in k], [a - turn for a in v] + v + [a + turn for a in v]
    return PchipInterpolator(k, v)(np.clip(t, k[0], k[-1]))
def pull(m, side, deg, at=(-1, -.45, .05)):
    """swing a whole arm towards the middle of his body (and a little ahead), whatever way it points: deg per frame, half at the shoulder, half at the elbow"""
    g = 1 if side == "Left" else -1; to = np.array((g * at[0], at[1], at[2])); H = m.heads(); a, b, c = (H[:, IX[side + q]] for q in ARM); d = np.radians(np.broadcast_to(np.asarray(deg, float), (m.F,)))
    for bone, v, k in (("Arm", b - a, .75), ("ForeArm", c - b, .55)): ax = np.cross(unit(v), unit(to)); m.turn(side + bone, Ro.from_rotvec(ax * (d * k)[:, None]).as_matrix())
    return m
def crook(m, side, out=0, fwd=0, bend=0):
    """constant (or slow) change of how an arm is carried, in world axes: out = away from the body, fwd = forward, bend = elbow; degrees. The captured swing on top is untouched"""
    g = 1 if side == "Left" else -1; f = lambda q: np.broadcast_to(np.asarray(q, float), (m.F,)); m.turn(side + "Arm", R(Y, -g * f(out)) @ R(X, -f(fwd))); m.turn(side + "ForeArm", R(X, -f(bend))); return m
def knead(m, side, amount, wave=2.5):
    """close (+) or open (-) the fingers by so many degrees at the middle joint on top of what they do; the little finger begins, the others follow `wave` frames apart"""
    g = 1 if side == "Left" else -1
    for i, f in enumerate(("Pinky", "Ring", "Middle", "Index", "Thumb")):
        a = later(np.asarray(amount, float)[:, None], wave * i, m.loop)[:, 0]
        for j, k in enumerate((.8, 1.0, .6)): b = "%sHand%s%d" % (side, f, j + 1); m.set_local(b, R(Y * g if f != "Thumb" else np.array((.10, .55 * g, .83 * g)), a * k * (.4 if f == "Thumb" else 1)) @ m.local(b))
    return m
def aim(m, pitch, yaw, roll, sigma=7, neck=.45, k=1.0, life=1.0):
    """send the head where the keys say (world degrees), but leave its captured quick life on top: only the slow part of what it does is replaced; k = how firmly, life = share of the quick part that stays"""
    i = IX["Head"]; H = m.D[:, i].copy(); q = Ro.from_matrix(H).as_quat()
    for f in range(1, m.F): q[f] *= 1 if q[f] @ q[f - 1] >= 0 else -1
    q = np.concatenate([q] * 3) if m.loop else q; q = unit(gsmooth(q, sigma, False)); q = q[m.F:2 * m.F] if m.loop else q; slow = Ro.from_quat(q).as_matrix(); H = mix(slow, H, life); G = np.broadcast_to(turn3(pitch, yaw, roll), (m.F, 3, 3)); I = np.tile(np.eye(3), (m.F, 1, 1))
    C = mix(I, G @ slow.transpose(0, 2, 1), k); m.turn("Neck", mix(I, C, neck)); m.turn("Head", (C @ H) @ m.D[:, i].transpose(0, 2, 1)); return m
_FL = {}
def _flesh():
    if not _FL:
        import strip; x, t, W, _ = strip.dummy(); n = len(np.load(M.HERE + "/cache/hood_form.npz")["co"]); keep = np.arange(len(x)) < len(x) - n; g = lambda f: W[:, [i for i, q in enumerate(M.NAMES) if f(q)]].sum(1)
        _FL.update(x=x, t=t, W=W, body=np.nonzero(keep & (g(lambda q: q in ("Hips",) + TRUNK or "Leg" in q) > .7))[0]); _FL.update({sd: np.nonzero(keep & (g(lambda q: q == sd + "ForeArm" or q.startswith(sd + "Hand")) > .6))[0] for sd, _ in SIDES}); _FL.update({sd + " whole": np.nonzero(keep & (g(lambda q: q in (sd + "Arm", sd + "ForeArm") or q.startswith(sd + "Hand")) > .6))[0] for sd, _ in SIDES})
    return _FL
def off_body(m, side, frames=None):
    """how deep forearm and hand of one arm sit in trunk and legs (m, + = inside, - = distance), and how far out the whole arm reaches on its own side, per frame"""
    from scipy.spatial import cKDTree; L = _flesh(); V = m.skin(L["x"], L["W"], frames); t = L["t"]; a = L[side]; c = L[side + " whole"]; b = L["body"]; d_, w_ = [], []
    for v in V:
        f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); n = np.zeros_like(v)
        for k in range(3):
            for j in range(3): n[:, j] += np.bincount(t[:, k], f[:, j], len(v))
        n = n[b] / np.maximum(np.linalg.norm(n[b], axis=1, keepdims=True), 1e-12); d, i = cKDTree(v[b]).query(v[a]); s = ((v[a] - v[b][i]) * n[i]).sum(1); k = (s < 0) & (d < .13); d_.append(-s[k].min() if k.any() else -d.min()); w_.append(((1 if side == "Left" else -1) * v[c, 0]).max())
    return np.array(d_), np.array(w_)
def carriage(m, side, fwd=.5, margin=.012, wide=.855, sigma=5, rounds=7, step=2, pin=True):
    """find the slow change of how the arm is carried that keeps it off the thighs and the trunk and inside his width: away from the body (and forward by the share fwd) where it would touch, pulled in where it sticks out. The captured swing stays. pin: nothing is changed on the first frame, which is a matched pose"""
    from scipy.ndimage import maximum_filter1d; md = "wrap" if m.loop else "nearest"; n = m.F; fr = np.arange(0, n, step); up = np.zeros(n); inn = np.zeros(n); u = np.arange(n) / FPS; pinned = ss(u / .30) * ss((n / FPS - u) / .30) if pin else 1.0; g = lambda e: pinned * gsmooth(maximum_filter1d(np.interp(np.arange(n), fr, e, period=n if m.loop else None), 2 * sigma + 1, mode=md), sigma, m.loop)
    for i in range(rounds):
        q = pull(crook(m.copy(), side, out=up, fwd=up * fwd * 2), side, inn * 1.4)
        if i == rounds - 1: return q, up, inn
        d, w = off_body(q, side, fr); up += np.degrees(g(np.maximum(d + margin, 0)) / .85); inn += np.degrees(g(np.maximum(w - wide, 0)) / .9)
def arms_free(m, **o):
    r = []; feet = getattr(m, "feet", None)
    for sd, _ in SIDES: m, a, b = carriage(m, sd, **o); r += ["%s arm carried up to %.0f deg further out, %.0f further in" % (sd, a.max(), b.max())]
    m.notes["arms"] = r; print(r)
    if feet: m.feet = feet
    return m

# ---------------------------------------------------------------- tools
def spl(keys, t, loop=None):
    """C2 curve through keys (moves flow through keys instead of stopping at each one, unlike motion.curve); give two equal keys for a hold"""
    k = sorted(keys); v = np.array([np.asarray(keys[a], float) for a in k])
    if loop: k2 = [a - loop for a in k] + k + [a + loop for a in k]; return CubicSpline(k2, np.concatenate([v, v, v]), axis=0)(np.asarray(t) % loop)
    return CubicSpline(k, v, axis=0, bc_type="clamped")(np.clip(t, k[0], k[-1]))
def cyc(keys, t, T):
    """motion.curve for a loop of T seconds; a key at T itself is dropped"""
    return curve({a: v for a, v in keys.items() if a < T - 1e-6}, t, T)
def lag(x, frames, loop):
    """the same movement, later and a little softer: what is dragged along by something heavier"""
    x = np.asarray(x, float); k = np.arange(len(x)) - frames
    if loop: a = np.concatenate([x, x, x]); y = np.stack([np.interp(k + len(x), np.arange(len(a)), q) for q in a.reshape(len(a), -1).T], 1).reshape(x.shape)
    else: y = np.stack([np.interp(k, np.arange(len(x)), q) for q in x.reshape(len(x), -1).T], 1).reshape(x.shape)
    return gsmooth(y, max(frames * .5, .6), loop)
def turn3(pitch, yaw, roll):
    """yaw outermost: he pitches and rolls in the direction he is turned to (motion.gaze does it the other way round, which tips the head over at big yaws)"""
    p, y, r = np.broadcast_arrays(*[np.atleast_1d(np.asarray(q, float)) for q in (pitch, yaw, roll)]); return R(Z, y) @ R(X, p) @ R(Y, r)
def look(m, pitch, yaw, roll, neck=.45):
    n = m.F; G = np.broadcast_to(turn3(pitch, yaw, roll), (n, 3, 3)); i = IX["Head"]; I = np.tile(np.eye(3), (n, 1, 1))
    m.turn("Neck", mix(I, G @ m.D[:, i].transpose(0, 2, 1), neck)); m.turn("Head", G @ m.D[:, i].transpose(0, 2, 1)); return m
def square(n=2):
    """the even standing pose the stagger was built on, before stance() became uneven: only its carriage counts here, no clip starts or ends on it"""
    m = M.rest(n); m.loop = False; f = lambda v: np.full(n, float(v))
    for b, x in (("Hips", 4), ("Spine", 6), ("Spine1", 15), ("Spine2", 15)): m.turn(b, R(X, f(x)))
    M.gaze(m, 17, 0, 0, k=1, neck=.35)
    for sd, g in SIDES:
        m.turn(sd + "Shoulder", R(X, f(-14))); m.turn(sd + "Shoulder", R(Y, f(8 * g))); m.turn(sd + "Arm", R(Y, f(78 * g)) @ np.linalg.inv(m.D[:, IX[sd + "Arm"]])); m.turn(sd + "Arm", R(X, f(10))); m.turn(sd + "ForeArm", R(X, f(-22))); m.turn(sd + "ForeArm", R(Z, f(-12 * g))); M.fingers(m, sd, M.RELAX)
    m.hips[:, 2] = 1.475; m.hips[:, 1] += .02; M.stand_feet(m, M.STAND_XY, M.STAND_YAW); return m
def swing(m, yaw, roll=None, k=1.0, sigma=3, lags=(0, 1, 2), life=1.0):
    """send the chest round to `yaw` (world degrees per frame; roll: + = leaning to his right), lower back first and upper back last, but leave its captured quick life on top (the share `life` of it); k = how firmly"""
    if roll is not None:
        q = np.degrees(np.arcsin(np.clip(m.D[:, IX["Spine2"], 2, 0], -1, 1))); d = (gsmooth(q, sigma, m.loop) - np.broadcast_to(roll, m.F)) * k; d = d - (d[0] if not m.loop else 0); ax = R(Z, M.chest_yaw(m))
        for b, w, l in zip(TRUNK, (.30, .35, .35), lags): m.turn(b, ax @ R(Y, w * later(d[:, None], l, m.loop)[:, 0]) @ ax.transpose(0, 2, 1))
    y = np.degrees(np.unwrap(np.radians(M.chest_yaw(m)))); slow = gsmooth(y, sigma, m.loop); d = (np.broadcast_to(yaw, m.F) - slow) * k + (y - slow) * (np.asarray(life) - 1); d = d - (d[0] if not m.loop else 0)
    for b, q, l in zip(TRUNK, (.30, .35, .35), lags): m.turn(b, R(Z, q * later(d[:, None], l, m.loop)[:, 0]))
    return m
def flex(m, side, deg):
    """open (-) or close (+) an elbow about its own axis, degrees per frame"""
    H = m.heads(); a, b, c = (H[:, IX[side + q]] for q in ARM); m.turn(side + "ForeArm", Ro.from_rotvec(unit(np.cross(b - a, c - b)) * np.radians(np.broadcast_to(np.asarray(deg, float), (m.F,)))[:, None]).as_matrix()); return m
def rotvec(A): return Ro.from_matrix(A).as_rotvec()
def bend(m, sd, keep=.15):
    """where a knee points: its offset from the line hip to ankle; keep = how much of the thigh's own forward goes in (motion.leg's guess)"""
    H = m.heads(); a, b, c = (H[:, IX[sd + q]] for q in ("UpLeg", "Leg", "Foot")); u = unit(c - a); k = b - a; k = k - (k * u).sum(1, keepdims=True) * u; return unit(k) * np.minimum(np.linalg.norm(k, axis=1) / .06, 1)[:, None] + m.D[:, IX[sd + "UpLeg"]] @ np.array((0, -1., 0)) * keep
def on_stance(m):
    """shift a loop that breathes around the stance by a constant so that its first frame is exactly the stance"""
    s = stance(2); D = m.D[:, 0]; m.turn("Hips", D @ D[0].T @ s.D[0, 0] @ D.transpose(0, 2, 1))
    for b in M.NAMES[1:]:
        if "Leg" in b or "Foot" in b or "Toe" in b: continue
        L = m.local(b); m.set_local(b, s.local(b)[0] @ L[0].T @ L)
    m.hips = m.hips - m.hips[0] + s.hips[0]; return m
_KN = {}
def stand(m):
    """motion.stand_feet, but the knees point where they point in stance(), so that a clip really starts from stance (motion.leg's own guess moves a bent knee a little every time it is asked)"""
    if not _KN: H = stance(2).heads()[0]; _KN.update({sd: (lambda a, b, c: (b - a) - ((b - a) @ unit(c - a)) * unit(c - a))(*[H[IX[sd + q]] for q in ("UpLeg", "Leg", "Foot")]) for sd, _ in SIDES})
    f = {}
    for sd, _ in SIDES: Rz = np.repeat(Ro.from_euler("z", M.STAND_YAW[sd], degrees=True).as_matrix()[None], m.F, 0); f[sd] = dict(ankle=np.repeat([[*M.STAND_XY[sd], Z_ANK]], m.F, 0), foot=Rz, toe=Rz)
    return M.apply_feet(m, f, _KN)
def hand(side, fingers, palm):
    """world turn of a hand whose fingers point along `fingers` with the palm facing `palm`"""
    g = 1 if side == "Left" else -1; f = unit(np.atleast_2d(np.asarray(fingers, float))); p = np.atleast_2d(np.asarray(palm, float)); p = unit(p - (p * f).sum(1, keepdims=True) * f); x = f * g; z = -p; y = np.cross(z, x); return np.stack([x, y, z], 2)
def fing(m, side, keys, t=None, spread=.6, loop=None, wave=0):
    """fingers keyed in time, the little finger first and the thumb last (wave = seconds between neighbours)"""
    t = m.t if t is None else t; out = {}; order = dict(Pinky=0, Ring=1, Middle=2, Index=3, Thumb=4)
    for f in M.FING: v = curve({k: np.asarray(c[f], float) for k, c in keys.items()}, t - wave * order[f] if not loop else (t - wave * order[f]) % loop, loop); out[f] = [v[:, j] for j in range(3)]
    return M.fingers(m, side, out, spread)
def arm_keys(m, side, keys, lags=(0, 1.0, 2.0), smooth=.8):
    """pose-to-pose arm: keys = {seconds: None (as it hangs now) or dict(w=wrist, e=elbow direction, f=fingers, p=palm, s='world'|'head'|'chest') or {bone: local turn}}.
    Every key is solved by IK on the body as it is at that moment, then the turns of the joints are interpolated, so the hand travels on arcs; lags = frames each joint trails behind"""
    ks = sorted(keys); Q = {b: [] for b in ARM}
    for a in ks:
        k = keys[a]; f = int(round(a * FPS)); f = min(max(f, 0), m.F - 1); h = M.hold(m, f, 2)
        if k is not None and "w" in k:
            S = np.eye(3); o = np.zeros(3); s = k.get("s", "world")
            if s == "head": S = h.D[0, IX["Head"]]; o = h.heads()[0, IX["Head"]]
            if s == "face": S = R(Z, np.degrees(np.arctan2(*(h.D[0, IX["Head"]] @ np.array((0, -1., 0)))[:2] * (1, -1)))[None])[0]; o = h.heads()[0, IX["Head"]]          # head joint, level, turned with the face
            if s == "chest": S = R(Z, M.chest_yaw(h)[:1])[0]; o = h.heads()[0, IX[side + "Arm"]]
            h.arm(side, (o + S @ np.asarray(k["w"], float))[None], hand(side, S @ np.asarray(k["f"], float), S @ np.asarray(k["p"], float))[0], (S @ np.asarray(k["e"], float))[None]); h.roll_arm(side)
        for b in ARM: Q[b].append(Ro.from_matrix(k[b] if k is not None and b in k else h.local(side + b)[0]).as_quat())
    for b, l in zip(ARM, lags):
        q = np.array(Q[b])
        for i in range(1, len(q)): q[i] *= 1 if q[i] @ q[i - 1] >= 0 else -1
        t = np.clip(m.t - l / FPS, ks[0], ks[-1]); v = PchipInterpolator(ks, q, axis=0)(t)
        if smooth: v0 = v[0]; v = gsmooth(v, smooth, False); v = v + (v0 - v[0]) * (1 - ss((m.t - ks[0]) / .12))[:, None]
        m.set_local(side + b, Ro.from_quat(v).as_matrix())
    return m

def fly(m, side, keys, end, at, late=(1.0, 2.0)):
    """throw an arm: keys = {seconds: None (as it hangs in frame 0) or dict(w=wrist, e=elbow direction, f=fingers, p=palm)} in axes that turn with the chest (yaw only), wrist measured from the joint `at`; it begins as it hangs and arrives as it is in the last frame of `end`.
    The wrist flies on one smooth path, solved by IK in every frame; late = frames the elbow's direction and the hand trail behind it"""
    t = m.t; T = t[-1]; g = 1 if side == "Left" else -1; own = [m.local(side + b) for b in ARM]
    def seen(q, f):
        S = R(Z, M.chest_yaw(q)[f:f + 1])[0].T; H = q.heads()[f]; a, b, c = (H[IX[side + j]] for j in ARM); D = q.D[f, IX[side + "Hand"]]; return dict(w=S @ (c - H[IX[at]]), e=S @ unit(b - (a + c) / 2), f=S @ (D @ np.array((g, 0, 0))), p=S @ (D @ np.array((0, 0, -1.))))
    k0 = seen(m, 0); K = {0.0: k0} | {a: k or k0 for a, k in keys.items()} | {T: seen(end, end.F - 1)}; v = {q: curve({a: np.asarray(k[q], float) for a, k in K.items()}, t) for q in "wefp"}; S = R(Z, M.chest_yaw(m)); d = lambda q, l=0: np.einsum("fij,fj->fi", S, later(v[q], l, False))
    m.arm(side, m.head(at) + d("w"), hand(side, d("f", late[1]), d("p", late[1])), d("e", late[0])); m.roll_arm(side)
    for b, L in zip(ARM, own): m.set_local(side + b, mix(L, m.local(side + b), ss(t / .15)))          # the first frame is a matched pose: exactly as it hangs
    return m

# ---------------------------------------------------------------- steps
def steps(m, plan, speed, knee=None, lift=.11):
    """feet from a list of footholds: plan = {side: [dict(on, off, x, y, yaw, land, push, ti, to)]}, seconds; y = ankle at the moment `on`, afterwards the foothold runs back at `speed`.
    land = sole angle at touchdown (+ heel first, - ball first), push = sole angle when it leaves (+ on the ball, heel up), ti / to = seconds of the two rolls.
    Between two footholds the ankle flies with the speeds it has at both ends."""
    n = m.F; T = n / FPS; t = m.t; feet = {}
    for sd, pl in plan.items():
        S = M.sole(sd); fi = IX[sd + "Foot"]; A = TH[fi]; pl = sorted(pl, key=lambda q: q["on"])
        def planted(q, a):
            """ankle, heading, sole pitch (+ toes up) on foothold q at time a"""
            u = a - q["on"]; v = q["off"] - a; P = q["land"] * (1 - ss(np.clip(u / q["ti"], 0, 1))) if u < q["ti"] else 0.0
            if v < q["to"]: P = -q["push"] * (1 - np.clip(v / q["to"], 0, 1)) ** 1.8
            Rz = Ro.from_euler("z", q["yaw"], degrees=True).as_matrix(); NF = Rz @ M.rot((1, 0, 0), -P); c = S["heel"] if P > 0 else S["ball"]; base = np.array([q["x"], q["y"] + speed * u, Z_ANK]); return base + Rz @ (c - A) - NF @ (c - A), P
        an = np.zeros((n, 3)); pi = np.zeros(n); ya = np.zeros(n); tb = np.zeros(n); dn = np.zeros(n, bool)
        for f in range(n):
            a = t[f]; hit = None
            for q in pl:
                for o in ((0, T, -T) if m.loop else (0,)):
                    if q["on"] - 1e-6 <= a + o <= q["off"] + 1e-6: hit = (q, a + o)
            if hit: an[f], pi[f] = planted(*hit); ya[f] = hit[0]["yaw"]; dn[f] = True; tb[f] = 0 if pi[f] < 0 else pi[f]; continue
            best = None
            for i, q in enumerate(pl):          # the flight this moment lies in
                nx = pl[(i + 1) % len(pl)]; w = T if i + 1 == len(pl) else 0
                for o in ((0, T, -T) if m.loop else (0,)):
                    if q["off"] < a + o < nx["on"] + w: best = (q, nx, w, a + o)
            q, r, w, a = best; d = r["on"] + w - q["off"]; u = (a - q["off"]) / d; e = 1e-3; p0, P0 = planted(q, q["off"]); p0b, P0b = planted(q, q["off"] - e); p1, P1 = planted(r, r["on"]); p1b, P1b = planted(r, r["on"] + e); v0 = (p0 - p0b) / e * d; v1 = (p1b - p1) / e * d
            h0, h1, g0, g1 = 2 * u ** 3 - 3 * u ** 2 + 1, -2 * u ** 3 + 3 * u ** 2, u ** 3 - 2 * u ** 2 + u, u ** 3 - u ** 2; an[f] = p0 * h0 + p1 * h1 + v0 * g0 + v1 * g1; an[f, 2] += r.get("lift", lift) * (np.sin(np.pi * u ** .85) ** 2)
            pi[f] = P0 * h0 + P1 * h1 + np.clip((P0 - P0b) / e * d, -60, 60) * g0 + np.clip((P1b - P1) / e * d, -60, 60) * g1; ya[f] = q["yaw"] + (r["yaw"] - q["yaw"]) * ss(u); k = 1 - ss(u / .35); tb[f] = pi[f] * (1 - k) if pi[f] < 0 else pi[f]
        Rz = R(Z, ya); NF = Rz @ R(X, -pi); NT = Rz @ R(X, -tb); low = (NF @ (np.array([S["heel"], S["ball"]]) - A).T)[:, 2].min(1) + an[:, 2]; tip = (NT @ (S["toe"] - S["ball"]))[:, 2] + (NF @ (S["ball"] - A))[:, 2] + an[:, 2]; low = np.minimum(low, tip)
        add = np.where(dn, 0, np.maximum(.010 - low, 0)); an[:, 2] += np.where(dn, 0, gsmooth(add, 1.0, m.loop)); feet[sd] = dict(ankle=an, foot=NF, toe=NT, down=dn)
    for i in range(3):          # the real soles, measured on the skinned mesh: down = on the floor (the ball may squash 4 mm), in the air = clear of it
        q = m.copy(); M.apply_feet(q, feet, knee)
        if i == 2: break
        for sd in feet:
            low = sole_low(q, sd); f = feet[sd]; dn = f["down"]; c = np.where(dn, np.clip(low, -np.inf, np.inf) - np.clip(low, -.004, 0), np.minimum(low - .006, 0)); g = gsmooth(c, 1.0, m.loop); f["ankle"][:, 2] -= np.where(dn, c, np.minimum(g, c))
    m.D, m.hips, m.notes = q.D, q.hips, q.notes; m.speed = speed; m.feet = feet; end = m.T; m.notes["steps_s"] = {sd: dict(down=[round(k["on"] % end if m.loop else k["on"], 3) for k in pl if m.loop or 0 < k["on"] < end], up=[round(k["off"] % end if m.loop else k["off"], 3) for k in pl if m.loop or 0 < k["off"] < end]) for sd, pl in plan.items()}; return m

_SL = {}
def sole_low(m, sd):
    """height of the lowest point of the skinned foot, per frame"""
    if sd not in _SL: co, _t = M.body.load(0); W = M.body.weights_for(co); q = M.body.t_pose().skin(co, W); k = (W[:, IX[sd + "Foot"]] + W[:, IX[sd + "ToeBase"]] > .4) & (q[:, 2] < .09); _SL[sd] = (M.body.bind().skin(co, W)[k], W[k])
    return m.skin(*_SL[sd])[..., 2].min(1)

# ---------------------------------------------------------------- checks
_HD = {}
def in_head(m, side, bones=("ForeArm", "Hand"), step=1):
    """signed depth (m, + = inside) of the flesh of an arm in the closed shell round cage and hood: (F, points), the bone share each point has along the forearm (0 elbow .. 1 wrist, 2 = hand)"""
    import strip; x, t, W, _ = strip.dummy()
    if not _HD:
        n = len(np.load(M.HERE + "/cache/hood_form.npz")["co"]); h = M.rest(2).skin(x[-n:], W[-n:], [0])[0]; h = h[:-2].reshape(60, 96, 3); c = np.array((0, -.125)); th = np.linspace(-np.pi, np.pi, 181); r = np.zeros((60, 181))
        for i in range(60): a = np.arctan2(h[i, :, 0], -(h[i, :, 1] - c[1])); o = np.argsort(a); a = a[o]; q = np.hypot(h[i, :, 0], h[i, :, 1] - c[1])[o]; r[i] = np.interp(th, np.r_[a - tau, a, a + tau], np.r_[q, q, q])
        from scipy.interpolate import RegularGridInterpolator; _HD.update(f=RegularGridInterpolator((h[:, 0, 2], th), r, bounds_error=False, fill_value=0.0), c=c, z=(h[0, 0, 2], h[-1, 0, 2]))
    hb = [i for i, q in enumerate(M.NAMES) if q.startswith(side + "Hand")]; w = W[:, [IX[side + "ForeArm"]]].sum(1) * ("ForeArm" in bones) + W[:, hb].sum(1) * ("Hand" in bones); k = np.nonzero(w > .6)[0][::step]; V = m.skin(x[k], W[k]); g = 1 if side == "Left" else -1
    P = np.einsum("fvj,fjk->fvk", V - m.heads()[:, None, IX["Head"]], m.D[:, IX["Head"]]) + TH[IX["Head"]]; a = np.arctan2(P[..., 0], -(P[..., 1] - _HD["c"][1])); r = np.hypot(P[..., 0], P[..., 1] - _HD["c"][1]); dep = np.where(P[..., 2] < _HD["z"][1] - .02, _HD["f"](np.stack([P[..., 2], a], -1)) - r, -9.0); dep = np.where(P[..., 2] < _HD["z"][0], -9.0, dep)
    T = M.rest(2).skin(x[k], W[k], [0])[0]; s = np.where(W[k][:, hb].sum(1) > .5, 2.0, np.clip((g * T[:, 0] - g * TH[IX[side + "ForeArm"]][0]) / M.FARM[side], 0, 1)); return dep, s, P
def cage_gap(m):
    """worst depth in mm (+ = inside the shell) of upper forearm, lower forearm and hand, with its frame"""
    o = {}
    for sd, _g in SIDES:
        d, s, _p = in_head(m, sd)
        for nm, q in (("elbow half", s <= .5), ("wrist half", (s > .5) & (s <= 1)), ("hand", s > 1)): e = d[:, q].max(1); o[sd + " " + nm] = (round(float(e.max()) * 1e3), int(e.argmax()))
    return o
def checks(m):
    """everything the brief asks for, from the finished clip"""
    import strip; r = M.report(m); H = m.heads(); x, t, W, _ = strip.dummy(); V = m.skin(x, W); fl = V[..., 2].min(1); o = dict(name=m.name, frames=m.F, seconds=round(m.T, 3), hips_z=[float(v) for v in r["hips_z"]], hips_y=[round(float(v), 3) for v in (H[:, 0, 1].min(), H[:, 0, 1].max())], hips_x=[round(float(v), 3) for v in (H[:, 0, 0].min(), H[:, 0, 0].max())], hood_top=round(float(V[:, W[:, IX["Head"]] > .99, 2].max()), 3), all_top=round(float(V[..., 2].max()), 3), skin_x=[round(float(V[..., 0].min()), 3), round(float(V[..., 0].max()), 3)], skin_y=[round(float(V[..., 1].min()), 3), round(float(V[..., 1].max()), 3)], lowest_mm=round(float(fl.min()) * 1e3, 1))
    a = np.diff(np.concatenate([H, H[:2]]) if m.loop else H, 2, axis=0) * FPS ** 2; a = np.linalg.norm(a, axis=2); body = [i for i, q in enumerate(M.NAMES) if "Toe" not in q and "Hand" not in q]; j = np.unravel_index(a[:, body].argmax(), a[:, body].shape); o["acc_body"] = (round(float(a[:, body].max())), M.NAMES[body[j[1]]], int(j[0]) + 1); hd = [IX["LeftHand"], IX["RightHand"]]; j = np.unravel_index(a[:, hd].argmax(), a[:, hd].shape); o["acc_hand"] = (round(float(a[:, hd].max())), ("Left", "Right")[j[1]], int(j[0]) + 1)
    if m.loop: d = np.concatenate([H, H[:3]]); v = np.diff(d, axis=0); o["seam_step_mm"] = round(float(np.linalg.norm(v[m.F - 1], axis=1).max()) * 1e3, 1); o["neighbour_steps_mm"] = [round(float(np.linalg.norm(v[k], axis=1).max()) * 1e3, 1) for k in (m.F - 2, m.F)]; o["seam_acc"] = round(float(a[m.F - 2:].max()), 1)
    o["slide_mm"] = {}
    for sd, _g in SIDES:
        S = M.sole(sd); i = IX[sd + "Foot"]; dn = m.feet[sd]["down"] if hasattr(m, "feet") and "down" in m.feet[sd] else np.ones(m.F, bool); hb = [H[:, i] + m.D[:, i] @ (S[q] - TH[i]) for q in ("heel", "ball")]; e = []
        for k in range(m.F if m.loop else m.F - 1):
            l = (k + 1) % m.F
            if dn[k] and dn[l]: v = [np.linalg.norm((p[l] - p[k])[:2] - (0, m.speed / FPS)) for p in hb if max(p[k, 2], p[l, 2]) < .030]; e += [min(v) * 1e3] if v else [99.]
        o["slide_mm"][sd] = round(max(e), 2) if e else None
        if not dn.all(): u = np.nonzero(dn & ~np.roll(dn, 1))[0] if m.loop else [k for k in range(1, m.F) if dn[k] and not dn[k - 1]]; w = np.nonzero(~dn & np.roll(dn, 1))[0] if m.loop else [k for k in range(1, m.F) if not dn[k] and dn[k - 1]]; o.setdefault("contact_s", {})[sd] = dict(down=[round(k / FPS, 2) for k in u], up=[round(k / FPS, 2) for k in w])
    s0 = stance(2).heads()[0]; o["from_stance_mm"] = [round(float(np.linalg.norm(H[k] - s0, axis=1).max()) * 1e3, 1) for k in (0, -1)]; o["leg_reach_error_mm"] = {k: round(v * 1e3, 1) for k, v in m.notes.get("leg_reach_error", {}).items()}; o["hips_lowered_mm"] = round(m.notes.get("hips_lowered_max", 0) * 1e3); return o
def faith(m):
    """per joint: range in percent of the take it wears (on this clip's own clock) and how well the two curves agree (1 = same movement)"""
    o = {}
    for b in ("Hips",) + TRUNK + ("Neck", "Head") + tuple(sd + q for sd, _ in SIDES for q in ("Shoulder",) + ARM): a, c = turns(m, b, None), turns(m.worn[b], b, None); o[b] = "%.0f%% %.2f" % (100 * np.linalg.norm(a, axis=1).max() / np.linalg.norm(c, axis=1).max(), (a * c).sum() / np.sqrt((a ** 2).sum() * (c ** 2).sum()))
    return o

# ---------------------------------------------------------------- the clips
LATE = {b: f for sd, _ in SIDES for b, f in ((sd + "Shoulder", 1), (sd + "Arm", 2), (sd + "ForeArm", 3), (sd + "Hand", 4))}
def carry_over(m, breath, full=(.075, -.085), straight=(155, 155), soft=(137, 138), lag_=(3, 6)):
    """the weight lies on one leg at a time: where his hips are between `full` (all of it on the left leg, all of it on the right one) decides how far each knee is open. The leg that carries is pushed almost straight, the free one gives, so the pelvis rises over the standing leg and its free side drops;
    the spine leans back over the standing leg a little later. In the middle, on the way over, both knees give. First frame = as it is (stance). breath = take whose small rise and fall of the knees is kept on top"""
    st = stance(2); x = m.hips[:, 0]; x0 = st.hips[0, 0]; H = m.heads(); kn = {}
    ang = lambda D: np.degrees(np.arccos(np.clip((M.THIGH["Left"] ** 2 + M.SHIN["Left"] ** 2 - D ** 2) / (2 * M.THIGH["Left"] * M.SHIN["Left"]), -1, 1))); far = lambda a: np.sqrt(M.THIGH["Left"] ** 2 + M.SHIN["Left"] ** 2 - 2 * M.THIGH["Left"] * M.SHIN["Left"] * np.cos(np.radians(a)))
    def knee(q, sd): h = q.heads(); return ang(np.linalg.norm(h[:, IX[sd + "Foot"]] - h[:, IX[sd + "UpLeg"]], axis=1))
    l0, r0 = knee(st, "Left")[0], knee(st, "Right")[0]; f = PchipInterpolator((-9, full[1], -.01, x0, full[0], 9), (soft[0], soft[0], soft[0] + 3, l0, straight[0], straight[0])); g = PchipInterpolator((-9, full[1], -.01, x0, full[0], 9), (straight[1], straight[1], soft[1] + 4, r0, soft[1], soft[1]))
    v = np.gradient(np.concatenate([x, x, x]))[m.F:2 * m.F] * FPS; give = gsmooth(np.abs(v), 3, m.loop) * 45; give = give - give[0]
    for sd, k in (("Left", f), ("Right", g)): b = knee(breath, sd); kn[sd] = far(np.clip(k(x) - give + (b - b[0]) * .8, 115, 161))
    ank = {sd: np.array((*M.STAND_XY[sd], Z_ANK)) for sd, _ in SIDES}; off = {sd: np.einsum("fij,j->fi", m.D[:, 0], M.OFF[IX[sd + "UpLeg"]]) for sd, _ in SIDES}; dz = np.zeros(m.F); ro = np.zeros(m.F)
    def miss(dz, ro): Q = R(Y, -ro); return np.stack([np.linalg.norm(m.hips + dz[:, None] * Z + np.einsum("fij,fj->fi", Q, off[sd]) - ank[sd], axis=1) - kn[sd] for sd in ("Left", "Right")], 1)
    for _ in range(12):
        e = miss(dz, ro); a = (miss(dz + 1e-4, ro) - e) / 1e-4; b = (miss(dz, ro + 1e-2) - e) / 1e-2; J = np.stack([a, b], 2); s = np.linalg.solve(J, e[:, :, None])[:, :, 0]; dz = dz - np.clip(s[:, 0], -.03, .03); ro = ro - np.clip(s[:, 1], -4, 4)
    dz, ro = gsmooth(dz, 1.5, m.loop), gsmooth(ro, 1.5, m.loop); m.notes["pelvis"] = "rises %.0f..%.0f mm, free hip drops %.0f..%.0f deg" % (dz.min() * 1e3, dz.max() * 1e3, ro.min(), ro.max()); m.turn("Hips", R(Y, -ro)); m.hips[:, 2] += dz
    m.turn("Spine", R(Y, lag(ro, lag_[0], m.loop) * .8)); m.turn("Spine2", R(Y, lag(ro, lag_[1], m.loop) * .5)); return m
def idle():
    """a huge tired animal that never stands even. Breath, shoulders, arms and hands: Orc Idle at full size, three breaths of unequal length. He begins as stance() has him, hanging on his left leg, settles deeper into it, then the weight goes over to the right leg (Sad Idle, mirrored), stays there, and comes back:
    the leg that carries him is pushed almost straight, the other one gives and its hip drops. While he hangs on the right leg something makes him listen: shoulders and arms jerk, the head comes up and sinks again over three seconds: Twitch Idle."""
    n = 252; t = np.arange(n) / FPS; T = n / FPS; m = stance(n); m.loop = True
    orc = play(ORC, warp({0: 14, 2.55: 86, 5.70: 164}, t, T, 221), True)
    two = play(SAD, warp({1.55: 0, 1.85: 1.5, 3.30: 26, 5.85: 51, 7.45: 82, 7.8: 84}, t), True, flip=True); hnd = play(SAD, warp({4.1: 0, 4.4: 1.5, 8.1: 82.5, 8.4: 84}, t), True, flip=True); one = play(SAD, warp({0: 0, .10: .8, 1.0: 20, 1.6: 38, 2.7: 82, 2.9: 84}, t), True)
    tw = play(TWITCH, warp({2.75: 0, 3.0: 1.5, 7.5: 118, 7.8: 120}, t), True)
    a, b = .12, .53; wear(m, one, share(hips=a * .85, trunk=a * 1.6, neck=a, head=a, shoulders=.3, arms=.3), travel=(a, a, .3)); wear(m, two, share(hips=b * .5, trunk=b * .75, neck=b * .6, head=b * .6, shoulders=.6, LeftArm=.5, LeftForeArm=.5, LeftHand=.5), travel=(b, b * .5, .3)); wear(m, hnd, share(RightArm=.45, RightForeArm=.45, RightHand=.45))          # the right hand goes its own way, a second and a half after the trunk
    wear(m, tw, share(trunk=1, neck=1, head=1, shoulders=.8, arms=.40, fore=.32, hands=.42), travel=1)
    wear(m, orc, share(hips=1, trunk=1, neck=1, head=1, shoulders=1.05, arms=1.05, hands=1.3, fingers=2.2), late=LATE, travel=1)
    knead(m, "Right", curve({0: 0, 1.5: 0, 2.2: 30, 2.6: 34, 3.35: -6, 4.0: 0, 5.6: 4, 6.3: 22, 6.9: 0, T: 0}, t)); knead(m, "Left", curve({0: 0, .5: 10, 1.1: 0, 3.5: 0, 3.75: 26, 4.3: 20, 5.2: -8, 6.4: 2, 7.0: 24, 7.7: 4, T: 0}, t))          # the fingers work: slowly shut, open again, one after the other
    over = lag(ss((.05 - m.hips[:, 0]) / .12), 7, True); swing(m, np.degrees(np.unwrap(np.radians(M.chest_yaw(m)))) - 24 * over); crook(m, "Left", fwd=9 * lag(over, 5, True), bend=8 * lag(over, 9, True)); crook(m, "Right", fwd=-6 * lag(over, 5, True), bend=-10 * lag(over, 9, True))          # over the right leg his left side comes forward, so the two halves of the loop are two different figures
    on_stance(m); carry_over(m, orc); on_stance(m); stand(m); m = arms_free(m, step=3, margin=.022); m.worn = {b: orc for b in M.NAMES}; m.notes["planted"] = "both feet, whole clip"; m.notes["foot_down_phase"] = dict(Left=[], Right=[]); m.name = "idle"; return m
def search():
    """he has lost someone. Trunk, shoulders and arms: the lurching walk's (Zombie Walk) one long twist to his right and one to his left, played once, with the joints' delays turned round so that the head leads and the hips follow;
    in between he drops low and sweeps the floor in one heavy move, chest first: Scream's crouch at half size; Orc Idle breathes underneath. Keyed: where the head looks, its listening tilt, and the last angry breath"""
    n = 204; t = np.arange(n) / FPS; T = n / FPS; m = stance(n); m.loop = True; c = lambda k, a=0: spl({0: a} | k, t, T)
    lz = play(LURCH, warp({0: 6, .30: 7.2, 1.15: 16, 2.25: 37, 3.30: 57, 4.15: 71, 5.35: 105, 6.25: 121.5}, t, T, 121), True)
    sc = play(SCREAM, warp({0: 0, 2.05: 0, 2.25: 6, 2.62: 15, 3.05: 27, 3.45: 39, 3.95: 53, 4.35: 63, 4.75: 73, 5.2: 84, T: 84}, t))
    orc = play(ORC, warp({0: 14, 2.4: 90, 4.95: 152, 5.85: 186}, t, T, 221), True); deep = 1 + .9 * curve({0: 0, 4.8: 0, 5.6: 1, 6.2: 1, T: 0}, t)
    back = {b: f for sd, _ in SIDES for b, f in ((sd + "Shoulder", 2), (sd + "Arm", 4), (sd + "ForeArm", 6), (sd + "Hand", 7))} | dict(Spine2=1, Spine1=3, Spine=5, Hips=7)
    wear(m, lz, share(hips=.42, trunk=.9, neck=.35, head=.35, shoulders=.8, arms=.6, hands=.8), late=back, travel=(.20, .25, .8))
    wear(m, sc, share(hips=.5, trunk=.5, neck=.5, head=.5, shoulders=.6, arms=.42, fingers=.6), travel=(.6, .5, .45))
    m.turn("Spine1", R(X, -9 * c({.4: 0, 1.1: 1, 2.0: 1, 2.7: 0, 6.6: 0})))
    wear(m, orc, share(hips=1, trunk=deep, neck=1, head=1, shoulders=1.05 * deep, arms=1, hands=1.3, fingers=2), late=LATE, travel=1)
    # the sweep from his right to his left: one move with one peak of speed. The chest sets off first, the head hangs on to what it was looking at for four frames, then follows down and across
    a0, d0 = 2.32, 1.92; go = lambda late: (lambda u: u ** 3 * (10 - 15 * u + 6 * u * u))(np.clip((t - a0 - late) / d0, 0, 1)); free = ss((t - 2.05) / .25) * (1 - ss((t - 4.15) / .35))
    ys = cyc({0: 9, .40: 6, .80: -17, 1.10: -37, 1.55: -36, 1.95: -33, 2.19: -36, 4.11: 43, 4.40: 38, 4.95: 36, 5.20: 41, 5.60: 27, 6.05: 14, 6.45: 9}, t, T); ys = np.where((t > a0 - .13) & (t < a0 - .13 + d0), -36 + 79 * go(-.12), ys); swing(m, ys, life=1 - .6 * free); y = np.degrees(np.unwrap(np.radians(M.chest_yaw(m)))); swing(m, y + (ys - y) * free * .85, sigma=.4, lags=(0, 0, 0))          # what the crouch still kicks into the twist is taken out where it happens
    hy = c({.12: 5, .30: -5, .70: -64, .90: -59, 1.25: -56, 1.92: -58, 2.06: -67, 2.30: -65, 2.45: -65, 4.24: 64, 4.42: 57, 4.95: 58, 5.05: 63, 5.42: 60, 5.95: 22, 6.3: -1}, 3); hy = hy + (-65 + 129 * go(0) - hy) * np.where((t > a0) & (t < a0 + d0), 1, 0)
    hr = c({.6: 0, 1.0: -15, 1.2: -12, 1.95: -12, 2.35: -4, 3.3: 0, 4.35: -15, 4.55: -12, 5.3: -14, 5.9: -3}, -5); hp = 17 + c({.3: 5, .8: -11, 1.0: -7, 2.0: -8, 2.32: -6, 3.25: 22, 4.24: -11, 4.5: -8, 5.3: -9, 5.8: -14, 6.35: 6})
    aim(m, hp, hy, hr, life=1 - free); m.hips[:, 0] += cyc({0: 0, 1.1: -.075, 2.2: -.095, 3.3: -.06, 4.3: .015, 5.3: .02, 6.0: 0}, t, T)
    crook(m, "Right", fwd=9 * cyc({3.4: 0, 4.0: 1, 4.2: 1, 4.8: 0}, t, T)); crook(m, "Left", fwd=24 * cyc({2.9: 0, 3.75: 1, 4.05: 1, 4.7: 0}, t, T), out=-7 * cyc({3.7: 0, 4.2: 1, 4.8: 0}, t, T)); on_stance(m); stand(m); m = arms_free(m, wide=.825, margin=.018, fwd=.9, sigma=4, rounds=9); m.worn = {b: lz for b in M.NAMES}; m.notes["planted"] = "both feet, whole clip"; m.notes["foot_down_phase"] = dict(Left=[], Right=[]); m.name = "search"; return m
MASS = (("Hips", "Spine", .16), ("Spine", "Spine1", .13), ("Spine1", "Spine2", .13), ("Spine2", "Neck", .18), ("Neck", "Head", .03), ("Head", "HeadTop", .10)) + tuple((sd + a, sd + b, k) for sd in ("Left", "Right") for a, b, k in (("UpLeg", "Leg", .10), ("Leg", "Foot", .042), ("Foot", "ToeBase", .014), ("Arm", "ForeArm", .032), ("ForeArm", "Hand", .020), ("Hand", "HandMiddle1", .010)))
def com(m):
    """his centre of mass, from the middles of the body's parts"""
    H = m.heads(); g = 0; w = 0
    for a, b, k in MASS: q = m.point("Head", (TH[IX["Head"]] + M.TT[IX["Head"]]) / 2) if b == "HeadTop" else (H[:, IX[a]] + H[:, IX[b]]) / 2; g = g + q * k; w += k
    return g / w
def carried(plan, n, loop, speed, on=.14, off=.26):
    """the point on the floor that carries him: the footholds, weighted by how much each has taken over since it landed and still holds before it leaves"""
    T = n / FPS; t = np.arange(n) / FPS; p = np.zeros((n, 2)); w = np.zeros(n)
    for sd, pl in plan.items():
        for q in pl:
            for o in ((0, T, -T) if loop else (0,)):
                a = t + o; k = np.where((a >= q["on"]) & (a <= q["off"]), np.minimum(ss((a - q["on"]) / on), ss((q["off"] - a) / off)), 0) + 1e-9; p += np.stack([np.full(n, q["x"]), q["y"] - .10 + speed * (a - q["on"])], 1) * k[:, None]; w += k
    return p / w[:, None]
def balance(m, plan, speed, k=(1, 1), h=1.35, rounds=3):
    """move the hips so that the whole body falls and is caught like a real mass over these footholds (x'' = g/h (x - foot), solved for the loop): the trunk's reeling pushes the hips the other way, and he is always a little past his foot when the next one lands"""
    n = m.F; g = carried(plan, n, True, speed); f = np.fft.fftfreq(n, 1 / FPS) * tau; w2 = 9.81 / h; goal = np.fft.ifft(np.fft.fft(g, axis=0) * (w2 / (w2 + f ** 2))[:, None], axis=0).real
    for _ in range(rounds): m.hips[:, :2] += (goal - com(m)[:, :2]) * k
    return m, goal
def swept(own, cap, T, t):
    """clock that puts the landings and lift-offs of a captured walk (share of its cycle) on ours (seconds)"""
    k = sorted(own); return PchipInterpolator([a - T for a in k] + k + [a + T for a in k], [c - 2 for c in cap] + list(cap) + [c + 2 for c in cap])(t)

# footholds of the stagger: seconds, metres, degrees. He nearly goes over twice in the loop: thrown back on the left foot at 0.8 s with the right one hanging in the air, caught late and wide at 1.40; thrown again at 2.9 s, caught by the left foot at 0.40
ST = 3.0
PLAN = dict(Left=[dict(on=.40, off=1.50, x=.29, y=-.50, yaw=22, land=10, push=42, ti=.10, to=.40, lift=.09), dict(on=2.05, off=2.85, x=.17, y=-.42, yaw=4, land=9, push=40, ti=.12, to=.32, lift=.08)],
            Right=[dict(on=1.40, off=2.15, x=-.38, y=-.44, yaw=-32, land=4, push=36, ti=.08, to=.30, lift=.16), dict(on=2.65, off=3.50, x=-.21, y=-.44, yaw=-12, land=12, push=42, ti=.13, to=.34, lift=.10)])
def cover(m, push, at=(-.05, -.475, .14), late=1.2):
    """left forearm across the front of the cage at eye height, hand hooked round the right side of it. push = metres (F,2) the elbow and wrist give way to the front"""
    H = m.heads(); hi, Dh = H[:, IX["Head"]], m.D[:, IX["Head"]]; d = lambda v: np.einsum("fij,j->fi", Dh, np.asarray(v, float)); n = m.F
    m.turn("LeftShoulder", R(Z, -np.degrees(push[:, 0] / .42)) @ R(X, -np.degrees(push[:, 0] / .9))); w = np.asarray(at) - np.stack([np.zeros(n), push[:, 1], np.zeros(n)], 1)
    m.arm("Left", lag(np.einsum("fij,fj->fi", Dh, w) + hi, late, m.loop), hand("Left", d((-1., .10, .10)), d((0, 1., -.15))), d((.75, -.25, .30)) + d((0, -1, 0)) * push[:, :1] * 4); m.roll_arm("Left"); return m
def clear(m, side, pose, margin=.004, rounds=5):
    """pose(copy of m, push) again and again, pushing further where flesh is still inside the iron, with the push spread in time so it never pops"""
    from scipy.ndimage import maximum_filter1d; md = "wrap" if m.loop else "nearest"; push = np.zeros((m.F, 2))
    for i in range(rounds):
        q = pose(m.copy(), push); d, s, _p = in_head(q, side, step=2)
        if i == rounds - 1: break
        e = np.stack([d[:, s <= .5].max(1), d[:, s > .5].max(1)], 1) + margin; push = np.maximum(push + e, 0); push = np.maximum(gsmooth(maximum_filter1d(push, 5, axis=0, mode=md), 2.2, m.loop), 0)
    return q
def unclip(m, side, k, margin=.004, rounds=5):
    """an arm that was keyed joint by joint: move it out of the iron, along the head's own forward direction, k = share per frame"""
    from scipy.ndimage import maximum_filter1d; md = "wrap" if m.loop else "nearest"; push = np.zeros(m.F); fw = m.D[:, IX["Head"]] @ np.array((0, -1., .25))
    for i in range(rounds):
        q = m.copy(); g = 1 if side == "Left" else -1; q.turn(side + "Shoulder", R(Z, -g * np.degrees(push / .7))); H = q.heads(); a, b, w = (H[:, IX[side + j]] for j in ARM); el = b - (a + w) / 2
        q.arm(side, w + fw * push[:, None] * .6, None, el + fw * push[:, None] * 1.2); d, _s, _p = in_head(q, side, step=2)
        if i == rounds - 1: return q
        push = np.maximum(push + (d.max(1) + margin), 0); push = np.maximum(gsmooth(maximum_filter1d(push, 3, mode=md), 1.2, m.loop), 0) * k
def apart(m, k, rounds=6):
    """right arm laid over the left one instead of through it: pushed out along the head's forward direction where the two come closer than their thickness"""
    from scipy.ndimage import maximum_filter1d; push = np.zeros(m.F); fw = m.D[:, IX["Head"]] @ np.array((0, -1., .15)); u = np.linspace(0, 1, 9)
    def line(q, sd):
        a, b, c = q.head(sd + "ForeArm"), q.head(sd + "Hand"), q.point(sd + "HandMiddle2", TH[IX[sd + "HandMiddle2"]]); p = np.concatenate([a[:, None] + (b - a)[:, None] * u[None, :, None], b[:, None] + (c - b)[:, None] * u[None, 1:, None]], 1); return p, np.concatenate([.095 - .020 * u, .075 - .010 * u[1:]])
    for i in range(rounds):
        q = m.copy(); H = q.heads(); a, b, w = (H[:, IX["Right" + j]] for j in ARM); el = b - (a + w) / 2; q.arm("Right", w + fw * push[:, None], None, el + fw * push[:, None] * 1.5); P, rp = line(q, "Right"); L, rl = line(q, "Left")
        if i == rounds - 1: return q
        e = (rp[None, :, None] + rl[None, None] - np.linalg.norm(P[:, :, None] - L[:, None], axis=3)).max((1, 2)); push = np.maximum(push + e, 0) * k; push = np.maximum(gsmooth(maximum_filter1d(push, 3, mode="nearest"), 1.0, False), 0) * k
def reach(m, side, wrist, fingers, palm, elbow):
    """a base pose of an arm: wrist relative to its shoulder joint"""
    m.arm(side, m.head(side + "Arm") + np.asarray(wrist, float), hand(side, fingers, palm), np.asarray(elbow, float)[None]); m.roll_arm(side); return m
def stagger():
    """blind and still walking, 1.0 m/s. Trunk, head, shoulders and arms are Hit Stumble (thrown back, folded over to his right, up again) and, two seconds later, Stagger at 60 percent (thrown back, over to his left), both slowed to his size;
    the pelvis walks with C_walk; the hips go where the mass has to be over those four uneven footholds. The left arm presses across the cage, the fall tears it off and flings it out, and it comes back; the right one gropes and is thrown about"""
    T = ST; n = 90; t = np.arange(n) / FPS; m = square(n); m.loop = True
    st = play(STUMBLE, (24 + (t - .80) * 66 / T) % 66, False); rl = play(REEL, np.clip(18 + ((t - .42 + .9) % T - .9) * 22, 0, 41), False); wk = play(WALK, (swept([.40, .50, 1.40, 1.50, 2.05, 2.15, 2.65, 2.85], [.195, .268, .707, .756, 1.195, 1.268, 1.707, 1.756], T, t) % 1) * 42, True)
    m.turn("Spine1", R(X, np.full(n, 3.0))); m.turn("Neck", R(X, np.full(n, -3.0)))
    guard = m.copy(); reach(guard, "Left", (.18, -.48, .0), (-.60, -.50, .60), (-.3, .3, -.9), (1, -.1, -.7)); reach(guard, "Right", (-.02, -.68, -.12), (.10, -1, .55), (.10, -.8, -1), (-.6, .1, -1))
    for sd, _ in SIDES:
        for b in ("Shoulder",) + ARM: m.set_local(sd + b, guard.local(sd + b))
        M.fingers(m, sd, curl_mix(M.OPEN, M.CLAW, .5), spread=1.2)
    wear(m, wk, share(hips=.9, trunk=.5, shoulders=.4), at=None, travel=(0, 0, .3))
    lz = play(LURCH, (4 + t / T * 121) % 121, True); wear(m, lz, share(trunk=.22, shoulders=.3), at=None)          # one slow twist of the lurching walk over both strides, so that the second stride is not the first one again
    r = .5; wear(m, rl, share(hips=(r * .6), trunk=r, neck=r, head=r, shoulders=r * .6, arms=r * .6, hands=r * .6), at=None)
    wear(m, st, share(hips=.8, trunk=1, neck=.8, head=.75, shoulders=1, arms=.75, hands=.8, fingers=.5), at=None, late=dict(LeftHand=1, RightHand=1), travel=(0, 0, .8))
    m.hips[:, 2] += -.045 - (m.hips[:, 2].mean() - square(2).hips[0, 2]); m, goal = balance(m, PLAN, 1.0)
    feel = cyc({.10: .5, .50: 0, 1.45: 0, 1.95: 1, 2.35: .55, 2.75: 1.05}, t, T); crook(m, "Right", fwd=16 * feel, bend=-20 * feel)          # between the two falls the right hand goes out to feel the air
    dn = cyc({.50: 0, .85: 1, 1.30: 1, 1.75: 0}, t, T); crook(m, "Left", out=-30 * dn, bend=-14 * dn); m.turn("RightArm", R(Z, cyc({.30: 0, 1.75: 0, 2.08: 13, 2.50: -12, 2.85: 8}, t, T))); sk = cyc({1.86: 0, 2.02: -9, 2.19: 14, 2.37: -12, 2.55: 8, 2.74: -4, 2.92: 0}, t, T); m.turn("Neck", R(Z, sk * .4)); m.turn("Head", R(Z, later(sk[:, None], 1, True)[:, 0] * .8) @ R(Y, later(sk[:, None], 2, True)[:, 0] * .35))          # it sweeps from side to side; he shakes the light out of his head
    # the right forearm hangs in its elbow: every time the body drops on to a foot it falls open three frames later and is drawn up again as he rises (the hips' own captured bob, delayed); once, at 2.75 s, it reaches out for a wall, pats the air and is pulled back
    z = m.hips[:, 2]; z = z - gsmooth(z, 14, True); drop = lag(-z / np.abs(z).max(), 2.5, True); on = cyc({.10: 1, .42: 0, 1.45: 0, 1.75: 1}, t, T); pat = cyc({.20: 0, 2.30: 0, 2.62: .75, 2.74: 1, 2.84: .72, 2.94: .95}, t, T)
    m.turn("RightShoulder", R(X, -5 * pat)); crook(m, "Right", fwd=9 * pat, out=5 * pat); flex(m, "Right", -on * 25 * drop - 12 * later(pat[:, None], 1, True)[:, 0]); m.turn("RightHand", R(X, on * 18 * later(drop[:, None], 2, True)[:, 0] - 24 * later(pat[:, None], 2, True)[:, 0])); knead(m, "Right", on * 20 * later(-drop[:, None], 3, True)[:, 0] - 14 * later(pat[:, None], 2, True)[:, 0])
    c = clear(m, "Left", lambda q, push: cover(q, push)); w = cyc({0: 1, .46: 1, .80: 0, 1.70: 0, 2.12: 1}, t, T)          # pressed on the bars, torn off by the fall, back again
    for b in ("Shoulder",) + ARM: m.set_local("Left" + b, mix(m.local("Left" + b), c.local("Left" + b), w))
    m.smooth(.7); steps(m, PLAN, 1.0); m = arms_free(m, pin=False, sigma=4, step=1, wide=.835); ft = m.feet; m = unclip(m, "Right", np.ones(n), .018); m = unclip(m, "Left", 1 - w * (w > .999), .008); m = apart(m, ss((t - .55) / .2) * (1 - ss((t - 1.45) / .25))); m.feet = ft; m.worn = {b: st for b in M.NAMES}; m.notes["foot_down_phase"] = {sd: [round(q["on"] / T % 1, 3) for q in PLAN[sd]] for sd in PLAN}; m.notes["foot_up_phase"] = {sd: [round(q["off"] / T % 1, 3) for q in PLAN[sd]] for sd in PLAN}; m.name = "stagger"; return m

def settle_in(m, src, bones, to, at=0):
    """from the pose m has on its first frame into the captured one itself (against the parent bone) while to runs 0..1: for limbs whose captured pose is far from how his hang"""
    for b in bones: L = src.local(b); C = L[at].T @ m.local(b)[0]; m.set_local(b, L @ mix(np.broadcast_to(C, L.shape), np.broadcast_to(np.eye(3), L.shape), to))
    return m
def flash_hit():
    """the flash goes off in his face. Hit Flinch throws the chest back and drives the hips, Hit Stumble (80 percent) twists it to his right: that is where the blow goes. The head snaps back and aside with it, but never folds away: the cage stays in sight.
    The left arm is the first to come: straight to the cage, a shield. The right one starts three to four frames later, elbow first, hand last, thrown out and back for balance like the arm in Stagger; it falls past the hip and gropes forward.
    The body is already falling when the left foot gets behind it at 0.40 s; he sinks into it, the forearm closes over the cage, he pitches forward again onto the right foot and is walking blind: last frame = stagger's first (the saved clip: build stagger before this one)"""
    T = 1.0; n = 31; t = np.arange(n) / FPS; g = M.load("stagger"); D, h = g.sample(np.arange(n) - (n - 1)); end = M.Motion(D, h, False); c = lambda k: curve(k, t); m = stance(n); m.loop = False; st0 = stance(2)
    body = play(FLINCH, warp({0: 6, .08: 9.6, .20: 14.8, .33: 20, .48: 26, .72: 36, 1.0: 48}, t)); face = play(FLINCH, warp({0: 16.0, .05: 17.2, .12: 21, .20: 24, .40: 29, .60: 36, 1.0: 48}, t)); fold = play(STUMBLE, warp({0: 8, .06: 10.5, .15: 14.5, .27: 18.5, .45: 25, .64: 33, .82: 38, 1.0: 42}, t)); reel = play(REEL, warp({0: 0, .12: 1.5, .36: 8, .50: 12.5, .66: 18, .80: 21, 1.0: 25}, t))
    wear(m, body, share(hips=.9, trunk=.66, shoulders=.8, fingers=1), travel=(.5, 0, .8)); wear(m, fold, share(trunk=.8, hips=.3)); fade = c({0: 1, .20: 1, .40: .55, .60: .6, 1: .6}); wear(m, face, share(neck=fade, head=.6 * fade))
    swing(m, c({0: 9, .05: 8, .20: -20, .30: -32, .44: -30, .62: -8, .80: 9, 1: 14}), c({0: -1, .20: -3, .35: 2, .50: 3, .65: 4, .80: 5, 1: 6}))          # the blow turns him to his right, about 40 degrees in a quarter of a second
    aside = c({0: 0, .10: 1, .18: .9, .30: .1, .45: 0, 1: 0}); m.turn("Neck", R(Z, -8 * aside)); m.turn("Head", R(Z, -10 * aside) @ R(Y, -7 * lag(c({0: 0, .15: 1, .40: .8, .62: 0, 1: 0}), 1, False)))          # the head is round before the chest
    m.hips += np.stack([c({0: 0, .15: -.05, .33: -.085, .55: -.01, .8: -.03, 1: 0}), c({0: 0, .07: .008, .20: .10, .33: .24, .45: .315, .58: .29, .80: .13, 1.0: 0}), c({0: 0, .08: -.03, .15: -.055, .36: -.045, .52: -.085, .75: -.03, 1.0: 0})], 1)
    tip = c({0: 0, .42: 0, .66: 1, .84: .5, 1.0: 0}); m.turn("Spine", R(X, 9 * tip)); m.turn("Spine1", R(X, 9 * lag(tip, 1, False)))          # and over he goes, on to the bent leg
    # both arms are thrown on paths of their own, in the axes of the turning chest, from how they hang to where the walk has them; what the captures' arms do in the same moment lies on top (a quarter)
    fly(m, "Left", {.02: None, .165: dict(w=(.47, -.42, -.64), e=(.9, .4, -.7), f=(-.25, -.95, -.05), p=(-.6, .1, -.6)), .27: dict(w=(.27, -.50, -.24), e=(.8, -.1, -.8), f=(-.65, -.30, .55), p=(-.35, .9, .2)), .43: dict(w=(.22, -.52, -.18), e=(.9, -.15, -.6), f=(-.75, -.25, .5), p=(-.25, .95, .2))}, end, "Head")
    fly(m, "Right", {.12: None, .26: dict(w=(-.33, .16, -.55), e=(-.55, .9, .35), f=(-.05, -.2, -.95), p=(.75, .3, -.45)), .40: dict(w=(-.51, .62, -.14), e=(-.60, -.2, .7), f=(-.5, .85, .15), p=(.45, .1, -.85)), .50: dict(w=(-.40, .60, -.30), e=(-.45, .2, .85), f=(-.3, .9, -.25), p=(.7, 0, -.7)), .64: dict(w=(-.08, .18, -.86), e=(-.3, .95, .25), f=(-.1, .1, -1), p=(.95, -.2, 0)), .76: dict(w=(.02, -.38, -.74), e=(-.6, .75, -.3), f=(.0, -.6, -.75), p=(.8, -.45, -.1))}, end, "RightArm")
    wear(m, play(FLINCH, warp({0: 6, .08: 9.6, .20: 14.8, .33: 20, .48: 26, .72: 36, 1.0: 48}, t)), share(LeftArm=.12, LeftForeArm=.12, LeftHand=.3)); wear(m, reel, share(RightArm=.12, RightForeArm=.12, RightHand=.3))
    for sd, k in (("Left", 0), ("Right", 3)): knead(m, sd, c({0: 0, .10: -24, .30: -30, .50: 0, 1: 0}), 1)
    arm = {sd: [m.local(sd + b) for b in ("Shoulder",) + ARM] for sd, _ in SIDES}; m = M.blend(m, end, ss((t - .58) / .42)); m.loop = False
    for sd, a0, a1 in (("Left", .46, .84), ("Right", .70, .98)):          # out of the air on to the cage (left) and down to grope (right), joint by joint, shoulder first
        for i, b in enumerate(("Shoulder",) + ARM): m.set_local(sd + b, mix(arm[sd][i], end.local(sd + b), ss((t - a0 - .005 * i) / (a1 - a0))))
    at0 = {sd + b: m.local(sd + b) for sd, _ in SIDES for b in ARM}; m = unclip(m, "Left", (1 - ss((t - .90) / .10)) * ss(t / .2), .006); m = unclip(m, "Right", (1 - ss((t - .90) / .10)) * ss(t / .2), .006)
    for b, L in at0.items(): m.set_local(b, mix(L, m.local(b), ss(t / .10)))
    m.name = "flash_hit"; PL = dict(Left=[dict(on=-1, off=.13, x=.29, y=.06, yaw=16, land=0, push=11, ti=.1, to=.10), dict(on=.40, off=.85, x=.17, y=.38, yaw=4, land=-14, push=36, ti=.17, to=.33, lift=.07), dict(on=1.40, off=3, x=.29, y=-.50, yaw=22, land=10, push=0, ti=.1, to=.1, lift=.09)],
        Right=[dict(on=-1, off=.60, x=-.31, y=.17, yaw=-22, land=0, push=32, ti=.1, to=.32), dict(on=.86, off=3, x=-.21, y=-.09, yaw=-12, land=10, push=0, ti=.11, to=.1, lift=.07)])
    w0, w1 = (1 - ss(t / .25))[:, None], ss((t - .70) / .30)[:, None]; stand(M.hold(m)); kn = {sd: (unit(_KN[sd]) * w0 + bend(m, sd) * (1 - w0)) * (1 - w1) + bend(end, sd, 0) * w1 for sd, _ in SIDES}; steps(m, PL, 0.0, knee=kn)
    f = m.feet["Left"]; w = ss((t - .86) / .14); i, j = IX["LeftFoot"], IX["LeftToeBase"]; f["ankle"] = f["ankle"] + (end.heads()[:, i] - f["ankle"]) * w[:, None]; f["foot"] = mix(f["foot"], end.D[:, i], w); f["toe"] = mix(f["toe"], end.D[:, j], w); note = m.notes; M.apply_feet(m, m.feet, kn); m.notes = note          # the left foot is in the air again when the walk takes over: it ends on the walk's own track
    m.worn = {b: (face if b in ("Neck", "Head") else fold if b == "Spine1" else body) for b in M.NAMES}; m.notes["ends_on"] = "stagger frame 0"; m.notes["foot_down_s"] = dict(Left=[.40], Right=[.86]); m.notes["foot_up_s"] = dict(Left=[.13, .85], Right=[.60]); return m

ALL = dict(idle=idle, search=search, stagger=stagger, flash_hit=flash_hit)

if __name__ == "__main__":
    M.AS_MADE = True
    import strip; a = [q for q in sys.argv[1:] if not q.startswith("--")]; fast = "--fast" in sys.argv
    for n in (a or ALL):
        m = ALL[n](); m.save(); print(json.dumps(checks(m), default=str)); print(faith(m))
        if not fast: print(strip.sheet(m, "s,f", 12, size=300)[0], strip.video(m, loops=3 if m.loop else 4))
