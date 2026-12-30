"""The Jailor and his prisoner: carry_idle, carry_run, grab, put_down.
python clips_carry.py [names...] writes cache/clips/<name>.npz, renders/anim_<name>.png + .mp4 and prints the checks.

Every clip is a capture worn by his body: what each joint does against its own average (or against the first frame) is laid on the Jailor's pose, see curves() and wear(). His hunch, the load on the arm and everything that keeps
hands out of the body are slow offsets underneath, never new curves in place of the captured ones. Only the right arm is led by the fist: the game hangs the prisoner on it.
carry_idle comes first: its frame 0 is the end of grab and the start of put_down. grab starts from and put_down ends on motion.stance(): when that changes, run this file again. python life.py counts one stride too many for carry_run (it has two): use alive(m, FASTRUN, 2)."""
import sys, json
import numpy as np
import motion as M
from motion import R, X, Y, Z, IX, TH, ss, unit, mix, curve, fingers, gaze, take, FPS
tau = 2 * np.pi
FASTRUN = "X_SecurityGuard_SecurityGaurd_Fast_Run"
SIDES = (("Left", 1), ("Right", -1))
ident = lambda n: np.tile(np.eye(3), (n, 1, 1))

# ---------------------------------------------------------------- arms with a true elbow hinge
def reach(m, side, wrist, hand, elbow, res=None):
    """two-bone arm like Motion.arm, but the upper arm and forearm are also twisted so that the elbow bends about its own hinge (T-pose: arm along x, elbow tip backwards).
    elbow = world direction of the elbow tip. res = leftover twists that make the stance come out exactly"""
    n = m.F; g = 1 if side == "Left" else -1; a, b, c = (IX[side + q] for q in ("Arm", "ForeArm", "Hand")); la, lb = M.UARM[side], M.FARM[side]; hand = np.broadcast_to(hand, (n, 3, 3)); A = m.heads()[:, a]
    v = np.broadcast_to(wrist, (n, 3)) - A; d = np.linalg.norm(v, axis=1); far = la + lb; k = .97 * far; d2 = np.where(d > k, k + (far - k) * (1 - np.exp(-(d - k) / (far - k))), d); d2 = np.maximum(d2, abs(la - lb) + .05); u = v / d[:, None]
    e = np.broadcast_to(np.asarray(elbow, float), (n, 3)); p = unit(e - (e * u).sum(1, keepdims=True) * u); x = (la ** 2 - lb ** 2 + d2 ** 2) / (2 * d2); y = np.sqrt(np.maximum(la ** 2 - x ** 2, 0)); mid = A + u * x[:, None] + p * y[:, None]; end = A + u * d2[:, None]
    nrm = unit(np.cross(u, p)) * g; new = {}
    for i, fr, to in ((a, A, mid), (b, mid, end)):
        ax = unit(to - fr) * g; new[i] = np.stack([ax, np.cross(nrm, ax), nrm], 2)                # columns: where T-pose x, y, z go
    if res: new[a] = new[a] @ res[0]; new[b] = new[b] @ res[1]
    for i in (a, b, c):
        t = (new[i] if i != c else hand) @ m.D[:, i].transpose(0, 2, 1); m.D[:, M.DESC[i]] = np.einsum("fij,fbjk->fbik", t, m.D[:, M.DESC[i]])
    return np.linalg.norm(end - np.broadcast_to(wrist, (n, 3)), axis=1)

def even(n=2):
    """the even stance these clips were built on (stance() is uneven since 29 Dec, 01:01). carry_idle and carry_run keep it as the pose their offsets count from, so that they do not change with it"""
    m = M.rest(n); m.loop = False; full = lambda q: np.full(n, float(q))
    for b, q in (("Hips", 4), ("Spine", 6), ("Spine1", 15), ("Spine2", 15)): m.turn(b, R(X, full(q)))
    gaze(m, 17, 0, 0, k=1, neck=.35)
    for sd, g in SIDES:
        m.turn(sd + "Shoulder", R(X, full(-14))); m.turn(sd + "Shoulder", R(Y, full(8 * g))); m.turn(sd + "Arm", R(Y, full(78 * g)) @ np.linalg.inv(m.D[:, IX[sd + "Arm"]])); m.turn(sd + "Arm", R(X, full(10)))
        m.turn(sd + "ForeArm", R(X, full(-22))); m.turn(sd + "ForeArm", R(Z, full(-12 * g))); fingers(m, sd, M.RELAX)
    m.hips[:, 2] = 1.475; m.hips[:, 1] += .02; M.stand_feet(m, dict(Left=(.29, .06), Right=(-.31, .17)), dict(Left=16.0, Right=-22.0)); return m
S0 = even(2); S1 = M.stance(2); _H = S0.heads()[0]                                            # S0 = what the offsets count from, S1 = the stance every standing clip starts from or ends in
def _pole(a, b, c): u = unit(c - a); k = b - a; return unit(k - (k @ u) * u)
WRIST0 = {s: _H[IX[s + "Hand"]] for s, _ in SIDES}; HAND0 = {s: S0.D[0, IX[s + "Hand"]] for s, _ in SIDES}; ELBOW0 = {s: _pole(_H[IX[s + "Arm"]], _H[IX[s + "ForeArm"]], _H[IX[s + "Hand"]]) for s, _ in SIDES}
KNEE0, KNEE1 = ({s: _pole(h[IX[s + "UpLeg"]], h[IX[s + "Leg"]], h[IX[s + "Foot"]]) for s, _ in SIDES} for h in (_H, S1.heads()[0]))
RES = {}
for _s, _ in SIDES:
    _m = S0.copy(); reach(_m, _s, WRIST0[_s], HAND0[_s], ELBOW0[_s]); RES[_s] = tuple(_m.D[0, IX[_s + q]].T @ S0.D[0, IX[_s + q]] for q in ("Arm", "ForeArm"))
def left_hand(roll, pitch=0.0, yaw=0.0):
    """left hand pointing ahead: roll 0 = palm down, 90 = thumb up; pitch + = fingers down; yaw + = towards his left"""
    r, p, y = np.broadcast_arrays(np.asarray(roll, float), pitch, yaw); return R(Z, y) @ R(X, p) @ R(Y, r) @ R(Z, np.full(r.shape, -90.0))
def right_hand(roll, pitch=0.0, yaw=0.0):
    """right hand pointing ahead: roll 0 = palm down, 90 = thumb up; pitch + = fingers down; yaw + = towards his left"""
    r, p, y = np.broadcast_arrays(np.asarray(roll, float), pitch, yaw); return R(Z, y) @ R(X, p) @ R(Y, -r) @ R(Z, np.full(r.shape, 90.0))

# ---------------------------------------------------------------- body: offsets from the stance
def trunk(n, hips=0.0, pelvis=0.0, spine=0.0, spine1=0.0, spine2=0.0, look=(17.0, 0.0, 0.0), rsh=0.0, lsh=0.0, neck=.35, feet=None, knee=0.0):
    """stance plus offsets. hips = metres (his left, back, up). pelvis/spine*/rsh/lsh = degrees (forward bend, lean to his left, turn to his left), each (n,3) or (3,).
    look = face (pitch down, yaw left, roll left) in the world. rsh/lsh: (forward-down roll, drop, forward swing) of the shoulder girdle"""
    v = lambda q: np.broadcast_to(np.asarray(q, float), (n, 3)); m = M.Motion(np.repeat(S0.D[:1], n, 0), np.repeat(S0.hips[:1], n, 0) + v(hips))
    for b, q in (("Hips", pelvis), ("Spine", spine), ("Spine1", spine1), ("Spine2", spine2)): q = v(q); m.turn(b, R(Z, q[:, 2]) @ R(Y, q[:, 1]) @ R(X, q[:, 0]))
    q = v(look); gaze(m, q[:, 0], q[:, 1], q[:, 2], k=1, neck=neck); C = m.D[:, IX["Spine2"]] @ S0.D[0, IX["Spine2"]].T
    for sd, g, q in (("Left", 1, v(lsh)), ("Right", -1, v(rsh))): m.turn(sd + "Shoulder", C @ R(Z, -g * q[:, 2]) @ R(Y, g * q[:, 1]) @ R(X, q[:, 0]) @ C.transpose(0, 2, 1))
    legs(m, feet, knee); return m
def legs(m, feet=None, knee=0.0, new=0.0):
    """feet nailed to the stance's places (feet = {side: (n,3) offsets of the ankle, (n,) pitch}); knees keep pointing where they did, turned out by `knee` degrees. new (n,) = how much of stance()'s own knees instead"""
    f = {}; kn = {}
    for sd, g in SIDES:
        Rz = np.repeat(R(Z, M.STAND_YAW[sd])[None], m.F, 0); an = np.repeat([[*M.STAND_XY[sd], TH[IX[sd + "Foot"]][2]]], m.F, 0); toe = Rz
        if feet and sd in feet:
            off, pit, *up = feet[sd]; an = an + off; Rz = Rz @ R(X, pit); toe = Rz if up else toe      # up: the toes come along when he stands on his heels
        f[sd] = dict(ankle=an, foot=Rz, toe=toe, down=np.ones(m.F, bool)); q = np.broadcast_to(np.asarray(new, float), (m.F,))[:, None]; kn[sd] = np.einsum("fij,fj->fi", R(Z, np.broadcast_to(knee, (m.F,)) * g), KNEE0[sd] * (1 - q) + KNEE1[sd] * q)
    M.apply_feet(m, f, kn); m.feet = f; return m
def swing(m, side, ahead=0.0, out=0.0, elbow=0.0, twist=0.0):
    """left or right arm by angles on top of how it hangs in the stance, in the chest's own axes: ahead, out to the side, more bend in the elbow (degrees over frames)"""
    n = m.F; g = 1 if side == "Left" else -1; b = lambda q: np.broadcast_to(np.asarray(q, float), (n,)); C = m.D[:, IX["Spine2"]] @ S0.D[0, IX["Spine2"]].T; Ct = C.transpose(0, 2, 1)
    m.turn(side + "Arm", C @ R(Y, -g * b(out)) @ R(X, -b(ahead)) @ R(Z, g * b(twist)) @ Ct); hinge = np.einsum("fij,j->fi", m.D[:, IX[side + "ForeArm"]], Z) * -g
    m.turn(side + "ForeArm", M.Ro.from_rotvec(hinge * np.radians(b(elbow))[:, None]).as_matrix()); return m
def lead(m, side, w, wrist, hand, elbow):
    """take a hanging arm over to a wrist target in the world by w (0 = untouched, exactly) and give it back"""
    n = m.F; w = np.broadcast_to(np.asarray(w, float), (n,)); H = m.heads(); a, b, c = (IX[side + q] for q in ("Arm", "ForeArm", "Hand")); u = unit(H[:, c] - H[:, a]); k = H[:, b] - H[:, a]; k = unit(k - (k * u).sum(1, keepdims=True) * u); o = m.D.copy()
    reach(m, side, H[:, c] + (np.asarray(wrist) - H[:, c]) * w[:, None], mix(m.D[:, c].copy(), np.broadcast_to(hand, (n, 3, 3)), w), k + (np.asarray(elbow, float) - k) * w[:, None], RES[side]); v = ss(w / .2)
    for i in M.DESC[a]: m.D[:, i] = mix(o[:, i], m.D[:, i], v)
    return m
def hold(m, at, hand, elbow):
    """closed right fist's middle at `at`"""
    h = np.broadcast_to(hand, (m.F, 3, 3)); m.notes["arm_short_mm"] = round(float(reach(m, "Right", np.broadcast_to(at, (m.F, 3)) - h @ (M.GRIP - TH[IX["RightHand"]]), h, elbow, RES["Right"]).max()) * 1e3, 2); return m
def hand_shape(m, side, curl, spread=.6, close=0.0):
    """M.fingers, but with close = 1 every finger bends about its own knuckle line, so a fist shuts instead of the little finger hooking outwards. close = 0 is exactly M.fingers"""
    g = 1 if side == "Left" else -1; n = m.F; w = np.broadcast_to(np.asarray(close, float), (n,)); fingers(m, side, curl, spread)
    for f in M.FING[1:]:
        v = TH[IX["%sHand%s3" % (side, f)]] - TH[IX["%sHand%s1" % (side, f)]]; a = np.degrees(np.arctan2(v[1] * g, v[0] * g)); ax = np.einsum("fij,j->fi", R(Z, a * w), Y) * g
        for j in range(3):
            c = np.radians(np.broadcast_to(curl[f][j], (n,))); L = M.Ro.from_rotvec((ax if j else np.tile(Y * g, (n, 1))) * c[:, None]).as_matrix()
            if j == 0: L = R(Z, M.SPREAD[f] * spread * g * (1 - w)) @ L @ R(Z, -a * w)
            m.set_local("%sHand%s%d" % (side, f, j + 1), L)
    return m
def per(t, T, keys): return curve(keys, t, loop=T)
GRAB_FIST = dict(Index=(78, 98, 56), Middle=(82, 100, 58), Ring=(84, 100, 58), Pinky=(84, 98, 58), Thumb=(24, 40, 46))

# ---------------------------------------------------------------- keyed curves
def vec(*c): return np.stack(np.broadcast_arrays(*[np.asarray(q, float) for q in c]), -1)
def rots(keys, t):
    """smooth curve through {time: turn}"""
    k = sorted(keys); q = np.array([M.Ro.from_matrix(np.asarray(keys[a])).as_quat() for a in k])
    for i in range(1, len(q)): q[i] *= -1 if q[i] @ q[i - 1] < 0 else 1
    return M.Ro.from_quat(unit(curve(dict(zip(k, q)), t))).as_matrix()
flat = lambda c: np.array([v for f in M.FING for v in c[f]], float)                       # finger curls as 15 numbers, so that they can be keyed
def unflat(a): return {f: tuple(np.asarray(a)[..., 3 * i + j] for j in range(3)) for i, f in enumerate(M.FING)}
def eased(keys, f, turns=False):
    """curve that also starts and stops with no speed: the first and the last value are held a little beyond the ends"""
    a, b = min(keys), max(keys); keys = {a - 4: keys[a], **keys, b + 4: keys[b]}; return rots(keys, f) if turns else curve(keys, f)

# ---------------------------------------------------------------- the capture is the motion
UPPER = ("Spine", "Spine1", "Spine2", "Neck", "Head") + tuple(s + b for s, _ in SIDES for b in ("Shoulder", "Arm", "ForeArm", "Hand"))
def sample(m, u):
    """poses at fractional frames, through a cubic curve: slowing a capture down with straight lines between its frames would make it tick"""
    from scipy.interpolate import CubicSpline
    q = M.Ro.from_matrix(m.D.reshape(-1, 3, 3)).as_quat().reshape(m.F, M.N, 4); h = m.hips; k = np.arange(m.F)
    if m.loop: q, h, k = np.concatenate([q] * 3), np.concatenate([h] * 3), np.arange(-m.F, 2 * m.F); u = np.asarray(u, float) % m.F
    for f in range(1, len(q)): q[f] *= np.where((q[f] * q[f - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    u = np.clip(u, k[0], k[-1]); Q = unit(CubicSpline(k, q)(u)); D = M.Ro.from_quat(Q.reshape(-1, 4)).as_matrix().reshape(len(u), M.N, 3, 3); return M.Motion(D, CubicSpline(k, h)(u), m.loop, 0, m.name)
def curves(m, bones=("Hips",) + UPPER):
    """what a capture does with every joint: its turn against the parent, seen from its own average pose"""
    o = {}
    for b in bones: L = m.D[:, 0] if b == "Hips" else m.local(b); o[b] = L @ M.Ro.from_matrix(L).mean().as_matrix().T
    return o
def part(D, w): return M.Ro.from_rotvec(M.Ro.from_matrix(D).as_rotvec() * np.broadcast_to(w, (len(D),))[:, None]).as_matrix()
def together(*cw):
    """several captures of the same steps in one: (curves, weight per frame) pairs, the first one is the base"""
    o = {b: v.copy() for b, v in cw[0][0].items()}
    for c, w in cw[1:]:
        for b in o: o[b] = mix(o[b], c[b], w)
    return o
def late(D, frames, loop=True):
    """the same curve so many frames later"""
    n = len(D); q = M.Motion(np.repeat(D[:, None], M.N, 1), np.zeros((n, 3)), loop); return q.sample(np.arange(n) - np.asarray(frames, float))[0][:, 0]
def wear(m, base, D, bones=UPPER, hips=True):
    """his body, the captured movement: every joint stands where `base` (one pose or a slow motion) has it and moves as the capture does. The legs keep their captured directions"""
    B = lambda b: np.broadcast_to(base.D[:, 0] if b == "Hips" else base.local(b), (m.F, 3, 3))
    if hips: m.turn("Hips", D["Hips"] @ B("Hips") @ m.D[:, 0].transpose(0, 2, 1), keep=("LeftUpLeg", "RightUpLeg"))
    for b in bones: m.set_local(b, D[b] @ B(b))
    return m
def chest(m): return m.D[:, IX["Spine2"]] @ S0.D[0, IX["Spine2"]].T
def push(m, bone, R_):
    """constant or slow offset of an arm in the chest's own axes: its captured swing goes on underneath"""
    C = chest(m); return m.turn(bone, C @ np.broadcast_to(R_, (m.F, 3, 3)) @ C.transpose(0, 2, 1))
def bend(m, side, deg):
    """elbow a little more (+) or less bent about its own hinge"""
    h = np.einsum("fij,j->fi", m.D[:, IX[side + "ForeArm"]], Z) * (-1 if side == "Left" else 1); return m.turn(side + "ForeArm", M.Ro.from_rotvec(h * np.radians(np.broadcast_to(deg, (m.F,)))[:, None]).as_matrix())
def hang(x, freq, damp, loop=True):
    """how a load on an arm follows its shoulder (F,k): a damped pendulum driven at its root, so it comes later and overshoots. Metres in, metres out"""
    n = len(x); a = x.mean(0) if loop else 0; w = 2 * np.pi * np.fft.fftfreq(n, 1 / FPS)[:, None]; w0 = 2 * np.pi * freq; H = (w0 ** 2 + 2j * damp * w0 * w) / (w0 ** 2 - w ** 2 + 2j * damp * w0 * w); return np.fft.ifft(np.fft.fft(x - a, axis=0) * H, axis=0).real + a
def flex(m, side, gain, lag_=1.5, about=None):
    """how far the hand is bent against the forearm, about its own average, a moment later: the fingers give with it (F,)"""
    L = m.local(side + "Hand"); r = M.Ro.from_matrix(L); v = (r * r.mean().inv()).as_rotvec(degrees=True)[:, 1] * (1 if side == "Left" else -1); f = np.arange(m.F); return gain * (np.interp((f - lag_) % m.F, np.arange(m.F + 1), np.r_[v, v[:1]]) if m.loop else np.interp(f - lag_, f, v))

def since(D, i=0):
    """the same curves, but as turns away from the pose at frame i instead of from the average"""
    return {b: v @ v[int(i)].T for b, v in D.items()}
def on_top(D, E, k):
    """a second movement E on top of D, k of its size (number or per frame, or a number per bone)"""
    return {b: v @ part(E[b], k.get(b, k[None]) if isinstance(k, dict) else k) for b, v in D.items()}
ORC = "X_Mutant_Whiteclown_N_Hallin_Orc_Idle"
def breath(n, first=150, length=144):
    """two heavy breaths of the big creature's idle in n frames, as a movement to lay on top of another one: starts and ends at nothing, so it closes any loop"""
    O = clean(take(ORC, loop=True)); q = sample(O, first + np.arange(n + 1) * length / n); q.loop = False; E = since(curves(q), 0); w = np.arange(n + 1) / n; return {b: (part(np.broadcast_to(v[-1].T, v.shape), w) @ v)[:-1] for b, v in E.items()}
def warped(keys, n, loop=None):
    """source frame for every frame of the clip, through {clip frame: source frame}; monotone, no kinks"""
    from scipy.interpolate import PchipInterpolator
    k = sorted(keys); return PchipInterpolator(k, [float(keys[q]) for q in k])(np.arange(n))
def heel_up(m, side, deg):
    """feet entry for legs(): the heel comes off the floor by deg, the ball stays where it stands (F,)"""
    i = IX[side + "Foot"]; Rz = R(Z, M.STAND_YAW[side]); v = Rz @ (M.sole(side)["ball"] - TH[i]); d = np.broadcast_to(deg, (m.F,)); w = np.einsum("fij,j->fi", Rz @ R(X, d), M.sole(side)["ball"] - TH[i]); return v - w, d
def toes_up(m, side, deg):
    """the same for rocking back: the heel stays, ball and toes leave the floor by deg"""
    i = IX[side + "Foot"]; Rz = R(Z, M.STAND_YAW[side]); h = M.sole(side)["heel"] - TH[i]; d = np.broadcast_to(-np.asarray(deg, float), (m.F,)); return Rz @ h - np.einsum("fij,j->fi", Rz @ R(X, d), h), d, True

# ---------------------------------------------------------------- carry_idle
SAD, JAB = "X_Bomber_Bomber_Sad_Idle", "X_Animations_Mutant_ReachJab"
IDLE_F = 132                                                                                # 4.4 s
_I = {}
def carry_idle():
    """4.4 s with a man at arm's length. A bored man's idle is the performance: he shifts his weight off the loaded side, turns to look at what he is holding, leans, turns away; the big creature's breathing lies on top.
    The load drags the arm down meanwhile; then he heaves it up again: knees and back dip and the right shoulder is thrown up behind it, a third of the big creature's upward jab. Ends high, where it starts"""
    if "m" in _I: return _I["m"].copy()
    n = IDLE_F; f = np.arange(n, dtype=float); A = sample(clean(take(SAD, loop=True)), 78 + f * 84 / n); on = 84; B = sample(clean(take(JAB)), warped({0: 0, on: 0, on + 17: 11, on + 28: 20, n - 1: 31, n: 31}, n)); B.loop = False; m_ = A
    a = since(curves(A), 0); b = since(curves(B), 0); D = on_top({q: part(v, .9) for q, v in a.items()}, b, {None: .32, "Spine": .42, "RightShoulder": .7, "Head": .2, "Neck": .2, "Hips": .22, "LeftArm": .13, "LeftForeArm": .2, "LeftShoulder": .2}); D = on_top(D, breath(n), {None: .9, "Hips": .5, "RightArm": 0, "RightForeArm": 0, "RightHand": 0})
    k = lambda keys: per(f, n, keys)
    m = trunk(n, pelvis=(-5, 1, 5), spine=(-6, 2, 3), spine1=(-2, 2, 3), spine2=(3, 1, 3), look=vec(k({0: 13, 30: 22, 58: 21, 84: 15, 102: 19, 113: 10}), k({0: 1, 30: -9, 58: -8, 86: 3, 113: 1}), -1), rsh=(0, 4, 4), lsh=(0, -2, 0)); swing(m, "Left", -9, 3, 24); base = m.copy(); wear(m, base, D); push(m, "LeftArm", R(Y, k({0: 2, 16: -4, 38: -9, 58: -6, 76: 0, 100: 11, 112: 9, 122: 5})))      # slow: round the thigh while it swings in, close to the ribs while he leans
    ha, hb = A.hips - A.hips[0], B.hips - B.hips[0]; m.hips = S0.hips[0] + np.array((-.025, .02, -.045)) + ha * (.50, .8, 1) + hb * (.08, .30, .9); lift = k({0: 0, 14: 0, 36: 12, 52: 14, 70: 7, 88: 0}); legs(m, dict(Right=heel_up(m, "Right", lift)))
    sh = m.head("RightArm"); d = sh - sh[0]; g = hang(d - d.mean(0), 1.5, .45) + d.mean(0); sag = k({0: 0, 20: -.02, 60: -.060, 92: -.085, on + 18: -.095, on + 29: .012, on + 36: .012}); at_ = np.array((-.525, -.985, 1.885)) + g * (.38, .36, .38) + np.outer(sag, Z)
    m.loop = True; m.name = "carry_idle"; C = chest(m); hold(m, at_, right_hand(24 - 60 * (at_[:, 0] - at_[:, 0].mean()), 8 - 70 * (at_[:, 2] - at_[:, 2].mean()), -2), mix(ident(n), C, .6) @ np.array((-.74, .25, -.62)))
    w = np.clip(.45 + flex(m, "Left", .025) + k({0: -.05, 24: -.15, 60: .0, 94: .1, 108: .45, 122: .2}), 0, 1); hand_shape(m, "Right", unflat(flat(GRAB_FIST) + np.outer(k({0: 0, 60: -5, 96: -7, 106: 4}), np.tile((1, .6, .4), 5))), .1, 1.0); hand_shape(m, "Left", unflat(flat(M.RELAX) + (flat(M.FIST) - flat(M.RELAX)) * w[:, None]), .4, w)
    m = clean(m); m.notes = dict(source=SAD, heave=[round(on / FPS, 2), round((on + 28) / FPS, 2)]); m.ref = A; _I["m"] = m; return m

# ---------------------------------------------------------------- grab
CLOSE = 28.5                                                                               # frame at which the game attaches the prisoner: 0.95 s
CLAWS = dict(Index=(-6, 34, 26), Middle=(-4, 38, 28), Ring=(-2, 40, 28), Pinky=(2, 42, 28), Thumb=(-16, 6, 14))
CLAW = "X_Animations_Mutant_ClawSwipe"
def pole_of(m, side):
    """where the elbow points (F,3)"""
    H = m.heads(); a, b, c = (H[:, IX[side + q]] for q in ("Arm", "ForeArm", "Hand")); u = unit(c - a); k = b - a; k = k - (k * u).sum(1, keepdims=True) * u; return unit(k + np.array((0, 1e-3, -1e-3)))
def with_hips(m, D, k):
    """the grab is laid over other hips in the game, so the share k of what the capture's pelvis does is given to the lowest joint of the back"""
    h = m.D[:, 0] @ m.D[0, 0].T; D = dict(D); D["Spine"] = part(h, k) @ D["Spine"]; return D
def underlay(base, E, w):
    """the slow pose under a one-shot clip goes over to the fixed pose E (joint: local turn) by w (F,)"""
    for b in ("Hips",) + UPPER:
        L = base.D[:, 0].copy() if b == "Hips" else base.local(b); q = mix(L, np.broadcast_to(E[b], L.shape), w)
        if b == "Hips": base.turn("Hips", q @ base.D[:, 0].transpose(0, 2, 1), keep=("LeftUpLeg", "RightUpLeg"))
        else: base.set_local(b, q)
    return base
def pose_of(m, i): return {b: (m.D[i, 0] if b == "Hips" else m.local(b)[i]) for b in ("Hips",) + UPPER}
def easy(D, cap, room=12.0):
    """no wrist bends further than cap: what is over it is given back softly. D (F,) in degrees"""
    a = cap - room; return np.where(D > a, a + room * (1 - np.exp(-np.maximum(D - a, 0) / room)), D)
def held(m, at, hand, pol, w=1.0, cap=48.0, side="Right"):
    """lead() with the middle of the hand at `at`; when the hand would fold against the forearm further than cap, it turns back towards the forearm and the elbow gives instead"""
    g = 1 if side == "Left" else -1; i, j = IX[side + "ForeArm"], IX[side + "Hand"]; ax = unit(TH[j] - TH[i]); G = M.GRIP * (-g, 1, 1) - TH[j]; D0 = m.D.copy(); want = np.broadcast_to(hand, (m.F, 3, 3)); hand = want
    for _ in range(6):
        m.D = D0.copy(); lead(m, side, w, at - np.einsum("fij,j->fi", hand, G), hand, pol); u, v = m.D[:, i] @ ax, want @ ax; a = np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1))); b = easy(a, cap); hand = part(M.onto(v, u), 1 - b / np.maximum(a, 1e-6)) @ want
    return m
def arrive(m, G, groups, f, hold_=None):
    """one joint group after the other goes over into the clip that follows, G (already moving, frame by frame): groups = (bones, first frame, last frame)"""
    for bones, a, b in groups:
        u = np.clip((f - a) / (b - a), 0, 1); w = u * u * (2.2 - 1.2 * u)                      # gentle start, still on its way when it gets there
        for q in bones:
            if q == "Hips": m.turn("Hips", mix(m.D[:, 0].copy(), G.D[:, 0], w) @ m.D[:, 0].transpose(0, 2, 1), keep=("Spine", "LeftUpLeg", "RightUpLeg")); m.hips = m.hips + (G.hips - m.hips) * w[:, None]
            else: m.set_local(q, mix(m.local(q), G.local(q), w))
    return m
digits = lambda sd: tuple("%sHand%s%d" % (sd, q, j) for q in M.FING for j in (1, 2, 3))
def follow(I, f, last):
    """the loop that comes next, run backwards from its frame 0 at frame `last`: what a clip that ends on it has to flow into"""
    D, h = I.sample((f - last) % I.F); return M.Motion(D, h)
def grab():
    """The big creature's claw swipe is the performance: he winds up by turning his chest away and drawing the arm back, holds it there for a moment, throws the shoulder in behind the hand, is pulled forward by his own arm, and when
    the man's weight comes onto it the trunk is snapped down before he heaves. Arm and hand are led into the collar window. The left claw goes up open towards the player and is pulled back to that side as the right one flies"""
    n = 53; f = np.minimum(np.arange(n, dtype=float), 51); I = carry_idle(); N_ = follow(I, f, 51); A = sample(clean(take(CLAW)), warped({0: 0, 4: 5.6, 8: 11.2, 12: 16.8, 17: 21, 19.5: 24.2, 21.5: 26.6, 23.5: 28.3, 28.5: 30.4, 31.5: 35, 34.5: 39.5, 38.5: 43.5, 44: 48, 51: 53, 53: 54}, n)); A.loop = False
    k = lambda keys: eased(keys, f); fade = k({0: 1, 37: 1, 48: 0}); fade2 = k({0: 1, 38: 1, 51: 0}); size = k({0: .85, 20: .82, 27: .56, 31: .45, 36: .50, 44: .55, 51: .5}); D = {b: part(v, (fade2 if b in ("Neck", "Head") else fade) * (size if b.startswith(("Spine", "Neck", "Head")) else 1)) for b, v in with_hips(A, since(curves(A), 0), .55).items()}
    # the slow pose: stance, more bent while he is out of it (in the game this lies over a run), then the first pose of carry_idle
    m = trunk(n, spine=vec(k({0: 0, 9: 7, 17: 10, 20.5: 7, 28: 3, 36: 1, 42: -6, 49: 0}), 0, 0), spine1=vec(k({0: 0, 9: 6, 17.5: 12, 21.5: 8, 29: 3, 37: 0, 43: -5, 49: 0}), 0, 0), spine2=vec(k({0: 0, 10: 5, 18: 11, 22.5: 7, 30: 3, 37: 0, 44: -2, 49: 0}), 0, 0), look=vec(k({0: 17, 12: 20, 28: 24, 34: 22, 45: 12, 51: 15}), k({0: 0, 10: 5, 20: -3, 30: -10, 51: -3}), 0))
    wt = ss((f - 31) / 16); w0 = 1 - ss(f / 9); H_ = mix(np.broadcast_to(S1.D[0, 0], (n, 3, 3)), I.D[0, 0][None], wt); m.turn("Hips", H_ @ m.D[:, 0].transpose(0, 2, 1), keep=("Spine", "LeftUpLeg", "RightUpLeg")); base = m.copy()      # over the hips of stance(), as over the idle's in the game
    up = ss(f / 8.0) * (1 - ss((f - 34) / 12))                                                 # arms: from hanging to the capture's own carriage and back
    for sd, _ in SIDES:
        for b in ("Arm", "ForeArm", "Hand"): base.set_local(sd + b, mix(base.local(sd + b), np.broadcast_to(A.local(sd + b)[0], (n, 3, 3)), up))
    underlay(base, pose_of(S1, 0), w0); underlay(base, pose_of(I, 0), wt); D["Hips"] = ident(n); wear(m, base, D); m.hips = S1.hips[0] + np.outer(wt, I.hips[0] - S1.hips[0]) + (A.hips - A.hips[0]) * (.3, .25, .15) * fade[:, None] + np.outer(k({0: 0, 16: 0, 27: 1, 34: .5, 46: 0, 51: 0}), (0, -.02, 0))
    arrive(m, N_, ((("Hips",), 39, 47), (("Spine",), 39, 47), (("Spine1",), 40, 48), (("Spine2",), 40, 48.5), (("RightShoulder", "LeftShoulder"), 41, 49.5), (("Neck",), 42, 50.5), (("Head",), 44, 51)), f); legs(m, new=1 - wt)
    # left arm: the elbow goes first and stays under the hand, the claw opens towards the player two or three frames after the forearm, then it is pulled back and down as the right one flies, and thrown out when the load comes
    W = m.head("LeftHand"); own = m.D[:, IX["LeftHand"]].copy(); lk = LEFT_G; go = ss((f - 1) / 6)[:, None] * (1 - ss((f - 50) / 3))[:, None]; W = W * (1 - go) + curve(lk["at"], f) * go; hand = mix(own, rots(lk["hand"], f), ss((f - 2.5) / 4.5) * (1 - ss((f - 30) / 9)))
    pol = unit(pole_of(m, "Left") * (1 - ss((f - 1) / 5) * (1 - ss((f - 32) / 12)))[:, None] + curve(lk["elbow"], f) * (ss((f - 1) / 5) * (1 - ss((f - 32) / 12)))[:, None]); w = k({0: 0, 5: 1, 51: 1}); W = M.gsmooth(W, .8, False); lead(m, "Left", w, W, hand, M.gsmooth(pol, 1.0, False))
    arrive(m, N_, ((("LeftArm",), 45, 52), (("LeftForeArm",), 45, 52), (("LeftHand",), 45, 52)), f)
    # right arm: out and up past the thigh, cocked at the ribs, held there, then thrown into the window from above
    rk = RIGHT_G; P = M.gsmooth(np.vstack([curve(rk["at"], f[:47]), np.zeros((6, 3))]), .7, False)[:46]; P = np.vstack([P, np.zeros((7, 3))]); G = M.grip(N_); late_ = ss((f - 38) / 7)[:, None]; q = curve(rk["home"], f)[:, None] * np.array((0, .25, 1.0)); at_ = np.where(f[:, None] < 45, P, 0) * (1 - late_) + (G + q) * late_
    hand = mix(rots(rk["hand"], f), N_.D[:, IX["RightHand"]], ss((f - 40) / 10)); hand = mix(m.D[:, IX["RightHand"]].copy(), hand, ss((f - .5) / 5)); pol = unit(pole_of(m, "Right") * (1 - ss(f / 5))[:, None] + curve(rk["elbow"], f) * ss(f / 5)[:, None]); pol = unit(pol * (1 - ss((f - 40) / 9))[:, None] + pole_of(N_, "Right") * ss((f - 40) / 9)[:, None])
    own = M.grip(m); at_ = own + (at_ - own) * ss(f / 4.5)[:, None]; held(m, at_, hand, M.gsmooth(pol, 1.0, False), k({0: 0, 4: 1, 51: 1}), 46.0); arrive(m, N_, ((("RightArm", "RightForeArm"), 46, 51), (("RightHand",), 47, 51)), f)
    hand_shape(m, "Right", unflat(k({0: flat(M.RELAX), 8: flat(M.CLAW) * .8, 13: flat(M.CLAW) * .95, 17: flat(M.CLAW) * .8, 22: flat(CLAWS), 26: flat(CLAWS), 28.5: flat(GRAB_FIST), 51: flat(GRAB_FIST)})), k({0: .6, 11: .8, 21: 1.5, 26: 1.5, 28.5: .1, 51: .1}), k({0: 0, 26: 0, 28.5: 1, 51: 1}))
    hand_shape(m, "Left", unflat(k({0: flat(M.RELAX), 4: flat(M.RELAX) * 1.1, 9: flat(CLAWS) * .85, 13: flat(CLAWS) * .55, 17: flat(CLAWS) * .7, 24: flat(CLAWS), 29: flat(CLAWS) * 1.15, 34: flat(M.CLAW) * 1.25, 42: flat(M.RELAX) * 1.1, 51: flat(M.RELAX)})), k({0: .6, 10: 1.5, 31: 1.5, 45: .6, 51: .6}), 0)
    arrive(m, N_, ((digits("Left"), 44, 51), (digits("Right"), 44, 51), (("LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"), 43, 49)), f)
    e0 = 1 - ss(f / 3)                                                                         # first frame = stance(), last one = carry_idle's first, both to the bit
    for i in range(M.N): m.D[:, i] = mix(m.D[:, i], np.broadcast_to(S1.D[0, i], (n, 3, 3)), e0)
    m.hips = m.hips * (1 - e0)[:, None] + S1.hips[0] * e0[:, None]; m = clean(m); m.D[0], m.hips[0] = S1.D[0], S1.hips[0]; m.D[51:], m.hips[51:] = I.D[0], I.hips[0]; m.name = "grab"; m.ref = A; m.notes = dict(close=.95, source=CLAW); return m
LEFT_G = dict(at={0: (.66, -.25, 1.18), 3: (.69, -.43, 1.27), 6: (.58, -.80, 1.60), 8: (.485, -1.02, 1.89), 10.5: (.405, -1.14, 2.08), 13: (.385, -1.175, 2.135), 17: (.395, -1.19, 2.175), 19: (.52, -1.03, 2.07), 21.5: (.625, -.83, 1.86), 24: (.67, -.71, 1.69), 28.5: (.68, -.67, 1.55), 31.5: (.70, -.57, 1.36), 35: (.735, -.40, 1.24), 39: (.735, -.25, 1.19), 43.5: (.70, -.345, 1.165), 47: (.67, -.31, 1.17), 51: (.625, -.19, 1.205), 53: (.605, -.12, 1.22)},
    hand={2: left_hand(30, 55, 10), 5: left_hand(18, 44, 12), 7: left_hand(8, 12, 14), 8.5: left_hand(2, -3, 16), 11: left_hand(-5, -16, 17), 14: left_hand(-8, -33, 15), 16: left_hand(-7, -38, 12), 19: left_hand(4, -31, 22), 22: left_hand(20, -36, 18), 25: left_hand(32, -26, 8), 28.5: left_hand(38, -14, 4), 31.5: left_hand(34, 22, 0), 36: left_hand(45, 45, 0), 53: left_hand(45, 45, 0)},
    elbow={0: (.4, .5, -.6), 4: (.75, .25, -.6), 8: (.45, .1, -1), 14: (.42, .1, -1), 19: (.55, .25, -.9), 26: (.60, .45, -.8), 34: (.4, .8, -.5), 53: (.3, 1, -.3)})
AIM = np.array((-.13, -1.27, 1.635))                                                        # fist over the standing legs. The stance is turned 6 degrees and leans, the running hips do neither: over them the fist comes 15 cm further out and lower, and both have to stay in the collar window (z 1.45 .. 1.65)
RIGHT_G = dict(at={0: (-.51, -.61, 1.12), 2: (-.56, -.60, 1.17), 4.5: (-.665, -.50, 1.35), 7: (-.70, -.32, 1.47), 10: (-.70, -.15, 1.49), 13: (-.695, -.08, 1.48), 17: (-.69, -.03, 1.49), 19: (-.685, -.13, 1.55), 21: (-.59, -.52, 1.71), 23: (-.36, -1.01, 1.88), 25: (-.185, -1.26, 1.86), 26.6: (-.14, -1.305, 1.77), 28.3: AIM + (0, -.02, 0), 29: AIM + (0, -.018, -.01), 31.5: (-.155, -1.285, 1.555), 34.5: (-.205, -1.25, 1.57), 38.5: (-.33, -1.13, 1.77), 42.5: (-.47, -1.02, 1.915), 53: (-.52, -.99, 1.93)},
    home={0: .07, 42: .07, 45: .06, 48: .035, 51: 0, 53: -.02},
    hand={2: right_hand(60, 40, 6), 6: right_hand(62, 14, 0), 10: right_hand(55, 4, 2), 17: right_hand(48, 0, 4), 20: right_hand(34, -20, 8), 22: right_hand(22, -24, 14), 24: right_hand(14, -4, 16), 26: right_hand(10, 24, 14), 28.5: right_hand(10, 24, 10), 33: right_hand(16, 12, 4), 38: right_hand(22, 8, 0), 45: right_hand(27, -2, -3), 53: right_hand(27, 4, -3)},
    elbow={0: (-.4, .8, -.3), 5: (-.42, .8, -.4), 8: (-.1, 1, -.5), 11: (0, 1, -.45), 17: (0, 1, -.45), 19.5: (-.1, .7, -.8), 22: (-.45, .25, -.85), 25: (-.75, .1, -.55), 34: (-.8, .1, -.4), 40: (-.75, .1, -.6), 53: (-.7, .1, -.65)})

# ---------------------------------------------------------------- put_down
RELEASE = 20                                                                               # frame: 0.667 s
SPLAY = dict(Index=(-14, 12, 8), Middle=(-12, 14, 10), Ring=(-10, 16, 10), Pinky=(-8, 18, 12), Thumb=(-20, 0, 6)); PRESS = dict(Index=(-24, 4, 2), Middle=(-24, 4, 2), Ring=(-22, 6, 2), Pinky=(-20, 8, 4), Thumb=(-14, 0, 4))      # fingers thrown open; fingers bent back by what the palm pushes against
BASH, FLINCH = "X_Animations_Skeleton_Mixamo_Single_Bash", "X_Animations_Mutant_HitFlinch"
def put_down():
    """A one-handed blow is the performance: hips and chest wind away from the man, swing round and throw him down in front, the arm coming last. The hand opens at 0.667 s and gives him the heel of the palm while the trunk still falls after it;
    then a share of the big creature's recoil throws the empty arm up and him back onto his heels, he looks down at the man, rolls the shoulder and lets everything hang: the body first, then the head, hands and fingers last"""
    n = 49; f = np.arange(n, dtype=float); I = carry_idle(); A = sample(clean(take(BASH)), warped({0: 3, 5: 7.5, 9: 11, 14: 17, 20: 24.5, 25: 29, 29: 34, 35: 44, 42: 55, 48: 63, 49: 64}, n)); B = sample(clean(take(FLINCH)), warped({0: 8, 23: 8, 26: 9.2, 31: 15.5, 34.5: 20, 41: 34, 48: 48, 49: 49}, n)); A.loop = B.loop = False
    k = lambda keys: eased(keys, f); fade = k({0: 1, 33: 1, 46: 0, 48: 0}); a = since(curves(A), 0); b_ = since(curves(B), 0); sz = {None: .85, "Hips": .62, "Neck": .72, "Head": .72, "LeftArm": .55, "LeftForeArm": .75}
    D = {q: part(v, fade * sz.get(q, sz[None])) for q, v in a.items()}; g2 = k({0: 1, 33: 1, 41: .45, 47: 0, 48: 0}); D = on_top(D, b_, {None: .75 * g2, "Head": .22 * g2, "Neck": .25 * g2, "Hips": .38 * g2, "RightShoulder": .6 * g2, "LeftArm": .25 * g2, "LeftForeArm": .3 * g2})
    m = M.Motion(np.repeat(I.D[:1], n, 0), np.repeat(I.hips[:1], n, 0)); wt = ss((f - 16) / 27); base = underlay(m.copy(), pose_of(S1, 0), wt); away = k({0: 0, 7: -30, 15: -34, 34: -32, 45: 0, 48: 0})
    for q, v in (("Hips", .25), ("Spine", .3), ("Spine1", .3), ("Spine2", .15)): base.turn(q, R(Z, v * away), keep=("LeftUpLeg", "RightUpLeg") if q == "Hips" else ())      # slow: the capture starts wound up already, he first has to get there
    see = k({0: 0, 9: 0, 20: 1, 27: .8, 34: 1.6, 41: 1.1, 48: 0})
    for q in ("Neck", "Head"): base.turn(q, R(Z, -5.0 * see) @ R(X, 7.0 * see))                # eyes on the man, down to his feet when he has dropped him
    wear(m, base, D); push(m, "LeftArm", R(Y, k({0: 0, 5: 8, 12: 34, 18: 15, 28: 4, 40: 6, 47: 0, 48: 0})) @ R(X, k({0: 0, 5: 4, 11: -8, 20: 0, 48: 0})))
    m.hips = I.hips[0] + np.outer(wt, S1.hips[0] - I.hips[0]) + (A.hips - A.hips[0]) * (.35, .40, .9) * fade[:, None] + (B.hips - B.hips[0]) * (.2, .55, .3) * g2[:, None] + np.outer(k({0: 0, 9: 0, 21: 1, 28: 1, 38: 0, 48: 0}), (0, 0, -.05))
    N_ = M.Motion(np.repeat(S1.D[:1], n, 0), np.repeat(S1.hips[:1], n, 0)); sink = curve({0: 1, 41: 1, 44: .8, 48: 0, 52: -.6}, f)                               # what he arrives in: the stance, his chest still sinking into it with the last of the breath
    for q, x in (("Spine1", -2.2), ("Spine2", -2.0), ("Head", 1.6)): N_.turn(q, R(X, x * sink))
    arrive(m, N_, ((("Hips",), 35, 44), (("Spine",), 35, 44.5), (("Spine1",), 36, 45), (("Spine2",), 36, 45.5), (("LeftShoulder", "RightShoulder"), 37, 47), (("Neck",), 39, 47.5), (("Head",), 40, 48)), f)
    legs(m, dict(Right=heel_up(m, "Right", k({0: 0, 8: 0, 19: 13, 26: 15, 32: 0, 48: 0})), Left=toes_up(m, "Left", k({0: 0, 29: 0, 34: 7, 37: 6, 42: 0, 48: 0}))), new=wt); arrive(m, N_, ((("LeftArm",), 39, 47.5), (("LeftForeArm",), 40, 48), (("LeftHand",), 41, 48)), f)
    # right hand: he lets go, drops the hand back and shoves with the heel of it, elbow low behind it; then arm and wrist follow through, the hand trailing the forearm all the way down
    P0, P1 = M.grip(I)[0], M.grip(S1)[0]; H1 = S1.D[0, IX["RightHand"]]
    at_ = k({0: P0, **SHOVE["at"], 48: P1}); hand = eased({0: I.D[0, IX["RightHand"]], **SHOVE["hand"], 48: H1}, f, True); p0, p1 = pole_of(I, "Right")[0], pole_of(S1, "Right")[0]; pol = unit(k({0: p0, **SHOVE["elbow"], 48: p1}))
    held(m, at_, hand, pol, 1.0, SHOVE["cap"]); arrive(m, N_, ((("RightArm",), 42, 48), (("RightForeArm",), 42, 48), (("RightHand",), 43, 48)), f)
    hand_shape(m, "Right", unflat(k({0: flat(GRAB_FIST), 19.5: flat(GRAB_FIST), 20.7: flat(GRAB_FIST) * .62, 21.8: flat(SPLAY), 25: flat(M.OPEN), 26.8: flat(PRESS), 28.3: flat(PRESS), 32: flat(M.OPEN), 36: flat(M.RELAX) * .55, 41: flat(M.RELAX) * .7, 45: flat(M.RELAX) * 1.2, 50: flat(M.RELAX) * .95})), k({0: .1, 19.5: .1, 21.5: 1.3, 28: 1.2, 40: .6, 48: .6}), k({0: 1, 19.5: 1, 21.5: 0, 48: 0}))
    arrive(m, N_, ((digits("Left"), 40, 48), (digits("Right"), 43, 48), (("LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"), 42, 48)), f)
    e0 = 1 - ss(f / 4)                                                                         # first frame = carry_idle's first, last one = stance(), both to the bit
    for i in range(M.N): m.D[:, i] = mix(m.D[:, i], np.broadcast_to(I.D[0, i], (n, 3, 3)), e0)
    m.hips = m.hips * (1 - e0)[:, None] + I.hips[0] * e0[:, None]; m = clean(m); m.D[0], m.hips[0], m.D[-1], m.hips[-1] = I.D[0], I.hips[0], S1.D[0], S1.hips[0]
    m.name = "put_down"; m.ref = A; m.notes = dict(release=round(RELEASE / FPS, 3), release_frame=RELEASE, source=BASH); return m
SHOVE = dict(cap=57.0,
    at={6: (-.545, -.90, 1.955), 11: (-.475, -1.03, 1.88), 16: (-.365, -1.175, 1.70), 20: (-.31, -1.185, 1.59), 21.5: (-.315, -1.10, 1.555), 23.2: (-.325, -1.005, 1.50), 25: (-.32, -1.05, 1.44), 27: (-.312, -1.135, 1.405), 28.3: (-.315, -1.131, 1.41), 30: (-.345, -1.055, 1.465), 32: (-.45, -.935, 1.61), 34: (-.555, -.83, 1.69), 36.5: (-.61, -.73, 1.58), 39.5: (-.62, -.64, 1.28), 42: (-.585, -.61, 1.13), 44.5: (-.53, -.615, 1.095)},
    hand={6: right_hand(24, 0, -4), 14: right_hand(28, 14, 0), 20: right_hand(26, 14, 2), 22: right_hand(18, -22, 3), 24.5: right_hand(10, -52, 4), 27: right_hand(6, -68, 4), 28.5: right_hand(6, -67, 4), 30.5: right_hand(10, -54, 4), 33: right_hand(20, -34, 4), 35.5: right_hand(34, -14, 2), 38: right_hand(46, 6, 2), 41: right_hand(56, 34, 4), 44: right_hand(62, 54, 6)},
    elbow={10: (-.8, .25, -.55), 20: (-.8, .2, -.6), 24: (-.35, .35, -.9), 28: (0, .35, -1), 31: (-.3, .5, -.85), 37: (-.45, .85, -.35)})
def dropped(m):
    """extra for the sheets: like M.prisoner, but after the release he falls onto his feet and stands where he is (the shove may only touch him, never go into him)"""
    r = m.notes["release_frame"]; g = M.grip(m); P = M.prisoner()
    def e(m_, k):
        x, t, col = P(m_, min(k, r)); q = 0.0
        if k > r: q = np.array((0, 0, -min(.5 * 9.81 * ((k - r) / FPS) ** 2, g[r, 2] - 1.5)))
        return x + q, t, col
    return e

def composite(base, upper, start=0.0, offset=0):
    """what the game shows: hips and legs of `base` (a loop, from its frame `start` on), local turns of Spine and everything under it from `upper`"""
    n = upper.F; D, h = base.sample((start + np.arange(n)) % base.F); m = M.Motion(D, h, False, base.speed, "%s_over_%s" % (upper.name, base.name)); m.set_local("Spine", upper.local("Spine")); i = M.DESC[IX["Spine"]]
    d = m.D[:, IX["Spine"]] @ upper.D[:, IX["Spine"]].transpose(0, 2, 1); m.D[:, i] = np.einsum("fij,fbjk->fbik", d, upper.D[:, i]); return m

def in_game(g, start=13):
    """grab as the player sees it: over the running legs until the prisoner is caught, then over the standing ones"""
    import os
    st = "idle" if os.path.exists(M.HERE + "/cache/clips/idle.npz") else "stance"; a, b = M.load("chase"), M.load(st); b.loop = True; m = M.blend(composite(a, g, start), composite(b, g), ss((np.arange(g.F) - CLOSE - 1) / 8)); m.name = "grab_in_game"; m.speed = 0; return m

# ---------------------------------------------------------------- the foot on the floor
# copied from clips_loco.py (the locomotion animator's); added here: `arc`, how much of the captured lift of the swinging foot is kept, and `even`, rounds of smoothing of its path. Otherwise unchanged: the sole is laid on the running floor with the real mesh, plant() of motion.py only knows three points of it
def clean(m):
    """true turns again: float32 captures plus many edits would let the fingers grow"""
    m.D = M.Ro.from_matrix(m.D.reshape(-1, 3, 3)).as_matrix().reshape(m.D.shape); return m
def softmin(a, b, k):
    """the smaller of the two, without a corner: k = metres over which it rounds"""
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)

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

def stance_track(sd, t, dur, speed, y_strike, x, yaw, strike=16.0, flat_at=.11, heel_off=.36, toe_off=-52.0, toe_roll=.07, toe_end=-22.0, roll=None):
    """ankle, foot and toe turns at times t (s, 0 = heel touches, dur = toe tip leaves) for a foot nailed to the running floor. y_strike = where the ankle is when he touches down.
    The height comes from the mesh, so whatever part of the sole is lowest rests exactly on the floor."""
    t = np.asarray(t, float); to = np.clip((t - heel_off) / (dur - heel_off), 0, 1)
    P = np.where(t < flat_at, strike * (1 - np.clip(t / flat_at, 0, 1)) ** 1.5 if strike else 0 * t, 0.0) + toe_off * to ** 1.6
    tr = np.clip((t - (dur - toe_roll)) / toe_roll, 0, 1); PT = np.where(P > 0, P, toe_end * tr ** 1.5); PT = np.where(P > 0, P, PT)
    yw = np.broadcast_to(yaw, t.shape); DF = foot_turn(sd, yw, P, 0 if roll is None else roll(t)); DT = foot_turn(sd, yw, PT); i, j = IX[sd + "Foot"], IX[sd + "ToeBase"]; S = M.sole(sd)
    # floor points: where heel, toe joint and toe tip stand while the foot is flat
    flat = foot_turn(sd, yw, 0 * t); zf = TH[i][2]; D0 = foot_turn(sd, yw[:1], [strike])[0]; heel = S["heel"] - TH[i]; ank0 = np.array([x, y_strike, 0]); hp = ank0 + D0 @ heel         # heel point at touch-down
    A = np.empty((len(t), 3)); dy = np.outer(t, (0, speed, 0)); flat_ank = hp - flat @ heel + dy
    toe = flat_ank + flat @ M.OFF[j]; tip = S["toe"] - TH[j]; tj = toe + (flat @ tip) - DT @ tip
    A = np.where((P > 0)[:, None], hp + dy - DF @ heel, tj - DF @ M.OFF[j]); low = np.array([_sole_pts(sd, a, b)[:, 2].min() for a, b in zip(DF, DT)]); A[:, 2] = -low; return A, DF, DT, P, PT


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
def check(m, floor=None):
    """what the brief asks for, measured on the skinned dummy (body with the big masses plus hood). floor (F,) = how far the floor has run back when the speed is not constant"""
    import strip
    x, t, W, _ = strip.dummy(); q = m.skin(x, W); F = m.F; pairs = [(k, (k + 1) % F) for k in range(F if m.loop else F - 1)]; r = dict(name=m.name, frames=F, seconds=round(m.T, 3), x=(q[..., 0].min().round(3), q[..., 0].max().round(3)), top=q[..., 2].max().round(3), hips=(m.hips[:, 2].min().round(3), m.hips[:, 2].max().round(3)), hips_bob_cm=round(float(np.ptp(m.hips[:, 2])) * 100, 1), y=(q[..., 1].min().round(2), q[..., 1].max().round(2)))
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

# ---- feet of a loop with several strides
def steps(m, con, speed, x, stance, yaw, clear=.025, lift=0.0, arc=1.0, keep=1.0, land_v=(0, .6, -1.1), even=1):
    """con = {side: [(down frame, up frame, ankle y at touch-down), ...]} on whole frames. A foot on the floor is nailed to it with the real sole; in the air it keeps its captured path, bent so that it leaves and meets the floor in place and in speed"""
    H = m.heads(); F = m.F; out = {}
    for sd, g in SIDES:
        i = IX[sd + "Foot"]; cs = con[sd]; A = np.empty((F, 3)); DF = np.empty((F, 3, 3)); DT = DF.copy(); down = np.zeros(F, bool); P = np.empty(F); q = []
        for (a, b, ys) in cs:
            nd = b - a; dur = nd / FPS; eps = 1e-3; t = np.r_[np.arange(nd + 1) / FPS, dur - eps, eps]; st = {**{k: v for k, v in stance.items() if k not in ("Left", "Right")}, **stance.get(sd, {})}; q.append((a, b) + stance_track(sd, t, dur, speed, ys, g * x, yaw[sd], **st))
        for k, (a, b, a_, f_, t_, p_, pt_) in enumerate(q):
            nd = b - a; ix = (a + np.arange(nd + 1)) % F; A[ix], DF[ix], DT[ix], P[ix], down[ix] = a_[:nd + 1], f_[:nd + 1], t_[:nd + 1], p_[:nd + 1], True; v0 = (a_[nd] - a_[nd + 1]) * 1e3; pv0 = (p_[nd] - p_[nd + 1]) * 1e3; a2, _, a2_, _, _, p2_, _ = q[(k + 1) % len(q)]; e = a2 + (F if k == len(q) - 1 else 0)
            fr = np.arange(b, e + 1); n = e - b; w = np.arange(n + 1) / n; Ts = n / FPS; c = H[fr % F, i].copy(); c[:, 0] += g * x - H[:, i, 0].mean(); v1 = np.asarray(land_v, float) * (1, speed, 1); cv0, cv1 = (c[1] - c[0]) * FPS, (c[-1] - c[-2]) * FPS
            h00 = 2 * w ** 3 - 3 * w ** 2 + 1; h10 = w ** 3 - 2 * w ** 2 + w; h01 = 1 - h00; h11 = w ** 3 - w ** 2; herm = lambda p0, m0, p1, m1: np.outer(h00, p0) + np.outer(h10, m0 * Ts) + np.outer(h01, p1) + np.outer(h11, m1 * Ts)
            own = herm(c[0], cv0, c[-1], cv1); p = herm(a_[nd], v0, a2_[0], v1) + (c - own) * (1, 1, arc); p[:, 2] += lift * np.sin(np.pi * w) ** 2
            cp = np.degrees(np.arcsin(np.clip((m.D[fr % F][:, i] @ M.sole(sd)["dir"])[:, 2], -1, 1))) * keep; d0 = (pv0 * .6 - (cp[1] - cp[0]) * FPS) * Ts; d1 = -(cp[-1] - cp[-2]) * FPS * Ts; pp = cp + h00 * (p_[nd] - cp[0]) + h10 * d0 + h01 * (p2_[0] - cp[-1]) + h11 * d1; ptt = pp + (pt_[nd] - p_[nd]) * (1 - ss(w / .45))
            fd, td = foot_turn(sd, yaw[sd], pp) if np.ndim(yaw[sd]) else foot_turn(sd, np.full(n + 1, float(yaw[sd])), pp), foot_turn(sd, np.full(n + 1, float(yaw[sd])), ptt); low = np.array([_sole_pts(sd, u, v)[:, 2].min() for u, v in zip(fd, td)]) + p[:, 2]; p[:, 2] += np.maximum(clear * np.clip(np.minimum(w / .25, (1 - w) / .15), 0, 1) - low, 0)
            for _ in range(even): z = np.concatenate([a_[nd - 1:nd], p, a2_[1:2]]); p[1:-1] = ((z[:-2] + 2 * z[1:-1] + z[2:]) / 4)[1:-1]
            s = slice(1, n); A[fr[s] % F], DF[fr[s] % F], DT[fr[s] % F], P[fr[s] % F] = p[s], fd[s], td[s], pp[s]
        out[sd] = dict(ankle=A, foot=DF, toe=DT, down=down, pitch=P, con=[(a, b) for a, b, _ in cs])
    m.speed = speed; m.feet = out; m.notes["contact"] = {sd: [[round(a / F % 1, 4), round(b / F % 1, 4)] for a, b, _ in con[sd]] for sd, _ in SIDES}; m.notes["foot_down_phases"] = sorted([round(a / F % 1, 3), sd] for sd, _ in SIDES for a, b, _ in con[sd]); return m
def knees(m, side, out=0.0, k=1.0):
    """degrees outwards each kneecap looks, from the capture's own thigh"""
    f = m.D[:, IX[side + "UpLeg"]] @ np.array((0, -1., 0)); g = 1 if side == "Left" else -1; a = np.degrees(np.arctan2(g * f[:, 0], -f[:, 1])); return a.mean() * k + (a - a.mean()) * k + out

# ---------------------------------------------------------------- carry_run
STEPS = (7, 19, 32, 43)                                                                     # left, right, left, right foot touches: 12, 13, 11 and 12 frames
RUN_F = 48
RUNS = {FASTRUN: (5.6, 14.6, 18), "X_SecurityGuard_SecurityGaurd_Running": (5.6, 14.8, 19), "A_Assets_Prefabs_Enemies_Carnival_Bomber_Animations_Running": (7.7, 18.2, 21)}      # frame at which left and right foot touch in the capture, frames in its cycle
def strides(key):
    """two strides of a run capture, bent in time so that its steps land on STEPS"""
    from scipy.interpolate import CubicSpline
    l, r, p = RUNS[key]; k = np.array(STEPS + (STEPS[0] + RUN_F,), float); s = np.array((l, r, l + p, r + p, l + 2 * p), float); rate = 2 * p / RUN_F; t = np.arange(RUN_F); r_ = s - k * rate; r_[-1] = r_[0]; u = t * rate + CubicSpline(k, r_, bc_type="periodic")((t - k[0]) % RUN_F + k[0])
    return sample(clean(take(key, loop=True)), u)
HELD = np.array((-.52, -.985, 1.90))                                                        # where the fist is on average while he runs
FIST1, FIST2, FIST_S = (-.10, .03, -.185), (-.14, .02, -.165), 1.15                            # how far the free fist is brought down and in at the top of its two swings, and how much its path is smoothed
def carry_run():
    """6.0 m/s with a man at arm's length, two strides. The guard's fast run is the performance: hips, trunk, shoulders, head and left arm move as his do, over the Jailor's hunch. Each stride borrows a third from another run,
    so that no two steps are alike. The man hangs from the right shoulder like a load on a spring: he comes two or three frames after the body, and his pull goes back into shoulder and trunk"""
    n = RUN_F; f = np.arange(n); A, B, C_ = (strides(k) for k in RUNS); m = A.copy(); m.name = "carry_run"; m.loop = True
    one = .5 + .5 * np.cos(tau * (f - 16) / n); two = 1 - one                               # which of the two strides: slow weights
    a, b, c = curves(A), curves(B), curves(C_); D = together((a, 0), (c, .34 * one), (b, .30 * two)); D["LeftHand"] = together((a, 0), (c, .12 * one), (b, .12 * two))["LeftHand"]; h = A.hips - A.hips.mean(0)
    base = trunk(1, pelvis=(4, 3, -2), spine=(3, 2, -2), spine1=(-2, 1, -2), spine2=(-4, 0, -1), look=(13, -3, 0), rsh=(0, 5, 3), lsh=(0, -2, 0))
    for sd, _ in SIDES:                                                                        # arms: mean carriage of the capture, on his shoulders
        for q in ("Arm", "ForeArm", "Hand"): base.set_local(sd + q, M.Ro.from_matrix(A.local(sd + q)).mean().as_matrix())
    for q, k in (("LeftForeArm", .4), ("LeftHand", 1.0)): D[q] = late(D[q], k)              # a bigger arm is a little later still
    D["LeftForeArm"] = part(D["LeftForeArm"], 1.14)                                          # what the smoothing below takes away again
    wear(m, base, D); m.hips = np.array((.018, .10, 1.395)) + h * (1.0, .8, 1.0)
    push(m, "LeftArm", R(Y, -3.0) @ R(Z, 13.0)); bend(m, "Left", -9.0); m.smooth(.8, ["LeftForeArm", "LeftHand"])
    con = dict(Left=[(STEPS[0], STEPS[0] + 8, -.36), (STEPS[2], STEPS[2] + 8, -.39)], Right=[(STEPS[1], STEPS[1] + 8, -.35), (STEPS[3], STEPS[3] + 8, -.375)]); kn = {sd: knees(m, sd) for sd, _ in SIDES}
    steps(m, con, 6.0, .15, dict(strike=8, flat_at=.04, heel_off=.085, toe_off=-54, toe_roll=.05), dict(Left=-8, Right=9), arc=.8, even=2); solve_legs(m, kn); own = mass(m); goal = .8 * thrown(m) + .2 * (own - own.mean()); z = m.hips[:, 2].copy()      # the guard's pelvis dips once more as he pushes off, twice a step; under 350 kg that would mean pushing against air
    for _ in range(4): w = mass(m); z = z + (goal - (w - w.mean())); m.ceil = ceiling(m); m.hips[:, 2] = softmin(z, m.ceil, .015); solve_legs(m, kn)
    m.want = z
    # the man on the arm: he follows the shoulder late, sideways and up and down almost fully, fore and aft the elbow takes most of it
    for _ in range(2):
        S = m.head("RightArm"); g = hang(S - S.mean(0), 1.9, .35); g = g * np.minimum(1, np.array((.115, .118, .145)) / np.ptp(g, axis=0)); pull = np.gradient(np.gradient(np.concatenate([g[:, 2]] * 3), 1 / FPS), 1 / FPS)[n:2 * n] / 9.81      # his weight on top of what he weighs at rest
        if _ == 0:
            q = pull / np.abs(pull).max(); dip = R(Y, -2.0 * q) @ R(X, 1.5 * q); m.turn("Spine1", dip, keep=("Neck",)); m.turn("RightShoulder", chest(m) @ R(Y, -5.0 * q) @ R(Z, 3.0 * q) @ chest(m).transpose(0, 2, 1))
    C = chest(m); fw = np.degrees(np.arctan2(C[:, 0, 1] * -1, C[:, 1, 1])) ; m.fist = g; hold(m, HELD + g, right_hand(22 + 40 * g[:, 0], 9 - 90 * g[:, 2], -4 + .15 * (fw - fw.mean())), mix(ident(n), C, .6) @ np.array((-.70, .35, -.62)))
    grab_ = flat(GRAB_FIST) + np.outer(5 * pull / np.abs(pull).max(), np.tile((1, .6, .4), 5)); hand_shape(m, "Right", unflat(grab_), .1, 1.0)
    # the free fist: a sprinter's punch under the chin is too light for him, so the top of its swing sinks towards the breastbone, once more, once less, and it is not whipped back
    W = m.head("LeftHand"); L = m.local("LeftHand"); low = lambda c, up, dn: ss((((f - c + n / 2) % n - n / 2) + up) / up) * (1 - ss(((f - c + n / 2) % n - n / 2) / dn)); W2 = W + np.outer(low(15, 6.5, 8.0), FIST1) + np.outer(low(39, 6.5, 8.0), FIST2) + np.outer(low(45, 4, 4), (.022, 0, .012)); W2 = M.gsmooth(W2, FIST_S, True)
    m.arm("Left", W2); m.set_local("LeftHand", L); fl = flex(m, "Left", .45); hand_shape(m, "Left", unflat(flat(M.FIST) * .86 + np.outer(fl, np.tile((1, .8, .5), 5))), .1, 1.0); return clean(m)
PARTS = [("Hips", "Spine1", .18), ("Spine1", "Neck", .32), ("Neck", "Head", .03), ("Head", None, .08)] + [(s + a, s + b, w) for s, _ in SIDES for a, b, w in (("Arm", "ForeArm", .032), ("ForeArm", "Hand", .019), ("Hand", "HandMiddle2", .010), ("UpLeg", "Leg", .095), ("Leg", "Foot", .038), ("Foot", "ToeBase", .014))]
def mass(m):
    """height of his centre of mass (F,), from the usual shares of the body parts"""
    H = m.heads()[..., 2]; e = m.point("Head", (TH[IX["Head"]] + M.TT[IX["Head"]]) / 2)[:, 2]; return sum(w * (e if b is None else (H[:, IX[a]] + H[:, IX[b]]) / 2) for a, b, w in PARTS) / sum(w for _, _, w in PARTS)
def thrown(m):
    """how a centre of mass goes up and down over these steps (F,), mean 0: it falls freely while no foot is down, and every leg gives back what gravity took since the last one"""
    F = m.F; a = np.full(F, -9.81); c = sorted(q for sd, _ in SIDES for q in m.feet[sd]["con"]); n = len(c)
    for i, (u, v) in enumerate(c):
        before = u - (c[i - 1][1] - (F if i == 0 else 0)); after = c[(i + 1) % n][0] + (F if i == n - 1 else 0) - v; k = np.arange(v - u); s = np.sin(np.pi * ((k + .5) / (v - u)) ** .9); np.add.at(a, (u + k) % F, s / s.sum() * 9.81 * (v - u + (before + after) / 2))
    A = np.fft.fft(a); w = 2 * np.cos(2 * np.pi * np.arange(F) / F) - 2; A[0] = 0; w[0] = 1; return np.fft.ifft(A / w).real / FPS ** 2
def alive(m, key, k=1, ref=None):
    """life.py's comparison for a loop that holds k strides of a slowed capture (life.py itself counts them from the lengths and would take three for two)"""
    import life
    if ref is not None:                                                                        # against the capture as it was bent in time for this clip, frame by frame
        t = M.take; life.mo.take = lambda *q, **a: ref.copy()
        try: return life.compare(m, key, 0)
        finally: life.mo.take = t
    t = M.take; life.mo.take = lambda q, loop=False, **a: t(q, loop=loop, **a).retime(m.T / k)
    try: return life.compare(m, key)
    finally: life.mo.take = t
def clearance(m, side="Right"):
    """how close his leg comes to the hanging man: metres between the meshes, worst frame first"""
    from scipy.spatial import cKDTree
    import strip
    x, t, W, _ = strip.dummy(); w = W[:, [IX[side + b] for b in ("UpLeg", "Leg", "Foot", "ToeBase")]].sum(1) > .5; P = M.prisoner(); q = m.skin(x[w], W[w]); d = [cKDTree(P(m, f)[0]).query(q[f])[0].min() for f in range(m.F)]; i = int(np.argmin(d)); return round(float(d[i]), 3), i

ALL = dict(carry_idle=carry_idle, grab=grab, put_down=put_down, carry_run=carry_run)
EXTRA = dict(carry_idle=lambda m: M.prisoner(), carry_run=lambda m: M.prisoner(), grab=lambda m: M.prisoner(attach_from=29), put_down=dropped)

def numbers(q, m):
    """the brief's numbers, measured"""
    c = check(m); g = M.grip(m); H = m.heads(); i0 = carry_idle(); st = S1; o = dict(seconds=round(m.T, 3), frames=m.F, x=[float(v) for v in c["x"]], top=float(c["top"]), hips_z=[float(v) for v in c["hips"]], lowest_mm=[float(c["Left_lowest_mm"]), float(c["Right_lowest_mm"])], slide_mm=[float(c[s + "_slide_mm"][0]) for s in ("Left", "Right")], acc=c["acc"][:3])
    sd = lambda a, i, b, j: round(float(np.linalg.norm(a.heads()[i] - b.heads()[j], axis=1).max() * 1e3), 4)
    if m.loop: o.update(seam_dv=c["seam_dv"], median_dv=c["median_dv"], grip_range_cm=(np.ptp(g, axis=0) * 100).round(1).tolist(), grip_mean=g.mean(0).round(3).tolist(), grip_mean_off_idle_cm=round(float(np.linalg.norm(g.mean(0) - M.grip(i0).mean(0)) * 100), 1), prisoner_feet_m=[round(float(g[:, 2].min() - 1.5), 3), round(float(g[:, 2].max() - 1.5), 3)])
    if q in ("carry_run", "carry_idle", "carry_jump"): o["right_leg_to_prisoner_m"] = clearance(m)
    if q == "grab": o.update(start_off_stance_mm=sd(m, 0, st, 0), f51_off_idle0_mm=sd(m, 51, i0, 0), grip_at_close=((g[28] + g[29]) / 2).round(3).tolist(), windows={n: window(m, n) for n in ("stance", "idle", "chase")})
    if q == "put_down": o.update(start_off_idle0_mm=sd(m, 0, i0, 0), end_off_stance_mm=sd(m, m.F - 1, st, 0), release=m.notes["release"], grip_at_release=g[RELEASE].round(3).tolist())
    return o
def window(m, base):
    """where the fist is at 0.95 s over every stride phase of a base clip, and how many of those are inside the collar window"""
    import os
    if not os.path.exists(M.HERE + "/cache/clips/%s.npz" % base): return None
    b = M.load(base); b.loop = True; P = np.array([M.grip(composite(b, m, s))[28:30].mean(0) for s in range(b.F)]); ok = (P[:, 2] >= 1.45) & (P[:, 2] <= 1.65) & (P[:, 1] <= -1.10) & (P[:, 1] >= -1.35) & (P[:, 0] <= -.10) & (P[:, 0] >= -.35); return dict(low=P.min(0).round(3).tolist(), high=P.max(0).round(3).tolist(), inside="%d/%d" % (ok.sum(), len(P)))

if __name__ == "__main__":
    M.AS_MADE = True
    import strip
    for q in (sys.argv[1:] or ALL):
        m = ALL[q](); m.save(); print(q, json.dumps(numbers(q, m), default=str)); e = EXTRA[q](m) if q in EXTRA else None
        print(strip.sheet(m, "s,f,r", 12, size=300, extra=e)[0], strip.video(m, extra=e))
        if q == "grab": c = in_game(m); print(strip.sheet(c, "s,f,q", frames=[0, 4, 8, 12, 16, 20, 24, 28, 31, 35, 39, 45, 51], size=290, extra=e)[0], strip.video(c, extra=e))
