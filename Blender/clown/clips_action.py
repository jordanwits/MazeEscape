"""The Clown in action: swing, flash, death.

python clips_action.py [swing flash death] [--fast]      writes cache/clips/<name>.npz, prints the checks, draws renders/anim_<name>.png (--fast: no picture) and with --video renders/anim_<name>.mp4

All three are one-shots. A capture gives trunk, shoulders, timing and life; feet, hips and the mallet's way are drawn by keys over it, because no capture has half-metre boots or a mallet that hits the floor.
Turns in degrees: pitch + = forward, yaw + = to his left, roll + = leaning to his left; keys are {frame: value}."""
import sys; import numpy as np, feet, hold, life, strip, motion as M
from motion import *
from scipy.interpolate import CubicHermiteSpline
from clips_gait import roll_through_zero
from chin import chin_up
SWING, SLAM, RUN, ORC = "X_Clown_RiggedModelFile_Heavy_Weapon_Swing", "X_Animations_Mutant_OverheadSlam", "A_Assets_Prefabs_Enemies_Carnival_Bomber_Animations_Running", "X_Mutant_Whiteclown_N_Hallin_Orc_Idle"
FLINCH, STUMBLE, KNEES = "X_Animations_Mutant_HitFlinch", "X_Animations_Mutant_HitStumble", "A_Assets_Prefabs_Enemies_Dungeon_Zombie_ZombieDeath2"

# ---------------------------------------------------------------- tools
def play(key, clock, f):
    """a capture on a clock {frame of the clip: frame of the capture}"""
    return take(key).sample(warp(clock, f))
def over(a, b, w, late=None):
    """from clip a into clip b, joint by joint in the world: late = {bone: frames it follows behind}; fingers go with their hand"""
    n = a.F; f = np.arange(n, dtype=float); m = a.copy(); H = None
    for i, b_ in enumerate(NAMES):
        k = next((q for q in (late or {}) if b_ == q or (q.endswith("Hand") and b_.startswith(q))), None); u = np.interp(f - (late[k] if k else 0), f, w); m.D[:, i] = mix(a.D[:, i], b.D[:, i], u)
    m.hips = a.hips + (b.hips - a.hips) * np.asarray(w)[:, None]; return clean(m)
def bridge(x, a, b, turns=False):
    """fills the frames between a and b (both stay) of a track with a spline that keeps the speed on either side"""
    x = np.array(x, float); k = np.r_[max(a - 3, 0):a + 1, b:min(b + 4, len(x))]; f = np.arange(a, b + 1)
    if turns: q = np.array([Ro.from_matrix(x[i]).as_quat() for i in k]); [q.__setitem__(i, q[i] * (-1 if q[i] @ q[i - 1] < 0 else 1)) for i in range(1, len(q))]; x[f] = Ro.from_quat(unit(CubicSpline(k, q, axis=0)(f))).as_matrix()
    else: x[f] = CubicSpline(k, x[k], axis=0)(f)
    return x
def air(m, side, keys, end=(0, 0, -2.2), start=(0, 0, .6)):
    """the foot's own way between two steps of m.feet: keys = {frame: (x, y, z, pitch, yaw)} of the ankle inside the gap; it leaves and arrives in place, with these speeds (m/s)"""
    q = m.feet[side]; k = sorted(keys); f = np.arange(m.F); up = ~q["down"]; a = max([i for i in f if not up[i] and i < k[0]], default=None) if (~up[:int(k[0])]).any() else None; b = next((i for i in f if not up[i] and i > k[-1]), None); T0, V = [], []
    P = np.concatenate([q["ankle"], q["pitch"][:, None], q["yaw"][:, None]], 1); kk = list(k); v = [np.array(keys[i], float) for i in k]
    if a is not None: kk = [a] + kk; v = [P[a]] + v
    if b is not None: kk = kk + [b]; v = v + [P[b]]
    kk = np.array(kk, float); v = np.array(v); s = PchipInterpolator(kk, v, axis=0).derivative()(kk); c = CubicSpline(kk, v, axis=0).derivative()(kk); s = .5 * s + .5 * c
    if a is not None: s[0, :3] = np.array(start) / FPS; s[0, 3:] = 0
    if b is not None: s[-1, :3] = np.array(end) / FPS; s[-1, 3] = min((P[b + 1, 3] - P[b, 3]) if b + 1 < m.F else 0, 0); s[-1, 4] = 0
    i = np.arange(int(kk[0]) + (a is not None), int(kk[-1]) + (b is None)); y = CubicHermiteSpline(kk, v, s, axis=0)(i); w = (i - kk[0]) / (kk[-1] - kk[0]); tq = (q["toe_pitch"][a] - q["pitch"][a] if a is not None else 0) * (1 - ss(w / .3))
    q["ankle"][i], q["pitch"][i], q["yaw"][i], q["toe_pitch"][i] = y[:, :3], y[:, 3], y[:, 4], y[:, 3] + tq; q["foot"][i] = feet.foot_turn(side, y[:, 4], y[:, 3]); q["toe"][i] = feet.foot_turn(side, y[:, 4], y[:, 3] + tq)
    lo = feet.lowest(side, q["foot"][i], q["toe"][i]) + q["ankle"][i, 2]; need = np.maximum(.02 * np.minimum(np.minimum(np.arange(1, len(i) + 1), np.arange(len(i), 0, -1)) / 3, 1) - lo, 0); q["ankle"][i, 2] += np.maximum(need, gsmooth(need, 1, False)); return m
def hand(side, to, palm):
    """turn of a hand whose fingers point along `to` and whose palm looks along `palm` (world directions, (3,) or per frame)"""
    g = 1 if side == "Left" else -1; x = unit(to) * g; z = -np.asarray(palm, float); z = unit(z - (z * x).sum(-1, keepdims=True) * x); return np.stack([x, np.cross(z, x), z], -1)
def pose_arm(m, side, wrist, to, palm, elbow, w, late=(0, 1, 2), of="Spine2", fingers=None):
    """the free arm goes into a pose and out again: wrist seen from its shoulder joint, fingers and palm as directions, elbow direction, all in the axes of the bone `of` (T-pose: x his left, y back, z up); w (F,) = how much, late = frames upper arm, forearm and hand answer"""
    q = m.copy(); C = m.D[:, IX[of]]; v = lambda a: np.einsum("fij,fj->fi", C, per(a, m.F, 3)); reach(q, side, m.head(side + "Arm") + v(wrist), hand(side, v(to), v(palm)), unit(v(elbow))); f = m.f
    for b, d in zip(("Arm", "ForeArm", "Hand"), late): m.set_local(side + b, mix(m.local(side + b), q.local(side + b), np.interp(f - d, f, w)))
    if fingers: hand_shape(q, side, fingers, .9); [m.set_local(b, mix(m.local(b), q.local(b), np.interp(f - late[2] - 1, f, w))) for b in NAMES if b.startswith(side + "Hand") and b[-1].isdigit()]
    return m
def keyed(keys, f, soft=True): return (spl if soft else curve)(keys, f)
def runs(n, at=9.0, rate=.45):
    """how he stands when the chase stops: the running capture at a landing of the left boot, slowly going on, over his posture"""
    c = take(RUN, True); m = c.copy(); wear(m, stance(1), curves(c)); m.hips += stance(1).hips[0] - m.hips.mean(0); m = m.sample(at + rate * np.minimum(np.arange(n), 14)); m.loop = False; m.speed = 0; return m

def landed(m, a, b, st=None):
    """the last frames become exactly the first frame of idle (a: starts to go there, b: is there)"""
    st = st or stance(m.F); w = ss((m.f - a) / (b - a)); q = m.copy()
    for i in range(len(NAMES)): m.D[:, i] = mix(q.D[:, i], st.D[:, i], w)
    m.hips = q.hips + (st.hips - q.hips) * w[:, None]; m.c = m.c + (st.c - m.c) * w[:, None]; m.Rm = mix(m.Rm, st.Rm, w); m.eyes = m.eyes + (st.eyes - m.eyes) * w[:, None]; m.jaw = m.jaw + (st.jaw - m.jaw) * w; return clean(m)
BAT = dict(head=(-.42, -.27, 1.92), along=(-.45, .57, .69), lie=(.51, -.47, .72))          # how the chase holds the mallet when the left boot has landed: middle of its head, handle, length of its head
HALF = np.diag((-1., -1., 1.))          # the other way round in the hand, as the chase has it (the head looks the same)

# ---------------------------------------------------------------- the elbow
def ease_elbow(m, side, a, b, acc=72.0, bend=46.0, room=-.012, stay=.25, tries=3, bodies=("trunk", "neck", "head", "thigh"), floor=None, roll=None):
    """turns the elbow about the line shoulder - wrist in the frames a..b until it neither jerks nor bends the wrist nor goes through him; hand, wrist and grip stay exactly where they are, outside a..b nothing changes.
    acc = m/s2 the elbow may have, bend = degrees of the wrist, room = metres the forearm may be inside the round bodies, stay = how dear every degree away from where it was is, floor = least height of the elbow, roll = most degrees the hand should be turned about its forearm. The turn is keyed every other frame, so it cannot rattle"""
    from scipy.optimize import minimize
    g = 1 if side == "Left" else -1; wr = m.head(side + "Hand"); Dh = m.D[:, IX[side + "Hand"]].copy(); e0 = elbow_of(m, side); u = unit(wr - m.head(side + "Arm")); p = unit(e0 - (e0 * u).sum(1, keepdims=True) * u); q = np.cross(u, p); fr = np.arange(max(a, 1), min(b, m.F - 2) + 1); kn = np.unique(np.r_[fr[0] - 1, np.arange(fr[0] + 1, fr[-1], 2), fr[-1] + 1]); n = len(kn) - 2; w = np.arange(max(fr[0] - 3, 0), min(fr[-1] + 4, m.F)); c = m.cut(w[0], w[-1]); wr_, Dh_ = wr[w], Dh[w]
    B = [(c.point(o, x)[:, None], c.point(o, y)[:, None], r) for name, o, x, y, r in hold.CAPS if name in bodies]; sp = CubicSpline(kn, np.eye(n + 2)[:, 1:-1])(fr)          # the turn per frame out of the keys
    def turn_(x): th = np.zeros((len(w), x.shape[1])); th[fr - w[0]] = sp @ x; return th
    def cost(x):          # x (n,k): k tries at once
        k = x.shape[1]; th = turn_(x); el = p[w][:, None] * np.cos(th)[..., None] + q[w][:, None] * np.sin(th)[..., None]; W_ = np.repeat(wr_[:, None], k, 1); _, mid, end, _, D2 = M.bow(c, side, W_, el); ac = np.linalg.norm(mid[2:] - 2 * mid[1:-1] + mid[:-2], axis=-1) * FPS ** 2; be, _, _, tw = hold._wrist(D2, np.repeat(Dh_[:, None], k, 1), g); o = (np.maximum(ac - acc, 0) ** 2).sum(0) / 60 + (np.maximum(be - bend, 0) ** 2).sum(0) / 4 + stay * (np.diff(th, 2, axis=0) ** 2).sum(0) * 300 + stay * (th ** 2).sum(0); en = end + unit(end - mid) * .08
        for x0, y0, r in B: d = feet.seg_dist(mid, en, x0, y0)[0] - r - .05; o += (np.maximum(room - d, 0) ** 2).sum(0) * 2e5
        if roll is not None: o += (np.maximum(np.abs(tw) - roll, 0) ** 2).sum(0) / 8
        return o if floor is None else o + (np.maximum(floor - mid[..., 2], 0) ** 2).sum(0) * 2e5
    def both(x): v = cost(np.concatenate([x[:, None], x[:, None] + 1e-4 * np.eye(n)], 1)); return v[0], (v[1:] - v[0]) / 1e-4
    r = min((minimize(both, np.full(n, k), jac=True, method="L-BFGS-B", bounds=[(-2.2, 2.2)] * n, options=dict(maxiter=80)) for k in (0, .5, -.5)[:tries]), key=lambda r: r.fun)
    th = np.zeros(m.F); th[w] = turn_(r.x[:, None])[:, 0]; reach(m, side, wr, Dh, p * np.cos(th)[:, None] + q * np.sin(th)[:, None])
    if side in getattr(m, "grip", {}): m.grip[side]["bend"] = hold._wrist(m.D[:, IX[side + "ForeArm"]], m.D[:, IX[side + "Hand"]], g)[0]
    m.notes.setdefault("elbow_turned", []).append([side, int(a), int(b), round(float(np.degrees(np.abs(th).max())))]); return m

# ---------------------------------------------------------------- the swing
def swing():
    """Chase stops, he throws the mallet back and low, stands on one leg with the left boot in the air and looks at the prey over his shoulder (.60 to .93 s: the tell), stamps, and brings it over and down.
    Contact at frame 39 with the mallet's head 1.5 m ahead, floor at frame 41. He hangs on it, looks up, tugs once and it does not come, hauls it home, throws it on his shoulder and laughs at what he did"""
    n = 118; f = np.arange(n, dtype=float); st = stance(n); st.loop = False
    blow = play(SWING, {0: 4, 5: 8, 10: 12, 19: 19.5, 28: 24.5, 32: 29.5, 36: 35, 39: 39, 42: 41.5, 60: 42, 117: 42}, f); slam = play(SLAM, {0: 38, 36: 38, 41: 46.5, 45: 50.5, 50: 54, 58: 58, 66: 62.5, 74: 71, 82: 86, 92: 106, 102: 124, 117: 139}, f)
    for b, k in (("Hips", .8), ("Spine", .5), ("Spine1", .5), ("Spine2", .5)): slam.set_local(b, part(slam.local(b), k))          # the slam's back folds past the horizontal: less of it, or his face is gone
    m = over(blow, slam, ss((f - 38) / 6), dict(Head=0)); m = over(runs(n), m, ss((f + 1) / 11), dict(Spine=.4, Spine1=.8, Spine2=1.2, Neck=1.5, Head=2)); m.name = "swing"; m.loop = False; m.speed = 0
    # out of the slam into the stance, breathing
    o = play(ORC, {0: 0, 117: 117}, f); q = st.copy(); wear(q, stance(1), curves(o, at=117)); m = over(m, q, ss((f - 76) / 24), dict(Spine=1, Spine1=2, Spine2=3, Neck=3, Head=2))
    m.turn("Hips", R(Z, curve({0: 0, 18: 12, 25: 10, 28: 5, 34: 0, 117: 0}, f)))          # not quite as far round as the capture, so that his face comes round to the prey; one more inch of coil just before he goes
    lean = lambda b, k, d: m.turn(b, R(X, k * keyed({0: 0, 18: 0, 24: 3, 28: -5, 33: 0, 41: 0, 53: 0, 57: -7, 60.5: 4, 64: 3, 71: -7, 79: 6, 85: -5, 92: 2, 99: 0, 117: 0}, f - d)))          # the two heaves and the hup go through the back from below
    lean("Spine", .9, 0); lean("Spine1", .9, .7); lean("Spine2", .7, 1.4)
    ha = sum(g * np.exp(-((f - c) / 1.5) ** 2) for c, g in ((96, .7), (100.5, 1), (105, .9), (110, .5)))          # the chuckle: four puffs
    pa = sum(g * np.exp(-((f - c) / np.where(f < c, 1.5, 2.3)) ** 2) for c, g in ((46.6, .8), (51.8, 1), (62.6, .9), (67, .6)))          # out of breath over it: in fast, out slowly, never twice the same
    m.turn("Spine1", R(X, 3 * ha - 4 * pa)); m.turn("Spine2", R(X, 3 * delay(ha, .7, False, 0) - 4 * delay(pa, .7, False, 0)))
    aim(m, keyed({0: 10, 10: 8, 18: 2, 24: 0, 29: 4, 36: 16, 41: 26, 45: 34, 52: 12, 57: 30, 62: 34, 68: 14, 76: 18, 85: 8, 93: 14, 100: 4, 108: 6, 117: 8}, f) - 5 * delay(ha, 1, False, 0), keyed({0: 0, 10: -26, 18: -44, 24: -38, 29: -34, 36: -10, 41: 0, 52: 4, 57: -5, 62: -6, 70: 2, 80: -8, 90: -12, 97: -4, 106: 6, 117: 5}, f), keyed({0: 4, 12: 2, 19: -6, 24: 10, 29: 9, 36: 8, 41: 6, 47: 2, 53: 15, 58.5: -12, 63: 4, 72: -7, 84: 8, 97: 16, 107: 10, 117: 14}, f), sigma=5, life=.55)
    m.turn("LeftShoulder", R(Y, -8 * ha - 8 * delay(pa, .4, False, 0))); m.turn("RightShoulder", R(Y, 7 * delay(ha, .5, False, 0) + 7 * delay(pa, 1, False, 0)))
    show = curve({0: 0, 87: 0, 97.5: 1, 104: .9, 115: 0, 117: 0}, f); pose_arm(m, "Left", (.40, -.26, -.10), (.75, -.60, .10), (-.1, -.35, 1), (.3, .5, -.9), show, (0, 1, 2.5), fingers=OPEN)          # look what I did: the freed left hand
    m = over(m, st, ss((f - 97) / 18), dict(Head=1)); chin_up(m, .022)          # the collar needs its room
    m.hips = keyed({0: (.02, -.04, 1.13), 8: (-.05, .10, 1.09), 15: (-.11, .215, 1.135), 19: (-.115, .24, 1.115), 22: (-.112, .235, 1.135), 27: (-.105, .25, 1.065), 30: (-.085, .15, 1.075), 33: (-.05, -.02, 1.04), 37: (-.02, -.19, .97), 41: (.0, -.285, .92), 45: (.0, -.30, .855), 50: (.026, -.285, .875), 53: (.018, -.265, .885), 57: (-.032, -.19, .92), 61: (-.004, -.23, .90), 64: (.018, -.215, .885), 71: (-.05, -.03, .95), 77: (-.06, .075, 1.05), 80: (-.05, .075, 1.06), 86: (.02, .03, 1.19), 91: (.05, .02, 1.20), 94: (.06, .02, 1.175), 100: (.066, .012, 1.21), 117: tuple(stance(1).hips[0])}, f); m.hips[:, 2] += .012 * ha + .012 * delay(pa, .5, False, 0)
    # boots
    kn = feet.knees_out(m); kn = {s: np.clip(kn[s], 4, 26) for s in kn}; kn["Left"] = kn["Left"] + curve({0: 0, 30: 0, 38: 14, 70: 14, 80: 0, 117: 0}, f); kn = {s: kn[s] + (STAND_KNEE[s] - kn[s]) * ss((f - 88) / 16) for s in kn}
    feet.lay(m, dict(Left=[dict(n0=0, nd=6, x=.13, y=-.24, yaw=-14, pitch={0: 0, 3: 0, 6: -16}), dict(n0=33, nd=40, x=.21, y=-.66, yaw=-12, pitch={33: 15, 34: 5, 35: 0, 55: 0, 57: 5, 60: 0, 65: 0, 70: 15, 73: 20}), dict(n0=82, nd=35, x=STAND_XY["Left"][0], y=STAND_XY["Left"][1], yaw=STAND_YAW["Left"], pitch={82: -10, 85: 0, 117: 0})],
        Right=[dict(n0=0, nd=87, x=-.15, y=.33, yaw=-30, pitch={0: -14, 7: 0, 29: 0, 35: -16, 41: -40, 47: -36, 55: -24, 66: 0, 80: 0, 87: -24}), dict(n0=94, nd=23, x=STAND_XY["Right"][0], y=STAND_XY["Right"][1], yaw=STAND_YAW["Right"], pitch={94: 8, 97: 0, 117: 0})]), 0.0)
    air(m, "Left", {12: (.10, -.22, .48, 0, -34), 17: (.09, -.33, .67, 18, -42), 20: (.09, -.35, .66, 8, -42), 23: (.09, -.36, .71, 24, -42), 26: (.095, -.37, .705, 31, -40), 28: (.11, -.39, .645, 30, -35), 30: (.145, -.47, .50, 24, -25)}, end=(0, -.6, -2.7), start=(0, .3, 1.2))          # the stamp: it falls faster and faster and the floor stops it
    air(m, "Left", {77: (.20, -.38, .32, 12, -8)}, end=(0, .5, -1.0)); air(m, "Right", {90: (-.21, .20, .29, -4, -8)}, end=(0, -.3, -1.0))
    feet.settle(m, kn); mallet_swing(m, f, ha); m.jaw = curve({0: 4, 18: 3, 26: 7, 34: 9, 39: 13, 45: 9, 54: 4, 57: 7, 62: 3, 80: 4, 92: 4, 97: 10, 108: 9, 117: 3}, f) + 4 * ha + 5 * delay(pa, 1.8, False, 0)
    return landed(eyes_on(m, prey=(0, -2.6, 1.6)), 106, 116, st)
def mallet_swing(m, f, ha, calm=1.0):
    """his own way of the mallet: thrown back past the right shoulder, low behind him as captured, the blow frame by frame, dragged home, up on the right side and on to the shoulder"""
    w = m.copy(); hold.between(w); c, Rm = w.c.copy(), w.Rm.copy(); Rm = Rm @ HALF; h0, a0 = np.array(BAT["head"]), unit(BAT["along"])
    # thrown back and the blow: where the middle of the mallet's head goes and where the left fist pulls it, frame by frame; the hands slide together on the way down
    H0 = {0: h0, 3: (-.50, .16, 1.80), 6: (-.42, .72, 1.46), 9: (-.17, .94, 1.06)}; L0 = {0: h0 - a0 * (hold.HEAD_Z - hold.UL), 3: (-.33, -.36, 1.49), 6: (-.47, .10, 1.35), 9: (-.48, .43, 1.15)}
    H1 = {33: (-.10, .44, 1.60), 34: (-.30, .30, 1.74), 35: (-.46, .02, 1.87), 36: (-.55, -.40, 1.92), 37: (-.52, -.86, 1.87), 38: (-.40, -1.28, 1.66), 39: (-.26, -1.52, 1.27), 40: (-.18, -1.57, .80), 41: (-.15, -1.50, .36)}
    L1 = {33: (-.46, -.12, 1.66), 34: (-.47, -.32, 1.60), 35: (-.41, -.48, 1.50), 36: (-.32, -.59, 1.39), 37: (-.24, -.68, 1.29), 38: (-.17, -.76, 1.19), 39: (-.13, -.82, 1.06), 40: (-.11, -.86, .90), 41: (-.11, -.87, .74)}
    far = {k: hold.HEAD_Z - np.linalg.norm(np.subtract(H1[k], L1[k])) for k in H1}; ul = curve({0: -.195, 30: -.195, **{k: min(v, -.195) for k, v in far.items()}, 53: -.31, 58: -.365, 90: -.395, 117: -.395}, f); ur = np.minimum(curve({0: .115, 31: .115, 38: -.18, 41: -.20, 53: -.19, 58: -.25, 80: -.25, 90: -.30, 117: -.30}, f), .118)
    def put(H, A, X_, soft=False):
        k = np.arange(min(H), max(H) + 1); g = (lambda q: spl(q, k)) if soft else (lambda q: curve(q, k)); a = unit(g(A)); Rm[k] = hold.turn_of(a, g(X_)); c[k] = g(H) - a * hold.HEAD_Z
    line = lambda H, L: {k: unit(np.subtract(H[k], L[k])) for k in H}
    put(H0, line(H0, L0), {0: BAT["lie"], 3: (.55, -.33, .77), 6: (.64, -.20, .72), 9: (.70, -.42, .58)}, True)
    put(H1, line(H1, L1), {33: (.55, -.55, -.60), 34: (.65, -.20, -.72), 35: (.75, .25, -.55), 36: (.60, .75, -.20), 37: (.30, .80, .45), 38: (0, .60, .80), 39: (-.05, .25, .95), 40: (-.05, 0, 1), 41: (0, -.4, .92)}, True)
    # from the floor home, by the right fist: where it is, where the handle points
    F_ = {41: np.array((-.116, -.972, .663)), 42: (-.117, -.968, .550), 43: (-.117, -.955, .505), 44: (-.115, -.95, .505), 46: (-.11, -.94, .525), 49: (-.108, -.92, .55), 53: (-.10, -.88, .59), 57: (-.10, -.81, .69), 61: (-.10, -.86, .60), 64: (-.11, -.84, .62), 68: (-.13, -.72, .75), 71: (-.15, -.60, .87), 74: (-.18, -.52, .97), 77: (-.20, -.50, 1.05), 80: (-.21, -.49, 1.12), 84: (-.19, -.47, 1.24), 88: (-.15, -.44, 1.37), 92: (-.105, -.41, 1.46)}
    A = {**{k: np.subtract((-.15, -1.50, .355), F_[k]) for k in (41, 42, 43, 44, 46, 49)}, 53: (-.05, -.93, -.36), 57: (-.05, -.86, -.50), 61: (-.05, -.93, -.36), 64: (-.05, -.92, -.40), 68: (-.10, -.80, -.60), 71: (-.17, -.67, -.72), 74: (-.30, -.62, -.70), 77: (-.52, -.68, -.40), 80: (-.66, -.66, .02), 84: (-.70, -.38, .55), 88: (-.62, .06, .80), 92: (-.36, .48, .80)}
    X_ = {41: (0, -.4, .92), 46: (0, -.25, .96), 53: (0, -.35, .92), 64: (.0, -.4, .92), 71: (-.03, -.70, .70), 75: (.05, -.62, .76), 80: (.40, -.45, .78), 84: (.66, -.42, .56), 88: (.85, -.25, .38), 92: (.95, -.05, .15)}
    H = {k: np.array(F_[k]) + unit(A[k]) * (hold.HEAD_Z - ur[k]) for k in F_}; put(H, A, X_)
    s = m.copy(); hold.on_shoulder(s, late=2, bounce=hold.hops(f / FPS, 95.5 / FPS, .018) + .006 * delay(ha, 2, False, 0), turn=9 * curve({0: 1, 98: 1, 108: .7, 117: 0}, f)); c[96:], Rm[96:] = s.c[96:], s.Rm[96:]
    for a, b in ((9, 12), (28, 33), (90, 96)): c, Rm = bridge(c, a, b), bridge(Rm, a, b, True)
    lh = curve({0: 1, 87.5: 1, 95: 0, 117: 0}, f); m.mallet(c, Rm, ur, ul, lh, 1.0); lo = hold.low_of(m); on = ss((f - 40) / 1) * (1 - ss((f - 70) / 5)); m.c[:, 2] -= lo * on; m.c[:, 2] += hold.hops(f / FPS, 41 / FPS, .07, .42); m.c[:, 2] += np.maximum(-hold.low_of(m), 0)
    E = {s: hold._pole(m, s, None) for s in ("Left", "Right")}; own = gsmooth(elbow_of(m, "Left"), 1.5, False); k = (ss((f - 9) / 4) * (1 - ss((f - 38) / 4)))[:, None]; E["Left"] = unit(E["Left"] * (1 - k) + own * k)          # in the blow the left elbow goes where the capture has it
    low = curve({0: 0, 37: 0, 42: 1, 68: 1, 76: 0, 117: 0}, f)[:, None]; E["Left"] = unit(E["Left"] * (1 - low) + np.array((1, .15, .25)) * low)          # bent over the mallet his left elbow stands out over the knee
    hold.grip(m, elbow=E, calm=calm, avoid=("trunk", "neck", "thigh"), slack={s: 18 * ss((f - 60) / 6) * (1 - ss((f - 80) / 5)) for s in E}); hold.arms_free(m); ease_elbow(m, "Left", 24, 72); ease_elbow(m, "Right", 22, 72); live_fingers(m, "Left"); return m

# ---------------------------------------------------------------- the flash
def flash():
    """The flashbang goes off in his face. The head snaps away to his left before anything else moves, the left forearm flies up over the eyes; Hit Flinch throws chest and hips back, the right boot catches him (f10).
    The mallet slides off the shoulder, falls behind his right side and thumps on the floor (f12), hops once; then he folds over, steps forward again (f22) and is walking blind: last frame = first frame of stagger, left boot in the air (cache/clips/stagger.npz: build it before this one)"""
    n = 31; f = np.arange(n, dtype=float); t = f / FPS; g = load("stagger"); end = g.sample(np.arange(n) - (n - 1.0)); end.loop = False; st = stance(n); st.loop = False
    clock = {0: 7, 2: 10, 6: 14.5, 10: 20, 14: 26, 22: 36, 30: 48}; body = play(FLINCH, clock, f); face = play(FLINCH, {0: 16, 2: 18, 4: 21, 7: 25, 12: 29, 18: 36, 30: 48}, f); fold = play(STUMBLE, {0: 8, 2: 10.5, 5: 14.5, 8: 18.5, 14: 25, 19: 33, 25: 38, 30: 42}, f)
    D = on_top(curves(body, at=0), curves(fold, at=0), {None: .55, "Hips": .3, "Neck": 0, "Head": 0}); q = curves(face, at=0); D["Neck"], D["Head"] = part(q["Neck"], .5), part(q["Head"], .5); m = st.copy(); wear(m, st, D); m.name = "flash"; m.loop = False; m.speed = 0
    m.turn("Hips", R(Z, curve({0: 0, 9: -16, 14: -18, 24: 0, 30: 0}, f))); m.turn("Spine1", R(X, curve({0: 0, 3: -4, 9: -12, 14: -4, 22: 8, 30: 0}, f)))          # the chest opens to his right, after the mallet
    m = over(m, end, ss((f - 15) / 14), dict(Spine=.5, Spine1=1, Spine2=1.5)); m.set_local("Head", m.local("Head"))
    e = angles(end.D[:, IX["Head"]])[-1]; aim(m, curve({0: 8, 3: -10, 7: -16, 12: 2, 18: 30, 24: 26, 30: e[0]}, f), curve({0: 5, 1: 9, 4: 42, 9: 46, 14: 34, 22: 14, 30: e[1]}, f), curve({0: 14, 4: 20, 10: 24, 17: 6, 24: 12, 30: e[2]}, f), sigma=3, life=.5); chin_up(m, .030)
    m.hips = curve({0: tuple(st.hips[0]), 3: (.05, .035, 1.185), 8: (-.015, .185, 1.165), 11: (-.05, .245, 1.115), 15: (-.065, .215, 1.09), 22: (-.055, .09, 1.105), 30: tuple(end.hips[-1])}, f)
    # boots
    r = end.heads()[-1, IX["RightFoot"]]; l = end.heads()[-1, IX["LeftFoot"]]; fy = {s: foot_yaw(end.D[-1, IX[s + "Foot"]][None])[0] for s in ("Left", "Right")}; lp = feet_pitch(end, "Left")
    feet.lay(m, dict(Left=[dict(n0=0, nd=24, x=STAND_XY["Left"][0], y=STAND_XY["Left"][1], yaw=STAND_YAW["Left"], pitch={0: 0, 5: 0, 10: 12, 14: 7, 17: 0, 20: 0, 24: -26})],
        Right=[dict(n0=0, nd=3, x=STAND_XY["Right"][0], y=STAND_XY["Right"][1], yaw=STAND_YAW["Right"], pitch={0: 0, 3: -10}), dict(n0=10, nd=6, x=-.30, y=.37, yaw=-24, pitch={10: -16, 12: -4, 13: 0, 14: -6, 16: -24}), dict(n0=22, nd=9, x=r[0], y=r[1], yaw=fy["Right"], pitch={22: 10, 25: 0, 31: 0})]), 0.0)
    air(m, "Right", {6: (-.27, .25, .33, -14, -6)}, end=(0, .4, -1.6), start=(0, .6, 1.2)); air(m, "Right", {19: (-.21, .13, .32, -8, -4)}, end=(0, -.4, -1.4)); air(m, "Left", {27: (.19, -.03, .37, -14, fy["Left"]), 30: (*l, lp, fy["Left"])}, start=(0, -.2, .9))
    a = feet.knees_out(m); feet.settle(m, {s: np.clip(a[s], 4, 26) for s in a})
    # mallet: fist and middle of the head
    F_ = {0: hold.on_handle(st, hold.UR_CARRY)[0], 1: (-.10, -.39, 1.525), 3: (-.21, -.33, 1.58), 5: (-.32, -.22, 1.54), 8: (-.45, .03, 1.28), 10: (-.49, .13, 1.05), 12: (-.51, .17, .90), 15: (-.52, .16, .90), 21: (-.49, .0, .86), 30: hold.on_handle(end, -.36)[-1]}
    H = {0: hold.head_of(st)[0], 1: (-.265, .06, 2.055), 3: (-.475, .25, 1.965), 5: (-.58, .47, 1.76), 8: (-.75, .62, 1.05), 10: (-.80, .58, .58), 12: (-.86, .50, .22), 15: (-.87, .46, .22), 21: (-.85, .26, .21), 30: hold.head_of(end)[-1]}
    Fi = curve(F_, f); a = unit(curve({k: unit(np.subtract(H[k], F_[k])) for k in H}, f)); ur = curve({0: hold.UR_CARRY, 5: hold.UR_CARRY, 12: -.36, 30: -.36}, f); x = curve({0: st.Rm[0, :, 0], 5: (.93, .30, .05), 12: (.80, .45, -.2), 30: end.Rm[-1, :, 0]}, f)
    m.mallet(Fi - a * ur[:, None], hold.turn_of(a, x), ur, hold.UL, 0.0, 1.0); lo = hold.low_of(m); on = ss((f - 11) / 1.0) * (1 - ss((f - 24) / 6)); m.c[:, 2] -= lo * on; m.c[:, 2] += hold.hops(t, 12 / FPS, .05, .4) * (f < 30); m.c[:, 2] += np.maximum(-hold.low_of(m), 0)
    w = ss((f - 22) / 8); m.c += (end.c - m.c) * w[:, None]; m.Rm = mix(m.Rm, end.Rm, w); m.ur += (end.ur - m.ur) * w
    el = np.einsum("fij,fj->fi", m.D[:, IX["Spine2"]], unit(curve({0: hold.EASY["Right"], 4: (-.6, .1, -.8), 8: (-.6, .5, -.6), 12: (-.5, .8, -.3), 30: (-.5, .8, -.3)}, f)))
    hold.grip(m, elbow=dict(Right=el), slack=dict(Right=25 * ss((f - 1) / 3)), calm=.4)
    # the forearm over the eyes, then the hand
    q = m.copy(); Dh = m.D[:, IX["Head"]]; Dc = m.D[:, IX["Spine2"]]; v = lambda p, D=Dh: np.einsum("fij,j->fi", D, np.asarray(p, float)); w0 = m.head("LeftHand"); p1 = m.head("LeftArm") + v((.10, -.46, -.10), Dc); p2 = m.head("Head") + v((-.115, -.265, .105)); u = ss((f - .3) / 7)[:, None]; k = lambda d: ss((f - d) / 7)
    hang_ = elbow_of(m, "Left"); reach(q, "Left", (1 - u) ** 2 * w0 + 2 * u * (1 - u) * p1 + u * u * p2, mix(m.D[:, IX["LeftHand"]], hand("Left", v((-1, .35, .10)), v((0, .7, -.7))), k(1.5)), unit(hang_ * (1 - k(0)[:, None]) + unit(v((.75, -.40, -.50), Dc)) * k(0)[:, None])); back = ss((f - 17) / 12)          # straight up in front of him, not round over the top
    for b in ("Shoulder", "Arm", "ForeArm", "Hand"): m.set_local("Left" + b, mix(q.local("Left" + b), end.local("Left" + b), back))
    hand_shape(q, "Left", dict(Index=(30, 40, 20), Middle=(36, 44, 22), Ring=(42, 46, 24), Pinky=(46, 46, 24), Thumb=(8, 20, 14)), .5)
    for b in NAMES:
        if b.startswith("LeftHand") and b[-1].isdigit(): m.set_local(b, mix(mix(m.local(b), OPEN_HAND(m, b), bumpy(f, 1, 4, 10)), end.local(b), back))
    m.jaw = curve({0: 3, 4: 14, 12: 11, 20: 5, 30: end.jaw[-1]}, f); m.eyes = st.eyes + (end.eyes - st.eyes) * ss((f - 14) / 14)[:, None]; m.notes["contact_s"] = dict(mallet_on_floor=.40, Right=[.33, .73]); m.notes["foot_up_s"] = dict(Right=[.10, .53], Left=[.80]); m.notes["ends_on"] = "stagger frame 0"
    return landed(m, 25, 30, freeze(g, 0, n))
def bumpy(f, a, b, c): return ss((f - a) / (b - a)) * (1 - ss((f - b) / (c - b)))
def OPEN_HAND(m, b):
    q = m.copy(); hand_shape(q, "Left", OPEN, 1.0); return q.local(b)
def feet_pitch(m, side):
    """how far the boot points down at the end (+ = toes up, as in the step plans)"""
    d = m.D[-1, IX[side + "Foot"]] @ feet.foot_turn(side, 0.0, 0.0).reshape(3, 3).T @ (Y * -1); return np.degrees(np.arcsin(np.clip(d[2], -1, 1)))

# ---------------------------------------------------------------- death
def bone_legs(m, K, A, foot, toe):
    """legs that kneel, lie and kick: K, A = {side: (F,3)} where knee and ankle want to be; the bones keep their length (the knee is right in direction from the hip, the ankle in direction from the knee), thigh and shin share one hinge"""
    H = m.heads(); m.knees, m.leg_short = {}, {}
    for s, g in SIDES:
        h = H[:, IX[s + "UpLeg"]]; k = h + unit(K[s] - h) * M.THIGH[s]; a = k + unit(A[s] - k) * M.SHIN[s]; u, v = unit(k - h), unit(a - k); hinge = np.cross(u, v); w = np.linalg.norm(hinge, axis=1); own = m.D[:, IX[s + "UpLeg"]] @ (X * 1.0); own = unit(own - (own * u).sum(1, keepdims=True) * u); own *= np.sign((own * hinge).sum(1, keepdims=True) + 1e-9); q = ss((w - .03) / .15)[:, None]; hinge = unit(unit(hinge) * q + own * (1 - q))
        for bone, nxt, n in (("UpLeg", "Leg", u), ("Leg", "Foot", v)):
            i = IX[s + bone]; ax = unit(TH[IX[s + nxt]] - TH[i]); fw = unit(feet.KNEE_T[s] - (feet.KNEE_T[s] @ ax) * ax); B = np.stack([ax, fw, np.cross(ax, fw)], 1); f2 = unit(np.cross(hinge, n)); f2 = f2 * np.sign((f2 * unit(k - (h + a) / 2)).sum(1, keepdims=True) + 1e-9); m.D[:, i] = np.stack([n, f2, np.cross(n, f2)], 2) @ B.T
        m.D[:, IX[s + "Foot"]], m.D[:, IX[s + "ToeBase"]] = foot[s], toe[s]; m.leg_short[s] = 0 * w; m.knees[s] = 180 - np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1)))
    return m
_BT = {}
def boot_low(side, Df, Dt, Dl):
    """lowest point of the whole finished boot, shaft and laces' side included, against its ankle (F,), for turns of foot, toes and shin"""
    if side not in _BT:
        d = np.load(HERE + "/cache/boots_lo.npz"); co, W = d["co"].astype(float), d["W"].astype(float); k = co[:, 0] * (1 if side == "Left" else -1) > 0; w = [W[k][:, IX[side + b]][:, None] for b in ("Foot", "ToeBase", "Leg")]; q = sum(w); _BT[side] = co[k] - TH[IX[side + "Foot"]], co[k] - TH[IX[side + "ToeBase"]], [v / q for v in w]
    a, b, (wf, wt, wl) = _BT[side]; o = OFF[IX[side + "ToeBase"]]; return np.array([(wf * (a @ F_.T) + wt * (b @ T__.T + F_ @ o) + wl * (a @ L_.T))[:, 2].min() for F_, T__, L_ in zip(Df, Dt, Dl)])
def lay_boot(side, toe, up):
    """turn of a boot whose toes point along `toe` and whose shaft goes along `up` (world directions, (3,))"""
    d0 = M.sole(side)["dir"]; d = unit(toe); u = unit(np.asarray(up, float) - (np.asarray(up, float) @ d) * d); return np.stack([d, u, np.cross(d, u)], 1) @ np.stack([d0, Z, np.cross(d0, Z)], 1).T
def boot_down(side, out, plantar, rise=5.0, aside=0.0):
    """boot of a leg that lies or kneels, shin backwards: out = degrees the toes point outwards from straight down (90 = it lies on its inner side), plantar = degrees the foot is stretched, rise = how steeply the shin goes up to the ankle, aside = degrees the shin points outwards"""
    g = 1 if side == "Left" else -1; e, o, p, a = np.radians((rise, out, plantar, aside)); sh = np.array((g * np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e))); dn = np.array((g * np.sin(o), 0, -np.cos(o))); dn = unit(dn - (dn @ sh) * sh); return lay_boot(side, np.cos(p) * dn + np.sin(p) * sh, -np.cos(p) * sh + np.sin(p) * dn)
def at_least(z, lo, k=.02):
    """z, but not under lo, without a corner"""
    return lo + k * np.logaddexp(0, (np.asarray(z) - lo) / k)
def on_knees(m, K, w, rounds=8):
    """moves the hips as little as possible until both hip joints are a thigh's length from the knees K = {side: (F,3)} that stay on the floor; w (F,) = how much"""
    for _ in range(rounds):
        H = m.heads(); d = np.stack([H[:, IX[s + "UpLeg"]] - K[s] for s, _ in SIDES], 1); l = np.linalg.norm(d, axis=2); e = l - np.array([M.THIGH[s] for s, _ in SIDES]); J = d / l[..., None]; A = J @ T_(J) + 1e-3 * np.eye(2); m.hips -= (T_(J) @ np.linalg.solve(A, e[..., None]))[..., 0] * np.asarray(w)[:, None]
    return m
def death():
    """The last blow throws his chest back and the head after it; three big steps backwards, then the legs fold and he drops on both knees (f33), the half-metre boots flop over behind him. The mallet comes over his right side, thumps down in front of him (f35) and stands there upright: he hangs on it with both hands like on a staff, wheezes, sits up once more, looks the prey in the face
    and chuckles without a sound. Then the strength goes: the left hand slips off (f62 to 69), he sags to his left, the right hand takes the handle along and loses it (f66 to 73). The mallet tips over to his right, its head rolls the same way (f78), he on his chest beside it (f80), the boots fly up and slap down last, left (f85), right (f88). From f97 on nothing moves.
    ZombieDeath2 gives trunk, sway, arms, the fall and how he lies; way, legs and boots over the floor are ours"""
    n = 126; f = np.arange(n, dtype=float); st = stance(n); st.loop = False
    clock = {0: 5, 3: 9, 9: 15, 16: 19.5, 24: 24, 29: 28, 33: 32.5, 37: 36.5, 46: 42, 54: 46, 62: 50, 67: 54, 71: 58, 75: 61.9, 78: 65, 81: 68.2, 85: 73, 89: 78.3, 93: 82.8, 95: 84, 125: 84}; cap = play(KNEES, clock, f); cf = warp(clock, f)
    q = st.copy(); wear(q, st, curves(cap, at=0)); m = over(q, cap, ss((f - 14) / 16), dict(Head=1)); m.name = "death"; m.loop = False; m.speed = 0
    # trunk: hanging on the mallet, up once more, and on the floor a little further round on to his right side, so that nose and grin are free
    ha = sum(g * np.exp(-((f - c) / 1.5) ** 2) for c, g in ((54.5, .8), (58.5, 1), (63, .6))); wh = np.exp(-((f - 41) / np.where(f < 41, 2.2, 3.4)) ** 2)          # three puffs, no sound; before that one long wheeze
    kn = ss((f - 28) / 8) * (1 - ss((f - 62) / 10)); hang_ = curve({0: 0, 28: 0, 37: 1, 43: .95, 51: .12, 60: .10, 66: .35, 74: 0, 125: 0}, f)
    for b, y, k in (("Hips", 6, 6), ("Spine", 8, 8), ("Spine1", 8, 9), ("Spine2", 0, 6)): m.turn(b, R(Z, y * kn) @ R(X, k * hang_))
    m.turn("Spine1", R(X, -5 * ha - 6 * wh)); m.turn("Spine2", R(X, 6 * delay(ha, .7, False, 0) - 4 * delay(wh, 1, False, 0))); [m.turn(s + "Shoulder", R(Y, -g * (14 * delay(ha, .5 + .5 * (g < 0), False, 0) + 9 * delay(wh, .6, False, 0)))) for s, g in SIDES]
    ax = unit((m.D[-1, 0] @ Z) * (1, 1, 0)); m.turn("Hips", R(ax, LIE_ROLL * ss((f - 73) / 13)))
    # head
    h = m.copy(); aim(h, curve({0: 8, 3: 22, 9: -20, 16: -28, 24: -18, 33: 26, 36: 38, 42: 34, 47: 22, 52: -8, 58: -12, 63: -2, 68: 24, 74: 30, 125: 30}, f) - 8 * delay(ha, 1, False, 0), curve({0: 5, 9: 14, 20: 20, 33: 8, 42: 12, 47: 6, 52: 3, 58: 1, 65: 8, 125: 8}, f), curve({0: 14, 4: 19, 9: 15, 20: 12, 34: 12, 42: 14, 47: 4, 53: 12, 59: 17, 65: 22, 125: 22}, f), sigma=4, life=.5)
    w = 1 - ss((f - 66) / 9); [m.set_local(b, mix(m.local(b), h.local(b), w)) for b in ("Neck", "Head")]; chin_up(m, .026, frames=1 - ss((f - 72) / 8))
    # hips: backwards on the feet, then over the knees, then as captured
    K0 = dict(Left=np.array((.25, .30, KNEE_Z)), Right=np.array((-.30, .345, KNEE_Z))); own = curve({0: tuple(st.hips[0]), 4: (.05, .06, 1.17), 10: (.02, .24, 1.15), 17: (.0, .47, 1.10), 24: (-.02, .62, 1.00), 29: (-.01, .62, .78), 34: (.0, .58, .56), 125: (.0, .58, .56)}, f)
    fall = cap.hips + np.stack([.03 + .08 * ss((cf - 47) / 8) + .20 * ss((cf - 52) / 17), 1.05 + .17 * ss((cf - 60) / 12) + .05 * hang_ + curve({0: 0, 44: 0, 54: .05, 62: .11, 67: .10, 72: 0, 125: 0}, f), 0 * f], 1); w = ss((f - 25) / 9)[:, None]; m.hips = own * (1 - w) + fall * w; free = m.copy()          # free: legs as captured, for the fall
    kn_ = ss((f - 29) / 5) * (1 - ss((f - 73) / 6)); on_knees(m, {s: np.tile(K0[s], (n, 1)) for s in K0}, kn_); m.hips = soft_at(m.hips, ((32, 4, 1.2),))
    # on his feet: three steps back
    feet.lay(m, dict(Left=[dict(n0=0, nd=9, x=STAND_XY["Left"][0], y=STAND_XY["Left"][1], yaw=STAND_YAW["Left"], pitch={0: 0, 4: 0, 9: 16}), dict(n0=16, nd=109, x=.20, y=.74, yaw=-10, pitch={16: -20, 19: -4, 21: 0, 125: 0})],
        Right=[dict(n0=0, nd=2, x=STAND_XY["Right"][0], y=STAND_XY["Right"][1], yaw=STAND_YAW["Right"], pitch={0: 0, 2: -4}), dict(n0=9, nd=8, x=-.27, y=.47, yaw=14, pitch={9: -18, 12: -3, 14: 0, 17: 14}), dict(n0=23, nd=102, x=-.29, y=.90, yaw=16, pitch={23: -22, 26: -10, 125: -10})]), 0.0)
    air(m, "Right", {5: (-.26, .28, .31, -16, 10)}, end=(0, .5, -1.5), start=(0, 1.0, 1.0)); air(m, "Left", {12.5: (.21, .35, .33, -10, -9)}, end=(0, .5, -1.5), start=(0, 1.2, .9)); air(m, "Right", {20: (-.29, .70, .31, -10, 15)}, end=(0, .5, -1.6), start=(0, 1.0, .9))
    a = feet.knees_out(m); kd = {s: np.clip(a[s], 6, 26) for s in a}; z = m.hips.copy(); feet.settle(m, kd); w = ss((f - 23) / 5)[:, None]; m.hips = m.hips * (1 - w) + z * w; feet.solve_legs(m, kd); H = m.heads(); Kf = {s: H[:, IX[s + "Leg"]].copy() for s in a}; Af = {s: m.feet[s]["ankle"].copy() for s in a}
    # knees, ankles and boots from there on
    g1 = dict(Left=24, Right=26); AA = dict(Left={24: tuple(Af["Left"][24]), 28: (.20, .74, .34), 32: (.215, .76, .33), 35.5: (.225, .77, .17), 70: (.225, .77, .16), 125: (.225, .77, .16)}, Right={26: tuple(Af["Right"][26]), 30: (-.275, .84, .36), 34: (-.265, .81, .32), 38: (-.26, .81, .17), 70: (-.26, .81, .16), 125: (-.26, .81, .16)})
    KN = dict(Left=boot_down("Left", 66, 44), Right=boot_down("Right", 56, 48)); ft = lambda s, y, p, r=0: feet.foot_turn(s, y, p, r)[0]
    BB = dict(Left={24: ft("Left", -10, 0), 28: ft("Left", -8, -52), 32: ft("Left", -4, -112), 35.5: KN["Left"], 125: KN["Left"]}, Right={26: ft("Right", 16, -10), 30: ft("Right", 12, -60), 34: ft("Right", 6, -118), 38: KN["Right"], 125: KN["Right"]})
    H = free.heads(); K, A, Df, Dt = {}, {}, {}, {}; leave = dict(Left=(74, 7), Right=(75, 7)); flat = dict(Left=(81, 6), Right=(82.5, 7.5))
    for s, g in SIDES:
        j = {b: IX[s + b] for b in ("UpLeg", "Leg", "Foot", "ToeBase")}; w = ss((f - g1[s]) / 8)[:, None]; K[s] = Kf[s] * (1 - w) + K0[s] * w; on = f > g1[s]; A[s] = np.where(on[:, None], curve(AA[s], f), Af[s]); B = turns_through(BB[s], f); fo = m.feet[s]; Df[s] = np.where(on[:, None, None], B, fo["foot"]); Dt[s] = np.where(on[:, None, None], B, fo["toe"])
        # the fall: the captured leg, every joint at least its own thickness over the floor
        u = ss((f - leave[s][0]) / leave[s][1])[:, None]; Kc, Ac = H[:, j["Leg"]].copy(), H[:, j["Foot"]].copy(); w = ss((f - flat[s][0] + 2) / 7); Kc[:, 2] = at_least(Kc[:, 2] * (1 - w) + .05 * w, KNEE_Z - .012); Ac[:, 2] *= 1 - w; K[s] = K[s] * (1 - u) + Kc * u; A[s] = A[s] * (1 - u) + Ac * u
        C = free.D[:, j["Foot"]]; e = C[-1] @ M.sole(s)["dir"]; sh = unit((H[-1, j["Leg"]] - H[-1, j["Foot"]]) * (1, 1, 0)); L_ = lay_boot(s, e * (1, 1, 0), sh); C = mix(C, np.broadcast_to(L_, C.shape), ss((f - flat[s][0]) / flat[s][1])); Df[s] = mix(Df[s], C, u[:, 0]); Dt[s] = mix(Dt[s], C, u[:, 0])
    for q in (K, A): q.update({s: soft_at(q[s], ((83, 6, 1.1),)) for s in q})
    legs = (K, A, Df, Dt); m.down = {s: m.down[s] & (f <= g1[s]) for s in g1}; lie_down(m, f, legs, g1); return death_mallet(m, f, st, ha, wh, legs)
LIE_ROLL, KNEE_Z = 20.0, .155
def soft_at(x, at):
    """evens out a track round some moments: at = ((frame, frames to either side, sigma), ...)"""
    f = np.arange(len(x), dtype=float)
    for c, r, s in at: w = (1 - ss((np.abs(f - c) - r) / 3))[:, None]; x = x + (gsmooth(x, s, False) - x) * w
    return x
def soft_turns(m, bones, at, reach_, sigma):
    """the same for the turns of some bones, each against its parent"""
    w = 1 - ss((np.abs(m.f - at) - reach_) / 3)
    for b in bones: L = m.local(b); m.set_local(b, mix(L, smooth_turns(L, sigma, False), w))
    return m
_SK = {}
def skin_low(m, fr, parts=("belly", "chest")):
    """lowest point of the finished suit over his trunk for the frames fr"""
    if not _SK: d = np.load(HERE + "/cache/suit.npz"); W = d["W"][::9].astype(float); W /= W.sum(1, keepdims=True); own = W.argmax(1); [_SK.__setitem__(k, (d["co"][::9][q].astype(float), W[q])) for k, q in (("belly", np.isin(own, [IX["Hips"], IX["Spine"]])), ("chest", np.isin(own, [IX["Spine1"], IX["Spine2"]])))]
    return np.min([m.skin(*_SK[k], fr)[..., 2].min(1) for k in parts], 0)
def lie_down(m, f, legs, g1):
    """nothing of him under the floor: trunk, head; then knees and boots"""
    K, A, Df, Dt = legs; fr = np.arange(66, m.F); soft_turns(m, ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"), 79, 4, 1.2)
    for _ in range(2): lo = skin_low(m, fr); m.hips[66:, 2] += at_least(lo, .006, .012) - lo
    m.hips = soft_at(m.hips, ((79, 5, 1.4),))
    d = strip.dummy(); ix = d["ix"]; hd = ix["head"] | ix["nose"]; on = ss((f - 76) / 7); nk = np.zeros(m.F)          # the head comes down on its cheek: neck and head bend towards the floor until it lies
    for _ in range(4):
        S = m.skin(d["co"][hd], d["W"][hd], fr)[..., 2].min(1); hr = m.skin(d["co"][ix["hair"]], d["W"][ix["hair"]], fr)[..., 2].min(1); gap = np.minimum(S - .004, hr + .036); H = m.heads(); v = m.point("Head", TH[IX["Head"]] + (0, 0, .13)) - H[:, IX["Neck"]]; far = np.linalg.norm(v[:, :2], axis=1); ang = np.zeros(m.F); ang[66:] = np.degrees(np.arctan2(gap, far[66:])); ang = gsmooth(ang * on, 1.6, False)
        ax_ = unit(np.cross(v * (1, 1, 0), Z)) * -1; q = m.D[:, IX["Head"]].copy(); m.turn("Neck", about(ax_, .6 * ang)); m.turn("Head", about(ax_, .35 * ang)); nk += ang
    m.notes["neck_down"] = round(float(nk[-1]), 1); soft_turns(m, ("Neck", "Head"), 79, 4, 1.0)
    for _ in range(7):          # the ankle goes where the shin lets it, so what counts is where it has gone
        bone_legs(m, K, A, Df, Dt); H = m.heads()
        for s in K: lo = boot_low(s, Df[s], Dt[s], m.D[:, IX[s + "Leg"]]) + H[:, IX[s + "Foot"], 2]; need = np.where(f > g1[s], np.maximum(.003 - lo, 0), 0); A[s][:, 2] += np.maximum(need, gsmooth(need, 1.0, False) * (f > g1[s]))
    return bone_legs(m, K, A, Df, Dt)
def death_mallet(m, f, st, ha, wh, legs):
    """over the right side and down in front of him, a stick to hang on; then it goes round to his right with the last hand that holds it, falls and lies beside him"""
    n = m.F; m.jaw = curve({0: 3, 4: 13, 20: 10, 33: 12, 40: 9, 47: 5, 52: 3, 64: 4, 80: 10, 88: 6, 95: 6, 125: 6}, f) + 10 * ha + 3 * wh
    # in the air: right fist and middle of the mallet's head. On the floor: where the head stands, which way the handle goes from it (0 = to him, + = to his right) and how steep
    UR_ = -.285; L_ = hold.HEAD_Z - UR_; F_ = {20: (-.36, .20, 1.40), 25: (-.38, .16, 1.18), 29: (-.31, .06, .94)}; HH = {20: (-.70, .56, 1.94), 25: (-.66, -.02, 1.70), 29: (-.36, -.44, 1.08)}
    G = curve({33: (.07, -.55, 35, 38), 34: (.055, -.44, 45, 54), 35: (-.025, -.327, 55, 70), 36: (-.08, -.258, 62, 78), 43: (-.07, -.20, 70, 81), 52: (-.06, -.19, 72, 83), 62: (-.06, -.19, 74, 82), 65: (-.10, -.21, 77, 76), 68: (-.22, -.26, 78, 62), 70: (-.32, -.30, 78, 50), 72: (-.435, -.34, 77, 36), 74: (-.53, -.385, 76, 21), 76: (-.595, -.42, 75, 5), 78: (-.63, -.445, 74, -8), 84: (-.69, -.48, 74, -8), 90: (-.68, -.475, 74, -8), 125: (-.68, -.475, 74, -8)}, f); az, el = np.radians(G[:, 2]), np.radians(G[:, 3]); out = np.stack([-np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], 1); base = np.stack([G[:, 0], G[:, 1], np.full(n, hold.HEAD_R)], 1)
    for k, z in ((33, .32), (34, .16), (35, .02)): base[k, 2] += z
    for k in (33, 34, *range(35, 73)): F_[k] = tuple(base[k] + out[k] * L_); HH[k] = tuple(base[k])
    s = m.copy(); hold.on_shoulder(s, late=2, bounce=hold.hops(f / FPS, 3 / FPS, .03), turn=curve({0: 0, 3: 9, 8: 22, 14: 28, 125: 28}, f)); ur = curve({0: hold.UR_CARRY, 20: hold.UR_CARRY, 34: UR_, 125: UR_}, f); Fi = curve(F_, f); a = unit(curve({k: unit(np.subtract(HH[k], F_[k])) for k in F_}, f)); k = f > 71; Fi[k] = (base + out * L_)[k]; a[k] = -out[k]
    x = curve({20: (.9, .3, .2), 33: (.77, .64, 0), 125: (.77, .64, 0)}, f); w = ss((f - 33) / 3)[:, None]; x = x * (1 - w) + np.stack([np.cos(az), np.sin(az), 0 * f], 1) * w; c, Rm = Fi - a * ur[:, None], hold.turn_of(a, x); c[:11], Rm[:11] = s.c[:11], s.Rm[:11]; c, Rm = bridge(c, 10, 21), bridge(Rm, 10, 21, True)
    lh = curve({0: 0, 26: 0, 40: 1, 62: 1, 69: 0, 125: 0}, f); rh = curve({0: 1, 66: 1, 73: 0, 125: 0}, f); m.mallet(c, Rm, ur, -.395, lh, rh); lo = hold.low_of(m); on = ss((f - 34) / 1.5); m.c[:, 2] -= lo * on; m.c[:, 2] += hold.hops(f / FPS, 35.5 / FPS, .025, .4) + hold.hops(f / FPS, 78 / FPS, .02, .4); m.c[:, 2] += np.maximum(-hold.low_of(m), 0)
    for s_, g in SIDES: w = (ss((f - 4) / 4) * (1 - ss((f - 24) / 6)))[:, None]; reach(m, s_, m.head(s_ + "Hand"), elbow=unit(elbow_of(m, s_) * (1 - w) + np.array((-.1 * g, .75, -.65)) * w))          # true hinges for the captured arms; while they are flung out almost straight the elbow stays down and behind
    pose_arm(m, "Left", (.16, -.40, -.30), (-.25, -1, -.25), (-.45, .1, -1), (.95, .1, -.1), ss((f - 18) / 12) * (1 - ss((f - 67) / 9)), (0, .5, 1), fingers=OPEN)          # as he goes down the left hand comes round to the front and looks for the handle
    hold.grip(m, elbow=dict(Right=np.tile(unit(np.array((-1, -.2, .2))), (n, 1)), Left=np.tile(unit(np.array((.8, -.5, .3))), (n, 1))), slack=dict(Right=22 * ss((f - 20) / 6), Left=20 * ss((f - 24) / 6)), calm=2.0)
    # the arms land and lie: left hand on its palm, right one on its back, half open
    for s_, at, up, lo, palm in (("Left", 79, .0, .10, -Z), ("Right", 80, 1.0, .065, Z)):          # up = how far the lying elbow is turned off the floor
        w = ss((f - at) / 7); W = m.head(s_ + "Hand"); e = elbow_of(m, s_) + w[:, None] * (0, 0, up); H = m.heads(); u = H[-1, IX[s_ + "Hand"]] - H[-1, IX[s_ + "ForeArm"]]; W[:, 2] = np.where(f > 70, at_least(W[:, 2] * (1 - w) + (lo - .02) * w, lo, .01), W[:, 2]); D = mix(m.D[:, IX[s_ + "Hand"]], np.broadcast_to(hand(s_, unit(u * (1, 1, 0)), palm), (n, 3, 3)), w); reach(m, s_, W, D, e)
    ease_elbow(m, "Left", 18, 92, floor=.10, bend=44, roll=105); ease_elbow(m, "Right", 10, 92, floor=.10, bend=44, roll=105); roll_through_zero(m, "Left", 27, 40)
    # his eyes stay on the prey as long as he lives; then they drift to nowhere and stop
    eyes_on(m, prey=(0, -3.0, 1.6)); w = ss((f - 64) / 14)[:, None]; m.eyes = m.eyes * (1 - w) + np.array((5.0, -4.0)) * w; return m

ALL = dict(swing=swing, flash=flash, death=death)
def build(name, picture=True, video=False):
    m = ALL[name](); m.save(); life.check(m, planted=name != "death")
    if picture: print(strip.sheet(m, "s,f", frames=list(range(0, m.F, 3)), wrap=14, size=240, trail=5, zoom=(0, 1.1, 2.9), aspect=1.0))
    if video: print(strip.video(m, views="q,s", slow=1))
    return m
if __name__ == "__main__":
    for k in [a for a in sys.argv[1:] if not a.startswith("--")] or ALL: build(k, "--fast" not in sys.argv, "--video" in sys.argv)
