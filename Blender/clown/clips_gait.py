"""The Clown's gaits: patrol (2.2 m/s), chase (4.0 m/s), stagger (1.0 m/s, blind).

python clips_gait.py [patrol|chase|stagger ...] [--quiet] [--video] [--slow]
builds the clips into cache/clips/<name>.npz, checks them, compares them with the capture they come from (not with --quiet), draws renders/anim_<name>.png and the silhouettes renders/gait_<name>_black.png;
--video: renders/anim_<name>.mp4 at full rate, --slow: anim_<name>_slow.mp4, the clip at .6 of its rate as Unity plays it (between two keys the bones turn in their parents)."""
import sys, time
import numpy as np, cv2
import motion as M, strip, life, feet, hold
from motion import *
WALK, SKEL, BOMB, ZRUN, CWALK = "X_Player_Ch33_nonPBR_Walking", "A_Assets_Prefabs_Enemies_Dungeon_Skeleton_Animations_SkeletonWalk", "A_Assets_Prefabs_Enemies_Carnival_Bomber_Animations_Running", "A_Assets_Prefabs_Enemies_Dungeon_Zombie_ZombieRun", "C_walk"
thumps = lambda m, at, late=2: sum(hold.hops(m.t, (f + late) / FPS, h, loop=m.T if m.loop else None) for f, h in at)
def wave(m, **k): return curve({int(a[1:]): v for a, v in k.items()}, m.f, m.F)          # wave(m, f0=0, f12=1): a slow value through frames of a loop

def arm_signals(m, sd="Left"):
    """where a free arm is in its swing: S = -1 behind .. +1 in front of him, Q = the same a quarter earlier: + while the hand travels forwards"""
    y = -m.head(sd + "Hand")[:, 1] + m.head(sd + "Arm")[:, 1]; y = gsmooth(y, 1.0, m.loop); S = y - (y.max() + y.min()) / 2; S = S / np.abs(S).max(); q = np.gradient(np.r_[S[-3:], S, S[:3]])[3:-3]; q = gsmooth(q, 1.0, m.loop); return S, q / np.abs(q).max()
def ride_high(m, plan, speed, drop, share=.7, soft=2.5, knee=None, reach=.985):
    """boots, then the hips: they follow the legs' own ceiling (up over the standing boot, down between the steps) by `share`, `drop` (F,) metres under it, then the legs"""
    kn = feet.knees_out(m); kn = {s: kn[s] + (knee or {}).get(s, 0) for s in kn}; feet.lay(m, plan, speed); c = gsmooth(feet.ceiling(m, reach), soft, m.loop); m.hips[:, 2] = c.mean() + share * (c - c.mean()) - np.broadcast_to(drop, m.F); return feet.settle(m, kn, reach)

def knees_up(m, steps):
    """raises the captured leg itself in the air, before the boots are laid: steps = [(side, frame of the highest knee, frames before, frames after, degrees of the thigh, degrees the shin hangs back again), ...]. The foot's way then has the shape of a lifted knee and not of a lifted boot"""
    for sd, f, a, b, th, sh in steps:
        d = (m.f - f + m.F / 2) % m.F - m.F / 2; w = np.where(d < 0, ss(1 + d / a), ss(1 - d / b)); m.turn(sd + "UpLeg", R(X, -th * w)); d = d + 2.5; w2 = np.where(d < 0, ss(1 + d / (a - 1.5)), ss(1 - d / b)); m.turn(sd + "Leg", R(X, sh * w2))
    return m
def bump(m, f, a, b):
    """0 .. 1 at frame f .. 0, over a frames before and b after (loop)"""
    d = (m.f - f + m.F / 2) % m.F - m.F / 2; return np.where(d < 0, ss(1 + d / a), ss(1 - d / b))

def darts(m, fix, soft=.35):
    """living eyes: he does not stare at one point of the prey, he reads it, face, hands, feet. fix = {frame: (yaw, down)} degrees on top of where he looks; from one to the next he jumps within a frame and then stays"""
    k = sorted(fix); i = np.searchsorted(k, m.f, side="right") - 1; g = np.array([fix[a] for a in k], float)[i]; m.eyes = np.clip(m.eyes + gsmooth(g, soft, m.loop), -15, 15); return m
def landings(m, at, sink=3.5, up=3.0, down=6.0):
    """0 .. w .. 0 for every touch-down (frame, weight): the moment the body's weight arrives, `sink` frames after the boot"""
    return sum(w * bump(m, f + sink, up, down) for f, w in at)
def begin(m, k):
    """the loop starts k frames later in its round; the contact phases go along"""
    c = m.notes.get("contact"); m = m.shift(k)
    if c: m.notes["contact"] = {s: [[round((a - k / m.F) % 1, 4) for a in q] for q in v] for s, v in c.items()}
    return m
def steps(m, **more):
    """what the exporter needs (RIG.md, ClownClips.json): steps = phases at which a boot touches the floor, in order; steps_by = the same per boot"""
    by = {s: sorted(round(q[0], 4) for q in v) for s, v in m.notes["contact"].items()}; m.notes.update(steps=sorted(sum(by.values(), [])), steps_by=by, **more); return m
def calmed(m, s=1.1):
    """takes the last shiver out of the mallet, seen from the chest, so that it stays clean when Unity plays the clip slowly"""
    C = m.D[:, IX["Spine2"]]; J = m.head("Spine2"); c = gsmooth(np.einsum("fji,fj->fi", C, m.c - J), s, m.loop); m.Rm = C @ M.smooth_turns(M.T_(C) @ m.Rm, s, m.loop); m.c = J + np.einsum("fij,fj->fi", C, c); return m

def patrol():
    """2.2 m/s, two strides. A circus strut that has turned into stalking: in the first stride the knees fly up, he rises on the ball of the standing boot, leans back and throws the long boot out, it slaps down;
    in the second one he sinks a little, turns the left shoulder to the corridor, cocks the head and listens, and the hand that has just been swinging is held up beside his face. Walk capture underneath, a share of the skeleton's prowl in the second stride"""
    F = 52; down = [(6, 19), (33, 45)]; c = strides(WALK, (7.1, 22.0), F, down); s = strides(SKEL, (9.1, 26.6), F, down)
    second = wave(c, f0=.35, f6=0, f20=0, f31=.9, f36=1, f45=1); first = 1 - second; m = c.copy(); m.name = "patrol"; m.notes["source"] = WALK
    k = {"Hips": 1.15, "Spine": 1.3, "Spine1": 1.35, "Spine2": 1.35, "LeftShoulder": 1.25}; D = together((curves(c), 1), (curves(s), .40 * second)); wear(m, stance(1), {b: part(v, k.get(b, 1.0)) for b, v in D.items()})
    # how he carries himself: belly first, back round, neck out like a vulture
    m.turn("Spine", turn3(-15, 0, 0)); m.turn("Spine1", turn3(9, 0, 0)); m.turn("Spine2", turn3(14, 0, 0)); m.turn("Neck", turn3(16, 0, 0)); m.hips[:, 1] -= .055; h = c.hips - c.hips.mean(0); m.hips[:, 0] += .35 * h[:, 0]
    # knees up: he leans back against the lifted leg and drops forward onto the boot
    knees_up(m, [("Left", -.5, 8, 7, 60, 35), ("Right", 12.5, 8, 7, 55, 31), ("Left", 27.5, 7, 6.5, 34, 20), ("Right", 39.5, 7, 6.5, 28, 14)])
    plan = dict(Left=[dict(n0=6, nd=14, land=(0, .7, -.5), x=.13, y=-.56, yaw=-3, lift=.03, strike=34, toes=14, slap=.12, heel_off=.36, push=1.1), dict(n0=33, nd=14, land=(0, .7, -.5), x=.145, y=-.54, yaw=-6, lift=.03, strike=15, toes=4, heel_off=.5)],
                Right=[dict(n0=19, nd=14, land=(0, .7, -.5), x=-.13, y=-.56, yaw=2, lift=.03, strike=32, toes=12, slap=.12, heel_off=.45, push=1.3), dict(n0=45, nd=14, land=(0, .7, -.5), x=-.145, y=-.53, yaw=6, lift=.02, strike=12, toes=3, heel_off=.36, push=1.1)])
    ride_high(m, plan, 2.2, .008 + .045 * second, share=1.0, soft=1.8, knee=dict(Left=10, Right=10))
    up = bump(m, 1.5, 6, 6) + .9 * bump(m, 14.5, 6, 6) + .45 * bump(m, 28.5, 6, 6) + .4 * bump(m, 40.5, 6, 6); up = up - up.mean(); sd_ = bump(m, 1.5, 7, 7) - .9 * bump(m, 14.5, 7, 7) + .6 * bump(m, 28.5, 7, 7) - .5 * bump(m, 40.5, 7, 7); m.turn("Spine", turn3(-9 * up, 0, -5.5 * sd_)); m.turn("Spine1", turn3(0, 0, -2.5 * delay(sd_, 1.5, True))); m.turn("Spine2", turn3(-6 * delay(up, 1.5, True), 0, 0))
    look = wave(m, f0=.25, f8=0, f22=0, f32=1, f43=.9)
    aim(m, 8 - 3 * look + 5 * delay(up, 3, True), 3 + 24 * look, 6 + 11 * delay(look, 2, True), life=1.3)
    # the free arm: thrown wide in the first stride, in the second one held up beside his face
    amp(m, ("LeftArm",), 1.5 - .5 * second); amp(m, ("LeftForeArm",), 1.2 - .4 * second); S, Q = arm_signals(m); hark = bump(m, 42, 10, 9)
    swing_arm(m, "Left", ahead=-10 + 6 * hark, out=18 - 9 * S + 24 * hark, bend=8 + 72 * hark, twist=-30 * hark); offs(m, "LeftHand", Y, 12 - 24 * delay(Q, 1, True) * first - 6 * hark); lag(m, "LeftHand", 1.0)
    hold.on_shoulder(m, late=2, turn=4, bounce=thumps(m, ((6, .014), (19, .026), (33, .010), (45, .020)))); calmed(m); hold.grip(m); hold.arms_free(m); live_fingers(m, "Left", open_=4, k=16)
    slap = landings(m, ((6, 1), (19, .8), (33, .4), (45, .5)), 2.5, 2.5, 5); m.jaw = 2.2 + 2.6 * slap + 2.4 * delay(look, 4, True)          # the slap of the boot shakes the jaw; who listens opens the mouth
    ey = wave(m, f0=0, f17=0, f26=1, f40=1); eyes_on(m, prey=np.stack([2.8 * ey, -4 + 1.2 * ey, 1.6 + 0 * ey], 1)); darts(m, {0: (0, 0), 9: (-3.5, .5), 18: (1, 2.5), 25: (0, 0), 35: (4, 1), 41: (-1.5, -1.5), 48: (1, 0)})
    return steps(m, enter=round(11 / F, 4))          # joined from standing at frame 11: the left boot carries him, as in the stance, the right one has just left the floor. Of all frames the one with the least sliding in a fade of .25 s

# ---------------------------------------------------------------- the hunt
COCKED = dict(fist=(-.38, -.42, 1.47), along=(-.78, .25, .38), lie=(.15, -1.0, .10), ul=-.29); HUNT_ELBOW = dict(Right=(-.85, .30, -.45), Left=(.88, 0, -.48))
def cocked(m, fist, along, lie, ul=hold.UL, late=1.2, stay=.6, quiet=.35, swing=.3, lift=0.0, tip=0.0, ahead=0.0):
    """both hands across the chest, the mallet's head beside his right shoulder, one of its red faces turned to the prey. fist, along, lie = where the right fist is, where the handle and the head's length point in the world while the chest is in the middle of its movement; from there it goes with the chest, `late` frames behind, and swings past like the weight it is. stay, quiet = the share of the chest's turning that the mallet's own turn, the fists' way do not take part in.
    lift (F,) = metres it is hoisted, ahead (F,) = metres it runs on in front of him, tip (F,) = degrees it falls back over the shoulder"""
    i = IX["Spine2"]; D = Ro.from_matrix(m.D[:, i]).mean().as_matrix(); J = m.head("Spine2").mean(0); z = unit(np.array(along, float)); Rm = hold.turn_of(z, np.array(lie, float)); f = np.array(fist, float)
    hold.ride(m, (D.T @ (f - z * hold.UR - J) + TH[i], D.T @ Rm), late=late, stay=stay, ur=hold.UR, ul=ul, lh=1.0, rh=1.0); m.c = m.c + quiet * delay(np.einsum("fij,j->fi", D - m.D[:, i], D.T @ (f - z * hold.UR - J)), late, m.loop)
    f = hold.on_handle(m, hold.UR); Rm = M.mix(m.Rm, hold.hang_turn(m.Rm, 2.6, .5, m.loop), swing); f = f + (hold.hang(f, 3.4, .5, m.loop) - f) * swing; ax = np.einsum("fij,j->fi", m.D[:, i], -X); Rm = about(ax, np.broadcast_to(tip, m.F)) @ Rm; f = f + np.outer(np.broadcast_to(lift, m.F), Z) - np.outer(np.broadcast_to(ahead, m.F), Y); return m.mallet(f - Rm[:, :, 2] * m.ur[:, None], Rm)

def chase(F=44, body=False):
    """4.0 m/s, two strides: he bounds. Running legs of the Bomber (knees up, heels to the seat), the zombie's lurching trunk under them. The first stride is low and rolls from side to side, in the second one he pushes himself off the left boot into a long leap, hangs in the air for five frames and laughs;
    then all of him comes down on the right boot: knee, belly, chest, head and mallet one after the other. The face stays on the prey, the mallet lies in both fists across his chest, its red face beside his own.
    The clip begins two frames later in the round than it is keyed here, so that its boots touch down in the same phase as those of patrol"""
    down = [(8, 19), (29, 41)]; b = strides(BOMB, (7.7, 18.2), F, down); z = strides(ZRUN, (8.2, 19.2), F, down); m = b.copy(); m.name = "chase"; m.notes["source"] = BOMB
    second = wave(m, f0=.75, f9=0, f20=.05, f30=.8, f37=1); v = second - second.mean(); D = together((curves(b), 1), (curves(z), .75 - .5 * second)); k = {"Hips": 1.15, "Spine": 1.15, "Spine1": 1.1, "Spine2": 1.1}
    hit = landings(m, ((8, .45), (19, .75), (29, .3), (41, 1.25))); hit = hit - hit.mean(); air = bump(m, 38.3, 5, 4.5)          # the weight coming down; the leap
    wear(m, stance(1), {q: part(w, k.get(q, 1.0)) for q, w in D.items()}); m.turn("Hips", turn3(6 - 2 * v, -5 * v, 4 * v), keep=("LeftUpLeg", "RightUpLeg")); m.turn("Spine", turn3(2 - 8 * v + 3 * hit, 0, 3 * v)); m.turn("Spine1", turn3(4 * delay(hit, 1, True), 0, 0)); m.turn("Spine2", turn3(-2 * v + 3 * delay(hit, 2, True), -6 * v, 0))
    for q, g in SIDES: m.turn(q + "Shoulder", R(Y, g * 7 * delay(hit, 1.5, True)))
    h = b.hips - b.hips.mean(0); hz = z.hips - z.hips.mean(0); h = h + (hz - h) * (.5 * (1 - second))[:, None]; m.hips = h * (1.2, .8, 1.45) + (0, .03, 1.155) + np.outer(v, (0, 0, .03)) + np.outer(.026 * air - .024 * hit, Z)
    aim(m, 6 - 3 * v, 2, 7 + 9 * v, life=1.3); late = delay(hit, 3, True); m.turn("Neck", turn3(3 * late, 0, 0)); m.turn("Head", turn3(5 * delay(hit, 3.6, True), 0, 2.5 * late))
    knees_up(m, [("Left", 1.5, 7, 6, 22, 6), ("Right", 12.5, 7, 6, 18, 4), ("Left", 22.5, 6, 6, 22, 6), ("Right", 34.5, 7, 6, 36, 8)])
    q = dict(nd=7, slap=.07, heel_off=.42, toes=6)
    plan = dict(Left=[dict(n0=8, x=.12, y=-.50, yaw=-8, strike=16, **q), dict(n0=29, x=.13, y=-.46, yaw=-5, strike=10, **{**q, "nd": 6})], Right=[dict(n0=19, x=-.12, y=-.47, yaw=7, strike=13, **q), dict(n0=41, x=-.13, y=-.52, yaw=10, strike=20, lift=.02, **q)])
    feet.walk(m, plan, 4.0, knee=dict(Left=6, Right=6)); m.jaw = np.clip(3 + 9 * wave(m, f0=.35, f8=0, f22=0, f31=1, f37=.6, f41=.9) + 3.0 * delay(hit, 1.5, True), 0, 14)          # the jaw is slack: it drops when he lands
    if body: return m
    hoist = wave(m, f0=0, f24=-.15, f30=-.3, f37=1, f42=.4); cocked(m, **COCKED, lift=.012 * hoist, tip=3 * delay(hoist, 2, True), ahead=.08 * bump(m, 46, 4, 6)); hold.grip(m, elbow=HUNT_ELBOW, calm=2.0)
    darts(eyes_on(m), {0: (0, 0), 5: (2.4, 1.2), 15: (-2.0, -.8), 23: (.6, 2.2), 32: (-.8, -.6), 39: (1.8, .4)}); return steps(begin(m, 2))

# ---------------------------------------------------------------- blind
STUM, CREEP = "X_Animations_Mutant_HitStumble", "X_Animations_Mutant_CreepWalk"
def hand_dir(side, fingers, palm):
    """world turn of a hand whose fingers point along `fingers` with the palm facing `palm`, (3,) or (F,3)"""
    g = 1 if side == "Left" else -1; f = unit(np.atleast_2d(np.asarray(fingers, float))); p = np.atleast_2d(np.asarray(palm, float)); p = unit(p - (p * f).sum(1, keepdims=True) * f); x = f * g; z = -p; return np.stack([x, np.cross(z, x), z], 2)
def balance(m, plan, speed, k=(1, 1), h=1.15, rounds=3, on=5.0, off=7.0, back=-.02):
    """hips where the mass of a real man has to be over these footholds: x'' = g/h (x - foot), solved for the loop. The trunk's reeling pushes the hips the other way and he is always a little past his foot when the next one lands"""
    n = m.F; p = np.zeros((n, 2)); w = np.zeros(n)
    for sd in plan:
        for q in plan[sd]:
            for o in (-n, 0, n): a = m.f + o; e = q["n0"] + q["nd"]; u = np.where((a >= q["n0"]) & (a <= e), np.minimum(ss((a - q["n0"]) / on), ss((e - a) / off)), 0) + 1e-9; p += np.stack([np.full(n, q["x"]), q["y"] + back + speed * (a - q["n0"]) / FPS], 1) * u[:, None]; w += u
    g = p / w[:, None]; f = 2 * np.pi * np.fft.fftfreq(n, 1 / FPS); w2 = 9.81 / h; goal = np.fft.ifft(np.fft.fft(g, axis=0) * (w2 / (w2 + f ** 2))[:, None], axis=0).real
    for _ in range(rounds): H = m.heads(); com = .32 * m.hips + .30 * H[:, IX["Spine2"]] + .13 * H[:, IX["Head"]] + .25 * m.hips; m.hips[:, :2] += (goal - com[:, :2]) * k
    return m

_FACE = {}
def off_face(m, side="Left", give=.005):
    """metres (F,) the hand has to move straight out of the face (head axes, -y) until it only touches it; the skin gives way by `give`. Measured with the finished hand on the finished head: the head's front as a height map of 2 mm, brow and nose included"""
    import body, assemble
    if not _FACE:
        from scipy.ndimage import minimum_filter
        co, _, W = assemble.flesh(); x = np.asarray(body.bind().skin(co, W)); hd = W[:, IX["Head"]] > .9; y = (x[hd] - M.BH[IX["Head"]]) @ M.BD[IX["Head"]]; g = np.full((200, 260), np.inf); i, k = ((y[:, 0] + .2) / .002).astype(int), ((y[:, 2] + .15) / .002).astype(int); ok = (i >= 0) & (i < 200) & (k >= 0) & (k < 260) & (y[:, 1] < .03); np.minimum.at(g, (i[ok], k[ok]), y[ok, 1]); _FACE["front"] = np.where(np.isfinite(g), g, minimum_filter(g, 3))
        for q, _ in SIDES: h = np.nonzero(W[:, [IX[n] for n in M.NAMES if n.startswith(q + "Hand")]].sum(1) > .9)[0][::9]; _FACE[q] = (x[h], W[h])
    x, W = _FACE[side]; S = m.skin(x, W); o = np.zeros(m.F); H, D = m.heads()[:, IX["Head"]], m.D[:, IX["Head"]]
    for f in range(m.F):
        y = (S[f] - H[f]) @ D[f]; i, k = ((y[:, 0] + .2) / .002).astype(int), ((y[:, 2] + .15) / .002).astype(int); ok = (i >= 0) & (i < 200) & (k >= 0) & (k < 260) & (y[:, 1] < .06)
        if ok.any(): d = y[ok, 1] - _FACE["front"][i[ok], k[ok]]; d = d[np.isfinite(d)]; o[f] = max(np.sort(d)[-3] - give, 0) if len(d) > 3 else 0
    return o
def roll_through_zero(m, side, a, b):
    """between the frames a and b the hand turns about its forearm the way an arm can, through 0 (palm down in the T-pose) and never through 180; the wrist's own bend goes straight from one to the other. The wrist does not move"""
    from scipy.spatial.transform import Rotation as Ro
    h = side + "Hand"; ax = unit(M.TH[IX[h + "Middle1"]] - M.TH[IX[h]]); L = m.local(h).copy(); q = Ro.from_matrix(L).as_quat(); t = (2 * np.arctan2(q[:, :3] @ ax, q[:, 3]) + np.pi) % (2 * np.pi) - np.pi; T = Ro.from_rotvec(np.outer(t, ax)); S = Ro.from_matrix(L) * T.inv()
    f = np.arange(a, b + 1); u = (f - a) / (b - a); k = u * u * u * (u * (6 * u - 15) + 10); n = len(f); sw = mix(np.repeat(S[a].as_matrix()[None], n, 0), np.repeat(S[b].as_matrix()[None], n, 0), k); L[f] = sw @ Ro.from_rotvec(np.outer(t[a] + (t[b] - t[a]) * k, ax)).as_matrix(); m.set_local(h, L); return m
def stagger():
    """1.0 m/s, blind: six uneven steps in three seconds. He is doubled over to his right by the mallet he drags, its head on the floor behind him. The left hand rubs his eyes; the right boot feels for the floor and comes down across the left one, he goes over to his left, the hand is torn off for balance,
    the left boot catches him wide, a hurried step after it; then he gropes in front of him, pats the air, giggles at it, and the hand goes back to his eyes. Slouching walk underneath, Hit Stumble thrown over it, one slow twist of the tiptoe walk through all of it.
    Frame 0 is what the flash clip ends on: hand over the eyes, left boot about to come down"""
    F = 90; down = [(4, 24), (36, 47), (63, 79)]; c = strides(CWALK, (8.3, 29.2), F, down); m = c.copy(); m.name = "stagger"; m.notes["source"] = CWALK
    st = take(STUM); at = 11 + (m.f + F - 12) % F * (65 - 11) / F; st = st.sample(np.clip(at, 0, st.F - 1)); st.loop = True; e = ss(np.minimum((at - 11) / 8, (65 - at) / 10)); cs = {b: part(v, e) for b, v in curves(st).items()}; tw = take(CREEP, True).sample(m.f / F * 121)
    D = on_top(on_top(curves(c), cs, {"Hips": .6, None: .75, "Head": .6, "Neck": .6}), curves(tw), {None: .3, "Hips": .15}); wear(m, stance(1), D)
    m.turn("Spine", turn3(12, 0, -8)); m.turn("Spine1", turn3(9, 0, -8)); dip = bump(m, 39, 7, 12) + .5 * bump(m, 66, 6, 10) + .35 * bump(m, 8, 7, 10); m.hips = (c.hips - c.hips.mean(0)) * (1, 1, .8) + (0, .03, 1.115) - np.outer(dip - dip.mean(), .055 * Z)
    plan = dict(Left=[dict(n0=4, nd=24, x=.12, y=-.38, yaw=-8, strike=10), dict(n0=36, nd=19, x=.29, y=-.27, yaw=10, strike=3, lift=.02, wide=.09), dict(n0=63, nd=22, x=.09, y=-.40, yaw=-7, strike=18, toes=10, lift=.09)],
                Right=[dict(n0=24, nd=15, x=.05, y=-.43, yaw=-16, strike=5, lift=.12, toes=14, wide=.03), dict(n0=47, nd=22, x=-.20, y=-.28, yaw=4, strike=5, wide=.08), dict(n0=79, nd=22, x=-.19, y=-.44, yaw=12, strike=16, lift=.05, toes=6)])
    balance(m, plan, 1.0, k=(1, .6))
    rub = wave(m, f0=1, f19=1, f27=0, f77=0, f87=1); gig = wave(m, f0=.0, f46=0, f54=1, f66=1, f74=.3, f80=0); sh = np.sin(2 * np.pi * m.f / 7.5)
    aim(m, 14 + 12 * rub - 14 * gig, wave(m, f0=8, f12=2, f29=-18, f44=14, f60=26, f72=-10, f82=4), wave(m, f0=10, f20=4, f34=18, f52=-2, f66=12, f80=6), life=1.0)
    m.turn("Neck", turn3(0, 6 * sh * gsmooth(rub, 2, True), 0)); m.turn("Head", turn3(0, 0, 4 * delay(sh, 1.5, True) * gsmooth(rub, 2, True)))
    kn = feet.knees_out(m); feet.lay(m, plan, 1.0); feet.settle(m, kn)
    # he laughs at himself: three quick jerks of the shoulders, belly first, the jaw with them
    k = gig * np.maximum(np.sin(2 * np.pi * (m.f - 50) / 6.0), -.35); m.turn("Spine1", turn3(2.5 * k, 0, 0)); m.turn("Spine2", turn3(2.0 * delay(k, 1, True), 0, 0)); [m.turn(q + "Shoulder", R(Y, -g * 7 * delay(k, 1, True))) for q, g in SIDES]; m.jaw = 3 + 9 * gig + 2 * gig * delay(k, 1, True) + 4.5 * wave(m, f0=0, f7=1, f15=.3, f24=1, f31=.2, f38=.6, f46=0, f82=0)          # he moans while it burns
    # left arm: a path for the hand in the head's axes (rubbing) and one in the chest's (torn off, groping, patting)
    H = m.heads(); hi, Dh = H[:, IX["Head"]], m.D[:, IX["Head"]]; cy = R(Z, M.chest_yaw(m)); A = m.head("LeftArm"); ph = 2 * np.pi * m.f / 7.5
    face = np.array((.10, -.13, .168)) + np.stack([.026 * np.cos(ph), 0 * ph, .016 * np.sin(ph)], 1); w_face = hi + np.einsum("fij,fj->fi", Dh, face); D_face = hand_dir("Left", np.einsum("fij,j->fi", Dh, (-1, .05, .15)), np.einsum("fij,j->fi", Dh, (0, 1, -.5)))
    pos = spl({0: (.05, -.42, .15), 20: (.10, -.40, .10), 31: (.53, .06, .02), 40: (.47, -.16, -.16), 50: (.20, -.53, -.10), 58: (.36, -.48, .06), 63: (.24, -.55, -.10), 70: (-.03, -.57, .02), 78: (.06, -.48, .12)}, m.f, F); fi = curve({0: (-.6, -.6, .5), 30: (.8, .3, .4), 40: (.6, -.5, -.3), 50: (.1, -1, .25), 57: (.3, -1, -.2), 63: (.1, -1, .45), 70: (-.3, -1, .1), 78: (-.4, -.8, .5)}, m.f, F); pa = curve({0: (0, 1, -.2), 30: (.1, -.6, -1), 40: (0, -.5, -1), 50: (.1, -.35, -1), 68: (-.1, -.4, -1), 76: (0, .3, -1)}, m.f, F)
    rot = lambda v: np.einsum("fij,fj->fi", cy, v); w_ch = A + rot(pos); D_ch = hand_dir("Left", rot(fi), rot(pa)); w = gsmooth(rub, 1.0, True); el = unit(np.array((.9, -.15, -.35)) * w[:, None] + np.array((.75, .25, -.8)) * (1 - w)[:, None])
    out = np.zeros(F)
    for i in range(4):          # the hand lies on his face, it never goes into it
        push = np.einsum("fij,fj->fi", Dh, np.outer(gsmooth(out, 1.2, True), (0, -1, 0))); reach(m, "Left", w_ch + (w_face - w_ch) * w[:, None] + push, mix(D_ch, D_face, w), rot(el)); roll_through_zero(m, "Left", 17, 32); hand_shape(m, "Left", curl_mix(dict(Index=(12, 20, 12), Middle=(12, 22, 14), Ring=(14, 24, 14), Pinky=(18, 24, 14), Thumb=(2, 8, 6)), OPEN, np.clip(1 - w, 0, 1)), 1.0)
        if i < 3: more = off_face(m); wide = np.max([np.roll(more, k) for k in (-1, 0, 1)], 0); out = out + wide
    f = c.head("RightHand") - c.head("Spine2"); fist = m.head("RightArm") + (-.18, .20, -.60) + gsmooth((f - f.mean(0)) * (.2, .3, .2), 1.5, True); fist = gsmooth(fist, 1.0, True); fist[:, 2] = np.minimum(fist[:, 2], .92); hold.drag(m, fist, out=.76, lift=thumps(m, ((36, .03), (63, .012), (4, .008)), 1)); m.lh[:] = 0
    hold.grip(m, elbow=dict(Right=(-.5, .8, -.3)), slack=dict(Right=25), calm=.4); hold.arms_free(m); live_fingers(m, "Left", k=10)
    return steps(eyes_on(m, prey=curve({0: (0, -3, 1), 30: (-2, -3, 2.6), 48: (2.4, -3, 2.0), 60: (2, -3, .8), 70: (-2, -3, 1.8), 80: (0, -3, 2.2)}, m.f, F)))

ALL = dict(patrol=patrol, chase=chase, stagger=stagger)
SRC = dict(patrol=(WALK, 2), chase=(BOMB, 2), stagger=(CWALK, 3))
def black(m, views="s,f", every=4, size=260, out=None):
    """silhouettes only"""
    import kit
    d = strip.dummy(); fr = list(range(0, m.F, every)); S, Mp = strip.points(m, fr); rows = []
    for v in views.split(","):
        r = []; rt, u, w = strip.camera(v); W_, H_ = int(size * .86), size; k = H_ / 2.6
        for i, f in enumerate(fr):
            im = np.full((H_, W_, 3), 215, np.uint8)
            for x, t in ((S[i], d["tris"]), (Mp[i], d["mtris"])): p = np.stack([(x @ rt) * k + W_ / 2, H_ / 2 - ((x @ u) - 1.12) * k], -1)[t] / (W_, H_); p[..., 1] = 1 - p[..., 1]; _, id_ = kit.raster(p, np.zeros((len(t), 3, 1), np.float32), W_, H_); im[id_ >= 0] = 20
            r += [im, np.full((H_, 2, 3), 120, np.uint8)]
        rows.append(np.concatenate(r, 1))
    o = out or M.HERE + "/renders/gait_%s_black.png" % m.name; cv2.imwrite(o, np.concatenate(rows)); return o
def slowly(m, rate=.6):
    """the clip as Unity shows it at another rate: between two keys every bone turns in its parent, the hips and the mallet go straight. speed is the ground speed at that rate; a boot counts as standing only while it stands in both keys"""
    n = int(round(m.F / rate)); at = np.arange(n) * m.F / n; i = np.floor(at).astype(int); j = (i + 1) % m.F; w = at - i; s = m.sample(at); s.name = m.name + "_slow"; s.speed = m.speed * m.F / n
    L = [mix(m.local(b)[i], m.local(b)[j], w) for b in M.NAMES]; D = np.zeros((n, len(L), 3, 3))
    for b, p in enumerate(M.PAR): D[:, b] = L[b] if p < 0 else D[:, p] @ L[b]
    s.D = D; g = lambda v: v[i] + (v[j] - v[i]) * w.reshape((-1,) + (1,) * (v.ndim - 1)); s.hips, s.c, s.Rm = g(m.hips), g(m.c), mix(m.Rm[i], m.Rm[j], w)
    s.notes["contact"] = {k: [] for k in ("Left", "Right")}; s.down = {k: m.down[k][i] & (m.down[k][j] | (w < 1e-9)) for k in m.down}; return s
if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if not q.startswith("--")]; o = dict((q[2:].split("=", 1) + ["1"])[:2] for q in sys.argv[1:] if q.startswith("--"))
    for n in a or ALL:
        t = time.time(); m = ALL[n](); m.save(); print("%.1f s" % (time.time() - t)); life.check(m)
        if "quiet" not in o: life.compare(m, SRC[n][0], strides=SRC[n][1])
        print(strip.sheet(m, "s,f", 13, size=300, trail=8)[0]); print(black(m))
        if "video" in o: print(strip.video(m, views="q,s,f", loops=4 if m.T < 2 else 2))
        if "slow" in o: q = slowly(m); life.check(q); print(strip.video(q, views="q,s,f", loops=2))
