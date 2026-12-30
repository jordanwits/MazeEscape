"""The Clown standing: idle, search, laugh, flinch.

python clips_stand.py [names...] [--fast] [--video]     builds cache/clips/<name>.npz, prints the rules of ANIM.md and draws renders/anim_<name>.png (and .mp4)

How they are made: the captures ARE the motion. Every joint stands where stance() has it and moves as Orc Idle (breath), Sad Idle (weight, the boot), Twitch Idle (fiddling hand), Creep Walk (the twist),
Scream (the deep bend), Stagger and Hit Flinch (the blow) move it; their curves are laid on top of each other joint by joint. Only what no capture has is keyed: where the head looks, the gestures of the free hand, the notes his fingers play, the beats of the laugh.
World degrees: pitch + = forward, yaw + = to his left, roll + = leaning to his left."""
import sys; import numpy as np
from motion import *
import feet, hold
ORC, SAD, TWITCH, SCREAM, CREEP, REEL, FLINCH = "X_Mutant_Whiteclown_N_Hallin_Orc_Idle", "X_Bomber_Bomber_Sad_Idle", "X_Animations_Mutant_TwitchIdle", "X_Animations_Mutant_Scream", "X_Animations_Mutant_CreepWalk", "X_SecurityGuard_SecurityGaurd_Stagger", "X_Animations_Mutant_HitFlinch"
SPINE = ("Spine", "Spine1", "Spine2"); ARMS = {s: tuple(s + b for b in LIMB[1:]) for s, _ in SIDES}; BOTH = ("LeftShoulder", "RightShoulder")
MIR = np.diag((-1., 1, 1))

# ---------------------------------------------------------------- tools
def play(key, clock, t, loop=None, turn=None, flip=False):
    """a take on a clock {second of the clip: frame of the capture}. loop, turn: a capture that goes round with the clip"""
    s = take(key, key != REEL); q = s.sample(warp(clock, t, loop, turn)); q.loop = loop is not None or True; return q.mirror() if flip else q
def share(w=0.0, **groups):
    """{bone: share} for on_top: hips, spine, neck, head, shoulders, left, right (whole arms) or single bones; numbers or curves"""
    k = {None: w}; names = dict(hips=("Hips",), spine=SPINE, neck=("Neck",), head=("Head",), shoulders=BOTH, left=ARMS["Left"], right=ARMS["Right"])
    for g, v in groups.items(): k.update({b: v for b in names.get(g, (g,))})
    return k
def cyc(keys, t, T): return curve({a: v for a, v in keys.items() if a < T - 1e-6}, t, T)
def bump(t, at, up, down, loop=None):
    """0..1..0: up seconds to rise, down seconds to fall, soft at the foot"""
    d = np.asarray(t, float) - at; d = (d + loop / 2) % loop - loop / 2 if loop else d; return np.where(d < 0, ss(1 + d / up), ss(1 - d / down))
def hand_dir(side, fingers, palm):
    """world turn of a hand whose fingers point along `fingers` and whose palm faces `palm`"""
    g = 1 if side == "Left" else -1; f = unit(np.atleast_2d(np.asarray(fingers, float))); p = np.atleast_2d(np.asarray(palm, float)); p = unit(p - (p * f).sum(1, keepdims=True) * f); x = f * g; z = -p; return np.stack([x, np.cross(z, x), z], 2)
def space(m, name, f=None):
    """axes and origin a gesture is drawn in: chest (level, turned with the chest, from the shoulder joint of `side`), head (all of the head's turn), world"""
    if name.startswith("head"): i = IX["Head"]; return m.D[:, i], m.heads()[:, i]
    if name.startswith("chest"): return R(Z, chest_yaw(m)), m.head(name[5:] + "Arm")
    return np.tile(np.eye(3), (m.F, 1, 1)), np.zeros((m.F, 3))
def gesture(m, side, keys, lags=(0, .8, 1.8), live=.6, smooth=.7):
    """the free arm from pose to pose. keys = {second: None (= hangs and lives as it does) or dict(w=wrist, e=elbow direction, f=fingers, p=palm, s="chest" | "head" | "world")}. Every pose is solved by IK on the body as it is at that moment, then the joints' turns are interpolated, so the hand flies on arcs;
    lags = frames elbow and wrist trail behind the shoulder; live = share of the captured movement of the arm that stays on top while it is posed"""
    t = m.t; names = ARMS[side]; own = [m.local(b) for b in names]; ks = sorted(keys); posed = [a for a in ks if keys[a] is not None]; P = [[] for _ in names]
    for a in posed:
        k = keys[a]; q = m.cut(*[int(np.clip(round(a * FPS), 0, m.F - 1))] * 2); S, o = space(q, k.get("s", "chest") + (side if k.get("s", "chest") == "chest" else "")); d = lambda v: S[0] @ np.asarray(v, float); reach(q, side, (o[0] + d(k["w"]))[None], hand_dir(side, d(k["f"]), d(k["p"])), d(k["e"])[None])
        for i, b in enumerate(names): P[i].append(q.local(b)[0])
    w = curve({a: float(keys[a] is not None) for a in ks}, t, m.T if m.loop else None)
    for i, b in enumerate(names):
        at = t - lags[i] / FPS; ww = curve({a: float(keys[a] is not None) for a in ks}, at % m.T if m.loop else at, m.T if m.loop else None); g = turns_through(dict(zip(posed, P[i])), np.clip(at, posed[0], posed[-1])) if len(posed) > 1 else np.tile(P[i][0], (m.F, 1, 1)); a, v = swing(own[i]); quick = Ro.from_rotvec(v * live).as_matrix(); L = mix(own[i], g @ quick, ww); m.set_local(b, smooth_turns(L, smooth, m.loop) if smooth else L)
    return w
def touch(m, side, target, w, at=None):
    """in the frames where w > 0 a point of the hand (T-pose offset from the wrist; None = the wrist) comes exactly to target (F,3)"""
    Dh = m.D[:, IX[side + "Hand"]].copy(); W = m.head(side + "Hand"); p = W + (0 if at is None else Dh @ np.asarray(at, float)); return reach(m, side, W + (target - p) * np.broadcast_to(w, m.F)[:, None], Dh)
def calm_fingers(m, side="Left"):
    """the fingers of stance(), for clips that wear a capture with its own"""
    st = stance(1)
    for b in NAMES:
        if b.startswith(side + "Hand") and b[-1].isdigit(): m.set_local(b, st.local(b)[0])
    return m
def notes(m, side, score, depth=34.0, up=.055, down=.10):
    """he plays: score = [(second, finger, strength)], each a quick stroke from the knuckle, the finger comes back slower and a little high"""
    g = 1 if side == "Left" else -1; amt = {f: np.zeros(m.F) for f in FING}
    for a, f, k in score: amt[f] += k * (bump(m.t, a, up, down, m.T if m.loop else None) - .35 * bump(m.t, a - .11, .07, .07, m.T if m.loop else None))
    for f in FING:
        for j, k in enumerate((1.0, .55, .25)): b = "%sHand%s%d" % (side, f, j + 1); m.set_local(b, R(Y * g if f != "Thumb" else (.10, .55 * g, .83 * g), depth * k * amt[f]) @ m.local(b))
    return sum(amt.values())
def close_right(m):
    """the right fist back on the handle, to the last tenth of a millimetre, with the turn it has"""
    Dh = m.D[:, IX["RightHand"]].copy(); return reach(m, "Right", hold.on_handle(m, m.ur) - Dh @ hold.GRIP["Right"], Dh)
def pin(m, at=(0,), fade=12, legs=True, knee=None):
    """these frames ARE stance(): what is missing there (a degree or two) is laid under the movement and fades out over the frames beside"""
    st = stance(1)
    for f in at:
        d = np.abs(m.f - (f % m.F)); d = np.minimum(d, m.F - d) if m.loop else d; w = 1 - ss(d / fade); I = lambda A: np.broadcast_to(A, (m.F, 3, 3)); miss = 0; f = f % m.F
        if m.armed: m.c = m.c + (st.c[0] - m.c[f]) * w[:, None]; m.Rm = part(I(st.Rm[0] @ m.Rm[f].T), w) @ m.Rm
        m.hips = m.hips + (st.hips[0] - m.hips[f]) * w[:, None]; keep = tuple(s + "UpLeg" for s, _ in SIDES); E = part(I(st.D[0, 0] @ m.D[f, 0].T), w); m.turn("Hips", E, keep=keep)
        for b in NAMES[1:]:
            if "Leg" in b or "Foot" in b or "Toe" in b: continue
            L = m.local(b); e = st.local(b)[0] @ L[f].T; miss = max(miss, (np.degrees(Ro.from_matrix(e).magnitude()), b)) if miss else (np.degrees(Ro.from_matrix(e).magnitude()), b); m.set_local(b, part(I(e), w) @ L)
        m.jaw = m.jaw + (st.jaw[0] - m.jaw[f]) * w; m.eyes = m.eyes + (st.eyes[0] - m.eyes[f]) * w[:, None]; m.notes["pinned_%d" % f] = "%.1f deg at %s" % miss
    if legs: feet.solve_legs(m, knee)
    if m.armed: close_right(m)
    return clean(m)
def to_stance(m):
    """mm between the first and last frame and stance(), joints and mallet"""
    s = stance(1); H = m.heads(); return ["%.2f" % (1e3 * max(np.linalg.norm(H[f] - s.heads()[0], axis=1).max(), np.linalg.norm(m.c[f] - s.c[0]))) for f in (0, -1)]

# ---------------------------------------------------------------- idle
def idle():
    """8.5 s. He breathes (Orc Idle, three uneven breaths), hitches the mallet up on his shoulder, swings the right boot back and forward like a bored boy (Sad Idle's own legs), sinks over on to the right leg (Sad Idle mirrored) and there, head slowly tipping over, plays an invisible piano with the free hand (Twitch Idle's arm) and taps the time with the left boot.
    In the middle of the tune he stops dead, boot tip and finger still up, breath held: eyes, then head jump to his left. He has heard you. A long half second, then he comes back slowly and is pleased"""
    n = 255; T = n / FPS; t = np.arange(n) / FPS; c = lambda k: cyc(k, t, T); st = stance(1)
    orc = play(ORC, {0: 10, 2.45: 84, 5.55: 160}, t, T, 221); boot = play(SAD, {1.75: 0, 2.05: 3.5, 4.45: 76, 4.8: 84}, t); over = play(SAD, {4.35: 0, 4.7: 4, 5.25: 17, 6.75: 42, 7.75: 74, 8.1: 84}, t, flip=True); tw = play(TWITCH, {4.4: 0, 4.7: 5, 5.15: 22, 6.5: 62, 7.6: 108, 8.0: 120}, t)
    m = boot.copy(); m.name = "idle"; m.loop = True; m.speed = 0
    D = curves(orc, at=0); D = on_top(D, curves(boot, at=0), share(hips=.75, spine=.7, neck=.5, head=.5, shoulders=.8, left=.8, right=0)); D = on_top(D, curves(over, at=0), share(hips=.8, spine=.75, neck=.5, head=.5, shoulders=.7, left=.5)); D = on_top(D, curves(tw, at=0), share(neck=.5, head=.5, shoulders=.8, left=1.0))
    wear(m, st, D); m.hips = st.hips + (orc.hips - orc.hips[0]) + (boot.hips - boot.hips[0]) * (.50, .5, .6) + (over.hips - over.hips[0]) * (1.30, .6, .6)
    r = gsmooth(ss((st.hips[0, 0] - .02 - m.hips[:, 0]) / .13), 2, True); m.turn("Hips", turn3(0, 0, 15 * r), keep=("LeftUpLeg", "RightUpLeg")); m.turn("Spine", turn3(0, 0, -8 * delay(r, 3, True))); m.turn("Spine2", turn3(0, 0, -5 * delay(r, 6, True))); m.hips[:, 2] += .03 * r          # over the right leg the right hip stands high and the left one drops, the back leans the other way a little later
    # the hitch: knees give, the shoulder throws, the mallet hops, everything gives again when it lands
    h0 = 1.10; dip = bump(t, h0 - .10, .22, .14, T); push = bump(t, h0 + .03, .10, .14, T); land = bump(t, h0 + .27, .05, .30, T)
    m.hips[:, 2] += -.034 * dip + .014 * push - .026 * land; m.turn("Spine1", turn3(3 * dip - 4 * push + 2.5 * land, 0, 0)); m.turn("RightShoulder", R(Y, 8 * push - 5 * dip - 6 * land)); m.turn("LeftShoulder", R(Y, -(6 * push - 2 * land)))
    # the breath goes through chest and shoulders all the time, no two alike; he holds it while he listens and lets it go afterwards
    air = c({0: 0, .95: 1, 2.35: -.25, 3.25: .85, 4.55: -.25, 5.45: .9, 6.45: .35, 7.25: .45, 8.0: -.2}); m.turn("Spine1", turn3(-1.8 * air, 0, 0)); m.turn("Spine2", turn3(-3.2 * delay(air, 2.5, True), 0, 0)); m.hips[:, 2] += .004 * air
    for q, g in SIDES: m.turn(q + "Shoulder", R(Y, -g * 3.2 * delay(air, 4, True)))
    hp, hy, hr = {0: 8, 1.0: 8, 1.2: 4, 1.42: 13, 1.8: 8, 2.12: 9, 2.42: 21, 3.15: 19, 3.55: 16, 3.86: 6, 4.2: 8, 5.0: 8, 5.6: 3, 6.60: 5, 6.74: -1, 7.26: 0, 7.75: 13, 8.15: 8}, {0: 5, 2.05: 5, 2.40: -13, 3.15: -15, 3.55: -10, 3.86: 7, 4.7: 5, 5.6: -8, 6.60: -9, 6.76: 42, 6.82: 39, 7.12: 40, 7.20: 45, 7.36: 44, 7.95: 7, 8.2: 5}, {0: 14, 1.9: 14, 2.45: 3, 3.4: 6, 3.9: 11, 4.9: 1, 6.2: 26, 6.60: 27, 6.76: 4, 7.36: 6, 7.8: 17, 8.15: 14}
    aim(m, c(hp), c(hy), c(hr), sigma=9)
    calm_fingers(m); music = [(5.42, "Pinky", 1), (5.58, "Ring", .8), (5.71, "Middle", .9), (5.83, "Index", 1), (6.02, "Thumb", 1), (6.03, "Ring", .7), (6.28, "Index", .8), (6.38, "Middle", .7), (6.47, "Ring", .8), (6.56, "Pinky", .7)]
    p0 = dict(e=(.55, .55, -.62), f=(-.22, -1, -.10), p=(0, -.12, -1)); gesture(m, "Left", {0: None, 4.70: None, 5.32: dict(p0, w=(.12, -.37, -.385)), 6.05: dict(p0, w=(-.07, -.40, -.375), f=(-.05, -1, -.12)), 6.58: dict(p0, w=(.14, -.38, -.375)), 6.72: dict(p0, w=(.15, -.37, -.35), f=(-.1, -1, .08)), 7.34: dict(p0, w=(.15, -.37, -.352), f=(-.1, -1, .06)), 8.0: None, 8.45: None}, live=.8)
    beat = notes(m, "Left", music); m.turn("LeftHand", about(m.D[:, IX["LeftHand"]] @ Y, 4.5 * gsmooth(beat, .8, True)))
    # boots
    kn = feet.knees_out(m); inair = ss((t - 2.2) / .3) * (1 - ss((t - 4.0) / .3)); kn = {s: STAND_KNEE[s] + (kn[s] - STAND_KNEE[s]) * (inair if s == "Right" else 0) for s in kn}
    up, dn = 77, 124; tap = {0: 0, 157: 0, 161: 13, 165: 0, 174: 0, 178: 16, 182: 0, 192: 0, 196: 13, 200: 12, 220: 11, 226: 0, 254: 0}          # the last tap stays in the air while he listens
    plan = dict(Left=[dict(n0=0, nd=n, x=STAND_XY["Left"][0], y=STAND_XY["Left"][1], yaw=STAND_YAW["Left"], pitch=curve(tap, m.f))], Right=[dict(n0=dn, nd=n - (dn - up), x=STAND_XY["Right"][0], y=STAND_XY["Right"][1], yaw=STAND_YAW["Right"], strike=8, slap=.1, toe_off=-30, heel_off=.95, lift=.0, arc=.80, clear=.035)])
    feet.lay(m, plan, 0); feet.settle(m, kn)
    hop = hold.hops(t, h0 + .06, .070, back=.3, loop=T); hold.on_shoulder(m, late=2.5, bounce=hop, fist=np.stack([0 * t, .05 * push, .03 * push - .012 * dip - .006 * land + .4 * hop], 1)); hold.mallet_free(m); hold.grip(m); hold.arms_free(m)
    live_fingers(m, "Left", k=6); eyes_on(m); on = m.eyes.copy(); k = c({0: 0, 2.05: 0, 2.10: 1, 3.66: 1, 3.72: 0, 5.0: 0, 5.3: .7, 6.52: .7, 6.57: 1, 7.42: 1, 7.48: 0, 8.3: 0})[:, None]
    # his eyes: on the prey, down at the swinging boot, on the keys, then ahead of the head to where the noise was, and back on the prey before the head follows
    eyes_lead(m, lambda q: cyc(hy, q % T, T), lambda q: cyc(hp, q % T, T), [(2.12, -7, 9, .55), (2.74, -10, 11, .50), (3.30, -4, 9, .30), (5.25, 6, 12, .55), (5.85, -3, 13, .65), (6.98, 5, -3, .16), (7.2, 9, 1, .16)], lead=.13); m.eyes = on + (m.eyes - on) * k
    darts = [(.45, -3, 2, .5), (1.75, 2.5, -1.5, .3), (3.95, 3, 3, .35), (4.45, -3.5, .5, .4), (7.85, -2, 2.5, .25)]
    for a, y, p, d in darts: m.eyes += np.outer(ss((t - a) / .05) * (1 - ss((t - a - d) / .05)), (y, p))
    m.eyes = np.clip(m.eyes, -15, 15); m.jaw = 3 + c({0: 0, .9: .8, 1.1: 0, 1.25: 4.5, 1.6: 0, 2.7: 0, 3.4: 3, 4.3: 0, 5.4: 1.5, 6.55: 2, 6.66: 4.5, 7.3: 4, 7.75: 8, 8.2: 1.5}); pin(m, knee=kn); return m

# ---------------------------------------------------------------- search
EAR = hold._bt("Head", (.112, .000, 2.055)) - TH[IX["Head"]]          # his left ear from the head joint, T-pose axes
PALM = {s: np.array((.090 * g, 0, -.040)) for s, g in SIDES}          # middle of the palm's skin from the wrist, T-pose
def eyes_lead(m, yaw, pitch, darts=(), lead=.10, most=15.0):
    """eyes of someone who looks for something: they jump to where the head will be `lead` seconds later and are carried back as it arrives; darts = [(second, yaw, pitch, seconds)] little jumps of their own while the head stands. yaw, pitch = the head's keys as functions of time"""
    H = m.D[:, IX["Head"]]; a = angles(H); t = m.t; g = np.stack([yaw(t + lead) - a[:, 1], pitch(t + lead) - a[:, 0]], 1)
    for at, y, p, d in darts: w = ss((t - at) / .05) * (1 - ss((t - at - d) / .05)); g += np.outer(w, (y, p))
    m.eyes = gsmooth(most * np.tanh(g / most), .5, m.loop); return m
def search():
    """6.8 s. He has lost you and is delighted. The head snaps over like a bird's, holds, tips over, snaps to the other side; the body comes round a quarter of a second later (Creep Walk's long twist, mirrored). Hand behind the ear: something moved. He folds down with the hand on his knee and peers along the floor with his head on its side (Scream's deep crouch at half size), springs up again, one last look over the shoulder. Orc Idle breathes underneath"""
    n = 204; T = n / FPS; t = np.arange(n) / FPS; c = lambda k: cyc(k, t, T); st = stance(1)
    orc = play(ORC, {0: 10, 2.2: 84, 4.4: 150, 5.9: 200}, t, T, 221); cr = play(CREEP, {0: 57, .30: 58, .85: 69, 1.42: 84, 1.72: 96, 2.15: 125, 2.65: 140, 3.60: 174, 4.2: 177}, t, T, 121, flip=True); sc = play(SCREAM, {0: 0, 3.75: 0, 3.95: 5, 4.20: 14, 4.55: 28, 4.80: 37, 5.30: 54, 5.76: 65, 6.14: 76, 6.42: 84}, t)
    m = orc.copy(); m.name = "search"; m.loop = True; deep = share(hips=.66, spine=.70, LeftShoulder=.5, RightShoulder=.2, neck=.3, head=.3, left=.35)
    D = curves(orc, at=0); D = on_top(D, curves(cr, at=0), share(hips=.42, spine=.55, neck=.3, head=.3, shoulders=.6, left=.30)); D = on_top(D, curves(sc, at=0), deep); wear(m, st, D)
    m.hips = st.hips + orc.hips - orc.hips[0] + (cr.hips - cr.hips[0]) * (.40, .3, .25) + (sc.hips - sc.hips[0]) * (.6, .6, .98)
    hy = {0: 5, .10: 3, .30: 58, .36: 55, .92: 53, 1.06: 36, 1.36: 35, 1.44: 38, 1.66: -52, 1.74: -48, 2.16: -47, 2.38: -14, 3.05: -16, 3.12: -23, 3.68: -22, 3.84: 12, 3.92: 9, 4.18: 9, 4.62: 24, 4.92: 24, 5.32: -20, 5.52: -20, 5.92: 6, 6.06: 4, 6.20: 34, 6.42: 33, 6.60: 7}
    hp = {0: 8, .30: 4, .78: 4, .88: 8, 1.36: 7, 1.66: 2, 2.0: 3, 2.10: 9, 2.40: 9, 3.05: 8, 3.14: 1, 3.68: 1, 3.86: 4, 4.10: -2, 4.65: 10, 5.35: 13, 5.95: 0, 6.2: 6, 6.6: 8}
    hr = {0: 14, .30: 3, .76: 4, .86: 21, 1.36: 20, 1.66: 0, 2.0: 1, 2.10: 9, 2.42: 21, 3.05: 20, 3.12: 27, 3.68: 26, 3.86: 8, 4.12: 10, 4.66: 38, 4.95: 39, 5.34: 24, 5.55: 25, 5.95: 8, 6.20: 4, 6.60: 14}
    aim(m, c(hp), c(hy), c(hr), sigma=8, life=.8); calm_fingers(m)
    # the free hand: behind the ear, then on the knee
    ear = dict(s="head", w=EAR + (.150, -.010, -.010), e=(.95, -.10, -.25), f=(-.42, .15, 1), p=(-.50, -1, .05)); knee = np.array((.0, 0, 0)); kn = feet.knees_out(m, 0); kn = {q: STAND_KNEE[q] + v for q, v in kn.items()}
    feet.stand(m, pitch=dict(Left={0: 0, 18: 0, 27: -20, 41: -20, 52: 0, 203: 0}, Right={0: 0, 50: 0, 60: -15, 70: -13, 80: 0, 203: 0}), knee=kn)
    lap = m.point("LeftUpLeg", TH[IX["LeftUpLeg"]] * .27 + TH[IX["LeftLeg"]] * .73 + (.035, -.118, 0)); near = lambda q: lap[int(round(q * FPS))] + (.03, .07, .035)
    gesture(m, "Left", {0: None, .30: None, .62: dict(w=(.27, .02, -.58), e=(.8, .6, -.2), f=(.25, -.35, -.9), p=(-.5, .2, -.85)), 1.20: dict(w=(.24, -.03, -.60), e=(.8, .6, -.2), f=(.12, -.45, -.9), p=(-.6, .2, -.8)), 1.74: dict(w=(.20, -.24, -.53), e=(.85, .5, -.2), f=(.05, -.75, -.65), p=(-.45, .25, -.85)), 2.06: dict(w=(.21, -.17, -.57), e=(.8, .5, -.2), f=(.05, -.6, -.8), p=(-.5, .2, -.85)), 2.52: ear, 3.62: ear, 4.12: dict(w=(.22, -.40, -.30), e=(.8, .5, -.3), f=(.0, -1, -.1), p=(-.1, -.1, -1)), 4.60: dict(s="world", w=near(4.6), e=(.95, .35, .1), f=(-.35, -.75, -.6), p=(-.1, .2, -1)), 5.36: dict(s="world", w=near(5.36), e=(.95, .35, .1), f=(-.35, -.75, -.6), p=(-.1, .2, -1)), 6.05: None, 6.7: None}, live=.5)
    touch(m, "Left", lap, ss((t - 4.45) / .16) * (1 - ss((t - 5.34) / .18)), PALM["Left"])
    hop = hold.hops(t, 6.02, .035, loop=T); hold.on_shoulder(m, late=2.0, bounce=hop, turn=c({0: 0, 1.4: 0, 1.75: 7, 2.2: 7, 2.6: 0})); hold.mallet_free(m); hold.grip(m, slack=dict(Right=7)); hold.arms_free(m); live_fingers(m, "Left", k=5)
    eyes_lead(m, lambda q: cyc(hy, q, T), lambda q: cyc(hp, q, T), [(.55, -9, 0, .2), (1.18, 10, 3, .15), (1.85, 8, 2, .18), (2.65, 12, 0, .3), (3.3, -8, -6, .25), (4.75, 8, 3, .12), (6.28, 0, -8, .12)]); m.jaw[:] = 3 + c({0: 0, 2.4: 0, 2.6: 3, 3.7: 3, 3.9: 7, 4.6: 2, 5.9: 1, 6.2: 4, 6.6: 0}); pin(m, knee=kn); return m

# ---------------------------------------------------------------- laugh
def fingers_to(m, side, curl, w, spread=.6, close=0.0):
    """the fingers go over into a shape: w (F,) 0..1"""
    q = m.copy(); hand_shape(q, side, curl, spread, close)
    for b in NAMES:
        if b.startswith(side + "Hand") and b[-1].isdigit(): m.set_local(b, mix(m.local(b), q.local(b), w))
    return m
def laugh():
    """3.2 s. He gets it, sucks in air, and it breaks out of him: ha-ha-ha, folding over (Scream's crouch at a good third of its depth, its own twisting and shaking), ha-ha-ha-ha down there with the flat hand on his thigh, up again and the finger on YOU, ha-ha, and one that still slips out. Every beat is its own: 5 to 7 frames apart, first the belly, then the shoulders jump, then the head"""
    n = 97; t = np.arange(n) / FPS; c = lambda k: curve(k, t); st = stance(1)
    orc = play(ORC, {0: 10, .30: 26, 1.0: 58, 1.9: 82, 2.3: 104, 3.2: 160}, t); sc = play(SCREAM, {0: 0, .16: 7, .33: 14.5, .62: 24, .98: 33, 1.20: 37, 1.88: 57, 2.12: 65, 2.45: 75, 2.8: 82, 3.2: 84}, t)
    m = orc.copy(); m.name = "laugh"; m.loop = False
    ha = [(.36, .85), (.57, 1.0), (.77, .75), (1.13, 1.0), (1.33, .9), (1.56, .85), (1.76, .55), (2.25, .9), (2.47, .7), (2.82, .35)]
    p = sum(k * bump(t, a, .070, .150) for a, k in ha); late = lambda f: delay(p, f, False, .3); side = delay(sum((-1) ** i * k * bump(t, a, .080, .150) for i, (a, k) in enumerate(ha)), 1.2, False, .3)          # every beat shakes him to the other side
    D = curves(orc, at=0); D = on_top(D, curves(sc, at=0), share(hips=.42, spine=.42, LeftShoulder=.35, RightShoulder=.15, neck=.35, head=.35, left=.25)); wear(m, st, D)
    m.hips = st.hips + (orc.hips - orc.hips[0]) + (sc.hips - sc.hips[0]) * (.5, .5, .40); m.hips[:, 2] += -.014 * late(1) + c({0: 0, .28: .012, .5: 0, 3.2: 0}); air = c({0: 0, .26: 1, .42: .3, .85: 0, 1.0: .45, 1.15: 0, 1.85: 0, 2.08: .8, 2.3: 0, 3.2: 0})
    m.turn("Spine", turn3(2.5 * p, 0, 0)); m.turn("Spine1", turn3(3.5 * late(.5) - 5 * air, 0, 0)); m.turn("Spine2", turn3(3.0 * late(1) - 6 * air, 1.2 * side, 1.6 * side)); m.turn("LeftShoulder", R(Y, -19 * late(.7) - 5 * air)); m.turn("RightShoulder", R(Y, 16 * late(1.2) + 4 * air))
    aim(m, c({0: 8, .27: -9, .5: 0, .9: 7, 1.2: 11, 1.8: 9, 2.1: -4, 2.5: 0, 3.2: 8}), c({0: 5, .3: 4, .7: 12, 1.2: 2, 1.7: 12, 2.15: 2, 2.6: 1, 3.2: 5}), c({0: 14, .3: 9, .75: 18, 1.25: 8, 1.75: 22, 2.2: 12, 2.65: 20, 3.2: 14}), sigma=6, life=.9)
    m.turn("Neck", turn3(-3 * late(1.5), 0, 0)); m.turn("Head", turn3(5.5 * late(2.5) - 2 * late(.5), 0, 2.0 * late(3))); calm_fingers(m)
    kn = dict(STAND_KNEE); feet.stand(m, pitch=dict(Right={0: 0, 26: 0, 38: -17, 45: -15, 48: 0, 96: 0}), knee=kn)
    # the free hand: up, slap, slap, and out at the prey
    lap = lambda f: m.point("LeftUpLeg", TH[IX["LeftUpLeg"]] * .36 + TH[IX["LeftLeg"]] * .64 + (.035, -.122, 0))
    thigh = lap(0); a0, a1 = 1.15, 1.58; f0, f1 = int(round(a0 * FPS)), int(round(a1 * FPS)); hd = dict(f=(-.30, -.75, -.60), p=(-.05, .55, -.85)); W = lambda k, up=0: thigh[k] + (.03, .06, .03) + (0, -up * .5, up)
    gesture(m, "Left", {0: None, .30: dict(w=(.24, -.16, -.52), e=(.75, .6, -.2), f=(.1, -.7, -.7), p=(-.6, .1, -.6)), .88: dict(s="world", w=thigh[26] + (.13, -.12, .36), e=(.9, .45, .1), f=(-.1, -.9, .35), p=(-.15, -.15, -1)), a0: dict(hd, s="world", w=W(f0), e=(.95, .35, .15)), a0 + .20: dict(s="world", w=W(f0 + 6) + (.05, -.05, .19), e=(.95, .4, .1), f=(-.2, -.95, .1), p=(-.1, -.1, -1)), a1: dict(hd, s="world", w=W(f1), e=(.95, .35, .15)), 1.72: dict(hd, s="world", w=W(f1 + 4) + (.02, 0, .05), e=(.95, .35, .1)),
        2.17: dict(w=(.09, -.56, .16), e=(.6, .45, -.65), f=(.26, -1, .22), p=(-.25, -.1, -1)), 2.62: dict(w=(.07, -.585, .10), e=(.6, .45, -.65), f=(.26, -1, .12), p=(-.2, -.1, -1)), 3.02: None, 3.2: None}, live=.5, smooth=.5, lags=(0, .6, 1.2))
    w = sum(ss((t - a + .05) / .05) * (1 - ss((t - a - .05) / .06)) for a in (a0, a1)); touch(m, "Left", thigh, np.clip(w, 0, 1), PALM["Left"])
    fingers_to(m, "Left", OPEN, sum(bump(t, a, .22, .22) for a in (a0, a1)).clip(0, 1) * .8); fingers_to(m, "Left", POINT, c({0: 0, 1.92: 0, 2.14: 1, 2.66: 1, 2.98: 0, 3.2: 0})); m.turn("LeftHand", turn3(6 * late(2) * ss((t - 2) / .2), 0, 0))
    hold.on_shoulder(m, late=2.0, bounce=sum(hold.hops(t, a + .05, .012 * k) for a, k in ha)); hold.mallet_free(m); hold.grip(m, slack=dict(Right=7)); hold.arms_free(m); live_fingers(m, "Left", k=4)
    m.jaw[:] = 3 + 12 * np.tanh((c({0: 0, .28: 4, .36: 4.5, .9: 4, 1.0: 2.5, 1.12: 4.5, 1.85: 3, 2.05: 2.5, 2.2: 4, 2.6: 2, 3.0: 0, 3.2: 0}) + 9 * late(.5)) / 9.5); eyes_on(m); pin(m, at=(0, -1), fade=9, knee=kn); m.notes["slaps_s"] = [a0, a1]; m.notes["ha_s"] = [a for a, _ in ha]; return m

# ---------------------------------------------------------------- flinch
def flinch():
    """.6 s, for the upper body, laid over whatever he does: the blow throws the chest back and round and the head whips after it (Stagger f0 to 19, Hit Flinch f8 to 34 pressed together), and before the chest is home the face is on you again. Hips, legs, right arm and mallet do not move against the chest, so no grip opens; the free arm trails so little that a second hand on the handle can be held by IK"""
    n = 19; t = np.arange(n) / FPS; c = lambda k: curve(k, t); m = stance(n); m.name = "flinch"; m.loop = False; st = stance(1); i2, ih = IX["Spine2"], IX["Head"]
    rel = lambda q: (q.D[:, IX["RightHand"]], q.head("RightHand")); D0, h0 = rel(st); dc, dR = D0[0].T @ (st.c[0] - h0[0]), D0[0].T @ st.Rm[0]
    back = play(REEL, {0: 0, .08: 4, .17: 8, .27: 12, .40: 16, .6: 19}, t); arch = play(FLINCH, {0: 8, .05: 11, .10: 14, .17: 17, .27: 22, .42: 30, .6: 36}, t); e = c({0: 1, .20: 1, .6: 0}); eh = c({0: 1, .15: 1, .33: .15, .42: 0, .6: 0}); B, A = curves(back, at=0), curves(arch, at=0); D = {}
    for b in SPINE: D[b] = part(B[b], .5 * e) @ part(A[b], .4 * e)
    for b in BOTH: D[b] = part(B[b], .22 * e) @ part(A[b], .15 * e)
    for b in ("Neck", "Head"): D[b] = part(B[b], .6 * eh) @ part(A[b], .35 * eh)
    wear(m, st, D, hips=False)
    # the captures throw the whole trunk, hips and all: his hips stay, so the spine does the hips' share too
    seen = lambda q: q.D[:, i2] @ q.D[0, i2].T; W = part(seen(arch), .42 * e) @ part(seen(back), .35 * e) @ st.D[0, i2]; keep = m.D[:, ih].copy()
    for b, k in (("Spine", .30), ("Spine1", .5), ("Spine2", 1.0)): m.turn(b, part(W @ T_(m.D[:, i2]), k))
    # head: whipped back a little less than the chest pulls it, tipped to his left away from the mallet, then at once on the prey
    H = mix(m.D[:, ih], keep, .55); H = turn3(c({0: 0, .1: 0, .2: 4, .3: 0, .6: 0}), 0, c({0: 0, .07: 2, .20: 15, .34: 2, .42: 0, .6: 0})) @ H; w = c({0: 0, .19: 0, .34: 1, .6: 1}); H = mix(H, np.broadcast_to(st.D[0, ih], (n, 3, 3)), w); C = H @ T_(m.D[:, ih]); m.turn("Neck", part(C, .4)); m.turn("Head", H @ T_(m.D[:, ih]))
    kick = c({0: 0, .13: 1, .30: -.4, .45: .1, .6: 0}); swing_arm(m, "Left", ahead=4.5 * kick, out=2.5 * kick, bend=4 * delay(kick, 1.5, False, .4)); fingers_to(m, "Left", OPEN, .5 * bump(t, .15, .12, .25))
    Dh, h = rel(m); m.c = h + Dh @ dc; m.Rm = Dh @ dR; m.jaw[:] = 3 + c({0: 0, .10: 8, .25: 3, .38: 5, .6: 0}); eyes_on(m); m.eyes *= c({0: 1, .05: .4, .15: .4, .28: 1, .6: 1})[:, None]; pin(m, at=(0, -1), fade=4, legs=False)
    q = np.einsum("fji,fj->fi", m.D[:, IX["RightHand"]], m.head("LeftHand") - m.head("RightHand")); m.notes["left_hand_off_its_rigid_place_mm"] = round(float(np.linalg.norm(q - q[0], axis=1).max() * 1000)); return m

ALL = dict(idle=idle, search=search, laugh=laugh, flinch=flinch)
if __name__ == "__main__":
    import strip, life; a = [q for q in sys.argv[1:] if not q.startswith("--")]
    for k in a or ALL:
        m = ALL[k](); m.save(); life.check(m); print("  notes", {q: v for q, v in m.notes.items() if q not in ("source",)}); print("  from stance mm", to_stance(m))
        if "--fast" not in sys.argv: print(strip.sheet(m, "s,f", 13, size=300))
        if "--video" in sys.argv: print(strip.video(m, loops=2 if m.loop else 3))
