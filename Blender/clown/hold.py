"""Hands and mallet. LIBRARY.md has an example for every function.

The mallet leads, the hands follow: a clip first gives the mallet a way through the world (m.mallet(c, Rm, ur, ul, lh), or on_shoulder / ride / drag / between / follow below), then grip(m) puts the fists on it.
Mallet space: z along the handle, + towards the head; x along the head; origin in the middle of the 1.165 m. Head from z .25 to .585 (centre .4175), clean pole for a fist from -.40 to +.115 (middle of the fist).
Fists sit with the thumb side towards the mallet's head, always, so no fade ever has to turn the mallet over in his hand.

grip() turns a hand freely round the handle ("roll", degrees; 0 = the fingers' bones run along the mallet's head) and swings the elbow about the line shoulder-wrist until the wrist is comfortable, for the whole clip at once
(a shortest way through all frames, so it never jumps), evens both out and solves the arm with a true elbow hinge. The fist's middle lies on the handle exactly wherever the arm is long enough."""
import os, json
import numpy as np
from scipy.ndimage import maximum_filter1d
import motion as M, feet
from motion import R, X, Y, Z, IX, TH, BH, BD, ss, unit, SIDES, FPS, Ro, T_, gsmooth, delay, per
HEAD_Z, HEAD_R, HEAD_L, BUTT = .4175, .1665, .3145, -.5825; UR, UL = .115, -.195; UR_CARRY = -.30          # carrying on the shoulder his right fist is at UR_CARRY
FIST_MOST, FIST_LEAST = .119, -.399               # a fist is .106 wide and has to stay on the bare pole
def _hands():
    """the hand sculptor's fist round the 42 mm handle, cache/hands_grip.json: where the handle's middle line runs (from the wrist, T-pose), its direction, and the turn of every finger bone (rotation vectors in degrees, for m.set_local). Without the file: numbers taken from it on Dec 29 and a fist of hand_shape()"""
    g = {"Left": np.array((.101, -.0259, -.0538)), "Right": np.array((-.101, -.0259, -.0538))}; k = {s: unit(TH[IX[s + "HandIndex1"]] - TH[IX[s + "HandPinky1"]]) for s, _ in SIDES}; t = {}; f = M.HERE + "/cache/hands_grip.json"; own = dict(Index=(64, 84, 44), Middle=(68, 88, 46), Ring=(72, 88, 46), Pinky=(74, 86, 44), Thumb=(30, 40, 44))
    for s, _ in SIDES:
        m = M.hand_shape(M.rest(1), s, own, .15, 1.0); t[s] = {b: Ro.from_matrix(m.local(b)[0]).as_rotvec(degrees=True) for b in M.NAMES if b.startswith(s + "Hand") and b[-1].isdigit()}
    if os.path.exists(f):
        try:
            d = json.load(open(f))
            for s, _ in SIDES: q = d[s.lower()]; h = q["handle"]["t_pose"]; v = {b: np.array(a, float) for b, a in q["fist"]["tpose_turns"].items()}; assert set(v) == set(t[s]); g[s], k[s], t[s] = np.array(h["from_wrist"], float), unit(h["direction"]), v
        except Exception as e: print("hold: cannot read cache/hands_grip.json (%r), own fist used" % e)
    return g, k, t
GRIP, K0, FIST = _hands()          # middle of the closed fist seen from the wrist in the T-pose; the handle's direction in the hand, little finger to index finger = towards the mallet's head; the fingers
def _frame(s, g): x = unit(X * g - (X * g @ K0[s]) * K0[s]); return np.stack([x, np.cross(K0[s], x), K0[s]], 1)
B0 = {s: _frame(s, g) for s, g in SIDES}           # the handle's axes in the T-pose hand at roll 0

# ---------------------------------------------------------------- where things are
def on_handle(m, u):
    """a point of the handle in the world (F,3); u = local z, number or per frame"""
    return m.c + m.Rm[:, :, 2] * np.broadcast_to(u, m.F)[:, None]
def head_of(m): return on_handle(m, HEAD_Z)
def fist_at(m, side):
    """middle of a closed fist (F,3)"""
    return m.point(side + "Hand", TH[IX[side + "Hand"]] + GRIP[side])
def turn_of(a, x):
    """the mallet's turn from the direction of its handle a (towards the head) and a direction x its head should lie along, as nearly as it can; (3,) or (F,3)"""
    z = unit(a); x = np.broadcast_to(np.asarray(x, float), z.shape); x = unit(x - (x * z).sum(-1, keepdims=True) * z); return np.stack([x, np.cross(z, x), z], -1)

# ---------------------------------------------------------------- the hands go to the mallet
EASY = dict(Right=(-.62, .30, -.72), Left=(.62, .20, -.76))          # where an elbow likes to point, in the chest's axes: out, a little back, down
PHI = np.arange(-180, 180, 6.0); PSI = np.arange(-60, 61, 15.0)
def _wrist(D, Dh, g):
    """bend (degrees), flexion, tilt towards the thumb, twist of a hand against its forearm; D, Dh world turns (...,3,3)"""
    q = Ro.from_matrix((T_(D) @ Dh).reshape(-1, 3, 3)).as_quat(); q *= np.where(q[:, 3:] < 0, -1, 1); n = np.maximum(np.hypot(q[:, 0], q[:, 3]), 1e-9); tw = 2 * np.degrees(np.arctan2(q[:, 0], q[:, 3])); c, s = q[:, 3] / n, q[:, 0] / n
    y, z, w = c * q[:, 1] + s * q[:, 2], c * q[:, 2] - s * q[:, 1], n; a = 2 * np.degrees(np.arctan2(np.hypot(y, z), w)); r = np.hypot(y, z) + 1e-12; sh = D.shape[:-2]; return a.reshape(sh), (g * a * y / r).reshape(sh), (-g * a * z / r).reshape(sh), (g * ((tw + 180) % 360 - 180)).reshape(sh)
def _way(C, loop, kp, ks):
    """cheapest way through the grid C (F, roll, swivel), rolls are a circle"""
    n = len(C); C = np.concatenate([C] * 3) if loop else C; P, S = C.shape[1:]; d = np.abs(np.arange(P)[:, None] - np.arange(P)); d = np.minimum(d, P - d).astype(float); Tp = kp * d ** 2; Ts = ks * (np.arange(S)[:, None] - np.arange(S)) ** 2.0; V = C[0]; back = []
    for f in range(1, len(C)):
        a = V[:, None, :] + Tp[:, :, None]; i = a.argmin(0); a = np.take_along_axis(a, i[None], 0)[0]; b = a[:, :, None] + Ts[None]; j = b.argmin(1); V = np.take_along_axis(b, j[:, None], 1)[:, 0] + C[f]; back.append((np.take_along_axis(i, j, 1), j))
    p, s = np.unravel_index(V.argmin(), V.shape); o = [(p, s)]
    for i, j in back[::-1]: p, s = i[p, s], j[p, s]; o.append((p, s))
    o = np.array(o[::-1]); a = np.degrees(np.unwrap(np.radians(PHI[o[:, 0]]))); b = PSI[o[:, 1]]; return (a[n:2 * n], b[n:2 * n]) if loop else (a, b)
def _pole(m, side, elbow):
    """elbow direction per frame: None = EASY, "as is" = where the capture has it, a vector (3,) in the chest's axes, or (F,3) in the world"""
    if isinstance(elbow, str): return M.elbow_of(m, side)
    e = np.asarray(EASY[side] if elbow is None else elbow, float); return unit(np.einsum("fij,j->fi", m.D[:, IX["Spine2"]], e)) if e.ndim == 1 else unit(e)
def _trunk(m, parts=("trunk", "neck")): return [(m.point(b, a0), m.point(b, a1), r) for n, b, a0, a1, r in CAPS if n in parts]
def girdle(m, side, point, most=16.0, w=1.0):
    """the shoulder goes along when the arm has to reach far: turns the collar bone towards point (F,3) by up to `most` degrees"""
    H = m.heads(); S, A = H[:, IX[side + "Shoulder"]], H[:, IX[side + "Arm"]]; rho = (np.linalg.norm(point - A, axis=1) - .06) / M.ARM; a = gsmooth(most * ss((rho - .78) / .30) * w, 1.5, m.loop); return m.turn(side + "Shoulder", M.about(np.cross(A - S, point - S), a))
def grip(m, elbow=None, roll=None, smooth=2.0, shoulder=16.0, squeeze=0.0, live=1.0, slack=None, calm=1.0, sides=("Right", "Left"), avoid=("trunk", "neck")):
    """puts the hands on the mallet where m.ur, m.ul and m.rh, m.lh say.
    elbow = {side: see _pole}, roll = {side: degrees on the handle, number or (F,)} to choose it yourself, smooth = frames both are evened out over, shoulder = most degrees the collar bone helps, squeeze = degrees added to all fingers (number or (F,)), live = size of the fingers' own small movement, calm = how unwilling elbow and grip are to swing over to a better place (3 = an elbow that wanders stays put, .2 = follows every whim).
    slack = {side: degrees, number or (F,)} the handle may lie across the fist when the wrist would bend too far: only for a mallet that hangs or drags in hooked fingers, 25 at most.
    avoid = bodies the forearms keep away from: add "thigh" when he works low between his knees.
    Writes m.notes["grip"] and m.grip[side] = dict(short (F,) metres, bend, twist (F,) degrees, roll). Call it after everything else that moves spine and shoulders"""
    assert m.armed, "give him the mallet first: m.mallet(c, Rm)"; m.grip = {}; note = {}
    for sd in sides:
        g = 1 if sd == "Left" else -1; w = np.clip(m.lh if sd == "Left" else m.rh, 0, 1); u = m.ul if sd == "Left" else m.ur
        if w.max() < 1e-3: continue
        p = on_handle(m, u); free = m.D.copy() if w.min() < 1 else None
        if free is not None: H = m.heads(); a, b, c = (IX[sd + q] for q in M.LIMB[1:]); W0, e0, h0 = H[:, c].copy(), M.elbow_of(m, sd), m.D[:, c].copy(); sh0 = H[:, a].copy()
        girdle(m, sd, p, shoulder, w); pole = _pole(m, sd, (elbow or {}).get(sd)); A = m.head(sd + "Arm")
        hand = lambda ph: m.Rm @ R(Z, ph) @ B0[sd].T; own = (roll or {}).get(sd)
        phis = PHI if own is None else None; grid = np.stack([m.Rm @ (R(Z, q) @ B0[sd].T) for q in PHI], 1) if own is None else hand(np.broadcast_to(own, m.F))[:, None]          # (F,P,3,3)
        wr = p[:, None] - grid @ GRIP[sd]; v = unit(wr - A[:, None]); q = pole[:, None] - (pole[:, None] * v).sum(-1, keepdims=True) * v; q = unit(q); s_ = np.cross(v, q); ps = np.radians(PSI); el = q[:, :, None] * np.cos(ps)[:, None] + s_[:, :, None] * np.sin(ps)[:, None]; n, P, S = m.F, grid.shape[1], len(PSI)
        _, mid, end, _, D2 = M.bow(m, sd, np.repeat(wr[:, :, None], S, 2).reshape(n, P * S, 3), el.reshape(n, P * S, 3)); bend, flex, tilt, twist = _wrist(D2, np.repeat(grid[:, :, None], S, 2).reshape(n, P * S, 3, 3), g); short = np.linalg.norm(end - np.repeat(wr[:, :, None], S, 2).reshape(n, P * S, 3), axis=-1)
        C = ((flex + 8) / 38) ** 2 + ((tilt + 6) / 22) ** 2 + .5 * (twist / 65) ** 2 + 6 * np.maximum((bend - 42) / 12, 0) ** 2 + 6 * np.maximum((np.abs(twist) - 80) / 15, 0) ** 2 + (short / .010) ** 2 + np.tile((PSI / 42) ** 2, P)
        for a0, a1, r in _trunk(m, avoid): d = feet.seg_dist(mid, end, a0[:, None], a1[:, None])[0]; C = C + 3 * (np.maximum(r + .050 - d, 0) / .025) ** 2
        C = np.minimum(C, 400).reshape(n, P, S) * np.maximum(w, .02)[:, None, None]
        if own is None: ph, sw = _way(C, m.loop, 1.5 * calm, 2.0 * calm)
        else: ph = np.broadcast_to(np.asarray(own, float), (n,)).copy(); sw = _way(np.repeat(C, len(PHI), 1), m.loop, 0, 2.0 * calm)[1]
        if m.loop and smooth: d = ph[-1] - ph[0]; turnover = 360 * np.round(d / 360); ph = gsmooth(np.concatenate([ph - turnover, ph, ph + turnover]), smooth, False)[n:2 * n]; sw = gsmooth(sw, smooth, True)
        elif smooth: ph, sw = gsmooth(ph, smooth, False), gsmooth(sw, smooth, False)
        Dh = hand(ph); wr = p - Dh @ GRIP[sd]; v = unit(wr - A); q = unit(pole - (pole * v).sum(1, keepdims=True) * v); el = q * np.cos(np.radians(sw))[:, None] + np.cross(v, q) * np.sin(np.radians(sw))[:, None]
        for _ in range(4 if np.any((slack or {}).get(sd, 0)) else 0):          # hooked fingers: the hand gives way towards a straight wrist, the fist's middle stays on the handle
            D2 = M.bow(m, sd, wr, el)[4]; q = Ro.from_matrix(T_(D2) @ hand(ph)).as_quat(); q *= np.where(q[:, 3:] < 0, -1, 1); tw = Ro.from_quat(unit(np.stack([q[:, 0], 0 * q[:, 0], 0 * q[:, 0], q[:, 3]], 1) + (0, 0, 0, 1e-9))); sw_ = (Ro.from_quat(q) * tw.inv()).as_rotvec(degrees=True); b_ = np.linalg.norm(sw_, axis=1); k = gsmooth(np.minimum(slack[sd], np.maximum(b_ - 22, 0)), smooth, m.loop) / np.maximum(b_, 1e-6)
            Dh = D2 @ (Ro.from_rotvec(sw_ * (1 - k)[:, None], degrees=True) * tw).as_matrix(); wr = p - Dh @ GRIP[sd]
        if free is None: sh = M.reach(m, sd, wr, Dh, el)
        else:           # going to or leaving the handle: wrist, hand and elbow travel between the free arm and the grip
            sh = M.reach(m, sd, W0 + (m.head(sd + "Arm") - sh0) * (1 - w)[:, None] + (wr - W0) * w[:, None], M.mix(h0, Dh, w), e0 + (el - e0) * w[:, None]); k = ss(w / .2); D_ = m.D.copy()
            for i in M.DESC[IX[sd + "Arm"]]: m.D[:, i] = M.mix(free[:, i], D_[:, i], k)
        # fingers: closed where he holds, opening just before; a fist round a heavy thing is never still
        rs = np.random.RandomState(11 if g > 0 else 7); t = m.t; T = m.T if m.loop else 1e9; nz = lambda: sum(np.sin(2 * np.pi * (np.round(f_ * T) / T if m.loop else f_) * t + rs.uniform(0, 6.28)) for f_ in (.35, .9, 1.7)) / 1.7
        acc = np.linalg.norm(np.gradient(np.gradient(head_of(m), axis=0), axis=0), axis=1) * FPS ** 2 if n > 3 else np.zeros(n); load = np.tanh(gsmooth(acc, 1.5, m.loop) / 40); more = np.broadcast_to(squeeze, n) + live * (4 * load - 1.5); cl = ss((w - .5) / .5); k = ss(w / .5); own_ = {b: m.local(b) for b in FIST[sd]} if free is not None else None
        for f_ in M.FING:
            a = more + (live * 1.6 * nz() if n > 8 else 0)
            for j in range(3): b = "%sHand%s%d" % (sd, f_, j + 1); r = FIST[sd][b]; L = Ro.from_rotvec(np.outer((1 + a * ((.4, .3, .2) if f_ == "Thumb" else (.6, .7, .5))[j] / max(np.linalg.norm(r), 15)) * (.5 + .5 * cl), r), degrees=True).as_matrix(); m.set_local(b, L if own_ is None else M.mix(own_[b], L, k))
        bend, _, _, twist = _wrist(m.D[:, IX[sd + "ForeArm"]], m.D[:, IX[sd + "Hand"]], g); on = w > .999; m.grip[sd] = dict(short=sh, bend=bend, twist=twist, roll=ph, swivel=sw)
        if on.any(): note[sd] = dict(short_mm=round(float(sh[on].max()) * 1e3, 1), short_frame=int(np.argmax(np.where(on, sh, -1))), wrist_bend=(round(float(np.median(bend[on]))), round(float(bend[on].max()))), twist=(round(float(twist[on].min())), round(float(twist[on].max()))), roll=(round(float(ph[on].min())), round(float(ph[on].max()))), held=round(float(on.mean()), 2))
    m.notes["grip"] = note; return M.clean(m)

# ---------------------------------------------------------------- the mallet goes with a hand or with the body
def follow(m, ur=UR, roll=0.0, ul=UL, lh=0.0):
    """the other way round: the mallet sits rigid in the posed right hand. roll as in grip()"""
    Dh = m.D[:, IX["RightHand"]]; Rm = Dh @ B0["Right"] @ R(Z, -np.broadcast_to(np.asarray(roll, float), m.F)); u = per(ur, m.F); return m.mallet(fist_at(m, "Right") - Rm[:, :, 2] * u[:, None], Rm, u, ul, lh, 1.0)
def between(m, ur=UR, ul=UL, smooth=0.0):
    """the mallet lies in both captured fists: middle and direction from the two hands (the capture's own two-handed swing), its roll from the right hand. grip() then closes both hands on it"""
    a, b = fist_at(m, "Right"), fist_at(m, "Left"); z = unit(a - b) * np.sign(ur - ul); x = np.einsum("fij,j->fi", m.D[:, IX["RightHand"]], B0["Right"][:, 0]); Rm = turn_of(z, x); c = (a + b) / 2 - z * (ur + ul) / 2
    if smooth: c, Rm = gsmooth(c, smooth, m.loop), M.smooth_turns(Rm, smooth, m.loop)
    return m.mallet(c, Rm, ur, ul, 1.0, 1.0)
def pose_in(m, bone="Spine2", frame=0):
    """where the mallet is now, seen from a bone (T-pose coordinates): (middle, turn). ride() puts it back there on any other body"""
    i = IX[bone]; D = m.D[frame, i]; return D.T @ (m.c[frame] - m.heads()[frame, i]) + TH[i], D.T @ m.Rm[frame]
def ride(m, pose, bone="Spine2", late=2.0, stay=0.0, **hands):
    """the mallet goes with a bone, `late` frames behind it. pose = pose_in(...) or READY; stay 0..1 = how much of the bone's turning it does not take part in (its weight keeps it level). hands: ur, ul, lh"""
    i = IX[bone]; D = m.D[:, i]; c = m.point(bone, pose[0]); Rm = D @ pose[1]
    if stay: mean = Ro.from_matrix(Rm).mean().as_matrix(); Rm = M.mix(Rm, np.broadcast_to(mean, Rm.shape), stay)
    if late: at = m.f - late; Rm = M.turns_at(Rm, at % m.F if m.loop else np.clip(at, 0, m.F - 1), m.loop); c = delay(c, late, m.loop)
    return m.mallet(c, Rm, **hands)

def _pose(fist, along, lie, ur=UR): z = unit(np.array(along, float)); return np.array(fist, float) - z * ur, turn_of(z, np.array(lie, float))
READY = _pose((-.280, -.270, 1.742), (-.418, .903, .204), (-.42, .91, .10)); READY_ELBOW = dict(Right=(-.80, .35, -.45), Left=(.75, -.05, -.65))          # both hands, the mallet's head beside and behind the right shoulder: chase. Seen from Spine2
def ready(m, late=1.0, stay=.1, hang_=.35, **hands):
    """two-handed carry of the chase: goes with the chest, a little behind it, and swings past (hang_ = share of the pendulum). Then grip(m, elbow=hold.READY_ELBOW)"""
    ride(m, READY, late=late, stay=stay, **{**dict(ur=UR, ul=UL, lh=1.0, rh=1.0), **hands})
    if hang_: f = on_handle(m, UR); R2 = hang_turn(m.Rm, 2.6, .45, m.loop); Rm = M.mix(m.Rm, R2, hang_); f2 = f + (hang(f, 3.2, .5, m.loop) - f) * hang_ * .6; m.mallet(f2 - Rm[:, :, 2] * m.ur[:, None], Rm)
    return m

# ---------------------------------------------------------------- over the right shoulder
SEAT = np.array((-.215, -.040, 1.866)); SEAT_ON = (("Spine2", .55), ("RightShoulder", .45)); OUTWARDS = 10.0          # where the handle's middle line crosses the shoulder, on the finished suit with the three layers of the ruff pressed flat between; T-pose coordinates.  OUTWARDS = degrees the handle always swings out behind him, so that the head stays clear of hair and head.  LEAD, 29 Dec 23:20: 4 cm higher and 10 degrees further out than before (the handle ran inside his shoulder on the finished suit). Rebuild every clip that carries the mallet on the shoulder; keep your own `turn` as it was, it is added
FIST_C = np.array((-.125, -.340, 1.735)); LIE = np.array((.75, .60, .20))                            # fist in front of the right chest (T-pose, on Spine2); LIE = direction the mallet's head lies along, chest axes
def seat(m): return sum(w * m.point(b, SEAT) for b, w in SEAT_ON)
def on_shoulder(m, late=2.0, fist=None, lie=None, bounce=0.0, ur=UR_CARRY, sway=1.0, lh=0.0, ul=-.395, turn=0.0):
    """carried over the right shoulder, one-handed (idle, patrol, search). The fist hangs on the chest, the handle rests on the shoulder, the head trails `late` frames: when the shoulder drops the mallet still floats for a moment, when it comes up it is pushed; it never sinks in.
    fist = shift of the fist against FIST_C (3,) or (F,3) in the chest's axes; lie = another direction of the head; bounce (F,) = metres the handle is lifted off the shoulder (see hops()); turn (F,) = degrees the handle swings outwards behind him; sway = size of the late part"""
    n = m.F; C = m.D[:, IX["Spine2"]]; f0 = m.point("Spine2", FIST_C) + np.einsum("fij,fj->fi", C, per(0.0 if fist is None else fist, n, 3)); s0 = seat(m); x0 = np.einsum("fij,fj->fi", C, per(LIE if lie is None else lie, n, 3)); up = unit(np.einsum("fij,j->fi", C, (0, -.25, 1.0)))
    a = s0 - f0; L = np.linalg.norm(a, axis=1); a = unit(a)
    a = np.einsum("fij,fj->fi", M.about(up, per(turn, n) + OUTWARDS), a)
    Rm = turn_of(a, x0); at = m.f - late; k = (lambda q: q % n) if m.loop else (lambda q: np.clip(q, 0, n - 1))
    if late and n > 3: Rl = M.turns_at(Rm, k(at), m.loop); Rm = M.mix(Rm, Rl, sway); s1 = s0 + (delay(s0, late, m.loop, .8) - s0) * sway; f1 = f0 + (delay(f0, late * .5, m.loop, .6) - f0) * sway
    else: s1, f1 = s0, f0
    # height of the handle over the seat: the late one, but never lower than the shoulder
    a = Rm[:, :, 2]; h = ((s1 - s0) * up).sum(1); h = .006 * np.logaddexp(0, h / .006) - .006 * np.log(2) + per(bounce, n); line = ((f1 + a * L[:, None] - s0) * up).sum(1); need = h - line; ax = np.cross(a, up); D = M.about(ax, np.degrees(np.arctan2(need, L))); Rm = D @ Rm; return m.mallet(f1 - Rm[:, :, 2] * ur, Rm, ur, ul, lh, 1.0)

# ---------------------------------------------------------------- weight: late, hanging, bouncing, dragged
def hang(x, freq=1.8, damp=.4, loop=True):
    """how a load follows what carries it (F,k): a damped pendulum driven at its root, so it comes later and swings past. Metres in, metres out. freq 1.5 = heavy and slow, 4 = light"""
    x = np.asarray(x, float); one = x.ndim == 1; x = x[:, None] if one else x; n = len(x); w0 = 2 * np.pi * freq
    if loop: a = x.mean(0); w = 2 * np.pi * np.fft.fftfreq(n, 1 / FPS)[:, None]; H = (w0 ** 2 + 2j * damp * w0 * w) / (w0 ** 2 - w ** 2 + 2j * damp * w0 * w); y = np.fft.ifft(np.fft.fft(x - a, axis=0) * H, axis=0).real + a
    else:
        y = np.empty_like(x); q, v = x[0].copy(), 0 * x[0]; y[0] = q; k = 16; h = 1 / FPS / k
        for f in range(1, n):
            xv = (x[f] - x[f - 1]) * FPS
            for j in range(k): r = x[f - 1] + (x[f] - x[f - 1]) * (j + 1) / k; v = v + h * (w0 ** 2 * (r - q) + 2 * damp * w0 * (xv - v)); q = q + h * v
            y[f] = q
    return y[:, 0] if one else y
def hang_turn(Rm, freq=2.2, damp=.5, loop=True):
    """the same for turns: the mallet's direction arrives late and swings past"""
    q, p = M._quats(Rm[:, None], loop); q = q[p:len(q) - p, 0]
    if loop and (q[0] * q[-1]).sum() < 0: raise ValueError("the mallet turns once round in this loop")
    return Ro.from_quat(unit(hang(q, freq, damp, loop))).as_matrix()
def hops(t, at, height, back=.35, count=3, loop=None):
    """heights (F,) of something that is thrown up by `height` metres at second `at` and hops on, each hop `back` as fast as the last: the mallet on his shoulder or on the floor"""
    t = np.asarray(t, float) - at; t = t % loop if loop else t; o = np.zeros(len(t)); v = np.sqrt(2 * 9.81 * height); t0 = 0
    for _ in range(count): d = 2 * v / 9.81; k = (t >= t0) & (t < t0 + d); u = t[k] - t0; o[k] = v * u - 4.905 * u * u; t0 += d; v *= back
    return o
def low_of(m):
    """lowest point of the mallet (F,)"""
    P, r = _mallet_pts(); return (np.einsum("fj,vj->fv", m.Rm[:, 2], P) + m.c[:, None, 2] - r).min(1)
def drag(m, fist, ur=-.36, trail=(-.30, 1, 0), lie=None, lift=0.0, out=.0, start=None):
    """the mallet is pulled along by the right hand, its head lying on the floor behind: fist (F,3) = way of the fist in the world. The head follows like a cart on a pole over a floor that runs back with m.speed, and always touches it.
    trail = direction from fist to head it starts with; out = metres the head stays to the right of his hips (.60 keeps it clear of the right boot when it lies across); lift (F,) = metres it is off the floor (hops()); lie = direction the head's length lies along, default across the way.
    The mallet is short: at a fist height of .90 the head is only .3 m behind the hand, so lean him to the right and hang the arm. Use grip(m, elbow={"Right": (-.5, .8, -.3)})"""
    n = m.F; P = per(fist, n, 3); L = HEAD_Z - ur; z = np.full(n, HEAD_R) + lift; lim = m.hips[:, 0] - out if out else np.full(n, 9.0); q = unit(np.array(trail, float) * (1, 1, 0)); first = P[0] * (1, 1, 0) + q * np.sqrt(max(L ** 2 - (P[0, 2] - z[0]) ** 2, .01)) if start is None else np.array(start, float) * (1, 1, 0); step = Y * (m.speed / FPS)
    for turn in range(5):          # the height of the head's middle depends on how it lies, and that on the height
        hd = first.copy(); o = np.empty((n, 3))
        for r in range(4 if m.loop else 1):
            for f in range(n):
                hd = hd + step * (1 if (f or r) else 0); hz = np.sqrt(max(L ** 2 - (P[f, 2] - z[f]) ** 2, .0025)); base = P[f] * (1, 1, 0)
                for _ in range(3):
                    hd = base + unit((hd - base) * (1, 1, 0)) * hz
                    if hd[0] > lim[f]: hd[0] = lim[f]
                o[f] = hd + Z * z[f]
        a = unit(o - P); q = .5 * np.arctan2(o[:, 0] - P[:, 0], np.maximum(o[:, 1] - P[:, 1], .15)); x = np.stack([np.cos(q), -np.sin(q), 0 * q], 1) if lie is None else per(lie, n, 3); Rm = turn_of(a, x); m.mallet(P - a * ur, Rm, ur, m.ul if m.armed else UL, m.lh if m.armed else 0.0, 1.0); e = low_of(m) - lift
        if np.abs(e).max() < 5e-4: break
        z = z - e
    return m

# ---------------------------------------------------------------- room: simple round bodies on the bones
def _bt(bone, x):
    """BIND point -> T-pose coordinates of a bone"""
    i = IX[bone]; return BD[i].T @ (np.asarray(x, float) - BH[i]) + TH[i]
def _caps():
    o = [("head", "Head", (0, -.075, 2.100), (0, -.005, 2.100), .112), ("head", "Head", (0, -.115, 2.02), (0, -.120, 1.905), .078), ("hair", "Head", (.140, .030, 2.12), (.130, .070, 2.03), .080), ("hair", "Head", (-.140, .030, 2.12), (-.130, .070, 2.03), .080), ("hair", "Head", (0, -.13, 2.235), (0, .03, 2.235), .032),
         ("neck", "Neck", TH[IX["Neck"]], TH[IX["Head"]], .070), ("trunk", "Spine2", (-.095, -.025, 1.66), (.095, -.025, 1.66), .140), ("trunk", "Spine1", (-.090, -.035, 1.50), (.090, -.035, 1.50), .145), ("trunk", "Spine", (-.090, -.030, 1.35), (.090, -.030, 1.35), .145), ("trunk", "Hips", (-.095, -.015, 1.17), (.095, -.015, 1.17), .145), ("shoulder", "RightShoulder", (-.150, -.035, 1.735), (-.235, -.035, 1.735), .068)]
    for s, g in SIDES: h = lambda b: TH[IX[s + b]]; o += [("thigh", s + "UpLeg", h("UpLeg") * .75 + h("Leg") * .25, h("Leg"), .105), ("shin", s + "Leg", h("Leg"), h("Foot") * .8 + h("Leg") * .2, .090), ("upper arm " + s, s + "Arm", h("Arm") * .9 + h("ForeArm") * .1, h("ForeArm"), .062), ("forearm " + s, s + "ForeArm", h("ForeArm"), h("Hand"), .050), ("hand " + s, s + "Hand", h("Hand") + g * X * .03, h("Hand") + g * X * .10, .040)]; o += [(n, b, a, c, r) for n, b, a, c, r in feet.boot_caps(s)]
    rf = np.load(M.HERE + "/cache/proto_ruffle.npz")["edge"]; k = rf.shape[1] // 16
    for i in range(16): q = rf[:, [(i * k + j) % rf.shape[1] for j in range(-k // 2, k // 2)]].mean(1); o.append(("ruffle", "Spine2", _bt("Spine2", q[14]), _bt("Spine2", q[-2]), .018))
    return [(n, b, np.asarray(a, float), np.asarray(c, float), r) for n, b, a, c, r in o]
CAPS = _caps()
def _mallet_pts():
    """points on the mallet with a radius each: the pole's middle line, rings and faces of the head"""
    p = [((0, 0, z), .024) for z in np.arange(BUTT + .025, .25, .045)]; a = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    for x in (-.30, -.20, -.10, 0, .10, .20, .30): p += [((x, .148 * np.cos(q), HEAD_Z + .148 * np.sin(q)), .014) for q in a]
    for x in (-.30, .30): p += [((x, r * np.cos(q), HEAD_Z + r * np.sin(q)), .014) for r, k in ((.0, 1), (.075, 2)) for q in a[::k]]
    return np.array([q for q, _ in p]), np.array([r for _, r in p])
def room(m, parts=None):
    """metres between the mallet and him: {part: (F,)} for head, hair, neck, ruffle, trunk, thigh, shin, boot, bulb, shaft, upper arm / forearm Left / Right and floor. Below 0 = it cuts in. On the ruffle up to -.035 is fine (cloth gives way), on trunk and thigh -.02 (baggy suit)"""
    P, r = _mallet_pts(); W = np.einsum("fij,vj->fvi", m.Rm, P) + m.c[:, None]; o = dict(floor=(W[..., 2] - r).min(1))
    for n, b, a, c, q in CAPS:
        if parts and n not in parts: continue
        A, B = m.point(b, a)[:, None], m.point(b, c)[:, None]; u = B - A; t = np.clip(((W - A) * u).sum(-1) / np.maximum((u * u).sum(-1), 1e-9), 0, 1); d = (np.linalg.norm(W - A - u * t[..., None], axis=-1) - r - q).min(1); o[n] = np.minimum(o[n], d) if n in o else d
    return o
_RF = {}
def _ruff():
    """the ruffle as 8 columns like the rig's bones Ruffle0..7: angle 22.5 + 45 i from straight ahead towards his left; root on the neck band, outward direction, hinge (a turn about it by + degrees presses the edge down), and how high the cloth stands along each column. BIND space"""
    if not _RF:
        e = np.load(M.HERE + "/cache/proto_ruffle.npz")["edge"]; mid = e[:3].mean((0, 1)); az = np.degrees(np.arctan2(*(e - mid)[..., :2].T * np.array((1, -1))[:, None, None])).T; c = 22.5 + 45 * np.arange(8); d = np.stack([np.sin(np.radians(c)), -np.cos(np.radians(c)), 0 * c], 1); near = lambda i: np.abs((az - c[i] + 180) % 360 - 180) < 15; root = np.array([e[:3][near(i)[:3]].mean(0) for i in range(8)]); rr = np.linspace(.04, .24, 11); el = np.empty((8, 11))
        for i in range(8): v = e[near(i)] - root[i]; r = v @ d[i]; z = v[:, 2]; ro = np.hypot(r, z); el[i] = [np.degrees(np.arctan2(z[k].mean(), r[k].mean())) if (k := np.abs(ro - q) < .015).any() else np.nan for q in rr]; k = np.isfinite(el[i]); el[i] = np.interp(rr, rr[k], el[i][k])
        _RF.update(mid=mid, ang=c, dir=d, root=root, hinge=np.cross(Z, d), rr=rr, el=el)
    return _RF
def ruffle_press(m, room=.012):
    """(F,8) degrees each ruffle column has to be pressed down so that the cloth lies under the mallet and not through it; 0 where nothing touches. For rigbones.world(): turn the column's joint by it about its hinge, on top of what shoulders and chin do"""
    q = _ruff(); out = np.zeros((m.F, 8))
    if not m.armed: return out
    P, r = _mallet_pts(); W = np.einsum("fij,vj->fvi", m.Rm, P) + m.c[:, None]; i2 = IX["Spine2"]; W = np.einsum("ij,fvj->fvi", BD[i2], np.einsum("fji,fvj->fvi", m.D[:, i2], W - m.heads()[:, None, i2])) + BH[i2]; az = np.degrees(np.arctan2(W[..., 0] - q["mid"][0], -(W[..., 1] - q["mid"][1])))
    for i in range(8):
        v = W - q["root"][i]; x, z = v @ q["dir"][i], v[..., 2]; ro = np.hypot(x, z); near = 1 - ss((np.abs((az - q["ang"][i] + 180) % 360 - 180) - 18) / 30); need = np.interp(ro, q["rr"], q["el"][i]) - np.degrees(np.arctan2(z, x)) + np.degrees(np.arcsin(np.clip((r + room) / np.maximum(ro, .03), 0, 1))); ok = (ro > .05) & (ro < .27) & (x > 0); out[:, i] = np.where(ok, np.maximum(need, 0) * (1 - ss((need - 62) / 20)) * near * (1 - ss((ro - .22) / .05)), 0).max(1)
    return gsmooth(out, 1.0, m.loop)
def ruffle_bend(co, press):
    """points of the ruffle (n,3) BIND with its columns pressed (8,) degrees: for the previews"""
    q = _ruff(); a = np.degrees(np.arctan2(co[:, 0] - q["mid"][0], -(co[:, 1] - q["mid"][1]))); k = ((a - 22.5) / 45) % 8; i = np.floor(k).astype(int) % 8; w = k - np.floor(k); s = ss((np.hypot(*(co - q["mid"])[:, :2].T) - .11) / .06); o = 0
    for j, u in ((i, 1 - w), ((i + 1) % 8, w)): o = o + (q["root"][j] + np.einsum("nij,nj->ni", M.about(q["hinge"][j], press[j] * s), co - q["root"][j])) * u[:, None]
    return o
def mallet_free(m, room_=0.0, smooth=2.0, most=.16, rounds=12, parts=dict(head=.012, hair=-.015, neck=.0, ruffle=-.040, shoulder=-.010, trunk=-.010, thigh=-.012, shin=.0, boot=.005, bulb=.005, shaft=.005)):
    """pushes a mallet track out of his body where it cuts in, evenly over the frames around: the fists' line moves, its direction stays. parts = metres that have to stay free. Before grip(). For a cut of a hand's breadth; a track that runs right through him has to be drawn anew. m.notes["mallet_pushed_mm"]"""
    P, r = _mallet_pts(); c0 = m.c.copy(); caps = [(m.point(b, a)[:, None], m.point(b, c)[:, None], q + parts[n] + room_) for n, b, a, c, q in CAPS if n in parts]; push = np.zeros((m.F, 3)); loc = np.einsum("fij,vj->fvi", m.Rm, P)
    for _ in range(rounds):
        W = loc + (c0 + push)[:, None]; add = np.zeros((m.F, 3)); deep = np.zeros(m.F)
        for A, B, q in caps:
            u = B - A; t = np.clip(((W - A) * u).sum(-1) / np.maximum((u * u).sum(-1), 1e-9), 0, 1); v = W - A - u * t[..., None]; d = np.linalg.norm(v, axis=-1); need = q + r - d; j = need.argmax(1); f = np.arange(m.F); n = need[f, j]; k = n > deep; add[k] = (v[f, j] / np.maximum(d[f, j], 1e-6)[:, None] * n[:, None])[k]; deep = np.maximum(deep, n)
        low = np.minimum((W[..., 2] - r).min(1), 0); add[:, 2] -= low
        if deep.max() < 1e-3 and low.min() > -1e-3: break
        push = push + .5 * add + .8 * gsmooth(add, smooth, m.loop); ln = np.linalg.norm(push, axis=1, keepdims=True); push = push * np.minimum(1, most / np.maximum(ln, 1e-9)); push = gsmooth(push, .5, m.loop)
    m.c = c0 + push; m.notes["mallet_pushed_mm"] = round(float(np.linalg.norm(push, axis=1).max()) * 1e3); return m
def arm_room(m):
    """metres between his forearms with hands and his own trunk, ruffle, head and thighs: {side: (F,)}"""
    o = {}
    for s, _ in SIDES:
        A = [(m.point(b, a), m.point(b, c), r) for n, b, a, c, r in CAPS if n in ("forearm " + s, "hand " + s)]; best = np.full(m.F, 9.0)
        for n, b, a, c, r in CAPS:
            if n in ("trunk", "head", "neck", "thigh"): p, q = m.point(b, a), m.point(b, c); best = np.minimum(best, np.min([feet.seg_dist(x, y, p, q)[0] - k - r for x, y, k in A], 0))
        o[s] = best
    return o
def arms_free(m, sides=("Left",), room=.0, smooth=2.0):
    """moves wrist and elbow of an arm out of trunk, thighs and head where the captured arm (made for a slimmer body) runs through the suit, as little as needed and evenly over the frames around, and solves the arm with a true elbow hinge. Frames in which the hand holds the mallet are left alone; the hand keeps its turn"""
    A = [(n, b, a, c, r) for n, b, a, c, r in CAPS if n in ("trunk", "head", "neck", "thigh")]
    for s in sides:
        g = 1 if s == "Left" else -1; h = IX[s + "Hand"]; Dh = m.D[:, h].copy(); W = m.head(s + "Hand"); E = m.head(s + "ForeArm"); W0, tip = W.copy(), m.point(s + "Hand", TH[h] + g * X * .10) - W; el = M.elbow_of(m, s); add = np.zeros(m.F); fr = 1 - np.clip(m.lh if g > 0 else m.rh, 0, 1) if m.armed else np.ones(m.F)
        out = np.einsum("fij,j->fi", m.D[:, IX["Spine2"]], (g * .8, -.6, 0)); eo = np.einsum("fij,j->fi", m.D[:, IX["Spine2"]], (g * 1., .35, 0))          # a hand in doubt goes outwards and to the front, an elbow outwards and back
        for _ in range(5):
            p = np.zeros((m.F, 3)); e = np.zeros(m.F)
            for n, b, a, c, r in A:
                P, Q = m.point(b, a), m.point(b, c)
                for x, k in ((W, .045), (W + tip, .035), ((W + E) / 2, .045)): u = Q - P; t = np.clip(((x - P) * u).sum(1) / (u * u).sum(1), 0, 1); v = x - P - u * t[:, None]; d = np.linalg.norm(v, axis=1); need = np.maximum(r + k + room - d, 0); w = unit(unit(v) * (1, 1, .3) + .5 * out); q = w * need[:, None]; big = need > np.linalg.norm(p, axis=1); p[big] = q[big]
                x = E; t = np.clip(((x - P) * (Q - P)).sum(1) / ((Q - P) ** 2).sum(1), 0, 1); d = np.linalg.norm(x - P - (Q - P) * t[:, None], axis=1); e = np.maximum(e, r + .055 + room - d)
            if np.abs(p).max() < 1e-3 and e.max() < 1e-3: break
            n_ = np.linalg.norm(p, axis=1); env = np.maximum(n_, gsmooth(maximum_filter1d(n_, 3, mode="wrap" if m.loop else "nearest"), smooth, m.loop)); dr = unit(gsmooth(p, smooth, m.loop) + p * 1e-3); W = W + (fr * np.where(env > 1e-6, env, 0))[:, None] * dr; add = add + fr * gsmooth(np.maximum(e, 0), smooth, m.loop); q = m.copy(); M.reach(q, s, W, None, unit(el + eo * np.minimum(add * 6, .8)[:, None])); E = q.head(s + "ForeArm")
        M.reach(m, s, W, Dh, unit(el + eo * np.minimum(add * 6, .8)[:, None])); m.notes["pushed_" + s] = round(float(np.linalg.norm(W - W0, axis=1).max()) * 1e3)
    return m
def caps_of(m, f, parts=("head", "hair", "ruffle", "trunk", "thigh")):
    """those bodies at frame f, for strip.cage: extra=lambda m, f: strip.cage(hold.caps_of(m, f))"""
    q = m.cut(f, f); return [(q.point(b, a)[0], q.point(b, c)[0], r) for n, b, a, c, r in CAPS if n in parts]

# ---------------------------------------------------------------- numbers and export
def check(m):
    """grips and mallet, measured on the finished clip: fist off the handle (mm), wrist bend, elbow bend and side, fists on bare pole, left hand in the zone where the game would pull it (12 to 25 cm from the handle while it is free), room to the body (mm), speed and highest point of the mallet"""
    r = {}; H = m.heads()
    for sd, g in SIDES:
        w = m.lh if sd == "Left" else m.rh; on = w > .999; a, b, c = (IX[sd + q] for q in M.LIMB[1:]); bend, _, _, tw = _wrist(m.D[:, b], m.D[:, c], g); u, v = unit(H[:, b] - H[:, a]), unit(H[:, c] - H[:, b]); hinge = np.einsum("fij,j->fi", m.D[:, a], Z) * g; el = np.degrees(np.arctan2((np.cross(u, v) * hinge).sum(1), (u * v).sum(1))) * -1; off = np.degrees(np.arcsin(np.clip(np.abs((v * hinge).sum(1)), 0, 1)))
        d = dict(elbow=(round(el.min()), round(el.max())), off_hinge=round(off[on].max(), 1) if on.any() else None)
        if on.any(): e = np.linalg.norm(fist_at(m, sd) - on_handle(m, m.ur if g < 0 else m.ul), axis=1); q = (m.ur if g < 0 else m.ul)[on]; d.update(off_mm=round(e[on].max() * 1e3, 1), off_frame=int(np.argmax(np.where(on, e, -1))), wrist=(round(np.median(bend[on])), round(bend[on].max())), wrist_frame=int(np.argmax(np.where(on, bend, -1))), twist=(round(tw[on].min()), round(tw[on].max())), on_pole=bool(q.min() >= FIST_LEAST and q.max() <= FIST_MOST))
        r[sd] = d
    fr = m.lh < 1e-3
    if fr.any(): e = np.linalg.norm(fist_at(m, "Left") - left_grip(m)[0], axis=1)[fr]; r["free_left_hand_nearest_cm"] = round(e.min() * 100, 1)
    ro = room(m); r["room_mm"] = {k: (round(v.min() * 1e3), int(v.argmin())) for k, v in ro.items() if v.min() < .12}; ar = arm_room(m); r["arm_room_mm"] = {k: (round(v.min() * 1e3), int(v.argmin())) for k, v in ar.items()}
    h = head_of(m); v = np.linalg.norm(np.diff(np.concatenate([h, h[:1]]) if m.loop else h, axis=0), axis=1) * FPS if m.F > 1 else np.zeros(1); P, q = _mallet_pts(); top = (np.einsum("fij,vj->fvi", m.Rm, P)[..., 2] + m.c[:, None, 2] + q).max(); r["mallet"] = dict(fastest=(round(v.max(), 1), int(v.argmax())), top=round(top, 2)); return r
PARK = HEAD_Z
def left_grip(m):
    """where the game's LeftGrip has to be (F,3) and how the left hand is turned there: on the handle at ul while the left hand holds; while it is free it waits in the mallet's head, so that a hand near the handle is not pulled to it"""
    w = np.clip(m.lh, 0, 1); u = m.ul + (PARK - m.ul) * (1 - ss(w)); Dh = m.D[:, IX["LeftHand"]]; loc = T_(m.Rm) @ Dh @ B0["Left"]; ph = np.degrees(np.unwrap(np.arctan2(loc[:, 1, 0], loc[:, 0, 0]))); on = w > .999; f = np.arange(m.F)
    ph = np.interp(f, f[on], ph[on], period=m.F if m.loop else None) if on.any() else np.zeros(m.F); return on_handle(m, u), m.Rm @ R(Z, ph) @ B0["Left"].T
_h = IX["RightHand"]; BIND_R = BD[_h] @ B0["Right"]; BIND_FIST = BH[_h] + BD[_h] @ GRIP["Right"]; BIND_C = BIND_FIST - BIND_R[:, 2] * UR          # the mallet in BIND: in his right fist, .115 up the handle. Mesh points: BIND_C + BIND_R @ local
def bones(m):
    """for rigbones.py: {bone: (turn from BIND (F,3,3), head (F,3))} in the world for Mallet (head of the bone = the handle at .115, tail towards the mallet's head) and LeftGrip (its turn is the left hand's)"""
    p, Dl = left_grip(m); return dict(Mallet=(m.Rm @ BIND_R.T, on_handle(m, UR)), LeftGrip=(Dl @ BD[IX["LeftHand"]].T, p))
def keys(m):
    """for the exporter, bone against parent in BIND axes: {bone: (turn (F,3,3), shift (F,3) from its rest place)}: Mallet against RightHand, LeftGrip against Mallet. World = parent: M_p @ turn, H_p + M_p @ (rest offset + shift)"""
    b = bones(m); Mh = m.D[:, _h] @ BD[_h].T; Hh = m.head("RightHand"); Mm, Hm = b["Mallet"]; Ml, Hl = b["LeftGrip"]; r1 = BIND_FIST - BH[_h]; r2 = BIND_R[:, 2] * (UL - UR); inv = lambda A, v: np.einsum("fji,fj->fi", A, v); return dict(Mallet=(T_(Mh) @ Mm, inv(Mh, Hm - Hh) - r1), LeftGrip=(T_(Mm) @ Ml, inv(Mm, Hl - Hm) - r2))
