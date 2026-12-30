"""Motion on the Clown's skeleton, in numpy. World metres, z up, he faces -y, his left is +x, 30 fps, in place. LIBRARY.md shows every function with an example.

A Motion is: D (F,52,3,3) = how far every bone is turned, in WORLD axes, from the T-pose; hips (F,3) = where the hips joint is; and the tracks of ANIM.md:
  c (F,3), Rm (F,3,3)   the mallet: middle and turn in the world (None = he has none)
  ur, ul (F,)           where his right and left fist hold the handle (local z, + = towards the mallet's head)
  lh, rh (F,)           how much each hand holds it, 0..1 (rh is 1 except at the end of the death)
  jaw (F,) degrees 0..14, eyes (F,2) yaw (+ = his left) and pitch (+ = down) in degrees, down {side: (F,) bool} = foot on the floor
Everything that changes time (sample, retime, shift, cut), side (mirror) or mixes (blend) and save/load carry the tracks along.
Order of work for a clip: trunk, hips, head -> feet (feet.py) -> mallet track -> hands (hold.py). Whatever turns a spine or shoulder bone after hold.grip() opens the grip.

From the Jailor's motion.py, clips_loco.py, clips_carry.py and clips_stand.py; one copy of each function lives here now."""
import os, json
import numpy as np
from scipy.spatial.transform import Rotation as Ro
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import gaussian_filter1d
import body, design
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); RAW = HERE + "/cache/mocap_raw/"; CLIPS = HERE + "/cache/clips/"
X, Y, Z = np.eye(3); FPS = 30.0; SIDES = (("Left", 1), ("Right", -1))
NAMES = body.NAMES; IX = body.IX; N = len(NAMES)
PAR = [IX[b[1].replace("mixamorig:", "")] if b[1] else -1 for b in body.BONES]
_T = body.t_pose(); TH = np.array([_T.heads["mixamorig:" + n] for n in NAMES]); TT = np.array([_T.tails["mixamorig:" + n] for n in NAMES]); TR = _T.R          # heads, tails and turns of the T-pose
_B = body.bind(); BH = np.array([_B.heads["mixamorig:" + n] for n in NAMES]); BT = np.array([_B.tails["mixamorig:" + n] for n in NAMES]); BD = _B.R @ TR.transpose(0, 2, 1)         # bind pose as turns from T
OFF = np.array([TH[i] - TH[PAR[i]] if PAR[i] >= 0 else TH[i] for i in range(N)])
def _under(i):
    o = [i]
    for j in range(i + 1, N):
        if PAR[j] in o: o.append(j)
    return o
DESC = [_under(i) for i in range(N)]
_len = lambda a, b: {s: float(np.linalg.norm(TH[IX[s + b]] - TH[IX[s + a]])) for s, _ in SIDES}
THIGH, SHIN, UARM, FARM = _len("UpLeg", "Leg"), _len("Leg", "Foot"), _len("Arm", "ForeArm"), _len("ForeArm", "Hand")
LEG = THIGH["Left"] + SHIN["Left"]; ARM = UARM["Left"] + FARM["Left"]; HIPZ = TH[0][2]; ANKLE = float(TH[IX["LeftFoot"]][2])
FING = ("Thumb", "Index", "Middle", "Ring", "Pinky"); TRUNK = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"); LIMB = ("Shoulder", "Arm", "ForeArm", "Hand")
UPPER = TRUNK[1:] + tuple(s + b for s, _ in SIDES for b in LIMB)

# ---------------------------------------------------------------- numbers and turns
def unit(v): v = np.asarray(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def ss(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def per(x, n, k=None):
    """a number, a vector or a curve -> one row per frame"""
    x = np.asarray(x, float); return np.broadcast_to(x, (n,) if k is None else (n, k)).copy()
def R(axis, deg):
    """turns about a fixed world axis; deg may be an array over frames"""
    return Ro.from_rotvec(np.multiply.outer(np.radians(np.asarray(deg, float)), unit(axis))).as_matrix()
def about(axis, deg):
    """turns about an axis that moves: axis (F,3), deg (F,) or number"""
    axis = unit(axis); return Ro.from_rotvec(axis * np.radians(np.broadcast_to(deg, len(axis)))[:, None]).as_matrix()
def onto(u, v):
    """smallest turn that carries direction u onto v (arrays over frames)"""
    u, v = np.broadcast_arrays(unit(u), unit(v)); c = np.cross(u, v); s = np.linalg.norm(c, axis=-1); a = np.arctan2(s, (u * v).sum(-1)); return Ro.from_rotvec((c / np.maximum(s, 1e-9)[..., None] * a[..., None]).reshape(-1, 3)).as_matrix().reshape(u.shape + (3,))
def turn3(pitch, yaw, roll):
    """yaw (to his left) outermost, then pitch (down), then roll (leaning to his left): he nods and tilts in the direction he is turned to"""
    p, y, r = np.broadcast_arrays(*[np.atleast_1d(np.asarray(q, float)) for q in (pitch, yaw, roll)]); return R(Z, y) @ R(X, p) @ R(Y, r)
def angles(D):
    """pitch, yaw, roll (F,3) of world turns, the inverse of turn3"""
    e = Ro.from_matrix(D).as_euler("ZXY", degrees=True); return np.stack([e[:, 1], np.degrees(np.unwrap(np.radians(e[:, 0]))), e[:, 2]], 1)
def mix(A, B, w):
    """part of the way from turn A to turn B; w scalar or per frame"""
    A, B = np.broadcast_arrays(A, B); d = Ro.from_matrix(A.transpose(0, 2, 1) @ B).as_rotvec() * np.broadcast_to(w, len(A))[:, None]; return A @ Ro.from_rotvec(d).as_matrix()
def gsmooth(x, s, loop): return gaussian_filter1d(np.asarray(x, float), s, axis=0, mode="wrap" if loop else "nearest") if s > 0 else np.asarray(x, float)
def T_(a): return np.swapaxes(a, -1, -2)
def clean(m):
    """true turns again: float32 captures plus many edits would let the fingers grow"""
    m.D = Ro.from_matrix(m.D.reshape(-1, 3, 3)).as_matrix().reshape(m.D.shape); return m

# ---------------------------------------------------------------- keyed curves
def curve(keys, t, loop=None):
    """smooth curve through {time: value}; values may be vectors. Monotone where the keys are, so no overshoot, and it stops at every turning point. loop = period"""
    k = sorted(keys); v = np.array([np.asarray(keys[a], float) for a in k])
    if loop: k2 = [a - loop for a in k] + k + [a + loop for a in k]; return PchipInterpolator(k2, np.concatenate([v, v, v]), axis=0)(np.asarray(t) % loop)
    return PchipInterpolator(k, v, axis=0)(np.clip(t, k[0], k[-1])) if len(k) > 1 else np.broadcast_to(v[0], np.shape(t) + v[0].shape).copy()
def spl(keys, t, loop=None):
    """the same with flowing speed: moves run through the keys and swing a little past them; two equal keys make a hold"""
    k = sorted(keys); v = np.array([np.asarray(keys[a], float) for a in k])
    if loop: k2 = [a - loop for a in k] + k + [a + loop for a in k]; return CubicSpline(k2, np.concatenate([v, v, v]), axis=0)(np.asarray(t) % loop)
    return CubicSpline(k, v, axis=0, bc_type="clamped")(np.clip(t, k[0], k[-1]))
def turns_through(keys, t, loop=None):
    """smooth curve through {time: turn (3,3)}"""
    k = sorted(keys); q = np.array([Ro.from_matrix(np.asarray(keys[a]).reshape(3, 3)).as_quat() for a in k])
    for i in range(1, len(q)): q[i] *= -1 if q[i] @ q[i - 1] < 0 else 1
    if loop: e = -1 if q[0] @ q[-1] < 0 else 1; k = [a - loop for a in k] + k + [a + loop for a in k]; q = np.concatenate([q * e, q, q * e]); t = np.asarray(t) % loop
    return Ro.from_quat(unit(PchipInterpolator(k, q, axis=0)(np.clip(t, k[0], k[-1])))).as_matrix()
def warp(keys, t, loop=None, turn=None):
    """clock of a take: {second of the clip: frame of the capture}; smooth, never backwards. loop = seconds, turn = frames of one capture round"""
    k = sorted(keys); v = [float(keys[a]) for a in k]
    if loop: k, v = [a - loop for a in k] + k + [a + loop for a in k], [a - turn for a in v] + v + [a + turn for a in v]
    return PchipInterpolator(k, v)(np.clip(t, k[0], k[-1]))
def delay(x, frames, loop, soft=None):
    """the same movement, `frames` later (number or per frame) and a little softer: what is dragged along by something heavier. x (F,...)"""
    x = np.asarray(x, float); n = len(x); k = np.arange(n) - np.asarray(frames, float); a = np.concatenate([x, x, x]) if loop else x; k = k + n if loop else k
    y = np.stack([np.interp(k, np.arange(len(a)), q) for q in a.reshape(len(a), -1).T], 1).reshape(x.shape); return gsmooth(y, max(float(np.max(frames)) * .5, .6) if soft is None else soft, loop)
def _quats(D, loop):
    """quaternions without jumps of sign, padded at both ends of a loop: (F + 2p, n, 4), p"""
    q = Ro.from_matrix(D.reshape(-1, 3, 3)).as_quat().reshape(len(D), -1, 4)
    for f in range(1, len(q)): q[f] *= np.where((q[f] * q[f - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    if not loop: return q, 0
    p = min(len(q), 40); e = np.where((q[0] * q[-1]).sum(-1, keepdims=True) < 0, -1, 1); return np.concatenate([q[-p:] * e, q, q[:p] * e]), p
def turns_at(D, at, loop):
    """turns (F,...,3,3) at fractional frames, through a spline: a slowed capture gets no kinks at its own frames"""
    q, p = _quats(D, loop); return Ro.from_quat(unit(CubicSpline(np.arange(len(q)) - p, q, axis=0)(at)).reshape(-1, 4)).as_matrix().reshape((len(at),) + D.shape[1:])
def smooth_turns(D, sigma, loop):
    q, p = _quats(D, loop); q = unit(gsmooth(q, sigma, False)); q = q[p:len(q) - p]; return Ro.from_quat(q.reshape(-1, 4)).as_matrix().reshape(D.shape)

# ---------------------------------------------------------------- the clip
TRACKS = ("c", "Rm", "ur", "ul", "lh", "rh", "jaw", "eyes")
class Motion:
    def __init__(s, D, hips, loop=False, speed=0.0, name=""):
        s.D = np.array(D, float); s.hips = np.array(hips, float); s.loop = loop; s.speed = speed; s.name = name; s.notes = {}; n = len(s.D)
        s.c = s.Rm = s.ur = s.ul = s.lh = s.rh = None; s.jaw = np.zeros(n); s.eyes = np.zeros((n, 2)); s.down = None
    F = property(lambda s: len(s.D)); T = property(lambda s: (s.F if s.loop else s.F - 1) / FPS)
    t = property(lambda s: np.arange(s.F) / FPS); f = property(lambda s: np.arange(s.F, dtype=float)); ph = property(lambda s: np.arange(s.F) / (s.F if s.loop else max(s.F - 1, 1)))
    armed = property(lambda s: s.c is not None)
    def mallet(s, c, Rm, ur=None, ul=None, lh=None, rh=None):
        """give him the mallet: middle c (3,) or (F,3), turn Rm (3,3) or (F,3,3). What is left out stays as it was, or: right fist .115, left -.195, both hold"""
        n = s.F; s.c = per(c, n, 3); s.Rm = np.broadcast_to(np.asarray(Rm, float), (n, 3, 3)).copy()
        for k, v, d in (("ur", ur, .115), ("ul", ul, -.195), ("lh", lh, 1.0), ("rh", rh, 1.0)):
            if v is not None or getattr(s, k) is None: setattr(s, k, per(d if v is None else v, n))
        return s
    def _with(s, D, hips, fn, loop=None):
        """a new clip whose tracks are fn(name, track) of these"""
        m = Motion(D, hips, s.loop if loop is None else loop, s.speed, s.name); m.notes = json.loads(json.dumps(s.notes, default=str))
        for k in TRACKS:
            if getattr(s, k) is not None: setattr(m, k, np.array(fn(k, getattr(s, k)), float))
        if s.down is not None: m.down = {a: np.array(fn("down", v)) > .5 for a, v in s.down.items()}
        return m
    def copy(s): return s._with(s.D, s.hips, lambda k, v: v)
    def heads(s):
        H = np.empty((s.F, N, 3)); H[:, 0] = s.hips
        for i in range(1, N): p = PAR[i]; H[:, i] = H[:, p] + s.D[:, p] @ OFF[i]
        return H
    def head(s, bone): return s.heads()[:, IX[bone]]
    def point(s, bone, x):
        """where a point given in T-pose world coordinates and stuck to a bone goes"""
        i = IX[bone]; return s.heads()[:, i] + s.D[:, i] @ (np.asarray(x, float) - TH[i])
    def turn(s, bone, R_, keep=()):
        """turn a bone and everything under it about its joint, in world axes; bones in keep (and what hangs on them) hold their own direction"""
        i = IX[bone]; R_ = np.broadcast_to(R_, (s.F, 3, 3)); k = {}
        for b in keep: k.update({j: s.D[:, j].copy() for j in DESC[IX[b]]})
        s.D[:, DESC[i]] = np.einsum("fij,fbjk->fbik", R_, s.D[:, DESC[i]])
        for j, v in k.items(): s.D[:, j] = v
        return s
    def local(s, bone):
        """turn against the parent (hips: against the world)"""
        i = IX[bone]; return s.D[:, i].copy() if PAR[i] < 0 else T_(s.D[:, PAR[i]]) @ s.D[:, i]
    def set_local(s, bone, L, keep=()):
        """give a bone's turn relative to its parent; everything under it follows"""
        i = IX[bone]; L = np.broadcast_to(L, (s.F, 3, 3)); new = L if PAR[i] < 0 else s.D[:, PAR[i]] @ L; return s.turn(bone, new @ T_(s.D[:, i]), keep)
    def soften(s, bone, k):
        """scale a bone's movement about its own average (k = 1 keeps it, 0 freezes it), children follow"""
        L = s.local(bone); a = Ro.from_matrix(L).mean().as_matrix(); return s.set_local(bone, mix(np.broadcast_to(a, L.shape), L, k))
    # ---- time
    def sample(s, at):
        """a new clip: this one at fractional frames, through splines"""
        at = np.asarray(at, float); n = s.F
        if n == 1: at = np.zeros(len(at))
        at = at % n if s.loop else np.clip(at, 0, n - 1)
        def go(k, v):
            if n == 1: return np.repeat(v, len(at), 0)
            if k == "Rm" or k == "D": return turns_at(v, at, s.loop)
            if k in ("c", "hips"): q = np.concatenate([v[-6:], v, v[:6]]) if s.loop else v; return CubicSpline(np.arange(len(q)) - (6 if s.loop else 0), q, axis=0)(at)
            if k == "down": return np.asarray(v)[np.round(at).astype(int) % n]
            q = np.concatenate([v, v[:1]]) if s.loop else v; return np.stack([np.interp(at, np.arange(len(q)), a) for a in q.reshape(len(q), -1).T], 1).reshape((len(at),) + v.shape[1:])
        return s._with(go("D", s.D), go("hips", s.hips), go)
    def retime(s, seconds=None, warp=None):
        """new length; warp maps 0..1 of the new clip to 0..1 of the old one"""
        n = int(round(seconds * FPS)) if s.loop else int(round(seconds * FPS)) + 1; u = np.arange(n) / (n if s.loop else n - 1); u = warp(u) if warp else u; return s.sample(u * (s.F if s.loop else s.F - 1))
    def shift(s, frames):
        """a loop that starts `frames` later in its round (whole frames: exact)"""
        k = int(frames); assert s.loop and k == frames; r = lambda a: np.roll(a, -k, 0); return s._with(r(s.D), r(s.hips), lambda q, v: r(v))
    def cut(s, first=0, last=None, loop=False):
        """frames first..last, both included"""
        q = slice(first, None if last is None else last + 1); return s._with(s.D[q], s.hips[q], lambda k, v: v[q], loop)
    def mirror(s):
        """left and right exchanged. The fists change places too: after mirroring a one-handed carry give new ur, ul, lh and call hold.grip again"""
        M = np.diag((-1., 1, 1)); j = [IX[n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")] for n in NAMES]; m = s._with(M @ s.D[:, j] @ M, s.hips * (-1, 1, 1), lambda k, v: v)
        if s.armed: m.c = s.c * (-1, 1, 1); m.Rm = M @ s.Rm @ M; m.ur, m.ul, m.rh, m.lh = s.ul.copy(), s.ur.copy(), s.lh.copy(), s.rh.copy()
        m.eyes = s.eyes * (-1, 1)
        if s.down: m.down = dict(Left=s.down["Right"].copy(), Right=s.down["Left"].copy())
        return m
    def smooth(s, sigma, bones=None):
        """evens out the world turns of these bones (all: None). Not after hold.grip, not for legs with planted feet"""
        k = list(range(N)) if bones is None else [IX[b] for b in bones]; s.D[:, k] = smooth_turns(s.D[:, k], sigma, s.loop); return s
    # ---- skinning
    def matrices(s):
        """turns and shifts that carry BIND points: x -> M[f, b] @ x + t[f, b]"""
        H = s.heads(); M = s.D @ T_(BD); return M, H - np.einsum("fbij,bj->fbi", M, BH)
    def skin(s, x, W, frames=None):
        M, t = s.matrices(); fr = range(s.F) if frames is None else frames; out = np.empty((len(fr), len(x), 3))
        for i, k in enumerate(fr): out[i] = np.einsum("vij,vj->vi", np.tensordot(W, M[k], 1), x) + W @ t[k]
        return out
    def save(s, path=None):
        path = path or CLIPS + "%s.npz" % s.name; os.makedirs(os.path.dirname(path), exist_ok=True); k = {q: getattr(s, q) for q in TRACKS if getattr(s, q) is not None}
        if s.down is not None: k.update({"down_" + a: v for a, v in s.down.items()})
        tmp = path[:-4] + ".tmp.npz"; np.savez(tmp, D=s.D, hips=s.hips, loop=s.loop, speed=s.speed, name=s.name, notes=json.dumps(s.notes, default=str), **k); os.replace(tmp, path); return path

def load(name):
    """a finished clip, as it was made"""
    d = np.load(name if name.endswith(".npz") else CLIPS + "%s.npz" % name); m = Motion(d["D"], d["hips"], bool(d["loop"]), float(d["speed"]), str(d["name"])); m.notes = json.loads(str(d["notes"]))
    for k in TRACKS:
        if k in d.files: setattr(m, k, d[k].astype(float))
    if "down_Left" in d.files: m.down = {s: d["down_" + s] for s, _ in SIDES}
    return m
def rest(n=2):
    """the T-pose"""
    return Motion(np.tile(np.eye(3), (n, N, 1, 1)), np.tile(TH[0], (n, 1)))
def freeze(m, frame=0, n=2, loop=False):
    """one frame held for n frames"""
    r = lambda a: np.repeat(np.asarray(a)[frame:frame + 1] if frame != -1 else np.asarray(a)[-1:], n, 0); return m._with(r(m.D), r(m.hips), lambda k, v: r(v), loop)
def blend(a, b, w):
    """per-frame mix of two clips of equal length, tracks too. A mixed grip is no grip: call hold.grip afterwards"""
    w = np.broadcast_to(np.asarray(w, float), a.F); D = np.empty_like(a.D); k = lambda v: w.reshape((-1,) + (1,) * (v.ndim - 1))
    for i in range(N): D[:, i] = mix(a.D[:, i], b.D[:, i], w)
    m = a._with(D, a.hips + (b.hips - a.hips) * w[:, None], lambda q, v: v)
    for q in TRACKS:
        u, v = getattr(a, q), getattr(b, q)
        if u is None or v is None: setattr(m, q, None if u is None and v is None else np.array(v if u is None else u))
        else: setattr(m, q, mix(u, v, w) if q == "Rm" else u + (v - u) * k(u))
    if a.down and b.down: m.down = {s: np.where(w < .5, a.down[s], b.down[s]) for s in a.down}
    return m

# ---------------------------------------------------------------- captures
def take(key, loop=False, legs=True, first=0, last=None):
    """a motion capture take on his skeleton: every limb gets the source's direction, hips scaled by leg length.
    Files whose arms rest more than 15 degrees away from the T-pose are repaired (notes["rest_arms"] = how far off they were): the directions are then exact, the twist about each bone nearly"""
    d = np.load(RAW + key + ".npz"); n = [x.split(":")[-1].split("|")[-1] for x in d["names"]]; ix = {q: i for i, q in enumerate(n)}; rh = d["rest_head"].astype(float); rm = d["rest_mat"][:, :3, :3].astype(float); rm = rm / np.linalg.norm(rm, axis=1, keepdims=True)
    R_ = d["rot"].astype(float)[first:last]; H = d["head"].astype(float)[first:last]; F = len(R_)
    if loop and np.linalg.norm(H[-1] - H[0], axis=1).max() < .03: R_, H = R_[:-1], H[:-1]; F -= 1
    D = np.tile(np.eye(3), (F, N, 1, 1))
    for i, b in enumerate(NAMES):
        if b in ix: D[:, i] = R_[:, ix[b]] @ rm[ix[b]].T
        elif PAR[i] >= 0: D[:, i] = D[:, PAR[i]]
    src = lambda a, b: rh[ix[b]] - rh[ix[a]]; off = {}
    for sd, _ in SIDES:
        if sd + "ForeArm" not in ix: continue
        off[sd] = max(float(np.degrees(np.arccos(np.clip(unit(TH[IX[sd + b]] - TH[IX[sd + a]]) @ unit(src(sd + a, sd + b)), -1, 1)))) for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand")))
        if off[sd] > 15:
            hand_to = next(sd + q for q in ("HandMiddle1", "HandIndex1") if sd + q in ix)
            for a, b in (("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Hand", hand_to[len(sd):])):
                i = IX[sd + a]; q = onto(TH[IX[sd + b]] - TH[i], src(sd + a, sd + b)); D[:, i] = D[:, i] @ q
                if a == "Hand": k = [j for j in DESC[i] if j != i]; D[:, k] = D[:, k] @ q
    if legs:            # same limb directions as the source although his own legs stand wider and his feet turn out
        for sd, _ in SIDES:
            for a, b in (("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase")):
                i, j = IX[sd + a], IX[sd + b]; u = TH[j] - TH[i]; v = src(sd + a, sd + b)
                if a == "Foot": u, v = u * (1, 1, 0), v * (1, 1, 0)
                D[:, i] = D[:, i] @ onto(u, v)
            D[:, IX[sd + "ToeBase"]] = D[:, IX[sd + "ToeBase"]] @ onto((TH[IX[sd + "ToeBase"]] - TH[IX[sd + "Foot"]]) * (1, 1, 0), src(sd + "Foot", sd + "ToeBase") * (1, 1, 0))
    sl = np.linalg.norm(src("LeftUpLeg", "LeftLeg")) + np.linalg.norm(src("LeftLeg", "LeftFoot")); k = LEG / sl; floor = 0.0 if rh[ix["LeftFoot"]][2] > 0 else rh[ix["LeftToeBase"]][2] - .0115
    hipj = lambda q: (q[..., ix["LeftUpLeg"], :] + q[..., ix["RightUpLeg"], :]) / 2; ours = (TH[IX["LeftUpLeg"]] + TH[IX["RightUpLeg"]]) / 2 - TH[0]
    ank = rh[ix["LeftFoot"]][2] - floor; h = hipj(H); h = np.stack([h[:, 0] * k, h[:, 1] * k, (h[:, 2] - ank) * k + ANKLE], 1); m = Motion(D, h - D[:, 0] @ ours, loop, 0, key)
    m.notes = dict(source=key, leg_scale=float(k), rest_arms={a: round(v) for a, v in off.items()}); return clean(m)

# ---------------------------------------------------------------- the capture is the motion: worn over his own pose, bent, mixed
def curves(m, bones=("Hips",) + UPPER, at=None):
    """what a capture does with every joint: {bone: (F,3,3)} its turn against the parent, seen from its own average (at = a frame: seen from that frame, for clips that start in a given pose)"""
    o = {}
    for b in bones: L = m.local(b); o[b] = L @ (Ro.from_matrix(L).mean().as_matrix() if at is None else L[at]).T
    return o
def part(D, w):
    """a share w (number or per frame) of a movement; more than 1 enlarges it"""
    return Ro.from_rotvec(Ro.from_matrix(D).as_rotvec() * np.broadcast_to(w, (len(D),))[:, None]).as_matrix()
def together(*cw):
    """several captures of the same steps in one: (curves, weight per frame) pairs, the first one is the base"""
    o = {b: v.copy() for b, v in cw[0][0].items()}
    for c, w in cw[1:]:
        for b in o:
            if b in c: o[b] = mix(o[b], c[b], w)
    return o
def on_top(D, E, k=1.0):
    """a second movement E added on top of D, k of its size: number, per frame, or {bone: k, None: default}"""
    return {b: v @ part(E[b], k.get(b, k.get(None, 0)) if isinstance(k, dict) else k) if b in E else v for b, v in D.items()}
def wear(m, base, D, bones=UPPER, hips=True):
    """his body, the captured movement: every joint stands where `base` (one pose or a slow motion, for example stance()) has it and moves as D = curves(...) says. The legs keep their directions"""
    B = lambda b: np.broadcast_to(base.local(b)[:1] if base.F != m.F else base.local(b), (m.F, 3, 3))
    if hips: m.turn("Hips", D["Hips"] @ B("Hips") @ T_(m.D[:, 0]), keep=("LeftUpLeg", "RightUpLeg"))
    for b in bones:
        if b in D: m.set_local(b, D[b] @ B(b))
    return m
def swing(L):
    """a joint's curve as its mean and how far it is turned from it, a vector in its own axes"""
    a = Ro.from_matrix(L).mean().as_matrix(); return a, Ro.from_matrix(a.T @ L).as_rotvec()
def offs(m, b, axis, deg):
    """a constant (or slow) turn laid under a joint's captured movement, in the joint's own T-pose axes. An arm lies along x there: Z = forward and back, Y = up and down, X = twist"""
    return m.set_local(b, m.local(b) @ R(axis, np.broadcast_to(np.asarray(deg, float), m.F)))
def borrow(m, b, bones, w):
    """in these joints a share w (F,) of the movement comes from another capture of the same steps; the mean pose stays"""
    for j in bones: a, v = swing(m.local(j)); _, u = swing(b.local(j)); m.set_local(j, a @ Ro.from_rotvec(v + (u - v) * np.broadcast_to(w, m.F)[:, None]).as_matrix())
    return m
def amp(m, bones, k):
    """larger or smaller captured movement about its own mean; k a number or per frame"""
    for j in bones: a, v = swing(m.local(j)); m.set_local(j, a @ Ro.from_rotvec(v * np.broadcast_to(k, m.F)[:, None]).as_matrix())
    return m
def lag(m, b, frames):
    """overlap: this joint's own movement comes later by so many frames (number or per frame)"""
    at = m.f - frames; return m.set_local(b, turns_at(m.local(b), at % m.F if m.loop else np.clip(at, 0, m.F - 1), m.loop))
def strides(key, lands, F, down):
    """a loop of len(down) strides out of a one-stride capture. lands = captured frames where the left and the right heel meet the floor, down = [(left, right), ...] frames of the clip where they shall.
    Time runs a little unevenly in between, so uneven steps cost nothing. Give every capture that is mixed into one clip the same `down`"""
    m = take(key, True) if isinstance(key, str) else key; n = m.F; o, c = [], []
    for s, (a, b) in enumerate(down): o += [a, b]; c += [lands[0] + s * n, lands[1] + s * n + (n if lands[1] < lands[0] else 0)]
    rate = len(down) * n / F; f = np.arange(F); d = curve({a: b - a * rate for a, b in zip(o, c)}, f, loop=F); r = m.sample(f * rate + d); r.at = (f * rate + d) % n; return r

# ---------------------------------------------------------------- arms and legs
def _seat(m, i, D): m.D[:, DESC[i]] = np.einsum("fij,fbjk->fbik", D @ T_(m.D[:, i]), m.D[:, DESC[i]])
def bow(m, side, wrist, elbow, soft=.985):
    """where elbow and wrist of a two-bone arm come to lie, without moving anything: A, elbow, wrist, turns of upper arm and forearm (elbow = a true hinge). Works on (F,3) or (F,k,3) targets"""
    g = 1 if side == "Left" else -1; la, lb = UARM[side], FARM[side]; A = m.head(side + "Arm"); wrist = np.asarray(wrist, float); A = A.reshape((A.shape[0],) + (1,) * (wrist.ndim - 2) + (3,)); v = wrist - A; d = np.linalg.norm(v, axis=-1); far = la + lb; k = soft * far
    d2 = np.where(d > k, k + (far - k) * (1 - np.exp(-(d - k) / (far - k))), d); d2 = np.maximum(d2, abs(la - lb) + .06); u = v / np.maximum(d, 1e-9)[..., None]; e = np.broadcast_to(np.asarray(elbow, float), u.shape); p = unit(e - (e * u).sum(-1, keepdims=True) * u)
    x = (la ** 2 - lb ** 2 + d2 ** 2) / (2 * d2); y = np.sqrt(np.maximum(la ** 2 - x ** 2, 0)); mid = A + u * x[..., None] + p * y[..., None]; end = A + u * d2[..., None]; nrm = unit(np.cross(u, p)) * g; out = []
    for fr, to in ((A, mid), (mid, end)): ax = unit(to - fr) * g; out.append(np.stack([ax, np.cross(nrm, ax), nrm], -1))          # columns: where T-pose x, y, z go
    return A, mid, end, out[0], out[1]
def reach(m, side, wrist, hand=None, elbow=None):
    """arm onto a wrist target with a true elbow hinge (T-pose: arm along x, elbow tip backwards). hand = world turn of the hand (None: as it is), elbow = world direction of the elbow tip (None: where it points now).
    Returns how far the wrist stays short of the target (F,) metres"""
    n = m.F; a, b, c = (IX[side + q] for q in LIMB[1:]); hand = m.D[:, c].copy() if hand is None else np.broadcast_to(hand, (n, 3, 3)); wrist = per(wrist, n, 3); elbow = elbow_of(m, side) if elbow is None else elbow
    _, _, end, D1, D2 = bow(m, side, wrist, elbow); _seat(m, a, D1); _seat(m, b, D2); _seat(m, c, hand); return np.linalg.norm(end - wrist, axis=1)
def elbow_of(m, side):
    """where the elbow tip points now (F,3)"""
    H = m.heads(); a, b, c = (H[:, IX[side + q]] for q in LIMB[1:]); u = unit(c - a); k = b - a; k = k - (k * u).sum(1, keepdims=True) * u; back = m.D[:, IX[side + "Arm"]] @ Y; w = np.clip(np.linalg.norm(k, axis=1) / .045, 0, 1)[:, None]; return unit(unit(k) * w + back * (1 - w))
def swing_arm(m, side, ahead=0.0, out=0.0, bend=0.0, twist=0.0):
    """whole arm by angles on top of what it does, in the chest's axes: ahead, out to the side, more bend in the elbow, twist about its length (degrees, numbers or curves)"""
    n = m.F; g = 1 if side == "Left" else -1; b = lambda q: np.broadcast_to(np.asarray(q, float), (n,)); C = m.D[:, IX["Spine2"]]
    m.turn(side + "Arm", C @ R(Y, -g * b(out)) @ R(X, -b(ahead)) @ T_(C)); m.turn(side + "Arm", about(m.D[:, IX[side + "Arm"]] @ (X * g), g * b(twist))); return m.turn(side + "ForeArm", about(m.D[:, IX[side + "ForeArm"]] @ (Z * -g), b(bend)))
def leg(m, side, ankle, foot=None, knee=None):
    """leg onto an ankle target, no hinge (feet.solve_legs is the good one; this is for single corrections)"""
    H = m.heads(); a, b, c = (IX[side + q] for q in ("UpLeg", "Leg", "Foot")); end = m.D[:, c].copy() if foot is None else np.broadcast_to(foot, (m.F, 3, 3)).copy(); ankle = per(ankle, m.F, 3)
    if knee is None: u = unit(H[:, c] - H[:, a]); k = H[:, b] - H[:, a]; k = k - (k * u).sum(1, keepdims=True) * u; knee = unit(k) * np.minimum(np.linalg.norm(k, axis=1) / .045, 1)[:, None] + m.D[:, a] @ -Y * .15
    la, lb = THIGH[side], SHIN[side]; far = la + lb; v = ankle - H[:, a]; d = np.linalg.norm(v, axis=1); d2 = np.clip(d, abs(la - lb) + .02, far * .9995); u = v / d[:, None]; knee = np.broadcast_to(knee, u.shape); p = unit(knee - (knee * u).sum(1, keepdims=True) * u); x = (la ** 2 - lb ** 2 + d2 ** 2) / (2 * d2); K = H[:, a] + u * x[:, None] + p * np.sqrt(np.maximum(la ** 2 - x ** 2, 0))[:, None]; E = H[:, a] + u * d2[:, None]
    for i, j, fr, to in ((a, b, H[:, a], K), (b, c, K, E)): m.turn(NAMES[i], onto(m.D[:, i] @ (TH[j] - TH[i]), to - fr))
    _seat(m, c, end); return np.linalg.norm(E - ankle, axis=1)

# ---------------------------------------------------------------- the boot's marks on the floor
_SOLE = {}
def sole(side):
    """heel, ball and tip of the boot in the T-pose (z = 0), from design.BOOT: heel 7.5 cm behind the ankle, ball .24 and tip .375 ahead, front = very front .415"""
    if side not in _SOLE:
        g = 1 if side == "Left" else -1; fw = design.BOOT_FW * (g, 1, 1); A = TH[IX[side + "Foot"]] * (1, 1, 0); b = design.BOOT; _SOLE[side] = dict(heel=A - .075 * fw, ball=A + b["ball"] * fw, toe=A + .375 * fw, front=A + b["front"] * fw, back=A + b["back"] * fw, dir=fw, length=.52)
    return _SOLE[side]
def foot_yaw(D):
    """heading of a foot's turn in degrees; 0 = as in the T-pose, that is 24.7 degrees outwards already"""
    f = D @ -Y; return np.degrees(np.arctan2(f[:, 0], -f[:, 1]))

# ---------------------------------------------------------------- fingers
RELAX = dict(Index=(18, 28, 14), Middle=(24, 34, 18), Ring=(30, 38, 20), Pinky=(34, 40, 22), Thumb=(8, 14, 12)); FIST = dict(Index=(72, 88, 48), Middle=(76, 92, 50), Ring=(80, 92, 52), Pinky=(82, 92, 52), Thumb=(26, 38, 42))
OPEN = dict(Index=(-4, 6, 4), Middle=(-2, 8, 5), Ring=(0, 10, 6), Pinky=(2, 12, 6), Thumb=(-8, 0, 0)); CLAW = dict(Index=(2, 46, 30), Middle=(4, 48, 32), Ring=(8, 48, 32), Pinky=(12, 48, 32), Thumb=(0, 20, 20)); POINT = dict(Index=(-4, 4, 2), Middle=(62, 88, 40), Ring=(72, 92, 46), Pinky=(76, 92, 48), Thumb=(20, 40, 40))
DAINTY = dict(Index=(34, 44, 22), Middle=(22, 34, 18), Ring=(8, 22, 12), Pinky=(-10, 10, 6), Thumb=(18, 24, 18))          # a teacup hand: little finger out
SPREAD = dict(Index=-7, Middle=-1, Ring=5, Pinky=11)
flat = lambda c: np.array([np.broadcast_to(v, np.shape(c["Index"][0])) for f in FING for v in c[f]], float).T                       # finger curls as 15 numbers (per frame), so that they can be keyed: curve({0: flat(RELAX), .5: flat(OPEN)}, t)
def unflat(a): return {f: tuple(np.asarray(a, float)[..., 3 * i + j] for j in range(3)) for i, f in enumerate(FING)}
def curl_mix(a, b, w): return {k: tuple(np.asarray(p, float) + (np.asarray(q, float) - np.asarray(p, float)) * w for p, q in zip(a[k], b[k])) for k in a}
def hand_shape(m, side, curl, spread=.6, close=0.0):
    """bend the fingers: curl = {finger: (knuckle, middle, tip) degrees, numbers or curves}, spread 0..1. close = 1: every finger bends about its own knuckle line, so a fist shuts instead of the little finger hooking outwards"""
    g = 1 if side == "Left" else -1; n = m.F; w = np.broadcast_to(np.asarray(close, float), (n,))
    for f in FING:
        if f == "Thumb":
            for j in range(3): m.set_local("%sHandThumb%d" % (side, j + 1), R((.10, .55 * g, .83 * g), np.broadcast_to(curl[f][j], (n,))))
            continue
        v = TH[IX["%sHand%s3" % (side, f)]] - TH[IX["%sHand%s1" % (side, f)]]; a = np.degrees(np.arctan2(v[1] * g, v[0] * g)); ax = np.einsum("fij,j->fi", R(Z, a * w), Y) * g
        for j in range(3):
            L = about(ax if j else np.tile(Y * g, (n, 1)), np.broadcast_to(curl[f][j], (n,)))
            if j == 0: L = R(Z, SPREAD[f] * spread * g * (1 - w)) @ L @ R(Z, -a * w)
            m.set_local("%sHand%s%d" % (side, f, j + 1), L)
    return m
def fingers(m, side, curl, spread=.6): return hand_shape(m, side, curl, spread, 0.0)
def knead(m, side, amount, wave=2.5):
    """close (+) or open (-) the fingers by so many degrees at the middle joint on top of what they do; the little finger begins, the others follow `wave` frames apart (negative: the index finger begins)"""
    g = 1 if side == "Left" else -1; order = ("Pinky", "Ring", "Middle", "Index", "Thumb") if wave >= 0 else ("Index", "Middle", "Ring", "Pinky", "Thumb")
    for i, f in enumerate(order):
        a = delay(per(amount, m.F), abs(wave) * i, m.loop, 0)
        for j, k in enumerate((.8, 1.0, .6)): b = "%sHand%s%d" % (side, f, j + 1); m.set_local(b, R(Y * g if f != "Thumb" else (.10, .55 * g, .83 * g), a * k * (.4 if f == "Thumb" else 1)) @ m.local(b))
    return m
def live_fingers(m, side, open_=0.0, k=8.0, late=2.0):
    """fingers are thrown by the hand: they trail when the hand is pulled away and close when it slows down. The signal is the hand's own speed in the clip, so nothing repeats that does not repeat in the arm.
    open_ = degrees every joint is opened (+), k = degrees of movement, late = frames until the knuckles answer; tips and little finger come later still"""
    g = 1 if side == "Left" else -1; H = m.heads(); p = H[:, IX[side + "HandMiddle1"]] - H[:, IX["Spine2"]]; v = np.gradient(np.concatenate([p[-3:], p, p[:3]]), axis=0)[3:-3] if m.loop else np.gradient(p, axis=0); s = gsmooth((v * (m.D[:, IX[side + "Hand"]] @ -Z)).sum(1), 1.2, m.loop); s = s / max(np.abs(s).max(), 1e-6); o = np.broadcast_to(np.asarray(open_, float), (m.F,)); at = lambda d: delay(s, d, m.loop, 0)
    for a, (fi, more) in enumerate((("Index", 0), ("Middle", .4), ("Ring", .9), ("Pinky", 1.5))):
        for j, w in ((1, .8), (2, 1.0), (3, .7)): offs(m, "%sHand%s%d" % (side, fi, j), Y, -g * (o * w + k * w * (.8 + .15 * a) * at(late + more + .8 * (j - 1))))
    for j, w in ((2, .5), (3, .6)): offs(m, "%sHandThumb%d" % (side, j), (.10, .55 * g, .83 * g), -(o + k * at(late + .5 * j)) * w)
    return m

# ---------------------------------------------------------------- head and eyes
LOOK = 11.0                      # head pitch when he looks at the prey: bent a little forward, eyes up from under the brow. body.stand() has 18
def gaze(m, pitch=LOOK, yaw=0.0, roll=0.0, k=1.0, neck=.45):
    """send the head where these world angles say; the neck takes its share. k = how firmly (1 = locked: only for poses; the captured nodding is lost, use aim() in clips)"""
    i = IX["Head"]; G = np.broadcast_to(turn3(pitch, yaw, roll), (m.F, 3, 3)); goal = mix(m.D[:, i], G, k); I = np.tile(np.eye(3), (m.F, 1, 1)); m.turn("Neck", mix(I, goal @ T_(m.D[:, i]), neck)); return m.turn("Head", goal @ T_(m.D[:, i]))
def aim(m, pitch=LOOK, yaw=0.0, roll=0.0, sigma=7, neck=.45, k=1.0, life=1.0):
    """gaze for clips: only the slow part of what the head does is replaced by the keys, its captured quick life (nods, tilts on every landing) stays on top. life = share of it that stays, k = how firmly"""
    i = IX["Head"]; H = m.D[:, i].copy(); slow = smooth_turns(H, sigma, m.loop); H = mix(slow, H, life); G = np.broadcast_to(turn3(pitch, yaw, roll), (m.F, 3, 3)); I = np.tile(np.eye(3), (m.F, 1, 1)); C = mix(I, G @ T_(slow), k)
    m.turn("Neck", mix(I, C, neck)); return m.turn("Head", (C @ H) @ T_(m.D[:, i]))
_EYE = TH[IX["Head"]] + T_(BD[IX["Head"]]) @ (design.head_to(_B, np.array((0, -.1218, 1.5737))) - BH[IX["Head"]])                             # point between his eyes, T-pose coordinates
def eyes_on(m, prey=(0, -4.0, 1.60), most=15.0, late=0):
    """his eyes never leave the prey: fills m.eyes with the angles that point them at `prey` (3,) or (F,3) from wherever the head is, softly limited to `most` degrees. late = frames"""
    v = per(prey, m.F, 3) - m.point("Head", _EYE); v = unit(np.einsum("fji,fj->fi", m.D[:, IX["Head"]], v)); a = np.degrees(np.stack([np.arctan2(v[:, 0], -v[:, 1]), np.arctan2(-v[:, 2], np.hypot(v[:, 0], v[:, 1]))], 1)); a = most * np.tanh(a / most); m.eyes = delay(a, late, m.loop, 0) if late else a; return m
def chest_yaw(m): return foot_yaw(m.D[:, IX["Spine2"]])
def copy_arms(m, src, sides=("Left", "Right"), k=1.0):
    """arm movement of another clip of the same length, relative to the chest; k = share, number or per frame"""
    for sd in sides:
        for b in LIMB: m.set_local(sd + b, mix(m.local(sd + b), src.local(sd + b), k))
    return m

# ---------------------------------------------------------------- how he stands
STAND_XY = dict(Left=(.175, -.035), Right=(-.235, .105)); STAND_YAW = dict(Left=-6.0, Right=9.0); STAND_KNEE = dict(Left=12.0, Right=22.0)
_ST = {}
def stance(n=2):
    """first frame of idle; every standing clip begins and ends in it (n frames of it). Weight on the left leg, the right one slack and further out, hips pushed to his left, back round, head low and tilted, eyes up at the prey, mallet over the right shoulder, the left hand hanging with idle fingers"""
    if "m" not in _ST: _ST["m"] = _stance()
    return freeze(_ST["m"], 0, n)
def _stance():
    import feet, hold
    m = rest(1); m.hips[0] = (.066, .012, 1.214); m.name = "stance"
    lean = lambda b, p, y, r: m.turn(b, turn3(p, y, r))             # one after the other from the hips up, each carries what is above it
    m.turn("Hips", turn3(3, 5, -5.5), keep=("LeftUpLeg", "RightUpLeg")); lean("Spine", 5, -1, 3); lean("Spine1", 10, -3, 4.5); lean("Spine2", 13, -4, 4); gaze(m, 8, 5, 14, neck=.4)
    m.turn("LeftShoulder", turn3(0, -7, 0) @ R(Y, 7)); m.turn("RightShoulder", R(Y, 6) @ R(Z, 8))
    # left arm: heavy, a little away from him, elbow back, the hand half turned to the front
    m.turn("LeftArm", R(X, 15) @ R(Y, 67) @ R(X, -34)); m.turn("LeftForeArm", R(X, -33)); m.turn("LeftHand", R(X, 13) @ R(Y, -7)); hand_shape(m, "Left", dict(Index=(4, 30, 18), Middle=(14, 38, 22), Ring=(24, 42, 24), Pinky=(12, 34, 20), Thumb=(2, 16, 18)), .9)
    m.turn("RightArm", R(Y, -70)); m.turn("RightForeArm", R(X, -60))
    feet.stand(m, STAND_XY, STAND_YAW, knee=STAND_KNEE); hold.on_shoulder(m, late=0); hold.grip(m); eyes_on(m); m.jaw[:] = 3.0
    return m
