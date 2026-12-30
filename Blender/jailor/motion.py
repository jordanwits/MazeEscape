"""Motion on the Jailor's skeleton, in numpy. World metres at his real size, z up, he faces -y, his left is +x, 30 fps, in place.

A Motion is: D (F,52,3,3) = how far every bone is turned, in world axes, from the T-pose; hips (F,3) = where the hips joint is.
Everything is edited there (turns are world turns, so nothing depends on bone rolls) and turned into bone channels only on export."""
import os, sys, json
import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp
import body
from posing import rot
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); RAW = HERE + "/cache/mocap_raw/"
X, Y, Z = np.eye(3); FPS = 30.0
NAMES = body.NAMES; IX = body.IX; N = len(NAMES)
PAR = [IX[b[1].replace("mixamorig:", "")] if b[1] else -1 for b in body.BONES]
_T = body.t_pose(); TH = np.array([_T.heads["mixamorig:" + n] for n in NAMES]); TT = np.array([_T.tails["mixamorig:" + n] for n in NAMES]); TR = _T.R      # heads, tails and turns of the T-pose
_B = body.bind(); BH = np.array([_B.heads["mixamorig:" + n] for n in NAMES]); BT = np.array([_B.tails["mixamorig:" + n] for n in NAMES]); BD = _B.R @ TR.transpose(0, 2, 1)     # bind pose as turns from T
OFF = np.array([TH[i] - TH[PAR[i]] if PAR[i] >= 0 else TH[i] for i in range(N)])
DESC = [[j for j in range(N) if j == i or any(k == i for k in iter(lambda c=[j]: (c.__setitem__(0, PAR[c[0]]), c[0])[1], -1))] for i in range(N)]
THIGH = {s: np.linalg.norm(TH[IX[s + "Leg"]] - TH[IX[s + "UpLeg"]]) for s in ("Left", "Right")}; SHIN = {s: np.linalg.norm(TH[IX[s + "Foot"]] - TH[IX[s + "Leg"]]) for s in ("Left", "Right")}
UARM = {s: np.linalg.norm(TH[IX[s + "ForeArm"]] - TH[IX[s + "Arm"]]) for s in ("Left", "Right")}; FARM = {s: np.linalg.norm(TH[IX[s + "Hand"]] - TH[IX[s + "ForeArm"]]) for s in ("Left", "Right")}
LEG = THIGH["Left"] + SHIN["Left"]; HIPZ = TH[0][2]
FING = ("Thumb", "Index", "Middle", "Ring", "Pinky")

def unit(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)
def ss(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def R(axis, deg):
    """turns about a fixed world axis; deg may be an array over frames"""
    return Ro.from_rotvec(np.multiply.outer(np.radians(np.asarray(deg, float)), unit(np.asarray(axis, float)))).as_matrix()
def onto(u, v):
    """smallest turn that carries direction u onto v (arrays over frames)"""
    u, v = np.broadcast_arrays(unit(np.asarray(u, float)), unit(np.asarray(v, float))); c = np.cross(u, v); s = np.linalg.norm(c, axis=-1); a = np.arctan2(s, (u * v).sum(-1)); return Ro.from_rotvec((c / np.maximum(s, 1e-9)[..., None] * a[..., None]).reshape(-1, 3)).as_matrix().reshape(u.shape + (3,))
def mix(A, B, w):
    """part of the way from turn A to turn B; w scalar or per frame"""
    A, B = np.broadcast_arrays(A, B); d = Ro.from_matrix((A.transpose(0, 2, 1) @ B).reshape(-1, 3, 3)).as_rotvec() * np.broadcast_to(w, len(A))[:, None]; return A @ Ro.from_rotvec(d).as_matrix()
def gsmooth(x, s, loop):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x, s, axis=0, mode="wrap" if loop else "nearest")

def curve(keys, t, loop=None):
    """smooth curve through {time: value}; values may be vectors. Monotone where the keys are, so no overshoot. loop = period"""
    from scipy.interpolate import PchipInterpolator, CubicSpline
    k = sorted(keys); v = np.array([np.asarray(keys[a], float) for a in k])
    if loop: k2 = [a - loop for a in k] + k + [a + loop for a in k]; return PchipInterpolator(k2, np.concatenate([v, v, v]), axis=0)(np.asarray(t) % loop)
    return PchipInterpolator(k, v, axis=0)(np.clip(t, k[0], k[-1]))

class Motion:
    def __init__(s, D, hips, loop=False, speed=0.0, name=""):
        s.D = np.array(D, float); s.hips = np.array(hips, float); s.loop = loop; s.speed = speed; s.name = name; s.notes = {}
    F = property(lambda s: len(s.D)); T = property(lambda s: (s.F if s.loop else s.F - 1) / FPS)
    t = property(lambda s: np.arange(s.F) / FPS); ph = property(lambda s: np.arange(s.F) / s.F if s.loop else np.arange(s.F) / (s.F - 1))
    def copy(s): m = Motion(s.D, s.hips, s.loop, s.speed, s.name); m.notes = dict(s.notes); return m
    def heads(s):
        H = np.empty((s.F, N, 3)); H[:, 0] = s.hips
        for i in range(1, N): p = PAR[i]; H[:, i] = H[:, p] + s.D[:, p] @ OFF[i]
        return H
    def head(s, bone): return s.heads()[:, IX[bone]]
    def point(s, bone, x):
        """where a point given in T-pose world coordinates and stuck to a bone goes"""
        i = IX[bone]; return s.heads()[:, i] + s.D[:, i] @ (np.asarray(x) - TH[i])
    def turn(s, bone, R_, keep=()):
        """turn a bone and everything under it about its joint, in world axes; bones in keep hold their own direction"""
        i = IX[bone]; R_ = np.broadcast_to(R_, (s.F, 3, 3)); k = {}
        for b in keep: k.update({j: s.D[:, j].copy() for j in DESC[IX[b]]})
        s.D[:, DESC[i]] = np.einsum("fij,fbjk->fbik", R_, s.D[:, DESC[i]])
        for j, v in k.items(): s.D[:, j] = v
        return s
    def local(s, bone):
        i = IX[bone]; return s.D[:, PAR[i]].transpose(0, 2, 1) @ s.D[:, i]
    def set_local(s, bone, L):
        """give a bone's turn relative to its parent; everything under it follows"""
        i = IX[bone]; new = s.D[:, PAR[i]] @ np.broadcast_to(L, (s.F, 3, 3)); d = new @ s.D[:, i].transpose(0, 2, 1); s.D[:, DESC[i]] = np.einsum("fij,fbjk->fbik", d, s.D[:, DESC[i]]); return s
    def soften(s, bone, k):
        """scale down a bone's movement about its own average (k = 1 keeps it, 0 freezes it), children follow"""
        L = s.local(bone); m = Ro.from_matrix(L).mean().as_matrix(); return s.set_local(bone, mix(np.broadcast_to(m, L.shape), L, k))
    # ---- limbs
    def _two(s, a, b, c, la, lb, target, pole, end):
        """two-bone solve: a (root joint), b (middle), c (end) reach target with the middle joint towards pole; the end bone keeps the world turn 'end'"""
        H = s.heads(); A = H[:, IX[a]]; v = target - A; d = np.linalg.norm(v, axis=1); far = la + lb; d2 = np.where(d > .97 * far, far * (.97 + .03 * (1 - np.exp(-(d - .97 * far) / (.03 * far)))), d); d2 = np.maximum(d2, abs(la - lb) + .02); u = v / d[:, None]
        p = pole - (pole * u).sum(1, keepdims=True) * u; p = unit(p); x = (la ** 2 - lb ** 2 + d2 ** 2) / (2 * d2); y = np.sqrt(np.maximum(la ** 2 - x ** 2, 0)); M = A + u * x[:, None] + p * y[:, None]; E = A + u * d2[:, None]
        for bone, frm, to in ((a, A, M), (b, M, E)):
            i = IX[bone]; j = IX[b if bone == a else c]; cur = s.D[:, i] @ (TH[j] - TH[i]); s.turn(bone, onto(cur, to - frm))
        # hinge: no sideways twist of the lower bone against the upper one is introduced, the pole decides
        i = IX[c]; d_ = end @ s.D[:, i].transpose(0, 2, 1); s.D[:, DESC[i]] = np.einsum("fij,fbjk->fbik", d_, s.D[:, DESC[i]]); return np.linalg.norm(E - target, axis=1)
    def leg(s, side, ankle, foot=None, knee=None):
        H = s.heads(); i = IX[side + "Foot"]; end = s.D[:, i].copy() if foot is None else np.broadcast_to(foot, (s.F, 3, 3)).copy()
        if knee is None: a, b, c = H[:, IX[side + "UpLeg"]], H[:, IX[side + "Leg"]], H[:, i]; u = unit(c - a); k = b - a; k = k - (k * u).sum(1, keepdims=True) * u; f = s.D[:, IX[side + "UpLeg"]] @ np.array((0, -1., 0)); knee = unit(k) * np.minimum(np.linalg.norm(k, axis=1) / .06, 1)[:, None] + f * .15
        return s._two(side + "UpLeg", side + "Leg", side + "Foot", THIGH[side], SHIN[side], np.broadcast_to(ankle, (s.F, 3)), np.broadcast_to(knee, (s.F, 3)), end)
    def arm(s, side, wrist, hand=None, elbow=None):
        """elbow = world direction the elbow points to (default: as it is)"""
        H = s.heads(); i = IX[side + "Hand"]; end = s.D[:, i].copy() if hand is None else np.broadcast_to(hand, (s.F, 3, 3)).copy()
        if elbow is None: a, b, c = H[:, IX[side + "Arm"]], H[:, IX[side + "ForeArm"]], H[:, i]; u = unit(c - a); k = b - a; elbow = k - (k * u).sum(1, keepdims=True) * u + np.array((0, .02, -.02))
        return s._two(side + "Arm", side + "ForeArm", side + "Hand", UARM[side], FARM[side], np.broadcast_to(wrist, (s.F, 3)), np.broadcast_to(elbow, (s.F, 3)), end)
    def roll_arm(s, side):
        """share the hand's twist with the forearm so the wrist does not take it all: turns the forearm about its own length by half of what the hand is twisted against it"""
        i, j = IX[side + "ForeArm"], IX[side + "Hand"]; ax = unit(s.D[:, i] @ (TH[j] - TH[i])); rel = s.D[:, j] @ s.D[:, i].transpose(0, 2, 1); q = Ro.from_matrix(rel).as_quat(); tw = 2 * np.arctan2((q[:, :3] * ax).sum(1), q[:, 3]); tw = (tw + np.pi) % (2 * np.pi) - np.pi
        s.turn(side + "ForeArm", Ro.from_rotvec(ax * (tw * .5)[:, None]).as_matrix(), keep=(side + "Hand",)); return np.degrees(tw)
    # ---- time
    def sample(s, at):
        """poses at fractional frames"""
        at = np.asarray(at, float)
        if s.loop: at = at % s.F; D = np.concatenate([s.D, s.D[:1]]); h = np.concatenate([s.hips, s.hips[:1]])
        else: at = np.clip(at, 0, s.F - 1); D, h = s.D, s.hips
        i = np.clip(at.astype(int), 0, len(D) - 2); w = at - i; n = len(at); a = D[i].reshape(-1, 3, 3); b = D[i + 1].reshape(-1, 3, 3); d = Ro.from_matrix(a.transpose(0, 2, 1) @ b).as_rotvec() * np.repeat(w, N)[:, None]
        return (a @ Ro.from_rotvec(d).as_matrix()).reshape(n, N, 3, 3), h[i] + (h[i + 1] - h[i]) * w[:, None]
    def retime(s, seconds=None, warp=None):
        """new length; warp maps 0..1 of the new clip to 0..1 of the old one"""
        n = int(round(seconds * FPS)) if s.loop else int(round(seconds * FPS)) + 1; u = np.arange(n) / (n if s.loop else n - 1); u = warp(u) if warp else u; D, h = s.sample(u * (s.F if s.loop else s.F - 1)); m = Motion(D, h, s.loop, s.speed, s.name); m.notes = dict(s.notes); return m
    def shift(s, frames): k = np.arange(s.F) + frames; D, h = s.sample(k); s.D, s.hips = D, h; return s
    def mirror(s):
        M = np.diag((-1., 1, 1)); j = [IX[n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")] for n in NAMES]; return Motion(M @ s.D[:, j] @ M, s.hips * (-1, 1, 1), s.loop, s.speed, s.name)
    def smooth(s, sigma, bones=None):
        q = Ro.from_matrix(s.D.reshape(-1, 3, 3)).as_quat().reshape(s.F, N, 4)
        for f in range(1, s.F): q[f] *= np.where((q[f] * q[f - 1]).sum(-1, keepdims=True) < 0, -1, 1)
        if s.loop and False: pass
        e = np.sign((q[0] * q[-1]).sum(-1, keepdims=True)); pad = int(4 * sigma) + 1
        q2 = np.concatenate([q[-pad:] * e, q, q[:pad] * e]) if s.loop else q; q2 = gsmooth(q2, sigma, False); q2 = q2[pad:-pad] if s.loop else q2; new = Ro.from_quat(unit(q2).reshape(-1, 4)).as_matrix().reshape(s.D.shape); k = range(N) if bones is None else [IX[b] for b in bones]; s.D[:, k] = new[:, k]; return s
    # ---- skinning
    def matrices(s):
        H = s.heads(); M = s.D @ BD.transpose(0, 2, 1); return M, H - np.einsum("fbij,bj->fbi", M, BH)
    def skin(s, x, W, frames=None):
        M, t = s.matrices(); f = range(s.F) if frames is None else frames; out = []
        for k in f: out.append(np.einsum("vb,bij,vj->vi", W, M[k], x, optimize=True) + W @ t[k])
        return np.array(out)
    def save(s, path=None):
        path = path or HERE + "/cache/clips/%s.npz" % s.name; os.makedirs(os.path.dirname(path), exist_ok=True); np.savez(path, D=s.D, hips=s.hips, loop=s.loop, speed=s.speed, name=s.name, notes=json.dumps(s.notes)); return path

AS_MADE = False          # the scripts that make clips set this: they must read a clip as it was made
def arm_out(m, side, deg):
    """swings a whole arm away from the body, degrees for every frame, about the way his chest faces"""
    f = m.D[:, IX["Spine2"]] @ np.array((0, -1., 0)); f[:, 2] = 0; return m.turn(side + "Arm", Ro.from_rotvec(unit(f) * np.radians(np.asarray(deg, float) * (1 if side == "Left" else -1))[:, None]).as_matrix())
def load(name):
    """a finished clip, with the room for robe and chain that elbowroom.py found for the arms"""
    d = np.load(name if name.endswith(".npz") else HERE + "/cache/clips/%s.npz" % name); m = Motion(d["D"], d["hips"], bool(d["loop"]), float(d["speed"]), str(d["name"])); m.notes = json.loads(str(d["notes"])); f = HERE + "/cache/clips/arm_out.npz"
    if not AS_MADE and os.path.exists(f):
        a = np.load(f)
        for s in ("Left", "Right"):
            k = m.name + "_" + s
            if k in a.files: assert len(a[k]) == m.F, "%s changed: run elbowroom.py again" % m.name; arm_out(m, s, a[k])
    return m
def hold(m, frame=0, n=2, loop=False): return Motion(np.repeat(m.D[frame:frame + 1], n, 0), np.repeat(m.hips[frame:frame + 1], n, 0), loop, 0, m.name)
def rest(n=2): return Motion(np.tile(np.eye(3), (n, N, 1, 1)), np.tile(TH[0], (n, 1)))
def blend(a, b, w):
    """per-frame mix of two motions of equal length"""
    w = np.broadcast_to(w, a.F); D = np.empty_like(a.D)
    for i in range(N): D[:, i] = mix(a.D[:, i], b.D[:, i], w)
    return Motion(D, a.hips + (b.hips - a.hips) * w[:, None], a.loop, a.speed, a.name)

def take(key, loop=False, legs=True, first=0, last=None):
    """a motion capture take on his skeleton: every limb gets the source's direction, hips scaled by leg length"""
    d = np.load(RAW + key + ".npz"); n = [x.split(":")[-1].split("|")[-1] for x in d["names"]]; ix = {q: i for i, q in enumerate(n)}; rh = d["rest_head"].astype(float); rm = d["rest_mat"][:, :3, :3].astype(float); rm = rm / np.linalg.norm(rm, axis=1, keepdims=True)
    R_ = d["rot"].astype(float)[first:last]; H = d["head"].astype(float)[first:last]; F = len(R_)
    if loop and np.linalg.norm(H[-1] - H[0], axis=1).max() < .03: R_, H = R_[:-1], H[:-1]; F -= 1
    D = np.tile(np.eye(3), (F, N, 1, 1))
    for i, b in enumerate(NAMES):
        if b in ix: D[:, i] = R_[:, ix[b]] @ rm[ix[b]].T
        elif PAR[i] >= 0: D[:, i] = D[:, PAR[i]]
    if legs:            # same limb directions as the source although his own legs stand wider and his feet turn out
        for sd in ("Left", "Right"):
            for a, b in (("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase")):
                i, j = IX[sd + a], IX[sd + b]; u = TH[j] - TH[i]; v = rh[ix[sd + b]] - rh[ix[sd + a]]
                if a == "Foot": u, v = u * (1, 1, 0), v * (1, 1, 0)
                D[:, i] = D[:, i] @ onto(u, v)
            D[:, IX[sd + "ToeBase"]] = D[:, IX[sd + "ToeBase"]] @ onto((TH[IX[sd + "ToeBase"]] - TH[IX[sd + "Foot"]]) * (1, 1, 0), (rh[ix[sd + "ToeBase"]] - rh[ix[sd + "Foot"]]) * (1, 1, 0))
    sl = np.linalg.norm(rh[ix["LeftLeg"]] - rh[ix["LeftUpLeg"]]) + np.linalg.norm(rh[ix["LeftFoot"]] - rh[ix["LeftLeg"]]); k = LEG / sl; floor = 0.0 if rh[ix["LeftFoot"]][2] > 0 else rh[ix["LeftToeBase"]][2] - .0115
    hipj = lambda q: (q[..., ix["LeftUpLeg"], :] + q[..., ix["RightUpLeg"], :]) / 2; ours = (TH[IX["LeftUpLeg"]] + TH[IX["RightUpLeg"]]) / 2 - TH[0]
    ank = (rh[ix["LeftFoot"]][2] - floor); h = hipj(H); h = np.stack([h[:, 0] * k, h[:, 1] * k, (h[:, 2] - ank) * k + TH[IX["LeftFoot"]][2]], 1); m = Motion(D, h - D[:, 0] @ ours, loop, 0, key); m.notes = dict(source=key, leg_scale=float(k)); return m

# ---- feet
_SOLE = {}
def sole(side):
    """heel, ball and toe-tip contact points of his foot in the T-pose, taken from the real mesh"""
    if side in _SOLE: return _SOLE[side]
    co, _ = body.load(0); W = body.weights_for(co); q = body.t_pose().skin(co, W); f = W[:, IX[side + "Foot"]] + W[:, IX[side + "ToeBase"]] > .6; A, B = TH[IX[side + "Foot"]], TH[IX[side + "ToeBase"]]; d = unit((B - A) * (1, 1, 0)); p = q[f]; p = p[p[:, 2] < .05]; s = (p - A) @ d; lo, hi = s.min(), s.max(); L = hi - lo
    mk = lambda a: np.r_[(A + d * (lo + a * L))[:2], 0.0]; _SOLE[side] = dict(heel=mk(.10), ball=np.r_[B[:2], 0], toe=mk(.95), dir=d, length=L); return _SOLE[side]

def foot_yaw(D):
    """flat foot with the heading the turn D gives it: what a planted foot does"""
    f = D @ np.array((0, -1., 0)); a = np.degrees(np.arctan2(f[:, 0], -f[:, 1])); return a

def plant(m, contacts, speed, stretch=None, wide=1.0, width=None, roll_in=.10, roll_out=.18, toe_max=52, lift=1.0, knee=None, yaw=None, heel_max=24):
    """nail the feet: contacts = {side: (down, up)} in cycle phase, 'down' = heel touches, 'up' = toe leaves.
    While a foot is down its contact point slides back at exactly `speed` with the sole on z = 0: first on the heel (roll_in of the cycle), then flat, then
    on the ball (roll_out). In the air the captured path is kept and faded into the planted ends. Strides are stretched so the captured stance speed becomes `speed`."""
    H = m.heads(); F = m.F; T = F / FPS; ph = np.arange(F) / F; out = {}
    for sd in ("Left", "Right"):
        S = sole(sd); a, b = contacts[sd]; dur = (b - a) % 1; u = (ph - a) % 1; down = u <= dur; fi, ti = IX[sd + "Foot"], IX[sd + "ToeBase"]; DF = m.D[:, fi].copy(); DT = m.D[:, ti].copy()
        # heading while planted: one fixed value
        ya = foot_yaw(DF); mid = np.argsort(np.abs(u - dur / 2))[:3]; y0 = float(np.mean(ya[mid])) if yaw is None else yaw[sd]
        flatR = R(Z, y0) if y0 else np.eye(3); flatR = Ro.from_euler("z", y0, degrees=True).as_matrix()
        # pitch: captured angle of the sole, forced to zero between the rolls
        pitch = np.degrees(np.arcsin(np.clip((DF @ np.array((0, -1., 0)))[:, 2], -1, 1)))     # + = toes up
        wdown = np.where(down, 1.0, 0.0); near = np.minimum((u - dur) % 1, (-u) % 1); wd = np.where(down, 1, ss(1 - near / .12))
        P = np.where(down, 0.0, pitch); hs = np.clip(pitch[np.argmin(np.minimum(u, 1 - u))], 4, heel_max); P = np.where(down & (u < roll_in), hs * (1 - ss(u / roll_in)), P); to = u - (dur - roll_out); P = np.where(down & (to > 0), -toe_max * np.clip(to / roll_out, 0, 1) ** 1.7, P)
        air = ~down; ua = np.where(air, (u - dur) / (1 - dur), 0); P = np.where(air, pitch + (-toe_max - pitch) * (1 - ss(ua / .35)) + (hs - pitch) * ss((ua - .65) / .35) * (ua > .3), P)
        # the ankle has to track these: rebuild foot turns from heading and pitch, keep a share of the captured roll in the air
        yy = np.where(down, y0, y0 + (((ya - y0 + 180) % 360) - 180) * .6 * np.sin(np.pi * np.clip(ua, 0, 1))); NF = np.array([Ro.from_euler("z", q, degrees=True).as_matrix() @ rot((1, 0, 0), -p) for q, p in zip(yy, P)])
        # toes bend while he pushes off, and trail for a moment
        tb = np.where(down & (to > 0), P * .0, 0.0); push = np.where(down & (to > 0), 1.0, np.where(air, 1 - ss(ua / .30), 0)); PT = np.where(P < 0, P * (1 - push) , P); PT = np.where(air & (P >= 0), P, PT); NT = np.array([Ro.from_euler("z", q, degrees=True).as_matrix() @ rot((1, 0, 0), -p) for q, p in zip(yy, PT)])
        heel = NF @ (S["heel"] - TH[fi]); ball = NF @ (S["ball"] - TH[fi]); ank = H[:, fi]
        # captured stance speed of the ankle over the middle of the stance
        k = np.nonzero(down & (u > dur * .25) & (u < dur * .70))[0]; k = k[np.argsort(u[k])]; vs = (ank[k[-1], 1] - ank[k[0], 1]) / ((u[k[-1]] - u[k[0]]) * T); st = speed / vs if stretch is None else stretch; ym = ank[k, 1].mean(); xm = ank[k, 0].mean() if width is None else width * (1 if sd == "Left" else -1)
        q = ank.copy(); q[:, 1] = ym + (ank[:, 1] - ym) * st; q[:, 0] = xm + (ank[:, 0] - ank[k, 0].mean()) * wide; zf = TH[fi][2]; q[:, 2] = zf + (ank[:, 2] - ank[k, 2].mean()) * lift
        # planted track of the ball: passes the captured middle
        um = dur * .5; tr = ym + (u - um) * T * speed; base = np.array([xm, 0, 0]) + flatR @ (S["ball"] - TH[fi]) * (1, 0, 0); by = tr + (flatR @ (S["ball"] - TH[fi]))[1]; hy = tr + (flatR @ (S["heel"] - TH[fi]))[1]; hx = xm + (flatR @ (S["heel"] - TH[fi]))[0]; bx = xm + (flatR @ (S["ball"] - TH[fi]))[0]
        onheel = np.stack([np.full(F, hx), hy, np.zeros(F)], 1) - heel; onball = np.stack([np.full(F, bx), by, np.zeros(F)], 1) - ball; pl = np.where((u < roll_in)[:, None], onheel, onball)
        # offset between planted and captured, carried through the air
        off = pl - q; i1 = np.argmin(np.where(down, dur - u, 9)); i0 = np.argmin(np.where(down, u, 9)); w = ss(ua)[:, None]; e1, e0 = off[i1], off[i0]
        # velocities match at both ends as well: a cubic correction on top of the captured path
        new = np.where(down[:, None], pl, q + e1 * (1 - w) + e0 * w); air_i = np.nonzero(air)[0]; new_s = new.copy()
        for _ in range(3): new_s = np.where(down[:, None], pl, (np.roll(new_s, 1, 0) + 2 * new_s + np.roll(new_s, -1, 0)) / 4)
        low = (NF @ (np.array([S["heel"], S["ball"], S["toe"]]) - TH[fi]).T)[:, 2].min(1) + new_s[:, 2]; new_s[:, 2] += np.where(air, np.maximum(.012 - low, 0), 0) * np.minimum(1, np.minimum(ua, 1 - ua) * 8 + .0)
        out[sd] = dict(ankle=new_s, foot=NF, toe=NT, down=down, u=u, stretch=st, captured_speed=vs, yaw=y0)
    # hips low enough for both legs
    apply_feet(m, out, knee); m.speed = speed; m.notes.update(contact={k: [float(v[0] % 1), float(v[1] % 1)] for k, v in contacts.items()}, stretch={k: float(v["stretch"]) for k, v in out.items()}, captured_speed={k: float(v["captured_speed"]) for k, v in out.items()}); m.feet = out; return m

def apply_feet(m, feet, knee=None, reach=.985):
    H = m.heads(); need = np.zeros(m.F)
    for sd, f in feet.items():
        hj = H[:, IX[sd + "UpLeg"]]; a = f["ankle"]; far = reach * (THIGH[sd] + SHIN[sd]); hz = np.hypot(*(a - hj)[:, :2].T); mz = a[:, 2] + np.sqrt(np.maximum(far ** 2 - hz ** 2, .01)); need = np.maximum(need, hj[:, 2] - mz)
    if need.max() > 0:
        from scipy.ndimage import maximum_filter1d
        md = "wrap" if m.loop else "nearest"; n2 = gsmooth(maximum_filter1d(need, 5, mode=md), 2.0, m.loop); n2 = np.maximum(n2, need); m.hips[:, 2] -= n2
    m.notes["hips_lowered_max"] = float(need.max()); err = {}
    for sd, f in feet.items():
        err[sd] = float(m.leg(sd, f["ankle"], f["foot"], None if knee is None else knee[sd]).max()); ti = IX[sd + "ToeBase"]; m.D[:, ti] = f["toe"]
    m.notes["leg_reach_error"] = err; return m

def stand_feet(m, ankle_xy, yaw=None):
    """both soles flat on the floor at fixed places: ankle_xy = {side: (x, y)}"""
    f = {}
    for sd in ("Left", "Right"):
        y = 0 if yaw is None else yaw[sd]; Rz = np.repeat(Ro.from_euler("z", y, degrees=True).as_matrix()[None], m.F, 0); f[sd] = dict(ankle=np.repeat([[*ankle_xy[sd], TH[IX[sd + "Foot"]][2]]], m.F, 0), foot=Rz, toe=Rz)
    return apply_feet(m, f)

def slide(m, flat=None):
    """how much a planted sole moves against a floor running back at m.speed: worst mm between two frames, and worst sole depth under / height over the floor while down"""
    H = m.heads(); r = {}
    for sd, f in getattr(m, "feet", {}).items():
        S = sole(sd); i = IX[sd + "Foot"]; h = H[:, i] + m.D[:, i] @ (S["heel"] - TH[i]); b = H[:, i] + m.D[:, i] @ (S["ball"] - TH[i]); low = np.where((h[:, 2] < b[:, 2])[:, None], h, b); d = f["down"]; e = []
        for k in range(m.F):
            j = (k + 1) % m.F
            if d[k] and d[j]: v = [(p[j] - p[k])[:2] - (0, m.speed / FPS) for p in (h, b) if max(p[k, 2], p[j, 2]) < .012]; e += [min(np.linalg.norm(q) for q in v) * 1e3] if v else []
        r[sd] = dict(slide_mm=round(max(e), 1) if e else None, checked=len(e), sole_z_mm=(round(low[d, 2].min() * 1e3, 1), round(low[d, 2].max() * 1e3, 1)), lowest_in_air_mm=round(np.minimum(h, b)[~d, 2].min() * 1e3, 1) if (~d).any() else None)
    return r

def report(m):
    if m.F < 4: return dict(name=m.name, frames=m.F, notes=m.notes)
    H = m.heads(); acc = np.diff(np.concatenate([H, H[:2]]) if m.loop else H, 2, axis=0) * FPS ** 2; j = np.unravel_index(np.linalg.norm(acc, axis=2).argmax(), acc.shape[:2]); top = m.point("Head", TT[IX["Head"]])
    seam = np.linalg.norm(H[0] - H[-1], axis=1).max() if m.loop else 0; step = np.linalg.norm(np.diff(H, axis=0), axis=2).max(); w = {s: H[:, IX[s + "Hand"]] for s in ("Left", "Right")}
    return dict(name=m.name, frames=m.F, seconds=round(m.T, 3), loop=m.loop, hips_z=(H[:, 0, 2].min().round(3), H[:, 0, 2].max().round(3)), head_top_z=(top[:, 2].min().round(3), top[:, 2].max().round(3)), x=(H[..., 0].min().round(2), H[..., 0].max().round(2)), y=(H[..., 1].min().round(2), H[..., 1].max().round(2)),
                seam_step_mm=round(seam * 1e3), biggest_step_mm=round(step * 1e3), biggest_acc=(round(np.linalg.norm(acc, axis=2).max()), NAMES[j[1]], int(j[0])), left_hand=[w["Left"].min(0).round(2).tolist(), w["Left"].max(0).round(2).tolist()], right_hand=[w["Right"].min(0).round(2).tolist(), w["Right"].max(0).round(2).tolist()], feet=slide(m), notes=m.notes)

# ---- hands and head
RELAX = dict(Index=(18, 28, 14), Middle=(24, 34, 18), Ring=(30, 38, 20), Pinky=(34, 40, 22), Thumb=(8, 14, 12)); FIST = dict(Index=(72, 88, 48), Middle=(76, 92, 50), Ring=(80, 92, 52), Pinky=(82, 92, 52), Thumb=(26, 38, 42)); OPEN = dict(Index=(-4, 6, 4), Middle=(-2, 8, 5), Ring=(0, 10, 6), Pinky=(2, 12, 6), Thumb=(-8, 0, 0)); CLAW = dict(Index=(2, 46, 30), Middle=(4, 48, 32), Ring=(8, 48, 32), Pinky=(12, 48, 32), Thumb=(0, 20, 20)); SPREAD = dict(Index=-7, Middle=-1, Ring=5, Pinky=11)
def curl_mix(a, b, w): return {k: tuple(np.asarray(p) + (np.asarray(q) - np.asarray(p)) * w for p, q in zip(a[k], b[k])) for k in a}
def fingers(m, side, curl, spread=.6):
    """bend the fingers: curl = {finger: (knuckle, middle, tip) degrees}, each number or array over frames; spread 0..1"""
    g = 1 if side == "Left" else -1
    for f in FING:
        ax = np.array((0, 1., 0)) if f != "Thumb" else unit(np.array((.10, .55, .83 * g))) * 1.0
        for j in range(3):
            a = np.broadcast_to(curl[f][j], (m.F,)); L = R(ax if f == "Thumb" else ax * g, a)
            if f == "Thumb": L = R(np.array((.10 * g, .55 * g, .83)) * (1 if side == "Left" else 1) if False else np.array((.10, .55 * g, .83 * g)), a)
            if j == 0 and f != "Thumb": L = R(Z, np.full(m.F, SPREAD[f] * spread * g)) @ L
            m.set_local("%sHand%s%d" % (side, f, j + 1), L)
    return m

def gaze(m, pitch=15.0, yaw=0.0, roll=0.0, k=1.0, neck=.5):
    """turn the head so the face looks along (yaw to his left, pitch down) in the world; the neck takes its share. k = how firmly, rest stays as captured"""
    p = np.broadcast_to(pitch, m.F); y = np.broadcast_to(yaw, m.F); r = np.broadcast_to(roll, m.F); G = Ro.from_euler("zxy", np.stack([y, p, r], 1), degrees=True).as_matrix(); i = IX["Head"]; goal = mix(m.D[:, i], G, k); d = goal @ m.D[:, i].transpose(0, 2, 1); m.turn("Neck", mix(np.tile(np.eye(3), (m.F, 1, 1)), d, neck)); d2 = goal @ m.D[:, i].transpose(0, 2, 1); m.turn("Head", d2); return m

def chest_yaw(m): f = m.D[:, IX["Spine2"]] @ np.array((0, -1., 0)); return np.degrees(np.arctan2(f[:, 0], -f[:, 1]))
def copy_arms(m, src, sides=("Left", "Right"), k=1.0, base="Spine2"):
    """arm movement of another clip of the same length, relative to the chest"""
    for sd in sides:
        for b in ("Shoulder", "Arm", "ForeArm", "Hand"):
            i = IX[sd + b]
            if b == "Shoulder": rel = src.D[:, IX[base]].transpose(0, 2, 1) @ src.D[:, i]; new = m.D[:, IX[base]] @ rel
            else: new = m.D[:, PAR[i]] @ src.local(sd + b)
            d = mix(m.D[:, i], new, k) @ m.D[:, i].transpose(0, 2, 1); m.D[:, DESC[i]] = np.einsum("fij,fbjk->fbik", d, m.D[:, DESC[i]])
    return m

# ---- the prisoner
_g = IX["RightHand"]; GRIP = TH[IX["RightHandMiddle1"]] * .72 + TH[_g] * .28 + np.array((0, 0, -.055))          # middle of his closed right fist, T-pose world coordinates: where the CarryAttach object sits
COLLAR = np.array((0.0, -.10, -1.50))              # prisoner's feet seen from that point, in his axes (his left, ahead = -y, up): he is held by the scruff, facing the same way as the Jailor
def grip(m): return m.point("RightHand", GRIP)
def grip_to_wrist(point, hand): return np.asarray(point) - np.broadcast_to(hand, (len(np.atleast_3d(hand)) if np.ndim(hand) == 3 else 1, 3, 3)) @ (GRIP - TH[_g])
def carry(m, at, hand, elbow=(-.6, .1, -.8)):
    """put the closed fist's middle at `at` (F,3) with the hand turned `hand` (world turn from the T-pose)"""
    h = np.broadcast_to(hand, (m.F, 3, 3)); w = np.broadcast_to(at, (m.F, 3)) - h @ (GRIP - TH[_g]); return m.arm("Right", w, h, elbow)
_P = {}
def prisoner(attach_from=0, release_at=10 ** 9, stand_y=None):
    """extra for strip.sheet / strip.video: a 1.80 m man hanging from the fist between two frames; before that he stands where the fist will meet him, afterwards where he was put down"""
    if not _P: co, t = body.load(0); k = 1.80 / co[:, 2].max(); _P.update(co=co * k * (.85, .85, 1), t=t)
    def f(m, k):
        g = grip(m); a = g[int(np.clip(k, attach_from, min(release_at, m.F - 1)))].copy(); q = a + COLLAR
        if k < attach_from or k >= release_at: q[2] = 0
        return _P["co"] + q, _P["t"], (90, 120, 80)
    return f

def stance(n=2, sway=0.0):
    """how he stands: what the idle breathes around and every standing clip starts from or ends in. Never even: the weight hangs on his left leg, the right hip has dropped, the left shoulder sits low, the right one and its
    claw hang ahead, right foot a little behind, back round, head thrust forward and a little tilted"""
    m = rest(n); m.loop = False; f = lambda v: np.full(n, float(v))
    for b, x, y, z in (("Hips", 4, -8, 6), ("Spine", 6, 5, 0), ("Spine1", 15, 4, 3), ("Spine2", 15, 4, 4)): m.turn(b, R(Z, f(z)) @ R(Y, f(y)) @ R(X, f(x)))
    gaze(m, 17, 3, -5, k=1, neck=.35)
    for sd, g, up, out, arm, fore, turn in (("Left", 1, 6, 79, 6, -16, -8), ("Right", -1, 10, 76, 4, -34, -16)):
        m.turn(sd + "Shoulder", R(X, f(-14))); m.turn(sd + "Shoulder", R(Y, f(up * g))); m.turn(sd + "Arm", R(Y, f(out * g)) @ np.linalg.inv(m.D[:, IX[sd + "Arm"]])); m.turn(sd + "Arm", R(X, f(arm)))
        m.turn(sd + "ForeArm", R(X, f(fore))); m.turn(sd + "ForeArm", R(Z, f(turn * g)), keep=()); fingers(m, sd, RELAX)
    m.hips[:, 0] = .05; m.hips[:, 2] = 1.49; m.hips[:, 1] += .02; stand_feet(m, STAND_XY, STAND_YAW); return m
STAND_XY = dict(Left=(.29, .06), Right=(-.31, .17)); STAND_YAW = dict(Left=16.0, Right=-22.0)
