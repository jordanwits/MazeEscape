"""Where the clothes really go when he moves. Four bones a point can bend cloth, they cannot make it slide, hang or lie on a raised thigh. So jeans, hoodie and jacket are draped once more, as
cloth on the light mesh itself, through the moments of the game's own clips: each starts in the pose it was sculpted in and is carried into the pose, held by the skeleton only where it is sewn or
tight. What the bones get wrong there is laid down in a handful of correction shapes in the bind pose; each listens to one bone (drive.py). What belongs to a garment (rims, linings, buttons, threads) goes along.

    python drape_fix.py            after game.py, before rig.py -- tangents. Reads and writes cache/game.pkl, writes cache/drive.json
    python drape_fix.py fit        only the fitting again, from the draped moments of the last run (cache/drape_moves.pkl)"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, pickle, time, copy
import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from tailor import *
from surf import adjacency
import poses, drive, fit
import scipy.sparse as sp, scipy.sparse.csgraph
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
FILE = os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl"; KEPT = os.path.dirname(FILE) + "/drape_moves.pkl"; AT_ONCE = int(os.environ.get("AT_ONCE", 4))
# the moments, and how much each counts (those of the client's pictures most)
TRAIN = {"stand": 2, "idle": 2, "walk": 1.5, "walk2": 1, "walk5": 2, "run": 1, "run2": 2, "run3": 1, "run4": 1, "sneak": 2, "sneak2": 1, "sneak4": 2, "side": 1, "side2": 1, "crouch": 3, "swing": 3, "swing2": 1.5, "swing3": 1, "flash": 1, "carry": 1, "stand:crouch:.5": 1, "stand:swing:.5": 1}

BAND = (.6, .9)          # how firmly the hips hold the hoodie's band in front, where a raised thigh pushes it up; how much it is taken along by that thigh
PATCH = (.018, .035, .35, 3.5, 1., .25)          # metres from the sleeve seam where the chest begins and how fast; share of the collar bone's lift it ignores; how firmly chest, front edge and the rest of the upper half are held
# ---------------------------------------------------------------- shapes and what they listen to
def rules():
    o = [dict(name="Fit_Bend", bone="Spine2", frame="Hips", rest=[0, 0, 1], key=[0, -1, 0], off=.10, on=.72)]
    for S_, k in (("Left", 1), ("Right", -1)):
        q = S_[0]; leg, arm = [0, 0, -1], [k, 0, 0]
        for nm, bone, frame, rest, key, off, on in (("ThighUp", "UpLeg", "Hips", leg, (0, -.7071, .7071), -.10, .62), ("ThighOut", "UpLeg", "Hips", leg, (k * .64, -.768, 0), .10, .85), ("ThighBack", "UpLeg", "Hips", leg, (0, 1, 0), 0, .40),
                                                    ("ArmUp", "Arm", "Spine2", arm, (k * .6, 0, .8), -.45, .60), ("ArmHigh", "Arm", "Spine2", arm, (0, 0, 1), 0, .40), ("ArmFwd", "Arm", "Spine2", arm, (0, -1, 0), .15, .92), ("ArmBack", "Arm", "Spine2", arm, (0, 1, 0), .15, .80),
                                                    ("Elbow", "ForeArm", S_ + "Arm", arm, (-k, 0, 0), -.70, .30), ("Knee", "Leg", S_ + "UpLeg", leg, (0, 0, 1), -.72, .30)):
            o.append(dict(name="Fit_%s_%s" % (nm, q), bone=S_ + bone, frame=frame, rest=rest, key=list(key), off=off, on=on))
    return o

# ---------------------------------------------------------------- bones
class Rig:
    def __init__(s, G, RA): s.G = dict(names=G["names"], parents=G["parents"], heads=G["heads"], tails=G["tails"], parts=[dict(name=p["name"], W=p["W"], xt=p["xt"]) for p in G["parts"] if p["name"] in ("boot", "sole", "under", "hand_r")]); s.N = [n.replace("mixamorig:", "") for n in G["names"]]; s.par = [-1 if not p else G["names"].index(p) for p in G["parents"]]; s.h = np.array([G["heads"][n] for n in G["names"]], float); s.RA = RA
    def world(s, k): return s.RA if k == "A" else (lambda R: np.array([R[q] for q in s.N]))(poses.world(s.G, k)[2])
    def local(s, R): return np.array([R[i] if p < 0 else R[p].T @ R[i] for i, p in enumerate(s.par)])
    def place(s, L):
        R, P = [], []
        for i, p in enumerate(s.par): R.append(L[i] if p < 0 else R[p] @ L[i]); P.append(s.h[i] if p < 0 else P[p] + R[p] @ (s.h[i] - s.h[p]))
        R = np.array(R); return R, np.array(P) - np.einsum("bij,bj->bi", R, s.h)
    def path(s, k, step=6.):
        """the way from the sculpt's pose to this one, no joint turning more than some degrees at a time"""
        a, b = s.local(s.RA), s.local(s.world(k)); m = np.array(["Hand" not in q or q.endswith("Hand") for q in s.N]); w = np.degrees(np.arccos(np.clip((np.einsum("bij,bij->b", a, b) - 1) / 2, -1, 1)))[m].max(); n = int(np.clip(np.ceil(w / step), 5, 24)); return [s.place(np.array([poses.turned(p, q, i / n) for p, q in zip(a, b)])) for i in range(1, n + 1)]
def mats(W, M): return np.einsum("vb,bij->vij", W, M[0]), W @ M[1]
def lbs(xT, W, M): A, t = mats(W, M); return np.einsum("vij,vj->vi", A, xT) + t

BENDS = (("UpLeg", "Leg", "Foot", .058, .045), ("Arm", "ForeArm", "Hand", .037, .036))          # joints that fold up: upper and lower bone, the next joint, how far kneecap or elbow stand out when bent and how broad they are
def bent(rig, M, kind):
    """for both sides: index of the upper and the lower bone, the joint, the way to the upper one's side of the plane in which the two limbs meet when folded, the way out over kneecap or elbow, degrees bent"""
    R, t = M; ix = rig.N.index
    for S_ in ("Left", "Right"): a, b, c = (ix(S_ + q) for q in kind[:3]); K = R[b] @ rig.h[b] + t[b]; p = unit(R[a] @ rig.h[a] + t[a] - K); q = unit(R[b] @ rig.h[c] + t[b] - K); yield a, b, K, unit(p - q), -unit(p + q + 1e-9), 180 - np.degrees(np.arccos(np.clip(p @ q, -1, 1)))
def limbs(rig, x, W, M, least=.004):
    """what plain skinning does to the bare body where a limb folds up: it caves in at kneecap and elbow, and thigh and calf go into each other. Both put right, so the cloth has something true to lie on"""
    x = x.copy()
    for kind in BENDS:
        for a, b, K, n, tip, deg_ in bent(rig, M, kind):
            m = ss((deg_ - 25) / 45)
            if m <= 0: continue
            d = x - K; own = W[:, a] + W[:, b] > .5; near = own & (np.linalg.norm(d, axis=1) < .24); out = d @ tip; side = np.cross(n, tip); g = near * np.exp(-((d @ n) / kind[4]) ** 2) * ss(1.6 - np.abs(d @ side) / kind[4]) * ss((out + .01) / .03); lift = m * max(kind[3] - out[near & (np.linalg.norm(d, axis=1) < .12)].max(), 0); x = x + tip * (g * lift)[:, None]
            up = np.where(W[:, a] > W[:, b], 1., -1.); need = np.clip(least - up * (d @ n), 0, .06) * near * ss(-out / .02) * ss((deg_ - 45) / 20); x = x + n * (up * need)[:, None]
    return x
def folded(rig, s, y, M, g, least=.0016):
    """how far each point of the sheet is on the wrong side of the plane in which the two halves of a folded limb meet, and the way back"""
    need = np.zeros(s.n); nn = np.zeros((s.n, 3))
    if g == "hoodie": return need, nn
    for a, b, K, n, tip, deg_ in bent(rig, M, BENDS[0 if g == "jeans" else 1]):
        if deg_ < 60: continue
        d = y - K; up = np.where(s.W[:, a] > s.W[:, b], 1., -1.); e = np.clip(least - up * (d @ n), 0, .03) * (s.W[:, a] + s.W[:, b] > .6) * (np.linalg.norm(d, axis=1) < .24) * ss(-(d @ tip) / .02 - .3) * ss((deg_ - 60) / 20); k = e > need; need[k] = e[k]; nn[k] = (n * up[:, None])[k]
    return need, nn
def under(rig, s, x, M, below, reach=.20):
    """how many points of the front hem lie under a raised thigh instead of on it"""
    R, t = M; ix = rig.N.index; B = kit.BVH(*below); n_ = 0
    for S_, k in (("Left", 1), ("Right", -1)):
        q = unit(R[ix(S_ + "UpLeg")] @ (rig.h[ix(S_ + "Leg")] - rig.h[ix(S_ + "UpLeg")])); d = unit(q + R[ix("Hips")] @ np.array([0, -.35, 1.])); j = np.nonzero((s.front > .3) & (s.x[:, 0] * k > -.04))[0]; f = B.rays(x[j], np.repeat(d[None], len(j), 0), .008, reach)[0]; c = below[0][below[1][np.maximum(f, 0)]]; n_ += ((f >= 0) & (np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) @ d > 0)).sum() * (q[2] > R[ix("Hips")][2, 2] * -.93)
    return n_
def lifted(rig, s, x, M, below, clear=.004, reach=.20):
    """the points of the band that a rising thigh has caught in the crease of the hip, taken out of it again: straight out between belly and thigh until they lie on the denim"""
    go = np.zeros_like(x); R, t = M; ix = rig.N.index; B = kit.BVH(*below)
    for S_, k in (("Left", 1), ("Right", -1)):
        a, b = ix(S_ + "UpLeg"), ix(S_ + "Leg"); K = R[a] @ rig.h[a] + t[a]; q = unit(R[a] @ (rig.h[b] - rig.h[a])); p = R[ix("Hips")] @ np.array([0, 0, 1.]); up = 180 - np.degrees(np.arccos(np.clip(p @ q, -1, 1))); d = unit(p + q + .35 * (R[ix("Hips")] @ np.array([0, -1., 0])))
        j = np.nonzero((s.front > .3) & (s.x[:, 0] * k > -.04))[0]
        if up < 15 or not len(j): continue
        f, w, l = B.rays(x[j] + d * reach, np.repeat(-d[None], len(j), 0), 0, reach + clear); c = below[0][below[1][np.maximum(f, 0)]]; n = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); ok = (f >= 0) & (n @ d > .15); go[j] += d * np.where(ok, reach + clear - l, 0)[:, None] * ss((up - 15) / 10)
    if not go.any(): return x
    A, _ = adjacency(s.t, s.n); A = (A > 0).astype(float); hit = np.where((go != 0).any(1), 1., .02); return x + splu((sp.diags(hit) + 1.2 * (sp.diags(np.asarray(A.sum(1)).ravel()) - A)).tocsc()).solve(hit[:, None] * go) * (1 - s.front)[:, None] + go * s.front[:, None]          # the cloth above it comes along
# ---------------------------------------------------------------- cloth
class Sheet:
    """one garment of the light mesh with its seams welded"""
    def __init__(s, x, t, W, xT, stuff, pin): s.x, s.t, s.W, s.xT = kit.f64(x), kit.i32(t), W, xT; s.Wc = W; s.Wp = W; s.stuff, s.pin = stuff, pin; s.n = len(x)
    def ready(s):
        x, t = s.x, s.t; a = x[t[:, 1]] - x[t[:, 0]]; b = x[t[:, 2]] - x[t[:, 0]]; l = np.maximum(np.linalg.norm(a, axis=1), 1e-6); u = a / l[:, None]; p = (b * u).sum(1); q = np.maximum(np.linalg.norm(b - p[:, None] * u, axis=1), 1e-5); e = np.zeros((len(t), 2, 2)); e[:, 0, 0] = l; e[:, 0, 1] = p; e[:, 1, 1] = q
        ar = .5 * l * q; m = np.bincount(t.ravel(), np.repeat(ar * s.stuff["rho"], 3), s.n) / 3; s.w = 1 / np.maximum(m, 2e-6); s.dm = kit.f64(np.linalg.inv(e).reshape(-1, 4)); k = s.stuff["k"]; s.K = kit.f64(np.c_[ar, np.full(len(t), k), np.full(len(t), k), np.full(len(t), k * s.stuff["shear"]), np.ones(len(t))]); s.sv = np.ones(len(t)); s.B = kit.bend_quads(t); s.rest = kit.bend_angles(s.B, x); s.kb = np.full(len(s.B), 6.9 * s.stuff["B"]); return s
def welded(parts, eps=1e-6):
    """several parts as one sheet: (first index of each point, point of each corner, triangles)"""
    X = np.concatenate([p["x"] for p in parts]); o = np.cumsum([0] + [len(p["x"]) for p in parts]); T = np.concatenate([p["t"] + a for p, a in zip(parts, o)]); _, f, inv = np.unique(np.round(X / eps).astype(np.int64), axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); t = inv[T]; t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]; return f, inv, o, t.astype(np.int32)
class Shut:
    """a piece of cloth or body with every opening closed by a lid, so that inside and outside are clear; at() gives its points with those of the lids"""
    def __init__(s, t, n):
        t = np.asarray(t); e = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); u, c = np.unique(e, axis=0, return_counts=True); u = u[c == 1]; q, i = np.unique(u, return_inverse=True); i = i.reshape(-1, 2); m, l = sp.csgraph.connected_components(sp.csr_matrix((np.ones(len(i)), (i[:, 0], i[:, 1])), (len(q), len(q))), directed=False); s.n = n; s.t = np.concatenate([t, np.c_[u, n + l[i[:, 0]]]]).astype(np.int32); s.L = sp.csr_matrix((1 / np.bincount(l)[l], (l, q)), (m, n))
    def at(s, x): return np.concatenate([x, s.L @ x])
def around(q, *below):
    """the distance field of closed pieces [(Shut, points)], its box holding them whole: where the box cuts through a body its inside would count as outside"""
    X = [s.at(x) for s, x in below]; o = np.cumsum([0] + [len(x) for x in X]); X_ = np.concatenate(X); T = np.concatenate([s.t + a for (s, _), a in zip(below, o)]); C_ = X_[np.unique(T)]; return kit.SDF(X_, T, h=.009, band=.030, rc=.0056, lo=np.minimum(q.min(0), C_.min(0)) - .03, hi=np.maximum(q.max(0), C_.max(0)) + .03)
def drape(s, path, below, frames=5, last=22, free=None, shut=None):
    """carries the sheet along the path; below(step) gives what lies underneath at that step as [(Shut, points)]"""
    x = kit.f64(lbs(s.xT, s.W, path[0])).copy(); v = np.zeros_like(x); none = (kit.i32(np.zeros((0, 2))), np.zeros(0), np.zeros(0)); gap = s.gap
    again = False
    for k, M in enumerate(path):
        y = lbs(s.xT, s.Wp, M)
        if k: A1, t1 = mats(s.Wc, M); A0, t0 = mats(s.Wc, path[k - 1]); q = np.linalg.solve(A0 + 1e-3 * np.eye(3), (x - t0)[..., None])[..., 0]; far = np.linalg.norm(q - s.xT, axis=1, keepdims=True); q = s.xT + (q - s.xT) * np.minimum(1, .15 / np.maximum(far, 1e-9)); x = kit.f64(np.einsum("vij,vj->vi", A1, q) + t1).copy()
        if free: x, y = free(x, M, k), free(y, M, k)
        sdf = around(x, *below(k)); left = last if k == len(path) - 1 else frames
        while left > 0:
            f_ = min(left, 5); left -= f_; v[:] = 0
            kit.cloth_run(x, v, s.w, s.t, s.dm, s.K, s.sv, s.B, s.rest.copy(), s.kb, *none, np.arange(s.n), y, y, s.pin, sdf, gap, frames=f_, substeps=16, gravity=s.stuff.get("g", 3.), thickness=.0035, friction=s.stuff.get("mu", .25), self_dist=s.stuff.get("self", .008), max_push=.0015, max_speed=3., threads=1)
            if free and (left or k < len(path) - 1): z = free(x, M, k); left += 3 * (left == 0 and np.abs(z - x).max() > .006 and not again); again = left == 3; x = kit.f64(z).copy()          # what the thigh has pushed through meanwhile comes back over it
    for r in range(3 if shut else 0):          # thigh and calf, upper and lower sleeve press against each other instead of going into each other
        need, nn = shut(x)
        if need.max() < 5e-4: break
        v[:] = 0; kit.cloth_run(x, v, s.w, s.t, s.dm, s.K, s.sv, s.B, s.rest.copy(), s.kb, *none, np.arange(s.n), *[np.where((need > 0)[:, None], x + nn * need[:, None], y)] * 2, np.maximum(s.pin, 30. * (need > 0)), sdf, gap, frames=6, substeps=16, gravity=s.stuff.get("g", 3.), thickness=.0035, friction=s.stuff.get("mu", .25), self_dist=s.stuff.get("self", .008), max_push=.0015, max_speed=3., threads=1)
    return x

_D = {}
def begin(f): _D.update(pickle.load(open(f, "rb"))); [q.ready() for q in _D["sheets"].values()]
def moment(k):
    """the three garments draped in one pose, one over the other"""
    t0 = time.time(); D = _D; path = D["rig"].path(k); J, H, K = (D["sheets"][n] for n in ("jacket", "hoodie", "jeans")); (bx, bt, bW), Z = D["body"], D["shut"]; out = {}
    skin_ = [limbs(D["rig"], lbs(bx, bW, M), bW, M) for M in path]; add = lambda s, y, M: np.einsum("vij,vj->vi", mats(s.W, M)[0], y)
    out["jeans"] = drape(K, path, lambda i: [(Z["legs"], skin_[i])], shut=lambda x: folded(D["rig"], K, x, path[-1], "jeans")); A0, t_ = mats(K.W, path[-1]); off = np.einsum("vij,vi->vj", A0, out["jeans"] - lbs(K.xT, K.W, path[-1])); n = len(path); kj = lambda i: lbs(K.xT, K.W, path[i]) + add(K, off, path[i]) * ((i + 1) / n) ** 1.0          # on the way it is taken as growing evenly
    kj_ = [kj(i) if i < n - 1 else out["jeans"] for i in range(n)]
    out["hoodie"] = drape(H, path, lambda i: [(Z["jeans"], kj_[i]), (Z["trunk"], skin_[i])], free=lambda x, M, i: lifted(D["rig"], H, x, M, (kj_[i], K.t))); A0, _ = mats(H.W, path[-1]); offh = np.einsum("vij,vi->vj", A0, out["hoodie"] - lbs(H.xT, H.W, path[-1])); hj_ = [lbs(H.xT, H.W, path[i]) + add(H, offh, path[i]) * ((i + 1) / n) if i < n - 1 else out["hoodie"] for i in range(n)]
    J = copy.copy(J); J.pin = J.pin.copy()          # for this moment only
    for q, (hold, edge) in J.hold.items(): R = path[-1][0]; ix = D["rig"].N.index; d = (R[ix("Hips")].T @ R[ix(q + "UpLeg")]) @ np.array([0, 0, -1.]); J.pin += edge * (1 - ss((.7071 * (d[2] - d[1]) + .08) / .25)) + hold * (1 - ss((-(R[ix("Spine2")].T @ R[ix(q + "Arm")])[1, 0] * (1 if q == "Left" else -1) - .10) / .30))          # an arm that reaches forward pushes the chest's cloth together: held there it would only turn over. A thigh that comes up lifts the hem: then the front edge has to bulge
    for B in (J.stuff["B"], 9e-4):          # canvas is stiff; where that lets a high thigh through (it then bulges too little to get over it), it is taken as softer
        J.stuff = dict(J.stuff, B=B); J.ready(); out["jacket"] = drape(J, path, lambda i: [(Z["hoodie"], hj_[i]), (Z["jeans"], kj_[i]), (Z["arms"], skin_[i])], shut=lambda x: folded(D["rig"], J, x, path[-1], "jacket")); u_ = under(D["rig"], J, out["jacket"], path[-1], (kj_[-1], K.t))
        if u_ < 8: break
    return k, out, time.time() - t0, n

def setup(G):
    """everything the draping needs, in the bind pose"""
    import game
    PA, PT = pose(), game.t_pose(); M = np.stack([PA.A[b] @ np.linalg.inv(PT.A[b]) for b in range(len(NAMES))]); RA = np.array([(lambda q: q[0] @ q[2])(np.linalg.svd(m)) for m in M]); R = Rig(G, RA); P = G["parts"]; ix = {b: i for i, b in enumerate(R.N)}
    man = Mannequin(boots=0); bx = man.at(PT); dom = man.W[man.t].sum(1).argmax(1); has = lambda *q: np.isin(dom, [ix[s + b] for b in q for s in (("Left", "Right") if b in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg") else ("",))]); D = dict(rig=R, body=(bx, man.t, man.W), legs=man.t[has("Hips", "UpLeg", "Leg", "Spine")], arms=man.t[has("Arm", "ForeArm", "Shoulder", "Neck")], trunk=man.t[has("Hips", "Spine", "Spine1", "Spine2", "Shoulder", "Neck", "Arm")]); S = {}
    def tee(x, W): A, t = game.blend(W, PA, PT); return np.linalg.solve(A, (x - t)[..., None])[..., 0]
    W_of = lambda W, *q: W[:, [ix[b] for b in q]].sum(1); both = lambda b: ("Left" + b, "Right" + b)
    # jeans: held at the waist and where they rest on the boots
    ps = [p for p in P if p["name"] == "jeans"]; f, inv, o, t = welded(ps); c = lambda k: np.concatenate([p[k] for p in ps])[f].astype(float); x, W = c("x"), c("W"); hip = W_of(W, "Hips", "Spine", "Spine1"); H_ = lambda b: np.array(PA.heads["mixamorig:" + b]); fork = x[np.argmin(np.where((np.abs(x[:, 0]) < .012) & (x[:, 2] > .6), x[:, 2], 9))]; pin = .08 + 40 * ss((x[:, 2] - .985) / .05) + 40 * ss((.125 - x[:, 2]) / .06) + 20 * ss((x[:, 2] - .90) / .05) * ss((hip - .55) / .35) + 40 * ss((x[:, 2] - .945) / .03) + 6 * ss((.09 - np.linalg.norm(x - fork, axis=1)) / .05); S["jeans"] = Sheet(x, t, W, c("xt"), dict(rho=.45, k=2200, shear=.12, B=2.5e-4, mu=.2), pin); S["jeans"].ids = [i for i, p in enumerate(P) if p["name"] == "jeans"]; S["jeans"].inv, S["jeans"].o = inv, o
    # hoodie: whole, although most of it is never seen; its sleeves are the skeleton's affair
    x, t, W = G["under"]["hoodie"]; arm = W_of(W, *both("Arm"), *both("ForeArm"), *both("Hand")); top = ss((x[:, 2] - 1.36) / .08); fr = ss((-.02 - x[:, 1]) / .06); pin = .10 + 40 * np.maximum(top, ss((arm - .2) / .3)) + (14 + (BAND[0] - 14) * fr) * ss((1.02 - x[:, 2]) / .05); S["hoodie"] = Sheet(x, t, W, tee(x, W), dict(rho=.30, k=700, shear=.2, B=1.2e-4, mu=.15), pin); S["hoodie"].front = fr * ss((1.02 - x[:, 2]) / .05); D["torso"] = t[(arm[t].max(1) < .5)]
    # jacket: held under the collar and hood, and from the elbow's lower half to the cuff
    ps = [p for p in P if p["name"] == "jacket"]; f, inv, o, t = welded(ps); x, W = c("x"), c("W"); from scipy.spatial import cKDTree
    d = cKDTree(np.concatenate([p["x"] for p in P if p["name"].split(".")[0] in ("collar", "hood")])).query(x)[0]; low = W_of(W, *both("ForeArm")); cuff = np.concatenate([p["x"] for p in P if p["name"] == "hoodie" and p["group"] == "Arms"]); dc = cKDTree(cuff).query(x)[0]; pin = .06 + 40 * ss((.030 - d) / .022) + 40 * ss((.09 - dc) / .05) + 1.5 * ss((low - .6) / .4)
    # its upper half stays where the chest has it: a pocket does not wander into the armpit, the front edge hangs straight. The armhole, the side and the hem give way
    pc = np.zeros((len(x), 3)); [np.add.at(pc[:, j], inv[a + p["t"][np.char.endswith(p["isl"].astype(str), n)]].ravel(), 1) for p, a in zip(ps, o) for j, n in enumerate(("front_l", "front_r", "back"))]; e = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); q, n_ = np.unique(e, axis=0, return_counts=True); q = np.unique(q[n_ == 1]); q = q[(x[q, 2] > 1.02) & (pc[q, :2].sum(1) > 0)]; slv = np.unique(inv[o[[i for i, p in enumerate(ps) if p["group"] == "Arms"][0]] + np.arange(len(ps[[p["group"] for p in ps].index("Arms")]["x"]))]); front = pc[:, :2].sum(1) > 0; seam = np.intersect1d(slv, np.nonzero(pc.sum(1) > 0)[0]); ds = cKDTree(x[seam]).query(x)[0]; de = cKDTree(x[q]).query(x)[0]; high = ss((x[:, 2] - 1.16) / .14)
    m = front * ss((ds - PATCH[0]) / PATCH[1]) * high * ss((1.525 - x[:, 2]) / .055); Wp = W.copy()
    for S_ in ("Left", "Right"):
        for b, k in (("Arm", 1), ("ForeArm", 1), ("Shoulder", PATCH[2])): lost = Wp[:, ix[S_ + b]] * m * k; Wp[:, ix[S_ + b]] -= lost; Wp[:, ix["Spine2"]] += lost
    edge = PATCH[4] * front * ss((.07 - de) / .05) * ss((x[:, 2] - 1.02) / .2); pin = pin + PATCH[5] * ss((ds - .04) / .06) * ss((x[:, 2] - 1.10) / .15)
    S["jacket"] = Sheet(x, t, W, c("xt"), dict(rho=.45, k=2500, shear=.12, B=2.5e-3, mu=.05), pin); S["jacket"].Wp = Wp; S["jacket"].front = front * ss((1.10 - x[:, 2]) / .10); S["jacket"].hold = {q: (PATCH[3] * m * (np.sign(x[:, 0]) == k), edge * (np.sign(x[:, 0]) == k)) for q, k in (("Left", 1), ("Right", -1))}; S["jacket"].ids = [i for i, p in enumerate(P) if p["name"] == "jacket"]; S["jacket"].inv, S["jacket"].o = inv, o
    # what each lies on, closed; of the jeans the shins are left away
    K, H = S["jeans"], S["hoodie"]; kn = R.h[ix["LeftLeg"], 2]; D["shut"] = dict(legs=Shut(D["legs"], len(bx)), trunk=Shut(D["trunk"], len(bx)), arms=Shut(D["arms"], len(bx)), hoodie=Shut(D["torso"], H.n), jeans=Shut(K.t[K.xT[K.t][:, :, 2].min(1) > kn + .07], K.n)); D["under"] = dict(jeans=("legs",), hoodie=("jeans", "trunk"), jacket=("hoodie", "jeans", "arms")); Z = D["shut"]
    # from step to step the jacket's lower part is taken along by the leg beneath it, so that a rising thigh lifts it instead of slipping past it
    J = S["jacket"]; f, b, _ = kit.BVH(K.x, K.t).closest(J.x); a_ = (ss((1.12 - J.x[:, 2]) / .12) * (1 - ss((W_of(J.W, *both("Arm"), *both("ForeArm")) - .1) / .3)))[:, None]; J.Wc = (1 - a_) * J.W + a_ * np.einsum("nk,nkb->nb", b, K.W[K.t[f]])
    f, b, _ = kit.BVH(K.x, K.t).closest(H.x); a_ = (BAND[1] * ss((1.06 - H.x[:, 2]) / .07) * ss((-.02 - H.x[:, 1]) / .06))[:, None]; H.Wc = (1 - a_) * H.W + a_ * np.einsum("nk,nkb->nb", b, K.W[K.t[f]])          # the same for the band in front
    # nobody is pressed further apart than he was sculpted
    MA = R.path("A")[-1]; a = {n: lbs(s.xT, s.W, MA) for n, s in S.items()}; a["skin"] = lbs(bx, man.W, MA)
    for n, u in D["under"].items(): d = around(a[n], *[(Z[k], a.get(k, a["skin"])) for k in u])(a[n]); S[n].gap = np.clip(d - .0002, -.003, .0045) - .0035; print("  %-7s %5d points; %d of them lie deeper than the layer beneath when he is sculpted" % (n, S[n].n, (d < 0).sum()))
    D["sheets"] = S; return D
def drape_all(G, which=TRAIN):
    D = setup(G); f = KEPT + ".in"; pickle.dump(D, open(f, "wb")); t0 = time.time(); out = {}
    with ProcessPoolExecutor(AT_ONCE, initializer=begin, initargs=(f,)) as ex:
        for k, o, s, n in ex.map(moment, which): out[k] = o; print("  %-7s %4.1fs %2d steps   moved by %s mm (mean, most)" % (k, s, n, ", ".join("%s %.0f %.0f" % (g, *(lambda d: (1e3 * d.mean(), 1e3 * d.max()))(np.linalg.norm(x - lbs(D["sheets"][g].xT, D["sheets"][g].W, D["rig"].path(k)[-1]), axis=1))) for g, x in o.items())), flush=True)
    os.remove(f); D["moves"] = out; pickle.dump(D, open(KEPT, "wb")); print("  draped in %.0fs" % (time.time() - t0)); return D
# ---------------------------------------------------------------- shapes
def zones(name, s, h, R_, collar=None):
    """where on this garment each shape may do anything: 1 inside, falling to 0 at its borders"""
    x = s.xT; X, Z = x[:, 0], x[:, 2]; o = {}; calm = ss((cKDTree(s.hood).query(x)[0] - .010) / .06) if getattr(s, "hood", None) is not None else 1; e = np.sort(s.t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); u, c = np.unique(e, axis=0, return_counts=True); u = np.unique(u[c == 1]); waist = ss((np.linalg.norm(x[:, None] - x[u[Z[u] > .85]][None], axis=2).min(1) - .010) / .09) if name == "jeans" else 1          # the cut edge of the jeans stays under the hoodie's band
    for q in R_:
        nm, side = (q["name"].split("_") + ["L"])[1:3]; k = 1 if side == "L" else -1; S_ = "Left" if k > 0 else "Right"; el, kn = h[S_ + "ForeArm"], h[S_ + "Leg"]
        if nm[:5] == "Thigh": m = (ss((k * X + .26) / .34) * ss((1.34 - Z) / .20) if name != "jeans" else ss((k * X + .08) / .11) * ss((Z - kn[2] - .02) / .12) * waist) * ss((.30 - k * X) / .06)
        elif nm == "Bend": m = ss((1.40 - Z) / .16) if name != "jeans" else np.zeros(s.n)
        elif nm[:3] == "Arm": m = ss((k * X + .26) / .34) * ss((k * el[0] + .09 - k * X) / .10) * calm if name != "jeans" else np.zeros(s.n)
        elif nm == "Elbow": m = ss((.19 - np.linalg.norm(x - el, axis=1)) / .10) if name == "jacket" else np.zeros(s.n)
        else: m = ss((.27 - np.linalg.norm(x - kn, axis=1)) / .11) if name == "jeans" else np.zeros(s.n)
        # the hood has no shapes of its own and lies on the shoulders: what is under its rim must not rise with the arm
        o[q["name"]] = m * (ss((cKDTree(collar).query(x)[0] - .005) / .10) if name == "jacket" and collar is not None else 1)          # the collar is held by the neck, so is the cloth it is sewn to
    return o
def solve(s, w, A, r, c, m, lam=.08, far=30.):
    """shapes (J, n, 3) in the bind pose which, mixed by w (K, J) and turned by the bones A (K, n, 3, 3), come closest to what is missing r (K, n, 3); c (K, n) how much each counts, m (J, n) where a shape may act"""
    J = w.shape[1]; n = s.n; N = np.zeros((n, 3 * J, 3 * J)); b = np.zeros((n, 3 * J)); u = np.arange(3)
    for k in range(len(w)):
        j = np.nonzero(w[k] > 1e-6)[0]
        if not len(j): continue
        AA = np.einsum("nij,nik->njk", A[k], A[k]) * c[k][:, None, None]; Ar = np.einsum("nij,ni->nj", A[k], r[k]) * c[k][:, None]
        for a in j:
            b[:, 3 * a:3 * a + 3] += w[k, a] * Ar
            for d in j: N[:, 3 * a:3 * a + 3, 3 * d:3 * d + 3] += w[k, a] * w[k, d] * AA
    dg = np.repeat(lam + far * (1 - m) ** 2 / np.maximum(m, .02), 3, 0).T; N[:, np.arange(3 * J), np.arange(3 * J)] += dg; S = np.linalg.solve(N, b[..., None])[..., 0].reshape(n, J, 3).transpose(1, 0, 2); return S * (m > .001)[..., None]
def evened(s, S, it):
    """the shapes smoothed over the cloth, it (one number, or one for each point) times"""
    A, _ = adjacency(s.t, s.n); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; S = np.moveaxis(S, 0, 1).reshape(s.n, -1)
    it = np.broadcast_to(it, s.n)
    for i in range(int(it.max())): S = S + .5 * np.clip(it - i, 0, 1)[:, None] * (L @ S - S)
    return np.moveaxis(S.reshape(s.n, -1, 3), 1, 0)
def pairs(t):
    """the two triangles on either side of each inner edge"""
    e = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); k = e[:, 0].astype(np.int64) * (t.max() + 1) + e[:, 1]; o = np.argsort(k, kind="stable"); k = k[o]; m = np.nonzero(k[1:] == k[:-1])[0]; return np.c_[o[m] // 3, o[m + 1] // 3]
def sharp(x, t, q): c = x[t]; n = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); return (n[q[:, 0]] * n[q[:, 1]]).sum(1)
def flat(s, k, ridge=.0035):
    """what the front of a thigh needs when the leg goes back: the slack folds round it are pulled out, and two straight lines run from hip and groin to the knee"""
    x = s.x; m = ss((-.005 - x[:, 1]) / .05) * ss((x[:, 2] - .58) / .08) * (1 - ss((x[:, 2] - .93) / .04)) * ss((k * x[:, 0] - .005) / .03); e = (evened(s, s.xT[None], 40)[0] - s.xT); n = kit.vertex_normals(s.xT, s.t); e = (e * n).sum(1) + .002; e = e * .9
    for a, b in (((.165, .90), (.105, .56)), ((.050, .83), (.085, .56))): a, b = np.array(a), np.array(b); p = np.c_[k * x[:, 0], x[:, 2]] - a; u = unit(b - a); l = p @ u; e += ridge * np.exp(-((p @ np.array([-u[1], u[0]])) / .011) ** 2) * ss(l / .06) * ss((np.linalg.norm(b - a) - l) / .06)
    return n * (e * m)[:, None]
# the stiff canvas of the jacket is fitted more calmly than the other two:
GROW = (5, 8)          # how far around a fold it is smoothed, in rows of points, and how often
AFTER = 10          # rounds of contact after the last smoothing (the others: 4)
LAM = 1.          # how much a shape costs: a high price keeps two shapes from growing against each other and folding the hem
LAP = 60.          # how much cloth comes along with a point that is pushed out (the others: 1.5)
HEMS = 12          # how often the hem in front is smoothed where a thigh pushes it up
WAY = ["stand:%s:%s" % (k, f) for k in ("crouch", "swing", "sneak", "run2") for f in (.25, .5, .75) if not (k in ("crouch", "swing") and f == .5)]          # nothing may come through on the way there either
def fitted(D, R_, rounds=12, say=True, smooth=dict(jeans=6, hoodie=4, jacket=3), only=("jeans", "hoodie", "jacket"), out_=None, state=None):
    rig = D["rig"]; T = D["moves"]; ks = [k for k in TRAIN if k in T]; more = [k for k in WAY + ["hero", "light", "reach", "fists", "walk4", "sneak3"]]; al = ks + more; h = dict(zip(rig.N, rig.h)); L_ = [rig.local(rig.world(k)) for k in al]; M = [rig.place(q) for q in L_]; w = np.array([[drive.weights_of(dict(shapes=R_), dict(zip(rig.N, m[0])))[q["name"]] for q in R_] for m in M]); K0 = len(ks); out, now = state if state else ({}, {}); (bx, bt, bW) = D["body"]
    for g in only:
        s = D["sheets"][g]; Z = zones(g, s, h, R_, D.get("collar")); m = np.array([Z[q["name"]] for q in R_]); A = [mats(s.W, q)[0] for q in M]; y0 = [lbs(s.xT, s.W, q) for q in M]; bad_ = [g == "jacket" and under(rig, s, T[k][g], m_, (T[k]["jeans"], D["sheets"]["jeans"].t)) > 7 for k, m_ in zip(ks, M)]; r = [T[k][g] - y if not b else np.zeros((s.n, 3)) for k, y, b in zip(ks, y0, bad_)] + [np.zeros((s.n, 3))] * len(more); c = [np.full(s.n, float(TRAIN[k]) if not b else 1e-4) for k, b in zip(ks, bad_)] + [np.full(s.n, 1e-4)] * len(more)          # a moment in which the draping itself failed teaches nothing
        if any(bad_) and say: print("  %-7s left out, a thigh went through: %s" % (g, " ".join(k for k, b in zip(ks, bad_) if b)))
        spots = [(h[q + "Arm"] + d_, r_, i_) for q, k in (("Left", 1), ("Right", -1)) for d_, r_, i_ in (((.05 * k, 0, -.08), .13, 14), ((0, -.12, -.05), .13, 10))] + [(np.array([k * .14, -.13, 1.02]), .22, HEMS) for k in (1, -1)] * (g == "jacket") if g != "jeans" else [(np.array([0, h["LeftUpLeg"][1], h["LeftUpLeg"][2] - .10]), .20, 24)]; it_ = np.full(s.n, float(smooth[g]))
        for c_, r_, i_ in spots: it_ = np.maximum(it_, i_ * ss((r_ - np.linalg.norm(s.xT - c_, axis=1)) / (.6 * r_)))          # under the arms, beside the chest pockets and in the groin cloth folds tighter than four bones can follow: there only the broad move is taken over. The same where the jacket's hem is pushed up by a thigh: it bulges, and does not fold under
        S0 = solve(s, np.c_[w, np.ones(len(w))], A, r, c, np.r_[m, np.ones((1, s.n))])[-1]; r = [q - np.einsum("nij,nj->ni", a, S0) if k < K0 else q for k, (q, a) in enumerate(zip(r, A))]          # what is the same in every moment is how the cloth settles, not how he moves
        Q = pairs(s.t); bare = np.array([sharp(y, s.t, Q) for y in y0])
        def unfold(S, n, lim=.15):
            """where a shape folds the cloth over sharply although the bones alone do not, it is smoothed until it lies open"""
            for i in range(n):
                with ThreadPoolExecutor(AT_ONCE) as ex: f = np.array(list(ex.map(lambda k: sharp(go(S, k), s.t, Q), range(len(al)))))
                bad = ((f < lim) & (bare > f + .35)).any(0)
                if not bad.any(): break
                hot = np.zeros(s.n); hot[np.unique(s.t[Q[bad]])] = 1; wide = GROW if g == "jacket" else (2, 6); hot = np.minimum(evened(s, np.minimum(evened(s, hot[None, :, None].repeat(3, 2), wide[0])[:, :, :] * 3, 1), wide[0])[0, :, 0] * 2, 1); S = evened(s, S, wide[1] * hot)
            if say: print("  %-7s %d edges still folded over by the shapes after %d rounds of smoothing" % (g, bad.sum(), i + 1))
            return S
        if g == "jeans":
            for q, k_ in (("L", 1), ("R", -1)): e = flat(s, k_); j = [a["name"] for a in R_].index("Fit_ThighBack_" + q); r = [a + np.einsum("nij,nj->ni", A[i], e) * w[i, j] if i < K0 else a for i, a in enumerate(r)]
        S = evened(s, solve(s, w, A, r, c, m, lam=LAM if g == "jacket" else .08), it_); go = lambda S, k: y0[k] + np.einsum("nij,nj->ni", A[k], np.einsum("j,jnc->nc", w[k], S)); r0 = [q.copy() for q in r[:K0]]; d0 = [np.linalg.norm(q, axis=1) for q in r0]
        if g == "jeans":
            for it in range(8):
                def meet(k): need, nn = folded(rig, s, go(S, k), M[k], g); return nn * need[:, None], .12 + 20 * need / (need + .001), (need > .002).sum()
                with ThreadPoolExecutor(AT_ONCE) as ex: dr, dc, tot = zip(*ex.map(meet, range(len(al))))
                if not sum(tot): break
                S = S + 1.4 * solve(s, w, A, dr, dc, m, lam=.03)
                if it < 5: S = evened(s, S, 1.5 * ss((.20 - np.minimum(*[np.linalg.norm(s.xT - h[q + "Leg"], axis=1) for q in ("Left", "Right")])) / .08))
            if say: print("  %-7s thigh in calf, points more than 2 mm after %d rounds: %s" % (g, it + 1, " ".join("%s %d" % (q, v) for q, v in zip(al, tot) if v)))
        if g != "jeans":
            hem = .003 * ss((1.08 - s.xT[:, 2]) / .08) * (s.xT[:, 1] < .02) * (1 - ss((abs(s.xT[:, 0]) - .08) / .05)) * (g == "hoodie") + .005 * getattr(s, "front", 0 * s.xT[:, 0]) * (g == "jacket")          # contact is felt at the points only and the band's faces are three fingers wide: in the open front it keeps more distance from the thigh, or this comes through between them
            free = 1 - ss((s.W[:, [i for i, q in enumerate(rig.N) if q.endswith(("Arm", "Hand"))]].sum(1) - .3) / .4); Ad, _ = adjacency(s.t, s.n);          # a sleeve may press against the body
            Ad = (Ad > 0).astype(float); dg_ = np.asarray(Ad.sum(1)).ravel(); Lp = (sp.diags(dg_) - Ad).tocsc()
            far_ = .025 + .020 * getattr(s, "front", np.zeros(s.n))          # how far out the layer beneath may stick through; at the band in front a whole thigh does
            for it in range(rounds + AFTER * (g == "jacket") + 4 * (g != "jacket")):
                if it == rounds: S = unfold(S, 10)
                def touch(k):
                    y = go(S, k); d, nn = around(y, *[(D["shut"][q], now[(q, k)]) for q in D["under"][g] if q in ("jeans", "hoodie")])(y, True); need = np.clip(np.minimum(s.gap + .0035, .0035) + .0015 + hem - d, 0, .02) * (d < .0275) * free; N_ = kit.vertex_normals(y, s.t); L_ = [(D["shut"][q], now[(q, k)]) for q in D["under"][g] if q in ("jeans", "hoodie")]; o = np.cumsum([0] + [len(x) for _, x in L_]); T_ = np.concatenate([D["sheets"][q].t + a for q, a in zip([q for q in D["under"][g] if q in ("jeans", "hoodie")], o)]); C_ = np.concatenate([x for _, x in L_]); j = np.nonzero(need > 1e-4)[0]; f, _, l = kit.BVH(C_, T_).rays(y[j] + N_[j] * far_[j, None], -N_[j], 0, .05); c = C_[T_[f]]; ok = (f >= 0) & (np.einsum("ni,ni->n", unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])), N_[j]) > .4); up = far_[j] - l + .004; ok &= (up > 0) & (up < far_[j] - .001); nn[j[ok]] = N_[j[ok]]; need[j[ok]] = up[ok] * free[j[ok]]          # straight up through the layer it sank into
                    e = np.zeros_like(y) if g == "jacket" else lifted(rig, s, y, M[k], (now[("jeans", k)], D["sheets"]["jeans"].t), .005) - y; l = np.linalg.norm(e, axis=1); j = (l > need) & (s.front > .3); nn[j] = e[j] / l[j, None]; need[j] = np.minimum(l[j], .06)          # the band comes out over a raised thigh, not sideways past it
                    e, n_ = folded(rig, s, y, M[k], g); nn = np.where((e > need)[:, None], n_, nn); need = np.maximum(need, e)
                    hit = np.where(need > 2e-4, 1., .02); P = splu((sp.diags(hit) + (LAP if g == "jacket" else 1.5) * Lp).tocsc()).solve(hit[:, None] * nn * need[:, None]); q = np.linalg.norm(P, axis=1); return P, .12 + 20 * q / (q + .001), (need > .002).sum(), need > .002          # what is pushed out takes the cloth around it along
                with ThreadPoolExecutor(AT_ONCE) as ex: dr, dc, tot, _ = zip(*ex.map(touch, range(len(al))))
                S = S + 1.4 * solve(s, w, A, dr, dc, m, lam=.03)
                if out_ is not None and it == rounds + 3: out_[g] = {al[k]: s.xT[touch(k)[3]] for k in range(len(al))}
                if it % 3 == 2 and it < rounds: S = unfold(S, 3)
                if say: print("  %-7s round %d, points more than 2 mm too deep: %s" % (g, it, " ".join("%s %d" % (q.replace("stand:", ""), v) for q, v in zip(al, tot) if v)), flush=True)
        for k in range(len(al)): now[(g, k)] = go(S, k)
        if say: print("  %-7s mm off, bones alone -> with shapes: %s" % (g, "  ".join("%s %.0f>%.0f" % (q, 1e3 * np.sqrt((a ** 2).mean()), 1e3 * np.sqrt(((now[(g, k)] - y0[k] - r0[k]) ** 2).sum(1).mean())) for k, (q, a) in enumerate(zip(ks, d0)))), flush=True)
        if g == "jeans": S = unfold(S, 10)          # the others end with contact: smoothed once more they would sink in again
        for k in range(len(al)): now[(g, k)] = go(S, k)
        for u in ("jeans", "hoodie")[:dict(hoodie=1, jacket=2).get(g, 0)]:
            if u in out: give_way(u, g, D["sheets"], out, now, w, [mats(D["sheets"][u].W, q)[0] for q in M], zones(u, D["sheets"][u], h, R_), R_, al, say)
        out[g] = S; print("  %-7s largest offsets, mm: %s" % (g, "  ".join("%s %.0f" % (q["name"][4:], 1e3 * np.linalg.norm(S[j], axis=1).max()) for j, q in enumerate(R_))))
    return out, w, al
def give_way(u, g, sheets, out, now, w, A, Z, R_, al, say, reach=.030, clear=.0035, rounds=3):
    """where the hoodie's band still cannot be lifted off a raised thigh, the denim under it gives way: nobody sees it there, but a thigh that comes through the band shows from afar. Under the jacket's hem the same, for the denim and for the hoodie"""
    j, s = sheets[u], sheets[g]; Ad, _ = adjacency(j.t, j.n); Ad = (Ad > 0).astype(float); m = np.array([Z[q["name"]] for q in R_])
    def press(k):
        x, y = now[(u, k)], now[(g, k)]; n = kit.vertex_normals(x, j.t); f, _, l = kit.BVH(y, s.t).rays(x - reach * n, n, 0, reach + clear); c = y[s.t[np.maximum(f, 0)]]; e = np.where((f >= 0) & (np.einsum("ni,ni->n", unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])), n) > .2), reach + clear - l, 0); first = e
        for i in range(2 * (g == "jacket" and u == "jeans")): e = np.maximum(e, .8 * np.asarray(Ad.multiply(e[None]).tocsr().max(1).todense()).ravel())          # past the hem the thigh comes back out gently, else its next points still stand over the edge
        return -n * e[:, None], 1.5 + 20 * e / (e + .001), (first > .002 + clear).sum()
    for it in range(rounds):
        with ThreadPoolExecutor(AT_ONCE) as ex: dr, dc, tot = zip(*ex.map(press, range(len(al))))
        dS = solve(j, w, A, dr, dc, m, lam=.03); out[u] = out[u] + dS
        for k in range(len(al)): now[(u, k)] = now[(u, k)] + np.einsum("nij,nj->ni", A[k], np.einsum("j,jnc->nc", w[k], dS))
        if say: print("  %-7s under the %s, round %d, points more than 2 mm above it: %s" % (u, g, it, " ".join("%s %d" % (q.replace("stand:", ""), v) for q, v in zip(al, tot) if v)), flush=True)
def facing(D, S, R_):
    """what the normals need on top: turned by the same mixed bones as the points they lean the wrong way where the cloth is pulled or sheared, and the armpit goes black. So they are fitted to the bent cloth itself, as the points were"""
    rig = D["rig"]; ks = list(TRAIN) + WAY; h = dict(zip(rig.N, rig.h)); o = {}; M = [rig.place(rig.local(rig.world(k))) for k in ks]; w = np.array([[drive.weights_of(dict(shapes=R_), dict(zip(rig.N, q[0])))[r["name"]] for r in R_] for q in M]); c_ = [float(TRAIN.get(k, .3)) for k in ks]
    for g, S_ in S.items():
        s = D["sheets"][g]; n0 = s.nt; Z = zones(g, s, h, R_, D.get("collar")); r = []
        for k, q in enumerate(M): y = lbs(s.xT + np.einsum("j,jnc->nc", w[k], S_), s.W, q); A = mats(s.W, q)[0]; r.append(unit(np.linalg.solve(A + 1e-4 * np.eye(3), kit.vertex_normals(y, s.t)[..., None])[..., 0]) - n0)
        pit = ss((.13 - np.minimum(*[np.linalg.norm(s.xT - h[q + "Arm"] - (0, -.06, -.04), axis=1) for q in ("Left", "Right")])) / .06)          # before the armpit the moves with a raised arm count most: elsewhere it is folded away, there one looks into it
        o[g] = evened(s, solve(s, w, np.broadcast_to(np.eye(3), (len(ks), s.n, 3, 3)), r, [np.full(s.n, c) * (1 + 5 * pit * (k in ("swing", "sneak4", "sneak"))) for k, c in zip(ks, c_)], np.array([np.minimum(1, 3 * Z[q["name"]]) for q in R_]), lam=.03), 1 - .7 * pit)
        b = [np.degrees(np.arccos(np.clip((unit(np.einsum("nij,nj->ni", mats(s.W, q)[0], n0 + np.einsum("j,jnc->nc", w[k], N_))) * kit.vertex_normals(lbs(s.xT + np.einsum("j,jnc->nc", w[k], S_), s.W, q), s.t)).sum(1), -1, 1))) for N_ in (np.array([kit.vertex_normals(s.xT + e, s.t) for e in S_]) - kit.vertex_normals(s.xT, s.t), o[g]) for k, q in enumerate(M)]; K = len(ks); print("  %-7s normals more than 40 degrees off the cloth, points in all moments: %d with the shape's own normals, %d fitted" % (g, sum((e > 40).sum() for e in b[:K]), sum((e > 40).sum() for e in b[K:])))
    return o
def ease(G, D):
    """where the broad folds of the sculpt open when he moves and must not be painted on in the normal map (bake.py): round the armholes, half as much on the front of the thighs"""
    for g in ("jacket", "jeans"):
        s = D["sheets"][g]; x = s.x; q = [np.unique(s.inv[a:b]) for a, b in zip(s.o, s.o[1:])]; d = cKDTree(x[np.intersect1d(q[0], q[-1])]).query(x)[0] if g == "jacket" else 0; k = ss((.095 - d) / .055) * (1 - ss((x[:, 2] - 1.485) / .04)) if g == "jacket" else .6 * ss((-.01 - x[:, 1]) / .05) * ss((x[:, 2] - .60) / .08) * (1 - ss((x[:, 2] - .92) / .05))
        for j, i in enumerate(s.ids): G["parts"][i]["ease"] = k[s.inv[s.o[j]:s.o[j + 1]]].astype(np.float32)
def about(a, b):
    """the smallest turn that takes direction a to direction b"""
    v = np.cross(a, b); c = np.maximum((a * b).sum(1), -.95); K = np.zeros((len(a), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]; return np.eye(3) + K + np.einsum("nij,njk->nik", K, K) / (1 + c)[:, None, None]
class Hold:
    """points that belong to a sheet: each keeps its place over the spot of the cloth it lies on"""
    def __init__(s, sh, p): s.sh = sh; s.p = p; f, s.b, s.d = kit.BVH(sh.xT, sh.t).closest(p); s.c = sh.t[f]; s.q = s.at(sh.xT); s.n0 = kit.vertex_normals(sh.xT, sh.t); s.nt = getattr(sh, "nt", s.n0)
    def at(s, a): return np.einsum("nk,nkc->nc", s.b, a[s.c])
    def moved(s, S, n, F): R = about(unit(s.at(s.n0)), unit(s.at(kit.vertex_normals(s.sh.xT + S, s.sh.t)))); return s.q + s.at(S) + np.einsum("nij,nj->ni", R, s.p - s.q) - s.p, np.einsum("nij,nj->ni", about(unit(s.at(s.nt)), unit(s.at(s.nt + F))), n) * np.linalg.norm(s.at(s.nt + F), axis=1, keepdims=True) - n
def beneath(D, S, R_, g, h, p):
    """what a lining needs on top so that it stays behind its cloth where several shapes turn that together: one by one each keeps it behind, but turns do not add up like shifts"""
    rig = D["rig"]; s = D["sheets"][g]; ks = list(TRAIN) + WAY; M = [rig.place(rig.local(rig.world(k))) for k in ks]; w = np.array([[drive.weights_of(dict(shapes=R_), dict(zip(rig.N, q[0])))[r["name"]] for r in R_] for q in M]); d0 = np.array([h.moved(a, p["nt"], 0 * a)[0] for a in S[g]]); r = []; A = []
    for w_, q in zip(w, M):
        y = lbs(s.xT + np.einsum("j,jnc->nc", w_, S[g]), s.W, q); a, t = mats(p["W"], q); o = np.einsum("nij,nj->ni", a, h.p - h.q); o = np.einsum("nij,nj->ni", about(unit(np.einsum("nij,nj->ni", a, unit(h.at(h.n0)))), unit(h.at(kit.vertex_normals(y, s.t)))), o); A.append(a); r.append(h.at(y) + o - np.einsum("nij,nj->ni", a, h.p + np.einsum("j,jnc->nc", w_, d0)) - t)
    Z = zones(g, s, dict(zip(rig.N, rig.h)), R_, D.get("collar")); L_ = type("", (), dict(n=len(h.p))); m = np.array([h.at(Z[q["name"]][:, None])[:, 0] for q in R_]); c = [np.full(len(h.p), float(TRAIN.get(k, .3))) for k in ks]; return solve(L_, w, A, r, c, m, lam=.02)
def lay_down(G, D, S, R_, least=2e-4):
    """the shapes of the three sheets as sparse offsets on every part of the figure that goes with them"""
    import game
    P = G["parts"]; sh = D["sheets"]; tot = {}; PA, PT = pose(), game.t_pose()
    for g, s in sh.items(): q = [p for p in P if p["name"] == g]; d, i = cKDTree(np.concatenate([p["xt"] for p in q])).query(s.xT); s.nt = np.where((d < .002)[:, None], unit(np.concatenate([p["nt"] for p in q])[i].astype(float)), kit.vertex_normals(s.xT, s.t))          # the normals the mesh really has in the bind pose: turned back from the sculpt by the mixed bones, not those of the T-pose cloth. Where the cloth goes on under the jacket and the mesh does not there are none
    F = facing(D, S, R_)
    for i, p in enumerate(P):
        nm = p["name"].split(".")[0]; own = {"jacket": ["jacket"], "hoodie": ["hoodie"], "jeans": ["jeans"], "strings": ["hoodie"], "collar": ["jacket"], "buttons": ["jacket", "jeans"], "frays": ["jacket", "jeans", "hoodie"]}.get(nm)
        if not own: continue
        H = [Hold(sh[g], p["xt"]) for g in own]; near = np.argmin([h.d for h in H], 0)
        if nm in ("buttons", "frays"): isl = pieces(p); d_ = np.array([kit.BVH(sh[g].x, sh[g].t).closest(p["x"])[2] for g in own]); near = np.array([d_[:, isl == k].min(1).argmin() for k in range(isl.max() + 1)])[isl]          # a thread or a button is not shared out between two garments: it belongs to the one its root touches where he was sculpted, not to the one it hangs over
        p.pop("fit", None)
        if "." in p["name"] and nm != "collar" or nm in ("buttons", "frays"):          # linings, rims and what is sewn on turn with the very spot they lie on, else they come through the cloth
            W = game.limit(sum((near == k)[:, None] * np.einsum("nk,nkb->nb", h.b, sh[g].W[h.c]) for k, (g, h) in enumerate(zip(own, H)))); A, t = game.blend(W, PA, PT); Ai = np.linalg.inv(A); p["W"], p["M"] = W.astype(p["W"].dtype), A; p["xt"] = np.einsum("nij,nj->ni", Ai, p["x"] - t).astype(p["xt"].dtype); p["nt"] = unit(np.einsum("nij,nj->ni", Ai, p["n"])).astype(p["nt"].dtype); H = [Hold(sh[g], p["xt"]) for g in own]
        fit_ = {}; both = beneath(D, S, R_, own[0], H[0], p) if "." in p["name"] and nm != "collar" else 0
        for j, q in enumerate(R_):
            dx = np.zeros_like(p["xt"]); dn = np.zeros_like(p["nt"])
            for k, (g, h) in enumerate(zip(own, H)): m = near == k; a, b = h.moved(S[g][j], p["nt"], F[g][j]); dx[m] = a[m]; dn[m] = b[m]
            if "." in p["name"] and nm != "collar": dx += both[j]
            l = np.linalg.norm(dx, axis=1); u = np.nonzero((l > least) | (np.linalg.norm(dn, axis=1) > .01))[0]
            if len(u) and l.max() > 1e-3: fit_[q["name"]] = (u.astype(np.int32), dx[u].astype(np.float32), dn[u].astype(np.float32)); tot[q["name"]] = tot.get(q["name"], 0) + len(u)
        if fit_: p["fit"] = fit_
    G["drive"] = dict(shapes=[q for q in R_ if q["name"] in tot]); print("  points moved by each shape: " + "  ".join("%s %d" % (k[4:], v) for k, v in tot.items())); return G
def pieces(p):
    """which connected piece each point belongs to, points at the same place being one"""
    _, inv = np.unique(np.round(p["x"] / 1e-6).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel(); t = inv[p["t"]]; n = inv.max() + 1; return sp.csgraph.connected_components(sp.csr_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (n, n)), directed=False)[1][inv]
def apart(y, t, x, T, B):
    """how far each point of a lining x, T sticks out of its cloth y, t, its faces counted too"""
    f, b, d = B.closest(x); c = y[t[f]]; o = np.einsum("ni,ni->n", x - np.einsum("nk,nkc->nc", b, c), unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]))); e = np.where((o > 0) & (d < .025), o, 0); q = np.concatenate([y, y[t].mean(1)]); q = q[np.linalg.norm(q - np.clip(q, x.min(0) - .01, x.max(0) + .01), axis=1) == 0]
    if len(q): f, b, d = kit.BVH(x, T).closest(q); c = x[T[f]]; o = np.einsum("ni,ni->n", q - np.einsum("nk,nkc->nc", b, c), unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]))); k = (o > 0) & (d < .025) & (b.min(1) > 1e-6); np.maximum.at(e, T[f[k]].ravel(), np.repeat(o[k], 3))
    return e
def tucked(G, D, S, R_, rounds=3, clear=.0012):
    """how much deeper each point of a lining must lie so that it does not come through its cloth where that folds"""
    rig = D["rig"]; P = G["parts"]; sh = D["sheets"]; poses_ = [rig.place(rig.local(rig.world(k))) for k in list(TRAIN) + WAY]; w = [drive.weights_of(dict(shapes=R_), dict(zip(rig.N, m[0]))) for m in poses_]; deep = {i: np.zeros(len(p["xt"])) for i, p in enumerate(P) if p["name"] in ("jacket.in", "hoodie.in")}
    for i, D_ in deep.items():
        p = P[i]; g = sh[p["name"][:-3]]; T = p["t"]; n0 = unit(Hold(g, p["xt"]).at(kit.vertex_normals(g.xT, g.t))); mid = lambda x: np.concatenate([x, x[g.t].mean(1)])
        seen = []
        for M, w_ in zip(poses_, w):
            y = g.xT.copy()
            for j, q in enumerate(R_): y += w_[q["name"]] * S[p["name"][:-3]][j]
            y = lbs(y, g.W, M); x = p["xt"].astype(float).copy()
            for k, (u, dx, dn) in p.get("fit", {}).items(): x[u] += w_[k] * dx
            x = lbs(x, p["W"], M); B = kit.BVH(y, g.t)
            for r in range(rounds):
                n_ = np.einsum("nij,nj->ni", mats(p["W"], M)[0], n0); z = x - n_ * D_[:, None]; f, b, d = B.closest(z); c = np.einsum("nk,nkc->nc", b, y[g.t[f]]); fn = unit(np.cross(y[g.t[f, 1]] - y[g.t[f, 0]], y[g.t[f, 2]] - y[g.t[f, 0]])); out_ = ((z - c) * fn).sum(1); bad = (out_ > -clear) & (d < .012); np.maximum.at(D_, np.nonzero(bad)[0], (D_ + out_ + clear)[bad])
                z = x - n_ * D_[:, None]; q = mid(y); q = q[np.linalg.norm(q - np.clip(q, z.min(0) - .01, z.max(0) + .01), axis=1) == 0]
                if not len(q): break
                f, b, d = kit.BVH(z, T).closest(q); c = np.einsum("nk,nkc->nc", b, z[T[f]]); fn = unit(np.cross(z[T[f, 1]] - z[T[f, 0]], z[T[f, 2]] - z[T[f, 0]])); in_ = ((q - c) * fn).sum(1); bad = (in_ > -clear) & (d < .012) & (b.min(1) > 1e-6); add = np.zeros(len(z)); np.maximum.at(add, T[f[bad]].ravel(), np.repeat(in_[bad] + clear, 3)); D_ += add
                np.minimum(D_, .010, out=D_)
                if not bad.any(): break
            seen.append((x, n_, y, B))
        Ad, _ = adjacency(T, len(D_)); Ad = Ad + sp.eye(len(D_)); C_ = [np.minimum(D_, m) for m in (.010, .006, .003, .0015, 0, -.0012, -.0022)]          # deeper helps behind a bulge, but in a tight fold the lining then comes out on its other side: each spot gets the depth at which least of it shows
        with ThreadPoolExecutor(AT_ONCE) as ex: q = np.array([Ad @ sum(ex.map(lambda a: np.minimum(apart(a[2], g.t, a[0] - a[1] * c[:, None], T, a[3]), .004), seen)) for c in C_]); D_[:] = np.array(C_)[q.argmin(0), np.arange(len(D_))]
    return {i: D_[:, None] * unit(Hold(sh[P[i]["name"][:-3]], P[i]["xt"]).at(kit.vertex_normals(sh[P[i]["name"][:-3]].xT, sh[P[i]["name"][:-3]].t))) for i, D_ in deep.items() if D_.max() > 0}
def below(G, D, S, R_, most=.012, reach=.018, clear=.0015):
    """how much deeper the jeans must lie where the hoodie's band covers them, so that no fold of theirs comes through it in any moment"""
    rig = D["rig"]; P = G["parts"]; H_ = D["sheets"]["hoodie"]; o = {}
    for i, p in enumerate(P):
        if p["name"] != "jeans": continue
        x0 = p["xt"].astype(float); n0 = unit(p["nt"].astype(float)); j = np.nonzero(kit.BVH(H_.xT, H_.t).rays(x0 - .004 * n0, n0, 0, .035)[0] >= 0)[0]; D_ = np.zeros(len(x0))
        for k in list(TRAIN) + WAY:
            M = rig.place(rig.local(rig.world(k))); w = drive.weights_of(dict(shapes=R_), dict(zip(rig.N, M[0]))); y = H_.xT.copy(); x = x0.copy()
            for a, q in enumerate(R_): y += w[q["name"]] * S["hoodie"][a]
            for q, (u, dx, dn) in p.get("fit", {}).items(): x[u] += w[q] * dx
            y = lbs(y, H_.W, M); x = lbs(x, p["W"], M)[j]; n = unit(np.einsum("nij,nj->ni", mats(p["W"], M)[0], n0)[j]); f, b, l = kit.BVH(y, H_.t).rays(x - reach * n, n, 0, reach + clear); c = y[H_.t[np.maximum(f, 0)]]; ok = (f >= 0) & (np.einsum("ni,ni->n", unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])), n) > .2); D_[j[ok]] = np.maximum(D_[j[ok]], reach + clear - l[ok])
        D_ = np.minimum(D_, most); h = np.nonzero(D_ > 1e-4)[0]
        if len(h): d = np.linalg.norm(x0[:, None] - x0[h][None], axis=2); D_ = (D_[h][None] * np.clip(1.2 - d / .025, 0, 1)).max(1); o[i] = D_[:, None] * n0
    return o
def unseen(G):
    """leaves away what still shows through the layer above it where that folds or pulls tight (linings under the arms, the hoodie at the chest, the edge of the jeans under its band) and is hardly ever seen rightly"""
    P = G["parts"]; ids = [i for i, p in enumerate(P) if p["name"] != "frays"]; o = np.cumsum([0] + [len(P[i]["x"]) for i in ids]); T = np.concatenate([P[i]["t"] + a for i, a in zip(ids, o)]); st = np.cumsum([0] + [len(P[i]["t"]) for i in ids]); u, v = np.meshgrid(np.arange(-.45, .45, .0045), np.arange(.75, 1.62, .0045)); u, v = u.ravel(), v.ravel()
    C = np.concatenate([P[i]["xt"][P[i]["t"]].mean(1) for i in ids]); own = np.concatenate([np.full(len(P[i]["t"]), {"jacket": 1, "jacket.in": 1.5, "hoodie": 2, "hoodie.in": 2.5, "jeans": 3}.get(P[i]["name"], 0)) for i in ids])
    def look(k):
        q = poses.skin(G, k); X = np.concatenate([q[i][0] for i in ids]).astype(float); B = kit.BVH(X, T); fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); n = np.zeros((4, len(T)), int)
        for a in np.radians(np.arange(0, 360, 15)):
            for e in (.10, -.45):
                f = np.array([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)]); r = np.array([np.cos(a), np.sin(a), 0]); t = B.rays(u[:, None] * r + np.c_[0 * v, 0 * v, v] - 2.5 * f, np.repeat(f[None], len(u), 0)); t, w3 = t[0], t[1]; h = t >= 0; t, w3 = t[h], w3[h]; b = (fn[t] @ f) > 0; j = np.nonzero(~b & (own[t] > 1))[0]
                if len(j): q = np.einsum("nk,nkc->nc", w3[j], X[T[t[j]]]); g = B.rays(q + 4e-4 * f, np.repeat(f[None], len(j), 0), 0, .015)[0]; b[j] = (g >= 0) & (own[g] > 0) & (own[g] % 1 == 0) & (own[g] < own[t[j]]) & ((fn[g] @ f) < 0) & (np.linalg.norm(C[g] - C[t[j]], axis=1) < .09)          # the layer above, and the same piece of it (not the sleeve beside), lies right behind it: it came through
                i = 2 * (e < 0); n[i + 1] += np.bincount(t[b], minlength=len(T)); n[i] += np.bincount(t[~b], minlength=len(T))
        return n
    with ThreadPoolExecutor(AT_ONCE) as ex: n = sum(ex.map(look, TRAIN))
    gone = 0
    for j, i in enumerate(ids):
        p = P[i]
        if p["name"] not in ("jacket.in", "hoodie.in", "hoodie", "jeans"): continue
        f1, b1, f2, b2 = n[:, st[j]:st[j + 1]]; f, b = f1 + f2, b1 + b2; out_ = (b1 > 5) & (f1 < .5 * b1) & ((f < b) | (p["name"] == "hoodie")) & (p["name"] != "jeans") | (p["name"] == "jacket.in") & (b1 > 3) & (f1 < b1) | (b > 2) & (f < (.1 if p["name"] == "jeans" else .6) * b) | (b > 0) & (f == 0) & (p["name"] != "jeans"); c = p["xt"][p["t"]].mean(1); out_ |= (abs(c[:, 0]) > .165) & (c[:, 2] > 1.22) & (b > 0) & (f < 4 * b) & (p["name"] != "jeans"); gone += out_.sum()          # round the armholes nobody can look in under the cloth
        if out_.any():
            for q in ("t", "uv", "isl", "auv"): p[q] = p[q][~out_]
    return gone
def opened(D, S, R_, rounds=5, lim=.15):
    """the bones squeeze the denim at hip and seat to a third, and give_way pushes it in under band and hem last of all: single faces turn over there, black from outside. In such a moment the bent cloth itself is evened round them, and the shapes follow it"""
    rig, s = D["rig"], D["sheets"]["jeans"]; M = [rig.place(rig.local(rig.world(k))) for k in list(TRAIN) + WAY]; w = np.array([[drive.weights_of(dict(shapes=R_), dict(zip(rig.N, q[0])))[r["name"]] for r in R_] for q in M]); A = [mats(s.W, q)[0] for q in M]; y0 = [lbs(s.xT, s.W, q) for q in M]; Z = zones("jeans", s, dict(zip(rig.N, rig.h)), R_); m = np.array([Z[q["name"]] for q in R_]); Q = pairs(s.t); Q = Q[s.xT[s.t[Q].reshape(-1, 6)].mean(1)[:, 2] > .84]; Sj = S["jeans"]; n = []
    def ease_(k):
        y = y0[k] + np.einsum("nij,nj->ni", A[k], np.einsum("j,jnc->nc", w[k], Sj)); bad = sharp(y, s.t, Q) < lim; hot = np.zeros(s.n); hot[np.unique(s.t[Q[bad]])] = 1; hot = np.minimum(evened(s, hot[None, :, None].repeat(3, 2), 2)[0, :, 0] * 3, 1) if bad.any() else hot; return evened(s, y[None], 6 * hot)[0] - y if bad.any() else 0 * y, .12 + 20 * hot, bad.sum()
    for i in range(rounds + 1):
        with ThreadPoolExecutor(AT_ONCE) as ex: dr, dc, tot = zip(*ex.map(ease_, range(len(M))))
        n.append(sum(tot))
        if i < rounds and n[-1]: Sj = Sj + solve(s, w, A, dr, dc, m, lam=.03)
    print("  jeans   folded edges at the hip in all moments, round by round: %s" % " ".join(map(str, n))); return {**S, "jeans": Sj}
def main(a):
    G = pickle.load(open(FILE, "rb"))
    if "drive" in G: print("this mesh has its shapes already: game.py first"); return
    w = [q for q in a if q in TRAIN or q in poses.HAND]
    if "fit" in a: D = pickle.load(open(KEPT, "rb"))
    elif "lay" in a: D = pickle.load(open(KEPT, "rb"))
    else: D = drape_all(G, w or TRAIN)
    D["collar"] = np.concatenate([p["xt"] for p in G["parts"] if p["name"].split(".")[0] == "collar"]).astype(float); D["sheets"]["jacket"].hood = D["sheets"]["hoodie"].hood = np.concatenate([p["xt"] for p in G["parts"] if p["name"] == "hood"]).astype(float); t0 = time.time(); R_ = rules(); f = KEPT.replace("drape_moves", "drape_shapes")
    if "lay" in a: S = pickle.load(open(f, "rb"))
    else: S, w, al = fitted(D, R_); pickle.dump(S, open(f, "wb")); print("fitted in %.0fs" % (time.time() - t0))
    S = opened(D, S, R_)
    lay_down(G, D, S, R_); ease(G, D); t0 = time.time(); q = {**tucked(G, D, S, R_), **below(G, D, S, R_)}
    for i, d in q.items(): p = G["parts"][i]; p["xt"] = (p["xt"] - d).astype(p["xt"].dtype); p["x"] = (p["x"] - np.einsum("nij,nj->ni", p["M"], d)).astype(p["x"].dtype)
    gone = unseen(G)
    print("  linings, and the jeans under the band, laid deeper: %d points, at most %.1f mm ; %d triangles that show through the layer above and are never seen rightly left away (%.0fs)" % (sum((np.linalg.norm(d, axis=1) > 1e-4).sum() for d in q.values()), 1e3 * max([np.linalg.norm(d, axis=1).max() for d in q.values()] + [0]), gone, time.time() - t0)); f = FILE.replace("game.pkl", "game_fit.pkl") if "aside" in a else FILE; pickle.dump(G, open(f, "wb"))
    json.dump(dict(about=drive.SAYS, **G["drive"]), open(os.path.dirname(FILE) + "/drive.json", "w"), indent=1)
if __name__ == "__main__": import drape_fix; drape_fix.main(sys.argv[1:])          # as a module of its own, so what it saves can be read by others
