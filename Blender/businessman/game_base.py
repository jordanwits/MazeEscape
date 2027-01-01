"""What every part of the businessman's game mesh shares: the T-pose, bone weights and the way from one pose to the other. Taken over from ../nurse/game_base.py, so all realistic characters are bound alike.
"""
from tailor import *
import scipy.sparse as sp
from scipy.spatial import cKDTree


unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
STRETCH = joints.STRETCH          # the same limbs as in the pose the clothes were draped in
def a_pose():
    """tailor.pose(), the pose all finished parts have in "co", for that skeleton"""
    return Pose(BONES, turns=dict(BASE), stretch=STRETCH, scale=joints.SCALE, lift=joints.LIFT)
def adjacency(t, n):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); return ((A + A.T) > 0).astype(float).tocsr()
def palm_frame():
    """the direction the back of her left hand looks, rest pose (up or down is sorted out by the caller)"""
    k = joints.L; a, b, c = np.array(k["Hand"]), np.array(k["Index"][0]), np.array(k["Pinky"][0]); return unit(np.cross(b - a, c - a))
def rmin(a, b):
    """smallest rotation taking direction a to b"""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float)); v = np.cross(a, b); s = np.linalg.norm(v); return np.eye(3) if s < 1e-9 else rot(v / s, np.degrees(np.arctan2(s, a @ b)))
def t_pose():
    """arms straight out, palms down, legs straight down, feet forward: what the Humanoid importer expects"""
    R = {n.replace("mixamorig:", ""): (np.array(h), np.array(t)) for n, p, h, t in BONES}; par = {n.replace("mixamorig:", ""): (p or "").replace("mixamorig:", "") for n, p, h, t in BONES}; G = {}; d = lambda n: unit(R[n][1] - R[n][0])
    for s, k in (("Left", 1), ("Right", -1)):
        x = np.array([k, 0, 0.]); a = d(s + "Arm"); G[s + "Shoulder"] = rot((0, 1, 0), -2 * k); th = np.degrees(np.arctan2(-a[2], a[0] * k)); g = rot((0, 1, 0), -th * k); G[s + "Arm"] = rmin(g @ a, x) @ g; f = d(s + "ForeArm"); g = rmin(G[s + "Arm"] @ f, x) @ G[s + "Arm"]
        h = d(s + "Hand"); q = rmin(g @ h, x) @ g; b = palm_frame() * (k, 1, 1); b = b if (q @ b)[2] > 0 else -b; b = q @ b; tw = np.degrees(np.arctan2(b[1], b[2])) * k; G[s + "ForeArm"] = rot(x, .6 * tw) @ g; G[s + "Hand"] = rot(x, tw) @ q
        for i, fn in enumerate(("Index", "Middle", "Ring", "Pinky")):
            for j in (1, 2, 3):
                n = "%sHand%s%d" % (s, fn, j); p = G[par[n]]; v = p @ d(n) if j > 1 else G[s + "Hand"] @ d(n); sp_ = np.clip(np.degrees(np.arctan2(v[1], v[0] * k)), -14, 14) * .55 if j == 1 else np.degrees(np.arctan2(last[1], last[0] * k)); c = (5, 12, 20)[j - 1]; last = np.array([k * np.cos(np.radians(sp_)) * np.cos(np.radians(c)), np.sin(np.radians(sp_)) * np.cos(np.radians(c)), -np.sin(np.radians(c))]); G[n] = rmin(v, last) @ p
        u = d(s + "UpLeg"); z = lambda a: rot((0, 0, 1), -a * k); G[s + "UpLeg"] = z(11) @ rmin(u, (0, -.030, -1)); l = d(s + "Leg"); G[s + "Leg"] = rmin(z(17) @ l, (0, .060, -1)) @ z(17); f = d(s + "Foot"); g = z(np.degrees(np.arctan2(f[0] * k, -f[1]))); G[s + "Foot"] = g; G[s + "ToeBase"] = g
    turns = {n: G.get(par[n], np.eye(3)).T @ g for n, g in G.items()}; return Pose(BONES, turns=turns, stretch=STRETCH, scale=joints.SCALE, lift=joints.LIFT)

def limit(W, n=4, least=.008):
    """at most four bones a point, without a jump: the fifth strongest weight is taken off all of them, so a bone has faded to nothing where it drops out"""
    f = np.maximum(-np.partition(-W, n, axis=1)[:, n:n + 1], np.minimum(least, .2 * W.max(1, keepdims=True))); W = np.maximum(W - f, 0); return W / W.sum(1, keepdims=True)

def blend(W, PA, PT_):
    """per-vertex matrices taking the T-pose to the A-pose"""
    M = np.stack([PA.A[b] @ np.linalg.inv(PT_.A[b]) for b in range(len(NAMES))]); t = np.stack([PA.t[b] - M[b] @ PT_.t[b] for b in range(len(NAMES))]); return np.einsum("vb,bij->vij", W, M), W @ t

class BodyWeights:
    """weights copied from the nearest bare skin, but only from the limbs a piece of clothing may follow"""
    def __init__(self, man, P): self.x = man.at(P); self.t, self.W = man.t, man.W; self.dom = np.argmax(self.W[self.t].sum(1), 1); self.c = {}
    def __call__(self, x, bones):
        k = tuple(sorted(bones))
        if k not in self.c: m = np.isin(self.dom, [IX[b] for b in k]); self.c[k] = (self.t[m], kit.BVH(self.x, self.t[m]))
        t, B = self.c[k]; i, b, _ = B.closest(x); w = np.einsum("nk,nkb->nb", b, self.W[t[i]]); keep = np.zeros(len(NAMES)); keep[[IX[b] for b in k]] = 1; w = w * keep; return w / np.maximum(w.sum(1, keepdims=True), 1e-9)
TORSO = ["Hips", "Spine", "Spine1", "Spine2", "LeftShoulder", "RightShoulder", "Neck", "LeftUpLeg", "RightUpLeg"]
SLEEVE = lambda s: [s + "Shoulder", s + "Arm", s + "ForeArm", s + "Hand"]
def smooth_w(W, t, n, it):
    A = adjacency(t, n); L = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(it): W = .5 * W + .5 * (L @ W)
    return W


def to_t(x, n, W, PA=None, PT=None):
    """A-pose points and normals to the T-pose with these weights: (xt, nt). The skin of the game turns them back exactly"""
    PA, PT = PA or a_pose(), PT or t_pose(); M, t = blend(W, PA, PT); return np.linalg.solve(M, (x - t)[..., None])[..., 0], unit(np.einsum("vji,vj->vi", M, n))
def skeleton(PT=None):
    """names, parents, heads, tails as rig.py wants them"""
    PT = PT or t_pose(); return dict(names=[b[0] for b in BONES], parents=[b[1] for b in BONES], heads={k: np.array(v) for k, v in PT.heads.items()}, tails={k: np.array(v) for k, v in PT.tails.items()})

