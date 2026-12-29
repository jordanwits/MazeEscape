"""Forward kinematics + linear blend skinning in numpy, in rest-pose world axes (no per-bone local axes to guess)."""
import numpy as np

def rot(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K

class Pose:
    """turns: {bone: 3x3 rotation in rest world axes}, stretch: {bone: length factor}"""
    def __init__(self, bones, turns=None, stretch=None, scale=1.0, lift=0.0):
        turns = turns or {}; stretch = stretch or {}; self.names = [b[0] for b in bones]; self.A = np.zeros((len(bones), 3, 3)); self.t = np.zeros((len(bones), 3)); Q = {}; self.heads = {}; self.tails = {}
        for i, (n, p, h, tl) in enumerate(bones):
            h = np.array(h, float); tl = np.array(tl, float); s = n.replace("mixamorig:", "")
            Q[n] = (Q[p] if p else np.eye(3)) @ turns.get(s, np.eye(3))
            head = self.apply1(self.names.index(p), h) if p else h
            a = tl - h; a /= np.linalg.norm(a); S = np.eye(3) + (stretch.get(s, 1.0) - 1) * np.outer(a, a)
            self.A[i] = Q[n] @ S; self.t[i] = head - self.A[i] @ h
        self.A *= scale; self.t = self.t * scale + np.array([0, 0, lift])
        for i, (n, p, h, tl) in enumerate(bones): self.heads[n] = self.apply1(i, np.array(h, float)); self.tails[n] = self.apply1(i, np.array(tl, float))
    def apply1(self, i, x): return self.A[i] @ x + self.t[i]
    def skin(self, co, W):
        A = np.einsum("vb,bij->vij", W, self.A); return np.einsum("vij,vj->vi", A, co) + W @ self.t
    def skin_vec(self, n, W):
        A = np.einsum("vb,bij->vij", W, self.A); r = np.einsum("vij,vj->vi", A, n); return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
