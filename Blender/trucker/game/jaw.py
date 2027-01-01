"""Where the lower jaw goes when he speaks, shared by head and beard so that they move as one.   python jaw.py   adds the five mouth shapes to cache/hair.pkl (run after head.py and hair_game.py)
The jaw joint and the angles are the Drifter's (../drifter/mouth.py): both heads come from the same base, and his lips meet at z 1.6545, within 2 mm of the Drifter's.
What a part needs: `v_jaw` (n,) share of the jaw's turn per point, 0 above the mouth, 1 at the chin. The head's own lip movements are in its `sh` already."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/.."]
import numpy as np
from game_base import *
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
HINGE = np.array([0, -.0557, 1.7095]); TURN = dict(Mouth_Open=14.0, Mouth_Wide=1.2, Mouth_Round=6.5, Mouth_Press=0., Mouth_Teeth=.5)          # degrees the jaw drops in each
def jaw(x, a, slide=.00040):
    """points x after the lower jaw has opened by a degrees (one number, or one per point): it turns about its joint, which slides forward a little"""
    a = np.broadcast_to(np.asarray(a, float), x.shape[:-1]); c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); q = x - HINGE
    return np.stack([q[..., 0], c * q[..., 1] - s * q[..., 2] - slide * a, s * q[..., 1] + c * q[..., 2] - .35 * slide * a], -1) + HINGE
PART = dict(Mouth_Round=.60)          # head_mouth.py uses this much of the "oo" (ROUND_ there)
def drop(shape, x, share): return PART.get(shape, 1.) * (jaw(x, TURN[shape] * np.asarray(share, float)) - x)
TIPS = .45          # so much of the jaw's turn is left at the beard's tips: the whole of it would push them into his chest
def follow(p, head):
    """the shapes of a hair part: the jaw's turn by its own share, and close to the skin the lips' own movement on top"""
    from scipy.spatial import cKDTree
    x = p["x"]; h = head["x"]; out = (head["n"][:, 1] < .35) & (h[:, 2] > 1.58) & (h[:, 2] < 1.72); I = np.nonzero(out)[0]; d, k = cKDTree(h[I]).query(x, 12); w = np.exp(-(d / .006) ** 2 + (d[:, :1] / .006) ** 2); w /= w.sum(1, keepdims=True)
    near = 1 - ss((d[:, 0] - .004) / .016); share = p["v_jaw"] * (1 - (1 - TIPS) * ss((1.615 - x[:, 2]) / .085)); o = {}
    for s in TURN: own = head["sh"][s] - drop(s, h, head["v_jaw"]); o[s] = drop(s, x, share) + near[:, None] * np.einsum("nk,nkj->nj", w, own[I][k])
    return o
if __name__ == "__main__":
    f = HERE + "/cache/hair.pkl"; P = pickle.load(open(f, "rb")); head = next(p for p in pickle.load(open(HERE + "/cache/head.pkl", "rb")) if p["name"] == "head"); PA, PT = a_pose(), t_pose()
    for p in P: M = blend(p["W"], PA, PT)[0]; p["sh"] = follow(p, head); p["sht"] = {k: np.linalg.solve(M, v[..., None])[..., 0] for k, v in p["sh"].items()}; print("%-11s %s" % (p["name"], "  ".join("%s up to %.1f mm" % (k[6:], 1e3 * np.linalg.norm(v, axis=1).max()) for k, v in p["sh"].items())))
    pickle.dump(P, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
