"""Sculpted head, hands and eyes carried from the unit-scale rest pose into the relaxed A-pose the clothes were draped in."""
from tailor import *
from hands import own_palm
def head(P=None):
    P = P or pose(); d = np.load(HERE + "/cache/head_hi.npz"); W = weights_for(d["co"]); return P.skin(d["co"], W), d["tris"], W, d["idx"]
def hand(side=1, P=None):
    P = P or pose(); d = np.load(HERE + "/cache/hand_hi.npz"); co = d["co"] * (side, 1, 1); W = own_palm(weights_for(co), d["co"] * joints.SCALE, [np.array(q) * joints.SCALE for q in (joints.L["Hand"], *joints.L["Pinky"][:2])], "Left" if side > 0 else "Right"); t = d["tris"] if side > 0 else d["tris"][:, [0, 2, 1]]; return P.skin(co, W), t, W, d["idx"]
def eye(P=None):
    P = P or pose(); d = np.load(HERE + "/cache/eyes_tmp.npz"); W = np.zeros((len(d["co"]), len(NAMES))); W[:, IX["Head"]] = 1; return P.skin(d["co"], W), d["tris"], d["col"]
if __name__ == "__main__":
    c, t, W, _ = head(); np.savez(HERE + "/cache/p_head.npz", co=c.astype(np.float32), tris=t); a = [hand(s) for s in (1, -1)]; np.savez(HERE + "/cache/p_hands.npz", co=np.concatenate([q[0] for q in a]).astype(np.float32), tris=np.concatenate([a[0][1], a[1][1] + len(a[0][0])])); c, t, col = eye(); np.savez(HERE + "/cache/p_eyes.npz", co=c, tris=t, col=col)
