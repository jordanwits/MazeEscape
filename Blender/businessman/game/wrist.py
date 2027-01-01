"""How skin and cardigan cuff move together at the wrist: the same share of forearm and hand for both, so neither comes through the other (after ../drifter/game.py wrist_share and banded()).
Her cuff reaches 23 to 35 mm past the wrist joint, his ended at 9, so the function runs on to the full hand there and cloth and skin use all of it. Used by hands_game.py and by whoever weights the cuff.
Points are those of the A-pose, metres; side "Left" or "Right"."""
import numpy as np
from game_base import a_pose, unit, ss, IX, NAMES
BAND = .34                      # share of the hand's movement 9 mm past the joint
THUMB = .016                    # metres past the wrist joint up to which skin has no pull from thumb or fingers at all (it dies away between here and the ball of the thumb, .054)
_P = []
def along(x, side):
    """metres past the wrist joint, towards the fingers +"""
    if not _P: _P.append(a_pose())
    H = _P[0].heads; a, b = H["mixamorig:" + side + "ForeArm"], H["mixamorig:" + side + "Hand"]; return (np.asarray(x, float) - b) @ unit(b - a)
def wrist_share(x, side):
    """(share of the Hand bone, metres past the wrist joint); the ForeArm bone gets 1 - share. Grows with the distance along the wrist alone and is the same all the way round, so a band round the wrist stays a round band.
    0 from 36 mm before the joint upwards, .34 at 9 mm past it, .79 at the cuff's edge (35 mm), 1 from 51 mm on"""
    s = along(x, side); h = BAND * ss((s + .036) / .046); return 1 - (1 - h) * (1 - ss((s - .009) / .042)), s
def cuff_weights(x, side):
    """(n, 52) weights of cloth that lies on the wrist"""
    h, _ = wrist_share(x, side); W = np.zeros((len(h), len(NAMES))); W[:, IX[side + "ForeArm"]] = 1 - h; W[:, IX[side + "Hand"]] = h; return W
