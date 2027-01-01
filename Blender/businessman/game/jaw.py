"""Where the lower jaw goes when he speaks, for head_mouth.py and whatever else should move with it. The jaw joint and the angles are the Drifter's (../drifter/mouth.py): face.shape() and face.longer() leave the place of the joint, in front of the ear, where it was.
A part that is to move with the chin needs the share of the jaw's turn per point (`v_jaw` on the part 'head': 0 above the mouth, 1 at the chin)."""
import numpy as np
HINGE = np.array([0, -.0557, 1.7095]); TURN = dict(Mouth_Open=14.0, Mouth_Wide=1.2, Mouth_Round=6.5, Mouth_Press=0., Mouth_Teeth=.5)          # degrees the jaw drops in each; head_mouth.py uses .6 of Mouth_Round
def jaw(x, a, slide=.00040):
    """points x (A-pose, metres) after the lower jaw has opened by a degrees (one number, or one per point): it turns about its joint, which slides forward a little"""
    a = np.broadcast_to(np.asarray(a, float), x.shape[:-1]); c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); q = x - HINGE
    return np.stack([q[..., 0], c * q[..., 1] - s * q[..., 2] - slide * a, s * q[..., 1] + c * q[..., 2] - .35 * slide * a], -1) + HINGE
