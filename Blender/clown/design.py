"""Shapes and places that several parts have to agree on. All in BIND world space (metres, he faces -y, his left +x) unless a name says HEAD SPACE
(= unit-scale rest space of the base body; everything there is rigid on the Head bone and HEAD_K times larger in the world)."""
import numpy as np
import body

P = body.bind(); J = {k.replace("mixamorig:", ""): v for k, v in P.heads.items()}; TOE_END = P.tails["mixamorig:LeftToeBase"]
HEAD_K = float(body.JPose({}).A[body.IX["Head"]][0, 0])          # 1.404
EYE = np.array([0.0326, -0.1218, 1.5737])                         # his left eye centre, head space
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)

def head_to(Q, x):
    """head space -> world space of a pose"""
    i = body.IX["Head"]; return np.asarray(x) @ Q.A[i].T + Q.t[i]
def head_from(Q, x):
    i = body.IX["Head"]; return (np.asarray(x) - Q.t[i]) @ np.linalg.inv(Q.A[i]).T

# boots: axes of his left one (the right one mirrors x). FW points from heel to toe, RT outwards; origin = the ankle joint dropped to the floor
BOOT_O = np.array([J["LeftFoot"][0], J["LeftFoot"][1], 0.]); BOOT_FW = unit((J["LeftToeBase"] - J["LeftFoot"]) * (1, 1, 0)); BOOT_RT = np.array([-BOOT_FW[1], BOOT_FW[0], 0.])
BOOT = dict(back=-.105, front=.415, ball=float((J["LeftToeBase"] - J["LeftFoot"]) @ BOOT_FW), sole=.045, shaft_top=.345, toe_height=.205, toe_width=.205, waist_width=.120, shaft_radius=.078)

WRIST = .84                               # the sleeve is gathered at this share of the forearm; below it the wrist ruffle
SHIN_GATHER_Z = .435                      # elastic of the trouser legs; the ragged frill hangs from here to about z = .34, a little sock shows above the boot
RUFFLE = dict(r_in=.092, width=(.245, .228, .205), pleats=(38, 34, 30), layers=3)          # bottom, middle, top layer. It hangs on the suit's real neck edge (oval, tipped about 36 degrees forward, centre near (0, -.104, 1.857)), not on a level ring
POMS = ((1.545, .050), (1.405, .050), (1.265, .050))          # height, radius; centre of each sits on the suit's front seam
MALLET = dict(length=1.165, head_len=.62, head_r=.165, handle_r=.021)          # the old mallet's size
