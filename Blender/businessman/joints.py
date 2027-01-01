"""The businessman's joints on the unit-scale male base body (left side, metres): exactly the Drifter's, so clips, IK and item grips fit him as they are.
Bone names and hierarchy match the player rig."""
import numpy as np

SCALE = 1.086          # base body is 1.684 m; this puts the eyes at the game camera's 1.736 m with boots on
LIFT = 0.026           # sole under the foot
WIDE, HIPS = 0., 0.    # no wider than the Drifter
STRETCH = dict(LeftArm=1.035, RightArm=1.035, LeftForeArm=1.06, RightForeArm=1.06, LeftLeg=1.03, RightLeg=1.03)
SHOULDER, ARM = 2, 12  # degrees the arms are lifted from the base body's pose for draping
EYE = (.0326, -.1218, 1.5737)

def _mcp(web, pip, k=0.62):
    web, pip = np.array(web), np.array(pip); return tuple(web + (web - pip) * k)

L = dict(
    Shoulder=((0.022, -0.012, 1.372), (0.172, 0.012, 1.333)),
    Arm=(0.178, 0.012, 1.328), ForeArm=(0.2941, 0.002, 1.0905), Hand=(0.3758, -0.0635, 0.8816), HandEnd=(0.4128, -0.1026, 0.8122),
    Index=[_mcp((.4104, -.1300, .8050), (.4194, -.1476, .7833)), (.4194, -.1476, .7833), (.4200, -.1605, .7598), (.4190, -.1690, .7400)],
    Middle=[_mcp((.4192, -.1106, .7956), (.4296, -.1235, .7688)), (.4296, -.1235, .7688), (.4322, -.1362, .7394), (.4300, -.1455, .7170)],
    Ring=[_mcp((.4188, -.0884, .7885), (.4302, -.0983, .7593)), (.4302, -.0983, .7593), (.4279, -.1063, .7332), (.4240, -.1120, .7125)],
    Pinky=[_mcp((.4107, -.0661, .7858), (.4213, -.0631, .7579)), (.4213, -.0631, .7579), (.4236, -.0626, .7395), (.4225, -.0625, .7210)],
    Thumb=[(.3770, -.0880, .8610), (.3675, -.1320, .8425), (.3697, -.1581, .8175), (.3690, -.1770, .8060)],
    UpLeg=(0.090, -0.012, 0.866), Leg=(0.1370, 0.0120, 0.4560), Foot=(0.1715, 0.0560, 0.0860), ToeBase=(0.2230, -0.0560, 0.0180), ToeEnd=(0.2480, -0.1250, 0.0140))
C = dict(Hips=(0, -0.015, 0.890), Spine=(0, -0.008, 0.965), Spine1=(0, 0.004, 1.075), Spine2=(0, 0.014, 1.200), Neck=(0, 0.004, 1.395), Head=(0, -0.020, 1.490), HeadEnd=(0, -0.040, 1.690))

def bones():
    """[(name, parent, head, tail)] at unit scale"""
    P = "mixamorig:"; out = []
    def add(n, p, h, t): out.append((P + n, P + p if p else None, tuple(h), tuple(t)))
    add("Hips", None, C["Hips"], C["Spine"]); add("Spine", "Hips", C["Spine"], C["Spine1"]); add("Spine1", "Spine", C["Spine1"], C["Spine2"])
    add("Spine2", "Spine1", C["Spine2"], C["Neck"]); add("Neck", "Spine2", C["Neck"], C["Head"]); add("Head", "Neck", C["Head"], C["HeadEnd"])
    for side, s in (("Left", 1), ("Right", -1)):
        m = lambda p: (p[0] * s, p[1], p[2])
        add(side + "Shoulder", "Spine2", m(L["Shoulder"][0]), m(L["Arm"]))
        add(side + "Arm", side + "Shoulder", m(L["Arm"]), m(L["ForeArm"])); add(side + "ForeArm", side + "Arm", m(L["ForeArm"]), m(L["Hand"]))
        add(side + "Hand", side + "ForeArm", m(L["Hand"]), m(L["HandEnd"]))
        for f in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
            q = L[f]
            for k in range(3): add("%sHand%s%d" % (side, f, k + 1), side + "Hand" if k == 0 else "%sHand%s%d" % (side, f, k), m(q[k]), m(q[k + 1]))
        add(side + "UpLeg", "Hips", m(L["UpLeg"]), m(L["Leg"])); add(side + "Leg", side + "UpLeg", m(L["Leg"]), m(L["Foot"]))
        add(side + "Foot", side + "Leg", m(L["Foot"]), m(L["ToeBase"])); add(side + "ToeBase", side + "Foot", m(L["ToeBase"]), m(L["ToeEnd"]))
    return out
