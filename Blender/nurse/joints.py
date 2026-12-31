"""The nurse's joints on the unit-scale base body (left side, metres), carried over from the Drifter's by make_joints.py.
Bone names and hierarchy match the player rig exactly, so prefabs, IK and item grips keep working."""
import numpy as np
SCALE = 1.0950         # with LIFT this puts her eyes where the Drifter's are (1.735 m), so all players see the maze from one height
LIFT = 0.055           # trainer sole (26 mm) plus what the longer legs add below the hips
# limb lengths of the game rig: upper arm .289, forearm .268, thigh .462, shin .428
STRETCH = dict(LeftArm=1.045, RightArm=1.045, LeftForeArm=1.040, RightForeArm=1.040, LeftUpLeg=1.025, RightUpLeg=1.025, LeftLeg=1.045, RightLeg=1.045)
SHOULDER, ARM = 2, 17  # degrees the arms are lifted from the base body's pose for draping: 37 from the vertical, as on the Drifter
EYE = (.0329, -.1216, 1.5344)
L = dict(Shoulder=[(0.0198, -0.0146, 1.3388), (0.149, 0.0169, 1.3059)], Arm=(0.1539, 0.0174, 1.3016), ForeArm=(0.2399, 0.0303, 1.0667), Hand=(0.3434, -0.0251, 0.865), HandEnd=(0.3884, -0.0633, 0.7935),
    Index=[(0.3819, -0.0805, 0.7997), (0.4002, -0.1093, 0.7637), (0.4046, -0.1238, 0.741), (0.4072, -0.1339, 0.7212)],
    Middle=[(0.3884, -0.0633, 0.7935), (0.4085, -0.0835, 0.7499), (0.4146, -0.0963, 0.7208), (0.4149, -0.1052, 0.6978)],
    Ring=[(0.3859, -0.0426, 0.7889), (0.4075, -0.0573, 0.7424), (0.4092, -0.0657, 0.7172), (0.408, -0.0712, 0.6964)],
    Pinky=[(0.3777, -0.0286, 0.786), (0.3967, -0.024, 0.7429), (0.4006, -0.0253, 0.7256), (0.4008, -0.0264, 0.7074)],
    Thumb=[(0.3499, -0.0504, 0.8443), (0.3455, -0.0959, 0.8259), (0.3513, -0.1228, 0.8028), (0.3547, -0.1411, 0.7902)],
    UpLeg=(0.0868, -0.0088, 0.8631), Leg=(0.1081, 0.0025, 0.4607), Foot=(0.1205, 0.0396, 0.0973), ToeBase=(0.1488, -0.0729, 0.0222), ToeEnd=(0.1678, -0.1405, 0.0148))
C = dict(Hips=(0.0, -0.0131, 0.8849), Spine=(-0.0, -0.0169, 0.9577), Spine1=(-0.0, -0.0159, 1.0637), Spine2=(-0.0, 0.0037, 1.1798), Neck=(-0.0, 0.0001, 1.361), Head=(-0.0, -0.0246, 1.4525), HeadEnd=(0.0, -0.0421, 1.6468))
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
