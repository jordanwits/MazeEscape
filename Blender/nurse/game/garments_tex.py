"""joins whatever maps the builders have so far, for looking only, into the scratch folder: python garments_tex.py -> <scratch>/gtex/Nurse_*"""
import cv2, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); D = HERE + "/../../textures/nurse/game/part/"; S = "C:/Users/jorda/AppData/Local/Temp/claude/s/595746591596/scratchpad/gtex/"; os.makedirs(S, exist_ok=True)
for a, who in dict(Skin=("head", "hands"), Cloth=("garments", "hard"), Hair=("hard", "head")).items():
    who = [w for w in who if os.path.exists(D + "%s_%s_mask.png" % (w, a))]
    if not who or (a != "Cloth" and os.path.exists(S + "Nurse_%s_Normal.png" % a)): continue
    for k in ("BaseColor", "Normal", "MetallicOcclusionSmoothness"):
        o = None
        for w in who: m = cv2.imread(D + "%s_%s_mask.png" % (w, a), 0) > 127; p = cv2.imread(D + "%s_%s_%s.png" % (w, a, k), -1); o = p.copy() if o is None else o; o[m] = p[m]
        cv2.imwrite(S + "Nurse_%s_%s.png" % (a, k), o, [cv2.IMWRITE_PNG_COMPRESSION, 1])
