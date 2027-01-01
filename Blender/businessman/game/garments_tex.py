"""joins whatever maps the builders have so far, for looking only, into a folder: python garments_tex.py <folder> -> Businessman_*.png, as view.py --tex= wants them"""
import cv2, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); D = HERE + "/../../textures/businessman/game/part/"; S = sys.argv[1].rstrip("/") + "/"; os.makedirs(S, exist_ok=True)
for a, who in dict(Skin=("head", "hands"), Cloth=("garments", "hard"), Hair=("hair", "head")).items():
    who = [w for w in who if os.path.exists(D + "%s_%s_mask.png" % (w, a))]
    for k in ("BaseColor", "Normal", "MetallicOcclusionSmoothness"):
        o = None; R = max([cv2.imread(D + "%s_%s_mask.png" % (w, a), 0).shape[0] for w in who] or [0])
        for w in who: f = lambda q, i=cv2.INTER_NEAREST: q if q.shape[0] == R else cv2.resize(q, (R, R), interpolation=i); m = f(cv2.imread(D + "%s_%s_mask.png" % (w, a), 0)) > 127; p = f(cv2.imread(D + "%s_%s_%s.png" % (w, a, k), -1), cv2.INTER_LINEAR); o = p.copy() if o is None else o; o[m] = p[m]
        if o is not None: cv2.imwrite(S + "Businessman_%s_%s.png" % (a, k), o, [cv2.IMWRITE_PNG_COMPRESSION, 1])
