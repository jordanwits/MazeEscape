"""The maps for view.py while others are still painting theirs: whatever lies in part/ already, plain cloth and skin colour elsewhere.   python hard_viewtex.py [size]"""
import os, sys, cv2, numpy as np
T = "H:/Unity/Maze Escape/Blender/textures/businessman/game/part/"; V = "C:/Users/jorda/AppData/Local/Temp/claude/s/251726149177/scratchpad/hard/tex/"; os.makedirs(V, exist_ok=True); R = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
for a, who, col in (("Cloth", ("garments", "hard"), (70, 90, 80, 255)), ("Skin", ("head", "hands"), (120, 150, 195, 255)), ("Hair", ("hair",), (60, 80, 100, 0))):
    for k, v in dict(BaseColor=col, Normal=(255, 128, 128), MetallicOcclusionSmoothness=(0, 255, 0, 70)).items():
        o = np.zeros((4096, 4096, len(v)), np.uint8); o[:] = v
        for w in who:
            try: g = lambda e, f: cv2.resize(cv2.imread(T + "%s_%s_%s.png" % (w, a, e), f), (4096, 4096), interpolation=cv2.INTER_NEAREST); m = g("mask", 0) > 127; o[m] = g(k, -1)[m]          # trial maps of others may be smaller
            except (TypeError, cv2.error): pass          # not painted yet
        cv2.imwrite(V + "Businessman_%s_%s.png" % (a, k), cv2.resize(o, (R, R), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_PNG_COMPRESSION, 1])
