"""The maps for view.py while others are still painting theirs: mine, and plain cloth colour where the garments will be"""
import os, cv2, numpy as np
T = "H:/Unity/Maze Escape/Blender/textures/nurse/game/part/hard_"; V = "C:/Users/jorda/AppData/Local/Temp/claude/s/595746591596/scratchpad/hardtex/"; os.makedirs(V, exist_ok=True)
for m, fill in (("Cloth", dict(BaseColor=(110, 115, 85, 255), Normal=(255, 128, 128), MetallicOcclusionSmoothness=(0, 255, 0, 25))), ("Hair", {})):
    k0 = cv2.imread(T + m + "_mask.png", 0) == 0
    for k in ("BaseColor", "Normal", "MetallicOcclusionSmoothness"):
        a = cv2.imread(T + m + "_%s.png" % k, -1)
        if k in fill: a[k0] = fill[k]
        cv2.imwrite(V + "Nurse_%s_%s.png" % (m, k), a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
