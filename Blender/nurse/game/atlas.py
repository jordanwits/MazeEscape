"""Joins the builders' pieces (../../textures/nurse/game/part/<who>_<atlas>_*.png) to the finished maps Nurse_<atlas>_*.png. Empty texels take the colour of the nearest painted one, so
smaller copies of the map (mipmaps) do not get dark rims; under the hair's cut-out the alpha stays 0 there.   python atlas.py [Skin Cloth Hair] [--res=4096]"""
import os, sys, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
D = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/../../textures/nurse/game/"; WHO = dict(Skin=("head", "hands"), Cloth=("garments", "hard"), Hair=("hard", "head"))
def forehead():
    """1 on her forehead between brows and hair, 0 elsewhere, over the Skin atlas"""
    import pickle
    p = next(p for p in pickle.load(open(os.path.dirname(os.path.abspath(__file__)) + "/cache/head.pkl", "rb")) if p["name"] == "head"); s = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1)); x = p["xt"]
    v = s((x[:, 2] - 1.752) / .014) * s((-.055 - x[:, 1]) / .035); m = np.zeros((4096, 4096), np.float32); T = p["t"]; use = v[T].max(1) > 0; uv = p["auv"][use] * [4096, -4096] + [0, 4096]
    for q, k in zip(uv, v[T[use]]): cv2.fillConvexPoly(m, np.round(q).astype(np.int32), float(k.mean()), lineType=cv2.LINE_8)
    return cv2.GaussianBlur(m, (0, 0), 14)
def join(a):
    own = None; out = {}
    for w in WHO[a]:
        f = D + "part/%s_%s_" % (w, a)
        if not os.path.exists(f + "mask.png"): print("  missing: %s for %s" % (w, a)); continue
        m = cv2.imread(f + "mask.png", 0) > 127; both = 0 if own is None else (own & m).sum(); own = m if own is None else own | m
        if both: print("  WRONG: %d texels of %s painted twice" % (both, a))
        for k in ("BaseColor", "Normal", "MetallicOcclusionSmoothness"):
            p = cv2.imread(f + k + ".png", cv2.IMREAD_UNCHANGED); n = 3 if k == "Normal" else 4; assert p.shape == (4096, 4096, n), (f + k, p.shape)
            if k in out: out[k][m] = p[m]
            else: out[k] = p
    if a == "Skin":          # Unity's light shows more shine on skin than the pictures she was approved on: skin as dull as the Drifter's, wet eyes and mouth stay
        q = out["MetallicOcclusionSmoothness"]; v = q[..., 3].astype(np.float32) / 255; k = np.clip((v - .50) / .15, 0, 1); k = k * k * (3 - 2 * k); q[..., 3] = np.clip((v - .15 * (1 - k)) * 255, 0, 255).astype(np.uint8)
        q = out["Normal"].astype(np.float32); w = forehead()[..., None] * .7; q = q * (1 - w) + np.float32([255, 127.5, 127.5]) * w; out["Normal"] = np.clip(q + .5, 0, 255).astype(np.uint8)          # hard ceiling lamps in the game make her forehead lines twice as deep as in the approved picture (BGR: flat is 255, 127, 127)
    _, l = cv2.distanceTransformWithLabels((~own).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(own); j = np.zeros(l.max() + 1, np.int64); j[l[y, x]] = np.arange(len(y)); y, x = y[j[l]], x[j[l]]
    for k, p in out.items():
        q = p[y, x]
        if a == "Hair" and k == "BaseColor": q[..., 3][~own] = 0
        if a != "Hair" and k == "BaseColor": q[..., 3] = 255
        cv2.imwrite(D + "Nurse_%s_%s.png" % (a, k), q, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    print("%s: %.0f %% used" % (a, 100 * own.mean()))
if __name__ == "__main__":
    with ThreadPoolExecutor(2) as e: list(e.map(join, [q for q in sys.argv[1:] if q in WHO] or list(WHO)))
