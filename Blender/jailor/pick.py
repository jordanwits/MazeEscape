"""Turn a pixel in one of the preview renders back into the point on the mesh it shows."""
import json
import numpy as np
import kit

def picker(job, cam, co, tris):
    c = next(k for k in json.load(open(job))["cams"] if k["name"] == cam); W, H = c["res"]; loc = np.array(c["loc"], float); f = np.array(c["at"], float) - loc; f /= np.linalg.norm(f)
    r = np.cross(f, (0, 0, 1)); r /= np.linalg.norm(r); u = np.cross(r, f); B = kit.BVH(co, tris); k = 36.0 / c.get("lens", 80) / max(W, H)
    def go(px):
        p = np.asarray(px, float); d = f + ((p[:, 0] - W / 2) * k)[:, None] * r - ((p[:, 1] - H / 2) * k)[:, None] * u; d /= np.linalg.norm(d, axis=1, keepdims=True)
        t, b, s = B.rays(np.repeat(loc[None], len(p), 0), d); hit = t >= 0
        return np.where(hit[:, None], loc + d * s[:, None], np.nan)
    return go
