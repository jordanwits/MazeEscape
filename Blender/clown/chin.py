"""Keeps his chin off his chest: the collar lies between them, and where the chin comes nearer than the cloth can be pressed the neck and head go back.
chin_up(m, deep=.02) changes m, returns the degrees per frame.   python chin.py [clips]: how deep the chin (jaw as it is open) would lie in the resting collar, per clip"""
import numpy as np
from scipy.ndimage import maximum_filter1d
import body, motion, ruff, rigbones as R
from motion import gsmooth, about, IX
_C = {}
def _set():
    if not _C:
        d = np.load(R.C_ + "ruffle.npz"); x = d["co"].astype(float); _C["top"] = ruff._map(x[None], False); h, j = ruff._set()["head"]; k = (h[:, 1] < h[:, 1].min() + .13) & (h[:, 2] < np.quantile(h[:, 2], .55)); _C["x"], _C["jaw"] = h[k][::3], j[k][::3]
    return _C
def depth(m, low=.0):
    """how deep the deepest point of chin and lower jaw lies in the collar as it rests on the chest: (F,) metres, below 0 = air. Seen from the chest, along the collar's up"""
    S = _set(); M, H = R.world(m, ruffle_=False); s2, h, j = IX["Spine2"], IX["Head"], R.NX["Jaw"]; on = lambda b: np.einsum("fij,vj->fvi", M[:, b], S["x"] - R.HEADS[b]) + H[:, None, b]
    a = on(h); w = a + (on(j) - a) * S["jaw"][None, :, None]; q = np.einsum("fji,fnj->fni", M[:, s2], w - H[:, None, s2]) + R.HEADS[s2]; g = ruff._look(np.repeat(S["top"], m.F, 0), q); u = (q - ruff.MID) @ ruff.UP; d = np.where(g > -5, g - u, -1.); d = np.where(d < .16, d, -1.); return np.sort(d, 1)[:, -6:].mean(1)
def chin_up(m, deep=.020, most=34.0, spread=5, sigma=2.2, neck=.45, frames=None):
    """neck and head go back by as much as it takes; the look stays level sideways. frames (F,) 0..1 where it may work"""
    tot = np.zeros(m.F); w = 1.0 if frames is None else frames
    for _ in range(6):
        e = np.maximum(depth(m) - deep, 0) * w
        if e.max() < .0015: break
        a = np.degrees(e / .20); a = gsmooth(maximum_filter1d(a, spread, mode="wrap" if m.loop else "nearest"), sigma, m.loop) * w; a = np.minimum(a, np.maximum(most - tot, 0)); s = m.D[:, IX["Head"]] @ np.array((1., 0, 0)); c = np.einsum("fij,j->fi", m.D[:, IX["Spine2"]], np.array((1., 0, 0))); ax = motion.unit(s + c)
        m.turn("Neck", about(ax, -a * neck)); m.turn("Head", about(ax, -a * (1 - neck))); tot += a
    m.notes["chin_up"] = round(float(tot.max()), 1); return tot
if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or ["idle", "patrol", "chase", "swing", "flash", "stagger", "search", "laugh", "flinch", "death"]:
        m = motion.load(n); d = depth(m) * 1e3; print("%-8s chin deepest %4.0f mm at frame %d; frames over 20 mm: %s" % (n, d.max(), d.argmax(), np.nonzero(d > 20)[0].tolist()))
