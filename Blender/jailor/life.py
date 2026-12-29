"""How alive is a clip? Compares it with the capture it is built on.
python life.py <clip> [capture key] [--phase=0.0 (shift of the capture, share of the loop; found by itself if left out)] [--sheet]
Per joint: how far it turns about its own mean (deg, peak to peak), the capture's figure, their ratio, and how well the two curves agree (1 = same movement).
--sheet writes renders/life_<clip>.png: capture on top, clip below, same moments, with the paths of head and wrists drawn in."""
import sys, numpy as np, cv2
import motion as mo, strip
from scipy.spatial.transform import Rotation as Ro
IX = mo.IX; JOINTS = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
def curves(m):
    """turn of every joint against its parent about its own mean, as a vector in degrees (F, 3)"""
    o = {}
    for b in JOINTS:
        i = IX[b]; p = mo.PAR[i]; L = m.D[:, i] if p < 0 else np.einsum("fji,fjk->fik", m.D[:, p], m.D[:, i]); r = Ro.from_matrix(L); o[b] = (r * r.mean().inv()).as_rotvec(degrees=True)
    return o
def world(m):
    o = {}
    for b in ("Hips", "Spine2", "Head"): e = Ro.from_matrix(m.D[:, IX[b]]).as_euler("ZXY", degrees=True); o[b] = np.ptp(np.unwrap(e, axis=0, period=360), axis=0).round(0).astype(int)
    return o
def still(m, b, deg=2.0):
    """longest time in seconds a joint does not turn more than deg"""
    i = IX[b]; p = mo.PAR[i]; r = Ro.from_matrix(np.einsum("fji,fjk->fik", m.D[:, p], m.D[:, i])); best = 0; a = 0
    for f in range(1, m.F):
        while np.degrees((r[a].inv() * r[f]).magnitude()) > deg: a += 1
        best = max(best, f - a)
    return best / mo.FPS
def compare(name, key=None, phase=None):
    m = mo.load(name) if isinstance(name, str) else name; A = curves(m); print("%s: %d frames, %.2f s" % (m.name, m.F, m.T)); w = world(m); T = None
    if key:
        t = mo.take(key, loop=m.loop); k = max(1, round(m.T / t.T)) if m.loop else 1; T = t.retime(m.T / k) if m.loop else t
        if k > 1: T = mo.Motion(np.tile(T.D, (k, 1, 1, 1)), np.tile(T.hips, (k, 1)), True, 0, key)
        if T.F != m.F: T = T.retime(m.T)
        B = curves(T)
        if phase is None and m.loop: sc = [sum((np.roll(B[b], s, 0) * A[b]).sum() for b in ("Hips", "Spine1", "LeftArm", "RightArm", "LeftUpLeg") if b in A) for s in range(m.F)]; s = int(np.argmax(sc))
        else: s = int(round((phase or 0) * m.F))
        B = {b: np.roll(v, s, 0) for b, v in B.items()}; T = mo.Motion(np.roll(T.D, s, 0), np.roll(T.hips, s, 0), T.loop, m.speed, key); wt = world(T)
    print("%-14s %6s %8s %6s %7s %9s" % ("joint", "clip", "capture", "share", "agree", "still, s"))
    for b in JOINTS:
        r = 2 * np.linalg.norm(A[b], axis=1).max(); l = "%-14s %5.0f " % (b, r)
        if key: q = 2 * np.linalg.norm(B[b], axis=1).max(); a = (A[b] * B[b]).sum() / max(np.sqrt((A[b] ** 2).sum() * (B[b] ** 2).sum()), 1e-9); l += "%8.0f %5.0f%% %7.2f" % (q, 100 * r / max(q, 1e-6), a)
        else: l += " " * 23
        print(l + ("%10.1f" % still(m, b) if b != "Hips" else ""))
    for b in w: print("  %-7s yaw/pitch/roll in the world: %s%s" % (b, w[b], "   capture %s" % wt[b] if key else ""))
    print("  hips travel x/y/z cm: %s%s" % ((np.ptp(m.hips, 0) * 100).round(0), "   capture %s" % (np.ptp(T.hips, 0) * 100).round(0) if key else ""))
    # is the second half of a loop the mirror image or the copy of the first?
    if m.loop and m.F % 2 == 0: q = m.copy().mirror(); q = mo.Motion(np.roll(q.D, m.F // 2, 0), np.roll(q.hips, m.F // 2, 0), True); C = curves(q); d = np.mean([np.linalg.norm(A[b] - C[b], axis=1).mean() for b in JOINTS]); print("  left step against right step: %.1f deg apart on average (0 = perfect mirror, looks like a machine)" % d)
    return m, T
def trails(m, view, size, zoom, fr):
    a = np.radians(strip.ANG[view]); r = np.array([np.cos(a), np.sin(a), 0]); k = size / zoom[2]; H = m.heads(); o = []
    for b, c in (("Head", (90, 200, 255)), ("LeftHand", (120, 230, 120)), ("RightHand", (240, 160, 90))): p = H[:, IX[b]]; o.append((np.stack([(p @ r - zoom[0]) * k + int(size * .86) / 2, size / 2 - (p[:, 2] - zoom[1]) * k], 1), c))
    return o
def sheet(m, T, n=10, size=300, views=("s", "f")):
    z = (0, 1.45, 3.35); fr = np.unique(np.linspace(0, m.F - 1, n).astype(int)).tolist(); rows = []
    for v in views:
        for q in ([T] if T is not None else []) + [m]:
            out, _ = strip.sheet(q, v, frames=fr, size=size, out=mo.HERE + "/renders/_life_tmp_%s.png" % m.name, zoom=z); im = cv2.imread(out); w = int(size * .86) + 2
            for i in range(len(fr)):
                for p, c in trails(q, v, size, z, fr): cv2.polylines(im, [np.round((p + (i * w, 0)) * 16).astype(np.int32)], q.loop, c, 1, cv2.LINE_AA, 4); cv2.circle(im, tuple(np.round(p[fr[i]] + (i * w, 0)).astype(int).tolist()), 3, c, -1)
            rows.append(im)
    import os; os.remove(out); o = mo.HERE + "/renders/life_%s.png" % m.name; cv2.imwrite(o, np.concatenate(rows)); print("SAVED", o)
if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; o = dict((x[2:].split("=", 1) + ["1"])[:2] for x in sys.argv[1:] if x.startswith("--")); m, T = compare(a[0], a[1] if len(a) > 1 else None, float(o["phase"]) if "phase" in o else None)
    if "sheet" in o: sheet(m, T)
