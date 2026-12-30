"""Is a clip sound, and is it alive?

python life.py <clip> [capture key] [--strides=2] [--phase=0.0] [--sheet] [--video]
First the checks of ANIM.md on the finished clip (lines with BAD break a rule), then the movement of every joint against the capture the clip is built on:
how far it turns about its own mean (deg, peak to peak), the capture's figure, their ratio (80 to 110 % wanted), how well the two curves agree (1 = same movement), and the longest time it stands still.
--strides = how many strides of the capture the clip has (left out: guessed from the length), --phase = shift of the capture (left out: found by itself).
--sheet writes renders/life_<clip>.png: capture on top, clip below, same moments, with the paths of head and wrists drawn in.
In a script: life.check(m) -> (dict, list of what is bad); life.compare(m, key)."""
import sys, os, json, numpy as np, cv2
import motion as mo, strip, feet, hold
from scipy.spatial.transform import Rotation as Ro
IX = mo.IX; JOINTS = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
CALM = [b for b in mo.TRUNK + tuple(s + q for s in ("Left", "Right") for q in ("Arm", "ForeArm", "Leg", "Foot"))]          # joints whose acceleration is judged: all but hands, toes and mallet

# ---------------------------------------------------------------- the rules of ANIM.md
def accel(m, p):
    """m/s2 of points (F,...,3), over the seam as well if it is a loop; the first and last frame of a one-shot are not judged"""
    a = (np.roll(p, -1, 0) - 2 * p + np.roll(p, 1, 0)) * mo.FPS ** 2; a = np.linalg.norm(a, axis=-1)
    if not m.loop: a[[0, -1]] = 0
    return a
def check(m, real=False, show=True, planted=True):
    """all rules in one go. planted=False for clips in which the boots may slide (falls). real=True measures on the finished boots.npz"""
    r, bad = {}, []; H = m.heads(); say = lambda ok, t: None if ok else bad.append(t)
    if m.F > 2:
        a = {b: accel(m, H[:, IX[b]]) for b in CALM}; top = sorted(((round(float(v.max())), b, int(v.argmax())) for b, v in a.items()), reverse=True); r["accel_top3"] = top[:3]; say(top[0][0] <= 100, "acceleration %d m/s2 of %s at frame %d" % top[0])
        if m.loop: s = max(v[[0, -1]].max() for v in a.values()); q = np.median([np.percentile(v, 90) for v in a.values()]); r["seam"] = "%.0f m/s2 at the seam, 90 %% of all frames under %.0f" % (s, q); p = np.concatenate([H.reshape(m.F, -1), m.c if m.armed else np.zeros((m.F, 1))], 1); st = np.abs(np.diff(np.concatenate([p, p[:1]]), axis=0)).max(1); r["seam_step_mm"] = (round(st[-1] * 1e3), round(st[:-1].max() * 1e3)); say(st[-1] <= 1.1 * st[:-1].max(), "the loop does not close: last step %d mm, largest other %d mm" % r["seam_step_mm"])
    f = feet.check(m, real); r["feet"] = f; out_ = []
    for sd in ("Left", "Right"):
        q = f[sd]; say(q["slide"] < 4 or not planted, "%s boot slides %.1f mm in a frame" % (sd, q["slide"])); say(q["lowest"] > -5, "%s sole %.1f mm under the floor" % (sd, q["lowest"])); say(not q["knee_backwards"], "%s knee bends backwards" % sd); say(q["toe_bend"] <= 26, "%s toes bend %.0f degrees" % (sd, q["toe_bend"])); say(q["air_least"] is None or q["air_least"] >= 8, "%s boot only %s mm over the floor in the air" % (sd, q["air_least"]))
        y = mo.foot_yaw(m.D[:, IX[sd + "Foot"]]) * (1 if sd == "Left" else -1) + 24.7; dn = m.down[sd] if m.down else np.ones(m.F, bool)
        if dn.any(): f[sd]["turned_out"] = (round(y[dn].min()), round(y[dn].max()))
        out_.append(np.where(dn, y, np.nan))
    with np.errstate(all="ignore"): v = float(np.nanmedian(out_[0]) + np.nanmedian(out_[1])) / 2          # half the angle between the two standing boots: he may be turned as a whole
    f["half_spread"] = round(v); say(8 <= v <= 34 or v != v, "boots stand %d degrees apart, ANIM.md wants 24 to 50" % (2 * v))
    say(f["boots_apart"][0] >= 0, "boots cut each other by %d mm at frame %d" % (-f["boots_apart"][0], f["boots_apart"][1]))
    if m.armed:
        h = hold.check(m); r["hands"] = h
        for sd in ("Left", "Right"):
            q = h[sd]; say(q["elbow"][0] > -3, "%s elbow bends backwards" % sd)
            tw = roll_of(m, sd); jump = np.abs(np.diff(np.r_[tw, tw[:1]] if m.loop else tw)); say(jump.max() < 180, "%s hand turns through 180 degrees about its forearm at frame %d (an arm turns the other way, through 0: clips_gait.roll_through_zero)" % (sd, int(jump.argmax())))
            if "off_mm" in q: say(q["off_mm"] <= 5, "%s fist %.0f mm off the handle at frame %d" % (sd, q["off_mm"], q["off_frame"])); say(q["wrist"][1] <= 55, "%s wrist bent %d degrees at frame %d" % (sd, q["wrist"][1], q["wrist_frame"])); say(q["on_pole"], "%s fist not on the bare pole" % sd)
        for k, lim in dict(head=0, hair=-25, neck=0, ruffle=-45, trunk=-20, thigh=-20, shin=-10, boot=0, bulb=0, shaft=0, floor=-2).items():
            v = h["room_mm"].get(k); say(v is None or v[0] >= lim, "mallet %d mm in %s at frame %d" % ((-v[0], k, v[1]) if v else (0, k, 0)))
        for sd, v in h["arm_room_mm"].items(): say(v[0] >= -30, "%s forearm %d mm in his body at frame %d" % (sd, -v[0], v[1]))
        n = h.get("free_left_hand_nearest_cm"); say(n is None or n >= 25, "free left hand comes within %s cm of LeftGrip: the game would pull it" % n)
    if show:
        print("%s: %d frames, %.2f s, %s, %.2f m/s" % (m.name, m.F, m.T, "loop" if m.loop else "once", m.speed))
        for k, v in r.items(): print("  %-14s %s" % (k, json.dumps(v, default=str) if not isinstance(v, dict) else "; ".join("%s %s" % (a, json.dumps(b, default=str)) for a, b in v.items()).replace('"', "")))
        print("\n".join("  BAD " + b for b in bad) or "  all rules kept")
    return r, bad

# ---------------------------------------------------------------- against the capture
def roll_of(m, side):
    """degrees the hand is turned about its forearm, (F,), -180..180, 0 = T-pose"""
    h = side + "Hand"; ax = mo.unit(mo.TH[mo.IX[h + "Middle1"]] - mo.TH[mo.IX[h]]); q = Ro.from_matrix(m.local(h)).as_quat(); return (2 * np.degrees(np.arctan2(q[:, :3] @ ax, q[:, 3])) + 180) % 360 - 180
def curves(m):
    """turn of every joint against its parent about its own mean, as a vector in degrees (F, 3)"""
    o = {}
    for b in JOINTS: r = Ro.from_matrix(m.local(b)); o[b] = (r * r.mean().inv()).as_rotvec(degrees=True)
    return o
def world(m): return {b: np.ptp(mo.angles(m.D[:, IX[b]]), axis=0).round(0).astype(int) for b in ("Hips", "Spine2", "Head")}
def still(m, b, deg=2.0):
    """longest time in seconds a joint does not turn more than deg"""
    r = Ro.from_matrix(m.local(b)); best = 0; a = 0
    for f in range(1, m.F):
        while np.degrees((r[a].inv() * r[f]).magnitude()) > deg: a += 1
        best = max(best, f - a)
    return best / mo.FPS
def compare(name, key=None, phase=None, strides=None):
    m = mo.load(name) if isinstance(name, str) else name; A = curves(m); w = world(m); T = None
    if key:
        t = mo.take(key, loop=m.loop); k = int(strides or max(1, round(m.T / t.T))) if m.loop else 1; T = t.retime(m.T / k) if m.loop else t
        if k > 1: T = mo.Motion(np.tile(T.D, (k, 1, 1, 1)), np.tile(T.hips, (k, 1)), True, 0, key)
        if T.F != m.F: T = T.retime(m.T)
        B = curves(T); U = curves(mo.take(key, loop=m.loop))           # sizes from the untouched capture, at its own frames
        if phase is None and m.loop: sc = [sum((np.roll(B[b], s, 0) * A[b]).sum() for b in ("Hips", "Spine", "Spine1", "Spine2")) for s in range(m.F)]; s = int(np.argmax(sc))
        else: s = int(round((phase or 0) * m.F))
        B = {b: np.roll(v, s, 0) for b, v in B.items()}; T = mo.Motion(np.roll(T.D, s, 0), np.roll(T.hips, s, 0), T.loop, m.speed, key); wt = world(T)
    print("%-14s %6s %8s %6s %7s %9s" % ("joint", "clip", "capture", "share", "agree", "still, s")); o = {}
    for b in JOINTS:
        r = 2 * np.linalg.norm(A[b], axis=1).max(); l = "%-14s %5.0f " % (b, r)
        if key: q = 2 * np.linalg.norm(U[b], axis=1).max(); a = (A[b] * B[b]).sum() / max(np.sqrt((A[b] ** 2).sum() * (B[b] ** 2).sum()), 1e-9); l += "%8.0f %5.0f%% %7.2f" % (q, 100 * r / max(q, 1e-6), a); o[b] = round(r / max(q, 1e-6), 2)
        else: l += " " * 23
        print(l + ("%10.1f" % still(m, b) if b != "Hips" else ""))
    for b in w: print("  %-7s pitch/yaw/roll in the world: %s%s" % (b, w[b], "   capture %s" % wt[b] if key else ""))
    print("  hips travel x/y/z cm: %s%s" % ((np.ptp(m.hips, 0) * 100).round(0), "   capture %s" % (np.ptp(T.hips, 0) * 100).round(0) if key else ""))
    # is the second half of a loop the mirror image or the copy of the first?
    half = lambda q: np.mean([np.linalg.norm(A[b] - q[b], axis=1).mean() for b in JOINTS])
    if m.loop and m.F % 2 == 0: print("  left step against right step: %.1f deg apart on average (0 = perfect mirror, looks like a machine); first half against second: %.1f (0 = the same stride twice)" % (half(curves(m.copy().mirror().shift(m.F // 2))), half({b: np.roll(v, m.F // 2, 0) for b, v in A.items()})))
    return m, T
def trails(m, pr, f, im):
    H = m.heads()
    for b, c in (("Head", (90, 200, 255)), ("LeftHand", (235, 170, 70)), ("RightHand", (60, 120, 235))): p = pr(H[:, IX[b]]); cv2.polylines(im, [np.round(p * 16).astype(np.int32)], m.loop, c, 1, cv2.LINE_AA, 4); cv2.circle(im, tuple(np.round(p[f]).astype(int).tolist()), 3, c, -1)
def sheet(m, T, n=10, size=300, views=("s", "f"), zoom=None):
    """capture above clip, renders/life_<clip>.png"""
    fr = np.unique(np.linspace(0, m.F - 1, n).astype(int)).tolist(); rows = []
    for v in views:
        for q in ([T] if T is not None else []) + [m]:
            S, Mp = strip.points(q, fr); r = []
            for i, f in enumerate(fr): im, pr = strip.draw(S[i], None if Mp is None else Mp[i], v, size, zoom or strip.ZOOM, q.speed / mo.FPS * f); trails(q, pr, f, im); cv2.putText(im, "%d" % f, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .38, (245, 245, 245), 1, cv2.LINE_AA); r += [im, np.full((size, 2, 3), 20, np.uint8)]
            rows += [np.concatenate(r[:-1], 1)]
    o = mo.HERE + "/renders/life_%s.png" % m.name; cv2.imwrite(o, np.concatenate(rows)); print("SAVED", o); return o
if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; o = dict((x[2:].split("=", 1) + ["1"])[:2] for x in sys.argv[1:] if x.startswith("--"))
    if not a: print(__doc__); sys.exit()
    m = mo.load(a[0]); check(m, "real" in o); m, T = compare(m, a[1] if len(a) > 1 else None, float(o["phase"]) if "phase" in o else None, o.get("strides"))
    if "sheet" in o: sheet(m, T)
    if "video" in o: print(strip.video(m))
