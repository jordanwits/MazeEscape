"""Clips -> the game.  python export.py [--out=export] [--jobs=1]   writes cache/export.npz and export.json: every clip as turns from the bind pose and joint positions of all 116 bones, 30 fps.
Loops get their first frame again at the end, so Unity can close them exactly. Ruffle, jaw, eyes, mallet and left grip are keyed; hair, pompoms and hems rest on their parents (the game swings them).
One file for rig.py, links.py, check_export.py and unity_check.py. A clip that does not exist yet is left out with a warning."""
import os, sys, json, time
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k_, "3")
import numpy as np
import rigbones as R, motion, hold
CLIPS = dict(Idle="idle", Patrol="patrol", Chase="chase", Swing="swing", Flash="flash", Stagger="stagger", Search="search", Laugh="laugh", Flinch="flinch", Death="death")
def clean(M):
    """turns must be real rotations"""
    u, _, v = np.linalg.svd(M); return u @ v
def plain(o):
    if isinstance(o, dict): return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [plain(v) for v in o]
    return o.tolist() if isinstance(o, (np.ndarray, np.generic)) else o if isinstance(o, (int, float, str, bool, type(None))) else str(o)

def one(n, f):
    m = motion.load(f); M, H = R.world(m); a = []
    for s in ("Left", "Right"):
        tw = []
        for p, b, c in (("Shoulder", "Arm", "ForeArm"), ("ForeArm", "Hand", None)): ax = R.unit(R.BH[R.BIX[s + c]] - R.BH[R.BIX[s + b]]) if c else R.unit(R.BH[R.BIX[s + "Hand"]] - R.BH[R.BIX[s + "ForeArm"]]); tw.append(np.degrees(R.twist_part(np.einsum("fji,fjk->fik", M[:, R.IX[s + p]], M[:, R.IX[s + b]]), ax)))
        a.append("%s arm %d..%d hand %d..%d, biggest step %d/%d" % (s[0], tw[0].min(), tw[0].max(), tw[1].min(), tw[1].max(), *(np.abs((np.diff(t) + 180) % 360 - 180).max() if len(t) > 1 else 0 for t in tw)))
    free = m.lh < 1e-3; g = np.linalg.norm(H[:, R.NX["LeftGrip"]] - hold.fist_at(m, "Left"), axis=1); fix = np.array([not b["name"].startswith(("Jaw", "Mallet", "LeftGrip", "Ruffle")) and b["parent"] is not None for b in R.BONES])
    if m.loop: M = np.concatenate([M, M[:1]]); H = np.concatenate([H, H[:1]])
    P = np.maximum(R.PARENT, 0); e = np.abs(H - H[:, P] - np.einsum("fbij,bj->fbi", M[:, P], R.HEADS - R.HEADS[P]))[:, fix].max()
    note = dict(loop=bool(m.loop), frames=len(M), speed=float(m.speed), notes=plain(m.notes)); assert np.isfinite(M).all() and np.isfinite(H).all() and e < 5e-4, "%s: bones change their length (%.2f mm)" % (n, e * 1e3)
    print("  %-8s %3d frames %-4s bones keep their length to %.3f mm; twist %s; left fist %s" % (n, len(M), "loop" if m.loop else "once", e * 1e3, "; ".join(a), " ".join(q for q in ("held, %.1f mm off" % (g[m.lh > .999].max() * 1e3) if (m.lh > .999).any() else "", "free, nearest %.2f m" % g[free].min() if free.any() else "") if q)), flush=True)
    assert not free.any() or g[free].min() > .25, "%s: LeftGrip is %.2f m from a free left hand, the game would pull the hand to it" % (n, g[free].min()); return clean(M), H, note
def job(q): return q[0], one(*q)

if __name__ == "__main__":
    t0 = time.time(); o = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--")); f = R.C_ + o.get("out", "export"); out = {}; info = {}
    todo = [(n, c) for n, c in CLIPS.items() if os.path.exists(motion.CLIPS + c + ".npz")]; miss = [n for n in CLIPS if n not in dict(todo)]; k = int(o.get("jobs", 1)); long = sorted(todo, key=lambda q: -os.path.getsize(motion.CLIPS + q[1] + ".npz"))
    if k > 1:
        import concurrent.futures as cf
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"          # for the helpers: one thread each
        with cf.ProcessPoolExecutor(k) as ex: done = {q[0]: q[1] for q in ex.map(job, long)}
    else: done = dict(map(job, todo))
    for n, _ in todo: out[n + "_M"], out[n + "_H"], info[n] = done[n]
    np.savez(f + ".tmp.npz", names=np.array(R.NAMES), parent=R.PARENT, heads=R.HEADS, tails=R.TAILS, **out); json.dump(info, open(f + ".tmp.json", "w"), indent=1); os.replace(f + ".tmp.npz", f + ".npz"); os.replace(f + ".tmp.json", f + ".json")
    print("export: %d clips, %d bones, %d frames, %.0f s%s" % (len(info), R.NB, sum(i["frames"] for i in info.values()), time.time() - t0, "   MISSING: " + ", ".join(miss) if miss else ""))
