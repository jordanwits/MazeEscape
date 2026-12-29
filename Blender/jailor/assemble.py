"""Puts whatever parts exist together in a pose and writes cache/a_<part>.npz, then a clay picture.

python assemble.py [bind|stand] [--tag=name] [--only=flesh,iron,...] [look.py options: --at --h --views --res --lights --persp]
Parts read (all optional except the base):
  cache/d_<name>.npz   d (677442,3): displacement of the L3 base body in REST space; all of them are added up
  cache/eyes.npz       co, tris, col in head space
  cache/iron.npz, cache/wraps.npz, cache/cloth_*.npz    co, tris in BIND world space, W (n,52) weights, optional col (n,3)"""
import os, sys, glob
import numpy as np
import body, look, kit
from posing import Pose
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"

def flesh():
    co, t = body.load(3); W = np.load(C + "W3.npy") if os.path.exists(C + "W3.npy") else None
    if W is None: W = body.weights_for(co).astype(np.float32); np.save(C + "W3.npy", W)
    for f in sorted(glob.glob(C + "d_*.npz")): co = co + np.load(f)["d"]
    return co, t, W

def repose(x, W, P0, P1):
    """points skinned in pose P0 -> pose P1"""
    A = np.einsum("vb,bij->vij", W, P0.A); b = W @ P0.t; r = np.linalg.solve(A, (x - b)[..., None])[..., 0]; return P1.skin(r, W)

def parts(pose="bind", only=None):
    P = getattr(body, pose)(); B = body.bind(); out = []
    def want(n): return only is None or n in only
    if want("flesh"): co, t, W = flesh(); out.append(("flesh", P.skin(co, W), t, None, [.45, .33, .27], .55))
    if want("eyes") and os.path.exists(C + "eyes.npz"): d = np.load(C + "eyes.npz"); i = body.IX["Head"]; out.append(("eyes", d["co"] @ P.A[i].T + P.t[i], d["tris"], d["col"], None, .15))
    look_ = dict(iron=([.20, .19, .18], .42), wraps=([.16, .12, .085], .85))
    for f in [C + "iron.npz", C + "wraps.npz"] + sorted(glob.glob(C + "cloth_*.npz")):
        n = os.path.basename(f)[:-4]
        if not os.path.exists(f) or not want(n): continue
        d = np.load(f); x = d["co"].astype(float); x = x if pose == "bind" else repose(x, d["W"].astype(float), B, P); c, r = look_.get(n, ([.085, .078, .072], .85)); out.append((n, x, d["tris"], d["col"] if "col" in d else None, c, r))
    return out

if __name__ == "__main__":
    pose = next((a for a in sys.argv[1:] if not a.startswith("--")), "bind"); o = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--")); ms = []; tag = o.pop("tag", "assembled_" + pose)
    for n, x, t, col, c, r in parts(pose, o.pop("only").split(",") if "only" in o else None):
        f = C + "a_%s_%s.npz" % (tag, n); k = dict(co=x.astype(np.float32), tris=t)
        if col is not None: k["col"] = col
        np.savez(f, **k); m = dict(npz=f, rough=r); m.update(dict(attr="col") if col is not None else dict(color=c)); ms.append(m)
    k = {}
    for a, f in (("at", lambda s: [float(v) for v in s.split(",")]), ("h", float), ("views", str), ("res", lambda s: [int(v) for v in s.split(",")]), ("lights", str), ("persp", float), ("samples", int)):
        if a in o: k[a] = f(o[a])
    look.run(tag, ms, **k)
