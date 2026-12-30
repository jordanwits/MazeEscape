"""Puts whatever parts exist together in a pose and writes cache/a_<tag>_<part>.npz, then a clay or coloured picture.

python assemble.py [bind|stand] [--tag=name] [--only=flesh,suit,...] [--clay=1] [look.py options: --at --h --views --res --lights --persp]
Parts read (all optional except the base):
  cache/d_<name>.npz    d (677442,3): displacement of the L3 base body in REST space; all of them are added up
  cache/eyes.npz        co, tris, col in head space
  cache/<part>.npz      co, tris in BIND world space, W (n,52) weights over body.NAMES, optional col (n,3) linear vertex colour
                        parts: suit, ruffle, cuffs, poms, patches, socks, boots, laces, hair, teeth, mallet
A part without col gets the plain colour below; --clay=1 shows every part in its plain colour."""
import os, sys, glob
import numpy as np
import body, look, kit
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"
PLAIN = dict(suit=([.20, .13, .07], .85), ruffle=([.42, .37, .28], .85), cuffs=([.42, .37, .28], .85), poms=([.30, .015, .012], .9), patches=([.12, .15, .17], .85), socks=([.06, .09, .11], .9),
             boots=([.16, .05, .04], .5), laces=([.33, .22, .06], .8), hair=([.28, .012, .010], .7), teeth=([.45, .38, .24], .3), mallet=([.30, .24, .16], .6))

def flesh():
    co, t = body.load(3); W = np.load(C + "W3.npy")
    for f in sorted(glob.glob(C + "d_*.npz")): co = co + np.load(f)["d"]
    return co, t, W

def repose(x, W, P0, P1):
    """points skinned in pose P0 -> pose P1"""
    A = np.einsum("vb,bij->vij", W, P0.A); b = W @ P0.t; r = np.linalg.solve(A, (x - b)[..., None])[..., 0]; return P1.skin(r, W)

def parts(pose="bind", only=None, clay=False):
    P = getattr(body, pose)(); B = body.bind(); out = []
    def want(n): return only is None or n in only
    if want("flesh"): co, t, W = flesh(); out.append(("flesh", P.skin(co, W), t, None, [.50, .43, .37], .5))
    if want("eyes") and os.path.exists(C + "eyes.npz"): d = np.load(C + "eyes.npz"); i = body.IX["Head"]; out.append(("eyes", d["co"] @ P.A[i].T + P.t[i], d["tris"], d["col"], None, .12))
    for n, (c, r) in PLAIN.items():
        f = C + n + ".npz"
        if not os.path.exists(f) or not want(n): continue
        d = np.load(f); x = d["co"].astype(float); x = x if pose == "bind" else repose(x, d["W"].astype(float), B, P); out.append((n, x, d["tris"], d["col"] if "col" in d and not clay else None, c, r))
    return out

if __name__ == "__main__":
    pose = next((a for a in sys.argv[1:] if not a.startswith("--")), "bind"); o = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--")); ms = []; tag = o.pop("tag", "assembled_" + pose)
    for n, x, t, col, c, r in parts(pose, o.pop("only").split(",") if "only" in o else None, o.pop("clay", "") == "1"):
        f = C + "a_%s_%s.npz" % (tag, n); k = dict(co=x.astype(np.float32), tris=t)
        if col is not None: k["col"] = col
        np.savez(f, **k); m = dict(npz=f, rough=r); m.update(dict(attr="col") if col is not None else dict(color=c)); ms.append(m)
    k = {}
    for a, f in (("at", lambda s: [float(v) for v in s.split(",")]), ("h", float), ("views", str), ("res", lambda s: [int(v) for v in s.split(",")]), ("lights", str), ("persp", float), ("samples", int)):
        if a in o: k[a] = f(o[a])
    k.setdefault("at", (0, 0, 1.15)); k.setdefault("h", 2.5); look.run(tag, ms, **k)
