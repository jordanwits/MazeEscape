"""Looks at a robe simulation and measures how far legs come through. python clothview.py <clip> [--views=s,b] [--n=12] [--frames=a,b] [--size=300] [--zoom=cx,cz,h] [--fit (cloth on its bones instead of the simulated points)] [--video] [--check]"""
import sys, numpy as np, cv2
import motion, strip, body, kit, rigbones as R, robesim as S
def scene(n, fitted=False):
    m = motion.load(n); c = S.Cloth(); M, H = R.world(m, S.Baked()); V = np.load(S.OUT + n + ".npz")["V"].astype(float)
    if fitted: V = np.stack([R.skin(c.x, c.W, M, H, f) for f in range(m.F)])
    import assemble; co, t = body.load(1); d, _, W = assemble.flesh(); k = body.fine_of(1); x = body.bind().skin(d[k], W[k].astype(float)); B = S.pose(x, W[k].astype(float), M, H); return m, c, V, B, t
def check(n):
    """share of the cloth's points below the skin, and the worst, for the simulated points and for the cloth on its bones"""
    out = []
    for fitted in (0, 1):
        m, c, V, B, t = scene(n, fitted); use = np.nonzero((c.free > .5))[0]; bad = []; deep = []
        for f in range(0, m.F, max(1, m.F // 30)): b = kit.BVH(B[f], t); nn = kit.vertex_normals(B[f], t); T, w, dist = b.closest(V[f][use]); p = (w[:, :, None] * B[f][t[T]]).sum(1); nr = (w[:, :, None] * nn[t[T]]).sum(1); ins = ((V[f][use] - p) * nr).sum(1) < 0; dp = np.where(ins, dist, 0); bad.append((dp > .004).mean()); deep.append(np.percentile(dp, 99.9))
        out.append("%s %.1f%% (worst frame %.1f%%), 99.9%% at %.0f mm" % (("simulated:", "on bones:")[fitted], 100 * np.mean(bad), 100 * np.max(bad), 1e3 * np.max(deep)))
    print("%-10s below the skin: %s" % (n, " | ".join(out)), flush=True)
if __name__ == "__main__":
    o = dict((a[2:].split("=", 1) + ["1"])[:2] for a in sys.argv[1:] if a.startswith("--"))
    for n in [a for a in sys.argv[1:] if not a.startswith("--")]:
        if "check" in o: check(n); continue
        m, c, V, B, t = scene(n, "fit" in o); loin = (c.t[:, 0] >= c.n0); T = np.concatenate([t, c.t + B.shape[1], c.t[:, [0, 2, 1]] + B.shape[1]]); cl = np.where(loin[:, None], (90, 120, 140), (98, 96, 100)).astype(float); C = np.concatenate([np.tile((165., 178, 200), (len(t), 1)), cl, cl * .5]); size = int(o.get("size", 300)); cx, cz, h = [float(v) for v in o["zoom"].split(",")] if "zoom" in o else (0, 1.0, 2.3)
        fr = [int(v) for v in o["frames"].split(",")] if "frames" in o else list(range(m.F)) if "video" in o else np.unique(np.linspace(0, m.F - 1, int(o.get("n", 12))).astype(int)).tolist(); img = lambda f, v: strip.draw(np.concatenate([B[f], V[f]]), T, C, strip.ANG[v] if v in strip.ANG else float(v), size, cz, h, cx, floor=m.speed * f / motion.FPS)
        if "video" in o:
            I = [np.concatenate([img(f, v) for v in o.get("views", "s,k").split(",")], 1) for f in fr]; w = None
            for i in I * (3 if m.loop else 1): i = i[:i.shape[0] // 2 * 2, :i.shape[1] // 2 * 2]; w = w or cv2.VideoWriter(R.HERE + "/renders/cloth_%s.mp4" % n, cv2.VideoWriter_fourcc(*"avc1"), 30, (i.shape[1], i.shape[0])); w.write(i)
            w.release(); continue
        cv2.imwrite(R.HERE + "/renders/cloth_%s.png" % n, np.concatenate([np.concatenate([cv2.putText(img(f, v), str(f), (4, 14), 0, .4, (230, 230, 230), 1, 16) for f in fr], 1) for v in o.get("views", "s,b").split(",")])); print("SAVED cloth_%s.png" % n)
