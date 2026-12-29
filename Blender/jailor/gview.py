"""The skinned game mesh in his clips, cloth swinging. python gview.py <clip> [--views=q,s] [--n=8] [--frames=..] [--size=420] [--zoom=cx,cz,h] [--video] [--stiff] [--clay (Blender picture of one frame)]"""
import sys, pickle, os
import numpy as np, cv2
import motion, strip, rigbones as R, drape
COL = dict(flesh=(165, 178, 200), eye=(230, 235, 240), cage=(120, 125, 135), chain=(120, 122, 128), ring=(130, 130, 135), shackle=(120, 125, 135), wrap=(70, 85, 100), strap=(50, 65, 90), buckle=(120, 125, 130), strand=(50, 60, 80), robe=(78, 78, 82), hood=(66, 66, 70), shred=(90, 88, 88), loin=(80, 90, 100), belt=(95, 105, 118))
def load(f=None):
    G = pickle.load(open(f or R.C_ + "game.pkl", "rb")); X, T, W, C = [], [], [], []; o = 0
    for p in G["parts"]: X.append(p["x"]); T.append(p["t"] + o); W.append(p["W"]); k = next(k for k in COL if p["name"].startswith(k)); C.append(np.tile(np.array(COL[k], float), (len(p["t"]), 1))); o += len(p["x"])
    return G, np.concatenate(X), np.concatenate(T), np.concatenate(W), np.concatenate(C)
def two_sided(t, c): return np.concatenate([t, t[:, [0, 2, 1]]]), np.concatenate([c, c * .45])
if __name__ == "__main__":
    o = dict((a[2:].split("=", 1) + ["1"])[:2] for a in sys.argv[1:] if a.startswith("--")); G, X, T, W, C = load(); T2, C2 = two_sided(T, C)
    for n in [a for a in sys.argv[1:] if not a.startswith("--")]:
        m = motion.load(n); M, H = R.world(m, None if "stiff" in o else drape.Hang()); size = int(o.get("size", 420)); cx, cz, h = [float(v) for v in o["zoom"].split(",")] if "zoom" in o else (0, 1.45, 3.35); k = int(o.get("n", 8)); fr = [int(v) for v in o["frames"].split(",")] if "frames" in o else np.unique(np.round(np.linspace(0, m.F - (m.F / k if m.loop else 1), k)).astype(int)).tolist()
        fr = list(range(m.F)) if "video" in o else fr; S = {f: R.skin(X, W, M, H, f) for f in fr}; rows = []
        img = lambda f, v: strip.draw(S[f], T2, C2, strip.ANG[v] if v in strip.ANG else float(v), size, cz, h, cx, floor=m.speed * f / motion.FPS)
        if "video" in o:
            out = R.HERE + "/renders/game_%s.mp4" % n; w = None; I = [np.concatenate([img(f, v) for v in o.get("views", "q,s").split(",")], 1) for f in fr]
            for i in I * (3 if m.loop else 1): i = i[:i.shape[0] // 2 * 2, :i.shape[1] // 2 * 2]; w = w or cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (i.shape[1], i.shape[0])); w.write(i)
            w.release(); print("SAVED", out); continue
        for v in o.get("views", "q,s").split(","): rows.append(np.concatenate([cv2.putText(img(f, v), str(f), (4, 14), 0, .4, (230, 230, 230), 1, 16) for f in fr], 1))
        out = o.get("out", R.HERE + "/renders/game_%s.png" % n); cv2.imwrite(out, np.concatenate(rows)); print("SAVED", out)
