"""Pictures of the finished, textured game model in any moment of any clip, in a few seconds.

python shot.py <tag> [--clip=stance] [--frame=0] [--views=f,q,s,b] [--at=0,0,1.42] [--h=3.0] [--res=620,900] [--lights=studio|game|menu|flat] [--persp=mm] [--samples=48] [--tex=dir] [--pixel] [--plain]
views: f front, q 35 deg, s his left, r his right, b back, k back quarter, p other quarter, or degrees; ^20 looks down from 20 deg, ^-15 looks up.
lights: studio = judge the materials; game = dark corridor, warm torch from one side and the player's flashlight, no shadows as in Level 1; menu = main menu, dim and moody; flat = colours only.
--pixel shows it as the game does: 640 px wide picture, point-sampled and posterised (use with --lights=game and --persp).  --at follows the clip: 'head' or 'hand' or 'feet' instead of numbers work too.
writes renders/<tag>.png"""
import sys, os, json, math, subprocess, pickle
import numpy as np
from PIL import Image
import rigbones as R, motion, drape
HERE = R.HERE; ANG = dict(f=0, q=35, s=90, r=-90, b=180, k=145, p=-35, o=-145)
if __name__ == "__main__":
    tag = next(a for a in sys.argv[1:] if not a.startswith("--")); o = dict((a[2:].split("=", 1) + ["1"])[:2] for a in sys.argv[1:] if a.startswith("--")); G = pickle.load(open(R.C_ + "game.pkl", "rb")); clip = o.get("clip", "stance"); f = int(o.get("frame", 0))
    if clip == "bind": S = None
    else: m = motion.load(clip); M, H = R.world(m, drape.Hang()); S = (M, H, min(f, m.F - 1))
    X = np.concatenate([p["x"] for p in G["parts"]]); N = np.concatenate([p["n"] for p in G["parts"]]); W = np.concatenate([p["W"] for p in G["parts"]]); k = np.cumsum([0] + [len(p["x"]) for p in G["parts"]]); T = np.concatenate([p["t"] + a for p, a in zip(G["parts"], k)]); U = np.concatenate([p["auv"] for p in G["parts"]]); mi = np.concatenate([np.full(len(p["t"]), ("body", "cloth").index(p["mat"])) for p in G["parts"]])
    if S: x = R.skin(X, W, *S); n = np.einsum("vb,bij,vj->vi", W, S[0][S[2]], N, optimize=True)
    else: x, n = X, N
    hd = S[1][S[2]] if S else R.HEADS; at = o.get("at", "0,0,1.42"); at = dict(head=lambda: (hd[R.NX[R.P_ + "Head"]] + S[0][S[2]][R.NX[R.P_ + "Head"]] @ np.array((0, -.12, .16)) if S else hd[R.NX[R.P_ + "Head"]] + (0, -.12, .16)), hand=lambda: hd[R.NX[R.P_ + "RightHandMiddle1"]], feet=lambda: np.array((0, 0, .15)))[at]() if at in ("head", "hand", "feet") else np.array([float(v) for v in at.split(",")])
    h = float(o.get("h", 3.0)); res = [int(v) for v in o.get("res", "620,900").split(",")]; persp = float(o["persp"]) if "persp" in o else None; tmp = HERE + "/cache/shots"; os.makedirs(tmp, exist_ok=True); np.savez(tmp + "/%s.npz" % tag, x=x.astype(np.float32), n=n.astype(np.float32), t=T, uv=U.astype(np.float32), mi=mi); cams = []
    if "pixel" in o: res = [res[0] * 360 // max(res[1], 1), 360] if res[1] > 360 else res
    for i, v in enumerate(o.get("views", "f,q,s,b").split(",")):
        v, _, e = v.partition("^"); a = math.radians(ANG[v] if v in ANG else float(v)); e = math.radians(float(e or 0)); D = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]); dist = h / (24. / persp) if persp else 9; c = dict(name="%s_%d" % (tag, i), at=list(map(float, at)), loc=list(map(float, at + D * dist)), res=res, turn=math.degrees(a)); c.update(dict(lens=persp) if persp else dict(ortho=h)); cams.append(c)
    jp = tmp + "/%s.json" % tag; json.dump(dict(npz=tmp + "/%s.npz" % tag, tex=o.get("tex", os.path.dirname(HERE) + "/textures/jailor"), out=tmp, cams=cams, lights=o.get("lights", "studio"), samples=int(o.get("samples", 48)), plain="plain" in o), open(jp, "w"))
    for c in cams:
        if os.path.exists(tmp + "/%s.png" % c["name"]): os.remove(tmp + "/%s.png" % c["name"])
    r = subprocess.run(["H:/blender/blender.exe", "--background", "--factory-startup", "--threads", "4", "--python", HERE + "/shot_blender.py", "--", jp], capture_output=True, text=True, errors="replace"); im = []
    for c in cams:
        f_ = tmp + "/%s.png" % c["name"]
        if not os.path.exists(f_): print("RENDER FAILED\n", r.stdout[-1500:], r.stderr[-1500:]); sys.exit(1)
        i = Image.open(f_).convert("RGB")
        if "pixel" in o: a = np.asarray(i).astype(float) / 255; q = np.round(a * 22) / 22; i = Image.fromarray((q * 255).astype(np.uint8)).resize((i.width * 3, i.height * 3), Image.NEAREST)
        im.append(i)
    w = Image.new("RGB", (sum(i.width for i in im) + 4 * (len(im) - 1), im[0].height), (12, 12, 12)); x0 = 0
    for i in im: w.paste(i, (x0, 0)); x0 += i.width + 4
    w.save(HERE + "/renders/%s.png" % tag); print("SAVED", HERE + "/renders/%s.png" % tag)
