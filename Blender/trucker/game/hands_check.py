"""Looks at the light hands (hands_game.py) in poses, with the sculpt's own shirt cuffs round them as a stand-in, and measures whether skin comes through a cuff.
   python hands_check.py trial                                     the stand-in, into the scratch folder (after hands_game.py mesh)
   python hands_check.py look tag poses L|R views [clay] [wire]    views seen from the hand: b back, p palm, t thumb side, i little finger's side, f finger tips, and two between: bt, pt
   python hands_check.py poke poses                                how far skin stands outside the cuff, in mm"""
import os, sys, pickle
os.environ.setdefault("OMP_NUM_THREADS", "2")
GAME = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [GAME, GAME + "/..", GAME + "/../kit"]
SCR = "C:/Users/jorda/AppData/Local/Temp/claude/s/285626338292/scratchpad"; TRIAL = SCR + "/hands/game.pkl"; TEX = SCR + "/hands/tex"; os.environ["TRUCKER_PKL"] = TRIAL
SHIM = SCR + "/hands/shim"; EXTRA = SCR + "/hands/extra.pkl"          # show.py with the poses of extra(); it also wanted brows.py, which was not in this folder on 31 Dec
def extra():
    """poses for the hands alone: hfist = all joints bent about his own hinges, hbar and htorch = the nurse's finished grips turn by turn (his own are solved later), hopen = fingers stretched and spread"""
    import poses; from game_base import t_pose, rot, unit; P = t_pose().heads; g = pickle.load(open(GAME + "/../../nurse/game/cache/grips.pkl", "rb")); E = {}; base = poses.HAND["reach"]; base = dict(base, LeftArm=poses.rot(poses.Z, -60), RightArm=poses.rot(poses.Z, 60), LeftForeArm=np.eye(3), RightForeArm=np.eye(3)); F = {}; O = {}
    for S, k in (("Left", 1), ("Right", -1)):
        for f, c, o in (("Index", (68, 86, 46), 9), ("Middle", (72, 90, 48), 2), ("Ring", (76, 90, 48), -6), ("Pinky", (80, 84, 44), -14)):
            d = unit(P["mixamorig:%sHand%s2" % (S, f)] - P["mixamorig:%sHand%s1" % (S, f)]); h = unit(np.cross(d, (0, 0, -1.)))
            for j in (1, 2, 3): F["%sHand%s%d" % (S, f, j)] = rot(h, c[j - 1]); O["%sHand%s%d" % (S, f, j)] = rot(h, (-12, -10, -12)[j - 1]) @ (rot((0, 0, 1), -k * o) if j == 1 else np.eye(3))
        q = poses.fist(S, k); F.update({n: q[n] for n in q if "Thumb" in n})
    M = np.diag([-1., 1, 1]); both = lambda o: dict(o, **{n.replace("Right", "Left"): M @ r @ M for n, r in o.items()}); return dict(hfist=dict(base, **F), hopen=dict(base, **O), hbar=dict(base, **both(g["bar"]["own"])), htorch=dict(base, **both(g["torch"]["own"])))
import numpy as np
SHOW = """import sys, types, pickle
G = %r; sys.path.insert(0, G)
try: import brows
except ImportError: m = types.ModuleType("brows"); m.tense = lambda g, a: g; sys.modules["brows"] = m
import poses; poses.HAND.update(pickle.load(open(%r, "rb")))
__file__ = G + "/show.py"; exec(compile(open(__file__, encoding="utf8").read(), __file__, "exec"))
"""
def trial():
    """hands.pkl with the sculpt's cuffs and two specks for boots, and the baked maps if there are any"""
    import cv2; os.makedirs(SHIM, exist_ok=True); os.makedirs(TEX, exist_ok=True)
    for k in ("BaseColor", "Normal", "MetallicOcclusionSmoothness"):
        q = GAME + "/../../textures/trucker/game/part/hands_Skin_%s.png" % k
        if os.path.exists(q): cv2.imwrite(TEX + "/Trucker_Skin_%s.png" % k, cv2.imread(q, -1))
    from game_base import a_pose, t_pose, to_t, skeleton, IX, NAMES, unit; import kit; from wrist import along, cuff_weights
    PA, PT = a_pose(), t_pose(); G = pickle.load(open(GAME + "/cache/hands.pkl", "rb")); d = np.load(GAME + "/../cache/final/shirt_cloth.npz"); X, N, T = d["co"].astype(float), d["nrm"].astype(float), d["tris"]
    for s, S in (("l", "Left"), ("r", "Right")):
        a, b = PA.heads["mixamorig:%sForeArm" % S], PA.heads["mixamorig:%sHand" % S]; f = unit(b - a); q = X - b; al = q @ f; ok = (al > -.13) & (al < .07) & (np.linalg.norm(q - al[:, None] * f, axis=1) < .09); t = T[ok[T].all(1)]; i, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); x, n = X[i], N[i]; W = cuff_weights(x, S); xt, nt = to_t(x, n, W, PA, PT)
        G.append(dict(name="sleeve_" + s, group="Arms", mat="cloth", x=x, n=n, W=W, t=t, xt=xt, nt=nt, auv=np.zeros((len(t), 3, 2))))
    for s, S in (("l", "Left"), ("r", "Right")):          # the feet of the poses look for his boots
        h = PA.heads["mixamorig:%sToeBase" % S]; x = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0.]]) + (h[0], h[1], .0); W = np.zeros((3, len(NAMES))); W[:, IX[S + "Foot"]] = 1; n = np.tile([0, 0, 1.], (3, 1)); xt, nt = to_t(x, n, W, PA, PT); G.append(dict(name="boot", group="Body", mat="cloth", x=x, n=n, W=W, t=np.array([[0, 1, 2]]), xt=xt, nt=nt, auv=np.zeros((1, 3, 2))))
    pickle.dump(dict(parts=G, **skeleton(PT)), open(TRIAL, "wb")); pickle.dump(extra(), open(EXTRA, "wb")); open(SHIM + "/show.py", "w").write(SHOW % (GAME, EXTRA)); print("trial:", [(p["name"], len(p["t"])) for p in G])
def look(tag, poses_, side, views, clay=0, wire=0, hgt=.25, dist=1.6, light="studio", res=700):
    import poses, view, subprocess; view.HERE = SHIM; poses.HAND.update(pickle.load(open(EXTRA, "rb"))); G = pickle.load(open(TRIAL, "rb")); S = dict(L="Left", R="Right")[side]; files = []; unit = lambda v: v / np.linalg.norm(v)
    for p in poses_.split(","):
        k = 0 if side == "L" else 1
        if p in ("A", "T"):
            x = G["parts"][k]["x" if p == "A" else "xt"]; from game_base import a_pose, t_pose; Q = a_pose() if p == "A" else t_pose(); H = {n: Q.heads["mixamorig:" + S + n] for n in ("Hand", "HandMiddle1", "HandIndex1", "HandPinky1")}
        else: _, h0, R, P = poses.joints(G, p); s = poses.skin(G, p, True)[1]; x = poses.skin(G, p)[k][0]; H = {n: P[S + n] + s for n in ("Hand", "HandMiddle1", "HandIndex1", "HandPinky1")}
        ax = unit(H["HandMiddle1"] - H["Hand"]); th = H["HandIndex1"] - H["HandPinky1"]; th = unit(th - (th @ ax) * ax); bk = np.cross(ax, th) * (-1 if side == "L" else 1); at = .5 * H["Hand"] + .5 * H["HandMiddle1"] + .02 * ax; C = []
        for v in views.split(","):
            d = dict(b=bk, p=-bk, t=th, i=-th, f=ax, bt=bk + th, pt=-bk + th, pi=-bk - th, bi=bk - th, pf=-bk + ax, tf=th + ax, w=-ax * .9 + th * .3, wp=-ax - .3 * bk)[v]; d = unit(d); n = "%s_%s_%s" % (tag, p.replace("+", "_").replace(":", "_"), v); C.append(dict(name=n, loc=(at + dist * d).tolist(), at=at.tolist(), lens=36 * dist / hgt, res=[res, res], turn=float(np.degrees(np.arctan2(d[0], -d[1]))), light=light, floor=False)); files.append(SCR + "/r/%s.png" % n)
        os.environ["TRUCKER_CPU"] = os.environ.get("TRUCKER_CPU", ""); view.run(dict(out=SCR + "/r", tex=TEX, pose=p, samples=24, clay=clay, denoise=1, pkl=TRIAL, term=1., term2=0., wire=wire, cams=C), SCR + "/hands/%s.json" % tag)
    subprocess.run([sys.executable, GAME + "/sheet.py", SCR + "/r/%s.png" % tag, str(res)] + files)
def poke(poses_):
    import poses, kit; from wrist import along; poses.HAND.update(pickle.load(open(EXTRA, "rb"))); G = pickle.load(open(TRIAL, "rb"))
    for p in poses_.split(","):
        Q = poses.skin(G, p)
        for k, S in ((0, "Left"), (1, "Right")):
            (x, n), (c, _) = Q[k], Q[k + 2]; h, q = G["parts"][k], G["parts"][k + 2]; B = kit.BVH(c, q["t"]); i, b, d = B.closest(x); t = q["t"][i]; f = np.cross(c[t[:, 1]] - c[t[:, 0]], c[t[:, 2]] - c[t[:, 0]]); f /= np.linalg.norm(f, axis=1, keepdims=True); at = np.einsum("nk,nkj->nj", b, c[t]); rel = ((x - at) * f).sum(1); l = along(h["x"], S)
            # inside the cuff a ray along the skin's normal meets cloth; poking skin has the cloth's outer side just behind it instead
            _, _, back = B.rays(x, -n); i2, _, fwd = B.rays(x, n); out = (l < .060) & (back < .012) & (i2 < 0); print("%-12s %-5s skin outside the cuff: %3d points, deepest %.1f mm%s" % (p, S, out.sum(), 1e3 * back[out].max() if out.any() else 0, ", %.0f..%.0f mm past the joint" % (1e3 * l[out].min(), 1e3 * l[out].max()) if out.any() else ""))
if __name__ == "__main__":
    a = sys.argv[1:]; kw = {k: v for k, v in (q[2:].split("=") for q in a if q.startswith("--"))}; a = [q for q in a if not q.startswith("--")]
    if a[0] == "trial": trial()
    if a[0] == "look": look(*a[1:5], clay=int(kw.get("clay", 0)), wire=float(kw.get("wire", 0)), hgt=float(kw.get("h", .25)), light=kw.get("light", "studio"), res=int(kw.get("res", 700)))
    if a[0] == "poke": poke(a[1])
