"""Looks at the light hands (hands_game.py) in poses, with the sculpt's own shirt cuffs, watch and ring on them as a stand-in, and measures whether skin comes through them.
   python hands_check.py trial                                     the stand-in, into the scratch folder (after hands_game.py mesh)
   python hands_check.py look tag poses L|R views [clay] [wire]    views seen from the hand: b back, p palm, t thumb side, i little finger's side, f finger tips, and two between: bt, pt
   python hands_check.py poke poses                                how far skin stands outside cuff, watch or ring, in mm"""
import os, sys, pickle
os.environ.setdefault("OMP_NUM_THREADS", "2")
GAME = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [GAME, GAME + "/..", GAME + "/../kit"]
SCR = "C:/Users/jorda/AppData/Local/Temp/claude/s/251726149177/scratchpad"; TRIAL = SCR + "/hands_game/game.pkl"; TEX = SCR + "/hands_game/tex"; os.environ["SUIT_PKL"] = TRIAL
SHIM = SCR + "/hands_game/shim"; EXTRA = SCR + "/hands_game/extra.pkl"          # show.py with the poses of extra(); it also wanted brows.py, which was not in this folder on 31 Dec
def extra():
    """poses for the hands alone: hfist = all joints bent about his own hinges, hbar and htorch = the nurse's finished grips turn by turn (his own are solved later), hopen = fingers stretched and spread; hback and hfront = the hand bent 45 degrees back and forward at the wrist, hside = 25 degrees towards the little finger"""
    import poses; from game_base import t_pose, rot, unit; P = t_pose().heads; g = pickle.load(open(GAME + "/../../nurse/game/cache/grips.pkl", "rb")); E = {}; base = poses.HAND["reach"]; base = dict(base, LeftArm=poses.rot(poses.Z, -60), RightArm=poses.rot(poses.Z, 60), LeftForeArm=np.eye(3), RightForeArm=np.eye(3)); F = {}; O = {}
    for S, k in (("Left", 1), ("Right", -1)):
        for f, c, o in (("Index", (68, 86, 46), 9), ("Middle", (72, 90, 48), 2), ("Ring", (76, 90, 48), -6), ("Pinky", (80, 84, 44), -14)):
            d = unit(P["mixamorig:%sHand%s2" % (S, f)] - P["mixamorig:%sHand%s1" % (S, f)]); h = unit(np.cross(d, (0, 0, -1.)))
            for j in (1, 2, 3): F["%sHand%s%d" % (S, f, j)] = rot(h, c[j - 1]); O["%sHand%s%d" % (S, f, j)] = rot(h, (-12, -10, -12)[j - 1]) @ (rot((0, 0, 1), -k * o) if j == 1 else np.eye(3))
        q = poses.fist(S, k); F.update({n: q[n] for n in q if "Thumb" in n})
    M = np.diag([-1., 1, 1]); both = lambda o: dict(o, **{n.replace("Right", "Left"): M @ r @ M for n, r in o.items()}); turn = lambda ax, a: dict(base, **{S + "Hand": rot(ax, k * a) for S, k in (("Left", 1), ("Right", -1))}); return dict(hback=turn((0, 1, 0), -45), hfront=turn((0, 1, 0), 45), hside=turn((0, 0, 1), 25), hfist=dict(base, **F), hopen=dict(base, **O), hbar=dict(base, **both(g["bar"]["own"])), htorch=dict(base, **both(g["torch"]["own"])))
import numpy as np
SHOW = """import sys, types, pickle
G = %r; sys.path.insert(0, G)
try: import brows
except ImportError: m = types.ModuleType("brows"); m.tense = lambda g, a: g; sys.modules["brows"] = m
import poses; poses.HAND.update(pickle.load(open(%r, "rb")))
__file__ = G + "/show.py"; exec(compile(open(__file__, encoding="utf8").read(), __file__, "exec"))
"""
def trial():
    """hands.pkl with the sculpt's cuffs, watch and ring and two specks for boots, and the baked maps if there are any"""
    import cv2; os.makedirs(SHIM, exist_ok=True); os.makedirs(TEX, exist_ok=True)
    for k in ("BaseColor", "Normal", "MetallicOcclusionSmoothness"):
        q = GAME + "/../../textures/businessman/game/part/hands_Skin_%s.png" % k
        if os.path.exists(q): cv2.imwrite(TEX + "/Businessman_Skin_%s.png" % k, cv2.imread(q, -1))
    from game_base import a_pose, t_pose, to_t, skeleton, IX, NAMES, unit; import kit; from wrist import along, cuff_weights
    PA, PT = a_pose(), t_pose(); G = pickle.load(open(GAME + "/cache/hands.pkl", "rb")); d = np.load(GAME + "/../cache/final/shirt_cloth.npz"); X, N, T = d["co"].astype(float), d["nrm"].astype(float), d["tris"]
    for s, S in (("l", "Left"), ("r", "Right")):
        a, b = PA.heads["mixamorig:%sForeArm" % S], PA.heads["mixamorig:%sHand" % S]; f = unit(b - a); q = X - b; al = q @ f; ok = (al > -.13) & (al < .07) & (np.linalg.norm(q - al[:, None] * f, axis=1) < .09); t = T[ok[T].all(1)]; i, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); x, n = X[i], N[i]; W = cuff_weights(x, S); xt, nt = to_t(x, n, W, PA, PT)
        G.append(dict(name="sleeve_" + s, group="Arms", mat="cloth", x=x, n=n, W=W, t=t, xt=xt, nt=nt, auv=np.zeros((len(t), 3, 2))))
    for f in ("watch_strap", "watch_case", "ring_gold"):
        d = np.load(GAME + "/../cache/final/%s.npz" % f); x, n, t = d["co"].astype(float), d["nrm"].astype(float), d["tris"]; W = cuff_weights(x, "Left")
        if f == "watch_case": W[:] = W[np.argmin(np.linalg.norm(x - x.mean(0), axis=1))]
        if f == "ring_gold": W[:] = 0; W[:, IX["LeftHandRing1"]] = 1
        xt, nt = to_t(x, n, W, PA, PT); G.append(dict(name=f, group="Arms", mat="cloth", x=x, n=n, W=W, t=t, xt=xt, nt=nt, auv=np.zeros((len(t), 3, 2))))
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
        os.environ["SUIT_CPU"] = os.environ.get("SUIT_CPU", ""); view.run(dict(out=SCR + "/r", tex=TEX, pose=p, samples=24, clay=clay, denoise=1, pkl=TRIAL, term=1., term2=0., wire=wire, cams=C), SCR + "/hands_game/%s.json" % tag)
    subprocess.run([sys.executable, GAME + "/sheet.py", SCR + "/r/%s.png" % tag, str(res)] + files)
def poke(poses_, step=.0012):
    """a hand's surface, sampled every 1.2 mm, against what it wears: a sample is outside when a ray inwards meets the OUTER side of a cover within 5 mm and no cover lies further out"""
    import poses, kit; from wrist import along; poses.HAND.update(pickle.load(open(EXTRA, "rb"))); G = pickle.load(open(TRIAL, "rb")); P = G["parts"]; nm = [p["name"] for p in P]; ON = dict(Left=("sleeve_l", "watch_strap", "watch_case", "ring_gold"), Right=("sleeve_r",))
    for p in poses_.split(","):
        Q = poses.skin(G, p); say = []
        for k, S in ((0, "Left"), (1, "Right")):
            x, n = Q[k]; t = P[k]["t"]; m = 6; b = np.array([(i, j, m - i - j) for i in range(m + 1) for j in range(m + 1 - i)]) / m; q = (along(P[k]["x"], S)[t] < .034).all(1) | (P[k]["W"][t].sum(1)[:, [list(G["names"]).index("mixamorig:%sHandRing%d" % (S, j)) for j in (1, 2, 3)]].sum(1) > 2); X = np.einsum("bk,tkj->tbj", b, x[t[q]]).reshape(-1, 3); N = np.einsum("bk,tkj->tbj", b, n[t[q]]).reshape(-1, 3); N /= np.linalg.norm(N, axis=1, keepdims=True)
            for w in ON[S]:
                c, cn = Q[nm.index(w)]; T = P[nm.index(w)]["t"]; B = kit.BVH(c, T); i, _, back = B.rays(X, -N); o, _, fwd = B.rays(X, N); f = np.cross(c[T[:, 1]] - c[T[:, 0]], c[T[:, 2]] - c[T[:, 0]]); f *= np.sign((f * cn[T].sum(1)).sum(1))[:, None]; out = (i >= 0) & (back < .005) & ((f[np.maximum(i, 0)] * N).sum(1) > 0) & ~((o >= 0) & (fwd < .006)); near = fwd[(o >= 0) & (fwd < .01)]; say.append("%s %s%d samples out, deepest %.1f; clear %.1f" % (w, "" if not out.any() else "!! ", out.sum(), 1e3 * back[out].max() if out.any() else 0, 1e3 * near.min() if len(near) else -1))
        print("%-10s" % p, " | ".join(say))
if __name__ == "__main__":
    a = sys.argv[1:]; kw = {k: v for k, v in (q[2:].split("=") for q in a if q.startswith("--"))}; a = [q for q in a if not q.startswith("--")]
    if a[0] == "trial": trial()
    if a[0] == "look": look(*a[1:5], clay=int(kw.get("clay", 0)), wire=float(kw.get("wire", 0)), hgt=float(kw.get("h", .25)), light=kw.get("light", "studio"), res=int(kw.get("res", 700)))
    if a[0] == "poke": poke(a[1])
