"""The numbers Assets/Editor/TruckerModelSetup.cs wants, read from cache/game.pkl (and his grips): eyes, skull, soles, ragdoll radii. Unity's axes: x = -x, y = up, z = ahead.   python measure.py [pkl]"""
import os, sys, pickle, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); G = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else HERE + "/cache/game.pkl", "rb"))
N = [n.replace("mixamorig:", "") for n in G["names"]]; H = {n: np.array(G["heads"][q]) for n, q in zip(N, G["names"])}; P = G["parts"]; u = lambda v: "(%.4f, %.4f, %.4f)" % (-v[0] + 0., v[2], -v[1]); one = lambda *a: [p for p in P if p["name"] in a]
e = [p for p in P if p["name"].startswith("eye")]; c = np.mean([p["xt"].mean(0) for p in e], 0); f = min(p["xt"][:, 1].min() for p in e); print("eyesInBindPose", u((0, f, c[2])))
q = np.concatenate([p["xt"] for p in one("head", "cap", "hair_head", "hair_cap")]); q = q[q[:, 2] > H["Head"][2] + .07]; A = np.c_[2 * q, np.ones(len(q))]; s = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]; print("headCentre", u((0, s[1], s[2])), "headRadius %.3f" % np.sqrt(s[3] + (s[:3] ** 2).sum()))
lo = min(p["xt"][:, 2].min() for p in one("sole", "boot", "shoe")); print("ankleAboveSole %.3f" % (H["LeftFoot"][2] - lo), " soles at %.4f" % lo)
for what, a, b in (("upperArmRadius", "Arm", "ForeArm"), ("forearmRadius", "ForeArm", "Hand"), ("thighRadius", "UpLeg", "Leg"), ("shinRadius", "Leg", "Foot")):          # four of five points of the limb, clothes included, lie inside
    r = []
    for s in ("Left", "Right"):
        h, t = H[s + a], H[s + b]; L = np.linalg.norm(t - h); d = (t - h) / L
        for p in P:
            if p["name"].endswith((".in", ".rim")) or p["group"] == "Head": continue
            m = p["W"][:, N.index(s + a)] > .5; x = p["xt"][m] - h; k = x @ d / L; x = x[(k > .1) & (k < .9)]; r.append(np.linalg.norm(x - (x @ d)[:, None] * d, axis=1))
    print("%s %.3f" % (what, np.percentile(np.concatenate(r), 80)))
f = HERE + "/../../export/trucker/Trucker_holds.json"
if os.path.exists(f): J = json.load(open(f)); find = lambda o: [o["palmCenterGuess"]] if isinstance(o, dict) and "palmCenterGuess" in o else sum((find(v) for v in (o.values() if isinstance(o, dict) else o if isinstance(o, list) else ())), []); print("palmInHandGoal", find(J)[:2])
