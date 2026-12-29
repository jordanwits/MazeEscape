import pickle, numpy as np, poses, fit, sys
G = pickle.load(open("cache/game.pkl", "rb")); P = {}
for i, p in enumerate(G["parts"]): P.setdefault(p["name"], []).append(i)
J = [G["parts"][i] for i in P["jacket"]]; 
for pose in sys.argv[1:]:
    S = poses.skin(G, pose); inn = [(np.concatenate([S[i][0] for i in P[n]]), np.concatenate([G["parts"][i]["t"] + o for i, o in zip(P[n], np.cumsum([0] + [len(G["parts"][i]["x"]) for i in P[n]]))]).astype(np.int32)) for n in ("jeans", "hoodie")]
    for i in P["jacket"]:
        q = S[i][0]; a = G["parts"][i]["x"]
        for nm, (x, t) in zip(("jeans", "hoodie"), inn):
            s = fit.inside(q, x, t)[0]; b = s < -.002
            if b.any(): c = a[b]; lab = np.where(c[:, 1] < -.05, "front", np.where(c[:, 1] > .08, "back", "side")); print(pose, G["parts"][i]["group"], "in", nm, b.sum(), {k: (int((lab == k).sum()), "z %.2f-%.2f" % (c[lab == k][:, 2].min(), c[lab == k][:, 2].max()), "deepest %.0f mm" % (-1e3 * s[b][lab == k].min())) for k in np.unique(lab)})
