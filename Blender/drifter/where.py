"""prints where joints end up in a pose, to aim cameras:  where.py pose joint..."""
import sys, pickle, numpy as np, poses
G = pickle.load(open(poses.HERE + "/cache/game.pkl", "rb")); n, h0, R, P = poses.joints(G, sys.argv[1]); S = poses.skin(G, sys.argv[1]); A = np.array([R[q] for q in n]); t = np.array([P[q] - R[q] @ h0[q] for q in n]); p = G["parts"][0]; M = np.einsum("vb,bij->vij", p["W"], A); x = np.einsum("vij,vj->vi", M, p["xt"]) + p["W"] @ t; s = (S[0][0] - x)[0]
for j in sys.argv[2:]: print(sys.argv[1], j, np.round(P[j] + s, 3))
