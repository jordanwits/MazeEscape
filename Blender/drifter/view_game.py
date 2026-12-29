"""game.pkl -> npz per colour group, for the clay viewer"""
import pickle, sys, numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__)); G = pickle.load(open(HERE + "/cache/game.pkl", "rb")); k = sys.argv[1] if len(sys.argv) > 1 else "x"
SET = dict(jacket=("jacket", "jacket.rim"), lining=("jacket.in", "hood.in", "hoodie.in", "jeans.in"), hoodie=("hoodie", "hoodie.rim", "hood", "hood.rim", "strings"), collar=("collar", "collar.rim", "collar.in"), jeans=("jeans", "jeans.rim"), boots=("boot", "sole", "under", "lace"), hat=("hat", "hat.tip", "cuff"), metal=("buttons",), skin=("head", "hand_l", "hand_r"), eyes=("eye",))
for n, names in SET.items():
    X, N, T, o = [], [], [], 0
    for p in G["parts"]:
        if p["name"] in names: X.append(p[k]); N.append(p["n" if k == "x" else "nt"]); T.append(p["t"] + o); o += len(p[k])
    np.savez(HERE + "/cache/g_%s.npz" % n, co=np.concatenate(X), nrm=np.concatenate(N), tris=np.concatenate(T))
