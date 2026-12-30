"""Do teeth or gums come through the lips or the cheeks in any mix of the mouth shapes?  check_mouth.py
Measures how deep points of the skin and of the lining sit inside the sculpted teeth and gums."""
import sys, pickle, numpy as np
import mouth as M
from tailor import *
G = pickle.load(open(os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl", "rb")); h = next(p for p in G["parts"] if p["name"] == "head"); a, b = np.load(HERE + "/cache/hi_teeth.npz"), np.load(HERE + "/cache/hi_gums.npz"); low = [k for r in M.LOWER for k in r]; lo = np.isin(a["piece"], low); inn = h["v_in"] > .5; near = np.linalg.norm(h["x"] - (0, -.125, 1.655), axis=1) < .075; red = near & ~inn & (h["x"][:, 1] < -.10)
MIX = [dict(), dict(Open=1), dict(Wide=1), dict(Round=1), dict(Press=1), dict(Teeth=1), dict(Open=.5, Wide=1), dict(Open=.5, Round=1), dict(Open=1, Round=1), dict(Open=1, Wide=1), dict(Open=.4, Teeth=1), dict(Wide=1, Teeth=1), dict(Round=1, Teeth=1), dict(Press=1, Wide=.5), dict(Press=1, Round=.5)]
bad = 0
for m in MIX:
    q = M.posed_with(G, m); p = next(p for p in q["parts"] if p["name"] == "head"); turn = sum(v * M.TURN["Mouth_" + k] for k, v in m.items()); parts = []
    for d, sel in ((a, ~lo), (a, lo), (b, b["jaw"] > 0), (b, b["jaw"] < 0)):
        x = d["co"]; x = x if sel is lo is None else x; t = d["tris"][sel]; u, i = np.unique(t, return_inverse=True); down = (sel is lo) or (d is b and (b["jaw"][sel][0] < 0)); y = x[u]; y = M.jaw(y, turn) if down else y; parts.append((y, i.reshape(-1, 3)))
    worst = np.full(len(p["x"]), 1.)
    for y, t in parts:          # signed distance to every piece: negative inside
        B = kit.BVH(y, t); n = kit.vertex_normals(y, t); f, w, d = B.closest(p["x"][near]); c = np.einsum("nk,nkj->nj", w, y[t[f]]); nn = np.einsum("nk,nkj->nj", w, n[t[f]]); s = np.where(((p["x"][near] - c) * nn).sum(1) < 0, -d, d); s = np.where(np.abs(s) > .006, .006, s); worst[near] = np.minimum(worst[near], s)
    o, l = worst[red], worst[near & inn]; k = np.argmin(o); print("%-22s skin: closest %.1f mm, %d points inside   lining: deepest %.1f mm, %d points inside" % (", ".join("%s %.1f" % q for q in m.items()) or "closed", 1e3 * o.min(), (o < -.0002).sum(), 1e3 * l.min(), (l < -.0005).sum()), "" if o.min() > 0 else "at %s" % h["x"][red][k].round(4)); bad += (o < -.0002).sum()
print("CHECK mouth: %d skin points inside teeth or gums over %d mixes" % (bad, len(MIX)))
