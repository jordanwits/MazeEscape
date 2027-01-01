"""check_poke.py for the clothes: only pairs with a garment in them, without the hair, and a look for holes.
python garments_check.py [poses] [--pkl=...] [--least=.3] [--holes=1]"""
import sys, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import numpy as np, kit, poses, check_poke as CP
MINE = ("jacket", "sleeve_l", "sleeve_r", "hanky", "shirt", "collar", "cuff_l", "cuff_r", "tie", "trousers", "sock"); unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def holes(G, k, step=.006):
    """a ray whose first face shows its back (the game does not draw it) and that meets no face from the front within 2 cm behind it looks into a hole; cm2 as seen from one side on average, and where"""
    S = poses.skin(G, k); P = G["parts"]; keep = [i for i, p in enumerate(P) if p["mat"] != "hair"]; o = np.cumsum([0] + [len(S[i][0]) for i in keep]); X = np.concatenate([S[i][0] for i in keep]); T = np.concatenate([P[i]["t"] + a for i, a in zip(keep, o)]).astype(np.int32); nm = np.concatenate([[i] * len(P[i]["t"]) for i in keep]); b = kit.BVH(X, T); N = unit(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])); c = (X.min(0) + X.max(0)) / 2; r = np.linalg.norm(np.ptp(X, 0)) / 2; g = np.arange(-r, r, step); Q = []
    for e in (.05, .5, -.4, -.8):
        for a in np.arange(12) * 2 * np.pi / 12 + e: d = np.array([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)]); u = np.array([np.cos(a), np.sin(a), 0]); v = np.cross(u, d); U, V = np.meshgrid(g, g); O = c + U.reshape(-1, 1) * u + V.reshape(-1, 1) * v - 3 * d; D = np.repeat(d[None], len(O), 0); f, _, s = b.rays(O, D, 0, 6.); h = (f >= 0) & ((N[np.maximum(f, 0)] @ d) > .05); O, f, D = O[h] + d * (s[h, None] + 1e-5), f[h], D[h]; f2, _, _ = b.rays(O, D, 0, .02); bad = (f2 < 0) | ((N[np.maximum(f2, 0)] @ d) > 0); Q.append(np.c_[O[bad], nm[f[bad]]])
    Q = np.concatenate(Q); n = [P[int(i)]["name"] for i in Q[:, 3]]; out = []
    for m in sorted(set(n)): q = Q[[a == m for a in n], :3]; j = np.unique(np.round(q / .05).astype(int), axis=0, return_counts=True); w = j[0][np.argmax(j[1])] * .05; out.append((len(q) * step ** 2 * 1e4 / 48, m, w.round(2)))
    return sorted(out, key=lambda q: -q[0])
if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if q[:2] != "--"]; kw = dict(q[2:].split("=") for q in sys.argv[1:] if q[:2] == "--"); G = pickle.load(open(kw.get("pkl", HERE + "/cache/game_garments.pkl"), "rb")); tot = 0
    H = dict(G, parts=[p for p in G["parts"] if p["mat"] != "hair" and p["name"][:3] not in ("eye", "ton", "tee", "gum", "las")])
    for k in a or ["idle", "walk", "walk3", "run", "run3", "crouch", "sneak", "side", "swing", "swing3", "carry", "reach", "stand"]:
        if "holes" in kw: print("%-7s holes " % k + "  ".join("%s %.1f cm2 (%.2f %.2f %.2f)" % (n, q, *w) for q, n, w in holes(G, k) if q > .05), flush=True); continue
        r = [q for q in CP.pose(H, k, float(kw.get("least", .3))) if any(n.split(".")[0] in MINE for n in q[1])]; tot += sum(q[0] for q in r); print("%-7s %5.1f cm2 " % (k, sum(q[0] for q in r)) + "  ".join("%s>%s %.1f (%.2f %.2f %.2f)" % (*q[1], q[0], *q[2]) for q in r[:12]), flush=True)
    if "holes" not in kw: print("ALL %.1f cm2" % tot)
