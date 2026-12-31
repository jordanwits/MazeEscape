"""Her hair for the game: the cards of ../hair.py on the hair atlas, thinned out by what nobody would miss, and alpha that survives a hard cut.

    python hair_game.py tex      ../../textures/nurse/Hair_* -> game/part/hard_Hair_*.png (own windows only) and cache/hair_alpha.npy
    python hair_game.py pick     cache/hair_geo.pkl: which cards and triangles stay
hard.py takes the result into cache/hard.pkl. All of it is rigid on the head bone."""
import os, sys, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import numpy as np, cv2
from game_base import *
import hair as HR
from hard import rows, FIN
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); SRC = HERE + "/../../textures/nurse/"; OUT = SRC + "game/part/"; RES = 4096; cv2.setNumThreads(2)
BUDGET = 14000
# ---------------------------------------------------------------- windows on the atlas: x, y from the top, width, height
SLOTS = {}
def _slots():
    G, H = 14, 1100; x = 7
    for k in [a + str(i) for a in "DMS" for i in range(3)] + ["L0"]: w = 1000 if k == "L0" else 326; SLOTS[k] = (x, 7, w, H); x += w + G
    y = 7 + H + G; h = (H - G) // 2
    for n, k in enumerate(["H%d" % i for i in range(5)] + ["E%d" % i for i in range(3)]): SLOTS[k] = (7 + (n % 4) * (326 + G), y + (n // 4) * (h + G), 326, h)
    x = 7 + 4 * (326 + G)
    for i in range(6): SLOTS["W%d" % i] = (x, y, 286, H); x += 286 + G
    for i in range(6): SLOTS["F%d" % i] = (x, y, 136, H); x += 136 + G
_slots(); CAP = (7, 2 * 1100 + 7 + 2 * 14, 3570, RES - 7 - (2 * 1100 + 7 + 2 * 14))          # the cap lies left of the lashes' corner
def windows():
    """(own uv box on the sculpt's map, window on the atlas) of every slot and of the cap"""
    o = {k: ((x / 4096, 1 - (y + h) / 4096, (x + w) / 4096, 1 - y / 4096), SLOTS[k]) for k, (x, y, w, h) in HR.SLOT.items()}; u = np.load(FIN + "hair_cap.npz")["uv"].astype(float); lo, hi = u.min(0) - .003, u.max(0) + .003; o["cap"] = ((*lo, *hi), CAP); return o
def to_atlas(u, k, W):
    (a, b, c, d), (x, y, w, h) = W[k]; q = (u - (a, b)) / (c - a, d - b); return np.stack([(x + q[..., 0] * w) / RES, 1 - (y + (1 - q[..., 1]) * h) / RES], -1)

# ---------------------------------------------------------------- the maps
WIDER = dict(D=1.06, M=1.08, S=1.15, H=1.15, E=1.12, W=1.30, F=1.90)          # how much more a hard cut keeps than the soft edges would cover: single hairs must be wider or they are gone two steps back
def tex():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); C = np.zeros((RES, RES, 4), np.float32); N = np.zeros((RES, RES, 3), np.float32); N[..., 2] = 1; M = np.zeros((RES, RES, 4), np.float32); K = np.zeros((RES, RES), np.uint8); W = windows()
    for src, keys in (("Hair_Cards", list(SLOTS)), ("Hair_Cap", ["cap"])):
        c, n, m = (cv2.imread(SRC + src + "_%s.png" % k, -1) for k in ("BaseColor", "Normal", "MOS"))
        for k in keys:
            (a, b, e, d), (x, y, w, h) = W[k]; X0, X1, Y0, Y1 = int(round(a * 4096)), int(round(e * 4096)), int(round((1 - d) * 4096)), int(round((1 - b) * 4096)); cut = lambda q: cv2.resize(q[max(Y0, 0):Y1, max(X0, 0):X1].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) / 255; o, nn, mm = cut(c), cut(n) * 2 - 1, cut(m); nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-6); al = o[..., 3]
            if k == "cap": g = cv2.GaussianBlur(al, (0, 0), .8); al = np.clip(.5 + (g - .5) * 1.8, 0, 1)
            elif k[0] != "L":
                g = cv2.GaussianBlur(al, (0, 0), sigmaX=1.3 if k[0] != "F" else 1.8, sigmaY=2.2); want = min(al.mean() * WIDER[k[0]], .97); th = np.quantile(g, 1 - want); al = np.clip(.5 + (g - th) * .5 / max(min(th, 1 - th), .12), 0, 1); al[[0, -1]] = 0; print("  %s covers %.3f, cut %.3f" % (k, o[..., 3].mean(), (al > .5).mean()))
            o[..., 3] = al; p = 7; s = (slice(y - p, y + h + p), slice(x - p, x + w + p)); f = lambda q: np.pad(q, ((p, p), (p, p), (0, 0)), mode="edge")
            C[s], N[s], M[s] = f(o), f(nn), f(mm); K[s] = 1
            if k[0] != "L": z = C[s]; z[:p, :, 3] = z[-p:, :, 3] = z[:, :p, 3] = z[:, -p:, 3] = 0
        print("  %s %.1fs" % (src, time.time() - t0), flush=True)
    own = np.zeros((RES, RES), bool); own[3:RES - 3, 3:RES - 3] = True; own[RES - 492 - 3:, 3604 - 3:] = False
    _, l = cv2.distanceTransformWithLabels(1 - K, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); yy, xx = np.nonzero(K); i = np.zeros(l.max() + 1, np.int64); i[l[yy, xx]] = np.arange(len(yy)); h = own & (K == 0); i = i[l[h]]; C[h] = C[yy[i], xx[i]]; C[h, 3] = 0; N[h], M[h] = N[yy[i], xx[i]], M[yy[i], xx[i]]
    q8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); own8 = own[..., None]; w = lambda k, a: cv2.imwrite(OUT + "hard_Hair_%s.png" % k, a, [cv2.IMWRITE_PNG_COMPRESSION, 3]); w("BaseColor", q8(C) * own8); w("Normal", q8(N * .5 + .5) * own8); w("MetallicOcclusionSmoothness", q8(M) * own8); w("mask", own * np.uint8(255)); np.save(HERE + "/cache/hair_alpha.npy", q8(C[..., 3])); print("hair maps %.1fs" % (time.time() - t0))

# ---------------------------------------------------------------- what stays
def blocks(name, tol):
    """every card or lock as a grid; as few rows as its bend allows"""
    d = np.load(FIN + "hair_%s.npz" % name); co, n, uv, t = (d[k].astype(np.float64 if k != "tris" else np.int64) for k in ("co", "nrm", "uv", "tris")); from scipy.sparse.csgraph import connected_components; lab = connected_components(adjacency(t, len(co)), directed=False)[1]; o = []
    for v in np.split(np.arange(len(co)), np.nonzero(np.diff(lab))[0] + 1):
        tt = t[(t[:, 0] >= v[0]) & (t[:, 0] <= v[-1])] - v[0]; c = int(np.ptp(tt[0])); r = len(v) // c; assert r * c == len(v) and len(tt) == 2 * (r - 1) * (c - 1), (name, r, c, len(v), len(tt)); g = [q[v].reshape(r, c, -1) for q in (co, n, uv)]; i = rows(g[0], tol[c > 4]); g = [q[i] for q in g]; r = len(i); j = np.arange(r * c).reshape(r, c); a, b, dd, e = (q.ravel() for q in (j[:-1, :-1], j[:-1, 1:], j[1:, 1:], j[1:, :-1])); f = np.concatenate([np.c_[a, b, e], np.c_[b, dd, e]]); x = g[0].reshape(-1, 3); m = g[1].reshape(-1, 3)
        if (np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]) * m[f[:, 0]]).sum() < 0: f = f[:, [0, 2, 1]]
        u = g[2].reshape(-1, 2); q = u.mean(0) * 4096; k = next(k for k, (X, Y, w, h) in HR.SLOT.items() if X <= q[0] <= X + w and Y <= 4096 - q[1] <= Y + h); o.append(dict(x=x, n=m, u=u, t=f, slot=k, wide=c > 4, of=name))
    return o
def directions():
    o = []
    for e, k in ((-.30, 12), (.05, 24), (.45, 16), (.95, 8)): o += [np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]) for a in np.arange(k) * 2 * np.pi / k + e]
    return np.array(o)
def look(X, T, own, uv, alpha, step=.0016, deep=9):
    """from all sides: which triangles are seen, and what would be lost if a card were gone. own: card of a triangle, -1 skin"""
    B = kit.BVH(X, T); seen = np.zeros(len(T)); loss = np.zeros(own.max() + 1); mid = np.array([0, -.03, 1.77]); R = .19; g = np.arange(-R, R, step)
    for d in -directions():
        r = unit(np.cross(d, (0, 0, 1))); u = np.cross(r, d); U, V = np.meshgrid(g, g); O_ = mid + U.reshape(-1, 1) * r + V.reshape(-1, 1) * u - d; n = len(O_); ray = np.arange(n); first = np.full(n, -2); s0 = np.zeros(n); t = np.zeros(n)
        for _ in range(deep):
            if not len(ray): break
            f, b, s = B.rays(O_[ray] + d * t[ray, None], np.repeat(d[None], len(ray), 0), 0, 3.); h = f >= 0; gone = ray[~h]; m = first[gone] >= 0; np.add.at(loss, first[gone[m]], 1.5)          # nothing behind it: part of the outline
            ray, f, b, s = ray[h], f[h], b[h], s[h]; z = t[ray] + s; t[ray] = z + 2e-5; q = np.einsum("nk,nkc->nc", b, uv[f]); solid = own[f] < 0; solid |= alpha[np.clip(((1 - q[:, 1]) * RES).astype(int), 0, RES - 1), np.clip((q[:, 0] * RES).astype(int), 0, RES - 1)] > 127; o = own[f]; a = solid & (first[ray] == -2); np.add.at(seen, f[a], 1); done = a & (o < 0); s0[ray[a]] = z[a]; first[ray[a]] = o[a]; e = solid & ~a & (o != first[ray]); w = np.where(o[e] < 0, 1.2, .05 + .6 * np.clip((z[e] - s0[ray[e]]) / .006, 0, 1)); np.add.at(loss, first[ray[e]], w); ray = ray[~(done | e)]
    return seen, loss
def pick():
    t0 = time.time(); alpha = np.load(HERE + "/cache/hair_alpha.npy"); W = windows(); C = blocks("bun", (.0004, .0005)) + blocks("cards", (.00035, .00035)); d = np.load(FIN + "hair_cap.npz"); cap = dict(x=d["co"].astype(float), n=d["nrm"].astype(float), u=d["uv"].astype(float), t=d["tris"].astype(np.int64), slot="cap", wide=True, of="cap"); C.append(cap)
    for c in C: c["a"] = to_atlas(c["u"], c["slot"], W)
    h = np.load(FIN + "head_skin.npz"); hx, ht = h["co"].astype(float), h["tris"]; ht = ht[hx[ht][:, :, 2].min(1) > 1.55]; print("%d cards and locks, %d triangles after taking rows out (%d in the sculpt) %.1fs" % (len(C) - 1, sum(len(c["t"]) for c in C), 19550, time.time() - t0), flush=True)
    def scene():
        o = np.cumsum([0] + [len(c["x"]) for c in C]); X = np.concatenate([c["x"] for c in C] + [hx]); T = np.concatenate([c["t"] + k for c, k in zip(C, o)] + [ht + o[-1]]); own = np.concatenate([np.full(len(c["t"]), i) for i, c in enumerate(C)] + [np.full(len(ht), -1)]); uv = np.concatenate([c["a"][c["t"]] for c in C] + [np.zeros((len(ht), 3, 2))]); return X, T, own, uv
    for r in range(4):
        X, T, own, uv = scene(); seen, loss = look(X, T, own, uv, alpha, .0022 if r < 3 else .0014); n = np.array([len(c["t"]) for c in C]); k = 0
        for c in C:          # triangles of the closed pieces that nothing can see, with one row of neighbours kept
            m = len(c["t"])
            if c["wide"]: v = np.zeros(len(c["x"]), bool); v[c["t"][seen[k:k + m] > 0]] = True; c["keep"] = v[c["t"]].any(1)
            else: c["keep"] = np.ones(m, bool)
            k += m
        n2 = np.array([c["keep"].sum() for c in C]); over = n2.sum() - BUDGET; val = loss / np.maximum(n2, 1); val[[i for i, c in enumerate(C) if c["wide"]]] = 1e9; g = 0; drop = []
        for i in np.argsort(val):
            if g >= over * (.4, .6, 1., 1.)[r] or val[i] > 1e8: break
            g += n2[i]; drop.append(i)
        print("  round %d: %d triangles, %d hidden ones out, %d cards dropped (%s), the last one's worth %.1f, median %.1f  %.1fs" % (r, n.sum(), (n - n2).sum(), len(drop), "".join(sorted(C[i]["slot"][0] for i in drop)), val[drop[-1]] if drop else 0, np.median(val[val < 1e8]), time.time() - t0), flush=True)
        for c in C: c["t"] = c["t"][c["keep"]]
        C = [c for i, c in enumerate(C) if i not in set(drop)]
    for c in C: u, i = np.unique(c["t"], return_inverse=True); c["t"] = i.reshape(-1, 3); [c.__setitem__(k, c[k][u]) for k in ("x", "n", "u", "a")]; c.pop("keep")
    pickle.dump(C, open(HERE + "/cache/hair_geo.pkl", "wb")); print("hair: %d triangles in %d pieces, cap %d, bun %d, cards %d" % (sum(len(c["t"]) for c in C), len(C), *(sum(len(c["t"]) for c in C if c["of"] == k) for k in ("cap", "bun", "cards"))))
def parts(PA, PT):
    """hair and hair_cap in the contract's format"""
    C = pickle.load(open(HERE + "/cache/hair_geo.pkl", "rb")); out = []
    for name, L in (("hair_cap", [c for c in C if c["of"] == "cap"]), ("hair", [c for c in C if c["of"] != "cap"])):
        o = np.cumsum([0] + [len(c["x"]) for c in L]); x, n = (np.concatenate([c[k] for c in L]) for k in "xn"); n = unit(n); t = np.concatenate([c["t"] + k for c, k in zip(L, o)]); a = np.concatenate([c["a"][c["t"]] for c in L]); f = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1) > 1e-10; t, a = t[f], a[f]; u, i = np.unique(t, return_inverse=True); t = i.reshape(-1, 3); x, n = x[u], n[u]; W = np.zeros((len(x), len(NAMES))); W[:, IX["Head"]] = 1; xt, nt = to_t(x, n, W, PA, PT); out.append(dict(name=name, group="Head", mat="hair", x=x, n=n, W=W, t=t, auv=a, xt=xt, nt=nt))
    return out
if __name__ == "__main__":
    for k in sys.argv[1:]: dict(tex=tex, pick=pick)[k]()
