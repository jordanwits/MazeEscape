"""His beard, moustache and hair for the game: the cards and under-layers of ../hair.py on one hair atlas, thinned out by what nobody would miss, and alpha that survives a hard cut.

    python hair_game.py tex      ../../textures/trucker/Hair_* -> game/part/hair_Hair_*.png (own rectangle only) and cache/hair_alpha.npy (alpha at 2048, as the game loads it)
    python hair_game.py pick     cache/hair_geo.pkl: which cards, rows and triangles stay
    python hair_game.py parts    cache/hair.pkl: hair_under, hair_beard, hair_head in the contract's format, without mouth shapes (jaw.py adds them)
    python hair_game.py show     puts the light hair beside the other sculpted parts in the scratch folder, for shot.py --pose=A --cut=1 --final=<S>/hair/final --tex=<S>/hair/tex   (tex at 2048; show=<size> smaller ones: what the card reads from far away)
All of it is rigid on the head bone. Model: ../../nurse/game/hair_game.py"""
import os, sys, pickle, time, shutil
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import numpy as np, cv2
from scipy.sparse.csgraph import connected_components
from game_base import *
import hair as HR, jaw as JW
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); FIN = HERE + "/../cache/final/"; SRC = HERE + "/../../textures/trucker/"; OUT = SRC + "game/part/"; RES = 4096; cv2.setNumThreads(2)
S = os.environ.get("TRUCKER_SCRATCH", "C:/Users/jorda/AppData/Local/Temp/claude/s/285626338292/scratchpad") + "/hair"
BUDGET = 15000; PARTS = ("hair_under", "hair_beard", "hair_head")

# ---------------------------------------------------------------- windows on the atlas: x, y from the top, width, height
SLOTS, UNDER = {}, {}
def _slots():
    G, H = 14, 1000
    for n, k in enumerate([a + str(i) for a in "DMSP" for i in range(3)]): SLOTS[k] = (7 + n * (326 + G), 7, 326, H)
    x, y = 7, 7 + H + G
    for k, n, w in (("W", 6, 256), ("Q", 4, 256), ("F", 4, 128)):
        for i in range(n): SLOTS[k + str(i)] = (x, y, w, H); x += w + G
    for i in range(3): SLOTS["U%d" % i] = (x + i * (257 + G), y, 257, 493)
    for i in range(6): SLOTS["H%d" % i] = (x + (i % 3) * (257 + G), y + 507 + (i // 3) * 253, 257, 239)
    y += H + G; UNDER["beard"] = (7, y, 4082, 1040); y += 1040 + G; UNDER.update(nape=(7, y, 2400, 1000), mouth1=(2421, y, 827, 493), mouth2=(3262, y, 827, 493), side1=(2421, y + 507, 576, 493), side2=(3011, y + 507, 576, 493))          # right of the last one lies the lashes' corner
_slots()
def windows():
    """(own uv box on the sculpt's map, window on the atlas) of every slot and under-layer"""
    f = lambda q: (q[0] / 4096, 1 - (q[1] + q[3]) / 4096, (q[0] + q[2]) / 4096, 1 - q[1] / 4096); return {**{k: (f(q), SLOTS[k]) for k, q in HR.SLOT.items()}, **{k: (f(q), UNDER[k]) for k, q in HR.UNDER.items()}}
def to_atlas(u, k, W):
    (a, b, c, d), (x, y, w, h) = W[k]; q = (u - (a, b)) / (c - a, d - b); return np.stack([(x + q[..., 0] * w) / RES, 1 - (y + (1 - q[..., 1]) * h) / RES], -1)

# ---------------------------------------------------------------- the maps
WIDER = dict(D=1.06, M=1.10, S=1.45, P=1.05, W=1.25, F=2.2, Q=1.20, U=1.08, H=1.45)          # how much more a hard cut keeps than the soft edges would cover: single hairs must be wider or they are gone two steps back
def tex():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); C = np.zeros((RES, RES, 4), np.float32); N = np.zeros((RES, RES, 3), np.float32); N[..., 2] = 1; M = np.zeros((RES, RES, 4), np.float32); K = np.zeros((RES, RES), np.uint8); W = windows()
    for src, keys in (("Hair_Cards", list(SLOTS)), ("Hair_Under", list(UNDER))):
        c, n, m = (cv2.imread(SRC + src + "_%s.png" % k, -1) for k in ("BaseColor", "Normal", "MOS"))
        for k in keys:
            (a, b, e, d), (x, y, w, h) = W[k]; X0, X1, Y0, Y1 = int(round(a * 4096)), int(round(e * 4096)), int(round((1 - d) * 4096)), int(round((1 - b) * 4096)); cut = lambda q: cv2.resize(q[max(Y0, 0):Y1, max(X0, 0):X1].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA if w <= X1 - X0 else cv2.INTER_LINEAR) / 255; o, nn, mm = cut(c), cut(n) * 2 - 1, cut(m); nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-6); al = o[..., 3]
            if k in UNDER: g = cv2.GaussianBlur(al, (0, 0), 1.2); al = np.clip(.5 + (g - .42) * 1.8, 0, 1)
            else: g = cv2.GaussianBlur(al, (0, 0), sigmaX=1.3 if k[0] not in "FSH" else 1.7, sigmaY=2.2); want = min(al.mean() * WIDER[k[0]], .97); th = np.quantile(g, 1 - want); al = np.clip(.5 + (g - th) * .5 / max(min(th, 1 - th), .12), 0, 1); al[[0, -1]] = 0
            two = cv2.resize(al, (w // 2, h // 2), interpolation=cv2.INTER_AREA); print("  %-6s covers %.3f, cut %.3f, at 2048 %.3f" % (k, o[..., 3].mean(), (al > .5).mean(), (two > .5).mean()))
            o[..., 3] = al; p = 7; s = (slice(y - p, y + h + p), slice(x - p, x + w + p)); f = lambda q: np.pad(q, ((p, p), (p, p), (0, 0)), mode="edge"); C[s], N[s], M[s] = f(o), f(nn), f(mm); K[s] = 1
            if k in SLOTS: z = C[s]; z[:p, :, 3] = z[-p:, :, 3] = z[:, :p, 3] = z[:, -p:, 3] = 0
        print("  %s %.1fs" % (src, time.time() - t0), flush=True)
    own = np.zeros((RES, RES), bool); own[3:RES - 3, 3:RES - 3] = True; own[RES - 492 - 3:, 3604 - 3:] = False          # the lashes' corner (.88,0,1,.12) is the head's
    _, l = cv2.distanceTransformWithLabels(1 - K, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); yy, xx = np.nonzero(K); i = np.zeros(l.max() + 1, np.int64); i[l[yy, xx]] = np.arange(len(yy)); h = own & (K == 0); i = i[l[h]]; C[h] = C[yy[i], xx[i]]; C[h, 3] = 0; N[h], M[h] = N[yy[i], xx[i]], M[yy[i], xx[i]]
    q8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); own8 = own[..., None]; w = lambda k, a: cv2.imwrite(OUT + "hair_Hair_%s.png" % k, a, [cv2.IMWRITE_PNG_COMPRESSION, 3]); w("BaseColor", q8(C) * own8); w("Normal", q8(N * .5 + .5) * own8); w("MetallicOcclusionSmoothness", q8(M) * own8); w("mask", own * np.uint8(255)); np.save(HERE + "/cache/hair_alpha.npy", cv2.resize(q8(C[..., 3]), (2048, 2048), interpolation=cv2.INTER_AREA)); print("hair maps %.1fs" % (time.time() - t0))

# ---------------------------------------------------------------- what stays
def rows(P, tol):
    """as few rows as possible, none of the dropped ones further than tol from the straight line between those kept"""
    n = len(P); got = [0, n - 1]
    while len(got) < n:
        w, at = 0, None
        for a, b in zip(got[:-1], got[1:]):
            if b - a < 2: continue
            i = np.arange(a + 1, b); ab = P[b] - P[a]; t = np.clip(((P[i] - P[a]) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1); e = np.linalg.norm(P[i] - P[a] - t[..., None] * ab, axis=-1).max(1)
            if e.max() > w: w, at = e.max(), i[e.argmax()]
        if w <= tol: break
        got = sorted(got + [at])
    return np.array(got)
def blocks(name, tol):
    """every card or under-layer as a grid; as few rows as its bend (and the way the jaw moves it, at most 29 mm at the chin) allows"""
    d = np.load(FIN + name + ".npz"); co, n, uv, jw = (d[k].astype(np.float64) for k in ("co", "nrm", "uv", "jaw")); t = d["tris"].astype(np.int64); lab = connected_components(adjacency(t, len(co)), directed=False)[1]; o = []
    for v in np.split(np.arange(len(co)), np.nonzero(np.diff(lab))[0] + 1):
        tt = t[(t[:, 0] >= v[0]) & (t[:, 0] <= v[-1])] - v[0]; c = int(np.ptp(tt[0])); c -= (len(v) % c != 0); r = len(v) // c; assert r * c == len(v) and len(tt) == 2 * (r - 1) * (c - 1), (name, r, c, len(v), len(tt)); g = [q[v].reshape(r, c, -1) for q in (co, n, uv, jw)]; wide = c > 4; X = np.concatenate([g[0], .029 * g[3]], -1)
        i = rows(X, tol); g = [q[i] for q in g]; r = len(i); u = g[2].reshape(-1, 2); q = u.mean(0) * 4096; slot = next(k for k, (x, y, w, h) in (HR.UNDER if wide else HR.SLOT).items() if x <= q[0] <= x + w and y <= 4096 - q[1] <= y + h)
        if not wide: mid = unit(g[1].mean(1, keepdims=True)); g[1] = unit(mid + .5 * (g[1] - mid))          # half as round as in the sculpt: the light follows the beard, not the single card
        j = np.arange(r * c).reshape(r, c); a, b, dd, e = (q.ravel() for q in (j[:-1, :-1], j[:-1, 1:], j[1:, 1:], j[1:, :-1])); f = np.concatenate([np.c_[a, b, e], np.c_[b, dd, e]]); x = g[0].reshape(-1, 3); m = g[1].reshape(-1, 3)
        if (np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]) * m[f[:, 0]]).sum() < 0: f = f[:, [0, 2, 1]]
        o.append(dict(x=x, n=m, u=u, j=g[3].ravel(), t=f, row=np.repeat(np.arange(r), c), slot=slot, wide=wide, of=name))
    return o
def directions():
    o = []
    for e, k in ((-.60, 8), (-.28, 14), (.05, 24), (.45, 16), (.95, 8)): o += [np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]) for a in np.arange(k) * 2 * np.pi / k + e]
    return np.array(o)
def look(X, T, own, uv, alpha, step=.0016, deep=10):
    """from all sides: which triangles are seen, and what would be lost if a card were gone. own: card of a triangle, -1 head and cap"""
    B = kit.BVH(X, T); seen = np.zeros(len(T)); loss = np.zeros(own.max() + 1); mid = np.array([0, -.06, 1.665]); R = .20; g = np.arange(-R, R, step); A = len(alpha)
    for d in -directions():
        r = unit(np.cross(d, (0, 0, 1))); u = np.cross(r, d); U, V = np.meshgrid(g, g); O_ = mid + U.reshape(-1, 1) * r + V.reshape(-1, 1) * u - d; n = len(O_); ray = np.arange(n); first = np.full(n, -2); s0 = np.zeros(n); t = np.zeros(n)
        for _ in range(deep):
            if not len(ray): break
            f, b, s = B.rays(O_[ray] + d * t[ray, None], np.repeat(d[None], len(ray), 0), 0, 3.); h = f >= 0; gone = ray[~h]; m = first[gone] >= 0; np.add.at(loss, first[gone[m]], 1.5)          # nothing behind it: part of the outline
            ray, f, b, s = ray[h], f[h], b[h], s[h]; z = t[ray] + s; t[ray] = z + 2e-5; q = np.einsum("nk,nkc->nc", b, uv[f]); solid = own[f] < 0; solid |= alpha[np.clip(((1 - q[:, 1]) * A).astype(int), 0, A - 1), np.clip((q[:, 0] * A).astype(int), 0, A - 1)] > 127; o = own[f]; a = solid & (first[ray] == -2); np.add.at(seen, f[a], 1); done = a & (o < 0); s0[ray[a]] = z[a]; first[ray[a]] = o[a]; e = solid & ~a & (o != first[ray]); w = np.where(o[e] < 0, 1.2, .05 + .6 * np.clip((z[e] - s0[ray[e]]) / .006, 0, 1)); np.add.at(loss, first[ray[e]], w); ray = ray[~(done | e)]
    return seen, loss
def pick():
    t0 = time.time(); alpha = np.load(HERE + "/cache/hair_alpha.npy"); W = windows(); tol = dict(hair_under=.0012, hair_beard=.0013, hair_head=.0013); C = [c for k in PARTS for c in blocks(k, tol[k])]; RIM = lambda y: HR.rim(y) + .024
    for c in C: c["a"] = to_atlas(c["u"], c["slot"], W)
    hx, ht = [], []; k = 0
    for q in ("head_skin", "cap_body", "cap_mesh"): h = np.load(FIN + q + ".npz"); x, t = h["co"].astype(float), h["tris"].astype(np.int64); t = t[x[t][:, :, 2].min(1) > 1.47]; hx.append(x); ht.append(t + k); k += len(x)
    hx, ht = np.concatenate(hx), np.concatenate(ht); hj = HR.jaw_part(hx) * (hx[:, 2] < 1.72); print("%d cards and layers, %d triangles after taking rows out (%d in the sculpt) %.1fs" % (len(C), sum(len(c["t"]) for c in C), sum(len(np.load(FIN + k + ".npz")["tris"]) for k in PARTS), time.time() - t0), flush=True)
    def scene(open_):
        mv = (lambda x, j: x + JW.drop("Mouth_Open", x, j)) if open_ else (lambda x, j: x); o = np.cumsum([0] + [len(c["x"]) for c in C]); X = np.concatenate([mv(c["x"], c["j"]) for c in C] + [mv(hx, hj)]); T = np.concatenate([c["t"] + k for c, k in zip(C, o)] + [ht + o[-1]]); own = np.concatenate([np.full(len(c["t"]), i) for i, c in enumerate(C)] + [np.full(len(ht), -1)]); uv = np.concatenate([c["a"][c["t"]] for c in C] + [np.zeros((len(ht), 3, 2))]); return X, T, own, uv
    for r in range(4):
        fine = .0022 if r < 3 else .0015; seen, loss = look(*scene(False), alpha, fine); seen += look(*scene(True), alpha, fine)[0]; n = np.array([len(c["t"]) for c in C]); k = 0          # a triangle only seen with the mouth open stays as well
        for c in C:
            m = len(c["t"]); s = seen[k:k + m] > 0; k += m
            if c["wide"]: v = np.zeros(len(c["x"]), bool); v[c["t"][s]] = True; c["keep"] = v[c["t"]].any(1)          # triangles nothing can see go, one row of neighbours is kept
            else:
                c["keep"] = np.ones(m, bool); z = c["x"][:, 2] - RIM(c["x"][:, 1])
                if (z > 0).any() and s.any(): q = c["row"][c["t"]].min(1); c["keep"] = (q >= q[s].min() - 1) | (z[c["t"]].min(1) < 0)          # the roots under the cap
        n2 = np.array([c["keep"].sum() for c in C]); over = n2.sum() - BUDGET; val = loss / np.maximum(n2, 1); val[[i for i, c in enumerate(C) if c["wide"]]] = 1e9; g = 0; drop = []
        for i in np.argsort(val):
            if (g >= over * (.4, .6, 1., 1.)[r] and val[i] > 0) or val[i] > 1e8: break
            g += n2[i]; drop.append(i)
        print("  round %d: %d triangles, %d hidden ones out, %d cards dropped (%s), the last one's worth %.1f, median %.1f  %.1fs" % (r, n.sum(), (n - n2).sum(), len(drop), "".join(sorted(C[i]["slot"][0] for i in drop)), val[drop[-1]] if drop else 0, np.median(val[val < 1e8]), time.time() - t0), flush=True)
        for c in C: c["t"] = c["t"][c["keep"]]
        C = [c for i, c in enumerate(C) if i not in set(drop) and len(c["t"])]
    for c in C: u, i = np.unique(c["t"], return_inverse=True); c["t"] = i.reshape(-1, 3); [c.__setitem__(k, c[k][u]) for k in ("x", "n", "u", "a", "j", "row")]; c.pop("keep")
    pickle.dump(C, open(HERE + "/cache/hair_geo.pkl", "wb")); print("hair: %d triangles in %d pieces, %s" % (sum(len(c["t"]) for c in C), len(C), ", ".join("%s %d" % (k, sum(len(c["t"]) for c in C if c["of"] == k)) for k in PARTS)))
def joined(name, C):
    L = [c for c in C if c["of"] == name]; o = np.cumsum([0] + [len(c["x"]) for c in L]); x, n, j = (np.concatenate([c[k] for c in L]) for k in "xnj"); t = np.concatenate([c["t"] + k for c, k in zip(L, o)]); a = np.concatenate([c["a"][c["t"]] for c in L]); f = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1) > 1e-10; t, a = t[f], a[f]; u, i = np.unique(t, return_inverse=True); return x[u], unit(n[u]), np.clip(j[u], 0, 1), i.reshape(-1, 3), a
def parts():
    C = pickle.load(open(HERE + "/cache/hair_geo.pkl", "rb")); PA, PT = a_pose(), t_pose(); out = []
    for name in PARTS: x, n, j, t, a = joined(name, C); W = np.zeros((len(x), len(NAMES))); W[:, IX["Head"]] = 1; xt, nt = to_t(x, n, W, PA, PT); out.append(dict(name=name, group="Head", mat="hair", x=x, n=n, W=W, t=t, auv=a, xt=xt, nt=nt, v_jaw=j)); print("  %-11s %5d points %5d triangles, jaw %.2f to %.2f" % (name, len(x), len(t), j.min(), j.max()))
    f = HERE + "/cache/hair.pkl"; pickle.dump(out, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); print("cache/hair.pkl: %d triangles" % sum(len(p["t"]) for p in out))
def show(size=2048):
    [os.makedirs(S + k, exist_ok=True) for k in ("/final", "/tex")]
    for k in os.listdir(FIN):
        if k.split("_")[0] in ("head", "cap", "shades", "shirt", "undershirt", "vest") and not os.path.exists(S + "/final/" + k): shutil.copy(FIN + k, S + "/final/")
    for k in os.listdir(SRC):
        if k.endswith(".png") and k.split("_")[0] in ("Head", "Cap", "Shades", "Flannel", "Undershirt", "Vest") and not os.path.exists(S + "/tex/" + k): shutil.copy(SRC + k, S + "/tex/")
    full = None
    for a, b in (("BaseColor", "BaseColor"), ("Normal", "Normal"), ("MetallicOcclusionSmoothness", "MOS")):
        q = cv2.resize(cv2.imread(OUT + "hair_Hair_%s.png" % a, -1), (2048, 2048), interpolation=cv2.INTER_AREA); z = q if size == 2048 else cv2.resize(q, (size, size), interpolation=cv2.INTER_AREA)
        if a == "BaseColor" and size < 2048:          # as Unity's importer does for the smaller copies: alpha times what keeps the covered share
            want = (q[..., 3] > 127).mean(); k = 127.5 / max(np.quantile(z[..., 3], 1 - want), 1); z[..., 3] = np.clip(z[..., 3] * k, 0, 255); print("  size %d: alpha x %.2f, covered %.3f of %.3f" % (size, k, (z[..., 3] > 127).mean(), want))
        cv2.imwrite(S + "/tex/NHair_%s.png" % b, z)
    C = pickle.load(open(HERE + "/cache/hair_geo.pkl", "rb"))
    for name in PARTS: x, n, j, t, a = joined(name, C); i = np.arange(t.size); np.savez(S + "/final/%s.npz" % name, co=x[t.ravel()].astype(np.float32), nrm=n[t.ravel()].astype(np.float32), uv=a.reshape(-1, 2).astype(np.float32), tris=i.reshape(-1, 3).astype(np.int32), kind="hair", tex="NHair", alpha=1)
if __name__ == "__main__":
    for k in sys.argv[1:]: show(int(k[5:])) if k.startswith("show=") else dict(tex=tex, pick=pick, parts=parts, show=show)[k]()
