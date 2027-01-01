"""His hair for the game: the cards and the under-layer of ../hair.py on one hair atlas, fewer rows and no card that nobody would miss, and alpha that survives a hard cut.

    python hair_game.py edge     cache/hair_under.npz: the under-layer's colours and alpha with the soft rim of the hairline broken up into tufts and single short hairs (a minute)
    python hair_game.py tex      ../../textures/businessman/Hair_* -> game/part/hair_Hair_*.png (own rectangle only) and cache/hair_alpha.npy (alpha at 2048, as the game loads it)
    python hair_game.py pick     cache/hair_geo.pkl: which cards, rows and triangles stay
    python hair_game.py parts    cache/hair.pkl: hair_under, hair_sides, hair_top in the contract's format
    python hair_game.py show     puts the light hair beside the sculpted head in the scratch folder, for shot.py --pose=A --cut=1 --final=<S>/hair/final --tex=<S>/hair/tex   (tex at 2048; show=<size> smaller ones: what the card reads from far away)
All of it is rigid on the head bone. The under-layer stays whole and is closed from 5 mm inside the hairline on: the skull below may be left out. Model: ../../trucker/game/hair_game.py"""
import os, sys, pickle, time, shutil
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import numpy as np, cv2
from scipy.sparse.csgraph import connected_components
from game_base import *
import hair as HR
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); FIN = HERE + "/../cache/final/"; SRC = HERE + "/../../textures/businessman/"; OUT = SRC + "game/part/"; RES = 4096; cv2.setNumThreads(2)
S = os.environ.get("SUIT_SCRATCH", "C:/Users/jorda/AppData/Local/Temp/claude/s/251726149177/scratchpad") + "/hair"
BUDGET = 11000; PARTS = ("hair_under", "hair_sides", "hair_top"); TOL = dict(hair_sides=.0005, hair_top=.0010)

# ---------------------------------------------------------------- windows on the atlas: x, y from the top, width, height
SLOTS = {}
def _slots():
    G, H = 14, 1000; x = 7
    for k, w in [("P%d" % i, 326) for i in range(4)] + [("M%d" % i, 326) for i in range(4)] + [("S%d" % i, 326) for i in range(3)] + [("F%d" % i, 100) for i in range(3)]: SLOTS[k] = (x, 7, w, H); x += w + G
    x, y = 7, 7 + H + G
    for k, w in [("Q%d" % i, 220) for i in range(8)] + [("F%d" % i, 100) for i in range(3, 6)]: SLOTS[k] = (x, y, w, H); x += w + G
    for i in range(16): SLOTS["H%d" % i if i < 12 else "T%d" % (i - 12)] = (x + (i % 4) * (450 + G), y + (i // 4) * 253, 450, 239)
_slots(); UNDER = (7, 2035, 3583, 2054)          # the under-layer lies left of the lashes' corner
def windows():
    """(own uv box on the sculpt's map, window on the atlas) of every slot and of the under-layer"""
    o = {k: ((x / 4096, 1 - (y + h) / 4096, (x + w) / 4096, 1 - y / 4096), SLOTS[k]) for k, (x, y, w, h) in HR.SLOT.items()}; u = np.load(FIN + "hair_under.npz")["uv"].astype(float); o["under"] = ((*(u.min(0) - .002), *(u.max(0) + .002)), UNDER); return o
def to_atlas(u, k, W):
    (a, b, c, d), (x, y, w, h) = W[k]; q = (u - (a, b)) / (c - a, d - b); return np.stack([(x + q[..., 0] * w) / RES, 1 - (y + (1 - q[..., 1]) * h) / RES], -1)

# ---------------------------------------------------------------- the rim of the under-layer
def edge():
    """in the sculpt dark ground fades out softly at the hairline; cut hard it would be a cap with a clean edge. Here the ground ends 1 to 3 mm further in and tufts and single hairs, drawn along the same flow, carry the hair out to where it ended before"""
    t0 = time.time(); R = 4096; s = HR.Scalp(); c = HR.Cap(s); u0 = np.load(FIN + "hair_under.npz")["uv"]; assert len(u0) == len(c.uv) and abs(u0 - c.uv).max() < 1e-4, "not the same under-layer"; mm = c.k * R / 1000; im = cv2.imread(SRC + "Hair_Under_BaseColor.png", -1); al = im[..., 3].astype(np.float32) / 255; print("%.1f pixels a mm, %.0fs" % (mm, time.time() - t0), flush=True)
    a = cv2.resize(al, (R // 4, R // 4), interpolation=cv2.INTER_AREA); q = (cv2.GaussianBlur(a, (0, 0), .45 * mm / 4) > .5).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(q); q = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(1 - q); big = st[:, 4] > 20000; big[0] = False; q = (~big[lab]).astype(np.uint8)          # his hair as one piece without holes
    d = (cv2.distanceTransform(q, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - q, cv2.DIST_L2, 5)) * 4 / mm; d = cv2.GaussianBlur(d, (0, 0), 1.5); D = lambda uv: d[np.clip(((1 - uv[..., 1]) * R / 4).astype(int), 0, R // 4 - 1), np.clip((uv[..., 0] * R / 4).astype(int), 0, R // 4 - 1)]          # mm inside the edge
    r = np.random.default_rng(5); nz = sum(cv2.GaussianBlur(r.normal(0, 1, d.shape).astype(np.float32), (0, 0), w * mm / 4) * w * mm / 4 * 3.5 * k for w, k in ((.5, .5), (1.6, .6))); ground = np.clip((d - 2.1 - .8 * np.clip(nz, -1.6, 1.6)) * 2 + .5, 0, 1); G = cv2.resize(ground, (R, R), interpolation=cv2.INTER_LINEAR)
    P = np.zeros((R, R, 3), np.uint8); A = np.zeros((R, R), np.uint8); uvX = c.to_uv(s.X); dX = D(uvX); pu, pm = s.part(s.X); on = (s.d > -.006) & ~((pm > .25) & (abs(pu) < .0035)); fore = HR.ss((s.X[:, 2] - 1.805) / .012) * HR.ss((-.06 - s.X[:, 1]) / .02); nape = HR.ss((s.X[:, 1] + .02) / .03)
    def draw(p, w, tone, high, grey):
        m = np.round(p * 16).astype(np.int32)[:, None]; n = len(p); col = tuple(int(np.clip(v, 0, 1) * 255) for v in (tone, high, grey))
        for a, b, w_ in ((0, n, 1), (0, max(int(n * .86), 2), 2), (0, max(int(n * .68), 2), 3), (1, max(int(n * .45), 3), w)):
            if b - a > 1: cv2.polylines(P, [m[a:b]], False, col, w_, cv2.LINE_8, 4); cv2.polylines(A, [m[a:b]], False, 255, w_, cv2.LINE_AA, 4)
    def strokes(n, per, wide, long, out, w, sd, lo=-.5, hi=4.6):
        """n tufts of per hairs, wide mm broad, long mm; they may run out mm beyond the old edge"""
        r = np.random.default_rng(sd); g = on * (dX > lo) * (dX < hi); i = r.choice(len(s.X), n, p=g / g.sum()); q = s.X[i]; f, np_ = fore[i], nape[i]; L = long * r.uniform(.6, 1.3, n) * (1 + .9 * f - .25 * np_) / 1000; z = r.normal(0, .5, n); T = s.trace(q, L, lambda p, k: .22 * HR.noise3(p * 40, sd) + .22 * z, .0006, .006); gr = s.grey(q); o = s.rank(q)
        for j in np.argsort(o + r.normal(0, .004, n)):
            if len(T[j]) < 4: continue
            p, l = HR.even(T[j], 16); uv = c.to_uv(p); e = D(uv); lim = out * (1 + 1.1 * f[j] + .8 * np_[j]) * r.random() ** 1.6; ok = e > -lim; b = len(p) if ok.all() else ok[6:].argmin() + 6 if ok[:6].all() else 0; a0 = 0
            if b == 0: a0 = ok.argmax(); b = len(p) if ok[a0:].all() else 0          # rooted outside: it begins at the edge
            if b - a0 < 4: continue
            x = uv[a0:b] * (R, -R) + (0, R); gg = unit(np.gradient(x, axis=0)); side = np.stack([-gg[:, 1], gg[:, 0]], 1); t = np.linspace(0, 1, len(x)); m = max(1, int(per * r.uniform(.6, 1.4))); tone = .44 + r.normal(0, .05)
            for v, ge in zip(np.clip(r.normal(0, .42, m), -1, 1) if m > 1 else [0.], HR.greys(r, gr[j], m)): k = len(x) if r.random() < .5 else max(4, int(len(x) * r.uniform(.6, 1))); draw((x + (v * wide * mm * (1 - .75 * t ** 1.3))[:, None] * side)[:k], w, tone + r.normal(0, .09), .6, ge * r.uniform(.8, 1))
    strokes(1500, 6, .85, 4.8, .9, 4, 71, 1.0); strokes(1000, 5, .60, 4.6, 1.5, 4, 72); strokes(1500, 1, 0, 4.2, 2.6, 3, 73, -1.5, 3.5); print("strokes %.0fs" % (time.time() - t0), flush=True)
    thin_ = np.clip((al - cv2.morphologyEx(al, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))) * 1.6, 0, 1)          # the sculpt's own single hairs stay
    w = (A.astype(np.float32) / 255) * np.clip(1 - (cv2.resize(d, (R, R), interpolation=cv2.INTER_LINEAR) - 3.6) / 1.6, 0, 1); col = HR.ramp(P[..., 0] / 255. * .94, P[..., 2] / 255.)[..., ::-1]; C = im[..., :3].astype(np.float32) / 255 * (1 - w[..., None]) + col * w[..., None]; al = np.maximum(np.maximum(G, A / 255.), thin_); n, lab, st, _ = cv2.connectedComponentsWithStats((al < .5).astype(np.uint8), connectivity=4); hole = st[:, 4] < 140; hole[0] = False; al[hole[lab]] = 1          # specks of bare skin between the tufts
    np.savez(HERE + "/cache/hair_under.npz", rgba=np.clip(np.dstack([C, al]) * 255 + .5, 0, 255).astype(np.uint8)); print("under-layer's rim %.0fs" % (time.time() - t0))

# ---------------------------------------------------------------- the maps
WIDER = dict(P=1.04, M=1.10, S=1.45, H=1.20, T=1.7)          # how much more a hard cut keeps than the soft edges would cover: single hairs must be wider or they are gone two steps back. H is spread evenly over the card: dense in the middle only, the cards read as scales
LEAST = dict(Q=(22, 1.03), F=(7, 1.0))          # the strands over the forehead: never narrower than so many pixels, except at the very tip
def cutout(al, k):
    if k == "under": g = cv2.GaussianBlur(al, (0, 0), .9); return np.clip(.5 + (g - .46) * 1.9, 0, 1)
    if k[0] in WIDER: g = cv2.GaussianBlur(al, (0, 0), sigmaX=1.3 if k[0] in "PM" else 1.7, sigmaY=2.2); g = g / (cv2.GaussianBlur(al, (0, 0), sigmaX=45, sigmaY=25) + .10) if k[0] == "H" else g; g = g / g.max(); want = min(al.mean() * WIDER[k[0]], .97); th = np.quantile(g, 1 - want); al = np.clip(.5 + (g - th) * .5 / max(min(th, 1 - th), .12), 0, 1); al[[0, -1]] = 0; return al
    px, more = LEAST[k[0]]; h, w = al.shape; cov = cv2.GaussianBlur(al.sum(1, keepdims=True), (1, 0), sigmaX=1, sigmaY=6).ravel(); on = np.nonzero(al.max(1) > .12)[0]; a, b = on[0], on[-1]; t = np.clip((np.arange(h) - a) / max(b - a, 1), 0, 1); many = 1 if k[0] == "Q" else int(k[1]) % 3 + 1; want = np.maximum(cov * more, px * many * np.clip((1 - t) / .22, 0, 1) ** .8) * (np.arange(h) >= a) * (np.arange(h) <= b); g = cv2.GaussianBlur(al, (0, 0), sigmaX=2.5 if k[0] == "Q" else 3, sigmaY=5) + .25 * cv2.GaussianBlur(al, (0, 0), sigmaX=10, sigmaY=14); o = np.zeros_like(al)
    for y in range(h):
        n = int(round(want[y]))
        if n > 0: v = np.sort(g[y]); th = v[max(w - n, 1) - 1]; o[y] = np.clip(.5 + (g[y] - th) * .5 / max(.35 * (v[-1] - th), .02), 0, 1)
    o = cv2.GaussianBlur(o, (0, 0), sigmaX=.6, sigmaY=2.5); o[[0, -1]] = 0; return o
def tex():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); C = np.zeros((RES, RES, 4), np.float32); N = np.zeros((RES, RES, 3), np.float32); N[..., 2] = 1; M = np.zeros((RES, RES, 4), np.float32); K = np.zeros((RES, RES), np.uint8); W = windows()
    for src, keys in (("Hair_Cards", list(SLOTS)), ("Hair_Under", ["under"])):
        c, n, m = (cv2.imread(SRC + src + "_%s.png" % k, -1) for k in ("BaseColor", "Normal", "MOS"))
        if src == "Hair_Under": c = np.load(HERE + "/cache/hair_under.npz")["rgba"]
        for k in keys:
            (a, b, e, d), (x, y, w, h) = W[k]; X0, X1, Y0, Y1 = int(round(a * 4096)), int(round(e * 4096)), int(round((1 - d) * 4096)), int(round((1 - b) * 4096)); cut = lambda q: cv2.resize(q[max(Y0, 0):Y1, max(X0, 0):X1].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA if w <= X1 - X0 else cv2.INTER_LINEAR) / 255; o, nn, mm = cut(c), cut(n) * 2 - 1, cut(m); nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-6); al = cutout(o[..., 3], k)
            two = cv2.resize(al, (w // 2, h // 2), interpolation=cv2.INTER_AREA); print("  %-6s covers %.3f, cut %.3f, at 2048 %.3f" % (k, o[..., 3].mean(), (al > .5).mean(), (two > .5).mean()))
            o[..., 3] = al; p = 7; s = (slice(y - p, y + h + p), slice(x - p, x + w + p)); f = lambda q: np.pad(q, ((p, p), (p, p), (0, 0)), mode="edge"); C[s], N[s], M[s] = f(o), f(nn), f(mm); K[s] = 1; z = C[s]; z[:p, :, 3] = z[-p:, :, 3] = z[:, :p, 3] = z[:, -p:, 3] = 0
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
def blocks(name):
    """every card as a grid; as few rows as its bend allows"""
    d = np.load(FIN + name + ".npz"); co, n, uv = (d[k].astype(np.float64) for k in ("co", "nrm", "uv")); t = d["tris"].astype(np.int64); o = []
    if name == "hair_under": return [dict(x=co, n=n, u=uv, t=t, row=np.zeros(len(co), int), slot="under", wide=True, of=name)]
    lab = connected_components(adjacency(t, len(co)), directed=False)[1]
    for v in np.split(np.arange(len(co)), np.nonzero(np.diff(lab))[0] + 1):
        tt = t[(t[:, 0] >= v[0]) & (t[:, 0] <= v[-1])] - v[0]; c = int(np.ptp(tt[0])); c -= (len(v) % c != 0); r = len(v) // c; assert r * c == len(v) and len(tt) == 2 * (r - 1) * (c - 1), (name, r, c, len(v), len(tt)); g = [q[v].reshape(r, c, -1) for q in (co, n, uv)]; i = rows(g[0], TOL[name]); g = [q[i] for q in g]; r = len(i); u = g[2].reshape(-1, 2); q = u.mean(0) * 4096; slot = next(k for k, (x, y, w, h) in HR.SLOT.items() if x <= q[0] <= x + w and y <= 4096 - q[1] <= y + h); mid = unit(g[1].mean(1, keepdims=True)); g[1] = unit(mid + .5 * (g[1] - mid))          # half as round as in the sculpt: the light follows the head, not the single card
        j = np.arange(r * c).reshape(r, c); a, b, dd, e = (q.ravel() for q in (j[:-1, :-1], j[:-1, 1:], j[1:, 1:], j[1:, :-1])); f = np.concatenate([np.c_[a, b, e], np.c_[b, dd, e]]); x = g[0].reshape(-1, 3); m = g[1].reshape(-1, 3)
        if (np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]) * m[f[:, 0]]).sum() < 0: f = f[:, [0, 2, 1]]
        o.append(dict(x=x, n=m, u=u, t=f, row=np.repeat(np.arange(r), c), slot=slot, wide=False, of=name))
    return o
def directions():
    o = []
    for e, k in ((-.60, 8), (-.28, 14), (.05, 24), (.45, 16), (.95, 8)): o += [np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]) for a in np.arange(k) * 2 * np.pi / k + e]
    return np.array(o)
def look(X, T, own, uv, alpha, step=.0016, deep=10):
    """from all sides: which triangles are seen, and what would be lost if a card were gone. own: card of a triangle, -1 head and cap"""
    B = kit.BVH(X, T); seen = np.zeros(len(T)); loss = np.zeros(own.max() + 1); mid = np.array([0, -.045, 1.765]); R = .155; g = np.arange(-R, R, step); A = len(alpha)
    for d in -directions():
        r = unit(np.cross(d, (0, 0, 1))); u = np.cross(r, d); U, V = np.meshgrid(g, g); O_ = mid + U.reshape(-1, 1) * r + V.reshape(-1, 1) * u - d; n = len(O_); ray = np.arange(n); first = np.full(n, -2); s0 = np.zeros(n); t = np.zeros(n)
        for _ in range(deep):
            if not len(ray): break
            f, b, s = B.rays(O_[ray] + d * t[ray, None], np.repeat(d[None], len(ray), 0), 0, 3.); h = f >= 0; gone = ray[~h]; m = first[gone] >= 0; np.add.at(loss, first[gone[m]], 1.5)          # nothing behind it: part of the outline
            ray, f, b, s = ray[h], f[h], b[h], s[h]; z = t[ray] + s; t[ray] = z + 2e-5; q = np.einsum("nk,nkc->nc", b, uv[f]); solid = own[f] < 0; solid |= alpha[np.clip(((1 - q[:, 1]) * A).astype(int), 0, A - 1), np.clip((q[:, 0] * A).astype(int), 0, A - 1)] > 127; o = own[f]; a = solid & (first[ray] == -2); np.add.at(seen, f[a], 1); done = a & (o < 0); s0[ray[a]] = z[a]; first[ray[a]] = o[a]; e = solid & ~a & (o != first[ray]); w = np.where(o[e] < 0, 1.2, .05 + .6 * np.clip((z[e] - s0[ray[e]]) / .006, 0, 1)); np.add.at(loss, first[ray[e]], w); ray = ray[~(done | e)]
    return seen, loss
def pick():
    t0 = time.time(); alpha = np.load(HERE + "/cache/hair_alpha.npy"); W = windows(); C = [c for k in PARTS for c in blocks(k)]
    for c in C: c["a"] = to_atlas(c["u"], c["slot"], W)
    h = np.load(FIN + "head_skin.npz"); hx, ht = h["co"].astype(float), h["tris"].astype(np.int64); ht = ht[hx[ht][:, :, 2].min(1) > 1.60]; u, i = np.unique(ht, return_inverse=True); hx, ht = hx[u], i.reshape(-1, 3); print("%d cards, %d triangles after taking rows out (%s; %d in the sculpt) %.1fs" % (len(C) - 1, sum(len(c["t"]) for c in C), ", ".join("%s %d" % (k, sum(len(c["t"]) for c in C if c["of"] == k)) for k in PARTS), sum(len(np.load(FIN + k + ".npz")["tris"]) for k in PARTS), time.time() - t0), flush=True)
    def scene(): o = np.cumsum([0] + [len(c["x"]) for c in C]); return np.concatenate([c["x"] for c in C] + [hx]), np.concatenate([c["t"] + k for c, k in zip(C, o)] + [ht + o[-1]]), np.concatenate([np.full(len(c["t"]), i) for i, c in enumerate(C)] + [np.full(len(ht), -1)]), np.concatenate([c["a"][c["t"]] for c in C] + [np.zeros((len(ht), 3, 2))])
    for r in range(3):
        seen, loss = look(*scene(), alpha, .0020 if r < 2 else .0015); n = np.array([len(c["t"]) for c in C]); val = loss / n; val[[i for i, c in enumerate(C) if c["wide"]]] = 1e9; over = n.sum() - BUDGET; g = 0; drop = []
        for i in np.argsort(val):
            if (g >= over * (.5, 1., 1.)[r] and val[i] > 0) or val[i] > 1e8: break
            g += n[i]; drop.append(i)
        print("  round %d: %d triangles, %d cards dropped (%s), the last one's worth %.1f, median %.1f  %.1fs" % (r, n.sum(), len(drop), "".join(sorted(C[i]["slot"][0] for i in drop)), val[drop[-1]] if drop else 0, np.median(val[val < 1e8]), time.time() - t0), flush=True); C = [c for i, c in enumerate(C) if i not in set(drop)]
    pickle.dump(C, open(HERE + "/cache/hair_geo.pkl", "wb")); print("hair: %d triangles in %d pieces, %s" % (sum(len(c["t"]) for c in C), len(C), ", ".join("%s %d" % (k, sum(len(c["t"]) for c in C if c["of"] == k)) for k in PARTS)))
def joined(name, C):
    L = [c for c in C if c["of"] == name]; o = np.cumsum([0] + [len(c["x"]) for c in L]); x, n = (np.concatenate([c[k] for c in L]) for k in "xn"); t = np.concatenate([c["t"] + k for c, k in zip(L, o)]); a = np.concatenate([c["a"][c["t"]] for c in L]); f = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1) > 1e-10; t, a = t[f], a[f]; u, i = np.unique(t, return_inverse=True); return x[u], unit(n[u]), i.reshape(-1, 3), a
def parts():
    C = pickle.load(open(HERE + "/cache/hair_geo.pkl", "rb")); PA, PT = a_pose(), t_pose(); out = []
    for name in PARTS: x, n, t, a = joined(name, C); W = np.zeros((len(x), len(NAMES))); W[:, IX["Head"]] = 1; xt, nt = to_t(x, n, W, PA, PT); out.append(dict(name=name, group="Head", mat="hair", x=x, n=n, W=W, t=t, auv=a, xt=xt, nt=nt)); print("  %-11s %5d points %5d triangles" % (name, len(x), len(t)))
    f = HERE + "/cache/hair.pkl"; pickle.dump(out, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); print("cache/hair.pkl: %d triangles" % sum(len(p["t"]) for p in out))
def show(size=2048):
    [os.makedirs(S + k, exist_ok=True) for k in ("/final", "/tex")]; get = lambda a, b: os.path.exists(b) and os.path.getmtime(b) >= os.path.getmtime(a) or shutil.copy(a, b)
    for k in os.listdir(FIN):
        if k.split("_")[0] in ("head", "ear", "shirt"): get(FIN + k, S + "/final/" + k)
    for k in os.listdir(SRC):
        if k.endswith(".png") and k.split("_")[0] in ("Head", "Gadgets", "Shirt"): get(SRC + k, S + "/tex/" + k)
    for a, b in (("BaseColor", "BaseColor"), ("Normal", "Normal"), ("MetallicOcclusionSmoothness", "MOS")):
        q = cv2.resize(cv2.imread(OUT + "hair_Hair_%s.png" % a, -1), (2048, 2048), interpolation=cv2.INTER_AREA); z = q if size == 2048 else cv2.resize(q, (size, size), interpolation=cv2.INTER_AREA)
        if a == "BaseColor" and size < 2048:          # as Unity's importer does for the smaller copies: alpha times what keeps the covered share
            want = (q[..., 3] > 127).mean(); k = 127.5 / max(np.quantile(z[..., 3], 1 - want), 1); z[..., 3] = np.clip(z[..., 3] * k, 0, 255); print("  size %d: alpha x %.2f, covered %.3f of %.3f" % (size, k, (z[..., 3] > 127).mean(), want))
        cv2.imwrite(S + "/tex/NHair%d_%s.png" % (size, b), z)
    C = pickle.load(open(HERE + "/cache/hair_geo.pkl", "rb")); os.makedirs(S + "/final%d" % size, exist_ok=True); [get(S + "/final/" + k, S + "/final%d/" % size + k) for k in os.listdir(S + "/final")]
    for name in PARTS: x, n, t, a = joined(name, C); i = np.arange(t.size); np.savez(S + "/final%d/%s.npz" % (size, name), co=x[t.ravel()].astype(np.float32), nrm=n[t.ravel()].astype(np.float32), uv=a.reshape(-1, 2).astype(np.float32), tris=i.reshape(-1, 3).astype(np.int32), kind="hair", tex="NHair%d" % size, alpha=1)
if __name__ == "__main__":
    for k in sys.argv[1:]: show(int(k[5:])) if k.startswith("show=") else dict(edge=edge, tex=tex, pick=pick, parts=parts, show=show)[k]()
