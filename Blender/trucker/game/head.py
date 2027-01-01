"""The trucker's light head: skin of head, neck and chest, eyes, teeth, gums, tongue, the five mouth shapes and all weights. See ../GAME.md; the way is the Drifter's (../../drifter/game.py, skin()) and the nurse's.
    python head.py          writes cache/head.pkl (for assemble.py and jaw.py) and cache/head_state.pkl (what head_bake.py needs besides)
Order: head_marks.py once, head.py, assemble.py head --out=cache/game_head.pkl, tangents (TRIAL=_head), head_bake.py; head_all.sh does all but the first. No lashes: they sit behind nearly black glasses"""
import os, sys, pickle, time
os.environ.setdefault("OMP_NUM_THREADS", "2"); MY = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [MY, MY + "/..", MY + "/../kit"]
from game_base import *
import scipy.sparse.csgraph
import head_mouth as MO, head_pack as PK, face as FC
C = MY + "/cache"; FIN = HERE + "/cache/final"
TOL = eval(os.environ.get("HEAD", "(.00060, .00095, .0014)"))          # metres a flat face may sit off the sculpt before it is split, per size
norm = lambda x, t: kit.vertex_normals(x, t)

def uv_islands(uv, start, total, sel):
    """connected pieces of the base body's own unwrap among the selected faces"""
    from scipy.sparse.csgraph import connected_components
    key = np.round(uv * 20000).astype(np.int64); u, inv = np.unique(key[:, 0] * 10 ** 7 + key[:, 1], return_inverse=True); A, B = [], []
    for q in sel: c = inv[start[q]:start[q] + total[q]]; A += [c[0]] * (len(c) - 1); B += list(c[1:])
    l = connected_components(sp.coo_matrix((np.ones(len(A)), (A, B)), shape=(len(u),) * 2), directed=False)[1]; return np.unique(l[[inv[start[q]] for q in sel]], return_inverse=True)[1]
def mend(T, Uv, I):
    """where small faces lie along the edge of a bigger one, the bigger one is cut in two at the point in between: otherwise a slit opens there"""
    T, Uv, I = [list(map(int, t)) for t in T], [np.array(u) for u in Uv], list(I)
    for _ in range(6):
        e = {(t[j], t[(j + 1) % 3]): (k, j) for k, t in enumerate(T) for j in range(3)}; op = {q for q in e if (q[1], q[0]) not in e}; out = {}; [out.setdefault(a, []).append(b) for a, b in op]; done = set(); n = 0
        for a, b in sorted(op):
            for m in out.get(b, []):
                if (m, a) not in op or len({e[(a, b)][0], e[(b, m)][0], e[(m, a)][0]} - done) < 3: continue
                q = {}; [q.update({v: Uv[e[x][0]][(e[x][1] + s) % 3]}) for x in ((a, b), (b, m), (m, a)) for s, v in ((0, x[0]), (1, x[1]))]; l = [np.linalg.norm(q[x[1]] - q[x[0]]) for x in ((a, b), (b, m), (m, a))]
                if l[0] < max(l) or len({I[e[x][0]] for x in ((a, b), (b, m), (m, a))}) > 1: continue
                k, j = e[(a, b)]; c = T[k][(j + 2) % 3]; ua, ub, uc = (Uv[k][(j + s) % 3] for s in range(3)); um = Uv[e[(b, m)][0]][(e[(b, m)][1] + 1) % 3]
                T[k], Uv[k] = [a, m, c], np.array([ua, um, uc]); T.append([m, b, c]); Uv.append(np.array([um, ub, uc])); I.append(I[k]); done |= {k, e[(b, m)][0], e[(m, a)][0]}; n += 1
        if not n: break
        print("    mended %d slits" % n)
    return np.array(T), np.array(Uv), np.array(I)

def sculpt():
    """the finished head in the A-pose by its sculpt's own point numbers, the numbers in the base body, the unwrap of the finished texture for every corner of the base's finest faces, and the finished mesh"""
    h = np.load(HERE + "/cache/head_hi.npz"); f = np.load(FIN + "/head_skin.npz"); t, T = h["tris"], f["tris"]; assert len(t) == len(T); x = np.zeros((len(h["co"]), 3)); x[t.ravel()] = f["co"].astype(float)[T.ravel()]; b = np.load(HERE + "/cache/base_L3.npz"); lp, st = b["loops"], b["start"]
    L = np.concatenate([np.stack([st, st + 1, st + 2], 1), np.stack([st, st + 2, st + 3], 1)]); key = lambda q: (q[:, 0].astype(np.int64) * 700001 + q[:, 1]) * 700001 % (2 ** 61 - 1) + q[:, 2]; a = key(lp[L]); o = np.argsort(a); g = o[np.searchsorted(a[o], key(h["idx"][t]))]; assert (lp[L[g]] == h["idx"][t]).all(); uv = np.full((len(lp), 2), np.nan); uv[L[g].ravel()] = f["uv"].astype(float)[T.ravel()]; return x, t, h["idx"], h["co"].astype(float), lp.reshape(-1, 4), uv.reshape(-1, 4, 2), f, T

def under(x, n, t, solids):
    """how far inside what the given layers cover each point lies, metres (minus: in the open). Covered: straight out from the skin one of them comes within its reach"""
    B = [(kit.BVH(np.asarray(X, float), T), r) for X, T, r in solids]; d = np.array([(0, 0, 0), (.25, .1, 0), (-.2, .15, .1), (.05, -.25, .1), (0, .1, .25), (.1, 0, -.25), (-.15, -.1, -.15)]); k = 0          # seven directions, most of which have to agree: a slit between two layers is not open country
    for v in d: k = k + np.any([b.rays(x - n * .004, unit(n + v), 0, r)[0] >= 0 for b, r in B], axis=0)
    on = k > 3; e = np.concatenate([t[:, :2], t[:, 1:]]); e = e[~on[e].any(1)]; l = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(x),) * 2), directed=False)[1]; d = cKDTree(x[on]).query(x)[0] * ~on; wide = np.zeros(l.max() + 1); np.maximum.at(wide, l, d); on |= wide[l] < .007          # what is open must be open for more than a slit's width
    return np.where(on, cKDTree(x[~on]).query(x)[0], -cKDTree(x[on]).query(x)[0])
def cloth(name, near=True):
    """a finished garment round neck and chest: points, triangles, normals"""
    d = np.load(FIN + "/%s_cloth.npz" % name); x, t = d["co"].astype(float), d["tris"]; m = ((x[t, 2].min(1) > 1.36) & (np.abs(x[t, 0]).max(1) < .24)) if near else np.ones(len(t), bool); u, i = np.unique(t[m], return_inverse=True); return x[u], i.reshape(-1, 3).astype(np.int32), d["nrm"][u].astype(float)

def fine(c):
    """how small faces have to be, in eighths of the coarse mesh's own; c: unit-scale rest points"""
    e = c - FC.EYE * np.where(c[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]); fr = e[:, 1] < .004; dx, dz = e[:, 0] * np.sign(c[:, 0]), e[:, 2]; o = np.full(len(c), 8); ax = np.abs(c[:, 0]); y, z = c[:, 1], c[:, 2]
    o[(ax < .0340) & (z > 1.4860) & (z < 1.5190) & (y < -.126)] = 4; o[(ax < .0250) & (z > 1.5270) & (z < 1.5520) & (y < -.136)] = 4; o[fr & ((dx / .0165) ** 2 + ((dz + .0008) / .0095) ** 2 < 1)] = 4; return o          # lips, tip and wings of the nose, lids (simple: they sit behind nearly black glasses)

def skin(PA):
    x, t, idx, rest, q3, u3, f, T3 = sculpt(); b0 = np.load(HERE + "/cache/base_L0.npz"); st, lp, tot = b0["start"], b0["loops"], b0["total"]; n0 = len(b0["co"]); first = np.cumsum(np.r_[0, np.where(tot == 4, 64, 48)])[:-1]; pat = np.load(HERE + "/../drifter/cache/grid_pattern.npy").ravel(); g = np.full(q3.max() + 1, -1); g[idx] = np.arange(len(idx)); bag = np.load(HERE + "/../drifter/cache/bag_faces.npz")["faces"]
    def grids(F): i = first[F][:, None] + np.arange(64); G = np.zeros((len(F), 81), np.int64); U = np.zeros((len(F), 81, 2)); G[:, pat] = q3[i].reshape(len(F), -1); U[:, pat] = u3[i].reshape(len(F), -1, 2); return G.reshape(-1, 9, 9), U.reshape(-1, 9, 9, 2)
    inn = g[np.unique(np.concatenate([q3[first[k]:first[k] + (64 if tot[k] == 4 else 48)].ravel() for k in bag]))]; assert (inn >= 0).all(); y = MO.lining(x, t, inn); print("  lining moved at most %.1f mm" % (1e3 * np.linalg.norm(y - x, axis=1).max())); rest = rest + (y - x) / joints.SCALE; x = y; n = norm(x, t); marks = np.load(C + "/head_marks.npz"); hair, beard = marks["hair"], marks["beard"]
    # what can be seen of the coarse faces, from anywhere outside, past shirt, undershirt and cap
    F = np.array([q for q in range(len(st)) if (g[lp[st[q]:st[q] + tot[q]]] >= 0).all()]); cor = [g[lp[st[q]:st[q] + tot[q]]] for q in F]; o = np.array([x[c].mean(0) for c in cor]); m = unit(np.array([n[c].mean(0) for c in cor])); e, cb, cm = (np.load(FIN + "/%s.npz" % k) for k in ("head_eyes", "cap_body", "cap_mesh")); U, S_ = cloth("undershirt"), cloth("shirt"); L = [(x, t)] + [(q["co"], q["tris"]) for q in (e, cb, cm)] + [U[:2], S_[:2]]; k = np.cumsum([0] + [len(q[0]) for q in L]); B = kit.BVH(np.concatenate([np.asarray(q[0], float) for q in L]), np.concatenate([q[1] + a for q, a in zip(L, k)])); see = np.zeros(len(F), int)
    for v in unit(np.random.default_rng(0).normal(size=(240, 3))): w = (m @ v) > .05; see[w] += B.rays(o[w] + m[w] * .0006, np.tile(v, (w.sum(), 1)), 0, .6)[0] < 0
    see = see > 4; nb = {}; [nb.setdefault(int(c), []).append(i) for i, q in enumerate(cor) for c in q]; near = see.copy(); eye = np.array([(np.linalg.norm(x[c] - ((FC.EYE * (np.sign(x[c[0], 0]), 1, 1)) * joints.SCALE + (0, 0, joints.LIFT)), axis=1) < .0155).all() for c in cor])
    for r in range(3): near |= np.array([any(near[j] for c in q for j in nb[int(c)]) for q in cor]) & ~((r > 0) & (np.abs(o[:, 2] - 1.735) < .03) & eye)          # two to three rows beyond what can be seen stay, for when he moves
    cov = under(x, n, t, [(*U[:2], .045), (*S_[:2], .045), (np.concatenate([cb["co"], cm["co"]]), np.concatenate([cb["tris"], cm["tris"] + len(cb["co"])]), .11)]); near &= np.array([cov[c].min() for c in cor]) < np.where(o[:, 2] < 1.70, .036, .030); lin = np.isin(F, bag); near |= lin; print("  %d of %d coarse faces are kept" % (near.sum(), len(F))); F = F[near]; lab = uv_islands(u3_coarse(u3, first, st, tot, lp, q3, len(b0["uv"])), st, tot, F)
    tri = F[tot[F] == 3]; ltri = lab[tot[F] == 3]; lab = lab[tot[F] == 4]; F = F[tot[F] == 4]; gr, gu = grids(F)
    # quadtree: big faces where the skin is smooth, small ones where the finest shapes are; neighbours of different size meet point to point
    cell = np.c_[np.arange(len(F)), np.zeros((len(F), 2), int)]; leaves = []; deep = np.isin(F, bag) & (MO.to_his(x[g[gr[:, 4, 4]]])[:, 1] > -.151)          # the lining of the mouth stays coarse behind the lips
    for s in (8, 4, 2):
        want = fine(rest[g[gr[cell[:, 0], cell[:, 1] + s // 2, cell[:, 2] + s // 2]]]); k = np.arange(s + 1); X_ = x[g[gr[cell[:, 0, None, None], cell[:, 1, None, None] + k[None, :, None], cell[:, 2, None, None] + k[None, None]]]]; a_ = (k / s)[None, :, None, None]; b_ = (k / s)[None, None, :, None]; flat = (1 - a_) * (1 - b_) * X_[:, :1, :1] + (1 - a_) * b_ * X_[:, :1, -1:] + a_ * b_ * X_[:, -1:, -1:] + a_ * (1 - b_) * X_[:, -1:, :1]
        c_ = g[gr[cell[:, 0], cell[:, 1] + s // 2, cell[:, 2] + s // 2]]; hid = np.maximum(ss((hair[c_] - .002) / .006), .62 * ss((beard[c_] - .30) / .4)); tol = TOL[(8, 4, 2).index(s)] * (1 + 3 * hid); want = np.where(np.linalg.norm((X_ - flat).mean((1, 2)), axis=1) > tol, np.minimum(want, s // 2), want); want = np.where(deep[cell[:, 0]], 8, want); go = want < s; leaves += [(q, r, c, s) for q, r, c in cell[~go]]; h = s // 2; cell = np.concatenate([cell[go] + (0, i, j) for i in (0, h) for j in (0, h)])
        if s == 2: leaves += [(q, r, c, 1) for q, r, c in cell]
    used = np.zeros(len(g), bool); T, Uv, I = [], [], []
    for q, r, c, s in leaves: used[gr[q, [r, r, r + s, r + s], [c, c + s, c + s, c]]] = True
    for q, r, c, s in leaves:
        k = np.arange(s); R_ = np.r_[k * 0 + r, r + k, k * 0 + r + s, r + s - k]; C_ = np.r_[c + k, k * 0 + c + s, c + s - k, k * 0 + c]; ids = gr[q, R_, C_]; w = used[ids]; ids, R_, C_ = ids[w], R_[w], C_[w]; u = gu[q, R_, C_]
        if len(ids) == 4:
            v = x[g[ids]]
            if np.linalg.norm(v[0] - v[2]) > np.linalg.norm(v[1] - v[3]): ids = np.roll(ids, -1); u = np.roll(u, -1, 0)
            T += [ids[[0, 1, 2]], ids[[0, 2, 3]]]; Uv += [u[[0, 1, 2]], u[[0, 2, 3]]]; I += [lab[q]] * 2
        else:
            h = s // 2; mid = gr[q, r + h, c + h]; um = gu[q, r + h, c + h]
            for a in range(len(ids)): b = (a + 1) % len(ids); T.append((mid, ids[a], ids[b])); Uv.append((um, u[a], u[b])); I.append(lab[q])
    for q, l in zip(tri, ltri):
        i = np.arange(first[q], first[q] + 48); c3 = lp[st[q]:st[q] + 3]; T.append(c3); Uv.append([u3[i].reshape(-1, 2)[np.nonzero(q3[i].ravel() == v)[0][0]] for v in c3]); I.append(l)
    T, Uv, I = mend(np.array(T), np.array(Uv, float), np.array(I)); ids, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 3).astype(np.int32); X = x[g[ids]]; inner = np.zeros(len(g), bool); inner[grids(F[np.isin(F, bag)])[0].ravel()] = True
    return dict(X=X, T=T, Uv=Uv, isl=I, ids=ids, rest=rest[g[ids]], inn=inner[ids], cov=cov[g[ids]], hair=hair[g[ids]], n_hi=n[g[ids]], hi=dict(x=x, t=t, rest=rest, inn=inn, T3=T3, uv=f["uv"].astype(float)), cloth=(U, S_))
def u3_coarse(u3, first, st, tot, lp, q3, n):
    """the finished unwrap at the coarse faces' own corners"""
    o = np.zeros((n, 2))
    for q in range(len(st)):
        i = np.arange(first[q], first[q] + (64 if tot[q] == 4 else 48)); a = q3[i].ravel(); b = u3[i].reshape(-1, 2)
        if np.isnan(b[0, 0]): continue
        for k in range(tot[q]): o[st[q] + k] = b[np.nonzero(a == lp[st[q] + k])[0][0]]
    return o

def sink(S):
    """skin under undershirt and shirt lies 5 mm below them and comes back to its own place over the last centimetre before their edge; the scalp sinks a little under the hair"""
    X, nm = S["X"].copy(), S["n_hi"]; w = np.zeros(len(X)); S["covered"] = np.where(X[:, 2] < 1.68, S["cov"], -1.)
    for (tx, tt, tn), name in zip(S["cloth"], ("undershirt", "shirt")): f, _, r = kit.BVH(tx, tt).rays(X - nm * .004, nm, 0, .03); gap = np.where(f >= 0, r - .004, 9.); m = X[:, 2] < 1.66; print("  nearest to the %s: %.1f mm, %d points" % (name, 1e3 * gap[m].min(), (gap[m] < .005).sum())); w = np.maximum(w, np.clip(.0050 - gap, 0, .008) * ss((S["cov"] - .001) / .010) * m)
    w = np.maximum(w, smooth_w(w[:, None], S["T"], len(X), 2)[:, 0] * (S["cov"] > .001)); X -= nm * w[:, None]; print("  skin pushed below them: %d points, at most %.1f mm" % ((w > 1e-5).sum(), 1e3 * w.max()))
    w = .0014 * ss((S["hair"] - .004) / .010); g = C + "/hair.pkl"
    if os.path.exists(g):          # below the light mesh of its under layer as well, whose flat faces cut the skull's curve short
        for p in pickle.load(open(g, "rb")):
            if p["name"] == "hair_under": f, _, r = kit.BVH(p["x"], p["t"]).rays(X - nm * .007, nm, 0, .010); w = np.maximum(w, np.where(f >= 0, np.clip(.0090 - r, 0, .0045), 0) * ss((S["hair"] - .003) / .006) * (X[:, 1] > -.10)); w = np.maximum(w, smooth_w(w[:, None], S["T"], len(X), 2)[:, 0])
    X -= nm * w[:, None]; print("  scalp sunk by at most %.1f mm" % (1e3 * w.max())); S["X"] = X; return S

def head_share(x):
    """1 where the skin follows the head alone: chin, jaw, everything from the mouth's height up, ears and skull. It fades over 7.5 cm down the throat and, hidden by collar and hair, over 4 cm at the nape"""
    k = ss((x[:, 1] + .070) / .090); hi = 1.605 + .367 * np.minimum(x[:, 1] + .12, .15); return ss((x[:, 2] - hi) / (.075 - .038 * k) + 1)
def weights(S, PA):
    """face, jaw and skull follow the head alone, as bone does; the neck bends; below it the skin has the field all clothes take theirs from (nearest bare skin), and that of undershirt and shirt where they lie on it, if they are there"""
    b = np.load(HERE + "/cache/body_L1.npz"); X, T = S["X"], S["T"]; W = b["W"].astype(float); t = b["tris"]; keep = np.zeros(len(NAMES)); keep[[IX[k] for k in TORSO]] = 1; h = IX["Head"]; f, w, _ = kit.BVH(b["co"].astype(float), t).closest(X); Wn = np.einsum("nk,nkb->nb", w, W[t[f]]); V = Wn * keep; s = V.sum(1, keepdims=True); N_ = np.zeros(len(NAMES)); N_[IX["Neck"]] = 1; V = np.where(s > .02, V / np.maximum(s, .02), N_)
    a = head_share(X)[:, None]; H = np.zeros(len(NAMES)); H[h] = 1; V = smooth_w(V, T, len(X), 10); R = V * (1 - a) + H * a; g = C + "/garments.pkl"; cov = S["covered"]; am = np.zeros(len(X))
    if os.path.exists(g):          # under undershirt and shirt the skin goes where they go, whatever the head does: the stiff collar follows neither head nor neck, and nape and jowls would come through it
        for nm in ("undershirt", "shirt"):
            tp = [p for p in pickle.load(open(g, "rb")) if p["name"] == nm]
            if not tp: continue
            x_ = np.concatenate([p["x"] for p in tp]); w_ = np.concatenate([p["W"] for p in tp]); o = np.cumsum([0] + [len(p["x"]) for p in tp]); t_ = np.concatenate([p["t"] + k for p, k in zip(tp, o)]); f, w, d = kit.BVH(x_, t_).closest(X); G = np.einsum("nk,nkb->nb", w, w_[t_[f]]); k = ss((cov + .022) / .040) * ss((.045 - d) / .020) * (1 - ss((X[:, 2] - 1.668) / .014)) * (1 - am); R = R + (G - R) * k[:, None]; am = am + k
        print("  %d points of the skin move with the light clothes" % (am > .5).sum())
    else: print("  no garments.pkl yet: the skin has the body's own weights")
    top = (a[:, 0] > .999) & (am < 1e-3); Q = smooth_w(R, T, len(X), 10); R = R + (Q - R) * (1 - .8 * am)[:, None] * ~top[:, None]; R[top] = H; return limit(R)

def eye_parts():
    """a plain shell of 208 triangles for each eye, flared behind the lids so that no gap opens at their corners; only a shimmer of it is ever seen through the glasses or past them"""
    o = []; w = np.zeros(len(NAMES)); w[IX["Head"]] = 1; th = np.radians([0, 11, 24, 34, 50, 66, 82, 99]); m = 16; ph = np.arange(m) * 2 * np.pi / m; an = np.r_[0, np.repeat(th[1:], m)]; az = np.r_[0, np.tile(ph, len(th) - 1)]; k = np.arange(m); n = (k + 1) % m; t = [np.c_[0 * k, 1 + n, 1 + k]]
    for i in range(len(th) - 2): a, b = 1 + i * m + k, 1 + i * m + n; t += [np.c_[a, b + m, a + m], np.c_[a, b, b + m]]
    t = np.concatenate(t).astype(np.int32); d = np.degrees(an); r = FC.R_EYE + .00085 * np.clip(1 - (d / 31) ** 2, 0, None) ** .9; r = r * (1 + .15 * ss((d - 74) / 25)); v = np.stack([r * np.sin(an) * np.cos(az), -r * np.cos(an), r * np.sin(an) * np.sin(az)], 1); q = .49 * d / 100; uv = np.stack([.5 + q * np.cos(az), .5 + q * np.sin(az)], -1); nn = unit(np.stack([np.sin(an) * np.cos(az), -np.cos(an), np.sin(an) * np.sin(az)], 1))
    for i, s in enumerate((1, -1)): c = (v + FC.EYE * (s, 1, 1)) * joints.SCALE + (0, 0, joints.LIFT); f = np.cross(c[t[:, 1]] - c[t[:, 0]], c[t[:, 2]] - c[t[:, 0]]); t_ = t if (f * nn[t[:, 0]]).sum() > 0 else t[:, [0, 2, 1]]; o.append(dict(name="eye_" + "lr"[i], group="Head", mat="skin", x=c, n=nn.copy(), t=t_, W=np.tile(w, (len(c), 1)), uv=uv[t_], isl=np.array(["eye_" + "lr"[i]] * len(t)), kind="eye"))
    return o

if __name__ == "__main__":
    t0 = time.time(); say = lambda *a: print("%5.1fs" % (time.time() - t0), *a, flush=True); PA, PT = a_pose(), t_pose(); S = sink(skin(PA)); X, T = S["X"], S["T"]; say("head: %d triangles, %d points, %d islands" % (len(T), len(X), S["isl"].max() + 1)); W = weights(S, PA); one = np.zeros(len(NAMES)); one[IX["Head"]] = 1
    P = [dict(name="head", group="Head", mat="skin", x=X, n=norm(X, T), W=W, t=T, uv=S["Uv"], isl=np.array(["head/%d" % i for i in S["isl"]]), kind="head", v_in=S["inn"], rest=S["rest"])] + eye_parts()
    for nm, x, t, u, isl, up in MO.parts(): P.append(dict(name=nm, group="Head", mat="skin", x=x, n=norm(x, t), W=np.tile(one, (len(x), 1)), t=t, uv=u, isl=isl, kind="mouth", up=up))
    say("mouth"); K = MO.add_shapes(P, PA, PT); say("shapes; lip points above %d, below %d" % tuple(K.n)); M = PK.layout(P, C + "/head_pack.pkl"); say("texture laid out")
    for p in P: p["x"] = np.asarray(p["x"], float); p["xt"], p["nt"] = to_t(p["x"], p["n"], p["W"], PA, PT)
    pickle.dump(dict(parts=P, M=M, hi=S["hi"]), open(C + "/head_state.pkl", "wb")); keep = ("name", "group", "mat", "x", "n", "W", "t", "auv", "xt", "nt", "sh", "sht", "v_jaw"); pickle.dump([{k: p[k] for k in keep if k in p} for p in P], open(C + "/head.tmp", "wb")); os.replace(C + "/head.tmp", C + "/head.pkl"); c = {}; [c.__setitem__(p["name"], c.get(p["name"], 0) + len(p["t"])) for p in P]; say(c, sum(c.values()))
