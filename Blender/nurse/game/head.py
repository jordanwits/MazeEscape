"""The nurse's light head: skin of head, neck and chest, eyes, teeth, gums, tongue, lashes, the five mouth shapes and all weights. See ../GAME.md; the way is the Drifter's (../../drifter/game.py, skin()).
    python head.py          writes cache/head.pkl (for assemble.py) and cache/head_state.pkl (what head_bake.py needs besides)
Order: head_marks.py once, head.py, assemble.py head --out=cache/game_head.pkl, tangents (TRIAL=_head), head_bake.py"""
import os, sys, pickle, time
os.environ.setdefault("OMP_NUM_THREADS", "2"); MY = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [MY, MY + "/..", MY + "/../kit"]
from game_base import *
import head_mouth as MO, head_pack as PK, face as FC
C = MY + "/cache"; FIN = HERE + "/cache/final"
TOL = eval(os.environ.get("HEAD", "(.0006, .00095, .0014)"))          # metres a flat face may sit off the sculpt before it is split, per size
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

def shallow(x, k=.45):
    """the crease between her breasts filled up by k, after the user's "bring that back just a little": every height keeps its outer shape (4 cm beside the middle), the middle comes forward"""
    a = np.abs(x[:, 0]); m = (a < .05) & (x[:, 1] < -.05) & (x[:, 2] > 1.30) & (x[:, 2] < 1.50); h = np.arange(1.30, 1.501, .004); r = m & (np.abs(a - .036) < .003); at = [r & (np.abs(x[:, 2] - z) < .004) for z in h]; h, ref = np.array([(z, x[q, 1].mean()) for z, q in zip(h, at) if q.any()]).T; ref = np.convolve(np.r_[ref[:1], ref[:1], ref, ref[-1:], ref[-1:]], np.ones(5) / 5, "valid")
    d = np.clip(x[m, 1] - np.interp(x[m, 2], h, ref), 0, None) * k * ss((.040 - a[m]) / .022) * ss((1.475 - x[m, 2]) / .035); x = x.copy(); x[m, 1] -= d; print("  crease filled by at most %.1f mm" % (1e3 * d.max())); return x

def sculpt():
    """the finished head in the A-pose by its sculpt's own point numbers, the numbers in the base body, the unwrap of the finished texture for every corner of the base's finest faces, and the finished mesh"""
    h = np.load(HERE + "/cache/head_hi.npz"); f = np.load(FIN + "/head_skin.npz"); t, T = h["tris"], f["tris"]; assert len(t) == len(T); x = np.zeros((len(h["co"]), 3)); x[t.ravel()] = f["co"].astype(float)[T.ravel()]; x = shallow(x); b = np.load(HERE + "/cache/base_L3.npz"); lp, st = b["loops"], b["start"]
    L = np.concatenate([np.stack([st, st + 1, st + 2], 1), np.stack([st, st + 2, st + 3], 1)]); key = lambda q: (q[:, 0].astype(np.int64) * 700001 + q[:, 1]) * 700001 % (2 ** 61 - 1) + q[:, 2]; a = key(lp[L]); o = np.argsort(a); g = o[np.searchsorted(a[o], key(h["idx"][t]))]; assert (lp[L[g]] == h["idx"][t]).all(); uv = np.full((len(lp), 2), np.nan); uv[L[g].ravel()] = f["uv"].astype(float)[T.ravel()]; return x, t, h["idx"], h["co"].astype(float), lp.reshape(-1, 4), uv.reshape(-1, 4, 2), f, T

def neckline():
    """the opening of the top, one closed curve in the A-pose, and the top itself (one layer)"""
    d = np.load(HERE + "/cache/top.npz"); c = d["co"]; w = d["wid"]; e = np.concatenate([c[w[d["edge|%s" % k]]] for k in ("front|neck_l", "front|neck_r", "back|neck")]); return e, c, d["tris"]

def fine(c):
    """how small faces have to be, in eighths of the coarse mesh's own; c: unit-scale rest points"""
    e = c - FC.EYE * np.where(c[:, :1] > 0, 1, -1) ** np.array([1, 0, 0]); fr = e[:, 1] < .004; r = np.linalg.norm(e, axis=1); dx, dz = e[:, 0] * np.sign(c[:, 0]), e[:, 2]; o = np.full(len(c), 8); ax = np.abs(c[:, 0]); y, z = c[:, 1], c[:, 2]
    o[(ax < .029) & (z > 1.450) & (z < 1.479) & (y < -.126)] = 4; o[(ax < .0205) & (z > 1.4890) & (z < 1.5100) & (y < -.132)] = 4; o[fr & ((dx / .0185) ** 2 + ((dz + .0005) / .0110) ** 2 < 1)] = 4; o[fr & ((dx / .0168) ** 2 + ((dz - .0040) / .0050) ** 2 < 1) & (r > .0118)] = 2; return o

def skin(PA):
    x, t, idx, rest, q3, u3, f, T3 = sculpt(); b0 = np.load(HERE + "/cache/base_L0.npz"); st, lp, tot = b0["start"], b0["loops"], b0["total"]; n0 = len(b0["co"]); first = np.cumsum(np.r_[0, np.where(tot == 4, 64, 48)])[:-1]; pat = np.load(HERE + "/../drifter/cache/grid_pattern.npy").ravel(); g = np.full(q3.max() + 1, -1); g[idx] = np.arange(len(idx)); bag = np.load(HERE + "/../drifter/cache/bag_faces.npz")["faces"]
    def grids(F): i = first[F][:, None] + np.arange(64); G = np.zeros((len(F), 81), np.int64); U = np.zeros((len(F), 81, 2)); G[:, pat] = q3[i].reshape(len(F), -1); U[:, pat] = u3[i].reshape(len(F), -1, 2); return G.reshape(-1, 9, 9), U.reshape(-1, 9, 9, 2)
    inn = g[np.unique(np.concatenate([q3[first[k]:first[k] + (64 if tot[k] == 4 else 48)].ravel() for k in bag]))]; assert (inn >= 0).all(); y = MO.lining(x, t, inn); print("  lining moved at most %.1f mm" % (1e3 * np.linalg.norm(y - x, axis=1).max())); rest = rest + (y - x) / joints.SCALE; x = y; n = norm(x, t); marks = np.load(C + "/head_marks.npz"); hair = marks["hair"]
    # what can be seen of the coarse faces, from anywhere outside, past top, cardigan and the hair's cap
    F = np.array([q for q in range(len(st)) if (g[lp[st[q]:st[q] + tot[q]]] >= 0).all()]); cor = [g[lp[st[q]:st[q] + tot[q]]] for q in F]; o = np.array([x[c].mean(0) for c in cor]); m = unit(np.array([n[c].mean(0) for c in cor])); e = np.load(FIN + "/head_eyes.npz"); cap = np.load(FIN + "/hair_cap.npz"); nl, tx, tt = neckline(); cg = np.load(HERE + "/cache/cardigan.npz"); L = [(x, t), (e["co"], e["tris"]), (cap["co"], cap["tris"]), (tx, tt), (cg["co"], cg["tris"])]; k = np.cumsum([0] + [len(q[0]) for q in L]); B = kit.BVH(np.concatenate([np.asarray(q[0], float) for q in L]), np.concatenate([q[1] + a for q, a in zip(L, k)])); see = np.zeros(len(F), int)
    for v in unit(np.random.default_rng(0).normal(size=(240, 3))): w = (m @ v) > .05; see[w] += B.rays(o[w] + m[w] * .0006, np.tile(v, (w.sum(), 1)), 0, .6)[0] < 0
    deep = np.array([hair[c].min() for c in cor]); see = (see > 4) | (deep > -.1) & (deep < .009); nb = {}; [nb.setdefault(int(c), []).append(i) for i, q in enumerate(cor) for c in q]; near = see.copy()
    for _ in range(2): near = np.array([any(near[j] for c in q for j in nb[int(c)]) for q in cor])
    NL = cKDTree(resample(nl, 600)); TB = kit.BVH(tx, tt); low = np.array([(NL.query(x[c])[0].min() > .027) for c in cor]); lin = np.isin(F, bag)
    # a face is under the top when it lies outside the opening: seen along the skin's normal the cloth covers it
    cov = TB.rays(o, m, 0, .06)[0] >= 0; cov |= (o[:, 2] < 1.50) & (np.abs(o[:, 0]) > .12) | (o[:, 1] > .03) & (o[:, 2] < 1.52)
    near &= ~(cov & low) & ~(deep > .017) & (o[:, 2] > 1.30); near |= lin; print("  %d of %d coarse faces are kept" % (near.sum(), len(F))); F = F[near]; lab = uv_islands(u3_coarse(u3, first, st, tot, lp, q3, len(b0["uv"])), st, tot, F)
    tri = F[tot[F] == 3]; ltri = lab[tot[F] == 3]; lab = lab[tot[F] == 4]; F = F[tot[F] == 4]; gr, gu = grids(F)
    # quadtree: big faces where the skin is smooth, small ones where the finest shapes are; neighbours of different size meet point to point
    cell = np.c_[np.arange(len(F)), np.zeros((len(F), 2), int)]; leaves = []; deep = np.isin(F, bag) & (MO.to_his(x[g[gr[:, 4, 4]]])[:, 1] > -.151)          # the lining of the mouth stays coarse behind the lips
    for s in (8, 4, 2):
        want = fine(rest[g[gr[cell[:, 0], cell[:, 1] + s // 2, cell[:, 2] + s // 2]]]); k = np.arange(s + 1); X_ = x[g[gr[cell[:, 0, None, None], cell[:, 1, None, None] + k[None, :, None], cell[:, 2, None, None] + k[None, None]]]]; a_ = (k / s)[None, :, None, None]; b_ = (k / s)[None, None, :, None]; flat = (1 - a_) * (1 - b_) * X_[:, :1, :1] + (1 - a_) * b_ * X_[:, :1, -1:] + a_ * b_ * X_[:, -1:, -1:] + a_ * (1 - b_) * X_[:, -1:, :1]
        hid = ss((hair[g[gr[cell[:, 0], cell[:, 1] + s // 2, cell[:, 2] + s // 2]]] - .002) / .004); tol = TOL[(8, 4, 2).index(s)] * (1 + 3 * hid); want = np.where(np.linalg.norm((X_ - flat).mean((1, 2)), axis=1) > tol, np.minimum(want, s // 2), want); want = np.where(deep[cell[:, 0]], 8, want); go = want < s; leaves += [(q, r, c, s) for q, r, c in cell[~go]]; h = s // 2; cell = np.concatenate([cell[go] + (0, i, j) for i in (0, h) for j in (0, h)])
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
    return dict(X=X, T=T, Uv=Uv, isl=I, ids=ids, rest=rest[g[ids]], inn=inner[ids], hair=hair[g[ids]], n_hi=n[g[ids]], hi=dict(x=x, t=t, rest=rest, inn=inn, T3=T3, uv=f["uv"].astype(float)), neck=nl, top=(tx, tt))
def u3_coarse(u3, first, st, tot, lp, q3, n):
    """the finished unwrap at the coarse faces' own corners"""
    o = np.zeros((n, 2))
    for q in range(len(st)):
        i = np.arange(first[q], first[q] + (64 if tot[q] == 4 else 48)); a = q3[i].ravel(); b = u3[i].reshape(-1, 2)
        if np.isnan(b[0, 0]): continue
        for k in range(tot[q]): o[st[q] + k] = b[np.nonzero(a == lp[st[q] + k])[0][0]]
    return o

def sink(S):
    """skin under the top lies 5 mm below it and comes back to its own place over the last centimetre before the neckline; the scalp sinks a little under the hair"""
    X, nm = S["X"].copy(), S["n_hi"]; d = np.load(FIN + "/top_cloth.npz"); B = kit.BVH(d["co"].astype(float), d["tris"]); tx, tt = S["top"]; TB = kit.BVH(tx, tt); NL = cKDTree(resample(S["neck"], 600)); dn = NL.query(X)[0]; low = X[:, 2] < 1.60; f, b, dd = TB.closest(X); nt = norm(tx, tt); v = X - np.einsum("nk,nkj->nj", b, tx[tt[f]]); nn = unit(np.einsum("nk,nkj->nj", b, nt[tt[f]])); s = (v * nn).sum(1); side = np.linalg.norm(v - s[:, None] * nn, axis=1); on = low & (side < .0035) & (dd < .04)          # straight under the cloth
    gap = B.closest(X)[2]; w = np.where(on, np.clip(.0055 - gap, 0, None) * ss((dn - .001) / .010), 0); S["covered"] = np.where(on, dn, -dn); X -= nm * w[:, None]; X -= nm * (.0014 * ss((S["hair"] - .004) / .010))[:, None]; print("  skin pushed below the top: %d points, at most %.1f mm; gap between them %.1f mm and more" % ((w > 1e-5).sum(), 1e3 * w.max(), 1e3 * gap[on].min())); S["X"] = X; return S

def weights(S, PA):
    """face, jaw and skull follow the head alone, as bone does; the neck bends; below the neckline the skin has the field all clothes take theirs from (nearest bare skin), and that of the light top itself if it is there"""
    b = np.load(HERE + "/cache/body_L1.npz"); X, T = S["X"], S["T"]; W = b["W"].astype(float); t = b["tris"]; keep = np.zeros(len(NAMES)); keep[[IX[k] for k in TORSO]] = 1; h = IX["Head"]; f, w, _ = kit.BVH(b["co"].astype(float), t).closest(X); Wn = np.einsum("nk,nkb->nb", w, W[t[f]]); V = Wn * keep; s = V.sum(1, keepdims=True); N_ = np.zeros(len(NAMES)); N_[IX["Neck"]] = 1; V = np.where(s > .02, V / np.maximum(s, .02), N_)
    a = ss((X[:, 2] - (1.605 + .367 * (X[:, 1] + .12)) + .050 - .014 * ss((X[:, 1] + .040) / .050)) / (.052 - .020 * ss((X[:, 1] + .040) / .050)))[:, None]; H = np.zeros(len(NAMES)); H[h] = 1; R = V * (1 - a) + H * a; g = C + "/garments.pkl"; cov = S["covered"]; am = np.zeros(len(X))
    if os.path.exists(g):          # next to top and cardigan the skin goes where they go: else the nape comes through the collar when the head tips back
        for nm, c in (("top", ss((cov + .055) / .058) * (X[:, 2] < 1.60)), ("cardigan", 1.)):
            tp = [p for p in pickle.load(open(g, "rb")) if p["name"] == nm]
            if not tp: continue
            x_ = np.concatenate([p["x"] for p in tp]); w_ = np.concatenate([p["W"] for p in tp]); o = np.cumsum([0] + [len(p["x"]) for p in tp]); t_ = np.concatenate([p["t"] + k for p, k in zip(tp, o)]); f, w, d = kit.BVH(x_, t_).closest(X); G = np.einsum("nk,nkb->nb", w, w_[t_[f]]); k = c * ss((.075 - d) / .03) if nm == "top" else ss((.042 - d) / .034) * (X[:, 2] > 1.52); k = k * (1 - a[:, 0]) * (1 - am); R = R + (G - R) * k[:, None]; am = am + k
        print("  %d points of the skin move with the light clothes" % (am > .5).sum())
    else: print("  no garments.pkl yet: the skin has the body's own weights")
    m = ((1 - a[:, 0]) * (a[:, 0] < .999))[:, None]; Q = smooth_w(R, T, len(X), 10); R = R + (Q - R) * np.where(m > 0, 1, 0) * (1 - .8 * am)[:, None]; R[a[:, 0] > .999] = H; return limit(R)

def eye_parts():
    """a globe of 640 triangles for each eye; its points at the outer corner run out below the lids, as on the Drifter, so no black wedge opens there"""
    o = []; w = np.zeros(len(NAMES)); w[IX["Head"]] = 1
    for i, s in enumerate((1, -1)):
        v, t, an, az = eye_corner(*FC.eye_ball(rings=18, segs=22), s); t = t[np.degrees(an[t]).min(1) < 88]; u, inv = np.unique(t, return_inverse=True); t = inv.reshape(-1, 3).astype(np.int32); v, an, az = v[u], an[u], az[u]; mid = FC.EYE * (s, 1, 1); c = (v + mid) * joints.SCALE + (0, 0, joints.LIFT); m = mid * joints.SCALE + (0, 0, joints.LIFT); f = np.cross(c[t[:, 1]] - c[t[:, 0]], c[t[:, 2]] - c[t[:, 0]]); w_ = (f * (c[t].mean(1) - m)).sum(1) < 0; t[w_] = t[w_][:, [0, 2, 1]]; n = norm(c, t); d = c - m; r = np.linalg.norm(d, axis=1); k = (np.degrees(an) > 38) & (np.abs(r - np.median(r[np.degrees(an) > 38])) < .0001); n[k] = d[k] / r[k][:, None]
        q = .49 * np.degrees(np.minimum(an, np.radians(99))) / 100; uv = np.stack([.5 + q * np.cos(az), .5 + q * np.sin(az)], -1); o.append(dict(name="eye", group="Head", mat="skin", x=c, n=n, t=t, W=np.tile(w, (len(c), 1)), uv=uv[t], isl=np.array(["eye_" + "lr"[i]] * len(t)), kind="eye"))
    return o
CORNER = eval(os.environ.get("CORNER", "((-6.5, (.0121, -.0026), (.0138, .0018)), (187.5, (.0121, -.0026), (.0138, .0018)))"))
def eye_corner(v, t, an, az, s):
    """the globe is turned about its axis until one row of points runs exactly into the outer corner, and its two outermost points there are drawn out below the lids"""
    aim, near, tip = CORNER[s < 0]; off = np.radians(aim) - 2 * np.pi / 22 * round(np.radians(aim) / (2 * np.pi / 22)); c, k = np.cos(off), np.sin(off); v = np.c_[v[:, 0] * c - v[:, 2] * k, v[:, 1], v[:, 0] * k + v[:, 2] * c]; az = az + off; d = np.degrees(an); on = np.abs((az - np.radians(aim) + np.pi) % (2 * np.pi) - np.pi) < .01; r = np.array([np.cos(np.radians(aim)), 0, np.sin(np.radians(aim))])
    for lo, hi, (out, deep) in ((70, 80, near), (95, 105, tip)): i = np.nonzero(on & (d > lo) & (d < hi))[0]; assert len(i) == 1; v[i] = r * out + (0, deep, 0)
    return v, t, an, az

if __name__ == "__main__":
    t0 = time.time(); say = lambda *a: print("%5.1fs" % (time.time() - t0), *a, flush=True); PA, PT = a_pose(), t_pose(); S = sink(skin(PA)); X, T = S["X"], S["T"]; say("head: %d triangles, %d points, %d islands" % (len(T), len(X), S["isl"].max() + 1)); W = weights(S, PA); one = np.zeros(len(NAMES)); one[IX["Head"]] = 1
    P = [dict(name="head", group="Head", mat="skin", x=X, n=norm(X, T), W=W, t=T, uv=S["Uv"], isl=np.array(["head/%d" % i for i in S["isl"]]), kind="head", v_in=S["inn"], rest=S["rest"])] + eye_parts()
    for nm, x, t, u, isl, up in MO.parts(): P.append(dict(name=nm, group="Head", mat="skin", x=x, n=norm(x, t), W=np.tile(one, (len(x), 1)), t=t, uv=u, isl=isl, kind="mouth", up=up))
    say("mouth"); K = MO.add_shapes(P, PA, PT); say("shapes; lip points above %d, below %d" % tuple(K.n)); M = PK.layout(P, C + "/head_pack.pkl"); say("texture laid out")
    import head_lashes as LA; P += LA.parts(P[0], PA, PT); say("lashes")
    for p in P: p["x"] = np.asarray(p["x"], float); p["xt"], p["nt"] = to_t(p["x"], p["n"], p["W"], PA, PT)
    pickle.dump(dict(parts=P, M=M, hi=S["hi"], neck=S["neck"]), open(C + "/head_state.pkl", "wb")); keep = ("name", "group", "mat", "x", "n", "W", "t", "auv", "xt", "nt", "sh", "sht"); pickle.dump([{k: p[k] for k in keep if k in p} for p in P], open(C + "/head.tmp", "wb")); os.replace(C + "/head.tmp", C + "/head.pkl"); c = {}; [c.__setitem__(p["name"], c.get(p["name"], 0) + len(p["t"])) for p in P]; say(c, sum(c.values()))
