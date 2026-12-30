"""Carries the sculpt over to the game mesh's textures. python bake.py [res] [skin cloth props]      (no res: skin 4096, the others 2048)
Writes cache/bk_<mat>_<res>/<field>.npy, one value per texel, row 0 = top of the picture:
  part u2 (0 = empty, else 1 + index into names.json), isl i2 (index into islands.json), pid i2 (cloth: pattern piece = index into names of the garment's npz; -1 elsewhere),
  P bind-pose place (m), rest unit-scale place on the UNSCULPTED body (skin only), uv metres on the flat cloth / along and round a hard part, Nl/T/sg the light mesh's raw corner frame, Nw the sculpt's normal,
  col the sculpt's own colour (linear), ao 1 = open, mask painted masks of the sculpt (names in masks.json; SIGNED ones are world metres, + = inside), k1, k2 curvature 1/m (fine 2.5 mm, broad 12 mm; cloth 9 and 30 mm; + = bulge),
  loc three numbers from the fine part: boots, laces = point in the boot's own space; mallet = point in the mallet's own space (z along the handle, x along the head); poms = yarn number (-1 core), depth 0 tip .. 1 core, 0; hair = 0 root .. 1 tip, lock number, tuft (0 left 1 right 2 back 3 top 4 core); teeth = 1 on the lower jaw, 0, 0"""
import os, sys, json, time, pickle
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
import body, kit
from surf import Surf
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C = HERE + "/cache/"; unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
HEAD_M = ("diamond", "brow", "cheek", "lip", "nose", "white", "wrinkle", "crack", "bald", "mouth", "rim", "ear"); HAND_M = ("nail", "vein", "knuckle", "crease", "paint"); MASKS = list(HEAD_M + HAND_M); SIGNED = ("diamond", "brow", "cheek", "lip", "nose", "white", "paint"); HAND_K = 1.464          # rest metres on the hand -> world
MATS = ("skin", "cloth", "props"); RES = dict(skin=4096, cloth=2048, props=2048); REACH = dict(poms=.020, hair=.018, boots=.007, laces=.006, teeth=.006, eyes=.004, mallet=.006)
FIELDS = dict(part=("u2", ()), isl=("i2", ()), pid=("i2", ()), P=("f4", (3,)), rest=("f4", (3,)), uv=("f4", (2,)), Nl=("f4", (3,)), T=("f4", (3,)), sg=("f4", ()), Nw=("f4", (3,)), col=("f4", (3,)), ao=("f4", ()), mask=("f4", (len(MASKS),)), k1=("f4", ()), k2=("f4", ()), loc=("f4", (3,)))

class Buffers:
    def __init__(s, mat, res, new=False):
        s.d = C + "bk_%s_%d/" % (mat, res); os.makedirs(s.d, exist_ok=True); s.res = res
        for k, (t, sh) in FIELDS.items(): f = s.d + k + ".npy"; setattr(s, k, np.lib.format.open_memmap(f, "w+", t, (res, res) + sh) if new else np.load(f, mmap_mode="r+"))

def interp(b, t, a): return np.einsum("nk,nk...->n...", b, a[t])
class Flesh:
    """light skin texel -> the sculpted body, by the texture coordinates both share"""
    def __init__(s):
        import assemble
        from slim import wedges; from game import islands
        d = np.load(C + "base_L3.npz"); q = d["loops"].reshape(-1, 4); u = d["uv"].astype(float).reshape(-1, 4, 2); co, _, W = assemble.flesh(); s.rest = d["co"].astype(float); s.x = body.bind().skin(co, W.astype(float)); s.t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int32); s.n = unit(kit.vertex_normals(s.x, s.t)); U = np.concatenate([u[:, [0, 1, 2]], u[:, [0, 2, 3]]])
        wed, uv, tri = wedges(s.t, U); s.lab = islands(tri, uv); s.B = kit.BVH(np.c_[U.reshape(-1, 2), np.repeat(s.lab, 3) * 2.0], np.arange(U.shape[0] * 3, dtype=np.int32).reshape(-1, 3)); s.M = np.zeros((len(s.x), len(MASKS)), np.float32)
        for f in ("d_head", "d_hands"):
            h = np.load(C + f + ".npz")
            for j, k in enumerate(MASKS):
                if "m_" + k in h.files: s.M[:, j] = h["m_" + k]          # signed distances: never a maximum with zero
    def __call__(s, uv0, lab, mm):
        t, b, _ = s.B.closest(np.c_[uv0, lab * 2.0]); T = s.t[t]; r = dict(P=interp(b, T, s.x), Nw=interp(b, T, s.n), rest=interp(b, T, s.rest), mask=interp(b, T, s.M)); import hands; h, M = hands.fine(T, b, mm * 1e3); r["h"] = h * HAND_K          # lines sharper than the sculpt's mesh can hold
        for k, v in M.items(): j = MASKS.index(k); r["mask"][:, j] = np.maximum(r["mask"][:, j], v)
        return r

def cloth_hi(name):
    s = Surf(name, fix=False); s = s.refine(2 if len(s.t) < 40000 else 1); return s, unit(kit.vertex_normals(s.co, s.t)), kit.BVH(np.c_[s.uv, s.pid * 10.0], s.ptri)

class Hard:
    """the fine version of a hard part file, every array loaded once"""
    def __init__(s, name):
        if name == "mallet":
            import mallet; ps = mallet.build("hi"); o = np.cumsum([0] + [len(p["co"]) for p in ps]); x = np.concatenate([p["co"] for p in ps]).astype(float); s.names = [p["name"] for p in ps]; s.t = np.concatenate([np.asarray(p["tris"]) + a for p, a in zip(ps, o)]).astype(np.int32); part = np.repeat(np.arange(len(ps)), np.diff(o)); s.loc = x; s.col = np.load(C + "mallet_hi.npz")["col"]; s.x = to_bind(x)
        else:
            f = np.load(C + name + ".npz"); s.names = [str(n) for n in f["names"]]; s.t = f["tris"]; part = f["part"].astype(int); s.x = f["co"].astype(float); s.col = f["col"].astype(float); n = len(s.x); z = np.zeros(n)
            if name == "eyes": B = body.bind(); j = body.IX["Head"]; s.x = s.x @ B.A[j].T + B.t[j]
            s.loc = f["loc"].astype(float) if "loc" in f.files else np.c_[f["yarn"], f["deep"], z] if name == "poms" else np.c_[f["along"], part, np.array(["LRBTC".index(q) for q in f["tuft"]])[part]] if name == "hair" else np.c_[f["jaw"], z, z] if "jaw" in f.files else np.zeros((n, 3))
        s.tp = part[s.t[:, 0]]
    def part(s, name): T = s.t[s.tp == s.names.index(name)]; u, inv = np.unique(T, return_inverse=True); return s.x[u], inv.reshape(-1, 3).astype(np.int32), s.col[u], s.loc[u]

def to_bind(x):
    """the mallet's own space -> where it lies in the right fist in the bind pose"""
    import rigbones as R; return R.mallet_to_bind(x)

def ao(X, T, P, N): return kit.BVH(X, T).ao(P + N * .004, N, 56, .003, .30)

def bake(mat, res, G, Tan):
    from game import untextured
    t0 = time.time(); say = lambda s: print("  %s: %s %.1fs" % (mat, s, time.time() - t0), flush=True); buf = Buffers(mat, res, True); names = [p["name"] for p in G["parts"]]; isn = sorted({str(q) for p in G["parts"] if p["mat"] == mat for q in np.unique(p["isl"])}); ix = {n: i for i, n in enumerate(isn)}
    for f, v in (("names", names), ("masks", MASKS), ("islands", isn)): json.dump(v, open(buf.d + f + ".json", "w"))
    done = set(); o = np.cumsum([0] + [len(p["t"]) for p in G["parts"]]); A = []; U = []; I = []; S = []
    for i, p in enumerate(G["parts"]):          # one copy of every shared island
        if p["mat"] != mat: continue
        new = [q for q in np.unique(p["isl"]) if q not in done]; done |= set(new); k = np.isin(p["isl"], new) & ~untextured(p)          # what only closes a hole borrows its texels
        if k.any(): f = Tan[o[i]:o[i + 1]][k]; extra = p["uv0"][k] if "uv0" in p else p["uv"][k]; lab = np.repeat(p["lab"][k][:, None, None], 3, 1) if "lab" in p else np.zeros((k.sum(), 3, 1)); A.append(np.concatenate([p["x"][p["t"][k]], f, extra, lab], 2)); U.append(p["auv"][k]); I.append(np.full(k.sum(), i)); S.append(np.array([ix[str(q)] for q in p["isl"][k]]))
    A, U, I, S = (np.concatenate(a) for a in (A, U, I, S)); im, tid = kit.raster(U, A, res, res); ok = tid >= 0; tid = np.maximum(tid, 0); pid = np.where(ok, I[tid] + 1, 0); isl = np.where(ok, S[tid], -1)
    # a rim of a few texels round every island, so filtering never picks up the background
    d, (yy, xx) = distance_transform_edt(~ok, return_indices=True); rim = (d > 0) & (d <= max(3, res // 512)); yx = yy[rim], xx[rim]; im[rim] = im[yx]; pid[rim] = pid[yx]; isl[rim] = isl[yx]; lab = np.round(im[..., 12]); buf.part[:] = pid; buf.isl[:] = isl; buf.pid[:] = -1; buf.P[:] = im[..., :3]; buf.T[:] = im[..., 3:6]; buf.Nl[:] = im[..., 6:9]; buf.sg[:] = np.sign(im[..., 9]); buf.uv[:] = im[..., 10:12]; say("raster"); uv = np.array(im[..., 10:12]); del im, d, yy, xx, rim, tid
    m = pid > 0; mm0 = float(np.median(texel(buf, m)[m])); fl = None; hi = {}
    for i, p in enumerate(G["parts"]):
        if p["mat"] != mat: continue
        k = pid == i + 1; src = p["src"]
        if not k.any(): continue
        if src[0] == "flesh":
            fl = fl or Flesh(); r = fl(uv[k].astype(float), lab[k].astype(float), mm0); [getattr(buf, a).__setitem__(k, r[a]) for a in ("Nw", "rest", "mask", "P")]; fine = np.zeros((res, res)); fine[k] = r["h"]
            if fine.any():
                from paint import bump
                y, x = np.nonzero(fine); w = slice(max(y.min() - 4, 0), y.max() + 5), slice(max(x.min() - 4, 0), x.max() + 5); buf.Nw[w][k[w]] = bump(np.asarray(buf.P[w], float), unit(np.asarray(buf.Nw[w], float)), fine[w], k[w])[k[w]]
            continue
        if src[0] == "cloth": hi[src[1]] = hi.get(src[1]) or cloth_hi(src[1]); s, n, B = hi[src[1]]; t, b, _ = B.closest(np.c_[uv[k].astype(float), lab[k] * 10.0]); buf.Nw[k] = interp(b, s.t[t], n); buf.P[k] = interp(b, s.t[t], s.co); buf.pid[k] = lab[k]; continue
        hi[src[0]] = hi.get(src[0]) or Hard(src[0]); x, T, col, loc = hi[src[0]].part(src[1]); P = buf.P[k].astype(float); N = unit(buf.Nl[k].astype(float)); n = unit(kit.vertex_normals(x, T)); B = kit.BVH(x, T); reach = REACH[src[0]]; t, b, r = B.rays(P + N * reach, -N, 0, reach * 2.4); bad = t < 0; bad[~bad] = (interp(b[~bad], T[t[~bad]], n) * N[~bad]).sum(1) < .05
        if bad.any(): t[bad], b[bad], _ = B.closest(P[bad])
        nw = unit(interp(b, T[t], n)); back = (nw * N).sum(1) < .12; nw[back] = N[back]; buf.Nw[k] = nw; buf.P[k] = P if src[0] == "poms" or src[1] in LOCKS(G) else interp(b, T[t], x); buf.col[k] = interp(b, T[t], col); buf.loc[k] = loc[T[t, b.argmax(1)]] if src[0] in ("poms",) else interp(b, T[t], loc)
        if bad.mean() > .02: print("    %s: %.1f%% of the texels found the sculpt only by nearness" % (p["name"], bad.mean() * 100))
    soften(buf, isn, names); say("sculpt carried over")
    # shadowing by everything together, from the light mesh: only broad shapes, the fine ones come from the curvature. The mallet moves in his hands: it neither shadows him nor is it shadowed
    st = 2 if res > 1024 else 1; st = 4 if res > 2048 else st; a_ = np.zeros((len(range(0, res, st)),) * 2, np.float32); w = np.zeros_like(a_); g = m[::st, ::st]; N = unit(np.asarray(buf.Nw[::st, ::st], float) + .6 * unit(np.asarray(buf.Nl[::st, ::st], float))); P = np.asarray(buf.P[::st, ::st], float); mal = np.array([False] + [p["src"][0] == "mallet" for p in G["parts"]])[pid[::st, ::st]]
    for own in (False, True):
        q = g & (mal == own); ps = [p for p in G["parts"] if (p["src"][0] == "mallet") == own]
        if q.any(): oo = np.cumsum([0] + [len(p["x"]) for p in ps]); a_[q] = ao(np.concatenate([p["x"] for p in ps]), np.concatenate([p["t"] + a for p, a in zip(ps, oo)]), P[q], N[q]); w[q] = 1
    a_ = gaussian_filter(a_, .8) / np.maximum(gaussian_filter(w, .8), 1e-3); buf.ao[:] = np.repeat(np.repeat(a_, st, 0), st, 1)[:res, :res] * m; say("shadowing"); mm = texel(buf, m)
    for key, sig in ((("k1", .009), ("k2", .030)) if mat == "cloth" else (("k1", .0025), ("k2", .012))):          # cloth: the simulated folds run along the net of its triangles, finer than this one sees the net
         getattr(buf, key)[:] = curvature(buf, m, sig, mm)          # from the sculpt's normals, inside every island
    say("done, %.2f mm a texel (median)," % (np.median(mm[m]) * 1e3))

def LOCKS(G): return [p["src"][1] for p in G["parts"] if p["src"][0] == "hair" and "core" not in p["name"]]
KEEP, ROUND = dict(core=.34, lock=.16, pom=0.), .50
def soften(buf, isn, names):
    """The combed grooves of the hair and the 1500 yarn ends of a pompom are finer than the texels here: under a lamp they turn hair into carved wood and wool into minced meat. So these two get the soft normals of the light mesh with only a share KEEP of the sculpt's unevenness; single hairs and threads come from the painter's relief.
    The light lock is a three-sided stick: its normals are taken from nearer to the middle of the same face (ROUND), a gently rounded ribbon"""
    from scipy.spatial import cKDTree
    isl, part = np.asarray(buf.isl), np.asarray(buf.part); box = lambda m: (lambda y, x: np.s_[max(y.min() - 9, 0):y.max() + 10, max(x.min() - 9, 0):x.max() + 10])(*np.nonzero(m))
    for i, q in enumerate(isn):
        if not q.startswith("hair:"): continue
        import hair as Hr
        m = (isl == i) & (part > 0); w = box(m); m = m[w]; N, L, uv = (np.asarray(getattr(buf, k)[w][m], float) for k in ("Nw", "Nl", "uv")); N, L = unit(N), unit(L)
        if "lock" in q: e = Hr.SHAPES[q[5:]][0] * .001 * 2.35 / 2; mid = np.where(uv[:, 0] < e, .5, 1.5) * e; L = L[cKDTree(uv).query(np.c_[mid + (uv[:, 0] - mid) * ROUND, uv[:, 1]])[1]]
        buf.Nw[w][m] = unit(L + KEEP["core" if "core" in q else "lock"] * N * np.maximum((N * L).sum(-1, keepdims=True), 0))
    for i, q in enumerate(names):
        m = part == i + 1
        if q[:4] != "pom_" or not m.any() or q.endswith("lock0"): continue
        w = box(m); m = m[w]; L = np.asarray(buf.Nl[w], float); buf.Nw[w][m] = unit(np.dstack([gaussian_filter(L[..., k] * m, 4.) for k in range(3)]) + 1e-9)[m]

def texel(buf, m):
    """metres per texel, everywhere"""
    P = np.asarray(buf.P); dx = np.linalg.norm(np.diff(P, axis=1, append=P[:, -1:]), axis=2); dy = np.linalg.norm(np.diff(P, axis=0, append=P[-1:]), axis=2); part = np.asarray(buf.isl); same = (part == np.roll(part, -1, 1)) & (part == np.roll(part, -1, 0)) & m; v = np.where(same & (np.maximum(dx, dy) < .02), np.sqrt(np.maximum(dx * dy, 1e-12)), np.nan); w = ~np.isnan(v); g = lambda a: gaussian_filter(a.astype(np.float32), 6); return np.where(m, g(np.where(w, v, 0)) / np.maximum(g(w), 1e-3), 0)

def curvature(buf, m, sig, mm):
    s = float(sig / np.median(mm[m])); w = m.astype(np.float32); P, N = np.asarray(buf.P), np.asarray(buf.Nw); g = lambda a: gaussian_filter(a.astype(np.float32), s); W = np.maximum(g(w), 1e-3); h = 0; far = 0; nl = np.maximum(np.linalg.norm(N, axis=2), 1e-9)
    for k in range(3): d = P[..., k] - g(P[..., k] * w) / W; h = h + d * N[..., k] / nl; far = far + d * d
    return h * 2 / sig ** 2 * m * (np.sqrt(far) < 6 * sig)

if __name__ == "__main__":
    a = sys.argv[1:]; res = int(a.pop(0)) if a and a[0].isdigit() else 0; G = pickle.load(open(C + "game.pkl", "rb")); Tan = np.load(C + "tangents.npy"); assert len(Tan) == sum(len(p["t"]) for p in G["parts"]), "run rig.py tangents again"
    for mat in (a or MATS): bake(mat, res or RES[mat], G, Tan)
