"""Carries the sculpt over to the game mesh's textures. python bake.py [res=2048]
Writes cache/bk_<mat>_<res>/<field>.npy, one value per texel, row 0 = top of the picture:
  part u2 (0 = empty, else 1 + index into names.json), P bind-pose place (m), rest unit-scale body place (flesh only), uv pattern metres, Nl/T/sg the light mesh's raw corner frame,
  Nw the sculpt's normal, col the sculpt's own colour (linear), ao 1 = open, mask up to 12 painted masks of the sculpt (names in masks.json), k1, k2 curvature 1/m (fine 2.5 mm, broad 12 mm; + = bulge)"""
import os, sys, json, time, pickle
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
import body, kit, rigbones as R
from surf import Surf
HERE = R.HERE; C = R.C_; unit = R.unit; HEAD_M = ("burn", "rope", "ear", "scar", "stitch", "mouth", "rim"); DET_M = ("nail", "scar", "callus", "vein", "crack", "fold")
FIELDS = dict(part=("u2", ()), P=("f4", (3,)), rest=("f4", (3,)), uv=("f4", (2,)), Nl=("f4", (3,)), T=("f4", (3,)), sg=("f4", ()), Nw=("f4", (3,)), col=("f4", (3,)), ao=("f4", ()), mask=("f4", (12,)), k1=("f4", ()), k2=("f4", ()))
MASKS = ["burn", "rope", "ear", "scar", "stitch", "mouth", "rim", "nail", "callus", "vein", "crack", "fold"]

class Buffers:
    def __init__(s, mat, res, new=False):
        s.d = C + "bk_%s_%d/" % (mat, res); os.makedirs(s.d, exist_ok=True); s.res = res
        for k, (t, sh) in FIELDS.items(): f = s.d + k + ".npy"; setattr(s, k, np.lib.format.open_memmap(f, "w+", t, (res, res) + sh) if new else np.load(f, mmap_mode="r+"))

def interp(b, t, a): return np.einsum("nk,nk...->n...", b, a[t])
class Flesh:
    def __init__(s):
        import assemble, motion
        d = np.load(C + "base_L3.npz"); q = d["loops"].reshape(-1, 4); u = d["uv"].astype(float).reshape(-1, 4, 2); co, _, W = assemble.flesh(); s.rest = np.load(C + "base_L3.npz")["co"].astype(float); s.x = body.bind().skin(co, W.astype(float)); s.t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int32); s.n = unit(kit.vertex_normals(s.x, s.t)); U = np.concatenate([u[:, [0, 1, 2]], u[:, [0, 2, 3]]])
        from slim import wedges; from game import islands
        wed, uv, tri = wedges(s.t, U); lab = islands(tri, uv, wed); s.uvp = np.c_[U.reshape(-1, 2), np.repeat(lab, 3) * 2.0]; s.B = kit.BVH(s.uvp, np.arange(len(s.uvp), dtype=np.int32).reshape(-1, 3)); s.lab = lab; h = np.load(C + "d_head.npz"); e = np.load(C + "d_detail.npz"); M = np.zeros((len(s.x), 12), np.float32)
        for f, ks in ((h, HEAD_M), (e, DET_M)):
            for k in ks:
                if "m_" + k in f.files: M[:, MASKS.index(k)] = np.maximum(M[:, MASKS.index(k)], f["m_" + k])
        s.M = M; s.col = np.load(C + "hd_col.npy") if os.path.exists(C + "hd_col.npy") else None
    def __call__(s, uv0, lab):
        t, b, d = s.B.closest(np.c_[uv0, lab * 2.0]); T = s.t[t]; r = dict(P=interp(b, T, s.x), Nw=interp(b, T, s.n), rest=interp(b, T, s.rest), mask=interp(b, T, s.M), h=np.zeros(len(t)))
        for mod, ks in (("detail", DET_M), ("head", HEAD_M)):          # lines sharper than the sculpt's mesh can hold
            m = __import__(mod)
            if not hasattr(m, "fine"): continue
            h, M = m.fine(t, b); r["h"] += h * 1.77
            for k in ks:
                if k in M: j = MASKS.index(k); r["mask"][:, j] = np.maximum(r["mask"][:, j], M[k])
        return r

def cloth_hi(name):
    s = Surf("cloth_" + name, fix=False); s = s.refine(2 if len(s.t) < 40000 else 0); n = unit(kit.vertex_normals(s.co, s.t)); B = kit.BVH(np.c_[s.uv, s.pid * 10.0], s.ptri); return s, n, B

def put(buf, key, m, v): getattr(buf, key)[m] = v

def bake(mat, res, G, Tan):
    t0 = time.time(); buf = Buffers(mat, res, True); names = [p["name"] for p in G["parts"]]; json.dump(names, open(buf.d + "names.json", "w")); json.dump(MASKS, open(buf.d + "masks.json", "w")); done = set(); o = np.cumsum([0] + [len(p["t"]) for p in G["parts"]]); fl = None; hi = {}
    sel = []; A = []; U = []; I = []
    for i, p in enumerate(G["parts"]):          # one copy of every shared island
        if p["mat"] != mat: continue
        new = [q for q in np.unique(p["isl"]) if q not in done]; done |= set(new); k = np.isin(p["isl"], new)
        if k.any(): f = Tan[o[i]:o[i + 1]][k]; extra = p["uv0"][k] if "uv0" in p else p["uv"][k]; lab = np.repeat(p["lab"][k][:, None, None], 3, 1) if "lab" in p else np.zeros((k.sum(), 3, 1)); A.append(np.concatenate([p["x"][p["t"][k]], f, extra, lab], 2)); U.append(p["auv"][k]); I.append(np.full(k.sum(), i))
    A, U, I = np.concatenate(A), np.concatenate(U), np.concatenate(I); im, tid = kit.raster(U, A, res, res); ok = tid >= 0; pid = np.where(ok, I[np.maximum(tid, 0)] + 1, 0)
    # a rim of a few texels round every island, so filtering never picks up the background
    d, (yy, xx) = distance_transform_edt(~ok, return_indices=True); rim = (d > 0) & (d <= max(3, res // 512)); im[rim] = im[yy[rim], xx[rim]]; pid[rim] = pid[yy[rim], xx[rim]]; buf.part[:] = pid; buf.P[:] = im[..., :3]; buf.T[:] = im[..., 3:6]; buf.Nl[:] = im[..., 6:9]; buf.sg[:] = np.sign(im[..., 9]); buf.uv[:] = im[..., 10:12]; print("  %s: raster %.1fs" % (mat, time.time() - t0), flush=True); lab = im[..., 12]
    for f in ("iron", "wraps"):
        if any(p["src"][0] == f and p["mat"] == mat for p in G["parts"]): hi[f] = np.load(C + f + ".npz")
    eye = np.load(C + "eyes.npz")
    for i, p in enumerate(G["parts"]):
        if p["mat"] != mat: continue
        m = pid == i + 1; k = m.sum()
        if not k: continue
        P = buf.P[m].astype(float); N = unit(buf.Nl[m].astype(float)); src = p["src"]
        if src[0] == "flesh":
            fl = fl or Flesh(); r = fl(im[..., 10:12][m].astype(float), np.round(lab[m]).astype(float)); [put(buf, a, m, r[a]) for a in ("Nw", "rest", "mask")]; buf.P[m] = r["P"]; fine = np.zeros((res, res)); fine[m] = r["h"]
            from paint import bump
            buf.Nw[m] = bump(np.asarray(buf.P, float), unit(np.asarray(buf.Nw, float)), fine, m)[m]; continue
        if src[0] == "cloth": s, n, B = hi.setdefault(src[1], None) or cloth_hi(src[1]); q = np.round(lab[m]) * 10.0; t, b, _ = B.closest(np.c_[im[..., 10:12][m].astype(float), q]); buf.Nw[m] = interp(b, s.t[t], n); buf.P[m] = interp(b, s.t[t], s.co); continue
        if src[0] == "eyes": P_ = body.bind(); j = body.IX["Head"]; x = eye["co"].astype(float) @ P_.A[j].T + P_.t[j]; h = dict(co=x, col=eye["col"]); g = (eye["part"][eye["tris"]] == src[1]).all(1); T = eye["tris"][g]
        else:
            h = hi[src[0]]; j = list(h["names"]).index(src[1]); key = src[0] + "_p"; pt = hi.setdefault(key, h["part"]); tr = hi.setdefault(src[0] + "_t", h["tris"]); tp = hi.setdefault(src[0] + "_tp", pt[tr[:, 0]]); T = tr[tp == j]; co = hi.setdefault(src[0] + "_x", h["co"].astype(float)); h = dict(co=co, col=hi.setdefault(src[0] + "_c", h["col"].astype(float)))
        u, inv = np.unique(T, return_inverse=True); T = inv.reshape(-1, 3).astype(np.int32); x = h["co"][u]; n = unit(kit.vertex_normals(x, T)); B = kit.BVH(x, T); reach = .022 if p["name"].startswith("wrap") else .007; t, b, r = B.rays(P + N * reach, -N, 0, reach * 2.4); bad = t < 0; bad[~bad] = (interp(b[~bad], T[t[~bad]], n) * N[~bad]).sum(1) < .05
        if bad.any(): t[bad], b[bad], _ = B.closest(P[bad])
        nw = interp(b, T[t], n); back = (unit(nw) * N).sum(1) < .12; nw[back] = N[back]; buf.Nw[m] = nw; buf.P[m] = interp(b, T[t], x); buf.col[m] = interp(b, T[t], h["col"][u])
    m = pid > 0; print("  %s: sculpt carried over %.1fs" % (mat, time.time() - t0), flush=True)
    # shadowing by everything together, from the light mesh: only broad shapes, the fine ones come from the curvature
    X = [p["x"] for p in G["parts"]]; oo = np.cumsum([0] + [len(x) for x in X]); B = kit.BVH(np.concatenate(X), np.concatenate([p["t"] + a for p, a in zip(G["parts"], oo)])); st = 2 if res > 1024 else 1; mm = np.zeros_like(m); mm[::st, ::st] = m[::st, ::st]; N = unit(buf.Nw[mm].astype(float) + .6 * unit(buf.Nl[mm].astype(float))); a = B.ao(buf.P[mm].astype(float) + N * .004, N, 56, .003, .30); im = np.zeros((res // st, res // st), np.float32); w = m[::st, ::st].astype(np.float32); im[w > 0] = a; im = gaussian_filter(im, .8) / np.maximum(gaussian_filter(w, .8), 1e-3); buf.ao[:] = np.repeat(np.repeat(im, st, 0), st, 1) * m; print("  %s: shadowing %.1fs" % (mat, time.time() - t0), flush=True)
    # curvature from the sculpt's normals, inside every island
    mm_ = texel(buf, m)
    for key, sig in (("k1", .0025), ("k2", .012)): getattr(buf, key)[:] = curvature(buf, m, sig, mm_)
    print("  %s: done %.1fs, %.2f mm a texel (median)" % (mat, time.time() - t0, np.median(mm_[m]) * 1e3), flush=True)

def texel(buf, m):
    """metres per texel, everywhere"""
    P = np.asarray(buf.P); dx = np.linalg.norm(np.diff(P, axis=1, append=P[:, -1:]), axis=2); dy = np.linalg.norm(np.diff(P, axis=0, append=P[-1:]), axis=2); part = np.asarray(buf.part); same = (part == np.roll(part, -1, 1)) & (part == np.roll(part, -1, 0)) & m; v = np.where(same & (np.maximum(dx, dy) < .02), np.sqrt(np.maximum(dx * dy, 1e-12)), np.nan); w = ~np.isnan(v); g = lambda a: gaussian_filter(a.astype(np.float32), 6); return np.where(m, g(np.where(w, v, 0)) / np.maximum(g(w), 1e-3), 0)

def curvature(buf, m, sig, mm):
    s = float(sig / np.median(mm[m])); w = m.astype(np.float32); P, N = np.asarray(buf.P), np.asarray(buf.Nw); g = lambda a: gaussian_filter(a.astype(np.float32), s); W = np.maximum(g(w), 1e-3); D = np.stack([g(P[..., k] * w) / W for k in range(3)], -1); M = np.stack([g(N[..., k] * w) / W for k in range(3)], -1); h = ((P - D) * (N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9))).sum(2); return h * 2 / sig ** 2 * m * (np.linalg.norm(P - D, axis=2) < 6 * sig)

if __name__ == "__main__":
    res = int(sys.argv[1]) if len(sys.argv) > 1 else 2048; G = pickle.load(open(C + "game.pkl", "rb")); Tan = np.load(C + "tangents.npy"); assert len(Tan) == sum(len(p["t"]) for p in G["parts"]), "run rig.py tangents again"
    for mat in (sys.argv[2:] or ("body", "cloth")): bake(mat, res, G, Tan)
