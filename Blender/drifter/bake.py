"""Transfers the sculpt onto the game mesh's textures. Every texel already knows its spot on the sculpt (pattern coordinate, grid
coordinate or face), so this is a lookup, not a ray cast.

bake.py cloth|skin <resolution>   ->  cache/bk_<mat>_<res>/*.npy   (geometry buffers that paint.py turns into the final maps)"""
from tailor import *
import pickle, cv2
from surf import Surf, heights
import detail as D, posed, pack, parts as PT, boots as BT, fringe as FG
from mixing import mixed
cv2.setNumThreads(4)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

def dpix(A, cov):
    """differences to the right and downwards that never reach across the edge of an island"""
    out = []; shp = (1,) * (A.ndim - 2); c = cov.reshape(cov.shape + shp)
    for ax in (1, 0):
        f = np.zeros_like(A); b = np.zeros_like(A); mf = np.zeros(c.shape, A.dtype); mb = np.zeros(c.shape, A.dtype); s0 = [slice(None)] * A.ndim; s1 = list(s0); s0[ax] = slice(0, -1); s1[ax] = slice(1, None); d = A[tuple(s1)] - A[tuple(s0)]; k0, k1 = tuple(s0[:2]) + (Ellipsis,), tuple(s1[:2]) + (Ellipsis,); m = (c[k1] & c[k0]).astype(A.dtype); f[tuple(s0)] = d * m; b[tuple(s1)] = d * m; mf[k0] = m; mb[k1] = m; out.append((f + b) / np.maximum(mf + mb, 1))
    return out

def bump(P, N, h, cov):
    """tilts the smooth normal by the height, using how the surface runs across the texture"""
    Px, Py = dpix(P, cov); hx, hy = dpix(h, cov); a, b = np.cross(Py, N), np.cross(N, Px); det = (Px * a).sum(-1); det = np.where(np.abs(det) < 1e-14, 1e-14, det); g = (hx[..., None] * a + hy[..., None] * b) / det[..., None]; l = np.linalg.norm(g, axis=-1, keepdims=True); return unit(N - g * np.minimum(1, 2.2 / np.maximum(l, 1e-9)))

def nearest(cov, *A):
    """spread values outwards from the covered texels"""
    d, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(cov); i = np.zeros(l.max() + 1, int); i[l[y, x]] = np.arange(len(y)); j = i[l]; return [a[y[j], x[j]] for a in A] + [d]

def to_ts(Nw, Nl, T, sg):
    """world normal -> tangent space of the game mesh, undoing exactly what the shader does"""
    B = np.cross(Nl, T) * sg[..., None]; a, b, c = np.cross(B, Nl), np.cross(Nl, T), np.cross(T, B); det = (T * a).sum(-1); s = np.sign(det); t = np.stack([(Nw * a).sum(-1), (Nw * b).sum(-1), (Nw * c).sum(-1)], -1) * s[..., None]; t = unit(t); l = np.hypot(t[..., 0], t[..., 1]); k = np.where(t[..., 2] < 0, 1., l); k = np.where(k < .62, k, .62 + .26 * np.tanh((k - .62) / .26)); f = k / np.maximum(l, 1e-9); return np.stack([t[..., 0] * f, t[..., 1] * f, np.sqrt(np.maximum(1 - (l * f) ** 2, .05))], -1)          # beyond some 40 degrees the tilt is held back: a normal lying flat catches no light at all and shows as a black spot

TRIAL = os.environ.get("TRIAL", "")          # TRIAL=_x: bake cache/game_x.pkl beside the real one, MOUTH=_t with a trial mouth
class Buffers:
    F = dict(part=(1, "u1"), q=(2, "f4"), P=(3, "f4"), Nw=(3, "f2"), ts=(3, "f4"), h=(1, "f4"), ao=(1, "f2"), thread=(1, "f2"), gap=(1, "f2"), rub=(1, "f2"), tone=(1, "f2"), mat=(1, "u1"), rest=(3, "f4"))
    def __init__(self, mat, R, new=False, fields=None):
        self.R = R; self.dir = HERE + "/cache/bk_%s_%d%s" % (mat, R, TRIAL); os.makedirs(self.dir, exist_ok=True)
        for k, (c, t) in self.F.items():
            if fields and k not in fields: continue
            f = "%s/%s.npy" % (self.dir, k); sh = (R, R) if c == 1 else (R, R, c)
            if new: a = np.lib.format.open_memmap(f, "w+", t, sh)
            else: a = np.load(f, mmap_mode="r+") if os.path.exists(f) else None
            setattr(self, k, a)
    def flush(self): [getattr(self, k).flush() for k in self.F if getattr(self, k, None) is not None]

def corner_frames(G, Tan, i):
    """A-pose normal, tangent and sign at every triangle corner, as the skinned mesh will have them"""
    p = G["parts"][i]; q = Tan[str(i)]; M = p["M"][p["t"]]; T = unit(np.einsum("tcij,tcj->tci", M, q[..., :3])); return np.concatenate([p["n"][p["t"]], T, q[..., 6:7]], -1)

class Crop:
    """one island's window on the atlas, with the game mesh drawn into it"""
    def __init__(self, G, Tan, R, name, pad=6, only=None, tris=None, rect=None):
        self.R = R; U, A, K = [], [], []
        for i, p in enumerate(G["parts"]):
            m = p["isl"] == name
            if p["kind"] in ("share", "none") or not m.any() or (only and p["kind"] not in only): continue
            U.append(p["auv"][m]); A.append(corner_frames(G, Tan, i)[m]); K.append(np.full(m.sum(), 1.0 if p["kind"] == "rim" else 0.0));
            if p["kind"] in ("lining", "button", "string", "lace"): break
        if rect: w, h = rect; r = (np.array([[0, 0], [w, 0], [w, h], [0, 0], [w, h], [0, h]]) @ G["atlas_of"](name)[:, :2].T + G["atlas_of"](name)[:, 2]).reshape(2, 3, 2); U, A, K = [r], [np.concatenate([A[0][:1]] * 2)], [np.zeros(2)]          # a whole swatch, whatever parts of it are used
        U = np.concatenate(U); a = np.concatenate(A); k = np.concatenate(K); lo = np.floor(U.reshape(-1, 2).min(0) * R).astype(int) - pad; hi = np.ceil(U.reshape(-1, 2).max(0) * R).astype(int) + pad; lo = np.maximum(lo, 0); hi = np.minimum(hi, R); self.x0, self.x1, self.y0, self.y1 = (int(v) for v in (lo[0], hi[0], R - hi[1], R - lo[1])); self.w, self.h = self.x1 - self.x0, self.y1 - self.y0; self.lo, self.hi = lo, hi; self.U, self.tk = U, k
        o, t = self.raster(U, np.concatenate([a, np.repeat(k[:, None], 3, 1)[..., None]], -1)); self.cov = t >= 0; self.Nl, self.T, self.sg, self.rim = o[..., :3], o[..., 3:6], np.sign(o[..., 6]), self.cov & (o[..., 7] > .5); self.tid = t; M = G["atlas_of"](name); X, Y = np.meshgrid(np.arange(self.x0, self.x1) + .5, np.arange(self.y0, self.y1) + .5); at = np.stack([X / R, 1 - Y / R], -1); self.q = (at - M[:, 2]) @ np.linalg.inv(M[:, :2]).T; self.mm = 1 / np.sqrt(np.linalg.det(M[:, :2])) / R           # metres per texel
    def raster(self, U, A):
        u = (U * self.R - self.lo) / np.array([self.w, self.h]); return kit.raster(u, A, self.w, self.h)
    def put(self, B, code, **f):
        """write this window's covered texels (and a little margin) into the atlas"""
        d = cv2.distanceTransform((~self.cov).astype(np.uint8), cv2.DIST_L2, 5); m = (d < 5) & (np.asarray(B.part[self.y0:self.y1, self.x0:self.x1]) == 0); s = (slice(self.y0, self.y1), slice(self.x0, self.x1)); w = self.cov | m
        for k, v in f.items(): a = getattr(B, k); q = a[s]; q[w] = v[w]; a[s] = q
        q = B.part[s]; q[w] = code; B.part[s] = q

def smooth_q(self): return self.q.reshape(-1, 2)
CODE = {n: i + 1 for i, n in enumerate("jacket sleeve hoodie hood collar jeans boot sole hat lining lining_g lining_d hood_in button string lace head hand_l hand_r eye_l eye_r tooth gum tongue fray".split())}
def code(n): return CODE[n]

def flat_ts(h, mm):
    gy, gx = np.gradient(h, mm); return unit(np.stack([-gx, gy, np.ones_like(gx)], -1))

def occluders(G, skip=()):
    C, T, o = [], [], 0
    for n in ("jacket", "hoodie2", "hood", "collar", "jeans2"): q = np.load(HERE + "/cache/%s.npz" % n); C.append(q["co"]); T.append(q["tris"] + o); o += len(q["co"])
    for p in G["parts"]:
        if p["name"] in ("head", "hand_l", "hand_r", "hat", "cuff", "boot", "sole", "under", "strings", "eye") and p["name"] not in skip: C.append(p["x"]); T.append(p["t"] + o); o += len(p["x"])
    return np.concatenate(C), np.concatenate(T).astype(np.int32)

def ao_of(name, co, n, G, rays=96, tmax=.16):
    f = HERE + "/cache/ao_%s.npy" % name; key = np.array([len(co), float(int(__import__("hashlib").md5(np.round(np.asarray(co, float), 5).tobytes()).hexdigest()[:12], 16))]); k2 = f[:-4] + "_key.npy"
    if os.path.exists(f) and os.path.exists(k2) and np.array_equal(np.load(k2), key): return np.load(f)
    a = kit.BVH(*occluders(G)).ao(co, n, rays, .0016, tmax); np.save(f, a); np.save(k2, key); return a

MOMENTS = ("idle", "walk", "walk3", "run", "run3", "swing", "swing2", "swing3", "reach", "carry", "flash", "side")
def opened(name, co, a, G, rays=48, tmax=.16):
    """the sculpt was measured in the pose it is draped in, where arms and legs lie close together. With an arm raised the armpit stands open, and what was baked black there would look burnt: every spot gets the light it has in the moments in which it is most in the open. Measured coarsely on the light mesh; the folds keep their own shading"""
    if "open" not in G:
        import poses; b_ = [i for i, p in enumerate(G["parts"]) if p["name"] in ("jacket", "hoodie", "jeans", "hood", "collar", "head", "hat", "cuff", "hand_l", "hand_r", "boot")]; sel = [i for i in b_ if G["parts"][i]["name"] in ("jacket", "hoodie", "jeans")]; A = []
        for k in (None,) + MOMENTS:
            X = [(p["x"], p["n"]) for p in G["parts"]] if k is None else poses.skin(G, k); o = np.cumsum([0] + [len(X[i][0]) for i in b_]); B_ = kit.BVH(np.concatenate([X[i][0] for i in b_]).astype(float), np.concatenate([G["parts"][i]["t"] + j for i, j in zip(b_, o)]).astype(np.int32)); A.append(np.concatenate([B_.ao(X[i][0].astype(float), unit(X[i][1].astype(float)), rays, .0045, tmax) for i in sel]))
        A = np.array(A); G["open"] = {}; o = np.cumsum([0] + [len(G["parts"][i]["x"]) for i in sel])
        for g in ("jacket", "hoodie", "jeans"):
            q = [(j, i) for j, i in enumerate(sel) if G["parts"][i]["name"] == g]; x = np.concatenate([G["parts"][i]["x"] for _, i in q]).astype(float); n = np.cumsum([0] + [len(G["parts"][i]["x"]) for _, i in q]); t = np.concatenate([G["parts"][i]["t"] + k for (_, i), k in zip(q, n)]).astype(np.int32); v = np.concatenate([A[:, o[j]:o[j + 1]] for j, _ in q], 1); nb = cKDTree(x).query(x, 8)[1]; v = v[:, nb].mean(2); G["open"][g] = (kit.BVH(x, t), t, v[0], np.maximum(v[0], np.sort(v[1:], 0)[-3:].mean(0)))
    if name not in G["open"]: return a
    b, t, v0, v1 = G["open"][name]; f, w, _ = b.closest(co); a0, a1 = ((w * v[t[f]]).sum(1) for v in (v0, v1)); return np.maximum(a, np.minimum(a + ((a1 + .04) / (a0 + .04) - 1) * (a + .04), 1.15 * a1))

def eased(c, G, isl, N, ch, wide=.007):
    """the sculpt hangs with its arms down, and what lies folded there (armhole, front of the thighs) opens when he moves. The light mesh has not got these broad folds, so they would be painted on as steep normals: a black crescent under a raised arm. Where the mesh says so (p["ease"], written by drape_fix.py) the broad slope is taken out and only wrinkles, seams and weave are left"""
    i = next(j for j, p in enumerate(G["parts"]) if (p["isl"] == isl).any()); p = G["parts"][i]
    if "ease" not in p: return N
    k = nearest(c.cov, c.raster(p["auv"], np.repeat(p["ease"][p["t"]][..., None], 1, -1))[0])[0][..., 0]
    if k.max() < .01: return N
    g = lambda x: cv2.GaussianBlur(np.where(ch[..., None], x, 0).astype(np.float32), (0, 0), wide / c.mm); e = np.maximum(g(np.ones_like(N)), 1e-6); k = np.clip(k, 0, 1)[..., None]; N2 = unit(N - k * (unit(g(N) / e) - unit(g(c.Nl) / e))); return np.where(ch[..., None], unit(N2 + (c.Nl - N2) * .85 * k * ss((.90 - (N2 * c.Nl).sum(-1, keepdims=True)) / .25)), N)          # what is still steeper than some 30 degrees is the bottom of the fold itself
def bake_cloth(R, only=None):
    t0 = time.time(); G = pickle.load(open(HERE + "/cache/game%s.pkl" % TRIAL, "rb")); Tan = np.load(HERE + "/cache/tangents%s.npz" % TRIAL); s, M = G["atlas"]["cloth"]; G["atlas_of"] = lambda n: M[n]; B = Buffers("cloth", R, new=only is None or only == ["init"]); floor = np.array([0, 0, .0])
    for name, src in (("jacket", "jacket"), ("hoodie", "hoodie2"), ("hood", "hood"), ("collar", "collar"), ("jeans", "jeans2")):
        if only and name not in only: continue
        S0 = Surf(src); ao0 = opened(name, S0.co, (ao_of if name == "jeans" else jk_ao)(name, S0.co, S0.n, G), G); S = S0.refine(1); n0 = len(S0.co); S.n = kit.vertex_normals(S.co, S.t); e = S.t[:len(S0.t)]; ao = np.empty(len(S.co)); ao[:n0] = ao0
        ed = np.sort(np.concatenate([S0.t[:, [0, 1]], S0.t[:, [1, 2]], S0.t[:, [2, 0]]]), axis=1); k = ed[:, 0].astype(np.int64) * n0 + ed[:, 1]; u, i = np.unique(k, return_index=True); ao[n0:] = ao0[ed[i]].mean(1)
        for pi, pc in enumerate(S.names):
            isl = "%s/%s" % (name, pc)
            if isl not in M: continue
            c = Crop(G, Tan, R, isl); m = S.pid[S.ptri[:, 0]] == pi; pt, wt = S.ptri[m], S.t[m]; uv = pack.apply(M[isl], S.uv[pt].reshape(-1, 2)).reshape(-1, 3, 2); o, t = c.raster(uv, np.concatenate([S.co[wt], S.n[wt], ao[wt][..., None]], -1)); ch = t >= 0; P, N, A = o[..., :3], unit(o[..., 3:6]), o[..., 6]
            if name == "hood": k = (ss((.040 - np.abs(c.q[..., 0])) / .014) * ss((.013 - c.q[..., 1]) / .007))[..., None]; N = np.where(ch[..., None], unit(N * (1 - k) + c.Nl * k), N); A = A + (np.maximum(A, .62) - A) * k[..., 0]          # its lower front corners are crumpled underneath in the sculpt; in front that would show as dark specks
            if pc[:4] == "cuff": A = .45 + .55 * A          # most of the knitted cuff lies in the sleeve, but slides out when he bends the arm: baked black it would look like leather
            if pc[:6] == "sleeve": g = lambda x: cv2.GaussianBlur(np.where(ch if x.ndim == 2 else ch[..., None], x, 0).astype(np.float32), (0, 0), .0045 / c.mm); e = np.maximum(g(ch * 1.), 1e-6); k = ss((.052 - np.abs(c.q[..., 1] - .285)) / .022) * ss((.012 + c.q[..., 0] * (1 if pc[-1] == "r" else -1)) / .030); d = np.clip(2 * g(k * (A < .5)) / e, 0, 1)[..., None]; N = np.where(ch[..., None], unit(N * (1 - d) + g(N) / e[..., None] * d), N); A = A + (1 - .55 * (1 - g(A) / e) - A) * k          # the crease in the bend of the elbow lies folded over in the sculpt, almost without light and partly seen from inside: on the light mesh that would stand there as a hard black slit
            N = eased(c, G, isl, N, ch); P_, N_, A_, _ = nearest(ch, P, N, A); q = c.q.reshape(-1, 2); f = D.FN[name](pc, q, c.mm); f = {k: v.reshape(c.h, c.w) for k, v in f.items()}; h = f["h"].astype(np.float32); cv = c.cov
            # follow the smooth surface also just outside the sheet, so edges get no false slope
            fl = ch; Nw = np.where(ch[..., None], bump(P, N, h, ch), N_); ts = to_ts(Nw, c.Nl, c.T, c.sg); ts[c.rim | ~cv] = (0, 0, 1); rub = np.where(c.rim & (name != "jacket"), 1, f["rub"]); fix = cv & ~c.rim; ts = np.where(fix[..., None], ts, nearest(fix, ts)[0]); ts[c.rim] = (0, 0, 1)
            c.put(B, code(name if name != "jacket" else ("sleeve" if pc[:2] == "sl" else "jacket")), q=c.q, P=P_, Nw=Nw, ts=ts, h=h, ao=A_, thread=np.where(c.rim, 0, f["thread"]), gap=np.where(c.rim, 0, f["gap"]), rub=rub, tone=f["tone"], mat=f["mat"]); print("  %-16s %4dx%-4d %.1fs" % (isl, c.w, c.h, time.time() - t0), flush=True)
    if only == ["init"]: return
    if only and "rest" not in only: B.flush(); return
    boots_(B, G, Tan, R); hat_(B, G, Tan, R); flats_(B, G, Tan, R); B.flush(); print("cloth baked %.1fs" % (time.time() - t0))

def grid_sample(A, r, c, wrap=True):
    """smooth lookup in a grid of rows and (closed) columns"""
    if wrap: A = np.concatenate([A[:, -3:], A, A[:, :3]], 1); c = c + 3
    return np.stack([cv2.remap(A[..., k].astype(np.float32), c.astype(np.float32), r.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in range(A.shape[2])], -1)

def boot_rc(U, rc, X, cov):
    """row and column of the sculpt under every texel. Between its points the light mesh counts rows and columns evenly, but the sculpt's rows lie up to 5 mm apart where the shaft turns into the foot: there scratches and stitching jumped sideways. So look for the point of the sculpt that really lies closest"""
    n, m = U.shape[:2]; y, x = np.nonzero(cov); r, c = rc[y, x, 0][None].astype(float), rc[y, x, 1][None].astype(float); X = X[y, x][None]; r0, c0 = r, c; g = lambda a, b: np.concatenate([grid_sample(U, np.clip(a[:, i:i + 30000], 0, n - 1), np.clip(b[:, i:i + 30000], -2, m + 1.9)) for i in range(0, a.shape[1], 30000)], 1)
    for _ in range(8): a, b, d = g(r + .5, c) - g(r - .5, c), g(r, c + .5) - g(r, c - .5), X - g(r, c); aa, bb, ab = (a * a).sum(-1) + 2e-8, (b * b).sum(-1) + 2e-8, (a * b).sum(-1); e, f, k = (a * d).sum(-1), (b * d).sum(-1), np.maximum(aa * bb - ab ** 2, 1e-18); r = np.clip(r + np.clip((bb * e - ab * f) / k, -2, 2), r0 - 14, r0 + 14); c = np.clip(c + np.clip((aa * f - ab * e) / k, -2, 2), c0 - 14, c0 + 14)
    o = rc.astype(float).copy(); o[y, x] = np.stack([np.clip(r[0], 0, n - 1), np.clip(c[0], -2, m + 1.9)], -1); return nearest(cov, o)[0]
def boots_(B, G, Tan, R):
    q = np.load(HERE + "/cache/boot_hi.npz"); U, N, S, o = q["U"], q["N"], q["S"], q["o"]; s, M = G["atlas"]["cloth"]; k = 4; Us, Ns = U[::k, ::k], N[::k, ::k]; full = BT.grid_tris(*S.shape[:2]); sn = kit.vertex_normals(S.reshape(-1, 3), full).reshape(S.shape); sn *= np.sign(((S - S.mean(1, keepdims=True)) * sn)[2].sum())
    for sd, nm in ((1, "l"), (-1, "r")):
        w = lambda n: BT.to_world(n, sd) - BT.to_world(np.zeros_like(n), sd); a = ao_of("boot_" + nm, BT.to_world(Us.reshape(-1, 3), sd), w(Ns.reshape(-1, 3)), G, 64).reshape(Us.shape[:2]); a = cv2.resize(a, (U.shape[1], U.shape[0]), interpolation=cv2.INTER_LINEAR); as_ = ao_of("sole_" + nm, BT.to_world(S[:, ::6].reshape(-1, 3), sd), w(sn[:, ::6].reshape(-1, 3)), G, 64).reshape(S.shape[0], -1); as_ = cv2.resize(as_, (S.shape[1], S.shape[0]), interpolation=cv2.INTER_LINEAR)
        for part, (g, n, ao) in dict(upper=(U, N, a), sole=(S, sn, as_)).items():
            isl = "boot_%s/%s" % (nm, part); c = Crop(G, Tan, R, isl); i = next(j for j, p in enumerate(G["parts"]) if (p["isl"] == isl).any()); p = G["parts"][i]; rc, t = c.raster(p["auv"], p["v_rc"][p["t"]]); rc = nearest(c.cov, rc)[0]
            if part == "sole": Rm = np.unique(p["v_rc"][:, 0]); Lg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=2).mean(1))]; Lm = np.interp(Rm, np.arange(len(Lg)), Lg); rc = np.stack([np.interp(np.interp(rc[..., 0], Rm, Lm), Lg, np.arange(len(Lg))), rc[..., 1]], -1)          # its sculpt rows lie unevenly apart: go by the way along the surface, or the mud gets stretched
            if part == "upper": rc = boot_rc(BT.to_world(U, sd), rc, c.raster(p["auv"], p["x"][p["t"]])[0], c.cov & (t >= 0))
            x = grid_sample(np.concatenate([g, n, ao[..., None]], -1), rc[..., 0], rc[..., 1]); loc, Nn, A = x[..., :3], unit(x[..., 3:6]), x[..., 6]; f = boot_detail(loc.reshape(-1, 3), rc.reshape(-1, 2), part, c, sd); P, Nn = BT.to_world(loc, sd), w(Nn); h = f["h"].reshape(c.h, c.w).astype(np.float32); Nw = bump(P, Nn, h, c.cov); ts = to_ts(Nw, c.Nl, c.T, c.sg); ts = np.where(c.cov[..., None], ts, nearest(c.cov, ts)[0]); g_ = lambda k: f[k].reshape(c.h, c.w)
            if part == "upper": j = np.linalg.norm(np.diff(g, axis=0), axis=2).mean(1).argmax(); near = np.abs(rc[..., 0] - j - .5) < 1.2; md = unit(cv2.medianBlur(ts.astype(np.float32), 5)); ts = np.where((near & ((ts * md).sum(-1) < .92))[..., None], md, ts)          # in the widest gap between two rows a seam that runs across it is twisted: that left a short dark tick
            c.put(B, code("boot" if part == "upper" else "sole"), q=c.q * (-sd, 1), P=P, Nw=Nw, ts=ts, h=h, ao=A, thread=g_("thread"), gap=g_("gap"), rub=g_("rub"), tone=g_("tone"), mat=g_("mat"))
        isl = "boot_%s/under" % nm; c = Crop(G, Tan, R, isl); x, y = c.q[..., 0] * -sd, c.q[..., 1]; z = np.zeros((c.h, c.w)); f = tread(x, y, cv2.distanceTransform(c.cov.astype(np.uint8), cv2.DIST_L2, 5) * c.mm, c.mm, sd); c.put(B, code("sole"), q=np.stack([x, y], -1), P=np.stack([x + sd, y, z + .004], -1), Nw=np.stack([z, z, z - 1], -1), ts=flat_ts(f["h"], c.mm), h=f["h"], ao=f["ao"], thread=z, gap=f["gap"], rub=f["rub"], tone=f["tone"], mat=z + 7)

def tread(x, y, rim, mm, sd):
    """underside of a work boot: a heel block with a hard front edge, a smooth waist, lugs under ball and toe. Worn down at the outer back of the heel and under the ball; mud packed between the lugs, here more, there less, a few little stones in it"""
    sh = x.shape; X, Y, e = x.ravel(), y.ravel(), rim.ravel(); q = np.c_[X, Y]; qw = q + .0030 * np.stack([D.n2(q @ np.array([[.8, .6], [-.6, .8]]), 120, 31 + i) for i in (0, 1)], 1); turn = lambda k: np.array([[np.cos(k), np.sin(k)], [-np.sin(k), np.cos(k)]]); N = lambda f, k: .72 * D.n2(qw @ turn(.7 * k + .3), f, k + 40 * (sd < 0)) + .42 * D.n2(qw @ turn(1.1 * k + 1.2), f * 1.9, k + 90); S_ = lambda d, w=.0006: ss(d / max(w, mm) + .5); a = np.abs(X)
    br = .0740 - 2.4 * X * X; ball = .1240 + .16 * a; heel, front = S_(br - Y), S_(Y - ball)
    bar = lambda t, pitch, cut: S_(np.minimum(t % pitch, pitch - t % pitch) - cut / 2)          # 1 on the lug, 0 in the groove between two
    ch = Y + .42 * a; lug = bar(ch, .0205, .0062) * bar(a * 1.0 + .0045 * (np.floor(ch / .0205) % 2), .0215, .0050); ro = np.arctan2(X, Y - .038) * .036; hl = np.maximum(S_(.0150 - e) * bar(ro + .0100, .0226, .0056) * S_(br - .0150 - Y), S_(Y - br + .0110) * bar(X + .0140, .0280, .0050)); edge = S_(.0052 - e) * bar(Y + .3 * a, .0205, .0040)          # heel: a few big blocks round an open middle and a bar across its front
    L = np.clip(np.maximum(front * lug, np.maximum(heel * hl, front * edge)), 0, 1); W = np.clip(1.15 * np.exp(-((X - .026) / .030) ** 2 - ((Y - .004) / .026) ** 2) + .95 * np.exp(-((X + .012) / .036) ** 2 - ((Y - .197) / .034) ** 2) + .55 * np.exp(-(X / .026) ** 2 - ((Y - .273) / .015) ** 2) + .16 * N(60, 1), 0, 1)
    waist = np.clip(1 - heel - front, 0, 1); h = (.0046 * L * (1 - .62 * W)) * (1 - waist) + waist * (-.0030 + .00035 * S_(np.sin(Y * 1500) - .2, .5)); n = .62 * N(34, 3) + .42 * N(80, 4) + .24 * N(210, 5); near = np.exp(-(np.maximum(Y - br, 0) / .010) ** 2) * (Y > br); fill = ss((n + .30 - .26 * heel + .5 * near - .55 * W) / .50); lev = (.0050 * fill + .0007 * N(260, 6)) * (1 - .35 * waist) - .0030 * waist; mud = (lev > h) * ss(fill / .15); mud = np.clip(cv2.GaussianBlur(mud.reshape(sh).astype(np.float32), (0, 0), .7).ravel(), 0, 1); smear = ss((.8 * N(46, 8) + .5 * N(170, 9) - .02) / .30) * (1 - .8 * W); h2 = np.maximum(h, lev * ss(fill / .15)) + .00018 * N(420, 7) + .0003 * smear * L
    st, r = kit.drops(np.c_[q, X * 0], .0190, .42, .0011, .0026, 1.6, .30, 91 + sd)[:2]; st = st * (mud > .5); h2 = h2 + .0012 * st; dark = (1 - L) * (1 - mud) * (1 - waist) * .75 + .85 * np.exp(-(np.abs(Y - br - .0010) / .0016) ** 2) * (1 - .6 * mud); o = dict(h=h2, ao=np.clip(.52 + .48 * np.clip(h2 / .0040, 0, 1) - .22 * waist - .30 * near, .25, 1), gap=np.clip(dark, 0, 1), rub=np.clip(W * L * (1 - mud), 0, 1), tone=np.clip(np.maximum(mud, .70 * smear * (L > .5)), 0, 1) + 2. * (st > .5))
    return {k: v.reshape(sh).astype(np.float32) for k, v in o.items()}

_ey = {}
def eyelet_spots():
    if "p" not in _ey: q = np.load(HERE + "/cache/boot_hi.npz"); _ey["p"] = np.array([q["U"][i, j] for i, a, b in PT.eyelets(q["U"]) for j in (a, b)])
    return _ey["p"]
def boot_detail(p, rc, part, c, sd=1):
    """seams, stitching and grain of the leather, finer than the sculpt could hold"""
    n = len(p); S = D.Sheet(p[:, :2], c.mm); x, y, z = p.T
    if part == "sole":
        a = rc[:, 0]; u = c.q.reshape(-1, 2)[:, 0]; on = a < 3.2; S.row(u, (a - 1.0) * .004, 0, 7, on.astype(float), pitch=.0052, ln=.0040, r=.00055); dn = BT.welt(np.clip(y, 0, .2825)) - z; S.h += np.where((a > 5.6) & (a < 7.6), .00035 * np.sin(dn / .0030 * np.pi) ** 2, 0); S.groove(np.where(a > 3, dn - .0048, 1), .0007, .0012); S.gap = np.maximum(S.gap, np.exp(-((dn - .0048) / S.w(.0008)) ** 2) * (a > 3)); lug = ss((np.abs(u / .0195 % 1 - .5) - .36) / .05) * ss((a - 6.9) / .25); S.h -= .0016 * lug; S.gap = np.maximum(S.gap, .85 * lug)          # welt and outsole meet in a sharp groove; the lugs of the tread show along the lower edge
        S.h += .0002 * noise3(p * 260, 4) * (a > 3); S.gap = np.maximum(S.gap, np.exp(-((a - .15) / .35) ** 2)); S.rub = np.exp(-((a - 2.6) / .8) ** 2); S.mat[:] = 6; return S.out()
    m = BT.panels(p); d = m["cap"]; al = np.abs(x - BT.midline(y)) * 1.05 + 1; q_ = np.where(z < .10, 1.0, 0.0)
    for v, l, k in ((d, x * 1.1 + 2, 3), (np.where(z < .105, m["quarter"], -1), m["quarter_l"], 5), (np.where(y < .085, m["counter"], -1), m["counter_l"], 7)): S.groove(v + .0003, .0006, .0006); S.row(l, v, .0022, k, r=.00036); S.row(l, v, .0046, k + 1, r=.00036); S.rub = np.maximum(S.rub, np.exp(-((v - .0004) / .0012) ** 2)); S.gap = np.maximum(S.gap, np.exp(-((v + .0006) / .0008) ** 2))
    th = np.where(m["front"], m["throat"], 1); S.row(z + y * .3, np.where(m["front"], th, -1), .0026, 9, r=.00036); S.gap = np.maximum(S.gap, ss(-th / .003) * .8); S.mat[:] = 1; S.mat[(th < -.0006) & m["front"]] = 2; E = eyelet_spots(); e, _ = cKDTree(E).query(p); S.h += .0011 * np.exp(-((e - .0026) / S.w(.0008)) ** 2) - .0016 * np.exp(-(e / .0014) ** 4); S.gap = np.maximum(S.gap, ss((.0018 - e) / .0008)); S.mat[(e < .0037) & (e > .0016)] = 3; S.h += .00009 * noise3(p * 420, 3) + .00016 * D.crease_field(np.c_[rc[:, 1] * .0006, rc[:, 0] * .0006], .010, 5) * ss((y - .13) / .03); r = np.random.default_rng(8 + sd); top = ss((z - .022) / .020)
    for y0 in (.150, .1625, .1735, .186, .199):          # where the toes bend the leather gives in folds, on each foot its own
        a, l = r.uniform(-.018, .018), r.uniform(.020, .044); d = y - y0 - r.uniform(-.004, .004) - r.uniform(-.22, .22) * x - .0045 * noise3(np.c_[x * 38, x * 0 + y0 * 900, x * 0 + sd], 21) - .10 * (x - a) ** 2 / .02; g = top * ss((l - np.abs(x - a)) / .014) * r.uniform(.6, 1.1); S.h += g * (-.00095 * np.exp(-(d / S.w(.0011)) ** 2) + .00055 * np.exp(-((np.abs(d) - .0034) / .0024) ** 2)); S.gap = np.maximum(S.gap, .55 * g * np.exp(-(d / S.w(.0010)) ** 2)); S.rub = np.maximum(S.rub, .45 * g * np.exp(-((np.abs(d) - .0034) / .0018) ** 2))
    return S.out()

def hat_(B, G, Tan, R):
    H = PT.Hat()
    for isl in ["hat/g%d" % i for i in range(4)] + ["hat/cuff"]:
        c = Crop(G, Tan, R, isl); cuff = isl.endswith("cuff"); p = next(p for p in G["parts"] if p["name"] == ("cuff" if cuff else "hat")); m = p["isl"] == isl; tv, t = c.raster(p["auv"][m], p["v_tv"][p["t"][m]])
        if cuff: th, v = c.q[..., 0].ravel() / .1, c.q[..., 1].ravel(); v = np.clip(v, 0, H.cuff_len()); P, N = H.cuff(np.mod(th, 2 * np.pi), v); d = np.full(len(th), .2); h = PT.knit(th + np.pi / PT.RIBS, v, d, c.mm); lit = kit.vertex_normals
        else: i = int(isl[-1]); th = np.pi / 2 * i + np.clip(c.q[..., 0].ravel() / (2 * H.K.half_width(H.H - c.q[..., 1].ravel())), -.52, .52) * np.pi / 2; L = np.interp(np.mod(th, 2 * np.pi), np.r_[H.th, 2 * np.pi], np.r_[H.len, H.len[:1]]); v = c.q[..., 1].ravel() - H.H + L; P, N, _ = H.base(th, np.clip(v, 0, L - .0017)); d = L - v; h = PT.knit(th, v, d, c.mm) + H.press(th, v)
        sh = (c.h, c.w); P, N, h = P.reshape(sh + (3,)), N.reshape(sh + (3,)), h.reshape(sh).astype(np.float32)
        if cuff: g = np.cross(*[a for a in dpix(P, np.ones(sh, bool))]); g = unit(cv2.GaussianBlur(g, (0, 0), 3)); g *= np.sign((g * c.Nl)[c.cov].sum()); N = g           # the folded edge has its own direction
        Nw = bump(P, N, h, np.ones(sh, bool)); ts = to_ts(Nw, c.Nl, c.T, c.sg); ts = np.where(c.cov[..., None], ts, nearest(c.cov, ts)[0]); z = np.zeros(sh); vv = v.reshape(sh); hd = c.cov; aof = kit.BVH(*occluders(G, ("cuff",) if cuff else ("hat",))); k = max(2, int(round(.0022 / c.mm))); Ps, Ns = P[::k, ::k], N[::k, ::k]; a = aof.ao(Ps.reshape(-1, 3), Ns.reshape(-1, 3), 48, .0020, .12).reshape(Ps.shape[:2]); a = cv2.resize(a, (c.w, c.h), interpolation=cv2.INTER_LINEAR)
        P_, l_, tn = H.prof(); gap = np.exp(-(np.maximum(vv - H.rim(th).reshape(sh), 0) / .0042) ** 2) if not cuff else np.exp(-((vv - l_[-1]) / .0060) ** 2);          # the shadow line between cuff and crown
        c.put(B, code("hat"), q=np.stack([th.reshape(sh) * .1, vv + (0 if cuff else .10)], -1), P=P, Nw=Nw, ts=ts, h=h, ao=a, thread=z, gap=gap, rub=np.exp(-((vv - tn - .001) / .006) ** 2) + .60 * np.exp(-((vv - l_[P_[:, 0].argmax()] + .002) / .0040) ** 2) if cuff else z, tone=z + cuff, mat=z)

def jk_ao(name, co, n, G, rays=96, tmax=.16):
    """occlusion for jacket, hoodie, hood and collar. occluders() holds the raw drapes, but the points lie on the healed ones (Surf): wherever healing drew the cloth inwards the raw sheet covers it like a lid and leaves hard black patches, worst of all on the knitted cuffs"""
    if "jk_ao" not in G:
        V, T = occluders(G); o = 0
        for k in ("jacket", "hoodie2", "hood", "collar", "jeans2"): c = Surf(k).co; V[o:o + len(c)] = c; o += len(c)
        G["jk_ao"] = kit.BVH(V, T)
    return G["jk_ao"].ao(co, n, rays, .0016, tmax)
def jk_lining_sheet(c):
    """inside of the jacket: 5 cm of facing with one row of stitches and its edge (1), then blanket cloth (2). The weave closes on itself after 36 mm, because game.jk_inside repeats the last strip as often as it needs"""
    q = c.q.reshape(-1, 2); u, v = q.T; S = D.Sheet(q, c.mm, gone=-1); S.row(u, v, .0448, 151); S.h += .0011 * S.step(.0500 - v); S.groove(v - .0506, .0010, .0006); S.gap = np.where(v > .0497, np.exp(-(np.maximum(v - .0502, 0) / .0014) ** 2), 0); S.rub = .7 * np.exp(-((v - .0490) / .0013) ** 2); S.mat[:] = np.where(v < .0500, 1, 2); y = v - .050; a = 2 * np.pi * y / .036; ring = np.c_[u, .036 / 2 / np.pi * np.cos(a), .036 / 2 / np.pi * np.sin(a)]; slub = noise3(ring * (70, 700, 700), 153); fuzz = noise3(ring * 520, 154); w = .0024; i, j = np.floor(u / w), np.floor(y / w); fu, fv = np.cos(np.pi * (u / w - i - .5)), np.cos(np.pi * (y / w - j - .5)); k = np.where((i + j) % 2 == 0, fv ** .7 * (.62 + .38 * fu), .82 * fu ** .7 * (.62 + .38 * fv)) if c.mm < .0011 else np.full(len(u), .55)          # thick yarn over and under
    S.tone = np.clip(k * (1 + .22 * slub) + .16 * fuzz + .16 * ss((.0036 - np.abs(np.mod(y, .036) - .027)) / .0012), 0, 1.3); S.h += np.where(v > .0500, .00045 * k + .00012 * fuzz, 0); return S.out()
def jk_hood_sheet(c, G, isl):
    """inside of the hood: the same knit cut from the same pattern, so its hem, eyelet, neck and centre seam show from behind as well"""
    sd = -1 if isl[-2:] == "_r" else 1; q = c.q * (sd, 1); f = D.hood("hood_r" if sd < 0 else "hood_l", q.reshape(-1, 2), c.mm); i = next(p for p in G["parts"] if p["name"] == "hood.in"); a = ao_of("hood_in", i["x"], i["n"], G); a = __import__("game").smooth_w(np.minimum(a, .5)[:, None], i["t"], len(a), 6)[:, 0]; m = i["isl"] == isl; o, t = c.raster(i["auv"][m], a[i["t"][m]][..., None])
    return dict({k: v.reshape(c.h, c.w) for k, v in f.items()}, q=q, ao=.30 + .9 * nearest(t >= 0, o[..., 0])[0])

def flats_(B, G, Tan, R):
    """linings and trims: small swatches with their own relief"""
    for isl, cd in (("lining", "lining"), ("lining_g", "lining_g"), ("lining_d", "lining_d"), ("hood_in_l", "hood_in"), ("hood_in_r", "hood_in"), ("button", "button"), ("string", "string"), ("lace", "lace"), ("fray", "fray")):
        c = Crop(G, Tan, R, isl, rect=FG.FRAY if isl == "fray" else None); s = (c.h, c.w); u, v = c.q[..., 0], c.q[..., 1]; z = np.zeros(s); h = z; gap = z; ao = z + 1; nw = z; mat = z; thread = z; rub = z; tone = z; q = c.q
        if isl == "lining": c.cov[:] = (v > -.002) & (v < .1235); f = {k: a.reshape(s) for k, a in jk_lining_sheet(c).items()}; h, gap, thread, rub, tone, mat = (f[k] for k in ("h", "gap", "thread", "rub", "tone", "mat")); ao = .60 + .40 * np.exp(-np.clip(v, 0, .086) / .028)          # dark comes from its colour; light that falls in must still show cloth
        elif isl[:6] == "lining": c.cov[:] = (v > -.002) & (v < .092); ao = (.55 if isl == "lining_g" else .16) + (.45 if isl == "lining_g" else .84) * np.exp(-np.maximum(v, 0) / .014); h = .0002 * noise3(np.c_[u.ravel() * 700, v.ravel() * 700, z.ravel()], 3).reshape(s)
        elif isl[:7] == "hood_in": f = jk_hood_sheet(c, G, isl); q, h, gap, ao, thread, rub, mat = (f[k] for k in ("q", "h", "gap", "ao", "thread", "rub", "mat"))
        elif isl == "fray": h = FG.look(c.q.reshape(-1, 2) / FG.DENS, c.mm / FG.DENS)["h"].reshape(s) * FG.DENS
        elif isl == "button": r = np.hypot(u, v); h = .0004 * np.exp(-((r - .0071) / .0006) ** 2) + .00025 * np.exp(-((r - .0032) / .0004) ** 2) + .0001 * noise3(np.c_[u.ravel() * 900, v.ravel() * 900, z.ravel()], 3).reshape(s); ao = .55 + .45 * ss((r - .0045) / .002)
        else: w = .0170 if isl == "string" else .0132; k = 8 if isl == "string" else 6; a = v / w; h = .00045 * np.abs(np.sin(np.pi * (a * k + u / .0042))) ** .7 * np.abs(np.sin(np.pi * (a * k - u / .0042))) ** .3
        c.put(B, code(cd), q=q, P=np.stack([z, z, z + 1], -1), Nw=np.stack([z, z, z + 1], -1), ts=flat_ts(h, c.mm), h=h, ao=ao, thread=thread, gap=gap, rub=rub, tone=tone, mat=mat)

AJAR = (dict(Open=.65), dict(Teeth=1., Open=.12), dict(Open=1.), dict(Round=1., Open=.3))          # mouths in which the light falling in is worked out, the brightest counts; shut, all of it would be black
LIGHT = 2.4          # a point this many times less open than a free one still counts as lit
dim = lambda p: .26 - .15 * ss((p[:, 1] + .120) / .050)          # wet flesh hands light on to flesh: no place in the mouth is ever quite black
def mouth_solid(G, mix):
    """head with that mouth, and the sculpted teeth, gums and tongue in it: [(name, x, tris, piece per triangle)], and something to shoot rays at"""
    import mouth as MO
    a = sum(v * MO.TURN["Mouth_" + k] for k, v in mix.items()); O = mixed(G, mix); h = next(p for p in O["parts"] if p["name"] == "head"); low = [k for r in MO.LOWER for k in r]; te, gu, to = (np.load(HERE + "/cache/hi_%s%s.npz" % (k, MO.V_)) for k in ("teeth", "gums", "tongue")); L = [("head", h["x"], h["t"], None)]; dn = np.zeros(len(te["co"]), bool); dn[te["tris"][np.isin(te["piece"], low)].ravel()] = True; L.append(("tooth", np.where(dn[:, None], MO.jaw(te["co"], a), te["co"]), te["tris"], te["piece"])); dn = np.zeros(len(gu["co"]), bool); dn[gu["tris"][gu["jaw"] < 0].ravel()] = True; L.append(("gum", np.where(dn[:, None], MO.jaw(gu["co"], a), gu["co"]), gu["tris"], gu["jaw"])); L.append(("tongue", MO.jaw(to["co"], a), to["tris"], None)); o = np.cumsum([0] + [len(q[1]) for q in L]); return L, kit.BVH(np.concatenate([q[1] for q in L]), np.concatenate([q[2] + k for q, k in zip(L, o)]))

def lips_open(G, p, x, t, a, V, cu, F, d0):
    """shading of lips and lining with the mouth open, how far in every point lies (0 face, 1 inside), and which of the finest quads belong to the lining"""
    raw = p["uv"] / np.array([p["scale"][int(i.split("/")[1])] for i in p["isl"]])[:, None, None]; B = kit.BVH(np.c_[raw.reshape(-1, 2), np.zeros(len(raw) * 3)], np.arange(len(raw) * 3).reshape(-1, 3)); uv = np.zeros((len(x), 2)); uv[V.ravel()] = cu.reshape(-1, 2); f, b, _ = B.closest(np.c_[uv, np.zeros(len(uv))]); on = lambda v: np.einsum("nk,nk...->n...", b, v[p["t"][f]]); ring = on(p["v_ring"]); m = np.nonzero(ring > .02)[0]; best = np.zeros(len(m))
    for mix in AJAR: y = x + sum(v * on(p["sh"]["Mouth_" + k]) for k, v in mix.items()); n = kit.vertex_normals(y, t); best = np.maximum(best, np.minimum(LIGHT * mouth_solid(G, mix)[1].ao(y[m], n[m], 48, .0007, .5), 1))
    best = np.maximum(best, dim(x[m])); o = np.array(a, float); w = ss((ring[m] - .22) / .26); o[m] = o[m] * (1 - w) + w * best; lin = np.zeros(len(d0["start"]), bool); lin[np.load(HERE + "/cache/bag_faces.npz")["faces"]] = True; first = np.cumsum(np.r_[0, np.where(d0["total"] == 4, 64, 48)]); return o, ring, lin[np.searchsorted(first, F, "right") - 1]

def mouth_(B, G, Tan, R):
    """teeth, gums and tongue: every texel looks up the nearest spot on the sculpt"""
    import mouth as MO, skin as SK
    W = [mouth_solid(G, mix) for mix in AJAR]; L = W[0][0]; gx = np.load(HERE + "/cache/hi_gums%s.npz" % MO.V_); gum = kit.BVH(gx["co"], gx["tris"]); gz = np.load(HERE + "/cache/hi_teeth%s.npz" % MO.V_); tee = kit.BVH(gz["co"], gz["tris"]); rest = dict(tooth=np.load(HERE + "/cache/hi_teeth%s.npz" % MO.V_)["co"], gum=gx["co"], tongue=np.load(HERE + "/cache/hi_tongue%s.npz" % MO.V_)["co"]); TE = {q.k: q for q in MO.teeth()}
    for l_, (nm, _, t, pc) in enumerate(L[1:], 1):
        ao = np.max([LIGHT * S.ao(q[l_][1], kit.vertex_normals(q[l_][1], t), 32, .0004, .5) for q, S in W], 0); x = rest[nm]; ao = np.clip(ao, dim(x) * (.6 if nm == "tooth" else 1), 1); n = kit.vertex_normals(x, t)
        for p in G["parts"]:
            if p["kind"] != "mouth": continue
            for isl in np.unique(p["isl"]):
                if not (isl.startswith("tooth") if nm == "tooth" else isl in ("gum_u", "gum_l", "palate") if nm == "gum" else isl == "tongue"): continue
                m = p["isl"] == isl; c = Crop(G, Tan, R, str(isl)); o, tt = c.raster(p["auv"][m], p["x"][p["t"][m]]); s = t if pc is None else t[pc == (int(isl.split("/")[1]) if nm == "tooth" else p["up"])]; q = nearest(c.cov, o)[0]; f, b, _ = kit.BVH(x, s).closest(q.reshape(-1, 3)); at = lambda v: np.einsum("nk,nk...->n...", b, v[s[f]]); P, N, A = at(x), unit(at(n)), at(ao); sh = (c.h, c.w); dg = gum.closest(P)[2] if nm == "tooth" else tee.closest(P)[2] if nm == "gum" else np.full(len(P), .01); rub = np.exp(-(dg / .0024) ** 2)          # gum: how near a tooth
                if nm == "tooth": T = TE[int(isl.split("/")[1])]; rub = np.clip((P @ T.ax - T.s0) / T.crown, 0, 1.2)
                h = SK.wet_relief(nm, P).reshape(sh).astype(np.float32); P, N = P.reshape(sh + (3,)), N.reshape(sh + (3,)); Nw = bump(P, N, h, np.ones(sh, bool)); ts = to_ts(Nw, c.Nl, c.T, c.sg); ts = np.where(c.cov[..., None], ts, nearest(c.cov, ts)[0]); c.put(B, code(nm), q=c.q, P=P, Nw=Nw, ts=ts, h=h, ao=A.reshape(sh), rest=P, gap=np.exp(-(dg / .0009) ** 2).reshape(sh), rub=rub.reshape(sh), thread=np.zeros(sh))

def bake_skin(R, only=None):
    t0 = time.time(); G = pickle.load(open(HERE + "/cache/game%s.pkl" % TRIAL, "rb")); Tan = np.load(HERE + "/cache/tangents%s.npz" % TRIAL); s, M = G["atlas"]["skin"]; G["atlas_of"] = lambda n: M[n]; B = Buffers("skin", R, new=only is None or only == ["init"]); d0 = np.load(HERE + "/cache/base_L0.npz"); d3 = np.load(HERE + "/cache/base_L3.npz"); uv3 = d3["uv"].astype(float); lp, st = d3["loops"], d3["start"]; P = pose()
    for name, load, rest in (("head", lambda: posed.head(P), "head_hi"), ("hand_l", lambda: posed.hand(1, P), "hand_hi"), ("hand_r", lambda: posed.hand(-1, P), "hand_hi")):
        if only and name not in only: continue
        p = next(q for q in G["parts"] if q["name"] == name); mir = p["mirror"]; x, t, W, idx = load(); n = kit.vertex_normals(x, t); rc = np.load(HERE + "/cache/%s.npz" % rest)["co"]; g = np.full(len(d3["co"]), -1); g[idx] = np.arange(len(idx)); F = np.nonzero((g[lp[st[:, None] + np.arange(4)]] >= 0).all(1))[0]; L = st[F, None] + np.arange(4); V = g[lp[L]]; cu = uv3[L]      # the finest quads and their unwrap
        import skin as SK; Hc, _ = SK.curvature(rc, np.load(HERE + "/cache/%s.npz" % rest)["tris"]); keepU, keepT = [], []
        a = ao_of(name, x, n, G, 48, .07); ring = np.zeros(len(x)); inq = np.zeros(len(F), bool)
        if name == "head": a, ring, inq = lips_open(G, p, x, t, a, V, cu, F, d0)
        isl = np.unique(p["isl"]); raw = p["uv"] / np.array([p["scale"][int(i.split("/")[1])] for i in p["isl"]])[:, None, None]; raw = raw * ((-1, 1) if mir else (1, 1)); cb = kit.BVH(np.c_[raw.reshape(-1, 2), np.zeros(len(raw) * 3)], np.arange(len(raw) * 3).reshape(-1, 3)); f, _, dd = cb.closest(np.c_[cu.mean(1), np.zeros(len(cu))]); own = p["isl"][f]; ok = dd < 2e-4
        for il in isl:
            c = Crop(G, Tan, R, str(il)); m = ok & (own == il); k = p["scale"][int(il.split("/")[1])]; q = cu[m] * ((-1, 1) if mir else (1, 1)) * k; v = V[m]; T4 = [[0, 1, 2], [0, 2, 3]] if not mir else [[0, 2, 1], [0, 3, 2]]; U = np.concatenate([pack.apply(M[str(il)], q[:, a_].reshape(-1, 2)).reshape(-1, 3, 2) for a_ in T4]); vt = np.concatenate([v[:, a_] for a_ in T4]); o, tt = c.raster(U, np.concatenate([x[vt], n[vt], a[vt][..., None], rc[vt], Hc[vt][..., None], ring[vt][..., None]], -1)); ch = tt >= 0; o_ = np.concatenate([~inq[m]] * 2); keepU.append(U[o_]); keepT.append(vt[o_])          # no hairs on the lining of the mouth
            if ch.sum() < 20: continue
            Pp, N, A, Rr = o[..., :3], unit(o[..., 3:6]), o[..., 6], o[..., 7:10]; z = np.zeros((c.h, c.w), np.float32); full = nearest(ch, Pp, N, A, Rr, o[..., 10], o[..., 11]); rg = full[5]
            f_ = SK.relief(name[:4], full[3].reshape(-1, 3), c.mm, full[1].reshape(-1, 3)); h = f_.reshape(c.h, c.w).astype(np.float32); w_ = ss((rg - .46) / .14); h = (h * (1 - w_) + w_ * SK.wet_relief('lining', full[3].reshape(-1, 3)).reshape(h.shape)).astype(np.float32); Nw = np.where(ch[..., None], bump(Pp, N, h, ch), full[1]); Nw = unit(Nw + SK.lean(full[3].reshape(-1, 3)).reshape(Nw.shape)).astype(np.float32) if name == "head" else Nw; ts = to_ts(Nw, c.Nl, c.T, c.sg); ts = np.where(c.cov[..., None], ts, nearest(c.cov, ts)[0]); c.put(B, code(name), q=c.q, P=full[0], Nw=Nw, ts=ts, h=h, ao=full[2], rest=full[3], thread=rg, gap=np.clip(-full[4] / 260, 0, 1), rub=np.clip(full[4] / 260, 0, 1))
        np.savez(HERE + "/cache/skin_uv_%s.npz" % name, U=np.concatenate(keepU), t=np.concatenate(keepT)); print("  %s %.1fs" % (name, time.time() - t0), flush=True)
    if not only or "mouth" in only: mouth_(B, G, Tan, R); print("  mouth %.1fs" % (time.time() - t0), flush=True)
    if only and "eyes" not in only: B.flush(); return
    import skin as SK
    for i in "lr":
        c = Crop(G, Tan, R, "eye_" + i); r = np.hypot(c.q[..., 0], c.q[..., 1]) / 1.6; an = r / .0125 * np.radians(95); az = np.arctan2(c.q[..., 1], c.q[..., 0]); z = np.zeros((c.h, c.w)); h = SK.eye_relief(r * 1.6); c.put(B, code("eye_" + i), q=np.stack([an, az], -1), P=np.stack([z, z, z], -1), Nw=np.stack([z, z - 1, z], -1), ts=flat_ts(h, c.mm), h=h, ao=z + 1, rest=np.stack([z, z, z], -1))
    B.flush(); print("skin baked %.1fs" % (time.time() - t0))

if __name__ == "__main__":
    R = int(sys.argv[2]); (bake_cloth if sys.argv[1] == "cloth" else bake_skin)(R, *([sys.argv[3:]] if len(sys.argv) > 3 else []))
