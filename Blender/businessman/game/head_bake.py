"""Paints the head's rectangle of the Skin atlas and the lashes' of the Hair atlas out of the finished pictures. See ../GAME.md, "How to bake".
    python head_bake.py          reads cache/head_state.pkl and cache/tangents_head.npz, writes ../../textures/businessman/game/part/head_*.png
Skin: same unwrap as the finished head, so colour, gloss and shading are copied texel by texel and its normals turned into the light mesh's own frame. The mouth's lining and the rims
behind the lids are tiny in the finished picture: painted anew here with the same painter. Teeth, gums, tongue: the Drifter's own painting, a little cleaner. Eyes: copied. Brows: their single hairs drawn on the skin."""
import os, sys, pickle, time
os.environ.setdefault("OMP_NUM_THREADS", "2"); MY = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [MY, MY + "/..", MY + "/../kit"]
from game_base import *
import cv2, head_skin as HS, head_mouth as MO, head_lashes as LA
from mixing import SHAPES
cv2.setNumThreads(2); R = 4096; TEX = HERE + "/../textures/businessman"; HIS = HERE + "/../textures/drifter/Drifter_Skin"; OUT = TEX + "/game/part"; os.makedirs(OUT, exist_ok=True); S = pickle.load(open(MY + "/cache/head_state.pkl", "rb")); P, M, HI = S["parts"], S["M"], S["hi"]; TAN = np.load(MY + "/cache/tangents_head.npz"); PA, PT = a_pose(), t_pose(); t0 = time.time(); say = lambda *a: print("  %5.1fs" % (time.time() - t0), *a, flush=True)
lin = lambda a: np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4); srgb = HS.srgb; lum = np.array([.2126, .7152, .0722])
def picture(f, rgb=True): a = cv2.imread(f, cv2.IMREAD_UNCHANGED); return (a[..., [2, 1, 0] + ([3] if a.shape[2] == 4 else [])]).astype(np.float32) / 255
def look(A, uv, how=cv2.INTER_LINEAR):
    """picture A at the places uv (h, w, 2)"""
    H, W = A.shape[:2]; o = cv2.remap(A, (uv[..., 0] * W - .5).astype(np.float32), ((1 - uv[..., 1]) * H - .5).astype(np.float32), how, borderMode=cv2.BORDER_REPLICATE); return o if A.ndim == 2 or o.ndim == 3 else o[..., None]
def to_ts(Nw, Nl, T, sg):
    """world normal -> tangent space of the light mesh, undoing exactly what the shader does (../../drifter/bake.py)"""
    B = np.cross(Nl, T) * sg[..., None]; a, b, c = np.cross(B, Nl), np.cross(Nl, T), np.cross(T, B); det = (T * a).sum(-1); s = np.sign(det); t = unit(np.stack([(Nw * a).sum(-1), (Nw * b).sum(-1), (Nw * c).sum(-1)], -1) * s[..., None]); l = np.hypot(t[..., 0], t[..., 1]); k = np.where(t[..., 2] < 0, 1., l); k = np.where(k < .62, k, .62 + .26 * np.tanh((k - .62) / .26)); f = k / np.maximum(l, 1e-9); return np.stack([t[..., 0] * f, t[..., 1] * f, np.sqrt(np.maximum(1 - (l * f) ** 2, .05))], -1)
def frames(i): p = P[i]; q = TAN[str(i)]; W = blend(p["W"], PA, PT)[0][p["t"]]; return np.concatenate([p["n"][p["t"]], unit(np.einsum("tcij,tcj->tci", W, q[..., :3])), q[..., 6:7]], -1)
class Window:
    """one island's piece of the atlas"""
    def __init__(s, U, pad=10): lo = np.maximum(np.floor(U.reshape(-1, 2).min(0) * R).astype(int) - pad, 0); hi = np.minimum(np.ceil(U.reshape(-1, 2).max(0) * R).astype(int) + pad, R); s.lo = lo; s.w, s.h = (int(v) for v in hi - lo); s.at = (slice(R - hi[1], R - lo[1]), slice(lo[0], hi[0])); X, Y = np.meshgrid(np.arange(lo[0], hi[0]) + .5, np.arange(R - hi[1], R - lo[1]) + .5); s.uv = np.stack([X / R, 1 - Y / R], -1)
    def draw(s, U, A): o, t = kit.raster((U * R - s.lo) / (s.w, s.h), A, s.w, s.h); return o, t >= 0
def out_of(M_, uv): return (uv - M_[:, 2]) @ np.linalg.inv(M_[:, :2]).T
COL, NRM, MOS, DONE = np.zeros((R, R, 3), np.float32), np.zeros((R, R, 3), np.float32), np.zeros((R, R, 3), np.float32), np.zeros((R, R), bool)
def put(w, cov, c, n, met, occ, smooth):
    free = cov & ~DONE[w.at]
    for A, v in ((COL, c), (NRM, n), (MOS, np.stack(np.broadcast_arrays(met, occ, smooth), -1))): a = A[w.at]; a[free] = v[free]
    DONE[w.at] |= cov
def spread(cov, *A): return HS.spread(cov, *A) if not cov.all() else list(A)

# ---------------------------------------------------------------- the finished head as it stands, and how the light falls into an open mouth
def finished():
    """world normals of the finished head, painted relief included, on its own picture"""
    f = np.load(HERE + "/cache/final/head_skin.npz"); x, n, uv, T = f["co"].astype(float), f["nrm"].astype(float), f["uv"].astype(float), f["tris"]; Tn, sg = HS.tangents(x, T, uv, n); o, t = kit.raster(uv[T], np.concatenate([n, Tn, sg[:, None]], 1)[T], R, R); cov = t >= 0; q = picture(TEX + "/Head_Skin_Normal.png") * 2 - 1; N, Tx = unit(o[..., :3]), o[..., 3:6]; Tx = unit(Tx - (Tx * N).sum(-1, keepdims=True) * N); B = np.cross(N, Tx) * np.sign(o[..., 6:7]); return spread(cov, unit(Tx * q[..., :1] + B * q[..., 1:2] + N * q[..., 2:]).astype(np.float32))[0]
AJAR = (dict(Open=.65), dict(Teeth=1., Open=.12), dict(Open=1.), dict(Round=1., Open=.3)); LIGHT = 2.4          # the brightest of these mouths counts; shut, all of it would be black
dim = lambda q: .26 - .15 * ss((q[:, 1] + .120) / .050)          # wet flesh hands light on to flesh; q in his space
def mouth_light():
    """for every point of the sculpt: how far in it lies (0 face, 1 inside), and how much light reaches it with the mouth open"""
    p = P[0]; x, T3, uv = HI["x"], HI["T3"], HI["uv"]; t = HI["t"]; u = np.zeros((len(x), 2)); m = np.linalg.norm(x - (0, -.13, 1.66), axis=1) < .075; near = np.nonzero(m[t].all(1))[0]; q = p["uv"]; B = kit.BVH(np.c_[q.reshape(-1, 2), np.zeros(len(q) * 3)], np.arange(len(q) * 3).reshape(-1, 3)); u[t[near].ravel()] = uv[T3[near].ravel()]; v = np.unique(t[near]); g = np.full(len(x), -1); g[v] = np.arange(len(v)); tn = g[t[near]].astype(np.int32); f, b, _ = B.closest(np.c_[u[v], np.zeros(len(v))]); on = lambda a: np.einsum("nk,nk...->n...", b, a[p["t"][f]]); ring = on(p["v_ring"]); k = np.nonzero(ring > .02)[0]; best = np.zeros(len(k))
    for mix in AJAR:
        y = x[v] + sum(a * on(p["sh"]["Mouth_" + s]) for s, a in mix.items()); n = kit.vertex_normals(y, tn); Q = [(r["x"] + sum(a * r["sh"]["Mouth_" + s] for s, a in mix.items()) if "sh" in r else r["x"], r["t"]) for r in P if r["kind"] in ("head", "mouth")]; o = np.cumsum([0] + [len(a) for a, _ in Q]); best = np.maximum(best, np.minimum(LIGHT * kit.BVH(np.concatenate([a for a, _ in Q]), np.concatenate([a + c for (_, a), c in zip(Q, o)])).ao(y[k] + n[k] * .0003, n[k], 48, .0009, .5), 1))
    R_, L_ = np.zeros(len(x)), np.ones(len(x)); R_[v] = ring; best = np.maximum(best, dim(MO.to_his(x[v][k]))); L_[v[k]] = best; return R_, L_

# ---------------------------------------------------------------- what is wet
_ROT = HS._ROT
def wet_lining(q, ao):
    """colour and roughness of the inside of cheeks and lips, q in his space; from ../../drifter/skin.py"""
    f = lambda k, s: HS.noise3(q * k, s); b = HS.fbm(q * 110, 3, 71); n = len(q); far = ss((q[:, 1] + .118) / .042); back = ss((q[:, 1] + .0860) / .0080); c = np.tile([.560, .115, .105], (n, 1)); c = HS.mix(c, (.470, .080, .072), .5 * ss((b + .1) / .4)); c = HS.mix(c, (.400, .130, .115), .75 * np.maximum(ss((-.1440 - q[:, 1]) / .0060), ss((np.abs(q[:, 0]) - .0190) / .0050) * ss((-.1380 - q[:, 1]) / .0070))); c = HS.mix(c, (.300, .046, .040), .85 * back); r = .52 + .05 * f(500, 78) + .29 * back; k = (.95 + .05 * ss(ao / .40)) * (1 - .40 * far); return np.clip(c * k[:, None], .0025, .9), np.clip(r, .18, .9)

def small(name):          # tiny in the finished picture: painted here
    m = P[0]["isl"] == name; a, b = P[0]["x"][P[0]["t"][m]], P[0]["uv"][m]; d1, d2 = b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]; return np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1).sum() / np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum() > (.9e-3 * R) ** 2
def head():
    Nw = finished(); say("finished normals"); C, O = picture(TEX + "/Head_Skin_BaseColor.png"), picture(TEX + "/Head_Skin_MOS.png"); ring, light = mouth_light(); say("light in the mouth"); p = P[0]; F = frames(0); rest0 = np.load(HERE + "/cache/head_hi.npz")["mark"].astype(float); T3, t = HI["T3"], HI["t"]; uvh = HI["uv"][T3]; mid = uvh.mean(1); tr = cKDTree(mid); hn = kit.vertex_normals(HI["x"], t); names = np.unique(p["isl"]); HS.H = None
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([T3[:, :2], T3[:, 1:]]); lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(HI["uv"]),) * 2), directed=False)[1][T3[:, 0]]; cross = 0
    for nm in names:
        m = p["isl"] == nm; own = lab[tr.query(p["uv"][m].mean(1))[1]]; cross += (own != np.bincount(own).argmax()).sum(); own = np.bincount(own).argmax(); w = Window(p["auv"][m]); o, cov = w.draw(p["auv"][m], np.concatenate([F[m], p["v_ring"][p["t"][m]][..., None]], -1)); Nl, Tl, sg, rg = spread(cov, o[..., :3], o[..., 3:6], o[..., 6], o[..., 7]); src = out_of(M[str(nm)], w.uv); sg = np.sign(sg); sm = small(nm)
        near = cov.any() and rg.max() > .02
        if sm or near:          # sculpt, light and depth of the mouth drawn straight onto the atlas
            b = src.reshape(-1, 2); k = np.nonzero((lab == own) & (mid > b.min(0) - .002).all(1) & (mid < b.max(0) + .002).all(1))[0]; Uh = uvh[k] @ M[str(nm)][:, :2].T + M[str(nm)][:, 2]; v = t[k]; q, ch = w.draw(Uh, np.concatenate([rest0[v], HI["x"][v], hn[v], ring[v][..., None], light[v][..., None]], -1)); p0, xw, nh, rg, li = (lambda a: (a[..., :3].astype(float), a[..., 3:6].astype(float), unit(a[..., 6:9]), a[..., 9], a[..., 10]))(spread(ch, q)[0])
        if sm:
            if HS.H is None: HS.H = HS.Head()
            s = HS.Spot(p0.reshape(-1, 3)); a3 = p["x"][p["t"][m]]; mm = np.sqrt(np.linalg.norm(np.cross(a3[:, 1] - a3[:, 0], a3[:, 2] - a3[:, 0]), axis=1).sum() / 2 / max(cov.sum(), 1)); h = HS.relief(s, mm); c, ro = HS.colour(s, h); c, ro, ao, N = c.reshape(w.h, w.w, 3), ro.reshape(w.h, w.w), s.ao.reshape(w.h, w.w).astype(float), nh
        else: c = lin(np.clip(look(C, src, cv2.INTER_CUBIC), 0, 1)); q = look(O, src); ro, ao, N = 1 - q[..., 3], q[..., 1], unit(look(Nw, src))
        if near or (sm and rg.max() > .02):          # past the line where the lips meet the skin is wet, and lit as with the mouth open
            c2, r2 = wet_lining(MO.to_his(xw.reshape(-1, 3)), li.ravel()); a = ss((rg - .40) / .16); g = ss((rg - .22) / .26); lip = ss((rg - .20) / .12) * (1 - a); L = (c @ lum); goal = np.array([.335, .148, .116]) * (.80 + .08 * HS.noise3(p0.reshape(-1, 3) * 600, 5)).reshape(L.shape)[..., None]; c = c + (np.maximum(c, goal) - c) * lip[..., None]; c = c * (1 - a[..., None]) + c2.reshape(c.shape) * a[..., None]; ro = ro * (1 - a) + r2.reshape(ro.shape) * a; ao = ao * (1 - g) + g * li; N = unit(N * (1 - a[..., None]) + nh * a[..., None])
        ts = to_ts(N, unit(Nl), unit(Tl), sg); put(w, cov, np.clip(c, 0, 1), ts, 0., ao, 1 - ro); say("%s: %d texels%s" % (nm, cov.sum(), ", painted anew" if sm else ""))
    print("  triangles lying in two islands: %d" % cross)

BACK = ["tooth/%d" % k for r in MO.UPPER + MO.LOWER for k in r[2:]]
def mouth():
    """his painting on the same light meshes, turned with the islands"""
    C, N, O = (picture("%s_%s.png" % (HIS, k)) for k in ("BaseColor", "Normal", "MetallicOcclusionSmoothness")); G = pickle.load(open(HERE + "/../drifter/cache/game.pkl", "rb")); MH = G["atlas"]["skin"][1]; hp = {q["name"]: q for q in G["parts"]}
    for p in P:
        if p["kind"] != "mouth": continue
        for nm in np.unique(p["isl"]):
            m = p["isl"] == nm; a = hp[p["name"]]; j = a["isl"] == nm; assert j.sum() * (2 if j.sum() < m.sum() else 1) == m.sum() and np.allclose(a["uv"][j], p["uv"][m][:j.sum()], atol=1e-6), nm; w = Window(p["auv"][m]); _, cov = w.draw(p["auv"][m], np.zeros((m.sum(), 3, 1)))
            if DONE[w.at][cov].mean() > .5: continue          # the mirrored front tooth has the same place
            A, B = M[str(nm)][:, :2], MH[nm][:, :2]; src = out_of(M[str(nm)], w.uv) @ B.T + MH[nm][:, 2]; turn = (A / np.sqrt(np.linalg.det(A))) @ (B / np.sqrt(np.linalg.det(B))).T; c = lin(np.clip(look(C, src, cv2.INTER_CUBIC), 0, 1)); n = look(N, src) * 2 - 1; n[..., :2] = n[..., :2] @ turn.T; n = unit(n); q = look(O, src)
            if nm[:5] == "tooth": g = (c @ lum)[..., None]; k = np.clip((g - .13) / .17, 0, 1); c = np.clip(c * (1 - .25 * k) + .25 * k * np.array([1.20, .99, .68]) * g, 0, .58)          # coffee, but he brushes them
            if nm in BACK: c = c + .75 * np.maximum(np.array([.285, .245, .185]) - c, 0); q = np.maximum(q, [0, .55, 0, 0])          # the back ones are nearly black with shadow in that painting; in an open mouth they looked rotten
            put(w, cov, c, n, 0., q[..., 1], q[..., 3])
    say("teeth, gums, tongue")
def eyes():
    C, O = picture(TEX + "/Head_Eyes_BaseColor.png"), picture(TEX + "/Head_Eyes_MOS.png")
    for i, nm in enumerate(("eye_l", "eye_r")): p = next(p for p in P if p["isl"][0] == nm); w = Window(p["auv"]); _, cov = w.draw(p["auv"], np.zeros((len(p["t"]), 3, 1))); s = out_of(M[nm], w.uv); s[..., 0] = (np.clip(s[..., 0], .002, .998) + i) / 2; f = R * np.sqrt(np.linalg.det(M[nm][:, :2])) / 1024; b = lambda A: cv2.GaussianBlur(A, (0, 0), max(.42 / f, .3)); c = lin(np.clip(look(b(C), s), 0, 1)); q = look(b(O), s); n = np.zeros(c.shape, np.float32); n[..., 2] = 1; put(w, cov, c, n, 0., q[..., 1], q[..., 3])
    say("eyes, %.0f texels across" % (R * np.sqrt(np.linalg.det(M["eye_l"][:, :2]))))
def hairs():
    """the single hairs of the brows that stand on the finished head as geometry, drawn onto the skin in their own colours and raised a little in the relief"""
    d = np.load(HERE + "/cache/final/head_lashes.npz"); n = len(d["co"]) - sum(k for _, _, k in LA.SETS) * 21; q = d["co"][:n].astype(float).reshape(-1, 6, 3, 3).mean(2); col = d["col"][:n].reshape(-1, 6, 3, 3)[:, 0, 0]; p = P[0]; B = kit.BVH(p["x"], p["t"]); f, b, dd = B.closest(q.reshape(-1, 3)); U = np.einsum("nk,nkj->nj", b, p["auv"][f]).reshape(-1, 6, 2); isl = p["isl"][f].reshape(-1, 6); ok = (isl == isl[:, :1]).all(1) & (dd.reshape(-1, 6).max(1) < .005); px = np.stack([U[..., 0] * R - .5, (1 - U[..., 1]) * R - .5], -1); g = np.nonzero(ok & (np.linalg.norm(np.diff(px, axis=1), axis=2).max(1) < 60))[0]
    a = np.zeros((R, R), np.uint8); cv2.polylines(a, list(np.round(px[g] * 16).astype(np.int32)), False, 255, 3, cv2.LINE_AA, 4); COL[:] = COL * (1 - .36 * cv2.GaussianBlur(a.astype(np.float32) / 255, (0, 0), 6) * DONE)[..., None]          # the shadow they throw between each other
    for c in sorted(np.unique(col[g], axis=0), key=lambda v: -v.sum()):          # the grey ones below, as on the finished texture: on top they made him an old man
        j = g[np.abs(col[g] - c).max(1) < 1e-4]; a = np.zeros((R, R), np.float32)
        for i in range(6): im = np.zeros((R, R), np.uint8); cv2.polylines(im, list(np.round(px[j][i::6] * 16).astype(np.int32)), False, 255, 1, cv2.LINE_AA, 4); a = a + (1 - a) * im.astype(np.float32) / 255 * HAIR_
        a = np.where(DONE, a, 0); COL[:] = COL * (1 - a[..., None]) + np.minimum(c, np.array([.062, .048, .037])).astype(np.float32) * a[..., None]; gy, gx = np.gradient(cv2.GaussianBlur(a, (0, 0), 1.0)); NRM[..., 0] -= 1.1 * gx; NRM[..., 1] += 1.1 * gy
    say("%d hairs of the brows drawn" % len(g))
HAIR_ = float(os.environ.get("HAIR_", .50))

if __name__ == "__main__":
    head(); mouth(); eyes(); hairs(); X1 = int(.70 * R); s = (slice(0, R), slice(0, X1)); a, b, c = spread(DONE[s], COL[s], NRM[s], MOS[s]); say("edges spread"); B, N, O, K = np.zeros((R, R, 4), np.uint8), np.zeros((R, R, 3), np.uint8), np.zeros((R, R, 4), np.uint8), np.zeros((R, R), np.uint8); r = (slice(3, R - 3), slice(3, X1 - 3)); u8 = lambda v: np.clip(v * 255 + .5, 0, 255).astype(np.uint8); B[r] = np.dstack([u8(srgb(a[..., ::-1])), np.full(a.shape[:2], 255, np.uint8)])[3:-3, 3:-3]; N[r] = u8(unit(b)[..., ::-1] * .5 + .5)[3:-3, 3:-3]; O[r] = np.dstack([u8(c[..., 0] * 0), u8(c[..., 1]), u8(c[..., 0]), u8(c[..., 2])])[3:-3, 3:-3]; K[r] = 255
    for k, v in (("BaseColor", B), ("Normal", N), ("MetallicOcclusionSmoothness", O), ("mask", K)): cv2.imwrite("%s/head_Skin_%s.png" % (OUT, k), v, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    LA.paint(OUT); say("written")
