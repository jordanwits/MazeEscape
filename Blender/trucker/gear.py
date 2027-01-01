"""Shared by cap.py and shades.py: his head in the A-pose, rigid parts on the head bone, islands of a texture atlas measured in millimetres, noise and colour helpers.
The head is cache/head_hi.npz as soon as cache/face_done.txt says the face is finished, before that the bare base; both scripts fit themselves to it."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit, joints
from sculpt import ss, noise3
cv2.setNumThreads(2)
FIN = os.environ.get("GEAR_FINAL", HERE + "/cache/final"); TEX = os.environ.get("GEAR_TEX", HERE + "/../textures/trucker"); EYE = np.array(joints.EYE) * joints.SCALE + (0, 0, joints.LIFT)
world = lambda c: c * joints.SCALE + (0, 0, joints.LIFT)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

# ---------- his head
def head():
    """skin of the head above the chin in the A-pose: points, triangles"""
    f = HERE + "/cache/head_hi.npz"
    if os.path.exists(HERE + "/cache/face_done.txt") and os.path.exists(f): d = np.load(f); c = world(d["co"].astype(float)); t = d["tris"]
    else: d = np.load(HERE + "/cache/base_L3.npz"); c = world(d["co"].astype(float)); q = d["loops"].reshape(-1, 4) if (d["total"] == 4).all() else None; t = np.concatenate([q[:, :3], q[:, [0, 2, 3]]]) if q is not None else __import__("body").tris_of(d)
    t = t[c[t][:, :, 2].min(1) > 1.60]; u, i = np.unique(t, return_inverse=True); return c[u], i.reshape(-1, 3).astype(np.int32)
class Head:
    def __init__(s): s.co, s.t = head(); s.n = kit.vertex_normals(s.co, s.t); s.B = kit.BVH(s.co, s.t)
    def ray(s, o, d):
        """distance to the first skin hit, nan if none"""
        o = np.atleast_2d(np.asarray(o, float)); i, _, r = s.B.rays(o, np.broadcast_to(np.asarray(d, float), o.shape).copy()); return np.where(i >= 0, r, np.nan)
    def off(s, q):
        """signed distance of points to the skin, positive outside, and the skin's normal there"""
        q = np.asarray(q, float).reshape(-1, 3); i, b, d = s.B.closest(q); n = unit(np.einsum("nk,nkj->nj", b, s.n[s.t[i]])); p = np.einsum("nk,nkj->nj", b, s.co[s.t[i]]); return np.where(((q - p) * n).sum(1) < 0, -1, 1) * d, n

# ---------- meshes
def stand(c, n):
    """rigid on the head bone, from the A-pose to the standing pose"""
    import stance; from body import a_pose, IX
    A, B = a_pose(), stance.pose(); i = IX["Head"]; M = B.A[i] @ np.linalg.inv(A.A[i]); return (c - A.t[i]) @ M.T + B.t[i], unit(n @ M.T)
class Part:
    """grids of points with their texture coordinates; normals are shared wherever points of one group coincide, so seams do not show"""
    def __init__(s): s.d = {k: [] for k in ("co", "uv", "tris", "nrm", "g")}; s.n = 0
    def grid(s, G, uv, group=0, out=None):
        """G (n,m,3), uv (n,m,2). out: a point inside, or a function giving the outward direction, so the faces look the right way round"""
        G = np.asarray(G, float); n, m = G.shape[:2]; i = np.arange(n * m).reshape(n, m); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); s.tri(G.reshape(-1, 3), np.r_[np.c_[a, b, c], np.c_[a, c, d]], np.asarray(uv, float).reshape(-1, 2), group, out)
    def tri(s, co, t, uv, group=0, out=None):
        f = np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]); k = np.linalg.norm(f, axis=1) > 1e-13; t, f = t[k], f[k]
        if out is not None: m = co[t].mean(1); w = out(m) if callable(out) else m - np.asarray(out, float); t = t[:, [0, 2, 1]] if (f * w).sum() < 0 else t
        for q, v in zip(("co", "uv", "tris", "g"), (co, uv, t + s.n, np.full(len(co), group))): s.d[q].append(v)
        s.n += len(co)
    def done(s):
        c, u, t, g = (np.concatenate(s.d[k]) for k in ("co", "uv", "tris", "g")); _, i = np.unique(np.c_[np.round(c * 2e5), g].astype(np.int64), axis=0, return_inverse=True); i = i.ravel(); w = np.zeros((i.max() + 1, 3)); w[i] = c; s.co, s.uv, s.tris, s.nrm = c, u, t.astype(np.int32), kit.vertex_normals(w, i[t].astype(np.int32))[i]; return s
    def save(s, name, tex, kind="cloth", **k):
        e, m = stand(s.co, s.nrm); os.makedirs(FIN, exist_ok=True); np.savez(FIN + "/%s.npz" % name, tris=s.tris, kind=kind, tex=tex, **{a: np.asarray(b, np.float32) for a, b in dict(co=s.co, stand=e, uv=s.uv, nrm=s.nrm, nrm_stand=m).items()}, **k); print("  %s: %d points, %d triangles" % (name, len(s.co), len(s.tris)))
def frames(p, up=(0, 0, 1)):
    """directions along a line of points and two across it that do not twist"""
    t = unit(np.gradient(p, axis=0)); a = np.array(up, float); A = []
    for q in t: a = a - q * (a @ q); a = a / np.linalg.norm(a); A.append(a)
    A = np.array(A); return t, A, np.cross(t, A)
def tube(p, r, k=6, up=(0, 0, 1), flat=1., phase=0., ends=True):
    """wire round a line; r one radius or one for each point, flat: thickness across `up` against along it. Returns the grid (n,k+1,3)"""
    p = np.asarray(p, float); r = np.broadcast_to(np.asarray(r, float), len(p)); t, a, b = frames(p, up); w = np.arange(k + 1) * 2 * np.pi / k + phase; g = p[:, None] + r[:, None, None] * (np.cos(w)[None, :, None] * a[:, None] + flat * np.sin(w)[None, :, None] * b[:, None])
    if ends: g = np.concatenate([np.repeat((p[0] - t[0] * r[0] * .5)[None, None], k + 1, 1), g, np.repeat((p[-1] + t[-1] * r[-1] * .5)[None, None], k + 1, 1)])
    return g

# ---------- paint
def lin(*c): c = np.array(c) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(x): return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def mix(a, b, t): return a + (b - a) * np.clip(t, 0, 1)[..., None]
def turned(k): q, u = np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3))); return q * np.sign(np.diag(u))
def fb(P, k, o=4, seed=0):
    """layered noise at points in metres, about -.6 to .6, every layer turned another way"""
    q = P.reshape(-1, 3).astype(float); r = 0; a = 1; s = 0
    for i in range(o): r = r + a * noise3(q @ turned(seed + i) * k * 2 ** i + 13.7 * i, seed + i); s += a; a *= .55
    return (r / s).reshape(P.shape[:-1])
class Isle:
    """a rectangle of the atlas, `s` texels per millimetre, showing u0..u1 by v0..v1 millimetres; v up"""
    def __init__(s, A, xy, box, dens): s.A, (s.x, s.y), (s.u0, s.v0, s.u1, s.v1), s.s = A, (int(q) for q in xy), box, dens; s.w, s.h = int(np.ceil((s.u1 - s.u0) * dens)), int(np.ceil((s.v1 - s.v0) * dens))
    def uv(s, m): m = np.asarray(m, float); return np.stack([(s.x + (m[..., 0] - s.u0) * s.s) / s.A, 1 - (s.y + (s.v1 - m[..., 1]) * s.s) / s.A], -1)
    def mm(s): return np.meshgrid((s.u0 + (np.arange(s.w) + .5) / s.s).astype(np.float32), (s.v1 - (np.arange(s.h) + .5) / s.s).astype(np.float32))
    def px(s, m): m = np.asarray(m, float); return np.stack([(m[..., 0] - s.u0) * s.s - .5, (s.v1 - m[..., 1]) * s.s - .5], -1)
    def fill(s, part, val, k=1):
        """values at the part's points spread over the texels (every k-th), carried on past the island's edge"""
        lo, hi = s.uv(np.array([[s.u0, s.v0], [s.u1, s.v1]])); uv = part.uv[part.tris]; c = uv.mean(1); m = ((c > lo) & (c < hi)).all(1); w, h = max(2, s.w // k), max(2, s.h // k); im, tid = kit.raster((uv[m] - lo) / (hi - lo), np.asarray(val, np.float32).reshape(len(part.co), -1)[part.tris[m]], w, h)
        _, lab = cv2.distanceTransformWithLabels((tid < 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); at = np.zeros(lab.max() + 1, np.int64); on = tid.ravel() >= 0; at[lab.ravel()[on]] = np.nonzero(on)[0]; im = im.reshape(-1, im.shape[2])[at[lab]]
        return cv2.resize(im, (s.w, s.h), interpolation=cv2.INTER_LINEAR).reshape(s.h, s.w, -1), cv2.resize((tid >= 0).astype(np.uint8), (s.w, s.h), interpolation=cv2.INTER_NEAREST) > 0
    def dist(s, line, closed=False):
        """distance of every texel from a line, millimetres"""
        m = np.full((s.h, s.w), 255, np.uint8); cv2.polylines(m, [np.round(s.px(line) * 16).astype(np.int32)], closed, 0, 1, cv2.LINE_8, 4); return cv2.distanceTransform(m, cv2.DIST_L2, 5) / s.s
def stitches(I, line, pitch=3., ln=2.2, wd=.55, seed=0, lost=.0, wave=.10):
    """thread along a line (millimetres): height 0..1 of the thread and the dimple it pulls into the cloth"""
    r = np.random.default_rng(seed); p = np.asarray(line, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; f = lambda q: np.stack([np.interp(q, l, p[:, 0]), np.interp(q, l, p[:, 1])], -1); o = np.zeros((I.h, I.w), np.float32); c = np.arange(pitch, l[-1] - pitch / 2, pitch); g = r.random(len(c)); g = np.convolve(g, np.ones(5) / 5, "same") if lost else g
    for k, q in enumerate(c):
        if lost and g[k] < np.quantile(g, lost): continue
        a, b = f(q - ln / 2 + r.normal(0, wave)), f(q + ln / 2 + r.normal(0, wave)); j = r.normal(0, wave * .6, 2); cv2.line(o, *(tuple(int(v) for v in np.round(I.px(e) * 16)) for e in (a + j, b - j)), float(r.uniform(.8, 1)), max(1, int(round(wd * I.s))), cv2.LINE_AA, 4)
    t = cv2.GaussianBlur(o, (0, 0), max(.5, wd * I.s * .22)); m = np.zeros((I.h, I.w), np.uint8); cv2.polylines(m, [np.round(I.px(p) * 16).astype(np.int32)], False, 255, 1, cv2.LINE_AA, 4); d = np.exp(-(cv2.distanceTransform((m < 128).astype(np.uint8), cv2.DIST_L2, 5) / I.s / (1.6 * wd)) ** 2); return np.clip(t * 1.25, 0, 1), d
class Atlas:
    def __init__(s, size): s.A = size; s.c = np.zeros((size, size, 3), np.float32); s.n = np.zeros((size, size, 3), np.float32); s.n[..., 2] = 1; s.m = np.zeros((size, size, 4), np.float32); s.m[..., 1] = 1; s.m[..., 3] = .2; s.a = np.ones((size, size), np.float32)
    def put(s, I, col, H, rough, ao=1., metal=0., alpha=1.):
        """H: relief in millimetres"""
        gx, gy = np.gradient(H, axis=1) * I.s, np.gradient(H, axis=0) * I.s; n = np.stack([-gx, gy, np.ones_like(gx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); y, x = max(I.y, 0), max(I.x, 0); q = (slice(y, min(I.y + I.h, s.A)), slice(x, min(I.x + I.w, s.A))); k = (slice(y - I.y, q[0].stop - I.y), slice(x - I.x, q[1].stop - I.x)); one = np.ones((I.h, I.w), np.float32)
        s.c[q] = col[k]; s.n[q] = n[k]; s.m[q] = np.stack([one * metal, one * ao, 0 * one, 1 - np.clip(one * rough, .03, 1)], -1)[k]; s.a[q] = (one * alpha)[k]
    def save(s, name, alpha=False):
        os.makedirs(TEX, exist_ok=True); b = lambda x: np.clip(x * 255 + .5, 0, 255).astype(np.uint8); w = lambda k, x: cv2.imwrite("%s/%s_%s.png" % (TEX, name, k), x[..., [2, 1, 0] + ([3] if x.shape[-1] == 4 else [])], [cv2.IMWRITE_PNG_COMPRESSION, 4]); c = b(srgb(s.c)); w("BaseColor", np.dstack([c, b(s.a)]) if alpha else c); w("Normal", b(s.n * .5 + .5)); w("MOS", b(s.m)); print("  textures %s_*, %d" % (name, s.A))
