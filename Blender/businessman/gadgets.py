"""Wristwatch, wedding ring and phone earpiece. Every seat is computed: the watch on his left forearm just above the hand, the ring on the first joint of his left ring finger, the earpiece in his right ear with its body along the cheek.
   python gadgets.py [texture size, 2048]     writes cache/final/watch_case.npz, watch_strap.npz, ring_gold.npz, ear_piece.npz and ../textures/businessman/Gadgets_*.png (GEAR_FINAL, GEAR_TEX = other folders for trials)
Watch: rigid on LeftForeArm; ring: on LeftHandRing1; earpiece: on Head. hands.py has to have run before; the head is cache/head_hi.npz once cache/face_done.txt exists, before that the bare base. Lengths in millimetres unless they say otherwise."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, cv2
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.spatial import ConvexHull
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit")
import kit, joints, stance, hands as HA
from body import a_pose, IX
from sculpt import ss, noise3
cv2.setNumThreads(2); MM = .001; A = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
FIN = os.environ.get("GEAR_FINAL", HERE + "/cache/final"); TEX = os.environ.get("GEAR_TEX", HERE + "/../textures/businessman")
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); PA, PS = a_pose(), stance.pose()
AT = -1.0          # middle of the watch, mm above the wrist joint (+ = towards the elbow)
def turn(bone): i = IX[bone]; M = PS.A[i] @ np.linalg.inv(PA.A[i]); return M, PS.t[i] - M @ PA.t[i]          # A-pose -> standing pose, rigid

# ---------------------------------------------------------------- meshes
class Part:
    """grids of points with their texture coordinates; normals are shared wherever points of one group coincide, so seams do not show"""
    def __init__(s, bone): s.bone = bone; s.d = {k: [] for k in ("co", "uv", "tris", "g")}; s.n = 0
    def grid(s, G, uv, group=0, out=None):
        """G (n,m,3), uv (n,m,2). out: a point inside, or a function giving the outward direction, so the faces look the right way round"""
        G = np.asarray(G, float); n, m = G.shape[:2]; i = np.arange(n * m).reshape(n, m); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); co = G.reshape(-1, 3); t = np.r_[np.c_[a, b, c], np.c_[a, c, d]]; f = np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]); k = np.linalg.norm(f, axis=1) > 1e-13; t, f = t[k], f[k]
        if out is not None: q = co[t].mean(1); w = out(q) if callable(out) else q - np.asarray(out, float); t = t[:, [0, 2, 1]] if (f * w).sum() < 0 else t
        [s.d[q].append(v) for q, v in zip(("co", "uv", "tris", "g"), (co, np.asarray(uv, float).reshape(-1, 2), t + s.n, np.full(len(co), group)))]; s.n += len(co)
    def done(s):
        c, u, t, g = (np.concatenate(s.d[k]) for k in ("co", "uv", "tris", "g")); _, i = np.unique(np.c_[np.round(c * 2e5), g].astype(np.int64), axis=0, return_inverse=True); i = i.ravel(); w = np.zeros((i.max() + 1, 3)); w[i] = c; s.co, s.uv, s.tris, s.nrm = c, u, t.astype(np.int32), kit.vertex_normals(w, i[t].astype(np.int32))[i]; return s
    def save(s, name):
        M, o = turn(s.bone); os.makedirs(FIN, exist_ok=True); np.savez(FIN + "/%s.npz" % name, tris=s.tris, kind="hard", tex="Gadgets", bone=s.bone, **{a: np.asarray(b, np.float32) for a, b in dict(co=s.co, stand=s.co @ M.T + o, uv=s.uv, nrm=s.nrm, nrm_stand=unit(s.nrm @ M.T)).items()}); print("  %s: %d points, %d triangles" % (name, len(s.co), len(s.tris)))
class Frame:
    """local axes of a thing; at() turns millimetres in it into metres in the A-pose"""
    def __init__(s, o, x, y, z): s.o, s.R = np.asarray(o, float), np.stack([x, y, z])
    def at(s, p): return s.o + np.asarray(p, float) @ s.R * MM
    def to(s, q): return (np.asarray(q, float) - s.o) @ s.R.T / MM
near = lambda p: (lambda q: q - p[np.argmin(((q[:, None] - p[None]) ** 2).sum(2), 1)])
length = lambda p: np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
def even(p, n): l = length(p); return np.stack([np.interp(np.linspace(0, l[-1], n), l, p[:, k]) for k in range(p.shape[1])], 1)
def revolve(r, z, n, a0=0.): w = a0 + np.arange(n + 1) * 2 * np.pi / n; w[-1] = w[0]; return np.stack([np.asarray(r)[:, None] * np.cos(w), np.asarray(r)[:, None] * np.sin(w), np.repeat(np.asarray(z, float)[:, None], n + 1, 1)], -1)
def tube(p, r, k=8, flat=1., up=(0, 0, 1)):
    """wire round a line (metres); r in metres, one or one per point; the ends are closed"""
    p = np.asarray(p, float); r = np.broadcast_to(np.asarray(r, float), len(p)); t = unit(np.gradient(p, axis=0)); a = np.array(up, float); F = []
    for q in t: a = unit(a - q * (a @ q)); F.append(a)
    a = np.array(F); b = np.cross(t, a); w = np.arange(k + 1) * 2 * np.pi / k; w[-1] = 0; g = p[:, None] + r[:, None, None] * (np.cos(w)[None, :, None] * a[:, None] + flat * np.sin(w)[None, :, None] * b[:, None]); e = lambda i, s: np.concatenate([(p[i] + s * t[i] * r[i] * .55 * 1. + (g[i] - p[i]) * .02)[None], (p[i] + s * t[i] * r[i] * .40 + (g[i] - p[i]) * .62)[None]]); return np.concatenate([e(0, -1), g, e(-1, 1)[::-1]])
def round_uv(I, G, u0=0., v=None):
    """texture coordinates of a tube: along it in millimetres, round it over the island's height"""
    l = length(G.mean(1)) / MM; v = v or (I.v0, I.v1); return I.uv(np.stack(np.broadcast_arrays(u0 + l[:, None], np.linspace(*v, G.shape[1])[None]), -1))

# ---------------------------------------------------------------- the texture's islands, packed on shelves
class Isle:
    """a rectangle of the atlas, `s` texels per millimetre (for 2048), showing u0..u1 by v0..v1 millimetres; v up"""
    def __init__(s, box, dens): (s.u0, s.v0, s.u1, s.v1), s.s = box, dens * A / 2048; s.w, s.h = int(np.ceil((s.u1 - s.u0) * s.s)), int(np.ceil((s.v1 - s.v0) * s.s))
    def uv(s, m): m = np.asarray(m, float); return np.stack([(s.x + (m[..., 0] - s.u0) * s.s) / A, 1 - (s.y + (s.v1 - m[..., 1]) * s.s) / A], -1)
    def mm(s): return np.meshgrid((s.u0 + (np.arange(s.w) + .5) / s.s).astype(np.float32), (s.v1 - (np.arange(s.h) + .5) / s.s).astype(np.float32))
    def px(s, m): m = np.asarray(m, float); return np.stack([(m[..., 0] - s.u0) * s.s - .5, (s.v1 - m[..., 1]) * s.s - .5], -1)
    def fill(s, part, val, k=1):
        """values at the part's points spread over the texels (every k-th), carried on past the edge of what is used"""
        lo, hi = s.uv(np.array([[s.u0, s.v0], [s.u1, s.v1]])); uv = part.uv[part.tris]; c = uv.mean(1); m = ((c > lo) & (c < hi)).all(1); w, h = max(2, s.w // k), max(2, s.h // k); im, tid = kit.raster((uv[m] - lo) / (hi - lo), np.asarray(val, np.float32).reshape(len(part.co), -1)[part.tris[m]], w, h)
        _, lab = cv2.distanceTransformWithLabels((tid < 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); at = np.zeros(lab.max() + 1, np.int64); on = tid.ravel() >= 0; at[lab.ravel()[on]] = np.nonzero(on)[0]; im = im.reshape(-1, im.shape[2])[at[lab]]; return im if k == 1 else cv2.resize(im, (s.w, s.h), interpolation=cv2.INTER_LINEAR).reshape(s.h, s.w, -1)
    def draw(s, lines, wd, closed=False, soft=0.):
        """strokes `wd` millimetres wide, 0..1, with smooth edges"""
        m = np.full((s.h, s.w), 255, np.uint8); [cv2.polylines(m, [np.round(s.px(np.asarray(l, float)) * 16).astype(np.int32)], closed, 0, 1, cv2.LINE_8, 4) for l in lines]; d = cv2.distanceTransform(m, cv2.DIST_L2, 5) / s.s; return np.clip((wd / 2 - d) * s.s * .8 + .5, 0, 1) if not soft else np.exp(-np.maximum(d - wd / 2, 0) ** 2 / soft ** 2)
LUG = [Isle((0, 0, 24, 15), 9) for _ in range(4)]
I = dict(dial=Isle((-17.6, -17.6, 17.6, 17.6), 24), flank=Isle((0, 0, 127, 15.5), 11), crown=Isle((0, 0, 22, 9), 12), back=Isle((-18, -18, 18, 18), 3), strap12=Isle((0, 0, 92, 22), 10.5), strap6=Isle((0, 0, 138, 22), 10.5), in12=Isle((0, 0, 92, 24), 4), in6=Isle((0, 0, 138, 24), 4), buckle=Isle((0, 0, 82, 8), 11), pin=Isle((0, 0, 20, 6), 9), keeper=Isle((0, 0, 60, 7), 11), ring=Isle((0, 0, 66, 15), 11),
    body=Isle((-7, 0, 62, 44), 13), bud=Isle((0, 0, 40, 18), 8), loop=Isle((0, 0, 118, 10), 9), **{"lug%d" % k: q for k, q in enumerate(LUG)})
def shelves():
    g = 3 + A // 512; row = []          # of every shelf: left end of what is free, lower edge, height
    for q in sorted(I.values(), key=lambda q: -q.h):
        k = next((k for k, r in enumerate(row) if r[0] + q.w + g <= A and r[2] >= q.h), None)
        if k is None: k = len(row); row.append([g, g if not row else row[-1][1] + row[-1][2] + g, q.h])
        q.x, q.y = row[k][0], row[k][1]; row[k][0] += q.w + g
    assert row[-1][1] + row[-1][2] + g <= A, "the atlas is too small: %d" % (row[-1][1] + row[-1][2])
shelves()

# ---------------------------------------------------------------- the watch
class Wrist:
    """his left wrist in both poses, seen from the forearm bone (A-pose, metres), and the watch's own frame: x to the fingers (three o'clock), y to the little finger's side (twelve), z out of the back of the wrist"""
    def __init__(s):
        x, t = HA.posed(PA, 1); y, _ = HA.posed(PS, 1); M, o = turn("LeftForeArm"); s.B = [kit.BVH(q, t) for q in (x, (y - o) @ M)]; s.skin = x, t; h = lambda k: PA.heads["mixamorig:" + k]; w = h("LeftHand"); a = unit(w - h("LeftForeArm")); bk = PA.A[IX["LeftForeArm"]] @ HA.frame()[3]; bk = unit(bk - (bk @ a) * a); y = np.cross(bk, a); assert y @ (h("LeftHandThumb1") - w) < 0; c = w - a * AT * MM; F = Frame(c, a, y, bk); R = s.round(F, np.radians([0, 90, 180, 270])).mean(1); F = Frame(F.at([0, (R[1] - R[3]) / 2, 0]), a, y, bk)          # middle between thumb's and little finger's side
        g = np.array([(u, v) for u in np.linspace(-16, 16, 9) for v in np.linspace(-9, 9, 7)]); z = s.up(F, g); k, *_ = np.linalg.lstsq(np.c_[g, np.ones(len(g))], z, rcond=None); n = unit(np.array([-k[0], -np.clip(k[1], -.12, .12), 1.])); x = unit(np.array([1, 0, 0]) - n[0] * n); D = np.stack([x, np.cross(n, x), n]) @ F.R; F = Frame(F.at([0, 0, k[2]]), *D); g = np.array([(r * np.cos(w), r * np.sin(w)) for r in (0, 6, 12, 17) for w in np.linspace(0, 2 * np.pi, 24)]); F.o = F.at([0, 0, s.up(F, g, 40).max() + .15]); s.F = F; print("  watch leans %.0f degrees along the arm, %.0f across" % tuple(np.degrees(np.arctan(k[:2]))))
    def up(s, F, g, far=60):
        """height of the skin over the frame's plane at points (x, y), the higher of both poses"""
        o = F.at(np.c_[g, np.full(len(g), float(far))]); return max_([far - B.rays(o, np.tile(-F.R[2], (len(g), 1)))[2] / MM for B in s.B])
    def round(s, F, th, xs=(-10, -5, 0, 5, 10), zc=0.):
        """radius of the wrist round a point zc under the frame, at angles th (0 = back of the wrist, + = little finger's side), for every x"""
        d = np.sin(th)[:, None] * F.R[1] + np.cos(th)[:, None] * F.R[2]; return np.stack([max_([B.rays(F.at(np.tile((x, 0, zc), (len(th), 1))), d)[2] / MM for B in s.B]) for x in xs], 1)
def max_(q): q = np.stack(q); q[q > 1e6] = -np.inf; return q.max(0)
CASE = [(16.5, .0), (18.6, .5), (19.7, 1.5), (20.0, 2.7), (20.0, 5.3), (19.5, 6.0)]; BEZEL = [(19.5, 6.0), (19.0, 6.5), (18.3, 6.85), (17.7, 6.8), (17.35, 6.45)]; GLASS = [(17.35, 6.45), (17.05, 7.1), (16.2, 7.65), (12.5, 8.25), (7., 8.8), (2.5, 8.98), (.001, 9.0)]
def case(W):
    P = Part("LeftForeArm"); F = W.F; N = 48; zz = lambda q: q - F.at((0, 0, 3.)); disc = lambda G: np.asarray(G)[..., :2]; l = 0
    for g, pr in ((1, CASE), (2, BEZEL)):
        p = np.array(pr); G = revolve(p[:, 0], p[:, 1], N, -np.pi / 2); m = l + length(p); l = m[-1]; P.grid(F.at(G), I["flank"].uv(np.stack(np.broadcast_arrays(np.linspace(.6, 126.3, N + 1)[None], .5 + m[:, None]), -1)), g, zz)
    p = np.array(GLASS); G = revolve(p[:, 0], p[:, 1], N, -np.pi / 2); P.grid(F.at(G), I["dial"].uv(disc(G)), 3, zz); G = revolve([16.5, .001], [0, 0], N, -np.pi / 2); P.grid(F.at(G), I["back"].uv(disc(G)), 4, lambda q: np.tile(-F.R[2], (len(q), 1)))
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):          # lugs: bent horns that hold the strap's pins
        y = np.array([16.0, 19.0, 21.3, 23.2, 24.4]); hi = np.array([5.2, 5.0, 4.1, 2.4, .9]); lo = np.array([1.6, 1.4, .7, -.5, -.9]); xi, xo = np.full(5, 10.4), np.array([13.4, 13.4, 13.2, 12.9, 12.4]); q = np.stack([np.stack([x * sx, y * sy, z], -1) for x, z in ((xi, lo), (xi, hi - .35), (xi + .4, hi), (xo - .5, hi), (xo, hi - .5), (xo, lo), (xi, lo))], 1); v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[1], axis=0), axis=1))]; end = np.repeat(q[-1:].mean(1, keepdims=True), 7, 1); m = np.c_[length(q.mean(1))]
        P.grid(F.at(q), LUG[k].uv(np.stack(np.broadcast_arrays(1 + m, v[None]), -1)), 10 + k, near(F.at(q[:, :6].mean(1)))); P.grid(F.at(np.concatenate([q[-1:], end])), LUG[k].uv(np.stack(np.broadcast_arrays(np.array([[13.], [16.5]]), v[None]), -1)), 20 + k, F.at(q[2].mean(0)))
    r = [2.0, 2.0, 3.1, 3.2, 3.2, 3.0, .001]; h = [19.5, 20.6, 20.6, 20.9, 23.3, 23.7, 23.8]; G = revolve(r, h, 14); G = np.stack([G[..., 2], G[..., 0], G[..., 1] + 3.4], -1); P.grid(F.at(G), I["crown"].uv(np.stack(np.broadcast_arrays(np.linspace(.6, 21.4, 15)[None], .5 + length(np.c_[r, h])[:, None] * .78), -1)), 30, F.at((21.5, 0, 3.4))); return P
LAP, TAIL = 2.7, 46.          # how far the strap's loose end lies above its other half, and how long it is
class Band:
    """the strap's middle line, taut round wrist and pins, in the watch's y-z plane: from the pin at twelve over the little finger's side and the palm to the pin at six"""
    def __init__(s, W):
        th = np.radians(np.arange(0, 360, 3.)); zc = -23.; R = W.round(W.F, th, zc=zc); g = np.polyfit((-10, -5, 0, 5, 10), R.T, 1)[0]; f = np.fft.rfft(g); f[6:] = 0; g = np.fft.irfft(f, len(g)); r = (R - g[:, None] * (-10, -5, 0, 5, 10)).max(1); d = np.c_[np.sin(th), np.cos(th)]; q = d * r[:, None] + (0, zc); q = q[ConvexHull(q).vertices]; q = off(q, 1. + 1.25); pin = np.array([(22.6, .9), (-22.6, .9)]); q = np.r_[q[(q[:, 1] < -2.) | (np.abs(q[:, 0]) > 26.)], pin]; h = ConvexHull(q); q = q[h.vertices]; i = np.argmin(np.linalg.norm(q - pin[0], axis=1)); q = np.roll(q, -i, 0); q = q if q[1, 0] > 0 or q[1, 1] < q[0, 1] else np.r_[q[:1], q[:0:-1]]; j = np.argmin(np.linalg.norm(q - pin[1], axis=1)); q = q[:j + 1]; q = q if q[len(q) // 8, 0] > 0 else q[::-1]
        p = even(q, 400)
        for _ in range(60): p[1:-1] += .5 * ((p[:-2] + p[2:]) / 2 - p[1:-1])
        s.p = p; s.l = length(p); s.L = s.l[-1]; t = unit(np.gradient(p, axis=0)); s.n = np.c_[-t[:, 1], t[:, 0]]; s.n *= np.sign((s.n * (p - (0, -22))).sum(1).mean()); a = np.degrees(np.arctan2(p[:, 0], p[:, 1] - zc)) % 360; s.g = np.interp(a, np.r_[np.degrees(th), 360], np.r_[g, g[0]]) * ss(s.l / 16) * ss((s.L - s.l) / 16); s.end = s.l[np.argmin(p[:, 1] - .10 * p[:, 0])]; print("  strap %.0f mm from pin to pin, buckle %.0f mm from the one at twelve; the wrist is %.0f mm round there" % (s.L, s.end, np.linalg.norm(np.diff(np.r_[d, d[:1]] * np.r_[R[:, 2], R[:1, 2]][:, None], axis=0), axis=1).sum()))
    def at(s, l, x, up):
        """point at l along the middle line, x across it, `up` outwards"""
        f = lambda v: np.interp(l, s.l, v); g = f(s.g); k = up + g * x; return np.stack([x + 0 * k, f(s.p[:, 0]) + f(s.n[:, 0]) * k, f(s.p[:, 1]) + f(s.n[:, 1]) * k], -1)
def off(q, d):
    """convex outline moved outwards"""
    c = q.mean(0); q = even(np.r_[q, q[:1]], 241)[:-1]; t = np.roll(q, -1, 0) - np.roll(q, 1, 0); n = unit(np.c_[t[:, 1], -t[:, 0]]); n *= np.sign((n * (q - c)).sum(1))[:, None]; return q + n * d
T_ = 2.5; OUT = [(-1, -.30), (-1, .22), (-.90, .46), (-.45, .50), (.45, .50), (.90, .46), (1, .22), (1, -.30)]; IN = [(1, -.30), (.93, -.50), (-.93, -.50), (-1, -.30)]
def strap(W, B):
    P = Part("LeftForeArm"); F = W.F; rib = lambda l, hw, up, pr: np.stack([F.at(B.at(l, hw * x, up + T_ * z)) for x, z in pr], 1); b = B.end; cen = lambda l, up: near(F.at(B.at(l, 0 * l, up)))
    l = np.r_[-.9, 0, np.linspace(1.5, b - 3, 21), b - 1.6]; hw = np.interp(l, [0, b], [10, 9.2]); up = 0 * l
    l6 = np.r_[B.L + .9, B.L, np.linspace(B.L - 1.5, b + 7, 17), np.linspace(b + 4, b - TAIL + 5, 15), b - TAIL + 2, b - TAIL + .6, b - TAIL]; hw6 = np.interp(l6, [b - TAIL, b - TAIL + .6, b - TAIL + 2, b - TAIL + 5, b + 4, B.L], [2., 5.2, 7.4, 8.8, 9.0, 10]); up6 = LAP * ss((b + 9 - l6) / 9.)
    for k, (l, hw, up, o, i) in enumerate(((l, hw, up, "strap12", "in12"), (l6, hw6, up6, "strap6", "in6"))):
        m = np.abs(l - l[0]) + .5; c = cen(l, up); cl = lambda G: np.concatenate([G[:1].mean(1, keepdims=True).repeat(G.shape[1], 1), G, G[-1:].mean(1, keepdims=True).repeat(G.shape[1], 1)]); U = lambda I_, pr, y0: I_.uv(np.stack([np.repeat(np.r_[m[0] - .4, m, m[-1] + .6][:, None], len(pr), 1), y0 + np.r_[hw[0], hw, hw[-1]][:, None] * np.array(pr)[:, 0] + np.array([0, .9, .9, .9, .9, .9, .9, 0])[:len(pr)] * np.sign(np.array(pr)[:, 0]) * 0], -1))
        P.grid(cl(rib(l, hw, up, OUT)), U(I[o], OUT, 11.), 1 + 2 * k, c); P.grid(cl(rib(l, hw, up, IN)), U(I[i], IN, 12.), 1 + 2 * k, c)
    lk = b - 15.; q = [(-10.2, -1.35), (-10.2, LAP + 1.0), (-9.6, LAP + 1.75), (9.6, LAP + 1.75), (10.2, LAP + 1.0), (10.2, -1.35), (-10.2, -1.35)]; G = np.stack([np.stack([F.at(B.at(np.array([lk + d]), x, u if u < 0 else u - e)[0]) for x, u in q]) for d, e in ((-3.0, .55), (-2.5, 0), (2.5, 0), (3.0, .55))]); v = length(np.array(q)); P.grid(G, I["keeper"].uv(np.stack(np.broadcast_arrays(v[None], np.array([.5, 1.2, 5.8, 6.5])[:, None]), -1)), 7, near(np.stack([F.at(B.at(np.array([lk]), x, LAP / 2)[0]) for x in (-5., 0, 5.)]))); return P
def buckle(P, W, B):
    """a steel frame round both halves of the strap and the tongue through one of the holes"""
    F = W.F; b = B.end; c = np.array([(-11.0, -2.0), (-11.0, 7.5), (-9.2, 9.6), (0, 10.2), (9.2, 9.6), (11.0, 7.5), (11.0, -2.0), (9.6, -3.4), (0, -3.6), (-9.6, -3.4), (-11.0, -2.0)]); up = lambda y: 1.0 + 1.6 * ss((y + 3) / 9); p = np.stack([F.at(B.at(np.array([b + y]), x, up(y))[0]) for x, y in c]); n = len(p) - 1; t = unit(np.roll(p[:-1], -1, 0) - np.roll(p[:-1], 1, 0)); k = np.argmin(np.abs(B.l - b)); z = unit(np.array([0, *B.n[k]]) @ F.R); G = []
    for i in range(n + 1): i %= n; a = z; e = unit(np.cross(t[i], a)); w = np.arange(7) * np.pi / 3 + np.pi / 6; w[-1] = w[0]; G.append(p[i] + (np.cos(w)[:, None] * a * 1.0 + np.sin(w)[:, None] * e * 1.15) * MM)
    G = np.array(G); P.grid(G, round_uv(I["buckle"], G, .5), 40, near(p)); y = np.array([-3.4, -1., 2, 6, 9.4, 10.3]); q = np.stack([F.at(B.at(np.array([b + v]), 0., u)[0]) for v, u in zip(y, (1.6, 3.6, LAP + 1.75, LAP + 1.7, 3.9, 3.7))]); G = tube(q, .8 * MM, 6, up=z); P.grid(G, round_uv(I["pin"], G, .5), 41, near(q))

# ---------------------------------------------------------------- the ring
def ring():
    """5 wide, 2 thick, at the root of the finger; a slightly oval circle that lies a little inside the skin"""
    P = Part("LeftHandRing1"); a, e = (PA.heads["mixamorig:LeftHandRing%d" % k] for k in (1, 2)); x = unit(e - a); L = np.linalg.norm(e - a); q, t = HA.posed(PA, 1); y_, _ = HA.posed(PS, 1); M, o = turn("LeftHandRing1"); Bs = [kit.BVH(v, t) for v in (q, (y_ - o) @ M)]; bk = PA.A[IX["LeftHandRing1"]] @ HA.frame()[3]; z = unit(bk - (bk @ x) * x); y = np.cross(z, x); at = .615 * L; c = a + x * at; th = np.linspace(0, 2 * np.pi, 72, endpoint=False); d = np.cos(th)[:, None] * y + np.sin(th)[:, None] * z
    for _ in range(3): R = np.stack([np.mean([B.rays(np.tile(c + x * v * MM, (72, 1)), d)[2] for B in Bs], 0) / MM for v in (-2.5, 0, 2.5)], 1).mean(1); c = c + (d * (R - R.mean())[:, None]).mean(0) * 2 * MM
    ry, rz = (max(R[np.abs(np.cos(th - w)) > .985].mean() for w in (w0,)) for w0 in (0, np.pi / 2)); m = (ry + rz) / 2; ry, rz = m + np.clip(ry - m, -.35, .35) - .15, m + np.clip(rz - m, -.35, .35) - .15; F = Frame(c, x, y, z); pr = np.array([(-2.3, -.45), (-2.5, .2), (-2.35, .95), (-1.5, 1.4), (0, 1.55), (1.5, 1.4), (2.35, .95), (2.5, .2), (2.3, -.45)]); n = 40; w = np.arange(n + 1) * 2 * np.pi / n - np.pi / 2; w[-1] = w[0]; G = np.stack([np.stack([np.full(n + 1, u), (ry + h) * np.cos(w), (rz + h) * np.sin(w)], -1) for u, h in pr]); P.grid(F.at(G), I["ring"].uv(np.stack(np.broadcast_arrays(np.linspace(.5, 65.5, n + 1)[None], 1.5 + length(pr)[:, None] * 1.9), -1)), 1, near(F.at(np.stack([0 * w, ry * np.cos(w), rz * np.sin(w)], -1))))
    gap = R - np.hypot(ry * np.cos(th), rz * np.sin(th)); print("  ring: finger %.1f mm round there, %.1f x %.1f mm inside, %.0f mm past the knuckle; the skin lies %.2f to %.2f mm outside its inner edge" % (2 * np.pi * R.mean(), 2 * ry, 2 * rz, at / MM, gap.min(), gap.max())); return P

# ---------------------------------------------------------------- the earpiece
def head():
    f = HERE + "/cache/head_hi.npz"; done = os.path.exists(HERE + "/cache/face_done.txt") and os.path.exists(f); d = np.load(f if done else HERE + "/cache/base_L3.npz"); t = d["tris"] if done else __import__("body").tris_of(d); c = d["co"].astype(float); k = (c[t][:, :, 0].max(1) < -.01) & (c[t][:, :, 2].min(1) > 1.42); u, i = np.unique(t[k], return_inverse=True); print("  seated on", "the finished head" if done else "the bare base"); return c[u] * joints.SCALE + (0, 0, joints.LIFT), i.reshape(-1, 3).astype(np.int32)
BIG = 1.05; LEN, WID, THK = 50 * BIG, 15 * BIG, 9 * BIG; REAR = 5.          # a little larger than life; REAR: how far it reaches behind the ear opening
def world(p): import face; return face.shape(np.array([p], float))[0] * joints.SCALE + (0, 0, joints.LIFT)          # a place on the base head -> the same place on his, metres
HOLE, CORNER = world((-.0745, -.0438, 1.5447)), world((-.0284, -.1370, 1.5008))          # ear opening and corner of the mouth
class Ear:
    def __init__(s):
        from scipy.optimize import linprog
        s.co, s.t = head(); s.n = kit.vertex_normals(s.co, s.t); s.B = kit.BVH(s.co, s.t); x = CORNER - HOLE; x[0] = 0; x = unit(x); z = np.array([-1., 0, 0]); y = np.cross(z, x); F = Frame(HOLE, x, y, z)          # first along the side of the head: x to the mouth, y up, z outwards
        g = np.array([(u, v) for u in np.linspace(-REAR, LEN - REAR, 23) for v in np.linspace(-WID / 2, WID / 2, 9) if in_plan(u, v)]); h = 60 - s.B.rays(F.at(np.c_[g, np.full(len(g), 60.)]), np.tile(-z, (len(g), 1)))[2] / MM; gap = np.interp(g[:, 0], [0, 12, 26, 40], [.5, .6, 3.0, 3.6]); r = linprog([g[:, 0].mean(), 0, 1], A_ub=-np.c_[g, np.ones(len(g))], b_ub=-(h + gap), bounds=[(-1, 1), (-.22, .22), (None, None)]); k = r.x
        n = unit(np.array([-k[0], -k[1], 1.])); x = unit(np.array([1, 0, 0]) - n[0] * n); D = np.stack([x, np.cross(n, x), n]) @ F.R; s.F = Frame(F.at((0, 0, k[2])), *D); d = s.off(s.F.at(np.c_[g, 0 * g[:, 0]])); print("  earpiece: turned %.0f degrees towards the cheek, its underside %.1f mm off the skin at the ear, %.1f to %.1f over the front half" % (-np.degrees(np.arctan(k[0])), d[g[:, 0] < 14].min(), d[g[:, 0] > 24].min(), d[g[:, 0] > 24].max()))
    def off(s, q, grad=False):
        """distance of points (metres) to the skin in millimetres, + outside"""
        i, b, d = s.B.closest(q); n = unit(np.einsum("nk,nkj->nj", b, s.n[s.t[i]])); p = np.einsum("nk,nkj->nj", b, s.co[s.t[i]]); d = np.where(((q - p) * n).sum(1) < 0, -1, 1) * d / MM; return (d, n) if grad else d
    def hook(s):
        """the loop: out of the body's upper edge, up in front of the ear, over its root and down in the groove behind it"""
        c = world((-.08, -.0420, 1.5530)); P = []
        for ph in np.radians(np.arange(-14, 142, 12.)):          # the groove between ear and skull: the spot a ray from outside reaches furthest in
            d = np.array([0, np.sin(ph), np.cos(ph)]); xs = np.arange(world((-.0885, 0, 1.55))[0], world((-.0710, 0, 1.55))[0], .0004); o = np.c_[xs, np.tile((c + d * .05)[1:], (len(xs), 1))]; i, _, r = s.B.rays(o, np.tile(-d, (len(xs), 1))); r = np.where((i >= 0) & (r < .047) & (s.off(o) > 0), r, 0); k = r >= r.max() - .0012; P.append(np.r_[xs[k].mean(), (c + d * (.05 - r.max() + R_ * MM))[1:]])
        F = s.F; a = F.at((1.5, WID / 2 - 2.2, THK * .45)); b = F.at((4.0, WID / 2 + 6., THK * .40)); q = np.r_[[a, b], P]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; q = make_interp_spline(l, q, 2)(np.linspace(0, l[-1], 34)); r = np.interp(np.arange(34), [0, 3, 8, 24, 33], [1.9, 1.6, R_, R_ * 1.05, R_ * 1.45])
        for i in range(160):          # out of the skin, then smooth again
            d, n = s.off(q, True); w = np.zeros_like(q); w[2:] = (np.maximum(r + .12 - d, 0) * .6)[2:, None] * n[2:] * MM; q = q + w
            if i < 140: q[2:-1] += .30 * ((q[1:-2] + q[3:]) / 2 - q[2:-1])
        d = s.off(q) - r; print("  loop %.0f mm long, skin %.1f to %.1f mm away (the first 8 mm stand free)" % (length(q)[-1] / MM, d[4:].min(), d[4:].max())); return q, r * MM
R_ = 1.35 * BIG
def in_plan(u, v): return plan(u) >= abs(v) - .01
def plan(u):
    """half width of the body at u: round behind, narrower and rounded in front"""
    u = np.asarray(u, float); a, b = -REAR, LEN - REAR; w = WID / 2 * (1 - .20 * ss((u - 12) / (b - 12))); r0, r1 = WID / 2, 4.2; return w * np.sqrt(np.clip(1 - np.clip((a + r0 - u) / r0, 0, 1) ** 2.3, 0, 1)) * np.sqrt(np.clip(1 - np.clip((u - b + r1) / r1, 0, 1) ** 2.3, 0, 1))
def body_sections():
    a, b = -REAR, LEN - REAR; u = np.r_[a + np.array([.0, .35, 1.3, 2.9, 5., 7.5]), np.linspace(a + 13, b - 9, 5), b - np.array([4.2, 2.3, .9, .25, 0])]; w = np.linspace(0, 2 * np.pi, 25); e = 2 / 3.3; c, s = np.cos(w), np.sin(w); y, z = np.sign(c) * np.abs(c) ** e, np.sign(s) * np.abs(s) ** e; hw = np.maximum(plan(u), .02); t = THK * (1 - .16 * ss((u - 14) / (b - 14))); k = np.maximum(np.clip(1 - np.clip((a + 2.6 - u) / 2.6, 0, 1) ** 2, 0, 1) ** .5 * np.clip(1 - np.clip((u - b + 2.4) / 2.4, 0, 1) ** 2, 0, 1) ** .5, .01); mid = THK * .5
    return u, np.stack([np.repeat(u[:, None], 25, 1), hw[:, None] * y, mid - (THK - t)[:, None] / 2 + (t * k)[:, None] / 2 * z + .35 * (np.abs(hw[:, None] * 0) + z > 0) * (1 - y ** 2) * k[:, None]], -1)
def earpiece(E):
    P = Part("Head"); F = E.F; u, G = body_sections(); girth = length(G[8]); v = np.r_[girth / girth[-1]] * 43 + .5; P.grid(F.at(G), I["body"].uv(np.stack(np.broadcast_arrays(u[:, None] , v[None]), -1)), 1, near(F.at(np.c_[u, 0 * u, 0 * u + THK / 2])))
    i = HOLE + np.array([.0045, 0, 0]); o = F.at((1.0, 0, 1.2)); ax = unit(i - o); L = np.linalg.norm(i - o) / MM; x = unit(np.cross(ax, (0, 0, 1))); B = Frame(o, x, np.cross(ax, x), ax); r = np.array([3.6, 3.5, 3.5, 5.7, 5.9, 5.0, 3.0, .001]) * BIG * .92; h = np.array([0, .32, .42, .46, .62, .82, .96, 1.]) * L; G = revolve(r, h, 14); P.grid(B.at(G), I["bud"].uv(np.stack(np.broadcast_arrays(np.linspace(.5, 39.5, 15)[None], .5 + (length(np.c_[r, h]) / length(np.c_[r, h])[-1] * 17)[:, None]), -1)), 2, B.at((0, 0, L * .6))); print("  bud %.1f mm long" % L)
    q, r = E.hook(); G = tube(q, r, 8, up=(1, 0, 0)); P.grid(G, round_uv(I["loop"], G, .5), 3, near(q)); return P

# ---------------------------------------------------------------- paint
def lin(*c): c = np.array(c) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(x): return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def mix(a, b, t): return a + (b - a) * np.clip(t, 0, 1)[..., None]
def turned(k): q, u = np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3))); return q * np.sign(np.diag(u))
def fb(P, k, o=4, seed=0):
    """layered noise at points in metres, about -.6 to .6, every layer turned another way"""
    q = P.reshape(-1, 3).astype(float); r = 0; a = 1; s = 0
    for i in range(o): r = r + a * noise3(q @ turned(seed + i) * k * 2 ** i + 13.7 * i, seed + i); s += a; a *= .55
    return (r / s).reshape(P.shape[:-1])
class Atlas:
    def __init__(s): s.c = np.zeros((A, A, 3), np.float32); s.c[:] = .02; s.n = np.zeros((A, A, 3), np.float32); s.n[..., 2] = 1; s.m = np.zeros((A, A, 4), np.float32); s.m[..., 1] = 1; s.m[..., 3] = .4
    def put(s, Q, col, H, rough, ao=1., metal=0.):
        """H: relief in millimetres"""
        gx, gy = np.gradient(H, axis=1) * Q.s, np.gradient(H, axis=0) * Q.s; n = np.stack([-gx, gy, np.ones_like(gx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); q = (slice(Q.y, Q.y + Q.h), slice(Q.x, Q.x + Q.w)); one = np.ones((Q.h, Q.w), np.float32); s.c[q] = np.clip(col, 0, 1); s.n[q] = n; s.m[q] = np.stack([one * metal, one * np.clip(ao, 0, 1), 0 * one, 1 - np.clip(one * rough, .03, 1)], -1)
    def save(s): os.makedirs(TEX, exist_ok=True); b = lambda x: np.clip(x * 255 + .5, 0, 255).astype(np.uint8); [cv2.imwrite("%s/Gadgets_%s.png" % (TEX, k), x[..., [2, 1, 0] + ([3] if x.shape[-1] == 4 else [])], [cv2.IMWRITE_PNG_COMPRESSION, 4]) for k, x in (("BaseColor", b(srgb(s.c))), ("Normal", b(s.n * .5 + .5)), ("MOS", b(s.m)))]; print("  textures Gadgets_*, %d" % A)
haze = lambda a, b: np.clip(.34 + .95 * a + .30 * b, 0, 1)          # a thin coat of dust, drifting from thick to thin without edges
def strokes(Q, n, lo, hi, seed, ang=None, bend=.12):
    """fine scratches, each a little different, 0..1"""
    r = np.random.default_rng(seed); o = np.zeros((Q.h, Q.w), np.float32)
    for _ in range(n): c = r.uniform((Q.u0, Q.v0), (Q.u1, Q.v1)); a = r.uniform(0, np.pi) if ang is None else r.normal(*ang); l = r.uniform(lo, hi) * r.uniform(.4, 1); x = np.linspace(-.5, .5, 7); p = np.c_[c[0] + x * l * np.cos(a) - r.normal(0, bend) * l * x * x * np.sin(a), c[1] + x * l * np.sin(a) + r.normal(0, bend) * l * x * x * np.cos(a)]; cv2.polylines(o, [np.round(Q.px(p) * 16).astype(np.int32)], False, float(r.uniform(.2, .9)), 1, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(o, (0, 0), .55)
def cracks():
    """the blow landed near two o'clock; from there cracks run to the edge, two of them right across: lines (mm) and the chip"""
    r = np.random.default_rng(17); hit = np.array([8.6, 7.4]); L = []
    def run(p, a, l, wob=.16, st=2.4):
        q = [np.array(p, float)]
        while len(q) * st < l and np.hypot(*q[-1]) < 17.4: b = a + r.normal(0, wob * 1.5); q.append(q[-1] + st * r.uniform(.6, 1.3) * np.array([np.cos(b), np.sin(b)]))          # glass breaks straight on, with small kinks
        return np.array(q)
    for a, l, w in ((3.62, 40, .10), (4.35, 40, .13), (5.35, 40, .14), (2.55, 40, .15), (1.5, 12, .2), (.35, 12, .2), (3.95, 7, .2)): L.append(run(hit, a, l, w))
    for i, k, a, l in ((0, 5, 4.25, 30), (1, 3, 3.75, 9), (2, 3, 4.75, 9), (3, 3, 3.0, 8)): q = L[i]; L.append(run(q[min(k, len(q) - 2)], a, l, .14))
    return L, hit
def paint(C, S, G_, E):
    T = Atlas(); skin = {}; rng = np.random.default_rng(3); every = [(C, "case"), (S, "strap"), (G_, "ring"), (E, "ear")]; hx, ht = HA.posed(PA, 1); Bw = [kit.BVH(np.concatenate([p.co for p in (C, S)] + [hx]), np.concatenate([C.tris, S.tris + len(C.co), ht + len(C.co) + len(S.co)])), kit.BVH(np.concatenate([G_.co, hx]), np.concatenate([G_.tris, ht + len(G_.co)])), kit.BVH(np.concatenate([E.co, EAR.co]), np.concatenate([E.tris, EAR.t + len(E.co)]))]; BV = dict(case=Bw[0], strap=Bw[0], ring=Bw[1], ear=Bw[2])
    def look(name):
        part, w = next((p, k) for p, k in every if name in OWN[k]); Q = I[name]; P = Q.fill(part, part.co); K = Q.fill(part, np.c_[part.co, part.nrm], 4)[::4, ::4]; a = BV[w].ao(K[..., :3].reshape(-1, 3), unit(K[..., 3:]).reshape(-1, 3), 48, .0004, .010).reshape(K.shape[:2]); return Q, *Q.mm(), P, cv2.resize(a, (Q.w, Q.h), interpolation=cv2.INTER_LINEAR)
    OWN = dict(case=["dial", "flank", "crown", "back", "buckle", "pin", "lug0", "lug1", "lug2", "lug3"], strap=["strap12", "strap6", "in12", "in6", "keeper"], ring=["ring"], ear=["body", "bud", "loop"]); STEEL, DIRT, DUST = lin(150, 148, 142), lin(58, 48, 37), lin(128, 114, 94)
    def steel(name, H=0., col=STEEL, grime=.5, sc=40):
        Q, u, v, P, a = look(name); n1, n2, n3 = fb(P, 120, 4, 21), fb(P, 520, 4, 25), fb(P, 2600, 2, 31); z = strokes(Q, int(sc * Q.w * Q.h / (Q.s ** 2) / 100) + 4, 1, 6, len(name)); g = np.clip(grime * (ss((.80 - a) / .45) + .40 * haze(n1, n2)), 0, .95); c = mix(np.broadcast_to(col, u.shape + (3,)) * (1 + .12 * n1 + .05 * n3 + .12 * z)[..., None], DIRT, g); T.put(Q, c * (.72 + .28 * a[..., None]), H + .004 * n3 - .006 * z, .36 + .10 * n1 + .12 * z + .35 * g, a, .92 * (1 - .75 * g)); return Q, u, v, a, n1, n2
    steel("flank"); steel("back"); [steel("lug%d" % k) for k in range(4)]; steel("buckle", sc=70); steel("pin"); Q = I["crown"]; u, v = Q.mm(); steel("crown", -.16 * ss((np.cos(u / 20.8 * 2 * np.pi * 24) + .2) / .8) * ((v > 2.6) & (v < 4.9)))
    # dial under the glass: everything drawn on one picture, as the glass is not see-through in the game
    Q, u, v, P, a = look("dial"); r = np.hypot(u, v); q3 = np.stack([u, v, 0 * u], -1) * MM; n1, n2, n3 = fb(q3, 90, 4, 51), fb(q3, 420, 4, 55), fb(q3, 2300, 3, 59); c = np.broadcast_to(lin(216, 213, 202), u.shape + (3,)) * (1 + .03 * n1 - .10 * ss((r - 11.5) / 5))[..., None]; pol = lambda d, r: np.array([r * np.sin(np.radians(d)), r * np.cos(np.radians(d))]); INK = lin(20, 20, 22)
    marks = np.maximum.reduce([Q.draw([[pol(30 * k, 11.2 if k % 3 else 10.4), pol(30 * k, 14.3)] for k in range(1, 12)], .95), Q.draw([[pol(0, 10.4) + (s, 0), pol(0, 14.3) + (s, 0)] for s in (-.85, .85)], .95), .8 * Q.draw([[pol(6 * k, 14.9), pol(6 * k, 15.6)] for k in range(60)], .18)]); c = mix(c, INK, marks)
    hand = lambda d, tail, tip, w: (lambda e, s: [e * -tail + s * w * .5, e * tip * .55 + s * w * .55, e * tip + s * w * .22, e * tip - s * w * .22, e * tip * .55 - s * w * .55, e * -tail - s * w * .5])(pol(d, 1.), pol(d + 90, 1.)); H_ = [hand(186, 2.6, 8.4, 1.75), hand(72, 3.0, 13.2, 1.25), hand(247, 4.5, 13.6, .32)]; sh = np.zeros((Q.h, Q.w), np.uint8); ink = sh.copy()
    for im, d in ((sh, (.45, -.55)), (ink, (0, 0))): [cv2.fillPoly(im, [np.round(Q.px(np.array(h) + d) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4) for h in H_]; cv2.circle(im, tuple(int(x) for x in np.round(Q.px(np.array(d)) * 16)), int(1.35 * Q.s * 16), 255, -1, cv2.LINE_AA, 4)
    c = c * (1 - .42 * cv2.GaussianBlur(sh.astype(np.float32) / 255, (0, 0), .28 * Q.s))[..., None]; c = mix(c, INK, ink / 255.); c = mix(c, lin(70, 69, 66), ss((r - 16.05) / .25)); c = c * (1 - .45 * ss((v * .8 - u * .5 + 7 + 2 * (r - 16)) / 14) * ss((r - 14.2) / 2.4))[..., None]          # the wall round the dial and its shadow
    L, hit = cracks(); line, glow = Q.draw(L[:7], .15), Q.draw([l + (.16, -.20) for l in L], .14, soft=.24); thin = Q.draw(L[7:], .10); line = np.maximum(line, .8 * thin) * (.62 + .5 * ss((n2 + .4) / .6)); dh = np.hypot(u - hit[0], v - hit[1]); chip = ss((1.5 + .9 * n2 - dh) / .35); near_ = np.exp(-(dh / 3.4) ** 2); web = Q.draw([hit + k * np.c_[np.cos(w), np.sin(w)] * (1 + .12 * np.sin(5 * w + k))[:, None] for k in (1.7, 3.1) for w in (np.linspace(k, k + 4.1, 24),)], .07) * .7
    lab = cv2.connectedComponents((np.maximum(Q.draw(L, .12), 0) < .5).astype(np.uint8), connectivity=4)[1]; tilt = np.random.default_rng(8).normal(0, .030, (lab.max() + 1, 2)) * (np.bincount(lab.ravel()) > 400)[:, None]; H = -.05 * line - .18 * chip * (1 + n2) + tilt[lab, 0] * u + tilt[lab, 1] * v; H = cv2.GaussianBlur(H.astype(np.float32), (0, 0), .8); line = np.clip(np.maximum(line, web * near_ ** .3), 0, 1)
    c = c * (1 - .58 * glow * (1 - line))[..., None]; c = mix(c, lin(244, 246, 246), .90 * line); c = mix(c, lin(206, 206, 200), .75 * chip); z = strokes(Q, 46, 2, 9, 77, (.5, .7)); dust = .55 * ss((r - 14.0) / 3.) * ss((n2 + n1 + .35) / .7) + .30 * haze(n1, n2) + .35 * glow * ss((n2 + .1) / .4); c = mix(c, DUST, .62 * dust); c = mix(c, lin(190, 188, 180), .25 * z); T.put(Q, c * (.8 + .2 * a[..., None]), np.where(r < 17.3, H, 0), .09 + .5 * dust + .30 * line + .3 * chip + .16 * z + .06 * ss(n1 * 3), a)
    # leather: fine grain, bent in folds where it goes through the buckle, rubbed brown at the edges
    for k, name in enumerate(("strap12", "strap6", "in12", "in6")):
        Q, u, v, P, a = look(name); n1, n2, n3 = fb(P, 110, 4, 61 + k), fb(P, 480, 4, 65), fb(P, 1900, 3, 69); inside = k > 1; mid = 12. if inside else 11.; hw = 9.5; e = ss((np.abs(v - mid) - hw + 1.7 + .8 * n2) / 1.5); pits = np.abs(fb(P, 1500, 2, 80)); H = .05 * np.minimum(pits, .25) / .25 + .02 * n3; c = np.broadcast_to(lin(33, 31, 30), u.shape + (3,)) * (1 + .25 * n1 + .20 * n2)[..., None]; ro = .60 + .14 * n1 + .1 * n2
        if inside: c = np.broadcast_to(lin(96, 76, 58), u.shape + (3,)) * (1 + .3 * n1 + .2 * n2)[..., None]; c = mix(c, lin(40, 32, 26), .7 * ss((n1 + .35) / .6)); ro = .75 + .1 * n2; H = .02 * n3
        else:
            H = H - .10 * np.exp(-((np.abs(v - mid) - 7.9) / .28) ** 2); wear = np.clip(.75 * e * (.5 + .5 * ss((n1 + .25) / .5)), 0, 1); c = mix(c, lin(96, 78, 62), .55 * wear)
            hole = [B_.L - B_.end + .5 + 6.5 * (j - 1) - 2.5 for j in range(7)] if k == 1 else []
            for j, x in enumerate(hole): d = np.hypot((u - x) / 1.15, v - mid); H = H - .55 * ss((1.05 - d) / .35) + .07 * np.exp(-((d - 1.35) / .35) ** 2); c = mix(c, lin(10, 8, 7), ss((1.05 - d) / .25)); ro = ro + .2 * (d < 1)
            for x in ([hole[1] - 2.4, hole[2] - 1.1] if hole else [4.5, B_.end - 6]): f = np.exp(-((u - x + .5 * fb(np.stack([v, 0 * v, 0 * v + x], -1) * MM, 160, 3, 90)) / .30) ** 2) * ss((9.3 - np.abs(v - mid)) / 3); H = H - .07 * f; c = mix(c, lin(92, 80, 66), .22 * f)
            dst = ss((.72 - a) / .35) * .6 + .45 * haze(n1, n2) * (.35 + .65 * ss((.22 - pits) / .12)); c = mix(c, DUST, .22 * np.clip(dst, 0, 1)); ro = ro + .12 * np.clip(dst, 0, 1)
        T.put(Q, c * (.5 + .5 * a[..., None]), H, ro, a)
    Q, u, v, P, a = look("keeper"); n1, n2 = fb(P, 200, 4, 71), fb(P, 900, 3, 75); e = ss((np.abs(v - 3.5) - 1.9 + .5 * n1) / .9); T.put(Q, mix(np.broadcast_to(lin(38, 35, 33), u.shape + (3,)) * (1 + .3 * n1)[..., None], lin(100, 82, 64), .5 * e) * (.6 + .4 * a[..., None]), .03 * n2, .55 + .12 * n1, a)
    # worn gold: scratched all over, dull skin fat and dirt at the edges
    Q, u, v, P, a = look("ring"); n1, n2, n3 = fb(P, 300, 4, 41), fb(P, 1100, 3, 45), fb(P, 4000, 2, 47); z = strokes(Q, 260, .6, 5, 43, (.1, .5)); m = np.abs(v - 7.5) / 6.; g = ss((m - .66 + .15 * n1) / .3) * .75 + .20 * haze(n1, n2); T.put(Q, mix(np.broadcast_to(lin(206, 160, 86), u.shape + (3,)) * (1 + .10 * n1 + .10 * z)[..., None], lin(74, 52, 32), .75 * g) * (.7 + .3 * a[..., None]), .010 * n1 + .003 * n3 - .005 * z, .27 + .10 * n1 + .14 * z + .35 * g, a, .95 - .6 * g)
    # earpiece: matt plastic, a joint all round, a steel strip let into the outside, a button behind it, a blue light in front, the microphone's slot at the tip
    Q, u, v, P, a = look("body"); n1, n2, n3 = fb(P, 130, 4, 31), fb(P, 560, 4, 35), fb(P, 3800, 2, 37); o = E_OUT; w = v - o; b = LEN - REAR; c = np.broadcast_to(lin(30, 30, 32), u.shape + (3,)) * (1 + .10 * n1)[..., None]; ro = .50 + .06 * n1 + .05 * n2; H = .012 * n3; me = np.zeros_like(u); rr = lambda x, hx, hw, rad: np.hypot(np.maximum(np.abs(x - 0) - hx + rad, 0), np.maximum(np.abs(w) - hw + rad, 0)) - rad + np.minimum(np.maximum(np.abs(x) - hx + rad, np.abs(w) - hw + rad), 0)
    bar = ss((.10 - rr(u - 25.5, 12.5, 1.7, .9)) / .2); edge = np.exp(-(rr(u - 25.5, 12.5, 1.7, .9) / .22) ** 2); but = rr(u - 4.2, 5.4, 4.6, 4.2); H = H - .22 * np.exp(-(but / .22) ** 2) + .12 * ss((.2 - but) / .8) - .16 * edge + .05 * bar; z = strokes(Q, 150, 1, 9, 33, (0., .6)); br = fb(np.stack([u * .12, w * 2.2, 0 * u], -1) * MM, 900, 3, 38)
    led = np.hypot(u - 42.6, w); lit = ss((.95 - led) / .2); mic = ss((.35 - np.maximum(np.abs(u - b + 2.3) - .45, np.abs(w) - 1.7)) / .25); H = H - .3 * mic - .12 * np.exp(-((led - 1.1) / .2) ** 2); seam = np.exp(-((np.abs(w) - 10.9) / .18) ** 2); H = H - .14 * seam
    c = mix(c, lin(158, 158, 156) * (1 + .1 * br + .1 * z)[..., None], bar); ro = ro * (1 - bar) + (.33 + .08 * n1 + .1 * z) * bar; me = .9 * bar; c = mix(c, lin(34, 62, 168), lit); ro = np.where(lit > .5, .16, ro); c = mix(c, lin(8, 8, 9), np.clip(mic + .55 * seam + .55 * np.exp(-(but / .25) ** 2) + .5 * edge, 0, 1)); c = mix(c, lin(112, 104, 92), .16 * z * (1 - bar)); rub = np.exp(-((np.abs(w) - 8.2) / 1.5) ** 2) * ss((n1 + .5 * n2 + .3) / .7); dst = np.clip(.55 * haze(n1, n2) + .5 * ss((.7 - a) / .4) + .3 * rub + .5 * seam * ss((n2 + .2) / .4), 0, 1) * (1 - lit); c = mix(c, DUST, .26 * dst); ro = ro + .22 * dst; T.put(Q, c * (.6 + .4 * a[..., None]), H, ro, a, me * (1 - .6 * dst))
    for name, col in (("bud", (30, 30, 32)), ("loop", (30, 30, 31))): Q, u, v, P, a = look(name); n1, n2, n3 = fb(P, 160, 4, 11), fb(P, 700, 3, 15), fb(P, 3800, 2, 17); d = haze(n1, n2); T.put(Q, mix(np.broadcast_to(lin(*col), u.shape + (3,)) * (1 + .15 * n1)[..., None], DUST, .24 * d) * (.6 + .4 * a[..., None]), .008 * n3, .46 + .08 * n1 + .2 * d, a)
    T.save()
if __name__ == "__main__":
    W = Wrist(); B_ = Band(W); C, S = case(W), strap(W, B_); buckle(C, W, B_); G_ = ring(); EAR = Ear(); E = earpiece(EAR); _, g = body_sections(); g = length(g[8]); E_OUT = .5 + 43 * .25          # the middle of the body's outside is a quarter round
    for p, n in ((C, "watch_case"), (S, "watch_strap"), (G_, "ring_gold"), (E, "ear_piece")): p.done().save(n)
    F = W.F; j = PA.heads["mixamorig:LeftHand"]; a = unit(j - PA.heads["mixamorig:LeftForeArm"]); top = F.at((0, 0, 9.)); print("  watch: middle %.1f mm above the wrist joint, case from %.1f to %.1f mm above it, highest point %.1f mm above the joint at %s (A-pose), %.1f mm off the skin; triangles in all %d" % (-(F.at((0, 0, 4)) - j) @ a / MM, *sorted(-(F.at((x, 0, 4)) - j) @ a / MM for x in (-20, 20)), -(top - j) @ a / MM, top.round(4).tolist(), 9 + .15, sum(len(p.tris) for p in (C, S, G_, E))))
    paint(C, S, G_, E)
