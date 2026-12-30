"""The finished, textured game model as the player sees him in Level 2: carnival.py's light, camera and picture chain, with the four maps of every material and any moment of any clip.
python seen.py <tag> [--clip=stance] [--frame=0] [--light=flash|string|dark|flash+string] [--dist=12,8,6,4,2.5] [--turn=0] [--eye=1.74] [--up=1] [--tex=dir] [--S=2.8] [--grey=1]
--grey=1 shows brightness only (the order face > ruff > hands > yellow > red and blue > holes must hold).  He does not bend under the ceiling here (the game does that)."""
import os, sys, math, pickle
import numpy as np, cv2
import carnival as V, kit
from bake import MATS, HERE, C
from look import found
lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
class Tex:
    """all maps, box-filtered pyramid, picked by how many texels fall into one pixel (point sampled in between, as a hard picture shows it anyway)"""
    def __init__(s, d):
        s.L = []
        for m in MATS:
            rd = lambda k: cv2.imread(found(d, m, k), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255; b = lin(rd("BaseColor")[..., :3][..., ::-1]); n = rd("Normal")[..., :3][..., ::-1] * 2 - 1; q = rd("MetallicSmoothness"); a = np.dstack([b, n, 1 - q[..., 3:4], q[..., 2:3]]).astype(np.float32); py = [a]
            while py[-1].shape[0] > 32: py.append(cv2.resize(py[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).reshape(py[-1].shape[0] // 2, -1, a.shape[2]))
            s.L.append(py)
    def __call__(s, mi, uv, lod):
        o = np.zeros((len(uv), 8), np.float32)
        for m, py in enumerate(s.L):
            for l in range(len(py)):
                k = np.nonzero((mi == m) & (np.clip(np.floor(lod + .5), 0, len(py) - 1) == l))[0]
                if len(k): r = py[l].shape[0]; o[k] = py[l][np.clip(((1 - uv[k, 1]) * r).astype(int), 0, r - 1), np.clip((uv[k, 0] * r).astype(int), 0, r - 1)]
        return o
class Figure:
    def __init__(s, clip="stance", frame=0):
        import rigbones as R, motion
        G = pickle.load(open(C + "game.pkl", "rb"))["parts"]; o = np.cumsum([0] + [len(p["x"]) for p in G]); X, N, W = (np.concatenate([p[k] for p in G]).astype(float) for k in ("x", "n", "W")); s.t = np.concatenate([p["t"] + a for p, a in zip(G, o)]); s.uv = np.concatenate([p["auv"] for p in G]); s.mi = np.concatenate([np.full(len(p["t"]), MATS.index(p["mat"])) for p in G]); T = np.load(C + "tangents.npy").astype(float); s.T = T[..., :3]; s.sg = T[..., 6]
        if clip != "bind": m = motion.load(clip); M, H = R.world(m); f = min(frame, m.F - 1); X = R.skin(X, W, M, H, f); A = np.einsum("vb,bij->vij", W, M[f]); N = np.einsum("vij,vj->vi", A, N); s.T = np.einsum("tkij,tkj->tki", A[s.t], s.T)
        s.x, s.n = X, N
def shot(fig, tex, dist, kind="flash", eye=1.74, up=False, W=560, H=640, fov=60, S=None, turn=0., grey=False):
    a = math.radians(turn); Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); S = S or V.scale_at(dist); X = fig.x @ Rz.T; N = fig.n @ Rz.T; T = fig.T @ Rz.T; keep = V.light
    def drawn(P, Nn, Vw, alb, rough, kd, E, aim):          # carnival calls this once for the backdrop and once for him; for him the "colour" columns carry the texture lookup
        if alb.shape[1] != 3 or not shot.him: shot.him = True; return keep(P, Nn, Vw, alb, rough, kd, E, aim)
        k = shot.tid; uv = shot.uv; lod = shot.lod; q = tex(fig.mi[k], uv, lod); t = shot.T; t = t - Nn * (t * Nn).sum(1, keepdims=True); t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6); b = np.cross(Nn, t) * np.where(shot.back, -1, 1)[:, None] * fig.sg[k, 0][:, None]; n = q[:, 3:6]; n = Nn * n[:, 2:3] + t * n[:, :1] + b * n[:, 1:2]; n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); return keep(P, n, Vw, q[:, :3].astype(float), q[:, 6].astype(float), kd, E, aim)
    # the same camera as carnival.shot, once more for texture coordinates, tangents and texel size
    E = np.array([0, -dist, eye]); top = X[:, 2].max() * S; tz = top * .86 if up else eye if dist < 5 else top * .5; F = np.array([0, 0, tz]) - E; F = F / np.linalg.norm(F); R_ = np.cross(F, (0, 0, 1)); R_ /= np.linalg.norm(R_); U = np.cross(R_, F); f = .5 / math.tan(math.radians(fov / 2)); q = X * S - E; zc = q @ F; ok = zc[fig.t].min(1) > .08; od = np.nonzero(ok)[0]; od = od[np.argsort(-zc[fig.t[od]].mean(1), kind="stable")]
    s = np.stack([.5 + (q @ R_) / np.maximum(zc, .05) * f * H / W, .5 + (q @ U) / np.maximum(zc, .05) * f], 1); inv = 1 / np.maximum(zc, .05); at = np.concatenate([(fig.uv * inv[fig.t][..., None]), T * inv[fig.t][..., None], inv[fig.t][..., None]], 2); im, tid = kit.raster(s[fig.t[od]], at[od], W, H); im, tid = (im[::-1], tid[::-1]) if V.FLIP else (im, tid); im = im.reshape(-1, 6); m = tid.ravel() >= 0; g = im[m] / im[m, 5:6]; k = od[tid.ravel()[m]]
    px = zc[fig.t].mean(1)[k] / f / H; e = X[fig.t] * S; ar = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1); u = fig.uv; d1, d2 = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]; au = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); den = np.sqrt(au / np.maximum(ar, 1e-12)) * 2048; fn = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0])[k]; back = (fn * (E - e[k, 0])).sum(1) < 0
    shot.him = False; shot.tid = k; shot.uv = g[:, :2]; shot.T = g[:, 2:5]; shot.lod = np.log2(np.maximum(den[k] * px, 1e-3)); shot.back = back; V.light = drawn
    try: r = V.shot([(X, fig.t, np.zeros(3), .5)], dist, kind, eye, up, W, H, fov, S)
    finally: V.light = keep
    if grey: l = lin(r / 255.) @ V.LUM; r = np.repeat((np.where(l <= .0031308, 12.92 * l, 1.055 * np.maximum(l, 1e-9) ** (1 / 2.4) - .055) * 255).astype(np.uint8)[..., None], 3, 2)
    return r
if __name__ == "__main__":
    o = dict((a[2:].split("=", 1) + ["1"])[:2] for a in sys.argv[1:] if a.startswith("--")); tag = next(a for a in sys.argv[1:] if not a.startswith("--")); fig = Figure(o.get("clip", "stance"), int(o.get("frame", 0))); tex = Tex(o.get("tex", HERE + "/textures"))
    ims = [shot(fig, tex, d, o.get("light", "flash"), float(o.get("eye", 1.74)), "up" in o, S=float(o["S"]) if "S" in o else None, turn=float(o.get("turn", 0)), grey="grey" in o) for d in [float(v) for v in o.get("dist", "12,8,6,4,2.5").split(",")]]; f = HERE + "/renders/%s.png" % tag; cv2.imwrite(f, np.concatenate(ims, 1)[..., ::-1]); print("SAVED", f)
