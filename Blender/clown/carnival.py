"""How the player sees him in Level 2, drawn on the CPU with the game's own numbers (Level02.unity MazePostFx, Flashlight.prefab, rope lights): 640 lines, no antialiasing, no shadows, posterised.
python carnival.py <tag> [--light=flash|string|dark] [--dist=12,8,6,4,2.5] [--turn=0] [--clay=1] [--eye=1.74] [--only=..] [--up=1 looks up at his face when he is close]
A shot at every distance with the size he has there (ClownDynamicScale) and his stoop under a 5 m ceiling. Other programs: shot(meshes, dist, light) with meshes = [(co, tris, col per point, rough)] at scale 1, soles on z = 0, facing -y."""
import os, sys, math
import numpy as np, cv2
import body, kit          # body puts kit/ on the path
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); LUM = np.array([.2126, .7152, .0722]); FL = np.array([1, .9584, .583]); ROPE = np.array([.767, .624, .023]); ss = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
def scale_at(d): return 1 + 1.8 * float(ss((10 - d) / 8))
def light(P, N, V, alb, rough, kind, eye, aim):
    """URP Lit, dielectric, direct light only: ambient of the level + what the kind adds. World metres, z up"""
    up = N[:, 2:3]; c = alb * (np.array([.072, .090, .123]) + np.where(up > 0, np.array([-.002, .017, .051]), np.array([-.002, .016, .051])) * up); src = []
    if kind in ("flash", "flash+string"): src.append((eye + np.array([.18, 0, -.22]), FL * 15, 20, aim))
    if kind in ("string", "flash+string"): src += [(np.array([x, y, 4.2]), ROPE * .5, 10, None) for y in (-3, -1.4, .2, 1.8, 3.4, 5) for x in (0,)]
    for at, col, rng, ax in src:
        L = at - P; d = np.linalg.norm(L, axis=1); L = L / d[:, None]; a = np.clip(1 - (d / rng) ** 4, 0, 1) ** 2 / np.maximum(d, .1) ** 2
        if ax is not None: k = -(L @ ax); o, i = math.cos(math.radians(31)), math.cos(math.radians(23.35)); s = np.clip((k - o) / (i - o), 0, 1) ** 2; a = a * s * (.5 + .5 * np.clip((k - .955) / .03, 0, 1))
        nl = np.clip((N * L).sum(1), 0, 1); H = L + V; H = H / np.linalg.norm(H, axis=1, keepdims=True); nh = np.clip((N * H).sum(1), 0, 1); lh = np.clip((L * H).sum(1), 0, 1); r2 = np.maximum(rough ** 2, .002); r4 = r2 ** 2; D = nh ** 2 * (r4 - 1) + 1.00001; sp = r4 / (D ** 2 * np.maximum(.1, lh ** 2) * (r2 * 4 + 2))
        c = c + (alb * .96 + .04 * sp[:, None]) * col * (a * nl)[:, None]
    return c
def look(rgb, z, blend=.4, scale=1, seed=1):
    H, W = z.shape; at = lambda A, dy, dx: np.pad(A, ((1, 1), (1, 1)) + ((0, 0),) * (A.ndim - 2), "edge")[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]; lum = lambda c: c @ LUM; L = lum(np.clip(rgb, 0, 1)); g = lambda A: np.abs(at(A, -1, -1) - at(A, 1, 1)) + np.abs(at(A, -1, 1) - at(A, 1, -1))
    e = np.maximum(g(z) / np.maximum(z, .05) >= .08, g(L) >= .35) * np.clip(1 - z / 12, 0, 1) * .45; l = lum(rgb); q = (np.floor(np.sqrt(l) * 8 + .5) / 8) ** 2; c = rgb + (rgb * np.minimum(q / np.maximum(l, 1e-3), 8)[..., None] - rgb) * blend; c = c + (np.array([.02, .02, .03]) - c) * e[..., None]
    b = np.maximum(lum(c) - .95, 0)[..., None] * c / np.maximum(lum(c), 1e-3)[..., None]; c = c + .7 * sum(cv2.GaussianBlur(b.astype(np.float32), (0, 0), s) for s in (3, 9, 24)) / 3 * .6; c = c * 2 ** .15
    f = lambda x: ((x * (.2 * x + .29 * .24) + .272 * .02) / (x * (.2 * x + .29) + .272 * .3)) - .02 / .3; k = 1 / f(5.3); c = np.clip(f(c * k) * k, 0, 1); lg = .244161 * np.log10(np.maximum(5.555556 * c + .047996, 1e-9)) + .386036; lg = (lg - .4135884) * 1.06 + .4135884; c = np.maximum((10 ** ((lg - .386036) / .244161) - .047996) / 5.555556, 0); l = lum(c)[..., None]; c = np.maximum(l + (c - l) * 1.08, 0)
    v, u = np.mgrid[0:H, 0:W]; d = np.stack([(u / W - .5) * W / H, v / H - .5], -1) * .28 * 2.2; c = c * (np.clip(1 - (d ** 2).sum(-1), 0, 1) ** 1.6)[..., None]; s = np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055); s = s + np.random.default_rng(seed).normal(size=(H, W))[..., None] * .010
    return np.kron((np.clip(s, 0, 1) * 255).astype(np.uint8), np.ones((scale, scale, 1), np.uint8))
def shot(meshes, dist, kind="flash", eye=1.74, up=False, W=560, H=640, fov=60, S=None, aim_z=None):
    """one frame; the camera stands `dist` in front of him"""
    S = S or scale_at(dist); E = np.array([0, -dist, eye]); top = max(m[0][:, 2].max() for m in meshes) * S; tz = aim_z if aim_z is not None else (top * .86 if up else eye if dist < 5 else top * .5); F = np.array([0, 0, tz]) - E; F = F / np.linalg.norm(F); R_ = np.cross(F, (0, 0, 1)); R_ /= np.linalg.norm(R_); U = np.cross(R_, F); f = .5 / math.tan(math.radians(fov / 2))
    # backdrop: planks 1 m wide on both walls and across, sand, ceiling
    v, u = np.mgrid[0:H, 0:W]; D = F + R_ * ((u + .5 - W / 2) / H / f)[..., None] + U * ((H / 2 - v - .5) / H / f)[..., None]; D = D.reshape(-1, 3); T = np.full(len(D), 60.); N = np.tile((0, -1., 0), (len(D), 1)); col = np.zeros((len(D), 3)); red, white = np.array([.079, .013, .008]), np.array([.212, .181, .085])
    for ax, val, n in ((2, 0., (0, 0, 1)), (2, 5., (0, 0, -1)), (0, 2., (-1, 0, 0)), (0, -2., (1, 0, 0)), (1, 7., (0, -1, 0))):
        with np.errstate(divide="ignore", invalid="ignore"): t = (val - E[ax]) / D[:, ax]
        k = (t > .05) & (t < T); T[k] = t[k]; N[k] = n; p = E + D[k] * t[k][:, None]; w = p[:, 0 if ax == 1 else 1]; col[k] = np.array([.294, .163, .077]) if val == 0 else np.array([.048, .029, .018]) if ax == 2 else np.where((np.floor(w) % 2 == 0)[:, None], red, white)
    P = E + D * T[:, None]; nd = np.linalg.norm(D, axis=1); rgb = light(P, N, -D / nd[:, None], col, np.full(len(P), .85), kind, E, F); z = T.copy(); X, tr, C, Rr, Nn = [], [], [], [], []; o = 0
    for co, t, c, r in meshes: X.append(co * S); tr.append(t + o); C.append(np.broadcast_to(c, (len(co), 3))); Rr.append(np.full(len(co), r)); Nn.append(kit.vertex_normals(co, t)); o += len(co)
    X, tr, C, Rr, Nn = (np.concatenate(a) for a in (X, tr, C, Rr, Nn)); q = X - E; zc = q @ F; tr = tr[zc[tr].min(1) > .08]; s = np.stack([.5 + (q @ R_) / np.maximum(zc, .05) * f * H / W, .5 + (q @ U) / np.maximum(zc, .05) * f], 1); tr = tr[np.argsort(-zc[tr].mean(1), kind="stable")]
    im, tid = kit.raster(s[tr], np.concatenate([X, Nn, C, Rr[:, None], zc[:, None]], 1)[tr], W, H); im, tid = im[::-1] if FLIP else im, tid[::-1] if FLIP else tid; im = im.reshape(-1, 11); m = tid.ravel() >= 0; p, n = im[m, :3], im[m, 3:6]; n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); V = E - p; V = V / np.linalg.norm(V, axis=1, keepdims=True); n = np.where((n * V).sum(1, keepdims=True) < 0, -n, n)
    rgb[m] = light(p, n, V, im[m, 6:9], im[m, 9], kind, E, F); z[m] = im[m, 10]; return look(np.maximum(rgb, 0).reshape(H, W, 3), z.reshape(H, W))
def _flip():
    """which way up kit.raster writes its rows"""
    im, t = kit.raster(np.array([[[.1, .1], [.9, .1], [.5, .3]]]), np.ones((1, 3, 1)), 16, 16); return np.nonzero((t >= 0).any(1))[0].mean() < 8
FLIP = _flip()
if __name__ == "__main__":
    import assemble, body
    o = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--")); tag = next(a for a in sys.argv[1:] if not a.startswith("--")); a = math.radians(float(o.get("turn", 0))); Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); ms = []
    for n, x, t, col, c, r in assemble.parts(o.get("pose", "stand"), o["only"].split(",") if "only" in o else None, o.get("clay") == "1"): ms.append((x @ Rz.T, t, c if col is None else col, r))
    ims = [shot(ms, d, o.get("light", "flash"), float(o.get("eye", 1.74)), "up" in o) for d in [float(v) for v in o.get("dist", "12,8,6,4,2.5").split(",")]]
    f = HERE + "/renders/%s.png" % tag; cv2.imwrite(f, np.concatenate(ims, 1)[..., ::-1]); print("SAVED", f)
