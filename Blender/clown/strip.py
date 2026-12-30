"""Contact sheets and videos of a clip in seconds, drawn on the CPU: him with suit, boots, ruffle, hair and the mallet, and the tracks jaw and eyes.

python strip.py <clip or npz> [--views=s,f] [--n=12] [--frames=0,3,6 | --every=2] [--size=300] [--trail=10] [--zoom=cx,cz,height] [--follow] [--out=path] [--video] [--slow=2] [--rebuild]
views: f front, b back, s his left, r his right, q three-quarter from his left, p from his right, k and o the back quarters, or degrees; ^20 looks down from 20 degrees, ^-15 up from below.
His right half is striped red and yellow, his left half blue with dots, right boot red, left boot blue. The floor marks run back with the clip's speed: a planted foot must stay on its mark.
trail draws the way of the mallet's head (yellow), the right hand (red), the left hand (blue) over the last frames.

The figure is thinned to about 9,000 triangles in cache/lib_dummy.npz (built once from proto_suit, proto_boot, the base body and mallet_lo; --rebuild makes it again, with boots.npz and suit.npz where they fit)."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "3"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import numpy as np, cv2
import body, design, motion
from feet import boot_mesh, boot_weights
from motion import IX, TH, BH, BD, unit, ss
HERE = motion.HERE; C = HERE + "/cache/"; ANG = dict(f=0, q=35, s=90, r=-90, b=180, p=-35, k=145, o=-145); ZOOM = (0, 1.12, 2.6)
PLAIN, STRIPE, DOTS, MALLET, RUFF, SOLE_, EYE_ = range(7)          # what a triangle is painted with
RGB = dict(red=(150, 44, 34), yellow=(206, 160, 66), blue=(62, 96, 128), cream=(214, 200, 168), face=(226, 216, 196), hair=(172, 36, 26), nose=(190, 40, 30), lips=(168, 30, 26), dark=(22, 16, 16), hand=(222, 208, 186), gold=(200, 150, 50), pole=(216, 202, 170), boot_r=(150, 50, 42), boot_l=(66, 106, 134), sole=(92, 70, 50), white=(238, 236, 226), iris=(40, 60, 50))

# ---------------------------------------------------------------- the light figure
def _thin(co, tris, n, uv=None):
    """a mesh of about n triangles that keeps points of the old one: co, tris, uv per corner (or None), which old points"""
    from slim import slim, wedges
    if uv is None: wed, w_uv, t = np.arange(len(co)), np.zeros((len(co), 2)), tris
    else: wed, w_uv, t = wedges(tris, uv)
    q = slim(co, wed, w_uv, t, n, seam=0.0 if uv is None else .02); tp = np.asarray(wed)[q]; keep, inv = np.unique(tp, return_inverse=True); return co[keep], inv.reshape(-1, 3).astype(np.int32), (None if uv is None else w_uv[q]), keep
def _sphere(c, r, n=10, m=7):
    """closed ball, r a number or (x, y, z)"""
    a = np.linspace(0, np.pi, m); b = np.linspace(0, 2 * np.pi, n, endpoint=False); p = np.stack([np.outer(np.sin(a), np.cos(b)), np.outer(np.sin(a), np.sin(b)), np.outer(np.cos(a), np.ones(n))], -1).reshape(-1, 3) * r + c; i = np.arange(m * n).reshape(m, n); r_ = np.roll(i, -1, 1); return p, np.concatenate([np.stack([i[:-1], i[1:], r_[1:]], -1).reshape(-1, 3), np.stack([i[:-1], r_[1:], r_[:-1]], -1).reshape(-1, 3)]).astype(np.int32)
def _spread(W, tris, rounds):
    """skin weights made to change slowly along the mesh"""
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]); n = len(W); A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); A.data[:] = 1; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds): W = .5 * W + .5 * (A @ W)
    return W / W.sum(1, keepdims=True)
def build():
    import kit
    P = body.bind(); Tb = body.t_pose(); L = []                            # parts: name, co (BIND), tris, W, uv per corner, kind, colour
    add = lambda n, co, t, W, kind=PLAIN, col=(200, 200, 200), uv=None: L.append((n, np.asarray(co, float), np.asarray(t, np.int32), W, np.zeros((len(t), 3, 2)) if uv is None else uv, np.full(len(t), kind), np.broadcast_to(np.asarray(col, float), (len(t), 3))))
    rigid = lambda n, b: np.tile(np.eye(motion.N)[IX[b]], (n, 1))
    two = lambda co, t, W, u=None: (np.concatenate([co, co]), np.concatenate([t, t[:, ::-1] + len(co)]), np.concatenate([W, W])) + (() if u is None else (np.concatenate([u, u[:, ::-1]]),))          # both faces of a cloth, each with its own normals
    # body: head, neck and hands only, the suit covers the rest
    n0 = len(np.load(C + "base_L0.npz")["co"]); _, t = body.load(0); c3 = np.load(C + "base_L3.npz")["co"][:n0].astype(float) + np.load(C + "d_bulk.npz")["d"][:n0]; W = body.weights_for(c3); x = P.skin(c3, W); c = c3[t].mean(1)
    head = c[:, 2] > 1.36; head &= np.abs(c[:, 0]) < .12; hn = {s: W[:, [i for i, n in enumerate(motion.NAMES) if n.startswith(s + "Hand")]].sum(1) for s in ("Left", "Right")}
    for nm, k, n in (("head", head, 1500), ("handL", hn["Left"][t].mean(1) > .3, 900), ("handR", hn["Right"][t].mean(1) > .3, 900)):
        co, tr, _, keep = _thin(x, t[k], n); w = W[keep]; col = np.tile(np.array(RGB["face"] if nm == "head" else RGB["hand"], float), (len(tr), 1)); add(nm, co, tr, w, PLAIN, col)
    hs = lambda q: design.head_to(P, np.array(q, float)); K = design.HEAD_K; H1 = lambda co: rigid(len(co), "Head")
    a, b = _sphere(hs((0, -.158, 1.535)), .026, 10, 7); add("nose", a, b, H1(a), PLAIN, RGB["nose"])
    for g in (1, -1):
        e = hs((g * .0326, -.1218, 1.5737)); a, b = _sphere(e, (.034, .012, .062), 10, 7); a = a + (0, .004, .004); add("diamond", a, b, H1(a), PLAIN, (30, 92, 98))          # paint round the eyes
        a, b = _sphere(e + (0, -.006, 0), .0165, 12, 8); f = unit(a[b].mean(1) - e - (0, -.006, 0)) @ (0, -1., 0); add("eye%s" % ("L" if g > 0 else "R"), a, b, H1(a), EYE_, np.where((f > .80)[:, None], RGB["iris"], RGB["white"]))
        for i, (p, r) in enumerate((((.088, .010, 1.590), .046), ((.112, .022, 1.632), .040), ((.098, .032, 1.545), .038), ((.060, .058, 1.585), .046))): a, b = _sphere(hs((g * p[0], p[1], p[2])), r * K, 9, 6); a = a + (0, 0, .01); rs = np.random.RandomState(7 + i); a = a + rs.normal(0, .007, a.shape); add("hair", a, b, H1(a), PLAIN, np.array(RGB["hair"]) * (1 - .07 * i))
    for i, y in enumerate((-.085, -.050, -.012, .024)): a, b = _sphere(hs((0, y, 1.694 - .10 * max(y + .05, 0) - .12 * max(-y - .05, 0))), np.array((.016, .028, .046 - .005 * i)) * K, 8, 6); add("mohawk", a, b, H1(a), PLAIN, RGB["hair"])
    m0 = hs((0, -.1335, 1.503)); a, b = _sphere(m0, (.060, .016, .020), 14, 7); add("mouth", a, b, H1(a), PLAIN, RGB["lips"]); a, b = _sphere(m0 + (0, -.006, 0), (.045, .015, .009), 14, 7); add("gap", a, b, H1(a), PLAIN, RGB["dark"]); a, b = _sphere(m0 + (0, -.0085, .0035), (.040, .0145, .0058), 14, 5); add("teeth", a, b, H1(a), PLAIN, (196, 178, 120))
    # suit
    use = C + "suit.npz"; use = use if os.path.exists(use) and "--proto" not in sys.argv else C + "proto_suit.npz"
    try: d = np.load(use); names = [str(q) for q in d["names"]]; pid = np.zeros(len(d["co"]), int); pid[d["wid"]] = d["pid"]; assert any(q.startswith("sleeve") for q in names)
    except Exception: d = np.load(C + "proto_suit.npz"); names = [str(q) for q in d["names"]]; pid = np.zeros(len(d["co"]), int); pid[d["wid"]] = d["pid"]
    co = d["co"].astype(float); tri = d["tris"].astype(np.int32); uv = d["uv"][d["ptri"]].astype(float); ti, bc, _ = kit.BVH(x, t).closest(co); w = np.einsum("nk,nkb->nb", bc, W[t[ti]]); body_ = [IX[q] for q in motion.TRUNK[:4]]
    for i, nm in enumerate(names):
        k = pid == i; sd = "Left" if nm.endswith("_l") else "Right"; ok = [IX[sd + q] for q in ("Shoulder", "Arm", "ForeArm")] if nm.startswith(("sleeve", "cuff")) else [IX[sd + "Leg"]] if nm.startswith(("band", "frill")) else body_ + [IX[sd + q] for q in ("Shoulder", "Arm", "UpLeg", "Leg")]
        z = np.zeros(motion.N); z[ok] = 1; w[k] = w[k] * z + 1e-9 * z
    w = _spread(w / w.sum(1, keepdims=True), tri, 40); co2, tr2, uv2, keep = _thin(co, tri, 3200, uv); right = co2[tr2].mean(1)[:, 0] < 0; add("suit", co2, tr2, w[keep], np.where(right, STRIPE, DOTS), (0, 0, 0), uv2)
    # boots
    bc_, bt = boot_mesh(); co, tr, _, _ = _thin(bc_, bt, 620)
    for sd, g in motion.SIDES: q = co * (g, 1, 1); z = q[tr].mean(1)[:, 2]; add("boot" + sd[0], q, tr if g > 0 else tr[:, ::-1], boot_weights(q, sd), PLAIN, np.where((z < .043)[:, None], RGB["sole"], RGB["boot_l"] if g > 0 else RGB["boot_r"]))
    # ruffle: a fluted disc on the neck, tipped as the prototype
    rf = np.load(C + "proto_ruffle.npz")["edge"]; r0 = rf[::9, ::8]; r0 = np.concatenate([r0, rf[-1:, ::8]]); n, m = r0.shape[:2]; i = np.arange(n * m).reshape(n, m); r_ = np.roll(i, -1, 1); tr = np.concatenate([np.stack([i[:-1], i[1:], r_[1:]], -1).reshape(-1, 3), np.stack([i[:-1], r_[1:], r_[:-1]], -1).reshape(-1, 3)]); s = np.repeat(np.linspace(0, 1, n), m); w = np.zeros((n * m, motion.N)); nk = .5 * np.clip(1 - s / .6, 0, 1); w[:, IX["Neck"]] = nk
    sh = .45 * s * ss(np.abs(r0.reshape(-1, 3)[:, 0]) / .2); lft = r0.reshape(-1, 3)[:, 0] > 0; w[lft, IX["LeftShoulder"]] = sh[lft]; w[~lft, IX["RightShoulder"]] = sh[~lft]; w[:, IX["Spine2"]] = 1 - nk - sh; ru = np.zeros((len(tr), 3, 2)); ru[..., 0] = s[tr]; a, b, c, u = two(r0.reshape(-1, 3), tr, w, ru); add("ruffle", a, b, c, RUFF, RGB["cream"], u)
    for z, b, r in ((1.545, "Spine1", .052), (1.405, "Spine", .052), (1.265, "Hips", .050)):
        f = co_front(d["co"].astype(float), z); a, q = _sphere(f + (0, -.6 * r, 0), r, 9, 7); add("pom", a, q, rigid(len(a), b), PLAIN, RGB["hair"])
    for sd, g in motion.SIDES:          # wrist ruffles
        a, b = BH[IX[sd + "ForeArm"]], BH[IX[sd + "Hand"]]; ax = unit(b - a); u = unit(np.cross(ax, (0, 0, 1.))); v = np.cross(ax, u); th = np.linspace(0, 2 * np.pi, 14, endpoint=False); rg = np.array([[a + ax * (.86 + s * .26) * np.linalg.norm(b - a) + (u * np.cos(q) + v * np.sin(q)) * (.040 + .042 * s) for q in th] for s in (0, .5, 1)]).reshape(-1, 3); i = np.arange(42).reshape(3, 14); r_ = np.roll(i, -1, 1); tr = np.concatenate([np.stack([i[:-1], i[1:], r_[1:]], -1).reshape(-1, 3), np.stack([i[:-1], r_[1:], r_[:-1]], -1).reshape(-1, 3)]); w = np.zeros((42, motion.N)); w[:, IX[sd + "ForeArm"]] = np.repeat((1, .9, .75), 14); w[:, IX[sd + "Hand"]] = 1 - w[:, IX[sd + "ForeArm"]]; add("cuff", *two(rg, tr, w), PLAIN, RGB["cream"])
    o = np.cumsum([0] + [len(p[1]) for p in L]); nt = [len(p[2]) for p in L]
    q = dict(co=np.concatenate([p[1] for p in L]), tris=np.concatenate([p[2] + k for p, k in zip(L, o)]).astype(np.int32), W=np.concatenate([p[3] for p in L]), uv=np.concatenate([p[4] for p in L]), kind=np.concatenate([p[5] for p in L]), col=np.concatenate([p[6] for p in L]), part=np.repeat(np.arange(len(L)), nt), vpart=np.repeat(np.arange(len(L)), [len(p[1]) for p in L]), names=np.array([p[0] for p in L]))
    # mallet: the long pieces of the handle cut into short ones
    m = np.load(C + "mallet_lo.npz"); mc, mt = m["co"].astype(float), m["tris"].astype(np.int32)
    for _ in range(5):
        e = np.ptp(mc[mt][..., 2], 1) > .06; e &= np.hypot(mc[mt][..., 0], mc[mt][..., 1]).max(1) < .06
        if not e.any(): break
        k = mt[e]; a = np.linalg.norm(mc[k] - mc[np.roll(k, -1, 1)], axis=2).argmax(1); r = np.arange(len(k)); i, j, l = k[r, a], k[r, (a + 1) % 3], k[r, (a + 2) % 3]; mid = len(mc) + r; mc = np.concatenate([mc, (mc[i] + mc[j]) / 2]); mt = np.concatenate([mt[~e], np.stack([i, mid, l], 1), np.stack([mid, j, l], 1)])
    q.update(mco=mc, mtris=mt); f = C + "lib_dummy.npz"; np.savez(f[:-4] + ".tmp.npz", **q); os.replace(f[:-4] + ".tmp.npz", f); print("dummy:", dict(zip([p[0] for p in L], nt)), "total", sum(nt), "mallet", len(mt)); return q
def co_front(co, z):
    k = (np.abs(co[:, 2] - z) < .03) & (np.abs(co[:, 0]) < .03); return np.array((0, co[k, 1].min(), z))

_M = {}
def dummy():
    """the light figure in BIND space: dict(co, tris, W, uv, kind, col, part, vpart, names, mco, mtris)"""
    if not _M: f = C + "lib_dummy.npz"; d = np.load(f) if os.path.exists(f) and "--rebuild" not in sys.argv else build(); _M.update({k: d[k] for k in (d.files if hasattr(d, "files") else d)}); nm = [str(q) for q in _M["names"]]; _M["ix"] = {n: np.isin(_M["vpart"], [i for i, q in enumerate(nm) if q == n]) for n in set(nm)}
    return _M
def _press(m):
    if not m.armed: return None
    import hold; return hold.ruffle_press(m)
def points(m, frames=None):
    """skin points of the figure in the world (n,V,3) with eyes and jaw, and of the mallet (n,U,3) or None"""
    d = dummy(); fr = range(m.F) if frames is None else frames; co = d["co"]; S = m.skin(co, d["W"], fr); M, t = m.matrices(); ih = IX["Head"]
    rf = d["ix"]["ruffle"]; wr = d["W"][rf]; pr = _press(m)
    for i, f in enumerate(fr):
        if pr is not None and pr[f].max() > .5: import hold; q = hold.ruffle_bend(co[rf], pr[f]); S[i, rf] = np.einsum("nb,bij,nj->ni", wr, M[f], q) + wr @ t[f]
        if np.any(m.eyes[f]):
            for n in ("eyeL", "eyeR"): v = d["ix"][n]; c = co[v].mean(0); y, p = np.radians(m.eyes[f]); Ry = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]); Rp = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]); F_ = BD[ih]; S[i, v] = ((co[v] - c) @ (F_ @ Ry @ Rp @ F_.T).T + c) @ M[f, ih].T + t[f, ih]
        if m.jaw[f] > .1:
            c = co[d["ix"]["mouth"]].mean(0); up = BD[ih] @ (0, 0, 1.); k = m.jaw[f] / 14
            for n, a in (("mouth", 1.1), ("gap", 2.6)): v = d["ix"][n]; h = (co[v] - c) @ up; q = co[v] + np.outer(h * k * a - .020 * k, up); S[i, v] = q @ M[f, ih].T + t[f, ih]
    return S, (None if not m.armed else np.einsum("fij,vj->fvi", m.Rm[list(fr)], d["mco"]) + m.c[list(fr)][:, None])

# ---------------------------------------------------------------- drawing
def _paint(kind, col, uv, q):
    """colour per pixel; q = local mallet coordinates where kind is MALLET"""
    o = col.copy(); k = kind == STRIPE; u = uv[k]; o[k] = np.where((np.floor(u[:, 0] / .077) % 2 == 0)[:, None], RGB["red"], RGB["yellow"])
    k = kind == DOTS; u = uv[k]; r = np.floor(u[:, 1] / .0825); a = u[:, 0] / .165 + .5 * (r % 2); a = (a - np.floor(a) - .5) * .165; b = u[:, 1] - (r + .5) * .0825; o[k] = np.where((np.hypot(a, b) < .040)[:, None], RGB["yellow"], RGB["blue"])
    k = kind == RUFF; o[k] = np.where(((uv[k, 0] > .84) & (uv[k, 0] < .94))[:, None], RGB["red"], RGB["cream"])
    k = kind == MALLET
    if k.any():
        x, y, z = q[k].T; hd = z > .25; ax = np.abs(x); z_ = z - .4175; c = np.empty((len(x), 3)); st = ((np.arctan2(x, y) / (2 * np.pi) + z / .082) % 1) < .42; c[:] = np.where(st[:, None], RGB["red"], RGB["pole"]); c[(z > .172) | (z < -.452)] = RGB["blue"]; c[((z > .172) & (z < .188)) | ((z < -.452) & (z > -.47)) | (z > .25)] = RGB["gold"]; c[z < -.53] = RGB["red"]
        from mallet import star
        c[hd] = np.where((ax[hd] > .213)[:, None], RGB["red"], np.where((ax[hd] > .172)[:, None], RGB["gold"], RGB["cream"])); e = hd & (ax < .172) & (star(x, z_) > 0) & (np.abs(y) > .03); c[e] = RGB["red"]; e = hd & (ax < .172) & (ax > .172 - .012 - .030 * np.abs(np.cos(np.arctan2(y, z_) * 5))); c[e] = RGB["blue"]; o[k] = c
    return o
def _normals(x, t):
    n = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]); v = np.zeros_like(x)
    for k in range(3):
        for a in range(3): v[:, a] += np.bincount(t[:, k], n[:, a], len(x))
    return n, unit(v)
def camera(view):
    v, _, e = str(view).partition("^"); a = np.radians(ANG[v] if v in ANG else float(v)); e = np.radians(float(e or 0)); r = np.array([np.cos(a), np.sin(a), 0]); d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); return r, np.cross(d, r), d
def draw(S, Mp, view="s", size=300, zoom=ZOOM, floor=0.0, extra=None, aspect=.86, ssaa=2, at=None, keep=None):
    """one picture (size, size * aspect, 3). S, Mp = one frame of points(); extra = [(points, tris, colour)]; at = world point the picture is centred on (default: cx to his left, z = cz over the root)"""
    import kit
    d = dummy(); r, u, w = camera(view); cx, cz, h = zoom; W_, H_ = int(size * aspect) * ssaa, size * ssaa; k = H_ / h; mid = r * cx + np.array((0, 0, cz)) if at is None else np.asarray(at, float)
    pr = lambda p: np.stack([((p - mid) @ r) * k + W_ / 2, H_ / 2 - ((p - mid) @ u) * k], -1); im = np.empty((H_, W_, 3), np.float32); im[:] = (112, 114, 118); level = abs(u[2]) > .999
    if level: y0 = int(H_ / 2 + mid[2] * k); im[max(y0, 0):] = (84, 84, 86)
    else: im[:] = (100, 101, 104)
    off = ((floor + 3) % 1) if level else floor % .5
    if level:
        for g in np.arange(-4, 4.01, .5):
            for gx in ((-1.0, 1.0) if abs(np.sin(np.arctan2(r[1], r[0]))) < .5 else (0,)): p = pr(np.array([[gx, g + (floor % .5), 0.]]))[0]; cv2.line(im, (int(p[0]), y0), (int(p[0]), y0 + size // 14), (170, 170, 170), ssaa)
    else:
        for g in np.arange(-3, 3.01, .5):
            for a, b in ((np.array((-3, g + off, 0)), np.array((3, g + off, 0))), (np.array((g, -3., 0)), np.array((g, 3., 0)))): p, q = pr(np.stack([a, b])); cv2.line(im, tuple(np.int32(p).tolist()), tuple(np.int32(q).tolist()), (122, 123, 126), 1, cv2.LINE_AA)
    small = lambda q: cv2.resize(q, (W_ // ssaa, H_ // ssaa), interpolation=cv2.INTER_AREA) if ssaa > 1 else q; done = lambda q: np.clip(q[..., ::-1], 0, 255).astype(np.uint8).copy()
    if keep: return done(small(im) * keep["bare"] + keep["figure"]), (lambda q: pr(q) / ssaa)          # the same picture over a floor that has moved on
    ground = im.copy() if keep is not None else None; hit = np.zeros((H_, W_), bool)
    lay = [(S, d["tris"], d["uv"], d["kind"], d["col"].astype(float), None)]
    if Mp is not None: lay.append((Mp, d["mtris"], np.zeros((len(d["mtris"]), 3, 2)), np.full(len(d["mtris"]), MALLET), np.zeros((len(d["mtris"]), 3)), d["mco"]))
    for ex in extra or []: lay.append((np.asarray(ex[0], float), np.asarray(ex[1], np.int32), np.zeros((len(ex[1]), 3, 2)), np.full(len(ex[1]), PLAIN), np.tile(np.asarray(ex[2], float), (len(ex[1]), 1)), None))
    if not level:           # shadow on the floor, light from above
        for x, t, *_ in lay: p = pr(x * (1, 1, 0) + (0, 0, 0)); tr = p[t] / (W_, H_); tr[..., 1] = 1 - tr[..., 1]; _, id_ = kit.raster(tr, np.zeros((len(t), 3, 1), np.float32), W_, H_); im[id_ >= 0] = (72, 73, 76); hit |= id_ >= 0
    key = unit(w * .7 - r * .55 + u * .75); rim = unit(-w * .6 + r * .7 + u * .5); dep = np.full((H_, W_), -1e9, np.float32)
    for x, t, uv, kind, col, loc in lay:
        fn, vn = _normals(x, t); f = fn @ w > 0; tf = t[f]; z = x @ w; o = np.argsort(z[tf].mean(1)); tf = tf[o]; ids = np.nonzero(f)[0][o]; p = pr(x)[tf] / (W_, H_); p[..., 1] = 1 - p[..., 1]
        sh = .34 + .62 * np.clip(vn @ key, 0, 1) + .16 * np.clip(vn @ rim, 0, 1) + .10 * vn[:, 2]; at_ = [sh[tf][..., None], z[tf][..., None], uv[ids]] + ([loc[tf]] if loc is not None else []); A, id_ = kit.raster(p, np.concatenate(at_, -1), W_, H_)
        k_ = (id_ >= 0) & (A[..., 1] > dep); a = A[k_]; i = ids[id_[k_]]; im[k_] = np.clip(_paint(kind[i], col[i], a[:, 2:4], a[:, 4:7]) * a[:, :1], 0, 255); dep[k_] = a[:, 1]; hit |= k_
    im = small(im)
    if keep is not None: bare = small(1 - hit.astype(np.float32))[..., None]; keep.update(bare=bare, figure=im - small(ground) * bare)
    return done(im), (lambda q: pr(q) / ssaa)

def _trail(im, pr, m, f, n):
    k = np.arange(f - n, f + 1); k = k % m.F if m.loop else k[k >= 0]; tr = [((60, 120, 235), m.head("RightHandMiddle1")), ((235, 170, 70), m.head("LeftHandMiddle1"))]
    if m.armed: tr.append(((60, 225, 250), m.c + m.Rm[:, :, 2] * .4175))
    for c, p in tr:
        q = np.round(pr(p[k]) * 8).astype(np.int32)
        for i in range(len(q) - 1): cv2.line(im, tuple(q[i].tolist()), tuple(q[i + 1].tolist()), c, 1, cv2.LINE_AA, 3)
        for i in range(len(q)): cv2.circle(im, tuple((q[i] // 8).tolist()), 1, c, -1)
def _extra(extra, m, f):
    if extra is None: return None
    e = extra(m, f); return [e] if isinstance(e, tuple) else list(e)
def sheet(m, views="s,f", n=12, frames=None, size=300, out=None, zoom=None, extra=None, title=True, trail=0, follow=False, wrap=None, every=None, aspect=.86, ssaa=2):
    """contact sheet -> renders/anim_<name>.png. frames or every (each so manieth) or n even ones; wrap = pictures per line; follow = the picture goes with his hips; extra(m, f) -> (points, tris, colour) or a list of them"""
    fr = frames if frames is not None else list(range(0, m.F, every)) if every else np.unique(np.round(np.linspace(0, m.F - (m.F / n if m.loop else 1), n)).astype(int)).tolist(); fr = [int(f) % m.F if m.loop else int(np.clip(f, 0, m.F - 1)) for f in fr]; S, Mp = points(m, fr); z = zoom or ZOOM; rows = []; fl = m.speed / motion.FPS; wrap = wrap or len(fr)
    for a in range(0, len(fr), wrap):
        for v in str(views).split(","):
            r = []
            for i in range(a, min(a + wrap, len(fr))):
                f = fr[i]; at = np.array((*m.hips[f, :2], z[1])) if follow else None; im, pr = draw(S[i], None if Mp is None else Mp[i], v, size, z, fl * f, _extra(extra, m, f), aspect, ssaa, at)
                if trail: _trail(im, pr, m, f, trail)
                if title: cv2.putText(im, "%d  %.2f" % (f, f / motion.FPS), (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .38, (245, 245, 245), 1, cv2.LINE_AA)
                r += [im, np.full((size, 2, 3), 20, np.uint8)]
            while len(r) < 2 * min(wrap, len(fr)): r += [np.full_like(r[0], 40), np.full((size, 2, 3), 20, np.uint8)]
            rows += [np.concatenate(r[:-1], 1), np.full((2, sum(q.shape[1] for q in r[:-1]), 3), 20, np.uint8)]
    im = np.concatenate(rows[:-1]); out = out or HERE + "/renders/anim_%s.png" % m.name; cv2.imwrite(out, im); return out, im.shape
def video(m, out=None, views="q,s", size=480, loops=2, extra=None, slow=1, zoom=None, follow=False, trail=0):
    """mp4 for a person to look at -> renders/anim_<name>.mp4. slow = 2 shows it at half speed"""
    fr = list(range(m.F)) * (loops if m.loop else 1); S, Mp = points(m); out = out or HERE + "/renders/anim_%s.mp4" % m.name; z = zoom or ZOOM; w = None; fl = 0.0; kept = {}; tmp = out[:-4] + ".raw.mp4"
    for f in fr:
        ims = []
        for v in str(views).split(","):
            im, pr = draw(S[f], None if Mp is None else Mp[f], v, size, z, fl, _extra(extra, m, f), .86, 2, np.array((*m.hips[f, :2], z[1])) if follow else None, kept.setdefault((v, f), {}) if m.loop else None)
            if trail: _trail(im, pr, m, f, trail)
            ims.append(im)
        im = np.concatenate(ims, 1); im = im[:im.shape[0] // 2 * 2, :im.shape[1] // 2 * 2]; fl += m.speed / motion.FPS
        if w is None: w = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), motion.FPS / slow, (im.shape[1], im.shape[0]))
        w.write(np.ascontiguousarray(im))
    w.release(); os.replace(tmp, out); return out
def cage(caps, col=(90, 220, 120), n=8):
    """wire-like bodies for extra=: capsules [(a, b, radius), ...] as a mesh"""
    X_, T_ = [], []; o = 0
    for a, b, r in caps:
        for c in np.linspace(0, 1, max(2, int(np.linalg.norm(np.subtract(b, a)) / max(r, .02)) + 1)): p, t = _sphere(np.asarray(a) + (np.asarray(b) - a) * c, r, n, 6); X_.append(p); T_.append(t + o); o += len(p)
    return np.concatenate(X_), np.concatenate(T_), col

if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if not q.startswith("--")]; o = dict((q[2:].split("=", 1) + ["1"])[:2] for q in sys.argv[1:] if q.startswith("--"))
    if not a: build() if "rebuild" in o else print(__doc__); sys.exit()
    m = motion.load(a[0]); z = [float(q) for q in o["zoom"].split(",")] if "zoom" in o else None; k = dict(zoom=z, follow="follow" in o, trail=int(o.get("trail", 0)))
    if "video" in o: print(video(m, o.get("out"), o.get("views", "q,s"), int(o.get("size", 480)), slow=float(o.get("slow", 1)), **k))
    else: print(sheet(m, o.get("views", "s,f"), int(o.get("n", 12)), [int(q) for q in o["frames"].split(",")] if "frames" in o else None, int(o.get("size", 300)), o.get("out"), every=int(o["every"]) if "every" in o else None, wrap=int(o["wrap"]) if "wrap" in o else None, **k))
