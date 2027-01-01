"""Boots, belt, buckle, chain, zip, buttons, cap and aviators onto their strip of the cloth atlas.   python hard_bake.py [--res=4096]   (after hard.py, assemble.py hard --out=cache/game_hard.pkl and TRIAL=_hard rig.py tangents)
Light mesh and sculpt share the unwrap, so there are no rays: texel -> own uv of the light triangle -> the sculpt's normal in space there, painted relief included -> tangent frame of the light mesh. Colours are copied.
Chain and gold wire lie many times on the same spot of their map: no relief there, the mesh is round enough. Zip teeth and buttons had colours on their points only; their little maps are made here.
The game has no reflections indoors: metal is only half metallic and carries its brightness in the colour, the lenses carry a painted sheen, the holes of the net are painted dark.
Writes ../../textures/trucker/game/part/hard_Cloth_*.png"""
import os, sys, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import cv2
from game_base import *
from hard import RES, RECT, FIN, TILE, PITCH, PROF, BTN, BTN_S
from sculpt import ss, noise3
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); SRC = HERE + "/../../textures/trucker/"; OUT = SRC + "game/part/"; cv2.setNumThreads(2); TOP = RES - RECT[1]
SETS = dict(Boots=(("boots_upper", "boots_sole"), 2048), Belt=(("belt_leather", "belt_buckle"), 2048), Cap=(("cap_body", "cap_mesh"), 3072), Shades=(("shades_lens",), 1024))
lin = lambda *c: np.where(np.array(c) / 255. <= .04045, np.array(c) / 255. / 12.92, ((np.array(c) / 255. + .055) / 1.055) ** 2.4)
unsrgb = lambda x: np.where(x <= .04045, x / 12.92, ((np.maximum(x, 0) + .055) / 1.055) ** 2.4)
srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
mix = lambda a, b, t: a + (b - a) * np.clip(t, 0, 1)[..., None]
def set_of(part, isl): return dict(boot="Boots", sole="Boots", belt="Belt", buckle="Belt", chain="Belt", cap="Cap", shades="Shades", buttons="Button", cuffbuttons="Button", zip="Zip")[part]
def spread_out(cov, *A):
    """nearest covered value everywhere"""
    _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(cov); i = np.zeros(l.max() + 1, np.int64); i[l[y, x]] = np.arange(len(y)); j = i[l]; return [a[y[j], x[j]] for a in A]
def sculpt(name):
    """on the sculpt's map: colour (linear, red first, and alpha), MOS (metallic, occlusion, 0, smoothness), the normal in space and the map's own normal"""
    if name == "Zip": return teeth()
    if name == "Button": return button()
    files, R = SETS[name]; f = lambda k: cv2.resize(cv2.imread(SRC + "%s_%s.png" % (name, k), -1), (R, R), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; c = f("BaseColor"); a = c[..., 3:] if c.shape[2] == 4 else np.ones((R, R, 1), np.float32); c = np.dstack([unsrgb(c[..., 2::-1]).astype(np.float32), a]); n = f("Normal")[..., 2::-1] * 2 - 1; m = f("MOS")[..., [2, 1, 0, 3]]; W = np.zeros((R, R, 3), np.float32); cov = np.zeros((R, R), bool)
    for q in files:
        d = np.load(FIN + q + ".npz"); x, N, uv = (d[k].astype(float) for k in ("co", "nrm", "uv")); t = d["tris"]; a, b = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]; p, r = uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]; det = p[:, 0] * r[:, 1] - p[:, 1] * r[:, 0]; s = np.sign(det)[:, None]; T = np.zeros_like(x); B = np.zeros_like(x)
        for k in range(3): np.add.at(T, t[:, k], unit(a * r[:, 1:] - b * p[:, 1:]) * s); np.add.at(B, t[:, k], unit(b * p[:, :1] - a * r[:, :1]) * s)
        T = unit(T - (T * N).sum(1, keepdims=True) * N); h = np.sign((np.cross(N, T) * B).sum(1, keepdims=True)); o, i = kit.raster(uv[t], np.concatenate([N, T, h], 1)[t].astype(np.float32), R, R); k = i >= 0; Nn, Tt = unit(o[k][:, :3]), o[k][:, 3:6]; Tt = unit(Tt - (Tt * Nn).sum(1, keepdims=True) * Nn); Bb = np.cross(Nn, Tt) * np.sign(o[k][:, 6:]); v = n[k]; W[k] = unit(v[:, :1] * Tt + v[:, 1:2] * Bb + v[:, 2:] * Nn); cov |= k
    W, = spread_out(cov, W); return c, m, W, n
def relief(H, du, dv):
    """tangent-space normals of a height map; du, dv: metres per texel"""
    return unit(np.stack([-np.gradient(H, axis=1) / du, np.gradient(H, axis=0) / dv, np.ones_like(H)], -1)).astype(np.float32)
def teeth(R=1024):
    """a tile of the zip: across the ribbon, up along the row"""
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PROF, axis=0), axis=1))]; x, y = np.meshgrid((np.arange(R) + .5) / R * arc[-1], (1 - (np.arange(R) + .5) / R) * TILE); k = np.floor(y).astype(int) % TILE; d = np.abs(y % 1 - .5) * PITCH; e = np.minimum(x, arc[-1] - x) - .0003; on = ss((.00135 - d) / .00030) * ss(e / .0003); rg = np.random.default_rng(3); tone = rg.uniform(.72, 1.12, TILE)[k]; worn = ss((.0009 - d) / .0007); H = .0009 * on * (.8 + .2 * worn)
    c = lin(44, 40, 29) * np.ones((R, R, 1)) * .7; c = mix(c, np.array((.45, .41, .33)) * (tone * (.72 + .28 * worn))[..., None], on); m = np.stack([.45 * on, .45 + .55 * on, 0 * on, .25 + .35 * on], -1); n = relief(H, arc[-1] / R, TILE * PITCH / R); return np.dstack([c, on * 0 + 1]).astype(np.float32), m.astype(np.float32), None, n
def button(R=512):
    """the first button, flattened from its middle outwards; holes and thread are painted"""
    d = np.load(FIN + "shirt_buttons.npz"); x, col, t = d["co"][:193].astype(float), d["col"][:193].astype(float), d["tris"]; t = t[(t < 193).all(1)]; N = kit.vertex_normals(x, t); z = unit(np.cross(x[73] - x[0], x[79] - x[0])); N = N * np.sign((N[1:73] @ z).mean()) * np.sign(((x[1:25].mean(0) - x[169:193].mean(0)) @ z)); a = np.arange(24) / 24 * 2 * np.pi; s = np.r_[0, np.repeat(BTN_S[1:] / BTN_S[7], 24)]; r = np.r_[0, np.repeat(BTN[1:, 0], 24)]; an = np.r_[0, np.tile(a, 8)]; uv = .5 + .5 * s[:, None] * np.stack([np.cos(an), np.sin(an)], 1)
    o, i = kit.raster(uv[t], np.c_[N, col, np.cos(an) * r, np.sin(an) * r][t].astype(np.float32), R, R); k = i >= 0; o, = spread_out(k, o); W, c, q = unit(o[..., :3]), o[..., 3:6].astype(float), o[..., 6:8] * 1e3; c = c.max((0, 1)) * (.55 + .45 * (c / c.max((0, 1))))          # the dish was painted too dark for a single map
    hole = np.minimum.reduce([np.hypot(q[..., 0] - a_, q[..., 1] - b_) for a_ in (-.95, .95) for b_ in (-.95, .95)]); c = c * (1 - .9 * ss((.62 - hole) / .2))[..., None]; u, v = (q[..., 0] + q[..., 1]) * .7071, (q[..., 0] - q[..., 1]) * .7071; th = np.maximum(ss((.34 - np.abs(u)) / .12) * (np.abs(v) < 1.45), ss((.34 - np.abs(v)) / .12) * (np.abs(u) < 1.45)); c = mix(c, np.array((.10, .11, .08)) * 1.1, th)
    m = np.zeros((R, R, 4), np.float32); m[..., 1] = 1 - .5 * ss((.62 - hole) / .2); m[..., 3] = .58 - .35 * th; return np.dstack([c, c[..., 0] * 0 + 1]).astype(np.float32), m, W.astype(np.float32), None
def tangent(Nw, Nl, T, sg):
    """space -> tangent frame, undoing exactly what the shader does; tilts beyond some 40 degrees are held back (as in ../../drifter/bake.py)"""
    B = np.cross(Nl, T) * sg[:, None]; a, b, c = np.cross(B, Nl), np.cross(Nl, T), np.cross(T, B); s = np.sign((T * a).sum(1, keepdims=True)); t = unit(np.stack([(Nw * a).sum(1), (Nw * b).sum(1), (Nw * c).sum(1)], 1) * s); l = np.hypot(t[:, 0], t[:, 1]); k = np.where(t[:, 2] < 0, 1., l); k = np.where(k < .62, k, .62 + .26 * np.tanh((k - .62) / .26)); f = k / np.maximum(l, 1e-9); return np.stack([t[:, 0] * f, t[:, 1] * f, np.sqrt(np.maximum(1 - (l * f) ** 2, .05))], 1)
FLAT = ("steel", "gold", "lens", "ear", "slider", "pad")
NET = dict(m0=210., m1=189., m2=189., m3=210.)          # top of each net panel on its pattern piece, millimetres (cap.py)
def finish(part, k, c, m, n, q, uv):
    """what the engine needs: c linear colour and alpha, m (metallic, occlusion, 0, smoothness), n tangent normal, q place on the island 0..1, uv place on the sculpt's map. Returns colour, m, n"""
    a, c, me = c[:, 3], c[:, :3].astype(float), m[:, 0].copy()
    if k[0] == "m" and part == "cap":          # the net: the holes show a dark inside, the thread stands out of it
        h = 1 - a; up = NET[k] - ((1 - uv[:, 1]) * 4096 - 1576) / 7.4; c = mix(c * 1.06, mix(lin(30, 24, 22) * .75 * np.ones((len(c), 1)), lin(78, 57, 42), ss((28 - up) / 1.2)), h)          # the sweatband shows through the lowest 28 mm
        m[:, 1] *= 1 - .55 * h; m[:, 3] = m[:, 3] * a + .08 * h; n = unit(n * (1.25, 1.25, 1))
    elif k.startswith("gold"):          # one clear gold, a little duller where it is never wiped
        y = c @ (.3, .6, .1); w = ss((y / np.median(y) - .35) / .5); c = mix(lin(150, 104, 42) * np.ones((len(c), 1)), lin(228, 181, 92) * np.ones((len(c), 1)), .25 + .75 * w); m[:, 0] = .45; m[:, 1] = 1; m[:, 3] = .60 + .06 * w; return c, m, n
    elif k.startswith("lens_"):          # the sky of a room with one lamp: dark above, lighter below, a soft band across
        v = q[:, 1] + .22 * (q[:, 0] - .5); g = ss((.70 - v) / .70); c = np.minimum(c, lin(74, 77, 62)) * (.95 + .25 * g)[:, None] + lin(70, 82, 68) * (.07 * g + .13 * np.exp(-((v - .80) / .085) ** 2) + .06 * np.exp(-((v - .60) / .035) ** 2))[:, None]; m[:, 3] = np.maximum(m[:, 3], .80); m[:, 1] = 1
    elif k == "slider": c = np.tile((.31, .275, .21), (len(c), 1)); m[:] = (.45, 1, 0, .55)
    if part == "buckle": c = mix(c, c * (.92, .80, .58), me / .8); m[:, 0] = .50 * me; m[:, 3] = np.minimum(m[:, 3], .68)          # brass lit through its colour looks paler than brass that mirrors: deeper here
    if part == "chain": c = c * (1 - .24 * me)[:, None]; m[:, 0] = .50 * me; m[:, 3] = np.minimum(m[:, 3], .68)
    return c, m, n
if __name__ == "__main__":
    t0 = time.time(); G = pickle.load(open(HERE + "/cache/game_hard.pkl", "rb")); S = pickle.load(open(HERE + "/cache/hard_src.pkl", "rb")); Tan = np.load(HERE + "/cache/tangents_hard.npz"); H = RECT[1]; C = np.zeros((H, RES, 3), np.float32); N = np.zeros((H, RES, 3), np.float32); M = np.zeros((H, RES, 4), np.float32); K = np.zeros((H, RES), bool); PA, PT = a_pose(), t_pose(); maps = {}; steep = {}; order = sorted((p for p in range(len(G["parts"])) if G["parts"][p]["name"] in S["parts"]), key=lambda i: set_of(G["parts"][i]["name"], ""))
    for i in order:
        p = G["parts"][i]; s = S["parts"][p["name"]]; isl = np.array(s["isl"]); A = blend(p["W"], PA, PT)[0][p["t"]]; q = Tan[str(i)]; T = unit(np.einsum("tcij,tcj->tci", A, q[..., :3])); n = p["n"][p["t"]]; z = set_of(p["name"], "")
        if z not in maps: maps = {z: sculpt(z)}          # one sculpt at a time in memory
        c, mo, Nw, nt = maps[z]; R = c.shape[0]
        for k in dict.fromkeys(s["isl"]):
            m = (isl == k) & s["first"]
            if not m.any() or (k.startswith("gold_") and k != "gold_riml"): continue
            lo, hi, w = S["islands"][k]; x0, y0, x1, y1 = int(w[0]) - 2, int(w[1]) - TOP - 2, int(np.ceil(w[0] + w[2])) + 2, int(np.ceil(w[1] + w[3])) - TOP + 2; x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, RES), min(y1, H); W_, H_ = x1 - x0, y1 - y0; u = p["auv"][m] * (RES, RES); u = np.stack([(u[..., 0] - x0) / W_, (u[..., 1] - (H - y1)) / H_], -1); at = np.concatenate([s["suv"][m], n[m], T[m], q[m][..., 6:7]], -1); o, t = kit.raster(u, at.astype(np.float32), W_, H_); on = t >= 0; v = o[on]; sl = (slice(y0, y1), slice(x0, x1)); wh = np.array(w[2:4][::-1] if w[4] else w[2:4])
            sx, sy = np.maximum((hi - lo) * R / wh, 1) - 1; e = 6; X0, X1, Y0, Y1 = int(max(lo[0] * R - e, 0)), int(min(hi[0] * R + e, R)), int(max((1 - hi[1]) * R - e, 0)), int(min((1 - lo[1]) * R + e, R)); f = lambda a: cv2.GaussianBlur(a[Y0:Y1, X0:X1], (0, 0), sigmaX=max(.5 * sx, .01), sigmaY=max(.5 * sy, .01), borderType=cv2.BORDER_REPLICATE); mx, my = np.zeros((2, *on.shape), np.float32); mx[on], my[on] = v[:, 0] * R - .5 - X0, (1 - v[:, 1]) * R - .5 - Y0; g = lambda a: cv2.remap(f(a), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[on]
            nl = v[:, 2:5].astype(float)
            if k.startswith(FLAT): r = np.tile((0., 0, 1), (len(v), 1))
            elif z == "Zip":
                r = unit(g(nt).astype(float))
            else: b = unit(g(Nw).astype(float)); r = tangent(b, nl, v[:, 5:8].astype(float), np.sign(v[:, 8])); steep[k] = np.degrees(np.arccos(np.clip((b * unit(nl)).sum(1), -1, 1)))
            C[sl][on], M[sl][on], N[sl][on] = finish(p["name"], k, g(c), g(mo), r, (v[:, :2] - lo) / np.maximum(hi - lo, 1e-9), v[:, :2]); K[sl] |= on
    for z in ("upper_l", "sole_l", "strap2", "buckle", "front", "m1", "brim", "button"): print("  %-9s sculpt against light mesh: median %.0f, worst twentieth %.0f degrees" % (z, np.median(steep[z]), np.percentile(steep[z], 95)))
    print("  %.0f%% of the strip used" % (100 * K.mean())); C, N, M = spread_out(K, srgb(np.clip(C, 0, 1)).astype(np.float32), N, M); own = np.zeros((RES, RES), bool); own[TOP + 3:RES - 3, 3:RES - 3] = True; q8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); os.makedirs(OUT, exist_ok=True)
    def save(k, a): b = np.zeros((RES, RES, a.shape[2]), np.uint8); b[TOP:] = q8(a); b[~own] = 0; cv2.imwrite(OUT + "hard_Cloth_%s.png" % k, b, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    save("BaseColor", np.dstack([C[..., ::-1], np.ones((H, RES), np.float32)])); save("Normal", (N * .5 + .5)[..., ::-1]); save("MetallicOcclusionSmoothness", M[..., [2, 1, 0, 3]]); cv2.imwrite(OUT + "hard_Cloth_mask.png", own * np.uint8(255)); print("cloth strip %.1fs" % (time.time() - t0))
