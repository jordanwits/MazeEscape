"""Shoes, belt, buckle, buttons, watch, ring and earpiece onto their strip of the cloth atlas.   python hard_bake.py   (after hard.py, assemble.py hard --out=cache/game_hard.pkl and TRIAL=_hard rig.py tangents)
Light mesh and sculpt share the unwrap, so there are no rays: texel -> own uv of the light triangle -> the sculpt's normal in space there, painted relief included -> tangent frame of the light mesh. Colours are copied.
Laces and eyelets lie many times on the same spot of their map: they keep its tangent-space normals as they are. Buttons had colours on their points only; their two little maps are made here from the turned profile.
The game has no reflections indoors: metal is only half metallic and carries its brightness in the colour.
Writes ../../textures/businessman/game/part/hard_Cloth_*.png"""
import os, sys, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import cv2
from game_base import *
from hard import RES, RECT, FIN, HORN_R, HORN_Z, PEARL_R, PEARL_Z, arc
from sculpt import ss, noise3
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); SRC = HERE + "/../../textures/businessman/"; OUT = SRC + "game/part/"; cv2.setNumThreads(2); TOP = RES - RECT[1]
SETS = dict(Shoes=(("shoes_upper", "shoes_sole"), 3072), Belt=(("belt_leather", "belt_buckle"), 2048), Gadgets=(("watch_case", "watch_strap", "ring_gold", "ear_piece"), 2048))
unsrgb = lambda x: np.where(x <= .04045, x / 12.92, ((np.maximum(x, 0) + .055) / 1.055) ** 2.4)
srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
mix = lambda a, b, t: a + (b - a) * np.clip(t, 0, 1)[..., None]
def set_of(part, isl=""): return dict(shoe="Shoes", sole="Shoes", lace="Shoes", belt="Belt", buckle="Belt", watch="Gadgets", ring="Gadgets", ear="Gadgets").get(part) or ("Pearl" if isl == "pearl" else "Horn")
def spread_out(cov, *A):
    """nearest covered value everywhere"""
    _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(cov); i = np.zeros(l.max() + 1, np.int64); i[l[y, x]] = np.arange(len(y)); j = i[l]; return [a[y[j], x[j]] for a in A]
def sculpt(name):
    """on the sculpt's map: colour (linear, red first, and alpha), MOS (metallic, occlusion, 0, smoothness), the normal in space and the map's own normal"""
    if name in ("Horn", "Pearl"): return button(name)
    files, R = SETS[name]; f = lambda k: cv2.resize(cv2.imread(SRC + "%s_%s.png" % (name, k), -1), (R, R), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; c = f("BaseColor"); a = c[..., 3:] if c.shape[2] == 4 else np.ones((R, R, 1), np.float32); c = np.dstack([unsrgb(c[..., 2::-1]).astype(np.float32), a]); n = f("Normal")[..., 2::-1] * 2 - 1; m = f("MOS")[..., [2, 1, 0, 3]]; W = np.zeros((R, R, 3), np.float32); cov = np.zeros((R, R), bool)
    for q in files:
        d = np.load(FIN + q + ".npz"); x, N, uv = (d[k].astype(float) for k in ("co", "nrm", "uv")); t = d["tris"]; a, b = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]; p, r = uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]; det = p[:, 0] * r[:, 1] - p[:, 1] * r[:, 0]; s = np.sign(det)[:, None]; T = np.zeros_like(x); B = np.zeros_like(x)
        for k in range(3): np.add.at(T, t[:, k], unit(a * r[:, 1:] - b * p[:, 1:]) * s); np.add.at(B, t[:, k], unit(b * p[:, :1] - a * r[:, :1]) * s)
        T = unit(T - (T * N).sum(1, keepdims=True) * N); h = np.sign((np.cross(N, T) * B).sum(1, keepdims=True)); o, i = kit.raster(uv[t], np.concatenate([N, T, h], 1)[t].astype(np.float32), R, R); k = i >= 0; Nn, Tt = unit(o[k][:, :3]), o[k][:, 3:6]; Tt = unit(Tt - (Tt * Nn).sum(1, keepdims=True) * Nn); Bb = np.cross(Nn, Tt) * np.sign(o[k][:, 6:]); v = n[k]; W[k] = unit(v[:, :1] * Tt + v[:, 1:2] * Bb + v[:, 2:] * Nn); cov |= k
    W, = spread_out(cov, W); return c, m, W, n
def button(name, R=512):
    """the turned disc seen from above: normal of its profile (in space, as the first button lies), dish and rim, four holes and the cross of thread"""
    horn = name == "Horn"; r_, z_ = (HORN_R, HORN_Z) if horn else (PEARL_R, PEARL_Z); q = np.load(FIN + ("jacket" if horn else "shirt") + "_buttons.npz")["co"].astype(float); q = q[:121] if horn else q[5 * 245:6 * 245]; n = 14 if horn else 24; k = 1 + 2 * n; p = q[k:k + n]; c = p.mean(0); X = unit(p[0] - c); Z = unit(np.cross(X, p[n // 4] - c)); Z = Z * np.sign((q[1 + 3 * n:1 + 4 * n].mean(0) - q[1 + (len(r_) - 2) * n:1 + (len(r_) - 1) * n].mean(0)) @ Z); Y = np.cross(Z, X); Y = Y * np.sign(Y @ (p[n // 4] - c))
    u, v = np.meshgrid((np.arange(R) + .5) / R * 2 - 1, 1 - (np.arange(R) + .5) / R * 2); s = np.hypot(u, v); cs, sn = u / np.maximum(s, 1e-6), v / np.maximum(s, 1e-6); S = arc(r_, z_); d = np.stack([np.diff(z_) * -1, np.diff(r_)], 1); d = unit(d); e = unit(np.r_[[(0, 1)], d[:-1] + d[1:], d[-1:]]); m = np.minimum(s, 1); nr, nz = np.interp(m, S, e[:, 0]), np.interp(m, S, e[:, 1]); r = np.interp(m, S, r_); x, y = r * cs, r * sn
    h0, hr, tw, tl = (1.6, .85, .34, 1.95) if horn else (1.05, .62, .26, 1.45); hole = np.minimum.reduce([np.hypot(x - a, y - b) for a in (-h0, h0) for b in (-h0, h0)]); H_ = ss((hr - hole) / .22 + .5); a, b = (x + y) * .7071, (x - y) * .7071; th = np.maximum(ss((tw - np.abs(a)) / .14 + .5) * ss((tl - np.abs(b)) / .2), ss((tw - np.abs(b)) / .14 + .5) * ss((tl - np.abs(a)) / .2)) * (r < 4)
    P = np.stack([x, y, 0 * x], -1).reshape(-1, 3); f = lambda w, i: noise3(P * w, i).reshape(R, R); streak = f(np.array([.10, .55, 1]), 3); fine = f(.9, 5)
    if horn: c = np.where(r[..., None] > 6, (.050, .036, .026), (.030, .021, .015)) * .5 + .5 * mix(np.ones((R, R, 1)) * (.030, .021, .015), np.ones((R, R, 1)) * (.050, .036, .026), ss((r - 5) / 2)); c = c * (1.12 + .16 * streak + .08 * fine + .25 * ss(1 - np.abs(r - 8.6) / 1.1))[..., None]; c = mix(c, np.array((.004, .003, .003)), H_); c = mix(c, np.array((.17, .165, .15)), th)
    else: c = np.ones((R, R, 1)) * (.52, .50, .44) * (1 - .10 * ss((3.2 - r) / .8) + .05 * streak)[..., None]; c = mix(c, np.array((.05, .045, .04)), H_); c = mix(c, np.array((.42, .40, .34)), th)
    hgt = -.35 * H_ * (1 - th) + .30 * th + .006 * fine; px = np.gradient(r_.max() * u, axis=1).mean(); gx, gy = np.gradient(hgt, axis=1) / px, -np.gradient(hgt, axis=0) / px; L = unit(np.stack([cs * nr - gx, sn * nr - gy, nz], -1)); W = L[..., :1] * X + L[..., 1:2] * Y + L[..., 2:] * Z; M = np.zeros((R, R, 4), np.float32); M[..., 1] = 1 - .5 * H_ * (1 - th); M[..., 3] = (.60 if horn else .58) - .35 * th - .25 * H_; return np.dstack([c, c[..., 0] * 0 + 1]).astype(np.float32), M, W.astype(np.float32), None
def tangent(Nw, Nl, T, sg):
    """space -> tangent frame, undoing exactly what the shader does; tilts beyond some 40 degrees are held back (as in ../../drifter/bake.py)"""
    B = np.cross(Nl, T) * sg[:, None]; a, b, c = np.cross(B, Nl), np.cross(Nl, T), np.cross(T, B); s = np.sign((T * a).sum(1, keepdims=True)); t = unit(np.stack([(Nw * a).sum(1), (Nw * b).sum(1), (Nw * c).sum(1)], 1) * s); l = np.hypot(t[:, 0], t[:, 1]); k = np.where(t[:, 2] < 0, 1., l); k = np.where(k < .62, k, .62 + .26 * np.tanh((k - .62) / .26)); f = k / np.maximum(l, 1e-9); return np.stack([t[:, 0] * f, t[:, 1] * f, np.sqrt(np.maximum(1 - (l * f) ** 2, .05))], 1)
def finish(part, k, c, m, n):
    """what the engine needs: c linear colour, m (metallic, occlusion, 0, smoothness), n tangent normal. Steel lit through its colour looks paler than steel that mirrors: a little deeper here"""
    c, me = c[:, :3].astype(float), m[:, 0].copy()
    if part == "ring": c = c * (1.07, 1.16, 1.38); m[:, 0] = .50 * me; m[:, 3] = np.minimum(m[:, 3], .68)
    elif part in ("buckle", "watch", "ear", "shoe"): c = c * (1 - .36 * me)[:, None]; m[:, 0] = .48 * me; m[:, 3] = np.where(me > .3, np.minimum(m[:, 3], .68), m[:, 3])
    return c, m, n
if __name__ == "__main__":
    t0 = time.time(); G = pickle.load(open(HERE + "/cache/game_hard.pkl", "rb")); S = pickle.load(open(HERE + "/cache/hard_src.pkl", "rb")); Tan = np.load(HERE + "/cache/tangents_hard.npz"); H = RECT[1]; C = np.zeros((H, RES, 3), np.float32); N = np.zeros((H, RES, 3), np.float32); M = np.zeros((H, RES, 4), np.float32); K = np.zeros((H, RES), bool); PA, PT = a_pose(), t_pose(); maps = {}; steep = {}; order = sorted((p for p in range(len(G["parts"])) if G["parts"][p]["name"] in S["parts"]), key=lambda i: set_of(G["parts"][i]["name"]))
    for i in order:
        p = G["parts"][i]; s = S["parts"][p["name"]]; isl = np.array(s["isl"]); A = blend(p["W"], PA, PT)[0][p["t"]]; q = Tan[str(i)]; T = unit(np.einsum("tcij,tcj->tci", A, q[..., :3])); n = p["n"][p["t"]]
        for k in dict.fromkeys(s["isl"]):
            m = (isl == k) & s["first"]; z = set_of(p["name"], k)
            if not m.any(): continue
            if z not in maps: maps = {z: sculpt(z)}          # one sculpt at a time in memory
            c, mo, Nw, nt = maps[z]; R = c.shape[0]
            lo, hi, w = S["islands"][k]; x0, y0, x1, y1 = int(w[0]) - 2, int(w[1]) - TOP - 2, int(np.ceil(w[0] + w[2])) + 2, int(np.ceil(w[1] + w[3])) - TOP + 2; x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, RES), min(y1, H); W_, H_ = x1 - x0, y1 - y0; u = p["auv"][m] * (RES, RES); u = np.stack([(u[..., 0] - x0) / W_, (u[..., 1] - (H - y1)) / H_], -1); at = np.concatenate([s["suv"][m], n[m], T[m], q[m][..., 6:7]], -1); o, t = kit.raster(u, at.astype(np.float32), W_, H_); on = t >= 0; v = o[on]; sl = (slice(y0, y1), slice(x0, x1)); wh = np.array(w[2:4][::-1] if w[4] else w[2:4])
            sx, sy = np.maximum((hi - lo) * R / wh, 1) - 1; e = 6; X0, X1, Y0, Y1 = int(max(lo[0] * R - e, 0)), int(min(hi[0] * R + e, R)), int(max((1 - hi[1]) * R - e, 0)), int(min((1 - lo[1]) * R + e, R)); f = lambda a: cv2.GaussianBlur(a[Y0:Y1, X0:X1], (0, 0), sigmaX=max(.5 * sx, .01), sigmaY=max(.5 * sy, .01), borderType=cv2.BORDER_REPLICATE); mx, my = np.zeros((2, *on.shape), np.float32); mx[on], my[on] = v[:, 0] * R - .5 - X0, (1 - v[:, 1]) * R - .5 - Y0; g = lambda a: cv2.remap(f(a), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[on]
            nl = v[:, 2:5].astype(float)
            if k in ("lace", "eyelet"): r = unit(g(nt).astype(float)); r = np.stack([r[:, 1], -r[:, 0], r[:, 2]], 1) if w[4] else r          # turned on the atlas: so are its axes
            else: b = unit(g(Nw).astype(float)); r = tangent(b, nl, v[:, 5:8].astype(float), np.sign(v[:, 8])); steep[k] = np.degrees(np.arccos(np.clip((b * unit(nl)).sum(1), -1, 1)))
            C[sl][on], M[sl][on], N[sl][on] = finish(p["name"], k, g(c), g(mo), r); K[sl] |= on
    for z in ("upper_l", "tongue_l", "sole_l", "heel_l", "strap", "frame", "horn", "pearl", "flank", "dial", "strap6", "ring", "body"): print("  %-9s sculpt against light mesh: median %.0f, worst twentieth %.0f degrees" % (z, np.median(steep[z]), np.percentile(steep[z], 95)))
    print("  %.0f%% of the strip used" % (100 * K.mean())); C, N, M = spread_out(K, srgb(np.clip(C, 0, 1)).astype(np.float32), N, M); own = np.zeros((RES, RES), bool); own[TOP + 3:RES - 3, 3:RES - 3] = True; q8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); os.makedirs(OUT, exist_ok=True)
    def save(k, a): b = np.zeros((RES, RES, a.shape[2]), np.uint8); b[TOP:] = q8(a); b[~own] = 0; cv2.imwrite(OUT + "hard_Cloth_%s.png" % k, b, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    save("BaseColor", np.dstack([C[..., ::-1], np.ones((H, RES), np.float32)])); save("Normal", (N * .5 + .5)[..., ::-1]); save("MetallicOcclusionSmoothness", M[..., [2, 1, 0, 3]]); cv2.imwrite(OUT + "hard_Cloth_mask.png", own * np.uint8(255)); print("cloth strip %.1fs" % (time.time() - t0))
