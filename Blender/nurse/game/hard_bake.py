"""Shoes, socks, stethoscope, badge and pen onto their strip of the cloth atlas.   python hard_bake.py   (after hard.py, assemble.py hard --out=cache/game_hard.pkl and TRIAL=_hard rig.py tangents)
Light mesh and sculpt share the unwrap, so there are no rays: texel -> own uv of the light triangle -> the sculpt's normal in space there, painted relief included -> tangent frame of the light mesh. Colours are copied.
Laces and eyelets lie on top of each other in the sculpt's map; they keep its tangent-space normals as they are. Writes ../../textures/nurse/game/part/hard_Cloth_*.png"""
import os, sys, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [HERE, HERE + "/..", HERE + "/../kit"]
import cv2
from game_base import *
from hard import RES, RECT, FIN
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); SRC = HERE + "/../../textures/nurse/"; OUT = SRC + "game/part/"; cv2.setNumThreads(2); TOP = RES - RECT[1]
SETS = dict(Shoes=(("shoes_upper", "shoes_sole", "shoes_socks"), 2048), Props_Rubber=(("props_stethoscope",), 1024), Props_Metal=(("props_metal",), 1024), Props_Badge=(("props_badge",), 1024))
def set_of(part, isl): return "Shoes" if part in ("shoe", "sole", "lace", "sock") else "Props_Rubber" if isl.split("_")[0] in ("fork", "leg", "tipa", "tipb", "tube") or isl[:4] == "tube" else "Props_Badge" if isl[:4] in ("card", "stra") else "Props_Metal"
def spread_out(cov, *A):
    """nearest covered value everywhere"""
    _, l = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(cov); i = np.zeros(l.max() + 1, np.int64); i[l[y, x]] = np.arange(len(y)); j = i[l]; return [a[y[j], x[j]] for a in A]
def sculpt(name):
    """colour (linear), metal/occlusion/smoothness and the normal in space on the sculpt's map"""
    files, R = SETS[name]; f = lambda k: cv2.resize(cv2.imread(SRC + "%s_%s.png" % (name, k), -1), (R, R), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; c, n, m = f("BaseColor")[..., :3], f("Normal")[..., :3][..., ::-1] * 2 - 1, f("MOS"); W = np.zeros((R, R, 3), np.float32); cov = np.zeros((R, R), bool)
    for q in files:
        d = np.load(FIN + q + ".npz"); x, N, uv = (d[k].astype(float) for k in ("co", "nrm", "uv")); t = d["tris"]; a, b = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]; p, r = uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]; det = p[:, 0] * r[:, 1] - p[:, 1] * r[:, 0]; s = np.sign(det)[:, None]; T = np.zeros_like(x); B = np.zeros_like(x)
        for k in range(3): np.add.at(T, t[:, k], unit(a * r[:, 1:] - b * p[:, 1:]) * s); np.add.at(B, t[:, k], unit(b * p[:, :1] - a * r[:, :1]) * s)
        T = unit(T - (T * N).sum(1, keepdims=True) * N); h = np.sign((np.cross(N, T) * B).sum(1, keepdims=True)); o, i = kit.raster(uv[t], np.concatenate([N, T, h], 1)[t].astype(np.float32), R, R); k = i >= 0; Nn, Tt = unit(o[k][:, :3]), o[k][:, 3:6]; Tt = unit(Tt - (Tt * Nn).sum(1, keepdims=True) * Nn); Bb = np.cross(Nn, Tt) * np.sign(o[k][:, 6:]); v = n[k]; W[k] = unit(v[:, :1] * Tt + v[:, 1:2] * Bb + v[:, 2:] * Nn); cov |= k
    W, = spread_out(cov, W); return c, m, W, n
def tangent(Nw, Nl, T, sg):
    """space -> tangent frame, undoing exactly what the shader does; tilts beyond some 40 degrees are held back (as in ../../drifter/bake.py)"""
    B = np.cross(Nl, T) * sg[:, None]; a, b, c = np.cross(B, Nl), np.cross(Nl, T), np.cross(T, B); s = np.sign((T * a).sum(1, keepdims=True)); t = unit(np.stack([(Nw * a).sum(1), (Nw * b).sum(1), (Nw * c).sum(1)], 1) * s); l = np.hypot(t[:, 0], t[:, 1]); k = np.where(t[:, 2] < 0, 1., l); k = np.where(k < .62, k, .62 + .26 * np.tanh((k - .62) / .26)); f = k / np.maximum(l, 1e-9); return np.stack([t[:, 0] * f, t[:, 1] * f, np.sqrt(np.maximum(1 - (l * f) ** 2, .05))], 1)
if __name__ == "__main__":
    t0 = time.time(); G = pickle.load(open(HERE + "/cache/game_hard.pkl", "rb")); S = pickle.load(open(HERE + "/cache/hard_src.pkl", "rb")); Tan = np.load(HERE + "/cache/tangents_hard.npz"); H = RECT[1]; C = np.zeros((H, RES, 3), np.float32); N = np.zeros((H, RES, 3), np.float32); M = np.zeros((H, RES, 4), np.float32); K = np.zeros((H, RES), bool); PA, PT = a_pose(), t_pose(); maps = {}; steep = {}
    for i, p in enumerate(G["parts"]):
        if p["name"] not in S["parts"]: continue
        s = S["parts"][p["name"]]; isl = np.array(s["isl"]); A = blend(p["W"], PA, PT)[0][p["t"]]; q = Tan[str(i)]; T = unit(np.einsum("tcij,tcj->tci", A, q[..., :3])); n = p["n"][p["t"]]
        for k in dict.fromkeys(s["isl"]):
            m = isl == k; w = S["islands"][k][2]; x0, y0, x1, y1 = int(w[0]) - 2, int(w[1]) - TOP - 2, int(np.ceil(w[0] + w[2])) + 2, int(np.ceil(w[1] + w[3])) - TOP + 2; x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, RES), min(y1, H); W_, H_ = x1 - x0, y1 - y0; u = p["auv"][m] * (RES, RES); u = np.stack([(u[..., 0] - x0) / W_, (u[..., 1] - (H - y1)) / H_], -1); at = np.concatenate([s["suv"][m], n[m], T[m], q[m][..., 6:7]], -1); o, t = kit.raster(u, at.astype(np.float32), W_, H_); on = t >= 0; v = o[on]; sl = (slice(y0, y1), slice(x0, x1))
            if p["name"] == "pen": c = np.tile(S["colours"][k][::-1], (len(v), 1)) * (1 + .12 * np.random.default_rng(1).normal(size=(len(v), 1))); C[sl][on] = np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-6) ** (1 / 2.4) - .055); N[sl][on] = (0, 0, 1); M[sl][on] = (0, 1, 0, .66); K[sl] |= on; continue
            z = set_of(p["name"], k); maps[z] = maps.get(z) or sculpt(z); c, mo, Nw, nt = maps[z]; R = c.shape[0]; lo, hi = S["islands"][k][:2]; sx, sy = np.maximum((hi - lo) * R / np.array(w[2:]), 1) - 1; e = 6; X0, X1, Y0, Y1 = int(max(lo[0] * R - e, 0)), int(min(hi[0] * R + e, R)), int(max((1 - hi[1]) * R - e, 0)), int(min((1 - lo[1]) * R + e, R)); f = lambda a: cv2.GaussianBlur(a[Y0:Y1, X0:X1], (0, 0), sigmaX=max(.5 * sx, .01), sigmaY=max(.5 * sy, .01), borderType=cv2.BORDER_REPLICATE); mx, my = np.zeros((2, *on.shape), np.float32); mx[on], my[on] = v[:, 0] * R - .5 - X0, (1 - v[:, 1]) * R - .5 - Y0; g = lambda a: cv2.remap(f(a), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[on]
            C[sl][on] = g(c); m_ = g(mo); M[sl][on] = np.stack([m_[:, 2], m_[:, 1], 0 * m_[:, 0], m_[:, 3]], 1); nl = v[:, 2:5].astype(float)
            if k in ("lace", "eyelet"): r = unit(g(nt).astype(float))
            else: b = unit(g(Nw).astype(float)); r = tangent(b, nl, v[:, 5:8].astype(float), np.sign(v[:, 8])); steep[k] = np.degrees(np.arccos(np.clip((b * unit(nl)).sum(1), -1, 1)))
            N[sl][on] = r; K[sl] |= on
    for z in ("upper_l", "tongue_l", "sole_l", "under_l", "sock_l", "tube0", "disc_a", "card"): print("  %-9s sculpt against light mesh: median %.0f, worst twentieth %.0f degrees" % (z, np.median(steep[z]), np.percentile(steep[z], 95)))
    print("  %.0f%% of the strip used" % (100 * K.mean())); C, N, M = spread_out(K, C, N, M); own = np.zeros((RES, RES), bool); own[TOP + 3:RES - 3, 3:RES - 3] = True; q8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8); os.makedirs(OUT, exist_ok=True)
    def save(k, a): b = np.zeros((RES, RES, a.shape[2]), np.uint8); b[TOP:] = q8(a); b[~own] = 0; cv2.imwrite(OUT + "hard_Cloth_%s.png" % k, b, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    save("BaseColor", np.dstack([C, np.ones((H, RES), np.float32)])); save("Normal", (N * .5 + .5)[..., ::-1]); save("MetallicOcclusionSmoothness", M[..., [2, 1, 0, 3]]); cv2.imwrite(OUT + "hard_Cloth_mask.png", own * np.uint8(255)); print("cloth strip %.1fs" % (time.time() - t0))
