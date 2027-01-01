"""His hands as a finished part: texture layout, creases, colour, nails, hairs, dust. hands.py has to have run before (and head_skin.py has to exist: the bare skin and the dirt are the ones of his face).
    python hand_skin.py [resolution, 4096]     writes cache/final/hands_skin.npz and ../textures/businessman/Hands_Skin_*.png (HEAD_TEX, HEAD_OUT = other folders for trials)
Everything is placed by position on the unit-scale rest hand. Both hands have their own area on the texture and their own colour patches, freckles and dirt."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, cv2, scipy.sparse as sp
import hands as HA, kit, joints, stance
from stance import NAIL
from joints import L as J
from body import HERE, tris_of
from sculpt import ss
from head_skin import TEX, OUT, noise3, fbm, unit, mix, lay, org, tone, spots, pores, grain, film, soil, skin_net, dpix, spread, save, tangents
CUT = -.100; FINGERS = HA.FIVE          # CUT: where the arm ends inside the sleeve, metres from the wrist

# ---------------------------------------------------------------- what is known about every point of the sculpt
def known():
    """per point of the sculpt: nail, curvature, how deep it lies in a fold (mm), inside of the hand, veins, light"""
    h = np.load(HERE + "/cache/hand_hi.npz"); co, t = h["co"], h["tris"]
    n = kit.vertex_normals(co, t); H = HA.bend(co, t, n); e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); deg = np.maximum(np.bincount(e.ravel(), minlength=len(co)), 1)
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(co),) * 2); A = sp.diags(1 / deg) @ (A + A.T); q = co.copy(); C = []; k = 0
    for m in (6, 40):
        for _ in range(m - k): q += .6 * (A @ q - q)
        k = m; d = ((q - co) * n).sum(1) * 1e3
        for _ in range(4): d = .5 * d + .5 * (A @ d)          # a crease is hardly wider than one face of the sculpt: without this its dirt shows as a string of beads
        C.append(d)
    s = np.load(HA.STEPS); g = np.full(s["idx"].max() + 1, -1); g[s["idx"]] = np.arange(len(s["idx"])); v = np.linalg.norm(s["veins"] - s["knuckles"], axis=1)[g[h["idx"]]]; bk = HA.frame()[3]
    return dict(co=co, t=t, n=n, sd=h["sd"], end=h["end"], up=h["up"], H=H, c1=C[0], c2=C[1], vein=v / v.max(), palm=ss((.10 - n @ bk) / .5) * ss((.888 - co[:, 2]) / .02), ao=kit.BVH(co, t).ao(co, n, 96, .0016, .07).astype(float))
class Spot:
    """everything the painting needs to know about a set of points"""
    def __init__(s, p, n, K):
        s.p, s.n = p, n; s.sd, s.end, up, s.H, s.c1, s.c2, s.vein, s.palm, s.ao = K.T; s.top = ss((up + .06) / .20); s.nail = ss((s.sd + .0001) / .0005) * s.top; b, ax, sx, bk = HA.frame(); r = (p - b) * joints.SCALE; s.at, s.x = r @ ax, r @ sx; s.net = skin_net(p); s.tip = np.zeros(len(p)); s.kn = s.tip.copy(); s.row = s.tip.copy(); s.wr = s.tip.copy()          # fingertips; knuckles of the fingers; the four at their roots; the loose skin on top of every joint
        for f in FINGERS:
            q = [np.array(a) for a in J[f]]; s.tip = np.maximum(s.tip, np.exp(-((p - q[3]) ** 2).sum(1) / .0125 ** 2)); d = bk if f != "Thumb" else NAIL
            for k, rr in ((1, .0088), (2, .0072)): a = unit(q[k + 1] - q[k - 1]); e = p - q[k]; u = e @ a; top = ss((unit(e - u[:, None] * a) @ unit(d - (d @ a) * a) + .1) / .8); g = np.exp(-(np.linalg.norm(e, axis=1) / rr / 1.35) ** 4); s.kn = np.maximum(s.kn, g * (.45 + .55 * top) * (1. if k == 1 else .75)); s.wr = np.maximum(s.wr, g * top * np.exp(-(u / (.0058 if k == 1 else .0036)) ** 2))
            if f != "Thumb": e = p - q[0]; u = unit(q[1] - q[0]); s.row = np.maximum(s.row, np.exp(-((e @ u - .001) / .0095) ** 2 - ((e @ np.cross(u, bk)) / .0078) ** 2) * ss(n @ bk * 1.5))

# ---------------------------------------------------------------- relief and colour
def across(p, k, seed):
    """broken fine lines that run across the fingers and the back of the hand: noise stretched sideways, bent by more noise"""
    _, ax, sx, bk = HA.frame(); q = np.c_[p @ ax * k + 1.5 * noise3(p * 240, seed), p @ sx * k * .24, p @ bk * k * .24]; return (1 - np.abs(noise3(q, seed + 1))) ** 5 * ss((noise3(p * 330, seed + 2) + .35) / .7)
def relief(s, mm):
    """height in metres on top of the sculpt; mm: size of a texel in metres. Soft skin: a faint net, shallow creases on the joints, a few pores on the back"""
    p = s.p; f = lambda k, q: noise3(p * k, q); fine = .0002 / max(mm, .0002); skin = 1 - s.nail; w = np.clip(s.wr + .55 * s.row, 0, 1); back = 1 - s.palm; h = -.000046 * s.net * fine * (1 - .4 * s.palm) - .000036 * (1 - np.abs(f(430, 23))) ** 3 * (1 - .5 * s.palm) - .000030 * (1 - np.abs(f(820, 24))) ** 3 * fine + .000026 * f(210, 15) + .000010 * f(2300, 13) * fine - .000034 * pores(p, .6 * back) * fine
    h -= w * (.000190 * across(p, 620, 131) + .000100 * across(p, 1150, 134) * fine) + .000024 * across(p, 420, 137) * back * ss((s.at + .012) / .03); h += .000040 * w * np.maximum(f(620, 45), 0)
    h *= skin; h -= .000120 * s.top * np.exp(-((s.sd + .0003) / .00035) ** 2); b, ax, sx, _ = HA.frame(); return h + s.nail * (.000014 * noise3(np.c_[p @ sx * 900, p @ np.cross(ax, sx) * 900, p @ ax * 50], 27) + .000008 * f(700, 28))
SMEAR = {1: [(.052, -.022, .034, .0125, .15, .85), (.101, .014, .016, .0110, .9, .60)], -1: [(.070, .012, .030, .0135, -.30, .85), (.030, -.018, .024, .0110, .2, .55)]}          # wiped dirt on the backs, per hand: along and across the back, half length, half width, slant, how thick
DUST = np.array([.430, .345, .260])
def heel(s, o):
    """where he caught himself with both hands: dust on the two balls of the palm, rubbed along the hand, and how far the skin under it has gone pink, both 0..1. Soft clouds first, only the finest of it streaky: stripes look like wounds"""
    p = s.p; b = np.exp(-((s.at - .037) / .021) ** 2) * ss((s.palm - .25) / .6); u = s.x + .22 * s.at; w = .0035 * noise3(p * 110, 341 + o); st = .5 * noise3(np.c_[s.at * 70, (u + w) * 620, s.palm * 2], 342 + o) + .5 * noise3(np.c_[s.at * 110, (u + w) * 1150, s.palm * 2 + 5], 343 + o)
    return b * np.clip(.46 + 1.05 * org(p, 70, 344 + o, 5) + .34 * st * ss((fbm(p * 90, 2, 346 + o) + .45) / .6), 0, 1), b * np.clip(.55 + .9 * org(p, 55, 351 + o, 3), 0, 1)
def colour(s, h, side):
    """linear base colour and roughness"""
    p = s.p; n = len(p); o = 60 * (side < 0); f = lambda k, q: noise3(p * k, q); b3 = fbm(p * 62, 3, 31 + o); back = 1 - s.palm; skin = 1 - s.nail; dust, sore = heel(s, o); red = np.clip((.46 * s.kn + .40 * s.row) * (1 + .7 * b3) + .50 * s.tip + .16 * s.palm + .24 * sore + .08 * back * ss((s.at - .01) / .03) * (1 + b3), 0, 1)
    c = tone(p, red, .30 * back * ss((-.006 - s.at) / .03) + .22 * s.palm, o); c = c * (1 - .060 * s.net * back)[:, None]; c = mix(c, (.330, .150, .085), .55 * spots(p, 7 + o) * back * ss((s.at + .02) / .03) * (1 - .7 * s.tip))          # a few flat freckles on the backs
    c = c * (1 - (ss(s.vein / .8) * back * (.55 + .45 * ss((f(90, 61) + .3) / .6)))[:, None] * np.array([.150, .060, .020])); fold = ss((s.c1 - .015 - .14 * np.maximum(s.c2, 0)) / .20) * skin * np.clip(.62 + .60 * fbm(p * 130, 3, 75 + o), .15, 1); c = c * (1 - fold[:, None] * np.array([.11, .22, .24])); ro = .56 - .03 * s.palm + .04 * fbm(p * 140, 2, 65) + .03 * s.kn
    # nails: well kept until two days ago: pink, a pale half moon, a free edge of two millimetres
    b, ax, sx, _ = HA.frame(); nc = mix(np.tile([.560, .315, .235], (n, 1)), (.640, .440, .345), .50 * ss((s.end - .0086) / .0016)); free = ss((.0021 - s.end + .00025 * f(420, 66)) / .0005); nc = mix(nc, (.600, .510, .390), .80 * free) * (1 + .05 * noise3(np.c_[p @ sx * 900, p @ np.cross(ax, sx) * 900, p @ ax * 40], 53) + .05 * b3)[:, None]; c = c * skin[:, None] + nc * s.nail[:, None]; ro = ro * skin + (.36 + .05 * f(300, 101)) * s.nail
    # dirt: a thin uneven coat, thicker in the palm, on the fingertips and between the fingers; darker in every crease, round and under the nails
    g = grain(p); tex = np.clip(.95 * s.net + .42 * g + .9 * fold - .25 * ss((h - .00001) / .00005) - .30, -1, 1); thick = .74 + .20 * s.palm + .30 * s.tip + .34 * ss((.90 - s.ao) / .35) + .12 * s.kn; fine = fbm(p * 440, 3, 78 + o); u_ = s.x + .30 * s.at; rub = .6 * noise3(np.c_[s.at * 26, u_ * 150 + .8 * noise3(p * 60, 141 + o), s.palm * 2], 142 + o) + .4 * noise3(np.c_[s.at * 50, u_ * 420 + 2 * noise3(p * 60, 141 + o), s.palm * 2 + 5], 143 + o); d = .05 + .62 * np.clip(film(p, o) + .22 * rub * back + .16 * fine, 0, 1) * np.clip(thick, 0, 1); d = lay(d, .55 * s.tip * np.clip(.50 + .9 * org(p, 90, 71 + o, 3) + .35 * fine, 0, 1)); d = d * (1 - .32 * ss((s.H - 60) / 180) * skin) * (1 - .55 * ss((.004 - s.at) / .03))
    for u, v, a, w_, sl, m in SMEAR[side]:
        x, y = s.at - u, s.x - v; x, y = x + sl * y, y - sl * x; st = .6 * noise3(np.c_[x * 38, y * 230 + noise3(p * 60, 81), 0 * x], 82 + o) + .4 * noise3(np.c_[x * 70, y * 560, 0 * x], 83 + o); on = np.exp(-(x / a) ** 2 * 1.3 - (y / w_) ** 2 * 1.3) * ss(s.n @ HA.frame()[3] * 2.2 - .2) * skin; d = lay(d, m * on * np.clip(.42 + .70 * st + .60 * org(p, 60, 84 + o, 4) + .30 * tex + .25 * fine, 0, 1))
    w = np.clip(s.wr + .55 * s.row, 0, 1); net = .85 * across(p, 620, 131) + .60 * across(p, 1150, 134); d = lay(d, (.70 * fold + .28 * ss((s.c2 - .15) / .60) + .60 * w * net + .14 * w + .12 * s.kn + .14 * across(p, 420, 137) * back) * np.clip(.74 + .55 * fbm(p * 210, 3, 73 + o), 0, 1) * skin * (1 - .6 * ss((-.02 - s.at) / .03))); d = lay(d, .60 * np.exp(-(np.minimum(s.sd, 0) / .0016) ** 2) * skin * s.top * np.clip(.75 + .8 * f(300, 77 + o), 0, 1)) * (1 - .25 * s.nail)
    print_ = np.clip(.35 + .9 * org(p, 120, 91 + o, 3) + .45 * fine, 0, 1); rim = np.exp(-((s.sd + .00025) / .00070) ** 2) * (.45 + .55 * ss((f(260, 58 + o) + .30) / .5)); under = np.exp(-((s.end - .0011) / .00095) ** 2) * ss((s.sd + .0002) / .0006) * (.55 + .45 * ss((f(330, 59 + o) + .3) / .5)); so = np.clip((.55 * rim * ss((fbm(p * 420, 2, 55 + o) + .35) / .6) + 1.7 * under + .8 * free * s.nail * ss((f(210, 76 + o) + .5) / .6) + .30 * s.nail * ss((fbm(p * 260, 3, 79 + o) + .30) / .6)) * s.top, 0, 2); so = np.maximum(so, (.50 * w * net + .95 * fold + .55 * s.tip * print_ + .60 * s.net * np.maximum(s.tip, .5 * s.palm) * (.4 + .6 * print_)) * skin * (1 - .7 * ss((-.01 - s.at) / .03)))
    c, ro = soil(c, ro, 1.2 * d, 1.2 * so, tex); k = np.clip(1.15 * dust + .20 * dust * tex + .24 * (s.tip * print_ + .5 * s.kn * ss(b3 * 2)) * skin, 0, .72); c = mix(c, DUST * (1 + .16 * g)[:, None], k); ro = ro + .22 * k; return np.clip(c * (.66 + .34 * np.clip(s.ao * 1.15, 0, 1))[:, None], .003, .9), np.clip(ro, .25, .95)
def hairs(K, B, uv, t, side, R):
    """short hairs on the back of the hand, the wrist and the first joint of each finger, drawn onto the texture one by one: how much of each texel they cover"""
    N = 300; r = np.random.default_rng(71 + side); b, ax, sx, bk = HA.frame(); co, n = K["co"], K["n"]; at = HA.along(co); x = (co - b) @ sx * joints.SCALE; up = ss((n @ bk - .15) / .5); W = HA.rest()["W"]; first = sum(W[:, HA.IX["LeftHand%s1" % f]] for f in HA.FINGERS); second = sum(W[:, HA.IX["LeftHand%s%d" % (f, k)]] for f in FINGERS for k in (2, 3)); q = up * (1 - K["palm"]) * (ss((.075 - at) / .05) * (.25 + .75 * ss((.012 - x) / .03)) * .55 + .45 * ss((-at + .01) / .05) + .8 * np.clip(first * 1.4 - .4, 0, 1) * ss((at - .098) / .008)) * (1 - np.clip(second * 2, 0, 1))
    area = np.bincount(t.ravel(), np.repeat(np.linalg.norm(np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]), axis=1), 3), len(co)); q = q * area; i = r.choice(len(co), N, p=q / q.sum()); p = co[i] + r.normal(0, .0004, (N, 3)); d = unit(unit(ax) * r.uniform(.5, 1, (N, 1)) - sx * r.uniform(.45, .75, (N, 1)) + r.normal(0, .09, (N, 3))); L = r.uniform(.0040, .0085, N)[:, None] / joints.SCALE; Q = [p]; turn = r.normal(0, .35, (N, 1))
    for k in range(6): d = unit(d - (d * n[i]).sum(1, keepdims=True) * n[i] + turn * .12 * np.cross(n[i], d)); p = p + d * L / 6; j, w, _ = B.closest(p); p = np.einsum("nk,nkj->nj", w, co[t[j]]); Q.append(p)
    j, w, _ = B.closest(np.concatenate(Q)); u = np.einsum("nk,nkj->nj", w, uv[j]).reshape(7, N, 2).transpose(1, 0, 2); px = np.stack([u[..., 0] * R - .5, (1 - u[..., 1]) * R - .5], -1); ok = (np.linalg.norm(np.diff(px, axis=1), axis=2) < R * .01).all(1); XY = np.round(px * 16).astype(np.int32); o = np.zeros((R, R), np.float32)
    for m, a in ((7, .10), (5, .10), (3, .10)): im = np.zeros((R, R), np.uint8); cv2.polylines(im, list(XY[ok, :m]), False, 255, 1, cv2.LINE_AA, 4); o = o + (1 - o) * im.astype(np.float32) * (a / 255) * min(1., R / 4096 + .25)
    return o

# ---------------------------------------------------------------- layout, painting, saving
def unwrap():
    """the base body's own unwrap of the hand and wrist, packed anew: triangles of the sculpt that are kept, their island, uv per corner for the left and the right hand"""
    d = np.load(HERE + "/cache/base_L3.npz"); h = np.load(HERE + "/cache/hand_hi.npz"); st = d["start"]; T = tris_of(d); C = np.concatenate([np.stack([st, st + 1, st + 2], 1), np.stack([st, st + 2, st + 3], 1)]); g = np.full(len(d["co"]), -1); g[h["idx"]] = np.arange(len(h["idx"])); m = (g[T] >= 0).all(1); t = g[T[m]]; U = d["uv"].astype(float)[C[m]]; at = HA.along(h["co"]); m = at[t].max(1) > CUT; t, U = t[m].astype(np.int32), U[m]
    q = np.round(U.reshape(-1, 2) * 1e5).astype(np.int64); u, inv = np.unique(q[:, 0] * 10 ** 7 + q[:, 1], return_inverse=True); inv = inv.reshape(-1, 3); isl = sp.csgraph.connected_components(sp.csr_matrix((np.ones(2 * len(inv)), (np.r_[inv[:, 0], inv[:, 1]], np.r_[inv[:, 1], inv[:, 2]])), (len(u),) * 2), False)[1][inv[:, 0]]; n = isl.max() + 1; UU = (U, U * (-1, 1)); f = HERE + "/cache/hand_atlas.npz"; key = np.array([len(t), n, CUT])
    if not (os.path.exists(f) and np.array_equal(np.load(f)["key"], key)):
        import importlib.util; w, sys.dont_write_bytecode = sys.dont_write_bytecode, True; s = importlib.util.spec_from_file_location("pack", HERE + "/../drifter/pack.py"); pk = importlib.util.module_from_spec(s); s.loader.exec_module(pk); sys.dont_write_bytecode = w; s, M, fill = pk.pack([X[isl == i] for X in UU for i in range(n)], G=512); print("  %d islands, %.0f %% of the square used" % (2 * n, 100 * fill)); np.savez(f, M=M, key=key)
    M = np.load(f)["M"]; return t, isl, [np.einsum("tij,tcj->tci", M[isl + k * n][:, :, :2], X) + M[isl + k * n][:, None, :, 2] for k, X in enumerate(UU)]
def paint(R):
    t0 = time.time(); say = lambda *a: print("  %5.1fs" % (time.time() - t0), *a, flush=True); K = known(); t, isl, UV = unwrap(); import tailor; PA = tailor.pose(); PS = stance.pose(); F = np.stack([K[k] for k in ("sd", "end", "up", "H", "c1", "c2", "vein", "palm", "ao")], 1); part = {k: [] for k in ("co", "stand", "nrm", "nrm_stand", "uv", "tris")}; at = 0; C, ts = (np.zeros((R, R, 3), np.float32) for _ in range(2)); Ro, Ao = (np.zeros((R, R), np.float32) for _ in range(2)); full = np.zeros((R, R), bool)
    for uv, side in zip(UV, (1, -1)):
        q = np.round(uv.reshape(-1, 2) * 1e6).astype(np.int64); _, first, inv = np.unique(np.c_[t.ravel(), q], axis=0, return_index=True, return_inverse=True); T = inv.reshape(-1, 3).astype(np.int32); own = t.ravel()[first]; vu = uv.reshape(-1, 2)[first]; T_ = T if side > 0 else T[:, [0, 2, 1]]          # points are split where the unwrap is cut
        for P, a, b in ((PA, "co", "nrm"), (PS, "stand", "nrm_stand")): x, tt = HA.posed(P, side); part[a].append(x[own]); part[b].append(kit.vertex_normals(x, tt)[own])
        part["uv"].append(vu); part["tris"].append(T_ + at); at += len(own); x, n = K["co"][own] * (side, 1, 1), K["n"][own] * (side, 1, 1); Tn, sg = tangents(x, T_, vu, n); img, tid = kit.raster(vu[T_], np.concatenate([x, n, Tn, sg[:, None], F[own]], 1)[T_], R, R); cov = tid >= 0; P, N, Tx = img[..., :3], unit(img[..., 3:6]), img[..., 6:9]; sg = np.sign(img[..., 9])
        a3 = np.linalg.norm(np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]), axis=1).sum(); a2 = np.abs(np.linalg.det(np.stack([vu[T[:, 1]] - vu[T[:, 0]], vu[T[:, 2]] - vu[T[:, 0]]], 1))).sum(); mm = np.sqrt(a3 / a2) / R; say("raster, %.0f %% covered, %.3f mm a texel" % (100 * cov.mean(), mm * 1e3)); p, nn, k = P[cov].astype(float) * (side, 1, 1), N[cov].astype(float) * (side, 1, 1), img[..., 10:][cov].astype(float); h, ro = np.empty(len(p)), np.empty(len(p)); c = np.empty((len(p), 3))
        for i in range(0, len(p), 1000000): j = slice(i, i + 1000000); s = Spot(p[j], nn[j], k[j]); h[j] = relief(s, mm); c[j], ro[j] = colour(s, h[j], side)
        hr = hairs(K, kit.BVH(K["co"], t), uv, t, side, R)[cov]; c = c + ((.095, .055, .032) - c) * hr[:, None]; h = h + .00003 * hr; hh = np.zeros((R, R), np.float32); hh[cov] = h; Px, Py = dpix(P, cov); hx, hy = dpix(hh, cov); a, b = np.cross(Py, N), np.cross(N, Px); det = (Px * a).sum(-1); det = np.where(np.abs(det) < 1e-14, 1e-14, det); g = (hx[..., None] * a + hy[..., None] * b) / det[..., None]; l = np.linalg.norm(g, axis=-1, keepdims=True); Nw = unit(N - g * np.minimum(1, 1.2 / np.maximum(l, 1e-9))); Tx = unit(Tx - (Tx * N).sum(-1, keepdims=True) * N); Bt = np.cross(N, Tx) * sg[..., None]
        m = cov & ~full; ts[m] = np.stack([(Nw * Tx).sum(-1), (Nw * Bt).sum(-1), (Nw * N).sum(-1)], -1)[m]; C[cov] = c; Ro[cov] = ro; Ao[cov] = k[:, 8]; full |= cov; say("painted")
    np.savez(OUT + "/hands_skin.npz", tris=np.concatenate(part.pop("tris")).astype(np.int32), kind="skin", tex="Hands_Skin", **{k: np.concatenate(v).astype(np.float32) for k, v in part.items()}); C, ts, Ro, Ao = spread(full, C, ts, Ro, Ao); save("Hands_Skin", C, ts, 0 * Ro, Ao, 1 - Ro); say("saved", at, "points")
if __name__ == "__main__": paint(int(sys.argv[1]) if len(sys.argv) > 1 else 4096)
