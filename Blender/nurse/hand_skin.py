"""Her hands as a finished part: texture layout, fine creases, colour, nails and dirt. hands.py has to have run before (and head_skin.py has to exist: the bare skin and the dirt are the ones of her face).
    python hand_skin.py [resolution, 4096]     writes cache/final/hands_skin.npz and ../textures/nurse/Hands_Skin_*.png (HEAD_TEX, HEAD_OUT = other folders for trials)
Everything is placed by position on the unit-scale rest hand. Both hands have their own area on the texture and their own colour patches and dirt."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np, cv2, scipy.sparse as sp
from scipy.spatial import cKDTree
import hands as HA, kit, joints
from joints import L as J
from body import HERE, tris_of
from sculpt import ss
from tailor import inside
from head_skin import TEX, OUT, noise3, fbm, unit, mix, lay, org, tone, grain, film, soil, skin_net, dpix, spread, save, tangents
CUT = -.085; FINGERS = HA.FINGERS + ("Thumb",)          # where the arm ends inside the sleeve, metres from the wrist
NAIL = np.array([.35, -.55, .55])          # which way the thumb's nail looks in the rest pose

# ---------------------------------------------------------------- what is known about every point of the sculpt
def outline(q, m=120):
    """rounded nail shape: centre, half width, half length, squareness, tilt, how much it narrows towards the root"""
    x0, y0, a, b, e, r, k = q; t = np.linspace(0, 2 * np.pi, m, endpoint=False); c, s = np.cos(t), np.sin(t); x = a * np.sign(c) * np.abs(c) ** (2 / e); y = b * np.sign(s) * np.abs(s) ** (2 / e); x = x * (1 + k * y / b); return np.c_[x0 + x * np.cos(r) - y * np.sin(r), y0 + x * np.sin(r) + y * np.cos(r)]
def nails(co, t, n, H):
    """finds each nail by fitting a nail-shaped outline to the crease that surrounds it: distance from its edge (+ inside), metres to its free end, and how far the skin there faces the way the nail does"""
    from scipy.optimize import minimize
    from scipy.interpolate import LinearNDInterpolator
    bk = HA.frame()[3]; B = kit.BVH(co, t); sd = np.full(len(co), -.02); end = np.full(len(co), .02); up = np.full(len(co), -1.)
    for nm in FINGERS:
        q = [np.array(p) for p in J[nm]]; ax = unit(q[-1] - q[-2]); dd = bk if nm != "Thumb" else NAIL; dd = unit(dd - (dd @ ax) * ax); o = q[-1] - ax * .0045; _, _, s = B.rays([o + dd * .03], [-dd]); c = o + dd * (.03 - s[0]); side = np.cross(ax, dd); by = np.linalg.norm(co - c, axis=1) < .013; up[by] = n[by] @ dd; near = by & (up > -.10); P = np.c_[(co - c) @ side, (co - c) @ ax]; F = LinearNDInterpolator(P[near], np.clip(H[near], -350, 60), 60.); big = dict(Thumb=1.22, Pinky=.86).get(nm, 1.); x0 = np.array([0, 0, .0046 * big, .0060 * big, 2.7, 0, .08]); w = np.array([.004, .004, .0018, .0022, 1.2, .30, .15]); best = None; cost = lambda z: F(outline(z)).mean() + 25 * (((z - x0) / w) ** 2).sum()
        for dx in (-.0015, 0, .0015):
            for dy in (-.002, 0, .002): z = x0 + (dx, dy, 0, 0, 0, 0, 0); r = minimize(cost, z, method="Nelder-Mead", options=dict(maxiter=500, initial_simplex=np.vstack([z] + [z + np.eye(7)[k] * w[k] * .4 for k in range(7)]))); best = r if best is None or r.fun < best.fun else best
        O = outline(best.x, 400); i = np.nonzero(near)[0]; d = cKDTree(O).query(P[i])[0]; d = np.where(inside(O, P[i]), d, -d); k = d > sd[i]; i, d = i[k], d[k]; sd[i] = d; end[i] = O[:, 1].max() - P[i, 1]; print("  nail %-6s crease %4.0f, %.1f x %.1f mm" % (nm, F(outline(best.x)).mean(), 985 * np.ptp(O[:, 1]), 985 * np.ptp(O[:, 0])))
    return sd, end, up
def known():
    """per point of the sculpt: nail, curvature, how deep it lies in a fold (mm), inside of the hand, veins, light"""
    h = np.load(HERE + "/cache/hand_hi.npz"); co, t = h["co"], h["tris"]
    n = kit.vertex_normals(co, t); e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); c = ((n[e[:, 1]] - n[e[:, 0]]) * (co[e[:, 1]] - co[e[:, 0]])).sum(1) / ((co[e[:, 0]] - co[e[:, 1]]) ** 2).sum(1); deg = np.maximum(np.bincount(e.ravel(), minlength=len(co)), 1); H = np.bincount(e.ravel(), np.repeat(c, 2), len(co)) / deg
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(co),) * 2); A = sp.diags(1 / deg) @ (A + A.T); q = co.copy(); C = []; k = 0
    for m in (6, 40):
        for _ in range(m - k): q += .6 * (A @ q - q)
        k = m; d = ((q - co) * n).sum(1) * 1e3
        for _ in range(4): d = .5 * d + .5 * (A @ d)          # a crease is hardly wider than one face of the sculpt: without this its dirt shows as a string of beads
        C.append(d)
    s = np.load(HA.STEPS); g = np.full(s["idx"].max() + 1, -1); g[s["idx"]] = np.arange(len(s["idx"])); v = np.linalg.norm(s["veins"] - s["knuckles"], axis=1)[g[h["idx"]]]; sd, end, up = nails(co, t, n, H); bk = HA.frame()[3]
    return dict(co=co, t=t, n=n, sd=sd, end=end, up=up, H=H, c1=C[0], c2=C[1], vein=v / v.max(), palm=ss((.10 - n @ bk) / .5) * ss((.888 - co[:, 2]) / .02), ao=kit.BVH(co, t).ao(co, n, 96, .0016, .07).astype(float))
class Spot:
    """everything the painting needs to know about a set of points"""
    def __init__(s, p, n, K):
        s.p, s.n = p, n; s.sd, s.end, up, s.H, s.c1, s.c2, s.vein, s.palm, s.ao = K.T; s.top = ss((up + .06) / .20); s.nail = ss((s.sd + .0001) / .0005) * s.top; b, ax, sx, bk = HA.frame(); r = (p - b) * joints.SCALE * HA.SIZE; s.at, s.x = r @ ax, r @ sx; s.net = skin_net(p); s.tip = np.zeros(len(p)); s.kn = s.tip.copy(); s.row = s.tip.copy(); s.wr = s.tip.copy()          # fingertips; knuckles of the fingers; the four at their roots; and the loose skin on top of every joint, with how far along the finger
        for f in FINGERS:
            q = [np.array(a) for a in J[f]]; s.tip = np.maximum(s.tip, np.exp(-((p - q[3]) ** 2).sum(1) / .0125 ** 2)); d = bk if f != "Thumb" else NAIL
            for k, rr in ((1, .0088), (2, .0072)): a = unit(q[k + 1] - q[k - 1]); e = p - q[k]; u = e @ a; top = ss((unit(e - u[:, None] * a) @ unit(d - (d @ a) * a) + .1) / .8); g = np.exp(-(np.linalg.norm(e, axis=1) / rr / 1.35) ** 4); s.kn = np.maximum(s.kn, g * (.45 + .55 * top) * (1. if k == 1 else .75)); s.wr = np.maximum(s.wr, g * top * np.exp(-(u / (.0058 if k == 1 else .0036)) ** 2))
            if f != "Thumb": e = p - q[0]; u = unit(q[1] - q[0]); s.row = np.maximum(s.row, np.exp(-((e @ u - .001) / .0095) ** 2 - ((e @ np.cross(u, bk)) / .0078) ** 2) * ss(n @ bk * 1.5))

# ---------------------------------------------------------------- relief and colour
def across(p, k, seed):
    """broken fine lines that run across the fingers and the back of the hand: noise stretched sideways, bent by more noise"""
    _, ax, sx, bk = HA.frame(); q = np.c_[p @ ax * k + 1.5 * noise3(p * 240, seed), p @ sx * k * .24, p @ bk * k * .24]; return (1 - np.abs(noise3(q, seed + 1))) ** 5 * ss((noise3(p * 330, seed + 2) + .35) / .7)
def relief(s, mm):
    """height in metres on top of the sculpt; mm: size of a texel in metres"""
    p = s.p; f = lambda k, q: noise3(p * k, q); fine = .0002 / max(mm, .0002); skin = 1 - s.nail; w = np.clip(s.wr + .55 * s.row, 0, 1); h = -.000048 * s.net * fine * (1 - .4 * s.palm) - .000042 * (1 - np.abs(f(430, 23))) ** 3 * (1 - .5 * s.palm) - .000036 * (1 - np.abs(f(820, 24))) ** 3 * fine + .000040 * f(210, 15) + .000012 * f(2300, 13) * fine
    h -= w * (.000150 * across(p, 620, 131) + .000080 * across(p, 1150, 134) * fine) + .000034 * across(p, 420, 137) * (1 - s.palm); h += .000036 * w * np.maximum(f(620, 45), 0)          # loose, dry skin over the joints
    h *= skin; h -= .000170 * s.top * np.exp(-((s.sd + .0003) / .00035) ** 2); b, ax, sx, _ = HA.frame(); return h + .000008 * s.nail * noise3(np.c_[p @ sx * 1300, p @ np.cross(ax, sx) * 1300, p @ ax * 70], 27)
SMEAR = {1: [(.062, .018, .038, .0170, .30, 1.0), (.038, -.018, .026, .011, .2, .55)], -1: [(.076, -.004, .034, .0170, -.15, .90), (.030, .014, .024, .013, .3, .55)]}          # soot she picked up, per hand: along and across the back of it, half length, half width, slant, how thick
def colour(s, h, side):
    """linear base colour and roughness"""
    p = s.p; n = len(p); o = 60 * (side < 0); f = lambda k, q: noise3(p * k, q); b3 = fbm(p * 62, 3, 31 + o); back = 1 - s.palm; skin = 1 - s.nail; red = np.clip((.46 * s.kn + .40 * s.row) * (1 + .7 * b3) + .52 * s.tip + .20 * s.palm, 0, 1)
    c = tone(p, red, .30 * back * ss((.050 - s.at) / .05), o); c = mix(c, (.600, .360, .270), .42 * s.palm * (1 - .6 * s.tip)); c = c * (1 - .055 * s.net * back)[:, None]
    c = c * (1 - (ss(s.vein / .8) * back * (.55 + .45 * ss((f(90, 61) + .3) / .6)))[:, None] * np.array([.135, .060, .035])); fold = ss((s.c1 - .015 - .14 * np.maximum(s.c2, 0)) / .20) * skin * np.clip(.62 + .60 * fbm(p * 130, 3, 75 + o), .15, 1); c = c * (1 - fold[:, None] * np.array([.13, .20, .22]))          # veins shine through faintly; creases are redder and darker
    dry = ss((s.kn * .8 + s.row + .16 * back + .55 * fbm(p * 150, 4, 63 + o) - .52) / .6) * ss((f(700, 64) + .45) / .7) * skin; c = mix(c, (.640, .480, .390), .20 * dry); ro = .60 + .05 * dry - .05 * s.palm + .04 * fbm(p * 140, 2, 65)          # chapped from washing: thin whitish skin on what sticks out
    # nails: short, unpainted, paler than the skin, a light half moon, a narrow free edge
    b, ax, sx, _ = HA.frame(); nc = mix(np.tile([.520, .320, .250], (n, 1)), (.580, .440, .350), .32 * ss((s.end - .0086) / .0014)); free = ss((.0011 - s.end + .0003 * f(420, 66)) / .0005); nc = mix(nc, (.600, .500, .390), .75 * free) * (1 + .06 * noise3(np.c_[p @ sx * 900, p @ np.cross(ax, sx) * 900, p @ ax * 40], 53) + .05 * b3)[:, None]; c = c * skin[:, None] + nc * s.nail[:, None]; ro = ro * skin + (.44 + .05 * f(300, 101)) * s.nail
    # dirt: a thin coat, thicker in the palm, on the fingertips and between the fingers, dark in creases and round the nails, rubbed thin on what sticks out and where the cuff slides
    g = grain(p); tex = np.clip(.95 * s.net + .42 * g + .9 * fold - .25 * ss((h - .00001) / .00005) - .30, -1, 1); thick = .78 + .16 * s.palm + .30 * s.tip + .25 * ss((.90 - s.ao) / .35) + .12 * s.kn; fine = fbm(p * 440, 3, 78 + o); u_ = s.x + .30 * s.at; rub = .6 * noise3(np.c_[s.at * 26, u_ * 150 + .8 * noise3(p * 60, 141 + o), s.palm * 2], 142 + o) + .4 * noise3(np.c_[s.at * 50, u_ * 420 + 2 * noise3(p * 60, 141 + o), s.palm * 2 + 5], 143 + o); d = .10 + .80 * np.clip(film(p, o) * 1.05 + .30 * rub * back + .16 * fine, 0, 1) * np.clip(thick, 0, 1); heel = s.palm * np.exp(-((s.at - .022) / .022) ** 2) + .7 * s.palm * np.exp(-((s.at - .088) / .014) ** 2); d = lay(d, .78 * np.maximum(s.tip, heel) * np.clip(.55 + .9 * org(p, 90, 71 + o, 3) + .35 * fine, 0, 1)); d = d * (1 - .32 * ss((s.H - 60) / 180) * skin) * (1 - .45 * ss((.012 - s.at) / .03))
    w = np.clip(s.wr + .55 * s.row, 0, 1); net = .85 * across(p, 620, 131) + .60 * across(p, 1150, 134); d = lay(d, (.72 * fold + .32 * ss((s.c2 - .15) / .60) + .95 * w * net + .26 * w + .20 * s.kn + .34 * across(p, 420, 137) * back) * np.clip(.74 + .55 * fbm(p * 210, 3, 73 + o), 0, 1) * skin); d = lay(d, .50 * np.exp(-(np.minimum(s.sd, 0) / .0019) ** 2) * skin * s.top * np.clip(.75 + .8 * f(300, 77 + o), 0, 1)); d = d * (1 - .22 * s.nail); rim = np.exp(-((s.sd + .00025) / .00080) ** 2) * (.45 + .55 * ss((f(260, 58 + o) + .30) / .5)); under = np.exp(-((s.end + .0001) / .00065) ** 2) * ss((s.sd + .0008) / .0006) * (.55 + .45 * ss((f(330, 59 + o) + .3) / .5)); so = np.clip(.86 * rim + .95 * under + .40 * free * s.nail * ss((f(210, 76 + o) + .5) / .6), 0, .9) * s.top; so = lay(so, (.46 * w * net + .34 * fold + .34 * np.maximum(s.tip, .55 * heel) * np.clip(.55 + .8 * org(p, 120, 91 + o, 3) + .45 * fine, 0, 1)) * skin)
    for u, v, a, w, sl, m in SMEAR[side]:
        x, y = s.at - u, s.x - v; x, y = x + sl * y, y - sl * x; st = .6 * noise3(np.c_[x * 38, y * 230 + noise3(p * 60, 81), 0 * x], 82 + o) + .4 * noise3(np.c_[x * 70, y * 560, 0 * x], 83 + o); on = np.exp(-(x / a) ** 2 * 1.3 - (y / w) ** 2 * 1.3) * ss(s.n @ HA.frame()[3] * 2.2 - .2) * skin; so = lay(so, m * on * np.clip(.52 + .85 * st + .35 * org(p, 60, 84 + o, 4) + .30 * tex + .25 * fine, 0, 1))
    c, ro = soil(c, ro, d, so, tex); return np.clip(c * (.66 + .34 * np.clip(s.ao * 1.15, 0, 1))[:, None], .003, .9), np.clip(ro, .25, .95)

# ---------------------------------------------------------------- layout, painting, saving
def unwrap():
    """the base body's own unwrap of the hand and wrist, packed anew: triangles of the sculpt that are kept, their island, uv per corner for the left and the right hand"""
    d = np.load(HERE + "/cache/base_L3.npz"); h = np.load(HERE + "/cache/hand_hi.npz"); st = d["start"]; T = tris_of(d); C = np.concatenate([np.stack([st, st + 1, st + 2], 1), np.stack([st, st + 2, st + 3], 1)]); g = np.full(len(d["co"]), -1); g[h["idx"]] = np.arange(len(h["idx"])); m = (g[T] >= 0).all(1); t = g[T[m]]; U = d["uv"].astype(float)[C[m]]; at = HA.along(h["co"]); m = at[t].max(1) > CUT; t, U = t[m].astype(np.int32), U[m]
    q = np.round(U.reshape(-1, 2) * 1e5).astype(np.int64); u, inv = np.unique(q[:, 0] * 10 ** 7 + q[:, 1], return_inverse=True); inv = inv.reshape(-1, 3); isl = sp.csgraph.connected_components(sp.csr_matrix((np.ones(2 * len(inv)), (np.r_[inv[:, 0], inv[:, 1]], np.r_[inv[:, 1], inv[:, 2]])), (len(u),) * 2), False)[1][inv[:, 0]]; n = isl.max() + 1; UU = (U, U * (-1, 1)); f = HERE + "/cache/hand_atlas.npz"; key = np.array([len(t), n, CUT])
    if not (os.path.exists(f) and np.array_equal(np.load(f)["key"], key)):
        import importlib.util; w, sys.dont_write_bytecode = sys.dont_write_bytecode, True; s = importlib.util.spec_from_file_location("pack", HA.HIS + "/pack.py"); pk = importlib.util.module_from_spec(s); s.loader.exec_module(pk); sys.dont_write_bytecode = w; s, M, fill = pk.pack([X[isl == i] for X in UU for i in range(n)], G=512); print("  %d islands, %.0f %% of the square used" % (2 * n, 100 * fill)); np.savez(f, M=M, key=key)
    M = np.load(f)["M"]; return t, isl, [np.einsum("tij,tcj->tci", M[isl + k * n][:, :, :2], X) + M[isl + k * n][:, None, :, 2] for k, X in enumerate(UU)]
def paint(R):
    t0 = time.time(); say = lambda *a: print("  %5.1fs" % (time.time() - t0), *a, flush=True); K = known(); t, isl, UV = unwrap(); import tailor, stance; PA = tailor.pose(); PS = tailor.pose(**{k: tailor.rot(a, d) for k, (a, d) in dict(stance.turns(fingers=False), **HA.hand_turns()).items()}); F = np.stack([K[k] for k in ("sd", "end", "up", "H", "c1", "c2", "vein", "palm", "ao")], 1); part = {k: [] for k in ("co", "stand", "nrm", "nrm_stand", "uv", "tris")}; at = 0; C, ts = (np.zeros((R, R, 3), np.float32) for _ in range(2)); Ro, Ao = (np.zeros((R, R), np.float32) for _ in range(2)); full = np.zeros((R, R), bool)
    for uv, side in zip(UV, (1, -1)):
        q = np.round(uv.reshape(-1, 2) * 1e6).astype(np.int64); _, first, inv = np.unique(np.c_[t.ravel(), q], axis=0, return_index=True, return_inverse=True); T = inv.reshape(-1, 3).astype(np.int32); own = t.ravel()[first]; vu = uv.reshape(-1, 2)[first]; T_ = T if side > 0 else T[:, [0, 2, 1]]          # points are split where the unwrap is cut
        for P, a, b in ((PA, "co", "nrm"), (PS, "stand", "nrm_stand")): x, tt = HA.posed(P, side); part[a].append(x[own]); part[b].append(kit.vertex_normals(x, tt)[own])
        part["uv"].append(vu); part["tris"].append(T_ + at); at += len(own); x, n = K["co"][own] * (side, 1, 1), K["n"][own] * (side, 1, 1); Tn, sg = tangents(x, T_, vu, n); img, tid = kit.raster(vu[T_], np.concatenate([x, n, Tn, sg[:, None], F[own]], 1)[T_], R, R); cov = tid >= 0; P, N, Tx = img[..., :3], unit(img[..., 3:6]), img[..., 6:9]; sg = np.sign(img[..., 9])
        a3 = np.linalg.norm(np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]), axis=1).sum(); a2 = np.abs(np.linalg.det(np.stack([vu[T[:, 1]] - vu[T[:, 0]], vu[T[:, 2]] - vu[T[:, 0]]], 1))).sum(); mm = np.sqrt(a3 / a2) / R; say("raster, %.0f %% covered, %.3f mm a texel" % (100 * cov.mean(), mm * 1e3)); p, nn, k = P[cov].astype(float) * (side, 1, 1), N[cov].astype(float) * (side, 1, 1), img[..., 10:][cov].astype(float); h, ro = np.empty(len(p)), np.empty(len(p)); c = np.empty((len(p), 3))
        for i in range(0, len(p), 1000000): j = slice(i, i + 1000000); s = Spot(p[j], nn[j], k[j]); h[j] = relief(s, mm); c[j], ro[j] = colour(s, h[j], side)
        hh = np.zeros((R, R), np.float32); hh[cov] = h; Px, Py = dpix(P, cov); hx, hy = dpix(hh, cov); a, b = np.cross(Py, N), np.cross(N, Px); det = (Px * a).sum(-1); det = np.where(np.abs(det) < 1e-14, 1e-14, det); g = (hx[..., None] * a + hy[..., None] * b) / det[..., None]; l = np.linalg.norm(g, axis=-1, keepdims=True); Nw = unit(N - g * np.minimum(1, 1.2 / np.maximum(l, 1e-9))); Tx = unit(Tx - (Tx * N).sum(-1, keepdims=True) * N); Bt = np.cross(N, Tx) * sg[..., None]
        m = cov & ~full; ts[m] = np.stack([(Nw * Tx).sum(-1), (Nw * Bt).sum(-1), (Nw * N).sum(-1)], -1)[m]; C[cov] = c; Ro[cov] = ro; Ao[cov] = k[:, 8]; full |= cov; say("painted")
    np.savez(OUT + "/hands_skin.npz", tris=np.concatenate(part.pop("tris")).astype(np.int32), kind="skin", tex="Hands_Skin", **{k: np.concatenate(v).astype(np.float32) for k, v in part.items()}); C, ts, Ro, Ao = spread(full, C, ts, Ro, Ao); save("Hands_Skin", C, ts, 0 * Ro, Ao, 1 - Ro); say("saved", at, "points")
if __name__ == "__main__": paint(int(sys.argv[1]) if len(sys.argv) > 1 else 4096)
