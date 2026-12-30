"""The robe and the loincloth as real cloth. python robesim.py [clip ...] [--mesh] [--sheet]
For every clip the finished cloth is simulated against his moving legs and hips (kit/robe.cpp) and the bones of the robe are fitted to the result.
Writes cache/hang/<clip>.npz: M (F, bones, 3, 3), H (F, bones, 3) for the bones in `ids`, V the simulated points. rigbones.world(m, hang=robesim.Baked()) puts it into a clip.
He really walks through the still air at the speed of the clip; loops run until they repeat."""
import os, sys, time, json, ctypes as C
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import body, kit, motion, rigbones as R
HERE = R.HERE; K_ = R.C_; OUT = K_ + "hang/"; os.makedirs(OUT, exist_ok=True); FPS = motion.FPS; unit = R.unit; NX, NB, P_ = R.NX, R.NB, R.P_
class Params(C.Structure): _fields_ = [(n, C.c_double) for n in ("dt", "gravity", "damping", "thickness", "friction", "max_push", "max_speed", "air", "floor_z", "hold_damp")] + [("substeps", C.c_int), ("frames", C.c_int)]
_d = C.CDLL(HERE + "/kit/robe.dll"); D, I, F_, U = (C.POINTER(t) for t in (C.c_double, C.c_int, C.c_float, C.c_ubyte)); pt = lambda a, t: a.ctypes.data_as(t)
SET = dict(rho=.85, stretch=1000., shear=70., bend=2.6e-4, gravity=9.81, damping=.8, thickness=.010, friction=.25, max_push=.004, max_speed=16., air=.32, floor_z=.02, hold_damp=3., substeps=45)
ARMS = True          # the forearms push the robe aside; --noarms leaves them out: the room the robe would take if they were not there
LOWER = 48          # frames he takes to lower his arms before a clip counts
THIGH = .026          # the thighs count as this much thicker: the bones lay the cloth on them only roughly
CALM = .65
RUNS = {"jump": ("chase", 14), "carry_jump": ("carry_run", None), "grab": "still", "put_down": ("carry_idle", 0), "flash_hit": ("idle", 0)}          # what a one-shot clip follows on

# ---------------------------------------------------------------- the cloth
def build():
    """a lighter copy of the finished cloth, with weights: pins = share that belongs to the body"""
    import game; out = {}
    for name, target, weigh in (("robe", 15000, game.robe_weights), ("loin", 4500, game.loin_weights)):
        d = np.load(K_ + "cloth_%s.npz" % name); x = d["co"].astype(float); W0 = game.twist_arm(x, game.wide(d["W"].astype(float))); W = game.smooth_w(weigh(x, W0, d["tris"]), d["tris"], len(x), 6); o = game.slim(x, d["wid"].astype(np.int32), d["uv"], d["ptri"], target, cap=.075, seam=.05, flat=3e-5); p, inv = np.unique(d["wid"][o], return_inverse=True); out.update({name + "_x": x[p], name + "_t": inv.reshape(-1, 3).astype(np.int32), name + "_W": W[p], name + "_B": W0[p]}); print("  %s: %d points, %d triangles" % (name, len(p), len(o)), flush=True)
    np.savez(K_ + "robesim_mesh.npz", **out)

class Cloth:
    def __init__(s):
        d = np.load(K_ + "robesim_mesh.npz"); n0 = len(d["robe_x"]); s.x = np.concatenate([d["robe_x"], d["loin_x"]]); s.t = np.concatenate([d["robe_t"], d["loin_t"] + n0]).astype(np.int32); s.W = np.concatenate([d["robe_W"], d["loin_W"]]); s.B = np.concatenate([d["robe_B"], d["loin_B"]]); s.n0 = n0; n = len(s.x)
        s.ids = np.array([i for i, b in enumerate(R.NAMES) if b.startswith(("Robe", "Loin")) and not b.endswith("_end")]); s.free = s.W[:, s.ids].sum(1)          # share of the hanging bones
        a, b, c = (s.x[s.t[:, k]] for k in range(3)); e1, e2 = b - a, c - a; u = unit(e1); w = unit(np.cross(e1, e2)); v = np.cross(w, u); Q = np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1), np.stack([(e1 * v).sum(1), (e2 * v).sum(1)], 1)], 1); s.dm = kit.f64(np.linalg.inv(Q).reshape(-1, 4)); s.area = kit.f64(np.linalg.norm(np.cross(e1, e2), axis=1) / 2); s.dminv = s.dm
        s.quads = kit.bend_quads(s.t); s.rest = kit.f64(kit.bend_angles(s.quads, s.x)); l = np.linalg.norm(s.x[s.quads[:, 0]] - s.x[s.quads[:, 1]], axis=1); ar = np.bincount(s.t.ravel(), np.repeat(s.area, 3), n) / 3; s.kb = kit.f64(np.full(len(s.quads), 6.9 * SET["bend"])); s.w = 1 / np.maximum(ar * SET["rho"], 1e-6)
        s.pin = np.nonzero(s.free < .97)[0].astype(np.int32); f = s.free[s.pin]; s.hard = f < .12; s.pk = kit.f64(np.where(s.hard, 0, 400. * (1 - f) ** 3)); s.w[s.pin[s.hard]] = 0; s.PB = s.B[s.pin]
        e = np.concatenate([s.t[:, [0, 1]], s.t[:, [1, 2]], s.t[:, [2, 0]]]); g = coo_matrix((np.linalg.norm(s.x[e[:, 0]] - s.x[e[:, 1]], axis=1), (e[:, 0], e[:, 1])), (n, n)).tocsr(); src = s.pin[s.hard]; dist, _, near = dijkstra(g, directed=False, indices=src, min_only=True, return_predecessors=True); ok = np.isfinite(dist) & (s.w > 0); s.tether = np.stack([near[ok], np.nonzero(ok)[0]], 1).astype(np.int32); s.tl = kit.f64(dist[ok] * 1.02)
        s.lone = np.nonzero(~np.isfinite(dist))[0]; s.capsules()
    def capsules(s):
        s.arm = {"Left": [], "Right": []}          # stations of the arms
        """(no hands: they catch the hem and throw it up) round limbs measured on his body: for every bone a few stations, each with the middle and the size of the flesh there; between two stations a tapered capsule"""
        import assemble; co, t, W = assemble.flesh(); x = body.bind().skin(co, W.astype(float))[::5]; W = W[::5].astype(float); IX = R.IX; BH = R.BH; st = []; pr = []; rad = []
        def station(c, r, w): st.append((c, w)); rad.append(r + (THIGH if .62 < c[2] < 1.55 and np.asarray(w)[[IX["LeftUpLeg"], IX["RightUpLeg"]]].sum() > .3 else 0)); return len(st) - 1
        for sd in ("Left", "Right"):
            g = 1 if sd == "Left" else -1; last = None; leg = W[:, [IX[sd + b] for b in ("UpLeg", "Leg", "Foot", "ToeBase")]].sum(1) > .5; m0 = leg | ((x[:, 0] * g > 0) & (x[:, 2] < 1.75) & (x[:, 2] > 1.3) & (np.abs(x[:, 0]) < .42) & (W[:, [IX[b] for b in ("Hips", "Spine", "Spine1")]].sum(1) > .5))
            for z in (1.72, 1.60, 1.48, 1.36, 1.22, 1.05, .88, .76, .64, .50, .34, .18):
                m = m0 & (np.abs(x[:, 2] - z) < .03)
                if m.sum() < 8: continue
                q = x[m][:, :2]; c = (np.percentile(q, 3, 0) + np.percentile(q, 97, 0)) / 2; r = np.percentile(np.linalg.norm(q - c, axis=1), 90); w = W[m].mean(0)
                if z > 1.3:          # hips and belly: a deep oval, so two circles behind each other
                    dy = np.ptp(np.percentile(q[:, 1], [4, 96])) / 2; r = min(r, np.ptp(np.percentile(q[:, 0], [4, 96])) / 2 * 1.05, dy); off = max(dy - r, 0); a = [station(np.array([c[0], c[1] + k * off, z]), r, w) for k in (-1, 1)]
                else: a = [station(np.array([c[0], c[1], z]), r, w)]
                if last is not None: pr += [(u, v) for u, v in (zip(last, a) if len(a) == len(last) else [(u, a[0]) for u in last])]
                last = a
            f, tb = BH[IX[sd + "Foot"]], BH[IX[sd + "ToeBase"]]; w = np.eye(52); a = station(f + (0, .04, -.03), .075, w[IX[sd + "Foot"]]); b = station(tb + (0, 0, .015), .062, w[IX[sd + "Foot"]]); pr += [(last[0], a), (a, b)]
            # the arm from above the elbow to the wrist iron: it hangs against his flank and pushes the robe in
            e, h, up = BH[IX[sd + "ForeArm"]], BH[IX[sd + "Hand"]], BH[IX[sd + "Arm"]]; aw = W[:, [IX[sd + b] for b in ("Arm", "ForeArm", "Hand")]].sum(1) > .6; last = None
            for o, d, us in () if not ARMS else ((up, e, (.62, .85)), (e, h, (.05, .28, .52, .74, .92))):
                for u in us:
                    c = o + (d - o) * u; ax = unit(d - o); q = (x - c) @ ax; m = aw & (np.abs(q) < .03) & (np.linalg.norm(x - c, axis=1) < .20)
                    if m.sum() < 8: continue
                    r = np.percentile(np.linalg.norm(x[m] - c - q[m, None] * ax, axis=1), 85) + (.012 if o is e and u > .4 else .004); w = np.zeros(52); w[IX[sd + ("Arm" if o is up else "ForeArm")]] = 1; a = station(c, r, w); s.arm[sd].append(a)
                    if last is not None: pr.append((last, a))
                    last = a
        s.sc = np.array([c for c, _ in st]); s.sw = np.array([w / w.sum() for _, w in st]); s.pr = np.array(pr); s.cr = kit.f64(np.array(rad)[s.pr]); s.mask = np.ones((len(s.x), len(pr)), np.uint8)
        # what lies closer to the body than the round limb when he was dressed may stay there
        a, b = s.sc[s.pr[:, 0]], s.sc[s.pr[:, 1]]; ab = b - a; s.short = []
        for k in range(len(pr)): u = np.clip((s.x - a[k]) @ ab[k] / (ab[k] @ ab[k]), 0, 1); r = s.cr[k, 0] + (s.cr[k, 1] - s.cr[k, 0]) * u; s.short.append(r + SET["thickness"] - np.linalg.norm(s.x - a[k] - u[:, None] * ab[k], axis=1))
        s.short = np.array(s.short)

def pose(x, W, M, H):
    """points with weights over the 52 body bones (or all), every frame"""
    n = W.shape[1]; t = H[:, :n] - np.einsum("fbij,bj->fbi", M[:, :n], R.HEADS[:n]); return np.einsum("vb,fbij,vj->fvi", W, M[:, :n], x, optimize=True) + np.einsum("vb,fbi->fvi", W, t)

def travel(m):
    """how far he has come at every frame, metres"""
    v = np.full(m.F, m.speed)
    if m.name.endswith("jump"): v = np.where(np.arange(m.F) + .5 < m.notes["lands"] * FPS, m.notes["takeoff_floor_speed"], m.notes["landing_floor_speed"])
    return np.r_[0, np.cumsum(v[:-1])] / FPS, v

# ---------------------------------------------------------------- the simulation
def simulate(c, m, start=None, seconds=4.5, **over):
    """-> V (F, n, 3) in his own frame, the state at the end"""
    S = dict(SET, **over); M, H = R.world(m); T, sp = travel(m); F = m.F; B52 = c.B[:, :52]; pins = pose(c.x[c.pin], B52[c.pin], M, H); cap = pose(c.sc, c.sw, M, H); loops = max(3, int(np.ceil(seconds / m.T))) if m.loop else 0
    hz = c.short.max(0); go = lambda a: a * np.array([0, -1., 0]); seq = np.concatenate([np.arange(F)] * loops + [np.zeros(1, int)]) if m.loop else np.arange(F); per = m.speed * F / FPS; pos = np.concatenate([k * per + T for k in range(loops)] + [[loops * per]]) if m.loop else T
    if start is None: x = pose(c.x, c.W, M[:1], H[:1])[0]; x[c.pin] = np.where(c.hard[:, None], pins[0], x[c.pin]); v = np.tile(go(sp[0])[None], (len(x), 1))
    else: x, v = start[0].copy(), start[1].copy()
    pp = pins[seq] + go(pos[:, None])[:, None]; cc = cap[seq]
    if start is None and m.loop and ARMS:          # he is dressed with his arms held out and lowers them during the first round: an arm that starts inside the cloth would push it out on the wrong side
        k = min(LOWER, len(seq)); q = motion.Motion(m.D[seq[:k]], m.hips[seq[:k]]); a = 65 * (1 - motion.ss((np.arange(k) - 8) / (k - 9.))); [motion.arm_out(q, sd, a) for sd in ("Left", "Right")]; Mq, Hq = R.world(q); j = c.arm["Left"] + c.arm["Right"]; cc[:k, j] = pose(c.sc[j], c.sw[j], Mq, Hq)
    cc = cc + go(pos[:, None])[:, None]; ca, cb = kit.f64(cc[:, c.pr[:, 0]]), kit.f64(cc[:, c.pr[:, 1]]); n = len(x); nf = len(seq) - 1; out = np.empty((nf, n, 3), np.float32); x = kit.f64(x); v = kit.f64(v); pp = kit.f64(pp)
    P = Params(dt=1 / FPS, frames=nf, **{k: S[k] for k in ("gravity", "damping", "thickness", "friction", "max_push", "max_speed", "air", "floor_z", "hold_damp", "substeps")}); w = kit.f64(c.w)
    r = _d.robe_run(C.byref(P), n, pt(x, D), pt(v, D), pt(w, D), len(c.t), pt(c.t, I), pt(c.dminv, D), pt(c.area, D), C.c_double(S["stretch"]), C.c_double(S["stretch"]), C.c_double(S["shear"]), len(c.quads), pt(c.quads, I), pt(c.rest, D), pt(c.kb, D), len(c.tether), pt(c.tether, I), pt(c.tl, D), len(c.pin), pt(c.pin, I), pt(c.pk, D), pt(pp, D), len(c.pr), pt(ca, D), pt(cb, D), pt(c.cr, D), pt(c.mask, U), pt(out, F_))
    if r: raise RuntimeError("cloth blew up in " + m.name)
    own = out - go(pos[1:, None])[:, None].astype(np.float32); st = (x - go(pos[-1]), v)
    if not m.loop: first = pose(c.x, c.W, M[:1], H[:1]) if start is None else start[0][None]; return np.concatenate([first, own]), st
    a = own[-F - 1 + 0 - F:][:F + 1] if loops > 2 else None; last = own[-F - 1:]          # last = frames 0..F of the final round; a = the round before
    gap = np.linalg.norm(last[F] - last[0], axis=1); u = np.arange(F) / F; k = np.clip((u - .55) / .45, 0, 1); k = (k * k * (3 - 2 * k))[:, None, None]; V = last[:F] * (1 - k) + a[:F] * k          # towards the end it becomes the round before, whose end is this round's beginning
    return V.astype(float), (st[0], st[1], float(np.percentile(gap, 95)))

# ---------------------------------------------------------------- bones that follow the cloth
def calmed(V, hip, loop, times=2):
    """takes flutter faster than about 8 swings a second out of the cloth: at 30 keys a second it only looks like shaking"""
    U = V - hip
    for _ in range(times):
        a = np.roll(U, 1, 0) if loop else np.concatenate([U[:1], U[:-1]]); b = np.roll(U, -1, 0) if loop else np.concatenate([U[1:], U[-1:]]); N_ = .25 * a + .5 * U + .25 * b
        if not loop: N_[0], N_[-1] = U[0], U[-1]
        U = N_
    return U + hip

def fit(c, m, V, it=16, hold=.03, calm=.2, least=1.5):
    """rigid places of the robe's bones in every frame, so that the skinned cloth lies on the simulated one. Each bone is held a little to its parent (hold) and to its own place in the
    frames before and after (calm); bones that carry less cloth than `least` points are held as if they carried that much, or strip tips would jump about between frames"""
    M, H = R.world(m); S = c.ids; use = np.nonzero(c.free > .02)[0][::2]; x, W, V = c.x[use], c.W[use], calmed(V[:, use], H[:, NX[P_ + "Hips"]][:, None], m.loop); other = np.setdiff1d(np.arange(NB), S); t = H - np.einsum("fbij,bj->fbi", M, R.HEADS); base = np.einsum("vb,fbij,vj->fvi", W[:, other], M[:, other], x, optimize=True) + np.einsum("vb,fbi->fvi", W[:, other], t[:, other]); Y = V - base; w = W[:, S]; Rb, tb = M[:, S].copy(), t[:, S].copy(); q = np.einsum("fbij,vj->fbvi", Rb, x) + tb[:, :, None]; cur = np.einsum("vb,fbvi->fvi", w, q); err = []
    T_ = H[:, NX[P_ + "Hips"]][:, None]; par = {i: (list(S).index(R.PARENT[b]) if R.PARENT[b] in S else -1) for i, b in enumerate(S)}; box = np.array([(sx, sy, sz) for sx in (-.08, .08) for sy in (-.08, .08) for sz in (-.22, .02)])
    for _ in range(it):
        for b in range(len(S)):
            i = np.nonzero(w[:, b] > .01)[0]
            if not len(i): continue
            wb = w[i, b]; r = Y[:, i] - cur[:, i] + wb[None, :, None] * q[:, b, i]; X = x[i]; a = wb ** 2; G = R.HEADS[S[b]] + box; mass = max(a.sum(), least); k = mass * hold / len(box) * (1 if _ > 2 else 6); kt = mass * calm / len(box) if _ > 2 else 0.; p = par[b]
            Gy = np.einsum("fij,vj->fvi", Rb[:, p], G) + tb[:, p][:, None] if p >= 0 else np.einsum("fij,vj->fvi", M[:, NX[P_ + "Hips"]], G) + t[:, NX[P_ + "Hips"]][:, None]
            Go = np.einsum("fij,vj->fvi", Rb[:, b], G) + tb[:, b][:, None]; Go = Go - T_; Gt = (np.roll(Go, 1, 0) + np.roll(Go, -1, 0)) / 2 if m.loop else (np.concatenate([Go[:1], Go[:-1]]) + np.concatenate([Go[1:], Go[-1:]])) / 2; Gt = Gt + T_
            A = np.r_[a, np.full(len(box), k), np.full(len(box), kt)]; Xx = np.r_[X, G, G]; Yy = np.concatenate([r * wb[None, :, None] / a[None, :, None], Gy, Gt], 1); s = A.sum(); mx = A @ Xx / s; my = np.einsum("v,fvi->fi", A, Yy) / s; Q = np.einsum("v,fvi,vj->fij", A, Yy - my[:, None], Xx - mx); u, _s, vt = np.linalg.svd(Q); dg = np.sign(np.linalg.det(u @ vt)); u[:, :, 2] *= dg[:, None]; Rn = u @ vt; tn = my - Rn @ mx
            Rb[:, b], tb[:, b] = Rn, tn; new = np.einsum("fij,vj->fvi", Rn, x) + tn[:, None]; cur += w[:, b][None, :, None] * (new - q[:, b]); q[:, b] = new
        err.append(float(np.sqrt(((cur - Y) ** 2).sum(2).mean())))
    e = np.linalg.norm(cur - Y, axis=2); return Rb, tb + np.einsum("fbij,bj->fbi", Rb, R.HEADS[S]), dict(rms_mm=round(err[-1] * 1e3, 1), p95_mm=round(float(np.percentile(e, 95)) * 1e3, 1))

class Baked:
    """hang= for rigbones.world: the robe as simulated for this clip"""
    def __call__(s, M, H, m):
        still = m.name == "stance"; f = OUT + ("idle" if still else m.name) + ".npz"
        if not os.path.exists(f): return
        d = {k: np.load(f)[k] for k in ("M", "H", "ids")}
        if still: d["M"], d["H"] = np.repeat(d["M"][:1], m.F, 0), np.repeat(d["H"][:1], m.F, 0)
        assert len(d["M"]) == m.F, "%s: simulate it again" % m.name; M[:, d["ids"]] = d["M"]; H[:, d["ids"]] = d["H"]
        for i, n in enumerate(R.NAMES):
            if n.startswith(("Robe", "Loin")) and n.endswith("_end"): p = R.PARENT[i]; M[:, i] = M[:, p]; H[:, i] = H[:, p] + np.einsum("fij,j->fi", M[:, p], R.HEADS[i] - R.HEADS[p])

def run(name, c=None, sheet=False):
    c = c or Cloth(); t0 = time.time(); m = motion.load(name); start = None; q = RUNS.get(name, None)
    if q == "still": z = motion.hold(m, 0, 60, True); z.name = m.name; _, st = simulate(c, z, seconds=6.); start = st[:2]
    elif not m.loop and q:
        p = motion.load(q[0]); k = p.notes.get("start_chase_frame", m.notes.get("start_chase_frame", 0)) if q[1] is None else q[1]; k = m.notes.get("start_chase_frame", k); z = p.copy()
        if p.loop: z.D, z.hips = np.roll(p.D, -k, 0), np.roll(p.hips, -k, 0)
        _, st = simulate(c, z); start = st[:2]
    q = m.copy()          # he comes down three times as fast as anything falls, which would throw the robe over his head: the cloth feels a lower leap
    if m.name.endswith("jump"): q.hips = m.hips.copy(); q.hips[:, 2] -= CALM * np.maximum(m.hips[:, 2] - 1.45, 0)
    V, st = simulate(c, q, start); V = V + (m.hips - q.hips)[:, None]; t1 = time.time(); Mb, Hb, e = fit(c, m, V); acc = np.linalg.norm(np.diff(np.concatenate([V, V[:2]]) if m.loop else V, 2, axis=0), axis=2) * FPS ** 2
    np.savez(OUT + name + ".npz", M=Mb, H=Hb, ids=c.ids, V=V.astype(np.float32)); print("%-10s sim %.0fs fit %.0fs  bones on cloth %s  loop gap %s  acceleration p99 %.0f max %.0f" % (name, t1 - t0, time.time() - t1, e, "%.0f mm" % (st[2] * 1e3) if m.loop else "-", np.percentile(acc, 99), acc.max()), flush=True); return V

def land(name, after, c, frames=13, k=None):
    """The body ends a jump exactly in a frame of the clip that follows, the cloth does not: it would have to catch up within the short blend. Eases the simulated cloth over the last
    frames into the shape the next clip goes on with, and lays the bones on it again. Needs both clips simulated"""
    f, g = OUT + name + ".npz", OUT + after + ".npz"; d, m, n = dict(np.load(f)), motion.load(name), motion.load(after); hip = lambda q: R.world(q)[1][:, NX[P_ + "Hips"]][:, None]; raw = d.get("V0", d["V"]).astype(float); V = raw - hip(m); N = np.load(g)["V"].astype(float) - hip(n)
    k = int(m.notes["end_%s_frame" % after]) if k is None else k; i = np.arange(m.F - frames, m.F); s = (np.arange(1, frames + 1) / frames)[:, None, None]; s = s * s * (3 - 2 * s); gap = np.linalg.norm(V[-1] - N[k], axis=1).mean(); V[i] = V[i] * (1 - s) + N[(k - (m.F - 1 - i)) % n.F] * s; V = V + hip(m)
    M, H, e = fit(c, m, V); np.savez(f, M=M, H=H, ids=d["ids"], V=V.astype(np.float32), V0=raw.astype(np.float32)); print("%-10s lands in %s: cloth was off by %.0f mm on average, now 0  bones on cloth %s" % (name, after, gap * 1e3, e), flush=True)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if "--land" in sys.argv:
        c = Cloth(); land("jump", "chase", c, 9); land("carry_jump", "carry_run", c, 9); land("flash_hit", "stagger", c, k=0); sys.exit()
    ARMS = "--noarms" not in sys.argv
    if "--mesh" in sys.argv or not os.path.exists(K_ + "robesim_mesh.npz"): build()
    c = Cloth(); print("  %d points, %d held, %d loose pieces' points, %d limbs, %.1f kg, inside a limb when dressed: %.0f mm" % (len(c.x), len(c.pin), len(c.lone), len(c.pr), (1 / c.w[c.w > 0]).sum(), c.short[:, c.free > .5].max() * 1e3), flush=True)
    for n in a or ("idle", "patrol", "chase", "jump", "grab", "carry_idle", "carry_run", "carry_jump", "put_down", "flash_hit", "stagger", "search"): run(n, c)
