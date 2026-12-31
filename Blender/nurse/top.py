"""Scrub top: boxy V-neck of thin cloth with wide short sleeves and side vents. Sewn and worn in in the A-pose over the trousers, then brought into her standing pose by simulation.
python top.py [sew] [wear] [fine] [stand]   one step after the other (each under a minute or so); without a name: all four. The state between two steps lies in cache/top_state_*.pkl.
Result: cache/top.npz = tailor.Drape.save + stand + the outlines of the painted pockets (patch_chest, patch_low_l, patch_low_r: closed polygons in the coordinates of the piece "front", metres).
Edges for the painter: front.neck_l, front.neck_r, back.neck carry the 2.5 cm facing (stiffened), front/back.hem, *.vent_l, *.vent_r and sleeve_*.hem the hems."""
import os, pickle, subprocess, sys
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0": sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))          # tailor.py seeds the puckers with hash()
from tailor import *
import stance

SCRUB = dict(rho=.20, ku=3200, kv=3200, ks=90, B=2.0e-5)
L, W, VA, TIP, NK = .627, .245, .375, (.208, .575), .086         # length to the neck point, half chest, underarm height, shoulder tip, half neck
FRONT, BACK = (.252, .177, .204), (.238, .208, .270)                  # half widths at bust, waist and hem: the front takes in below the bust what a dart would, or it stands out like a bell
DROP = .032                                                       # the front is longer in the middle, for the way over the chest
V, VENT = .370, .080                                              # point of the V, side vent
SL, SA, SW, SH = .222, .118, .156, .134                           # sleeve length, underarm height, half bicep, half hem
PATCH = dict(patch_chest=[(.036, .296), (.144, .296), (.144, .410), (.036, .410)], patch_low_l=[(.066, .036), (.226, .036), (.226, .206), (.066, .206)], patch_low_r=[(-.226, .036), (-.066, .036), (-.066, .206), (-.226, .206)])
BOX = dict(h=.0065, rc=.006, lo=[-.64, -.40, .80], hi=[.64, .32, 1.72])

def m(p): return p[::-1] * (-1, 1)
def torso_pattern():
    sh = line(TIP, (NK, L)); arm = lambda w: spline((w, VA), (.226, VA + .022), (.210, VA + .066), (.202, VA + .130), TIP)
    side = lambda w, k, h: spline((h - .002, VENT), (k + .007, .150), (k, .215), (k + .012, .285), (w, VA)); vent = lambda h: line((h, 0), (h - .002, VENT))
    nf = spline((NK, L), (.073, L - .055), (.044, L - .160), (0, V)); nb = spline((NK, L), (.060, L - .016), (0, L - .022), (-.060, L - .016), (-NK, L)); hf = FRONT[2]
    F = Piece("front", [("hem", spline((-hf, 0), (-hf * .5, -DROP * .8), (0, -DROP), (hf * .5, -DROP * .8), (hf, 0))), ("vent_l", vent(hf)), ("side_l", side(*FRONT)), ("arm_l", arm(FRONT[0])), ("sh_l", sh), ("neck_l", nf), ("neck_r", m(nf)), ("sh_r", m(sh)), ("arm_r", m(arm(FRONT[0]))), ("side_r", m(side(*FRONT))), ("vent_r", m(vent(hf)))], SCRUB); hb = BACK[2]
    B = Piece("back", [("hem", line((-hb, 0), (hb, 0))), ("vent_r", vent(hb)), ("side_r", side(*BACK)), ("arm_r", arm(BACK[0])), ("sh_r", sh), ("neck", nb), ("sh_l", m(sh)), ("arm_l", m(arm(BACK[0]))), ("side_l", m(side(*BACK))), ("vent_l", m(vent(hb)))], SCRUB); return F, B

def sleeve_pattern(sl, sa, sw, sh, mat, name="sleeve_l", cap=((1, 0), (.83, .16), (.60, .52), (.33, .86), (0, 1))):
    c = spline(*[(x * sw, sa + (sl - sa) * y) for x, y in cap]); up = spline((sh, 0), (sh + (sw - sh) * .45, sa * .45), (sw, sa))
    return Piece(name, [("hem", line((-sh, 0), (sh, 0))), ("under_b", up), ("cap_b", c), ("cap_f", m(c)), ("under_f", m(up))], mat)           # her left sleeve seen from outside: +u is the back

ZS = lambda x: np.interp(np.abs(x), [0, .06, .08, .10, .12, .14, .16, .18, .20, .22, .24, .27], [1.606, 1.597, 1.586, 1.576, 1.567, 1.560, 1.556, 1.551, 1.543, 1.529, 1.510, 1.48])
def torso_place(front, L=L, W=W, z0=1.600, a=.198, b=.150, yc=-.030, bend=.42, v0=0.0, grow=0.0, fold=0.0, seed=0):
    """flat front or back panel -> an oval tube round the trunk that closes over the shoulders. fold: the width she does not fill already hangs in uneven soft folds, which grow towards the hem"""
    s = -1 if front else 1
    def go(q):
        u, v = q[:, 0], q[:, 1] + v0; x = u if front else -u; k = np.clip((v - bend) / (L - bend), 0, 1); ph = np.clip(x / W, -1.05, 1.05) * np.pi / 2; zb = z0 - (L - bend); th = k * np.pi / 2
        cx, sx = np.cos(ph), np.sin(ph); X = (a + grow) * sx * (1 - k) + x * k; dy = (b + grow) * np.sign(cx) * np.abs(cx) ** .62 * np.cos(th) ** .8; r = fold * ss((bend + .02 - v) / .30) * noise3(np.c_[x / .074 + .5 * v, v / .9, np.zeros(len(v))], seed + front); X = X + r * sx; dy = dy + r * np.maximum(cx, .2); Z = np.where(v <= bend, z0 - (L - v), zb + (ZS(x) + .012 + grow * .5 - zb) * np.sin(th) ** .9); return np.c_[X, yc * (1 - k) + s * dy, Z]
    return go

def sleeve_place(P, side, sl, sa, hw, grow=0.0, v0=0.0, start=(.188, .012, 1.500)):
    """sleeve -> a tube along her arm, open at the underside"""
    s = "Left" if side > 0 else "Right"; H = {n[10:]: v for n, v in P.heads.items()}; pts = np.array([np.array(start) * (side, 1, 1), H[s + "ForeArm"], H[s + "Hand"], H[s + "Hand"] + (H[s + "Hand"] - H[s + "ForeArm"]) * .8]); l = arclen(pts)
    def go(q, more=0.):
        u, v = q[:, 0] * side, q[:, 1] + v0; d = np.clip(sl - v, 0, None); at = lambda d: np.stack([np.interp(np.clip(d, 0, l[-1]), l, pts[:, k]) for k in range(3)], 1); t = at(d + .05) - at(d - .05); t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = np.c_[-t[:, 2] * side, np.zeros(len(t)), t[:, 0] * side]; n /= np.linalg.norm(n, axis=1, keepdims=True); bk = np.cross(t, n) * side; bk *= np.sign(bk[:, 1:2]); w = hw(np.minimum(v, sa)); R = w / np.pi * 1.06 + grow + more; ph = np.clip(u / w, -1, 1) * np.pi * .985
        return at(d) + R[:, None] * (np.cos(ph)[:, None] * n + np.sin(ph)[:, None] * bk)
    return go

def arm_turn(side, flex=0, raise_=0, fwd=0):
    """elbow bent, arm lifted sideways, arm swung forward (degrees)"""
    s = "Left" if side > 0 else "Right"; fl = np.array([-.80, 0, -.60 * side]); return {s + "ForeArm": (tuple(fl), flex), s + "Arm": ((0, 1, 0), -raise_ * side) if not fwd else (tuple(fl), fwd)}

class Dress(Wear):
    """Wear, with layers underneath that already know both poses: (A-pose shape, standing shape or None, tris, weights in A, weights standing). On the way to the stance they go over from one to the other.
    When the arms come down they press the body panels against her instead of passing through them: arm_gap = (how far panels stay off the arm's skin, how far the sleeve may stand off it on the side towards the body)"""
    aim = None; f = 0.0; arm_gap = None
    def field(self, P):
        co, t = self.man.at(P), self.man.t; A, Z = pose(), stance.pose()
        for a, z, lt, Wa, Wz in self.layers or []:
            y = self.man.carry(a, Wa, A, P)
            if self.aim and z is not None: y = y * (1 - self.f) + self.man.carry(z, Wz, Z, P) * self.f
            t = np.concatenate([t, lt + len(co)]); co = np.concatenate([co, y])
        return kit.SDF(co, t, **self.kw)
    def part(self):
        """1 = body panel, 2 = sleeve, 0 = on the seam between them"""
        g = self.d.g; s = np.array([n.startswith(("sleeve", "cuff")) for n in g.names])[g.pid]; a = np.zeros(g.nw, bool); b = a.copy(); a[g.wid[~s]] = True; b[g.wid[s]] = True; return np.where(a & b, 0, np.where(b, 2, 1))
    limbs = None
    def arms(self):
        """keep panels and sleeves on their own side of each arm"""
        if self.limbs is None or self.limbs[0] is not self.P:
            y = self.man.at(self.P); n = kit.vertex_normals(y, self.man.t); L_ = []
            for s in ("Left", "Right"): w = self.man.W[:, [i for i, q in enumerate(NAMES) if q.startswith((s + "Arm", s + "ForeArm", s + "Hand"))]].sum(1) > .6; L_.append(kit.BVH(y, self.man.t[w[self.man.t].all(1)]))
            self.limbs = (self.P, y, n, L_)
        _, y, vn, L_ = self.limbs; x = self.d.x; k = self.part(); pn, sl = self.arm_gap
        for s, sd, bv in (("Left", 1, L_[0]), ("Right", -1, L_[1])):
            h = self.P.heads["mixamorig:%sArm" % s]; e = self.P.heads["mixamorig:%sForeArm" % s] - h; w = ss(((x - h) @ e / (e @ e) - .30) / .35); j = np.nonzero((k > 0) & (w > 0) & (x[:, 0] * sd > .03))[0]; t, b, d = bv.closest(x[j]); t = bv.tris[t]; c = np.einsum("nk,nkc->nc", b, y[t]); n = np.einsum("nk,nkc->nc", b, vn[t]); n /= np.linalg.norm(n, axis=1, keepdims=True); d = np.where(((x[j] - c) * n).sum(1) < 0, -d, d); w = w[j]
            a = (k[j] == 1) & (d < pn); x[j[a]] += n[a] * (np.minimum(pn - d[a], .010) * w[a])[:, None]; inn = -n[:, 0] * sd; a = (k[j] == 2) & (inn > 0) & (d > sl) & (d < .12); x[j[a]] -= n[a] * (np.minimum(d[a] - sl, .010) * w[a] * ss(inn[a] / .5))[:, None]
        self.d.clear(self.sdf, .003, 6)          # where there is no room for both, the cloth lies on her
    def settle(self, turns, frames, *pin, **kw):
        for _ in range(turns): self.arm_gap and self.arms(); self.d.run(frames, self.sdf, *pin, **kw)
        return self
    def stand(self, steps, frames, **kw):
        """into the stance in small steps, so a sleeve never jumps through the body panel beside it"""
        T = stance.turns(); self.aim = True
        for s in range(1, steps + 1):
            self.f = s / steps; self.to({k: (a, d * self.f) for k, (a, d) in T.items()}, 1, frames, **kw)
            if self.arm_gap: q = self.pins(); [(self.arms(), self.d.run(1, self.sdf, **q, **kw)) for _ in range(2)]
        return self

def layer(man, name):
    """a finished garment as a collider in both poses"""
    q = np.load(HERE + "/cache/%s.npz" % name); a = q["co"].astype(float); t = q["tris"]; z = q["stand"].astype(float) if "stand" in q else None; return a, z, t, man.cloth_weights(a, pose(), t, 10), None if z is None else man.cloth_weights(z, stance.pose(), t, 10)
def trousers(man):
    n = next((n for n in ("trousers", "trousers_a") if os.path.exists(HERE + "/cache/%s.npz" % n) and "stand" in np.load(HERE + "/cache/%s.npz" % n)), None); print("  over", n or "the bare body"); return [layer(man, n)] if n else []
def keep(path, g, d, **kw): g.place = {}; pickle.dump(dict(g=g, d=d, **kw), open(path, "wb"))
def back(path): return pickle.load(open(path, "rb"))

def unsnag(d, sdf, near=.034, lim=1.7):
    """irons out a tuck that turned over while the seams closed: the cloth round it becomes the smoothest sheet between its neighbours"""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    b = d.B[np.abs(kit.bend_angles(d.B, d.x)) > lim]
    if not len(b): return False
    n = len(d.x); f = cKDTree(d.x[np.unique(b[:, :2])]).query(d.x)[0] < near; e = np.concatenate([d.T[:, [0, 1]], d.T[:, [1, 2]], d.T[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A.data[:] = 1; Lp = sp.diags(np.asarray(A.sum(1)).ravel()) - A; i, c = np.nonzero(f)[0], np.nonzero(~f)[0]
    d.x[i] = np.stack([sl.spsolve(Lp[i][:, i].tocsc(), -(Lp[i][:, c] @ d.x[c, k])) for k in range(3)], 1); d.v[:] = 0; d.rest[f[d.B].all(1)] = 0; d.clear(sdf, .004, 20); print("    ironed out a tuck at", d.x[np.unique(b[:, :2])].mean(0).round(2)); return True

def make(h, P):
    g = Garment(h); F, B = torso_pattern(); fd = dict(a=.208, b=.152, fold=.032, seed=4); g.add(F, torso_place(True, **fd)); g.add(B, torso_place(False, **fd)); S = sleeve_pattern(SL, SA, SW, SH, SCRUB); hw = lambda v: np.interp(v, [0, SA], [SH, SW]); g.add(S, sleeve_place(P, 1, SL, SA, hw)); g.add(S.mirror("sleeve_r"), sleeve_place(P, -1, SL, SA, hw))
    for s in "lr":
        for e in ("side_", "sh_"): g.sew("front." + e + s, "back." + e + s)
        g.sew("front.arm_" + s, "sleeve_%s.cap_f" % s); g.sew("back.arm_" + s, "sleeve_%s.cap_b" % s); g.sew("sleeve_%s.under_f" % s, "sleeve_%s.under_b" % s); g.stiffen("sleeve_%s.hem" % s, 4, .024); g.pucker("sleeve_%s.hem" % s, .985, .012)
        for n in ("front.", "back."): g.stiffen(n + "arm_" + s, 2.5, .009); g.stiffen(n + "sh_" + s, 2.5, .009); g.stiffen(n + "side_" + s, 2.5, .009); g.stiffen(n + "vent_" + s, 4, .012); g.pucker(n + "arm_" + s, .975, .010); g.pucker(n + "side_" + s, .985, .010); g.pucker(n + "sh_" + s, .985, .010)
        g.stiffen("front.neck_" + s, 9, .025); g.pucker("front.neck_" + s, .975, .014)
    for n in ("front", "back"): g.stiffen(n + ".hem", 4, .024); g.pucker(n + ".hem", .985, .012)
    g.stiffen("back.neck", 9, .025); g.pucker("back.neck", .965, .014); return g.build()

def sew(h, P, man, lay, name="top"):
    g = make(h, P); print("pieces", {p.name: len(p.uv) for p in g.P.values()}); d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = Dress(d, man, P, BOX, lay); sdf = wr.field(P); d.clear(sdf)
    for k in (20, 100, 600, 3000): d.pk = np.full(len(g.pairs), float(k)); d.run(10, sdf, gravity=0, damping=6, thickness=.004, friction=.05, max_speed=1.5, max_push=.002)
    print("    seam gap max %.1f mm" % (np.linalg.norm(d.x[g.pairs[:, 0]] - d.x[g.pairs[:, 1]], axis=1).max() * 1e3)); w = d.weld(); kw = dict(damping=4, thickness=.004, self_dist=.0062, max_push=.003); w.run(40, sdf, gravity=5, friction=.05, **kw); [unsnag(w, sdf) and w.run(12, sdf, gravity=5, friction=.05, **kw) for _ in range(3)]; w.run(90, sdf, gravity=9.81, friction=.25, **kw); w.report("sewn", sdf); return g, w

GAP = (.018, .005)          # room between arm and top for the cardigan, its sleeve and the top's own sleeve
KW = dict(damping=4, thickness=.004, friction=.35, self_dist=.0062, max_push=.003, gravity=8)
if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); todo = [a for a in sys.argv[1:] if a in ("sew", "wear", "fine", "stand")] or ["sew", "wear", "fine", "stand"]; lay = trousers(man); C = HERE + "/cache/top_state_%s.pkl"
    if "sew" in todo: g, w = sew(.0105, P, man, lay); keep(C % "sew", g, w)
    if "wear" in todo:          # a shift's worth of movement: arms bent and forward, arms down, bent over, and straight again
        q = back(C % "sew"); g, w = q["g"], q["d"]; wr = Dress(w, man, P, BOX, lay); kw = dict(KW, plastic=16, yield_angle=.06); T = {}; [T.update(arm_turn(s, flex=70, fwd=30 if s > 0 else 38)) for s in (1, -1)]; T["Spine1"] = ((0, 0, 1), 9); wr.to(T, 6, 5, **kw); w.report("arms forward", wr.sdf)
        T = {}; [T.update(arm_turn(s, flex=20, raise_=-24 if s > 0 else -21)) for s in (1, -1)]; T["Spine1"] = ((1, 0, 0), 12); wr.to(T, 6, 5, **kw); w.report("arms down", wr.sdf); wr.to({}, 5, 5, **kw); w.run(30, wr.sdf, **dict(kw, plastic=0, gravity=9.81, damping=2.5)); w.report("worn", wr.sdf); keep(C % "wear", g, w)
    if "fine" in todo:
        q = back(C % "wear"); g, w = q["g"], q["d"]; crumple(g, w, .0034, .085, 5); x = g.subdivide(w.x, w.rest, w.B); f = Drape(g, True, x); crumple(g, f, .0009, .034, 2); wr = Dress(f, man, P, BOX, lay); sdf = wr.field(P); kw = dict(KW, self_dist=.0034, thickness=.0035, gravity=9.81); f.run(26, sdf, **kw); kw["damping"] = 2.5; f.run(16, sdf, **kw); f.report("fine", sdf); keep(C % "fine", g, f)
    if "stand" in todo:
        q = back(C % "wear"); g, w = q["g"], q["d"]; crumple(g, w, .0034, .085, 5); wr = Dress(w, man, P, BOX, lay); wr.arm_gap = GAP; kw = dict(KW, plastic=5, yield_angle=.12, gravity=9.81); wr.stand(20, 3, **kw); wr.settle(16, 4, **dict(kw, plastic=0)); w.report("stand coarse", wr.sdf); x = g.subdivide(w.x, w.rest, w.B)
        r = back(C % "fine"); gf, a = r["g"], r["d"]; f = Drape(gf, True, x); f.rest = a.rest.copy(); wr.d = f; kw = dict(KW, self_dist=.0034, thickness=.0035, gravity=9.81); wr.settle(8, 4, **kw); wr.settle(8, 4, **dict(kw, damping=3)); f.report("stand", wr.sdf); a.save(HERE + "/cache/top.npz", stand=f.x, **{k: np.array(v) for k, v in PATCH.items()})
    print("%s: %.1fs" % (" ".join(todo), time.time() - t0))
