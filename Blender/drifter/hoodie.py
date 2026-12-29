"""Pullover hoodie: body, sleeves, ribbed hem and cuffs. The hood is draped last (hood.py), over the jacket collar."""
from tailor import *

FLEECE = dict(rho=.36, ku=2000, kv=2400, ks=170, B=1.1e-4)
RIB = dict(rho=.38, ku=600, kv=1800, ks=110, B=1.0e-4)
L, W, VA, TIP, NK = .645, .290, .355, (.235, .592), .090        # length to the neck point, half chest, underarm height, shoulder tip, half neck
SL, SA, SW, SH = .585, .478, .214, .118                          # sleeve length, underarm height, half bicep, half hem
HX = .272

def torso_pattern():
    def side(s): return spline((HX, 0), (.284, .14), (W, VA)) * (s, 1)
    arm = np.concatenate([spline((W, VA), (.252, .372), (.231, .420), (.2255, .490), (.2290, .550), TIP)]); sh = line(TIP, (NK, L)); m = lambda p: p[::-1] * (-1, 1)
    nf = spline((NK, L), (.080, L - .040), (.045, L - .078), (0, L - .086), (-.045, L - .078), (-.080, L - .040), (-NK, L)); nb = spline((NK, L), (.060, L - .017), (0, L - .023), (-.060, L - .017), (-NK, L))
    F = Piece("front", [("hem", line((-HX, 0), (HX, 0))), ("side_l", side(1)), ("arm_l", arm), ("sh_l", sh), ("neck", nf), ("sh_r", m(sh)), ("arm_r", m(arm)), ("side_r", m(side(1)))], FLEECE)
    B = Piece("back", [("hem", line((-HX, 0), (HX, 0))), ("side_r", side(1)), ("arm_r", arm), ("sh_r", sh), ("neck", nb), ("sh_l", m(sh)), ("arm_l", m(arm)), ("side_l", m(side(1)))], FLEECE); return F, B

def sleeve_pattern(sl=SL, sa=SA, sw=SW, sh=SH, mat=FLEECE, name="sleeve_l", cap=None):
    cap = cap or [(1, 0), (.83, .16), (.60, .52), (.33, .86), (0, 1)]; c = spline(*[(x * sw, sa + (sl - sa) * y) for x, y in cap]); up = spline((sh, 0), (sh + (sw - sh) * .42, sa * .45), (sw, sa))
    return Piece(name, [("hem", line((-sh, 0), (sh, 0))), ("under_b", up), ("cap_b", c), ("cap_f", c[::-1] * (-1, 1)), ("under_f", up[::-1] * (-1, 1))], mat)       # his left sleeve seen from outside: +u is the back

def rib(name, w, h, mat=RIB): return Piece(name, [("bottom", line((-w, 0), (w, 0))), ("right", line((w, 0), (w, h))), ("top", line((w, h), (-w, h))), ("left", line((-w, h), (-w, 0)))], mat)

ZS = lambda x: np.interp(np.abs(x), [0, .09, .12, .15, .18, .20, .22, .26], [1.60, 1.592, 1.580, 1.565, 1.545, 1.537, 1.526, 1.500])
def torso_place(front, L=L, W=W, z0=1.600, a=.212, b=.162, yc=-.018, bend=.40, v0=0.0, grow=0.0):
    s = -1 if front else 1
    def go(q):
        u, v = q[:, 0], q[:, 1] + v0; x = u if front else -u; k = np.clip((v - bend) / (L - bend), 0, 1); ph = np.clip(x / W, -1.05, 1.05) * np.pi / 2; zb = z0 - (L - bend); z = np.where(v <= bend, z0 - (L - v), 0); th = k * np.pi / 2
        cx, sx = np.cos(ph), np.sin(ph); X = (a + grow) * sx * (1 - k) + x * k; dy = (b + grow) * np.sign(cx) * np.abs(cx) ** .62 * np.cos(th) ** .8; Z = np.where(v <= bend, z, zb + (ZS(x) + .012 + grow * .5 - zb) * np.sin(th) ** .9); return np.c_[X, yc * (1 - k) + s * dy, Z]
    return go

def sleeve_place(P, side, sl=SL, sa=SA, hw=None, grow=0.0, v0=0.0, start=(.207, .008, 1.505)):
    s = "Left" if side > 0 else "Right"; H = {n[10:]: v for n, v in P.heads.items()}; pts = np.array([np.array(start) * (side, 1, 1), H[s + "ForeArm"], H[s + "Hand"], H[s + "Hand"] + (H[s + "Hand"] - H[s + "ForeArm"]) * .8]); l = arclen(pts)
    def go(q):
        u, v = q[:, 0] * side, q[:, 1] + v0; d = np.clip(sl - v, 0, None); c = np.stack([np.interp(d, l, pts[:, k]) for k in range(3)], 1); e = 1e-2; t = np.stack([np.interp(np.clip(d + .05, 0, l[-1]), l, pts[:, k]) - np.interp(np.clip(d - .05, 0, l[-1]), l, pts[:, k]) for k in range(3)], 1); t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = np.c_[-t[:, 2] * side, np.zeros(len(t)), t[:, 0] * side]; n /= np.linalg.norm(n, axis=1, keepdims=True); bk = np.cross(t, n) * side; bk *= np.sign(bk[:, 1:2]); w = hw(np.minimum(v, sa)); R = w / np.pi * 1.06 + grow; ph = np.clip(u / w, -1, 1) * np.pi * .985
        return c + R[:, None] * (np.cos(ph)[:, None] * n + np.sin(ph)[:, None] * bk)
    return go

def arm_turn(side, flex=0, raise_=0, fwd=0):
    """elbow flex, arm lifted sideways, arm swung forward (degrees)"""
    s = "Left" if side > 0 else "Right"; d = np.array([.60 * side, 0, -.80]); fl = np.array([d[2], 0, -d[0]]); return {s + "ForeArm": (tuple(fl), flex), s + "Arm": ((0, 1, 0), -raise_ * side) if not fwd else (tuple(fl), fwd)}

def make(h, P, cuffs=None):
    g = Garment(h); F, B = torso_pattern(); g.add(F, torso_place(True)); g.add(B, torso_place(False)); hw = lambda v: np.interp(v, [-.1, -.001, 0, SA * .45, SA], [.095, .095, SH, SH + (SW - SH) * .42, SW]); hc = lambda v: np.full(len(v), .098)
    S = sleeve_pattern(); g.add(S, sleeve_place(P, 1, hw=hw)); g.add(S.mirror("sleeve_r"), sleeve_place(P, -1, hw=hw))
    for nm, fr in (("rib_f", True), ("rib_b", False)): g.add(rib(nm, HX * .84, .068), torso_place(fr, W=HX * .84 * 1.06, v0=-.068))
    c = rib("cuff_l", .096, .075); g.add(c, sleeve_place(P, 1, hw=hc, v0=-.075)); g.add(c.mirror("cuff_r"), sleeve_place(P, -1, hw=hc, v0=-.075))
    for n in ("cuff_l", "cuff_r"): g.P[n].h = cuffs
    for s in "lr": g.sew("front.side_" + s, "back.side_" + s); g.sew("front.sh_" + s, "back.sh_" + s); g.sew("front.arm_" + s, "sleeve_%s.cap_f" % s); g.sew("back.arm_" + s, "sleeve_%s.cap_b" % s); g.sew("sleeve_%s.under_f" % s, "sleeve_%s.under_b" % s); g.sew("sleeve_%s.hem" % s, "cuff_%s.top" % s); g.sew("cuff_%s.left" % s, "cuff_%s.right" % s)
    g.sew("front.hem", "rib_f.top"); g.sew("back.hem", "rib_b.top"); g.sew("rib_f.right", "rib_b.left"); g.sew("rib_f.left", "rib_b.right")
    for e in ("arm_l", "arm_r", "sh_l", "sh_r"): g.stiffen("front." + e, 2.5, .008); g.stiffen("back." + e, 2.5, .008); g.pucker("front." + e, .975, .010); g.pucker("back." + e, .975, .010)
    for n in ("front", "back"): g.stiffen(n + ".neck", 6, .014); g.pucker(n + ".neck", .96, .014)
    return g.build()

def report_open(d): return d

if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); j = np.load(HERE + "/cache/jeans.npz" if os.path.exists(HERE + "/cache/jeans.npz") else HERE + "/cache/jeans_a.npz"); X = (1, 0, 0); Y = (0, 1, 0)
    lay = [(j["co"], j["tris"], man.cloth_weights(j["co"], P), P)] if "nojeans" not in sys.argv else []; g = make(.0105, P); print("pieces", {p.name: len(p.uv) for p in g.P.values()}); np.savez(HERE + "/cache/h0.npz", co=g.x, tris=g.tri)
    d = Drape(g, welded=False); d.pairs = g.pairs; d.pr = np.zeros(len(g.pairs)); wr = Wear(d, man, P, dict(h=.0065, rc=.007, lo=[-.66, -.42, .78], hi=[.66, .34, 1.72]), lay); sdf = wr.field(P); d.clear(sdf)
    for k in (20, 100, 600, 3000): d.pk = np.full(len(g.pairs), float(k)); d.run(10, sdf, gravity=0, damping=6, thickness=.004, friction=.05, max_speed=1.5, max_push=.002)
    gp = np.linalg.norm(d.x[g.pairs[:, 0]] - d.x[g.pairs[:, 1]], axis=1); d.report("sewn", sdf); print("    seam gap max %.1f mm" % (gp.max() * 1e3)); np.savez(HERE + "/cache/h1.npz", co=d.x, tris=g.tri)
    w = d.weld(); wr.d = w; kw = dict(gravity=5, damping=4, thickness=.004, friction=.35, self_dist=.0065, max_push=.003); w.run(20, sdf, **kw); w.run(30, sdf, **kw); w.report("welded", sdf); wr.W = man.cloth_weights(w.x, P, w.T, 16)
    kw.update(gravity=7, plastic=16, yield_angle=.07, friction=.45); T = {}; [T.update(arm_turn(q, flex=88 if q > 0 else 74, fwd=26 if q > 0 else 34)) for q in (1, -1)]; T["Spine1"] = ((0, 0, 1), 9)
    wr.to(T, 7, 5, **kw); w.report("arms bent", wr.sdf)
    T = {}; [T.update(arm_turn(q, flex=34, raise_=-20 if q > 0 else -16)) for q in (1, -1)]; T["Spine1"] = ((1, 0, 0), 12); wr.to(T, 7, 5, **kw); w.report("arms down", wr.sdf)
    wr.to({}, 5, 5, **kw); w.report("stand", wr.sdf); kw.update(plastic=0, gravity=9.81, damping=2.5); w.run(36, sdf, **kw); w.report("rest", sdf); w.save(HERE + "/cache/hoodie_a.npz")
    x = g.subdivide(w.x, w.rest, w.B); f = Drape(g, True, x); wr.d = f; wr.W = man.cloth_weights(f.x, P, f.T, 16); kw.update(self_dist=.0034, plastic=8, yield_angle=.05, thickness=.0035, damping=4); f.run(8, sdf, **kw)
    T = {}; [T.update(arm_turn(q, flex=40 if q > 0 else 30, fwd=10)) for q in (1, -1)]; wr.to(T, 4, 4, **kw); wr.to({}, 4, 4, **kw); f.report("fine wear", wr.sdf); kw.update(plastic=0); f.run(18, sdf, **kw); f.report("fine", sdf); f.save(HERE + "/cache/hoodie.npz"); print("total %.1fs" % (time.time() - t0))
