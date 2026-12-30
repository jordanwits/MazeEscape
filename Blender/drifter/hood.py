"""The hoodie's hood, lying down. It is laid out as the pouch a dropped hood makes (down the back, round, and up to the rim),
sewn along its centre seam and then left to settle over the jacket collar under its own weight."""
from collar import *

FLEECE2 = dict(rho=.62, ku=2600, kv=2600, ks=240, B=2.0e-4)          # two layers of fleece
HB_, HT = .236, .372                                                 # neck edge to back seam, height
SEC = line((0, 0), (.040, .004), (.074, -.052), (.084, -.130), (.090, -.192), (.106, -.220), (.126, -.196), (.132, -.120), (.128, -.050), (.106, .000), (.078, .008))      # the pouch cut down the middle of the back: outwards, up

def panel():
    front = spline((-.018, HT - .016), (-.020, .22), (-.012, .09), (.004, 0)); back = spline((HB_, -.012), (HB_ + .030, .060), (HB_ + .036, .165), (HB_ + .012, .272), (.176, HT - .014), (.090, HT + .002), (-.018, HT - .016)); neck = spline((.004, 0), (HB_ * .5, .006), (HB_, -.012)); return Piece("hood_l", [("neck", neck), ("seam", back), ("front", front)], FLEECE2)

def build(h=.0095):
    q = np.load(HERE + "/cache/hoodie2.npz"); fr = q["wid"][q["edge|front|neck"]]; bk = q["wid"][q["edge|back|neck"]]; co = q["co"]; F, B = co[fr], co[bk]
    m = len(F) // 2; mb = len(B) // 2; NL = smooth_path(np.concatenate([F[:m + 1][::-1], B[mb:][::-1][1:]]), 4); NR = smooth_path(np.concatenate([F[m:], B[:mb + 1][1:]]), 4)      # front centre -> shoulder -> back centre, his left and right
    g = Garment(h); p = panel(); s = resample(p.edge("seam"), 400) - (.004, 0); al = np.arctan2(s[:, 1], s[:, 0]); rad = np.linalg.norm(s, axis=1); frac = arclen(s) / arclen(s)[-1]; sec = spline(*SEC, n=200); sl = arclen(sec) / arclen(sec)[-1]
    def place(side, N):
        l = arclen(N)
        def go(uv):
            q = np.c_[uv[:, 0] * side - .004, uv[:, 1]]; a = np.arctan2(q[:, 1], q[:, 0]); r = np.clip(np.linalg.norm(q, axis=1) / np.interp(a, al, rad), 0, 1.02); f = np.interp(a, al, frac); n = np.stack([np.interp(np.clip(r, 0, 1) * l[-1], l, N[:, k]) for k in range(3)], 1)
            e = n[:, :2] - (0, .012); e /= np.linalg.norm(e, axis=1, keepdims=True); b = .60 * ss(r / .8)[:, None]; e = e * (1 - b) + np.array([0, 1.]) * b; e /= np.linalg.norm(e, axis=1, keepdims=True); c = np.stack([np.interp(f, sl, sec[:, k]) for k in range(2)], 1); up = np.where(c[:, 1] < 0, c[:, 1] * (.30 + .70 * ss((r - .45) / .5)), c[:, 1])
            return np.c_[n[:, :2] + e * (r * c[:, 0])[:, None], n[:, 2] + r * up + .030 * np.sin(np.pi * np.clip(r, 0, 1)) * ss(c[:, 0] / .03)]
        return go
    g.add(p, place(1, NL)); g.add(p.mirror("hood_r"), place(-1, NR)); g.sew("hood_l.seam", "hood_r.seam")
    for s in "lr": g.stiffen("hood_%s.front" % s, 4, .026); g.pucker("hood_%s.front" % s, .965, .024, .05); g.stiffen("hood_%s.seam" % s, 2.5, .008); g.pucker("hood_%s.seam" % s, .985, .010); g.stiffen("hood_%s.neck" % s, 3, .012)
    g.build(); return g, NL, NR

# where a dropped hood hangs: its centre seam (y, z) from the neck over the jacket collar, down the back, round and up to the rim; and the rim from the throat round the neck to there
DOWN = [(.053, 1.579), (.058, 1.604), (.071, 1.624), (.090, 1.619), (.099, 1.590), (.103, 1.545), (.107, 1.505), (.113, 1.465), (.121, 1.425), (.128, 1.385), (.140, 1.362), (.158, 1.356), (.174, 1.370), (.184, 1.405), (.187, 1.450), (.184, 1.495), (.176, 1.540), (.163, 1.578)]
RIM = [(0, -.078, 1.540), (.015, -.082, 1.558), (.039, -.076, 1.589), (.060, -.063, 1.617), (.071, -.037, 1.638), (.071, 0, 1.644), (.071, .035, 1.634), (.064, .08, 1.612), (.045, .122, 1.594), (.02, .150, 1.582), (0, .161, 1.578)]
def let_down(g, w, full, nk, kw, pull=12, roll=30, keep=12):
    """as sewn it stands up like a box. A hand leads centre seam and rim down onto the back and lets go; in front it stays as it lies, or it would be dragged through the collar"""
    old = w.x.copy(); w.v[:] = 0; T = old[nk].copy(); S, R = spline(*DOWN, n=300), spline(*RIM, n=300); ids, to, k = [], [], []
    e = g.wid[g.eid("hood_l", "seam")]; e = (e if np.linalg.norm(old[e[0]] - (0, .053, 1.579)) < .03 else e[::-1])[1:]; u = arclen(old[e]); u = u / u[-1]; l = arclen(S) / arclen(S)[-1]; ids.append(e); to.append(np.c_[np.full(len(e), .002), np.interp(u, l, S[:, 0]), np.interp(u, l, S[:, 1])]); k.append(pull + (roll - pull) * (1 - ss((u - .26) / .12)))
    for s, sg in (("hood_l", 1), ("hood_r", -1)): e = g.wid[g.eid(s, "front")]; e = (e if old[e[0], 1] < old[e[-1], 1] else e[::-1])[1:-1]; u = arclen(old[e]); u = u / u[-1]; l = arclen(R) / arclen(R)[-1]; m = old[e, 1] > .010; ids.append(e[m]); to.append((np.stack([np.interp(u, l, R[:, j]) for j in range(3)], 1) * (sg, 1, 1))[m]); k.append(np.full(m.sum(), pull))
    ids, i = np.unique(np.concatenate(ids), return_index=True); to, k = np.concatenate(to)[i], np.concatenate(k)[i]; m = ~np.isin(ids, nk); ids, to, k = ids[m], to[m], k[m]; fr = np.setdiff1d(np.nonzero(old[:, 1] < .010)[0], np.r_[nk, ids]); kf = 150 * ss((.010 - old[fr, 1]) / .030) + .5; crumple(g, w, .0040, .075, 6); up = k > pull + 1; o = np.zeros(len(nk))
    p = np.r_[nk, ids, fr]; b = np.r_[T, to, old[fr]]; q = np.r_[o, k, kf]; w.run(110, full, p, np.r_[T, w.x[ids], old[fr]], b, q, gravity=6, friction=.05, **kw); w.report("led down", full); w.run(35, full, p, b, b, q, gravity=9.8, friction=.2, plastic=12, yield_angle=.03, **kw)
    b = np.r_[T, old[fr], to[up]]; w.run(60, full, np.r_[nk, fr, ids[up]], b, b, np.r_[o, kf, np.full(up.sum(), keep)], gravity=9.8, friction=.5, plastic=3, yield_angle=.10, **kw); w.report("hangs", full)

if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); g, NL, NR = build(); body = man.at(P); cl = [(q["co"], q["tris"][:, [0, 2, 1]] if n == "collar" else q["tris"]) for n, q in ((n, np.load(HERE + "/cache/%s.npz" % n)) for n in ("hoodie2", "jacket", "collar"))]; co, t = body, man.t          # the collar is cut wrong side up: unturned, it would draw the hood into itself
    for x, tt in cl: t = np.concatenate([t, tt + len(co)]); co = np.concatenate([co, x])
    full = kit.SDF(co, t, h=.0055, rc=.006, lo=[-.34, -.30, 1.10], hi=[.34, .44, 2.05]); w = Drape(g); np.savez(HERE + "/cache/o0.npz", co=w.x, tris=w.T); nl, nr = g.eid("hood_l", "neck"), g.eid("hood_r", "neck"); a, b = resample(NL, len(nl) - 1), resample(NR, len(nr) - 1)
    if np.linalg.norm(w.x[g.wid[nr[0]]] - b[0]) > np.linalg.norm(w.x[g.wid[nr[0]]] - b[-1]): b = b[::-1]
    T = np.zeros((g.nw, 3)); c = np.zeros(g.nw); i = g.wid[np.concatenate([nl, nr])]; np.add.at(T, i, np.concatenate([a, b])); np.add.at(c, i, 1); nk = np.unique(i); T = T[nk] / c[nk][:, None]; kw = dict(thickness=.005, max_push=.002, damping=5, max_speed=1.5, self_dist=.0075, self_friction=.1); w.clear(full, .005, 40)
    up = HERE + "/cache/hood_up_a.npz"          # as sewn and settled; "python hood.py new" makes it afresh, which gives other folds
    if "new" in sys.argv or not os.path.exists(up):
        st = w.x[nk].copy(); w.run(20, full, nk, st, T, np.zeros(len(nk)), gravity=0, friction=.1, **kw); w.report("relaxed", full); print("  seam %.3f section %.3f" % (arclen(g.P["hood_l"].edge("seam"))[-1], arclen(spline(*SEC, n=200))[-1])); np.savez(HERE + "/cache/o1.npz", co=w.x, tris=w.T); crumple(g, w, .004, .085, 6); w.run(50, full, nk, T, T, np.zeros(len(nk)), gravity=30, friction=.35, plastic=14, yield_angle=.08, **kw); w.report("patted down", full); w.run(40, full, nk, T, T, np.zeros(len(nk)), gravity=9.8, friction=.45, plastic=3, yield_angle=.10, **kw); w.report("settled", full); w.save(up)
    else: q = np.load(up); w.x[:] = q["co"]; w.rest[:] = q["rest"]
    let_down(g, w, full, nk, kw); w.save(HERE + "/cache/hood_a.npz")
    x = g.subdivide(w.x, w.rest, w.B); f = Drape(g, True, x); crumple(g, f, .0012, .050, 3); nk = np.unique(g.wid[np.concatenate([g.eid("hood_l", "neck"), g.eid("hood_r", "neck")])]); a = f.x[nk].copy(); kw.update(self_dist=.0045, thickness=.0045, damping=4); f.run(30, full, nk, a, a, np.zeros(len(nk)), gravity=9.8, friction=.45, plastic=5, yield_angle=.06, **kw); f.report("fine", full); f.save(HERE + "/cache/hood.npz"); print("total %.1fs" % (time.time() - t0))
