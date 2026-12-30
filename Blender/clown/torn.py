from tailor import *
import tailor
WOOL = dict(rho=.50, ku=3500, kv=3500, ks=260, B=1.6e-4)

def warp(q, amp, wave, seed=0, hold=.03):
    """frays an outline by bending the plane it is drawn on: as long as amp < .3 * wave the line can never cross itself. Both ends stay where they are"""
    amp = min(amp, .20 * wave); z = np.zeros(len(q)); d = 0
    for o, (f, a) in enumerate(((1, 1), (2.6, .4))): d = d + a * np.stack([noise3(np.c_[q / wave * f, z + 3.1 * k + 7 * o], seed + k + 10 * o) for k in (0, 1)], 1)
    e = np.minimum(np.linalg.norm(q - q[0], axis=1), np.linalg.norm(q - q[-1], axis=1)); return q + amp * d * ss(e / hold)[:, None]

def crossings(p):
    """how often a closed outline crosses itself (must be 0)"""
    a = np.asarray(p, float); b = np.roll(a, -1, 0); n = len(a); c = 0; cr = lambda o, p_, q: (p_[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p_[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])
    for i in range(n - 2): j = np.arange(i + 2, n - (i == 0)); A, B, C_, D_ = a[i][None], b[i][None], a[j], b[j]; c += ((cr(A, B, C_) * cr(A, B, D_) < 0) & (cr(C_, D_, A) * cr(C_, D_, B) < 0)).sum()
    return int(c)

def ragged(p, amp=.012, wave=.05, seed=0, n=None, ends=.02):
    """a torn version of any pattern line: bites and tongues along its normal, untouched at both ends so neighbouring edges still meet"""
    p = np.asarray(p, float); L = arclen(p)[-1]; q = resample(p, n or int(L / .003)); s = arclen(q); t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); nr = np.c_[-t[:, 1], t[:, 0]]; z = np.zeros(len(s))
    d = amp * (noise3(np.c_[s / wave, z, z], seed) + .5 * noise3(np.c_[s / wave * 2.7, z + 3, z], seed + 1) + .25 * noise3(np.c_[s / wave * 6.1, z + 5, z], seed + 2)); k = ss(s / ends) * ss((L - s) / ends); return q + nr * (d * k)[:, None]

def strips(u0, u1, v_top, v_end, n, gap=.012, seed=0, fray=.006, taper=.35):
    """a hem torn into n hanging strips, drawn from (u0, v_end) to (u1, v_end): left to right, down each strip and back up the slit between two strips.
    v_top = where the slits stop (scalar or n - 1 values), v_end = where the strips end (scalar or n values), gap = width of cloth lost along a slit"""
    r = np.random.default_rng(seed); w = r.uniform(.85, 1.15, n) * np.r_[1.25, np.ones(n - 2), 1.25]; c = u0 + (u1 - u0) * np.r_[0, np.cumsum(w)] / w.sum(); vt = np.broadcast_to(v_top, n - 1) if np.ndim(v_top) else v_top + r.uniform(-.12, .12, n - 1); ve = np.broadcast_to(v_end, n) if np.ndim(v_end) else v_end + r.uniform(0, .22, n) ; P = []
    ve = ve.copy(); 
    for i in range(n):
        a, b = c[i], c[i + 1]; wd = b - a; tip = a + wd * r.uniform(.3, .7); half = wd * taper / 2
        if i: P += [(a + gap / 2, vt[i - 1]), (a + gap * .7, ve[i] + (vt[i - 1] - ve[i]) * .5)]
        else: P += [(a, ve[i] + .10)]
        P += [(tip - half, ve[i] + r.uniform(.01, .05)), (tip + half * r.uniform(-.5, .5), ve[i]), (tip + half, ve[i] + r.uniform(.01, .06))]
        if i < n - 1: P += [(b - gap * .7, ve[i] + (vt[i] - ve[i]) * .5), (b - gap / 2, vt[i])]
        else: P += [(b, ve[i] + .10)]
    P = np.array(P); return warp(resample(P, int(arclen(P)[-1] / .004)), fray, .03, seed + 7)

if __name__ == "__main__":
    for h in (.022, .016, .012):
        for m in (.75, 1.0, 1.5, 2.0):
            r = []
            for seed in range(6):
                H = strips(-.55, .55, .60, .02, 9, gap=m * h, seed=seed, fray=.3 * .03); top = 1.5; P = Piece("t", [("hem", H), ("r", line(H[-1], (.45, top))), ("top", line((.45, top), (-.45, top))), ("l", line((-.45, top), H[0]))], WOOL)
                c = {n: max(1, int(np.ceil(arclen(q)[-1] / h))) for n, q in P.edges}; import io, contextlib
                with contextlib.redirect_stdout(io.StringIO()): q, T = P.mesh(h, c)
                tot = sum(c.values()); have = set(map(tuple, np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1))); r.append((crossings(P.outline), sum(tuple(sorted((i, (i + 1) % tot))) not in have for i in range(tot)), len(q)))
            print("original mesher: h %.3f gap %.2f h -> (crossings, missing, verts) per seed" % (h, m), r)
