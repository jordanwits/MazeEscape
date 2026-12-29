"""Piece that accepts torn outlines, slits and holes. free = names of edges that are not sewn (their point count may grow); holes = [closed (n,2) loops, any direction]"""
from torn import *
class TornPiece(Piece):
    def __init__(self, name, edges, mat, holes=()):
        super().__init__(name, edges, mat); self.holes = [np.asarray(q, float) for q in holes]
    def mirror(self, name): return TornPiece(name, [(n, p[::-1] * (-1, 1)) for n, p in reversed(self.edges)], self.mat, [q[::-1] * (-1, 1) for q in self.holes])
    def mesh(self, h, count, rounds=8):
        sewn = getattr(self, "sewn", set()); B = [[n, resample(p, count[n]), n not in sewn] for n, p in self.edges]; H = [resample(np.r_[q, q[:1]], max(6, int(np.ceil(arclen(np.r_[q, q[:1]])[-1] / h)))) for q in self.holes]
        for r in range(rounds + 1):
            loops = [np.concatenate([p[:-1] for _, p, _ in B])] + [q[:-1] for q in H]; b = np.concatenate(loops); lo, hi = loops[0].min(0), loops[0].max(0); dy = h * .8660254; g = []
            for j, y in enumerate(np.arange(lo[1] + dy * .5, hi[1], dy)): x = np.arange(lo[0] + h * .25 + (j % 2) * h * .5, hi[0], h); g.append(np.c_[x, np.full(len(x), y)])
            g = np.concatenate(g); isin = lambda q: inside(loops[0], q) & ~np.any([inside(l, q) for l in loops[1:]] or [np.zeros(len(q), bool)], 0); g = g[isin(g)]; dens = np.concatenate([resample(np.r_[l, l[:1]], len(l) * 4) for l in loops]); g = g[cKDTree(dens).query(g)[0] > .62 * h]
            q = np.concatenate([b, g]); T = Delaunay(q).simplices; T = T[isin(q[T].mean(1))]; a = q[T[:, 1]] - q[T[:, 0]]; d = q[T[:, 2]] - q[T[:, 0]]; det = a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]; T[det < 0] = T[det < 0][:, [0, 2, 1]]; T = T[np.abs(det) > 1e-12]
            e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1); have = set(map(tuple, e)); o = 0; bad = 0; stuck = 0
            def fix(p, free, o, closed_to):
                nonlocal bad, stuck
                m = len(p) - 1; i = np.arange(m) + o; j = i + 1; j[-1] = closed_to; miss = np.array([tuple(sorted(z)) not in have for z in zip(i, j)]); bad += miss.sum()
                if not free: stuck += miss.sum(); return p
                return np.insert(p, np.nonzero(miss)[0] + 1, (p[:-1][miss] + p[1:][miss]) / 2, axis=0) if miss.any() else p
            tot = len(loops[0]); k = 0; N = []
            for n, p, free in B: m = len(p) - 1; N.append([n, fix(p, free, k, (k + m) % tot), free]); k += m
            Nh = []; k = tot
            for q_ in H: m = len(q_) - 1; Nh.append(fix(q_, True, k, k)); k += m
            if not bad or r == rounds: break
            B, H = N, Nh
        self.eidx = {}; k = 0
        for n, p, _ in B: m = len(p) - 1; self.eidx[n] = np.arange(k, k + m + 1) % tot; k += m
        for z, q_ in enumerate(H): m = len(q_) - 1; self.eidx["hole%d" % z] = np.r_[np.arange(k, k + m), k]; k += m
        self.rounds = r; self.missing = bad
        if bad: print("  !", self.name, "boundary edges missing", bad, "of which sewn", stuck)
        self.uv, self.tri = q, T.astype(np.int32); return q, self.tri

def blob(c, ru, rv, seed=0, n=40, rough=.25):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); r = 1 + rough * noise3(np.c_[np.cos(a) * 1.6, np.sin(a) * 1.6, a * 0 + seed], seed); return np.c_[c[0] + ru * r * np.cos(a), c[1] + rv * r * np.sin(a)]

if __name__ == "__main__":
    for h in (.022, .016, .012):
        for gap in (1.0 * h, 1.5 * h):
            H = strips(-.55, .55, .60, .02, 9, gap=gap, seed=3); top = 1.5
            P = TornPiece("t", [("hem", H), ("r", line(H[-1], (.45, top))), ("top", line((.45, top), (-.45, top))), ("l", line((-.45, top), H[0]))], WOOL, holes=[blob((.1, 1.0), .05, .09, 4), blob((-.2, .85), .02, .06, 9)]); P.sewn = {"r", "l", "top"}
            c = {n: max(1, int(np.ceil(arclen(q)[-1] / h))) for n, q in P.edges}; t0 = time.time(); q, T = P.mesh(h, c); e = np.linalg.norm(q[T[:, [1, 2, 0]]] - q[T], axis=2)
            print("crossings", crossings(P.outline), "h %.3f gap %.3f verts %d tris %d rounds %d missing %d hem points %d -> %d  shortest edge/h %.2f  %.2fs" % (h, gap, len(q), len(T), P.rounds, P.missing, c["hem"], len(P.eidx["hem"]) - 1, e.min() / h, time.time() - t0))
    g = Garment(.016); H = strips(-.55, .55, .60, .02, 9, gap=.024, seed=3); P = TornPiece("t", [("hem", H), ("r", line(H[-1], (.45, 1.5))), ("top", line((.45, 1.5), (-.45, 1.5))), ("l", line((-.45, 1.5), H[0]))], WOOL, holes=[blob((.1, 1.0), .05, .09, 4)]); P.sewn = {"r", "l", "top"}; g.add(P, lambda q: np.c_[q[:, 0], np.zeros(len(q)), q[:, 1]]); g.build(); x = g.subdivide(g.x); print("subdivide ok", len(x), "edges", {n: len(P.eidx[n]) for n in P.eidx})
