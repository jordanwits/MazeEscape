s=open("ruffle.py",encoding="utf8").read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(a,s.count(a)); s=s.replace(a,b)
# distance field of any pair of surfaces
r("    def field(s, lo, hi, h=.006, rc=.006, P=None):","    def field(s, lo, hi, h=.006, rc=.006, P=None, at=None):")
r("X, T = [], []; n = 0; bx, sx = s.posed(P); sl","X, T = [], []; n = 0; bx, sx = s.posed(P) if at is None else at; sl")
r("class Ring:\n",'''    def ghost(s, share, lo, hi, P):
        """skin and suit of the pose P, carried back into the bind pose with the weights share(points) of what lies on them. Cloth that stays clear of this ghost stays clear of him in the pose P"""
        out = []
        for x0, x1 in zip(s.posed(), s.posed(P)):
            i = np.nonzero(((x0 > lo - .10) & (x0 < hi + .10)).all(1))[0]; y = x0[i].copy()
            for _ in range(5): y = assemble.repose(x1[i], share(y), P, s.B)
            z = x0.copy(); z[i] = y; out.append(z)
        return out

class Ring:
''')
i=s.index("def collar_weights(w, c, at):"); j=s.index("def crossings(x, t, S):")
s=s[:i]+'''def shares(w, at):
    """chest and shoulders from the suit the collar lies on, at most .3 of an arm; the inner rows go half with the neck, in front a seventh: there the neck would push it into the chest when he leans. (The game gives it bones of its own, 8 columns of 2: ang and out are for them.) -> function (angle, out) -> weights, and the same for points in space"""
    g = np.linspace(-PI, PI, 121)[:-1]; r = np.linspace(0, .20, 15); GA, GR = np.meshgrid(g, r); P = at(GA, GR)[0]; f, b, _ = kit.BVH(w.sx, w.st).closest(P.reshape(-1, 3)); V = np.einsum("nk,nkb->nb", b, w.sW[w.st[f]]).reshape(15, 120, -1); keep = np.zeros(len(NAMES), bool); keep[[S2, LSH, RSH, LA, RA]] = True; V[..., S2] += V[..., ~keep].sum(-1); V[..., ~keep] = 0
    for _ in range(26): V = .5 * V + .25 * (np.roll(V, 1, 1) + np.roll(V, -1, 1)); V[1:-1] = .5 * V[1:-1] + .25 * (V[2:] + V[:-2]); V[0], V[-1] = .5 * (V[0] + V[1]), .5 * (V[-1] + V[-2])
    for i in (LA, RA): k = np.maximum(V[..., i] - .30, 0); V[..., i] -= k; V[..., S2] += k
    k = ((.5 - .36 * np.exp(-(GA / 1.05) ** 4)) * np.clip(1 - GR / .19 / .6, 0, 1))[..., None]; V = V * (1 - k); V[..., NK] += k[..., 0]; tree = cKDTree(P.reshape(-1, 3)); U = V.reshape(-1, V.shape[-1])
    def share(A, O): x = np.mod(A + PI, 2 * PI) / (2 * PI) * 120; i = x.astype(int) % 120; u = (x - np.floor(x))[:, None]; y = np.clip(O * .19 / .20 * 14, 0, 13.999); j = y.astype(int); v = (y - j)[:, None]; i1 = (i + 1) % 120; return (1 - v) * ((1 - u) * V[j, i] + u * V[j, i1]) + v * ((1 - u) * V[j + 1, i] + u * V[j + 1, i1])
    def near(x): d, i = tree.query(x, k=6, workers=THREADS); q = 1 / (d + .004) ** 2; return np.einsum("nk,nkb->nb", q / q.sum(1, keepdims=True), U[i])
    return share, near
def collar_weights(w, c, share):
    W = share(c.world("ang"), c.world("out")); f, b, _ = kit.BVH(w.sx, w.st).closest(c.x); k = c.world("lining")[:, None]; W = W * (1 - k) + k * np.einsum("nk,nkb->nb", b, w.sW[w.st[f]])          # the foot of the lining is sewn to the suit
    W[W < 1e-3] = 0; return W / W.sum(1, keepdims=True)

'''+s[j:]
r("sdf = w.field(lo, hi, .007); at, girth = base_surface(w, ring, sdf); c = Cloth()","sdf = w.field(lo, hi, .007); at, girth = base_surface(w, ring, sdf); share, near = shares(w, at); g = w.field(lo, hi, .007, at=w.ghost(near, lo, hi, body.stand())); sdf.d[:] = np.minimum(sdf.d, g.d); at, girth = base_surface(w, ring, sdf); c = Cloth()          # it lies on him as he is built and as he stands")
s=s.replace("return c, ring, at, sdf","return c, ring, share, sdf")
r("c, ring, at, sdf = collar(w); W = collar_weights(w, c, at)","c, ring, share, sdf = collar(w); W = collar_weights(w, c, share)")
open("ruffle.py","w",encoding="utf8").write(s)
