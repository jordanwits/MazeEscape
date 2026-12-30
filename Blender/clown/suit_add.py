s=open("suit.py").read()
new = '''
# ------------------------------------------------------------------------------------------------ patches, big stitches, rags
class OnSuit:
    """places on the finished suit by the flat coordinates of a piece: point, outward normal, weights; holes are bridged"""
    def __init__(s, f):
        from scipy.interpolate import LinearNDInterpolator as LI
        s.d = np.load(f); s.x = s.d["co"].astype(float); s.T = s.d["tris"]; s.W = s.d["W"].astype(float); L = smoother(s.T, len(s.x)); n = kit.vertex_normals(s.x, s.T)
        for _ in range(4): n = L @ n
        s.n, s.LI, s.f, s.names = n, LI, {}, [str(k) for k in s.d["names"]]
    def __call__(s, piece, uv):
        if piece not in s.f: m = s.d["pid"] == s.names.index(piece); w = s.d["wid"][m]; s.f[piece] = s.LI(s.d["uv"][m], np.c_[s.x[w], s.n[w], s.W[w]]), cKDTree(s.d["uv"][m]), np.c_[s.x[w], s.n[w], s.W[w]]
        F, tr, V = s.f[piece]; q = np.asarray(uv, float); r = F(q.reshape(-1, 2)); bad = np.isnan(r[:, 0]); r[bad] = V[tr.query(q.reshape(-1, 2)[bad])[1]]; n = r[:, 3:6] / np.linalg.norm(r[:, 3:6], axis=1, keepdims=True); W_ = r[:, 6:]; return r[:, :3].reshape(q.shape[:-1] + (3,)), n.reshape(q.shape[:-1] + (3,)), (W_ / W_.sum(1, keepdims=True)).reshape(q.shape[:-1] + (-1,))

def patches(h):
    """what is sewn on the finished suit: two patches, stitches as thick as string, rags at the torn knee. Follows the suit exactly (same weights at the same place); run again whenever the suit is new"""
    S = OnSuit(C_ + OUT + ".npz"); G = Grid(); Wt = []; r = np.random.default_rng(77)
    def put_on(name, piece, UV, off, tag=None):
        x, n, w = S(piece, UV); G.add(name, x + n * off[..., None], UV if tag is None else tag); Wt.append(w.reshape(-1, w.shape[-1]))
    def stitch(name, piece, c, d, ln, th, k):
        """one stitch of string: comes up out of the cloth, lies over it, goes down again. c = middle, d = direction on the flat cloth"""
        d = np.asarray(d, float) / np.linalg.norm(d); e = np.array([-d[1], d[0]]); t = np.linspace(-1, 1, 11); a = np.linspace(0, 2 * np.pi, 9)[:-1]; b = r.uniform(-.0012, .0012); mid = np.asarray(c) + np.outer(t * ln / 2, d) + np.outer(b * (1 - t * t), e); fat = th / 2 * np.sqrt(np.clip(1.02 - t ** 6, .02, 1)) * (1 + .07 * np.sin(t * 9 + k)); up = th * .30 * (1 - 1.45 * np.abs(t) ** 5) + .0036 * k[1] if False else th * .34 - th * .85 * np.abs(t) ** 5
        x, n, w = S(piece, mid); tg = np.gradient(x, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); sd = np.cross(tg, n); sd /= np.linalg.norm(sd, axis=1, keepdims=True); n = np.cross(sd, tg); base = x + n * (up + LAY)[:, None]
        X = base[:, None] + fat[:, None, None] * (np.cos(a)[None, :, None] * sd[:, None] + .82 * np.sin(a)[None, :, None] * n[:, None]); U = np.stack(np.broadcast_arrays(t[:, None] * ln / 2, np.linspace(0, np.pi * th, 9)[None]), -1); G.add(name, X, U, wrap_v=True); Wt.append(np.repeat(w, len(a), 0))
        G.t[-1] = G.t[-1][:, ::-1]; G.pt[-1] = G.pt[-1][:, ::-1]
    def border(Q, step=.004): q = resample(np.r_[Q, Q[:1]], int(arclen(np.r_[Q, Q[:1]])[-1] / step) + 1)[:-1]; return q
    for name, (piece, Q), nm, seed, fr, loose, miss in (("patch_grey", PATCH_AT["patch_grey"], "", 5, .0022, 2, (3, 11, 12)), ("patch_yellow", PATCH_AT["patch_yellow"], "", 9, .0050, 1, (5,))):
        C = Q[[0, 50, 100, 150]]; wd, ht = np.linalg.norm(C[1] - C[0]), np.linalg.norm(C[3] - C[0]); nu, nv = int(wd / .0036) + 1, int(ht / .0036) + 1; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv)); a, b = u[..., None], v[..., None]
        UV = (1 - a) * (1 - b) * C[0] + a * (1 - b) * C[1] + a * b * C[2] + (1 - a) * b * C[3]; din = np.minimum(np.minimum(u, 1 - u) * wd, np.minimum(v, 1 - v) * ht); mid = C.mean(0)
        nz = noise3(np.c_[UV.reshape(-1, 2) / .011, np.full(nu * nv, seed + .5)], seed).reshape(u.shape) + .7 * noise3(np.c_[UV.reshape(-1, 2) / .032, np.full(nu * nv, seed + 7.5)], seed + 1).reshape(u.shape); UV = UV + (UV - mid) / np.linalg.norm(UV - mid, axis=-1, keepdims=True).clip(1e-6) * (fr * nz * np.clip(1 - din / .012, 0, 1))[..., None]
        w3 = noise3(np.c_[UV.reshape(-1, 2) / .045, np.full(nu * nv, seed + 2.5)], seed + 2).reshape(u.shape); off = .0036 + .0030 * np.clip(w3 + .25, 0, 1) * np.clip(din / .02, 0, 1) - .0012 * np.clip(1 - din / .0045, 0, 1)
        lc = np.linalg.norm(UV - C[loose], axis=-1); off = off + .0105 * np.clip(1 - lc / .040, 0, 1) ** 1.4; put_on(name, piece, UV, off); loop = np.concatenate([C, C[:1]]); k = 0; LAY = .0032
        for i in range(4):
            p, q = loop[i], loop[i + 1]; L = np.linalg.norm(q - p); m = int(round(L / .026)); dr = (q - p) / L; inn = np.array([-dr[1], dr[0]])
            for j in range(m):
                k += 1; c = p + dr * L * ((j + .5) / m + r.uniform(-.10, .10) / m) + inn * r.uniform(.001, .005)
                if k in miss or np.linalg.norm(c - C[loose]) < .024: continue
                an = r.uniform(-.38, .38); stitch("thread_%s_%02d" % (name[6:], k), piece, c, np.cos(an) * inn + np.sin(an) * dr, r.uniform(.019, .024), r.uniform(.0050, .0060), k)
    LAY = .0004
    for k, y in enumerate((-.034, -.012, .012, .034)): stitch("thread_slit_%02d" % k, "front_r", (-.333 + .12 * y, VA - .085 + y), (1, r.uniform(-.35, .35)), .040, .0055, k)          # the tear under his right arm, half sewn up again
    # rags: strips that are left hanging where the knee is torn through, and at an old tear lower down on the outside
    def rag(name, piece, top, ln, wd, lean, curl, seed):
        q = np.random.default_rng(seed); nl, nw = int(ln / .004) + 1, 5; t = np.linspace(0, 1, nl); s_ = np.linspace(-1, 1, nw); half = wd / 2 * np.clip(1.05 - .25 * t - .55 * np.clip((t - .62) / .38, 0, 1) ** 1.5, .24, 2) * (1 + .13 * np.interp(t * 6, np.arange(8), q.uniform(-1, 1, 8)))
        mid = np.c_[top[0] + lean * t * ln + .005 * np.sin(t * 5 + seed), top[1] + .012 - t * ln]; UV = np.stack([mid[:, None, 0] + half[:, None] * s_, np.repeat(mid[:, None, 1], nw, 1)], -1); x, n, w = S(piece, UV)
        w = np.repeat(w[:, 2:3], nw, 1) * .5 + w * .5; off = .0030 + curl * np.sin(np.pi * np.clip(t * 1.15 - .1, 0, 1)) ** 1.3 + .6 * curl * t ** 2; cup = .0035 * np.sin(t * 7 + seed) * (1 - s_[:, None] ** 2).T; X = x + n * (off[:, None] + cup * np.clip(t * 4, 0, 1)[:, None])[..., None]; G.add(name, X, UV); Wt.append(w.reshape(-1, w.shape[-1]))
    HC = np.array((.282, -.425))
    for i, (du, dv, ln, wd, le, cu) in enumerate(((-.026, .030, .066, .016, .10, .010), (-.006, .040, .088, .019, -.14, .016), (.014, .042, .060, .015, .20, .012), (.030, .028, .078, .017, .05, .018), (-.036, -.004, .052, .013, -.2, .010))): rag("rag_l_%d" % i, "leg_f_l", HC + (du, dv), ln, wd, le, cu, 20 + i)
    for i, (du, dv, ln, wd, le, cu) in enumerate(((-.018, .0, .058, .015, -.12, .014), (.0, .006, .074, .018, .10, .019), (.018, -.002, .050, .014, .22, .012))): rag("rag_b_%d" % i, "leg_b_l", np.array((-.300, -.455)) + (du, dv), ln, wd, le, cu, 40 + i)
    A = G.arrays(); W_ = np.concatenate(Wt); x, T = A["co"].astype(float), A["tris"]
    W_ = np.where(W_ < 2e-3, 0, W_); W_ = (W_ / W_.sum(1, keepdims=True)).astype(np.float32); A["co"] = x.astype(np.float32); A["col"] = prints.paint(A["names"], A["pid"], A["uv"], A["wid"], len(x)).astype(np.float32)
    put(C_ + ("patches" if OUT == "suit" else OUT + "_patches") + ".npz", lambda f: np.savez(f, W=W_, **A)); print("  patches: %d pieces, %d points, %d triangles" % (len(A["names"]), len(x), len(T)))

'''
i=s.index('if __name__ == "__main__":'); s=s[:i]+new.lstrip("\n")+"\n"+s[i:]
s=s.replace('or ["sew", "wear", "hang", "fine"]','or ["sew", "wear", "hang", "fine", "patches"]')
s=s.replace(''' + .0036 * k[1] if False else th * .34 - th * .85 * np.abs(t) ** 5''','').replace("up = th * .30 * (1 - 1.45 * np.abs(t) ** 5)","up = th * .34 - th * .85 * np.abs(t) ** 5")
open("suit.py","w").write(s)
p=open("prints.py").read()
p=p.replace('KINDS = ("red", "yellow stripe", "blue", "yellow dot", "patch grey", "patch yellow", "elastic")','STRING = np.array((.30, .235, .15)); KINDS = ("red", "yellow stripe", "blue", "yellow dot", "patch grey", "patch yellow", "elastic", "string")')
p=p.replace("5 yellow patch, 6 elastic (dark).","5 yellow patch, 6 elastic (dark), 7 string of the stitches.")
p=p.replace('''PRINT["patch_grey"] = ''','''PRINT["thread"] = ("string", (0., 0.), 10)
PRINT["patch_grey"] = ''')
p=p.replace('''    kind, o, seed = PRINT[name]; q =''','''    name = "thread" if name[:6] == "thread" else "leg_f_l" if name[:5] == "rag_l" else "leg_b_l" if name[:5] == "rag_b" else name          # every stitch and every rag is a piece of its own; rags keep the flat coordinates of the leg they are torn from
    kind, o, seed = PRINT[name]; q =''')
p=p.replace("elastic=6)[kind]","elastic=6, string=7)[kind]").replace("6: BAND}[j]","6: BAND, 7: STRING}[j]")
open("prints.py","w").write(p)
