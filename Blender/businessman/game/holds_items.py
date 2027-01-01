"""The held items of the game as holds.py needs them: the real meshes in the item root's own axes (Unity: x right, y up, z ahead; metres, prefab scale applied), the numbers of their prefabs, and a distance field round the place where the hand is.
Everything is read from Assets, nothing is written there. Meshes and fields are kept in cache/holds.
python holds_items.py            lists every item: size against its collider, material, texture"""
import os, re, sys, struct, zlib, json, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = os.environ.get("UNITY_PROJECT", "H:/Unity/Maze Escape") + "/"; STORE = HERE + "/cache/holds"
PREFABS = dict(flashlight="Assets/Prefabs/Items/Flashlight.prefab", glowstick="Assets/Prefabs/Items/Glowstick.prefab", key="Assets/Prefabs/Items/Key.prefab", jailorkey="Assets/Prefabs/Items/JailorKey.prefab", clownkey="Assets/Prefabs/Items/ClownKey.prefab", ticket="Assets/Prefabs/Items/Ticket.prefab", bandage="Assets/Prefabs/Items/bandage.prefab",
               energydrink="Assets/Prefabs/Items/EnergyDrink.prefab", flaregun="Assets/Prefabs/Items/FlareGunFull.prefab", flareammo="Assets/Prefabs/Items/FlareAmmo.prefab", sword="Assets/Prefabs/Items/Sword.prefab", crowbar="Assets/Prefabs/Items/Crowbar.prefab", flashbang="Assets/Prefabs/Items/Flashbang.prefab", decoy="Assets/Prefabs/Items/DecoyGrenade.prefab",
               harmonica="Assets/Prefabs/Items/Harmonica.prefab", ring="Assets/Prefabs/Maze Components/Carnival/RingBlue.prefab", ball="Assets/Prefabs/Maze Components/Carnival/Ball.prefab", starball="Assets/Prefabs/Maze Components/Carnival/StarBall.prefab")
def q2m(q): x, y, z, w = np.array(q, float) / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def euler(e):
    """Unity's Quaternion.Euler as a matrix: z first, then x, then y"""
    x, y, z = np.radians(np.asarray(e, float)); cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z); return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
def look(f, u=(0, 1, 0)):
    """Unity's Quaternion.LookRotation as a matrix"""
    f = np.asarray(f, float) / np.linalg.norm(f); r = np.cross(u, f); r /= np.linalg.norm(r); return np.stack([r, np.cross(f, r), f], 1)
# ---------- the binary FBX and the yaml of the prefabs
def fbx(path):
    b = open(path, "rb").read(); assert b[:20] == b"Kaydara FBX Binary  ", path; big = struct.unpack_from("<I", b, 23)[0] >= 7500
    def node(o):
        e, n, _ = struct.unpack_from("<QQQ" if big else "<III", b, o); o += 24 if big else 12; l = b[o]; name = b[o + 1:o + 1 + l].decode(); o += 1 + l
        if e == 0: return None, o
        P = []; C = []
        for _ in range(n):
            t = chr(b[o]); o += 1
            if t in "YCIFDL": f = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}[t]; P.append(struct.unpack_from(f, b, o)[0]); o += struct.calcsize(f)
            elif t in "SR": l, = struct.unpack_from("<I", b, o); P.append(b[o + 4:o + 4 + l]); o += 4 + l
            else: c, enc, cl = struct.unpack_from("<III", b, o); o += 12; dt = np.dtype({"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "<i1"}[t]); k = cl if enc else c * dt.itemsize; raw = b[o:o + k]; P.append(np.frombuffer(zlib.decompress(raw) if enc else raw, dt, c)); o += k
        while o < e:
            x, o = node(o)
            if x is None: break
            C.append(x)
        return (name, P, C), e
    out = {}; o = 27
    while o < len(b):
        x, o = node(o)
        if x is None: break
        out[x[0]] = x
    return out
kid = lambda n, k: next((c for c in n[2] if c[0] == k), None)
def geometries(path):
    """[(name of the node, vertices in file units, triangles, corner uv)], unit scale"""
    T = fbx(path); us, up = 1., 1
    for p in kid(T["GlobalSettings"], "Properties70")[2]:
        if p[1][0] == b"UnitScaleFactor": us = float(p[1][4])
        if p[1][0] == b"UpAxis": up = p[1][4]          # 2 = the file has z up; Unity turns the mesh only if the import says so (the sword)
    nm = lambda n: n[1][1].split(b"\0")[0].decode("utf-8", "ignore"); mod = {n[1][0]: nm(n) for n in T["Objects"][2] if n[0] == "Model"}; piv = {n[1][0]: np.array(next((p[1][4:7] for p in (kid(n, "Properties70") or (0, 0, []))[2] if p[1][0] == b"RotationPivot"), (0, 0, 0)), float) for n in T["Objects"][2] if n[0] == "Model"}; con = {c[1][1]: c[1][2] for c in T["Connections"][2] if c[1][0] == b"OO" and c[1][2] in mod}; out = []
    for n in T["Objects"][2]:
        if n[0] != "Geometry" or kid(n, "Vertices") is None: continue
        v = np.array(kid(n, "Vertices")[1][0], float).reshape(-1, 3) - piv.get(con.get(n[1][0]), 0); pv = np.array(kid(n, "PolygonVertexIndex")[1][0]); end = np.nonzero(pv < 0)[0]; st = np.r_[0, end[:-1] + 1]; idx = np.where(pv < 0, ~pv, pv); c = []
        for k in range(1, int((end - st).max())): q = st[end - st > k]; c.append(np.stack([q, q + k, q + k + 1], 1))          # fan, corner numbers
        c = np.concatenate(c); uv = np.zeros((len(pv), 2)); l = kid(n, "LayerElementUV")
        if l: u = np.array(kid(l, "UV")[1][0], float).reshape(-1, 2); i = kid(l, "UVIndex"); m = kid(l, "MappingInformationType")[1][0]; uv = u[np.array(i[1][0])] if i else u; uv = uv if m == b"ByPolygonVertex" else u[idx]
        ml = kid(n, "LayerElementMaterial"); mi = np.array(kid(ml, "Materials")[1][0]) if ml else np.zeros(1, int); poly = np.searchsorted(end, c[:, 0]); out.append((mod.get(con.get(n[1][0]), nm(n)), v, idx[c], uv[c], mi[poly] if len(mi) > 1 else np.zeros(len(c), int) + int(mi[0] if len(mi) else 0)))
    return out, us, up
_D = {}
def docs(path):
    """{id: (class, {key: text or value})}: enough of a yaml reader for prefabs; nested keys keep their parent, lists stay as text"""
    if path in _D: return _D[path]
    import yaml; L = getattr(yaml, "CSafeLoader", yaml.SafeLoader); s = open(ROOT + path, encoding="utf-8").read(); o = {}
    for m in re.finditer(r"^--- !u!(\d+) &(-?\d+)( stripped)?\s*\n(.*?)(?=^--- !u!|\Z)", s, re.S | re.M):
        if not m[3]: d = yaml.load(m[4], Loader=L); o[int(m[2])] = (int(m[1]), d[next(iter(d))])
    _D[path] = o; return o
_G = {}
def asset(guid):
    """path of an asset by its guid; the first call reads every .meta under Assets, afterwards from the cache"""
    f = STORE + "/guids.json"
    if not _G and os.path.exists(f): _G.update(json.load(open(f)))
    if guid not in _G:
        for d, _, fs in os.walk(ROOT + "Assets"):
            for q in fs:
                if q.endswith(".meta"):
                    m = re.search(r"^guid: (\w+)", open(d + "/" + q, encoding="utf-8", errors="ignore").read(400), re.M)
                    if m: _G[m[1]] = (d + "/" + q)[len(ROOT):-5].replace("\\", "/")
        os.makedirs(STORE, exist_ok=True); json.dump(_G, open(f, "w"))
    return _G.get(guid)
v3 = lambda d: np.array([float(d[k]) for k in "xyz"]); v4 = lambda d: np.array([float(d[k]) for k in "xyzw"])
def cylinder(n=48):          # Unity's own: radius .5, from -1 to 1
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); r = np.stack([.5 * np.cos(a), 0 * a, .5 * np.sin(a)], 1); v = np.r_[r - (0, 1, 0), r + (0, 1, 0), [[0, -1, 0], [0, 1, 0]]]; k = np.arange(n); j = (k + 1) % n; t = np.r_[np.stack([k, k + n, j], 1), np.stack([j, k + n, j + n], 1), np.stack([k, j, 0 * k + 2 * n], 1), np.stack([j + n, k + n, 0 * k + 2 * n + 1], 1)]; return v, t, np.zeros((len(t), 3, 2))
def pieces(name):
    """every visible mesh of the prefab: vertices in the root's axes with the root's scale on them (what is left out is only the root's own place and turn)"""
    path = PREFABS[name]; D = docs(path); tr = {i: d for i, (c, d) in D.items() if c == 4}; go = {i: d for i, (c, d) in D.items() if c == 1}; root = next(i for i, d in tr.items() if int(d["m_Father"]["fileID"]) == 0); scale = v3(tr[root]["m_LocalScale"]); out = []
    def up(i):
        if i == root: return np.eye(3), np.zeros(3), True
        d = tr[i]; A, t, on = up(int(d["m_Father"]["fileID"])); return A @ q2m(v4(d["m_LocalRotation"])) * v3(d["m_LocalScale"]), t + A @ v3(d["m_LocalPosition"]), on and bool(go[int(d["m_GameObject"]["fileID"])]["m_IsActive"])
    byGo = {int(d["m_GameObject"]["fileID"]): i for i, d in tr.items()}
    for c, d in D.values():
        if c != 33: continue
        g = int(d["m_GameObject"]["fileID"]); i = byGo[g]; A, t, on = up(i); m = d["m_Mesh"]; r = next((q for k, q in D.values() if k == 23 and int(q["m_GameObject"]["fileID"]) == g), None)
        if not on or r is None or not r["m_Enabled"]: continue
        mats = [asset(q["guid"]) for q in r["m_Materials"] if q and q.get("guid")]; fid = int(m["fileID"])
        if fid == 10206: v, f, uv = cylinder(); mi = np.zeros(len(f), int); called = "Cylinder"
        elif fid == 10207: continue          # the flashlight's little glow disc
        else:
            p = asset(m["guid"])
            if not p: continue
            import yaml; M = yaml.load(open(ROOT + p + ".meta", encoding="utf-8"), Loader=yaml.CSafeLoader)["ModelImporter"]; gs, us, axes = geometries(ROOT + p); k = M["meshes"]["globalScale"] * (us / 100 if M["meshes"]["useFileScale"] else 1); ids = {**{int(next(iter(q["first"].values()))): q["second"] for q in M.get("internalIDToNameTable") or []}, **{int(q): w for q, w in (M.get("fileIDToRecycleName") or {}).items()}}; want = ids.get(fid); have = [q for q in gs if q[0] == want]
            if not have: have = [q for q in gs if q[0] in (go[g]["m_Name"], go[g]["m_Name"].replace("Full", ""))] or ([gs[0]] if len(gs) == 1 else [])
            if not have: have = [max(gs, key=lambda q: len(q[1]))]; print("   ? %s: mesh %s of %s taken by size: %s out of %s" % (name, fid, p.split("/")[-1], have[0][0], [q[0] for q in gs]))
            called, v, f, uv, mi = have[0]; v = v[:, [0, 2, 1]] * k * (-1, 1, -1) if M["meshes"].get("bakeAxisConversion") and axes == 2 else v * k * (-1, 1, 1); f = f[:, ::-1]; uv = uv[:, ::-1]
        x = (v @ A.T + t) * scale; f = f if np.linalg.det(A) * np.prod(scale) > 0 else f[:, ::-1]; uv = uv if np.linalg.det(A) * np.prod(scale) > 0 else uv[:, ::-1]; out.append(dict(name=go[g]["m_Name"], mesh=called, x=x, t=f, uv=uv, mi=mi, mats=mats))
    return out, D, root, scale
def item(name, scale=1.):
    """dict: x, t (all pieces together, outward triangles), pieces, and the prefab's numbers. scale = the placed copy's own scale (only the key of the start room has one)"""
    P, D, root, s = pieces(name); s = s * scale
    for p in P: p["x"] = p["x"] * scale
    o = np.cumsum([0] + [len(p["x"]) for p in P]); I = dict(name=name, pieces=P, x=np.concatenate([p["x"] for p in P]), t=np.concatenate([p["t"] + k for p, k in zip(P, o)]), scale=s, prefab=PREFABS[name])
    b = next(d for c, d in D.values() if c == 114 and "heldRotationOffsetEuler" in d); g = int((b.get("gripPointRight") or {}).get("fileID", 0)); l = int((b.get("gripPointLeft") or {}).get("fileID", 0))
    at = lambda i: (v3(D[i][1]["m_LocalPosition"]) * s, q2m(v4(D[i][1]["m_LocalRotation"]))) if i else (np.zeros(3), np.eye(3)); I["grip"], I["gripR"] = at(g); I["gripL"], I["gripLR"] = at(l)
    I["offset"] = v3(b["heldRotationOffsetEuler"]); I["wrist"] = v3(b.get("heldWristEulerOffset", dict(x=0, y=0, z=0))); I["style"] = int(b.get("gripStyle", 0)); I["type"] = int(b["_itemTypeId"]); I["socket"] = bool(b.get("heldAttachToHandSocket", 1)); I["heldLocalPosition"] = v3(b["heldLocalPosition"]); I["heldLocalEuler"] = v3(b["heldLocalEulerAngles"]); I["fields"] = b
    I["boxes"] = [(v3(d["m_Size"]) * s, v3(d["m_Center"]) * s) for c, d in D.values() if c == 65]; return I
def without(I, box):
    """the item without its loose parts: every connected piece that lies wholly inside the box (two corners, mm, item axes). A pull ring is in the way of a finger but nothing to hold on to"""
    if box is None: return I
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    x, t = I["x"], I["t"]; _, w = np.unique(np.round(x, 5), axis=0, return_inverse=True); w = w.ravel(); e = np.concatenate([t[:, :2], t[:, 1:]]); n, l = connected_components(coo_matrix((np.ones(len(e)), (w[e[:, 0]], w[e[:, 1]])), shape=(w.max() + 1,) * 2)); lo, hi = np.array(box, float) * 1e-3; ok = ((x >= lo) & (x <= hi)).all(1); off = np.bincount(l[w], ~ok, n) == 0; return dict(I, t=t[~off[l[w[t[:, 0]]]]], name=I["name"] + "_held")
AIM = np.array([.08, -.12, 1.])
def rotation(I):
    """the item's turn in the player's axes with the view level: aim * inverse(grip point) * offset (GrabbableInventoryItem.cs:753-806). None for what follows the hand"""
    if I["name"] in ("sword", "crowbar"): return None
    return (np.eye(3) if I["name"] in ("flashlight", "flaregun") else look(AIM)) @ I["gripR"].T @ euler(I["offset"])
# ---------- distances
def closest(P, A, B, C):
    """nearest point on each triangle (row by row)"""
    ab, ac, ap = B - A, C - A, P - A; d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1); bp = P - B; d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1); cp = P - C; d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1); va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2; e = 1e-30; s = np.maximum(va + vb + vc, e); Q = A + ab * (vb / s)[..., None] + ac * (vc / s)[..., None]
    for c, q in (((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), B + (C - B) * ((d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), e))[..., None]), ((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * (d2 / np.maximum(d2 - d6, e))[..., None]), ((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * (d1 / np.maximum(d1 - d3, e))[..., None]), ((d6 >= 0) & (d5 <= d6), C), ((d3 >= 0) & (d4 <= d3), B), ((d1 <= 0) & (d2 <= 0), A)): Q = np.where(c[..., None], q, Q)
    return Q
class Surface:
    """exact unsigned distance to a triangle mesh: a tree over points strewn on it finds the triangles, then the distance is worked out properly"""
    def __init__(s, x, t, step=.0012):
        from scipy.spatial import cKDTree
        a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]; ar = np.linalg.norm(np.cross(b - a, c - a), axis=1); k = ar > 1e-14; t = t[k]; a, b, c = a[k], b[k], c[k]; L = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 0); n = np.ceil(L / step).astype(int).clip(1, 400); pts, own = [], []
        for m in np.unique(n): i = np.nonzero(n == m)[0]; u, v = np.meshgrid(np.arange(m) + 1 / 3, np.arange(m) + 1 / 3); q = u + v < m; u, v = u[q] / m, v[q] / m; pts.append((a[i, None] + (b - a)[i, None] * u[None, :, None] + (c - a)[i, None] * v[None, :, None]).reshape(-1, 3)); own.append(np.repeat(i, len(u)))
        s.x, s.t, s.a, s.b, s.c = x, t, a, b, c; s.p, s.o = np.concatenate(pts), np.concatenate(own); s.tree = cKDTree(s.p); n_ = np.cross(b - a, c - a); s.n = n_ / np.linalg.norm(n_, axis=1, keepdims=True)
    def near(s, q, k=10):
        """distance, foot point, triangle"""
        _, i = s.tree.query(q, k=k, workers=2); f = s.o[i.reshape(len(q), -1)]; w = closest(q[:, None], s.a[f], s.b[f], s.c[f]); d = np.linalg.norm(w - q[:, None], axis=2); j = d.argmin(1); r = np.arange(len(q)); return d[r, j], w[r, j], f[r, j]
def inside(x, t, q, votes=2):
    """is a point inside? Signed crossings along three slightly crooked rays, the majority counts (the meshes are not all closed). votes = 0: how many of the three say so"""
    v = np.zeros(len(q), int)
    for k, ax in enumerate(((1, .0137, .0071), (.0093, 1, .0119), (.0127, .0083, 1))):
        z = np.array(ax) / np.linalg.norm(ax); u = np.cross(z, np.eye(3)[(k + 1) % 3]); u /= np.linalg.norm(u); R = np.stack([u, np.cross(z, u), z]); X = x @ R.T; P = q @ R.T; A, B, C = X[t[:, 0]], X[t[:, 1]], X[t[:, 2]]; w = np.zeros(len(q), int); lo, hi = np.minimum(np.minimum(A, B), C), np.maximum(np.maximum(A, B), C); o = np.argsort(P[:, 0]); Px = P[o]; i0, i1 = np.searchsorted(Px[:, 0], lo[:, 0]), np.searchsorted(Px[:, 0], hi[:, 0])
        m = np.nonzero(i1 > i0)[0]; n = i1[m] - i0[m]
        for part in np.array_split(np.arange(len(m)), max(1, int(n.sum() // 4000000) + 1)):
            r = np.repeat(m[part], n[part]); st = np.repeat(np.cumsum(n[part]) - n[part], n[part]); j = o[np.arange(n[part].sum()) - st + i0[r]]; keep = (P[j, 1] >= lo[r, 1]) & (P[j, 1] <= hi[r, 1]) & (P[j, 2] <= hi[r, 2]); r, j = r[keep], j[keep]; a, b, c, p = A[r], B[r], C[r], P[j]
            cr = lambda p1, p2: (p2[:, 0] - p1[:, 0]) * (p[:, 1] - p1[:, 1]) - (p2[:, 1] - p1[:, 1]) * (p[:, 0] - p1[:, 0]); e1, e2, e3 = cr(a, b), cr(b, c), cr(c, a); s = e1 + e2 + e3; h = ((e1 >= 0) & (e2 >= 0) & (e3 >= 0) | (e1 <= 0) & (e2 <= 0) & (e3 <= 0)) & (abs(s) > 1e-18); r, j, e1, e2, e3, s = r[h], j[h], e1[h], e2[h], e3[h], s[h]; zz = (e2 * A[r, 2] + e3 * B[r, 2] + e1 * C[r, 2]) / s; up_ = zz > P[j, 2]; w += np.bincount(j[up_], np.sign(s[up_]), len(q)).astype(int)
        v += w != 0
    return v >= votes if votes else v
def field(I, lo, hi, h=.0015, tag=""):
    """signed distance on a grid over the box lo..hi (item axes): negative inside. Returns (origin, step, array). Exact near the surface"""
    key = hashlib.md5(np.round(I["x"], 6).tobytes() + I["t"].astype(np.int32).tobytes() + np.round(np.r_[lo, hi, h], 5).tobytes() + open(os.path.abspath(__file__), "rb").read()[:0]).hexdigest()[:10]; f = "%s/sdf_%s%s_%s.npz" % (STORE, I["name"], tag, key)
    for f_ in (f, *(HERE + "/../../%s/game/cache/holds/" % w + os.path.basename(f) for w in ("nurse", "trucker"))):          # the same item and box as theirs: their field is read, not copied
        if os.path.exists(f_): q = np.load(f_); return q["lo"], float(q["h"]), q["d"]
    from scipy.ndimage import label
    lo = np.array(lo, float); n = np.ceil((np.array(hi) - lo) / h).astype(int) + 1; S = Surface(I["x"], I["t"]); H = 4 * h; m = np.ceil((n - 1) / 4).astype(int) + 2; g = lambda n, h: np.stack(np.meshgrid(*[lo[k] + h * np.arange(n[k]) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); G = g(n, h); d = sample((lo, H, S.tree.query(g(m, H), workers=2)[0].reshape(m)), G); i = np.nonzero(d < .012)[0]          # far away a coarse grid will do
    d[i] = S.tree.query(G[i], workers=2)[0]; i = i[d[i] < .005]
    for q in np.array_split(i, len(i) // 60000 + 1): d[q] = S.near(G[q])[0]
    free = (d > .9 * h).reshape(n); lab, c = label(free); lab = lab.ravel(); s = np.zeros(len(d), bool); q = np.nonzero(lab == 0)[0]; s[q] = inside(I["x"], I["t"], G[q])          # which side: one vote for every region the surface cuts off, only the points next to the surface one by one. .9 of a step, or the inside leaks out between two grid points
    o = np.argsort(lab, kind="stable"); cut = np.searchsorted(lab[o], np.arange(1, c + 2)); say = np.zeros(c + 1, bool); ask = [o[cut[k]:cut[k + 1]] for k in range(c)]; ask = [w[np.argsort(-d[w])[:15]] if len(w) < 3e5 else w[:: len(w) // 15] for w in ask]; v = inside(I["x"], I["t"], G[np.concatenate(ask)]); say[1:] = [w.mean() > .5 for w in np.split(v, np.cumsum([len(w) for w in ask])[:-1])]; s |= say[lab]
    d = np.where(s, -d, d).reshape(n).astype(np.float32); os.makedirs(STORE, exist_ok=True); np.savez(f, lo=lo, h=h, d=d); return lo, h, d
def sample(F, q, grad=False):
    """the field at points q, between the grid points; outside the box: the edge value plus the way to the box"""
    lo, h, d = F; u = (q - lo) / h; c = np.clip(u, 0, np.array(d.shape) - 1.001); out = np.linalg.norm(u - c, axis=1) * h; i = c.astype(int); f = (c - i).astype(np.float64); r = 0
    for a in (0, 1):
        for b in (0, 1):
            for e in (0, 1): r = r + d[i[:, 0] + a, i[:, 1] + b, i[:, 2] + e] * (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if e else 1 - f[:, 2])
    return r + out
if __name__ == "__main__":
    for n in sys.argv[1:] or PREFABS:
        I = item(n); lo, hi = I["x"].min(0), I["x"].max(0); print("== %s type %d style %d: %d vertices, %d triangles; size %s mm, middle %s mm; colliders %s" % (n, I["type"], I["style"], len(I["x"]), len(I["t"]), (1e3 * (hi - lo)).round(1), (5e2 * (hi + lo)).round(1), [((1e3 * a).round(1).tolist(), (1e3 * b).round(1).tolist()) for a, b in I["boxes"]])); print("   grip %s mm, offset %s, wrist %s; pieces %s" % ((1e3 * I["grip"]).round(1), I["offset"], I["wrist"], [(p["name"], len(p["t"]), p["mats"]) for p in I["pieces"]]))
