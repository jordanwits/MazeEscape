"""Reads a binary FBX and gives its skeleton and bind poses the way Unity's importer does: file axes (y up, right-handed) with x turned round, metres, translations times the import scale.
    python unity_axes.py            proves that on the Tourists, for whom Unity's own numbers are on disk: every bone in Tourist_*.fbx.meta (skeleton), and in Tourist_*.prefab the bounds of each skinned mesh in the axes of its
                                    root bone. Those bounds come out right only if corners, bind poses and bones all do. (They were scaled by hand by the import scale when the characters were made taller: the extra k below)"""
import itertools, os, re, struct, sys, zlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); ROOT = os.environ.get("UNITY_PROJECT", HERE + "/../../../../..") + "/"
def fbx(path):
    b = open(path, "rb").read(); assert b[:20] == b"Kaydara FBX Binary  ", path; big = struct.unpack_from("<I", b, 23)[0] >= 7500
    def node(o):
        end, n, _ = struct.unpack_from("<QQQ" if big else "<III", b, o); o += 24 if big else 12; l = b[o]; name = b[o + 1:o + 1 + l].decode(); o += 1 + l; P, C = [], []
        if end == 0: return None, o
        for _ in range(n):
            t = chr(b[o]); o += 1
            if t in "YCIFDL": f = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}[t]; P.append(struct.unpack_from(f, b, o)[0]); o += struct.calcsize(f)
            elif t in "SR": l, = struct.unpack_from("<I", b, o); P.append(b[o + 4:o + 4 + l]); o += 4 + l
            else: c, enc, cl = struct.unpack_from("<III", b, o); o += 12; d = np.dtype({"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "<i1"}[t]); k = cl if enc else c * d.itemsize; P.append(np.frombuffer(zlib.decompress(b[o:o + k]) if enc else b[o:o + k], d, c)); o += k
        while o < end:
            x, o = node(o)
            if x is None: break
            C.append(x)
        return (name, P, C), end
    out, o = {}, 27
    while o < len(b):
        x, o = node(o)
        if x is None: break
        out[x[0]] = x
    return out
kid = lambda n, k: next((c for c in n[2] if c[0] == k), None)
called = lambda n: n[1][1].split(b"\0")[0].decode("utf-8", "ignore")
def turn(deg):
    """FBX euler angles XYZ as a matrix"""
    x, y, z = np.radians(np.asarray(deg, float)); c, s = np.cos, np.sin; return np.array([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]]) @ np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]]) @ np.array([[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]])
def quat(R):
    """matrix to quaternion x, y, z, w with w >= 0"""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0], [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0], [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3; w, v = np.linalg.eigh(K); q = v[:, -1]; return q if q[3] >= 0 else -q
class Model:
    """nodes: {name: (parent or None, local place, local turn 3x3)}; world: {name: 4x4}; meshes: {name: dict(bones, bind = {bone: 4x4}, weighted = the bones that move at least one corner, x = corners, w = {bone: (corners, weights)})}, all in Unity's axes and metres"""
    def __init__(s, path, scale=1.):
        T = fbx(path); us = next(float(p[1][4]) for p in kid(T["GlobalSettings"], "Properties70")[2] if p[1][0] == b"UnitScaleFactor") / 100 * scale; O = {n[1][0]: n for n in T["Objects"][2]}; X = np.diag([-1., 1, 1, 1]); up, down = {}, {}
        for c in T["Connections"][2]:
            if c[1][0] == b"OO" and c[1][1] in O and c[1][2] in O: up.setdefault(c[1][1], []).append(c[1][2]); down.setdefault(c[1][2], []).append(c[1][1])
        M = {i for i, n in O.items() if n[0] == "Model"}; s.nodes, W = {}, {}
        def world(i):
            if i not in W:
                p = {q[1][0]: q[1][4:7] for q in (kid(O[i], "Properties70") or (0, 0, []))[2]}; g = lambda k, d: np.array(p.get(k, (d,) * 3), float); R = turn(g(b"PreRotation", 0)) @ turn(g(b"Lcl Rotation", 0)); A = np.eye(4); A[:3, :3] = R * g(b"Lcl Scaling", 1); A[:3, 3] = g(b"Lcl Translation", 0); parent = next((j for j in up.get(i, []) if j in M), None); W[i] = (world(parent) if parent else np.eye(4)) @ A
                L = X @ A @ X; s.nodes[called(O[i])] = (called(O[parent]) if parent else None, L[:3, 3] * us, X[:3, :3] @ R @ X[:3, :3])
            return W[i]
        for i in M: world(i)
        def metres(A): A = X @ A @ X; A = A.copy(); A[:3, 3] *= us; return A
        s.world = {called(O[i]): metres(W[i]) for i in M}; s.meshes = {}
        for i, n in O.items():
            if n[0] != "Geometry" or n[1][2] != b"Mesh": continue
            node = next(j for j in up[i] if j in M); m = dict(bind={}, weighted=set(), w={}, x=np.array(kid(n, "Vertices")[1][0], float).reshape(-1, 3) * (-1, 1, 1) * us, shapes=[]); s.meshes[called(O[node])] = m
            for d in down.get(i, []):
                if O[d][1][2] == b"BlendShape": m["shapes"] = [called(O[c]) for c in down[d]]
                for c in down.get(d, []) if O[d][1][2] == b"Skin" else []:
                    b = called(O[next(j for j in down[c] if j in M)]); L = np.array(kid(O[c], "TransformLink")[1][0]).reshape(4, 4).T; m["bind"][b] = metres(np.linalg.inv(L) @ W[node]); w = kid(O[c], "Weights")
                    if w and np.max(w[1][0], initial=0) > 0: m["weighted"].add(b); m["w"][b] = np.array(kid(O[c], "Indexes")[1][0]), np.array(w[1][0], float)
    def bounds(s, mesh, root, world=None):
        """middle and half size of a skinned mesh in the axes of its root bone, as Unity works it out: every bone carries the box round its own corners (in its own axes), and the boxes are put together"""
        m, world = s.meshes[mesh], world or s.world; lo, hi = np.full(3, np.inf), np.full(3, -np.inf); back = np.linalg.inv(world[root])
        for b, (i, w) in m["w"].items():
            if not (w > 0).any(): continue
            B = m["bind"][b]; x = m["x"][i[w > 0]] @ B[:3, :3].T + B[:3, 3]; c = np.array(list(itertools.product(*zip(x.min(0), x.max(0))))); A = back @ world[b]; y = c @ A[:3, :3].T + A[:3, 3]; lo, hi = np.minimum(lo, y.min(0)), np.maximum(hi, y.max(0))
        return (lo + hi) / 2, (hi - lo) / 2
def proof():
    worst = [0, 0, 0]
    for who in ("Teal", "Mustard", "Coral", "Violet"):
        f = ROOT + "Assets/Characters/Tourists/Models/Tourist_%s.fbx" % who; meta = open(f + ".meta", encoding="utf-8").read(); k = float(re.search(r"^    globalScale: ([\d.]+)", meta, re.M)[1]); M = Model(f, k); v = lambda s: np.array([float(q) for q in re.findall(r"[xyzw]: ([-\d.e]+)", s)]); n = 0
        for nm, _, p, q in re.findall(r"    - name: (\S+)\n      parentName: (\S*)\n      position: (.*)\n      rotation: (.*)", meta):
            if nm in M.nodes and nm.startswith("mixamorig"): p0, R0 = M.nodes[nm][1:]; worst[0] = max(worst[0], np.abs(p0 - v(p)).max()); worst[1] = max(worst[1], np.degrees(2 * np.arccos(min(abs(quat(R0) @ v(q)) / np.linalg.norm(v(q)), 1)))); n += 1
        s = open(ROOT + "Assets/Prefabs/Characters/Tourist_%s.prefab" % who, encoding="utf-8").read(); D = dict(re.findall(r"^--- !u!\d+ &(-?\d+)[^\n]*\n(.*?)(?=^--- !u!|\Z)", s, re.S | re.M)); name = lambda i: re.search(r"m_Name: (.*)", D[i])[1]; own = lambda t: re.search(r"m_GameObject: \{fileID: (-?\d+)", t)[1]; seen = 0
        for t in D.values():
            if not t.startswith("SkinnedMeshRenderer"): continue
            root = name(own(D[re.search(r"m_RootBone: \{fileID: (-?\d+)", t)[1]])); c, e = (v(re.search(r"m_%s: (.*)" % q, t)[1]) for q in ("Center", "Extent")); mc, me = M.bounds(name(own(t)), root); worst[2] = max(worst[2], np.abs(mc * k - c).max(), np.abs(me * k - e).max()); seen += 1
        print("Tourist_%-8s %d bones and %d mesh bounds compared" % (who, n, seen))
    print("largest difference to what Unity wrote: places %.6f m, turns %.4f degrees, bounds %.6f m" % tuple(worst)); return worst
if __name__ == "__main__": sys.exit(any(w > t for w, t in zip(proof(), (1e-5, .02, 1e-4))))
