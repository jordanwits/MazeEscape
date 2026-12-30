"""Reads the clothes' correction shapes (drape_fix.py) back from the exported FBX and compares them with what was built; then bends the rig in the .blend, sets each shape by the rule of drive.py and compares with the test poses.
blender --background --factory-startup --python check_fit.py -- file.fbx file.blend"""
import bpy, sys, os, pickle
import numpy as np
from mathutils import Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import poses, drive
fbx, blend = sys.argv[sys.argv.index("--") + 1:][:2]; G = pickle.load(open(HERE + "/cache/game%s.pkl" % os.environ.get("TRIAL", ""), "rb")); GR = ("Body", "Arms", "Head"); names_ = [q["name"] for q in G["drive"]["shapes"]]
def built(g, s):
    o = []
    for p in G["parts"]:
        if p["group"] == g:
            d = np.zeros_like(p["xt"], dtype=float)
            if s in p.get("fit", {}): i, dx, _ = p["fit"][s]; d[i] = dx
            o.append(d)
    return np.concatenate(o)
def co(k, n): v = np.empty(n * 3, np.float32); k.data.foreach_get("co", v); return v.reshape(-1, 3)
def same(what):
    for g in GR:
        o = bpy.data.objects["Drifter_" + g]; K = o.data.shape_keys.key_blocks if o.data.shape_keys else []; n = len(o.data.vertices); M = np.array(o.matrix_world.to_3x3()).T; got = {k.name: (co(k, n) - co(K[0], n)) @ M for k in K[1:] if k.name.startswith("Fit_")} if len(K) else {}; want = {s: b for s in names_ for b in [built(g, s)] if np.abs(b).max() > 0}
        print("CHECK %s %s: %s, off by at most %.4f mm, the largest moves %.0f mm" % (what, g, "all %d fit shapes there" % len(want) if sorted(got) == sorted(want) else "WRONG LIST %s, built %s" % (sorted(got), sorted(want)), 1e3 * max([np.abs(got[s] - want[s]).max() for s in want if s in got] + [0]), 1e3 * max([np.linalg.norm(b, axis=1).max() for b in want.values()] + [0])))
def normals():
    """the importer throws the shapes' normals away, so they are read straight from the file"""
    from io_scene_fbx import parse_fbx; T = parse_fbx.parse(fbx)[0]; geo = [e for o in T.elems if o.id == b"Objects" for e in o.elems if e.id == b"Geometry"]; L = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float); worst, most, k = 0., 0., 0
    for e in geo:
        s = e.props[1].split(b"\x00")[0].decode()
        if not s.startswith("Fit_"): continue
        q = {c.id: np.array(c.props[0]) for c in e.elems if c.id in (b"Indexes", b"Vertices", b"Normals")}; i, dx, dn = q[b"Indexes"], q[b"Vertices"].reshape(-1, 3), q[b"Normals"].reshape(-1, 3); best = 9.
        for g in GR:
            a = 0; w = []; v = []; r = []
            for p in G["parts"]:
                if p["group"] != g: continue
                if s in p.get("fit", {}): f = p["fit"][s]; w.append(a + f[0]); v.append(f[1]); r.append(f[2])
                a += len(p["xt"])
            if w and sum(map(len, w)) == len(i):
                w, v, r = (np.concatenate(z) for z in (w, v, r)); j = np.argsort(w)
                if (w[j] == i).all(): best = min(best, max(np.abs(dn - r[j] @ L.T).max(), np.abs(dx / max(1e-9, np.abs(dx).max()) - v[j] @ L.T / max(1e-9, np.abs(v).max())).max())); most = max(most, np.linalg.norm(r, axis=1).max())
        worst = max(worst, best); k += 1
    print("CHECK fbx: the normals of %d fit shapes are those of drape_fix.py, off by at most %.5f (the largest turns a normal by %.2f)" % (k, worst, most) if worst < .001 else "CHECK fbx: WRONG NORMALS in the fit shapes, off by %.3f" % worst)
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=fbx); same("fbx"); normals(); bpy.ops.wm.open_mainfile(filepath=blend); same("blend"); arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
for pose in ("crouch", "sneak", "swing", "run2"):
    names, h0, R, P, _ = poses.world(G, pose); w = drive.weights_of(G["drive"], dict(R)); worst = 0
    for n, q in zip(names, G["names"]): b = arm.pose.bones[q]; m = Matrix((R[n] @ np.array(arm.data.bones[q].matrix_local.to_3x3())).tolist()).to_4x4(); m.translation = P[n]; b.matrix = m; bpy.context.view_layer.update()
    for g in GR:
        K = bpy.data.objects["Drifter_" + g].data.shape_keys
        for k in K.key_blocks if K else []:
            if k.name in w: k.value = w[k.name]
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); Q = poses.skin(G, pose); low = None
    for g in GR:
        a = np.concatenate([x for p, (x, _) in zip(G["parts"], Q) if p["group"] == g]); e = bpy.data.objects["Drifter_" + g].evaluated_get(dg).to_mesh(); v = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", v); d = a - v.reshape(-1, 3); low = np.median(d, 0) if low is None else low; worst = max(worst, np.abs(d - low).max())
    print("CHECK clothes in '%s': differ from the test pose by at most %.3f mm ; %s" % (pose, 1e3 * worst, " ".join("%s %.2f" % (k[4:], v) for k, v in w.items() if v > 0)))
