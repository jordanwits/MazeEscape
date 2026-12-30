"""Reads the exported FBX back and compares it with what was built; then bends the rig in the .blend and compares it with the plain skinning used for the pose tests.
blender --background --factory-startup --python check_export.py -- file.fbx file.blend"""
import bpy, sys, os, pickle
import numpy as np
from mathutils import Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import poses
fbx, blend = sys.argv[sys.argv.index("--") + 1:][:2]; G = pickle.load(open(HERE + "/cache/game%s.pkl" % os.environ.get("TRIAL", ""), "rb")); GR = ("Body", "Arms", "Head"); want = {g: np.concatenate([p["xt"] for p in G["parts"] if p["group"] == g]) for g in GR}
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=fbx); arm = next(o for o in bpy.data.objects if o.type == "ARMATURE"); print("CHECK fbx: %d bones, same names %s, scale %s" % (len(arm.data.bones), sorted(b.name for b in arm.data.bones) == sorted(G["names"]), tuple(round(v, 4) for v in arm.matrix_world.to_scale())))
head = max((np.array(arm.matrix_world @ arm.data.bones[n].head_local) - G["heads"][n]) @ (np.array(arm.matrix_world @ arm.data.bones[n].head_local) - G["heads"][n]) for n in G["names"]) ** .5
for g in GR:
    o = bpy.data.objects["Drifter_" + g]; v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3) @ np.array(o.matrix_world.to_3x3()).T + np.array(o.matrix_world.translation); w = want[g]; lo = np.abs(v.min(0) - w.min(0)).max(), np.abs(v.max(0) - w.max(0)).max(); nb = max(len(q.groups) for q in o.data.vertices); sm = [sum(e.weight for e in q.groups) for q in o.data.vertices]; print("CHECK fbx %s: %d vertices (built %d), %d tris, bounds off by %.4f mm, at most %d bones a vertex, weights add up to %.3f..%.3f, uv layers %d, materials %s" % (g, len(v), len(w), sum(len(p.vertices) - 2 for p in o.data.polygons), 1e3 * max(lo), nb, min(sm), max(sm), len(o.data.uv_layers), [m.name for m in o.data.materials]))
for g in GR:          # the materials arrive on the right triangles
    o = bpy.data.objects["Drifter_" + g]; mi = np.empty(len(o.data.polygons), np.int32); o.data.polygons.foreach_get("material_index", mi); n = {}
    for p in G["parts"]:
        if p["group"] == g: k = "Drifter_" + ("fray" if p["name"] == "frays" else p["mat"]).capitalize(); n[k] = n.get(k, 0) + len(p["t"])
    got = {m.name: int((mi == i).sum()) for i, m in enumerate(o.data.materials)}; print("CHECK fbx materials of %s: %s, %s" % (g, got, "as built" if got == n else "WRONG, built were %s" % n))
import mixing
def keys(o):          # {name: how far each vertex moves}, in the space of the scene
    K = o.data.shape_keys.key_blocks if o.data.shape_keys else []; g = lambda k: (lambda v: (k.data.foreach_get("co", v), v.reshape(-1, 3))[1])(np.empty(len(o.data.vertices) * 3, np.float32)); return {k.name: (g(k) - g(K[0])) @ np.array(o.matrix_world.to_3x3()).T for k in K[1:]}
built = {s: np.concatenate([p["sht"][s] if "sh" in p else np.zeros_like(p["xt"]) for p in G["parts"] if p["group"] == "Head"]) for s in mixing.SHAPES}
def same(o, what): k = keys(o); print("CHECK %s mouth shapes: %s, differ from the built ones by at most %.4f mm, the largest moves %.1f mm" % (what, "all there " + ", ".join(k) if list(k) == list(mixing.SHAPES) else "WRONG LIST %s" % list(k), 1e3 * max(np.abs(k[q] - built[q]).max() for q in built if q in k), 1e3 * max(np.linalg.norm(v, axis=1).max() for v in k.values())))
same(bpy.data.objects["Drifter_Head"], "fbx"); print("CHECK fbx, meshes without shapes: %s" % [g for g in GR if not bpy.data.objects["Drifter_" + g].data.shape_keys])
print("CHECK fbx joints off by %.4f mm" % (head * 1e3))
bpy.ops.wm.open_mainfile(filepath=blend); arm = next(o for o in bpy.data.objects if o.type == "ARMATURE"); miss = [i.name for i in bpy.data.images if i.source == "FILE" and not os.path.exists(bpy.path.abspath(i.filepath))]; print("CHECK blend: textures %s, missing %s" % ([i.filepath for i in bpy.data.images if i.source == "FILE"], miss))
for pose in ("crouch", "swing", "run"):
    names, h0, R, P = poses.joints(G, pose)
    for n, q in zip(names, G["names"]):
        b = arm.pose.bones[q]; r = np.array(arm.data.bones[q].matrix_local.to_3x3()); m = Matrix((R[n] @ r).tolist()).to_4x4(); m.translation = P[n]; b.matrix = m; bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); A = np.array([R[n] for n in names]); t = np.array([P[n] - R[n] @ h0[n] for n in names]); worst = 0
    for g in GR:
        ps = [p for p in G["parts"] if p["group"] == g]; w = np.concatenate([np.einsum("vij,vj->vi", np.einsum("vb,bij->vij", p["W"], A), p["xt"]) + p["W"] @ t for p in ps]); e = bpy.data.objects["Drifter_" + g].evaluated_get(dg).to_mesh(); v = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", v); worst = max(worst, np.abs(v.reshape(-1, 3) - w).max())
    print("CHECK rig bent into '%s': differs from the test poses by at most %.3f mm" % (pose, worst * 1e3))
same(bpy.data.objects["Drifter_Head"], "blend"); mix = dict(Mouth_Open=.6, Mouth_Round=.5); K = bpy.data.objects["Drifter_Head"].data.shape_keys.key_blocks          # talking while running
for q, v in mix.items(): K[q].value = v
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); ps = [p for p in mixing.mixed(G, mix)["parts"] if p["group"] == "Head"]; w = np.concatenate([np.einsum("vij,vj->vi", np.einsum("vb,bij->vij", p["W"], A), p["xt"]) + p["W"] @ t for p in ps]); e = bpy.data.objects["Drifter_Head"].evaluated_get(dg).to_mesh(); v = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", v); print("CHECK talking while in '%s': differs by at most %.3f mm" % (pose, 1e3 * np.abs(v.reshape(-1, 3) - w).max()))
