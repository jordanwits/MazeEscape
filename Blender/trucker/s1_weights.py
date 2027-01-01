"""Heat-diffusion skin weights for the bare base body. Everything the character wears copies its weights from here."""
import bpy, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import joints
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
d = np.load(HERE + "/cache/base_L0.npz"); hi = np.load(HERE + "/cache/base_L3.npz")["co"][:len(d["co"])]
me = bpy.data.meshes.new("body"); me.vertices.add(len(hi)); me.vertices.foreach_set("co", hi.reshape(-1))
me.loops.add(len(d["loops"])); me.loops.foreach_set("vertex_index", d["loops"]); me.polygons.add(len(d["start"])); me.polygons.foreach_set("loop_start", d["start"])
me.update(calc_edges=True); me.validate()
body = bpy.data.objects.new("body", me); sc.collection.objects.link(body)
arm = bpy.data.armatures.new("rig"); rig = bpy.data.objects.new("rig", arm); sc.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode="EDIT"); eb = {}
for n, p, h, t in joints.bones():
    b = arm.edit_bones.new(n); b.head = h; b.tail = t; eb[n] = b
    if p: b.parent = eb[p]
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.select_all(action="DESELECT"); body.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig
bpy.ops.object.parent_set(type="ARMATURE_AUTO")
names = [b[0] for b in joints.bones()]; gi = {g.index: names.index(g.name) for g in body.vertex_groups if g.name in names}
W = np.zeros((len(me.vertices), len(names)), np.float32)
for v in me.vertices:
    for g in v.groups:
        if g.group in gi: W[v.index, gi[g.group]] = g.weight
s = W.sum(1); print("unweighted verts", int((s < 1e-4).sum()), "max sum", s.max())
bad = np.nonzero(s < 1e-4)[0]
if len(bad):
    ok = np.nonzero(s >= 1e-4)[0]
    for i in bad: W[i] = W[ok[np.argmin(((hi[ok] - hi[i]) ** 2).sum(1))]]
W /= W.sum(1, keepdims=True)
np.savez(HERE + "/cache/base_weights.npz", W=W, names=np.array(names))
print("WEIGHTS", W.shape, "bones used", int((W.max(0) > 0.05).sum()))
