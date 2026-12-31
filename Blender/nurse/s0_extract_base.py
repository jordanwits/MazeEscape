"""Pull the CC0 realistic female body out of Blender Studio's Human Base Meshes bundle.

Writes cache/base_L{0..3}.npz: vertex positions at each multires level, the quads, the UVs and the
sculpt face sets. Vertices 0..n0-1 are the same points at every level, which is what lets the game
mesh for the face and hands reuse the base topology later on.

Run:  blender --background --factory-startup --disable-autoexec --python s0_extract_base.py
"""
import bpy, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "source_cc0", "human-base-meshes", "human-base-meshes-bundle-v1.4.1",
                   "human_base_meshes_bundle.blend")
OUT = os.path.join(HERE, "cache")

bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(SRC, link=False) as (a, b):
    b.objects = [n for n in a.objects if n.startswith("GEO-body_female_realistic")]
body = next(o for o in b.objects if o.name == "GEO-body_female_realistic")
sc = bpy.context.scene
for o in b.objects:
    sc.collection.objects.link(o)
body.location = (0, 0, 0)
mr = next(m for m in body.modifiers if m.type == "MULTIRES")


def grab(me):
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co)
    loops = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", loops)
    start = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", start)
    total = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", total)
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get("uv", uv)
    d = dict(co=co.reshape(-1, 3), loops=loops, start=start, total=total, uv=uv.reshape(-1, 2))
    fs = me.attributes.get(".sculpt_face_set")
    if fs:
        v = np.empty(len(me.polygons), np.int32); fs.data.foreach_get("value", v); d["face_set"] = v
    return d


for lv in (0, 1, 2, 3):
    mr.levels = lv
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    ev = body.evaluated_get(dg); me = ev.to_mesh()
    d = grab(me)
    np.savez(os.path.join(OUT, "base_L%d.npz" % lv), **d)
    print("LEVEL", lv, "verts", len(d["co"]), "faces", len(d["start"]), "lo", d["co"].min(0).round(3), "hi", d["co"].max(0).round(3), "face_set" in d)
    ev.to_mesh_clear()
for o in b.objects:
    if ".eye." in o.name:
        side = o.name[-1]
        m = body.matrix_world.inverted() @ o.matrix_world
        d = grab(o.data)
        M = np.array(o.matrix_basis)
        co = d["co"] * np.array(o.scale) @ np.array(o.rotation_euler.to_matrix()).T
        # eye objects sit in world space next to the body; the body was at x = -2.264 in the bundle
        loc = np.array(o.location); 
        print("EYE", o.name, "loc", loc.round(4), "scale", tuple(round(s, 4) for s in o.scale), "rot", tuple(round(r, 3) for r in o.rotation_euler), "parentinv", [[round(x, 3) for x in r] for r in o.matrix_parent_inverse])
        d["co"] = co.astype(np.float32); d["loc"] = loc
        np.savez(os.path.join(OUT, "base_eye_%s.npz" % side), **d)
