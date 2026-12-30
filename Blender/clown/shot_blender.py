"""Blender side of shot.py"""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); J = json.load(open(sys.argv[sys.argv.index("--") + 1])); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
import card; sys.argv = sys.argv[:1]; import rig
d = np.load(J["npz"]); x, n, t, uv, mi = (d[k] for k in ("x", "n", "t", "uv", "mi")); me = bpy.data.meshes.new("j"); me.vertices.add(len(x)); me.vertices.foreach_set("co", x.ravel()); me.loops.add(len(t) * 3); me.loops.foreach_set("vertex_index", t.astype(np.int32).ravel()); me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.arange(len(t), dtype=np.int32) * 3); me.update(calc_edges=True); l = me.uv_layers.new(name="UVMap"); l.data.foreach_set("uv", uv.ravel()); me.polygons.foreach_set("use_smooth", np.ones(len(t), bool)); me.normals_split_custom_set_from_vertices(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
if J.get("plain"): mats = {k: bpy.data.materials.new(k) for k in rig.MATS}
else: mats = rig.materials(J["tex"])
for m in rig.MATS: me.materials.append(mats[m])
me.polygons.foreach_set("material_index", mi.astype(np.int32)); ob = bpy.data.objects.new("j", me); sc.collection.objects.link(ob); ob.shadow_terminator_geometry_offset = 1.0
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; sun_shadow = True
def area(loc, at, size, power, col, shadow=True): l = bpy.data.lights.new("a", "AREA"); l.size = size; l.energy = power; l.color = col; l.use_shadow = shadow; o = bpy.data.objects.new("a", l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
def spot(loc, at, power, angle, col, shadow=True): l = bpy.data.lights.new("s", "SPOT"); l.energy = power; l.color = col; l.spot_size = math.radians(angle); l.spot_blend = .6; l.shadow_soft_size = .02; l.use_shadow = shadow; o = bpy.data.objects.new("s", l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
sc.render.engine = "CYCLES"; print("RENDER ON", card.use(sc)); cy = sc.cycles; cy.samples = J["samples"]; cy.use_denoising = True; cy.max_bounces = 4; sc.view_settings.view_transform = "AgX" if J["lights"] != "flat" else "Standard"; L = J["lights"]
f = bpy.data.meshes.new("f"); s = 12; f.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)]); fo = bpy.data.objects.new("f", f); sc.collection.objects.link(fo); fm = bpy.data.materials.new("f"); fm.use_nodes = True; fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.06, .06, .062, 1); fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .85; f.materials.append(fm)
for c in J["cams"]:
    for o in [o for o in sc.objects if o.type in ("LIGHT", "CAMERA")]: bpy.data.objects.remove(o)
    a = math.radians(c["turn"]); R = lambda p: (p[0] * math.cos(a) - p[1] * math.sin(a), p[0] * math.sin(a) + p[1] * math.cos(a), p[2]); at = (0, 0, 1.5)
    if L == "studio": bg.inputs[0].default_value = (.06, .064, .072, 1); bg.inputs[1].default_value = 1; area(R((-2.8, -3.9, 4.2)), at, 2.2, 480, (1, .95, .88)); area(R((4.2, -2.1, 2.4)), at, 2.6, 110, (.78, .88, 1)); area(R((2.1, 3.9, 3.8)), at, 1.8, 330, (.85, .92, 1)); area(R((-3.3, 3.0, 2.2)), at, 1.5, 110, (1, .9, .8))
    elif L == "game": bg.inputs[0].default_value = (.010, .012, .015, 1); bg.inputs[1].default_value = 1; spot(R((.25, -4.2, 1.65)), (0, 0, 1.7), 520, 42, (1, .95, .86), False); area(R((-2.6, -.6, 2.6)), at, .3, 60, (1, .55, .22), False); area(R((2.2, 2.6, 2.8)), at, .3, 45, (1, .58, .25), False)
    elif L == "menu": bg.inputs[0].default_value = (.012, .014, .018, 1); bg.inputs[1].default_value = 1; area(R((-2.2, -2.4, 3.6)), at, .8, 210, (1, .82, .62)); area(R((2.6, 2.2, 3.4)), at, .8, 240, (.65, .78, 1)); area(R((3.0, -2.4, 1.2)), at, 2, 14, (.6, .7, 1))
    else: bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 1
    cd = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cd); sc.collection.objects.link(co); co.location = c["loc"]; co.rotation_euler = (Vector(c["at"]) - Vector(c["loc"])).to_track_quat("-Z", "Y").to_euler(); sc.camera = co
    if "ortho" in c: cd.type = "ORTHO"; cd.ortho_scale = c["ortho"] * max(1, c["res"][0] / c["res"][1])
    else: cd.sensor_fit = "VERTICAL"; cd.sensor_height = 24; cd.lens = c["lens"]
    sc.render.resolution_x, sc.render.resolution_y = c["res"]; sc.render.filepath = J["out"] + "/" + c["name"] + ".png"; sc.render.image_settings.file_format = "PNG"; bpy.ops.render.render(write_still=True)
