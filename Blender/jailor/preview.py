"""Clay / textured preview renders of working meshes (.npz), on the GPU when it is free (no game running), else the CPU.

Run:  blender --background --factory-startup --threads 4 --python preview.py -- job.json [camera ...]

job = {
  "out": dir, "samples": 24, "world": [r,g,b], "lights": "body" | "face" | "flat",
  "meshes": [{"npz": path, "color": [r,g,b], "rough": 0.6, "smooth": true, "sss": 0.0,
              "attr": "name of a per-vertex rgb array in the npz to use as colour"}],
  "cams": [{"name": "front", "loc": [x,y,z], "at": [x,y,z], "lens": 80, "ortho": null, "res": [w,h]}]
}
npz needs: co (n,3) and either tris (m,3) or loops/start/total.
Listing camera names after the job renders only those, so separate cameras can run in parallel.
"""
import bpy, sys, os, json
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
job = json.load(open(argv[0]))
only = set(argv[1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def build(name, d, smooth=True):
    co = d["co"].astype(np.float32)
    me = bpy.data.meshes.new(name)
    if "tris" in d:
        t = d["tris"].astype(np.int32)
        loops = t.reshape(-1); start = np.arange(len(t), dtype=np.int32) * 3
    else:
        loops = d["loops"].astype(np.int32); start = d["start"].astype(np.int32)
    me.vertices.add(len(co)); me.vertices.foreach_set("co", co.reshape(-1))
    me.loops.add(len(loops)); me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(start)); me.polygons.foreach_set("loop_start", start)
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(len(start), bool(smooth)))
    me.validate(verbose=False)
    if "nrm" in d: me.normals_split_custom_set_from_vertices(d["nrm"].astype(np.float32))
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    return o


for i, m in enumerate(job["meshes"]):
    d = np.load(m["npz"])
    o = build("m%d" % i, d, m.get("smooth", True))
    mat = bpy.data.materials.new("mat%d" % i); mat.use_nodes = True
    nt = mat.node_tree; b = nt.nodes["Principled BSDF"]
    c = m.get("color", [0.42, 0.37, 0.34])
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = m.get("rough", 0.55)
    if m.get("sss"):
        b.inputs["Subsurface Weight"].default_value = m["sss"]
        b.inputs["Subsurface Radius"].default_value = (0.0036, 0.0014, 0.0008)
        b.inputs["Subsurface Scale"].default_value = 1.0
    if m.get("attr"):
        a = o.data.color_attributes.new("col", "FLOAT_COLOR", "POINT")
        v = d[m["attr"]].astype(np.float32); v4 = np.ones((len(v), 4), np.float32); v4[:, :3] = v[:, :3]
        a.data.foreach_set("color", v4.reshape(-1))
        n = nt.nodes.new("ShaderNodeVertexColor"); n.layer_name = "col"
        nt.links.new(n.outputs[0], b.inputs["Base Color"])
    if m.get("wire"):
        wn = nt.nodes.new("ShaderNodeWireframe"); wn.use_pixel_size = True; wn.inputs[0].default_value = m["wire"]
        mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[6].default_value = (*c, 1); mx.inputs[7].default_value = (.01, .012, .015, 1)
        nt.links.new(wn.outputs[0], mx.inputs[0]); nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    o.data.materials.append(mat)

sc.render.engine = "CYCLES"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import card; print("RENDER ON", card.use(sc))
sc.cycles.samples = job.get("samples", 24); sc.cycles.use_denoising = True
sc.cycles.max_bounces = 4
sc.view_settings.view_transform = "AgX"
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (*job.get("world", [0.07, 0.075, 0.085]), 1)


def area(loc, at, size, power, col):
    l = bpy.data.lights.new("a", "AREA"); l.size = size; l.energy = power; l.color = col
    o = bpy.data.objects.new("a", l); sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


def rig(kind, at):
    at = Vector(at)
    if kind == "body":
        return [area(at + Vector((-1.8, -2.4, 1.6)), at, 0.7, 95, (1, .95, .9)),
                area(at + Vector((2.2, 1.4, 1.4)), at, 0.8, 80, (.7, .8, 1)),
                area(at + Vector((2.4, -2.0, 0.2)), at, 2.0, 14, (.85, .9, 1)),
                area(at + Vector((-1.6, 2.4, 1.0)), at, 1.2, 40, (.9, .92, 1))]
    if kind == "face":
        return [area(at + Vector((-0.75, -0.85, 0.62)), at, 0.30, 10, (1, .95, .9)),
                area(at + Vector((0.8, 0.5, 0.4)), at, 0.30, 8, (.7, .8, 1)),
                area(at + Vector((0.9, -0.8, -0.05)), at, 0.8, 1.6, (.85, .9, 1))]
    if kind == "rake":   # hard side light: shows every lump
        return [area(at + Vector((-1.2, -0.35, 0.35)), at, 0.12, 12, (1, 1, 1)),
                area(at + Vector((1.2, -0.6, 0.1)), at, 0.8, 1.5, (.8, .88, 1))]
    return [area(at + Vector((0, -3, 1)), at, 4, 120, (1, 1, 1)), area(at + Vector((0, 3, 1)), at, 4, 60, (1, 1, 1))]


cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.clip_start = 0.01
for c in job["cams"]:
    if only and c["name"] not in only:
        continue
    ls = rig(c.get("lights", job.get("lights", "body")), c.get("light_at", c["at"]))
    cam.location = c["loc"]
    cam.rotation_euler = (Vector(c["at"]) - Vector(c["loc"])).to_track_quat("-Z", "Y").to_euler()
    if c.get("ortho"):
        cam.data.type = "ORTHO"; cam.data.ortho_scale = c["ortho"]
    else:
        cam.data.type = "PERSP"; cam.data.lens = c.get("lens", 80)
    sc.render.resolution_x, sc.render.resolution_y = c.get("res", [640, 800])
    sc.render.filepath = os.path.join(job["out"], c["name"] + ".png")
    bpy.ops.render.render(write_still=True)
    print("RENDERED", sc.render.filepath)
    for l in ls:
        bpy.data.objects.remove(l)
