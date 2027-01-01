"""Renders the parts in cache/final. Run by shot.py through Blender:  scene.py -- job.json camera
Every part is one cache/final/<part>.npz: co (A-pose), stand (standing pose), tris, uv (one per vertex, 0..1; split vertices at texture seams), tex (name of its texture set in ../textures/businessman),
optionally nrm / nrm_stand (vertex normals), kind (cloth, skin, hair, hard, eye), color, rough, metal (used where tex is empty), col (n,3 vertex colours, linear)"""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); J = json.load(open(sys.argv[sys.argv.index("--") + 1])); cam = next(c for c in J["cams"] if c["name"] == sys.argv[sys.argv.index("--") + 2]); TEX = J.get("tex") or HERE + "/../textures/businessman"
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; clay = int(J.get("clay", 0)); DM = {}
def material(name, d):
    kind = str(d["kind"]) if "kind" in d else "cloth"; tx = str(d["tex"]) if "tex" in d else ""; key = (kind, tx, name if not tx else "", "alpha" in d and bool(d["alpha"])); 
    if key in DM: return DM[key]
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; L = nt.links.new; N = nt.nodes.new; have = lambda k: tx and os.path.exists("%s/%s_%s.png" % (TEX, tx, k))
    def im(k, srgb): n = N("ShaderNodeTexImage"); n.image = bpy.data.images.load("%s/%s_%s.png" % (TEX, tx, k), check_existing=True); n.image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"; n.image.alpha_mode = "CHANNEL_PACKED"; return n
    b.inputs["Base Color"].default_value = (*[float(q) for q in (d["color"] if "color" in d else (.42, .38, .35))], 1); b.inputs["Roughness"].default_value = float(d["rough"]) if "rough" in d else .7; b.inputs["Metallic"].default_value = float(d["metal"]) if "metal" in d else 0; b.inputs["Specular IOR Level"].default_value = .25 if kind == "cloth" else .05 if kind == "hair" else .45
    if have("BaseColor") and not clay:
        c = im("BaseColor", True); L(c.outputs[0], b.inputs["Base Color"])
        if kind == "hair" or ("alpha" in d and bool(d["alpha"])): q = N("ShaderNodeMath"); q.operation = "GREATER_THAN"; q.inputs[1].default_value = .5; L(c.outputs[1], q.inputs[0]); L((q if J.get("cut", 0) else c).outputs[0 if J.get("cut", 0) else 1], b.inputs["Alpha"])
    elif "col" in d and not clay: n = N("ShaderNodeVertexColor"); n.layer_name = "col"; L(n.outputs[0], b.inputs["Base Color"])
    if have("BaseColor") and clay and kind == "hair": c = im("BaseColor", True); L(c.outputs[1], b.inputs["Alpha"])
    if have("Normal") and clay != 2: n = im("Normal", False); k = N("ShaderNodeNormalMap"); k.uv_map = "UVMap"; L(n.outputs[0], k.inputs["Color"]); L(k.outputs[0], b.inputs["Normal"])
    if have("MOS") and not clay:
        n = im("MOS", False); s = N("ShaderNodeSeparateColor"); L(n.outputs[0], s.inputs[0]); L(s.outputs[0], b.inputs["Metallic"]); i = N("ShaderNodeMath"); i.operation = "SUBTRACT"; i.inputs[0].default_value = 1.; L(n.outputs[1], i.inputs[1]); L(i.outputs[0], b.inputs["Roughness"])
        if kind in ("cloth", "skin"): r = N("ShaderNodeMapRange"); s_ = kind == "skin"; [setattr(r.inputs[k], "default_value", v) for k, v in (("From Min", .50 if s_ else .45), ("From Max", .88 if s_ else .68), ("To Min", .36 if s_ else .46), ("To Max", .10 if s_ else 0.))]; L(i.outputs[0], r.inputs["Value"]); L(r.outputs[0], b.inputs["Specular IOR Level"])          # rough cloth lit from behind must not flare up white; Unity's Lit shader has a sixth of the ray tracer's glare there
    if kind == "skin": b.inputs["Subsurface Weight"].default_value = .10; b.inputs["Subsurface Radius"].default_value = (.010, .0035, .0018); b.inputs["Subsurface Scale"].default_value = 1.
    if clay: b.inputs["Base Color"].default_value = (.32, .30, .28, 1); b.inputs["Roughness"].default_value = .62; b.inputs["Metallic"].default_value = 0
    DM[key] = m; return m
only = [p for p in str(J.get("parts") or "").split("+") if p]; FIN = J.get("final") or HERE + "/cache/final"; F = sorted(f[:-4] for f in os.listdir(FIN) if f.endswith(".npz"))
for f in F:
    if only and not any(f.startswith(p) for p in only): continue
    d = np.load(FIN + "/%s.npz" % f, allow_pickle=True); st = J.get("pose", "stand") == "stand" and "stand" in d; c = d["stand" if st else "co"].astype(np.float32); t = d["tris"].astype(np.int32); me = bpy.data.meshes.new(f); me.vertices.add(len(c)); me.vertices.foreach_set("co", c.ravel()); me.loops.add(t.size); me.loops.foreach_set("vertex_index", t.ravel()); me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.arange(len(t), dtype=np.int32) * 3); me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", np.ones(len(t), bool))
    if "uv" in d: l = me.uv_layers.new(name="UVMap"); l.data.foreach_set("uv", d["uv"].astype(np.float32)[t.ravel()].ravel())
    if "col" in d: a = me.color_attributes.new("col", "FLOAT_COLOR", "POINT"); v = np.ones((len(c), 4), np.float32); v[:, :3] = d["col"]; a.data.foreach_set("color", v.ravel())
    n = "nrm_stand" if st else "nrm"
    if n in d: me.normals_split_custom_set_from_vertices(d[n].astype(np.float32))
    o = bpy.data.objects.new(f, me); sc.collection.objects.link(o); me.materials.append(material(f, d))
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]
def area(loc, at, size, power, col=(1, 1, 1)): l = bpy.data.lights.new("a", "AREA"); l.energy = power; l.color = col; l.size = size; o = bpy.data.objects.new("a", l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
def spot(loc, at, power, angle, blend=.5, col=(1, 1, 1), r=.03): l = bpy.data.lights.new("s", "SPOT"); l.energy = power; l.color = col; l.spot_size = math.radians(angle); l.spot_blend = blend; l.shadow_soft_size = r; o = bpy.data.objects.new("s", l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
a = math.radians(cam.get("turn", 0)); R = lambda x, y, z: (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z); li = J.get("light", "studio"); at = cam["at"]; ex = J.get("exposure", 0); BG = dict(studio=(.055, .060, .068), hero=(.020, .023, .028), rake=(.02, .022, .026), game=(.012, .014, .018))[li]; bg.inputs[0].default_value = (*BG, 1)
if li == "studio": area(R(-1.9, -2.6, 2.9), at, 1.5, 190, (1, .95, .88)); area(R(2.8, -1.4, 1.7), at, 1.8, 48, (.78, .88, 1)); area(R(1.15, 2.6, 2.7), at, 1.2, 120, (.85, .92, 1)); area(R(-2.2, 2.0, 1.6), at, 1.0, 50, (1, .9, .8))
elif li == "hero": area(R(-1.7, -2.3, 2.9), at, .9, 170, (1, .90, .78)); area(R(2.6, -1.8, 1.3), at, 1.6, 16, (.62, .78, 1)); area(R(1.15, 2.6, 2.6), at, 1.1, 105, (.70, .84, 1)); area(R(-1.8, 1.7, 2.2), at, .8, 70, (1, .78, .52)); spot(R(0, .3, 3.6), R(0, 3.6, 1.3), 160, 70, 1., (.72, .82, 1), .4)
elif li == "rake": area(R(-2.75, -.12, at[2] + .95), at, .32, 170, (1, .94, .86)); area(R(2.55, .10, at[2] + .76), at, .45, 95, (.80, .90, 1)); area(R(.3, -3.0, at[2] + .8), at, 2.0, 14); area(R(-.6, 2.7, at[2] + 1.3), at, 1.0, 60)
elif li == "game": spot(R(.25, -3.4, 1.65), (at[0], at[1], at[2] - .05), 420, 38, .7, (1, .93, .80)); area(R(1.6, 1.8, 3.0), at, .5, 34, (1, .62, .32)); area(R(-2.4, .6, 2.6), at, .6, 14, (.45, .62, 1))
fill = dict(studio=60, hero=50).get(li, 0) * float(J.get("fill", 1)); hgt = 36 * (Vector(cam["loc"]) - Vector(at)).length / cam["lens"]
if fill and not clay: fill *= .35 if at[2] > 1.6 and hgt < .6 else 1; ex -= .15 * min(1, fill / 50); v = (Vector(cam["loc"]) - Vector(at)).normalized() * 3.2; area(Vector(at) + v + Vector((0, 0, .25)), at, .8, fill, (1, .97, .93))
n = 24; pr = [(-9, 0), (1.9, 0)] + [(1.9 + 1.9 * math.sin(i / n * math.pi / 2), 1.9 - 1.9 * math.cos(i / n * math.pi / 2)) for i in range(1, n + 1)] + [(3.8, 9)]; me = bpy.data.meshes.new("cyc"); me.from_pydata([R(x, y, z) for y, z in pr for x in (-11, 11)], [], [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(pr) - 1)]); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); o = bpy.data.objects.new("cyc", me); sc.collection.objects.link(o); m = bpy.data.materials.new("cyc"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.060, .061, .064, 1); b.inputs["Roughness"].default_value = .85; me.materials.append(m)
c = bpy.data.cameras.new("c"); c.lens = cam["lens"]; c.sensor_width = 36; c.clip_start = .01; o = bpy.data.objects.new("c", c); sc.collection.objects.link(o); o.location = cam["loc"]; o.rotation_euler = (Vector(at) - Vector(cam["loc"])).to_track_quat("-Z", "Y").to_euler(); sc.camera = o
sc.render.engine = "CYCLES"; cy = sc.cycles; cy.device = "CPU"
if J.get("gpu"):
    sys.path.insert(0, HERE + "/../drifter"); import card; card.use(sc)
cy.samples = J.get("samples", 24); cy.use_denoising = True; cy.denoiser = "OPENIMAGEDENOISE"; cy.max_bounces = 5; cy.transparent_max_bounces = 24; cy.use_adaptive_sampling = True; cy.adaptive_threshold = J.get("noise", .02)
sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = ex; sc.render.resolution_x, sc.render.resolution_y = cam["res"]; sc.render.filepath = J["out"] + "/" + cam["name"] + ".png"; sc.render.image_settings.file_format = "PNG"; bpy.ops.render.render(write_still=True)
