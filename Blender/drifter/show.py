"""Renders the textured game mesh. Run by view.py through Blender:  show.py -- job.json camera
The job says which textures, which pose (A-pose straight from the file, or a saved .blend with a pose), lights and cameras."""
import bpy, sys, os, json, math, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import rig, card
from mathutils import Vector
J = json.load(open(sys.argv[sys.argv.index("--") + 1])); cam = next(c for c in J["cams"] if c["name"] == sys.argv[sys.argv.index("--") + 2])
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; import mixing; G = mixing.mixed(pickle.load(open(J.get("pkl") or os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl", "rb")), mixing.parse(cam.get("mouth", J.get("mouth")))); mats = rig.matte(rig.textured(J["tex"]))
if J.get("clay"):
    for m in mats.values(): b = m.node_tree.nodes["Principled BSDF"]; [m.node_tree.links.remove(l) for l in list(b.inputs["Base Color"].links)]; b.inputs["Base Color"].default_value = (.32, .30, .28, 1)
    if J["clay"] == 2:          # bare geometry, without the baked relief
        for m in mats.values(): b = m.node_tree.nodes["Principled BSDF"]; [[m.node_tree.links.remove(l) for l in list(b.inputs[k].links)] for k in ("Normal", "Metallic", "Roughness")]; b.inputs["Metallic"].default_value = 0; b.inputs["Roughness"].default_value = .62
if J.get("hipoly"):
    with bpy.data.libraries.load(HERE + "/../Drifter_HighPoly.blend") as (a, b): b.objects = a.objects
    for o in b.objects: sc.collection.objects.link(o)
    M = {}
else: M = rig.meshes(G, mats, *(("xt", "nt") if J.get("pose") == "T" else ("x", "n")), keys=bool(J.get("frames")))
if J.get("clay") == 3 and M:          # every garment in its own colour, to see what comes through what
    K_ = dict(jacket=(.42, .30, .16), collar=(.30, .16, .08), hoodie=(.16, .42, .50), hood=(.10, .30, .42), jeans=(.12, .14, .45), hand=(.55, .32, .24), head=(.55, .32, .24)); dm = bpy.data.materials.new("d"); dm.use_nodes = True; at = dm.node_tree.nodes.new("ShaderNodeAttribute"); at.attribute_name = "part"; dm.node_tree.links.new(at.outputs[0], dm.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    for ob, ps, o_, W_ in M.values():
        c_ = np.ones((len(ob.data.vertices), 4), np.float32) * (.3, .3, .3, 1)
        for p_, i_ in zip(ps, o_): k_ = p_["name"]; q_ = next((K_[z] for z in K_ if k_.startswith(z)), (.25, .25, .25)); c_[i_:i_ + len(p_["x"]), :3] = np.array(q_) * (.45 if k_.endswith(".in") else 1)
        a_ = ob.data.color_attributes.new("part", "FLOAT_COLOR", "POINT"); a_.data.foreach_set("color", c_.ravel()); ob.data.materials.clear(); ob.data.materials.append(dm); ob.data.polygons.foreach_set("material_index", [0] * len(ob.data.polygons))
if J.get("wire"):          # thin dark lines on every edge of the game mesh
    for ob, *_ in M.values():
        w_ = bpy.data.materials.new("wire"); w_.use_nodes = True; b = w_.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.012, .014, .018, 1); b.inputs["Roughness"].default_value = 1; q = ob.copy(); sc.collection.objects.link(q); q.data = ob.data.copy(); q.data.materials.clear(); q.data.materials.append(w_); q.data.polygons.foreach_set("material_index", [0] * len(q.data.polygons)); m_ = q.modifiers.new("w", "WIREFRAME"); m_.thickness = J["wire"]; m_.use_even_offset = False; m_.offset = 0; m_.use_boundary = True
if J.get("pose") not in (None, "A", "T"): import poses; poses.apply(M, G, J["pose"])
if J.get("prop") == "flashlight":          # the game's own flashlight, read from Assets
    import poses
    from mathutils import Matrix
    A_ = "H:/Unity/Maze Escape/Assets/Flashlight/"; old = set(bpy.data.objects); bpy.ops.import_scene.fbx(filepath=A_ + "Misc/Flashlight.FBX"); f = next(o for o in bpy.data.objects if o not in old and o.type == "MESH"); c_, a_, k_ = poses.grip(G, J["pose"]); y = Vector(a_); z = Vector((0, 0, 1)); x = y.cross(z).normalized(); z = x.cross(y);          # switch on top
    f.matrix_world = Matrix.Translation(Vector(c_) + y * .030) @ Matrix((x, y, z)).transposed().to_4x4() @ Matrix.Scale(.01 if f.data.vertices[0].co.length > .5 else 1, 4)
    fm = bpy.data.materials.new("fl"); fm.use_nodes = True; nt = fm.node_tree; b = nt.nodes["Principled BSDF"]; im = nt.nodes.new("ShaderNodeTexImage"); im.image = bpy.data.images.load(A_ + "Flashlight_Gold/Textures/FlashLight_DFopac_Color.tga"); im.image.alpha_mode = "CHANNEL_PACKED"; nt.links.new(im.outputs[0], b.inputs["Base Color"]); b.inputs["Metallic"].default_value = .6; b.inputs["Roughness"].default_value = .38
    for i in range(len(f.data.materials)): f.data.materials[i] = fm
    tip = Vector(c_) + y * (.030 + .078); FL = (tip, tip + y)
if J.get("prop") == "crowbar":          # the game's own crowbar, held where its prefab puts the grip
    import poses
    from mathutils import Matrix
    A_ = "H:/Unity/Maze Escape/Assets/Crowbar/"; old = set(bpy.data.objects); bpy.ops.import_scene.fbx(filepath=A_ + "Mesh/Crowbar.fbx"); f = next(o for o in bpy.data.objects if o not in old and o.type == "MESH"); c_, a_, k_ = poses.grip(G, J["pose"]); z = -Vector(a_); y = -Vector(k_); x = y.cross(z).normalized(); y = z.cross(x); m = Matrix((x, y, z)).transposed().to_4x4() @ Matrix.Scale(.0062, 4); f.matrix_world = Matrix.Translation(Vector(c_) - m @ Vector((0, 0, 50))) @ m
    fm = bpy.data.materials.new("cb"); fm.use_nodes = True; nt = fm.node_tree; b = nt.nodes["Principled BSDF"]
    def tx(n_, col): i_ = nt.nodes.new("ShaderNodeTexImage"); i_.image = bpy.data.images.load(A_ + "Textures/T_Crowbar_%s.png" % n_); i_.image.colorspace_settings.name = "sRGB" if col else "Non-Color"; return i_.outputs[0]
    nt.links.new(tx("Albedo", True), b.inputs["Base Color"]); nt.links.new(tx("Metallic", False), b.inputs["Metallic"]); nm_ = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(tx("Normal", False), nm_.inputs["Color"]); nt.links.new(nm_.outputs[0], b.inputs["Normal"]); b.inputs["Roughness"].default_value = .42
    for i in range(len(f.data.materials)): f.data.materials[i] = fm
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]
def area(loc, at, size, power, col=(1, 1, 1), sy=None): l = bpy.data.lights.new("a", "AREA"); l.energy = power; l.color = col; l.shape = "RECTANGLE"; l.size = size; l.size_y = sy or size; o = bpy.data.objects.new("a", l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
def spot(loc, at, power, angle, blend=.5, col=(1, 1, 1), r=.03): l = bpy.data.lights.new("s", "SPOT"); l.energy = power; l.color = col; l.spot_size = math.radians(angle); l.spot_blend = blend; l.shadow_soft_size = r; o = bpy.data.objects.new("s", l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
a = math.radians(cam.get("turn", 0)); R = lambda x, y, z: (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z); li = cam.get("light", J.get("light", "studio")); at = cam["at"]; ex = cam.get("exposure", 0)
if li == "studio": bg.inputs[0].default_value = (.055, .060, .068, 1); bg.inputs[1].default_value = 1.0; area(R(-1.9, -2.6, 2.9), at, 1.5, 190, (1, .95, .88)); area(R(2.8, -1.4, 1.7), at, 1.8, 48, (.78, .88, 1)); area(R(1.4, 2.6, 2.7), at, 1.2, 150, (.85, .92, 1)); area(R(-2.2, 2.0, 1.6), at, 1.0, 50, (1, .9, .8))
elif li == "hero": bg.inputs[0].default_value = (.020, .023, .028, 1); bg.inputs[1].default_value = 1.0; area(R(-1.7, -2.3, 2.9), at, .9, 170, (1, .90, .78)); area(R(2.6, -1.8, 1.3), at, 1.6, 16, (.62, .78, 1)); area(R(1.7, 1.75, 2.7), at, .8, 190, (.70, .84, 1)); area(R(-1.8, 1.7, 2.2), at, .8, 70, (1, .78, .52)); spot(R(0, .3, 3.6), R(0, 3.6, 1.3), 160, 70, 1., (.72, .82, 1), .4)
elif li == "flat": bg.inputs[0].default_value = (.6, .6, .6, 1); bg.inputs[1].default_value = 1.0; area(R(-1.0, -3.2, 2.6), at, 3, 60)
elif li == "game": bg.inputs[0].default_value = (.012, .014, .018, 1); bg.inputs[1].default_value = 1.0; spot(R(.25, -3.4, 1.65), (at[0], at[1], at[2] - .05), 420, 38, .7, (1, .93, .80)); area(R(1.6, 1.8, 3.0), at, .5, 34, (1, .62, .32)); area(R(-2.4, .6, 2.6), at, .6, 14, (.45, .62, 1))
if cam.get("cyc", J.get("cyc", 0)):
    n_ = 24; pr = [(-9, 0), (1.9, 0)] + [(1.9 + 1.9 * math.sin(i / n_ * math.pi / 2), 1.9 - 1.9 * math.cos(i / n_ * math.pi / 2)) for i in range(1, n_ + 1)] + [(3.8, 9)]; me = bpy.data.meshes.new("cyc"); me.from_pydata([R(x, y, z) for y, z in pr for x in (-11, 11)], [], [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(pr) - 1)]); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); o = bpy.data.objects.new("cyc", me); sc.collection.objects.link(o); m = bpy.data.materials.new("cyc"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.060, .061, .064, 1); b.inputs["Roughness"].default_value = .85; me.materials.append(m)
elif cam.get("floor", True):
    me = bpy.data.meshes.new("f"); s = 14; me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)]); o = bpy.data.objects.new("f", me); sc.collection.objects.link(o); m = bpy.data.materials.new("f"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.055, .056, .060, 1) if li != "flat" else (.4, .4, .4, 1); b.inputs["Roughness"].default_value = .8; me.materials.append(m)
c = bpy.data.cameras.new("c"); c.lens = cam["lens"]; c.sensor_width = 36; o = bpy.data.objects.new("c", c); sc.collection.objects.link(o); o.location = cam["loc"]; o.rotation_euler = (Vector(at) - Vector(cam["loc"])).to_track_quat("-Z", "Y").to_euler(); sc.camera = o
if cam.get("fstop"): c.dof.use_dof = True; c.dof.focus_distance = (Vector(cam["focus"] if "focus" in cam else at) - Vector(cam["loc"])).length; c.dof.aperture_fstop = cam["fstop"]
for o in bpy.data.objects:          # big flat faces must not throw shadows on themselves in grazing light; a game engine's shadow maps do not do that either
    if o.type == "MESH" and hasattr(o, "shadow_terminator_geometry_offset"): o.shadow_terminator_geometry_offset = float(J.get("term", 1.0)); o.shadow_terminator_shading_offset = float(J.get("term2", 0.0))
sc.render.engine = "CYCLES"; cy = sc.cycles; cy.device = "CPU"; card.use(sc) if J.get("gpu") else None; cy.samples = cam.get("samples", J.get("samples", 24)); cy.use_denoising = bool(J.get("denoise", 1)); cy.denoiser = "OPENIMAGEDENOISE"; cy.denoising_use_gpu = bool(J.get("gpu")); cy.max_bounces = 5; cy.use_adaptive_sampling = True; cy.adaptive_threshold = J.get("noise", .02); cy.texture_limit_render = "OFF"
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = J.get("look", "None"); sc.view_settings.exposure = ex; sc.render.resolution_x, sc.render.resolution_y = cam["res"]; sc.render.filepath = J["out"] + "/" + cam["name"] + ".png"; sc.render.image_settings.file_format = "PNG"
if J.get("frames"):          # a talking face: one picture per entry, mouth weights and camera from the job; several of these runs share the work
    n_, k_ = J["share"], int(sys.argv[-1]); K_ = M["Head"][0].data.shape_keys.key_blocks; sc.render.use_persistent_data = True; cy.seed = 7
    for i_, f_ in enumerate(J["frames"]):
        q_ = J["out"] + "/f%04d.png" % i_
        if i_ % n_ != k_ or os.path.exists(q_): continue
        for m_, v_ in f_["mouth"].items(): K_["Mouth_" + m_].value = v_
        o = sc.camera; o.location = f_["loc"]; o.rotation_euler = (Vector(f_["at"]) - Vector(f_["loc"])).to_track_quat("-Z", "Y").to_euler(); sc.render.filepath = q_; bpy.ops.render.render(write_still=True)
else: bpy.ops.render.render(write_still=True)
