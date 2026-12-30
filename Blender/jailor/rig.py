"""cache/game.pkl -> the rigged character in Blender.
blender --background --factory-startup --python rig.py -- tangents                       writes cache/tangents.npz for the bake
blender --background --factory-startup --python rig.py -- save <blend> <fbx> <texdir>     rig, mesh, materials; model FBX for Unity"""
import bpy, sys, os, pickle
import numpy as np
from mathutils import Matrix, Vector
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); NAME = "Jailor"; MATS = ("body", "cloth"); K = float(os.environ.get("JAILOR_SCALE", 1.0))          # size in the file against metres
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

def armature(G):
    ad = bpy.data.armatures.new(NAME + "_Rig"); ob = bpy.data.objects.new(NAME + "_Rig", ad); bpy.context.scene.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; bpy.ops.object.mode_set(mode="EDIT"); eb = {}
    for q in G["bones"]:
        b = ad.edit_bones.new(q["name"]); b.head = q["head"] * K; b.tail = q["tail"] * K; b.use_connect = False; eb[q["name"]] = b
        if q["parent"]: b.parent = eb[q["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT"); ad.display_type = "STICK"; return ob

def mesh(G, mats):
    ps = G["parts"]; o = np.cumsum([0] + [len(p["x"]) for p in ps]); co = np.concatenate([p["x"] for p in ps]) * K; n = np.concatenate([p["n"] for p in ps]); t = np.concatenate([p["t"] + a for p, a in zip(ps, o)]); uv = np.concatenate([p["auv"] for p in ps]); mi = np.concatenate([np.full(len(p["t"]), MATS.index(p["mat"])) for p in ps]); W = np.concatenate([p["W"] for p in ps])
    me = bpy.data.meshes.new(NAME); me.vertices.add(len(co)); me.vertices.foreach_set("co", co.astype(np.float32).ravel()); me.loops.add(len(t) * 3); me.loops.foreach_set("vertex_index", t.astype(np.int32).ravel()); me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.arange(len(t), dtype=np.int32) * 3); me.update(calc_edges=True)
    for m in MATS: me.materials.append(mats[m])
    me.polygons.foreach_set("material_index", mi.astype(np.int32)); l = me.uv_layers.new(name="UVMap"); l.data.foreach_set("uv", uv.astype(np.float32).ravel()); me.polygons.foreach_set("use_smooth", np.ones(len(t), bool)); me.normals_split_custom_set_from_vertices(n.astype(np.float32)); me.update()
    ob = bpy.data.objects.new(NAME, me); bpy.context.scene.collection.objects.link(ob); return ob, W

def weights(ob, W, names):
    for b, n in enumerate(names):
        i = np.nonzero(W[:, b] > 1e-4)[0]
        if len(i):
            vg = ob.vertex_groups.new(name=n); w = np.round(W[i, b], 4)
            for q in np.unique(w): vg.add(i[w == q].tolist(), float(q), "REPLACE")

def textured(tex):
    """materials reading the finished maps the way URP Lit does"""
    out = {}
    for m in MATS:
        mt = bpy.data.materials.new("%s_%s" % (NAME, m.capitalize())); mt.use_nodes = True; nt = mt.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Specular IOR Level"].default_value = .5; mt.use_backface_culling = m == "body"
        def image(kind, srgb): n = nt.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load("%s/%s_%s_%s.png" % (tex, NAME, m.capitalize(), kind), check_existing=True); n.image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"; n.image.alpha_mode = "CHANNEL_PACKED"; return n
        c, n, k = image("BaseColor", True), image("Normal", False), image("MetallicSmoothness", False); nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UVMap"; sp = nt.nodes.new("ShaderNodeSeparateColor"); iv = nt.nodes.new("ShaderNodeMath"); iv.operation = "SUBTRACT"; iv.inputs[0].default_value = 1.0
        L = nt.links.new; L(c.outputs[0], b.inputs["Base Color"]); L(n.outputs[0], nm.inputs["Color"]); L(nm.outputs[0], b.inputs["Normal"]); L(k.outputs[0], sp.inputs[0]); L(sp.outputs[0], b.inputs["Metallic"]); L(k.outputs[1], iv.inputs[1]); L(iv.outputs[0], b.inputs["Roughness"]); out[m] = mt
    return out

def build(G, mats):
    arm = armature(G); ob, W = mesh(G, mats); weights(ob, W, [b["name"] for b in G["bones"]]); m = ob.modifiers.new("Armature", "ARMATURE"); m.object = arm; ob.parent = arm; bpy.context.view_layer.update(); return arm, ob

def still_channels():
    """The FBX exporter works every channel out again from 32-bit matrices, so a bone that never moves against its parent gets a slightly different place in every frame,
    and Unity keeps a key for each. Channels that move less than anyone could see are written as exactly still: two keys instead of hundreds."""
    from io_scene_fbx.fbx_utils import AnimationCurveNodeWrapper as A
    made = A.set_keyframes; seen = {}
    def set_keyframes(self, times, values):
        made(self, times, values); V, W = self._frame_values_array, self._frame_write_mask_array; kind = self.fbx_gname[0]; e = STILL[kind]; q = seen.setdefault(kind, [0, 0, 0.0, 1e9])
        for v, w in zip(V, W):
            r = float(np.ptp(v)); q[0] += 1
            if r < e: v[:] = 1.0 if kind == "S" else np.median(v); w[1:-1] = False; q[1] += 1; q[2] = max(q[2], r)
            else: q[3] = min(q[3], r)
    A.set_keyframes = set_keyframes; return seen

STILL = dict(T=2e-3, R=2e-3, S=1e-3)          # range over the whole clip, in the file's units: cm, degrees
FBX = dict(use_selection=True, apply_scale_options="FBX_SCALE_ALL", axis_up="Y", axis_forward="-Z", bake_space_transform=True, add_leaf_bones=False, use_armature_deform_only=True, mesh_smooth_type="OFF", use_tspace=False, path_mode="AUTO")
if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True); G = pickle.load(open(HERE + "/cache/game.pkl", "rb"))
    if argv and argv[0] == "tangents":
        ob, W = mesh(G, {m: bpy.data.materials.new(m) for m in MATS}); me = ob.data; me.calc_tangents(uvmap="UVMap"); L = len(me.loops); a, b, s = np.empty(L * 3, np.float32), np.empty(L * 3, np.float32), np.empty(L, np.float32); me.loops.foreach_get("tangent", a); me.loops.foreach_get("normal", b); me.loops.foreach_get("bitangent_sign", s)
        np.save(HERE + "/cache/tangents.npy", np.c_[a.reshape(-1, 3), b.reshape(-1, 3), s].reshape(-1, 3, 7)); print("TANGENTS", L // 3)
    if argv and argv[0] == "save":
        # save <blend> <export dir> <texdir>: model FBX, one FBX per clip, and the .blend with the control rig and all clips as actions
        sys.path.insert(0, HERE); import controls, json
        blend, out, tex = argv[1:4]; plain = "plain" in argv; sc = bpy.context.scene; arm, ob = build(G, {m: bpy.data.materials.new("%s_%s" % (NAME, m.capitalize())) for m in MATS} if plain else textured(tex)); sc.unit_settings.system = "METRIC"; sc.render.fps = 30; os.makedirs(out, exist_ok=True); vl = bpy.context.view_layer
        def pick(*o): [q.select_set(q in o) for q in vl.objects]; vl.objects.active = arm
        pick(arm, ob); bpy.ops.export_scene.fbx(filepath=out + "/Jailor.fbx", object_types={"ARMATURE", "MESH"}, bake_anim=False, **FBX)
        still = still_channels(); controls.handles(arm, K); controls.wire(arm, K); E = np.load(HERE + "/cache/export.npz"); I = json.load(open(HERE + "/cache/export.json")); assert list(E["names"]) == [b["name"] for b in G["bones"]], "game.pkl and export.npz have different bones: run game.py again"; worst = {}
        for n, inf in I.items():
            M, H = E[n + "_M"], E[n + "_H"]; ac = controls.action(arm, n, M, H, E["names"], E["parent"], E["heads"], K, inf["loop"], None); sc.frame_start, sc.frame_end = 0, len(M) - 1; w = [0, 0, ""]
            for f in sorted({0, len(M) // 3, len(M) // 2, len(M) - 1}):          # what the rig makes of the clip must be what was animated, twist bones included
                sc.frame_set(f); vl.update()
                for i, b in enumerate(E["names"]):
                    m = arm.pose.bones[b].matrix; d = (np.array(m.translation) / K - H[f, i]); A = np.array(arm.data.bones[b].matrix_local.to_3x3()); c = np.clip((np.trace((np.array(m.to_3x3().normalized()) @ A.T).T @ M[f, i]) - 1) / 2, -1, 1); a = np.degrees(np.arccos(c)); w[0] = max(w[0], np.linalg.norm(d) * 1000)
                    if a > w[1]: w[1] = a; w[2] = b
            worst[n] = "%.2f mm %.2f deg %s" % tuple(w); pick(arm); bpy.ops.export_scene.fbx(filepath=out + "/Jailor@%s.fbx" % n, object_types={"ARMATURE"}, bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True, bake_anim_simplify_factor=0.0, **FBX)
        bad = {n: v for n, v in worst.items() if float(v.split()[0]) > 2 or float(v.split()[2]) > (9 if "Twist" in v else 2)}; assert not bad, "the rig does not play what was animated: %s" % bad
        print("CLIP CHECK", json.dumps(worst)); print("STILL channels: all, still, widest still, narrowest moving", json.dumps(still)); arm.animation_data.action = bpy.data.actions["Jailor_Idle"]; sc.frame_start, sc.frame_end = 0, I["Idle"]["frames"] - 1; sc.frame_set(0); pick(arm); bpy.context.preferences.filepaths.save_version = 0; os.makedirs(os.path.dirname(blend), exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True, relative_remap=True); print("SAVED", len(ob.data.vertices), "vertices", len(ob.data.polygons), "triangles", len([b for b in arm.data.bones if b.use_deform]), "bones", len(ob.vertex_groups), "groups")
