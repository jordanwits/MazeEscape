"""Turns cache/game.pkl into the rigged character in Blender (T-pose, 52 mixamorig bones, three meshes) and optionally exports it.

Run:  blender --background --factory-startup --python rig.py -- tangents            only writes cache/tangents.npz for the bake
      blender --background --factory-startup --python rig.py -- save <blend> <fbx>  finished file and export"""
import bpy, sys, os, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); NAME = "Businessman"
sys.path.insert(0, HERE); from mixing import SHAPES
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
GROUPS = ("Body", "Arms", "Head"); MATS = ("cloth", "skin", "hair")          # hair and lashes: empty parts cut away by alpha (in Unity: Alpha Clipping on, Render Face Both)
mat_of = lambda p: p["mat"]

def armature(G):
    ad = bpy.data.armatures.new(NAME + "_Rig"); ob = bpy.data.objects.new(NAME, ad); bpy.context.scene.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; bpy.ops.object.mode_set(mode="EDIT"); eb = {}
    for n, p in zip(G["names"], G["parents"]):
        b = ad.edit_bones.new(n); b.head = G["heads"][n]; b.tail = G["tails"][n]; b.use_connect = False; eb[n] = b
        if p: b.parent = eb[p]
    bpy.ops.object.mode_set(mode="OBJECT"); ad.display_type = "STICK"; return ob

def meshes(G, mats, key="xt", nkey="nt", keys=False):
    """one mesh per group; vertices stay split per part, so every part keeps its own normals"""
    out = {}
    for g in GROUPS:
        ps = [p for p in G["parts"] if p["group"] == g]
        if not ps: continue          # a look at one worker's parts alone
        o = np.cumsum([0] + [len(p[key]) for p in ps]); co = np.concatenate([p[key] for p in ps]); n = np.concatenate([p[nkey] for p in ps]); t = np.concatenate([p["t"] + a for p, a in zip(ps, o)]); uv = np.concatenate([p["auv"] for p in ps]); mi = np.concatenate([np.full(len(p["t"]), MATS.index(mat_of(p))) for p in ps]); W = np.concatenate([p["W"] for p in ps])
        me = bpy.data.meshes.new(NAME + "_" + g); me.vertices.add(len(co)); me.vertices.foreach_set("co", co.astype(np.float32).ravel()); me.loops.add(len(t) * 3); me.loops.foreach_set("vertex_index", t.astype(np.int32).ravel()); me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.arange(len(t), dtype=np.int32) * 3); me.update(calc_edges=True)
        used = [m for m in range(len(MATS)) if (mi == m).any()]
        for m in used: me.materials.append(mats[MATS[m]])
        me.polygons.foreach_set("material_index", np.array([used.index(m) for m in mi], np.int32)); l = me.uv_layers.new(name="UVMap"); l.data.foreach_set("uv", uv.astype(np.float32).ravel()); me.polygons.foreach_set("use_smooth", np.ones(len(t), bool)); me.normals_split_custom_set_from_vertices(n.astype(np.float32)); me.update()
        ob = bpy.data.objects.new(NAME + "_" + g, me); bpy.context.scene.collection.objects.link(ob); out[g] = (ob, ps, o, W)
        if keys and any("sh" in p for p in ps):          # the mouth shapes, for the game to blend while somebody talks
            ob.shape_key_add(name="Basis", from_mix=False)
            for s in SHAPES: d = np.concatenate([p["sht" if key == "xt" else "sh"][s] if "sh" in p else np.zeros_like(p[key]) for p in ps]); k = ob.shape_key_add(name=s, from_mix=False); k.data.foreach_set("co", (co + d).astype(np.float32).ravel()); k.slider_min, k.slider_max, k.value = 0, 1, 0
        if keys and any("fit" in p for p in ps):          # how the clothes lie when he moves; drive.py and cache/drive.json say which bone calls for which. A mesh lacks the shapes that do not touch it
            ob.shape_key_add(name="Basis", from_mix=False)
            for s in [q["name"] for q in G["drive"]["shapes"]]:
                if not any(s in p.get("fit", {}) for p in ps): continue
                d = np.zeros_like(co)
                for p, a in zip(ps, o):
                    if s in p.get("fit", {}): i, dx, dn = p["fit"][s]; d[a + i] = dx
                k = ob.shape_key_add(name=s, from_mix=False); k.data.foreach_set("co", (co + d).astype(np.float32).ravel()); k.slider_min, k.slider_max, k.value = 0, 1, 0
    return out

def weights(ob, W, names):
    for b, n in enumerate(names):
        i = np.nonzero(W[:, b] > 1e-4)[0]
        if len(i):
            vg = ob.vertex_groups.new(name=n); w = np.round(W[i, b], 4)
            for q in np.unique(w): vg.add(i[w == q].tolist(), float(q), "REPLACE")

def textured(tex, tag=""):
    """materials reading the finished maps, wired the way URP Lit reads them"""
    out = {}
    for m in MATS:
        mt = bpy.data.materials.new("%s_%s" % (NAME, m.capitalize())); mt.use_nodes = True; nt = mt.node_tree; b = nt.nodes["Principled BSDF"]
        if not os.path.exists("%s/%s_%s_BaseColor.png" % (tex, NAME, m.capitalize())): b.inputs["Base Color"].default_value = dict(cloth=(.25, .32, .33, 1), skin=(.5, .32, .24, 1), hair=(.05, .025, .015, 1))[m]; b.inputs["Roughness"].default_value = .7; out[m] = mt; continue          # not painted yet
        nd = lambda k, **kw: [setattr(n, a, v) for n in [nt.nodes.new(k)] for a, v in kw.items()] and n if False else None
        def image(kind, srgb): n = nt.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load("%s/%s_%s_%s.png" % (tex, NAME, m.capitalize(), kind), check_existing=True); n.image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"; n.image.alpha_mode = "CHANNEL_PACKED"; return n
        c, n, k = image("BaseColor", True), image("Normal", False), image("MetallicOcclusionSmoothness", False); nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UVMap"; sp = nt.nodes.new("ShaderNodeSeparateColor"); iv = nt.nodes.new("ShaderNodeMath"); iv.operation = "SUBTRACT"; iv.inputs[0].default_value = 1.0
        L = nt.links.new; L(c.outputs[0], b.inputs["Base Color"]); L(n.outputs[0], nm.inputs["Color"]); L(nm.outputs[0], b.inputs["Normal"]); L(k.outputs[0], sp.inputs[0]); L(sp.outputs[0], b.inputs["Metallic"]); L(k.outputs[1], iv.inputs[1]); L(iv.outputs[0], b.inputs["Roughness"])
        if m == "hair": cut = nt.nodes.new("ShaderNodeMath"); cut.operation = "GREATER_THAN"; cut.inputs[1].default_value = .5; L(c.outputs[1], cut.inputs[0]); L(cut.outputs[0], b.inputs["Alpha"])
        if m == "skin": b.inputs["Subsurface Weight"].default_value = .10; b.inputs["Subsurface Radius"].default_value = (.010, .0035, .0018); b.inputs["Subsurface Scale"].default_value = 1.0
        out[m] = mt
    return out

def matte(mats):
    """for pictures: rough cloth lit from behind must not flare up white. Unity's Lit shader gives about a sixth of the ray tracer's glare there"""
    for k, mt in mats.items():
        nt = mt.node_tree; b = nt.nodes["Principled BSDF"]; q = b.inputs["Roughness"].links
        if not q: continue
        r = nt.nodes.new("ShaderNodeMapRange"); r.inputs["From Min"].default_value = .45 if k != "skin" else .50; r.inputs["From Max"].default_value = .68 if k != "skin" else .88; r.inputs["To Min"].default_value = .46 if k != "skin" else .36; r.inputs["To Max"].default_value = 0 if k != "skin" else .10; nt.links.new(q[0].from_socket, r.inputs["Value"]); nt.links.new(r.outputs[0], b.inputs["Specular IOR Level"])
    return mats

def build(G, mats):
    """armature and the three skinned meshes, standing in the T-pose"""
    arm = armature(G); M = meshes(G, mats, keys=True)
    for g, (ob, ps, o, W) in M.items(): weights(ob, W, G["names"]); m = ob.modifiers.new("Armature", "ARMATURE"); m.object = arm; ob.parent = arm
    bpy.context.view_layer.update(); return arm, M

def fit_normals(M):
    """Blender works out a shape's normals anew from its points; those go black where cloth is pulled round a joint. The clothes' shapes bring their own (drape_fix.py), so the exporter is handed these. Returns what puts the exporter back as it was"""
    import io_scene_fbx.export_fbx_bin as E; old = E.fbx_data_mesh_shapes_elements
    def write(root, me_obj, me, scene_data, *a, **k):
        g = next((g for g, (ob, _, _, _) in M.items() if ob.name == me_obj.name), None)
        if g and me in scene_data.data_deformers_shape:
            _, ps, o, _ = M[g]; L = np.array(scene_data.settings.global_matrix.to_3x3()); T = np.linalg.inv(L).T; T /= np.linalg.norm(T, axis=0); S = scene_data.data_deformers_shape[me][2]
            for s, q in list(S.items()):
                f = [(a_ + p["fit"][s.name][0], *p["fit"][s.name][1:]) for p, a_ in zip(ps, o) if s.name in p.get("fit", {})]
                if f: i, dx, dn = (np.concatenate(v) for v in zip(*f)); j = np.argsort(i); S[s] = (*q[:2], np.ascontiguousarray((dx @ L.T)[j], np.float64), np.ascontiguousarray((dn @ T.T)[j], np.float64), i[j].astype(np.int32))
        return old(root, me_obj, me, scene_data, *a, **k)
    E.fbx_data_mesh_shapes_elements = write; return lambda: setattr(E, "fbx_data_mesh_shapes_elements", old)

def save(G, blend, fbx, tex):
    for m in list(bpy.data.materials): bpy.data.materials.remove(m)
    for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
    arm, M = build(G, textured(tex)); bpy.context.scene.unit_settings.system = "METRIC"
    for p in (blend, fbx): os.makedirs(os.path.dirname(p), exist_ok=True)
    for o in bpy.context.view_layer.objects: o.select_set(True)
    bpy.context.view_layer.objects.active = arm
    # same settings as the tourist characters, so Unity treats both alike
    back = fit_normals(M); bpy.ops.export_scene.fbx(filepath=fbx, use_selection=True, object_types={"ARMATURE", "MESH"}, apply_scale_options="FBX_SCALE_ALL", axis_up="Y", axis_forward="-Z", bake_space_transform=True, add_leaf_bones=False, use_armature_deform_only=True, bake_anim=False, mesh_smooth_type="OFF", use_tspace=False, path_mode="AUTO"); back()
    bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True, relative_remap=True); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile(compress=True)
    for g, (ob, ps, o, W) in M.items(): print("SAVED %s: %d vertices, %d triangles, %d bones, most bones on a vertex %d" % (ob.name, len(ob.data.vertices), len(ob.data.polygons), len(ob.vertex_groups), (W > 1e-4).sum(1).max()))

if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True); G = pickle.load(open(HERE + "/cache/game%s.pkl" % os.environ.get("TRIAL", ""), "rb")); mats = {m: bpy.data.materials.new("%s_%s" % (NAME, m.capitalize())) for m in MATS}; M = meshes(G, mats)
    if argv and argv[0] == "tangents":
        d = {}
        for g, (ob, ps, o, W) in M.items():
            me = ob.data; me.calc_tangents(uvmap="UVMap"); L = len(me.loops); a = np.empty(L * 3, np.float32); me.loops.foreach_get("tangent", a); b = np.empty(L * 3, np.float32); me.loops.foreach_get("normal", b); s = np.empty(L, np.float32); me.loops.foreach_get("bitangent_sign", s); k = np.cumsum([0] + [len(p["t"]) * 3 for p in ps])
            for p, i, j in zip(ps, k[:-1], k[1:]): d["%d" % [q is p for q in G["parts"]].index(True)] = np.c_[a.reshape(-1, 3)[i:j], b.reshape(-1, 3)[i:j], s[i:j]].reshape(-1, 3, 7)
        np.savez(HERE + "/cache/tangents%s.npz" % os.environ.get("TRIAL", ""), **d); print("TANGENTS", len(d))
    if argv and argv[0] == "save": save(G, *argv[1:4])
