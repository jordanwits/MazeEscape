"""cache/game.pkl and cache/export.npz -> the rigged Clown. Run with Blender (--background --factory-startup --python-exit-code 1 --python rig.py -- <what> ...):

tangents                         writes cache/tangents.npy for the bake: (triangles, 3 corners, tangent 3 normal 3 sign)
model <fbx dir> [texdir]         Clown.fbx: armature Clown_Rig, mesh Clown, materials Clown_Skin Clown_Cloth Clown_Props
clips <fbx dir> [names]          Clown@<Name>.fbx, one take each; needs only export.npz. Names with commas, none = all
blend <file> [texdir]            the .blend with control handles and every clip as an action
save <file> <fbx dir> [texdir]   all three in one go
options: --game=<name>  cache/<name>.pkl instead of game.pkl    --exp=<name>  cache/<name>.npz/.json instead of export    --out=<name>  cache/<name>.npy instead of tangents
Without texdir (or when textures are missing there) the materials are plain. True metres, soles at root height 0, Blender roll 0."""
import bpy, sys, os, pickle, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); NAME = "Clown"; MATS = ("skin", "cloth", "props"); T0 = time.time()
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []; OPT = dict(a[2:].split("=", 1) for a in argv if a.startswith("--")); argv = [a for a in argv if not a.startswith("--")]
FBX = dict(use_selection=True, apply_scale_options="FBX_SCALE_ALL", axis_up="Y", axis_forward="-Z", bake_space_transform=True, add_leaf_bones=False, use_armature_deform_only=True, mesh_smooth_type="OFF", use_tspace=False, path_mode="AUTO")
CLIP = dict(bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True, bake_anim_simplify_factor=0.0)

STILL = dict(T=2e-3, R=2e-3, S=1e-3)          # range over a whole clip, in the file's units: cm, degrees
def still_channels():
    """The FBX exporter works every channel out again from 32-bit matrices, so a bone that never moves against its parent gets a slightly different place in every frame, and Unity
    keeps a key for each. Channels that move less than anyone could see are written as exactly still: two keys instead of hundreds. Returns kind -> [channels, still, widest still, narrowest moving]"""
    from io_scene_fbx.fbx_utils import AnimationCurveNodeWrapper as A
    made = A.set_keyframes; seen = {}
    def set_keyframes(self, times, values):
        made(self, times, values); kind = self.fbx_gname[0]; e = STILL[kind]; q = seen.setdefault(kind, [0, 0, 0.0, 1e9])
        for v, w in zip(self._frame_values_array, self._frame_write_mask_array):
            r = float(np.ptp(v)); q[0] += 1
            if r < e: v[:] = 1.0 if kind == "S" else np.median(v); w[1:-1] = False; q[1] += 1; q[2] = max(q[2], r)
            else: q[3] = min(q[3], r)
    A.set_keyframes = set_keyframes; return seen

def armature(bones):
    ad = bpy.data.armatures.new(NAME + "_Rig"); ob = bpy.data.objects.new(NAME + "_Rig", ad); bpy.context.scene.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; bpy.ops.object.mode_set(mode="EDIT"); eb = {}
    for q in bones:
        b = ad.edit_bones.new(q["name"]); b.head = q["head"]; b.tail = q["tail"]; b.use_connect = False; b.use_deform = True; eb[q["name"]] = b
        if q["parent"]: b.parent = eb[q["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT"); ad.display_type = "STICK"; assert len(ad.bones) == len(bones); return ob

def mesh(G, mats):
    ps = G["parts"]; o = np.cumsum([0] + [len(p["x"]) for p in ps]); co = np.concatenate([p["x"] for p in ps]); n = np.concatenate([p["n"] for p in ps]); t = np.concatenate([p["t"] + a for p, a in zip(ps, o)]); uv = np.concatenate([p["auv"] for p in ps]); mi = np.concatenate([np.full(len(p["t"]), MATS.index(p["mat"])) for p in ps]); W = np.concatenate([p["W"] for p in ps])
    me = bpy.data.meshes.new(NAME); me.vertices.add(len(co)); me.vertices.foreach_set("co", co.astype(np.float32).ravel()); me.loops.add(len(t) * 3); me.loops.foreach_set("vertex_index", t.astype(np.int32).ravel()); me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.arange(len(t), dtype=np.int32) * 3); me.update(calc_edges=True)
    for m in MATS: me.materials.append(mats[m])
    me.polygons.foreach_set("material_index", mi.astype(np.int32)); l = me.uv_layers.new(name="UVMap"); l.data.foreach_set("uv", uv.astype(np.float32).ravel()); me.polygons.foreach_set("use_smooth", np.ones(len(t), bool)); me.normals_split_custom_set_from_vertices(n.astype(np.float32)); me.update()
    ob = bpy.data.objects.new(NAME, me); bpy.context.scene.collection.objects.link(ob); return ob, W

def weights(ob, W, names):
    W = np.where(W > 1e-4, W, 0); k = (W > 0).sum(1); assert W.shape[1] == len(names) and k.max() <= 4 and k.min() > 0 and np.abs(W.sum(1) - 1).max() < .01, "weights: at most %d bones on a point, sums %.3f to %.3f" % (k.max(), W.sum(1).min(), W.sum(1).max()); W = W / W.sum(1, keepdims=True)
    for b, n in enumerate(names):
        i = np.nonzero(W[:, b])[0]
        if len(i):
            vg = ob.vertex_groups.new(name=n); w = np.round(W[i, b], 4)
            for q in np.unique(w): vg.add(i[w == q].tolist(), float(q), "REPLACE")

def materials(tex):
    """reading the finished maps the way URP Lit does; plain without them"""
    out = {}; plain = dict(skin=(.45, .38, .32), cloth=(.30, .20, .10), props=(.25, .10, .06))
    for m in MATS:
        full = "%s_%s" % (NAME, m.capitalize()); mt = bpy.data.materials.new(full); mt.use_nodes = True; nt = mt.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Specular IOR Level"].default_value = .5; mt.use_backface_culling = m != "cloth"; f = {k: "%s/%s_%s.png" % (tex, full, k) for k in ("BaseColor", "Normal", "MetallicSmoothness")}; out[m] = mt
        if not tex or not all(os.path.exists(q) for q in f.values()):
            b.inputs["Base Color"].default_value = (*plain[m], 1); b.inputs["Roughness"].default_value = .75
            if tex: print("NO TEXTURES for", full, "in", tex)
            continue
        def image(kind, srgb): n = nt.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(f[kind], check_existing=True); n.image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"; n.image.alpha_mode = "CHANNEL_PACKED"; return n
        c, n, k = image("BaseColor", True), image("Normal", False), image("MetallicSmoothness", False); nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UVMap"; sp = nt.nodes.new("ShaderNodeSeparateColor"); iv = nt.nodes.new("ShaderNodeMath"); iv.operation = "SUBTRACT"; iv.inputs[0].default_value = 1.0
        L = nt.links.new; L(c.outputs[0], b.inputs["Base Color"]); L(n.outputs[0], nm.inputs["Color"]); L(nm.outputs[0], b.inputs["Normal"]); L(k.outputs[0], sp.inputs[0]); L(sp.outputs[0], b.inputs["Metallic"]); L(k.outputs[1], iv.inputs[1]); L(iv.outputs[0], b.inputs["Roughness"])
    return out

def build(G, mats):
    arm = armature(G["bones"]); ob, W = mesh(G, mats); weights(ob, W, [b["name"] for b in G["bones"]]); m = ob.modifiers.new("Armature", "ARMATURE"); m.object = arm; ob.parent = arm; bpy.context.view_layer.update(); return arm, ob

def scene(): sc = bpy.context.scene; sc.unit_settings.system = "METRIC"; sc.render.fps = 30; return sc
def pick(arm, *o):
    vl = bpy.context.view_layer; [q.select_set(q in (arm, *o)) for q in vl.objects]; vl.objects.active = arm
def read(kind): return pickle.load(open(HERE + "/cache/%s.pkl" % OPT.get("game", "game"), "rb")) if kind == "game" else (np.load(HERE + "/cache/%s.npz" % OPT.get("exp", "export")), json.load(open(HERE + "/cache/%s.json" % OPT.get("exp", "export"))))
def same_bones(G, E):
    assert list(E["names"]) == [b["name"] for b in G["bones"]], "game.pkl and export.npz have different bones: run game.py and export.py again"
    d = np.linalg.norm(E["heads"] - np.array([b["head"] for b in G["bones"]]), axis=1); assert d.max() < 5e-4, "%s is at another place in game.pkl than in export.npz (%.1f mm): a part was made again in between, run game.py and export.py again" % (E["names"][d.argmax()], d.max() * 1e3)
def played(arm, M, H, names, frames):
    """how far the rig is from what was animated: worst mm, worst degrees with the bone, worst degrees of a twist bone"""
    sc = bpy.context.scene; w = [0, 0, "", 0]
    for f in frames:
        sc.frame_set(f); bpy.context.view_layer.update()
        for i, b in enumerate(names):
            m = arm.pose.bones[b].matrix; A = np.array(arm.data.bones[b].matrix_local.to_3x3()); R_ = np.array(m.to_3x3().normalized()) @ A.T @ M[f, i].T; a = np.degrees(np.arctan2(np.linalg.norm((R_[2, 1] - R_[1, 2], R_[0, 2] - R_[2, 0], R_[1, 0] - R_[0, 1])), np.trace(R_) - 1)); w[0] = max(w[0], np.linalg.norm(np.array(m.translation) - H[f, i]) * 1000)
            if b.endswith("Twist"): w[3] = max(w[3], a)
            elif a > w[1]: w[1:3] = a, b
    return w
def few(F): return sorted({0, F // 3, F // 2, F - 1})

def model(out, tex):
    """before any action exists: that frame would become the pose the model stands in"""
    G = read("game"); scene(); arm, ob = build(G, materials(tex)); pick(arm, ob); os.makedirs(out, exist_ok=True); bpy.ops.export_scene.fbx(filepath=out + "/%s.fbx" % NAME, object_types={"ARMATURE", "MESH"}, bake_anim=False, **FBX)
    print("MODEL %d vertices %d triangles %d bones %d with weight, %s, %.0f s" % (len(ob.data.vertices), len(ob.data.polygons), len(arm.data.bones), len(ob.vertex_groups), [m.name for m in ob.data.materials], time.time() - T0)); return G, arm, ob

def clips(out, only):
    """from a bare armature in the bind pose with every bone keyed, so the files hold what was animated and nothing a constraint made of it"""
    import controls
    still = still_channels(); E, I = read("export"); names = [str(n) for n in E["names"]]; sc = scene(); os.makedirs(out, exist_ok=True); arm = armature([dict(name=n, parent=names[p] if p >= 0 else None, head=h, tail=t) for n, p, h, t in zip(names, E["parent"], E["heads"], E["tails"])])
    for b in arm.pose.bones: b.rotation_mode = "QUATERNION"
    for n in only or I:
        M, H = E[n + "_M"], E[n + "_H"]; ac = controls.action(arm, n, M, H, names, E["parent"], E["heads"], I[n]["loop"], bare=True); sc.frame_start, sc.frame_end = 0, len(M) - 1; w = played(arm, M, H, names, few(len(M))); assert w[0] < .5 and w[1] < .5 and w[3] < .5, "%s: the rig does not play what was animated: %s" % (n, w)
        sc.frame_set(0); pick(arm); bpy.ops.export_scene.fbx(filepath=out + "/%s@%s.fbx" % (NAME, n), object_types={"ARMATURE"}, **CLIP, **FBX); print("CLIP %-8s %3d keys, rig off by %.3f mm %.3f deg (%s), twist %.3f deg, %.0f s" % (n, len(M), *w[:3], w[3], time.time() - T0), flush=True)
        arm.animation_data.action = None; bpy.data.actions.remove(ac)
        for b in arm.pose.bones: b.matrix_basis.identity()
    print("CLIPS still channels: all, still, widest still, narrowest moving", json.dumps(still))

def blend(path, tex, made=None):
    import controls
    E, I = read("export"); names = [str(n) for n in E["names"]]; sc = scene()
    if made is None: G = read("game"); arm, ob = build(G, materials(tex))
    else: G, arm, ob = made
    same_bones(G, E); controls.handles(arm); controls.wire(arm); worst = {}
    for n, inf in I.items(): M, H = E[n + "_M"], E[n + "_H"]; controls.action(arm, n, M, H, names, E["parent"], E["heads"], inf["loop"]); worst[n] = played(arm, M, H, names, few(len(M)))
    print("BLEND CHECK " + "; ".join("%s %.2f mm %.2f deg %s, twist %.1f" % (n, *w) for n, w in worst.items())); bad = [n for n, w in worst.items() if w[0] > 2 or w[1] > 2 or w[3] > 9]; assert not bad, "the control rig does not play what was animated: %s" % bad
    first = "Idle" if "Idle" in I else next(iter(I)); arm.animation_data.action = bpy.data.actions["%s_%s" % (NAME, first)]; sc.frame_start, sc.frame_end = 0, I[first]["frames"] - 1; sc.frame_set(0); pick(arm); bpy.context.preferences.filepaths.save_version = 0; os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=path, compress=True, relative_remap=True); print("BLEND %s, %d actions, %.0f s" % (path, len(I), time.time() - T0))

if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True); what = argv[0] if argv else "help"; tex = lambda i: argv[i] if len(argv) > i and argv[i] != "plain" else None
    if what == "tangents":
        ob, W = mesh(read("game"), {m: bpy.data.materials.new(m) for m in MATS}); me = ob.data; me.calc_tangents(uvmap="UVMap"); L = len(me.loops); a, b, s = np.empty(L * 3, np.float32), np.empty(L * 3, np.float32), np.empty(L, np.float32); me.loops.foreach_get("tangent", a); me.loops.foreach_get("normal", b); me.loops.foreach_get("bitangent_sign", s)
        f = HERE + "/cache/%s" % OPT.get("out", "tangents"); np.save(f + ".tmp.npy", np.c_[a.reshape(-1, 3), b.reshape(-1, 3), s].reshape(-1, 3, 7)); os.replace(f + ".tmp.npy", f + ".npy"); print("TANGENTS", L // 3, "triangles, %.0f s" % (time.time() - T0))
    elif what == "model": model(argv[1], tex(2))
    elif what == "clips": clips(argv[1], argv[2].split(",") if len(argv) > 2 else None)
    elif what == "blend": blend(argv[1], tex(2))
    elif what == "save": made = model(argv[2], tex(3)); blend(argv[1], None, made); bpy.ops.wm.read_factory_settings(use_empty=True); clips(argv[2], None)
    else: raise SystemExit(__doc__)
