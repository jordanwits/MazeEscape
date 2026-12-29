"""The animator's side of the rig (Blender): twist bones that work by themselves, IK handles for hands and feet that can be switched on per limb, shapes and bone collections, all clips as actions.
Nothing here reaches the game: handles are not deform bones, and the clips are exported with everything evaluated."""
import bpy, math, os
import numpy as np
from mathutils import Matrix, Vector
P_ = "mixamorig:"; LIMBS = {"Left Arm": ("LeftArm", "LeftForeArm", "LeftHand", "Elbow.L", "Hand.L"), "Right Arm": ("RightArm", "RightForeArm", "RightHand", "Elbow.R", "Hand.R"), "Left Leg": ("LeftUpLeg", "LeftLeg", "LeftFoot", "Knee.L", "Foot.L"), "Right Leg": ("RightUpLeg", "RightLeg", "RightFoot", "Knee.R", "Foot.R")}

def shapes():
    """wire shapes for the handles, in a hidden collection"""
    col = bpy.data.collections.new("Rig shapes"); bpy.context.scene.collection.children.link(col); out = {}
    def add(n, v, e): me = bpy.data.meshes.new("WGT_" + n); me.from_pydata(v, e, []); o = bpy.data.objects.new("WGT_" + n, me); col.objects.link(o); out[n] = o
    k = 24; c = [(math.cos(2 * math.pi * i / k), 0, math.sin(2 * math.pi * i / k)) for i in range(k)]; add("ring", c, [(i, (i + 1) % k) for i in range(k)])
    v = [(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]; add("box", v, [(i, j) for i in range(8) for j in range(i) if bin(i ^ j).count("1") == 1])
    s = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]; add("diamond", [tuple(.5 * a for a in q) for q in s], [(i, j) for i in range(6) for j in range(i) if i // 2 != j // 2]); col.hide_viewport = True; col.hide_render = True; return out

def handles(ob, K):
    """edit-mode part: the extra bones"""
    bpy.context.view_layer.objects.active = ob; bpy.ops.object.mode_set(mode="EDIT"); eb = ob.data.edit_bones
    for nm, (a, b, c, pole, hand) in LIMBS.items():
        A, B, C = (eb[P_ + q].head.copy() for q in (a, b, c)); e = eb.new("IK_" + hand); e.head = C; e.tail = eb[P_ + c].tail; e.roll = eb[P_ + c].roll; e.use_deform = False; u = (C - A).normalized(); k = B - A; k = (k - k.dot(u) * u); k = k.normalized() if k.length > .01 * K else Vector((0, 1 if "Arm" in nm else -1, 0)); p = eb.new("IK_" + pole); p.head = B + k * .55 * K; p.tail = p.head + k * .12 * K; p.use_deform = False
    bpy.ops.object.mode_set(mode="OBJECT")

def pole_angle(ob, a, b, c, pole):
    """the angle at which the IK solver leaves the limb exactly as it is"""
    A, B, C, P = ob.data.bones[P_ + a], ob.data.bones[P_ + b], ob.data.bones[P_ + c], ob.data.bones["IK_" + pole]; ax = (C.head_local - A.head_local).normalized(); f = lambda v: (v - v.dot(ax) * ax).normalized(); n = f(P.head_local - A.head_local); x = f(A.matrix_local.to_3x3().col[0]); return math.atan2(x.cross(n).dot(ax), x.dot(n))

def wire(ob, K):
    """pose-mode part: constraints, drivers, shapes, collections"""
    W = shapes(); pb = ob.pose.bones; bpy.context.view_layer.update()
    for b in pb: b.rotation_mode = "QUATERNION"
    for nm, (a, b, c, pole, hand) in LIMBS.items():
        prop = "IK " + nm; ob[prop] = 0.0; ob.id_properties_ui(prop).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, description="0 = the limb follows its own bones (as the clips do), 1 = it follows the handle"); ob.property_overridable_library_set('["%s"]' % prop, True)
        k = pb[P_ + b].constraints.new("IK"); k.target = ob; k.subtarget = "IK_" + hand; k.pole_target = ob; k.pole_subtarget = "IK_" + pole; k.chain_count = 2; k.use_stretch = False; k.pole_angle = pole_angle(ob, a, b, c, pole); r = pb[P_ + c].constraints.new("COPY_ROTATION"); r.target = ob; r.subtarget = "IK_" + hand
        for q in (k, r): d = q.driver_add("influence").driver; d.type = "AVERAGE"; v = d.variables.new(); v.targets[0].id = ob; v.targets[0].data_path = '["%s"]' % prop
    for s in ("Left", "Right"):
        def twist(bone, of, k): b = pb[bone]; b.rotation_mode = "XYZ"; d = b.driver_add("rotation_euler", 1).driver; d.type = "SCRIPTED"; d.expression = "%.2f*t" % k; v = d.variables.new(); v.name = "t"; v.type = "TRANSFORMS"; t = v.targets[0]; t.id = ob; t.bone_target = P_ + of; t.transform_type = "ROT_Y"; t.rotation_mode = "SWING_TWIST_Y"; t.transform_space = "LOCAL_SPACE"
        twist(s + "ForeArmTwist", s + "Hand", .65); twist(s + "ArmTwist", s + "Arm", -.75); c = pb[s + "ArmTwist"].constraints.new("COPY_ROTATION"); c.target = ob; c.subtarget = P_ + s + "Arm"; c.owner_space = c.target_space = "LOCAL"; c.mix_mode = "BEFORE"
    big = dict(Hips=.34, Spine=.30, Spine1=.32, Spine2=.36, Neck=.17, Head=.24)
    for b in pb:
        n = b.name.replace(P_, ""); L = b.bone.length; r = big.get(n)
        if n.startswith("IK_"): b.custom_shape = W["diamond" if ("Knee" in n or "Elbow" in n) else "box"]; b.use_custom_shape_bone_size = False; b.custom_shape_scale_xyz = Vector((.10, .10, .10) if "Knee" in n or "Elbow" in n else ((.16, .26, .10) if "Hand" in n else (.17, .34, .14))) * K
        elif b.name.startswith(P_): b.custom_shape = W["ring"]; b.use_custom_shape_bone_size = False; r = r or (.035 if any(f in n for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")) else .10 if "Hand" in n or "Foot" in n or "Toe" in n else .13); b.custom_shape_scale_xyz = Vector((r, r, r)) * K; b.custom_shape_translation = Vector((0, L * .5, 0))
    cs = ob.data.collections; groups = {n: cs.new(n) for n in ("Handles (IK)", "Body", "Fingers", "Automatic twist", "Hanging, moved by the game", "Carry point")}
    def group(n):
        if n.startswith("IK_"): return "Handles (IK)", "THEME09"
        if n == "CarryAttach": return "Carry point", "THEME01"
        if n.endswith("Twist"): return "Automatic twist", "THEME10"
        if not n.startswith(P_): return "Hanging, moved by the game", "THEME15"
        return ("Fingers" if any(f in n for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")) else "Body"), ("THEME01" if "Right" in n else "THEME04" if "Left" in n else "THEME03")
    for b in ob.data.bones: g, c = group(b.name); groups[g].assign(b); b.color.palette = c; ob.pose.bones[b.name].color.palette = c
    for n in ("Automatic twist", "Hanging, moved by the game", "Carry point"): groups[n].is_visible = False
    ob.show_in_front = True; t = bpy.data.texts.new("Jailor rig panel.py"); t.from_string(open(os.path.dirname(os.path.abspath(__file__)) + "/panel.py", encoding="utf8").read()); t.use_module = True

def action(ob, name, M, H, names, parent, heads, K, loop, moved):
    """one clip as an action: turns from the bind pose -> bone channels. Body, robe and loincloth get keys; twist bones, strands and chains do not"""
    ac = bpy.data.actions.new("Jailor_" + name); ac.use_fake_user = True; F = len(M); fr = np.arange(F, dtype=np.float32); ob.animation_data_create(); ob.animation_data.action = ac; Q = {}
    from mathutils import Quaternion
    for i, n in enumerate(names):
        if not n.startswith((P_, "Robe", "Loin")): continue          # twist bones follow by constraint, strands and chains rest on their parents
        A = np.array(ob.data.bones[n].matrix_local.to_3x3()); p = parent[i]; L = M[:, i] if p < 0 else np.einsum("fji,fjk->fik", M[:, p], M[:, i]); B = np.einsum("ji,fjk,kl->fil", A, L, A); q = np.array([Matrix(b.tolist()).to_quaternion() for b in B])
        for f in range(1, F):
            if q[f] @ q[f - 1] < 0: q[f] = -q[f]
        ch = [('pose.bones["%s"].rotation_quaternion' % n, q)]
        if p < 0: ch.append(('pose.bones["%s"].location' % n, (H[:, i] - heads[i]) @ A * K))
        elif not n.startswith(P_):          # every robe bone was laid onto the simulated cloth by itself: it moves against its parent as well
            ch.append(('pose.bones["%s"].location' % n, (np.einsum("fji,fj->fi", M[:, p], H[:, i] - H[:, p]) - (heads[i] - heads[p])) @ A * K))
        for path, v in ch:
            for k in range(v.shape[1]):
                c = ac.fcurve_ensure_for_datablock(ob, path, index=k, group_name=n.replace(P_, "")); c.keyframe_points.add(F); c.keyframe_points.foreach_set("co", np.stack([fr, v[:, k]], 1).astype(np.float32).ravel()); c.keyframe_points.foreach_set("interpolation", np.ones(F, np.int32)); c.update()
    ac.use_frame_range = True; ac.frame_start, ac.frame_end = 0, F - 1; ac.use_cyclic = bool(loop); return ac
