"""Sidebar (N) > Clown: switch limbs between their own bones (FK, how the clips are keyed) and the handles (IK), without a jump."""
import bpy
from math import cos, sin
P_ = "mixamorig:"
LIMBS = {"Left Arm": ("LeftArm", "LeftForeArm", "LeftHand", "Elbow.L", "Hand.L"), "Right Arm": ("RightArm", "RightForeArm", "RightHand", "Elbow.R", "Hand.R"), "Left Leg": ("LeftUpLeg", "LeftLeg", "LeftFoot", "Knee.L", "Foot.L"), "Right Leg": ("RightUpLeg", "RightLeg", "RightFoot", "Knee.R", "Foot.R")}


def rig_of(context):
    ob = context.object
    if ob and ob.type == "MESH":
        ob = ob.find_armature()
    return ob if ob and ob.type == "ARMATURE" and "IK Left Arm" in ob else None


class CLOWN_OT_to_handles(bpy.types.Operator):
    """Put the handles where the limb is now, then let the limb follow them"""
    bl_idname = "clown.to_handles"
    bl_label = "Use handles"
    bl_options = {"UNDO"}
    limb: bpy.props.StringProperty()

    def execute(self, context):
        ob = rig_of(context); a, b, c, pole, hand = LIMBS[self.limb]; pb = ob.pose.bones
        A, B, C = (pb[P_ + q].matrix.copy() for q in (a, b, c)); p, m, e = A.translation, B.translation, C.translation
        u = (e - p).normalized(); r = A.to_3x3(); a_ = pb[P_ + b].constraints["IK"].pole_angle
        # Blender turns the limb until this direction of the upper bone faces the pole: put the pole exactly there, a little beside where the elbow or knee points
        k = r.col[0] * cos(a_) + r.col[2] * sin(a_); k = k - k.dot(u) * u; m = p + u * (m - p).dot(u)
        length = pb[P_ + a].bone.length
        pb["IK_" + hand].matrix = C
        t = pb["IK_" + pole].bone.matrix_local.copy(); t.translation = m + k.normalized() * length * 1.4
        pb["IK_" + pole].matrix = t
        ob["IK " + self.limb] = 1.0
        ob.update_tag(); context.view_layer.update()
        frame = context.scene.frame_current
        for n in ("IK_" + hand, "IK_" + pole):
            pb[n].keyframe_insert("location", frame=frame)
            pb[n].keyframe_insert("rotation_quaternion", frame=frame)
        return {"FINISHED"}


class CLOWN_OT_to_bones(bpy.types.Operator):
    """Copy what the handles made of the limb onto its own bones, on this frame, and let go of the handles"""
    bl_idname = "clown.to_bones"
    bl_label = "Back to bones"
    bl_options = {"UNDO"}
    limb: bpy.props.StringProperty()

    def execute(self, context):
        ob = rig_of(context); pb = ob.pose.bones; names = [P_ + q for q in LIMBS[self.limb][:3]]
        now = {n: pb[n].matrix.copy() for n in names}
        ob["IK " + self.limb] = 0.0
        ob.update_tag(); context.view_layer.update()
        for n in names:
            pb[n].matrix = now[n]
            context.view_layer.update()
            pb[n].keyframe_insert("rotation_quaternion", frame=context.scene.frame_current)
        return {"FINISHED"}


class CLOWN_PT_rig(bpy.types.Panel):
    bl_label = "Clown"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Clown"

    @classmethod
    def poll(cls, context):
        return rig_of(context) is not None

    def draw(self, context):
        ob = rig_of(context); col = self.layout.column()
        for limb in LIMBS:
            row = col.row(align=True); row.prop(ob, '["IK %s"]' % limb, text=limb, slider=True)
            row.operator("clown.to_handles", text="", icon="CON_KINEMATIC").limb = limb
            row.operator("clown.to_bones", text="", icon="BONE_DATA").limb = limb
        col.separator(); col.label(text="Bone groups"); box = col.column(align=True)
        for c in ob.data.collections:
            box.prop(c, "is_visible", text=c.name, toggle=True)


CLASSES = (CLOWN_OT_to_handles, CLOWN_OT_to_bones, CLOWN_PT_rig)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
