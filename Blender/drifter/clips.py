"""Reads a few moments out of the game's own animation files as world-space turns away from the T-pose. Nothing is written to Assets.
blender --background --factory-startup --python clips.py -- out.npz  name=file@part,part,...     (part = 0..1 through the clip; the first is called name, the others name2, name3 ...)"""
import bpy, sys
import numpy as np
a = sys.argv[sys.argv.index("--") + 1:]; out = {}
for item in a[1:]:
    nm, _, rest = item.partition("="); f, _, ts = rest.rpartition("@"); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=f, use_anim=True); arm = next(o for o in bpy.data.objects if o.type == "ARMATURE"); sc = bpy.context.scene; f0, f1 = arm.animation_data.action.frame_range; unit = lambda M: np.array(M.to_3x3().normalized()); names = [b.name.split(":")[-1] for b in arm.data.bones]; i = {n: k for k, n in enumerate(names)}
    for j, part in enumerate(ts.split(",")):
        sc.frame_set(int(round(f0 + float(part) * (f1 - f0)))); bpy.context.view_layer.update(); W = arm.matrix_world; D = []; H0 = []; H = []
        for b in arm.data.bones: R0 = unit(W @ b.matrix_local); R = unit(W @ arm.pose.bones[b.name].matrix); D.append(R @ np.linalg.inv(R0)); H0.append(np.array(W @ b.head_local)); H.append(np.array(W @ arm.pose.bones[b.name].head))
        H0, H = np.array(H0), np.array(H); leg = np.linalg.norm(H0[i["LeftUpLeg"]] - H0[i["LeftFoot"]]); d = H0[i["LeftHand"]] - H0[i["LeftArm"]]; d /= np.linalg.norm(d); key = nm + (str(j + 1) if j else ""); print("CLIP %-8s frame %3d of %d-%d, %d bones, rest arm %s%s" % (key, sc.frame_current, f0, f1, len(names), np.round(d, 2), "" if d[0] > .98 else "   NOT A T-POSE")); out[key + "_D"] = np.array(D); out[key + "_n"] = np.array(names); out[key + "_h"] = (H[i["Hips"]] - H0[i["Hips"]]) / leg
np.savez(a[0], **out)
