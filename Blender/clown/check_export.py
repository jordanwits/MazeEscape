"""Reads the written FBX files back and compares them with what was animated. Blender: ... --python check_export.py -- <fbx dir> [--exp=export] [--game=game] [--clips=Chase,Laugh] [--report=file.json]
Clown.fbx: bones, parents, joints, size, weights, materials, UVs.  Clown@*.fbx: take, frames, 30 fps, no missing bone, and every bone in every frame against cache/export.npz (2 mm, 2 degrees, twist bones 9). FAIL lines and exit code 1 when something is wrong.
The clip's bones are compared as Unity uses them: moved by the clip file, turned against the rest of Clown.fbx"""
import bpy, sys, os, pickle, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); av = sys.argv[sys.argv.index("--") + 1:]; OPT = dict(a[2:].split("=", 1) for a in av if a.startswith("--")); D = [a for a in av if not a.startswith("--")][0]; T0 = time.time(); bad = []; out = dict(clips={})
def ok(c, s):
    print(("  ok    " if c else "  FAIL  ") + s, flush=True)
    if not c: bad.append(s)
def load(f): bpy.ops.wm.read_factory_settings(use_empty=True); bpy.context.scene.render.fps = 30; bpy.ops.import_scene.fbx(filepath=f, automatic_bone_orientation=False, ignore_leaf_bones=False); return next(o for o in bpy.data.objects if o.type == "ARMATURE"), [o for o in bpy.data.objects if o.type == "MESH"]
def turn(R_): w = np.trace(R_, axis1=-2, axis2=-1); s = np.stack([R_[..., 2, 1] - R_[..., 1, 2], R_[..., 0, 2] - R_[..., 2, 0], R_[..., 1, 0] - R_[..., 0, 1]], -1); return np.degrees(np.arctan2(np.linalg.norm(s, axis=-1), w - 1))
def rest(arm, names): Q = np.array(arm.matrix_world); A = np.array([np.array(arm.data.bones[n].matrix_local) for n in names]); return Q @ A
unit = lambda A: A / np.linalg.norm(A, axis=-2, keepdims=True)
E = np.load(HERE + "/cache/%s.npz" % OPT.get("exp", "export")); I = json.load(open(HERE + "/cache/%s.json" % OPT.get("exp", "export"))); names = [str(n) for n in E["names"]]; parent = E["parent"]; tw = np.array([n.endswith("Twist") for n in names])

print("Clown.fbx"); arm, ms = load(D + "/Clown.fbx"); have = [b.name for b in arm.data.bones]; ok(arm.name == "Clown_Rig", "armature is called " + arm.name); ok(len(have) == len(names) and set(have) == set(names), "%d bones, %d expected; missing %s, too many %s" % (len(have), len(names), sorted(set(names) - set(have))[:5], sorted(set(have) - set(names))[:5]))
wrong = [n for n, p in zip(names, parent) if n in have and (arm.data.bones[n].parent.name if arm.data.bones[n].parent else None) != (names[p] if p >= 0 else None)]; ok(not wrong, "every bone hangs on its parent %s" % wrong[:5]); R0 = rest(arm, names); e = np.linalg.norm(R0[:, :3, 3] - E["heads"], axis=1) * 1e3; ok(e.max() < .1, "joints where they belong, worst %.3f mm (%s)" % (e.max(), names[e.argmax()]))
ok(not bpy.data.actions, "no take in the model file"); ok(len(ms) == 1 and ms[0].name == "Clown", "one mesh: %s" % [m.name for m in ms]); o = ms[0]; me = o.data; co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); M = np.array(o.matrix_world); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
G = pickle.load(open(HERE + "/cache/%s.pkl" % OPT.get("game", "game"), "rb")); x = np.concatenate([p["x"] for p in G["parts"]]); nt = sum(len(p["t"]) for p in G["parts"]); ok(len(me.polygons) == nt and all(len(p.vertices) == 3 for p in me.polygons), "%d triangles, %d in the game mesh, %d vertices" % (len(me.polygons), nt, len(co))); lo, hi = co.min(0), co.max(0); ok(np.abs(np.r_[lo - x.min(0), hi - x.max(0)]).max() < 1e-3, "size %s m, from %s to %s (his left is +x, he faces -y)" % ((hi - lo).round(3).tolist(), lo.round(3).tolist(), hi.round(3).tolist()))
gn = [g.name for g in o.vertex_groups]; k = np.array([sum(g.weight > 0 for g in v.groups) for v in me.vertices]); s = np.array([sum(g.weight for g in v.groups) for v in me.vertices]); ok(k.max() <= 4 and k.min() > 0 and np.abs(s - 1).max() < 5e-3, "weights: %d to %d bones on a point, sums %.4f to %.4f, %d bones carry something" % (k.min(), k.max(), s.min(), s.max(), len(gn)))
mt = [m.name if m else None for m in me.materials]; ok(sorted(map(str, mt)) == ["Clown_Cloth", "Clown_Props", "Clown_Skin"], "materials %s" % mt); uv = np.empty(len(me.loops) * 2); me.uv_layers[0].data.foreach_get("uv", uv); ok(len(me.uv_layers) == 1 and uv.min() > -1e-4 and uv.max() < 1 + 1e-4, "one UV set, %.3f to %.3f" % (uv.min(), uv.max())); mi = np.empty(len(me.polygons), int); me.polygons.foreach_get("material_index", mi); print("        triangles per material: " + ", ".join("%s %d" % (n, (mi == i).sum()) for i, n in enumerate(mt))); out["model"] = dict(bones=len(have), triangles=len(me.polygons), vertices=len(co), size=(hi - lo).tolist())

want = OPT["clips"].split(",") if "clips" in OPT else list(I); files = sorted(f[6:-4] for f in os.listdir(D) if f.startswith("Clown@") and f.endswith(".fbx"))
if "clips" not in OPT: ok(set(files) == set(want), "clip files: %s" % files)
AT = np.linalg.inv(R0)
for n in want:
    arm, ms = load(D + "/Clown@%s.fbx" % n); ac = list(bpy.data.actions); hv = {b.name for b in arm.data.bones}; F = len(E[n + "_M"]); fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base; r = ac[0].frame_range if ac else (0, 0); sc = bpy.context.scene; c0 = "%-8s" % n
    if not (len(ac) == 1 and not ms and hv == set(names)): ok(False, c0 + "one take, no mesh, all bones: %d takes, %d meshes, missing %s" % (len(ac), len(ms), sorted(set(names) - hv)[:5])); continue
    pb = [arm.pose.bones[q] for q in names]; P = np.empty((F, len(names), 4, 4)); f0 = int(round(r[0]))
    for f in range(F): sc.frame_set(f0 + f); Q = np.array(arm.matrix_world); P[f] = [np.array(b.matrix) for b in pb]; P[f] = Q @ P[f]
    a = turn(unit(P[..., :3, :3]) @ unit(R0[:, :3, :3]).transpose(0, 2, 1) @ E[n + "_M"].transpose(0, 1, 3, 2)); d = np.linalg.norm(P[..., :3, 3] - E[n + "_H"], axis=-1) * 1e3; i, j, k = (np.unravel_index(q.argmax(), q.shape) for q in (d, np.where(tw, 0, a), np.where(tw, a, 0))); sz = np.linalg.norm(P[..., :3, :3], axis=-2) / np.linalg.norm(R0[:, :3, :3], axis=-2)
    ok(abs(r[1] - r[0] - (F - 1)) < .01 and abs(fps - 30) < .01 and d.max() < 2 and a[:, ~tw].max() < 2 and a[:, tw].max() < 9 and np.abs(sz - 1).max() < 1e-3, c0 + "take %-24s %3d frames at %g fps, worst %.3f mm (%s frame %d), %.3f deg (%s frame %d), twist %.3f deg" % (ac[0].name, r[1] - r[0] + 1, fps, d.max(), names[i[1]], i[0], a[j], names[j[1]], j[0], a[k])); out["clips"][n] = dict(frames=F, mm=float(d.max()), deg=float(a[j]), twist=float(a[k]))
    if I[n]["loop"]: q = np.abs(P[0] - P[-1]).max(); ok(q < 1e-4, c0 + "ends where it began (%.6f)" % q)
print("CHECK %s, %.0f s" % ("PASS" if not bad else "FAIL: %d" % len(bad), time.time() - T0))
if "report" in OPT: json.dump(dict(out, failed=bad), open(OPT["report"], "w"), indent=1)
if bad: sys.exit(1)
