"""Headless Blender: import each FBX and dump per-frame world joint positions/rotations.
nice -n 10 /h/blender/blender.exe --background --factory-startup --threads 2 --python dump_fbx.py -- list.txt outdir
list.txt: one 'key|absolute path' per line.  Output: outdir/<key>.npz and outdir/<key>.json
Positions are metres in Blender world space (Z up, character faces -Y, his left = +X), prefab scale NOT applied."""
import bpy, sys, json, os, traceback
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]
lst, out = argv[0], argv[1]
from io_scene_fbx import parse_fbx

def raw_info(path):
    root, ver = parse_fbx.parse(path)
    info = dict(fbx_version=ver, stacks=[], creator=None)
    for e in root.elems:
        if e.id == b"GlobalSettings":
            for p in e.elems:
                if p.id == b"Properties70":
                    for q in p.elems:
                        n = q.props[0].decode()
                        if n in ("UpAxis", "UpAxisSign", "FrontAxis", "FrontAxisSign", "CoordAxis", "CoordAxisSign", "UnitScaleFactor", "TimeMode", "CustomFrameRate", "TimeSpanStart", "TimeSpanStop"):
                            info[n] = q.props[4]
        if e.id == b"Creator": info["creator"] = e.props[0].decode(errors="replace")
        if e.id == b"Objects":
            nk = {}; tmin = None; tmax = None; steps = set()
            for o in e.elems:
                if o.id == b"AnimationStack":
                    d = dict(name=o.props[1].split(b"\x00")[0].decode(errors="replace"))
                    for p in o.elems:
                        if p.id == b"Properties70":
                            for q in p.elems: d[q.props[0].decode()] = q.props[4] if len(q.props) > 4 else None
                    info["stacks"].append(d)
                if o.id == b"AnimationCurve":
                    for p in o.elems:
                        if p.id == b"KeyTime":
                            t = np.array(p.props[0], dtype=np.int64); 
                            if len(t) > 1:
                                steps.update(np.unique(np.diff(t)).tolist()[:4]); tmin = t[0] if tmin is None else min(tmin, t[0]); tmax = t[-1] if tmax is None else max(tmax, t[-1]); nk[len(t)] = nk.get(len(t), 0) + 1
            KT = 46186158000
            info["key_t0_s"] = None if tmin is None else float(tmin) / KT; info["key_t1_s"] = None if tmax is None else float(tmax) / KT
            info["key_step_s"] = sorted(round(s / KT, 5) for s in steps)[:4]; info["key_counts"] = {str(k): v for k, v in sorted(nk.items())}
            for d in info["stacks"]:
                for k in ("LocalStart", "LocalStop", "ReferenceStart", "ReferenceStop"):
                    if isinstance(d.get(k), int): d[k + "_s"] = d[k] / KT
    return info

for line in open(lst, encoding="utf8"):
    line = line.strip()
    if not line: continue
    key, path = line.split("|", 1)
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        info = dict(key=key, path=path, raw=raw_info(path))
        bpy.ops.import_scene.fbx(filepath=path, use_anim=True)
        sc = bpy.context.scene; fps = sc.render.fps / sc.render.fps_base
        arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        if not arms: print("NOARM", key); continue
        arm = max(arms, key=lambda o: len(o.data.bones))
        info["armatures"] = [[o.name, len(o.data.bones), list(o.scale), [round(x, 4) for x in o.rotation_euler]] for o in arms]
        info["actions"] = [[a.name, float(a.frame_range[0]), float(a.frame_range[1])] for a in bpy.data.actions]
        info["fps"] = fps
        ms = [o for o in bpy.data.objects if o.type == "MESH"]; info["meshes"] = []
        W = np.array(arm.matrix_world)
        for o in ms:
            v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); M = np.array(o.matrix_world); v = v @ M[:3, :3].T + M[:3, 3]
            info["meshes"].append(dict(name=o.name, verts=len(v), min=v.min(0).round(4).tolist(), max=v.max(0).round(4).tolist()))
        bones = list(arm.data.bones); names = [b.name for b in bones]; idx = {n: i for i, n in enumerate(names)}
        info["bones"] = names; info["parents"] = [idx[b.parent.name] if b.parent else -1 for b in bones]
        mw = arm.matrix_world
        rh = np.array([list(mw @ b.head_local) for b in bones]); rt = np.array([list(mw @ b.tail_local) for b in bones])
        rm = np.array([np.array(mw @ b.matrix_local) for b in bones])
        act = arm.animation_data.action if arm.animation_data else None
        # several stacks: pick the longest action on this armature
        cand = [a for a in bpy.data.actions]
        if act is None and cand: act = cand[0]
        info["used_action"] = act.name if act else None
        sets = {}
        for a in ([act] if act else []):
            f0, f1 = a.frame_range; F = np.arange(int(round(f0)), int(round(f1)) + 1)
            H = np.empty((len(F), len(bones), 3)); T = np.empty_like(H); R = np.empty((len(F), len(bones), 3, 3)); A = np.empty((len(F), 4, 4))
            pbs = [arm.pose.bones[n] for n in names]
            for k, f in enumerate(F):
                sc.frame_set(int(f)); mw = arm.matrix_world; A[k] = np.array(mw)
                for i, pb in enumerate(pbs):
                    M = mw @ pb.matrix; H[k, i] = M.translation; T[k, i] = mw @ pb.tail; R[k, i] = np.array(M.to_3x3().normalized())
            sets = dict(frames=F, head=H, tail=T, rot=R, armw=A)
        np.savez(os.path.join(out, key + ".npz"), rest_head=rh, rest_tail=rt, rest_mat=rm, names=np.array(names), parents=np.array(info["parents"]), fps=fps, **sets)
        json.dump(info, open(os.path.join(out, key + ".json"), "w"), indent=1, default=str)
        print("OK", key, info["actions"], "fps", fps, "bones", len(names))
    except Exception:
        print("FAIL", key, path); traceback.print_exc()
print("DUMP DONE")
