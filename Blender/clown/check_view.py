"""Pictures of the written FBX files, as the game gets them: Clown.fbx is posed by the bones of Clown@<Clip>.fbx, nothing comes from export.npz.
python check_view.py <fbx dir> <clip:frame,frame,...> [more clips] [--at=Neck] [--off=dx,dy,dz] [--h=2.6] [--views=f,p^20] [--res=480,640] [--tag=rig_fbx] [--game=game]   -> renders/<tag>.png, one column per frame, one row per view
Colours: "col" of the parts in cache/<game>.pkl if they have it (same order of points as in the FBX), otherwise one colour per material"""
import sys, os, json, pickle, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); C_ = HERE + "/cache/"; BL = ["H:/blender/blender.exe", "--background", "--factory-startup", "--threads", "3", "--python-exit-code", "1", "--python"]
def inside():
    """in Blender: the posed points of the mesh in the wanted frames"""
    import bpy, numpy as np
    d, job, out = sys.argv[sys.argv.index("--") + 1:][:3]; job = json.load(open(job)); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=d + "/Clown.fbx"); ob = next(o for o in bpy.data.objects if o.type == "MESH"); rig = next(o for o in bpy.data.objects if o.type == "ARMATURE"); sc = bpy.context.scene; res = {}; me = ob.data
    for c, fr in job:
        old = set(bpy.data.objects); bpy.ops.import_scene.fbx(filepath=d + "/Clown@%s.fbx" % c); src = next(o for o in set(bpy.data.objects) - old if o.type == "ARMATURE")
        for b in rig.pose.bones:
            for k in list(b.constraints): b.constraints.remove(k)
            k = b.constraints.new("COPY_TRANSFORMS"); k.target = src; k.subtarget = b.name
        for f in fr: sc.frame_set(int(round(src.animation_data.action.frame_range[0])) + f); e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); co = np.empty(len(e.vertices) * 3); e.vertices.foreach_get("co", co); M = np.array(ob.matrix_world); res["%s|%d" % (c, f)] = (co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).astype(np.float32); res["%s|%d|bones" % (c, f)] = np.array([np.array(rig.matrix_world @ b.matrix)[:3, 3] for b in rig.pose.bones])
    t = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", t); mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi); np.savez(out, tris=t.reshape(-1, 3), mat=mi, names=np.array([b.name for b in rig.pose.bones]), **res)
if __name__ == "__main__":
    try: import bpy; inside(); sys.exit(0)
    except ImportError: pass
    import numpy as np
    from PIL import Image
    a = [v for v in sys.argv[1:] if not v.startswith("--")]; o = dict(v[2:].split("=", 1) for v in sys.argv[1:] if v.startswith("--")); tag = o.get("tag", "rig_fbx"); job = [(q.split(":")[0], [int(f) for f in q.split(":")[1].split(",")]) for q in a[1:]]; tmp = C_ + tag + "_view"; json.dump(job, open(tmp + ".json", "w")); run = lambda *k: subprocess.run([*BL, *k], capture_output=True, text=True, errors="replace")
    r = run(HERE + "/check_view.py", "--", os.path.abspath(a[0]).replace("\\", "/"), tmp + ".json", tmp + ".npz"); assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]; d = dict(np.load(tmp + ".npz")); names = [str(n) for n in d["names"]]; col = np.empty((len(d[[k for k in d if "|" in k][0]]), 3), np.float32); col[d["tris"].ravel()] = np.repeat(np.array(((.45, .38, .32), (.30, .20, .10), (.25, .10, .06)))[d["mat"]], 3, 0); g = C_ + o.get("game", "game") + ".pkl"
    if os.path.exists(g):
        P = pickle.load(open(g, "rb"))["parts"]
        if all("col" in p for p in P) and sum(len(p["x"]) for p in P) == len(col): col = np.concatenate([p["col"] for p in P]).astype(np.float32)
    h = float(o.get("h", 2.6)); res = [int(v) for v in o.get("res", "480,640").split(",")]; ANG = dict(f=0, p=38, q=-38, l=90, r=-90, b=180); rows = []
    for c, fr in job:
        for f in fr:
            at = d["%s|%d|bones" % (c, f)][next(i for i, n in enumerate(names) if n.endswith(o.get("at", "Spine")))] + [float(v) for v in o.get("off", "0,0,0").split(",")]; cams = []; np.savez(tmp + "_m.npz", co=d["%s|%d" % (c, f)], tris=d["tris"], col=col)
            for v in o.get("views", "f,p^20").split(","): b, _, e = v.partition("^"); y = np.radians(ANG[b] if b in ANG else float(b)); e = np.radians(float(e or 0)); D = np.array([np.sin(y) * np.cos(e), -np.cos(y) * np.cos(e), np.sin(e)]); cams.append(dict(name="%s_%s_%d_%s" % (tag, c, f, v.replace("^", "_")), at=list(at), loc=list(at + D * 4), res=res, ortho=h))
            os.makedirs(C_ + "shots", exist_ok=True); json.dump(dict(out=C_ + "shots", samples=16, lights="body", meshes=[dict(npz=tmp + "_m.npz", attr="col", rough=.8)], cams=cams), open(tmp + ".json", "w")); r = run(HERE + "/preview.py", "--", tmp + ".json"); fs = [C_ + "shots/%s.png" % k["name"] for k in cams]; assert all(os.path.exists(q) for q in fs), r.stdout[-1500:]; rows.append([Image.open(q).convert("RGB") for q in fs]); [os.remove(q) for q in fs]
    W = Image.new("RGB", (res[0] * len(rows), res[1] * len(rows[0]))); [W.paste(p, (i * res[0], j * res[1])) for i, q in enumerate(rows) for j, p in enumerate(q)]; W.save(HERE + "/renders/%s.png" % tag); [os.remove(tmp + e) for e in (".json", ".npz", "_m.npz")]; print("SAVED renders/%s.png" % tag, W.size)
