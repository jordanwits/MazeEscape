"""Pictures of the grips, built from Businessman_holds.json alone (holds_check.scene): his real skin and sleeves, the item with its own textures. Every grip from two sides, held the way he holds it in the game with the view level.
    python holds_show.py [name ...] [--res=460 --samples=24 --shrink=1 --sheet=elsewhere.png --cpu]
    python holds_show.py --face [--res= --sheet=]     his face with the harmonica at the mouth, hand and sleeve with it, from the front and from both sides
Writes cache/holds/pictures/holds_<name>.png and, when all are made, holds.png beside them (with --sheet only that one file). One Blender for all of them; run by itself inside it for the actual rendering"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE)
# two looks, in the hand's own directions (towards the fingertips, out of the back of the hand, towards the thumb): on thumb and fingertips, and over the fingers from outside
LOOKS = ((.30, -.80, .62), (.80, .28, .50)); OWN = {"flaregun": ((-.35, -.75, .60), (.75, .45, -.35)), "ticket": ((.10, -.70, .75), (.85, .35, .45)), "harmonica": ((.35, -.75, .65), (.80, .10, .55)), "harmonica_mouth": ((.35, -.75, .65), (.80, .10, .55)), "ball": ((.35, -.20, .95), (.80, .60, -.10)), "ring": ((-.45, -.55, .70), (.85, .30, .45))}
SPAN = dict(flaregun=.30, sword=.30, crowbar=.30, ticket=.30, ball=.30, starball=.56, ring=.32, key=.30, key_small=.28, jailorkey=.30, clownkey=.30)
if "bpy" not in sys.modules and "--inside" not in sys.argv:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); import json, pickle, re, subprocess, numpy as np, holds_items as HI, holds_check as C, view
    from PIL import Image, ImageDraw, ImageFont
    kw = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--")); J = json.load(open(C.JSON, encoding="utf-8")); rigs = {s: C.Rig(s, J) for s in ("Right", "Left")}; rigs["Right"].other = rigs["Left"]; names = [a for a in sys.argv[1:] if not a.startswith("--")] or [e["name"] for e in J["grips"]]; res = int(kw.get("res", 460)); jobs = []; U2B = np.array([[-1., 0, 0], [0, 0, -1], [0, 1, 0]])          # Unity to Blender: he looks towards -y
    def material(m):
        f = m; t = open(HI.ROOT + f, encoding="utf-8").read(); T = {k: HI.asset(g) for k, g in re.findall(r"- (\w+):\s*\n\s*m_Texture: \{fileID: \d+, guid: (\w+)", t)}; col = re.search(r"- _BaseColor: \{r: ([\d.e-]+), g: ([\d.e-]+), b: ([\d.e-]+)", t); num = lambda k, d: float((re.search(r"- %s: ([\d.]+)" % k, t) or [0, d])[1]); p = lambda k: HI.ROOT + T[k] if T.get(k) else None; return dict(base=p("_BaseMap"), normal=p("_BumpMap"), metal=p("_MetallicGlossMap"), color=[float(col[k]) for k in (1, 2, 3)] if col else [1, 1, 1], metallic=num("_Metallic", 0), smooth=num("_Smoothness", .5))
    for e in [e for e in J["grips"] if e["name"] in names]:
        I, ip, iR, hands = C.scene(e, J, rigs); parts = []
        if e["name"] in ("sword", "crowbar"):          # nothing says how the hand stands: shown with the knuckles up and the bar level
            from holds_hand import Hand, arm, CLIPS
            D = arm(Hand(), CLIPS[e["holdPose"]])[3] @ rigs["Right"].rest[0]; M = D @ hands[0][4].T
        elif e["name"] == "starball": M = np.eye(3)
        else: M = np.eye(3)
        o = hands[0][3]; to = lambda x: ((x - o) @ M.T) @ U2B.T
        for _, rig, loc, p, R in hands:
            F = rig.forearm(e, R)          # sleeve and wrist as the clip has the arm, not straight behind the hand: only so a bent wrist shows
            for q in [next(q for q in rig.G["parts"] if q["name"] == "hand_" + rig.side[0].lower())] + rig.sleeve:
                hand = q["name"][:5] == "hand_"; x, n, t = np.asarray(q["xt"]) @ rig.B.T, np.asarray(q["nt"]) @ rig.B.T, np.asarray(q["t"]); k = (x[t][:, :, 0] * (1 if rig.side == "Right" else -1) > 0).all(1); W = None if hand else rig.cloth(q)
                if not k.any(): continue
                y = rig.skin(loc, p, R, x, W, F); m = rig.skin(loc, p, R, x + 1e-3 * n, W, F) - y; parts.append(dict(x=to(y), n=(m / np.linalg.norm(m, axis=1, keepdims=True)) @ M.T @ U2B.T, t=t[k], uv=np.asarray(q["auv"])[k], mat=q["mat"]))
        for p in I["pieces"]: parts.append(dict(x=to(ip + p["x"] @ iR.T), t=np.asarray(p["t"])[:, ::-1], uv=np.asarray(p["uv"])[:, ::-1], mi=p["mi"], mats=[material(m) for m in p["mats"]]))
        H = M @ hands[0][4] @ rigs["Right"].rest[0].T; y = to(hands[0][0]); own = rigs["Right"].lab < 16; mid = y[own].mean(0) if len(hands) < 2 else np.mean([to(q[0])[own].mean(0) for q in hands], 0); looks = OWN.get(e["name"], LOOKS)
        if e["name"] == "starball": views = [np.array(v) for v in ((.15, -1., .25), (-1., -.35, .35))]
        else: views = [U2B @ H @ np.array(v) for v in looks]
        jobs.append(dict(name=e["name"], parts=parts, at=mid + (0 if e["name"] == "starball" else .0), views=views, span=SPAN.get(e["name"], .25)))
    if "face" in kw:          # T-pose, the harmonica where the game puts it (holds_check.mouth_place); the hand as the follower turns it
        e = next(e for e in J["grips"] if e["name"] == "harmonica_mouth"); r = rigs["Right"]; I, ip, iR, hands = C.scene(e, J, rigs); pos = C.mouth_place(J, I) - ip; y, _, loc, p, R = hands[0]; to = lambda x: x @ U2B.T; parts = []
        for q in r.G["parts"]:
            x, n, t = np.asarray(q["xt"]) @ r.B.T, np.asarray(q["nt"]) @ r.B.T, np.asarray(q["t"])
            if q["name"] == "hand_r" or q["name"].startswith(("sleeve_r", "cuff_r")):
                W = None if q["name"] == "hand_r" else r.cloth(q); v = r.skin(loc, p, R, x, W); m = r.skin(loc, p, R, x + 1e-3 * n, W) - v; k = (x[t][:, :, 0] > r.at[0][0] - .12).all(1); parts.append(dict(x=to(v + pos), n=to(m / np.linalg.norm(m, axis=1, keepdims=True)), t=t[k], uv=np.asarray(q["auv"])[k], mat=q["mat"]))
            elif q["group"] == "Head": parts.append(dict(x=to(x), n=to(n), t=t, uv=np.asarray(q["auv"]), mat=q["mat"]))
        for p_ in I["pieces"]: parts.append(dict(x=to(ip + pos + p_["x"] @ iR.T), t=np.asarray(p_["t"])[:, ::-1], uv=np.asarray(p_["uv"])[:, ::-1], mi=p_["mi"], mats=[material(m) for m in p_["mats"]]))
        jobs = [dict(name="face_" + s, parts=parts, at=to(ip + pos + np.array([-.02, -.01, 0])), views=[np.array(a), np.array(b)], span=.34) for s, a, b in (("front", (0, -1., .05), (-.6, -.8, .1)), ("sides", (-1., -.15, .05), (.9, -.45, .05)))]
    gpu = view.card_free() and "cpu" not in kw; f = view.S + "/run/holds_show_%d.pkl" % os.getpid(); os.makedirs(view.S + "/r/holds", exist_ok=True); os.makedirs(view.S + "/run", exist_ok=True); pickle.dump(dict(jobs=jobs, tex=os.environ.get("SUIT_TEX") or HERE + "/../../textures/businessman/game", out=view.S + "/r/holds", res=res, samples=int(kw.get("samples", 24)), gpu=gpu), open(f, "wb"))
    p = subprocess.run(["nice", "-n", view.level(), view.BL, "--background", "--factory-startup", "--threads", "2" if gpu else "3", "--python", HERE + "/holds_show.py", "--", "--inside", f], capture_output=True, text=True); [print(l) for l in (p.stdout + p.stderr).splitlines() if "Error" in l or "Traceback" in l or "holds_show.py" in l]; os.remove(f)
    G = {e["name"]: e for e in J["grips"]}; font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", max(13, res // 27)); small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", max(11, res // 33)); cols = int(kw.get("cols", 3)); top = font.size + small.size + 22; cell = (2 * res + 6, res + top); S = Image.new("RGB", (cols * (cell[0] + 16) + 16, -(-len(jobs) // cols) * (cell[1] + 16) + 16), (16, 17, 19)); alone = kw.get("sheet") is None; dest = HERE + "/cache/holds/pictures/"; os.makedirs(dest, exist_ok=True)
    says = lambda r: "deepest %.1f, largest gap %.1f, thumb clear %.1f mm" % (r["deepest"], max(list(r["gap"].values()) + ([r["palmGap"]] if r["palmGap"] is not None else [])), r["thumbClear"])
    if "face" in kw: S = Image.new("RGB", (4 * res, res)); [S.paste(Image.open(view.S + "/r/holds/%s_%d.png" % (j["name"], k)), ((2 * i + k) * res, 0)) for i, j in enumerate(jobs) for k in (0, 1)]; out = kw.get("sheet", HERE + "/cache/holds/pictures/holds_face.png"); os.makedirs(os.path.dirname(out), exist_ok=True); S.save(out); print(out, S.size); raise SystemExit
    for i, j in enumerate(jobs):
        e = G[j["name"]]; c = Image.new("RGB", cell, (16, 17, 19)); d = ImageDraw.Draw(c); [c.paste(Image.open(view.S + "/r/holds/%s_%d.png" % (j["name"], k)), (k * (res + 6), top)) for k in (0, 1)]; d.text((2, 2), "%s   (item type %s%s)" % (j["name"].replace("_", " "), ", ".join(map(str, e["itemTypeIds"])), ", scale %.2f" % e["itemScale"] if e["itemScale"] != 1 else ""), fill=(255, 226, 160), font=font); d.text((2, font.size + 10), says(e["report"]) + ("   |   left hand: " + says(e["reportLeft"]) if "reportLeft" in e else ""), fill=(190, 194, 200), font=small); w = e["report"].get("wrist"); w and d.text((cell[0] - 4, 4), "wrist %d %s, %d to %s" % (abs(w["back"]), "back" if w["back"] >= 0 else "in", abs(w["toLittleFinger"]), "little finger" if w["toLittleFinger"] >= 0 else "thumb"), fill=(190, 194, 200), font=small, anchor="ra"); alone and c.save(dest + "holds_%s.png" % j["name"]); S.paste(c, (16 + (i % cols) * (cell[0] + 16), 16 + i // cols * (cell[1] + 16)))
    out = kw.get("sheet", dest + "holds.png"); q = float(kw.get("shrink", 1)); S = S.resize((int(S.size[0] * q), int(S.size[1] * q)), Image.LANCZOS); (len(jobs) == len(J["grips"]) or not alone) and S.save(out); print(out, S.size, "graphics card" if gpu else "processor")
else:
    import bpy, math, pickle, numpy as np, rig, card
    from mathutils import Vector
    D = pickle.load(open(sys.argv[-1], "rb")); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; skin = rig.matte(rig.textured(D["tex"])); made = {}
    def item_material(m):
        k = str(sorted(m.items(), key=str))
        if k in made: return made[k]
        q = made[k] = bpy.data.materials.new("item"); q.use_nodes = True; nt = q.node_tree; b = nt.nodes["Principled BSDF"]; L = nt.links.new
        def tex(p, col): n = nt.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(p, check_existing=True); n.image.colorspace_settings.name = "sRGB" if col else "Non-Color"; n.image.alpha_mode = "CHANNEL_PACKED"; return n
        lin = [c ** 2.2 for c in m["color"]]; b.inputs["Base Color"].default_value = (*lin, 1); b.inputs["Metallic"].default_value = min(m["metallic"], .9); b.inputs["Roughness"].default_value = max(1 - m["smooth"], .3)
        if m["base"]: mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1; L(tex(m["base"], True).outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (*lin, 1); L(mx.outputs[2], b.inputs["Base Color"])
        if m["normal"]: nm = nt.nodes.new("ShaderNodeNormalMap"); L(tex(m["normal"], False).outputs[0], nm.inputs["Color"]); L(nm.outputs[0], b.inputs["Normal"])
        if m["metal"]: L(tex(m["metal"], False).outputs[0], b.inputs["Metallic"]); b.inputs["Roughness"].default_value = max(b.inputs["Roughness"].default_value, .42)
        return q
    def mesh(p):
        t = np.asarray(p["t"], np.int32); me = bpy.data.meshes.new("m"); me.vertices.add(len(p["x"])); me.vertices.foreach_set("co", np.asarray(p["x"], np.float32).ravel()); me.loops.add(len(t) * 3); me.loops.foreach_set("vertex_index", t.ravel()); me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.arange(len(t), dtype=np.int32) * 3); me.update(calc_edges=True)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.ascontiguousarray(p["uv"], np.float32).ravel())
        if "mat" in p: me.materials.append(skin[p["mat"] if p["mat"] in skin else "cloth"])
        else: [me.materials.append(item_material(m)) for m in p["mats"]]; me.polygons.foreach_set("material_index", np.minimum(np.asarray(p["mi"], np.int32), len(p["mats"]) - 1))
        me.polygons.foreach_set("use_smooth", np.ones(len(t), bool)); me.update(); o = bpy.data.objects.new("m", me); sc.collection.objects.link(o)
        if "mat" in p: me.normals_split_custom_set_from_vertices(np.asarray(p["n"], np.float32))
        else: o.data.set_sharp_from_angle(angle=math.radians(35))
        o.shadow_terminator_geometry_offset = .6; return o
    def area(loc, at, size, power, col): l = bpy.data.lights.new("a", "AREA"); l.energy = power; l.color = col; l.size = size; o = bpy.data.objects.new("a", l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.075, .080, .088, 1); c = bpy.data.cameras.new("c"); c.lens = 85; c.sensor_width = 36; c.clip_start = .01; cam = bpy.data.objects.new("c", c); sc.collection.objects.link(cam); sc.camera = cam; sc.render.engine = "CYCLES"; cy = sc.cycles; cy.device = "CPU"; D["gpu"] and card.use(sc); cy.samples = D["samples"]; cy.use_denoising = True; cy.denoiser = "OPENIMAGEDENOISE"; cy.denoising_use_gpu = bool(D["gpu"]); cy.max_bounces = 4; sc.view_settings.view_transform = "AgX"; sc.render.resolution_x = sc.render.resolution_y = D["res"]
    for j in D["jobs"]:
        ob = [mesh(p) for p in j["parts"]]; at = Vector(j["at"])
        for k, v in enumerate(j["views"]):
            v = Vector(v).normalized(); dist = j["span"] * c.lens / c.sensor_width; cam.location = at + v * dist; cam.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler(); m = cam.rotation_euler.to_matrix(); r, u = m.col[0], m.col[1]; s = j["span"] / .25; La = [area(at + (v * .9 - r * .9 + u * 1.0) * s, at, .35 * s, 42 * s * s, (1, .95, .88)), area(at + (v * .8 + r * 1.2 + u * .1) * s, at, .6 * s, 15 * s * s, (.80, .89, 1)), area(at + (-v * 1.0 + r * .3 + u * .9) * s, at, .5 * s, 24 * s * s, (.86, .93, 1))]; sc.render.filepath = "%s/%s_%d.png" % (D["out"], j["name"], k); bpy.ops.render.render(write_still=True); [bpy.data.objects.remove(l) for l in La]
        [bpy.data.objects.remove(o) for o in ob]
