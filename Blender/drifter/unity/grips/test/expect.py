"""What the test has to come out with: runs holds_check.py's own seat() and pose() over Drifter_holds.json and writes, as plain
text, the skeleton of Drifter.fbx, the arm in the game's hold clips, the numbers of the item prefabs, and for every grip where item and fingertips are in the
hand's axes.      python expect.py <folder>      also cuts the seating methods out of the game's GrabbableInventoryItem.cs"""
import os, sys, re, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); D = HERE + "/../../.."; sys.path.insert(0, D); out = sys.argv[1]; os.environ.setdefault("OPENBLAS_NUM_THREADS", "2"); sys.dont_write_bytecode = True
import holds_check as C, holds_items as HI, holds_hand as HH
q = lambda R: HH.m2q(R)
def line(f, key, *v): f.write(key + "|" + "|".join(" ".join("%.9g" % x for x in np.ravel(a)) if not isinstance(a, str) else a for a in v) + "\n")
J = json.load(open(C.JSON, encoding="utf-8")); rigs = {s: C.Rig(s, J) for s in ("Right", "Left")}; F = C.bones(C.FBX); k = 1. if abs(F["mixamorig:Hips"][0][1]) < 5 else .01
T = HI.fbx(C.FBX); M = {n[1][0]: n[1][1].split(b"\0")[0].decode() for n in T["Objects"][2] if n[0] == "Model"}; up = {M[c[1][1]]: M[c[1][2]] for c in T["Connections"][2] if c[1][0] == b"OO" and c[1][1] in M and c[1][2] in M}
with open(out + "/expect.txt", "w", encoding="utf-8", newline="\n") as f:
    todo = [n for n in F if n.startswith("mixamorig:")]; done = {"": (np.zeros(3), np.eye(3))}
    while todo:
        for n in list(todo):
            p = up.get(n, ""); p = p if p.startswith("mixamorig:") else ""
            if p not in done: continue
            x, R = F[n][0] * k, F[n][1]; b = J["bones"].get(n[10:]); own = q(done[p][1].T @ R); own = np.array(b["restLocalRotation"]) if b else own          # hands and fingers as the JSON has them
            line(f, "bone", n, p, done[p][1].T @ (x - done[p][0]), own); done[n] = (x, R); todo.remove(n)
    for s in ("Right", "Left"):
        H = HH.Hand(s)
        for pose, clip in HH.CLIPS.items():
            for b, A in zip(("Shoulder", "Arm", "ForeArm", "Hand"), HH.arm(H, clip)): line(f, "arm", str(pose), "mixamorig:" + s + b, q(A @ F["mixamorig:" + s + b][1]))
        r = rigs[s]          # fingertip: the skin point of the last link that lies farthest from its joint
        for i in range(5): b = 3 + 3 * i; v = np.nonzero(r.W[:, b] > .99)[0]; d = r.x[v] - r.at[b]; line(f, "tip", r.names[b], r.rest[b].T @ d[np.argmax((d ** 2).sum(1))])
    m = J["mouthFrame"]; line(f, "mouth", m["faceForwardInHead"], m["faceUpInHead"], m["mouthInFace"])
    for e in J["grips"]:
        src = {"key_small": "key", "harmonica_mouth": "harmonica", "flashlight_lobby": "flashlight"}.get(e["name"], e["name"]); P, docs, root, s = HI.pieces(src); I = HI.item(src, e["itemScale"]); b = I["fields"]; g = int((b.get("gripPointRight") or {}).get("fileID", 0)); at = (HI.v3(docs[g][1]["m_LocalPosition"]), HI.v4(docs[g][1]["m_LocalRotation"])) if g else (np.zeros(3), np.array([0, 0, 0, 1.])); r = rigs["Right"]
        hp, hR, ip, iR = C.seat(e, I, J, r); tips = []
        for rig, loc, on in ((r, e["right"], 1), (rigs["Left"], e["left"], 0)):
            if not loc: continue
            Rs, Ps = rig.pose(loc, np.zeros(3), np.eye(3))
            for i in range(5): n = 3 + 3 * i; v = np.nonzero(rig.W[:, n] > .99)[0]; d = rig.x[v] - rig.at[n]; tips.append(Ps[n] + Rs[n] @ (rig.rest[n].T @ d[np.argmax((d ** 2).sum(1))]))
        box = I["boxes"][0] if I["boxes"] else (np.ones(3), np.zeros(3)); num = lambda key, d: float(b.get(key, d))
        line(f, "item", e["name"], src, [b["_itemTypeId"], b.get("gripStyle", 0)], e["itemMesh"], I["scale"], at[0], at[1], I["offset"], I["wrist"], [num("heldArmViewPitchFollow", 0), num("heldArmViewPitchMaxDegrees", 0), b.get("heldAttachToHandSocket", 1)], I["heldLocalPosition"], np.concatenate(box), [num("lipPress", 0), num("lateralShift", 0)], list((b.get("forearmDirectionInFace") or dict(x=.35, y=-1, z=.15)).values()), str(e["holdPose"]))
        line(f, "want", e["name"], hR.T @ (ip - hp), q(hR.T @ iR), np.array(tips), (e.get("aim") or [0, 0, 1]), (e.get("handAssumed") or [0, 0, 0, 1]), (e["leftHandInItem"]["pos"] + e["leftHandInItem"]["rot"]) if e["leftHandInItem"] else [])
S = open("H:/Unity/Maze Escape/Assets/Scripts/Player/GrabbableInventoryItem.cs", encoding="utf-8-sig").read().replace("\r\n", "\n"); cut = lambda sig, end: S[S.index(sig):S.index(end, S.index(sig)) + len(end)]
body = [cut("    public void ApplyHandSocketHeldPose(Transform", "\n    }\n"), cut("    public void ApplyHandSocketHeldPoseForwardAim(", "\n    }\n"), cut("    public void ApplyHandSocketHeldPoseAim(", "\n    }\n"), cut("    protected void UpdateHeldTransform()", "\n    }\n"), cut("    public Vector3 HeldGripLocalOffset", ";\n"), cut("    public virtual int HeldPoseIndex", "\n    }\n")]
open(out + "/Seat.cs", "w", encoding="utf-8", newline="\n").write("// cut out of Assets/Scripts/Player/GrabbableInventoryItem.cs by expect.py, unchanged\nusing UnityEngine;\npublic partial class GrabbableInventoryItem\n{\n" + "\n".join(body) + "}\n")
print("expected values written:", len(J["grips"]), "grips; joints FBX against hand mesh %.3f mm" % rigs["Right"].off)
