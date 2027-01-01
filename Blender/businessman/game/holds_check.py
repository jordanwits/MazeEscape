"""Round trip for holds.py: takes nothing but Businessman_holds.json, builds his hands from it the way Unity will (bone by bone, local rotation times parent), seats the item the way the game does, and measures again.
    python holds_check.py [name ...] [--fbx=path/to/Businessman.fbx]
Bones: position and rest rotation come from the FBX that Unity imports if it is given or found, so an error in our own axis conversion would show. Skin weights and the resting mesh come from cache/game.pkl"""
import os
for q in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(q, "1")
import sys, json, pickle
import numpy as np
import holds_items as HI
from holds_hand import PKL
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); JSON = HERE + "/../../export/businessman/Businessman_holds.json"; DIG = ("Thumb", "Index", "Middle", "Ring", "Pinky")
FBX = next((a[6:] for a in sys.argv if a.startswith("--fbx=")), None) or next((f for f in (HERE + "/../../export/businessman/Businessman.fbx",) if os.path.exists(f)), None)
def quat(q):
    x, y, z, w = np.array(q, float) / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def bones(path):
    """world place and rest rotation of every bone in Unity's axes: the FBX's own (y up, right-handed), x turned round as Unity's importer does"""
    if path is None:          # not exported yet: the bones as holds.py works them out itself, which checks everything but our axis conversion
        from holds_hand import bone_rest, B2U
        G = pickle.load(open(PKL, "rb")); return {n: (B2U @ np.array(G["heads"][n], float), bone_rest(G["heads"][n], G["tails"][n])) for n in G["names"]}
    T = HI.fbx(path); M = {n[1][0]: n for n in T["Objects"][2] if n[0] == "Model"}; par = {c[1][1]: c[1][2] for c in T["Connections"][2] if c[1][0] == b"OO" and c[1][1] in M and c[1][2] in M}; W = {}
    def deg(r): x, y, z = np.radians(r); c, s = np.cos, np.sin; return np.array([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]]) @ np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]]) @ np.array([[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]])
    def world(i):
        if i not in W:
            p = {q[1][0]: q[1][4:7] for q in (HI.kid(M[i], "Properties70") or (0, 0, []))[2]}; g = lambda k, d: np.array(p.get(k, d), float); A = np.eye(4); A[:3, :3] = deg(g(b"PreRotation", (0, 0, 0))) @ deg(g(b"Lcl Rotation", (0, 0, 0))) @ np.diag(g(b"Lcl Scaling", (1, 1, 1))); A[:3, 3] = g(b"Lcl Translation", (0, 0, 0)); W[i] = (world(par[i]) if i in par else np.eye(4)) @ A
        return W[i]
    o = {}; S = np.diag([-1., 1, 1])
    for i, n in M.items(): A = world(i); o[n[1][1].split(b"\0")[0].decode()] = (S @ A[:3, 3], S @ (A[:3, :3] / np.linalg.norm(A[:3, :3], axis=0)) @ S)
    return o
class Rig:
    def __init__(s, side, J):
        G = pickle.load(open(PKL, "rb")); N = list(G["names"]); p = next(q for q in G["parts"] if q["name"] == "hand_" + side[0].lower()); s.J, s.side = J, side; B = np.array([[-1., 0, 0], [0, 0, 1], [0, -1, 0]]); s.names = ["mixamorig:%sHand" % side] + ["mixamorig:" + q for q in J["boneOrder" if side == "Right" else "boneOrderLeft"]]; F = bones(FBX)
        k = 1. if abs(F[s.names[0]][0][1]) < 5 else .01; s.at = np.array([F[n][0] * k for n in s.names]); s.rest = np.array([F[n][1] for n in s.names]); s.elbow, s.fore = F["mixamorig:%sForeArm" % side][0] * k, F["mixamorig:%sForeArm" % side][1]; own = np.array([B @ np.array(G["heads"][n]) for n in s.names]); s.off = float(np.linalg.norm(own - s.at, axis=1).max()) * 1e3; s.x = np.asarray(p["xt"]) @ B.T; s.t = np.asarray(p["t"])[:, ::-1]; W = np.asarray(p["W"], float); s.W = np.c_[W[:, [N.index(n) for n in s.names]], np.zeros(len(W))]; s.W[:, 16] = 1 - s.W[:, :16].sum(1); s.lab = np.where(s.W[:, 16] > .5, 16, s.W[:, :16].argmax(1)); s.up = [None] + [0 if (i - 1) % 3 == 0 else i - 1 for i in range(1, 16)]; s.sleeve = [q for q in G["parts"] if q["group"] == "Arms" and "hand_" not in q["name"]]; s.G, s.N, s.B = G, N, B
        s.restoff = max(np.degrees(np.arccos(np.clip((np.trace(quat(J["bones"][n.split(":")[1]]["restLocalRotation"]).T @ s.rest[s.up[i]].T @ s.rest[i]) - 1) / 2, -1, 1))) for i, n in enumerate(s.names) if i); q = quat(J["bones"][side + "Hand"]["restLocalRotation"]).T @ s.fore.T @ s.rest[0]; s.restoff = max(s.restoff, np.degrees(np.arccos(np.clip((np.trace(q) - 1) / 2, -1, 1))))
    def pose(s, local, pos, rot):
        """world matrices of hand and finger bones when the hand bone stands at pos, rot"""
        R, P = [rot], [np.array(pos, float)]
        for i in range(1, 16): u = s.up[i]; P.append(P[u] + R[u] @ (s.rest[u].T @ (s.at[i] - s.at[u]))); R.append(R[u] @ quat(local[i - 1]))
        return R, P
    def forearm(s, e, rot):
        """the forearm behind a hand that stands at rot: as the clip should leave it (armEstimate), with half of the roll between it and the hand passed on, as the component does. None where no clip says how the arm stands"""
        A = s.J["armEstimate"].get(str(e["holdPose"])); A = A and (A if s.side == "Right" else {"RightForeArm": A.get("LeftForeArm")})
        if not A or not A["RightForeArm"] or e["name"] == "harmonica_mouth": return None
        r = next(q for q in (e["handInPlayer"], e.get("handAssumed"), A.get("RightHand")) if q) if s.side == "Right" else None; M = (rot @ quat(r).T if s.side == "Right" else s.player) @ quat(A["RightForeArm"]) @ s.fore.T
        if s.side == "Right": s.other and setattr(s.other, "player", rot @ quat(r).T)          # the scene's axes seen from the player's, for the left arm
        a = (s.at[0] - s.elbow) / np.linalg.norm(s.at[0] - s.elbow); T = M.T @ rot @ s.rest[0].T; f = T @ a; c = np.cross(a, f); h = np.linalg.norm(c); K = lambda u, w: np.eye(3) + np.sin(w) * np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]]) + (1 - np.cos(w)) * (np.outer(u, u) - np.eye(3)); S = K(c / h, np.arctan2(h, a @ f)) if h > 1e-9 else np.eye(3); w = S.T @ T; r = np.array([w[2, 1] - w[1, 2], w[0, 2] - w[2, 0], w[1, 0] - w[0, 1]]); return M @ K(a, np.arctan2(r @ a, np.trace(w) - 1) / 2)
    other = None
    def skin(s, local, pos, rot, x=None, W=None, fore=None):
        """linear blend skinning as Unity does it; what hangs on the forearm follows the hand stiffly, or stands as fore says (turn away from the T-pose)"""
        R, P = s.pose(local, pos, rot); R, P = R + [R[0] if fore is None else fore @ s.rest[0]], P + [P[0]]; x = s.x if x is None else x; W = s.W if W is None else W; y = 0
        for i in range(17): b = i if i < 16 else 0; M = R[i] @ s.rest[b].T; y = y + W[:, i:i + 1] * ((x - s.at[b]) @ M.T + P[i])
        return y
    def cloth(s, q): W = np.asarray(q["W"], float); w = np.c_[W[:, [s.N.index(n) for n in s.names]], np.zeros(len(W))]; w[:, 16] = 1 - w[:, :16].sum(1); return w
def seat(e, I, J, rig):
    """hand pose and item pose in the player's axes, by the game's own steps (GrabbableInventoryItem, HeldItemHandSocketFollow)"""
    at = np.array([.25, 1.05, .35]); own = I["gripR"].T @ HI.euler(I["offset"]); root = np.eye(3); sock = np.array(e["socketPos"]) if e["socketPos"] else None
    if e["name"] == "starball": h = e["rightHandInItem"]; return np.array(h["pos"]), quat(h["rot"]), np.zeros(3), np.eye(3)
    if e["name"] == "harmonica_mouth":
        f = I["fields"]; play = root @ HI.euler((0, -90, 0)); along = play @ [0, 0, -1.]; fd = f.get("forearmDirectionInFace"); fa = play @ HI.euler((0, 90, 0)) @ (np.array([fd[k] for k in "xyz"], float) if fd else np.array([.35, -1, .15])); fp = fa - along * (fa @ along); u = lambda v: v / np.linalg.norm(v); loc = lambda n: rig.rest[0].T @ (rig.at[n] - rig.at[0]); tun = u(loc(4) - loc(13)); fh = -loc(7); fh = u(fh - tun * (fh @ tun)); R = HI.look(along, u(fp)) @ HI.look(tun, fh).T; item = play
    elif e["handInPlayer"] or e.get("handAssumed"):
        want = root @ quat(e["handInPlayer"] or e["handAssumed"]); W = root @ HI.euler(e["wristOffsetEuler"]) @ root.T; R = W @ (W.T @ want)          # what the component writes, then what the follower adds
        aim = np.eye(3) if e["name"] in ("flashlight", "flaregun") else HI.look(np.array(e["aim"]) if e.get("aim") else np.array([.08, -.12, 1])); item = root @ aim @ own
    else: R = HI.euler((20, -30, 10)); item = R @ quat(e["socketRot"]) @ own          # sword and crowbar: any turn of the hand, the item goes with it
    return at, R, at + R @ sock - item @ I["grip"], item
def scene(e, J, rigs):
    """hands (vertices, rig, local rotations, pose of the hand bone) and the item's pose"""
    src = {"key_small": "key", "harmonica_mouth": "harmonica", "flashlight_lobby": "flashlight"}.get(e["name"], e["name"]); I = HI.item(src, e["itemScale"]); r = rigs["Right"]; hp, hR, ip, iR = seat(e, I, J, r); out = [(r.skin(e["right"], hp, hR), r, e["right"], hp, hR)]
    if e["left"]: l = rigs["Left"]; h = e["leftHandInItem"]; p, R = ip + iR @ np.array(h["pos"]), iR @ quat(h["rot"]); out.append((l.skin(e["left"], p, R), l, e["left"], p, R))
    return I, ip, iR, out
def sleeve_gap(e, I, ip, iR, hands):
    """how near the item comes to each arm's sleeve, mm, minus = inside it"""
    from holds_measure import Surface, winding
    x = I["x"] @ iR.T + ip; S = Surface(x, I["t"], .004); o = []
    for y, rig, loc, p, R in hands:
        F = rig.forearm(e, R)
        if F is None: o.append(None); continue
        v = np.concatenate([rig.skin(loc, p, R, np.asarray(q["xt"]) @ rig.B.T, rig.cloth(q), F)[(np.asarray(q["xt"])[:, 0] * (-1 if rig.side == "Right" else 1) > .5)] for q in rig.sleeve]); d = S.near(v)[0]; k = np.nonzero(d < .04)[0]; k = k[winding(x, I["t"], v[k]) > .5] if len(k) and len(I["t"]) < 60000 else k[:0]; o.append(round(-1e3 * float(d[k].max()) if len(k) else 1e3 * float(d.min())))
    return o
def mouth_place(J, I):
    """where the root of the harmonica stands while it is played, T-pose, Unity's axes (HarmonicaItem.TryGetPlayPose)"""
    f = I["fields"]; size, mid = I["boxes"][0]; q = bones(FBX)["mixamorig:Head"][0]; return q * (1. if abs(q[1]) < 5 else .01) + np.array(J["mouthFrame"]["mouthInFace"]) + (float(f["lateralShift"]), 0, size[0] / 2 - mid[0] - float(f["lipPress"]))
def at_mouth(e, J, rig):
    """the harmonica on his lips (HarmonicaItem.TryGetPlayPose): how near hand and harmonica come to his head, mm, negative = inside; how far the wrist is from the shoulder and how long the arm is, m"""
    from holds_measure import Surface
    I, ip, iR, h = scene(e, J, dict(Right=rig)); F = bones(FBX); k = 1. if abs(F["mixamorig:Head"][0][1]) < 5 else .01; at = lambda n: F["mixamorig:" + n][0] * k; pos = mouth_place(J, I) - ip; o = []
    p = next(q for q in rig.G["parts"] if q["name"] == "head"); S = Surface(np.asarray(p["xt"]) @ rig.B.T, np.asarray(p["t"])[:, ::-1], .002)
    for q in (h[0][0][rig.lab < 16], Surface(I["x"] @ iR.T + ip, I["t"], .0015).p): q = q + pos; d, w, j = S.near(q); s = ((q - w) * S.n[j]).sum(1); o.append(1e3 * float(np.where((s < 0) & (d < .02), -d, d).min()))
    return (*o, float(np.linalg.norm(h[0][3] + pos - at("RightArm"))), float(np.linalg.norm(at("RightArm") - at("RightForeArm")) + np.linalg.norm(at("RightForeArm") - at("RightHand"))))
def pads_of(rig):          # the same corners as in the solver; which corners they are does not depend on the grip
    from holds_hand import Hand, FINGERS
    from holds_solve import Grip
    H = Hand(rig.side); g = Grip(H, (np.zeros(3), 1., np.zeros((2, 2, 2))), None); return H, g, dict(g.pads)
if __name__ == "__main__":
    from holds_measure import measure
    J = json.load(open(JSON, encoding="utf-8")); rigs = {s: Rig(s, J) for s in ("Right", "Left")}; rigs["Right"].other = rigs["Left"]; want = [a for a in sys.argv[1:] if not a.startswith("--")]; bad = 0
    print("bones from", FBX); [print("  %s: joints against the hand mesh's own %.3f mm, rest rotations against the JSON %.4f degrees" % (s, r.off, r.restoff)) for s, r in rigs.items()]; K = {s: pads_of(r) for s, r in rigs.items()}; h = bones(FBX)["mixamorig:Head"][1]; f = J["mouthFrame"]; print("  head: ahead %s, up %s (should be 0 0 1 and 0 1 0)" % tuple(np.round(h @ np.array(f[k]), 4) + 0. for k in ("faceForwardInHead", "faceUpInHead")))
    for e in J["grips"]:
        if want and e["name"] not in want: continue
        I, ip, iR, hands = scene(e, J, rigs)
        near = sleeve_gap(e, I, ip, iR, hands)
        for k, (y, rig, *_) in enumerate(hands):
            rep = e["report"] if k == 0 else e.get("reportLeft"); H, g, own = K[rig.side]; g.pads = dict(own); e.get("indexEdge") is not None and k == 0 and g.sideways(e["indexEdge"]); q = (y - ip) @ iR; x, t = I["x"], I["t"]
            if e["name"] == "flaregun" and k: b = (hands[0][0] - ip) @ iR; x, t = np.r_[x, b], np.r_[t, hands[0][1].t + len(x)]
            F = rig.forearm(e, R := hands[k][4]); bent = ""
            if F is not None: from holds_measure import Surface, signed; z = (rig.skin(hands[k][2], hands[k][3], R, fore=F) - ip) @ iR; z = z[rig.lab < 16]; d_ = signed(Surface(x, t, .0015), x, t, z)[0]; j_ = d_.argmin(); bent = " | wrist bent as in the clip: deepest %.2f (%s)" % (max(0., -1e3 * d_[j_]), "hand" if rig.lab[rig.lab < 16][j_] == 0 else DIG[(rig.lab[rig.lab < 16][j_] - 1) // 3])          # his cuff band lets the heel of the hand follow the forearm a little
            gold = next((c for c in rig.sleeve if c["name"] == "ring"), None) if rig.side == "Left" else None          # his wedding ring against the item
            if gold is not None: from holds_measure import Surface, signed; c = (rig.skin(hands[k][2], hands[k][3], R, np.asarray(gold["xt"]) @ rig.B.T, rig.cloth(gold)) - ip) @ iR; c = np.r_[c, c[np.asarray(gold["t"])].mean(1)]; bent += " | wedding ring %.1f mm from it" % (1e3 * signed(Surface(x, t, .0015), x, t, c)[0].min())
            m = measure(q, rig.t, rig.lab, {f: g.pads[(f, 2)] for f in DIG}, g.palm, x, t, e.get("fist", False) or k == 1, g.core, (x, HI.without(I, e["loose"])["t"]) if e.get("loose") else None)
            if rep is None: print("%-16s left  deepest %.2f, gaps %s, palm %.2f, thumb clear %.1f" % (e["name"], m["deepest_mm"], {f: round(v, 2) for f, v in m["gap_mm"].items()}, m["palm_gap_mm"], m["thumb_clear_mm"])); continue
            d = dict(deepest=m["deepest_mm"] - rep["deepest"], thumbClear=m["thumb_clear_mm"] - rep["thumbClear"], fingersThroughHand=m["fingers_through_hand_mm"] - rep["fingersThroughHand"], itemInHand=m["item_in_hand_mm"] - rep["itemInHand"], **{"gap " + f: m["gap_mm"][f] - v for f, v in rep["gap"].items()}, **{"pad " + f: m["pad_gap_mm"][f] - v for f, v in rep["pads"].items()}); d.update({} if rep["palmGap"] is None else dict(palm=m["palm_gap_mm"] - rep["palmGap"], hollow=m["hollow_mm"] - rep["palmHollow"])); top = max(d, key=lambda k: abs(d[k])); w = abs(d[top]); bad += w > (.051 if top != "hollow" else .11)
            print("%-16s %-5s deepest %.2f (JSON %.2f), thumb clear %.1f (%.1f), worst gap %.2f, hollow %s, opposition %s (%s), item to sleeve %s | largest difference to the JSON %.3f mm (%s)%s" % (e["name"], rig.side, m["deepest_mm"], rep["deepest"], m["thumb_clear_mm"], rep["thumbClear"], max(m["gap_mm"][f] for f in rep["gap"]), rep["palmHollow"], m["opposition_deg"] and round(m["opposition_deg"]), rep["opposition"], near[k], w, top, bent + ("" if w <= (.051 if top != "hollow" else .11) else "  <-- DIFFERENT")))
    for e in J["grips"]:
        if e["name"] == "harmonica_mouth" and (not want or e["name"] in want): print("at the mouth: hand %.1f mm from his face, harmonica %.1f mm (it is meant to press into the lips a little), wrist %.2f m from the shoulder, arm %.2f m" % at_mouth(e, J, rigs["Right"]))
    print("round trip:", "all the same" if not bad else "%d hands differ" % bad)
