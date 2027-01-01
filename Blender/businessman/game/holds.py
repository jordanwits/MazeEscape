"""The holds of the businessman: for every item of the game how his hand closes round it. Solves on the real item meshes, with his real hand (SUIT_PKL, else cache/game.pkl, else cache/game_hands.pkl) and the game's own seat maths, and writes ../../export/businessman/Businessman_holds.json.
    python holds.py                      every grip whose hand or recipe has changed
    python holds.py flashlight key       only these, solved again; the others stay as they are
    python holds.py flaregun --alone     without the grips that are solved on top of it (the left hand on the gun, 3 minutes)
    python holds.py --all                everything again
    python holds.py --json               only writes the file again out of what is solved
holds_check.py rebuilds the hands from that file alone and measures them again, holds_show.py makes the pictures.
If holds_sampled.json is there (hand turns read in the editor, see MEASURED below), the grips are solved closer to his real arm.
Starts come from the Drifter's solved grips (cache/holds/his, copied from his cache): the same bones with nearly the same flesh, so they fit at once (Grip.ramp). On his left ring finger sits the wedding ring: the left hand on the gun and the mirrored hand on the StarBall keep it out of the item (gold).
holds_sheet.py makes a quick sheet without Blender, holds_grips.py hands flashlight and crowbar to the picture poses (cache/grips.pkl). After the export: python holds_check.py "--fbx=H:/Unity/Maze Escape/Blender/export/businessman/Businessman.fbx"
Files: holds_items.py (item meshes, grip points, aims), holds_hand.py (hand, bones, the arm in the clips), holds_solve.py (the solver), cache/holds (distance fields, solved grips)"""
import os
for q in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(q, "1")          # small matrices: more threads only get in each other's way
import sys, json, pickle, hashlib, time
import numpy as np
import holds_items as HI, holds_look as L
from holds_hand import *
from holds_solve import Grip, V0, D2R
X, Y, Z = np.eye(3); OUT = HERE + "/../../export/businessman/Businessman_holds.json"; DONE = HERE + "/cache/holds/"; ALL = lambda a, b, c: {f: (a, b, c) for f in FINGERS}
FIST = dict(touch=dict(ALL(.4, .7, 1.), Thumb=(0, .6, 1.5)), palm=1., fist=1, turn=0.); mm = lambda *v: np.array(v) * 1e-3
DEEP = dict(core=1.2, hollow=0., start=("deep", "thin"), bend=(76, 94, 48), bendw=.004)          # a bar that fits: right down in the palm, the first joints of the fingers bent far, instead of hanging in the fingers with a hollow behind it
START = dict(deep=np.array([(72, 96, 50), (80, 98, 54), (84, 98, 52), (82, 96, 46)], float), thin=np.array([(40, 68, 45), (56, 70, 50), (63, 74, 48), (57, 76, 44)], float), wide=np.array([(36, 56, 20), (50, 48, 32), (54, 46, 28), (47, 48, 20)], float))
THICK = ((-.5, .8), (.5, 1.9), (1.2, 2.9))          # where the thumb's joints and tip may stand round a thick thing: further back than round a bar
RIM = -.2          # where on the ring he holds it: radians from its right side towards his. There it runs ahead and a little to the left, so the wrist can stay nearly straight
# item = which mesh, pose = the game's hold clip, line = the bar the fist closes round (a point, the direction the thumb's side looks; item axes, mm), at = how far along it the middle of the fist sits (mm)
SPEC = {
 "flashlight": dict(FIST, item="flashlight", pose=1, line=(mm(0, 0, 0), Y), at=-24, thumbon=mm(0, 18, 27.7), wrap=0),
 "glowstick": dict(FIST, item="glowstick", pose=1, line=(mm(0, 0, 0), Y), at=-6, palm=2., tilt=.15, clear=.006, **DEEP),
 "key": dict(FIST, item="key", pose=1, line=(mm(2.6, -.4, 10), unit((-23.8, -3.3, -180))), at=40, tilt=.65, roll=-20, **DEEP),
 "key_small": dict(FIST, item="key", scale=.84974, pose=1, line=(mm(2.2, -.3, 8.5), unit((-23.8, -3.3, -180))), at=36, clear=.004, tilt=.6, roll=-20, **DEEP),
 "jailorkey": dict(FIST, item="jailorkey", pose=1, line=(mm(0, 0, 0), -Z), at=32, palm=2.5, tilt=.65, roll=15, **DEEP),
 "clownkey": dict(FIST, item="clownkey", pose=1, line=(mm(0, 0, 0), -Z), at=4, palm=2., tilt=.6, roll=20, near=.03, thinw=3., **DEEP),
 "bandage": dict(FIST, item="bandage", pose=4, line=(mm(0, 0, 0), Z), at=-6, beside=.6, past=-.002, near=.15, window=THICK),
 "energydrink": dict(FIST, item="energydrink", pose=4, line=(mm(0, 0, 0), Z), at=-12, beside=1.),
 "flareammo": dict(FIST, item="flareammo", pose=1, line=(mm(0, 0, 0), X), at=42, palm=2.5, tilt=.6, **DEEP),
 "sword": dict(FIST, item="sword", pose=7, line=(mm(0, 0, 0), Y), at=-6, palm=2., near=.3, clear=.004, **DEEP),
 "crowbar": dict(FIST, item="crowbar", pose=7, line=(mm(0, 0, 0), Y), at=0, palm=2., near=.3, clear=.005, **DEEP),
 "flashbang": dict(FIST, item="flashbang", pose=1, line=(mm(0, 0, 0), Y), at=43, palm=2., thinw=3., window=THICK),
 "decoy": dict(FIST, item="decoy", pose=1, line=(mm(0, 0, 0), Y), at=3, slide=.3, beside=.6, past=-.004, palm=2., under=dict(Index=47), loose=((10, 60, 25), (42, 96, 46)), window=THICK),
 "ring": dict(FIST, item="ring", pose=1, line=(mm(138.7 * np.cos(RIM), -138.7 * np.sin(RIM), 0), np.array([np.sin(RIM), np.cos(RIM), 0])), at=0, palm=2., tilt=.6, **DEEP),
}
LOBBY = np.array([.04, -.12, 1])          # LobbyCharacterPreview.BeamRestDirection (-.04, -.12, -1) in the world, seen from the figure that faces the camera (turned by 180 degrees)
MEASURED = HERE + "/holds_sampled.json"          # hand turns read in the editor, once there are any: {"1": [x, y, z, w]} = hold pose: turn of the RightHand bone in the player's axes, wrist offset not in it. "lobby" likewise for the menu figure
def clip_turns(s, H, I):
    """how the item would sit in the hand if the hand stood exactly as the clip has it: its turn in B hand axes, and the arm. Items whose wrist the game turns (heldWristEulerOffset) get that turn too"""
    D = arm(H, CLIPS[s["pose"]]); q = json.load(open(MEASURED)).get("lobby" if s.get("lobby") else str(s["pose"])) if os.path.exists(MEASURED) else None; D[3] = D[3] if q is None else HI.q2m(q) @ H.rest[0].T; W = HI.euler(I["wrist"]); R = HI.rotation(I) if not s.get("lobby") else HI.look(LOBBY) @ I["gripR"].T @ HI.euler(I["offset"]); D = [W @ q if k == 3 else q for k, q in enumerate(D)]
    if R is None:          # sword and crowbar follow the hand: the edge looks as it does in the Survivalist's fist (his item turn, brought over by the T-pose)
        q = np.array([[.97, .21, -.12], [-.10, -.12, -.99], [-.22, .97, -.09]]); u, _, v = np.linalg.svd(q); return U2B @ u @ v, D, None
    return U2B @ D[3].T @ R, D, R
def wrist(H, D3, D2):
    """how the hand stands on the forearm, degrees: bent back (+) or towards the palm (-), sideways to the little finger (+) or to the thumb (-), and rolled about the arm. D3, D2 = turns of hand and forearm away from the T-pose"""
    M = D2.T @ D3; a = B2U @ unit(-H.fore); f = M @ a; S = towards(a, f); w = np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]]); w = w / max(np.linalg.norm(w), 1e-9) * angle(S); R = S.T @ M; r = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); return float(w[2]), float(w[1]), float(np.sign(r @ a) * angle(R))
WRIST = dict(back=(28, .3), palm=(15, .3), little=(32, .5), thumb=(16, .5))          # what a wrist does without strain, and what every degree beyond costs. The game's own one-hand clip already bends him by 40 to the little finger's side
def strain(H, D3, D2): b, l, _ = wrist(H, D3, D2); return [w * max(q - a, 0) for (a, w), q in zip((WRIST[k] for k in ("back", "palm", "little", "thumb")), (b, -b, l, -l))]
CUFF = 6.          # mm the item should stay out of the cuff
def off_sleeve(H, I, mid, D, R):
    """a cost that keeps the item's far end (the ring of a key) out of his cuff. The sleeve stands as the clip has the forearm, with half of the hand's roll passed on to it, as the component does; his shirt cuff ends at the wrist joint, the jacket sleeve 12 mm before it; they are skinned like the garment (wrist.py). They are wide and end in the open: only what lies behind the plane of its edge can be inside it"""
    from scipy.spatial import cKDTree
    P, rim, c = [], [], 0
    for q in H.sleeve:
        x = np.asarray(q["xt"], float) - H.wrist; t = np.asarray(q["t"]); e, m = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0, return_counts=True); e = np.unique(e[m == 1]); e = e[(H.k * x[e, 0] > -.03) & (H.k * x[e, 0] < .03)] if q["name"].startswith("cuff") else e[:0]; k = np.nonzero((H.k * x[:, 0] < .08) & (np.linalg.norm(x, axis=1) < .3))[0]; rim += [c + np.searchsorted(k, e)]; c += len(k); P.append((x[k], np.asarray(q["nt"], float)[k], np.asarray(q["W"], float)[k][:, [H.names.index(b) for b in H.bones]].sum(1)))
    x, n, h = (np.concatenate(q) for q in zip(*P)); rim = np.concatenate(rim); x, n, h = x @ B2U.T, n @ B2U.T, h[:, None]; p = HI.Surface(I["x"], I["t"], .004).p; p = p[np.linalg.norm(p - mid, axis=1) < .26]; _, i = np.unique(np.floor(p / .005).astype(int), axis=0, return_index=True); p = p[i]; a = B2U @ unit(-H.fore)
    def f(g, q):
        D3 = D[3] if R is None else R @ (B2U @ q["Rb"]).T; F = D[2] @ rotvec(a * np.radians(wrist(H, D3, D[2])[2]) / 2); M = (D3.T @ F).T; X, N = h * x + (1 - h) * (x @ M), h * n + (1 - h) * (n @ M); z = (p @ q["Rb"].T + q["pb"]) @ B2U.T; d, i = cKDTree(X).query(z, distance_upper_bound=.05); k = d < .05          # in the hand's axes
        if not k.any(): return [0.] * 5
        o = X[rim].mean(0); w = np.linalg.svd(X[rim] - o, full_matrices=False)[2][2]; w = w * np.sign(w @ a); e = 1e3 * d[k] * np.where((((z[k] - X[i[k]]) * N[i[k]]).sum(1) < 0) & ((z[k] - o) @ w < 0), -1, 1); return .5 * np.r_[np.sort(np.maximum(CUFF - e, 0))[::-1], [0.] * 5][:5]
    return f
def bend(H, D3, fore): return float(np.degrees(np.arccos(np.clip(unit(D3 @ B2U @ H.h[7]) @ fore, -1, 1))))
def problem(name):
    s = SPEC[name]; H = Hand(s.get("side", "Right")); I = HI.item(s["item"], s.get("scale", 1.)); c0, ax = s["line"]; at = s["at"] * 1e-3; mid = c0 + ax * at; F = HI.field(I, mid - .11, mid + .11, .0015); g = Grip(H, F, (c0, ax)); g.held = HI.field(HI.without(I, s["loose"]), mid - .11, mid + .11, .0015) if "loose" in s else None; g.thin(I, mid, .11); RC, D, R = clip_turns(s, H, I); fore = D[2] @ B2U @ unit(-H.fore); o = dict({k: v for k, v in s.items() if k not in ("item", "pose", "line", "scale", "side", "loose")}, at=at); o["rot0"] = U2B @ rotvec(np.radians(s.get("roll", 0.)) * unit(q := np.array([np.sin(s.get("tilt", .4)), 0, np.cos(s.get("tilt", .4))]))) @ towards(B2U @ RC @ ax, q) @ B2U @ RC          # tilt: how far the bar leans from straight across the hand towards the fingertips on the thumb's side (radians); roll: the item turned about the bar in the hand (degrees)
    def off(g_, q):          # stay close to the clip's hand, and do not bend the wrist further than one likes to
        M = q["Rb"] @ RC.T; w = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]); r = list(s.get("near", .06) * w / max(np.linalg.norm(w), 1e-9) * angle(M)); return r + (list(s.get("strain", 1.) * np.array(strain(H, R @ (B2U @ q["Rb"]).T, D[2]))) if R is not None else [])
    def place(g_, q):          # thumbon: the thumb's pad belongs on this point (a switch); under: these fingertips stay below that height (a pull ring)
        own = lambda f: 1e3 * ((q["y"][g_.pads[(f, 2)]].mean(0) - q["pb"]) @ q["Rb"]); r = list(.7 * (own("Thumb") - 1e3 * s["thumbon"])) if "thumbon" in s else []; return r + [.6 * max(own(f) @ ax - z, 0) for f, z in s.get("under", {}).items()]
    o["extra"] = [off, place] + ([] if s.get("lobby") else [off_sleeve(H, I, mid, D, R)])
    if s.get("lobby"): o["rot0"] = RC          # nothing turns his hand there, so the torch lies in it as the aim has it
    return s, H, I, g, o, dict(RC=RC, D=D, R=R, fore=fore)
def his(name, g, o):
    """the Drifter's solved grip as a start: the same bones and nearly the same flesh (ramp)"""
    q = pickle.load(open(DONE + "his/grip_%s.pkl" % name, "rb")); M = q["Rb"] @ o["rot0"].T; w = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]); w = np.zeros(3) if SPEC[name].get("lobby") or SPEC[name].get("mouth") else w / max(np.linalg.norm(w), 1e-9) * np.radians(angle(M)); v = np.r_[w, 10 * q["pb"], q["p"]]; v[6:22] /= 10; return v
def fist(name):
    s, H, I, g, o, K = problem(name); R0 = o["rot0"]; c0, ax = g.line; best = []; free = np.arange(3 if s.get("lobby") else 0, 27)
    best.append(g.ramp(o, his(name, g, o), free)); print("   from the Drifter's", round(best[-1][1], 1))
    if best[0][1] < s.get("enough", 45): return finish(name, s, H, I, g, o, K, *g.polish(o, *best[0], free, s.get("tries", 3)))          # good enough to go on from; otherwise the starts he was solved from as well
    c = R0 @ (c0 + ax * o["at"]); pb = np.array([g.mid[0] - H.k * .013, g.mid[1], 0]) - c; pb[2] = -(R0 @ c0)[2]; pb = g.seat(R0, pb); p = np.zeros(21); p[16:] = V0
    for q in ([g.close(R0, pb, p)[:16].reshape(4, 4)[:, :3]] if s.get("close", 1) else []) + [START[k] for k in s.get("start", ("thin", "wide"))]:          # several starts: a finger that begins too curled gets stuck under the bar
        p[:16].reshape(4, 4)[:, :3] = q; v = np.r_[0, 0, 0, pb * 10, p]; v[6:22] /= 10; T = []
        for dd in np.array([[0, 0, 0, 0, 0], [0, 0, -.3, .2, .2]]): w = v.copy(); w[22:] += dd; T.append(g.solve(o, w, np.arange(22, 27), 10))
        best.append(g.solve(o, min(T, key=lambda b: b[1])[0], free, 14)); "--say" in sys.argv and print("   start", np.round(q).astype(int).tolist(), round(best[-1][1], 1))
    best.sort(key=lambda b: b[1]); v, c = min([g.solve(o, b[0], free, 40) for b in best[:2]], key=lambda b: b[1]); v, c = g.polish(o, v, c, free); return finish(name, s, H, I, g, o, K, v, c)
def finish(name, s, H, I, g, o, K, v, c):
    _, q = g.cost(v, o, True); r = dict(name=name, side=H.side, p=q["p"], Rb=q["Rb"], pb=q["pb"], cost=c, v=v, mark=H.mark, recipe=recipe(name), gaps={"%s%s" % (k if isinstance(k, str) else k[0][0], "" if isinstance(k, str) else k[1] + 1): float(round(x, 1)) for k, x in q["g"].items()}); D3 = None if K["R"] is None else K["R"] @ (B2U @ q["Rb"]).T; r["hand"] = D3; r["off_clip"] = angle(q["Rb"] @ K["RC"].T); r["wrist"] = None if D3 is None else bend(H, D3, K["fore"]); r["wrist_clip"] = bend(H, K["D"][3], K["fore"]); r["stands"] = wrist(H, K["D"][3] if D3 is None else D3, K["D"][2]); r["stands_clip"] = wrist(H, K["D"][3], K["D"][2]); r["deep"] = float(q["d"].min()); return r
def recipe(name): q = json.load(open(MEASURED)) if os.path.exists(MEASURED) else {}; m = q.get("lobby" if SPEC[name].get("lobby") else str(SPEC[name]["pose"])); return hashlib.md5((repr(sorted((k, str(v)) for k, v in SPEC[name].items() if k != "solver")) + (repr(m) if m else "")).encode()).hexdigest()[:10]
def stale(name):
    """solved for another hand, by another recipe, or (the supporting hand) on another right hand"""
    q = load(name)
    if not q or q["mark"] != Hand(q["side"]).mark or q["recipe"] != recipe(name): return True
    b = load(q["on"]) if q.get("on") else None; return b is not None and q["base"] != (b["v"].tobytes(), b["mark"])
# ---------- grips that are no fist
def gold(H):
    """a cost that keeps his wedding ring out of the item: it stands a millimetre out of the finger"""
    def f(g, q): return 3. * np.maximum(.1 - 1e3 * g.d(H.ring(q["A"], q["t"]), q["Rb"], q["pb"]), 0)
    return f
def begin(name, line=None, box=.11, h=.0015, at=None):
    """like problem(), for grips without a bar"""
    s = SPEC[name]; H = Hand(s.get("side", "Right")); I = HI.item(s["item"], s.get("scale", 1.)); mid = np.array(at if at is not None else s["hold"], float); F = HI.field(I, mid - box, mid + box, h); g = Grip(H, F, None); g.thin(I, mid, box); RC, D, R = clip_turns(s, H, I); fore = D[2] @ B2U @ unit(-H.fore); o = dict({k: v for k, v in s.items() if k not in ("item", "pose", "scale", "side", "solver", "hold")}, rot0=RC, extra=[]); K = dict(RC=RC, D=D, R=R, fore=fore); return s, H, I, g, o, K
def wristy(H, K, near=.06):
    def f(g, q): M = q["Rb"] @ K["RC"].T; w = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]); return list(near * w / max(np.linalg.norm(w), 1e-9) * angle(M)) + strain(H, K["R"] @ (B2U @ q["Rb"]).T, K["D"][2])
    return f
def pads_meet(g, p0, thick, fingers=("Index",)):
    """closes thumb and fingertips on each other with 'thick' between them, no item yet: (hand numbers, middle, direction from the fingers to the thumb)"""
    from scipy.optimize import least_squares
    H = g.H; I_ = [FINGERS.index(f) for f in fingers]; use = [4 * i + j for i in I_ for j in range(3)] + list(range(16, 21)); sc = np.array([10.] * (3 * len(I_)) + [.3] * 5)
    def at(p):
        A, t, J = H.chain(H.turns(p)); c = lambda f: H.x[g.pads[(f, 2)]].mean(0) @ A[3 + 3 * DIGITS.index(f)].T + t[3 + 3 * DIGITS.index(f)]; return c("Thumb"), np.mean([c(f) for f in fingers], 0), A[3] @ H.pad, unit(sum(A[3 + 3 * DIGITS.index(f)] @ (g.look1 if f == "Index" else g.look) for f in fingers))
    def cost(u): p = p0.copy(); p[use] += u * sc; a, b, n, m = at(p); d = a - b; L_ = np.linalg.norm(d); return np.r_[1e3 * (L_ - thick), 12 * (n + d / L_), 12 * (m - d / L_), 1.2 * u[:-5], 2 * u[-5:]]
    u = least_squares(cost, np.zeros(len(use)), diff_step=1e-3).x; p = p0.copy(); p[use] += u * sc; a, b, n, m = at(p); return p, (a + b) / 2, unit(a - b)
def pinch(name):
    """a flat thing between the pad of the thumb and the pads of index and middle finger; ring and little finger curl loosely"""
    s, H, I, g, o, K = begin(name, box=.13, h=.0013); c = s["hold"]; best = []
    for twist in s["twists"]:
        g.sideways(twist); p0 = np.r_[50, 56, 30, 0, 56, 60, 34, 0, 60, 62, 36, 0, 62, 62, 38, 0, V0]; p, m, n = pads_meet(g, p0, .0055, ("Index",))
        for sg in (1, -1):
            R0 = towards(K["RC"] @ s["normal"] * sg, n) @ K["RC"]; o["rot0"] = R0; o["extra"] = [wristy(H, K, .05), lambda g_, q: [.25 * 1e3 * v for v in (((q["y"][g_.pads[("Thumb", 2)]].mean(0) - q["pb"]) @ q["Rb"]) - c) * (1 - abs(np.array(s["normal"])))]]
            v = np.r_[0, 0, 0, 10 * (m - R0 @ c), p]; v[6:22] /= 10; o["thumb0"] = p[16:]; o["thumbw"] = 1.5; best.append((*g.solve(o, v, None, 25), o["rot0"], o["thumb0"], twist)); print("   twist", twist, sg, round(best[-1][1], 1))
    h = pickle.load(open(DONE + "his/grip_%s.pkl" % name, "rb")); g.sideways(h["twist"]); o["rot0"], o["thumb0"] = h["Rb"], h["p"][16:]; best.append((*g.ramp(o, his(name, g, o)), o["rot0"], o["thumb0"], h["twist"])); print("   from the Drifter's", round(best[-1][1], 1))
    v, c_, R0, t0, tw = min(best, key=lambda b: b[1]); g.sideways(tw); o["rot0"], o["thumb0"] = R0, t0; v, c_ = g.solve(o, v, None, 40); r = finish(name, s, H, I, g, o, K, v, c_); r["twist"] = tw; return r
def mouth_turn(H):
    """the follower's own formula (HeldItemHandSocketFollow): how the harmonica lies in the hand while it is played. Only the hand's knuckles and forearmDirectionInFace go in; nothing here can be chosen"""
    play = HI.euler((0, -90, 0)); along = play @ -Z; f = np.array([.35, -1, .15]); f = f - along * (f @ along); tun = unit(B2U @ (H.h[4] - H.h[13])); fh = B2U @ -H.h[7]; fh = unit(fh - tun * (fh @ tun)); D = HI.look(along, unit(f)) @ HI.look(tun, fh).T; return U2B @ D.T @ play, D, play
def clamp(name):
    """the harmonica: thumb on one cover plate, fingertips on the other, the back edge looks into the hollow of the hand, the holes stay free"""
    s, H, I, g, o, K = begin(name); c = s["hold"]; side = s["thumbside"]; best = []; mouth = s.get("mouth")
    RM, D, play = mouth_turn(H); R0 = RM if mouth else RM @ np.diag([1., -1, -1]); o["rot0"] = R0; tips = np.concatenate([g.link[(f, 2)] for f in DIGITS])
    if mouth: K = dict(K, RC=RM, R=None)
    def free(g_, q): x = ((q["y"][tips] - q["pb"]) @ q["Rb"])[:, 0]; k = np.concatenate([g_.link[(f, 2)] for f in FINGERS]); z = ((q["y"][np.concatenate([g_.link[(f, 1)] for f in ("Index", "Pinky")])] - q["pb"]) @ q["Rb"])[:, 2].mean(); return np.r_[.8 * np.maximum(-11. - 1e3 * x, 0), .3 * (1e3 * z - 1e3 * c[2])]
    o["extra"] = [free] + ([] if mouth else [wristy(H, K, .05)])
    for q in ((58, 30, 14), (42, 48, 22), (30, 60, 26)):
        p0 = np.r_[np.tile([*q, 0], 4), V0]; p, m, n = pads_meet(g, p0, .031, ("Index", "Middle")); p[8:10] = p[4:6]; p[12:14] = p[4:6]; v = np.r_[0, 0, 0, 10 * (m - R0 @ c), p]; v[6:22] /= 10; o["thumb0"] = p[16:]; o["thumbw"] = 2.; idx = np.arange(3 if mouth else 0, 27); best.append((*g.solve(o, v, idx, 25), p[16:]))
    v, c_, o["thumb0"] = min(best, key=lambda b: b[1]); w, e = g.ramp(o, his(name, g, o), idx); print("   from the Drifter's", round(e, 1), "own", round(c_, 1)); v, c_ = (w, e) if e < c_ else (v, c_); v, c_ = g.polish(o, v, c_, idx, 2); return finish(name, s, H, I, g, o, K, v, c_)
def ball(name):
    """a ball too big to close round: the palm against it, the fingers spread over it, the thumb away from them"""
    s, H, I, g, o, K = begin(name, box=s_box(name)); c = np.array(s["hold"], float); r = s["r"]; want = HI.euler(s.get("roll", (0, 0, 0))); K = dict(K, RC=K["RC"] if K["R"] is None else U2B @ (want @ K["D"][3]).T @ K["R"]); R0 = K["RC"]; o["rot0"] = R0; o["extra"] = [wristy(H, K, .1)] if K["R"] is not None else []; best = []
    for q in s["begin"]:
        p = np.r_[np.tile([*q, 0], 4), V0 * s.get("open", .6)]; p[[3, 7, 11, 15]] = np.array(s.get("spread", (-6, -2, 3, 8))) * (-H.k); m = g.mid - np.array([H.k * s.get("back", .01), 0, 0]); pb = g.seat(R0, np.array([m[0], m[1], -r - .02]) - R0 @ c); v = np.r_[0, 0, 0, 10 * pb, p]; v[6:22] /= 10; o["thumb0"] = p[16:]; o["thumbw"] = 1.; best.append((*g.solve(o, v, np.arange(3, 27), 30), p[16:]))
    w = his(name, g, o); w[:3] = 0; o["thumb0"] = w[22:].copy(); best.append((*g.ramp(o, w, np.arange(3, 27)), o["thumb0"])); print("   starts", [round(b[1], 1) for b in best], "the last from the Drifter's")
    v, c_, o["thumb0"] = min(best, key=lambda b: b[1]); return finish(name, s, H, I, g, o, K, *g.solve(o, v, np.arange(3, 27), 40))
def s_box(name): return SPEC[name].get("box", .11)
def gun(name):
    """middle, ring and little finger round the handle, the index finger on the trigger, the thumb along the other side. First without the index finger, then every way to reach the trigger through the guard is tried, then all together"""
    s, H, I, g, o, K = problem(name); trig = np.array(s["trigger"]); R0 = K["RC"]; o["rot0"] = R0; c0, ax = g.line; best = []; home = o["extra"]; own = lambda q, f: (q["y"][g.pads[(f, 2)]].mean(0) - q["pb"]) @ q["Rb"]
    def rest(g_, q): e = unit((q["A"][3] @ (H.tail[3] - H.h[3])) @ q["Rb"]); return np.r_[.2 * 1e3 * (own(q, "Thumb") - s["thumbat"]), 4 * max(.7 - e[0], 0), *[.12 * 1e3 * u for f, z in s["tips"].items() for u in own(q, f) - z]]
    def reach(g_, q): return [.3 * (1e3 * np.linalg.norm((q["J"][4] - q["pb"]) @ q["Rb"] - trig) - s["reach"])]
    def index(g_, q): n = (q["A"][6] @ g_.look) @ q["Rb"]; w = own(q, "Index") - trig; return np.r_[.5 * 1e3 * w, 6 * max(.6 + n[0], 0)]
    o["extra"] = home + [rest, reach]; o["skip"] = (4, 5, 6); w0 = o["touch"]; o["touch"] = dict(w0, Index=(0, 0, 0))
    for lift in s["lifts"]:
        c = R0 @ (c0 + ax * o["at"]); pb = np.array([g.mid[0] - H.k * lift, g.mid[1], 0]) - c; pb[2] = -(R0 @ c0)[2]; pb = g.seat(R0, pb); p = np.r_[10, 60, 25, 0, 50, 70, 42, 0, 54, 70, 42, 0, 56, 66, 40, 0, V0 * np.array([.9, .6, .8, .5, .5])]; v = np.r_[0, 0, 0, 10 * pb, p]; v[6:22] /= 10; best.append(g.solve(o, v, None, 40)); print("   lift", lift, round(best[-1][1], 1))
    v = min(best, key=lambda b: b[1])[0]; _, q = g.cost(v, o, True); i = np.nonzero(np.isin(H.lab, (4, 5, 6)))[0]; i = i[H.W[i][:, 4:7].sum(1) > .8]; pad = np.searchsorted(i, g.pads[("Index", 2)]); T = []
    for a in np.arange(-10, 56, 5.):
        for b in np.arange(15, 105, 7.):
            for c in np.arange(5, 66, 12.):
                for d in np.arange(-14, 15, 4.): p = q["p"].copy(); p[:4] = a, b, c, d; y, (A, _, _) = H.skin(H.turns(p), i); e = g.d(y, q["Rb"], q["pb"]) * 1e3; t = 1e3 * (((y[pad].mean(0) - q["pb"]) @ q["Rb"]) - trig); T.append(((np.maximum(-e - .3, 0) ** 2).sum() * 9 + .1 * (t @ t) + .1 * abs(c - .6 * b) + 20 * max(.5 + ((A[6] @ g.look) @ q["Rb"])[0], 0), a, b, c, d))
    T.sort(); print("   ways to the trigger:", [[round(float(u), 1) for u in w] for w in T[:4]]); o["touch"] = w0; o["skip"] = None; o["extra"] = home + [rest, index]; best = []
    for w in T[:3]: u = v.copy(); u[6:10] = np.array(w[1:]) / 10; best.append(g.solve(o, u, None, 30))
    best.append(g.ramp(o, his(name, g, o))); print("   ends", [round(b[1], 1) for b in best], "the last from the Drifter's"); return finish(name, s, H, I, g, o, K, *g.polish(o, *min(best, key=lambda b: b[1])))
def support(name):
    """the left hand under a two-handed hold: its palm on the fingers of the right hand and the handle, its fingers round the front over them, its thumb along the left side. The item it closes on is the gun with the right hand already on it"""
    from holds_measure import closed
    s = SPEC[name]; base = load(s["on"]); HR, y = skin_of(base); I = HI.item(s["item"]); cy, ct = closed((y - base["pb"]) @ base["Rb"], HR.t[:, ::-1]); J = dict(name=s["item"] + "_with_hand", x=np.r_[I["x"], cy], t=np.r_[I["t"], ct + len(I["x"])]); H = Hand("Left"); mid = np.array(s["hold"]); F = HI.field(J, mid - .115, mid + .115, .0016); [os.remove(DONE + f) for f in os.listdir(DONE) if f.startswith("sdf_" + J["name"])]; g = Grip(H, F, None); g.thin(J, mid, .115); o = dict({k: v for k, v in s.items() if k not in ("item", "pose", "side", "solver", "hold", "on", "places")}, extra=[])
    f = unit(s["ahead"]); up = unit(np.array(s["up"]) - f * (f @ s["up"])); R0 = np.stack([f, -up, np.cross(f, up) * np.sign(np.cross(f, up)[2])]); best = []; o["rot0"] = R0; V = V0 * (1, -1, -1, 1, 1); o["thumb0"] = V * np.array(s["thumb"]); tip = np.array(s["thumbat"])
    def place(g_, q): e = unit((q["A"][3] @ (H.tail[3] - H.h[3])) @ q["Rb"]); return np.r_[.2 * 1e3 * ((q["y"][g_.pads[("Thumb", 2)]].mean(0) - q["pb"]) @ q["Rb"] - tip), 8 * max(.8 - e[0], 0), *[.4 * 1e3 * max(u + .037, 0) for u in ((q["J"][5:7] - q["pb"]) @ q["Rb"])[:, 1]], .2 * max(np.degrees(np.arccos(np.clip(unit(H.h[7]) @ q["Rb"] @ fore, -1, 1))) - 35, 0), *[.07 * u for f, z in s["tips"].items() for u in 1e3 * ((q["y"][g_.pads[(f, 2)]].mean(0) - q["pb"]) @ q["Rb"])[:2] - z]]
    fore = HI.rotation(I).T @ arm(H, CLIPS[s["pose"]])[2] @ B2U @ unit(-H.fore); o["extra"] = [place, gold(H)]          # his left forearm in the clip, seen from the gun
    soft = dict(o, thinw=.25, pen=1., turn=.5)          # at first the fingers may slip through each other, or they never find round the other hand
    for x_ in s["places"][0]:          # the open hand comes up from its side until it touches, then the fingers close: from the best of these starts it goes on
        for y_ in s["places"][1]:
            for tilt in (0, .35):
                R1 = rotvec(np.array([0, 0, tilt])) @ R0; p = np.r_[np.tile([18, 14, 8, 0], 4), o["thumb0"]]; pb = g.approach(R1, g.mid - R1 @ np.array([x_, y_, 0]) * 1., p, np.array([0, 0, 1.])); p = g.close(R1, pb, p); w = R1 @ R0.T
                for k in (0, 1):
                    if k: p[:16].reshape(4, 4)[:, :3] = s["curl"]
                    v = np.r_[np.array([w[2, 1] - w[1, 2], w[0, 2] - w[2, 0], w[1, 0] - w[0, 1]]) / 2, 10 * pb, p]; v[6:22] /= 10; best.append((v, float((g.cost(v, soft) ** 2).sum())))
    best.sort(key=lambda b: b[1]); print("   starts", [round(b[1]) for b in best[:6]]); best = [g.solve(o, g.solve(soft, b[0], None, 14)[0], None, 10) for b in best[:16]]; best.sort(key=lambda b: b[1]); print("   short", [round(b[1], 1) for b in best]); best = [g.solve(o, b[0], None, 40) for b in best[:4]]; print("   ends", [round(b[1], 1) for b in best])
    best.append(g.ramp(o, his(name, g, o))); print("   from the Drifter's", round(best[-1][1], 1)); v, c = g.polish(o, *min(best, key=lambda b: b[1])); K = dict(RC=R0, R=None, D=arm(H, CLIPS[s["pose"]]), fore=arm(H, CLIPS[s["pose"]])[2] @ B2U @ unit(-H.fore)); r = finish(name, s, H, I, g, o, K, v, c); r["on"] = s["on"]; r["base"] = (base["v"].tobytes(), base["mark"]); return r
def both(name):
    """a ball for two hands: solved for the right hand at its side, the left hand is its mirror image. Where on the ball the hands go is up to the game's hand IK; the ball is round, so the fingers fit wherever that is"""
    s = SPEC[name]; H = Hand(); I = HI.item(s["item"]); c = unit(s["place"]); f = np.array(s["ahead"], float); f = unit(f - c * (f @ c)); D = np.stack([f, c, np.cross(f, c)], 1); F = HI.field(I, -np.full(3, .235), np.full(3, .235), .0024); g = Grip(H, F, None); R0 = U2B @ D.T; o = dict({k: v for k, v in s.items() if k not in ("item", "pose", "solver", "place", "ahead", "begin", "r")}, rot0=R0, extra=[gold(H)]); best = []
    for q in s["begin"]: p = np.r_[np.tile([*q, 0], 4), V0 * s["open"]]; p[[3, 7, 11, 15]] = s["spread"]; pb = g.seat(R0, np.array([g.mid[0] + s["back"], g.mid[1], -s["r"] - .03])); v = np.r_[0, 0, 0, 10 * pb, p]; v[6:22] /= 10; o["thumb0"] = p[16:]; o["thumbw"] = 1.5; best.append(g.solve(o, v, np.arange(3, 27), 40))
    w = his(name, g, o); w[:3] = 0; best.append(g.ramp(o, w, np.arange(3, 27))); print("   starts", [round(b[1], 1) for b in best], "the last from the Drifter's")
    v, e = g.solve(o, min(best, key=lambda b: b[1])[0], np.arange(3, 27), 40); return finish(name, s, H, I, g, o, dict(RC=R0, R=None, D=arm(H, CLIPS[2]), fore=arm(H, CLIPS[2])[2] @ B2U @ unit(-H.fore)), v, e)
def mirrored(r):
    """the same grip for the other hand: x turned round in the hand and in the item"""
    M = np.diag([-1., 1, 1]); p = r["p"].copy(); p[[3, 7, 11, 15]] *= -1; p[16:19] *= (1, -1, -1); return dict(r, side="Left", p=p, Rb=M @ r["Rb"] @ M, pb=M @ r["pb"], hand=None)
SPEC.update({
 "ticket": dict(item="ticket", pose=3, solver=pinch, hold=mm(92, 0, -10), normal=(0., 1, 0), twists=(0., .6, 1.2, 2.5), pen=5., thinw=5., touch=dict(Index=(0, 0, 1.3), Middle=(0, 0, 0), Ring=(0, 0, 0), Pinky=(0, 0, 0), Thumb=(0, 0, 1.5)), rest=dict(Middle=(58, 62, 36), Ring=(62, 64, 38), Pinky=(64, 64, 38)), turn=0., soft=.05, clear=.0042, thumb2=2.5, face=dict(Thumb=.9, Index=.8), bend=(48, 54, 30)),
 "harmonica_mouth": dict(item="harmonica", pose=1, solver=clamp, mouth=1, pen=5., thinw=4., hold=mm(0, 0, -30), thumbside=-1, touch=dict(Index=(0, .2, 1.2), Middle=(0, .2, 1.2), Ring=(0, .2, 1.1), Pinky=(0, 0, .9), Thumb=(0, 0, 1.5)), turn=0., face=dict(Thumb=.92, Index=.8, Middle=.8, Ring=.8), bend=(38, 50, 24), bendw=.03, thumb2=3.),
 "harmonica": dict(item="harmonica", pose=1, solver=clamp, thinw=4., hold=mm(0, 0, 30), thumbside=1, touch=dict(Index=(0, .2, 1.2), Middle=(0, .2, 1.2), Ring=(0, .2, 1.1), Pinky=(0, 0, .9), Thumb=(0, 0, 1.5)), turn=0., face=dict(Thumb=.92, Index=.8, Middle=.8, Ring=.8), bend=(38, 50, 24), bendw=.03, thumb2=3.),
 "ball": dict(item="ball", pose=5, solver=ball, hold=mm(0, 0, 0), r=.076, box=.1, touch=dict(ALL(.3, .6, 1.), Thumb=(0, .6, 1.4)), palm=1., turn=0., roll=(0, 0, -65), spread=(8, 3, -3, -9), fan=(8, 3, -3, -9), begin=((22, 26, 14), (30, 34, 18)), outer=.05, bend=(26, 30, 18), even=.03, face=dict(Thumb=.7)),
 "flaregun": dict(FIST, item="flaregun", pose=6, solver=gun, pen=4.5, thinw=2.5, line=(mm(-70, -18, 0), unit((.61, .79, 0))), at=-4, wrap=0, trigger=mm(6, -9, 0), thumbat=mm(-28, 20, 18), lifts=(.0, .006, .012), strain=.8, reach=74, tips=dict(Middle=mm(-64, -14, 14), Ring=mm(-82, -32, 14), Pinky=mm(-94, -50, 14)), touch=dict(Index=(0, 0, 2.), Middle=(.3, .6, 1.), Ring=(.3, .6, 1.), Pinky=(.3, .6, 1.), Thumb=(0, .5, 1.3)), face=dict(Thumb=.75), near=.05, slide=.08),
})
SPEC.update({
 "flaregun_left": dict(item="flaregun", pose=6, side="Left", solver=support, on="flaregun", hold=mm(-45, -40, 0), ahead=(.92, -.34, -.15), up=(.34, .92, 0), thumb=(.45, .3, .45, .4, .4), thumbat=mm(-10, 14, 14), curl=((23, 60, 45), (50, 46, 26), (45, 50, 31), (42, 56, 34)), tips=dict(Index=(-18, -43), Middle=(-55, -40), Ring=(-68, -54), Pinky=(-79, -68)), places=((-.055, -.045, -.035, -.025), (-.080, -.070, -.060, -.050)), touch=dict(Index=(.2, .6, 1.), Middle=(.2, .6, 1.), Ring=(.2, .6, 1.), Pinky=(.2, .6, 1.), Thumb=(0, .3, 1.2)), palm=1., turn=.12, face=dict(Thumb=.7), bend=(50, 55, 34), bendw=.015, even=.05),
 "starball": dict(item="starball", pose=2, solver=both, place=(.955, -.25, -.16), ahead=(0, -.35, .94), r=.199, begin=((8, 12, 8), (16, 18, 10)), open=.45, back=.02, spread=(6, 2, -3, -8), touch=dict(ALL(.3, .6, 1.), Thumb=(0, .5, 1.2)), palm=1., turn=0., outer=.05, bend=(14, 18, 12), even=.03, face=dict(Thumb=.75)),
 "flashlight_lobby": dict(FIST, item="flashlight", pose=1, line=(mm(0, 0, 0), Y), at=-32, lobby=1, wrap=0),
})
def solve(name): return SPEC[name].get("solver", fist)(name)
def load(name): f = DONE + "grip_%s.pkl" % name; return pickle.load(open(f, "rb")) if os.path.exists(f) else None
def skin_of(r): H = Hand(r["side"]); y, _ = H.skin(H.turns(r["p"])); return H, y
# ---------- numbers and the file for Unity
SOCKET = {0: "GripSocket_R", 1: "PinchSocket_R", 2: "CupSocket_R", 3: "BallSocket_R"}; SAME = {"ring": [6, 7, 8]}          # the three colours of the ring are one mesh
README = {
 "what": "The businessman's grips: per held item where it sits in his hand, how the hand stands in the player's axes and how his fingers are bent. Written by Blender/businessman/game/holds.py; do not edit by hand.",
 "units": "metres; quaternions as x, y, z, w; angles in degrees; report values in millimetres and degrees",
 "axes": "Unity: x right, y up, z ahead, left-handed. 'Hand frame' = the local space of the bone mixamorig:RightHand (or LeftHand) as Unity imports Businessman.fbx, bone scale 1. 'Player frame' = the player root with the view level (pitch 0): z is where he looks. 'Item frame' = the item's root transform; lengths in it are already multiplied by the item's own scale",
 "boneOrder": "the order of right[] and left[]; mixamorig: goes in front of every name",
 "bones": "restLocalRotation of the 15 finger bones (parent: the bone before, the first joints hang on the hand) and of the hand (parent: the forearm) in his T-pose, only to compare with what Unity has imported (they must agree within 0.1 degrees, otherwise nothing here fits)",
 "armEstimate": "per HoldPose the turn of RightForeArm and RightHand in the player frame as the clip should leave them, standing, view level, before any wrist offset. CALCULATED without the editor, good to about 6 degrees; the wrist angles in the reports and the sleeves in the pictures rest on it. Measure the real ones and compare",
 "sockets": "default local pose of the four socket transforms, children of RightHand. A grip below replaces it while its item is held",
 "mouthFrame": "values for PlayerMouthFrame on his player prefab, measured on his head mesh and head bone",
 "grips": {
  "name": "our name", "itemTypeIds": "GrabbableInventoryItem.ItemTypeId this grip is for", "itemPrefab, itemMesh, itemRootScale": "what it was solved on: prefab, name of the mesh (the largest one, by its name in the model file) and localScale.x of the item's root. Key, jailor key and ticket share type id 3, Ball and StarBall share 5: among the grips with the item's type id keep those with the item's gripStyle and mesh name, then take the nearest itemRootScale (the key of the start room is smaller). harmonica_mouth and flashlight_lobby are chosen by what he does, not by the item", "itemScale": "itemRootScale divided by the prefab's own scale", "gripStyle": "the item's gripStyle, says which socket the follower uses", "holdPose": "the Animator's HoldPose the grip was made for", "socketName": "child of RightHand the follower seats the item on",
  "socketPos, socketRot": "local pose of that socket in the hand frame while this item is held. The follower puts the item's grip point there. socketRot only matters for sword and crowbar, the others take their turn from the aim; for those it is what the hand would have to carry if it did not",
  "handInPlayer": "the turn RightHand must END with, in the player frame, view level, AFTER the follower's own wrist offset. null: nothing may turn the hand (sword and crowbar swing with their clips, the harmonica at the mouth is turned by the follower, the StarBall by the hand IK, the lobby figure has no component)",
  "wristOffsetEuler": "heldWristEulerOffset of the item prefab, for checking. The follower (order 700) turns the hand by W = root * Euler(offset) * inverse(root) after us, so at order 690 write inverse(W) * root * handInPlayer",
  "right, left": "15 local rotations for the finger bones, order boneOrder; null = leave that hand alone",
  "leftHandInItem, rightHandInItem": "pos and rot of the hand bone in the item frame: where that hand belongs on the item (flare gun: left hand; StarBall: both, a proposal, because there the hand IK decides)",
  "palm": "only StarBall: the point of the palm that touches the ball and the direction out of the palm, hand frame; palmCenterGuess = the same point in the axes Unity's hand goals seem to use (x to the fingers, y out of the back of the hand, z to the thumb), a first value for rightPalmCenterInHandSpace / leftPalmCenterInHandSpace, to be corrected in the editor",
  "handAssumed, aim": "only the lobby flashlight: the turn of RightHand in the figure's axes that the grip was solved for (calculated from the clip, to be replaced by the real one, see holds_sampled.json in holds.py), and the direction of the beam in the same axes",
  "fist, indexEdge, loose": "for holds_check.py: how the numbers in the report were taken. loose = parts of the item inside this box (item frame, mm) hang free (a pull ring); the gaps are measured to the rest",
  "report": "deepest: how far anything of the hand is inside the item (deepestAt says which bone); itemInHand: the same the other way round; gap: distance of each finger (its two outer links) to the item; palmGap: the palm with the roots of the fingers to the item; palmHollow: the palm without them, so 10 or more means the item hangs in the fingers and the hand is hollow behind it; pads: distance of the fingertip pads; thumbClear: thumb (two outer links) to the nearest other finger; fingersThroughHand: how far a finger is inside another one or the palm; opposition: angle between the push of the thumb's pad and the mean push of the fingers (round a bar their middle links, otherwise their pads); 180 = straight against each other. Only a hint: on a thin bar the thumb closes over the fist beside the index finger and the angle gets small although the hold is right, so judge fists by the picture; wrist: how the hand stands on the forearm of armEstimate, back = bent back (minus: towards the palm), toLittleFinger = sideways (minus: towards the thumb), roll = turned about the forearm before the component passes half of it on; wristClip = the same with the hand as the clip leaves it; turnFromClip = how far the hand turns away from the clip (all good to about 6 degrees)"}}
def bone_turns(H, p):
    """Unity's local rotations of the 15 finger bones: inverse(rest of the parent) x turn x rest of the bone"""
    T = H.turns(p); return [m2q(H.rest[0 if (b - 1) % 3 == 0 else b - 1].T @ B2U @ T[b] @ U2B @ H.rest[b]) for b in range(1, 16)]
def nums(v, n=6): return [round(float(q), n) + 0. for q in np.ravel(v)]
def report(name, r):
    """the exact numbers, kept with the solved grip"""
    if r.get("measured") == 2: return r["report"]
    from holds_measure import measure
    H, y = skin_of(r); s = SPEC[name]; I = HI.item(s["item"], s.get("scale", 1.)); g = Grip(H, (np.zeros(3), 1., np.zeros((2, 2, 2))), None); r.get("twist") is not None and g.sideways(r["twist"]); x, t = I["x"] @ r["Rb"].T + r["pb"], I["t"]
    if r.get("on"): b = load(r["on"]); HR, yr = skin_of(b); x = np.r_[x, ((yr - b["pb"]) @ b["Rb"]) @ r["Rb"].T + r["pb"]]; t = np.r_[t, HR.t + len(I["x"])]          # the supporting hand lies on the gun and on the other hand
    m = measure(y, H.t, H.lab, {f: g.pads[(f, 2)] for f in DIGITS}, g.palm, x, t, bool(s.get("fist") or s.get("solver") is support), g.core, (x, HI.without(I, s["loose"])["t"]) if "loose" in s else None); r["report"] = m; r["measured"] = 2; pickle.dump(r, open(DONE + "grip_%s.pkl" % name, "wb")); return m
def used(name): return [f for f in DIGITS if sum(SPEC[name]["touch"].get(f, (0,)))]
def entry(name):
    s, r = SPEC[name], load(name); H = Hand(r["side"]); I = HI.item(s["item"], s.get("scale", 1.)); m = report(name, r); Q = H.rest[0]; Rt = B2U @ r["Rb"]; at = lambda q: Q.T @ (B2U @ (r["Rb"] @ q + r["pb"])); inh = lambda r_, H_: dict(pos=nums(-(B2U @ r_["Rb"]).T @ (B2U @ r_["pb"])), rot=nums(m2q((B2U @ r_["Rb"]).T @ H_.rest[0])))
    e = dict(name=name, itemTypeIds=SAME.get(name, [I["type"]]), itemScale=s.get("scale", 1.), itemPrefab=HI.PREFABS[s["item"]].split("/")[-1], itemMesh=max(I["pieces"], key=lambda p: len(p["x"]))["mesh"], itemRootScale=round(float(I["scale"][0]), 5), gripStyle=I["style"], holdPose=s["pose"], socketName=SOCKET[I["style"]] if I["socket"] else None, socketPos=nums(at(I["grip"])) if I["socket"] else None, socketRot=nums(m2q(Q.T @ Rt @ HI.euler(I["offset"]).T @ I["gripR"])) if I["socket"] else None, handInPlayer=None if r["hand"] is None or s.get("lobby") else nums(m2q(r["hand"] @ Q)), wristOffsetEuler=nums(I["wrist"]), right=[nums(q) for q in bone_turns(H, r["p"])], left=None, leftHandInItem=None, rightHandInItem=None, palm=None, fist=bool(s.get("fist")), indexEdge=r.get("twist"), loose=s.get("loose"))
    if s.get("lobby"): e.update(aim=LOBBY.tolist(), handAssumed=nums(m2q(r["hand"] @ Q)))
    if s.get("solver") is both:
        L_ = mirrored(r); HL = Hand("Left"); e.update(left=[nums(q) for q in bone_turns(HL, L_["p"])], leftHandInItem=inh(L_, HL), rightHandInItem=inh(r, H), palm={}); y = skin_of(r)[1]; c = r["pb"]; q = y[Grip(H, (np.zeros(3), 1., np.zeros((2, 2, 2))), None).palm]; q = q[np.argsort(np.linalg.norm(q - c, axis=1))[:25]].mean(0); n = unit(c - q)
        for k, hh, M in (("right", H, np.eye(3)), ("left", HL, np.diag([-1., 1, 1]))): u, w = B2U @ M @ q, B2U @ M @ n; e["palm"][k] = dict(point=nums(hh.rest[0].T @ u), out=nums(hh.rest[0].T @ w), palmCenterGuess=nums(B2U @ q))
    say = lambda m: dict(deepest=round(m["deepest_mm"], 2), deepestAt=m["deepest_at"], itemInHand=round(m["item_in_hand_mm"], 2), gap={f: round(m["gap_mm"][f], 2) for f in used(name)}, pads={f: round(m["pad_gap_mm"][f], 2) for f in used(name)}, palmGap=round(m["palm_gap_mm"], 2) if s.get("palm") else None, palmHollow=round(m["hollow_mm"], 1) if s.get("palm") else None, thumbClear=round(m["thumb_clear_mm"], 2), fingersThroughHand=round(m["fingers_through_hand_mm"], 2), opposition=m["opposition_deg"] and round(m["opposition_deg"]))
    free = s.get("mouth") or s.get("solver") in (support, both); w3 = lambda q: dict(zip(("back", "toLittleFinger", "roll"), (round(v) for v in q))); e["report"] = dict(say(m), wrist=None if free else w3(r["stands"]), wristClip=None if free else w3(r["stands_clip"]), turnFromClip=None if free or r["hand"] is None else round(r["off_clip"]))
    if s.get("solver") is both: e["reportLeft"] = say(left_ball(r))
    return e
def mouth_frame():
    """where the harmonica rests: the height of the slit between his lips and how far the lips stand out, on the finished sculpt (cache/final/head_skin.npz and the slit of head_skin.py, which game/head_marks.py keeps in cache/head_marks.npz and face.longer and face.shape carry to his own head). His upper lip stands out 4 mm further than the lower one, so the harmonica rests on the one that stands out more: the game presses it 3 mm in (lipPress), here it may be 1. Face and skull hang on the Head bone alone, so its turn from the A- to the T-pose carries them over"""
    sys.path[:0] = [HERE + "/..", HERE + "/../kit"]; import game_base as GB, face as FC; J_ = GB.joints; PA, PT = GB.a_pose(), GB.t_pose(); b = GB.IX["Head"]; M = PT.A[b] @ np.linalg.inv(PA.A[b]); to = lambda x: x @ M.T + PT.t[b] - M @ PA.t[b]; K = np.load(HERE + "/cache/head_marks.npz"); w = lambda q: to(FC.shape(FC.longer(q)) * J_.SCALE + (0, 0, J_.LIFT)); S, l = w(K["slit"]), w(K["lips"]); x = to(np.load(HERE + "/../cache/final/head_skin.npz")["co"].astype(float))
    z = S[abs(S[:, 0]) < .004][:, 2].mean(); m = x[(abs(x[:, 0]) < .004) & (x[:, 1] < -.1)]; lo, up = (-m[(m[:, 2] - z > a) & (m[:, 2] - z < b)][:, 1].min() for a, b in ((l[:, 2].min() - z, -.002), (.002, l[:, 2].max() - z))); G = pickle.load(open(PKL, "rb")); o = np.array(G["heads"]["mixamorig:Head"], float); Q = bone_rest(o, G["tails"]["mixamorig:Head"]); return dict(faceForwardInHead=nums(Q.T @ [0, 0, 1.]), faceUpInHead=nums(Q.T @ [0, 1., 0]), mouthInFace=nums([0, z - o[2], max(lo, up) + .002 + o[1]], 4))
def write():
    H, HL = Hand(), Hand("Left"); names = [n for n in SPEC if load(n)]; J = dict(readme=README, hand=dict(checksum=H.mark, checksumLeft=HL.mark, mesh=PKL.replace("\\", "/").split("/")[-1], scale=1.), boneOrder=[b for b in H.bones[1:]], boneOrderLeft=[b for b in HL.bones[1:]]); J["bones"] = {b: dict(restLocalRotation=nums(m2q(h.rest[0 if (i - 1) % 3 == 0 else i - 1].T @ h.rest[i]))) for h in (H, HL) for i, b in enumerate(h.bones) if i}; J["bones"].update({h.bones[0]: dict(restLocalRotation=nums(m2q(h.arm_rest.T @ h.rest[0]))) for h in (H, HL)}); J["armEstimate"] = {str(k): dict(RightForeArm=nums(m2q(D[2] @ H.arm_rest)), RightHand=nums(m2q(D[3] @ H.rest[0]))) for k, D in ((k, arm(H, c)) for k, c in CLIPS.items() if k != 2)}; J["armEstimate"]["6"]["LeftForeArm"] = nums(m2q(arm(HL, CLIPS[6])[2] @ HL.arm_rest)); E = {n: entry(n) for n in names}
    if "flaregun_left" in E: l = E.pop("flaregun_left"); r = load("flaregun_left"); K = B2U @ r["Rb"]; E["flaregun"].update(left=l["right"], leftHandInItem=dict(pos=nums(-K.T @ (B2U @ r["pb"])), rot=nums(m2q(K.T @ HL.rest[0]))), reportLeft={k: v for k, v in l["report"].items() if k not in ("wrist", "wristClip", "turnFromClip")})
    J["sockets"] = {k: dict(pos=E[n]["socketPos"], rot=E[n]["socketRot"], like=n) for k, n in (("GripSocket_R", "flashlight"), ("PinchSocket_R", "ticket"), ("CupSocket_R", "energydrink"), ("BallSocket_R", "ball")) if n in E}; J["mouthFrame"] = mouth_frame(); J["grips"] = list(E.values()); os.makedirs(os.path.dirname(OUT), exist_ok=True); old = [n for n in names if stale(n)]; old and print("!! hand or recipe has changed since these were solved:", old)
    import re
    t = json.dumps(J, indent=1); t = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: "[" + ", ".join(m[0][1:-1].split()).replace(",,", ",") + "]", t); open(OUT, "w", encoding="utf-8", newline="\n").write(t + "\n"); return E
def left_ball(r):
    from holds_measure import measure
    if r.get("report_left_mark") != Hand("Left").mark: l = mirrored(r); H, y = skin_of(l); r["report_left_mark"] = H.mark; I = HI.item("starball"); g = Grip(H, (np.zeros(3), 1., np.zeros((2, 2, 2))), None); r["report_left"] = measure(y, H.t, H.lab, {f: g.pads[(f, 2)] for f in DIGITS}, g.palm, I["x"] @ l["Rb"].T + l["pb"], I["t"], False, g.core); pickle.dump(r, open(DONE + "grip_starball.pkl", "wb"))
    return r["report_left"]
def table(E):
    ang = lambda w: "-" if w is None else "%d/%d/%d" % tuple(w.values())
    for n, e in E.items():
        for w in ("report", "reportLeft"):
            if w in e: q = e[w]; print("%-16s deep %.2f (%s) item in hand %.2f | gaps %s palm %s hollow %s | thumb clear %.1f, through hand %.1f | against %s | wrist %s (clip %s), off clip %s" % (n + ("_left" if w == "reportLeft" else ""), q["deepest"], q["deepestAt"], q["itemInHand"], " ".join("%s %.2f" % (f[0], v) for f, v in q["gap"].items()), q["palmGap"], q["palmHollow"], q["thumbClear"], q["fingersThroughHand"], q["opposition"], ang(q.get("wrist")), ang(q.get("wristClip")), q.get("turnFromClip")))
def quick(names, path, res=300, width=.26, views=None):
    rows = []
    for n in names: r = load(n); H, y = skin_of(r); I = HI.item(SPEC[n]["item"], SPEC[n].get("scale", 1.)); rows.append([(i, n if k == 0 else "") for k, i in enumerate(L.grip(H, y, (I["x"] @ r["Rb"].T + r["pb"], I["t"]), res=res, width=width, views=views))])
    L.sheet(rows, path)
if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if not q.startswith("--")]; full = "--all" in sys.argv
    if not a and "--json" not in sys.argv: a = [n for n in SPEC if full or stale(n)]
    if "--alone" not in sys.argv: a += [n for n in SPEC if SPEC[n].get("on") in a and n not in a]          # the supporting hand lies on the fingers of the other one
    for n in a: t0 = time.time(); r = solve(n); pickle.dump(r, open(DONE + "grip_%s.pkl" % n, "wb")); print("%-11s cost %5.1f %3.0fs bends %s thumb %s gaps %s deep %.1f | off the clip %.0f, wrist %s (clip %s)" % (n, r["cost"], time.time() - t0, r["p"][:16].reshape(4, 4).round().astype(int).tolist(), r["p"][16:].round(2), r["gaps"], r["deep"], r["off_clip"], np.round(r["stands"]).astype(int).tolist(), np.round(r["stands_clip"]).astype(int).tolist())); sys.stdout.flush()
    table(write())
