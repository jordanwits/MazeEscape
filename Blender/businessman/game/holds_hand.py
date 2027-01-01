"""His hands as holds.py needs them: the skinned mesh out of cache/game.pkl (or SUIT_PKL), his bones and their resting turns, and what the game's shared arm clips do with the hand.
Axes: B = Blender in the T-pose (x his left, y back, z up), U = Unity (x right, y up, z ahead). In the T-pose his right hand points along -x (B) = +x (U), palm down, thumb ahead."""
import os, pickle, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
def mesh_file():
    """the game mesh: cache/game.pkl once assemble.py has put hands, sleeves and head into it, before that cache/game_hands.pkl (the same parts joined for the grips)"""
    for f in (HERE + "/cache/game.pkl", HERE + "/cache/game_hands.pkl"):
        if os.path.exists(f) and {"hand_l", "hand_r", "sleeve_l", "sleeve_r", "cuff_l", "cuff_r", "ring", "watch", "head"} <= {p["name"] for p in pickle.load(open(f, "rb"))["parts"]}: return f
    raise SystemExit("no mesh with hands, sleeves, ring and head: python assemble.py head hair hands garments hard --out=" + HERE + "/cache/game_hands.pkl")
PKL = os.environ.get("SUIT_PKL") or mesh_file()
B2U = np.array([[-1., 0, 0], [0, 0, 1], [0, -1, 0]]); U2B = B2U.T; DIGITS = ("Thumb", "Index", "Middle", "Ring", "Pinky"); FINGERS = DIGITS[1:]
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
def rotvec(w):
    """turn about the vector w by its length (radians)"""
    a = np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    if a < 1e-12: return np.eye(3)
    x, y, z = w[0] / a, w[1] / a, w[2] / a; s, c = np.sin(a), np.cos(a); v = 1 - c; return np.array([[c + x * x * v, x * y * v - z * s, x * z * v + y * s], [y * x * v + z * s, c + y * y * v, y * z * v - x * s], [z * x * v - y * s, z * y * v + x * s, c + z * z * v]])
def angle(M): return float(np.degrees(np.arctan2(np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]), np.trace(M) - 1)))
def towards(a, b):
    """the shortest turn that takes the direction a to b"""
    a, b = unit(a), unit(b); c = np.cross(a, b); s = np.linalg.norm(c); return np.eye(3) if s < 1e-9 else rotvec(c / s * np.arctan2(s, a @ b))
def m2q(R):
    """matrix to quaternion x, y, z, w with w >= 0"""
    from scipy.spatial.transform import Rotation; q = Rotation.from_matrix(R).as_quat(); return q if q[3] >= 0 else -q
def bone_rest(head, tail):
    """Blender's resting axes of a bone with roll 0 (vec_roll_to_mat3), then as the FBX brings them into Unity: columns are the bone's own x, y, z"""
    v = unit(np.asarray(tail, float) - head); x, y, z = v; th = 1 + y; t2 = x * x + z * z
    if th > 6.1e-3 or t2 > (2.5e-4) ** 2:
        if th <= 6.1e-3: th = .5 * t2 + .125 * t2 * t2
        M = np.array([[1 - x * x / th, x, -x * z / th], [-x, y, -z], [-x * z / th, z, 1 - z * z / th]])
    else: M = np.diag([-1., -1, 1])
    return B2U @ M @ np.diag([-1., 1, 1])
class Hand:
    """bones: 0 the hand, 1-3 thumb, 4-6 index, 7-9 middle, 10-12 ring, 13-15 little; what hangs on the forearm stays where it is"""
    def __init__(s, side="Right", pkl=PKL):
        G = pickle.load(open(pkl, "rb")); N = [n.replace("mixamorig:", "") for n in G["names"]]; p = next(q for q in G["parts"] if q["name"] == "hand_" + side[0].lower()); s.side, s.k, s.t = side, -1 if side == "Right" else 1, np.asarray(p["t"], int); s.bones = [side + "Hand"] + ["%sHand%s%d" % (side, f, j) for f in DIGITS for j in (1, 2, 3)]; o = np.array(G["heads"]["mixamorig:" + s.bones[0]], float); s.wrist = o
        s.h = np.array([G["heads"]["mixamorig:" + b] for b in s.bones], float) - o; s.tail = np.array([G["tails"]["mixamorig:" + b] for b in s.bones], float) - o; s.x = np.asarray(p["xt"], float) - o; s.n = np.asarray(p["nt"], float); W = np.asarray(p["W"], float); s.W = np.c_[W[:, [N.index(b) for b in s.bones]], 0 * W[:, :1]]; s.W[:, 16] = 1 - s.W[:, :16].sum(1); s.lab = np.where(s.W[:, 16] > .5, 16, s.W[:, :16].argmax(1)); s.fore = np.array(G["heads"]["mixamorig:" + side + "ForeArm"], float) - o; s.arm = np.array(G["heads"]["mixamorig:" + side + "Arm"], float) - o; s.sh = np.array(G["heads"]["mixamorig:" + side + "Shoulder"], float) - o
        s.arm_rest = bone_rest(G["heads"]["mixamorig:" + side + "ForeArm"], G["tails"]["mixamorig:" + side + "ForeArm"]); s.names = N; s.mark = hashlib.sha1(np.round(s.x, 5).tobytes() + np.round(s.W, 3).tobytes() + np.round(s.h, 5).tobytes()).hexdigest()[:16]; s.rest = np.array([bone_rest(G["heads"]["mixamorig:" + b], G["tails"]["mixamorig:" + b]) for b in s.bones]); s.own = lambda *b: np.isin(s.lab, b); s.sleeve = [q for q in G["parts"] if q["group"] == "Arms" and q["name"].split(".")[0] in ("sleeve_l", "sleeve_r", "cuff_l", "cuff_r") and not q["name"].endswith(".in")]          # jacket sleeve and the shirt cuff that looks out of it
        r = next((q for q in G["parts"] if q["name"] == "ring"), None); s.band = None          # the wedding ring on his left hand; the right hand carries its mirror image, only for grips that are mirrored afterwards
        if r is not None: a = np.array([1. if side == "Left" else -1., 1, 1]); w = np.zeros((len(r["x"]), 17)); w[:, 10] = 1; s.band = (np.asarray(r["xt"], float) - np.array(G["heads"]["mixamorig:LeftHand"], float)) * a, np.asarray(r["t"], int), w
        s.axis = {}          # every finger bends about one axis across it, as in poses.wrap(); positive = closing
        for i, f in enumerate(FINGERS): b = 4 + 3 * i; s.axis[f] = unit(np.cross(s.h[b + 2] - s.h[b], (0, 0, -1)))
        s.thumb = unit(np.array([.421, .008, -.907]) if side == "Right" else np.array([.421, -.008, .907])); s.pad = unit(np.array([s.k * .435, .879, -.195]))          # hinge of the thumb's outer joints and the way its pad looks: the Drifter's numbers (poses.wrap); the wide and the thin direction of the end link, measured on both skins, agree within 4 degrees
    def ring(s, A, t):
        """the points of the wedding ring as the finger carries them"""
        return s.band[0] @ A[10].T + t[10]
    def turns(s, p):
        """16 own turns from the numbers p = 4 fingers x (three bends, spread; degrees), thumb x (rotation vector of its base, two bends; radians)"""
        T = np.tile(np.eye(3), (16, 1, 1))
        for i, f in enumerate(FINGERS):
            a, b = s.axis[f], np.radians(p[4 * i:4 * i + 4])
            for j in range(3): T[4 + 3 * i + j] = rotvec(a * b[j])
            T[4 + 3 * i] = rotvec(np.array([0, 0, b[3]])) @ T[4 + 3 * i]          # spread: about the upright, + = towards his left in B
        T[1] = rotvec(p[16:19]); T[2] = rotvec(s.thumb * p[19]); T[3] = rotvec(s.thumb * p[20]); return T
    def chain(s, T):
        """turn and foot of every bone (point = A x + t), and where the joints are"""
        A = np.tile(np.eye(3), (17, 1, 1)); t = np.zeros((17, 3)); q = np.zeros((16, 3))
        for d in range(5):
            R, at, prev = np.eye(3), np.zeros(3), np.zeros(3)
            for j in range(3): b = 1 + 3 * d + j; at = at + R @ (s.h[b] - prev); prev = s.h[b]; R = R @ T[b]; A[b], t[b], q[b] = R, at - R @ s.h[b], at
        return A, t, q
    def skin(s, T, i=None, normals=False):
        A, t, q = s.chain(T); W, x = (s.W, s.x) if i is None else (s.W[i], s.x[i]); M = (W @ A.reshape(17, 9)).reshape(-1, 3, 3); y = np.einsum("vij,vj->vi", M, x) + W @ t
        if normals: n = np.einsum("vij,vj->vi", M, s.n if i is None else s.n[i]); return y, n / np.linalg.norm(n, axis=1, keepdims=True), (A, t, q)
        return y, (A, t, q)
# ---------- the arm in the game's clips
MUSCLES = ["Right Shoulder Down-Up", "Right Shoulder Front-Back", "Right Arm Down-Up", "Right Arm Front-Back", "Right Arm Twist In-Out", "Right Forearm Stretch", "Right Forearm Twist In-Out", "Right Hand Down-Up", "Right Hand In-Out"]
SPREAD = 0.          # degrees his arms hang further out than the clips have them: not at all (CharacterModelSetup.armSpread 0)
RANGE = np.array([(15, 30), (15, 15), (60, 100), (100, 100), (90, 90), (80, 80), (90, 90), (80, 80), (40, 40)], float)
# measured on the pair Sword Swing.anim (bones) / SwordSwing.anim (muscles) of the Survivalist: per bone (shoulder, arm, forearm, hand) the zero turn and the roll of the muscle's axes, degrees. Over 23 frames the whole hand turn comes out within 2.8 degrees (middle) and 6.5 (worst); the line of
# knuckles of the one-hand clip, measured earlier in the editor as (.240, .256, .936), comes out as (.171, .261, .950)
FIT = np.array([50.9, 0.35, -0.42, 41.48, 9.48, -25.87, 30.0, 37.94, -29.68, -73.9, 30.2, -13.91, -15.68, 0.05, 1.85, 89.97])
CLIPS = {1: "Hold_OneHand_Pose", 2: "Hold_TwoHand_Pose", 3: "Hold_Pinch_Pose", 4: "Hold_Cup_Pose", 5: "Hold_Ball_Pose", 6: "Hold_FlareGun_Pose", 7: "Hold_Sword_Pose"}
def muscles(clip, names):
    import re
    from holds_items import ROOT
    s = open(ROOT + "Assets/Prefabs/Characters/Animations/%s.anim" % clip, encoding="utf-8").read(); o = {}
    for m in re.finditer(r"value: ([-\d.e]+)(?:(?!value:|attribute:).)*?(?:value: (?:(?!attribute:).)*?)?attribute: ([^\n]*)", s[s.index("m_FloatCurves:"):s.index("m_PPtrCurves:")], re.S): o.setdefault(m[2].strip(), float(m[1]))
    return np.array([o.get(n, 0.) for n in names])
def arm(H, clip):
    """what the clip does with his shoulder, arm, forearm and hand, as turns away from the T-pose in U, with the chest facing ahead and upright (as in Idle.anim, whose spine muscles are next to 0). The left arm mirrors the right"""
    m = muscles(clip, [q.replace("Right", H.side) for q in MUSCLES]); d = np.where(m > 0, m * RANGE[:, 1], m * RANGE[:, 0]); mid = H.h[7]; mx = np.diag([1. if H.side == "Right" else -1, 1, 1]); dirs = [mx @ B2U @ unit(v) for v in (H.arm - H.sh, H.fore - H.arm, -H.fore, mid)]; out = []; D = np.eye(3)
    for k, (x, y, z) in enumerate(((0, d[0], -d[1]), (-d[4], d[2], -d[3]), (-d[6], d[5], 0), (0, d[7], -d[8]))):
        u = dirs[k]; w = unit(np.cross(u, (0, 1., 0))); F = np.stack([u, np.cross(w, u), w], 1) @ rotvec(np.array([np.radians(FIT[4 * k + 3]), 0, 0])); t = np.array([0, np.tan(np.radians(y) / 2), np.tan(np.radians(z) / 2)]); n = np.linalg.norm(t); S = (rotvec(2 * np.arctan(n) * t / n) if n > 1e-12 else np.eye(3)) @ rotvec(np.array([np.radians(x), 0, 0])); D = D @ F @ rotvec(np.radians(FIT[4 * k:4 * k + 3])) @ S @ F.T; out.append(D)
    M = out[1] @ rotvec(np.array([0, 0, np.radians(SPREAD)])) @ out[1].T          # the arm starts from a T-pose turned up by SPREAD; forearm and hand go with it
    return [mx @ (D if k == 0 else M @ D) @ mx for k, D in enumerate(out)]
