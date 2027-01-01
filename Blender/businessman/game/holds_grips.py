"""The game's grips in the pictures: how the solved grips of flashlight and crowbar (export/businessman/Businessman_holds.json, made by holds.py) turn his finger bones, and where the item then sits in his hand.
    python holds_grips.py          after holds.py; writes cache/grips.pkl, which poses.py reads for "+torch" and "+bar". Without that file poses.py closes the hand by itself (wrap)
Everything is given for the T-pose, in Blender's axes: own turns of the 15 finger bones and the 4x4 matrix that puts the item's raw FBX points into the hand"""
import sys, os, json, pickle, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); OUT = HERE + "/cache/grips.pkl"
# name in the pose, grip, item file, the item's own directions in that file: out of the thumb's side of the fist, up
ITEMS = dict(torch=("flashlight", "Flashlight/Misc/Flashlight.FBX", (0, 1, 0), (0, 0, 1)), bar=("crowbar", "Crowbar/Mesh/Crowbar.fbx", (0, 0, -1), (0, -1, 0)))
def points(path):
    """the points as the file has them"""
    import holds_items as HI
    T = HI.fbx(path); o = []
    def walk(n):
        if n[0] == "Vertices": o.append(np.asarray(n[1][0], float).reshape(-1, 3))
        for k in n[2]: walk(k)
    [walk(n) for n in ([T[k] for k in T] if isinstance(T, dict) else T)]; return max(o, key=len)
def fitted(v, x):
    """the turn (or mirroring), scale and shift that take the points v onto the points x of the same mesh; the axes only change places and signs"""
    from scipy.spatial import cKDTree
    K = cKDTree(x); b = lambda q: (q.min(0) + q.max(0)) / 2; best = None
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            A = np.zeros((3, 3)); A[range(3), p] = s; w = v @ A.T; k = np.ptp(x, 0).max() / np.ptp(w, 0).max(); w = w * k; t = b(x) - b(w); e = K.query(w + t)[0].max()
            if best is None or e < best[0]: best = e, A * k, t
    return best
if __name__ == "__main__":
    import holds_check as C, holds_items as HI
    J = json.load(open(C.JSON, encoding="utf-8")); r = C.Rig("Right", J); B2U = np.array([[-1., 0, 0], [0, 0, 1], [0, -1, 0]]); U2B = B2U.T; out = {}; N = [n.replace("mixamorig:", "") for n in r.names]
    for key, (name, path, ahead, up) in ITEMS.items():
        e = next(q for q in J["grips"] if q["name"] == name); I = HI.item(name, e["itemScale"]); hp, hR, ip, iR = C.seat(e, I, J, r); R, _ = r.pose(e["right"], r.at[0], r.rest[0]); D = [U2B @ R[i] @ r.rest[i].T @ B2U for i in range(16)]
        own = {N[i]: D[r.up[i]].T @ D[i] for i in range(1, 16)}; H = r.rest[0] @ hR.T; err, A, t = fitted(points(HI.ROOT + "Assets/" + path if os.path.isdir(HI.ROOT + "Assets") else HI.ROOT + path), I["x"]); M = np.eye(4); M[:3, :3] = U2B @ H @ iR @ A; M[:3, 3] = U2B @ (r.at[0] + H @ (ip + iR @ t - hp)); u = lambda q: M[:3, :3] @ np.array(q, float) / np.linalg.norm(M[:3, :3] @ np.array(q, float))
        out[key] = dict(own=own, item=M, at=U2B @ (r.at[0] + H @ (ip + iR @ I["grip"] - hp)), ahead=u(ahead), up=u(up)); print("%-6s mesh matched to %.2f mm, scale %.5f, %s; ahead %s, up %s" % (key, 1e3 * err, np.linalg.norm(A[0]), "mirrored" if np.linalg.det(M[:3, :3]) < 0 else "not mirrored", out[key]["ahead"].round(3), out[key]["up"].round(3)))
        if e["handInPlayer"]:          # his arm as the game's hold clip has it, seen from the chest, and the hand as the game turns it with the view level
            import holds_hand as HH
            A = [U2B @ q @ B2U for q in HH.arm(HH.Hand(), HH.CLIPS[e["holdPose"]])]; out[key].update(arm=dict(RightShoulder=A[0], RightArm=A[0].T @ A[1], RightForeArm=A[1].T @ A[2]), hand=U2B @ C.quat(e["handInPlayer"]) @ r.rest[0].T @ B2U)
    pickle.dump(out, open(OUT, "wb"))
