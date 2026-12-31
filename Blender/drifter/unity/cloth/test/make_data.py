"""Writes what Program.cs needs: his skeleton and bind poses from the FBX in Unity's axes, and for every pose the bones' local rotations as Unity would hold them, where Blender has the joints, and the weights of drive.py.
    python make_data.py work_folder          writes work_folder/data.txt"""
import json, os, pickle, shutil, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); D = HERE + "/../../.."; OUT = HERE + "/../../../../export/drifter/"; sys.path[:0] = [HERE, D]
C = np.array([[-1., 0, 0], [0, 0, 1], [0, -1, 0]])          # the file's axes (x his left, y behind him, z up) to Unity's: x -> -x, y -> -z, z -> y
def load(work):
    """model from the FBX, build data, rules, module poses, names of the poses. poses.py keeps results next to game.pkl, so it gets a copy of that in the work folder"""
    f = work + "/game.pkl"; shutil.copy(D + "/cache/game.pkl", f); os.environ["DRIFTER_PKL"] = f; import poses; from unity_axes import Model; G = pickle.load(open(f, "rb")); J = json.load(open(OUT + "Drifter_drive.json")); assert J["shapes"] == G["drive"]["shapes"], "Drifter_drive.json is not the one of this mesh"
    clips = [k[:-2] for k in np.load(D + "/cache/clips.npz").files if k.endswith("_D")]; N = clips + list(poses.HAND) + [p + "+" + h for h in poses.BARS for p in poses.AIM] + ["stand:%s:%s" % (k, q) for k in ("crouch", "swing", "run", "reach") for q in (.25, .5, .75)]
    return Model(OUT + "Drifter.fbx"), G, J, poses, N
def main(work):
    from unity_axes import quat; M, G, J, poses, N = load(work); import drive; names = list(G["names"]); short = [n.replace("mixamorig:", "") for n in names]; par = [names.index(p) if p else -1 for p in G["parents"]]; W0 = [M.world[n][:3, :3] for n in names]; L = []; put = lambda *a: L.append("|".join(a)); num = lambda v: "|".join("%.9g" % q for q in np.ravel(v))
    print("joints of the build data, mapped to Unity, against the FBX: %.5f mm at most, %d bones; left hand at x = %.2f, toes %.2f ahead of the ankle; mesh nodes off the origin by %.6f" % (1e3 * max(np.abs(C @ np.array(G["heads"][n], float) - M.world[n][:3, 3]).max() for n in names), len(names), M.world["mixamorig:LeftHand"][0, 3], M.world["mixamorig:LeftToeBase"][2, 3] - M.world["mixamorig:LeftFoot"][2, 3], max(np.abs(M.world[m] - np.eye(4)).max() for m in M.meshes)))
    for n, p in zip(names, par): put("bone", n, str(p), num(M.nodes[n][1] if p >= 0 else M.world[n][:3, 3]), num(quat(M.nodes[n][2] if p >= 0 else M.world[n][:3, :3])))          # the armature node above the hips (turned by 90 degrees, never moves) is worked into the hips
    put("shapes", *(s["name"] for s in J["shapes"]))
    for n, m in M.meshes.items():
        put("mesh", n, *m["shapes"])
        for b in m["bind"]: put("bind", b, num(m["bind"][b]))          # all 52 on every mesh, as in his prefabs
    def pose(nm, R, P):
        U = [C @ R[n] @ C.T @ w for n, w in zip(short, W0)]; w = drive.weights_of(J, R); put("pose", nm, *(num(quat(U[p].T @ u if p >= 0 else u)) for p, u in zip(par, U)), *(num(C @ P[n]) for n in short), num([w[s["name"]] for s in J["shapes"]]))
    for k in N: _, _, R, P, _ = poses.world(G, k); pose(k, R, P)
    g = np.random.default_rng(1)
    for k in range(2000): R = {n: np.linalg.qr(g.normal(size=(3, 3)))[0] for n in short}; R = {n: r * np.sign(np.linalg.det(r)) for n, r in R.items()}; pose("random%d" % k, R, {n: np.zeros(3) for n in short})
    open(work + "/data.txt", "w", newline="\n").write("\n".join(L)); print("%d poses: %s" % (len(N), " ".join(N)))
if __name__ == "__main__": main(sys.argv[1].replace("\\", "/"))
