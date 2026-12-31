"""What Unity may do differently from the poses the rule was fitted on, in weights (0..1), and whether live bounds hold the shaped cloth.   python retarget.py work_folder
1. twist: Unity shares the roll of a limb between two bones (Upper Arm Twist .5 and so on). Rolls every limb bone about its own length and looks what the weights do.
2. rest pose: the poses copy the clip's TURNS onto him; Unity's muscles aim his limbs, so where the clip's own skeleton rests at another angle the two differ. Taken as if Unity copied the DIRECTIONS exactly. Not Unity's own code: an estimate
3. bounds: with updateWhenOffscreen Unity puts together the boxes round the corners of every bone; the box in the prefab shows whether those boxes include the shapes"""
import itertools, sys
import numpy as np
import make_data
A = make_data.HERE + "/../../../../../Assets/"
def main(work):
    M, G, J, poses, N = make_data.load(work); import drive; from unity_axes import Model; rot = poses.rot; h = {n.replace("mixamorig:", ""): np.array(q, float) for n, q in G["heads"].items()}; name = [s["name"] for s in J["shapes"]]; W = lambda R: np.array([drive.weights_of(J, R)[n] for n in name])
    unit = lambda v: v / np.linalg.norm(v); to = [(s + a, s + b, s + c if c != "Spine2" else c) for s in ("Left", "Right") for a, b, c in (("Arm", "ForeArm", "Shoulder"), ("ForeArm", "Hand", "Arm"), ("UpLeg", "Leg", "Hips"), ("Leg", "Foot", "UpLeg"))]; to = [(a, b, c.replace("LeftHips", "Hips").replace("RightHips", "Hips")) for a, b, c in to]; own = {a: unit(h[b] - h[a]) for a, b, _ in to}; T = {k: poses.world(G, k)[2] for k in N}; say = lambda d, k: "%.3f (%s, %s)" % (d.max(), name[int(d.argmax())], k)
    def worst(change): return max(((np.abs(W(change(R)) - W(R)), k) for k, R in T.items()), key=lambda q: q[0].max())
    twist = lambda R, a, p: poses.twist(R[p].T @ R[a], own[a]); print("1. own roll of the limbs in these poses: up to %.0f degrees" % max(abs(twist(R, a, p)) for R in T.values() for a, _, p in to))
    print("   half of it given to the neighbouring bone: weights change by at most", max((say(*worst(lambda R, s=s: dict(R, **{a: R[a] @ rot(own[a], s * .5 * twist(R, a, p)) for a, _, p in to}))) for s in (-1, 1)), key=lambda q: float(q[:5])))
    for g in (30, 90): print("   every limb bone rolled by %d degrees either way: at most" % g, max((say(*worst(lambda R, a=a, s=s: dict(R, **{a: R[a] @ rot(own[a], s * g)}))) for a in own for s in (-1, 1)), key=lambda q: float(q[:5])))
    src = dict(walk="Player/Ch33_nonPBR@Walking.fbx", crouch="Prefabs/Characters/Animations/CrouchIdle.fbx", sneak="Prefabs/Characters/Animations/CrouchWalkForward.fbx", swing="Prefabs/Characters/Animations/Crowbar Swing.fbx"); c = np.load(make_data.D + "/cache/clips.npz")
    for k, f in src.items():
        S = Model(A + f); pre = next(n for n in S.world if n.endswith("Hips"))[:-4]; at = lambda n: make_data.C.T @ S.world[pre + n][:3, 3]; al = {}; ang = {}
        for a, b, _ in to: v = unit(at(b) - at(a)); x = np.cross(own[a], v); g = np.degrees(np.arctan2(np.linalg.norm(x), own[a] @ v)); ang[a] = g; al[a] = rot(x, g) if g > 1e-3 else np.eye(3)
        o = []; feet = []
        for q in N:
            if q.rstrip("0123456789") != k: continue
            D = dict(zip(c[q + "_n"], c[q + "_D"])); R = {n: D.get(n, np.eye(3)) for n in T[q]}; d = np.abs(W(dict(R, **{a: R[a] @ al[a] for a in al})) - W(R)); o.append((d, q)); feet.append((np.abs(W(T[q]) - W(R)), q))
        d, q = max(o, key=lambda z: z[0].max()); arm = max(z[0][[i for i, n in enumerate(name) if "Arm" in n or "Elbow" in n]].max() for z in o); print("2. %-6s rests differ by %.1f degrees at the arms, %.1f at the legs: weights by %s, arms alone %.3f, middle over all shapes and frames %.3f" % (k, max(g for a, g in ang.items() if "Arm" in a), max(g for a, g in ang.items() if "Leg" in a), say(d, q), arm, np.mean([z[0] for z in o]))); print("          setting the feet down (poses.feet, in the game PlayerFootIK) changes weights by", say(*max(feet, key=lambda z: z[0].max())))
    import re; C = make_data.C; prefab = open(A + "Prefabs/Characters/Drifter.prefab", encoding="utf-8").read(); docs = dict(re.findall(r"^--- !u!\d+ &(-?\d+)[^\n]*\n(.*?)(?=^--- !u!|\Z)", prefab, re.S | re.M)); names = [n.replace("mixamorig:", "") for n in G["names"]]; H = C.T @ M.world["mixamorig:Hips"][:3, :3]
    for g in ("Body", "Arms"):
        i = [k for k, p in enumerate(G["parts"]) if p["group"] == g]; P = [G["parts"][k] for k in i]; X = np.concatenate([p["xt"] for p in P]); w = np.concatenate([p["W"] for p in P]); lo_, hi_ = [], []
        for p in P:
            a, b = p["xt"].copy(), p["xt"].copy()
            for q, dx, _ in p.get("fit", {}).values(): a[q] = np.minimum(a[q], p["xt"][q] + dx); b[q] = np.maximum(b[q], p["xt"][q] + dx)
            lo_.append(a); hi_.append(b)
        lo_, hi_ = np.concatenate(lo_), np.concatenate(hi_)
        def live(R, P_, reach):
            """box round all bones' boxes, in the axes of the hips bone, where Unity keeps it"""
            lo, hi = np.full(3, 9.), np.full(3, -9.)
            for b, n in enumerate(names):
                v = w[:, b] > 0
                if not v.any(): continue
                B = C.T @ M.world["mixamorig:" + n][:3, :3]; z = np.concatenate([lo_[v], hi_[v]] if reach else [X[v]]) @ B; box = np.array(list(itertools.product(*zip(z.min(0), z.max(0))))) @ B.T; q = ((box - h[n]) @ R[n].T + P_[n] - P_["Hips"]) @ R["Hips"] @ H; lo, hi = np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))
            return lo, hi
        t = next(t for t in docs.values() if t.startswith("SkinnedMeshRenderer") and "m_Name: Drifter_%s\n" % g in docs[re.search(r"m_GameObject: \{fileID: (-?\d+)", t)[1]]); unity = np.array(re.findall(r"[xyz]: ([-\d.e]+)", re.search(r"m_Extent: (.*)", t)[1]), float); I = {n: np.eye(3) for n in names}; half = lambda r: np.subtract(*live(I, h, r)[::-1]) / 2
        print("3. Drifter_%s, half size of its box in the T-pose: Unity's %s, mine with the reach of every shape %s, without %s; live bounds switched on in the prefab: %s" % (g, unity.round(3), half(True).round(3), half(False).round(3), "m_UpdateWhenOffscreen: 1" in t)); far = (0, "nowhere"); push = 0
        for k, R in T.items():
            P_ = poses.world(G, k)[3]; x = np.concatenate([q[0] for q in (drive.shaped(G, R)[k_] for k_ in i)]); push = max(push, np.linalg.norm(x - X, axis=1).max()); y = sum(w[:, [b]] * ((x - h[n]) @ R[n].T + P_[n]) for b, n in enumerate(names)); y = (y - P_["Hips"]) @ R["Hips"] @ H; lo, hi = live(R, P_, True); far = max(far, (max((lo - y.min(0)).max(), (y.max(0) - hi).max()), k))
        print("   the shapes together push a corner by up to %.1f cm; in all %d poses the cloth reaches past the live bounds by %.1f cm at most (%s)" % (100 * push, len(T), 100 * far[0], far[1]))
if __name__ == "__main__": main(sys.argv[1].replace("\\", "/"))
