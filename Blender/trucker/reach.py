"""How much of his arms goes through his belly, flanks and hips in the game's own animations.   python reach.py [spread ...]
spread = degrees both upper arms are held further out than the clip has them (in Unity a per-character offset, the hands follow). Prints for each moment the deepest point of arm and hand inside the bare trunk, and how much skin lies inside."""
from game_base import *
clips = np.load(HERE + "/../drifter/cache/clips.npz"); PT = t_pose(); man = Mannequin(boots=0); par = {b[0][10:]: (b[1] or "")[10:] for b in BONES}
GT = {}          # the T-pose's own turns away from the rest pose, in world axes
for i, b in enumerate(BONES): u, s, v = np.linalg.svd(PT.A[i]); GT[b[0][10:]] = u @ v
def clip_pose(name, spread=0.):
    D = dict(zip(clips[name + "_n"], clips[name + "_D"])); G = {}
    for b in BONES: n = b[0][10:]; G[n] = (D[n] @ GT[n]) if n in D else G[par[n]] @ GT[par[n]].T @ GT[n]
    if spread:
        for s, k in (("Left", 1), ("Right", -1)):
            fwd = G["Spine2"] @ np.array([0, -1., 0]); M = rot(fwd, spread * k)          # raises the arm sideways, seen from his chest
            for n in list(G):
                if n.startswith(s) and ("Arm" in n or "Hand" in n): G[n] = M @ G[n]
    return Pose(BONES, turns={n: (G[par[n]].T if par[n] else np.eye(3)) @ g_ for n, g_ in G.items()}, stretch=STRETCH, scale=joints.SCALE, lift=joints.LIFT)
arm = man.W[:, [i for i, n in enumerate(NAMES) if "ForeArm" in n or "Hand" in n]].sum(1) + man.W[:, [IX["LeftArm"], IX["RightArm"]]].sum(1); tr = man.t[(arm[man.t] < .35).all(1)]; low = np.nonzero(man.W[:, [i for i, n in enumerate(NAMES) if "ForeArm" in n or "Hand" in n]].sum(1) > .6)[0]
if __name__ == "__main__":
    for sp_ in [float(a) for a in sys.argv[1:]] or [0., 6., 10.]:
        o = []
        for n in ("idle", "walk", "walk3", "walk5", "run", "run3", "sneak", "sneak3", "crouch", "side", "swing", "swing2", "swing3"):
            x = man.at(clip_pose(n, sp_)); d = kit.SDF(x, tr, h=.008)(x[low]) if False else None; B = kit.BVH(x, tr); ti, bc, dist = B.closest(x[low]); c = np.einsum("nk,nkj->nj", bc, x[tr[ti]]); nn = np.cross(x[tr[ti][:, 1]] - x[tr[ti][:, 0]], x[tr[ti][:, 2]] - x[tr[ti][:, 0]]); s = np.einsum("nj,nj->n", x[low] - c, nn) / np.maximum(np.linalg.norm(nn, axis=1), 1e-12); s = np.where(s < 0, -np.linalg.norm(x[low] - c, axis=1), np.linalg.norm(x[low] - c, axis=1)); o.append("%s %.0f/%.0f%%" % (n, 1e3 * s.min(), 100 * (s < 0).mean()))
        print("spread %4.1f  deepest mm / share inside:  " % sp_ + "  ".join(o), flush=True)
