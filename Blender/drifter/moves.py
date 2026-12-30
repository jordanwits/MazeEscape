"""The game's idle clip under the talking face: every frame of it, read once from the project's Assets, played at any time, with the small nods and
turns of somebody who is speaking on top.
    python moves.py                  reads the clip into cache/idle_all.npz
    turns(names, times, voice)       world turn of every bone at each of these times
    posed(G, R)                      [(positions, normals)] of every part for one set of turns"""
import os, subprocess
import numpy as np
import drive
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); CLIP = "H:/Unity/Maze Escape/Assets/Prefabs/Enemies/Severance/SecurityGuard/SecurityGaurd@Idle.fbx"; FPS = 30.
def rot(ax, deg): ax = np.asarray(ax, float) / np.linalg.norm(ax); a = np.radians(deg); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def straight(M): u, _, v = np.linalg.svd(M); return u @ v

def read(step=6):
    """every sixth frame is plenty for a man who stands and breathes"""
    from view import BL
    ask = lambda parts, out: subprocess.run([BL, "--background", "--factory-startup", "--threads", "2", "--python", HERE + "/clips.py", "--", out, "i=%s@%s" % (CLIP, ",".join("%.6f" % p for p in parts))], capture_output=True, text=True).stdout
    o = ask([0], HERE + "/cache/idle_all.npz"); f0, f1 = map(int, o.split(" of ")[1].split(",")[0].split("-")); n = max(int(round((f1 - f0) / step)), 4); ask([k / n for k in range(n)], HERE + "/cache/idle_all.npz"); d = np.load(HERE + "/cache/idle_all.npz"); D = np.array([d["i" + (str(k + 1) if k else "") + "_D"] for k in range(n)]); names = d["i_n"]; d.close(); np.savez(HERE + "/cache/idle_all.npz", D=D, names=names, long=(f1 - f0) / FPS); print("idle clip: %d frames, %.1f s, %d of them kept, rest pose %s" % (f1 - f0 + 1, (f1 - f0) / FPS, n, "not a T-pose!" if "NOT A" in o else "T"))

def smooth(t, seed, slow):
    """a wandering value between -1 and 1 that never jumps"""
    r = np.random.default_rng(seed); p = r.uniform(0, 2 * np.pi, 3); return (np.sin(2 * np.pi * t / slow + p[0]) + .6 * np.sin(2 * np.pi * t / slow * 1.71 + p[1]) + .4 * np.sin(2 * np.pi * t / slow * 2.63 + p[2])) / 2

def turns(names, times, voice=None, start=0.):
    """names: the character's bones; voice: how loud he is at each time, 0..1"""
    d = np.load(HERE + "/cache/idle_all.npz"); D, own, long = d["D"], list(d["names"]), float(d["long"]); n = len(D); out = []; v = np.zeros(len(times)) if voice is None else np.asarray(voice, float)
    soft = np.array([(v * np.exp(-((times - t) / .16) ** 2)).sum() / np.exp(-((times - t) / .16) ** 2).sum() for t in times])          # nods follow the phrases, not the syllables
    names = [q.replace("mixamorig:", "") for q in names]; par = dict(Head=.62, Neck=.38)
    for t, s in zip(times, soft):
        q = ((t + start) / long % 1) * n; k = int(q) % n; f = q - int(q); R = {b: straight(D[k, i] * (1 - f) + D[(k + 1) % n, i] * f) for i, b in enumerate(own)}; nod = -5.5 - 3.2 * s + 1.6 * smooth(t, 3, 5.); turn = 4.5 * smooth(t, 5, 6.5); tilt = 1.8 * smooth(t, 7, 7.5)
        for b, w in par.items(): R[b] = rot((0, 0, 1), turn * w) @ rot((0, 1, 0), tilt * w) @ rot((1, 0, 0), nod * w) @ R[b]
        out.append([R.get(b) for b in names])
    return out

def posed(G, R):
    """skinning like poses.skin, correction shapes included, for turns given directly; bones the clip does not know hang on to their parent"""
    names = G["names"]; at = {q: k for k, q in enumerate(names)}; h0 = [np.array(G["heads"][q], float) for q in names]; A, P = [], []
    for k, q in enumerate(names):
        p = G["parents"][k]; p = at[p] if p else None; A.append(R[k] if R[k] is not None else A[p] if p is not None else np.eye(3)); P.append(P[p] + A[p] @ (h0[k] - h0[p]) if p is not None else h0[k].copy())
    A = np.array(A); t = np.array([b - a @ h for a, b, h in zip(A, P, h0)]); out = []
    for p, (xt, nt) in zip(G["parts"], drive.shaped(G, A)): M = np.einsum("vb,bij->vij", p["W"], A); x = np.einsum("vij,vj->vi", M, xt) + p["W"] @ t; n = np.einsum("vij,vj->vi", M, nt); out.append((x, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)))
    return out, A, t

def put(M, G, R):
    """into Blender's meshes, as poses.apply does"""
    S, _, _ = posed(G, R)
    for g, (ob, ps, o, W) in M.items(): i = [k for k, q in enumerate(G["parts"]) if q["group"] == g]; ob.data.vertices.foreach_set("co", np.concatenate([S[k][0] for k in i]).astype(np.float32).ravel()); ob.data.normals_split_custom_set_from_vertices(np.concatenate([S[k][1] for k in i]).astype(np.float32)); ob.data.update()

if __name__ == "__main__": read()
