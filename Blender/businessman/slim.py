"""Takes the flare out of the trouser legs: below the knee every leg is drawn in sideways round its own middle, then pushed back out of shoes and socks.    python slim.py
Reads cache/trousers_full.npz (the draped trousers; made from cache/trousers.npz the first time or after a new drape) and writes cache/trousers.npz. Run it after trousers.py and before cloth_tex.py."""
import os, sys, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/kit"); sys.path.append(HERE + "/../drifter")
import kit
from surf import adjacency
import scipy.sparse as sp
F, T = HERE + "/cache/trousers_full.npz", HERE + "/cache/trousers.npz"
Z = np.array([.0, .05, .10, .14, .18, .22, .26, .30, .36, .42, .47]); WIDE = np.array([.114, .117, .119, .117, .116, .116, .117, .119, .119, .122, 9.])          # how wide a leg may be at each height
def width(p, z0, half=.009):
    q = p[np.abs(p[:, 2] - z0) < half, 0]; return (q.max(), q.min()) if len(q) > 8 else (np.nan, np.nan)
def main():
    d = dict(np.load(T if "slim" not in np.load(T).files else F))
    if "slim" not in np.load(T).files: shutil.copy(T, F)
    sh = np.load(HERE + "/cache/shoes_a.npz"); pid, wid = d["pid"], d["wid"]; names = [str(n) for n in d["names"]]; M, _ = adjacency(d["tris"], len(d["co"])); D = sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
    for pose in ("co", "stand"):
        x = d[pose].copy(); B = kit.BVH(sh[pose].astype(float), sh["tris"]); ns = kit.vertex_normals(sh[pose].astype(float), sh["tris"])
        for s in "lr":
            i = np.unique(wid[(pid == names.index("front_" + s)) | (pid == names.index("back_" + s))]); p = x[i]; z = np.linspace(.03, .50, 48); w = np.array([width(p, a) for a in z]); c, b = w.mean(1), w[:, 0] - w[:, 1]; k = np.minimum(1, np.interp(z, Z, WIDE) / b); g = np.exp(-np.linspace(-2, 2, 9) ** 2); g /= g.sum(); f = lambda a: np.convolve(np.pad(a, 4, "edge"), g, "valid"); k = f(f(k)); c = f(c); m = p[:, 2] < .50; h = p[m, 2]; q = p.copy(); q[m, 0] = np.interp(h, z, c) + (p[m, 0] - np.interp(h, z, c)) * np.interp(h, z, k)
            x[i] = q; print(pose, s, "drawn in to", np.round(k[::6], 2))
        low = np.nonzero((x[:, 2] < .34) & (np.abs(x[:, 0]) > .04))[0]; move = np.zeros_like(x); t, b, _ = B.closest(d[pose][low].astype(float)); tr = sh["tris"][t]; n = (ns[tr] * b[..., None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True); gap = np.clip(((d[pose][low] - (sh[pose].astype(float)[tr] * b[..., None]).sum(1)) * n).sum(1), .0012, .0035) - .01 * np.clip((x[low, 2] - .312) / .02, 0, 1)          # no further off than he wore them; the collider ends at z .33
        for r in range(34):
            t, b, _ = B.closest(x[low] + move[low]); tr = sh["tris"][t]; on = (sh[pose].astype(float)[tr] * b[..., None]).sum(1); n = (ns[tr] * b[..., None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True); e = ((x[low] + move[low] - on) * n).sum(1); need = np.clip(gap - e, 0, .02); need[np.linalg.norm(x[low] + move[low] - on, axis=1) > .03] = 0; need = np.minimum(need, .004) * (1 - np.clip((x[low, 2] - .306) / .016, 0, 1)) * ((np.abs(n[:, 2]) < .5) | (x[low, 2] < .20)); move[low] += n * need[:, None]          # the lid of the collider pushes nothing
            if r < 24:
                for _ in range(6 if r < 14 else 1): move = .5 * move + .5 * (D @ move)
        soft = move.copy(); g = np.clip((x[:, 2] - .255) / .03, 0, 1)[:, None] * (x[:, 2] < .42)[:, None]
        for _ in range(60): soft = .5 * soft + .5 * (D @ soft)
        move += g * (soft - move); x += move; print("  pushed out of the shoes by at most %.1f mm, still inside: %d points" % (1e3 * np.linalg.norm(move, axis=1).max(), (e < 0).sum())); d[pose] = x
        for s in "lr": i = np.unique(wid[(pid == names.index("front_" + s)) | (pid == names.index("back_" + s))]); print("  ", s, [(z, round(float(np.subtract(*width(x[i], z))), 3)) for z in (.05, .10, .14, .18, .22, .30, .36, .42)])
    d["slim"] = np.array(1); np.savez(T, **d)
main()
