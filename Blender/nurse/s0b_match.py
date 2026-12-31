"""Puts the female base body into the vertex order of the Drifter's male one. Both come from the same mesh, but some faces start at another corner.
Afterwards every vertex number, landmark and face list worked out for him is valid for her as well."""
import os, shutil
import numpy as np
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); M = H + "/../drifter/cache/base_L%d.npz"; F = os.environ.get("NURSE_BASE", H + "/cache") + "/base_L%d.npz"; R = H + "/cache/raw_L%d.npz"
for lv in range(4):
    if not os.path.exists(R % lv): shutil.move(F % lv, R % lv)
a0, b0 = np.load(M % 0), np.load(R % 0); st, tot = a0["start"], a0["total"]; assert (tot == b0["total"]).all()
A = np.zeros((len(st), 2, 3)); al, bl = a0["uv"], b0["uv"]          # per face: his uv -> her uv, corners matched by the best rotation
for f in range(len(st)):
    n = tot[f]; p, q = al[st[f]:st[f] + n].astype(float), bl[st[f]:st[f] + n].astype(float); r = min(range(n), key=lambda k: np.abs(np.roll(q, -k, 0) - q.mean(0) - p + p.mean(0)).sum()); A[f] = np.linalg.lstsq(np.c_[p, np.ones(n)], np.roll(q, -r, 0), rcond=None)[0].T
face0 = np.repeat(np.arange(len(st)), tot)
for lv in range(4):
    a, b = np.load(M % lv), np.load(R % lv); k = 1 if lv == 0 else 4 ** lv; own = face0 if lv == 0 else np.repeat(np.arange(len(st)), tot * 4 ** (lv - 1) * 4)
    assert len(own) == len(a["loops"]), (len(own), len(a["loops"]))
    u = np.einsum("nij,nj->ni", A[own], np.c_[a["uv"].astype(float), np.ones(len(own))]); d, i = cKDTree(np.c_[b["uv"], own * 10.]).query(np.c_[u, own * 10.]); m = np.full(len(a["co"]), -1); m[a["loops"]] = b["loops"][i]; bad = (m[a["loops"]] != b["loops"][i]).sum()
    if bad:          # tiny faces: pair their corners one to one instead of by the nearest
        from scipy.optimize import linear_sum_assignment
        for f in np.unique(own[m[a["loops"]] != b["loops"][i]]): j = np.nonzero(own == f)[0]; q = j - j[0]; va, vb = np.unique(a["loops"][j]), np.unique(b["loops"][j]); D = np.full((len(va), len(vb)), 1e3); dd = np.linalg.norm(u[j][:, None] - b["uv"][j][None], axis=2); np.minimum.at(D, (np.searchsorted(va, a["loops"][j])[:, None], np.searchsorted(vb, b["loops"][j])[None]), dd); r, c = linear_sum_assignment(D); m[va[r]] = vb[c]
    co = b["co"][m]; np.savez(F % lv, co=co, loops=a["loops"], start=a["start"], total=a["total"], uv=a["uv"], face_set=a["face_set"])
    s = np.linalg.norm(co[a["loops"]] - co[np.roll(a["loops"].reshape(-1, 4), -1, 1).ravel()] if (a["total"] == 4).all() else 0, axis=-1) if (a["total"] == 4).all() else np.zeros(1)
    print("L%d uv error max %.5f, points used once %s, disagreeing corners %d, longest edge %.1f mm" % (lv, d.max(), len(np.unique(m)) == len(m), bad, s.max() * 1e3))
