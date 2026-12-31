"""Her chest under a uniform top: the natural shape of the base body, held up and together a little as a bra does. Done once on the base levels, so clothes, skin and weights all agree.
FLAT: 0 = as the base body, 1 = smoothed away (.36 was the first version, too flat for the user). LIFT_, IN: metres (unit scale)."""
import os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, H + "/kit")
import kit; from sculpt import Clay, ss; from body import tris_of
F = os.environ.get("NURSE_BASE", H + "/cache") + "/base_L%d.npz"; FLAT, LIFT_, IN = .0, .019, .021
if "chest" in np.load(F % 1).files: sys.exit("already done; run s0b_match.py first to start again")
d = [dict(np.load(F % i)) for i in range(4)]; c = Clay(d[1]["co"], tris_of(d[1])); x0 = c.co.copy(); x, y, z = x0.T
m = ss((-.055 - y) / .03) * ss((z - 1.03) / .12) * ss((1.335 - z) / .07) * ss((.165 - np.abs(x)) / .03); c.smooth(m, 420, .6); S = c.co - x0; D = S * FLAT
full = np.clip(np.linalg.norm(S, axis=1) / np.linalg.norm(S, axis=1).max(), 0, 1); full = c.blur(full, 12) if hasattr(c, "blur") else full; D[:, 2] += LIFT_ * full; D[:, 0] -= IN * np.sign(x) * full * ss(np.abs(x) / .034)
g = lambda v, at, w: np.exp(-((v - at) / w) ** 2); D[:, 1] += .0095 * g(x, 0, .0065) * g(z, 1.221, .055) * ss((-.06 - y) / .02)          # a soft line down the middle, where the V of the top ends
# athletic build: a slimmer, firmer waist, a slightly broader upper back and firmer shoulders (joints stay where they are)
trunk = ss((.185 - np.abs(x)) / .02); N = kit.vertex_normals(x0, c.tris); w_ = g(z, 1.050, .085) * trunk; D[:, 0] -= .062 * x * w_; D[:, 1] -= .035 * (y + .02) * w_
lat = g(z, 1.225, .060) * ss((np.abs(x) - .085) / .05) * ss((y + .055) / .05); D += N * (.0055 * lat)[:, None]; delt = g(np.abs(x), .172, .030) * g(z, 1.292, .045); D += N * (.0045 * delt)[:, None]; trap = g(np.abs(x), .055, .035) * g(z, 1.345, .035) * ss((y + .01) / .03); D += N * (.0025 * trap)[:, None]
b = kit.BVH(x0, c.tris)
for i in range(4):
    t, w, _ = b.closest(d[i]["co"]); v = np.einsum("nk,nkj->nj", w, D[c.tris[t]]); d[i]["co"] = (d[i]["co"] + v).astype(np.float32); d[i]["chest"] = 1; np.savez(F % i, **d[i])
print("chest moved by at most %.0f mm" % (1e3 * np.linalg.norm(D, axis=1).max()))
