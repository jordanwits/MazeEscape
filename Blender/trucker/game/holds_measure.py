"""Exact numbers of a grip out of the bare meshes: no distance grid, nothing of the solver. Everything handed in stands in one frame, metres in, millimetres and degrees out"""
import numpy as np
from holds_items import Surface, inside
FING = ("Thumb", "Index", "Middle", "Ring", "Pinky")
def closed(y, t):
    """the mesh with its open end (the wrist) shut by a fan, so that inside and outside mean something"""
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, i, c = np.unique(e, axis=0, return_index=True, return_counts=True); E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])[i[c == 1]]; m = y[np.unique(E)].mean(0) if len(E) else y[0]; return np.r_[y, m[None]], np.r_[t, np.c_[E[:, 1], E[:, 0], np.full(len(E), len(y))]] if len(E) else t
def winding(x, t, q):
    """how often the mesh goes round each point: about 1 inside, about 0 outside, also where the mesh has holes"""
    o = np.zeros(len(q)); A, B, C = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    for i in range(0, len(q), 64): p = q[i:i + 64, None]; a, b, c = A - p, B - p, C - p; la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c)); o[i:i + 64] = np.arctan2((a * np.cross(b, c)).sum(2), la * lb * lc + (a * b).sum(2) * lc + (b * c).sum(2) * la + (c * a).sum(2) * lb).sum(1) / (2 * np.pi)
    return abs(o)
def signed(S, x, t, q):
    """three rays say what is inside; the item meshes are not all closed, so where the rays disagree or the point would be deep the winding number decides"""
    d, w, f = S.near(q); s = np.zeros(len(q), bool); k = np.nonzero(d < .03)[0]; v = inside(x, t, q[k], 0); s[k] = v >= 2; k = k[(v > 0) & ((v < 3) | (d[k] > .001))]; s[k] = winding(x, t, q[k]) > .5; return np.where(s, -d, d), w, f
def dense(y, t, lab, keep):
    """corners, middles of the edges and of the faces of the triangles whose corners all carry one of the labels; with the label of the first corner"""
    k = np.isin(lab[t], keep).all(1); q = t[k]; return np.concatenate([y[q].reshape(-1, 3), y[q].mean(1), (y[q[:, 0]] + y[q[:, 1]]) / 2, (y[q[:, 1]] + y[q[:, 2]]) / 2, (y[q[:, 2]] + y[q[:, 0]]) / 2]), np.concatenate([lab[q].ravel(), lab[q[:, 0]], lab[q[:, 0]], lab[q[:, 1]], lab[q[:, 2]]])
def measure(y, t, lab, pads, palm, x, tt, fist=False, core=None, held=None):
    """y, t, lab = the hand and which bone every corner belongs to (0 hand, 1-15 thumb..little, 16 forearm); pads[finger] = corners of the pad of its end link, palm = corners of the palm, core = those of them that hang on the hand alone, not on the roots of the fingers; x, tt = the item, held = the same without loose parts, for the gaps"""
    S = Surface(x, tt, .0015); o = {}; q, l = dense(y, t, lab, range(16)); d, _, _ = signed(S, x, tt, q); o["deepest_mm"] = max(0., -1e3 * d.min()); o["deepest_at"] = "hand" if l[d.argmin()] == 0 else FING[(l[d.argmin()] - 1) // 3] + str((l[d.argmin()] - 1) % 3 + 1)
    cy, ct = closed(y, t); lo, hi = y.min(0) - .002, y.max(0) + .002; w = S.p[((S.p > lo) & (S.p < hi)).all(1)]          # thin edges of the item can slip in between the corners of the hand
    if len(w): v = inside(cy, ct, w); o["item_in_hand_mm"] = 1e3 * float(Surface(y, t, .003).near(w[v])[0].max()) if v.any() else 0.
    else: o["item_in_hand_mm"] = 0.
    if held is not None: x, tt = held; S = Surface(x, tt, .0015); d, _, _ = signed(S, x, tt, q)
    o["gap_mm"] = {f: max(0., 1e3 * float(d[(l == 2 + 3 * i) | (l == 3 + 3 * i)].min())) for i, f in enumerate(FING)}; dp = {f: signed(S, x, tt, y[pads[f]])[0] for f in FING}; o["pad_gap_mm"] = {f: max(0., 1e3 * float(v.min())) for f, v in dp.items()}; dh = signed(S, x, tt, y[palm])[0]; o["palm_gap_mm"] = max(0., 1e3 * float(dh.min())); o["hollow_mm"] = None if core is None else max(0., 1e3 * float(signed(S, x, tt, y[core])[0].min()))
    def press(p, dp):
        i = p[np.argsort(dp)[:5]]; e = 8e-4; g = np.stack([signed(S, x, tt, y[i] + e * k)[0] - signed(S, x, tt, y[i] - e * k)[0] for k in np.eye(3)], 1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12); g = g.mean(0); return -g / max(np.linalg.norm(g), 1e-12)
    P = {f: press(pads[f], dp[f]) for f in FING if dp[f].min() < .003}; o["pad_press"] = {f: v.tolist() for f, v in P.items()}; m = [v for f, v in P.items() if f != "Thumb"]          # which way each fingertip pushes
    if fist:          # round a bar the fingertips come almost back to the thumb; what holds against it are the middle links
        m = []
        for i in range(1, 5): p = np.nonzero(lab == 2 + 3 * i)[0]; e = signed(S, x, tt, y[p])[0]; m += [press(p, e)] if e.min() < .003 else []
    o["opposition_deg"] = float(np.degrees(np.arccos(np.clip(P["Thumb"] @ np.mean(m, 0) / np.linalg.norm(np.mean(m, 0)), -1, 1)))) if m and "Thumb" in P else None
    a, _ = dense(y, t, lab, (2, 3)); k = np.isin(lab[t], range(4, 16)).all(1); o["thumb_clear_mm"] = 1e3 * float(Surface(y, t[k], .002).near(a)[0].min()); worst = 0.
    for i, f in enumerate(FING):          # finger against finger and against the palm: how far one end sinks into the next. The winding number confirms it: beside the sharp fold of a bent joint the nearest face can look away from a point that is outside
        a, _ = dense(y, t, lab, (2 + 3 * i, 3 + 3 * i)); k = np.isin(lab[t], [b for b in range(16) if not 1 + 3 * i <= b <= 3 + 3 * i]).all(1); T = Surface(y, t[k], .002); d_, w, j = T.near(a); s = ((a - w) * T.n[j]).sum(1); h = (s < 0) & (d_ < .006); h[h] = winding(*closed(y, t[k]), a[h]) > .5; worst = max(worst, 1e3 * float(-s[h].min()) if h.any() else 0.)
    o["fingers_through_hand_mm"] = worst; return o
