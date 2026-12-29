"""Read Unity generic .anim (YAML) + prefab transform tree, forward-kinematics to world joints.
Output axes are converted to Blender world: X = his left, -Y = forward, Z = up, metres, root scale NOT applied.
Unity (x,y,z) -> Blender (-x,-z,y)."""
import re, numpy as np
NUM = r"[-+0-9.eEInfity]+"
def parse_anim(path):
    L = open(path, encoding="utf8").read().split("\n"); sec = None; cur = None; out = dict(rot={}, pos={}, scl={}, eul={}); meta = {}; val = {"m_RotationCurves:": "rot", "m_PositionCurves:": "pos", "m_ScaleCurves:": "scl", "m_EulerCurves:": "eul"}
    events = []; inev = False
    for s in L:
        m = re.match(r"^  (m_\w+:)(.*)$", s)
        if m:
            sec = val.get(m.group(1)); cur = None; inev = m.group(1) == "m_Events:"
            if m.group(1) in ("m_SampleRate:", "m_Name:"): meta[m.group(1)[2:-1]] = m.group(2).strip()
            continue
        if inev: events.append(s.strip())
        m = re.match(r"^    (m_StartTime|m_StopTime|m_LoopTime): (\S+)", s)
        if m: meta[m.group(1)[2:]] = float(m.group(2))
        if sec is None: continue
        if s.startswith("  - curve:"): cur = []; continue
        t = s.strip()
        if t.startswith("time:"): cur.append([float(t[5:])])
        elif t.startswith(("value:", "inSlope:", "outSlope:")) and "{" in t: cur[-1].append([float(x.split(":")[1]) for x in t[t.index("{") + 1:t.index("}")].split(",")])
        elif t.startswith("path:"): out[sec][t[5:].strip()] = cur
    meta["events"] = [e for e in events if "functionName" in e or "time" in e]; return out, meta
def ev(keys, t):
    T = np.array([k[0] for k in keys]); V = np.array([k[1] for k in keys]); I = np.array([k[2] for k in keys]); O = np.array([k[3] for k in keys])
    t = np.clip(t, T[0], T[-1]); i = np.clip(np.searchsorted(T, t, "right") - 1, 0, max(len(T) - 2, 0))
    if len(T) == 1: return np.repeat(V[:1], len(t), 0)
    d = (T[i + 1] - T[i])[:, None]; u = (t - T[i])[:, None] / d; h = lambda a: a
    out = (2*u**3 - 3*u**2 + 1) * V[i] + (u**3 - 2*u**2 + u) * d * O[i] + (-2*u**3 + 3*u**2) * V[i + 1] + (u**3 - u**2) * d * I[i + 1]
    bad = ~np.isfinite(out); out[bad] = V[i][bad]; return out
def q2m(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True); x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(q.shape[:-1] + (3, 3))
def parse_prefab(path):
    docs = re.split(r"^--- ", open(path, encoding="utf8").read(), flags=re.M); go = {}; tr = {}
    for d in docs:
        m = re.match(r"!u!(\d+) &(-?\d+)", d)
        if not m: continue
        c, i = m.groups()
        if c == "1": go[i] = re.search(r"m_Name: (.*)", d).group(1).strip()
        if c == "4":
            v = lambda k: [float(x.split(":")[1]) for x in re.search(k + r": \{(.*?)\}", d).group(1).split(",")]
            tr[i] = dict(go=re.search(r"m_GameObject: \{fileID: (-?\d+)", d).group(1), p=v("m_LocalPosition"), q=v("m_LocalRotation"), s=v("m_LocalScale"), f=re.search(r"m_Father: \{fileID: (-?\d+)", d).group(1))
    order = []; 
    def walk(i, path, par):
        n = go[tr[i]["go"]]; pth = (path + "/" + n) if path else (n if par is not None else ""); k = len(order); order.append(dict(name=n, path=pth if par is not None else "", parent=par, **{q: tr[i][q] for q in "pqs"}))
        for j in tr:
            if tr[j]["f"] == i: walk(j, "" if par is None else pth, k)
    root = [i for i in tr if tr[i]["f"] == "0" or tr[i]["f"] not in tr][0]; walk(root, "", None); return order
C = np.array([[-1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
def fk(order, clip, times):
    n = len(times); P = np.empty((n, len(order), 3)); R = np.empty((n, len(order), 3, 3))
    for k, o in enumerate(order):
        if o["parent"] is None: P[:, k] = 0; R[:, k] = np.eye(3); continue
        p = ev(clip["pos"][o["path"]], times) if clip and o["path"] in clip["pos"] else np.repeat([o["p"]], n, 0); q = ev(clip["rot"][o["path"]], times) if clip and o["path"] in clip["rot"] else np.repeat([o["q"]], n, 0); par = o["parent"]
        R[:, k] = R[:, par] @ q2m(np.array(q)); P[:, k] = P[:, par] + np.einsum("nij,nj->ni", R[:, par], np.array(p))
    return P @ C.T, C @ R @ C.T
