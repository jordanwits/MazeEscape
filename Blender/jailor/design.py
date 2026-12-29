"""Shapes that several parts have to agree on. HEAD SPACE = unit-scale rest space of the base body (face towards -y, z up);
everything in it is rigid on the Head bone and is about 1.72 times larger in the world."""
import numpy as np
import body

HEAD_K = body.JPose({}).A[body.IX["Head"]][0, 0]          # rest metres -> world metres on the head
EYE = np.array([0.0326, -0.1218, 1.5737])                  # his left eye centre, head space
# the iron cage: outside surface of its bars, head space
CAGE_C = np.array([0.0, -0.070]); CAGE_Z = (1.4480, 1.6480)       # axis (x, y); lowest band's lower edge, top of the uprights
CAGE_BANDS = (1.6260, 1.5310, 1.4600)                              # centre heights of the three riveted bands: brow, nose, under the chin

def cage(th, z):
    """point on the cage surface: th = 0 straight ahead, +90 deg = his left temple; z in head space. Returns (n,3)"""
    th, z = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float)); u = np.clip((z - CAGE_Z[0]) / (CAGE_Z[1] - CAGE_Z[0]), -.2, 1.2)
    a = .0890 + .0080 * np.sin(np.pi * np.clip(u, 0, 1)) - .0060 * np.clip(.25 - u, 0, None) / .25      # half width
    b = .1400 + .0100 * np.sin(np.pi * np.clip(u, 0, 1)) - .0200 * np.clip(u - .70, 0, None) / .30      # reach ahead of the axis (front at y about -.215)
    e = .84; s, c = np.sin(th), np.cos(th); return np.stack([CAGE_C[0] + a * np.sign(s) * np.abs(s) ** e, CAGE_C[1] - b * np.sign(c) * np.abs(c) ** e, z], -1)

def hood_form(rings=60, segs=96, gap=.012):
    """closed smooth shell (co, tris) in head space round skull + cage, what the hood is draped over: never the bars themselves"""
    z = np.linspace(1.40, 1.725, rings); th = np.linspace(-np.pi, np.pi, segs, endpoint=False); P = []
    for h in z:
        f = cage(th, np.clip(h, *CAGE_Z)); top = np.clip((h - 1.640) / .085, 0, 1); k = np.sqrt(np.clip(1 - top ** 2, 0, 1)); back = np.cos(th) < 0
        p = f.copy(); p[back, 1] = CAGE_C[1] - .135 * np.cos(th[back]); p[:, 2] = h; c = np.array([0, -.045, h]); d = p - c; r = np.linalg.norm(d, axis=1, keepdims=True); P.append(c + d * (k * (r + gap) / r))
    P = np.concatenate(P); t = []
    for i in range(rings - 1):
        for j in range(segs): a, b = i * segs + j, i * segs + (j + 1) % segs; t += [(a, b, b + segs), (a, b + segs, a + segs)]
    n = len(P); P = np.concatenate([P, [[0, -.045, z[0]], [0, -.045, z[-1]]]]); t += [(n, (j + 1) % segs, j) for j in range(segs)] + [(n + 1, (rings - 1) * segs + j, (rings - 1) * segs + (j + 1) % segs) for j in range(segs)]
    return P, np.array(t, np.int32)

def head_to(P, x):
    """head space -> world space of a pose"""
    i = body.IX["Head"]; return np.asarray(x) @ P.A[i].T + P.t[i]

# iron on the limbs: (bone, distance from the bone's head as a share of its length, height of the ring in WORLD metres)
SHACKLES = {"wrist": ("ForeArm", .90, .070), "ankle": ("Leg", .88, .085)}
STRAPS = ("ForeArm", .48, .80)          # leather bands on the forearm between these shares
WRAPS = ("Leg", .20, .86)               # wound cloth on the calf between these shares; the ankle shackle sits on its lower end
