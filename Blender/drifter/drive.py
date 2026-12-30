"""The rule that switches the clothes' correction shapes on and off, and what it does to the mesh. Needs numpy only, so Blender can use it too.

Every shape listens to ONE bone. Take the bone's direction in the T-pose (`rest`), turn it with the bone, look at it from the bone or part of the body named in `frame`
(as if that one still stood in the T-pose), and measure how far it points along `key` (a dot product, -1..1). At `off` the shape is out, at `on` fully in, straight between."""
import numpy as np
SAYS = ("Correction shapes of the clothes. Each frame, for every entry of `shapes`: d = Inverse(turn[frame]) * (turn[bone] * rest); weight = clamp01((dot(d, key) - off) / (on - off)). "
        "turn[b] is the world rotation of bone b away from the T-pose the mesh is bound in (now * Inverse(bind)). Axes: x = his left, y = behind him, z = up (Unity, with him facing +z: x -> -x, y -> -z, z -> y). "
        "Weights are 0..1 (Unity's SetBlendShapeWeight wants 0..100). Shapes add up; left and right may be on together. The shapes sit on the Body and the Arms mesh; one that is on both must get the same weight on both, one that a mesh lacks does not touch it.")
def weights_of(drive, R):
    """{shape: 0..1} for the bones' world turns R = {bone: 3x3 turn away from the T-pose}"""
    o = {}
    for s in drive["shapes"]: d = R[s["frame"]].T @ (R[s["bone"]] @ np.asarray(s["rest"], float)); o[s["name"]] = float(np.clip((d @ np.asarray(s["key"], float) - s["off"]) / (s["on"] - s["off"]), 0, 1))
    return o
def shaped(G, R):
    """for every part its positions and normals in the bind pose with the shapes in that belong to these turns; R as above or a list in the order of G["names"]"""
    dr = G.get("drive")
    if not dr: return [(p["xt"], p["nt"]) for p in G["parts"]]
    if not isinstance(R, dict): R = {n.replace("mixamorig:", ""): r for n, r in zip(G["names"], R)}
    w = {k: v for k, v in weights_of(dr, R).items() if v > 0}; out = []
    for p in G["parts"]:
        x, n = p["xt"], p["nt"]
        for k, (i, dx, dn) in p.get("fit", {}).items():
            if k in w: x = x.copy() if x is p["xt"] else x; n = n.copy() if n is p["nt"] else n; x[i] += w[k] * dx; n[i] += w[k] * dn
        out.append((x, n))
    return out
