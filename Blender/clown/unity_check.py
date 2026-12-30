"""compares bone places dumped from Unity with cache/export.npz.  python unity_check.py <bones.csv> [--exp=export]
bones.csv: clip,frame,bone,x,y,z   one line per bone and frame, world metres with the root at 0, not turned, scale 1; frames at 30 fps. Clip names as in the file names (Idle, Patrol, ...)
Blender (x, y, z) -> Unity (-x, z, -y). Body, face and mallet should agree to 2 or 3 mm (Unity's key reduction); chains only while no script moves them"""
import csv, sys, os
import numpy as np
def group(b): return "mallet" if b in ("Mallet", "LeftGrip") else "body" if b.startswith("mixamorig:") or b.endswith("Twist") else "face" if b in ("Jaw", "EyeL", "EyeR") else "ruffle" if b.startswith("Ruffle") else "hanging"
if __name__ == "__main__":
    o = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--")); src = [a for a in sys.argv[1:] if not a.startswith("--")][0]; E = np.load(os.path.dirname(os.path.abspath(__file__)) + "/cache/%s.npz" % o.get("exp", "export")); ix = {str(n): i for i, n in enumerate(E["names"])}; H = {k[:-2]: E[k] for k in E.files if k.endswith("_H")}; w = {}; n = {}; lost = set()
    for r in csv.reader(open(src)):
        if len(r) < 6 or r[0] == "clip": continue
        c, f, b = r[0].split("@")[-1], int(float(r[1])), r[2]
        if b not in ix or c not in H: lost.add(b if b not in ix else c); continue
        h = H[c][min(f, len(H[c]) - 1), ix[b]]; e = np.linalg.norm(np.array([float(v) for v in r[3:6]]) - (-h[0], h[2], -h[1])); k = (group(b), c); n[k] = n.get(k, 0) + 1
        if e > w.get(k, (-1,))[0]: w[k] = (e, b, f)
    for k in sorted(w): e, b, f = w[k]; print("%-8s %-8s %8.2f mm  %s frame %d   (%d compared)%s" % (*k, e * 1000, b, f, n[k], "   LOOK" if e > .003 and k[0] != "hanging" else ""))
    if lost: print("not in the export:", sorted(lost))
    if not w: raise SystemExit("nothing to compare in " + src)
