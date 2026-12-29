"""compares bone positions dumped from Unity (bones.csv: clip,frame,bone,x,y,z) with cache/export.npz. python unity_check.py <bones.csv>"""
import numpy as np, csv, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); E = np.load(HERE + "/cache/export.npz"); N = [str(n) for n in E["names"]]; ix = {n: i for i, n in enumerate(N)}; w = {}
for c, f, b, x, y, z in csv.reader(open(sys.argv[1])):
    if b not in ix or c + "_H" not in E: continue
    h = E[c + "_H"][min(int(f), len(E[c + "_H"]) - 1), ix[b]]; e = np.linalg.norm(np.array([float(x), float(y), float(z)]) - np.array([-h[0], h[2], -h[1]])); k = (c, "body" if b.startswith("mix") or b == "CarryAttach" or b.endswith("Twist") else "hang")
    if e > w.get(k, (-1,))[0]: w[k] = (e, b, f)
for k, (e, b, f) in sorted(w.items(), key=lambda a: (a[0][1], a[0][0])): print("%-10s %-5s %7.2f mm  %s frame %s" % (*k, e * 1000, b, f))
