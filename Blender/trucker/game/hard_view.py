"""view.py for the hard parts while brows.py is missing in this folder (show.py imports it): same arguments, own mesh and maps as defaults.
    python hard_view.py tag z height views [--light=studio|game --pose= --pkl= --tex= --clay= --res= --w= --x= --y=]"""
import os, sys, view
S = view.S; HERE = view.HERE; SH = S + "/hard/shim"; os.makedirs(SH, exist_ok=True); open(SH + "/show.py", "w").write('import sys\nsys.path += ["%s"]\n__file__ = "%s/show.py"\nexec(compile(open(__file__, encoding="utf8").read(), __file__, "exec"))\n' % (HERE + ("" if os.path.exists(HERE + "/brows.py") else "/../../nurse/game"), HERE))
a = sys.argv[1:]; kw = {}
while a and a[-1].startswith("--"): k, v = a.pop()[2:].split("=", 1); kw[k] = v
f = {k: float(kw[k]) for k in ("x", "y", "w", "dist") if k in kw}; f["res"] = int(kw.get("res", 800)); C = view.cams(a[0], float(a[1]), float(a[2]), a[3], light=kw.get("light", "studio"), **f)
for c in C: q = S + "/r/%s.png" % c["name"]; os.path.exists(q) and os.remove(q)
view.HERE = SH; view.run(dict(out=S + "/r", tex=kw.get("tex", S + "/hard/tex"), pose=kw.get("pose", "A"), samples=int(kw.get("samples", 24)), clay=int(kw.get("clay", 0)), denoise=1, pkl=kw.get("pkl", HERE + "/cache/game_hard.pkl"), term=1., term2=0., hipoly=0, wire=float(kw.get("wire", 0)), cyc=0, cams=C), S + "/%s.json" % a[0], at_once=2)
import cv2, numpy as np
cv2.imwrite(S + "/r/%s.png" % a[0], np.hstack([cv2.imread(S + "/r/%s.png" % c["name"]) for c in C])); print(S + "/r/%s.png" % a[0])
