"""Quick sheet of all solved grips without Blender: every grip from four sides (thumb's side, into the palm, little finger, fingertips), each finger in its own colour (thumb red, index orange, middle green, ring blue, little violet).
    python holds_sheet.py out.png [name ...] [--res=250]          the pictures of the finished look come from holds_show.py"""
import sys
R = int(next((a[6:] for a in sys.argv if a.startswith("--res=")), 250)); A = [a for a in sys.argv[1:] if not a.startswith("--")]; sys.argv = ["x"]
import numpy as np, holds as h, holds_items as HI, holds_look as L, holds_measure as M
rows = []; row = []
for n in A[1:] or [n for n in h.SPEC if h.load(n)]:
    r = h.load(n); H, y = h.skin_of(r); I = HI.item(h.SPEC[n]["item"], h.SPEC[n].get("scale", 1.)); x, t = I["x"] @ r["Rb"].T + r["pb"], I["t"]
    if r.get("on"): b = h.load(r["on"]); HR, yr = h.skin_of(b); x = np.r_[x, ((yr - b["pb"]) @ b["Rb"]) @ r["Rb"].T + r["pb"]]; t = np.r_[t, HR.t + len(I["x"])]
    c = y[H.lab < 16].mean(0); row += [(p, n if k == 0 else "") for k, p in enumerate(L.grip(H, y, (x, t), width=.24, res=R, at=c))]
    if len(row) == 8: rows.append(row); row = []
if row: rows.append(row)
L.sheet(rows, A[0]); print(A[0])
