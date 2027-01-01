"""Quick clay look at the head while shape() in face.py is being tuned: front, 3/4 and profile beside another head.   python tools/face_look.py <tag> [folder with head_hi.npz and head_ball.npz]"""
import sys, os, subprocess; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/"); sys.path.insert(0, H); import numpy as np, look
def run(tag, src):
    d = np.load(src + "/head_ball.npz"); b = look.S + "/%s_ball.npz" % tag; np.savez(b, co=d["real"] if "real" in d.files else d["co"], tris=d["tris"], col=d["col"]); look.look(tag, 1.560, .29, "f,q,r", [src + "/head_hi.npz", b + ":col:.2"], y=-.07, w=.82, res=760, samples=12)
if __name__ == "__main__": run(sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else H + "/cache").replace("\\", "/"))
