"""view.py tag z height views [--tex=dir --light= --pose= --w= --res= --x= --y= --samples= --clay=1]   textured look at the game mesh"""
import sys, json, math, os, subprocess
S = "C:/Users/jorda/AppData/Local/Temp/claude/s/251726149177/scratchpad"; HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); BL = "H:/blender/blender.exe"
A = dict(f=0, q=35, r=-90, l=90, b=180, k=145, p=-35, o=-145, n=-65)
def away():
    """seconds since anybody touched mouse or keyboard"""
    import ctypes
    class L(ctypes.Structure): _fields_ = [("s", ctypes.c_uint), ("t", ctypes.c_uint)]
    l = L(); l.s = 8; ctypes.windll.user32.GetLastInputInfo(ctypes.byref(l)); return ((ctypes.windll.kernel32.GetTickCount() - l.t) & 0xffffffff) / 1000
def level(): return "0" if away() > 600 else "5"          # with nobody at the computer a fair share of the processor, else out of the way
def card_free():
    """True if nobody has been at the computer for ten minutes and the graphics card has room. Then a picture takes seconds there and the processor stays free for others"""
    if os.environ.get("SUIT_CPU") or away() < 600: return False
    try: u, m = (float(q) for q in subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split(","))
    except Exception: return False
    return m > 3000          # nobody is here; other renders may well be running there
def run(job, path, threads=None, at_once=3):
    job["gpu"] = card_free()
    if job["gpu"]: at_once, threads = 2, 2
    if job.get("hipoly"): at_once, threads = 1, 2 if job["gpu"] else 6          # the sculpt takes 4 GB of memory each time it is opened
    if "+" in str(job.get("pose")): import poses; poses.ready()
    json.dump(job, open(path, "w")); cs = job["cams"]; threads = threads or max(2, 6 // min(at_once, len(cs)))          # six threads in all, however many pictures
    for i in range(0, len(cs), at_once):
        ps = [subprocess.Popen(["nice", "-n", level(), BL, "--background", "--factory-startup", "--threads", str(threads), "--python", HERE + "/show.py", "--", path, c["name"]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for c in cs[i:i + at_once]]
        for p in ps: [print(l) for l in p.communicate()[0].splitlines() if ("Error" in l and "FBXElem" not in l) or "Traceback" in l]
def cams(tag, z, hgt, views, x=0., y=-.01, w=.62, res=800, dist=6.0, **k):
    o = []
    for v in views.split(","):
        a = math.radians(A[v[0]]); el = .05 if len(v) == 1 else float(v[1:]) / 100; o.append(dict(name=tag + "_" + v, loc=[x + dist * math.sin(a) * math.cos(el), y - dist * math.cos(a) * math.cos(el), z + dist * math.sin(el)], at=[x, y, z], lens=36 * dist / hgt * max(1, 1 / w if False else 1), res=[int(res * w), res], turn=A[v[0]] if k.get("follow", 1) else 0, **({"light": k["light"]} if "light" in k else {})))
        if w > 1: o[-1]["lens"] = 36 * dist / (hgt * w)
    return o
if __name__ == "__main__":
    a = sys.argv[1:]; kw = {}
    while a and a[-1].startswith("--"): k, v = a.pop()[2:].split("=", 1); kw[k] = v
    f = {k: float(kw[k]) for k in ("x", "y", "w", "dist") if k in kw}; f["res"] = int(kw.get("res", 800)); C = cams(a[0], float(a[1]), float(a[2]), a[3], light=kw.get("light", "studio"), **f)
    run(dict(out=S + "/r", tex=kw.get("tex", HERE + "/../../textures/businessman/game"), pose=kw.get("pose", "A"), samples=int(kw.get("samples", 24)), clay=int(kw.get("clay", 0)), denoise=int(kw.get("dn", 1)), prop=kw.get("prop"), pkl=kw.get("pkl"), mouth=kw.get("mouth"), term=float(kw.get("term", 1.0)), term2=float(kw.get("term2", 0.0)), hipoly=int(kw.get("hipoly", 0)), wire=float(kw.get("wire", 0)), cyc=int(kw.get("cyc", 0)), cams=C), S + "/%s.json" % a[0]); subprocess.run([sys.executable, HERE + "/sheet.py", S + "/r/%s.png" % a[0], str(f["res"])] + [S + "/r/%s.png" % c["name"] for c in C])
