"""Pictures of the finished parts in the Drifter's lighting.   python shot.py tag z height views [--pose=stand|A --light=studio|hero|rake|game --parts=hair+head --clay=1 --res=800 --w=.62 --x= --y= --dist= --samples=24 --threads=2 --out=dir --final=dir --tex=dir]
views: f front, q front 3/4, p other front 3/4, n, l and r sides, k and o back 3/4, b back; a number behind it is how far up the camera is, in hundredths (q-35: from below). clay=1 grey with the relief of the normal maps, clay=2 bare geometry"""
import sys, json, math, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path.insert(0, HERE + "/../drifter"); from view import level, card_free, BL, A
S = os.environ.get("TRUCKER_SCRATCH", "C:/Users/jorda/AppData/Local/Temp/claude/s/285626338292/scratchpad"); A = dict(A, g=17)
def cams(tag, z, hgt, views, x=0., y=-.01, w=.62, res=800, dist=6.):
    o = []
    for v in views.split(","): a = math.radians(A[v[0]]); el = .05 if len(v) == 1 else float(v[1:]) / 100; o.append(dict(name=tag + "_" + v, loc=[x + dist * math.sin(a) * math.cos(el), y - dist * math.cos(a) * math.cos(el), z + dist * math.sin(el)], at=[x, y, z], lens=36 * dist / (hgt * max(1, w)), res=[int(res * w), res], turn=A[v[0]]))
    return o
def run(job, path, threads=2, at_once=3):
    job["gpu"] = card_free(); at_once = 2 if job["gpu"] else at_once; os.makedirs(job["out"], exist_ok=True); json.dump(job, open(path, "w")); cs = job["cams"]
    for i in range(0, len(cs), at_once):
        for p in [subprocess.Popen(["nice", "-n", level(), BL, "--background", "--factory-startup", "--threads", str(threads), "--python", HERE + "/scene.py", "--", path, c["name"]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for c in cs[i:i + at_once]]: [print(l) for l in p.communicate()[0].splitlines() if "Error" in l or "Traceback" in l]
if __name__ == "__main__":
    a = sys.argv[1:]; kw = {}
    while a and a[-1].startswith("--"): k, v = a.pop()[2:].split("=", 1); kw[k] = v
    f = {k: float(kw[k]) for k in ("x", "y", "w", "dist") if k in kw}; hgt = float(a[2]); f.setdefault("dist", 2.4 if hgt < .9 else 6.); f["res"] = int(kw.get("res", 800)); C = cams(a[0], float(a[1]), hgt, a[3], **f); out = kw.get("out", S + "/r")
    for c in C: q = out + "/%s.png" % c["name"]; os.path.exists(q) and os.remove(q)          # a failed render must not leave the old picture
    run(dict(out=out, pose=kw.get("pose", "stand"), light=kw.get("light", "studio"), parts=kw.get("parts"), clay=int(kw.get("clay", 0)), samples=int(kw.get("samples", 24)), exposure=float(kw.get("exposure", 0)), fill=float(kw.get("fill", 1)), cut=int(kw.get("cut", 0)), final=kw.get("final"), tex=kw.get("tex"), noise=float(kw.get("noise", .02)), cams=C), S + "/%s.json" % a[0], threads=int(kw.get("threads", 2)))
    subprocess.run([sys.executable, HERE + "/tools/sheet.py", out + "/%s.png" % a[0], str(f["res"])] + [out + "/%s.png" % c["name"] for c in C])
