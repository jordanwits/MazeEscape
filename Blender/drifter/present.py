"""Final pictures of the character for approval.   python present.py [hero turn face build pose hands talk]  -> renders/"""
import sys, math, subprocess, json, os
from PIL import Image, ImageDraw, ImageFont
from view import run, cams, S, HERE, A
OUT = HERE + "/renders"; TEX = os.environ.get("DRIFTER_TEX") or HERE + "/../textures/drifter"; os.makedirs(OUT, exist_ok=True); BG = (24, 25, 28)
def font(s, b=False): return ImageFont.truetype("C:/Windows/Fonts/%s.ttf" % ("segoeuib" if b else "segoeui"), s)
def job(tag, C, **k): run(dict(dict(out=S + "/r", tex=TEX, pose="A", samples=64, clay=0, denoise=1, cyc=1, noise=.012, cams=C), **k), S + "/%s.json" % tag)
def row(out, names, labels=None, h=None, gap=6, sub=None):
    im = [Image.open(S + "/r/%s.png" % n).convert("RGB") for n in names]; h = h or im[0].height; im = [i.resize((round(i.width * h / i.height), h), Image.LANCZOS) if i.height != h else i for i in im]; bar = 54 if labels else 0; W = sum(i.width for i in im) + gap * (len(im) - 1); o = Image.new("RGB", (W, h + bar), BG); d = ImageDraw.Draw(o); x = 0
    for k, i in enumerate(im):
        o.paste(i, (x, 0))
        if labels: d.text((x + i.width / 2, h + bar / 2), labels[k], font=font(24), fill=(214, 214, 210), anchor="mm")
        x += i.width + gap
    o.save(OUT + "/" + out, optimize=True); print(out, o.size)
def tris():
    import pickle; return sum(len(p["t"]) for p in pickle.load(open((os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl"), "rb"))["parts"])
def sculpted():
    """triangles in the high-poly sculpt"""
    import re, numpy as np; return sum(len(np.load(HERE + "/cache/%s.npz" % f)["tris"]) for f in re.findall(r'\("[A-Z]\w+", "(\w+)"\)', open(HERE + "/hipoly.py").read()))
def hero(): C = cams("hero", .90, 2.12, "q", w=.82, res=1500, dist=5.2, x=-.12); C[0].update(light="hero", name="hero", exposure=.2); job("hero", C, pose="hero+torch", prop="flashlight", lit=1, brow=1.2, mouth="Press=.3", samples=110); row("1_hero.png", ["hero"])
def turn(): job("turn", cams("turn", .93, 1.99, "f,q,l,b", w=.47, res=1400, dist=7), pose="stand"); row("2_turnaround.png", ["turn_f", "turn_q", "turn_l", "turn_b"], ["Front", "Three-quarter", "Side", "Back"])
def face(): job("face", cams("face", 1.715, .36, "f,q", w=.80, res=1300, dist=2.2, y=-.05), pose="stand", samples=110); row("3_face.png", ["face_f", "face_q"])
def build():
    """the sculpt with its face and a pocket close up, the light mesh made from it, and that mesh with everything baked into its textures"""
    import hipoly_fine as F; from surf import Surf; p = Surf("jacket").at(F.SHOWN[0], [F.SHOWN[1]])[0][0]; k = dict(w=.60, res=1400, dist=7); C = cams("b1", .93, 1.99, "q", light="sculpt", **k) + cams("b1a", 1.700, .30, "q", w=1.0, res=820, dist=2.4, y=-.05, light="sculpt") + cams("b1b", p[2] + .006, .15, "f", w=820 / 574, res=574, dist=2.4, x=p[0] - .018, y=p[1], light="sculpt")
    C[0].update(exposure=.4, soft=1); C[1]["exposure"] = .3; C[2].update(exposure=.8, lamps=.25); job("b1", C, hipoly=1, clay=1, samples=128); o = Image.new("RGB", (820, 1400), BG); [o.paste(Image.open(S + "/r/%s.png" % c["name"]).convert("RGB"), (0, y)) for c, y in zip(C[1:], (0, 826))]; o.save(S + "/r/b1_near.png")
    job("b2", cams("b2", .93, 1.99, "q", **k), clay=1, wire=.0009); job("b3", cams("b3", .93, 1.99, "q", **k)); row("4_highpoly_to_game.png", ["b1_q", "b1_near", "b2_q", "b3_q"], ["High-poly sculpt, %.1f million triangles" % (sculpted() / 1e6), "The sculpt close up", "Game mesh, %s triangles" % format(tris(), ","), "Game mesh with baked textures"])
def pose():
    """four frames of the game's own clips, all at the same scale, each picture as wide as the pose needs, with floor and shadow under the lowest boot. Walk and crouch walk are frames in which both boots carry him"""
    import pickle, poses; import numpy as np; G = pickle.load(open((os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl"), "rb")); L = [("walk5", "q", "Walk"), ("sneak4", "n", "Crouch walk"), ("run2", "q", "Run"), ("swing+bar", "f", "Crowbar swing")]; B = []; D = 8
    for ps, v, _ in L:
        X = np.concatenate([x for x, _ in poses.skin(G, ps)])
        if "+bar" in ps: c, a, k = poses.grip(G, ps); X = np.r_[X, [c + a * .73, c + a * .73 + k * .13, c - a * .19]]
        t = math.radians(A[v]); r = np.array([math.cos(t), math.sin(t), 0]); u = X @ r; m = (u.min() + u.max()) / 2; f = np.array([-math.sin(t) * math.cos(.05), math.cos(t) * math.cos(.05), -math.sin(.05)]); d = X - m * r - (0, 0, 1); s = D / (D + d @ f); B.append((m, abs(d @ r * s).max(), 1 + (d @ np.cross(r, f) * s).min(), 1 + (d @ np.cross(r, f) * s).max()))          # as the camera sees him: a boot nearer to it is lower in the picture
    lo, hi = min(b[2] for b in B) - .10, max(b[3] for b in B) + .08; n = []
    for (ps, v, _), (m, wide, _, _) in zip(L, B): t = math.radians(A[v]); q = "p_" + ps.split("+")[0]; job(q, cams(q, (lo + hi) / 2, hi - lo, v, x=m * math.cos(t), y=m * math.sin(t), w=(2 * wide + .18) / (hi - lo), res=1200, dist=D), pose=ps, prop="crowbar" if "+bar" in ps else None); n.append(q + "_" + v)
    row("5_poses.png", n, [l for _, _, l in L])
def grip(pose):
    """where his right hand holds the item in this pose"""
    import pickle, poses; return [float(q) for q in poses.grip(pickle.load(open(os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl", "rb")), pose)[0]]
def hands():
    job("hn1", cams("hn1", .87, .27, "l", w=1.0, res=1100, dist=2.2, x=.345, y=-.07), pose="stand", samples=96); c = grip("carry+torch"); job("hn2", cams("hn2", c[2] + .02, .33, "q,p", w=.85, res=1100, dist=2.2, x=c[0] - .01, y=c[1]), pose="carry+torch", prop="flashlight", samples=96); row("6_hands.png", ["hn1_l", "hn2_q", "hn2_p"])
def talk():
    """the mouth shapes the game mixes from the voice"""
    A["m"] = 17; L = [("Closed", ""), ("Ah", "Open=.62"), ("Ee", "Wide=.85,Open=.24"), ("Oo", "Round=1,Open=.26"), ("S", "Teeth=.85,Wide=.18,Open=.06")]; C = []
    for i, (_, m) in enumerate(L): c = cams("tk%d" % i, 1.683, .245, "m", w=.72, res=900, dist=2.2, y=-.08)[0]; c["mouth"] = m; C.append(c)
    job("tk", C, samples=64); row("7_talking.png", [c["name"] for c in C], [l for l, _ in L])
if __name__ == "__main__":
    for f in sys.argv[1:] or ("hero", "turn", "face", "build", "pose", "hands", "talk"): globals()[f]()
