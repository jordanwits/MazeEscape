"""Lets the drifter talk: a voice recording in, a video with sound out.  python talk_video.py voice.wav out.mp4 [--to=seconds] [--fps=25] [--res=720] [--samples=16] [--share=3] [--threads=2] [--tex=folder] [--only=every nth picture] [--light=]
The mouth is moved by talk.py alone, from the sound, exactly as it is meant to happen in the game."""
import sys, os, json, math, subprocess, wave, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BL = "H:/blender/blender.exe"
if "--" in sys.argv:          # inside Blender: pictures and sound into one file
    import bpy
    d, wav, out, fps, n, res = sys.argv[sys.argv.index("--") + 1:]; fps, n, res = int(fps), int(n), int(res); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.fps = fps; sc.frame_start, sc.frame_end = 1, n; sc.render.resolution_x = sc.render.resolution_y = res; sc.view_settings.view_transform = "Standard"; E = sc.sequence_editor_create(); st = E.strips.new_image("p", d + "/f0000.png", 1, 1); [st.elements.append("f%04d.png" % i) for i in range(1, n)]; E.strips.new_sound("s", wav, 2, 1)
    im = sc.render.image_settings
    if hasattr(im, "media_type"): im.media_type = "VIDEO"
    im.file_format = "FFMPEG"; ff = sc.render.ffmpeg; ff.format = "MPEG4"; ff.codec = "H264"; ff.constant_rate_factor = "HIGH"; ff.ffmpeg_preset = "GOOD"; ff.gopsize = fps; ff.audio_codec = "AAC"; ff.audio_bitrate = 192; ff.audio_channels = "STEREO"; sc.render.filepath = out; bpy.ops.render.render(animation=True); print("VIDEO", os.path.getsize(out)); sys.exit()
import talk
from view import S, card_free, level
a = [q for q in sys.argv[1:] if not q.startswith("--")]; k = dict(q[2:].split("=", 1) for q in sys.argv[1:] if q.startswith("--")); fps, res, sh = int(k.get("fps", 25)), int(k.get("res", 720)), int(k.get("share", 3)); v = talk.read(a[0]); v = v[int(float(k.get("from", 0)) * talk.RATE):int(float(k.get("to", 99)) * talk.RATE)]
D = S + "/talk/" + os.path.splitext(os.path.basename(a[1]))[0]; os.makedirs(D, exist_ok=True); w = wave.open(D + "/voice.wav", "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(talk.RATE); w.writeframes((np.clip(v, -1, 1) * 32767).astype(np.int16).tobytes()); w.close()
W = talk.sample(v, fps); n = len(W); F = []; at = np.array([.004, -.085, 1.682]); idle = "still" not in k
if idle:          # he stands in the game's idle clip and moves his head a little as he speaks; the camera looks at the middle of where his face goes
    import pickle, moves
    G = pickle.load(open(os.environ.get("DRIFTER_PKL") or HERE + "/cache/game.pkl", "rb")); h = G["names"].index("mixamorig:Head"); t_ = np.arange(n) / fps; m = talk.RATE // fps; loud = np.array([np.sqrt((v[i * m:(i + 1) * m] ** 2).mean() + 1e-12) for i in range(n)]); T = moves.turns(G["names"], t_, np.clip(loud / max(np.percentile(loud, 92), 1e-6), 0, 1)); a_ = [moves.posed(dict(G, parts=[]), r) for r in T]; at = np.mean([A[h] @ at + t[h] for _, A, t in a_], 0); pickle.dump(T, open(D + "/moves.pkl", "wb"))
for i in range(n):
    u = i / max(n - 1, 1); g = math.radians(float(k.get("a0", -10)) + (float(k.get("a1", 34)) - float(k.get("a0", -10))) * u * u * (3 - 2 * u)); r = 2.0; F.append(dict(mouth={q: round(float(max(x, 0)), 4) for q, x in zip(talk.SHAPES, W[i])}, at=[float(q) for q in at], loc=(float(at[0] + r * math.sin(g)), float(at[1] - r * math.cos(g)), float(at[2] + .02))))
if "only" in k: F = F[::int(k["only"])]
h = float(k.get("h", .30)); J = dict(out=D, tex=k.get("tex", os.environ.get("DRIFTER_TEX") or HERE + "/../textures/drifter"), pose="A", samples=int(k.get("samples", 16)), noise=.03, denoise=1, gpu=card_free(), light=k.get("light", "hero"), frames=F, share=sh, **(dict(moves=D + "/moves.pkl") if idle else {}), cams=[dict(name="talk", loc=F[0]["loc"], at=F[0]["at"], lens=36 * 2.0 / h, res=[res, res], exposure=float(k.get("ev", .35)), floor=False)]); json.dump(J, open(D + "/job.json", "w"))
[os.remove(f) for f in glob.glob(D + "/f*.png") if "keep" not in k]
ps = [subprocess.Popen(["nice", "-n", level(), BL, "--background", "--factory-startup", "--threads", k.get("threads", "2"), "--python", HERE + "/show.py", "--", D + "/job.json", "talk", str(i)], stdout=open(D + "/log%d.txt" % i, "w"), stderr=subprocess.STDOUT) for i in range(sh)]; [p.wait() for p in ps]; m = len(glob.glob(D + "/f*.png")); print("%d of %d pictures" % (m, len(F)))
if m == len(F) and "only" not in k: r = subprocess.run([BL, "--background", "--factory-startup", "--threads", "3", "--python", os.path.abspath(__file__), "--", D, D + "/voice.wav", os.path.abspath(a[1]).replace("\\", "/"), str(fps), str(n), str(res)], capture_output=True, text=True); print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "VIDEO" in l or "Error" in l or "rror:" in l or "Traceback" in l))
