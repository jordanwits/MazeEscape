"""blender --background --factory-startup --python h264.py -- <folder with NNNN.jpg> <out.mp4> [frames per second]"""
import bpy, sys, glob, os, struct
args = sys.argv[sys.argv.index("--") + 1:]; d, out = args[:2]; fps = int(args[2]) if len(args) > 2 else 30  # EVERY=2 needs 15
f = sorted(glob.glob(d + "/[0-9]*.jpg")); sc = bpy.context.scene; img = bpy.data.images.load(f[0]); w, h = img.size
se = sc.sequence_editor_create(); st = se.strips if hasattr(se, "strips") else se.sequences; s = st.new_image("a", f[0], 1, 1)
for x in f[1:]: s.elements.append(os.path.basename(x))
r = sc.render; r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = w, h, 100, fps; sc.frame_start, sc.frame_end = 1, len(f); s.frame_final_duration = len(f); sc.view_settings.view_transform = "Standard"
if hasattr(r.image_settings, "media_type"): r.image_settings.media_type = "VIDEO"
r.image_settings.file_format = "FFMPEG"; r.ffmpeg.format = "MPEG4"; r.ffmpeg.codec = "H264"; r.ffmpeg.constant_rate_factor = "HIGH"; r.ffmpeg.gopsize = 30; r.filepath = out; bpy.ops.render.render(animation=True); print("WROTE", out, os.path.getsize(out))
