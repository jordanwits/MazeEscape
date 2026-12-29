"""Overlay a metric grid on orthographic previews so coordinates can be read straight off the image.
usage: grid.py job.json step out_dir cam [cam ...]"""
import sys, json, os
from PIL import Image, ImageDraw
job = json.load(open(sys.argv[1])); step = float(sys.argv[2]); out = sys.argv[3]
for c in job["cams"]:
    if c["name"] not in sys.argv[4:]: continue
    im = Image.open(os.path.join(job["out"], c["name"] + ".png")).convert("RGB"); d = ImageDraw.Draw(im, "RGBA")
    W, H = im.size; s = c["ortho"] / max(W, H)
    dx, dy = c["at"][0] - c["loc"][0], c["at"][1] - c["loc"][1]
    if abs(dy) >= abs(dx): ax, sg = 0, (1 if dy > 0 else -1)      # looking along +y: x to the right
    else: ax, sg = 1, (1 if dx < 0 else -1)                        # looking along -x: y to the right
    cu, cv = c["at"][ax], c["at"][2]
    k = int((cu - W * s / 2) / step) - 1
    while k * step < cu + W * s / 2:
        x = W / 2 + sg * (k * step - cu) / s; major = k % 5 == 0
        if 0 <= x < W:
            d.line([(x, 0), (x, H)], fill=(255, 220, 60, 150 if major else 60)); 
            if major: d.text((x + 2, 2), "%s%.3g" % ("xy"[ax], k * step), fill=(255, 235, 120))
        k += 1
    k = int((cv - H * s / 2) / step) - 1
    while k * step < cv + H * s / 2:
        y = H / 2 - (k * step - cv) / s; major = k % 5 == 0
        if 0 <= y < H:
            d.line([(0, y), (W, y)], fill=(90, 220, 255, 150 if major else 60))
            if major: d.text((2, y + 1), "z%.3g" % (k * step), fill=(150, 235, 255))
        k += 1
    im.save(os.path.join(out, c["name"] + "_grid.png"))
