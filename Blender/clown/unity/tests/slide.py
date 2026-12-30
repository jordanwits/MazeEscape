"""slide.py <outdir> ... : foot sliding, foot height, left hand and jumps in the pose, from frames.csv of film1, grow or host4.
Everything in centimetres at scale 1 (divided by his size), so runs at different sizes compare."""
import csv, sys
import numpy as np
import config

FPS = 30
DOWN = .035  # a ball of the foot this close above its lowest height is on the floor (ClownFootPlant.downHeight)

for name in sys.argv[1:]:
    rows = list(csv.DictReader(open("%s/%s/frames.csv" % (config.SCRATCH, name))))
    get = lambda *keys: np.array([[float(r[k]) for k in keys] for r in rows])
    size = get("scale")[:, 0]
    root, hips = get("x", "y", "z"), get("hx", "hy", "hz")
    clip = np.array([r["clip"].strip("*") for r in rows])
    fading = np.array([r["clip"].endswith("*") for r in rows])
    print("== %s: %d frames, scale %.2f to %.2f" % (name, len(rows), size.min(), size.max()))

    # against his own root, turned with him
    a = np.radians(get("yaw")[:, 0])
    d = (hips - root) / size[:, None]
    d = np.stack([d[:, 0] * np.cos(a) - d[:, 2] * np.sin(a), d[:, 1], d[:, 0] * np.sin(a) + d[:, 2] * np.cos(a)], 1)
    jump = np.linalg.norm(d[2:] - 2 * d[1:-1] + d[:-2], axis=1) * 100
    print("   biggest jerks of the hips, cm:", ", ".join("%.1f at %.2f s (%s)" % (jump[i], float(rows[i + 1]["t"]), clip[i + 1]) for i in np.argsort(-jump)[:4]))

    for c in sorted(set(clip)):
        here = (clip == c) & ~fading
        if here.sum() < 8:
            continue
        feet = []
        for f in (get("lx", "ly", "lz"), get("rx", "ry", "rz")):
            height = (f[:, 1] - root[:, 1]) / size
            low = np.percentile(height[here], 2)
            step = np.linalg.norm(np.diff(f[:, [0, 2]], axis=0), axis=1) / size[1:] * 100
            down = here[1:] & here[:-1] & (height[1:] < low + DOWN) & (height[:-1] < low + DOWN)
            s = step[down]
            feet.append("down %3d%% slip median %.2f p90 %.2f" % (100 * down.sum() / here.sum(), np.median(s) if len(s) else 0, np.percentile(s, 90) if len(s) else 0))
        speed = np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=1) * FPS
        skin = get("low")[here, 0] / size[here] * 100
        grip = get("grip")[here, 0] * 100
        print("   %-8s %4d frames %.2f m/s | L %s | R %s cm a frame | lowest skin %.1f to %.1f | fist to grip %.1f to %.1f"
              % (c, here.sum(), np.median(speed[here[1:]]), feet[0], feet[1], skin.min(), skin.max(), grip.min(), grip.max()))
