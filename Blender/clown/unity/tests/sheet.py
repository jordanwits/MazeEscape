"""sheet.py <outdir> [columns] [rows] [from s] [to s] : evenly spaced pictures of a run on one sheet, <outdir>/sheet.png"""
import glob, os, sys
import cv2
import numpy as np
import config

name, args = sys.argv[1], sys.argv[2:]
columns, rows = int(args[0]) if args else 6, int(args[1]) if len(args) > 1 else 5
start, stop = float(args[2]) if len(args) > 2 else 0, float(args[3]) if len(args) > 3 else 1e9
folder = "%s/%s/" % (config.SCRATCH, name)
seconds = lambda f: int(os.path.basename(f)[:4]) / 30
files = [f for f in sorted(glob.glob(folder + "[0-9]*.jpg")) if start <= seconds(f) <= stop]
if not files:
    sys.exit("no pictures in " + folder)
cells = []
for i in np.linspace(0, len(files) - 1, columns * rows).round().astype(int):
    picture = cv2.imread(files[i])
    picture = cv2.resize(picture, (400, round(400 * picture.shape[0] / picture.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.putText(picture, "%.2f" % seconds(files[i]), (6, 17), 0, .5, (230, 230, 230), 1, cv2.LINE_AA)
    cells.append(picture)
cv2.imwrite(folder + "sheet.png", np.vstack([np.hstack(cells[r * columns:(r + 1) * columns]) for r in range(rows)]))
print(folder + "sheet.png")
