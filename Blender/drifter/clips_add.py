"""Adds moments of the game's clips to cache/clips.npz and keeps everything that is there: frames in which both boots carry him, for the pictures.   python clips_add.py
Runs clips.py in Blender for the new ones; Assets is only read. The old file stays as cache/clips_before.npz."""
import os, subprocess, shutil
import numpy as np
from view import BL
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); A = "H:/Unity/Maze Escape/Assets/"
MORE = ["walk5=%sPlayer/Ch33_nonPBR@Walking.fbx@%.4f" % (A, 9 / 31), "sneak4=%sPrefabs/Characters/Animations/CrouchWalkForward.fbx@%.4f" % (A, 27 / 34)]          # frame 10 of 1-32, frame 28 of 1-35
if __name__ == "__main__":
    f, new = HERE + "/cache/clips.npz", HERE + "/cache/clips_new.npz"; o = subprocess.run([BL, "--background", "--factory-startup", "--threads", "2", "--python", HERE + "/clips.py", "--", new] + MORE, capture_output=True, text=True).stdout; print("\n".join(l for l in o.splitlines() if l.startswith("CLIP") or "Error" in l)); old, add = np.load(f), np.load(new); names = [m.split("=")[0] for m in MORE]; assert all(n + "_D" in add.files for n in names)
    if not os.path.exists(HERE + "/cache/clips_before.npz"): shutil.copy(f, HERE + "/cache/clips_before.npz")
    al = dict({k: old[k] for k in old.files}, **{k: add[k] for k in add.files}); old.close(); add.close(); np.savez(f, **al); os.remove(new); print("clips.npz:", " ".join(sorted(k[:-2] for k in al if k.endswith("_D"))))
