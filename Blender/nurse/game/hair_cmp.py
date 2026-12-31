"""Puts the light hair beside the other finished parts in the scratch folder, so that shot.py shows sculpt and game hair in the same light:  shot.py ... --final=<S>/hcmp/final --tex=<S>/hcmp/tex --cut=1"""
import os, shutil, sys, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); S = "C:/Users/jorda/AppData/Local/Temp/claude/s/595746591596/scratchpad/hcmp"; [os.makedirs(S + k, exist_ok=True) for k in ("/final", "/tex")]; T = HERE + "/../../textures/nurse/"
for k in ("head_skin", "head_eyes", "head_lashes", "cardigan_cloth", "top_cloth", "props_stethoscope", "props_metal", "hair_pen"): 
    if not os.path.exists(S + "/final/%s.npz" % k): shutil.copy(HERE + "/../cache/final/%s.npz" % k, S + "/final/")
for k in os.listdir(T):
    if k.split("_")[0] in ("Head", "Cardigan", "Scrub", "Props") and "Trousers" not in k and not os.path.exists(S + "/tex/" + k): shutil.copy(T + k, S + "/tex/")
for a, b in (("BaseColor", "BaseColor"), ("Normal", "Normal"), ("MetallicOcclusionSmoothness", "MOS")): shutil.copy(T + "game/part/hard_Hair_%s.png" % a, S + "/tex/NHair_%s.png" % b)
C = pickle.load(open(HERE + "/cache/hair_geo.pkl", "rb"))
for name, L in (("hair_cap", [c for c in C if c["of"] == "cap"]), ("hair_cards", [c for c in C if c["of"] != "cap"])): o = np.cumsum([0] + [len(c["x"]) for c in L]); np.savez(S + "/final/%s.npz" % name, co=np.concatenate([c["x"] for c in L]).astype(np.float32), nrm=np.concatenate([c["n"] for c in L]).astype(np.float32), uv=np.concatenate([c["a"] for c in L]).astype(np.float32), tris=np.concatenate([c["t"] + k for c, k in zip(L, o)]).astype(np.int32), kind="hair", tex="NHair", alpha=1)
