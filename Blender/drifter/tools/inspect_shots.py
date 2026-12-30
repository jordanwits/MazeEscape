"""textured close-ups for checking, not for showing.  inspect_shots.py outdir [part of a name ...]"""
import sys, os, shutil; sys.path.insert(0, "."); from view import run, cams, S, HERE
from concurrent.futures import ThreadPoolExecutor
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); TEX = os.environ.get("DRIFTER_TEX") or HERE + "/../textures/drifter"
L = [("head_profile_left", "stand", 1.70, .40, "l", {}), ("head_profile_right", "stand", 1.70, .40, "r", {}), ("head_back", "stand", 1.66, .46, "b", {}), ("head_from_below", "stand", 1.68, .36, "q-35", {}),
     ("torso_front", "stand", 1.24, .72, "f", {}), ("torso_right_side", "stand", 1.22, .74, "p", {}), ("torso_back", "stand", 1.24, .74, "b", {}), ("knees_front", "stand", .55, .55, "f", {}), ("seat_back", "stand", .82, .55, "b", {}),
     ("boots_front", "stand", .13, .40, "q15", {}), ("boots_back", "stand", .13, .40, "b10", {}), ("hand_left_palm", "stand", .87, .26, "r", dict(x=.345, y=-.07)), ("hand_left_front", "stand", .87, .26, "f", dict(x=.345, y=-.07)), ("hand_right_flashlight_front", "carry+torch", .90, .28, "f", dict(x=-.32, y=-.12)),
     ("walk_from_behind", "walk", .93, 2.0, "b", dict(w=.62)), ("run_from_behind", "run2", .93, 2.0, "b", dict(w=.62)), ("crouchwalk_from_behind", "sneak", .80, 1.75, "b", dict(w=.72)), ("crouch_front", "crouch", .75, 1.65, "f", dict(w=.72)), ("swing_followthrough_front", "swing2", .90, 1.95, "f", dict(w=.72)), ("idle_front", "idle", .93, 2.0, "f", dict(w=.62)),
     # new for the second check
     ("eyes_close", "stand", 1.715, .13, "f", {}), ("mouth_close", "stand", 1.63, .13, "f", {}), ("ear_left_close", "stand", 1.70, .17, "l", {}), ("collar_hood_front", "stand", 1.49, .36, "f", {}), ("collar_hood_left_above", "stand", 1.49, .38, "q25", {}), ("hood_back", "stand", 1.45, .44, "b15", {}),
     ("jacket_inside_front", "stand", 1.16, .46, "q-10", dict(x=.02)), ("jacket_from_below", "stand", 1.00, .42, "f-40", {}), ("chest_pocket_right", "stand", 1.30, .30, "p", dict(x=-.12)), ("lower_pocket_left", "stand", 1.03, .34, "q", dict(x=.14)), ("elbow_right_back", "stand", 1.16, .36, "o", dict(x=-.26)),
     ("wrist_left_outside", "stand", .96, .24, "l", dict(x=.34, y=-.05)), ("wrist_right_flashlight", "carry+torch", .98, .26, "r", dict(x=-.32, y=-.14)), ("hand_left_back", "stand", .87, .26, "l", dict(x=.345, y=-.07)), ("knee_tear", "stand", .41, .22, "f", dict(x=.12)), ("fly_front", "stand", .93, .30, "f", {}),
     ("hem_left_outside", "stand", .08, .24, "l", dict(x=.17)), ("hem_back", "stand", .08, .24, "b", dict(x=.09)), ("boots_from_above", "stand", .10, .40, "q50", {}), ("run_front", "run2", .93, 2.0, "f", dict(w=.62)), ("crouchwalk_front", "sneak", .80, 1.75, "f", dict(w=.72)), ("crouch_left_side", "crouch", .75, 1.65, "l", dict(w=.72)), ("swing_raised_front", "swing", .98, 2.15, "f", dict(w=.66)), ("swing_raised_back", "swing", .98, 2.15, "b", dict(w=.66))]
pick = sys.argv[2:]; L = [q for q in L if not pick or any(p in q[0] for p in pick)]
def one(q):
    nm, pose, z, h, v, k = q; k = dict(k); w = k.pop("w", 1.0); C = cams("i_" + nm, z, h, v, w=w, res=1100 if w == 1.0 else 1250, dist=2.4 if h < .9 else 7, **k); f = S + "/r/%s.png" % C[0]["name"]; [os.remove(p_) for p_ in (f, OUT + "/" + nm + ".png") if os.path.exists(p_)]
    for again in range(2):          # the card sometimes runs out of room: a second try, one that is missed twice is named
        run(dict(out=S + "/r", tex=TEX, pose=pose, samples=48, clay=0, denoise=1, cyc=1, noise=.02, prop="flashlight" if pose == "carry+torch" else None, cams=C), S + "/i_%s.json" % nm, threads=2)
        if os.path.exists(f): break
    if os.path.exists(f): shutil.copy(f, OUT + "/" + nm + ".png"); print(nm, flush=True)
    else: print("MISSING", nm, flush=True)
    return os.path.exists(f)
with ThreadPoolExecutor(3) as ex: ok = list(ex.map(one, L))
print("%d of %d pictures" % (sum(ok), len(L)))
