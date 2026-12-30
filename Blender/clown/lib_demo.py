"""The library at work on five captures: short clips to copy from, not finished ones.
python lib_demo.py walk|run|zrun|idle|swing|drag|hands|step|stance [--video]      builds cache/clips/demo_<name>.npz, prints the checks, draws renders/anim_demo_<name>.png"""
import sys, time; import numpy as np, strip, life, feet, hold
from motion import *
KEYS = dict(walk="X_Player_Ch33_nonPBR_Walking", run="A_Assets_Prefabs_Enemies_Carnival_Bomber_Animations_Running", zrun="A_Assets_Prefabs_Enemies_Dungeon_Zombie_ZombieRun", idle="X_Mutant_Whiteclown_N_Hallin_Orc_Idle", swing="X_Clown_RiggedModelFile_Heavy_Weapon_Swing"); KEYS["drag"] = KEYS["walk"]
thumps = lambda m, at, late=2: sum(hold.hops(m.t, (f + late) / FPS, h, loop=m.T if m.loop else None) for f, h in at)

def walk():
    """2.2 m/s, two strides of one capture, mallet on the shoulder, left arm swings wider than captured"""
    c = strides(KEYS["walk"], (7.1, 22.0), 52, [(6, 19), (32, 45)]); m = c.copy(); m.name = "demo_walk"; wear(m, stance(1), curves(c)); aim(m, 9, 3, 8); amp(m, ("LeftArm", "LeftForeArm"), 1.25)
    plan = dict(Left=[dict(n0=6, nd=16, x=.15, y=-.60, yaw=-8, lift=.05, strike=24), dict(n0=32, nd=16, x=.16, y=-.62, yaw=-4, lift=.08, strike=28)],
                Right=[dict(n0=19, nd=16, x=-.15, y=-.60, yaw=6, lift=.05, strike=24), dict(n0=45, nd=15, x=-.16, y=-.58, yaw=10, lift=.03, strike=20)])
    feet.walk(m, plan, 2.2, tall=.6); hold.on_shoulder(m, late=2, bounce=thumps(m, ((6, .010), (19, .016), (32, .012), (45, .020)))); hold.grip(m); hold.arms_free(m); live_fingers(m, "Left"); return eyes_on(m)
def run():
    """4.2 m/s, both hands on the mallet"""
    c = strides(KEYS["run"], (7.7, 18.2), 42, [(8, 18), (29, 39)]); m = c.copy(); m.name = "demo_run"; wear(m, stance(1), curves(c)); aim(m, 9, 2, 4); q = dict(nd=8, slap=.05, heel_off=.4)
    plan = dict(Left=[dict(n0=8, x=.13, y=-.62, yaw=-10, strike=10, **q), dict(n0=29, x=.14, y=-.65, yaw=-7, strike=14, **q)], Right=[dict(n0=18, x=-.13, y=-.56, yaw=9, strike=12, **q), dict(n0=39, x=-.14, y=-.54, yaw=12, strike=8, **q)])
    feet.walk(m, plan, 4.2); hold.ready(m); hold.grip(m, elbow=hold.READY_ELBOW); return eyes_on(m)
def zrun():
    """2.9 m/s on the stooped zombie run, mallet on the shoulder"""
    c = strides(KEYS["zrun"], (8.2, 19.2), 44, [(8, 19), (30, 42)]); m = c.copy(); m.name = "demo_zrun"; wear(m, stance(1), curves(c)); aim(m, 9, 2, 5)
    plan = dict(Left=[dict(n0=8, nd=11, x=.14, y=-.50, yaw=-8), dict(n0=30, nd=11, x=.15, y=-.52, yaw=-5)], Right=[dict(n0=19, nd=11, x=-.14, y=-.50, yaw=8), dict(n0=42, nd=11, x=-.15, y=-.48, yaw=11)])
    feet.walk(m, plan, 2.9); hold.on_shoulder(m, late=2, turn=5, bounce=thumps(m, ((8, .012), (19, .020), (30, .015), (42, .024)))); hold.mallet_free(m); hold.grip(m); hold.arms_free(m); live_fingers(m, "Left"); return eyes_on(m)
def idle():
    """the capture's breathing and swaying in his stance, boots nailed down"""
    c = take(KEYS["idle"], True); m = c.copy(); m.name = "demo_idle"; st = stance(1); wear(m, st, curves(c)); aim(m, 8, 5, 14, sigma=9); m.hips = gsmooth(c.hips - c.hips.mean(0), 1, True) + st.hips[0]
    feet.stand(m, knee=STAND_KNEE); hold.on_shoulder(m, late=3); hold.grip(m); hold.arms_free(m); live_fingers(m, "Left"); return eyes_on(m)
def swing():
    """the raw captured blow with the mallet in both captured fists; the right boot rolls over its toes in the lunge"""
    m = take(KEYS["swing"]); m.name = "demo_swing"; H = m.heads(); plan = {}
    for sd in ("Left", "Right"): i = IX[sd + "Foot"]; plan[sd] = [dict(n0=0, nd=m.F - 1, x=float(np.median(H[:30, i, 0])), y=float(np.median(H[:30, i, 1])), yaw=float(np.median(foot_yaw(m.D[:30, i]))), pitch={0: 0, 30: 0, 39: -34, 58: -36, 68: 0, 117: 0} if sd == "Right" else {0: 0, 117: 0})]
    kn = feet.knees_out(m); feet.lay(m, plan, 0); feet.settle(m, kn); hold.between(m); hold.mallet_free(m); return hold.grip(m)
def drag():
    """1.1 m/s, doubled over to his right, the mallet's head slides over the floor behind him"""
    c = strides(KEYS["walk"], (7.1, 22.0), 64, [(8, 23), (38, 56)]); m = c.copy(); m.name = "demo_drag"; wear(m, stance(1), curves(c)); m.turn("Spine", turn3(13, 0, -7)); m.turn("Spine1", turn3(10, 0, -8)); aim(m, 16, 6, 8); m.hips += (0, .05, -.09)
    plan = dict(Left=[dict(n0=8, nd=20, x=.13, y=-.38, yaw=-6, strike=12), dict(n0=38, nd=20, x=.02, y=-.36, yaw=-2, strike=10)], Right=[dict(n0=23, nd=20, x=-.13, y=-.36, yaw=-2, strike=10), dict(n0=56, nd=20, x=-.15, y=-.34, yaw=2, strike=8)])
    feet.walk(m, plan, 1.1); f = c.head("RightHand") - c.head("Spine2"); fist = m.head("RightArm") + (-.20, .20, -.60) + gsmooth((f - f.mean(0)) * (.2, .25, .2), 1.5, True); hold.drag(m, fist, out=.74, lift=thumps(m, ((5, .012), (33, .02)), 0)); m.lh[:] = 0
    hold.grip(m, elbow=dict(Right=(-.5, .8, -.3)), slack=dict(Right=25), calm=.4); hold.arms_free(m); live_fingers(m, "Left"); return eyes_on(m, prey=(-1, -4, .4))
def hands():
    """the left hand goes to the handle, holds it for ten frames and lets go again while he walks"""
    m = load("demo_walk"); m.name = "demo_hands"; hold.on_shoulder(m, late=2, lh=curve({0: 0, 14: 0, 24: 1, 34: 1, 46: 0, 51: 0}, m.f), ur=-.285, ul=-.395); hold.grip(m); return hold.arms_free(m)
def step():
    """one-shot: a side step to his right out of the stance"""
    m = stance(40); m.name = "demo_step"; m.hips[:, 0] += curve({0: 0, 10: .03, 22: -.16, 39: -.16}, m.f); kn = feet.knees_out(m)
    feet.lay(m, dict(Left=[dict(n0=0, nd=18, x=.175, y=-.035, yaw=-6, heel_off=.7), dict(n0=28, nd=11, x=.02, y=-.03, yaw=-6, strike=0)], Right=[dict(n0=0, nd=5, x=-.235, y=.105, yaw=9, toe_off=-20), dict(n0=15, nd=24, x=-.42, y=.08, yaw=9, strike=4)]), 0)
    feet.settle(m, kn); hold.on_shoulder(m); return hold.grip(m)
if __name__ == "__main__":
    k = sys.argv[1] if len(sys.argv) > 1 else sys.exit(print(__doc__)); t = time.time()
    if k == "stance": m = stance(2); life.check(m); import cv2; S, Mp = strip.points(m, [0]); cv2.imwrite(HERE + "/renders/stance.png", np.concatenate([strip.draw(S[0], Mp[0], v, 1000, (0, 1.13, 2.42), aspect=.62)[0] for v in "qfso"], 1)); print(m.save()); sys.exit()
    m = globals()[k](); print("%.1f s" % (time.time() - t)); m.save(); life.check(m)
    if k in KEYS: life.compare(m, KEYS[k], strides=2 if k in ("walk", "run", "zrun", "drag") else 1)
    print(strip.sheet(m, "s,f", 13, size=260, trail=8 if k in ("run", "swing") else 0))
    if "--video" in sys.argv: print(strip.video(m, views="q,s", loops=4 if m.T < 4 else 1))
