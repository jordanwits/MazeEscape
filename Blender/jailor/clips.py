"""All of the Jailor's clips. python clips.py [names...] writes cache/clips/<name>.npz, prints checks and draws renders/anim_<name>.png"""
import sys
import numpy as np
import motion as M
from motion import R, X, Y, Z, IX, ss, take, gaze, fingers, plant, copy_arms, curve, blend
MUT, RUN, FAST, WALK = "X_Animations_Mutant_MutantWalk", "C_run", "X_SecurityGuard_SecurityGaurd_Fast_Run", "C_walk"
tau = 2 * np.pi

def patrol():
    """2.2 m/s: the heavy, rolling walk of the big Mixamo creature, arms and head reworked: hands hang and drag behind, eyes on the floor ahead"""
    T = 36 / 30; m = take(MUT, loop=True).retime(T); w = take(WALK, loop=True).retime(T); m.name = "patrol"
    for b, k in (("Spine", .7), ("Spine1", .7), ("Spine2", .75), ("LeftShoulder", .6), ("RightShoulder", .6)): m.soften(b, k)
    w.soften("LeftHand", .4); w.soften("RightHand", .4); copy_arms(m, w, k=.85)
    m.turn("Spine1", R(X, np.full(m.F, 4.0)), keep=("LeftArm", "RightArm"))
    for sd, g in (("Left", 1), ("Right", -1)): m.turn(sd + "Arm", R(Y, np.full(m.F, -7.0 * g))); m.turn(sd + "Arm", R(X, np.full(m.F, 5.0))); fingers(m, sd, M.RELAX)
    ph = m.ph; gaze(m, 17 + 2.0 * np.cos(2 * tau * (ph - .28)), 3.5 * np.sin(tau * (ph - .10)), 2.5 * np.sin(tau * (ph - .2)), k=.9)
    plant(m, dict(Left=(.19, .79), Right=(.69, 1.34)), 2.2, wide=.6, width=.27, roll_in=.09, roll_out=.17, toe_max=46); return m

def chase():
    """4.0 m/s: a big man's run, low and leaning, fists shut"""
    m = take(RUN, loop=True).retime(25 / 30); m.name = "chase"
    m.turn("Spine", R(X, np.full(m.F, 5.0))); m.turn("Spine1", R(X, np.full(m.F, 7.0))); m.turn("Spine2", R(X, np.full(m.F, 6.0)), keep=("LeftArm", "RightArm"))
    for sd, g in (("Left", 1), ("Right", -1)): m.turn(sd + "Arm", R(Y, np.full(m.F, -12.0 * g))); fingers(m, sd, M.curl_mix(M.RELAX, M.FIST, .75))
    ph = m.ph; gaze(m, 12 + 2.5 * np.cos(2 * tau * (ph - .40)), 0, 3 * np.sin(tau * (ph - .3)), k=.92)
    plant(m, dict(Left=(.27, .65), Right=(.73, 1.13)), 4.0, wide=.6, width=.22, roll_in=.07, roll_out=.17); return m

def idle0():
    m = M.stance(2); m.name = "stance"; return m

ALL = dict(stance=idle0, patrol=patrol, chase=chase)

if __name__ == "__main__":
    M.AS_MADE = True
    import strip, json
    for n in (sys.argv[1:] or ALL):
        m = ALL[n](); m.save(); print(json.dumps(M.report(m), default=str, indent=None)); print(strip.sheet(m, "s,f", 10, size=300)[0])
