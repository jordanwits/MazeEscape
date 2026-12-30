"""carry_jump: the pit jump with a prisoner in the fist. Made from the finished jump and carry_run, so run it after either changes: python clips_extra.py"""
import sys, json
import numpy as np
import motion as M, clips_carry as C
from motion import IX, FPS
def carry_jump():
    j = M.load("jump"); r = M.load("carry_run"); m = j.copy(); m.name = "carry_jump"
    for b, w in (("Spine", .35), ("Spine1", .55), ("Spine2", .70), ("Head", .6)):          # the load keeps his chest up: most of the way to how he runs with a man, the arms keep their own directions
        k = IX[b]; want = M.Ro.from_matrix(r.D[:, k]).mean().as_matrix(); new = M.mix(m.D[:, k].copy(), np.broadcast_to(want, (m.F, 3, 3)), w); m.turn(b, new @ m.D[:, k].transpose(0, 2, 1), keep=("LeftArm",) if b != "Head" else ())
    m.turn("LeftArm", M.R(M.X, 14.0)); g = M.grip(r).mean(0); h0 = r.hips.mean(0); d = m.hips - h0; i = np.arange(m.F)
    lagged = np.stack([np.interp(i - 1.5, i, d[:, k]) for k in range(3)], 1); at = g + lagged * (1, 1, .85); at[:, 2] += .03 * np.sin(np.pi * np.clip(i / (m.F - 1), 0, 1)); n = m.F          # the man follows the body a moment later and swings up a little over the gap
    C.hold(m, at, C.right_hand(np.full(n, 22.), 10., -4.), np.broadcast_to((-.72, .25, -.64), (n, 3))); C.hand_shape(m, "Right", C.GRAB_FIST, .1, 1.0); m = C.clean(m); short = float(np.linalg.norm(M.grip(m) - at, axis=1).max())
    # out of the run with the man and back into it: the same moments of the stride as the free jump, which both runs share
    a, b = (int(round(j.notes[k] * r.F)) for k in ("start_chase_phase", "end_chase_phase")); i = np.arange(m.F); k = r.F / M.load("chase").F
    for at_, w in ((a + i, 1 - M.ss(i / 6.)), (b - (m.F - 1 - i) * k, M.ss((i - (m.F - 11)) / 10.))):
        q = m.copy(); q.D, q.hips = r.sample(at_ % r.F); m = M.blend(m, q, w)
    m.loop = False; m.speed = j.speed; m.name = "carry_jump"; m.notes = {k_: v for k_, v in j.notes.items() if "chase" not in k_}; m.notes.update(arm_short_mm=round(short * 1000, 1), start_carry_run_frame=a, end_carry_run_frame=b, start_chase_frame=a); return m
if __name__ == "__main__":
    M.AS_MADE = True
    import strip
    m = carry_jump(); m.save(); print(json.dumps(m.notes), "grip z", M.grip(m)[:, 2].round(2)[::4]); e = M.prisoner(); print(strip.sheet(m, "s,f,q", 12, size=300, extra=e)[0], strip.video(m, extra=e))
