# The Clown's animation library

> **Changed by the lead, 29 Dec 23:20: the carry on the shoulder.** On the finished suit the handle ran inside his right shoulder. `hold.SEAT` is 4 cm higher now and the handle swings 10 degrees further out behind him (`hold.OUTWARDS`, added to your `turn`). The new body "shoulder" in `hold.CAPS` shows it in `hold.check`. `cache/clips/stance.npz` is rebuilt. Every clip that starts, ends or stays in that pose (idle, patrol, search, laugh, flinch, swing, flash, death) has to be built again and looked at: suit at most dented, mallet's head at least 10 mm from head, hair at most brushed. Wrists are 4 degrees better than before.

`motion.py` clips, captures, curves, arms, head, fingers. `feet.py` boots. `hold.py` mallet and grips. `strip.py` pictures. `life.py` checks. `lib_demo.py` = nine short clips to copy from (`python lib_demo.py walk`). `from motion import *; import feet, hold, strip, life`. 30 fps, metres, z up, he faces -y, his left is +x, degrees everywhere. Turns `D` are world turns from the T-pose. Skin points are BIND points: `m.skin(co, W)`.

## A clip in the right order (the order matters)
```python
c = strides(KEY, (7.1, 22.0), 52, [(6, 19), (32, 45)])        # 1 capture on his skeleton, two uneven strides
m = c.copy(); m.name = "patrol"; wear(m, stance(1), curves(c)) # 2 his posture, the captured movement
aim(m, 9, 3, 8); amp(m, ("LeftArm",), 1.25)                    # 3 head, arms, spine: everything above the hips
feet.walk(m, plan, 2.2, tall=.6)                               # 4 boots, hips, legs
hold.on_shoulder(m, late=2, bounce=b); hold.grip(m)            # 5 the mallet, then the hands on it
hold.arms_free(m); live_fingers(m, "Left"); eyes_on(m)         # 6 free arm out of the suit, fingers, eyes
m.save(); life.check(m); strip.sheet(m, "s,f", 13)             # 7 look at it
```
Anything that moves spine or shoulders after step 5 tears the hands off: call the mallet and `grip` again. Nothing that moves hips or legs after step 4 without `feet.settle(m, kn)`.

## motion.py
| | |
|---|---|
| clips | `take(key, loop)` capture (A-pose rests are repaired by themselves, `notes["rest_arms"]`), `strides(key, lands, F, down)`, `load("run")`, `m.save()`, `stance(n)`, `freeze(m, frame, n)`, `rest(n)` |
| time | `m.retime(1.4)` seconds, `m.sample(warp({0: 0, .6: 20, 1.3: 39, 3.9: 117}, np.arange(118) / FPS))` = the clock of a take {second: captured frame}, `m.shift(6)` whole frames, `m.cut(10, 50)`, `m.mirror()`, `blend(a, b, w)`. All carry the tracks |
| tracks | `m.c m.Rm m.ur m.ul m.lh m.rh` (mallet), `m.jaw` 0..14, `m.eyes` (F,2) yaw, down; `m.down`; `m.mallet(c, Rm, ur=.115, ul=-.195, lh=1)` |
| captured movement | `curves(m)`, `wear(m, base, curves)`, `on_top(D, E, {"Head": .5})`, `together((D, 1), (E, w))`, `part(D["Head"], .4)`, `amp(m, ("Head",), 1.2)`, `lag(m, "LeftHand", 2)`, `borrow(m, other, ("LeftArm",), w)`, `offs(m, "LeftArm", Z, 10)`, `m.soften("Spine", .8)` |
| keys | `curve({0: 0, 12: 30, 40: 0}, m.f)` no overshoot, `spl(...)` soft, `turns_through({0: A, 9: B}, m.f)`, `gsmooth(x, 2, m.loop)`, `delay(x, 2, m.loop)` |
| one joint | `m.turn("Spine1", turn3(pitch, yaw, roll))` world, carries what is above; `keep=("LeftUpLeg",)`. `m.local(b)`, `m.set_local(b, L)`, `m.point("Head", x)`, `m.head("LeftHand")` |
| arms | `reach(m, "Left", wrist, hand, elbow)` true hinge, returns what is missing; `swing_arm(m, "Left", ahead=20, out=10, bend=15)`; `copy_arms(m, src)` |
| fingers | `hand_shape(m, "Left", CLAW, .6)` (RELAX FIST OPEN CLAW POINT DAINTY), `curl_mix(OPEN, FIST, w)`, `knead(m, "Left", 20 * w)`, `live_fingers(m, "Left")` |
| head | `aim(m, pitch, yaw, roll)` replaces only the slow part, nods stay; `gaze` locks it (poses only); `eyes_on(m, prey)` |

## feet.py
`plan = dict(Left=[dict(n0=6, nd=16, x=.15, y=-.60, yaw=-8, strike=24, lift=.05)], Right=[...])`: touches down at frame `n0`, stays `nd` frames, ankle there when flat, `yaw` on top of the 24.7 his feet are turned out anyway. The rest is in `feet.STEP`: `strike slap heel_off toe_off push pitch lift arc clear toes wide ease land`.
- `feet.walk(m, plan, speed, knee={"Left": 10}, tall=.6)`. By hand: `kn = feet.knees_out(m)` first, `feet.lay(m, plan, speed)`, `feet.settle(m, kn)`.
- One-shots: same `lay`, `speed` 0; a step with `n0=0` starts flat, one that reaches the last frame ends flat (`demo_step`).
- Standing: `feet.stand(m, {"Right": (-.3, .1)}, pitch={"Right": {0: 0, 20: -30, 40: 0}})` lifts a heel, the ball stays put.
- The boot rolls over heel edge, ball and tip without a slip at any angle; it bends 25 degrees, not more. `feet.check(m, real=True)` measures on the finished boots.

## hold.py
Mallet space: z along the handle to the head, fists on bare pole between -.399 and +.119, .106 apart at least. The thumb side always points to the mallet's head.
- `hold.on_shoulder(m, late=2, bounce=b, turn=5, fist=(0, 0, .02))` one-handed carry. `b = sum(hold.hops(m.t, (f + 2) / FPS, .015, loop=m.T) for f in (6, 19))`. Left hand joins at `ur=-.285, ul=-.395, lh=curve(...)` (`demo_hands`); any higher and it is under the ruffle.
- `hold.ready(m)` then `hold.grip(m, elbow=hold.READY_ELBOW)` two-handed carry of the chase. `hold.ride(m, hold.pose_in(m, "Spine2"), late=2)` any other carry.
- `hold.between(m)` mallet from both captured fists (swing), `hold.follow(m, ur=.1)` from the right hand.
- `hold.drag(m, fist, out=.74, lift=b)` head on the floor behind him; then `grip(m, elbow={"Right": (-.5, .8, -.3)}, slack={"Right": 25}, calm=.4)`. The mallet is short: bend him down until the fist is under .88 (`demo_drag`).
- `hold.hang(x, 2.0, .4, m.loop)` anything heavy arrives late and swings past; `hang_turn` for turns.
- `hold.mallet_free(m)` pushes the track out of his body, before `grip`. `hold.arms_free(m)` pushes a free arm out of the suit, after `grip`.
- `hold.grip(m, elbow, roll, smooth, slack, calm, squeeze)`: wrist and elbow are chosen for the whole clip at once. `m.notes["grip"]`: what is short, wrist bend, twist. `lh` between 0 and 1 carries the hand over and opens and shuts it.
- `hold.room(m)`, `hold.arm_room(m)`, `hold.check(m)`. Picture of the bodies: `strip.sheet(m, extra=lambda m, f: strip.cage(hold.caps_of(m, f)))`.

## strip.py, life.py
`python strip.py run --views=s,f --every=2 --wrap=11 --trail=8 --size=330`, views `f q s k b o r p`, degrees, `s^20` from above, `--zoom=0,1.6,1.3` face and fists, `--follow`, `--video --slow=2`. `python life.py run CAPTURE --strides=2 --sheet`. `strip.py --rebuild` after the suit changes.

## For the rig and Unity
- `hold.keys(m)`: `Mallet` against `RightHand`, `LeftGrip` against `Mallet`, turn and shift from rest in BIND axes. Rest place in BIND: `hold.BIND_C`, `BIND_R` (local mallet point p goes to `BIND_C + BIND_R @ p`), bone head at local z .115. `hold.bones(m)` = the same in the world.
- While `lh` = 0, LeftGrip waits in the mallet's head, so the game never pulls the free hand to it. `life.check` warns under 25 cm.
- `hold.ruffle_press(m)` (F,8): degrees the columns `Ruffle0..7` (22.5 + 45 i from straight ahead towards his left) must go down so that the handle lies on the cloth. Up to 55 on the right shoulder. Without it the handle goes through the ruffle. The previews show it.
- `m.notes["contact"]`: phases of a loop, seconds of a one-shot, for footsteps.

## Traps
1. `wear` before `feet`, `feet.knees_out` before the legs change, `grip` last.
2. A capture stands on bare feet and is slimmer: use its movement, never its feet or its arms unchecked.
3. `y` of a step too short for the speed = the boot brakes hard before landing (over 100 m/s2). Move it forward or raise `ease`.
4. Tilt the head to his left (roll +) while the mallet is on the right shoulder; roll under -5 puts the hair into it.
5. The finished suit hangs 2 to 5 cm outside the round bodies of `hold.room`: aim for +20 mm on trunk and thigh, the rules only catch what is wrong.
6. The free arm in the lunge of the swing cuts the belly (11 cm at frame 49 of the capture): the fists' way has to be drawn further forward there.
7. A loop in which the mallet turns once round raises an error in `hang_turn`; build it as a one-shot.
8. Starting Python takes 5 to 20 s while the machine is busy, a clip itself 1 to 3 s: keep several tries in one script.
