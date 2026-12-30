# The Jailor's motion: brief for the animators

Read `DESIGN.md` ("Who he is") first. A 2.8 m, roughly 350 kg old brute with an iron cage locked on a hunched head. Weight is everything:
nothing starts or stops at once, the mass leads and the limbs follow (chest after hips, head after chest, hands last), he drops into every step and
has to push himself up again. He is tired, patient, sure of himself. Never bouncy, never a stage zombie, never floaty, no robot loops.

## Tools (all in `Blender/jailor`, system Python, no Blender needed, seconds per run; `export PYTHONDONTWRITEBYTECODE=1`)
- `motion.py`: read it all. `take(key, loop)` puts a captured take on his skeleton (keys = files in `cache/mocap_raw`; report about them: scratchpad `maps/mocap.md`,
  full path `C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/maps/mocap.md`), `Motion` (turn, set_local, soften, arm/leg IK, retime with warp, shift, mirror, smooth), `plant()` nails feet to a floor
  running back at the code's speed, `stand_feet()`, `gaze()`, `fingers()` with RELAX/FIST/OPEN/CLAW, `stance()`, `carry()`, `grip()`, `prisoner()`, `curve()` for keyed values, `report()`, `slide()`.
- `strip.py`: `sheet(m, views, n, frames, size, zoom, extra)` draws contact sheets in about a second. **Look at every sheet with the Read tool**, side AND front, then the back or three-quarter; make a dense sheet
  (every 2nd frame) before calling a clip finished, because pops hide between sparse frames. `video()` writes an mp4 for the user.
- World axes: z up, he faces -y, his left is +x. Turns are world turns from the T-pose. 30 fps. Clips are in place: code moves the root.
- `motion.py` and `strip.py` are shared: do not change them. If you find a bug, work round it in your own file and report it. Copy a function into your file when you need a different version. You own exactly the files named in your task.
- Every clip function is deterministic and is saved with `m.save()` to `cache/clips/<name>.npz` plus a sheet `renders/anim_<name>.png` and `renders/anim_<name>.mp4`.
- Forearm twist bones will be added later and share the wrist's twist, so a hand turned up to about 90 degrees against the forearm is fine.

## What is already there
`clips.py` holds first versions of patrol and chase by the lead; `stance()` in motion.py is **the** standing pose. All standing clips begin and end on it, so everything blends.

## Numbers the game code fixes
| clip | loop | seconds | rules |
|---|---|---|---|
| idle | yes | 4 to 6 | around `stance()`, feet planted on STAND_XY. Slow heavy breathing (about 3 s a breath), a weight shift, tiny head and finger life |
| patrol | yes | 1.15 to 1.35 | exactly 2.2 m/s. Source: MutantWalk legs. Hips must not bob more than 16 cm; the current version sinks too deep into a lunge |
| chase | yes | 0.80 to 0.87 | exactly 4.0 m/s. Source: C_run. Frightening: low, leaning, unstoppable, arms working |
| jump | no | 1.23 | the leap over a pit (3.5 m wide, 6 m from take-off to landing, 7 m/s; ceiling 4.95 m, walls 2 m to either side). Rebuilt 2026-12-29 on J_jump, the running jump the first Jailor had. **Clip and code share the height**: JailorAI moves the root up and down on a sine squared (1.26 m, 0.864 s; level at both ends, so the frame the clip starts late does not show), the clip adds the rest, together the hips go from 1.4 to 3.4 m, the hood to 4.7 m. Left foot pushes off from the edge (frames 0 to 3), right knee high, drawn together over the middle of the pit, opened to reach the far side, left foot down on frame 26, right foot far ahead on 28, deep lunge with chest and head sinking on after the hips, runs on out of it at 4 m/s into chase frame 28. carry_jump is the same leap with the man in the right fist |
| grab | no | 1.733 (52 intervals) | upper body only in the game (everything from Spine up), over chase legs at up to 5 m/s and then over idle legs. Right hand shoots out and up by 0.80 s, is at full reach and closes at **0.95 s** at collar height (z 1.45 to 1.65, 1.10 to 1.35 m ahead, x -0.10 to -0.35), then lifts the prisoner clear of the floor and ends **exactly** on carry_idle's first frame at 1.70 s. Left hand comes up too, as if to block an escape. Begins from stance |
| carry_idle | yes | 2.5 to 3.5 | holds the prisoner by the scruff at arm's length, right fist, `grip()` near (-0.52, -0.98, 1.92). Prisoner's feet stay 0.30 to 0.45 m off the floor. The weight is felt: counter-lean, slow sag and heave |
| carry_run | yes | 0.73 to 0.83 | exactly **6.0 m/s**, he RUNS with the prisoner. Source: guard's Fast Run slowed. `grip()` may move at most 5 cm in x and y and 8 cm in z over the loop, average within 6 cm of carry_idle's. His right leg must not pass through the prisoner (`prisoner()` extra shows him). Left arm works for both, shoulders brace against the load |
| put_down | no | 1.4 to 1.6 | begins on carry_idle's first frame. Swings the prisoner forward and lets him **drop**: release at **0.63 to 0.70 s** with `grip()` at z 1.56 to 1.62, 0.95 to 1.2 m ahead, x -0.1 to -0.45, hand opens within 2 frames, a small contemptuous push, then he straightens and is back on `stance()` at the end. Note the release time in `m.notes["release"]` |
| flash_hit | no | 0.8 to 1.0 | the flashbang goes off in his face. Within 0.1 s the head snaps back and aside, both arms fly up over the cage, he gives ground with one step back of about 0.35 m and catches himself (his root stands still, so the hips really move back and the last frame has them back over the root by a second small step). Ends on stagger's first frame |
| stagger | yes | 2.8 to 3.6 | blind, walking at exactly **1.0 m/s** with uneven, wide, groping steps (at least two different step pairs in the loop); one forearm across the cage, the other hand feeling the air ahead, trunk reeling, head shaking. Must still look right when he stands against a wall |
| search | yes | 5 to 7 | standing, feet planted on STAND_XY, begins and ends on stance. He has lost someone: turns the whole upper body to one side, holds and listens with a tilted head, sinks to look low, sweeps to the other side, holds again, a slow angry breath. Head yaw up to about 70 degrees each way with the chest helping. Holds are as important as moves |

Common limits: nothing beyond |x| = 0.86 m (hands in flash_hit and put_down may touch 0.95), head top at most 2.95 m, sole never under z = -5 mm, planted feet slide less than 4 mm between frames, loops close without a jump in position or speed.
Smoothness: look at `biggest_acc` and find out why whenever a joint other than toes and hands exceeds 100 m/s^2 in anything but flash_hit and jump.

## Lead's answer to the director (binding)
- JUMP timing: the root is on the floor again at 0.864 s (`lands`), which is the length of the flight over every pit in the game, so the clip runs at its own speed. JailorAI then keeps 4 m/s until the clip is over. Change FLIGHT, SPAN, ARC and arc() in clips_loco.py only together with JailorAI's jump settings and its lift curve.
- JUMP take-off: the clip starts with the left foot just down, so he has to reach the edge on that foot. links.py writes the two moments of the chase and carry loops where that is so (`takeOffInMove`, `takeOffInCarryRun`); JailorAI changes his step rate a little on the last 10 m and lets him leap between 1.4 and 0.25 m before the link starts (the edge is 0.7 m behind it, and the foot he pushes off with stands that far in front of him).
- Soles dipping under the floor during fades: solved in the game (the body is lifted by the lowest sole). Do not change clips for it.
- Fades, footstep phases, grab layer 0.25 s in: I set them in Unity from your final numbers. State the final foot-down phases of every loop in your report.
- put_down: he may leave from 1.25 s on, so the hands must be clear of the thighs by then.

## USER FEEDBACK after watching all clips in the game (23:30). Binding, and it overrules every limit above and in the director's notes
"He looks stiff and unnatural." The measurements agree, and the lead's own limits caused it:
| | chest turns, yaw/pitch/roll | the capture it came from | head |
|---|---|---|---|
| carry_run | 8 / 6 / 3 deg | 54 / 5 / 15 | 4 / 5 / 4 |
| chase | - | hips yaw 11, bob 15 cm | 4 / 4 / 5 deg: locked |
| idle | 4 / 11 / 3 | 4 / 14 / 3 | |
1. **The capture is the motion.** Lay the hunch, the crouch and the bigger size on top as constant or slow offsets, and keep the captured curves of hips, spine, shoulders, neck, head and arms underneath with 80 to 110 percent of their range.
   Do not rebuild a joint out of sine waves (`s1`, `s2`): that is what looks like a machine. Sines may only nudge a captured curve.
2. **Nothing is locked.** The head looks at the prey but lags behind the chest, nods and tilts with every landing (8 to 15 deg in all). In carry_run the chest twists and rolls against the hips; the right arm's IK absorbs it, and the fist may
   wander 12 cm in x and y and 15 cm in z (its mean stays where it is). In chase the hips may bob 9 to 12 cm and yaw 12 to 20 deg.
3. **Break the symmetry and the metronome.** Left and right step differ in length, timing (1 to 2 frames) and height. Loops may hold two different strides (patrol up to 2.6 s, chase and carry_run up to 1.75 s) so that he does not repeat himself every step; report all four foot-down phases.
4. **Overlap.** A move starts in the hips and arrives in chest, shoulder, elbow, wrist and fingers one to three frames later each, and settles past its goal and back. Wrists and fingers are never still for longer than half a second.

## Lead's decision, 01:05 (binding for the revision round): the stance is now uneven
`stance()` in motion.py has been replaced, and `cache/clips/stance.npz` with it. Weight on his left leg (knee about 148), right hip dropped, left shoulder low, right shoulder and claw 30 cm ahead, head slightly tilted. This is the
director's "best fix" for the mirrored attention pose. Feet stay on STAND_XY and STAND_YAW, the hood is 3 cm higher. See `renders/stance_new.png` (left old, right new).
- Everything that calls `stance()` follows by itself, but **rebuild and look at every clip that starts or ends in it**: idle, search, grab (frame 0), put_down (last frame), flash_hit (frame 0). First and last frame must equal the new stance again.
- idle: the loop breathes around this pose, then shifts the weight over to the right leg and back once or twice. search keeps STAND_XY.
- grab and put_down: the fist's window stays exactly where it was (world height and distance), only the start or end pose changed.
- jump, chase, patrol, carry_idle, carry_run, stagger are not touched by this. `carry_jump.npz` is rebuilt by the lead from chase, jump and carry_run.
- If your script had copied numbers from the old pose, read them from `stance()` again.

## After the clips: room for the arms, the robe, the skin (29 Dec, final build)
`all.sh <blend> <fbx dir> <texture dir> 2048 mesh arms cloth paint` builds everything; give `arms` whenever robe, chain or a clip changes.
- `elbowroom.py` lets the robe hang as if the arms were not there and finds, per frame, how far each arm has to turn outwards to clear chain and robe (at most 17 degrees). Result: `cache/clips/arm_out.npz`, which `motion.load()` adds to every clip. Scripts that MAKE clips set `motion.AS_MADE = True` and read them without it.
- `robesim.py` then simulates the robe with the arms as obstacles; he lowers his arms in the first round, or a sleeve ends up on the wrong side of the elbow.
- `settle.py` sinks skin that would come through the cloth in any clip. It changes the mesh, so tangents and bake come after it.
- Skin and leg wraps under a shackle must follow the bone the shackle follows (`under_iron` in game.py), and cloth on the shoulder needs the same Arm / ArmTwist split as the skin (`twist_arm`), or one cuts through the other.
- The share of the hand's turn that ForeArmTwist takes stands in two places: `rigbones.py` and `controls.py` (.65).
- `rig.py` writes channels that never move as exactly still (`still_channels`). Without that, rounding gives each of them a key per frame in Unity.
