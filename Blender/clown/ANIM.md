# The Clown: how he moves

> **29 Dec 23:20, lead:** the shoulder carry moved (4 cm higher, 10 degrees further out, `hold.SEAT`, `hold.OUTWARDS`), `stance.npz` is rebuilt; see the note at the top of LIBRARY.md. A clip built before that does not fit the stance any more: build it again.

Read `ref/maps/clown-rig.md` (skeleton, motion library, rules) and `ref/maps/clown-mocap.md` (which capture for which clip, the swing's clock) first. This file says who moves and what is decided. Folder rules as in `DESIGN.md`: work only in `Blender/clown`, never in `Blender/jailor`, `Blender/drifter`, Unity or Assets; numpy and cv2 only, no Blender needed; at most 3 threads; look at every picture.

## Who moves
A thin old man, 2.1 m tall in his stoop, who was a trained circus clown for forty years. **Every movement was once a comic number and is now a hunt.** Light on his feet and long-limbed, in boots half a metre long: high knees, toes that slap down. He enjoys himself: he bounces, tilts his head like a bird, plays with the mallet as if it weighed nothing, and in the swing it suddenly weighs forty pounds. He is patient, then very fast. His eyes never leave the prey; the grin never changes.
Not the Jailor (heavy, brooding), not a zombie (broken), not a cartoon (rubber).

## The user's standing complaint about the last character: "stiff and unnatural"
The capture is the motion. Stoop, style and mallet are laid over it as slow offsets, 80 to 110% of the captured range of hips, spine, shoulders, neck and head stays. Nothing locked, nothing mirrored, nothing metronomic. All rules in `clown-rig.md` section 6 hold.

## The mallet
- 1.165 m long, handle along its local z (head up, +z), origin in the middle, head .62 m long along local x, radius .165 (`mallet.py`, `cache/mallet_lo.npz`; pole radius .021, clean pole from z -.45 to +.17). A fist needs .106 m of pole.
- It is **not glued to the right hand**. A clip owns a mallet track: centre `c` (F,3), turn `Rm` (F,3,3, world), and where each fist holds: `ur`, `ul` (F,), local z on the handle; `lh` (F,) 0..1 = how much the left hand holds it. The right hand always holds (except in Death at the end). Hands are solved onto the handle by IK, so grips are exact; the `Mallet` bone is a child of the right hand and gets keys relative to it, so sliding along the handle is allowed. The game keeps the left hand on `LeftGrip` when it is near it (under 12 cm) and leaves it alone when it is farther than 25 cm: so the left hand is either exactly on the handle or clearly away from it.
- Carrying (idle, patrol, search): **over the right shoulder, one-handed.** Right fist at about `ur` = -.30, in front of the right chest, handle over the shoulder on the ruffle, mallet head behind and beside his head. It bounces two frames late. The left hand is free and acts.
- Hunting (chase): both hands, `ur` +.115, `ul` -.195, across the chest and over the right shoulder, ready.
- The mallet must not pass through head, ruffle (radius .28 round the neck at z 1.75 to 1.95), trunk, thighs or floor.

## Tracks besides the body
`jaw` (F,) degrees, 0 = the modelled grin, 14 = laughing. `eyes` (F,2) yaw and pitch in degrees. Fingers are never dead: `cache/hands_grip.json` (from the hand sculptor, when it exists) gives his fist round the handle, otherwise `hand_shape(close=1)`.

## Clips (30 fps, in place, soles on z = 0, `cache/clips/<name>.npz`)
| name | seconds | loop | what |
|---|---|---|---|
| idle | 8 to 9 | yes | carries the mallet on the shoulder, weight on one leg, breath deep in the chest. Beats: bounces the mallet once on his shoulder; swings the right boot back and forward like a boy (Sad Idle legs); head tilts slowly and holds; the free fingers play an invisible piano. No beat twice in the loop |
| patrol | 1.7 to 1.8 | yes | 2.2 m/s, two different strides. A strut: toe slap after the heel, knees high, shoulders swinging, left hand loose and expressive. In the second stride he listens to one side |
| chase | 1.4 to 1.5 | yes | 4.0 m/s, two different strides. Bounding, gleeful, leaning in, face on the prey, mallet held ready with both hands, pumping |
| swing | 3.9 | no | the clock of `clown-mocap.md` 4.3: back and low, the tell (hangs .60 to .93 s, looks over his shoulder at the prey), stamp, blow, **contact exactly at 1.30 s (frame 39)** with the mallet head 1.4 to 1.7 m ahead of the root, falling through every height from 1.9 to .3 m while it is ahead, thumps on the floor, bounces, is hauled back up, laughs at it. Lunge of .35 to .5 m, the root stays. No part of the mallet above 2.2 m. Must start well from chase and end in the first frame of idle |
| flash | 1.0 | no | blinded: head whips away, left forearm over the eyes, mallet head drops and thumps on the floor behind his right side. Ends in the first frame of stagger |
| stagger | about 3 | yes | 1.0 m/s, blind. Drags the mallet by the right hand, head of it on the floor behind him, left hand gropes and rubs the eyes, cross-steps, giggles |
| search | 6 to 7 | yes | stands and looks for the prey: bird-like snaps of the head, holds, tilts; hand behind the ear; bends down and peers low; the body follows late |
| laugh | 2.8 to 3.2 | no | from idle's first frame and back to it: full laugh, shoulders shaking in bursts of three, four, two, jaw open, slaps his thigh, points at the prey |
| flinch | .6 | no | hit by a weapon, upper body only, played as an addition over anything: chest and head jerk back, he looks back at once, grinning |
| death | 3.6 to 4.2 | no | reels, drops on both knees, holds himself up on the mallet like on a cane, looks up, one last silent chuckle, topples forward, boots slap down last. Ends within .9 m ahead of the root, flat, lying still, mallet beside him |

Idle, patrol and search share the shoulder carry closely enough that a .2 s fade between them looks right. First frame of idle = `stance()`.
Speeds are for root scale 1. In a chase he grows to 2.8 times and the game then plays more patrol than chase at .6 of the rate, so patrol has to look good slowly too: no jitter, clear arcs.

## Checks for every clip
Planted boot slides under 4 mm a frame, soles never under -5 mm, boots do not pass through each other (toe .205 wide, tip .415 ahead of the ankle, feet turned out 12 to 25 degrees), fists on the handle within 5 mm, wrist bend at most 55 degrees, elbows and knees hinge the right way, loops closed in position and speed, no joint over 100 m/s2 except hands, toes and mallet, range per joint against the capture (`life.py`). Then the eye: sheet from the side and the front, a dense sheet, the video frame by frame at slow speed.
