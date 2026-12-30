# Clown: the skeleton (fixed by the lead; rig, mesh, clips and Unity all follow this list)

116 bones. All of them deform bones (also those without weights). Blender roll 0 everywhere, heads and tails only. True metres (K = 1), soles at root height 0,
armature object `Clown_Rig`, mesh object `Clown`, file `Clown.fbx`, clips `Clown@<Name>.fbx` with Idle Patrol Chase Swing Flash Stagger Search Laugh Flinch Death.

| group | names | parent | bones |
|---|---|---|---|
| body | `mixamorig:*`, order of joints.py | | 52 |
| twist | `LeftArmTwist RightArmTwist` | Left/RightShoulder | 2 |
| | `LeftForeArmTwist RightForeArmTwist` | Left/RightForeArm | 2 |
| face | `Jaw` (hinge makeup.JAW), `EyeL EyeR` (centres head.EYE, mirrored) | Head | 3 |
| mallet | `Mallet` (in the right fist, points at the mallet's head) | RightHand | 1 |
| | `LeftGrip` (where the left fist belongs) | Mallet | 1 |
| ruffle | `Ruffle0..7`, each `_1 _2 _end`, every 45 degrees from 22.5, from the neck band to the outer edge | Spine2 | 24 |
| pompoms | `PomA PomB PomC`, `_1 _end` | the bone that carries most of it (Spine1, Spine, Hips) | 6 |
| hair | `HairTop HairL HairR`, `_1 _2 _end` | Head | 9 |
| trouser hems | `HemL0..3 HemR0..3`, `_1 _end` | Left/RightLeg | 16 |

- Twist: ArmTwist = Arm with .75 of its twist taken back; ForeArmTwist = ForeArm plus .65 of the hand's twist. Skin, sleeve and cuff share the same split, or one cuts through the other.
- `Mallet` and `LeftGrip` are keyed in every clip (tracks c, Rm, ur, ul, lh of ANIM.md). While the left hand is off the handle, LeftGrip sits at least 25 cm away from the left fist: the game reads that as "let go".
- `Ruffle` is keyed too: the clip holds what the handle on his shoulder and the head thrown back press down (hold.ruffle_press and the like). The game only adds a lag on top. Hair, Pom, Hem rest on their parents in the clips; the game swings them.
- `EyeL EyeR Jaw` are keyed from the tracks eyes and jaw.
- At most 4 bones on a point, sum 1.
- `ClownClips.json`: {"clips":[{"name","seconds","speed","steps":[phases 0-1],"enter","hit"}]}; speed and steps for Patrol, Chase, Stagger; enter = phase at which Patrol is joined from standing; hit = 1.30 only for Swing.
