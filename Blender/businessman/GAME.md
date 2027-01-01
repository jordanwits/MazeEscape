# The businessman's game mesh: who builds what, and the format

The sculpted businessman is finished and approved by the user ("Put him in"); his look must not change. Finished parts: `cache/final/<part>.npz`
(`co` = A-pose, `nrm`, `tris`, `uv`, `tex`, ...), their pictures `../textures/businessman/<tex>_{BaseColor,Normal,MOS}.png`
(MOS = metallic R, occlusion G, smoothness A; normal maps OpenGL, Y+; v = 1 is the top row). Approved pictures: `renders/businessman_turnaround.png`, `businessman_hero.png`, `businessman_face.png`. Design facts: `BRIEF.md`.
Now the light mesh for Unity is made. **Models to follow: `../trucker/game/*.py`** (and `../trucker/GAME.md`) **and `../nurse/game/*.py`**, older: `../drifter/game.py, mouth.py, bake.py, holds*.py`. All READ ONLY: copy what you
need into your own file in `businessman/game/` and change what is different. That is much faster than inventing your own.
New code goes to `businessman/game/`, results to `businessman/game/cache/` and `../textures/businessman/game/`. Nothing in `Assets/` is touched by the builders, no git.

## Shared code (ready, do not change; report faults)
- `game_base.py`: `NAMES`, `IX` (52 mixamorig bones), `a_pose()`, `t_pose()`, `BodyWeights`, `limit()`, `smooth_w()`, `to_t()`. His skeleton is exactly the Drifter's (`joints.py`).
- `game/wrist.py`: the same share of forearm and hand for hand skin, shirt cuff, jacket sleeve end and watch.
- `game/assemble.py [names] [--out=]`: checks the parts and joins them to `game/cache/game.pkl`. A part is only finished when this prints no WRONG line.
- `game/rig.py`, with `TRIAL=_<who>` for the tangents of your own parts (`cache/game_<who>.pkl` -> `cache/tangents_<who>.npz`).
- `game/view.py tag z height views --pose=A|T|idle|walk|walk3|run|run3|sneak|crouch|side|swing|carry|reach --pkl=<absolute> --tex=<absolute dir> [--clay=1 grey with relief, 2 bare geometry, 3 every garment in its own colour] --res= --w= --samples= --x= --y=`
  renders the real skinned mesh into `C:/Users/jorda/AppData/Local/Temp/claude/s/251726149177/scratchpad/r/<tag>.png`. Use your own prefix for tags.
- `game/check_poke.py <poses> --pkl=<absolute>`: where a lower layer shows through an upper one (part names and their order: RANK at the top of the file).
- Environment variables of these tools start with `SUIT_` (the trucker's with `TRUCKER_`).
- Arms hang as the clips have them, no extra spread (`SPREAD` 0 in `poses.py` and `holds_hand.py`): measured, his sleeves keep at least 14 mm from the jacket in idle, walk, run, crouch and sneak.

## File format: `game/cache/<who>.pkl`
A list of dicts: `name`, `group` (Body, Arms or Head: three separate meshes; Arms = jacket sleeves, cuffs, hands, watch, ring, sleeve buttons, split from the body as in the Drifter), `mat` (cloth, skin, hair),
`x`, `n` (n,3 float64, A-pose, metres), `W` (n,52; at most 4 bones, sum 1, from `limit()`), `t` (m,3), `auv` (m,3,2: corner uv in the atlas, 0..1),
`xt`, `nt` (T-pose, from `to_t()`), optional `sh`/`sht` {shape name: (n,3) offsets in A/T} for the mouth (`mixing.SHAPES`). Points are split per part, not per uv seam.

## Who builds what
| who | parts (names) | atlas and own rectangle (u0,v0,u1,v1) | triangles |
|---|---|---|---|
| head | `head` (with neck and the chest skin that shows in the open collar), `eye_l`, `eye_r`, `teeth_u/l`, `gums_u/l`, `tongue`, mouth lining; five `Mouth_*` shapes; `lashes` | Skin (0,0,.70,1); lashes: Hair (.88,0,1,.12) | 20k |
| hair | `hair_under`, `hair_sides`, `hair_top`: group Head, mat hair | Hair: everything except (.88,0,1,.12) | 11k |
| hands | `hand_l`, `hand_r` (group Arms); afterwards the grips (`holds*.py`) | Skin (.70,0,1,1) | 8.6k |
| garments | `jacket`, `sleeve_l`, `sleeve_r` (group Arms), `hanky` (the handkerchief in the breast pocket), `shirt` (front that shows in the V), `collar` (shirt collar with its stand), `cuff_l`, `cuff_r` (shirt cuffs, group Arms), `tie`, `trousers`, `sock` | Cloth (0,.24,1,1) | 28k |
| hard | `shoe`, `sole`, `lace`, `belt`, `buckle`, `buttons` (jacket front and shirt), `sleevebuttons` (group Arms), `watch` (case and strap, group Arms), `ring` (group Arms), `ear` (the earpiece, group Head), all mat cloth | Cloth (0,0,1,.24) | 11k |

Inner sides are their own parts named `<part>.in`, rims `<part>.rim` (see `check_poke.py`).
Each writes `../textures/businessman/game/part/<who>_<Skin|Cloth|Hair>_{BaseColor,Normal,MetallicOcclusionSmoothness}.png`, the full 4096 x 4096 canvas with only the
own rectangle filled (islands padded by 12 pixels or more, 3 pixels at the rectangle's edge left free) plus `<who>_<atlas>_mask.png` (255 where filled). `game/atlas.py` joins them.
Final maps: BaseColor RGBA (alpha = cut-out for hair, 1 elsewhere), Normal (tangent space of the LIGHT mesh, MikkTSpace, Y+), MetallicOcclusionSmoothness (metallic R, occlusion G, smoothness A).
The game loads them at 2048: what has to be read needs a generous share of the rectangle. First-person players see his own hands, cuffs and sleeve ends from close by.

## How to bake
Keep each sculpted part's own unwrap and only shift and scale whole islands into the atlas (turning by 90 degrees is fine if the normals are turned as well). Light and sculpted
mesh then share the uv, and the normal map needs no rays: per texel, light-mesh triangle -> own uv -> sculpted triangle at that uv -> its world normal including the painted normal map
-> tangent frame of the light mesh. Mikk tangents: Blender's `calc_tangents` as in `rig.py -- tangents`. Colours are copied.

## Weights (learned on the other three)
- A layer gets the weights of what it lies on: jacket = the torso's skin below it, shirt front and tie = jacket where it covers them, trouser waist, belt and buckle = the same field at the belt line, trouser hem = shoe, cuffs and sleeve ends = hand skin (`wrist.py`), neck and chest skin = the body below the shirt's collar.
  All of them come from the same field: the nearest skin of `cache/body_L1.npz` (`W`), smoothed. Then nothing sinks into its neighbour.
- Weights change slowly: spine 8 cm, armpit 12 cm, throat 7.5 cm.
- The jacket's skirt (below the belt line) lies over the thighs: in `crouch`, `sneak` and `run` the thighs must lift it, not come through it. It blends from Hips to the nearer UpLeg, as the nurse's cardigan and top do; the vent at the back and the two front corners may open.
- Everything from the nostrils up, skull, ears, hair, earpiece, eyes, teeth: Head bone alone (weight 1).
- What can never be seen (shirt and trousers under the closed jacket, shirt sleeves inside the jacket's, belt behind the closed jacket, feet and socks inside the shoes, skull under the dense hair, tie below the button) is left out, with a margin of 2-3 cm: it cannot poke through, and it saves triangles.
  Mind what can be looked at after all: the belt's front and buckle between the jacket's open front corners, trouser front below the button, shirt and tie in the whole V from above (players look down at themselves), the sock when the trouser leg rises in crouch.
- Open edges that can be looked into (jacket front edges, lapels, hem, vent, sleeve ends, collar, cuffs, trouser hems) need a visible inner side: render faces are culled from behind in Unity. Only mat hair is drawn from both sides.
- Mat cloth is one opaque material without cut-out. Metal: the game has no reflections indoors; metallic 1 turns nearly black there. Keep metallic at about .35-.55 and put the brightness into the colour.

## Rules
Machine is shared with the user and other builders: `nice -n 5`, at most 2 threads or processes each (`OMP_NUM_THREADS=2`), at most one Blender at a time each. No command longer than about 60 seconds in the foreground; longer ones in the background, split into independent parts, check scripts done within a minute.
No downloads. No blood. No picture of him without clothes. Do not over-polish: one round of fixing what a player would see at normal viewing size (figure 500 pixels high, face 400 pixels), then stop.
Compare your result with the approved pictures (`renders/`, or `python ../shot.py <tag> z height views --pose=A --parts=...` of the sculpt) in the same light.
Trial files go to `C:/Users/jorda/AppData/Local/Temp/claude/s/251726149177/scratchpad/<who>/`.

## Result (2027-01-01): in Unity, lobby place 4
- Rebuild everything: the builders one after the other (`garments.py --res=4096`, `hands_game.py mesh` + `bake`, `hair_game.py edge tex pick parts`, `head_all.sh`, `hard_all.sh`), then `all.sh`, then `holds.py --json`. Head and hard parts take weights from `cache/garments.pkl`: after every change there run `head.py` and `hard_all.sh` again before `all.sh`. Only weights of the clothes changed: `QUICK=1 python garments.py parts tangents bake --res=4096`.
- 77648 triangles (head 20745, hair 10888, hands 9152, garments 27431, hard 9432). `SPREAD` stays 0, so no `armSpread` in Unity.
- Dark jagged spots at the front armpit in the walk were faces folded over whose smooth normals point away, not holes. `garments_fold.py` measures them per pose for settings of `PULL`, `PIT` ...; `PULL=(.03,.12,.8)`, `PIT=.15` took the walk from 10.4 to 3.1 cm2.
- Unity: copy `export/businessman/Businessman.fbx` and the nine maps to `Assets/Characters/Businessman/{Models,Textures}`, make the folder `Materials` once, refresh, then Tools > Players > Set Up Businessman From Blender Export (`BusinessmanModelSetup.cs`, numbers from `measure.py`).
