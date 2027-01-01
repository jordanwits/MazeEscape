# The trucker's game mesh: who builds what, and the format

The sculpted trucker is finished and approved by the user ("Put him in"); his look must not change. Finished parts: `cache/final/<part>.npz`
(`co` = A-pose, `nrm`, `tris`, `uv`, `tex`, ...), their pictures `../textures/trucker/<tex>_{BaseColor,Normal,MOS}.png`
(MOS = metallic R, occlusion G, smoothness A; normal maps OpenGL, Y+; v = 1 is the top row). Approved pictures: `renders/trucker_*.png`.
Now the light mesh for Unity is made. **Model to follow: `../nurse/game/*.py`** (and `../nurse/GAME.md`), older model `../drifter/game.py, mouth.py, bake.py, holds*.py`. All READ ONLY: copy what you
need into your own file in `trucker/game/` and change what is different. That is much faster than inventing your own.
New code goes to `trucker/game/`, results to `trucker/game/cache/` and `../textures/trucker/game/`. Nothing in `Assets/` is touched by the builders, no git.

## Shared code (ready, do not change; report faults)
- `game_base.py`: `NAMES`, `IX` (52 mixamorig bones), `a_pose()`, `t_pose()`, `BodyWeights`, `limit()`, `smooth_w()`, `to_t()`. His finger joints are the Drifter's (`joints.py`).
- `game/jaw.py`: where the lower jaw goes in each of the five mouth shapes (`drop(shape, x, share)`); head and beard both use it, so they move together.
- `game/wrist.py`: the same share of forearm and hand for hand skin and shirt cuff.
- `game/assemble.py [names] [--out=]`: checks the parts and joins them to `game/cache/game.pkl`. A part is only finished when this prints no WRONG line.
- `game/rig.py`, with `TRIAL=_<who>` for the tangents of your own parts (`cache/game_<who>.pkl` -> `cache/tangents_<who>.npz`).
- `game/view.py tag z height views --pose=A|T|idle|walk|walk3|run|run3|sneak|crouch|side|swing|carry|reach --pkl=<absolute> --tex=<absolute dir> [--clay=1 grey with relief, 2 bare geometry, 3 every garment in its own colour] --res= --w= --samples= --x= --y=`
  renders the real skinned mesh into `C:/Users/jorda/AppData/Local/Temp/claude/s/285626338292/scratchpad/r/<tag>.png`. Use your own prefix for tags.
- `game/check_poke.py <poses> --pkl=<absolute>`: where a lower layer shows through an upper one (part names and their order: RANK at the top of the file).
- All clip poses (`poses.py`) already hold his arms 5 degrees further out than the clips do (`SPREAD`): that is how he will stand in the game, because belly and vest need the room.

## File format: `game/cache/<who>.pkl`
A list of dicts: `name`, `group` (Body, Arms or Head: three separate meshes; Arms = shirt sleeves with cuffs and hands, split from the body as in the Drifter), `mat` (cloth, skin, hair),
`x`, `n` (n,3 float64, A-pose, metres), `W` (n,52; at most 4 bones, sum 1, from `limit()`), `t` (m,3), `auv` (m,3,2: corner uv in the atlas, 0..1),
`xt`, `nt` (T-pose, from `to_t()`), optional `sh`/`sht` {shape name: (n,3) offsets in A/T} for the mouth (`mixing.SHAPES`). Points are split per part, not per uv seam.

## Who builds what
| who | parts (names) | atlas and own rectangle (u0,v0,u1,v1) | triangles |
|---|---|---|---|
| head | `head` (with neck and the visible chest skin), `eye_*`, `teeth_u/l`, `gums_u/l`, `tongue`, mouth lining; five `Mouth_*` shapes. Lashes only if they are cheap (they sit behind sunglasses) | Skin (0,0,.70,1); lashes: Hair (.88,0,1,.12) | 15k |
| hair | `hair_under`, `hair_beard` (with moustache), `hair_head`: group Head, mat hair, with the five shapes from `jaw.py` | Hair: everything except (.88,0,1,.12) | 15k |
| hands | `hand_l`, `hand_r` (group Arms); afterwards the grips (`holds*.py`) | Skin (.70,0,1,1) | 8.6k |
| garments | `undershirt`, `shirt` (body part with collar), `sleeve_l`, `sleeve_r` (group Arms, with cuffs), `vest`, `jeans` | Cloth (0,.30,1,1) | 28k |
| hard | `boot`, `sole`, `belt`, `buckle`, `chain`, `zip`, `buttons` (cuff buttons: `cuffbuttons`, group Arms), `cap`, `shades` (frame and lenses; group Head), all mat cloth | Cloth (0,0,1,.30) | 15k |

Inner sides are their own parts named `<part>.in`, rims `<part>.rim` (see `check_poke.py`).
Each writes `../textures/trucker/game/part/<who>_<Skin|Cloth|Hair>_{BaseColor,Normal,MetallicOcclusionSmoothness}.png`, the full 4096 x 4096 canvas with only the
own rectangle filled (islands padded by 12 pixels or more, 3 pixels at the rectangle's edge left free) plus `<who>_<atlas>_mask.png` (255 where filled). `game/atlas.py` joins them.
Final maps: BaseColor RGBA (alpha = cut-out for hair, 1 elsewhere), Normal (tangent space of the LIGHT mesh, MikkTSpace, Y+), MetallicOcclusionSmoothness (metallic R, occlusion G, smoothness A).
The game loads them at 2048: what has to be read (the cap's print, the buckle) needs a generous share of the rectangle.

## How to bake
Keep each sculpted part's own unwrap and only shift and scale whole islands into the atlas (turning by 90 degrees is fine if the normals are turned as well). Light and sculpted
mesh then share the uv, and the normal map needs no rays: per texel, light-mesh triangle -> own uv -> sculpted triangle at that uv -> its world normal including the painted normal map
-> tangent frame of the light mesh. Mikk tangents: Blender's `calc_tangents` as in `rig.py -- tangents`. Colours are copied.

## Weights (learned on the other two)
- A layer gets the weights of what it lies on: vest = shirt where it covers it, jeans waist, belt and buckle = shirt hem, jeans hem = boot, cuff = hand skin (`wrist.py`), neck and chest skin = the body below the shirt's neckline.
  All of them come from the same field: the nearest skin of `cache/body_L1.npz` (`W`), smoothed. Then nothing sinks into its neighbour.
- Weights change slowly: spine 8 cm, armpit 12 cm, throat 7.5 cm. **He is heavy: the belly is one mass.** It follows Spine and Spine1 smoothly and takes as little as possible from the thighs (UpLeg): in `crouch` and `sneak` the thighs must slide under the belly, not drag it down.
- Everything from the nostrils up, skull, ears, hair, cap, sunglasses, eyes, teeth: Head bone alone (weight 1), or the glasses slide on the face. Beard: Head alone, the jaw's movement comes from the shapes.
- What can never be seen (shirt under the closed parts of the vest, skull and upper head hair under the cap, jeans under the shirt or vest, shaft of the boot inside the jeans, waistband behind the belt) is left out, with a margin of 2-3 cm: it cannot poke through, and it saves triangles.
  The vest is open in front and swings nowhere, but its armholes and front edges can be looked into from the side.
- Open edges that can be looked into (vest front, armholes and collar, shirt collar, cuffs, jeans hem) need a visible inner side: render faces are culled from behind in Unity. Only mat hair is drawn from both sides.
- The cap's mesh becomes a closed opaque surface: the holes are painted dark with relief in the normal map; no cut-out in mat cloth. The lenses are opaque too: dark green-grey, smoothness about .95; since the game has no reflections indoors, paint a faint soft sheen into their colour (lighter towards the bottom as approved).

## Rules
Machine is shared with the user: `nice -n 5`, at most 2 threads or processes each (`OMP_NUM_THREADS=2`), at most one Blender at a time each. No command longer than about 90 seconds in the foreground; longer ones in the background, independent slow parts side by side.
No downloads. No blood. No picture of him without clothes. Do not over-polish: one round of fixing what a player would see at normal viewing size (figure 500 pixels high, face 400 pixels), then stop.
Compare your result with the approved pictures (`renders/`, or `python ../shot.py <tag> z height views --pose=A --parts=...` of the sculpt) in the same light.
Trial files go to `C:/Users/jorda/AppData/Local/Temp/claude/s/285626338292/scratchpad/<who>/`.
