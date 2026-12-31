# The nurse's game mesh: who builds what, and the format

The sculpted nurse is finished and approved by the user; her look must not change. Finished parts: `cache/final/<part>.npz`
(`co` = A-pose, `nrm`, `tris`, `uv`, `tex`, ...), their pictures `../textures/nurse/<tex>_{BaseColor,Normal,MOS}.png`
(MOS = metallic R, occlusion G, smoothness A or B: look at `shot.py`/`scene.py` how they are read; normal maps OpenGL, Y+; v = 1 is the top row).
Now the light mesh for Unity is made. Model to follow: `../drifter/game.py`, `mouth.py`, `bake.py`, `holds*.py` (READ ONLY, never write into `../drifter`).
New code goes to `nurse/game/`, results to `nurse/game/cache/` and `../textures/nurse/game/`. Nothing in `Assets/` is touched by the builders.

## Shared code
- `game_base.py`: `NAMES`, `IX` (52 mixamorig bones), `a_pose()`, `t_pose()`, `BodyWeights`, `limit()`, `smooth_w()`, `to_t()`.
- `game/assemble.py [names] [--out=]`: checks the parts and joins them to `game/cache/game.pkl`. A part is only finished when this prints no WRONG line.
- `game/view.py tag z height views --pose=A|T|idle|walk|run|crouch|swing|carry|reach --pkl=<absolute> --tex=<absolute dir> [--clay=1 grey with relief, 2 bare geometry, 3 every garment in its own colour] --res= --w= --samples= --x= --y=`
  renders the real skinned mesh into `C:/Users/jorda/AppData/Local/Temp/claude/s/595746591596/scratchpad/r/<tag>.png`. Use your own prefix for tags.
- `game/check_poke.py <poses> --pkl=<absolute>`: where a lower layer shows through an upper one.

## File format: `game/cache/<who>.pkl`
A list of dicts: `name`, `group` (Body, Arms or Head: three separate meshes; Arms = sleeves and hands, split as in the Drifter), `mat` (cloth, skin, hair),
`x`, `n` (n,3 float64, A-pose, metres), `W` (n,52; at most 4 bones, sum 1, from `limit()`), `t` (m,3), `auv` (m,3,2: corner uv in the atlas, 0..1),
`xt`, `nt` (T-pose, from `to_t()`), optional `sh`/`sht` {shape name: (n,3) offsets in A/T} for the mouth. Points are split per part, not per uv seam.

## Who builds what
| who | parts | atlas and own rectangle (u0,v0,u1,v1) | triangles |
|---|---|---|---|
| head | head (with neck and chest skin), eye, teeth_u/l, gums_u/l, tongue, mouth lining, lashes; five `Mouth_*` shapes | Skin (0,0,.70,1); lashes: Hair (.88,0,1,.12) | 20k + lashes 0.8k |
| hands | hand_l, hand_r, then the grips | Skin (.70,0,1,1) | 8.6k |
| garments | top, trousers, cardigan, buttons | Cloth (0,.24,1,1) | 28k |
| hard | shoe, sole, sock, lace, steth, badge, pen (mat cloth); hair, hair_cap (mat hair) | Cloth (0,0,1,.24); Hair (0,0,.88,1) and (.88,.12,1,1) | 12k + hair 14k |

Each writes `../textures/nurse/game/part/<who>_<Skin|Cloth|Hair>_{BaseColor,Normal,MetallicOcclusionSmoothness}.png`, the full 4096 x 4096 canvas with only the
own rectangle filled (islands padded by 12 pixels or more, 3 pixels at the rectangle's edge left free) plus `<who>_<atlas>_mask.png` (255 where filled). `game/atlas.py` joins them.
Final maps: BaseColor RGBA (alpha = cut-out for hair, 1 elsewhere), Normal (tangent space of the LIGHT mesh, MikkTSpace, Y+), MetallicOcclusionSmoothness (metallic R, occlusion G, smoothness A).

## How to bake
Keep each sculpted part's own unwrap and only shift and scale whole islands into the atlas (turning by 90 degrees is fine if the normals are turned as well). Light and sculpted
mesh then share the uv, and the normal map needs no rays: per texel, light-mesh triangle -> own uv -> sculpted triangle at that uv -> its world normal including the painted normal map
-> tangent frame of the light mesh. Mikk tangents: Blender's `calc_tangents` as in `rig.py -- tangents`. Colours are copied.

## Weights (learned on the Drifter)
- A layer gets the weights of what it lies on: cardigan = top where it covers it, trouser waist = top, trouser hem = shoe, cuff = hand skin, neck and chest skin = the body below the top's neckline.
  All of them come from the same field: the nearest skin of `cache/body_L1.npz` (`W`), smoothed. Then nothing sinks into its neighbour.
- Weights change slowly: spine 8 cm, armpit 12 cm, throat 7.5 cm. Face, skull, hair, eyes, teeth: Head alone. Stethoscope and badge: as the cloth they lie on.
- What can never be seen (top under the closed parts of the cardigan, its short sleeves, trousers under the top, sock inside the shoe) is left out, with a margin of 2-3 cm: it cannot poke through, and it saves triangles.
- Open edges that can be looked into (cardigan front, hem, cuffs, neckline, trouser hem) need a visible inner side: render faces are culled from behind in Unity.

## Rules
Machine is shared with the user: `nice -n 5`, at most 3 threads or processes each, `OMP_NUM_THREADS=2`. No command longer than about 90 seconds in the foreground; longer ones in the background.
No downloads. No blood. No picture of her without clothes. Do not over-polish: one round of fixing what a player would see at normal viewing size (figure 500 pixels high, face 400 pixels), then stop.
