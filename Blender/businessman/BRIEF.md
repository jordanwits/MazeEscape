# The businessman: shared brief

Fourth realistic player character for a dark co-op horror maze game, next to the Drifter (`../drifter`), the night nurse (`../nurse`) and the trucker (`../trucker`). They are finished:
**read them, copy from them into your own files, never write into their folders.** Another session is working in `../trucker` right now: take from it what you need, change nothing there.
Look at `../drifter/renders/1_hero.png`, `3_face.png`, `../nurse/renders/1_turnaround.png`, `../trucker/renders/trucker_turnaround.png` first: that is the quality, the style and the lighting to match.
This stage ended with pictures for the user's approval (turnaround, hero, face). The game mesh and Unity: GAME.md.

## Who he is

A middle manager in his mid-forties, 1.80 m, narrow shoulders, a small soft stomach. He missed a turning on the way to a meeting two days ago. White American, pale office skin, tired, still trying to look in charge.
His suit has been slept in, sweated in and crawled in. Realistic and grungy: creases, damp hems, dust, mud on the knees, sweat rings. **No blood, no gore, no real brands, logos or names.**
He must read as "businessman" at once from three metres away in the dark: a light grey suit from shoulder to shoe, the white V of the shirt, the dark red tie in it.
Dirt: clearly less than the Drifter's (the user had the nurse cleaned up): about a third of his amount on skin, half on cloth.

| Part | Look | sRGB guide |
|---|---|---|
| Hair | dark brown, grey at the temples; short back and sides (1 to 2 cm), a side parting on his left, the top 7 to 9 cm long, combed back with gel two days ago, now come apart: several strands fall over the forehead to his right; hairline gone back a little at the corners | brown 58,42,32, grey 140,134,126 |
| Face | **his own skull, nothing like the Drifter's** (the user, 2026-12-31: "too similar to the first guy"): long and narrow, sloping high forehead, long hooked nose, smaller close-set eyes under heavy, low, level brows, narrow mouth, hollow cheeks, narrow chin; tired eyes with bags, worry lines between the brows, two days of stubble with some grey in it; brown eyes | skin 204,160,134, sallow |
| Jacket | single-breasted suit jacket, two dark horn buttons, **the upper one done up**, notch lapels 8 cm wide, padded natural shoulders, two flap pockets, a breast welt pocket with the corner of a crumpled white handkerchief, four small buttons on each sleeve, one vent in the back; creased at elbows and waist, collar a little askew; the back seam of his left armhole split over 5 cm with pale wadding showing | light warm grey 142,140,134, fine plain weave; lining dark burgundy 62,26,30 |
| Trousers | same cloth, flat front, slanted side pockets, two welt pockets behind, the pressed crease just about left; baggy knees, one soft break over the shoe, muddy damp hems, a big smear of mud on his left knee | as the jacket |
| Shirt | cotton, yellowed white, spread collar, top button undone, one collar point bent up a little; cuffs showing 12 to 15 mm under the sleeves | 208,200,178; sweat 190,168,120 |
| Tie | dark red silk with thin diagonal stripes in dull gold (4 mm wide, 40 mm apart), pulled loose: the knot hangs 5 cm below the collar button and 12 mm to his right; 8 cm wide blade, runs down behind the jacket button | red 112,26,32; gold 160,130,80 |
| Belt | black leather 32 mm, plain steel frame buckle, mostly under the jacket | 34,32,31 |
| Shoes, socks | black cap-toe Oxfords, scuffed to grey at the toes, dull, mud on the welt; thin dark blue-grey socks | leather 36,34,33; socks 44,48,58 |
| Extras | steel watch with a white dial and a black strap on his left wrist, glass cracked, half under the shirt cuff; gold wedding ring; **a black phone earpiece with a short boom still on his right ear** | |

## Files that exist (Blender/businessman)

- `cache/base_L0..3.npz` his bare body, unit scale, rest pose, made by `soft.py`. **Same vertex numbers, faces and UVs as the other three characters'**, so landmarks, index lists and sculpts can be carried over point by point.
  Neck, hands and feet are still exactly the Drifter's base; the head gets its own skull in `face.py` (`shape()`), and everything worn on it goes through the same function.
- `joints.py` (SCALE 1.086, LIFT .026, EYE; exactly the Drifter's skeleton), `posing.py`, `body.py` (`weights_for`, `lean` does nothing, `tris_of`), `sculpt.py` (`Clay`), `kit/` (C++ cloth, SDF, BVH, UV raster), `tailor.py` (pattern pieces, sewing, draping;
  `Mannequin`, `Wear`, `pose()` = relaxed A-pose for draping, metres, feet on the floor, he looks along -y, his left is +x), `game_base.py` (T-pose, weights), `reach.py` (arms against the trunk in the game's clips), `measure.py` (his measurements: run it), `check_layers.py`.
- `stance.py`: the standing pose of the pictures (`stance.pose()`, `stance.turns()`; the relaxed fingers in it are already the good ones, use them as they are).
- `scene.py` / `shot.py`: pictures in the shared lighting. `python shot.py <tag> <z> <height> <views> --parts=<prefix>+<prefix> [--pose=A|stand --clay=1 --light=studio|hero|rake|game --res= --samples= --w=]`; the sheet lands in `$S/r/<tag>.png`,
  S = `C:/Users/jorda/AppData/Local/Temp/claude/s/251726149177/scratchpad`. `look.py` is a quicker clay look at any npz.
- Fabrics on disk (CC0): `../source_cc0/polyhaven/*`. **Download nothing.**

## Measurements (A-pose, metres)

Total height 1.855, eyes 1.735. Neck base z 1.54, neck girth about .40 (measure along the neck's own axis), arm joint (.195, .013, 1.474), elbow (.386, .002, 1.247), wrist (.536, -.074, 1.036); arms hang 40 degrees from the vertical for draping, about 15 in the standing pose.
Girths: chest z 1.38 1.095; ribs z 1.28 1.03; waist z 1.17 .945; stomach z 1.10 .965 (front y -.180, the furthest point); belt .966; hips z .98 .95; seat z .92 .98 (back y +.099); crotch z .838; thigh .54 to .60; knee z .52 .36; calf .36; ankle z .14 .23; upper arm .34, elbow .26, forearm .28, wrist .177.

**The layers, so that several people can work at the same time.** Distances from his bare skin:
- *Belt line*, shared by shirt, trousers and belt: the waistband's upper edge runs z 1.035 in front (y -.162) to z 1.055 behind (y +.083), girth .966, half width .176. Waistband 5 mm off the skin, the belt on it.
- *Shirt*: at most 5 mm from his skin wherever the jacket covers it (chest, back, flanks), ends 4 cm below the belt line inside the trousers (within 3 mm there); above the belt it may blouse by 10 mm, no more. Collar stand 35 mm high round the neck, its top at about z 1.575 in front and 1.605 behind. **No full sleeves**: they would only fight with the jacket. The shirt ends in the jacket's armhole; each cuff is a separate piece running 11 cm up the forearm.
- *Tie*: lies on the shirt, knot up to 22 mm thick, blade 3 mm.
- *Jacket*: never closer than 8 mm to his skin, so that the shirt fits under it, 14 mm along the middle of the chest for the tie. Chest about 1.20 round, 1.08 at the closed button (z about 1.13), 1.10 at the hem; hem z .86 behind, .84 in front with rounded corners. The V of the lapels starts at the button and opens to the collar; the jacket's collar hugs the shirt collar and leaves 15 mm of it visible behind.
  At the flanks it stays within 30 mm of his skin below z 1.25: his arms swing past there in the game. Sleeves end 10 mm above the wrist joint, shirt cuffs 12 to 15 mm further down.
- *Trousers*: hem touches the instep in front and ends about 2.5 cm above the floor behind.

## What a finished part is

`cache/final/<part>.npz` with `co` (n,3 A-pose), `stand` (n,3 standing pose), `tris`, `uv` (n,2 in 0..1, one per vertex, vertices split at texture seams), `kind` (`cloth|skin|hair|hard|eye`), `tex` (name of the texture set, or leave out and give
`color` linear rgb, `rough`, `metal`), optionally `nrm`, `nrm_stand` (split vertices need shared normals or seams show), `alpha=1` for cut-out.
Textures: `../textures/businessman/<tex>_BaseColor.png` (alpha = cut-out where needed), `<tex>_Normal.png` (OpenGL, Y+), `<tex>_MOS.png` (R metallic, G occlusion, A smoothness), at most 4096. `kit.raster` already writes v = 1 in the top row: do not flip.
Prefixes: `head_*`, `hair_*`, `hands_*`, `watch_*`, `ring_*`, `ear_*`, `shoes_*`, `socks_*`, `trousers_*`, `belt_*`, `shirt_*`, `tie_*`, `jacket_*`. Loose garments only need `cache/<garment>.npz` in the format of `tailor.Drape.save` plus `stand` (same vertex order as `co`);
`cloth_tex.py` (written by the main session) turns jacket, trousers, shirt and tie into final parts with textures.
Everything must be made by a script in this folder that can be run again from the files above; docstring at the top, dense style like the neighbours, no leftovers.

## Faults the user caught before: check for these yourself before you report

1. Thumbs lie opposite the fingers, never on their side. Hands must not look like cylinders, wooden or lumpy; no stripes in the palm.
2. No repeated, evenly spaced or drawn-looking lines on skin. Skin detail is soft and low in contrast.
3. No garment poking through another, no holes into nothing, no ring of cloth bunched at the ankle, no roof-tile folds.
4. No body parts that look like stacked simple shapes; clothes hang from the shoulders and have weight.
5. Dirt sits where it would really collect (seams, hems, knees, seat, cuffs, pockets), never a uniform noise, no straight edges in stains, no camouflage blotches.
6. Hair turned grey-white under lamps because of its specular light: keep hair roughness high, normals smooth, and look at it in `--light=studio` and `--light=game`.
7. Faces: open lids (upper lid about 4 mm above the middle of the pupil), no drooping outer corners; a clearly Caucasian man here.

Look at every picture you render, from the front, the side and the back, before calling it good. Judge at normal viewing size: he is seen from metres away in the dark.
**Do not over-polish**: get the part right, one round of corrections, stop. The user said about the first character that it went overboard.

## Working on a shared computer

- The user is working on this machine, a second session is building the trucker, and six other builders run at the same time: at most 2 threads for simulation (`tailor.THREADS`, `threads=`) and for renders, `nice -n 10`, one heavy job per builder at a time. Never kill processes you did not start.
- **Keep every command under about a minute**: coarse meshes and low resolution (1024 or 2048) until the shape is right, the full 4096 bake once at the end in the background. Split longer work into pieces.
- Always use absolute paths; the shell's folder can change between calls.
- Only write your own files. Do not touch `joints.py, posing.py, body.py, soft.py, tailor.py, stance.py, scene.py, shot.py, sculpt.py, kit/`, Unity's `Assets/`, git, or anything under `../drifter`, `../nurse` and `../trucker`. If one of the shared files is wrong, say so in your report.
- Trial files go into `$S/<part>/`, not into this folder.
