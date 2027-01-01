# The trucker: shared brief

Third realistic player character for a dark co-op horror maze game, next to the Drifter (`../drifter`) and the night nurse (`../nurse`). Both are finished and in the game:
**read them, copy from them into your own files, never write into their folders.**
Look at `../drifter/renders/1_hero.png`, `3_face.png`, `../nurse/renders/1_turnaround.png` first: that is the quality, the style and the lighting to match.
This stage ends with pictures for the user's approval (turnaround, hero, face). No game mesh, no Unity yet.

## Who he is

A long-haul trucker in his mid-fifties, 1.80 m, about 125 kg, big hard belly over the belt, thick neck and arms. White American, ruddy, weathered, calm and hard to impress. He took a wrong exit three days ago.
Realistic and grungy: engine grease, road dust, sweat rings, worn edges. **No blood, no gore, no real brands, logos or names.** The user asked for one thing by name: **aviator sunglasses**. They must read at once, from the front and from three metres away.
Dirt: clearly less than the Drifter's (the user had the nurse cleaned up): about half his amount on skin, two thirds on cloth.

| Part | Look | sRGB guide |
|---|---|---|
| Cap | trucker cap: high foam front panel in dirty cream, mesh back and sides, curved brim with stitch rows and a worn edge, snap strap at the back, button on top; on the front a printed patch: a small lorry silhouette and the words LONG HAUL, cracked and faded | cream 196,184,156; brim and mesh faded red 128,46,38 |
| Aviators | classic teardrop lenses in a thin gold-coloured wire frame, double bridge, nose pads, wire temples with dark tips over the ears; lenses almost opaque, dark green-grey, a little lighter towards the bottom, smooth and reflecting, with fine scratches and a thumb smear | lens 22,26,22 to 58,60,48; frame 168,138,84 |
| Beard, hair | full beard, two hands of trouble: about 9 cm below the chin, bushy, moustache over the upper lip, brown going grey (greyest at the chin and beside the mouth); hair flattened by the cap, over the ears and down to the collar at the nape | brown 84,62,44, grey 150,142,130 |
| Skin | ruddy, sun-worn, broken veins on nose and cheeks, deep creases, paler forehead under the cap | 186,128,100 |
| Shirt | heavy cotton flannel, buttoned, collar, two chest pockets with flaps, long sleeves with buttoned cuffs, tucked in; two top buttons open over an off-white undershirt. Big check | forest green 66,92,62; dark bands 30,40,32; thin cream lines 196,188,156 |
| Vest | old padded body warmer, worn open over the shirt, horizontal quilting about 8 to 9 cm apart, puffy between the seams, short stand-up collar, zip, two slanted hand pockets, a small tear with grey wadding showing | washed-out olive 96,96,68; lining 60,58,48 |
| Jeans | straight, wide, worn denim under the belly, faded thighs, dirty hems | 78,90,106 worn to 128,136,144 |
| Belt | 38 mm dark brown leather, big oval brass-coloured buckle with a raised lorry front and rope edge; a steel wallet chain from a front belt loop to the back pocket on his right | leather 70,46,30; brass 150,118,64 |
| Boots | pull-on western work boots, rounded toe, low stacked heel (30 mm), stitched welt, scuffed toes; shaft inside the jeans | 92,62,40 |

## Files that exist (Blender/trucker)

- `cache/base_L0..3.npz` his bare body, unit scale, rest pose, made by `heavy.py`. **Same vertex numbers, faces and UVs as the Drifter's and the nurse's**, so landmarks, index lists and sculpts can be carried over point by point.
  Face, ears, skull, hands and feet are still exactly the Drifter's base; neck and under-chin are already heavier.
- `joints.py` (SCALE 1.086, LIFT .026, EYE, as the Drifter), `posing.py`, `body.py` (`weights_for`, `lean` does nothing, `tris_of`), `sculpt.py` (`Clay`), `kit/` (C++ cloth, SDF, BVH, UV raster), `tailor.py` (pattern pieces, sewing, draping;
  `Mannequin`, `Wear`, `pose()` = relaxed A-pose for draping, metres, feet on the floor, he looks along -y, his left is +x), `game_base.py` (T-pose, weights), `reach.py` (arms against belly in the game's clips), `measure.py` (his measurements: run it).
- `stance.py`: the standing pose of the pictures (`stance.pose()`, `stance.turns()`).
- `scene.py` / `shot.py`: pictures in the shared lighting. `python shot.py <tag> <z> <height> <views> --parts=<prefix>+<prefix> [--pose=A|stand --clay=1 --light=studio|hero|rake|game --res= --samples= --w=]`; the sheet lands in `$S/r/<tag>.png`,
  S = `C:/Users/jorda/AppData/Local/Temp/claude/s/285626338292/scratchpad`. `look.py` is a quicker clay look at any npz.
- Fabrics on disk (CC0): `../source_cc0/polyhaven/*`. **Download nothing.**

## Measurements (A-pose, metres)

Total height 1.855 with boots, eyes 1.735. Neck base z 1.54, neck girth about .50 (measure along the neck's own axis), arm joint (.217, .013, 1.478), elbow (.442, .002, 1.284), wrist (.622, -.074, 1.099); arms hang 49 degrees from the vertical for draping.
Chest z 1.38 girth 1.30; ribs z 1.28 1.29; belly z 1.13 1.35 (a round ball, not a cone: front y -.174 at z 1.40, -.263 at 1.30, -.301 at 1.15, -.246 at 1.05, back +.11, half width .207); under the belly z 1.02 1.26; seat z .92 1.22; crotch about z .79; thigh .73 to .76; knee z .52 .38; calf .43; ankle z .14 .23; upper arm about .48, forearm .36, wrist .17.

**The belt line, shared by shirt, jeans and belt:** the waistband's upper edge runs under the belly in front (z .985, y -.171) and over the hips behind (z 1.075, y +.124), girth 1.227, half width .213. The belly hangs over it a little in front.
The shirt is tucked in: below that line it lies within 3 mm of his skin and ends 4 cm further down; the jeans' waistband lies 5 mm or more from his skin; the belt lies on the waistband. Above the line the shirt blouses over the belt by 2 to 3 cm at the sides and back. That way shirt and jeans can be made at the same time by different people.
**The vest** ends just below the belt line at the back (about z .98) and hangs open, front edges about 22 cm apart at the chest and 30 cm at the belly, so belly, buttons and buckle are seen. At the flanks it must stay within 35 mm of his skin below z 1.25: his arms swing past there in the game.

## What a finished part is

`cache/final/<part>.npz` with `co` (n,3 A-pose), `stand` (n,3 standing pose), `tris`, `uv` (n,2 in 0..1, one per vertex, vertices split at texture seams), `kind` (`cloth|skin|hair|hard|eye`), `tex` (name of the texture set, or leave out and give
`color` linear rgb, `rough`, `metal`), optionally `nrm`, `nrm_stand` (split vertices need shared normals or seams show), `alpha=1` for cut-out.
Textures: `../textures/trucker/<tex>_BaseColor.png` (alpha = cut-out where needed), `<tex>_Normal.png` (OpenGL, Y+), `<tex>_MOS.png` (R metallic, G occlusion, A smoothness), at most 4096. `kit.raster` already writes v = 1 in the top row: do not flip.
Prefixes: `head_*`, `hair_*` (beard and hair), `cap_*`, `shades_*`, `hands_*`, `boots_*`, `jeans_*`, `belt_*`, `shirt_*`, `vest_*`. Loose garments only need `cache/<garment>.npz` in the format of `tailor.Drape.save` plus `stand` (same vertex order as `co`);
`cloth_tex.py` (written by the main session) turns shirt, vest and jeans into final parts with textures.
Everything must be made by a script in this folder that can be run again from the files above; docstring at the top, dense style like the neighbours, no leftovers.

## Faults the user caught before: check for these yourself before you report

1. Thumbs lie opposite the fingers, never on their side. Hands must not look like cylinders, wooden or lumpy; no stripes in the palm.
2. No repeated, evenly spaced or drawn-looking lines on skin. Skin detail is soft and low in contrast.
3. No garment poking through another, no holes into nothing, no ring of cloth bunched at the ankle, no roof-tile folds.
4. No body parts that look like stacked simple shapes; clothes hang from the shoulders and the belly and have weight.
5. Dirt sits where it would really collect (seams, hems, knees, seat, cuffs, pockets, belly), never a uniform noise, no straight edges in stains, no camouflage blotches.
6. Hair turned grey-white under lamps because of its specular light: keep hair roughness high, normals smooth, and look at it in `--light=studio` and `--light=game`.
7. Faces: open lids, no drooping outer corners; a clearly Caucasian man here.

Look at every picture you render, from the front, the side and the back, before calling it good. Judge at normal viewing size: he is seen from metres away in the dark.
**Do not over-polish**: get the part right, one round of corrections, stop. The user said about the first character that it went overboard.

## Working on a shared computer

- The user is working on this machine and five other builders run at the same time: at most 2 threads for simulation (`tailor.THREADS`, `threads=`), 2 for renders, `nice -n 5`. Never kill processes you did not start.
- Keep each command under about a minute; split longer work into pieces and run independent pieces at the same time in one call. Low resolution first.
- Always use absolute paths; the shell's folder can change between calls.
- Only write your own files. Do not touch `joints.py, posing.py, body.py, heavy.py, tailor.py, stance.py, scene.py, shot.py, sculpt.py, kit/`, Unity's `Assets/`, git, or anything under `../drifter` and `../nurse`. If one of the shared files is wrong, say so in your report.
- Trial files go into `$S/<part>/`, not into this folder.
