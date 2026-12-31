# The night nurse: shared brief

Second realistic player character for a dark co-op horror maze game, next to the Drifter (`../drifter`, finished, **read only, never write there**).
Look at `../drifter/renders/1_hero.png`, `3_face.png` and `8_in_game_look.png` first: that is the quality, the style and the lighting to match.
This stage ends with pictures for the user's approval (hero, turnaround, face). No game mesh, no Unity yet.

## Who she is

A nurse in her mid-thirties at the end of a double night shift who took a wrong turn. Exhausted, alert, not glamorous. Realistic and grungy: weeks of dirt, grease,
dust, worn edges. **No blood, no gore, nothing sexualised**; her uniform is loose and practical.

| Part | Look | sRGB guide |
|---|---|---|
| Scrub trousers | loose straight leg, elastic/drawstring waist hidden under the top, one patch pocket on the thigh, hems trodden a little, resting on the shoes | faded teal 104,140,138 |
| Scrub top | V-neck, short sleeves (hidden under the cardigan), boxy, hip length, one chest pocket on her left, two lower patch pockets, side vents | same teal, a little more washed out on top |
| Cardigan | old hip-length knit, worn open, sleeves to the wrist, ribbed cuffs, hem and front band, two patch pockets, stretched out of shape, pilling, one pulled hole at the elbow | faded navy, now slate 92,102,122 |
| Shoes | chunky white leather nursing trainers gone grey, laces, scuffed toes, thick sole; short ribbed socks | off-white 196,190,178 |
| Hair | dark chestnut brown, swept back from the face into a messy low bun, a cheap ballpoint pen stuck through it, loose strands at temples, ears and nape | 58,38,28, lighter ends 92,62,44 |
| Skin | warm olive-tan, tired: dark circles, chapped lips, faint sheen; soot and dust like the Drifter's, but lighter | 176,128,98 |
| Eyes | dark brown, slightly bloodshot | iris 62,40,24 |
| Extras | grey stethoscope round the neck, white ID badge with a clip on the chest pocket, the pen in the hair | |

## Files that exist (Blender/nurse)

- `cache/base_L0..3.npz` her bare body, unit scale, rest pose. **Same vertex numbers, faces and UVs as the Drifter's** `../drifter/cache/base_L*.npz`,
  so any landmark, index list or per-vertex sculpt of his can be carried over point by point.
- `joints.py` (SCALE 1.095, LIFT .055, EYE), `posing.py`, `body.py` (`weights_for`, `lean`, `tris_of`), `sculpt.py` (`Clay`), `kit/` (C++ cloth, SDF, BVH, UV raster), `tailor.py` (pattern pieces, sewing,
  draping; `Mannequin`, `Wear`, `pose()` = the relaxed A-pose for draping, metres, feet on the floor, she looks along -y, her left is +x).
- `stance.py`: the standing pose of the pictures (`stance.pose()`, `stance.turns()`).
- `scene.py` / `shot.py`: pictures in the Drifter's lighting. `python shot.py <tag> <z> <height> <views> --parts=<prefix>+<prefix> [--pose=A|stand --clay=1 --light=studio|hero|rake|game]`; the sheet lands in `$S/r/<tag>.png`,
  S = `C:/Users/jorda/AppData/Local/Temp/claude/s/595746591596/scratchpad`. `look.py` is a quicker clay look at any npz.
- Fabrics on disk (CC0): `../source_cc0/polyhaven/*`. **Download nothing.**
- Her measurements in the A-pose: total height 1.85, eyes 1.735, neck base 1.55, waist z 1.20 girth .69, hip z 1.02 girth .96, bust z 1.38 girth about .92, thigh z .88 girth .58, knee z .55, ankle z .17 girth .21, neck girth .39, wrist z about 1.08.

## What a finished part is

`cache/final/<part>.npz` with `co` (n,3 A-pose), `stand` (n,3 standing pose), `tris`, `uv` (n,2 in 0..1, one per vertex, vertices split at texture seams), `kind` (`cloth|skin|hair|hard|eye`), `tex` (name of the texture set, or leave out and give
`color` linear rgb, `rough`, `metal`), optionally `nrm`, `nrm_stand` (split vertices need shared normals or seams show), `alpha=1` for cut-out.
Textures: `../textures/nurse/<tex>_BaseColor.png` (alpha = cut-out where needed), `<tex>_Normal.png` (OpenGL, Y+), `<tex>_MOS.png` (R metallic, G occlusion, A smoothness), at most 4096.
Name the npz after your part (`head_*`, `hair_*`, `hands_*`, `trousers_*`, `shoes_*`, `top_*`, `cardigan_*`, `props_*`). Loose garments only need `cache/<garment>.npz` in the format of `tailor.Drape.save`
plus `stand` (same vertex order as `co`); `cloth_tex.py` (written by the main session) turns those into final parts with textures.
Everything must be made by a script in this folder that can be run again from the files above; docstring at the top, dense style like the neighbours, no leftovers.

## Faults the user caught before: check for these yourself before you report

1. Thumbs lie opposite the fingers, never on their side. Hands must not look like cylinders, wooden or lumpy; no layer lines, no stripes in the palm.
2. Upper eyelids clear the pupil by about 4 mm above its centre and do not sag to the outside.
3. No repeated, evenly spaced or drawn-looking lines on skin. Skin detail is soft and low in contrast.
4. No garment poking through another, no holes into nothing, no ring of cloth bunched at the ankle, no roof-tile folds.
5. No body parts that look like stacked simple shapes; clothes hang from the shoulders and have weight.
6. Dirt sits where it would really collect (seams, hems, knees, seat, cuffs, pockets), never a uniform noise, no straight edges in stains.

Look at every picture you render, from the front, the side and the back, before calling it good. Judge at normal viewing size: she is seen from metres away in the dark.
**Do not over-polish**: get the part right, one round of corrections, stop.

## Working on a shared computer

- The user is working on this machine: at most 3 threads for simulation (`tailor.THREADS`, `threads=`), 2 for renders, start heavy work with `nice -n 5`. Never kill processes you did not start.
- Keep each command under about a minute; split longer work into pieces and run independent pieces at the same time in one call. Low resolution first.
- Only write your own files. Do not touch `joints.py, posing.py, body.py, tailor.py, stance.py, scene.py, shot.py, sculpt.py, kit/`, Unity's `Assets/`, git, or anything under `../drifter`. If one of the shared files is wrong, say so in your report.
- Trial files go into `$S/<part>/`, not into this folder.
