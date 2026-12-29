# The Jailor: build brief

Rebuild of the Level 1 hunter. **Same design as the old one, properly made.** Old model for reference (look at both first):
`C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/old/old_sheet.png` and `.../old/ref_sheet.png`.

What the user chose: same concept, height and silhouette; a scarred human face behind the cage; **heavy grime and bruising, no blood,
no open wounds**; realistic and grunge like the Drifter (`Blender/drifter/renders/2_turnaround.png`), never cartoonish.

## Who he is
A strongman who was a prisoner here longer than anyone, then became the one who keeps the keys. Old, heavy, bent by low ceilings.
The iron cage was locked on his head decades ago and never came off. He walks barefoot. Nothing on him is decorative: every piece is
restraint, rag or repair.

## How it is seen
640 px tall image, point-sampled, posterised, lit by warm torches and a white flashlight, no shadows, no reflections, 1-6 m away; and once
in the main menu at full resolution. So: **silhouette and big folds first, medium shapes second, pores last.** At 3 m one pixel is 5 mm.
Bars 14-20 mm thick (world), gaps 45-60 mm. Chain wire at least 15 mm, links at least 60 mm.

## Rules that keep the parts together
- Work only in `H:/Unity/Maze Escape/Blender/jailor`. Never write or run anything in `Blender/drifter` (another session is using it);
  reading and copying single files from it is fine. Never touch Unity. No downloads. `export PYTHONDONTWRITEBYTECODE=1`.
- Metres. Blender axes: z up, face towards -y, his left is +x. System Python 3.13 (numpy, scipy, cv2, PIL) does the geometry; Blender only renders.
- `body.py`: `load(level)`, `weights_for(co)`, `bind()`, `stand()`, `t_pose()` (JPose: `.skin(co, W)`, `.heads`, `.A`, `.t`). REST = unit-scale
  base body, 1.684 m. BIND = the pose and size (world metres, scale 1.77 plus girth) he is modelled, draped and bound in. `cache/W3.npy` = weights of the L3 body.
- `design.py`: shapes shared by several parts (cage surface, hood form, shackle and wrap positions, HEAD SPACE). Do not change it; if a number there is wrong, say so in your report.
- `assemble.py [bind|stand] --tag=x --only=... --at= --h= --views= --lights=body|face|rake --res= --persp=` puts all existing parts together and renders in ~4 s
  to `renders/<tag>.png`. `look.py` renders single meshes. Use them constantly and **look at every picture with the Read tool**.
- Each builder owns exactly the files listed for it. Fixed seeds, no `hash()`; a script run twice gives the same result. Each script regenerates its output from scratch in one command.
- `d_bulk.npz` (big masses) is final. Nobody moves the body surface more than 3 mm (rest) except the head builder above the throat.
- Size limits in the stand pose: nothing beyond |x| = 0.86 m, total height 2.80 m +/- 0.03 with the hood on, 3.0 m never.

## Parts and owners

### HEAD (owner: head) - `head.py` -> `cache/d_head.npz` (`d` (677442,3) rest displacement), `cache/eyes.npz` (co, tris, col; head space)
Only moves z > 1.40 with a fade to zero between 1.435 and 1.40 (the neck is covered by the hood). Base face is a neutral young man; turn him into a man of 55-60
whose face was burnt long ago and healed badly:
- gaunt under heavy bone: strong brow ridge, sunken eye sockets, hollow temples and cheeks, big broken nose with a collapsed bridge, long upper lip, deep nasolabial folds, jowls.
- an old burn over the left half of the face (his left): tight, slick, webbed skin with ropy bands pulling the left lower eyelid down and the left mouth corner up and open a little; the left ear is a melted stub.
- three or four old raised scars on the right side that were stitched badly (cross marks), one crossing the brow and the lid.
- cracked thin lips, a few visible crooked teeth where the lip is pulled (model them simply), stubble-free, bald with a few scars on the scalp.
- eyes: small, wet, bloodshot, very pale iris, looking straight ahead; they must catch the light. No glow.
He must look human, pitiable and dangerous, not a zombie, not a demon. Judge him mostly through the cage: `--only=flesh,eyes,iron --at=0,-0.45,2.62 --h=.6 --lights=face`.

### FLESH (owner: flesh) - `detail.py` -> `cache/d_detail.npz` (rest displacement)
Everything below the throat that shows: arms, hands, belly strip between robe and loincloth, thighs, knees, shins above the wraps, feet.
- smooth out leftover lumps of the base's six-pack: a slack old gut with a soft fold over the belt line and a deep navel.
- arms: long flat muscles under slack skin, tendons, thick raised veins on forearm and biceps, bony elbows. Old whip and shackle scars.
- hands: huge, thick knuckles, split nails, deep folds, veins; both hands (mirror the work, then break the symmetry a little).
- knees: swollen, calloused pads (he prays or crawls), shins with dents. Feet: broad, splayed, cracked heels, thick nails, tendons, one toe crossed over its neighbour.
Notes from the pipeline report on hands (vein paths, knuckle helper) are in `.../scratchpad/maps/body-kit.md`; `Blender/drifter/hands.py` may be copied and changed.

### IRON and WRAPS (owner: iron) - `iron.py` -> `cache/iron.npz`; `wraps.py` -> `cache/wraps.npz`
Hand-forged, hammered, pitted iron; edges worn soft; nothing perfectly straight or perfectly round. Everything is built by functions with a detail switch, `build("hi")` and `build("lo")`,
returning a list of parts `dict(name, bone, co, tris, uv (t,3,2) in world metres per corner, isl (t,) island names)`, both in BIND world space, `lo` following `hi` within 2-3 mm: the game mesh and the bake use them later.
The npz files are the joined `hi` version with `W` (n,52) weights (rigid iron = 1.0 on one bone) and `part` ids.
- CAGE on the Head bone, on the surface `design.cage(th, z)`: three flat riveted bands (`CAGE_BANDS`), a broad central upright with a big domed rivet at each crossing, two or three round-ish uprights each side leaving both eyes visible between them,
  uprights bent in at the top to a brow plate; a strap of iron from the middle over the skull and bands running back past the ears to a hinge and a crude lock behind. Bars 9-11 mm in head space.
- STRANDS: six greasy leather cords and rag strips hanging from the lowest band to the chest (old model: up to 45 cm), thin, tapered, separate, each with its own knot. Weights: Head for now, with `strand` ids so they can get their own bones.
- SHACKLES at `design.SHACKLES`: two half rings with hinge and a pin lock, standing 4-8 mm off skin or wraps, a short stub of broken chain (2-3 links) on the right wrist and the left ankle.
- FOREARM STRAPS between `design.STRAPS`: three or four cracked leather bands of different widths, overlapping, one with a buckle.
- LEG WRAPS between `design.WRAPS`: wound dirty cloth strips with overlapping turns that taper to loose ends, tucked under the ankle shackle, uneven top edge.
- CHEST CHAIN: a function `chain(path, normals)` that lays real interlocking links (wire 16-18 mm, link 75-85 mm long) along any path, alternating by 90 degrees and lying flat on what is under it; path = over his LEFT shoulder close to the neck,
  diagonally across the chest to the right waist and diagonally down the back to the right waist; a heavy forged ring (outer 13 cm, wire 24 mm) hangs from it on the left chest. In the first round lay it 35 mm above the bare body; when `cache/cloth_robe.npz` exists lay it on that.
Triangle budget for `lo`: cage 4500, strands 900, four shackles 2600, straps 900, wraps 2200, chain + ring 5200 (links are 8-sided wire at most, 6 where hidden).

### CLOTH (owner: cloth) - `cloth.py` (+ `tailor.py`, copied and changed) -> `cache/cloth_robe.npz`, `cloth_hood.npz`, `cloth_loin.npz`, `cloth_belt.npz`, `cloth_shred.npz`
Coarse, heavy, greasy black wool gone brown at the edges, draped with the pattern + cloth solver (report: `.../scratchpad/maps/cloth.md`; tested helpers `torn.py`, `cut.py` are already here; read `Blender/drifter/tailor.py`, `hoodie.py`, `hood.py`, `surf.py`).
Drape in the BIND pose over `flesh` (base + `d_bulk`); keep the tailor's standard npz fields (co, tris, uv in metres, ptri, pid, wid, names, rest, quads, edges) and add `W`.
- ROBE: sleeveless, ragged shoulder caps that jut out a little past the deltoid, open at the front from the breastbone down, fronts hanging as two long torn panels beside the thighs, back in **deep vertical pleats** (cut 1.5-1.7 times too wide and gathered at the yoke) ending in uneven torn strips between knee and mid shin. Holes and slits, no straight hem anywhere.
- a crossed cowl over the chest: the right front wraps over the left and disappears under the chain, leaving belly and navel bare as in the old model.
- SHRED: a second short ragged layer over shoulders and upper back, ending in torn tongues at the shoulder blades.
- HOOD: deep, pointed, heavy; drawn over `design.hood_form()` (cached as `cache/hood_form.npz`, already in BIND space); its rim stands 3-5 cm ahead of the forehead and frames the cage without hiding the eyes from the front; folds pile up on the shoulders and hump. The tip points up and back and collapses slightly.
- LOINCLOTH: gathered front and back panels to just above the knee, ragged, under a thick twisted and knotted cloth belt (BELT).
Cloth must clear the body and the layer below by 4 mm or more everywhere, and hang believably from in front, side, back. Slits at least 32 mm wide with flat ends (see the report's mesher warnings).

## Good enough means
Someone who puts the new renders beside the old model says "same guy, but now he is real". Compare against the old sheet at the same framing before you call it finished.

## Lead's notes on the first assembly (22:45, `renders/lead1.png`): binding for the revision round
What already works: silhouette and proportions, cage, burnt face, arms and feet, wraps, torn hem line, belly gap with belt. Keep all of it.
1. **Chest chain (iron)**: it lies ON the hood and 16 links hang on the Head bone; when he turns his head the chain would tear across his chest. It must lie on robe + shred only and pass
   UNDER the hood (leave hood and head out of what it is laid on; where the hood covers it, up to the neck, it may touch the cowl). No link may be weighted to Head or Neck. Keep `ring` hanging visibly on the left chest.
   Weights of a link: one weight set for the whole link, from the robe under it. `lo` chain is 9,800 triangles, budget 5,200: 6-sided wire, fewer steps round the bends, links hidden under hood or arm coarser still. Whole `iron lo` at most 12,500.
2. **Hood (cloth)**: 25 cm too tall. In the stand pose nothing may be above z = 2.80 (now about 3.05). The tip collapses backwards and lies on the back of the hood in heavy folds; it does not stand up like a wizard's hat. More volume and folds at the sides and on the shoulders.
3. **Robe (cloth)**: hangs like a smooth dress. It needs the deep pleats of the brief (folds 40-90 mm deep, running from the yoke to the hem, sharper near the yoke, widening below), a heavier drape between the shoulder blades and a hem that varies more in length.
4. **Loincloth (cloth)**: the back panel and the belt lie outside the robe at the back; the belt goes round the body UNDER the robe there, only the front shows. In front the loincloth should hang in 4-6 deep vertical folds.

## Lead's releases for the revision round (01:13, after the art director's review). Binding
1. **Nose band lowered**: `CAGE_BANDS[1]` in design.py is now **1.531** (was 1.548), so that both eyes stay visible from 1.25 m on. Iron: rerun with it and check that the band clears nose tip and upper lip by 2 mm or more. Head: the pressure mark on nose and cheekbones follows it.
2. **Thighs**: relief up to **6 mm in rest space** is released between the loincloth's lower edge and the knee, nothing tight lies there. Everywhere else the old limits stay.
3. **Pinch marks on the belly**: they come from the weights in the STAND preview only. The game mesh has its own weights, I smooth those. Flesh: only the navel's shape is yours.
4. **Fingers in body.stand()**: only a preview pose, the clips curl them. Leave it.
5. **Order of finishing**: flesh and head first, then cloth (loin, belt, robe, shred, hood), then `python wraps.py`, then `python iron.py` LAST. Whoever finishes later than the cloth builder reruns iron.py once more; if the cloth builder is last, he does it.
6. Skin under the robe and hood that can never be seen is deleted in the game mesh, so spend nothing on it.
7. **Robe and loincloth holes**: no clean rectangles. A hole is a torn, frayed, uneven shape with threads across it.
8. **Belt knot**: no single long spike in the low mesh or the high one, it shows as a black thorn in the running clips.
