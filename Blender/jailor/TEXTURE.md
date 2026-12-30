# Painting the Jailor: brief for the texture painters

Read DESIGN.md first ("Who he is", "How it is seen"). The user chose: same concept as the old model, a scarred human face, old burns and scars,
eyes that catch light through the bars, **heavy grime and bruising, no blood, no open wounds**, realistic and grunge, never cartoonish.
Old model for comparison: `C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/old/old_sheet.png` and `ref_sheet.png`.

## How painting works here
- `paint.py` turns baked buffers into the eight maps. One function per group, `f(X, mm) -> dict(col, rough, metal, h, shade)`; the docstring of paint.py lists what is in X
  and the helpers (fbm, org, wear, crook, dirt, splat, mix, lin). `mm` = size of one texel in millimetres.
- col is LINEAR base colour, use `lin(r, g, b)` for screen colours. h is relief in metres, finer than what is sculpted (it only goes into the normal map).
  shade = how much of the baked shadowing darkens the colour (the game has no shadows, so contact darkness must be in the colour).
- Everything is placed by 3D position (P, bind pose, world metres, z up, face to -y, his left +x), curvature (k1 fine, k2 broad), ao and the sculptors' masks. Never by texture coordinates, except the weave of cloth (uv is pattern metres).
- `python paint.py 1024 --only=<group> --out=<dir>` repaints your group in seconds and keeps the others. Final maps are 2048.
- `python shot.py <tag> --tex=<dir> --clip=stance --views=f,q,s,b --lights=studio|game|menu|flat` renders the textured GAME model; `--at=head|hand|feet|x,y,z --h=<metres>` for close views;
  `--pixel --lights=game --persp=35` shows it exactly as players see it. **Look at every picture with the Read tool**; judge in `game` light with `--pixel` AND in `menu` light at full resolution.
- CC0 scans in `H:/Unity/Maze Escape/Blender/source_cc0/polyhaven` may be used for brightness and relief (never their own colour). No downloads.

## Order of importance
1. **Reads at 3 to 6 m in 360 lines**: big value groups. Face and arms are the palest thing, robe the darkest, iron in between with worn bright edges, loincloth and wraps a dirty warm mid tone. From 5 m one must see: hood, cage, pale face, chain.
2. **Large variation**: dirt collects from the ground up and in folds, grease where hands and iron rub, sun has never touched him. No surface has one flat colour over more than 15 cm, no even noise either: patches with shape and reason.
3. **Fine detail** for the menu close-up: pores, weave, hammer marks, pits.

## Values (linear base colour)
- skin .18 to .38 where clean, bruises .08 to .16, ground-in grime .04 to .10. Robe .025 to .055, faded edges up to .09, dust near the hem .08. Loincloth/wraps .10 to .22, stained darker. Leather .03 to .09. Iron: rust .05 to .14 (metal 0 to .3, rough .75 to .95),
  bare worn edges .35 to .55 (metal .6 to .8, rough .35 to .5), black scale .03 to .05 (metal .2 to .4, rough .55 to .7).
- The inside of the hood and the space behind the cage are dark in the colour already, but the face still has to be readable: eye whites .45 to .6 (dirty, veined), iris pale, the skin round them darker so that they jump out.
- No pure black (< .004), nothing above .75. No blood red anywhere: burns are waxy pink-violet and yellowish, bruises violet, blue-grey, green-yellow at the rims.

## Groups and owners
**skin** (`paint_skin.py`: skin, eye). Masks m_burn m_rope m_ear m_scar m_stitch m_mouth m_rim m_nail m_callus m_vein m_crack m_fold.
Pallid, almost grey skin of a man who has not seen the sun for decades: bluish veins, blotchy red-violet at knuckles, elbows, knees, toes, nose and ears; age spots on the scalp; old yellow-violet bruises under every iron and strap
(neck, wrists `design.SHACKLES`, ankles) with polished, darker, calloused skin right beside the iron and rust that has run down from it. Burn: slick (rough .35 to .45), mottled pink, violet and waxy yellow, no pores, ropes paler. Scars paler and shinier, stitch marks dark dots.
Grime: ground into knuckles, nails, palms, neck folds, belly fold, knees (almost black), feet and shins up to a clear tide line; sweat has washed paler runs through it on face, chest, forearms. Roughness: greasy .40 to .5 on brow, nose, shoulders; dry .6 to .75 elsewhere.
Relief: pores (0.1 mm deep) on face and shoulders, fine cross lines on hands, knees, elbows, peeling at the heels.
Eyes: wet (rough .05 to .12), pale iris with a dark rim, veined dirty whites, left eye milky.

**iron** (`paint_iron.py`: cage, chain, ring, shackles, buckles). Hand-forged, hammered, decades old: black forge scale and brown rust in layers, orange-brown only in thin fresh spots, pits; edges, rivet heads, inside of links where they rub, and the front of the cage where he bumps into things
are polished bright by use. Greasy dark bloom where skin, breath and hands touch it (lower band, around the mouth). Rust runs downwards from rivets. Every link differs (use X["pi"]/island position), the cage bars are not one tone. Must sparkle a little in a flashlight: bright worn edges with metal, never a chrome look.

**cloth** (`paint_cloth.py`: robe (robe, hood, shred), loin (loin, belt), wraps, leather (strap, strand)). Coarse, felted, greasy black-brown wool: threads 1.5 to 2.5 mm that show in the close-up, pills, worn thin patches with threads showing, frayed pale edges at every tear, lighter ridges of the pleats, dark grease on shoulders, hood rim and
under the chain with a rust print of the links, dust and mortar in the folds, a pale mud tide line at the hem (z < .75) with splashes above. The hood is a slightly different, browner cloth than the robe; the shred an older, greyer one, so the layers separate. Loincloth and belt: dirty undyed linen, urine-yellow and brown stains, dark at the hem. Wraps: bandage linen, grey-brown,
soaked dark at the ankles, turns separated by dirty edges. Leather: cracked, greasy, edges pale and frayed, darker holes round buckles.
The robe's inner side uses the same texture: do not paint anything that would look wrong from inside.

## Lead's notes after the first look in the running game (01:00). Binding for the art director and the revision round
- **Robe: the pleats read as pinstripes** (brown ridge, black valley, brown ridge, all the same width and strength). Halve the difference between ridge and valley, let it vary along each pleat and between pleats, fade it out over large worn or greasy areas; the sculpted folds already give light and dark. Large patches first, stripes never.
- Robe and hood have drifted to a mid brown. They are black wool gone brown at the edges: the brown belongs on hems, tears and worn spots, the big areas stay near .025 to .045 and almost neutral.
- Legs and arms: the dirt works. Keep the forearms and the face paler than the thighs, they carry the read in the dark.
- Leg wraps come out as light as the skin from 3 m away; one step darker and greyer so that shins and wraps separate.

## How the maps reach Unity (29 Dec)
- `Jailor_*_MetallicSmoothness.png`: metal in red, occlusion in green, smoothness in alpha. URP Lit reads its metal and its occlusion slot from these channels, so both slots get this one texture.
- `Jailor_*_Occlusion.png` is still written for looking at; the game does not use it and copyin.sh leaves it out.
- JailorModelSetup.cs sets BC7 (colour, metal) and BC5 (normal). Unity's default formats show blocks on the face.
