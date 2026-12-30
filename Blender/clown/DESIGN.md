# The Clown: build brief

Rebuild of the Level 2 hunter. **Same character as the old one, properly made.** Look at these first: `ref/old/sheet_body.png`, `ref/old/sheet_close.png`, `ref/old/sheet_ham.png` (single pictures beside them).

Decided: same concept, costume, size and gameplay; realistic and grunge like the Drifter (`Blender/drifter/renders/2_turnaround.png`, look only), never a cartoon, never a rubber Halloween mask; **filthy, no blood, no wounds**.

## Who he is
Past sixty, tall, thin, stooped. He has been the clown of this carnival for forty years and never took the make-up off: greasepaint in layers, cracked where the face moves, sweated through, painted over again.
The suit was made for a heavier man and hangs on him. Everything on him was once cheerful and is now worn, patched with big stitches, stained yellow and grey. He enjoys his work. The grin is not a mask: **he is really smiling**, and the eyes above it are awake, pale and patient.
Uncanny because he is human: real pores, real teeth, real old hands, in colours that belong to a children's party.

## Rules that keep the parts together
- Work only in `H:/Unity/Maze Escape/Blender/clown`. Never write or run anything in `Blender/jailor` or `Blender/drifter` (other sessions are using them); frozen copies to read and copy from: `ref/jailor`, `ref/drifter`. Reports: `ref/maps/*.md`. Never touch Unity or Assets. No downloads. `export PYTHONDONTWRITEBYTECODE=1`.
- Metres. z up, he faces -y, his left is +x. System Python 3.13 (numpy, scipy, cv2, PIL) does the geometry; Blender only renders.
- `body.py`: `load(level)`, `weights_for(co)`, `bind()`, `stand()`, `t_pose()` (JPose: `.skin(co, W)`, `.heads`, `.A`, `.t`). REST = unit-scale base body, 1.684 m. BIND = the A-pose and size he is modelled, draped and bound in (skull top 2.20 m, soles on z = 0 with boots on). `cache/W3.npy` = weights of the L3 body.
- `design.py`: places and sizes several parts share (boot axes, gathers, ruffle, pompoms, mallet, HEAD SPACE). Do not change it; if a number is wrong, say so in your report.
- `assemble.py [bind|stand] --tag=x --only=... --at= --h= --views= --lights=body|face|rake --res= --persp=` puts all existing parts together and renders in seconds to `renders/<tag>.png`. `look.py` renders single meshes. Use them all the time and **look at every picture with the Read tool**.
- Each builder owns exactly the files listed for it. Prefix your tags and scratch files with your part's name. Fixed seeds, no `hash()`; a script run twice gives the same result; one command regenerates a part from scratch.
- Six builders and two other projects share one 6-core machine: at most 3 threads each, nothing over about two minutes in one go. Cut trial versions coarse (seconds), run the fine version only when the shape is right.
- **Every part is saved once, in a form the game build can read** (see "Files"). A part with only co, tris, W has to be made again.
- `d_bulk.npz` is final. Nobody moves the body below the collar; the head builder owns everything above z = 1.40 rest (fade to zero between 1.435 and 1.40), the hand builder everything from the wrist down.

## How he is seen (from `ref/maps/clown-look.md`, sizes below are world millimetres at scale 1)
640 lines, hard pixels, 8 brightness steps, no shadows from lamps, dark corridors with red and off-white planks. He grows to 2.8 times his size when he is close and then **bends over the player**: at 4 m the player looking level sees boots, trousers, hands and mallet; looking up he sees the face, the top of the skull, the hair and the collar from below. His back is lit by the lamps above him.
- 10 m and beyond: only the order of brightness counts. **Face brightest, then collar, cuffs and hands, then yellow, then red and blue, then black holes (mouth, eye sockets, gap round the neck).** Red hair spikes left and right of a pale oval over a pale disc, over a body cut in two colours.
- 8 m: stripes, dots, eye diamonds, a dark mouth. 4 m: eyes, teeth, patches. 2 m: stitches, cracked paint, weave.
- 1 pixel covers 11 mm at 8 m, 3 mm at 4 m, 1.3 mm at 2 m. A mark needs 3 pixels to exist, 6 to be a shape. Anything thinner than 9 mm that sticks out (hair strands, rags, laces) crawls: make it 9 to 12 mm.
- Real steps of 3 to 6 cm draw outlines in the game: hair, collar rim, chin over collar, cuffs, pompoms, hems, boots.
- Back, underside of the collar, skull top and soles are as good as the front.
- He is a little uneven everywhere: one tuft torn, one cuff hanging, collar drooping and stained on one side, one eye slightly wider. Symmetry reads as a toy.

## Files: what every part must contain
Spaces: REST (unit body), HEAD SPACE (the same metres, on the Head bone), BIND (world, everything else). Save through a temporary name and `os.replace`.
- **Flesh layers** `cache/d_<name>.npz`: `d` (677442,3) + masks `m_*`. Paint shapes are signed metres, positive inside. No trial files called `d_*`: every one of them deforms the body.
- **Cloth** (suit, patches, ruffle, cuffs, socks) = the tailor's npz: `co` (n,3) BIND, `tris`, `uv` (metres on the flat cloth), `ptri`, `pid`, `wid`, `names`, `W` (n,52), edge tags `edge|piece|edge`, plus `col` (n,3) rough linear colour for previews. Procedural cloth goes through `Grid(...).garment` (ref/jailor/cloth.py). Read it back with `Surf(name, fix=False)`. No pattern piece longer than about 1.2 m. Rim edges tagged `rim`.
- **Hard parts** (boots, laces, poms, hair, teeth, eyes) = `co, tris, W, part, names, uv` (t,3,2 metres per corner)`, isl, islands, col` as `ref/jailor/iron.py` join/save writes it, plus `cache/<part>_lo.npz` with the same part names, island names and (u, v) in few triangles, following the fine one within 2 to 3 mm. Function `build("hi"|"lo")` in the part's script (example: `mallet.py`). Rigid things get one weight set for the whole piece.
- Triangles in the game: head and neck 6,500, eyes teeth gum 1,100, hands 4,000, hair 5,000, suit 7,500, ruffle 4,400, cuffs 900, socks 240, boots 3,800, laces 700, poms 900, mallet 1,938. Cloth and skin are thinned later by a tool (`slim`), the `_lo` of hard parts is the builder's.
- Colours for previews (linear): red .20,.024,.014 / yellow .40,.225,.030 / blue .030,.064,.110 / cream .48,.40,.28 / face paint .56,.50,.41 / teal .014,.064,.068 / lips .17,.012,.008 / nose .30,.020,.015 / hair .22,.022,.012 / teeth .40,.31,.17 / skin .32,.21,.15. Real painting comes later.

## Parts and owners

### HEAD (owner: head) - `head.py`, `makeup.py` -> `cache/d_head.npz` (all masks and `jaw`), `cache/eyes.npz` (head space; `part` 0 1 = his left and right eye), `cache/teeth.npz` (BIND; upper row, lower row, gum, tongue as named parts)
The base face is a neutral young man. Turn him into the old clown:
- long narrow skull, high domed forehead with four or five deep, uneven frown and surprise lines, sunken temples, sharp cheekbones pushed up into round apples by the grin, hollow cheeks under them, long strong chin, loose skin under the jaw, tendons in the thin neck. Big old ears that stand out a little.
- **the grin**: the old model's smile, opened. Lips drawn wide and thin, corners pulled up and back into deep folds (nasolabial fold, one or two bracket folds outside it). The gap is 18 to 22 mm high in the middle (world), a row of long, uneven, yellow-brown teeth fills the upper three quarters of it, black behind and below. Teeth 11 to 14 mm wide, 14 to 18 mm tall, crooked, gaps, one missing or broken at the side. Slightly crooked: his left corner goes higher. It must read as a grin from 8 m and must never look like a snarl: the eyes and cheeks smile too.
- eyes: deep-set under a heavy brow that is lowered and knitted in the middle, upper lid cutting the iris at its top edge, lower lid pushed up by the cheeks, crow's feet, bags. Opening 30 mm wide (world), his left eye a little wider open. Pale grey-green iris 12 to 13 mm with a dark ring, small pupil, bloodshot. They look straight ahead at the player, slightly from under the brow. Upper lid at least 1 mm above the pupil. The eyeballs are separate and round, so they can turn 15 degrees any way without showing a gap.
- nose: his own long bony nose with a **bulbous end built up of red wax and paint** (like the old model: 48 to 53 mm across in the world), a visible worn edge where the wax meets the skin. Not a foam ball.
- `jaw`: weight 0..1 per point (chin, lower lip, lower teeth, floor of the mouth; soft over the cheeks) and the hinge (`JAW` = point and axis in makeup.py), so that he can laugh: opened by 14 degrees it must look like a laughing mouth, no torn corners. The rest shape is the grin.
- `makeup.py`: `makeup(rest) -> {name: signed metres}`, a function of the UNSCULPTED rest position only, called on the L3 points for the masks and later per texel by the painter: diamond (teal, 60-65 wide x 120-130 mm tall in the world: tall pointed above, shorter below each eye, sharp corners), brow (small red arcs high on the forehead, 28 mm), cheek (two red drops on each cheekbone, 28 mm), lip (painted mouth 150-165 mm wide with curled points on the cheeks, band 18-24 mm thick, thickest at the corners; it follows the real lips), nose (red wax), white (face, ears, bald skull, down to a ragged line on the neck). Uneven like a tired hand painted it: the two sides differ. Plus sculpt masks m_crack, m_wrinkle, m_bald.
He must look human, intelligent and delighted. Not a demon, not a zombie, not a comic villain. No fangs.

### HANDS (owner: hands) - `hands.py` -> `cache/d_hands.npz` (rest displacement, masks m_nail m_vein m_knuckle m_crease m_paint)
Bare, big, old, strong hands: long fingers, thick knuckles, tendons and raised veins on the back, deep folds in the palm, broad yellow cracked nails, one of them black. White paint left on the backs, worn off at knuckles and palm. Mirror the work, then break the symmetry. Check them in the grip round the mallet's 42 mm handle (thumb opposes the fingers, fingertips meet the palm, nothing sinks into the wood) and relaxed.

### BOOTS, SOCKS, POMPOMS (owner: boots) - `boots.py`, `poms.py` -> `cache/boots.npz` + `_lo`, `cache/laces.npz` + `_lo`, `cache/socks.npz`, `cache/poms.npz` + `_lo`, `cache/boot_solid.npz` (co, tris, W: one closed simple shell a side for the cloth to lie on)
- The old model's boots: worn leather lace-up boots with a huge round bulb toe, 520 mm long, bulb 205 wide and 205 high, thick 45 mm welted sole with a heel block. His right red, his left blue, a yellow star on the outer ankle (85 mm), yellow laces tied in a bow. Tested profiles and method: `clown-garments.md` 2d and 2e, prototype `ref/proto/v2_bootc_make.py`. Make the bulb rounder than the prototype.
- They are leather, not rubber: seams (toe cap, counter, throat, quarters), stitching along the welt (pitch 9 mm), deep creases over the toe joint, rolls at the ankle, scuffed bulb with one dent, rolled shaft top, tongue standing 25 mm out, six eyelet pairs, one lace broken and knotted, heels worn off on the outside. Laces 11 to 12 mm thick, bow of 2 loops and 2 ends lying on the boot.
- `boots.panels()`-like function gives the seam distances from (u, v): the painter uses the same ones.
- Weights as in `clown-garments.md` 2e. Socks from z .28 to .47: 4 mm over the skin, two sagging folds, blue with yellow dots or plain dark.
- Pompoms: three, radius 50 to 55 mm, wool ends cut unevenly, one flattened, one shedding; each sits pressed into the suit on the front seam at the heights in design.POMS and gets one weight set from the suit under it.

### SUIT AND PATCHES (owner: suit) - `tailor.py`, `cloth.py`, `suit.py`, `prints.py` -> `cache/suit.npz`, `cache/patches.npz`
- One-piece carnival suit, made for a heavier man, clean halves **all round**: his right half stripes red and yellow (77 mm each, along the grain, five to a quarter panel), his left half blue with yellow dots (90 mm, staggered, 165 mm apart). Sleeve and leg belong to their half. The centre front and back seams are the colour change.
- Pattern, settings and what the test still lacked: `clown-garments.md` 1 and 2a, prototype `ref/proto/v2_suit_test.py`, `v2_run2.py`. Use W .385, HW .41, INL .70 to .72, SW .295 with a diamond or spare cloth in the armpit, gathers at the wrist (design.WRIST) and at the shin (design.SHIN_GATHER_Z).
- **It must hang and fold**: 25 to 40 mm deep folds that read from 5 m. Bagging over the shin gather and over the elastic at the wrists, three soft rolls above the hips, pulls from armpit to opposite hip, folds out of the crotch, stacked rings at elbow and knee. A smooth tube with small wrinkles is the failure to avoid.
- Under the shin gather a ragged frill (tongues 45 to 75 mm long, 35 to 50 mm wide, pointed but not needle-thin), folded, hanging over the boot's shaft.
- Torn and mended: a ragged hole at his left knee's outer side with rags, a slit under one arm, the hem of one frill half gone. Two patches with big stitches (stitch 22 mm long, 5 to 6 mm thick, modelled): blue-grey 115 x 175 mm on the front of his right leg above the knee, yellow frayed 95 x 95 mm on his left hip.
- Weights: `clown-garments.md` 3a and 3c (drawn crotch, few bones, each piece only its own bones, twist bones later). Test poses: arms ahead 45 with bent elbows, one arm up 120, stride 45 / -20, hunch 90. Neck, wrists and frill are open edges.
- `prints.py`: `colour(piece_name, uv) -> (linear colour, kind, signed distance to the nearest border)`, used for previews and by the painter.

### COLLAR AND CUFFS (owner: collar) - `ruffle.py` -> `cache/ruffle.npz`, `cache/cuffs.npz`
- Big three-layer ruff in dirty cream with a red band near the edge, wider than the neck but leaving the shoulders to the suit: about 540 mm across. It hangs on the suit's real neck edge (tipped 36 degrees forward), not on a level ring. Method, numbers and tests: `clown-garments.md` 2b, prototype `ref/proto/ruffle3.py`.
- Pleats 45 to 60 mm apart at the edge, uneven in width and depth, some crushed; front pleats lie flatter, the back stands up a little; the lower layers curl in figures of eight like the old model's. Rounded folds of soft starched cloth, never a zigzag of paper. One long droop on his left shoulder, one 60 mm tear, notches in the rim, one layer torn loose over 120 mm.
- A dark gap of at least 25 mm all round the neck: the head is served on a plate. Room behind for the head to crane back 60 degrees. Top layer at most 36 mm over the base under the chin.
- Weights: chest and shoulders, inner rows half on the neck. In the rig the ruffle gets 8 columns of 2 joints, so save for every point its angle round the neck and its share outwards (`ang`, `out`).
- Wrist ruffles in the same cloth and trim, one layer of soft pleats, 85 mm long, opening over the hand, at least 20 mm behind the knuckles; the left one torn and hanging down. A dark gather band above them is the suit's.

### HAIR (owner: hair) - `hair.py` -> `cache/hair.npz` + `_lo`
- The old model's hair: two big wild side tufts standing off the head (90 to 120 mm beyond the skull, pointing out and up), joined low round the back of the head, bald on top, and one narrow mohawk flame from the forehead over the crown (90 mm high in front). Faded red. The hairline is thin and old.
- It is dyed, greasy human hair in clumps: 160 to 200 locks, 14 to 22 mm wide at the root, 60 to 150 mm long, bent and kinked, tips to 4 mm, neighbours clinging in threes, a few long strays, over a dark core shell. No alpha planes. Not a plastic wig, not a hedgehog: locks overlap, change direction, some hang limp. One tuft is partly torn out.
- Fine version with 5 to 7 grooves along each lock, light version 18 to 22 triangles a lock, six shared shapes (islands), v along the lock from root 0. Core about 900 triangles.
- It must leave the ears free, sit on whatever head.py makes (roots are placed on the sculpted head through its rest position, so a new head only needs a new run) and end above the collar when the head is thrown back.

### MALLET (lead, done) - `mallet.py` -> `cache/mallet_hi.npz`, `cache/mallet_lo.npz` (local space)

## Good enough means
1. Put side by side with `ref/old/sheet_body.png` and `sheet_close.png` everybody says: the same clown, but real.
2. In clay (`--clay=1`, `--lights=rake`) every part has large, medium and small forms. Nothing is a smooth tube, nothing is even noise.
3. From 8 m (`--h=5 --res=...` small) his silhouette and the grin are readable.
4. No part cuts through another in bind and stand.
5. The builder has looked at the part from the front, side, back, three-quarter, above and below, named its three weakest points and fixed them.
