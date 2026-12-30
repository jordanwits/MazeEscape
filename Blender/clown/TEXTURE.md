# Painting the Clown: brief for the bake and the three painters

Read DESIGN.md first (who he is), then `ref/maps/clown-mesh.md` section 4 and 5 (recipes with code, lessons) and `ref/maps/clown-look.md` sections 3 to 6 (sizes, colours, what the level does to them).
The user wants the same Clown as before, realistic and grunge: **filthy, no blood, no wounds, nothing that can be mistaken for blood**, never a cartoon, never a shop-new costume, never a rubber mask.
Old model: `ref/old/sheet_body.png`, `ref/old/sheet_close.png`. New sculpt with preview colours: `renders/rev_stand.png`, `renders/head_paint.png`.

## How painting works
- `game.pkl` (light mesh, atlas) -> `bake.py <res>` (buffers per texel in `cache/bk_<mat>_<res>/`) -> `paint.py <res> [--only=group] --out=dir` -> four maps per material: BaseColor (sRGB), Normal (OpenGL), MetallicSmoothness (A = 1 - roughness), Occlusion.
- One function per group: `f(X, mm) -> dict(col LINEAR, rough, metal, h metres, shade 0..1)`. `mm` is METRES per texel in spite of its name. `h` is relief finer than the sculpt (normal map only). `shade` = how much baked shadow darkens the colour.
- Place everything by 3D position, curvature (k1 fine, k2 broad), ao, the sculptors' masks and signed distances; never by place in the atlas, except prints and weave (pattern metres), laces and hair locks (along the piece).
- Maps are 2048; the skin set is baked and painted at 4096 and reduced, because the edges of the make-up must be crisp.
- Judge in two pictures every time: `carnival.py` at 8, 4 and 2 m (how players see him) and a clean close render at full size (corpse on the floor in a flashlight). A picture that only looks good in one of them is not finished.

## Tools (30 Dec, all tried)
- `python paint.py [2048] [--only=group,..] [--out=dir]`: without a number the skin set runs at 4096 (75 s for everything, 2.6 GB). **Skin set: work at 2048 (`cache/bk_skin_2048`, 20 s, 1 GB), run 4096 only for the last checks, never two at once** (the computer is shared and short of memory). Environment: `PAINT_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- Your function gets the texels in pieces (CHUNK) from several threads: every texel must come out the same whatever else is in the call. No percentiles, no normalising, no neighbours, no blur; random things by place (noise3, fbm, org, splat, hashing), never by position in the array.
- It may return `occ` (0..1): the occlusion map and the shadowing that `shade` puts into the colour; without it the baked ao is used. The baked ao is nearly black where something lay on him in the bind pose (neck under the ruff, wrists under the cuffs, scalp under the hair). Head, neck, hands and collar MOVE: lift it there (about .35 + .65 ao) so that no black collar print stays on a turned neck.
- `python look.py <tag> ...`: clean picture in about 15 s without Blender: views, places (--at=head, hand, lhand, boot, mallet, chest, knee), light=studio|torch|flat|soft, map=all|clay|col|rough|normal|occ. Use it after every change. `--tex=dir` for your own output folder; maps that are not in it come from `textures/`.
- `python seen.py <tag> --up=1 --light=flash|string|dark|flash+string --dist=8,4,2.5 [--clip= --frame=] [--grey=1]`: as the player sees him (9 s). **--up=1 always**, or his head is cut off nearer than 5 m.
- `python shot.py <tag> --at=head --h=.42 --res=900,900 --views=q,20 [--lights=game]`: Blender, soft light, 1 to 2 minutes; for the last look only.
- Curvature on cloth: k1 = 9 mm, k2 = 30 mm wide (skin and props 2.5 and 12). k1 of the suit still shows the net of the simulated cloth as straight lines in three directions: use k2 for wear and dirt, k1 only weakly.
- Base for comparison (sculptor's rough colours, no painting): `renders/look_a.png`, `renders/look_b.png`, `renders/look_c.png`.

## Order of brightness (this carries him in the dark; check it in grey, small)
face > ruff > cuffs and hands > yellow > red and blue > black holes (mouth, eye sockets, gap round the neck, inside of the boots).
Dirt may move a place by one step at the edges and in the folds, never over whole parts. Grimed red stays below a quarter of the red area, or he turns black without a lamp. Blue is the fragile colour: dirty it with dark grey-blue and faded pale blue, never with brown or yellow washes over large areas. Dirt the yellow with brown, not green.
No base colour under .004 (inside of the mouth .006) or over .75; keep green and blue of every red at .012 or more. No light in the level casts shadows: contact darkness (30 to 50 %) under the ruff, in the armpits, deep folds, mouth, under patches and pompoms belongs into the colour.

## Values (linear) main / faded, worn / grimed
red cloth .20,.024,.014 / .28,.055,.036 / .075,.024,.014 | yellow cloth and dots .40,.225,.030 / .48,.31,.09 / .15,.085,.025 | blue cloth .030,.064,.110 / .065,.115,.165 / .022,.034,.045
cream (ruff, cuffs) .48,.40,.28 / stain .25,.18,.10 / fold .10,.07,.042 | wool .24,.022,.014, root .05,.006,.004
face paint .56,.50,.41 / skin through it .32,.21,.15 / crease .14,.09,.065 | teal .014,.064,.068 | lips .17,.012,.008 | nose .30,.020,.015 | hair .22,.022,.012, root .05,.006,.004, bleached tips .38,.09,.03
teeth .40,.31,.17, gum line .10,.06,.03 | inside of the mouth .010,.006,.006 | eye white .50,.45,.34
red boot .17,.028,.018, blue boot .034,.066,.100, bare leather .20,.11,.06, sole .060,.040,.018 | laces as yellow cloth | mallet red .24,.020,.014, cream .46,.37,.23, blue .028,.055,.10, gold .42,.23,.045 (metal under .3), bare wood .22,.13,.065
roughness: cloth .80 to .92; face paint .45 to .60, sweat .35; lips and nose .35 to .45; eyes .25 to .35 (glassier flickers without antialiasing); teeth .35 to .45; boots .45 to .65, toe caps .35 to .45; mallet .45 to .65, bare wood .8

## skin set (`paint_skin.py`: skin = face, neck, scalp, hands, the shin behind the tear; `paint_parts.py`: eye, teeth, hair)
- He paints himself every day and never washes. From below: old grey skin, red veins, age spots, sparse white stubble -> a yellowed film of old greasepaint -> today's thick white, put on with fingers and a brush -> teal -> red. Brush edges 2 to 3 mm wide and thinner, a faint older outline beside today's. White ends ragged on the neck and round the ears: bare dirty skin below, grey and brown, with the dark gap to the ruff.
- White breaks where the face moves: crow's feet, folds beside the mouth, frown lines, brow (m_crack, m_wrinkle). Skin shows on nostrils, lid rims, and where he sweats: five to seven narrow runs from the hairline and lower lids. Not a dried mud mask: cracks only near eyes, mouth, brow, forehead.
- Eyes alive and human: pale grey-green iris with a dark ring, wet, yellowish veined whites, red rims, darkness of the socket round them so that they jump out. They must catch the player's eye at 4 m.
- Teeth yellow-brown, different from each other, dark gum line and gaps, plaque; everything behind them dark.
- Nose: red wax on a real nose, thumb dents, dirt along its rim, worn at the tip, shinier than the paint. Lips: thick red over the lip line, cracked in the vertical creases, thin in the corners.
- Hands: greasepaint worn off knuckles, finger tips and palms, brown-grey skin beneath, black under the nails, one black nail (left middle finger), dirt in every crease. Darker than the face.
- Hair: dyed over grey, dull, greasy; roots nearly black, tips bleached towards orange, dust on top; dark scalp with stubble at the hairline so that the locks do not look stuck on.
- Do not use the Jailor's `tame()` on paint, wax or hair: it kills red.
## cloth set (`paint_cloth.py`: suit, patches, ruffle, cuffs, socks)
- Print from `prints.py` per texel, crisp, on (piece, pattern uv). Dye washed out in clouds, worn to the raw thread on knees, elbows, seat, shoulders and along seams; sewn seams with a shadow and a pale ridge, double stitched hems, loose threads. A visible coarse weave in the close view.
- Large soft stains (60 mm and more): brown tide lines, grease down the front and on the thighs where he wipes his hands, mud up the trouser legs from the hem to the knee with splashes, dark armpits, sawdust and dust on shoulders and back. Clean, readable print in between.
- Ruff: the brightest cloth. Yellowed, brown tide lines from the neck outwards, face paint smeared on its inner edge, grey dust on the upper sides, dark deep folds, red trim faded and bled into the cream. One side dirtier. Cuffs the same but dirtier.
- One texture for both sides of the cloth: paint nothing that would look wrong from inside.
- Folds are sculpted; paint them only as weak light and dark (10 %).
## props set (`paint_props.py`: boots, laces, poms, mallet)
- Boots: old leather painted red and blue by hand, paint cracked at the toe bend, knocked off on toe caps, heels and welt with a dark rim and bare leather under it, dried mud on sole and welt, stars in worn yellow, stitched seams. The bulbs shine dully.
- Laces: dirty yellow cord. Pompoms: matted wool, dark at the root, dust and lint on top.
- Mallet: a painted fairground prop that has hit many things: wood grain, layers of paint, chips to bare wood at the rims, dents, dark brown grime (never red-brown splashes) on both striking faces, polished handle where he holds it, dull gold rings.
