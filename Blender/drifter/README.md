# The Drifter: from sculpt to game mesh

Realistic player character, built entirely by scripts. Nothing here needs Blender's window: geometry runs in the system's
Python (numpy, scipy, OpenCV, PIL, trimesh, and an own C++ helper in `kit/`), Blender runs in the background for rendering,
tangents and export.

`cache/` holds every intermediate result and is **not** in git. Keep the folder: the cloth drapes in it (`jacket`, `hoodie2`,
`jeans2`, `collar`, `hood`, `beanie`) are finished work, and draping again gives slightly different folds.

## Results

| File | What it is |
|---|---|
| `../Drifter.blend` | rigged game mesh, 52 `mixamorig:` bones, T-pose, mouth shapes |
| `../export/drifter/Drifter.fbx` | the same for Unity |
| `../textures/drifter/` | `Drifter_Cloth_*` and `Drifter_Skin_*`, 4096: base colour, normal (OpenGL, Y+), metallic R / occlusion G / smoothness A |
| `../Drifter_HighPoly.blend` | the sculpt (over GitHub's size limit, git-ignored; `highpoly.sh` makes it) |
| `../export/drifter/Drifter_holds.json` | the grip of every held item, fitted to his hands (`holds.py`); its readme field explains it |
| `../export/drifter/Drifter_drive.json` | when each clothes shape `Fit_*` is switched on (copy of `cache/drive.json`, made by `drape_fix.py`) |
| `renders/` | the pictures for approval |

## Building again

After a change to colours or dirt only (`paint.py`, `skin.py`): `bash textures.sh 4096 ../textures/drifter both paint`

After a change to the mesh, the weights or the sculpt: `bash all.sh` (mesh, clothes following the body, tangents, textures, .blend, FBX, export checks; about 16 minutes).
After a change to the head or the hands, first in this order: `face.py`, `mouth.py`, `corners.py`, `hands.py`, `posed.py`, `wrists.py`,
`hipoly_skin.py`, `surf.py 2 jacket:jacket hoodie:hoodie2`, `parts.py trim`.
Then `bash checks.sh`, `bash highpoly.sh`, `python present.py`, `python corridor.py renders/8_in_game_look.png`.

For quick looks, started from this folder: `python tools/shots.py` (several close-ups on one sheet), `python tools/inspect_shots.py <folder>` (all standard close-ups).

## The order things depend on each other

1. **Body.** `s0_extract_base.py` takes the CC0 body out of `../source_cc0`, `s1_weights.py` gives it weights, `body.py` puts it
   into the relaxed A-pose the clothes are draped on.
2. **Sculpt of the skin.** `face.py`, `mouth.py` (teeth, gums, tongue), `corners.py` (lets the groove between the lips run out
   softly and lays the cheeks against the teeth; has to run again after every `face.py` or `mouth.py`),
   `hands.py` (rest pose), then `posed.py` carries both into the A-pose.
3. **Clothes.** Flat pattern pieces, sewn and draped by `tailor.py`: `jeans.py`, `hoodie.py`, `jacket.py`, `collar.py`,
   `beanie.py`, last `hood.py`. Work on a finished drape: `ankle.py`, `hem.py`, `age.py`, `creases.py`, and **`wrists.py`, which
   has to run again after every new drape of jacket or hoodie** (it shortens the sleeves to the wrist).
4. **Hard parts.** `boots.py`, `parts.py hat|trim|boots`, `tools/skull_teeth.py` + `mouth.py` (teeth, gums, tongue).
5. **Fine sculpt.** `hipoly_skin.py`, `surf.py`, `hipoly_fine.py`; collected by `hipoly.py`.
6. **Game mesh.** `game.py`: light meshes over the same patterns, weights (`fit.py`), mouth shapes, texture layout (`pack.py`).
   What the seams, stitches, tears and loose threads look like is in `detail.py`, `fringe.py` and `fray_hi.py`.
7. **Textures.** `bake.py` measures, `paint.py` and `skin.py` colour. Every texel knows its place on the pattern and on the body,
   so dirt goes where it would really collect.
8. **Rig and export.** `rig.py`, `check_export.py`.

## Clothes in motion

`drape_fix.py` runs straight after `game.py` (once per fresh mesh). It drapes the clothes over the body in 22 moments of the game's own
animations and stores the difference in 19 blend shapes `Fit_*` on body and arms. Bone rotations switch them on, by the rule in `drive.json`
(`drive.py` is the same rule in Python). `check_fit.py` compares the exported file with the build.

## Held items

`holds.py` solves the grip for every item of the game on the real item meshes, `holds_check.py --fbx=...` puts them together again from the
exported file and measures, `holds_show.py` makes the picture sheet, `grips.py` hands flashlight and crowbar to the picture poses. Run them again if the hand mesh changes.

## Talking

Five blend shapes on the head: `Mouth_Open`, `Mouth_Wide`, `Mouth_Round`, `Mouth_Press`, `Mouth_Teeth`. `talk.py` turns the voice
into their weights, 20 ms at a time, exactly the frames of the game's voice chat; it is written so that it can be carried over to C#
line by line. `talk_video.py voice.wav out.mp4` shows the result.

## Unity

In the game since 2026-12-30: `Assets/Characters/Drifter/` (model, textures, materials, grips, clothes rules),
`Assets/Prefabs/Characters/Player_Drifter.prefab` and `Drifter.prefab` (lobby figure), first place in the lobby.

- **After every new export:** menu Tools > Players > Set Up Drifter From Blender Export (`Assets/Editor/DrifterModelSetup.cs`, about
  15 seconds, can be repeated). First copy the new `Drifter.fbx` and the six textures over the ones in `Assets/Characters/Drifter/`; it reads
  `Drifter_holds.json` and `Drifter_drive.json` from `Blender/export/drifter/` itself. It sets the import options, avatar, materials, grips,
  both prefabs, the lobby picture and the network registration. Changes made by hand to his prefabs are lost.
- His prefabs are copies of `Player_Tourist_Teal` / `Tourist_Teal` with bones, meshes and avatar exchanged (same bone names), so anything
  new on the Tourists' prefabs reaches him the next time the menu entry runs.
- `CharacterGripPose` puts his fingers and wrist on the held item, `HeldItemHandSocketFollow` then seats the item, `CharacterGripLeftHand` adds
  the left hand, `CharacterClothFit` last sets the 19 clothes shapes from the joint angles. `VoiceMouth` moves the five mouth shapes with
  the voice chat, for teammates only: his own mouth does not move in his own mirrors.
- `unity/grips` and `unity/cloth` hold the same scripts with tests that run without Unity (`test/`).
