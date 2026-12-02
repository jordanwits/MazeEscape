# Handoff: harmonica playing pose is wrong on the new Tourist characters

Written 2026-12-02 for an agent starting with no context. Everything here was read from the
code or measured in the open Unity editor on that date unless it says otherwise.

## The problem

When a player holds Attack with the harmonica selected, the harmonica is raised "to the mouth".
On the four new player characters (the Tourists) it ends up at the **neck** instead, turned the
wrong way. On the old characters (the Survivalists) it is correct.

Nobody has seen this in play yet; it was predicted from the code by the agent that integrated the
Tourists, and the numbers below confirm it. **Reproduce it first** before changing anything.

## Why it happens

`Assets/Scripts/Player/HarmonicaItem.cs` builds the playing pose in the head bone's frame using
three serialized values that describe the *Survivalist* head, stored on the shared item prefab
`Assets/Prefabs/Items/Harmonica.prefab`:

| Field (HarmonicaItem.cs) | Value on the prefab | Meaning |
|---|---|---|
| `faceForwardInHead` (line ~53) | (0.023, -1, 0) | head-bone-local direction the face looks along |
| `faceUpInHead` (line ~56) | (-0.998, -0.023, 0.061) | head-bone-local up of the face |
| `mouthInFace` (line ~50) | (-0.005, 0.027, 0.142) | lip line from the head bone, in face axes (x right, y up, z forward), metres |

`TryGetPlayPose(Transform head, bool firstPersonView, ...)` (line ~124) does
`head.rotation * faceForwardInHead` and `head.rotation * faceUpInHead`. The Tourist head bone has
different local axes, so both directions come out wrong.

Measured in the editor, character at the origin facing +Z, rest pose:

| | Survivalist (`Player_Survivalist`) | Tourist (`Player_Tourist_Teal`, same for all four) |
|---|---|---|
| Head bone | `head` at (0, 1.6552, -0.0398) | `mixamorig:Head` at (0, 1.5450, -0.0040) |
| Face forward, head-local | (0.023, -1, 0) | **(0, 0, 1)** |
| Face up, head-local | (-1, -0.023, 0) | **(0, 1, 0)** |
| First-person camera (`CameraPitch`) | (0, 1.7380, 0.1670) | (0, 1.6206, 0.1760) |

So for the Tourist the face axes are simply the head bone's own +Z and +Y.

## The complication: the Tourist's mouth is covered

The Tourists wear a jacket zipped up over the chin; that is the design and must stay. There are no
modelled lips. Front-most surface on the centre line, by height (world metres, rest pose):

| Height y | Face (head mesh) z | Collar front (body mesh, includes the zip) z |
|---|---|---|
| 1.54 | 0.104 | 0.131 |
| 1.56 | 0.110 | 0.138 |
| 1.58 | 0.157 (nose starts) | 0.137 |
| 1.60 | 0.161 (nose) | 0.128 (collar's top edge is about here) |
| 1.62 | 0.156 (nose) | - |

So where the lips would be is roughly (0, 1.555, 0.110), which in face axes from the head bone is
about **(0, 0.010, 0.114)**, and the collar's outer surface is about 2.5-3 cm in front of that.
A harmonica placed truly "on the lips" would be inside the collar.

**This needs a decision from the owner (Jordan). Ask before settling it.** The option that looks
sensible is to rest the harmonica against the *outside* of the collar at mouth height, i.e.
around (0, 0.015, 0.150) in face axes before `lipPress` / mouthpiece depth are applied. Putting
it above the collar edge instead would run into the nose. Whatever is chosen, also check these,
which sit near that spot and differ per character:
- Teal: bucket hat brim, front edge at about z 0.23 from y 1.66 up.
- Mustard: cap peak. Coral: visor peak.
- Violet: jacket hood is up; its drawstring toggles hang at about (±0.05, 1.56, 0.14).

## What is probably fine (verify, don't assume)

- The hand side of the pose is derived from the rig, not hard-coded:
  `HeldItemHandSocketFollow.ApplyHarmonicaPlayPose` (line ~204) and `CacheFistAxes` (line ~256)
  take the fist axes from the Humanoid knuckle bones and solve a two-bone IK on the right arm.
  But the Tourist hand is smaller (about 16 cm long against 23 cm) and its four hand sockets were
  transferred from the old hand scaled by 0.70, not re-fitted. Check the fist actually wraps the
  harmonica and that the arm reaches at every look pitch (the old character reached from -70 to
  +80 degrees with no gap).
- `forearmDirectionInFace`, `lateralShift`, `lipPress` and `firstPersonOffsetInFace` (0, 0, 0.2)
  are in face axes, so they should carry over once the face frame is right. The first-person
  offset exists because the camera sits at the face, so a harmonica at the mouth is invisible to
  its holder; it is shown 20 cm further out for the holder only. Confirm it is in view for the
  Tourist camera position above.

## Constraints

- **The Survivalist characters must keep working.** They are no longer in the lobby roster but
  their prefabs are untouched and still registered as a fallback. The current values live on the
  one shared `Harmonica.prefab`, so simply overwriting them breaks the fallback. The fix needs the
  face frame and mouth position to come from the *character*, with the item's current values as
  the fallback. One way: an optional anchor on each player prefab (a child of the head bone, or a
  small component) that `TryGetPlayPose` uses when present. That is a suggestion, not a
  requirement - choose what fits the code. The four Tourist heads are identical, so one set of
  values serves all four.
- The pose is computed locally on every peer (owner and observers) by `HeldItemHandSocketFollow`;
  only start/stop is networked (`NetworkPlayerInventory.Harmonica.cs`). So whatever carries the
  per-character data must be on the prefab for everyone, and no networking change should be
  needed. If you find you need one, stop and say so.
- Do not change the input, the audio, the track order or any tuning.
- Do not touch `Blender/`, and do not edit the Tourist FBX files or textures. If the right fix
  needs a model change (for example modelled lips or a lower collar), report it instead.
- Do not commit unless the owner asks. The working tree already has uncommitted work from the
  Tourist integration: new files under `Assets/Characters/Tourists/`,
  `Assets/Prefabs/Characters/Player_Tourist_*.prefab` and `Tourist_*.prefab`,
  `Assets/Textures/UI/Portraits/Tourist_*.png`, `Docs/tourist-integration/`, `Blender/` additions,
  and modified `Assets/Resources/DefaultNetworkPrefabs.asset` and
  `MultiplayerProjectSettings.asset`. Leave all of that as it is.

## Where things are

- `Assets/Scripts/Player/HarmonicaItem.cs` - the item; `TryGetPlayPose`, `PlayForearmDirection`,
  the serialized values above.
- `Assets/Scripts/Player/HeldItemHandSocketFollow.cs` - `ApplyHarmonicaPlayPose` (calls
  `TryGetPlayPose(_headBone, firstPersonView, ...)` at line ~220), `CacheFistAxes`,
  `SolveTwoBoneIK`.
- `Assets/Scripts/Player/PlayerController.Harmonica.cs` - hold-to-play input.
- `Assets/Scripts/Multiplayer/NetworkPlayerInventory.Harmonica.cs` - start/stop relay.
- `Assets/Prefabs/Items/Harmonica.prefab` - holds the serialized values.
- Player prefabs: `Assets/Prefabs/Characters/Player_Tourist_{Teal,Mustard,Coral,Violet}.prefab`
  (new roster) and `Player_Survivalist{,2,3,4}.prefab` (fallback). Each Tourist has three skinned
  renderers: `Tourist_<Name>_Body`, `_Arms`, `_Head`.
- Project rules: `CLAUDE.md` at the repo root (read it first: search scope, how to drive the
  editor through MCP for Unity or `python unity_mcp.py`, architecture).
- Background notes, in `C:\Users\jorda\.claude\projects\H--Unity-Maze-Escape\memory\`:
  `harmonica-item.md` (how the pose was built and tuned, and a screenshot gotcha: capturing the
  `PlayerView` camera in play mode returned stale frames - render from a fresh temporary camera
  copied to its pose instead), `tour-group-player-characters.md`, `unity-mcp-operations.md`
  (offline play-test kit that does not discard the user's open scene),
  `survivalist-playable-player.md`, `player-item-hold-ik.md`.
- Screenshots from the Tourist integration: `Docs/tourist-integration/` (files prefixed `v2_` are
  the current models).

## Done means

1. Reproduced the wrong pose on a Tourist, with a screenshot.
2. On all four Tourists, holding Attack raises the harmonica to the agreed spot, level, with its
   length across the mouth, the right fist wrapped round its end and the wrist not twisted.
   Checked from the front and the side at look pitches down, level and up, and in first person
   (holder sees it). No clipping through the collar, nose, hat brim or peak, or Violet's hood
   toggles beyond what the owner accepted.
3. `Player_Survivalist` still plays it exactly as before (compare against a screenshot taken
   before your change).
4. Releasing Attack, switching item, dropping it and ragdolling mid-song all still lower/stop it.
5. No compile errors, no new console errors.
6. Report what was verified and how, what was not (two-client behaviour cannot be tested in this
   setup - say so), and anything left for the owner.
