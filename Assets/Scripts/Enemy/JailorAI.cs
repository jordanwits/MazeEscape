using System.Collections;
using System.Collections.Generic;
using Unity.Netcode;
using Unity.Netcode.Components;
using UnityEngine;
using UnityEngine.AI;
using UnityEngine.SceneManagement;
using UnityEngine.Serialization;

[DisallowMultipleComponent]
[RequireComponent(typeof(Animator))]
[RequireComponent(typeof(NavMeshAgent))]
[RequireComponent(typeof(CharacterController))]
public class JailorAI : MonoBehaviour, IBlindableEnemy, ILurableEnemy
{
    enum JailorState
    {
        Idle,
        Patrol,
        Investigating,
        Chase,
        Grabbing,
        Carrying,
        JailDelivery
    }

    enum JailDeliveryPhase
    {
        OpeningDoor,
        /// <summary>At the marker: the put-down clip plays, the prisoner leaves the hand partway through it.</summary>
        PuttingDown,
        DroppingPlayer,
        ExitingCell,
    }

    [Header("References")]
    [SerializeField] Animator animator;
    [SerializeField] NavMeshAgent navMeshAgent;
    [SerializeField] CharacterController characterController;
    [Tooltip("Chest / arms attach point for the carried player (child of Jailor).")]
    [SerializeField] Transform carryAttach;
    [Header("Carried player pose (vs CarryAttach)")]
    [Tooltip("Translation in CarryAttach local axes (meters). Small nudges so the align point (below) lines up with CarryAttach after rotation.")]
    [SerializeField] Vector3 carriedPlayerLocalPositionOffset;
    [Tooltip("Rotation in CarryAttach local space (degrees). Try (180,0,0) or (0,180,0) to flip upside down; adjust per rig.")]
    [SerializeField] Vector3 carriedPlayerLocalEulerOffset;
    [Tooltip(
        "Player-pivot to body point you want on CarryAttach, in the player's local space (Y up the body). "
        + "Character roots are usually at the feet, so the attach sat at the ankles — use ~chest height (e.g. 0,1,0) so the chest lines up with the hands.")]
    [SerializeField] Vector3 playerRootToCarryAlignPointLocal = new Vector3(0f, 1f, 0f);
    [Tooltip("World drop point (jail cell). Assign per scene instance; NavMesh-sampled when moving.")]
    [SerializeField] Transform carryDestination;
    [Tooltip("If Carry Destination is empty: at Start, GameObject.Find(this exact name). Use a unique name. Maze builds usually assign via ProceduralMazeCoordinator instead.")]
    [SerializeField] string carryDestinationObjectName;
    [Header("Jail cell door (optional)")]
    [Tooltip("Hinge door on the jail prefab. If empty, a HingeInteractDoor under the carry destination root is used.")]
    [SerializeField] HingeInteractDoor jailCellDoor;

    /// <summary>Assign drop point at runtime (e.g. from <see cref="ServerNetworkPrefabSpawner"/> or maze build). Null clears to use forward fallback.</summary>
    public void SetCarryDestination(Transform destination)
    {
        carryDestination = destination;
        TryResolveJailCellDoorFromDestination();
    }

    [Header("Detection")]
    [SerializeField] LayerMask detectionMask;
    [SerializeField] float detectionRadius = 12f;
    [SerializeField] float loseTargetRadiusMultiplier = 1.5f;
    [SerializeField] float hearingRadius = 18f;
    [SerializeField] float voiceHearRadius = 22f;
    [SerializeField] float zombieNoiseHearRadius = 22f;
    [SerializeField] float targetNavMeshSampleRadius = 3f;
    [Tooltip("Half-angle of the vision cone, from facing. Players outside it are only found by hearing (sprint/voice/zombie noise) — sneaking behind works. 180 restores the old omniscient detection.")]
    [SerializeField, Range(10f, 180f)] float detectionFovHalfAngleDegrees = 100f;
    [Tooltip("If enabled, sight checks require a clear ray to the player.")]
    [SerializeField] bool requireDetectionLineOfSight = true;
    [SerializeField] LayerMask detectionLineOfSightMask = Physics.DefaultRaycastLayers;
    [SerializeField] float detectionLineOfSightHeight = 1.1f;
    [Tooltip(
        "Seconds between target-acquisition scans (the OverlapSphere + sight rays that only run while the "
            + "Jailor has NO target). Movement, chasing, grabbing and carrying stay per-frame, so this only "
            + "adds up to this much latency to first spotting a player — imperceptible at <= 0.15s and a real "
            + "CPU saver. Set 0 to scan every frame (original behaviour).")]
    [SerializeField, Min(0f)] float sensingInterval = 0.1f;

    [Header("Grab / carry")]
    [SerializeField] float grabRange = 1.55f;
    [Tooltip("Extra reach added on top of Grab Range when checking grab start (same idea as Zombie attackHitRangePadding).")]
    [SerializeField] float grabHitRangePadding = 0.15f;
    [Tooltip("Half-angle from Jailor forward toward the player — same semantics as Zombie attackHitHalfAngle.")]
    [FormerlySerializedAs("maxGrabAngleDegrees")]
    [SerializeField, Range(0f, 180f)] float grabHitHalfAngle = 55f;
    [SerializeField] float maxGrabVerticalDelta = 1.1f;
    [SerializeField] string grabTriggerParameter = "Grab";
    [SerializeField] float grabClipDurationFallback = 1.93f;
    [SerializeField] float attachFallbackDelay = 0.95f;
    [Tooltip(
        "Speed (m/s) he keeps closing on the target while the grab reaches out. The reach plays on an upper-body "
            + "layer over his running legs, so a player who just walks away cannot step out of a committed grab — "
            + "only a quick sprint from the edge of his reach slips it. 0 = plant in place for the whole reach.")]
    [SerializeField, Min(0f)] float grabLungeSpeed = 5f;
    [Tooltip(
        "Extra reach (m) on top of Grab Range + padding when the hand closes. The arm is fully extended by then; "
            + "the player is pulled at most this much further into his hand.")]
    [SerializeField, Min(0f)] float grabAttachReachSlack = 0.6f;
    [SerializeField] float carrySpeed = 2.4f;
    [SerializeField] float carryStoppingDistance = 0.65f;
    [SerializeField] float carryArrivalDistance = 1.1f;
    [SerializeField] float carryDestinationSampleRadius = 2f;
    [Tooltip("Forward distance used when carryDestination is not set.")]
    [SerializeField] float carryDestinationForwardFallback = 10f;
    [Tooltip("After dropping the player (non-jail carry), Jailor ignores everyone this long. Jail delivery skips this so other players stay targetable.")]
    [SerializeField] float postDropChaseCooldownSeconds = 6f;
    [Tooltip("Minimum time carrying before a drop is allowed (avoids instant drop spam if arrival distance is tiny).")]
    [SerializeField] float minCarrySecondsBeforeDrop = 0.85f;
    [Tooltip("Max horizontal distance from carry marker to still accept NavMesh snap for pathing (expand if the jailor never reaches the drop).")]
    [SerializeField] float carryDestinationNavSnapMaxDistance = 24f;
    [Tooltip(
        "While carrying to jail, unlock/open the resolved cell door early when within this horizontal distance (m). "
        + "Needed when the door was left closed after an escape so NavMesh can path inside before the drop. "
        + "Keep modest: very large values effectively open from far away; jail doors are chosen by preferring Jail Cell Start Unlocked hinge doors in the carry subtree.")]
    [SerializeField]
    float jailDoorPremptiveOpenDistance = 7f;
    [Tooltip(
        "Distance (m, measured to the door object) at which a carry hands off to the delivery sequence when the cell "
        + "door is not already open and idle. The drop marker sits behind the leaf, so the walk-in can never finish "
        + "against a shut door — he stops here, opens it, then walks the rest of the way in.")]
    [SerializeField]
    float jailDoorApproachHandoffDistance = 2.6f;
    [Tooltip(
        "Standoff (m) added to his own capsule radius when clearing the cell door leaf's swing arc. A leaf opening "
        + "into him sweeps him against the wall behind and he cannot push it back.")]
    [SerializeField, Min(0f)] float jailDoorSwingClearance = 0.25f;
    [Tooltip("Speed (m/s) of the step back out of the cell door's swing arc.")]
    [SerializeField, Min(0.1f)] float jailDoorBackOffSpeed = 2f;
    [Tooltip(
        "Give up on a cell door that never reaches open-and-idle after this long and drop the prisoner where he "
        + "stands — the release teleports them onto the drop marker and seals them either way.")]
    [SerializeField, Min(0.5f)] float jailDoorOpenWaitMaxSeconds = 4f;
    [Tooltip("Seconds after the put-down starts at which his hand opens (match the clip; the prisoner's feet are then just off the floor).")]
    [SerializeField, Min(0f)] float putDownReleaseSeconds = 0.67f;
    [Tooltip("Seconds after the put-down starts at which he turns to leave the cell. Never earlier than the release.")]
    [SerializeField, Min(0f)] float putDownTotalSeconds = 1.25f;
    [Tooltip("Farthest (m) from the drop marker the prisoner may be let go straight out of his hand. Farther than this, or with a wall between, they are placed on the marker instead.")]
    [SerializeField, Min(0f)] float putDownMaxMarkerDistance = 1.6f;
    [Tooltip("Seconds over which a grabbed player is pulled from where they stood into his closing hand.")]
    [SerializeField, Min(0f)] float grabPullInSeconds = 0.14f;
    [Tooltip("After dropping a prisoner, the Jailor walks this far past the jail door before returning to patrol.")]
    [SerializeField] float jailExitDistance = 3.25f;
    [SerializeField] float jailExitArrivalDistance = 0.85f;
    [SerializeField] float jailExitMaxSeconds = 6f;
    [Tooltip("Normal patrol/investigation points this close to the jail drop marker are rejected while the jail door is locked closed.")]
    [SerializeField] float sealedJailInteriorAvoidRadius = 3.75f;
    [Header("Jailor key drop")]
    [Tooltip("Spawned when a player is grabbed. Add JailorKey to Default Network Prefabs if you use ForceSamePrefabs (no runtime AddNetworkPrefab).")]
    [SerializeField] GameObject jailorKeyWorldPrefab;
    [Tooltip("Local offset from the jailor root (Z = forward, Y = up).")]
    [SerializeField] Vector3 jailorKeyDropLocalOffset = new Vector3(0f, 0.12f, 0.55f);

    [Header("Movement")]
    [SerializeField] float walkSpeed = 2.6f;
    [SerializeField] float runSpeed = 3.25f;
    [SerializeField] float rotationSpeed = 360f;
    [SerializeField] float gravity = -20f;
    [SerializeField] float groundedStickDown = 2f;
    [Tooltip("How often chase destination is refreshed. Lower = more reactive, higher = less path jitter.")]
    [SerializeField] float destinationRefreshInterval = 0.1f;
    [Tooltip("Minimum target movement before forcing a path refresh.")]
    [SerializeField] float destinationRefreshMinDistance = 0.2f;
    [Tooltip("When chasing, use run speed (Jailor does not use stamina).")]
    [SerializeField] bool alwaysRunWhenChasing = true;
    [Tooltip(
        "CharacterController can snag on small prop colliders that still sit on the NavMesh. When intent speed stays high but "
            + "actual motion stays near zero, nudge to a nearby NavMesh point and reset the path.")]
    [SerializeField] float propStuckDesiredSpeedThreshold = 0.28f;
    [SerializeField] float propStuckActualSpeedThreshold = 0.06f;
    [SerializeField] float propStuckAccumulateSeconds = 0.55f;
    [SerializeField] float propStuckRecoveryCooldown = 1.1f;
    [SerializeField, Min(3)] int propStuckSampleAttempts = 12;
    [SerializeField, Min(0.05f)] float propStuckNudgeMinRadius = 0.4f;
    [SerializeField, Min(0.05f)] float propStuckNudgeMaxRadius = 2.1f;
    [SerializeField, Min(0.25f)] float propStuckNavSampleRadius = 3.5f;

    [Header("Chase corridor centering")]
    [Tooltip(
        "While chasing, steer toward the middle of the hallway instead of letting the baked NavMesh path hug "
            + "the inside corners. The string-pulled path runs tight against corners, so the body clips the walls "
            + "and hangs on them. Probing the sides and leaning toward the open one keeps the Jailor off the walls "
            + "before it grinds into them.")]
    [SerializeField] bool chaseCenterInCorridor = true;
    [Tooltip("Gap (m, on top of the Jailor's own scaled radius) it tries to keep from a side wall while chasing. Also the sideways probe reach.")]
    [SerializeField, Min(0f)] float chaseWallSideClearance = 0.9f;
    [Tooltip("How far ahead (m) to also probe so the Jailor widens its line BEFORE it reaches the corner the path is cutting.")]
    [SerializeField, Min(0f)] float chaseWallLookAhead = 1.4f;
    [Tooltip("Max fraction of chase speed redirected sideways toward the open side (1 ≈ a 45° lean toward center).")]
    [SerializeField, Range(0f, 1f)] float chaseCenterSteerStrength = 0.65f;
    [Tooltip("Height (m) above the feet at which the left/right clearance rays are cast.")]
    [SerializeField, Min(0f)] float chaseWallProbeHeight = 1f;

    [Header("Pit recovery")]
    [Tooltip(
        "Watchdog for the case where the Jailor lands on a tiny NavMesh patch inside a pit. "
            + "RecoverNavMeshIfOffMesh skips when isOnNavMesh=true, so this fires when his Y sits well below the nearest rim NavMesh.")]
    [SerializeField, Min(0.05f)] float pitStuckCheckInterval = 0.25f;
    [Tooltip("How far (meters) below the nearest sampled NavMesh point he must sit to count as 'in a pit'.")]
    [SerializeField, Min(0.25f)] float pitStuckBelowNavMeshThreshold = 1.5f;
    [Tooltip("Vertical search lift used when sampling NavMesh above the Jailor — should cover the deepest pit.")]
    [SerializeField, Min(1f)] float pitStuckVerticalSearchHeight = 12f;
    [Tooltip("XZ sample radii (meters) tried in order when looking for a rim NavMesh point to warp to.")]
    [SerializeField] float[] pitStuckSampleRadii = { 4f, 8f, 16f, 28f };
    [Tooltip("Below this horizontal speed (m/s) the Jailor counts as 'not progressing' for pit-stuck accumulation.")]
    [SerializeField, Min(0f)] float pitStuckLowSpeedThreshold = 0.25f;
    [Tooltip("Sustained seconds matching all pit-stuck conditions before a rescue warp fires.")]
    [SerializeField, Min(0.25f)] float pitStuckAccumulateSeconds = 1.75f;
    [Tooltip("Minimum seconds between pit-stuck rescue warps so the watchdog can't loop on a deep arrival landing.")]
    [SerializeField, Min(0.25f)] float pitStuckRescueCooldown = 1.5f;
    [Tooltip("Vertical lift applied after pit-stuck warp so the agent does not immediately re-sample pit-floor NavMesh.")]
    [SerializeField, Min(0f)] float pitStuckRescueLift = 0.1f;

    [Header("Patrol")]
    [SerializeField] float patrolSpeed = 2.2f;
    [SerializeField] float patrolMinWaypointDistance = 6f;
    [SerializeField] float patrolMaxWaypointDistance = 14f;
    [SerializeField] float patrolArrivalDistance = 1f;
    [SerializeField] float patrolDestinationRefreshInterval = 0.45f;
    [SerializeField] int patrolSampleAttempts = 14;
    [Tooltip("Avoid recently visited points so the jailor does not bounce in dead-end loops.")]
    [SerializeField] int patrolRecentDestinationMemory = 6;
    [SerializeField] float patrolRecentDestinationRadius = 3.5f;
    [SerializeField] float patrolStuckVelocityThreshold = 0.18f;
    [SerializeField] float patrolProgressCheckInterval = 0.35f;
    [SerializeField] float patrolMinProgressDistance = 0.1f;
    [SerializeField] float patrolStuckSeconds = 2f;
    [SerializeField] float patrolRepathCooldown = 0.9f;
    [SerializeField] float investigationArrivalDistance = 1.2f;
    [SerializeField] float investigationLingerSeconds = 10f;
    [Tooltip("While searching a spot he stands and looks around for this long before walking to the next one (match the Search clip).")]
    [SerializeField, Min(0f)] float investigationLookSeconds = 6f;
    [Tooltip("A look around is not started with less than this left of the search.")]
    [SerializeField, Min(0f)] float investigationMinLookSeconds = 1.5f;
    [SerializeField] float investigationSearchRadius = 3.5f;
    [SerializeField] float investigationSearchMinWaypointDistance = 1.2f;
    [SerializeField] int investigationSearchSampleAttempts = 10;
    [SerializeField] float chaseLoseLineOfSightSeconds = 2f;

    [Header("Flashbang")]
    [Tooltip("He stands and reels from the flash for this long before he starts to stumble around (match the Flash Hit clip).")]
    [SerializeField, Min(0f)] float flashRecoilSeconds = 0.9f;
    [Tooltip("Fastest he turns while he gropes about blind (degrees per second). Faster than this his feet cannot follow.")]
    [SerializeField, Min(10f)] float blindTurnSpeed = 75f;

    [Header("Animator")]
    [SerializeField] string speedParameter = "Speed";
    [SerializeField] string groundedParameter = "Grounded";
    [SerializeField] string verticalVelocityParameter = "VerticalVelocity";
    [SerializeField] string grabStateName = "Grab";
    [Tooltip("Bool set true while carrying a player; switches to the carrying clips on all peers.")]
    [SerializeField] string carryingBoolParameter = "Carrying";
    [SerializeField] string jumpTriggerParameter = "Jump";
    [Tooltip("Bool, true while a flashbang has him blind.")]
    [SerializeField] string blindedBoolParameter = "Blinded";
    [Tooltip("Bool, true for the first moment of a flash (the recoil), then the stumble takes over.")]
    [SerializeField] string reelingBoolParameter = "Reeling";
    [Tooltip("Bool, true while he stands and looks around for someone he lost or heard.")]
    [SerializeField] string searchingBoolParameter = "Searching";
    [Tooltip("Bool, true while he puts a prisoner down.")]
    [SerializeField] string puttingDownBoolParameter = "PuttingDown";
    [Tooltip("Float, playback speed of the walking and running states: his real speed over the speed the clip was made for, so the feet stay on the floor.")]
    [SerializeField] string gaitRateParameter = "GaitRate";
    [Tooltip("Speeds (m/s) the patrol, chase, carry and stumble clips are animated at.")]
    [SerializeField, Min(0.1f)] float walkClipSpeed = 2.2f;
    [SerializeField, Min(0.1f)] float runClipSpeed = 4f;
    [SerializeField, Min(0.1f)] float carryClipSpeed = 6f;
    [SerializeField, Min(0.1f)] float staggerClipSpeed = 1f;
    [Tooltip("Seconds into the jump clips at which his feet land. The clip is slowed or sped up so this falls on the end of the actual jump.")]
    [SerializeField, Min(0.1f)] float jumpClipLandingSeconds = 0.53f;
    [Tooltip("Speed parameter at which he purely patrols (x) and purely chases (y). In between the two clips are blended in step. Written by JailorModelSetup, as are the lengths of both clips in seconds below.")]
    [SerializeField] Vector2 moveBlendSpeeds = new Vector2(0.55f, 1f);
    [SerializeField] Vector2 moveClipSeconds = new Vector2(2.6f, 1.733f);
    [SerializeField, Min(0.1f)] float carryClipSeconds = 1.6f;
    [SerializeField] string moveStateName = "Move";
    [SerializeField] string carryRunStateName = "Carry Run";
    [Tooltip("Moments of the running loops (0-1) in which the jump clips can start: his left foot has just come down.")]
    [SerializeField] Vector2 moveTakeOffPhases = new Vector2(0.173f, 0.673f);
    [SerializeField] Vector2 carryRunTakeOffPhases = new Vector2(0.146f, 0.667f);
    [SerializeField] string staggerStateName = "Stagger";
    [SerializeField] string jumpStateName = "Running Jump";
    [SerializeField] string carryJumpStateName = "Carry Jump";
    [Tooltip("Use actual horizontal move speed for the blend tree (matches feet). 0 = instant; higher = less flicker between idle and move.")]
    [SerializeField] float animatorSpeedLerp = 12f;
    [Tooltip("Below this normalized speed, treat movement as idle to avoid idle/walk chatter.")]
    [SerializeField] float idleSpeedDeadZone = 0.08f;

    [Header("Audio")]
    [Tooltip("If there are several, never the same twice in a row.")]
    [SerializeField] AudioClip[] footstepClips;
    [SerializeField, Range(0f, 1f)] float walkStepVolume = 0.45f;
    [SerializeField, Range(0f, 1f)] float runStepVolume = 0.7f;
    [Tooltip("Coming down on the far side of a pit.")]
    [SerializeField] AudioClip landingClip;
    [SerializeField, Range(0f, 1f)] float landingVolume = 0.9f;
    [FormerlySerializedAs("jailorFootstepAudioSource")]
    [SerializeField] AudioSource footstepAudioSource;
    [Tooltip("Now and then while he patrols or searches, so that he can be heard before he is seen.")]
    [SerializeField] AudioClip[] idleVoiceClips;
    [Tooltip("He has found someone.")]
    [SerializeField] AudioClip[] spottedVoiceClips;
    [Tooltip("Now and then while he is running someone down.")]
    [SerializeField] AudioClip[] chaseVoiceClips;
    [Tooltip("He has someone in his hand.")]
    [SerializeField] AudioClip[] caughtVoiceClips;
    [Tooltip("A flashbang has blinded him.")]
    [SerializeField] AudioClip[] hurtVoiceClips;
    [SerializeField, Range(0f, 1f)] float idleVoiceVolume = 0.5f;
    [SerializeField, Range(0f, 1f)] float chaseVoiceVolume = 0.8f;
    [SerializeField, Range(0f, 1f)] float voiceVolume = 0.9f;
    [Tooltip("On its own because this line sounds right in the ear of whoever he is holding.")]
    [SerializeField, Range(0f, 1f)] float caughtVoiceVolume = 0.55f;
    [Tooltip("Shortest and longest silence before the next idle line. Every other line starts it anew.")]
    [SerializeField] Vector2 idleVoicePause = new Vector2(15f, 28f);
    [Tooltip("The same for the chase lines.")]
    [SerializeField] Vector2 chaseVoicePause = new Vector2(5f, 10f);
    [Tooltip("He only gives the spotted line again after this many seconds without prey, not every time they come round a corner.")]
    [SerializeField, Min(0f)] float spottedVoiceCooldown = 12f;
    [FormerlySerializedAs("jailorLaughAudioSource")]
    [SerializeField] AudioSource voiceAudioSource;
    [SerializeField] float jailorMinFootstepMoveSpeed = 0.2f;
    [Tooltip("When in each clip (0-1) a foot comes down. Written by JailorModelSetup from the clips themselves.")]
    [SerializeField] float[] walkStepPhases = { 0.13f, 0.63f };
    [SerializeField] float[] runStepPhases = { 0.1f, 0.6f };
    [SerializeField] float[] carryRunStepPhases = { 0.1f, 0.6f };
    [SerializeField] float[] staggerStepPhases = { 0.1f, 0.35f, 0.6f, 0.85f };

    [Header("Off-mesh jump")]
    [Tooltip("Seconds to traverse a pit NavMeshLink at Off-mesh jump reference span (wider links scale up to min/max).")]
    [SerializeField] float offMeshJumpDuration = 0.72f;
    [Tooltip("Horizontal distance (meters) that Off-mesh jump duration is tuned for (e.g. original MG_Pit link span).")]
    [SerializeField, Min(0.25f)] float offMeshJumpReferenceSpan = 5f;
    [SerializeField, Min(0.15f)] float offMeshJumpMinDuration = 0.42f;
    [SerializeField, Min(0.15f)] float offMeshJumpMaxDuration = 1.85f;
    [Tooltip("Extra vertical arc height applied during the pit jump (scales slightly for wider spans).")]
    [SerializeField] float offMeshJumpArcHeight = 1.05f;
    [SerializeField, Min(1f)] float offMeshJumpMaxArcScale = 1.55f;
    [Tooltip("When this close to the end of the link, finish the traversal (also grows with link length).")]
    [SerializeField] float offMeshJumpLandingSnapDistance = 0.45f;
    [Tooltip("Added landing snap radius per meter of horizontal link length (wider pits).")]
    [SerializeField, Range(0f, 0.5f)] float offMeshJumpLandingSnapSpanFraction = 0.14f;
    [Tooltip("Small cooldown to avoid instant retrigger on nearby links.")]
    [SerializeField] float offMeshJumpCooldown = 0.12f;
    [Tooltip("He comes down this far behind the end of the link if there is floor, metres. The leap is made for about 6 m in all.")]
    [SerializeField, Min(0f)] float offMeshJumpLandingRoom = 1.2f;
    [Tooltip("Speed he comes down with, metres per second. The landing steps of the jump clips are made for it.")]
    [SerializeField, Min(0f)] float jumpLandingSpeed = 4f;
    [Tooltip("Seconds after touchdown for which he keeps the landing speed: as long as the jump clip still has him on the landing foot.")]
    [SerializeField, Min(0f)] float jumpLandingRunSeconds = 0.45f;
    [Tooltip("Seconds after that until he is back at the speed his state asks for.")]
    [SerializeField, Min(0.05f)] float jumpLandingEaseSeconds = 0.5f;

    readonly Collider[] _detectionHits = new Collider[16];
    readonly RaycastHit[] _lineOfSightHits = new RaycastHit[16];
    const float JumpRunUpMaxSeconds = 1.5f;
    /// <summary>He starts to fit his strides to the edge this far away.</summary>
    const float JumpStrideMatchDistance = 10f;
    /// <summary>
    /// He takes off between these distances from the start of the link, which is 0.7 m from the edge. The foot he pushes
    /// off with stands as far in front of him: any later and it would stand on air.
    /// </summary>
    const float JumpTakeOffEarliest = 1.4f;
    const float JumpTakeOffLatest = 0.25f;
    const float JumpLandingFootSeconds = 0.15f;
    const float JumpLandingTurnSpeed = 300f;
    /// <summary>Sent straight back over the pit he brakes this long, then turns on his feet; the leap itself may take the rest of the turn.</summary>
    const float JumpLandingBrakeSeconds = 0.2f;
    const float JumpMaxTurnInTheAir = 40f;
    float _nextSenseTime = -1f;

    JailorState _state;
    EnemyBlindEffect _blindEffect;
    Transform _target;
    PlayerHealth _targetHealth;
    NetworkPlayerAvatar _carriedAvatar;
    Vector3 _horizontalVelocity;
    Vector3 _verticalVelocity;
    float _intendedMoveSpeed;
    float _smoothedAnimSpeed;
    Vector3 _lastPathDestination;
    Vector3 _lastCarryPathDestination;
    float _nextDestinationRefreshTime;
    bool _hasSpeedParameter = true;
    bool _hasGroundedParameter = true;
    bool _hasVerticalVelocityParameter = true;
    bool _hasGrabTriggerParameter = true;
    bool _hasJumpTriggerParameter = true;
    bool _hasCarryingParameter = true;
    bool _hasBlindedParameter;
    bool _hasReelingParameter;
    bool _hasSearchingParameter;
    bool _hasPuttingDownParameter;
    bool _hasGaitRateParameter;
    int _moveStateHash;
    int _carryRunStateHash;
    int _staggerStateHash;
    int _jumpStateHash;
    int _carryJumpStateHash;
    bool _loggedMissingAnimatorParams;
    bool _loggedMissingJumpTriggerParam;
    const string EnemyLayerName = "Enemy";
    const string JailorLayerName = "Jailor";
    static bool s_HasConfiguredEnemyJailorCollision;

    /// <summary>
    /// Register before any Awake so zombies and jailor never rely on spawn order for layer ignores.
    /// </summary>
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void RegisterIgnoreEnemyJailorPhysicsCollision()
    {
        int enemyLayer = LayerMask.NameToLayer(EnemyLayerName);
        int jailorLayer = LayerMask.NameToLayer(JailorLayerName);
        if (enemyLayer < 0 || jailorLayer < 0)
            return;
        Physics.IgnoreLayerCollision(enemyLayer, jailorLayer, true);
        s_HasConfiguredEnemyJailorCollision = true;
    }

    NetworkObject _networkObject;
    NetworkJailorAvatar _networkJailorAvatar;
    int _grabStateHash;
    /// <summary>Layer holding the Grab state (the upper-body "Grab Reach" layer); -1 until resolved.</summary>
    int _grabLayerIndex = -1;
    bool _grabAttachCompleted;
    float _grabbingStartedTime;
    /// <summary>Where the grabbed player stood when the hand closed; LateUpdate eases them from here into it.</summary>
    Vector3 _grabPullInFromPosition;
    Quaternion _grabPullInFromRotation = Quaternion.identity;
    float _grabPullInStartedTime = float.NegativeInfinity;
    /// <summary>World radius of the grab target's capsule, so the lunge stops at body contact instead of shoving.</summary>
    float _grabTargetRadius;
    bool _enteredCarrying;
    ObstacleAvoidanceType _resumeObstacleAvoidanceAfterCarry;
    bool _suspendedAvoidanceDuringCarry;
    float _suppressChaseUntil;
    /// <summary>Set when a grab wind-up ends out of reach, so he closes the distance again before re-lunging.</summary>
    float _nextGrabAllowedTime;
    const float GrabAbortRetryDelaySeconds = 0.6f;
    float _carryPhaseStartedTime;
    Vector3 _carryPreservedPlayerLossyScale = Vector3.one;
    bool _isTraversingOffMeshJump;
    Vector3 _offMeshJumpStart;
    Vector3 _offMeshJumpEnd;
    float _offMeshJumpStartedTime;
    float _nextOffMeshJumpAllowedTime;
    float _offMeshJumpActiveDuration = 0.72f;
    float _offMeshJumpActiveArcHeight = 1.05f;
    float _offMeshJumpActiveLandingSnap = 0.45f;
    float _jumpRunUpSeconds;
    int _jumpRunUpFrame;
    float _jumpLandingRunUntil;
    float _nextJumpRouteCheckTime;
    NavMeshPath _jumpRoute;
    /// <summary>Seconds of a flash that hit him in mid-air and takes effect when he is down again, 0 = none.</summary>
    float _flashAfterLanding;
    Vector3 _jumpLandingDirection;
    bool _hasPatrolDestination;
    Vector3 _patrolDestination;
    float _nextPatrolDestinationRefreshTime;
    float _nextPatrolProgressCheckTime;
    float _patrolPreviousRemainingDistance = float.PositiveInfinity;
    float _patrolStuckAccumulatedTime;
    float _nextPatrolRepathAllowedTime;
    readonly Queue<Vector3> _recentPatrolDestinations = new();
    NavMeshPath _patrolPathScratch;
    Vector3 _investigationPoint;
    bool _hasInvestigationPoint;
    bool _isLingerAtInvestigationPoint;
    float _investigationLingerEndTime;
    bool _hasInvestigationSearchDestination;
    Vector3 _investigationSearchDestination;
    float _investigationLookUntil = float.NegativeInfinity;
    float _flashRecoilUntil = float.NegativeInfinity;
    float _chaseLineOfSightLostSince = -1f;
    int _lastFootstepAnimStateHash;
    float _lastFootstepAnimNormalizedTime;
    bool _hasFootstepAnimSample;
    int _lastFootstepClip = -1;
    readonly int[] _lastVoiceClips = { -1, -1, -1, -1, -1 }; // per JailorVoice
    float _nextIdleVoiceTime = -1f;
    float _nextChaseVoiceTime;
    float _nextSpottedVoiceTime;
    Coroutine _voiceRoutine;
    Vector3 _positionBeforeCharacterMove;
    float _propStuckAccumulatedTime;
    float _nextPropStuckRecoveryTime;
    float _pitStuckAccumulatedTime;
    float _nextPitStuckCheckTime;
    float _nextPitStuckRescueTime;
    int _chaseWallIgnoreLayers;

    JailDeliveryPhase _jailDeliveryPhase;
    HingeInteractDoor _activeJailDoor;
    bool _jailDropApplied;
    Vector3 _jailExitDestination;
    bool _hasJailExitDestination;
    float _jailExitStartedTime;
    bool _resumeCarryWhenJailDoorOpens;
    float _jailDoorOpenWaitStartedTime;
    float _putDownStartedTime;
    float _nextJailDoorHandoffAllowedTime;
    Vector3 _jailDoorSwingCenter;
    float _jailDoorSwingRadius;
    bool _hasJailDoorSwingSweep;
    bool _faceJailDoorWhileClearingSwing;
    static readonly List<Collider> s_jailDoorColliderScratch = new();
    /// <summary>Keeps the at-door hand-off from re-firing on the carry it just handed back.</summary>
    const float JailDoorHandoffRetrySeconds = 1.25f;

    void Reset()
    {
        CacheReferences();
        EnsureEnemyAndJailorLayerSetup();
        ApplyAgentSettings();
        EnsurePatrolPathScratch();
    }

    void Awake()
    {
        CacheReferences();
        EnsureEnemyAndJailorLayerSetup();
        ApplyAgentSettings();
        EnsurePatrolPathScratch();
        _grabStateHash = Animator.StringToHash(grabStateName);
        _moveStateHash = Animator.StringToHash(moveStateName);
        _carryRunStateHash = Animator.StringToHash(carryRunStateName);
        _staggerStateHash = Animator.StringToHash(staggerStateName);
        _jumpStateHash = Animator.StringToHash(jumpStateName);
        _carryJumpStateHash = Animator.StringToHash(carryJumpStateName);
        _chaseWallIgnoreLayers = BuildActorLayerMask();

        // Registered from Awake/OnDestroy, NOT OnEnable/OnDisable: observers run this component DISABLED
        // (NetworkJailorAvatar.ApplyAuthorityState), and OnEnable/OnDisable registration meant the Jailor
        // registered on spawn and immediately unregistered again on every client — leaving the registry
        // empty there, so the player's proximity screen shake only ever fired for the host. Awake runs on a
        // component that is disabled later; OnDestroy runs whether or not it was ever enabled.
        JailorAIRegistry.Register(this);
    }

    void OnDestroy()
    {
        JailorAIRegistry.Unregister(this);
    }

    /// <summary>Layers the corridor-centering probe must ignore — players and other enemies are not "walls".</summary>
    static int BuildActorLayerMask()
    {
        int mask = 0;
        string[] actorLayers = { "Player", EnemyLayerName, JailorLayerName, "Clown" };
        for (int i = 0; i < actorLayers.Length; i++)
        {
            int layer = LayerMask.NameToLayer(actorLayers[i]);
            if (layer >= 0)
                mask |= 1 << layer;
        }
        return mask;
    }

    void EnsurePatrolPathScratch()
    {
        if (_patrolPathScratch == null)
            _patrolPathScratch = new NavMeshPath();
    }


    void Start()
    {
        TryResolveCarryDestinationByObjectName();
        TryResolveJailCellDoorFromDestination();
    }

    void TryResolveCarryDestinationByObjectName()
    {
        if (carryDestination != null || string.IsNullOrWhiteSpace(carryDestinationObjectName))
            return;

        GameObject found = GameObject.Find(carryDestinationObjectName.Trim());
        if (found != null)
        {
            carryDestination = found.transform;
            TryResolveJailCellDoorFromDestination();
        }
    }

    void TryResolveJailCellDoorFromDestination()
    {
        if (jailCellDoor != null || carryDestination == null)
            return;

        jailCellDoor = FindNearestHingeDoorInLocalPrefabHierarchy(carryDestination, carryDestination.position);
    }

    /// <summary>
    /// Resolves a door under the same prefab as <paramref name="anchor"/> by walking parents.
    /// Never uses <see cref="Transform.root"/> + GetComponentsInChildren (that can return the first door in the entire scene, e.g. start room).
    /// </summary>
    internal static HingeInteractDoor FindNearestHingeDoorInLocalPrefabHierarchy(Transform anchor, Vector3 referenceWorldPosition)
    {
        if (anchor == null)
            return null;

        const int maxParentSteps = 14;
        Transform t = anchor;
        for (int depth = 0; depth < maxParentSteps && t != null; depth++)
        {
            HingeInteractDoor[] doors = t.GetComponentsInChildren<HingeInteractDoor>(true);
            if (doors != null && doors.Length > 0)
                return PickJailDoorForCarrySubtree(doors, referenceWorldPosition);

            t = t.parent;
        }

        return null;
    }

    /// <summary>
    /// When a maze subtree contains multiple <see cref="HingeInteractDoor"/> (e.g. exit elevator + jail), taking the XY-nearest hinge
    /// can pick the elevator. Prefer jail cells (Use Key + Jail Cell Start Unlocked), then any keyed door (excludes free-swing elevators), then legacy nearest-any.
    /// </summary>
    internal static HingeInteractDoor PickJailDoorForCarrySubtree(HingeInteractDoor[] doors, Vector3 referenceWorldPosition)
    {
        if (doors == null || doors.Length == 0)
            return null;

        HingeInteractDoor PickClosest(System.Func<HingeInteractDoor, bool> include)
        {
            HingeInteractDoor best = null;
            float bestSqr = float.PositiveInfinity;
            for (int i = 0; i < doors.Length; i++)
            {
                HingeInteractDoor d = doors[i];
                if (d == null || !include(d))
                    continue;

                float sqr = (d.transform.position - referenceWorldPosition).sqrMagnitude;
                if (sqr < bestSqr)
                {
                    bestSqr = sqr;
                    best = d;
                }
            }

            return best;
        }

        HingeInteractDoor pick = PickClosest(d => d.IsJailCellStyleEntry);
        if (pick != null)
            return pick;

        pick = PickClosest(d => d.UseKeyToUnlock);
        if (pick != null)
            return pick;

        pick = null;
        float bestSq = float.PositiveInfinity;
        for (int i = 0; i < doors.Length; i++)
        {
            if (doors[i] == null)
                continue;

            float sqr = (doors[i].transform.position - referenceWorldPosition).sqrMagnitude;
            if (sqr < bestSq)
            {
                bestSq = sqr;
                pick = doors[i];
            }
        }

        return pick;
    }

    void ClearInvestigationState()
    {
        _hasInvestigationPoint = false;
        _isLingerAtInvestigationPoint = false;
        _investigationLingerEndTime = 0f;
        _hasInvestigationSearchDestination = false;
        _investigationSearchDestination = Vector3.zero;
        _investigationLookUntil = float.NegativeInfinity;
        _investigationSpeedOverride = 0f;
    }

    /// <summary>Used by <see cref="JailCellDoorTripwire"/> so the wire does not fire while the Jailor brings a prisoner in or is still in the delivery sequence.</summary>
    public bool BlocksJailDoorTripwire =>
        _state == JailorState.Carrying
        || _state == JailorState.Grabbing
        || (_state == JailorState.JailDelivery && _jailDeliveryPhase != JailDeliveryPhase.ExitingCell);

    static bool ShouldJailorIgnorePlayer(PlayerHealth health)
    {
        if (health == null || health.IsDead)
            return false;

        NetworkPlayerAvatar avatar = health.GetComponent<NetworkPlayerAvatar>();
        return avatar != null && avatar.IsSealedInJailCell;
    }

    /// <summary>
    /// Down (a trap knockdown), held, or still getting up. He waits for them to stand, like the Clown and the
    /// guard do: a ragdoll's root stays where the hit landed, so the reach test passes on a body lying there, and
    /// carrying one makes the root server-authoritative while the owner's ragdoll recovery is still pending — that
    /// recovery then fails partway on the client and leaves them stuck down for the rest of the section.
    /// </summary>
    static bool IsPlayerDowned(PlayerHealth health)
    {
        if (health == null)
            return false;

        PlayerRagdollController ragdoll = health.GetComponent<PlayerRagdollController>();
        return ragdoll != null && (ragdoll.IsRagdolled || ragdoll.IsHeld || ragdoll.IsGettingUp);
    }

    void OnEnable()
    {
        // Voice notifications stay keyed to the ENABLED component on purpose: they drive server-side AI
        // reactions, and an observer's disabled AI must not react to anything. Only the shake registry
        // (Awake/OnDestroy) has to outlive being disabled.
        ServerProximityVoiceNotifications.Register(this);
        TrySnapToNavMesh();
    }

    void LateUpdate()
    {
        if (!ShouldRunSimulation())
            return;
        bool useCarryPose =
            _grabAttachCompleted
            && carryAttach != null
            && _targetHealth != null
            && (_state == JailorState.Grabbing
                || _state == JailorState.Carrying
                || (_state == JailorState.JailDelivery
                    && !_jailDropApplied
                    && (_jailDeliveryPhase == JailDeliveryPhase.OpeningDoor
                        || _jailDeliveryPhase == JailDeliveryPhase.PuttingDown)));
        if (!useCarryPose)
            return;

        Transform pt = _targetHealth.transform;
        GetCarriedPlayerWorldPose(out Vector3 worldPos, out Quaternion worldRot);
        // The hand closes on someone who may stand up to grabAttachReachSlack beyond it: draw them in instead of
        // snapping them across the gap.
        float pull = grabPullInSeconds > 0.001f ? (Time.time - _grabPullInStartedTime) / grabPullInSeconds : 1f;
        if (pull < 1f)
        {
            pull = Mathf.SmoothStep(0f, 1f, pull);
            worldPos = Vector3.Lerp(_grabPullInFromPosition, worldPos, pull);
            worldRot = Quaternion.Slerp(_grabPullInFromRotation, worldRot, pull);
        }
        pt.SetPositionAndRotation(worldPos, worldRot);
        ApplyDesiredLossyScale(pt, _carryPreservedPlayerLossyScale);
    }

    void OnDisable()
    {
        ServerProximityVoiceNotifications.Unregister(this);

        // A deactivated GameObject really is gone from the world, so drop it from the shake registry too.
        // Merely disabling the COMPONENT (what observers do) must not — see the note in Awake.
        if (!gameObject.activeInHierarchy)
            JailorAIRegistry.Unregister(this);

        ReleaseCarriedPlayerIfNeeded();
    }

    void CacheReferences()
    {
        if (animator == null)
            animator = GetComponent<Animator>();
        if (navMeshAgent == null)
            navMeshAgent = GetComponent<NavMeshAgent>();
        if (characterController == null)
            characterController = GetComponent<CharacterController>();
        _networkObject = GetComponent<NetworkObject>();
        _networkJailorAvatar = GetComponent<NetworkJailorAvatar>();
        footstepAudioSource = ConfigureAudioSource(footstepAudioSource, "JailorFootstepAudio", 0f, 1.5f, 25f);
        voiceAudioSource = ConfigureAudioSource(voiceAudioSource, "JailorLaughAudio", 2.3f, 3f, 35f);

        if (animator != null)
        {
            animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            foreach (Animator other in GetComponentsInChildren<Animator>(true))
            {
                if (other != null && other != animator)
                    other.enabled = false;
            }

            CacheAnimatorParameterAvailability();
        }
    }

    AudioSource ConfigureAudioSource(AudioSource source, string childName, float height, float minDistance, float maxDistance)
    {
        if (source == null)
            source = EnsureNamedChildAudioSource(childName);

        source.transform.position = transform.position + Vector3.up * height; // metres: his root is scaled
        source.playOnAwake = false;
        source.loop = false;
        source.spatialBlend = 1f;
        // Unity's Logarithmic law never reaches silence, so he was faintly audible (unmuffled) level-wide.
        GameAudioManager.ApplyFadingLogRolloff(source, minDistance, maxDistance);
        source.dopplerLevel = 0f;
        GameAudioManager.RouteSfxSource(source);
        return source;
    }

    AudioSource EnsureNamedChildAudioSource(string childName)
    {
        if (string.IsNullOrWhiteSpace(childName))
            return null;

        Transform child = transform.Find(childName);
        if (child == null)
        {
            GameObject go = new GameObject(childName);
            go.transform.SetParent(transform, false);
            child = go.transform;
        }

        AudioSource source = child.GetComponent<AudioSource>();
        if (source == null)
            source = child.gameObject.AddComponent<AudioSource>();

        return source;
    }

    void CacheAnimatorParameterAvailability()
    {
        _hasSpeedParameter = HasAnimatorParameter(speedParameter, AnimatorControllerParameterType.Float);
        _hasGroundedParameter = HasAnimatorParameter(groundedParameter, AnimatorControllerParameterType.Bool);
        _hasVerticalVelocityParameter = HasAnimatorParameter(verticalVelocityParameter, AnimatorControllerParameterType.Float);
        _hasGrabTriggerParameter = HasAnimatorParameter(grabTriggerParameter, AnimatorControllerParameterType.Trigger);
        _hasJumpTriggerParameter = HasAnimatorParameter(jumpTriggerParameter, AnimatorControllerParameterType.Trigger);
        _hasCarryingParameter = HasAnimatorParameter(carryingBoolParameter, AnimatorControllerParameterType.Bool);
        _hasBlindedParameter = HasAnimatorParameter(blindedBoolParameter, AnimatorControllerParameterType.Bool);
        _hasReelingParameter = HasAnimatorParameter(reelingBoolParameter, AnimatorControllerParameterType.Bool);
        _hasSearchingParameter = HasAnimatorParameter(searchingBoolParameter, AnimatorControllerParameterType.Bool);
        _hasPuttingDownParameter = HasAnimatorParameter(puttingDownBoolParameter, AnimatorControllerParameterType.Bool);
        _hasGaitRateParameter = HasAnimatorParameter(gaitRateParameter, AnimatorControllerParameterType.Float);
    }

    /// <summary>
    /// Fires a trigger on every peer. Goes through <see cref="NetworkJailorAvatar"/>, which owns the
    /// ServerNetworkAnimator it adds in its own Awake — that runs after this component's Awake, so a reference
    /// cached here would stay null and the trigger would only ever play on the server.
    /// </summary>
    void SetReplicatedAnimatorTrigger(string triggerName)
    {
        if (animator == null)
            return;
        if (_networkJailorAvatar != null && _networkJailorAvatar.TryServerSetAnimatorTrigger(triggerName))
            return;
        animator.SetTrigger(triggerName);
    }

    bool HasAnimatorParameter(string parameterName, AnimatorControllerParameterType parameterType)
    {
        if (animator == null || string.IsNullOrWhiteSpace(parameterName))
            return false;

        AnimatorControllerParameter[] parameters = animator.parameters;
        for (int i = 0; i < parameters.Length; i++)
        {
            if (parameters[i].type == parameterType && parameters[i].name == parameterName)
                return true;
        }

        return false;
    }

    /// <summary>
    /// Set server-side; replicated by <see cref="ServerNetworkAnimator"/> (same channel as Speed/Grab).
    /// The animator switches to the carrying clips on it, on every peer.
    /// </summary>
    void SetCarryingAnimatorBool(bool value)
    {
        if (animator == null || !_hasCarryingParameter)
            return;
        animator.SetBool(carryingBoolParameter, value);
    }

    void ApplyAgentSettings()
    {
        if (navMeshAgent == null)
            return;

        navMeshAgent.enabled = true;
        navMeshAgent.speed = walkSpeed;
        navMeshAgent.angularSpeed = rotationSpeed;
        navMeshAgent.stoppingDistance = 0.5f;
        navMeshAgent.acceleration = Mathf.Max(navMeshAgent.acceleration, runSpeed * 4f);
        navMeshAgent.updatePosition = false;
        navMeshAgent.updateRotation = false;
        // Pit links must only be crossed by the scripted off-mesh jump. With auto-traverse on, any
        // window where the jump can't fire (state gate, post-rescue cooldown) leaves the agent
        // steering across the gap and the CharacterController walks off the rim into the pit.
        navMeshAgent.autoTraverseOffMeshLink = false;
        navMeshAgent.baseOffset = 0f;
        // Lower value = higher priority in NavMesh local avoidance — prevents deadlocks vs zombies also at default 50.
        navMeshAgent.avoidancePriority = 12;

        if (characterController != null)
        {
            characterController.skinWidth = 0.02f;
            characterController.minMoveDistance = 0.001f;
        }
    }

    /// <summary>
    /// While carrying, high-quality avoidance plus preferring NavMeshAgent.velocity can lock motion to corridor walls after CC slide.
    /// </summary>
    void SuspendNavObstacleAvoidanceForCarry()
    {
        if (navMeshAgent == null || _suspendedAvoidanceDuringCarry)
            return;
        _resumeObstacleAvoidanceAfterCarry = navMeshAgent.obstacleAvoidanceType;
        navMeshAgent.obstacleAvoidanceType = ObstacleAvoidanceType.NoObstacleAvoidance;
        _suspendedAvoidanceDuringCarry = true;
    }

    void ResumeNavObstacleAvoidanceAfterCarry()
    {
        if (navMeshAgent == null || !_suspendedAvoidanceDuringCarry)
            return;
        navMeshAgent.obstacleAvoidanceType = _resumeObstacleAvoidanceAfterCarry;
        _suspendedAvoidanceDuringCarry = false;
    }

    bool ShouldRunSimulation()
    {
        if (_networkObject != null
            && NetworkManager.Singleton != null
            && NetworkManager.Singleton.IsListening
            && !NetworkManager.Singleton.IsServer)
            return false;
        return true;
    }

    void Update()
    {
        if (!ShouldRunSimulation())
            return;

        _faceJailDoorWhileClearingSwing = false;

        if (_flashAfterLanding > 0f && !_isTraversingOffMeshJump)
        {
            float seconds = _flashAfterLanding;
            _flashAfterLanding = 0f;
            OnFlashbangBlinded(seconds);
        }

        // Flashbanged: no senses, no chase, no grab — just stumble in circles until it wears off. Anyone
        // he was carrying was already put down by OnFlashbangBlinded.
        if (IsBlinded)
        {
            UpdateBlindWander();
            return;
        }

        RecoverNavMeshIfOffMesh();
        UpdatePitStuckWatchdog();

        // A prisoner who dies in his arms (skeleton bash, pit, teammate friendly fire) has to be released HERE.
        // The state dispatch below only runs the Grabbing/Carrying cases while the target is ALIVE, so a death
        // drops him straight into patrol — and ReleaseCarriedPlayerIfNeeded stops answering the moment that
        // happens, because its own guard requires one of those states. The body would stay parented under him
        // with IsCarriedByJailor stuck true, which keeps the owner's transform server-authoritative and their
        // controller disabled: no movement for the rest of the section, even after respawning.
        // This runs BEFORE the sensing scan on purpose — that scan starts acquiring again the instant the
        // target reads dead, and a new live target landing in _targetHealth while the carry state was still
        // set would make the next UpdateCarrying treat a never-grabbed player as the cargo.
        // JailDelivery is deliberately excluded: it owns its own drop through UpdateJailDelivery.
        if ((_state == JailorState.Grabbing || _state == JailorState.Carrying)
            && (_targetHealth == null || _targetHealth.IsDead))
            ReleaseCarriedPlayerIfNeeded();

        // A target that died is dropped here — every branch below only reads a LIVE target, so the stale
        // reference would otherwise survive their whole death and hand him a free re-acquire (no sight, no
        // hearing, no line of sight) the moment NetworkPlayerRespawn flips them back to alive. Before the
        // sensing scan so a player he can genuinely perceive is still picked up this frame. The grab/carry
        // release above has already cleared its own target; JailDelivery keeps its one, since UpdateJailDelivery
        // owns that drop and clears it in ApplyCarryDropRelease.
        if (_state != JailorState.JailDelivery && (_targetHealth == null || _targetHealth.IsDead))
            ClearTarget();

        // Throttle the acquisition scan. RefreshTargetFromSightAndHearing() already no-ops once a target is
        // held, so this only paces the expensive search-phase OverlapSphere/rays; chase/grab/carry stay per-frame.
        if (_nextSenseTime < 0f)
            _nextSenseTime = Time.time + Random.Range(0f, Mathf.Max(0f, sensingInterval)); // stagger agents
        // Never while a delivery still holds its prisoner: if that one quits or dies in his hand, the next player in
        // sight would land in _targetHealth and be delivered in their place.
        bool holdingForDelivery = _state == JailorState.JailDelivery && !_jailDropApplied;
        if (!holdingForDelivery && (sensingInterval <= 0f || Time.time >= _nextSenseTime))
        {
            _nextSenseTime = Time.time + Mathf.Max(0f, sensingInterval);
            RefreshTargetFromSightAndHearing();
        }

        float loseRadius = Mathf.Max(detectionRadius, hearingRadius, voiceHearRadius)
            * Mathf.Max(1f, loseTargetRadiusMultiplier);

        bool carryingOrGrabbing = _state == JailorState.Carrying
            || _state == JailorState.Grabbing
            || _state == JailorState.JailDelivery;
        if (_targetHealth != null
            && !_targetHealth.IsDead
            && ShouldJailorIgnorePlayer(_targetHealth)
            && !carryingOrGrabbing)
            ClearTarget();

        if (_targetHealth != null && !_targetHealth.IsDead && !carryingOrGrabbing)
        {
            // Losing sight of them has already sent him searching: go on with that below. Stopping here for the rest of
            // the frame would hold him still for it, in the middle of a stride or of a leap.
            bool lostSight = _state == JailorState.Chase && UpdateChaseLostLineOfSight();
            if (!lostSight && Vector3.Distance(transform.position, _target.position) > loseRadius)
            {
                if (_state == JailorState.Chase)
                {
                    // Outran, not just out-of-sight: walk to where they last were and search, exactly like
                    // the line-of-sight loss path above — never teleport-forget mid-chase.
                    Vector3 lastKnownPosition = _target.position;
                    SetInvestigationPoint(lastKnownPosition);
                    ClearTarget();
                    EnterInvestigating();
                }
                else
                {
                    ClearTarget();
                }
            }
        }

        Vector3 desiredHorizontal = Vector3.zero;
        if (_state == JailorState.JailDelivery)
        {
            desiredHorizontal = UpdateJailDelivery();
        }
        else if (_targetHealth != null && !_targetHealth.IsDead)
        {
            switch (_state)
            {
                case JailorState.Idle:
                case JailorState.Patrol:
                case JailorState.Investigating:
                    if (Time.time >= _nextSpottedVoiceTime)
                        Say(JailorVoice.Spotted);
                    EnterChase();
                    desiredHorizontal = TryGrabOrChase();
                    break;
                case JailorState.Chase:
                    desiredHorizontal = TryGrabOrChase();
                    break;
                case JailorState.Grabbing:
                    desiredHorizontal = UpdateGrabbing();
                    break;
                case JailorState.Carrying:
                    desiredHorizontal = UpdateCarrying();
                    break;
            }
        }
        else
        {
            if (_hasInvestigationPoint)
            {
                EnterInvestigating();
                desiredHorizontal = UpdateInvestigating();
            }
            else
            {
                EnterPatrol();
                desiredHorizontal = UpdatePatrol();
            }
        }

        bool handlingOffMeshJump = TryHandleOffMeshJump(ref desiredHorizontal);
        if (!handlingOffMeshJump)
            ApplyMovement(RunOutOfJump(desiredHorizontal));

        if (_state != JailorState.Patrol && _state != JailorState.Investigating)
            _nextSpottedVoiceTime = Time.time + spottedVoiceCooldown;
        UpdateOccasionalVoice();
        HandleJailorFootsteps();
        UpdateAnimatorParameters();
    }

    void HandleJailorFootsteps()
    {
        if (footstepAudioSource == null || characterController == null || animator == null)
            return;
        // Grabbing is not excluded: his legs keep running through the reach while he closes on the target
        // (the reach is upper-body only), and he stands still once the player is in his hand.
        if (_state == JailorState.Idle
            || (_state == JailorState.JailDelivery && _jailDeliveryPhase != JailDeliveryPhase.ExitingCell))
        {
            _hasFootstepAnimSample = false;
            return;
        }
        if (!characterController.isGrounded || _isTraversingOffMeshJump)
        {
            _hasFootstepAnimSample = false;
            return;
        }

        float horizontalSpeed = new Vector3(_horizontalVelocity.x, 0f, _horizontalVelocity.z).magnitude;
        if (horizontalSpeed < Mathf.Max(0.01f, jailorMinFootstepMoveSpeed))
        {
            _hasFootstepAnimSample = false;
            return;
        }

        AnimatorStateInfo stateInfo = animator.GetCurrentAnimatorStateInfo(0);
        int stateHash = stateInfo.shortNameHash;
        float normalizedTime = stateInfo.normalizedTime;
        if (stateHash == _jumpStateHash || stateHash == _carryJumpStateHash)
        {
            // The touchdown has been heard, and the stride times below belong to other clips.
            _hasFootstepAnimSample = false;
            return;
        }

        if (!_hasFootstepAnimSample || stateHash != _lastFootstepAnimStateHash)
        {
            _lastFootstepAnimStateHash = stateHash;
            _lastFootstepAnimNormalizedTime = normalizedTime;
            _hasFootstepAnimSample = true;
            return;
        }

        bool shouldPlay = false;
        foreach (float phase in ResolveStepPhases(stateHash))
            shouldPlay |= DidCrossFootstepPhase(_lastFootstepAnimNormalizedTime, normalizedTime, phase);

        _lastFootstepAnimStateHash = stateHash;
        _lastFootstepAnimNormalizedTime = normalizedTime;
        if (shouldPlay)
            NotifyFootstepSfx(horizontalSpeed > patrolSpeed + 0.5f ? JailorStep.Run : JailorStep.Walk);
    }

    /// <summary>Foot-down times of the clip that is actually playing.</summary>
    float[] ResolveStepPhases(int stateHash)
    {
        if (stateHash == _staggerStateHash)
            return staggerStepPhases;
        if (stateHash == _carryRunStateHash)
            return carryRunStepPhases;
        return RunShare > 0.5f ? runStepPhases : walkStepPhases;
    }

    /// <summary>How much of the chase clip the move state shows right now, 0 = pure patrol.</summary>
    float RunShare => Mathf.InverseLerp(moveBlendSpeeds.x, moveBlendSpeeds.y, _smoothedAnimSpeed);

    /// <summary>Ground speed of the blended patrol and chase clips. Unity blends both their strides and their lengths.</summary>
    float MoveClipSpeed()
    {
        return MoveLoopMeters() / Mathf.Max(0.1f, Mathf.Lerp(moveClipSeconds.x, moveClipSeconds.y, RunShare));
    }

    float MoveLoopMeters()
    {
        return Mathf.Lerp(walkClipSpeed * moveClipSeconds.x, runClipSpeed * moveClipSeconds.y, RunShare);
    }

    static bool DidCrossFootstepPhase(float previousNormalizedTime, float currentNormalizedTime, float phase)
    {
        float p = Mathf.Repeat(phase, 1f);
        float prev = Mathf.Repeat(previousNormalizedTime, 1f);
        float curr = Mathf.Repeat(currentNormalizedTime, 1f);

        if (Mathf.Abs(currentNormalizedTime - previousNormalizedTime) > 1f)
            return true;

        if (curr >= prev)
            return p > prev && p <= curr;

        return p > prev || p <= curr;
    }

    /// <summary>How hard a foot comes down. Sent over the network as a byte.</summary>
    public enum JailorStep : byte { Walk, Run, Landing }

    /// <summary>What he has to say. There is one voice: a new line ends the one before it.</summary>
    public enum JailorVoice : byte { Idle, Spotted, Caught, Hurt, Chase }

    bool IsPlayingForObservers()
    {
        NetworkManager nm = NetworkManager.Singleton;
        return _networkJailorAvatar != null
            && nm != null
            && nm.IsListening
            && _networkObject != null
            && _networkObject.IsSpawned;
    }

    void NotifyFootstepSfx(JailorStep step)
    {
        if (IsPlayingForObservers())
            _networkJailorAvatar.PlayFootstepSfxForObservers((byte)step);
        else
            PlayFootstepSfxLocal((byte)step);
    }

    public void PlayFootstepSfxLocal(byte step)
    {
        if (footstepAudioSource == null)
            return;

        AudioClip clip = step == (byte)JailorStep.Landing ? landingClip : null;
        float volume = clip != null ? landingVolume : step == (byte)JailorStep.Walk ? walkStepVolume : runStepVolume;
        if (clip == null)
        {
            if (footstepClips == null || footstepClips.Length == 0)
                return;
            _lastFootstepClip = AnyButLast(_lastFootstepClip, footstepClips.Length);
            clip = footstepClips[_lastFootstepClip];
            if (clip == null)
                return;
        }

        footstepAudioSource.PlayOneShot(clip, Mathf.Clamp01(volume));
    }

    static int AnyButLast(int last, int count)
    {
        return last < 0 || count < 2 ? Random.Range(0, count) : (last + Random.Range(1, count)) % count;
    }

    AudioClip[] VoiceClips(JailorVoice line)
    {
        switch (line)
        {
            case JailorVoice.Spotted: return spottedVoiceClips;
            case JailorVoice.Caught: return caughtVoiceClips;
            case JailorVoice.Hurt: return hurtVoiceClips;
            case JailorVoice.Chase: return chaseVoiceClips;
            default: return idleVoiceClips;
        }
    }

    /// <summary>Server: everyone hears the same line.</summary>
    void Say(JailorVoice line)
    {
        AudioClip[] clips = VoiceClips(line);
        if (clips == null || clips.Length == 0)
            return;

        int clip = AnyButLast(_lastVoiceClips[(int)line], clips.Length);
        _lastVoiceClips[(int)line] = clip;
        float seconds = clips[clip] != null ? clips[clip].length : 0f;
        _nextIdleVoiceTime = Time.time + seconds + Random.Range(idleVoicePause.x, Mathf.Max(idleVoicePause.x, idleVoicePause.y));
        _nextChaseVoiceTime = Time.time + seconds + Random.Range(chaseVoicePause.x, Mathf.Max(chaseVoicePause.x, chaseVoicePause.y));
        if (IsPlayingForObservers())
            _networkJailorAvatar.PlayVoiceSfxForObservers((byte)line, (byte)clip);
        else
            PlayVoiceSfxLocal((byte)line, (byte)clip);
    }

    public void PlayVoiceSfxLocal(byte line, byte clip)
    {
        AudioClip[] clips = VoiceClips((JailorVoice)line);
        if (voiceAudioSource == null || clips == null || clip >= clips.Length || clips[clip] == null)
            return;

        if (_voiceRoutine != null)
            StopCoroutine(_voiceRoutine);
        _voiceRoutine = StartCoroutine(Speak(clips[clip], VoiceVolume((JailorVoice)line)));
    }

    float VoiceVolume(JailorVoice line)
    {
        switch (line)
        {
            case JailorVoice.Idle: return idleVoiceVolume;
            case JailorVoice.Caught: return caughtVoiceVolume;
            case JailorVoice.Chase: return chaseVoiceVolume;
            default: return voiceVolume;
        }
    }

    /// <summary>Lets go of an unfinished line quickly rather than chopping it, which clicks. Runs on clients too, where this component is disabled.</summary>
    IEnumerator Speak(AudioClip clip, float volume)
    {
        const float fadeSeconds = 0.12f;
        float from = voiceAudioSource.volume;
        for (float t = 0f; voiceAudioSource.isPlaying && t < fadeSeconds; t += Time.deltaTime)
        {
            voiceAudioSource.volume = from * (1f - t / fadeSeconds);
            yield return null;
        }

        voiceAudioSource.Stop();
        voiceAudioSource.clip = clip;
        voiceAudioSource.volume = volume;
        voiceAudioSource.Play();
        _voiceRoutine = null;
    }

    /// <summary>Now and then a growl, more often in a chase. Quiet while he grabs and carries, and for a while after.</summary>
    void UpdateOccasionalVoice()
    {
        if (_networkObject == null)
            return; // the one walking about behind the menu

        bool searching = (_state == JailorState.Patrol || _state == JailorState.Investigating)
            && Time.time >= _nextSpottedVoiceTime;
        if (_nextIdleVoiceTime < 0f || !searching)
            _nextIdleVoiceTime = Mathf.Max(_nextIdleVoiceTime, Time.time + idleVoicePause.x * 0.5f);
        else if (Time.time >= _nextIdleVoiceTime)
            Say(JailorVoice.Idle);

        if (_state != JailorState.Chase)
            _nextChaseVoiceTime = Mathf.Max(_nextChaseVoiceTime, Time.time + chaseVoicePause.x * 0.5f);
        else if (Time.time >= _nextChaseVoiceTime)
            Say(JailorVoice.Chase);
    }

    /// <summary>Clears scripted NavMesh link traversal (e.g. after an external warp from <see cref="PitKillZone"/>).</summary>
    public void AbortOffMeshJumpIfActive()
    {
        if (!_isTraversingOffMeshJump)
            return;

        _isTraversingOffMeshJump = false;

        if (navMeshAgent == null || !navMeshAgent.enabled)
            return;

        navMeshAgent.isStopped = false;
        if (navMeshAgent.isOnOffMeshLink)
            navMeshAgent.CompleteOffMeshLink();
    }

    /// <summary>Moves the CharacterController root and syncs <see cref="NavMeshAgent"/> without imposing pit jump cooldowns.</summary>
    void WarpTransformToNavMeshPoint(Vector3 safeWorldPosition)
    {
        bool ccWasEnabled = characterController != null && characterController.enabled;
        if (characterController != null)
            characterController.enabled = false;

        transform.position = safeWorldPosition;

        if (navMeshAgent != null && navMeshAgent.enabled)
        {
            if (navMeshAgent.isOnNavMesh)
                navMeshAgent.Warp(safeWorldPosition);
            navMeshAgent.isStopped = false;
            ClearAgentPath();
            navMeshAgent.nextPosition = transform.position;
            if (navMeshAgent.isOnOffMeshLink)
                navMeshAgent.CompleteOffMeshLink();
        }

        if (characterController != null && ccWasEnabled)
            characterController.enabled = true;

        _verticalVelocity.y = 0f;
    }

    /// <summary>
    /// Server-only rescue: aligns CC + agent after a pit warp so off-mesh jump scripted motion cannot re-trigger in the trap.
    /// </summary>
    public void NotifyRescuedFromPitWarp(Vector3 safeWorldPosition)
    {
        AbortOffMeshJumpIfActive();

        WarpTransformToNavMeshPoint(safeWorldPosition);

        _nextOffMeshJumpAllowedTime = Time.time + Mathf.Max(0.85f, offMeshJumpCooldown * 6f);
    }

    bool ShouldDetectPropStuck()
    {
        if (_isTraversingOffMeshJump)
            return false;
        if (_state == JailorState.Grabbing || _state == JailorState.JailDelivery)
            return false;
        // Recovery disables the CharacterController and hard-writes the root metres along the path, which at a shut
        // or still-swinging leaf means straight through it with a prisoner in his arms. An open, settled leaf has
        // nothing to phase through, and his capsule snagging on the jamb on the way in needs the warp to come free —
        // carrying has no timeout, so suppressing it there is an unbounded grind with the prisoner immobilised.
        if (_state == JailorState.Carrying && !IsJailCellDoorOpenAndIdle() && IsNearJailCellDoor())
            return false;
        if (IsNearLockedClosedJailDoor())
            return false;
        return true;
    }

    bool IsNearLockedClosedJailDoor()
    {
        if (jailCellDoor == null || !jailCellDoor.IsJailCellStyleEntry || !jailCellDoor.IsLocked || jailCellDoor.IsOpen)
            return false;

        return IsNearJailCellDoor();
    }

    /// <summary>Resolved cell door standing open with its leaf at rest — nothing a recovery warp could pass through.</summary>
    bool IsJailCellDoorOpenAndIdle() => jailCellDoor != null && jailCellDoor.JailorDoorIsOpenAndIdle();

    /// <summary>Within the prop-stuck nudge radius of the resolved cell door (live transform, whatever its state).</summary>
    bool IsNearJailCellDoor()
    {
        if (jailCellDoor == null || !jailCellDoor.IsJailCellStyleEntry)
            return false;

        Vector3 door = jailCellDoor.transform.position;
        door.y = transform.position.y;
        float guardRadius = Mathf.Max(2.25f, propStuckNudgeMaxRadius + 0.75f);
        return (transform.position - door).sqrMagnitude <= guardRadius * guardRadius;
    }

    bool TryRecoverFromPropStuck()
    {
        if (navMeshAgent == null || !navMeshAgent.enabled || !navMeshAgent.isOnNavMesh)
            return false;

        Vector3 origin = transform.position;
        float navRadius = Mathf.Max(0.5f, propStuckNavSampleRadius);
        int attempts = Mathf.Max(3, propStuckSampleAttempts);

        Vector3 hintFlat = Vector3.zero;
        if (navMeshAgent.hasPath
            && navMeshAgent.path != null
            && navMeshAgent.path.corners != null
            && navMeshAgent.path.corners.Length >= 2)
        {
            hintFlat = navMeshAgent.path.corners[1] - origin;
            hintFlat.y = 0f;
            if (hintFlat.sqrMagnitude > 0.04f)
                hintFlat.Normalize();
            else
                hintFlat = Vector3.zero;
        }

        if (hintFlat.sqrMagnitude < 0.01f)
        {
            Vector3 dv = navMeshAgent.desiredVelocity;
            dv.y = 0f;
            if (dv.sqrMagnitude > 0.04f)
                hintFlat = dv.normalized;
        }

        float rMin = Mathf.Min(propStuckNudgeMinRadius, propStuckNudgeMaxRadius);
        float rMax = Mathf.Max(propStuckNudgeMinRadius, propStuckNudgeMaxRadius);

        for (int attempt = 0; attempt < attempts; attempt++)
        {
            Vector3 offset;
            if (attempt == 0 && hintFlat.sqrMagnitude > 0.01f)
                offset = hintFlat * Random.Range(rMin, rMax);
            else
            {
                float ang = Random.Range(0f, Mathf.PI * 2f);
                float rad = Random.Range(rMin, rMax);
                offset = new Vector3(Mathf.Cos(ang) * rad, 0f, Mathf.Sin(ang) * rad);
            }

            Vector3 samplePoint = origin + offset;
            if (!NavMesh.SamplePosition(samplePoint, out NavMeshHit hit, navRadius, NavMesh.AllAreas))
                continue;

            Vector3 deltaFlat = hit.position - origin;
            deltaFlat.y = 0f;
            if (deltaFlat.sqrMagnitude < 0.007f)
                continue;

            WarpTransformToNavMeshPoint(hit.position);
            _nextDestinationRefreshTime = 0f;
            _nextPatrolDestinationRefreshTime = 0f;
            _patrolStuckAccumulatedTime = 0f;
            return true;
        }

        ClearAgentPath();
        _nextDestinationRefreshTime = 0f;
        _nextPatrolDestinationRefreshTime = 0f;
        _patrolStuckAccumulatedTime = 0f;
        return true;
    }

    /// <summary>In a state that takes him along a path, which is when he may jump pits.</summary>
    bool IsTravelling => _state == JailorState.Chase
        || _state == JailorState.Carrying
        || _state == JailorState.Patrol
        || _state == JailorState.Investigating
        || (_state == JailorState.JailDelivery && _jailDeliveryPhase == JailDeliveryPhase.ExitingCell);

    bool TryHandleOffMeshJump(ref Vector3 desiredHorizontal)
    {
        if (navMeshAgent == null || !navMeshAgent.enabled || !navMeshAgent.isOnNavMesh)
            return false;

        // Continue an in-flight jump regardless of state — abandoning it mid-air strands
        // _isTraversingOffMeshJump=true, which suppresses both pit recovery watchdogs.
        if (_isTraversingOffMeshJump)
        {
            desiredHorizontal = UpdateOffMeshJumpTraversal();
            return true;
        }

        if (!IsTravelling)
        {
            LeaveJumpLink();
            return false;
        }

        if (!navMeshAgent.isOnOffMeshLink)
            return false;

        if (Time.time < _nextOffMeshJumpAllowedTime)
        {
            // Parked on a pit link while the jump is cooling down (e.g. the post-rescue block from
            // NotifyRescuedFromPitWarp). Hold at the rim instead of walking on agent steering —
            // that walk-off is the fall→rescue→fall loop.
            desiredHorizontal = Vector3.zero;
            return false;
        }

        OffMeshLinkData linkData = navMeshAgent.currentOffMeshLinkData;
        if (!DoesRouteStillCross(linkData))
        {
            // His prey has doubled back, or something behind him has caught his attention.
            LeaveJumpLink();
            _nextDestinationRefreshTime = 0f;
            _nextPatrolDestinationRefreshTime = 0f;
            return false;
        }

        if (IsRunningUpToJump(linkData, out Vector3 runUp))
        {
            desiredHorizontal = runUp;
            return false;
        }

        Vector3 start = transform.position;
        Vector3 end = FindJumpLanding(start, linkData);
        if ((end - start).sqrMagnitude <= 0.0004f)
        {
            navMeshAgent.CompleteOffMeshLink();
            return false;
        }

        BeginOffMeshJump(start, end);
        desiredHorizontal = UpdateOffMeshJumpTraversal();
        return true;
    }

    /// <summary>
    /// The agent counts as on the link from a good two of its radii away. Leaping there would look like a jump over nothing:
    /// he runs on to the edge first, breaking into a run if he was only walking, and leaps when his left foot comes down.
    /// </summary>
    bool IsRunningUpToJump(OffMeshLinkData linkData, out Vector3 velocity)
    {
        velocity = Vector3.zero;
        // Counted anew whenever he comes back to it, for example after a flash on the way to the edge.
        _jumpRunUpSeconds = Time.frameCount == _jumpRunUpFrame + 1 ? _jumpRunUpSeconds + Time.deltaTime : 0f;
        _jumpRunUpFrame = Time.frameCount;
        if (_jumpRunUpSeconds >= JumpRunUpMaxSeconds)
            return false; // something holds him up; leap from here

        float distance = DistanceToTakeOff(linkData, out Vector3 across);
        float speed = new Vector2(_horizontalVelocity.x, _horizontalVelocity.z).magnitude;
        speed = Mathf.MoveTowards(speed, jumpLandingSpeed, navMeshAgent.acceleration * Time.deltaTime);
        speed = Mathf.Max(speed, _intendedMoveSpeed);
        float step = speed * Time.deltaTime;
        Vector3 facing = transform.forward;
        facing.y = 0f;
        float turn = Vector3.Angle(facing, across);
        if (turn > 90f || (turn > JumpMaxTurnInTheAir && distance <= JumpTakeOffLatest + step))
        {
            velocity = across * 0.4f; // just enough to turn him round
            return true;
        }

        if (TryGetRunPhase(out float phase, out Vector2 takeOff, out float loopMeters))
        {
            if (distance <= JumpTakeOffLatest + step)
                return false;
            // From one frame before the foot comes down (the clip starts a frame late) until well before it leaves again.
            float past = Mathf.Min(Mathf.Repeat(phase - takeOff.x, 1f), Mathf.Repeat(phase - takeOff.y, 1f)) * loopMeters;
            float ahead = Mathf.Min(Mathf.Repeat(takeOff.x - phase, 1f), Mathf.Repeat(takeOff.y - phase, 1f)) * loopMeters;
            if (distance <= JumpTakeOffEarliest && (ahead <= step || past <= 0.12f))
                return false;
        }
        else if (distance <= Mathf.Max(0.1f, step))
            return false;

        Vector3 toEdge = linkData.startPos + across * 0.6f - transform.position;
        toEdge.y = 0f;
        velocity = toEdge.normalized * speed;
        return true;
    }

    /// <summary>
    /// The agent stays on a link even when its destination moves back to this side, and he would leap away from it.
    /// Between two checks, and when no route can be found, the answer is yes.
    /// </summary>
    bool DoesRouteStillCross(OffMeshLinkData linkData)
    {
        if (Time.time < _nextJumpRouteCheckTime)
            return true;
        _nextJumpRouteCheckTime = Time.time + 0.1f;

        _jumpRoute ??= new NavMeshPath();
        var filter = new NavMeshQueryFilter { agentTypeID = navMeshAgent.agentTypeID, areaMask = navMeshAgent.areaMask };
        if (!NavMesh.CalculatePath(transform.position, navMeshAgent.destination, filter, _jumpRoute)
            || _jumpRoute.status == NavMeshPathStatus.PathInvalid)
            return true;

        foreach (Vector3 corner in _jumpRoute.corners)
        {
            Vector3 offset = corner - linkData.endPos;
            offset.y = 0f;
            if (offset.sqrMagnitude < 0.75f * 0.75f)
                return true;
        }

        return false;
    }

    /// <summary>Meters still to go to the start of the link, measured in the direction of the jump.</summary>
    float DistanceToTakeOff(OffMeshLinkData linkData, out Vector3 across)
    {
        across = linkData.endPos - linkData.startPos;
        across.y = 0f;
        across.Normalize();
        return Vector3.Dot(linkData.startPos - transform.position, across);
    }

    /// <summary>Where he is in his running loop, and how far one loop carries him. False while he is not on his feet.</summary>
    bool TryGetRunPhase(out float phase, out Vector2 takeOffPhases, out float loopMeters)
    {
        phase = 0f;
        takeOffPhases = moveTakeOffPhases;
        loopMeters = 0f;
        if (animator == null || !animator.isActiveAndEnabled)
            return false;

        AnimatorStateInfo state = animator.IsInTransition(0)
            ? animator.GetNextAnimatorStateInfo(0)
            : animator.GetCurrentAnimatorStateInfo(0);
        phase = Mathf.Repeat(state.normalizedTime, 1f);
        if (state.shortNameHash == _moveStateHash)
        {
            loopMeters = MoveLoopMeters();
            return true;
        }

        if (state.shortNameHash != _carryRunStateHash)
            return false;
        takeOffPhases = carryRunTakeOffPhases;
        loopMeters = carryClipSpeed * carryClipSeconds;
        return true;
    }

    /// <summary>
    /// Every leap starts from the left foot. With a pit straight ahead his steps get a little quicker or slower, so that
    /// this foot is the one that comes down where he can take off. 1 = no change.
    /// </summary>
    float StrideRateTowardsPit()
    {
        if (!IsTravelling || _isTraversingOffMeshJump || navMeshAgent == null || !navMeshAgent.enabled || !navMeshAgent.isOnNavMesh)
            return 1f;

        bool onLink = navMeshAgent.isOnOffMeshLink;
        OffMeshLinkData linkData = onLink ? navMeshAgent.currentOffMeshLinkData : navMeshAgent.nextOffMeshLinkData;
        if (!linkData.valid)
            return 1f;

        float distance = DistanceToTakeOff(linkData, out Vector3 across);
        Vector3 toEdge = linkData.startPos - transform.position;
        toEdge.y = 0f;
        if (!onLink && (distance <= 0f || distance > JumpStrideMatchDistance || Vector3.Angle(toEdge, across) > 20f))
            return 1f;
        if (!TryGetRunPhase(out float phase, out Vector2 takeOff, out float loopMeters))
            return 1f;

        float best = 1f;
        float bestChange = float.MaxValue;
        for (int i = 0; i < 6; i++)
        {
            float meters = (Mathf.Repeat((i % 2 == 0 ? takeOff.x : takeOff.y) - phase, 1f) + i / 2) * loopMeters;
            float available = Mathf.Clamp(meters, distance - JumpTakeOffEarliest + 0.15f, distance - JumpTakeOffLatest - 0.1f);
            if (meters <= 0.01f || available <= 0.01f)
                continue;
            float change = Mathf.Abs(Mathf.Log(meters / available));
            if (change >= bestChange)
                continue;
            bestChange = change;
            best = meters / available;
        }

        return Mathf.Clamp(best, 0.75f, 1.3f);
    }

    /// <summary>
    /// Clearing the path of an agent that is on a link puts it down at the far end, across the pit, while his body is still
    /// on this side: from there it steers him straight into the hole. So he always leaves the link first.
    /// </summary>
    void ClearAgentPath()
    {
        LeaveJumpLink();
        navMeshAgent.ResetPath();
    }

    /// <summary>
    /// Whatever stops him on the way to the edge (a grab, a flash) takes him off the link as well. The agent would stay on
    /// it otherwise, and he would leap later on from wherever he is by then.
    /// </summary>
    void LeaveJumpLink()
    {
        if (!_isTraversingOffMeshJump
            && navMeshAgent != null
            && navMeshAgent.enabled
            && navMeshAgent.isOnNavMesh
            && navMeshAgent.isOnOffMeshLink)
            navMeshAgent.Warp(transform.position);
    }

    /// <summary>
    /// On the floor behind the link's end (the end itself lies below it). Every leap is equally long where there is room:
    /// the earlier he takes off, the closer to the edge he lands.
    /// </summary>
    Vector3 FindJumpLanding(Vector3 start, OffMeshLinkData linkData)
    {
        Vector3 end = linkData.endPos;
        if (!NavMesh.SamplePosition(end, out NavMeshHit floor, 2f, NavMesh.AllAreas))
            return end;

        end = floor.position;
        Vector3 across = linkData.endPos - linkData.startPos;
        across.y = 0f;
        across.Normalize();
        float clipSpan = offMeshJumpReferenceSpan * jumpClipLandingSeconds / Mathf.Max(0.1f, offMeshJumpDuration);
        float room = Mathf.Clamp(clipSpan - Vector3.Dot(end - start, across), 0f, offMeshJumpLandingRoom);
        if (_state == JailorState.Chase && _target != null)
            room = Mathf.Min(room, Vector3.Dot(_target.position - end, across) - 1.2f); // in front of his prey, not on top of it
        if (room <= 0.05f)
            return end;

        if (NavMesh.Raycast(end, end + across * (room + 0.3f), out NavMeshHit wall, NavMesh.AllAreas))
            room = Mathf.Min(room, wall.distance - 0.3f);
        return room > 0.05f && NavMesh.SamplePosition(end + across * room, out floor, 0.5f, NavMesh.AllAreas)
            ? floor.position
            : end;
    }

    void BeginOffMeshJump(Vector3 start, Vector3 end)
    {
        _isTraversingOffMeshJump = true;
        _offMeshJumpStart = start;
        _offMeshJumpEnd = end;
        // One frame of the flight is already due: starting at zero would hold him still at the edge for a frame.
        _offMeshJumpStartedTime = Time.time - Mathf.Min(Time.deltaTime, 0.05f);
        _jumpLandingRunUntil = 0f;
        _verticalVelocity.y = 0f;

        Vector3 horizontal = end - start;
        horizontal.y = 0f;
        float spanMeters = horizontal.magnitude;
        float refSpan = Mathf.Max(0.25f, offMeshJumpReferenceSpan);
        _offMeshJumpActiveDuration = Mathf.Clamp(
            offMeshJumpDuration * (spanMeters / refSpan),
            offMeshJumpMinDuration,
            offMeshJumpMaxDuration);
        float arcScale = Mathf.Clamp(spanMeters / refSpan, 1f, offMeshJumpMaxArcScale);
        _offMeshJumpActiveArcHeight = offMeshJumpArcHeight * arcScale;
        _offMeshJumpActiveLandingSnap =
            offMeshJumpLandingSnapDistance + spanMeters * offMeshJumpLandingSnapSpanFraction;

        if (navMeshAgent != null && navMeshAgent.enabled && navMeshAgent.isOnNavMesh)
            navMeshAgent.isStopped = true;

        TriggerJumpAnimation();
    }

    void TriggerJumpAnimation()
    {
        if (!_hasJumpTriggerParameter || animator == null)
            return;

        SetReplicatedAnimatorTrigger(jumpTriggerParameter);
    }

    Vector3 UpdateOffMeshJumpTraversal()
    {
        if (!_isTraversingOffMeshJump || characterController == null)
            return Vector3.zero;

        float duration = Mathf.Max(0.1f, _offMeshJumpActiveDuration);
        float elapsed = Mathf.Max(0f, Time.time - _offMeshJumpStartedTime);
        float t = Mathf.Clamp01(elapsed / duration);

        Vector3 target = Vector3.Lerp(_offMeshJumpStart, _offMeshJumpEnd, t);
        // The jump clip has the push-off and the landing in it and counts on exactly this curve (arc() in clips_loco.py).
        float lift = Mathf.Sin(t * Mathf.PI);
        target.y += lift * lift * Mathf.Max(0f, _offMeshJumpActiveArcHeight);

        Vector3 delta = target - transform.position;
        characterController.Move(delta);

        if (navMeshAgent != null && navMeshAgent.enabled)
            navMeshAgent.nextPosition = transform.position;

        bool reachedByTime = t >= 1f;
        bool reachedByDistance = Vector3.Distance(transform.position, _offMeshJumpEnd)
            <= Mathf.Max(0.05f, _offMeshJumpActiveLandingSnap);
        if (reachedByTime || reachedByDistance)
            CompleteOffMeshJumpTraversal();

        Vector3 horizontal = _offMeshJumpEnd - _offMeshJumpStart;
        horizontal.y = 0f;
        if (horizontal.sqrMagnitude <= 0.0001f)
            return Vector3.zero;

        transform.rotation = Quaternion.RotateTowards(
            transform.rotation,
            Quaternion.LookRotation(horizontal),
            rotationSpeed * Time.deltaTime);

        float horizontalSpeed = horizontal.magnitude / duration;
        return horizontal.normalized * horizontalSpeed;
    }

    void CompleteOffMeshJumpTraversal()
    {
        if (!_isTraversingOffMeshJump)
            return;

        _isTraversingOffMeshJump = false;

        Vector3 finalPosition = _offMeshJumpEnd;
        if (NavMesh.SamplePosition(_offMeshJumpEnd, out NavMeshHit hit, Mathf.Max(0.5f, _offMeshJumpActiveLandingSnap), NavMesh.AllAreas))
            finalPosition = hit.position;

        transform.position = finalPosition;
        if (navMeshAgent != null && navMeshAgent.enabled && navMeshAgent.isOnNavMesh)
        {
            Vector3 destination = navMeshAgent.destination;
            navMeshAgent.Warp(finalPosition);
            if (navMeshAgent.isOnOffMeshLink)
                navMeshAgent.CompleteOffMeshLink();
            navMeshAgent.isStopped = false;
            // The warp has thrown away the path. To a search, having none means having arrived.
            if (IsTravelling)
                navMeshAgent.SetDestination(destination);
        }

        _nextDestinationRefreshTime = 0f;
        _nextPatrolDestinationRefreshTime = 0f;
        _jumpLandingDirection = _offMeshJumpEnd - _offMeshJumpStart;
        _jumpLandingDirection.y = 0f;
        _jumpLandingDirection.Normalize();
        _jumpLandingRunUntil = Time.time + jumpLandingRunSeconds;
        NotifyFootstepSfx(JailorStep.Landing);

        _nextOffMeshJumpAllowedTime = Time.time + Mathf.Max(0f, offMeshJumpCooldown);
    }

    /// <summary>
    /// He comes down running. The agent starts again from a standstill behind a pit, and going by it alone he would stop
    /// dead on the edge in the middle of a stride: for a moment he keeps the landing speed and eases into the agent's.
    /// </summary>
    Vector3 RunOutOfJump(Vector3 desiredHorizontal)
    {
        if (Time.time >= _jumpLandingRunUntil + jumpLandingEaseSeconds)
            return desiredHorizontal;

        if (!IsTravelling || navMeshAgent == null || !navMeshAgent.enabled || !navMeshAgent.isOnNavMesh)
        {
            _jumpLandingRunUntil = 0f;
            return desiredHorizontal;
        }

        float sinceLanding = Time.time - _jumpLandingRunUntil + jumpLandingRunSeconds;
        if (navMeshAgent.isOnOffMeshLink)
        {
            // On to the next pit, or back over this one.
            Vector3 slide = _jumpLandingDirection * Mathf.Lerp(jumpLandingSpeed, 0f, sinceLanding / JumpLandingBrakeSeconds);
            if (sinceLanding < JumpLandingBrakeSeconds
                && Vector3.Dot(desiredHorizontal, _jumpLandingDirection) <= 0f
                && !NavMesh.Raycast(transform.position, transform.position + slide * Time.deltaTime + _jumpLandingDirection * 0.3f, out _, NavMesh.AllAreas))
                return slide;
            if (sinceLanding >= JumpLandingBrakeSeconds)
                _jumpLandingRunUntil = 0f;
            return desiredHorizontal;
        }

        Vector3 flat = desiredHorizontal;
        flat.y = 0f;
        float progress = (Time.time - _jumpLandingRunUntil) / Mathf.Max(0.05f, jumpLandingEaseSeconds);
        float speed = Mathf.Lerp(jumpLandingSpeed, flat.magnitude, Mathf.SmoothStep(0f, 1f, progress));
        // Straight on while the landing foot is on the floor, then into the bend: turning at once would twist him on it.
        float turn = flat.sqrMagnitude > 0.01f ? Vector3.SignedAngle(_jumpLandingDirection, flat, Vector3.up) : 0f;
        float maxTurn = JumpLandingTurnSpeed * Mathf.Max(0f, sinceLanding - JumpLandingFootSeconds);
        Vector3 direction = Quaternion.AngleAxis(Mathf.Clamp(turn, -maxTurn, maxTurn), Vector3.up) * _jumpLandingDirection;

        // Never over the next edge or into a wall on momentum alone.
        if (speed > flat.magnitude
            && navMeshAgent.Raycast(transform.position + direction * (speed * Time.deltaTime + 0.3f), out _))
            return desiredHorizontal;

        return direction * speed;
    }

    Vector3 TryGrabOrChase()
    {
        if (_target == null || _targetHealth == null)
            return Vector3.zero;

        if (_state == JailorState.Chase && ShouldStartGrab())
        {
            EnterGrabbing();
            return Vector3.zero;
        }

        return UpdateChase();
    }

    void EnterPatrol()
    {
        if (_state != JailorState.Patrol)
            _state = JailorState.Patrol;

        _intendedMoveSpeed = patrolSpeed;
        if (!TrySnapToNavMesh())
            return;

        if (navMeshAgent == null || !navMeshAgent.isOnNavMesh)
            return;

        navMeshAgent.isStopped = false;
        navMeshAgent.speed = patrolSpeed;
        navMeshAgent.stoppingDistance = Mathf.Max(0.2f, patrolArrivalDistance * 0.8f);

        if (!_hasPatrolDestination)
            TrySetNextPatrolDestination();
    }

    Vector3 UpdatePatrol()
    {
        _intendedMoveSpeed = patrolSpeed;
        if (!TrySnapToNavMesh() || navMeshAgent == null || !navMeshAgent.isOnNavMesh)
            return Vector3.zero;

        navMeshAgent.isStopped = false;
        navMeshAgent.speed = patrolSpeed;
        navMeshAgent.stoppingDistance = Mathf.Max(0.2f, patrolArrivalDistance * 0.8f);

        if (!_hasPatrolDestination)
        {
            TrySetNextPatrolDestination();
            return Vector3.zero;
        }

        bool shouldRefreshDestination = Time.time >= _nextPatrolDestinationRefreshTime;
        if (shouldRefreshDestination)
        {
            navMeshAgent.SetDestination(_patrolDestination);
            _nextPatrolDestinationRefreshTime = Time.time + Mathf.Max(0.1f, patrolDestinationRefreshInterval);
        }

        if (!navMeshAgent.pathPending)
        {
            if (!navMeshAgent.hasPath
                || navMeshAgent.pathStatus == NavMeshPathStatus.PathInvalid
                || navMeshAgent.pathStatus == NavMeshPathStatus.PathPartial)
            {
                if (Time.time >= _nextPatrolRepathAllowedTime)
                {
                    _nextPatrolRepathAllowedTime = Time.time + Mathf.Max(0.1f, patrolRepathCooldown);
                    TrySetNextPatrolDestination();
                }
                return Vector3.zero;
            }

            if (navMeshAgent.remainingDistance <= patrolArrivalDistance)
            {
                RememberPatrolDestination(_patrolDestination);
                _hasPatrolDestination = false;
                TrySetNextPatrolDestination();
            }
            else if (Time.time >= _nextPatrolProgressCheckTime)
            {
                float remainingDistance = navMeshAgent.remainingDistance;
                float speed = navMeshAgent.velocity.magnitude;
                float gainedDistance = _patrolPreviousRemainingDistance - remainingDistance;
                if (speed <= patrolStuckVelocityThreshold && gainedDistance < patrolMinProgressDistance)
                    _patrolStuckAccumulatedTime += Mathf.Max(0.05f, patrolProgressCheckInterval);
                else
                    _patrolStuckAccumulatedTime = 0f;

                _patrolPreviousRemainingDistance = remainingDistance;
                _nextPatrolProgressCheckTime = Time.time + Mathf.Max(0.05f, patrolProgressCheckInterval);

                if (_patrolStuckAccumulatedTime >= patrolStuckSeconds
                    && Time.time >= _nextPatrolRepathAllowedTime)
                {
                    _nextPatrolRepathAllowedTime = Time.time + Mathf.Max(0.1f, patrolRepathCooldown);
                    _patrolStuckAccumulatedTime = 0f;
                    TrySetNextPatrolDestination();
                }
            }
        }

        Vector3 desiredVelocity = navMeshAgent.velocity.sqrMagnitude > 0.0001f
            ? navMeshAgent.velocity
            : navMeshAgent.desiredVelocity;
        desiredVelocity.y = 0f;
        if (desiredVelocity.sqrMagnitude > patrolSpeed * patrolSpeed)
            desiredVelocity = desiredVelocity.normalized * patrolSpeed;

        return desiredVelocity;
    }

    bool TrySetNextPatrolDestination()
    {
        if (navMeshAgent == null || !navMeshAgent.enabled || !navMeshAgent.isOnNavMesh)
            return false;

        if (!TryPickPatrolDestination(out Vector3 destination))
            return false;

        if (!navMeshAgent.SetDestination(destination))
            return false;

        _patrolDestination = destination;
        _hasPatrolDestination = true;
        _nextPatrolDestinationRefreshTime = Time.time + Mathf.Max(0.1f, patrolDestinationRefreshInterval);
        _nextPatrolProgressCheckTime = Time.time + Mathf.Max(0.05f, patrolProgressCheckInterval);
        _patrolPreviousRemainingDistance = float.PositiveInfinity;
        _patrolStuckAccumulatedTime = 0f;
        return true;
    }

    bool TryPickPatrolDestination(out Vector3 destination)
    {
        destination = transform.position;
        Vector3 origin = transform.position;
        Vector3 flatForward = transform.forward;
        flatForward.y = 0f;
        if (flatForward.sqrMagnitude < 0.0001f)
            flatForward = Vector3.forward;
        else
            flatForward.Normalize();

        float minDistance = Mathf.Max(1f, patrolMinWaypointDistance);
        float maxDistance = Mathf.Max(minDistance + 1f, patrolMaxWaypointDistance);
        int attempts = Mathf.Max(4, patrolSampleAttempts);
        float sampleRadius = Mathf.Max(1.5f, maxDistance * 0.7f);

        Vector3 bestCandidate = Vector3.zero;
        float bestScore = float.MinValue;
        bool found = false;

        for (int i = 0; i < attempts; i++)
        {
            Vector2 random2 = Random.insideUnitCircle;
            Vector3 randomDir = new Vector3(random2.x, 0f, random2.y);
            if (randomDir.sqrMagnitude < 0.0001f)
                randomDir = flatForward;
            randomDir.Normalize();

            float forwardBias = Random.Range(0.35f, 0.8f);
            Vector3 biasedDir = (flatForward * forwardBias + randomDir * (1f - forwardBias)).normalized;
            float distance = Random.Range(minDistance, maxDistance);
            Vector3 rawCandidate = origin + biasedDir * distance;

            if (!NavMesh.SamplePosition(rawCandidate, out NavMeshHit hit, sampleRadius, NavMesh.AllAreas))
                continue;

            Vector3 flatTo = hit.position - origin;
            flatTo.y = 0f;
            float flatDistance = flatTo.magnitude;
            if (flatDistance < minDistance * 0.55f)
                continue;

            bool shouldAvoidRecent = i < attempts - 3;
            if (shouldAvoidRecent && IsNearRecentPatrolDestination(hit.position))
                continue;

            if (IsSealedJailInteriorDestination(hit.position))
                continue;

            if (!TryHasReasonablePatrolPath(hit.position))
                continue;

            float directionalScore = flatDistance > 0.01f
                ? Vector3.Dot(flatForward, flatTo / flatDistance)
                : 0f;
            float score = flatDistance + directionalScore * 2.5f;
            if (!found || score > bestScore)
            {
                found = true;
                bestScore = score;
                bestCandidate = hit.position;
            }
        }

        if (!found)
            return false;

        destination = bestCandidate;
        return true;
    }

    bool TryHasReasonablePatrolPath(Vector3 destination)
    {
        if (navMeshAgent == null || !navMeshAgent.enabled || !navMeshAgent.isOnNavMesh)
            return false;
        if (IsSealedJailInteriorDestination(destination))
            return false;
        EnsurePatrolPathScratch();

        if (!NavMesh.CalculatePath(transform.position, destination, NavMesh.AllAreas, _patrolPathScratch))
            return false;

        return _patrolPathScratch.status == NavMeshPathStatus.PathComplete
            && _patrolPathScratch.corners != null
            && _patrolPathScratch.corners.Length >= 2;
    }

    bool IsSealedJailInteriorDestination(Vector3 destination)
    {
        if (carryDestination == null)
            return false;

        TryResolveJailCellDoorFromDestination();
        if (jailCellDoor == null
            || !jailCellDoor.IsJailCellStyleEntry
            || !jailCellDoor.IsLocked
            || jailCellDoor.IsOpen)
            return false;

        Vector3 flatDestination = destination;
        flatDestination.y = 0f;
        Vector3 flatJailDrop = carryDestination.position;
        flatJailDrop.y = 0f;
        float radius = Mathf.Max(0.5f, sealedJailInteriorAvoidRadius);
        return (flatDestination - flatJailDrop).sqrMagnitude <= radius * radius;
    }

    bool IsNearRecentPatrolDestination(Vector3 candidate)
    {
        if (_recentPatrolDestinations.Count == 0)
            return false;

        float radiusSqr = patrolRecentDestinationRadius * patrolRecentDestinationRadius;
        foreach (Vector3 recent in _recentPatrolDestinations)
        {
            Vector3 delta = candidate - recent;
            delta.y = 0f;
            if (delta.sqrMagnitude <= radiusSqr)
                return true;
        }

        return false;
    }

    void RememberPatrolDestination(Vector3 destination)
    {
        int maxMemory = Mathf.Max(1, patrolRecentDestinationMemory);
        while (_recentPatrolDestinations.Count >= maxMemory)
            _recentPatrolDestinations.Dequeue();
        _recentPatrolDestinations.Enqueue(destination);
    }

    bool ShouldStartGrab()
    {
        if (Time.time < _suppressChaseUntil)
            return false;

        if (Time.time < _nextGrabAllowedTime)
            return false; // a wind-up just missed: chase back into reach before lunging again

        if (carryAttach == null)
            return false;

        if (_targetHealth != null && ShouldJailorIgnorePlayer(_targetHealth))
            return false;

        if (IsPlayerDowned(_targetHealth))
            return false;

        return IsTargetWithinGrabReach();
    }

    /// <summary>
    /// Range + vertical + forward-cone test against the target's CURRENT position. Checked when the grab starts
    /// and again when the hands close (<see cref="TryAttachCarriedPlayer"/>, with
    /// <see cref="grabAttachReachSlack"/> as <paramref name="extraReach"/>): the wind-up runs for
    /// <see cref="attachFallbackDelay"/> and a sprinting player can still outpace his lunge in that window, so the
    /// attach must not parent someone who has already broken away.
    /// </summary>
    bool IsTargetWithinGrabReach(float extraReach = 0f)
    {
        if (_target == null)
            return false;

        Vector3 to = _target.position - transform.position;
        if (Mathf.Abs(to.y) > Mathf.Max(0.1f, maxGrabVerticalDelta))
            return false;

        Vector3 horizontalToTarget = new Vector3(to.x, 0f, to.z);
        float horizontalDist = horizontalToTarget.magnitude;
        if (horizontalDist > grabRange + Mathf.Max(0f, grabHitRangePadding) + Mathf.Max(0f, extraReach))
            return false;

        // Forward cone only (matches Zombie swipe angle check vs committed facing).
        if (horizontalDist > 0.001f)
        {
            Vector3 flatFwd = new Vector3(transform.forward.x, 0f, transform.forward.z);
            if (flatFwd.sqrMagnitude < 0.0001f)
                return false;
            flatFwd.Normalize();

            float grabAngle = Vector3.Angle(flatFwd, horizontalToTarget / horizontalDist);
            if (grabAngle > grabHitHalfAngle)
                return false;
        }

        return true;
    }

    void EnterGrabbing()
    {
        if (IsBlinded)
            return; // blinded: he cannot find anyone to grab

        _state = JailorState.Grabbing;
        _grabAttachCompleted = false;
        _enteredCarrying = false;
        _grabbingStartedTime = Time.time;
        // The reach plays on the upper-body "Grab Reach" layer (legs keep running on the base layer while he
        // lunges); the held-arm override engages at carry.
        SetCarryingAnimatorBool(false);

        CharacterController targetController = _target.GetComponent<CharacterController>();
        _grabTargetRadius = targetController != null
            ? targetController.radius * Mathf.Max(Mathf.Abs(_target.lossyScale.x), Mathf.Abs(_target.lossyScale.z))
            : 0.3f;

        if (navMeshAgent != null && navMeshAgent.isOnNavMesh)
        {
            navMeshAgent.isStopped = true;
            ClearAgentPath();
        }

        // UpdateGrabbing turns him to the target from the next frame on; the hand only closes much later.
        if (_hasGrabTriggerParameter)
            SetReplicatedAnimatorTrigger(grabTriggerParameter);
    }

    Vector3 UpdateGrabbing()
    {
        // Only face the free-standing player before the attach. After TryAttachCarriedPlayer, the
        // target is a child of this jailor, so the vector to _target orbits as we rotate the root
        // and causes a one-frame/short spin. Grab animation can handle upper-body pose.
        if (!_grabAttachCompleted)
        {
            Vector3 to = _target.position - transform.position;
            to.y = 0f;
            if (to.sqrMagnitude > 0.0001f)
            {
                Quaternion targetRotation = Quaternion.LookRotation(to.normalized);
                transform.rotation = Quaternion.RotateTowards(
                    transform.rotation,
                    targetRotation,
                    rotationSpeed * Time.deltaTime);
            }
        }

        if (!_grabAttachCompleted && Time.time >= _grabbingStartedTime + attachFallbackDelay)
            TryAttachCarriedPlayer();

        if (_grabAttachCompleted && ShouldLeaveGrabAnimation())
            EnterCarrying();

        if (!_grabAttachCompleted && Time.time >= _grabbingStartedTime + grabClipDurationFallback + 0.5f)
            TryAttachCarriedPlayer();

        if (_state != JailorState.Grabbing)
            return Vector3.zero; // aborted to Chase, or already handed off to Carrying

        // Once the player is in his hand he stands and lifts; until then he keeps closing on them.
        Vector3 lunge = _grabAttachCompleted ? Vector3.zero : ComputeGrabLungeVelocity();
        _intendedMoveSpeed = lunge.magnitude;
        return lunge;
    }

    /// <summary>
    /// Keeps closing on the target while the grab reaches out. Standing still for the ~1 s wind-up let anyone who
    /// was moving at all step out of reach before the hand closed, so he aborted and re-lunged over and over until
    /// they ran into a wall. Straight at them (they were inside grab reach when it started), stopping at body
    /// contact instead of shoving, and never past a NavMesh edge — a lunge must not carry him into a pit.
    /// </summary>
    Vector3 ComputeGrabLungeVelocity()
    {
        if (grabLungeSpeed <= 0f || _target == null)
            return Vector3.zero;

        Vector3 to = _target.position - transform.position;
        to.y = 0f;
        float distance = to.magnitude;
        if (distance < 0.001f)
            return Vector3.zero;

        float ownRadius = 0.5f;
        if (characterController != null)
            ownRadius = characterController.radius * Mathf.Max(Mathf.Abs(transform.lossyScale.x), Mathf.Abs(transform.lossyScale.z));
        float gap = distance - (ownRadius + _grabTargetRadius + 0.05f);
        if (gap <= 0.01f)
            return Vector3.zero;

        float dt = Mathf.Max(Time.deltaTime, 0.0001f);
        Vector3 direction = to / distance;
        float speed = Mathf.Min(grabLungeSpeed, gap / dt);

        if (navMeshAgent != null
            && navMeshAgent.enabled
            && navMeshAgent.isOnNavMesh
            && navMeshAgent.Raycast(transform.position + direction * (speed * dt), out NavMeshHit edge))
            speed = Mathf.Min(speed, Mathf.Max(0f, edge.distance - 0.05f) / dt);

        return direction * speed;
    }

    bool ShouldLeaveGrabAnimation()
    {
        if (animator == null)
            return Time.time >= _grabbingStartedTime + grabClipDurationFallback;

        AnimatorStateInfo si = animator.GetCurrentAnimatorStateInfo(ResolveGrabLayerIndex());
        if (si.shortNameHash == _grabStateHash)
            return si.normalizedTime >= 0.98f;

        return Time.time >= _grabbingStartedTime + grabClipDurationFallback * 0.85f;
    }

    /// <summary>
    /// The layer that owns the Grab state — the upper-body "Grab Reach" layer, so the legs keep running through
    /// the reach. Found by state rather than by name so a controller that still plays it on the base layer works.
    /// </summary>
    int ResolveGrabLayerIndex()
    {
        if (animator == null)
            return 0;
        if (_grabLayerIndex >= 0 && _grabLayerIndex < animator.layerCount)
            return _grabLayerIndex;

        _grabLayerIndex = 0;
        for (int i = animator.layerCount - 1; i >= 0; i--)
        {
            if (animator.HasState(i, _grabStateHash))
            {
                _grabLayerIndex = i;
                break;
            }
        }

        return _grabLayerIndex;
    }

    /// <summary>Animation event from Grab Player clip (hands reach).</summary>
    public void OnGrabAttachPoint()
    {
        TryAttachCarriedPlayer();
    }

    void TryAttachCarriedPlayer()
    {
        if (!ShouldRunSimulation())
            return;
        if (_grabAttachCompleted || _targetHealth == null || _targetHealth.IsDead)
            return;
        if (carryAttach == null)
            return;

        // Nothing between ShouldStartGrab and here re-checks reach, and the attach below teleports the player
        // into the carry pose from wherever they now are — so without this a player who sprinted clear during
        // the ~1 s wind-up gets yanked backwards into his arms and an initiated grab is unmissable. He lunges
        // through the wind-up (ComputeGrabLungeVelocity) and the extended arm earns grabAttachReachSlack, so only
        // a player who outpaces the lunge gets here. Let them go and give chase instead; the retry delay stops a
        // target hovering at the range edge from locking him into a wind-up/abort stutter on the spot. A target
        // knocked down during the wind-up is let go the same way (see IsPlayerDowned).
        if (!IsTargetWithinGrabReach(grabAttachReachSlack) || IsPlayerDowned(_targetHealth))
        {
            _nextGrabAllowedTime = Time.time + GrabAbortRetryDelaySeconds;
            EnterChase();
            return;
        }

        NetworkObject playerNo = _targetHealth.GetComponent<NetworkObject>();
        if (playerNo == null)
            return;

        _carriedAvatar = _targetHealth.GetComponent<NetworkPlayerAvatar>();

        Transform pt = _targetHealth.transform;
        Vector3 preservedLossyScale = pt.lossyScale;
        _carryPreservedPlayerLossyScale = preservedLossyScale;

        // They start where they stand; LateUpdate draws them into the closing hand over grabPullInSeconds.
        _grabPullInFromPosition = pt.position;
        _grabPullInFromRotation = pt.rotation;
        _grabPullInStartedTime = Time.time;
        Vector3 attachWorldPosition = pt.position;
        Quaternion attachWorldRotation = pt.rotation;
        if (grabPullInSeconds <= 0.001f)
            GetCarriedPlayerWorldPose(out attachWorldPosition, out attachWorldRotation);

        // NGO: a spawned NetworkObject must never be parented under a plain Transform (e.g. CarryAttach).
        // That triggers OnTransformParentChanged → invalid parent handling and can throw inside Netcode
        // (e.g. when NetworkManager is null in the same branch) or break replication / local view.
        // Always use TrySetParent(another spawned NetworkObject) for networked players.
        NetworkManager nm = NetworkManager.Singleton;
        bool playerSpawned = playerNo.IsSpawned;
        bool jailorSpawned = _networkObject != null && _networkObject.IsSpawned;

        if (playerSpawned && jailorSpawned && nm != null)
        {
            // Before parenting: replicated carry flag lets OwnerNetworkTransform switch to server authority so the
            // owning client's deltas don't fight TrySetParent / attach pose on observers.
            if (_carriedAvatar != null)
                _carriedAvatar.ServerSetCarriedByJailor(true);

            if (playerNo.TrySetParent(_networkObject, true))
                pt.SetPositionAndRotation(attachWorldPosition, attachWorldRotation);
            else
            {
                pt.SetPositionAndRotation(attachWorldPosition, attachWorldRotation);
                Debug.LogWarning(
                    $"[{nameof(JailorAI)}] Could not NetworkObject.TrySetParent player under Jailor "
                    + "(IsListening, AutoObjectParentSync, or spawn state). World pose snap only; carry may fight OwnerNetworkTransform.",
                    this);
            }

            ApplyDesiredLossyScale(pt, preservedLossyScale);
            _grabAttachCompleted = true;
            Say(JailorVoice.Caught);
            TrySpawnJailorKeyOnPlayerPickup();

            return;
        }

        // Offline / non-network NPC body: no NetworkObject spawn — safe to parent to the attach bone.
        if (!playerSpawned)
        {
            Quaternion localRot = Quaternion.Euler(carriedPlayerLocalEulerOffset);
            pt.SetParent(carryAttach, false);
            pt.localPosition = carriedPlayerLocalPositionOffset - localRot * playerRootToCarryAlignPointLocal;
            pt.localRotation = localRot;
            ApplyDesiredLossyScale(pt, preservedLossyScale);
            _grabAttachCompleted = true;
            Say(JailorVoice.Caught);
            TrySpawnJailorKeyOnPlayerPickup();

            if (_carriedAvatar != null)
                _carriedAvatar.ServerSetCarriedByJailor(true);

            return;
        }

        Debug.LogError(
            $"[{nameof(JailorAI)}] Cannot attach networked player: Jailor must be a spawned NetworkObject "
            + $"(jailorSpawned={jailorSpawned}, nm={(nm != null)}). Do not use an unregistered or non-spawned Jailor in a net session.",
            this);
    }

    void TrySpawnJailorKeyOnPlayerPickup()
    {
        if (jailorKeyWorldPrefab == null)
            return;

        NetworkManager nm = NetworkManager.Singleton;
        bool inNetSession = nm != null && nm.IsListening;
        if (inNetSession && !nm.IsServer)
            return;

        Vector3 pos = transform.TransformPoint(jailorKeyDropLocalOffset);
        Quaternion rot = transform.rotation;
        GameObject go = Instantiate(jailorKeyWorldPrefab, pos, rot);
        SceneManager.MoveGameObjectToScene(go, gameObject.scene);

        if (inNetSession && go.TryGetComponent(out NetworkObject no))
            no.Spawn();
    }

    void EnterCarrying()
    {
        if (_enteredCarrying)
            return;
        _enteredCarrying = true;
        _state = JailorState.Carrying;
        // Hold the right arm in the grab end-pose (extended) for the whole carry.
        SetCarryingAnimatorBool(true);
        _lastCarryPathDestination = Vector3.zero;
        _carryPhaseStartedTime = Time.time;

        if (!TrySnapToNavMesh())
            return;

        if (navMeshAgent != null && navMeshAgent.isOnNavMesh)
        {
            navMeshAgent.isStopped = false;
            navMeshAgent.speed = carrySpeed;
            navMeshAgent.stoppingDistance = carryStoppingDistance;
        }

        if (!TryGetCarryDestination(out Vector3 dest))
            return;

        if (navMeshAgent != null && navMeshAgent.isOnNavMesh)
            navMeshAgent.SetDestination(dest);

        _lastCarryPathDestination = dest;
        _nextDestinationRefreshTime = Time.time + destinationRefreshInterval;
    }

    Vector3 UpdateCarrying()
    {
        if (_target == null || _targetHealth == null || !_grabAttachCompleted)
            return Vector3.zero;

        _intendedMoveSpeed = carrySpeed;

        if (!TrySnapToNavMesh())
            return Vector3.zero;

        SuspendNavObstacleAvoidanceForCarry();

        if (!TryGetCarryDestination(out Vector3 destination))
            return Vector3.zero;

        TryResolveJailCellDoorFromDestination();

        Vector3 flatSelf = transform.position;
        flatSelf.y = 0f;
        float horizToDoor = float.PositiveInfinity;
        if (jailCellDoor != null && carryDestination != null)
        {
            Vector3 flatDoor = jailCellDoor.transform.position;
            flatDoor.y = 0f;
            horizToDoor = Vector3.Distance(flatSelf, flatDoor);
        }

        // A locked cell already holds a prisoner, and unlocking it from across the room hands them the whole
        // approach as an escape window. That door is only opened at the doorway, by the delivery sequence below.
        if (jailCellDoor != null
            && carryDestination != null
            && !jailCellDoor.IsOpen
            && !jailCellDoor.IsLocked
            && horizToDoor <= jailDoorPremptiveOpenDistance)
            jailCellDoor.ServerJailorOpenForEntry();

        // Shut leaf ahead: the drop marker sits behind it, so the arrival test can never pass and the carry grinds
        // into the door. Hand off at the door instead — the delivery opens it and hands the walk-in straight back.
        if (jailCellDoor != null
            && carryDestination != null
            && !jailCellDoor.JailorDoorIsOpenAndIdle()
            && Time.time >= _nextJailDoorHandoffAllowedTime
            && horizToDoor <= Mathf.Max(0.5f, jailDoorApproachHandoffDistance))
        {
            EnterJailDelivery(jailCellDoor, resumeCarryAfterDoorOpens: true);
            return Vector3.zero;
        }

        navMeshAgent.isStopped = false;
        navMeshAgent.speed = carrySpeed;
        navMeshAgent.stoppingDistance = carryStoppingDistance;

        bool shouldRefresh =
            !navMeshAgent.pathPending
            && (Time.time >= _nextDestinationRefreshTime
                || (destination - _lastCarryPathDestination).sqrMagnitude
                    >= destinationRefreshMinDistance * destinationRefreshMinDistance);

        if (shouldRefresh)
        {
            if (navMeshAgent.SetDestination(destination))
            {
                _lastCarryPathDestination = destination;
                _nextDestinationRefreshTime = Time.time + Mathf.Max(0.02f, destinationRefreshInterval);
            }
        }

        Vector3 flatDest = destination;
        flatDest.y = 0f;
        float horizToPathDest = Vector3.Distance(flatSelf, flatDest);
        float horizToMarker = 0f;
        if (carryDestination != null)
        {
            Vector3 fm = carryDestination.position;
            fm.y = 0f;
            horizToMarker = Vector3.Distance(flatSelf, fm);
        }

        bool pathNearlyDone = navMeshAgent.hasPath
            && !navMeshAgent.pathPending
            && (navMeshAgent.remainingDistance <= carryStoppingDistance + 0.35f
                || navMeshAgent.pathStatus == UnityEngine.AI.NavMeshPathStatus.PathComplete
                    && navMeshAgent.remainingDistance <= carryArrivalDistance + 0.5f);

        bool closeEnough = horizToPathDest <= carryArrivalDistance
            || (carryDestination != null && horizToMarker <= carryArrivalDistance * 1.35f)
            || pathNearlyDone;

        if (closeEnough
            && Time.time >= _carryPhaseStartedTime + minCarrySecondsBeforeDrop)
        {
            if (jailCellDoor != null)
                EnterJailDelivery(jailCellDoor);
            else
                CompleteCarryAndDrop();
            return Vector3.zero;
        }

        Vector3 flatSteer = navMeshAgent.desiredVelocity;
        flatSteer.y = 0f;
        if (flatSteer.sqrMagnitude < 0.001f)
        {
            flatSteer = navMeshAgent.velocity;
            flatSteer.y = 0f;
        }

        Vector3 desiredVelocity = flatSteer;
        if (desiredVelocity.sqrMagnitude > carrySpeed * carrySpeed)
            desiredVelocity = desiredVelocity.normalized * carrySpeed;

        // Carrying makes the Jailor effectively wider (the dangling player), so keep it off the walls too.
        desiredVelocity = ApplyChaseCorridorCentering(desiredVelocity);

        return desiredVelocity;
    }

    bool TryGetCarryDestination(out Vector3 destination)
    {
        destination = Vector3.zero;
        Vector3 raw = carryDestination != null
            ? carryDestination.position
            : transform.position + transform.forward * carryDestinationForwardFallback;

        // Expand search so we don't fall back to raw off-mesh positions (SetDestination then snaps paths to odd corners).
        float[] radii =
        {
            Mathf.Max(0.5f, carryDestinationSampleRadius),
            carryDestinationSampleRadius * 2f,
            Mathf.Min(carryDestinationNavSnapMaxDistance, 8f),
            Mathf.Min(carryDestinationNavSnapMaxDistance, 16f),
            carryDestinationNavSnapMaxDistance
        };

        NavMeshHit bestHit = default;
        bool haveHit = false;
        float bestSqr = float.MaxValue;
        for (int i = 0; i < radii.Length; i++)
        {
            if (!NavMesh.SamplePosition(raw, out NavMeshHit hit, radii[i], NavMesh.AllAreas))
                continue;
            float sqr = (hit.position - raw).sqrMagnitude;
            if (!haveHit || sqr < bestSqr)
            {
                bestSqr = sqr;
                bestHit = hit;
                haveHit = true;
            }
        }

        if (haveHit)
        {
            destination = bestHit.position;
            return true;
        }

        destination = raw;
        return true;
    }

    void CompleteCarryAndDrop()
    {
        ApplyCarryDropRelease(true);
        EnterPatrol();
    }

    /// <summary>Release the carried player at the jail marker without resuming patrol (jail door sequence continues).</summary>
    /// <param name="sealDroppedPlayerAsJailPrisoner">If true, marks the dropped player as sealed in jail immediately so AI does not re-grab before the door tripwire closes.</param>
    /// <param name="releasePosition">Let the player go here (already a checked floor position) instead of on the drop marker.</param>
    void ApplyCarryDropRelease(
        bool applyPostDropChaseCooldown = true,
        bool sealDroppedPlayerAsJailPrisoner = false,
        Vector3? releasePosition = null)
    {
        ResumeNavObstacleAvoidanceAfterCarry();

        ClearInvestigationState();
        PlayerHealth ph = _targetHealth;
        NetworkObject playerNo = ph != null ? ph.GetComponent<NetworkObject>() : null;
        Transform pt = ph != null ? ph.transform : null;
        Vector3 restoreScale = _carryPreservedPlayerLossyScale.sqrMagnitude > 1e-8f
            ? _carryPreservedPlayerLossyScale
            : (pt != null ? pt.lossyScale : Vector3.one);

        if (ph != null)
        {
            if (releasePosition.HasValue)
                ph.transform.position = releasePosition.Value;
            else if (TryGetSafeDropPosition(ph, out Vector3 safeDrop))
                ph.transform.position = safeDrop;
            else
                ph.transform.position = carryDestination != null ? carryDestination.position : transform.position;
        }

        if (playerNo != null)
            playerNo.TryRemoveParent(true);

        if (pt != null)
            ApplyDesiredLossyScale(pt, restoreScale);

        if (_carriedAvatar != null)
        {
            _carriedAvatar.ServerSetCarriedByJailor(false);
            _carriedAvatar = null;
        }

        if (sealDroppedPlayerAsJailPrisoner && ph != null)
        {
            NetworkPlayerAvatar sealAvatar = ph.GetComponent<NetworkPlayerAvatar>();
            if (sealAvatar != null)
                sealAvatar.ServerSetSealedInJailCell(true);
            AchievementAwards.ServerAward(ph, AchievementId.SpecialDelivery);
        }

        _carryPreservedPlayerLossyScale = Vector3.one;
        if (applyPostDropChaseCooldown)
            _suppressChaseUntil = Time.time + Mathf.Max(0.5f, postDropChaseCooldownSeconds);
        _grabAttachCompleted = false;
        _enteredCarrying = false;
        SetCarryingAnimatorBool(false);
        ClearTarget();
    }

    /// <param name="resumeCarryAfterDoorOpens">
    /// Set by the at-door hand-off: once the leaf is open he picks the carry back up and walks the prisoner to the
    /// drop marker, so an occupied cell ends exactly like a first capture. A delivery that started at the marker
    /// leaves this false and drops straight away.
    /// </param>
    void EnterJailDelivery(HingeInteractDoor door, bool resumeCarryAfterDoorOpens = false)
    {
        if (door == null)
        {
            CompleteCarryAndDrop();
            return;
        }

        ClearInvestigationState();
        _state = JailorState.JailDelivery;
        _activeJailDoor = door;
        _jailDeliveryPhase = JailDeliveryPhase.OpeningDoor;
        _jailDropApplied = false;
        _hasJailExitDestination = false;
        _jailExitStartedTime = 0f;
        _resumeCarryWhenJailDoorOpens = resumeCarryAfterDoorOpens;
        _jailDoorOpenWaitStartedTime = Time.time;
        _hasJailDoorSwingSweep = door.TryGetSwingSweep(out _jailDoorSwingCenter, out _jailDoorSwingRadius);

        if (navMeshAgent != null && navMeshAgent.isOnNavMesh)
        {
            navMeshAgent.isStopped = true;
            ClearAgentPath();
        }

        // A prisoner hangs from his outstretched arm: turn to the marker over the next frames (UpdateJailDelivery)
        // instead of snapping, which would whip them through the wall beside him.
        FaceJailDropMarker();
    }

    /// <summary>Turns towards the drop marker at his normal turn speed; true once he faces it.</summary>
    bool FaceJailDropMarker()
    {
        Vector3 to = carryDestination != null
            ? carryDestination.position - transform.position
            : Vector3.zero;
        to.y = 0f;
        if (to.sqrMagnitude <= 0.0001f)
            return true;

        Quaternion targetRotation = Quaternion.LookRotation(to.normalized);
        transform.rotation = Quaternion.RotateTowards(transform.rotation, targetRotation, rotationSpeed * Time.deltaTime);
        return Quaternion.Angle(transform.rotation, targetRotation) < 2f;
    }

    Vector3 UpdateJailDelivery()
    {
        if (_activeJailDoor == null)
        {
            // The door went away under him: whoever he still holds must not stay parented to a patrolling Jailor.
            if (_grabAttachCompleted && !_jailDropApplied)
                ReleaseCarriedPlayerIfNeeded();
            FinishJailDeliveryAndPatrol();
            return Vector3.zero;
        }

        switch (_jailDeliveryPhase)
        {
            case JailDeliveryPhase.OpeningDoor:
                Vector3 stepBack = UpdateJailDoorOpening();
                if (_state == JailorState.JailDelivery && !_faceJailDoorWhileClearingSwing)
                    FaceJailDropMarker(); // while he backs out of the swing ApplyMovement keeps him facing the door
                return stepBack;

            case JailDeliveryPhase.PuttingDown:
                if (!_jailDropApplied)
                    FaceJailDropMarker();
                if (!_jailDropApplied && Time.time >= _putDownStartedTime + putDownReleaseSeconds)
                    ReleasePrisonerInJail(TryGetHandReleasePosition(out Vector3 fromHand) ? fromHand : (Vector3?)null);
                if (_jailDropApplied && Time.time >= _putDownStartedTime + putDownTotalSeconds)
                    BeginJailExit();

                break;
            case JailDeliveryPhase.DroppingPlayer:
                if (!_jailDropApplied)
                {
                    ReleasePrisonerInJail(null);
                    BeginJailExit();
                }

                break;
            case JailDeliveryPhase.ExitingCell:
                return UpdateJailExit();
        }

        _intendedMoveSpeed = 0f;
        return Vector3.zero;
    }

    /// <summary>Opens his hand: the prisoner is sealed in the cell and the door is told to close behind him.</summary>
    /// <param name="releasePosition">Checked floor position under his hand, or null for the drop marker.</param>
    void ReleasePrisonerInJail(Vector3? releasePosition)
    {
        ApplyCarryDropRelease(false, sealDroppedPlayerAsJailPrisoner: true, releasePosition);
        _jailDropApplied = true;
        NotifyJailTripwireOfCompletedDelivery();
        if (navMeshAgent != null && navMeshAgent.isOnNavMesh)
        {
            navMeshAgent.isStopped = false;
            ClearAgentPath();
        }
    }

    /// <summary>
    /// Where the prisoner hangs right now, if that is a sound place to let go: close to the drop marker, on the
    /// NavMesh, and with nothing between it and the marker (never through the cell wall). They then fall the last
    /// few centimetres out of his hand instead of jumping to the marker.
    /// </summary>
    bool TryGetHandReleasePosition(out Vector3 position)
    {
        position = Vector3.zero;
        if (carryDestination == null || carryAttach == null)
            return false;

        GetCarriedPlayerWorldPose(out Vector3 hanging, out _);
        Vector3 toMarker = carryDestination.position - hanging;
        toMarker.y = 0f;
        if (toMarker.magnitude > putDownMaxMarkerDistance)
            return false;

        if (!NavMesh.SamplePosition(hanging, out NavMeshHit under, 0.6f, NavMesh.AllAreas)
            || !NavMesh.SamplePosition(carryDestination.position, out NavMeshHit marker, 1.5f, NavMesh.AllAreas))
            return false;
        Vector3 sideways = under.position - hanging;
        sideways.y = 0f;
        if (sideways.magnitude > 0.35f || NavMesh.Raycast(marker.position, under.position, out _, NavMesh.AllAreas))
            return false;

        position = new Vector3(under.position.x, Mathf.Max(hanging.y, under.position.y + 0.08f), under.position.z);
        return true;
    }

    /// <summary>
    /// The wire across the doorway only arms itself when he crosses it carrying, and a capture whose grab happened
    /// INSIDE the cell never does — he only ever steps over it in a non-blocking state — so the drop has to start
    /// the close, or the cell stands open and the capture is void. The wire still waits for him to clear it.
    /// </summary>
    void NotifyJailTripwireOfCompletedDelivery()
    {
        JailCellDoorTripwire wire = JailCellDoorTripwire.FindForDoor(_activeJailDoor);
        if (wire != null)
        {
            wire.ServerNotifyJailorDeliveryCompleted();
        }
        else if (!_warnedMissingJailTripwire)
        {
            // Without the wire nothing closes the cell after an in-cell grab, so the misconfiguration must not be silent.
            _warnedMissingJailTripwire = true;
            Debug.LogWarning($"JailorAI: no JailCellDoorTripwire resolves to jail door '{(_activeJailDoor != null ? _activeJailDoor.name : "<null>")}' — the cell will not close after this delivery.", this);
        }
    }

    bool _warnedMissingJailTripwire;

    /// <summary>
    /// Holds the prisoner at the cell door until the leaf is open and still. The open request only goes out while
    /// the leaf still reads closed: repeating it on an already-open door kills the in-flight swing and replays it
    /// immediately, so the server stands open in one frame while clients are still animating the previous swing.
    /// While it moves he steps out of its swept disc, because a leaf opening into him pins him against the wall
    /// behind it — he cannot push one back. Once it settles he either resumes the walk to the drop marker or drops
    /// where he stands.
    /// </summary>
    Vector3 UpdateJailDoorOpening()
    {
        if (!_activeJailDoor.IsOpen)
            _activeJailDoor.ServerJailorOpenForEntry();

        if (_activeJailDoor.JailorDoorIsOpenAndIdle())
        {
            if (TryResumeCarryApproachAfterJailDoorOpened())
                return Vector3.zero;

            _jailDeliveryPhase = JailDeliveryPhase.PuttingDown;
            _putDownStartedTime = Time.time;
            _intendedMoveSpeed = 0f;
            return Vector3.zero;
        }

        // A leaf that never settles (blocked, jammed, someone holding it) must not become an endless wait with a
        // player in his arms — the release puts the prisoner on the marker from wherever he is standing.
        if (Time.time >= _jailDoorOpenWaitStartedTime + Mathf.Max(0.5f, jailDoorOpenWaitMaxSeconds))
        {
            _resumeCarryWhenJailDoorOpens = false;
            _jailDeliveryPhase = JailDeliveryPhase.DroppingPlayer;
            _intendedMoveSpeed = 0f;
            return Vector3.zero;
        }

        if (TryGetJailDoorSwingEscapeVelocity(out Vector3 escape))
        {
            _faceJailDoorWhileClearingSwing = true;
            _intendedMoveSpeed = escape.magnitude;
            return escape;
        }

        _intendedMoveSpeed = 0f;
        return Vector3.zero;
    }

    /// <summary>
    /// Hands the opened door back to the carry so the prisoner is still walked in and dropped on the marker.
    /// False when this delivery started at the marker (nothing to resume) or the carry is no longer valid.
    /// </summary>
    bool TryResumeCarryApproachAfterJailDoorOpened()
    {
        if (!_resumeCarryWhenJailDoorOpens)
            return false;

        _resumeCarryWhenJailDoorOpens = false;

        if (_jailDropApplied
            || !_grabAttachCompleted
            || _target == null
            || _targetHealth == null
            || _targetHealth.IsDead
            || carryDestination == null)
            return false;

        Vector3 flatSelf = transform.position;
        flatSelf.y = 0f;
        Vector3 flatMarker = carryDestination.position;
        flatMarker.y = 0f;
        if (Vector3.Distance(flatSelf, flatMarker) <= carryArrivalDistance)
            return false;

        _nextJailDoorHandoffAllowedTime = Time.time + JailDoorHandoffRetrySeconds;
        _state = JailorState.Carrying;
        _lastCarryPathDestination = Vector3.zero;
        _nextDestinationRefreshTime = 0f;

        if (navMeshAgent != null && navMeshAgent.isOnNavMesh)
        {
            navMeshAgent.isStopped = false;
            ClearAgentPath();
        }

        return true;
    }

    /// <summary>True while he stands inside the disc the cell door's leaf sweeps as it swings.</summary>
    bool IsInsideJailDoorSwingArc()
    {
        if (!_hasJailDoorSwingSweep)
            return false;

        float bodyRadius = 0.5f;
        if (characterController != null)
        {
            float lossy = Mathf.Max(transform.lossyScale.x, transform.lossyScale.z);
            bodyRadius = characterController.radius * Mathf.Max(0.01f, lossy);
        }

        float radius = _jailDoorSwingRadius + bodyRadius + Mathf.Max(0f, jailDoorSwingClearance);
        Vector3 offset = transform.position - _jailDoorSwingCenter;
        offset.y = 0f;
        return offset.sqrMagnitude < radius * radius;
    }

    /// <summary>Straight out of the leaf's swept disc — the shortest way clear of a door opening into him.</summary>
    bool TryGetJailDoorSwingEscapeVelocity(out Vector3 velocity)
    {
        velocity = Vector3.zero;
        if (!IsInsideJailDoorSwingArc())
            return false;

        Vector3 away = transform.position - _jailDoorSwingCenter;
        away.y = 0f;
        if (away.sqrMagnitude < 1e-4f)
        {
            away = -transform.forward;
            away.y = 0f;
            if (away.sqrMagnitude < 1e-4f)
                return false;
        }

        velocity = away.normalized * Mathf.Max(0.1f, jailDoorBackOffSpeed);
        return true;
    }

    void BeginJailExit()
    {
        _jailDeliveryPhase = JailDeliveryPhase.ExitingCell;
        _hasJailExitDestination = TryGetJailExitDestination(out _jailExitDestination);
        _jailExitStartedTime = Time.time;

        if (!_hasJailExitDestination || !TrySnapToNavMesh() || navMeshAgent == null || !navMeshAgent.isOnNavMesh)
        {
            FinishJailDeliveryAndPatrol();
            return;
        }

        navMeshAgent.isStopped = false;
        navMeshAgent.speed = patrolSpeed;
        navMeshAgent.stoppingDistance = Mathf.Max(0.2f, jailExitArrivalDistance);
        navMeshAgent.SetDestination(_jailExitDestination);
        _nextDestinationRefreshTime = Time.time + Mathf.Max(0.05f, destinationRefreshInterval);
    }

    Vector3 UpdateJailExit()
    {
        _intendedMoveSpeed = patrolSpeed;

        if (!_hasJailExitDestination || !TrySnapToNavMesh() || navMeshAgent == null || !navMeshAgent.isOnNavMesh)
        {
            FinishJailDeliveryAndPatrol();
            return Vector3.zero;
        }

        navMeshAgent.isStopped = false;
        navMeshAgent.speed = patrolSpeed;
        navMeshAgent.stoppingDistance = Mathf.Max(0.2f, jailExitArrivalDistance);

        if (!navMeshAgent.pathPending && Time.time >= _nextDestinationRefreshTime)
        {
            navMeshAgent.SetDestination(_jailExitDestination);
            _nextDestinationRefreshTime = Time.time + Mathf.Max(0.05f, destinationRefreshInterval);
        }

        Vector3 flatSelf = transform.position;
        flatSelf.y = 0f;
        Vector3 flatExit = _jailExitDestination;
        flatExit.y = 0f;

        bool arrived = Vector3.Distance(flatSelf, flatExit) <= jailExitArrivalDistance
            || (!navMeshAgent.pathPending
                && navMeshAgent.hasPath
                && navMeshAgent.remainingDistance <= jailExitArrivalDistance);
        bool timedOut = Time.time >= _jailExitStartedTime + Mathf.Max(1f, jailExitMaxSeconds);
        if (arrived || timedOut)
        {
            FinishJailDeliveryAndPatrol();
            return Vector3.zero;
        }

        Vector3 desiredVelocity = navMeshAgent.desiredVelocity;
        if (desiredVelocity.sqrMagnitude < 0.0001f)
            desiredVelocity = navMeshAgent.velocity;
        desiredVelocity.y = 0f;
        if (desiredVelocity.sqrMagnitude > patrolSpeed * patrolSpeed)
            desiredVelocity = desiredVelocity.normalized * patrolSpeed;

        return desiredVelocity;
    }

    bool TryGetJailExitDestination(out Vector3 destination)
    {
        destination = transform.position;
        if (_activeJailDoor == null)
            return false;

        Vector3 inside = carryDestination != null ? carryDestination.position : transform.position;
        // Measured from the opening, not from the door object: a hinge door's root sits at the post, a half leaf
        // off to one side, and a line drawn from there runs diagonally into the jamb instead of out of the cell.
        Vector3 door = TryGetJailDoorwayCenter(_activeJailDoor, inside, out Vector3 doorwayCenter)
            ? doorwayCenter
            : _activeJailDoor.transform.position;
        Vector3 outward = door - inside;
        outward.y = 0f;
        if (outward.sqrMagnitude < 0.01f)
        {
            outward = transform.position - inside;
            outward.y = 0f;
        }
        if (outward.sqrMagnitude < 0.01f)
            outward = transform.forward;

        outward.Normalize();
        float sampleRadius = Mathf.Max(1.25f, jailExitDistance);
        // The snap radius is wide enough to pull a point back to where he already stands, and UpdateJailExit would
        // read that as "arrived" on the first frame and drop him back to patrol inside the cell.
        float minSeparation = Mathf.Max(0.1f, jailExitArrivalDistance) + 0.35f;
        Vector3 raw = door + outward * Mathf.Max(1f, jailExitDistance);

        for (int step = 0; step < 3; step++)
        {
            raw = door + outward * (Mathf.Max(1f, jailExitDistance) * (1f + step * 0.6f));
            if (!NavMesh.SamplePosition(raw, out NavMeshHit hit, sampleRadius, NavMesh.AllAreas))
                continue;

            Vector3 flatDelta = hit.position - transform.position;
            flatDelta.y = 0f;
            if (flatDelta.magnitude <= minSeparation)
                continue;

            destination = hit.position;
            return true;
        }

        destination = raw;
        return true;
    }

    /// <summary>
    /// Centre of the doorway opening for a hinge door. The leaf's own colliders give the arm from the pivot to the
    /// leaf centre — half the leaf — and which axis it currently lies on: a closed leaf lies along the opening, an
    /// open one across it. <paramref name="insidePoint"/> only says which side of the post the opening is on.
    /// </summary>
    bool TryGetJailDoorwayCenter(HingeInteractDoor door, Vector3 insidePoint, out Vector3 center)
    {
        center = Vector3.zero;
        if (door == null || !door.TryGetSwingSweep(out Vector3 hinge, out _))
            return false;

        s_jailDoorColliderScratch.Clear();
        door.AppendSolidDoorColliders(s_jailDoorColliderScratch, includePairedLeaf: false);
        Bounds leafBounds = default;
        bool hasBounds = false;
        for (int i = 0; i < s_jailDoorColliderScratch.Count; i++)
        {
            Collider c = s_jailDoorColliderScratch[i];
            if (c == null)
                continue;

            if (!hasBounds)
            {
                leafBounds = c.bounds;
                hasBounds = true;
            }
            else
                leafBounds.Encapsulate(c.bounds);
        }

        s_jailDoorColliderScratch.Clear();
        if (!hasBounds)
            return false;

        Vector3 leafArm = leafBounds.center - hinge;
        leafArm.y = 0f;
        float halfLeaf = leafArm.magnitude;
        if (halfLeaf < 0.05f)
            return false;

        Vector3 openingAxis = leafArm / halfLeaf;
        if (door.IsOpen)
        {
            openingAxis = new Vector3(-openingAxis.z, 0f, openingAxis.x);
            Vector3 toInside = insidePoint - hinge;
            toInside.y = 0f;
            if (Vector3.Dot(toInside, openingAxis) < 0f)
                openingAxis = -openingAxis;
        }

        center = hinge + openingAxis * halfLeaf;
        return true;
    }

    void FinishJailDeliveryAndPatrol()
    {
        ClearInvestigationState();
        _activeJailDoor = null;
        _jailDropApplied = false;
        _hasJailExitDestination = false;
        _jailExitStartedTime = 0f;
        EnterPatrol();
    }

    bool TryGetSafeDropPosition(PlayerHealth playerHealth, out Vector3 dropPosition)
    {
        dropPosition = transform.position;
        if (playerHealth == null)
            return false;

        Vector3 desired = carryDestination != null
            ? carryDestination.position
            : transform.position;

        if (NavMesh.SamplePosition(desired, out NavMeshHit navHit, carryDestinationNavSnapMaxDistance, NavMesh.AllAreas))
            desired = navHit.position;

        CharacterController playerController = playerHealth.GetComponent<CharacterController>();
        float minLift = 0.08f;
        float pivotLift = minLift;
        if (playerController != null)
        {
            float bottomLocalY = playerController.center.y - playerController.height * 0.5f;
            float skin = Mathf.Max(0.01f, playerController.skinWidth);
            pivotLift = Mathf.Max(minLift, -bottomLocalY + skin + 0.02f);
        }

        Vector3 rayStart = desired + Vector3.up * Mathf.Max(2f, pivotLift + 1.5f);
        float rayDistance = Mathf.Max(6f, pivotLift + 4f);
        int rayMask = Physics.DefaultRaycastLayers;
        if (Physics.Raycast(rayStart, Vector3.down, out RaycastHit groundHit, rayDistance, rayMask, QueryTriggerInteraction.Ignore))
        {
            dropPosition = new Vector3(desired.x, groundHit.point.y + pivotLift, desired.z);
            return true;
        }

        dropPosition = desired + Vector3.up * pivotLift;
        return true;
    }

    /// <summary>True while a flashbang still has the Jailor blinded (server-side).</summary>
    bool IsBlinded => EnemyBlindEffect.IsBlinded(ref _blindEffect, gameObject);

    /// <summary>One frame of the flashbang stumble — movement, footsteps and animator only.</summary>
    void UpdateBlindWander()
    {
        if (_isTraversingOffMeshJump)
        {
            UpdateOffMeshJumpTraversal();
            _flashRecoilUntil = Time.time + Mathf.Max(0f, flashRecoilSeconds);
            _jumpLandingRunUntil = 0f;
            UpdateAnimatorParameters();
            return;
        }

        // The flash itself stops him dead: he reels on the spot first, then gropes his way around.
        Vector3 wander = Vector3.zero;
        if (_blindEffect != null && Time.time >= _flashRecoilUntil)
        {
            Quaternion before = transform.rotation;
            float speed = _blindEffect.TickWanderVelocity(transform, patrolSpeed).magnitude;
            transform.rotation = Quaternion.RotateTowards(before, transform.rotation, blindTurnSpeed * Time.deltaTime);
            wander = transform.forward * speed;
        }
        _intendedMoveSpeed = wander.magnitude;
        LeaveJumpLink(); // he stumbles about too long to still be on his way over
        ApplyMovement(wander);
        HandleJailorFootsteps();
        UpdateAnimatorParameters();
    }

    /// <summary>
    /// Flashbang caught him: whoever he was carrying goes down (the flash is the counter-play to being
    /// hauled to the cells), the target and search point are forgotten, and he falls back to patrol.
    /// </summary>
    public void OnFlashbangBlinded(float seconds)
    {
        // Flashed over a pit he comes down on the other side first, and does not drop his prisoner into it.
        if (_isTraversingOffMeshJump)
        {
            _flashAfterLanding = seconds;
            return;
        }

        ReleaseCarriedPlayerIfNeeded(); // no-ops unless he is grabbing / carrying / delivering
        _flashRecoilUntil = Time.time + Mathf.Max(0f, flashRecoilSeconds);

        ClearTarget();
        _hasInvestigationPoint = false;
        _suppressChaseUntil = Mathf.Max(_suppressChaseUntil, Time.time + seconds);
        Say(JailorVoice.Hurt);
        EnterPatrol();
    }

    void ReleaseCarriedPlayerIfNeeded()
    {
        if (!ShouldRunSimulation())
            return;
        if (_state != JailorState.Carrying
            && _state != JailorState.Grabbing
            && _state != JailorState.JailDelivery)
            return;

        ResumeNavObstacleAvoidanceAfterCarry();

        // The prisoner's PlayerHealth can already be gone here (disconnect / despawn mid-carry). Only the pose
        // restore below depends on it — clearing the carry flag must not, because leaving it set strands that
        // player's NetworkTransform on server authority forever and their owner can never move again.
        PlayerHealth ph = _targetHealth;
        Transform pt = ph != null ? ph.transform : (_carriedAvatar != null ? _carriedAvatar.transform : null);
        if (pt != null)
        {
            NetworkObject playerNo = pt.GetComponent<NetworkObject>();
            if (playerNo != null)
                playerNo.TryRemoveParent(true);

            if (_carryPreservedPlayerLossyScale.sqrMagnitude > 1e-8f)
                ApplyDesiredLossyScale(pt, _carryPreservedPlayerLossyScale);
        }

        if (_carriedAvatar != null)
        {
            _carriedAvatar.ServerSetCarriedByJailor(false);
            _carriedAvatar = null;
        }

        _carryPreservedPlayerLossyScale = Vector3.one;
        _suppressChaseUntil = Time.time + Mathf.Max(0.5f, postDropChaseCooldownSeconds);
        _grabAttachCompleted = false;
        _enteredCarrying = false;
        SetCarryingAnimatorBool(false);
        ClearTarget();
        _state = JailorState.Idle;
    }

    void GetCarriedPlayerWorldPose(out Vector3 worldPosition, out Quaternion worldRotation)
    {
        if (carryAttach == null)
        {
            worldPosition = transform.position;
            worldRotation = transform.rotation;
            return;
        }

        // Orientation stays upright and stable off the Jailor's yaw. The carry hand bone wobbles with the
        // run/torso animation (the spine is not in the held-arm mask), so tying the prisoner to
        // carryAttach.rotation swung it horizontally. Only the hand POSITION tracks the animated hand.
        Vector3 flatForward = transform.forward;
        flatForward.y = 0f;
        Quaternion baseYaw = flatForward.sqrMagnitude > 1e-4f
            ? Quaternion.LookRotation(flatForward.normalized, Vector3.up)
            : transform.rotation;
        worldRotation = baseYaw * Quaternion.Euler(carriedPlayerLocalEulerOffset);
        Vector3 nudge = worldRotation * carriedPlayerLocalPositionOffset;
        // playerRootToCarryAlignPointLocal is the body point (e.g. the mid-back) placed at the hand.
        worldPosition = carryAttach.position + nudge - worldRotation * playerRootToCarryAlignPointLocal;
    }

    /// <summary>
    /// Keeps the same visual size when parenting under a scaled hierarchy (avoids compounding localScale).
    /// </summary>
    static void ApplyDesiredLossyScale(Transform t, Vector3 desiredLossyScale)
    {
        if (t == null)
            return;

        Transform p = t.parent;
        if (p == null)
        {
            t.localScale = desiredLossyScale;
            return;
        }

        Vector3 pl = p.lossyScale;
        t.localScale = new Vector3(
            desiredLossyScale.x / Mathf.Max(Mathf.Abs(pl.x), 1e-6f),
            desiredLossyScale.y / Mathf.Max(Mathf.Abs(pl.y), 1e-6f),
            desiredLossyScale.z / Mathf.Max(Mathf.Abs(pl.z), 1e-6f));
    }

    public void OnServerHeardVoiceFrame(ulong speakerClientId)
    {
        if (!ShouldRunSimulation())
            return;

        if (!VoiceClientRegistry.TryGet(speakerClientId, out NetworkPlayerVoice voice)
            || voice == null)
            return;

        PlayerHealth health = voice.GetComponentInParent<PlayerHealth>();
        if (health == null || health.IsDead || ShouldJailorIgnorePlayer(health))
            return;

        float d = Vector3.Distance(transform.position, voice.transform.position);
        if (d > voiceHearRadius)
            return;

        if (Time.time < _suppressChaseUntil)
            return;

        if (IsLureHoldingAttention)
            return; // a decoy is still calling; a voice does not outrank it

        // Speech arrives 50 frames a second; re-aiming at the same spot that often only kept resetting the search.
        Vector3 voicePosition = voice.transform.position;
        if (Time.time < _nextVoiceInvestigateTime && (voicePosition - _lastVoiceInvestigatePoint).sqrMagnitude < 1f)
            return;
        _nextVoiceInvestigateTime = Time.time + VoiceInvestigateIntervalSeconds;
        _lastVoiceInvestigatePoint = voicePosition;

        SetInvestigationPoint(voicePosition);
    }

    const float VoiceInvestigateIntervalSeconds = 0.25f;
    float _nextVoiceInvestigateTime;
    Vector3 _lastVoiceInvestigatePoint;

    void RefreshTargetFromSightAndHearing()
    {
        if (_targetHealth != null && !_targetHealth.IsDead)
            return;

        if (Time.time < _suppressChaseUntil)
            return;

        PlayerHealth bestSeen = null;
        float bestSeenScore = float.MaxValue;
        Vector3 bestSoundPoint = Vector3.zero;
        float bestSoundScore = float.MaxValue;
        bool hasSoundPoint = false;

        int mask = detectionMask.value == 0 ? Physics.DefaultRaycastLayers : detectionMask.value;
        int hitCount = Physics.OverlapSphereNonAlloc(
            transform.position,
            Mathf.Max(detectionRadius, Mathf.Max(hearingRadius, Mathf.Max(voiceHearRadius, zombieNoiseHearRadius))),
            _detectionHits,
            mask,
            QueryTriggerInteraction.Ignore);

        for (int i = 0; i < hitCount; i++)
        {
            Collider hit = _detectionHits[i];
            _detectionHits[i] = null;
            if (hit == null)
                continue;

            PlayerHealth candidate = hit.GetComponentInParent<PlayerHealth>();
            if (candidate != null && !candidate.IsDead && !ShouldJailorIgnorePlayer(candidate))
            {
                float distance = Vector3.Distance(transform.position, candidate.transform.position);
                bool seen = distance <= detectionRadius
                    && IsWithinDetectionCone(candidate.transform.position)
                    && (!requireDetectionLineOfSight || HasDetectionLineOfSight(candidate));
                if (seen && distance < bestSeenScore)
                {
                    bestSeenScore = distance;
                    bestSeen = candidate;
                }

                bool heardSprint = distance <= hearingRadius && IsPlayerAudiblySprinting(candidate);
                if (heardSprint && distance < bestSoundScore)
                {
                    bestSoundScore = distance;
                    bestSoundPoint = candidate.transform.position;
                    hasSoundPoint = true;
                }
            }

            ZombieAI zombie = hit.GetComponentInParent<ZombieAI>();
            if (zombie != null && zombie.IsMakingNoiseForAi)
            {
                float distance = Vector3.Distance(transform.position, zombie.transform.position);
                if (distance <= zombieNoiseHearRadius && distance < bestSoundScore)
                {
                    bestSoundScore = distance;
                    bestSoundPoint = zombie.transform.position;
                    hasSoundPoint = true;
                }
            }
        }

        // Always run the registry pass, even when the overlap already saw someone. On the host the overlap only
        // finds the host's own player (a joined client's copy has its CharacterController off and its proxy on
        // Ignore Raycast), so skipping this whenever it found anyone made him pick the host over a nearer client.
        // The < bestSeenScore comparisons below keep whoever is genuinely nearest.
        IReadOnlyList<PlayerHealth> players = PlayerHealthRegistry.All;
        for (int i = 0; i < players.Count; i++)
        {
            PlayerHealth candidate = players[i];
            if (candidate == null || candidate.IsDead || ShouldJailorIgnorePlayer(candidate))
                continue;

            float distance = Vector3.Distance(transform.position, candidate.transform.position);
            if (distance > Mathf.Max(detectionRadius, hearingRadius))
                continue;

            bool seen = distance <= detectionRadius
                && IsWithinDetectionCone(candidate.transform.position)
                && (!requireDetectionLineOfSight || HasDetectionLineOfSight(candidate));
            if (seen && distance < bestSeenScore)
            {
                bestSeenScore = distance;
                bestSeen = candidate;
            }

            bool heardSprint = distance <= hearingRadius && IsPlayerAudiblySprinting(candidate);
            if (heardSprint && distance < bestSoundScore)
            {
                bestSoundScore = distance;
                bestSoundPoint = candidate.transform.position;
                hasSoundPoint = true;
            }
        }

        if (bestSeen == null)
        {
            IReadOnlyList<ZombieAI> zombies = ZombieAIRegistry.All;
            for (int i = 0; i < zombies.Count; i++)
            {
                ZombieAI zombie = zombies[i];
                if (zombie == null || !zombie.IsMakingNoiseForAi)
                    continue;

                float distance = Vector3.Distance(transform.position, zombie.transform.position);
                if (distance > zombieNoiseHearRadius || distance >= bestSoundScore)
                    continue;

                bestSoundScore = distance;
                bestSoundPoint = zombie.transform.position;
                hasSoundPoint = true;
            }
        }

        if (bestSeen != null)
        {
            AssignTarget(bestSeen);
            _hasInvestigationPoint = false;
            return;
        }

        // A sprint or a zombie only redirects him if no decoy currently owns his attention.
        if (hasSoundPoint && !IsLureHoldingAttention)
            SetInvestigationPoint(bestSoundPoint);
    }

    void AssignTarget(PlayerHealth health)
    {
        AchievementHooks.ServerEnemyTargeted(health);
        _targetHealth = health;
        _target = health.transform;
        _hasInvestigationPoint = false;
        _chaseLineOfSightLostSince = -1f;
        _lureHoldUntil = 0f; // he has eyes on a player now; the decoy's claim is void
    }

    void ClearTarget()
    {
        _target = null;
        _targetHealth = null;
        _chaseLineOfSightLostSince = -1f;
    }

    bool UpdateChaseLostLineOfSight()
    {
        if (_targetHealth == null || _targetHealth.IsDead)
            return false;

        if (HasDetectionLineOfSight(_targetHealth))
        {
            _chaseLineOfSightLostSince = -1f;
            return false;
        }

        if (_chaseLineOfSightLostSince < 0f)
        {
            _chaseLineOfSightLostSince = Time.time;
            return false;
        }

        if (Time.time - _chaseLineOfSightLostSince < Mathf.Max(0.05f, chaseLoseLineOfSightSeconds))
            return false;

        Vector3 lastKnownPosition = _target.position;
        SetInvestigationPoint(lastKnownPosition);
        ClearTarget();
        EnterInvestigating();
        return true;
    }

    /// <summary>
    /// Vision-cone gate for SIGHT acquisition only — hearing (sprint/voice/zombie noise) still works from any
    /// direction, so players can sneak behind. Points within arm's reach always register (you bumped into him).
    /// </summary>
    bool IsWithinDetectionCone(Vector3 worldPoint)
    {
        if (detectionFovHalfAngleDegrees >= 179.5f)
            return true;

        Vector3 toPoint = worldPoint - transform.position;
        toPoint.y = 0f;
        if (toPoint.sqrMagnitude <= 0.6f * 0.6f)
            return true;

        Vector3 forward = transform.forward;
        forward.y = 0f;
        if (forward.sqrMagnitude < 1e-4f)
            return true;

        return Vector3.Angle(forward, toPoint) <= detectionFovHalfAngleDegrees;
    }

    static bool IsPlayerAudiblySprinting(PlayerHealth playerHealth)
    {
        if (playerHealth == null)
            return false;

        NetworkPlayerAvatar avatar = playerHealth.GetComponent<NetworkPlayerAvatar>();
        if (avatar != null && avatar.IsSpawned)
            return avatar.AudiblySprintingForAi;

        PlayerController pc = playerHealth.GetComponent<PlayerController>();
        return pc != null && pc.IsAudiblySprintingForAi;
    }

    bool HasDetectionLineOfSight(PlayerHealth targetHealth)
    {
        return HasLineOfSightToTarget(targetHealth, detectionLineOfSightMask, detectionLineOfSightHeight, Vector3.zero);
    }

    bool HasLineOfSightToTarget(PlayerHealth targetHealth, LayerMask lineOfSightMask, float lineOfSightHeight, Vector3 originOffset)
    {
        if (targetHealth == null)
            return false;

        Vector3 origin = transform.position + Vector3.up * lineOfSightHeight + originOffset;
        Vector3 targetPoint = targetHealth.transform.position + Vector3.up * lineOfSightHeight;
        Vector3 toTarget = targetPoint - origin;
        float distanceToTarget = toTarget.magnitude;
        if (distanceToTarget <= 0.001f)
            return true;

        int rayMask = lineOfSightMask.value == 0 ? Physics.DefaultRaycastLayers : lineOfSightMask.value;
        int hitCount = Physics.RaycastNonAlloc(
            origin,
            toTarget / distanceToTarget,
            _lineOfSightHits,
            distanceToTarget,
            rayMask,
            QueryTriggerInteraction.Ignore);
        if (hitCount == 0)
            return true;

        System.Array.Sort(_lineOfSightHits, 0, hitCount, RaycastHitDistanceComparer.Instance);
        for (int i = 0; i < hitCount; i++)
        {
            RaycastHit hit = _lineOfSightHits[i];
            _lineOfSightHits[i] = default;

            if (hit.transform == null)
                continue;

            if (hit.transform == transform || hit.transform.IsChildOf(transform))
                continue;

            return hit.transform == targetHealth.transform || hit.transform.IsChildOf(targetHealth.transform);
        }

        return true;
    }

    Vector3 UpdateChase()
    {
        if (_target == null)
        {
            EnterIdle();
            return Vector3.zero;
        }

        float moveSpeed = alwaysRunWhenChasing ? runSpeed : walkSpeed;
        _intendedMoveSpeed = moveSpeed;

        if (!TrySnapToNavMesh())
            return Vector3.zero;

        navMeshAgent.isStopped = false;
        navMeshAgent.speed = moveSpeed;
        navMeshAgent.stoppingDistance = 0.5f;

        if (!TryGetTargetDestination(out Vector3 destination))
            return Vector3.zero;

        // Never re-issue while a path is still computing — SetDestination cancels the async
        // computation, and with the chased player moving more than destinationRefreshMinDistance
        // most frames this refresh otherwise fires every frame, so any route long enough to need
        // more than one frame would never finish and the chase would stall.
        bool shouldRefreshDestination =
            !navMeshAgent.pathPending
            && (Time.time >= _nextDestinationRefreshTime
                || (destination - _lastPathDestination).sqrMagnitude
                    >= destinationRefreshMinDistance * destinationRefreshMinDistance);

        if (shouldRefreshDestination)
        {
            if (!navMeshAgent.SetDestination(destination))
            {
                _nextDestinationRefreshTime = Time.time + Mathf.Max(0.02f, destinationRefreshInterval);
                return Vector3.zero;
            }

            _lastPathDestination = destination;
            _nextDestinationRefreshTime = Time.time + Mathf.Max(0.02f, destinationRefreshInterval);
        }

        Vector3 desiredVelocity = navMeshAgent.velocity.sqrMagnitude > 0.0001f
            ? navMeshAgent.velocity
            : navMeshAgent.desiredVelocity;
        desiredVelocity.y = 0f;
        if (desiredVelocity.sqrMagnitude > moveSpeed * moveSpeed)
            desiredVelocity = desiredVelocity.normalized * moveSpeed;

        // Lean the path-following velocity toward the centre of the hall so the body doesn't clip corners.
        desiredVelocity = ApplyChaseCorridorCentering(desiredVelocity);

        return desiredVelocity;
    }

    /// <summary>
    /// Biases the chase velocity toward the centre of the corridor. The baked NavMesh path string-pulls tight
    /// against inside corners; with the Jailor's body wider than the baked clearance, that line clips the wall
    /// and the CharacterController hangs for a beat. Probing left/right at the body and a look-ahead point and
    /// leaning toward whichever side has more room keeps speed constant, so the Jailor still closes on the
    /// target — just down the middle of the hall.
    /// </summary>
    Vector3 ApplyChaseCorridorCentering(Vector3 desiredVelocity)
    {
        if (!chaseCenterInCorridor)
            return desiredVelocity;

        Vector3 flat = desiredVelocity;
        flat.y = 0f;
        float speed = flat.magnitude;
        if (speed < 0.05f)
            return desiredVelocity;

        Vector3 dir = flat / speed;
        Vector3 right = Vector3.Cross(Vector3.up, dir);
        if (right.sqrMagnitude < 1e-4f)
            return desiredVelocity;
        right.Normalize();

        float jailorRadius = 0.5f;
        if (characterController != null)
        {
            float lossy = Mathf.Max(transform.lossyScale.x, transform.lossyScale.z);
            jailorRadius = characterController.radius * Mathf.Max(0.01f, lossy);
        }

        float probe = jailorRadius + Mathf.Max(0f, chaseWallSideClearance);
        // Walls/props only — don't steer away from the player or other actors (we WANT to reach the player).
        int mask = Physics.DefaultRaycastLayers & ~_chaseWallIgnoreLayers;

        float leftClear = probe;
        float rightClear = probe;
        AccumulateSideClearance(transform.position, right, probe, mask, ref leftClear, ref rightClear);
        if (chaseWallLookAhead > 0.01f)
            AccumulateSideClearance(
                transform.position + dir * chaseWallLookAhead, right, probe, mask, ref leftClear, ref rightClear);

        float imbalance = rightClear - leftClear; // + => more room to the right
        if (Mathf.Abs(imbalance) < 0.01f)
            return desiredVelocity;

        float lateral = Mathf.Clamp(imbalance / probe, -1f, 1f) * chaseCenterSteerStrength;
        Vector3 steered = dir + right * lateral;
        if (steered.sqrMagnitude < 1e-4f)
            return desiredVelocity;

        return steered.normalized * speed; // keep full speed, just biased toward the open side
    }

    /// <summary>
    /// Casts a left and right ray from <paramref name="origin"/> (lifted to the probe height) and records the
    /// nearest wall distance on each side, so the closer wall pulls the Jailor away from it.
    /// </summary>
    void AccumulateSideClearance(Vector3 origin, Vector3 right, float probe, int mask, ref float leftClear, ref float rightClear)
    {
        origin += Vector3.up * Mathf.Max(0f, chaseWallProbeHeight);

        if (Physics.Raycast(origin, right, out RaycastHit rightHit, probe, mask, QueryTriggerInteraction.Ignore))
            rightClear = Mathf.Min(rightClear, rightHit.distance);

        if (Physics.Raycast(origin, -right, out RaycastHit leftHit, probe, mask, QueryTriggerInteraction.Ignore))
            leftClear = Mathf.Min(leftClear, leftHit.distance);
    }

    void EnterIdle()
    {
        if (_state == JailorState.Idle && _target == null)
            return;

        _state = JailorState.Idle;
        ClearTarget();
        _hasPatrolDestination = false;
        _patrolStuckAccumulatedTime = 0f;
        _propStuckAccumulatedTime = 0f;

        if (navMeshAgent != null && navMeshAgent.isOnNavMesh)
        {
            navMeshAgent.isStopped = true;
            ClearAgentPath();
        }

        _horizontalVelocity = Vector3.zero;
        _intendedMoveSpeed = 0f;
        _nextDestinationRefreshTime = 0f;
    }

    void EnterChase()
    {
        _hasPatrolDestination = false;
        _patrolStuckAccumulatedTime = 0f;
        _hasInvestigationPoint = false;
        _state = JailorState.Chase;
    }

    /// <summary>
    /// Longest an investigation walk-in may take before he searches where he stands. Generous on purpose: he walks
    /// at patrol speed to points up to ~33 m away (an outrun target's last-known position), and a maze route there
    /// can honestly take 20+ s. The partial-path test in UpdateInvestigating is the real fix; this only backstops it.
    /// </summary>
    const float InvestigationApproachTimeoutSeconds = 30f;

    /// <summary>
    /// Re-path interval toward an investigation point that has not moved (a moved point re-paths at once). The chase
    /// rate (destinationRefreshInterval, 0.1 s) re-requested the same unreachable point so often that the multi-frame
    /// partial-path search was nearly always still pending, and the dead-end test in UpdateInvestigating only got a
    /// frame to run by luck — he stood at a keyed door for seconds before giving up. The agent re-paths on its own
    /// if its path is invalidated.
    /// </summary>
    const float InvestigationRepathSeconds = 1f;

    float _investigationApproachGiveUpTime;

    void SetInvestigationPoint(Vector3 worldPoint)
    {
        _investigationPoint = worldPoint;
        _hasInvestigationPoint = true;
        _investigationApproachGiveUpTime = Time.time + InvestigationApproachTimeoutSeconds;
        _isLingerAtInvestigationPoint = false;
        _investigationLingerEndTime = 0f;
        _hasInvestigationSearchDestination = false;
        _investigationSearchDestination = Vector3.zero;
        // Run speed belongs to the LURE, not to investigating in general. Every other caller of this
        // (heard a sprint, heard a zombie, lost a chase target) must go back to walking pace, or a decoy
        // thrown earlier leaves him sprinting to the player's sprint noise forever after.
        _investigationSpeedOverride = 0f;
    }

    // ----- ILurableEnemy (decoy grenade) -----

    /// <summary>
    /// Set by a decoy lure so he RUNS to the noise instead of strolling. Cleared the moment he arrives,
    /// so the linger/search that follows happens at the normal unhurried patrol pace. Mirrors the Clown.
    /// </summary>
    float _investigationSpeedOverride;

    /// <summary>Approach speed while Investigating: the lure override if one is set, else normal patrol.</summary>
    float InvestigationMoveSpeed => _investigationSpeedOverride > 0.01f ? _investigationSpeedOverride : patrolSpeed;

    /// <summary>Slightly longer than the decoy pulse interval, so a live decoy holds continuously.</summary>
    const float LureHoldSeconds = 2.5f;

    float _lureHoldUntil;

    /// <summary>
    /// True while a decoy has a live claim on his attention. Ordinary noise — a sprint, a zombie, a
    /// voice — must NOT steal the investigation point from a decoy that is still calling, otherwise
    /// throwing one and then running hands him your exact position and the item works backwards.
    /// Actually SEEING a player still overrides everything: that goes through AssignTarget into Chase,
    /// never through the sound paths this gates.
    /// </summary>
    bool IsLureHoldingAttention => Time.time < _lureHoldUntil;

    /// <summary>
    /// Chasing, grabbing, carrying or delivering: all of these are "he already has a player", and a decoy
    /// must not rescue them. Delivery counts — he is mid-errand with a prisoner and interrupting it would
    /// strand the carry state machine.
    /// </summary>
    public bool IsPursuingPlayer =>
        _state == JailorState.Chase
        || _state == JailorState.Grabbing
        || _state == JailorState.Carrying
        || _state == JailorState.JailDelivery;

    public Vector3 LureListenPosition => transform.position;

    /// <summary>A decoy grenade went off within earshot — run to it and search around for a while.</summary>
    public void LureToNoise(Vector3 worldPoint)
    {
        if (IsPursuingPlayer)
            return;

        // Claim his attention first, on BOTH paths below, so the claim is refreshed even once he has
        // arrived and is only topping up his linger.
        _lureHoldUntil = Time.time + LureHoldSeconds;

        // Already loitering on the spot: just top the linger up so he keeps milling around the decoy
        // rather than restarting the walk-in from wherever he happens to be standing.
        if (_state == JailorState.Investigating && _isLingerAtInvestigationPoint
            && (worldPoint - _investigationPoint).sqrMagnitude
                <= investigationArrivalDistance * investigationArrivalDistance)
        {
            _investigationLingerEndTime = Time.time + Mathf.Max(0f, investigationLingerSeconds);
            return;
        }

        // Order matters: SetInvestigationPoint clears the override, so arm it afterwards.
        SetInvestigationPoint(worldPoint);
        _investigationSpeedOverride = Mathf.Max(0.01f, runSpeed);
        EnterInvestigating();
    }

    /// <summary>Standing still and searching with his eyes; false the moment anything else takes him over.</summary>
    bool IsLookingAround =>
        _state == JailorState.Investigating
        && _hasInvestigationPoint
        && _isLingerAtInvestigationPoint
        && Time.time < _investigationLookUntil;

    /// <summary>Starts a look around if enough of the search is left to be worth stopping for.</summary>
    bool TryBeginLookingAround()
    {
        float until = Mathf.Min(Time.time + investigationLookSeconds, _investigationLingerEndTime);
        if (until - Time.time < Mathf.Max(0.1f, investigationMinLookSeconds))
            return false;

        _investigationLookUntil = until;
        return true;
    }

    void EnterInvestigating()
    {
        if (_state != JailorState.Investigating)
            _state = JailorState.Investigating;
        _chaseLineOfSightLostSince = -1f;

        _intendedMoveSpeed = InvestigationMoveSpeed;
        if (!TrySnapToNavMesh())
            return;
        if (navMeshAgent == null || !navMeshAgent.isOnNavMesh)
            return;

        navMeshAgent.isStopped = false;
        navMeshAgent.speed = InvestigationMoveSpeed;
        navMeshAgent.stoppingDistance = Mathf.Max(0.2f, investigationArrivalDistance);
        if (_isLingerAtInvestigationPoint)
        {
            navMeshAgent.isStopped = false;
            navMeshAgent.speed = patrolSpeed;
            navMeshAgent.stoppingDistance = Mathf.Max(0.2f, patrolArrivalDistance * 0.7f);
        }
    }

    Vector3 UpdateInvestigating()
    {
        _intendedMoveSpeed = InvestigationMoveSpeed;
        if (!_hasInvestigationPoint || !TrySnapToNavMesh() || navMeshAgent == null || !navMeshAgent.isOnNavMesh)
            return Vector3.zero;

        navMeshAgent.isStopped = false;
        navMeshAgent.speed = InvestigationMoveSpeed;
        navMeshAgent.stoppingDistance = Mathf.Max(0.2f, investigationArrivalDistance);

        if (_isLingerAtInvestigationPoint)
        {
            if (Time.time >= _investigationLingerEndTime)
            {
                _isLingerAtInvestigationPoint = false;
                _hasInvestigationPoint = false;
                _hasInvestigationSearchDestination = false;
                _investigationLookUntil = float.NegativeInfinity;
                EnterPatrol();
                return Vector3.zero;
            }

            // Stands and looks around, then moves on to another corner of the search area and looks again.
            if (IsLookingAround)
            {
                navMeshAgent.isStopped = true;
                _intendedMoveSpeed = 0f;
                return Vector3.zero;
            }

            // Shorter than the arrival test below: with the approach's stopping distance the agent brakes before
            // it ever counts as arrived, and he would stand at the first search point for the whole search.
            navMeshAgent.stoppingDistance = Mathf.Max(0.2f, patrolArrivalDistance * 0.5f);

            if (!_hasInvestigationSearchDestination)
            {
                if (!TryPickInvestigationSearchDestination(out Vector3 firstSearchPoint))
                    return Vector3.zero;
                _investigationSearchDestination = firstSearchPoint;
                _hasInvestigationSearchDestination = true;
                navMeshAgent.SetDestination(_investigationSearchDestination);
            }
            else if (!navMeshAgent.pathPending
                && (!navMeshAgent.hasPath
                    || navMeshAgent.pathStatus == NavMeshPathStatus.PathInvalid
                    || navMeshAgent.pathStatus == NavMeshPathStatus.PathPartial
                    || navMeshAgent.remainingDistance <= Mathf.Max(0.4f, patrolArrivalDistance * 0.8f)))
            {
                if (TryBeginLookingAround())
                {
                    _hasInvestigationSearchDestination = false;
                    navMeshAgent.isStopped = true;
                    ClearAgentPath();
                    _intendedMoveSpeed = 0f;
                    return Vector3.zero;
                }

                if (TryPickInvestigationSearchDestination(out Vector3 nextSearchPoint))
                {
                    _investigationSearchDestination = nextSearchPoint;
                    navMeshAgent.SetDestination(_investigationSearchDestination);
                }
            }

            Vector3 searchVelocity = navMeshAgent.velocity.sqrMagnitude > 0.0001f
                ? navMeshAgent.velocity
                : navMeshAgent.desiredVelocity;
            searchVelocity.y = 0f;
            if (searchVelocity.sqrMagnitude > patrolSpeed * patrolSpeed)
                searchVelocity = searchVelocity.normalized * patrolSpeed;
            return searchVelocity;
        }

        Vector3 targetPoint = _investigationPoint;
        if (NavMesh.SamplePosition(targetPoint, out NavMeshHit hit, Mathf.Max(0.5f, targetNavMeshSampleRadius), NavMesh.AllAreas))
            targetPoint = hit.position;
        if (IsSealedJailInteriorDestination(targetPoint))
        {
            _hasInvestigationPoint = false;
            _isLingerAtInvestigationPoint = false;
            _hasInvestigationSearchDestination = false;
            EnterPatrol();
            return Vector3.zero;
        }

        bool shouldRefreshDestination =
            !navMeshAgent.pathPending
            && (Time.time >= _nextDestinationRefreshTime
                || (targetPoint - _lastPathDestination).sqrMagnitude
                    >= destinationRefreshMinDistance * destinationRefreshMinDistance);

        if (shouldRefreshDestination)
        {
            navMeshAgent.SetDestination(targetPoint);
            _lastPathDestination = targetPoint;
            _nextDestinationRefreshTime = Time.time + Mathf.Max(destinationRefreshInterval, InvestigationRepathSeconds);
        }

        Vector3 flatSelf = transform.position;
        flatSelf.y = 0f;
        Vector3 flatDest = targetPoint;
        flatDest.y = 0f;
        // A point on a NavMesh island (the MG_Start room behind its keyed door, the exit cab — keyed and cab leaves
        // bake as walls) is never reached: the agent stops at the end of its partial path, outside the arrival
        // radius, and with no speed left the prop-stuck watchdog never fires either, so he used to stand there until
        // the next noise. The end of a partial path counts as arriving, and an approach that still hasn't arrived
        // after InvestigationApproachTimeoutSeconds searches where it is. Never judged on the frame a path was just
        // requested, whose desiredVelocity can still describe the previous path.
        bool pathDeadEnd = !shouldRefreshDestination
            && !navMeshAgent.pathPending
            && navMeshAgent.pathStatus != NavMeshPathStatus.PathComplete
            && navMeshAgent.desiredVelocity.sqrMagnitude < 0.04f;
        if (Vector3.Distance(flatSelf, flatDest) <= investigationArrivalDistance
            || pathDeadEnd
            || Time.time >= _investigationApproachGiveUpTime)
        {
            _isLingerAtInvestigationPoint = true;
            _investigationLingerEndTime = Time.time + Mathf.Max(0f, investigationLingerSeconds);
            _investigationSpeedOverride = 0f; // arrived; linger/search at the normal patrol pace
            TryBeginLookingAround();
            navMeshAgent.isStopped = true;
            ClearAgentPath();
            return Vector3.zero;
        }

        float approachSpeed = InvestigationMoveSpeed;
        Vector3 desiredVelocity = navMeshAgent.velocity.sqrMagnitude > 0.0001f
            ? navMeshAgent.velocity
            : navMeshAgent.desiredVelocity;
        desiredVelocity.y = 0f;
        if (desiredVelocity.sqrMagnitude > approachSpeed * approachSpeed)
            desiredVelocity = desiredVelocity.normalized * approachSpeed;
        return desiredVelocity;
    }

    bool TryPickInvestigationSearchDestination(out Vector3 destination)
    {
        destination = _investigationPoint;
        float radius = Mathf.Max(1f, investigationSearchRadius);
        float minDistance = Mathf.Max(0.2f, investigationSearchMinWaypointDistance);
        int attempts = Mathf.Max(4, investigationSearchSampleAttempts);

        for (int i = 0; i < attempts; i++)
        {
            Vector2 sample2 = Random.insideUnitCircle * radius;
            Vector3 raw = _investigationPoint + new Vector3(sample2.x, 0f, sample2.y);
            if (!NavMesh.SamplePosition(raw, out NavMeshHit hit, Mathf.Max(1f, radius * 0.8f), NavMesh.AllAreas))
                continue;

            Vector3 flatDelta = hit.position - transform.position;
            flatDelta.y = 0f;
            if (flatDelta.magnitude < minDistance)
                continue;

            if (IsSealedJailInteriorDestination(hit.position))
                continue;

            if (!TryHasReasonablePatrolPath(hit.position))
                continue;

            destination = hit.position;
            return true;
        }

        if (NavMesh.SamplePosition(_investigationPoint, out NavMeshHit centerHit, Mathf.Max(1f, radius), NavMesh.AllAreas))
        {
            if (IsSealedJailInteriorDestination(centerHit.position))
                return false;

            destination = centerHit.position;
            return true;
        }

        return false;
    }

    void ApplyMovement(Vector3 desiredHorizontalVelocity)
    {
        if (characterController == null)
            return;

        _positionBeforeCharacterMove = transform.position;

        bool grounded = characterController.isGrounded;
        if (grounded && _verticalVelocity.y < 0f)
            _verticalVelocity.y = -groundedStickDown;

        _horizontalVelocity = desiredHorizontalVelocity;
        _verticalVelocity.y += gravity * Time.deltaTime;

        Vector3 motion = _horizontalVelocity * Time.deltaTime;
        motion.y = _verticalVelocity.y * Time.deltaTime;
        characterController.Move(motion);

        if (navMeshAgent != null && navMeshAgent.enabled)
            navMeshAgent.nextPosition = transform.position;

        // Stepping out of a swing arc he keeps his eyes (and the prisoner on his arm) on the cell door instead of
        // turning his back on it for a two-step retreat.
        Vector3 horizontalDirection = _faceJailDoorWhileClearingSwing
            ? _jailDoorSwingCenter - transform.position
            : _horizontalVelocity;
        horizontalDirection.y = 0f;
        if (horizontalDirection.sqrMagnitude > 0.0001f)
        {
            Quaternion targetRotation = Quaternion.LookRotation(horizontalDirection.normalized);
            transform.rotation = Quaternion.RotateTowards(
                transform.rotation,
                targetRotation,
                rotationSpeed * Time.deltaTime);
        }

        if (ShouldDetectPropStuck() && Time.time >= _nextPropStuckRecoveryTime)
        {
            Vector3 desiredFlat = desiredHorizontalVelocity;
            desiredFlat.y = 0f;
            float desiredMag = desiredFlat.magnitude;

            Vector3 movedFlat = transform.position - _positionBeforeCharacterMove;
            movedFlat.y = 0f;
            float dt = Mathf.Max(Time.deltaTime, 0.0001f);
            float actualMag = movedFlat.magnitude / dt;

            if (desiredMag >= propStuckDesiredSpeedThreshold && actualMag <= propStuckActualSpeedThreshold)
                _propStuckAccumulatedTime += Time.deltaTime;
            else
                _propStuckAccumulatedTime = 0f;

            if (_propStuckAccumulatedTime >= propStuckAccumulateSeconds)
            {
                if (TryRecoverFromPropStuck())
                {
                    _propStuckAccumulatedTime = 0f;
                    _nextPropStuckRecoveryTime = Time.time + Mathf.Max(0.1f, propStuckRecoveryCooldown);
                }
                else
                    _propStuckAccumulatedTime = 0f;
            }
        }
        else
            _propStuckAccumulatedTime = 0f;
    }

    void UpdateAnimatorParameters()
    {
        if (animator == null)
            return;

        if (!_hasSpeedParameter || !_hasGroundedParameter || !_hasVerticalVelocityParameter)
        {
            if (!_loggedMissingAnimatorParams)
            {
                string controllerName = animator.runtimeAnimatorController != null
                    ? animator.runtimeAnimatorController.name
                    : "(none)";
                Debug.LogWarning(
                    $"[JailorAI] Animator controller '{controllerName}' is missing required parameters " +
                    $"('{speedParameter}' float, '{groundedParameter}' bool, '{verticalVelocityParameter}' float). " +
                    "Jailor movement animation sync is disabled until those parameters exist.",
                    this);
                _loggedMissingAnimatorParams = true;
            }
            return;
        }

        if (!_hasJumpTriggerParameter && !_loggedMissingJumpTriggerParam)
        {
            string controllerName = animator.runtimeAnimatorController != null
                ? animator.runtimeAnimatorController.name
                : "(none)";
            Debug.LogWarning(
                $"[JailorAI] Animator controller '{controllerName}' is missing optional trigger parameter '{jumpTriggerParameter}'. " +
                "Pit jump traversal will still move, but the jump animation will not play.",
                this);
            _loggedMissingJumpTriggerParam = true;
        }

        // Grabbing keeps its real speed: the reach is upper-body only, so the legs run while he lunges.
        float horizontal = new Vector3(_horizontalVelocity.x, 0f, _horizontalVelocity.z).magnitude;
        if (_state == JailorState.Idle
            || (_state == JailorState.JailDelivery && _jailDeliveryPhase != JailDeliveryPhase.ExitingCell))
            horizontal = 0f;

        float targetNormalized = runSpeed > 0.001f ? Mathf.Clamp01(horizontal / runSpeed) : 0f;
        if (targetNormalized < idleSpeedDeadZone)
            targetNormalized = 0f;
        if (alwaysRunWhenChasing
            && _state == JailorState.Chase
            && _targetHealth != null
            && targetNormalized > 0.08f)
            targetNormalized = 1f;

        if (_state == JailorState.Carrying && targetNormalized > 0.08f)
            targetNormalized = Mathf.Max(targetNormalized, 0.85f);

        if (animatorSpeedLerp <= 0f)
            _smoothedAnimSpeed = targetNormalized;
        else
        {
            float t = animatorSpeedLerp * Time.deltaTime;
            _smoothedAnimSpeed = Mathf.Lerp(_smoothedAnimSpeed, targetNormalized, 1f - Mathf.Exp(-t));
        }

        animator.SetFloat(speedParameter, _smoothedAnimSpeed);
        animator.SetBool(groundedParameter, characterController != null && characterController.isGrounded);
        animator.SetFloat(verticalVelocityParameter, _verticalVelocity.y);
        UpdateActionAnimatorParameters(horizontal);
    }

    /// <summary>
    /// Everything below is read off the current state each frame rather than set at the start and end of an action,
    /// so no abort path (flash, death, disconnect, a new sighting) can leave one of them stuck. Bools and floats
    /// replicate through <see cref="ServerNetworkAnimator"/> and are restored for late joiners, triggers are not.
    /// </summary>
    void UpdateActionAnimatorParameters(float horizontalSpeed)
    {
        bool blinded = IsBlinded && !_isTraversingOffMeshJump; // a leap is finished first
        if (_hasBlindedParameter)
            animator.SetBool(blindedBoolParameter, blinded);
        if (_hasReelingParameter)
            animator.SetBool(reelingBoolParameter, blinded && Time.time < _flashRecoilUntil);
        if (_hasSearchingParameter)
            animator.SetBool(searchingBoolParameter, !blinded && IsLookingAround);
        if (_hasPuttingDownParameter)
            animator.SetBool(
                puttingDownBoolParameter,
                !blinded && _state == JailorState.JailDelivery && _jailDeliveryPhase == JailDeliveryPhase.PuttingDown);

        if (!_hasGaitRateParameter)
            return;
        float clipSpeed = blinded ? staggerClipSpeed
            : _state == JailorState.Carrying ? carryClipSpeed
            : MoveClipSpeed();
        // Steps of 0.05: he is never at exactly the clip's speed, and every change of the value goes over the network.
        if (Time.time < _jumpLandingRunUntil)
            clipSpeed = jumpLandingSpeed; // the end of the jump clip is still playing
        float rate = _isTraversingOffMeshJump
            ? jumpClipLandingSeconds / Mathf.Max(0.1f, _offMeshJumpActiveDuration)
            : horizontalSpeed / Mathf.Max(0.1f, clipSpeed) * StrideRateTowardsPit();
        rate = Mathf.Round(Mathf.Clamp(rate, 0.45f, 1.35f) * 20f) / 20f;
        animator.SetFloat(gaitRateParameter, rate);
    }

    static readonly float[] NavMeshSnapRadiiDefault = { 2f, 6f, 12f };
    static readonly float[] NavMeshSnapRadiiAggressive = { 3f, 8f, 16f, 24f, 48f };

    /// <summary>Pushes agent back onto NavMesh after pits / physics pushes (skipped during scripted off-mesh jumps).</summary>
    void RecoverNavMeshIfOffMesh()
    {
        if (_isTraversingOffMeshJump || navMeshAgent == null || !navMeshAgent.enabled || navMeshAgent.isOnNavMesh)
            return;

        TryWarpToNearestNavMesh(NavMeshSnapRadiiAggressive);
    }

    /// <summary>
    /// Defends against the case where the Jailor falls into a pit but lands on a tiny NavMesh island —
    /// <see cref="RecoverNavMeshIfOffMesh"/> skips while <c>isOnNavMesh</c> is true and the pit's KillZone trigger may not reach him.
    /// Compares his Y to the nearest rim NavMesh point; if he stays meaningfully below it without moving, warp him out.
    /// </summary>
    void UpdatePitStuckWatchdog()
    {
        if (_isTraversingOffMeshJump
            || _state == JailorState.Grabbing
            || _state == JailorState.JailDelivery
            || navMeshAgent == null
            || !navMeshAgent.enabled)
        {
            _pitStuckAccumulatedTime = 0f;
            return;
        }

        if (Time.time < _nextPitStuckCheckTime)
            return;
        _nextPitStuckCheckTime = Time.time + Mathf.Max(0.05f, pitStuckCheckInterval);

        Vector3 origin = transform.position + Vector3.up * Mathf.Max(1f, pitStuckVerticalSearchHeight);
        NavMeshHit hit = default;
        bool sampled = false;
        if (pitStuckSampleRadii != null)
        {
            for (int i = 0; i < pitStuckSampleRadii.Length; i++)
            {
                float radius = pitStuckSampleRadii[i];
                if (radius <= 0f)
                    continue;
                if (NavMesh.SamplePosition(origin, out hit, radius, NavMesh.AllAreas))
                {
                    sampled = true;
                    break;
                }
            }
        }

        if (!sampled)
        {
            _pitStuckAccumulatedTime = 0f;
            return;
        }

        float drop = hit.position.y - transform.position.y;
        Vector3 horizontalVelocity = navMeshAgent.velocity;
        horizontalVelocity.y = 0f;
        float horizontalSpeed = horizontalVelocity.magnitude;

        if (drop >= pitStuckBelowNavMeshThreshold && horizontalSpeed <= pitStuckLowSpeedThreshold)
            _pitStuckAccumulatedTime += Mathf.Max(0.05f, pitStuckCheckInterval);
        else
            _pitStuckAccumulatedTime = 0f;

        if (_pitStuckAccumulatedTime < pitStuckAccumulateSeconds || Time.time < _nextPitStuckRescueTime)
            return;

        Vector3 safePosition = hit.position + Vector3.up * Mathf.Max(0f, pitStuckRescueLift);
        NotifyRescuedFromPitWarp(safePosition);
        _pitStuckAccumulatedTime = 0f;
        _nextPitStuckRescueTime = Time.time + Mathf.Max(0.25f, pitStuckRescueCooldown);
    }

    bool TrySnapToNavMesh()
    {
        return TryWarpToNearestNavMesh(NavMeshSnapRadiiDefault);
    }

    bool TryWarpToNearestNavMesh(float[] radii)
    {
        if (navMeshAgent == null || !navMeshAgent.enabled)
            return false;

        if (navMeshAgent.isOnNavMesh)
            return true;

        if (radii == null || radii.Length == 0)
            return false;

        Vector3 basePos = transform.position;
        Vector3[] verticalOrigins =
        {
            basePos,
            basePos + Vector3.up * 4f,
            basePos + Vector3.up * 10f,
        };

        for (int o = 0; o < verticalOrigins.Length; o++)
        {
            Vector3 origin = verticalOrigins[o];
            for (int i = 0; i < radii.Length; i++)
            {
                if (!NavMesh.SamplePosition(origin, out NavMeshHit hit, radii[i], NavMesh.AllAreas))
                    continue;

                bool ccWasEnabled = characterController != null && characterController.enabled;
                if (characterController != null)
                    characterController.enabled = false;

                navMeshAgent.Warp(hit.position);

                if (characterController != null)
                    characterController.enabled = ccWasEnabled;

                if (navMeshAgent.isOnNavMesh)
                {
                    _verticalVelocity.y = Mathf.Min(_verticalVelocity.y, 0f);
                    navMeshAgent.nextPosition = transform.position;
                    return true;
                }
            }
        }

        return false;
    }

    bool TryGetTargetDestination(out Vector3 destination)
    {
        destination = Vector3.zero;
        if (_target == null)
            return false;

        if (NavMesh.SamplePosition(_target.position, out NavMeshHit hit, targetNavMeshSampleRadius, NavMesh.AllAreas))
        {
            destination = hit.position;
            return true;
        }

        destination = _target.position;
        return true;
    }

    void EnsureEnemyAndJailorLayerSetup()
    {
        int jailorLayer = LayerMask.NameToLayer(JailorLayerName);
        if (jailorLayer >= 0 && gameObject.layer != jailorLayer)
            gameObject.layer = jailorLayer;

        if (s_HasConfiguredEnemyJailorCollision)
            return;

        int enemyLayer = LayerMask.NameToLayer(EnemyLayerName);
        if (enemyLayer < 0 || jailorLayer < 0)
        {
            Debug.LogWarning(
                $"[{nameof(JailorAI)}] Missing layer setup for '{EnemyLayerName}' or '{JailorLayerName}'. " +
                "Add both layers in Project Settings > Tags and Layers so Jailor and zombies do not collide.",
                this);
            return;
        }

        Physics.IgnoreLayerCollision(enemyLayer, jailorLayer, true);
        s_HasConfiguredEnemyJailorCollision = true;
    }

    sealed class RaycastHitDistanceComparer : IComparer<RaycastHit>
    {
        public static readonly RaycastHitDistanceComparer Instance = new();

        public int Compare(RaycastHit a, RaycastHit b) => a.distance.CompareTo(b.distance);
    }
}
