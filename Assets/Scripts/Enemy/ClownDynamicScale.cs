using Unity.Netcode;
using UnityEngine;

/// <summary>
/// Grows the carnival Clown the closer it gets to the player it is chasing and makes it hunch / tuck its
/// limbs so it stays crammed inside tight hallways. Server-authoritative: the server computes a scale
/// multiplier, a spine "hunch" amount and a lateral "squeeze" amount, replicates them as
/// <see cref="NetworkVariable{T}"/>s, and every instance applies the same visual in <see cref="LateUpdate"/>.
///
/// Design notes:
/// - Scaling the ROOT uniformly scales the CharacterController capsule too. Its bottom sits exactly at the
///   mesh soles (center.y - height/2), and <see cref="ClownAI"/>'s gravity/grounding keeps that capsule
///   bottom resting on the floor every frame, so the feet stay planted at any scale for free. The larger
///   collider also makes the big Clown physically fill / collide with the hallway walls.
/// - The hunch and arm tuck are applied as ADDITIVE rotation deltas on the Mixamo bones AFTER the
///   Animator has run, so locomotion still plays underneath (at amount 0 the deltas are identity).
/// - Runs before everything else that touches his pose (see the execution order): the foot scripts have to see the
///   size this frame is drawn at, or a planted foot slides while he grows.
/// - Scale is clamped so the head can always be ducked under the detected ceiling, guaranteeing nothing
///   pokes through it even mid-growth.
/// </summary>
[DefaultExecutionOrder(-60)]
[DisallowMultipleComponent]
[RequireComponent(typeof(NetworkObject))]
public class ClownDynamicScale : NetworkBehaviour
{
    [Header("References (auto-found if left empty)")]
    [SerializeField] ClownAI clownAI;
    [SerializeField] CharacterController characterController;

    [Header("Bones (auto-found by Mixamo name if left empty)")]
    [SerializeField] Transform spine;   // mixamorig:Spine
    [SerializeField] Transform spine1;  // mixamorig:Spine1
    [SerializeField] Transform spine2;  // mixamorig:Spine2
    [SerializeField] Transform neck;    // mixamorig:Neck
    [SerializeField] Transform head;    // mixamorig:Head
    [SerializeField] Transform leftShoulder;
    [SerializeField] Transform rightShoulder;
    [SerializeField] Transform leftArm;
    [SerializeField] Transform rightArm;

    [Header("Scale vs. distance")]
    [SerializeField, Min(0.1f)] float baseScale = 1f;
    [Tooltip("Scale when the chased player is at (or inside) nearDistance.")]
    [SerializeField, Min(0.1f)] float maxScale = 2.5f;
    [Tooltip("At/inside this distance (m) to the chased player, the Clown is at maxScale.")]
    [SerializeField, Min(0f)] float nearDistance = 1.5f;
    [Tooltip("At/beyond this distance (m), the Clown is at baseScale. Also the cutoff for any growth.")]
    [SerializeField, Min(0.5f)] float farDistance = 10f;
    [SerializeField, Min(0.01f)] float scaleSmoothTime = 0.3f;
    [SerializeField, Min(0.01f)] float bendSmoothTime = 0.18f;

    [Header("Collision")]
    [Tooltip("Cap the CharacterController's EFFECTIVE world radius so the scaled-up body navigates corners "
        + "like the slim base agent. The visual mesh still scales fully; the lateral squeeze handles visual "
        + "width. (Height/feet are unaffected — only the horizontal radius is countered.)")]
    [SerializeField] bool capCollisionRadius = true;
    [Tooltip("Max effective (world) collision radius regardless of scale. The base CharacterController radius is ~0.5.")]
    [SerializeField, Min(0.1f)] float maxCollisionRadius = 0.6f;
    [Tooltip("Cap the EFFECTIVE collision capsule HEIGHT so the full-height physics capsule never rams the "
        + "ceiling as the Clown scales up. The hunch only ducks the VISUAL bones — the physics capsule stays "
        + "full height (~6.7m at 2.8x) — so without this the giant's capsule pokes up THROUGH a normal ceiling "
        + "and CharacterController depenetration cancels its forward motion (it 'runs in place' and can't close "
        + "on the player). The visual mesh still scales fully; only the physics capsule is shortened, and only "
        + "from the TOP so the feet stay planted. Caps only when a ceiling is actually close — full height in "
        + "the open.")]
    [SerializeField] bool capCollisionHeight = true;

    [Header("Ceiling fit")]
    [Tooltip("Layers treated as solid ceiling/walls. Defaults to 'Default' if left as Nothing.")]
    [SerializeField] LayerMask environmentMask;
    [Tooltip("Keep the head this far (m) below the detected ceiling.")]
    [SerializeField, Min(0f)] float headClearanceMargin = 0.15f;
    [Tooltip("Max head drop (m, at scale 1; scales with size) the hunch can absorb. Used to clamp scale so a fit is always possible.")]
    [SerializeField, Min(0.05f)] float maxHunchDrop = 0.47f;
    [SerializeField, Min(1)] int ceilingRayCount = 5;
    [Tooltip("Extra metres scanned above the tallest possible head.")]
    [SerializeField, Min(0.5f)] float ceilingScanExtra = 2f;

    [Header("Hunch pose (degrees at full bend, additive)")]
    [SerializeField] bool enableHunch = true;
    [Tooltip("Local axis each spine/neck/head bone pitches about. Sign is calibrated so the Clown bends FORWARD.")]
    [SerializeField] Vector3 bendAxis = new Vector3(1f, 0f, 0f);
    [SerializeField] float bendSpineDeg = 22f;
    [SerializeField] float bendSpine1Deg = 22f;
    [SerializeField] float bendSpine2Deg = 18f;
    [SerializeField] float bendNeckDeg = 16f;
    [SerializeField] float bendHeadDeg = 10f;
    [Tooltip("Share of the degrees above that is ever used. He stands stooped already: beyond about 0.6 his back is his highest point and more bending no longer makes him lower. Max Hunch Drop is measured at this bend.")]
    [SerializeField, Range(0.1f, 1f)] float maxBend = 0.6f;
    [Tooltip("Shapes how eagerly the hunch responds. The spine's bend->drop curve is convex (slow to start), "
        + "so an exponent <1 ducks sooner and guarantees the head clears the ceiling instead of skimming it.")]
    [SerializeField, Range(0.3f, 1f)] float bendResponse = 0.6f;
    [Tooltip("From the head bone to the top of his hair, in the head bone's space. Zero = taken from the modelled pose.")]
    [SerializeField] Vector3 crownInHead = Vector3.zero;
    [SerializeField] string swingStateName = "Hammer Swing";

    [Header("Lateral squeeze (degrees at full squeeze, additive)")]
    [SerializeField] bool enableSqueeze = true;
    [Tooltip("The elbows swing in to the ribs by up to this much, about the line from shoulder to hand. The hands stay where they are, on the mallet.")]
    [SerializeField, Range(0f, 45f)] float armTuckDeg = 20f;
    [Tooltip("Extra clearance (m) beyond the scaled body radius before tucking starts.")]
    [SerializeField, Min(0f)] float sideMargin = 0.1f;

    [Header("Head look-at (ClownHeadLook turns the head; here it is only decided at whom)")]
    [SerializeField] bool enableHeadLook = true;
    [Tooltip("Look at the nearest player within this range when not actively chasing one.")]
    [SerializeField, Min(0f)] float headLookRange = 22f;

    [Header("Client smoothing")]
    [SerializeField, Min(1f)] float clientLerpSpeed = 14f;

    readonly NetworkVariable<float> _netScale = new(
        1f, NetworkVariableReadPermission.Everyone, NetworkVariableWritePermission.Server);
    readonly NetworkVariable<float> _netBend = new(
        0f, NetworkVariableReadPermission.Everyone, NetworkVariableWritePermission.Server);
    readonly NetworkVariable<float> _netSqueeze = new(
        0f, NetworkVariableReadPermission.Everyone, NetworkVariableWritePermission.Server);
    // NetworkObjectId of the player the head is fixated on (ulong.MaxValue = none). Clients resolve the
    // live transform locally and aim the head themselves, so we never stream a per-frame rotation.
    readonly NetworkVariable<ulong> _netLookTargetId = new(
        ulong.MaxValue, NetworkVariableReadPermission.Everyone, NetworkVariableWritePermission.Server);

    const float NetEpsilon = 0.004f;
    const ulong NoLookTarget = ulong.MaxValue;

    float _scale;
    float _bend;
    float _squeeze;
    float _scaleVel;
    float _bendVel;
    float _squeezeVel;

    float _ccHeight = 2.4893f;   // upright head height above floor (per unit scale)
    float _ccRadius = 0.5f;
    float _feetLocalY = -0.2193f; // capsule bottom = mesh soles, in root-local units at scale 1
    bool _bonesReady;
    ArmChain _leftTuck, _rightTuck;

    struct ArmChain
    {
        public Transform arm, armTwist, forearm, hand;
        public float side; // 1 = left, -1 = right
    }

    Animator _animator;
    int _swingStateHash;
    float _hunchShare = 1f;

    /// <summary>The NavMesh is baked for this headroom (m): where there is less, nobody walks.</summary>
    const float LowestPassage = 2f;
    /// <summary>Lintels up to this far (m) outside his capsule shorten it.</summary>
    const float LintelReach = 0.35f;
    const int LintelDirections = 8;
    /// <summary>He begins to duck this long (s) before a low doorway, about the time his size needs to change.</summary>
    const float DuckAheadSeconds = 0.7f;

    const float HunchShareSeconds = 0.2f;
    const float SettleSeconds = 0.5f;
    bool _settling;
    float _settleUntil;

    /// <summary>How far he is bent under a ceiling, 0 to 1, on every peer.</summary>
    public float Hunch => _bend;

    /// <summary>The player his face is turned to, on every peer; null when the clip has his head.</summary>
    public Transform LookTarget { get; private set; }

    void Awake()
    {
        if (clownAI == null)
            clownAI = GetComponent<ClownAI>();
        if (characterController == null)
            characterController = GetComponent<CharacterController>();
        _animator = GetComponent<Animator>();
        _swingStateHash = Animator.StringToHash(swingStateName);

        if (environmentMask == 0)
            environmentMask = DefaultEnvironmentMask();

        CacheCapsuleMetrics();
        EnsureBones();

        _scale = baseScale;
        _bend = 0f;
        _squeeze = 0f;
        transform.localScale = Vector3.one * _scale;
        if (head != null && crownInHead.sqrMagnitude < 1e-6f)
            crownInHead = head.InverseTransformVector(
                Vector3.up * (transform.position.y + (_feetLocalY + _ccHeight) * _scale - head.position.y));
    }

    public override void OnNetworkSpawn()
    {
        if (IsServer)
            return;

        // Somebody who joins in the middle of a chase sees him at his size at once instead of growing out of the floor.
        _scale = _netScale.Value;
        _bend = _netBend.Value;
        _squeeze = _netSqueeze.Value;
    }

    /// <summary>
    /// Everything solid the body should fit inside, i.e. all layers EXCEPT the dynamic actors
    /// (Clown/Player/Enemy/Jailor). The maze ceiling/walls are spawned procedurally at runtime, so we cannot
    /// know their exact layer at edit time — this catches them whatever layer they end up on.
    /// </summary>
    static int DefaultEnvironmentMask()
    {
        int mask = ~0;
        foreach (string actorLayer in new[] { "Clown", "Player", "Enemy", "Jailor" })
        {
            int layer = LayerMask.NameToLayer(actorLayer);
            if (layer >= 0)
                mask &= ~(1 << layer);
        }
        return mask;
    }

    void CacheCapsuleMetrics()
    {
        if (characterController == null)
            return;
        _ccHeight = Mathf.Max(0.1f, characterController.height);
        _ccRadius = Mathf.Max(0.05f, characterController.radius);
        _feetLocalY = characterController.center.y - characterController.height * 0.5f;
    }

    /// <summary>
    /// Counter-scales the CharacterController's local radius so its EFFECTIVE world radius
    /// (localRadius * uniform scale) is capped — keeping the physical footprint near the slim base agent the
    /// NavMesh path was baked for, even at full size. Height and the capsule bottom (feet) are untouched, so
    /// foot planting is preserved. <see cref="_ccRadius"/> stays the base value and remains the visual-width
    /// reference for the squeeze/ceiling checks.
    /// </summary>
    void ApplyCollisionRadius()
    {
        if (characterController == null)
            return;

        float localRadius = capCollisionRadius
            ? Mathf.Min(_ccRadius, maxCollisionRadius / Mathf.Max(0.01f, _scale))
            : _ccRadius;
        characterController.radius = Mathf.Max(0.05f, localRadius);
    }

    /// <summary>
    /// Shortens the CharacterController capsule from the TOP so it never pokes through a nearby ceiling once
    /// the Clown is scaled up. The visual mesh scales fully and the hunch ducks the visual head, but the
    /// physics capsule (height = ccHeight * scale, ~6.7m at 2.8x) is NOT ducked — left full it jams into the
    /// ceiling and CharacterController.Move's depenetration eats the Clown's horizontal motion, so the giant
    /// "runs in place" several metres short of the player. We cast up to the ceiling and clamp the capsule's
    /// world height to that clearance (minus the head margin), keeping the bottom pinned at the feet so foot
    /// planting and the capped radius are untouched. With no ceiling overhead the capsule stays full height.
    /// </summary>
    void ApplyCollisionHeight()
    {
        if (characterController == null || !capCollisionHeight)
            return;

        float scale = Mathf.Max(0.01f, _scale);
        float floorY = transform.position.y + _feetLocalY * scale;
        float fullWorldHeight = _ccHeight * scale;
        float targetWorldHeight = fullWorldHeight;

        // Nearest ceiling above the body; keep the capsule top a margin below it.
        Vector3 rayOrigin = new Vector3(transform.position.x, floorY + 0.2f, transform.position.z);
        float scan = fullWorldHeight + ceilingScanExtra;
        if (Physics.Raycast(rayOrigin, Vector3.up, out RaycastHit hit, scan, environmentMask, QueryTriggerInteraction.Ignore))
        {
            float clearance = (hit.point.y - floorY) - headClearanceMargin;
            targetWorldHeight = Mathf.Min(targetWorldHeight, clearance);
        }

        // The lintel of a doorway stops him before it is above him, so what hangs right around him counts too.
        float reach = characterController.radius * scale + LintelReach;
        for (int i = 0; i < LintelDirections; i++)
        {
            Vector3 way = Quaternion.AngleAxis(i * 360f / LintelDirections, Vector3.up) * Vector3.forward;
            targetWorldHeight = Mathf.Min(
                targetWorldHeight, HeadroomTowards(floorY, way, reach, scan) - headClearanceMargin);
        }

        // Never degenerate (must still comfortably enclose the capped radius) and never taller than natural.
        float minWorldHeight = characterController.radius * scale * 2.2f;
        targetWorldHeight = Mathf.Clamp(targetWorldHeight, Mathf.Max(0.3f, minWorldHeight), fullWorldHeight);

        float localHeight = Mathf.Min(_ccHeight, targetWorldHeight / scale);
        characterController.height = localHeight;
        Vector3 c = characterController.center;
        characterController.center = new Vector3(c.x, _feetLocalY + localHeight * 0.5f, c.z);
    }

    /// <summary>
    /// Room between the floor and the lowest thing that hangs over the next metres in a direction, up to the first wall
    /// that way; infinite in the open.
    /// </summary>
    float HeadroomTowards(float floorY, Vector3 way, float meters, float scan)
    {
        Vector3 feet = new Vector3(transform.position.x, floorY, transform.position.z);
        if (Physics.Raycast(feet + Vector3.up, way, out RaycastHit wall, meters, environmentMask, QueryTriggerInteraction.Ignore))
            meters = wall.distance;
        if (meters < 0.1f)
            return float.PositiveInfinity;

        // A strip along the way, swept upwards: a thin lintel would slip between single rays. It starts at the lowest
        // height that is walkable at all, so a table top is not taken for a lintel.
        const float halfThickness = 0.02f;
        Vector3 strip = feet + way * (meters * 0.5f) + Vector3.up * (LowestPassage - halfThickness);
        return Physics.BoxCast(
            strip,
            new Vector3(0.05f, halfThickness, meters * 0.5f - 0.02f),
            Vector3.up,
            out RaycastHit hit,
            Quaternion.LookRotation(way),
            scan,
            environmentMask,
            QueryTriggerInteraction.Ignore)
            ? hit.point.y - floorY
            : float.PositiveInfinity;
    }

    void EnsureBones()
    {
        if (_bonesReady)
            return;

        Transform hips = transform.Find("mixamorig:Hips");
        if (hips == null)
        {
            // Fall back to a deep search in case the armature is nested differently.
            foreach (Transform t in GetComponentsInChildren<Transform>(true))
            {
                if (t.name == "mixamorig:Hips")
                {
                    hips = t;
                    break;
                }
            }
        }
        if (hips == null)
        {
            Debug.LogWarning($"[{nameof(ClownDynamicScale)}] Could not find 'mixamorig:Hips'. Disabling.", this);
            enabled = false;
            return;
        }

        if (spine == null) spine = hips.Find("mixamorig:Spine");
        if (spine1 == null && spine != null) spine1 = spine.Find("mixamorig:Spine1");
        if (spine2 == null && spine1 != null) spine2 = spine1.Find("mixamorig:Spine2");
        if (neck == null && spine2 != null) neck = spine2.Find("mixamorig:Neck");
        if (head == null && neck != null) head = neck.Find("mixamorig:Head");
        if (leftShoulder == null && spine2 != null) leftShoulder = spine2.Find("mixamorig:LeftShoulder");
        if (rightShoulder == null && spine2 != null) rightShoulder = spine2.Find("mixamorig:RightShoulder");
        if (leftArm == null && leftShoulder != null) leftArm = leftShoulder.Find("mixamorig:LeftArm");
        if (rightArm == null && rightShoulder != null) rightArm = rightShoulder.Find("mixamorig:RightArm");
        _leftTuck = FindArmChain(leftShoulder, leftArm, "Left", 1f);
        _rightTuck = FindArmChain(rightShoulder, rightArm, "Right", -1f);

        _bonesReady = true;
    }

    static ArmChain FindArmChain(Transform shoulder, Transform arm, string sideName, float side)
    {
        Transform forearm = arm != null ? arm.Find("mixamorig:" + sideName + "ForeArm") : null;
        return new ArmChain
        {
            arm = arm,
            armTwist = shoulder != null ? shoulder.Find(sideName + "ArmTwist") : null,
            forearm = forearm,
            hand = forearm != null ? forearm.Find("mixamorig:" + sideName + "Hand") : null,
            side = side,
        };
    }

    bool HasAuthority()
    {
        NetworkManager nm = NetworkManager.Singleton;
        if (nm == null || !nm.IsListening)
            return true;
        if (!IsSpawned)
            return true;
        return IsServer;
    }

    void Update()
    {
        EnsureBones();

        if (_settling)
        {
            UpdateSettling();
            return;
        }

        if (HasAuthority())
        {
            ComputeAuthorityTargets(out float targetScale, out float targetBend, out float targetSqueeze);

            _scale = Mathf.SmoothDamp(_scale, targetScale, ref _scaleVel, scaleSmoothTime);
            _bend = Mathf.SmoothDamp(_bend, targetBend, ref _bendVel, bendSmoothTime);
            _squeeze = Mathf.SmoothDamp(_squeeze, targetSqueeze, ref _squeezeVel, bendSmoothTime);

            UpdateAuthorityLookTarget();

            if (IsSpawned && IsServer)
                PushNetworkVars();
        }
        else
        {
            float k = 1f - Mathf.Exp(-clientLerpSpeed * Time.deltaTime);
            _scale = Mathf.Lerp(_scale, _netScale.Value, k);
            _bend = Mathf.Lerp(_bend, _netBend.Value, k);
            _squeeze = Mathf.Lerp(_squeeze, _netSqueeze.Value, k);

            LookTarget = ResolveNetworkedLookTarget(_netLookTargetId.Value);
        }
    }

    /// <summary>
    /// He died, on this peer: his size stays what it is, while hunch, tuck and gaze let go of him as he falls. Then this
    /// component switches itself off. Works for itself on every peer.
    /// </summary>
    public void Settle()
    {
        _settling = true;
        _settleUntil = Time.time + SettleSeconds;
        LookTarget = null;
    }

    void UpdateSettling()
    {
        bool authority = HasAuthority();
        if (!authority)
            _scale = Mathf.Lerp(_scale, _netScale.Value, 1f - Mathf.Exp(-clientLerpSpeed * Time.deltaTime));
        _bend = Mathf.SmoothDamp(_bend, 0f, ref _bendVel, bendSmoothTime * 0.7f);
        _squeeze = Mathf.SmoothDamp(_squeeze, 0f, ref _squeezeVel, bendSmoothTime * 0.7f);

        bool done = Time.time >= _settleUntil;
        if (done)
            _bend = _squeeze = 0f;
        if (authority && IsSpawned && IsServer)
        {
            PushNetworkVars();
            if (_netLookTargetId.Value != NoLookTarget)
                _netLookTargetId.Value = NoLookTarget;
        }
        if (done)
            enabled = false;
    }

    /// <summary>Authority side: pick the player to look at and stash its NetworkObjectId for clients.</summary>
    void UpdateAuthorityLookTarget()
    {
        if (!enableHeadLook)
        {
            LookTarget = null;
            return;
        }

        LookTarget = clownAI != null ? clownAI.GetLookAtPlayer(headLookRange) : null;

        ulong id = NoLookTarget;
        if (LookTarget != null)
        {
            NetworkObject no = LookTarget.GetComponentInParent<NetworkObject>();
            if (no != null && no.IsSpawned)
                id = no.NetworkObjectId;
        }

        if (IsSpawned && IsServer && _netLookTargetId.Value != id)
            _netLookTargetId.Value = id;
    }

    Transform ResolveNetworkedLookTarget(ulong id)
    {
        if (id == NoLookTarget)
            return null;

        NetworkManager nm = NetworkManager.Singleton;
        if (nm != null && nm.SpawnManager != null
            && nm.SpawnManager.SpawnedObjects.TryGetValue(id, out NetworkObject no) && no != null)
            return no.transform;

        return null;
    }

    void ComputeAuthorityTargets(out float targetScale, out float targetBend, out float targetSqueeze)
    {
        targetScale = baseScale;
        targetBend = 0f;
        targetSqueeze = 0f;

        // 1. Distance-driven raw scale (only while actively chasing a player).
        if (clownAI != null && clownAI.TryGetChaseTargetPosition(out Vector3 targetPos))
        {
            float d = Vector3.Distance(transform.position, targetPos);
            float t = Mathf.InverseLerp(farDistance, nearDistance, d); // d<=near -> 1, d>=far -> 0
            t = Mathf.SmoothStep(0f, 1f, t);
            targetScale = Mathf.Lerp(baseScale, maxScale, t);
        }

        float floorY = transform.position.y + _feetLocalY * _scale;

        // 2. Ceiling clamp + hunch.
        if (enableHunch && TryDetectCeilingAboveFloor(floorY, out float ceilingAboveFloor))
        {
            float allowed = Mathf.Max(0.05f, ceilingAboveFloor - headClearanceMargin);
            float minHeadFactor = Mathf.Max(0.01f, _ccHeight - maxHunchDrop); // lowest head height per unit scale

            float maxFitScale = allowed / minHeadFactor;
            targetScale = Mathf.Min(targetScale, maxFitScale);
            targetScale = Mathf.Clamp(targetScale, baseScale, maxScale);

            float uprightHead = _ccHeight * targetScale;
            float bendCapacity = maxHunchDrop * targetScale;
            float needLower = uprightHead - allowed;
            float linearBend = bendCapacity > 0.0001f ? Mathf.Clamp01(needLower / bendCapacity) : 0f;
            // Counter the spine's convex bend->drop curve so even a small required duck lowers the head enough.
            targetBend = maxBend * (bendResponse < 0.999f ? Mathf.Pow(linearBend, bendResponse) : linearBend);
        }
        else
        {
            targetScale = Mathf.Clamp(targetScale, baseScale, maxScale);
        }

        // 3. Lateral squeeze (arm/shoulder tuck) from side clearance.
        if (enableSqueeze)
            targetSqueeze = ComputeLateralSqueeze(floorY, targetScale);
    }

    bool TryDetectCeilingAboveFloor(float floorY, out float ceilingAboveFloor)
    {
        ceilingAboveFloor = float.MaxValue;
        bool found = false;

        float originY = floorY + _ccHeight * 0.5f * _scale; // mid-body
        float scan = _ccHeight * maxScale + ceilingScanExtra;
        float ringR = _ccRadius * _scale * 0.6f;

        int rays = Mathf.Max(1, ceilingRayCount);
        for (int i = 0; i < rays; i++)
        {
            Vector3 origin;
            if (i == 0)
            {
                origin = new Vector3(transform.position.x, originY, transform.position.z);
            }
            else
            {
                float ang = (i - 1) / (float)Mathf.Max(1, rays - 1) * Mathf.PI * 2f;
                origin = new Vector3(
                    transform.position.x + Mathf.Cos(ang) * ringR,
                    originY,
                    transform.position.z + Mathf.Sin(ang) * ringR);
            }

            if (Physics.Raycast(origin, Vector3.up, out RaycastHit hit, scan, environmentMask, QueryTriggerInteraction.Ignore))
            {
                float aboveFloor = hit.point.y - floorY;
                if (aboveFloor < ceilingAboveFloor)
                    ceilingAboveFloor = aboveFloor;
                found = true;
            }
        }

        // The doorway he is walking up to counts already, so that he ducks before it and not inside it.
        Vector3 walking = characterController != null ? characterController.velocity : Vector3.zero;
        walking.y = 0f;
        if (walking.sqrMagnitude > 0.25f)
        {
            float headroom = HeadroomTowards(floorY, walking.normalized, walking.magnitude * DuckAheadSeconds, scan);
            if (!float.IsInfinity(headroom))
            {
                ceilingAboveFloor = Mathf.Min(ceilingAboveFloor, headroom);
                found = true;
            }
        }

        return found;
    }

    float ComputeLateralSqueeze(float floorY, float scale)
    {
        float halfWidth = _ccRadius * scale;
        float maxDist = halfWidth + sideMargin;
        Vector3 chest = new Vector3(
            transform.position.x,
            floorY + _ccHeight * 0.55f * scale,
            transform.position.z);

        float worst = 0f;
        Vector3 right = transform.right;
        worst = Mathf.Max(worst, SideSqueeze(chest, right, maxDist, halfWidth));
        worst = Mathf.Max(worst, SideSqueeze(chest, -right, maxDist, halfWidth));
        return Mathf.Clamp01(worst);
    }

    float SideSqueeze(Vector3 origin, Vector3 dir, float maxDist, float halfWidth)
    {
        if (Physics.Raycast(origin, dir, out RaycastHit hit, maxDist, environmentMask, QueryTriggerInteraction.Ignore))
        {
            if (halfWidth > 0.001f)
                return Mathf.Clamp01((halfWidth - hit.distance) / halfWidth);
        }
        return 0f;
    }

    void PushNetworkVars()
    {
        if (Mathf.Abs(_netScale.Value - _scale) > NetEpsilon)
            _netScale.Value = _scale;
        if (Mathf.Abs(_netBend.Value - _bend) > NetEpsilon)
            _netBend.Value = _bend;
        if (Mathf.Abs(_netSqueeze.Value - _squeeze) > NetEpsilon)
            _netSqueeze.Value = _squeeze;
    }

    void LateUpdate()
    {
        // Scale is independent of the Animator; bone deltas must layer on top of the freshly animated pose.
        transform.localScale = Vector3.one * _scale;
        ApplyCollisionRadius();
        ApplyCollisionHeight();

        _hunchShare = Mathf.MoveTowards(_hunchShare, HunchShareInSwing(), Time.deltaTime / HunchShareSeconds);
        float bend = _bend * _hunchShare;
        if (enableHunch && bend > 0.0001f)
        {
            ApplyBoneBend(spine, bendSpineDeg * bend);
            ApplyBoneBend(spine1, bendSpine1Deg * bend);
            ApplyBoneBend(spine2, bendSpine2Deg * bend);
            ApplyBoneBend(neck, bendNeckDeg * bend);
            ApplyBoneBend(head, bendHeadDeg * bend);
        }

        if (enableSqueeze && _squeeze > 0.0001f)
        {
            ApplyTuck(_leftTuck);
            ApplyTuck(_rightTuck);
        }
    }

    /// <summary>
    /// The swing clip stretches him and then stoops him low. All of the hunch on top of that would bring the mallet down on
    /// his own feet, none of it would put his head through the ceiling: he gets what the clip leaves over. Read off the
    /// Animator, whose state is replicated, so it is in step with the blow on every peer.
    /// </summary>
    float HunchShareInSwing()
    {
        if (_animator == null || head == null)
            return 1f;

        AnimatorStateInfo state = _animator.GetCurrentAnimatorStateInfo(0);
        if (_animator.IsInTransition(0))
            state = _animator.GetNextAnimatorStateInfo(0);
        if (state.shortNameHash != _swingStateHash)
            return 1f;

        // Both at scale 1: what the hunch takes off him, and how far below his full height the clip has him already.
        float wanted = maxHunchDrop * Mathf.Pow(Mathf.Clamp01(_bend / maxBend), 1f / bendResponse);
        Vector3 crown = head.TransformVector(crownInHead);
        float top = head.position.y + 0.5f * (crown.y + crown.magnitude); // his head is a ball, not a stick
        float stoop = _ccHeight + _feetLocalY - (top - transform.position.y) / _scale;
        return Mathf.Pow(Mathf.Clamp01(1f - stoop / Mathf.Max(0.01f, wanted)), bendResponse);
    }

    void ApplyBoneBend(Transform bone, float degrees)
    {
        if (bone == null || Mathf.Abs(degrees) < 0.001f)
            return;
        bone.localRotation = bone.localRotation * Quaternion.AngleAxis(degrees, bendAxis);
    }

    /// <summary>
    /// Makes one side of him narrower: the elbow swings in, the hand stays where the clip has it. Both hands hold the
    /// mallet, so arms that turned inwards as a whole would pull the grip apart, and the left one, put back onto it, would
    /// stick out further than before.
    /// </summary>
    void ApplyTuck(in ArmChain a)
    {
        if (a.hand == null)
            return;

        Vector3 upper = a.forearm.position - a.arm.position;
        Vector3 toHand = a.hand.position - a.arm.position;
        Vector3 elbow = Vector3.ProjectOnPlane(upper, toHand);
        // In, and a little down and back, as elbows hang.
        Vector3 inwards = Vector3.ProjectOnPlane(
            transform.right * a.side - (transform.up + transform.forward) * 0.3f, toHand);
        // The straighter the arm, the less there is to swing in, and the less it says where the elbow points. One that
        // points the opposite way could come round on either side and would jump from one to the other: it stays.
        float degrees = armTuckDeg * _squeeze
            * Mathf.Clamp01(elbow.magnitude / (0.2f * upper.magnitude))
            * Mathf.Clamp01(inwards.magnitude / 0.5f)
            * Mathf.Clamp01((180f - Vector3.Angle(elbow, inwards)) / 60f);
        Quaternion turn = Quaternion.FromToRotation(elbow, Vector3.RotateTowards(elbow, inwards, degrees * Mathf.Deg2Rad, 0f));

        Quaternion handRotation = a.hand.rotation;
        a.arm.rotation = turn * a.arm.rotation;
        // Carries the skin of the shoulder. It is a sibling of the arm, so it has to be turned along with it.
        if (a.armTwist != null)
            a.armTwist.rotation = turn * a.armTwist.rotation;
        a.hand.rotation = handRotation;
    }

#if UNITY_EDITOR
    void Reset()
    {
        clownAI = GetComponent<ClownAI>();
        characterController = GetComponent<CharacterController>();
        if (environmentMask == 0)
            environmentMask = DefaultEnvironmentMask();
    }
#endif
}
