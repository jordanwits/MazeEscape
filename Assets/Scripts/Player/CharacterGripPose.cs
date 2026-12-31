using UnityEngine;

/// <summary>
/// Gives this character his own grip on every held item: moves the item's socket on his hand, turns the hand so that it
/// fits the way the item is aimed, and bends the fingers. The shared hold clips, the item prefabs and
/// <see cref="HeldItemHandSocketFollow"/> stay as they are, and characters without this component are not touched.
///
/// Runs after TwoHandFingerCurl (650) and before HeldItemHandSocketFollow (700), which then seats the item on the socket
/// placed here. The follower still turns the hand after us (the item's wrist offset, the view pitch): the offset is taken
/// out here beforehand, the pitch is right as it comes, because the item gets the same pitch.
///
/// Everything follows from the item in the hand and the Animator, which every peer has, so nothing is sent and late
/// joiners need nothing. Sits on the player root; also on the lobby figure, which has no PlayerController and always
/// holds the flashlight.
/// </summary>
[DisallowMultipleComponent]
[DefaultExecutionOrder(690)]
public class CharacterGripPose : MonoBehaviour
{
    const string LobbyGripName = "flashlight_lobby";
    const string MouthGripName = "harmonica_mouth";

    static readonly int SeatedHash = Animator.StringToHash("Seated");
    static readonly int EmptyStateHash = Animator.StringToHash("Empty");
    static readonly int PunchStateHash = Animator.StringToHash("RightHook");
    static readonly int SwordStateHash = Animator.StringToHash("SwordSwing");
    static readonly int CrowbarStateHash = Animator.StringToHash("CrowbarSwing");

    [SerializeField] CharacterGripSet grips;
    [Tooltip("Seconds for the fingers to close round an item that comes into the hand, and to let go.")]
    [SerializeField, Min(0.01f)] float fingerSeconds = 0.12f;
    [Tooltip("Seconds to give the hand back to the clip for a punch, sitting down and the like, and to take it again.")]
    [SerializeField, Min(0.01f)] float releaseSeconds = 0.12f;
    [Tooltip("The forearm takes half of the roll between it and the hand, and whatever would leave more than this in the wrist (degrees).")]
    [SerializeField, Range(0f, 90f)] float maxWristRollDegrees = 30f;

    Animator _animator;
    PlayerController _playerController;
    NetworkPlayerAvatar _networkPlayerAvatar;
    PlayerRagdollController _ragdoll;
    PlayerHealth _playerHealth;

    CharacterGripArm _right;
    CharacterGripArm _left;
    Transform[] _sockets; // same order as grips.sockets
    CharacterGripSet.Grip _mouthGrip;
    int _holdLayer = -1;
    int _punchLayer = -1;
    int _swingLayer = -1;
    bool _layersResolved;

    Transform _holdPoint;
    int _lastHoldChildCount = -1;
    GrabbableInventoryItem _item;
    CharacterGripSet.Grip _grip; // stays a moment longer than the item, until the fingers have let go
    Transform _socket;
    Vector3 _gripPointInHand;
    Vector3 _gripPointAtMouth;
    float _fingerWeight;
    float _release;

    /// <summary>0..1: how far the hands are in the hold pose right now. 0 while the clips or the physics own the arms.</summary>
    public float HandWeight { get; private set; }

    public CharacterGripArm LeftArm => _left;
    public float MaxWristRoll => maxWristRollDegrees * Mathf.Deg2Rad;

    /// <summary>Size of the character in the world; grips are measured at 1.</summary>
    public float Scale => _right.Hand.lossyScale.x;

    /// <summary>The held item and its grip, if the left hand belongs on an item that hangs on the right one (flare gun).</summary>
    public bool TryGetSupportGrip(out GrabbableInventoryItem item, out CharacterGripSet.Grip grip)
    {
        item = _item;
        grip = _grip;
        return isActiveAndEnabled && _item != null && _grip != null && _grip.leftOnItem && !_grip.rightOnItem;
    }

    void Awake()
    {
        _animator = GetComponent<Animator>();
        if (_animator == null)
            _animator = GetComponentInChildren<Animator>(true);
        _playerController = GetComponent<PlayerController>();
        _networkPlayerAvatar = GetComponent<NetworkPlayerAvatar>();
        _ragdoll = GetComponent<PlayerRagdollController>();
        _playerHealth = GetComponent<PlayerHealth>();

        string missing = grips == null ? "grip set" : _animator == null ? "Animator" : null;
        if (missing == null)
            _right = CharacterGripArm.Find(transform, grips.rightArm, out missing);
        if (missing == null)
            _left = CharacterGripArm.Find(transform, grips.leftArm, out missing);
        if (missing != null)
        {
            Debug.LogWarning($"[{nameof(CharacterGripPose)}] '{name}': {missing} is missing; items are held with the shared poses.", this);
            enabled = false;
            return;
        }

        FindOrCreateSockets();
        _mouthGrip = grips.FindByName(MouthGripName);

        // The lobby seats its flashlight at order 0, long before us, so the socket has to be right from the start.
        if (_playerController == null)
        {
            TakeGrip(grips.FindByName(LobbyGripName));
            PlaceSocket(0f);
            _fingerWeight = 1f;
        }
    }

    void LateUpdate()
    {
        bool changed = _playerController != null && RefreshItem();

        // Limp or grabbed: the arm belongs to the physics and the fingers keep the shape they had. The follower carries
        // the item by the socket, so that must not move either, unless the item itself is a new one.
        if (!_animator.isActiveAndEnabled || _animator.runtimeAnimatorController == null)
        {
            HandWeight = 0f;
            _release = 0f;
            if (changed && _item != null && _grip != null)
            {
                PlaceSocket(0f);
                _right.BendFingers(_grip.right, null, 0f, 1f);
            }
            return;
        }

        UpdateWeights();
        if (_grip == null)
            return;

        float atMouth = _item is HarmonicaItem harmonica && _mouthGrip != null ? harmonica.PlayPoseWeight : 0f;
        PlaceSocket(atMouth);

        if (_grip.rightOnItem)
        {
            HoldBetweenHands();
            return;
        }

        if (_grip.turnsHand && HandWeight > 0f)
        {
            Quaternion root = transform.rotation;
            Quaternion later = _item != null
                ? CharacterGripMath.LaterWristTurn(root, _item.HeldWristEulerOffset)
                : Quaternion.identity;
            // At the mouth the follower sets both, arm and hand; a forearm rolled for the carried hand would be in its way.
            _right.TurnHand(root * _grip.handInPlayer, HandWeight, later, HandWeight * (1f - atMouth), MaxWristRoll);
        }

        if (_fingerWeight > 0f)
            _right.BendFingers(_grip.right, atMouth > 0f ? _mouthGrip.right : null, atMouth, _fingerWeight);
    }

    /// <summary>
    /// The big ball hangs in front of the chest and is already in its place (GrabbableInventoryItem, order 0). The hand IK
    /// has brought both hands near it; this puts them exactly where his palms and fingers lie on it.
    /// </summary>
    void HoldBetweenHands()
    {
        // Squared: the hand IK, which starts at the same moment, does the long way and this only the last bit.
        float weight = _fingerWeight * _fingerWeight * HandWeight;
        if (_item == null || weight <= 0f)
            return;

        Vector3 origin = _item.transform.position;
        Quaternion turn = _item.transform.rotation;
        float scale = Scale;
        _right.PlaceHand(origin + turn * (_grip.rightHandPosition * scale), turn * _grip.rightHandRotation, weight, MaxWristRoll);
        _left.PlaceHand(origin + turn * (_grip.leftHandPosition * scale), turn * _grip.leftHandRotation, weight, MaxWristRoll);
        _right.BendFingers(_grip.right, null, 0f, weight);
        _left.BendFingers(_grip.left, null, 0f, weight);
    }

    void UpdateWeights()
    {
        if (_playerController == null)
            return; // lobby: one item, one pose, the hand as the clip has it

        // The fingers stay closed as long as the item is in the hand, also through swings, punches and the get-up. Only
        // the arm has to be left to other clips.
        float dt = Time.deltaTime;
        _fingerWeight = Mathf.MoveTowards(_fingerWeight, _item != null ? 1f : 0f, dt / fingerSeconds);

        // The layer goes to its empty state when HoldPose becomes 0 and blends on the way, so the hand turns exactly as
        // fast as the clip lifts and lowers the arm.
        _release = Mathf.MoveTowards(_release, IsGated() ? 0f : 1f, dt / releaseSeconds);
        HandWeight = _release * HoldLayerWeight();

        if (_grip != null && _item == null && _fingerWeight <= 0f && HandWeight <= 0f)
            TakeGrip(null);
    }

    // ---------- the item in the hand ----------

    /// <summary>The held item, socket or two-handed (same rule as <see cref="PlayerItemHoldIK"/>). True when it changed.</summary>
    bool RefreshItem()
    {
        if (_holdPoint == null && !_playerController.TryGetFlashlightAttachmentTargets(out _holdPoint, out _))
            return false;

        int childCount = _holdPoint.childCount;
        bool stillHeld = _item != null && _item.IsHeld && !_item.IsStashed && _item.transform.parent == _holdPoint;
        if (stillHeld && childCount == _lastHoldChildCount)
            return false;

        _lastHoldChildCount = childCount;
        GrabbableInventoryItem found = null;
        for (int i = 0; i < childCount && found == null; i++)
        {
            if (_holdPoint.GetChild(i).TryGetComponent(out GrabbableInventoryItem g) && g.IsHeld && !g.IsStashed)
                found = g;
        }

        if (found == _item)
            return false;

        _item = found;
        if (_item != null)
        {
            TakeGrip(grips.FindFor(_item));
            // Both hands have a long way to the big ball. Coming from another item the hold is already at full weight,
            // so without this they would be there in a single frame.
            if (_grip != null && _grip.rightOnItem)
                _fingerWeight = 0f;
        }
        return true;
    }

    void TakeGrip(CharacterGripSet.Grip grip)
    {
        _grip = grip;
        _socket = null;
        for (int i = 0; i < _sockets.Length; i++)
        {
            CharacterGripSet.Socket standard = grips.sockets[i];
            _sockets[i].localPosition = standard.position;
            _sockets[i].localRotation = standard.rotation;
            if (grip != null && standard.name == grip.socketName)
                _socket = _sockets[i];
        }

        _gripPointInHand = GripPointInHand(grip);
        _gripPointAtMouth = _item is HarmonicaItem ? GripPointInHand(_mouthGrip) : Vector3.zero;
    }

    /// <summary>
    /// From the item's origin to its grip point, in the hand's axes. The item itself is asked to sit down on the socket,
    /// so its own numbers need not be repeated here; the follower seats it again in the same frame.
    /// </summary>
    Vector3 GripPointInHand(CharacterGripSet.Grip grip)
    {
        if (grip == null || _item == null || _socket == null)
            return Vector3.zero;

        _socket.localPosition = grip.socketPosition;
        _socket.localRotation = grip.socketRotation;
        _item.ApplyHandSocketHeldPose(_socket);
        return CharacterGripMath.Inverse(_right.Hand.rotation) * _item.transform.rotation * _item.HeldGripLocalOffset;
    }

    void PlaceSocket(float atMouth)
    {
        if (_socket == null)
            return;

        float scale = Scale;
        Vector3 position = _grip.socketPosition + CharacterGripMath.SocketShiftForScale(scale, _gripPointInHand);
        Quaternion rotation = _grip.socketRotation;
        if (atMouth > 0f)
        {
            Vector3 mouth = _mouthGrip.socketPosition + CharacterGripMath.SocketShiftForScale(scale, _gripPointAtMouth);
            position = Vector3.Lerp(position, mouth, atMouth);
            rotation = CharacterGripMath.Blend(rotation, _mouthGrip.socketRotation, atMouth);
        }

        _socket.localPosition = position;
        _socket.localRotation = rotation;
    }

    /// <summary>Creates the sockets his prefab lacks, so that the follower and the lobby find them by name.</summary>
    void FindOrCreateSockets()
    {
        _sockets = new Transform[grips.sockets.Length];
        for (int i = 0; i < _sockets.Length; i++)
        {
            string socketName = grips.sockets[i].name;
            Transform socket = _right.Hand.Find(socketName);
            if (socket == null)
            {
                socket = new GameObject(socketName).transform;
                socket.SetParent(_right.Hand, false);
            }
            _sockets[i] = socket;
        }
        TakeGrip(null);
    }

    // ---------- when the hold pose plays ----------

    /// <summary>How much of the "Item Hold" layer is a hold and not its empty state, blends included.</summary>
    float HoldLayerWeight()
    {
        ResolveLayers();
        if (_holdLayer < 0)
            return 0f;

        float now = _animator.GetCurrentAnimatorStateInfo(_holdLayer).shortNameHash != EmptyStateHash ? 1f : 0f;
        if (!_animator.IsInTransition(_holdLayer))
            return now;

        float next = _animator.GetNextAnimatorStateInfo(_holdLayer).shortNameHash != EmptyStateHash ? 1f : 0f;
        return Mathf.Lerp(now, next, _animator.GetAnimatorTransitionInfo(_holdLayer).normalizedTime);
    }

    /// <summary>The same cases in which <see cref="PlayerItemHoldIK"/> lets go of the arms.</summary>
    bool IsGated()
    {
        if (_ragdoll != null && (_ragdoll.IsRagdolled || _ragdoll.IsGettingUp || _ragdoll.IsHeld))
            return true;
        if (_networkPlayerAvatar != null && _networkPlayerAvatar.IsCarriedByJailor)
            return true;
        if (_playerHealth != null && _playerHealth.IsDead)
            return true;
        if (_animator.GetBool(SeatedHash))
            return true;

        ResolveLayers();
        return IsPlaying(_punchLayer, PunchStateHash)
            || IsPlaying(_swingLayer, SwordStateHash)
            || IsPlaying(_swingLayer, CrowbarStateHash);
    }

    bool IsPlaying(int layer, int stateHash)
    {
        if (layer < 0)
            return false;
        if (_animator.GetCurrentAnimatorStateInfo(layer).shortNameHash == stateHash)
            return true;
        return _animator.IsInTransition(layer) && _animator.GetNextAnimatorStateInfo(layer).shortNameHash == stateHash;
    }

    void ResolveLayers()
    {
        if (_layersResolved)
            return;

        _layersResolved = true;
        _holdLayer = _animator.GetLayerIndex("Item Hold");
        _punchLayer = _animator.GetLayerIndex("Upper Body");
        _swingLayer = _animator.GetLayerIndex("Sword Swing");
        if (_holdLayer < 0)
            Debug.LogWarning($"[{nameof(CharacterGripPose)}] The Animator of '{name}' has no layer 'Item Hold'; his hand will not be turned to the items.", this);
    }
}
