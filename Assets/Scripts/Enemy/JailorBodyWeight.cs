using UnityEngine;

/// <summary>
/// Makes the Jailor's upper body answer to how the game moves him. The clips walk straight ahead at a steady speed;
/// without this he turns like a statue on a turntable. Into a turn his head goes first, the chest follows and he leans
/// inwards; when he sets off he falls forward, when he stops his weight carries on. While he runs somebody down his
/// head follows them.
/// <para>Runs on every peer from what it sees of him, after the Animator and before <see cref="JailorAI"/> reads the
/// hand for the prisoner. Purely visual.</para>
/// </summary>
[DefaultExecutionOrder(-45)]
[DisallowMultipleComponent]
public class JailorBodyWeight : MonoBehaviour
{
    static readonly int SpeedHash = Animator.StringToHash("Speed");
    static readonly int CarryingHash = Animator.StringToHash("Carrying");
    static readonly int BlindedHash = Animator.StringToHash("Blinded");

    [Header("Turning")]
    [Tooltip("Degrees the upper body turns ahead for every degree per second he turns.")]
    [SerializeField] float turnLead = 0.16f;
    [SerializeField, Range(0f, 60f)] float maxTurnLead = 26f;
    [Tooltip("Share of the physically right lean into a curve.")]
    [SerializeField, Range(0f, 2f)] float curveLean = 0.8f;
    [SerializeField, Range(0f, 30f)] float maxCurveLean = 13f;

    [Header("Starting and stopping")]
    [Tooltip("Degrees of pitch for every m/s² he gains or loses.")]
    [SerializeField] float pushLean = 1.1f;
    [SerializeField, Range(0f, 30f)] float maxPushLean = 11f;

    [Header("Weight")]
    [Tooltip("Swings per second of the trunk. Lower = heavier.")]
    [SerializeField, Min(0.1f)] float swingFrequency = 1.5f;
    [Tooltip("1 = comes to rest without swinging past.")]
    [SerializeField, Range(0.1f, 1.5f)] float swingDamping = 0.6f;
    [Tooltip("The same for the head, which is quicker.")]
    [SerializeField, Min(0.1f)] float headFrequency = 2.6f;
    [Tooltip("How much of all this is left while he holds a prisoner.")]
    [SerializeField, Range(0f, 1f)] float shareWhileCarrying = 0.6f;

    [Header("Watching his prey")]
    [Tooltip("Animator speed from which on he counts as chasing.")]
    [SerializeField, Range(0f, 1f)] float chaseSpeed = 0.75f;
    [SerializeField] float watchDistance = 14f;
    [SerializeField, Range(0f, 80f)] float maxHeadYaw = 38f;
    [SerializeField, Range(0f, 40f)] float maxHeadPitch = 14f;
    [SerializeField] float eyeHeight = 2.3f;
    [SerializeField] float preyHeight = 1.5f;

    [Header("Rig")]
    [SerializeField] string[] trunkBones = { "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2" };
    [SerializeField] string[] headBones = { "mixamorig:Neck", "mixamorig:Head" };

    /// <summary>A value that follows its goal like something heavy on a spring.</summary>
    struct Swing
    {
        public float value;
        float _speed;

        public void Follow(float goal, float frequency, float damping, float dt)
        {
            float omega = 2f * Mathf.PI * frequency;
            _speed = (_speed + dt * omega * omega * (goal - value)) / (1f + dt * (2f * damping * omega + dt * omega * omega));
            value += _speed * dt;
        }
    }

    Animator _animator;
    Transform[] _trunk, _head;
    Vector3 _lastPosition;
    Quaternion _lastRotation;
    Vector3 _velocity;
    float _turnRate, _push;
    Swing _lead, _lean, _pitch, _headLead, _headYaw, _headPitch;
    bool _hasLast;

    void Awake()
    {
        _animator = GetComponent<Animator>();
        _trunk = FindAll(trunkBones);
        _head = FindAll(headBones);
        if (_animator == null || _trunk == null || _head == null)
            enabled = false;
    }

    void OnEnable()
    {
        _hasLast = false;
        _velocity = Vector3.zero;
        _turnRate = _push = 0f;
        _lead = _lean = _pitch = _headLead = _headYaw = _headPitch = default;
    }

    Transform[] FindAll(string[] names)
    {
        var found = new Transform[names.Length];
        Transform[] all = GetComponentsInChildren<Transform>(true);
        for (int i = 0; i < names.Length; i++)
        {
            foreach (Transform t in all)
                if (t.name == names[i])
                    found[i] = t;
            if (found[i] == null)
                return null;
        }
        return found;
    }

    void LateUpdate()
    {
        float dt = Time.deltaTime;
        if (dt <= 0f)
            return;

        MeasureMovement(dt);
        // Long frames would throw the springs about; everything simply moves a little slower then.
        dt = Mathf.Min(dt, 0.05f);

        float share = _animator.GetBool(CarryingHash) ? shareWhileCarrying : 1f;
        float lead = Mathf.Clamp(_turnRate * turnLead, -maxTurnLead, maxTurnLead) * share;
        float speed = new Vector2(_velocity.x, _velocity.z).magnitude;
        float curve = Mathf.Atan(speed * _turnRate * Mathf.Deg2Rad / 9.81f) * Mathf.Rad2Deg * curveLean;
        _lead.Follow(lead, swingFrequency, swingDamping, dt);
        _lean.Follow(Mathf.Clamp(curve, -maxCurveLean, maxCurveLean) * share, swingFrequency, swingDamping, dt);
        _pitch.Follow(Mathf.Clamp(_push * pushLean, -maxPushLean, maxPushLean) * share, swingFrequency, swingDamping, dt);

        FindPrey(out float preyYaw, out float preyPitch);
        _headLead.Follow(lead, headFrequency, 0.8f, dt);
        _headYaw.Follow(preyYaw, headFrequency, 0.8f, dt);
        _headPitch.Follow(preyPitch, headFrequency, 0.8f, dt);

        // The head already rides on the trunk: it only gets what it is ahead by, and stays level while he leans.
        Turn(_trunk, _lead.value, _pitch.value, -_lean.value);
        Turn(_head, _headLead.value - _lead.value * 0.5f + _headYaw.value, _headPitch.value - _pitch.value * 0.5f, _lean.value * 0.6f);
    }

    void MeasureMovement(float dt)
    {
        Vector3 position = transform.position;
        Quaternion rotation = transform.rotation;
        if (_hasLast)
        {
            Vector3 step = position - _lastPosition;
            step.y = 0f;
            bool jumped = step.sqrMagnitude > 1f; // teleport or network snap
            Vector3 velocity = jumped ? _velocity : step / dt;
            float turn = jumped ? 0f : Mathf.DeltaAngle(_lastRotation.eulerAngles.y, rotation.eulerAngles.y) / dt;
            float smooth = 1f - Mathf.Exp(-dt / 0.09f);
            Vector3 before = _velocity;
            _velocity += (velocity - _velocity) * smooth;
            _turnRate += (turn - _turnRate) * smooth;
            float push = Vector3.Dot(_velocity - before, transform.forward) / dt;
            _push += (push - _push) * smooth;
        }

        _lastPosition = position;
        _lastRotation = rotation;
        _hasLast = true;
    }

    void FindPrey(out float yaw, out float pitch)
    {
        yaw = pitch = 0f;
        if (_animator.GetFloat(SpeedHash) < chaseSpeed || _animator.GetBool(CarryingHash) || _animator.GetBool(BlindedHash))
            return;

        Vector3 eyes = transform.position + Vector3.up * eyeHeight;
        float nearest = watchDistance * watchDistance;
        var players = PlayerHealthRegistry.All;
        for (int i = 0; i < players.Count; i++)
        {
            PlayerHealth player = players[i];
            if (player == null || player.IsDead)
                continue;
            Vector3 to = player.transform.position + Vector3.up * preyHeight - eyes;
            float square = to.sqrMagnitude;
            if (square >= nearest)
                continue;
            Vector3 local = transform.InverseTransformDirection(to);
            float angle = Mathf.Atan2(local.x, local.z) * Mathf.Rad2Deg;
            if (Mathf.Abs(angle) > 110f)
                continue;
            nearest = square;
            yaw = Mathf.Clamp(angle, -maxHeadYaw, maxHeadYaw);
            pitch = Mathf.Clamp(-Mathf.Atan2(local.y, new Vector2(local.x, local.z).magnitude) * Mathf.Rad2Deg * 0.5f, -maxHeadPitch, maxHeadPitch);
        }
    }

    /// <summary>Spreads a turn about his own upright, sideways and forward axes over a row of bones.</summary>
    void Turn(Transform[] bones, float yaw, float pitch, float roll)
    {
        float part = 1f / bones.Length;
        Quaternion turn = Quaternion.AngleAxis(yaw * part, transform.up)
            * Quaternion.AngleAxis(pitch * part, transform.right)
            * Quaternion.AngleAxis(roll * part, transform.forward);
        for (int i = 0; i < bones.Length; i++)
            bones[i].rotation = turn * bones[i].rotation;
    }
}
