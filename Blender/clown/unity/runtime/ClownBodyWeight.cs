using UnityEngine;

/// <summary>
/// Makes the Clown's upper body answer to how the game moves him. The clips walk straight ahead at a steady speed;
/// without this he turns like a statue on a turntable. Into a turn his head goes first, the chest follows and he leans
/// inwards; when he sets off he falls forward, when he stops his weight carries on.
/// <para>Runs on every peer from what it sees of him, after the feet are settled and before <see cref="ClownHeadLook"/>
/// aims his face. Purely visual, angles only. Sibling of <see cref="JailorBodyWeight"/>.</para>
/// </summary>
[DefaultExecutionOrder(-45)]
[DisallowMultipleComponent]
public class ClownBodyWeight : MonoBehaviour
{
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
    [Tooltip("Swings per second of the trunk at scale 1. Lower = heavier. Falls with the square root of his size, like any pendulum.")]
    [SerializeField, Min(0.1f)] float swingFrequency = 1.9f;
    [Tooltip("1 = comes to rest without swinging past.")]
    [SerializeField, Range(0.1f, 1.5f)] float swingDamping = 0.55f;
    [Tooltip("The same for the head, which is quicker.")]
    [SerializeField, Min(0.1f)] float headFrequency = 3f;
    [Tooltip("Seconds in which all of this goes when he dies.")]
    [SerializeField, Min(0.01f)] float deathFadeSeconds = 0.35f;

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

    ClownAI _ai;
    Transform[] _trunk, _head;
    Vector3 _lastPosition;
    Quaternion _lastRotation;
    Vector3 _velocity;
    float _turnRate, _push;
    Swing _lead, _lean, _pitch, _headLead;
    bool _hasLast;
    float _share = 1f;

    void Awake()
    {
        _ai = GetComponent<ClownAI>();
        _trunk = FindAll(trunkBones);
        _head = FindAll(headBones);
        if (_trunk == null || _head == null)
            enabled = false;
    }

    void OnEnable()
    {
        _hasLast = false;
        _velocity = Vector3.zero;
        _turnRate = _push = 0f;
        _lead = _lean = _pitch = _headLead = default;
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

        if (_ai != null && _ai.IsDead)
        {
            _share -= dt / deathFadeSeconds;
            if (_share <= 0f)
            {
                enabled = false;
                return;
            }
        }

        MeasureMovement(dt);
        // Long frames would throw the springs about; everything simply moves a little slower then.
        dt = Mathf.Min(dt, 0.05f);

        float lead = Mathf.Clamp(_turnRate * turnLead, -maxTurnLead, maxTurnLead);
        float speed = new Vector2(_velocity.x, _velocity.z).magnitude;
        float curve = Mathf.Atan(speed * _turnRate * Mathf.Deg2Rad / 9.81f) * Mathf.Rad2Deg * curveLean;
        float slower = 1f / Mathf.Sqrt(Mathf.Max(0.01f, transform.lossyScale.y));
        _lead.Follow(lead, swingFrequency * slower, swingDamping, dt);
        _lean.Follow(Mathf.Clamp(curve, -maxCurveLean, maxCurveLean), swingFrequency * slower, swingDamping, dt);
        _pitch.Follow(Mathf.Clamp(_push * pushLean, -maxPushLean, maxPushLean), swingFrequency * slower, swingDamping, dt);
        _headLead.Follow(lead, headFrequency * slower, 0.8f, dt);

        // The head already rides on the trunk: it only gets what it is ahead by, and stays level while he leans.
        Turn(_trunk, _lead.value, _pitch.value, -_lean.value);
        Turn(_head, _headLead.value - _lead.value * 0.5f, -_pitch.value * 0.5f, _lean.value * 0.6f);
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

    /// <summary>Spreads a turn about his own upright, sideways and forward axes over a row of bones.</summary>
    void Turn(Transform[] bones, float yaw, float pitch, float roll)
    {
        float part = _share / bones.Length;
        Quaternion turn = Quaternion.AngleAxis(yaw * part, transform.up)
            * Quaternion.AngleAxis(pitch * part, transform.right)
            * Quaternion.AngleAxis(roll * part, transform.forward);
        for (int i = 0; i < bones.Length; i++)
            bones[i].rotation = turn * bones[i].rotation;
    }
}
