using UnityEngine;

/// <summary>
/// Keeps the Clown's standing foot where he put it down. The clips walk straight ahead, so whenever the game turns him,
/// or he grows or shrinks around his root, the foot on the floor would be dragged along. Here the ball of a foot that is
/// down stays put, the leg bends to reach it, and what has built up is let go of while the foot is in the air.
/// <para>Runs on every peer from what it sees of him, after <see cref="ClownSoleLift"/> has settled the body's height.
/// Purely visual. Sibling of <see cref="JailorFootPlant"/>; lengths are given for scale 1 and grow with him.</para>
/// </summary>
[DefaultExecutionOrder(-47)]
[DisallowMultipleComponent]
public class ClownFootPlant : MonoBehaviour
{
    [Tooltip("A foot counts as down while its ball is less than this above where it rests. Metres at scale 1.")]
    [SerializeField, Min(0f)] float downHeight = 0.035f;
    [Tooltip("...and while the clip and his turning together move it slower than this: a running foot skims the floor on its way forward. "
        + "m/s at scale 1; grows with the square root of his size, as the swing of longer legs does.")]
    [SerializeField, Min(0f)] float downSpeed = 2.2f;
    [Tooltip("The leg never reaches further off its clip than this; beyond it the foot drags. Metres at scale 1.")]
    [SerializeField, Min(0f)] float maxShift = 0.26f;
    [SerializeField, Range(0f, 60f)] float maxTwist = 36f;
    [Tooltip("Seconds in which a lifted foot is back on its clip.")]
    [SerializeField, Min(0.01f)] float releaseSeconds = 0.26f;
    [Tooltip("Seconds in which both feet are given back to the clip when he dies: he falls, and his boots have to slide.")]
    [SerializeField, Min(0.01f)] float deathFadeSeconds = 0.35f;

    [Header("Rig")]
    [SerializeField] string[] thighBones = { "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg" };
    [SerializeField] string[] shinBones = { "mixamorig:LeftLeg", "mixamorig:RightLeg" };
    [SerializeField] string[] footBones = { "mixamorig:LeftFoot", "mixamorig:RightFoot" };
    [SerializeField] string[] toeBones = { "mixamorig:LeftToeBase", "mixamorig:RightToeBase" };

    struct Leg
    {
        public Transform thigh, shin, foot, toe;
        public Vector3 hingeInShin; // the axis the knee bends about
        public float restHeight;    // of the ball, at scale 1
        public Vector3 lastBall, pin, shift;
        public float pinYaw, twist;
        public Vector3 shiftAtLift;
        public float twistAtLift, sinceLift;
        public bool down;
    }

    ClownAI _ai;
    Leg[] _legs;
    Vector3 _lastPosition;
    bool _hasLast;
    float _share = 1f;

    void Awake()
    {
        _ai = GetComponent<ClownAI>();
        _legs = new Leg[Mathf.Min(thighBones.Length, shinBones.Length, footBones.Length, toeBones.Length)];
        for (int i = 0; i < _legs.Length; i++)
        {
            Leg leg = default;
            leg.thigh = Find(thighBones[i]);
            leg.shin = Find(shinBones[i]);
            leg.foot = Find(footBones[i]);
            leg.toe = Find(toeBones[i]);
            if (leg.thigh == null || leg.shin == null || leg.foot == null || leg.toe == null)
            {
                enabled = false;
                return;
            }

            // The rig rests with flat soles on the root's height.
            leg.restHeight = (leg.toe.position.y - transform.position.y) / Mathf.Max(1e-4f, transform.lossyScale.y);
            leg.hingeInShin = leg.shin.InverseTransformDirection(-transform.right);
            _legs[i] = leg;
        }
    }

    void OnEnable()
    {
        _hasLast = false;
    }

    Transform Find(string boneName)
    {
        foreach (Transform t in GetComponentsInChildren<Transform>(true))
            if (t.name == boneName)
                return t;
        return null;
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

        Vector3 position = transform.position;
        bool fresh = !_hasLast || (position - _lastPosition).sqrMagnitude > 1f; // first frame, teleport or network snap
        _lastPosition = position;
        _hasLast = true;
        float scale = transform.lossyScale.y;
        for (int i = 0; i < _legs.Length; i++)
            Plant(ref _legs[i], position.y, scale, dt, fresh);
    }

    void Plant(ref Leg leg, float floor, float scale, float dt, bool fresh)
    {
        Vector3 ball = leg.toe.position;
        Vector3 step = ball - leg.lastBall;
        step.y = 0f;
        leg.lastBall = ball;
        if (fresh)
        {
            leg.down = false;
            leg.shift = leg.shiftAtLift = Vector3.zero;
            leg.twist = leg.twistAtLift = 0f;
            return;
        }

        float yaw = transform.eulerAngles.y;
        float slowEnough = downSpeed * Mathf.Sqrt(scale) * dt;
        if (ball.y - floor < (leg.restHeight + downHeight) * scale && step.sqrMagnitude < slowEnough * slowEnough)
        {
            if (!leg.down)
            {
                leg.down = true;
                leg.pin = ball + leg.shift;
                leg.pinYaw = yaw + leg.twist;
            }

            Vector3 shift = leg.pin - ball;
            shift.y = 0f;
            leg.shift = Vector3.ClampMagnitude(shift, maxShift * scale);
            leg.twist = Mathf.Clamp(Mathf.DeltaAngle(yaw, leg.pinYaw), -maxTwist, maxTwist);
            // Out of reach: the foot drags from here on instead of snapping back later.
            leg.pin = ball + leg.shift;
            leg.pinYaw = yaw + leg.twist;
        }
        else
        {
            if (leg.down)
            {
                leg.down = false;
                leg.shiftAtLift = leg.shift;
                leg.twistAtLift = leg.twist;
                leg.sinceLift = 0f;
            }

            // Eased at both ends: let go of at once, the foot jumps off the floor.
            leg.sinceLift += dt;
            float left = 1f - Mathf.SmoothStep(0f, 1f, leg.sinceLift / releaseSeconds);
            leg.shift = leg.shiftAtLift * left;
            leg.twist = leg.twistAtLift * left;
        }

        if (leg.shift.sqrMagnitude < 1e-6f && Mathf.Abs(leg.twist) < 0.05f)
            return;

        Quaternion twist = Quaternion.AngleAxis(leg.twist * _share, Vector3.up);
        Quaternion footRotation = twist * leg.foot.rotation;
        ClownLimbReach.Reach(
            leg.thigh, leg.shin, leg.foot,
            leg.shin.TransformDirection(leg.hingeInShin),
            ball + leg.shift * _share + twist * (leg.foot.position - ball));
        leg.foot.rotation = footRotation;
    }
}
