using UnityEngine;

/// <summary>
/// Keeps the Jailor's standing foot where he put it down. The clips walk straight ahead, so whenever the game turns
/// him — round a corner, or groping in circles after a flashbang — the whole body pivots about the root and the foot
/// on the floor is dragged along. Here the ball of a foot that is down stays put, the leg bends to reach it, and what
/// has built up is let go of while the foot is in the air.
/// <para>Runs on every peer from what it sees of him, after <see cref="JailorSoleLift"/> has settled the body's height.
/// Purely visual.</para>
/// </summary>
[DefaultExecutionOrder(-47)]
[DisallowMultipleComponent]
public class JailorFootPlant : MonoBehaviour
{
    [Tooltip("A foot counts as down while its ball is less than this above where it rests.")]
    [SerializeField, Min(0f)] float downHeight = 0.035f;
    [Tooltip("...and while the clip and his turning together move it slower than this (m/s): a running foot skims the floor on its way forward.")]
    [SerializeField, Min(0f)] float downSpeed = 2.2f;
    [Tooltip("The leg never reaches further off its clip than this; beyond it the foot drags.")]
    [SerializeField, Min(0f)] float maxShift = 0.26f;
    [SerializeField, Range(0f, 60f)] float maxTwist = 36f;
    [Tooltip("Seconds in which a lifted foot is back on its clip.")]
    [SerializeField, Min(0.01f)] float releaseSeconds = 0.26f;

    [Header("Rig")]
    [SerializeField] string[] thighBones = { "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg" };
    [SerializeField] string[] shinBones = { "mixamorig:LeftLeg", "mixamorig:RightLeg" };
    [SerializeField] string[] footBones = { "mixamorig:LeftFoot", "mixamorig:RightFoot" };
    [SerializeField] string[] toeBones = { "mixamorig:LeftToeBase", "mixamorig:RightToeBase" };

    struct Leg
    {
        public Transform thigh, shin, foot, toe;
        public Vector3 hingeInShin; // the axis the knee bends about
        public float restHeight;
        public Vector3 lastBall, pin, shift;
        public float pinYaw, twist;
        public Vector3 shiftAtLift;
        public float twistAtLift, sinceLift;
        public bool down;
    }

    Leg[] _legs;
    Vector3 _lastPosition;
    bool _hasLast;

    void Awake()
    {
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
            leg.restHeight = leg.toe.position.y - transform.position.y;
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

        Vector3 position = transform.position;
        bool fresh = !_hasLast || (position - _lastPosition).sqrMagnitude > 1f; // first frame, teleport or network snap
        _lastPosition = position;
        _hasLast = true;
        for (int i = 0; i < _legs.Length; i++)
            Plant(ref _legs[i], position.y, dt, fresh);
    }

    void Plant(ref Leg leg, float floor, float dt, bool fresh)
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
        if (ball.y - floor < leg.restHeight + downHeight && step.sqrMagnitude < downSpeed * downSpeed * dt * dt)
        {
            if (!leg.down)
            {
                leg.down = true;
                leg.pin = ball + leg.shift;
                leg.pinYaw = yaw + leg.twist;
            }

            Vector3 shift = leg.pin - ball;
            shift.y = 0f;
            leg.shift = Vector3.ClampMagnitude(shift, maxShift);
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

        Quaternion twist = Quaternion.AngleAxis(leg.twist, Vector3.up);
        Quaternion footRotation = twist * leg.foot.rotation;
        Reach(leg.thigh, leg.shin, leg.foot, leg.shin.TransformDirection(leg.hingeInShin), ball + leg.shift + twist * (leg.foot.position - ball));
        leg.foot.rotation = footRotation;
    }

    /// <summary>Two-bone reach. The knee's own hinge says which way it bends: read from the three joints, that would flip
    /// over whenever the leg is almost straight.</summary>
    static void Reach(Transform thigh, Transform shin, Transform foot, Vector3 hinge, Vector3 target)
    {
        Vector3 hip = thigh.position;
        Vector3 knee = shin.position;
        Vector3 ankle = foot.position;
        float upper = Vector3.Distance(hip, knee);
        float lower = Vector3.Distance(knee, ankle);
        float reach = Mathf.Clamp(Vector3.Distance(hip, target), Mathf.Abs(upper - lower) + 0.01f, (upper + lower) * 0.998f);

        // Square to the leg, so that the turns below stay in the plane in which it bends.
        Vector3 axis = Vector3.ProjectOnPlane(hinge, ankle - hip).normalized;
        float hipTurn = CornerAngle(upper, reach, lower) - Vector3.SignedAngle(ankle - hip, knee - hip, axis);
        float kneeTurn = CornerAngle(upper, lower, reach) - Mathf.Repeat(Vector3.SignedAngle(hip - knee, ankle - knee, axis), 360f);
        thigh.rotation = Quaternion.AngleAxis(hipTurn, axis) * thigh.rotation;
        shin.rotation = Quaternion.AngleAxis(kneeTurn, axis) * shin.rotation;
        thigh.rotation = Quaternion.FromToRotation(foot.position - hip, target - hip) * thigh.rotation;
    }

    /// <summary>Angle in degrees between sides a and b of a triangle, opposite side c.</summary>
    static float CornerAngle(float a, float b, float c)
    {
        return Mathf.Acos(Mathf.Clamp((a * a + b * b - c * c) / (2f * a * b), -1f, 1f)) * Mathf.Rad2Deg;
    }
}
