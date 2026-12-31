using UnityEngine;

/// <summary>
/// The maths of <see cref="CharacterGripPose"/> and <see cref="CharacterGripLeftHand"/>. Written without Unity's native
/// quaternion calls (Slerp, Euler, Inverse, ...), so the very same code also runs outside the editor against the grips as
/// they were solved (Blender/drifter/unity/grips/test).
/// </summary>
public static class CharacterGripMath
{
    public static Quaternion Inverse(Quaternion q)
    {
        return new Quaternion(-q.x, -q.y, -q.z, q.w);
    }

    /// <summary>Blend along the shorter way. t is expected inside 0..1.</summary>
    public static Quaternion Blend(Quaternion a, Quaternion b, float t)
    {
        if (t <= 0f)
            return a;
        if (t >= 1f)
            return b;

        float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        float sign = dot < 0f ? -1f : 1f;
        dot = Mathf.Min(dot * sign, 1f);

        float wa = 1f - t;
        float wb = t;
        if (dot < 0.9995f)
        {
            float angle = Mathf.Acos(dot);
            float sin = Mathf.Sin(angle);
            wa = Mathf.Sin(wa * angle) / sin;
            wb = Mathf.Sin(wb * angle) / sin;
        }

        wb *= sign;
        return Quaternion.Normalize(new Quaternion(
            a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb, a.w * wa + b.w * wb));
    }

    /// <summary>Same as Quaternion.Euler: z first, then x, then y.</summary>
    public static Quaternion FromEuler(Vector3 degrees)
    {
        return Turn(Vector3.up, degrees.y * Mathf.Deg2Rad)
            * Turn(Vector3.right, degrees.x * Mathf.Deg2Rad)
            * Turn(Vector3.forward, degrees.z * Mathf.Deg2Rad);
    }

    /// <summary>Turn about a unit axis.</summary>
    public static Quaternion Turn(Vector3 axis, float radians)
    {
        float s = Mathf.Sin(radians * 0.5f);
        return new Quaternion(axis.x * s, axis.y * s, axis.z * s, Mathf.Cos(radians * 0.5f));
    }

    /// <summary>Shortest turn that takes one direction to another. Neither has to be a unit vector.</summary>
    public static Quaternion FromTo(Vector3 from, Vector3 to)
    {
        float length = Mathf.Sqrt(from.sqrMagnitude * to.sqrMagnitude);
        if (length < 1e-10f)
            return Quaternion.identity;

        float w = length + Vector3.Dot(from, to);
        if (w < 1e-5f * length)
        {
            // Straight opposite: any axis square to it will do.
            Vector3 side = Vector3.Cross(from, Mathf.Abs(from.x) < Mathf.Abs(from.y) ? Vector3.right : Vector3.up);
            return Turn(side.normalized, Mathf.PI);
        }

        Vector3 c = Vector3.Cross(from, to);
        return Quaternion.Normalize(new Quaternion(c.x, c.y, c.z, w));
    }

    /// <summary>
    /// The turn <see cref="HeldItemHandSocketFollow"/> adds to the hand after us for items with a
    /// heldWristEulerOffset. Whoever wants the hand to END at a rotation has to write inverse(this) * rotation.
    /// </summary>
    public static Quaternion LaterWristTurn(Quaternion root, Vector3 wristEulerOffset)
    {
        if (wristEulerOffset.sqrMagnitude <= 0.0001f)
            return Quaternion.identity;
        return root * FromEuler(wristEulerOffset) * Inverse(root);
    }

    /// <summary>
    /// The seating code measures from socket to item in plain metres. On a player whose root is scaled, the hand and the
    /// item's mesh shrink or grow but that distance does not, so the socket has to make up for it. Zero at scale 1.
    /// </summary>
    /// <param name="gripPointInHand">From the item's origin to its grip point, in the hand's axes, metres.</param>
    public static Vector3 SocketShiftForScale(float scale, Vector3 gripPointInHand)
    {
        return scale > 1e-4f ? gripPointInHand * (1f / scale - 1f) : Vector3.zero;
    }

    /// <summary>
    /// How far a hand is rolled about its forearm against the T-pose, in radians. The bend of the wrist is taken out
    /// first (swing and twist).
    /// </summary>
    /// <param name="hand">Rotation of the hand in the forearm's axes.</param>
    /// <param name="handRest">The same in the T-pose.</param>
    /// <param name="forearmAxis">Unit direction from elbow to wrist in the forearm's axes.</param>
    public static float WristRoll(Quaternion hand, Quaternion handRest, Vector3 forearmAxis)
    {
        Quaternion turn = hand * Inverse(handRest);
        float sin = turn.x * forearmAxis.x + turn.y * forearmAxis.y + turn.z * forearmAxis.z;
        float cos = turn.w;
        if (cos < 0f)
        {
            sin = -sin;
            cos = -cos;
        }
        return 2f * Mathf.Atan2(sin, cos);
    }

    /// <summary>The part of a wrist roll the forearm takes over: half of it, and all that would leave the wrist with more
    /// than <paramref name="maxWristRoll"/>. A wrist without twist bones gets thin when it is wrung.</summary>
    public static float ForearmShare(float roll, float maxWristRoll)
    {
        return roll - Mathf.Clamp(roll * 0.5f, -maxWristRoll, maxWristRoll);
    }

    /// <summary>
    /// The turn of the shoulder bone (world) that brings a target within reach of the arm, with the elbow still a little
    /// bent. None while the arm is long enough.
    /// </summary>
    public static Quaternion ShoulderTurn(Vector3 collar, Vector3 shoulder, Vector3 elbow, Vector3 wrist, Vector3 target, float maxTurn)
    {
        float reach = ((elbow - shoulder).magnitude + (wrist - elbow).magnitude) * 0.97f;
        if ((target - shoulder).sqrMagnitude <= reach * reach)
            return Quaternion.identity;

        Vector3 bone = shoulder - collar;
        Vector3 toTarget = target - collar;
        float length = bone.magnitude;
        float distance = toTarget.magnitude;
        Vector3 axis = Vector3.Cross(bone, toTarget);
        float size = axis.magnitude;
        if (size < 1e-6f)
            return Quaternion.identity;

        // Triangle collar - shoulder - target: the angle at the collar that leaves exactly one arm's length to the target.
        float now = Mathf.Atan2(size, Vector3.Dot(bone, toTarget));
        float wanted = Mathf.Acos(Mathf.Clamp((length * length + distance * distance - reach * reach) / (2f * length * distance), -1f, 1f));
        return Turn(axis / size, Mathf.Clamp(now - wanted, 0f, maxTurn));
    }

    /// <summary>
    /// Bends an arm so that the wrist lies on the target, with the elbow staying on the side where it is now. Turn the
    /// upper arm by <paramref name="upperTurn"/> first, then the forearm (which that has already moved) by
    /// <paramref name="lowerTurn"/>, both in world space. Out of reach the arm points at the target, almost straight.
    /// </summary>
    public static bool TwoBone(Vector3 shoulder, Vector3 elbow, Vector3 wrist, Vector3 target,
        out Quaternion upperTurn, out Quaternion lowerTurn)
    {
        upperTurn = Quaternion.identity;
        lowerTurn = Quaternion.identity;

        float upper = (elbow - shoulder).magnitude;
        float lower = (wrist - elbow).magnitude;
        Vector3 toTarget = target - shoulder;
        float distance = toTarget.magnitude;
        if (upper < 1e-4f || lower < 1e-4f || distance < 1e-4f)
            return false;

        Vector3 ahead = toTarget / distance;
        Vector3 bend = elbow - shoulder;
        bend -= ahead * Vector3.Dot(bend, ahead);
        if (bend.sqrMagnitude < 1e-10f)
            return false;
        bend = bend.normalized;

        float reach = Mathf.Clamp(distance, Mathf.Abs(upper - lower) + 1e-3f, (upper + lower) * 0.998f);
        float along = (upper * upper - lower * lower + reach * reach) / (2f * reach);
        float height = Mathf.Sqrt(Mathf.Max(0f, upper * upper - along * along));
        Vector3 newElbow = ahead * along + bend * height;

        upperTurn = FromTo(elbow - shoulder, newElbow);
        lowerTurn = FromTo(upperTurn * (wrist - elbow), ahead * reach - newElbow);
        return true;
    }
}
