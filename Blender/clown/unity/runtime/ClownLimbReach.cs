using UnityEngine;

/// <summary>Bends an arm or a leg of the Clown so that its end lies on a given point. Used by
/// <see cref="ClownFootPlant"/> and <see cref="ClownHandGrip"/>.</summary>
public static class ClownLimbReach
{
    /// <param name="hinge">World axis the middle joint bends about, pointing so that from the line root-end the middle
    /// joint lies at a positive angle. It is given and not read from the three joints here, because it would flip over
    /// whenever the limb is almost straight.</param>
    public static void Reach(Transform upper, Transform lower, Transform end, Vector3 hinge, Vector3 target)
    {
        Vector3 root = upper.position;
        Vector3 middle = lower.position;
        Vector3 tip = end.position;
        float a = Vector3.Distance(root, middle);
        float b = Vector3.Distance(middle, tip);
        float reach = Mathf.Clamp(Vector3.Distance(root, target), Mathf.Abs(a - b) + (a + b) * 0.01f, (a + b) * 0.998f);

        // Square to the limb, so that the turns below stay in the plane in which it bends.
        Vector3 axis = Vector3.ProjectOnPlane(hinge, tip - root).normalized;
        float rootTurn = CornerAngle(a, reach, b) - Vector3.SignedAngle(tip - root, middle - root, axis);
        float middleTurn = CornerAngle(a, b, reach) - Mathf.Repeat(Vector3.SignedAngle(root - middle, tip - middle, axis), 360f);
        upper.rotation = Quaternion.AngleAxis(rootTurn, axis) * upper.rotation;
        lower.rotation = Quaternion.AngleAxis(middleTurn, axis) * lower.rotation;
        upper.rotation = Quaternion.FromToRotation(end.position - root, target - root) * upper.rotation;
    }

    /// <summary>Angle in degrees between sides a and b of a triangle, opposite side c.</summary>
    static float CornerAngle(float a, float b, float c)
    {
        return Mathf.Acos(Mathf.Clamp((a * a + b * b - c * c) / (2f * a * b), -1f, 1f)) * Mathf.Rad2Deg;
    }
}
