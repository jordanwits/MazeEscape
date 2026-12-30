using UnityEngine;

/// <summary>
/// Keeps the Clown's left fist on the handle of his mallet. The mallet hangs on the right hand, and every clip that is
/// two-handed has the left fist exactly on the bone LeftGrip; but a crossfade averages two closed grips into an open one.
/// Whether he holds it is read off the pose: a fist close to the grip belongs on it, one that is clearly away from it is
/// acting and is left alone.
/// <para>Runs on every peer, last of everything that moves his bones except the cloth. Purely visual.</para>
/// </summary>
[DefaultExecutionOrder(-30)]
[DisallowMultipleComponent]
public class ClownHandGrip : MonoBehaviour
{
    [Tooltip("Up to this far from the grip the fist is put onto it. Metres at scale 1.")]
    [SerializeField, Min(0f)] float holdDistance = 0.12f;
    [Tooltip("From this far on the hand is free. Metres at scale 1.")]
    [SerializeField, Min(0f)] float releaseDistance = 0.25f;
    [Tooltip("Seconds in which the hand takes hold or lets go.")]
    [SerializeField, Min(0.01f)] float blendSeconds = 0.12f;
    [Tooltip("Middle of the closed fist in the space of the left hand bone. Zero = worked out from the modelled hand.")]
    [SerializeField] Vector3 fistInHand = Vector3.zero;

    [Header("Rig")]
    [SerializeField] string armBone = "mixamorig:LeftArm";
    [SerializeField] string forearmBone = "mixamorig:LeftForeArm";
    [SerializeField] string handBone = "mixamorig:LeftHand";
    [Tooltip("Carries the skin of the shoulder. It is a sibling of the arm, so it has to be turned along with it.")]
    [SerializeField] string armTwistBone = "LeftArmTwist";
    [Tooltip("Child of the mallet, where the left fist closes round the handle.")]
    [SerializeField] string gripBone = "LeftGrip";

    /// <summary>With less bend than this (sine) the elbow no longer says which way it folds.</summary>
    const float ClearBend = 0.17f;

    ClownAI _ai;
    Transform _arm, _forearm, _hand, _armTwist, _grip;
    Vector3 _hingeInForearm;
    float _share;

    void Awake()
    {
        _ai = GetComponent<ClownAI>();
        _arm = Find(armBone);
        _forearm = Find(forearmBone);
        _hand = Find(handBone);
        _armTwist = Find(armTwistBone);
        _grip = Find(gripBone);
        if (_arm == null || _forearm == null || _hand == null || _grip == null)
        {
            enabled = false;
            return;
        }

        if (fistInHand.sqrMagnitude < 1e-10f)
            fistInHand = MeasureFist();
        // Until he first bends the elbow clearly: it folds forwards.
        _hingeInForearm = _forearm.InverseTransformDirection(
            Vector3.Cross(transform.forward, _forearm.position - _arm.position).normalized);
    }

    /// <summary>What his modelled fist closes round: 79 % of the way from the wrist to the middle knuckle and 5.9 cm into
    /// the palm. Only stands in for the number ClownModelSetup measures in the clips.</summary>
    Vector3 MeasureFist()
    {
        Transform middle = Find(handBone + "Middle1");
        Transform index = Find(handBone + "Index1");
        Transform little = Find(handBone + "Pinky1");
        if (middle == null || index == null || little == null)
            return Vector3.zero;

        Vector3 along = middle.position - _hand.position;
        Vector3 palm = Vector3.Cross(index.position - little.position, along).normalized; // the sign is that of a left hand
        return _hand.InverseTransformPoint(_hand.position + along * 0.786f + palm * (0.059f * transform.lossyScale.y));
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
        Vector3 slip = _grip.position - _hand.TransformPoint(fistInHand);
        float distance = slip.magnitude / Mathf.Max(1e-4f, transform.lossyScale.y);
        float hold = _ai != null && _ai.IsDead
            ? 0f
            : 1f - Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(holdDistance, releaseDistance, distance));
        _share = Mathf.MoveTowards(_share, hold, Time.deltaTime / blendSeconds);
        if (_share <= 0f)
            return;

        // The hand keeps its turn and is only shifted, so the fist lands on the grip exactly.
        Quaternion rotation = _hand.rotation;
        Quaternion before = _arm.rotation;
        ClownLimbReach.Reach(_arm, _forearm, _hand, ElbowHinge(), _hand.position + slip * _share);
        if (_armTwist != null)
            _armTwist.rotation = _arm.rotation * Quaternion.Inverse(before) * _armTwist.rotation;
        _hand.rotation = rotation;
    }

    /// <summary>The axis his elbow bends about: from the pose while it is bent, otherwise the last one that was clear.</summary>
    Vector3 ElbowHinge()
    {
        Vector3 upper = _forearm.position - _arm.position;
        Vector3 lower = _hand.position - _forearm.position;
        Vector3 hinge = Vector3.Cross(lower, upper);
        if (hinge.magnitude > ClearBend * upper.magnitude * lower.magnitude)
            _hingeInForearm = _forearm.InverseTransformDirection(hinge.normalized);
        return _forearm.TransformDirection(_hingeInForearm);
    }
}
