using UnityEngine;

/// <summary>
/// Under a ceiling that makes the grown Clown hunch, the mallet on his shoulder would stand in the ceiling. Then he lets
/// his right arm hang and carries it low at his side; with room above him, and for every blow, it goes back to where the
/// clip has it.
/// <para>Runs on every peer after <see cref="ClownDynamicScale"/>, whose hunch is replicated, and before
/// <see cref="ClownHandGrip"/>, which lets go with the left hand when the mallet leaves it. Purely visual.</para>
/// </summary>
[DefaultExecutionOrder(-55)]
[DisallowMultipleComponent]
public class ClownLowCarry : MonoBehaviour
{
    [Tooltip("Seconds from the shoulder to his side and back.")]
    [SerializeField, Min(0.01f)] float blendSeconds = 0.55f;
    [Tooltip("Seconds until the clip has the mallet back when he strikes. The wind-up starts low as well.")]
    [SerializeField, Min(0.01f)] float strikeBlendSeconds = 0.45f;
    [Tooltip("Hunch from which on he carries it low, and below which it goes up again.")]
    [SerializeField] Vector2 hunchOnOff = new Vector2(0.03f, 0.01f);
    [Tooltip("Part of the swing clip after which the blow is over and the mallet on its way back to the shoulder.")]
    [SerializeField, Range(0f, 1f)] float swingDone = 0.68f;
    [SerializeField] string swingStateName = "Hammer Swing";

    [Header("The hanging arm")]
    [Tooltip("Length of the arm from shoulder to wrist, as a share of the straight arm.")]
    [SerializeField, Range(0.5f, 1f)] float armLength = 0.94f;
    [Tooltip("How far it hangs away from straight down: outwards and backwards.")]
    [SerializeField] Vector2 armLean = new Vector2(0.38f, 0.1f);
    [Tooltip("It swings forwards with the left thigh, by this share.")]
    [SerializeField, Range(0f, 1f)] float armSwing = 0.45f;
    [Tooltip("Degrees by which the head of the mallet hangs below the level, and by which it points away from his leg.")]
    [SerializeField] Vector2 malletDown = new Vector2(16f, 2f);
    [Tooltip("Along the handle towards the head, in the mallet bone's space. Written by the model setup.")]
    [SerializeField] Vector3 handleInMallet = Vector3.forward;
    [Tooltip("The long side of the mallet's head in the mallet bone's space. Written by the model setup.")]
    [SerializeField] Vector3 barrelInMallet = Vector3.right;

    [Header("Rig")]
    [SerializeField] string armBone = "mixamorig:RightArm";
    [SerializeField] string forearmBone = "mixamorig:RightForeArm";
    [SerializeField] string handBone = "mixamorig:RightHand";
    [SerializeField] string knuckleBone = "mixamorig:RightHandMiddle1";
    [Tooltip("Carries the skin of the shoulder. It is a sibling of the arm, so it has to be turned along with it.")]
    [SerializeField] string armTwistBone = "RightArmTwist";
    [SerializeField] string malletBone = "Mallet";
    [SerializeField] string thighBone = "mixamorig:LeftUpLeg";
    [SerializeField] string shinBone = "mixamorig:LeftLeg";

    ClownAI _ai;
    ClownDynamicScale _size;
    Animator _animator;
    int _swingState;
    Transform _arm, _forearm, _hand, _knuckle, _armTwist, _mallet, _thigh, _shin;
    bool _hunched, _low;
    float _share;
    float _side; // which end of the mallet's head is up, 0 = not chosen yet

    void Awake()
    {
        _ai = GetComponent<ClownAI>();
        _size = GetComponent<ClownDynamicScale>();
        _animator = GetComponent<Animator>();
        _swingState = Animator.StringToHash(swingStateName);
        foreach (Transform t in GetComponentsInChildren<Transform>(true))
        {
            if (t.name == armBone) _arm = t;
            else if (t.name == forearmBone) _forearm = t;
            else if (t.name == handBone) _hand = t;
            else if (t.name == knuckleBone) _knuckle = t;
            else if (t.name == armTwistBone) _armTwist = t;
            else if (t.name == malletBone) _mallet = t;
            else if (t.name == thighBone) _thigh = t;
            else if (t.name == shinBone) _shin = t;
        }
        if (_size == null || _animator == null || _arm == null || _forearm == null || _hand == null || _knuckle == null
            || _mallet == null || _thigh == null || _shin == null)
            enabled = false;
    }

    void LateUpdate()
    {
        Vector3 handle = _mallet.TransformDirection(handleInMallet);
        bool striking = IsStriking();
        bool low = !striking && WantsLow(handle);
        _share = Mathf.MoveTowards(_share, low ? 1f : 0f, Time.deltaTime / (striking ? strikeBlendSeconds : blendSeconds));
        if (_share > 0f)
            Lower(handle, Mathf.SmoothStep(0f, 1f, _share));
        else
            _side = 0f;
    }

    bool IsStriking()
    {
        AnimatorStateInfo state = _animator.IsInTransition(0)
            ? _animator.GetNextAnimatorStateInfo(0)
            : _animator.GetCurrentAnimatorStateInfo(0);
        return state.shortNameHash == _swingState && state.normalizedTime < swingDone;
    }

    bool WantsLow(Vector3 handle)
    {
        if (_ai != null && _ai.IsDead)
            return _hunched = _low = false;

        _hunched = _size.Hunch > (_hunched ? hunchOnOff.y : hunchOnOff.x);
        // Clips that drag it along the floor (dazzled) need no help. Between knee and chest it stays as it was.
        float height = Vector3.Dot(_mallet.position + handle * (0.4f * transform.lossyScale.y) - transform.position, transform.up)
            / transform.lossyScale.y;
        if (height > 1.1f)
            _low = true;
        else if (height < 0.5f)
            _low = false;
        return _hunched && _low;
    }

    void Lower(Vector3 handle, float share)
    {
        Vector3 up = transform.up;
        Vector3 right = transform.right;
        Vector3 ahead = transform.forward;
        Vector3 root = _arm.position;
        Vector3 upper = _forearm.position - root;
        Vector3 lower = _hand.position - _forearm.position;
        float stride = Vector3.Dot((_shin.position - _thigh.position).normalized, ahead) * armSwing;

        // The arm hangs, the handle points ahead, the hand hangs on from the forearm as straight as the handle lets it.
        Vector3 hang = (-up + right * armLean.x + ahead * (stride - armLean.y)).normalized;
        float down = malletDown.x * Mathf.Deg2Rad;
        Vector3 handleTo = (ahead * Mathf.Cos(down) - up * (Mathf.Sin(down) - 0.5f * stride)
            + right * Mathf.Sin(malletDown.y * Mathf.Deg2Rad)).normalized;
        Quaternion toHand = Quaternion.LookRotation(handleTo, hang)
            * Quaternion.Inverse(Quaternion.LookRotation(handle, _knuckle.position - _hand.position));
        Quaternion handTo = Quaternion.Slerp(_hand.rotation, toHand * _hand.rotation, share);

        // On the way there it passes outside of him.
        Vector3 from = _hand.position - root;
        Vector3 way = Vector3.Lerp(from.normalized, hang, share) + right * (0.4f * Mathf.Sin(share * Mathf.PI));
        float reach = Mathf.Lerp(from.magnitude, (upper.magnitude + lower.magnitude) * armLength, share);
        Vector3 hinge = Vector3.Lerp(Vector3.Cross(lower, upper).normalized, right, share);

        Quaternion before = _arm.rotation;
        ClownLimbReach.Reach(_arm, _forearm, _hand, hinge, root + way.normalized * reach);
        if (_armTwist != null)
            _armTwist.rotation = _arm.rotation * Quaternion.Inverse(before) * _armTwist.rotation;
        _hand.rotation = handTo;

        // The head of the mallet upright, or it would beat against his knee: it rolls in the fist. Both ways round are alike,
        // so it takes the shorter one and keeps to it: near a quarter turn it would jump from one to the other.
        handle = _mallet.TransformDirection(handleInMallet);
        Vector3 barrel = _mallet.TransformDirection(barrelInMallet);
        if (_side == 0f)
            _side = Vector3.Dot(barrel, up) < 0f ? -1f : 1f;
        barrel *= _side;
        float roll = Vector3.SignedAngle(barrel, Vector3.ProjectOnPlane(up, handle), handle);
        _mallet.rotation = Quaternion.AngleAxis(roll * share, handle) * _mallet.rotation;
    }
}
