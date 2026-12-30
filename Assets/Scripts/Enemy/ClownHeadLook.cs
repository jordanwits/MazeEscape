using UnityEngine;

/// <summary>
/// Turns the Clown's face and eyes towards whoever <see cref="ClownDynamicScale.LookTarget"/> names. The server picks
/// that player and replicates only who it is; every peer finds the turn for itself, so nothing is streamed.
/// <para>Runs last of everything that moves his trunk, so that hunch, sway and lean are already in the pose it aims from,
/// and before <see cref="ClownHandGrip"/>. With no target (blinded, searching, dead, nobody near) the clip has his head.</para>
/// </summary>
[DefaultExecutionOrder(-40)]
[DisallowMultipleComponent]
public class ClownHeadLook : MonoBehaviour
{
    [SerializeField] ClownDynamicScale dynamicScale;

    [Header("Head")]
    [Tooltip("Max angle (deg) the head/neck may turn sideways toward the player so it never breaks the neck.")]
    [SerializeField, Range(0f, 90f)] float maxHeadLookAngle = 72f;
    [Tooltip("Max angle (deg) the head may tip up or down toward the player.")]
    [SerializeField, Range(0f, 90f)] float maxHeadTiltAngle = 60f;
    [Tooltip("Somebody this far (deg) round behind him he starts to let go of, and at the second angle he looks ahead again: "
        + "the head never has to jump from one shoulder to the other.")]
    [SerializeField] Vector2 letGoBehind = new Vector2(115f, 165f);
    [Tooltip("Fraction of the turn taken by the neck before the head finishes the aim (0 = head only).")]
    [SerializeField, Range(0f, 0.9f)] float neckLookShare = 0.3f;
    [Tooltip("How fast the head closes on a new target, 1/s. Following somebody it already looks at, it does not lag.")]
    [SerializeField, Min(1f)] float headLookLerpSpeed = 10f;
    [Tooltip("...but never turns faster than this (deg/s).")]
    [SerializeField, Min(1f)] float maxHeadLookSpeed = 500f;
    [Tooltip("Aim at the player's position plus this height (m) so the Clown looks at their head, not feet.")]
    [SerializeField] float headLookEyeHeight = 1.5f;
    [Tooltip("Head-bone-local direction out of the face. Zero = measured at start from the modelled pose, in which he looks straight ahead.")]
    [SerializeField] Vector3 headFaceAxisLocal = Vector3.zero;

    [Header("Eyes")]
    [Tooltip("Max angle (deg) an eye turns out of the middle of its socket.")]
    [SerializeField, Range(0f, 30f)] float maxEyeAngle = 14f;
    [Tooltip("Seconds in which the eyes go from the clip to the player and back. Shorter than the head takes: eyes arrive first.")]
    [SerializeField, Min(0.01f)] float eyeBlendSeconds = 0.08f;

    [Header("Rig")]
    [SerializeField] string neckBone = "mixamorig:Neck";
    [SerializeField] string headBone = "mixamorig:Head";
    [SerializeField] string[] eyeBones = { "EyeL", "EyeR" };

    /// <summary>A small turn is followed at once, up to this many degrees per second; what is beyond it is caught up with.</summary>
    const float TrackingSpeed = 150f;

    Transform _neck, _head;
    Transform[] _eyes;
    Quaternion[] _eyeRest; // modelled: straight out of the socket
    Quaternion[] _eyeInClip;
    Quaternion[] _eyeShown; // as the last frame left it
    Quaternion _neckTurn = Quaternion.identity; // what is added to the clip, in root space
    Quaternion _headTurn = Quaternion.identity;
    float _eyeShare;
    Vector3 _lookPoint;
    float _reach; // 1 while the look point is in front of him or beside him, 0 right behind him
    Transform _target;
    PlayerRagdollController _targetRagdoll;

    void Awake()
    {
        if (dynamicScale == null)
            dynamicScale = GetComponent<ClownDynamicScale>();
        _neck = Find(neckBone);
        _head = Find(headBone);
        if (dynamicScale == null || _head == null)
        {
            enabled = false;
            return;
        }

        if (headFaceAxisLocal.sqrMagnitude < 1e-6f)
            headFaceAxisLocal = _head.InverseTransformDirection(transform.forward);
        headFaceAxisLocal.Normalize();

        _eyes = new Transform[eyeBones.Length];
        _eyeRest = new Quaternion[eyeBones.Length];
        _eyeInClip = new Quaternion[eyeBones.Length];
        _eyeShown = new Quaternion[eyeBones.Length];
        for (int i = 0; i < _eyes.Length; i++)
        {
            Transform eye = Find(eyeBones[i]);
            if (eye == null || eye.parent != _head)
                continue; // a rig without movable eyes
            _eyes[i] = eye;
            _eyeRest[i] = eye.localRotation;
        }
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
        FollowTarget();
        if (_neck != null && neckLookShare > 0.001f)
        {
            Quaternion aim = Quaternion.Slerp(Quaternion.identity, AimDelta(_neck), neckLookShare);
            Add(_neck, ref _neckTurn, aim, neckLookShare * dt);
        }
        Add(_head, ref _headTurn, AimDelta(_head), (1f - neckLookShare) * dt);
        TurnEyes(dt);
    }

    void FollowTarget()
    {
        Transform target = dynamicScale.LookTarget;
        if (target != _target)
        {
            _target = target;
            _targetRagdoll = target != null ? target.GetComponent<PlayerRagdollController>() : null;
        }

        if (_target == null)
            return;

        // Somebody he has knocked down lies where the body is; the player's root stays where he was hit.
        Transform body = _targetRagdoll != null && _targetRagdoll.IsRagdolled ? _targetRagdoll.HipsTransform : null;
        _lookPoint = body != null ? body.position : _target.position + Vector3.up * headLookEyeHeight;

        SetReach();
    }

    void SetReach()
    {
        Vector3 way = transform.InverseTransformDirection(_lookPoint - _head.position);
        _reach = 1f - Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(letGoBehind.x, letGoBehind.y, Mathf.Abs(Yaw(way))));
    }

    static float Yaw(Vector3 way) => Mathf.Atan2(way.x, way.z) * Mathf.Rad2Deg;

    static float Tilt(Vector3 way) => Mathf.Asin(Mathf.Clamp(way.normalized.y, -1f, 1f)) * Mathf.Rad2Deg;

    /// <summary>World-space turn that brings the face, as <paramref name="bone"/> carries it, onto the target. None without
    /// a target. Sideways and up or down are turned apart: the shortest way to somebody behind him leads over the top of
    /// his head, which tips it onto his shoulder.</summary>
    Quaternion AimDelta(Transform bone)
    {
        if (_target == null)
            return Quaternion.identity;

        Quaternion body = transform.rotation, toBody = Quaternion.Inverse(body);
        Vector3 face = toBody * (_head.rotation * headFaceAxisLocal);
        Vector3 wanted = toBody * (_lookPoint - bone.position);
        if (wanted.sqrMagnitude < 1e-4f)
            return Quaternion.identity;

        float from = Yaw(face);
        float turn = Mathf.Clamp(Mathf.DeltaAngle(from, Yaw(wanted)), -maxHeadLookAngle, maxHeadLookAngle) * _reach;
        float tilt = Mathf.Clamp(Tilt(wanted) - Tilt(face), -maxHeadTiltAngle, maxHeadTiltAngle) * _reach;
        Quaternion delta = Quaternion.AngleAxis(from + turn, Vector3.up) * Quaternion.AngleAxis(-tilt, Vector3.right) * Quaternion.AngleAxis(-from, Vector3.up);
        return body * delta * toBody;
    }

    /// <summary>Lets the added turn catch up with its goal, then adds it to the clip's pose. Kept relative to his body, so
    /// that he does not have to find the player again whenever he turns.</summary>
    /// <param name="dt">Seconds, times the bone's share of the turn: neck and head move at the same time.</param>
    void Add(Transform bone, ref Quaternion turn, Quaternion goal, float dt)
    {
        Quaternion body = transform.rotation;
        goal = Quaternion.Inverse(body) * goal * body;
        float behind = Quaternion.Angle(turn, goal);
        turn = Quaternion.RotateTowards(turn, goal, Mathf.Min(TrackingSpeed + behind * headLookLerpSpeed, maxHeadLookSpeed) * dt);
        bone.rotation = body * turn * Quaternion.Inverse(body) * bone.rotation;
    }

    void TurnEyes(float dt)
    {
        bool wereTurned = _eyeShare > 0f;
        _eyeShare = Mathf.MoveTowards(_eyeShare, _target != null ? 1f : 0f, dt / eyeBlendSeconds);
        if (_eyeShare <= 0f && !wereTurned)
            return;

        for (int i = 0; i < _eyes.Length; i++)
        {
            Transform eye = _eyes[i];
            if (eye == null)
                continue;
            // The Animator does not write a bone again that no clip moves; then this is still the turn from the last frame.
            if (!eye.localRotation.Equals(_eyeShown[i]))
                _eyeInClip[i] = eye.localRotation;
            Vector3 wanted = _head.InverseTransformDirection(_lookPoint - eye.position);
            Vector3 gaze = Vector3.RotateTowards(headFaceAxisLocal, wanted.normalized, maxEyeAngle * _reach * Mathf.Deg2Rad, 0f);
            Quaternion aimed = Quaternion.FromToRotation(headFaceAxisLocal, gaze) * _eyeRest[i];
            eye.localRotation = Quaternion.Slerp(_eyeInClip[i], aimed, _eyeShare);
            _eyeShown[i] = eye.localRotation;
        }
    }
}
