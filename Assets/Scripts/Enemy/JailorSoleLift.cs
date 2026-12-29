using UnityEngine;

/// <summary>
/// Lifts the Jailor's body by however far his lowest sole is under the floor. Every clip keeps its feet on the
/// floor, but a crossfade averages two poses, and out of a run the average pushes a foot up to 14 cm into the
/// ground. Runs on every peer after the Animator and before <see cref="JailorAI"/> reads the hand for the
/// prisoner; purely visual.
/// </summary>
[DefaultExecutionOrder(-50)]
[DisallowMultipleComponent]
public class JailorSoleLift : MonoBehaviour
{
    [SerializeField] string hipsBone = "mixamorig:Hips";
    [SerializeField] string[] footBones = { "mixamorig:LeftFoot", "mixamorig:RightFoot" };
    [SerializeField] string[] toeBones = { "mixamorig:LeftToeBase", "mixamorig:RightToeBase" };
    [Tooltip("Metres from the ankle back to the heel and from the toe joint on to the toe tips.")]
    [SerializeField, Min(0f)] float heelBehindAnkle = 0.09f;
    [SerializeField, Min(0f)] float toesBeyondJoint = 0.11f;
    [Tooltip("Soles may sink this far before he is lifted (soft skin, uneven floor).")]
    [SerializeField, Min(0f)] float tolerance = 0.008f;
    [Tooltip("Never lifted more than this.")]
    [SerializeField, Min(0f)] float maxLift = 0.2f;
    [Tooltip("Rising or falling faster than this (m/s) he is in a jump: the floor is no longer at his root and nothing is lifted.")]
    [SerializeField, Min(0f)] float airborneSpeed = 1.5f;

    Transform _hips;
    Transform[] _bones;
    Vector3[] _solePoints;
    float _lastHeight;

    void Awake()
    {
        _hips = Find(hipsBone);
        int feet = Mathf.Min(footBones.Length, toeBones.Length);
        _bones = new Transform[feet * 3];
        _solePoints = new Vector3[feet * 3];
        for (int i = 0; i < feet; i++)
        {
            Transform foot = Find(footBones[i]);
            Transform toe = Find(toeBones[i]);
            if (foot == null || toe == null)
            {
                _hips = null;
                break;
            }

            // The rig rests with flat soles on the root's height, so the floor under each joint is the sole.
            Vector3 ahead = toe.position - foot.position;
            ahead.y = 0f;
            ahead.Normalize();
            SetPoint(i * 3, foot, foot.position - ahead * heelBehindAnkle);
            SetPoint(i * 3 + 1, foot, toe.position);
            SetPoint(i * 3 + 2, toe, toe.position + ahead * toesBeyondJoint);
        }

        if (_hips == null)
            enabled = false;
    }

    void SetPoint(int index, Transform bone, Vector3 above)
    {
        above.y = transform.position.y;
        _bones[index] = bone;
        _solePoints[index] = bone.InverseTransformPoint(above);
    }

    Transform Find(string boneName)
    {
        foreach (Transform t in GetComponentsInChildren<Transform>(true))
            if (t.name == boneName)
                return t;
        return null;
    }

    void OnEnable()
    {
        _lastHeight = transform.position.y;
    }

    void LateUpdate()
    {
        float height = transform.position.y;
        bool airborne = Mathf.Abs(height - _lastHeight) > airborneSpeed * Time.deltaTime;
        _lastHeight = height;
        if (airborne)
            return;

        float lowest = float.PositiveInfinity;
        for (int i = 0; i < _bones.Length; i++)
            lowest = Mathf.Min(lowest, _bones[i].TransformPoint(_solePoints[i]).y);

        float under = height - lowest;
        if (under > tolerance)
            _hips.position += Vector3.up * Mathf.Min(under - tolerance, maxLift);
    }
}
