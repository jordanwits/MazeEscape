using UnityEngine;

/// <summary>
/// Brings the left hand onto the flare gun and closes its fingers. Has to run after HeldItemHandSocketFollow (700): only
/// then is the gun in its final place, and the follower has just swung both arms with the view, each about its own
/// shoulder, which pulls the hands apart. Lets go while the reload shows, because then the left hand fetches the round.
/// When the gun leaves the hand, the left hand lets go of the place where it was, instead of snapping back to the clip.
/// Works with <see cref="CharacterGripPose"/> on the same object.
/// </summary>
[DisallowMultipleComponent]
[DefaultExecutionOrder(710)]
[RequireComponent(typeof(CharacterGripPose))]
public class CharacterGripLeftHand : MonoBehaviour
{
    [Tooltip("Seconds for the left hand to let go of the gun for a reload, and to come back.")]
    [SerializeField, Min(0.01f)] float releaseSeconds = 0.15f;

    CharacterGripPose _pose;
    float _weight;

    // The place the left hand is on, or is still letting go of, in the player's axes.
    CharacterGripSet.Grip _grip;
    Vector3 _positionInPlayer;
    Quaternion _rotationInPlayer;

    void Awake()
    {
        _pose = GetComponent<CharacterGripPose>();
    }

    void LateUpdate()
    {
        if (_pose.HandWeight <= 0f)
        {
            _weight = 0f;
            return;
        }

        bool holds = false;
        Vector3 origin = transform.position;
        Quaternion player = transform.rotation;
        if (_pose.TryGetSupportGrip(out GrabbableInventoryItem item, out CharacterGripSet.Grip grip))
        {
            Transform held = item.transform;
            Quaternion toPlayer = CharacterGripMath.Inverse(player);
            _grip = grip;
            _positionInPlayer = toPlayer * (held.position + held.rotation * (grip.leftHandPosition * _pose.Scale) - origin);
            _rotationInPlayer = toPlayer * held.rotation * grip.leftHandRotation;
            holds = !(item is FlareGunItem gun && gun.IsReloadVisualActive);
        }

        _weight = Mathf.MoveTowards(_weight, holds ? 1f : 0f, Time.deltaTime / releaseSeconds);
        float weight = _weight * _pose.HandWeight;
        if (weight <= 0f)
            return;

        _pose.LeftArm.PlaceHand(origin + player * _positionInPlayer, player * _rotationInPlayer, weight, _pose.MaxWristRoll);
        _pose.LeftArm.BendFingers(_grip.left, null, 0f, weight);
    }
}
