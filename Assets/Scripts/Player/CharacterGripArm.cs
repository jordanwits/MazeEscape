using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// The bones of one arm and the three things a grip does to them: turn the hand, bring the hand to a place, bend the
/// fingers. Used by <see cref="CharacterGripPose"/> (right) and <see cref="CharacterGripLeftHand"/> (left). Works on
/// what the Animator has just written, so nothing adds up from frame to frame.
/// </summary>
public class CharacterGripArm
{
    /// <summary>How far the shoulder may come along when the arm alone is too short, radians.</summary>
    const float MaxShoulderTurn = 20f * Mathf.Deg2Rad;

    readonly Transform _shoulder; // may be missing; then it just does not help
    readonly Transform _upperArm;
    readonly Transform _forearm;
    readonly Transform[] _fingers;
    readonly Quaternion _handRest;
    readonly Vector3 _forearmAxis;

    public Transform Hand { get; }

    CharacterGripArm(Transform shoulder, Transform upperArm, Transform forearm, Transform hand, Transform[] fingers, Quaternion handRest)
    {
        _shoulder = shoulder;
        _upperArm = upperArm;
        _forearm = forearm;
        Hand = hand;
        _fingers = fingers;
        _handRest = handRest;
        _forearmAxis = hand.localPosition.normalized;
    }

    /// <summary>Finds the bones by name under <paramref name="root"/>. Null, and the first missing name, if one is not there.</summary>
    public static CharacterGripArm Find(Transform root, CharacterGripSet.ArmBones bones, out string missing)
    {
        missing = null;
        if (bones == null || bones.fingers == null || string.IsNullOrEmpty(bones.hand))
        {
            missing = "(no bone names in the grip set)";
            return null;
        }

        var byName = new Dictionary<string, Transform>();
        foreach (Transform t in root.GetComponentsInChildren<Transform>(true))
        {
            if (!byName.ContainsKey(t.name))
                byName.Add(t.name, t);
        }

        var fingers = new Transform[bones.fingers.Length];
        byName.TryGetValue(bones.shoulder ?? "", out Transform shoulder);
        Transform upperArm = Take(byName, bones.upperArm, ref missing);
        Transform forearm = Take(byName, bones.forearm, ref missing);
        Transform hand = Take(byName, bones.hand, ref missing);
        for (int i = 0; i < fingers.Length; i++)
            fingers[i] = Take(byName, bones.fingers[i], ref missing);

        return missing == null ? new CharacterGripArm(shoulder, upperArm, forearm, hand, fingers, bones.handRest) : null;
    }

    static Transform Take(Dictionary<string, Transform> byName, string bone, ref string missing)
    {
        if (byName.TryGetValue(bone, out Transform t))
            return t;
        missing ??= bone;
        return null;
    }

    /// <summary>
    /// Turns the hand towards <paramref name="rotation"/> (world). <paramref name="later"/> is a turn somebody still adds
    /// to the hand after us; it is taken out here, so that the hand ends where it should.
    /// </summary>
    /// <param name="forearmWeight">How much of its share of the wrist roll the forearm takes over, 0..1.</param>
    /// <param name="maxWristRoll">Radians of roll the wrist may keep.</param>
    public void TurnHand(Quaternion rotation, float weight, Quaternion later, float forearmWeight, float maxWristRoll)
    {
        Quaternion final = CharacterGripMath.Blend(later * Hand.rotation, rotation, weight);
        RollForearm(final, forearmWeight, maxWristRoll);
        Hand.rotation = CharacterGripMath.Inverse(later) * final;
    }

    /// <summary>
    /// Brings the hand to a place in the world with a two-bone bend of the arm; the elbow stays on its side. If the place
    /// is out of reach, the shoulder comes forward first, as it does on a person.
    /// </summary>
    public void PlaceHand(Vector3 position, Quaternion rotation, float weight, float maxWristRoll)
    {
        Vector3 target = Vector3.Lerp(Hand.position, position, weight);
        Quaternion final = CharacterGripMath.Blend(Hand.rotation, rotation, weight);
        if (_shoulder != null)
        {
            // With the weight, because an arm that hangs straight counts as too short even for the place where its hand is.
            _shoulder.rotation = CharacterGripMath.ShoulderTurn(_shoulder.position, _upperArm.position, _forearm.position,
                Hand.position, target, MaxShoulderTurn * weight) * _shoulder.rotation;
        }

        if (CharacterGripMath.TwoBone(_upperArm.position, _forearm.position, Hand.position, target,
                out Quaternion upperTurn, out Quaternion lowerTurn))
        {
            _upperArm.rotation = upperTurn * _upperArm.rotation;
            _forearm.rotation = lowerTurn * _forearm.rotation;
        }

        RollForearm(final, weight, maxWristRoll);
        Hand.rotation = final;
    }

    /// <summary>Bends the fingers from what the clip made of them towards the grip, which itself may lie between two.</summary>
    public void BendFingers(Quaternion[] grip, Quaternion[] towards, float between, float weight)
    {
        if (grip == null || grip.Length < _fingers.Length)
            return;

        for (int i = 0; i < _fingers.Length; i++)
        {
            Quaternion rotation = towards != null ? CharacterGripMath.Blend(grip[i], towards[i], between) : grip[i];
            _fingers[i].localRotation = weight < 1f
                ? CharacterGripMath.Blend(_fingers[i].localRotation, rotation, weight)
                : rotation;
        }
    }

    /// <summary>The wrist lies on the forearm's axis, so this does not move the hand.</summary>
    void RollForearm(Quaternion finalHand, float weight, float maxWristRoll)
    {
        if (weight <= 0f)
            return;

        Quaternion handInForearm = CharacterGripMath.Inverse(_forearm.rotation) * finalHand;
        float roll = CharacterGripMath.WristRoll(handInForearm, _handRest, _forearmAxis);
        float share = CharacterGripMath.ForearmShare(roll, maxWristRoll) * weight;
        _forearm.localRotation = _forearm.localRotation * CharacterGripMath.Turn(_forearmAxis, share);
    }
}
