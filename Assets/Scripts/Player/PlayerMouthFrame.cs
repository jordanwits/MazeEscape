using UnityEngine;

/// <summary>
/// Where this character's face points and where its mouth is, relative to its Humanoid head bone. Read by
/// <see cref="HarmonicaItem.TryGetPlayPose"/> to raise the harmonica to the mouth. Head bones differ between rigs
/// (local axes and size), so a character whose head is not the one the harmonica's own values were measured on
/// carries this on its player prefab root. Characters without it use the harmonica's values, which describe the
/// Survivalist head.
///
/// Local data only: every peer computes the playing pose itself, so this needs no networking.
/// </summary>
[DisallowMultipleComponent]
public class PlayerMouthFrame : MonoBehaviour
{
    [Tooltip("Head-bone-local direction the face looks along.")]
    [SerializeField] Vector3 faceForwardInHead = Vector3.forward;

    [Tooltip("Head-bone-local up direction of the face.")]
    [SerializeField] Vector3 faceUpInHead = Vector3.up;

    [Tooltip("Where the harmonica's mouthpiece rests, relative to the head bone, in face axes (x = right, y = up, "
             + "z = forward), metres: the lip line, or for a covered mouth the outside of whatever covers it.")]
    [SerializeField] Vector3 mouthInFace = new Vector3(0f, 0.015f, 0.150f);

    [Tooltip("Added to the harmonica's own first-person offset (face axes, metres), for a character whose view camera sits "
             + "higher or further ahead than his eyes. Only his own view uses it; teammates see the harmonica at the mouth.")]
    [SerializeField] Vector3 firstPersonShiftInFace;

    public Vector3 FaceForwardInHead => faceForwardInHead;
    public Vector3 FaceUpInHead => faceUpInHead;
    public Vector3 MouthInFace => mouthInFace;
    public Vector3 FirstPersonShiftInFace => firstPersonShiftInFace;
}
