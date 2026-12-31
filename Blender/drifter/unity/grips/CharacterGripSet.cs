using System;
using UnityEngine;

/// <summary>
/// One character's own grips: for every held item where it sits in his hand, how the hand stands to it and how his
/// fingers are bent. The shared hold clips and the item prefabs know nothing of this, so nobody else's holds change.
///
/// Solved offline on the character's hand mesh (Blender/drifter/holds.py) and written by the editor class
/// CharacterGripImporter; read by <see cref="CharacterGripPose"/>. Not meant to be edited by hand: solve and import again.
/// Metres and rotations in Unity's axes; "hand" means the local space of the hand bone.
/// </summary>
public class CharacterGripSet : ScriptableObject
{
    /// <summary>The bones of one arm by name, and how they are turned against their parents in the T-pose.</summary>
    [Serializable]
    public class ArmBones
    {
        public string shoulder;
        public string upperArm;
        public string forearm;
        public string hand;
        [Tooltip("Thumb 1-3, index, middle, ring, little. The order of Grip.right and Grip.left.")]
        public string[] fingers;
        public Quaternion handRest;
        public Quaternion[] fingerRest;
    }

    [Serializable]
    public class Socket
    {
        public string name;
        public Vector3 position;
        public Quaternion rotation;
    }

    [Serializable]
    public class Grip
    {
        public string name;
        [Tooltip("Chosen by what the player does (harmonica at the mouth, lobby), never by the item alone.")]
        public bool chosenByState;

        [Header("Which item")]
        public int[] itemTypeIds;
        public HeldGripStyle gripStyle;
        public string itemMesh;
        public float itemRootScale;

        [Header("Right hand")]
        [Tooltip("The socket the item's grip point is seated on, and where it has to be while this item is held (hand). Empty for an item that is not seated on the hand.")]
        public string socketName;
        public Vector3 socketPosition;
        public Quaternion socketRotation;
        [Tooltip("Off for sword and crowbar, which swing with their clips, and where something else turns the hand (harmonica at the mouth, lobby).")]
        public bool turnsHand;
        [Tooltip("Rotation the hand has to end with, in the player's axes, looking level.")]
        public Quaternion handInPlayer;
        [Tooltip("Local rotations of the finger bones, order ArmBones.fingers. Empty = leave the hand alone.")]
        public Quaternion[] right;
        [Tooltip("The hand belongs at a fixed place on the item (StarBall, which hangs in front of the chest).")]
        public bool rightOnItem;
        public Vector3 rightHandPosition;
        public Quaternion rightHandRotation;

        [Header("Left hand")]
        public Quaternion[] left;
        public bool leftOnItem;
        [Tooltip("Hand bone in the item's axes; metres with the item's own scale already in them.")]
        public Vector3 leftHandPosition;
        public Quaternion leftHandRotation;
    }

    [Tooltip("Mark of the hand mesh the grips were solved on. A changed hand needs new grips.")]
    public string handChecksum;
    public ArmBones rightArm;
    public ArmBones leftArm;
    [Tooltip("Where the sockets are for an item that has no grip here.")]
    public Socket[] sockets;
    public Grip[] grips;

    public Grip FindByName(string gripName)
    {
        if (grips == null)
            return null;

        for (int i = 0; i < grips.Length; i++)
        {
            if (grips[i].name == gripName)
                return grips[i];
        }
        return null;
    }

    /// <summary>
    /// The grip for this item, or null. Keys and tickets share a type id, and so do the two balls, and the key in the
    /// first level's start room is smaller than the others: of the grips with the item's type id the one with the same
    /// grip style wins, then the same mesh, then the nearest size. Only for when the item changes; it allocates.
    /// </summary>
    public Grip FindFor(GrabbableInventoryItem item)
    {
        if (item == null || grips == null)
            return null;

        MeshFilter[] meshes = item.GetComponentsInChildren<MeshFilter>(true);
        float scale = Mathf.Max(1e-6f, Mathf.Abs(item.transform.localScale.x));
        Grip best = null;
        float bestMiss = float.MaxValue;
        for (int i = 0; i < grips.Length; i++)
        {
            Grip grip = grips[i];
            if (grip.chosenByState || Array.IndexOf(grip.itemTypeIds, item.ItemTypeId) < 0)
                continue;

            // The logarithm of a size ratio stays far below 10, so style decides before mesh and mesh before size.
            float miss = Mathf.Abs(Mathf.Log(scale / Mathf.Max(1e-6f, grip.itemRootScale)));
            if (grip.gripStyle != item.GripStyle)
                miss += 1000f;
            if (!HasMesh(meshes, grip.itemMesh))
                miss += 100f;
            if (miss < bestMiss)
            {
                bestMiss = miss;
                best = grip;
            }
        }
        return best;
    }

    static bool HasMesh(MeshFilter[] meshes, string meshName)
    {
        for (int i = 0; i < meshes.Length; i++)
        {
            Mesh mesh = meshes[i].sharedMesh;
            if (mesh != null && mesh.name == meshName)
                return true;
        }
        return false;
    }
}
