using UnityEditor;
using UnityEngine;

/// <summary>
/// The trucker (Blender/trucker), described for <see cref="CharacterModelSetup"/>. His prefabs are made from the Drifter's.
/// </summary>
public static class TruckerModelSetup
{
    [MenuItem("Tools/Players/Set Up Trucker From Blender Export")]
    public static void Run() => Debug.Log(Build());

    public static string Build() => new CharacterModelSetup
    {
        name = "Trucker",
        templateName = "Drifter",
        templateModelPath = "Assets/Characters/Drifter/Models/Drifter.fbx",
        lobbyPlace = 2,
        displayName = "TRUCKER",
        surfaces = new[]
        {
            new CharacterModelSetup.Surface { name = "Trucker_Cloth" },
            new CharacterModelSetup.Surface { name = "Trucker_Skin" },
            new CharacterModelSetup.Surface { name = "Trucker_Hair", cutOut = true },
        },
        armSpread = 5f, // belly and vest need the room
        headCentre = new Vector3(0f, 1.77f, 0.05f),
        headRadius = 0.13f,
        ankleAboveSole = 0.107f,
        palmInHandGoal = new Vector3(0.0904f, -0.0246f, -0.0211f),
        eyesInBindPose = new Vector3(0f, 1.767f, 0.17f),
        upperArmRadius = 0.092f,
        forearmRadius = 0.062f,
        thighRadius = 0.13f,
        shinRadius = 0.086f,
    }.Build();
}
