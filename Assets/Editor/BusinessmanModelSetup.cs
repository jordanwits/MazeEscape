using UnityEditor;
using UnityEngine;

/// <summary>
/// The businessman (Blender/businessman), described for <see cref="CharacterModelSetup"/>. His prefabs are made from the Drifter's.
/// </summary>
public static class BusinessmanModelSetup
{
    [MenuItem("Tools/Players/Set Up Businessman From Blender Export")]
    public static void Run() => Debug.Log(Build());

    public static string Build() => new CharacterModelSetup
    {
        name = "Businessman",
        templateName = "Drifter",
        templateModelPath = "Assets/Characters/Drifter/Models/Drifter.fbx",
        lobbyPlace = 3,
        displayName = "BUSINESSMAN",
        surfaces = new[]
        {
            new CharacterModelSetup.Surface { name = "Businessman_Cloth" },
            new CharacterModelSetup.Surface { name = "Businessman_Skin" },
            new CharacterModelSetup.Surface { name = "Businessman_Hair", cutOut = true },
        },
        headCentre = new Vector3(0f, 1.76f, 0.045f),
        headRadius = 0.1f,
        ankleAboveSole = 0.107f,
        palmInHandGoal = new Vector3(0.0907f, -0.0214f, -0.012f),
        eyesInBindPose = new Vector3(0f, 1.735f, 0.144f),
        upperArmRadius = 0.09f,
        forearmRadius = 0.057f,
        thighRadius = 0.115f,
        shinRadius = 0.078f,
    }.Build();
}
