using UnityEditor;
using UnityEngine;

/// <summary>
/// The night nurse (Blender/nurse), described for <see cref="CharacterModelSetup"/>. Her prefabs are made from the
/// Drifter's.
/// </summary>
public static class NurseModelSetup
{
    [MenuItem("Tools/Players/Set Up Nurse From Blender Export")]
    public static void Run() => Debug.Log(Build());

    public static string Build() => new CharacterModelSetup
    {
        name = "Nurse",
        templateName = "Drifter",
        templateModelPath = "Assets/Characters/Drifter/Models/Drifter.fbx",
        lobbyPlace = 1,
        displayName = "NURSE",
        surfaces = new[]
        {
            new CharacterModelSetup.Surface { name = "Nurse_Cloth" },
            new CharacterModelSetup.Surface { name = "Nurse_Skin" },
            new CharacterModelSetup.Surface { name = "Nurse_Hair", cutOut = true },
        },
        headCentre = new Vector3(0f, 1.755f, 0.05f),
        headRadius = 0.115f,
        ankleAboveSole = 0.132f,
        palmInHandGoal = new Vector3(0.0658f, -0.027f, 0.0093f),
        eyesInBindPose = new Vector3(0f, 1.767f, 0.17f),
        upperArmRadius = 0.059f,
        forearmRadius = 0.05f,
        thighRadius = 0.11f,
        shinRadius = 0.073f,
    }.Build();
}
