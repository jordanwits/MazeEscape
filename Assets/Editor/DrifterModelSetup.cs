using UnityEditor;
using UnityEngine;

/// <summary>
/// The Drifter (Blender/drifter), described for <see cref="CharacterModelSetup"/>. His prefabs are made from a Tourist's.
/// </summary>
public static class DrifterModelSetup
{
    [MenuItem("Tools/Players/Set Up Drifter From Blender Export")]
    public static void Run() => Debug.Log(Build());

    public static string Build() => new CharacterModelSetup
    {
        name = "Drifter",
        templateName = "Tourist_Teal",
        templateModelPath = "Assets/Characters/Tourists/Models/Tourist_Teal.fbx",
        lobbyPlace = 0,
        surfaces = new[]
        {
            new CharacterModelSetup.Surface { name = "Drifter_Cloth" },
            new CharacterModelSetup.Surface { name = "Drifter_Fray", texturesOf = "Drifter_Cloth", cutOut = true },
            new CharacterModelSetup.Surface { name = "Drifter_Skin" },
        },
        clothFollowsBody = true,
        headCentre = new Vector3(0f, 1.755f, 0.045f),
        headRadius = 0.125f,
        ankleAboveSole = 0.107f,
        palmInHandGoal = new Vector3(0.0932f, -0.0203f, -0.0312f),
        eyesInBindPose = new Vector3(0f, 1.767f, 0.17f),
        upperArmRadius = 0.075f,
        forearmRadius = 0.053f,
        thighRadius = 0.115f,
        shinRadius = 0.08f,
    }.Build();
}
