using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using Unity.Netcode;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Puts the Drifter exported from Blender (Blender/drifter) into the game: import settings for model and textures, his
/// three materials, his player prefab and his lobby figure. Safe to run again after every export. The prefabs start as
/// copies of a Tourist's, so everything that makes a player work comes from there; this script exchanges the body and
/// what depends on its measurements. No other character is touched. Sibling of <see cref="ClownModelSetup"/>.
/// </summary>
public static class DrifterModelSetup
{
    const string Folder = "Assets/Characters/Drifter/";
    const string ModelPath = Folder + "Models/Drifter.fbx";
    const string TextureFolder = Folder + "Textures/";
    const string MaterialFolder = Folder + "Materials/";
    const string PlayerPrefabPath = "Assets/Prefabs/Characters/Player_Drifter.prefab";
    const string LobbyPrefabPath = "Assets/Prefabs/Characters/Drifter.prefab";
    /// <summary>Whose prefabs his are made from, and whose bone names tell Unity which bone is which.</summary>
    const string TemplatePlayerPath = "Assets/Prefabs/Characters/Player_Tourist_Teal.prefab";
    const string TemplateLobbyPath = "Assets/Prefabs/Characters/Tourist_Teal.prefab";
    const string TemplateModelPath = "Assets/Characters/Tourists/Models/Tourist_Teal.fbx";
    const string TemplateName = "Tourist_Teal";
    /// <summary>His own grips for the held items and the rules that keep his clothes on him, both worked out in Blender.</summary>
    const string HoldsPath = "Blender/export/drifter/Drifter_holds.json";
    const string DrivePath = "Blender/export/drifter/Drifter_drive.json";
    const string GripsAssetPath = Folder + "Drifter_Grips.asset";
    const string DriveAssetPath = Folder + "Drifter_drive.json";
    const string PortraitPath = "Assets/Textures/UI/Portraits/Drifter.png";
    const string TemplatePortraitPath = "Assets/Textures/UI/Portraits/Tourist_Teal.png";
    const string NetworkPrefabsPath = "Assets/Resources/DefaultNetworkPrefabs.asset";
    const string SettingsPath = "Assets/Resources/MultiplayerProjectSettings.asset";
    /// <summary>Which of the four characters in the lobby he is (0 = the first).</summary>
    const int LobbyPlace = 0;
    const string RigObject = "Drifter";
    const string BonePrefix = "mixamorig:";
    const string ClothMaterial = "Drifter_Cloth", SkinMaterial = "Drifter_Skin", FrayMaterial = "Drifter_Fray";

    // Measured on him in the pose he is bound in, metres from the ground between his feet.
    static readonly Vector3 HeadCentre = new Vector3(0f, 1.755f, 0.045f);
    const float HeadRadius = 0.125f;
    const float AnkleAboveSole = 0.107f;
    /// <summary>Middle of the palm in the axes of Unity's hand goals ("palmCenterGuess" of the big ball's grip).</summary>
    static readonly Vector3 PalmInHandGoal = new Vector3(0.0932f, -0.0203f, -0.0312f);
    static readonly Vector3 EyesInBindPose = new Vector3(0f, 1.767f, 0.17f);
    /// <summary>His view sits this much above his eyes: PlayerFootIK lowers his hips, and the view with them, about 5 cm in
    /// every walk, which it did not do to the Survivalist (his boots, the mesh it looks at, are out of his own view).</summary>
    const float ViewAboveEyes = 0.05f;

    [MenuItem("Tools/Players/Set Up Drifter From Blender Export")]
    public static void Run() => Debug.Log(Build());

    public static string Build()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
            return "Stop play mode first.";
        var report = new StringBuilder("Drifter\n");
        ImportModel(BuildMaterials(), report);
        CharacterGripSet grips = CharacterGripImporter.Import(HoldsPath, GripsAssetPath);
        float restError = CharacterGripImporter.LargestRestError(grips, AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath), out string bone);
        report.AppendLine((restError > 0.1f ? "CHECK: the grips do not fit the hand: " : "Grips fit the hand: ") + restError.ToString("F3") + " degrees at " + bone);
        FileUtil.ReplaceFile(DrivePath, DriveAssetPath);
        AssetDatabase.ImportAsset(DriveAssetPath);
        BuildPrefab(TemplatePlayerPath, PlayerPrefabPath, report);
        BuildPrefab(TemplateLobbyPath, LobbyPrefabPath, report);
        TakePortrait();
        report.AppendLine(Register());
        return report.ToString();
    }

    // ---------------------------------------------------------------- lobby

    /// <summary>His card in the character select, taken like the others: settled idle, warm light, clear background.</summary>
    static void TakePortrait()
    {
        const int width = 512, height = 640;
        Scene scene = EditorSceneManager.NewPreviewScene();
        var target = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB) { antiAliasing = 8 };
        var picture = new Texture2D(width, height, TextureFormat.RGBA32, false);
        // The render pipeline returns opaque pictures, so he is taken before black and before white: what differs is
        // the background.
        var shots = new Color[2][];
        try
        {
            var figure = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(LobbyPrefabPath), scene);
            AssetDatabase.LoadAssetAtPath<AnimationClip>("Assets/Prefabs/Characters/Animations/Idle.anim").SampleAnimation(figure, 0f);
            Transform head = Bones(figure.transform)[BonePrefix + "Head"];
            // The idle turns his body away; the picture is taken from in front of the face, a little to one side.
            Vector3 ahead = Vector3.ProjectOnPlane(head.forward, Vector3.up).normalized;
            Quaternion front = Quaternion.LookRotation(ahead);
            AddLight(scene, front * Quaternion.Euler(24f, 196f, 0f), new Color(1f, 0.92f, 0.8f), 2f);
            AddLight(scene, front * Quaternion.Euler(8f, 20f, 0f), new Color(0.55f, 0.65f, 1f), 1.3f);
            var camera = new GameObject("Portrait camera").AddComponent<Camera>();
            SceneManager.MoveGameObjectToScene(camera.gameObject, scene);
            camera.scene = scene;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.fieldOfView = 26f;
            camera.nearClipPlane = 0.05f;
            camera.transform.position = head.position + front * new Vector3(0.46f, 0.1f, 1.42f);
            camera.transform.LookAt(head.position + new Vector3(0f, 0.02f, 0f));
            camera.targetTexture = target;
            for (int i = 0; i < 2; i++)
            {
                camera.backgroundColor = i == 0 ? Color.black : Color.white;
                camera.Render();
                RenderTexture.active = target;
                picture.ReadPixels(new Rect(0, 0, width, height), 0, 0);
                RenderTexture.active = null;
                shots[i] = picture.GetPixels();
            }
            camera.targetTexture = null;
            for (int i = 0; i < shots[0].Length; i++)
            {
                Color dark = shots[0][i], light = shots[1][i];
                float alpha = Mathf.Clamp01(1f - (light.r - dark.r + light.g - dark.g + light.b - dark.b) / 3f);
                shots[0][i] = alpha > 0.004f
                    ? new Color(Mathf.Clamp01(dark.r / alpha), Mathf.Clamp01(dark.g / alpha), Mathf.Clamp01(dark.b / alpha), alpha)
                    : Color.clear;
            }
            picture.SetPixels(shots[0]);
            File.WriteAllBytes(PortraitPath, picture.EncodeToPNG());
        }
        finally
        {
            EditorSceneManager.ClosePreviewScene(scene);
            UnityEngine.Object.DestroyImmediate(target);
            UnityEngine.Object.DestroyImmediate(picture);
        }
        AssetDatabase.ImportAsset(PortraitPath);
        var importer = (TextureImporter)AssetImporter.GetAtPath(PortraitPath);
        EditorUtility.CopySerialized(AssetImporter.GetAtPath(TemplatePortraitPath), importer);
        importer.SaveAndReimport();
    }

    static void AddLight(Scene scene, Quaternion direction, Color colour, float strength)
    {
        var light = new GameObject("Portrait light").AddComponent<Light>();
        SceneManager.MoveGameObjectToScene(light.gameObject, scene);
        light.type = LightType.Directional;
        light.color = colour;
        light.intensity = strength;
        light.transform.rotation = direction;
    }

    /// <summary>The first of the four places in the lobby is his, and every game knows his prefab.</summary>
    static string Register()
    {
        var player = AssetDatabase.LoadAssetAtPath<GameObject>(PlayerPrefabPath);
        var list = AssetDatabase.LoadAssetAtPath<NetworkPrefabsList>(NetworkPrefabsPath);
        if (!list.Contains(player))
        {
            list.Add(new NetworkPrefab { Prefab = player });
            EditorUtility.SetDirty(list);
            AssetDatabase.SaveAssetIfDirty(list);
        }

        var settings = AssetDatabase.LoadMainAssetAtPath(SettingsPath);
        var data = new SerializedObject(settings);
        SerializedProperty place = data.FindProperty("lobbyCharacters").GetArrayElementAtIndex(LobbyPlace);
        place.FindPropertyRelative("playerPrefab").objectReferenceValue = player;
        place.FindPropertyRelative("menuPreviewPrefab").objectReferenceValue = AssetDatabase.LoadAssetAtPath<GameObject>(LobbyPrefabPath);
        place.FindPropertyRelative("portrait").objectReferenceValue = AssetDatabase.LoadAssetAtPath<Sprite>(PortraitPath);
        if (LobbyPlace == 0)
            data.FindProperty("playerPrefab").objectReferenceValue = player; // for a player without a choice, as before
        data.ApplyModifiedPropertiesWithoutUndo();
        AssetDatabase.SaveAssetIfDirty(settings);
        return "Lobby place " + (LobbyPlace + 1) + ", portrait " + (place.FindPropertyRelative("portrait").objectReferenceValue != null);
    }

    // ---------------------------------------------------------------- textures and materials

    static Texture2D ImportTexture(string name, bool colour, bool normal, bool alpha, TextureImporterFormat format)
    {
        string path = TextureFolder + name + ".png";
        AssetDatabase.ImportAsset(path);
        if (AssetImporter.GetAtPath(path) is not TextureImporter importer)
            throw new InvalidOperationException("Missing texture " + path);
        importer.textureType = normal ? TextureImporterType.NormalMap : TextureImporterType.Default;
        importer.sRGBTexture = colour;
        importer.alphaSource = alpha ? TextureImporterAlphaSource.FromInput : TextureImporterAlphaSource.None;
        importer.alphaIsTransparency = false;
        importer.mipmapEnabled = true;
        // The loose threads are cut out by the alpha of the cloth colours; without this they would thin out and vanish
        // a few metres away.
        importer.mipMapsPreserveCoverage = colour && alpha;
        importer.alphaTestReferenceValue = 0.5f;
        importer.maxTextureSize = 2048;
        importer.wrapMode = TextureWrapMode.Clamp;
        importer.anisoLevel = 2;
        importer.textureCompression = TextureImporterCompression.Compressed;
        TextureImporterPlatformSettings standalone = importer.GetPlatformTextureSettings("Standalone");
        standalone.overridden = true;
        standalone.maxTextureSize = 2048;
        standalone.format = format;
        standalone.compressionQuality = (int)TextureCompressionQuality.Best;
        importer.SetPlatformTextureSettings(standalone);
        importer.SaveAndReimport();
        return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
    }

    static Dictionary<string, Material> BuildMaterials()
    {
        var result = new Dictionary<string, Material>();
        foreach (string set in new[] { ClothMaterial, SkinMaterial })
        {
            bool cloth = set == ClothMaterial;
            Texture2D colour = ImportTexture(set + "_BaseColor", true, false, cloth, TextureImporterFormat.BC7);
            Texture2D normal = ImportTexture(set + "_Normal", false, true, false, TextureImporterFormat.BC5);
            // Metal in red, occlusion in green, smoothness in alpha: URP Lit reads exactly those, one texture for both slots.
            Texture2D surface = ImportTexture(set + "_MetallicOcclusionSmoothness", false, false, true, TextureImporterFormat.BC7);
            result[set] = BuildMaterial(set, colour, normal, surface, false);
            if (cloth)
                result[FrayMaterial] = BuildMaterial(FrayMaterial, colour, normal, surface, true);
        }
        return result;
    }

    static Material BuildMaterial(string name, Texture2D colour, Texture2D normal, Texture2D surface, bool threads)
    {
        string path = MaterialFolder + name + ".mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        Shader shader = Shader.Find("Universal Render Pipeline/Lit");
        if (material == null)
        {
            material = new Material(shader);
            AssetDatabase.CreateAsset(material, path);
        }
        material.shader = shader;
        material.SetTexture("_BaseMap", colour);
        material.SetColor("_BaseColor", Color.white);
        material.SetTexture("_BumpMap", normal);
        material.SetFloat("_BumpScale", 1f);
        material.SetTexture("_MetallicGlossMap", surface);
        material.SetFloat("_Metallic", 1f);
        material.SetFloat("_Smoothness", 1f);
        material.SetFloat("_SmoothnessTextureChannel", 0f);
        material.SetTexture("_OcclusionMap", surface);
        material.SetFloat("_OcclusionStrength", 1f);
        material.SetFloat("_EnvironmentReflections", 0f); // as on the other rebuilt characters: indoors there is only the sky to reflect
        material.SetFloat("_AlphaClip", threads ? 1f : 0f);
        material.SetFloat("_Cutoff", 0.5f);
        material.SetFloat("_Cull", (float)(threads ? UnityEngine.Rendering.CullMode.Off : UnityEngine.Rendering.CullMode.Back));
        material.doubleSidedGI = threads;
        material.SetOverrideTag("RenderType", threads ? "TransparentCutout" : "Opaque");
        material.renderQueue = threads ? (int)UnityEngine.Rendering.RenderQueue.AlphaTest : -1;
        SetKeyword(material, "_ALPHATEST_ON", threads);
        SetKeyword(material, "_ENVIRONMENTREFLECTIONS_OFF", true);
        SetKeyword(material, "_NORMALMAP", true);
        SetKeyword(material, "_METALLICSPECGLOSSMAP", true);
        SetKeyword(material, "_OCCLUSIONMAP", true);
        EditorUtility.SetDirty(material);
        AssetDatabase.SaveAssetIfDirty(material); // not SaveAssets: that writes other people's unsaved assets too
        return material;
    }

    static void SetKeyword(Material material, string keyword, bool on)
    {
        if (on)
            material.EnableKeyword(keyword);
        else
            material.DisableKeyword(keyword);
    }

    // ---------------------------------------------------------------- model

    static void ImportModel(Dictionary<string, Material> materials, StringBuilder report)
    {
        AssetDatabase.ImportAsset(ModelPath);
        var importer = (ModelImporter)AssetImporter.GetAtPath(ModelPath);
        importer.globalScale = 1f;
        importer.useFileScale = true;
        importer.importCameras = false;
        importer.importLights = false;
        importer.importVisibility = false;
        importer.importConstraints = false;
        importer.importAnimation = false;
        importer.preserveHierarchy = false;
        importer.optimizeGameObjects = false;
        importer.importNormals = ModelImporterNormals.Import;
        importer.importTangents = ModelImporterTangents.CalculateMikk;
        importer.importBlendShapes = true; // the talking mouth, and the clothes following his body
        importer.importBlendShapeNormals = ModelImporterNormals.Import;
        importer.meshCompression = ModelImporterMeshCompression.Off;
        importer.isReadable = false;
        // Fewer triangles the smaller he is on screen, full detail up close. Never below half: the automatic levels
        // after that lose eyes and hair (seen on the Clown).
        importer.generateMeshLods = true;
        importer.maximumMeshLod = 1;
        importer.weldVertices = true;
        importer.indexFormat = ModelImporterIndexFormat.Auto;
        importer.skinWeights = ModelImporterSkinWeights.Standard;
        importer.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
        importer.materialLocation = ModelImporterMaterialLocation.InPrefab;
        foreach (KeyValuePair<string, Material> material in materials)
            importer.AddRemap(new AssetImporter.SourceAssetIdentifier(typeof(Material), material.Key), material.Value);
        importer.animationType = ModelImporterAnimationType.Human;
        importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        importer.SaveAndReimport();

        // Unity's guess at the bones is not used: same bone names as the Tourists, so the same mapping, and the T-pose
        // exactly as it was exported.
        HumanDescription template = ((ModelImporter)AssetImporter.GetAtPath(TemplateModelPath)).humanDescription;
        GameObject copy = UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath));
        try
        {
            HumanDescription description = importer.humanDescription;
            description.human = template.human;
            description.skeleton = copy.GetComponentsInChildren<Transform>(true).Select(t => new SkeletonBone
            { name = t.name, position = t.localPosition, rotation = t.localRotation, scale = t.localScale }).ToArray();
            description.upperArmTwist = template.upperArmTwist;
            description.lowerArmTwist = template.lowerArmTwist;
            description.upperLegTwist = template.upperLegTwist;
            description.lowerLegTwist = template.lowerLegTwist;
            description.armStretch = template.armStretch;
            description.legStretch = template.legStretch;
            description.feetSpacing = template.feetSpacing;
            description.hasTranslationDoF = template.hasTranslationDoF;
            importer.humanDescription = description;
        }
        finally
        {
            UnityEngine.Object.DestroyImmediate(copy);
        }
        importer.SaveAndReimport();

        Avatar avatar = LoadAvatar();
        report.AppendLine("Avatar valid " + avatar.isValid + ", human " + avatar.isHuman + ", bones " + importer.humanDescription.human.Length);
        foreach (SkinnedMeshRenderer skin in AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath).GetComponentsInChildren<SkinnedMeshRenderer>(true))
            report.AppendLine(skin.name + ": " + skin.sharedMesh.triangles.Length / 3 + " triangles, " + skin.sharedMesh.lodCount + " detail levels, "
                + skin.sharedMesh.blendShapeCount + " shapes, materials " + string.Join(" ", skin.sharedMaterials.Select(m => m ? m.name : "NONE")));
    }

    static Avatar LoadAvatar() => AssetDatabase.LoadAllAssetsAtPath(ModelPath).OfType<Avatar>().Single();

    // ---------------------------------------------------------------- prefabs

    static void BuildPrefab(string templatePath, string prefabPath, StringBuilder report)
    {
        // A copy of the file, not a variant: changes to the Tourist must not reach him by accident.
        if (AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath) == null && !AssetDatabase.CopyAsset(templatePath, prefabPath))
            throw new InvalidOperationException("Could not create " + prefabPath);
        GameObject root = PrefabUtility.LoadPrefabContents(prefabPath);
        GameObject template = PrefabUtility.LoadPrefabContents(templatePath);
        GameObject model = AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath);
        try
        {
            SetSkeleton(root, model, template.transform);
            SetMeshes(root, model);
            root.GetComponent<Animator>().avatar = LoadAvatar();
            AddOwnScripts(root);
            if (root.GetComponent<PlayerController>() != null)
                SetPlayer(root);
            PrefabUtility.SaveAsPrefabAsset(root, prefabPath, out bool saved);
            report.AppendLine(prefabPath + (saved ? " saved" : " NOT SAVED") + SaveNetworkHash(prefabPath));
        }
        finally
        {
            PrefabUtility.UnloadPrefabContents(root);
            PrefabUtility.UnloadPrefabContents(template);
        }
    }

    /// <summary>
    /// The number other players' games know him by. Netcode works it out from the finished asset, so the copy still holds
    /// the Tourist's until the asset has been loaded and saved once more; two prefabs with one number cannot both spawn.
    /// </summary>
    static string SaveNetworkHash(string prefabPath)
    {
        var root = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        if (!root.TryGetComponent(out NetworkObject network))
            return "";
        network.GetType().GetMethod("OnValidate", BindingFlags.Instance | BindingFlags.NonPublic).Invoke(network, null);
        EditorUtility.SetDirty(network);
        AssetDatabase.SaveAssetIfDirty(root);
        return ", network hash " + new SerializedObject(network).FindProperty("GlobalObjectIdHash").uintValue;
    }

    static Dictionary<string, Transform> Bones(Transform under)
    {
        var result = new Dictionary<string, Transform>();
        foreach (Transform t in under.GetComponentsInChildren<Transform>(true))
            if (t.name.StartsWith(BonePrefix, StringComparison.Ordinal))
                result.Add(t.name, t);
        return result;
    }

    /// <summary>
    /// Gives the prefab's bones the Drifter's measurements. The bones stay the same objects, so everything that points at
    /// them (joints, scripts) still does. Joint axes turn with the bones: his have a slightly different roll.
    /// </summary>
    static void SetSkeleton(GameObject root, GameObject model, Transform template)
    {
        Dictionary<string, Transform> mine = Bones(root.transform), his = Bones(model.transform), old = Bones(template);
        if (mine.Count != his.Count)
            throw new InvalidOperationException("The skeletons differ: " + mine.Count + " and " + his.Count + " bones");
        Transform rig = mine[BonePrefix + "Hips"].parent, modelRig = his[BonePrefix + "Hips"].parent;
        rig.name = RigObject;
        rig.SetLocalPositionAndRotation(modelRig.localPosition, modelRig.localRotation);
        rig.localScale = modelRig.localScale;
        foreach (KeyValuePair<string, Transform> bone in mine)
        {
            Transform from = his[bone.Key];
            if (from.parent.name != bone.Value.parent.name && from.parent != modelRig)
                throw new InvalidOperationException(bone.Key + " hangs on " + from.parent.name + ", not on " + bone.Value.parent.name);
            bone.Value.SetLocalPositionAndRotation(from.localPosition, from.localRotation);
            bone.Value.localScale = from.localScale;
        }
        foreach (KeyValuePair<string, Transform> bone in mine)
        {
            if (!bone.Value.TryGetComponent(out CharacterJoint joint))
                continue;
            var was = old[bone.Key].GetComponent<CharacterJoint>();
            Quaternion turn = Quaternion.Inverse(bone.Value.rotation) * old[bone.Key].rotation;
            joint.axis = turn * was.axis;
            joint.swingAxis = turn * was.swingAxis;
        }
    }

    /// <summary>What only he has: grips fitted to his hands, and clothes that follow his body. On the lobby figure too.</summary>
    static void AddOwnScripts(GameObject root)
    {
        var grips = AssetDatabase.LoadAssetAtPath<CharacterGripSet>(GripsAssetPath);
        Set(GetOrAdd<CharacterGripPose>(root), "grips", p => p.objectReferenceValue = grips);
        Set(GetOrAdd<CharacterClothFit>(root), "rules", p => p.objectReferenceValue = AssetDatabase.LoadAssetAtPath<TextAsset>(DriveAssetPath));
        Transform hand = Bones(root.transform)[grips.rightArm.hand];
        foreach (CharacterGripSet.Socket socket in grips.sockets)
        {
            Transform there = hand.Find(socket.name);
            if (there == null)
            {
                there = new GameObject(socket.name).transform;
                there.SetParent(hand, false);
            }
            there.SetLocalPositionAndRotation(socket.position, socket.rotation);
        }
    }

    static T GetOrAdd<T>(GameObject on) where T : Component
    {
        return on.TryGetComponent(out T there) ? there : on.AddComponent<T>();
    }

    [Serializable]
    class HoldsFile
    {
        public Mouth mouthFrame;
    }

    [Serializable]
    class Mouth
    {
        public float[] faceForwardInHead, faceUpInHead, mouthInFace;
    }

    static Vector3 Vector(float[] v) => new Vector3(v[0], v[1], v[2]);

    /// <summary>What on the player prefab depends on his build: ragdoll shapes, eyes, mouth, soles, palms.</summary>
    static void SetPlayer(GameObject root)
    {
        GetOrAdd<CharacterGripLeftHand>(root);
        Set(GetOrAdd<VoiceMouth>(root), "face", p => p.objectReferenceValue = root.GetComponentsInChildren<SkinnedMeshRenderer>(true).Single(s => s.name == RigObject + "_Head"));
        Mouth mouth = JsonUtility.FromJson<HoldsFile>(File.ReadAllText(HoldsPath)).mouthFrame;
        var frame = root.GetComponent<PlayerMouthFrame>();
        Set(frame, "faceForwardInHead", p => p.vector3Value = Vector(mouth.faceForwardInHead));
        Set(frame, "faceUpInHead", p => p.vector3Value = Vector(mouth.faceUpInHead));
        Set(frame, "mouthInFace", p => p.vector3Value = Vector(mouth.mouthInFace));
        Set(frame, "firstPersonShiftInFace", p => p.vector3Value = Vector3.up * ViewAboveEyes);
        var holdIk = root.GetComponent<PlayerItemHoldIK>();
        Set(holdIk, "rightPalmCenterInHandSpace", p => p.vector3Value = PalmInHandGoal);
        Set(holdIk, "leftPalmCenterInHandSpace", p => p.vector3Value = PalmInHandGoal);

        Dictionary<string, Transform> bones = Bones(root.transform);
        // Radii measured on his mesh, clothes included (4 of 5 points of each limb lie inside).
        foreach (string side in new[] { "Left", "Right" })
        {
            SetLimb(bones[BonePrefix + side + "Arm"], bones[BonePrefix + side + "ForeArm"], 0.075f);
            SetLimb(bones[BonePrefix + side + "ForeArm"], bones[BonePrefix + side + "Hand"], 0.053f);
            SetLimb(bones[BonePrefix + side + "UpLeg"], bones[BonePrefix + side + "Leg"], 0.115f);
            SetLimb(bones[BonePrefix + side + "Leg"], bones[BonePrefix + side + "Foot"], 0.08f);
        }
        Transform head = bones[BonePrefix + "Head"];
        var skull = head.GetComponent<SphereCollider>();
        skull.center = head.InverseTransformPoint(root.transform.TransformPoint(HeadCentre));
        skull.radius = HeadRadius;
        Set(root.GetComponent<FirstPersonViewHeadSync>(), "viewOffsetInHeadLocalSpace",
            p => p.vector3Value = Quaternion.Inverse(head.rotation) * (EyesInBindPose + Vector3.up * ViewAboveEyes - head.position));
        Set(root.GetComponent<PlayerFootIK>(), "footSoleHeight", p => p.floatValue = AnkleAboveSole);
    }

    static void SetLimb(Transform bone, Transform next, float radius)
    {
        var limb = bone.GetComponent<CapsuleCollider>();
        float length = next.localPosition.y;
        limb.center = new Vector3(0f, length * 0.5f, 0f);
        limb.height = length;
        limb.radius = radius;
        limb.direction = 1;
    }

    /// <summary>A renamed field must stop the setup; written past it, he would only behave a little wrong.</summary>
    static void Set(Component on, string field, Action<SerializedProperty> write)
    {
        var data = new SerializedObject(on);
        write(data.FindProperty(field) ?? throw new InvalidOperationException(on.GetType().Name + " has no field " + field));
        data.ApplyModifiedPropertiesWithoutUndo();
    }

    static void SetMeshes(GameObject root, GameObject model)
    {
        Dictionary<string, Transform> bones = Bones(root.transform);
        foreach (SkinnedMeshRenderer from in model.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            string part = from.name.Substring(RigObject.Length); // _Body, _Arms, _Head
            SkinnedMeshRenderer skin = root.GetComponentsInChildren<SkinnedMeshRenderer>(true)
                .Single(s => s.name == TemplateName + part || s.name == from.name);
            skin.name = from.name;
            skin.sharedMesh = from.sharedMesh;
            skin.sharedMaterials = from.sharedMaterials;
            skin.bones = from.bones.Select(b => bones[b.name]).ToArray();
            skin.rootBone = bones[from.rootBone.name];
            skin.localBounds = from.localBounds;
            skin.transform.SetLocalPositionAndRotation(from.transform.localPosition, from.transform.localRotation);
        }
    }
}
