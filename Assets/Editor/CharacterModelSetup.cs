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
/// Puts a realistic character exported from Blender into the game: import settings for model and textures, materials,
/// player prefab and lobby figure. Safe to run again after every export. The prefabs start as copies of another
/// character's, so everything that makes a player work comes from there; this script exchanges the body and what depends
/// on its measurements. No other character is touched. One description per character: <see cref="DrifterModelSetup"/>,
/// <see cref="NurseModelSetup"/>, <see cref="TruckerModelSetup"/>, <see cref="BusinessmanModelSetup"/>.
/// </summary>
public sealed class CharacterModelSetup
{
    /// <summary>One material. Several may read the same three textures.</summary>
    public sealed class Surface
    {
        public string name;
        /// <summary>Whose textures it reads, if not its own.</summary>
        public string texturesOf;
        /// <summary>Loose threads, hair: cut out by the alpha of the colours and seen from both sides.</summary>
        public bool cutOut;
        public string Textures => texturesOf ?? name;
    }

    /// <summary>File names, bones and meshes are all named after this.</summary>
    public string name;
    /// <summary>Whose prefabs these are made from, and whose bone names tell Unity which bone is which.</summary>
    public string templateName, templateModelPath;
    /// <summary>Which of the four characters in the lobby (0 = the first), and the name on the card (null: as it is).</summary>
    public int lobbyPlace;
    public string displayName;
    public Surface[] surfaces;
    /// <summary>With rules that keep the clothes on the moving body (blend shapes Fit_*).</summary>
    public bool clothFollowsBody;

    // Measured on the character in the pose it is bound in, metres from the ground between the feet.
    public Vector3 headCentre;
    public float headRadius;
    public float ankleAboveSole;
    /// <summary>Middle of the palm in the axes of Unity's hand goals ("palmCenterGuess" of the big ball's grip).</summary>
    public Vector3 palmInHandGoal;
    public Vector3 eyesInBindPose;
    /// <summary>The view sits this much above the eyes: PlayerFootIK lowers the hips, and the view with them, about 5 cm in
    /// every walk, which it did not do to the Survivalist (his boots, the mesh it looks at, are out of his own view).</summary>
    public float viewAboveEyes = 0.05f;
    /// <summary>Radii of the ragdoll's limbs, clothes included (4 of 5 points of each limb lie inside).</summary>
    public float upperArmRadius, forearmRadius, thighRadius, shinRadius;
    /// <summary>Degrees both arms hang further out than in the shared animations, for a body too wide for them.</summary>
    public float armSpread;

    string Folder => "Assets/Characters/" + name + "/";
    string ModelPath => Folder + "Models/" + name + ".fbx";
    string TextureFolder => Folder + "Textures/";
    string MaterialFolder => Folder + "Materials/";
    static string PlayerPrefab(string who) => "Assets/Prefabs/Characters/Player_" + who + ".prefab";
    static string LobbyPrefab(string who) => "Assets/Prefabs/Characters/" + who + ".prefab";
    static string Portrait(string who) => "Assets/Textures/UI/Portraits/" + who + ".png";
    /// <summary>Grips for the held items and the rules for the clothes, both worked out in Blender.</summary>
    string HoldsPath => "Blender/export/" + name.ToLowerInvariant() + "/" + name + "_holds.json";
    string DrivePath => "Blender/export/" + name.ToLowerInvariant() + "/" + name + "_drive.json";
    string GripsAssetPath => Folder + name + "_Grips.asset";
    string DriveAssetPath => Folder + name + "_drive.json";
    const string NetworkPrefabsPath = "Assets/Resources/DefaultNetworkPrefabs.asset";
    const string SettingsPath = "Assets/Resources/MultiplayerProjectSettings.asset";
    const string BonePrefix = "mixamorig:";

    public string Build()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
            return "Stop play mode first.";
        var report = new StringBuilder(name + "\n");
        ImportModel(BuildMaterials(), report);
        CharacterGripSet grips = CharacterGripImporter.Import(HoldsPath, GripsAssetPath);
        float restError = CharacterGripImporter.LargestRestError(grips, AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath), out string bone);
        report.AppendLine((restError > 0.1f ? "CHECK: the grips do not fit the hand: " : "Grips fit the hand: ") + restError.ToString("F3") + " degrees at " + bone);
        if (clothFollowsBody)
        {
            FileUtil.ReplaceFile(DrivePath, DriveAssetPath);
            AssetDatabase.ImportAsset(DriveAssetPath);
        }
        BuildPrefab(PlayerPrefab(templateName), PlayerPrefab(name), report);
        BuildPrefab(LobbyPrefab(templateName), LobbyPrefab(name), report);
        TakePortrait();
        report.AppendLine(Register());
        return report.ToString();
    }

    // ---------------------------------------------------------------- lobby

    /// <summary>The card in the character select, taken like the others: settled idle, warm light, clear background.</summary>
    void TakePortrait()
    {
        const int width = 512, height = 640;
        Scene scene = EditorSceneManager.NewPreviewScene();
        var target = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB) { antiAliasing = 8 };
        var picture = new Texture2D(width, height, TextureFormat.RGBA32, false);
        // The render pipeline returns opaque pictures, so one is taken before black and before white: what differs is
        // the background.
        var shots = new Color[2][];
        try
        {
            var figure = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(LobbyPrefab(name)), scene);
            AssetDatabase.LoadAssetAtPath<AnimationClip>("Assets/Prefabs/Characters/Animations/Idle.anim").SampleAnimation(figure, 0f);
            Transform head = Bones(figure.transform)[BonePrefix + "Head"];
            // The idle turns the body away; the picture is taken from in front of the face, a little to one side.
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
            camera.Render(); // the first picture after the editor starts stays empty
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
            File.WriteAllBytes(Portrait(name), picture.EncodeToPNG());
        }
        finally
        {
            EditorSceneManager.ClosePreviewScene(scene);
            UnityEngine.Object.DestroyImmediate(target);
            UnityEngine.Object.DestroyImmediate(picture);
        }
        AssetDatabase.ImportAsset(Portrait(name));
        var importer = (TextureImporter)AssetImporter.GetAtPath(Portrait(name));
        EditorUtility.CopySerialized(AssetImporter.GetAtPath(Portrait(templateName)), importer);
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

    /// <summary>One of the four places in the lobby, and every game knows the prefab.</summary>
    string Register()
    {
        var player = AssetDatabase.LoadAssetAtPath<GameObject>(PlayerPrefab(name));
        var list = AssetDatabase.LoadAssetAtPath<NetworkPrefabsList>(NetworkPrefabsPath);
        if (!list.Contains(player))
        {
            list.Add(new NetworkPrefab { Prefab = player });
            EditorUtility.SetDirty(list);
            AssetDatabase.SaveAssetIfDirty(list);
        }

        var settings = AssetDatabase.LoadMainAssetAtPath(SettingsPath);
        var data = new SerializedObject(settings);
        SerializedProperty place = data.FindProperty("lobbyCharacters").GetArrayElementAtIndex(lobbyPlace);
        if (displayName != null)
            place.FindPropertyRelative("displayName").stringValue = displayName;
        place.FindPropertyRelative("playerPrefab").objectReferenceValue = player;
        place.FindPropertyRelative("menuPreviewPrefab").objectReferenceValue = AssetDatabase.LoadAssetAtPath<GameObject>(LobbyPrefab(name));
        place.FindPropertyRelative("portrait").objectReferenceValue = AssetDatabase.LoadAssetAtPath<Sprite>(Portrait(name));
        if (lobbyPlace == 0)
            data.FindProperty("playerPrefab").objectReferenceValue = player; // for a player without a choice, as before
        data.ApplyModifiedPropertiesWithoutUndo();
        AssetDatabase.SaveAssetIfDirty(settings);
        return "Lobby place " + (lobbyPlace + 1) + ", portrait " + (place.FindPropertyRelative("portrait").objectReferenceValue != null);
    }

    // ---------------------------------------------------------------- textures and materials

    Texture2D ImportTexture(string file, bool colour, bool normal, bool alpha, TextureImporterFormat format)
    {
        string path = TextureFolder + file + ".png";
        AssetDatabase.ImportAsset(path);
        if (AssetImporter.GetAtPath(path) is not TextureImporter importer)
            throw new InvalidOperationException("Missing texture " + path);
        importer.textureType = normal ? TextureImporterType.NormalMap : TextureImporterType.Default;
        importer.sRGBTexture = colour;
        importer.alphaSource = alpha ? TextureImporterAlphaSource.FromInput : TextureImporterAlphaSource.None;
        importer.alphaIsTransparency = false;
        importer.mipmapEnabled = true;
        // Loose threads and hair are cut out by the alpha of the colours; without this they would thin out and vanish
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

    Dictionary<string, Material> BuildMaterials()
    {
        var result = new Dictionary<string, Material>();
        foreach (IGrouping<string, Surface> set in surfaces.GroupBy(s => s.Textures))
        {
            Texture2D colour = ImportTexture(set.Key + "_BaseColor", true, false, set.Any(s => s.cutOut), TextureImporterFormat.BC7);
            Texture2D normal = ImportTexture(set.Key + "_Normal", false, true, false, TextureImporterFormat.BC5);
            // Metal in red, occlusion in green, smoothness in alpha: URP Lit reads exactly those, one texture for both slots.
            Texture2D surface = ImportTexture(set.Key + "_MetallicOcclusionSmoothness", false, false, true, TextureImporterFormat.BC7);
            foreach (Surface s in set)
                result[s.name] = BuildMaterial(s.name, colour, normal, surface, s.cutOut);
        }
        return result;
    }

    Material BuildMaterial(string file, Texture2D colour, Texture2D normal, Texture2D surface, bool cutOut)
    {
        string path = MaterialFolder + file + ".mat";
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
        material.SetFloat("_AlphaClip", cutOut ? 1f : 0f);
        material.SetFloat("_Cutoff", 0.5f);
        material.SetFloat("_Cull", (float)(cutOut ? UnityEngine.Rendering.CullMode.Off : UnityEngine.Rendering.CullMode.Back));
        material.doubleSidedGI = cutOut;
        material.SetOverrideTag("RenderType", cutOut ? "TransparentCutout" : "Opaque");
        material.renderQueue = cutOut ? (int)UnityEngine.Rendering.RenderQueue.AlphaTest : -1;
        SetKeyword(material, "_ALPHATEST_ON", cutOut);
        material.SetFloat("_SpecularHighlights", cutOut ? 0f : 1f); // the broad shine turns dark hair grey under the white office lamps
        SetKeyword(material, "_SPECULARHIGHLIGHTS_OFF", cutOut);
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

    void ImportModel(Dictionary<string, Material> materials, StringBuilder report)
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
        importer.importBlendShapes = true; // the talking mouth, and the clothes following the body
        importer.importBlendShapeNormals = ModelImporterNormals.Import;
        importer.meshCompression = ModelImporterMeshCompression.Off;
        importer.isReadable = false;
        // Fewer triangles the smaller the character is on screen, full detail up close. Never below half: the automatic levels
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

        // Unity's guess at the bones is not used: same bone names as the template, so the same mapping, and the T-pose
        // exactly as it was exported.
        HumanDescription template = ((ModelImporter)AssetImporter.GetAtPath(templateModelPath)).humanDescription;
        GameObject copy = UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath));
        try
        {
            HumanDescription description = importer.humanDescription;
            description.human = template.human;
            SpreadArms(copy.transform);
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

    /// <summary>
    /// The animations say how far an arm hangs below the avatar's T-pose. With a T-pose whose arms point up a little, they
    /// hang that much less. Only the avatar's description changes, not the model.
    /// </summary>
    void SpreadArms(Transform model)
    {
        if (armSpread == 0f)
            return;
        Dictionary<string, Transform> bones = Bones(model);
        foreach (string side in new[] { "Left", "Right" })
        {
            Transform arm = bones[BonePrefix + side + "Arm"];
            Vector3 along = bones[BonePrefix + side + "ForeArm"].position - arm.position;
            arm.rotation = Quaternion.AngleAxis(armSpread, Vector3.Cross(along, Vector3.up)) * arm.rotation;
        }
    }

    Avatar LoadAvatar() => AssetDatabase.LoadAllAssetsAtPath(ModelPath).OfType<Avatar>().Single();

    // ---------------------------------------------------------------- prefabs

    void BuildPrefab(string templatePath, string prefabPath, StringBuilder report)
    {
        // A copy of the file, not a variant: changes to the template must not reach this one by accident.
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
    /// The number other players' games know the prefab by. Netcode works it out from the finished asset, so the copy still holds
    /// the template's until the asset has been loaded and saved once more; two prefabs with one number cannot both spawn.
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
    /// Gives the prefab's bones this character's measurements. The bones stay the same objects, so everything that points at
    /// them (joints, scripts) still does. Joint axes turn with the bones, whose roll may differ.
    /// </summary>
    void SetSkeleton(GameObject root, GameObject model, Transform template)
    {
        Dictionary<string, Transform> mine = Bones(root.transform), theirs = Bones(model.transform), old = Bones(template);
        if (mine.Count != theirs.Count)
            throw new InvalidOperationException("The skeletons differ: " + mine.Count + " and " + theirs.Count + " bones");
        Transform rig = mine[BonePrefix + "Hips"].parent, modelRig = theirs[BonePrefix + "Hips"].parent;
        rig.name = name;
        rig.SetLocalPositionAndRotation(modelRig.localPosition, modelRig.localRotation);
        rig.localScale = modelRig.localScale;
        foreach (KeyValuePair<string, Transform> bone in mine)
        {
            Transform from = theirs[bone.Key];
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

    /// <summary>Grips fitted to these hands, and clothes that follow the body. On the lobby figure too.</summary>
    void AddOwnScripts(GameObject root)
    {
        var grips = AssetDatabase.LoadAssetAtPath<CharacterGripSet>(GripsAssetPath);
        Set(GetOrAdd<CharacterGripPose>(root), "grips", p => p.objectReferenceValue = grips);
        if (clothFollowsBody)
            Set(GetOrAdd<CharacterClothFit>(root), "rules", p => p.objectReferenceValue = AssetDatabase.LoadAssetAtPath<TextAsset>(DriveAssetPath));
        else if (root.TryGetComponent(out CharacterClothFit fit)) // came along with the template
            UnityEngine.Object.DestroyImmediate(fit);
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

    /// <summary>What on the player prefab depends on the build: ragdoll shapes, eyes, mouth, soles, palms.</summary>
    void SetPlayer(GameObject root)
    {
        GetOrAdd<CharacterGripLeftHand>(root);
        Set(GetOrAdd<VoiceMouth>(root), "face", p => p.objectReferenceValue = root.GetComponentsInChildren<SkinnedMeshRenderer>(true).Single(s => s.name == name + "_Head"));
        Mouth mouth = JsonUtility.FromJson<HoldsFile>(File.ReadAllText(HoldsPath)).mouthFrame;
        var frame = root.GetComponent<PlayerMouthFrame>();
        Set(frame, "faceForwardInHead", p => p.vector3Value = Vector(mouth.faceForwardInHead));
        Set(frame, "faceUpInHead", p => p.vector3Value = Vector(mouth.faceUpInHead));
        Set(frame, "mouthInFace", p => p.vector3Value = Vector(mouth.mouthInFace));
        Set(frame, "firstPersonShiftInFace", p => p.vector3Value = Vector3.up * viewAboveEyes);
        var holdIk = root.GetComponent<PlayerItemHoldIK>();
        Set(holdIk, "rightPalmCenterInHandSpace", p => p.vector3Value = palmInHandGoal);
        Set(holdIk, "leftPalmCenterInHandSpace", p => p.vector3Value = palmInHandGoal);

        Dictionary<string, Transform> bones = Bones(root.transform);
        foreach (string side in new[] { "Left", "Right" })
        {
            SetLimb(bones[BonePrefix + side + "Arm"], bones[BonePrefix + side + "ForeArm"], upperArmRadius);
            SetLimb(bones[BonePrefix + side + "ForeArm"], bones[BonePrefix + side + "Hand"], forearmRadius);
            SetLimb(bones[BonePrefix + side + "UpLeg"], bones[BonePrefix + side + "Leg"], thighRadius);
            SetLimb(bones[BonePrefix + side + "Leg"], bones[BonePrefix + side + "Foot"], shinRadius);
        }
        Transform head = bones[BonePrefix + "Head"];
        var skull = head.GetComponent<SphereCollider>();
        skull.center = head.InverseTransformPoint(root.transform.TransformPoint(headCentre));
        skull.radius = headRadius;
        Set(root.GetComponent<FirstPersonViewHeadSync>(), "viewOffsetInHeadLocalSpace",
            p => p.vector3Value = Quaternion.Inverse(head.rotation) * (eyesInBindPose + Vector3.up * viewAboveEyes - head.position));
        Set(root.GetComponent<PlayerFootIK>(), "footSoleHeight", p => p.floatValue = ankleAboveSole);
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

    /// <summary>A renamed field must stop the setup; written past it, the character would only behave a little wrong.</summary>
    static void Set(Component on, string field, Action<SerializedProperty> write)
    {
        var data = new SerializedObject(on);
        write(data.FindProperty(field) ?? throw new InvalidOperationException(on.GetType().Name + " has no field " + field));
        data.ApplyModifiedPropertiesWithoutUndo();
    }

    void SetMeshes(GameObject root, GameObject model)
    {
        Dictionary<string, Transform> bones = Bones(root.transform);
        foreach (SkinnedMeshRenderer from in model.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            string part = from.name.Substring(name.Length); // _Body, _Arms, _Head
            SkinnedMeshRenderer skin = root.GetComponentsInChildren<SkinnedMeshRenderer>(true)
                .Single(s => s.name == templateName + part || s.name == from.name);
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
