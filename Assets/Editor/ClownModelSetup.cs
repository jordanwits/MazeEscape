using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Unity.Netcode;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Puts the Clown exported from Blender (Blender/clown) into the game: import settings for model, clips and textures,
/// the three materials, the upper-body mask, the animator controller, and the visual half of Clown.prefab. Safe to run
/// again after every export; asset GUIDs and everything on the prefab root (AI, network, collider, audio) are kept, and
/// <see cref="Verify"/> proves it. Sibling of <see cref="JailorModelSetup"/>.
/// </summary>
public static class ClownModelSetup
{
    const string Folder = "Assets/Characters/Clown/";
    const string ModelPath = Folder + "Models/Clown.fbx";
    const string ClipFolder = Folder + "Animations/";
    const string TextureFolder = Folder + "Textures/";
    const string MaterialFolder = Folder + "Materials/";
    const string ControllerPath = ClipFolder + "ClownRig.controller";
    const string MaskPath = ClipFolder + "ClownUpperBodyRig.mask";
    const string PrefabPath = "Assets/Prefabs/Enemies/Carnival/Clown/Clown.prefab";
    const string PrefabGuid = "dadc1a2e37a149f4a9c481962f21ebdd";
    const string TestPrefabPath = Folder + "ClownTest.prefab";
    /// <summary>Written by the Blender side: lengths, ground speeds, when feet come down, when the mallet lands.</summary>
    const string ClipDataPath = ClipFolder + "ClownClips.json";
    const string BonePrefix = "mixamorig:";
    /// <summary>
    /// The armature object from Blender. It turns Blender's axes into Unity's and sits between the prefab root and the
    /// hips. It must stay a child of its own: every exported clip has curves for it, and if Unity folded it into the
    /// top object those would pin the enemy to one spot.
    /// </summary>
    const string RigObject = "Clown_Rig";
    const string MeshObject = "Clown";
    const string MalletBone = "Mallet";
    static readonly string[] MaterialNames = { "Clown_Skin", "Clown_Cloth", "Clown_Props" };

    static readonly string[] ClipNames =
        { "Idle", "Patrol", "Chase", "Swing", "Flash", "Stagger", "Search", "Laugh", "Flinch", "Death" };

    /// <summary>Clips that repeat. Everything else plays once.</summary>
    static readonly HashSet<string> Loops = new HashSet<string> { "Idle", "Patrol", "Chase", "Stagger", "Search" };

    const int BodyBones = 52;

    /// <summary>Bones that scripts or the mesh rely on beyond the plain Mixamo skeleton.</summary>
    static readonly string[] ExtraBones =
        { "LeftArmTwist", "RightArmTwist", "LeftForeArmTwist", "RightForeArmTwist", MalletBone, "LeftGrip", "Jaw", "EyeL", "EyeR" };

    // ---------------------------------------------------------------- numbers for the prefab

    /// <summary>In the pose he is bound in his face looks this many degrees down (the turns in body.py bind(): 3+5+5+5-14).</summary>
    const float FaceDownInBindPose = 4f;
    /// <summary>Seconds into the swing at which the hit lands, as it always has. The clip follows the game here, not the
    /// other way round: players know this moment.</summary>
    const float SwingHitSeconds = 1.3f;
    const float HeelBehindAnkle = 0.105f;
    const float ToesBeyondJoint = 0.175f;
    /// <summary>
    /// The controller floats by its skin width (.02 m) above the ground, at any size; this is for scale 1 and grows with
    /// him. So his soles are within a centimetre of the floor from his smallest to his largest.
    /// </summary>
    const float CapsuleAboveSoles = 0.01f;
    /// <summary>More of the hunch than this no longer makes him lower: then his back is his highest point.</summary>
    const float MaxBend = 0.6f;
    const float ExpectedHunchDrop = 0.47f;
    /// <summary>Soles to the top of his hair as he stands.</summary>
    const float ExpectedHeight = 2.19f;

    static readonly string[] ClothPrefixes = { "Ruffle" };
    static readonly (string prefix, float airDrag, float damping, Vector2 pull)[] HangingChains =
    {
        ("Hair", 0.3f, 45f, new Vector2(0.2f, 0.12f)),
        ("Pom", 0.2f, 7f, new Vector2(0.06f, 0.03f)),
        ("Hem", 0.35f, 7f, new Vector2(0.05f, 0.02f)),
    };

    /// <summary>What is written on the two scripts that also carry his balance. <see cref="Verify"/> calls a change of any
    /// other value there an error.</summary>
    public static readonly string[] WrittenAiFields =
    {
        "moveBlendSpeeds", "moveClipSeconds", "walkClipSpeed", "runClipSpeed", "staggerClipSpeed",
        "walkStepPhases", "runStepPhases", "staggerStepPhases",
        "swingClipDurationFallback", "hammerHitNormalizedTime", "hammerHitFallbackDelay", "hammerCarryLayerIndex",
        "investigationLookSeconds", "flashRecoilSeconds", "laughSeconds",
    };
    public static readonly string[] WrittenScaleFields = { "maxBend", "maxHunchDrop", "crownInHead", "armTuckDeg" };

    [MenuItem("Tools/Enemies/Set Up Clown From Blender Export")]
    public static void Run()
    {
        Debug.Log(Build());
    }

    [Serializable]
    class ClipData
    {
        public Clip[] clips;

        [Serializable]
        public class Clip
        {
            public string name;
            public float seconds;
            public float speed;
            public float[] steps;
            public float enter;
            public float hit; // Swing only
        }

        public Clip this[string name] => clips.FirstOrDefault(c => c.name == name);
    }

    /// <param name="prefabPath">Another prefab with the Clown's components, to try an export without touching the real one.</param>
    public static string Build(string prefabPath = PrefabPath)
    {
        string obstacle = Obstacle(prefabPath);
        if (obstacle != null)
            return "ClownModelSetup: nothing was changed. " + obstacle;

        string before = File.ReadAllText(prefabPath);
        Material[] materials = BuildMaterials();
        GameObject model = ImportModel(materials);
        CheckBones(model);
        ClipData data = ReadClipData();
        Dictionary<string, AnimationClip> clips = ImportClips(model);
        string lengths = CheckLengths(clips, data);
        AvatarMask mask = BuildUpperBodyMask(model);
        Vector2 blendSpeeds = MoveBlendSpeeds(prefabPath, data);
        AnimatorController controller = BuildController(clips, mask, data, blendSpeeds);
        Measured size = Measure(model, clips, prefabPath);
        string prefabReport = UpdatePrefab(prefabPath, model, materials, controller, data, blendSpeeds, size);
        KeepNetworkHash(prefabPath, before);

        // One by one: SaveAssets would also write whatever else is unsaved in the editor.
        foreach (Material material in materials)
            AssetDatabase.SaveAssetIfDirty(material);
        AssetDatabase.SaveAssetIfDirty(mask);
        AssetDatabase.SaveAssetIfDirty(controller);
        return "ClownModelSetup: " + clips.Count + " clips. " + prefabReport + "\n" + lengths + size.report + "\n" + Verify(prefabPath, before);
    }

    /// <summary>The same on a fresh copy of the prefab in the Clown's own folder. Nothing in the game refers to it.</summary>
    public static string BuildTestCopy()
    {
        string obstacle = Obstacle(PrefabPath);
        if (obstacle != null)
            return "ClownModelSetup: nothing was changed. " + obstacle;
        if (AssetDatabase.LoadMainAssetAtPath(TestPrefabPath) != null)
            AssetDatabase.DeleteAsset(TestPrefabPath);
        if (!AssetDatabase.CopyAsset(PrefabPath, TestPrefabPath))
            return "ClownModelSetup: could not copy the prefab to " + TestPrefabPath + ".";
        return Build(TestPrefabPath);
    }

    /// <summary>Compares the prefab on disk with an earlier state of it.</summary>
    /// <param name="before">Text of the prefab file as it was, e.g. from "git show HEAD:path".</param>
    public static string Verify(string prefabPath, string before)
    {
        string guid = AssetDatabase.AssetPathToGUID(prefabPath);
        string table = ClownPrefabCheck.Compare(before, File.ReadAllText(prefabPath), guid, PrefabGuid, prefabPath == PrefabPath);
        return table + CheckLoadedPrefab(prefabPath);
    }

    /// <summary>What the file cannot tell: whether everything it points at is there.</summary>
    static string CheckLoadedPrefab(string prefabPath)
    {
        var root = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        var wrong = new List<string>();
        foreach (Transform t in root.GetComponentsInChildren<Transform>(true))
            if (GameObjectUtility.GetMonoBehavioursWithMissingScriptCount(t.gameObject) > 0)
                wrong.Add("missing script on " + t.name);
        SkinnedMeshRenderer[] skins = root.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        if (skins.Length != 1)
            wrong.Add(skins.Length + " skinned meshes, expected 1");
        foreach (SkinnedMeshRenderer skin in skins)
        {
            if (skin.sharedMesh == null || skin.rootBone == null)
                wrong.Add(skin.name + " has no mesh or no root bone");
            if (skin.bones.Any(b => b == null))
                wrong.Add(skin.name + " has empty bones");
            if (skin.sharedMaterials.Any(m => m == null))
                wrong.Add(skin.name + " has empty materials");
        }
        var controller = root.GetComponent<Animator>().runtimeAnimatorController;
        if (controller == null || AssetDatabase.GetAssetPath(controller) != ControllerPath)
            wrong.Add("the animator does not use " + ControllerPath);
        Collider[] solid = root.GetComponentsInChildren<Collider>(true).Where(c => !(c is CharacterController)).ToArray();
        if (solid.Length > 0)
            wrong.Add("colliders below the root: " + string.Join(", ", solid.Select(c => c.name)));
        return wrong.Count == 0 ? "LOADED PREFAB OK" : "LOADED PREFAB WRONG: " + string.Join("; ", wrong);
    }

    // ---------------------------------------------------------------- what is there, and is it complete

    static string ClipPath(string name) => ClipFolder + "Clown@" + name + ".fbx";

    static string TexturePath(string material, string map) => TextureFolder + material + "_" + map + ".png";

    static string Obstacle(string prefabPath)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode || EditorApplication.isCompiling)
            return "Leave play mode and let the editor finish compiling first.";
        IEnumerable<string> needed = new[] { prefabPath, ModelPath, ClipDataPath }
            .Concat(ClipNames.Select(ClipPath))
            .Concat(MaterialNames.Select(m => TexturePath(m, "BaseColor")));
        string[] missing = needed.Where(path => !File.Exists(path)).ToArray();
        if (missing.Length > 0)
            return "Export from Blender first; missing: " + string.Join(", ", missing);
        if (Shader.Find("MazeEscape/TwoSidedLit") == null)
            return "The shader MazeEscape/TwoSidedLit (Assets/Characters/Jailor/Shaders) is missing.";
        return null;
    }

    static ClipData ReadClipData()
    {
        ClipData data = JsonUtility.FromJson<ClipData>(File.ReadAllText(ClipDataPath));
        string[] missing = ClipNames.Where(name => data.clips == null || data[name] == null).ToArray();
        if (missing.Length > 0)
            throw new InvalidOperationException(ClipDataPath + " says nothing about " + string.Join(", ", missing) + ".");
        foreach (string name in new[] { "Patrol", "Chase", "Stagger" })
            if (data[name].speed <= 0f || data[name].steps == null || data[name].steps.Length == 0)
                throw new InvalidOperationException(ClipDataPath + ": " + name + " needs a speed and the phases of its steps.");
        if (data["Swing"].hit <= 0f)
            data["Swing"].hit = SwingHitSeconds;
        return data;
    }

    static void CheckBones(GameObject model)
    {
        Transform[] all = model.GetComponentsInChildren<Transform>(true);
        int body = all.Count(t => t.name.StartsWith(BonePrefix, StringComparison.Ordinal));
        if (body != BodyBones)
            throw new InvalidOperationException(ModelPath + " has " + body + " body bones, expected " + BodyBones + ".");
        foreach (string name in ExtraBones)
            FindBone(model.transform, name);

        // ClownDynamicScale walks down these by name and quietly leaves out what is not a direct child.
        foreach (string chain in new[] { "Spine Spine1 Spine2 Neck Head", "Spine Spine1 Spine2 LeftShoulder LeftArm LeftForeArm LeftHand", "Spine Spine1 Spine2 RightShoulder RightArm RightForeArm RightHand" })
            if (FindBone(model.transform, BonePrefix + "Hips").Find(string.Join("/", chain.Split(' ').Select(b => BonePrefix + b))) == null)
                throw new InvalidOperationException(ModelPath + " does not have the bones " + chain + " below one another.");

        foreach ((string child, string parent) in new[] { (MalletBone, BonePrefix + "RightHand"), ("LeftGrip", MalletBone), ("LeftArmTwist", BonePrefix + "LeftShoulder"), ("RightArmTwist", BonePrefix + "RightShoulder"), ("EyeL", BonePrefix + "Head"), ("EyeR", BonePrefix + "Head") })
            if (FindBone(model.transform, child).parent.name != parent)
                throw new InvalidOperationException(child + " hangs on " + FindBone(model.transform, child).parent.name + ", expected " + parent + ".");
    }

    static string CheckLengths(Dictionary<string, AnimationClip> clips, ClipData data)
    {
        var report = new StringBuilder();
        foreach (string name in ClipNames)
            if (Mathf.Abs(clips[name].length - data[name].seconds) > 0.05f)
                report.AppendLine("CHECK: " + name + " is " + clips[name].length.ToString("F2") + " s long, the clip data says " + data[name].seconds.ToString("F2") + " s.");
        if (Mathf.Abs(data["Swing"].hit - SwingHitSeconds) > 0.02f)
            report.AppendLine("CHECK: the mallet lands " + data["Swing"].hit.ToString("F2") + " s into the swing, but the hit counts at " + SwingHitSeconds.ToString("F2") + " s. Change the clip.");
        return report.ToString();
    }

    // ---------------------------------------------------------------- textures and materials

    static Texture2D ImportTexture(string material, string map, bool colour, bool normal, bool keepAlpha, TextureImporterFormat format)
    {
        string path = TexturePath(material, map);
        if (AssetImporter.GetAtPath(path) is not TextureImporter importer)
            return null;
        importer.textureType = normal ? TextureImporterType.NormalMap : TextureImporterType.Default;
        importer.sRGBTexture = colour;
        importer.alphaSource = keepAlpha ? TextureImporterAlphaSource.FromInput : TextureImporterAlphaSource.None;
        importer.alphaIsTransparency = false;
        importer.mipmapEnabled = true;
        importer.maxTextureSize = 2048;
        importer.textureCompression = TextureImporterCompression.Compressed;
        importer.wrapMode = TextureWrapMode.Clamp;
        importer.anisoLevel = 2;
        // Unity's default (BC1/BC3) breaks the soft steps of the greasepaint into blocks, which the game's posterizing
        // then draws round. BC7 and BC5 do not.
        TextureImporterPlatformSettings standalone = importer.GetPlatformTextureSettings("Standalone");
        standalone.overridden = true;
        standalone.maxTextureSize = 2048;
        standalone.format = format;
        standalone.compressionQuality = (int)TextureCompressionQuality.Best;
        importer.SetPlatformTextureSettings(standalone);
        importer.SaveAndReimport();
        return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
    }

    static Material[] BuildMaterials()
    {
        Directory.CreateDirectory(MaterialFolder);
        var result = new Material[MaterialNames.Length];
        for (int i = 0; i < MaterialNames.Length; i++)
        {
            string name = MaterialNames[i];
            string path = MaterialFolder + name + ".mat";
            var material = AssetDatabase.LoadAssetAtPath<Material>(path);
            // Suit, ruffle and cuffs are one layer thick and seen from both sides.
            bool cloth = name.EndsWith("Cloth", StringComparison.Ordinal);
            Shader shader = Shader.Find(cloth ? "MazeEscape/TwoSidedLit" : "Universal Render Pipeline/Lit");
            if (material == null)
            {
                material = new Material(shader);
                AssetDatabase.CreateAsset(material, path);
            }
            material.shader = shader;

            Texture2D normal = ImportTexture(name, "Normal", false, true, false, TextureImporterFormat.BC5);
            // Metal in red, occlusion in green, smoothness in alpha: URP Lit reads exactly those, so one texture serves both slots.
            Texture2D metallic = ImportTexture(name, "MetallicSmoothness", false, false, true, TextureImporterFormat.BC7);
            Texture2D occlusion = metallic;
            material.SetTexture("_BaseMap", ImportTexture(name, "BaseColor", true, false, false, TextureImporterFormat.BC7));
            material.SetColor("_BaseColor", Color.white);
            material.SetTexture("_BumpMap", normal);
            material.SetFloat("_BumpScale", 1f);
            material.SetTexture("_MetallicGlossMap", metallic);
            material.SetFloat("_Metallic", metallic != null ? 1f : 0f);
            material.SetFloat("_Smoothness", metallic != null ? 1f : 0.2f);
            material.SetFloat("_SmoothnessTextureChannel", 0f);
            material.SetTexture("_OcclusionMap", occlusion);
            material.SetFloat("_OcclusionStrength", 1f);
            material.SetFloat("_Cull", (float)(cloth ? UnityEngine.Rendering.CullMode.Off : UnityEngine.Rendering.CullMode.Back));
            // As on his old materials: indoors there is only the sky to reflect.
            material.SetFloat("_EnvironmentReflections", 0f);
            material.doubleSidedGI = cloth;
            SetKeyword(material, "_ENVIRONMENTREFLECTIONS_OFF", true);
            SetKeyword(material, "_NORMALMAP", normal != null);
            SetKeyword(material, "_METALLICSPECGLOSSMAP", metallic != null);
            SetKeyword(material, "_OCCLUSIONMAP", occlusion != null);
            EditorUtility.SetDirty(material);
            result[i] = material;
        }
        return result;
    }

    static void SetKeyword(Material material, string keyword, bool on)
    {
        if (on)
            material.EnableKeyword(keyword);
        else
            material.DisableKeyword(keyword);
    }

    // ---------------------------------------------------------------- model and clips

    static void SetCommon(ModelImporter importer)
    {
        importer.globalScale = 1f;
        importer.useFileScale = true;
        importer.importCameras = false;
        importer.importLights = false;
        importer.importVisibility = false;
        importer.importConstraints = false;
        importer.importAnimatedCustomProperties = false;
        importer.preserveHierarchy = true; // see RigObject
        importer.animationType = ModelImporterAnimationType.Generic;
        importer.avatarSetup = ModelImporterAvatarSetup.NoAvatar; // clips bind by bone path, as on the old Clown
        importer.optimizeGameObjects = false;
    }

    static GameObject ImportModel(Material[] materials)
    {
        AssetDatabase.ImportAsset(ModelPath);
        var importer = (ModelImporter)AssetImporter.GetAtPath(ModelPath);
        SetCommon(importer);
        importer.importAnimation = false;
        importer.importNormals = ModelImporterNormals.Import;
        importer.importTangents = ModelImporterTangents.CalculateMikk;
        importer.importBlendShapes = false;
        importer.meshCompression = ModelImporterMeshCompression.Off;
        importer.isReadable = false;
        importer.generateMeshLods = true; // fewer triangles the smaller he is on screen, full detail up close
        importer.maximumMeshLod = 1; // half the triangles, no fewer: the next level loses his eyes, the one after it his scalp
        importer.weldVertices = true;
        importer.indexFormat = ModelImporterIndexFormat.Auto;
        importer.skinWeights = ModelImporterSkinWeights.Standard;
        importer.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
        importer.materialLocation = ModelImporterMaterialLocation.InPrefab;
        for (int i = 0; i < materials.Length; i++)
            importer.AddRemap(new AssetImporter.SourceAssetIdentifier(typeof(Material), MaterialNames[i]), materials[i]);
        importer.SaveAndReimport();
        return AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath);
    }

    static Dictionary<string, AnimationClip> ImportClips(GameObject model)
    {
        var bones = new HashSet<string>(FindBone(model.transform, RigObject)
            .GetComponentsInChildren<Transform>(true)
            .Select(t => AnimationUtility.CalculateTransformPath(t, model.transform)));
        var clips = new Dictionary<string, AnimationClip>();
        foreach (string name in ClipNames)
        {
            string path = ClipPath(name);
            AssetDatabase.ImportAsset(path);
            var importer = (ModelImporter)AssetImporter.GetAtPath(path);
            SetCommon(importer);
            importer.importAnimation = true;
            importer.materialImportMode = ModelImporterMaterialImportMode.None;
            importer.resampleCurves = true;
            // The suit moves in every frame. Optimal stores such channels as plain samples, a third of the size of keys.
            importer.animationCompression = ModelImporterAnimationCompression.Optimal;
            importer.animationRotationError = 0.05f; // planted feet and hands on a handle show every millimetre
            importer.animationPositionError = 0.05f;
            importer.animationScaleError = 0.5f;
            importer.removeConstantScaleCurves = true;
            ModelImporterClipAnimation[] takes = importer.defaultClipAnimations;
            if (takes.Length != 1)
                throw new InvalidOperationException(path + " has " + takes.Length + " takes, expected 1.");
            takes[0].name = name;
            takes[0].loopTime = Loops.Contains(name);
            takes[0].loopPose = false; // first and last frame are identical already
            if (name == "Flinch")
            {
                // It is played on top of whatever he does: only what it adds to its own first frame.
                takes[0].hasAdditiveReferencePose = true;
                takes[0].additiveReferencePoseFrame = takes[0].firstFrame;
            }
            importer.clipAnimations = takes;
            importer.SaveAndReimport();

            AnimationClip clip = AssetDatabase.LoadAllAssetsAtPath(path).OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview", StringComparison.Ordinal));
            string[] curves = AnimationUtility.GetCurveBindings(clip).Select(b => b.path).Distinct().ToArray();
            // Clips bind by path. A renamed or re-parented bone would simply stop moving.
            string stray = curves.FirstOrDefault(p => !bones.Contains(p));
            if (stray != null)
                throw new InvalidOperationException(path + " animates '" + stray + "', which " + ModelPath + " does not have.");
            if (!curves.Any(p => p.EndsWith("/" + MalletBone, StringComparison.Ordinal)))
                throw new InvalidOperationException(path + " has no keys for the mallet; it would stay where the clip before left it.");
            clips[name] = clip;
        }
        return clips;
    }

    static AvatarMask BuildUpperBodyMask(GameObject model)
    {
        var mask = AssetDatabase.LoadAssetAtPath<AvatarMask>(MaskPath);
        if (mask == null)
        {
            mask = new AvatarMask();
            AssetDatabase.CreateAsset(mask, MaskPath);
        }

        Transform hips = FindBone(model.transform, BonePrefix + "Hips");
        Transform[] bones = hips.GetComponentsInChildren<Transform>(true);
        Transform spine = FindBone(hips, BonePrefix + "Spine");
        mask.transformCount = bones.Length;
        for (int i = 0; i < bones.Length; i++)
        {
            mask.SetTransformPath(i, AnimationUtility.CalculateTransformPath(bones[i], model.transform));
            mask.SetTransformActive(i, bones[i].IsChildOf(spine));
        }
        EditorUtility.SetDirty(mask);
        return mask;
    }

    static Transform FindBone(Transform under, string name)
    {
        Transform found = under.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name == name);
        if (found == null)
            throw new InvalidOperationException("Bone " + name + " not found under " + under.name + ".");
        return found;
    }

    // ---------------------------------------------------------------- animator

    const float StartMoving = 0.1f;
    const float StopMoving = 0.08f;
    const float StopLaughing = 0.3f;
    const float StumbleBlend = 0.1f;
    /// <summary>Share of the swing after which ClownAI goes back to the chase (ShouldLeaveSwingAnimation).</summary>
    const float SwingEndsAt = 0.95f;

    static AnimatorController BuildController(Dictionary<string, AnimationClip> clips, AvatarMask upperBody, ClipData data, Vector2 blendSpeeds)
    {
        var controller = AssetDatabase.LoadAssetAtPath<AnimatorController>(ControllerPath);
        if (controller == null)
            controller = AnimatorController.CreateAnimatorControllerAtPath(ControllerPath);
        while (controller.layers.Length > 0)
            controller.RemoveLayer(controller.layers.Length - 1);
        while (controller.parameters.Length > 0)
            controller.RemoveParameter(controller.parameters.Length - 1);
        // Including the hidden ones: blend trees are not "representations" and would pile up with every build.
        foreach (UnityEngine.Object leftover in AssetDatabase.LoadAllAssetsAtPath(ControllerPath))
            if (leftover != null && leftover != controller)
                UnityEngine.Object.DestroyImmediate(leftover, true);

        controller.AddParameter("Speed", AnimatorControllerParameterType.Float);
        controller.AddParameter("Grounded", AnimatorControllerParameterType.Bool);
        controller.AddParameter("VerticalVelocity", AnimatorControllerParameterType.Float);
        controller.AddParameter("Swing", AnimatorControllerParameterType.Trigger);
        controller.AddParameter("Flinch", AnimatorControllerParameterType.Trigger);
        controller.AddParameter("Blinded", AnimatorControllerParameterType.Bool);
        controller.AddParameter("Reeling", AnimatorControllerParameterType.Bool);
        controller.AddParameter("Searching", AnimatorControllerParameterType.Bool);
        controller.AddParameter("Laughing", AnimatorControllerParameterType.Bool);
        controller.AddParameter(new AnimatorControllerParameter { name = "GaitRate", type = AnimatorControllerParameterType.Float, defaultFloat = 1f });

        controller.AddLayer("Base Layer");
        AnimatorStateMachine body = controller.layers[0].stateMachine;
        AnimatorState idle = AddState(body, "Idle", clips["Idle"], 0, 0);
        AnimatorState move = AddState(body, "Move", BuildMoveTree(controller, clips, blendSpeeds), 1, 0, true);
        AnimatorState search = AddState(body, "Search", clips["Search"], 2, 0);
        AnimatorState laugh = AddState(body, "Laugh", clips["Laugh"], 3, 0);
        AnimatorState swing = AddState(body, "Hammer Swing", clips["Swing"], 0, 2); // ClownAI and NetworkClownAvatar know this one
        AnimatorState flash = AddState(body, "Flash Hit", clips["Flash"], 0, -2);
        AnimatorState stagger = AddState(body, "Stagger", clips["Stagger"], 1, -2, true);
        AddState(body, "Death", clips["Death"], 3, 2); // ...and this one; it is faded to by name and has no way out
        body.defaultState = idle;

        // A flash cuts through everything.
        Any(body, flash, 0.13f, If("Blinded"), If("Reeling"));
        Any(body, stagger, StumbleBlend, If("Blinded"), Not("Reeling")); // the recoil ends on the stumble's first pose
        // To itself as well: on a joined client the state can arrive together with the trigger, which would otherwise stay
        // armed and play the swing a second time when this one is over.
        Any(body, swing, 0.12f, If("Swing")).canTransitionToSelf = true;

        // He sets off in the moment of the stride that is closest to how he stands.
        float setOff = data["Patrol"].enter;
        Go(idle, move, 0.25f, Above(StartMoving)).offset = setOff;
        Go(idle, search, 0.25f, If("Searching"), Below(StopMoving));
        Go(idle, laugh, 0.2f, If("Laughing"), Below(StopMoving));

        Go(move, laugh, 0.25f, If("Laughing"), Below(StopMoving));
        Go(move, search, 0.3f, If("Searching"), Below(StopMoving));
        Go(move, idle, 0.3f, Below(StopMoving));

        Go(search, move, 0.25f, Above(StartMoving)).offset = setOff;
        Go(search, laugh, 0.25f, If("Laughing"));
        Go(search, idle, 0.3f, Not("Searching"));

        Go(laugh, move, 0.25f, Above(StartMoving)).offset = setOff;
        Go(laugh, idle, StopLaughing, Not("Laughing"));

        Go(flash, idle, 0.3f, Not("Blinded"));
        Go(stagger, move, 0.35f, Not("Blinded"), Above(StartMoving)).offset = setOff;
        Go(stagger, idle, 0.45f, Not("Blinded"));

        // Setting off again cuts into this fade through Idle's own way out.
        AfterClip(swing, idle, 0.25f, SwingEndsAt);

        // The flinch lies on top of everything, from the spine up. An additive layer adds nothing while it is empty, so it
        // can stay at full weight. It has to be a layer of its own: NetworkAnimator throws on synced ones.
        var flinchMachine = new AnimatorStateMachine { name = "Flinch", hideFlags = HideFlags.HideInHierarchy };
        AssetDatabase.AddObjectToAsset(flinchMachine, controller);
        controller.AddLayer(new AnimatorControllerLayer
        {
            name = "Flinch",
            stateMachine = flinchMachine,
            avatarMask = upperBody,
            defaultWeight = 1f,
            blendingMode = AnimatorLayerBlendingMode.Additive,
        });
        AnimatorState empty = flinchMachine.AddState("Empty", new Vector3(260f, 0f));
        AnimatorState flinch = flinchMachine.AddState("Flinch", new Vector3(520f, 0f));
        flinch.motion = clips["Flinch"];
        flinchMachine.defaultState = empty;
        Any(flinchMachine, flinch, 0.05f, If("Flinch")).canTransitionToSelf = true;
        AfterClip(flinch, empty, 0.12f, 1f - 0.12f / clips["Flinch"].length);

        EditorUtility.SetDirty(controller);
        return controller;
    }

    /// <summary>
    /// Patrol and chase in one state: both hold the same two strides, so Unity keeps the feet in step while it fades
    /// from one to the other. He needs that more than the Jailor: the bigger he grows in a chase, the more of it is
    /// patrol (ClownAI.UpdateAnimatorParameters).
    /// </summary>
    static BlendTree BuildMoveTree(AnimatorController controller, Dictionary<string, AnimationClip> clips, Vector2 blendSpeeds)
    {
        var tree = new BlendTree
        {
            name = "Move",
            hideFlags = HideFlags.HideInHierarchy,
            blendType = BlendTreeType.Simple1D,
            blendParameter = "Speed",
            useAutomaticThresholds = false,
        };
        AssetDatabase.AddObjectToAsset(tree, controller);
        tree.AddChild(clips["Patrol"], blendSpeeds.x);
        tree.AddChild(clips["Chase"], blendSpeeds.y);
        return tree;
    }

    /// <summary>The animator's Speed is his speed over his run speed: where the two clips play at the speed they were made for.</summary>
    static Vector2 MoveBlendSpeeds(string prefabPath, ClipData data)
    {
        var ai = new SerializedObject(AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath).GetComponent<ClownAI>());
        float runSpeed = Field(ai, "runSpeed").floatValue;
        return new Vector2(data["Patrol"].speed / runSpeed, Mathf.Min(1f, data["Chase"].speed / runSpeed));
    }

    static AnimatorState AddState(AnimatorStateMachine machine, string name, Motion motion, int column, int row, bool followsSpeed = false)
    {
        AnimatorState state = machine.AddState(name, new Vector3(260f + column * 260f, row * 90f));
        state.motion = motion;
        state.writeDefaultValues = true;
        if (followsSpeed)
        {
            state.speedParameter = "GaitRate";
            state.speedParameterActive = true;
        }
        return state;
    }

    readonly struct Condition
    {
        public readonly AnimatorConditionMode Mode;
        public readonly float Threshold;
        public readonly string Parameter;

        public Condition(AnimatorConditionMode mode, float threshold, string parameter)
        {
            Mode = mode;
            Threshold = threshold;
            Parameter = parameter;
        }
    }

    static Condition If(string parameter) => new Condition(AnimatorConditionMode.If, 0f, parameter);
    static Condition Not(string parameter) => new Condition(AnimatorConditionMode.IfNot, 0f, parameter);
    static Condition Above(float speed) => new Condition(AnimatorConditionMode.Greater, speed, "Speed");
    static Condition Below(float speed) => new Condition(AnimatorConditionMode.Less, speed, "Speed");

    static AnimatorStateTransition Go(AnimatorState from, AnimatorState to, float seconds, params Condition[] when)
    {
        return Configure(from.AddTransition(to), seconds, when);
    }

    static AnimatorStateTransition Any(AnimatorStateMachine machine, AnimatorState to, float seconds, params Condition[] when)
    {
        AnimatorStateTransition transition = Configure(machine.AddAnyStateTransition(to), seconds, when);
        transition.canTransitionToSelf = false;
        return transition;
    }

    static AnimatorStateTransition Configure(AnimatorStateTransition transition, float seconds, Condition[] when)
    {
        transition.hasExitTime = false;
        transition.hasFixedDuration = true;
        transition.duration = seconds;
        // A sighting or a flash must not wait for a blend to finish.
        transition.interruptionSource = TransitionInterruptionSource.Destination;
        foreach (Condition condition in when)
            transition.AddCondition(condition.Mode, condition.Threshold, condition.Parameter);
        return transition;
    }

    static void AfterClip(AnimatorState from, AnimatorState to, float seconds, float leavesAt)
    {
        AnimatorStateTransition transition = Go(from, to, seconds);
        transition.hasExitTime = true;
        transition.exitTime = Mathf.Clamp01(leavesAt);
    }

    // ---------------------------------------------------------------- measuring him

    struct Measured
    {
        public float height;       // soles to the top of his hair as he stands
        public float reach;        // from his hips to the farthest point of him or the mallet, in any clip
        public float hunchDrop;    // how much lower a full hunch makes him
        public Vector3 faceInHead; // the way his face looks, in the head bone's space
        public Vector3 crownInHead; // from the head bone to the top of his hair, in the same space
        public Vector3 fistInHand; // what his left fist closes round, in the hand bone's space
        public Vector3 handleInMallet; // along the handle towards the head, in the mallet bone's space
        public Vector3 barrelInMallet; // the long side of the mallet's head, in the mallet bone's space
        public string report;
    }

    /// <summary>His skin in whatever pose the bones are in.</summary>
    class PosedSkin
    {
        readonly Transform _root, _hips;
        readonly SkinnedMeshRenderer _skin;
        readonly bool[] _isMallet;
        readonly Mesh _baked = new Mesh { hideFlags = HideFlags.HideAndDontSave };
        readonly List<Vector3> _points = new List<Vector3>();

        public float top, malletTop, bottom, reach;

        public PosedSkin(GameObject figure)
        {
            _root = figure.transform;
            _hips = FindBone(_root, BonePrefix + "Hips");
            _skin = figure.GetComponentInChildren<SkinnedMeshRenderer>(true);
            Transform mallet = FindBone(_root, MalletBone);
            Transform[] bones = _skin.bones;
            _isMallet = _skin.sharedMesh.boneWeights.Select(w => bones[w.boneIndex0] == mallet).ToArray();
            if (_isMallet.Length == 0)
                throw new InvalidOperationException("The mesh in " + ModelPath + " cannot be read or has no weights.");
        }

        public void Read()
        {
            _skin.BakeMesh(_baked, true);
            _baked.GetVertices(_points);
            Matrix4x4 toRoot = _root.worldToLocalMatrix * _skin.transform.localToWorldMatrix;
            Vector3 hips = _root.InverseTransformPoint(_hips.position);
            top = malletTop = float.NegativeInfinity;
            bottom = float.PositiveInfinity;
            float farthest = 0f;
            for (int i = 0; i < _points.Count; i++)
            {
                Vector3 p = toRoot.MultiplyPoint3x4(_points[i]);
                farthest = Mathf.Max(farthest, (p - hips).sqrMagnitude);
                if (_isMallet[i])
                {
                    malletTop = Mathf.Max(malletTop, p.y);
                    continue;
                }
                top = Mathf.Max(top, p.y);
                bottom = Mathf.Min(bottom, p.y);
            }
            reach = Mathf.Sqrt(farthest);
        }

        /// <summary>Its head is by far the widest thing on the handle. Across it, the farthest two points lie along it.</summary>
        public Vector3 LongSideOfMallet(out Vector3 towardsHead)
        {
            Read();
            Transform mallet = FindBone(_root, MalletBone);
            Vector3 handle = FindBone(_root, "LeftGrip").localPosition.normalized;
            Matrix4x4 toMallet = mallet.worldToLocalMatrix * _skin.transform.localToWorldMatrix;
            Vector3[] all = Enumerable.Range(0, _points.Count).Where(i => _isMallet[i])
                .Select(i => toMallet.MultiplyPoint3x4(_points[i])).ToArray();
            // The left hand's place on the handle lies on one side of the right fist in some clips, on the other in others.
            Vector3 widest = all.OrderByDescending(p => Vector3.ProjectOnPlane(p, handle).sqrMagnitude).First();
            towardsHead = Vector3.Dot(widest, handle) < 0f ? -handle : handle;
            Vector3[] across = all.Select(p => Vector3.ProjectOnPlane(p, handle)).ToArray();
            Vector3 one = across.OrderByDescending(p => p.sqrMagnitude).First();
            Vector3 middle = (one + across.OrderByDescending(p => (p - one).sqrMagnitude).First()) * 0.5f;
            // The corners of a barrel lie on a circle round its axis: their mean on one side is the axis.
            Vector3 sum = Vector3.zero;
            foreach (Vector3 p in across)
                if (Vector3.Dot(p - middle, one - middle) > 0.8f * (one - middle).sqrMagnitude)
                    sum += p - middle;
            return sum.normalized;
        }

        public void Discard()
        {
            UnityEngine.Object.DestroyImmediate(_baked);
        }
    }

    static Measured Measure(GameObject model, Dictionary<string, AnimationClip> clips, string prefabPath)
    {
        Scene scene = EditorSceneManager.NewPreviewScene(); // never in the scene somebody has open
        PosedSkin skin = null;
        try
        {
            var figure = (GameObject)PrefabUtility.InstantiatePrefab(model, scene);
            figure.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            skin = new PosedSkin(figure);
            skin.Read();
            if (Mathf.Abs(skin.bottom) > 0.02f || skin.top < 1.8f || skin.top > 2.8f)
                throw new InvalidOperationException("The model stands from " + skin.bottom.ToString("F3") + " to " + skin.top.ToString("F3")
                    + " m. It has to be exported in metres with the soles at 0.");

            Transform head = FindBone(figure.transform, BonePrefix + "Head");
            Transform hand = FindBone(figure.transform, BonePrefix + "RightHand");
            var result = new Measured
            {
                faceInHead = head.InverseTransformDirection(Quaternion.AngleAxis(FaceDownInBindPose, Vector3.right) * Vector3.forward),
            };

            Vector3 handInBindPose = hand.position;
            var report = new StringBuilder("clip      top of the hair   mallet up to  lowest sole  farthest from hips\n");
            foreach (string name in ClipNames)
            {
                AnimationClip clip = clips[name];
                var tops = new List<float>();
                float mallet = float.NegativeInfinity, low = float.PositiveInfinity, far = 0f;
                int samples = Mathf.Max(2, Mathf.CeilToInt(clip.length * 10f));
                for (int i = 0; i < samples; i++)
                {
                    clip.SampleAnimation(figure, clip.length * i / (samples - 1));
                    skin.Read();
                    tops.Add(skin.top);
                    mallet = Mathf.Max(mallet, skin.malletTop);
                    low = Mathf.Min(low, skin.bottom);
                    far = Mathf.Max(far, skin.reach);
                }
                tops.Sort();
                if (name == "Idle")
                {
                    if ((hand.position - handInBindPose).sqrMagnitude < 1e-6f)
                        throw new InvalidOperationException("Sampling " + ClipPath(name) + " does not move him.");
                    result.height = Mathf.Round(tops[tops.Count / 2] * 1000f) / 1000f;
                }
                result.reach = Mathf.Max(result.reach, far);
                report.AppendLine(name.PadRight(8) + "  " + tops[0].ToString("F2") + " " + tops[tops.Count / 2].ToString("F2") + " " + tops[tops.Count - 1].ToString("F2")
                    + "    " + mallet.ToString("F2").PadLeft(6) + "        " + low.ToString("F3").PadLeft(6) + "       " + far.ToString("F2"));
            }

            result.hunchDrop = MeasureHunch(figure, skin, clips["Idle"], prefabPath);
            clips["Idle"].SampleAnimation(figure, 0f);
            skin.Read();
            result.crownInHead = head.InverseTransformVector(Vector3.up * (skin.top - head.position.y));
            result.fistInHand = MeasureFist(figure, clips["Chase"], report);
            result.barrelInMallet = skin.LongSideOfMallet(out result.handleInMallet);
            report.AppendLine("in the mallet's bone the handle runs to the head along " + result.handleInMallet.ToString("F3")
                + ", the long side of the head along " + result.barrelInMallet.ToString("F3"));
            result.report = report.ToString();
            return result;
        }
        finally
        {
            skin?.Discard();
            EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    /// <summary>
    /// Where the handle runs through his left fist. Taken from the clip in which both hands hold it from beginning to end,
    /// so that it is the very point the animation was made with: he would otherwise hold the mallet beside his fist.
    /// </summary>
    static Vector3 MeasureFist(GameObject figure, AnimationClip chase, StringBuilder report)
    {
        Transform hand = FindBone(figure.transform, BonePrefix + "LeftHand");
        Transform grip = FindBone(figure.transform, "LeftGrip");
        var points = new Vector3[12];
        for (int i = 0; i < points.Length; i++)
        {
            chase.SampleAnimation(figure, chase.length * i / points.Length);
            points[i] = hand.InverseTransformPoint(grip.position);
        }

        Vector3 middle = points.Aggregate(Vector3.zero, (sum, p) => sum + p) / points.Length;
        float off = points.Max(p => hand.TransformVector(p - middle).magnitude);
        report.AppendLine("left fist round the handle " + (hand.TransformVector(middle).magnitude * 100f).ToString("F1") + " cm from the wrist, in the chase never off by more than " + (off * 100f).ToString("F1") + " cm");
        if (off < 0.02f)
            return middle;
        report.AppendLine("CHECK: his left hand does not stay on the mallet in Chase. ClownHandGrip works out his fist from the hand bones instead.");
        return Vector3.zero;
    }

    /// <summary>
    /// How much lower a full hunch really makes him as he stands. ClownDynamicScale needs the true figure: with too much
    /// his hair goes through the ceiling, with too little he stays smaller than would fit.
    /// </summary>
    static float MeasureHunch(GameObject figure, PosedSkin skin, AnimationClip idle, string prefabPath)
    {
        var scale = new SerializedObject(AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath).GetComponent<ClownDynamicScale>());
        Vector3 axis = Field(scale, "bendAxis").vector3Value;
        idle.SampleAnimation(figure, 0f);
        skin.Read();
        float upright = skin.top;
        foreach ((string bone, string degrees) in new[] { ("Spine", "bendSpineDeg"), ("Spine1", "bendSpine1Deg"), ("Spine2", "bendSpine2Deg"), ("Neck", "bendNeckDeg"), ("Head", "bendHeadDeg") })
            FindBone(figure.transform, BonePrefix + bone).localRotation *= Quaternion.AngleAxis(Field(scale, degrees).floatValue * MaxBend, axis);
        skin.Read();
        return upright - skin.top;
    }

    // ---------------------------------------------------------------- prefab

    static string UpdatePrefab(string prefabPath, GameObject model, Material[] materials, AnimatorController controller, ClipData data, Vector2 blendSpeeds, Measured size)
    {
        GameObject root = PrefabUtility.LoadPrefabContents(prefabPath);
        try
        {
            // The old body and the hammer that was tied to it. What is heard stays.
            foreach (Transform child in root.transform.Cast<Transform>().ToArray())
                if (child.GetComponentInChildren<AudioSource>(true) == null)
                    UnityEngine.Object.DestroyImmediate(child.gameObject);

            GameObject copy = UnityEngine.Object.Instantiate(model);
            Transform hips = FindBone(copy.transform, BonePrefix + "Hips");
            var skin = copy.GetComponentInChildren<SkinnedMeshRenderer>(true);
            Transform rig = hips.parent;
            if (rig.name != RigObject || rig.parent != copy.transform)
                throw new InvalidOperationException("Expected " + RigObject + " between the model and the hips, found " + rig.name + ".");
            rig.SetParent(root.transform, false);
            rig.SetSiblingIndex(0);
            skin.transform.SetParent(root.transform, false);
            skin.transform.SetSiblingIndex(1);
            skin.gameObject.name = MeshObject;
            UnityEngine.Object.DestroyImmediate(copy);

            skin.sharedMaterials = OrderedMaterials(model, materials);
            skin.rootBone = hips;
            // As far as any clip takes him or the mallet, so he never vanishes at the edge of the screen. Hunch and gaze
            // only make him smaller; the tenth is for the cloth.
            skin.localBounds = new Bounds(Vector3.zero, Vector3.one * (2f * (size.reach + 0.1f)));
            skin.updateWhenOffscreen = false;
            skin.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On;
            skin.receiveShadows = true;

            root.GetComponent<Animator>().runtimeAnimatorController = controller;
            var body = root.GetComponent<CharacterController>();
            body.height = size.height;
            body.center = new Vector3(0f, size.height * 0.5f + CapsuleAboveSoles, 0f);

            WriteAi(root.GetComponent<ClownAI>(), data, blendSpeeds);
            WriteScale(root.GetComponent<ClownDynamicScale>(), size);
            WriteBodyScripts(root, skin, size);

            PrefabUtility.SaveAsPrefabAsset(root, prefabPath, out bool saved);
            if (!saved)
                throw new InvalidOperationException("Unity did not save " + prefabPath + ".");
            string report = skin.sharedMesh.vertexCount + " vertices, " + skin.bones.Length + " bones, " + size.height.ToString("F3") + " m tall, a full hunch takes off " + size.hunchDrop.ToString("F2") + " m.";
            if (Mathf.Abs(size.height - ExpectedHeight) > 0.08f)
                report += "\nCHECK: he was planned to stand " + ExpectedHeight.ToString("F2") + " m tall. His height decides how far he can grow under a ceiling.";
            if (Mathf.Abs(size.hunchDrop - ExpectedHunchDrop) > 0.08f)
                report += "\nCHECK: the hunch was planned to take off " + ExpectedHunchDrop.ToString("F2") + " m. With less he stays smaller under a ceiling.";
            string loose = LooseChains(root);
            if (loose != "")
                report += "\nCHECK: nothing moves these chains: " + loose + ".";
            return report;
        }
        finally
        {
            PrefabUtility.UnloadPrefabContents(root);
        }
    }

    static void WriteAi(ClownAI target, ClipData data, Vector2 blendSpeeds)
    {
        var ai = new SerializedObject(target);
        ClipData.Clip patrol = data["Patrol"], chase = data["Chase"], stagger = data["Stagger"], swing = data["Swing"];
        // His feet stay on the floor and are heard when they come down.
        Field(ai, "moveBlendSpeeds").vector2Value = blendSpeeds;
        Field(ai, "moveClipSeconds").vector2Value = new Vector2(patrol.seconds, chase.seconds);
        Field(ai, "walkClipSpeed").floatValue = patrol.speed;
        Field(ai, "runClipSpeed").floatValue = chase.speed;
        Field(ai, "staggerClipSpeed").floatValue = stagger.speed;
        SetPhases(ai, "walkStepPhases", patrol.steps);
        SetPhases(ai, "runStepPhases", chase.steps);
        SetPhases(ai, "staggerStepPhases", stagger.steps);
        // The delay counts from the decision to strike and the clip starts a frame or two later, so it is the delay that
        // decides, as it always has.
        Field(ai, "swingClipDurationFallback").floatValue = swing.seconds;
        Field(ai, "hammerHitNormalizedTime").floatValue = SwingHitSeconds / swing.seconds;
        Field(ai, "hammerHitFallbackDelay").floatValue = SwingHitSeconds;
        // Layer 1 used to hold his arms; now it is the flinch, which may play out when he dies.
        Field(ai, "hammerCarryLayerIndex").intValue = -1;
        // One whole look around; recoil and laugh hand over while they still play.
        Field(ai, "investigationLookSeconds").floatValue = data["Search"].seconds;
        Field(ai, "flashRecoilSeconds").floatValue = data["Flash"].seconds - StumbleBlend;
        Field(ai, "laughSeconds").floatValue = data["Laugh"].seconds - StopLaughing;
        ai.ApplyModifiedPropertiesWithoutUndo();
    }

    static void WriteScale(ClownDynamicScale target, Measured size)
    {
        var scale = new SerializedObject(target);
        Field(scale, "maxBend").floatValue = MaxBend;
        // A little less than he really gets lower, or his hair touches the ceiling.
        Field(scale, "maxHunchDrop").floatValue = Mathf.Floor(size.hunchDrop * 97f) / 100f;
        Field(scale, "crownInHead").vector3Value = size.crownInHead;
        // His elbows come in and his hands stay where they are. The old value was made for swinging the whole arm.
        Field(scale, "armTuckDeg").floatValue = 20f;
        scale.ApplyModifiedPropertiesWithoutUndo();
    }

    /// <summary>Everything that is only looks. New components go to the end of the list: Netcode addresses the network
    /// scripts by their place in it.</summary>
    static void WriteBodyScripts(GameObject root, SkinnedMeshRenderer skin, Measured size)
    {
        var soles = new SerializedObject(GetOrAdd<ClownSoleLift>(root));
        Field(soles, "heelBehindAnkle").floatValue = HeelBehindAnkle;
        Field(soles, "toesBeyondJoint").floatValue = ToesBeyondJoint;
        soles.ApplyModifiedPropertiesWithoutUndo();
        GetOrAdd<ClownFootPlant>(root);
        GetOrAdd<ClownBodyWeight>(root);

        var look = new SerializedObject(GetOrAdd<ClownHeadLook>(root));
        Field(look, "dynamicScale").objectReferenceValue = root.GetComponent<ClownDynamicScale>();
        Field(look, "headFaceAxisLocal").vector3Value = size.faceInHead;
        look.ApplyModifiedPropertiesWithoutUndo();
        var grip = new SerializedObject(GetOrAdd<ClownHandGrip>(root));
        Field(grip, "fistInHand").vector3Value = size.fistInHand;
        grip.ApplyModifiedPropertiesWithoutUndo();
        var carry = new SerializedObject(GetOrAdd<ClownLowCarry>(root));
        Field(carry, "handleInMallet").vector3Value = size.handleInMallet;
        Field(carry, "barrelInMallet").vector3Value = size.barrelInMallet;
        carry.ApplyModifiedPropertiesWithoutUndo();

        var cloth = new SerializedObject(GetOrAdd<JailorClothMotion>(root));
        SetStrings(cloth, "clothPrefixes", ClothPrefixes);
        // A stiff, starched collar: it trembles, it does not flap.
        Field(cloth, "swingFrequency").vector2Value = new Vector2(3.5f, 3f);
        Field(cloth, "maxLag").floatValue = 0.045f;
        Field(cloth, "maxInwardLag").floatValue = 0.015f;
        SerializedProperty chains = Field(cloth, "hangingChains");
        chains.arraySize = HangingChains.Length;
        for (int i = 0; i < HangingChains.Length; i++)
        {
            (string prefix, float airDrag, float damping, Vector2 pull) = HangingChains[i];
            SerializedProperty chain = chains.GetArrayElementAtIndex(i);
            chain.FindPropertyRelative("chainPrefix").stringValue = prefix;
            chain.FindPropertyRelative("airDrag").floatValue = airDrag;
            chain.FindPropertyRelative("damping").floatValue = damping;
            chain.FindPropertyRelative("shapePull").vector2Value = pull;
            chain.FindPropertyRelative("thickness").floatValue = 0.02f;
        }
        // At 2.8 times his size everything on him moves 2.8 times as fast.
        Field(cloth, "maxPointSpeed").floatValue = 30f;
        Field(cloth, "visibilityRenderer").objectReferenceValue = skin;
        cloth.ApplyModifiedPropertiesWithoutUndo();
    }

    static string LooseChains(GameObject root)
    {
        string[] moved = ClothPrefixes.Concat(HangingChains.Select(c => c.prefix)).ToArray();
        string[] names = root.GetComponentsInChildren<Transform>(true).Select(t => t.name).ToArray();
        return string.Join(", ", names
            .Where(n => n.EndsWith("_1", StringComparison.Ordinal))
            .Select(n => n.Substring(0, n.Length - 2))
            .Where(chain => names.Contains(chain + "_end") && !moved.Any(p => chain.StartsWith(p, StringComparison.Ordinal))));
    }

    /// <summary>
    /// The number clients know him by must be the one they were built with. Netcode writes it when an object is imported;
    /// should that ever give another one here, the old one is put back.
    /// </summary>
    static void KeepNetworkHash(string prefabPath, string before)
    {
        var root = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        var network = new SerializedObject(root.GetComponent<NetworkObject>());
        SerializedProperty hash = Field(network, "GlobalObjectIdHash");
        const string key = "GlobalObjectIdHash: ";
        int start = before.IndexOf(key, StringComparison.Ordinal) + key.Length;
        uint known = uint.Parse(before.Substring(start, before.IndexOfAny(new[] { '\r', '\n' }, start) - start));
        if (prefabPath != PrefabPath || hash.uintValue == known)
            return;
        Debug.LogWarning("ClownModelSetup: saving gave the Clown the network hash " + hash.uintValue + "; put back to " + known + ".");
        hash.uintValue = known;
        network.ApplyModifiedPropertiesWithoutUndo();
        PrefabUtility.SavePrefabAsset(root);
    }

    static T GetOrAdd<T>(GameObject on) where T : Component
    {
        return on.TryGetComponent(out T there) ? there : on.AddComponent<T>();
    }

    /// <summary>A renamed field must stop the setup; written past it, he would only look a little wrong.</summary>
    static SerializedProperty Field(SerializedObject on, string name)
    {
        return on.FindProperty(name) ?? throw new InvalidOperationException(on.targetObject.GetType().Name + " has no field " + name + ".");
    }

    static void SetPhases(SerializedObject on, string field, float[] phases)
    {
        SerializedProperty list = Field(on, field);
        list.arraySize = phases.Length;
        for (int i = 0; i < phases.Length; i++)
            list.GetArrayElementAtIndex(i).floatValue = phases[i];
    }

    static void SetStrings(SerializedObject on, string field, string[] values)
    {
        SerializedProperty list = Field(on, field);
        list.arraySize = values.Length;
        for (int i = 0; i < values.Length; i++)
            list.GetArrayElementAtIndex(i).stringValue = values[i];
    }

    static Material[] OrderedMaterials(GameObject model, Material[] materials)
    {
        Material[] inModel = model.GetComponentInChildren<SkinnedMeshRenderer>(true).sharedMaterials;
        return inModel.Select(m => materials.FirstOrDefault(x => x.name == m.name) ?? throw new InvalidOperationException("Unknown material " + m.name + " in " + ModelPath + ".")).ToArray();
    }
}
