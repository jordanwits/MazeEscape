using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

/// <summary>
/// Puts the Jailor exported from Blender (Blender/jailor, model source Blender/Jailor.blend) into the game:
/// import settings for model, clips and textures, the two materials, the upper-body mask, the animator controller,
/// and the visual half of Jailor.prefab. Safe to run again after every export; asset GUIDs and everything on the
/// prefab root (AI, network, collider, audio) are kept.
/// </summary>
public static class JailorModelSetup
{
    const string Folder = "Assets/Characters/Jailor/";
    const string ModelPath = Folder + "Models/Jailor.fbx";
    const string ClipFolder = Folder + "Animations/";
    const string TextureFolder = Folder + "Textures/";
    const string MaterialFolder = Folder + "Materials/";
    const string ControllerPath = ClipFolder + "JailorRig.controller";
    const string MaskPath = ClipFolder + "JailorUpperBodyRig.mask";
    const string PrefabPath = "Assets/Prefabs/Enemies/Dungeon/Jailor/Jailor.prefab";
    /// <summary>Written by Blender/jailor/links.py: when feet come down, where the jumps come out, how he sets off.</summary>
    const string ClipDataPath = ClipFolder + "JailorClips.json";
    const string BonePrefix = "mixamorig:";
    /// <summary>
    /// The armature object from Blender. It turns Blender's axes into Unity's and sits between the prefab root and the
    /// hips. It must stay a child of its own: every exported clip has curves for it, and if Unity folded it into the
    /// top object those would pin the enemy to one spot.
    /// </summary>
    const string RigObject = "Jailor_Rig";
    static readonly string[] MaterialNames = { "Jailor_Body", "Jailor_Cloth" };

    /// <summary>Clips that repeat. Everything else plays once.</summary>
    static readonly HashSet<string> Loops = new HashSet<string> { "Idle", "Patrol", "Chase", "CarryIdle", "CarryRun", "Stagger", "Search" };

    [MenuItem("Tools/Enemies/Set Up Jailor From Blender Export")]
    public static void Run()
    {
        Debug.Log(Build());
    }

    [Serializable]
    class ClipData
    {
        public Clip[] clips;
        public float jumpLandsInMove;
        public float jumpLandsInCarryRun;
        public float jumpLandingSeconds;
        public float[] takeOffInMove;
        public float[] takeOffInCarryRun;

        [Serializable]
        public class Clip
        {
            public string name;
            public float seconds;
            public float speed;
            public float[] steps;
            public float enter;
        }

        public Clip this[string name] => clips.First(c => c.name == name);
    }

    /// <param name="prefabPath">Another prefab with the Jailor's components, to try an export without touching the real one.</param>
    public static string Build(string prefabPath = PrefabPath)
    {
        if (!File.Exists(ModelPath))
            return "JailorModelSetup: " + ModelPath + " is missing. Export it from Blender first.";

        Material[] materials = BuildMaterials();
        ImportModel(materials);
        Dictionary<string, AnimationClip> clips = ImportClips();
        AvatarMask mask = BuildUpperBodyMask();
        ClipData data = JsonUtility.FromJson<ClipData>(File.ReadAllText(ClipDataPath));
        Vector2 blendSpeeds = MoveBlendSpeeds(prefabPath, data);
        AnimatorController controller = BuildController(clips, mask, data, blendSpeeds);
        string prefabReport = UpdatePrefab(prefabPath, materials, controller, data, blendSpeeds);
        AssetDatabase.SaveAssets();
        return "JailorModelSetup: " + clips.Count + " clips. " + prefabReport;
    }

    // ---------------------------------------------------------------- textures and materials
    static Texture2D ImportTexture(string material, string map, bool colour, bool normal, bool keepAlpha, TextureImporterFormat format)
    {
        string path = TextureFolder + material + "_" + map + ".png";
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
        // Unity's default (BC1/BC3) breaks the soft colours of his face into blocks. BC7 and BC5 do not.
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
            // Cloth is one layer thick and seen from both sides (inside of the hood, open robe).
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
            material.SetFloat("_Metallic", 1f);
            material.SetFloat("_Smoothness", 1f);
            material.SetFloat("_SmoothnessTextureChannel", 0f);
            material.SetTexture("_OcclusionMap", occlusion);
            material.SetFloat("_OcclusionStrength", 1f);
            material.SetFloat("_Cull", (float)(cloth ? UnityEngine.Rendering.CullMode.Off : UnityEngine.Rendering.CullMode.Back));
            material.doubleSidedGI = cloth;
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
        importer.avatarSetup = ModelImporterAvatarSetup.NoAvatar; // clips bind by bone path, as on the old Jailor
        importer.optimizeGameObjects = false;
    }

    static void ImportModel(Material[] materials)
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
        // Fewer triangles the smaller he is on screen; he is full detail up close.
        importer.generateMeshLods = true;
        importer.weldVertices = true;
        importer.indexFormat = ModelImporterIndexFormat.Auto;
        importer.skinWeights = ModelImporterSkinWeights.Standard;
        importer.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
        importer.materialLocation = ModelImporterMaterialLocation.InPrefab;
        for (int i = 0; i < materials.Length; i++)
            importer.AddRemap(new AssetImporter.SourceAssetIdentifier(typeof(Material), MaterialNames[i]), materials[i]);
        importer.SaveAndReimport();
    }

    static Dictionary<string, AnimationClip> ImportClips()
    {
        var clips = new Dictionary<string, AnimationClip>();
        foreach (string file in Directory.GetFiles(ClipFolder, "Jailor@*.fbx"))
        {
            string path = file.Replace('\\', '/');
            string name = Path.GetFileNameWithoutExtension(path).Substring("Jailor@".Length);
            AssetDatabase.ImportAsset(path);
            var importer = (ModelImporter)AssetImporter.GetAtPath(path);
            SetCommon(importer);
            importer.importAnimation = true;
            importer.materialImportMode = ModelImporterMaterialImportMode.None;
            importer.resampleCurves = true;
            // The robe moves in every frame. Optimal stores such channels as plain samples, a third of the size of keys.
            importer.animationCompression = ModelImporterAnimationCompression.Optimal;
            importer.animationRotationError = 0.05f; // planted feet show every millimetre
            importer.animationPositionError = 0.05f;
            importer.animationScaleError = 0.5f;
            importer.removeConstantScaleCurves = true;
            ModelImporterClipAnimation[] takes = importer.defaultClipAnimations;
            if (takes.Length != 1)
                throw new InvalidOperationException(path + " has " + takes.Length + " takes, expected 1.");
            takes[0].name = name;
            takes[0].loopTime = Loops.Contains(name);
            takes[0].loopPose = false; // first and last frame are identical already
            importer.clipAnimations = takes;
            importer.SaveAndReimport();

            AnimationClip clip = AssetDatabase.LoadAllAssetsAtPath(path).OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview", StringComparison.Ordinal));
            string stray = AnimationUtility.GetCurveBindings(clip).Select(b => b.path).FirstOrDefault(b => !b.StartsWith(RigObject, StringComparison.Ordinal));
            if (stray != null)
                throw new InvalidOperationException(path + " animates '" + stray + "', expected only paths under " + RigObject + ".");
            clips[name] = clip;
        }
        return clips;
    }

    static AvatarMask BuildUpperBodyMask()
    {
        var mask = AssetDatabase.LoadAssetAtPath<AvatarMask>(MaskPath);
        if (mask == null)
        {
            mask = new AvatarMask();
            AssetDatabase.CreateAsset(mask, MaskPath);
        }

        var model = AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath);
        Transform hips = FindBone(model.transform, BonePrefix + "Hips");
        Transform root = model.transform;
        Transform[] bones = hips.GetComponentsInChildren<Transform>(true);
        Transform spine = FindBone(hips, BonePrefix + "Spine");
        mask.transformCount = bones.Length;
        for (int i = 0; i < bones.Length; i++)
        {
            mask.SetTransformPath(i, AnimationUtility.CalculateTransformPath(bones[i], root));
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
        controller.AddParameter("Grab", AnimatorControllerParameterType.Trigger);
        controller.AddParameter("Jump", AnimatorControllerParameterType.Trigger);
        controller.AddParameter("Carrying", AnimatorControllerParameterType.Bool);
        controller.AddParameter("Blinded", AnimatorControllerParameterType.Bool);
        controller.AddParameter("Reeling", AnimatorControllerParameterType.Bool);
        controller.AddParameter("Searching", AnimatorControllerParameterType.Bool);
        controller.AddParameter("PuttingDown", AnimatorControllerParameterType.Bool);
        controller.AddParameter(new AnimatorControllerParameter { name = "GaitRate", type = AnimatorControllerParameterType.Float, defaultFloat = 1f });

        controller.AddLayer("Base Layer");
        AnimatorStateMachine body = controller.layers[0].stateMachine;
        AnimatorState idle = AddState(body, "Idle", clips["Idle"], 0, 0);
        AnimatorState move = AddState(body, "Move", BuildMoveTree(controller, clips, blendSpeeds), 1, 0, true);
        AnimatorState carryIdle = AddState(body, "Carry Idle", clips["CarryIdle"], 0, 2);
        AnimatorState carryRun = AddState(body, "Carry Run", clips["CarryRun"], 2, 2, true);
        AnimatorState jump = AddState(body, "Running Jump", clips["Jump"], 3, 0, true);
        AnimatorState carryJump = AddState(body, "Carry Jump", clips["CarryJump"], 3, 2, true);
        AnimatorState putDown = AddState(body, "Put Down", clips["PutDown"], 0, 3);
        AnimatorState flashHit = AddState(body, "Flash Hit", clips["FlashHit"], 0, -2);
        AnimatorState stagger = AddState(body, "Stagger", clips["Stagger"], 1, -2, true);
        AnimatorState search = AddState(body, "Search", clips["Search"], 2, -2);
        body.defaultState = idle;

        // A flash cuts through everything, a jump through everything else.
        Any(body, flashHit, 0.13f, If("Blinded"), If("Reeling"));
        Any(body, stagger, 0.1f, If("Blinded"), Not("Reeling")); // the recoil ends on the stumble's first pose
        // To itself as well: on a joined client the state can arrive together with the trigger, which would otherwise stay
        // armed and play the jump a second time on flat ground.
        Any(body, carryJump, 0.08f, If("Jump"), If("Carrying")).canTransitionToSelf = true;
        Any(body, jump, 0.06f, If("Jump"), Not("Carrying")).canTransitionToSelf = true;

        // He sets off in the moment of the stride that is closest to how he stands.
        float setOff = data["Patrol"].enter;
        float setOffLoaded = data["CarryRun"].enter;
        Go(idle, putDown, 0.15f, If("PuttingDown"));
        Go(idle, carryRun, 0.25f, If("Carrying"), Above(StartMoving)).offset = setOffLoaded;
        Go(idle, carryIdle, 0.2f, If("Carrying"));
        Go(idle, move, 0.25f, Above(StartMoving)).offset = setOff;
        Go(idle, search, 0.4f, If("Searching"), Below(StopMoving));

        Go(move, carryRun, 0.2f, If("Carrying"), Above(StartMoving));
        Go(move, carryIdle, 0.2f, If("Carrying"));
        Go(move, search, 0.4f, If("Searching"), Below(StopMoving));
        Go(move, idle, 0.3f, Below(StopMoving));

        Go(search, carryIdle, 0.2f, If("Carrying"));
        Go(search, move, 0.25f, Above(StartMoving)).offset = setOff;
        Go(search, idle, 0.4f, Not("Searching"));

        Go(carryIdle, putDown, 0.12f, If("PuttingDown"));
        Go(carryIdle, move, 0.25f, Not("Carrying"), Above(StartMoving)).offset = setOff;
        Go(carryIdle, idle, 0.25f, Not("Carrying"));
        Go(carryIdle, carryRun, 0.25f, Above(StartMoving)).offset = setOffLoaded;

        Go(carryRun, putDown, 0.15f, If("PuttingDown"));
        Go(carryRun, move, 0.2f, Not("Carrying"), Above(StartMoving));
        Go(carryRun, idle, 0.3f, Not("Carrying"));
        Go(carryRun, carryIdle, 0.25f, Below(StopMoving));

        Go(putDown, move, 0.3f, Not("PuttingDown"), Above(StartMoving)).offset = setOff;
        Go(putDown, idle, 0.3f, Not("PuttingDown"));

        Go(flashHit, idle, 0.3f, Not("Blinded"));
        Go(stagger, move, 0.35f, Not("Blinded"), Above(StartMoving)).offset = setOff;
        Go(stagger, idle, 0.45f, Not("Blinded"));

        AfterClip(jump, move, 0.07f, data.jumpLandsInMove, data["Chase"].seconds);
        AfterClip(carryJump, carryRun, 0.08f, data.jumpLandsInCarryRun, data["CarryRun"].seconds, If("Carrying"));
        AfterClip(carryJump, move, 0.12f, data.jumpLandsInMove, data["Chase"].seconds, Not("Carrying"));

        // Upper body only, so the legs keep running under the lunge.
        var reachMachine = new AnimatorStateMachine { name = "Grab Reach", hideFlags = HideFlags.HideInHierarchy };
        AssetDatabase.AddObjectToAsset(reachMachine, controller);
        controller.AddLayer(new AnimatorControllerLayer
        {
            name = "Grab Reach",
            stateMachine = reachMachine,
            avatarMask = upperBody,
            // Weighted in by JailorCarryArmLayer only while he reaches: left on, the empty state would hold his arms still.
            defaultWeight = 0f,
            blendingMode = AnimatorLayerBlendingMode.Override,
        });
        AnimatorState empty = reachMachine.AddState("Empty", new Vector3(260f, 0f));
        AnimatorState grab = reachMachine.AddState("Grab", new Vector3(520f, 0f));
        empty.writeDefaultValues = grab.writeDefaultValues = false;
        grab.motion = clips["Grab"];
        reachMachine.defaultState = empty;
        AnimatorStateTransition lunge = Any(reachMachine, grab, 0.08f, If("Grab"));
        lunge.canTransitionToSelf = true;
        Go(grab, empty, 0.08f, If("Blinded"));
        Go(grab, empty, 0.18f, If("Carrying"));
        AfterClip(grab, empty, 0.12f, 0f, 1f);

        EditorUtility.SetDirty(controller);
        return controller;
    }

    /// <summary>
    /// Patrol and chase in one state: both hold the same two strides, so Unity keeps the feet in step while it fades
    /// from one to the other. Two states would start every run on the same foot, whichever one he stands on.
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
        var ai = new SerializedObject(AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath).GetComponent<JailorAI>());
        float runSpeed = ai.FindProperty("runSpeed").floatValue;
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
        // A sighting or a flash must not wait for a half-second blend into Search to finish.
        transition.interruptionSource = TransitionInterruptionSource.Destination;
        foreach (Condition condition in when)
            transition.AddCondition(condition.Mode, condition.Threshold, condition.Parameter);
        return transition;
    }

    /// <summary>Leaves when the clip ends, meeting the next clip at the phase its last frame was made for.</summary>
    static void AfterClip(AnimatorState from, AnimatorState to, float seconds, float landsAtPhase, float nextSeconds, params Condition[] when)
    {
        AnimatorStateTransition transition = Go(from, to, seconds, when);
        float length = ((AnimationClip)from.motion).length;
        transition.hasExitTime = true;
        transition.exitTime = Mathf.Clamp01(1f - seconds / length);
        if (landsAtPhase > 0f)
            transition.offset = Mathf.Repeat(landsAtPhase - seconds / nextSeconds, 1f);
    }

    // ---------------------------------------------------------------- prefab
    static void SetPhases(SerializedObject ai, string property, float[] phases)
    {
        SerializedProperty list = ai.FindProperty(property);
        list.arraySize = phases.Length;
        for (int i = 0; i < phases.Length; i++)
            list.GetArrayElementAtIndex(i).floatValue = phases[i];
    }

    static string UpdatePrefab(string prefabPath, Material[] materials, AnimatorController controller, ClipData data, Vector2 blendSpeeds)
    {
        var model = AssetDatabase.LoadAssetAtPath<GameObject>(ModelPath);
        GameObject root = PrefabUtility.LoadPrefabContents(prefabPath);
        try
        {
            var ai = root.GetComponent<JailorAI>();
            var serializedAi = new SerializedObject(ai);
            var carryAttach = (Transform)serializedAi.FindProperty("carryAttach").objectReferenceValue;
            if (carryAttach == null)
                throw new InvalidOperationException("JailorAI.carryAttach is not set on the prefab.");
            carryAttach.SetParent(root.transform, false);

            foreach (Transform child in root.transform.Cast<Transform>().ToArray())
                if (child != carryAttach && child.GetComponent<AudioSource>() == null)
                    UnityEngine.Object.DestroyImmediate(child.gameObject);

            GameObject copy = UnityEngine.Object.Instantiate(model);
            Transform hips = FindBone(copy.transform, BonePrefix + "Hips");
            var skin = copy.GetComponentInChildren<SkinnedMeshRenderer>(true);
            Transform rig = hips.parent;
            if (rig.name != RigObject || rig.parent != copy.transform)
                throw new InvalidOperationException("Expected " + RigObject + " between the model and the hips, found " + rig.name + ".");
            skin.transform.SetParent(rig, true); // a sibling of the rig in the file
            rig.SetParent(root.transform, false);
            rig.SetSiblingIndex(0);
            skin.gameObject.name = "Jailor_Mesh";
            UnityEngine.Object.DestroyImmediate(copy);

            // The carry point is a bone of the new rig; the prefab keeps its own object there because the AI points at it.
            Transform carryBone = FindBone(hips, "CarryAttach");
            carryAttach.SetParent(carryBone.parent, false);
            carryAttach.SetLocalPositionAndRotation(carryBone.localPosition, carryBone.localRotation);
            carryAttach.localScale = Vector3.one;
            Transform[] skinBones = skin.bones;
            for (int i = 0; i < skinBones.Length; i++)
                if (skinBones[i] == carryBone)
                    skinBones[i] = carryAttach;
            skin.bones = skinBones;
            UnityEngine.Object.DestroyImmediate(carryBone.gameObject);

            skin.sharedMaterials = OrderedMaterials(model, materials);
            skin.rootBone = hips;
            // Arms ahead, robe behind, jump: everything the clips and the cloth reach, so he never vanishes at the screen edge.
            skin.localBounds = new Bounds(Vector3.zero, Vector3.one * 2.3f);
            skin.updateWhenOffscreen = false;
            skin.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On;
            skin.receiveShadows = true;

            root.GetComponent<Animator>().runtimeAnimatorController = controller;
            var cloth = root.GetComponent<JailorClothMotion>();
            if (cloth == null)
                cloth = root.AddComponent<JailorClothMotion>();
            if (root.GetComponent<JailorSoleLift>() == null)
                root.AddComponent<JailorSoleLift>();
            if (root.GetComponent<JailorFootPlant>() == null)
                root.AddComponent<JailorFootPlant>();
            if (root.GetComponent<JailorBodyWeight>() == null)
                root.AddComponent<JailorBodyWeight>();
            var serializedCloth = new SerializedObject(cloth);
            serializedCloth.FindProperty("visibilityRenderer").objectReferenceValue = skin;
            serializedCloth.ApplyModifiedPropertiesWithoutUndo();

            // The prisoner hangs by the back of the collar, straight below the fist.
            serializedAi.FindProperty("carriedPlayerLocalPositionOffset").vector3Value = Vector3.zero;
            serializedAi.FindProperty("playerRootToCarryAlignPointLocal").vector3Value = new Vector3(0f, 1.5f, -0.1f);
            // He flies all the way: the clip's feet meet the floor when the arc ends.
            serializedAi.FindProperty("offMeshJumpLandingSnapDistance").floatValue = 0.05f;
            serializedAi.FindProperty("offMeshJumpLandingSnapSpanFraction").floatValue = 0f;
            serializedAi.FindProperty("jumpClipLandingSeconds").floatValue = data.jumpLandingSeconds;
            // His feet stay on the floor and are heard when they come down.
            serializedAi.FindProperty("moveBlendSpeeds").vector2Value = blendSpeeds;
            serializedAi.FindProperty("moveClipSeconds").vector2Value = new Vector2(data["Patrol"].seconds, data["Chase"].seconds);
            serializedAi.FindProperty("walkClipSpeed").floatValue = data["Patrol"].speed;
            serializedAi.FindProperty("runClipSpeed").floatValue = data["Chase"].speed;
            serializedAi.FindProperty("carryClipSpeed").floatValue = data["CarryRun"].speed;
            serializedAi.FindProperty("carryClipSeconds").floatValue = data["CarryRun"].seconds;
            serializedAi.FindProperty("moveTakeOffPhases").vector2Value = new Vector2(data.takeOffInMove[0], data.takeOffInMove[1]);
            serializedAi.FindProperty("carryRunTakeOffPhases").vector2Value = new Vector2(data.takeOffInCarryRun[0], data.takeOffInCarryRun[1]);
            serializedAi.FindProperty("staggerClipSpeed").floatValue = data["Stagger"].speed;
            serializedAi.FindProperty("animatorSpeedLerp").floatValue = 8f; // walk and run hold the hips differently: at 12 they jump when he brakes
            SetPhases(serializedAi, "walkStepPhases", data["Patrol"].steps);
            SetPhases(serializedAi, "runStepPhases", data["Chase"].steps);
            SetPhases(serializedAi, "carryRunStepPhases", data["CarryRun"].steps);
            SetPhases(serializedAi, "staggerStepPhases", data["Stagger"].steps);
            serializedAi.ApplyModifiedPropertiesWithoutUndo();
            var arms = new SerializedObject(root.GetComponent<JailorCarryArmLayer>());
            arms.FindProperty("grabBlendSpeed").floatValue = 4.5f;
            arms.ApplyModifiedPropertiesWithoutUndo();

            PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
            return "Prefab: " + skin.sharedMesh.vertexCount + " vertices, " + skin.bones.Length + " bones.";
        }
        finally
        {
            PrefabUtility.UnloadPrefabContents(root);
        }
    }

    static Material[] OrderedMaterials(GameObject model, Material[] materials)
    {
        Material[] inModel = model.GetComponentInChildren<SkinnedMeshRenderer>(true).sharedMaterials;
        return inModel.Select(m => materials.FirstOrDefault(x => x.name == m.name) ?? throw new InvalidOperationException("Unknown material " + m.name)).ToArray();
    }
}
