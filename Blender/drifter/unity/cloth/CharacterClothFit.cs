using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Keeps a character's clothes on his body: sets the Fit_* correction shapes of his meshes from the way his bones are
/// turned, by the rules in drive.json (Blender/drifter/drive.py is the same rule in Python and explains it).
/// <para>Every shape listens to one bone. The bone's direction in the T-pose (<c>rest</c>) is turned with the bone and
/// seen from another bone (<c>frame</c>); how far it points along <c>key</c> decides the weight: 0 at <c>off</c>, 1 at
/// <c>on</c>, straight between.</para>
/// <para>Works from the bones alone, so animation, IK, grips and ragdoll are all covered, every peer does it for itself
/// and nothing is sent. Runs after everything that still turns a limb (HeldItemHandSocketFollow, 700) and before the
/// mirrors draw him (PlanarMirror, 1000).</para>
/// </summary>
[DefaultExecutionOrder(900)]
[DisallowMultipleComponent]
public sealed class CharacterClothFit : MonoBehaviour
{
    /// <summary>Weights (0..100) closer than this to what is already set are not set again.</summary>
    const float SameWeight = 0.01f;

    [Tooltip("drive.json, exported together with the model.")]
    [SerializeField] TextAsset rules;

    [Serializable]
    class RuleFile
    {
        public Rule[] shapes;
    }

    [Serializable]
    class Rule
    {
        public string name, bone, frame;
        public float[] rest, key;
        public float off, on;
    }

    struct Shape
    {
        public int bone, frame;    // places in _bones
        public Vector3 restInBone; // in the bone's own axes
        public Vector3 keyInFrame; // in the frame bone's own axes
        public float off, perUnit; // perUnit: weight 0..100 for each unit past off
        public float shown;
    }

    struct Target
    {
        public SkinnedMeshRenderer renderer;
        public int[] index; // blend shape of each entry of _shapes, -1 where this mesh does not have it
    }

    Transform[] _bones = Array.Empty<Transform>();
    Quaternion[] _turned = Array.Empty<Quaternion>();
    Shape[] _shapes = Array.Empty<Shape>();
    Target[] _targets = Array.Empty<Target>();

    void Awake()
    {
        string missing = Build();
        if (missing != null)
            Debug.LogWarning($"[CharacterClothFit] '{name}': {missing}. His clothes will cut into him when he moves.", this);
        if (_shapes.Length == 0)
            enabled = false;
    }

    void LateUpdate()
    {
        // Also while nobody sees him: Renderer.isVisible speaks of the last frame, so the first frame of a teammate coming
        // into view would show him in the clothes of an older pose. Players are animated and skinned out of view anyway.
        for (int i = 0; i < _bones.Length; i++)
            _turned[i] = _bones[i].rotation;

        for (int i = 0; i < _shapes.Length; i++)
        {
            ref Shape shape = ref _shapes[i];
            float along = Vector3.Dot(_turned[shape.bone] * shape.restInBone, _turned[shape.frame] * shape.keyInFrame);
            float weight = Mathf.Clamp((along - shape.off) * shape.perUnit, 0f, 100f);
            // The ends are set exactly: a shape at 0 costs the skinning nothing, one at 0.005 the full price.
            bool atEnd = weight <= 0f || weight >= 100f;
            if (atEnd ? weight == shape.shown : Mathf.Abs(weight - shape.shown) < SameWeight)
                continue;
            shape.shown = weight;
            // The same weight on every mesh that has the shape, or the sleeve parts from the jacket at the seam.
            for (int t = 0; t < _targets.Length; t++)
            {
                int index = _targets[t].index[i];
                if (index >= 0)
                    _targets[t].renderer.SetBlendShapeWeight(index, weight);
            }
        }
    }

    // ------------------------------------------------------------------ set-up
    // Nothing to do for the renderers' bounds: the box Unity keeps for every bone already includes how far each shape reaches.

    /// <summary>Reads the rules and finds meshes and bones. Returns what is missing, null if nothing is.</summary>
    string Build()
    {
        RuleFile file = rules != null ? JsonUtility.FromJson<RuleFile>(rules.text) : null;
        if (file == null || file.shapes == null || file.shapes.Length == 0)
            return "no rules (drive.json)";

        var targets = new List<Target>();
        foreach (SkinnedMeshRenderer renderer in GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            Mesh mesh = renderer.sharedMesh;
            if (mesh == null || mesh.blendShapeCount == 0)
                continue;
            var index = new int[file.shapes.Length];
            bool any = false;
            for (int i = 0; i < index.Length; i++)
            {
                index[i] = mesh.GetBlendShapeIndex(file.shapes[i].name);
                any |= index[i] >= 0;
            }
            if (any)
                targets.Add(new Target { renderer = renderer, index = index });
        }
        if (targets.Count == 0)
            return "no mesh has the Fit_ shapes (import setting Blend Shapes)";
        _targets = targets.ToArray();

        // The rest pose comes from the meshes' bind poses, not from where the bones stand now: that is right in any pose.
        // A bind pose turns directions of the model into directions of the bone.
        var names = new List<string>();
        var bones = new List<Transform>();
        var binds = new List<Matrix4x4>();
        foreach (Target target in _targets)
        {
            Transform[] meshBones = target.renderer.bones;
            Matrix4x4[] meshBinds = target.renderer.sharedMesh.bindposes;
            for (int i = 0; i < meshBones.Length && i < meshBinds.Length; i++)
            {
                if (meshBones[i] == null || bones.Contains(meshBones[i]))
                    continue;
                string boneName = meshBones[i].name;
                names.Add(boneName.Substring(boneName.LastIndexOf(':') + 1)); // "mixamorig:Hips"
                bones.Add(meshBones[i]);
                binds.Add(meshBinds[i]);
            }
        }

        var used = new List<int>();
        var shapes = new Shape[file.shapes.Length];
        string missing = null;
        for (int i = 0; i < shapes.Length; i++)
        {
            Rule rule = file.shapes[i];
            int bone = names.IndexOf(rule.bone), frame = names.IndexOf(rule.frame);
            bool onMesh = false;
            foreach (Target target in _targets)
                onMesh |= target.index[i] >= 0;
            if (bone < 0 || frame < 0 || !onMesh || rule.on == rule.off)
            {
                missing = missing ?? $"shape '{rule.name}' or its bones '{rule.bone}' and '{rule.frame}' not found";
                continue; // perUnit stays 0, and with it the weight
            }
            shapes[i] = new Shape
            {
                bone = PlaceOf(bone, used),
                frame = PlaceOf(frame, used),
                restInBone = IntoBone(binds[bone], rule.rest),
                keyInFrame = IntoBone(binds[frame], rule.key),
                off = rule.off,
                perUnit = 100f / (rule.on - rule.off),
            };
        }
        if (used.Count == 0)
            return missing;

        _shapes = shapes;
        _bones = new Transform[used.Count];
        _turned = new Quaternion[used.Count];
        for (int i = 0; i < used.Count; i++)
            _bones[i] = bones[used[i]];
        // Whatever weights the prefab was saved with, the first frame sets them all.
        for (int i = 0; i < _shapes.Length; i++)
            _shapes[i].shown = -1f;
        return missing;
    }

    static int PlaceOf(int bone, List<int> used)
    {
        int place = used.IndexOf(bone);
        if (place < 0)
        {
            place = used.Count;
            used.Add(bone);
        }
        return place;
    }

    /// <summary>A direction of the rule file (x his left, y behind him, z up) in the axes of a bone, its length kept.</summary>
    static Vector3 IntoBone(Matrix4x4 bind, float[] v)
    {
        var inModel = new Vector3(-v[0], v[2], -v[1]);
        return bind.MultiplyVector(inModel).normalized * inModel.magnitude;
    }
}
