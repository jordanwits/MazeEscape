using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Secondary motion of everything that hangs on the Jailor. Runs after the Animator, on every peer for itself; purely
/// visual, nothing is replicated and nothing in the game reads it.
/// <para><b>Robe and loincloth</b> are already in the clips, baked from a real cloth simulation against his moving legs
/// (Blender/jailor/robesim.py). Those clips assume that he walks straight on at a steady speed. What they cannot know is
/// how the game moves him: turning, starting, stopping, falling. Only that is added here, as a soft lag on top.</para>
/// <para><b>Strands, hood tip, broken chain ends and the chest ring</b> are not in the clips: they are short chains of
/// points that hang from a body bone (bones Name_1, Name_2, … Name_end).</para>
/// </summary>
[DefaultExecutionOrder(200)]
[DisallowMultipleComponent]
public class JailorClothMotion : MonoBehaviour
{
    [Serializable]
    class HangingChain
    {
        [Tooltip("Chains whose bone names start with this.")]
        public string chainPrefix;
        [Tooltip("Drag against still air, 1/s.")]
        public float airDrag = 0.35f;
        [Tooltip("Damping against the bone it hangs on, 1/s. Higher = heavier, calmer.")]
        public float damping = 4f;
        [Tooltip("How strongly it returns to its modelled shape per step, at the top and at the tip.")]
        public Vector2 shapePull = new Vector2(0.05f, 0.012f);
        [Tooltip("Distance kept from the floor, metres.")]
        public float thickness = 0.02f;
    }

    [Header("Robe and loincloth: lag behind the clip")]
    [SerializeField] string[] clothPrefixes = { "Robe", "Loin" };
    [Tooltip("Swings per second at the waist and at the hem. Higher = stiffer.")]
    [SerializeField] Vector2 swingFrequency = new Vector2(2.4f, 1.15f);
    [Tooltip("1 = comes to rest without swinging past.")]
    [SerializeField, Range(0.1f, 1.5f)] float swingDamping = 0.55f;
    [Tooltip("Farthest the hem may lag, metres.")]
    [SerializeField, Min(0f)] float maxLag = 0.38f;
    [Tooltip("Farthest the hem may be pressed inwards, where his legs are, metres.")]
    [SerializeField, Min(0f)] float maxInwardLag = 0.04f;
    [Tooltip("Smooths the jitter of network and navigation movement, seconds.")]
    [SerializeField, Min(0f)] float movementSmoothing = 0.05f;

    [Header("Strands and chains")]
    [SerializeField] HangingChain[] hangingChains =
    {
        new HangingChain { chainPrefix = "Strand", airDrag = 0.35f, damping = 4f, shapePull = new Vector2(0.05f, 0.012f), thickness = 0.015f },
        new HangingChain { chainPrefix = "HoodTip", airDrag = 0.3f, damping = 56f, shapePull = new Vector2(0.28f, 0.18f), thickness = 0.02f },
        new HangingChain { chainPrefix = "Chain", airDrag = 0.1f, damping = 4.5f, shapePull = new Vector2(0.02f, 0.02f), thickness = 0.02f },
    };

    [Header("Simulation")]
    [SerializeField] Renderer visibilityRenderer;
    [SerializeField, Min(30f)] float stepsPerSecond = 90f;
    [Tooltip("Steps a slow frame may catch up on; beyond this everything simply moves slower.")]
    [SerializeField, Range(1, 10)] int maxStepsPerFrame = 6;
    [SerializeField] float maxPointSpeed = 14f;
    [Tooltip("If he jumps farther than this in one frame (teleport, network snap) everything is put back at rest instead of being whipped across the room.")]
    [SerializeField] float resetDistance = 1.5f;

    struct ClothBone
    {
        public Transform bone;
        public bool isTop;         // the first of its column; every other one hangs on the bone before it in the list
        public float tipDepth;     // 0 at the waist, 1 at the hem
        public Vector3 tipInBone;  // end of the bone in its own space
        public Vector3 outward;    // away from his middle, in root space
        public float stiffness, drag;
        public Vector3 lag;        // of the end of the bone, world
        public Vector3 shownLag;   // the same, kept out of his legs and within reach
        public Vector3 velocity;   // of the end of the bone, without what the clip does
        public Vector3 clipHead, clipTip; // where the clip puts the two ends this frame
        public Quaternion clipRotation;
        public Vector3 clipLocalPosition, shownLocalPosition; // against its parent: from the clip, and as left behind last frame
        public Quaternion clipLocalRotation, shownLocalRotation;
        public bool shown;
    }

    struct Point
    {
        public Transform root;
        public Vector3 restInRoot;
        public Quaternion restRotationInRoot;
        public Transform bone; // null for the tip
        public int up;         // -1 for the first point of a chain, which is fixed to the body
        public float restLength;
        public float airDrag, damping, pull, thickness;
    }

    ClothBone[] _cloth = Array.Empty<ClothBone>();
    Point[] _points = Array.Empty<Point>();
    Vector3[] _position, _velocity, _aim, _lastAim;
    Vector3 _lastRootPosition;
    Quaternion _lastRootRotation;
    Vector3 _smoothVelocity, _smoothSpin;
    float _restScale = 1f;
    float _lastFloor;
    bool _needsReset = true;

    void Awake()
    {
        Build();
    }

    void OnEnable()
    {
        _needsReset = true;
    }

    // ------------------------------------------------------------------ set-up, from the modelled pose

    void Build()
    {
        var bones = new Dictionary<string, Transform>();
        foreach (Transform t in GetComponentsInChildren<Transform>(true))
            bones[t.name] = t;

        _restScale = Mathf.Max(1e-4f, transform.lossyScale.y);
        var cloth = new List<ClothBone>();
        var points = new List<Point>();
        foreach (KeyValuePair<string, Transform> entry in bones)
        {
            if (!entry.Key.EndsWith("_1", StringComparison.Ordinal) || entry.Value.parent == null)
                continue;
            string chain = entry.Key.Substring(0, entry.Key.Length - 2);
            if (!bones.TryGetValue(chain + "_end", out Transform end))
                continue;

            var row = new List<Transform>();
            while (bones.TryGetValue(chain + "_" + (row.Count + 1), out Transform next))
                row.Add(next);

            if (StartsWithAny(chain, clothPrefixes))
                AddCloth(cloth, row, end);
            else if (FindChain(chain) is HangingChain kind)
                AddChain(points, row, end, kind);
        }

        _cloth = cloth.ToArray();
        _points = points.ToArray();
        _position = new Vector3[_points.Length];
        _velocity = new Vector3[_points.Length];
        _aim = new Vector3[_points.Length];
        _lastAim = new Vector3[_points.Length];
        if (visibilityRenderer == null)
            visibilityRenderer = GetComponentInChildren<SkinnedMeshRenderer>(true);
        _needsReset = true;
    }

    static bool StartsWithAny(string value, string[] prefixes)
    {
        for (int i = 0; i < prefixes.Length; i++)
            if (!string.IsNullOrEmpty(prefixes[i]) && value.StartsWith(prefixes[i], StringComparison.Ordinal))
                return true;
        return false;
    }

    HangingChain FindChain(string chain)
    {
        for (int i = 0; i < hangingChains.Length; i++)
            if (!string.IsNullOrEmpty(hangingChains[i].chainPrefix) && chain.StartsWith(hangingChains[i].chainPrefix, StringComparison.Ordinal))
                return hangingChains[i];
        return null;
    }

    void AddCloth(List<ClothBone> cloth, List<Transform> row, Transform end)
    {
        int count = row.Count;
        for (int i = 0; i < count; i++)
        {
            Transform tip = i + 1 < count ? row[i + 1] : end;
            float depth = (i + 1f) / count;
            float omega = 2f * Mathf.PI * Mathf.Lerp(swingFrequency.x, swingFrequency.y, depth);
            Vector3 outward = transform.InverseTransformPoint(tip.position);
            outward.y = 0f;
            cloth.Add(new ClothBone
            {
                bone = row[i],
                isTop = i == 0,
                tipDepth = depth,
                tipInBone = row[i].InverseTransformPoint(tip.position),
                outward = outward.sqrMagnitude > 1e-8f ? outward.normalized : Vector3.zero,
                stiffness = omega * omega,
                drag = 2f * swingDamping * omega,
            });
        }
    }

    static void AddChain(List<Point> points, List<Transform> row, Transform end, HangingChain kind)
    {
        Transform root = row[0].parent;
        int count = row.Count;
        for (int i = 0; i <= count; i++)
        {
            Transform t = i < count ? row[i] : end;
            points.Add(new Point
            {
                root = root,
                restInRoot = root.InverseTransformPoint(t.position),
                restRotationInRoot = Quaternion.Inverse(root.rotation) * t.rotation,
                bone = i < count ? t : null,
                up = i == 0 ? -1 : points.Count - 1,
                restLength = i == 0 ? 0f : Vector3.Distance(t.position, row[i - 1].position),
                airDrag = kind.airDrag,
                damping = kind.damping,
                pull = i == 0 ? 1f : Mathf.Lerp(kind.shapePull.x, kind.shapePull.y, count > 1 ? (i - 1f) / (count - 1f) : 0f),
                thickness = kind.thickness,
            });
        }
    }

    // ------------------------------------------------------------------ every frame

    void LateUpdate()
    {
        if (_points.Length == 0 && _cloth.Length == 0)
            return;
        if (visibilityRenderer != null && !visibilityRenderer.isVisible)
        {
            _needsReset = true; // nobody saw where it was; start from rest when he comes back into view
            return;
        }

        float dt = Time.deltaTime;
        if (dt <= 0f)
            return;

        // The chain bones keep last frame's pose, which hung on last frame's body: everything below starts from the body.
        for (int i = 0; i < _points.Length; i++)
            _aim[i] = _points[i].root.TransformPoint(_points[i].restInRoot);

        float floor = transform.position.y;
        if (_needsReset || (transform.position - _lastRootPosition).sqrMagnitude > resetDistance * resetDistance)
            ResetToRest(floor);

        float scale = transform.lossyScale.y / _restScale;
        int steps = Mathf.Clamp(Mathf.CeilToInt(dt * stepsPerSecond), 1, maxStepsPerFrame);
        float step = Mathf.Min(dt, maxStepsPerFrame / stepsPerSecond) / steps;

        SwingCloth(dt, steps, step, scale);
        for (int s = 0; s < steps; s++)
            StepChains((s + 1f) / steps, dt, step, scale, floor);
        ApplyChains();

        Array.Copy(_aim, _lastAim, _aim.Length);
        _lastFloor = floor;
        _lastRootPosition = transform.position;
        _lastRootRotation = transform.rotation;
    }

    void ResetToRest(float floor)
    {
        for (int i = 0; i < _cloth.Length; i++)
        {
            _cloth[i].lag = Vector3.zero;
            _cloth[i].velocity = Vector3.zero;
        }
        _smoothVelocity = Vector3.zero;
        _smoothSpin = Vector3.zero;
        Array.Copy(_aim, _position, _aim.Length);
        Array.Clear(_velocity, 0, _velocity.Length);
        Array.Copy(_aim, _lastAim, _aim.Length);
        _lastFloor = floor;
        _lastRootPosition = transform.position;
        _lastRootRotation = transform.rotation;
        _needsReset = false;
    }

    /// <summary>The end of every bone is a weight on a damped spring around the place the clip gives it. It only feels
    /// the movement of the whole figure, because the clip already contains the movement of his legs.</summary>
    void SwingCloth(float dt, int steps, float step, float scale)
    {
        if (_cloth.Length == 0)
            return;

        Vector3 origin = transform.position;
        Quaternion rotation = transform.rotation;
        (rotation * Quaternion.Inverse(_lastRootRotation)).ToAngleAxis(out float angle, out Vector3 axis);
        if (angle > 180f)
            angle -= 360f;
        Vector3 spin = Mathf.Abs(angle) > 1e-4f && axis.sqrMagnitude > 0.5f ? axis * (angle * Mathf.Deg2Rad / dt) : Vector3.zero;
        float blend = movementSmoothing > 0f ? 1f - Mathf.Exp(-dt / movementSmoothing) : 1f;
        _smoothVelocity += ((origin - _lastRootPosition) / dt - _smoothVelocity) * blend;
        _smoothSpin += (spin - _smoothSpin) * blend;

        // What the Animator did not write this frame (culled, paused, or a channel that is constant in every clip) still
        // holds last frame's lag. Adding to that would pile up without end, so it goes back to what the clip gave it;
        // position and rotation each for itself. Exact comparison on purpose.
        for (int i = 0; i < _cloth.Length; i++)
        {
            ref ClothBone c = ref _cloth[i];
            c.bone.GetLocalPositionAndRotation(out Vector3 localPosition, out Quaternion localRotation);
            bool stalePosition = c.shown && localPosition.Equals(c.shownLocalPosition);
            bool staleRotation = c.shown && localRotation.Equals(c.shownLocalRotation);
            if (!stalePosition)
                c.clipLocalPosition = localPosition;
            if (!staleRotation)
                c.clipLocalRotation = localRotation;
            if (stalePosition || staleRotation)
                c.bone.SetLocalPositionAndRotation(c.clipLocalPosition, c.clipLocalRotation);
        }

        for (int i = 0; i < _cloth.Length; i++)
        {
            ref ClothBone c = ref _cloth[i];
            c.bone.GetPositionAndRotation(out c.clipHead, out c.clipRotation);
            c.clipTip = c.bone.TransformPoint(c.tipInBone);
            Vector3 carried = _smoothVelocity + Vector3.Cross(_smoothSpin, c.clipTip - origin);
            for (int s = 0; s < steps; s++)
            {
                c.velocity = (c.velocity + step * (c.drag * carried - c.stiffness * c.lag)) / (1f + step * c.drag);
                c.lag += step * (c.velocity - carried);
            }

            c.lag = Vector3.ClampMagnitude(c.lag, 2f * maxLag * c.tipDepth * scale);
            Vector3 outward = rotation * c.outward;
            float along = Vector3.Dot(c.lag, outward);
            float inwardLimit = maxInwardLag * c.tipDepth * scale;
            Vector3 kept = along < 0f ? c.lag + outward * (-along - SoftLimit(-along, inwardLimit)) : c.lag;
            c.shownLag = kept.normalized * SoftLimit(kept.magnitude, maxLag * c.tipDepth * scale);
        }

        // Turning a bone moves everything below it, so the clip's pose was read for all of them first.
        for (int i = 0; i < _cloth.Length; i++)
        {
            ref ClothBone c = ref _cloth[i];
            Vector3 headLag = c.isTop ? Vector3.zero : _cloth[i - 1].shownLag;
            Vector3 direction = c.clipTip - c.clipHead;
            Quaternion swing = Quaternion.FromToRotation(direction, direction + c.shownLag - headLag);
            c.bone.SetPositionAndRotation(c.clipHead + headLag, swing * c.clipRotation);
            c.bone.GetLocalPositionAndRotation(out c.shownLocalPosition, out c.shownLocalRotation);
            c.shown = true;
        }
    }

    /// <summary>Follows small values and never passes the limit.</summary>
    static float SoftLimit(float value, float limit)
    {
        return limit > 1e-6f ? limit * (float)Math.Tanh(value / limit) : 0f;
    }

    void StepChains(float t, float frame, float dt, float scale, float floor)
    {
        float ground = Mathf.LerpUnclamped(_lastFloor, floor, t);
        // The pull is given for a step of 1/stepsPerSecond. Steps get shorter at some frame rates, and a pull per step
        // is a stiffness of pull / step²: unscaled, everything would hang twice as stiff at 144 fps as at 90.
        float shorter = dt * stepsPerSecond;
        float pullScale = Mathf.Min(1f, shorter * shorter);
        for (int i = 0; i < _points.Length; i++)
        {
            ref Point p = ref _points[i];
            Vector3 aim = Vector3.LerpUnclamped(_lastAim[i], _aim[i], t);
            if (p.up < 0)
            {
                _position[i] = aim;
                continue;
            }

            Vector3 before = _position[i];
            Vector3 bodyVelocity = (_aim[i] - _lastAim[i]) / frame;
            Vector3 v = _velocity[i];
            v += dt * (Physics.gravity - p.airDrag * v - p.damping * (v - bodyVelocity));
            Vector3 q = before + v * dt;
            q += (aim - q) * (p.pull * pullScale);
            q.y = Mathf.Max(q.y, ground + p.thickness * scale);

            // The points of a chain follow each other in the list, so the one above is already in place.
            Vector3 d = q - _position[p.up];
            float length = d.magnitude;
            if (length > 1e-5f)
                q = _position[p.up] + d * (p.restLength * scale / length);
            _position[i] = q;
            _velocity[i] = Vector3.ClampMagnitude((q - before) / dt, maxPointSpeed);
        }
    }

    void ApplyChains()
    {
        for (int i = 0; i < _points.Length; i++)
        {
            ref Point p = ref _points[i];
            if (p.bone == null)
                continue;
            Vector3 restDirection = p.root.TransformPoint(_points[i + 1].restInRoot) - p.root.TransformPoint(p.restInRoot);
            Quaternion swing = Quaternion.FromToRotation(restDirection, _position[i + 1] - _position[i]);
            p.bone.SetPositionAndRotation(_position[i], swing * (p.root.rotation * p.restRotationInRoot));
        }
    }
}
