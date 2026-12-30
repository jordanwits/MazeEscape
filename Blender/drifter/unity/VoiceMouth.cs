using System;
using UnityEngine;

/// <summary>
/// Moves the mouth of a character who has the five mouth shapes (Mouth_Open, _Wide, _Round, _Press, _Teeth) while
/// their player talks in voice chat. <see cref="NetworkPlayerVoice"/> looks for it on the avatar and calls
/// <see cref="Follow"/> every frame; characters without it stay as they are.
/// <para>It reads the voice out of the playback ring, ahead of the play head, so the lips move with what is heard:
/// lost, late and doubled frames are already sorted out there. Nothing is sent over the network.</para>
/// </summary>
[DisallowMultipleComponent]
public sealed class VoiceMouth : MonoBehaviour
{
    const int Block = VoiceMouthShapes.BlockSamples;
    /// <summary>Real mouths are a touch ahead of the sound. As far as the jitter buffer allows it.</summary>
    const int LeadSamples = VoiceMouthShapes.SampleRate * 35 / 1000;
    /// <summary>A block this close to the play head that is still not there will not be heard: silence.</summary>
    const int GuardSamples = VoiceMouthShapes.SampleRate * 40 / 1000;
    /// <summary>After this much silence the mouth is shut and nothing is computed until the next word.</summary>
    const int IdleBlocks = 40;
    /// <summary>The window of a block is centred this far into it.</summary>
    const float BlockCentre = .2f;

    static readonly string[] ShapeNames = { "Mouth_Open", "Mouth_Wide", "Mouth_Round", "Mouth_Press", "Mouth_Teeth" };

    [Tooltip("The mesh with the mouth shapes. Empty: the first one below this object that has them.")]
    [SerializeField] SkinnedMeshRenderer face;
    [Tooltip("1 = as spoken. More exaggerates, less mumbles.")]
    [SerializeField, Range(0f, 1.5f)] float strength = 1f;

    readonly int[] _shapeIndex = new int[VoiceMouthShapes.ShapeCount];
    readonly float[] _block = new float[Block];
    readonly float[] _incoming = new float[Block];
    readonly float[] _older = new float[VoiceMouthShapes.ShapeCount];
    readonly float[] _newer = new float[VoiceMouthShapes.ShapeCount];
    readonly float[] _shown = new float[VoiceMouthShapes.ShapeCount];
    VoiceMouthShapes _shapes;
    /// <summary>The next block of the playback ring to listen to; its weights belong to the block five before it.</summary>
    long _next;
    int _silent;
    bool _awake;
    bool _shut = true;

    void Awake()
    {
        if (face == null)
        {
            foreach (SkinnedMeshRenderer mesh in GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                if (mesh.sharedMesh != null && mesh.sharedMesh.GetBlendShapeIndex(ShapeNames[0]) >= 0)
                {
                    face = mesh;
                    break;
                }
            }
        }
        if (face == null || face.sharedMesh == null)
        {
            enabled = false;
            return;
        }
        for (int i = 0; i < ShapeNames.Length; i++)
            _shapeIndex[i] = face.sharedMesh.GetBlendShapeIndex(ShapeNames[i]);
        _shapes = new VoiceMouthShapes();
    }

    void OnDisable() => Shut();

    /// <summary>Every frame, after the voice's own Tick. <paramref name="mute"/>: this body does not speak (dead).</summary>
    public void Follow(VoicePlaybackStream voice, bool mute)
    {
        if (_shapes == null || !isActiveAndEnabled)
            return;
        if (voice == null || mute || !face.isVisible)
        {
            Shut();
            return;
        }

        long played = voice.PlayedSamples;
        if (!_awake)
        {
            if (!voice.HasQueuedAudio)
                return;
            // The first word: start listening where the play head is, with a mouth that was shut.
            _shapes.Reset();
            Array.Clear(_older, 0, _older.Length);
            Array.Clear(_newer, 0, _newer.Length);
            Array.Clear(_block, 0, Block);
            _next = played / Block;
            _silent = 0;
            _awake = true;
        }
        else if (played / Block - _next > VoiceMouthShapes.LookAheadBlocks * 4)
        {
            // A hitch: do not work through what nobody saw.
            _next = played / Block;
        }

        // The moment to show, in blocks. Weights are ready for block _next - 1 - LookAhead.
        float moment = (played + LeadSamples) / (float)Block - BlockCentre;
        while (_next - 1 - VoiceMouthShapes.LookAheadBlocks < moment)
        {
            bool written = voice.TryCopyBlock(_next, _incoming);
            if (!written && _next * Block >= played + GuardSamples)
                break; // may still arrive
            bool heard = written && !IsEmpty(_incoming);
            _silent = heard ? 0 : _silent + 1;
            // A lost frame is a 20 ms hole, which would look like lips closing: up to two of them pass for more of the same.
            if (heard)
                Array.Copy(_incoming, _block, Block);
            else if (_silent > 2)
                Array.Clear(_block, 0, Block);
            Array.Copy(_newer, _older, _newer.Length);
            _shapes.Push(_block);
            Array.Copy(_shapes.Weights, _newer, _newer.Length);
            _next++;
            if (_silent > IdleBlocks)
            {
                Shut();
                return;
            }
        }

        // _newer belongs to the newest block that is ready, _older to the one before; the moment lies between them, or past
        // them while the buffer is too short.
        float t = Mathf.Clamp01(moment - (_next - 1 - VoiceMouthShapes.LookAheadBlocks) + 1f);
        float follow = 1f - Mathf.Exp(-Time.deltaTime / .012f);
        for (int i = 0; i < _shown.Length; i++)
        {
            _shown[i] = Mathf.Lerp(_shown[i], Mathf.Lerp(_older[i], _newer[i], t), follow);
            Show(i, _shown[i]);
        }
        _shut = false;
    }

    static bool IsEmpty(float[] block)
    {
        for (int i = 0; i < block.Length; i++)
        {
            if (block[i] != 0f)
                return false;
        }
        return true;
    }

    void Shut()
    {
        _awake = false;
        if (_shut || face == null)
            return;
        for (int i = 0; i < _shown.Length; i++)
        {
            _shown[i] = 0f;
            Show(i, 0f);
        }
        _shut = true;
    }

    void Show(int shape, float weight)
    {
        if (_shapeIndex[shape] >= 0)
            face.SetBlendShapeWeight(_shapeIndex[shape], Mathf.Clamp01(weight * strength) * 100f);
    }
}
