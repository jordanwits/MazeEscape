using System;

/// <summary>
/// Turns a voice into mouth shapes, one 20 ms piece at a time, the way the voice chat hands it over (16 kHz, mono,
/// 320 samples). Nothing here looks at words: loudness opens the jaw, the balance of the frequency bands tells "ah"
/// from "ee" from "oo", hiss shows the teeth, a sudden dip while somebody speaks closes the lips (b, p, m).
/// <para>Plain C#, no Unity types, no garbage after construction. Ported line by line from Blender/drifter/talk.py,
/// which made the approved talking film; Blender/drifter/unity/test compares the two on the same recordings.</para>
/// </summary>
public sealed class VoiceMouthShapes
{
    public const int SampleRate = 16000;
    public const int BlockSamples = 320;
    /// <summary>The weights describe the block pushed this many blocks ago: closing the lips in time needs a look ahead.</summary>
    public const int LookAheadBlocks = 5;

    public const int Open = 0, Wide = 1, Round = 2, Press = 3, Teeth = 4, ShapeCount = 5;

    const int Window = 512;
    const int Memory = 8;
    const int History = LookAheadBlocks + Memory + 1;
    const float BlockSeconds = BlockSamples / (float)SampleRate;

    // Frequency bands (Hz) whose loudness is compared.
    const int Full = 0, Low = 1, Up = 2, F1 = 3, F1B = 4, OpenBand = 5, Back = 6, Gap = 7, Front = 8, Deep = 9, High = 10, Sh = 11, S = 12, BandCount = 13;
    static readonly int[] BandFrom = { 90, 90, 520, 290, 520, 560, 700, 1200, 2100, 90, 2400, 1900, 4300 };
    static readonly int[] BandTo = { 3400, 520, 3400, 520, 800, 1150, 1900, 1900, 3100, 1500, 7700, 3700, 7700 };

    // Seconds each shape takes to come in and to let go.
    static readonly float[] RiseSeconds = { .030f, .040f, .045f, .016f, .022f };
    static readonly float[] FallSeconds = { .050f, .060f, .065f, .034f, .045f };

    /// <summary>The five weights, 0..1, for the block pushed <see cref="LookAheadBlocks"/> blocks ago.</summary>
    public readonly float[] Weights = new float[ShapeCount];

    readonly float[] _samples = new float[Window];
    readonly float[] _hann = new float[Window];
    readonly double[] _re = new double[Window];
    readonly double[] _im = new double[Window];
    readonly double[] _cos = new double[Window / 2];
    readonly double[] _sin = new double[Window / 2];
    /// <summary>The bands of the last blocks, oldest first; the last column is how loud this voice gets.</summary>
    readonly float[][] _past = new float[History][];
    readonly float[] _state = new float[ShapeCount];
    readonly float[] _target = new float[ShapeCount];
    float _peak;
    float _pressHold;

    public VoiceMouthShapes()
    {
        for (int i = 0; i < Window; i++)
            _hann[i] = (float)(.5 - .5 * Math.Cos(2 * Math.PI * i / Window));
        for (int i = 0; i < Window / 2; i++)
        {
            _cos[i] = Math.Cos(2 * Math.PI * i / Window);
            _sin[i] = -Math.Sin(2 * Math.PI * i / Window);
        }
        for (int i = 0; i < History; i++)
            _past[i] = new float[BandCount + 1];
        Reset();
    }

    /// <summary>Closed mouth, no memory of what was said.</summary>
    public void Reset()
    {
        _peak = -36f;
        _pressHold = 0f;
        Array.Clear(_samples, 0, Window);
        Array.Clear(_state, 0, ShapeCount);
        Array.Clear(Weights, 0, ShapeCount);
        foreach (float[] bands in _past)
        {
            for (int b = 0; b < BandCount; b++)
                bands[b] = -90f;
            bands[BandCount] = _peak;
        }
    }

    /// <summary>Takes the next 20 ms (samples in -1..1) and updates <see cref="Weights"/>.</summary>
    public void Push(float[] block, int offset = 0)
    {
        Array.Copy(_samples, BlockSamples, _samples, 0, Window - BlockSamples);
        Array.Copy(block, offset, _samples, Window - BlockSamples, BlockSamples);

        float[] now = _past[0];
        Array.Copy(_past, 1, _past, 0, History - 1);
        _past[History - 1] = now;
        MeasureBands(now);
        // How loud this voice gets: up at once, down 5 dB a second, so quiet and loud talkers open the mouth alike.
        _peak = Math.Max(Math.Max(_peak - 5f * BlockSeconds, now[Full]), -40f);
        now[BandCount] = _peak;

        float[] e = _past[Memory];
        float peak = float.MinValue, before = float.MinValue, after = float.MinValue, burstLevel = float.MinValue;
        for (int i = Memory; i < History; i++)
            peak = Math.Max(peak, _past[i][BandCount]);
        for (int i = Memory - 5; i < Memory; i++)
            before = Math.Max(before, _past[i][Full]);
        for (int i = Memory + 1; i < History; i++)
            after = Math.Max(after, _past[i][Full]);
        for (int i = Memory; i < Memory + 4; i++)
            burstLevel = Math.Max(burstLevel, _past[i][S]);
        float level = e[Full];

        float loud = Smooth((level - (peak - 25f)) / 22f);
        float hiss = Smooth((e[High] - e[Deep] + 4f) / 9f) * Smooth((e[High] - (peak - 32f)) / 10f);

        // "ah": the first resonance lies high; "ee": the second one lies above 2100 Hz; "oo"/"oh": neither.
        float d = e[OpenBand] - e[F1];
        float fr = e[Front] - e[Back];
        float ah = Smooth((d + 8f) / 18f);
        float wide = Smooth((fr + 9f) / 11f);
        float oo = Smooth((-4f - fr) / 7f) * Smooth((e[F1] - e[F1B] - 4f) / 6f);
        float oh = Smooth((e[OpenBand] - e[Gap] - 13f) / 8f) * (1f - Smooth((d - 4f) / 8f));
        float round = Math.Max(oo, oh) * (1f - wide);

        // A sudden hole in mid-word: b, p, m close the lips; t and k (a sharp burst follows) hardly do. And the hum of
        // an m at the beginning or the end of a word.
        float dip = Math.Min(before, after) - level;
        float burst = Smooth((burstLevel - (peak - 30f)) / 8f);
        float dull = Smooth((e[Low] - e[Up] - 4f) / 5f);
        float hole = Smooth((dip - 6.5f + 3f * dull) / 5f) * (1f - hiss) * Smooth((Math.Min(before, after) - (peak - 24f)) / 6f);
        float start = Smooth((after - level - 6f) / 5f) * dull * Smooth((level - (peak - 26f)) / 6f);
        float end = Smooth((before - level - 6f) / 5f) * dull * Smooth((level - (peak - 28f)) / 6f);
        float press = Math.Max(Math.Max(hole * (1f - .75f * burst), start), end) * (1f - hiss);
        _pressHold = press > .5f ? .06f : _pressHold - BlockSeconds;
        if (_pressHold > 0f)
            press = Math.Max(press, .9f);

        float voiced = (1f - Math.Max(press, hole)) * (1f - hiss);
        float sh = hiss * Smooth((e[Sh] - e[S] + 6f) / 7f);
        _target[Open] = (.80f * loud * (.36f + .64f * ah) * voiced + .06f * hiss) * (1f - .80f * round);
        _target[Wide] = .85f * wide * loud * voiced + .18f * (hiss - sh);
        _target[Round] = Math.Min(1.35f * round * loud * voiced + .85f * sh, 1f);
        _target[Press] = .95f * press;
        _target[Teeth] = .85f * hiss - .25f * sh;

        for (int k = 0; k < ShapeCount; k++)
        {
            float seconds = _target[k] > _state[k] ? RiseSeconds[k] : FallSeconds[k];
            _state[k] += (_target[k] - _state[k]) * (1f - (float)Math.Exp(-BlockSeconds / seconds));
        }

        // Pressed lips are shut: whatever else was going on fades out completely.
        float free = 1f - Smooth(_state[Press] / .75f);
        for (int k = 0; k < ShapeCount; k++)
            Weights[k] = k == Press ? _state[k] : _state[k] * free;
    }

    static float Smooth(float t)
    {
        t = Math.Min(Math.Max(t, 0f), 1f);
        return t * t * (3f - 2f * t);
    }

    void MeasureBands(float[] bands)
    {
        for (int i = 0; i < Window; i++)
        {
            _re[i] = _samples[i] * _hann[i];
            _im[i] = 0;
        }
        Transform();
        for (int b = 0; b < BandCount; b++)
        {
            double sum = 0;
            for (int i = 0; i <= Window / 2; i++)
            {
                double f = i * (double)SampleRate / Window;
                if (f >= BandFrom[b] && f < BandTo[b])
                    sum += _re[i] * _re[i] + _im[i] * _im[i];
            }
            bands[b] = (float)(10 * Math.Log10(sum / (Window * (double)Window * .375 / 2) + 1e-12));
        }
    }

    /// <summary>In-place radix-2 FFT of the window.</summary>
    void Transform()
    {
        for (int i = 1, j = 0; i < Window; i++)
        {
            int bit = Window >> 1;
            for (; (j & bit) != 0; bit >>= 1)
                j ^= bit;
            j ^= bit;
            if (i < j)
            {
                (_re[i], _re[j]) = (_re[j], _re[i]);
                (_im[i], _im[j]) = (_im[j], _im[i]);
            }
        }
        for (int len = 2; len <= Window; len <<= 1)
        {
            int half = len / 2, step = Window / len;
            for (int i = 0; i < Window; i += len)
            {
                for (int k = 0; k < half; k++)
                {
                    double c = _cos[k * step], s = _sin[k * step];
                    double r = _re[i + k + half] * c - _im[i + k + half] * s;
                    double m = _re[i + k + half] * s + _im[i + k + half] * c;
                    _re[i + k + half] = _re[i + k] - r;
                    _im[i + k + half] = _im[i + k] - m;
                    _re[i + k] += r;
                    _im[i + k] += m;
                }
            }
        }
    }
}
