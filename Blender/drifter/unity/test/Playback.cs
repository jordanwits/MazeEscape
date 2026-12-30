using System; using System.Collections.Generic; using System.Globalization; using System.IO; using System.Reflection; using UnityEngine;
// Playback.exe sound.wav out.txt fps loss jitterMs   -> per picture: second of the recording that is being heard (-1 silence), the five weights shown
static class Playback
{
    static void Main(string[] a)
    {
        byte[] b = File.ReadAllBytes(a[0]); int at = 12; while (System.Text.Encoding.ASCII.GetString(b, at, 4) != "data") at += 8 + BitConverter.ToInt32(b, at + 4);
        int frames = Math.Min(BitConverter.ToInt32(b, at + 4), b.Length - at - 8) / 640; at += 8; float fps = float.Parse(a[2], CultureInfo.InvariantCulture), loss = float.Parse(a[3], CultureInfo.InvariantCulture), jitter = float.Parse(a[4], CultureInfo.InvariantCulture) / 1000f;
        var rnd = new Random(7); var arrive = new List<(double t, int i)>(); for (int i = 0; i < frames; i++) if (rnd.NextDouble() >= loss) arrive.Add((1 + i * .02 + rnd.NextDouble() * jitter, i)); arrive.Sort();
        var voice = new VoicePlaybackStream(new GameObject("head"), 1, 30); var src = GameAudioManager.Last; var names = new[] { "x", "Mouth_Open", "Mouth_Wide", "Mouth_Round", "Mouth_Press", "Mouth_Teeth" }; var face = new SkinnedMeshRenderer { sharedMesh = new Mesh { names = names } }; var mouth = new VoiceMouth();
        typeof(VoiceMouth).GetField("face", BindingFlags.NonPublic | BindingFlags.Instance).SetValue(mouth, face); typeof(VoiceMouth).GetMethod("Awake", BindingFlags.NonPublic | BindingFlags.Instance).Invoke(mouth, null);
        double now = 0, end = 1 + frames * .02 + 2.5; int k = 0; var pcm = new short[320]; double mixed = 0;
        using (var f = new StreamWriter(a[1])) while (now < end)
        {
            double dt = 1 / fps * (.85 + .3 * rnd.NextDouble()); now += dt; Time.deltaTime = Time.unscaledDeltaTime = (float)dt; Time.unscaledTime = (float)now;
            while (mixed + 1024 / 48000.0 <= now) mixed += 1024 / 48000.0; AudioSettings.dspTime = mixed; src.timeSamples = (int)((long)(mixed * 16000) % src.clip.data.Length);          // the mixer works in lumps of 21 ms
            while (k < arrive.Count && arrive[k].t <= now) { int i = arrive[k++].i; Buffer.BlockCopy(b, at + i * 640, pcm, 0, 640); AudioClip.Writing = i; voice.EnqueueFrame((ushort)(i + 65500), pcm, 320); AudioClip.Writing = -1; }
            voice.Tick(); mouth.Follow(voice, false); int p = src.timeSamples, tag = src.clip.tag[p / 320]; double heard = tag < 0 ? -1 : (tag * 320 + p % 320) / 16000.0;
            f.WriteLine(string.Join(" ", new[] { now, heard, face.w[1] / 100, face.w[2] / 100, face.w[3] / 100, face.w[4] / 100, face.w[5] / 100 }.Select(v => v.ToString("F4", CultureInfo.InvariantCulture))));
        }
    }
    static IEnumerable<string> Select(this double[] v, Func<double, string> f) { foreach (var x in v) yield return f(x); }
}
