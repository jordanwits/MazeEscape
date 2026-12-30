// Just enough of Unity to run the game's VoicePlaybackStream and VoiceMouth without the editor (playback.sh)
using System; using System.Collections.Generic;
namespace UnityEngine
{
    public class Object { public static void Destroy(Object o) { } public static implicit operator bool(Object o) => o is object; }
    public struct Vector3 { public static Vector3 zero; } public struct Quaternion { public static Quaternion identity; }
    public class Transform : Object { public Vector3 localPosition; public Quaternion localRotation; public void SetParent(Transform t, bool w) { } }
    public class Component : Object { public GameObject gameObject; public T[] GetComponentsInChildren<T>(bool all) where T : class => new T[0]; }
    public class Behaviour : Component { public bool enabled = true; public bool isActiveAndEnabled => enabled; }
    public class MonoBehaviour : Behaviour { }
    public class GameObject : Object { public Transform transform = new Transform(); public GameObject(string n) { } public T AddComponent<T>() where T : Component, new() => new T { gameObject = this }; }
    public class DisallowMultipleComponent : Attribute { } public class SerializeField : Attribute { } public class TooltipAttribute : Attribute { public TooltipAttribute(string s) { } } public class RangeAttribute : Attribute { public RangeAttribute(float a, float b) { } }
    public static class Time { public static float unscaledTime, unscaledDeltaTime, deltaTime; } public static class AudioSettings { public static double dspTime; }
    public static class Mathf { public static float Clamp01(float v) => Math.Min(Math.Max(v, 0f), 1f); public static float Lerp(float a, float b, float t) => a + (b - a) * Clamp01(t); public static float Exp(float v) => (float)Math.Exp(v); public static int Min(int a, int b) => Math.Min(a, b); public static int Max(int a, int b) => Math.Max(a, b); public static bool Approximately(float a, float b) => Math.Abs(a - b) < 1e-6f; }
    public class AudioClip : Object { public float[] data; public int[] tag; public static int Writing = -1; public static AudioClip Create(string n, int len, int ch, int rate, bool stream) { var c = new AudioClip { data = new float[len], tag = new int[len / 320] }; for (int i = 0; i < c.tag.Length; i++) c.tag[i] = -1; return c; }
        public bool SetData(float[] d, int o) { Array.Copy(d, 0, data, o, d.Length); for (int i = 0; i < d.Length / 320; i++) tag[o / 320 + i] = Writing; return true; } public bool GetData(float[] d, int o) { Array.Copy(data, o, d, 0, d.Length); return true; } }
    public class AudioSource : Behaviour { public float spatialBlend, dopplerLevel, volume; public int priority, timeSamples; public bool loop, playOnAwake, isPlaying; public AudioClip clip; public void Play() { isPlaying = true; } public void Stop() { isPlaying = false; } }
    public class Mesh : Object { public string[] names; public int GetBlendShapeIndex(string n) => Array.IndexOf(names, n); }
    public class SkinnedMeshRenderer : Component { public Mesh sharedMesh; public bool isVisible = true; public float[] w = new float[8]; public void SetBlendShapeWeight(int i, float v) { w[i] = v; } }
}
public class NetworkPlayerVoice { public const int SampleRate = 16000; public const int FrameSamples = 320; }
public static class GameAudioManager { public static UnityEngine.AudioSource Last; public static void ApplyFadingLogRolloff(UnityEngine.AudioSource s, float a, float b) { } public static void RouteVoiceSource(UnityEngine.AudioSource s) { Last = s; } }
