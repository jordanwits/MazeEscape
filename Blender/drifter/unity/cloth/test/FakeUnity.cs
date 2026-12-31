// Just enough of Unity to run CharacterClothFit without the editor. Vector3, Quaternion, Matrix4x4 and Mathf are Unity's own (their maths is managed code); only what needs the engine is stood in for here.
using System; using System.Collections.Generic; using System.Web.Script.Serialization;
namespace UnityEngine
{
    public class Object { public string name = ""; public static implicit operator bool(Object o) => o is object; }
    public class Transform : Object { public Transform parent; public Vector3 localPosition; public Quaternion localRotation = Quaternion.identity; public static int Reads;
        public Quaternion rotation { get { Reads++; Quaternion q = localRotation; for (Transform t = parent; t is object; t = t.parent) q = t.localRotation * q; return q; } }
        public Vector3 position => parent is object ? parent.position + parent.rotation * localPosition : localPosition; }
    public class Component : Object { public SkinnedMeshRenderer[] below = new SkinnedMeshRenderer[0]; public T[] GetComponentsInChildren<T>(bool all) where T : class => below as T[]; }
    public class Behaviour : Component { public bool enabled = true; } public class MonoBehaviour : Behaviour { }
    public class TextAsset : Object { public string text; }
    public class Mesh : Object { public string[] shapes; public Matrix4x4[] bindposes; public int blendShapeCount => shapes.Length; public int GetBlendShapeIndex(string n) => Array.IndexOf(shapes, n); }
    public class SkinnedMeshRenderer : Component { public Mesh sharedMesh; public Transform[] bones; public bool isVisible = true; public float[] weights; public int sets; public void SetBlendShapeWeight(int i, float v) { weights[i] = v; sets++; } }
    public static class Debug { public static List<string> Warnings = new List<string>(); public static void LogWarning(object s, Object o) { Warnings.Add((string)s); } }
    public static class JsonUtility { public static T FromJson<T>(string s) => new JavaScriptSerializer().Deserialize<T>(s); }
}
