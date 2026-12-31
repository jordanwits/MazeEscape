// Runs the real CharacterClothFit on a skeleton built from the FBX in Unity's axes and compares its weights with drive.weights_of().   t.exe data.txt drive.json
using System; using System.Collections.Generic; using System.Diagnostics; using System.Globalization; using System.IO; using System.Linq; using System.Reflection; using UnityEngine; using Debug = UnityEngine.Debug;
static class Program
{
    class MeshData { public string name; public string[] shapes; public List<(string bone, Matrix4x4 bind)> bones = new List<(string, Matrix4x4)>(); }
    class Pose { public string name; public Quaternion[] local; public Vector3[] at; public float[] weights; }
    static readonly List<(string name, int parent, Vector3 p, Quaternion q)> rest = new List<(string, int, Vector3, Quaternion)>(); static readonly List<MeshData> meshes = new List<MeshData>(); static readonly List<Pose> poses = new List<Pose>(); static string[] shapeNames; static string json;
    static float F(string s) => float.Parse(s, CultureInfo.InvariantCulture); static Vector3 V(string[] w, int i) => new Vector3(F(w[i]), F(w[i + 1]), F(w[i + 2])); static Quaternion Q(string[] w, int i) => new Quaternion(F(w[i]), F(w[i + 1]), F(w[i + 2]), F(w[i + 3]));
    static void Read(string f)
    {
        foreach (string l in File.ReadLines(f))
        {
            string[] w = l.Split('|'); int n = rest.Count;
            if (w[0] == "bone") rest.Add((w[1], int.Parse(w[2]), V(w, 3), Q(w, 6)));
            else if (w[0] == "shapes") shapeNames = w.Skip(1).ToArray();
            else if (w[0] == "mesh") meshes.Add(new MeshData { name = w[1], shapes = w.Skip(2).ToArray() });
            else if (w[0] == "bind") { var m = new Matrix4x4(); for (int i = 0; i < 16; i++) m[i / 4, i % 4] = F(w[2 + i]); meshes[meshes.Count - 1].bones.Add((w[1], m)); }
            else poses.Add(new Pose { name = w[1], local = Enumerable.Range(0, n).Select(i => Q(w, 2 + 4 * i)).ToArray(), at = Enumerable.Range(0, n).Select(i => V(w, 2 + 4 * n + 3 * i)).ToArray(), weights = w.Skip(2 + 7 * n).Select(F).ToArray() });
        }
    }
    class Man
    {
        public Transform root = new Transform(); public Transform[] bones; public SkinnedMeshRenderer[] skins; public CharacterClothFit fit = new CharacterClothFit { name = "Drifter" }; public Action late;
        public SkinnedMeshRenderer this[string n] => skins.First(s => s.name == n);
        public void Set(Pose p) { for (int i = 0; i < bones.Length; i++) bones[i].localRotation = p.local[i]; }
        public void Call(string m) => typeof(CharacterClothFit).GetMethod(m, BindingFlags.Instance | BindingFlags.NonPublic).Invoke(fit, null);
    }
    static Matrix4x4 Scaled(Matrix4x4 a, float k) { for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) a[r, c] *= k; return a; }
    static Man Make(Pose wakesIn, float bindScale, Quaternion turned, string rules, Action<Man> change = null)
    {
        var m = new Man(); m.root.localRotation = turned; m.root.localPosition = new Vector3(3, 1, -7);
        m.bones = rest.Select(b => new Transform { name = b.name, localPosition = b.p, localRotation = b.q }).ToArray(); for (int i = 0; i < rest.Count; i++) m.bones[i].parent = rest[i].parent < 0 ? m.root : m.bones[rest[i].parent];
        m.skins = meshes.Select(d => new SkinnedMeshRenderer { name = d.name, bones = d.bones.Select(b => m.bones.First(t => t.name == b.bone)).ToArray(), weights = Enumerable.Repeat(55f, d.shapes.Length).ToArray(), sharedMesh = new Mesh { shapes = d.shapes, bindposes = d.bones.Select(b => Scaled(b.bind, bindScale)).ToArray() } }).ToArray();
        m.fit.below = m.skins; if (wakesIn != null) m.Set(wakesIn); change?.Invoke(m); typeof(CharacterClothFit).GetField("rules", BindingFlags.Instance | BindingFlags.NonPublic).SetValue(m.fit, rules == null ? null : new TextAsset { text = rules });
        m.Call("Awake");
        m.late = (Action)Delegate.CreateDelegate(typeof(Action), m.fit, typeof(CharacterClothFit).GetMethod("LateUpdate", BindingFlags.Instance | BindingFlags.NonPublic)); return m;
    }
    static float Compare(Man m, Pose p, Func<string, bool> only = null)
    {
        float worst = 0;
        foreach (var s in m.skins) for (int k = 0; k < shapeNames.Length; k++) { int i = Array.IndexOf(s.sharedMesh.shapes, shapeNames[k]); if (i >= 0 && (only == null || only(shapeNames[k]))) worst = Math.Max(worst, Math.Abs(s.weights[i] / 100 - p.weights[k])); }
        return worst;
    }
    static bool ok = true; static void Check(string what, bool good, string say = "") { ok &= good; Console.WriteLine((good ? "ok    " : "WRONG ") + what + (say == "" ? "" : ": " + say)); }
    static int Main(string[] a)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture; Read(a[0]); json = File.ReadAllText(a[1]); Pose crouch = poses.First(p => p.name == "crouch"); var turned = Quaternion.Normalize(new Quaternion(.2f, .8f, -.3f, .4f)); int named = poses.Count(p => !p.name.StartsWith("random"));
        var plain = Make(null, 1, Quaternion.identity, json); var odd = Make(crouch, 1.0711974f, turned, json); float at = 0, w1 = 0, w2 = 0, wr = 0; string where = ""; int partly = 0;
        foreach (Pose p in poses)
        {
            plain.Set(p); odd.Set(p); plain.late(); odd.late(); float d = Compare(plain, p), e = Compare(odd, p);
            if (p.name.StartsWith("random")) { wr = Math.Max(wr, Math.Max(d, e)); continue; }
            for (int i = 0; i < rest.Count; i++) at = Math.Max(at, (plain.bones[i].position - new Vector3(3, 1, -7) - p.at[i]).magnitude);
            if (d > w1) { w1 = d; where = p.name; } w2 = Math.Max(w2, e); partly += p.weights.Count(q => q > 0 && q < 1);
        }
        Check("stand-in skeleton stands where Blender puts the bones", at < 1e-4f, (at * 1000).ToString("0.0000") + " mm at most, " + named + " poses, " + rest.Count + " bones");
        Check("weights equal drive.weights_of()", w1 < 1e-3f, "largest difference " + w1.ToString("0.0000000") + " (" + where + "), " + partly + " of the compared weights lie between 0 and 1");
        Check("same, woken in the crouch, character turned over, bind poses scaled by 1.07", w2 < 1e-3f, "largest difference " + w2.ToString("0.0000000")); Check((poses.Count - named) + " random twisted bodies, as a ragdoll may lie", wr < 1e-3f, "largest difference " + wr.ToString("0.0000000"));
        Check("mouth shapes on the head left alone", plain["Drifter_Head"].sets == 0 && plain["Drifter_Head"].weights.All(q => q == 55)); Check("no warnings", Debug.Warnings.Count == 0, string.Join(" ", Debug.Warnings));
        plain.Set(crouch); plain.late(); int s0 = plain.skins.Sum(s => s.sets), r0 = Transform.Reads; plain.late(); Check("body at rest: no weight set again", plain.skins.Sum(s => s.sets) == s0, Transform.Reads - r0 + " bone rotations read");
        foreach (var s in plain.skins) s.isVisible = false; plain.Set(poses[0]); plain.late(); Check("moved while nobody sees him: right before he comes into view, on both meshes", Compare(plain, poses[0]) < 1e-3f);
        var b = Make(null, 1, Quaternion.identity, json, m => { foreach (var s in m.skins) s.isVisible = false; }); b.Set(crouch); b.late(); Check("first frame is right although no camera has seen him yet", Compare(b, crouch) < 1e-3f);
        var c = Make(null, 1, Quaternion.identity, json, m => { foreach (var s in m.skins) { int i = Array.FindIndex(s.bones, t => t.name == "mixamorig:LeftForeArm"); if (i >= 0) s.bones[i] = null; } }); c.Set(crouch); c.late();
        Check("a bone is missing: one warning, its shape is off, the others right", Debug.Warnings.Count == 1 && Compare(c, crouch, n => n != "Fit_Elbow_L") < 1e-3f && c["Drifter_Body"].weights[Array.IndexOf(c["Drifter_Body"].sharedMesh.shapes, "Fit_Elbow_L")] == 0, Debug.Warnings.LastOrDefault()); Debug.Warnings.Clear();
        var d1 = Make(null, 1, Quaternion.identity, null); Check("no rules: one warning, switched off", Debug.Warnings.Count == 1 && !d1.fit.enabled, Debug.Warnings.LastOrDefault()); Debug.Warnings.Clear();
        var d2 = Make(null, 1, Quaternion.identity, json, m => { foreach (var s in m.skins) s.sharedMesh.shapes = new string[0]; }); Check("meshes without shapes: one warning, switched off", Debug.Warnings.Count == 1 && !d2.fit.enabled, Debug.Warnings.LastOrDefault());
        // time: bones without parents, so that hardly anything but the script's own work is measured; every frame another pose, so that every weight that can change does
        foreach (var s in plain.skins) s.isVisible = true; Pose[] run = poses.Where(p => p.name.StartsWith("walk") || p.name.StartsWith("sneak")).ToArray(); var world = run.Select(p => { plain.Set(p); return plain.bones.Select(t => t.rotation).ToArray(); }).ToArray(); foreach (var t in plain.bones) t.parent = null;
        const int N = 400000; void Put(int f) { var w = world[f % world.Length]; for (int i = 0; i < w.Length; i++) plain.bones[i].localRotation = w[i]; }
        for (int f = 0; f < 20000; f++) { Put(f); plain.late(); }
        int sets = plain.skins.Sum(s => s.sets); long mem = GC.GetTotalMemory(true); int gcs = GC.CollectionCount(0); var sw = Stopwatch.StartNew(); for (int f = 0; f < N; f++) { Put(f); plain.late(); } double all = sw.Elapsed.TotalMilliseconds; int gcs2 = GC.CollectionCount(0); long mem2 = GC.GetTotalMemory(false); int sets2 = plain.skins.Sum(s => s.sets); sw.Restart(); for (int f = 0; f < N; f++) Put(f); double put = sw.Elapsed.TotalMilliseconds;
        Check("nothing allocated in " + N + " frames", gcs == gcs2 && mem2 - mem < 20000, (mem2 - mem) + " bytes");
        Console.WriteLine("time  " + ((all - put) * 1000 / N).ToString("0.00") + " microseconds a frame for one character (mono, managed part only), " + ((sets2 - sets) / (double)N).ToString("0.0") + " weights set and 10 bone rotations read a frame, whose engine side is not in this number"); return ok ? 0 : 1;
    }
}
