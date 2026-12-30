//! PREFAB=Assets/Prefabs/Enemies/Carnival/Clown/Clown.prefab
//! OUTDIR=lineup
//! WIDTH=1920
//! EVERY=2
//! SECONDS=9
// All clips side by side, each on a figure of its own, straight from the files (no controller, no scripts on top).
// Order from the left: Idle Patrol Chase Swing Flash / Stagger Search Laugh Flinch Death. In play mode, empty scene.
if (!EditorApplication.isPlaying) return "not playing yet";
//#include stage.inc.cs
//#include figure.inc.cs
var names = new[] { "Idle", "Patrol", "Chase", "Swing", "Flash", "Stagger", "Search", "Laugh", "Flinch", "Death" };
var graphs = new List<UnityEngine.Playables.PlayableGraph>(); var figures = new List<GameObject>(); var probes = new List<Func<float[]>>(); var players = new List<UnityEngine.Animations.AnimationClipPlayable>(); var worst = names.Select(n => new[] { 9f, -9f, -9f, 9f, 9f, 0f }).ToArray(); // lowest and highest top, mallet, lowest sole, fist to grip
for (int i = 0; i < names.Length; i++) {
  var clip = AssetDatabase.LoadAllAssetsAtPath("Assets/Characters/Clown/Animations/Clown@" + names[i] + ".fbx").OfType<AnimationClip>().FirstOrDefault(c => !c.name.StartsWith("__preview")); if (clip == null) return "no clip " + names[i];
  var figure = put(new Vector3(-5.6f + 2.8f * (i % 5), 0, i < 5 ? 0 : 3.4f)); figure.transform.rotation = Quaternion.Euler(0, 200, 0); foreach (var b in figure.GetComponents<MonoBehaviour>()) b.enabled = false;
  UnityEngine.Playables.PlayableGraph graph; players.Add(UnityEngine.Playables.AnimationPlayableUtilities.PlayClip(figure.GetComponent<Animator>(), clip, out graph)); graphs.Add(graph); figures.Add(figure); probes.Add(probe(figure));
}
cam.transform.position = new Vector3(0, 3.4f, -14.5f); cam.transform.LookAt(new Vector3(0, 1.1f, 1f)); cam.fieldOfView = 40;
Time.captureFramerate = 30; int first = Time.frameCount; UnityEngine.Events.UnityAction hook = null;
hook = () => {
  int f = Time.frameCount - first; if (figures[0] == null) { Application.onBeforeRender -= hook; return; }
  try {
    shoot(f);
    for (int i = 0; i < names.Length; i++) { if (f < 2 || (f + i) % 3 != 0) continue; var m = probes[i](); var w = worst[i]; w[0] = Mathf.Min(w[0], m[0]); w[1] = Mathf.Max(w[1], m[0]); w[2] = Mathf.Max(w[2], m[1]); w[3] = Mathf.Min(w[3], m[2]); w[4] = Mathf.Min(w[4], m[4]); w[5] = Mathf.Max(w[5], m[4]); var p = players[i]; if (!p.GetAnimationClip().isLooping && UnityEngine.Playables.PlayableExtensions.GetTime(p) > p.GetAnimationClip().length + .7f) UnityEngine.Playables.PlayableExtensions.SetTime(p, 0); }
    if (f < __SECONDS__ * 30) return;
    for (int i = 0; i < names.Length; i++) log.AppendLine(names[i].PadRight(8) + " hair " + worst[i][0].ToString("F2") + " to " + worst[i][1].ToString("F2") + " m, mallet up to " + worst[i][2].ToString("F2") + ", lowest skin " + worst[i][3].ToString("F3") + ", left fist to its grip " + (worst[i][4] * 100).ToString("F1") + " to " + (worst[i][5] * 100).ToString("F1") + " cm");
  } catch (Exception e) { log.AppendLine(e.ToString()); }
  Application.onBeforeRender -= hook; foreach (var g in graphs) g.Destroy(); foreach (var g in figures) UnityEngine.Object.Destroy(g); finish();
};
Application.onBeforeRender += hook; return "started, " + names.Length + " figures";
