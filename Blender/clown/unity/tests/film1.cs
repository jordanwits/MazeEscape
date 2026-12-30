//! PREFAB=Assets/Prefabs/Enemies/Carnival/Clown/Clown.prefab
//! OUTDIR=film
//! WIDTH=1280
//! EVERY=1
//! FROM=0
//! TO=45
//! SCRIPTS=true
//! NEAR=6.9
//! GUIDED=false
// One figure through everything the game can show, with the parameters ClownAI would set, 45 s. In play mode, empty scene.
// 0 idle, 3 patrol with a curve (flinch at 4.5), 6 chase with turns, 9 swing, 13 laugh, 17 flash and stumble, 23 search (flinch at 25),
// 30 chase growing to 2.8, 35 swing at 2.8, 40.5 dies at 2.8. Nobody is there to look at: his gaze is only seen in host4.cs.
if (!EditorApplication.isPlaying) return "not playing yet";
//#include stage.inc.cs
//#include figure.inc.cs
var go = put(Vector3.zero);
//#include drive.inc.cs
foreach (string name in new[] { "ClownSoleLift", "ClownFootPlant", "ClownBodyWeight", "ClownLowCarry", "ClownHandGrip", "JailorClothMotion" }) ((MonoBehaviour)go.GetComponent(name)).enabled = __SCRIPTS__;
float camYaw = 0; // second, degrees from his front, distance, height looked at, height of the camera, metres to his right
var path = new[] { new[] { 0f, 24, 1.75f, 1.93f, 1.80f, 0 }, new[] { 1.4f, 12, 1.75f, 1.93f, 1.80f, 0 }, new[] { 3f, 35, 5f, 1.15f, 1.6f, 0 }, new[] { 6f, 58, 5f, 1.15f, 1.6f, 0 }, new[] { 9f, 38, 5.2f, 1.15f, 1.5f, 0 }, new[] { 10.5f, 60, 5.6f, 1.05f, 1.5f, 0 }, new[] { 12.6f, 50, 5.4f, 1.1f, 1.5f, 0 }, new[] { 13.4f, 14, 2.1f, 1.80f, 1.65f, 0 }, new[] { 15.8f, 4, 2.1f, 1.80f, 1.65f, 0 }, new[] { 17f, 38, 4.9f, 1.10f, 1.5f, 0 }, new[] { 22f, 52, 5f, 1.10f, 1.5f, 0 }, new[] { 23.5f, 22, 3.6f, 1.45f, 1.6f, 0 }, new[] { 29.5f, -38, 3.9f, 1.35f, 1.6f, 0 }, new[] { 31f, 36, 5.2f, 1.15f, 1.3f, 0 }, new[] { 35f, 44, 5.4f, 1.15f, 1.2f, 0 }, new[] { 36.4f, 62, 5.8f, 1.05f, 1.3f, 0 }, new[] { 38.6f, 40, 5.2f, 1.15f, 1.3f, 0 }, new[] { 40.4f, 24, 5.0f, 1.15f, 1.3f, 0 }, new[] { 43f, 60, 6.6f, .55f, 2.4f, 0 }, new[] { 45f, 66, 6.2f, .45f, 2.6f, 0 } };
Time.captureFramerate = 30; int first = Time.frameCount; float speed = 0, heading = 0, camAngle = 35f, camScale = 1; string last = ""; UnityEngine.Events.UnityAction hook = null;
Func<float, float, float, bool> within = (t, a, b) => t >= a && t < b;
hook = () => {
  int f = Time.frameCount - first; float t = f / 30f; if (go == null) { Application.onBeforeRender -= hook; return; }
  try {
    if (within(t, __FROM__, __TO__)) shoot(f);
    float want = within(t, 3, 6) ? 2.2f : within(t, 6, 9) ? 4f : within(t, 18, 22) ? 1f : within(t, 30, 35) ? 4f : 0f; speed = Mathf.MoveTowards(speed, want, (want > speed ? 9f : 14f) / 30f);
    float turn = within(t, 4, 5.2f) ? 70f : within(t, 6.8f, 7.4f) ? -150f : within(t, 7.9f, 8.6f) ? 150f : within(t, 19, 21) ? 60f : within(t, 32, 33) ? -90f : 0f; heading += turn / 30f; go.transform.rotation = Quaternion.Euler(0, heading, 0); go.transform.position += go.transform.forward * speed / 30f;
    bool blind = within(t, 17, 22); drive(speed, blind); an.SetBool("Blinded", blind); an.SetBool("Reeling", within(t, 17, 17.9f)); an.SetBool("Laughing", within(t, 13.2f, 15.9f)); an.SetBool("Searching", within(t, 23, 29.5f));
    if (f == 135 || f == 750) an.SetTrigger("Flinch"); if (f == 270 || f == 1050) an.SetTrigger("Swing"); if (f == 1215) { var state = typeof(ClownAI).GetField("_state", hidden); state.SetValue(ai, Enum.Parse(state.FieldType, "Dead")); an.CrossFadeInFixedTime("Death", .12f, 0); size.Settle(); }
    grow(within(t, 30, 99) ? Mathf.Lerp(1f, 2.8f, Mathf.InverseLerp(30.5f, 34.5f, t)) : 1f);
    var m = record(t, "film"); string now = clipNow(); if (now != last || f % 30 == 0) { last = now; float s = go.transform.lossyScale.y; log.AppendLine(t.ToString("F2") + " " + now.PadRight(9) + " scale " + s.ToString("F2") + " gait " + gait.ToString("F2") + " | in body lengths: hair " + (m[0] / s).ToString("F2") + " mallet " + (m[1] / s).ToString("F2") + " lowest " + (m[2] / s).ToString("F3") + " fist to grip " + (m[4] * 100).ToString("F1") + " cm"); }
    camScale = Mathf.Lerp(camScale, go.transform.lossyScale.y, .1f); if (__GUIDED__) { // his face when it matters, all of him when he falls; the light goes round with the camera
      Func<int, float> key = c => { int k = 0; while (k < path.Length - 2 && path[k + 1][0] <= t) k++; float u = Mathf.SmoothStep(0, 1, Mathf.InverseLerp(path[k][0], path[k + 1][0], t)); return Mathf.Lerp(path[k][c], path[k + 1][c], u); };
      camYaw = Mathf.LerpAngle(camYaw, heading, .06f); float a = (camYaw + key(1)) * Mathf.Deg2Rad, d = key(2); var here = go.transform.position; cam.transform.position = here + new Vector3(Mathf.Sin(a) * d, key(4), Mathf.Cos(a) * d) * camScale; cam.transform.LookAt(here + go.transform.right * key(5) * camScale + Vector3.up * key(3) * camScale); GameObject.Find("sun").transform.rotation = Quaternion.Euler(38, camYaw + key(1) + 180f + 38f, 0); GameObject.Find("rim").transform.rotation = Quaternion.Euler(28, camYaw + key(1) - 25f, 0);
    } else { float angle = (camAngle + t * 8f + heading * .35f) * Mathf.Deg2Rad; var at = go.transform.position; cam.transform.position = at + new Vector3(Mathf.Sin(angle) * __NEAR__f, 1.9f, Mathf.Cos(angle) * __NEAR__f) * camScale; cam.transform.LookAt(at + Vector3.up * 1.2f * camScale); }
    if (t < __TO__) return;
  } catch (Exception e) { log.AppendLine(e.ToString()); }
  Application.onBeforeRender -= hook; System.IO.File.WriteAllText(outDir + "frames.csv", csv.ToString()); UnityEngine.Object.Destroy(go); finish();
};
Application.onBeforeRender += hook; return "started at frame " + first;
