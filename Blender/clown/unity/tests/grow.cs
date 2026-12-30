//! PREFAB=Assets/Prefabs/Enemies/Carnival/Clown/Clown.prefab
//! OUTDIR=grow
//! WIDTH=1280
//! EVERY=2
//! HIGH=5
//! WIDE=4
//! SIDE=0
// He runs down a corridor as high and as wide as Level02's (5 m, 4 m) at 4 m/s and grows from 1 to 2.8 and back: hunch, tuck,
// feet, left hand and whether anything goes through ceiling or walls. SIDE=0.9 runs him closer to one wall (arm tuck). A swing at full size at the end. In play mode, empty scene.
if (!EditorApplication.isPlaying) return "not playing yet";
//#include stage.inc.cs
//#include figure.inc.cs
var hall = new GameObject("hall"); Action<Vector3, Vector3, bool> wall = (at, extent, seen) => { var w = GameObject.CreatePrimitive(PrimitiveType.Cube); w.transform.SetParent(hall.transform); w.transform.position = at; w.transform.localScale = extent; w.GetComponent<Renderer>().enabled = seen; };
wall(new Vector3(0, __HIGH__f + .1f, 45), new Vector3(__WIDE__f, .2f, 100), false); wall(new Vector3(__WIDE__f * .5f + .1f, __HIGH__f * .5f, 45), new Vector3(.2f, __HIGH__f, 100), true); wall(new Vector3(-__WIDE__f * .5f - .1f, __HIGH__f * .5f, 45), new Vector3(.2f, __HIGH__f, 100), false);
var go = put(new Vector3(__SIDE__f, 0, 0));
//#include drive.inc.cs
Func<string, float> limit = name => (float)typeof(ClownDynamicScale).GetField(name, hidden).GetValue(size); // the game would not let him grow beyond this under such a ceiling
float fit = Mathf.Min(2.8f, (__HIGH__f - limit("headClearanceMargin")) / (go.GetComponent<CharacterController>().height - limit("maxHunchDrop"))); log.AppendLine("grows to " + fit.ToString("F2"));
Time.captureFramerate = 30; int first = Time.frameCount; float speed = 0; float highest = 0, widest = 0, deepest = 9, worstGrip = 0; UnityEngine.Events.UnityAction hook = null;
hook = () => {
  int f = Time.frameCount - first; float t = f / 30f; if (go == null) { Application.onBeforeRender -= hook; return; }
  try {
    shoot(f); float s = go.transform.lossyScale.y;
    speed = Mathf.MoveTowards(speed, t > 1 && t < 15 ? 4f : 0f, 12f / 30f); go.transform.position += Vector3.forward * speed / 30f; drive(speed, false); if (f == 480) an.SetTrigger("Swing");
    grow(Mathf.Lerp(1f, fit, t < 11 ? Mathf.InverseLerp(2, 8, t) : t < 13 ? Mathf.InverseLerp(12.5f, 11, t) : Mathf.InverseLerp(13, 14.5f, t)));
    var m = record(t, "hall"); if (f > 5) { highest = Mathf.Max(highest, Mathf.Max(m[0], m[1])); widest = Mathf.Max(widest, m[3] + Mathf.Abs(__SIDE__f)); deepest = Mathf.Min(deepest, m[2] / s); if (clipNow() == "Chase") worstGrip = Mathf.Max(worstGrip, m[4]); }
    if (f % 15 == 0) log.AppendLine(t.ToString("F1") + " " + clipNow().PadRight(8) + " scale " + s.ToString("F2") + " bend " + ((float)bend.GetValue(size)).ToString("F2") + " squeeze " + ((float)squeeze.GetValue(size)).ToString("F2") + " gait " + gait.ToString("F2") + " | hair " + m[0].ToString("F2") + " mallet " + m[1].ToString("F2") + " of __HIGH__ m, " + m[3].ToString("F2") + " of " + (__WIDE__f * .5f).ToString("F1") + " m to the side, lowest skin " + m[2].ToString("F3") + ", fist to grip " + (m[4] * 100 * s).ToString("F1") + " cm");
    cam.fieldOfView = 55; cam.transform.position = go.transform.position + new Vector3(-Mathf.Min(1.7f + s, 3.6f) - .3f, 1.1f + .5f * s, 2.6f + 1.5f * s); cam.transform.LookAt(go.transform.position + Vector3.up * Mathf.Min(1.1f * s, 2.4f));
    if (t < 21) return;
    log.AppendLine("highest point " + highest.ToString("F2") + " m under a ceiling at __HIGH__ m " + (highest < __HIGH__f ? "ok" : "THROUGH IT") + "; widest " + widest.ToString("F2") + " m " + (widest < __WIDE__f * .5f ? "ok" : "through a wall") + "; deepest sole " + (deepest * 100).ToString("F1") + " cm at scale 1; worst fist to grip while chasing " + (worstGrip * 100).ToString("F1") + " cm at scale 1");
  } catch (Exception e) { log.AppendLine(e.ToString()); }
  Application.onBeforeRender -= hook; System.IO.File.WriteAllText(outDir + "frames.csv", csv.ToString()); UnityEngine.Object.Destroy(go); UnityEngine.Object.Destroy(hall); finish();
};
Application.onBeforeRender += hook; return "started at frame " + first;
