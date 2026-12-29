if (!UnityEditor.EditorApplication.isPlaying) return "not playing yet";
Application.runInBackground = true;
string outDir = "C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity/OUTDIR/"; System.IO.Directory.CreateDirectory(outDir);
var prefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>("PREFAB");
var go = (GameObject)UnityEngine.Object.Instantiate(prefab, Vector3.zero, Quaternion.identity);
((MonoBehaviour)go.GetComponent("JailorAI")).enabled = false; go.GetComponent<UnityEngine.AI.NavMeshAgent>().enabled = false; go.GetComponent<CharacterController>().enabled = false;
var an = go.GetComponent<Animator>();
var floor = GameObject.CreatePrimitive(PrimitiveType.Plane); floor.transform.localScale = new Vector3(20, 1, 20); var fm = new Material(Shader.Find("Universal Render Pipeline/Lit")); var tx = new Texture2D(2, 2); tx.filterMode = FilterMode.Point; tx.SetPixels(new[] { new Color(.16f,.16f,.17f), new Color(.22f,.22f,.23f), new Color(.22f,.22f,.23f), new Color(.16f,.16f,.17f) }); tx.Apply(); fm.mainTexture = tx; fm.mainTextureScale = new Vector2(100, 100); fm.SetFloat("_Smoothness", .1f); floor.GetComponent<Renderer>().material = fm;
RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(.25f, .26f, .29f);
var sun = new GameObject("sun").AddComponent<Light>(); sun.type = LightType.Directional; sun.intensity = 1.3f; sun.color = new Color(1, .93f, .82f); sun.transform.rotation = Quaternion.Euler(42, 205, 0); sun.shadows = LightShadows.Soft;
var rim = new GameObject("rim").AddComponent<Light>(); rim.type = LightType.Directional; rim.intensity = .6f; rim.color = new Color(.7f, .8f, 1f); rim.transform.rotation = Quaternion.Euler(30, 20, 0);
var cam = new GameObject("cam").AddComponent<Camera>(); cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(.10f, .105f, .12f); cam.fieldOfView = 34; int W = 540, H = 540; var rt = new RenderTexture(W, H, 24); cam.targetTexture = rt;
Time.captureFramerate = 30; int f0 = Time.frameCount; var read = new Texture2D(W, H, TextureFormat.RGB24, false); var log = new System.Text.StringBuilder(); float speed = 0, heading = 0, camAng = 35f; Vector3 look = Vector3.up * 1.35f;
UnityEngine.Events.UnityAction hook = null;
hook = () => {
  int f = Time.frameCount - f0; float t = f / 30f; if (go == null) { Application.onBeforeRender -= hook; return; }
  if (f > 2) { RenderTexture.active = rt; read.ReadPixels(new Rect(0, 0, W, H), 0, 0); RenderTexture.active = null; System.IO.File.WriteAllBytes(outDir + f.ToString("D4") + ".jpg", read.EncodeToJPG(85)); }
  float want = t < 2 ? 0 : t < 4.4f ? 2.2f : t < 7.2f ? 4f : t < 10.2f ? 6f : 0; if (t > 13.4f && t < 16.4f) want = 1f; bool carrying = t > 7.2f && t < 11.2f; speed = Mathf.MoveTowards(speed, want, (want > speed ? 9f : 14f) / 30f); float turn = t > 2.8f && t < 4.0f ? 70f : t > 4.9f && t < 5.5f ? -130f : t > 6.2f && t < 6.9f ? 150f : t > 7.9f && t < 8.5f ? -110f : t > 9.4f && t < 10.0f ? 110f : t > 14.2f && t < 15.6f ? 50f : 0f; heading += turn / 30f; go.transform.rotation = Quaternion.Euler(0, heading, 0);
  an.SetFloat("Speed", Mathf.MoveTowards(an.GetFloat("Speed"), Mathf.Clamp01(speed / 4f), 4f / 30f)); an.SetBool("Carrying", carrying); an.SetBool("Grounded", true); an.SetFloat("GaitRate", 1f);
  if (f == Mathf.RoundToInt(5.6f * 30)) an.SetTrigger("Grab"); if (f == Mathf.RoundToInt(8.6f * 30)) an.SetTrigger("Jump");
  an.SetBool("PuttingDown", t > 10.5f && t < 11.75f); an.SetBool("Blinded", t > 12.4f && t < 16.4f); an.SetBool("Reeling", t > 12.4f && t < 13.4f); an.SetBool("Searching", t > 17f && t < 22f);
  go.transform.position += go.transform.forward * speed / 30f; var p = go.transform.position; float ang = (camAng + t * 9f + Mathf.LerpAngle(0f, heading, .35f)) * Mathf.Deg2Rad; cam.transform.position = p + new Vector3(Mathf.Sin(ang) * 5.6f, 1.75f, Mathf.Cos(ang) * 5.6f); cam.transform.LookAt(p + Vector3.up * 1.35f);
  if (f % 15 == 0) { var si = an.GetCurrentAnimatorClipInfo(0); log.AppendLine(t.ToString("F1") + " " + (si.Length > 0 ? si[0].clip.name : "-") + " grabW=" + an.GetLayerWeight(1).ToString("F2")); }
  if (t >= 22.5f) { Application.onBeforeRender -= hook; Time.captureFramerate = 0; System.IO.File.WriteAllText(outDir + "log.txt", log.ToString()); }
};
Application.onBeforeRender += hook;
return "started at frame " + f0 + " comps " + (go.GetComponent("JailorClothMotion") != null) + (go.GetComponent("JailorSoleLift") != null) + (go.GetComponent("JailorBodyWeight") != null);
