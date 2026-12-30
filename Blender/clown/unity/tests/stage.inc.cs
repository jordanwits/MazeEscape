// --- stage: floor, light, camera, pictures, log. Needs __OUTDIR__ and __WIDTH__.
Application.runInBackground = true;
var hidden = BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance;
string outDir = "__SCRATCH__/__OUTDIR__/"; System.IO.Directory.CreateDirectory(outDir);
var log = new System.Text.StringBuilder();
var complaints = new List<string>();
Application.LogCallback hear = (text, stack, kind) => { if (kind != LogType.Log && complaints.Count < 60) complaints.Add(kind + ": " + text.Split('\n')[0]); };
Application.logMessageReceived += hear;
if (GameObject.Find("sun") == null) {
  var floor = GameObject.CreatePrimitive(PrimitiveType.Plane); floor.name = "floor"; floor.transform.localScale = new Vector3(20, 1, 20);
  var tiles = new Texture2D(2, 2); tiles.filterMode = FilterMode.Point; tiles.SetPixels(new[] { new Color(.16f, .16f, .17f), new Color(.22f, .22f, .23f), new Color(.22f, .22f, .23f), new Color(.16f, .16f, .17f) }); tiles.Apply();
  var stone = new Material(Shader.Find("Universal Render Pipeline/Lit")); stone.mainTexture = tiles; stone.mainTextureScale = new Vector2(100, 100); stone.SetFloat("_Smoothness", .1f); floor.GetComponent<Renderer>().material = stone; // squares of 1 m
  RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(.25f, .26f, .29f);
  var sun = new GameObject("sun").AddComponent<Light>(); sun.type = LightType.Directional; sun.intensity = 1.3f; sun.color = new Color(1, .93f, .82f); sun.transform.rotation = Quaternion.Euler(42, 205, 0); sun.shadows = LightShadows.Soft;
  var rim = new GameObject("rim").AddComponent<Light>(); rim.type = LightType.Directional; rim.intensity = .6f; rim.color = new Color(.7f, .8f, 1f); rim.transform.rotation = Quaternion.Euler(30, 20, 0);
}
int wide = __WIDTH__, high = wide * 9 / 16;
var cam = new GameObject("cam").AddComponent<Camera>(); cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(.10f, .105f, .12f); cam.fieldOfView = 33;
var film = new RenderTexture(wide, high, 24); cam.targetTexture = film; var page = new Texture2D(wide, high, TextureFormat.RGB24, false);
Action<int> shoot = f => { if (f < 3 || f % __EVERY__ != 0) return; RenderTexture.active = film; page.ReadPixels(new Rect(0, 0, wide, high), 0, 0); RenderTexture.active = null; System.IO.File.WriteAllBytes(outDir + f.ToString("D4") + ".jpg", page.EncodeToJPG(90)); };
Action finish = () => { Time.captureFramerate = 0; Application.logMessageReceived -= hear; cam.enabled = false; log.AppendLine("console: " + (complaints.Count == 0 ? "clean" : string.Join("\n  ", complaints.Distinct()))); System.IO.File.WriteAllText(outDir + "log.txt", log.ToString()); };
