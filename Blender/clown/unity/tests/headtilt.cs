//! OUT=hairlod2.png
//! LOD=-1
//! CLIP=Patrol
//! HEIGHT=.1
//! NEAR=1.3
//! LIT=true
// The client's view in the editor: 480 lines, 50 degrees, lamp over the camera, LOD fixed or chosen by Unity.
var scene = UnityEditor.SceneManagement.EditorSceneManager.NewPreviewScene();
try {
  var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefabs/Enemies/Carnival/Clown/Clown.prefab");
  var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene); go.transform.position = Vector3.zero; go.transform.rotation = Quaternion.identity;
  var clip = AssetDatabase.LoadAllAssetsAtPath("Assets/Characters/Clown/Animations/Clown@__CLIP__.fbx").OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview")); clip.SampleAnimation(go, 0.5f);
  var skin = go.GetComponentsInChildren<SkinnedMeshRenderer>().First(); skin.forceMeshLod = (short)__LOD__;
  var head = go.GetComponentsInChildren<Transform>().First(b => b.name == "mixamorig:Head"); Vector3 at = head.position + Vector3.up * .10f;
  var lampGo = new GameObject("lamp"); UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(lampGo, scene); var lamp = lampGo.AddComponent<Light>(); lamp.type = LightType.Point; lamp.range = 22; lamp.intensity = 5;
  var camGo = new GameObject("cam"); UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(camGo, scene); var cam = camGo.AddComponent<Camera>(); cam.scene = scene; cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0, 1, 0); cam.fieldOfView = 50; cam.nearClipPlane = .05f;
  string tilt = ""; go.transform.position = Vector3.zero; Vector3 faceAxis = head.InverseTransformDirection(Vector3.forward); int w = 640, h = 480; var rt = new RenderTexture(w, h, 24); cam.targetTexture = rt; var sheet = new Texture2D(w * 4, h * 3, TextureFormat.RGB24, false);
  for (int k = 0; k < 12; k++) { clip.SampleAnimation(go, clip.length * k / 12f); at = head.position + Vector3.up * .05f; tilt += " " + (k * clip.length / 12f).ToString("F1") + "s:" + (Mathf.Asin(Mathf.Clamp(head.TransformDirection(faceAxis).y, -1, 1)) * Mathf.Rad2Deg).ToString("F0"); float a = 60; var dir = Quaternion.Euler(0, a, 0) * Vector3.forward; camGo.transform.position = at + dir * __NEAR__f + Vector3.up * __HEIGHT__f; camGo.transform.LookAt(at); lampGo.transform.position = camGo.transform.position + Vector3.up * .3f; cam.Render(); RenderTexture.active = rt; sheet.ReadPixels(new Rect(0, 0, w, h), (k % 4) * w, (2 - k / 4) * h); RenderTexture.active = null; }
  System.IO.File.WriteAllBytes("__SCRATCH__/__OUT__", sheet.EncodeToPNG()); return "pictures written, face up or down in degrees against the first look:" + tilt + ", quality " + QualitySettings.names[QualitySettings.GetQualityLevel()];
} finally { UnityEditor.SceneManagement.EditorSceneManager.ClosePreviewScene(scene); }
