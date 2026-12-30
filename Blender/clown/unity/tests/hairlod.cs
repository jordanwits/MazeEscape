//! OUT=hair.png
//! AT=0
// The prefab's head against bright green from eight sides, front light only: holes in the hair show green.
var scene = UnityEditor.SceneManagement.EditorSceneManager.NewPreviewScene();
try {
  var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Characters/Clown/ClownTest.prefab");
  var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene); go.transform.position = Vector3.zero; go.transform.rotation = Quaternion.identity;
  var clip = go.GetComponent<Animator>().runtimeAnimatorController.animationClips.First(c => c.name == "Idle"); clip.SampleAnimation(go, 0.5f);
  var head = go.GetComponentsInChildren<Transform>().First(b => b.name == "mixamorig:Head"); Vector3 at = head.position + Vector3.up * .10f;
  var lampGo = new GameObject("lamp"); UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(lampGo, scene); var lamp = lampGo.AddComponent<Light>(); lamp.type = LightType.Directional; lamp.intensity = 1.6f;
  var camGo = new GameObject("cam"); UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(camGo, scene); var cam = camGo.AddComponent<Camera>(); cam.scene = scene; cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0, 1, 0); cam.fieldOfView = 24; cam.nearClipPlane = .05f;
  int n = 512; var rt = new RenderTexture(n, n, 24); cam.targetTexture = rt; var sheet = new Texture2D(n * 4, n * 2, TextureFormat.RGB24, false);
  for (int k = 0; k < 8; k++) { float a = k < 4 ? 90 + k * 20 : 110; go.GetComponentsInChildren<SkinnedMeshRenderer>().First().forceMeshLod = (short)(k < 4 ? 0 : k - 3); cam.nearClipPlane = 1.34f; var dir = Quaternion.Euler(0, a, 0) * Vector3.forward; camGo.transform.position = at + dir * 1.5f + Vector3.up * __AT__f; camGo.transform.LookAt(at); lampGo.transform.rotation = camGo.transform.rotation; cam.Render(); RenderTexture.active = rt; sheet.ReadPixels(new Rect(0, 0, n, n), (k % 4) * n, (1 - k / 4) * n); RenderTexture.active = null; }
  System.IO.File.WriteAllBytes("__SCRATCH__/__OUT__", sheet.EncodeToPNG()); var mesh = go.GetComponentsInChildren<SkinnedMeshRenderer>().First().sharedMesh; return "pictures written, lods " + mesh.lodCount + ": " + string.Join(" ", Enumerable.Range(0, mesh.lodCount).Select(l => Enumerable.Range(0, mesh.subMeshCount).Sum(s => (long)mesh.GetLod(s, l).indexCount) / 3));
} finally { UnityEditor.SceneManagement.EditorSceneManager.ClosePreviewScene(scene); }
