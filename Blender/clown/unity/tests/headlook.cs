//! CLIP=Patrol
// Where the face ends up for somebody standing all round him at 7 m, on the ground: yaw, tilt and roll of the head, and the
// biggest step between two neighbours. Edit mode, on a throw-away instance.
var scene = UnityEditor.SceneManagement.EditorSceneManager.NewPreviewScene(); var b = BindingFlags.NonPublic | BindingFlags.Instance; var outp = new System.Text.StringBuilder();
try {
  var go = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefabs/Enemies/Carnival/Clown/Clown.prefab"), scene); go.transform.rotation = Quaternion.Euler(0, 30, 0);
  var look = go.GetComponent<ClownHeadLook>(); typeof(ClownHeadLook).GetMethod("Awake", b).Invoke(look, null); if (!look.enabled) return "it switched itself off";
  var clip = AssetDatabase.LoadAllAssetsAtPath("Assets/Characters/Clown/Animations/Clown@__CLIP__.fbx").OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview"));
  var who = new GameObject("who"); UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(who, scene);
  Func<string, object> f = n => typeof(ClownHeadLook).GetField(n, b).GetValue(look); Action<string, object> put = (n, v) => typeof(ClownHeadLook).GetField(n, b).SetValue(look, v); var neck = (Transform)f("_neck"); var head = (Transform)f("_head"); var axis = (Vector3)f("headFaceAxisLocal"); var up = Quaternion.Inverse(head.rotation) * go.transform.up;
  var aim = typeof(ClownHeadLook).GetMethod("AimDelta", b); Vector3 before = Vector3.zero; float step = 0;
  for (int a = -180; a <= 180; a += 15) {
    clip.SampleAnimation(go, .5f); go.transform.position = Vector3.zero; go.transform.rotation = Quaternion.Euler(0, 30, 0);
    who.transform.position = go.transform.rotation * Quaternion.Euler(0, a, 0) * Vector3.forward * 7f; var point = who.transform.position + Vector3.up * 1.5f; put("_target", who.transform); put("_lookPoint", point);
    typeof(ClownHeadLook).GetMethod("SetReach", b)?.Invoke(look, null);
    var d = (Quaternion)aim.Invoke(look, new object[] { neck }); neck.rotation = Quaternion.Slerp(Quaternion.identity, d, .3f) * neck.rotation; d = (Quaternion)aim.Invoke(look, new object[] { head }); head.rotation = d * head.rotation;
    var way = Quaternion.Inverse(go.transform.rotation) * (head.rotation * axis); var crown = Quaternion.Inverse(go.transform.rotation) * (head.rotation * up); float yaw = Mathf.Atan2(way.x, way.z) * Mathf.Rad2Deg; var level = Quaternion.Inverse(Quaternion.LookRotation(way)) * crown;
    if (a > -180) step = Mathf.Max(step, Vector3.Angle(before, way)); before = way; outp.Append(a + ": yaw " + yaw.ToString("F0") + " tilt " + (Mathf.Asin(way.y) * Mathf.Rad2Deg).ToString("F0") + " roll " + (Mathf.Atan2(level.x, level.y) * Mathf.Rad2Deg).ToString("F0") + " | ");
  }
  return outp + "biggest step " + step.ToString("F0");
} finally { UnityEditor.SceneManagement.EditorSceneManager.ClosePreviewScene(scene); }
