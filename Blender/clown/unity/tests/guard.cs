// Is anybody using the editor? Ask before every step that changes something. "all free" or the reasons why not.
var why = new List<string>();
if (EditorApplication.isPlayingOrWillChangePlaymode) why.Add(SessionState.GetBool("ClownTest", false) ? "in play mode (ours)" : "in play mode (NOT ours)");
if (EditorApplication.isCompiling) why.Add("compiling");
if (EditorApplication.isUpdating) why.Add("importing");
if (EditorUtility.scriptCompilationFailed) why.Add("scripts do not compile");
if (UnityEditor.SceneManagement.EditorSceneManager.playModeStartScene != null) why.Add("somebody set the start scene to " + UnityEditor.SceneManagement.EditorSceneManager.playModeStartScene.name);
for (int i = 0; i < UnityEngine.SceneManagement.SceneManager.sceneCount; i++) if (UnityEngine.SceneManagement.SceneManager.GetSceneAt(i).isDirty) why.Add("unsaved scene " + UnityEngine.SceneManagement.SceneManager.GetSceneAt(i).name);
if (Time.captureFramerate != 0) why.Add("somebody is filming");
if (Unity.Netcode.NetworkManager.Singleton != null && Unity.Netcode.NetworkManager.Singleton.IsListening) why.Add("a network session is running");
foreach (string name in new[] { "cam", "testcam", "sun" }) if (GameObject.Find(name) != null) why.Add("there is an object named " + name);
return why.Count == 0 ? "all free" : "busy: " + string.Join(", ", why);
