//! SCENE=Assets/Characters/Jailor/_JailorTest.unity
// Enters play mode in SCENE (default: an empty one; Assets/Scenes/Menu.unity for a hosted game) without opening it.
if (EditorApplication.isPlaying) return SessionState.GetBool("ClownTest", false) ? "ours is running" : "somebody else is playing";
if (EditorApplication.isPlayingOrWillChangePlaymode || EditorApplication.isCompiling || EditorApplication.isUpdating) return "wait";
if (UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty) return "unsaved scene, not started";
var scene = AssetDatabase.LoadAssetAtPath<SceneAsset>("__SCENE__");
if (scene == null) return "no scene __SCENE__";
if (UnityEditor.SceneManagement.EditorSceneManager.playModeStartScene != null) return "somebody set a start scene, not started";
UnityEditor.SceneManagement.EditorSceneManager.playModeStartScene = scene;
SessionState.SetBool("ClownTest", true);
EditorApplication.isPlaying = true;
return "asked";
