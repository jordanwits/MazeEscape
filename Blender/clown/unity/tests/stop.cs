// Ends our own play session and puts the editor back as it was. Leaves everybody else's alone.
if (!SessionState.GetBool("ClownTest", false)) return "nothing of ours is running";
Time.captureFramerate = 0;
UnityEditor.SceneManagement.EditorSceneManager.playModeStartScene = null;
EditorApplication.isPlaying = false;
SessionState.SetBool("ClownTest", false);
return "stopped";
