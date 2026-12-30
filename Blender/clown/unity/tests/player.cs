// Builds the second player (with ClownNetTest in it) into the scratch folder. Takes minutes and blocks the editor meanwhile.
if (EditorApplication.isPlayingOrWillChangePlaymode || EditorApplication.isCompiling || EditorApplication.isUpdating) return "wait";
if (AppDomain.CurrentDomain.GetAssemblies().All(a => a.GetType("ClownNetTest") == null)) return "ClownNetTest is not in the project: copyin.sh nettest";
string done = "__SCRATCH__/player.txt"; System.IO.File.WriteAllText(done, "running");
EditorApplication.delayCall += () => { try { var r = BuildPipeline.BuildPlayer(new BuildPlayerOptions { scenes = EditorBuildSettings.scenes.Where(s => s.enabled).Select(s => s.path).ToArray(), locationPathName = "__SCRATCH__/player/ClownTest.exe", target = BuildTarget.StandaloneWindows64, options = BuildOptions.None }); System.IO.File.WriteAllText(done, r.summary.result + " in " + r.summary.totalTime.TotalSeconds.ToString("F0") + " s, errors " + r.summary.totalErrors + ", " + (r.summary.totalSize / 1000000) + " MB"); } catch (Exception e) { System.IO.File.WriteAllText(done, "FAILED " + e.Message); } };
return "build queued, result in " + done;
