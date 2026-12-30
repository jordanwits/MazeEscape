//! REAL=false
// Runs ClownModelSetup: on a copy of the prefab (default) or, REAL=true, on the one in the game.
if (EditorApplication.isPlayingOrWillChangePlaymode || EditorApplication.isCompiling || EditorApplication.isUpdating) return "wait";
string report;
try { report = __REAL__ ? ClownModelSetup.Build() : ClownModelSetup.BuildTestCopy(); }
catch (Exception e) { report = "FAILED " + e; }
System.IO.File.WriteAllText("__SCRATCH__/build.txt", report);
return "built, see __SCRATCH__/build.txt: " + report.Split('\n')[0];
