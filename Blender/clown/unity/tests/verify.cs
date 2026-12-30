//! BEFORE=__SCRATCH__/before.prefab
//! PREFAB=Assets/Prefabs/Enemies/Carnival/Clown/Clown.prefab
// Compares the prefab with an earlier state of it; verify.sh gets that from git.
if (EditorApplication.isPlayingOrWillChangePlaymode || EditorApplication.isCompiling || EditorApplication.isUpdating) return "wait";
string table = ClownModelSetup.Verify("__PREFAB__", System.IO.File.ReadAllText("__BEFORE__"));
System.IO.File.WriteAllText("__SCRATCH__/verify.txt", table);
return "verified: " + table.Split('\n')[0] + " / " + table.Substring(table.LastIndexOf('\n') + 1);
