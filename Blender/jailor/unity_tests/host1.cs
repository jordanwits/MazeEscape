if (!UnityEditor.EditorApplication.isPlaying) return "not playing yet";
Application.runInBackground = true; var A = System.AppDomain.CurrentDomain.GetAssemblies().Select(a => a.GetType("MultiplayerSessionController")).First(x => x != null);
var c = UnityEngine.Object.FindFirstObjectByType(A); if (c == null) return "no session controller yet";
A.GetMethod("StartDirectIpHost").Invoke(c, new object[] { (ushort?)7799 }); return "hosting " + Unity.Netcode.NetworkManager.Singleton.IsHost;
