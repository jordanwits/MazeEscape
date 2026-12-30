// From the Menu scene: opens a direct-IP lobby on this machine.
if (!EditorApplication.isPlaying) return "not playing yet";
Application.runInBackground = true;
var session = UnityEngine.Object.FindFirstObjectByType<MultiplayerSessionController>(); if (session == null) return "no session controller yet";
if (!Unity.Netcode.NetworkManager.Singleton.IsListening) session.StartDirectIpHost(7799);
return "hosting " + Unity.Netcode.NetworkManager.Singleton.IsHost;
