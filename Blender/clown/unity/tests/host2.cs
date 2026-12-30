// From the lobby: ready, and off to Level02.
if (!EditorApplication.isPlaying) return "not playing yet";
var session = UnityEngine.Object.FindFirstObjectByType<MultiplayerSessionController>(); if (session == null || !Unity.Netcode.NetworkManager.Singleton.IsHost) return "not hosting";
if (UnityEngine.SceneManagement.SceneManager.GetActiveScene().name == "Level02") return "asked for Level02, already there";
session.SetLocalPlayerReady(true); session.StartGameFromLobby("Level02");
return "asked for Level02, scene now " + UnityEngine.SceneManagement.SceneManager.GetActiveScene().name;
