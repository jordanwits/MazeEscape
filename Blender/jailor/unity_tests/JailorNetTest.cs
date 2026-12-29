using System;
using System.Collections;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using UnityEngine;

/// <summary>TEMPORARY test client: joins a direct-IP host on this machine, watches (or feeds) the Jailor and writes down what this peer sees. Never commit.</summary>
public class JailorNetTest : MonoBehaviour
{
    string _out; bool _prey; StringBuilder _log = new StringBuilder();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Boot()
    {
        string[] a = Environment.GetCommandLineArgs(); int i = Array.IndexOf(a, "-jailortest");
        if (i < 0 || i + 1 >= a.Length) return;
        var g = new GameObject("JailorNetTest"); DontDestroyOnLoad(g); var t = g.AddComponent<JailorNetTest>(); t._out = a[i + 1]; t._prey = a.Contains("-prey"); Application.runInBackground = true; Directory.CreateDirectory(t._out);
        Application.logMessageReceived += (m, s, k) => { if (k == LogType.Error || k == LogType.Exception) t._log.AppendLine("ERROR " + m.Replace('\n', ' ')); };
    }

    void Say(string s) { _log.AppendLine(s); File.WriteAllText(_out + "/log.txt", _log.ToString()); }

    IEnumerator Start()
    {
        yield return new WaitForSeconds(4f);
        var c = FindFirstObjectByType<MultiplayerSessionController>(); c.StartClient("127.0.0.1", 7799);
        float t = 0; while (!Unity.Netcode.NetworkManager.Singleton.IsConnectedClient && t < 30f) { t += Time.deltaTime; yield return null; }
        Say("connected " + Unity.Netcode.NetworkManager.Singleton.IsConnectedClient); yield return new WaitForSeconds(2f); c.SetLocalPlayerReady(true);
        JailorAI ai = null; while (ai == null) { yield return new WaitForSeconds(.5f); if (UnityEngine.SceneManagement.SceneManager.GetActiveScene().name == "Level01") ai = FindFirstObjectByType<JailorAI>(); }
        Say("jailor seen"); yield return new WaitForSeconds(2f);
        var an = ai.GetComponentInChildren<Animator>(); var me = Unity.Netcode.NetworkManager.Singleton.LocalClient.PlayerObject; var cc = me.GetComponent<CharacterController>();
        foreach (var b in FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include, FindObjectsSortMode.None)) if (b.GetType().Name == "WorldRenderCuller" || b.GetType().Name == "MazeLightCuller") b.enabled = false;
        foreach (var r in FindObjectsByType<MeshRenderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None)) if (r.GetComponentInParent<MazePieceDefinition>() != null) r.enabled = true;
        RenderSettings.fog = false;
        var cam = new GameObject("testcam").AddComponent<Camera>(); cam.fieldOfView = 50; cam.nearClipPlane = .05f; cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = Color.black; var rt = new RenderTexture(640, 480, 24); cam.targetTexture = rt; var read = new Texture2D(640, 480, TextureFormat.RGB24, false);
        var li = new GameObject("testlight").AddComponent<Light>(); li.type = LightType.Point; li.range = 14; li.intensity = 5; li.shadows = LightShadows.None;
        string last = ""; float start = Time.time, next = 0, yaw = ai.transform.eulerAngles.y; int n = 0; bool placed = false; Vector3 prev = ai.transform.position; float jump = 0; Transform[] soles = ai.GetComponentsInChildren<Transform>().Where(x => x.name.EndsWith("ToeBase")).ToArray(); float low = 9, high = -9;
        while (Time.time - start < 75f && ai != null)
        {
            yield return new WaitForEndOfFrame(); float t2 = Time.time - start;
            if (_prey && !placed && t2 > 4f)
                for (int k = 0; k < 400 && !placed; k++)
                {
                    float a = k * 2.399f, d = 9f * (.75f + .5f * (k % 17) / 17f); var q = ai.transform.position + new Vector3(Mathf.Cos(a) * d, 0, Mathf.Sin(a) * d);
                    if (!UnityEngine.AI.NavMesh.SamplePosition(q, out var h, .6f, -1) || UnityEngine.AI.NavMesh.Raycast(ai.transform.position, h.position, out _, -1)) continue;
                    cc.enabled = false; me.transform.position = h.position + Vector3.up * .05f; me.transform.rotation = Quaternion.LookRotation(Vector3.ProjectOnPlane(ai.transform.position - h.position, Vector3.up)); cc.enabled = true; placed = true; Say(t2.ToString("F2") + " PLACED MYSELF");
                }
            float step = Vector3.Distance(ai.transform.position, prev); prev = ai.transform.position; jump = Mathf.Max(jump, step / Mathf.Max(Time.deltaTime, .001f)); float ground = ai.transform.position.y; foreach (var s in soles) { low = Mathf.Min(low, s.position.y - ground); high = Mathf.Max(high, s.position.y - ground); }
            var ci = an.GetCurrentAnimatorClipInfo(0); string key = string.Join("+", ci.Select(x => x.clip.name)) + " grab " + an.GetLayerWeight(1).ToString("F0") + " carried " + me.GetComponent<NetworkPlayerAvatar>().IsCarriedByJailor;
            if (key != last) { last = key; Say(t2.ToString("F2") + " " + key + " me " + Vector3.Distance(me.transform.position, ai.transform.position).ToString("F2") + " top speed " + jump.ToString("F1") + " toes " + low.ToString("F2") + ".." + high.ToString("F2") + " fps " + (1f / Time.smoothDeltaTime).ToString("F0")); jump = 0; low = 9; high = -9; }
            var head = ai.transform.position + Vector3.up * 1.5f; float bestD = -1, bestYaw = yaw;
            for (int k = 0; k < 12; k++) { float y = yaw + k * 30f; float reach = Reach(head, Quaternion.Euler(8, y, 0) * Vector3.back, ai.transform, me.transform) - (k == 0 ? 0 : 1.4f); if (reach > bestD) { bestD = reach; bestYaw = y; } }
            yaw = Mathf.LerpAngle(yaw, bestYaw, .08f); var dir = Quaternion.Euler(8, yaw, 0) * Vector3.back; cam.transform.position = head + dir * Mathf.Max(1.2f, Reach(head, dir, ai.transform, me.transform) - .1f); cam.transform.LookAt(head); li.transform.position = cam.transform.position + Vector3.up * .3f;
            if (t2 > next) { next = t2 + .1f; RenderTexture.active = rt; read.ReadPixels(new Rect(0, 0, 640, 480), 0, 0); RenderTexture.active = null; File.WriteAllBytes(_out + "/" + n.ToString("D4") + ".jpg", read.EncodeToJPG(80)); n++; }
        }
        Say("end"); Application.Quit();
    }

    static float Reach(Vector3 from, Vector3 dir, Transform a, Transform b)
    {
        float r = 5.2f; foreach (var h in Physics.SphereCastAll(from, .15f, dir, 5.2f, ~0, QueryTriggerInteraction.Ignore)) if (h.distance > 0 && !h.transform.IsChildOf(a) && !h.transform.IsChildOf(b) && h.transform.GetComponentInParent<NetworkPlayerAvatar>() == null) r = Mathf.Min(r, h.distance); return r;
    }
}
