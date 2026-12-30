using System;
using System.Collections;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using Unity.Netcode;
using UnityEngine;
using UnityEngine.AI;
using UnityEngine.SceneManagement;

/// <summary>
/// TEMPORARY second player for net.sh. In a build started with "-clowntest folder [-prey]" it joins the direct-IP host
/// on this machine and writes down what this peer sees of the Clown: clip, size, when the swing starts here, feet, left
/// hand, gaze. With -prey it stands in front of him. Never commit; copyin.sh nettest puts it into Assets/_TmpClown and
/// takes it out again.
/// </summary>
public class ClownNetTest : MonoBehaviour
{
    const float WatchSeconds = 75f;

    string _folder;
    bool _prey;
    string _stills;
    readonly StringBuilder _log = new StringBuilder();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Boot()
    {
        string[] args = Environment.GetCommandLineArgs();
        int at = Array.IndexOf(args, "-clowntest");
        int look = Array.IndexOf(args, "-clownlook");
        if (look >= 0 && look + 1 < args.Length)
        {
            var stills = new GameObject("ClownStills").AddComponent<ClownNetTest>();
            stills._stills = args[look + 1];
            DontDestroyOnLoad(stills.gameObject);
            Application.runInBackground = true;
            return;
        }
        if (at < 0 || at + 1 >= args.Length)
            return;

        var holder = new GameObject(nameof(ClownNetTest));
        DontDestroyOnLoad(holder);
        var test = holder.AddComponent<ClownNetTest>();
        test._folder = args[at + 1];
        test._prey = args.Contains("-prey");
        Application.runInBackground = true;
        Directory.CreateDirectory(test._folder);
        Application.logMessageReceived += (message, _, kind) =>
        {
            if (kind == LogType.Error || kind == LogType.Exception)
                test.Say("ERROR " + message.Replace('\n', ' '));
        };
    }

    void Say(string line)
    {
        _log.AppendLine(line);
        File.WriteAllText(_folder + "/log.txt", _log.ToString());
    }

    IEnumerator Start()
    {
        if (_stills != null)
        {
            yield return Stills();
            yield break;
        }
        yield return new WaitForSeconds(4f);
        var session = FindFirstObjectByType<MultiplayerSessionController>();
        session.StartClient("127.0.0.1", 7799);
        for (float t = 0f; !NetworkManager.Singleton.IsConnectedClient && t < 30f; t += Time.deltaTime)
            yield return null;
        Say("connected " + NetworkManager.Singleton.IsConnectedClient);
        yield return new WaitForSeconds(2f);
        session.SetLocalPlayerReady(true);

        ClownAI clown = null;
        while (clown == null || NetworkManager.Singleton.LocalClient.PlayerObject == null)
        {
            yield return new WaitForSeconds(0.25f);
            if (SceneManager.GetActiveScene().name == "Level02")
                clown = FindFirstObjectByType<ClownAI>();
        }
        // The first look: somebody who joins late has to find him in the right state and at the right size.
        Say("clown seen, " + Describe(clown) + ", server time " + NetworkManager.Singleton.ServerTime.Time.ToString("F2"));
        yield return Watch(clown, NetworkManager.Singleton.LocalClient.PlayerObject);
        Say("end");
        Application.Quit();
    }

    static string Describe(ClownAI clown)
    {
        var animator = clown.GetComponent<Animator>();
        AnimatorStateInfo state = animator.GetCurrentAnimatorStateInfo(0);
        string clips = string.Join("+", animator.GetCurrentAnimatorClipInfo(0).Select(c => c.clip.name));
        return clips.PadRight(14) + " at " + (state.normalizedTime * state.length).ToString("F2") + " s scale " + clown.transform.lossyScale.y.ToString("F2");
    }

    IEnumerator Watch(ClownAI clown, NetworkObject me)
    {
        foreach (MonoBehaviour b in FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (b is WorldRenderCuller || b is MazeLightCuller)
                b.enabled = false;
        foreach (MeshRenderer r in FindObjectsByType<MeshRenderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
            if (r.GetComponentInParent<MazePieceDefinition>() != null)
                r.enabled = true;
        RenderSettings.fog = false;

        var cam = new GameObject("testcam").AddComponent<Camera>();
        cam.fieldOfView = 50f;
        cam.nearClipPlane = 0.05f;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = Color.black;
        cam.targetTexture = new RenderTexture(640, 480, 24);
        var page = new Texture2D(640, 480, TextureFormat.RGB24, false);
        var lamp = new GameObject("testlight").AddComponent<Light>();
        lamp.range = 22f;
        lamp.intensity = 5f;

        var animator = clown.GetComponent<Animator>();
        var size = clown.GetComponent<ClownDynamicScale>();
        Transform[] bones = clown.GetComponentsInChildren<Transform>();
        Transform[] toes = bones.Where(b => b.name.EndsWith("ToeBase")).ToArray();
        Transform hand = bones.First(b => b.name == "mixamorig:LeftHand");
        Transform grip = bones.First(b => b.name == "LeftGrip");
        Vector3 fist = (Vector3)typeof(ClownHandGrip).GetField("fistInHand", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(clown.GetComponent<ClownHandGrip>());

        string last = "";
        float start = Time.time, nextPicture = 0f, yaw = clown.transform.eulerAngles.y;
        float fastest = 0f, low = 9f, high = -9f, worstGrip = 0f;
        int picture = 0;
        bool placed = false;
        Vector3 before = clown.transform.position;
        while (Time.time - start < WatchSeconds && clown != null)
        {
            yield return new WaitForEndOfFrame();
            float t = Time.time - start;
            if (_prey && !placed && t > 4f)
                placed = StandInFront(clown.transform, me, t);

            float scale = clown.transform.lossyScale.y;
            Vector3 root = clown.transform.position;
            fastest = Mathf.Max(fastest, Vector3.Distance(root, before) / Mathf.Max(Time.deltaTime, 0.001f));
            before = root;
            foreach (Transform toe in toes)
            {
                low = Mathf.Min(low, (toe.position.y - root.y) / scale);
                high = Mathf.Max(high, (toe.position.y - root.y) / scale);
            }
            worstGrip = Mathf.Max(worstGrip, Vector3.Distance(hand.TransformPoint(fist), grip.position) / scale);

            string key = string.Join("+", animator.GetCurrentAnimatorClipInfo(0).Select(c => c.clip.name)) + (animator.IsInTransition(0) ? "*" : "")
                + (animator.GetCurrentAnimatorStateInfo(1).IsName("Flinch") ? " FLINCH" : "") + (clown.IsDead ? " dead" : "") + (size.LookTarget != null ? " looks" : "");
            if (key != last)
            {
                last = key;
                Say(t.ToString("F2") + " server " + NetworkManager.Singleton.ServerTime.Time.ToString("F2") + " " + Describe(clown) + " " + key.PadRight(24)
                    + " me " + Vector3.Distance(me.transform.position, root).ToString("F1") + " | since the last line: top speed " + fastest.ToString("F1")
                    + ", toe joints " + low.ToString("F2") + " to " + high.ToString("F2") + ", fist off its grip up to " + (worstGrip * 100f).ToString("F0") + " cm, fps " + (1f / Time.smoothDeltaTime).ToString("F0"));
                fastest = worstGrip = 0f;
                low = 9f;
                high = -9f;
            }

            Vector3 look = root + Vector3.up * Mathf.Min(1.5f * scale, 0.3f + Reach(root + Vector3.up * 0.4f, Vector3.up, 4f, clown.transform, me.transform));
            float best = -1f, bestYaw = yaw, far = 5.2f * Mathf.Lerp(1f, scale, 0.8f);
            for (int k = 0; k < 12; k++)
            {
                float reach = Reach(look, Quaternion.Euler(6f, yaw + k * 30f, 0f) * Vector3.back, far, clown.transform, me.transform) - (k == 0 ? 0f : 1.4f);
                if (reach > best)
                {
                    best = reach;
                    bestYaw = yaw + k * 30f;
                }
            }
            yaw = Mathf.LerpAngle(yaw, bestYaw, 0.08f);
            Vector3 back = Quaternion.Euler(6f, yaw, 0f) * Vector3.back;
            cam.transform.position = look + back * Mathf.Max(1.2f, Reach(look, back, far, clown.transform, me.transform) - 0.1f);
            cam.transform.LookAt(look);
            lamp.transform.position = cam.transform.position + Vector3.up * 0.3f;
            if (t < nextPicture)
                continue;
            nextPicture = t + 0.1f;
            var skin = clown.GetComponentInChildren<SkinnedMeshRenderer>();
            string lod = skin.forceMeshLod < 0 ? "" : "f"; // this picture was drawn with ...
            if (Has("-lodswitch"))
                skin.forceMeshLod = (short)(skin.forceMeshLod < 0 ? 0 : -1);
            if (Has("-hideclown"))
                skin.enabled = false;
            if (Has("-nopics"))
                continue;
            RenderTexture.active = cam.targetTexture;
            page.ReadPixels(new Rect(0, 0, 640, 480), 0, 0);
            RenderTexture.active = null;
            File.WriteAllBytes(_folder + "/" + (picture++).ToString("D4") + lod + ".jpg", page.EncodeToJPG(80));
        }
    }

    // -clownlook folder: Clown and Jailor from twelve sides against green, once per mesh LOD (auto, 0 to 3), no network.
    // Afterwards Clown and Jailor at 6, 12, 20 and 30 m with the LOD Unity picks.
    IEnumerator Stills()
    {
        Directory.CreateDirectory(_stills);
        yield return new WaitForSeconds(3f);
        foreach (Canvas canvas in FindObjectsByType<Canvas>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
            canvas.enabled = false;
        var note = new StringBuilder("threshold " + QualitySettings.meshLodThreshold + ", quality " + QualitySettings.names[QualitySettings.GetQualityLevel()]
            + ", " + SystemInfo.graphicsDeviceType + ", bones " + QualitySettings.skinWeights + "\n");
        var cam = new GameObject("stillcam").AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = Color.green;
        cam.nearClipPlane = 0.05f;
        cam.targetTexture = new RenderTexture(640, 480, 24);
        var lamp = new GameObject("stilllamp").AddComponent<Light>();
        lamp.range = 60f;
        var page = new Texture2D(2560, 1440, TextureFormat.RGB24, false);
        Vector3 place = new Vector3(0f, 500f, 0f);
        foreach (string level in new[] { "MazeSection_Level02", "MazeSection_Level01" })
        {
            GameObject prefab = Resources.Load<ProceduralMazeConfig>("MazeConfigs/" + level).MazeHunterPrefab;
            var shelf = new GameObject("shelf");
            shelf.SetActive(false);
            GameObject figure = Instantiate(prefab, place, Quaternion.identity, shelf.transform);
            foreach (MonoBehaviour b in figure.GetComponentsInChildren<MonoBehaviour>(true))
                b.enabled = false;
            shelf.SetActive(true);
            var animator = figure.GetComponentInChildren<Animator>();
            animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            animator.applyRootMotion = false;
            yield return null;
            yield return null;
            animator.enabled = false;
            figure.transform.position = place;
            Transform[] bones = figure.GetComponentsInChildren<Transform>();
            foreach (string part in new[] { "mixamorig:Neck", "mixamorig:Head" })
                foreach (Transform b in bones.Where(b => b.name == part))
                    b.rotation = Quaternion.AngleAxis(-38f, Vector3.up) * b.rotation;
            Vector3 at = bones.First(b => b.name == "mixamorig:Head").position + Vector3.up * 0.1f;
            var skins = figure.GetComponentsInChildren<SkinnedMeshRenderer>();
            foreach (SkinnedMeshRenderer s in skins)
                note.AppendLine(prefab.name + " " + s.name + " lods " + s.sharedMesh.lodCount + ", vertices " + s.sharedMesh.vertexCount);
            for (int lod = -1; lod <= 3; lod++)
            {
                foreach (SkinnedMeshRenderer s in skins)
                    s.forceMeshLod = (short)Mathf.Min(lod, s.sharedMesh.lodCount - 1);
                cam.fieldOfView = 50f;
                lamp.intensity = 5f;
                for (int k = 0; k < 12; k++)
                {
                    cam.transform.position = at + Quaternion.Euler(0f, k * 30f, 0f) * Vector3.forward * 1.3f + Vector3.up * 0.1f;
                    cam.transform.LookAt(at);
                    lamp.transform.position = cam.transform.position + Vector3.up * 0.3f;
                    yield return new WaitForEndOfFrame();
                    yield return new WaitForEndOfFrame();
                    RenderTexture.active = cam.targetTexture;
                    page.ReadPixels(new Rect(0, 0, 640, 480), k % 4 * 640, (2 - k / 4) * 480);
                    RenderTexture.active = null;
                }
                File.WriteAllBytes(_stills + "/" + prefab.name + "_lod" + (lod < 0 ? "auto" : lod.ToString()) + ".png", page.EncodeToPNG());
            }
            foreach (SkinnedMeshRenderer s in skins)
                s.forceMeshLod = -1;
            cam.fieldOfView = 50f;
            for (int k = 0; k < 12; k++)
            {
                float far = new[] { 6f, 12f, 20f, 30f }[k % 4];
                cam.transform.position = place + Quaternion.Euler(0f, 20f + k / 4 * 110f, 0f) * Vector3.forward * far + Vector3.up * 1.6f;
                cam.transform.LookAt(place + Vector3.up * 1.2f);
                lamp.transform.position = cam.transform.position;
                lamp.intensity = far * far * 0.8f;
                yield return new WaitForEndOfFrame();
                yield return new WaitForEndOfFrame();
                RenderTexture.active = cam.targetTexture;
                page.ReadPixels(new Rect(0, 0, 640, 480), k % 4 * 640, (2 - k / 4) * 480);
                RenderTexture.active = null;
            }
            File.WriteAllBytes(_stills + "/" + prefab.name + "_far.png", page.EncodeToPNG());
            Destroy(shelf);
        }
        File.WriteAllText(_stills + "/done.txt", note.ToString());
        Application.Quit();
    }

    static bool Has(string flag) => Environment.GetCommandLineArgs().Contains(flag);

    bool StandInFront(Transform clown, NetworkObject me, float t)
    {
        for (int k = 0; k < 400; k++)
        {
            float angle = k * 2.399f, distance = Mathf.Lerp(7f, 10f, k % 17 / 16f);
            Vector3 at = clown.position + new Vector3(Mathf.Cos(angle) * distance, 0f, Mathf.Sin(angle) * distance);
            if (!NavMesh.SamplePosition(at, out NavMeshHit hit, 0.6f, NavMesh.AllAreas) || NavMesh.Raycast(clown.position, hit.position, out _, NavMesh.AllAreas))
                continue;
            var body = me.GetComponent<CharacterController>();
            body.enabled = false;
            me.transform.SetPositionAndRotation(hit.position + Vector3.up * 0.05f, Quaternion.LookRotation(Vector3.ProjectOnPlane(clown.position - hit.position, Vector3.up)));
            body.enabled = true;
            Say(t.ToString("F2") + " put myself in front of him");
            return true;
        }
        return false;
    }

    static float Reach(Vector3 from, Vector3 way, float most, Transform a, Transform b)
    {
        float reach = most;
        foreach (RaycastHit hit in Physics.SphereCastAll(from, 0.15f, way, most, ~0, QueryTriggerInteraction.Ignore))
            if (hit.distance > 0f && !hit.transform.IsChildOf(a) && !hit.transform.IsChildOf(b) && hit.transform.GetComponentInParent<NetworkPlayerAvatar>() == null)
                reach = Mathf.Min(reach, hit.distance);
        return reach;
    }
}
