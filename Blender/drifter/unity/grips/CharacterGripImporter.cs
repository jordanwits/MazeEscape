using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Turns the grips solved in Blender (Blender/drifter/holds.py, Drifter_holds.json) into the asset the game reads.
/// Importing again overwrites the numbers in the same asset, so prefabs keep their reference.
/// </summary>
public static class CharacterGripImporter
{
    const string BonePrefix = "mixamorig:";

    /// <param name="jsonPath">Drifter_holds.json, anywhere on the disk.</param>
    /// <param name="assetPath">Asset to write, e.g. Assets/Characters/Drifter/Drifter_Grips.asset. Its folder must exist.</param>
    public static CharacterGripSet Import(string jsonPath, string assetPath)
    {
        var set = AssetDatabase.LoadAssetAtPath<CharacterGripSet>(assetPath);
        bool isNew = set == null;
        if (isNew)
            set = ScriptableObject.CreateInstance<CharacterGripSet>();

        Fill(set, File.ReadAllText(jsonPath));

        if (isNew)
            AssetDatabase.CreateAsset(set, assetPath);
        EditorUtility.SetDirty(set);
        AssetDatabase.SaveAssetIfDirty(set);
        return set;
    }

    /// <summary>
    /// Compares the bones of the imported model in its T-pose with the ones the grips were solved on. More than 0.1 degrees
    /// means Unity changed the skeleton on the way in, and then no grip fits.
    /// </summary>
    /// <returns>The largest difference in degrees.</returns>
    public static float LargestRestError(CharacterGripSet set, GameObject model, out string bone)
    {
        bone = null;
        float worst = 0f;
        var byName = new Dictionary<string, Transform>();
        foreach (Transform t in model.GetComponentsInChildren<Transform>(true))
            byName[t.name] = t;

        foreach (CharacterGripSet.ArmBones arm in new[] { set.rightArm, set.leftArm })
        {
            for (int i = -1; i < arm.fingers.Length; i++)
            {
                string boneName = i < 0 ? arm.hand : arm.fingers[i];
                float error = byName.TryGetValue(boneName, out Transform t)
                    ? Quaternion.Angle(t.localRotation, i < 0 ? arm.handRest : arm.fingerRest[i])
                    : 180f;
                if (bone == null || error > worst)
                {
                    worst = error;
                    bone = boneName;
                }
            }
        }
        return worst;
    }

    public static void Fill(CharacterGripSet set, string json)
    {
        int at = 0;
        var root = (Dictionary<string, object>)Read(json, ref at);
        var bones = Map(root, "bones");
        set.handChecksum = Text(Map(root, "hand"), "checksum");
        set.rightArm = Arm("Right", Items(root, "boneOrder"), bones);
        set.leftArm = Arm("Left", Items(root, "boneOrderLeft"), bones);

        var sockets = new List<CharacterGripSet.Socket>();
        foreach (KeyValuePair<string, object> pair in Map(root, "sockets"))
        {
            var pose = (Dictionary<string, object>)pair.Value;
            sockets.Add(new CharacterGripSet.Socket { name = pair.Key, position = Vector(pose, "pos"), rotation = Rotation(pose, "rot") });
        }
        set.sockets = sockets.ToArray();

        var grips = new List<CharacterGripSet.Grip>();
        foreach (object entry in Items(root, "grips"))
            grips.Add(ReadGrip((Dictionary<string, object>)entry));
        set.grips = grips.ToArray();
    }

    static CharacterGripSet.ArmBones Arm(string side, List<object> order, Dictionary<string, object> bones)
    {
        var arm = new CharacterGripSet.ArmBones
        {
            shoulder = BonePrefix + side + "Shoulder",
            upperArm = BonePrefix + side + "Arm",
            forearm = BonePrefix + side + "ForeArm",
            hand = BonePrefix + side + "Hand",
            handRest = Rotation(Map(bones, side + "Hand"), "restLocalRotation"),
            fingers = new string[order.Count],
            fingerRest = new Quaternion[order.Count],
        };
        for (int i = 0; i < order.Count; i++)
        {
            arm.fingers[i] = BonePrefix + (string)order[i];
            arm.fingerRest[i] = Rotation(Map(bones, (string)order[i]), "restLocalRotation");
        }
        return arm;
    }

    static CharacterGripSet.Grip ReadGrip(Dictionary<string, object> from)
    {
        string name = Text(from, "name");
        var grip = new CharacterGripSet.Grip
        {
            name = name,
            chosenByState = name == "harmonica_mouth" || name == "flashlight_lobby",
            gripStyle = (HeldGripStyle)(int)(double)from["gripStyle"],
            itemMesh = Text(from, "itemMesh"),
            itemRootScale = (float)(double)from["itemRootScale"],
            socketName = Text(from, "socketName") ?? "",
            socketPosition = Vector(from, "socketPos"),
            socketRotation = Rotation(from, "socketRot"),
            turnsHand = from["handInPlayer"] != null,
            handInPlayer = Rotation(from, "handInPlayer"),
            right = Rotations(from, "right"),
            left = Rotations(from, "left"),
        };

        List<object> ids = Items(from, "itemTypeIds");
        grip.itemTypeIds = new int[ids.Count];
        for (int i = 0; i < ids.Count; i++)
            grip.itemTypeIds[i] = (int)(double)ids[i];

        Dictionary<string, object> hand = Map(from, "rightHandInItem");
        grip.rightOnItem = hand != null;
        grip.rightHandPosition = Vector(hand, "pos");
        grip.rightHandRotation = Rotation(hand, "rot");
        hand = Map(from, "leftHandInItem");
        grip.leftOnItem = hand != null;
        grip.leftHandPosition = Vector(hand, "pos");
        grip.leftHandRotation = Rotation(hand, "rot");
        return grip;
    }

    // ---------- values; null in the file becomes zero, identity or an empty list ----------

    static object Value(Dictionary<string, object> from, string key)
    {
        return from != null && from.TryGetValue(key, out object value) ? value : null;
    }

    static Dictionary<string, object> Map(Dictionary<string, object> from, string key) => Value(from, key) as Dictionary<string, object>;
    static List<object> Items(Dictionary<string, object> from, string key) => Value(from, key) as List<object>;
    static string Text(Dictionary<string, object> from, string key) => Value(from, key) as string;

    static Vector3 Vector(Dictionary<string, object> from, string key)
    {
        List<object> v = Items(from, key);
        return v == null ? Vector3.zero : new Vector3(Number(v, 0), Number(v, 1), Number(v, 2));
    }

    static Quaternion Rotation(Dictionary<string, object> from, string key)
    {
        return Rotation(Items(from, key));
    }

    static Quaternion Rotation(List<object> q)
    {
        return q == null
            ? Quaternion.identity
            : Quaternion.Normalize(new Quaternion(Number(q, 0), Number(q, 1), Number(q, 2), Number(q, 3)));
    }

    static Quaternion[] Rotations(Dictionary<string, object> from, string key)
    {
        List<object> list = Items(from, key);
        var rotations = new Quaternion[list != null ? list.Count : 0];
        for (int i = 0; i < rotations.Length; i++)
            rotations[i] = Rotation((List<object>)list[i]);
        return rotations;
    }

    static float Number(List<object> list, int i) => (float)(double)list[i];

    // ---------- JSON ----------

    /// <summary>
    /// Plain JSON into dictionaries, lists, strings, doubles, bools and null. JsonUtility knows neither lists in lists nor
    /// null, and Newtonsoft is only in the project by way of other packages.
    /// </summary>
    static object Read(string s, ref int at)
    {
        SkipSpace(s, ref at);
        char c = s[at];
        if (c == '{')
        {
            var map = new Dictionary<string, object>();
            at++;
            while (!Ends(s, ref at, '}'))
            {
                string key = ReadText(s, ref at);
                SkipSpace(s, ref at);
                at++; // the colon
                map[key] = Read(s, ref at);
            }
            return map;
        }
        if (c == '[')
        {
            var list = new List<object>();
            at++;
            while (!Ends(s, ref at, ']'))
                list.Add(Read(s, ref at));
            return list;
        }
        if (c == '"')
            return ReadText(s, ref at);

        int start = at;
        while (at < s.Length && ",]} \t\r\n".IndexOf(s[at]) < 0)
            at++;
        string word = s.Substring(start, at - start);
        switch (word)
        {
            case "null": return null;
            case "true": return true;
            case "false": return false;
            default: return double.Parse(word, NumberStyles.Float, CultureInfo.InvariantCulture);
        }
    }

    static void SkipSpace(string s, ref int at)
    {
        while (char.IsWhiteSpace(s[at]))
            at++;
    }

    /// <summary>Steps over the comma to the next entry, or over the closing bracket.</summary>
    static bool Ends(string s, ref int at, char close)
    {
        SkipSpace(s, ref at);
        if (s[at] == ',')
        {
            at++;
            SkipSpace(s, ref at);
        }
        if (s[at] != close)
            return false;
        at++;
        return true;
    }

    static string ReadText(string s, ref int at)
    {
        var text = new StringBuilder();
        for (at++; s[at] != '"'; at++)
        {
            if (s[at] != '\\')
            {
                text.Append(s[at]);
                continue;
            }
            at++;
            switch (s[at])
            {
                case 'n': text.Append('\n'); break;
                case 't': text.Append('\t'); break;
                case 'r': text.Append('\r'); break;
                case 'u':
                    text.Append((char)int.Parse(s.Substring(at + 1, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture));
                    at += 4;
                    break;
                default: text.Append(s[at]); break;
            }
        }
        at++;
        return text.ToString();
    }
}
