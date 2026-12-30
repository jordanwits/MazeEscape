using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;

/// <summary>
/// Compares two states of the Clown's prefab as text, the way they lie on disk. The network prefab list, the Level02
/// maze config and every running client know him by the ids in this file, and his balance is tuned in it, so a rebuild
/// of his looks may only touch what it says it touches. Used by <see cref="ClownModelSetup"/>.
/// </summary>
public static class ClownPrefabCheck
{
    /// <summary>Fields <see cref="ClownModelSetup"/> writes. Any other difference on the prefab root is an error.</summary>
    static readonly Dictionary<string, string[]> Planned = new Dictionary<string, string[]>
    {
        ["Animator"] = new[] { "m_Controller" },
        ["CharacterController"] = new[] { "m_Height", "m_Center" },
        ["ClownAI"] = ClownModelSetup.WrittenAiFields,
        ["ClownDynamicScale"] = ClownModelSetup.WrittenScaleFields,
    };

    static readonly string[] ReferencedBy =
    {
        "Assets/Resources/DefaultNetworkPrefabs.asset",
        "Assets/Resources/MazeConfigs/MazeSection_Level02.asset",
    };

    const string GameObjectKind = "GameObject";
    const string TransformKind = "Transform";
    const string AudioKind = "AudioSource";
    const string HashField = "GlobalObjectIdHash";

    /// <summary>One object of a prefab file.</summary>
    class Entry
    {
        public string id;
        public string kind; // class name; for scripts the name of the script
        public readonly List<string> order = new List<string>();
        public readonly Dictionary<string, string> fields = new Dictionary<string, string>();

        public string this[string field] => fields.TryGetValue(field, out string value) ? value : "";
    }

    class Table
    {
        readonly List<string[]> _rows = new List<string[]> { new[] { "what", "before", "after", "result" } };
        public int Wrong { get; private set; }

        public void Add(string what, string before, string after, string result)
        {
            _rows.Add(new[] { what, Short(before), Short(after), result });
        }

        public void Same(string what, string before, string after)
        {
            Check(what, before, after, before == after && before != "", "kept");
        }

        public void Check(string what, string before, string after, bool good, string word)
        {
            if (!good)
                Wrong++;
            Add(what, before, after, good ? word : "WRONG");
        }

        static string Short(string value)
        {
            value = value.Replace("\n", " ").Trim();
            return value.Length > 44 ? value.Substring(0, 41) + "..." : value;
        }

        public override string ToString()
        {
            var width = new int[4];
            foreach (string[] row in _rows)
                for (int i = 0; i < 4; i++)
                    width[i] = Math.Max(width[i], row[i].Length);
            var text = new StringBuilder();
            foreach (string[] row in _rows)
                text.AppendLine(string.Join("  ", row.Select((cell, i) => cell.PadRight(width[i]))).TrimEnd());
            return text.ToString();
        }
    }

    /// <param name="sameAsset">False for a copy made to try an export: it has a guid and a network hash of its own.</param>
    /// <returns>A table; its first line says whether everything is as it has to be.</returns>
    public static string Compare(string before, string after, string guid, string expectedGuid, bool sameAsset)
    {
        List<Entry> old = Parse(before);
        List<Entry> now = Parse(after);
        Entry oldRoot = Root(old);
        Entry root = Root(now);
        var table = new Table();

        if (sameAsset)
            table.Same("asset guid", expectedGuid, guid);
        else
            table.Add("asset guid", expectedGuid, guid, "a copy");
        table.Same("root object", oldRoot.id, root.id);
        table.Same("root name and layer", oldRoot["m_Name"] + ", " + oldRoot["m_Layer"], root["m_Name"] + ", " + root["m_Layer"]);

        CompareComponents(table, old, now, oldRoot, root);
        CompareNetworkObject(table, old, now, oldRoot, root, sameAsset);
        CompareAudio(table, old, now, oldRoot, root);

        // The hammer was the only nested prefab; now it is a bone of his.
        int nested = now.Count(e => e.kind == "PrefabInstance");
        table.Check("nested prefabs", old.Count(e => e.kind == "PrefabInstance").ToString(), nested.ToString(), nested == 0, "gone");

        if (sameAsset)
        {
            string reference = "fileID: " + root.id + ", guid: " + guid;
            foreach (string path in ReferencedBy)
            {
                bool found = File.Exists(path) && File.ReadAllText(path).Contains(reference);
                table.Check("used by " + Path.GetFileNameWithoutExtension(path), "", found ? "finds him" : "does not find him", found, "ok");
            }
        }

        return (table.Wrong == 0 ? "PREFAB OK\n" : "PREFAB WRONG in " + table.Wrong + " places\n") + table;
    }

    static void CompareComponents(Table table, List<Entry> old, List<Entry> now, Entry oldRoot, Entry root)
    {
        List<Entry> oldParts = Components(old, oldRoot);
        List<Entry> parts = Components(now, root);
        foreach (Entry was in oldParts)
        {
            Entry part = parts.FirstOrDefault(p => p.id == was.id);
            table.Same(was.kind + " (id)", was.id, part != null ? part.id : "missing");
            if (part == null || was.kind == TransformKind)
                continue;

            string[] planned = Planned.TryGetValue(was.kind, out string[] list) ? list : Array.Empty<string>();
            int kept = 0;
            foreach (string field in was.order)
            {
                if (field == HashField)
                {
                    kept++; // has a row of its own
                    continue;
                }
                string after = part.fields.TryGetValue(field, out string value) ? value : null;
                if (after == was[field])
                    kept++;
                else if (after == null)
                    table.Add("  " + was.kind + "." + field, was[field], "", "script no longer has it");
                else
                    table.Check("  " + was.kind + "." + field, was[field], after, planned.Contains(field), "changed as planned");
            }
            foreach (string field in part.order.Where(f => !was.fields.ContainsKey(f)))
                table.Add("  " + was.kind + "." + field, "", part[field], "new");
            table.Add("  " + was.kind + ", other fields", was.order.Count.ToString(), kept.ToString(), "identical");
        }

        // NetworkBehaviours are addressed by their place in this list, so nothing may come before the old ones.
        table.Same(
            "order of the old components",
            string.Join(" ", oldParts.Select(p => p.id)),
            string.Join(" ", parts.Take(oldParts.Count).Select(p => p.id)));
        foreach (Entry part in parts.Where(p => oldParts.All(o => o.id != p.id)))
            table.Add(part.kind + " (id)", "", part.id, "new");
    }

    static void CompareNetworkObject(Table table, List<Entry> old, List<Entry> now, Entry oldRoot, Entry root, bool sameAsset)
    {
        string before = Components(old, oldRoot).First(c => c.kind == "NetworkObject")[HashField];
        string after = Components(now, root).FirstOrDefault(c => c.kind == "NetworkObject")?[HashField] ?? "";
        bool valid = after != "" && after != "0";
        table.Check("network hash", before, after, valid && (!sameAsset || before == after), sameAsset ? "kept" : "a copy");
        int others = now.Count(e => e.kind == "NetworkObject") - 1;
        table.Check("network objects below the root", "0", others.ToString(), others == 0, "ok");
    }

    static void CompareAudio(Table table, List<Entry> old, List<Entry> now, Entry oldRoot, Entry root)
    {
        string home = Components(now, root).First(c => c.kind == TransformKind).id;
        foreach (Entry was in old.Where(e => e.kind == AudioKind))
        {
            Entry source = now.FirstOrDefault(e => e.id == was.id);
            Entry holder = now.FirstOrDefault(e => e.id == Reference(was["m_GameObject"]));
            string name = old.First(e => e.id == Reference(was["m_GameObject"]))["m_Name"];
            bool same = source != null && holder != null && holder["m_Name"] == name
                && was.order.All(f => source[f] == was[f])
                && Components(now, holder).Any(c => c.kind == TransformKind && Reference(c["m_Father"]) == home);
            table.Check("audio child " + name, was.id, source != null ? source.id : "missing", same, "identical");
        }
    }

    // ---------------------------------------------------------------- reading the file

    static List<Entry> Parse(string text)
    {
        var entries = new List<Entry>();
        Entry entry = null;
        string field = null;
        bool wantsKind = false;
        foreach (string raw in text.Split('\n'))
        {
            string line = raw.TrimEnd('\r');
            if (line.StartsWith("--- !u!", StringComparison.Ordinal))
            {
                string id = line.Substring(line.IndexOf('&') + 1);
                entry = new Entry { id = id.Split(' ')[0] };
                entries.Add(entry);
                field = null;
                wantsKind = true;
            }
            else if (entry == null)
            {
                continue;
            }
            else if (wantsKind)
            {
                entry.kind = line.TrimEnd(':');
                wantsKind = false;
            }
            else if (line.StartsWith("  ", StringComparison.Ordinal) && line.Length > 2 && line[2] != ' ' && line[2] != '-')
            {
                int colon = line.IndexOf(':');
                field = line.Substring(2, colon - 2);
                entry.order.Add(field);
                entry.fields[field] = line.Substring(colon + 1).Trim();
            }
            else if (field != null)
            {
                entry.fields[field] += "\n" + line.Trim();
            }
        }

        foreach (Entry e in entries.Where(e => e.kind == "MonoBehaviour"))
        {
            string name = e["m_EditorClassIdentifier"];
            e.kind = name.Length > 0 ? name.Substring(name.LastIndexOfAny(new[] { ':', '.' }) + 1) : "script " + e["m_Script"];
        }
        return entries;
    }

    static Entry Root(List<Entry> entries)
    {
        Entry transform = entries.First(e => e.kind == TransformKind && Reference(e["m_Father"]) == "0");
        return entries.First(e => e.kind == GameObjectKind && e.id == Reference(transform["m_GameObject"]));
    }

    static List<Entry> Components(List<Entry> entries, Entry holder)
    {
        return holder["m_Component"].Split('\n')
            .Where(line => line.Contains("fileID"))
            .Select(line => entries.FirstOrDefault(e => e.id == Reference(line)))
            .Where(e => e != null)
            .ToList();
    }

    /// <summary>The fileID in "{fileID: 123, guid: ...}".</summary>
    static string Reference(string value)
    {
        int start = value.IndexOf("fileID:", StringComparison.Ordinal);
        if (start < 0)
            return "";
        start += "fileID:".Length;
        int end = value.IndexOfAny(new[] { ',', '}' }, start);
        return value.Substring(start, end - start).Trim();
    }
}
